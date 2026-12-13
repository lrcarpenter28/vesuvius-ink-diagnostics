#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P1C_RUNS_ROOT="/content/runs_p1c"
export HF_HUB_DISABLE_TELEMETRY=1

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p1c_wave2_bundle.tar.gz"
BUNDLE_DIR="/content/p1c"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P1C_RUNS_ROOT" "$BUNDLE_DIR"

echo "[p1c-wave2] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p1c-wave2] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

echo "[p1c-wave2] Applying Patch 01 + Patch 03 cleanly onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
git -C "$VILLA_DIR" reset --hard "$VILLA_BASE_COMMIT"
git -C "$VILLA_DIR" clean -fd
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/01_fix_patch_finding_boolean_mask.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/03_feat_coscientist_wave2_stack.patch"

cd "$VILLA_DIR/vesuvius"
if [[ -f "$P1C_RUNS_ROOT/upstream_pytest.txt" ]] && grep -q "441 passed" "$P1C_RUNS_ROOT/upstream_pytest.txt" && ! grep -q "failed" "$P1C_RUNS_ROOT/upstream_pytest.txt"; then
  echo "[p1c-wave2] Upstream ink_detection pytest already verified (441 passed); skipping."
else
  echo "[p1c-wave2] Running upstream vesuvius ink_detection pytest suite..."
  "$VENV_PY" -m pytest tests/ink_detection -q 2>&1 | tee "$P1C_RUNS_ROOT/upstream_pytest.txt"
fi

echo "[p1c-wave2] Staging isotropic (7.91-9.60 um) multi-scroll segments..."
if [[ ! -f "/content/runs/staging_iso8um_manifest.json" ]]; then
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_isotropic_8um.py"
else
  echo "[p1c-wave2] Reusing existing staged dataset (/content/runs/staging_iso8um_manifest.json)."
fi
cp -f /content/runs/staging_iso8um_manifest.json "$P1C_RUNS_ROOT/staging_iso8um_manifest.json"

RUNS=(
  "p1c_run0_iso8um_baseline"
  "p1c_run1_ambls_hn_loss"
  "p1c_run2_eb_dual_c2"
  "p1c_run3_surfacelock_attn_z"
)

for RUN in "${RUNS[@]}"; do
  RUN_DIR="$P1C_RUNS_ROOT/$RUN"
  CFG_PATH="$BUNDLE_DIR/configs/${RUN}.json"
  if [[ -f "$RUN_DIR/ckpt_003000.pth" ]]; then
    echo "[p1c-wave2] Skipping $RUN (ckpt_003000.pth already exists)."
    continue
  fi
  rm -rf "$RUN_DIR"
  echo "[p1c-wave2] === Training $RUN (3,000 steps) ==="
  START_S=$(date +%s)
  "$VENV_PY" -m vesuvius.ink_detection.training.train "$CFG_PATH"
  END_S=$(date +%s)
  echo "[p1c-wave2] Completed $RUN in $((END_S - START_S))s."
done

echo "[p1c-wave2] === Evaluating all 4 runs across all 4 regimes ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_p1c.py" \
  --model "run0_baseline=$P1C_RUNS_ROOT/p1c_run0_iso8um_baseline" \
  --model "run1_ambls_hn=$P1C_RUNS_ROOT/p1c_run1_ambls_hn_loss" \
  --model "run2_eb_dual=$P1C_RUNS_ROOT/p1c_run2_eb_dual_c2" \
  --model "run3_surfacelock=$P1C_RUNS_ROOT/p1c_run3_surfacelock_attn_z" \
  --out-json "$P1C_RUNS_ROOT/p1c_eval_comparison.json" \
  --out-png "$P1C_RUNS_ROOT/p1c_visual_comparison.png"

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p1c-wave2] === Uploading artifacts & checkpoints to private HF repo: $VESUVIUS_HF_REPO ==="
  "$VENV_PY" - <<'PY_UPLOAD'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
runs_root = Path(os.environ["P1C_RUNS_ROOT"])

api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(runs_root),
    path_in_repo="phase1c_wave2",
    allow_patterns=[
        "*.json",
        "*.png",
        "*.txt",
        "*/ckpt_003000.pth",
        "*/best_val_balanced_accuracy.pth",
        "*/validation_metrics.jsonl",
        "*/gradient_health.json",
    ],
    commit_message="Upload Phase 1C Wave 2 4-run isotropic Co-Scientist ablation artifacts",
)
print(f"[p1c-wave2] Uploaded phase1c_wave2 artifacts to {repo_id}", flush=True)
PY_UPLOAD
fi

echo "[p1c-wave2] ALL STEPS COMPLETE."
