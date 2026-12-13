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
BUNDLE_TAR="/content/p1c_wave3_bundle.tar.gz"
BUNDLE_DIR="/content/p1c"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P1C_RUNS_ROOT" "$BUNDLE_DIR"

echo "[p1c-wave3] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p1c-wave3] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

echo "[p1c-wave3] Applying Patch 01 + Patch 03 + Patch 04 cleanly onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
git -C "$VILLA_DIR" reset --hard "$VILLA_BASE_COMMIT"
git -C "$VILLA_DIR" clean -fd
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/01_fix_patch_finding_boolean_mask.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/03_feat_coscientist_wave2_stack.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/04_feat_wave3_warmup_lse_regularization.patch"

cd "$VILLA_DIR/vesuvius"
if [[ -f "$P1C_RUNS_ROOT/upstream_pytest_wave3.txt" ]] && grep -q "passed" "$P1C_RUNS_ROOT/upstream_pytest_wave3.txt" && ! grep -q "failed" "$P1C_RUNS_ROOT/upstream_pytest_wave3.txt"; then
  echo "[p1c-wave3] Upstream ink_detection pytest already verified; skipping."
else
  echo "[p1c-wave3] Running upstream vesuvius ink_detection pytest suite..."
  "$VENV_PY" -m pytest tests/ink_detection -q 2>&1 | tee "$P1C_RUNS_ROOT/upstream_pytest_wave3.txt"
fi

echo "[p1c-wave3] Staging isotropic (7.91-9.60 um) multi-scroll segments..."
if [[ ! -f "/content/runs/staging_iso8um_manifest.json" ]]; then
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_isotropic_8um.py"
else
  echo "[p1c-wave3] Reusing existing staged dataset (/content/runs/staging_iso8um_manifest.json)."
fi
cp -f /content/runs/staging_iso8um_manifest.json "$P1C_RUNS_ROOT/staging_iso8um_manifest.json"

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p1c-wave3] Pulling saved Wave-2 checkpoints (Runs 0..3) from $VESUVIUS_HF_REPO..."
  "$VENV_PY" - <<'PY_PULL_W2'
import os, pathlib, shutil
from huggingface_hub import snapshot_download

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
runs_root = pathlib.Path(os.environ["P1C_RUNS_ROOT"])

dl_root = pathlib.Path(
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        allow_patterns=[
            "phase1c_wave2/p1c_run0_*/best_*.pth",
            "phase1c_wave2/p1c_run0_*/ckpt_003000.pth",
            "phase1c_wave2/p1c_run1_*/best_*.pth",
            "phase1c_wave2/p1c_run1_*/ckpt_003000.pth",
            "phase1c_wave2/p1c_run2_*/best_*.pth",
            "phase1c_wave2/p1c_run2_*/ckpt_003000.pth",
            "phase1c_wave2/p1c_run3_*/best_*.pth",
            "phase1c_wave2/p1c_run3_*/ckpt_003000.pth",
        ],
    )
)
src_w2 = dl_root / "phase1c_wave2"
count = 0
for p in sorted(src_w2.rglob("*.pth")):
    rel = p.relative_to(src_w2)
    dst = runs_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(p, dst)
        count += 1
print(f"[p1c-wave3] Staged {count} Wave-2 checkpoints for unified 6-run evaluation.", flush=True)
PY_PULL_W2
fi

RUNS=(
  "p1c_run4_eb_dual_surfacelock_lse_reg"
  "p1c_run5_eb_phys3_surfacelock_lse_reg"
)

for RUN in "${RUNS[@]}"; do
  RUN_DIR="$P1C_RUNS_ROOT/$RUN"
  CFG_PATH="$BUNDLE_DIR/configs/${RUN}.json"
  if [[ -f "$RUN_DIR/ckpt_003000.pth" ]]; then
    echo "[p1c-wave3] Skipping $RUN (ckpt_003000.pth already exists)."
    continue
  fi
  rm -rf "$RUN_DIR"
  echo "[p1c-wave3] === Training $RUN (3,000 steps) ==="
  START_S=$(date +%s)
  "$VENV_PY" -m vesuvius.ink_detection.training.train "$CFG_PATH"
  END_S=$(date +%s)
  echo "[p1c-wave3] Completed $RUN in $((END_S - START_S))s."
done

echo "[p1c-wave3] === Evaluating all 6 runs (Runs 0..5) across all 4 regimes ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_p1c.py" \
  --model "run0_baseline=$P1C_RUNS_ROOT/p1c_run0_iso8um_baseline" \
  --model "run1_ambls_hn=$P1C_RUNS_ROOT/p1c_run1_ambls_hn_loss" \
  --model "run2_eb_dual=$P1C_RUNS_ROOT/p1c_run2_eb_dual_c2" \
  --model "run3_surfacelock=$P1C_RUNS_ROOT/p1c_run3_surfacelock_attn_z" \
  --model "run4_eb_dual_reg=$P1C_RUNS_ROOT/p1c_run4_eb_dual_surfacelock_lse_reg" \
  --model "run5_eb_phys3_reg=$P1C_RUNS_ROOT/p1c_run5_eb_phys3_surfacelock_lse_reg" \
  --out-json "$P1C_RUNS_ROOT/p1c_wave3_full6_eval_comparison.json" \
  --out-png "$P1C_RUNS_ROOT/p1c_wave3_full6_visual_comparison.png"

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p1c-wave3] === Uploading Wave-3 artifacts & checkpoints to private HF repo: $VESUVIUS_HF_REPO ==="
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
    path_in_repo="phase1c_wave3",
    allow_patterns=[
        "p1c_wave3_full6_eval_comparison.json",
        "p1c_wave3_full6_visual_comparison.png",
        "upstream_pytest_wave3.txt",
        "staging_iso8um_manifest.json",
        "p1c_run4_*/ckpt_003000.pth",
        "p1c_run4_*/best_*.pth",
        "p1c_run4_*/best_checkpoint.json",
        "p1c_run4_*/validation_metrics.jsonl",
        "p1c_run4_*/gradient_health.json",
        "p1c_run5_*/ckpt_003000.pth",
        "p1c_run5_*/best_*.pth",
        "p1c_run5_*/best_checkpoint.json",
        "p1c_run5_*/validation_metrics.jsonl",
        "p1c_run5_*/gradient_health.json",
    ],
    commit_message="Upload Phase 1C Wave 3 regularized SurfaceLock-LSE (EB-Dual & EB-Phys3) + unified 6-run evaluation",
)
print(f"[p1c-wave3] Uploaded phase1c_wave3 artifacts to {repo_id}", flush=True)
PY_UPLOAD
fi

echo "[p1c-wave3] ALL STEPS COMPLETE."
