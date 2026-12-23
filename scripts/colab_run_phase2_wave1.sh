#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P2_RUNS_ROOT="/content/runs_p2"
export HF_HUB_DISABLE_TELEMETRY=1

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p2_wave1_bundle.tar.gz"
BUNDLE_DIR="/content/p2"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P2_RUNS_ROOT" "$BUNDLE_DIR"

echo "[p2-wave1] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p2-wave1] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

echo "[p2-wave1] Applying 5-patch stack (01 + 03 + 04 + 05 + 06) cleanly onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
git -C "$VILLA_DIR" reset --hard "$VILLA_BASE_COMMIT"
git -C "$VILLA_DIR" clean -fd
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/01_fix_patch_finding_boolean_mask.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/03_feat_coscientist_wave2_stack.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/04_feat_wave3_warmup_lse_regularization.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/05_feat_phase2_warmup_gate_swa_zflip.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/06_feat_phase2_coscientist_antibleed_so2_cldice.patch"

cd "$VILLA_DIR/vesuvius"
NV_LIBS=$(find "$VILLA_DIR/vesuvius/.venv/lib" -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
if [[ -n "$NV_LIBS" ]]; then
  export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
echo "[p2-wave1] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are available in venv..."
uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

if [[ -f "$P2_RUNS_ROOT/upstream_pytest_p2_wave1.txt" ]] && grep -q "passed" "$P2_RUNS_ROOT/upstream_pytest_p2_wave1.txt" && ! grep -q "failed" "$P2_RUNS_ROOT/upstream_pytest_p2_wave1.txt"; then
  echo "[p2-wave1] Upstream ink_detection pytest already verified; skipping."
else
  echo "[p2-wave1] Running upstream vesuvius ink_detection pytest suite..."
  "$VENV_PY" -m pytest tests/ink_detection -q 2>&1 | tee "$P2_RUNS_ROOT/upstream_pytest_p2_wave1.txt"
fi

echo "[p2-wave1] Restoring/staging Phase-2 corpus + held-out benchmarks + Phase-1C continuity segments..."
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
if [[ ! -f "/content/runs/staging_iso8um_manifest.json" ]]; then
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_isotropic_8um.py"
fi

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p2-wave1] Pulling Wave-3 Run 4 & Run 5 checkpoints from private $VESUVIUS_HF_REPO..."
  "$VENV_PY" - <<'PY_PULL_W3'
import os, pathlib, shutil
from huggingface_hub import snapshot_download

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
runs_root = pathlib.Path(os.environ["P2_RUNS_ROOT"])

dl_root = pathlib.Path(
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        allow_patterns=[
            "phase1c_wave3/p1c_run4_*/ckpt_003000.pth",
            "phase1c_wave3/p1c_run5_*/ckpt_003000.pth",
        ],
    )
)
src_w3 = dl_root / "phase1c_wave3"
for p in sorted(src_w3.rglob("*.pth")):
    dst = runs_root / "wave3_ref" / p.relative_to(src_w3)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(p, dst)
print("[p2-wave1] Staged Wave-3 Run 4 & Run 5 checkpoints.", flush=True)
PY_PULL_W3
fi

READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
RUN4_CKPT="$P2_RUNS_ROOT/wave3_ref/p1c_run4_eb_dual_surfacelock_lse_reg/ckpt_003000.pth"
RUN5_CKPT="$P2_RUNS_ROOT/wave3_ref/p1c_run5_eb_phys3_surfacelock_lse_reg/ckpt_003000.pth"

if [[ -f "$P2_RUNS_ROOT/stage2a_zero_retrain_eval.json" ]]; then
  echo "[p2-wave1] Stage 2A already complete; skipping."
else
  echo "[p2-wave1] === Stage 2A: Zero-Retrain Leaderboard & Q4^FFT Baseline Pre-Check ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase2.py" \
    --model "reader_v3=$READER_V3" \
    --model "run4_eb_dual=$RUN4_CKPT" \
    --model "run5_eb_phys3=$RUN5_CKPT" \
    --q4-models "reader_v3" \
    --ref-model "reader_v3" \
    --max-cubes 12 \
    --out-json "$P2_RUNS_ROOT/stage2a_zero_retrain_eval.json"
fi

RUNS=(
  "p2_run0_control"
  "p2_run1_antibleed"
  "p2_run2_cldice_psf"
)

for RUN in "${RUNS[@]}"; do
  RUN_DIR="$P2_RUNS_ROOT/$RUN"
  CFG_PATH="$BUNDLE_DIR/configs/${RUN}.json"
  if [[ -f "$RUN_DIR/ckpt_003000.pth" ]]; then
    echo "[p2-wave1] Skipping training $RUN (ckpt_003000.pth already exists)."
  else
    rm -rf "$RUN_DIR"
    echo "[p2-wave1] === Stage 2B Training $RUN (3,000 steps) ==="
    START_S=$(date +%s)
    "$VENV_PY" -m vesuvius.ink_detection.training.train "$CFG_PATH"
    END_S=$(date +%s)
    echo "[p2-wave1] Completed $RUN in $((END_S - START_S))s."
  fi

  echo "[p2-wave1] Building MultiSnapshotSWA + 64-batch BN recalibration for $RUN..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/average_ink_checkpoints.py" \
    --checkpoints \
      "$RUN_DIR/ckpt_001800.pth" \
      "$RUN_DIR/ckpt_002100.pth" \
      "$RUN_DIR/ckpt_002400.pth" \
      "$RUN_DIR/ckpt_002700.pth" \
      "$RUN_DIR/ckpt_003000.pth" \
    --out "$RUN_DIR/swa_recal.pth" \
    --recalibrate-bn-config "$CFG_PATH" \
    --recalibrate-batches 64
done

echo "[p2-wave1] === Stage 2B Unified Evaluation (0841, 1447, Elai 3D Anti-Bleed, Track-A 256^3) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase2.py" \
  --model "reader_v3=$READER_V3" \
  --model "run4_eb_dual=$RUN4_CKPT" \
  --model "run5_eb_phys3=$RUN5_CKPT" \
  --model "p2_run0_control=$P2_RUNS_ROOT/p2_run0_control/swa_recal.pth" \
  --model "p2_run1_antibleed=$P2_RUNS_ROOT/p2_run1_antibleed/swa_recal.pth" \
  --model "p2_run2_cldice_psf=$P2_RUNS_ROOT/p2_run2_cldice_psf/swa_recal.pth" \
  --q4-models "p2_run1_antibleed,p2_run2_cldice_psf" \
  --ref-model "p2_run0_control" \
  --max-cubes 16 \
  --out-json "$P2_RUNS_ROOT/p2_wave1_eval_summary.json" \
  --out-png "$P2_RUNS_ROOT/p2_wave1_0841_1447_visuals.png"

echo "[p2-wave1] === Phase-1C Continuity Evaluation (0814 Unseen, Intra-Scroll, Blank FPR, Macro-Void) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_p1c.py" \
  --model "run5_w3_ref=$P2_RUNS_ROOT/wave3_ref/p1c_run5_eb_phys3_surfacelock_lse_reg" \
  --model "p2_run0_control=$P2_RUNS_ROOT/p2_run0_control" \
  --model "p2_run1_antibleed=$P2_RUNS_ROOT/p2_run1_antibleed" \
  --model "p2_run2_cldice_psf=$P2_RUNS_ROOT/p2_run2_cldice_psf" \
  --out-json "$P2_RUNS_ROOT/p2_wave1_p1c_continuity.json" \
  --out-png "$P2_RUNS_ROOT/p2_wave1_p1c_continuity.png"

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p2-wave1] === Uploading Wave-1 checkpoints & evaluations to private HF: $VESUVIUS_HF_REPO ==="
  "$VENV_PY" - <<'PY_UPLOAD'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
runs_root = Path(os.environ["P2_RUNS_ROOT"])

api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(runs_root),
    path_in_repo="phase2_wave1",
    allow_patterns=[
        "upstream_pytest_p2_wave1.txt",
        "staging_phase2_manifest.json",
        "stage2a_zero_retrain_eval.json",
        "p2_wave1_eval_summary.json",
        "p2_wave1_0841_1447_visuals.png",
        "p2_wave1_p1c_continuity.json",
        "p2_wave1_p1c_continuity.png",
        "p2_run*/swa_recal.pth",
        "p2_run*/ckpt_003000.pth",
        "p2_run*/best_*.pth",
        "p2_run*/best_checkpoint.json",
        "p2_run*/validation_metrics.jsonl",
        "p2_run*/gradient_health.json",
    ],
    commit_message="Upload Phase 2 Wave 1 (Stage 2A zero-retrain + P2-0/P2-1/P2-2 SWA + unified 0841/1447/3D eval)",
)
print(f"[p2-wave1] Uploaded phase2_wave1 artifacts to private {repo_id}", flush=True)
PY_UPLOAD
fi

echo "[p2-wave1] ALL STEPS COMPLETE."
