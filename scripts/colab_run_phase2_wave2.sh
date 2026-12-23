#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P2_RUNS_ROOT="/content/runs_p2_w2"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p2_wave2_bundle.tar.gz"
BUNDLE_DIR="/content/p2"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P2_RUNS_ROOT" "$BUNDLE_DIR"

echo "[p2-wave2] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p2-wave2] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

echo "[p2-wave2] Applying 6-patch stack (01 + 03 + 04 + 05 + 06 + 07) cleanly onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
git -C "$VILLA_DIR" reset --hard "$VILLA_BASE_COMMIT"
git -C "$VILLA_DIR" clean -fd
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/01_fix_patch_finding_boolean_mask.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/03_feat_coscientist_wave2_stack.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/04_feat_wave3_warmup_lse_regularization.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/05_feat_phase2_warmup_gate_swa_zflip.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/06_feat_phase2_coscientist_antibleed_so2_cldice.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/07_feat_phase2_stage2c_so2_inorm_hybrid_aug.patch"

cd "$VILLA_DIR/vesuvius"
NV_LIBS=$(find "$VILLA_DIR/vesuvius/.venv/lib" -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
if [[ -n "$NV_LIBS" ]]; then
  export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
echo "[p2-wave2] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are available in venv..."
uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

if [[ -f "$P2_RUNS_ROOT/upstream_pytest_p2_wave2.txt" ]] && grep -q "passed" "$P2_RUNS_ROOT/upstream_pytest_p2_wave2.txt" && ! grep -q "failed" "$P2_RUNS_ROOT/upstream_pytest_p2_wave2.txt"; then
  echo "[p2-wave2] Upstream ink_detection pytest already verified; skipping."
else
  echo "[p2-wave2] Running upstream vesuvius ink_detection pytest suite (with Patch 07)..."
  "$VENV_PY" -m pytest tests/ink_detection -q 2>&1 | tee "$P2_RUNS_ROOT/upstream_pytest_p2_wave2.txt"
fi

echo "[p2-wave2] Restoring cached Phase-2 corpus + held-out benchmarks + Phase-1C continuity segments..."
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
if [[ ! -f "/content/runs/staging_iso8um_manifest.json" ]]; then
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_isotropic_8um.py"
fi

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p2-wave2] Pulling Wave-1 reference checkpoints (P2-0 & P2-2 SWA + best_ema Step 1000) from private $VESUVIUS_HF_REPO..."
  "$VENV_PY" - <<'PY_PULL_W1'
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
            "phase2_wave1/p2_run0_control/swa_recal.pth",
            "phase2_wave1/p2_run0_control/best_ema_val_loss.pth",
            "phase2_wave1/p2_run2_cldice_psf/swa_recal.pth",
            "phase2_wave1/p2_run2_cldice_psf/best_ema_val_loss.pth",
        ],
    )
)
src_w1 = dl_root / "phase2_wave1"
for p in sorted(src_w1.rglob("*.pth")):
    dst = runs_root / "wave1_ref" / p.relative_to(src_w1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(p, dst)
print("[p2-wave2] Staged Wave-1 P2-0 & P2-2 reference checkpoints.", flush=True)
PY_PULL_W1
fi

READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
W1_P20_DIR="$P2_RUNS_ROOT/wave1_ref/p2_run0_control"
W1_P22_DIR="$P2_RUNS_ROOT/wave1_ref/p2_run2_cldice_psf"

if [[ -f "$P2_RUNS_ROOT/stage2c_step1000_diagnostic.json" ]]; then
  echo "[p2-wave2] Step-1000 diagnostic already complete; skipping."
else
  echo "[p2-wave2] === Sub-step 2C.1: Fast Step-1,000 (best_ema) vs SWA Diagnostic (--skip-3d) ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase2.py" \
    --model "p2_run0_swa=$W1_P20_DIR/swa_recal.pth" \
    --model "p2_run0_best1000=$W1_P20_DIR/best_ema_val_loss.pth" \
    --model "p2_run2_swa=$W1_P22_DIR/swa_recal.pth" \
    --model "p2_run2_best1000=$W1_P22_DIR/best_ema_val_loss.pth" \
    --ref-model "p2_run0_swa" \
    --skip-3d \
    --out-json "$P2_RUNS_ROOT/stage2c_step1000_diagnostic.json"
fi

RUNS=(
  "p2_run3_so2_phys3"
  "p2_run4_so2_ebdual"
)

for RUN in "${RUNS[@]}"; do
  RUN_DIR="$P2_RUNS_ROOT/$RUN"
  CFG_PATH="$BUNDLE_DIR/configs/${RUN}.json"
  if [[ -f "$RUN_DIR/ckpt_002400.pth" ]]; then
    echo "[p2-wave2] Skipping training $RUN (ckpt_002400.pth already exists)."
  else
    rm -rf "$RUN_DIR"
    echo "[p2-wave2] === Sub-step 2C.2 Training $RUN (2,400 steps, [17,192,192], B=6) ==="
    START_S=$(date +%s)
    "$VENV_PY" -m vesuvius.ink_detection.training.train "$CFG_PATH"
    END_S=$(date +%s)
    echo "[p2-wave2] Completed $RUN in $((END_S - START_S))s."
  fi

  echo "[p2-wave2] Building peak-window MultiSnapshotSWA [900,1200,1500,1800] for $RUN..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/average_ink_checkpoints.py" \
    --checkpoints \
      "$RUN_DIR/ckpt_000900.pth" \
      "$RUN_DIR/ckpt_001200.pth" \
      "$RUN_DIR/ckpt_001500.pth" \
      "$RUN_DIR/ckpt_001800.pth" \
    --out "$RUN_DIR/swa_peak.pth" \
    --recalibrate-bn-config "$CFG_PATH" \
    --recalibrate-batches 64
done

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p2-wave2] === Mid-Job Safety-Net Upload of P2-3 & P2-4 Checkpoints to Private HF ==="
  "$VENV_PY" - <<'PY_MID_UPLOAD'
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
    path_in_repo="phase2_wave2",
    allow_patterns=[
        "upstream_pytest_p2_wave2.txt",
        "stage2c_step1000_diagnostic.json",
        "p2_run*/swa_peak.pth",
        "p2_run*/best_*.pth",
        "p2_run*/ckpt_002400.pth",
        "p2_run*/best_checkpoint.json",
        "p2_run*/validation_metrics.jsonl",
        "p2_run*/gradient_health.json",
    ],
    commit_message="Safety-net sync of Phase 2 Wave 2 (P2-3 & P2-4 checkpoints + Step-1000 diagnostic)",
)
print(f"[p2-wave2] Safety-net upload complete -> private {repo_id}/phase2_wave2", flush=True)
PY_MID_UPLOAD
fi

echo "[p2-wave2] === Sub-step 2C.3 Unified 5-Suite Evaluation (Flat 0841/1447, Track-A 256^3 std vs band_hessian, Ensembles) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase2.py" \
  --model "reader_v3=$READER_V3" \
  --model "p2_run0_control=$W1_P20_DIR/swa_recal.pth" \
  --model "p2_run3_so2_phys3=$P2_RUNS_ROOT/p2_run3_so2_phys3/swa_peak.pth" \
  --model "p2_run3_best_ema=$P2_RUNS_ROOT/p2_run3_so2_phys3/best_ema_val_loss.pth" \
  --model "p2_run4_so2_ebdual=$P2_RUNS_ROOT/p2_run4_so2_ebdual/swa_peak.pth" \
  --model "p2_run4_best_ema=$P2_RUNS_ROOT/p2_run4_so2_ebdual/best_ema_val_loss.pth" \
  --ensemble "p2_ens_34_swa=p2_run3_so2_phys3,p2_run4_so2_ebdual" \
  --ensemble "p2_ens_34_best=p2_run3_best_ema,p2_run4_best_ema" \
  --q4-models "p2_run3_so2_phys3" \
  --band-hessian-models "p2_run0_control,p2_run3_so2_phys3,p2_run4_so2_ebdual,p2_ens_34_swa,p2_ens_34_best" \
  --ref-model "p2_run0_control" \
  --max-cubes 16 \
  --out-json "$P2_RUNS_ROOT/p2_wave2_eval_summary.json" \
  --out-png "$P2_RUNS_ROOT/p2_wave2_0841_1447_visuals.png"

echo "[p2-wave2] === Phase-1C Continuity Evaluation (Best EMA + Final SWA on 0814 Unseen, Intra-Scroll, Blank FPR, Macro-Void) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_p1c.py" \
  --model "p2_run0_control=$W1_P20_DIR" \
  --model "p2_run3_so2_phys3=$P2_RUNS_ROOT/p2_run3_so2_phys3" \
  --model "p2_run4_so2_ebdual=$P2_RUNS_ROOT/p2_run4_so2_ebdual" \
  --out-json "$P2_RUNS_ROOT/p2_wave2_p1c_continuity.json" \
  --out-png "$P2_RUNS_ROOT/p2_wave2_p1c_continuity.png"

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p2-wave2] === Sub-step 2C.4 Final Upload of Wave-2 Artifacts to Private HF: $VESUVIUS_HF_REPO ==="
  "$VENV_PY" - <<'PY_FINAL_UPLOAD'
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
    path_in_repo="phase2_wave2",
    allow_patterns=[
        "upstream_pytest_p2_wave2.txt",
        "stage2c_step1000_diagnostic.json",
        "p2_wave2_eval_summary.json",
        "p2_wave2_0841_1447_visuals.png",
        "p2_wave2_p1c_continuity.json",
        "p2_wave2_p1c_continuity.png",
        "p2_run*/swa_peak.pth",
        "p2_run*/best_*.pth",
        "p2_run*/ckpt_002400.pth",
        "p2_run*/best_checkpoint.json",
        "p2_run*/validation_metrics.jsonl",
        "p2_run*/gradient_health.json",
    ],
    commit_message="Upload Phase 2 Wave 2 Stage 2C (SteerableSO2 P2-3 + EB-Dual P2-4 + ensemble + band_hessian 5-suite eval)",
)
print(f"[p2-wave2] Final upload complete -> private {repo_id}/phase2_wave2", flush=True)
PY_FINAL_UPLOAD
fi

echo "[p2-wave2] ALL STEPS COMPLETE."
