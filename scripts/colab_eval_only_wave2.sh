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

echo "[p2-wave2-eval] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p2-wave2-eval] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

echo "[p2-wave2-eval] Applying 6-patch stack (01 + 03 + 04 + 05 + 06 + 07) cleanly onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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
echo "[p2-wave2-eval] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are available in venv..."
uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

echo "[p2-wave2-eval] Staging held-out Phase-2 benchmarks + Phase-1C continuity segments..."
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_isotropic_8um.py"

echo "[p2-wave2-eval] Pulling saved Wave-1 & Wave-2 checkpoints from private $VESUVIUS_HF_REPO..."
"$VENV_PY" - <<'PY_PULL_CKPTS'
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
            "phase2_wave2/p2_run3_so2_phys3/swa_peak.pth",
            "phase2_wave2/p2_run3_so2_phys3/best_ema_val_loss.pth",
            "phase2_wave2/p2_run3_so2_phys3/ckpt_002400.pth",
            "phase2_wave2/p2_run4_so2_ebdual/swa_peak.pth",
            "phase2_wave2/p2_run4_so2_ebdual/best_ema_val_loss.pth",
            "phase2_wave2/p2_run4_so2_ebdual/ckpt_002400.pth",
        ],
    )
)

src_w1 = dl_root / "phase2_wave1"
for p in sorted(src_w1.rglob("*.pth")):
    dst = runs_root / "wave1_ref" / p.relative_to(src_w1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst)

src_w2 = dl_root / "phase2_wave2"
for p in sorted(src_w2.rglob("*.pth")):
    dst = runs_root / p.relative_to(src_w2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst)

print("[p2-wave2-eval] Staged all Wave-1 & Wave-2 checkpoints.", flush=True)
PY_PULL_CKPTS

READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
W1_P20_DIR="$P2_RUNS_ROOT/wave1_ref/p2_run0_control"

echo "[p2-wave2-eval] === Running Unified 5-Suite Evaluation (Flat 0841/1447 + Track-A 256^3 std vs band_hessian + Ensembles + ckpt_002400) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase2.py" \
  --model "reader_v3=$READER_V3" \
  --model "p2_run0_control=$W1_P20_DIR/swa_recal.pth" \
  --model "p2_run3_so2_phys3=$P2_RUNS_ROOT/p2_run3_so2_phys3/swa_peak.pth" \
  --model "p2_run3_final2400=$P2_RUNS_ROOT/p2_run3_so2_phys3/ckpt_002400.pth" \
  --model "p2_run4_so2_ebdual=$P2_RUNS_ROOT/p2_run4_so2_ebdual/swa_peak.pth" \
  --model "p2_run4_final2400=$P2_RUNS_ROOT/p2_run4_so2_ebdual/ckpt_002400.pth" \
  --ensemble "p2_ens_34_swa=p2_run3_so2_phys3,p2_run4_so2_ebdual" \
  --ensemble "p2_ens_34_final2400=p2_run3_final2400,p2_run4_final2400" \
  --q4-models "p2_run3_so2_phys3" \
  --band-hessian-models "p2_run0_control,p2_run3_so2_phys3,p2_run4_so2_ebdual,p2_ens_34_swa,p2_ens_34_final2400" \
  --ref-model "p2_run0_control" \
  --max-cubes 16 \
  --out-json "$P2_RUNS_ROOT/p2_wave2_eval_summary.json" \
  --out-png "$P2_RUNS_ROOT/p2_wave2_0841_1447_visuals.png"

echo "[p2-wave2-eval] === Safety-Net Upload of p2_wave2_eval_summary.json & visuals to Private HF ==="
"$VENV_PY" - <<'PY_MID_UPLOAD_EVAL'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
api = HfApi(token=token)
runs_root = Path(os.environ["P2_RUNS_ROOT"])

api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(runs_root),
    path_in_repo="phase2_wave2",
    allow_patterns=[
        "p2_wave2_eval_summary.json",
        "p2_wave2_0841_1447_visuals.png",
    ],
    commit_message="Upload Phase 2 Wave 2 unified 5-suite eval summary and visuals",
)
print(f"[p2-wave2-eval] Uploaded eval summary + visuals -> private {repo_id}/phase2_wave2", flush=True)
PY_MID_UPLOAD_EVAL

echo "[p2-wave2-eval] === Running Phase-1C Continuity Evaluation (Best EMA + Final SWA) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_p1c.py" \
  --model "p2_run0_control=$W1_P20_DIR" \
  --model "p2_run3_so2_phys3=$P2_RUNS_ROOT/p2_run3_so2_phys3" \
  --model "p2_run4_so2_ebdual=$P2_RUNS_ROOT/p2_run4_so2_ebdual" \
  --out-json "$P2_RUNS_ROOT/p2_wave2_p1c_continuity.json" \
  --out-png "$P2_RUNS_ROOT/p2_wave2_p1c_continuity.png"

echo "[p2-wave2-eval] === Final Upload of Phase-1C Continuity Artifacts to Private HF ==="
"$VENV_PY" - <<'PY_FINAL_UPLOAD_EVAL'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
api = HfApi(token=token)
runs_root = Path(os.environ["P2_RUNS_ROOT"])

api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(runs_root),
    path_in_repo="phase2_wave2",
    allow_patterns=[
        "p2_wave2_eval_summary.json",
        "p2_wave2_0841_1447_visuals.png",
        "p2_wave2_p1c_continuity.json",
        "p2_wave2_p1c_continuity.png",
    ],
    commit_message="Upload Phase 2 Wave 2 Stage 2C complete 5-suite eval and P1C continuity artifacts",
)
print(f"[p2-wave2-eval] Final eval upload complete -> private {repo_id}/phase2_wave2", flush=True)
PY_FINAL_UPLOAD_EVAL

echo "[p2-wave2-eval] ALL EVAL STEPS COMPLETE."
