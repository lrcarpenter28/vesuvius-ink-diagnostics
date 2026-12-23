#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P3_RUNS_ROOT="/content/runs_p3_w1"
export P3_PRIVATE_DIR="/content/private_scout_w1"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p3_wave1_bundle.tar.gz"
BUNDLE_DIR="/content/p3"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P3_RUNS_ROOT" "$P3_PRIVATE_DIR" "$BUNDLE_DIR"

echo "[p3-wave1] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p3-wave1] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

echo "[p3-wave1] Applying 6-patch stack (01 + 03 + 04 + 05 + 06 + 07) cleanly onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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

echo "[p3-wave1] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are available in venv..."
uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

echo "[p3-wave1] Running Py3.14 Colab verification tests on Turn-3 operators & scout utils..."
"$VENV_PY" -m pytest \
  "$BUNDLE_DIR/tests/test_phase3_coscientist_turn3.py" \
  "$BUNDLE_DIR/tests/test_phase3_3d_scout.py" \
  -v | tee "$P3_RUNS_ROOT/p3_wave1_colab_pytest.txt"

echo "[p3-wave1] Staging cached Phase-2 benchmarks + incrop-3d-ink + P1C non-reserved calibration ROIs..."
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"

echo "[p3-wave1] Pulling Phase-2 Wave-2 SteerableSO2 verifier checkpoints from private $VESUVIUS_HF_REPO..."
"$VENV_PY" - <<'PY_PULL_CKPTS'
import os, pathlib, shutil
from huggingface_hub import snapshot_download

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
runs_root = pathlib.Path(os.environ["P3_RUNS_ROOT"])

dl_root = pathlib.Path(
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        allow_patterns=[
            "phase2_wave2/p2_run3_so2_phys3/ckpt_002400.pth",
            "phase2_wave2/p2_run4_so2_ebdual/ckpt_002400.pth",
        ],
    )
)
src_w2 = dl_root / "phase2_wave2"
for p in sorted(src_w2.rglob("*.pth")):
    dst = runs_root / "ckpts" / p.relative_to(src_w2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dst)
print("[p3-wave1] Staged Wave-2 verifier checkpoints cleanly.", flush=True)
PY_PULL_CKPTS

READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
VERIFIER_3="$P3_RUNS_ROOT/ckpts/p2_run3_so2_phys3/ckpt_002400.pth"
VERIFIER_4="$P3_RUNS_ROOT/ckpts/p2_run4_so2_ebdual/ckpt_002400.pth"
CATALOG_JSON="$BUNDLE_DIR/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json"

echo "[p3-wave1] === Stage 1: Turn-3 T3-0 (Pressed-Seam 3D Splat) & T3-1 (Calibrated Fusion) Real-Scroll Verification ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase3_wave1.py" \
  --reader-v3 "$READER_V3" \
  --verifier-3 "$VERIFIER_3" \
  --verifier-4 "$VERIFIER_4" \
  --max-cubes 16 \
  --out-json "$P3_RUNS_ROOT/p3_wave1_eval_summary.json" \
  --out-cal-json "$P3_RUNS_ROOT/calibration_params.json" \
  --out-png "$P3_RUNS_ROOT/p3_wave1_visuals.png"

echo "[p3-wave1] === Mid-Run Safety-Net Upload of Stage 1 Eval Artifacts -> private $VESUVIUS_HF_REPO/phase3_wave1 ==="
"$VENV_PY" - <<'PY_UPLOAD_EVAL'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
api = HfApi(token=token)
info = api.repo_info(repo_id=repo_id, repo_type="model")
assert info.private is True, f"Refusing upload: {repo_id} must be private!"

runs_root = Path(os.environ["P3_RUNS_ROOT"])
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(runs_root),
    path_in_repo="phase3_wave1",
    allow_patterns=[
        "p3_wave1_eval_summary.json",
        "calibration_params.json",
        "p3_wave1_visuals.png",
        "p3_wave1_colab_pytest.txt",
    ],
    commit_message="Upload Phase 3 Wave 1 T3-0/T3-1 real-scroll verification artifacts",
)
print(f"[p3-wave1] Uploaded Stage 1 artifacts -> private {repo_id}/phase3_wave1", flush=True)
PY_UPLOAD_EVAL

echo "[p3-wave1] === Stage 2: 2-Scroll Private Reserved-Z Scouting Pilot (PHerc0358 & PHerc1447, 8x 256^3 each) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_scout_phase3_pilot.py" \
  --catalog "$CATALOG_JSON" \
  --eval-summary "$P3_RUNS_ROOT/p3_wave1_eval_summary.json" \
  --cal-json "$P3_RUNS_ROOT/calibration_params.json" \
  --scrolls PHerc0358 PHerc1447 \
  --reader-v3 "$READER_V3" \
  --verifier-3 "$VERIFIER_3" \
  --verifier-4 "$VERIFIER_4" \
  --out-dir "$P3_PRIVATE_DIR"

echo "[p3-wave1] === Private Upload of Stage 2 Pilot Artifacts -> private $VESUVIUS_HF_REPO/phase3_private_scout ==="
"$VENV_PY" - <<'PY_UPLOAD_PRIVATE'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
api = HfApi(token=token)
info = api.repo_info(repo_id=repo_id, repo_type="model")
assert info.private is True, f"Refusing private scout upload: {repo_id} must be private!"

priv_dir = Path(os.environ["P3_PRIVATE_DIR"])
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(priv_dir),
    path_in_repo="phase3_private_scout",
    allow_patterns=[
        "private_pilot_summary.json",
        "private_pilot_*.png",
    ],
    commit_message="Upload PRIVATE Phase 3 Wave 1 reserved-Z pilot renders (PHerc0358, PHerc1447)",
)
print(f"[p3-wave1] Uploaded PRIVATE pilot artifacts -> private {repo_id}/phase3_private_scout", flush=True)
PY_UPLOAD_PRIVATE

echo "[p3-wave1] ALL PHASE 3 WAVE 1 STEPS COMPLETE."
