#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P3_RUNS_ROOT="/content/runs_p3_w3c"
export P3_PRIVATE_DIR="/content/private_scout_w3c"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p3_wave3c_bundle.tar.gz"
BUNDLE_DIR="/content/p3"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P3_RUNS_ROOT" "$P3_PRIVATE_DIR" "$BUNDLE_DIR"

echo "[p3-wave3c] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p3-wave3c] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

T3_2_CKPT="$P3_RUNS_ROOT/t3_2_flat_physical256/swa_final.pth"
T3_2B_DIR="$P3_RUNS_ROOT/t3_2b_fast_conv3d"
BACKBONE_CKPT="$P2_BENCH_ROOT/incrop-3d-ink/weights/dinovol_teacher_backbone.pt"
READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
CATALOG_JSON="$BUNDLE_DIR/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json"

if [[ -f "$T3_2_CKPT" && -f "$READER_V3" && -f "$BACKBONE_CKPT" && -d "$P1C_EVAL_MASKS_DIR" ]] && ! git -C "$VILLA_DIR" diff --quiet; then
  echo "[p3-wave3c] Warm VM detected (patched $VILLA_DIR + checkpoints + eval benchmarks ready); skipping re-patch & re-stage!"
  cd "$VILLA_DIR/vesuvius"
  NV_LIBS=$(find "$VILLA_DIR/vesuvius/.venv/lib" -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
  if [[ -n "$NV_LIBS" ]]; then
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
else
  echo "[p3-wave3c] Applying clean 6-patch stack (01+03+04+05+06+07) onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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

  echo "[p3-wave3c] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are available in venv..."
  uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
  uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

  echo "[p3-wave3c] Running Py3.14 Colab verification tests (Turn-4 + Wave-3/3B/3C harness + scout)..."
  "$VENV_PY" -m pytest \
    "$BUNDLE_DIR/tests/test_phase3_3d_scout.py" \
    "$BUNDLE_DIR/tests/test_phase3_wave3_preflight.py" \
    "$BUNDLE_DIR/tests/test_phase4_coscientist_turn4.py" \
    "$BUNDLE_DIR/tests/test_phase3_wave3_harness.py" \
    -v | tee "$P3_RUNS_ROOT/p3_wave3c_colab_pytest.txt"

  echo "[p3-wave3c] Restoring cached Wave-2 T3-2 & Wave-3B T3-2b checkpoints from private $VESUVIUS_HF_REPO..."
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
            "phase3_wave2/t3_2_flat_physical256/swa_final.pth",
            "phase3_wave3b/t3_2b_fast_conv3d/best_ema.pth",
            "phase3_wave3b/t3_2b_fast_conv3d/swa_final.pth",
        ],
    )
)
for sub_src, sub_dst in (
    (dl_root / "phase3_wave2" / "t3_2_flat_physical256", runs_root / "t3_2_flat_physical256"),
    (dl_root / "phase3_wave3b" / "t3_2b_fast_conv3d", runs_root / "t3_2b_fast_conv3d"),
):
    if sub_src.exists():
        sub_dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(sub_src.glob("*.pth")):
            shutil.copy2(p, sub_dst / p.name)
            print(f"[p3-wave3c] Restored {p.relative_to(dl_root)} -> {sub_dst / p.name}", flush=True)
PY_PULL_CKPTS

  echo "[p3-wave3c] Fast eval-only benchmark staging (phase2_cache + incrop-3d-ink; skipping extra12 training corpus)..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
  if [[ ! -d "$P1C_EVAL_MASKS_DIR" ]]; then
    echo "[p3-wave3c] Staging P1C embargo masks..."
    "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_isotropic_8um.py"
  fi
fi

# ---------------------------------------------------------------------------
# Stage 1: W3-C Full Eval (Fused SteerableSO2 T3-2 Champion + T3-2b best_ema + Adaptive d_gap(u,v))
# ---------------------------------------------------------------------------
echo "[p3-wave3c] === Stage 1 (W3-C Full Eval): Zero-Retrain Fused T3-2 + T3-2b best_ema + Adaptive d_gap(u,v) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase3_wave3.py" \
  --stage w3_c \
  --reader-v3 "$READER_V3" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --t3-2-ckpt "$T3_2_CKPT" \
  --t3-2b-best-ckpt "$T3_2B_DIR/best_ema.pth" \
  --t3-2b-ckpt "$T3_2B_DIR/swa_final.pth" \
  --max-cubes 16 \
  --out-json "$P3_RUNS_ROOT/p3_wave3c_eval_summary.json" \
  --out-cal-json "$P3_RUNS_ROOT/calibration_params_w3c.json" \
  --out-png "$P3_RUNS_ROOT/p3_wave3c_visuals.png"

echo "[p3-wave3c] Uploading Stage 1 W3-C evaluation artifacts -> private $VESUVIUS_HF_REPO/phase3_wave3c"
"$VENV_PY" - <<'PY_UPLOAD_W3C_EVAL'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
api = HfApi(token=os.environ.get("HF_TOKEN"))
info = api.repo_info(repo_id=repo_id, repo_type="model")
assert info.private is True, f"Refusing upload: {repo_id} must be private!"
runs_root = Path(os.environ["P3_RUNS_ROOT"])
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(runs_root),
    path_in_repo="phase3_wave3c",
    allow_patterns=[
        "p3_wave3c_eval_summary.json",
        "calibration_params_w3c.json",
        "p3_wave3c_visuals.png",
        "p3_wave3c_colab_pytest.txt",
    ],
    commit_message="Phase 3 Wave 3C: Zero-Retrain Fused SteerableSO2 T3-2 Champion & Adaptive d_gap(u,v) Eval",
)
print(f"[p3-wave3c] Uploaded W3-C eval artifacts -> private {repo_id}/phase3_wave3c", flush=True)
PY_UPLOAD_W3C_EVAL

# ---------------------------------------------------------------------------
# Stage 2: Private 3-Scroll Reserved-Z Pilot v3c (Fused T3-2 SO(2) Champion)
# ---------------------------------------------------------------------------
echo "[p3-wave3c] === Stage 2 (Private 3-Scroll Pilot v3c): Fused T3-2 SO(2) on PHerc0358/1447/1545 ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_scout_phase3_wave3_pilot.py" \
  --catalog "$CATALOG_JSON" \
  --reader-v3 "$READER_V3" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --adapter-ckpt "$T3_2_CKPT" \
  --eval-summary "$P3_RUNS_ROOT/p3_wave3c_eval_summary.json" \
  --scrolls PHerc0358 PHerc1447 PHerc1545 \
  --out-dir "$P3_PRIVATE_DIR"

echo "[p3-wave3c] Uploading Stage 2 Private Pilot v3c -> private $VESUVIUS_HF_REPO/phase3_private_scout/wave3c_pilot"
"$VENV_PY" - <<'PY_UPLOAD_PILOT_W3C'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
api = HfApi(token=os.environ.get("HF_TOKEN"))
info = api.repo_info(repo_id=repo_id, repo_type="model")
assert info.private is True, f"Refusing private pilot upload: {repo_id} must be private!"
pdir = Path(os.environ["P3_PRIVATE_DIR"])
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(pdir),
    path_in_repo="phase3_private_scout/wave3c_pilot",
    commit_message="Private Phase 3 Wave 3C Reserved-Z Pilot v3c (Fused T3-2 SO2, PHerc0358/1447/1545)",
)
print(f"[p3-wave3c] Uploaded Private Pilot v3c -> private {repo_id}/phase3_private_scout/wave3c_pilot", flush=True)
PY_UPLOAD_PILOT_W3C

echo "[p3-wave3c] ALL STAGES COMPLETE!"
