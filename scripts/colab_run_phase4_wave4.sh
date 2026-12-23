#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P4_RUNS_ROOT="/content/runs_p4_w4"
export P4_PRIVATE_DIR="/content/private_ribbons_w4"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p4_wave4_bundle.tar.gz"
BUNDLE_DIR="/content/p4"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P4_RUNS_ROOT" "$P4_PRIVATE_DIR" "$BUNDLE_DIR"

echo "[p4-wave4] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p4-wave4] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

T3_2_CKPT="$P4_RUNS_ROOT/t3_2_flat_physical256/swa_final.pth"
BACKBONE_CKPT="$P2_BENCH_ROOT/incrop-3d-ink/weights/dinovol_teacher_backbone.pt"
READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
CATALOG_JSON="$BUNDLE_DIR/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json"

if [[ -f "$T3_2_CKPT" && -f "$READER_V3" && -f "$BACKBONE_CKPT" ]] && ! git -C "$VILLA_DIR" diff --quiet; then
  echo "[p4-wave4] Warm VM detected; reusing patched $VILLA_DIR + checkpoints + benchmarks!"
  cd "$VILLA_DIR/vesuvius"
  NV_LIBS=$(find "$VILLA_DIR/vesuvius/.venv/lib" -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
  if [[ -n "$NV_LIBS" ]]; then
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
else
  echo "[p4-wave4] Applying clean 6-patch stack onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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

  echo "[p4-wave4] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are installed..."
  uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
  uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

  echo "[p4-wave4] Running Py3.14 Colab verification tests (Turn-4/5 + Wave-3/4 harness + scout)..."
  "$VENV_PY" -m pytest \
    "$BUNDLE_DIR/tests/test_phase3_3d_scout.py" \
    "$BUNDLE_DIR/tests/test_phase4_coscientist_turn4.py" \
    "$BUNDLE_DIR/tests/test_phase3_wave3_harness.py" \
    "$BUNDLE_DIR/tests/test_phase4_wave4_sprint.py" \
    -v | tee "$P4_RUNS_ROOT/p4_wave4_colab_pytest.txt"

  echo "[p4-wave4] Restoring cached Wave-2 Fused T3-2 checkpoint from private $VESUVIUS_HF_REPO..."
  "$VENV_PY" - <<'PY_PULL_T32'
import os, pathlib, shutil
from huggingface_hub import snapshot_download

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
runs_root = pathlib.Path(os.environ["P4_RUNS_ROOT"])

dl_root = pathlib.Path(
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        allow_patterns=["phase3_wave2/t3_2_flat_physical256/swa_final.pth"],
    )
)
src = dl_root / "phase3_wave2" / "t3_2_flat_physical256" / "swa_final.pth"
dst = runs_root / "t3_2_flat_physical256" / "swa_final.pth"
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(src, dst)
print(f"[p4-wave4] Restored {src} -> {dst}", flush=True)
PY_PULL_T32

  echo "[p4-wave4] Fast eval-only benchmark staging (incrop-3d-ink + 32-cube GT strips)..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
fi

# ---------------------------------------------------------------------------
# Stage 0: Real-Scroll T5-C (H5C-3) & T5-B (H5B-2) 32-Cube Promotion Gate
# ---------------------------------------------------------------------------
echo "[p4-wave4] === Stage 0: Real-Scroll 32-Cube T5-C & T5-B Promotion Gate ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase4_wave4_gate.py" \
  --reader-v3 "$READER_V3" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --t3-2-ckpt "$T3_2_CKPT" \
  --max-cubes 16 \
  --out-json "$P4_RUNS_ROOT/p4_wave4_gate_summary.json"

echo "[p4-wave4] Uploading Stage 0 gate summary & Colab pytest -> private $VESUVIUS_HF_REPO/phase4_wave4"
"$VENV_PY" - <<'PY_UPLOAD_STAGE0'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
api = HfApi(token=os.environ.get("HF_TOKEN"))
info = api.repo_info(repo_id=repo_id, repo_type="model")
assert info.private is True, f"Refusing upload: {repo_id} must be private!"
runs_root = Path(os.environ["P4_RUNS_ROOT"])
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(runs_root),
    path_in_repo="phase4_wave4",
    allow_patterns=["p4_wave4_gate_summary.json", "p4_wave4_colab_pytest.txt"],
    commit_message="Phase 4 Wave 4 Stage 0: Real-Scroll 32-Cube T5-C & T5-B Promotion Gate",
)
print(f"[p4-wave4] Uploaded Stage 0 artifacts -> private {repo_id}/phase4_wave4", flush=True)
PY_UPLOAD_STAGE0

# ---------------------------------------------------------------------------
# Stage 1 + Stage 2: Full 8-Scroll Multi-Probe Triage + 38 mm Curved Ribbons
# ---------------------------------------------------------------------------
echo "[p4-wave4] === Stage 1+2: 8-Scroll Multi-Probe Triage + 38 mm Narrow-Band Ribbons (H5A-3 + H5B-2) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_run_phase4_wave4_ribbons.py" \
  --catalog "$CATALOG_JSON" \
  --gate-summary "$P4_RUNS_ROOT/p4_wave4_gate_summary.json" \
  --scrolls PHerc1447 PHerc0211 PHerc1545 PHerc0358 PHerc0125 PHerc0257 PHerc0826 PHerc1203 \
  --reader-v3 "$READER_V3" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --adapter-ckpt "$T3_2_CKPT" \
  --private-out-dir "$P4_PRIVATE_DIR" \
  --public-out-json "$P4_RUNS_ROOT/p4_wave4_public_aggregate.json" \
  --arc-length-mm 38.0 \
  --radial-half-band-mm 0.35 \
  --n-z-steps 3 \
  --max-xy-cells 30 \
  --resume \
  --on-scroll-done-upload-hf "$VESUVIUS_HF_REPO"

echo "[p4-wave4] ALL STAGES COMPLETE!"
