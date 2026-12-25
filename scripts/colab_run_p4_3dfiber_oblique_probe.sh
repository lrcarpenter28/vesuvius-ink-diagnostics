#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P4_OUT_DIR="/content/p4_3dfiber_out"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p4_3dfiber_bundle.tar.gz"
BUNDLE_DIR="/content/p4_3dfiber"

rm -rf "$BUNDLE_DIR" "$P4_OUT_DIR"
mkdir -p "$BUNDLE_DIR" "$P4_OUT_DIR"

echo "[p4-3dfiber] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p4-3dfiber] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

if [[ -d "$VILLA_DIR/vesuvius/.venv" ]]; then
  cd "$VILLA_DIR/vesuvius"
  NV_LIBS=$(find "$VILLA_DIR/vesuvius/.venv/lib" -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
  if [[ -n "$NV_LIBS" ]]; then
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi

if [[ ! -f "$P2_BENCH_ROOT/incrop-3d-ink/weights/atlas-mini-h.safetensors" ]]; then
  echo "[p4-3dfiber] Staging public incrop-3d-ink benchmark assets (PHerc1447 + PHerc0841)..."
  uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
  uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
fi

export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts:$VILLA_DIR/vesuvius/src:$VILLA_DIR/dinovol${PYTHONPATH:+:$PYTHONPATH}"

echo "[p4-3dfiber] Running unit tests on Colab GPU..."
"$VENV_PY" -m pytest "$BUNDLE_DIR/tests/test_fiber3d_oblique_probe.py" -v | tee "$P4_OUT_DIR/p4_3dfiber_colab_pytest.txt"

echo "[p4-3dfiber] Running 32-cube zero-retrain 3D fiber-tensor & 5x5 oblique probe..."
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_run_p4_3dfiber_oblique_probe.py" \
  --bench-root "$P2_BENCH_ROOT" \
  --max-cubes 16 \
  --device cuda \
  --out-dir "$P4_OUT_DIR" \
  --seed 10696199

if [[ -n "${VESUVIUS_HF_REPO:-}" ]]; then
  echo "[p4-3dfiber] Uploading coordinate-free outputs -> private $VESUVIUS_HF_REPO/phase4_3dfiber_oblique_probe"
  "$VENV_PY" - <<'PY_UPLOAD'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
api = HfApi(token=os.environ.get("HF_TOKEN"))
info = api.repo_info(repo_id=repo_id, repo_type="model")
assert info.private is True, f"Refusing upload: {repo_id} must be private!"
out_dir = Path(os.environ["P4_OUT_DIR"])
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(out_dir),
    path_in_repo="phase4_3dfiber_oblique_probe",
    commit_message="Phase 4 public 32-cube 3D fiber-tensor & 5x5 oblique probe",
)
print(f"[p4-3dfiber] Uploaded -> private {repo_id}/phase4_3dfiber_oblique_probe", flush=True)
PY_UPLOAD
fi

echo "[p4-3dfiber] ALL STAGES COMPLETE!"
