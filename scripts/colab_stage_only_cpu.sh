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

echo "[p2-stage-cpu] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

echo "[p2-stage-cpu] Applying 5-patch stack (01 + 03 + 04 + 05 + 06) onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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
echo "[p2-stage-cpu] Ensuring zarr/fsspec/s3fs/safetensors are available in venv..."
uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors

echo "[p2-stage-cpu] Staging Phase-1C continuity segments (iso8um)..."
if [[ ! -f "/content/runs/staging_iso8um_manifest.json" ]]; then
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_isotropic_8um.py"
fi

echo "[p2-stage-cpu] Staging Phase-2 multi-scroll corpus + 0841/1447 benchmarks and uploading private HF cache..."
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py" --skip-incrop

echo "[p2-stage-cpu] CPU STAGING & PRIVATE HF CACHE UPLOAD COMPLETE."
