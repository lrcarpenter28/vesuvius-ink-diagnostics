#!/usr/bin/env bash
# Phase 4 Wave-10 Job 1: Isolated Pinned Lower-2/3 PHerc1447 (w058) Positive/Negative Control
# Hard-stops on FAILED/out-of-bounds/mutation/privacy errors before ANY unread scroll S3 read.
set -euo pipefail

export MPLBACKEND=Agg
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P4_W10_ROOT="/content/runs_p4_w10"
export P4_W10_PRIVATE="/content/private_ribbons_w10"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa_w10"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
INCROP_PIN_COMMIT="1d6c2bb2cb91495ec5f2242e9f1d2ca6633c406d"
BUNDLE_TAR="/content/p4_wave10_bundle.tar.gz"
BUNDLE_DIR="/content/p4w10"
ALLOWED_HF_REPO="bedraggler/vesuvius-p1-ink-ablation"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "[w10-job1] ERROR: HF_TOKEN environment variable is required (fail closed)." >&2
  exit 2
fi
if [[ "${VESUVIUS_HF_REPO:-$ALLOWED_HF_REPO}" != "$ALLOWED_HF_REPO" ]]; then
  echo "[w10-job1] ERROR: Refusing unexpected VESUVIUS_HF_REPO=${VESUVIUS_HF_REPO:-}." >&2
  exit 2
fi
export VESUVIUS_HF_REPO="$ALLOWED_HF_REPO"

echo "[w10-job1] GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

rm -rf "$BUNDLE_DIR"
mkdir -p "$P4_W10_ROOT" "$P4_W10_PRIVATE" "$BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

# Fresh disposable villa checkout (never reset/clean a shared checkout!)
rm -rf "$VILLA_DIR"
git clone --local /content/villa "$VILLA_DIR"
git -C "$VILLA_DIR" checkout --detach "$VILLA_BASE_COMMIT"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/01_fix_patch_finding_boolean_mask.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/03_feat_coscientist_wave2_stack.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/04_feat_wave3_warmup_lse_regularization.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/05_feat_phase2_warmup_gate_swa_zflip.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/06_feat_phase2_coscientist_antibleed_so2_cldice.patch"
git -C "$VILLA_DIR" apply "$BUNDLE_DIR/patches/07_feat_phase2_stage2c_so2_inorm_hybrid_aug.patch"

NV_LIBS=$(find /content/villa/vesuvius/.venv/lib -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
if [[ -n "$NV_LIBS" ]]; then
  export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$VILLA_DIR/vesuvius/src:$VILLA_DIR/dinovol:$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

# Stage pinned incrop-3d-ink commit & fail loudly if weight fetch fails all 3 attempts
mkdir -p "$P2_BENCH_ROOT"
if [[ ! -d "$P2_BENCH_ROOT/incrop-3d-ink/.git" ]]; then
  git clone https://github.com/Grudgeboy/incrop-3d-ink.git "$P2_BENCH_ROOT/incrop-3d-ink"
fi
git -C "$P2_BENCH_ROOT/incrop-3d-ink" fetch --all --quiet || true
git -C "$P2_BENCH_ROOT/incrop-3d-ink" checkout --detach "$INCROP_PIN_COMMIT"

fetch_ok=0
for attempt in 1 2 3; do
  if (cd "$P2_BENCH_ROOT/incrop-3d-ink" && "$VENV_PY" fetch_weights.py); then
    fetch_ok=1
    break
  fi
  echo "[w10-job1] fetch_weights.py attempt $attempt failed; retrying in 5s..." >&2
  sleep 5
done
if [[ "$fetch_ok" -ne 1 ]]; then
  echo "[w10-job1] ERROR: fetch_weights.py failed after 3 attempts." >&2
  exit 3
fi

# Ensure S3 Zarr v3 streaming dependencies are present in the Villa venv
if ! "$VENV_PY" -c "import zarr, s3fs, aiohttp" >/dev/null 2>&1; then
  echo "[w10-job1] Installing missing S3 Zarr v3 deps (zarr, s3fs, aiohttp)..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PY" "zarr>=3,<4" s3fs aiohttp
  else
    "$VENV_PY" -m pip install "zarr>=3,<4" s3fs aiohttp
  fi
fi

CKPT_ROOT="$BUNDLE_DIR/data/phase4_wave7_ckpts"
W7B_DIR="$BUNDLE_DIR/data/phase4_wave7b_runs"
CTRL_DIR="$BUNDLE_DIR/data/phase3_3d_scout/wave10_control_private"

echo "[w10-job1] === Running Pinned Lower-2/3 PHerc1447 (w058) Control Gate ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/run_phase4_wave10_multiband_pilot.py" \
  --mode control-only \
  --axial-zone lower_two_thirds \
  --bench-root "$P2_BENCH_ROOT" \
  --ckpt-root "$CKPT_ROOT" \
  --wave8-runs "$W7B_DIR" \
  --control-dir "$CTRL_DIR" \
  --control-gate-manifest "$P4_W10_ROOT/control_gate_manifest.json" \
  --private-out-dir "$P4_W10_PRIVATE" \
  --public-out-json "$P4_W10_ROOT/p4_wave10_job1_control_public.json" \
  --upload-hf-repo "$VESUVIUS_HF_REPO"

echo "[w10-job1] Packing allowlisted outputs into /content/wave10_job1_control_results.tar.gz..."
tar -czf /content/wave10_job1_control_results.tar.gz \
  -C /content \
  runs_p4_w10/control_gate_manifest.json \
  runs_p4_w10/p4_wave10_job1_control_public.json \
  private_ribbons_w10/private_wave10_job1_pherc1447_control.png

echo "[w10-job1] JOB 1 CONTROL PASS COMPLETE!"
