#!/usr/bin/env bash
# Phase 4 Wave-10 Job 2: Gated Lower-2/3 Unread Discovery Pilot (PHerc0813 + PHerc0800, 4+1 bands)
# Requires verified PASS control_gate_manifest.json with matching code & 6-checkpoint SHA-256 digests.
set -euo pipefail

export MPLBACKEND=Agg
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P4_W10_ROOT="/content/runs_p4_w10"
export P4_W10_PRIVATE="/content/private_ribbons_w10"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa_w10"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
BUNDLE_DIR="/content/p4w10"
ALLOWED_HF_REPO="bedraggler/vesuvius-p1-ink-ablation"
CTRL_MANIFEST="$P4_W10_ROOT/control_gate_manifest.json"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "[w10-job2] ERROR: HF_TOKEN environment variable is required (fail closed)." >&2
  exit 2
fi
if [[ "${VESUVIUS_HF_REPO:-$ALLOWED_HF_REPO}" != "$ALLOWED_HF_REPO" ]]; then
  echo "[w10-job2] ERROR: Refusing unexpected VESUVIUS_HF_REPO=${VESUVIUS_HF_REPO:-}." >&2
  exit 2
fi
export VESUVIUS_HF_REPO="$ALLOWED_HF_REPO"

if [[ ! -d "$VILLA_DIR/vesuvius/src" || ! -d "$BUNDLE_DIR/scripts" ]]; then
  echo "[w10-job2] ERROR: Warm Job-1 environment ($VILLA_DIR, $BUNDLE_DIR) missing. Run Job 1 first!" >&2
  exit 2
fi

if [[ ! -f "$CTRL_MANIFEST" ]]; then
  echo "[w10-job2] Pulling control_gate_manifest.json from private $VESUVIUS_HF_REPO..."
  "$VENV_PY" - <<'PY_PULL_CTRL'
import os, pathlib, shutil
from huggingface_hub import HfApi, hf_hub_download

repo = os.environ["VESUVIUS_HF_REPO"]
tok = os.environ["HF_TOKEN"]
api = HfApi(token=tok)
assert api.repo_info(repo_id=repo, repo_type="model").private is True, "Repo must be private!"
src = hf_hub_download(repo_id=repo, repo_type="model", filename="phase4_wave10/control_gate_manifest.json", token=tok)
dst = pathlib.Path(os.environ["P4_W10_ROOT"]) / "control_gate_manifest.json"
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(src, dst)
PY_PULL_CTRL
fi

NV_LIBS=$(find /content/villa/vesuvius/.venv/lib -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
if [[ -n "$NV_LIBS" ]]; then
  export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$VILLA_DIR/vesuvius/src:$VILLA_DIR/dinovol:$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

# Ensure S3 Zarr v3 streaming dependencies are present in the Villa venv
if ! "$VENV_PY" -c "import zarr, s3fs, aiohttp" >/dev/null 2>&1; then
  echo "[w10-job2] Installing missing S3 Zarr v3 deps (zarr, s3fs, aiohttp)..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PY" "zarr>=3,<4" s3fs aiohttp
  else
    "$VENV_PY" -m pip install "zarr>=3,<4" s3fs aiohttp
  fi
fi

CKPT_ROOT="$BUNDLE_DIR/data/phase4_wave7_ckpts"
W7B_DIR="$BUNDLE_DIR/data/phase4_wave7b_runs"

echo "[w10-job2] === Running Gated Lower-2/3 Unread Discovery Pilot (PHerc0813, PHerc0800; 4+1 bands) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/run_phase4_wave10_multiband_pilot.py" \
  --mode unread-discovery \
  --axial-zone lower_two_thirds \
  --bench-root "$P2_BENCH_ROOT" \
  --ckpt-root "$CKPT_ROOT" \
  --wave8-runs "$W7B_DIR" \
  --require-control-pass-json "$CTRL_MANIFEST" \
  --private-out-dir "$P4_W10_PRIVATE" \
  --public-out-json "$P4_W10_ROOT/p4_wave10_multiband_pilot_public.json" \
  --scrolls "PHerc0813,PHerc0800" \
  --arc-mm 38 \
  --max-xy-cells 14 \
  --resume \
  --upload-hf-repo "$VESUVIUS_HF_REPO"

echo "[w10-job2] Packing allowlisted outputs into /content/wave10_job2_unread_results.tar.gz..."
FILE_LIST=$(cd /content && ls \
  runs_p4_w10/p4_wave10_multiband_pilot_public.json \
  private_ribbons_w10/private_wave10_summary_*.json \
  private_ribbons_w10/private_wave10_ribbon_*.png \
  private_ribbons_w10/private_wave10_zoom_*.png 2>/dev/null || true)
if [[ -z "$FILE_LIST" ]]; then
  echo "[w10-job2] ERROR: No allowlisted outputs found to archive!" >&2
  exit 4
fi
# shellcheck disable=SC2086
tar -czf /content/wave10_job2_unread_results.tar.gz -C /content $FILE_LIST

echo "[w10-job2] JOB 2 UNREAD DISCOVERY COMPLETE!"
