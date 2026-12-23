#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P4_W9_ROOT="/content/runs_p4_w9"
export P4_W9_PRIVATE="/content/private_ribbons_w9"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p4_wave9_bundle.tar.gz"
BUNDLE_DIR="/content/p4w9"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P4_W9_ROOT" "$P4_W9_PRIVATE" "$BUNDLE_DIR"

echo "[p4-wave9] GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

CKPT_ROOT="$P4_W9_ROOT/wave7_ckpts"
WORK_DIR="$P4_W9_ROOT/wave8_runs"
SCOUT_JSON="$P4_W9_ROOT/p4_wave9_5scroll_sweep_public.json"
mkdir -p "$CKPT_ROOT" "$WORK_DIR/t3_3_adapter"

if [[ -f "$BUNDLE_DIR/data/phase4_wave7b_runs/t3_3_adapter/swa_final.pth" ]]; then
  cp -f "$BUNDLE_DIR/data/phase4_wave7b_runs/t3_3_adapter/swa_final.pth" "$WORK_DIR/t3_3_adapter/swa_final.pth"
fi

echo "[p4-wave9] Ensuring 6-patch stack on $VILLA_DIR"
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
export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

echo "[p4-wave9] Pulling T3-2 + any completed Wave-9 artifacts from private $VESUVIUS_HF_REPO..."
"$VENV_PY" - <<'PY_PULL_W9'
import os, pathlib, shutil
from huggingface_hub import snapshot_download

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
root = pathlib.Path(os.environ["P4_W9_ROOT"])
priv_dst_root = pathlib.Path(os.environ["P4_W9_PRIVATE"])
dl_root = pathlib.Path(
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        allow_patterns=[
            "phase3_wave2/t3_2_flat_physical256/swa_final.pth",
            "phase4_wave9/**",
            "phase4_private_ribbons/wave9/**",
        ],
    )
)
dst_t32 = root / "wave7_ckpts" / "t3_2_flat_physical256" / "swa_final.pth"
dst_t32.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(dl_root / "phase3_wave2/t3_2_flat_physical256/swa_final.pth", dst_t32)
print(f"[p4-wave9] Restored {dst_t32}", flush=True)

priv_src = dl_root / "phase4_private_ribbons" / "wave9"
if priv_src.exists():
    for p in sorted(priv_src.rglob("*")):
        if not p.is_file():
            continue
        dst = priv_dst_root / p.relative_to(priv_src)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            print(f"[p4-wave9] Resumed {dst}", flush=True)
PY_PULL_W9

echo "[p4-wave9] Staging incrop-3d-ink weights..."
mkdir -p "$P2_BENCH_ROOT"
if [[ ! -f "$P2_BENCH_ROOT/incrop-3d-ink/incrop_3d_ink.py" ]]; then
  git clone --depth 1 https://github.com/Grudgeboy/incrop-3d-ink.git "$P2_BENCH_ROOT/incrop-3d-ink"
fi
for attempt in 1 2 3; do
  if (cd "$P2_BENCH_ROOT/incrop-3d-ink" && "$VENV_PY" fetch_weights.py); then
    break
  fi
  echo "[p4-wave9] fetch_weights.py attempt $attempt failed; retrying in 5s..."
  sleep 5
done

echo "[p4-wave9] === Running Fast FusionV2-b20-3R Sweep: PHerc0211, PHerc0257, PHerc0813, PHerc0826, PHerc1218 ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/run_phase4_wave9_5scroll_sweep.py" \
  --bench-root "$P2_BENCH_ROOT" \
  --ckpt-root "$CKPT_ROOT" \
  --wave8-runs "$WORK_DIR" \
  --private-out-dir "$P4_W9_PRIVATE" \
  --public-out-json "$SCOUT_JSON" \
  --scrolls "PHerc0211,PHerc0257,PHerc0813,PHerc0826,PHerc1218" \
  --arc-mm 38 \
  --n-z-steps 3 \
  --max-xy-cells 14 \
  --resume \
  --upload-hf-repo "$VESUVIUS_HF_REPO"

echo "[p4-wave9] Packing /content/wave9_colab_results.tar.gz..."
tar -czf /content/wave9_colab_results.tar.gz \
  -C /content \
  private_ribbons_w9 \
  runs_p4_w9/p4_wave9_5scroll_sweep_public.json

echo "[p4-wave9] ALL WAVE-9 COLAB STAGES COMPLETE!"
