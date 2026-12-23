#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P3_EXTRA_ROOT="/content/ink-dataset-p3-extra12"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P4_W8_ROOT="/content/runs_p4_w8"
export P4_W8_PRIVATE="/content/private_ribbons_w8"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p4_wave8_bundle.tar.gz"
BUNDLE_DIR="/content/p4w8"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P4_W8_ROOT" "$P4_W8_PRIVATE" "$BUNDLE_DIR"

echo "[p4-wave8] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p4-wave8] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

CKPT_ROOT="$P4_W8_ROOT/wave7_ckpts"
STAGE0_CACHE="$P4_W8_ROOT/stage0_cache"
WORK_DIR="$P4_W8_ROOT/neural_runs"
NEURAL_JSON="$P4_W8_ROOT/p4_wave8_neural_tournament_summary.json"
SCOUT_JSON="$P4_W8_ROOT/p4_wave8_discovery_funnel_public.json"
mkdir -p "$WORK_DIR" "$CKPT_ROOT" "$WORK_DIR/t3_3_adapter"

if [[ -f "$BUNDLE_DIR/data/phase4_wave7b_runs/t3_3_adapter/swa_final.pth" ]]; then
  echo "[p4-wave8] Restoring bundled pre-trained T3-3 checkpoint -> $WORK_DIR/t3_3_adapter/swa_final.pth"
  cp -f "$BUNDLE_DIR/data/phase4_wave7b_runs/t3_3_adapter/swa_final.pth" "$WORK_DIR/t3_3_adapter/swa_final.pth"
fi

echo "[p4-wave8] Applying 6-patch stack onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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

echo "[p4-wave8] Installing helper packages into Py3.14 venv..."
uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"
export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

echo "[p4-wave8] Running Turn-8 & Turn-7 pytest + live Colab CUDA verification..."
"$VENV_PY" -m pytest "$BUNDLE_DIR/tests/test_phase4_turn8_operators.py" "$BUNDLE_DIR/tests/test_phase4_turn7_operators.py" -v
"$VENV_PY" "$BUNDLE_DIR/src/vesuvius_lab/turn8_operators.py" --benchmark-cuda --save-json "$P4_W8_ROOT/turn8_colab_cuda_verification.json"

echo "[p4-wave8] Restoring T3-2, T3-2b & any saved Wave-8 checkpoints from private $VESUVIUS_HF_REPO..."
"$VENV_PY" - <<'PY_PULL_W8'
import os, pathlib, shutil
from huggingface_hub import snapshot_download

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
root = pathlib.Path(os.environ["P4_W8_ROOT"])
ckpt_root = root / "wave7_ckpts"
work_dir = root / "neural_runs"
dl_root = pathlib.Path(
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=token,
        allow_patterns=[
            "phase3_wave2/t3_2_flat_physical256/swa_final.pth",
            "phase3_wave3b/t3_2b_fast_conv3d/best_ema.pth",
            "phase4_wave8/**",
            "phase4_private_ribbons/wave8/**",
        ],
    )
)
for src_rel, dst_rel in (
    ("phase3_wave2/t3_2_flat_physical256/swa_final.pth", "t3_2_flat_physical256/swa_final.pth"),
    ("phase3_wave3b/t3_2b_fast_conv3d/best_ema.pth", "t3_2b_fast_conv3d/best_ema.pth"),
):
    dst = ckpt_root / dst_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dl_root / src_rel, dst)
    print(f"[p4-wave8] Restored {dst}", flush=True)

w8_src = dl_root / "phase4_wave8"
if w8_src.exists():
    for p in sorted(w8_src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(w8_src)
        if rel.name == "p4_wave8_neural_tournament_summary.json":
            dst = root / rel.name
        elif rel.name == "p4_wave8_discovery_funnel_public.json":
            dst = root / rel.name
        else:
            dst = work_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            print(f"[p4-wave8] Synced from private HF -> {dst}", flush=True)

priv_src = dl_root / "phase4_private_ribbons" / "wave8"
priv_dst_root = pathlib.Path(os.environ["P4_W8_PRIVATE"])
if priv_src.exists():
    for p in sorted(priv_src.rglob("*")):
        if not p.is_file():
            continue
        dst = priv_dst_root / p.relative_to(priv_src)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            print(f"[p4-wave8] Restored completed scroll artifact -> {dst}", flush=True)
PY_PULL_W8

HAVE_ALL_NEURAL=0
if [[ -f "$NEURAL_JSON" && -f "$WORK_DIR/h8b3_direct_voxel3d_v2/swa_final.pth" && -f "$WORK_DIR/h8c3_calibrator1d_v2/h8c3_foldA.pth" && -f "$WORK_DIR/h8c3_calibrator1d_v2/h8c3_foldB.pth" ]]; then
  HAVE_ALL_NEURAL=1
fi

if [[ "$HAVE_ALL_NEURAL" -eq 1 ]]; then
  echo "[p4-wave8] Neural checkpoints present — staging incrop-3d-ink weights only (skipping 23-seg corpus & 971-file GT download)..."
  mkdir -p "$P2_BENCH_ROOT"
  if [[ ! -f "$P2_BENCH_ROOT/incrop-3d-ink/incrop_3d_ink.py" ]]; then
    git clone --depth 1 https://github.com/Grudgeboy/incrop-3d-ink.git "$P2_BENCH_ROOT/incrop-3d-ink"
  fi
  for attempt in 1 2 3; do
    if (cd "$P2_BENCH_ROOT/incrop-3d-ink" && "$VENV_PY" fetch_weights.py); then
      break
    fi
    echo "[p4-wave8] fetch_weights.py attempt $attempt failed; retrying in 5s..."
    sleep 5
  done
  echo "[p4-wave8] === Resuming directly into Discovery Funnel! ==="
else
  echo "[p4-wave8] Full 23-segment zero-leakage corpus + incrop-3d-ink staging..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase3_wave2.py" --out-manifest "$P4_W8_ROOT/wave8_manifest.json" --no-upload-cache
  echo "[p4-wave8] === Stage 8-0: 32-cube Stage-0 geometry + stock reader sheet cache ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/eval_phase4_wave7b_stage1.py" \
    --bench-root "$P2_BENCH_ROOT" \
    --ckpt-root "$CKPT_ROOT" \
    --cache-dir "$STAGE0_CACHE" \
    --cache-only

  echo "[p4-wave8] === Stages 8-1..8-4: SO(3) Pyramid Cache + H8B-3 + H8C-3 + 5-Variant Unseen PHerc0841 Scorecard ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/train_phase4_wave8_neural.py" \
    --bench-root "$P2_BENCH_ROOT" \
    --stage0-cache "$STAGE0_CACHE" \
    --corpus-root "/content" \
    --work-dir "$WORK_DIR" \
    --t33-ckpt "$WORK_DIR/t3_3_adapter/swa_final.pth" \
    --out-json "$NEURAL_JSON" \
    --n-cache 1400 \
    --steps-h8b3 8000 \
    --steps-h8c3 2000 \
    --seed 42 \
    --upload-hf-repo "$VESUVIUS_HF_REPO"
fi

echo "[p4-wave8] === Stage 8-5: 3-Stage Discovery Funnel Across PHerc0268, PHerc0800, PHerc1203, PHerc0191 ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/run_phase4_wave8_discovery_funnel.py" \
  --bench-root "$P2_BENCH_ROOT" \
  --ckpt-root "$CKPT_ROOT" \
  --wave8-runs "$WORK_DIR" \
  --neural-summary "$NEURAL_JSON" \
  --private-out-dir "$P4_W8_PRIVATE" \
  --public-out-json "$SCOUT_JSON" \
  --scrolls "PHerc0268,PHerc0800,PHerc1203,PHerc0191" \
  --arc-mm 38 \
  --n-z-steps 3 \
  --max-xy-cells 14 \
  --resume \
  --upload-hf-repo "$VESUVIUS_HF_REPO"

echo "[p4-wave8] Packing /content/wave8_colab_results.tar.gz for single-file download..."
tar -czf /content/wave8_colab_results.tar.gz \
  -C /content \
  private_ribbons_w8 \
  runs_p4_w8/p4_wave8_discovery_funnel_public.json \
  runs_p4_w8/p4_wave8_neural_tournament_summary.json \
  runs_p4_w8/turn8_colab_cuda_verification.json

echo "[p4-wave8] ALL WAVE-8 COLAB STAGES COMPLETE!"
