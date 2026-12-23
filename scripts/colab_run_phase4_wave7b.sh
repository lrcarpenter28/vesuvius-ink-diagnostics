#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P3_EXTRA_ROOT="/content/ink-dataset-p3-extra12"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P4_W7B_ROOT="/content/runs_p4_w7b"
export P4_W7B_PRIVATE="/content/private_ribbons_w7b"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p4_wave7b_bundle.tar.gz"
BUNDLE_DIR="/content/p4w7b"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P4_W7B_ROOT" "$P4_W7B_PRIVATE" "$BUNDLE_DIR"

echo "[p4-wave7b] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p4-wave7b] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

CKPT_ROOT="$P4_W7B_ROOT/wave7_ckpts"
STAGE0_CACHE="$P4_W7B_ROOT/stage0_cache"
WORK_DIR="$P4_W7B_ROOT/neural_runs"
NEURAL_JSON="$P4_W7B_ROOT/p4_wave7b_neural_tournament_summary.json"
SCOUT_JSON="$P4_W7B_ROOT/p4_wave7b_unread_scout_public.json"
mkdir -p "$WORK_DIR" "$CKPT_ROOT"

# Copy any locally trained Wave-7B checkpoints / summaries transferred inside the bundle
if [[ -d "$BUNDLE_DIR/data/phase4_wave7b_runs" ]]; then
  echo "[p4-wave7b] Transferring bundled local Wave-7B checkpoints -> $WORK_DIR"
  cp -rn "$BUNDLE_DIR/data/phase4_wave7b_runs/"* "$WORK_DIR/" 2>/dev/null || cp -r "$BUNDLE_DIR/data/phase4_wave7b_runs/"* "$WORK_DIR/" || true
fi
if [[ -f "$BUNDLE_DIR/reports/phase4_wave7b/p4_wave7b_neural_tournament_summary.json" ]]; then
  echo "[p4-wave7b] Transferring bundled neural tournament summary -> $NEURAL_JSON"
  cp -f "$BUNDLE_DIR/reports/phase4_wave7b/p4_wave7b_neural_tournament_summary.json" "$NEURAL_JSON"
fi

echo "[p4-wave7b] Applying 6-patch stack onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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

echo "[p4-wave7b] Installing helper packages into Py3.14 venv..."
uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"
export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

echo "[p4-wave7b] Running Turn-7 pytest & live CUDA verification on Colab GPU..."
"$VENV_PY" -m pytest "$BUNDLE_DIR/tests/test_phase4_turn7_operators.py" "$BUNDLE_DIR/tests/test_phase4_wave7_calibration.py" -v
"$VENV_PY" "$BUNDLE_DIR/src/vesuvius_lab/turn7_operators.py" --benchmark-cuda --save-json "$P4_W7B_ROOT/turn7_colab_cuda_verification.json"

echo "[p4-wave7b] Restoring T3-2, T3-2b & any newly synced Wave-7B checkpoints from private $VESUVIUS_HF_REPO..."
"$VENV_PY" - <<'PY_PULL_CKPTS'
import os, pathlib, shutil
from huggingface_hub import snapshot_download

repo_id = os.environ["VESUVIUS_HF_REPO"]
token = os.environ.get("HF_TOKEN")
root = pathlib.Path(os.environ["P4_W7B_ROOT"])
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
            "phase4_wave7b/**",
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
    print(f"[p4-wave7b] Restored {dst}", flush=True)

w7b_src = dl_root / "phase4_wave7b"
if w7b_src.exists():
    for p in sorted(w7b_src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(w7b_src)
        if rel.name == "p4_wave7b_neural_tournament_summary.json":
            dst = root / rel.name
        else:
            dst = work_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            print(f"[p4-wave7b] Synced from private HF -> {dst}", flush=True)
PY_PULL_CKPTS

HAVE_PRETRAINED=0
if [[ -f "$WORK_DIR/t3_3_adapter/swa_final.pth" && -f "$WORK_DIR/h7d3_direct_voxel3d/swa_final.pth" ]]; then
  HAVE_PRETRAINED=1
fi

if [[ "$HAVE_PRETRAINED" -eq 1 ]]; then
  echo "[p4-wave7b] Fast benchmark staging only (incrop-3d-ink weights + GT strips; skipping 15 GB training corpus)..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
else
  echo "[p4-wave7b] Full 23-segment zero-leakage corpus + incrop-3d-ink staging..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase3_wave2.py" --out-manifest "$P4_W7B_ROOT/wave7b_manifest.json" --no-upload-cache
fi

if [[ -f "$NEURAL_JSON" && -f "$WORK_DIR/t3_3_adapter/swa_final.pth" && -f "$WORK_DIR/h7d3_direct_voxel3d/swa_final.pth" && -f "$WORK_DIR/h7d2_calibrator1d/h7d2_foldA.pth" ]]; then
  echo "[p4-wave7b] === Fast-Forward: All 3 trained neural modules + 32-cube scorecard transferred! Jumping straight to Stage 7B-4! ==="
else
  echo "[p4-wave7b] === Stage 7B-1 (Colab fast cache): 32-cube Stage-0 geometry + stock reader sheets ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/eval_phase4_wave7b_stage1.py" \
    --bench-root "$P2_BENCH_ROOT" \
    --ckpt-root "$CKPT_ROOT" \
    --cache-dir "$STAGE0_CACHE" \
    --cache-only

  echo "[p4-wave7b] === Stage 7B-2 & 7B-3: Finish H7D-2 & 6-Variant Unseen PHerc0841 Scorecard ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/train_phase4_wave7b_neural.py" \
    --bench-root "$P2_BENCH_ROOT" \
    --stage0-cache "$STAGE0_CACHE" \
    --corpus-root "/content" \
    --work-dir "$WORK_DIR" \
    --out-json "$NEURAL_JSON" \
    --n-cache 2400 \
    --steps-h7d1 6000 \
    --steps-h7d3 6000 \
    --steps-h7d2 1500 \
    --seed 42 \
    --upload-hf-repo "$VESUVIUS_HF_REPO"
fi

echo "[p4-wave7b] === Stage 7B-4: Wide-Area 38mm x 3Z 4-Scroll T7-C (H7A-3) Bilateral Thin-Shell Unread Sweeps & 1.0 vx Zooms ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/run_phase4_wave7b_unread_scout.py" \
  --bench-root "$P2_BENCH_ROOT" \
  --ckpt-root "$CKPT_ROOT" \
  --wave7b-runs "$WORK_DIR" \
  --neural-summary "$NEURAL_JSON" \
  --private-out-dir "$P4_W7B_PRIVATE" \
  --public-out-json "$SCOUT_JSON" \
  --arc-mm 38 \
  --n-z-steps 3 \
  --upload-hf-repo "$VESUVIUS_HF_REPO"

echo "[p4-wave7b] Packing /content/wave7b_colab_results.tar.gz for single-file download..."
tar -czf /content/wave7b_colab_results.tar.gz \
  -C /content \
  private_ribbons_w7b \
  runs_p4_w7b/p4_wave7b_unread_scout_public.json \
  runs_p4_w7b/p4_wave7b_neural_tournament_summary.json \
  runs_p4_w7b/turn7_colab_cuda_verification.json

echo "[p4-wave7b] ALL WAVE-7B COLAB STAGES COMPLETE!"
