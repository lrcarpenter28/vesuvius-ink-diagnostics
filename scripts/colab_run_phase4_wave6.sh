#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P4_RUNS_ROOT="/content/runs_p4_w6"
export P4_PRIVATE_DIR="/content/private_zooms_w6"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p4_wave6_bundle.tar.gz"
BUNDLE_DIR="/content/p4"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P4_RUNS_ROOT" "$P4_PRIVATE_DIR" "$BUNDLE_DIR"

echo "[p4-wave6] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p4-wave6] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

T3_2_CKPT="$P4_RUNS_ROOT/t3_2_flat_physical256/swa_final.pth"
T3_2B_CKPT="$P4_RUNS_ROOT/t3_2b_fast_conv3d/best_ema.pth"
BACKBONE_CKPT="$P2_BENCH_ROOT/incrop-3d-ink/weights/dinovol_teacher_backbone.pt"
READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
CATALOG_JSON="$BUNDLE_DIR/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json"
TARGETS_JSON="$BUNDLE_DIR/wave6_private_targets.json"
TARGETS_NPZ="$BUNDLE_DIR/wave6_private_targets.npz"

if [[ -f "$T3_2_CKPT" && -f "$T3_2B_CKPT" && -f "$READER_V3" && -f "$BACKBONE_CKPT" ]] && ! git -C "$VILLA_DIR" diff --quiet; then
  echo "[p4-wave6] Warm VM detected; reusing patched $VILLA_DIR + 3-reader checkpoints + benchmarks!"
  cd "$VILLA_DIR/vesuvius"
  NV_LIBS=$(find "$VILLA_DIR/vesuvius/.venv/lib" -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
  if [[ -n "$NV_LIBS" ]]; then
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
else
  echo "[p4-wave6] Applying clean 6-patch stack onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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

  echo "[p4-wave6] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are installed..."
  uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
  uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

  echo "[p4-wave6] Running Py3.14 Colab 6-suite verification pytest..."
  "$VENV_PY" -m pytest     "$BUNDLE_DIR/tests/test_phase3_3d_scout.py"     "$BUNDLE_DIR/tests/test_phase4_coscientist_turn4.py"     "$BUNDLE_DIR/tests/test_phase3_wave3_harness.py"     "$BUNDLE_DIR/tests/test_phase4_wave4_sprint.py"     "$BUNDLE_DIR/tests/test_phase4_wave5_elliptical.py"     "$BUNDLE_DIR/tests/test_phase4_wave6_hotspot_zoom.py"     -v | tee "$P4_RUNS_ROOT/p4_wave6_colab_pytest.txt"

  echo "[p4-wave6] Running Turn-6 live CUDA benchmark on Colab GPU..."
  "$VENV_PY" "$BUNDLE_DIR/src/vesuvius_lab/turn6_operators.py"     --benchmark-cuda     --save-json "$P4_RUNS_ROOT/turn6_colab_verification.json"

  echo "[p4-wave6] Restoring cached T3-2 (SO2 SWA) & T3-2b (FastConv3D EMA) checkpoints from private $VESUVIUS_HF_REPO..."
  "$VENV_PY" - <<'PY_PULL_CKPTS'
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
        allow_patterns=[
            "phase3_wave2/t3_2_flat_physical256/swa_final.pth",
            "phase3_wave3b/t3_2b_fast_conv3d/best_ema.pth",
        ],
    )
)
pairs = [
    ("phase3_wave2/t3_2_flat_physical256/swa_final.pth", "t3_2_flat_physical256/swa_final.pth"),
    ("phase3_wave3b/t3_2b_fast_conv3d/best_ema.pth", "t3_2b_fast_conv3d/best_ema.pth"),
]
for rel_src, rel_dst in pairs:
    src = dl_root / rel_src
    dst = runs_root / rel_dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"[p4-wave6] Restored {src} -> {dst}", flush=True)
PY_PULL_CKPTS

  echo "[p4-wave6] Fast eval-only benchmark staging (incrop-3d-ink + 32-cube GT strips)..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
fi

# ---------------------------------------------------------------------------
# Stage 0: Real-Scroll 32-Cube 3-Reader T6-C Epistemic Consensus Gate
# ---------------------------------------------------------------------------
if [[ -f "$P4_RUNS_ROOT/p4_wave6_gate_summary.json" ]]; then
  echo "[p4-wave6] Warm Stage 0 gate summary exists -> reusing $P4_RUNS_ROOT/p4_wave6_gate_summary.json"
else
  echo "[p4-wave6] === Stage 0: Real-Scroll 32-Cube 3-Reader T6-C Consensus Gate ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase4_wave6_gate.py"     --reader-v3 "$READER_V3"     --backbone-ckpt "$BACKBONE_CKPT"     --t3-2-ckpt "$T3_2_CKPT"     --t3-2b-ckpt "$T3_2B_CKPT"     --canvas-pad-mode none     --max-cubes 16     --out-json "$P4_RUNS_ROOT/p4_wave6_gate_summary.json"

  echo "[p4-wave6] Uploading Stage 0 gate summary + Turn-6 Colab verification -> private $VESUVIUS_HF_REPO/phase4_wave6"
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
    path_in_repo="phase4_wave6",
    allow_patterns=[
        "p4_wave6_gate_summary.json",
        "turn6_colab_verification.json",
        "p4_wave6_colab_pytest.txt",
    ],
    commit_message="Phase 4 Wave 6 Stage 0: 32-Cube 3-Reader T6-C Gate & Turn-6 Colab Verification",
)
print(f"[p4-wave6] Uploaded Stage 0 artifacts -> private {repo_id}/phase4_wave6", flush=True)
PY_UPLOAD_STAGE0
fi

# ---------------------------------------------------------------------------
# Stage 1: Targeted 6-Window Multi-Reader (T6-C) & Micro-Surface (T6-A/T6-B) Zoom
# ---------------------------------------------------------------------------
echo "[p4-wave6] === Stage 1: 6-Window Multi-Reader T6-C + Bilateral CT-Only T6-A + 3D T6-B Zoom ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_run_phase4_wave6_zoom.py"   --catalog "$CATALOG_JSON"   --targets-json "$TARGETS_JSON"   --targets-npz "$TARGETS_NPZ"   --gate-summary "$P4_RUNS_ROOT/p4_wave6_gate_summary.json"   --reader-v3 "$READER_V3"   --backbone-ckpt "$BACKBONE_CKPT"   --t3-2-ckpt "$T3_2_CKPT"   --t3-2b-ckpt "$T3_2B_CKPT"   --canvas-pad-mode none   --private-out-dir "$P4_PRIVATE_DIR"   --public-out-json "$P4_RUNS_ROOT/p4_wave6_public_aggregate.json"   --resume   --on-window-done-upload-hf "$VESUVIUS_HF_REPO"

echo "[p4-wave6] Final upload of phase4_wave6 summary artifacts -> private $VESUVIUS_HF_REPO/phase4_wave6"
"$VENV_PY" - <<'PY_UPLOAD_FINAL'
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
    path_in_repo="phase4_wave6",
    allow_patterns=[
        "p4_wave6_gate_summary.json",
        "p4_wave6_public_aggregate.json",
        "turn6_colab_verification.json",
        "p4_wave6_colab_pytest.txt",
    ],
    commit_message="Phase 4 Wave 6 COMPLETE: Stage-0 Gate + Stage-1 6-Window Multi-Reader Zoom",
)
print(f"[p4-wave6] Final upload complete -> private {repo_id}/phase4_wave6", flush=True)
PY_UPLOAD_FINAL

echo "[p4-wave6] ALL STAGES COMPLETE!"
