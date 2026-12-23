#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P3_EXTRA_ROOT="/content/ink-dataset-p3-extra12"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P3_RUNS_ROOT="/content/runs_p3_w3"
export P3_PRIVATE_DIR="/content/private_scout_w3"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p3_wave3_bundle.tar.gz"
BUNDLE_DIR="/content/p3"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P3_RUNS_ROOT" "$P3_PRIVATE_DIR" "$BUNDLE_DIR"

echo "[p3-wave3] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p3-wave3] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

MANIFEST_JSON="$P3_RUNS_ROOT/phase3_wave2_train_manifest.json"
T3_2_CKPT="$P3_RUNS_ROOT/t3_2_flat_physical256/swa_final.pth"
W3_1_DIR="$P3_RUNS_ROOT/w3_1_adapter_v2"
BACKBONE_CKPT="$P2_BENCH_ROOT/incrop-3d-ink/weights/dinovol_teacher_backbone.pt"
READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
CATALOG_JSON="$BUNDLE_DIR/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json"

if [[ -f "$MANIFEST_JSON" && -f "$T3_2_CKPT" && -f "$READER_V3" && -f "$BACKBONE_CKPT" ]] && ! git -C "$VILLA_DIR" diff --quiet; then
  echo "[p3-wave3] Warm VM detected (manifest + patched $VILLA_DIR + benchmarks ready); skipping re-patch & re-stage!"
  cd "$VILLA_DIR/vesuvius"
  NV_LIBS=$(find "$VILLA_DIR/vesuvius/.venv/lib" -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
  if [[ -n "$NV_LIBS" ]]; then
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
else
  echo "[p3-wave3] Applying clean 6-patch stack (01+03+04+05+06+07) onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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

  echo "[p3-wave3] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are available in venv..."
  uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
  uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

  echo "[p3-wave3] Running Py3.14 Colab verification tests (Turn-4 + Wave-3 harness + scout)..."
  "$VENV_PY" -m pytest \
    "$BUNDLE_DIR/tests/test_phase3_3d_scout.py" \
    "$BUNDLE_DIR/tests/test_phase3_wave3_preflight.py" \
    "$BUNDLE_DIR/tests/test_phase4_coscientist_turn4.py" \
    "$BUNDLE_DIR/tests/test_phase3_wave3_harness.py" \
    -v | tee "$P3_RUNS_ROOT/p3_wave3_colab_pytest.txt"

  echo "[p3-wave3] Restoring Wave-2 T3-2 baseline & any cached Wave-3 artifacts from private $VESUVIUS_HF_REPO..."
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
            "phase3_wave2/t3_2_flat_physical256/train_history.json",
            "phase3_wave3/w3_0_gate_summary.json",
            "phase3_wave3/w3_1_adapter_v2/*.pth",
            "phase3_wave3/w3_1_adapter_v2/train_history.json",
            "phase3_wave3/w3_1_train_history.json",
        ],
    )
)
t32_src = dl_root / "phase3_wave2" / "t3_2_flat_physical256"
if t32_src.exists():
    for p in sorted(t32_src.glob("*")):
        if p.is_file():
            dst = runs_root / "t3_2_flat_physical256" / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
    print(f"[p3-wave3] Restored cached Wave-2 T3-2 from private {repo_id}.", flush=True)

w3_src = dl_root / "phase3_wave3"
if w3_src.exists():
    for p in sorted(w3_src.rglob("*")):
        if p.is_file():
            dst = runs_root / p.relative_to(w3_src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
    print(f"[p3-wave3] Restored any cached Wave-3 checkpoints/summaries from private {repo_id}.", flush=True)
PY_PULL_CKPTS

  echo "[p3-wave3] Staging audited 23-segment ink_9um training corpus + flat & 3D Track-A benchmarks..."
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase3_wave2.py" --out-manifest "$MANIFEST_JSON"
fi

# ---------------------------------------------------------------------------
# Stage 1: W3-0 Fast Zero-Train Diagnostic Gate (~2.0 CU)
# ---------------------------------------------------------------------------
if [[ -f "$P3_RUNS_ROOT/w3_0_gate_summary.json" ]]; then
  echo "[p3-wave3] === Stage 1 (W3-0): Restored cached w3_0_gate_summary.json; skipping! ==="
else
  echo "[p3-wave3] === Stage 1 (W3-0): Zero-Train H4A-4 + tifxyz_robust valid_box A/B + Live Latency Gate ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase3_wave3.py" \
    --stage w3_0 \
    --reader-v3 "$READER_V3" \
    --backbone-ckpt "$BACKBONE_CKPT" \
    --t3-2-ckpt "$T3_2_CKPT" \
    --max-cubes 16 \
    --out-json "$P3_RUNS_ROOT/w3_0_gate_summary.json"

  echo "[p3-wave3] Safety-net upload of W3-0 gate summary -> private $VESUVIUS_HF_REPO/phase3_wave3"
  "$VENV_PY" - <<'PY_UPLOAD_W30'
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
    path_in_repo="phase3_wave3",
    allow_patterns=["w3_0_gate_summary.json", "p3_wave3_colab_pytest.txt"],
    commit_message="Upload Phase 3 Wave 3 Stage 1 W3-0 zero-train diagnostic gate",
)
print(f"[p3-wave3] Uploaded W3-0 gate -> private {repo_id}/phase3_wave3", flush=True)
PY_UPLOAD_W30
fi

# ---------------------------------------------------------------------------
# Stage 2: W3-1 Multi-Wrap Pure-SSL DinoVolTeacherGuidedAdapterV2 Training (~5.1 CU)
# ---------------------------------------------------------------------------
if [[ -f "$W3_1_DIR/swa_final.pth" && -f "$W3_1_DIR/train_history.json" ]]; then
  echo "[p3-wave3] === Stage 2 (W3-1 Train): Restored cached AdapterV2 ($W3_1_DIR/swa_final.pth); skipping! ==="
  cp "$W3_1_DIR/train_history.json" "$P3_RUNS_ROOT/w3_1_train_history.json"
else
  echo "[p3-wave3] === Stage 2 (W3-1 Train): hybrid_70_30 AdapterV2 (4400 steps, B=8, bf16, SWA last 800) ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_train_phase3_wave3.py" \
    --manifest "$MANIFEST_JSON" \
    --backbone-ckpt "$BACKBONE_CKPT" \
    --out-dir "$W3_1_DIR" \
    --steps 4400 \
    --batch-size 8 \
    --teacher-chunk 4 \
    --base-channels 48 \
    --cube96-prob 0.30 \
    --lr 4e-4 \
    --val-every 400 \
    --seed 42

  cp "$W3_1_DIR/train_history.json" "$P3_RUNS_ROOT/w3_1_train_history.json"

  echo "[p3-wave3] Safety-net upload of W3-1 AdapterV2 checkpoints -> private $VESUVIUS_HF_REPO/phase3_wave3"
  "$VENV_PY" - <<'PY_UPLOAD_W31_TRAIN'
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
    path_in_repo="phase3_wave3",
    allow_patterns=[
        "w3_1_adapter_v2/*.pth",
        "w3_1_adapter_v2/train_history.json",
        "w3_1_train_history.json",
    ],
    commit_message="Checkpoint safety-net upload: Phase 3 Wave 3 W3-1 hybrid_70_30 AdapterV2",
)
print(f"[p3-wave3] Uploaded W3-1 checkpoints -> private {repo_id}/phase3_wave3", flush=True)
PY_UPLOAD_W31_TRAIN
fi

# ---------------------------------------------------------------------------
# Stage 3: W3-1 Full 5-Surface Flat + 32-Cube Track-A + 0814 Real-Scroll Eval (~2.8 CU)
# ---------------------------------------------------------------------------
echo "[p3-wave3] === Stage 3 (W3-1 Full Eval): 5-Surface Flat + 32-Cube H4A-4 + FusionV2 + 8-Gate Audit ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase3_wave3.py" \
  --stage w3_1 \
  --reader-v3 "$READER_V3" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --t3-2-ckpt "$T3_2_CKPT" \
  --w3-1-ckpt "$W3_1_DIR/swa_final.pth" \
  --w3-0-json "$P3_RUNS_ROOT/w3_0_gate_summary.json" \
  --max-cubes 16 \
  --out-json "$P3_RUNS_ROOT/p3_wave3_eval_summary.json" \
  --out-cal-json "$P3_RUNS_ROOT/calibration_params_w3.json" \
  --out-png "$P3_RUNS_ROOT/p3_wave3_visuals.png"

echo "[p3-wave3] Uploading Stage 3 W3-1 evaluation artifacts -> private $VESUVIUS_HF_REPO/phase3_wave3"
"$VENV_PY" - <<'PY_UPLOAD_W31_EVAL'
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
    path_in_repo="phase3_wave3",
    allow_patterns=[
        "w3_0_gate_summary.json",
        "p3_wave3_eval_summary.json",
        "calibration_params_w3.json",
        "p3_wave3_visuals.png",
        "p3_wave3_colab_pytest.txt",
        "w3_1_train_history.json",
    ],
    commit_message="Upload Phase 3 Wave 3 W3-1 full real-scroll evaluation & 8-gate summary",
)
print(f"[p3-wave3] Uploaded W3-1 eval artifacts -> private {repo_id}/phase3_wave3", flush=True)
PY_UPLOAD_W31_EVAL

# ---------------------------------------------------------------------------
# Stage 4: 3-Scroll PRIVATE Reserved-Z Pilot v3 (M=2 Fast-Path, ~0.9 CU)
# ---------------------------------------------------------------------------
echo "[p3-wave3] === Stage 4: 3-Scroll PRIVATE Reserved-Z Pilot v3 (PHerc0358, PHerc1447, PHerc1545) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_scout_phase3_wave3_pilot.py" \
  --catalog "$CATALOG_JSON" \
  --eval-summary "$P3_RUNS_ROOT/p3_wave3_eval_summary.json" \
  --scrolls PHerc0358 PHerc1447 PHerc1545 \
  --reader-v3 "$READER_V3" \
  --adapter-ckpt "$W3_1_DIR/swa_final.pth" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --out-dir "$P3_PRIVATE_DIR"

echo "[p3-wave3] Uploading Stage 4 PRIVATE pilot v3 -> private $VESUVIUS_HF_REPO/phase3_private_scout/wave3_pilot"
"$VENV_PY" - <<'PY_UPLOAD_W3_PRIVATE'
import os
from pathlib import Path
from huggingface_hub import HfApi

repo_id = os.environ["VESUVIUS_HF_REPO"]
api = HfApi(token=os.environ.get("HF_TOKEN"))
info = api.repo_info(repo_id=repo_id, repo_type="model")
assert info.private is True, f"Refusing private scout upload: {repo_id} must be private!"
priv_dir = Path(os.environ["P3_PRIVATE_DIR"])
api.upload_folder(
    repo_id=repo_id,
    repo_type="model",
    folder_path=str(priv_dir),
    path_in_repo="phase3_private_scout/wave3_pilot",
    allow_patterns=["private_pilot_summary.json", "private_pilot_*.png"],
    commit_message="Upload PRIVATE Phase 3 Wave 3 laminar-sector reserved-Z pilot v3 (M=2 FusionV2 + H4A-4)",
)
print(f"[p3-wave3] Uploaded PRIVATE pilot v3 -> private {repo_id}/phase3_private_scout/wave3_pilot", flush=True)
PY_UPLOAD_W3_PRIVATE

echo "[p3-wave3] ALL PHASE 3 WAVE 3 STAGES COMPLETE."
