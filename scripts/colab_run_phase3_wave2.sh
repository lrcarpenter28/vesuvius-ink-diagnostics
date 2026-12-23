#!/usr/bin/env bash
set -euo pipefail

export MPLBACKEND=Agg
export P1C_DATA_ROOT="/content/ink-dataset-iso8um"
export P1C_EVAL_MASKS_DIR="/content/eval_masks_iso8um"
export P2_DATA_ROOT="/content/ink-dataset-p2"
export P3_EXTRA_ROOT="/content/ink-dataset-p3-extra12"
export P2_BENCH_ROOT="/content/benchmarks_p2"
export P3_RUNS_ROOT="/content/runs_p3_w2"
export P3_PRIVATE_DIR="/content/private_scout_w2"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

VILLA_DIR="/content/villa"
VENV_PY="/content/villa/vesuvius/.venv/bin/python"
VILLA_BASE_COMMIT="f182f60bde294c50583515b7a1e97e44386af848"
BUNDLE_TAR="/content/p3_wave2_bundle.tar.gz"
BUNDLE_DIR="/content/p3"

rm -rf "$BUNDLE_DIR"
mkdir -p "$P3_RUNS_ROOT" "$P3_PRIVATE_DIR" "$BUNDLE_DIR"

echo "[p3-wave2] GPU Hardware:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "[p3-wave2] Unpacking $BUNDLE_TAR -> $BUNDLE_DIR"
tar -xzf "$BUNDLE_TAR" -C "$BUNDLE_DIR"

MANIFEST_JSON="$P3_RUNS_ROOT/phase3_wave2_train_manifest.json"
VERIFIER_3_CHECK="$P3_RUNS_ROOT/ckpts/p2_run3_so2_phys3/ckpt_002400.pth"

if [[ -f "$MANIFEST_JSON" && -f "$VERIFIER_3_CHECK" ]] && ! git -C "$VILLA_DIR" diff --quiet; then
  echo "[p3-wave2] Warm VM detected ($MANIFEST_JSON + patched $VILLA_DIR present); skipping re-patch & re-stage!"
  cd "$VILLA_DIR/vesuvius"
  NV_LIBS=$(find "$VILLA_DIR/vesuvius/.venv/lib" -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd: -)
  if [[ -n "$NV_LIBS" ]]; then
    export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"
else
  echo "[p3-wave2] Applying 6-patch stack (01 + 03 + 04 + 05 + 06 + 07) cleanly onto $VILLA_DIR ($VILLA_BASE_COMMIT)"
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

  echo "[p3-wave2] Ensuring zarr/fsspec/s3fs/safetensors/numba/opencv/dinovol_2 are available in venv..."
  uv pip install --python "$VENV_PY" --quiet zarr fsspec s3fs safetensors numba opencv-python-headless
  uv pip install --python "$VENV_PY" --quiet --no-deps -e "$VILLA_DIR/dinovol"

  export PYTHONPATH="$BUNDLE_DIR/src:$BUNDLE_DIR/scripts${PYTHONPATH:+:$PYTHONPATH}"

  echo "[p3-wave2] Running Py3.14 Colab verification tests (Turn-3 operators, scout, Wave-2 harness)..."
  "$VENV_PY" -m pytest \
    "$BUNDLE_DIR/tests/test_phase3_coscientist_turn3.py" \
    "$BUNDLE_DIR/tests/test_phase3_3d_scout.py" \
    "$BUNDLE_DIR/tests/test_phase3_wave2_harness.py" \
    -v | tee "$P3_RUNS_ROOT/p3_wave2_colab_pytest.txt"

  echo "[p3-wave2] Pulling Phase-2 Wave-2 SteerableSO2 verifier checkpoints + any completed Wave-2 adapters from private $VESUVIUS_HF_REPO..."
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
            "phase2_wave2/p2_run3_so2_phys3/ckpt_002400.pth",
            "phase2_wave2/p2_run4_so2_ebdual/ckpt_002400.pth",
            "phase3_wave2/t3_2_flat_physical256/*.pth",
            "phase3_wave2/t3_2_flat_physical256/train_history.json",
            "phase3_wave2/t3_3_cyl144_physical256/*.pth",
            "phase3_wave2/t3_3_cyl144_physical256/train_history.json",
            "phase3_wave2/phase3_wave2_train_manifest.json",
        ],
    )
)
src_w2 = dl_root / "phase2_wave2"
if src_w2.exists():
    for p in sorted(src_w2.rglob("*.pth")):
        dst = runs_root / "ckpts" / p.relative_to(src_w2)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
src_p3 = dl_root / "phase3_wave2"
if src_p3.exists():
    man_src = src_p3 / "phase3_wave2_train_manifest.json"
    if man_src.is_file():
        shutil.copy2(man_src, runs_root / "phase3_wave2_train_manifest.json")
    for sub in ("t3_2_flat_physical256", "t3_3_cyl144_physical256"):
        sub_src = src_p3 / sub
        if sub_src.exists():
            for p in sorted(sub_src.glob("*")):
                if p.is_file():
                    dst = runs_root / sub / p.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)
            print(f"[p3-wave2] Restored cached {sub} artifacts from private {repo_id}.", flush=True)
print("[p3-wave2] Staged Wave-2 verifier + cached adapter checkpoints cleanly.", flush=True)
PY_PULL_CKPTS

  if [[ -f "$P3_RUNS_ROOT/t3_2_flat_physical256/swa_final.pth" && -f "$P3_RUNS_ROOT/t3_3_cyl144_physical256/swa_final.pth" ]]; then
    echo "[p3-wave2] Both T3-2 & T3-3 checkpoints restored from private HF; staging evaluation benchmarks only (skipping 2.31 GB extra12 training corpus)..."
    "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase2.py"
    if [[ ! -d "$P1C_EVAL_MASKS_DIR" ]]; then
      "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_isotropic_8um.py"
    fi
  else
    echo "[p3-wave2] Staging all 23 audited non-reserved ink_9um segments + flat/3D benchmarks..."
    "$VENV_PY" "$BUNDLE_DIR/scripts/colab_stage_phase3_wave2.py" --out-manifest "$MANIFEST_JSON"
  fi
fi

BACKBONE_CKPT="$P2_BENCH_ROOT/incrop-3d-ink/weights/dinovol_teacher_backbone.pt"
READER_V3="$P2_BENCH_ROOT/incrop-3d-ink/weights/reader-v3.pth"
VERIFIER_3="$P3_RUNS_ROOT/ckpts/p2_run3_so2_phys3/ckpt_002400.pth"
VERIFIER_4="$P3_RUNS_ROOT/ckpts/p2_run4_so2_ebdual/ckpt_002400.pth"
CATALOG_JSON="$BUNDLE_DIR/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json"

T3_2_DIR="$P3_RUNS_ROOT/t3_2_flat_physical256"
T3_3_DIR="$P3_RUNS_ROOT/t3_3_cyl144_physical256"

if [[ -f "$T3_2_DIR/swa_final.pth" && -f "$T3_2_DIR/train_history.json" ]]; then
  echo "[p3-wave2] === Stage 1A: Restored completed T3-2 ($T3_2_DIR/swa_final.pth) from private HF; skipping re-training! ==="
  cp "$T3_2_DIR/train_history.json" "$P3_RUNS_ROOT/t3_2_train_history.json"
else
  echo "[p3-wave2] === Stage 1A: Training T3-2 (H3B1-B flat_physical256, 3200 steps, B=8, 23 segments) ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_train_phase3_wave2.py" \
    --mode flat_physical256 \
    --manifest "$MANIFEST_JSON" \
    --backbone-ckpt "$BACKBONE_CKPT" \
    --out-dir "$T3_2_DIR" \
    --steps 3200 \
    --batch-size 8 \
    --teacher-chunk 4 \
    --base-channels 48 \
    --lr 4e-4 \
    --val-every 400 \
    --seed 42

  cp "$T3_2_DIR/train_history.json" "$P3_RUNS_ROOT/t3_2_train_history.json"

  echo "[p3-wave2] Mid-run safety-net upload of T3-2 -> private $VESUVIUS_HF_REPO/phase3_wave2"
  "$VENV_PY" - <<'PY_UPLOAD_T32'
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
    path_in_repo="phase3_wave2",
    allow_patterns=[
        "t3_2_flat_physical256/*.pth",
        "t3_2_flat_physical256/train_history.json",
        "t3_2_train_history.json",
        "phase3_wave2_train_manifest.json",
        "p3_wave2_colab_pytest.txt",
    ],
    commit_message="Checkpoint safety-net upload: Phase 3 Wave 2 T3-2 flat_physical256",
)
print(f"[p3-wave2] Uploaded T3-2 -> private {repo_id}/phase3_wave2", flush=True)
PY_UPLOAD_T32
fi

if [[ -f "$T3_3_DIR/swa_final.pth" && -f "$T3_3_DIR/train_history.json" ]]; then
  echo "[p3-wave2] === Stage 1B: Restored completed T3-3 ($T3_3_DIR/swa_final.pth) from private HF; skipping re-training! ==="
  cp "$T3_3_DIR/train_history.json" "$P3_RUNS_ROOT/t3_3_train_history.json"
else
  echo "[p3-wave2] === Stage 1B: Training T3-3 (H3B1-C cyl144_physical256, 3200 steps, B=8, 23 segments) ==="
  "$VENV_PY" "$BUNDLE_DIR/scripts/colab_train_phase3_wave2.py" \
    --mode cyl144_physical256 \
    --manifest "$MANIFEST_JSON" \
    --backbone-ckpt "$BACKBONE_CKPT" \
    --out-dir "$T3_3_DIR" \
    --steps 3200 \
    --batch-size 8 \
    --teacher-chunk 4 \
    --base-channels 48 \
    --lr 4e-4 \
    --val-every 400 \
    --seed 42

  cp "$T3_3_DIR/train_history.json" "$P3_RUNS_ROOT/t3_3_train_history.json"

  echo "[p3-wave2] Mid-run safety-net upload of T3-3 -> private $VESUVIUS_HF_REPO/phase3_wave2"
  "$VENV_PY" - <<'PY_UPLOAD_T33'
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
    path_in_repo="phase3_wave2",
    allow_patterns=[
        "t3_3_cyl144_physical256/*.pth",
        "t3_3_cyl144_physical256/train_history.json",
        "t3_3_train_history.json",
    ],
    commit_message="Checkpoint safety-net upload: Phase 3 Wave 2 T3-3 cyl144_physical256",
)
print(f"[p3-wave2] Uploaded T3-3 -> private {repo_id}/phase3_wave2", flush=True)
PY_UPLOAD_T33
fi

echo "[p3-wave2] === Stage 1C: Unified T3-0b 6-Preset Splat + T3-2/T3-3/T3-4 Real-Scroll Evaluation ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_eval_phase3_wave2.py" \
  --reader-v3 "$READER_V3" \
  --verifier-3 "$VERIFIER_3" \
  --verifier-4 "$VERIFIER_4" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --t3-2-ckpt "$T3_2_DIR/swa_final.pth" \
  --t3-3-ckpt "$T3_3_DIR/swa_final.pth" \
  --max-cubes 16 \
  --out-json "$P3_RUNS_ROOT/p3_wave2_eval_summary.json" \
  --out-cal-json "$P3_RUNS_ROOT/calibration_params_w2.json" \
  --out-png "$P3_RUNS_ROOT/p3_wave2_visuals.png"

echo "[p3-wave2] Uploading Stage 1C evaluation artifacts -> private $VESUVIUS_HF_REPO/phase3_wave2"
"$VENV_PY" - <<'PY_UPLOAD_EVAL'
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
    path_in_repo="phase3_wave2",
    allow_patterns=[
        "p3_wave2_eval_summary.json",
        "calibration_params_w2.json",
        "p3_wave2_visuals.png",
        "p3_wave2_colab_pytest.txt",
        "phase3_wave2_train_manifest.json",
        "t3_2_train_history.json",
        "t3_3_train_history.json",
    ],
    commit_message="Upload Phase 3 Wave 2 T3-0b/T3-2/T3-3/T3-4 real-scroll evaluation artifacts",
)
print(f"[p3-wave2] Uploaded Stage 1C eval artifacts -> private {repo_id}/phase3_wave2", flush=True)
PY_UPLOAD_EVAL

echo "[p3-wave2] === Stage 2: 3-Scroll Private Laminar-Sector Reserved-Z Pilot v2 (PHerc0358, PHerc1447, PHerc1545) ==="
"$VENV_PY" "$BUNDLE_DIR/scripts/colab_scout_phase3_pilot.py" \
  --catalog "$CATALOG_JSON" \
  --eval-summary "$P3_RUNS_ROOT/p3_wave2_eval_summary.json" \
  --cal-json "$P3_RUNS_ROOT/calibration_params_w2.json" \
  --scrolls PHerc0358 PHerc1447 PHerc1545 \
  --reader-v3 "$READER_V3" \
  --verifier-3 "$VERIFIER_3" \
  --verifier-4 "$VERIFIER_4" \
  --t3-2-ckpt "$T3_2_DIR/swa_final.pth" \
  --t3-3-ckpt "$T3_3_DIR/swa_final.pth" \
  --backbone-ckpt "$BACKBONE_CKPT" \
  --out-dir "$P3_PRIVATE_DIR"

echo "[p3-wave2] Uploading Stage 2 PRIVATE pilot artifacts -> private $VESUVIUS_HF_REPO/phase3_private_scout/wave2_pilot"
"$VENV_PY" - <<'PY_UPLOAD_PRIVATE'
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
    path_in_repo="phase3_private_scout/wave2_pilot",
    allow_patterns=[
        "private_pilot_summary.json",
        "private_pilot_*.png",
    ],
    commit_message="Upload PRIVATE Phase 3 Wave 2 laminar-sector reserved-Z pilot v2 (PHerc0358, PHerc1447, PHerc1545)",
)
print(f"[p3-wave2] Uploaded PRIVATE pilot v2 -> private {repo_id}/phase3_private_scout/wave2_pilot", flush=True)
PY_UPLOAD_PRIVATE

echo "[p3-wave2] ALL PHASE 3 WAVE 2 STEPS COMPLETE."
