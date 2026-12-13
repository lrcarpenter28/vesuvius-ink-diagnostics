#!/usr/bin/env bash
# Phase 1B Colab Pro+ head-to-head training & 4-regime evaluation orchestrator.
# Applies upstream Patch 01 + Patch 02, runs upstream ink_detection pytest, harvests
# Level-2 + Level-4 chunks via direct HTTPS (/resolve/, zero HF API 429s), trains
# Baseline (robust_mad) vs. Ablation (scroll_anchored) for 4,000 steps each, evaluates
# across 4 disjoint regimes, and uploads artifacts to private HF repo.

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export MPLBACKEND=Agg
HF_REPO="${VESUVIUS_HF_REPO:-bedraggler/vesuvius-p1-ink-ablation}"
BUNDLE_TAR="/content/p1b_bundle.tar.gz"
P1B_DIR="/content/p1b"
VILLA_DIR="/content/villa"
RUN_ROOT="/content/runs"
mkdir -p "$P1B_DIR" "$RUN_ROOT"

echo "[p1b] Unpacking $BUNDLE_TAR into $P1B_DIR..."
tar -xzf "$BUNDLE_TAR" -C "$P1B_DIR"

if [[ ! -d "$VILLA_DIR/vesuvius/.venv" ]]; then
  echo "[p1b] Running villa bootstrap..."
  bash /content/colab_bootstrap_villa.sh --commit f182f60bde294c50583515b7a1e97e44386af848
fi

echo "[p1b] Applying Patch 01 (boolean mask bugfix) and Patch 02 (scroll_anchored normalization)..."
git -C "$VILLA_DIR" checkout -- .
git -C "$VILLA_DIR" apply "$P1B_DIR/patches/01_fix_patch_finding_boolean_mask.patch"
git -C "$VILLA_DIR" apply "$P1B_DIR/patches/02_feat_scroll_anchored_normalization.patch"
git -C "$VILLA_DIR" status --short

cd "$VILLA_DIR/vesuvius"
if [[ ! -s "$RUN_ROOT/upstream_pytest.txt" ]]; then
  echo "[p1b] Running upstream vesuvius ink_detection regression tests..."
  uv run --no-sync pytest \
    tests/ink_detection/test_config_foundation.py \
    tests/ink_detection/test_data_foundation.py \
    tests/ink_detection/test_heldout_validation.py \
    tests/ink_detection/test_flat_inference.py \
    -q | tee "$RUN_ROOT/upstream_pytest.txt"
else
  echo "[p1b] Reusing existing $RUN_ROOT/upstream_pytest.txt"
fi

if [[ ! -s "$RUN_ROOT/staging_manifest.json" ]]; then
  echo "[p1b] Staging Level-2 + Level-4 segments via direct HTTPS (/resolve/, zero API quota)..."
  uv run --no-sync python "$P1B_DIR/scripts/colab_stage_level2_segments.py"
else
  echo "[p1b] Reusing existing staged segments ($RUN_ROOT/staging_manifest.json)"
fi

if [[ ! -s "$RUN_ROOT/p1b_baseline_robust_mad/ckpt_003000.pth" ]]; then
  echo "[p1b] === TRAINING RUN A: BASELINE (robust_mad, 3000 steps) ==="
  uv run --no-sync python -m vesuvius.ink_detection.training.train \
    "$P1B_DIR/configs/p1b_baseline_robust_mad.json"
else
  echo "[p1b] Reusing completed Run A checkpoints ($RUN_ROOT/p1b_baseline_robust_mad/ckpt_003000.pth)"
fi

if [[ ! -s "$RUN_ROOT/p1b_ablation_scroll_anchored/ckpt_003000.pth" ]]; then
  echo "[p1b] === TRAINING RUN B: ABLATION (scroll_anchored, 3000 steps) ==="
  uv run --no-sync python -m vesuvius.ink_detection.training.train \
    "$P1B_DIR/configs/p1b_ablation_scroll_anchored.json"
else
  echo "[p1b] Reusing completed Run B checkpoints ($RUN_ROOT/p1b_ablation_scroll_anchored/ckpt_003000.pth)"
fi

echo "[p1b] === MULTI-REGIME QUANTITATIVE & VISUAL EVALUATION ==="
uv run --no-sync python "$P1B_DIR/scripts/colab_eval_p1b.py"

echo "[p1b] Uploading checkpoints, metrics, figures, and compiled Py3.14 wheels to private HF repo $HF_REPO..."
uv run --no-sync python -c "
import glob, os
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi(token=os.environ['HF_TOKEN'])
repo_id = os.environ.get('VESUVIUS_HF_REPO', '${HF_REPO}')
api.create_repo(repo_id=repo_id, repo_type='model', private=True, exist_ok=True)
api.upload_folder(
    folder_path='${RUN_ROOT}',
    repo_id=repo_id,
    path_in_repo='phase1b_ablation',
    ignore_patterns=['**/train_previews/*', '**/val_previews/*', '*.tmp'],
)
for pat in ('volume_cartographer-*.whl', 'vc_object_store-*.whl', 'vc_reader-*.whl'):
    for whl in glob.glob(f'/root/.cache/uv/**/{pat}', recursive=True):
        p = Path(whl)
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f'wheels/py314_cu130_x86_64/{p.name}',
            repo_id=repo_id,
        )
        print('[p1b] Cached compiled wheel:', p.name)
print('[p1b] HF upload complete to private repo:', repo_id)
"
echo "[p1b] ALL DONE."
