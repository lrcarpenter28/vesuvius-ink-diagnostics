---
trigger: glob
globs: "**/configs/**/*.json,**/configs/**/*.yaml,**/scripts/**/*.py,**/tools/**/*.py,external/villa/vesuvius/**/*.py"
description: Enforce Vesuvius Challenge anti-leakage, embargo buffers, 3D Ink upper-Z holdout, and Colab API safety guardrails.
---

# Vesuvius Prize & Anti-Leakage Guardrails

1. **Spatial Embargo, Hard Negatives & Cross-Segment Holdout:**
   - Reject random pixel splits and adjacent zero-gap rectangles. Every held-out validation block must be surrounded by a **`>= 256 px` spatial embargo dead-zone** (at scale `0`, >= max XY patch size) zeroed out in *both* training and validation masks so training receptive fields never overlap validation voxels.
   - Include at least one guaranteed **hard-negative ink-free papyrus/artifact block** (kollesis joins, delamination cracks, dense fiber crossings per `external/villa/SCROLL_ANATOMY.md`) and track False Positive Rate alongside Dice/F1 and threshold-swept DRD/pFM.
   - Before claiming cross-scroll or architectural improvements, evaluate zero-shot on a held-out segment from a distinct winding or scan energy.

2. **3D Ink Prize Upper-Z Ban:**
   - For direct 3D ink detection work, strictly exclude the **highest-z one-third (top 1/3 z-voxel range)** of all 13 eligible 8-9 um Grand Prize scroll volumes (`PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`) from training and pseudo-labeling.
   - Enforce crop inference `<= 2.5 mm` per side with no segmentation input.

3. **Deterministic Reproducibility:**
   - Every training config must set `"seed"`, checkpoint intervals (`"save_every"`), and explicit metric logging.
   - Record the exact `external/villa` commit hash (`git -C external/villa rev-parse HEAD`), outer workspace commit hash, and exact CLI reproduction command in `reports/<experiment-id>/SUMMARY.md`.

4. **CT Normalization & Label-Smoothing Verification:**
   - Verify CT intensity normalization directly against the checkpoint's training code before benchmarking (do not trust stale model-card prose).
   - When generating visual inspection previews of 0.5-label-smoothed ink outputs (targets 0.25 background / 0.75 ink), rescale raw probabilities via `clip((p - 0.25) / 0.5, 0.0, 1.0)` and include physical scale bars in submission figures.

5. **Compute & Colab REST API Safety:**
   - Pass `uv run pytest` and a local **RTX 3080 (10 GB)** CUDA smoke test on `mini_w00` / synthetic patches before allocating any Colab Pro+ GPU runtime.
   - Persist checkpoints and logs headlessly to **Hugging Face Hub** (`HF_TOKEN`) as compact archives—never rely on interactive `drive.mount()` or >10,000 loose files.
   - Never leave orphaned Colab runtimes running: launch jobs with a remote max-duration `EXIT` watchdog trap and explicitly execute `uv run python tools/colab_api.py teardown` once artifacts are verified.
