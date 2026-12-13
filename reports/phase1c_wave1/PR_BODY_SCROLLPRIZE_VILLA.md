**In one sentence:** Exclude validation pixels with boolean `> 0` masking instead of bitwise `~` during flat-patch discovery so `0/1` `uint8` and `float32` validation masks do not leak 100% of pure-validation windows into training or crash with `TypeError`.

**One real example:** Starting with real `PHerc. 0139` segment `w016_2025010815` (`28,940 x 27,228` `supervision_mask_v2.tif` encoded as `uint8` `0/255` and `validation_mask_v2.tif` with `2,821,331` overlapping validation pixels encoded as binary `0/1` `uint8` or `float32`), running flat-patch discovery (`patch_size=[17, 128, 128]`, `overlap=0.25`, `stride=32`) now excludes all `2,975` pure-validation windows from `training` (`9,041` train / `3,544` val, matching `0/255` masks identically) and completes cleanly on `float32` masks.

**Before:** Both `patch_finding_default.py:128` and `patch_finding_subtiling.py:162` checked remaining non-validation training pixels via `np.any(np.asarray(supervision_patch) & ~np.asarray(validation_patch))`. On real `0139/w016_2025010815` where `supervision_mask_v2.tif` is `uint8` `0/255` and covers the held-out validation region:
- A standard `0/1` `uint8` validation mask evaluates `np.uint8(255) & ~np.uint8(1) == 254 != 0`, silently duplicating **2,975 / 2,975 (100.0%)** of pure-validation windows into `training` (`12,016` train patches instead of `9,041`).
- A `float32` validation mask (handled earlier by `_label_tile_is_empty` in `patch_finding_subtiling.py`) crashes immediately with `TypeError: ufunc 'invert' not supported for the input types`.

**After this PR:** Converting both masks to boolean via `(np.asarray(supervision_patch) > 0) & ~(np.asarray(validation_patch) > 0)` matches `combined_patch_discovery_support` (`patch_finding_default.py:37-39`) and `exclude_validation_voxels` (`normalization.py:57`), yielding `0 / 2,975 (0.0%)` leaked pure-validation patches across `0/1` `uint8`, `0/255` `uint8`, and `float32` masks in both default and subtiling finders.

**Proof:**

![Before and After on PHerc. 0139 w016_2025010815](https://raw.githubusercontent.com/lrcarpenter28/villa/2dfa30b00c401669fa22b29203a075f1900a479c/pr_patch_finding_before_after_w016.png)

| Real `0139/w016_2025010815` (`128x128`, `stride=32`) | Train Patches | Val Patches | Pure-Val Patches Leaked into Train | `float32` Masks |
|---|---:|---:|---:|---|
| **Before (`main @ f182f60b`) — `0/1` `uint8` val** | `12,016` | `3,544` | **`2,975 / 2,975` (`100.0%`)** | Crashes (`TypeError`) |
| **After (this PR) — `0/1` `uint8` val** | **`9,041`** | `3,544` | **`0 / 2,975` (`0.0%`)** | Passes (`9,041` train, `0` leaked) |
| **Reference — stock `0/255` `uint8` val** | `9,041` | `3,544` | `0 / 2,975` (`0.0%`) | — |

What to look at in the figure above: in the left panel (`Before`), the red overlay highlights all `2,975` pure-validation windows on the two held-out validation blocks of `w016` silently added to training; in the right panel (`After`), the red leak disappears completely and matches `0/255` validation behavior identically.

**Why / where this is useful:** Anyone building custom intra-segment held-out validation masks in NumPy/PyTorch (which naturally export binary `0/1` `uint8` or `float32` masks) on `scrollprize/datasets/ink` segments whose `supervision_mask` is `0/255` and spans the full annotated sheet can now rely on `find_segment_patches` without silent validation-into-training leakage or `TypeError` crashes.

- [x] I personally verified that the example and proof above were produced by this PR on the stated data.

## Details

- **Base commit tested:** `f182f60bde294c50583515b7a1e97e44386af848`
- **Motivation:** Encountered while constructing leakage-free intra-segment validation masks for `PHerc. 0139` (`w016_2025010815`, `w028_20260115221`, `w029_202601261946`) and `PHerc. Paris. 4` (`w00_20231016151002`) during multi-scroll ink-detection ablations.
- **Files changed (`3 files, +75/-2`):**
  - `vesuvius/src/vesuvius/ink_detection/data/patch_finding_default.py` (line 128)
  - `vesuvius/src/vesuvius/ink_detection/data/patch_finding_subtiling.py` (line 162)
  - `vesuvius/tests/ink_detection/test_data_foundation.py` (added parametrized regression test `test_patch_finding_excludes_pure_validation_across_mask_encodings` covering both default and subtiling patch finders for `(uint8 255, uint8 1)` and `(float32 1.0, float32 1.0)`)
- **Automated verification (Ubuntu Linux, Python 3.14, `uv run pytest`):**
  ```bash
  uv run --no-sync pytest \
    tests/ink_detection/test_config_foundation.py \
    tests/ink_detection/test_data_foundation.py \
    tests/ink_detection/test_heldout_validation.py \
    tests/ink_detection/test_flat_inference.py -q
  # 117 passed in 42.47s
  ```
- **Scope note:** This PR intentionally addresses only the bitwise-masking exclusion bug; it does not change how border-straddling patches (which contain both validation and non-validation supervised pixels) are handled.
