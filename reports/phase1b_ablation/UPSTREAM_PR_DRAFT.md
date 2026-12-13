# Draft Upstream Pull Request for `ScrollPrize/villa`

- **Target Repository:** `ScrollPrize/villa` (base commit `f182f60bde294c50583515b7a1e97e44386af848`)
- **Local Branch:** `fix/ink-patch-finding-boolean-mask` (commit `431ad96f5`)
- **Exported Patch:** [patches/01_fix_patch_finding_boolean_mask.patch](file:///c:/projectVesuvius/patches/01_fix_patch_finding_boolean_mask.patch)
- **Status:** Ready for review and push upon user confirmation (NOT pushed yet).

---

## Suggested PR Title
`fix(ink_detection): use boolean masks when excluding validation voxels during patch discovery`

## PR Description (Following `.github/pull_request_template.md` & `CONTRIBUTING.md`)

### Motivation
While setting up an intra-segment held-out validation split on real `PHerc. 0139` (`w016_2025010815`, `w028_20260115221`, `w029_202601261946`) and `PHerc. Paris. 4` (`w00_20231016151002`) segments from `hf://buckets/scrollprize/datasets/ink`, we audited `find_segment_patches` in `vesuvius/ink_detection/data/patch_finding_default.py` and `patch_finding_subtiling.py`.

Real segments in `buckets/scrollprize/datasets/ink/0139/` store `validation_mask` *inside* `supervision_mask` (e.g., `2,821,331` overlapping `uint8` `255` pixels on `0139/w016_2025010815`, `3,641,237` on `w028`, `1,154,247` on `w029`). Both patch finders check whether a patch still has non-validation training pixels via:

```python
np.any(np.asarray(supervision_patch) & ~np.asarray(validation_patch))
```

This bitwise expression assumes both masks are boolean or share identical bit-patterns, whereas `combined_patch_discovery_support` (lines 37–39) and `exclude_validation_voxels` (`normalization.py:57`) check `> 0`:
1. **Silent 100% validation-into-training leakage on binary `0/1` validation masks:** If `supervision_mask` is `uint8` `0/255` (the real `0139` dataset encoding) and a user exports a binary `0/1` `uint8` validation mask (standard NumPy/PyTorch output), `np.uint8(255) & ~np.uint8(1) == 254 != 0`. On `0139/w016_2025010815` (`128x128`, `overlap=0.25`), **3,167 / 3,167 (100.0%)** of pure validation windows are silently added to `training` as well (`identical_bbox_count: 3,167`).
2. **Crash on floating-point masks:** `patch_finding_subtiling._label_tile_is_empty` explicitly handles floating-point masks (`float32`), but `~np.asarray(validation_patch)` raises `TypeError: ufunc 'invert' not supported for the input types`.

### Fix
Convert both mask patches to boolean via `> 0` before computing the set difference in `patch_finding_default.py:128` and `patch_finding_subtiling.py:162`:

```python
np.any(
    (np.asarray(supervision_patch) > 0)
    & ~(np.asarray(validation_patch) > 0)
)
```

### Real Scroll Verification (Before / After)
- **Dataset:** Real `0139/w016_2025010815` (`28,940 × 27,228` `uint8` `supervision_mask_v2.tif`, `2,821,331` overlapping `validation_mask_v2.tif` pixels encoded as `0/1` `uint8`):
  - **Before:** `num_train_patches = 10,897`, `identical_bbox_count = 3,167 / 3,167` (**100.0%** of validation patches leaked into training).
  - **After:** `num_train_patches = 8,271`, pure-validation patches completely excluded from training (`0` pure-val leaks; matches `0/255` behavior identically).
- **Regression Tests:** Added parametrized unit test `test_patch_finding_excludes_pure_validation_across_mask_encodings` in `vesuvius/tests/ink_detection/test_data_foundation.py` covering both default and subtiling finders on `(uint8 255, uint8 1)` and `(float32 1.0, float32 1.0)` masks, verified via `pytest` on Ubuntu Linux (`reports/phase1b_ablation/upstream_pytest.txt`).
