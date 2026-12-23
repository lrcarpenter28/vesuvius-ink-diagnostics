# Round 10.8 — Local Measurement Repairs & Full-Profile Common-Signal Diagnostics (`0.00 CU`)

- **Generated (UTC):** `2026-12-22T18:55:59.963137+00:00`
- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`
- **Reserved validation root `1070000`:** strictly untouched/unspent (`EXPERIMENT_NAMESPACE_ROOT_10_8 = 1068000`).
- **Git locks:** `project_head = 2291886f3d941c284e7feb5d048ee635b80035ea`, `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`
- **Governance holds preserved:** Validation freeze (`24` parents), method promotion, sheet/ink attribution (`PHerc0800_B04` `W12 cc0034 plus`, `W09 cc0006 minus`, `W09 cc0006 plus` unresolved; `PHerc0813_B02` `W07 cc1618 plus` and `W24 cc1207 minus` unverified contradictions; `W01 cc0046` and `W02 cc0054` frozen `v2` intact), LOBO (descriptive only), one-use evaluation, neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.

## 1. Hard Stop-Gate & Full Common-Signal Challenge (`Section 5.2`)
- **Hard Stop-Gate Passed:** `True` (`false_supports_all_negatives = 0`, `false_contradictions = 0`, `over_50pct_loss_decisions = 0`, `true0_retained = 14`, `valid18_shifted_retained = 8`, `missing_expected_conditions = []`).

| Condition | A4 Affine Sup | 10.7 Legacy M3 Sup | **10.8 Shadow M3 (S/C/A)** | **M3 with M2 veto Sup** |
|---|---:|---:|---:|---:|
| `asym_partial_mask_30pct_true` | 4/4 | UNAVAILABLE | 3/0/1 (n=4) | 3/4 |
| `asym_partial_mask_30pct_unrel` | 3/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `constant_common_structure` | 1/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `correlated_3d_noise_only` | 4/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `correlated_3d_noise_unrel` | 4/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `empty_clipped_depth` | 1/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `psf_mismatch_0p35_true` | 4/4 | UNAVAILABLE | 3/0/1 (n=4) | 3/4 |
| `psf_mismatch_1p15_unrel` | 3/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `thin_merged_sheet_true` | 4/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `thin_merged_sheet_wrong_38um` | 4/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `third_sheet_interception` | 3/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `unequal_side_blur_true` | 4/4 | UNAVAILABLE | 1/0/3 (n=4) | 1/4 |
| `unequal_side_blur_unrel` | 3/4 | UNAVAILABLE | 0/0/4 (n=4) | 0/4 |
| `w0.25|common_white_noise_only` | 0/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w0.25|copy_A` | 0/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w0.25|copy_B` | 0/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w0.25|true0` | 8/8 | UNAVAILABLE | 7/0/1 (n=8) | 7/8 |
| `w0.25|unrelated` | 0/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w0.25|valid18` | 7/8 | UNAVAILABLE | 4/0/4 (n=8) | 4/8 |
| `w0.25|wrong34` | 0/8 | UNAVAILABLE | 0/6/2 (n=8) | 0/8 |
| `w0.55|copied_mean` | 5/8 | 8/8 | 0/0/8 (n=8) | 0/8 |
| `w0.55|copy_A` | 5/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w0.55|copy_B` | 5/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w0.55|true0` | 8/8 | UNAVAILABLE | 7/0/1 (n=8) | 7/8 |
| `w0.55|unrelated` | 5/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w0.55|valid18` | 8/8 | UNAVAILABLE | 4/0/4 (n=8) | 4/8 |
| `w0.55|wrong34` | 1/8 | 0/8 | 0/6/2 (n=8) | 0/8 |
| `w1.00|copied_mean` | 8/8 | 8/8 | 0/0/8 (n=8) | 0/8 |
| `w1.00|copy_A` | 8/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w1.00|copy_B` | 8/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w1.00|unrelated` | 8/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w1.00|valid18` | 8/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w1.00|wrong34` | 7/8 | 0/8 | 0/6/2 (n=8) | 0/8 |
| `w1.50|unrelated` | 8/8 | 1/8 | 0/0/8 (n=8) | 0/8 |
| `w1.50|valid18` | 8/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w1.50|wrong34` | 7/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w2.00|unrelated` | 8/8 | 3/8 | 0/0/8 (n=8) | 0/8 |
| `w2.00|valid18` | 8/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w2.00|wrong34` | 7/8 | 2/8 | 0/0/8 (n=8) | 0/8 |
| `w3.00|unrelated` | 8/8 | 8/8 | 0/0/8 (n=8) | 0/8 |
| `w3.00|valid18` | 8/8 | UNAVAILABLE | 0/0/8 (n=8) | 0/8 |
| `w3.00|wrong34` | 8/8 | 3/8 | 0/0/8 (n=8) | 0/8 |

## 2. Clipping Symmetry & Frozen Original Denominator (`Repair A`)
- `10.7` legacy `M3` (`A_to_B` replay): `{'none': {'SUPPORT': 8}, 'A': {'SUPPORT': 8}, 'B': {'ABSTAIN': 8}}`
- `10.8` frozen-denominator `M3` (both directions, full-stencil `170/384` & `126/332`): `{'A_to_B|none': {'SUPPORT': 7, 'ABSTAIN': 1}, 'A_to_B|A': {'ABSTAIN': 8}, 'A_to_B|B': {'ABSTAIN': 8}, 'B_to_A|none': {'SUPPORT': 7, 'ABSTAIN': 1}, 'B_to_A|A': {'ABSTAIN': 8}, 'B_to_A|B': {'ABSTAIN': 8}}`
- Symmetric `clip_A`/`clip_B` abstention in both directions: **`True`** · Uncut identity retained: **`14/16`**

## 3. Unconfounded Continuous Parents (`4` Sources, Same-Scene Reversal)
- `corr(direction, pitch) = 0.0` · `same_acquisition_reversal = True`
- `separated_dz2p50`: correct supported = `8/8`, wrong contradicted = `0/0`, wrong supported = `0`, unrelated supported = `0`.
- `tilted_partial_overlap`: correct supported = `5/7`, wrong contradicted = `0/9`, wrong supported = `0`, unrelated supported = `0`.
- `asymmetric_pinch_fold`: correct supported = `5/17`, wrong contradicted = `1/15`, wrong supported = `0`, unrelated supported = `0`.

## 4. Exposed Real-CT 50-Pass Audit (Unified `d=0` Ray, Direct Sign, `250/250` Exported, & `M3` `mask_only`)
- Zero-step diff on ALL 50 passes: `A max_abs_diff = 0.0` (`0` px > 1 unit), `B max_abs_diff = 0.0` (`0` px > 1 unit).
- All `250/250` historical legacy comparisons exported (`max_corr_diff = 0.0`).
- `exp108_m3_profile_shadow`: `{'ABSTAIN': 50}` · `M3 with M2 veto`: `{'ABSTAIN': 50}`
- `exp108_m3_profile_shadow` abstention reasons: `{'ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS': 35, 'ABSTAIN_OUTWARD_NULL_NOT_REJECTED': 1, 'ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER': 2, 'ABSTAIN_OUTWARD_INSUFFICIENT_DIRECT_SIGN_PAIRS': 11, 'ABSTAIN_ORIGINAL_ELIGIBLE_LT64': 1}`

## 5. Fixed-Thread Separated Timing & Paper-Only `384`-Observation Screen
| Radius (µm) | Method | Wall Time (ms, No tracemalloc) | Peak tracemalloc (MiB) | Fresh OS Peak RSS (MiB) | Verdict |
|---:|---|---:|---:|---:|---|
| 55 | `exp108_a4_unified_op_null` | 1541.6 | 38.22 | 181.3 | `SUPPORT` |
| 55 | `exp108_m2_cond_null` | 2488.1 | 45.72 | 188.2 | `SUPPORT` |
| 55 | `exp108_m3_profile_shadow` | 3179.2 | 132.37 | 272.3 | `SUPPORT` |
| 95 | `exp108_a4_unified_op_null` | 2408.6 | 44.70 | 188.4 | `SUPPORT` |
| 95 | `exp108_m2_cond_null` | 2907.3 | 54.39 | 197.6 | `SUPPORT` |
| 95 | `exp108_m3_profile_shadow` | 729.5 | 127.29 | 235.7 | `ABSTAIN` |
| 130 | `exp108_a4_unified_op_null` | 4267.7 | 52.53 | 197.2 | `SUPPORT` |
| 130 | `exp108_m2_cond_null` | 4631.2 | 65.69 | 211.3 | `SUPPORT` |
| 130 | `exp108_m3_profile_shadow` | 5166.0 | 159.11 | 302.4 | `SUPPORT` |

- Paper-only `384`-observation screen (`24` parents × `8` physical cells × `2` directions on the same volume) saved to `round10_8_proposed_validation_design.json` with root `1070000` unspent.
- Total `M3 with M2 veto` conflicts logged: `0` · `UNAVAILABLE` exported as `ABSTAIN`: `0`.
