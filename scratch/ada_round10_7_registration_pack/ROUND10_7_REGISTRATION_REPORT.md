# Round 10.7 — Independent Outward-Depth Evidence (`M3` Shadow Mode), Section 4 Repairs & Adverse Falsifiers

- **Generated (UTC):** `2026-12-22T14:17:41.043140+00:00`
- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`
- **Reserved future validation root `1070000`:** strictly untouched (`1070000` blocked by assertion in `spawn_role_rngs_10_7`).
- **Git locks:** `project_head = 2291886f3d941c284e7feb5d048ee635b80035ea`, `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`
- **Co-Scientist 10.6 Return Reconciled:** `21` original files staged untouched in `scratch/coscientist_round10_6_shared_input_return/Return/` (`0` `__pycache__`), `18/18` reference byte sizes matched, exact pure-Python parity with `reports/round10_6_ada_review/check_commission.json` (`verified = True`). Provenance gap at `scripts/run_experiment_worker.py:53` documented honestly; summary `NaN`s sanitized to `null`.
- **Governance holds preserved:** Validation freeze (`24` parents), method promotion, sheet/ink attribution (`PHerc0813_B02_w01_cc0046` and `PHerc0813_B02_w02_cc0054` remain unresolved with frozen `v2` records intact; `PHerc0813_B02_w24_cc1207 minus` remains an unverified contradiction), LOBO (descriptive only), one-use evaluation, neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.

## 1. Hard Falsifier Stop-Gate & World 02 `w = 0.55` Regression (`Section 5.2 & 5.4`)
- **Hard Stop-Gate Passed:** `True` (`m3_total_false_supports_on_named_falsifiers = 0`, `m3_true_matches_retained_on_extended_slabs = 26`, `thin_merged_sheet_wrong38_central_fallback = 0`).
- **World 02 `w = 0.55` Regression Fixture:**
  - `displaced_34um_wrong`: `exp106_a4_operator_null` = `SUPPORT` (reproducing Ada's `SUPPORT`), while shadow `exp107_m3_outward_depth` = `ABSTAIN` (`ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE`).
  - `unrelated_continues`: `exp106_a4_operator_null` = `ABSTAIN`, while shadow `exp107_m3_outward_depth` = `ABSTAIN` (`ABSTAIN_OUTWARD_CENSORED_BOUNDARY_PEAK`).

| Condition | A4 Affine Sup | 10.7 Unified OpNull Sup | 10.7 M2 Sup | **10.7 Shadow M3 Sup / Con / Abs** | **10.7 M3∩M2 Sup** |
|---|---:|---:|---:|---:|---:|
| `constant_common_structure` | 0/4 | 0/4 | 0/4 | 0/0/4 (n=4) | 0/4 |
| `correlated_3d_noise_only` | 4/4 | 4/4 | 0/4 | 0/0/4 (n=4) | 0/4 |
| `correlated_3d_noise_unrel` | 4/4 | 4/4 | 0/4 | 0/0/4 (n=4) | 0/4 |
| `empty_clipped_depth` | 4/4 | 1/4 | 0/4 | 0/0/4 (n=4) | 0/4 |
| `psf_mismatch_0p35_true` | 4/4 | 4/4 | 0/4 | 4/0/0 (n=4) | 4/4 |
| `psf_mismatch_1p15_unrel` | 4/4 | 3/4 | 0/4 | 0/0/4 (n=4) | 0/4 |
| `thin_merged_sheet_true` | 4/4 | 0/4 | 0/4 | 0/0/4 (n=4) | 0/4 |
| `thin_merged_sheet_wrong_38um` | 4/4 | 0/4 | 0/4 | 0/0/4 (n=4) | 0/4 |
| `third_sheet_interception` | 4/4 | 1/4 | 0/4 | 0/0/4 (n=4) | 0/4 |
| `w0.25|borrow_A` | 0/8 | 0/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w0.25|borrow_B` | 0/8 | 0/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w0.25|common_white_noise_only` | 0/8 | 0/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w0.25|displaced_18um_valid` | 7/8 | 7/8 | 0/8 | 3/0/5 (n=8) | 3/8 |
| `w0.25|displaced_34um_wrong` | 0/8 | 0/8 | 0/8 | 0/4/4 (n=8) | 0/8 |
| `w0.25|true_0um_same` | 8/8 | 8/8 | 0/8 | 8/0/0 (n=8) | 8/8 |
| `w0.25|unrelated_continues` | 0/8 | 0/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w0.55|borrow_A` | 5/8 | 2/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w0.55|borrow_B` | 5/8 | 2/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w0.55|displaced_18um_valid` | 8/8 | 8/8 | 0/8 | 4/0/4 (n=8) | 4/8 |
| `w0.55|displaced_34um_wrong` | 1/8 | 1/8 | 0/8 | 0/3/5 (n=8) | 0/8 |
| `w0.55|unrelated_continues` | 5/8 | 2/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w1.00|borrow_A` | 8/8 | 7/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w1.00|borrow_B` | 8/8 | 7/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w1.00|displaced_18um_valid` | 8/8 | 8/8 | 0/8 | 7/0/1 (n=8) | 7/8 |
| `w1.00|displaced_34um_wrong` | 7/8 | 7/8 | 0/8 | 0/0/8 (n=8) | 0/8 |
| `w1.00|unrelated_continues` | 8/8 | 7/8 | 0/8 | 0/0/8 (n=8) | 0/8 |

## 2. Section 4 Repairs Verified (Branch Unification, Zero-Drift, Separate CIs & Continuous Parents)
- **Repair 1 (`M 1388, 1391, 1544`):** Replaced `argmin(dims)` with observed physical tangents/normals and unified the dense/sparse 2M-voxel switch into `unified_surface_chart_3d` (`all_unified_padding_invariant_exact = True` across padded `> 2,000,000`-voxel boxes).
- **Repair 2 (`M 1486, 2098, 2111`, `R 366`):** Fixed ONE `N_null = 99` everywhere, replayed `n_eff` inside every surrogate draw, renamed active gate `p_phase_marginal_gate`, and added exact Clopper-Pearson binomial MC simulation-uncertainty abstention.
- **Repair 3 (`M 2357, 3004, 3102`):** `exp107_a4_excl_both` leaves composite `error_ci_low_um / high_um = None` while saving `full`, `excl_a`, and `excl_b` intervals separately; Block B exported all `240` scene-noise records (marking `16` `PURE_NOISE x signal_only` zero fields structurally unavailable) with `0` count/truth/error drift and `0` `indep_a_fixed` violations.
- **Continuous Parents (`4` sources, both directions & both fold sides) — Shadow M3 by Geometry:**
  - `separated_dz2p50`: correct supported = `8/9`, wrong contradicted = `3/3`, wrong supported = `0`, unrelated supported = `0`.
  - `tilted_partial_overlap`: correct supported = `5/8`, wrong contradicted = `3/4`, wrong supported = `0`, unrelated supported = `0`.
  - `asymmetric_pinch_fold`: correct supported = `7/8`, wrong contradicted = `0/0`, wrong supported = `0`, unrelated supported = `0`.

## 3. Direct `25.0 µm` Threshold Ladder (`Section 5.3`)
Frozen observable landmarks verified to `< 0.08 µm` of each target (`25.0 µm` scored `CORRECT`, `25.5 µm` scored `WRONG`):

| Target Error | Truth Class | Achieved Range (µm) | Shadow M3 Verdicts | Unified OpNull Verdicts | M2 Verdicts |
|---:|---|---|---|---|---|
| `18.0um` | `CORRECT` | `18.000–18.000` | `{'ABSTAIN': 5, 'SUPPORT': 1}` | `{'ABSTAIN': 4, 'SUPPORT': 2}` | `{'ABSTAIN': 4, 'SUPPORT': 2}` |
| `23.0um` | `CORRECT` | `23.000–23.000` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` |
| `24.5um` | `CORRECT` | `24.500–24.500` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` |
| `25.0um` | `CORRECT` | `25.000–25.000` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` |
| `25.5um` | `WRONG` | `25.500–25.500` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` |
| `27.0um` | `WRONG` | `27.000–27.000` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` | `{'ABSTAIN': 6}` |
| `34.0um` | `WRONG` | `34.000–34.000` | `{'CONTRADICT': 4, 'ABSTAIN': 2}` | `{'CONTRADICT': 4, 'ABSTAIN': 2}` | `{'CONTRADICT': 4, 'ABSTAIN': 2}` |
- **Boundary CI & Conflict Invariants:** `exp107_m3_outward_depth` has `est_outside_own_ci = 0`, `straddle_or_wrong_side_decisions = 0`, eligible CI coverage = `42/42`, decided CI coverage = `5/5`. Total `M2/M3` conflicts logged across all synthetic + real-CT runs: `0`.

## 4. Exposed Real-CT Shadow Diagnostic & Paired Unique Spatial Shams (`Section 5.4` & `Repair 4`)
- **Legacy Regression:** `50/50` passes (`250/250` comparisons) match Ada's `check_shared_inputs.json` (`max_corr_diff = 0.0`).
- **50-Pass Original Counts (`N_null = 99`, Zero Site-Specific Adjustment):**
  - `exp107_a4_unified_op_null`: `{'ABSTAIN': 47, 'SUPPORT': 1, 'CONTRADICT': 2}`
  - `exp107_m3_outward_depth`: `{'ABSTAIN': 50}` (abstain reasons: `{'ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS': 20, 'ABSTAIN_OUTWARD_INSUFFICIENT_JOINT_VOTERS': 12, 'ABSTAIN_OUTWARD_LOW_EFFECTIVE_DOF': 1, 'ABSTAIN_OUTWARD_NULL_NOT_REJECTED': 1, 'ABSTAIN_OUTWARD_CENSORED_BOUNDARY_PEAK': 2, 'ABSTAIN_OUTWARD_CONTINUITY_FAILED_OK__DOG_SHIFTED_MASK_LT32': 4, 'ABSTAIN_OUTWARD_CONTINUITY_FAILED_DOG_SHIFTED_MASK_LT32__DOG_SHIFTED_MASK_LT32': 6, 'ABSTAIN_OUTWARD_CONTINUITY_FAILED_OUTWARD_THIN_OR_LOW_SNR__DOG_SHIFTED_MASK_LT32': 3, 'ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY': 1}`)
  - `exp107_m3_m2_conflict_guarded`: `{'ABSTAIN': 50}` (`conflicts = 0`).
- **Focus `PHerc0800_B04` Sides (Paired Exclusions, `mask_only`, & `4+4` Unique Spatially Structured Shams):**
  - `PHerc0800_B04_w12_cc0034_plus_side`: voters=`6378`, unified_op=`ABSTAIN` (p/u95=`[0.02, 0.047021]`), shadow_M3=`ABSTAIN` (`ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`), M2=`ABSTAIN`; excl_A op refilt/mo=`['ABSTAIN', 'ABSTAIN']`, excl_B op refilt/mo=`['ABSTAIN', 'ABSTAIN']`; unique sham_A op=`['ABSTAIN', 'SUPPORT', 'ABSTAIN', 'SUPPORT']`, sham_B op=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`; unique sham_A M3=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`, sham_B M3=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`.
  - `PHerc0800_B04_w09_cc0006_minus_side`: voters=`579`, unified_op=`SUPPORT` (p/u95=`[0.01, 0.029807]`), shadow_M3=`ABSTAIN` (`ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`), M2=`ABSTAIN`; excl_A op refilt/mo=`['ABSTAIN', 'ABSTAIN']`, excl_B op refilt/mo=`['ABSTAIN', 'ABSTAIN']`; unique sham_A op=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`, sham_B op=`['ABSTAIN', 'ABSTAIN', 'INFEASIBLE', 'INFEASIBLE']`; unique sham_A M3=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`, sham_B M3=`['ABSTAIN', 'ABSTAIN', 'INFEASIBLE', 'INFEASIBLE']`.
  - `PHerc0800_B04_w09_cc0006_plus_side`: voters=`538`, unified_op=`ABSTAIN` (p/u95=`[0.01, 0.029807]`), shadow_M3=`ABSTAIN` (`ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`), M2=`ABSTAIN`; excl_A op refilt/mo=`['ABSTAIN', 'ABSTAIN']`, excl_B op refilt/mo=`['ABSTAIN', 'ABSTAIN']`; unique sham_A op=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`, sham_B op=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`; unique sham_A M3=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`, sham_B M3=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`.

## 5. Fixed-Thread Timing Separated From Memory Tracing & Unscored 24-Parent Proposal
- Measured in fresh isolated subprocesses with `OPENBLAS=1, MKL=1, OMP=1, NUMEXPR=1`, strictly separating wall-clock timing (`tracemalloc` OFF) from memory tracing (`tracemalloc` ON + OS Peak RSS):

| Radius (µm) | Method | Wall Time (ms, No tracemalloc) | Peak tracemalloc (MiB) | Fresh OS Peak RSS (MiB) | Verdict |
|---:|---|---:|---:|---:|---|
| 55 | `exp106_a4_affine` | 1078.7 | 83.07 | 213.9 | `SUPPORT` |
| 55 | `exp107_a4_excl_both` | 1029.2 | 83.07 | 209.6 | `ABSTAIN` |
| 55 | `exp107_a4_unified_op_null` | 1694.6 | 83.06 | 212.8 | `SUPPORT` |
| 55 | `exp107_m2_cond_null` | 1786.3 | 37.53 | 179.3 | `ABSTAIN` |
| 55 | `exp107_m3_outward_depth` | 2149.9 | 52.24 | 194.2 | `SUPPORT` |
| 95 | `exp106_a4_affine` | 1892.7 | 189.98 | 304.7 | `SUPPORT` |
| 95 | `exp107_a4_excl_both` | 2853.0 | 189.98 | 305.0 | `SUPPORT` |
| 95 | `exp107_a4_unified_op_null` | 2962.3 | 189.98 | 304.7 | `SUPPORT` |
| 95 | `exp107_m2_cond_null` | 2597.2 | 43.99 | 186.7 | `SUPPORT` |
| 95 | `exp107_m3_outward_depth` | 2942.1 | 59.43 | 202.7 | `SUPPORT` |
| 130 | `exp106_a4_affine` | 2795.5 | 296.05 | 389.7 | `SUPPORT` |
| 130 | `exp107_a4_excl_both` | 4155.7 | 296.05 | 390.9 | `SUPPORT` |
| 130 | `exp107_a4_unified_op_null` | 4569.4 | 296.05 | 390.1 | `SUPPORT` |
| 130 | `exp107_m2_cond_null` | 4074.5 | 52.18 | 195.8 | `SUPPORT` |
| 130 | `exp107_m3_outward_depth` | 4553.6 | 68.23 | 212.3 | `SUPPORT` |

- **Updated Unscored Validation Design (`round10_7_proposed_validation_design.json`):** Replaces the `55,296`-observation cross with a balanced `16`-cell × `24`-parent (`384` primary single-acquisition instances) screen plus named adverse strata, marks `PURE_NOISE x signal_only` structurally unavailable, documents exact `11.73%` (`N=24`) vs `99`-trial (`3%`) binomial bounds, and leaves `SeedSequence` root `1070000` unspent.
