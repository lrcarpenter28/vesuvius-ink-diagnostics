# Round 10.6 — Local Repairs, Shared-Input Development Matrix & Proposed Validation Design

- **Generated (UTC):** `2026-12-22T05:56:12.615296+00:00`
- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`
- **Git locks:** `project_head = 2291886f3d941c284e7feb5d048ee635b80035ea`, `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`
- **Runner parent high-water RSS (reported once):** `6387.39 MiB` (per-method isolated subprocess RSS reported separately in Section 5).
- **Governance holds preserved:** Method promotion, sheet/ink attribution (`PHerc0813_B02_w01_cc0046` and `PHerc0813_B02_w02_cc0054` remain unresolved with frozen `v2` records intact), LOBO (descriptive only), one-use evaluation, neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.

## 1. Flat Counterexample & Displaced Controls (`8` Worlds, `dz ∈ {0.25, 0.85, 2.50}`)
Tests whether repaired arms & shared-input guards reject Ada's mixed-unrelated & common-noise counterexamples while retaining true matches (and honestly abstaining where single-scan `0.25`-voxel trilinear mixing is indistinguishable).

| Condition | dz (vx) | Legacy Zero-Orig | Exp C3b | Exp A3 | Exp A4 | Sym A3∩A4 | Excl Both | **Op-Null A4** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `null_noise_common` | 0.25 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0/8 | 0/8 |
| `null_noise_common` | 0.85 | 2/8 | 4/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_noise_common` | 2.50 | 1/8 | 1/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_noise_independent` | 0.25 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_noise_independent` | 0.85 | 1/8 | 1/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_noise_independent` | 2.50 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_latents_mixed_common` | 0.25 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0/8 | 0/8 |
| `null_latents_mixed_common` | 0.85 | 3/8 | 4/8 | 1/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_latents_mixed_common` | 2.50 | 1/8 | 2/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_latents_mixed_independent` | 0.25 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0/8 | 0/8 |
| `null_latents_mixed_independent` | 0.85 | 3/8 | 3/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_latents_mixed_independent` | 2.50 | 1/8 | 2/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_latents_mixed_quiet` | 0.25 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0/8 | 0/8 |
| `null_latents_mixed_quiet` | 0.85 | 3/8 | 5/8 | 1/8 | 1/8 | 1/8 | 0/8 | 0/8 |
| `null_latents_mixed_quiet` | 2.50 | 1/8 | 2/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_latents_separate_independent` | 0.25 | 1/8 | 1/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_latents_separate_independent` | 0.85 | 1/8 | 1/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `null_latents_separate_independent` | 2.50 | 1/8 | 2/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `positive_same_independent` | 0.25 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0/8 | 0/8 |
| `positive_same_independent` | 0.85 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0/8 | 8/8 |
| `positive_same_independent` | 2.50 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| `positive_displaced_18um_indep` | 0.25 | 8/8 | 8/8 | 7/8 | 5/8 | 5/8 | 0/8 | 0/8 |
| `positive_displaced_18um_indep` | 0.85 | 8/8 | 8/8 | 6/8 | 2/8 | 2/8 | 0/8 | 2/8 |
| `positive_displaced_18um_indep` | 2.50 | 8/8 | 8/8 | 6/8 | 2/8 | 2/8 | 2/8 | 2/8 |
| `negative_displaced_34um_indep` | 0.25 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `negative_displaced_34um_indep` | 0.85 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| `negative_displaced_34um_indep` | 2.50 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |

## 2. Decoupled Immutable-Scene Causal Factorial (Fixes `M 3307 / 3369 / 3384 / 3764 / 3768 / 3783`)
- **Strict Noise-Mode Invariance Verified Across All `80` Scenes:** `joint_count_changes = 0`, `truth_class_changes = 0`, `true_err_changes = 0`.
- Pure-noise scenes carry `PURE_NOISE_NULL` with undefined (`None`) displacement; `pitch × direction` crossed independently; `tilted_partial_overlap` and `asymmetric_pinch_fold` preserve `>= 64` residual joint centers after one-sided exclusion while `flat_subvoxel_dz0p25` logs `None` (plotted as labeled gaps, never `0.0`).

## 3. Continuous-Parent Dev Controls (Dual Rotation × Shear Signs, Partial Overlap & Repaired Endpoints)
- **Physical Sources:** `4` continuous `2.0 µm` master parents (`32` crossed cells), `min_loewner_eigenvalue_diff = -1e-12` (guaranteed PSD dominance `>= 0`), `mc_batch_threshold_unstable_cases = 1`.

| Method Arm | Correct Ret. | Wrong Sup. | Unrel. Sup. | Err/Accept | Cens/Strad Contra | Nominal 95% CI | Top-12 Native Bad |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref106_weaver_legacy_zero_origin_dog` | 17/18 | 3/10 | 1/4 | 19.1% | 0/0 | — | 0/12 (0.0%) |
| `exp106_c3b_buffered_quad` | 17/18 | 3/10 | 3/4 | 26.1% | 0/0 | — | 0/12 (0.0%) |
| `exp106_a3_rigid` | 12/18 | 1/10 | 0/4 | 7.7% | 0/0 | 23/28 (82.1%) | 1/12 (8.3%) |
| `exp106_a4_affine` | 13/18 | 0/10 | 0/4 | 0.0% | 0/0 | 26/28 (92.9%) | 0/12 (0.0%) |
| `exp106_a3_a4_conjunction` | 11/18 | 0/10 | 0/4 | 0.0% | 0/0 | — | Infeasible (n=11) |
| `exp106_a4_excl_both` | 2/18 | 0/10 | 0/4 | 0.0% | 0/0 | 26/28 (92.9%) | Infeasible (n=2) |
| `exp106_a4_operator_null` | 13/18 | 0/10 | 0/4 | 0.0% | 0/0 | 26/28 (92.9%) | 0/12 (0.0%) |

## 4. Exposed Real-CT 50-Pass Paired Audit (`PHerc0800_B04` & `PHerc0813_B02`)
- **Exact Parity with Ada (`check_shared_inputs.json`):** `50/50` passes (`max_corr_diff = 0.0`).
- Separate `T 1308` legacy voters vs `M 1700` strict voters, paired per-side surrogate seeds, experimental `mask_only` runs (exact lag-grid parity asserted), and target-anchored shams matched on postfilter `n_ov0` + median lag coverage (marking infeasible matches explicitly):
  - `PHerc0800_B04_w12_cc0034_plus_side`: voters orig `T1308=6378` / `M1700=6378` -> excl_B `T1308=2075` / `M1700=1975`; orig conj=`SUPPORT`, op_null=`SUPPORT` (`SUPPORTED_IN_TOLERANCE`), excl_both=`ABSTAIN`; excl_A refilt/mo=`['ABSTAIN', 'ABSTAIN']`, excl_B refilt/mo=`['ABSTAIN', 'ABSTAIN']`; matched sham_A=`['SUPPORT', 'SUPPORT', 'SUPPORT', 'SUPPORT']`, sham_B=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`.
  - `PHerc0800_B04_w09_cc0006_minus_side`: voters orig `T1308=579` / `M1700=579` -> excl_B `T1308=151` / `M1700=151`; orig conj=`SUPPORT`, op_null=`SUPPORT` (`SUPPORTED_IN_TOLERANCE`), excl_both=`ABSTAIN`; excl_A refilt/mo=`['ABSTAIN', 'ABSTAIN']`, excl_B refilt/mo=`['ABSTAIN', 'ABSTAIN']`; matched sham_A=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`, sham_B=`['ABSTAIN', 'INFEASIBLE', 'INFEASIBLE', 'INFEASIBLE']`.
  - `PHerc0800_B04_w09_cc0006_plus_side`: voters orig `T1308=538` / `M1700=538` -> excl_B `T1308=139` / `M1700=139`; orig conj=`ABSTAIN`, op_null=`ABSTAIN` (`ABSTAIN_MC_BATCH_THRESHOLD_UNSTABLE`), excl_both=`ABSTAIN`; excl_A refilt/mo=`['ABSTAIN', 'SUPPORT']`, excl_B refilt/mo=`['ABSTAIN', 'ABSTAIN']`; matched sham_A=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`, sham_B=`['ABSTAIN', 'ABSTAIN', 'ABSTAIN', 'ABSTAIN']`.

## 5. Full-Operator Subprocess Profile (`M 4419`) & Unscored Proposed Validation Design
- Measured end-to-end full-operator latency and isolated fresh-subprocess OS peak RSS across `12` `(radius, method)` combinations (range `220.0`–`398.1 MiB`).
- **Proposed Continuous-Parent Validation Design (`round10_6_proposed_validation_design.json`):** Unscored specification reserving `SeedSequence` root `1070000` for `24` continuous physical parents (`8.640`/`9.362 µm` × `A_to_B`/`B_to_A` × 4 overlap geometries × dual rot/shear signs × decoupled radii) ready to freeze alongside the returning Co-Scientist commission before scoring any new validation sources.
