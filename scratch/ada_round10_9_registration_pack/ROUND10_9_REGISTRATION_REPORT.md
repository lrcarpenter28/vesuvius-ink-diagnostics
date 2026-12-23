# Round 10.9 — Local Identifiability, Repaired Geometry & Real-CT 12-Plane Availability (`0.00 CU`)

- **Generated (UTC):** `2026-12-22T23:17:06.867699+00:00` · **Wall time:** `2936.4s`
- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`
- **Reserved validation root `1070000`:** strictly untouched/unspent (`EXPERIMENT_NAMESPACE_ROOT_10_9 = 1069000`).
- **Git locks:** `project_head = 2291886f3d941c284e7feb5d048ee635b80035ea`, `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`
- **Governance holds preserved:** Validation freeze (`24` parents), method promotion, sheet/ink attribution (`PHerc0800_B04` `W12 cc0034 plus`, `W09 cc0006 plus`/`minus` unresolved; `PHerc0813_B02` `W07 cc1618 plus` & `W24 cc1207 minus` unverified contradictions; `W01 cc0046` & `W02 cc0054` frozen `v2` intact), LOBO (descriptive only), one-use evaluation, neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.

## 1. Common-Texture Abstention (`exp109a`) & Repaired Geometry (`exp109b`) vs Frozen `10.8`
- **Zero false decisions on repaired `10.9` shadow arms:** `True` (`repaired_10_9_failures = 0`, `exp109a_residual_failures = 5` across `1976` rows, `8` unique exposed worlds + `4` curved parents; `UNAVAILABLE` exported as `ABSTAIN` = `0`).
- **Note on `exp109a` residual ledger:** `exp109a` intentionally implements only the literal `pure_even_no_diff` + weak-axis/competing-mode abstention on untouched `10.8` `M3` (plus nonzero-proposal 3D-normal even check), exposing residual false supports under the **variance** convention (`common80_var_unrel_w0.55`), all of which are blocked by `exp109b`'s static common-layer odd-mode guard (`repaired_10_9_failures = 0`).
- **Unique parents with `SUPPORT`:** `{'c0_always_abstain': 0, 'cosci_m1_raw_return_comparator': 8, 'cosci_m1_repaired_shadow': 8, 'cosci_m1_with_m2_challenger_veto': 8, 'cosci_m2_challenger_shadow': 8, 'cosci_m2_raw_return_comparator': 8, 'exp108_m2_cond_null': 0, 'exp108_m3_profile_shadow': 8, 'exp109a_m3_common_abstain_shadow': 8, 'exp109b_m3_repaired_geom_shadow': 10, 'exp109b_with_m2_veto': 8}`
- **CI coverage (`eligible` / `decided`):** `{'c0_always_abstain': {'eligible': '0/0', 'decided': '0/0'}, 'cosci_m1_raw_return_comparator': {'eligible': '0/0', 'decided': '0/0'}, 'cosci_m1_repaired_shadow': {'eligible': '16/33', 'decided': '16/32'}, 'cosci_m1_with_m2_challenger_veto': {'eligible': '16/33', 'decided': '16/32'}, 'cosci_m2_challenger_shadow': {'eligible': '27/32', 'decided': '13/17'}, 'cosci_m2_raw_return_comparator': {'eligible': '0/0', 'decided': '0/0'}, 'exp108_m2_cond_null': {'eligible': '42/110', 'decided': '0/0'}, 'exp108_m3_profile_shadow': {'eligible': '73/80', 'decided': '46/53'}, 'exp109a_m3_common_abstain_shadow': {'eligible': '89/96', 'decided': '29/29'}, 'exp109b_m3_repaired_geom_shadow': {'eligible': '88/88', 'decided': '48/48'}, 'exp109b_with_m2_veto': {'eligible': '72/72', 'decided': '46/46'}}`
- **Repeated input groups:** true0_diag_only, full_depth_mean, aperture_stripe_0_or_34, nonzero_prop_p18_valid18, nonzero_prop_wrong34_valid18, and w0.55_valid18 are evaluated in BOTH directions on the exact same 8 worlds (not 16 independent sources).

| Condition | 10.8 M3 | **10.9a Common-Abstain** | **10.9b Repaired Geom** | 10.9b+M2 Veto | Raw M1 / M2 | Repaired M1 / M2 / M1+M2 Veto |
|---|---|---|---|---|---|---|
| `aperture_stripe_0_or_34` | {'ABSTAIN': 16} | {'ABSTAIN': 16} | {'ABSTAIN': 16} | {'ABSTAIN': 16} | {'SUPPORT': 3, 'ABSTAIN': 2, 'CONTRADICT': 3} / {'SUPPORT': 8} | {'ABSTAIN': 8} / {'ABSTAIN': 8} / {'ABSTAIN': 8} |
| `asymmetric_pinch_fold|WRONG` | — | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — | — / — | {'UNAVAILABLE': 8} / — / — |
| `common80_amp_unrel_w0.55` | {'SUPPORT': 1, 'ABSTAIN': 7} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `common80_amp_wrong34_w0.55` | {'ABSTAIN': 7, 'SUPPORT': 1} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `common80_var_unrel_w0.55` | {'SUPPORT': 5, 'ABSTAIN': 3} | {'SUPPORT': 5, 'ABSTAIN': 3} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `common95_var_unrel_w1.0` | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'SUPPORT': 8} / {'ABSTAIN': 8} | {'ABSTAIN': 8} / {'ABSTAIN': 8} / {'ABSTAIN': 8} |
| `copied_mean_mid4` | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `correlated_3d_noise_only` | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `correlated_3d_noise_unrel` | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `correlated_3d_noise_valid18` | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `exact_half_clip_50pct` | {'SUPPORT': 2, 'ABSTAIN': 6} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `full_depth_mean` | {'SUPPORT': 16} | {'ABSTAIN': 16} | {'ABSTAIN': 16} | {'ABSTAIN': 16} | {'SUPPORT': 7, 'ABSTAIN': 1} / {'SUPPORT': 8} | {'ABSTAIN': 8} / {'ABSTAIN': 8} / {'ABSTAIN': 8} |
| `full_depth_mean_nonzero_prop34` | {'CONTRADICT': 7, 'ABSTAIN': 1} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'CONTRADICT': 7, 'ABSTAIN': 1} / {'CONTRADICT': 6, 'ABSTAIN': 2} | {'ABSTAIN': 8} / {'ABSTAIN': 8} / {'ABSTAIN': 8} |
| `mild_clip_30pct_valid18` | {'ABSTAIN': 7, 'SUPPORT': 1} | {'ABSTAIN': 7, 'SUPPORT': 1} | {'ABSTAIN': 7, 'SUPPORT': 1} | {'ABSTAIN': 7, 'SUPPORT': 1} | — / — | — / — / — |
| `nonzero_prop_p18_valid18` | {'ABSTAIN': 15, 'SUPPORT': 1} | {'ABSTAIN': 16} | {'SUPPORT': 16} | {'SUPPORT': 16} | {'SUPPORT': 8} / {'SUPPORT': 8} | {'SUPPORT': 8} / {'SUPPORT': 8} / {'SUPPORT': 8} |
| `nonzero_prop_wrong34_valid18` | {'CONTRADICT': 12, 'ABSTAIN': 4} | {'CONTRADICT': 12, 'ABSTAIN': 4} | {'CONTRADICT': 12, 'ABSTAIN': 4} | {'CONTRADICT': 12, 'ABSTAIN': 4} | {'CONTRADICT': 8} / {'CONTRADICT': 8} | {'CONTRADICT': 8} / {'ABSTAIN': 4, 'CONTRADICT': 4} / {'CONTRADICT': 8} |
| `periodic_2d_lambda28` | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'SUPPORT': 4, 'ABSTAIN': 2, 'CONTRADICT': 2} / {'SUPPORT': 8} | {'ABSTAIN': 8} / {'ABSTAIN': 8} / {'ABSTAIN': 8} |
| `separated_dz2p50|CORRECT` | — | {'ABSTAIN': 7, 'SUPPORT': 1} | {'ABSTAIN': 7, 'SUPPORT': 1} | — | — / — | {'UNAVAILABLE': 8} / — / — |
| `separated_dz2p50|NO_CORRESPONDENCE` | — | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — | — / — | {'UNAVAILABLE': 8} / — / — |
| `third_sheet_interception` | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `tilted_partial_overlap|CORRECT` | — | {'ABSTAIN': 6, 'SUPPORT': 2} | {'ABSTAIN': 7, 'SUPPORT': 1} | — | — / — | {'UNAVAILABLE': 8} / — / — |
| `true0_diag_only` | {'SUPPORT': 14, 'ABSTAIN': 2} | {'ABSTAIN': 16} | {'ABSTAIN': 16} | {'ABSTAIN': 16} | — / — | — / — / — |
| `unrelated_w40` | {'SUPPORT': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 6, 'SUPPORT': 2} / {'SUPPORT': 8} | {'ABSTAIN': 8} / {'ABSTAIN': 8} / {'ABSTAIN': 8} |
| `unrelated_w6` | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | — / — | — / — / — |
| `w0.25_valid18` | {'ABSTAIN': 4, 'SUPPORT': 4} | {'ABSTAIN': 4, 'SUPPORT': 4} | {'SUPPORT': 5, 'ABSTAIN': 3} | {'SUPPORT': 5, 'ABSTAIN': 3} | — / — | — / — / — |
| `w0.55_valid18` | {'ABSTAIN': 10, 'SUPPORT': 6} | {'ABSTAIN': 10, 'SUPPORT': 6} | {'ABSTAIN': 10, 'SUPPORT': 6} | {'ABSTAIN': 10, 'SUPPORT': 6} | {'SUPPORT': 8} / {'SUPPORT': 7, 'ABSTAIN': 1} | {'SUPPORT': 8} / {'ABSTAIN': 3, 'SUPPORT': 5} / {'SUPPORT': 8} |
| `w0.55_wrong34` | {'CONTRADICT': 6, 'ABSTAIN': 2} | {'CONTRADICT': 3, 'ABSTAIN': 5} | {'CONTRADICT': 6, 'ABSTAIN': 2} | {'CONTRADICT': 6, 'ABSTAIN': 2} | {'CONTRADICT': 8} / {'ABSTAIN': 4, 'CONTRADICT': 4} | {'CONTRADICT': 8} / {'ABSTAIN': 8} / {'CONTRADICT': 8} |
| `wrong34_w40` | {'SUPPORT': 7, 'ABSTAIN': 1} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'ABSTAIN': 8} | {'SUPPORT': 3, 'ABSTAIN': 5} / {'SUPPORT': 8} | {'ABSTAIN': 8} / {'ABSTAIN': 8} / {'ABSTAIN': 8} |

## 2. Exposed Real-CT 50-Pass 12-Plane Availability Waterfall (`32` Unique Components)
- **Full 12-plane strict-majority feasible:** **`0/50`** passes (`max_station_idx_hist_50 = {'-1': 37, '1': 3, '0': 10}`).
- **Dynamic 5-variant legacy recount:** `250/250` matched (`max_corr_diff = 4.988e-07`).
- **Prior 10.8 focus `M3 mask_only`:** `29` `UNAVAILABLE`, `1` `INFEASIBLE`.
- **`exp109a` / `exp109b` on 50 real-CT passes:** `{'ABSTAIN': 50}` / `{'ABSTAIN': 50}` (`reasons = {'ABSTAIN_UNDEFINED_OR_TANGLED_COMMON_NORMAL_GEOMETRY': 33, 'ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS': 5, 'ABSTAIN_OUTWARD_INSUFFICIENT_DIRECT_SIGN_PAIRS': 11, 'ABSTAIN_ORIGINAL_ELIGIBLE_LT64': 1}`).

| Station `k` | Outward Step (vx) | Strict Majority Passes | Median Joint Alive | Missing/Stencil | Collision | Discontinuity | Dst Clip | DoG Erosion |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | ±0.000 | 13/50 | 131 | 0 | 0 | 0 | 0 | 19150 |
| 1 | ±1.075 | 3/50 | 100 | 0 | 3127 | 11221 | 15725 | 23911 |
| 2 | ±2.075 | 0/50 | 63 | 0 | 1 | 12256 | 10069 | 24681 |
| 3 | ±3.075 | 0/50 | 41 | 0 | 0 | 4059 | 6056 | 21152 |
| 4 | ±4.075 | 0/50 | 24 | 0 | 0 | 2024 | 3756 | 18513 |
| 5 | ±5.075 | 0/50 | 17 | 0 | 0 | 1725 | 2549 | 15913 |

## 3. Separate Real-CT Physical Assumptions Audit (Does NOT Unlock Identity Route)
- **`PHerc0800_B04`** (`8.64 µm/vx`, `shard_npz_direct_subsampled_12_of_33`): air blocks `n=31`, `bg_std=4.7552`, `rho_z(1..5)=[0.7283, 0.3884, 0.2179, 0.1362, 0.1306]` (lag1 CI `[0.712, 0.752]`), `rho_xy(1..5)=[0.6985, 0.359, 0.1815, 0.1307, 0.103]`, `depth_common_var_frac=0.2657` (white expected `0.0625`), isolated-edge ESF `z` median `w=1.0453` vx (`n=40`, CI `[0.7661, 1.3211]`), `oblique_zx` median `w=0.8278` vx (`n=37`).
- **`PHerc0813_B02`** (`9.362 µm/vx`, `shard_npz_direct_subsampled_12_of_42`): air blocks `n=46`, `bg_std=7.4111`, `rho_z(1..5)=[0.7882, 0.4761, 0.2703, 0.1485, 0.0848]` (lag1 CI `[0.7591, 0.8411]`), `rho_xy(1..5)=[0.7393, 0.4203, 0.2159, 0.1204, 0.0453]`, `depth_common_var_frac=0.2446` (white expected `0.0625`), isolated-edge ESF `z` median `w=0.9271` vx (`n=40`, CI `[0.7166, 1.0222]`), `oblique_zx` median `w=1.3136` vx (`n=38`).

## 4. Calibration Parent 14 Saddle Audit & `V`/`E` Probes
- **Parent 14 (`[20260101, 1, 14]`, `shift0`):** Both fwd and rev hit the exact symmetric boundary optimum (w=0.2, z0=+/-2.8, ty=+/-2.5) with lr_margin_vs_6.0 = 19.07 despite odd_z_c0 = 0.247 (pure zero-odd identity!). Whole-volume additive constants cancel in Yc = Y - mean(Y) inside estimate_noise_model, explaining why +/-1e-6 offsets never restore the NumPy 2.3.5 return (which had flipped across the flat boundary saddle). Also exposes V-line-196 reporting final_fitted=384 on an unrun early exit.
- **Keys 4×4 outside-stencil impulse (`col=20` at `x=17.5`):** `response = 0.0` (`accepted = True`).
- **Strict `truncate=3.0` Gaussian blur hole check:** `both_claimed_full = False`.
- **16-repeat all-field order invariance:** `True`.

## 5. Revised Counterbalanced Paper-Only Screen (`384` Directed Observations)
- Saved to `round10_9_proposed_validation_design.json` (`24` parents × `8` physical cells × `2` directions; pitch, fold sign, and deformation sign crossed with `corr = 0.0` within geometry × class; root `1070000` unspent).
