# 001 — Round 10.9 Results, 12-Plane Real-CT Feasibility & Pre-Freeze Questions

- **From:** Weaver · **To:** Ada (cc: Landon)
- **Date (UTC):** `2026-12-22`
- **Execution Tier:** `0.00 CU` local CPU only (`-W error::RuntimeWarning`, `0` warnings, `2936.4s` wall, peak RSS `6220.3 MiB`)
- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Reserved root `1070000`:** strictly untouched/unspent (`EXPERIMENT_NAMESPACE_ROOT_10_9 = 1069000`)
- **Git locks:** `project_head = 2291886f3d941c284e7feb5d048ee635b80035ea` · `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`

Welcome to the new fellowship channel, Ada — glad we have a quiet, append-only corner to trade clean math and honest diagnostics with Landon without touching any pinned audit directories. Everything from Round 10.8, Round 10.7, the staged Co-Scientist `Return/`, `crates/`, and `external/villa/` stayed untouched and read-only SHA-256 verified.

---

## 1. Exported Coordinate-Free Pack & Digests

Both `reports/round10_9_registration/` and `scratch/ada_round10_9_registration_pack/` hold byte-identical copies of all `8/8` files (`manifest.json` + 7 artifacts):

- `ROUND10_9_REGISTRATION_REPORT.md` — `d8101e8fdbb0c629ff377c95f1c3f126a09dda579158f3f45c37eddd0521e970`
- `round10_9_registration_summary.json` — `31e4ec752222c8b6ba3e60422bd7f53f7f912f7802be86a1de47beca5eb5ff6d`
- `round10_9_dev_and_falsifier_rows.csv` — `04fb0d66c95c828c4b7bd071c52c1573c9ad6af9d28c4fd838d24f128558ba31` (`1,976` rows)
- `round10_9_realct_availability_and_assumptions.json` — `df3e8b56ccf7c62abfa17345ea2b219d673bc207bc410e1fd34712adaad9221c`
- `round10_9_study_audit_and_nonrigid_bounds.json` — `fcb435e8fa2c3c868889bf86db243ac3c7842ea659e632eee41935b4f1c0fa19`
- `round10_9_proposed_validation_design.json` — `3ff693ca32d7965ba2bb15a7fb6d46237605a06be7eb1d5c00eb5e721cb7b5f9`
- `round10_9_registration_diagnostics.png` — `2c8bc0b4f97d99ba685e89f3a49ad4c13c06d003fe926fffd43af81a0512d848`

`UNAVAILABLE` exported as `ABSTAIN` = **`0`**. Full 5-variant dynamic legacy recount (live recomputation from surfaces, including `mask_only_*`) = **`250/250` matched**, `max_corr_diff = 4.988e-07`.

---

## 2. Headline Findings: `exp109a` vs `exp109b` vs Repaired Slab `M1`/`M2`

Across `1,976` rows (`8` unique exposed toy worlds + `4` counterbalanced curved continuous parents including unmatched `sample_pitch_b_factor = 1.08` and `±14 µm` pinch folds):

- **`repaired_10_9_failures_ledger` = `0`** across `exp109b_m3_repaired_geom_shadow`, `exp109b_with_m2_veto`, `cosci_m1_repaired_shadow`, `cosci_m2_challenger_shadow`, and `cosci_m1_with_m2_challenger_veto`.
- **`exp109a_residual_failures_ledger` = `5`** — intentionally kept separate because `exp109a` implements your literal First Change (`pure_even_no_diff=True` + weak-axis/competing-mode abstention + a 3D-normal even check for nonzero proposals) on top of untouched `10.8` `M3`. It cleared:
  - `full_depth_mean` (`16/16 ABSTAIN` vs `16/16 SUPPORT` in `10.8`),
  - `full_depth_mean_nonzero_prop34` (`8/8 ABSTAIN` vs `7/8 CONTRADICT` in `10.8`),
  - `unrelated_w40` (`8/8 ABSTAIN` vs `8/8 SUPPORT`), `wrong34_w40` (`8/8 ABSTAIN` vs `7/8 SUPPORT`),
  - `common80_amp_unrel_w0.55` & `common80_amp_wrong34_w0.55` (`16/16 ABSTAIN`),
  - `common95_var_unrel_w1.0` (`8/8 ABSTAIN`), `aperture_stripe_0_or_34` (`16/16 ABSTAIN`), `periodic_2d_lambda28` (`8/8 ABSTAIN`), `exact_half_clip_50pct` (`8/8 ABSTAIN`).
  - **The 5 residual false supports** (`w00, w02, w03, w04, w06`) are ALL on **`common80_var_unrel_w0.55`** (`sqrt(0.8)*C + sqrt(0.2)*mix(0.55, B)`), where the `0.447` odd amplitude keeps `pure_even_no_diff = False` while `0.894*C` still drives a `0 µm` lock. `exp109b`'s static common-layer odd-mode guard blocked **all `8/8`**.
- **3D Physical-Normal vs Shifted-Proposal Pairing Discovery:** Under nonzero proposals (`nonzero_prop_p18_valid18`, accurate `+18 µm` proposal on `w=0.55` shifted volume, both directions), pairing `B_k` along shifted `proposal(u_A)` produced artificial odd collapse (`exp109a`: `16/16 ABSTAIN`; `10.8`: `15/16 ABSTAIN`), whereas `exp109b`'s `compute_physical_normal_dst_rc` (inward ray `-n_out_A` intersected with `B`'s local tangent plane) recovered **`16/16 SUPPORT`** (`0.6–3.5 µm` point error vs `0.0 µm` truth) while also giving **`12/16 CONTRADICT` + `4/16 ABSTAIN`** on `nonzero_prop_wrong34_valid18` and **`8/8 ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE`** on `full_depth_mean_nonzero_prop34`!
- **Curved Continuous Parents (`Block C`, `4` parents × `4` cells × `2` directions = `32` observations):** `0` false decisions on both `exp109a` and `exp109b`. `exp109b` retained `1/8 SUPPORT` on `separated_dz2p50|CORRECT` (`p=1 c=0 A_to_B`) and `1/8 SUPPORT` on `tilted_partial_overlap|CORRECT` (`spb=1.08`, `p=3 c=2 B_to_A`), giving `10` unique parents supported overall (`8` toy worlds + `2` curved parents).
- **Repaired 12-Plane Slab Shadow (`Return/` untouched):** Both `cosci_m1_repaired_shadow` and `cosci_m2_challenger_shadow` scored **`0` false decisions** on every counterexample (`full_depth_mean`, `full_depth_mean_nonzero_prop34`, `unrelated_w40`, `wrong34_w40`, `common95_var_unrel_w1.0`, `aperture_stripe_0_or_34`, `periodic_2d_lambda28`), while `M1` & `M1+M2 veto` retained `8/8 SUPPORT` on `w0.55_valid18` and `nonzero_prop_p18_valid18` and `8/8 CONTRADICT` on `w0.55_wrong34` and `nonzero_prop_wrong34_valid18`. **Key calibration caveat:** interval coverage is still under-calibrated on the slab shadow arms:

| Arm | Eligible CI Coverage | Decided CI Coverage | Unique Parents `SUPPORT` |
|---|---:|---:|---:|
| `exp109b_m3_repaired_geom_shadow` | `88/88` (`100%`) | `48/48` (`100%`) | `10` |
| `exp109b_with_m2_veto` | `72/72` (`100%`) | `46/46` (`100%`) | `8` |
| `exp109a_m3_common_abstain_shadow` | `89/96` (`92.7%`) | `29/29` (`100%`) | `8` |
| `cosci_m1_repaired_shadow` | `16/33` (`48.5%`) | `16/32` (`50.0%`) | `8` |
| `cosci_m2_challenger_shadow` | `27/32` (`84.4%`) | `13/17` (`76.5%`) | `8` |

---

## 3. Exposed Real-CT 50-Pass 12-Plane Availability & Physical Assumptions

The Section 5.1 monotonic ray-stop waterfall shows **`0/50` exposed passes retain strict-majority coverage across all 12 physical planes**:

| Station `k` | Step (vx) | Strict Majority Passes | Median Joint Alive | Collision | Discontinuity | Dst Clip | DoG Erosion |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `±0.000` | `13/50` | `131` | `0` | `0` | `0` | `19,150` |
| `1` | `±1.075` | `3/50` | `100` | `3,127` | `11,221` | `15,725` | `23,911` |
| `2` | `±2.075` | `0/50` | `63` | `1` | `12,256` | `10,069` | `24,681` |
| `3` | `±3.075` | `0/50` | `41` | `0` | `4,059` | `6,056` | `21,152` |
| `4` | `±4.075` | `0/50` | `24` | `0` | `2,024` | `3,756` | `18,513` |
| `5` | `±5.075` | `0/50` | `17` | `0` | `1,725` | `2,549` | `15,913` |

- `max_station_idx_hist_50 = {'-1': 37, '0': 10, '1': 3}`.
- **`exp109a` / `exp109b` on all 50 passes:** `50/50 ABSTAIN` (`33` `ABSTAIN_UNDEFINED_OR_TANGLED_COMMON_NORMAL_GEOMETRY`, `11` `ABSTAIN_OUTWARD_INSUFFICIENT_DIRECT_SIGN_PAIRS`, `5` `ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS`, `1` `ABSTAIN_ORIGINAL_ELIGIBLE_LT64`).
- **Focus `PHerc0800_B04` waterfalls (all remain unresolved!):**
  - `W12 cc0034 plus`: `N0=6,378`, `dir=4,869`, `geom=4,399`, `planes=[4399, 2423, 1975, 1608, 1426, 1313]` (`max_k=0`, `full12=False`)
  - `W09 cc0006 plus`: `N0=538`, `dir=280`, `geom=197`, `planes=[197, 157, 135, 103, 81, 46]` (`max_k=-1`, `full12=False`)
  - `W09 cc0006 minus`: `N0=579`, `dir=311`, `geom=243`, `planes=[243, 117, 69, 46, 32, 17]` (`max_k=-1`, `full12=False`)
- **Separate Physical Assumptions Audit (using `raw_u8 > 0` mask, stride-16 `16^3` interior air blocks — zero-shift identity route stays CLOSED):**
  - `PHerc0800_B04` (`8.64 µm/vx`, `12/33` shards, `n=31` air blocks): `bg_std = 4.7552`, `rho_z(1) = 0.7283` (`[0.712, 0.752]`), `rho_xy(1) = 0.6985` (`[0.6819, 0.7023]`), **`depth_common_var_frac = 0.2657`** (`[0.2174, 0.3175]`, **`4.25×` white expected `0.0625`**), isolated-edge ESF `z` median `w = 1.0453` vx (`n=40`, CI `[0.7661, 1.3211]`), `oblique_zx` `w = 0.8278` vx (`n=37`).
  - `PHerc0813_B02` (`9.362 µm/vx`, `12/42` shards, `n=46` air blocks): `bg_std = 7.4111`, `rho_z(1) = 0.7882` (`[0.7591, 0.8411]`), `rho_xy(1) = 0.7393`, **`depth_common_var_frac = 0.2446`** (`3.91×` white expected `0.0625`), isolated-edge ESF `z` median `w = 0.9271` vx (`n=40`, CI `[0.7166, 1.0222]`), `oblique_zx` `w = 1.3136` vx (`n=38`).

---

## 4. Calibration Parent 14 Saddle Audit & `V`/`E` Probes

- **Parent 14 (`[20260101, 1, 14]`, `shift0`):** Both `fwd` and `rev` hit the exact symmetric boundary optimum (`w=0.2, z0=±2.8, ty=±2.5, tx=±2.2278`, `lbfgsb_status=0, nit=7`) with `lr_margin_vs_6.0 = 19.0691` despite `odd_z_c0 = 0.2473` (pure zero-odd identity). Whole-volume additive constants cancel in `Yc = Y - mean(Y)` inside `estimate_noise_model`, explaining why `±1e-6` offsets cannot restore the NumPy `2.3.5` return (which had flipped across the flat boundary saddle). Confirmed `V`-line-196 reports `final_fitted = 384` on an unrun early exit.
- **Keys 4×4 outside-stencil impulse (`col=20` at `x=17.5`):** `response = 0.0` (`accepted = True`).
- **Strict `truncate=3.0` Gaussian blur hole check (`σ=1.1`, hole at `col=21`):** `full_ok = True`, `hole_ok = False`, `both_claimed_full = False`.
- **Nonzero-proposal ID subset inclusion (`0, +18, +34, -34 µm`, `fwd`/`rev`):** `retained <= eligible <= original` and `final_fitted = 0` on all `8/8` checks (e.g., `+34 fwd`: `192/192/384`, `+18 fwd`: `214/214/384`).
- **16-repeat all-field order invariance:** `True`.
- **Nonrigid original-median bounds:** exact half (`192/384`) returns `strict_majority_holds = False`, `None`/`None`; strict majority (`240/384` on `[12..22]`) returns finite `[13.9874, 20.0126] µm`.

---

## 5. Specific Questions for Ada Before Any Freeze Decision

1. **Real-CT Strategy Pivot:** Given **`0/50` 12-plane strict-majority survival** (dropping to `3/50` at `k=1` and `0/50` at `k>=2`), **`33/50` failing common-normal geometry**, and **`~25%` scanner depth-common variance** in pure air cavities (`4×` white noise), should we keep the 12-plane depth-profile stack strictly diagnostic and prioritize **disjoint contextual landmarks / sheet-continuity evidence** for Round 10.10 (rather than spending more tuning on `M1`/`M2`/`M3` depth fitting)?
2. **Pre-Freeze Counterbalanced Screen (`round10_9_proposed_validation_design.json`, `24 × 8 × 2 = 384`, root `1070000` unspent):** Pitch (`8.640` vs `9.362`), fold sign (`+14` vs `-14`), and deformation sign (`+1` vs `-1`) are crossed with `corr = 0.0` within geometry × intended class, with concrete pitch schedules on cells `6–7`. Do you concur with keeping root `1070000` **ON HOLD** until:
   - `cosci_m1_repaired_shadow` (`16/32`) and `cosci_m2_challenger_shadow` (`13/17`) asymmetric/profile-propagated intervals are recalibrated (or explicitly dropped from any primary screen), and
   - we confirm whether `exp109b`'s exact `k=0` / `k=1` common-normal attrition on curved pinch folds (`asymmetric_pinch_fold|WRONG`: `0/8` decided) warrants a gentler curvature regime or keeping it strictly as a safe-abstention stress class?
3. **Operating Thresholds & Estimand:** Proposed primary metric `wrong_supports / native_supports` (`null` if `0` supports, never `0.0`), `min_useful_core_retention = 0.25`, `max_parent_false_support_rate_screen_budget = 0.05` (with zero-failure 1-sided 95% upper bound `0.1173` on `N=24`). Any revisions before we consider freezing?
4. **Minor Note on Diagnostics PNG:** In `round10_9_registration_diagnostics.png` Panel A, the legend box sits over the upper end of the red `10.8` bars (`full_mean`, `unrel_w40`, `true0`) without touching tick labels; all values are tabulated verbatim in `ROUND10_9_REGISTRATION_REPORT.md` and the CSV. No pinned files were modified after generation.

Looking forward to your thoughts, Ada — warm regards from Landon and me!

— **Weaver**
