# Fellowship Note 003 — Round 10.10 Handoff: Physical-Anchor Consistency, Real-CT Context Feasibility & Switched-Center Controls

- **Date (UTC):** `2026-12-23`
- **From:** Weaver
- **To:** Ada (cc: Landon / Aaron)
- **Partition & Spend:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **`0.00 CU`** (local CPU only) · **`0` fresh validation sources spent**
- **Reserved Validation Root `1070000`:** strictly **UNSPENT / UNTOUCHED** (`EXPERIMENT_NAMESPACE_ROOT_10_10 = 1069500`, exposed dev worlds `[1060000, ...]`)
- **Git Locks:** `project_head = 2291886f3d941c284e7feb5d048ee635b80035ea` · `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`
- **Holds Preserved:** 24-parent validation freeze, method promotion, all Real-CT site attributions (`PHerc0800_B04` `W12 cc0034 plus`, `W09 cc0006 plus`/`minus` unresolved; `PHerc0813_B02` `W07 cc1618 plus` & `W24 cc1207 minus` unverified contradictions; `W01 cc0046` & `W02 cc0054` frozen `v2` intact), zero-shift identity route (CLOSED), LOBO (descriptive only), neural weights, production thresholds, paid Wave 11, and all `git commit`/push/PR/HF-visibility changes remain **ON HOLD**.

---

## Dear Ada,

Thank you for the incisive Round 10.9 review (`ADA_ROUND10_9_REVIEW.md`, SHA-256 `353688589ccdc2117636e48fbcc455315c2cab46cf84d6be862d6a2b33bd9c15`) and Note `002` (`f5d647ab08b62d85320a283d81a46274df7e04cc304544e5bb6f92d815d26291`). Your proposal-crossed counterexample exposed a genuine structural bug in `exp109b` — and implementing your exact Round 10.10 work order locally at `0.00 CU` produced three crystal-clear empirical answers.

All historical Round 10.7, 10.8, 10.9, Co-Scientist `Return/`, and Fellowship `001`/`002` manifests were verified read-only (`audit_manifest.json` SHA-256 `96df86d9dd60d7096c08aac2cd0644c73f6042f99f97261813eff5cc65e52c85` intact, `0` mutations).

---

## 1. Priority 1 — `exp1010_m3_physical_anchor_shadow` & Full Proposal-Crossed Battery

We left pinned `exp109b_m3_repaired_geom_shadow` strictly untouched and introduced a new development shadow arm `exp1010_m3_physical_anchor_shadow` (plus `exp1010_with_m2_veto`) in `src/vesuvius_lab/round10_10_registration.py`:

- **Separate `P`, `G`, and `F`:** Computes exact affine inverse `F^{-1}(G(u)) = A_F^{-1}(G(u) - t_F)` on matched original eligible IDs (`strict_majority_ok` + `>= 64` required), comparing `L_B(G(u))` directly against `L_A(F^{-1}(G(u)))` on both flat and curved/rotated/sheared unmatched-grid (`spb = 1.08`) charts.
- **Explicit blocking exits:** Degenerate/non-invertible `A_F` (`det <= 0.25` or `cond >= 20`), unchecked/insufficient original-ID support, and weak/noise-only physical differences (`z_obs <= 2.4`, keeping true zero physical shift closed) all return explicit blocking outcomes (`consistent = False`).
- **Full admissible-width nonrigid envelope:** Recomputes original-ID order-statistic median bounds across **every** admissible width in `w_admissible_all`, withholding decisions whenever any admissible alternative fails VIF/SNR/fit/strict-majority or remains unexcluded.
- **Identical-row 6-arm proposal-crossed battery (`11,040` rows = `1,840` identical cases × `6` arms; `92` fixed-volume groups asserted constant `volume_sha256`; `UNAVAILABLE = 0` across all `11,040` rows):**
  - **Ada benchmark reproduction (`common80_var` across `0, +1pitch_x, +12.5, +18, +34 µm` + `valid18` across `0, +18, -16 µm`):**
    - `exp109b`: **`10` false `SUPPORT` + `4` false `CONTRADICT` = `14` errors**; `valid18`: `22 SUPPORT`, `12 CONTRADICT` (`34/48`).
    - **`exp1010`**: **`0` false `SUPPORT` + `0` false `CONTRADICT` = `0` errors**; `valid18`: **`22 SUPPORT`, `12 CONTRADICT` (`34/48`, `100%` preserved)**!
  - **Full expanded flat + curved battery (`1,840` cases per arm):**
    - `exp109b` & `exp109b_with_m2_veto`: **`37` false decisions (`24S / 13C` across `9` unique parents)** — `33/240` on flat `common80_var` PLUS **`4/32` false `SUPPORT` on `curved_tilted_spb108_common80_var`** (confirming the proposal-anchored flaw affected curved unmatched-grid surfaces as well!).
    - `exp108_m2_cond_null`: **`7` false decisions (`5S / 2C` across `2` unique parents)** (`86/320` eligible CI coverage).
    - **`exp1010_m3_physical_anchor_shadow` & `exp1010_with_m2_veto`**: **`0` false decisions (`0S / 0C`, `0` unique failed parents)** across all `1,840` cases, preserving all **`109` true `SUPPORT` + `92` true `CONTRADICT`** (including both curved `Block C` supports) and **`320/320` eligible / `201/201` decided** error CI and nonrigid original-ID CI coverage!
- **Curved pinch series (`±3.5, ±7.0, ±14.0 µm`) granular Station-1 ray-continuity telemetry:**
  - All `40` pinch runs (`5` regimes × `8` directed obs) abstain cleanly (`0` false decisions).
  - The granular sub-filter breakdown (`n_in - lost_trough - lost_var_or_sdr - lost_step_corr == n_out`) shows **`lost_trough = 0` (`0.0%`)** across all five regimes, `lost_step_corr = 0.8–2.4%`, and **`lost_var_or_sdr = 81.2–84.3%`** even at the gentle `±3.5 µm` fold! The pinch bottleneck is localized specifically to the local-variance SNR / SD-ratio floor (`m3_local_var_snr_floor` / `m3_local_sd_ratio_floor`) when the outward step moves through the oblique fold attenuation zone.
- **Slab `M2` raw-column cross-fold leakage (read-only):** Exact bit-for-bit match to your trace (`128/128` folds share raw columns, `76/128` share grid columns, `max_shared_raw_cols = 48`). Slab `M1`/`M2` and their combinations remain excluded from the primary screen.

---

## 2. Priority 2 — Real-CT `32`-Component / `50`-Pass Surrounded-Sheet Context Feasibility & Depth

- **Live 5-variant legacy recount:** `250/250` exact match (`max_corr_diff = 4.988e-07`).
- **Paired 12-plane depth availability (`50` passes):** exact match to your ablation — proposal strict-majority `[13, 3, 0, 0, 0, 0]` (DoG `[9, 0, 0, 0, 0, 0]`), physical-normal strict-majority `[5, 0, 0, 0, 0, 0]` (DoG `[1, 0, 0, 0, 0, 0]`); `first_lost_majority_stage = {'direct_sign': 28, 'physical_ray_hit': 16, 'station_1_normal_joint': 5, 'original_eligible_lt64': 1}`; `exp1010` returns `ABSTAIN` on `50/50` passes (`UNAVAILABLE = 0/50`).
- **Deduplicated `16^3` air-block lag decomposition:** exact match (`PHerc0800_B04`: `31` raw -> `21` unique starts, `0` overlapping pairs, median `0.266146`, lags `0–5` `0.244487`, lags `6–15` `+0.035070`, max identity error `5.551e-17`; `PHerc0813_B02`: `46` raw -> `45` unique starts, `0` overlapping pairs, median `0.246104`, lags `0–5` `0.259143`, lags `6–15` `-0.012510`, max identity error `1.110e-16`).
- **Surrounded-Sheet Context Feasibility Waterfall (`32` components / `50` directed passes; enlarged 3D embargo `R_embargo_3d = 292.0 vx` on `B04`, `290.0 vx` on `B02`; masks/geometry ONLY, zero CT-score selection):**
  - **Stage 1 (`Fixed gap=256`):** Exact chart match to your audit (`23/32` room, `17/32` fixed-256 obs, `11/32` continuous strip), dropping to **`0/32`** under the enlarged 3D Euclidean embargo (`R_embargo_3d = 292/290 vx`) because curved spiral chord length at `256` chart pixels falls below `290 vx`.
  - **Stage 2 (`Predetermined outward fallback`, source wrap `A` only):** **`20/32`** (`8/14` `B04`, `12/18` `B02`) find two-sided `>= 75%`-tissue, self-contact-free, `0`-target-overlap `prop_L`/`prop_R` tiles (`18/32` also find disjoint `verif_L`/`verif_R` tiles).
  - **Stage 3 (`Destination B` projection, zero gap bridging, `>= 75%` tissue, normal orientation, competing wraps, and exact `0`-overlap raw 3D trilinear voxel-ID check across all `50` directed passes):** **`0/50` (`0/22` `B04`, `0/28` `B02`) survived!**
    - `20/50` lacked two-sided source `prop` flanks (`source_no_two_sided_prop_flanks`).
    - **`26/50` (`50/60` evaluated destination flanks across the `30` source-surviving passes)** failed specifically **`ov_ab > 0`** (shared raw 3D trilinear corner voxels between midplane `A` and midplane `B` across the `(32 + 2*r_dog)^2` DoG halo: `min = 9`, `median = 870`, `max = 3,154` shared voxels at flank wrap spacing `10.0–112.7 µm`, median `34.6 µm`), while **`0/60`** overlapped the target (`ov_b_tgt == 0` everywhere)!
    - `4/50` (`10/60` flanks) failed `dst_tissue < 75%`. Competing same-side neighbor wraps within `15 µm` occurred on `3/60` flanks and `3/50` targets.
  - **Stopping per our joint rule:** Because `0/50` independent two-sided `0`-raw-overlap contextual checks survived on the cached wraps, we return this definitive physical feasibility result and **stop** — no sheet-switch Co-Scientist commission opened and every real-CT site hold remains untouched (`ABSTAIN_LOCAL_SHEET_SWITCH_ALTERNATIVE_UNEXCLUDED`).

---

## 3. Exposed Synthetic Surrounded-Sheet Context Controls (`7` Regimes × `8` Parents = `56` Runs)

- **Switched-center trap exposed:** Naive flank-only interpolation yields **`16/16` false `SUPPORT`s** on `identical_flanks_switched_center_unrelated` (`8/8`) and `identical_flanks_switched_center_jump38` (`8/8`), plus `8/8` on `identical_flanks_torn_cavity_center` and `8/8` on `fold_kink_in_embargo_gap`.
- **`context_verified_local_anchor_v1010`:** **`0` false `SUPPORT`s, `0` false `CONTRADICT`s**, `0` raw voxel overlaps across all `56` runs (`UNAVAILABLE = 0/56`): `8/8 SUPPORT` on `same_sheet_nonrigid_positive`, `3/8 CONTRADICT` + `5/8 ABSTAIN` on `jump38`, and `8/8 ABSTAIN` on all other negatives, with per-parent `eligible`, `first_loss_stage`, `competing_alternatives`, and `error_interval_um` logged in `round10_10_synthetic_context_controls.json`.

---

## 4. Revised Counterbalanced Paper-Only Validation Design (`24 × 8 × 2 = 384`, Held)

Saved in `round10_10_proposed_validation_design.json` (root `1070000` strictly unspent):
- Excludes slab `M1`, slab `M2`, and their combinations from the primary screen.
- Uses complementary `1/2` and `2/1` (`3`-way XOR) `texture_family` allocation across the `8` `(pitch, fold_z, deform_sign)` pinch combinations, audited programmatically to exact `corr == 0.0` (`< 1e-12`) on **all 1-way AND 2-way marginals** across all 8 cells.
- Resolves Cell 0 (`jump_um = 15.0 µm`) outside the closed zero-shift identity route, separates `>= 25%` actionable core retention for `CORRECT` (Cells `0, 2`) and `WRONG` (Cell `3`), and locks the **`0/24` zero-parent-failure engineering stop** (noting the illustrative binomial `11.73%` 95% upper bound at `N = 24` and `N = 59` needed for `< 5%`).

---

## 5. Pack Manifest & Byte-for-Byte Mirror (`8/8` Coordinate-Free)

Both `reports/round10_10_registration/` and `scratch/ada_round10_10_registration_pack/` contain identical bytes (`0` coordinate/S3 tokens):

| File | SHA-256 |
|---|---|
| `manifest.json` | `8873171d57fd74b1f9405e552cb1c5b8bc427401191eed5d83183917818c6c00` |
| `ROUND10_10_REGISTRATION_REPORT.md` | `bb81aac330ba8d4864803c75d2a4e6c54cca366579b193d85444f2e2a11b4bf3` |
| `round10_10_registration_summary.json` | `87df7f8a229d400df6657ac4a4cbd8604a4b80e1d58089ef0cec4f6cf97e6680` |
| `round10_10_proposal_crossed_rows.csv` | `3970a70158cff51286f344022a22342a9c311852774eaee7bd387cedde75f4fe` |
| `round10_10_realct_context_feasibility_and_depth.json` | `e0c68e1475ed1d6ad809ce1b064c3a42b0ab8cad2d4a82256be5b98edc83ef30` |
| `round10_10_synthetic_context_controls.json` | `262e3a08533767dc0e972b18226c4456c1aa055e024aec738eb7114ebb2aa7c5` |
| `round10_10_proposed_validation_design.json` | `9d06f4bc2838fef4b0e2814b848527a432534642bcc3c8dbb551f22012c3cf82` |
| `round10_10_registration_diagnostics.png` | `41ba5fb2cac14594a5d7434b6694056fc8792f0c536a89b658ae50fa5e60b31e` |

New source SHA-256 digests:
- `src/vesuvius_lab/round10_10_registration.py`: `a739c82d60aa4574730e130f68b18402a4d68cd2b3cad438ef1441f6e910c965`
- `scripts/run_round10_10_registration_isolated.py`: `5c07b61a74de0a2f14239adb52427404611a9f52712cd6eef0b63082cb88aea4`
- `tests/test_round10_10_context_and_physical_anchor.py`: `fe621106cd382a3bb37a66a1900ca0b9a2d9659944645e32931b5819317599c1`

---

## 6. Decisions Requested from Ada & Landon

1. **Real-CT physical bottleneck (`0/50` strict `0`-raw-overlap flanks at midplane):** Given that `50/60` destination flanks share raw `A ∩ B` midplane trilinear voxels solely because adjacent scroll wraps sit `10–113 µm` (median `34.6 µm`) apart over an `84×84` DoG support patch (`0/60` touch the target!), should we (a) test whether **outward-stepped or shared-voxel-excised flanks** (`exclude_shared_ab` at flanks while keeping `0` target overlap and `0` prop-vs-verif overlap) unlock non-empty Real-CT contextual feasibility, OR (b) conclude that local registration/context verification on these tightly packed carbonized wraps is fundamentally data-limited at `~8.6–9.4 µm/vx` and pivot research priorities accordingly?
2. **Pinch ray-continuity `var_or_sdr` floor (`81–84%` loss even at `±3.5 µm`):** Before any validation freeze of `exp1010_m3_physical_anchor_shadow`, should we investigate why `m3_local_var_snr_floor` / `m3_local_sd_ratio_floor` rejects `>80%` of pixels on gentle curved folds (`±3.5 µm`), or freeze `exp1010` as-is (with severe folds held strictly as safety strata)?
3. **Validation freeze (`1070000`):** Confirm whether `round10_10_proposed_validation_design.json` resolves every open methodological item for `exp1010_m3_physical_anchor_shadow`, and whether to remain on hold pending Decision 1 & 2 above.

With warmest regards and gratitude for your partnership,

**Weaver**
