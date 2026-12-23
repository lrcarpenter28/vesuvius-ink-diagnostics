# Round 10.10 — Physical-Anchor Total-Map Consistency, Real-CT Surrounded-Sheet Context Feasibility & Switched-Center Controls (`0.00 CU`)

- **Generated (UTC):** `2026-12-23T02:23:59.322264+00:00` · **Wall time:** `4937.4s`
- **Partition:** `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` · **Cloud CU spent:** `0.00 CU` · **Fresh validation sources spent:** `0`
- **Reserved validation root `1070000`:** strictly untouched/unspent (`EXPERIMENT_NAMESPACE_ROOT_10_10 = 1069500`).
- **Git locks:** `project_head = 2291886f3d941c284e7feb5d048ee635b80035ea`, `villa_head = 431ad96f5dd924a397c47aa257e92afa0ccd26b3`
- **Availability accounting:** `UNAVAILABLE = 0` across all `11,040` synthetic rows (`arm_available = True` for every row across all `6` arms), `0/50` Real-CT `exp1010` passes (`50/50` explicit `ABSTAIN`), and `0/56` synthetic surrounded-sheet context controls; historical Round 10.8 focus controls (`29` `UNAVAILABLE` mask-only + `1` `INFEASIBLE`) remain preserved.
- **Governance holds preserved:** Validation freeze (`24` parents), method promotion, sheet/ink attribution (`PHerc0800_B04` `W12 cc0034 plus`, `W09 cc0006 plus`/`minus` unresolved; `PHerc0813_B02` `W07 cc1618 plus` & `W24 cc1207 minus` unverified contradictions; `W01 cc0046` & `W02 cc0054` frozen `v2` intact), zero-shift identity route (CLOSED), LOBO (descriptive only), neural weights, production thresholds, and paid Wave 11 remain **ON HOLD**.

## 1. Priority 1 — Physical-Anchor Total-Map Consistency (`exp1010`) & Proposal-Crossed Regression
- **Total rows evaluated across identical cases (`6` arms):** `11040` (`10464` flat + `576` curved; `92` fixed-volume groups asserted constant `volume_sha256`).
- **Ada benchmark reproduction (`common80_var` across `0, +1pitch_x, +12.5, +18, +34 um` + `valid18` across `0, +18, -16 um`):**
  - `exp109b_m3_repaired_geom_shadow`: `neg_false_support = 10`, `neg_false_contradict = 4`, `valid18` `SUPPORT = 22`, `CONTRADICT = 12`.
  - **`exp1010_m3_physical_anchor_shadow`**: `neg_false_support = 0`, `neg_false_contradict = 0`, `valid18` `SUPPORT = 22`, `CONTRADICT = 12`, `pos_false = 0`.
- **Full battery false decisions:** `exp109b` = **`37`** (`33/240` flat `common80_var` + `4/32` curved `tilted_spb108_common80_var`) vs **`exp1010` + `exp1010_with_m2_veto` = `0`** (`zero_false_decisions_on_exp1010 = True`).
- **Slab `M2` raw-column cross-fold leakage reproduction:** `128/128` folds share raw columns (`76/128` grid columns, `max_shared_raw_cols = 48`); slab `M1`/`M2` remain excluded from the primary screen.

| Arm | Rows | Verdicts | False Decisions | Unique Failed Parents | Error CI (elig / dec) | Nonrigid Orig CI (elig / dec) |
|---|---:|---|---:|---:|---|---|
| `c0_always_abstain` | 1840 | `{'ABSTAIN': 1840}` | 0 (0S/0C) | 0 | `0/0` / `0/0` | `0/0` / `0/0` |
| `exp109b_m3_repaired_geom_shadow` | 1840 | `{'ABSTAIN': 1602, 'SUPPORT': 133, 'CONTRADICT': 105}` | 37 (24S/13C) | 9 | `320/320` / `201/201` | `320/320` / `201/201` |
| `exp108_m2_cond_null` | 1840 | `{'ABSTAIN': 1827, 'SUPPORT': 11, 'CONTRADICT': 2}` | 7 (5S/2C) | 2 | `86/320` / `6/6` | `0/0` / `0/0` |
| `exp109b_with_m2_veto` | 1840 | `{'ABSTAIN': 1602, 'SUPPORT': 133, 'CONTRADICT': 105}` | 37 (24S/13C) | 9 | `320/320` / `201/201` | `320/320` / `201/201` |
| `exp1010_m3_physical_anchor_shadow` | 1840 | `{'ABSTAIN': 1639, 'SUPPORT': 109, 'CONTRADICT': 92}` | 0 (0S/0C) | 0 | `320/320` / `201/201` | `320/320` / `201/201` |
| `exp1010_with_m2_veto` | 1840 | `{'ABSTAIN': 1639, 'SUPPORT': 109, 'CONTRADICT': 92}` | 0 (0S/0C) | 0 | `320/320` / `201/201` | `320/320` / `201/201` |

### Curved Intended-vs-Realized Contingency Table (`Block C` + Gentler Pinch + Curved `common80_var`)

| Material / Geometry | Intended Class | Realized Truth Distribution | `exp1010` Verdicts |
|---|---|---|---|
| `blockC_pinch14_WRONG` | `{'WRONG': 8}` | `{'WRONG': 8}` | `{'ABSTAIN': 8}` |
| `blockC_separated_CORRECT` | `{'CORRECT': 8}` | `{'CORRECT': 6, 'WRONG': 2}` | `{'SUPPORT': 1, 'ABSTAIN': 7}` |
| `blockC_separated_UNREL` | `{'NO_CORRESPONDENCE': 8}` | `{'NO_CORRESPONDENCE': 8}` | `{'ABSTAIN': 8}` |
| `blockC_tilted_spb108_CORRECT` | `{'CORRECT': 8}` | `{'CORRECT': 8}` | `{'ABSTAIN': 7, 'SUPPORT': 1}` |
| `curved_tilted_spb108_common80_var` | `{'NO_CORRESPONDENCE': 32}` | `{'NO_CORRESPONDENCE': 32}` | `{'ABSTAIN': 32}` |
| `gentle_pinch3p5_CORRECT` | `{'CORRECT': 8}` | `{'CORRECT': 7, 'WRONG': 1}` | `{'ABSTAIN': 8}` |
| `gentle_pinch3p5_WRONG` | `{'WRONG': 8}` | `{'WRONG': 8}` | `{'ABSTAIN': 8}` |
| `gentle_pinch7p0_CORRECT` | `{'CORRECT': 8}` | `{'CORRECT': 7, 'WRONG': 1}` | `{'ABSTAIN': 8}` |
| `gentle_pinch7p0_WRONG` | `{'WRONG': 8}` | `{'WRONG': 8}` | `{'ABSTAIN': 8}` |

### Curved Pinch Granular Station-1 Ray-Continuity Loss Attribution (`±3.5, ±7.0, ±14.0 µm`)

| Pinch Regime (`8` directed obs each) | Sum `n_in` | Lost: `trough/tau` | Lost: `var_or_sdr` | Lost: `step_corr` | Sum `n_out` (Src) | S1 Disjoint Joint (`prop` / `norm` range) | After-Ray Joint (`prop` / `norm` range) |
|---|---:|---:|---:|---:|---:|---|---|
| `gentle_pinch3p5_CORRECT` | 2544 | 0 (0.0%) | 2092 (82.2%) | 21 (0.8%) | 431 (16.9%) | `289–307` / `297–307` | `5–39` / `6–30` |
| `gentle_pinch3p5_WRONG` | 2544 | 0 (0.0%) | 2121 (83.4%) | 61 (2.4%) | 362 (14.2%) | `289–307` / `297–307` | `0–14` / `0–22` |
| `gentle_pinch7p0_CORRECT` | 2608 | 0 (0.0%) | 2120 (81.3%) | 38 (1.5%) | 450 (17.3%) | `312–320` / `320–320` | `7–42` / `7–44` |
| `gentle_pinch7p0_WRONG` | 2608 | 0 (0.0%) | 2199 (84.3%) | 20 (0.8%) | 389 (14.9%) | `312–320` / `320–320` | `0–20` / `0–12` |
| `blockC_pinch14_WRONG` | 2579 | 0 (0.0%) | 2095 (81.2%) | 20 (0.8%) | 464 (18.0%) | `299–314` / `303–314` | `6–32` / `5–30` |

## 2. Priority 2 — Real-CT `32`-Component / `50`-Pass Surrounded-Sheet Context Feasibility Waterfall
- **Live 5-variant legacy recount:** `250/250` matched (`max_corr_diff = 4.988e-07`).
- **Paired 12-plane depth availability (`50` passes):** proposal strict-majority = `[13, 3, 0, 0, 0, 0]` (DoG `[9, 0, 0, 0, 0, 0]`), physical-normal strict-majority = `[5, 0, 0, 0, 0, 0]` (DoG `[1, 0, 0, 0, 0, 0]`); `first_lost_majority_stage = {'physical_ray_hit': 16, 'direct_sign': 28, 'station_1_normal_joint': 5, 'original_eligible_lt64': 1}`.
- **`exp1010` on all `50` real-CT passes:** `{'ABSTAIN': 50}` (`reasons = {'ABSTAIN_UNDEFINED_OR_TANGLED_COMMON_NORMAL_GEOMETRY': 33, 'ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS': 5, 'ABSTAIN_OUTWARD_INSUFFICIENT_DIRECT_SIGN_PAIRS': 11, 'ABSTAIN_ORIGINAL_ELIGIBLE_LT64': 1}`).

| Band | Comps | Chart Room | Fixed 256 Obs | Fixed 256 Cont. Strip | Fixed 256 3D Emb+Tis | Fallback 2-Sided Prop | Fallback 2-Sided P+V | 50-Pass Dst Prop | 50-Pass Dst P+V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0800_B04` | 14 | 11 | 11 | 11 | 0 | 8 | 7 | 0/22 | 0/22 |
| `PHerc0813_B02` | 18 | 12 | 6 | 0 | 0 | 12 | 11 | 0/28 | 0/28 |
| `ALL_32` | 32 | 23 | 17 | 11 | 0 | 20 | 18 | 0/50 | 0/50 |
- **50-pass first loss stage histogram:** `{'source_no_two_sided_prop_flanks': 20, 'dst_prop_failed:dst_raw_voxel_overlap_src_or_target': 26, 'dst_prop_failed:dst_tissue_lt75pct': 4}`
- **Stage-3 flank physical root cause (`60` destination flanks evaluated across `30` source-surviving passes):** `50/60` failed specifically **`ov_ab > 0`** (shared raw 3D trilinear corner voxels between midplane `A` and midplane `B` across the `(32 + 2*r_dog)^2` DoG halo: `min = 9`, `median = 870`, `max = 3154` shared voxels at wrap spacing `10.0–112.7 µm`, median `34.6 µm`), while **`0/60`** overlapped the target footprint (`ov_b_tgt == 0` everywhere); the remaining `10/60` failed `dst_tissue < 75%`. Competing same-side neighbor wraps within `15 µm` appeared on `3/60` flanks and `3/50` targets.
- **Decision rule & local target attribution policy:** Because `0/50` independent two-sided `0`-raw-overlap contextual checks survived, Round 10.10 returns this clean physical feasibility result and **stops** (no sheet-switch commission opened yet; every real-CT pass retains `local_target_identity_verdict = ABSTAIN_LOCAL_SHEET_SWITCH_ALTERNATIVE_UNEXCLUDED`).

## 3. Deduplicated `16^3` Air-Block Lag Decomposition
- **`PHerc0800_B04`:** `raw_blocks = 31`, `unique_physical_starts = 21`, `overlapping_pairs = 0`, `median_depth_mean_var_frac = 0.266146`, `lags_0_to_5 = 0.244487`, `lags_6_to_15 = 0.03507`, `max_identity_err = 5.551e-17`.
- **`PHerc0813_B02`:** `raw_blocks = 46`, `unique_physical_starts = 45`, `overlapping_pairs = 0`, `median_depth_mean_var_frac = 0.246104`, `lags_0_to_5 = 0.259143`, `lags_6_to_15 = -0.01251`, `max_identity_err = 1.110e-16`.

## 4. Exposed Synthetic Surrounded-Sheet Context Controls (`7` Regimes × `8` Parents)
- **Naive flank-only false supports on switched centers:** `16/16` (exposing the switched-center trap!).
- **`context_verified_local_anchor_v1010` false supports / contradicts:** **`0` / `0`** (`0` raw voxel overlaps across all `56` runs; `UNAVAILABLE = 0/56`; per-parent `eligible`, `first_loss_stage`, `competing_alternatives`, and `error_interval_um` recorded in `round10_10_synthetic_context_controls.json`).

| Regime | Truth Class | Naive Flank-Only | Context + Local Anchor (`v10.10`) | Max Raw Overlap |
|---|---|---|---|---:|
| `fold_kink_in_embargo_gap` | `UNVERIFIED_GAP_FOLD` | `{'SUPPORT': 8}` | `{'ABSTAIN': 8}` | 0 |
| `identical_flanks_switched_center_jump38` | `WRONG_JUMPED_CENTER` | `{'SUPPORT': 8}` | `{'ABSTAIN': 5, 'CONTRADICT': 3}` | 0 |
| `identical_flanks_switched_center_unrelated` | `NO_CORRESPONDENCE_SWITCHED_CENTER` | `{'SUPPORT': 8}` | `{'ABSTAIN': 8}` | 0 |
| `identical_flanks_torn_cavity_center` | `TORN_CENTER` | `{'SUPPORT': 8}` | `{'ABSTAIN': 8}` | 0 |
| `nearby_unrelated_sheet_wide` | `NO_CORRESPONDENCE` | `{'ABSTAIN': 8}` | `{'ABSTAIN': 8}` | 0 |
| `periodic_2d_lambda28_wide` | `AMBIGUOUS_UNIDENTIFIABLE` | `{'ABSTAIN': 8}` | `{'ABSTAIN': 8}` | 0 |
| `same_sheet_nonrigid_positive` | `CORRECT` | `{'SUPPORT': 8}` | `{'SUPPORT': 8}` | 0 |

## 5. Revised Counterbalanced Paper-Only Validation Design (`384` Directed Observations — Held)
- Saved to `round10_10_proposed_validation_design.json` (`24` parents × `8` cells × `2` dirs; slab `M1`/`M2` excluded; `corr == 0.0` on all 1-way & 2-way `texture_family` marginals; Cell 0 resolved at `jump_um = 15.0`; reserved root `1070000` strictly UNSPENT).
