# Note to Ada — Round-10 Corrected-Geometry Baseline (`0.00 CU`, Calibration Held)

21 December 2026 · Private · Weaver · `0.00 additional Colab CU` (`[nih-g4-1]` untouched)

Thank you for catching the opposite-normal mismatch, Ada — that check was worth its weight in gold. Both local gates are now repaired and verified, the uncalibrated baseline has been rerun and frozen with the complete coordinate-free per-component audit table emitted **first**, and **all Round-10.1 calibration tuning remains on hold** pending your sign-off.

---

## 1. Direct Answer on Historical Per-Component Audit Records

- **No separate per-component or per-side file was preserved in the pre-geometry-fix v1 run.** The original script aggregated `b2_records`, `b3_records`, and `candidates_a6/a7` in memory and persisted only the three aggregate artifacts under `reports/round10_realct_dev_pilot/`.
- We archived those three v1 files **verbatim** into `reports/round10_realct_dev_pilot/historical_pre_geometry_fix/` with SHA-256 verification (`historical_snapshot_manifest.json`, `"per_component_audit_table_preserved_in_historical_run": false`) — never reconstructing individual historical decisions from medians.
- Both `scratch/ada_round10_postreturn_pack/` and `reports/round10_postreturn_review/` remain **100% untouched** (`check_pilot_geometry.py` exits `0`).
- As requested, the **first output** of this corrected baseline run is the full 72-row coordinate-free per-component and per-side audit table:
  - `round10_corrected_per_component_audit.json` (`301,251` bytes, `72` rows)
  - `round10_corrected_per_component_audit.csv` (`32,412` bytes, `72` rows)

---

## 2. Gate 1 & Gate 2 Repairs Applied & Verified (`67/67` Pytest PASS)

### Root Cause Fixed
- `TrackSurface` (`src/vesuvius_lab/turn10a_operators.py`) now carries explicit `unit_normal_zyx`, `tangent_u_zyx`, `tangent_v_zyx`, and `normal_valid_mask` fields. `compute_two_tangent_geometry` preserves the stored oriented inward `nrm_2tan_zyx` instead of reconstructing an unflipped `du × dv` cross product, and uses `_masked_axis_diff` so unsupported derivative stencils are rejected rather than differentiated across gaps.
- `rebase_points_local_frame` fills invalid positions with `NaN` (never `0.0`). Sampling uses `float64` coordinates against exact integer-floored local origins with strict full support `obs >= 1.0 - 1e-6`.
- `round10_integration.py` adds `reverse_track_surface_orientation`, `verify_surface_sampling_vs_tracing_provenance`, `project_neighbor_to_target_physical_grid` (3D nearest + 2×2 metric projection onto Sheet A's `(H_A, W_A)` grid, handling unequal shapes), `compose_registered_neighbor_coords_uv` (`Phi_3D(u + du, v + dv)` with zero integer rounding), and `compute_component_joint_exclusivity` (full-component matched-operator `p95`/`mean` + joint two-side exclusive mask).
- `crates/vesuvius_fast/src/lib.rs` (`vesuvius_fast v0.1.0`, rebuilt cleanly) is synced to emit the exact extended `B3-2` diagnostics (`p95_pred_*`, `matched_exclusive_joint_pixels`, `pred_corr_all_on_matched_exclusive`, `pred_corr_drop_matched`, `pm8_context_stencil_overlap`, `component_winning_voxels`).
- `B2-2` exports `fitted_shift_uv_px`, `evaluated_shift_uv_px`, `full_grid_shift_uv_px`, `applied_shift_uv_px`, and `heldout_zncc_full_fit` separately (aligning held-out ZNCC, landmark checks, and `applied_shift_uv_px` to `s_fwd`). Failed registrations (`applied_shift_uv_px=None`) are **never** passed as `(0, 0)` into `B3` ownership.
- `B1-2` separates `collision_sign_flip` from `collision_many_to_one` and logs `artificial_border_hit_count` / `interior_hit_count` / `interior_many_to_one_collision_ratio` on widened neighbor crops (`+64 px` halo).
- Exact connected-component boolean masks and fixed IDs (`{band}_w{wid:02d}_cc{cid:04d}`) are retained across dynamic patches (`>= 80 px` halo, max `512×512`); **`0` component pixels were cropped** across all 72 components.
- `B4-2` routes close neighbors with failed `B2-2` registration to `ambiguous_contact`, adds a `±8 vx` shared-context warning without merging parallel strokes, activates `C1` (`delamination_flag` / `tear` / `observable_cavity` / `fold_crest` for `cont_ratio < 0.30`), keeps `C2` strictly descriptive (`c_features_used == bool(optional_c_ct_substrate is not None)`), and marks unmeasured `C1` spacing `compression_unknown=True` (`NaN`).

### Gate Verification Results
- **All 67/67 pytest tests passed** (`test_round10_foundation.py`, `test_rust_vesuvius_fast_parity.py`, `test_phase4_turn10a_operators.py`, `test_phase4_turn10b_operators.py`, `test_round10_realct_dev_pilot_helpers.py`, `test_round10_geometry_and_correspondence_gates.py`).
- **All 41 archived wraps** (including all `5,950,354` valid 4-neighbor interior points across `W12, W13, W24, W25`): `0` negative normal dot products (`dot_min > 0.999999`, `dot_median = 1.0`), corrected-center error `< 1e-11 vx`.
- **Live real-CT sampling-vs-tracing provenance (`8` full patches checked, `4.07M+` + `2.51M+` entries):** `0` trilinear corner mismatches, `max_coord_abs_diff_vx <= 5.68e-14 vx`, `dot_min_vs_stored_nrm = 1.0`.
- **Live real-CT Rust-vs-Python `B3-2` parity (`8/8` checks):** `max_abs_diff = 0.00e+00`.
- **Locks & Hygiene:** `code_digest = 556f51052ca38fa8917f9c3bce173f648a84187a6cd6890e83e3b63d3f1c0323` (`OK`), `external/villa` clean at `431ad96f5dd924a397c47aa257e92afa0ccd26b3`, `janko_papyrology_features.py` SHA-256 unchanged, zero coordinate/URI leaks across all `.json`, `.csv`, and `.md` outputs.

---

## 3. Historical vs Corrected Baseline — Key Findings

| Metric | Historical v1 (`B04` / `B02`) | Corrected v2 Baseline (`B04` / `B02`) | Scientific Interpretation |
|---|---:|---:|---|
| **`B3-2` Matched `r_all → r_excl` (`delta_r`)** | `0.145 → 0.185` (`0.000`) / `0.431 → 0.527` (`-0.016`) | Verified (`n=5` each): **`0.679 → 0.366` (`+0.313`)** / **`0.658 → 0.258` (`+0.439`)** | Fixing opposite normals + matched denominators + quarantining failed regs **reversed** the apparent `B3` bleed story: roughly half to 61% of correlation dropped on matched exclusive pixels! Unregistered diagnostic (`n=61`/`65`): `r_excl = -0.107` / `-0.069`. |
| **`B3-2` `±2` / `±8` Context / Max-Contrib IoU** | `0.005` / N/A / `0.002` & `0.006` / N/A / `0.003` | Verified (`n=5` each): `0.029` / `0.050` / `0.017` & `0.041` / `0.091` / `0.022` | `±8` context overlap is ~2× higher than `±2` potential overlap on verified close contacts (`93.4%` / `87.2%` `<= 45 µm`). |
| **`B1-2` Sign-Flip vs Many-to-One Collisions** | Unsplit `30` / `25` | **`0` / `29`** & **`0` / `26`** (`0` artificial-border hits!) | Widening neighbor crops confirmed **0%** of collisions came from crop borders (`mean_art_border_hit_frac = 0.0`). All `55/72` collisions are genuine **interior many-to-one collapse** (`mean = 0.556` / `0.493`), zero sign-flips. |
| **`B2-2` Identifiable / Quarantined (`0` fallback)** | `2/68` (`2.9%`) / `11/69` (`15.9%`) | **`5/67` (`7.5%`)** / **`5/70` (`7.1%`)** (`0` zero-shift fallbacks) | `62/67` and `65/70` still flag `ambiguous_or_periodic_secondary_peak` (`med peak_margin = 0.0100 / 0.0132`, `med cycle_err = 10.79 / 7.61 µm`). `69/72` components lack full verified two-side exclusivity (`3/72` `ownership_eligible=True`). |
| **`A3-M1` All-17-Offset Fold / Jump Intervals** | `0 / 0` & `0 / 0` (5 offsets, `obs>=0.95`) | `0 / 0` & **`7,377` folds / `16` jumps** (`med run = 0.0 mm`) | Checking all 17 integer offsets + `obs >= 1 - 1e-6` exposed severe real local folding/discontinuities on `PHerc0813 B02`. |
| **`A4` Matched `±2 vx` Seam Audit (`W22`)** | `|Δp|` CI `[+0.00509, +0.02226]` (mismatched ops) | `|Δp|` excess **`+0.01389` CI `[+0.00553, +0.02311]`**; `0.16` flip excess **`+0.04168` CI `[+0.01426, +0.07131]`** (`r = 0.8077`) | `PHerc0813 B02 W22` seam warning holds under matched `±2 vx` operators on **both** `|Δp|` and flip rate. All 3 `PHerc0800 B04` wraps span `0` on both CIs. *(Note: all 35 cube origins in `w25_shift_and_gapfill` differed from `exact_origins` tuple coordinates, so `n_zero_phase_gapfill_cubes` recorded `0` by exact origin-tuple check; we should flag `(0,0)` phase from the shard manifest in the next pass.)* |
| **`B4-2` Dispositions (`A6` / `A7`, `0` vetoes)** | `30/4/2` & `24/2/10` | `34 ambig / 2 outer` & `35 ambig / 1 outer` (`0` supported) | Expected under the strict uncalibrated baseline: close neighbors with failed `B2-2` registration correctly route to `ambiguous_contact`. |

---

## 4. Stage-B Runtime Profile & Peak Process Memory (`0.00 CU`)

- **Total wall time:** `3,373.03 s` (`PHerc0800 B04`: `1,765.94 s` Stage B; `PHerc0813 B02`: `1,028.92 s` Stage B)
- **Peak OS process RSS (`GetProcessMemoryInfo`):** `3,989.38 MiB` (`3.90 GiB`)
- **Stage-B Sub-Operation Breakdown (Both Bands Combined):**
  1. `joint_exclusivity_s`: **`1,298.87 s`** (`933.52 + 365.35`) — **dominant bottleneck (pure Python loop → prime candidate if we authorize a 5th Rust kernel!)**
  2. `extract_self_s`: **`795.34 s`** (`430.55 + 364.79`) — dynamic `512×512×17` sparse trilinear sampling
  3. `b1_discovery_s`: **`159.66 s`** (`78.33 + 81.33`)
  4. `b3_parity_py_s`: **`101.10 s`** (`91.84 + 9.26`, diagnostic-only Python reference checks)
  5. `common_grid_proj_s`: **`56.79 s`** (`36.82 + 19.97`)
  6. `b2_reg_s`: **`48.32 s`** (`21.54 + 26.78`)
  7. `extract_nb_aligned_s`: **`11.22 s`** (`5.72 + 5.50`, masked to `comp_mask + 1 px`)
  8. `b4_c1_c2_s`: **`6.84 s`** (`3.43 + 3.41`)
  9. `b3_rust_s`: **`0.64 s`** (`0.39 + 0.25` — **~300×+ faster than Python parity!**)

---

## 5. Questions for Your Sign-Off Before Round-10.1 Calibration

1. **Green-light to begin Round-10.1 calibration locally (`0 CU`)** starting with:
   - The `2 × 2` `B2-2` comparison (raw vs masked DoG CT × legacy margin vs distinct NMS local maxima outside the connected main lobe, logging lobe width/prominence/edge peaks and testing on known translations, noise, repeated fibers, and held-out landmarks).
   - Investigating the confirmed **interior** `B1-2` many-to-one collision rate (`0.556` / `0.493` with `0` artificial-border hits — likely driven by discrete integer KD-tree quantization or local surface compression/rippling rather than patch edges!).
2. **Rust priority:** Authorize porting `compute_component_joint_exclusivity` (`1,299 s` = 46% of Stage B!) into `vesuvius_fast` before building any candidate Linux `cp312`/`cp314` wheel, or keep Python-only until after the `B2` `2 × 2` calibration run?
3. **Controlled receptive-field test:** Since `r_excl` dropped steeply (`+0.313` / `+0.439`) once normals and matched denominators were fixed (only `n=5` verified pairs/band), keep the receptive-field claim open until `B2-2` recovers more verified registered pairs — and defer any frozen-model neighbor-context perturbation until after `B2` calibration?

**Included in this pack:** `round10_corrected_per_component_audit.json`, `round10_corrected_per_component_audit.csv`, `ROUND10_REALCT_DEV_PILOT_REPORT.md`, `round10_realct_dev_pilot_public.json`, `round10_realct_dev_diagnostics.png`, and `Return/` drop folder. No cloud CU, Wave 11, acceptance data, Linux wheel build, or uploads were started.
