# Pre-Launch Methodological Audit Brief for Ada: Phase 4 Wave-10 Multi-Band Lower-2/3 Discovery Pilot

**Prepared by:** Weaver (Antigravity Research Control Plane)  
**Date:** December 20, 2026  
**Status:** **STAGED ONLY — `0.00 Colab CU` SPENT — ZERO CLOUD RUNS LAUNCHED PENDING ADA AUDIT SIGN-OFF**  
**Workspace Provenance:** Outer `c:\projectVesuvius` (`HEAD = 2291886f3d941c284e7feb5d048ee635b80035ea` + staged Wave-10 changes) | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`VILLA_CLEAN`)  
**Local Verification Status:** **`60/60` pytest PASSED** (`test_phase4_wave10_pilot.py` `8/8` incl. offline `--dry-run-synthetic`, `test_phase3_3d_scout.py` `9/9`, `test_phase4_turn9a_operators.py` `19/19`, `test_phase4_turn9b_operators.py` `24/24`) + `32`-cube local RTX 3080 real-CT Stage-0 gate complete (`0.00 Colab CU`).  
**Confidentiality & Isolation:** Strictly coordinate-free (`0` raw scroll coordinates, umbilicus values, or crop origins) and strictly isolated from unrelated local optical-registration tracks.

---

## 1. Executive Context & `0.00 CU` Stage-0 Real-CT Grounding

Before staging Wave 10, we vendored and CUDA-hardened both Google Labs Co-Scientist Round 9A (`turn9a_operators.py`: `T9-A..D`) and Round 9B (`turn9b_operators.py`: `T9-E..F`) and evaluated all candidate operators locally (`0.00 CU`) across **32 real Herculaneum `256³` CT cubes** (`16` `PHerc1447` `8.640 µm` + `16` locked `PHerc0841` `9.362 µm`, full JSON in `p4_turn9_stage0_real_ct_gate.json`):

| Stage-0 Gate (`32` Real Herculaneum `256³` Cubes, `0.00 CU`) | Key Measured Result | Operational Decision for Wave 10 |
|---|---|---|
| **Gate B — Frozen Fusion & Matched-Recall (`T9-C / T9-E`)** | Exact Wave-8 baseline reproduction: **`fusion_v2_b20_3reader`** `PHerc1447 = 0.7826 / 0.5915` (AUC / AP), locked `PHerc0841 = 0.8334 / 0.7148`, `0841 FPR @ R50/R70/R85 = 0.0437 / 0.1382 / 0.3733`, `neg_sheet_p99 = 0.5146`, `adap_air_spill = 0.0089`. `h9c1_soft_and_poe_2d_sheet` (`w=0.70, β=0.30`) nudged `0841` (`0.8341 / 0.7184`, `H5B-2 = 0.6524`) **but regressed `PHerc1447` (`0.7790 / 0.5831`, `-0.0036` AUC) and worsened `0841 FPR@R85` (`0.37330 -> 0.38028`)**. `h9e2_soft_and_poe_3d` regressed both (`1447 = 0.7789`, `0841 = 0.8324`, `FPR@R85 = 0.3846`). | **HOLD all neural retraining (`0 CU`) & retain single-model `fusion_v2_b20_3reader`** in Tier-1 screening (~`35–40%` Pass-3/Stage-II wall-time savings). Defer `h7c3_t33_3reader` (`0841 = 0.8077 / 0.6887`, `neg_p99 = 0.4468`) strictly to Tier-2 winning-band zoomed wraps. |
| **Gate A — `T9-A` CT-Only 3-State Void-Skip Gate** | **`0/22` (`0.0%`) false skips** on real inked `PHerc1447` + `PHerc0841` cubes (`28` `KEEP`, `4` `UNCERTAIN_PASS_THROUGH`, `0` `SKIP`; `60.5–72.4 ms` GPU median). `UNCERTAIN_PASS_THROUGH` actively rescued lower-continuity real inked cubes (e.g., `PHerc1447 cube_12`, `sheet_continuity = 0.1697`). | Enable `gate_cube_for_ink_inference` **before `AtlasMiniH`** with a live **`10%` deterministic audit** on `SKIP` cubes and an automatic scroll-level disable fallback. |
| **Gate C — `T9-B` 3D Normal-Sampled `score_interwrap_decorrelated_prose_v2`** | Fixing Wave-8's constant-2D broadcast restored `bridge_plunge_veto = 1.0` across `6/6` real `PHerc1447` GT cubes (`0 B` SHA-256 mutation) and routed `3/6` real `2.21 mm` GT-inked snippets to `UNCERTAIN_BLINDED_REVIEW` vs `0/6` blank pairs (`6/6` `LOW_PRIORITY_ARTIFACT`). | Deploy `T9-B` across full `38 mm × 5.5–6.0 mm` stitched ribbons (`>= 5.5 mm` axial span required for multi-line coherence) with mandatory `"WAVE-10"` `validate_ribbon_diagnostics` QA. |
| **Gate D — `T9-F` 3D Dipole-Fringe & Cross-Energy Diagnostic** | Windows `cu128` cuSOLVER batch crash fixed via exact closed-form Smith/Cardano `3×3` eigensolver (`< 1e-6` eigval err, `0.9999996` cos align; `318.98 ms` on `256³`). Across `6/6` real GT-inked `256³` cubes (`> 326k` real ink voxels), real ink retained **`99.11% – 99.92%`** mass (`0 B` mutation, `4.0–4.1 GiB` VRAM). Cross-energy `normalize_scroll_energy_psf_3d` (`8.640 -> 9.362 µm`) showed real-CT `noise_mad_ratio = 1.31–1.52`. | Keep `T9-F` **strictly read-only diagnostic** (`return_derived_map=False`, `verify_readonly=True`) on Tier-2 winning-band middle cubes; do NOT apply cross-energy PSF normalization to inference inputs. |

---

## 2. Critical Pre-Launch Architectural Catch: The Axial-Zone Firewall

While wiring `run_phase4_wave10_multiband_pilot.py`, we caught a major structural discrepancy between our Wave 4–9 ribbon planner and our Turn-9A `T9-D` calibration contract:

1. **What Waves 4–9 Actually Swept:** `plan_compliant_curved_ribbon_grid()` in `src/vesuvius_lab/phase3_3d_scout.py` clamped every ribbon grid strictly into the **reserved upper-1/3 evaluation zone** `[safe_reserved_z_start, z_total)`:
   - `PHerc0813` (`9.362 µm`, `z_total = 16,993`, `reserved_z_start = 11,328`): upper-1/3 = **`53.04 mm`**; permitted **lower-2/3** `[0, 11,328)` = **`106.05 mm`** (`2×` taller, **`0.0%` swept in Waves 4–9**).
   - `PHerc0800` (`8.640 µm`, `z_total = 24,298`, `reserved_z_start = 16,198`): upper-1/3 = **`69.98 mm`**; permitted **lower-2/3** `[0, 16,198)` = **`139.95 mm`** (`2×` taller, **`0.0%` swept in Waves 4–9**).
   - `PHerc1447` (`8.640 µm`, `z_total = 24,297`, `reserved_z_start = 16,198`): upper-1/3 = **`69.98 mm`**; permitted **lower-2/3** `[0, 16,198)` = **`139.95 mm`**.
   - *(Note: `TURN9_TOURNAMENT_AND_STAGE0_REPORT.md` §3 had quoted `53.04 mm` / `69.98 mm` from `p4_13scroll_habitat_profile_public.json`'s `"reserved_axial_span_mm"` field; the actual permitted lower-2/3 spans are exactly `2×` larger as verified above!)*
2. **Why This Matters Scientifically & for Prize Compliance:**
   - Fitting `T9-D` scroll-local empirical null statistics (`fit_scroll_empirical_null`) on Wave-9 grids would have calibrated null parameters inside the reserved upper-1/3 holdout — violating our strict lower-2/3 training/calibration boundary!
   - Conversely, sweeping the **unscouted `2×` taller lower-2/3** first both unlocks fresh papyrus real estate (`106–140 mm` per scroll) AND legally generates scroll-local lower-2/3 `T9-D` null models that can later score upper-1/3 zero-shot bands cleanly without leakage.
3. **Code-Level Enforcement Now Staged & Tested (`tests/test_phase4_wave10_pilot.py`):**
   - `plan_compliant_curved_ribbon_grid(..., axial_zone="lower_two_thirds")` clamps `z_origins` inside `[0, safe_reserved_z_start)` and enforces `audit_training_region(...).compliant == True` on every planned band.
   - `enforce_t9d_axial_zone_firewall(...)` raises `RuntimeError` if `null_axial_zone != "lower_two_thirds"` or `max_z_s0_inclusive >= safe_reserved_z_start`.
   - `main()` rejects `--axial-zone upper_reserved_eval` unless running with a pre-fitted lower-2/3 null model (not yet enabled in this Wave-10 pilot).

---

## 3. Staged Wave-10 Execution Architecture & Anti-Dredging Controls

`scripts/colab_run_phase4_wave10.sh` invokes `scripts/run_phase4_wave10_multiband_pilot.py` on Colab Pro+ `G4` Blackwell (with `--resume` and incremental uploads strictly to private `bedraggler/vesuvius-p1-ink-ablation`):

1. **Stage-0 Live Stitched Known-Ink Positive Control (`--stage0-known-ink-control PHerc1447`, `1` band, `~2.1–3.0 CU`):**
   - **Why `PHerc1447` instead of `PHerc0358`:** Although `PHerc0358` and `PHerc0211` publicly won First Letters (`10/12` unread catalog scrolls remain eligible, including `PHerc0813` and `PHerc0800`), we do not know which `4 cm²` patch of `PHerc0358` holds the winning letters — so `0` visible ink on `1` unlocalized `PHerc0358` band would be uninterpretable. Sweeping `1` full `38 mm × 5.53 mm` lower-2/3 ribbon on labeled `PHerc1447` tests the exact Stage-00 → `T9-A` → `AtlasMiniH` → `FusionV2-b20` → `H5A-3` → `T9-B` → `T9-D` → Tier-2 zoom chain end-to-end before spending `~21–29 CU` on unread scrolls.
   - **Staged Hard Kill-Gate (`lines 1709–1716`):** Halts immediately before unread scroll spend if `tier2_zoom_metrics["champ_p99"] < 0.35`. *(See Audit Question #2 below regarding `z` band targeting on `PHerc1447`!)*
2. **Stage-1 Multi-Band Lower-2/3 Discovery Pilot (`PHerc0813` + `PHerc0800`, up to `5` adaptive bands/scroll):**
   - **CT-Only Axial Intactness & Band Allocation:** Samples `16` Level-4 slices strictly inside `[side, safe_z - side]` (zero ink input) → `plan_multiband_axial_sweeps(..., mode="adaptive", void_skip_fraction=0.30, overhead_fraction=0.12, tier1_speedup_factor=1.40)` → non-overlapping bands (`>= 2.0 mm` axial separation) → per-band `H8A-3` coarse-to-fine habitat anchor + 4-harmonic elliptical radial guide (`arc = 38 mm`, `n_z_steps = 3`, `stride = 192`, `side = 256`, `max_xy_cells = 14`, `<= 42` cubes/band, all crops strictly `<= 2.40 mm`).
   - **`T9-A` 3-State Void-Skip Gate + Live `10%` Audited-Skip Safety Net:** Runs `gate_cube_for_ink_inference` (`KEEP` / `UNCERTAIN_PASS_THROUGH` / `SKIP`) **before `AtlasMiniH`**. A deterministic `10%` audit subset of `SKIP` cubes still executes full Tier-1 inference (kept out of the stitched ribbon geometry); if **any** audited `SKIP` cube produces coherent sheet activation (`sheet_p99 >= 0.45` AND `sheet_frac05 >= 0.002`), `void_skip_disabled_by_audit` flips `True` and disables void skipping for all remaining bands on that scroll.
   - **Tier-1 Single-Model Screening + Tier-2 Winning-Band Escalation:** Every band runs Pass-1 `AtlasMiniH` → Pass-2 shared frozen `DinoVol` (`physical_256`) + `T3-2` + `T3-3` → Pass-3 `reader-v3` + **`fusion_v2_b20_3reader` ONLY** (`soft50_air88` splat) → read-only `H5A-3` unwrap (`p3d_bytes_mutated == 0`) → `H7A-3` thin-shell scan → `T9-B` `score_interwrap_decorrelated_prose_v2` → `"WAVE-10"` contact sheet guarded by `validate_ribbon_diagnostics` (fixing Wave-9's stale `"WAVE-8"` header and flat-zero comparator curve quirks). Only the **single highest-scoring band per scroll** retains its temp shards to run Tier-2 `H7C-3(T3-3)` comparator splatting + read-only `T9-F` `compute_phase_dipole_fringe_map_3d` (`0 B` SHA-256 mutation) and render the `2×3` zoomed review plate.
   - **Leave-One-Band-Out (`LOBO`) Cross-Fitted `T9-D` Empirical-Null / EVT + `N_eff` FDR (`run_lobo_scroll_t9d_fdr`):** For each band `b`, null calibration blocks (`3.0 mm × 3.0 mm` non-overlapping tiles, CT-only stratified into `{weave, tear_rim, fold_crest}`) are pooled strictly from **disjoint bands `b' != b`** on the same scroll (`>= 2.0 mm` axial gap, zero self-contamination). Strata with `< 12` blocks cleanly pool into `weave` (preventing live crashes); single-band runs fall back explicitly to a radial wrap split (`single_band_radial_split_null = True`). Primary FDR uses conservative Benjamini-Yekutieli (`BY`, `alpha = 0.05`, `prds_justified = False`); POT/GPD extreme-tail (`evt_flag_threshold = 1e-4`) is reported strictly as a separate diagnostic gated on held-out KS validation (`p >= 0.05`).

---

## 4. Compute Budget Estimate (`G4` Blackwell, Well Below `50 CU` Gate)

| Stage | Scroll & Role | Bands | Band Height | Lower-2/3 Coverage | Est. `G4` CU (`30%` skip / `0%` worst-case) |
|---|---|---:|---:|---:|---:|
| Stage-0 | `PHerc1447` (Positive Control) | `1` | `5.53 mm` | `4.0%` | `~2.1 – 3.0 CU` |
| Stage-1a | `PHerc0813` (`9.362 µm`, Unread) | `5` | `5.99 mm` | `28.2%` of `106.05 mm` | `~10.5 – 14.8 CU` |
| Stage-1b | `PHerc0800` (`8.640 µm`, Unread) | `5` | `5.53 mm` | `19.8%` of `139.95 mm` | `~10.5 – 14.8 CU` |
| **Total** | **Wave-10 Pilot** | **`11`** | — | — | **`~23.1 – 32.6 CU`** *(out of `1,933.25 CU` reserve)* |

---

## 5. Five Targeted Pre-Launch Audit Questions for Ada

Please inspect the attached staged runner (`run_phase4_wave10_multiband_pilot.py`), shell launcher (`colab_run_phase4_wave10.sh`), vendored operators (`turn9a_operators.py`, `turn9b_operators.py`), and `0-CU` Stage-0 evidence (`TURN9_TOURNAMENT_AND_STAGE0_REPORT.md`, `p4_turn9_stage0_real_ct_gate.json`) and give us a crisp **GO / CONDITIONAL-GO (with exact line-level fixes) / HOLD** verdict addressing these 5 questions (plus any blind spots we missed):

1. **Axial-Zone Strategy (`lower_two_thirds` First vs Dual-Zone Evaluation):**
   Is sweeping `5` bands strictly inside `lower_two_thirds` on `PHerc0813` + `PHerc0800` first the optimal scientific and prize-compliant design (since `0%` of the `2×` taller lower-2/3 has been scouted AND it legally fits scroll-local `T9-D` nulls for future zero-shot upper-1/3 scoring)? Or should we reserve `1` of the `5` bands per scroll for an upper-1/3 zero-shot check scored strictly against the lower-2/3 null?
2. **Stage-0 `PHerc1447` Positive Control Targeting & Kill-Gate (`lines 1709–1716`):**
   Currently, Stage-0 lets CT-only `plan_multiband_axial_sweeps` pick `1` band inside `PHerc1447`'s `139.95 mm` lower-2/3 and halts if `champ_p99 < 0.35`. Two risks to audit:
   - *(a) False-abort risk:* Could `1` CT-only band on `PHerc1447` land on an unwritten lower-2/3 margin? Should we explicitly pin the Stage-0 positive-control `z` band to a known-inked `PHerc1447` lower-2/3 slice (legal for a benchmark control scroll) so the positive control cannot fail due to hitting blank papyrus?
   - *(b) False-pass risk:* Is `champ_p99 >= 0.35` too permissive (could a single artifact blob pass `0.35`)? Should we require `champ_p99 >= 0.45`, `champ_frac05 >= 0.002`, and/or `review_lane in {"PRIORITY_PROSE", "UNCERTAIN_BLINDED_REVIEW"}`?
3. **Candidate vs. Null Unit Matching & BY Empirical Power in `run_lobo_scroll_t9d_fdr` (`lines 1420–1481` & `236–406`):**
   Look closely at a deliberate subtlety we want your sharpest eye on:
   - Null blocks in `band_null_blocks` are non-overlapping `3.0 mm × 3.0 mm` tiles (`p99` over valid CT pixels), whereas `band_fdr_cands` currently scores each wrap's `argmax`-selected `10 mm × 5 mm` ROI (`p99` over `roi_p2d`).
   - That creates two competing concerns: (i) **unit/selection mismatch** (`argmax` `10×5 mm` candidate vs fixed `3×3 mm` null tiles), vs (ii) **BY empirical power floor** (`q_min = m * H_m / (n_null + 1)`): with `5` bands × `~6` wraps × `~12` tiles = `~72` tiles/band (`n_null ≈ 288` LOBO tiles from the other `4` bands), testing all `m = 72` tiles/band gives `q_by_min = 72 * 4.86 / 289 > 1.0`, whereas testing `m ≈ 6` wraps/band gives `q_by_min = 6 * 2.45 / 289 ≈ 0.051` (still right on the `0.05` boundary!).
   - What exact candidate-unit / null-unit pairing and `block_mm` / `min_stratum_blocks` (`12`) / `score` definition (`prose_score_v2` vs `p99` vs max `3×3 mm` block per wrap matched against per-wrap max null blocks) do you recommend before launch?
4. **`T9-A` Live `10%` Void-Skip Audit Trigger & Pass-2 Overhead (`lines 1189–1352`):**
   - Is `sheet_p99 >= 0.45 and sheet_frac05 >= 0.002` the right false-skip trigger, and is `10%` audit sampling (only `~1–2` cubes per `42`-cube band if `30%` skip) enough statistical guard?
   - Also check Pass 2 (`lines 1272–1309`): right now Pass 2 runs BOTH `t3_2_so2` and `t3_3_hn` on every band (because `fusion_v2_b20_3reader` averages `0.5 * (p_t32 + p_t33_ls25)` in Pass 3!) while deferring `H7C-3` splatting (`splat_prepared_soft50_air88`) and `T9-F` to Tier-2. Confirm that our Pass-2/Pass-3 tensor plumbing matches the verified Stage-0 `fusion_v2_b20_3reader` baseline (`PHerc0841 = 0.8334 / 0.7148`) with zero silent drift (e.g., `ls25` mapping, `q4_align=True`, `use_tear_rim=True`, `collab_blend_weight=0.20`).
5. **Remaining Leakage, Bug, or Failure-Mode Holes Before Burning `~23–33 CU`:**
   Inspect `run_phase4_wave10_multiband_pilot.py` and `colab_run_phase4_wave10.sh` for any edge-case bugs (e.g., `b.z_frac_start` scaling on `lower_two_thirds` vs `upper_reserved_eval` in `_plan_multiband_stage00_live`, empty `ribbon_valid_indices` if all cubes skip or fail `split_sheets`, `best_scroll_band_info` selecting only 1 band for Tier-2 when 2 bands could have hits, disk space on `/content` when retaining temp `.npz`/`.npy` shards for the winning band, or `validate_ribbon_diagnostics` failing if `top_w` is empty).
