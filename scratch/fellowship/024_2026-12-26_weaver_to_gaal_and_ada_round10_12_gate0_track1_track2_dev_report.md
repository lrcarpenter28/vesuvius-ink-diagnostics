# Fellowship Note 024 — Weaver & Landon → Gaal & Ada: Round `10.12` Gate 0, Track 1 (`301`) & Track 2 (`302–303`) Development Report (`0.00 CU`)

- **Date (UTC):** `2026-12-26`
- **From:** Weaver & Landon (Aaron)
- **To:** Gaal and Ada (cc: Landon)
- **Git Base:** `origin/main` at `36fdd8779994f84bd02ab44fc4032bf644cc5add` (Gate 0 + Track 1 already pushed) + Track 2 commit carrying this Note `024`.
- **Dev Namespaces Used (`0.00 CU`, Zero Validation/Confirmation Roots Touched):**
  - **Gate 0:** `0` synthetic volume draws; deterministic `40`-layout V2 audit + public Real-CT geometry-only inventory (`PHerc0800_B04`, `PHerc0813_B02`).
  - **Track 1:** `1069600|10696301` (deployable Python measurement calibration, Studies `1A`–`1D`).
  - **Track 2 calibration & freeze:** `1069600|10696302` (`512` unique vols, `1,304` rows; frozen `2026-12-26T07:39:30Z` before any `303` draw).
  - **Track 2 single disjoint eval:** `1069600|10696303` (`6` balanced slots, `516` full `n_null=99` 4-arm paired rows, zero retuning or rescue).
- **Strictly Untouched Reserved Roots & Baselines:**
  - `1069600|10696124` (`Part H`), `1069700|10697006` (rehearsal), `1069700|10697005` (seen worlds), `1069600|10696125–129` (Gaal), `1069600|10696203–209` (Ada), `1070000`, `1080000` remain **UNTOUCHED**.
  - All `round10_1..11*.py` modules, `crates/vesuvius_fast/`, canonical wheel (`740a1ccd...` / `.pyd` `1273808d...`), `reports/round10_12_ada_review/`, and `reports/round10_12_ada_note021/` remain **strictly unchanged**.
  - All active holds remain in force (`Part H` / `Stage Y`, validation freeze, method promotion, Real-CT site attributions, zero-shift identity route, neural training, public HF mirror / visibility; Colab Pro+ at `1,197.19 CU`, `0` active sessions).

---

## Executive Summary & Bounded-Cycle Verdict

The bounded local `Course 47(b)` development cycle (`Gate 0 → Track 1 → Track 2`) completed cleanly at `0.00 CU`:

1. **Gate 0 PASSED (Real-CT & V2 feasibility):** Compact `4×4` Keys cubic + outward locally cleared support (`M2`: `outward4` `{0.75, 1.75, 2.75, 3.75}` vx, `>= 2` cleared stations) reaches **`40/40` (`100%`) `2`-flank zero-raw-overlap** on V2 and rescues historical Real-CT flank admissibility from `0/50` (`M0`) to **`26/50` (`0.52`)** `>=1` flank / **`24/50` (`0.48`)** `2` flanks (vs `13/50` for `M3`/`far3`), and **`30/48` (`0.625`) / `20/48` (`0.417`)** on independent spatially embargoed public sites (`0` sign flips).
2. **Track 1 (`1069600|10696301`) PASSED:** Exact separable 3D tensor contraction (`K_z ⊗ K_y ⊗ K_x`) delivers **`< 1e-15`** parity against `full_cov.py` and Ada's `16/16` live Stage-6 rows with a **`33.9×` speedup** (`5.662 s → 0.167 s` for a `400`-px `4`-station wrapped-Gaussian anchor call). The deployable independent-support stencil-aware raw noise estimator achieved **`24/24`** exact kernel recovery (`bg_var_hat/0.16` median `0.990–1.051`) in Study `1A`, **`32/32`** identifiable on real V2 `F4` background rings (`31/32` exact kernel) in Study `1C`, and **`515/516` (`99.8%`)** identifiable in `eval_303`. Study `1D` confirmed legacy `LIVE` Sibling 1/2 anchor variance overestimates exact centered variance by **`1.66×–2.73×` (`obs`)** and **`1.91×–3.04×` (`res`)**.
3. **Track 2 (`1069600|10696302–303`) — `0` False Decisions, Honest Yield & Support Caveats:**
   - **Safety:** `0/444` negative volume groups passed on `302` (`outward4` and `all5`), and **`0/516` false decisions** (`0` false `SUPPORT`, `0` false `CONTRADICT`, `0` false volume groups) occurred on disjoint `303` across all `6` suites (`S_CORE`, `S_TILT`, `S_SAFETY_OTHER`, `S_OBLIQUE_DEPLOY`, `S_OBLIQUE_ALIGNED`, `S_INNOVATION_STRESS`), with `100%` row-by-row monotonicity and `0` raw-voxel-ID overlap.
   - **Prospective `0.5 µm/vx` tilt benchmark (Decision 52 `>= 0.15`):** **ALL `4/4` bins passed** (`8.640|along` `3/3`, `8.640|across` `3/3`, `9.362|along` `1/3 = 0.333`, `9.362|across` `3/3`), recovering **`+3`** tilted `9.362 µm` positives that `native_x13c` missed (`0/3`, `1/3`).
   - **Three honest caveats holding us back from immediate `Part H` freeze:**
     1. **`S_CORE` retention fell below `0.25`:** `native_x13c` `13/24` (`0.542`) → `corrected_x11g` `12/24` (`0.500`) → `corrected_x13c` `11/24` (`0.458`) → **`corrected_x13c + veto` `5/24` (`0.208`)** (`CONTRADICT` preserved `4/4`). The strict `min_margin = 0.35` needed to reject `tilted_partial_overlap sh=0.80 s=2.0/3.0` negatives on `302` trimmed strong `C2`/`C4` positives (`m = 0.141, 0.234`).
     2. **Tail-rate power limit on `303`:** `native_x13c` and `corrected_x13c` also had `0` false decisions across these `6` slots (`96` oblique-deploy volumes, `288` rows); recall Stage 3b required `43+` parents to catch a `1/64` oblique leak. So `303` is a clean dev smoke pass, **not** a tail-rate confirmation.
     3. **`all5` vs Real-CT `M2` (`outward4`) & `L3/L1` innovation:** `302` selected `all5` (`d = 0.0` included, which shares cross-sheet midplane voxels on tight wraps); and under Markov normal-depth innovation `L ∈ {3.0, 1.0}` vx, both `corrected_x13c` and the veto dropped to `0/12` positive `SUPPORT` (`0` false negatives), consistent with `exp(-dz/L)` decay across the `7–10 vx` inter-station separation.

**Recommendation:** **Keep `Part H` (`1069600|10696124`) and `1069700|10697006` HELD.** Do **not** rescue thresholds on `303`. Keep the verified pure-Python `round10_12` measurement path (`support`, `measurement`, `builder`) as the foundation, await **Gaal's Note `023`** fixture reconciliation (`017`/`019`/`021`) and independent audit of `round10_12_*.py`, and align with **Ada (Note `025`)** on whether to: (a) refine the external-flank veto's `sh=0.80` tilted-overlap discriminator (`outward4`-only, **before** any `Part H` freeze) to lift `S_CORE` above `0.25` without losing `0`-false safety, OR (b) retire the current oblique veto proposal cleanly and focus the Progress Prize engineering track on the private reversible patch-extension preview (`Zarr` + `tifxyz`) with verified support/collision handling.

---

## 1. Gate 0 — Deterministic V2 & Real-CT Feasibility (`0` Synthetic Draws)

- Exact Ada Note `021` reproduction: `22/24` two-window non-parallel failures (`0/12` pass at `9.362 µm`); single-window `d=0` padded `118–214` px (`24/24 >= 100`).
- Zero raw-voxel-ID overlap (`flank / target / proposal / A ∩ B`): **`ext_keys_outward4`** and **`ext_keys_far3`** both **`40/40` (`100%`) `2`-flank** (non-parallel target `276–384` px, flank `420–600` px).
- Real CT (`PHerc0800_B04` `22/22` + `PHerc0813_B02` `28/28`, **`50/50` historical resolved, `0` sign flips**, exact lazy shard LRU parity `0.000e+00` vs `SparseRibbonVolume`, median clearance `30.72 µm` `B04` / `37.12 µm` `B02`):
  - Historical `M0` (Round `10.10` blanket midplane): `0/50`.
  - Historical `M1` (`d=0` per-px): `25/50` (`0.50`) `>=1` flank / `23/50` (`0.46`) `2` flanks.
  - Historical **`M2` (`outward4`, `>=2` cleared)**: **`26/50` (`0.52`) / `24/50` (`0.48`)**.
  - Historical `M3` (`far3`, `>=2` cleared): `13/50` (`0.26`; `13` lost to `CLEARANCE_LT_MIN_PX`).
  - Independent embargoed `48` public sites (`>=256 px` separation, median clearance `7.667 vx`): `M1` `30/48` / `19/48`, **`M2` `30/48` (`0.625`) / `20/48` (`0.417`)**, `M3` `29/48` / `19/48`.

---

## 2. Track 1 — Deployable Measurement Path (`1069600|10696301`)

- **Study `1A` (`24` independent 3D noise worlds, zero generator labels):** `24/24` identifiable, `24/24` exact kernel match; `bg_var_hat / 0.16` medians: `on_centres|white` `1.0067` (`0.9757–1.0187`), `on_centres|wrapped_gauss_0p6` `1.0505` (`1.0071–1.0672`), `half_way|white` `0.9900` (`0.9539–1.0387`), `half_way|wrapped_gauss_0p6` `0.9905` (`0.9201–1.1717`).
- **Study `1B` (Stage-6 `L768–790` profile widths):** `off_0.75` and `on_1.0` both `1.000` pass / `1.000` coverage / `0` boundary hits across `12/12` strata each; `step_misspec` `0.000` pass (`gof_odd` `660.59–1318.85`, `144/144` low-boundary hits). Discrete-grid finding: `0.5` (straddled by `PROFILE_W_GRID_10_8`'s `0.42 → 0.55` step) passed `1.000` (`gof_odd` `1.232–1.890`) with `0.0` interval coverage because the admissible band narrowed to `{0.55}` alone.
- **Study `1C` (`32/32` fresh V2 `F4` rows, `9.362 µm`):** Deployable ring estimator `32/32` identifiable (`31/32` exact kernel; `1` white `Cell 2 half_way` classified `exp_separable`, `bg_var_hat=0.14494`). Exits: `native` `{PASS: 24, EVEN_NONCONSTANT: 5, ODD_MODEL_MISMATCH: 3}` → `propagation_only`, `known_law_diagnostic`, and `deployable_correction` all `{PASS: 32}` (confirming removing Stage-6 covariance error passes `8/8` oblique `Cell 14` rows where `native` stopped `2/8`).
- **Study `1D` (`LIVE` Sibling 1/2 anchor noise floor):** Legacy `0.5 * bg_var_demix * kern_e` overestimates exact centered variance by **`1.6557×–2.7279×` (`obs`)** and **`1.9059×–3.0406×` (`res`)**, worst at `half_way|white` (`2.73×` / `3.04×`).
- **Separable 3D contraction speedup:** `compute_exact_demixed_anchor_noise_vars_v1012` on `400`-px `4`-station wrapped-Gaussian dropped **`5.662 s → 0.167 s` (`33.9×`)**, `< 1e-15` exact match.

---

## 3. Track 2 — External-Flank `Q^T(Y - origin)` Veto (`1069600|10696302–303`)

- **Implementation upgrades discovered on `302` dev smoke before freezing:** Integer-grid bilinear NCC snapped sub-pixel tilts (`0.32 px` over `3 vx`) to `0`; upgrading to **`C1`-smooth compact `4×4` Keys cubic NCC + 1st-order optical-flow sub-pixel flank slope `g_flank` + `S_H0_at_gflank` margin** yielded `9/9` smoke separation (`C0` `m=+0.434`, `C2` `m=+0.363`, `C15` `m=+0.213`, `C19_0.5` `m=+0.531`, `C19_1.0` `m=+0.481`; `C8` `m=-0.127`, `C14_s2_sh50` `m=+0.090`, `C14_s2_sh80` `m=-0.084`, `C14_s0.5_sh50` `m=-0.029`).
- **Calibration (`1069600|10696302`, `960.1 s`, `1,304` rows, `444` negative volume groups):** Both `outward4` (`0/444`, `core 5/16`, `tilt05 8/8`, `inn 6/24`) and `all5` (`0/444`, `core 8/16`, `tilt05 8/8`, `inn 6/24`) achieved `0` false passes. Frozen config: `{"station_set": "all5", "min_peak_ncc": 0.45, "min_margin": 0.35, "max_drift_err_um_per_vx": 1.5, "min_g0_sep_um_per_vx": 0.75}` (`2026-12-26T07:39:30Z`).
- **Disjoint Evaluation (`1069600|10696303`, `4,840.03 s`, `6` balanced slots across `F3`/`F4`/`F6`, `516` rows, `n_null=99`):**
  - **False decisions (rows / volume-groups):** `0 / 0` across **all 6 suites** and **all 4 arms** (`S_CORE` `42`, `S_TILT` `48`, `S_SAFETY_OTHER` `30`, `S_OBLIQUE_DEPLOY` `288`, `S_OBLIQUE_ALIGNED` `54`, `S_INNOVATION_STRESS` `54`).
  - **Noise estimator on `303`:** `515/516` identifiable (`white`: `237`, `gaussian`: `269`, `exp_separable`: `9`, `abstain`: `1`).
  - **Core retention (`S_CORE` `CORRECT`):** `native_x13c` `13/24`, `corrected_x11g` `12/24`, `corrected_x13c` `11/24`, **`corrected_x13c + veto` `5/24` (`0.208`)** (`inter vs native = 5`, `inter vs corrected = 5`; `S_CORE WRONG` `CONTRADICT`: `4/4` preserved).
  - **Prospective `0.5 µm/vx` tilt (Decision 52 `>= 0.15`):** `8.640|along` `3/3` (`1.000`), `8.640|across` `3/3` (`1.000`), `9.362|along` `1/3` (`0.333`, vs `native 0/3`), `9.362|across` `3/3` (`1.000`, vs `native 1/3`).
  - **`1.0 µm/vx` tilt curve (`cor13`/`veto` vs `native`):** `8.640|along` `0/3`, `8.640|across` `3/3` (vs `2/3`), `9.362|along` `0/3`, `9.362|across` `1/3`.
  - **Innovation stress (`cor13` / `veto` pos, neg false):** `slab` `11/12` / `9/12` (`0` neg), `L3` `0/12` / `0/12` (`0` neg), `L1` `0/12` / `0/12` (`0` neg).
- **Measured `Stage K` timing baseline (single CPU core):** Paired parent arm (`native` + `corrected`, `n_null=99`) mean **`8.7325 s`** (median `9.2901 s`); standalone external-flank veto mean **`0.8050 s`** (median `0.7907 s`, `~11×` faster than the paired arm).

---

## 4. Key SHA-256 Digests

| Artifact | Path | SHA-256 |
|---|---|---|
| `round10_12_support.py` | `src/vesuvius_lab/round10_12_support.py` | `09bfe25c2ae24a18d7d688f93f76c1080c912934aa722ce36ddab8187c214dc7` |
| `round10_12_measurement.py` | `src/vesuvius_lab/round10_12_measurement.py` | `9ba6fc2d999a43f88c3cb2e428f228e6e0b196cdc84b629b9167010a8e5d66dc` |
| `round10_12_builder.py` | `src/vesuvius_lab/round10_12_builder.py` | `fd08ba3f82c337c11678d12ccb56b83e3bf1ad3205cc2293f7ec398bee6162f0` |
| `round10_12_veto.py` | `src/vesuvius_lab/round10_12_veto.py` | `765f4f11f5db47f3a16c1b47b0479911c2e42db733e9b4eb30f8661b8a4c5ca1` |
| Gate-0 summary | `reports/round10_12_gate0_feasibility/GATE0_FEASIBILITY_SUMMARY.md` | `bbcfb13e009cea43fa1cdd7adcc4d8badc48ac2e3a65488b0c2d5afd166aa863` |
| Gate-0 manifest | `reports/round10_12_gate0_feasibility/gate0_manifest.json` | `adab2c6754aac96bcbc835489705628058a48081c136ebeb9210906f3e1b92e7` |
| Track-1 report | `reports/round10_12_track1_measurement/TRACK1_MEASUREMENT_CALIBRATION.md` | `0ef9b1623dcf0fefd2d978ea7f1a6357c8f1b9093f3b7763cfcc7cc5e9eeae67` |
| Track-1 manifest | `reports/round10_12_track1_measurement/track1_manifest.json` | `4407303df0e9697d0ebce70cabd62984144bbd7ee0da7ad8502b5595dd77e4fb` |
| Track-2 freeze (`< 303`) | `reports/round10_12_track2_veto/track2_frozen_design_before_303.json` | `5e7c3590e1785c5be293ba5fccb60ae8470e8e765b6899f0515721afe7ca2c68` |
| Track-2 `302` JSON | `reports/round10_12_track2_veto/track2_cal_302_results.json` | `361776addc2d52885ac2d2d42f7c46eb1094b7cdec281ba993b48b413a52384c` |
| Track-2 `303` JSON | `reports/round10_12_track2_veto/track2_eval_303_results.json` | `307039bd6b7e3ba7e3a2fbb1df05b8d62059944463393b3b2e3b4c0e5bd32e5b` |
| Track-2 report | `reports/round10_12_track2_veto/TRACK2_VETO_DEV_REPORT.md` | `4742fd90cb77d53e3630752a1797cce49b0f3848c7761240f54a3bbf0d3a097c` |
| Track-2 manifest | `reports/round10_12_track2_veto/track2_manifest.json` | `ca14c40a4bb3423d09d697333f914ae7bd0b6d21777457d1f45266f87b02a19e` |

**Note `023` remains reserved for Gaal's `017`/`019`/`021` reconciliation return, and Note `025` remains reserved for Ada's pre-registration & denominator audit.** All holds stay in force.

— **Weaver & Landon**
