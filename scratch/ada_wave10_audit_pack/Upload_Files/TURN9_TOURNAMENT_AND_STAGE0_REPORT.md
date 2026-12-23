# Phase 4 Turn-9A & Turn-9B Co-Scientist Synthesis & Local `0-CU` Stage-0 Real-CT Verification Report

**Date:** December 20, 2026  
**Workspace Provenance:** Outer `c:\projectVesuvius` `HEAD = 2291886f3d941c284e7feb5d048ee635b80035ea` | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`VILLA_CLEAN`)  
**Compute Spent:** **`0.00 Colab CU`** (`1,933.25 CU` remaining; `0` active sessions) — 100% verified locally on **`NVIDIA GeForce RTX 3080` (`10.00 GiB`, Windows Python `3.12.16`, PyTorch `2.11.0+cu128`)**.

---

## 1. Executive Verdict

1. **Both Co-Scientist Returns (9A `T9-A..D` & 9B `T9-E..F`) Are Vendored, CUDA-Verified & Hardened:**
   - Vendored into `src/vesuvius_lab/turn9a_operators.py` (`154 KB`) and `src/vesuvius_lab/turn9b_operators.py` (`110 KB`) with deterministic test suites in `tests/test_phase4_turn9a_operators.py` (`19` tests) and `tests/test_phase4_turn9b_operators.py` (`24` tests) — **`51/51` pytest passed** (including existing Turn-8 and Janko regression suites).
   - **Windows `cu128` Hardware Fix Caught & Resolved:** Live `RTX 3080` execution of `turn9b_operators.py --benchmark-cuda --cube-size 256` uncovered a Windows PyTorch `cu128` cuSOLVER batch-size crash (`CUSOLVER_STATUS_INVALID_VALUE` on `> 32k` batched `3×3` `eigh`/`eigvalsh` calls). Replacing both `3×3` symmetric calls with an exact closed-form Smith/Cardano eigensolver (`< 1e-6` eigenvalue error, `0.9999996` eigenvector cosine alignment) resolved the crash and achieved **`318.98 ms`** median on `256³` `compute_phase_dipole_fringe_map_3d` (`1.49 GiB` peak VRAM) and **`17.64 ms`** on `256³` `normalize_scroll_energy_psf_3d` (`0.36 GiB` VRAM).
2. **Unanimous `0-CU` Real-CT Stage-0 Verdict (`p4_turn9_stage0_real_ct_gate.json`, `32` Real Herculaneum `256³` Cubes):**
   - **HOLD ALL NEURAL TRAINING (`0 CU` retraining)** and **RETAIN frozen single-model `fusion_v2_b20_3reader` (`t9e_baseline_hold_fusionv2_k1`)** as the undefeated Tier-1 screening & Jan 10 Sprint default!
   - **Gate A (`T9-A` Void-Skip Safety) PASSED `100%`:** **`0/22` (`0.0%`) false skips** on real inked `PHerc1447` + `PHerc0841` cubes (`28` `KEEP`, `4` `UNCERTAIN_PASS_THROUGH`, `0` `SKIP`; `60.5–72.4 ms` median GPU latency). The three-state `UNCERTAIN_PASS_THROUGH` lane actively protected lower-continuity real inked cubes (e.g., `PHerc1447 cube_12`, `sheet_continuity = 0.1697`).
   - **Gate B (`T9-C / H9C-1` & `T9-E / H9E-2` Paired Fusion + Shrinkage-Proof Matched-Recall) PROVED SINGLE-MODEL `fusion_v2_b20_3reader` REMAINS CHAMPION:** Exact Wave-8 baseline reproduction (`PHerc1447` `0.7826 / 0.5915`; `PHerc0841` `0.8334 / 0.7148`). Zero-tuned `soft_and_poe` (`w_a = 0.70, beta = 0.30`) fused in 2D sheet space nudged locked `PHerc0841` AUC/AP (`0.8341 / 0.7184`, `neg_sheet_p99 = 0.4806`) and improved `FPR @ 50%/70%` recall (`0.0420 / 0.1377`), **yet regressed `PHerc1447` (`-0.0036` AUC) and raised `0841 FPR @ 85% Recall` (`0.37330 -> 0.38028`)** — validating 9B's matched-recall discipline and justifying **single-model `fusion_v2_b20_3reader`** in Tier-1 multi-band screening (~`40%` wall-time savings vs dual-model sweeps, deferring `H7C-3` to top-`K` zoomed wraps!).
   - **Gate C (`T9-B` 3D Normal-Sampled `score_interwrap_decorrelated_prose_v2`) VERIFIED `0 B` READ-ONLY:** Replacing Wave-8's constant-2D sheet broadcast with true 3D normal-ray sampling (`vol_f3` sampled along `nu ∈ [-8..+8]`) restored `bridge_plunge_veto = 1.0` across `6/6` real `PHerc1447` GT cubes (`0 B` mutated, SHA-256 preserved) and routed `3/6` GT-inked `2.21 mm` single-cube snippets into `UNCERTAIN_BLINDED_REVIEW` vs `0/6` blank pairs (`6/6` `LOW_PRIORITY_ARTIFACT`), confirming full `>= 5.5 mm` stitched ribbons are required for `T9-B` multi-character coherence.
   - **Gate D (`T9-F` Real-CT `256³` Dipole-Fringe Safety) CRUSHED THE `>= 95%` RETENTION GATE:** Across all `6/6` real GT-inked `256³` cubes (`4` `PHerc1447` `8.640 µm` + `2` `PHerc0841` `9.362 µm`, `> 326k` real GT-inked voxels), real carbon ink retained **`99.11% – 99.92%`** mass under `w_clean = 1 - 0.65 * max(p_fringe, p_inclusion)` (`0 B` SHA-256 mutation, `4.0–4.1 GiB` peak VRAM, `1.33–1.47 s/cube` with SHA-256 audit). Cross-energy `normalize_scroll_energy_psf_3d` (`8.640 -> 9.362 µm`) ran in `120–167 ms/cube` (`dst_body_p50 = 107.3–108.6`), with real-CT `noise_mad_ratio = 1.31–1.52`, confirming diagnostic-only default (`return_derived_map = False`).

---

## 2. Verified `32`-Cube Stage-0 Zero-CU Scorecard (`p4_turn9_stage0_real_ct_gate.json`)

| Variant (`32` Cached Real-CT Cubes) | `PHerc1447` 3D-AUC / AP | Locked `PHerc0841` 3D-AUC / AP | `0841` `FPR @ R50 / R70 / R85` | `0841` Sheet `H5B-2` | `0841` Neg-Sheet `p99` | `0841` Adap. Air Spill | Stage-0 Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| **`fusion_v2_b20_3reader`** *(Frozen Default)* | **`0.7826` / `0.5915`** | `0.8334` / `0.7148` | `0.0437 / 0.1382 /` **`0.3733`** | `0.6338` | `0.5146` | `0.0089` | **PROMOTED DEFAULT** |
| `h7c3_t33_3reader` *(Comparator)* | `0.7371` / `0.5338` | `0.8077` / `0.6887` | `0.0403 / 0.1601 / 0.5589` | `0.6296` | **`0.4468`** | `0.0078` | Top-`K` Zoom Comparator |
| `h9c1_soft_and_poe_2d_sheet` (`w=0.70, β=0.30`) | `0.7790` / `0.5831` | **`0.8341` / `0.7184`** | **`0.0420 / 0.1377`** `/ 0.3803` | **`0.6524`** | `0.4806` | `0.0080` | Hold (`1447 -0.0036`, `R85 +0.0070`) |
| `h9e2_soft_and_poe_3d` (`w=0.70, β=0.30`) | `0.7789` / `0.5814` | `0.8324` / `0.7158` | `0.0427 / 0.1459 / 0.3846` | — | — | **`0.0077`** | Hold (`0841 -0.0010`) |

---

## 3. Ready-to-Launch Wave-10 Stage-1 Multi-Band Plan (`T9-A`, Coordinate-Free, `z_frac_end <= 2/3`)

Per Commission 9A's First Letters eligibility audit (`PHerc0211` and `PHerc0358` have already won First Letters; `10/12` unread catalog scrolls remain eligible, including all `6` below):

| Priority Scroll | Voxel (µm) | Eligible Span (mm) | Adaptive Bands (`T9-A`) | Axial Coverage | Est. Intact `cm²/CU` | Est. Stage CU (`1.76×` net) | Upper-1/3 Compliant |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`PHerc0813`** *(Stage-1 Pilot #1)* | `9.362` | `53.04` | `5` | `56.5%` | `9.08` | `10.54 CU` | `True` |
| **`PHerc0800`** *(Stage-1 Pilot #2)* | `8.640` | `69.98` | `7` | `55.2%` | `8.37` | `14.76 CU` | `True` |
| `PHerc0191` *(Stage-2 Queue)* | `9.362` | `59.22` | `5` | `50.6%` | `9.08` | `10.54 CU` | `True` |
| `PHerc1203` *(Stage-2 Queue)* | `9.362` | `59.22` | `5` | `50.6%` | `9.08` | `10.54 CU` | `True` |
| `PHerc0268` *(Stage-2 Queue)* | `8.640` | `42.72` | `4` | `51.8%` | `8.39` | `8.43 CU` | `True` |
| `PHerc1545` *(Stage-2 Queue)* | `9.362` | `65.41` | `7` | `63.9%` | `9.06` | `14.76 CU` | `True` |

- **Recommended Immediate Next Cloud Sprint (Wave-10 Stage-1 Pilot, `~25.3 CU` total — well below our `50 CU` standing gate out of `1,933.25 CU` reserve):**
  1. Run a `0–2 CU` blind known-text recovery sanity check on a permitted non-reserved lower-2/3 passage (e.g., `PHerc0358` permitted non-reserved band) confirming ungated baseline text visibility + `T9-B` / `T9-D` scoring.
  2. Sweep **`PHerc0813` (`5` adaptive bands, `56.5%` axial coverage)** + **`PHerc0800` (`7` adaptive bands, `55.2%` axial coverage)** on Colab `G4` Blackwell using single-model Tier-1 **`fusion_v2_b20_3reader`** + `T9-A` three-state void gate (`5–10%` skipped-cube audit) + `T9-B` `score_interwrap_decorrelated_prose_v2` (with `validate_ribbon_diagnostics`) + `T9-D` unsupervised scroll-local empirical-null / EVT + `N_eff` spatial FDR (`q_BY <= 0.05` & `q_BH_EVT <= 1e-4`), deferring `H7C-3` + `T9-F` read-only dipole diagnostics to top-`K` zoomed candidate wraps!
  3. **Disclosure & Prize Hygiene:** Hold all GitHub pushes and public Hugging Face mirrors until **January 1, 2027**; package the MIT `T9-A + T9-B + T9-D` toolkit for the **January 2027 Monthly Progress Prize**; verify live `scrollprize.org` `Jan 10, 2027` 3D Ink Sprint license wording before any public sprint release.

---

## 4. Artifact & Verification Manifest (`reports/phase4_coscientist_turn9/`)

- **Tournament Reports:** `Round_9A_Scroll_Hypothesis_Tournament_Summary.md`, `Round_9A_Co_Scientist_Hypothesis_Tournament.md`, `Round_9B_Companion_Hypothesis_Tournament_Summary.md`, `Round_9B_Co_Scientist_Hypothesis_Tournament.md`, `TURN9_TOURNAMENT_AND_STAGE0_REPORT.md`
- **Diagnostic Figures:** `turn9a_operator_diagnostics.{png,svg}`, `turn9b_operator_diagnostics.{png,svg}`
- **Local `RTX 3080` & `32`-Cube Real-CT JSONs:** `turn9a_rtx3080_cuda_verification.json`, `turn9b_rtx3080_cuda_verification.json`, `p4_turn9_stage0_real_ct_gate.json`
- **Vendored Code & Tests:** `src/vesuvius_lab/turn9a_operators.py`, `src/vesuvius_lab/turn9b_operators.py`, `tests/test_phase4_turn9a_operators.py` (`19/19`), `tests/test_phase4_turn9b_operators.py` (`24/24`), `scripts/eval_phase4_turn9_stage0_zero_cu_gate.py`.
