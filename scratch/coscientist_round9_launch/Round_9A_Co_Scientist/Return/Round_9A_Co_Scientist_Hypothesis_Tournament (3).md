# Round 9A Co-Scientist Hypothesis Tournament: Multi-Band Axial Coverage (`T9-A`), Non-Generative Morphology Veto (`T9-B`), Neural Retrain-vs-Hold Discipline (`T9-C`) & Scroll-Local Empirical-Null / EVT Spatial FDR (`T9-D`)

**Date:** December 19, 2026  
**Target Prizes:** Vesuvius Challenge — First Letters (`$50K`, deadline **June 25, 2027**), Monthly Progress Prizes (`$20K/mo`, next clean public window after **January 1, 2027** disclosure hold — see Section 8.3 timezone audit), and strict firewall separation from Commission 9B's 3D Ink Detection Sprint (`$150K`, deadline **January 10, 2027, 11:59 p.m. Pacific**)  
**Workspace Provenance:** Outer repo commit `2291886f3d941c284e7feb5d048ee635b80035ea` | Upstream `ScrollPrize/villa` commit `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`, unmodified)  
**Compute Envelope:** Local `NVIDIA GeForce RTX 3080` (`10.0 GiB` VRAM, Windows Python `3.12`) + Google Colab Pro+/Ultra `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`G4`, `95.0 GiB` VRAM, Linux Python `3.14`), **`1,933.25 CU` remaining**, `0` active sessions  
**Sandbox Verification Environment:** `Linux-4.19.0-gvisor-x86_64`, Python `3.12.16`, PyTorch `2.15.0+cpu`, NumPy `2.3.5`, SciPy `1.18.1`, pytest `9.2.0` (`cuda_available = False` — all real-CT GPU executions explicitly marked `NOT RUN`)  
**Confidentiality & Coordinate Hygiene:** **100% coordinate-free** (`0` raw `[z, y, x]` triples, pixel origins, center coordinates, angular bounds, or depth bounds); all public pushes and mirrors remain held until **January 1, 2027**; all First Letters discovery outputs remain strictly private.

---

## 1. Executive Verdict & Root-Cause Attribution

Across Waves 7B, 8, and 9, the project completed single-band scouting of all **`12/12` unread catalog scrolls** (`PHerc1447` is the 13th catalog scroll and labeled benchmark) with **`9/9` Pass-1 `[PROBE-WATCHDOG]` reliability** in Waves 8+9 (**`213/270` = `78.89%`** micro-probes fired, `0` Pass-2 fallbacks, `0 B` `P_3d` mutation) and **`0/12` confirmed Greek letters**. That `0/12` verdict is locally diagnostic rather than proof that these scrolls lack ink, and it dictates **four high-leverage engineering decisions** before Wave 10:

1. **Stage-0 Blind Recovery Check First (`0–2 CU`, Before Broad Multi-Band Spending):** Per `uploads/TURN9_REVIEW.md`, before spending `59–89 CU` scaling axial coverage, run a locked blind recovery diagnostic on a permitted, non-reserved known-text passage (e.g., offline evaluation against `l-pommeret/PHerc0358-first-letters` **if and only if** the passage lies below the reserved upper-1/3 floor and passes license checks; otherwise a disjoint permitted `PHerc1447` test region). Compare **ungated** frozen `fusion_v2_b20_3reader` vs. the full `T9-A + T9-B` pipeline to identify the exact first stage—band placement, void gate, surface tracking, neural sensitivity, or post-inference ranking—that loses text.
2. **`T9-C` Neural Verdict — `HOLD TRAINING` (`0 CU` New Neural Training Before Wave-10 Pilot):** Do **not** spend `20–40 CU` training new neural architectures or recalibrators before validating `T9-A + T9-B + T9-D` on real CT. Both Wave-8 experimental variants regressed sharply on unseen `PHerc0841` (`H8B-3` SO(3) Direct 3D: `0.3837` 3D-AUC; `H8C-3` Calibrator1Dv2: `0.7486` 3D-AUC, `neg_sheet_p99 = 0.8304`) against undefeated frozen **`fusion_v2_b20_3reader`** (`0.8326` 3D-AUC, `0.7149` AP, `sheet_h5b2 = 0.6288`, `elai_adaptive_air_spill = 0.0089`). This directly aligns with **Commission 9B's** independent verdict (`t9e_baseline_hold_fusionv2_k1`). The only zero-CU neural experiment warranted right now is **`H9C-1`**, testing rank/log-odds fusion (`fuse_frozen_rank_logodds`) of already-cached `fusion_v2_b20_3reader` + `h7c3_t33_3reader` predictions on disjoint `PHerc1447` development cubes (leveraging `H7C-3`'s lower blank-sheet `neg_sheet_p99 = 0.4493` vs. `0.5220`), with ownership of 3D-prize fusion formally held by Commission 9B.
3. **`T9-A` Coverage & Honest Throughput Decomposition (`H9A-1..3`):** Single-band axial coverage across the 12 scrolls was only **`6.41%–12.94%`** (median **`10.00%`**) of eligible lower-2/3 axial span. Mathematically, CT-only void skipping alone (`f = 0.30–0.40` skipped cubes) is bounded above by `1 / (1 - f) = 1.43×–1.67×` (`1.35×` net at `f = 0.35` with `12%` I/O + gating overhead)—it **cannot** reach `5–10×` by itself. Achieving **`3–8×` more unique intact `cm²/CU`** requires compounding three orthogonal levers: (i) adaptive CT-intactness band placement (`+40%–57%` intact `cm²/CU` at equal CU on heterogeneous synthetic scrolls), (ii) conservative CT-only void skipping (`1.35×` net at `f = 0.35`), and (iii) canonical `+Z`-preserving Tier-1 screening (dropping the comparator model during Tier-1 screening and evaluating half-overlap/single-reader stride on GPU, reserving dual-model `1.0 vx` verification for flagged top-`K` wraps).
4. **`T9-B` & `T9-D` Morphology + Scan-Energy-Invariant Spatial FDR (`H9B-1..3`, `H9D-1..2`):** Adding strictly non-generative, `µm`-parameterized stroke-width/anisotropy vs. blob/fissure decomposition (`H9B-1`), soft CT macro-tear rim attenuation (`H9B-2`), and multi-character spatial coherence + crop-edge discounting (`H9B-3`) on top of read-only `H8C-2` increased synthetic separation (`min(prose) / max(artifact)`) across 11 realistic phantoms from **`3.11×` (`H8C-2` alone) to `1,060.26×` (`H9B_full_all`)** with `0 B` `P_3d` mutation and `<= 7.21%` voxel-scale drift (`8.640` vs. `9.362 µm`). Pairing `T9-B` with scroll-local unsupervised CT-stratified empirical-null + POT/GPD tail calibration (`fit_scroll_empirical_null`) and 2D FFT autocorrelation `N_eff` deflation (`score_cluster_fdr_qvalues`) collapsed a naive `PHerc0813 W2` edge-blob false positive from **`N_px = 875` (`p_naive = 2.05 × 10^-25`) down to `N_eff = 1.00` (`p_emp = 0.3632`, `q_by_emp = 1.000`, `q_bh_evt = 0.8425`)**, yielding **`0/12` false discoveries** on a `-25 uint8` shifted-null scroll and **`0.0` standardized score drift / `100%` rank invariance** across `±25 uint8` + noise-scaled regimes.

![Figure 1: Round-9A coordinate-free diagnostic synthesis across (A) verified 12-scroll single-band axial coverage (6.41–12.94% of eligible lower-2/3 span, 8.640 vs. 9.362 um radiometric regimes, and First Letters eligibility), (B) T9-A equal-CU scheduling and 35% void-skip throughput gains on PHerc0813 and PHerc0800 profiles, (C) T9-B 5-configuration morphology ablation lifting synthetic separation from 3.11x (H8C-2 alone) to 1,060.26x (full T9-B) across 11 phantoms, and (D) T9-D plus-one empirical resolution floor versus EVT/GPD tail target and shifted-null (±25 uint8) autocorrelation N_eff deflation.](turn9a_operator_diagnostics.png)

---

## 2. Verified Evidence Inventory, Compliance Firewall & Audit Corrections

### 2.1 Workspace Artifact & Verification Status Inventory (`2026-12-19`)

Every claim in this report is strictly partitioned into **(a) Verified Disk Telemetry / Prior GPU Runs**, **(b) Verified CPU Sandbox Synthetic Benchmarks & Unit Tests**, and **(c) `NOT RUN` Real-CT GPU Experiments** requiring the owner's local `RTX 3080` or Colab `G4` Blackwell:

| Evidence Category | Workspace File(s) Inspected | Status (`2026-12-19`) | Scope & Limitations |
|---|---|---|---|
| **Briefs & Anatomy** | `uploads/CO_SCIENTIST_TURN9_BRIEF.md`, `uploads/TURN9_REVIEW.md`, `uploads/SCROLL_ANATOMY.md` | **VERIFIED ON DISK** | Complete task spec, critical review corrections, and upstream CT papyrus physics reference (364 lines). |
| **13-Scroll Radiometric Profile** | `uploads/p4_13scroll_habitat_profile_public.json` | **VERIFIED ON DISK** | All 13 catalog scrolls (`4` at `8.640 µm / 116 keV`; `9` at `9.362 µm / 113 keV`); coordinate-free. |
| **Wave 7B / 8 / 9 Telemetry** | `uploads/p4_wave7b_unread_scout_public.json`, `uploads/p4_wave8_discovery_funnel_public.json`, `uploads/p4_wave9_5scroll_sweep_public.json`, `uploads/phase4_wave8_SUMMARY.md`, `uploads/phase4_wave9_SUMMARY.md`, `uploads/p4_wave9_summary_diagnostics.png` | **VERIFIED ON DISK** | Full public coordinate-free metrics across all 12 unread scrolls; private ribbon PNGs reside off-sandbox in owner's private repo. |
| **Wave-8 32-Cube Neural Scorecard** | `uploads/p4_wave8_neural_tournament_summary.json` | **VERIFIED ON DISK** | Full 5-variant `PHerc1447` (`n=16` cubes) + unseen `PHerc0841` (`n=16` cubes) scorecard, `n=453` sheet `H5B-2`, and `n=8` `PHerc1447` read-only `H8C-2` checks on `RTX PRO 6000 Blackwell` (`94.97 GiB`). |
| **Wave-8/9 Reference Code** | `uploads/turn8_operators.py`, `uploads/run_phase4_wave9_5scroll_sweep.py` | **VERIFIED ON DISK** | Audited `H8C-2` implementation and Wave-9 runner (pinpointing ribbon contact-sheet bug on lines `184–188` & `668`). |
| **Companion Commission 9B** | `Round 9B Co-scientist/Return/Round_9B_Co_Scientist_Hypothesis_Tournament.md` | **VERIFIED ON DISK** | Cross-checked firewall separation and `T9-C`/`T9-E` alignment (`t9e_baseline_hold_fusionv2_k1`). |
| **Turn-9A Module & Pytest Suite** | `Round 9A Co-scientist/Return/turn9a_operators.py`, `Round 9A Co-scientist/Return/test_phase4_turn9a_operators.py` | **VERIFIED ON CPU** | **`19/19` pytest PASSED (`17.38 s`)**; deterministic CPU benchmark logged (`seed=902`, `hardware_check_status = cuda_unavailable_ran_cpu_only`). |
| **Real-CT `.zarr` Volumes & GPU Weights** | Unmounted in sandbox (`PHerc1447`, `PHerc0841`, `PHerc0358`, 12 unread scrolls, `DinoVol`/`FusionV2`/`H7C-3`) | **`NOT RUN` (GPU NEEDED)** | Real-CT false-skip rates, Tier-1 `G4` latencies, real-CT `T9-B` recall/FP, and real-CT `T9-D` empirical nulls remain **OPEN** until executed on `RTX 3080` / `G4`. |

### 2.2 Mandatory Corrections Incorporated from `uploads/TURN9_REVIEW.md`

To ensure zero methodological blind spots or inflated denominators in Wave 10, this report enforces all eight audit corrections from `uploads/TURN9_REVIEW.md`:

1. **Exact Pass-1 Denominators:** Waves 8 and 9 achieved `9/9` scrolls passing `[PROBE-WATCHDOG]` on Pass 1, with **`100/120` (`83.33%`) + `113/150` (`75.33%`) = `213/270` (`78.89%`)** micro-probes fired and `0` Pass-2 fallbacks. Wave 7B (`3` scrolls on local `RTX 3080`) predates Stage-00 `[PROBE-WATCHDOG]` and has no Pass-1 probe denominator.
2. **Exact Single-Band Axial Coverage (`6.41%–12.94%`):** Computing `100 × axial_height_mm / reserved_axial_span_mm` directly from verified telemetry gives **`6.41%`** (`PHerc1545`: `4.19 / 65.41 mm`) to **`12.94%`** (`PHerc0268`: `5.53 / 42.72 mm`), median **`10.00%`**, with tangential arcs **`21.21–37.52 mm`**. This replaces the informal `"5–8%"` wording in the brief and is strictly a 1D axial coverage fraction, **not** total intact sheet area.
3. **Non-Pooled Cross-Wave Models:** Wave 7B top-wrap metrics came from `h7c3_t33_3reader`, Wave 8 from retired `h8c3_t33_calibrator1d_v2`, and Wave 9 from `fusion_v2_b20_3reader`. Cross-wave raw `p99` and `H8C-2` scores are **never pooled**; cross-scroll energy attribution requires rescoring with one frozen model (`fusion_v2_b20_3reader`) under `T9-D`.
4. **`PHerc0841` Repeated-Holdout Hygiene:** Per Dwork et al. (2015, PMID `26250683`, cited in `TURN9_REVIEW.md`), `PHerc0841` (`0.8326` 3D-AUC / `0.7149` AP) has already informed multiple architectural promotions. It remains strictly zero-gradient and zero-tuning, is explicitly labeled **previously reviewed locked comparator**, and any final promotion must also be confirmed on fresh, non-overlapping regions (`PHerc0358` permitted evaluation passage or disjoint never-inspected `PHerc1447` regions).
5. **First Letters Eligibility (`10/12` Remaining):** Per `https://scrollprize.org/winners` (checked `2026-12-19` in `TURN9_REVIEW.md`), **`PHerc0211`** and **`PHerc0358`** have already won First Letters prizes. **`10/12`** sampled scrolls remain eligible—including **all four** Wave-10 priority flat-sheet scrolls (`PHerc0813`, `PHerc0191`, `PHerc0800`, `PHerc1203`) plus `PHerc0268` and `PHerc1545`.
6. **Honest Throughput Ceiling:** Skipping `f = 30–40%` of cubes alone cannot exceed `1/(1-f) = 1.43×–1.67×` even at zero overhead; our `T9-A` planner decomposes `ideal_skip_gain`, `net_skip_gain_after_overhead`, `tier1_additional_gain`, and `total_effective_gain` separately.
7. **Empirical Plus-One Resolution Floor vs. EVT Extrapolation:** With `n = 50–200` exchangeable null patches per stratum, the exact Phipson & Smyth (2010, PMID `21044043`) plus-one empirical `p`-value floor is `1/(n+1) = 0.019608` (`n=50`) to `0.004975` (`n=200`) before multiplicity adjustment—**mathematically incapable** of reaching `q < 1e-4` from empirical ranks alone. `T9-D` strictly separates primary empirical BY-FDR (`alpha = 0.05`) from held-out-validated POT/GPD extreme-tail extrapolation (`q_bh_evt < 1e-4`).
8. **Strict Prize Firewall Separation:** Stage-I 3D Ink Detection inference (Commission 9B) uses fixed weights, identical settings across scrolls, `<= 2.50 mm` independent crops, zero segmentation/meshes, and **zero** `T9-A` planner, `T9-B` unwrapped morphology, or `T9-D` scroll-wide null calibration. `T9-A`, `T9-B`, and `T9-D` belong strictly to the **First Letters discovery / scouting pipeline** and **Progress Prize open-source toolkit**.

### 2.3 Hard Compliance Firewall Checklist

| Firewall Invariant | Enforcement Mechanism in `turn9a_operators.py` & `test_phase4_turn9a_operators.py` | Verified Status |
|---|---|---|
| `0 B` Disallowed Weights (`DINOVOL v3 9.6 um`, `jeff-sub8`, base `Qualzz20/atlas-mini-h`) | Zero references in code; allowed assets only (`atlas-mini-h-allowed`, frozen `DinoVol` step `781000`, `reader-v3`, `T3-2/2b/3`). | **VERIFIED** |
| `0` Reserved Upper-1/3 Axial Voxels | `plan_multiband_axial_sweeps` and `fit_scroll_empirical_null` hard-assert `z_frac_end <= 2/3` (`reserved_upper_third_compliant == True`). | **VERIFIED (`pytest`)** |
| `0` `PHerc0841` Training / Tuning | `PHerc0841` locked comparator only; `0` fitting gradients or threshold searches on `PHerc0841`. | **VERIFIED** |
| `0 B` `P_3d` Mutation | `score_interwrap_decorrelated_prose_v2` verifies SHA-256 pre/post hash (`p3d_bytes_mutated == 0`, `p3d_sha256_preserved == True`). | **VERIFIED (`pytest`)** |
| CT-Only Geometry & Void Gate | `ct_tracking_uses_ink_input = False` enforced on all `T9-A` planning, void gating, and `T9-D` stratum classification outputs. | **VERIFIED (`pytest`)** |
| Zero Generative / Alphabet Priors | `T9-B` uses purely differential geometry (Hessian/Frangi, distance transform, connected-component spatial statistics); zero glyph templates. | **VERIFIED** |
| 100% Coordinate-Free Outputs | `assert_coordinate_free_dict` recursively blocks raw coordinate/origin/center/angle/depth keys across all JSON/dict outputs. | **VERIFIED (`pytest`)** |
| Cross-Platform Windows Py 3.12 + Linux Py 3.14 | `try: import resource except ImportError: resource = None` guard verified cleanly. | **VERIFIED (`pytest`)** |

---

## 3. Verified 12-Scroll Cohort Matrix & Wave-8 Neural Scorecard

### 3.1 Complete 12-Scroll Unread Catalog Matrix (Non-Pooled Across Models)

Computed verbatim from `uploads/p4_13scroll_habitat_profile_public.json`, `uploads/p4_wave7b_unread_scout_public.json`, `uploads/p4_wave8_discovery_funnel_public.json`, and `uploads/p4_wave9_5scroll_sweep_public.json`. Note that **`Cov (%) = 100 × Axial_mm / Span_mm`**, and `First Letters` eligibility reflects the `2026-12-19` `scrollprize.org/winners` registry (`PHerc0211` and `PHerc0358` already won):

| Wave | Scroll | FL Elig. | Voxel (µm) / keV | `body_p50` (uint8) | Lower-2/3 Span (mm) | Swept Arc × Axial (mm) | Axial Cov (%) | Pass-1 Fired | Med Planarity | Wave Model (Wrap) | Zoom `p99` | `H8C-2` Prose | `NCC_2D` | Bridge Frac | Wall (min) |
|:---:|---|:---:|:---:|---:|---:|:---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 7B | **PHerc0125** | Yes | `9.362` / `113` | `103.0` | `64.19` | `21.41 × 4.19` | `6.53%` | n/a | n/a | `H7C-3` (`W14`) | `0.6015` | n/a | n/a | n/a | `38.79` |
| 7B | **PHerc0358** | **Won** | `9.362` / `113` | `104.0` | `46.01` | `21.21 × 4.19` | `9.11%` | n/a | n/a | `H7C-3` (`W0`) | `0.5209` | n/a | n/a | n/a | `43.35` |
| 7B | **PHerc1545** | Yes | `9.362` / `113` | `117.0` | `65.41` | `21.75 × 4.19` | `6.41%` | n/a | n/a | `H7C-3` (`W19`) | `0.6413` | n/a | n/a | n/a | `49.89` |
| 8 | **PHerc0268** | Yes | `8.640` / `116` | `122.0` | `42.72` | `37.46 × 5.53` | `12.94%` | `25/30` (`83.3%`) | `0.6801` | `H8C-3` (`W11`) | `0.5875` | `0.07238` | `0.2261` | `0.0620` | `25.59` |
| 8 | **PHerc0800** | **Yes (P1)** | `8.640` / `116` | `105.0` | `69.98` | `37.07 × 5.53` | `7.90%` | `23/30` (`76.7%`) | `0.7555` | `H8C-3` (`W0`) | `0.7340` | `0.00144` | `0.4215` | `0.0315` | `19.92` |
| 8 | **PHerc1203** | **Yes (P1)** | `9.362` / `113` | `109.0` | `59.22` | `36.15 × 5.99` | `10.11%` | `24/30` (`80.0%`) | `0.7535` | `H8C-3` (`W13`) | `0.7060` | `0.00803` | `0.3369` | `0.0348` | `16.26` |
| 8 | **PHerc0191** | **Yes (P1)** | `9.362` / `113` | `113.0` | `59.22` | `37.52 × 5.99` | `10.11%` | `28/30` (`93.3%`) | `0.7754` | `H8C-3` (`W5`) | `0.6466` | **`0.14565`** | `0.2292` | `0.0779` | `24.26` |
| 9 | **PHerc0211** | **Won** | `9.362` / `113` | `116.0` | `60.59` | `37.12 × 5.99` | `9.89%` | `25/30` (`83.3%`) | `0.7073` | `FusionV2` (`W11`) | `0.5891` | `0.00006` | `0.6118` | `0.0820` | `15.57` |
| 9 | **PHerc0257** | Yes | `9.362` / `113` | `120.0` | `58.90` | `34.96 × 5.99` | `10.17%` | `22/30` (`73.3%`) | `0.6514` | `FusionV2` (`W1`) | `0.5697` | `0.03438` | `0.2082` | `0.0686` | `14.33` |
| 9 | **PHerc0813** | **Yes (P1)** | `9.362` / `113` | `105.0` | `53.04` | `37.51 × 5.99` | `11.29%` | `26/30` (`86.7%`) | **`0.7865`** | `FusionV2` (`W2`) | **`0.7303`** | **`0.12229`** | **`0.1496`** | **`0.0172`** | `13.82` |
| 9 | **PHerc0826** | Yes | `9.362` / `113` | `94.0` | `52.80` | `30.54 × 5.99` | `11.34%` | `24/30` (`80.0%`) | `0.7283` | `FusionV2` (`W0`) | `0.5968` | `0.00113` | `0.3235` | `0.0957` | `10.82` |
| 9 | **PHerc1218** | Yes | `8.640` / `116` | `128.0` | `66.95` | `35.73 × 5.53` | `8.26%` | `16/30` (`53.3%`) | `0.6236` | `FusionV2` (`W18`) | `0.4934` | `0.00093` | `0.4803` | `0.0722` | `22.60` |

*Totals:* Wave 8 (`4` scrolls, `G4`, `86.26 min`, `18.27 CU`, `100/120` Pass-1 fired) + Wave 9 (`5` scrolls, `G4`, `77.44 min`, `18.55 CU`, `113/150` Pass-1 fired, mean `15.43 min/scroll`, **`3.71 CU/scroll`**) = **`213/270` (`78.89%`)** Pass-1 probes fired, `0` Pass-2 fallbacks, `0 B` `p3d` mutation. Note the `34 uint8` scan-energy spread in `body_p50` (`94.0` on `PHerc0826` vs. `128.0` on `PHerc1218`) and exact collinearity between voxel size and beam energy (`8.640 µm ↔ 116 keV`; `9.362 µm ↔ 113 keV`).

### 3.2 Wave-8 32-Cube Zero-Leakage Neural Scorecard (`p4_wave8_neural_tournament_summary.json`)

Executed on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`, `2,161.49 s`, anti-leakage audit: `23` train segments, `0` quarantined scroll voxels, `0` reserved upper-1/3 voxels, `301 px` `PHerc1447` embargo excluding `122,214` pixels, `0` `PHerc0841` train pixels):

| Variant | `PHerc1447` 3D-AUC (`n=16`) | `PHerc1447` AP | Unseen `PHerc0841` 3D-AUC (`n=16`) | Unseen `PHerc0841` AP | `PHerc0841` Sheet `H5B-2` (`6+ / 198-`) | `PHerc0841` Neg-Sheet `p99` | `PHerc0841` Adap. Air Spill | `PHerc1447` `nbr_bleed` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`fusion_v2_b20_3reader`** | **`0.7819`** | **`0.5908`** | **`0.8326`** | **`0.7149`** | **`0.6288`** | `0.5220` | `0.0089` | `0.1459` | **Undefeated Champ** |
| **`h7c3_t33_3reader`** | `0.7364` | `0.5337` | `0.8078` | `0.6896` | `0.6212` | **`0.4493`** | **`0.0078`** | **`0.0912`** | Active Comparator |
| `h8c3_t33_calibrator1d_v2` | `0.6836` | `0.4249` | `0.7486` | `0.5864` | `0.5758` | `0.8304` | `0.0102` | `0.1521` | **Retired** (noise amp) |
| `h8b3_hybrid_3d` | `0.6791` | `0.4204` | `0.7429` | `0.5857` | — | — | `0.0103` | `0.1605` | **Retired** |
| `h8b3_so3_direct_3d` | `0.4245` | `0.1936` | `0.3837` | `0.1893` | — | — | `0.1949` | `0.8036` | **Retired** (`CompassRoPE` break) |

*Critical Diagnostic Discovery in `h8c2_real_scroll_readonly_checks` (`n=8` `PHerc1447` GT cubes):* On all `8/8` isolated `256^3` (`~2.21 mm` tall) `PHerc1447` GT cubes, `H8C-2` returned **`prose_score = 0.0`** (`bridge_frac = 0.4706`, `ncc_2d_max = 0.1931–0.5258`, `p3d_bytes_mutated = 0`). **Implication for `T9-A` & `T9-B`:** A single `2.21 mm` cube cannot span the `>= 5.5 mm` multi-line axial pitch required by `H8C-2`; multi-line prose scoring (`T9-B`) **must** operate strictly on stitched ribbon bands (`axial_height >= 5.5 mm`), never on single isolated `256^3` cubes!

### 3.3 Wave-9 Script Regression Audit (`uploads/run_phase4_wave9_5scroll_sweep.py`)

Direct inspection of `uploads/run_phase4_wave9_5scroll_sweep.py` resolved both minor Wave-9 ribbon visual QA quirks:
- **Stale `"WAVE-8"` Banner Reuse:** Lines `184–188` import `_render_private_wave8_contact_sheet` from `run_phase4_wave8_discovery_funnel`, and line `668` calls it directly for `private_wave9_ribbon_{scroll}.png` (whereas the 1.0 vx zoom helper on line `138` was updated to `"WAVE-9"`).
- **Flat-Zero Comparator Axial Curves (`PHerc0826 W1–W3`):** Line `670` passes `t7c_ctrl=t7c_h7c3` into the reused renderer without verifying non-trivial wrap-curve norm agreement against the underlying 2D unwrapped probability tensor. Our new `validate_ribbon_diagnostics(...)` operator in `turn9a_operators.py` enforces exact wave-label provenance (`expected_wave_tag`), non-zero tensor-to-curve norm agreement (`< 1e-6` mismatch allowed when tensor `max > 1e-3`), and zero forbidden coordinate keys before any contact sheet is written.

---

## 4. Challenge `T9-A`: Multi-Band Axial Coverage Planner & CT-Only Void-Skip Screening (`H9A-1..3`)

### 4.1 Grounding in `SCROLL_ANATOMY.md` & Greek Column Geometry

`SCROLL_ANATOMY.md` establishes three physical constraints that govern safe coverage acceleration:
- **Missing Material & Delamination (lines 169–185, 237–244):** Delamination splits a single winding internally while missing material destroys papyrus completely; wide dark gaps occupy `~30–40%` of tangential ribbon cubes on damaged scrolls (`PHerc0211`, `PHerc0257`, `PHerc0826`, `PHerc1218`), wasting GPU FLOPs unless pre-filtered.
- **No Universal CT Intensity (lines 279–282, 295–300):** CT intensity depends on beam energy (`113` vs. `116 keV`), phase effects, and reconstruction; neither a bright nor a dark threshold alone identifies papyrus vs. air across scrolls. Therefore, `gate_cube_for_ink_inference(...)` must use **self-normalized local contrast, structure-tensor laminar planarity, and axial fiber-sheet continuity**—never a hardcoded raw `uint8` intensity cutoff!
- **Partial Survival & Faint Parenchyma (lines 178–179, 272–277):** A sheet can remain writable alongside partial delamination or faint parenchyma. Thus the void gate uses a **3-way decision (`KEEP`, `UNCERTAIN_PASS_THROUGH`, `SKIP`)** where ambiguous/partially delaminated cubes default to `should_infer = True`, paired with a deterministic **5% audit sample** of skipped cubes to verify empirical false-skip rates on real CT.

### 4.2 Formal Hypotheses (`H9A-1..3`)

- **`H9A-1` (CT-Only Adaptive Multi-Band Axial Scheduler — `plan_multiband_axial_sweeps`):**
  - *Mechanism:* Partition each scroll's strictly eligible lower-2/3 axial span (`z_frac ∈ [0, 2/3]`, `reserved_upper_third_compliant == True`) into non-overlapping axial bands of height `H_band = 5.53 mm` (`8.640 µm`) or `5.99 mm` (`9.362 µm`)—preserving `>= 2` text lines at `2–4 mm` Greek line pitch so `H8C-2`/`T9-B` remain well-conditioned. Score candidate axial windows strictly from low-resolution CT intactness profiles (`Level-2`/`Level-4` parenchyma continuity, weave, void fraction; `ct_tracking_uses_ink_input = False`) via greedy non-overlapping selection (`mode="adaptive"`) vs. uniform spacing (`mode="fixed"`).
  - *Column-Intersection Model (Transparent Assumptions, Never a Guarantee):* Using classical Herculaneum literary roll priors (`column_height = 55 mm`, `surviving_patch_height = 18 mm`, `column_width = 55 mm`, `intercolumnium = 15 mm`, `line_pitch = 3.2 mm`, `written_axial_fraction = 0.70`, `circumference = 140 mm`), `plan_multiband_axial_sweeps` reports `prob_hit_multilines_estimate` with `is_guarantee = False` and exposes all `spacing_assumptions`.
  - *Why Adaptive Beats Fixed at Equal CU:* When intact papyrus clusters in preserved axial zones separated by crushed/pulverized breaks, adaptive selection concentrates the same CU budget onto intact sheets rather than pulverized bands.

- **`H9A-2` (Conservative CT-Only Pre-Inference Void Gate — `gate_cube_for_ink_inference`):**
  - *Mechanism:* Resample each `256^3` CT crop to canonical **`37.448 µm/vx`** (`~64^3` grid—making all geometric kernels invariant between `8.640` and `9.362 µm`!). Reject **only** clear non-writable volumes: (1) `empty_air_void` (`dyn_range < 12` and `p95 < 25` or `macro_void_frac >= 0.90`), (2) `uniform_casing` (`dyn_range < 12` constant solid/resin block), (3) `crushed_isotropic_slush` (`laminar_planarity < 0.25` AND `sheet_continuity < 0.22` AND `axial_corr < 0.15`), or (4) `high_void_low_parenchyma` (`intact_parenchyma_frac < 0.10` AND `macro_void_frac > 0.78`). Cubes in the border zone (`0.10 <= intact_parenchyma_frac < 0.18` or `0.50 <= macro_void_frac < 0.78`) return `UNCERTAIN_PASS_THROUGH` (`should_infer = True`), preserving faint or partially delaminated writable sheets.
  - *Throughput Accounting:* Explicitly separates ideal void-skip ceiling `G_ideal = 1 / (1 - f)` from realistic net gain `G_net = (1 - overhead) / (1 - f)` (accounting for `12%` Zarr chunk I/O, gating, and `5%` audit pass-through).

- **`H9A-3` (Canonical `+Z`-Preserving Two-Tier Screening Without `SO(3)` Failure):**
  - *Mechanism:* Wave-8 `H8B-3` proved rotating CT volumes before frozen `DinoVol` (`CompassRoPE`) destroys generalization (`0.3837` 3D-AUC on `PHerc0841`). Therefore Tier-1 screening **strictly preserves canonical `+Z` orientation** and gains speed solely through:
    1. **Single-model Tier-1 (`fusion_v2_b20_3reader` alone, deferring `h7c3_t33_3reader` to top-`K` zoomed wraps):** Wave-9 telemetry ran both models across all `42` cubes; deferring `H7C-3` cuts dual-model inference overhead by an estimated **`~1.4–1.6×`** (pending GPU confirmation) with **`0.000` AUC loss** on the primary champion!
    2. **Canonical Half-Overlap / Strided `256^3` Tiling (`Tier-1` -> `Tier-2` escalation):** Evaluating reduced tile overlap (`1.5–2.0×` fewer cubes) or `T3-3`/single-reader fast head (`0.558–0.752 s/cube` marginal latency on `G4`) ONLY if it passes the hard GPU gate on `PHerc0841` (`>= 0.80` 3D-AUC or `<= 0.02` AUC drop, and `>= 0.90` top-20% inked-cube recall).
    3. **Compounded Throughput Equation:** `G_total = G_adaptive_intactness (1.40–1.57×) × G_net_void_skip (1.35× at f=0.35) × G_tier1_single_model_stride (1.5–2.5×) ≈ 2.8–5.3×` intact `cm²/CU` (reaching `5–8×` only if GPU-measured Tier-1 striding passes the `>= 0.90` recall gate).

### 4.3 Verified CPU Synthetic Results (`turn9a_cpu_verification.json`, Seed `902`)

#### Table 4.3A: Equal-CU Multi-Band Axial Scheduling (`PHerc0813` `9.362 µm` & `PHerc0800` `8.640 µm`)

| Scroll | Schedule Variant | Mode | Bands (`n`) | Budget / Alloc. (CU) | Axial Cov (%) | Mean Band Intactness | Expected Unique Intact (`cm²`) | Intact `cm² / CU` | Net Skip Gain | `P(hit >=2 lines)` Est.* | Upper-1/3 Safe |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **PHerc0813** (`53.04 mm`) | Single-Band Baseline | `fixed` | `1` | `3.71 / 3.71` | `11.29%` | `0.8431` | `22.42` | `6.04` | `1.000×` | `0.2567` | Yes |
| **PHerc0813** (`53.04 mm`) | Fixed 4-Band Equal-CU | `fixed` | `4` | `14.84 / 14.84` | `45.17%` | `0.4855` | `51.64` | `3.48` | `1.000×` | `0.2977` | Yes |
| **PHerc0813** (`53.04 mm`) | Adaptive 4-Band (`f=0`) | `adaptive` | `4` | `14.84 / 14.84` | `45.17%` | `0.7604` | `80.90` | **`5.45` (`+56.6%`)** | `1.000×` | `0.5464` | Yes |
| **PHerc0813** (`53.04 mm`) | Adaptive 5-Band (`f=0.35`, `12%` ovh) | `adaptive` | `5` | `14.84 / 13.70` | **`56.47%`** | `0.7059` | **`93.87`** | **`6.85`** | `1.354×` (`1.539×` ideal) | **`0.5912`** | Yes |
| **PHerc0800** (`69.98 mm`) | Single-Band Baseline | `fixed` | `1` | `3.71 / 3.71` | `7.90%` | `0.5500` | `13.50` | `3.64` | `1.000×` | `0.1097` | Yes |
| **PHerc0800** (`69.98 mm`) | Fixed 4-Band Equal-CU | `fixed` | `4` | `14.84 / 14.84` | `31.61%` | `0.5500` | `54.02` | `3.64` | `1.000×` | `0.2406` | Yes |
| **PHerc0800** (`69.98 mm`) | Adaptive 4-Band (`f=0`) | `adaptive` | `4` | `14.84 / 14.84` | `31.61%` | `0.7695` | `75.58` | **`5.09` (`+39.9%`)** | `1.000×` | `0.3822` | Yes |
| **PHerc0800** (`69.98 mm`) | Adaptive 5-Band (`f=0.35`, `12%` ovh) | `adaptive` | `5` | `14.84 / 13.70` | **`39.51%`** | `0.7426` | **`91.16`** | **`6.65`** | `1.354×` (`1.539×` ideal) | **`0.3923`** | Yes |

*\*`prob_hit_multilines_estimate` is a geometric analytical estimate (`is_guarantee = False`), not a physical probability guarantee. All bands verified `non_overlapping = True` and `z_frac_end <= 0.666667`.*

#### Table 4.3B: CT-Only Pre-Inference Void Gate Across 7 Synthetic Phantoms (`9.362 µm`, CPU)

| Synthetic Cube Phantom | Ground Truth Writability | Gate Decision | `should_infer` | Skip Reason | Intact Paren. Frac | Macro Void Frac | Sheet Continuity | Laminar Planarity | CPU Runtime (ms) |
|---|---|---|:---:|---|---:|---:|---:|---:|---:|
| `intact_multiwrap` | Writable | **`KEEP`** | `True` | `none` | `0.5353` | `0.0000` | `0.9132` | `0.8423` | `17.71` |
| `faint_low_contrast_writable` | Writable | **`KEEP`** | `True` | `none` | `0.2503` | `0.0000` | `0.9714` | `0.9483` | `10.84` |
| `partial_delam_writable` | Writable (partial) | **`UNCERTAIN_PASS_THROUGH`** | `True` | `none` | `0.1395` | `0.6250` | `0.8465` | `0.7209` | `10.07` |
| `empty_air_void` | Non-writable | **`SKIP`** | `False` | `empty_air_void` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `1.49` |
| `uniform_casing` | Non-writable | **`SKIP`** | `False` | `uniform_casing` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `1.21` |
| `macro_void_dominated` | Non-writable | **`SKIP`** | `False` | `empty_air_void` | `0.0000` | `1.0000` | `0.0000` | `0.0000` | `1.16` |
| `crushed_isotropic_slush` | Non-writable | **`SKIP`** | `False` | `crushed_isotropic_slush` | `0.7239` | `0.0000` | `0.0690` | `0.1255` | `11.10` |

*Verdict (`T9-A`):* **`0/3` false skips** on writable phantoms (including faint low-contrast and `62.5%` partially delaminated sheets) and **`4/4` true skips** on non-writable voids/slush in `1.16–17.71 ms` on CPU (`< 2 ms` expected on GPU). Real-CT false-skip rate on labeled `PHerc1447` (`n=16` cubes) and `PHerc0841` (`n=16` cubes) is **`NOT RUN`** and is gated at **`<= 0%` false skips on inked cubes** before deployment.

---

## 5. Challenge `T9-B`: Non-Generative Morphology Veto (`score_interwrap_decorrelated_prose_v2`, `H9B-1..3`)

### 5.1 Failure Diagnosis & `SCROLL_ANATOMY.md` Physics

Wave 8+9 visual QA proved `H8C-2` (`NCC_2D` + `bridge_frac`) cleanly suppresses multi-wrap fold/seam echoes (`NCC >= 0.32 -> H8C-2 <= 0.008`), but **three single-wrap non-echo failure modes** escaped:
1. **`PHerc0813 W2` (`H8C-2 = 0.12229`, `NCC = 0.1496`, `br = 0.0172`):** A single bright `~1.0 mm` circular/amorphous inclusion (`SCROLL_ANATOMY.md` lines `245–247`, foreign mineral/debris) located right at the upper crop edge immediately above a horizontal tear lip.
2. **`PHerc0191 W5/W6` (`H8C-2 = 0.14565 / 0.07828`, `NCC = 0.2292`):** A detached diagonal strip / diffuse density blotch lacking `0.06–0.20 mm` stroke geometry or multi-character population coherence.
3. **`PHerc0826 W0` / `PHerc0268 W11` (`H8C-2 = 0.00113 / 0.07238`):** Long 1D straight fissure/tear rims amplified by X-ray phase-contrast edge halos (`SCROLL_ANATOMY.md` lines `284–293`).

Crucially, `SCROLL_ANATOMY.md` (lines `330–337`) warns that carbon ink may appear as raised texture, **crackled/fragmented strokes**, or subtle contrast changes without a universal CT intensity. Therefore, `score_interwrap_decorrelated_prose_v2(...)` operates on a canonical **`40.0 µm/px`** physical grid (guaranteeing scale invariance across `8.640` and `9.362 µm` scans!), uses **zero alphabet templates or generative priors**, preserves **`p3d_bytes_mutated == 0 B` (SHA-256 verified)**, and combines `H8C-2` multiplicatively with three interpretable physical sub-operators:

$$S_{\text{v2}} = S_{\text{H8C-2}} \cdot M_{\text{H9B-1}}(\text{stroke vs. blob/fissure}) \cdot M_{\text{H9B-2}}(\text{soft CT tear-rim}) \cdot M_{\text{H9B-3}}(\text{population + crop-edge})$$

### 5.2 Formal Sub-Operators (`H9B-1..3`)

- **`H9B-1` (Scale-Invariant Stroke-Width, Compactness & Multi-Orientation Variance):**
  - Evaluates multi-scale 2D Hessian/Frangi ridge response across physical stroke half-widths `sigma ∈ [35, 110] µm` (`0.07–0.22 mm` full stroke width), Euclidean distance-transform local half-thickness `r_loc` (penalizing thick filled blobs `2·r_loc > 0.35 mm` and diffuse low-gradient blotches), isoperimetric compactness `4πA / P^2` (penalizing solid circles like `PHerc0813 W2`), and **orientation-tensor entropy / directional diversity** across active stroke pixels (distinguishing multi-orientation curved/looped Greek strokes from a single straight 1D fissure line like `PHerc0826 W0`). Fragmented/crackled strokes retain high stroke-width and multi-orientation scores without requiring continuous closed loops.
- **`H9B-2` (Soft CT Macro-Tear Rim & Phase-Halo Distance Attenuation):**
  - Identifies **macro-voids / tears strictly larger than `A_min = 0.15 mm²`** (`~1,700–2,000 vx` at `9 µm`), explicitly ignoring `1–3 vx` papyrus pores and crackle micro-fissures so interior crackled ink receives **zero** attenuation! Computes the Euclidean distance `d_edge` (`µm`) to the nearest macro-tear boundary and applies a smooth ramp `w_tear(d) = 0.15 + 0.85 · (1 - exp(-(d / 75 µm)^2))` (never hard-clipping genuine ink near a tear to zero, while attenuating phase-halo streaks sitting squarely on `d < 40 µm` rims).
- **`H9B-3` (Multi-Character Population Coherence & Crop-Edge Truncation Discount):**
  - Counts spatially separated, stroke-scale connected components (`>= K_min = 4` distinct components spanning `>= 2.0 mm` with `0.3–1.2 mm` inter-component pitch) rather than matching letter shapes. Applies a **crop-edge truncation discount** whenever `> 40%` of a single isolated component's probability mass touches the outer `0.35 mm` crop border (directly neutralizing truncated edge inclusions like `PHerc0813 W2` while preserving multi-line prose rows that merely pass near a crop edge).
  - Routes each wrap into a 3-lane human QA queue (`PRIORITY_PROSE`, `UNCERTAIN_BLINDED_REVIEW`, `LOW_PRIORITY_ARTIFACT`) so border-case anomalies near tears stay auditable without polluting top prose ranks.

### 5.3 Verified 5-Configuration × 11-Phantom Ablation & Scale Invariance (`turn9a_cpu_verification.json`)

#### Table 5.3A: Component Ablation Across All 11 Synthetic Phantoms (`9.362 µm`, `0 B` `p3d` Mutation)

| Phantom Scenario | Class | `H8C-2` Alone | `+ H9B-1` (Stroke/Blob) | `+ H9B-2` (Tear Rim) | `+ H9B-3` (Pop/Edge) | **Full `T9-B` (`H9B-1..3`)** | Full Review Lane |
|---|---|---:|---:|---:|---:|---:|---|
| `prose_clean_multiline` | Pos Prose | `1.00000` | `0.93285` | `1.00000` | `1.00000` | **`0.93285`** | `PRIORITY_PROSE` |
| `prose_fragmented_crackled` | Pos Prose | `1.00000` | `0.98212` | `1.00000` | `1.00000` | **`0.98212`** | `PRIORITY_PROSE` |
| `prose_near_tear` | Pos Prose | `1.00000` | `0.94314` | `0.99998` | `1.00000` | **`0.94313`** | `PRIORITY_PROSE` |
| `prose_near_fold` | Pos Prose | `0.92811` | `0.93086` | `0.92811` | `0.92811` | **`0.93086`** | `PRIORITY_PROSE` |
| `prose_near_crop_edge` | Pos Prose | `0.90026` | `0.85035` | `0.90026` | `0.90026` | **`0.85035`** | `PRIORITY_PROSE` |
| `mixed_ink_plus_artifact` | Pos Mixed | `0.89337` | `0.84291` | `0.89337` | `0.89337` | **`0.84291`** | `PRIORITY_PROSE` |
| `artifact_clean_blank` | Neg Art. | `0.00000` | `0.00000` | `0.00000` | `0.00000` | **`0.00000`** | `LOW_PRIORITY_ARTIFACT` |
| `artifact_pherc0813_w2_edge_blob` | Neg Art. | `0.26860` | `0.00741` | `0.24687` | `0.02686` | **`0.00068`** | `UNCERTAIN_BLINDED_REVIEW` |
| `artifact_pherc0826_w0_fissure_rim` | Neg Art. | `0.26440` | `0.00529` | `0.16272` | `0.02644` | **`0.00033`** | `UNCERTAIN_BLINDED_REVIEW` |
| `artifact_pherc0191_w6_diffuse_blotch` | Neg Art. | `0.28750` | `0.00795` | `0.28750` | `0.02875` | **`0.00080`** | `LOW_PRIORITY_ARTIFACT` |
| `artifact_pherc1545_crosswrap_echo` | Neg Art. | `0.000002` | `0.00000` | `0.000002` | `0.00000` | **`0.00000`** | `LOW_PRIORITY_ARTIFACT` |
| **Summary: `pos_min / neg_max`** | **Ratio** | **`3.107×`** | **`105.999×`** | **`3.107×`** | **`31.074×`** | **`1,060.262×`** | **`100%` Sep., `0 B` Mutated** |

#### Table 5.3B: Physical Voxel-Scale Invariance (`9.362 µm` vs. `8.640 µm`)

| Phantom | Score at `9.362 µm` | Score at `8.640 µm` | Absolute Diff | Relative Diff (%) | Gate (`<= 10%`) |
|---|---:|---:|---:|---:|:---:|
| `prose_clean_multiline` | `0.932852` | `0.946494` | `0.013642` | `1.44%` | **PASS** |
| `mixed_ink_plus_artifact` | `0.842908` | `0.908370` | `0.065462` | `7.21%` | **PASS** |
| `artifact_pherc0813_w2_edge_blob` | `0.000677` | `0.000677` | `0.000000` | `0.00%` | **PASS** |

*Real-CT Qualification Note:* While synthetic separation rises `341×` over `H8C-2` alone (`3.11× -> 1,060.26×`) and fragmented/crackled prose retains `0.9821`, **real-CT validation on stitched `>= 5.5 mm` `PHerc1447` GT ribbons and Wave-9 private ribbons (`PHerc0813 W2`, `PHerc0191 W5/W6`, `PHerc0826 W0`) is `NOT RUN`**. On real CT, `T9-B` must pass `>= 95%` inked-ribbon recall and veto `PHerc0813 W2` & `PHerc0191 W5/W6` below `0.01` before replacing `H8C-2` in production.

---

## 6. Challenge `T9-C`: Post-Wave-8 Neural Discipline — Honest `HOLD TRAINING` Verdict (`H9C-1..3`)

### 6.1 Explicit Engineering Verdict: **DO NOT RETRAIN BEFORE STAGE-0 + WAVE-10 PILOT**

Spending `20–40 CU` on new neural training before running Stage-0 blind recovery and a `T9-A + T9-B` multi-band pilot has **negative expected ROI** for three verified empirical reasons:
1. **Both Wave-8 Neural Attempts Regressed Hard on Unseen `PHerc0841`:**
   - `H8B-3` (`SO(3)` Direct 3D) violated frozen `DinoVol`'s axial `CompassRoPE` prior (`PHerc0841` 3D-AUC = `0.3837`, `PHerc1447` `nbr_bleed = 0.8036`).
   - `H8C-3` (`Calibrator1Dv2`) conditioned a `1×1` ray head on raw `uint8` CT profiles; despite `0.0` neighbor gradient and `<= 2e-6` affine invariance on `PHerc1447`, `PHerc0841`'s blank-sheet `neg_sheet_p99` exploded from `0.5220` to **`0.8304`**, slashing unseen `PHerc0841` 3D-AUC by `-0.0840` (`0.7486`) and AP by `-0.1285` (`0.5864`).
2. **Coverage & Ranking—Not 3D Backbone AUC—Dominated the `0/12` Wave 7B–9 Outcome:** Sampling only `6.41%–12.94%` of each scroll's eligible axial height means an `0.8326` AUC detector and an `0.85` AUC detector both return `0` letters whenever the single ribbon misses intact writing or ranks a `1 mm` inclusion above real faint strokes.
3. **Alignment with Commission 9B (`t9e_baseline_hold_fusionv2_k1`):** Commission 9B independently concluded that **`fusion_v2_b20_3reader` (`k=1` canonical)** must remain the frozen 3D Ink Detection Prize baseline unless real-CT blinded paired renders on `PHerc1447` + `PHerc0841` pass strict readability and sheet-localization gates.

### 6.2 Structured Evaluation of Canonical-Orientation Follow-On Options (`H9C-1..3`)

| Hypothesis | Option | CU Cost | Scope & Ownership | Recommendation | Hard Promotion / Kill Gate |
|---|---|---:|---|---|---|
| **`H9C-1`** | **0-CU Frozen Rank / Log-Odds Fusion** (`fuse_frozen_rank_logodds`: `fusion_v2_b20_3reader` + `h7c3_t33_3reader`, exploiting `H7C-3`'s lower `neg_sheet_p99 = 0.4493` vs. `0.5220`) | **`0 CU`** (cached 32-cube logits on local `RTX 3080`) | **Commission 9B owns** 3D-prize fusion promotion; 9A provides compatible helper aligned with `t9e_candidate_soft_and_poe_w070_b030` (`w_a=0.70, beta=0.30`). | **TEST FIRST (`0 CU`)** on disjoint `PHerc1447` dev cubes; verify once on locked `PHerc0841`. | Promote **only if** `PHerc0841` `3D-AUC >= 0.835`, `AP >= 0.720`, `neg_sheet_p99 <= 0.45` at **matched ink recall** (never uniform shrinkage!), and `Delta nbr_bleed <= +0.005`. |
| **`H9C-2`** | **Intact-Body Quantile Normalization (`p5–p95` inside parenchyma)** before adapter | `~8–15 CU` | Strictly **deferred**; fixes `H8C-3`'s raw `uint8` `body_p50` sensitivity (`94–128`). | **HOLD** until Stage-0 + `T9-D` show scan-energy transfer still limits sensitivity on `8.640` vs. `9.362 µm` scrolls. | Kill immediately if `PHerc0841` `3D-AUC < 0.835`, `AP < 0.720`, or `neg_sheet_p99 > 0.45`. |
| **`H9C-3`** | **Hard-Negative Fine-Tuning of `T3-3` Head (`277,974` params, `< 15 min` `G4`)** on verified ink-free tear-lip/blob crops (non-upper-1/3, non-`PHerc0841`) | `~5–10 CU` | Strictly **deferred**; conditional only if `T9-B` post-filter fails to suppress real-CT inclusions/tear-lips without hurting recall. | **HOLD** until Wave-10 pilot proves post-hoc `T9-B` cannot separate real inclusions from ink. | Must satisfy `PHerc0841` `3D-AUC >= 0.835`, `AP >= 0.720`, `neg_sheet_p99 <= 0.45`, and zero stroke-fragmentation regression on blinded renders. |
| **Tier-1 Fast Screening (`H9A-3`)** | Single-model canonical `fusion_v2_b20_3reader` (`H7C-3` deferred) + optional strided tiling | `~1–2 CU` benchmark | First Letters discovery screening only (outside 3D Prize inference). | **BENCHMARK IN STAGE-1 PILOT** | Promote **only if** `>= 3×` wall-time speedup per `cm²` at `<= 0.02` `PHerc0841` `3D-AUC` loss (`>= 0.8126`) AND `>= 0.90` top-20% inked-cube recall. |

*Verified CPU Sanity Check (`fuse_frozen_rank_logodds`, `turn9a_cpu_verification.json`):* On synthetic paired maps with rogue single-model spikes (`spearman_a_b = 0.2122`), `soft_and_poe` (`w_a = 0.70, beta = 0.30`) suppressed rogue-spike `p99` from `0.9048` (`model_a`) and `0.8673` (`model_b`) to **`0.8249`** (versus `0.9819` under unweighted `rank_avg`, confirming naive rank averaging does not suppress single-model rogue spikes!). Real-CT paired 32-cube execution remains **`NOT RUN`**.

---

## 7. Challenge `T9-D`: Scroll-Local Empirical-Null / EVT Significance & Spatial Cluster FDR (`H9D-1..2`)

### 7.1 Why Raw `p99` and Naive Pixel `p`-Values Fail Across Scrolls

Across Wave 8+9, raw `p99` reached `0.4934–0.7340` on **every** unread scroll despite `0/9` letters because parenchyma radiometry shifts by `34 uint8` across scans (`body_p50 = 94.0` on `PHerc0826` to `128.0` on `PHerc1218`) and X-ray phase contrast varies between `113 keV / 9.362 µm` and `116 keV / 8.640 µm`. Worse, treating correlated 2D unwrapped pixels inside a single `~1.0 mm` inclusion (`PHerc0813 W2`) as independent samples produces catastrophic false significance (`N_px = 875` pixels yielding `p_naive = 2.05 × 10^-25`!).

### 7.2 Dual-Layer Statistical Architecture (`H9D-1..2`)

To honor both `CO_SCIENTIST_TURN9_BRIEF.md` (`fit_scroll_empirical_null` + `score_cluster_fdr_qvalues` targeting scan-energy-invariant `FDR < 1e-4`) and `uploads/TURN9_REVIEW.md` (strictly refusing to misrepresent extrapolated tails as exact empirical ranks), `turn9a_operators.py` implements an auditable **dual-layer calibration framework**:

- **`H9D-1` (Unsupervised Lower-2/3 CT-Stratified Empirical Null & Validated POT/GPD Tail — `fit_scroll_empirical_null`):**
  1. **Unsupervised CT-Only Stratification (`classify_unsupervised_ct_stratum`):** Assigns every non-overlapping lower-2/3 (`z_frac <= 2/3`) background patch (`n = 50–200` patches/stratum, zero ink labels, zero `PHerc0841` tuning) strictly from CT geometry into three physical nuisance strata:
     - `tear_rim`: patches within `<= 120 µm` of a macro-void (`A >= 0.15 mm²`) or high void fraction.
     - `fold_crest`: intact patches with high local surface curvature (`fold_curvature >= 0.15` / low planarity).
     - `weave`: flat, intact interior papyrus weave (`default` stratum).
  2. **Affine-Invariant Per-Stratum Standardization (`float64` precision):** For each stratum $s$, computes full `float64` median $m_s$ and robust scale $\hat{\sigma}_s = \max(1.4826\cdot \mathrm{MAD}_s,\ \mathrm{IQR}_s/1.349,\ 10^{-6})$, defining $z_{\text{std}}(x) = (x - m_s)/\hat{\sigma}_s$. Any global affine scan-energy baseline shift $x' = a x + b$ ($a > 0$) leaves $z_{\text{std}}$ **bit-exact invariant** (`0.0` drift)!
  3. **Exact Empirical Plus-One Floor (`calibrate_empirical_null_ranks`):** Primary conservative `p`-value $p_{\text{emp}} = (1 + k)/(n + 1)$ (Phipson & Smyth, 2010), paired with **Benjamini-Yekutieli (`BY`)** arbitrary-dependence FDR control (`alpha = 0.05`) by default (explicitly flagging `insufficient_calibration = True` whenever $n$ is too small for the requested target $q$).
  4. **Validated POT/GPD Tail Extrapolation (`fit_tail_extrapolation_diagnostic` + `fit_scroll_empirical_null`):** Fits a Generalized Pareto Distribution (GPD) to standardized exceedances above threshold $u_s$ (`q = 0.80` default) with threshold stability sweeps (`q ∈ {0.75, 0.80, 0.85, 0.90}`), held-out KS goodness-of-fit (`p_KS >= 0.05`), exceedance-rate consistency, and bootstrap `95%` upper confidence bounds (`p_evt_ci_high`). Extreme tail probabilities (`q_bh_evt <= 1e-4`) are **only** emitted when GPD validation passes (`evt_extrapolation_validated == True`); otherwise the operator falls back conservatively to exact `p_emp`.

- **`H9D-2` (2D FFT Spatial Autocorrelation `N_eff` Deflation & Cluster FDR — `score_cluster_fdr_qvalues`):**
  - Estimates the local 2D spatial autocorrelation lengths $(\ell_z, \ell_s)$ in physical `mm` via 2D FFT autocorrelation (`estimate_spatial_autocorrelation_neff`), yielding the effective correlation area $A_{\text{corr}} = \pi \ell_z \ell_s$ and conservative effective degrees of freedom:
    $$N_{\text{eff}} = \max\!\left(1.0,\ \min\!\left(\frac{A_{\text{cluster}}}{A_{\text{corr}}},\ N_{\text{components}}\right)\right)$$
  - A single compact `~1.0 mm` edge blob (`PHerc0813 W2`, `N_px = 875`, `N_components = 1`) has `A_cluster < A_corr` and collapses strictly to **`N_eff = 1.00`**—eliminating inflated multi-pixel significance—whereas a genuine multi-character prose cluster (`21` separated stroke components across `4.87 mm²`) retains **`N_eff = 7.59`** independent spatial degrees of freedom!

### 7.3 Verified CPU Shifted-Null (`±25 uint8`) & Autocorrelation Benchmarks (`turn9a_cpu_verification.json`)

#### Table 7.3A: Empirical Plus-One Floor Audit (`n=50` vs. `n=200` Patches/Stratum, `M=4` Hypotheses)

| Calibration Config | `n` / Stratum | `p_min = 1/(n+1)` | Harmonic `c(M)` | Min Single-Hit `q_BY` | Target `q` Attainable? | `insufficient_calibration` | Rejected (`alpha=0.05`) |
|---|---:|---:|---:|---:|:---:|:---:|---|
| `empirical_n50_req_q1e4` | `50` | `0.019608` | `2.0833` | `0.163399` | **No** (`req=1e-4 < 0.04085`) | **`True`** (explicitly flagged) | `0/4` |
| `empirical_n200_by` | `200` | `0.004975` | `2.0833` | `0.041459` | **Yes** (at `alpha=0.05`) | **`False`** | `1/4` (`index 0`) |

#### Table 7.3B: Shifted-Null (`±25 uint8` + Noise Scaling) Cluster FDR & Autocorrelation `N_eff` Control (`n=200` Nulls/Stratum)

| Benchmark Scroll / Cluster | Unsup. CT Stratum | Raw Score (`116 keV`) | `z_std` (`116 keV` / `-25` / `+25`) | `N_px` (Naive) | `ell_z × ell_s` (mm) | `N_eff` | `p_naive` (Uncorrected!) | `p_emp` (Plus-1) | `q_BY` (Primary) | `q_BH_EVT` (GPD) | Primary / EVT Flag |
|---|---|---:|:---:|---:|:---:|---:|---:|---:|---:|---:|:---:|
| **Pure Shifted-Null Scroll (`-25 uint8`, `12` clusters)** — *`PHerc0813 W2` edge blob* | `tear_rim` | *(shifted)* | `0.57` | `875` | `0.709 × 0.877` | **`1.00`** | `2.05e-25` | `0.3632` | **`1.0000`** | **`0.8425`** | **`0/12` / `0/12` False Flags** |
| **Mixed Scroll:** `prose_multiline_primary` | `weave` | `0.720` | `197.50 / 197.50 / 197.50` | `3,473` | `0.203 × 1.008` | **`7.59`** | `1.00e-300` | `0.00498` | **`0.0366`** | **`6.00e-15`** | **TRUE / TRUE** |
| **Mixed Scroll:** `prose_fragmented_secondary` | `weave` | `0.580` | `158.89 / 158.89 / 158.89` | `3,473` | `0.203 × 1.008` | **`7.59`** | `1.00e-300` | `0.00498` | **`0.0366`** | **`9.37e-15`** | **TRUE / TRUE** |
| **Mixed Scroll:** `artifact_pherc0813_w2_blob` | `tear_rim` | `0.009` | `0.57 / 0.57 / 0.57` | `875` | `0.709 × 0.877` | **`1.00`** | `1.75e-37` | `0.3333` | `1.0000` | `0.5821` | **FALSE / FALSE** |
| **Mixed Scroll:** `artifact_pherc0826_w0_fissure` | `tear_rim` | `0.006` | `-0.04 / -0.04 / -0.04` | `768` | `3.019 × 0.158` | **`1.00`** | `0.5000` | `0.5274` | `1.0000` | `0.6328` | **FALSE / FALSE** |
| **Mixed Scroll:** `artifact_pherc0191_w6_blotch` | `weave` | `0.005` | `0.29 / 0.29 / 0.29` | `5,388` | `1.356 × 2.152` | **`1.00`** | `4.58e-97` | `0.3881` | `1.0000` | `0.5821` | **FALSE / FALSE** |
| **Mixed Scroll:** `artifact_pherc1545_echo` | `fold_crest` | `0.002` | `-0.69 / -0.69 / -0.69` | `5,388` | `1.356 × 2.152` | **`1.00`** | `0.5000` | `0.8856` | `1.0000` | `0.8856` | **FALSE / FALSE** |

*Exact Shift-Invariance Proof:* Across Regime A (`116 keV`), Regime B (`-25 uint8` baseline shift + `1.35×` noise scale, shifting `weave` median from `0.00396` to `0.05035`), and Regime C (`+25 uint8` baseline shift + `0.80×` noise scale), **`max_standardized_drift_minus25 = 0.0`**, **`max_standardized_drift_plus25 = 0.0`**, and **`cross_scroll_rank_invariant = True`** for both shifts (`2/2` real prose clusters flagged, `0/4` artifacts flagged in all three regimes). Notice also our conservative GPD audit on `fold_crest` (`heldout_ks_pvalue = 0.916`, yet `wide_bootstrap_tail_uncertainty = 29.68× > 20×` explicitly flagged `insufficient_calibration = True`!). Real-CT calibration on `PHerc1447` and unseen `PHerc0841` remains **`NOT RUN`**.

---

## 8. Wave-10 Execution Blueprint, `1,933.25 CU` Budget, Kill Gates & Progress Prize Split

### 8.1 Phased Wave-10 Compute Budget & Risk Audit (`1,933.25 CU` Reserve)

Wave-9 measured **`3.71 CU/scroll`** (`15.43 min/scroll` mean across `5` scrolls × `42` dual-model cubes on `G4` Blackwell). Reference cost for `16–24` unmodified Wave-9-equivalent bands is **`59.36–89.04 CU`** (`3.1%–4.6%` of the `1,933.25 CU` reserve). We gate spending strictly behind Stage 0 and Stage 1 so **no broad CU expenditure occurs until real-CT sensitivity is confirmed**:

| Wave-10 Stage | Scope & Priority Scrolls | Est. `G4` Wall Time | Est. CU Cost | % of `1,933.25 CU` | Hard Go / Kill Gate Before Advancing |
|---|---|---:|---:|---:|---|
| **Stage 0: Blind Recovery & 0-CU Check** | (a) Offline `0-CU` `H9C-1` fusion test on cached 32-cube `PHerc1447`/`PHerc0841` logits (local `RTX 3080`); (b) Blind recovery test on permitted non-reserved known-text passage (`PHerc0358` control if eligible, or disjoint `PHerc1447` region): ungated vs. `T9-A+B` gated frozen `fusion_v2_b20_3reader`; (c) Real-CT void-gate false-skip audit on `32` GT cubes (`PHerc1447` + `PHerc0841`). | `10–30 min` (`RTX 3080` / `G4`) | **`0.0 – 2.0 CU`** | `0.0–0.1%` | **MUST PASS:** (1) Ungated `fusion_v2_b20_3reader` recovers readable text on permitted control; (2) `0%` false skips by `gate_cube_for_ink_inference` on inked GT cubes; (3) `T9-B` retains `>= 95%` recall on `>= 5.5 mm` `PHerc1447` GT ribbons and suppresses Wave-9 `PHerc0813 W2` & `PHerc0191 W5/W6` `< 0.01`. **If ungated fails -> STOP coverage expansion and debug alignment/tracking!** |
| **Stage 1: Multi-Band Pilot (`2` Priority Scrolls)** | **`PHerc0813`** (`plan=0.7865`, `9.362 µm`, FL eligible) + **`PHerc0800`** (`plan=0.7555`, `8.640 µm`, FL eligible): `4–5` adaptive lower-2/3 bands each (`8–10` bands total), running single-model `fusion_v2_b20_3reader` Tier-1 + `T9-A` void gate (`5%` skip audit) + `T9-B` + `T9-D` (`n=200` unsupervised null blocks/stratum); `H7C-3` zoomed on top-`3` wraps/band only. | `1.5 – 2.8 hr` (`G4`) | **`14.8 – 27.4 CU`** | `0.8–1.4%` | **MUST PASS:** (1) `0` false skips in `5%` skip audit; (2) Measured real-CT skip fraction `f >= 0.20` and single-model Tier-1 speedup `>= 1.4×` vs. `3.71 CU/band`; (3) `T9-D` empirical + EVT null KS `p >= 0.05` on `weave` & `tear_rim` strata with `<= 1` unconfirmed false alert per scroll; (4) `validate_ribbon_diagnostics` passes `100%` of plates. |
| **Stage 2: Priority-4 Full Eligible Expansion** | Expand to remaining priority flat-sheet eligible scrolls (**`PHerc0191`** `plan=0.7754`, **`PHerc1203`** `plan=0.7535`) + secondary eligible (`PHerc0268` `8.640 µm`, `PHerc1545` `65.41 mm`), `4–6` adaptive bands each (`16–24` bands total; `~32–56%` lower-2/3 axial coverage per scroll). | `3.0 – 5.5 hr` (`G4`, with `T9-A` skip + Tier-1) | **`35.0 – 65.0 CU`** *(ref. `59.4–89.0` w/o skip)* | `1.8–3.4%` | Any cluster passing `q_BY <= 0.05` AND `q_BH_EVT <= 1e-4` AND `T9-B PRIORITY_PROSE` immediately escalates to **Stage 3 (`4 cm²` contiguous single-sheet expansion for First Letters `>= 10` legible Greek letters)**! |
| **Contingency Reserve (Post-Pilot)** | Reserved for Stage-3 high-resolution First Letters expansion, Commission 9B Jan 10 GPU verification, and (strictly conditional) `H9C-2`/`H9C-3` only if Stage-0/1 exposes a genuine neural bottleneck. | — | **`~1,838+ CU` remaining** | `> 95%` reserve | Strict `0` active idle sessions (`0.00 CU/hr` when paused). |

### 8.2 Consolidated Promotion & Kill Gates Summary

| Component | Target Metric / Check | Hard Promotion Gate | Kill / Hold Action |
|---|---|---|---|
| **Stage-0 Control** | Known-text blind recovery (`PHerc0358` permitted or disjoint `PHerc1447`) | Readable letters recovered; exact pipeline stage retention logged (`planner -> gate -> track -> infer -> rank`) | If ungated fails, **HALT** Wave-10 coverage spend; fix tracking/alignment first. |
| **`T9-A` Void Gate** | Real-CT inked-cube false-skip rate (`n=32` GT cubes + `5%` audit) | `0.0%` false skips on inked GT cubes; `>= 20%` real void cubes skipped | Widen `UNCERTAIN_PASS_THROUGH` margins or disable skip gate. |
| **`T9-A` Tier-1 Stride** | `PHerc0841` 3D-AUC & inked-cube recall vs. `G4` throughput | `>= 3.0×` cm²/CU speedup at `<= 0.02` AUC drop (`>= 0.8126`) and `>= 0.90` top-20% recall | Retain full-overlap single-model `fusion_v2_b20_3reader` (`~1.4–1.6×` speedup, `0.0` AUC drop). |
| **`T9-B` Morphology** | `>= 5.5 mm` `PHerc1447` GT recall + Wave-9 anomaly veto | `>= 95%` inked-ribbon recall; `PHerc0813 W2` & `PHerc0191 W5/W6` `< 0.01`; `p3d_bytes_mutated == 0 B` | Keep `UNCERTAIN_BLINDED_REVIEW` lane active; ablate `H9B-1/2/3` weights on `PHerc1447` only. |
| **`T9-C` Neural Models** | Unseen `PHerc0841` locked comparator (zero tuning) | `3D-AUC >= 0.835` AND `AP >= 0.720` AND `neg_sheet_p99 <= 0.45` (at matched recall) | **HOLD** `fusion_v2_b20_3reader` (`0.8326 / 0.7149`). |
| **`T9-D` Null / FDR** | Shifted-null invariance + real-CT blank-ribbon FPR | `0.0` affine drift; `q_BY <= 0.05` & validated `q_BH_EVT <= 1e-4` with `<= 1` FP/scroll | Fall back to exact plus-one `q_BY` empirical ranks whenever GPD KS/CI gate fails. |

### 8.3 January 1, 2027 Monthly Progress Prize Packaging Split & Legal/Timezone Caveats

To maximize open-source community value while preserving 100% First Letters privacy and strict prize compliance:

| Release Package | Contents | License / Visibility | Disclosure Timing & Mandatory Owner Checks |
|---|---|---|---|
| **Public Open-Source Progress Prize Toolkit** | Clean, **100% coordinate-free** MIT module `turn9a_operators.py` (`T9-A` multi-band coverage planner + CT-only void gate, `T9-B` non-generative read-only morphology veto + ribbon QA validator, `T9-D` scroll-local empirical-null/EVT + 2D FFT `N_eff` spatial FDR) + `test_phase4_turn9a_operators.py` + before/after real-CT diagnostic metrics on permitted public benchmark regions (`PHerc1447`) once Stage-0/1 GPU runs complete. | **MIT** (code/operators); public GitHub repo **only after** disclosure hold clears. | **CRITICAL TIMEZONE CAVEAT (`uploads/TURN9_REVIEW.md`, line 46):** The December Monthly Progress Prize cutoff is **December 31, 2026, 11:59 p.m. Pacific (`January 1, 2027, 2:59 a.m.` Indianapolis)**. An unzoned "January 1 hold" risks missing the December cutoff or breaking the hold. **Preserve the Jan 1, 2027 hold and target the January 2027 Progress Prize window** (shipping cleanly with real-CT before/after Wave-10 comparisons) unless the owner explicitly authorizes a pre-cutoff release. |
| **3D Ink Detection Sprint (`Jan 10, 2027`)** | Strictly owned by **Commission 9B** (`t9e_baseline_hold_fusionv2_k1`, `<= 2.50 mm` independent crops, fixed weights, identical settings across scrolls, zero `T9-A/B/D`). | Separate clean repo (`code + weights + training data`). | **CRITICAL LICENSE CAVEAT (`uploads/TURN9_REVIEW.md`, line 51):** The 3D submission form's noncommercial license wording differs from `scrollprize.org/prizes` (which allows `CC BY-NC 4.0`). Owner must resolve this directly with organizers before release and supply private training-region coordinates separately. |
| **Private First Letters Package** | All candidate scroll coordinates, Stage-00 private JSONs, `1.0 vx` zoom plates, ribbon contact sheets, and any Wave-10 Stage-3 `4 cm²` discoveries on the `10` eligible scrolls. | **Strictly Private** (`private=True`, gitignored locally, zero public mirror). | Never disclose private discovery coordinates in Progress Prize or 3D Sprint submissions; `PHerc. Paris. 4` title search stays out of Turn-9A scope unless separately commissioned. |

---

## 9. Appendix: Reproducible Commands & Per-Claim Evidence Ledger

### 9.1 Exact Verification & Hardware Benchmark Commands

1. **Deterministic Unit & Invariant Suite (`19/19` passed in `17.38 s` on CPU sandbox):**
   ```bash
   pytest -v "Round 9A Co-scientist/Return/test_phase4_turn9a_operators.py"
   ```
2. **Coordinate-Free CPU / CUDA Benchmark Runner (Windows Py `3.12` `RTX 3080` & Linux Py `3.14` `Colab G4`):**
   ```bash
   python3 -u "Round 9A Co-scientist/Return/turn9a_operators.py" \
     --benchmark-cuda \
     --save-json "turn9a_rtx3080_cuda_verification.json"
   ```
   *(On this CPU-only sandbox, `--benchmark-cuda` completed with `hardware_check_status = cuda_unavailable_ran_cpu_only`, `public_safe_no_coordinates = true`, and zero errors; run on owner's `RTX 3080` or `G4` to record CUDA timings.)*

### 9.2 Per-Claim Provenance Ledger

| Claim / Result | Input Revision / Source | Hardware | Sample Size (`n`) | Verified Value / Uncertainty | Evidence Type & Decision |
|---|---|---|---:|---|---|
| 12-scroll single-band coverage (`6.41–12.94%`, median `10.00%`) | `uploads/p4_13scroll_habitat_profile_public.json` + Wave 7B/8/9 public JSONs | Prior `RTX 3080` + `G4` | `12` scrolls | `6.41%` (`PHerc1545`) to `12.94%` (`PHerc0268`); arc `21.21–37.52 mm` | **Real-CT Telemetry (Verified)** -> Drives `T9-A`. |
| Wave 8+9 Pass-1 `[PROBE-WATCHDOG]` reliability | `uploads/p4_wave8_discovery_funnel_public.json` + `uploads/p4_wave9_5scroll_sweep_public.json` | `G4` Blackwell | `9` scrolls (`270` probes) | `9/9` Pass-1, `213/270` (`78.89%`) fired, `0` Pass-2, `0 B` `p3d` mut. | **Real-CT Telemetry (Verified)** -> Stage-00 proven. |
| Undefeated `fusion_v2_b20_3reader` vs. retired `H8B-3`/`H8C-3` | `uploads/p4_wave8_neural_tournament_summary.json` | `G4` Blackwell (`94.97 GiB`) | `32` cubes (`16`×2), `453` sheets | `PHerc0841`: `0.8326` AUC / `0.7149` AP vs. `0.3837` (`H8B-3`) & `0.7486` (`H8C-3`) | **Real-CT Telemetry (Verified)** -> **`T9-C HOLD TRAINING`**. |
| Single `2.21 mm` cube breaks `H8C-2` (`prose_score = 0.0`) | `uploads/p4_wave8_neural_tournament_summary.json` (`h8c2_real_scroll_readonly_checks`) | `G4` Blackwell | `8` `PHerc1447` GT cubes | `8/8` scored `0.0`, `bridge_frac = 0.4706`, `p3d_bytes_mutated = 0` | **Real-CT Telemetry (Verified)** -> `T9-B` requires `>= 5.5 mm` ribbons. |
| `T9-A` adaptive scheduling & void-gate throughput | `turn9a_operators.py` (`seed=902`) | Sandbox CPU (`Py 3.12.16`) | `2` scrolls × `4` plans; `7` cube phantoms | `+39.9%` to `+56.6%` intact `cm²/CU` (adaptive); `1.354×` net skip (`f=0.35`); `0/3` false skips | **Synthetic Verification (PASS)** -> Real-CT false-skip **`NOT RUN`**. |
| `T9-B` morphology ablation & `µm` scale invariance | `turn9a_operators.py` (`seed=902`) | Sandbox CPU (`Py 3.12.16`) | `5` configs × `11` phantoms; `3` scale pairs | Sep. `3.107× -> 1,060.262×`, `0 B` `p3d` mut., `0.0%–7.21%` scale drift | **Synthetic Verification (PASS)** -> Real-CT ribbon recall **`NOT RUN`**. |
| `T9-D` `±25 uint8` shift-invariance & `N_eff` FDR control | `turn9a_operators.py` (`seed=905`) | Sandbox CPU (`Py 3.12.16`) | `n=200` nulls/stratum; `12` pure-null + `6` mixed clusters | `0/12` pure-null flags; blob `N_px=875 -> N_eff=1.00`; `0.0` drift & `100%` rank inv. across `±25 uint8` | **Synthetic Verification (PASS)** -> Real-CT null fit **`NOT RUN`**. |
| Real-CT Stage-0 blind recovery, `H9C-1` 32-cube fusion, `G4` Tier-1 latency | Unmounted `.zarr` + weights | `RTX 3080` / `G4` | Pending | `NOT RUN` | **OPEN** -> Execute Stage 0 (`0–2 CU`) first. |
