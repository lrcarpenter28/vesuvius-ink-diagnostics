# Round-9A Scroll Hypothesis Tournament

## You

Please execute a full Round-9A Hypothesis Tournament based on `CO_SCIENTIST_TURN9_BRIEF.md` and the attached Phase 4 Wave-8 / Wave-9 / SCROLL_ANATOMY.md context files.

We have completed 12/12 unread eligible Grand Prize scroll sweeps (PHerc1447 is our labeled benchmark) with 100% Pass-1 [PROBE-WATCHDOG] reliability (213/270 micro-probes fired across Waves 8+9, 0 Pass-2 fallbacks, 0 B p3d mutation, 0 active Colab sessions, 1,933.25 CU remaining). Our undefeated unseen PHerc0841 champion is `fusion_v2_b20_3reader` (3D-AUC=0.8326, AP=0.7149); both Wave-8 experimental neural variants (`H8B-3` SO(3) Direct 3D at 0.3837 and `H8C-3` Calibrator1Dv2 at 0.7486) failed and are retired.

Visual QA of all 12 initial single-band sweeps gave 0/12 confirmed Greek letters and exposed three high-leverage bottlenecks (companion 9B handles Jan 10 sprint TTA + dipole-fringe CT physics separately):
1. T9-A (Coverage & Screening Throughput): Each scroll was sampled on only one narrow 4.2-6.0 mm axial band (~6-13% of eligible lower-2/3 axial span), and ~30-40% of tangential ribbon cubes hit dark delamination/missing-material voids. Design a CT-only multi-band axial coverage planner, a fast void-skip pre-inference gate, and a canonical-orientation-preserving Tier-1 screening configuration (NO SO(3) rotation before CompassRoPE) that delivers 5-10x more intact cm^2 per CU.
2. T9-B (Morphology Veto): `H8C-2` (NCC_2D + bridge_frac) cleanly vetoed cross-wrap echoes (NCC >= 0.32 -> <= 0.008), but two isolated single-wrap non-echo anomalies slipped through as our #1/#2 highest scores across 9 scrolls: PHerc0813 W2 (a ~1.0 mm circular/amorphous inclusion at the upper crop edge above a tear lip, H8C-2=0.1223, NCC=0.1496) and PHerc0191 W5/W6 (detached diagonal strip / diffuse blotch). Design `score_interwrap_decorrelated_prose_v2(...)` using strictly non-generative, zero-template physics: scale-invariant stroke-width/anisotropy vs isotropic-blob & 1D-fissure decomposition, soft CT tear-rim/phase-halo distance attenuation, multi-character spatial coherence, and crop-edge truncation discounting.
3. T9-C (Retrain vs Hold Discipline): Give an honest verdict on whether ANY new neural training is justified before a T9-A+T9-B multi-band Wave-10 sweep (including 0-CU rank/log-odds fusion of `fusion_v2_b20_3reader` + `h7c3_t33_3reader` to exploit H7C-3's lower blank-sheet p99=0.4493).
4. T9-D (Scroll-Local Empirical-Null / EVT Significance & Spatial FDR): Raw p99 hit 0.49-0.73 on every unread scroll despite 0/9 letters due to scan-energy differences (body_p50 = 94-128 uint8 across 8.640/9.362 um). Design `fit_scroll_empirical_null(...)` + `score_cluster_fdr_qvalues(...)` using strictly unsupervised lower-2/3 CT strata (weave / tear-rim / fold-crest nulls), EVT/GPD tail modeling, autocorrelation-adjusted effective N_eff, and Benjamini-Hochberg q-values invariant to scan-energy shift.

Strictly enforce all prize firewalls (0 disallowed weights, 0 upper-1/3 axial voxels in training/calibration, 0 PHerc0841 tuning, 0 B p3d mutation, 0 generative/alphabet priors, Windows Py 3.12 + Linux Py 3.14 compatibility with `try: import resource except ImportError: resource = None`), and keep all outputs 100% coordinate-free.

Deliver in `Round 9A Co-scientist/Return/`:
1. `Round_9A_Co_Scientist_Hypothesis_Tournament.md` (with Wave-10 CU budget, kill gates, and Jan 1 Progress Prize packaging split)
2. `turn9a_operators.py` (self-contained reference module + realistic PHerc0813-blob / PHerc0826-fissure / PHerc0191-blotch / PHerc1545-echo / shifted-null / fragmented-Greek-prose synthetic benchmarks + `--benchmark-cuda`)
3. `test_phase4_turn9a_operators.py` (deterministic pytest suite covering all invariants, EVT/BH-FDR control, and hard gates)

- Attached: `uploads/p4_13scroll_habitat_profile_public.json`
- Attached: `uploads/p4_wave9_5scroll_sweep_public.json`
- Attached: `uploads/p4_wave9_summary_diagnostics.png`
- Attached: `uploads/p4_wave8_neural_tournament_summary.json`
- Attached: `uploads/phase4_wave9_SUMMARY.md`
- Attached: `uploads/phase4_wave8_SUMMARY.md`
- Attached: `uploads/run_phase4_wave9_5scroll_sweep.py`
- Attached: `uploads/turn8_operators.py`
- Attached: `uploads/CO_SCIENTIST_TURN9_BRIEF.md`
- Attached: `uploads/p4_wave8_discovery_funnel_public.json`
- Attached: `uploads/SCROLL_ANATOMY.md`
- Attached: `uploads/p4_wave7b_unread_scout_public.json`

## Workbench

Evaluating the existing Round-9A test suite in the background to check current verification baseline before integrating the Wave-8/Wave-9 empirical datasets and required empirical-null / cluster-FDR interfaces. Waiting for the test run to finish.

## Workbench

The final deliverable integrity, coordinate-hygiene, and deterministic unit-test verification is running in the background; I will present the verified Round-9A summary as soon as it finishes.

## Workbench

## Round 9A Verdict & Key Findings

**Headline Engineering Verdict:** **HOLD all new neural training (`T9-C`)** and **gate Wave-10 multi-band expansion behind a `0–2 CU` Stage-0 blind recovery check** on a permitted, non-reserved known-text passage before committing `14.8–65.0 CU` of the `1,933.25 CU` reserve. Across all four tracks (`T9-A`–`T9-D`), the self-contained, 100% coordinate-free operator suite passed **`19/19` deterministic `pytest` checks (`19.96 s`)** on CPU, with every real-CT `.zarr` / GPU run explicitly marked `NOT RUN` (sandbox is CPU-only, `cuda_available = False`) alongside exact `RTX 3080` / `Colab G4` reproduction commands.

- **`T9-A` (Coverage & Honest Throughput Decomposition):** Verified single-band axial coverage across the `12` unread catalog scrolls was only **`6.41%–12.94%`** (median **`10.00%`**; tangential arcs `21.21–37.52 mm`) of eligible lower-2/3 axial span, and **`10/12`** remain First Letters eligible (`PHerc0211` and `PHerc0358` have won; all four priority flat-sheet scrolls `PHerc0813`, `PHerc0191`, `PHerc0800`, and `PHerc1203` remain eligible). CT-only void skipping alone (`f = 0.30–0.40`) is bounded above by `1/(1-f) = 1.43×–1.67×` (`1.354×` net at `f = 0.35` with `12%` I/O + gating overhead). Compounding CT-only adaptive band scheduling (`+39.9%` to `+56.6%` expected unique intact `cm²/CU` at equal `14.84 CU` on `PHerc0800` / `PHerc0813`), conservative 3-way void gating (`0/3` false skips on writable phantoms including `62.5%` partial delamination, `4/4` true skips on voids/slush in `1.16–17.71 ms` CPU), and canonical `+Z`-preserving Tier-1 screening (no `SO(3)` rotation before `CompassRoPE`, deferring `H7C-3` to top-`K` zoomed wraps) is the physically valid path to `3–8×` intact `cm²/CU`.
- **`T9-B` (Non-Generative Morphology Veto & Wave-9 Bug Fix):** Extending read-only `H8C-2` (`p3d_bytes_mutated == 0 B`, SHA-256 verified) with `µm`-parameterized stroke-width/anisotropy/orientation decomposition (`H9B-1`), soft CT macro-tear rim attenuation ignoring micro-pores `< 0.15 mm²` (`H9B-2`), and multi-character spatial coherence + crop-edge truncation discounting (`H9B-3`) lifted synthetic separation (`pos_min / neg_max`) across 11 phantoms from **`3.107×` (`H8C-2` alone) to `1,060.262×` (`0.84291 / 0.000795`)** while retaining **`0.9821`** on fragmented/crackled prose and **`<= 7.21%`** voxel-scale drift (`8.640` vs. `9.362 µm`). Also confirmed in `h8c2_real_scroll_readonly_checks` that `H8C-2` scores **`0.0`** on all `8/8` isolated `2.21 mm` `PHerc1447` GT cubes (`bridge_frac = 0.4706`), establishing that `T9-B` must operate on stitched `>= 5.5 mm` ribbons. Audited the Wave-9 runner (`run_phase4_wave9_5scroll_sweep.py` lines `184–188`, `668`) confirming direct reuse of the Wave-8 contact-sheet helper, and added `validate_ribbon_diagnostics(...)` to enforce wave-tag and tensor-to-curve norm integrity.
- **`T9-C` (Retrain vs. Hold Discipline):** **HOLD TRAINING** (`0 CU` new neural training prior to Wave-10 pilot). Both Wave-8 neural variants failed hard on unseen `PHerc0841` (`H8B-3`: `0.3837` 3D-AUC; `H8C-3`: `0.7486` 3D-AUC, `neg_sheet_p99 = 0.8304`) versus undefeated frozen **`fusion_v2_b20_3reader`** (`0.8326` 3D-AUC, `0.7149` AP, `sheet_h5b2 = 0.6288`, `elai_adaptive_air_spill = 0.0089`), aligning directly with Commission 9B (`t9e_baseline_hold_fusionv2_k1`). Only **`H9C-1`** (`0 CU` cached-logit fusion with `h7c3_t33_3reader`, `neg_sheet_p99 = 0.4493`, aligned with `soft_and_poe` `w_a=0.70, beta=0.30`) is recommended for immediate local testing on disjoint `PHerc1447` dev cubes and one locked `PHerc0841` check (`>= 0.835` AUC, `>= 0.720` AP, `<= 0.45` `neg_sheet_p99` at matched recall).
- **`T9-D` (Scroll-Local Unsupervised Empirical-Null / EVT & Autocorrelation `N_eff` FDR):** Cross-scroll `body_p50` spans `94.0–128.0 uint8` (`8.640 µm / 116 keV` vs. `9.362 µm / 113 keV`). `fit_scroll_empirical_null(...)` + `score_cluster_fdr_qvalues(...)` separate exact plus-one empirical calibration (`p = (1+k)/(n+1)`, floor `0.019608` at `n=50` and `0.004975` at `n=200`, BY primary FDR `alpha = 0.05`) from held-out-validated POT/GPD tail extrapolation (`q_bh_evt <= 1e-4`), while 2D FFT autocorrelation `N_eff` deflation collapses a `PHerc0813 W2`-like `~1.0 mm` edge blob from **`N_px = 875` (`p_naive = 2.05 × 10^-25`) to `N_eff = 1.00` (`p_emp = 0.3632`, `q_by_emp = 1.000`, `q_bh_evt = 0.8425`)**. On the pure `-25 uint8` shifted-null scroll (`12` clusters), false discoveries are **`0/12`**; across `116 keV`, `-25 uint8` (`1.35×` noise), and `+25 uint8` (`0.80×` noise), standardized score drift is **`0.0`** with **`100%` rank invariance** (`2/2` prose clusters flagged at `N_eff = 7.59`, `q_by_emp = 0.0366`, `q_bh_evt = 6.00e-15 / 9.37e-15`; `0/4` artifacts flagged).
- **Critical Prize & Execution Caveats:** (1) Real-CT `.zarr` volumes, neural checkpoints, and CUDA GPUs are unmounted in this sandbox (`NOT RUN`); (2) `PHerc0841` has already informed prior model selection and must be treated as a locked comparator alongside a fresh non-overlapping confirmation set; (3) the December Monthly Progress Prize cutoff is **Dec 31, 2026 11:59 p.m. Pacific (`Jan 1, 2027 2:59 a.m.` Indianapolis)**, so preserve the Jan 1 disclosure hold and target the January 2027 Monthly Progress Prize window for the MIT `T9-A + T9-B + T9-D` toolkit while keeping all First Letters outputs strictly private; (4) resolve the 3D Ink Detection submission form's noncommercial license wording discrepancy with organizers before the Jan 10, 2027 release.

![Figure 1: Round-9A coordinate-free diagnostic synthesis across (A) verified 12-scroll single-band axial coverage (6.41–12.94% of eligible lower-2/3 span) and First Letters eligibility, (B) T9-A equal-CU scheduling and 35% void-skip gains on PHerc0813 and PHerc0800, (C) T9-B 5-configuration morphology ablation across 11 phantoms (3.11x to 1,060.26x separation), and (D) T9-D empirical plus-one floor versus EVT/GPD tail target and shifted-null (±25 uint8) autocorrelation N_eff deflation.](Round%209A%20Co-scientist/Return/turn9a_operator_diagnostics.png)

:::details Key Quantitative Benchmarks & Wave-10 Compute Budget
### Verified CPU Synthetic Operator Summary (`seed=902` / `905`, `19/19` pytest pass)

| Track / Operator | Benchmark Scope | Key Verified Result | Hard Invariant / Gate |
|---|---|---|---|
| **`T9-A` `plan_multiband_axial_sweeps`** | `PHerc0813` (`53.04 mm`) & `PHerc0800` (`69.98 mm`) at `14.84 CU` | Adaptive vs. fixed intact `cm²/CU`: `5.45` vs. `3.48` (`+56.6%`) & `5.09` vs. `3.64` (`+39.9%`); with `f=0.35` skip (`12%` ovh, `1.354×` net): `6.85` & `6.65 cm²/CU` (`5` bands, `13.70 CU`) | `z_frac_end <= 2/3`, `non_overlapping = True`, `ct_tracking_uses_ink_input = False` |
| **`T9-A` `gate_cube_for_ink_inference`** | `7` synthetic 3D cubes (`37.448 µm` canonical) | `0/3` false skips on writable phantoms (`partial_delam_writable` -> `UNCERTAIN_PASS_THROUGH`); `4/4` non-writable skipped (`1.16–17.71 ms` CPU) | Real-CT false-skip rate on `32` GT cubes `NOT RUN` (gate: `0.0%`) |
| **`T9-B` `score_interwrap_decorrelated_prose_v2`** | `5` configs × `11` phantoms + `8.640` vs. `9.362 µm` | `pos_min / neg_max`: `3.107×` (`H8C-2`) -> `105.999×` (`+H9B-1`) / `31.074×` (`+H9B-3`) -> **`1,060.262×`** (full); scale drift `0.0%–7.21%` | `p3d_bytes_mutated == 0 B` (SHA-256 verified), zero alphabet templates |
| **`T9-D` `fit_scroll_empirical_null` + `score_cluster_fdr_qvalues`** | `n=200`/stratum (`weave`, `tear_rim`, `fold_crest`); `±25 uint8` + noise scaling | Pure shifted-null (`12` clusters): `0/12` flags; blob `N_px=875 -> N_eff=1.00`; mixed scroll: `0.0` drift, `100%` rank invariance, `2/2` prose & `0/4` artifacts flagged | `z_frac <= 2/3` unsupervised CT strata; exact plus-one BY floor separated from validated GPD tail |

### Phased Wave-10 Compute Plan (`1,933.25 CU` Reserve; Wave-9 Baseline = `3.71 CU/band`)

| Stage | Scope | Est. `G4` Wall | Est. CU | Mandatory Gate Before Next Stage |
|---|---|---:|---:|---|
| **Stage 0** | `0-CU` `H9C-1` cached fusion + blind recovery control (`PHerc0358` permitted or disjoint `PHerc1447`) + `32`-cube void-gate audit | `10–30 min` | **`0.0–2.0 CU`** | Ungated baseline recovers text; `0%` inked-cube false skips; `T9-B` `>= 95%` GT ribbon recall & `< 0.01` on `PHerc0813 W2` / `PHerc0191 W5/W6` |
| **Stage 1** | Pilot `PHerc0813` (`9.362 µm`) + `PHerc0800` (`8.640 µm`), `4–5` adaptive bands each, single-model Tier-1 + `5%` skip audit + `T9-D` | `1.5–2.8 hr` | **`14.8–27.4 CU`** | `0` false skips in `5%` audit; measured `f >= 0.20` & `>= 1.4×` speedup; `T9-D` KS `p >= 0.05` (`weave`/`tear_rim`) |
| **Stage 2** | Expand to `PHerc0191`, `PHerc1203`, `PHerc0268`, `PHerc1545` (`16–24` bands total; ref. `59.4–89.0 CU` unmodified) | `3.0–5.5 hr` | **`35.0–65.0 CU`** | Escalate any `q_BY <= 0.05` & `q_BH_EVT <= 1e-4` `PRIORITY_PROSE` hit immediately to Stage-3 `4 cm²` First Letters expansion |
:::

## Returned Deliverables (`Round 9A Co-scientist/Return/`)

- **Tournament Report & Wave-10 Blueprint:** @Round 9A Co-scientist/Return/Round_9A_Co_Scientist_Hypothesis_Tournament.md (`61,544 B`, coordinate-free verified)
- **Self-Contained Operator Module (Windows Py `3.12` + Linux Py `3.14` + `--benchmark-cuda`):** @Round 9A Co-scientist/Return/turn9a_operators.py (`154,470 B`)
- **Deterministic Pytest Suite (`19/19` Passed):** @Round 9A Co-scientist/Return/test_phase4_turn9a_operators.py (`31,009 B`)
- **Coordinate-Free Diagnostic Figure Pair:** @Round 9A Co-scientist/Return/turn9a_operator_diagnostics.png (`521,423 B`) & @Round 9A Co-scientist/Return/turn9a_operator_diagnostics.svg (`235,290 B`)
