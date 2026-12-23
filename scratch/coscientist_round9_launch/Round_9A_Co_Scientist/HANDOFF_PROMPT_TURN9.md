# Co-Scientist Turn-9A Workbench Handoff Prompt

Copy-paste the prompt below directly into **Google Labs Co-Scientist (Science Workbench)** alongside `CO_SCIENTIST_TURN9_BRIEF.md` (and attach the listed context files). Note: `T9-E` (`Jan 10` 3D Ink Sprint) and `T9-F` (phase-contrast dipole-fringe physics) run in companion **Commission 9B** (`CO_SCIENTIST_TURN9B_BRIEF.md`).

---

```text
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
```
