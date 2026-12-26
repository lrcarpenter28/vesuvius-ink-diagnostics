# Oblique Identifiability and Stencil Covariance

## You

Round 10.12 Co-Scientist Methods Tournament: Bounded-Envelope Oblique-vs-Shift Identifiability & Exact Smoothed-Stencil Covariance

Design and test solutions to two tightly coupled mathematical problems for CT-only local registration between closely spaced papyrus surfaces (native pitches 8.640 and 9.362 um/vx, planar and curved charts, unequal 1.08x sampling density, trilinear 3D CT sampling, white and correlated 3D noise with sigma_corr = 0.6 vx). Synthetic inputs only. No private data, coordinates, weights, neural training, paid compute, or repository access.

Problem A — Oblique Shared Structure vs True Shift Inside d_A, d_B <= 3.75 vx

Because adjacent papyrus wraps sit 10-113 um apart (median 34.6 um, ~3.7-4.0 vx), outward normal sampling per side is strictly bounded to d_A, d_B <= 3.75 vx. Stepping 6-8 vx outward is disqualified.

Under H0, unrelated textures T_A perp T_B share an oblique 3D physical structure C(x - z*g) at variance share in {0.35, 0.50, 0.65, 0.80} and slope g in {0.5, 1.0, 2.0, 3.0} um/vx (along or across the proposal). Under H1, true correspondence (12-18 um shift) can be pure, beside 0.35 static common, superimposed on oblique shared structure (shift_on_oblique, along/across), or viewed along a tilted normal (0.5-3.0 um/vx, along/across).

A 4-station symmetric cross-sheet lag-drop ratio (lag(d) - lag(0.75))/predicted_span > 0.25 leaked false SUPPORTs in the continuous correlated-noise tail at share = 0.50 (ratios 0.115-0.173; 1/48 unseen parents, 95% bound 9.5%), and negative lag-drop ratios down to -4.11 occurred frequently. A 4-pair linear-intercept gate lag(sep) = d + g*sep also leaked (6 false decisions in 2/48 parents; 2 even intersected with the lag-drop ratio).

Develop >= 3 genuinely distinct approaches inside d_A, d_B <= 3.75 vx:
1. Within-side + cross-side joint subspace / residual-projection test (estimating and projecting out C(x - z*g) from A(0) vs A(-d) and B(0) vs B(+d) before testing residual cross-sheet correspondence).
2. Full 5x5 cross-sheet station-pair lag/coherence matrix over (d_A, d_B) in {0.0, 0.75, 1.75, 2.75, 3.75}^2 exploiting (0,0) anchoring and asymmetric pairs (d_A != d_B).
3. Local spatial-patch / spectral phase-slope / non-identifiability operator proving where H0 and H1 become indistinguishable inside <= 3.75 vx and forcing principled abstention.

Satisfy all four clauses:
(a) Multi-draw tail false-SUPPORT hazard across many independent (texture, noise) draws per scene (>= 200/cell) at share in {0.35, 0.50, 0.65, 0.80}, slope in {0.5, 1.0, 2.0, 3.0} um/vx, white + correlated noise, both lattice phases (on_centres/half_way), both directions (A_to_B/B_to_A). Target < 0.5% per-parent oblique false-SUPPORT risk.
(b) Matched yield and tilt cost on pure shifts (12, 15, 18 um), shifts beside 0.35 static common, shift_on_oblique (along/across), and tilted real shifts. Target >= 0.25 core yield (>= 0.15 correlated at 9.362 um).
(c) Principled derivation / null calibration — zero ad-hoc threshold fitting to a single seen failure.
(d) Explicit mathematical & physical explanation of negative lag-drop ratios (ratio << 0, down to -4.11: VIF amplification, inner-peak sharpening, peak jumping, demixing instability) and exact one-sided/two-sided/regression semantics.

Problem B — Exact 2D-Smoothed 3D-Stencil Covariance (Sigma_E, Sigma_O)

Even/odd profiles E_k = 0.5*(G_norm(A_k) + G_norm(B_k)) and O_k = 0.5*(G_norm(A_k) - G_norm(B_k)) apply 2D mask-normalized Gaussian smoothing (sigma = 1.35 px) after 3D trilinear sampling with known 8-voxel stencils (ids, wts) under white and separable 3D exponential noise (lambda_par, lambda_perp). The current code multiplies single-pixel trilinear overlap 0.25*(c_AA + c_BB +/- c_AB +/- c_BA) by scalar smoothing energy kern_e. This double-counts high-frequency attenuation whenever src is more strongly interpolated than dst, causing a ~3.5x (lattice_phase x direction) swing in gof_even_joint / gof_odd_joint on 1.08x unequal grids.

Derive a fast, exact (or < 2% Frobenius error) n_st x n_st smoothed-stencil covariance operator invariant across ({on_centres, half_way} x {A_to_B, B_to_A}), with input-conditioned PSD guarding (min_eig/max_eig < 1e-6), verified against >= 5,000 Monte Carlo 3D noise draws, and analyze how fixing variance underestimation shifts Problem A oblique false-SUPPORT exposure.

Deliverables: analytical derivations, runnable NumPy/SciPy reference code, deterministic seeded generator (with y - d(y) = x landmark checks), unit tests, CPU runtime/memory scaling, falsification criteria, smallest decisive local experiment distinguishing the top two Problem A methods, and a ranked recommendation separating computed outcomes from predictions (including explicit abstention boundaries). Synthetic data only.

- Attached: `uploads/01_ROUND10_12_OBLIQUE_IDENTIFIABILITY_COMMISSION.md`

## Workbench

Waiting for the full-resolution curved-patch covariance accuracy and latency comparison to finish so we can inspect the per-regime runtime and error metrics.

## Workbench

The 20-draw pilot evaluation across the seven baseline and oblique-vs-shift scenarios is currently running in the background. Waiting for the pilot run to finish before inspecting the calibration diagnostics and launching the full Monte Carlo benchmarks for Problems A and B.

## Workbench

The 25-draw calibration check across eight H0 and H1 scenarios (testing the revised M1, M3, and M4 operators) is running in the background. Waiting for completion before inspecting empirical null rates and standard-error calibration.

## Workbench

The 25-draw calibration check for the refined M1–M4 operators is running in the background. Waiting for completion before locking the operator implementations and launching the parallel Monte Carlo benchmarks.

## Workbench

The CPU runtime and memory scaling benchmark is running in the background across `64x64` and `128x128` patch sizes for both Problem B covariance and Problem A operators; waiting for completion before running the updated unit test verification and generating the figures and final report.

## Workbench

The combined unit test, clean timing/memory scaling, and multi-mode analytical KL computation is finishing in the background; waiting for its completion wakeup before generating the figures and final report.

## Workbench

### Verdict & Ranked Recommendation

Both coupled Round 10.12 problems are solved strictly inside the physical outward-normal envelope $d_A, d_B \le 3.75\text{ vx}$ (`STATIONS_VX = (0.0, 0.75, 1.75, 2.75, 3.75)`), verified across **160,000 independent 3D noise volumes** (Problem B) and **12,800 independent synthetic scenes** (Problem A, `0.00e+00 um` forward-inverse landmark round-trip error, **7/7 unit tests passing**). Full derivations, per-cell tables, scaling, and falsification protocols are documented in @round10_12_oblique_identifiability/round10_12_report.md.

* **Problem B Winner — Exact Banded-Offset Smoothed-Stencil Covariance (`exact_smoothed_stencil_cov`):**
  * Achieves **`0.12% – 1.32%` relative Frobenius error** vs 5,000-draw brute-force 3D Monte Carlo across all 32 `(geometry × noise × lattice_phase × direction)` cells (strictly below the `< 2%` target on both $\Sigma_E$ and $\Sigma_O$), vs **`27.6% – 57.8%` error** for the legacy factorized formula.
  * Locks `gof_even_joint` flat at **`4.983 – 5.048`** (theoretical null `5.000`, max 4-cell swing **`1.003x – 1.013x`**) across `({on_centres, half_way} × {A_to_B, B_to_A})` on `1.08x` unequal grids, eliminating the legacy **`1.34x – 1.94x` 4-cell swing** (peaking at `11.585` vs `5.000`, and analytically derived/verified at **`(1 + exp(-1/(4*sigma^2)))^2 = 3.5037x`**, `3.4424x` on `64×64` masked patches, for single-sheet half-way white noise).
  * Input-conditioned PSD guarding (`min_eig / max_eig < 1e-6`) triggers `abstain_psd = True` on all rank-deficient and near-collinear stencils with zero false abstentions on well-posed grids.
* **Problem A Ranked Recommendation (Computed Synthetic Outcomes, 8,000 `H0` + 4,800 `H1` Draws):**
  1. **Rank #1 — `M4-StackGLRT` (10-Channel Whitened Profile Fisher-Schur Rao GLRT):** **`0 / 8,000` `H0` oblique false `SUPPORT`s (`0.000%`, 95% Clopper-Pearson UCB `0.037%` — 13× tighter than `< 0.5%`, `0.0%` in all 40/40 `H0` cells)** while achieving **`99.0%`** correlated `9.362 um/vx` pure-shift yield (`100.0%` white, `98.2%` at `8.640 um/vx`, `97.0%` curved), **`36.7%`** (`31.5%` corr `9.362 um/vx`) beside `0.35` static common, **`30.0%`** on `shift_on_oblique (share=0.35, g=1.0)`, and **`28.0%`** on mildly tilted shifts (`g=0.5 um/vx`). Runtime: `245.3 ms` (`64×64`, `1.80 MB` peak RAM).
  2. **Rank #2 — `M3-SpectralPhaseIdent` (Centered 5×5 Cross-Spectral Phase-Slope + Fisher Non-Identifiability Operator):** **`13 / 8,000` `H0` false `SUPPORT`s (`0.163%`, 95% UCB `0.258%` overall; `3.5%` worst edge cell at white `share=0.80, g=0.50 um/vx`)** with **`52.8%`** correlated `9.362 um/vx` pure-shift yield (`80.2%` white, `53.0%` curved) in **`9.96 ms`** (`25×` faster than `M4`), but dropping to **`2.2%`** (`0.0%` corr `9.362 um/vx`) beside `0.35` static common.
  3. **Rank #3 — `M1-SubspaceProj`:** `0 / 8,000` (`0.000%`) `H0` hazard and `53.3%` white pure yield, but only `9.3%` correlated `9.362 um/vx` pure yield (misses `>= 15%` correlated target).
  4. **Rank #4 — `M2-Matrix5x5GLS`:** `5 / 8,000` (`0.062%`) `H0` hazard and `41.8%` white pure yield, but only `1.8%` correlated `9.362 um/vx` pure yield.
  * **Legacy Baselines (Disqualified):** `Baseline-LagDrop` leaked **`50.975%`** (`4,078/8,000`, `95.1%` on `across`), `Baseline-LagDrop-TwoSided` leaked **`49.475%`** (`3,958/8,000`), and `Baseline-LinIntercept` leaked **`34.288%`** (`2,743/8,000`).
* **Problem A × B Coupling:** On unpooled `H0_oblique` (`share=0.50, g=1.0`, correlated `9.362 um/vx`), fixing Problem B's covariance eliminates **`100.0% -> 0.0%`** false-`SUPPORT` leakage on `half_way A_to_B` for a GOF-only gate and **`48.5% -> 0.0%`** for `GOF + LagDrop`, confirming both fixes are independently required and synergistically protective.
* **Key Caveats & Explicit Abstention Boundaries:** Inside $d \le 3.75\text{ vx}$, CT-only tests **must abstain** on (i) tilted real correspondence with $|g| \ge 1.0\text{ um/vx}$ (`0.0%–1.5%` yield, observationally equivalent to oblique shared structure when depth decay is unknown), (ii) `shift_on_oblique` with `share >= 0.50` (`0.0%–1.0%` yield, approaching the exact Le Cam wall $D_{\mathrm{KL}} \to 0$: `618.4 -> 0.397` nats at `share = 0.50 -> 0.995`, Le Cam floor `0.336`), (iii) low Fisher slope precision ($g_{\min}^2 \lambda_{\min}(F_g) < z_{\mathrm{crit}}^2$), and (iv) ill-conditioned stencils ($\lambda_{\min}/\lambda_{\max} < 10^{-6}$). Pure-NumPy curved `exp_separable` Problem B runtime is `68.6–109.9 ms` (`13.6–28.5 ms` planar), and real-CT non-Gaussian noise or sharper-than-modeled oblique depth decay (`sig_z_c <= 3.2 vx`) are explicit uncomputed predictions requiring local validation via the 3-cell decisive experiment below.

---

### Core Quantitative Summary

| Method | All `H0` False-`SUPPORT` (`k/n`, %, 95% UCB) | Worst `H0` Cell (%) | `H1` Pure Corr 9.362 um (%) | `H1` Static Common `s=0.35` (%) | `H1` Shift+Oblique `s=0.35, g=1` (%) | Median `64×64` Time (ms) |
|:---|---:|---:|---:|---:|---:|---:|
| `Baseline-LagDrop` (1-sided) | 4078/8000 (50.98%, UCB 51.90%) | 100.0 | 98.0 | 99.5 | 97.5 | 20.91 |
| `Baseline-LagDrop-TwoSided` | 3958/8000 (49.48%, UCB 50.40%) | 100.0 | — | — | — | 20.91 |
| `Baseline-LinIntercept` | 2743/8000 (34.29%, UCB 35.17%) | 80.5 | 84.8 | 75.8 | 86.5 | 22.62 |
| **`M4-StackGLRT` (Rank #1)** | **0/8000 (0.00%, UCB 0.037%)** | **0.0** | **99.0** | **36.7** | **30.0** | **245.25** |
| **`M3-SpectralPhaseIdent` (#2)** | **13/8000 (0.16%, UCB 0.258%)** | **3.5** | **52.8** | **2.2** | **1.0** | **9.96** |
| `M1-SubspaceProj` (#3) | 0/8000 (0.00%, UCB 0.037%) | 0.0 | 9.3 | 3.5 | 0.0 | 35.58 |
| `M2-Matrix5x5GLS` (#4) | 5/8000 (0.06%, UCB 0.131%) | 1.0 | 1.8 | 2.5 | 0.0 | 94.05 |

![Figure 1: Problem B 4-cell GOF invariance across ({on_centres, half_way} x {A_to_B, B_to_A}) on 1.08x unequal grids and worst-cell relative Frobenius error against 5,000 Monte Carlo 3D noise draws per cell across all 8 geometry x noise regimes (160,000 volumes total).](round10_12_oblique_identifiability/assets/fig1_problem_b_invariance.png)

![Figure 2: Problem A H0 oblique false-SUPPORT hazard across the 4x4 (share x slope) correlated 9.362 um/vx grid (top) and matched H1 certified SUPPORT yield across all 9 correspondence and tilt regimes (bottom; n=200 draws/cell).](round10_12_oblique_identifiability/assets/fig2_problem_a_hazard_yield.png)

![Figure 3: Empirical risk-vs-coverage frontier on correlated 9.362 um/vx patches (Panel A) and Problem A x B covariance coupling across all four unpooled (lattice_phase x direction) H0 cells at share=0.50, g=1.0 um/vx (Panel B).](round10_12_oblique_identifiability/assets/fig3_risk_coverage_and_ab_coupling.png)

![Figure 4: Four-mechanism prevalence among negative lag-drop ratio draws (ratio < -0.25) across worst cells (Panel A) and exact 10-channel KL divergence D_KL(H1 || H0) inside d_A, d_B <= 3.75 vx versus oblique variance share (Panel B).](round10_12_oblique_identifiability/assets/fig4_negative_ratios_and_kl_boundary.png)

:::details Clause (d) Negative Lag-Drop Ratios, Smallest Decisive Experiment (`M4` vs `M3`), and Predictions vs Computed Outcomes
- **Negative Lag-Drop Ratio Anatomy (`ratio` down to `-3.415` in synthetic tournament, `-4.11` reported in production):** Driven by four interacting mechanisms among `ratio < -0.25` draws: (1) **VIF / weak outer correlation (`rmax_375 < 0.30`)** (`100.0%` prevalence), (2) **demixing sign flip** (`lag_375 * lag_075 < 0`, `65%–100%`), (3) **outer DoG sidelobe peak jumping** (`75%–100%` at `slope >= 1–3 um/vx`), and (4) **inner-peak sharpening** (`5.3%–25.0%`). Switching from one-sided (`ratio > 0.25`: `50.98%` H0 leakage) to two-sided (`|ratio| > 0.25`: `49.48%` leakage) removes only `1.50` percentage points because shallow slopes (`0.5–1.0 um/vx`) and orthogonal (`across`) slopes remain inside `|ratio| <= 0.25`.
- **Smallest Decisive Local Experiment (`M4-StackGLRT` vs `M3-SpectralPhaseIdent`, 600 paired scenes, `< 3.5 min` single-core):** Run 200 paired draws each on (1) `H0_oblique` white `share=0.80, g=0.50 um/vx` (`M4 = 0/200` vs `M3 = 7/200`, McNemar `p = 0.0156`), (2) `H1_static_common` correlated `9.362 um/vx, share=0.35` (`M4 = 63/200` vs `M3 = 0/200`, `p < 1e-18`), and (3) `H1_shift_on_oblique` correlated `9.362 um/vx, share=0.35, g=1.0` (`M4 = 60/200` vs `M3 = 2/200`, `p < 1e-15`).
- **Computed Outcomes vs Uncomputed Predictions:** All metrics in the tables and figures above are verified synthetic outcomes. Deploying `exact_smoothed_stencil_cov + M4-StackGLRT` on real CT (with empirical background covariance estimation to guard against non-Gaussian fiber/ink tails) and Numba/C++ acceleration (`< 5 ms` Problem B curved `exp_separable`, `< 25 ms` `M4`) are predictions to be validated against the pre-registered falsification criteria in Section 5 of the report.
:::

---

### Deliverables (Files Panel)

* **Technical Report:** @round10_12_oblique_identifiability/round10_12_report.md
* **Runnable CPU Reference Code & Unit Tests:**
  * Problem B exact covariance & PSD guard: @round10_12_oblique_identifiability/scripts/problem_b_cov.py
  * Deterministic synthetic generator (`y - d(y) = x` verified): @round10_12_oblique_identifiability/scripts/synthetic_gen.py
  * Problem A operators (`M1`–`M4`, baselines, KL theorem): @round10_12_oblique_identifiability/scripts/problem_a_methods.py
  * Unit test suite (7/7 passing) & scaling benchmark: @round10_12_oblique_identifiability/scripts/test_round10_12.py, @round10_12_oblique_identifiability/scripts/benchmark_scaling.py
  * Parallel benchmark & figure scripts: @round10_12_oblique_identifiability/scripts/run_wave1_problem_b.py, @round10_12_oblique_identifiability/scripts/run_wave2_problem_a.py, @round10_12_oblique_identifiability/scripts/generate_figures.py
* **Curated Result Tables (`data/`):** @round10_12_oblique_identifiability/data/problem_b_mc_validation.csv, @round10_12_oblique_identifiability/data/problem_b_4cell_swing_summary.csv, @round10_12_oblique_identifiability/data/problem_b_psd_guard_tests.csv, @round10_12_oblique_identifiability/data/problem_a_h0_hazard.csv, @round10_12_oblique_identifiability/data/problem_a_h1_yield.csv, @round10_12_oblique_identifiability/data/problem_a_roc_curves.csv, @round10_12_oblique_identifiability/data/problem_a_abstention_reasons.csv, @round10_12_oblique_identifiability/data/problem_ab_coupling.csv, @round10_12_oblique_identifiability/data/negative_ratio_diagnostics.csv, @round10_12_oblique_identifiability/data/analytical_kl_boundary.csv, @round10_12_oblique_identifiability/data/runtime_memory_scaling.csv
* **Figures (`.png` + `.svg` pairs in `assets/`):** @round10_12_oblique_identifiability/assets/fig1_problem_b_invariance.png, @round10_12_oblique_identifiability/assets/fig2_problem_a_hazard_yield.png, @round10_12_oblique_identifiability/assets/fig3_risk_coverage_and_ab_coupling.png, @round10_12_oblique_identifiability/assets/fig4_negative_ratios_and_kl_boundary.png
