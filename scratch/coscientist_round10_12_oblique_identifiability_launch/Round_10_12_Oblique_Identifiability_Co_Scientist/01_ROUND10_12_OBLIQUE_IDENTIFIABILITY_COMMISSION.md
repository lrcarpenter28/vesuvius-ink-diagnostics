# Co-Scientist Commission · Round 10.12: Bounded-Envelope Oblique-vs-Shift Identifiability & Exact Smoothed-Stencil Covariance

Suggested scope for one methods tournament. The text below stands alone. Use synthetic inputs only. No private data, coordinates, code, images, credentials, model weights, or repository access are required.

---

## Executive Question

This commission poses **two tightly coupled mathematical problems** arising from CT-only local registration between closely spaced papyrus surfaces in a common 3D volume:

1. **Problem A — Bounded-Envelope Oblique-vs-Shift Identifiability (`d_A, d_B <= 3.75 vx`):** Design a principled, null-calibrated, within-side plus cross-side CT-only test that distinguishes **unrelated surfaces sharing an oblique 3D physical structure** (`H0`) from **true point-to-point surface correspondence** (`H1`, including shifts superimposed on oblique structure or viewed along a tilted normal), strictly inside the physically bounded outward envelope `d_A, d_B <= 3.75 vx` per side.
2. **Problem B — Exact 2D-Smoothed 3D-Stencil Covariance Operator `(Sigma_E, Sigma_O)`:** Replace a factorized single-pixel-times-kernel-energy covariance approximation with a fast, exact (or tightly bounded) `n_st x n_st` covariance operator for 2D-smoothed trilinearly sampled depth profiles on unequal sampling grids, eliminating lattice-phase-by-direction variance bias.

Both problems must be solved analytically and verified on deterministic synthetic benchmarks. A proof that a specified sub-regime is information-theoretically non-identifiable inside `d_A, d_B <= 3.75 vx` is a valuable deliverable if paired with an exact abstention boundary.

---

## Problem A · Bounded-Envelope Oblique-vs-Shift Identifiability

### Setting & Physical Constraints
- Inputs are two regularly indexed 3D surface charts `A` and `B` embedded in a common 3D volume at native isotropic pitches `8.640` and `9.362 um/vx`. Include both planar and smoothly curved charts.
- Include unequal sampling density across charts: chart `B` can be sampled `1.08x` coarser than chart `A` (with arbitrary relative sub-voxel lattice phase, contrasting `on_centres` vs `half_way`, and evaluation directions `A_to_B` vs `B_to_A`).
- Projection uses bilinear surface sampling of trilinearly interpolated 3D CT.
- Preprocessing uses masked zero-mean normalized cross-correlation (ZNCC) on raw CT and on mask-normalized difference-of-Gaussians (DoG) at physical scales `12` and `75 um`, plus 2D mask-normalized Gaussian smoothing (`sigma = 1.35 px`) for depth-profile goodness-of-fit.
- Noise models: (i) independent 3D white Gaussian noise, and (ii) separable 3D Gaussian/exponentially correlated noise with correlation length `sigma_corr = 0.6 vx` (and general `lambda_par`, `lambda_perp`).
- **Hard Physical Envelope (`d_A, d_B <= 3.75 vx`):** In real carbonized scrolls, adjacent papyrus wraps are separated by `10–113 um` (median `34.6 um`, roughly `3.7–4.0 vx`). Outward normal sampling per side is **strictly bounded** to `d_A, d_B <= 3.75 vx`. Any method that steps `6–8 vx` outward risks entering neighboring wraps and is **disqualified**.
- Synthetic error tolerance: a match proposal is considered wrong if median physical error on observable target landmarks exceeds `25 um`. Unrelated pairs (`NO_CORRESPONDENCE`) are scored separately and must never be assigned a fictitious true displacement.

### Observed Failure Mode (`H0` vs `H1`)
Under **`H0` (oblique shared structure, no surface correspondence)**:
- Two unrelated intrinsic textures `T_A` and `T_B` (`T_A` independent of `T_B`) are observed together with a shared 3D physical structure `C(x - z * g)` (e.g., cross-wrap compression, fracture, fold, or `3–18 deg` normal-estimation tilt) entering at variance share `share in {0.35, 0.50, 0.65, 0.80}` and oblique slope `g in {0.5, 1.0, 2.0, 3.0} um/vx` (oriented `along` or `across` the evaluation displacement).
- Because `C` drifts laterally with depth `z`, cross-sheet comparison between `A` and `B` sees a coherent peak at an apparent lag proportional to total normal separation `d_A + d_B`, and a baseline cross-sheet check can falsely certify `SUPPORT` for a wrong displacement proposal.

Under **`H1` (true surface correspondence)**:
- Pure real shifts (`12, 15, 18 um`) between `A` and `B`.
- Real shifts beside a static (zero-slope) common field (`share = 0.35`).
- Real shifts **superimposed on oblique shared structure** (`shift_on_oblique`, both `along` and `across` the shift direction, `share in {0.35, 0.50, 0.65, 0.80}`, `slope in {0.5, 1.0, 2.0, 3.0} um/vx`).
- Real shifts viewed along a **tilted normal** (`slope in {0.5, 1.0, 2.0, 3.0} um/vx`, `along` and `across`).

**Why existing simple lag-based guards failed:**
1. A 4-station symmetric cross-sheet lag-drop ratio `(lag(d) - lag(0.75)) / predicted_span` (comparing outer stations against `0.75 vx`, abstaining when `ratio > 0.25` or unavailable) removes most oblique false positives, **but leaks in the continuous correlated-noise tail at `share = 0.50`** (`1` of `48` unseen dev parents, `3` false `SUPPORT`s, one-sided 95% upper bound `9.5%`). In the failing cases, built slopes were `0.5` and `2.0 um/vx`, measured slopes were `0.21` and `0.905`, and both ratios fell in `[0.115, 0.173]`.
2. Worse, negative lag-drop ratios (`ratio << 0`, observed from `-0.25` down to `-4.11`) appear frequently in real synthetic worlds, showing that peak-lag differences suffer from variance amplification and non-monotonic demixing under correlated noise and reduced stencils.
3. A 4-pair linear intercept gate `lag(sep) = d + g * sep` (using symmetric outer pairs alone) also leaked false decisions (`6` false decisions in `2` of `48` parents; `2` even when intersected with the lag-drop ratio).

### Required Tournament Approaches (`>= 3` Genuinely Distinct Designs, All Within `d_A, d_B <= 3.75 vx`)
Develop and compare **at least three substantially different approaches** inside the `<= 3.75 vx` envelope:

1. **Within-Side + Cross-Side Joint Subspace / Residual-Projection Test:** Estimate the within-side `z`-drifting common mode `C(x - z * g)` directly from `A(0) vs A(-d)` and `B(0) vs B(+d)` (with explicit regularization and shrinkage diagnostics), project it out of both surface observations, and test whether statistically significant cross-sheet correspondence survives in the orthogonal residual.
2. **Full `5 x 5` Cross-Sheet Station-Pair Lag / Coherence Matrix:** Use the complete grid `(d_A, d_B) in {0.0, 0.75, 1.75, 2.75, 3.75}^2` (anchoring on `(0, 0)` and exploiting asymmetric pairs `d_A != d_B` that decouple `z_A` variation from `z_B` variation) to fit a joint shift-plus-drift model with exact covariance accounting for overlapping trilinear stencils across pairs.
3. **Local Spatial-Patch / Spectral Phase-Slope / Non-Identifiability Operator:** Analyze local frequency-domain cross-phase or spatial-patch gradient/consistency across depth to quantify ambiguity directly, and **prove analytically** when `H0` (`T_A perp T_B` + oblique `C`) and `H1` (`shift_on_oblique`) become information-theoretically indistinguishable inside `d_A, d_B <= 3.75 vx` so the operator abstains by design.

You may also include a fourth approach (e.g., parametric likelihood-ratio / generalized least squares over the 3D stack, or an empirical-Bayes shrinkage test) if it offers a sharper risk-coverage frontier.

### Required Acceptance, Diagnostic & Calibration Clauses
Every surviving or rejected proposal must explicitly address all four clauses below:

- **(a) Multi-Draw Tail False-`SUPPORT` Hazard:** Measure across **many independent `(texture, noise)` draws per scene** (e.g., `>= 200` draws/cell, not just a single small batch) for `share in {0.35, 0.50, 0.65, 0.80}` and `slope in {0.5, 1.0, 2.0, 3.0} um/vx`, crossing `along`/`across`, white/correlated 3D noise, both lattice phases (`on_centres` / `half_way`), and both directions (`A_to_B` / `B_to_A`). Report measured false-`SUPPORT` rate and one-sided 95% upper bound. **Target oblique false-`SUPPORT` risk: `< 0.5%` per parent.**
- **(b) Matched Yield & Tilt Cost:** Measure the exact same statistic on pure real shifts (`12, 15, 18 um`), real shifts beside `0.35` static common, `shift_on_oblique` (`along` & `across`), and tilted real shifts (`0.5–3.0 um/vx`, `along` & `across`). **Target core yield: `>= 0.25` overall (`>= 0.15` under correlated noise at `9.362 um`).** Report full risk-vs-coverage curves and abstention breakdown by reason.
- **(c) Principled Derivation & Zero Ad-Hoc Leakage:** Derive decision thresholds analytically or via an explicit exchangeable/parametric null (with stated assumptions). **Do not** tune cut-points to rescue a single observed failure mode.
- **(d) Exact Semantics of Negative Lag-Drop Ratios (`ratio << 0`):** Provide a rigorous mathematical and physical explanation of why `(lag(d) - lag(0.75)) / predicted_span` drops well below zero (e.g., `-0.25` to `-4.11`): separate reduced-stencil variance inflation (VIF), inner-peak sharpening, finite-SNR peak jumping, and non-monotonic demixing instability. Explicitly state whether each proposed method is one-sided, two-sided, or symmetric/regression-based, and how it handles negative slopes or sign reversals.

---

## Problem B · Exact 2D-Smoothed 3D-Stencil Covariance Operator `(Sigma_E, Sigma_O)`

### Setting & Diagnosed Bug
At `n_st` outward stations indexed by `j, k in {0, ..., n_st - 1}`:
- Surface `A` and surface `B` are sampled from a 3D volume via trilinear interpolation. At every masked 2D pixel `(y, x)`, the exact 8-voxel flat indices `ids_a[j], ids_b[j]` and nonnegative trilinear weights `wts_a[j], wts_b[j]` are known.
- The raw sampled images are then 2D **mask-normalized Gaussian-smoothed** (`sigma = 1.35 px`) on the binary valid mask `mask_2d` (denote `G_norm(f) = (G_sigma * (mask * f)) / max(G_sigma * mask, eps)`), yielding even and odd depth profiles:
  - `E_k = 0.5 * (G_norm(A_k) + G_norm(B_k))`
  - `O_k = 0.5 * (G_norm(A_k) - G_norm(B_k))`
- The 3D background noise field has marginal variance `bg_var` and is either white or separable 3D exponentially correlated: `K((dz, dy, dx)) = exp(-|dz| / lambda_perp - hypot(dy, dx) / lambda_par)`.

**The current approximation (suspected bug):**
- It computes a single-pixel (unsmoothed) trilinear stencil covariance `c_XY(j, k)` between station `j` of surface `X` and station `k` of surface `Y`, then forms `0.25 * (c_AA + c_BB +/- c_AB +/- c_BA) * bg_var * kern_e`, where `kern_e` is the scalar mean squared weight energy of the mask-normalized 2D Gaussian kernel (optionally scaled by a heuristic factor for `lambda_par > 0.25`).
- **Why this fails:** Trilinear interpolation attenuates *high spatial frequencies*, not the low-frequency band retained after `sigma = 1.35 px` 2D Gaussian smoothing. Multiplying single-pixel trilinear variance shrinkage `(c_AA + c_BB)` by scalar `kern_e` **double-counts high-frequency attenuation** and underestimates the true variance of smoothed `E_k` and `O_k`.
- On unequal sampling grids (planar constant-phase chart `A` vs `1.08x` phase-sweeping chart `B`), whichever direction causes stronger trilinear interpolation on the source chart (`on_centres B_to_A` and `half_way A_to_B`) suffers systematically underestimated `(Sigma_E, Sigma_O)`, inflating generalized profile goodness-of-fit statistics (`gof_even_joint`, `gof_odd_joint`) and creating a **`~3.5x` `(lattice_phase x direction)` swing** in rejection rates and downstream false-`SUPPORT` exposure.

### Required Solution & Analysis
1. Derive the **exact covariance** `Cov(G_norm(X_j), G_norm(Y_k))` between two 2D mask-normalized Gaussian-smoothed, 3D trilinearly sampled random fields (including exact cross-pixel `p != q` trilinear-weight and 3D-correlation terms, and boundary mask normalization).
2. Design a **fast, numerically stable algorithm** (e.g., Monte Carlo Rademacher/Hutchinson probe? separable 2D FFT / sparse banded cross-pixel contraction? exact localized Gaussian window sum?) that computes `(Sigma_E, Sigma_O)` within controlled accuracy (`< 2%` relative Frobenius error vs brute-force exact covariance) at negligible per-evaluation runtime (target `< 20 ms` on a `64 x 64` to `128 x 128` patch).
3. Include **input-conditioned PSD guarding**: check `min_eig(A) / max_eig(A) < 1e-6` (and symmetric projection / eigenvalue flooring), returning an explicit fallback/abstention flag when near-singular.
4. Provide **unit tests** explicitly verifying invariance across all four combinations of `({on_centres, half_way} x {A_to_B, B_to_A})` on a `1.08x` unequal grid (white and correlated 3D noise), plus exact comparison against a brute-force Monte Carlo empirical covariance (`>= 5,000` independent 3D noise realizations).
5. **Analyze the interaction with Problem A:** Explicitly measure and explain how correcting the variance underestimate in `(Sigma_E, Sigma_O)` shifts `gof_even_joint`, `gof_odd_joint`, and **oblique-structure false-`SUPPORT` exposure** when evaluated without and with Problem A's guard.

---

## Required Deliverables
1. **Analytical derivations** for Problem A (`>= 3` distinct operators + non-identifiability theorem/boundary) and Problem B (exact smoothed-stencil covariance + complexity scaling).
2. **Runnable NumPy/SciPy reference code** (no GPU required, no external neural dependencies, deterministic `np.random.SeedSequence` seeding).
3. **Deterministic synthetic generator** covering planar & curved charts, `1.08x` unequal grids, `8.640` & `9.362 um/vx`, white & correlated 3D noise (`sigma_corr = 0.6 vx` and separable exponential), all `H0`/`H1` scenarios above, and explicit forward-inverse landmark verification (`y - d(y) = x`).
4. **Unit tests** covering both problems (including invariance of Problem B across all 4 `lattice_phase x direction` cells, PSD guarding, and negative lag-drop ratio reproduction/explanation).
5. **Runtime and memory scaling estimates** for CPU execution (`N = 10^3` to `10^5` evaluations).
6. **Falsification criteria** for every proposal and **one smallest decisive local experiment** distinguishing the top two Problem A candidates.
7. **Short ranked recommendation** separating computed synthetic outcomes from predictions, including exact conditions under which every method must abstain.

## Limits & Governance
This is a standalone synthetic methods study. **Synthetic data only.** No private data, real-CT volumes, coordinates, neural training, pretrained weights, remote compute allocation, repository access, challenge submissions, or downstream attribution/promotion decisions are permitted or required.
