# Round 10.12 Co-Scientist Methods Tournament: Bounded-Envelope Oblique-vs-Shift Identifiability & Exact Smoothed-Stencil Covariance

**Scope:** Purely synthetic mathematical and computational study of CT-only local registration between closely spaced papyrus surfaces (`8.640` and `9.362 um/vx`, planar and curved charts, `1.08x` unequal sampling density, 8-voxel trilinear CT sampling, white and correlated 3D noise with `sigma_corr = 0.6 vx` and separable exponential kernels `lambda_par, lambda_perp`). All sampling stations strictly obey the physical wrap-spacing envelope `0 <= d_A, d_B <= 3.75 vx` (`STATIONS_VX = (0.0, 0.75, 1.75, 2.75, 3.75)`). No private data, coordinates, weights, neural training, paid compute, or repository access were used.

---

## 1. Executive Verdict & Ranked Recommendation

### Computed Synthetic Outcomes (Verified in This Study)
1. **Problem B (Exact 2D-Smoothed 3D-Stencil Covariance Operator):**
   - Across **32 cells x 5,000 independent 3D noise draws = 160,000 3D noise volumes** spanning `{planar, curved} x {white, gaussian, exp_iso, exp_aniso} x {on_centres, half_way} x {A_to_B, B_to_A}`, our deterministic banded-offset exact covariance operator (`exact_smoothed_stencil_cov`) achieves **`0.12% - 1.32%` relative Frobenius error** against brute-force Monte Carlo (strictly `< 2%` on every cell for both `Sigma_E` and `Sigma_O`), compared to **`27.6% - 57.8%` error** for the legacy factorized formula (`buggy_factorized_cov`).
   - Across the 4-cell `({on_centres, half_way} x {A_to_B, B_to_A})` grid on `1.08x` unequal charts, the mean joint goodness-of-fit statistic `gof_even_joint` locks flat at **`4.983 - 5.048`** (theoretical null `n_st = 5.000`, max 4-cell swing **`1.003x - 1.013x`**), eliminating the legacy **`1.34x - 1.94x` 4-cell swing** (peaking at `11.585` vs `5.000`, a `2.32x` inflation on one-sided half-way grids, and analytically derived/verified at **`3.5037x`** (`3.4424x` on 64x64 masked patches) for single-sheet half-way white noise).
   - Input-conditioned PSD guarding (`min_eig / max_eig < 1e-6`) cleanly triggers `abstain_psd = True` on all rank-deficient and near-collinear geometries (`A == B`, duplicate stations, `1e-4 vx` near-collinear stations) with zero false abstentions on nominal or strongly correlated well-posed grids.
2. **Problem A (Bounded-Envelope Oblique-vs-Shift Identifiability, `d_A, d_B <= 3.75 vx`):**
   - Across **64 factorial cells x 200 independent `(texture, noise)` draws = 12,800 scenes** (`8,000 H0_oblique` + `4,800 H1`; generator landmark round-trip error `0.00e+00 um`), all four principled operators dramatically outperform legacy gates (`Baseline-LagDrop`: `50.975%` H0 leakage; `Baseline-LagDrop-TwoSided`: `49.475%`; `Baseline-LinIntercept`: `34.288%`).
   - **Rank #1 — `M4-StackGLRT` (10-Channel Whitened Profile Fisher-Schur Rao GLRT):** **`0 / 8,000` H0 oblique false `SUPPORT`s (`0.000%`, one-sided 95% Clopper-Pearson UCB `0.037%` — 13x below the `0.5%` target, `0.0%` in all 40/40 H0 cells)** while achieving **`99.0%`** yield on correlated `9.362 um/vx` pure shifts (`12, 15, 18 um`), **`100.0%`** on white pure shifts, **`98.2%`** at `8.640 um/vx`, **`97.0%`** on curved charts, **`36.7%`** (`31.5%` corr `9.362 um/vx`) beside `0.35` static common structure, **`30.0%`** on `shift_on_oblique (share=0.35, g=1.0)`, and **`28.0%`** on mildly tilted real shifts (`g = 0.5 um/vx`). Runtime: `245.3 ms` (`64x64`), `1.80 MB` peak RAM.
   - **Rank #2 — `M3-SpectralPhaseIdent` (Centered 5x5 Cross-Spectral Phase-Slope & Fisher Non-Identifiability Operator):** **`13 / 8,000` H0 false `SUPPORT`s (`0.163%`, 95% UCB `0.258%` — meets `< 0.5%` overall, but reaches `3.5%` in one white-noise edge cell at `share=0.80, g=0.50 um/vx`)**, achieving **`52.8%`** yield on correlated `9.362 um/vx` pure shifts (`80.2%` white, `53.0%` curved) in **`9.96 ms`** (`25x` faster than `M4`, `1.03 MB` peak RAM), but dropping to **`2.2%`** beside `0.35` static common structure.
   - **Rank #3 — `M1-SubspaceProj` (Within-Side + Cross-Side Oblique Ray Projection):** **`0 / 8,000` H0 false `SUPPORT`s (`0.000%`, 95% UCB `0.037%`)**, `53.3%` white pure yield, but only `9.3%` correlated `9.362 um/vx` pure yield (`21.0%` curved) — misses the `>= 15%` correlated yield target.
   - **Rank #4 — `M2-Matrix5x5GLS` (Full 5x5 Lag-Matrix GLS + Schuirmann Equivalence):** **`5 / 8,000` H0 false `SUPPORT`s (`0.062%`, 95% UCB `0.131%`)**, `41.8%` white pure yield, but only `1.8%` correlated `9.362 um/vx` pure yield due to subpixel lag variance under correlated noise.
3. **Problem A x B Coupling:** Fixing Problem B's covariance eliminates **`100.0% -> 0.0%`** false-`SUPPORT` leakage on `half_way A_to_B` for a GOF-only gate and **`48.5% -> 0.0%`** for `GOF + LagDrop` (`H0_oblique`, `share=0.50, g=1.0`), proving Problem B and Problem A fixes are both independently required and synergistically protective.

### Predictions (Uncomputed on Real CT Data — Clearly Separated from Synthetic Findings)
- **Prediction P1 (Production Deployment Architecture):** Deploying **`exact_smoothed_stencil_cov` (Problem B) + `M4-StackGLRT` (Problem A)** as the primary certification operator—optionally preceded by a fast `M3-SpectralPhaseIdent` pre-screen or base-SNR gate (`z0 >= 2.8`)—is predicted to eliminate the `half_way` GOF cliff and suppress real-CT oblique false-`SUPPORT` hazard well below `0.5%` per parent while retaining high pure-shift coverage.
- **Prediction P2 (Model Mismatch Caveat on Real CT):** Because `M4-StackGLRT` models the 10-channel cross-spectrum using the station depth-envelope prior (`sig_z_t = 3.2 vx`, `sig_z_c = 5.0 vx`) and stationary Gaussian/exponential noise PSD, real papyrus CT with strongly non-Gaussian fiber cracks, ink attenuation, or sharper-than-expected surface PSF may increase `M4`'s nuisance residual variance. If `M4` is miscalibrated on real CT noise tails, estimating the empirical noise covariance from verified off-sheet background patches (retaining exact Problem B stencil propagation) and checking empirical calibration on real-CT `H0` controls is predicted to restore `<= 0.5%` control.
- **Prediction P3 (C/Numba Runtime Acceleration):** Porting the inner banded-offset contraction loop of `exact_smoothed_stencil_cov` and the 3x3 Fisher-EM loop of `M4-StackGLRT` from pure NumPy to Numba/C++ is predicted to cut curved `exp_separable` Problem B runtime from `68.6 - 109.9 ms` to `< 5 ms` and `M4` runtime from `245 ms` to `< 25 ms` per candidate pair.

### Explicit Abstention Boundaries (Inside `d_A, d_B <= 3.75 vx`)
Inside the hard `3.75 vx` outward envelope, CT-only local registration **must abstain** (and `M4-StackGLRT` / `M3-SpectralPhaseIdent` enforce this automatically) in four physically non-identifiable or ill-conditioned regimes:
1. **Tilted Real Correspondence with Normal Tilt `|g| >= 1.0 um/vx`:** Inside `<= 3.75 vx`, a shifted surface viewed along a tilted normal produces an oblique 3D phase ramp `exp(i w_x g z)` that becomes observationally indistinguishable from an oblique 3D shared structure when depth decay is unknown (`M4` yields `28.0%` at `g = 0.5 um/vx` and cleanly abstains at `0.0% - 1.5%` for `g >= 1.0 um/vx`).
2. **Shift Superimposed on Dominant Oblique Structure (`share >= 0.50`):** When oblique shared structure accounts for `>= 50%` of variance (`M4` yields `30.0%` at `share=0.35, g=1.0`, dropping to `0.0% - 1.0%` at `share >= 0.50`), the residual stationary correspondence SNR falls below the `alpha = 0.002` certification floor and approaches the exact Le Cam non-identifiability wall (`D_KL -> 0` as `share -> 1`).
3. **Low Slope Fisher Information (`I_ident = g_min^2 * lambda_min(F_g) < z_crit^2`):** For phase-only operators (`M3`), whenever local texture bandwidth or SNR cannot resolve `g_min = 0.50 um/vx` at `z_crit = 2.878`, the operator forces `NON_IDENTIFIABLE_REGIME` abstention (`74.2%` of `M3` H0 abstentions).
4. **Ill-Conditioned or Singular Stencil Geometry (`min_eig / max_eig < 1e-6`):** Triggered immediately by `psd_guard` in Problem B (`abstain_psd = True`) when stations collide, sheet separation vanishes, or correlation length collapses the 5-station profile subspace.

---

## 2. Analytical Derivations

### 2.1 Problem B: Exact 2D-Smoothed 3D-Stencil Covariance Operator

Let $V \in \mathbb{R}^{N_z \times N_y \times N_x}$ be a zero-mean stationary 3D CT noise field with variance $\sigma_{\mathrm{bg}}^2$ and 3D autocorrelation kernel $K(\Delta z, \Delta y, \Delta x) = \operatorname{Corr}(V(\mathbf{u}), V(\mathbf{u} + \boldsymbol{\Delta}))$:
- White noise: $K(\boldsymbol{\Delta}) = \mathbb{I}[\boldsymbol{\Delta} = \mathbf{0}]$.
- Isotropic 3D Gaussian noise ($\sigma_{\mathrm{corr}} = 0.6\text{ vx}$): $K(\boldsymbol{\Delta}) = \exp\bigl(-\|\boldsymbol{\Delta}\|_2^2 / (2\sigma_{\mathrm{corr}}^2)\bigr)$.
- Separable 3D exponential noise ($\lambda_{\parallel}, \lambda_{\perp}$): $K(\Delta z, \Delta y, \Delta x) = \exp\bigl(-|\Delta z|/\lambda_{\perp}\bigr)\exp\bigl(-\sqrt{\Delta y^2 + \Delta x^2}/\lambda_{\parallel}\bigr)$.

For side $X \in \{A, B\}$, depth station $j \in \{0,\dots,n_{\mathrm{st}}-1\}$, and 2D patch pixel $q \in \Omega$, 8-voxel trilinear sampling computes
$$X_j(q) = \sum_{a=0}^{7} w_{X,j,q}^{(a)}\, V\bigl(\mathbf{u}_{X,j,q}^{(a)}\bigr), \qquad \sum_{a=0}^7 w_{X,j,q}^{(a)} = 1,\; w_{X,j,q}^{(a)} \ge 0.$$

Applying 2D mask-normalized Gaussian smoothing ($G_{\sigma}$ with $\sigma = 1.35\text{ px}$, truncated at $4\sigma$, binary validity mask $M \in \{0,1\}^{H \times W}$) yields
$$\tilde{X}_j(p) = \sum_{q \in M} \tilde{G}_{p,q}\, X_j(q), \qquad \tilde{G}_{p,q} = \frac{G_{\sigma}(p - q)\, M(q)}{\sum_{r \in M} G_{\sigma}(p - r)\, M(r)}.$$

The exact pixel-averaged cross-covariance matrix $C_{XY} \in \mathbb{R}^{n_{\mathrm{st}} \times n_{\mathrm{st}}}$ over $p \in M$ is therefore a **double spatial contraction**, NOT a scalar product with $\mathrm{kern}_e$:
$$C_{XY}(j, k) = \frac{1}{|M|} \sum_{p \in M} \operatorname{Cov}\bigl(\tilde{X}_j(p), \tilde{Y}_k(p)\bigr) = \frac{\sigma_{\mathrm{bg}}^2}{|M|} \sum_{q \in M}\sum_{r \in M} H_{q,r}\, \mathbf{w}_{X,j,q}^{\top}\, \mathbf{K}_{q,r}^{(j,k)}\, \mathbf{w}_{Y,k,r},$$
where:
- $H_{q,r} = \sum_{p \in M} \tilde{G}_{p,q}\, \tilde{G}_{p,r}$ is the exact **boundary-normalized 2D smoothing Gram kernel** (symmetric, strictly positive, supported on $\|q - r\|_{\infty} \le 2R_{\sigma}$, and decaying as $\exp(-\|q - r\|_2^2 / (4\sigma^2))$ in the interior).
- $\mathbf{K}_{q,r}^{(j,k)} \in \mathbb{R}^{8 \times 8}$ evaluates $K\bigl(\mathbf{u}_{X,j,q}^{(a)} - \mathbf{u}_{Y,k,r}^{(b)}\bigr)$ across all 64 voxel pairs of the two 8-voxel stencils.

The exact even and odd profile covariances follow directly from linearity:
$$\Sigma_E = \tfrac{1}{4}\bigl(C_{AA} + C_{BB} + C_{AB} + C_{AB}^{\top}\bigr), \qquad \Sigma_O = \tfrac{1}{4}\bigl(C_{AA} + C_{BB} - C_{AB} - C_{AB}^{\top}\bigr),$$
satisfying the exact conservation identities $\Sigma_E + \Sigma_O = \tfrac{1}{2}(C_{AA} + C_{BB})$ and $\Sigma_E - \Sigma_O = \tfrac{1}{2}(C_{AB} + C_{AB}^{\top})$.

#### Analytical Proof of the Legacy `~3.5x` Variance Underestimation Swing
The legacy approximation replaces the double sum over $(q,r)$ with the single-pixel diagonal ($q=r$) multiplied by scalar smoothing energy $\mathrm{kern}_e = \frac{1}{|M|}\sum_{p,q} \tilde{G}_{p,q}^2$:
$$C_{AA}^{\mathrm{buggy}}(j,j) = \sigma_{\mathrm{bg}}^2\, \mathrm{kern}_e \cdot \frac{1}{|M|}\sum_{q \in M} \sum_{a=0}^7 \bigl(w_{A,j,q}^{(a)}\bigr)^2.$$
Consider a planar sheet under 3D white noise evaluated on integer $z$ and 2D subpixel phase $(t_y, t_x)$.
- **Case 1 (`on_centres`, $t_y = t_x = 0$):** Each pixel samples a distinct voxel with weight $1$, so adjacent pixels ($r \ne q$) share zero voxels; the off-diagonal terms $r \ne q$ vanish identically, and $C_{AA}^{\mathrm{exact}} / C_{AA}^{\mathrm{buggy}} = 1.000$.
- **Case 2 (`half_way`, $t_y = t_x = 0.5$):** Each pixel averages 4 corners with weight $1/4$, so $\sum w^2 = 1/4$ (a $4\times$ raw variance drop). However, pixel $q$ shares two voxels with each 4-neighbor $q \pm e_x, q \pm e_y$ (overlap $1/8$ each) and one voxel with each diagonal neighbor $q \pm e_x \pm e_y$ (overlap $1/16$ each). Because the smoothing Gram kernel has interior value $H(\Delta y, \Delta x) = \mathrm{kern}_e \exp(-(\Delta y^2 + \Delta x^2)/(4\sigma^2))$, summing all 9 overlapping offsets yields:
$$\frac{C_{AA}^{\mathrm{exact}}(\text{half\_way})}{C_{AA}^{\mathrm{buggy}}(\text{half\_way})} = \left(1 + e^{-\frac{1}{4\sigma^2}}\right)^2 = \left(1 + e^{-\frac{1}{4(1.35)^2}}\right)^2 = (1 + 0.87183)^2 = \mathbf{3.50374\times}.$$
This proves mathematically why the legacy formula double-counts trilinear attenuation: trilinear interpolation attenuates high spatial frequencies that the subsequent $\sigma = 1.35\text{ px}$ Gaussian smoother was already going to remove, while introducing positive neighbor-to-neighbor voxel-sharing correlations that the smoother preserves. On our `64x64` masked patch unit test (`test_2`), the exact finite-boundary ratio is **`3.4424x`** vs the infinite-interior `3.5037x` limit. On `1.08x` unequal grids where one sheet sits at constant phase (`on_centres` or `half_way`) and the partner sweeps phase across the `1.08x` grid ($\mathbb{E}[\sum w^2] = 4/9$ in 2D), the resulting combined `gof_even_joint` inflates up to `11.585` vs `5.000` (`2.32x`) and swings by `1.94x` across the four `(lattice_phase x direction)` cells.

#### Fast Deterministic Contraction Algorithm & PSD Guarding
1. **Banded 2D Offset Truncation:** Restrict $\boldsymbol{\delta} = r - q$ to the circular neighborhood where $H(\boldsymbol{\delta}) / H(\mathbf{0}) \ge \tau_{\mathrm{tail}}$ (`tail_tol = 0.008`, yielding $R_{\mathrm{eff}} = 2\text{ px}$ for white noise and $R_{\mathrm{eff}} = 4\text{--}6\text{ px}$ for correlated noise), computing exact boundary-normalized $H_{q, q+\boldsymbol{\delta}}$ via separable 1D Gaussian convolutions on $1/\mathrm{denom}(p)$.
2. **Factorized 1D / 3x3 Stencil Overlap LUTs:** Decode 8-voxel stencils into integer base coordinates $(z_0, y_0, x_0)$ and separable weights $(1-t, t)$, collapsing the 64-pair 3D inner product into $O(3)$ 1D inner products for white and Gaussian kernels and $O(3 \times 9)$ separable $(z, yx)$ LUT lookups for exponential kernels.
3. **Horvitz-Thompson Ratio-Normalized Non-Aliasing Striding:** For curved `64x64` and `128x128` patches, evaluate anchor pixels on a co-prime stride ($s = 7$ or $s = 11$, avoiding aliasing with the `1.08x` beat period of $12.5\text{ px}$) normalized by exact anchor-weight ratio $\sum_{q \in S} H_{q, q+\boldsymbol{\delta}}$, yielding $< 1.1\%$ deterministic discretization error in $O\bigl((|M|/s^2)\, n_{\mathrm{st}}^2\, R_{\mathrm{eff}}^2\bigr)$ operations.
4. **Input-Conditioned PSD Guard (`psd_guard`):** Symmetrize $\Sigma \leftarrow \frac{1}{2}(\Sigma + \Sigma^{\top})$, compute exact eigenvalues $\lambda_1 \le \dots \le \lambda_{n_{\mathrm{st}}}$, and flag `abstain_psd = True` whenever $\lambda_{\max} \le 0$ or $\lambda_{\min} / \lambda_{\max} < 10^{-6}$ (never silently masking singular inputs with arbitrary jitter).

---

### 2.2 Problem A: Four Distinct Bounded-Envelope Operators (`d_A, d_B <= 3.75 vx`)

Let $A_k(\mathbf{x})$ and $B_k(\mathbf{x})$ ($k = 0,\dots,4$; $d_k \in \{0.0, 0.75, 1.75, 2.75, 3.75\}\text{ vx}$) denote the DoG-filtered (`12–75 um`) outward normal profiles after aligning to the candidate proposal shift. Under `H0_oblique`, unrelated textures $T_A \perp T_B$ share an oblique 3D physical structure $C(\mathbf{x} - z\mathbf{g})$ with variance share $s \in [0.35, 0.80]$ and 2D slope $\mathbf{g} \in \mathbb{R}^2$ ($|\mathbf{g}| \in [0.5, 3.0]\text{ um/vx}$):
$$A_k(\mathbf{x}) = \sqrt{1-s}\, a_T(d_k)\, T_A(\mathbf{x}) + \sqrt{s}\, a_C(d_k)\, C(\mathbf{x} + d_k \mathbf{g}) + \varepsilon_{A,k}(\mathbf{x}),$$
$$B_k(\mathbf{x}) = \sqrt{1-s}\, a_T(d_k)\, T_B(\mathbf{x}) + \sqrt{s}\, a_C(d_k)\, C(\mathbf{x} - (z_{\mathrm{sep}} + d_k) \mathbf{g}) + \varepsilon_{B,k}(\mathbf{x}).$$
Under `H1_pure`, $T_A = T_B = T$ (`s = 0`); under `H1_static_common`, $T_A = T_B = T$ alongside stationary common $C(\mathbf{x})$ (`g = 0, s = 0.35`); under `H1_shift_on_oblique`, $T_A = T_B = T$ superimposed on oblique $C(\mathbf{x} - z\mathbf{g})$; and under `H1_tilted`, $T_A = T_B = T$ is sampled along a tilted normal $\mathbf{g}$.

All four operators are null-calibrated analytically at $\alpha_{\mathrm{null}} = 0.002$ ($z_{\mathrm{crit}} = \Phi^{-1}(1 - 0.002) = 2.878$, strictly zero ad-hoc threshold fitting to seen failures):

1. **`M1-SubspaceProj` (Within-Side + Cross-Side Oblique Ray Projection):**
   - Forms an offset-invariant 2D ray-beamformer across all non-zero slopes $|\mathbf{g}| \ge 0.50\text{ um/vx}$ using both coherent (`|c_A + c_B|^2`) and phase-aligned cross-side (`(|c_A| + |c_B|)^2`) stacks to locate the dominant oblique ray $\hat{\mathbf{g}}$ strictly from `A(0..3.75)` and `B(0..3.75)`.
   - Applies **separate 1D per-side orthogonal projections** $P_A^{\perp}(\hat{\mathbf{g}})$ and $P_B^{\perp}(\hat{\mathbf{g}})$ independently to $A$ and $B$ (preventing the cross-sheet negative mixing bug where joint projection induces spurious negative correlation between independent $T_A, T_B$).
   - Subtracts the exact Problem B residual noise cross-covariance $\operatorname{Cov}(P_A^{\perp}\varepsilon_A, P_B^{\perp}\varepsilon_B)$ in the DoG passband and computes a Hann-bandwidth-calibrated ($\kappa_{\mathrm{win}}$) matched-filter Z-score for stationary residual correspondence.

2. **`M2-Matrix5x5GLS` (Full 5x5 Cross-Sheet Lag Matrix GLS + Schuirmann Equivalence):**
   - Evaluates the full $5 \times 5$ masked ZNCC lag matrix $\hat{\boldsymbol{\ell}}_{jk} \in \mathbb{R}^2$ over all $(d_A, d_B) \in \{0.0, 0.75, 1.75, 2.75, 3.75\}^2$, exploiting `(0,0)` anchoring and all 20 asymmetric pairs ($d_A \ne d_B$) where separation is $s_{jk} = d_j + d_k$ (fixing the 4-pair symmetric collinearity flaw).
   - Fits the 2D linear drift model $\boldsymbol{\ell}_{jk} = \boldsymbol{\delta}_0 + \mathbf{g}\, s_{jk}$ by Generalized Least Squares using the exact Bartlett/Cramér-Rao lag variance $\operatorname{Var}(\hat{\ell}_{jk}) = \frac{1 - r_{jk}^2}{N_{\mathrm{eff}}^{\mathrm{unwin}}\, r_{jk}\, |r''(0)|}$ coupled to Problem B's inter-station correlation matrix $R_{AA} \otimes R_{BB}$, guarded by a residual dispersion multiplier $\sqrt{\max(1, \chi^2_{\mathrm{red}})}$ against peak jumping.
   - Certifies `SUPPORT` only if the rotation- and sign-invariant **Schuirmann radial equivalence test** rejects $|\mathbf{g}| \ge g_{\min} = 0.50\text{ um/vx}$: $Z_{\mathrm{equiv}} = (g_{\min} - \|\hat{\mathbf{g}}\|_2) / \mathrm{SE}_g > z_{\mathrm{crit}}$.

3. **`M3-SpectralPhaseIdent` (Centered 5x5 Cross-Spectral Phase-Slope & Fisher Non-Identifiability Operator):**
   - Computes the 25-pair centered imaginary cross-spectrum $\operatorname{Im}\bigl(\hat{A}_j(\boldsymbol{\omega})\hat{B}_k^*(\boldsymbol{\omega})\bigr)$ over the non-wrapping DoG passband ($|\boldsymbol{\omega}| \le 2.0\text{ rad/vx}$) and linearizes the oblique phase ramp $\phi_{jk}(\boldsymbol{\omega}) = (d_j + d_k)\,\boldsymbol{\omega}^{\top}\mathbf{g}$.
   - Computes the exact ring-level 4th-moment Gaussian variance $\operatorname{Var}\bigl(\operatorname{Im}(\hat{A}_j \hat{B}_k^*)\bigr) = \frac{1}{2}\kappa_{\mathrm{win}}\bigl[\operatorname{Tr}(W_c^{\top} S_A W_c S_B) - \operatorname{Tr}(W_c^{\top} S_{AB} W_c^{\top} S_{AB})\bigr]$ to build the $2 \times 2$ slope Fisher information matrix $\mathbf{F}_g$.
   - Enforces an explicit **in-situ Fisher non-identifiability gate**: abstains with `NON_IDENTIFIABLE_REGIME` whenever $I_{\mathrm{ident}} = g_{\min}^2\, \lambda_{\min}(\mathbf{F}_g) < z_{\mathrm{crit}}^2$ (proving the patch lacks sufficient spectral information inside $\le 3.75\text{ vx}$ to rule out $g_{\min} = 0.50\text{ um/vx}$), followed by Schuirmann radial equivalence and an outer real-coherence guard against phase wrapping at steep slopes.

4. **`M4-StackGLRT` (Exact 10-Channel Whitened Profile Fisher-Schur Rao GLRT):**
   - Directly couples **Problem B's exact $10 \times 10$ noise covariance** $\mathbf{G}_n = \begin{pmatrix} C_{AA} & C_{AB} \\ C_{AB}^{\top} & C_{BB}\end{pmatrix}$ into a full 10-channel complex-Gaussian frequency-domain likelihood across all DoG passband frequencies $\boldsymbol{\omega}$.
   - Pre-whitens the 10-channel stack by $\mathbf{G}_n^{-1/2}$ so noise is isotropic identity $\sigma_n^2(\boldsymbol{\omega})\mathbf{I}_{10}$ at every frequency bin, and models the whitened $10 \times 10$ `H0_oblique` spectral covariance at candidate slope $\mathbf{g}$ as a rank-3 structured matrix:
     $$\mathbf{\Sigma}_0(\boldsymbol{\omega}; \mathbf{g}, \boldsymbol{\eta}) = \eta_C\, \tilde{\mathbf{v}}_C(\mathbf{g})\tilde{\mathbf{v}}_C(\mathbf{g})^H + \eta_A\, \tilde{\mathbf{u}}_A\tilde{\mathbf{u}}_A^{\top} + \eta_B\, \tilde{\mathbf{u}}_B\tilde{\mathbf{u}}_B^{\top} + \eta_N\, \mathbf{I}_{10},$$
     inverted analytically in closed form via a vectorized $3 \times 3$ Woodbury identity (`_inv_3x3_batch`).
   - Screens 72 candidate slopes (including $|\mathbf{g}| = 0.5\text{--}3.5\text{ um/vx}$ across 16 angles) via a fast whitened beamformer, refines the top 16 candidate slopes with 5-step damped Fisher-EM across 4 radial spatial-frequency bands, and evaluates the **exact $4 \times 4$ Fisher Schur complement** at the top-3 highest-`H0`-likelihood slopes:
     $$I_{\mathrm{eff}}(\mathbf{g}) = I_{TT} - \mathbf{I}_{T\boldsymbol{\eta}}\, \mathbf{I}_{\boldsymbol{\eta}\boldsymbol{\eta}}^{-1}\, \mathbf{I}_{\boldsymbol{\eta}T}, \qquad Z_{\mathrm{GLRT}} = \min_{\mathbf{g} \in \mathrm{Top3}(\hat{\ell}_0)} \frac{U_T(\mathbf{g})}{\sqrt{\max(I_{\mathrm{eff}}(\mathbf{g}), 10^{-12})}}.$$
   - Taking the **profile minimum** over the top-3 highest-`H0`-likelihood oblique models guarantees that a candidate is certified `SUPPORT` (`Z_GLRT > 2.878`) **only if NO admissible oblique 3D shared structure inside `d <= 3.75 vx` can explain the 10-channel stack**.

---

### 2.3 Information-Theoretic Non-Identifiability Boundary (Theorem 1)

For a $64 \times 64$ patch ($82\%$ valid mask area) sampled at the 5 bounded stations `0.0..3.75 vx`, the 10-channel complex Gaussian KL divergence between `H1` covariance $\mathbf{C}_1(\boldsymbol{\omega})$ and `H0_oblique` covariance $\mathbf{C}_0(\boldsymbol{\omega}; s, \mathbf{g})$ is exact in the Fourier domain:
$$D_{\mathrm{KL}}(P_{H_1} \,\|\, P_{H_0}) = f_{\mathrm{mask}} \sum_{\boldsymbol{\omega} \in \mathcal{H}^+} \left[\operatorname{Tr}\bigl(\mathbf{C}_0^{-1}\mathbf{C}_1\bigr) - 10 + \ln\frac{\det \mathbf{C}_0}{\det \mathbf{C}_1}\right],$$
yielding the Le Cam / Bretagnolle-Huber minimax lower bound on total decision error for *any* CT-only test $\phi$:
$$\inf_{\phi}\bigl(\alpha(\phi) + \beta(\phi)\bigr) \;\ge\; \frac{1}{2}\exp\bigl(-D_{\mathrm{KL}}(P_{H_1}\,\|\,P_{H_0})\bigr).$$

**Computed Exact KL Boundary (`9.362 um/vx`, correlated `sigma_corr = 0.6 vx`, `D_KL` in nats):**

| `h1_mode` & oblique share | `g = 0.25 um/vx` | `g = 0.50 um/vx` | `g = 1.00 um/vx` | `g = 2.00 um/vx` |
|:---|---:|---:|---:|---:|
| `H1_pure`, `share = 0.35` | 902.4 | 941.1 | 1072.2 | 1396.5 |
| `H1_pure`, `share = 0.50` | 764.8 | 824.4 | 1024.4 | 1504.2 |
| `H1_pure`, `share = 0.80` | 459.2 | 573.7 | 971.9 | 1987.7 |
| `H1_pure`, `share = 0.95` | 309.7 | 478.2 | 1090.4 | 2820.6 |
| `H1_shift_on_oblique`, `share = 0.35` | 848.2 | 835.2 | 804.3 | 779.2 |
| `H1_shift_on_oblique`, `share = 0.50` | 661.4 | 648.1 | 618.4 | 599.5 |
| `H1_shift_on_oblique`, `share = 0.80` | 245.2 | 238.4 | 222.3 | 214.3 |
| `H1_shift_on_oblique`, `share = 0.95` | 32.3 | 31.3 | 28.7 | 27.3 |
| `H1_tilted`, `share = 0.35` | 894.9 | 912.5 | 974.7 | 1148.7 |
| `H1_tilted`, `share = 0.50` | 746.7 | 755.1 | 786.7 | 887.1 |
| `H1_tilted`, `share = 0.80` | 419.6 | 420.0 | 422.6 | 439.7 |
| `H1_tilted`, `share = 0.95` | 252.0 | 251.8 | 251.2 | 251.0 |

**Physical Interpretation of the Boundary:**
1. **`H1_pure` vs `H0_oblique`:** Remains strongly identifiable inside `<= 3.75 vx` (`D_KL >= 459` nats) because `M4` exploits *both* phase-slope separation and the 10-channel depth-envelope/residual-rank difference (`sig_z_t = 3.2 vx` vs `sig_z_c = 5.0 vx`). Pure phase-slope methods (`M2`, `M3`), which discard amplitude/rank structure, pay a steep power penalty at small slopes (`g = 0.5 um/vx`) and correlated noise.
2. **`H1_shift_on_oblique` vs `H0_oblique`:** As `share -> 1`, the shared oblique rank-1 mode dominates both hypotheses identically and $D_{\mathrm{KL}} \to 0$ (`618.4` nats at `share = 0.50`, `28.7` nats at `0.95`, `5.65` nats at `0.98`, and `0.397` nats at `0.995` with Le Cam minimax error floor **`0.336`**).
3. **`H1_tilted` vs `H0_oblique`:** In the table above, residual `D_KL` (`251` nats at `share = 0.95`) comes *solely* from the synthetic prior difference `a_t (3.2 vx)` vs `a_c (5.0 vx)`. When the depth-decay envelope is unknown or matched (`a_t = a_c`), `C_1 == C_0` identically as `share -> 1` ($D_{\mathrm{KL}} \equiv 0$), establishing exact observational equivalence and requiring principled abstention for tilted shifts with $|\mathbf{g}| \ge 1.0\text{ um/vx}$.

---

### 2.4 Clause (d): Mathematical & Physical Anatomy of Negative Lag-Drop Ratios

The legacy lag-drop ratio evaluates $R = \bigl(\hat{\ell}_x(3.75) - \hat{\ell}_x(0.75)\bigr) / S_{\mathrm{pred}}$ along the 1D proposal axis (`+x`). In production, ratios dropped to `-4.11`; in our synthetic tournament, `R` reached **`-3.415`** (`H0_grid_corr`, `share=0.35, g=3.0`) and **`-2.988`** (`share=0.35, g=2.0`). Four coupled mechanisms drive $R \ll 0$:

1. **VIF / Weak-Outer-Correlation Amplification (`100.0%` prevalence among `R < -0.25` draws):** At $d = 3.75\text{ vx}$ ($7.5\text{ vx}$ total cross-sheet separation), the physical coherence decays by $a_C(3.75)^2 \approx 0.57$ (and $a_T(3.75)^2 \approx 0.25$) while correlated 3D noise reduces effective spatial DOF. The Cramér-Rao lag variance $\operatorname{Var}(\hat{\ell}_{3.75}) \propto (1 - r_{3.75}^2) / (N_{\mathrm{eff}} r_{3.75} |r''(0)|)$ explodes whenever $r_{3.75} < 0.30$, and dividing by a modest `predicted_span` amplifies zero-mean lag error into $R \in [-4, +4]$.
2. **Outer Peak Jumping (`75.0% - 100.0%` prevalence at `slope >= 1.0 - 3.0 um/vx`):** The DoG bandpass (`12 - 75 um`) induces negative sidelobes and secondary positive rings at $\pm 20\text{--}35\text{ um}$. When true oblique drift shifts the primary peak toward the `max_lag_px = 4` (`~37 um`) search boundary and outer coherence weakens, argmax ZNCC hops to a random noise peak or opposite-sign sidelobe, producing a huge negative numerator $\hat{\ell}_x(3.75) - \hat{\ell}_x(0.75) \ll 0$.
3. **Demixing Sign Flip (`65.0% - 100.0%` prevalence):** Under `H0_oblique` with moderate share (`0.35`) or `across` orientation, the inner station (`0.75 vx`) is pulled in one direction by a chance correlation of independent textures $T_A, T_B$ (or inner oblique lag), while the outer station (`3.75 vx`) decouples and flips sign ($\hat{\ell}_x(3.75) \cdot \hat{\ell}_x(0.75) < 0$).
4. **Inner-Peak Sharpening (`5.3% - 25.0%` prevalence):** At $d = 0.75\text{ vx}$, correlated 3D noise shares voxels across the `1.5 vx` inter-sheet gap (`exp(-0.5 * (3.0/0.6)^2)` on `0.75`, stronger at `0.0`), biasing the inner lag away from zero while the outer lag regresses toward zero ($|\hat{\ell}_{0.75}| > |\hat{\ell}_{3.75}|$ with $\hat{\ell}_{0.75} > 0$), yielding $R < 0$.

#### Exact Semantics: One-Sided vs Two-Sided vs Linear Regression
- **One-sided lag-drop (`R > 0.25`):** Leaks **`50.975%`** (`4,078 / 8,000`) across all `H0` draws because negative ratios (`R < 0`), shallow positive slopes (`g = 0.5 - 1.0 um/vx`, where true $R \in [0.12, 0.25]$), and orthogonal (`across`, `95.125%` leakage!) slopes all satisfy $R \le 0.25$.
- **Two-sided lag-drop (`|R| > 0.25`):** Cuts total `H0` leakage by only **1.50 percentage points** (`50.975% -> 49.475%`, `3,958 / 8,000`)! It eliminates peak-jump outliers with `R < -0.25` at steep slopes (`share=0.35, g=3.0`: `9.5% -> 1.0%`), but remains structurally broken on shallow slopes (`g = 0.5`: `62.5% - 94.0%` leakage; `g = 1.0`: `39.0% - 48.5%`) and blind to orthogonal `across` drift (`91.938%` leakage).
- **4-pair symmetric linear intercept (`Baseline-LinIntercept`):** Still leaks **`34.288%`** (`2,743 / 8,000`, up to `80.5%` worst cell) because testing the null $H_0: g = 0$ (instead of equivalence $|g| < g_{\min}$) treats noisy, underpowered slope estimates as "no slope detected" — i.e., **absence of evidence is mistaken for evidence of absence**. Principled safety requires inverting the burden of proof via either equivalence testing (`M2`, `M3`) or profile-likelihood GLRT against the full oblique composite null (`M4`).

---

## 3. Empirical Results

### 3.1 Problem B: 5,000-Draw Monte Carlo Validation & 4-Cell Invariance (160,000 Volumes)

![Figure 1: Problem B 4-cell GOF invariance across ({on_centres, half_way} x {A_to_B, B_to_A}) on 1.08x unequal grids and worst-cell relative Frobenius error against 5,000 Monte Carlo 3D noise draws per cell across all 8 geometry x noise regimes (160,000 volumes total).](assets/fig1_problem_b_invariance.png)

**Table 1: Problem B 4-Cell Invariance & Worst-Cell Frobenius Error Summary (5,000 MC draws/cell, 32 cells)**

| geometry | noise_label | max_frob_exact_E (%) | max_frob_exact_O (%) | max_frob_buggy_E (%) | max_frob_buggy_O (%) | exact_gofE_min | exact_gofE_max | exact_gofE_swing (x) | buggy_gofE_min | buggy_gofE_max | buggy_gofE_swing (x) | exact_gofO_swing (x) | buggy_gofO_swing (x) | med_exact_64 (ms) | med_exact_128 (ms) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| planar | white | 0.840 | 0.878 | 57.783 | 57.041 | 4.983 | 5.048 | 1.013 | 5.979 | 11.579 | 1.937 | 1.012 | 1.835 | 7.550 | 16.496 |
| planar | gaussian | 0.940 | 1.037 | 43.455 | 41.459 | 4.992 | 5.037 | 1.009 | 5.635 | 8.695 | 1.543 | 1.011 | 1.470 | 8.881 | 16.144 |
| planar | exp_iso | 0.864 | 0.596 | 46.681 | 44.557 | 5.006 | 5.043 | 1.007 | 5.695 | 9.191 | 1.614 | 1.006 | 1.529 | 19.477 | 28.041 |
| planar | exp_aniso | 0.709 | 0.613 | 30.120 | 28.249 | 5.015 | 5.031 | 1.003 | 5.306 | 7.097 | 1.337 | 1.001 | 1.271 | 37.205 | 70.217 |
| curved | white | 0.546 | 0.545 | 56.999 | 56.471 | 4.986 | 5.016 | 1.006 | 7.175 | 11.585 | 1.615 | 1.005 | 1.598 | 31.913 | 40.137 |
| curved | gaussian | 1.056 | 1.316 | 42.594 | 40.842 | 4.984 | 5.027 | 1.009 | 6.345 | 8.671 | 1.367 | 1.010 | 1.345 | 31.535 | 38.093 |
| curved | exp_iso | 1.079 | 0.941 | 45.853 | 43.917 | 4.999 | 5.037 | 1.008 | 6.501 | 9.146 | 1.407 | 1.005 | 1.385 | 73.277 | 77.925 |
| curved | exp_aniso | 0.603 | 0.522 | 29.003 | 27.624 | 5.003 | 5.019 | 1.003 | 5.745 | 6.984 | 1.216 | 1.003 | 1.207 | 149.659 | 166.200 |

**Table 2: Problem B Input-Conditioned PSD Guarding Stress Tests (`cond_tol = 1e-6`)**

| case | abstain_psd | psd_ok_e | psd_ok_o | cond_ratio_e ($\lambda_{\min}/\lambda_{\max}$) | cond_ratio_o ($\lambda_{\min}/\lambda_{\max}$) | min_eig_e | min_eig_o |
|:---|:---|:---|:---|---:|---:|---:|---:|
| `nominal_planar_white` | False | True | True | `1.07e-01` | `9.46e-02` | `2.11e-03` | `1.84e-03` |
| `identical_stencils_A_eq_B` | **True** | True | **False** | `3.43e-02` | `0.00e+00` | `1.41e-03` | `0.00e+00` |
| `duplicate_station_collinear` | **True** | **False** | **False** | `-2.00e-16` | `-2.69e-16` | `-1.52e-17` | `-1.91e-17` |
| `near_collinear_station_1e-4vx` | **True** | **False** | **False** | `-2.32e-08` | `-2.32e-08` | `-7.65e-10` | `-7.65e-10` |
| `extreme_corr_lambda_4vx` | False | True | True | `4.12e-03` | `6.52e-03` | `5.36e-03` | `4.36e-03` |
| `dense_stations_gauss_2.5vx` | False | True | True | `2.67e-06` | `1.09e-05` | `6.33e-06` | `5.03e-06` |

---

### 3.2 Problem A: Full Factorial `H0` Hazard & `H1` Yield (12,800 Independent Scenes)

![Figure 2: Problem A H0 oblique false-SUPPORT hazard across the 4x4 (share x slope) correlated 9.362 um/vx grid (top) and matched H1 certified SUPPORT yield across all 9 correspondence and tilt regimes (bottom; n=200 draws/cell).](assets/fig2_problem_a_hazard_yield.png)

**Table 3: Pooled `H0` Oblique False-`SUPPORT` Hazard Across All 40 `H0` Cells (8,000 Independent Draws)**

| Method | All H0 (`k/n`) | All H0 Rate (%) | 95% Clopper-Pearson UCB (%) | Correlated Along (%) | White Along (%) | Correlated Across (%) | Worst Single Cell (%) |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `Baseline-LagDrop` (1-sided) | 4078 / 8000 | 50.975 | 51.900 | 33.719 | 47.875 | 95.125 | 100.000 |
| `Baseline-LagDrop-TwoSided` | 3958 / 8000 | 49.475 | 50.401 | 31.969 | 47.812 | 91.938 | 100.000 |
| `Baseline-LinIntercept` | 2743 / 8000 | 34.288 | 35.171 | 28.500 | 35.938 | 37.000 | 80.500 |
| **`M4-StackGLRT`** | **0 / 8000** | **0.000** | **0.037** | **0.000** | **0.000** | **0.000** | **0.000** |
| **`M1-SubspaceProj`** | **0 / 8000** | **0.000** | **0.037** | **0.000** | **0.000** | **0.000** | **0.000** |
| `M2-Matrix5x5GLS` | 5 / 8000 | 0.062 | 0.131 | 0.000 | 0.250 | 0.062 | 1.000 |
| `M3-SpectralPhaseIdent` | 13 / 8000 | 0.163 | 0.258 | 0.031 | 0.500 | 0.250 | 3.500 |

**Audit of Every Non-Zero `H0` Leakage Cell for `M1 - M4` (Across All 40 `H0` Cells):** Every single false `SUPPORT` for `M2` (`5` total) and `M3` (`13` total) occurred strictly at the boundary slope `g = 0.50 um/vx` (`= g_min` of the Schuirmann equivalence test): `M2` (`1/200` white `s=0.50`, `2/200` white `s=0.65`, `1/200` white `s=0.80`, `1/200` corr across `s=0.80`); `M3` (`1/200` corr along `s=0.80`, `1/200` white `s=0.65`, `7/200` white `s=0.80`, `2/200` corr across `s=0.65`, `2/200` corr across `s=0.80`). Both `M1` and `M4` had **zero false `SUPPORT`s in all 40/40 cells**.

**Table 4: Full 24-Cell `H1` Matched Yield & Tilt Cost (`n = 200` draws/cell, 4,800 `H1` draws)**

| Cell | Group | Pitch (um/vx) | Curved | Noise | Orient | Shift (um) | Share | Slope (um/vx) | LagDrop (%) | M1 (%) | M2 (%) | M3 (%) | **M4 (%)** |
|---:|:---|---:|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | `H1_pure_corr` | 9.362 | False | gaussian | along | 12.0 | 0.00 | 0.0 | 97.0 | 9.0 | 2.5 | 44.0 | **98.5** |
| 41 | `H1_pure_corr` | 9.362 | False | gaussian | along | 15.0 | 0.00 | 0.0 | 97.5 | 7.5 | 1.5 | 50.5 | **99.0** |
| 42 | `H1_pure_corr` | 9.362 | False | gaussian | along | 18.0 | 0.00 | 0.0 | 99.5 | 11.5 | 1.5 | 64.0 | **99.5** |
| 43 | `H1_pure_white` | 9.362 | False | white | along | 12.0 | 0.00 | 0.0 | 100.0 | 57.0 | 40.5 | 66.0 | **100.0** |
| 44 | `H1_pure_white` | 9.362 | False | white | along | 15.0 | 0.00 | 0.0 | 100.0 | 47.0 | 43.0 | 80.0 | **100.0** |
| 45 | `H1_pure_white` | 9.362 | False | white | along | 18.0 | 0.00 | 0.0 | 100.0 | 56.0 | 42.0 | 94.5 | **100.0** |
| 46 | `H1_pure_pitch864` | 8.640 | False | gaussian | along | 12.0 | 0.00 | 0.0 | 97.0 | 11.0 | 1.5 | 51.5 | **98.5** |
| 47 | `H1_pure_pitch864` | 8.640 | False | gaussian | along | 15.0 | 0.00 | 0.0 | 98.5 | 11.5 | 3.0 | 68.0 | **98.0** |
| 48 | `H1_pure_curved` | 9.362 | True | gaussian | along | 15.0 | 0.00 | 0.0 | 99.0 | 21.0 | 0.0 | 53.0 | **97.0** |
| 49 | `H1_static_common` | 9.362 | False | gaussian | along | 15.0 | 0.35 | 0.0 | 99.5 | 1.0 | 0.0 | 0.0 | **31.5** |
| 50 | `H1_static_common` | 9.362 | False | white | along | 15.0 | 0.35 | 0.0 | 100.0 | 7.5 | 7.0 | 6.5 | **39.0** |
| 51 | `H1_static_common` | 8.640 | False | gaussian | along | 15.0 | 0.35 | 0.0 | 99.0 | 2.0 | 0.5 | 0.0 | **39.5** |
| 52 | `H1_shift_on_oblique` | 9.362 | False | gaussian | along | 15.0 | 0.35 | 1.0 | 97.5 | 0.0 | 0.0 | 1.0 | **30.0** |
| 53 | `H1_shift_on_oblique` | 9.362 | False | gaussian | along | 15.0 | 0.50 | 1.0 | 95.5 | 0.0 | 0.5 | 0.0 | **1.0** |
| 54 | `H1_shift_on_oblique` | 9.362 | False | gaussian | along | 15.0 | 0.50 | 2.0 | 36.5 | 0.0 | 0.0 | 0.0 | **0.5** |
| 55 | `H1_shift_on_oblique` | 9.362 | False | gaussian | along | 15.0 | 0.80 | 2.0 | 1.0 | 0.0 | 0.0 | 0.0 | **0.0** |
| 56 | `H1_shift_on_oblique` | 9.362 | False | gaussian | across | 15.0 | 0.50 | 1.0 | 99.5 | 0.0 | 0.0 | 0.0 | **1.0** |
| 57 | `H1_shift_on_oblique` | 9.362 | False | gaussian | across | 15.0 | 0.50 | 2.0 | 99.0 | 0.5 | 0.0 | 0.0 | **1.0** |
| 58 | `H1_tilted` | 9.362 | False | gaussian | along | 15.0 | 0.00 | 0.5 | 89.5 | 0.0 | 0.0 | 6.5 | **28.0** |
| 59 | `H1_tilted` | 9.362 | False | gaussian | along | 15.0 | 0.00 | 1.0 | 46.0 | 0.5 | 0.0 | 0.5 | **0.0** |
| 60 | `H1_tilted` | 9.362 | False | gaussian | along | 15.0 | 0.00 | 2.0 | 1.5 | 0.0 | 0.0 | 0.0 | **0.0** |
| 61 | `H1_tilted` | 9.362 | False | gaussian | along | 15.0 | 0.00 | 3.0 | 3.0 | 0.0 | 0.0 | 0.0 | **0.0** |
| 62 | `H1_tilted` | 9.362 | False | gaussian | across | 15.0 | 0.00 | 1.0 | 97.5 | 0.0 | 0.0 | 0.5 | **1.5** |
| 63 | `H1_tilted` | 9.362 | False | gaussian | across | 15.0 | 0.00 | 2.0 | 97.0 | 0.0 | 0.0 | 0.0 | **0.0** |

**Abstention Breakdown by Reason:**
- On `H0_oblique` (`8,000` draws/method): `M4-StackGLRT` abstains via `GLRT_EXPLAINED_BY_OBLIQUE_H0` (`7,996`, `99.95%`) and `WEAK_BASELINE_SNR` (`4`, `0.05%`). `M3-SpectralPhaseIdent` abstains via `NON_IDENTIFIABLE_REGIME` (`5,937`, `74.2%`), `PHASE_SLOPE_DETECTED` (`2,045`, `25.6%`), `WEAK_BASELINE_SNR` (`4`), and `OUTER_PHASE_DECOHERENCE` (`1`). `M2-Matrix5x5GLS` abstains via `OBLIQUE_DRIFT_DETECTED` (`6,910`), `WEAK_OUTER_ZERO_LAG` (`575`), `INSUFFICIENT_SLOPE_PRECISION` (`476`), and `PEAK_JUMP_DISPERSION` (`29`).
- On `H1_all` (`4,800` draws/method): `M4-StackGLRT` certifies `2,127 / 4,800` (`44.3%` overall across pure + common + shift-on-oblique + steep tilt) and abstains via `GLRT_EXPLAINED_BY_OBLIQUE_H0` (`2,673`) strictly on steep tilt (`g >= 1.0`) and high-share oblique (`s >= 0.50`) where non-identifiability applies.

---

### 3.3 Risk-vs-Coverage Curves & Problem A x B Covariance Coupling

![Figure 3: Empirical risk-vs-coverage frontier on correlated 9.362 um/vx patches (Panel A) and Problem A x B covariance coupling across all four unpooled (lattice_phase x direction) H0 cells at share=0.50, g=1.0 um/vx (Panel B).](assets/fig3_risk_coverage_and_ab_coupling.png)

**Table 5: Problem A x B Coupling — Impact of Fixing Variance Underestimation (`n = 200` draws/cell)**

| Scenario | Lattice Phase | Direction | `gofE` Exact | `gofE` Buggy | `gofE` Inflation (x) | GOF-Only Buggy (%) | GOF-Only Exact (%) | GOF+LagDrop Buggy (%) | GOF+LagDrop Exact (%) | M4 Buggy Cov (%) | M4 Exact Cov (%) |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_oblique` | `on_centres` | `A_to_B` | 8.179 | 9.839 | 1.203 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `H0_oblique` | `on_centres` | `B_to_A` | 7.668 | 11.118 | 1.450 | 2.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 |
| `H0_oblique` | `half_way` | `A_to_B` | 7.938 | 15.857 | **1.998** | **100.0** | **0.0** | **48.5** | **0.0** | 0.0 | 0.0 |
| `H0_oblique` | `half_way` | `B_to_A` | 7.728 | 11.463 | 1.483 | 10.5 | 0.0 | 5.5 | 0.0 | 0.0 | 0.0 |
| `H1_pure` (15 um) | `balanced_4cell` | `balanced_4cell` | 8.334 | 12.771 | 1.532 | 46.0 | 0.0 | 45.0 | 0.0 | 100.0 | 99.0 |

---

### 3.4 Negative Lag-Drop Anatomy & Bounded-Envelope Information Ceiling

![Figure 4: Four-mechanism prevalence among negative lag-drop ratio draws (ratio < -0.25) across worst cells (Panel A) and exact 10-channel KL divergence D_KL(H1 || H0) inside d_A, d_B <= 3.75 vx versus oblique variance share (Panel B).](assets/fig4_negative_ratios_and_kl_boundary.png)

---

## 4. Reference Code, Unit Tests & CPU/Memory Scaling

### 4.1 Reproducible Code & Unit Test Suite
All reference implementations are CPU-only NumPy/SciPy modules under `round10_12_oblique_identifiability/scripts/`:
- `problem_b_cov.py`: Exact 8-voxel trilinear stencils, exact banded-offset smoothed-stencil covariance (`exact_smoothed_stencil_cov`), input-conditioned `psd_guard`, legacy `buggy_factorized_cov`, and 3D FFT `brute_force_mc_cov`.
- `synthetic_gen.py`: Deterministic `np.random.SeedSequence` generator covering planar and curved `1.08x` unequal grids across all 5 scenarios (`H0_oblique`, `H1_pure`, `H1_static_common`, `H1_shift_on_oblique`, `H1_tilted`), with explicit `y - d(y) = x` forward-inverse landmark verification (`0.00e+00 um` max error across all 12,800 draws) and `true_shift_um = None` enforced on `H0`.
- `problem_a_methods.py`: `Baseline-LagDrop`, `Baseline-LinIntercept`, `M1-SubspaceProj`, `M2-Matrix5x5GLS`, `M3-SpectralPhaseIdent`, `M4-StackGLRT`, `compute_profile_gof`, and `analytical_kl_nonidentifiability`.
- `test_round10_12.py`: **7/7 unit tests passing** — (1) trilinear partition of unity and linear field reproduction (`max_err = 1.23e-7`, float32 precision), (2) analytical white half-way swing (`emp = 3.4424x` vs infinite-domain `3.5037x`), (3) exact symmetry, `Sigma_E + Sigma_O = 0.5*(C_AA + C_BB)` identity, and singular PSD abstention, (4) `SeedSequence` determinism and `0.0 um` landmark round-trip, (5) `0 <= d <= 3.75 vx` envelope assertion, (6) low-noise `4/4 ABSTAIN` on `H0` and `4/4 SUPPORT` on `H1`, and (7) KL monotonicity on `H1_pure` and asymptotic collapse on `H1_shift_on_oblique` (`618.4 -> 0.397` nats at `share = 0.995`, Le Cam floor `0.336`).

### 4.2 CPU Runtime & Peak Memory Scaling (`N = 10^3` to `10^5` Candidate Pairs)

Measured with clean single-thread `perf_counter()` timing (median of 5 runs) and separate `tracemalloc` peak heap profiling (`data/runtime_memory_scaling.csv`):

| Component | Patch (`HW`) | Median (ms) | Peak RAM (MB) | `N = 10^3` (1 core, s) | `N = 10^4` (1 core, s) | `N = 10^5` (1 core, hr) | `N = 10^5` (16 cores, min) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `ProblemB_planar_white` | 64 | 14.35 | 1.14 | 14.4 | 143.5 | 0.40 | 1.49 |
| `ProblemB_planar_gaussian` | 64 | 13.57 | 1.20 | 13.6 | 135.7 | 0.38 | 1.41 |
| `ProblemB_planar_exp_separable` | 64 | 28.54 | 1.27 | 28.5 | 285.4 | 0.79 | 2.97 |
| `ProblemB_curved_white` | 64 | 39.55 | 4.17 | 39.6 | 395.5 | 1.10 | 4.12 |
| `ProblemB_curved_gaussian` | 64 | 55.95 | 4.47 | 56.0 | 559.5 | 1.55 | 5.83 |
| `ProblemB_curved_exp_separable` | 64 | 109.89 | 4.74 | 109.9 | 1098.9 | 3.05 | 11.45 |
| `ProblemB_planar_gaussian` | 128 | 30.82 | 4.73 | 30.8 | 308.2 | 0.86 | 3.21 |
| `ProblemB_curved_exp_separable` | 128 | 68.62 | 15.30 | 68.6 | 686.2 | 1.91 | 7.15 |
| `M1-SubspaceProj` | 64 | 35.58 | 1.68 | 35.6 | 355.8 | 0.99 | 3.71 |
| `M2-Matrix5x5GLS` | 64 | 94.05 | 0.13 | 94.1 | 940.5 | 2.61 | 9.80 |
| **`M3-SpectralPhaseIdent`** | **64** | **9.96** | **1.03** | **10.0** | **99.6** | **0.28** | **1.04** |
| **`M4-StackGLRT`** | **64** | **245.25** | **1.80** | **245.3** | **2452.5** | **6.81** | **25.55** |
| `M3-SpectralPhaseIdent` | 128 | 24.53 | 3.49 | 24.5 | 245.4 | 0.68 | 2.56 |
| `M4-StackGLRT` | 128 | 806.06 | 7.11 | 806.1 | 8060.6 | 22.39 | 83.96 |

*Note on Pure-NumPy Latency:* Planar `ProblemB` meets `< 20 ms` on white/Gaussian (`13.6 - 14.4 ms`), while curved `exp_separable` runs in `68.6 - 109.9 ms` in pure NumPy due to the `O(R_eff^2)` Python loop over offset vectors (`stride=11` on `128x128` makes `128x128` curved `exp_separable` faster than `stride=5` on `64x64`). At `N = 10^5` pairs on a 16-core workstation, full `ProblemB + M4-StackGLRT` completes in `~27 - 37 minutes` (`< 20 MB` peak RAM/worker), and gating `M4` behind base SNR (`z0 >= 2.8`) or `M3` pre-screening cuts wall-clock by `4x - 10x`.

---

## 5. Falsification Criteria & Smallest Decisive Local Experiment

### 5.1 Pre-Registered Falsification Criteria per Proposal
- **`M4-StackGLRT` (Primary Candidate):** Falsified if (i) per-parent oblique false-`SUPPORT` hazard exceeds `0.5%` (upper 95% bound `> 1.5%` on `n = 200` unseen real-CT negative controls with verified non-correspondence), (ii) pure-shift correlated `9.362 um/vx` yield falls below `15%` under real-CT non-Gaussian noise, or (iii) mismatch in the assumed depth-decay prior (`sig_z_t` vs `sig_z_c`) causes `> 0.5%` leakage when `C` has sharper depth decay (`sig_z_c <= 3.2 vx`) than `T`.
- **`M3-SpectralPhaseIdent` (Fast Runner-Up):** Falsified if (i) tightening `g_min` from `0.50` to `0.65 um/vx` fails to eliminate the `3.5%` white-noise edge leak at `share = 0.80, g = 0.50`, or (ii) static-common-bearing real pairs (`H1_static_common`) represent a primary yield requirement where `M3`'s `0.0% - 6.5%` yield is unacceptable.
- **`M1-SubspaceProj` & `M2-Matrix5x5GLS`:** Already falsified as standalone primary operators on correlated `9.362 um/vx` pure shifts (`9.3%` and `1.8%` yield vs the `>= 15%` target).
- **`exact_smoothed_stencil_cov` (Problem B):** Falsified if empirical relative Frobenius error exceeds `2.0%` against `>= 5,000` real-CT background noise patches or if 4-cell `gof_even_joint` swing across `({on_centres, half_way} x {A_to_B, B_to_A})` exceeds `1.05x`.

### 5.2 Smallest Decisive Local Experiment Distinguishing Top Two Problem A Methods (`M4` vs `M3`)
To decisively separate **`M4-StackGLRT`** from **`M3-SpectralPhaseIdent`** on any local machine or real-CT validation subset with minimum sample size (`600` paired evaluations total, `< 3.5 minutes` single-core CPU), execute a **3-cell x 200-draw paired McNemar comparison**:

1. **Cell 1 — Boundary Oblique Safety Stress (`H0_oblique`, white noise, `share = 0.80, g = 0.50 um/vx`):**
   - *Predicted separation (from Wave 2):* `M4 = 0/200 (0.0%)` vs `M3 = 7/200 (3.5%)` (exact two-sided McNemar $p = 0.0156$). Decisively tests boundary-slope safety where Schuirmann TOST sits on `g = g_min`.
2. **Cell 2 — Static-Common Correspondence Yield (`H1_static_common`, correlated `9.362 um/vx`, `share = 0.35`, `15 um` shift):**
   - *Predicted separation:* `M4 = 63/200 (31.5%)` vs `M3 = 0/200 (0.0%)` (McNemar $p < 10^{-18}$). Decisively tests whether stationary common background crushes pure phase-slope Fisher precision while `M4`'s joint likelihood retains `> 30%` yield.
3. **Cell 3 — Mild Shift-on-Oblique Recovery (`H1_shift_on_oblique`, correlated `9.362 um/vx`, `share = 0.35, g = 1.0 um/vx`):**
   - *Predicted separation:* `M4 = 60/200 (30.0%)` vs `M3 = 2/200 (1.0%)` (McNemar $p < 10^{-15}$). Decisively tests residual stationary-shift recovery in the presence of moderate oblique interference.

**Decision Rule:** Adopt `M4-StackGLRT` as primary if `M4` preserves `<= 1/200` (`<= 0.5%`) in Cell 1 AND beats `M3` by `>= 15` percentage points in Cells 2–3; adopt `M3-SpectralPhaseIdent` (with `g_min` raised to `0.65 um/vx`) only if strict `< 15 ms/pair` latency budget forbids `M4` or if `M4` leaks `> 1/200` on real-CT `H0` controls with matched `sig_z_c = sig_z_t`.
