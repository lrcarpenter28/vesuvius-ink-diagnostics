# Independent Evidence of Texture Correspondence in One CT Depth Profile

## 1. Executive Summary & Replay Verification

### Replay of `uploads/DEPTH_PROFILE_FIXTURES.txt` (Unchanged)
Executing `uploads/DEPTH_PROFILE_FIXTURES.txt` unchanged under Python 3.12.16, NumPy 2.3.5, and SciPy 1.18.1 returned:
- **Result**: `PASS | 8 reused worlds | 144 rows | central invariance and clipping checked`
- **Discrepancies**: **Zero** across all four anchor triples (`atol=6e-6`): `(0.55, unrelated) = (0.62405, 0.07440, 0.63277)`, `(0.55, copied_mean) = (0.62405, 0.79272, -0.01831)`, `(0.55, true0) = (0.87299, 0.88230, -0.01492)`, and `(2.0, wrong34) = (0.75969, 0.61098, 0.17542)`.
- **Clipping Checks**: Verified `170/384` eligible full-support landmarks at pitch 8.640 μm and `126/332` full-support vs. `146/332` 99%-weight landmarks at pitch 9.362 μm.

### Headline Answer
In a **single** noisy 12-plane CT depth profile ($z_k \in \{-5.5, \dots, +5.5\}$ voxels), **disjoint raw voxels do not provide independent evidence about the two latent layers $A, B$**, because the axial mixing weights $p(z_k) = \sigma((z_k - z_0)/w)$ couple every depth plane to both $A$ and $B$. However, **two-plane impossibility arguments do not extend to the full 12-plane profile**:

1. **For nonzero displacements** ($\|\boldsymbol{\Delta}\| \gtrsim 12\,\mu\text{m}$, comparable to the $14\,\mu\text{m}$ cellular wall scale), the full 12-plane profile **identifies both correspondence and displacement** without knowing $w$, $z_0$, or planar tilt, because the antisymmetric depth mode $D(\mathbf{x}) = \frac{1}{2}(B(\mathbf{x}) - A(\mathbf{x}))$ obeys an exact real-space spatial phase relation to the symmetric mode $M(\mathbf{x}) = \frac{1}{2}(A(\mathbf{x}) + B(\mathbf{x}))$, while intervening planes expose non-monotone copies (`copied_mean`, `copy_A/B`) and intervening third layers.
2. **For near-zero displacement ($\Delta = 0$, `true0`)**, **no single-scan estimator can separate true identity from unrelated layers without external bounds on $(w, \boldsymbol{\Sigma}_z, \text{common texture})$**: as $w \to \infty$ (or under static common texture $C$ or unconstrained axial noise covariance $\boldsymbol{\Sigma}_z$), the 12-plane distributions become statistically indistinguishable (Bretagnolle–Huber minimax error lower bound $\alpha + \beta \ge 0.350$ at $w=20$ and $\ge 0.796$ at $w=40$ under white noise; $\ge 0.604$ and $\ge 0.890$ under AR(1) $\rho_z=0.5$).
3. **Independent Blind Test ($N=32$ new parents $\times$ 35 regimes = 1,120 forward + 1,120 reverse cases per method; frozen after calibration on 16 disjoint parents)**:
   - **Zero false `SUPPORT`** across wrong shifts, unrelated tissue, pure/correlated noise, copied artifacts, third layers, and severe clipping for both methods (`0.0% [0.0%, 0.0%]`).
   - **Genuine gain over Always-Abstain** (`C0_AlwaysAbstain` = `0.0%` retention): `M1_ProfileForward` retains `97.5% [96.3%, 98.8%]` of core decidable cases (`96.2%` core `SUPPORT`, `99.5%` core `CONTRADICT`, `0.71%` total error); `M2_WithheldCrossPred` retains `83.3% [75.6%, 89.6%]` (`78.5%` core `SUPPORT`, `90.6%` core `CONTRADICT`, `0.27%` total error, including `0/32` false contradictions on correlated noise vs. `3/32` for `M1`).

---

## 2. Part 1: Theoretical Limits of One CT Depth Profile

### 2.1 Disjoint Raw Voxels vs. Independent Information About Latent Fields
Under the two-layer logistic mixing model on the 12 planes $z_k = k - 5.5$ ($k=0,\dots,11$):
$$Y_k(\mathbf{x}) = (1 - p_k) A(\mathbf{x}) + p_k B(\mathbf{x}) + \varepsilon_k(\mathbf{x}) = M(\mathbf{x}) + g_k D(\mathbf{x}) + \varepsilon_k(\mathbf{x}),$$
where $p_k = [1 + \exp(-(z_k - z_0)/w)]^{-1}$, $g_k = 2p_k - 1 = \tanh((z_k - z_0)/(2w))$, $M = \frac{1}{2}(A + B)$ is the **even (shared) mode**, and $D = \frac{1}{2}(B - A)$ is the **odd (differential) mode**.

Even when two voxel subsets $\mathcal{Z}_A$ (e.g., planes 3, 4) and $\mathcal{Z}_B$ (planes 7, 8) are **strictly disjoint raw voxels**, their averages $U = \bar{Y}_{\mathcal{Z}_A} = M - \bar{g}_{\text{out}} D + \bar{\varepsilon}_A$ and $V = \bar{Y}_{\mathcal{Z}_B} = M + \bar{g}_{\text{out}} D + \bar{\varepsilon}_B$ share the common latent field $M(\mathbf{x})$. For $B(\mathbf{x}) = A(\mathbf{x} - \boldsymbol{\Delta})$ with isotropic autocorrelation $R(\boldsymbol{\delta})$ and variance $\sigma_S^2$:
$$\frac{C_{UV}(\boldsymbol{\delta})}{\sigma_S^2} = 2 p_+ p_- R(\boldsymbol{\delta}) + p_+^2 R(\boldsymbol{\delta} - \boldsymbol{\Delta}) + p_-^2 R(\boldsymbol{\delta} + \boldsymbol{\Delta}), \quad p_\pm = \frac{1 \pm \bar{g}_{\text{out}}}{2}.$$
This yields two fundamental two-plane pathologies:
1. **Spurious zero-lag correlation on unrelated tissue** ($A \perp B$): $\mathrm{Corr}(U, V) = \frac{1 - \bar{g}_{\text{out}}^2}{1 + \bar{g}_{\text{out}}^2 + 2\sigma_{\bar{\varepsilon}}^2/\sigma_S^2} > 0$, even though $A$ and $B$ share zero latent information.
2. **Naive shift shrinkage bias**: For true translation $\Delta = 25\,\mu\text{m}$, the cross-correlation peak between outer planes shrinks toward $\hat{\Delta}_{\text{naive}} \approx \bar{g}_{\text{out}} \Delta$, producing a systematic inward bias of **$-7.79\,\mu\text{m}$ ($w=1.0$)**, **$-14.81\,\mu\text{m}$ ($w=2.0$)**, and **$-17.94\,\mu\text{m}$ ($w=3.0$)** — misclassifying displaced `CONTRADICT` layers as `SUPPORT`.

### 2.2 Why Two-Plane Impossibility Does Not Extend to All 12 Planes
Using all 12 planes ($z \in [-5.5, +5.5]$) instead of only $z = \pm 1.75$ unlocks **four distinct physical observables** unavailable to two-plane estimators:
1. **11×–16× stronger odd-mode SNR at broad transitions**: $\|\mathbf{g}(w)\|_2^2 = 9.80$ ($w=0.55$), $8.02$ ($w=1.0$), $4.75$ ($w=2.0$), and $2.85$ ($w=3.0$). At $\sigma_\varepsilon=0.45$ and $\mathrm{Var}(D)=0.5$, per-pixel odd SNR is **24.2, 19.8, 11.7, and 7.04** across $w \in \{0.55, 1.0, 2.0, 3.0\}$, versus just **0.63** for two outer planes at $w=3.0$.
2. **Rank-2 monotone axial signature (10 orthogonal degrees of freedom)**: Every admissible two-layer transition spans a **rank-2** axial subspace $\mathrm{span}(\mathbf{1}, \mathbf{g})$ with monotone weights $p(z)$. By contrast:
   - `copied_mean` / `copy_A` / `copy_B` replace outer planes while leaving inner planes ($z=\pm 0.5$) unchanged, creating non-monotone axial rank $\ge 2$ discontinuities detected at $\chi^2$ / isotonic-regression residuals.
   - `third_layer` interception $Y_k = (1 - \alpha_k)[(1-p_k)A + p_k B] + \alpha_k C$ injects a **rank-3** signal component orthogonal to $\mathrm{span}(\mathbf{1}, \mathbf{g})$.
3. **Exact antisymmetric spatial-phase identity for $\boldsymbol{\Delta} \ne \mathbf{0}$**: When $B(\mathbf{x}) = A(\mathbf{x} - \boldsymbol{\Delta})$,
   $$M(\mathbf{x}) = \frac{A(\mathbf{x}) + A(\mathbf{x}-\boldsymbol{\Delta})}{2}, \qquad D(\mathbf{x}) = \frac{A(\mathbf{x}-\boldsymbol{\Delta}) - A(\mathbf{x})}{2}.$$
   In Fourier space, $\hat{D}(\boldsymbol{\omega}) = -i \tan\!\left(\frac{\boldsymbol{\omega}\cdot\boldsymbol{\Delta}}{2}\right)\hat{M}(\boldsymbol{\omega})$, and in real space for **any** spatial shift operator $\mathcal{T}_{\boldsymbol{\Delta}}$:
   $$D(\mathbf{x}) + D(\mathbf{x} + \boldsymbol{\Delta}) = M(\mathbf{x} + \boldsymbol{\Delta}) - M(\mathbf{x}) \quad \text{(exact, free of } w, z_0 \text{ up to scalar } c\text{)}.$$
   Because $\tan(\boldsymbol{\omega}\cdot\boldsymbol{\Delta}/2)$ is nonlinear in $\boldsymbol{\omega}$ once $\|\boldsymbol{\Delta}\|$ approaches the $14\,\mu\text{m}$ wall scale, **both $\boldsymbol{\Delta}$ and the unknown odd scale $c$ become separately identifiable**.
4. **In-plane noise covariance estimation**: The 9-dimensional axial subspace orthogonal to the top-3 singular vectors of $Y$ is free of both 2-layer and 3-layer signal, allowing direct estimation of stationary AR(1) axial noise covariance $\hat{\boldsymbol{\Sigma}}_z(\hat{\sigma}^2, \hat{\rho}_z)$ from the single volume.

### 2.3 Indistinguishable Worlds, Minimax Bounds, and Profiled CRLB
Even with all 12 planes, **three exact or asymptotic indistinguishability barriers remain** on a single scan:

1. **Broad-width `true0` vs. `unrelated` limit (Theorem 1)**: Under `true0` ($A=B=S$, $\Delta=0$), $\mathbf{Y} \sim \mathcal{N}(\mathbf{0}, \sigma_S^2 \mathbf{1}\mathbf{1}^\top + \boldsymbol{\Sigma}_z)$. Under even-matched `unrelated(w)`, $\mathbf{Y} \sim \mathcal{N}(\mathbf{0}, \sigma_S^2 \mathbf{1}\mathbf{1}^\top + \mathrm{Var}(D)\mathbf{g}(w)\mathbf{g}(w)^\top + \boldsymbol{\Sigma}_z)$. By the Bretagnolle–Huber inequality over $P_{\text{eff}} = 60$ spatially independent degrees of freedom ($\sigma_\varepsilon = 0.45$, $\mathrm{Var}(D) = 0.5$), any single-scan test satisfies:
   $$\inf_\phi \bigl(\alpha(\phi) + \beta(\phi)\bigr) = 1 - \mathrm{TV}(P_0, P_1) \ge 1 - \sqrt{1 - e^{-P_{\text{eff}} D_{\mathrm{KL}}}}.$$

   | Axial Width $w$ (voxels) | White Noise ($\rho_z=0$): $D_{\mathrm{KL}}$ | White Noise: Minimax $\alpha+\beta$ Lower Bound | AR(1) Noise ($\rho_z=0.5$): $D_{\mathrm{KL}}$ | AR(1) Noise: Minimax $\alpha+\beta$ Lower Bound |
   |---:|---:|---:|---:|---:|
   | 3.0 | 36.270 | 0.000 | 21.987 | 0.000 |
   | 6.0 | 14.478 | 0.000 | 6.971 | 0.000 |
   | 10.0 | 4.691 | 0.005 | 1.809 | 0.086 |
   | 20.0 | 0.550 | 0.350 | 0.171 | 0.604 |
   | 40.0 | 0.042 | 0.796 | 0.012 | 0.890 |

   Without an **external calibration upper bound $w_{\max}$** (e.g., $w_{\max} \le 6$ voxels from CT axial PSF characterization), `true0` and `unrelated(w \gg 12)` are information-theoretically inseparable.
2. **Exact Static Common-Texture & Unconstrained-Noise Indistinguishability (Theorem 2)**:
   - Adding a shared static background $C(\mathbf{x})$ to both unrelated layers ($A = \alpha C + \sqrt{1-\alpha^2} U$, $B = \alpha C + \sqrt{1-\alpha^2} V$) produces a clean rank-2 profile whose even mode dominates; at $\alpha^2 = 1$ (or when $D$ falls below the noise floor), it is **exactly identical** to `true0` on all 12 planes.
   - Similarly, a **full-depth copied mean** ($Y_k = M + \varepsilon_k$ for all $k=0,\dots,11$) is **exact distribution-level indistinguishable** from `true0` on a single scan.
   - If the axial noise covariance $\boldsymbol{\Sigma}_z$ is completely unconstrained, $\mathrm{Var}(D)\mathbf{g}\mathbf{g}^\top$ can be absorbed directly into $\boldsymbol{\Sigma}_z$.
3. **Small-Shift Scale Degeneracy (Profiled Cramér–Rao Lower Bound)**:
   For small shifts ($\Delta \ll 14\,\mu\text{m}$), $D(\mathbf{x}) \approx -\frac{1}{2}\boldsymbol{\Delta}\cdot\nabla M(\mathbf{x})$, so $g(z)D(\mathbf{x}) \approx -\frac{1}{2} (c \boldsymbol{\Delta})\cdot \nabla M(\mathbf{x})$ makes the model-free odd scale $c$ and shift $\Delta$ collinear (`corr(Delta, c) = +0.975` at $\Delta=2\,\mu\text{m}$). Once $\Delta \ge 12\,\mu\text{m}$, wall-width nonlinearity breaks this collinearity (`corr = +0.150` at $\Delta=25\,\mu\text{m}$):

   | True Shift $\Delta$ ($\mu\text{m}$) | Oracle CRLB (known $w, z_0$) ($\mu\text{m}$) | Profiled Logistic CRLB (unk. $w, z_0$) ($\mu\text{m}$) | Model-Free CRLB (unk. scale $c$) ($\mu\text{m}$) | Fisher $\mathrm{Corr}(\Delta, c)$ |
   |---:|---:|---:|---:|---:|
   | 2.0 | 0.161 | 0.320 | 0.718 | +0.975 |
   | 5.0 | 0.150 | 0.272 | 0.439 | +0.940 |
   | 8.0 | 0.176 | 0.247 | 0.286 | +0.788 |
   | 12.0 | 0.150 | 0.159 | 0.162 | +0.371 |
   | 18.0 | 0.172 | 0.175 | 0.176 | +0.218 |
   | 25.0 | 0.169 | 0.170 | 0.171 | +0.150 |
   | 34.0 | 0.170 | 0.171 | 0.171 | +0.089 |

   *(Computed at $w=1.5$, $N=384$ disk pixels, pitch $8.640\,\mu\text{m}$, $\sigma_\varepsilon=0.45$, $\rho_z=0.0$.)*

### 2.4 Estimable From One Scan vs. Requires External Calibration
- **Estimable from one 12-plane scan**: Stationary AR(1) axial noise $(\sigma_\varepsilon^2, \rho_z)$, effective lateral spatial degrees of freedom $P_{\text{eff}}$, 2-layer vs. non-monotone/3-layer axial structure, planar tilt $(z_0, t_y, t_x)$ and width $w \in [0.2, 6.0]$ (whenever $D \ne 0$), relative lateral blur $\sigma_b$, and displacement vector $\boldsymbol{\Delta}$ for $\|\boldsymbol{\Delta}\| \gtrsim 12\,\mu\text{m}$.
- **Requires external calibration**: (i) Upper bound $w_{\max}$ on axial PSF / transition width (required to claim `true0` identity rather than broad-PSF unrelated tissue); (ii) Absence of static common-mode CT artifacts (ring/streak/beam-hardening) and full-depth interpolation/copy defects; (iii) Knowledge that correspondence implies winding identity (a local texture match alone **never** identifies a winding without global sheet continuity).

---

## 3. Part 2: Decision Rules & Method Comparison

### Fixed-Landmark Missingness & Footprint Accounting (Shared Across All Methods)
Before any masking, the original disk landmark IDs inside $R = 95\,\mu\text{m}$ are frozen ($N_{\text{orig}} = 384$ at pitch $8.640\,\mu\text{m}$, $332$ at $9.362\,\mu\text{m}$). For every outer sampling plane, interpolation support is classified into **full support** (`weight >= 1 - 1e-10`), **partial support** (`0 < weight < 1 - 1e-10`), and legacy 99%-weight count (`weight >= 0.99`). Only strictly full-support landmarks are retained ($N_{\text{ret}}$), and the exact cubic-spline shift + Gaussian-blur stencil footprint is tracked into $N_{\text{fit}}$. **Observable Coverage Gate**: Because the decision target is the *median* error over fixed original eligible landmarks, if $N_{\text{ret}} / N_{\text{elig}} \le 0.50$, the worst-case median is strictly unidentifiable regardless of the retained subset, forcing immediate `ABSTAIN` (`insufficient_landmark_coverage`) symmetrically on `clip_A` and `clip_B`.

### Method 1: `M1_ProfileForward` (Noise-Aware Profiled Forward Model)
1. **Noise & Signal Gate**: Estimate AR(1) axial noise $\hat{\boldsymbol{\Sigma}}_z(\hat{\sigma}^2, \hat{\rho}_z)$ from the 9-D subspace orthogonal to the top-3 axial singular vectors; require Marchenko–Pastur leading whitened eigenvalue $> 1.35\,\lambda_+$.
2. **Tilted 2-Layer Model & Axial GoF Gate**: Fit planar-tilted logistic transition $\theta = (w, z_0, t_y, t_x)$ via closed-form per-pixel GLS; reject (`ABSTAIN`) if whitened 2-layer GoF residual $Z_{\text{GoF}} > 4.0$ (catches `copied_mean`, `copy_A/B`, `third_layer`). Check zero-odd-signal regime (`odd_z_c0 < 2.2`) before boundary-$z_0$ gating (`|z_0| > 2.6`).
3. **Profile Likelihood Over Admissible Mixing & Relative Blur**: Construct the $\Delta \text{LR} \le 5.99$ confidence set $\Theta_{\text{conf}}$ over $w \in [0.20, 6.0]$ and symmetric relative lateral Gaussian blur $\sigma_b \in \{-1.1, -0.7, 0, +0.7, +1.1\}$ voxels. At each $\theta \in \Theta_{\text{conf}}$, estimate the continuous translation $\hat{\boldsymbol{\Delta}}(\theta)$ using prefiltered cubic shifts (`order=3`) on strict interior footprints, compute noise-debiased latent correlation $\hat{\rho}_{\text{opt}}$ ($\ge 0.55$) and unexplained signal fraction ($\le 0.28$), and form a 12-block spatial sandwich 95% radial CI (with calibrated `se_scale = 1.065`) taking the conservative envelope `[CI_lo, CI_hi]` across $\Theta_{\text{conf}}$.
4. **Decision**: `SUPPORT` iff $\mathrm{CI}_{\text{hi}} \le 25.0\,\mu\text{m}$; `CONTRADICT` iff $\mathrm{CI}_{\text{lo}} > 25.0\,\mu\text{m}$; otherwise `ABSTAIN`.

### Method 2: `M2_WithheldCrossPred` (Model-Free Disjoint-Plane & Spatial Cross-Prediction)
1. **Disjoint Interleaved Plane Split**: Partition the 12 planes into strictly disjoint reflection-symmetric subsets $\mathcal{P}_1 = \{0, 2, 4, 7, 9, 11\}$ and $\mathcal{P}_2 = \{1, 3, 5, 6, 8, 10\}$. Under any stationary Toeplitz $\boldsymbol{\Sigma}_z$, the even mode of $\mathcal{P}_1$ and odd mode of $\mathcal{P}_2$ have **exact zero noise cross-covariance** (and symmetrically swapped).
2. **4-Fold Lateral-Quadrant Monotonicity Gate**: On spatially disjoint quadrants, compare constant-in-$z$, isotonic monotone rank-2 (PAVA), and unrestricted 6-plane predictors. Require excess $R^2 > 0.12$ above noise and non-monotone gain $\Delta R^2_{\text{nonmono}} \le 0.04$ (catches `copied_mean`, `copy_A/B`, `third_layer` without assuming a logistic shape).
3. **Branch B (Identity) vs. Branch A (Displaced Antisymmetric Prediction)**:
   - If the odd cross-covariance across $\mathcal{P}_1 \leftrightarrow \mathcal{P}_2$ is noise-level ($Z_{\text{odd}} < 2.5$) and no displaced shift improves 4-fold OOS $R^2$ by $> 0.02$, certify `SUPPORT` at $\hat{\Delta}=0$ (explicitly conditioned on external $w_{\max} = 6.0$).
   - Otherwise, test the exact real-space antisymmetric identity $S_{\mathcal{P}_2}(\mathbf{x}; \boldsymbol{\Delta}) = c_2 [M_{\mathcal{P}_1}(\mathbf{x}+\boldsymbol{\Delta}) - M_{\mathcal{P}_1}(\mathbf{x})]$ with EIV noise debiasing against a **zero-lag shared-signal competitor** ($\boldsymbol{\Delta}=\mathbf{0}$) across 4 spatially disjoint folds. Require OOS $R^2$ gain $\ge 0.06$ and OOS correlation $\ge 0.25$. Compute 3×3 `(dy, dx, b)` block-sandwich + 4-quadrant delete-1 jackknife covariance (calibrated `se_scale = 2.318`) and apply the same `25.0 μm` interval rule.

### Control: `C0_AlwaysAbstain`
Always outputs `ABSTAIN` after exact landmark accounting; establishes the zero-false-positive, zero-retention baseline to test whether M1 and M2 achieve genuine net utility beyond abstention.

---

## 4. Part 3: Smallest Decisive Paired Experiment & Independent Test Results

### Experimental Protocol & Anti-Leakage Architecture
- **Split Isolation**: Each parent and all 35 clean-signal interventions remain strictly in one split:
  - *Calibration*: 16 parents (`SeedSequence([20260101, 1, 0..15])`). Used **solely** to calibrate the single scalar `se_scale` ($\ge 1.0$) on $n=304$ identifiable forward cases (`M1`: `q95_ratio = 1.0653 -> 1.065`; `M2`: `q95_ratio = 2.3181 -> 2.318`), then frozen with SHA-256 `25a97fabbec66841f2b0ca43b55f9d5e40ce7224fdbfe9cfa13442f43812381d`.
  - *Independent Blind Test*: 32 new parents (`SeedSequence([20260202, 2, 0..31])`), evaluated in both directions (`fwd` $A \to B$ and `rev` $B \to A$; 2,240 blind calls/method) in shuffled order with labels, seed, case order, paired acquisitions, latent fields, true shifts, layer membership, and mixing parameters hidden at inference.
  - *Exposed Legacy Checks*: The 8 fixture worlds (`SeedSequence([1060000, 10601, 0..7, 0])`) were evaluated strictly as separate regression checks and excluded from all calibration and test estimates.
- **Balanced 35-Intervention Suite**: Crosses pitch (`8.640` vs. `9.362 μm`) $\times$ subvoxel phase (`(0,0)` vs. `(0.37, -0.29)` voxels) $\times$ continuous random shift angle, keeping geometry, proposal, masks, and noise identical across clean-signal interventions: full 8-shift ladder (`0, 18, 23, 24.5, 25, 25.5, 27, 34 μm` at $w=1.5$), anchor shifts (`18, 25, 34 μm`) + `unrelated` across $w \in \{0.55, 1.5, 3.0\}$, `copied_mean` ($w=0.55, 1.0$), `copy_A/B`, `pure_noise`, `corr_noise` ($\rho_z=0.6, \sigma_{\text{lat}}=1.1$), `third_layer_mid/outer`, `clip_A/B_severe` ($<50\%$) and `clip_A/B_mild18` ($\sim 75\%$), `tilted` (`valid18/wrong34/unrelated`), and `unequal_blur` (lateral $\sigma=1.0$ on $B$ + asymmetric axial $w_-=0.7, w_+=1.4$ on `valid18/wrong34/unrelated`).

### Primary Independent Test Results (Forward Direction, $N=32$ Parents, Paired Parent-Cluster Bootstrap 95% CIs)

| Metric | `M1_ProfileForward` | `M2_WithheldCrossPred` | `C0_AlwaysAbstain` | Paired `M1 - M2` (95% CI) |
|---|---:|---:|---:|---:|
| Correct retention — Core decidable | **97.5%** [96.3, 98.8] | **83.3%** [75.6, 89.6] | 0.0% [0.0, 0.0] | **+14.2 pp** [+7.7, +21.7] |
| Correct retention — Core `SUPPORT` | **96.2%** [94.1, 97.9] | **78.5%** [68.8, 87.2] | 0.0% [0.0, 0.0] | **+17.7 pp** [+8.3, +28.1] |
| Correct retention — Core `CONTRADICT` | **99.5%** [98.4, 100.0] | **90.6%** [81.8, 96.4] | 0.0% [0.0, 0.0] | **+8.9 pp** [+3.1, +17.2] |
| Correct retention — All `SUPPORT` (incl. 24.5, 25.0) | **73.8%** [71.6, 76.4] | **54.6%** [47.8, 60.8] | 0.0% [0.0, 0.0] | — |
| Correct retention — All `CONTRADICT` (incl. 25.5) | **94.2%** [91.5, 96.9] | **80.8%** [72.3, 87.1] | 0.0% [0.0, 0.0] | — |
| False `SUPPORT` — Wrong shifts ($>25\,\mu\text{m}$) | **0.0%** [0.0, 0.0] | **0.0%** [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0 pp |
| False `SUPPORT` — Unrelated / Copy / 3rd Layer | **0.0%** [0.0, 0.0] | **0.0%** [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0 pp |
| False `SUPPORT` — Pure & Correlated Noise | **0.0%** [0.0, 0.0] | **0.0%** [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0 pp |
| False `SUPPORT` — Severe Clipping ($<50\%$) | **0.0%** [0.0, 0.0] | **0.0%** [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0 pp |
| False `CONTRADICT` — All non-contradict cases | **0.9%** [0.1, 1.8] | **0.3%** [0.0, 1.0] | 0.0% [0.0, 0.0] | — |
| Abstention — Null/artifact targets | **99.4%** [98.8, 100.0] | **100.0%** [100.0, 100.0] | 100.0% [100.0, 100.0] | — |
| Selective accuracy (among non-abstentions) | **98.5%** [97.0, 99.8] | **99.3%** [97.8, 100.0] | N/A | — |
| 95% CI coverage (all identifiable shifts) | **91.3%** [86.6, 94.9] | **92.2%** [88.6, 95.6] | N/A | -0.9 pp [-6.8, +4.1] |
| Net utility vs. `C0` (`+1` correct, `-5` error) | **+0.892** [+0.806, +0.958] | **+0.802** [+0.706, +0.883] | 0.000 | +0.090 [-0.040, +0.223] |

*Bidirectional pooled test metrics ($N=2,240$/method) are nearly identical*: `M1` core retention `97.6% [96.3%, 98.8%]`, CI coverage `88.9% [84.5%, 92.4%]`; `M2` core retention `83.1% [75.4%, 89.4%]`, CI coverage `92.2% [88.6%, 95.5%]`.

### Key Diagnostic Contrasts & Error Audit (All 1,120 Forward Test Cases)
- **`M1_ProfileForward` (8 errors / 1,120 = 0.71%)**: 3 false `CONTRADICT` on `corr_noise` (`9.4%`, where strong 3D-correlated noise mimicked a smooth tilted gradient) and 5 boundary `CONTRADICT` on exact `shift25` (`5/96 = 5.2%` across $w=0.55, 1.5, 3.0$). Zero errors across all other 31 regimes. On `shift0`, 10/32 abstained (`interface_near_slab_boundary`), whereas `M2` achieved `32/32 (100%) SUPPORT`.
- **`M2_WithheldCrossPred` (3 errors / 1,120 = 0.27%)**: All 3 occurred at the exact $25.0\,\mu\text{m}$ boundary (`3/96 = 3.1%`, matching nominal $\alpha/2 = 2.5\%$). **Zero** errors on `corr_noise` (`32/32 ABSTAIN`), unrelated, copy, third-layer, or any non-boundary shift. Trade-off: lower power on `unequal_blur_valid18` (`50.0%` fwd / `56.3%` rev, median bias `-0.97 μm`) vs. `M1` (`100.0%`, `-0.13 μm`) because `M1` explicitly profiles relative lateral blur, and subvoxel-phase sensitivity (`65.0%` retention on pitch `8.640 μm`, phase `(0,0)` vs. `90.8%` on phase `(0.37,-0.29)`), whereas `M1` is phase-invariant (`96.7%–98.3%`).

### Landmark Retention Accounting by Pitch, Clipping Regime, and Direction (Median Counts)

| Pitch ($\mu\text{m}$) | Regime | Dir | Orig | Elig | Outer Full | Outer Partial | Outer $\ge 99\%$ | Retained | Final Fitted |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8.640 | `shift18_w1.5` | fwd / rev | 384 | 384 | 384 | 0 | 384 | 384 | 384 / 384 |
| 8.640 | `clip_A_mild18` & `clip_B_mild18` | fwd / rev | 384 | 384 | 336 | 16 | 344 | 336 | 308 / 318 |
| 8.640 | `clip_A_severe` & `clip_B_severe` | fwd / rev | 384 | 384 | 159 | 22 | 159 | 159 | 159 / 159 |
| 9.362 | `shift18_w1.5` | fwd / rev | 332 | 332 | 332 | 0 | 332 | 332 | 332 / 332 |
| 9.362 | `clip_A_mild18` & `clip_B_mild18` | fwd / rev | 332 | 332 | 305 | 13 | 305 | 305 | 282 / 282 |
| 9.362 | `clip_A_severe` & `clip_B_severe` | fwd / rev | 332 | 332 | 126 | 20 | 136 | 126 | 126 / 126 |

---

## 5. Falsification Suite & Exposed 8-World Regression Checks

### Falsification Tests (All Passed / Confirmed Theoretical Limits)
1. **Blindness Guard**: `PASS` (verified via AST/runtime inspection that inference routines receive only `(vol, mask, coords_A, coords_B, pitch_um, config)`).
2. **Case-Order Invariance (16 random permutations)**: `PASS` (exact bit-for-bit invariant decisions and shift estimates).
3. **Directional Symmetry ($A \to B$ vs. $B \to A$, $N=1,120$ pairs)**:
   - `M1`: `97.14%` decision agreement, `100.0%` landmark count symmetry, `0.2845 μm` median vector-negation error.
   - `M2`: `99.11%` decision agreement, `100.0%` landmark count symmetry, `0.0000 μm` exact vector-negation error.
4. **Indistinguishable-World Falsification ($n=8$ fresh worlds, `SeedSequence([20260303, 3, 0..7])`)**:
   - `unrelated_w40` (violating external $w_{\max}$): `M1` false `SUPPORT` = **5/8**, `M2` = **8/8**.
   - `full_depth_copied_mean` (constant copy across all 12 planes): `M1` false `SUPPORT` = **6/8**, `M2` = **8/8**.
   - `common_texture_80pct_unrel` (80% static common texture + 20% unrelated): `M1` false `SUPPORT` = **8/8**, `M2` = **0/8** (exposing that `M2`'s odd-mode residual test still catches 20% residual unrelated variance that `M1`'s even-dominated fit accepts).
   - `true0_wmax20_uncalibrated` (true $\Delta=0$ evaluated with $w_{\max}=20$): `M1` `SUPPORT` = **6/8**, `M2` = **5/8**.

### Exposed 8-World Legacy Regression Checks (Excluded from Validation Metrics)
- **Original 144 rows**: `M1` scored `40/40` `valid18` `SUPPORT`, `40/40` `wrong34` `CONTRADICT`, `6/8` `true0` `SUPPORT` (`2/8` `ABSTAIN`), `40/40` `unrelated` `ABSTAIN`, `16/16` `copied_mean` `ABSTAIN` (**0 errors**). `M2` scored `33/40` `valid18` `SUPPORT`, `25/40` `wrong34` `CONTRADICT`, `8/8` `true0` `SUPPORT`, `40/40` `unrelated` `ABSTAIN`, `16/16` `copied_mean` `ABSTAIN` (**0 errors**).
- **Extra controls (`clip_A/B`, `copy_A/B`, `w=0.25`)**: **100% `ABSTAIN`** on all `clip_A` (8/8), `clip_B` (8/8), `copy_A` (24/24), `copy_B` (24/24), and `unrelated(w=0.25)` (8/8) for both `M1` and `M2` (**0 errors**).

---

## 6. Ranked Next Measurements (Minimum Added Evidence)

1. **Rank 1 — External CT Axial PSF / Edge-Spread Calibration ($w_{\max}$ & $\boldsymbol{\Sigma}_z$)** *(Smallest sufficient addition to close the `true0` vs. broad-PSF `unrelated` gap)*: A single phantom or air-scroll edge profile from the same reconstruction kernel bounds $w \le w_{\max}$ and fixes $\boldsymbol{\Sigma}_z$, rigorously separating `true0` from broad-PSF unrelated tissue and eliminating `M1`'s correlated-noise false contradictions.
2. **Rank 2 — Repeat Independent Acquisition (or Split-Half Sinogram Reconstruction)** *(Closes the correlated-noise & single-scan noise-floor limit)*: Splitting projections into two independent half-sinograms gives truly independent noise realizations $\varepsilon^{(1)} \perp \varepsilon^{(2)}$ at identical geometry, collapsing both `corr_noise` false positives and the single-scan signal gate uncertainty to zero, though it still cannot break static common texture $C$ or full-depth physical mixing.
3. **Rank 3 — Disjoint-Context Multi-Patch / Sheet-Continuity Tracking** *(Closes the winding-identification & static common-texture limit)*: Because a local match never identifies a winding and static scanner artifacts (rings/streaks) are fixed in detector coordinates, verifying consistent local correspondence across spatially separated patches along the unwrapped surface eliminates static common-mode artifacts and tests global sheet identity.
4. **Rank 4 — Extended Axial Depth Window ($|z| > 5.5$ voxels)** *(Helpful only if $w > 4$ voxels)*: Widens the lever arm of $\mathbf{g}(w)$ without changing lateral resolution, shifting the minimax breakdown threshold upward linearly with slab half-thickness $Z_{\max}$.

---

## 7. Reproducibility & File Index
- Verifier implementation: `depth_profile_study/depth_profile_verifier.py`
- Experiment harness & falsification suite: `depth_profile_study/run_experiment.py`
- Frozen config (`SHA-256: 25a97fabbec66841f2b0ca43b55f9d5e40ce7224fdbfe9cfa13442f43812381d`): `depth_profile_study/data/frozen_configs.json`
- Calibration manifest & decisions: `depth_profile_study/data/calibration_manifest.json`, `depth_profile_study/data/calibration_decisions.csv`
- Independent test manifest, per-source decisions & regime summary: `depth_profile_study/data/test_manifest.json`, `depth_profile_study/data/test_decisions.csv`, `depth_profile_study/data/test_regime_summary.csv`
- Exposed 8-world regression checks: `depth_profile_study/data/exposed_fixture_checks.csv`
- Diagnostic figures: `depth_profile_study/assets/fig1_theoretical_limits.png` (`.svg`), `depth_profile_study/assets/fig2_method_comparison.png` (`.svg`)
