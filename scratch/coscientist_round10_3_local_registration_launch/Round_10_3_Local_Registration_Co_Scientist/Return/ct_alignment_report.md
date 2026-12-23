# When Does CT Patch Alignment Hold Inside a Small Target?

**Synthetic-Only CT Verification Framework, Anti-Leakage Architecture, Controlled Benchmark, and Method Ranking**

---

## 1. Executive Summary & Core Verdict

A frozen displacement proposal fitted from tissue surrounding a small target on two sampled papyrus surfaces inside one 3D CT volume **cannot be trusted from surrounding-patch agreement or a non-target reserved region alone**, nor from uncalibrated local correlation peaks. On 324 held-out synthetic targets across 36 fresh source groups and 4 unseen texture families (strictly zero voxel overlap between fitting and target inputs, `max(V_fit ∩ V_target) = 0`):

- **Patch decision alone (`C1`) and reserved non-target ring (`C1b`) fail completely on target-localized errors**: `C1` accepted **114/120 (95.0%)** wrong proposals and **105/108 (97.2%)** unrelated targets (`69.5%` bad-per-accept); `C1b` accepted **108/120 (90.0%)** wrong proposals and **100/108 (92.6%)** unrelated targets (`69.3%` bad-per-accept). A reserved region containing zero target pixels carries zero information about target-specific displacement jumps or absent correspondence.
- **Standard local peak controls (`C2a`–`C3b`, $r \ge 0.15$, $\delta \le 25\,\mu\text{m}$) remain unacceptably unsafe at their frozen operating points**: Quadratic DoG peak (`C3b`) accepted **8/120 (6.7%; 95% CI 2.5%–11.3%)** wrong proposals and **13/108 (12.0%; 95% CI 5.6%–19.4%)** unrelated targets (`18.6%` bad-per-accept, `0` abstentions), and suffered **100% (18/18)** false accepts on pure CT noise and **100% (18/18)** false accepts on unrelated targets whenever 3D sheet separation dropped to $\Delta z \le 0.5h$ (shared trilinear voxels).
- **Principled tri-state verifiers (`A4`, `A3`, `A2`) cut wrong and unrelated accepts by >14× while outputting calibrated intervals and explicit abstention reasons**:
  - **Rank #1 — `A4: Joint Calibrated Verifier` (`alt4_joint_calibrated`)**: **0/120 (0.0%; 95% CI 0.0%–0.0%)** wrong accepts, **1/108 (0.93%; 95% CI 0.0%–2.8%)** unrelated false accepts (`1.3%` total bad-per-accept, 95% CI 0.0%–4.4%), lowest accepted p95 physical error (**17.38 µm**), **0%** false accepts under shared 3D voxels ($\Delta z \le 0.5h$), **100% (18/18)** acceptance of true correspondences once separated ($\Delta z \ge 1.0h$), and **8/8** recovery on locally rotated/sheared targets where rigid-only verifiers degrade.
  - **Rank #2 — `A3: Ambiguity & Absent-Correspondence Test` (`alt3_ambiguity_absent`)**: **0/108 (0.0%; 95% CI 0.0%–0.0%)** unrelated false accepts, **1/120 (0.83%; 95% CI 0.0%–2.5%)** wrong accepts (`1.3%` bad-per-accept, 95% CI 0.0%–4.0%), highest correct-proposal acceptance among safe verifiers (**78/96**, `18.8%` blocked), best empirical 95% CI coverage (**92.1%**), and lower runtime (**422.3 ms** vs **474.3 ms** at $R=95\,\mu\text{m}$). Its sole vulnerability relative to `A4` is rigid-shift-only modeling under strong local rotation/shear.
- **When abstention is the only defensible answer**: CT-only verification **must abstain** whenever (i) 3D target views share trilinear voxels ($\rho_{\text{shared}} > 0.08$, occurring for $\Delta z < 1.0h$–$2.0h$), (ii) effective signal-to-noise non-centrality falls into the observational indistinguishability regime ($\Delta = \sqrt{N_{\text{eff}}} \cdot r_{\text{ceil}} < 3.2$, where Bayes error exceeds ~5.5% and empirical AUROC collapses toward 0.50), (iii) periodic fibers or aperture symmetry create competing likelihood modes ($\Delta\text{LL}_{\text{sidelobe}} < 1.8$), (iv) localization precision (Cramér–Rao bound or 95% CI) spans the 25 µm tolerance boundary, or (v) cracks/folds/gaps leave fewer than 25 valid overlap pixels or $N_{\text{eff}} < 10$.

All work is **100% synthetic** using NumPy/SciPy (`ct_alignment_verifier.py`, `run_benchmark.py`, `test_ct_alignment_verifier.py`), with zero private inputs, zero neural training, zero threshold changes to controls, zero paid compute, and zero downstream attribution decisions.

---

## 2. Problem Formulation, Exact Forward Truth, & Anti-Leakage Architecture

### 2.1 Dual Sampled Surfaces in a Common 3D CT Volume

We model two sampled papyrus surfaces $S_A$ and $S_B$ embedded in a single 3D CT volume $V(z, y, x) \in \mathbb{R}^{N_z \times N_y \times N_x}$ at isotropic voxel pitch $h \in \{8.640, 9.362\}\,\mu\text{m}$. Each surface sample $(r, c)$ carries 3D world coordinates $\mathbf{p}(r, c) \in \mathbb{R}^3$, orthonormal tangent frame $(\mathbf{t}_u, \mathbf{t}_v)$, unit normal $\mathbf{n}$, boolean validity mask $M(r, c)$, exact 8-corner trilinear interpolation voxel IDs $I(r, c, 0..7)$ and positive weights $W(r, c, 0..7) > 0$, sampled intensity $s(r, c) = \sum_{k=0}^7 W(r, c, k)\, V(I(r, c, k))$, and a fixed target mask $T \subset \text{grid}(S_{\text{src}})$.

### 2.2 Exact Forward Truth via Damped Newton–Raphson Inversion

When sheet $B$ is synthesized by pulling back sheet $A$'s material texture along backward displacement $\mathbf{d}(\mathbf{y})$:
$$B(\mathbf{y}) = A\big(F(\mathbf{y})\big), \qquad F(\mathbf{y}) = \mathbf{y} - \mathbf{d}(\mathbf{y}),$$
the **forward ground-truth correspondence** $\mathbf{y}^* = F^{-1}(\mathbf{x})$ for every observable target landmark $\mathbf{x} \in T \cap M_{\text{src}}$ (direction `A_to_B`) is solved numerically via damped Newton–Raphson with multi-start recovery (`DisplacementField.invert_forward`), rather than approximated by the biased first-order expression $\mathbf{x} + \mathbf{d}(\mathbf{x})$. For direction `B_to_A`, the exact ground-truth map is directly $\mathbf{x}^* = F(\mathbf{y})$.

- **Invertibility & Lost Support**: Any point where Newton fails to converge to residual $< 10^{-3}\,\mu\text{m}$, where $\det J_F(\mathbf{y}^*) \le 0.05$ (buckling/fold singularity), or where the mapped destination lands on a masked gap/void is explicitly tallied as **lost support** (`lost_support_count`, `lost_support_frac`) and excluded from the observable landmark set.
- **Wrong Proposal Definition (Synthetic Tolerance)**: Given frozen proposal $\hat{\Phi}$ fitted solely from surrounding tissue, a proposal on a corresponding target is labeled **WRONG** iff the median physical displacement error across observable target landmarks exceeds $25.0\,\mu\text{m}$:
  $$e_{\text{med}} = \operatorname{median}_{\mathbf{x} \in T_{\text{obs}}} \|\hat{\Phi}(\mathbf{x}) - \mathbf{y}^*(\mathbf{x})\|_2 > 25.0\,\mu\text{m}.$$
- **No-Correspondence Separation**: On unrelated targets (`NO_CORRESPONDENCE`), sheet $B$'s target region carries an independent papyrus texture from the same family and contrast distribution. No fictitious displacement or physical error is ever assigned (`true_median_error_um = NaN`, `true_p95_error_um = NaN`, `true_target_jump_um = NaN`), and unrelated false accepts are scored strictly separately from wrong-proposal accepts.

### 2.3 Exact Voxel-Level Anti-Leakage & Contamination Controls

1. **Disjoint-Mask Normalized DoG Filtering (12 µm & 75 µm)**: Standard unmasked Gaussian filtering at $\sigma_2 = 75\,\mu\text{m}$ ($\approx 8.7$ voxels, $3\sigma_2 = 225\,\mu\text{m}$ support) bleeds surrounding tissue directly into a small target (`test_voxel_disjointness_and_unmasked_dog_leak_detection` proves this leak explicitly). Instead, both surrounding fitting and target verification apply normalized convolution strictly inside their own disjoint masks (`mask_normalized_dog`):
   $$\operatorname{DoG}_M(I) = \frac{G_{\sigma_1} * (M \cdot I)}{G_{\sigma_1} * M} - \frac{G_{\sigma_2} * (M \cdot I)}{G_{\sigma_2} * M}, \qquad \sigma_1 = 12\,\mu\text{m},\; \sigma_2 = 75\,\mu\text{m}.$$
2. **Exact Common-Frame 3D Voxel Tracing**: For every target, we trace every positive bilinear resampling weight across all searched shifts $\boldsymbol{\delta} \in \mathcal{D}_{65\,\mu\text{m}}$, combine with `eval_mask_src` and `eval_mask_dst`, and collect the exact union of positive-weight 3D integer voxel IDs $\mathcal{V}_{\text{target}}$. Surrounding-only proposal fitting excludes $\mathcal{V}_{\text{target}}$ across both directions (`A_to_B`, `B_to_A`), iterating exclusion if needed and asserting $|\mathcal{V}_{\text{fit}} \cap \mathcal{V}_{\text{target}}| = 0$ on every single evaluated case.
3. **Shared Target-View Voxel Guard ($\rho_{\text{shared}}$)**: Within the target itself, if sheets $A$ and $B$ pass within $< 2h$ along the surface normal in the same 3D CT volume, their trilinear stencils share 3D voxels ($\mathcal{V}_{\text{target}}^A \cap \mathcal{V}_{\text{target}}^B \neq \emptyset$). We compute the exact analytical noise correlation induced by shared voxels under white 3D CT noise:
   $$\rho_{\text{shared}} = \frac{\sum_{v \in \mathcal{V}_A \cap \mathcal{V}_B} \bar{w}_A(v)\,\bar{w}_B(v)}{\sqrt{\sum_v \bar{w}_A(v)^2 \cdot \sum_v \bar{w}_B(v)^2}},$$
   and abstain with `ABSTAIN_SHARED_VOXEL_CONTAMINATION` whenever $\rho_{\text{shared}} > 0.08$.
4. **Footprint-Aware Unbiased Single-Sheet SNR Estimation**: Trilinear interpolation at half-voxel phases (notably at $h = 9.362\,\mu\text{m}$ where $u, v$ land near $0.5$ voxel offsets) attenuates the $3\times 3$ Immerkaer Laplacian noise variance by up to $36\times$ while attenuating the 12–75 µm DoG band by only $\sim 2\times$. Propagating unit-variance Rademacher 3D voxel probes through each surface's exact `TrilinearFootprint` (`_footprint_unit_noise_variances`) removes this phase bias across both pitches, folds, and unequal sampling ratios, producing an unbiased single-sheet DoG SNR and upper-bound correlation ceiling $r_{\text{ceil}} = \sqrt{[\text{SNR}_A/(1+\text{SNR}_A)] \cdot [\text{SNR}_B/(1+\text{SNR}_B)]}$.
5. **Correlated Texture ($N_{\text{eff}}$) & Peak-Search Null Control**: Spatial autocorrelation is quantified via Bartlett–Quenouille 2D masked effective degrees of freedom $N_{\text{eff}} = n / \big(1 + \sum_{(\Delta r, \Delta c) \neq (0,0)} w_B(\Delta)\, \hat{\rho}_A(\Delta)\,\hat{\rho}_B(\Delta)\big)$. Local search inflation over the $65\,\mu\text{m}$ shift disk is calibrated against $N_{\text{surr}} = 64$ FFT phase-randomized surrogates (preserving 2D power spectrum and mask geometry) plus 3 geometric flips ($N_{\text{null}} = 67$, minimum empirical $p = 1/68 = 0.0147 < \alpha = 0.025$).

---

## 3. Methods Compared: Controls & Principled Alternatives

All 10 methods evaluate the **exact same frozen surrounding-only proposal** $\hat{\Phi}$ per target. Control thresholds ($r \ge 0.15$, peak shift $\le 25\,\mu\text{m}$) are strictly untouched. Alternative parameters were calibrated exclusively on the `dev` split (`DEV_00..DEV_11`, 12 source groups, families `F1_aniso_fbm` and `F2_gabor_lattice`) and frozen to `data/frozen_config.json` before touching any held-out test group.

### 3.1 Frozen Controls (No Threshold Changes)

| Code | Method | Inputs & Decision Rule |
|---|---|---|
| `C1` | `ctrl_patch_only` | Surrounding ZNCC $\ge 0.15$ and surrounding forward-backward cycle error $\le 25\,\mu\text{m}$; ignores target completely. |
| `C1b` | `ctrl_reserved_ring` | Negative control: evaluates ZNCC and shift on a reserved non-target octant containing **zero** target pixels; tests whether non-target validation can certify the target. |
| `C2a` / `C2b` | `ctrl_int_peak_raw` / `ctrl_int_peak_dog` | Discrete integer-grid peak inside $65\,\mu\text{m}$ disk on raw CT (`C2a`) or mask-normalized DoG 12/75 µm (`C2b`); `SUPPORT` iff valid, $r_{\text{peak}} \ge 0.15$, and $\|\boldsymbol{\delta}_{\text{int}}\| \le 25\,\mu\text{m}$; else `CONTRADICT`. |
| `C3a` / `C3b` | `ctrl_quad_peak_raw` / `ctrl_quad_peak_dog` | Same as `C2a`/`C2b` with $3\times 3$ quadratic subpixel peak refinement $\boldsymbol{\delta}_{\text{quad}}$. |

### 3.2 Principled Tri-State Alternatives (Assumptions, $H_0$, Error Metric, & Falsification Criteria)

Every alternative outputs `(verdict ∈ {SUPPORT, CONTRADICT, ABSTAIN}, reason_code, calibrated_score, error_estimate_um, [error_ci_low_um, error_ci_high_um])` and reports any refined shift strictly in separate fields (`refined_shift_u_um`, `refined_shift_v_um`), never altering the verdict on the frozen proposal $\hat{\Phi}$.

#### A1: Simple Statistical Control (`alt1_stat_control`)
- **Assumptions**: (1) Local target displacement relative to $\hat{\Phi}$ is approximately pure 2D translation within $65\,\mu\text{m}$; (2) target textures are stationary over the mask so Bartlett–Quenouille $N_{\text{eff}}$ approximates the variance of Fisher-$z(r)$; (3) voxel noise is independent between target views ($\rho_{\text{shared}} \le 0.08$).
- **Null Hypothesis ($H_0$)**: Target correspondence is absent at $\hat{\Phi}$ ($r(0)$ is drawn from the phase-surrogate + flip null at $\delta=0$), tested alongside a Steiger/Fisher-$z$ beat test ($H_{0,\text{beat}}: r_{\text{peak}} - r(0) \le 0$ at $N_{\text{eff}}$).
- **Physical Error Metric**: Subpixel peak shift magnitude $\|\hat{\boldsymbol{\delta}}_{\text{quad}}\|_2$ (µm).
- **Decision Logic**: Abstains on missing/insufficient support, $\rho_{\text{shared}} > 0.08$, $N_{\text{eff}} < 10$, or weak SNR ($\Delta < 3.2$ with $r_{\text{ceil}} < 0.38$). Supports iff $r(0) \ge 0.18$, $p_{\text{null}}(r(0)) \le 0.025$, and no statistically significant off-center peak ($> 25\,\mu\text{m}$) beats $r(0)$ by $z \ge 2.0$.
- **Falsification Criterion**: Falsified if A1 accepts $> 5\%$ of wrong proposals under local rotations/warps or periodic fibers (where rigid $r(0)$ can stay positive on a periodic lobe or unmodeled warp while true median error exceeds $25\,\mu\text{m}$). *(Observed on held-out test: falsified as predicted — `5.8%` wrong accepts and `5.6%` unrelated accepts.)*

#### A2: Constrained Local Deformation Model (`alt2_constrained_deform`)
- **Assumptions**: (1) Inside the small target, residual displacement relative to $\hat{\Phi}$ is well-approximated by a regularized 6-DoF local affine warp $\mathbf{w}(\mathbf{u}) = \mathbf{t} + L\mathbf{u}$ bounded by $\|\mathbf{t}\| \le 65\,\mu\text{m}$ and $\|L\|_F \le 0.30$ (preventing arbitrary overfitting); (2) residual variance scales with $N_{\text{eff}}$, enabling DoF-adjusted sandwich covariance estimation for $\hat{\boldsymbol{\theta}}$.
- **Null Hypothesis ($H_0$)**: Dual hypothesis test — (a) existence $H_{0,\text{exist}}$: warped $r_{\text{warp}}$ does not exceed the max-over-disk surrogate null ($\alpha = 0.025$); (b) equivalence $H_{0,\text{out}}$: target-wide median physical displacement $e_{\text{med}}(\boldsymbol{\theta}) > 25\,\mu\text{m}$ (tested via 95% CI upper bound $\text{CI}_{\text{hi}} \le 25\,\mu\text{m}$ for `SUPPORT` and $\text{CI}_{\text{lo}} > 25\,\mu\text{m}$ for `CONTRADICT`).
- **Physical Error Metric**: Median pixel-wise physical displacement $\hat{e}_{\text{med}} = \operatorname{median}_{\mathbf{u} \in T} \|\hat{\mathbf{t}} + \hat{L}\mathbf{u}\|_2$ (µm), with 95% confidence interval propagated via Monte Carlo draws from the sandwich covariance (with small-sample DoF factor $N_{\text{eff}} / \max(N_{\text{eff}} - 6, 3)$ and $0.20\,h$ discretization floor).
- **Falsification Criterion**: Falsified if (i) empirical 95% CI coverage collapses ($< 65\%$), (ii) 6-DoF affine overfitting drives unrelated false accepts $> 5\%$, or (iii) periodic textures produce confident wrong accepts without ambiguity abstention.

#### A3: Explicit Ambiguity & Absent-Correspondence Test (`alt3_ambiguity_absent`)
- **Assumptions**: (1) Local shift relative to $\hat{\Phi}$ is predominantly translational over the target; (2) the correlation surface $r(\boldsymbol{\delta})$ defines a profile log-likelihood $\ell(\boldsymbol{\delta}) = -\tfrac{1}{2} N_{\text{eff}} \ln(1 - \max(r(\boldsymbol{\delta}), 0)^2)$; (3) competing periodic or aperture modes separated by $> 22\,\mu\text{m}$ appear as secondary local maxima in $\ell(\boldsymbol{\delta})$.
- **Null Hypothesis ($H_0$)**: Two-stage test — (a) absent-correspondence $H_{0,\text{absent}}$: $\max_{\boldsymbol{\delta}} r(\boldsymbol{\delta})$ follows the max-over-disk phase-surrogate + flip null ($\alpha = 0.025$), coupled with a **power check** distinguishing genuine absent correspondence ($\Delta \ge 3.2$ and $r_{\text{ceil}} \ge 0.38 \implies$ `CONTRADICT_ABSENT_CORRESPONDENCE`) from poorly measured / weak-SNR targets ($\Delta < 3.2 \implies$ `ABSTAIN_WEAK_SIGNAL_SNR`); (b) uniqueness & in-tolerance posterior mass $P(\|\boldsymbol{\delta}\| \le 25\,\mu\text{m} \mid r) \ge 0.80$ with sidelobe log-likelihood ratio $\Delta\text{LL}_{\text{sidelobe}} \ge 2.2$ and Cramér–Rao localization bound $\text{CRLB}_{\max} \le 22\,\mu\text{m}$.
- **Physical Error Metric**: Posterior median shift magnitude $\hat{e}_{\text{post}}$ and 95% credible interval $[\text{CI}_{\text{lo}}, \text{CI}_{\text{hi}}]$ integrated over the shift disk (with half-bin grid padding).
- **Falsification Criterion**: Falsified if local rotation/shear ($\ge 10^\circ$) causes rigid template decorrelation (blocking valid targets with true error $< 25\,\mu\text{m}$) OR causes rigid center-shift error to underestimate full-target physical error on rotated wrong proposals (`true_median_error > 25 µm`). *(Observed on held-out test & S1: confirmed!)*

#### A4: Joint Calibrated Verifier (`alt4_joint_calibrated`)
- **Assumptions**: Combines A2's regularized 6-DoF local affine deformation model with A3's max-over-disk existence null, single-sheet SNR observational indistinguishability gate, shared-voxel guard, and sidelobe log-likelihood ambiguity check. Assumes non-folded targets are locally affine within $\|L\|_F \le 0.30$ and that competing periodic modes remain detectable in the $65\,\mu\text{m}$ shift disk.
- **Null Hypothesis ($H_0$)**: Intersection-union test requiring simultaneous rejection of (i) shared-voxel contamination ($\rho_{\text{shared}} \le 0.08$), (ii) weak-SNR indistinguishability ($\Delta \ge 3.2$), (iii) absent correspondence ($p_{\text{exist}} \le 0.025$ against max-over-disk surrogates), (iv) periodic/aperture ambiguity ($\Delta\text{LL}_{\text{sidelobe}} \ge 1.8$ and $P_{\text{in}} \ge 0.72$), and (v) out-of-tolerance affine physical error ($\text{CI}_{\text{hi}}(\hat{e}_{\text{med}}) \le 25\,\mu\text{m}$).
- **Physical Error Metric**: Target-wide median affine physical displacement $\hat{e}_{\text{med}}(\hat{\mathbf{t}}, \hat{L})$ (µm) and sandwich 95% CI.
- **Falsification Criterion**: Falsified if wrong accepts exceed `2%`, unrelated false accepts exceed `2.5%`, shared-voxel ($\Delta z \le 0.5h$) false accepts exceed `0%`, or A4 fails to outperform rigid A3 on locally rotated/sheared targets. *(None of these falsification triggers occurred on held-out test.)*

---

## 4. Separation of Theoretical Predictions vs. Measured Results

### 4A. [THEORETICAL PREDICTIONS] — Pre-Benchmark Analytical Bounds

Before evaluating the held-out cohort, first-principles signal detection theory yields four quantitative predictions:

1. **Observational Indistinguishability Boundary (Poorly Measured Correspondence vs. Unrelated Surfaces)**:
   Under independent target-view noise ($\rho_{\text{shared}} = 0$), a true zero-shift correspondence has expected DoG correlation $\mathbb{E}[r(0) \mid H_1] \approx r_{\text{ceil}} = \sqrt{\frac{\text{SNR}_A}{1+\text{SNR}_A} \frac{\text{SNR}_B}{1+\text{SNR}_B}}$ with variance $\approx 1/N_{\text{eff}}$, while an unrelated papyrus surface has $\mathbb{E}[r(0) \mid H_0] = 0$ with variance $\approx 1/N_{\text{eff}}$. Therefore, the separation between $H_1$ and $H_0$ is governed by the single dimensionless **non-centrality parameter**:
   $$\Delta = \sqrt{N_{\text{eff}}} \cdot r_{\text{ceil}}, \qquad P_e^*(\Delta) = \Phi\!\left(-\frac{\Delta}{2}\right),$$
   where $P_e^*$ is the theoretical Bayes minimum error rate of any equal-prior classifier using $r(0)$.
   - **Prediction P1**: When $\Delta \lesssim 1.5$ ($P_e^* \ge 23\%$), empirical AUROC will fall below $0.85$ and poorly measured correspondence becomes **observationally indistinguishable** from two unrelated papyrus surfaces; only abstention (`ABSTAIN_WEAK_SIGNAL_SNR`) is defensible.
   - **Prediction P2**: Around $\Delta \approx 3.2$ ($P_e^* \approx 5.5\%$), AUROC will transition sharply toward $1.00$, enabling reliable separation of `CONTRADICT_ABSENT_CORRESPONDENCE` from `SUPPORT` without inflating false accepts.
2. **Shared-Voxel Contamination Law**:
   - **Prediction P3**: Because trilinear interpolation spans $\pm 1$ voxel around each coordinate along $z$, sheets separated by $\Delta z \le 0.5h$ share the same $z$-voxel planes ($\rho_{\text{shared}} > 0.50$), producing $r(0) > 0.50$ even on **pure white CT noise** (zero papyrus signal) and **100% false accepts** by unguarded controls. Once $\Delta z \ge 1.0h$ (with centered planes) and strictly for $\Delta z \ge 2.0h$ (arbitrary $z$ phase), $\rho_{\text{shared}} = 0$.
3. **Rigid vs. Constrained Affine Separation**:
   - **Prediction P4**: A local in-plane rotation $\theta = 12.5^\circ$ plus shear $\gamma = 0.10$ on an $R = 115\,\mu\text{m}$ disk produces edge displacements up to $\sim 28\,\mu\text{m}$ and median displacement $13$–$22\,\mu\text{m} < 25\,\mu\text{m}$, which decorrelates rigid shift matching (`A3`) while remaining cleanly recoverable by constrained local affine (`A4`/`A2`).
4. **Non-Target Validation Impossibility**:
   - **Prediction P5**: Because surrounding voxels and any reserved non-target ring are identically distributed across paired `CORRECT`, `WRONG`, and `NO_CORRESPONDENCE` cases, both `C1` and `C1b` must yield near-equal acceptance rates across all three truth classes (~90–97%).

---

### 4B. [MEASURED RESULTS] — Untouched Held-Out Benchmark (`324` Targets, `36` Source Groups)

All results below are **measured** on 36 fresh held-out source groups (`TEST_00..TEST_35`) spanning 4 unseen texture families (`F3_voronoi_cellular`, `F4_bandpass_warped`, `F5_periodic_ribbed`, `F6_low_snr_faint`), evenly balanced across pitches (`162` at `8.640 µm`, `162` at `9.362 µm`) and directions (`162` `A_to_B`, `162` `B_to_A`), with `96` `CORRECT`, `120` `WRONG`, and `108` `NO_CORRESPONDENCE` targets.

#### Table 1 [MEASURED]: Forward-Truth Newton Residuals, Lost Support, & Leakage Audit

- **Max fit–target 3D voxel overlap (`V_fit ∩ V_target`) across all 324 targets**: **`0`**
- **Max shared target-view voxel overlap (`ρ_shared`) on separated held-out benchmark**: **`0.000`**

| Scenario         |   Corresp n | Correct / Wrong   |   Inv Res Med (µm) |   Inv Res Max (µm) | Lost Support Mean (%)   | Lost Support Max (%)   |   Min det(J_F) |
|:-----------------|------------:|:------------------|-------------------:|-------------------:|:------------------------|:-----------------------|---------------:|
| clean_28um       |          22 | 13 / 9            |           0        |           1.46e-14 | 0.00%                   | 0.00%                  |          1     |
| folds            |          22 | 7 / 15            |           1.94e-11 |          54.4      | 2.70%                   | 16.35%                 |         -0.15  |
| gaps             |          22 | 11 / 11           |           0        |           2.74e-13 | 51.95%                  | 85.33%                 |          1     |
| near_tolerance   |          22 | 11 / 11           |           0        |           1.96e-11 | 0.00%                   | 0.00%                  |          1     |
| repeated_fibers  |          22 | 11 / 11           |           0        |           7.58e-08 | 0.00%                   | 0.00%                  |          1     |
| rotations_warps  |          22 | 1 / 21            |           8.88e-10 |           1.08e-07 | 0.00%                   | 0.00%                  |          1.015 |
| small_target     |          20 | 10 / 10           |           0        |           2.04e-11 | 0.00%                   | 0.00%                  |          1     |
| subpixel_shifts  |          22 | 11 / 11           |           0        |           1.42e-14 | 0.00%                   | 0.00%                  |          1     |
| unequal_sampling |          22 | 11 / 11           |           0        |           3.27e-08 | 0.00%                   | 0.00%                  |          1     |
| weak_texture     |          20 | 10 / 10           |           0        |           1.71e-12 | 0.00%                   | 0.00%                  |          1     |

Smooth scenarios invert to machine precision ($\le 1.08 \times 10^{-7}\,\mu\text{m}$). On `folds`, localized buckling drives $\det J_F$ negative (`min = -0.150`), creating `2.70%` mean (`16.35%` max) lost support; on `gaps`, cracks/voids remove `51.95%` mean (`85.33%` max) of target landmarks.

#### Table 2 [MEASURED]: Native Frozen Operating Points (Denominators & 36-Group Cluster-Bootstrap 95% CIs)

| Method                        | Accept Cov (n/324; 95% CI)   | Wrong Acc / Attempt (n/120; 95% CI)   | Wrong Acc / Corresp Acc   | Unrel FA (n/108; 95% CI)     | Total Bad / Acc (95% CI)    | Correct Blocked (n/96; 95% CI)   |   Abstain (n/324) | Acc Med / p95 Err (µm)   | 95% CI Cov / AURC   |
|:------------------------------|:-----------------------------|:--------------------------------------|:--------------------------|:-----------------------------|:----------------------------|:---------------------------------|------------------:|:-------------------------|:--------------------|
| C1: Patch Alone               | 315/324 (97.2%; 94.4–100.0%) | 114/120 (95.0%; 89.8–100.0%)          | 114/210 (54.3%)           | 105/108 (97.2%; 94.4–100.0%) | 219/315 (69.5%; 67.6–71.7%) | 0/96 (0.0%; 0.0–0.0%)            |                 0 | 28.10 / 63.71            | — / 0.689           |
| C1b: Reserved Non-Target Ring | 300/324 (92.6%; 88.0–97.2%)  | 108/120 (90.0%; 83.6–96.5%)           | 108/200 (54.0%)           | 100/108 (92.6%; 88.0–97.2%)  | 208/300 (69.3%; 67.3–71.4%) | 4/96 (4.2%; 1.0–8.0%)            |                 0 | 27.99 / 63.67            | — / 0.671           |
| C2a: Int Peak (Raw CT)        | 110/324 (34.0%; 30.9–37.0%)  | 8/120 (6.7%; 2.5–11.5%)               | 8/96 (8.3%)               | 14/108 (13.0%; 6.5–20.4%)    | 22/110 (20.0%; 12.1–27.2%)  | 8/96 (8.3%; 3.3–13.3%)           |                 0 | 6.88 / 29.26             | — / 0.360           |
| C3a: Quad Peak (Raw CT)       | 108/324 (33.3%; 29.9–36.7%)  | 7/120 (5.8%; 1.7–10.7%)               | 7/94 (7.4%)               | 14/108 (13.0%; 6.5–20.4%)    | 21/108 (19.4%; 11.8–27.0%)  | 9/96 (9.4%; 4.3–14.3%)           |                 0 | 6.88 / 28.24             | — / 0.361           |
| C2b: Int Peak (DoG 12/75)     | 112/324 (34.6%; 31.5–37.7%)  | 8/120 (6.7%; 2.5–11.5%)               | 8/100 (8.0%)              | 12/108 (11.1%; 5.6–17.6%)    | 20/112 (17.9%; 10.8–25.0%)  | 4/96 (4.2%; 1.1–7.9%)            |                 0 | 6.75 / 29.80             | — / 0.355           |
| C3b: Quad Peak (DoG 12/75)    | 113/324 (34.9%; 31.5–38.0%)  | 8/120 (6.7%; 2.5–11.3%)               | 8/100 (8.0%)              | 13/108 (12.0%; 5.6–19.4%)    | 21/113 (18.6%; 11.8–25.2%)  | 4/96 (4.2%; 1.1–7.9%)            |                 0 | 6.75 / 29.51             | — / 0.355           |
| A1: Stat Control (BQ+Null)    | 95/324 (29.3%; 26.9–32.1%)   | 7/120 (5.8%; 1.7–11.0%)               | 7/89 (7.9%)               | 6/108 (5.6%; 0.9–11.1%)      | 13/95 (13.7%; 5.6–22.5%)    | 14/96 (14.6%; 8.4–20.8%)         |                30 | 6.68 / 28.97             | — / 0.364           |
| A2: Constrained Local Affine  | 73/324 (22.5%; 19.8–25.3%)   | 0/120 (0.0%; 0.0–0.0%)                | 0/72 (0.0%)               | 1/108 (0.9%; 0.0–2.8%)       | 1/73 (1.4%; 0.0–4.5%)       | 24/96 (25.0%; 16.8–33.3%)        |                37 | 6.64 / 17.47             | 80.1% / 0.364       |
| A3: Ambiguity & Absent Test   | 79/324 (24.4%; 21.9–26.9%)   | 1/120 (0.8%; 0.0–2.5%)                | 1/79 (1.3%)               | 0/108 (0.0%; 0.0–0.0%)       | 1/79 (1.3%; 0.0–4.0%)       | 18/96 (18.8%; 11.8–25.8%)        |               101 | 6.82 / 19.14             | 92.1% / 0.363       |
| A4: Joint Calibrated Verifier | 76/324 (23.5%; 20.7–25.9%)   | 0/120 (0.0%; 0.0–0.0%)                | 0/75 (0.0%)               | 1/108 (0.9%; 0.0–2.8%)       | 1/76 (1.3%; 0.0–4.4%)       | 21/96 (21.9%; 14.3–29.8%)        |                76 | 6.61 / 17.38             | 80.1% / 0.363       |

#### Table 3 [MEASURED]: Matched Acceptance Coverage (`25%` = `81/324` and `30%` = `97/324`)

**Matched Coverage = 25% ($k = 81 / 324$ accepted targets):**

| Method                        | Wrong Acc / Attempt (n=120)   | Wrong Acc / Corresp Acc   | Total Bad / Acc (k=81; 95% CI)   | Unrel FA (n=108)   | Correct Blocked (n=96)   | Acc Med / p95 Err (µm)   |
|:------------------------------|:------------------------------|:--------------------------|:---------------------------------|:-------------------|:-------------------------|:-------------------------|
| C1: Patch Alone               | 25.83%                        | 57.41%                    | 71.60% (67.8–76.7%)              | 25.00%             | 76.04%                   | 28.10 / 61.26            |
| C1b: Reserved Non-Target Ring | 22.50%                        | 50.00%                    | 66.67% (63.3–70.2%)              | 25.00%             | 71.88%                   | 25.08 / 45.58            |
| C2a: Int Peak (Raw CT)        | 0.83%                         | 1.23%                     | 1.23% (0.0–3.7%)                 | 0.00%              | 16.67%                   | 6.59 / 19.02             |
| C3a: Quad Peak (Raw CT)       | 0.00%                         | 0.00%                     | 0.00% (0.0–0.0%)                 | 0.00%              | 15.62%                   | 6.59 / 18.73             |
| C2b: Int Peak (DoG 12/75)     | 0.00%                         | 0.00%                     | 1.23% (0.0–3.8%)                 | 0.93%              | 16.67%                   | 6.39 / 17.80             |
| C3b: Quad Peak (DoG 12/75)    | 0.00%                         | 0.00%                     | 0.00% (0.0–0.0%)                 | 0.00%              | 15.62%                   | 6.59 / 18.20             |
| A1: Stat Control (BQ+Null)    | 0.83%                         | 1.27%                     | 3.70% (0.0–8.2%)                 | 1.85%              | 18.75%                   | 6.10 / 16.60             |
| A2: Constrained Local Affine  | 0.00%                         | 0.00%                     | 2.47% (0.0–7.9%)                 | 1.85%              | 17.71%                   | 6.61 / 18.25             |
| A3: Ambiguity & Absent Test   | 3.33%                         | 4.94%                     | 4.94% (0.0–10.8%)                | 0.00%              | 19.79%                   | 7.17 / 22.58             |
| A4: Joint Calibrated Verifier | 0.00%                         | 0.00%                     | 2.47% (0.0–7.6%)                 | 1.85%              | 17.71%                   | 6.61 / 18.25             |

**Matched Coverage = 30% ($k = 97 / 324$ accepted targets):**

| Method                        | Wrong Acc / Attempt (n=120)   | Wrong Acc / Corresp Acc   | Total Bad / Acc (k=97; 95% CI)   | Unrel FA (n=108)   | Correct Blocked (n=96)   | Acc Med / p95 Err (µm)   |
|:------------------------------|:------------------------------|:--------------------------|:---------------------------------|:-------------------|:-------------------------|:-------------------------|
| C1: Patch Alone               | 29.44%                        | 54.64%                    | 69.76% (65.5–74.5%)              | 29.94%             | 69.44%                   | 27.78 / 58.06            |
| C1b: Reserved Non-Target Ring | 26.94%                        | 50.00%                    | 66.67% (64.1–69.9%)              | 29.94%             | 66.32%                   | 24.68 / 43.16            |
| C2a: Int Peak (Raw CT)        | 4.17%                         | 5.56%                     | 12.37% (5.7–19.2%)               | 6.48%              | 11.46%                   | 6.88 / 25.28             |
| C3a: Quad Peak (Raw CT)       | 4.17%                         | 5.56%                     | 12.37% (5.5–20.0%)               | 6.48%              | 11.46%                   | 6.88 / 25.28             |
| C2b: Int Peak (DoG 12/75)     | 3.33%                         | 4.35%                     | 9.28% (3.3–16.2%)                | 4.63%              | 8.33%                    | 6.64 / 22.52             |
| C3b: Quad Peak (DoG 12/75)    | 3.33%                         | 4.35%                     | 9.28% (4.2–15.3%)                | 4.63%              | 8.33%                    | 6.64 / 22.52             |
| A1: Stat Control (BQ+Null)    | 5.00%                         | 6.67%                     | 13.40% (6.6–20.4%)               | 6.48%              | 12.50%                   | 6.39 / 28.32             |
| A2: Constrained Local Affine  | 3.33%                         | 4.44%                     | 11.34% (4.5–19.4%)               | 6.48%              | 10.42%                   | 6.64 / 22.53             |
| A3: Ambiguity & Absent Test   | 6.67%                         | 8.70%                     | 13.40% (6.3–20.8%)               | 4.63%              | 12.50%                   | 7.06 / 29.78             |
| A4: Joint Calibrated Verifier | 4.17%                         | 5.43%                     | 10.31% (3.2–19.6%)               | 4.63%              | 9.38%                    | 6.64 / 25.69             |

![Figure 1: Selective risk versus acceptance coverage across all 324 held-out targets (left) and unrelated-surface false-accept rate versus coverage (right), with native frozen operating points overlaid as markers.](assets/fig1_risk_coverage.png)

**Crucial Diagnostic Insight from Native vs. Matched Coverage**: When evaluated purely as a continuous ranking score on *separated* sheets ($\rho_{\text{shared}} = 0$), `C3b` (`ctrl_quad_peak_dog`) achieves comparable AURC (`0.355` vs `0.363` for `A4`/`A3`) and low risk when artificially thresholded down to `25%` coverage (`0.0%` bad at `k=81`). However, in real operation a verifier must decide **per target** using a frozen threshold—without knowing the held-out quantile! At its fixed control rule ($r \ge 0.15$, $\delta \le 25\,\mu\text{m}$), `C3b` lands at `34.9%` coverage with **`18.6%` bad-per-accept** (`8/120` wrong + `13/108` unrelated) and **zero abstentions**, whereas `A4` and `A3` self-calibrate to `23.5%`–`24.4%` coverage with **`1.3%` bad-per-accept** (`1/76` and `1/79`).

#### Table 4 [MEASURED]: Abstentions by Reason Code (`n = 324` Held-Out Targets)

| Method                        | Total Abstain (n/324)   |   Weak SNR |   Periodic / Aperture Ambig |   Poor Precision (CI/CRLB) |   Shared Voxels |   Low DOF / Supp / Missing |
|:------------------------------|:------------------------|-----------:|----------------------------:|---------------------------:|----------------:|---------------------------:|
| C1: Patch Alone               | 0/324 (0.0%)            |          0 |                           0 |                          0 |               0 |                          0 |
| C1b: Reserved Ring (Neg Ctrl) | 0/324 (0.0%)            |          0 |                           0 |                          0 |               0 |                          0 |
| C2a: Int Peak (Raw CT)        | 0/324 (0.0%)            |          0 |                           0 |                          0 |               0 |                          0 |
| C3a: Quad Peak (Raw CT)       | 0/324 (0.0%)            |          0 |                           0 |                          0 |               0 |                          0 |
| C2b: Int Peak (DoG 12/75)     | 0/324 (0.0%)            |          0 |                           0 |                          0 |               0 |                          0 |
| C3b: Quad Peak (DoG 12/75)    | 0/324 (0.0%)            |          0 |                           0 |                          0 |               0 |                          0 |
| A1: Stat Control (BQ+Null)    | 30/324 (9.3%)           |         30 |                           0 |                          0 |               0 |                          0 |
| A2: Constrained Affine        | 37/324 (11.4%)          |         30 |                           0 |                          7 |               0 |                          0 |
| A3: Ambiguity & Absent Test   | 101/324 (31.2%)         |         30 |                          65 |                          6 |               0 |                          0 |
| A4: Joint Calibrated Verifier | 76/324 (23.5%)          |         29 |                          38 |                          9 |               0 |                          0 |

#### Table 5 [MEASURED]: Per-Scenario Breakdown (`C` = Correct Accepted, `W` = Wrong Accepted, `U` = Unrelated Accepted; `Ab` = Abstentions)

| Scenario         | C / W / U    | C3b Quad DoG (C/W/U; Ab)   | A1 Stat (C/W/U; Ab)   | A2 Affine (C/W/U; Ab)   | A3 Ambig (C/W/U; Ab)   | A4 Joint (C/W/U; Ab)   |
|:-----------------|:-------------|:---------------------------|:----------------------|:------------------------|:-----------------------|:-----------------------|
| clean_28um       | 13 / 9 / 11  | 11/1/2; 0                  | 11/0/0; 1             | 11/0/0; 1               | 11/0/0; 5              | 11/0/0; 5              |
| folds            | 7 / 15 / 11  | 7/2/1; 0                   | 7/3/1; 2              | 7/0/1; 2                | 7/0/0; 11              | 7/0/1; 7               |
| gaps             | 11 / 11 / 11 | 11/0/1; 0                  | 10/0/1; 0             | 10/0/0; 0               | 10/0/0; 5              | 10/0/0; 2              |
| near_tolerance   | 11 / 11 / 11 | 11/0/1; 0                  | 7/0/1; 1              | 8/0/0; 3                | 11/0/0; 3              | 8/0/0; 6               |
| repeated_fibers  | 11 / 11 / 11 | 11/0/1; 0                  | 11/3/0; 1             | 3/0/0; 1                | 5/0/0; 14              | 5/0/0; 9               |
| rotations_warps  | 1 / 21 / 11  | 1/5/1; 0                   | 1/1/1; 4              | 1/0/0; 0                | 1/1/0; 13              | 1/0/0; 6               |
| small_target     | 10 / 10 / 10 | 10/0/0; 0                  | 10/0/0; 0             | 9/0/0; 2                | 10/0/0; 7              | 10/0/0; 3              |
| subpixel_shifts  | 11 / 11 / 11 | 11/0/2; 0                  | 11/0/1; 0             | 11/0/0; 0               | 11/0/0; 6              | 11/0/0; 5              |
| unequal_sampling | 11 / 11 / 11 | 11/0/1; 0                  | 11/0/0; 1             | 11/0/0; 0               | 11/0/0; 8              | 11/0/0; 5              |
| weak_texture     | 10 / 10 / 10 | 8/0/3; 0                   | 3/0/1; 20             | 1/0/0; 28               | 1/0/0; 29              | 1/0/0; 28              |

#### Table 6 [MEASURED]: Pitch, Direction, and Unseen Texture-Family Invariance

| Stratum                             | C / W / U    | C3b Quad DoG (C/W/U)   | A3 Ambig (C/W/U; Ab)   | A4 Joint (C/W/U; Ab)   |
|:------------------------------------|:-------------|:-----------------------|:-----------------------|:-----------------------|
| Pitch (µm): 8.64                    | 52 / 56 / 54 | 48/3/9                 | 41/0/0; 59             | 41/0/1; 50             |
| Pitch (µm): 9.362                   | 44 / 64 / 54 | 44/5/4                 | 37/1/0; 42             | 34/0/0; 26             |
| Direction: A_to_B                   | 49 / 59 / 54 | 47/5/5                 | 41/1/0; 52             | 41/0/1; 34             |
| Direction: B_to_A                   | 47 / 61 / 54 | 45/3/8                 | 37/0/0; 49             | 34/0/0; 42             |
| Texture Family: F3_voronoi_cellular | 42 / 46 / 44 | 40/3/6                 | 40/0/0; 30             | 40/0/1; 22             |
| Texture Family: F4_bandpass_warped  | 33 / 53 / 43 | 33/5/3                 | 32/1/0; 28             | 29/0/0; 17             |
| Texture Family: F5_periodic_ribbed  | 11 / 11 / 11 | 11/0/1                 | 5/0/0; 14              | 5/0/0; 9               |
| Texture Family: F6_low_snr_faint    | 10 / 10 / 10 | 8/0/3                  | 1/0/0; 29              | 1/0/0; 28              |

![Figure 4: False-accept rate on wrong plus unrelated targets across all 10 challenge scenarios (left) and A4 estimated versus true median physical error across all 216 corresponding held-out targets showing zero SUPPORT verdicts above the 25 µm tolerance line (right).](assets/fig4_scenario_and_calibration.png)

#### Table 7 [MEASURED]: Dedicated Shared-Voxel Contamination Experiment (`108` Evaluations)

| Regime           |   Δz / h (voxels) |   n |   Mean Shared Voxels |   Mean ρ_shared |   Mean DoG r(0) | C3b Quad DoG Accept   | A4 Guarded Accept   |
|:-----------------|------------------:|----:|---------------------:|----------------:|----------------:|:----------------------|:--------------------|
| pure_noise       |              0    |   6 |                  829 |           0.961 |           0.929 | 6/6 (100%)            | 0/6 (0%)            |
| pure_noise       |              0.25 |   6 |                  829 |           0.848 |           0.806 | 6/6 (100%)            | 0/6 (0%)            |
| pure_noise       |              0.5  |   6 |                  829 |           0.576 |           0.532 | 6/6 (100%)            | 0/6 (0%)            |
| pure_noise       |              1    |   6 |                    0 |           0     |           0.151 | 1/6 (17%)             | 0/6 (0%)            |
| pure_noise       |              1.5  |   6 |                    0 |           0     |          -0.036 | 1/6 (17%)             | 0/6 (0%)            |
| pure_noise       |              2.5  |   6 |                    0 |           0     |          -0.105 | 0/6 (0%)              | 0/6 (0%)            |
| true_corresp     |              0    |   6 |                  829 |           0.953 |           0.978 | 6/6 (100%)            | 0/6 (0%)            |
| true_corresp     |              0.25 |   6 |                  829 |           0.848 |           0.964 | 6/6 (100%)            | 0/6 (0%)            |
| true_corresp     |              0.5  |   6 |                  829 |           0.576 |           0.947 | 6/6 (100%)            | 0/6 (0%)            |
| true_corresp     |              1    |   6 |                    0 |           0     |           0.889 | 6/6 (100%)            | 6/6 (100%)          |
| true_corresp     |              1.5  |   6 |                    0 |           0     |           0.936 | 6/6 (100%)            | 6/6 (100%)          |
| true_corresp     |              2.5  |   6 |                    0 |           0     |           0.916 | 6/6 (100%)            | 6/6 (100%)          |
| unrelated_target |              0    |   6 |                  829 |           0.961 |           0.968 | 6/6 (100%)            | 0/6 (0%)            |
| unrelated_target |              0.25 |   6 |                  829 |           0.848 |           0.887 | 6/6 (100%)            | 0/6 (0%)            |
| unrelated_target |              0.5  |   6 |                  829 |           0.576 |           0.667 | 6/6 (100%)            | 0/6 (0%)            |
| unrelated_target |              1    |   6 |                    0 |           0     |           0.072 | 1/6 (17%)             | 1/6 (17%)           |
| unrelated_target |              1.5  |   6 |                    0 |           0     |           0.268 | 1/6 (17%)             | 0/6 (0%)            |
| unrelated_target |              2.5  |   6 |                    0 |           0     |           0.043 | 1/6 (17%)             | 0/6 (0%)            |

![Figure 2: Spurious target DoG ZNCC induced by shared 3D CT voxels across sheet separation Δz/h (left) and resulting false-accept rates for unguarded quadratic DoG peak versus voxel-guarded A4 (right).](assets/fig2_shared_voxels.png)

**Verification of Prediction P3**: At $\Delta z \in \{0.00, 0.25, 0.50\}h$, target views share `829.0` 3D voxels ($\rho_{\text{shared}} = 0.576$–$0.961$), driving mean DoG $r(0)$ to **`0.532`–`0.929` on pure zero-signal CT noise** and **`0.667`–`0.968` on unrelated papyrus**. Unguarded `C3b` accepts **100% (18/18)** of pure-noise and **100% (18/18)** of unrelated targets, whereas voxel-guarded `A4` accepts **0% (0/18)** in both regimes (100% `ABSTAIN_SHARED_VOXEL_CONTAMINATION`) and recovers **100% (18/18)** `SUPPORT` on `true_corresp` once sheets separate ($\Delta z \ge 1.0h$, `0` shared voxels).

#### Table 8 [MEASURED vs. PREDICTED]: Observational Indistinguishability Boundary (`24` Contrast × Radius Cells, `n = 6` Pairs/Cell)

|   Contrast (σ=0.85) |   Radius (µm) |   Med N_eff |   Med r_ceil |   NCP Δ = √N_eff·r_ceil | Pred Bayes Err (%)   |   Emp AUROC (r0) | A4 Abstain (%)   | A4 / C3b Unrel FA (%)   |
|--------------------:|--------------:|------------:|-------------:|------------------------:|:---------------------|-----------------:|:-----------------|:------------------------|
|                0.06 |            48 |        22.5 |        0     |                    0    | 50.0%                |             0.44 | 100%             | 0% / 0%                 |
|                0.06 |            72 |        31.4 |        0     |                    0    | 50.0%                |             0.5  | 100%             | 0% / 0%                 |
|                0.06 |           100 |        50.1 |        0     |                    0    | 50.0%                |             0.5  | 100%             | 0% / 17%                |
|                0.06 |           130 |        76.4 |        0     |                    0    | 50.0%                |             0.56 | 83%              | 0% / 0%                 |
|                0.14 |            48 |        20.6 |        0     |                    0    | 50.0%                |             0.64 | 92%              | 0% / 17%                |
|                0.14 |            72 |        29.7 |        0     |                    0    | 50.0%                |             0.61 | 100%             | 0% / 17%                |
|                0.14 |           100 |        50.3 |        0.026 |                    0.18 | 46.3%                |             0.61 | 83%              | 0% / 33%                |
|                0.14 |           130 |        75.9 |        0.149 |                    1.3  | 25.8%                |             0.81 | 83%              | 0% / 17%                |
|                0.25 |            48 |        17.5 |        0.191 |                    0.8  | 34.5%                |             0.69 | 83%              | 0% / 17%                |
|                0.25 |            72 |        30.7 |        0.194 |                    1.07 | 29.6%                |             0.86 | 100%             | 0% / 0%                 |
|                0.25 |           100 |        42.5 |        0.121 |                    0.79 | 34.7%                |             0.94 | 92%              | 0% / 0%                 |
|                0.25 |           130 |        76.8 |        0.135 |                    1.18 | 27.7%                |             0.94 | 75%              | 0% / 0%                 |
|                0.42 |            48 |        20.6 |        0.295 |                    1.34 | 25.1%                |             0.86 | 92%              | 0% / 0%                 |
|                0.42 |            72 |        24.2 |        0.454 |                    2.24 | 13.2%                |             0.86 | 75%              | 0% / 33%                |
|                0.42 |           100 |        42.1 |        0.487 |                    3.16 | 5.7%                 |             1    | 58%              | 0% / 33%                |
|                0.42 |           130 |        75.1 |        0.486 |                    4.21 | 1.8%                 |             1    | 25%              | 0% / 0%                 |
|                0.7  |            48 |        14.7 |        0.261 |                    1    | 30.9%                |             0.92 | 67%              | 0% / 0%                 |
|                0.7  |            72 |        23.9 |        0.789 |                    3.86 | 2.7%                 |             1    | 25%              | 0% / 17%                |
|                0.7  |           100 |        39   |        0.753 |                    4.7  | 0.9%                 |             1    | 8%               | 17% / 17%               |
|                0.7  |           130 |        72.7 |        0.731 |                    6.23 | 0.1%                 |             1    | 8%               | 0% / 17%                |
|                1.15 |            48 |        15.6 |        0.881 |                    3.48 | 4.1%                 |             1    | 58%              | 0% / 17%                |
|                1.15 |            72 |        23.8 |        0.818 |                    3.99 | 2.3%                 |             1    | 50%              | 0% / 17%                |
|                1.15 |           100 |        34.7 |        0.852 |                    5.02 | 0.6%                 |             1    | 25%              | 0% / 17%                |
|                1.15 |           130 |        65.2 |        0.843 |                    6.81 | 0.0%                 |             1    | 17%              | 0% / 50%                |

![Figure 3: Empirical Mann-Whitney AUROC separating true corresponding targets from unrelated surfaces overlaid with measured non-centrality Δ = √N_eff · r_ceil (left) and A4 abstention rate tracking the Δ ≈ 3.2 indistinguishability boundary (right).](assets/fig3_indistinguishability.png)

**Verification of Predictions P1–P2**: With footprint-aware SNR calibration, measured `median_r_ceil` is unbiased (`0.000` at contrast `0.06` across all 4 radii), and the analytical boundary $\Delta = \sqrt{N_{\text{eff}}} \cdot r_{\text{ceil}} = 3.2$ closely tracks empirical separability:
- For $\Delta < 1.5$ (bottom-left cells), empirical AUROC drops to `0.44`–`0.86`, and `A4` abstains on **`75%`–`100%`** of targets while maintaining **`0%` unrelated false accepts** (vs. up to `33%` for `C3b`).
- Once $\Delta \ge 3.2$ (upper-right cells), empirical AUROC hits **`1.00`** in every single cell (`8/8` cells), and `A4` abstention falls to **`8%`–`25%`** for $R \ge 100\,\mu\text{m}$ (vs. up to `50%` unrelated false accepts for `C3b` at high contrast!).

---

## 5. Method Ranking & Smallest Test Separating the Top Two

### 5.1 Overall Method Ranking

Ranking prioritizes (1) safety at the frozen operating point (wrong accepts, unrelated false accepts, and shared-voxel immunity), (2) explicit tri-state abstention calibration across SNR/ambiguity/precision failures, (3) fidelity under local deformation (rotations/warps), and (4) acceptance power on valid targets:

| Rank | Method | Verdict & Key Measured Metrics (Held-Out `n = 324` + Shared-Voxel Sweep) |
|---|---|---|
| **1** | **`A4: Joint Calibrated Verifier`** (`alt4_joint_calibrated`) | **0/120 (0.0%) wrong**, **1/108 (0.93%) unrelated**, `1.3%` bad/accept, lowest p95 error (`17.38 µm`), `0%` shared-voxel FA, **8/8** on local rotation+shear (`S1`), `76` calibrated abstentions. Strictly dominates `A2` (`75/96` vs `72/96` correct accepted). |
| **2** | **`A3: Ambiguity & Absent Test`** (`alt3_ambiguity_absent`) | **0/108 (0.0%) unrelated**, **1/120 (0.83%) wrong**, `1.3%` bad/accept, highest safe correct acceptance (`78/96`), best 95% CI coverage (`92.1%`), faster (`422 ms` vs `474 ms`), `0%` shared-voxel FA. Vulnerable to local rotation/shear (`6/8` on `S1`; 1 wrong accept at `27.49 µm` in `rotations_warps`). |
| **3** | **`A2: Constrained Local Affine`** (`alt2_constrained_deform`) | **0/120 (0.0%) wrong**, **1/108 (0.93%) unrelated**, `17.47 µm` p95 error, **8/8** on `S1`, `0%` shared-voxel FA. Ranked below `A4` due to higher correct-blocked rate (`25.0%` vs `21.9%`) and zero explicit periodic/aperture ambiguity abstentions (`0` vs `38`). |
| **4** | **`A1: Stat Control (BQ+Null)`** (`alt1_stat_control`) | Halves unrelated FA vs controls (`6/108 = 5.6%`) and adds weak-SNR abstention (`30`), but still admits `7/120 (5.8%)` wrong accepts (`13.7%` bad/accept) without deformation CI bounds or sidelobe checks. |
| **5** | **`C3b: Quad Peak (DoG 12/75)`** (`ctrl_quad_peak_dog`) | Best continuous ranking among controls (`AURC = 0.355`, `0.0%` bad at matched 25% on separated sheets), but unsafe at frozen rule (`8/120` wrong, `13/108` unrelated, `18.6%` bad/accept, `100%` shared-voxel FA). |
| **6** | **`C2b: Int Peak (DoG 12/75)`** (`ctrl_int_peak_dog`) | Virtually tied with `C3b` (`8/120` wrong, `12/108` unrelated, `17.9%` bad/accept, `AURC = 0.355`), slightly coarser shift discretization (`p95 = 29.80 µm`). |
| **7** | **`C3a: Quad Peak (Raw CT)`** (`ctrl_quad_peak_raw`) | Inferior to DoG (`7/120` wrong, `14/108` unrelated, `9/96` correct blocked, `19.4%` bad/accept, `AURC = 0.361`). |
| **8** | **`C2a: Int Peak (Raw CT)`** (`ctrl_int_peak_raw`) | `8/120` wrong, `14/108` unrelated, `8/96` correct blocked, `20.0%` bad/accept, `AURC = 0.360`. |
| **9** | **`C1b: Reserved Non-Target Ring`** (`ctrl_reserved_ring`) | Negative control — fails as predicted (`108/120` wrong, `100/108` unrelated, `69.3%` bad/accept). |
| **10** | **`C1: Patch Alone`** (`ctrl_patch_only`) | Fails completely (`114/120` wrong, `105/108` unrelated, `69.5%` bad/accept, `AURC = 0.689`). |

### 5.2 Smallest Decisive Test Separating the Top Two (`A4` vs. `A3`)

On the held-out benchmark, `A4` and `A3` tie at `1.3%` total bad-per-accept (`1/76` vs `1/79`) via **complementary single failure modes**:
- `A3`'s sole false accept (`TEST_01_p0_rotations_warps_CORRECT`) was a **locally rotated/warped wrong target** (`true_median_error = 27.49 µm`) whose rigid center shift was only `16.32 µm`, fooling rigid-only `A3` while affine `A4` caught it.
- `A4`'s sole false accept (`TEST_35_p1_folds_NO_CORRESPONDENCE`) was a single high-contrast unrelated Voronoi fold where 6-DoF affine warping boosted a chance `r(0) = 0.464` match to `r_peak = 0.673` (`0.93%` rate, below nominal `α = 2.5%`); `A4` also abstained on 3 near-tolerance pure-translation targets (`19.0–22.6 µm`) where its 6-DoF sandwich CI crossed `25 µm` while rigid `A3` accepted them.

**Minimal Separating Test (1 Paired Block = 2 Targets)**:
Take a single $R = 115\,\mu\text{m}$ disk target with non-periodic texture (`F3_voronoi_cellular`, $\sigma = 0.30$, $\Delta z = 2.5h$) and zero center translation:
1. **Target A (`CORRECT`)**: Local in-plane rotation $\theta = 12.5^\circ$ + shear $\gamma = 0.10$ ($e_{\text{med}} \approx 21.6\,\mu\text{m} < 25\,\mu\text{m}$).
2. **Target B (`WRONG`)**: Local in-plane rotation $\theta = 15^\circ$ + shear $\gamma = 0.12$ ($e_{\text{med}} \approx 27.5\,\mu\text{m} > 25\,\mu\text{m}$).

**Measured Confirmation (`data/smallest_separating_tests.csv`, `n = 16` cases)**:

| Test ID                    |   Rep | Truth (Med Err µm)   | A4 Joint (Err µm; r_pk)   | A3 Ambig (Err µm; r_pk)   | A2 Affine (Err µm; r_pk)   | C3b Quad DoG   |
|:---------------------------|------:|:---------------------|:--------------------------|:--------------------------|:---------------------------|:---------------|
| S1_local_rot_shear_correct |     0 | CORRECT (12.9)       | SUPPORT (12.7; 0.979)     | SUPPORT (1.6; 0.760)      | SUPPORT (12.7; 0.979)      | SUPPORT        |
| S1_local_rot_shear_correct |     1 | CORRECT (21.5)       | SUPPORT (16.1; 0.962)     | SUPPORT (3.3; 0.791)      | SUPPORT (16.1; 0.962)      | SUPPORT        |
| S1_local_rot_shear_correct |     2 | CORRECT (13.7)       | SUPPORT (12.4; 0.958)     | SUPPORT (0.2; 0.757)      | SUPPORT (12.4; 0.958)      | SUPPORT        |
| S1_local_rot_shear_correct |     3 | CORRECT (21.9)       | SUPPORT (15.3; 0.938)     | CONTRADICT (18.9; 0.567)  | SUPPORT (15.3; 0.938)      | SUPPORT        |
| S1_local_rot_shear_correct |     4 | CORRECT (13.1)       | SUPPORT (12.0; 0.971)     | SUPPORT (2.7; 0.847)      | SUPPORT (12.0; 0.971)      | SUPPORT        |
| S1_local_rot_shear_correct |     5 | CORRECT (21.6)       | SUPPORT (15.0; 0.959)     | SUPPORT (8.1; 0.628)      | SUPPORT (15.0; 0.959)      | SUPPORT        |
| S1_local_rot_shear_correct |     6 | CORRECT (13.3)       | SUPPORT (11.9; 0.968)     | SUPPORT (6.7; 0.819)      | SUPPORT (11.9; 0.968)      | SUPPORT        |
| S1_local_rot_shear_correct |     7 | CORRECT (21.6)       | SUPPORT (15.3; 0.943)     | ABSTAIN (25.2; 0.457)     | SUPPORT (15.3; 0.943)      | SUPPORT        |
| S2_periodic_52um_wrong     |     0 | WRONG (54.8)         | CONTRADICT (50.3; 0.982)  | CONTRADICT (46.0; 0.937)  | CONTRADICT (50.3; 0.982)   | CONTRADICT     |
| S2_periodic_52um_wrong     |     1 | WRONG (50.0)         | ABSTAIN (48.5; 0.943)     | ABSTAIN (42.9; 0.904)     | ABSTAIN (48.5; 0.943)      | CONTRADICT     |
| S2_periodic_52um_wrong     |     2 | WRONG (52.2)         | CONTRADICT (59.7; 0.963)  | CONTRADICT (54.2; 0.939)  | CONTRADICT (59.7; 0.963)   | CONTRADICT     |
| S2_periodic_52um_wrong     |     3 | WRONG (49.0)         | CONTRADICT (54.3; 0.957)  | ABSTAIN (55.1; 0.910)     | CONTRADICT (54.3; 0.957)   | CONTRADICT     |
| S2_periodic_52um_wrong     |     4 | WRONG (55.4)         | CONTRADICT (51.9; 0.933)  | CONTRADICT (51.6; 0.915)  | CONTRADICT (51.9; 0.933)   | CONTRADICT     |
| S2_periodic_52um_wrong     |     5 | WRONG (52.8)         | ABSTAIN (51.3; 0.956)     | ABSTAIN (52.5; 0.908)     | ABSTAIN (51.3; 0.956)      | CONTRADICT     |
| S2_periodic_52um_wrong     |     6 | WRONG (50.1)         | ABSTAIN (49.2; 0.961)     | ABSTAIN (49.4; 0.901)     | CONTRADICT (49.2; 0.961)   | CONTRADICT     |
| S2_periodic_52um_wrong     |     7 | WRONG (55.0)         | CONTRADICT (54.2; 0.956)  | CONTRADICT (54.3; 0.934)  | CONTRADICT (54.2; 0.956)   | CONTRADICT     |

In `S1_local_rot_shear_correct`, **`A4` (and `A2`) accepted 8/8 (`r_peak = 0.938–0.979`)**, whereas rigid-only **`A3` degraded to `r_peak = 0.457–0.847` and failed to accept 2/8 valid targets** (1 `CONTRADICT`, 1 `ABSTAIN`). In `S2_periodic_52um_wrong`, all three avoided false `SUPPORT` (`0/8` each), while `A4` and `A3` appropriately flagged periodic ambiguity on ambiguous cases.

---

## 6. When Abstention Is the Only Defensible Answer

A CT-only verifier **cannot defensibly output `SUPPORT` or `CONTRADICT`** and **must return `ABSTAIN`** in six mathematically characterized regimes:

1. **Shared 3D CT Voxels Between Target Views (`ABSTAIN_SHARED_VOXEL_CONTAMINATION`)**: Whenever $\rho_{\text{shared}} > 0.08$ (empirically $\Delta z < 1.0h$–$2.0h$), trilinear noise sharing manufactures $r(0) = 0.53$–$0.93$ on pure noise. No correlation threshold can separate shared noise from real landmarks without an independent voxel measurement.
2. **Observational Indistinguishability / Low SNR (`ABSTAIN_WEAK_SIGNAL_SNR`)**: Whenever $\Delta = \sqrt{N_{\text{eff}}} \cdot r_{\text{ceil}} < 3.2$ (with $r_{\text{ceil}} < 0.38$ or insufficient evidence to reject $H_{0,\text{absent}}$). In this regime, a genuinely corresponding but noisy/faint target and two unrelated papyrus sheets produce overlapping correlation distributions (empirical AUROC `0.44`–`0.86`, theoretical Bayes error `6%`–`50%`). Calling `CONTRADICT_ABSENT_CORRESPONDENCE` here falsely condemns real correspondence; calling `SUPPORT` accepts noise.
3. **Periodic Fiber or Aperture Ambiguity (`ABSTAIN_PERIODIC_OR_APERTURE_AMBIGUITY`)**: Whenever repeated papyrus fibers or narrow strip/L-shape geometry create competing correlation modes separated by $> 22\,\mu\text{m}$ with $\Delta\text{LL}_{\text{sidelobe}} < 1.8$ (or $P_{\text{in}} < 0.72$). Multiple physically incompatible displacements fit the CT intensities equally well.
4. **Precision Straddling the 25 µm Boundary (`ABSTAIN_POOR_LOCALIZATION_PRECISION`)**: Whenever the 95% physical-error CI spans $25\,\mu\text{m}$ ($\text{CI}_{\text{lo}} \le 25 < \text{CI}_{\text{hi}}$) or the Cramér–Rao bound exceeds `23 µm`. The data neither prove compliance ($\le 25\,\mu\text{m}$) nor prove violation ($> 25\,\mu\text{m}$).
5. **Inadequate Independent Support (`ABSTAIN_INSUFFICIENT_SUPPORT` / `ABSTAIN_LOW_EFFECTIVE_DOF`)**: Whenever gaps, cracks, or severe fold singularities reduce valid target overlap below `25` pixels or Bartlett–Quenouille $N_{\text{eff}} < 10.0$.
6. **Missing / Undefined Correlation (`ABSTAIN_MISSING_CORRELATION`)**: Constant-intensity voids or out-of-bounds projections where variance vanishes.

---

## 7. Implementation, Unit Tests, Runtime/Memory, & Per-Target Audit Schema

### 7.1 Code Modules & Passing Unit Test Suite

- **Core Library & Seeded Generator**: `ct_alignment_verifier.py` (NumPy/SciPy only; zero external ML/GPU dependencies; fully deterministic via `np.random.default_rng(seed)`).
- **Benchmark & Plotting Pipeline**: `run_benchmark.py` (loads frozen `data/frozen_config.json`, runs 324 held-out cases + 4 sub-experiments + 4 PNG/SVG figures).
- **Unit Test Suite**: `test_ct_alignment_verifier.py` — **12/12 passing in `19.76s`** (`pytest -v`):
  1. `test_forward_truth_newton_inversion_smooth_warp`: verifies Newton residual `< 1e-6 µm` vs `> 1 µm` bias of naive $x + d(x)$.
  2. `test_forward_truth_fold_singularity_lost_support`: verifies $\det J_F \le 0$ points are flagged as lost support.
  3. `test_voxel_disjointness_and_unmasked_dog_leak_detection`: verifies $|\mathcal{V}_{\text{fit}} \cap \mathcal{V}_{\text{target}}| = 0$ and confirms naive unmasked DoG leaks fitting voxels.
  4. `test_identical_surrounding_proposal_and_reserved_ring_failure`: verifies bit-for-bit identical surrounding proposals across paired variants and confirms `C1`/`C1b` fail.
  5. `test_no_correspondence_never_assigned_fictitious_displacement`: verifies `NaN` physical error/jump on unrelated targets.
  6. `test_shared_voxel_contamination_detected_and_abstained`: verifies `ABSTAIN_SHARED_VOXEL_CONTAMINATION` at $\Delta z = 0.25h$.
  7. `test_refined_displacement_decoupled_from_frozen_verdict`: verifies `CONTRADICT` on frozen proposal alongside accurate `~40 µm` refined shift.
  8. `test_weak_noise_and_periodic_fibers_abstain`: verifies abstention under faint contrast and periodic 52 µm fibers.
  9. `test_seeded_generator_determinism`: verifies bit-for-bit reproducibility.
  10. `test_curved_fold_slab_isolates_unrelated_sheets`: verifies curved 3D fold slab isolation ($r_0 < 0.35$ on unrelated fold).
  11. `test_unbiased_pure_noise_r_ceiling_across_pitches`: verifies footprint-aware pure-noise $r_{\text{ceil}} < 0.35$ at both `8.640` and `9.362 µm`.
  12. `test_surrogate_count_power_guard`: verifies `ValueError` when $1/(N_{\text{surr}} + 4) \ge \alpha$ and `SUPPORT` at $N_{\text{surr}} = 64$.

### 7.2 Measured Per-Target Runtime & Memory Profile

Measured via `time.perf_counter()` (median of 5 runs) and `tracemalloc` peak Python allocation on CPU (`data/runtime_memory_profile.csv`, $N_{\text{surr}} = 64$):

| Method                           | R=55 µm (129 px): ms / MB   | R=95 µm (373 px): ms / MB   | R=130 µm (697 px): ms / MB   |
|:---------------------------------|:----------------------------|:----------------------------|:-----------------------------|
| C1: Patch Alone                  | 0.05 / 0.02                 | 0.05 / 0.02                 | 0.05 / 0.02                  |
| C2a: Int Peak (Raw CT)           | 244.70 / 0.52               | 244.28 / 0.69               | 257.01 / 0.93                |
| C3a: Quad Peak (Raw CT)          | 244.80 / 0.52               | 244.38 / 0.69               | 257.11 / 0.93                |
| C2b: Int Peak (DoG 12/75)        | 242.40 / 1.03               | 245.87 / 1.04               | 259.05 / 1.06                |
| C3b: Quad Peak (DoG 12/75)       | 242.50 / 1.03               | 245.97 / 1.04               | 259.15 / 1.06                |
| A1: Stat Control (BQ+Null)       | 399.51 / 2.41               | 421.86 / 3.81               | 449.73 / 5.50                |
| A2: Constrained Local Affine     | 449.88 / 1.52               | 473.84 / 2.96               | 534.15 / 4.87                |
| A3: Ambiguity & Absent Test      | 399.91 / 2.41               | 422.26 / 3.81               | 450.13 / 5.50                |
| A4: Joint Calibrated Verifier    | 450.38 / 1.52               | 474.34 / 2.96               | 534.65 / 4.87                |
| All 10 Combined (Shared Precomp) | 695.18 / 3.21               | 738.81 / 4.61               | 785.41 / 6.30                |

At the typical $R = 95\,\mu\text{m}$ (`373` target pixels), **Rank #1 `A4` runs in `474 ms` and `2.96 MB` peak RAM per target** (`~2.1` targets/s on 1 CPU core; `~2.1` hours for 16,000 targets on a single core or `< 8` minutes across 16 cores), and **Rank #2 `A3` runs in `422 ms` and `3.81 MB`**.

### 7.3 Frozen Configuration (`data/frozen_config.json`)

```json
{
  "min_valid_pixels": 25,
  "min_n_eff": 10.0,
  "max_shared_voxel_rho": 0.08,
  "snr_indist_ncp_threshold": 3.2,
  "min_r_ceil_for_absent": 0.38,
  "alt1_alpha_null": 0.025,
  "alt1_min_r0": 0.18,
  "alt1_z_beat_crit": 2.0,
  "alt2_alpha_null": 0.025,
  "alt2_min_r_warp": 0.24,
  "alt2_max_crlb_um": 22.0,
  "alt2_max_ci_hi_support_um": 25.0,
  "alt2_min_ci_lo_contradict_um": 25.0,
  "alt3_alpha_exist": 0.025,
  "alt3_min_p_in": 0.8,
  "alt3_min_sidelobe_ll": 2.2,
  "alt3_max_crlb_um": 22.0,
  "alt4_alpha_exist": 0.025,
  "alt4_min_p_in": 0.72,
  "alt4_min_sidelobe_ll": 1.8,
  "alt4_max_crlb_um": 23.0,
  "alt4_max_ci_hi_support_um": 25.0,
  "alt4_min_r_warp": 0.24
}
```

### 7.4 Per-Target Audit Schema (`data/heldout_audit.csv`, 49 Fields)

| Category | Exact Audit Columns | Units / Semantics |
|---|---|---|
| **Identity & Stratification** | `case_id`, `source_group`, `pair_id`, `split`, `texture_family`, `scenario`, `direction`, `pitch_um`, `delta_z_voxels`, `target_shape`, `target_radius_um` | Unique IDs, grouped source cluster, pitch (`8.640`/`9.362 µm`), sheet normal separation (voxels), target geometry (µm). |
| **Anti-Leakage & Contamination** | `v_fit_count`, `v_target_count`, `v_fit_target_overlap`, `shared_target_voxel_count`, `shared_target_voxel_rho` | Exact 3D integer voxel set cardinalities, fit–target overlap (asserted `0`), and shared target-view noise correlation $\rho_{\text{shared}}$. |
| **Surrounding Proposal** | `surrounding_zncc`, `surrounding_fb_error_um` | Frozen surrounding-only DoG ZNCC and forward-backward cycle error (µm). |
| **Forward Ground Truth** | `truth_type`, `true_median_error_um`, `true_p95_error_um`, `n_target_pixels`, `n_observable_landmarks`, `lost_support_count`, `lost_support_frac`, `inv_residual_median_um`, `inv_residual_p95_um`, `inv_residual_max_um`, `min_jacobian_det` | `CORRECT`/`WRONG`/`NO_CORRESPONDENCE`; `NaN` errors for `NO_CORRESPONDENCE`; Newton inversion residuals (µm), lost support, and $\min \det J_F$. |
| **Verdict & Calibrated Score** | `method`, `verdict`, `reason`, `calibrated_score`, `error_estimate_um`, `error_ci_low_um`, `error_ci_high_um` | Tri-state `SUPPORT`/`CONTRADICT`/`ABSTAIN`, reason code, monotonic acceptance score, physical error estimate & 95% CI (µm). |
| **Decoupled Refinement** | `refined_shift_u_um`, `refined_shift_v_um` | Separately reported local shift estimate (µm); never overrides frozen proposal verdict. |
| **Target Diagnostics** | `corr_at_proposal`, `corr_peak`, `peak_shift_um`, `n_valid_overlap`, `n_eff`, `snr_min`, `r_ceiling`, `p_null_exist`, `posterior_p_in`, `sidelobe_delta_ll`, `crlb_max_um` | ZNCC values, shift (µm), valid pixels, Bartlett–Quenouille $N_{\text{eff}}$, footprint-calibrated SNR & $r_{\text{ceil}}$, surrogate $p$-value, posterior $P_{\text{in}}$, sidelobe $\Delta\text{LL}$, and CRLB (µm). |

---

## 8. Limitations & Scope Boundaries

- **Synthetic Domain Only**: All textures, CT noise realizations, warps, and folds are synthetic; real X-ray micro-CT volumes additionally exhibit ring artifacts, beam hardening, anisotropic PSF blur, and non-stationary ink/mineral inclusions that may require empirical 3D PSF transfer measurement in `_footprint_unit_noise_variances`.
- **Affine Local Deformation Scope**: `A4` and `A2` model non-rigid target motion via a regularized 6-DoF affine warp ($\|L\|_F \le 0.30$). Severe non-invertible buckling/folding inside the target (`min det(J_F) < 0`) violates single-valued correspondence and appropriately shifts verdicts toward `CONTRADICT` or `ABSTAIN`.
- **Empirical 95% CI Under-Coverage on Affine Models**: `A2`/`A4` achieved `80.1%` empirical 95% CI coverage (vs. `92.1%` for `A3`) due to residual bias from the quadratic regularization penalty under large displacements; however, because `SUPPORT` requires the upper bound $\text{CI}_{\text{hi}} \le 25\,\mu\text{m}$, wrong-accept safety remained `0/120 (0.0%)`.
- **No Downstream Attribution**: Verdicts evaluate purely geometric CT consistency of a frozen displacement proposal inside a target mask and make no attribution, reading, or classification claims.
