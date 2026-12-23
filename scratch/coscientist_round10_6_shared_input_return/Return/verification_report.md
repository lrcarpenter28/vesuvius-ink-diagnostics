# Single-CT Local Correspondence Verification Under Shared Voxels, Partial-Volume Mixing, and Correlated Noise

**Study Artifact Directory:** `ct_shared_input_verification/`  
**Frozen Design & Calibration SHA-256:** `aeb9e02154c666c6ddd9c8d1b0996cfaa2257aa0c492cdd5c304b4689ce59706`  
**Verification Scope:** Pure synthetic simulation study (zero private data, zero oracle inputs at inference, zero training, zero paid compute).

---

## Executive Verdict

**Can a single CT volume verify local correspondence despite shared voxel inputs, partial-volume mixing, and correlated reconstruction noise?**

- **Conditional Answer:** **Only when usable uncoupled evidence survives—either via naturally separated sub-regions of the curved grids or via validated outward depth contrast inside extended thick layers.** When two thin sheets lie within the shared interpolation, point-spread-function (PSF), or correlated-noise footprint everywhere across the mask (`ZeroUnique_Thin`, $d \in [0.25, 0.50]$ voxels), zero-lag correspondence is **information-theoretically unidentifiable from one scan** (Theorem 1: exact total variation $\text{TV}=0$, $D_{\text{KL}}=0$), and any statistically sound verifier **must abstain**.
- **Measured Single-Scan Performance (24 Fresh Held-Out Independent Sources, `common_corr`, $N=192$ instances/method):**
  - **`M3_IndepContrast` (Outward Independent Contrast)** achieved the strongest overall single-scan safety and retention profile: **`0.000` (0/48)** false support on unrelated targets, **`0.000` (0/48)** false support on wrong proposals, **`0.000` (0/48)** false support on noise-only volumes, **`0.000` (0/144)** false contradiction, **`1.000` (24/24)** true retention on usable-unique-support worlds, **`0.667` (32/48)** overall true retention (uniquely rescuing **`8/8`** `ZeroUnique_ThickSlab` true cases and **`8/8`** wrong contradictions), **`0.604` (29/48)** overall wrong-proposal contradiction, and **`0.967`** (59/61) displacement CI coverage on decided cases.
  - **`M2_CondNull` (Conditional Null Preserving Common Input)** eliminated unrelated false support (**`0.000`, 0/48**) and retained **`1.000` (24/24)** usable-unique-support true cases with the fastest active runtime (**`4.711 s`** mean), while exhibiting higher contradiction sensitivity than `M3` on `PartialOverlap_Curved` (**`5/8`** vs. **`1/8`**) and `Folds_And_Gaps` (**`7/8`** vs. **`5/8`**), at the cost of abstaining on `ZeroUnique_ThickSlab` (**`0/8`** true retention), `0.042` (2/48) wrong false support, and `0.014` (2/144) false contradiction.
  - **`M1_Exclusion` (Conservative One-Sided Shared-Voxel Exclusion)** failed on `NearAdjacent_Coupled` ($d \in [1.25, 1.65]$ voxels) even after removing 100% of shared raw voxels, producing **`3/4` (75%)** unrelated false support and **`3/4` (75%)** wrong false support in `mixed` clean signal (`0.062` overall across `common_corr`), and identically **`3/24` (`0.125`)** unrelated false support under `indep_ctrl × mixed`—proving empirically that optical PSF mixing alone breaks raw voxel exclusion.
  - **`M4_AlwaysAbstain`** achieved `0.000` false support and `0.000` false contradiction with `1.000` abstention (`0.002 s` mean runtime), defining the zero-risk floor.
- **Reproduced Counterexample:** On the flat synthetic control (`0.25`-voxel logistic transition, `±0.125`-voxel trilinear sampling from a half-index interface; exact analytical white-noise overlap $\rho_{\text{vox}} = 15/17 \approx 0.8824$), naive phase-randomized rigid (`M0_Rigid`) and affine (`M0_Affine`) verifiers falsely supported identity in **`8/8`** trials both with independent noise (mean $r = 0.905$ LogisticSlab, $0.909$ ThinSheet) and noiseless (mean $r = 0.943$ LogisticSlab, $0.938$ ThinSheet). All four disciplined methods (`M1`, `M2`, `M3`, `M4`) produced **`0/8`** false support (`8/8 ABSTAIN`).

---

## 1. Observation Model, Identifiability Bounds, and Nuisance Inventory

### 1.1 Generative Observation Model

Consider two curved 2D manifolds $\mathcal{S}_A, \mathcal{S}_B \subset \mathbb{R}^3$ sampled on discrete $H \times W$ grids ($32 \times 32$ in our benchmark) at physical in-plane pitch $p \in \{8.640, 9.362\}\,\mu\text{m}$ with known voxel coordinates $\mathbf{c}_A(u,v), \mathbf{c}_B(u,v) \in \mathbb{R}^3$, validity masks $M_A, M_B \in \{0,1\}^{H \times W}$, and a frozen displacement proposal $\hat{\tau}$ derived from disjoint surrounding tissue. Let $X_A, X_B \in \mathbb{R}^{H \times W}$ denote two zero-mean latent sheet textures (with spatial covariance $\Sigma_X$) and let $\mathcal{T}_{\tau^*}$ be the true lateral correspondence warp between $A$ and $B$ (undefined for unrelated tissue).

In a single reconstructed 3D CT volume $V \in \mathbb{R}^{N_z \times N_y \times N_x}$, the continuous physical attenuation field undergoes partial-volume mixing across depth and 3D imaging PSF blur $H_{\text{PSF}}$, plus correlated 3D reconstruction noise $\eta$:

$$
V = H_{\text{PSF}}\!\left(\Phi_A(\mathbf{r})\, X_A + \Phi_B(\mathbf{r})\, (\mathcal{T}_{\tau^*} X_B)\right) + \eta, \qquad \eta \sim \mathcal{N}(0, \Sigma_\eta),
$$

where $\Phi_A(\mathbf{r}), \Phi_B(\mathbf{r}) \ge 0$ are the depth profiles of the two sheets (either localized thin Gaussian sheets of width $\sigma_{\text{sheet}}$, or extended thick slabs meeting across a logistic transition $\Phi_B(z) = \sigma((z - z_0)/w_{\text{mix}})$, $\Phi_A = 1 - \Phi_B$ with $w_{\text{mix}} = 0.25$ voxels). The observed 2D grid samples are formed via known sparse linear trilinear interpolation matrices $W_A, W_B \in \mathbb{R}^{(HW) \times (N_z N_y N_x)}$:

$$
Y_A = W_A \operatorname{vec}(V)\big|_{M_A}, \qquad Y_B = W_B \operatorname{vec}(V)\big|_{M_B},
$$

with masked entries strictly preserved as missing (`NaN`). Letting $K_A = W_A H_{\text{PSF}} \Phi_A$, $L_{AB} = W_A H_{\text{PSF}} \Phi_B$, $K_B = W_B H_{\text{PSF}} \Phi_B$, and $L_{BA} = W_B H_{\text{PSF}} \Phi_A$, the observed vector pair $(Y_A, Y_B)$ satisfies:

$$
\begin{pmatrix} Y_A \\ Y_B \end{pmatrix} =
\begin{pmatrix} K_A & L_{AB} \\ L_{BA} & K_B \end{pmatrix}
\begin{pmatrix} X_A \\ \mathcal{T}_{\tau^*} X_B \end{pmatrix} +
\begin{pmatrix} W_A \\ W_B \end{pmatrix} \eta.
$$

Thus three distinct physical mechanisms induce non-zero correlation between $Y_A$ and $Y_B$ even when $X_A \perp X_B$:
1. **Shared voxel interpolation ($W_A W_B^\top \neq 0$):** direct algebraic reuse of identical 3D voxels.
2. **Optical partial-volume / PSF cross-talk ($L_{AB}, L_{BA} \neq 0$):** continuous physical mixing across depth, persisting even when $W_A$ and $W_B$ touch **disjoint** 3D voxels ($W_A W_B^\top = 0$).
3. **Correlated 3D reconstruction noise ($W_A \Sigma_\eta W_B^\top \neq 0$):** filtered back-projection / iterative reconstruction noise correlation spanning radius $\lambda_\eta > 1$ voxel, also persisting across disjoint voxels.

### 1.2 Theorem 1 (Exact Observational Equivalence — Two Indistinguishable Worlds)

**Theorem 1.** *Let $X_A, X_B \sim \mathcal{N}(0, \Sigma_X)$ be stationary Gaussian textures observed on two adjacent slices (or flat grids with symmetric geometry) of a single CT volume $V = (V_1, V_2)^\top$ with additive Gaussian noise $\eta \sim \mathcal{N}(0, \Sigma_\eta)$ independent of $(X_A, X_B)$. Consider two distinct worlds:*
- ***World $\mathcal{W}_1$ (Unmixed, Truly Corresponding):*** *No cross-sheet mixing ($M_1 = I_2$), and true texture correlation $\operatorname{Cov}(X_A, X_B) = \rho \Sigma_X$ with $\rho \in (0, 1)$.*
- ***World $\mathcal{W}_2$ (Mixed, Unrelated Independent Textures):*** *Strictly independent textures ($X_A \perp X_B$, $\operatorname{Cov}(X_A, X_B) = 0$) mixed across depth by the symmetric mixing matrix*
$$
M_2(\theta) = \begin{pmatrix} \cos\theta & \sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}, \qquad \theta = \frac{1}{2}\arcsin(\rho).
$$

*Then the joint distribution of the entire observed CT volume $V$ is **identically equal** in $\mathcal{W}_1$ and $\mathcal{W}_2$:*
$$
P_{\mathcal{W}_1}(V) \equiv P_{\mathcal{W}_2}(V), \qquad \operatorname{TV}(P_{\mathcal{W}_1}, P_{\mathcal{W}_2}) = 0, \qquad D_{\text{KL}}(P_{\mathcal{W}_1} \,\|\, P_{\mathcal{W}_2}) = 0.
$$

*Proof.* Under $\mathcal{W}_1$, the clean 2-slice covariance is
$$
\Sigma_{\text{clean}}^{(1)} = \begin{pmatrix} 1 & \rho \\ \rho & 1 \end{pmatrix} \otimes \Sigma_X.
$$
Under $\mathcal{W}_2$, since $X_A \perp X_B$, the clean 2-slice covariance is
$$
\Sigma_{\text{clean}}^{(2)} = \left(M_2(\theta) M_2(\theta)^\top\right) \otimes \Sigma_X = \begin{pmatrix} \cos^2\theta + \sin^2\theta & 2\sin\theta\cos\theta \\ 2\sin\theta\cos\theta & \cos^2\theta + \sin^2\theta \end{pmatrix} \otimes \Sigma_X = \begin{pmatrix} 1 & \sin(2\theta) \\ \sin(2\theta) & 1 \end{pmatrix} \otimes \Sigma_X.
$$
Setting $\theta = \frac{1}{2}\arcsin(\rho)$ gives $\sin(2\theta) = \rho$, hence $\Sigma_{\text{clean}}^{(1)} = \Sigma_{\text{clean}}^{(2)}$. Adding the identical noise covariance $\Sigma_\eta$ yields $\Sigma_V^{(1)} = \Sigma_V^{(2)}$. Since both distributions are zero-mean multivariate Gaussian with identical covariance matrices, $P_{\mathcal{W}_1}(V) \equiv P_{\mathcal{W}_2}(V)$ identically for every sample size and every possible downstream filter, mask, or search algorithm. $\blacksquare$

*Numerical Verification:* Implemented and verified to machine precision (`atol = 1e-13`) in unit test `test_theorem1_exact_observational_equivalence` (`scripts/test_ct_verification.py`).

### 1.3 Theorem 2 (Single-Scan Identifiability Bound and Closed-Form Counterexample)

**Theorem 2.** *Suppose two grid pixels at normal 3D separation $d$ voxels are sampled by trilinear interpolation through a PSF of normal width $\sigma_{\text{PSF}}$ and isotropic noise autocorrelation $C_\eta(d) = \exp(-d^2 / (2\lambda_\eta^2))$. Under the unrelated null ($X_A \perp X_B$), the zero-lag nuisance correlation ceiling is bounded below by the envelope of the three physical coupling mechanisms:*

$$
\rho_{\text{nuis}}(d) = \max\!\left(\rho_{\text{trilin}}(d),\; \rho_{\text{PSF}}(d),\; \rho_{\text{noise}}(d)\right),
$$

*where:*
1. ***Shared Trilinear Voxel Overlap (Symmetric Half-Index Interface):*** *For $d \in [0, 1]$ voxels sampled at $k + \frac{1}{2} \mp \frac{d}{2}$, the weights on slices $(k, k+1)$ are $(\frac{1+d}{2}, \frac{1-d}{2})$ and $(\frac{1-d}{2}, \frac{1+d}{2})$, giving exact white-noise correlation:*
$$
\rho_{\text{trilin}}(d) = \frac{2\left(\frac{1+d}{2}\right)\left(\frac{1-d}{2}\right)}{\left(\frac{1+d}{2}\right)^2 + \left(\frac{1-d}{2}\right)^2} = \frac{1 - d^2}{1 + d^2} \quad (0 \le d \le 1), \qquad \rho_{\text{trilin}}(d) = 0 \quad (d \ge 1).
$$
*At the prompt's counterexample separation $d = 0.25$ voxels ($\pm 0.125$ from a half-index interface), this yields the exact rational correlation $\rho_{\text{trilin}}(0.25) = \frac{1 - 1/16}{1 + 1/16} = \frac{15}{17} \approx 0.882353$—verified numerically in `test_exact_dog_operator_and_footprint_gram`.*
2. ***PSF Mixing Ceiling:*** *$\rho_{\text{PSF}}(d) = \exp\!\left(-d^2 / (4\sigma_{\text{PSF}}^2)\right)$ for Gaussian blur $\sigma_{\text{PSF}}$.*
3. ***Correlated Noise Ceiling:*** *$\rho_{\text{noise}}(d) = C_\eta(d) \approx \exp\!\left(-d^2 / (2\lambda_\eta^2)\right)$.*

*Consequently, for any single-scan test targeting zero-lag correspondence without validated outward depth samples, if every surviving center $(u,v) \in M_A \cap M_B$ satisfies $\rho_{\text{nuis}}(d(u,v)) \ge \rho_{\text{obs}}$, zero-lag correspondence cannot be separated from unrelated tissue at any sample size; the minimax power over the composite null $\mathcal{H}_0 = \{\text{unrelated with nuisance } \le \rho_{\text{nuis}}\}$ collapses to $\alpha$.*

### 1.4 Inventory of Nuisance Quantities: Single-Scan Estimable vs. Confounded

| Nuisance Quantity | Single-Scan Status | Non-Oracle Estimator / Treatment in Inference | Uncertainty Propagation |
| :--- | :--- | :--- | :--- |
| Background noise variance $\sigma_\eta^2$ | **Estimable** | Sample variance on off-sheet background slices ($\|z - z_{\text{surf}}\| > 5.5$ vox, fallback outermost 2 slices per side) | Enforces hard SNR gate $\min(\operatorname{Var} Y_A, \operatorname{Var} Y_B)/\hat{\sigma}_\eta^2 \ge 1.25$ against `noise_only` |
| 3D noise autocorrelation $C_\eta(r)$ & radius $\lambda_\eta$ (vox) | **Estimable** | Lateral $(y,x)$ + contiguous-$z$ lag autocorrelations ($r=1\ldots 5$ vox) on background slices | Upper confidence bound $C_{\text{ucb}}(r) = \hat{C}_\eta(r) + 1.645/\sqrt{N_{\text{bg}}/16}$; radius $\lambda_\eta$ at $0.25$ crossing (capped at $3.4$ vox) |
| Exact shared voxel footprint $W_A W_B^\top$ & DoG operator rank $r_{\text{eff}}$ | **Known / Exact** | Sparse matrix intersection of $W_A, W_B$ and exact linear masked-DoG operator $G_{\text{DoG}} = D_A W_A$ | Exact trace formula $r_{\text{eff}} = (\operatorname{tr} K)^2 / \operatorname{tr}(K^2)$; abstains if $r_{\text{eff}} < 12.0$ or $n_{\text{joint}} < 64$ |
| Single-sided outward normal smoothness $\sigma_{\text{edge}}$ (vox) | **Partially Estimable** | Lag-1 $z$-autocorrelation strictly on outward bands ($z \le \lfloor z_A \rfloor$, $z \ge \lceil z_B \rceil$), never crossing the $A\leftrightarrow B$ interface | Clamped conservatively to $[0.35, 1.15]$ vox to bound PSF overlap $\exp(-d^2/(4\hat{\sigma}_{\text{edge}}^2))$ |
| True interface mixing width $w_{\text{mix}}$ & mixing angle $\theta$ | **Confounded** | **Unidentifiable** from one scan (Theorem 1); never point-estimated as truth | Treated as worst-case nuisance inside $\rho_{\text{couple}}(d) = \max(C_{\text{ucb}}(d), \hat{C}_{\text{PSF}}(d))$, triggering abstention when structural unique fraction $< 0.18$ |
| Sub-voxel surface position bias $\delta z$ ($< \sigma_{\text{PSF}}$) | **Confounded** | Cannot separate sub-voxel boundary shift from partial-volume mixing width | Covered conservatively by PSF guard ($d_{\text{safe}} \ge \max(2.1, 2.3\hat{\sigma}_{\text{edge}})$ vox) and spatial block-bootstrap displacement CIs |
| Lateral landmark error uncertainty | **Estimable (when identifiable)** | $4\times 4$ spatial block bootstrap of displacement warp over surviving centers | Suppressed (`NaN`) on hard-abstained unidentifiable instances so deceptive CIs are never emitted |

### 1.5 Theorem 3 (Minimum Extra Observation Needed to Break Impossibility)

When single-scan unique support vanishes (`ZeroUnique_Thin`), what is the **minimum extra observation** required to break Theorem 1?

1. **Why a second repeat CT scan at the same resolution is NOT sufficient by itself:** A second acquisition with independent reconstruction noise $\eta^{(2)} \perp \eta^{(1)}$ breaks **correlated noise coupling** ($\operatorname{Cov}(\eta^{(1)}, \eta^{(2)}) = 0$), allowing cross-scan correlation to eliminate $\rho_{\text{noise}}(d)$. However, our `indep_ctrl × mixed` simulation control **directly proves** that eliminating common noise does **not** eliminate clean partial-volume / PSF mixing ($L_{AB}, L_{BA}$): `M1_Exclusion` still suffered `12.5%` (`3/24`, i.e., `3/4` in `NearAdjacent_Coupled`) unrelated false support and `M0` still failed `8/8` on noiseless mixed controls.
2. **Minimum extra observation that breaks BOTH noise and clean partial-volume mixing:** Any single one of the following three minimal additions breaks Theorem 1:
   - **(a) Observable extended-slab depth interior (already exploited by `M3_IndepContrast` within one scan):** At least 64 centers per side having validated outward depth samples at separation $d_{\text{out}} \ge d_{\text{safe}}$ whose tissue texture remains self-coherent with the interface ($r(Y_{\text{out}}, Y_{\text{surf}}) \ge 0.35$) without PSF-tail amplitude decay ($\operatorname{sd}(Y_{\text{out}})/\operatorname{sd}(Y_{\text{surf}}) \ge 0.72$).
   - **(b) Through-plane resolution refinement:** A second scan (or local high-resolution ROI) with normal PSF $\sigma_{\text{PSF}}' < d / 3$ and voxel pitch $\Delta z' < d / 2$ so that $W_A' (W_B')^\top = 0$ and $\rho_{\text{PSF}}'(d) < e^{-9/4} \approx 0.105$.
   - **(c) Orthogonal physical contrast / phase or energy channel:** A second measurement with a linearly independent mixing matrix $M_2' \neq M_2$ (e.g., dual-energy CT with distinct spectral attenuation ratios for materials $A$ and $B$, or physical separation prior to scanning), rendering the $2 \times 2$ mixing system full-rank and uniquely inverting $(X_A, X_B)$.

---

## 2. Comparison of the Four Methods & Rigorous Abstention Rule

All four compared methods accept strictly `(ObservedInstance, CalibrationConfig)` with **zero oracle inputs** (enforced by unit test `test_non_oracle_verifier_signatures`). Every method runs an identical dual-channel search (Raw CT and Masked DoG at `12 µm` and `75 µm`), compares original filtered values on identical surviving masks at every lag, enforces `>= 64` joint centers, fits a 2D quadratic peak, evaluates rigid + constrained affine transforms around the frozen proposal, and repeats **every** channel selection, model selection, and refinement inside each of `n_null = 49` null replicates.

### 2.1 Method Definitions and Analytical Evidence Survival / Vanishing Proofs

| Method | Mechanism | When Evidence Remains (Proved) | When Evidence Vanishes / Fails (Proved) |
| :--- | :--- | :--- | :--- |
| **`M1_Exclusion`** | Identifies exact shared 3D voxels $V_{\text{sh}} = \operatorname{supp}(W_A) \cap \operatorname{supp}(W_B)$; drops all pixels touching $V_{\text{sh}}$ on **one side at a time** (`Drop-A` and `Drop-B`) strictly *before* masked DoG filtering; aggregates conservatively (min $z$, max $p$). | Whenever $\ge 64$ joint centers survive *both* `Drop-A` and `Drop-B` **and** surviving centers are separated beyond PSF/noise range ($d \gtrsim 2.5$ vox). | (1) **Vanishes** when all pixels touch shared voxels (`ZeroUnique_Thin`, `ZeroUnique_ThickSlab`: `n_joint = 0 < 64` $\to$ hard abstain). (2) **Fails (false support)** when surviving voxel-disjoint centers lie at $1.0 < d < 2.0$ vox (`NearAdjacent_Coupled`), because $W_A W_B^\top = 0$ does **not** remove PSF cross-talk $\exp(-d^2/4\sigma_{\text{PSF}}^2)$ or correlated noise $C_\eta(d)$ (Proposition 1). |
| **`M2_CondNull`** | Constructs the observable common-input field $Y_{B,\text{common}}$ combining exact frozen shared voxels $W_B V_{\text{sh}}$ plus non-oracle 3D coupling $(1 - w_{\text{sh}})\hat{\rho}_{\text{couple}}(d)\tilde{Y}_A$; randomizes *only* the unique residual $R_B = Y_B - Y_{B,\text{common}}$ with variance-matched envelope $\sqrt{1 - \rho_{\text{eff}}^2}$, passing $Y_B^{(b)} = Y_{B,\text{common}} + R_B^{(b)}$ through the **entire signed DoG filter and rigid/affine search**. | (1) **SUPPORT:** When structural unique fraction $\overline{1-\rho_{\text{eff}}^2} \ge 0.18$ and $\ge 64$ uncoupled centers ($\rho_{\text{eff}} < 0.72$) carry true correspondence exceeding the conditional null. (2) **CONTRADICT:** Even when zero-lag is coupled, displaced correspondence ($> 25\,\mu\text{m}$) at 3D separation $\ge \max(1.6, 1.6\hat{\sigma}_{\text{edge}})$ vox remains identifiable (Proposition 3). | **Vanishes** whenever $\rho_{\text{eff}} \to 1$ across the entire interface (`ZeroUnique_Thin`, `ZeroUnique_ThickSlab`, `NearAdjacent_Coupled`), because $R_B \to 0$ and the conditional null reproduces the observed zero-lag peak; structural uniqueness gate triggers hard abstention for `SUPPORT`. |
| **`M3_IndepContrast`** | Shifts coupled centers outward along local surface normals $\hat{n}$ by $\delta = \frac{1}{2}(d_{\text{safe}} - d)_+$ to achieve voxel-disjoint separation $\ge d_{\text{safe}} = \max(2.1, \min(3.2, \hat{\lambda}_\eta + 0.25), 2.3\hat{\sigma}_{\text{edge}})$ vox without conditioning on the shared interface (collider-free, Proposition 2). Accepts outward-shifted pixels **only** if both sides pass non-oracle within-side coherence ($r(Y_{\text{out}}, Y_{\text{surf}}) \ge 0.35$), SNR ($\ge 1.35$), and non-tail amplitude preservation ($\operatorname{sd}(Y_{\text{out}})/\operatorname{sd}(Y_{\text{surf}}) \ge 0.72$). | (1) Naturally separated grids (`PartialOverlap`, `Folds_And_Gaps`, `WellSeparated`). (2) **Uniquely rescues** touching **thick extended slabs** (`ZeroUnique_ThickSlab`) where outward depth samples reach unmixed interior tissue belonging to the same sheets. (3) Displaced `CONTRADICT` via laterally uncoupled surface peaks when zero-lag outward contrast vanishes. | **Vanishes** on thin sheets (`ZeroUnique_Thin`, `NearAdjacent_Coupled` thin sheets): outward shifting moves into decaying PSF tails or empty background, failing the non-tail amplitude ratio ($\operatorname{sd}(Y_{\text{out}})/\operatorname{sd}(Y_{\text{surf}}) < 0.72$) or SNR gate, forcing safe abstention on `SUPPORT`. |
| **`M4_AlwaysAbstain`** | Always emits `ABSTAIN` (`ALWAYS_ABSTAIN_BASELINE`). | Never retains true correspondence ($c_{\max} = 0$). | Zero false support and zero false contradiction by construction; serves as baseline floor. |

#### Proposition 2 (Why Conditioning on the Shared Interface Induces Collider Bias — and Why `M3` Forbids It)

Suppose two independent textures $X_A \perp X_B$ (variance $\sigma^2$) are mixed at the shared interface $V_{\text{mid}} = \frac{1}{2}(X_A + X_B) + \eta_{\text{mid}}$. If one attempts to "remove shared structure" by regressing both $Y_A = X_A + \eta_A$ and $Y_B = X_B + \eta_B$ on $V_{\text{mid}}$, the conditional residuals satisfy:

$$
\operatorname{Cov}(Y_A, Y_B \mid V_{\text{mid}}) = -\frac{\operatorname{Cov}(Y_A, V_{\text{mid}})\operatorname{Cov}(Y_B, V_{\text{mid}})}{\operatorname{Var}(V_{\text{mid}})} = -\frac{\frac{1}{4}\sigma^4}{\frac{1}{2}\sigma^2 + \sigma_\eta^2} < 0.
$$

In the low-noise limit ($\sigma_\eta^2 \ll \sigma^2$), $\operatorname{Corr}(Y_A, Y_B \mid V_{\text{mid}}) \to -1$ (verified numerically in `test_collider_bias_demonstration` with $r < -0.85$). Conditioning on a common child (the shared interface voxel) opens a collider path and destroys valid null calibration. `M3_IndepContrast` strictly avoids conditioning on $V_{\text{mid}}$, using only one-sided outward depth contrasts whose voxel stencils are disjoint ($W_{A,\text{out}} W_{B,\text{out}}^\top = 0$).

### 2.2 Rigorous Three-Way Decision and Abstention Rule

Using Fisher-$z$ ($\operatorname{arctanh}$) studentized excess statistics $(p_{\text{near}}, z_{\text{near}})$ and $(p_{\text{disp}}, z_{\text{disp}})$ against the method's matched null distribution ($B = 49$ replicates), every verifier executes a strict ordered cascade:

1. **Hard Abstention Gates (checked before emitting any `SUPPORT`):**
   - `INSUFFICIENT_SURVIVING_SUPPORT` / `ZERO_UNIQUE_SUPPORT` / `OUTWARD_CONTRAST_VANISHED`: surviving joint centers $< 64$.
   - `NOISE_ONLY_LOW_SNR`: $\min(\operatorname{Var} Y_A, \operatorname{Var} Y_B) / \hat{\sigma}_\eta^2 < 1.25$.
   - `LOW_EFFECTIVE_RANK`: empirical DoG effective rank $r_{\text{eff}} < 12.0$.
   - `UNIDENTIFIABLE_COUPLING` (`M2` only, for `SUPPORT`): uncoupled centers $< 64$ or structural unique fraction $< 0.18$.
2. **`CONTRADICT` (checked first, reserved strictly for evidence of displaced correspondence):**
   Requires displaced landmark error $\ge 27.5\,\mu\text{m}$ (clear margin beyond the $25\,\mu\text{m}$ tolerance), $p_{\text{disp}} \le 0.045$, $z_{\text{disp}} \ge 2.8$, $r_{\text{disp}} \ge 0.28$, 3D separation guard $\ge \max(1.6, 1.6\hat{\sigma}_{\text{edge}})$ voxels at the displaced alignment, and displaced excess beating near-proposal excess by $\ge 0.06$. Unrelated tissue has no displaced peak and therefore produces `ABSTAIN`, not `CONTRADICT`.
3. **`SUPPORT` (only when not contradicting and all hard identifiability gates pass):**
   Requires $p_{\text{near}} \le 0.045$, $z_{\text{near}} \ge 2.6$, $r_{\text{near}} \ge 0.24$ (plus $r_{\text{near}} \ge \hat{\rho}_{\text{rem}} + 0.14$ in `M3`, and near excess $\ge 0.08$ in `M2`), and best landmark error $\le 25.0\,\mu\text{m}$.
4. **`ABSTAIN` (default):** Returned whenever evidence fails to cross `SUPPORT` or `CONTRADICT` thresholds, with an explicit machine-readable reason code.

---

## 3. Signal Processing Verification, Unit Tests, and Calibration Freeze

### 3.1 Signal Processing & Search Compliance

All requirements of the requested comparison were implemented in `scripts/ct_verification_core.py` and `scripts/ct_verifiers.py` and verified by automated unit tests (`scripts/test_ct_verification.py`):
- **Masked ZNCC & Missing Data Invariance:** Both normalized correlation and masked DoG (`12 µm` and `75 µm`) use normalized convolution over valid masks only; replacing masked-out pixels with arbitrary extreme values (`1e6`, `-1e6`, `NaN`) produces bit-identical outputs (`atol = 1e-12`). Missing data never get zero-filled.
- **Original Filtered Values on Identical Surviving Masks:** Raw CT and masked DoG images are filtered once on the valid masks; at every trial lag/warp, the warped image $Z_B \circ \tau$ is evaluated on the exact joint surviving mask $M_A \cap (M_B \circ \tau)$ with `>= 64` joint centers required at every evaluated lag (both near and displaced).
- **2D Quadratic Peak + Rigid & Constrained Affine Search:** Coarse integer translation scan ($\pm 6$ voxels) followed by 2D quadratic sub-pixel peak interpolation, rigid refinement $(\Delta y, \Delta x, \theta \in [-10^\circ, +10^\circ])$, and constrained affine refinement (bounded isotropic scale $[0.93, 1.07]$ and shear $[-0.08, +0.08]$) around the frozen proposal; median error is evaluated strictly on the fixed set of observable landmarks.
- **Full Null Repetition:** Every null replicate re-runs both Raw CT and Masked DoG filtering, channel selection, rigid + affine refinement, and near/displaced zone selection from scratch.
- **Unit Test Results (`pytest -v scripts/test_ct_verification.py`):** **10/10 PASSED in `8.53 s`** covering Theorem 1 exact covariance equivalence (`atol=1e-13`), trilinear weight exactness vs. `scipy.ndimage.map_coordinates`, missing-data invariance in masked DoG and bilinear warp, exact linear DoG operator & analytical `15/17` white-noise correlation, 64-center floor, exact 2D quadratic peak recovery, 16-cell SHA-256 geometry/mask/proposal hash invariance, non-oracle verifier signatures, collider-bias demonstration ($r < -0.85$), and flat counterexample verification.

### 3.2 Calibration Freeze Protocol (Strictly Prior to Held-Out Evaluation)

Hyperparameters (`CalibrationConfig`) were calibrated exclusively on **12 independent calibration sources** from 3 calibration texture families (`cal_fibrous_grf`, `cal_multiscale_lognorm`, `cal_harmonic_speckle`; 192 paired instances, 768 verifier records saved in `data/calibration_records.csv`). Four principled non-oracle refinements were finalized on calibration data (outermost background slice selection for thick slabs; `0.25`-crossing noise radius $\lambda_\eta$; Fisher-$z$ excess scoring; structural design uniqueness for `M2` and non-tail amplitude ratio `>= 0.72` for `M3`), after which code and configuration were cryptographically frozen (`frozen_design_and_calibration_sha256 = aeb9e02154c666c6ddd9c8d1b0996cfaa2257aa0c492cdd5c304b4689ce59706`, saved in `data/freeze_manifest.json` and `data/frozen_calibration.json`).

On the **24 completely fresh held-out sources** drawn from **4 unseen texture families** (`fresh_gabor_fibers`, `fresh_voronoi_cracks`, `fresh_warped_fbm`, `fresh_oriented_cells`), the frozen pipeline was executed once across 16 parallel workers (**384 paired instances = 1,536 verifier runs**; **6 regimes × 4 sources × 4 truth cases × 2 noise modes × 2 mixing modes**). SHA-256 hash checks confirmed **exact invariance** (1 unique geometry/mask/proposal hash per source across all 16 paired cells).

---

## 4. Measured Empirical Results

*All numerical values in Section 4 are measured directly from saved execution artifacts in `data/`.*

### 4.1 Flat Synthetic Counterexample (0.25-Voxel Logistic Transition, ±0.125-Voxel Sampling)

Measured over $n = 8$ independent unrelated trials per condition (`data/counterexample_results.json`):

| Geometry Profile | Noise Mode | Mean Zero-Lag $r$ (corr.) | `M0_Rigid` False Support | `M0_Affine` False Support | `M1_Exclusion` False Support | `M2_CondNull` False Support | `M3_IndepContrast` False Support | `M4_AlwaysAbstain` False Support |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogisticSlab (0.25 vox) | IndepNoise | 0.905 | **8/8 (100%)** | **8/8 (100%)** | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) |
| LogisticSlab (0.25 vox) | Noiseless | 0.943 | **8/8 (100%)** | **8/8 (100%)** | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) |
| ThinSheet (0.25 vox) | IndepNoise | 0.909 | **8/8 (100%)** | **8/8 (100%)** | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) |
| ThinSheet (0.25 vox) | Noiseless | 0.938 | **8/8 (100%)** | **8/8 (100%)** | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) | 0/8 (0%) |

Both rigid and affine naive phase-null verifiers fail `8/8` even without noise and even with independent noise, confirming that phase randomization destroys shared structure without testing correspondence.

### 4.2 Held-Out Native Decisions — Single-Scan Physics (`common_corr`, $N = 192$ instances/method)

Measured across all 24 fresh held-out sources ($48$ `true`, $48$ `wrong`, $48$ `unrelated`, $48$ `noise_only` instances per method under realistic single-scan correlated noise `common_corr`, combining `mixed` and `unmixed`; `data/fresh_summary.json`):

| Method | True Ret. All (frac.) | True Ret. Usable (frac.) | Wrong Contra. All (frac.) | Wrong Contra. Usable (frac.) | False Supp. Wrong (frac.) | False Supp. Unrel. (frac.) | False Supp. Noise (frac.) | False Contra. (frac.) | Abstain Rate (frac.) | CI Cov. Non-Hard (frac., $n$) | CI Cov. Decided (frac., $n$) | Runtime Mean / Med / p95 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_Exclusion` | 0.667 | 1.000 | 0.500 | 0.875 | 0.062 | 0.062 | 0.000 | 0.000 | 0.677 | 0.891 (64) | 0.898 (59) | 8.710 / 4.046 / 24.467 |
| `M2_CondNull` | 0.500 | 1.000 | 0.500 | 0.750 | 0.042 | **0.000** | 0.000 | 0.014 | 0.729 | 0.852 (54) | 0.880 (50) | 4.711 / 5.107 / 9.416 |
| `M3_IndepContrast` | **0.667** | **1.000** | **0.604** | 0.583 | **0.000** | **0.000** | **0.000** | **0.000** | 0.682 | **0.930 (71)** | **0.967 (61)** | 6.392 / 7.727 / 13.022 |
| `M4_AlwaysAbstain` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | — (0) | — (0) | 0.002 / 0.002 / 0.003 |

### 4.3 Full 2×2 Physics Crossing (Common vs. Independent Control Noise × Mixed vs. Unmixed Clean Signal)

Each cell contains $N = 96$ instances/method across the same 24 hash-locked fresh sources (`data/fresh_heldout_records.csv`):

| Physics Cell | Method | True Ret. All (frac.) | True Ret. Usable (frac.) | Wrong Contra. All (frac.) | False Supp. Wrong (frac.) | False Supp. Unrel. (frac.) | False Supp. Noise (frac.) | False Contra. (frac.) | Abstain Rate (frac.) | CI Cov. Non-Hard (frac.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `common_corr × mixed` | `M1_Exclusion` | 0.667 | 1.000 | 0.375 | 0.125 | 0.125 | 0.000 | 0.000 | 0.677 | 0.781 |
| `common_corr × mixed` | `M2_CondNull` | 0.500 | 1.000 | 0.333 | 0.083 | 0.000 | 0.000 | 0.014 | 0.760 | 0.720 |
| `common_corr × mixed` | `M3_IndepContrast` | 0.667 | 1.000 | 0.625 | 0.000 | 0.000 | 0.000 | 0.000 | 0.677 | 0.886 |
| `common_corr × unmixed` | `M1_Exclusion` | 0.667 | 1.000 | 0.625 | 0.000 | 0.000 | 0.000 | 0.000 | 0.677 | 1.000 |
| `common_corr × unmixed` | `M2_CondNull` | 0.500 | 1.000 | 0.667 | 0.000 | 0.000 | 0.000 | 0.014 | 0.698 | 0.966 |
| `common_corr × unmixed` | `M3_IndepContrast` | 0.667 | 1.000 | 0.583 | 0.000 | 0.000 | 0.000 | 0.000 | 0.688 | 0.972 |
| `indep_ctrl × mixed` (sim ctrl) | `M1_Exclusion` | 0.667 | 1.000 | 0.292 | 0.125 | 0.125 | 0.000 | 0.000 | 0.698 | 0.844 |
| `indep_ctrl × mixed` (sim ctrl) | `M2_CondNull` | 0.500 | 0.917 | 0.375 | 0.000 | 0.000 | 0.000 | 0.000 | 0.781 | 0.815 |
| `indep_ctrl × mixed` (sim ctrl) | `M3_IndepContrast` | 0.625 | 0.917 | 0.417 | 0.042 | 0.000 | 0.000 | 0.014 | 0.719 | 0.909 |
| `indep_ctrl × unmixed` (sim ctrl) | `M1_Exclusion` | 0.667 | 1.000 | 0.583 | 0.000 | 0.000 | 0.000 | 0.000 | 0.688 | 1.000 |
| `indep_ctrl × unmixed` (sim ctrl) | `M2_CondNull` | 0.500 | 0.917 | 0.583 | 0.042 | 0.000 | 0.000 | 0.000 | 0.719 | 1.000 |
| `indep_ctrl × unmixed` (sim ctrl) | `M3_IndepContrast` | 0.667 | 1.000 | 0.708 | 0.042 | 0.000 | 0.000 | 0.014 | 0.635 | 0.919 |

*Key physical isolation:* Comparing `common_corr × mixed` against `indep_ctrl × mixed` reveals identical **`0.125` (3/24)** unrelated false support and **`0.125` (3/24)** wrong false support for `M1_Exclusion` even when common noise is completely removed—isolating optical PSF cross-talk as the exact failure mechanism of raw voxel exclusion.

### 4.4 Per-Regime Breakdown and Footprint / Effective Rank Diagnostics (`common_corr`)

Each regime comprises 4 independent fresh sources × 2 mixing modes = 8 instances per truth case (`data/fresh_heldout_records.csv` & `data/fresh_source_footprints.csv`):

| Regime | Usable Raw Unique? | Mean Raw / DoG Shared Voxels [min, max] | Mean Raw / DoG White $\rho_0$ | Mean DoG Eff. Rank ($r_{\text{eff}}$) | Method | True `SUPP` | Wrong `CONTRA` | Wrong `SUPP` | Unrel `SUPP` | Noise `SUPP` | False `CONTRA` | Abstain (frac.) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ZeroUnique_Thin` | No | 1647 [1123, 1996] | 0.801 / 0.795 | 102.2 | `M1` / `M2` / `M3` | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 1/8 | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/24 / 0/24 / 0/24 | 1.00 / 1.00 / 0.97 |
| `ZeroUnique_ThickSlab` | No | 1712 [1265, 2008] | 0.873 / 0.868 | 101.9 | `M1` / `M2` / `M3` | 0/8 / 0/8 / **8/8** | 0/8 / 1/8 / **8/8** | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/24 / 0/24 / 0/24 | 1.00 / 0.97 / 0.50 |
| `NearAdjacent_Coupled` | No | 501 [348, 625] | 0.037 / 0.035 | 101.3 | `M1` / `M2` / `M3` | 8/8 / 0/8 / 0/8 | 3/8 / 5/8 / **6/8** | **3/8** / 0/8 / 0/8 | **3/8** / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/24 / 0/24 / 0/24 | 0.47 / 0.84 / 0.81 |
| `PartialOverlap_Curved` | Yes | 602 [549, 670] | 0.243 / 0.241 | 101.6 | `M1` / `M2` / `M3` | 8/8 / 8/8 / 8/8 | **6/8** / 5/8 / 1/8 | 0/8 / 1/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/24 / 0/24 / 0/24 | 0.56 / 0.56 / 0.72 |
| `Folds_And_Gaps` | Yes | 304 [216, 361] | 0.141 / 0.126 | 90.8 | `M1` / `M2` / `M3` | 8/8 / 8/8 / 8/8 | **7/8** / **7/8** / 5/8 | 0/8 / 1/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/24 / 0/24 / 0/24 | 0.53 / 0.50 / 0.59 |
| `WellSeparated_Usable` | Yes | 0 [0, 0] | 0.000 / 0.000 | 98.4 | `M1` / `M2` / `M3` | 8/8 / 8/8 / 8/8 | **8/8** / 6/8 / **8/8** | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/8 / 0/8 / 0/8 | 0/24 / **2/24** / 0/24 | 0.50 / 0.50 / 0.50 |

![Figure 1: Native verification outcomes across six geometric regimes and the 2x2 physics crossing (24 fresh held-out sources, N=192 single-scan instances per method). Panel A shows true support retention; Panel B separates unrelated (solid) and wrong-proposal (hatched) false support against the 5% reference; Panel C shows displaced-correspondence contradiction rates; Panel D isolates optical mixing versus common noise across the 2x2 crossing.](assets/fig1_native_decisions_by_regime.png)

### 4.5 Native Decisions vs. Attainable Matched-Coverage Comparison (No Refusal Quota Filling)

Attainable matched coverage is computed strictly over non-hard-abstained, non-`CONTRADICT` instances sorted descending by scalar `support_score`, **never filling coverage quotas with hard-abstained refusals**:

- **Maximum Attainable True Retention ($c_{\max}$) under `common_corr`:** `M1_Exclusion = 0.667` (support coverage all cases `0.375`), `M2_CondNull = 0.500` (`0.271`), `M3_IndepContrast = 0.667` (`0.391`), `M4_AlwaysAbstain = 0.000` (`0.000`).

| Target True Retention (frac.) | `M1_Exclusion` FS Unrel. / Wrong (frac.) | `M2_CondNull` FS Unrel. / Wrong (frac.) | `M3_IndepContrast` FS Unrel. / Wrong (frac.) |
| :---: | :---: | :---: | :---: |
| 0.250 | 0.000 (ret=0.250) / 0.000 | 0.000 (ret=0.250) / 0.000 | 0.000 (ret=0.250) / 0.000 |
| 0.375 | 0.000 (ret=0.375) / 0.000 | 0.000 (ret=0.375) / 0.000 | 0.000 (ret=0.375) / 0.000 |
| 0.450 | 0.000 (ret=0.458) / 0.000 | 0.000 (ret=0.458) / 0.000 | 0.000 (ret=0.458) / 0.021* |
| 0.500 | 0.000 (ret=0.500) / 0.000 | 0.000 (ret=0.500) / 0.000 | 0.000 (ret=0.500) / 0.021* |
| 0.625 | 0.000 (ret=0.625) / 0.021 | **UNATTAINABLE** ($c_{\max}=0.500$) | 0.000 (ret=0.625) / 0.042* |

*\*Methodological distinction between native multi-gate decisions and 1D scalar sweeps:* Along the 1D `support_score` sweep (Panel B of Figure 2), `M3` shows `0.021–0.042` wrong false support at `0.45–0.625` retention because two `wrong` instances (`fresh_13_PartialO`, `mixed` and `unmixed`) yielded high Fisher-$z$ correlation (`5.70`, `5.30`) at landmark error `25.82 µm` (just above the `25.0 µm` tolerance!). In native decision mode, `M3`'s hard geometric tolerance gate (`best_err_um <= 25.0 µm`) cleanly rejects both, yielding **`0.000` (0/48)** native wrong false support at **`0.667`** true retention—demonstrating why native decisions and 1D matched-coverage curves must be analyzed separately.

![Figure 2: Native frozen operating points (circles) versus 1D attainable risk-coverage frontiers (step curves ending at crosses with strictly no refusal quota filling) on single-scan physics (common_corr, 24 fresh sources). Panel A tracks unrelated false support; Panel B tracks wrong-proposal false support.](assets/fig2_attainable_matched_coverage.png)

### 4.6 Paired Source-Clustered Uncertainty ($S = 24$ Independent Fresh Sources)

Because the 16 paired cells per source share a frozen latent texture and geometry, the **independent statistical unit is the frozen source ($S = 24$ overall, $S = 12$ usable-unique-support)**. Table below reports 10,000 source-cluster bootstrap 95% CIs, discordant source counts, exact two-sided sign test $p$, and Wilcoxon signed-rank $p$ (`data/paired_source_uncertainty.csv`):

| Comparison ($A - B$) | Metric | $n_{\text{src}}$ | Mean $A$ (frac.) | Mean $B$ (frac.) | Diff ($A - B$) | 95% Source-Boot CI | Discordant ($A>B / B>A$) | Exact Sign $p$ | Wilcoxon $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M2 - M1` | FalseSupp (Unrelated) | 24 | 0.0000 | 0.0625 | -0.0625 | [-0.125, +0.000] | 0 / 3 | 0.2500 | 0.2500 |
| `M2 - M1` | FalseSupp (Wrong) | 24 | 0.0417 | 0.0625 | -0.0208 | [-0.104, +0.062] | 2 / 3 | 1.0000 | 1.0000 |
| `M2 - M1` | TrueRetention (All) | 24 | 0.5000 | 0.6667 | -0.1667 | [-0.333, -0.042] | 0 / 4 | 0.1250 | 0.1250 |
| `M2 - M1` | FalseContradiction | 24 | 0.0139 | 0.0000 | +0.0139 | [+0.000, +0.042] | 1 / 0 | 1.0000 | 1.0000 |
| `M3 - M1` | FalseSupp (Unrelated) | 24 | 0.0000 | 0.0625 | -0.0625 | [-0.125, +0.000] | 0 / 3 | 0.2500 | 0.2500 |
| `M3 - M1` | FalseSupp (Wrong) | 24 | 0.0000 | 0.0625 | -0.0625 | [-0.125, +0.000] | 0 / 3 | 0.2500 | 0.2500 |
| `M3 - M1` | TrueRetention (All) | 24 | 0.6667 | 0.6667 | 0.0000 | [-0.208, +0.208] | 4 / 4 | 1.0000 | 1.0000 |
| `M3 - M1` | WrongContradiction (All) | 24 | 0.6042 | 0.5000 | +0.1042 | [-0.125, +0.333] | 9 / 6 | 0.6072 | 0.3789 |
| `M3 - M2` | FalseSupp (Unrelated) | 24 | 0.0000 | 0.0000 | 0.0000 | [+0.000, +0.000] | 0 / 0 | 1.0000 | 1.0000 |
| `M3 - M2` | FalseSupp (Wrong) | 24 | 0.0000 | 0.0417 | -0.0417 | [-0.104, +0.000] | 0 / 2 | 0.5000 | 0.5000 |
| `M3 - M2` | TrueRetention (All) | 24 | 0.6667 | 0.5000 | **+0.1667** | **[+0.042, +0.333]** | **4 / 0** | 0.1250 | 0.1250 |
| `M3 - M2` | WrongContradiction (All) | 24 | 0.6042 | 0.5000 | +0.1042 | [-0.125, +0.333] | 8 / 5 | 0.5811 | 0.4463 |
| `M3 - M2` | FalseContradiction | 24 | 0.0000 | 0.0139 | -0.0139 | [-0.042, +0.000] | 0 / 1 | 1.0000 | 1.0000 |

Note that on `TrueRetention(Usable)` ($n_{\text{src}} = 12$), all three active methods (`M1`, `M2`, `M3`) achieved `1.000` with `0/0` discordance, and on `FalseSupp(NoiseOnly)` ($n_{\text{src}} = 24$), all achieved `0.000`.

![Figure 3: Analytical identifiability ceiling, counterexample control, and operator footprint diagnostics. Panel A plots the single-scan zero-lag nuisance ceiling across 3D separation d (voxels), highlighting the d=0.25-voxel counterexample (rho_vox=15/17). Panel B confirms 8/8 naive false support versus 0/8 across M1-M3. Panel C compares raw versus masked DoG (12/75 um) shared 3D voxels alongside DoG operator effective rank across the six regimes.](assets/fig3_counterexample_and_identifiability.png)

### 4.7 Stratified Robustness & Complete 24-Source Results Table (`common_corr`)

Across pitches (`8.640` vs. `9.362 µm`), fractional voxel phases (`0.00, 0.25, 0.50, 0.75`), both signs of rotation (`-1, +1`) and shear (`-1, +1`) near the `25 µm` tolerance, and all 4 fresh unseen texture families, `M3_IndepContrast` maintained **`0.000`** false support on unrelated, wrong, and noise-only targets in every stratum (`TrueRet = 0.667` uniformly across all strata).

Per-source outcomes under `common_corr` (`T/Wc/Ws/Us/Ns/Fc` = counts out of 2 mix modes per case for `TrueSup / WrongCon / WrongSup / UnrelSup / NoiseSup / FalseCon`; `data/fresh_per_source_summary.csv`):

| Source ID | Fresh Family | Regime | Pitch (µm) | Phase (vox) | Rot/Sh Sign | Hash (8-hex) | `M1` T/Wc/Ws/Us/Ns/Fc | `M2` T/Wc/Ws/Us/Ns/Fc | `M3` T/Wc/Ws/Us/Ns/Fc |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fresh_00_ZeroUniq` | `gabor_fibers` | `ZeroUnique_Thin` | 8.640 | 0.00 | -1/-1 | `d1372bb8` | 0/0/0/0/0/0 | 0/0/0/0/0/0 | 0/0/0/0/0/0 |
| `fresh_01_ZeroUniq` | `voronoi_cracks` | `ZeroUnique_Thin` | 9.362 | 0.25 | -1/+1 | `baeb1678` | 0/0/0/0/0/0 | 0/0/0/0/0/0 | 0/0/0/0/0/0 |
| `fresh_02_ZeroUniq` | `warped_fbm` | `ZeroUnique_Thin` | 8.640 | 0.50 | +1/-1 | `4723a37e` | 0/0/0/0/0/0 | 0/0/0/0/0/0 | 0/0/0/0/0/0 |
| `fresh_03_ZeroUniq` | `oriented_cells` | `ZeroUnique_Thin` | 9.362 | 0.75 | +1/+1 | `1e51b4fa` | 0/0/0/0/0/0 | 0/0/0/0/0/0 | 0/1/0/0/0/0 |
| `fresh_04_ZeroUniq` | `voronoi_cracks` | `ZeroUnique_ThickSlab` | 8.640 | 0.00 | -1/-1 | `08bbac12` | 0/0/0/0/0/0 | 0/0/0/0/0/0 | 2/2/0/0/0/0 |
| `fresh_05_ZeroUniq` | `warped_fbm` | `ZeroUnique_ThickSlab` | 9.362 | 0.25 | -1/+1 | `4399fb28` | 0/0/0/0/0/0 | 0/1/0/0/0/0 | 2/2/0/0/0/0 |
| `fresh_06_ZeroUniq` | `oriented_cells` | `ZeroUnique_ThickSlab` | 8.640 | 0.50 | +1/-1 | `7c002372` | 0/0/0/0/0/0 | 0/0/0/0/0/0 | 2/2/0/0/0/0 |
| `fresh_07_ZeroUniq` | `gabor_fibers` | `ZeroUnique_ThickSlab` | 9.362 | 0.75 | +1/+1 | `c8e51e55` | 0/0/0/0/0/0 | 0/0/0/0/0/0 | 2/2/0/0/0/0 |
| `fresh_08_NearAdja` | `warped_fbm` | `NearAdjacent_Coupled` | 8.640 | 0.00 | -1/-1 | `f27b3ab0` | 2/1/0/0/0/0 | 0/2/0/0/0/0 | 0/2/0/0/0/0 |
| `fresh_09_NearAdja` | `oriented_cells` | `NearAdjacent_Coupled` | 9.362 | 0.25 | -1/+1 | `cbae2774` | 2/1/1/1/0/0 | 0/1/0/0/0/0 | 0/1/0/0/0/0 |
| `fresh_10_NearAdja` | `gabor_fibers` | `NearAdjacent_Coupled` | 8.640 | 0.50 | +1/-1 | `4b936400` | 2/1/1/1/0/0 | 0/1/0/0/0/0 | 0/2/0/0/0/0 |
| `fresh_11_NearAdja` | `voronoi_cracks` | `NearAdjacent_Coupled` | 9.362 | 0.75 | +1/+1 | `5cffd6e0` | 2/0/1/1/0/0 | 0/1/0/0/0/0 | 0/1/0/0/0/0 |
| `fresh_12_PartialO` | `oriented_cells` | `PartialOverlap_Curved` | 8.640 | 0.00 | -1/-1 | `577522a0` | 2/1/0/0/0/0 | 2/1/0/0/0/0 | 2/0/0/0/0/0 |
| `fresh_13_PartialO` | `gabor_fibers` | `PartialOverlap_Curved` | 9.362 | 0.25 | -1/+1 | `8c05c173` | 2/2/0/0/0/0 | 2/2/0/0/0/0 | 2/0/0/0/0/0 |
| `fresh_14_PartialO` | `voronoi_cracks` | `PartialOverlap_Curved` | 8.640 | 0.50 | +1/-1 | `25b6b392` | 2/1/0/0/0/0 | 2/1/1/0/0/0 | 2/0/0/0/0/0 |
| `fresh_15_PartialO` | `warped_fbm` | `PartialOverlap_Curved` | 9.362 | 0.75 | +1/+1 | `1fc3a53a` | 2/2/0/0/0/0 | 2/1/0/0/0/0 | 2/1/0/0/0/0 |
| `fresh_16_Folds_An` | `gabor_fibers` | `Folds_And_Gaps` | 8.640 | 0.00 | -1/-1 | `2feb997d` | 2/1/0/0/0/0 | 2/1/1/0/0/0 | 2/2/0/0/0/0 |
| `fresh_17_Folds_An` | `voronoi_cracks` | `Folds_And_Gaps` | 9.362 | 0.25 | -1/+1 | `2b540925` | 2/2/0/0/0/0 | 2/2/0/0/0/0 | 2/1/0/0/0/0 |
| `fresh_18_Folds_An` | `warped_fbm` | `Folds_And_Gaps` | 8.640 | 0.50 | +1/-1 | `4ee01764` | 2/2/0/0/0/0 | 2/2/0/0/0/0 | 2/0/0/0/0/0 |
| `fresh_19_Folds_An` | `oriented_cells` | `Folds_And_Gaps` | 9.362 | 0.75 | +1/+1 | `75a08878` | 2/2/0/0/0/0 | 2/2/0/0/0/0 | 2/2/0/0/0/0 |
| `fresh_20_WellSepa` | `voronoi_cracks` | `WellSeparated_Usable` | 8.640 | 0.00 | -1/-1 | `1ce0e301` | 2/2/0/0/0/0 | 2/0/0/0/0/0 | 2/2/0/0/0/0 |
| `fresh_21_WellSepa` | `warped_fbm` | `WellSeparated_Usable` | 9.362 | 0.25 | -1/+1 | `f7130610` | 2/2/0/0/0/0 | 2/2/0/0/0/2 | 2/2/0/0/0/0 |
| `fresh_22_WellSepa` | `oriented_cells` | `WellSeparated_Usable` | 8.640 | 0.50 | +1/-1 | `de9a05e0` | 2/2/0/0/0/0 | 2/2/0/0/0/0 | 2/2/0/0/0/0 |
| `fresh_23_WellSepa` | `gabor_fibers` | `WellSeparated_Usable` | 9.362 | 0.75 | +1/+1 | `b335141c` | 2/2/0/0/0/0 | 2/2/0/0/0/0 | 2/2/0/0/0/0 |

**Complete Audit of All 10 Error Events across 768 Single-Scan (`common_corr`) Runs:**
- `M1_Exclusion` (6 errors, all in `NearAdjacent_Coupled × mixed`): `fresh_09`, `fresh_10`, `fresh_11` produced `SUPPORT` on `unrelated` ($r = 0.79, 0.73, 0.72$; $z = 3.97, 4.42, 3.00$) and on `wrong` ($r = 0.92, 0.79, 0.97$; $z = 5.62, 4.96, 4.41$).
- `M2_CondNull` (4 errors): 2 `wrong` false supports on `fresh_14_PartialO × mixed` ($r=0.94, z=3.02, \text{err}=13.0\,\mu\text{m}$) and `fresh_16_Folds_An × mixed` ($r=0.88, z=4.24, \text{err}=19.4\,\mu\text{m}$) where local partial-volume mixing slightly exceeded the non-oracle coupling envelope; and 2 `unrelated` false contradictions on `fresh_21_WellSepa` (`mixed` & `unmixed`, $z=3.98$, $\text{err}=58.1, 59.7\,\mu\text{m}$) caused by low-frequency `warped_fbm` chance displaced correlation.
- `M3_IndepContrast` (**0 errors** in `common_corr`; 2 minor errors in the `indep_ctrl` simulation control: 1/24 wrong false support and 1/72 false contradiction per mix mode).
- `M4_AlwaysAbstain` (**0 errors**).

### 4.8 Runtime Profile

Across the 16-worker parallel fresh held-out evaluation (1,536 total runs):
- **Parallel wave wall-clock:** max worker `973.5 s`, median worker `449.2 s`, sum CPU `7,639.9 s`.
- **Per-instance single-scan runtime (`common_corr`, $N=192$/method):**
  - `M4_AlwaysAbstain`: mean `0.002 s` (median `0.002 s`, p95 `0.003 s`).
  - `M2_CondNull`: mean `4.711 s` (median `5.107 s`, p95 `9.416 s`).
  - `M3_IndepContrast`: mean `6.392 s` (median `7.727 s`, p95 `13.022 s`).
  - `M1_Exclusion`: mean `8.710 s` (median `4.046 s`, p95 `24.467 s`; bimodal because hard-abstained zero-unique cases exit in `< 0.05 s` while surviving cases run both `Drop-A` and `Drop-B` null loops).

---

## 5. Smallest Decisive Experiment Separating the Best Two Methods (`M3_IndepContrast` vs. `M2_CondNull`)

The two best-performing methods (`M3_IndepContrast` and `M2_CondNull`) both achieve `0.000` unrelated false support and `1.000` usable-unique-support true retention under single-scan physics, yet separate sharply on **two complementary structural regimes**:

1. **Primary Separating Experiment (`ZeroUnique_ThickSlab`, separating `M3 > M2` on True Retention & Wrong Contradiction):**
   - **Design:** Freeze $N$ independent latent sources (drawn from diverse unseen texture families, randomized across pitches `8.640`/`9.362 µm` and fractional phases `0.00–0.75`) in the `ZeroUnique_ThickSlab` regime ($d \in [0.25, 0.45]$ voxels, logistic interface width `0.25` voxels, extended slab depth $\ge 4$ voxels on both sides) paired across `true`, `wrong`, and `unrelated` under `common_corr × mixed` (3 paired instances per source).
   - **Measured Effect in Held-Out Evaluation:** On our 4 fresh `ZeroUnique_ThickSlab` sources, `M3` vs. `M2` was **4/4 sources (100%) discordant** on both `TrueSup` (`8/8` vs. `0/8`) and `WrongCon` (`8/8` vs. `1/8`), with `0/8` unrelated false support for both.
   - **Exact Minimum Sample Size (Exact Two-Sided Paired Sign Test, $\alpha = 0.05$, Power $\ge 80\%$):**
     - At observed **100% discordant rate** ($p_d = 1.000$): **$N_{\min} = 6$ independent sources** (exact $p = 2(0.5)^6 = 0.03125$, power $= 100\%$; $18$ total paired instances, $\sim 2\text{ min}$ single-core runtime).
     - At conservative **87.5% discordant rate** ($p_d = 0.875$): **$N_{\min} = 12$ independent sources** (power $\ge 80\%$).
     - At conservative **75.0% discordant rate** ($p_d = 0.750$): **$N_{\min} = 30$ independent sources** (power $\ge 80\%$).
2. **Secondary Complementary Stress Test (`PartialOverlap_Curved`, separating `M2 > M3` on Displaced Contradiction):**
   - When 45–55% of a curved grid touches while the remainder separates cleanly, `M3` discards the touching half for zero-lag support and loses surviving support under large $> 25\,\mu\text{m}$ lateral warps (`WrongCon = 1/8`), whereas `M2` retains the full grid for displaced-zone search (`WrongCon = 5/8`, 3/4 sources discordant in favor of `M2`). A paired experiment of **$N = 12$–$20$** `PartialOverlap_Curved` `wrong` sources directly tests this trade-off and motivates a hybrid verifier (using `M3` for outward-slab `SUPPORT` and `M2`'s full-grid uncoupled search for displaced `CONTRADICT`).

---

## 6. Distinction Between Measured Results and Theoretical Predictions

| Category | Verified Statement | Basis / Evidence |
| :--- | :--- | :--- |
| **Proved Mathematically** | Exact observational equivalence ($\text{TV}=0$, $D_{\text{KL}}=0$) between unmixed correlated textures ($\rho$) and unrelated textures mixed by $\theta = \frac{1}{2}\arcsin(\rho)$; exact $\rho_{\text{trilin}}(0.25) = 15/17$; negative collider bias under $V_{\text{mid}}$ conditioning. | Theorems 1–3 & Propositions 1–3; verified numerically to `atol=1e-13` and `r < -0.85` in unit tests. |
| **Measured Empirically (Synthetic)** | `M0` fails `8/8` on flat counterexample; `M1` fails `3/4` unrelated & wrong in `NearAdjacent_Coupled × mixed` even under `indep_ctrl`; `M3` achieves `0/48` unrelated & wrong false support, `0/144` false contradiction, `8/8` `ZeroUnique_ThickSlab` rescue, and `0.967` decided CI coverage across 24 fresh held-out sources (`1,536` runs). | Measured verbatim in `data/counterexample_results.json`, `data/fresh_heldout_records.csv`, `data/paired_source_uncertainty.csv`. |
| **Predicted (Not Yet Measured on Real CT)** | (1) On real micro-CT volumes with spatially varying beam hardening, ring artifacts, or anisotropic cone-beam PSFs, background-slice noise estimators may under-estimate local noise correlation near dense inclusions unless replaced by local directional noise estimation. (2) If a thick slab contains internal delamination or an unrelated third layer within `2–3` voxels of the interface, `M3`'s within-side coherence gate ($r \ge 0.35$) is predicted to abstain safely, whereas an un-gated outward sampler would emit false contradictions. (3) A hybrid `M3` (zero-lag/outward `SUPPORT`) + `M2` (full-grid uncoupled `CONTRADICT`) architecture is predicted to preserve `M3`'s `0.000` false support while lifting `PartialOverlap_Curved` contradiction sensitivity from `1/8` toward `5/8` (requires fresh held-out validation after re-freezing). | Analytical extrapolation from Section 1–2 theory and observed `PartialOverlap_Curved` / `ZeroUnique_ThickSlab` trade-offs. |

---

## 7. Reproducibility & Workspace Artifacts

- **Core Observation Model, Operators, Search & Scene Generator:** `ct_shared_input_verification/scripts/ct_verification_core.py`
- **Strictly Non-Oracle Verifiers (`M0`–`M4`) & Nuisance Estimators:** `ct_shared_input_verification/scripts/ct_verifiers.py`
- **Automated Unit Tests (`10/10 PASSED`):** `ct_shared_input_verification/scripts/test_ct_verification.py`
- **Parallel Evaluation Worker & Analysis/Plotting Pipeline:** `ct_shared_input_verification/scripts/run_experiment_worker.py`, `ct_shared_input_verification/scripts/reduce_and_analyze.py`
- **Curated Data & Manifests:** `ct_shared_input_verification/data/freeze_manifest.json`, `data/frozen_calibration.json`, `data/counterexample_results.json`, `data/calibration_records.csv`, `data/fresh_heldout_records.csv`, `data/fresh_per_source_summary.csv`, `data/fresh_source_footprints.csv`, `data/paired_source_uncertainty.csv`, `data/fresh_summary.json`
- **Publication Figures (`.png` + `.svg` pairs):** `ct_shared_input_verification/assets/fig1_native_decisions_by_regime.png`, `assets/fig2_attainable_matched_coverage.png`, `assets/fig3_counterexample_and_identifiability.png`
