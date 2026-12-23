# CT Depth Profile Texture Correspondence

## You

What independent evidence of texture correspondence survives shared signal in ONE CT depth profile?

The attached DEPTH_PROFILE_FIXTURES.txt contains exposed synthetic development controls and a standalone Python replay. Use it to check your interpretation. If execution is available, run it unchanged with NumPy and SciPy and report discrepancies before adapting it. Otherwise use its specification and label results as predictions. The program reproduces raw measurements. Historical decisions in its opening note came from a separate verifier. Do not infer their calibration from the replay.

The scientific target

Given a single noisy volume, masks, two candidate surface grids, interpolation operators and a frozen mapping proposed from disjoint context, decide whether there is evidence of corresponding latent texture. SUPPORT requires positive evidence of correspondence with median in-plane mapping error <=25 micrometers over a fixed set of original eligible target landmarks. CONTRADICT requires positive evidence of a displaced correspondence above 25. Unrelated tissue and noise-only targets have undefined displacement. ABSTAIN when correspondence or displacement cannot be established. A match alone does not identify a winding.

1. Establish the limit. In the attached logistic model, explain the difference between disjoint raw voxels and independent information about latent fields. Analyze the full available depth profile, including intervening planes, under noise covariance, blur, uncertain surface positions, common texture and possible third-layer interception. Construct indistinguishable worlds or a quantitative error bound, and state exactly what assumptions make them separable. Identify what can be estimated from a single scan, what needs external calibration and the smallest useful additional observation. Avoid extending two-plane impossibility arguments beyond their assumptions.

2. Compare two distinct ideas. Consider a noise-aware forward model profiling over admissible mixing and blur operators, and prediction of withheld depths or lateral patches from genuinely disjoint evidence against a shared-signal competitor. Include an always-abstain control. Seek an observable rule for when a decision is possible. Show how each method handles both the copied mean and smooth broad transitions while preserving genuine identity and observable small displacements. Test if the apparent gain is just abstention. Do not use a width cutoff learned from these fixtures.

3. Design the smallest decisive paired experiment. Use synthetic data only. Freeze the rule before testing new independent parents under distinct seeds. Keep each parent and its variants in one split. At inference hide labels, seed, case order, paired acquisitions, latent fields, true shifts, layer membership and true mixing parameters. Keep geometry, proposal, masks and noise identical across clean-signal interventions. Cross pitch, subvoxel phase and shift direction independently. Reverse direction on the same acquisition. Include 0, 18, 23, 24.5, 25, 25.5, 27 and 34 micrometer translations, unrelated pairs, pure and correlated noise, third layers, asymmetric clipping, tilted surfaces and unequal blur. A balanced subset with a stated rationale is fine.

Freeze landmark IDs before masking. Show original, eligible, retained and final fitted counts for both directions. Preserve missingness, distinguish full from partial interpolation support, track the complete footprint after smoothing and fitting, and calibrate any data-dependent selection. Treat the supplied eight worlds as exposed checks only. Keep them out of estimates of validation performance.

Return a concise decision rule, derivation, minimal CPU NumPy/SciPy code or executable pseudocode, falsification tests and ranked next measurement. Separate measured results from conjecture. If simulating, include complete calibration and test manifests with seed maps, versions, commands and per-source decisions. Give paired source-level uncertainty, correct retention, false support separately for wrong, unrelated and noise targets, false contradiction, abstention, and interval coverage by regime. Never count abstentions as accepts. A proved limitation with the minimum added evidence needed is a useful result. No private data, repository access, external files beyond the attachment, model training or paid compute.

- Attached: `uploads/DEPTH_PROFILE_FIXTURES.txt`

## Workbench

The calibration prototype across all 34 synthetic intervention regimes on 8 fresh independent calibration parents is running in the background; awaiting completion to review regime-level calibration diagnostics and timing.

## Workbench

The refined calibration benchmark across all 38 intervention regimes is running in the background; awaiting completion to verify bias reduction, interval coverage, and runtime.

## Workbench

The final aggregation, parent-cluster bootstrap analysis, falsification suite, and exposed-fixture checks are running in the background; I will continue once the job finishes.

## Workbench

### Verdict & Headline Findings

**Unchanged replay check (`uploads/DEPTH_PROFILE_FIXTURES.txt`):** Ran unchanged under Python 3.12.16, NumPy 2.3.5, and SciPy 1.18.1 with **zero discrepancies**: `PASS | 8 reused worlds | 144 rows | central invariance and clipping checked` (all 4 anchor triples matched within `atol=6e-6`; clipping verified at `170/384` full-support landmarks for pitch 8.640 μm and `126/332` full vs. `146/332` 99%-weight landmarks for pitch 9.362 μm).

**What survives shared signal in ONE 12-plane CT depth profile ($z_k \in \{-5.5, \dots, +5.5\}$ voxels):**
1. **Disjoint raw voxels $\ne$ independent latent information, but two-plane impossibility does not generalize to 12 planes.** On two outer planes ($z=\pm 1.75$), shared even-mode signal $M=(A+B)/2$ induces spurious zero-lag correlation on unrelated tissue and shrinks naive shift estimates to $\hat{\Delta}_{\text{naive}} \approx \bar{g}_{\text{out}}\Delta$ (inward bias **$-7.79\,\mu\text{m}$** at $w=1.0$, **$-14.81\,\mu\text{m}$** at $w=2.0$, **$-17.94\,\mu\text{m}$** at $w=3.0$ for true $\Delta=25\,\mu\text{m}$). Using all 12 planes lifts per-pixel odd-mode SNR 11× at $w=3.0$ (`7.04` vs. `0.63`), exposes non-monotone copies (`copied_mean`, `copy_A/B`) and rank-3 third layers across intervening planes, and recovers continuous shifts for $\|\boldsymbol{\Delta}\| \gtrsim 12\,\mu\text{m}$ at profiled CRLB **$0.16\text{--}0.18\,\mu\text{m}$** without knowing $w$, $z_0$, or tilt.
2. **Exact single-scan limits (proved & falsified).** Without an external upper bound $w_{\max}$ on axial transition width (e.g., $w_{\max} \le 6$ voxels from CT PSF calibration), true zero-shift identity (`true0`) is information-theoretically inseparable from broad-PSF unrelated tissue (`Bretagnolle–Huber` minimax lower bound $\alpha+\beta \ge 0.350$ at $w=20$ and $\ge 0.796$ at $w=40$ under white noise; $\ge 0.604$ and $\ge 0.890$ under AR(1) $\rho_z=0.5$). Static common texture $C$, full-depth copied means, and unconstrained axial noise covariance $\boldsymbol{\Sigma}_z$ produce exact 12-plane indistinguishability. A local match alone never identifies a winding.
3. **Independent blind test ($N=32$ new parents $\times$ 35 interventions = 1,120 forward + 1,120 reverse blind cases/method; frozen after calibration on 16 disjoint parents; exposed 8 fixture worlds held strictly outside validation):**
   - **Zero false `SUPPORT`** across wrong shifts ($>25\,\mu\text{m}$), unrelated tissue, copied artifacts, third layers, pure/correlated noise, and severe clipping for both methods (`0.0% [0.0%, 0.0%]`).
   - **Gains are not just abstention.** Against `C0_AlwaysAbstain` (`0.0%` retention), `M1_ProfileForward` retains **97.5% [96.3%, 98.8%]** of core decidable cases (**96.2%** core `SUPPORT`, **99.5%** core `CONTRADICT`, **98.5%** selective accuracy, net utility **+0.892** [+0.806, +0.958]), outperforming model-free `M2_WithheldCrossPred` by **+14.2 percentage points** [+7.7, +21.7 pp] on core retention (`83.3% [75.6%, 89.6%]`, net utility **+0.802** [+0.706, +0.883]).
   - **Critical caveat & genuine method trade-off:** `M1_ProfileForward` incurred **3/32 (9.4%) false `CONTRADICT`** on strongly 3D-correlated noise (`corr_noise`, $\rho_z=0.6, \sigma_{\text{lat}}=1.1$) and abstained on `10/32` `shift0` cases, whereas `M2_WithheldCrossPred` had **0/32 (0.0%) false `CONTRADICT`** on `corr_noise` and **32/32 (100%) `SUPPORT`** on `shift0` (only 3/1,120 total errors, all at the exact $25.0\,\mu\text{m}$ boundary). Conversely, `M2` dropped to `50.0%` retention on `unequal_blur_valid18` (`-0.97 μm` bias) and `65.0%` on integer-aligned pitch `8.640 μm` grids (`phase=(0,0)`), where `M1` stayed at `100.0%` and `96.7%`.

---

### Part 1: Theoretical Limits & Separability Assumptions

Under $Y_k(\mathbf{x}) = (1-p_k)A(\mathbf{x}) + p_k B(\mathbf{x}) + \varepsilon_k(\mathbf{x}) = M(\mathbf{x}) + g_k D(\mathbf{x}) + \varepsilon_k(\mathbf{x})$ with $p_k = [1 + e^{-(z_k-z_0)/w}]^{-1}$ and $g_k = \tanh((z_k-z_0)/(2w))$:

- **Why 12 planes break the two-plane degeneracy for $\boldsymbol{\Delta} \ne \mathbf{0}$:** When $B(\mathbf{x}) = A(\mathbf{x}-\boldsymbol{\Delta})$, the even and odd modes obey the exact real-space spatial identity $D(\mathbf{x}) + D(\mathbf{x}+\boldsymbol{\Delta}) = M(\mathbf{x}+\boldsymbol{\Delta}) - M(\mathbf{x})$ (Fourier phase relation $\hat{D}(\boldsymbol{\omega}) = -i\tan(\boldsymbol{\omega}\cdot\boldsymbol{\Delta}/2)\hat{M}(\boldsymbol{\omega})$). For tiny shifts ($\Delta \ll 14\,\mu\text{m}$ wall width), $\tan(\boldsymbol{\omega}\cdot\boldsymbol{\Delta}/2) \approx \boldsymbol{\omega}\cdot\boldsymbol{\Delta}/2$ couples the unknown odd amplitude $c$ and shift $\Delta$ (`Fisher corr(Delta, c) = +0.975` at $\Delta=2\,\mu\text{m}$, inflating model-free CRLB to `0.718 μm` vs. parametric `0.320 μm`). Once $\Delta \ge 12\,\mu\text{m}$, wall-width nonlinearity breaks this degeneracy (`corr = +0.150` at $\Delta=25\,\mu\text{m}$), and both parametric and model-free CRLB converge to the oracle bound (`0.170–0.171 μm`).
- **What is estimable from one scan vs. needs external calibration:**
  - *Single-scan estimable*: Stationary AR(1) axial noise $(\hat{\sigma}_\varepsilon^2, \hat{\rho}_z)$ from the 9-D subspace orthogonal to top-3 axial singular vectors; lateral $P_{\text{eff}}$; rank-2 monotone vs. copy/third-layer violations; planar tilt $(z_0, t_y, t_x)$, $w \in [0.2, 6.0]$ (when $D \ne 0$), relative lateral blur $\sigma_b$, and $\boldsymbol{\Delta}$ for $\|\boldsymbol{\Delta}\| \gtrsim 12\,\mu\text{m}$.
  - *Requires external calibration*: (i) Axial PSF bound $w \le w_{\max}$ (mandatory to certify `true0` against unrelated tissue); (ii) Exclusion of static common-mode CT artifacts (ring/streak/beam-hardening) and full-depth copy defects; (iii) Global sheet continuity to map local correspondence to winding identity.

![Figure 1: Single-scan theoretical limits across axial transition width w and true in-plane shift Delta. Panel A compares 12-plane versus 2-plane per-pixel odd-mode SNR (sigma_eps = 0.45, Var(D) = 0.5) alongside the naive outer-plane shrinkage bias at 25 um. Panel B plots the exact Bretagnolle-Huber minimax error lower bound (alpha + beta) separating true0 from even-matched unrelated layers over P_eff = 60 effective spatial degrees of freedom under white (rho_z = 0.0) and AR(1) (rho_z = 0.5) axial noise. Panel C shows exact profiled Fisher-information CRLB (w = 1.5, N = 384 disk pixels, pitch = 8.640 um) for known (w, z0), profiled logistic (unknown w, z0), and model-free unknown odd scale c.](depth_profile_study/assets/fig1_theoretical_limits.png)

---

### Part 2 & Part 3: Frozen Decision Rules & Independent Test Performance

**Observable Decidability Rule (shared landmark & uncertainty gating):** Freeze original disk landmark IDs inside $R=95\,\mu\text{m}$ before masking (`384` at pitch `8.640 μm`, `332` at `9.362 μm`); retain only strictly full-support landmarks (`weight >= 1 - 1e-10`) and track exact spline/blur interior footprints (`final_fitted`). If retained fraction $\le 50\%$, the median over original eligible landmarks is unidentifiable $\implies$ immediate `ABSTAIN`. Otherwise, pass signal/model-validity gates (detailed below), compute calibrated 95% radial shift interval $[\mathrm{CI}_{\text{lo}}, \mathrm{CI}_{\text{hi}}]$, and output `SUPPORT` iff $\mathrm{CI}_{\text{hi}} \le 25.0\,\mu\text{m}$, `CONTRADICT` iff $\mathrm{CI}_{\text{lo}} > 25.0\,\mu\text{m}$, else `ABSTAIN`. Neither method uses any width cutoff learned from the exposed fixtures; only the single scalar `se_scale` was calibrated on the 16-parent calibration split (`M1: 1.065`, `M2: 2.318`, frozen SHA-256 `25a97fabbec66841f2b0ca43b55f9d5e40ce7224fdbfe9cfa13442f43812381d`).

| Independent Test Metric (Forward, $N=32$ parents, 95% parent-cluster CI) | `M1_ProfileForward` | `M2_WithheldCrossPred` | `C0_AlwaysAbstain` | Paired `M1 - M2` (95% CI) |
|---|---:|---:|---:|---:|
| Core decidable retention (`SUPPORT` + `CONTRADICT`) | **97.5%** [96.3, 98.8] | **83.3%** [75.6, 89.6] | 0.0% [0.0, 0.0] | **+14.2 pp** [+7.7, +21.7] |
| Core `SUPPORT` retention (0, 18, 23, mild clip, tilt, blur) | **96.2%** [94.1, 97.9] | **78.5%** [68.8, 87.2] | 0.0% [0.0, 0.0] | **+17.7 pp** [+8.3, +28.1] |
| Core `CONTRADICT` retention (27, 34, tilt, blur) | **99.5%** [98.4, 100.0] | **90.6%** [81.8, 96.4] | 0.0% [0.0, 0.0] | **+8.9 pp** [+3.1, +17.2] |
| False `SUPPORT` (wrong / unrelated / noise / severe clip) | **0.0%** [0.0, 0.0] | **0.0%** [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0 pp |
| False `CONTRADICT` (all non-contradict regimes) | **0.9%** [0.1, 1.8] | **0.3%** [0.0, 1.0] | 0.0% [0.0, 0.0] | — |
| Null/artifact target abstention (`unrelated`, copy, 3rd, noise, clip) | **99.4%** [98.8, 100.0] | **100.0%** [100.0, 100.0] | 100.0% [100.0, 100.0] | — |
| Selective accuracy (non-abstentions) / 95% CI coverage | **98.5%** / **91.3%** | **99.3%** / **92.2%** | N/A | Cov: -0.9 pp [-6.8, +4.1] |
| Net utility vs. `C0` (`+1` correct decidable, `-5` wrong decision) | **+0.892** [+0.806, +0.958] | **+0.802** [+0.706, +0.883] | 0.000 | +0.090 [-0.040, +0.223] |

*(Measured results above are strictly from the blind test split; never counting abstentions as accepts. Bidirectional pooled metrics over all 2,240 cases/method closely match: `M1` core retention `97.6%`, CI coverage `88.9%`; `M2` core retention `83.1%`, CI coverage `92.2%`.)*

![Figure 2: Independent blind test performance across 32 new parents (1,120 forward cases per method). Panel A shows SUPPORT (solid) and CONTRADICT (dashed) decision rates across the 8-shift ladder (0 to 34 um at w = 1.5). Panel B compares core retention, null-target abstention, and error rates with paired parent-cluster bootstrap 95% confidence intervals against the Always-Abstain control. Panel C contrasts M1 and M2 across stress regimes (broad w = 3.0, tilted surface, mild clipping, unequal lateral and axial blur, and 3D-correlated noise).](depth_profile_study/assets/fig2_method_comparison.png)

---

### Falsification Suite & Ranked Next Measurement

**Measured falsification checks (all executed on independent seeds):**
- **Blindness guard & case-order invariance (16 permutations):** `PASS` (exact bit-for-bit invariant outputs; inference receives only `(vol, mask, coords_A, coords_B, pitch_um, config)`).
- **Directional symmetry ($A \to B$ vs. $B \to A$, $N=1,120$ pairs):** `M1` = `97.14%` decision agreement, `100.0%` landmark-count symmetry, `0.2845 μm` median vector negation error; `M2` = `99.11%` agreement, `100.0%` count symmetry, `0.0000 μm` exact negation error.
- **Indistinguishable-world falsification (`SeedSequence([20260303, 3, 0..7])`, $n=8$, confirming Theorems 1 & 2):**
  - `unrelated_w40` (violating external $w_{\max}$): `M1` false `SUPPORT` = `5/8`, `M2` = `8/8`.
  - `full_depth_copied_mean` (constant across all 12 planes): `M1` false `SUPPORT` = `6/8`, `M2` = `8/8`.
  - `common_texture_80pct_unrel` (80% static common texture + 20% unrelated): `M1` false `SUPPORT` = `8/8`, `M2` = `0/8` (M2 catches the 20% odd-mode residual).
- **Exposed 8-world legacy checks (strictly separate from validation):** Zero errors across all 144 original rows and all extra controls (`clip_A/B`, `copy_A/B`, `w=0.25`) for both `M1` and `M2`.

**Ranked Next Measurements (minimum added evidence, ordered by marginal identifiability gain):**
1. **External CT axial PSF / edge-spread calibration ($w_{\max}$ and $\boldsymbol{\Sigma}_z$)** *(measured limit $\to$ smallest sufficient fix)*: Bounds $w \le w_{\max}$ to rigorously separate `true0` from broad-PSF unrelated tissue and supplies $\boldsymbol{\Sigma}_z$ directly to eliminate `M1`'s correlated-noise false contradictions.
2. **Split-half sinogram / repeat independent acquisition**: Yields $\varepsilon^{(1)} \perp \varepsilon^{(2)}$ at identical geometry, collapsing correlated-noise errors and single-scan SNR uncertainty to zero (conjecture: still cannot break static common-mode artifacts or full-depth physical mixing).
3. **Disjoint multi-patch & global sheet-continuity verification**: Breaks detector-fixed static common texture (rings/streaks) and is strictly required to elevate local texture correspondence into winding identification.
4. **Extended axial slab window ($|z| > 5.5$ voxels)**: Useful only when physical axial blur exceeds $w > 4$ voxels; increases odd-mode lever arm linearly with slab half-thickness.

:::details Concise Decision Rules, Executable Pseudocode & Calibration/Test Manifests
#### Minimal Executable Pseudocode (Full CPU NumPy/SciPy code in `depth_profile_verifier.py`)
```python
def decide(vol, mask, coords_A, coords_B, pitch_um, method, cfg):
    # 1. Fixed-landmark accounting (frozen original disk IDs, strict full support)
    orig, elig, full_mask, partial_cnt, legacy99_cnt = audit_landmarks(mask, coords_A, coords_B)
    if full_mask.sum() / max(elig, 1) <= 0.50:
        return "ABSTAIN", "insufficient_landmark_coverage"

    # 2. Estimate AR(1) axial noise from 9-D subspace orthogonal to top-3 axial singular vectors
    sigma2, rho_z, Sigma_z = estimate_axial_ar1_noise(vol, full_mask)
    if leading_whitened_eig(vol, Sigma_z, full_mask) <= cfg.sig_eig_factor * mp_upper_edge(full_mask):
        return "ABSTAIN", "no_significant_signal"

    if method == "M1_ProfileForward":
        # Fit planar-tilted 2-layer logistic model theta=(w, z0, ty, tx) via closed-form GLS
        theta_hat, gof_z, odd_z_c0 = fit_tilted_two_layer(vol, Sigma_z, full_mask)
        if gof_z > cfg.gof_z_max:
            return "ABSTAIN", "two_layer_model_violation"          # catches copied_mean, copy_A/B, 3rd layer
        if odd_z_c0 >= 2.2 and abs(theta_hat.z0) > 2.6:
            return "ABSTAIN", "interface_near_slab_boundary"
        # Profile over LR <= 5.99 set of (w in [0.2, 6.0], relative lateral blur sigma_b in {-1.1..+1.1})
        ci_lo, ci_hi, rho_opt, unexpl = profile_shift_and_sandwich_ci(
            vol, Sigma_z, theta_hat, full_mask, pitch_um, se_scale=cfg.se_scale
        )  # tracks exact cubic-shift + Gaussian-blur interior footprint -> n_final_fitted
        if rho_opt < cfg.rho_min or unexpl > cfg.max_unexpl_frac:
            return "ABSTAIN", "no_correspondence_or_shared_signal_only"

    elif method == "M2_WithheldCrossPred":
        # Strictly disjoint reflection-symmetric plane split: P1={0,2,4,7,9,11}, P2={1,3,5,6,8,10}
        # 4-fold spatially disjoint quadrant CV: constant vs isotonic PAVA vs unrestricted 6-plane
        r2_excess, delta_r2_nonmono = cv_monotone_rank2_gate(vol, full_mask)
        if r2_excess < cfg.min_r2_excess or delta_r2_nonmono > cfg.max_delta_r2_nonmono:
            return "ABSTAIN", "nonmonotone_or_third_layer_violation"
        # Branch B (zero-shift identity) vs Branch A (real-space antisymmetric phase prediction vs Delta=0)
        if odd_cross_z(vol, P1, P2) < cfg.z_odd_id_max and best_oos_gain(vol, P1, P2) < cfg.max_id_r2_gain:
            return "SUPPORT", "withheld_depth_identity_confirmed"  # requires external w_max=6.0
        ci_lo, ci_hi, oos_gain, oos_r = antisym_oos_shift_and_jackknife_ci(
            vol, P1, P2, full_mask, pitch_um, se_scale=cfg.se_scale
        )
        if oos_gain < cfg.min_oos_gain or oos_r < cfg.min_oos_r:
            return "ABSTAIN", "failed_oos_vs_shared_signal"

    if ci_hi <= 25.0: return "SUPPORT", "correspondence_within_25um"
    if ci_lo > 25.0:  return "CONTRADICT", "displaced_correspondence_gt_25um"
    return "ABSTAIN", "interval_straddles_25um"
```

#### Calibration & Test Manifest Summary
- **Versions:** Python `3.12.16`, NumPy `2.3.5`, SciPy `1.18.1`.
- **Seed Maps:** Exposed legacy checks `[1060000, 10601, 0..7, 0]` (never used in calibration/test); Calibration `[20260101, 1, 0..15]` (16 parents, permutation seed `[20260101, 999, worker]`); Independent Test `[20260202, 2, 0..31]` (32 parents, permutation seed `[20260202, 999, worker]`); Indistinguishable-world falsification `[20260303, 3, 0..7]`.
- **Calibration ($n=304$ identifiable forward cases):** `M1` `q95_ratio = 1.0653 -> se_scale = 1.065` (cal coverage `95.9% [91.7%, 99.1%]`); `M2` `q95_ratio = 2.3181 -> se_scale = 2.318` (cal coverage `95.0% [91.6%, 97.8%]`). Frozen config SHA-256: `25a97fabbec66841f2b0ca43b55f9d5e40ce7224fdbfe9cfa13442f43812381d`.
- **Commands Executed:**
  1. `python3 -u uploads/DEPTH_PROFILE_FIXTURES.txt`
  2. `python3 -u depth_profile_study/run_experiment.py --worker-precal --n-cal 16` (8 parallel workers) $\to$ `--reduce-precal <shard_dir>`
  3. `python3 -u depth_profile_study/run_experiment.py --worker-frozen --n-cal 16 --n-test 32` (16 parallel workers) $\to$ `--reduce-final <shard_dir>`

#### Selected Regime Breakdown & Landmark Accounting (Independent Test, Forward, $N=32$ Parents)
| Regime (Truth, $\Delta_{\text{true}}$) | M1 Rate (S / C / A) | M1 Cov / Bias ($\mu\text{m}$) | M2 Rate (S / C / A) | M2 Cov / Bias ($\mu\text{m}$) |
|---|---:|---:|---:|---:|
| `shift0` (SUPPORT, 0.0) | 68.8% / 0% / 31.3% | 95.5% / +0.00 | 100% / 0% / 0% | 100% / 0.00 |
| `shift18_w1.5` (SUPPORT, 18.0) | 100% / 0% / 0% | 93.8% / -0.08 | 84.4% / 0% / 15.6% | 90.6% / -0.38 |
| `shift18_w3.0` (SUPPORT, 18.0) | 96.9% / 0% / 3.1% | 90.3% / +0.09 | 81.3% / 0% / 18.8% | 84.4% / -0.68 |
| `shift23_w1.5` (SUPPORT, 23.0) | 100% / 0% / 0% | 96.9% / -0.05 | 68.8% / 0% / 31.3% | 93.8% / +0.01 |
| `shift24.5_w1.5` (SUPPORT, 24.5) | 75.0% / 0% / 25.0% | 90.6% / -0.03 | 3.1% / 0% / 96.9% | 93.8% / +0.10 |
| `shift25_w1.5` (Boundary, 25.0) | 9.4% / 6.3% / 84.4% | 84.4% / -0.06 | 0% / 3.1% / 96.9% | 96.9% / +0.12 |
| `shift25.5_w1.5` (CONTRADICT, 25.5) | 0% / 62.5% / 37.5% | 93.8% / -0.02 | 0% / 21.9% / 78.1% | 93.8% / +0.16 |
| `shift27_w1.5` (CONTRADICT, 27.0) | 0% / 96.9% / 3.1% | 84.4% / -0.02 | 0% / 75.0% / 25.0% | 93.8% / +0.16 |
| `shift34_w1.5` (CONTRADICT, 34.0) | 0% / 100% / 0% | 87.5% / -0.06 | 0% / 93.8% / 6.3% | 81.3% / -0.28 |
| `tilted_valid18` / `wrong34` | 100% S / 100% C | 93.8% / 90.6% | 81.3% S / 90.6% C | 96.9% / 90.6% |
| `unequal_blur_valid18` / `wrong34` | 100% S / 100% C | 90.6% / 100% | 50.0% S / 90.6% C | 93.8% / 90.6% |
| `clip_A/B_mild18` (~308–318 fitted) | 100% / 0% / 0% | 90.6% / -0.07 | 81.3% / 0% / 18.8% | 93.8% / -0.37 |
| `clip_A/B_severe` (126–159/332–384) | 0% / 0% / 100% | N/A | 0% / 0% / 100% | N/A |
| `unrelated`, `copied_mean`, `copy_A/B`, `third_layer`, `pure_noise` | 0% / 0% / 100% | N/A | 0% / 0% / 100% | N/A |
| `corr_noise` (ABSTAIN) | 0% / 9.4% / 90.6% | N/A | 0% / 0% / 100% | N/A |

**Bidirectional landmark medians (`Orig / Elig / Outer Full / Outer Partial / Outer >=99% / Retained / Fitted`):**
- Pitch `8.640 μm`: unclipped `384 / 384 / 384 / 0 / 384 / 384 / 384` (both dirs); `clip_A/B_mild18` `384 / 384 / 336 / 16 / 344 / 336 / 308` (fwd) & `318` (rev); `clip_A/B_severe` `384 / 384 / 159 / 22 / 159 / 159 / 159` (both dirs).
- Pitch `9.362 μm`: unclipped `332 / 332 / 332 / 0 / 332 / 332 / 332` (both dirs); `clip_A/B_mild18` `332 / 332 / 305 / 13 / 305 / 305 / 282` (both dirs); `clip_A/B_severe` `332 / 332 / 126 / 20 / 136 / 126 / 126` (both dirs).
:::

---

### Saved Deliverables (Files Panel)
- **Full Technical Report**: @depth_profile_study/depth_profile_correspondence_report.md
- **CPU NumPy/SciPy Verifiers & Paired Harness**: @depth_profile_study/depth_profile_verifier.py, @depth_profile_study/run_experiment.py
- **Frozen Configs & Complete Manifests**: @depth_profile_study/data/frozen_configs.json, @depth_profile_study/data/calibration_manifest.json, @depth_profile_study/data/test_manifest.json
- **Per-Source Decisions, Regime Summary & Exposed Fixture Checks**: @depth_profile_study/data/calibration_decisions.csv, @depth_profile_study/data/test_decisions.csv, @depth_profile_study/data/test_regime_summary.csv, @depth_profile_study/data/exposed_fixture_checks.csv
- **Figures (`.png` + `.svg`)**: @depth_profile_study/assets/fig1_theoretical_limits.png, @depth_profile_study/assets/fig2_method_comparison.png
