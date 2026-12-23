<!-- Vendored from Google Labs Co-Scientist (Science Workbench) -->
<!-- Project: https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9 -->
<!-- Thread: 3379a149-9e34-4123-8f20-9b5a526ea220 -->
<!-- Source artifact: phase2_ink_tournament/PHASE2_TOURNAMENT_REPORT.md -->

### Executive Summary & Deliverables

The Phase-2 mathematical & architectural hypothesis tournament is complete, verified against your Turn-1 code_blockscoscientist_operators.py stack across `fp32`, `bf16`, and `fp16` precision regimes (zero step-0 NaNs/Infs, strict `< 16 GB` VRAM), and saved to:

- Drop-In PyTorch Module: code_blocksphase2_operators.py (standalone & drop-in compatible with `PhysicsRadiometricNormalizer` / `ScrollAnchorStats`, `(B, C, D, H, W)` inputs, all unit & AMP stress checks passing).

- Full Derivations, Proofs, Ablation Matrix & Promotion Gates: markdownPHASE2_TOURNAMENT_REPORT.md.

- Operator Physics & Numerical Diagnostics: imagephase2_operator_diagnostics.png (imagephase2_operator_diagnostics.svg).

Anti-Toy-Data Discipline: All numerical checks below strictly validate operator mathematics, geodesic barrier attenuation, rotational equivariance, constant-logit saddle avoidance, optical MTF transfer, and `fp16` stability. Zero synthetic data is used for training or claiming ink accuracy; all performance claims are structured as falsifiable gates on real held-out Herculaneum scrolls (`PHerc. 0841 w00`, `PHerc. 1447 w058/w060`, `PHerc. 0814`, `PHerc. 0009B`, Blank Papyrus, and Elai's 3D evaluator) strictly outside reserved top-1/3 Z ranges (`floor(2*Z/3)`) and without leaked `DINOVOL v3 9.6 µm` checkpoints (`#2946`).

### 1. Ranked Hypothesis Tournament & Key Mathematical Findings

CopyExpand

| Challenge | Rank #1 Winner (Adopted) | Key Rejected / Runner-Up Alternatives | Verified Operator Evidence |
| --- | --- | --- | --- |
| 1A. Anti-Bleed & Asymmetric Recto Locking | `AntiBleedSurfaceLockLSEPool` (`NormalRayAirBarrier` + Asymmetric Split-Gaussian Prior + `BarrierWeightedLogSumExpZPool` + `backproject_recto_3d`) | Rejected: Hard air-valley truncation (breaks under `±1.5 vx` snap jitter and erases the `d = -1` Paganin relief fringe, reproducing Elai's `-0.060` `recto_AUC` drop). Runner-up: Asymmetric prior without density barrier (kept as fallback when raw `I_u8` is absent). | Dual-wrap `+2.5` decoy bleed cut `24,044×` (`0.5632 -> 0.000023`); target recto peak `T=1.000`, `d=-1` Paganin fringe preserved (`T=0.954`); `+2 vx` snap jitter recovered (`z_core=9.89`, `target=0.8872`, `adj=0.000160`); 3D gate `g(target)=0.896`, `g(air)=0.0000`, `g(adj)=0.000000`. |
| 1B. Resolution, Norm & Equivariance | Training: `SteerableSO2Stem3D` ($C_8$ continuous circular harmonics, asymmetric $K_z=3$, `2,977` params) + `EB-Dual`/`EB-Phys3` + `BatchNorm`/EMA. Zero-Retrain Plugin: `FiberAxisCanonicalizer` (bandpass 4-fold Fourier weave tensor $Q_4^{\text{FFT}}$). | Rejected: Literal pre-3D `4×` upsample + `InstanceNorm` (`4.250 GB` for one 3D layer at `B=16` -> OOMs `16 GB`; `InstanceNorm` re-introduces air-fraction drift & blank-patch variance inflation). Rejected: Spatial 2-fold & 4-fold gradient tensors (proven mathematical failure on orthogonal weaves). Conditional: Post-Z-pool `2×` subpixel upsample (`0.0625 GB`). | `SteerableSO2Stem3D` cuts relative L2 drift `7.0×` at `45°` (`0.4616 -> 0.0656`) and `27.7×` at `90°` (`0.8000 -> 0.0289`) with `1.062 GB` pre-pool activation. $Q_4^{\text{FFT}}$ achieves `0.000°` mean/max weave angle error and `0.991` coherence vs `0.0001` for 2-fold $J$. |
| 2A. Thin-Stroke Topology + Hard-Neg Loss | `AMbLSClDiceLoss` (auto outer-halo exclusion + thick-label positive-rim BCE attenuation `0.45` + positive-sample-gated `fp32` `SoftClDice` + dual training-only warmup `lam_hn: 0->0.35`, `lam_cl: 0->0.25`) | Rejected: Un-gated batch `SoftClDice` or standard Soft-Dice (blank-patch division instability, thin-stroke bloat on thick human labels, `fp16` sum overflow). | Strictly opposite centerline vs background gradients at constant-logit minimum (`-6.03e-4 < 0` vs `+1.2e-5 > 0`, `2.7×` stronger escape pull than BCE); exact 6-decimal `eval()` step-invariance (`1.680833` at steps `0/500/3000`); zero NaNs on `fp16` `z=±30` & 100%-blank batches. |
| 2B. Real-CT `2.4->9 µm` PSF Transfer | `Native9umPSFTransferAug` (pre-normalizer excess 3D Gaussian $\sigma_{xy}\sim\mathcal{U}(0.45,0.85)$ px + $\sigma_z\sim\mathcal{U}(0.20,0.55)$ + correlated Poisson-Gaussian + faint z-coherent ring arcs, gated by `is_pooled_highres`, zero Z-flip) | Rejected: Post-normalizer blur (fails to attenuate Paganin $-\partial^2/\partial z^2$ & boundary relief authentically) or synthetic papyrus generation (`@sean`'s rule). | Passband ($f \le 0.35$ cycles/vx) empirical vs analytical Gaussian MTF MAE = `0.00601` (full-band `0.02518`, matching discrete Nyquist sampling at $\sigma=0.65$ px). |
| 2C. Checkpoint Gate & Weight Averaging | `PostWarmupCheckpointGate` (`step >= 800`, composite `0.5*AUPRC + 0.3*clDice + 0.2*(1-BlankFPR)`) + `MultiSnapshotSWA` (post-warmup bias-corrected `EMA(0.995)`, 5 tail snapshots `[1800..3000]` averaged in `fp64` + 64-batch `recalibrate_bn_stats`) | Rejected: Un-gated `val_loss` selection (fired at step 500 in Wave 3, losing `0.125` AUPRC) or naive cross-architecture/cross-seed weight averaging. | Blocks step-500 selection; verifies finite recalibrated BN statistics across averaged trajectory snapshots; pairs `EB-Dual` and `EB-Phys3` cleanly via calibrated 50/50 probability/logit ensembling. |

#### Three Non-Obvious Physical Traps Caught & Solved During Mathematical Verification

- LSE-Branch Neighbor Bleed Leak: In Turn-1 `surface_lock_lse`, upgrading only `SurfaceLockAttnZPool` leaves `LogSumExpZPool` un-gated across all $D$ slices, leaking `-d` neighbor-wrap features straight into the 2D decoder. `BarrierWeightedLogSumExpZPool` injects the normalized log-prior + log-transmittance $\tilde{\ell}(z) = \ell(z) - \max_{z'}\ell(z')$ inside `fp32` `logsumexp` with zero constant-offset bias and zero `log(0)` underflow.

- Symmetric Snap-Window Neighbor-Verso Capture (`@Forrest` Warning) & Thickness-Dependent Fringe Attenuation: A symmetric `±2 vx` sheet-core search jumped onto a brighter `-d` adjacent wrap (`adj = 0.849`) under `+2 vx` mesh jitter, while a fixed `|z - z_core|` halo over-attenuated the `d = -1` Paganin fringe (`T = 0.137`) on thick slabs. Constraining the core search asymmetrically (`recto_snap_radius=1, snap_radius=2`) and gating deep-air spill purely by geodesic barrier distance $\bar{B}(z)$ fixed both simultaneously (`T(fringe)=0.954`, `+2 vx` jitter `adj=0.000160`).

- 45° Sign Flip of Spatial 4th-Order Gradient Moments on Cross-Hatched Papyrus: While a 2-fold structure tensor cancels orthogonal recto+verso fibers (`coh = 0.0001`), spatial 4th-order gradient moments suffer a destructive cross-term sign flip ($\mathbb{E}[\sin^4 u - 6\sin^2 u \sin^2 v + \sin^4 v] = -\tfrac{3}{4} < 0$, causing an exact `45.02°` error!). Moving to the bandpass 4-fold Fourier Power Spectrum $Q_4^{\text{FFT}}$ ($\lambda \in [4.0, 20.0]\text{ px}$) eliminates cross-terms by FFT linearity (`mean/max err = 0.000°`, `coh = 0.991`).

download Download
expand_content Expand
Figure 1: Quantitative mathematical and numerical verification of Phase-2 operators across dual-wrap geodesic anti-bleed gating (Panel A), C8 circular-harmonic rotational equivariance and Q4-FFT weave recovery (Panel B), saddle-free centerline-vs-background gradient separation under AMbLS-clDice (Panel C), and real-CT 2.4-to-9 um optical MTF transfer at sigma_xy = 0.65 px (Panel D).

### 2. Falsifiable 5-Run Real-Scroll Ablation Matrix (`13.9 CU <= 15 CU`, `<= 10.8 GB < 16 GB` VRAM)

All runs train on strictly prize-legal embargoed real 9 µm-signal scrolls (`z < floor(2*Z/3)` on all 13 GP scrolls; zero `0841`/`1447`/`0814`/`0009B` training pixels; zero `DINOVOL v3 9.6 µm` weights; zero Z-flip), `patch_size=[17, 128, 128]`, `batch_size=16`, `3,000` steps, `fp16` AMP, `AdamW`, `PostWarmupCheckpointGate(step >= 800)` + `MultiSnapshotSWA(1800..3000)` + 64-batch BN recalibration. Pre-check (`0.2 CU`): evaluate `FiberAxisCanonicalizer` ($Q_4^{\text{FFT}}$) + `C4` TTA + `@OBCD` depth-spread guard zero-retrain on existing Run 4/5 checkpoints.

CopyExpand

| Run | Radiometry | 3D Stem & Z-Pooler | Loss & Real-CT Aug | Est. CU / VRAM | Falsification Target |
| --- | --- | --- | --- | --- | --- |
| P2-0 | `EB-Phys3` (`C=3`) | Std `Conv3d` + Turn-1 `surface_lock_lse` | Turn-1 `AMbLS-HN` + No Z-Flip + Post-Warmup SWA | `2.3 CU` / `5.8 GB` | Control baseline on expanded prize-legal corpus. |
| P2-1 | `EB-Phys3` (`C=3`) | Std `Conv3d` + `AntiBleedSurfaceLockLSEPool` | Same as `P2-0` | `2.5 CU` / `6.4 GB` | Must cut Elai `nbr_bleed` & `air_spill` `>= 50%` with `>= 0.00` `recto_AUC` delta. |
| P2-2 | `EB-Phys3` (`C=3`) | Same as `P2-1` | `AMbLSClDiceLoss` + `Native9umPSFTransferAug` | `2.7 CU` / `6.8 GB` | Must lift `0841` `clDice` (`>= +0.030`) & `1447` AUC (`>= +0.025`), Blank FPR `<= 5.0%`. |
| P2-3 | `EB-Phys3` (`C=3`) | `SteerableSO2Stem3D` ($C_8$) + `AntiBleedSurfaceLockLSEPool` | Same as `P2-2` | `3.1 CU` / `8.9 GB` | Head-to-head vs `P2-2 + Q4^FFT` canonicalizer on `45°`-tilted crops & `0841`/`1447`. |
| P2-4 | `EB-Dual` (`C=2`) | Winner stem (`P2-2`/`P2-3`) + `AntiBleedSurfaceLockLSEPool` (+ optional post-Z-pool `2×` if `clDice` lags) | Same as `P2-2` | `3.1 CU` / `8.4–10.8 GB` | Intact-scroll `EB-Dual` partner for calibrated 50/50 Track A & B ensemble with `P2-3`. |

### 3. Exact Quantitative Promotion Gates (Track A & Track B)

CopyExpand

| Evaluation Suite | Metric | Hard Single-Model / Ensemble Promotion Gate |
| --- | --- | --- |
| Held-Out `PHerc. 0841 w00` (`jamiejmann`) | `ROC-AUC` / `clDice` | `AUC >= 0.900` & `clDice >= 0.720` (Ensemble target: `>= 0.925` / `>= 0.760`) |
| Held-Out `PHerc. 1447 w058 / w060` | Zero-Shot `ROC-AUC` | `w058 >= 0.83` & `w060 >= 0.78` (Ensemble target: `>= 0.86` / `>= 0.81`) |
| Unseen `PHerc. 0814` (L2 `8.00 µm`) | `AUPRC` / `AUROC` | `AUPRC >= 0.42` & `AUROC >= 0.65` (`>= +0.025` over `P2-0` control) |
| Blank-Papyrus Control (`282,624 px`) | `FPR@0.5` | `FPR@0.5 <= 4.0%` (hard ceiling `5.5%`; zero regression vs Run 4's `5.00%`) |
| Elai 3D Anti-Bleed (`0009B` / GP `256³`) | `recto_AUC`, `nbr_bleed`, `leak`, `air_spill` | `recto_AUC >= max(P2-0, 0.75)`, `nbr_bleed <= 0.15`, `leak <= 0.15`, `air_spill <= 0.12` |
| Track A `incrop-3d-ink` (`atlas-mini-h-allowed`) | 3D Crop AUC & Runtime | `0841 >= 0.88`, `1447 >= 0.83`, `<= 15 s/cube`, `<= 8 GB` VRAM, `>= 10` consecutive letters in `>= 5` GP scrolls (outside training Z) |
| AMP & Pipeline Integrity | Overflows / NaNs | `0` AMP overflows, `0` step-0 NaNs, post-SWA BN recalibration verified, `100%` unit-test pass |

---

# Phase-2 Mathematical & Architectural Hypothesis Tournament (Dec 2026 → Jan 2027)

Targets:

- Track A ($150,000 3D Ink Detection Prize, Jan 10, 2027): Crop-local (`<= 2.5 mm` / `256³`) 3D CT ink detection without global scroll segmentation, pairing prize-legal `atlas-mini-h-allowed` local surfaces + parabola peak refinement + auto-umbilicus with a calibrated anti-bleed 3D-to-2.5D reader under strict `floor(2*Z/3)` top-1/3 Z holdout across all 13 Grand Prize 8–9 µm scrolls.

- Track B ($20,000 Jan Monthly Progress Prize, Jan 31, 2027 & Private $50,000 `PHerc. Paris. 4` Title): Open-sourced upgrade to `vesuvius-ink-diagnostics` / `ink_9um` (`aligned21`), benchmarked zero-shot on held-out `PHerc. 0841 w00` (`ROC-AUC` + `clDice`), `PHerc. 1447 w058/w060`, `PHerc. 0814`, Blank Papyrus FPR@0.5, and Elai's 3D anti-bleed evaluator (`recto_AUC`, `nbr_bleed`, `leak`, `air_spill`).

Drop-In Implementation: `phase2_ink_tournament/phase2_operators.py` (compatible with `coscientist_operators.py`, verified in `fp32`/`bf16`/`fp16`, zero step-0 NaNs, `< 16 GB` VRAM).Diagnostic Verification Figure: `phase2_ink_tournament/phase2_operator_diagnostics.png` (`.svg`).

Anti-Toy-Data Discipline (`@sean`'s Rule): Every numerical check in `phase2_operators.py` and `phase2_operator_diagnostics.png` strictly verifies operator mathematics, numerical stability, rotational equivariance, geodesic barrier physics, and optical MTF accuracy. Zero synthetic data is used for training or claiming ink accuracy; all scientific hypotheses below are explicitly falsifiable on real held-out Herculaneum scrolls outside reserved top-1/3 Z ranges (`floor(2*Z/3)`) and without leaked `DINOVOL v3 9.6 µm` checkpoints (`#2946`).

## 1. Ranked Hypothesis Tournament

### Challenge 1A — Adjacent-Wrap Anti-Bleed & Asymmetric Recto Surface-Locking

| Rank | Hypothesis | Mechanism | Strengths | Failure Mode / Verdict |
| --- | --- | --- | --- | --- |
| #1 (WINNER) | H1A-3: Differentiable Geodesic Air-Valley Barrier + Asymmetric Split-Gaussian Prior + Barrier-Weighted LSE (`AntiBleedSurfaceLockLSEPool`) | Exact $O(D)$ midpoint prefix sum of effective air + pressed-seam density strictly between an asymmetric sheet core $z_c$ (`recto_snap=1, verso_snap=2`) and every slice $z$, paired with split-Gaussian prior ($\sigma_{\text{recto}}=2.5, \sigma_{\text{verso}}=4.5$), thickness-invariant deep-air spill gate, and barrier-weighted `LogSumExpZPool`. | Preserves target recto peak ($T=1.000$) and immediate 1-vx Paganin relief fringe ($T=0.954$) while crushing adjacent `-d` wrap bleed `24,044×` (`0.5632 -> 0.000023`) and recovering `+2 vx` snap jitter (`target=0.8872, adj=0.000160`). Also closes the LSE-branch bleed leak. | ADOPT (Primary Track A & B). Only `2,392` params (vs `1,651` Turn-1). Requires consistent normal orientation (`auto-umbilicus` + `@OBCD` spread check). |
| #2 (Runner-Up) | H1A-4: Learned Asymmetric Depth Prior Only (No Density Barrier) | Disables Z-flip + replaces symmetric $\sigma=4.5$ prior with learnable $\sigma_{\text{recto}}=2.5, \sigma_{\text{verso}}=4.5$ and signed offset feature $\tilde{d}$. | Zero dependency on `I_u8` or `tau_otsu`; handles general recto/verso polarity (`Jmsteph` `+0.055` AP). | Cannot distinguish a target thick sheet ($d=-3$) from a tight adjacent wrap separated by a 2-vx air gap at $d=-4$. Retain as automatic fallback when raw `I_u8` is omitted. |
| #3 (Baseline) | H1A-1: Turn-1 Symmetric `SurfaceLockAttnZPool + LogSumExpZPool` (Runs 4/5) | Symmetric $\sigma=4.5$ prior; unweighted `LogSumExpZPool`. | Proven 0/100 AMP overflows, `-93.8%` blank FPR on flat crops. | Symmetric penalty at $d=-5$ is only $-0.62$ nats, and unweighted `LogSumExpZPool` leaks `-d` wrap ink directly into the 2D decoder (`56.3%` neighbor capture under `+2.5` decoy). |
| #4 (REJECTED) | H1A-2: Hard First-Minimum Air-Valley Truncation | Walk outward from $z_0$, hard-zero slices past first $I(z) < \tau_{\text{otsu}}$. | Cuts `air_spill` and `nbr_bleed`. | Non-differentiable, breaks under $\pm 1.5\text{ vx}$ snap jitter, and erases the $d=-1$ Paganin relief fringe—reproducing Elai's `-0.060` `recto_AUC` drop (`0.638 -> 0.578`). |

#### Mathematical Derivation of `NormalRayAirBarrier` & `BarrierWeightedLogSumExpZPool`

Let $I_{\text{sm}}(z, y, x) = G_{\sigma_{xy}=1.2} * I(z, y, x)$ be the laterally smoothed raw CT subvolume in `[0, 255]`, with scroll-level anchors $(\tau_{\text{otsu}}, \sigma_g)$ from `ScrollAnchorStats` (immune to per-patch air-fraction z-score drift). Let `recto_side="neg"` define the canonical coordinate $d = z - z_c$ where $d < 0$ faces the inter-sheet air gap and adjacent inner wrap (matching Elai's `-d` neighbor-bleed convention).

- Asymmetric Sheet-Core Re-Centering (Preventing Neighbor-Verso Capture):Define the asymmetric search window $\mathcal{K} = [z_0 - r_{\text{recto}},\, z_0 + r_{\text{verso}}]$ with $r_{\text{recto}} = 1, r_{\text{verso}} = 2$. Compute soft core weights:

$$
w_c(k) = \operatorname{softmax}_{k \in \mathcal{K}}\!\left(\frac{I_{\text{sm}}(k) - \tau_{\text{otsu}}}{\sigma_g} - \alpha_k (k - z_0)^2\right), \quad \alpha_k = \begin{cases} 0.45 & k < z_0\text{ (air side)} \\ 0.12 & k \ge z_0\text{ (sheet interior)} \end{cases}
$$

 with continuous core $z_c = \sum_{k \in \mathcal{K}} k\,w_c(k)$ and core density $I_{\text{core}} = \sum_{k \in \mathcal{K}} I_{\text{sm}}(k)\,w_c(k)$.Why asymmetric? Under a `+2 vx` snap jitter (mesh lands 2 vx into the air gap), a symmetric window $[-2, +2]$ reaches $z_0 - 2$ (the brighter adjacent wrap!) and locks onto the wrong sheet (`adj_bleed = 0.849`). Constraining $r_{\text{recto}} = 1$ eliminates neighbor capture (`z_core = 9.89`, `target = 0.887`, `adj_bleed = 0.00016`).

- Effective Air & Pressed-Seam Density $a_{\text{eff}}(z)$:With $\tau_v = \tau_{\text{otsu}} + 0.25\,\sigma_g$ and $T_{\text{air}} = \max(0.35\,\sigma_g, 2.0)$:

$$
a_{\text{air}}(z) = \sigma\!\left(\frac{\tau_v - I_{\text{sm}}(z)}{T_{\text{air}}}\right), \qquad c_{\text{pap}} = \sigma\!\left(\frac{I_{\text{core}} - \tau_v}{T_{\text{air}}}\right)
$$

$$
a_{\text{dip}}(z) = c_{\text{pap}}\,\sigma\!\left(\frac{(I_{\text{core}} - 1.25\,\sigma_g) - I_{\text{sm}}(z)}{T_{\text{air}}}\right), \qquad a_{\text{eff}}(z) = 1 - (1 - a_{\text{air}}(z))\big(1 - 0.55\,a_{\text{dip}}(z)\big)
$$

 Thus both open air gaps ($I < \tau_v$) and tightly pressed inter-sheet seams ($1.25\,\sigma_g$ local dip below $I_{\text{core}}$) contribute to barrier opacity.

- Exact $O(D)$ Midpoint-Cumsum Geodesic Barrier:Let $A_{\text{mid}}(z) = \sum_{s=0}^{z} a_{\text{eff}}(s) - \tfrac{1}{2}a_{\text{eff}}(z)$. Then the exact air strictly between anchor $k$ and slice $z$ is:

$$
B(z; k) = \operatorname{ReLU}\!\Big(|A_{\text{mid}}(z) - A_{\text{mid}}(k)| - \tfrac{1}{2}\big(a_{\text{eff}}(z) + a_{\text{eff}}(k)\big)\Big), \qquad \bar{B}(z) = \sum_{k \in \mathcal{K}} w_c(k)\, B(z; k)
$$

Theorem 1 (Thickness-Invariant Recto Fringe Preservation): For any papyrus slab $z \in [z_{\text{recto}}, z_{\text{verso}}]$ with $a_{\text{eff}}(z) \approx 0$ and anchor $z_c \in [z_{\text{recto}}, z_{\text{verso}}]$, the immediate air-side Paganin relief fringe at $z = z_{\text{recto}} - 1$ satisfies $\bar{B}(z_{\text{recto}} - 1) \approx 0$ regardless of sheet thickness.Proof: Every index $s$ strictly between $z_{\text{recto}} - 1$ and $k \in [z_{\text{recto}}, z_{\text{verso}}]$ lies inside the papyrus slab, where $a_{\text{eff}}(s) \approx 0$. By exact cancellation of the endpoints $\tfrac{1}{2}(a_{\text{eff}}(z) + a_{\text{eff}}(k))$, $B(z_{\text{recto}} - 1; k) = \sum_{s=z_{\text{recto}}}^{k-1} a_{\text{eff}}(s) \approx 0$. $\square$

- Log-Transmittance, Asymmetric Split-Gaussian Prior & Barrier-Weighted LSE:

$$
\log T(z) = -\beta_{\text{side}}(z)\,\operatorname{ReLU}(\bar{B}(z) - 0.35) - \gamma_{\text{air}}\,a_{\text{air}}(z)\Big(1 - c_{\text{pap}}\big(1 - \sigma(6(\bar{B}(z) - 0.65))\big)\Big)
$$

$$
\pi_{\text{asym}}(z) = -\frac{1}{2}\left(\frac{\operatorname{ReLU}(z_c - z)}{\sigma_{\text{recto}}}\right)^2 - \frac{1}{2}\left(\frac{\operatorname{ReLU}(z - z_c)}{\sigma_{\text{verso}}}\right)^2, \qquad \ell(z) = \pi_{\text{asym}}(z) + \log T(z)
$$

- Inside `AntiBleedSurfaceLockLSEPool`, both branches receive $\ell(z)$: the gated MIL attention branch adds $\ell(z)$ before null-void softmax, AND the companion LSE branch computes in `fp32`:

$$
\text{BW-LSE}_c = \frac{1}{\tau_c}\Big(\operatorname{logsumexp}_z\big(\tau_c F_c(z) + \tilde{\ell}(z)\big) - \operatorname{logsumexp}_z\big(\tilde{\ell}(z)\big)\Big), \qquad \tilde{\ell}(z) = \ell(z) - \max_{z'}\ell(z')
$$

Proposition 1 (Zero Offset Bias & `fp16` Non-Underflow): $\max_z \tilde{\ell}(z) = 0 \implies \operatorname{logsumexp}_z(\tilde{\ell}(z)) \in [0, \log D]$, preventing $\log(0)$ underflow even on 100%-air patches; if $F_c(z) \equiv c_0$, $\text{BW-LSE}_c \equiv c_0$ identically.

- For Track A 3D Backprojection (`backproject_recto_3d`), 2D ink probabilities $p_{\text{2D}}(y,x)$ are lifted into `[B, 1, D, H, W]` via:

$$
p_{\text{3D}}(z,y,x) = p_{\text{2D}}(y,x)\cdot \frac{w_{\text{attn}}(z,y,x)}{\max_{z'} w_{\text{attn}}(z',y,x) + \epsilon}\cdot (1 - a_{\text{air}}(z,y,x))\cdot T(z,y,x)
$$

 which yielded `g(target z=8)=0.896`, `g(air z=6)=0.0000`, `g(adj z=3)=0.000000` in verification.

### Challenge 1B — Resolution/Normalization (`v8-in` vs `EB-Dual`/`EB-Phys3`) & Fiber-Axis / $SO(2)$ Equivariance

| Rank | Hypothesis | Params / Peak 3D Act (`B=16, fp16`) | Verification Metric | Verdict |
| --- | --- | --- | --- | --- |
| #1A (WINNER — Training Stem) | H1B-1: `SteerableSO2Stem3D` ($C_8$ Continuous Circular Harmonics, Asymmetric $K_z=3$) | `2,977` params (`+1,665` vs Std `Conv3d`); `1.062 GB` pre-pool (`< 16 GB` safe) | Relative L2 drift at `45°`: `0.0656` vs `0.4616` (`7.0×` lower); at `90°`: `0.0289` vs `0.8000` (`27.7×` lower). Zero resampling blur; preserves Z-asymmetry. | ADOPT in Run P2-2 / P2-4. Directly cures the `45°` worst-case tilt collapse inside the backbone. |
| #1B (WINNER — Plug-in Inference/Crop) | H1B-2: `FiberAxisCanonicalizer` (Bandpass 4-Fold Fourier Weave Tensor $Q_4^{\text{FFT}}$) | `0` trainable params; `< 0.5 ms` GPU via `rfft2` | Mean angle error `0.000°`, max `0.000°` across `[-45°, +45°]`; coherence `0.991` vs `0.0001` for 2-fold structure tensor! | ADOPT as zero-retrain Track-A/B inference canonicalizer + `C4` TTA (works on Run 4/5, `reader-v3`, AND Phase-2 models!). |
| #3 (Conditional) | H1B-3: Post-Z-Pool `2×` Subpixel Upsample (Not Pre-3D `4×`) + `EB-Dual`/`EB-Phys3` + `BatchNorm`/EMA | `0.0625 GB` 2D activation (`68×` smaller than pre-3D `4×` `4.250 GB`!) | Preserves thin 2–4 px strokes against Stage-1 stride-2 Nyquist aliasing while fitting comfortably in `< 16 GB` VRAM. | TEST in Run P2-4 (Optional 5th run) if Run P2-3 thin-stroke `clDice` saturates on `0841 w00`. |
| #4 (REJECTED) | H1B-4: Pre-3D `4×` Upsample + `InstanceNorm` (`v8-in` literal port to 3D stem) | `4.250 GB` for ONE `32`-ch 3D layer (`> 25 GB` w/ grads -> OOMs 16 GB VRAM!) | `InstanceNorm` normalizes per-patch over air+papyrus, re-introducing `@Jason`/`@Forrest`'s air-fraction drift & blank-papyrus variance inflation (`BatchNorm` beat `InstanceNorm` on AUC in `v8-in`). | REJECT. Keep `EB-Dual`/`EB-Phys3` void-masked radiometry + `BatchNorm` + post-warmup EMA/BN recalibration. |
| #5 (REJECTED) | H1B-5: Spatial 2-Fold or Spatial 4-Fold Gradient Structure Tensor | `0` params | Mathematical failure proven: 2-fold $J$ cancels orthogonal recto+verso weaves (`coh=0.0001`); spatial 4th-order gradient suffers exact $45^\circ$ sign flip ($\mathbb{E}[\sin^4 u - 6\sin^2 u \sin^2 v + \sin^4 v] = -\tfrac{3}{4} < 0$). | REJECT in favor of cross-term-free $Q_4^{\text{FFT}}$. |

#### Mathematical Proof: Why $Q_4^{\text{FFT}}$ Eliminates Both 2-Fold Cancellation and 4-Fold Spatial Sign Flip

On a superposed orthogonal papyrus weave $I(u,v) = a\cos(ku) + b\cos(kv)$ rotated by $\theta_f$:

- 2-fold spatial tensor $J$: $\phi_{\text{recto}} = \theta_f + \pi/2 \implies e^{i 2\phi_{\text{recto}}} = -e^{i 2\theta_f}$, canceling $e^{i 2\phi_{\text{verso}}} = +e^{i 2\theta_f}$ when $a \approx b$ (verified: `coh = 0.0001`).

- 4-fold spatial gradient moment: $(I_u + i I_v)^4 = k^4(\sin^4 ku - 6\sin^2 ku \sin^2 kv + \sin^4 kv) + i\cdot(\cdots)$ has period-averaged real part $k^4(\tfrac{3}{8} - \tfrac{3}{2} + \tfrac{3}{8}) = -\tfrac{3}{4}k^4 < 0$, causing an exact $45^\circ$ phase inversion (`err = 45.02°` caught in unit test!).

- 4-fold Fourier Power Spectrum ($Q_4^{\text{FFT}}$): By FFT linearity, $|\mathcal{F}\{a\cos(ku) + b\cos(kv)\}|^2 = |\mathcal{F}\{a\cos(ku)\}|^2 + |\mathcal{F}\{b\cos(kv)\}|^2$ has identically zero $45^\circ$ cross-term. Integrating over the physical fiber wavelength band $\lambda \in [4.0, 20.0]\text{ px}$ ($\approx 35\text{–}170\,\mu\text{m}$ at $8.6\,\mu\text{m}$):

$$
Q_4^{\text{FFT}} = \sum_{1/20 \le \|\mathbf{f}\| \le 1/4} |\hat{I}_{\text{Hann}}(\mathbf{f})|^2\, e^{i 4\operatorname{atan2}(f_y, f_x)} \propto (a^2 + b^2)\, e^{i 4\theta_f}
$$

 gives exact $0.000^\circ$ mean/max error and `0.991` coherence for recto-only, verso-only, AND superposed weaves!

### Challenge 2 — Thin-Stroke Topology (`AMbLSClDiceLoss`), Native-9 µm PSF Curriculum & Post-Warmup SWA

| Rank | Hypothesis | Mathematical Property / Risk Control | Verdict |
| --- | --- | --- | --- |
| #1 (WINNER) | H2A-1: `AMbLSClDiceLoss` (Rim-Attenuated `AMbLS-HN` + Positive-Sample-Gated `fp32` `SoftClDice` + Dual Training-Only Warmup) | Automatic negative outer-halo exclusion + thick-label positive-rim BCE attenuation (`rim_pos_weight=0.45`, protecting 1-px strokes); `SoftClDice` strictly gated to samples with $\sum \mathcal{S}_k(y) \ge 4.0$ (exact `0` on 100%-blank batches); `lam_hn` ramps `0->0.35` (`0..600`), `lam_cl` ramps `0->0.25` (`200..600`); `eval()` always uses fixed full `(0.35, 0.25)` (verified exact 6-decimal step invariance!). | ADOPT. Directly targets `jamiejmann`'s `0841 clDice` + `@sean`'s imbalance bottleneck while provably avoiding Run 2's saddle. |
| #2 (REJECTED) | H2A-2: Unmasked Batch-Wide BCE + Standard Soft-Dice / Un-gated `SoftClDice` | Fails on 100%-blank patches (division instability / erratic `Tprec` gradient), bloats thin strokes to match thick human labels, and triggers `fp16` sum overflow (`> 65504`). | REJECT. |
| #1 (WINNER) | H2B-1: `Native9umPSFTransferAug` (Pre-Normalizer Real-CT Excess PSF + Correlated Poisson-Gaussian + Ring Drift) | Applied strictly to real CT volumes before `PhysicsRadiometricNormalizer` so Paganin $-\partial^2/\partial z^2$ and air boundaries degrade authentically. Pooled `2.4->9 µm` scrolls receive $\sigma_{xy} \sim \mathcal{U}(0.45, 0.85)\text{ px}$ (centered on `@Jason`'s `0.65`-px measurement; verified passband MTF MAE `0.00601`), $\sigma_z \sim \mathcal{U}(0.20, 0.55)$, correlated shot/read noise, and faint z-coherent ring arcs; native `9 µm` scrolls receive only light jitter ($\sigma_{xy} \le 0.30, p=0.25$). Zero Z-flip. | ADOPT. Bridges the `2.4->9 µm` vs native-`9 µm` domain gap with zero synthetic data. |
| #1 (WINNER) | H2C-1: `PostWarmupCheckpointGate` (`step >= 800`) + `MultiSnapshotSWA` (5 Tail EMA Snapshots + `recalibrate_bn_stats`) | Fixes Turn-1's step-500 premature `best_val_loss` bug (`+0.125` AUPRC recovered); captures `Gowtham`'s weight-averaging gain (`0.839->0.923` AUC) safely within a single linearly mode-connected trajectory (steps `1800, 2100, 2400, 2700, 3000`, `fp64` averaging + 64-batch BN recalibration), while keeping cross-architecture `EB-Dual` + `EB-Phys3` fusion at calibrated probability/logit level. | ADOPT (Mandatory for ALL Phase-2 runs). |

#### Theorem 2 (Saddle-Avoidance & `fp16` Numerical Stability Proof for `AMbLSClDiceLoss`)

- Saddle-Avoidance: At any spatially constant logit field $z(x) \equiv z_0$, the morphological soft-skeleton of a constant probability map $p_0 = \sigma(z_0)$ satisfies $\mathcal{S}_k(p_0) = \operatorname{ReLU}(p_0 - \text{open}(p_0)) \equiv 0$, so $\text{Tprec} = 1$ with $\partial \text{Tprec}/\partial z = 0$, while $\text{Tsens}(p_0, y) = \frac{p_0 S_y + \varepsilon}{S_y + \varepsilon}$ contributes strictly negative gradient on target centerline pixels $i \in \mathcal{S}_k(y)$:

$$
\frac{\partial \mathcal{L}}{\partial z_i}\Big|_{z_0} = \frac{\sigma(z_0) - (1-\epsilon_+)}{N} - \lambda_{\text{cl}}(t)\frac{2}{(1+\text{Tsens})^2}\frac{\sigma(z_0)(1-\sigma(z_0))}{S_y + \varepsilon} < 0 \quad \forall\, z_0 < \operatorname{logit}(1-\epsilon_+)
$$

 Simultaneously, on every background pixel $j \notin y \cup \text{halo}(y)$:

$$
\frac{\partial \mathcal{L}}{\partial z_j}\Big|_{z_0} = \frac{\sigma(z_0) + 2\lambda_{\text{hn}}(t)\,w_j\operatorname{ReLU}(z_0 + m_{\text{neg}})}{N} > 0
$$

 Therefore centerline and background gradients ALWAYS point in strictly opposite directions—even at the constant-logit minimum $z^*$ (verified at $\pi=0.0447$: `dL/dz_center = -6.03e-4 < 0` vs `dL/dz_bg = +1.2e-5 > 0`, a `2.7×` stronger upward escape pull at step 600 than BCE alone!). Moreover, $\lambda_{\text{hn}}(0) = \lambda_{\text{cl}}(0) = 0$ guarantees pure well-conditioned BCE at step 0 with $|\partial \mathcal{L}/\partial z| \le 1$.

- `fp16`/`bf16` Safety: All loss computations, `sigmoid`, morphological soft-skeleton sums, and `Tprec`/`Tsens` divisions cast logits to `torch.float32`, eliminating `fp16` sum overflow (`> 65504`) and gradient underflow (verified finite across $z \in \{-30, +30\}$, 100%-blank, and 100%-ink `fp16` batches).

## 2. Falsifiable 5-Run Real-Scroll Ablation Matrix (`<= 15 CU` Total, `< 16 GB` VRAM)

### Hard Anti-Leakage & Compute Protocol

- Training Corpus (Strict Prize-Legal Split): Embargoed (`>= 256 px` moat, `0.00%` voxel leak) curated 9 µm-signal real scrolls (`PHerc. Paris. 4`, `PHerc. 0139`, `Scroll 5`, `Frag 1`, `500P2`, `4×`-pooled `Scroll 4` tagged `is_pooled_highres=True`), strictly excluding all top-1/3 Z slices (`z >= floor(2*Z/3)`) on all 13 GP scrolls, excluding `PHerc. 0841`, `PHerc. 1447`, `PHerc. 0814`, `PHerc. 0009B` completely, and using zero `DINOVOL v3 9.6 µm` checkpoints (`#2946`) and zero Z-flip augmentation.

- Shared Optimizer & Schedule: `vesuvius_unet_3d_stem_2d`, `patch_size=[17, 128, 128]`, `batch_size=16`, `fp16` AMP + GradScaler, `AdamW` (`lr=3e-4`, cosine decay to `1.5e-5`, `wd=1e-2`), `3,000` steps (`~2.4–2.8 CU/run` on Colab Pro+ A100/L4), `PostWarmupCheckpointGate(step>=800)` + `MultiSnapshotSWA(steps=[1800,2100,2400,2700,3000])` + 64-batch BN recalibration.

- Zero-Retrain Inference Pre-Check (0.2 CU): Before launching training, run `FiberAxisCanonicalizer` ($Q_4^{\text{FFT}}$) + `C4` TTA + `@OBCD` spread-direction guard on existing Run 4/5 checkpoints on `0841 w00` & `1447 w058` to establish the exact zero-retrain floor.

| Run ID | Radiometry | 3D Stem & Z-Pooler | Loss & Real-CT Aug | Est. CU / Peak VRAM | Exact Hypothesis Falsified |
| --- | --- | --- | --- | --- | --- |
| P2-0 (Control) | `EB-Phys3` (`C=3`) | Std `Conv3d` + Turn-1 `surface_lock_lse` | Turn-1 `AMbLS-HN` + No Z-flip + `PostWarmupGate` + `SWA(5)` | `2.3 CU` / `~5.8 GB` | Isolates Turn-1 + No-Z-Flip + Post-Warmup SWA baseline on the expanded real corpus. |
| P2-1 (Anti-Bleed) | `EB-Phys3` (`C=3`) | Std `Conv3d` + `AntiBleedSurfaceLockLSEPool` (Geodesic Air Barrier + Asym Prior + BW-LSE) | Same as `P2-0` | `2.5 CU` / `~6.4 GB` | Falsifies H1A-3: Must cut Elai `nbr_bleed` & `air_spill` by `>= 50%` with `>= 0.00` `recto_AUC` delta (no Elai-style `-0.060` penalty!). |
| P2-2 (Loss + PSF) | `EB-Phys3` (`C=3`) | Same as `P2-1` | `AMbLSClDiceLoss` + `Native9umPSFTransferAug` (`0.65`-px pooled->native) | `2.7 CU` / `~6.8 GB` | Falsifies H2A-1 + H2B-1: Must lift `0841 w00` `clDice` (`>= +0.030`) & `1447 w058/w060` zero-shot AUC (`>= +0.025`) with Blank FPR `<= 5.0%`. |
| P2-3 (SO(2) Stem) | `EB-Phys3` (`C=3`) | `SteerableSO2Stem3D` ($C_8$) + `AntiBleedSurfaceLockLSEPool` | Same as `P2-2` | `3.1 CU` / `~8.9 GB` | Falsifies H1B-1 vs H1B-2: Compare `P2-3` directly against `P2-2 + Q4^FFT FiberAxisCanonicalizer` on `45°`-tilted crops & `0841`/`1447`. |
| P2-4 (Dual Ensemble Partner) | `EB-Dual` (`C=2`) | Winner stem of `{P2-2, P2-3}` + `AntiBleedSurfaceLockLSEPool` (+ optional post-Z-pool `2×` subpixel if `clDice` lags) | Same as `P2-2` | `2.8–3.3 CU` / `~8.4–10.8 GB` | Builds the complementary intact-scroll `EB-Dual` partner to pair with fractured-scroll `EB-Phys3` (`P2-3`) in the calibrated `50/50` Track A & B ensemble! |

Total Budget: `0.2 + 2.3 + 2.5 + 2.7 + 3.1 + 3.1 = 13.9 CU` (strictly `<= 15 CU`, max VRAM `<= 10.8 GB < 16 GB`).

## 3. Exact Quantitative Promotion Gates (Track A & Track B)

Every candidate checkpoint (evaluated post-SWA + BN recalibration, plus `Q4^FFT` fiber alignment + `@OBCD` depth-spread check at inference) must clear ALL applicable hard gates before promotion:

| Benchmark Suite | Metric | Baseline Reference | Hard Promotion Gate (Phase-2 Single / Ensemble) | Failure Action (If Missed) |
| --- | --- | --- | --- | --- |
| Held-Out `PHerc. 0841 w00` (`jamiejmann`) | `ROC-AUC` / `clDice` | Stock `ink_9um`: `0.746–0.781` AUC; `Reader-v3`: `0.916`; `Argus-v3`: `0.935` / `0.779` clDice | Track B Open Release: `AUC >= 0.900` AND `clDice >= 0.720` (Ensemble target: `AUC >= 0.925`, `clDice >= 0.760`) | If `clDice < 0.720` with high AUC, trigger Run `P2-4` with post-Z-pool `2×` upsample and lower `rim_pos_weight` (`0.45 -> 0.30`). |
| Held-Out `PHerc. 1447 w058 / w060` (Zero-Shot) | `ROC-AUC` | `TequilaYuen`: `0.711` (`w060`); `v8-in`: `0.86 / 0.81` | Track B / Track A: `w058 >= 0.83` AND `w060 >= 0.78` (Ensemble target: `>= 0.86 / 0.81`) | Audit `Native9umPSFTransferAug` `sigma_xy` band (`0.45–0.85` -> `0.55–0.90`) and verify `is_pooled_highres` flags. |
| Unseen `PHerc. 0814` (L2 `8.00 µm`) | `AUPRC` / `AUROC` | Turn-1 Run 4/5: `0.3565` AUPRC / `0.5233` AUROC (3-scroll corpus) | Strict Non-Regression: `AUPRC >= 0.42` AND `AUROC >= 0.65` on expanded corpus (`>= +0.025` over `P2-0` control) | Check `EB-Dual` vs `EB-Phys3` balance; prevent `lam_cl` from over-suppressing faint diffuse ink. |
| Blank-Papyrus Control (`282,624 px`) | `FPR@0.5` | Turn-1 Run 4/5: `5.00%` / `5.12%` (down from `81.20%`) | Hard Ceiling: `FPR@0.5 <= 4.0%` (never regress above `5.5%`!) | Increase `lam_hn` (`0.35 -> 0.45`) or `m_neg` (`2.0 -> 2.25`); verify `PostWarmupCheckpointGate` did not select pre-800 step. |
| Elai 3D Anti-Bleed Evaluator (`0009B` / GP `256³`) | `recto_AUC`, `nbr_bleed`, `leak`, `air_spill` | Raw `dinovol_v2`: `recto_AUC=0.638`, `nbr_bleed=0.589`, `leak=0.645`, `air_spill=0.88`; Blunt gating: `recto_AUC=0.578`, `leak=0.155`, `air_spill=0.21` | Track A Mandatory Gate: `recto_AUC >= max(P2-0, 0.75)` (non-negative delta vs `P2-0`!), `nbr_bleed <= 0.15`, `leak <= 0.15`, `air_spill <= 0.12` | Tune `barrier_margin` (`0.35 -> 0.25`) or `backproject_recto_3d(power=1.25)`; verify `recto_side` matches `auto-umbilicus` normal sign (`0%` sign flip via `@OBCD` spread check). |
| Track A End-to-End `incrop-3d-ink` (`atlas-mini-h-allowed`) | `0841` / `1447` 3D Crop AUC & Wall Time | `Jay-mah` baseline (`reader-v3`): `0.86` (`0841`), `0.81` (`1447`), `10.9 s/cube`, `~4 GB` VRAM | Track A Submission Gate: `0841 >= 0.88`, `1447 >= 0.83`, `<= 15 s/cube`, `<= 8 GB` VRAM, and >= 10 consecutive readable letters in >= 5 GP scrolls strictly verified outside training Z | Pair `P2-3 (EB-Phys3)` + `P2-4 (EB-Dual)` 50/50 calibrated ensemble + `Q4^FFT` canonicalization; validate on `PHerc. Paris. 4` private title windings only after all public gates pass. |
| AMP & Engineering Hygiene | Overflows / NaNs | Turn-1 Run 4/5: `0/100` | `0` AMP overflows, `0` step-0 NaNs, `100%` passing upstream `ScrollPrize/villa` + `phase2_operators.py` tests | Never promote any checkpoint with non-finite weights, missing BN recalibration, or pre-warmup selection. |
