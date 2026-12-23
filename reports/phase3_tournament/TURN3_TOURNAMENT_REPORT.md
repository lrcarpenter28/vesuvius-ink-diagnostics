<!-- Vendored from Google Labs Co-Scientist (Science Workbench) -->
<!-- Project: https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9 -->
<!-- Drive Archive: https://drive.google.com/drive/folders/1QqVQtocaKvZDkkL_dTlfm4cfcCCADNmo -->
<!-- Source artifact: turn3_3d_seam_tournament/TURN3_TOURNAMENT_REPORT.md -->

# Co-Scientist Turn-3 Mathematical & Architectural Hypothesis Tournament
**Zero-Air-Gap Pressed-Sheet 3D Anti-Bleed (Challenge 3A) & Two-Tier Prize-Legal Teacher Feature Guidance / Multi-Reader Calibration (Challenge 3B)**

**Targets:**
- **Track A ($150,000 3D Ink Detection Prize, Jan 10, 2027):** Crop-local (`<= 2.5 mm` / `256³`) 3D CT ink detection with zero external segmentation input, pairing prize-legal `AlexSychovUN/atlas-mini-h-allowed` (`12,868` non-reserved `z < floor(2*Z/3)` cubes) + `3B-2` calibrated multi-reader fusion (`reader-v3 + Q4^FFT` + `SteerableSO2` `P2-3`/`P2-4` + optional `argus-v3`) + `3A` joint multi-sheet competitive 3D voxel attribution.
- **Track B ($20,000 Jan/Feb 2027 Monthly Progress Prizes & Private `PHerc. Paris. 4` Title):** Standalone holdout-disjoint zero-leakage `3B-1` teacher-guided `SteerableSO2 (InstanceNorm) + EB-Phys3` reader (`0841`/`1447`/`0814` strictly excluded from training and calibration), lifting standalone AUC from `~0.65 -> 0.83+` within `<= 12–15 CU` and `<= 16 GB` VRAM (`fp16`/`bf16`).

**Drop-In Implementation:** `turn3_3d_seam_tournament/turn3_operators.py` (NumPy/PyTorch, `fp32`/`bf16`/`fp16` verified, compatible with `src/vesuvius_lab/crop3d_adapter.py`, `scripts/colab_eval_phase2.py`, and `phase2_operators.py`).  
**Diagnostic Verification Figure:** `figures/turn3_operator_diagnostics.png` (`.svg`).

> **Anti-Toy-Data & Prize-Legality Discipline (`@sean` & `prize_3d_compliance.py`):** Every numerical test in `turn3_operators.py` and `turn3_operator_diagnostics.png` strictly verifies **operator mathematics, zero-air-gap pressed-seam geometry, monotonicity invariants, CompassRoPE phase-frequency parity, memory/runtime, and `fp16`/`bf16` AMP hygiene**. Zero synthetic ink data is used for training or claiming ink accuracy. All models and calibrators strictly exclude `z >= floor(2*Z/3)` on all 13 Grand Prize 8–9 µm scrolls, strictly prohibit `DINOVOL v3 9.6 µm` (`villa #2946`), `jeff-sub8`, and base `Qualzz20/atlas-mini-h`, and evaluate all accuracy claims exclusively on real held-out scrolls (`PHerc. 0841`, `PHerc. 1447`, `PHerc. 0814`, `256³` Track-A crops).

---

## 1. Challenge 3A — Zero-Air-Gap Pressed-Seam 3D Anti-Bleed & Joint Multi-Sheet Attribution

### 1.1 Exact Root-Cause Diagnosis of Wave-2 `elai_nbr_bleed` Regression (`0.314 -> 0.408` / `0.580`)

Empirical Phase-2 runs showed that `band_hessian` (`|d - c| <= 2` + peak-normalized air gate) slashed `elai_air_spill` by `43%–53%` (`0.3309 -> 0.1886`) and `hessian_air_spill` by `66%` (`H_sheet 0.754 -> 0.903`), **yet increased `elai_nbr_bleed`** on compressed `PHerc. 1447` wraps (`0.314 -> 0.408` under `band_hessian`, `0.340 -> 0.580` under `NormalRayAirBarrier`). Four exact mathematical mechanisms drive this failure:

1. **Wave-2 Uncontested-Tail Denominator Bug (Primary Multi-Sheet Cause):** In `_splat_sheets_to_3d`, looping independently over sheets $k$ with `if v_slice.max() < 1e-4: continue` omits ink-free neighbor sheet $k'$ (`p_{2D}^{(k')} = 0`) from the denominator `out_3d_wt`. At any voxel $\mathbf{x}$ on pressed neighbor $k'$'s surface where ink-bearing sheet $k$'s tail deposits even a tiny weight $w_k(\mathbf{x}) = 0.02$, normalization restores the full unattenuated ink probability:
   $$\hat{p}_{\text{3D}}(\mathbf{x}) = \frac{w_k(\mathbf{x})\, p_{\text{2D}}^{(k)}}{w_k(\mathbf{x})} = p_{\text{2D}}^{(k)} \quad (\text{independent of how small } w_k > 0 \text{ is!})$$
   Consequently, tightening air-spill suppression while leaving uncontested pressed-neighbor voxels nonzero actually *increases* the neighbor-to-total energy ratio `elai_nbr_bleed`!
2. **Flat Equal-Weight `|d - c| <= 2` Extrusion:** Weighting `d - c = -2` identically (`1.0`) to `d = c` grants sheet $k$ full ink authority 2 voxels outward into the `-d` side—directly intersecting a pressed neighbor wrap at `2.5–4.0` voxel spacing.
3. **Symmetric Peak-Finder Capture on Pressed Neighbors:** Searching `c in [-2, +2]` symmetrically allows a faint sheet $k$ pressed against a brighter inner wrap $k'$ to snap `c -> -2`, shifting the entire `|d - c| <= 2` band onto `[-4, 0]` (reproduced quantitatively in Regime D below: `nbr_bleed = 0.3917`, `H_sheet = 0.5313`).
4. **Zero-Air-Gap Opacity Blindness:** When sheet $k$'s recto contacts neighbor $k'$'s verso with zero open air gap ($I(d) \gg \tau_{\text{otsu}}$ across the seam), $a_{\text{air}}(d) \approx 0$ provides zero barrier.

### 1.2 Ranked Hypothesis Tournament (Challenge 3A)

| Rank | Hypothesis | Mechanism | Strengths | Failure Mode / Verdict |
| :---: | :--- | :--- | :--- | :--- |
| **#1 (WINNER — Primary Track A)** | **H3A-3: Per-Sheet Pressed-Seam Physics (`backproject_slab_recto_3d`) + Joint $K$-Sheet Competitive Voronoi Attribution (`splat_sheets_pressed_seam_3d`) + Optional `band_3d`/`normal_3d` Guard** | Combines (i) asymmetric recto-protected peak locking with Paganin boundary polarity, (ii) zero-air-gap concave-up contact-seam valley & outward-rise detection, (iii) coherence-gated depth-resolved 2-fold orthogonal fiber-angle jump $\Delta\theta(d)$, and (iv) **mandatory all-sheet (including ink-free!) 2-pass streaming competitive softmax** across all $K$ sheets with null-void anchor `S_null` in `O(256³)` RAM (`192 MB`). | Crushes `nbr_bleed` from `0.3917–1.0000 -> 0.0000–0.0001` across **all 6 contact regimes** (including 2.5-vx flat zero-air-gap with `-1.0 vx` outward snap drift!), keeps `air_spill = 0.0000`, `H_sheet = 0.9241–1.0000`, and preserves **`bandmax4 = 0.9516–0.9998`** (`0.9850–0.9996` with `band_3d`/`normal_3d`). | **ADOPT (Primary Track A Splat Engine).** `2.32 s` (`3.36 s` w/ fiber jump) CPU on full `256³`, `K=16` sheets (`< 0.1 s` GPU). |
| **#2 (Drop-In Single-Sheet Upgrade)** | **H3A-1: Per-Sheet Pressed-Seam Normal-Ray Profile Only (`K = 1` / Unextracted Neighbor Fallback)** | Runs `backproject_slab_recto_3d(mode="pressed_seam")` + null-void anchor `S_null` without neighbor sheet meshes. | Even when `atlas-mini-h-allowed` completely misses neighbor sheet $k'$, cuts Regime D (zero-air, zero-dip, orthogonal fiber only) `nbr_bleed` **`0.3917 -> 0.0000`** (`H_sheet 0.5313 -> 0.9785`) and Regime F **`1.0000 -> 0.0994`** (`bandmax4 = 0.9998`). | **ADOPT as internal per-sheet slab module inside H3A-3** (protects regions where a neighbor mesh was not extracted). |
| **#3 (Baseline — Regressed)** | **H3A-0: Wave-2 `band_hessian` + Independent Sheet Splatting (`skip_blank=True`)** | Symmetric `c in [-2, +2]` peak + flat `|d - c| <= 2` + skips ink-free sheets. | Good air-spill cut vs raw extrude (`0.2161 -> 0.0344` on 1-vx gap). | **REJECT.** Reproduces `PHerc. 1447` regression: `nbr_bleed = 0.3917` on flat fiber-contact and `1.0000` (`H_sheet = 0.2000`) under tight outward snap drift. |
| **#4 (Baseline — Control)** | **H3A-Ctrl: Standard `(-1..+2)` Flat Extrusion** | Constant `1.0` weight over `d in [-1..+2]`. | High `bandmax4 = 1.0000`. | **REJECT as final splat** (keep as `3D-AUC` non-regression control): leaks `0.2161` air spill on 1-vx gaps and `1.0000` neighbor bleed on tight outward-snapped wraps. |

### 1.3 Mathematical Derivation of the Winning Challenge 3A Operators

Let `layers = [-8..+8]` (`D = 17`), where **`d < 0` steps outward toward the recto / air gap / adjacent inner-wrap verso** and **`d > 0` steps inward into the target sheet core / verso**.

#### A. Per-Sheet Pressed-Seam Normal-Ray Gate (`backproject_slab_recto_3d`)
1. **Asymmetric Recto-Protected Peak Locking ($c_k \in [z_0 - 1, z_0 + 2]$):**
   On laterally smoothed CT $I_{\text{sm}} = G_{\sigma_{xy}=1.0} * I$, compute 1D normal Gaussian derivatives $(I_d, I_{dd}, I_{ddd})$ ($\sigma_d = 1.0$, $\kappa_d = \operatorname{ReLU}(-I_{dd}) / \sigma_g$). Soft peak weights over the asymmetric window $\mathcal{K} = [z_0 - 1, z_0 + 2]$ include the **signed Paganin phase-fringe entry dipole** ($I_d(d - 1) > 0$ rising from air/recto into a $\kappa_d(d) > 0$ crest, plus odd third-derivative inflection $\tanh(I_{ddd}/\sigma_g)$) and a $4.2\times$ steeper quadratic tether against stepping into $d < 0$:
   $$w_c(k) = \operatorname{softmax}_{k \in \mathcal{K}}\!\Big(0.75\frac{I_{\text{sm}}(k)-\tau}{\sigma_g} + 0.65\kappa_d(k) + 0.35\frac{\operatorname{ReLU}(I_d(k{-}1))}{\sigma_g}\kappa_d(k) + 0.12\tanh\!\frac{I_{ddd}(k)}{\sigma_g} - \alpha_k (k - z_0)^2\Big)$$
   with $\alpha_k = 0.75$ for $k < z_0$ and $0.18$ for $k \ge z_0$. This prevents snapping onto a brighter pressed neighbor on the `-d` side.

2. **Zero-Air-Gap Concave-Up Contact Seam & Outward-Rise Detector ($a_{\text{valley}}$):**
   Even when $I_{\text{sm}}(d_{\text{seam}}) \gg \tau_{\text{otsu}}$ ($a_{\text{air}} \approx 0$), a pressed contact with a shallow $\ge 0.30\,\sigma_g$ dip generates both positive bilateral dip $v_{\text{bilat}}(d) = \max_{r \in \{1,2\}} c_r \operatorname{ReLU}(\min(I_{\text{sm}}(d{-}r), I_{\text{sm}}(d{+}r)) - I_{\text{sm}}(d)) / \sigma_g$ and concave-up curvature $\operatorname{ReLU}(I_{dd}(d)) / \sigma_g$ flanked by opposing normal gradients $\sqrt{\operatorname{ReLU}(-I_d(d{-}1))\operatorname{ReLU}(I_d(d{+}1))}/\sigma_g$. On $d < c_k - 0.75$, any sustained outward intensity rise ($-I_d / \sigma_g > 0.22$) directly flags entry into the adjacent inner wrap.

3. **Coherence-Gated Depth-Resolved Orthogonal Fiber-Angle Jump ($\Delta\theta(d)$ via 2-Fold $Q_2$):**
   Unlike $Q_4^{\text{FFT}}$ (which identifies $0^\circ \equiv 90^\circ$ for alignment), the **2-fold** bandpass structure tensor $Q_2(d) = G_{\sigma_{\text{coh}}=5.5} * (g_x + i g_y)^2$ on DoG-bandpassed slices ($\sigma_1 = 0.9, \sigma_2 = 3.2\text{ px}$) satisfies $e^{i 2(\theta_R + \pi/2)} = -e^{i 2\theta_R}$. Anchoring the target recto reference $Q_2^{\text{ref}}$ softly over $d - c_k \in [0, 1.5]$:
   $$\cos(2\Delta\theta(d)) = \frac{\operatorname{Re}\big(Q_2(d)\,\overline{Q_2^{\text{ref}}}\big)}{|Q_2(d)|\,|Q_2^{\text{ref}}| + \epsilon}, \qquad c_{\text{pair}}(d) = \sqrt{c_2(d)\, c_2^{\text{ref}}}$$
   $$a_{\text{fiber}}(d) = c_{\text{pair}}(d)\,\sigma\!\big(10\,(c_{\text{pair}}(d) - 0.22)\big)\cdot \operatorname{ReLU}\!\big(-\cos(2\Delta\theta(d))\big)\cdot \sigma\!\big(-2.5(d - c_k + 0.5)\big)$$
   Because $a_{\text{fiber}}(d)$ is strictly confined to $d < c_k$ and gated by local 2-fold coherence, it creates a **purely texture-driven zero-air-gap barrier even when mean CT intensity is 100% flat across the contact** (Regime D), while vanishing smoothly (`0.0`) on blurry/fractured patches without hurting `recto_AUC`.

4. **Unified Midpoint-Cumsum Geodesic Barrier & Peak-Normalized Asymmetric Decay:**
   Combining $a_{\text{tot}}(d) = 1 - (1 - a_{\text{air}})(1 - 0.85\, a_{\text{valley}})(1 - 0.75\, a_{\text{fiber}})$, computing exact $O(D)$ midpoint barrier $B(d; c_k)$ plus direct outward neighbor penalty, and multiplying by the asymmetric Gaussian decay ($\sigma_- = 0.85\text{ vx}$ on $d < c_k$, $\sigma_+ = 1.10\text{ vx}$ on $d \ge c_k$) peak-normalized within target-sheet support guarantees $\max_d g(d) = 1.0$ on papyrus (`bandmax4` retention $\ge 0.999$) while suppressing $d - c_k = -2$ by $16\times$ before multi-sheet competition even runs.

#### B. Joint $K$-Sheet Competitive 3D Voxel Attribution (`splat_sheets_pressed_seam_3d`)
For every valid surface point $(k, u, v)$ of **ALL $K$ sheets (explicitly including 100% blank sheets with `probs_2d[k] == 0`)** and active normal offset $d \in [-3..+3]$, define sheet $k$'s log-authority at voxel $\mathbf{x} = \mathbf{p}_{k,u,v} + d\,\mathbf{n}_{k,u,v}$:
$$S_k(d, u, v) = -\frac{\operatorname{ReLU}(c_k - d)^2}{2\tau_-^2} - \frac{\operatorname{ReLU}(d - c_k)^2}{2\tau_+^2} + \log T_k^{\text{seam}}(d, u, v) + \lambda_b \log\max(\text{band\_3d}(\mathbf{x}), 0.05) + \lambda_n(\mathbf{n}_k \cdot \mathbf{n}_{\text{3D}}(\mathbf{x}) - 1)$$
with $\tau_- = 0.65\text{ vx} < \tau_+ = 1.05\text{ vx}$, $\beta_{\text{comp}} = 3.0$, and null-void anchor $S_{\text{null}} = -3.0$.

- **Pass 1 (`max_S[256³]`):** Vectorized `np.maximum.at` computes $M(\mathbf{x}) = \max(\max_k S_k(\mathbf{x}), S_{\text{null}})$ across all $K$ sheets.
- **Pass 2 (`num[256³], den[256³]`):** Accumulate $w_k(\mathbf{x}) = \exp(\beta_{\text{comp}}(S_k(\mathbf{x}) - M(\mathbf{x})))$ and $w_k(\mathbf{x}) v_k(\mathbf{x})$ across all $K$ sheets, then divide with the null-void denominator anchor:
  $$\hat{p}_{\text{3D}}(\mathbf{x}) = \frac{\sum_{k=1}^{K} w_k(\mathbf{x})\, v_k(\mathbf{x})}{\sum_{k=1}^{K} w_k(\mathbf{x}) + \exp\!\big(\beta_{\text{comp}}(S_{\text{null}} - M(\mathbf{x}))\big)}$$
- **Exact Memory & Latency:** Uses only `3 × 256³ × 4 B = 192.0 MB` of float32 buffers (ZERO `(K, 256, 256, 256)` allocation). Verified on CPU for `256³`, `K = 16` sheets (`128×128` grid, `8/16` ink-free): **`2.32 s`** (`nearest`) / **`3.36 s`** (`nearest + fiber jump`), well inside the `<= 15 s/cube` Track-A budget (and `< 0.1 s` when ported to PyTorch `scatter_reduce` on GPU).

### 1.4 Verified Stress-Test Results Across All 6 Physical Contact Regimes (Operator Physics Verification)

| Contact Regime (64³ Analytical Multi-Sheet Fixture) | Method | `bandmax4` Ret. | `nbr_bleed` | `air_spill` | `H_sheet` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A. Open Air Gap (4 vx)** | Wave-2 Extrude `(-1..+2)` | `1.0000` | `0.0000` | `0.0740` | `1.0000` |
| | Wave-2 `band_hessian` (`skip_blank=True`) | `1.0000` | `0.0000` | `0.0196` | `0.7766` |
| | **Turn-3 Joint `K`-Sheet (Nearest / Trilin+Dense)** | **`0.9998` / `0.9996`** | **`0.0000` / `0.0000`** | **`0.0000` / `0.0000`** | **`0.9840` / `0.9999`** |
| **B. Tight 1-vx Air Gap** | Wave-2 Extrude `(-1..+2)` | `1.0000` | `0.0000` | `0.2161` | `1.0000` |
| | Wave-2 `band_hessian` (`skip_blank=True`) | `1.0000` | `0.0000` | `0.0344` | `0.7481` |
| | **Turn-3 Joint `K`-Sheet (Nearest / Trilin+Dense)** | **`0.9997` / `0.9994`** | **`0.0000` / `0.0000`** | **`0.0000` / `0.0000`** | **`0.9547` / `0.9991`** |
| **C. Pressed 0-Air (`0.5σ` Dip + Orthog. Fiber)** | Wave-2 `band_hessian` (`skip_blank=True`) | `1.0000` | `0.1354` | `0.0000` | `0.6171` |
| | Turn-3 Per-Sheet Only (`K=1`, missing neighbor) | `0.9998` | `0.0000` | `0.0000` | `0.9732` |
| | **Turn-3 Joint `K`-Sheet (Nearest / Trilin+Dense)** | **`0.9998` / `0.9996`** | **`0.0000` / `0.0000`** | **`0.0000` / `0.0000`** | **`0.9732` / `0.9997`** |
| **D. Pressed 0-Air, 0-Dip (Orthog. Fiber Only)** | Wave-2 `band_hessian` (`skip_blank=True`) | `1.0000` | **`0.3917`** | `0.0000` | `0.5313` |
| | Turn-3 Per-Sheet Only (`K=1`, fiber jump $\Delta\theta$) | `0.9998` | **`0.0000`** | `0.0000` | `0.9785` |
| | **Turn-3 Joint `K`-Sheet (Nearest / Trilin+Dense)** | **`0.9998` / `0.9996`** | **`0.0000` / `0.0000`** | **`0.0000` / `0.0000`** | **`0.9783` / `0.9998`** |
| **E. Pressed 0-Air, Flat, 0-Fiber + `±1.5 vx` Jitter** | Wave-2 `band_hessian` (`skip_blank=True`) | `1.0000` | `0.1146` | `0.0004` | `0.5163` |
| | **Turn-3 Joint `K`-Sheet (Nearest / Trilin+Dense)** | **`0.9997` / `0.9859`** | **`0.0000` / `0.0000`** | **`0.0000` / `0.0000`** | **`0.9241` / `0.9320`** |
| **F. Ultra-Tight 2.5-vx Flat + `-1.0 vx` Outward Snap** | Wave-2 Extrude `(-1..+2)` | `1.0000` | **`1.0000`** | `0.0000` | `0.7500` |
| | Wave-2 `band_hessian` (`skip_blank=True`) | `1.0000` | **`1.0000`** | `0.0000` | `0.2000` |
| | Turn-3 Per-Sheet Only (`K=1`, missing neighbor) | `0.9998` | `0.0994` | `0.0000` | `0.9594` |
| | **Turn-3 Joint `K`-Sheet (Nearest / Trilin+Dense)** | **`0.9516` / `0.9850`** | **`0.0000` / `0.0001`** | **`0.0000` / `0.0000`** | **`1.0000` / `1.0000`** |

---

## 2. Challenge 3B-2 — Primary Immediate Engine (`0–2 CU`): Rank-Calibrated Asymmetric Multi-Reader Fusion

### 2.1 Ranked Hypothesis Tournament (Challenge 3B-2, `M >= 2` Extensible to `argus-v3`)

| Rank | Hypothesis | Mechanism | Strengths | Failure Mode / Verdict |
| :---: | :--- | :--- | :--- | :--- |
| **#1 (WINNER — Jan 10 Primary)** | **H3B2-D: `CalibratedMultiReaderFusion` (Monotonic Temperature Calibration + Positive Confirmation Boost + Bounded Physics-Conditioned Blank-Cloud Veto)** | Primary tier $\mathcal{P}$ (`reader-v3 + Q4^FFT`, optional `argus-v3`, and future `P3-1`) combined in temperature-calibrated log-odds; verifier tier $\mathcal{V}$ (`SteerableSO2` `P2-3`/`P2-4`, `0.0046%` Blank FPR) adds a non-negative confirmation boost $\Delta z_{\text{boost}} \ge 0$ and a bounded, spatially smoothed, CT-physics-conditioned blank-cloud veto $\Delta z_{\text{veto}} \le 0$. | **Unconditionally monotonic** ($\partial z_{\text{fused}}/\partial z_{\text{base}} \ge 1.0$ everywhere!); preserves intact faint strokes (`0.68 -> 0.5498` vs `0.0613` for naive logit avg!), crushes blank/crack clouds **`7.0×`** (`0.45 -> 0.0641`) & delaminated FP clouds **`3.95×`** (`0.62 -> 0.1570`), and lifts unseen-scroll verifier hits (`0.30 -> 0.5974`). | **ADOPT (Primary Jan 10 Track-A Engine, `0–2 CU`).** Works out-of-the-box for `M = 2`, seamless plug-in slot for `M >= 3` (`argus-v3`). |
| **#2 (Runner-Up)** | **H3B2-B: Static Asymmetric Precision-Gated Product-of-Experts (No CT Physics Risk)** | Applies uniform veto penalty $-\lambda_0 \tilde{s}_v \sigma((\tau_{\text{strong}} - z_{\text{base}})/\kappa_s)$ without air/coherence conditioning. | Simple (`0` CT features needed). | Must choose a weak $\lambda_0$ to avoid over-suppressing faint intact strokes, limiting blank/delaminated cloud suppression on crack halos. |
| **#3 (REJECTED)** | **H3B2-A: Naive 50/50 Linear or Logit Averaging** | $\frac{1}{2}(p_1 + p_2)$ or $\sigma(\frac{1}{2}(\ell_1 + \ell_2))$. | Zero hyperparameters. | **REJECT.** Because `P2-3` has lower recall (`0.65`) than `reader-v3` (`0.85`), naive logit averaging destroys intact faint strokes (`0.68` with `v=0.002` collapses to **`0.0613`**!). |
| **#4 (REJECTED)** | **H3B2-C: Hard Binary Veto (`p_1 * (p_v > tau)`)** | Zeros `reader-v3` wherever `P2-3` is silent. | Zero blank FPR. | **REJECT.** Discards all faint strokes that only `reader-v3` detects, dragging `0841`/`1447` AUC down toward `P2-3`'s `~0.65` floor. |

### 2.2 Exact Equations & Unconditional Monotonicity Theorem

1. **Prize-Legal Monotonic Calibration (Fit Strictly on Non-Reserved `z < floor(2*Z/3)` Validation Slices):**
   $$z_m(y, x) = \frac{\operatorname{logit}\!\big(\operatorname{clip}(p_m(y, x), \epsilon, 1 - \epsilon)\big) - b_m}{T_m}, \qquad T_m > 0$$
   Verified via `fit_temperature_bias`: reduced miscalibrated NLL from `0.5337 -> 0.1113` with exact **`+0.000000` ROC-AUC delta**.

2. **Fused Log-Odds (`M >= 2`, Plug-In `argus-v3` Slot):**
   $$z_{\text{base}} = \frac{\sum_{m \in \mathcal{P}} w_m z_m}{\sum_{m \in \mathcal{P}} w_m}, \qquad \Delta z_{\text{boost}} = \alpha_{\text{boost}}\,\operatorname{softplus}_\beta(z_v - \tau_{\text{pos}}) \ge 0$$
   $$\Delta z_{\text{veto}} = -\big(\lambda_0 + \lambda_{\text{phys}}\,\rho_{\text{risk}}(\mathbf{c})\big)\,\underbrace{\sigma\!\left(\frac{\tau_{\text{veto}} - \bar{z}_v}{\kappa_v}\right)}_{\tilde{s}_v \in (0, 1)}\,\underbrace{\sigma\!\left(\frac{\tau_{\text{strong}} - z_{\text{base}}}{\kappa_s}\right)}_{\sigma(u) \in (0, 1)} \le 0$$
   $$z_{\text{fused}} = z_{\text{base}} + \Delta z_{\text{boost}} + \Delta z_{\text{veto}}$$
   where $\bar{z}_v = \operatorname{logit}(G_{\sigma=2.0} * \sigma(z_v))$ protects thin stroke edges adjacent to verified ink, and $\rho_{\text{risk}}(\mathbf{c}) \in [0, 1]$ combines local central-band air/void halo fraction, low weave coherence $(1 - c_4)$, and elevated surface-normal spread.

3. **Theorem 1 (Unconditional Monotonicity & Margin Amplification):** *At any fixed verifier state $\tilde{s}_v \in (0, 1)$ and CT-physics risk $\rho_{\text{risk}} \in [0, 1]$, for ALL $\lambda_0, \lambda_{\text{phys}} \ge 0$ and ALL $\kappa_s > 0$, the fused log-odds $z_{\text{fused}}$ is strictly monotonically increasing in $z_{\text{base}}$ with derivative strictly $\ge 1.0$:*
   $$\frac{\partial z_{\text{fused}}}{\partial z_{\text{base}}} = 1 + \frac{(\lambda_0 + \lambda_{\text{phys}}\rho_{\text{risk}})\,\tilde{s}_v}{\kappa_s}\,\sigma(u)\big(1 - \sigma(u)\big) \ge 1.0 \qquad \forall\, z_{\text{base}} \in \mathbb{R}$$
   *Proof:* Since $u = (\tau_{\text{strong}} - z_{\text{base}})/\kappa_s$ has $\partial u/\partial z_{\text{base}} = -1/\kappa_s$, differentiating $\Delta z_{\text{veto}} = -L\,\tilde{s}_v\,\sigma(u)$ gives $+ (L \tilde{s}_v / \kappa_s)\sigma(u)(1 - \sigma(u)) \ge 0$. Adding $1$ yields $\ge 1.0$ identically. $\square$  
   *Numerical verification (`lambda_0=0.55, lambda_phys=2.45, kappa_s=1.10`):* Across $z_{\text{base}} \in [-8, +8]$ under worst-case max-risk silent verifier, measured `min(dz_fused/dz_base) = 1.0004 >= 1.0`, `max = 1.6702` (analytical peak `1.6818`), and `fp16`/`bf16` extreme probabilities `{0.0, 1.0, 1e-7, 1-1e-7}` are 100% finite.

---

## 3. Challenge 3B-1 — Complementary Learned Upgrade (`<= 12–15 CU`): Frozen `g256_compassrope_qknorm_step_781000` Multi-Scale Adapter

### 3.1 Exact CompassRoPE Geometry & Anisotropy Proof (`patch_size=(8,8,8)`, `embed_dim=480`)

Inside `AlexSychovUN/atlas-mini-h-allowed`, `g256_compassrope_qknorm_step_781000` (`depth=10, heads=10, qk_norm=True, swiglu mlp_ratio=7.2, num_reg_tokens=4, rope_type="compass", rope_kwargs={"base": 100.0, "normalize_coords": "separate"}`) already produces **five free multi-scale 3D feature volumes** on every `256³` Track-A crop:
- `tokens` (`/8`): `(B, 480, 32, 32, 32)`
- `embed_skips[2]` (`/4`): `(B, 128, 64, 64, 64)`
- `embed_skips[1]` (`/2`): `(B, 64, 128, 128, 128)`
- `embed_skips[0]` (`/1`): `(B, 32, 256, 256, 256)`
- Optional `decoder.refine` (`/1`): `(B, 32, 256, 256, 256)`

**Exact Proof of the Naive Flat-Slab RoPE Distortion:** Under `normalize_coords="separate"`, each token grid axis $G_a = L_a / 8$ spans $[-1, +1]$ with per-voxel phase step $\Delta \tilde{a} / \Delta a_{\text{vx}} = (2 / G_a) / 8$. Feeding a flat labeled training slab `(24, 192, 192)` ($G_z = 3, G_y = G_x = 24$) directly into the frozen ViT produces:
$$\frac{\text{Z RoPE step}}{\text{XY RoPE step}} = \frac{24}{3} = \mathbf{8.000\times}, \qquad \frac{\text{Z RoPE step}}{\text{256³ Cube step}} = \frac{32}{3} = \mathbf{10.667\times}$$
and for `(16, 192, 192)` ($G_z = 2$), **`12.000×` Z-to-XY** and **`16.000×` vs `256³`** — scrambling normal-axis self-attention!

### 3.2 Ranked Hypothesis Tournament for Train/Inference Geometry Parity (Challenge 3B-1)

| Rank | Hypothesis | Z/XY RoPE Ratio | Track-A Extra ViT Cost | Verdict |
| :---: | :--- | :---: | :---: | :--- |
| **#1 (WINNER — Primary Track A & B)** | **H3B1-C: Geometric-Only Smooth `96³`/`128³` Cylindrical Warp Embedding (`embed_flat_slab_into_isotropic_cube`) + Multi-Scale Surface Trilinear Sampling (`CompassRoPEParitySampler`) + Zero-Init `DinoVolTeacherGuidedAdapter`** | **`1.000×`** (exact match to pretraining `local_crops_size = 96³` & `global_crops_size = 256³`!) | **`0.0` extra ViT passes!** Reuses the free `atlas-mini-h-allowed` `256³` features directly via `F.grid_sample`. | **ADOPT.** Verified cylindrical warp + trilinear round-trip correlation **`0.99929`**, `MAE = 0.265`, max unit-normal error **`1.19e-07`**. Zero synthetic ink (strictly geometric coordinate warping of real CT slabs). |
| **#2 (Fast Flat-Slab Ablation)** | **H3B1-B: Isotropic Physical-Pitch RoPE Override (`make_isotropic_rope_coords_3d(..., mode="physical_256")`) on Flattened Slabs** | **`1.000×`** (`1.000×` vs `256³`) | Requires either running the ViT again per sheet slab (`K×` latency) OR accepting flat-vs-curved feature shift. | **RETAIN as Run P3-2 control ablation** to directly measure the value of curved `96³` warp parity vs patched flat-slab RoPE. |
| **#3 (REJECTED)** | **H3B1-A: Naive Anisotropic `(24, 192, 192)` Slab Feeding with `normalize_coords="separate"`** | **`8.000×`** (`10.667×` vs `256³`) | Same as H3B1-B. | **REJECT.** Proven `8×–16×` Z-RoPE distortion. |

### 3.3 `DinoVolTeacherGuidedAdapter` Architecture, Zero-Init Guarantee & Exact VRAM / CU Budget

To prevent the `602 MB/sample` activation explosion of naively sampling `/8` (`480 ch`) across all `17` depth slices at `192²`, `CompassRoPEParitySampler` applies **Nyquist-matched multi-scale surface decimation**:
- **`/1` (`skip1` 32 ch, optional `+refine1` 32 ch):** sampled at full `D = 17` (`layers = [-8..+8]`, `(H_s, W_s)`) and fused into `SteerableSO2Stem3D` (`InstanceNorm3d`) via **`ZeroInitFiLM3DFusion`** (`h * (1 + tanh(gamma)) + beta + res_scale * t`, initialized to exact `0`) *before* `AntiBleedSurfaceLockLSEPool`.
- **`/2` (`skip2` 64 ch):** sampled at 5 Nyquist-matched depths `[-4, -2, 0, +2, +4]` at `(H_s/2, W_s/2)` (`320 ch`) -> `ZeroInitScale2DInjector` at U-Net Stage `/2`.
- **`/4` (`skip4` 128 ch):** sampled at 3 canonical offsets `[-3, 0, +3]` (explicitly encoding `-d` pressed neighbor / recto / `+d` verso!) at `(H_s/4, W_s/4)` (`384 ch`) -> `ZeroInitScale2DInjector` at U-Net Stage `/4`.
- **`/8` (`tokens` 480 ch):** sampled at `d = 0` at `(H_s/8, W_s/8)` (`480 ch`, **`17×` lower VRAM** with zero Nyquist loss!) -> `ZeroInitScale2DInjector` (bottleneck `96`, `Dropout2d(0.15)`) at U-Net Stage `/8`.
- **Pure `InstanceNorm` / `GroupNorm` throughout** (zero cross-scroll BatchNorm drift).
- **Verified Numerical Properties:** `1,783,746` trainable parameters; Step-0 zero-init identity equivalence max error = **`0.00e+00`**; all 4 scale injectors + student stem receive strictly positive finite gradients on step 1; `bfloat16` autocast 100% finite on extreme `5×` inputs.

#### Exact Verified VRAM & Compute Unit (CU) Budget (4,000 Steps, `192×192`, `D = 17`, `bf16`/`fp16` AMP)

| 3B-1 Training Configuration | Trainable Params | Peak VRAM (Est.) | Est. Colab L4 CU | Est. Colab A100 CU | Est. L4 Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Offline-Cached Teacher (`B=8, 192²`) [RECOMMENDED]** | `1,783,746` | **`3.69 GB`** (`<< 16 GB`) | **`1.43 CU`** | **`1.80 CU`** | `0.47 h` |
| **Offline-Cached Teacher (`B=16, 192²`)** | `1,783,746` | **`6.11 GB`** (`<< 16 GB`) | **`1.43 CU`** | **`1.80 CU`** | `0.47 h` |
| Online Frozen `96³` Backbone (`B=8, 192²`) | `1,783,746` | **`5.58 GB`** (`<< 16 GB`) | `3.00 CU` | `3.97 CU` | `1.50 h` |
| Online Frozen `96³` Backbone (`B=4, 192²`) | `1,783,746` | **`4.38 GB`** (`<< 16 GB`) | `3.00 CU` | `3.97 CU` | `1.50 h` |

*Note:* Offline-caching the `96³`-warped multi-scale teacher tensors once across 9–25 prize-legal training segments costs `~0.5 CU` one-time (included in the `1.43 / 1.80 CU` totals above!), allowing **all 4 Turn-3 ablations below to complete strictly within `<= 12 CU` total**!

---

## 4. Falsifiable Turn-3 Ablation Matrix (`<= 12 CU` Total) & Hard Promotion Gates

### 4.1 Execution Sequence (Immediate Jan 10 Track-A First, Then Standalone 3B-1 Upgrade)

| Run ID | Track / Phase | Exact Configuration | Est. CU / Peak VRAM | Exact Hypothesis Falsified |
| :---: | :---: | :--- | :---: | :--- |
| **T3-0** | **3A Immediate (`0.2 CU`)** | Staged `reader-v3 (+ Q4^FFT)` + **`splat_sheets_pressed_seam_3d`** (all $K$ sheets incl. ink-free, `use_fiber_jump=True`, `band_3d`/`normal_3d`) on `256³` Track-A crops (`0841`, `1447`). | `0.2 CU` / `~4.2 GB` (`+192 MB` RAM) | **Falsifies H3A-3:** Must cut `PHerc. 1447` `elai_nbr_bleed` from `0.31–0.41` to **`<= 0.15`**, keep `elai_air_spill <= 0.20`, `H_sheet >= 0.88`, and **`>= 0.00` `3D-AUC` delta** vs standard `(-1..+2)` extrusion on `reader-v3` and `P2-3`. |
| **T3-1** | **3B-2 Primary (`0.4 CU`)** | Fit monotonic `(T, b)` strictly on prize-legal `z < floor(2*Z/3)` val slices; run **`CalibratedMultiReaderFusion` (`M=2`: `reader-v3 + Q4^FFT` + `SteerableSO2 P2-3`)** -> `splat_sheets_pressed_seam_3d` (+ optional `M=3` with `argus-v3`). | `0.4 CU` / `~5.0 GB` | **Falsifies H3B2-D:** Must match/beat `reader-v3` `3D-AUC` (`0841 >= 0.88`, `1447 >= 0.83`) while slashing Blank/Crack `FPR@0.5` and `elai_air_spill <= 0.18` & `elai_nbr_bleed <= 0.15`. |
| **T3-2** | **3B-1 Control (`1.8 CU`)** | `DinoVolTeacherGuidedAdapter` trained on 9->25 prize-legal segments (`z < floor(2*Z/3)`) via **H3B1-B flat-slab `physical_256` RoPE** (`4,000` steps, `AMbLSClDiceLoss`, `InstanceNorm`, `MultiSnapshotSWA`). | `1.8 CU` / `~6.1 GB` | Establishes patched flat-slab frozen-teacher ceiling and isolates flat-vs-curved feature gap on Track-A `256³` crops. |
| **T3-3** | **3B-1 Primary (`3.0–4.0 CU`)** | **`DinoVolTeacherGuidedAdapter`** trained via **H3B1-C `96³` smooth cylindrical warp embedding** (`embed_flat_slab_into_isotropic_cube` + `CompassRoPEParitySampler`, `4,000–5,000` steps, `B=8..16`, `bf16`, `SWA(5)`). | `3.5 CU` / `~5.6 GB` | **Falsifies H3B1-C:** Must lift standalone zero-leakage reader on held-out `0841`/`1447` from `0.65/0.63 -> >= 0.80–0.83+` AUC with Blank `FPR@0.5 <= 1.0%` and `0` extra Track-A ViT latency. |
| **T3-4** | **3B-1 + 3B-2 Final (`0.4 CU`)** | Promote `T3-3` (`P3-1`) into `CalibratedMultiReaderFusion` alongside `reader-v3 (+ Q4^FFT)` (+ optional `argus-v3`) -> `splat_sheets_pressed_seam_3d`. | `0.4 CU` / `~5.5 GB` | Final Jan 10 Track-A submission candidate + Track-B standalone `T3-3` release. |

**Total End-to-End Turn-3 Compute Budget:** `0.2 + 0.4 + 1.8 + 3.5 + 0.4 = 6.3 CU` (with a full `2×` margin for hyperparameter/corpus expansion staying strictly **`<= 12–15 CU`** and peak VRAM **`<= 6.1 GB << 16 GB`**).

### 4.2 Hard Quantitative Promotion Gates

| Benchmark Suite | Metric | Phase-2 Reference | **Turn-3 Hard Promotion Gate** | Action If Gate Missed |
| :--- | :--- | :--- | :--- | :--- |
| **Track-A `PHerc. 1447` `256³`** | `elai_nbr_bleed` | `0.314` (`extrude`) / `0.408` (`band_hessian`) / `0.580` (`NormalRay`) | **`<= 0.15`** (Target `<= 0.10`) | Raise `beta_comp` (`3.0 -> 4.0`) or tighten `tau_recto_comp` (`0.65 -> 0.55`); audit `msk_k` completeness on blank neighbor sheets. |
| **Track-A `PHerc. 1447` / `0841`** | `elai_air_spill` & `H_sheet` | `reader-v3`: `air_spill=0.3764`; `band_hessian`: `0.1886`, `H_sheet=0.903` | **`elai_air_spill <= 0.20`** AND **`H_sheet >= 0.88`** | Increase `s_null_anchor` (`-3.0 -> -2.4`) or enable `band_3d` dense weighting (`band_weight=0.65`). |
| **Track-A `3D-AUC` Non-Regression** | `3D-AUC` Delta vs `(-1..+2)` | Wave-1 geodesic: `-0.08` drop; `band_hessian`: `97.5%` retained | **`>= 0.00` `3D-AUC` delta** on both `reader-v3` and `P2-3` | Verify `bandmax4` retention on real crops; loosen `tau_verso_comp` (`1.05 -> 1.20`) if `bandmax4 < 0.96`. |
| **Track-A `PHerc. 0841` & `1447` 3D Crops** | End-to-End `3D-AUC` | `reader-v3`: `0.8524` (`0841`), `0.8161` (`1447`); `256³`: `0.8204` / `0.7700` | **`0841 >= 0.88`** AND **`1447 >= 0.83`** (via `3B-2 + Q4^FFT + 3A`) | Plug `argus-v3` into `M=3` primary tier and promote `T3-3` (`P3-1`) into primary ensemble. |
| **Track-B Standalone `T3-3` (`P3-1`)** | Zero-Leakage `0841` / `1447` / `0814` / Blank FPR | `P2-3` (`9` segs): `0.6535` (`0841`), `0.6297` (`1447`), `0.686` (`0814`), `0.0046%` FPR | **`0841 >= 0.82`**, **`1447 >= 0.78`**, **`0814 >= 0.72`**, **Blank `FPR@0.5 <= 1.0%`** | Expand audited prize-legal training segments `9 -> 20–25` (`PHerc. 0139`, `Paris 4`, `1667`), add `refine1` (`/1`) skip. |
| **Track-A Compute & Compliance** | Latency, VRAM & Prize Legality | `10.9 s/cube`, `~4 GB` VRAM | **`<= 15 s/cube`**, **`<= 16 GB` VRAM**, **`0` `z >= floor(2*Z/3)` voxels**, **`0` `#2946` / `jeff-sub8` weights** | Port `splat_sheets_pressed_seam_3d` scatter to PyTorch GPU (`< 0.1 s/cube`) and disable `use_fiber_jump` if CPU-bound. |

---

## 5. Methods & Provenance Summary
All numerical diagnostics in Sections 1–3 were generated directly by `turn3_3d_seam_tournament/turn3_operators.py` and verified end-to-end in `fp32`, `fp16`, and `bf16` via the automated Turn-3 verification script (zero synthetic ink accuracy claims; strictly geometric, physical, monotonicity, RoPE-frequency, and runtime/VRAM verification).
