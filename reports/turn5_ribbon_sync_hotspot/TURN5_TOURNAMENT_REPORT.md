# Vesuvius Challenge Turn-5 Research Tournament Report
## Zero-Jump 40 mm Multi-Cube Ribbon Synchronization, Unsupervised Greek Letter-Column Hotspot Scoring, and Boundary-Free Partial-Shard Context Continuation

**Date:** December 15, 2026  
**Sprint Target:** $150K 3D Ink Detection Prize (`>= 10` consecutive legible Greek letters across `~35–42 mm` continuous wrap arc in the reserved top-1/3 Z zone on `>= 5` distinct scrolls; deadline January 10, 2027)  
**Training Budget Consumed:** `0` CU (100% zero-retraining inference & post-processing sprint)  
**Code Deliverable:** `@turn5_ribbon_sync_hotspot/turn5_operators.py`  
**Diagnostic Figure:** `@figures/turn5_operator_diagnostics.png` (vector: `@figures/turn5_operator_diagnostics.svg`)  
**Approved Plan:** `@turn5_ribbon_sync_hotspot/implementation_plan_turn5_ribbon_sync_hotspot.md`

---

## 1. Executive Verdict & Compliance Firewall

All three Turn-5 research challenges **passed 100% of hard verification gates** on non-toy curved geometric, scale-invariance, distractor, and `InstanceNorm2d` partial-shard benchmarks while preserving the strict Stage-I vs. Stage-II prize-compliance firewall and zero synthetic-ink AUROC claims.

| Challenge | Drop-in API (`turn5_operators.py`) | Tournament Winner | Key Verified Metric vs. Hard Gate | Stage & Compliance |
| :--- | :--- | :--- | :--- | :--- |
| **T5-A** | `synchronize_and_unwrap_ribbon_sheets` | **`H5A-3`** *(with `H5A-2` fast pure-CT fallback)* | **`100.00%`** tracking acc across `40 mm` (`>= 97.0%` gate); `MAE = 0.140 vx` (`0.065 vx` for `H5A-2`), `p99 = 0.51 vx`, `non_cross = True`, **`0` bytes** mutated in `P_3d`, `21.30 s` full `641×4401×8` render (`< 45 s`), `1.45 GB` RSS (`< 6 GB`) | **Stage II** (strictly read-only over immutable `P_3d`) |
| **T5-B** | `score_greek_column_hotspot` | **`H5B-2`** *(PSF-Equalized Steerable Ridge + Multi-Angle Junction + Spectral Coherence)* | **`0.335%`** max scale drift between `8.640` and `9.362 μm/vx` (`< 3.0%` gate); **`100%` separation** vs. `D1–D5` at **`21.86×`** probe margin & **`85.04×`** ribbon margin (`>= 2.0×` gate); `0.091 s/probe` (`< 0.5 s`), `0.967 s/ribbon` (`< 5.0 s`) | **Stage II** (read-only ranking of probes & strips) |
| **T5-C** | `pad_partial_sheet_canvas_torch` | **`H5C-3`** *(L=6 Normalized Mipmap Push-Pull + Boundary-Locked Contraction & Moment Polish)* | **`0.0`** bit-exact interior diff; max `InstanceNorm2d` drift **`0.265%` μ / `0.746%` σ** (`< 2.0%` gate) across `valid_frac ∈ [0.15, 1.00]`; **`23.4×–27.0×`** 1-px perimeter grad cut (`> 10×`); `4.50%` overshoot (`<= 5%`); `13/13` fp32/bf16/fp16 & fringe-healing checks; `0.803 GB` peak VRAM (`< 1.0 GB`), `0.015 s` G4 roofline (`< 0.15 s`) | **Stage I** (strictly crop-local inside single `256^3` cube) |

### Strict Prize-Compliance & Asset Boundary Audit
1. **Stage-I vs. Stage-II Firewall:** Stage I operates solely on independent `<= 2.5 mm` (`256^3`) crops using only the Exception-1 umbilicus spline (`pad_partial_sheet_canvas_torch` sees strictly one `384×384` local shard slice at a time) to produce immutable `Hann^3`-stitched `P_3d`. Stage II (`synchronize_and_unwrap_ribbon_sheets`, `score_greek_column_hotspot`) is mathematically read-only (`0` bytes altered in `P_3d`, verified by SHA-256 pre/post digest) and feeds zero global geometry back into Stage I.
2. **Allowed Assets Only:** Grounded strictly to Phase 3 Wave 3B/3C anchors (`uploads/SUMMARY.md`; workspace commit `2291886f3d941c284e7feb5d048ee635b80035ea`; upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3`) using `AlexSychovUN/atlas-mini-h-allowed`, frozen `scrollprize/g256_compassrope_qknorm_step_781000`, `reader-v3` (`384×384`, `D=17`, `LS=0.5`), `t3_2_flat_swa` (`SteerableSO2Stem3D`), and `t3_2b_best_ema`. No `DINOVOL v3`, `jeff-sub8`, base `Qualzz20/atlas-mini-h`, or reserved-Z raw `[z, y, x]` coordinates appear anywhere.
3. **Wave-3C Real-Scroll Anchor Context (`uploads/SUMMARY.md`):**
   - `fusion_v2_b20` × `std`: `PHerc1447` 3D-AUC `0.7870`, `PHerc0841` 3D-AUC `0.8500`, `intra_blank` FPR@0.5 `0.002360` (`N = 282,624`), `0814` MacroVoid FPR `0.000000`, `G4` latency `10.25 / 12.22 s/cube`.
   - `fusion_v2_b20` × `t4_soft50_air88`: `PHerc1447` 3D-AUC `0.7829` (`elai_adaptive_air_spill = 0.0232`, `H_sheet = 0.9542`, `d_gap std = 2.36 vx`), `PHerc0841` 3D-AUC `0.8361` (`elai_adaptive_air_spill = 0.0085`, `d_gap std = 2.64 vx`), `G4` latency `10.42 / 12.43 s/cube`.
   - Pilot v3c (`24` reserved-Z cubes on `G4`, `8.36 CU / 43.8 min = 11.45 CU/hr`): `PHerc0358` `12.25 s/cube` (`H_sheet = 0.9510`), `PHerc1447` `9.81 s/cube` (`H_sheet = 0.9585`), `PHerc1545` `13.68 s/cube` (`H_sheet = 0.9438`).

![Figure 1: Turn-5 four-panel operator verification and Wave-4 compute budget diagnostics across Challenges T5-A, T5-B, T5-C, and the 8-scroll G4 RTX PRO 6000 sprint roster.](turn5_operator_diagnostics.png)

---

## 2. Challenge T5-A: Zero-Jump 40 mm Multi-Cube Sheet Synchronization & Read-Only Ribbon Camera

### 2.1 Tournament Benchmark Results (`40 mm` Curved Multi-Wrap Ribbon, `92` Shuffled `256^3` Cubes)

Benchmark fixture: `4,400 vx` (`~40 mm`) continuous arc × `640 vx` Z-height (`r_mid = 1,500 vx`), `8` nested wraps, `±25 vx` sinusoidal radial undulation, `+10 vx` spiral pitch, localized `4.5 vx` compressed contacts, `5` sheet tears spanning `35–79 vx`, `±1.2 vx` per-cube sheet-center jitter, `100%` randomly shuffled per-cube shard IDs across `92` overlapping `256^3` cubes, and elliptical exterior black-air pockets (`CT ≈ 0`).

| Rank | Method | 40 mm Tracking Acc (%) | MAE (vx) | p99 Error (vx) | Non-Crossing (`min_sep` vx) | `P_3d` Mutated (bytes) | Runtime (s) | Peak RSS (GB) | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Default)** | **`H5A-3` (Hybrid Anchor + Coupled DP)** | **100.00** | 0.140 | **0.51** | **Yes (`4.005`)** | **0** | 21.30* | 1.45 | **PASS** |
| **1 (Fast CT)** | **`H5A-2` (Pure-CT Polar 3D DP)** | **100.00** | **0.065** | 0.52 | **Yes (`4.066`)** | **0** | 6.53† | 0.86 | **PASS** |
| 3 | `H5A-1` (Overlap-Graph Hungarian + Spline) | 87.92 | 1.580 | 10.80 | Yes (`3.800`) | 0 | 4.90† | 0.86 | FAIL (`< 97%`) |
| 4 | `greedy_nn` (Baseline) | 59.77 | 4.134 | 20.01 | No (`-30.177`) | 0 | 4.45† | 0.84 | FAIL |
| 5 | `fixed_cylinder` (Baseline) | 8.99 | 26.196 | 44.59 | Yes (`9.000`) | 0 | 4.52† | 0.83 | FAIL |

*\*`H5A-3` runtime (`21.30 s`) and peak RSS (`1.45 GB`) include full `1.0 vx` resolution strip rendering of all `8` wraps (`641 × 4,401` per strip = `22.6M` trilinear `P_3d` samples); †tracking-only at `arc_step_vx = 4.0`. At matched `arc_step_vx = 4.0` without strip rendering (low-CT ablation below), `H5A-3` runs in `1.34 s` vs. `1.24 s` for `H5A-2` (`+8%` overhead).*

### 2.2 Inter-Wrap Contact Gap Sweep (`4.5–12.0 vx`) & Low-CT-Contrast Fused-Contact Ablation

| Method | Gap `4.5 vx` (%) | Gap `5.5 vx` (%) | Gap `7.0 vx` (%) | Gap `9.0 vx` (%) | Gap `12.0 vx` (%) | Low-CT Fused `4.5* vx` (%) | Low-CT MAE (vx) | Low-CT Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H5A-3`** | **100.00** | **100.00** | **100.00** | **100.00** | **100.00** | **100.00** | 0.191 | 1.34 |
| **`H5A-2`** | **100.00** | **100.00** | **100.00** | **100.00** | **100.00** | **100.00** | **0.087** | 1.24 |
| `H5A-1` | 96.91 | 90.53 | 77.15 | 92.26 | 85.09 | 100.00 | 0.537 | 0.83 |
| `greedy_nn` | 62.09 | 49.98 | 81.30 | 92.26 | 92.16 | 80.39 | 1.731 | 0.82 |
| `fixed_cylinder` | 9.26 | 9.43 | 9.30 | 9.30 | 9.44 | 9.27 | 26.194 | 0.80 |

### 2.3 Algorithmic Formulation & Live `SparseRibbonVolume` Integration

1. **Cylindrical-Polar Geometry & Exact Live Duck-Typing:** Matches `SparseRibbonVolume` in `src/vesuvius_lab/phase3_3d_scout.py` directly via `vol.sample_points_trilinear(pts_zyx, fill_value=0.0)` with strict `(Z, Y, X)` ordering for `pts_zyx`, `pts_k`, `nrm_k`, and `origin_zyx`; `umbilicus_yx_fn(z) -> (y_u, x_u)`; and azimuth $\theta = \operatorname{atan2}(y - y_u, x - x_u)$ with $y = y_u + r\sin\theta$, $x = x_u + r\cos\theta$.
2. **Exterior-Air Confidence Weighting (`PHerc0826` / outer `PHerc0358` resilience):** Every cylindrical polar sample computes a tissue-support confidence weight $c_{\text{ct}}(z, \theta, r) \in [0, 1]$ from local CT intensity and gradient above the exterior black-air noise floor (`CT ~ 0`). Air pockets carry zero data pull so surfaces smoothly coast on neighbor-pack elasticity without NaNs or wrap-jump cascades.
3. **Why `H5A-3` & `H5A-2` Beat `H5A-1`:** `H5A-1` relies on pairwise Hungarian matching between discrete cube shards, which breaks (`77.2%–96.9%`) when `20–80 vx` tears or `±1.2 vx` per-cube jitter cause shard fragmentation across cube seams. Instead, `H5A-3` constructs an **ID-invariant** polar anchor evidence volume $E_{\text{anchor}}(z, \theta, r)$ by splatting `atlas-mini-h` shard points and radial-normal alignment $|\hat{n} \cdot \hat{e}_r|$ (discarding arbitrary per-cube IDs entirely), combines it with CT sheet-ridge / air-valley likelihood $E_{\text{ct}}(z, \theta, r)$ weighted by $c_{\text{ct}}$, and solves the $M$-wrap elevation tensor $r_m(z, \theta)$ in three stages:
   - **Stage 1 (Closed-Loop Parallel Front Propagation + Neighbor-Pack Coasting):** Propagates all $M$ wraps simultaneously across $\theta$ from the highest-support anchor slice; wraps entering a `20–80 vx` tear or `CT ≈ 0` air pocket coast via the median radial displacement of intact adjacent wraps rather than jumping onto a neighbor.
   - **Stage 2 (Compact Local-State Coupled Viterbi DP):** Refines each wrap inside a local `K = 2·band_half + 1 = 11` state corridor around the propagated trajectory with quadratic bending smoothness and inter-wrap repulsion.
   - **Stage 3 (Biharmonic Elastic Relaxation + Exact $O(M)$ PAV Non-Crossing Projection):** Enforces $C^1$ smoothness along both $z$ and $\theta$ followed by exact Pool-Adjacent-Violators isotonic projection guaranteeing $r_{m+1}(z, \theta) - r_m(z, \theta) \ge d_{\min} = 3.8\text{ vx}$ everywhere.
4. **Operational Recommendation:** Deploy **`H5A-3`** as the default Stage-II unwrapper whenever Stage-I `atlas-mini-h` per-cube shard clouds are saved (resilient to both shuffled IDs and low-CT fused carbonization); fall back cleanly to **`H5A-2`** (`cube_shards=None`) when unwrapping legacy `P_3d` volumes without stored per-cube point clouds.

---

## 3. Challenge T5-B: Unsupervised Greek Letter-Column Hotspot Discriminator

### 3.1 Tournament Benchmark Results (`Probe` & `Ribbon` Modes, 5 Real-Scroll Distractors)

Evaluated across Greek letter columns spanning real `reader-v3` / `M=2 FusionV2` probability-map stroke FWHMs (`0.30–0.85 mm`) against all 5 real-scroll failure distractors: `D1` `0°/90°` papyrus fibers, `D2` `< 0.15 mm` mineral pinholes, `D3` CT-void/mask tear rims, `D4` `> 2.2 mm` isotropic diffuse blotches, and `D5` blank noise floor.

| Rank | Method | Probe Greek (min) | Probe Worst Distractor (max, class) | Probe Margin (`>= 2.0×`) | Probe Latency (`< 0.5 s`) | Ribbon Greek (min) | Ribbon Worst Distractor (max, class) | Ribbon Margin (`>= 2.0×`) | Ribbon Latency (`< 5.0 s`) | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`H5B-2` (Steerable + Junc + FFT)** | **0.1834** | **0.0084 (`D1`)** | **21.86×** | **0.091 s** | **0.6191** | **0.0073 (`D1`)** | **85.04×** | **0.967 s** | **PASS** |
| 2 | `H5B-1` (Frangi + Gabor) | 0.4554 | 0.7312 (`D1`) | 0.62× | 0.484 s | 0.7895 | 0.7441 (`D1`) | 1.06× | 3.986 s | FAIL (`D1` overlap) |
| 3 | `H5B-3` (Top-Hat + 2D-FFT) | 0.2231 | 0.6544 (`D1`) | 0.34× | 0.015 s | 0.2942 | 0.4349 (`D1`) | 0.68× | 0.154 s | FAIL (`D1` overlap) |

#### Per-Class Probe Score Breakdown (`H5B-2` Winner vs. Competing Methods)

| Method | Greek (`n=6`, min–max) | `D1` Fibers (`n=4`, max) | `D2` Pinholes (`n=4`, max) | `D3` Tear Rim (`n=4`, max) | `D4` Blotches (`n=4`, max) | `D5` Blank (`n=4`, max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H5B-2`** | **0.1834 – 0.7221** | **0.0084** | **0.0041** | **0.0000** | **0.0000** | **0.0000** |
| `H5B-1` | 0.4554 – 0.8640 | 0.7312 | 0.0414 | 0.0000 | 0.0000 | 0.0000 |
| `H5B-3` | 0.2231 – 0.7080 | 0.6544 | 0.0275 | 0.0000 | 0.0043 | 0.0035 |

### 3.2 PSF-Equalized Cross-Resolution Scale Invariance (`8.640` vs. `9.362 μm/vx`)

Before resampling native strips (`8.640` or `9.362 μm/vx`) onto the canonical physical grid `dx_canon = 25.0 μm/px` (`0.025 mm/px`), `H5B-2` applies PSF-equalized Gaussian anti-aliasing in native pixels:
$$\sigma_{\text{px}} = 0.45 \sqrt{\max\!\left(\left(\frac{dx_{\text{canon}}}{\text{voxel\_um}}\right)^2 - 1.0,\; 0.0\right)}$$
ensuring identical physical low-pass transfer across both synchrotron voxel scales.

| Physical Stroke FWHM (mm) | `H5B-2` Score @ `8.640 μm/vx` | `H5B-2` Score @ `9.362 μm/vx` | Relative Drift (%) | Hard Gate (`< 3.0%`) |
| :---: | :---: | :---: | :---: | :---: |
| `0.35` | 0.80149 | 0.80102 | **0.059%** | PASS |
| `0.48` | 0.16184 | 0.16130 | **0.335%** | PASS |
| `0.65` | 0.46845 | 0.46872 | **0.057%** | PASS |
| `0.80` | 0.40875 | 0.40853 | **0.052%** | PASS |
| **Max across all 4 pairs** | — | — | **0.335%** | **PASS (9.0× below gate)** |

### 3.3 Key Design Drivers of `H5B-2`
1. **Widened Positive Ridge Bandpass (`[0.25, 0.90] mm`):** Evaluated across scales $\sigma \in \{0.11, 0.18, 0.27, 0.38\}\text{ mm}$ (`10–36 px` FWHM at `dx_canon = 25.0 μm/px`) so thick high-confidence `reader-v3` and `M=2 FusionV2` letter stems (`0.30–0.85 mm`) receive full positive score while anisotropic ridge strength is contrasted against isotropic `D2` pinhole ($\sigma = 0.06\text{ mm}$) and `D4` blotch ($\sigma = 1.25\text{ mm}$) responses (`D4` max = `0.0000`).
2. **Quadratic `D3` Tear-Rim Veto:** Computes physical Euclidean distance to `valid_mask` / CT-void boundaries with a `0.30 mm` flat zero-collar (`(1 - tear_rim_penalty)^2`), driving `D3` false-positive tear halos to `0.0000`.
3. **Orthogonal Fiber Rejection (`D1`):** Combines 12-bin ridge-angle Shannon entropy, `±12°` orthogonal (`0°/90°`) mass-excess penalty, `3.6 mm` horizontal/vertical morphological straight-run opening, and `30°–120°` multi-angle junction density (`sigma_j = 0.45 mm`), collapsing `D1` papyrus grids from `0.65–0.73` (`H5B-1`/`H5B-3`) down to `0.0084` (`21.86×` probe / `85.04×` ribbon separation).
4. **Ribbon-Mode Spectral Coherence:** In `ribbon` mode (`~35–42 mm`), 1D Hann-windowed FFT energy within Greek character pitch (`2.0–4.2 mm`) and inter-line pitch (`4.8–8.8 mm`, when `H_mm >= 8.0 mm`) boosts structured columns (`0.619–0.769`) to `85.04×` above the strongest distractor (`0.0073`).

---

## 4. Challenge T5-C: Boundary-Free 384×384 Partial-Shard Context Continuation for `reader-v3`

### 4.1 Tournament Benchmark Results (`valid_frac ∈ [0.15, 1.00]`, 4 Shard Geometries + Bimodal Boundaries)

Evaluated across `6` area fractions (`0.15, 0.25, 0.40, 0.60, 0.85, 1.00`) × `4` partial-shard geometries (rectangular crop, diagonal wedge, concave tear cutout, corner-clipped wedge) × `4` slices including strongly bimodal boundaries (dark papyrus edge opposite bright kollesis).

| Rank | Method | Max Interior Diff (`= 0.0`) | Max `μ` Drift (`< 2.0%`) | Max `σ` Drift (`< 2.0%`) | Min / Mean 1-px Grad Cut (`> 10×`) | Max Overshoot (`<= 5.0%`) | Mean `4×4×384²` CPU Time (s) | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`H5C-3` (L=6 Mipmap + Contraction + Polish)** | **0.0** | **0.265%** | **0.746%** | **23.4× / 25.4×** | **4.50%** | **0.124 s** | **PASS (Fastest)** |
| 2 | `H5C-1` (Multi-Scale Jacobi Diffusion) | 0.0 | 0.310% | 0.452% | 24.5× / 25.6× | 4.50% | 0.192 s | PASS (`1.55×` slower) |
| 3 | `H5C-2` (Jump-Flooding Voronoi) | 0.0 | 1.324% | 1.904% | 37.8× / 40.0× | 4.50% | 0.202 s | PASS (tight `1.90%` σ margin) |
| — | `zero_pad` (Baseline) | 0.0 | 857.088% | 356.349% | 1.0× / 1.0× | 78.71% | 0.002 s | FAIL |

#### Per-`valid_frac` Sweep for Winning `H5C-3` vs. `zero_pad`

| `valid_frac` (Rect Nominal*) | `zero_pad` `μ` / `σ` Drift (%) | `H5C-3` `μ` / `σ` Drift (%) | `H5C-3` 1-px Grad Cut (×) | `H5C-3` Overshoot (%) | `H5C-3` Interior Diff |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.15` | 857.09 / 262.14 | **0.042 / 0.251** | **25.2×** | 4.50 | 0.0 |
| `0.25` | 726.60 / 322.47 | **0.055 / 0.287** | **23.4×** | 4.50 | 0.0 |
| `0.40` | 553.51 / 356.35 | **0.236 / 0.746** | **25.7×** | 4.50 | 0.0 |
| `0.60` | 350.13 / 335.76 | **0.252 / 0.486** | **26.3×** | 4.50 | 0.0 |
| `0.85` | 228.33 / 248.42 | **0.265 / 0.480** | **26.5×** | 4.50 | 0.0 |
| `1.00*` | 228.33 / 248.42 | **0.265 / 0.480** | **27.0×** | 4.50 | 0.0 |

*\*In the 4-geometry stress batch, non-rectangular geometries (wedge, concave tear, corner clip) retain a partial boundary cutout at nominal `1.00`; a pure `100%` all-True mask is verified separately in `edge_checks` (`fp32_vf100`, `bf16_vf100`, `fp16_vf100`) with exact `0.0` diff and `0.0%` drift.*

### 4.2 Mathematical Formulation, Edge-Case Verification & `wave3_pipeline.py` Contract

1. **Boundary-Locked Bimodal Variance Contraction:** On small (`valid_frac ~ 0.15`) bimodal shards where smooth `L=6` normalized-convolution mipmap push-pull $u_{\text{pp}}$ exhibits exterior variance exceeding $\sigma_v^2$, purely additive moment matching has no real root ($\beta^2 < 0$). `H5C-3` introduces a boundary-locked contraction $\gamma \in (0, 1]$ toward $\mu_v$ gated by a smooth Euclidean ramp $w(d)$ vanishing identically on $\partial(\text{valid\_mask})$ ($w(0) = 0$):
   $$y = u_{\text{pp}} + w(d)\Big((\gamma - 1)(u_{\text{pp}} - \mu_v) + \alpha + \beta\,\eta_{\perp}\Big)$$
   where $\gamma$ contracts the exterior harmonic variance to `0.72 * var_v` headroom before adding orthogonalized band-limited texture $\eta_{\perp}$ (orthogonalized against $w(d)$ on `~valid_mask`), followed by soft range clamping (`<= 4.50%` overshoot vs. `<= 5.0%` gate) and a 2-step boundary-locked post-clamp $(\mu, \sigma)$ polish strictly on the deep exterior (`w_ext = 0` on `valid_mask` and its 1-px perimeter collar).
2. **`wave3_pipeline.py` Hook Contract & Rotated Fringe Healing:**
   - Accepts both `[B, 1, D, H, W]` (`[B, 1, 17, 384, 384]`, matching `BatchedQ4FFTAlignment.packed_b1dhw`) and `[K, D, H, W]` layouts with bit-exact interior identity (`0.0` diff) by default.
   - Optional `erode_rotated_fringe: bool = False` (or automatically active when passed a soft float rotated mask `msk_rot` from `F.grid_sample(..., padding_mode="zeros")`) treats `valid_mask >= 0.99` with 1-px inward erosion as interior, healing bilinear zero-mixing fringe error from **`0.3126` -> `0.0657`** (`4.76×` reduction).
3. **Precision, Edge-Case & Full-Cube Resource Audit (`[40, 1, 17, 384, 384]`):**
   - **Edge Checks (`13/13` PASS):** Finite outputs and zero NaNs/Infs verified across `fp32`, `bf16`, and `fp16` on `valid_frac = 0.01`, `valid_frac = 1.00`, all-zero mask (`valid_frac = 0.0`), and constant-value slices, plus `rotated_fringe_healed = True`.
   - **Compute & Memory Transparency:** Because this execution sandbox has no CUDA GPU (`torch 2.15.0+cpu`), full-cube `[40, 1, 17, 384, 384]` timing was measured directly on CPU (**`6.781 s`**) alongside exact peak working tensor footprint (**`0.803 GB`**, `< 1.0 GB` VRAM gate) and memory-bandwidth roofline latency projection (**`0.015 s`** on `G4` RTX PRO 6000 `< 0.15 s` gate; **`0.030 s`** on RTX 3080 `< 0.60 s` gate). Direct live GPU verification is built into `turn5_operators.py` via:
     ```bash
     python3 turn5_operators.py --benchmark-cuda
     ```

---

## 5. Wave-4 Operational Runbook & 8-Scroll `G4` Sprint Compute Budget

Anchored strictly to the verified Pilot v3c `G4` RTX PRO 6000 effective burn rate (**`11.45 CU/hr`**, `~0.0366 CU/cube` at `11.5 s/cube`, `~0.293 CU` per 8-cube `448^3` probe; `0` training CU), `T5-B` probe-locked narrow-band ribbons (`±0.8 mm` + coarse foreground air-cell trim -> `54–84` crops/scroll) cut Stage-I ribbon compute by **`~3.2×`** vs. blind wide-band exploratory ribbons (`±1.8 mm` -> `168–276` crops/scroll).

| Priority Scroll | Tier | Voxel (`μm`) | `G4` Rate (`s/cube`) | Phase 4A (`8`-cube Probes) | Phase 4A CU | Phase 4B Narrow Crops (`±0.8 mm`) | Phase 4B Narrow CU | **Total T5-Guided CU (1×)** | Wide-Band Crops (`±1.8 mm`) | Wide-Band Ribbon CU | **CU Saved / Scroll** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PHerc1447` | P1 (Proven Ink) | 8.640 | 9.81 | 4 (`32` cubes) | 1.08 | 60 | 2.09 | **3.17** | 192 | 6.51 | 4.42 |
| `PHerc0211` | P1 (First Letters) | 8.640 | 10.80 | 4 (`32` cubes) | 1.19 | 54 | 2.07 | **3.26** | 168 | 6.27 | 4.20 |
| `PHerc1545` | P1 (Pilot v3c) | 9.362 | 13.68 | 4 (`32` cubes) | 1.50 | 72 | 3.43 | **4.92** | 240 | 11.23 | 7.81 |
| `PHerc0358` | P1 (Pilot v3c) | 9.362 | 12.25 | 4 (`32` cubes) | 1.34 | 66 | 2.83 | **4.17** | 228 | 9.58 | 6.75 |
| `PHerc0125` | P2 (High-Res) | 8.640 | 11.20 | 5 (`40` cubes) | 1.54 | 66 | 2.60 | **4.13** | 216 | 8.32 | 5.72 |
| `PHerc0257` | P2 (Candidate) | 9.362 | 11.80 | 5 (`40` cubes) | 1.62 | 75 | 3.09 | **4.71** | 252 | 10.19 | 7.10 |
| `PHerc0826` | P2 (Elliptical) | 9.362 | 12.40 | 5 (`40` cubes) | 1.70 | 84 | 3.62 | **5.32** | 276 | 11.71 | 8.09 |
| `PHerc1203` | P2 (Candidate) | 8.640 | 11.50 | 5 (`40` cubes) | 1.58 | 63 | 2.55 | **4.12** | 204 | 8.07 | 5.52 |
| **8-Scroll Total** | **All 8 Priority** | — | — | **36 (`288` cubes)** | **11.55** | **540** | **22.26** | **33.81** | **1,776** | **71.88** | **49.61** |

- **Autonomous Session Fit (`<= 50 CU`):** Complete `Phase 4A` (`11.55 CU`) + `Phase 4B` (`1×` narrow-band `40 mm` ribbon on all 8 scrolls, `22.26 CU`) totals **`33.81 CU`**, fitting all 8 priority scrolls inside a single `<= 50 CU` session.
- **Full Sprint Headroom (`<= 200 CU`):** Running `2×` narrow-band `40 mm` ribbons per scroll across all 8 scrolls totals **`56.07 CU`** (vs. `143.75 CU` wide-band without probes), leaving **`~144 CU`** of reserve budget for vertical Z-expansion (`±1,200 vx`) on the top `>= 5` prize-qualifying letter columns (`>= 10` consecutive legible Greek letters per scroll).

---

## 6. Drop-In Pipeline Integration Hooks

### 6.1 Stage-I Hook (`wave3_pipeline.py` / `BatchedQ4FFTAlignment`)
```python
from turn5_operators import pad_partial_sheet_canvas_torch

# Before reader-v3 forward pass on packed_b1dhw [B, 1, 17, 384, 384]:
# Use erode_rotated_fringe=True when msk_rot comes from F.grid_sample(..., padding_mode="zeros")
packed_padded = pad_partial_sheet_canvas_torch(
    packed_b1dhw,
    msk_rot,
    method="H5C-3",
    erode_rotated_fringe=True,
)
```

### 6.2 Stage-II Hook (`src/vesuvius_lab/phase3_3d_scout.py`, Strictly Read-Only)
```python
from turn5_operators import synchronize_and_unwrap_ribbon_sheets, score_greek_column_hotspot

# 1. Read-only 40 mm wrap synchronization over immutable SparseRibbonVolume P_3d
sync_out = synchronize_and_unwrap_ribbon_sheets(
    ribbon_p3d_vol=p3d_ribbon_vol,
    sample_ct_fn=ct_ribbon_vol.sample_points_trilinear,
    umbilicus_yx_fn=umbilicus_yx_fn,
    polar_bounds=(z_min, z_max, theta_min, theta_max, r_min, r_max),
    cube_shards=stage1_cube_shards,   # pass None to run fast H5A-2 pure-CT fallback
    method="H5A-3",
    num_wraps=8,
    d_min=3.8,
)

# 2. Unsupervised Greek column hotspot ranking across unwrapped strips
ranked = sorted(
    (
        (m, score_greek_column_hotspot(strip, valid_mask=v_mask, voxel_um=voxel_um, mode="ribbon", method="H5B-2"))
        for m, (strip, v_mask) in enumerate(zip(sync_out.ink_strips, sync_out.valid_masks))
    ),
    key=lambda kv: kv[1].hotspot_score,
    reverse=True,
)
```

---

## 7. Artifact & Verification Checklist

| Deliverable | Path | Verified Status |
| :--- | :--- | :--- |
| Drop-in Operators + Non-Toy Verification Suite | `@turn5_ribbon_sync_hotspot/turn5_operators.py` | Verified (`OVERALL TURN-5 GATE STATUS: PASS (3/3 CHALLENGES)`) |
| Turn-5 Tournament Report | `@turn5_ribbon_sync_hotspot/TURN5_TOURNAMENT_REPORT.md` | Verified (all metrics quoted verbatim from benchmark JSON) |
| 4-Panel Diagnostic Figure (PNG + SVG) | `@figures/turn5_operator_diagnostics.png`, `@figures/turn5_operator_diagnostics.svg` | Visually verified via `view_file` (zero overlapping text/legends) |
| Approved Implementation Plan | `@turn5_ribbon_sync_hotspot/implementation_plan_turn5_ribbon_sync_hotspot.md` | Verified |
