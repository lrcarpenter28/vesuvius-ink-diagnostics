# Co-Scientist Turn-6 Research Tournament Brief: Isometric True-Normal CT-Only Micro-Corrugation Epidermis Refinement, 3D Normal-Stack Blister/Fold/Halo Discrimination (`H5B-3`) & Non-Hallucinatory Multi-Reader `D4` Epistemic Consensus

**Project:** Vesuvius Challenge — Herculaneum Micro-CT 3D Ink Detection Sprint (`\$150K` January 10, 2027) & First Letters (`\$50K` June 25, 2027)  
**Date:** December 16, 2026  
**Workspace Provenance:** Outer base `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Wave-5 elliptical/pore-filtered operators & `28/28` verified tests) | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`)  
**Prior Turn Anchors:**
- Turn 4 (`turn4_rank_preserving_3d/TURN4_TOURNAMENT_REPORT.md` & `turn4_operators.py`) — rank-preserving splatting, `CalibratedMultiReaderFusionV2`, `DinoVolTeacherGuidedAdapterV2`.
- Turn 5 (`turn5_ribbon_sync_hotspot/TURN5_TOURNAMENT_REPORT.md` & `turn5_operators.py`) — `H5A-3` coupled non-crossing sheet synchronization, `H5B-2` Greek hotspot discriminator, `H5C-3` partial-shard continuation; upgraded in Wave 5 with elliptical contour guidance (`k <= 4` outer-wall harmonics), 2D axial-tilt `slope_z_anc` propagation, and macro-void (`>= 0.35 mm^2`) pore-filtered `H5B-2`, validated end-to-end across 5 priority unread scrolls on `G4` Blackwell (`96 GB`, `25.18 CU`).

---

## 1. Strategic Context, 25-Day Sprint Bar & Non-Negotiable Firewalls

We have **25 days** remaining to the **Track A (`\$150K` 3D Ink Detection Prize, January 10, 2027)** cutoff — requiring **at least 10 consecutive legible Greek letters** inside the **reserved top-1/3 Z zone** across **at least 5 distinct scrolls** out of the 13 eligible 8–9 µm Grand Prize volumes — alongside our **January 1, 2027 Monthly Progress Prize (`\$20K`)** public release and **June 25, 2027 (`\$50K` First Letters & `PHerc. Paris. 4` Title)** milestones.

Phase 4 Wave 5 decisively solved **macro-scale elliptical and axial-tilt unwrapping** across crushed Herculaneum scrolls (`1.66`–`4.26` eccentricity, `426`–`1405 vx` radial swing, up to `80.1 vx` axial cone tilt), lifting pore-filtered `H5B-2` scores on **5 / 5** scrolls (`1.10×` to **`10.32×`**) and exposing crisp orthogonal recto/verso papyrus fiber weave with localized `~1.0–1.5 mm` ink-candidate hotspots (`PHerc1545`, `PHerc0125`, `PHerc1203`).

**Turn 6 targets the final physics and epistemic gap separating `~1 mm` blurred hotspots from crisp `~0.25–0.40 mm` (`3–4 vx`) legible Greek strokes — with ZERO neural retraining (`0` training CU) and ZERO hallucination risk.**

### 1.1 Non-Negotiable Two-Stage Prize-Compliance & Anti-Hallucination Firewalls

1. **Zero Retraining (`0` Training CU) & Strictly Prize-Legal Assets:**
   - **Allowed (already cached & verified):** `AlexSychovUN/atlas-mini-h-allowed` (`pts_k`, `nrm_k`, `msk_k`, `band_3d`, `normal_3d`), frozen `scrollprize/g256_compassrope_qknorm_step_781000`, `reader-v3` (`384×384`, `D=17`, `LS=0.5`, `Q4^FFT`), our Wave-2/3C zero-retrain fused `T3-2` (`DinoVolTeacherGuidedAdapterV2` with `SteerableSO2Stem3D` + `D4` orientation bank), and our Wave-3B `T3-2b` `best_ema` (`FastConv3DStem`, step `1,600`, `0.000000` `intra_blank` FPR, `0.000000` `0814` MacroVoid FPR, highest unseen `0814` AUROC `0.55473` & AUPRC `0.38587`).
   - **Disallowed:** `DINOVOL v3 9.6 um`, `jeff-sub8`, base `Qualzz20/atlas-mini-h`, any reserved top-1/3 Z voxel in training/calibration, any whole-scroll segmentation fed into Stage-I ink detection.
2. **Stage-I vs. Stage-II Compliance Firewall:**
   - **Stage I (`T6-C`):** Operates **strictly inside each independent `256^3` (`<= 2.40 mm`, strictly `<= 2.50 mm`) crop** with zero cross-crop conditioning and zero external segmentation input (Exception-1 coarse per-slice scroll center only). Independent crop outputs blend linearly via separable `Hann^3` (`edge_floor = 0.05`) into read-only brick-sparse `SparseRibbonVolume` volumes (`P_3d`, `U_disagree_3d`).
   - **Stage II (`T6-A` & `T6-B`):** Operates **strictly as a read-only viewing and physics-diagnostic camera** over frozen `P_3d`, raw `CT`, and crop-local `atlas-mini-h-allowed` shards (`0` bytes of `P_3d` mutated; cryptographic SHA-256 verification mandatory; `0` global surface feedback into Stage I).
3. **Strict Zero-Hallucination Invariant (CRITICAL):**
   - **`T6-A` (`refine_isometric_epidermis_ct_only`) MUST NEVER ACCEPT ANY INK PROBABILITY OR `P_3d` INPUT!** Its function signature takes strictly `CT` normal-stack voxels and geometric surface normals so optimization can never warp a viewing surface toward bright mineral noise or background speckle to manufacture fake strokes.
   - **`T6-C` (`fuse_epistemic_multireader_consensus`) MUST USE ZERO GENERATIVE PRIORS, INPAINTING, DIFFUSION, OR GREEK ALPHABET TEMPLATES.** It must be strictly `D4`-equivariant, monotonic under unanimous reader evidence, and output an explicit per-pixel epistemic disagreement map alongside the consensus map.
4. **Anti-Toy-Data Discipline & Disclosure Hygiene:**
   - Never claim real-scroll ink AUROC from synthetic phantoms. Built-in verification tests in `turn6_operators.py` must strictly verify Euclidean metric isometry, sub-voxel epidermis geometry MAE, thin-stroke MTF sharpness, cryptographic read-only `P_3d` invariance, 3D physical blister/fold/halo distractor separation, `D4` equivariance, runtime, memory, and `fp32`/`bf16`/`fp16` finiteness.
   - **Confidentiality:** This brief contains **strictly public-safe aggregate telemetry** with zero raw unread scroll coordinates.

---

## 2. Verified Empirical Ground Truth from Phase 4 Wave 5 (`G4` Blackwell, `25.18 CU`)

### 2.1 Stage-0 Real-Scroll 32-Cube Gate (`16` `PHerc1447` + `16` `PHerc0841`)
- **Pore-Filtered `T5-B` (`H5B-2`) Validation (`453` real extracted sheets):**
  - Morphological macro-void filtering (`min_open_radius = 0.08 mm`, `min_area = 0.35 mm^2`) reduced Wave-4 circular `tear_rim_penalty` from `1.000 -> 0.000–0.072` across all 8 scrolls (`0 CU`), and lifted real-scroll `T5-B` AUROC on `PHerc1447` by **`+3.05 pp`** (`0.6302 -> 0.6607`, `3.24×` positive/negative mean ratio; `PHerc0841` `0.5867`, `6.27×` median ratio).
- **Partial-Coverage `H5C-3` Discovery:**
  - `h5c3_post_norm_partial75` and `h5c3_post_norm_partial60` matched unconditional `h5c3_post_norm` (`PHerc1447: 0.7912` `+0.83 pp`, `PHerc0841: 0.8336` `-0.25 pp`, mean `0.8124` `+0.29 pp`) because almost every `atlas-mini-h-allowed` sheet extracted inside a `256^3` cube occupies `valid_frac < 0.60` of its UV canvas. Our `-0.15 pp` per-scroll regression veto conservatively retained `canvas_pad_mode = "none"`.

### 2.2 Wave-5 Top-5 Scroll Elliptical + 2D `r(z, θ)` Scorecard (`450` Independent `256^3` Crops)

| Scroll | Eccentricity | Radial Swing | Axial Tilt (`zTilt`) | Clamp % | W4 Circ Top-1 `H5B-2` | **W5 Ellip Top-1 `H5B-2`** | **Lift** | W4 → **W5 Top-3 Mean** | W4 → **W5 `p995`** | W4 → **W5 `ink>=0.5`** | `G4` Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PHerc1447`** | `3.31` | `1309 vx` (`11.3 mm`) | `63.1 vx` | `31.1%` | `0.1178` | **`0.3534`** | **`3.00×`** | `0.0922` → **`0.2846`** | `0.668` → **`0.851`** (R2 `0.916`) | `0.96%` → **`1.67%`** (R2 `2.58%`) | `10.36 s/c` |
| **`PHerc0826`** | **`4.26`** | **`1405 vx`** (`13.2 mm`) | `51.7 vx` | `14.7%` | `0.0694` | **`0.3513`** | **`5.06×`** | `0.0680` → **`0.2345`** | `0.688` → **`0.900`** | `0.92%` → **`2.24%`** | `11.45 s/c` |
| **`PHerc0125`** | `1.87` | `567 vx` (`5.3 mm`) | `24.4 vx` | `20.9%` | `0.1382` | **`0.2080`** | **`1.50×`** | `0.1125` → **`0.1280`** | `0.761` → **`0.781`** | `1.26%` → `1.25%` | `11.25 s/c` |
| **`PHerc1545`** | `2.64` | `932 vx` (`8.7 mm`) | `63.7 vx` | `13.5%` | `0.0193` | **`0.1997`** | **`10.32×`** | `0.0148` → **`0.1690`** | `0.444` → **`0.761`** | `0.36%` → **`1.43%`** | `13.72 s/c` |
| **`PHerc1203`** | `1.66` | `426 vx` (`4.0 mm`) | **`80.1 vx`** | `12.0%` | `0.1166` | **`0.1278`** | **`1.10×`** | `0.0896` → **`0.1076`** | `0.670` → **`0.726`** | `1.39%` → **`1.51%`** | `11.14 s/c` |

*Compliance & Geometry:* `450/450` crops `<= 2.40 mm`, `non_crossing_preserved = true`, `global_min_interwrap_sep_vx = 3.80 vx`, `p3d_bytes_mutated = 0 B`, `fiber_anisotropy_penalty = 0.0` across all top-4 wraps.

### 2.3 Three Exact Mathematical & Physical Bottlenecks Isolated from Code & `4×` Visual QA

Auditing `turn5_operators.py` (`synchronize_and_unwrap_ribbon_sheets`) alongside manual `4×` paleographic inspection (`10.0 mm × 4.5 mm`) of all 5 private Wave-5 contact sheets revealed **three exact failure mechanisms** explaining why clean flat-weave hotspots (`PHerc1545 W18/W16`, `PHerc0125 W19`) still appear as `~1 mm` compact blobs while non-ink anomalies (`PHerc0826 W1`, `PHerc1447 W2`) topped raw `H5B-2`:

1. **Non-Isometric Azimuth Sampling (`Δθ = const`) & Oblique Umbilicus-Ray Projection (`(0, sin θ, cos θ)`):**
   - `turn5_operators.py` gridded unwrapped strips uniformly in azimuth angle `θ`, even when `r_m(z, θ)` swings from `460 vx` to `1520 vx` (`PHerc0826`, `ecc = 4.26`) or `560 vx` to `1400 vx` (`PHerc1545`, `ecc = 2.64`). Because `ds/dθ = sqrt(r^2 + (dr/dθ)^2)` varies by **`3.0×–4.5×`** around a crushed ellipse, uniform `Δθ` stretches letters on minor-axis faces and severely compresses them on steep flanks — pushing horizontal stroke widths out of `H5B-2`'s physical `[0.25, 0.90] mm` bandpass!
   - Furthermore, strip band-max projection stepped `off_r in [-2, +2] vx` strictly along the umbilicus radial ray `(0, sin θ, cos θ)` rather than the **true 3D unit surface normal `n̂_m(z, s) = normalize(∂X/∂z × ∂X/∂s)`**. On elliptical flanks (`35°–70°` obliquity) and axial cones (`80.1 vx` tilt on `PHerc1203`), stepping `±2 vx` along `(sin θ, cos θ)` smears probabilities **laterally across `3–4 vx` along the papyrus sheet** instead of sampling normal to it!
2. **Coarse `8×8 vx` (`~75 µm`) Bilinear Spline vs. `±1.5–3.5 vx` Pith-Strip Micro-Corrugations:**
   - Per `SCROLL_ANATOMY.md`, papyrus pith strips contain fibrovascular bundles embedded in collapsed parenchyma that undulate by `±1.5–3.5 vx` (`15–33 µm`) *within* a single `8×8 vx` macro-cell. Linearly upsampling `8×8 vx` knots forces a thick `±2 vx` (`47 µm`) radial `max` projection of `P_3d`, smearing `3–4 vx` (`~28–37 µm`) carbon ink stroke legs into `~1 mm` rounded blobs and allowing adjacent delamination layers to bleed into the strip.
3. **3D Delamination Blisters (`PHerc0826 W1`) & High-Curvature Fold/Phase-Halo Creases (`PHerc1447 W2`):**
   - Manual `4×` visual inspection caught that **`PHerc0826 W1`** (`H5B-2 = 0.351`, zoom `p995 = 0.98`) sits directly over **concentric blister/delamination contour rings**, and **`PHerc1447 W2`** (`H5B-2 = 0.353`, zoom `p995 = 0.98`) sits along **sharp fold-ridge creases**, whereas **`PHerc1545 W18/W16`** (`tang = 0.96`, `line_coherence = 1.00`, `rimPen = 0.00`) and **`PHerc0125 W19`** (`tang = 0.96`, `junc = 0.35`) sit squarely on flat, intact orthogonal recto/verso papyrus weave. Purely 2D strip scorers (`H5B-2`) cannot distinguish a 3D blister dome or dipolar X-ray phase-contrast fold fringe from flat carbon surface ink without inspecting the 3D normal-offset stack `(ν, z, s)`.

---

## 3. Challenge `T6-A`: Isometric True-Normal Reparameterization & Strictly CT-Only Sub-Voxel Micro-Corrugation Epidermis Refiner

### 3.1 Physical & Mathematical Problem Formulation
Given a local Stage-II hotspot window (`~10–14 mm × 4.5–6.0 mm`) on a synchronized Wave-5 macro-wrap `r_m(z, θ)` around `(y_u(z), x_u(z))`:
1. **Isometric Arc-Length & True 3D Unit Normal Frame:**
   - Reparameterize `X_0(z, θ) = (z, y_u(z) + r_m(z, θ) sin θ, x_u(z) + r_m(z, θ) cos θ)` to exact Euclidean arc-length `(z, s)` at uniform `1.0 vx` spacing (`Δs = voxel_um`), computing the exact outward unit surface normal `n̂(z, s) = normalize(∂X_0/∂z × ∂X_0/∂s)` (`n̂ · r̂_umb >= 0`) and local sheet curvature `κ_sheet(z, s)`.
   - Sample a strictly read-only **3D normal-offset CT stack** `CT_stack(ν, z, s) = I_3d(X_0(z, s) + ν · n̂(z, s))` for `ν ∈ [-16, +16] vx` (step `0.5` or `1.0 vx`).
2. **Strictly CT-Only Sub-Voxel Epidermis Tracking (`δν_ct(z, s) ∈ [-3.5, +3.5] vx`):**
   - Recover the fine `1–2 vx`-scale papyrus surface undulation `δν_ct(z, s)` **using ONLY `CT_stack` and geometric normals (ZERO `P_3d` input!)** so the viewing plane locks onto the `1–2 vx` recto epidermis across pith-strip corrugations without ever drifting into a `4.5 vx` pressed neighbor wrap or warping toward ink/mineral noise.
   - Once `δν_ct(z, s)` is frozen, read `P_3d` **read-only** at a thin epidermal shell (`ν = δν_ct(z, s) ± 0.5 vx`, plus full normal diagnostic stack `ν = δν_ct(z, s) + Δν` for `T6-B`), replacing Wave-5's coarse `8×8 vx` + oblique `±2 vx` radial `max`.

### 3.2 Hypothesis Tournament (`H6A-1` vs. `H6A-2` vs. `H6A-3`)
Run a rigorous tournament comparing three strictly CT-only formulations:
1. **`H6A-1` — Anisotropic 3D Structure-Tensor & Dual Orthogonal Fiber-Coherence Ridge Tracker:**
   - Computes 3D normal-stack Hessian/structure tensor eigenvalues `(λ_1 >= λ_2 >= λ_3)` to locate the laminar sheet center `ν_ridge(z, s)` weighted by in-plane orthogonal (`0°/90°`) fiber-band coherence (`SCROLL_ANATOMY.md` lines 156–165), smoothed with anisotropic edge-preserving regularization.
2. **`H6A-2` — Asymmetric Air-to-Papyrus Outer-Boundary Profile Matcher + Thin-Plate Bending (`Δ² δν`) Solver:**
   - Exploits the physical asymmetry of an outer recto papyrus face (`air/low-CT` outside `ν > δν`, steep positive step into dense papyrus parenchyma `ν ∈ [δν - 3, δν]`), matching a calibrated asymmetric derivative template along `ν` regularized by biharmonic thin-plate stiffness `(∂²δν/∂s², ∂²δν/∂z²)`.
3. **`H6A-3` — Coupled Sub-Voxel Epidermis Dynamic-Surface Solver (Boundary Asymmetry + Sub-Epidermal Orthogonal Fiber Coherence + Neighbor-Wrap Barrier):**
   - Combines **(i)** asymmetric air-to-papyrus outer-wall gradient, **(ii)** sub-epidermal orthogonal recto/verso fiber-orientation coherence evaluated `1.5–3.0 vx` *beneath* the candidate epidermis (`ν = δν - 2 vx`), **(iii)** geodesic inter-wrap air-valley clearance barrier preventing jumps across `4.5 vx` compressed contacts, and **(iv)** sub-voxel parabolic interpolation + biharmonic elasticity across local pores/tears.

### 3.3 Required Drop-In API & Acceptance Gates (`T6-A`)
- **Primary Function:** `refine_isometric_epidermis_ct_only(ct_normal_stack, *, nu_offsets_vx, voxel_um=9.362, d_max_vx=3.5, d_neighbor_min_vx=3.5, method="H6A-3") -> MicroSurfaceResult`
  - **Signature Contract:** Accepts **ONLY** `ct_normal_stack[D_n, H_z, W_s]` and geometry scalars — **NO `p3d` or ink argument permitted!**
  - Returns `delta_nu_vx: (H_z, W_s)` (`float32`), `epidermis_confidence: (H_z, W_s)`, `subsurface_fiber_coherence: (H_z, W_s)`, `neighbor_clearance_vx: (H_z, W_s)`, and `ct_epidermis_2d: (H_z, W_s)`.
- **Companion Read-Only Sampler:** `sample_deblurred_p3d_epidermis(p3d_normal_stack, delta_nu_vx, *, nu_offsets_vx, half_shell_vx=0.5) -> Tuple[np.ndarray, np.ndarray]` (samples thin epidermal `p_thin_2d` + shifted `p_aligned_stack[D_rel, H_z, W_s]` without mutating `p3d_normal_stack`).
- **Hard Verification Gates (Built-In Non-Toy Geometric Stress Suite):**
  1. **Euclidean Arc-Length Isometry:** `< 1.0%` horizontal metric step error across a `4.26:1` crushed ellipse (where uniform-`Δθ` distorts by `> 300%`).
  2. **Sub-Voxel Micro-Corrugation Tracking (`< 0.35 vx` MAE) & Thin-Stroke De-Blurring (`>= 2.0×` MTF):** On a synthetic wavy papyrus volume with `±3.0 vx` pith-strip micro-corrugations (`120–220 µm` pitch), orthogonal recto/verso fibers, `±25%` CT noise, and a `4.5 vx` pressed neighbor wrap, recover `δν_ct` with **`MAE < 0.35 vx`**, **`0%` neighbor-wrap jumps**, and **`>= 2.0×` ridge contrast / MTF recovery** on `3.5 vx` (`~33 µm`) thin strokes vs. coarse `8×8 vx` bilinear + `±2 vx` radial-ray `max`.
  3. **Zero-Ink-Access & Read-Only Invariance:** Static signature check proving zero `P_3d` parameter in `refine_isometric_epidermis_ct_only` + SHA-256 assertion proving `0` bytes of `P_3d` mutated.
  4. **Speed & RAM:** **`< 1.5 s`** and **`< 2.0 GB`** peak RAM per `12 mm × 5 mm` (`~540 × 1280 × 33`) hotspot stack.

---

## 4. Challenge `T6-B` (`H5B-3`): 3D Normal-Stack Physics Discriminator — True Surface Ink vs. Delamination Blisters, Fold Creases & X-Ray Phase Halos

### 4.1 3D Differential-Geometry & X-Ray Physics of the Wave-5 Confounders
In the `T6-A`-aligned 3D normal-offset stack `(Δν, z, s)` (`Δν ∈ [-6, +6] vx`), real surface ink and our two observed Wave-5 false-positive classes exhibit sharply distinct 3D signatures (per `SCROLL_ANATOMY.md` lines 167–288):

| Phenomenon | Lateral Locus `(z*, s*)` as `Δν` Sweeps `-4 → +4 vx` | Normal Profile Along `Δν` | Underlying CT Structure (`Δν ∈ [-6, +6] vx`) | Sheet Curvature `|κ_sheet|` |
|---|---|---|---|---|
| **True Carbon Surface Ink** (`PHerc1545 W18`, `PHerc0125 W19`) | **Stationary** (`||∂(z*, s*)/∂ν|| ≈ 0`) | **Sharp unimodal peak** locked at `Δν ≈ 0` (`FWHM <= 3.5 vx`) | Single continuous lamina with intact orthogonal recto/verso fiber weave `1.5–3.5 vx` below epidermis | Low (`flat tangent`) |
| **`D6` — Delamination Blister / Oblique Dome Cap** (`PHerc0826 W1`) | **Expanding/contracting closed contour rings** (`||∂(z*, s*)/∂ν|| >> 0` radial drift across `Δν`) | Broad, double-peaked, or diagonally sheared ridge in `(Δν, s)` B-scan | **Internal split delamination cavity** (`papyrus → dark air cleft → papyrus` within `|Δν| <= 7 vx`) or oblique wrap intersection | Moderate–High local dome curvature |
| **`D7` — Fold Crease & X-Ray Phase-Contrast Halo** (`PHerc1447 W2`) | Asymmetric one-sided drift along fold hinge | Skewed/broadened along steep bend | **Dipolar bright/dark normal fringe** (`∂CT/∂ν` sign-flip halo straddling fold/crack) | **High** (`|κ_sheet| >> 0`) |

### 4.2 Hypothesis Tournament (`H6B-1` vs. `H6B-2` vs. `H6B-3`)
Compare three zero-learned-parameter, physically scale-invariant 3D normal-stack discriminators:
1. **`H6B-1` — Level-Set Lateral Drift Kinematics (`||∂(z, s)_locus / ∂ν||`) & Unimodal Normal Concentration:**
   - Measures optical-flow / structure-tensor tilt of high-probability ink activations inside the `(Δν, z, s)` volume: true surface ink runs strictly parallel to the `ν`-axis (`v_lat ≈ 0`), whereas oblique domes and blisters tilt diagonally through the `(Δν, z, s)` B-scan (`||v_lat|| > 0.35 vx/vx`).
2. **`H6B-2` — Normal-Ray Internal Delamination Cavity & Curvature-Locked Dipolar Phase-Halo Veto:**
   - Scans normal CT rays `CT(ν, z, s)` beneath candidate hotspots for **(a)** split delamination air clefts (`papyrus -> internal dark valley -> papyrus` within `|ν| <= 7 vx`), and **(b)** high sheet curvature `|κ_sheet|` co-localized with sharp dipolar normal CT gradients (`SCROLL_ANATOMY.md` phase-contrast boundary halos).
3. **`H6B-3` (`H5B-3`) — Unified 3D Normal-Stack Physics & Sub-Epidermal Orthogonal-Fiber Verifier:**
   - Multiplies `H5B-2` 2D Greek stroke-morphology score (evaluated on the `T6-A` de-blurred isometric epidermis strip) by calibrated physical survival gates for: **(i)** 3D lateral-drift stationarity (`H6B-1`), **(ii)** unimodal normal peak sharpness (`FWHM`), **(iii)** delamination blister-cavity veto (`H6B-2`), **(iv)** fold-curvature/phase-halo veto (`H6B-2`), and **(v)** sub-epidermal orthogonal recto/verso fiber weave intactness (`1.5–3.5 vx` beneath the epidermis), returning both a scalar `h5b3_score` and per-pixel artifact veto masks.

### 4.3 Required Drop-In API & Acceptance Gates (`T6-B`)
- **Primary Function:** `score_normal_stack_ink_physics(p_aligned_stack, ct_aligned_stack, *, nu_offsets_vx, sheet_curvature_inv_mm=None, valid_mask=None, voxel_um=9.362, method="H6B-3") -> NormalStackPhysicsResult`
  - Returns `h5b3_score`, `base_h5b2_score`, `lateral_stationarity_score`, `normal_unimodality_score`, `blister_dome_penalty`, `fold_halo_penalty`, `subsurface_fiber_weave_score`, `normal_fwhm_vx`, and per-pixel `artifact_veto_mask` (`(H_z, W_s)`).
- **Hard Verification Gates (Built-In 3D Physical Phantom Stress Suite):**
  1. **Zero-Overlap Separation Against All 7 3D Distractors (`D1–D7`):** True single-plane Greek-scale multi-angle strokes on flat orthogonal-weave papyrus must outrank `D1–D5` (fibers, pinholes, tear rims, diffuse clouds, blank noise) **AND** **`D6` 3D Delamination Blister Dome (`PHerc0826 W1` phantom)** **AND** **`D7` High-Curvature Fold Crease + Dipolar X-Ray Phase Halo (`PHerc1447 W2` phantom)** with **`100%` rank separation** and **`>= 3.0×` score margin** (with zero claims of real-CT ink AUROC).
  2. **Physical Resolution Invariance:** **`< 3.0%` relative score drift** between `8.640 µm/vx` and `9.362 µm/vx` on physically identical 3D motifs.
  3. **Speed:** **`< 1.0 s`** per `12 mm × 5 mm × 17` (`~540 × 1280 × 17`) normal stack.

---

## 5. Challenge `T6-C`: Non-Hallucinatory Stage-I Multi-Reader & `D4`-Orientation Epistemic Consensus

### 5.1 Problem Formulation (Strictly Inside Each Independent `256^3` Stage-I Crop)
When zooming onto our 6 targeted `12 mm × 5 mm` Wave-5 hotspot windows (`~12–15` independent `256^3` crops per window = `~75–85` cubes total, **`~4–6 CU` on `G4`**!), each crop independently evaluates **3 distinct, 100%-prize-legal ink reader families** on the same crop-local `atlas-mini-h-allowed` shards (`0` cross-crop context, `0` retraining):
1. **`reader-v3` (`Q4^FFT` 4-orientation equivariant bank):** High recall (`0841` 3D-AUC `0.8557`), higher blank-papyrus / blister FPR (`0.0152`).
2. **`T3-2` (`DinoVolTeacherGuidedAdapterV2`, `SteerableSO2Stem3D` + `D4` 8-orientation bank):** Frozen `CompassRoPE` DINOv2-3D teacher + steerable 3D stem (`intra_blank` FPR `0.000265`, `64×` lower than `reader-v3`; `D4 TTA` adds `+1.26 pp` AUROC & `+2.90 pp` `clDice` on `PHerc1447`).
3. **`T3-2b` `best_ema` (`FastConv3DStem`, step `1,600`):** Distinct non-steerable 3D convolutional stem with **`0.000000` `intra_blank` FPR**, **`0.000000` `0814` MacroVoid FPR**, and our **highest unseen `PHerc. 0814` AUROC (`0.55473`) & AUPRC (`0.38587`)**.

**Current Limitation:** Simple probability averaging (`mean`) across readers/orientations blurs `3.5 vx` thin strokes whenever two architectures disagree by `±1 vx` laterally, whereas `max` amplifies single-reader blister/crack false positives. Meanwhile, collapsing all readers into a single scalar throws away the **epistemic disagreement signal** that tells a papyrologist whether a bright cluster is cross-architecture consensus or a single-model artifact.

### 5.2 Hypothesis Tournament (`H6C-1` vs. `H6C-2` vs. `H6C-3`)
Compare three strictly non-generative, zero-alphabet-prior consensus operators (GPU PyTorch + NumPy):
1. **`H6C-1` — Calibrated Log-Odds Epistemic Lower-Confidence-Bound (`μ_logit - λ · σ_epistemic`):**
   - Maps each reader family's calibrated probability (temperature/prior-aligned) to log-odds, computes cross-family mean `μ_L` and inter-family + inter-orientation dispersion `σ_L`, and outputs `σ(μ_L - λ σ_L)` alongside normalized `epistemic_disagreement`.
2. **`H6C-2` — Ridge-Tangent Structure-Tensor Vector Consensus:**
   - Extracts each reader's local Hessian/structure-tensor stroke orientation vector `v_r(u, v)` and ridge strength `r_r(u, v)`, reinforcing pixels where independent readers share the **same local stroke tangent angle** (`|v_i · v_j| ≈ 1`) while canceling unaligned diffuse clouds and single-reader spots.
3. **`H6C-3` — Calibrated Log-Odds Lower-Bound + Ridge-Tangent Coherence Gate:**
   - Combines `H6C-1`'s monotonic epistemic lower-bound with `H6C-2`'s orientation-coherence sharpening gate (strictly `D4`-equivariant, zero learned parameters beyond reader calibration weights, zero generative priors), preserving `<= 1.05×` stroke FWHM under `±1 vx` inter-reader shift while crushing single-reader false positives by `> 10×` and returning both `consensus_prob` and `epistemic_disagreement` (both splatted independently via `t4_soft50_air88` into read-only Stage-I volumes).

### 5.3 Required Drop-In API & Acceptance Gates (`T6-C`)
- **Primary Function:** `fuse_epistemic_multireader_consensus(reader_probs, valid_mask=None, *, family_weights=None, voxel_um=9.362, method="H6C-3") -> EpistemicConsensusResult`
  - Accepts `reader_probs`: mapping or stacked tensor `[M, B, H, W]` (or `[M, H, W]`, `torch.Tensor` or `np.ndarray`, `fp32`/`bf16`/`fp16`) plus optional `orient_stacks` per family.
  - Returns `consensus_prob`, `epistemic_disagreement` (`[0, 1]`), `tangent_agreement` (`[0, 1]`), and `unanimous_support_frac`.
- **Hard Verification Gates (Built-In Mathematical & GPU Benchmark Suite):**
  1. **Strict `D4` Equivariance & Zero-Hallucination Monotonicity:** Equivariance error **`< 1e-5`** across all 8 dihedral rotations/flips; strictly zero false activation (`consensus < 0.05`) whenever `>= 2` of `3` reader families see pure background noise (`p <= 0.05`), even if 1 rogue reader fires `p = 0.99`!
  2. **Thin-Stroke FWHM Preservation & Single-Reader Spike Suppression:** On synthetic `3.5 vx` multi-angle strokes with `±1.0 vx` inter-reader registration jitter + injected `p = 0.95` single-reader blister/crack spikes, preserve stroke FWHM within **`<= 1.05×`** of ground truth (beating naive `mean` broadening) while attenuating single-reader false-positive spikes by **`> 10×`**.
  3. **GPU Speed & Numerical Stability:** **`< 0.05 s/cube`** for `K = 40` sheets (`384×384`) on GPU (`< 0.5 GB` working VRAM), finite (`0` NaN/Inf) across `fp32`, `bf16`, and `fp16`.

---

## 6. Summary Acceptance Gates & Required Turn-6 Deliverables

### 6.1 Summary Acceptance Gate Table

| Challenge | Primary Metric / Gate | Hard Acceptance Bar | Runtime & Memory Ceiling |
|---|---|---|---|
| **`T6-A`** (`refine_isometric_epidermis_ct_only`) | `4.26:1` arc isometry; `±3 vx` pith-strip MAE & `3.5 vx` stroke MTF; zero ink access | **`< 1.0%` stretch**; **`< 0.35 vx` MAE**; **`>= 2.0×` MTF**; **`0` ink args / `0` B `P_3d` mut** | **`< 1.5 s/window`**, **`< 2 GB` RAM** |
| **`T6-B`** (`score_normal_stack_ink_physics`, `H5B-3`) | 3D separation vs `D1–D7` (incl. blister `D6` & fold/halo `D7`); `8.640` vs `9.362 µm` drift | **`100%` rank sep (`>= 3.0×` margin)**; **`< 3.0%` scale drift** | **`< 1.0 s/stack`** (`540×1280×17`) |
| **`T6-C`** (`fuse_epistemic_multireader_consensus`) | `D4` equivariance; `3.5 vx` stroke FWHM under `±1 vx` jitter; 1-reader spike veto | **`< 1e-5` `D4` err**; **`<= 1.05×` FWHM**; **`> 10×` 1-reader spike cut** | **`< 0.05 s/cube`** GPU, **`< 0.5 GB` VRAM** |

### 6.2 Required Deliverables
1. **`turn6_micro_surface_consensus/TURN6_TOURNAMENT_REPORT.md`:**
   - Complete ranked hypothesis tournament for **`T6-A`** (`H6A-1/2/3`), **`T6-B`** (`H6B-1/2/3`), and **`T6-C`** (`H6C-1/2/3`) with explicit mathematical derivations grounded in `SCROLL_ANATOMY.md`.
   - Practical **Wave-6 Targeted Hotspot Zoom Budget** on `G4` Blackwell (`~6` windows × `~12–14` independent `256^3` crops = `~75–85` cubes ≈ `~15 min` = **`~4–6 CU`** total, covering our 4 cleanest flat-weave targets `PHerc1545 W18/W16`, `PHerc0125 W19`, `PHerc1447 W6` plus 2 hard-negative controls `PHerc0826 W1` blister & `PHerc1447 W2` fold).
2. **`turn6_micro_surface_consensus/turn6_operators.py`:**
   - Self-contained, drop-in NumPy/SciPy/PyTorch reference implementations of `refine_isometric_epidermis_ct_only`, `sample_deblurred_p3d_epidermis`, `score_normal_stack_ink_physics`, and `fuse_epistemic_multireader_consensus`, with a built-in CLI verification suite (`--benchmark-cuda` support) proving every gate in Table 6.1 (zero synthetic-ink AUROC claims).
3. **`figures/turn6_operator_diagnostics.png` & `.svg`:**
   - 4-panel publication-grade diagnostic figure:
     - **(A) `T6-A` Isometric Arc & Micro-Corrugation De-Blurring:** Metric stretch across `ecc = 1.0–4.26`, `δν_ct` MAE vs. pith-strip amplitude, and `3.5 vx` stroke MTF recovery (`H6A-1/2/3` vs. Wave-5 `8×8 vx` + oblique `±2 vx` max).
     - **(B) `T6-B` (`H5B-3`) 3D Physics Separation:** Score distributions across true single-surface Greek ink vs. all 7 distractors (`D1–D5` + `D6` Blister Dome + `D7` Fold/Phase Halo) and `8.640` vs `9.362 µm` parity.
     - **(C) `T6-C` Epistemic Consensus:** Thin-stroke FWHM preservation under `±1 vx` inter-reader jitter vs. single-reader false-positive spike attenuation (`mean` vs. `max` vs. `H6C-1/2/3`).
     - **(D) Wave-6 Targeted Hotspot Zoom Compute & Latency Budget:** Per-hotspot `G4` latency and total `~4–6 CU` envelope across 6 windows.
