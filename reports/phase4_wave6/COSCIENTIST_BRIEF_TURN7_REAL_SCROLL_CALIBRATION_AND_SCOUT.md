# Co-Scientist Turn-7 Research Tournament Brief: Smooth-Floor 3-Reader Consensus (`T7-A`), Multi-Wrap 3D Ink Physics (`T7-B`), Wide-Area Thin-Shell Scouting (`T7-C`) & `25–40 CU` Shared-`DinoVol` Neural Architecture Tournament (`T7-D`)

**Project:** Vesuvius Challenge — Herculaneum Micro-CT 3D Ink Detection Sprint (`\$150K` January 10, 2027), January Monthly Progress Prize (`\$20K` January 1, 2027), and First Letters / `PHerc. Paris. 4` Title (`\$50K` June 25, 2027)  
**Date:** December 16, 2026 (Revised Midnight Commission Edition — Neural Training Envelope Unlocked)  
**Workspace Provenance:** Outer commit `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Wave-6 3-reader/micro-surface pipeline + Wave-7A GT calibration harness, `41/41` verified tests) | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`)  
**Attached Context Files in `Round 7 Co-scientist`:**
- `SUMMARY.md` & `p4_wave6_summary_diagnostics.png` — Complete Wave-6 empirical report & 4-panel diagnostic figure (strictly coordinate-free).
- `p4_wave6_gate_summary.json` — Real-scroll `32`-cube (`16 PHerc1447 + 16 PHerc0841`) Stage-0 empirical gate across all 4 2-reader and 3-reader variants.
- `p4_wave6_public_aggregate.json` — Real-scroll `6`-window (`76`-crop) Stage-1 multi-reader & Turn-6 micro-surface telemetry.
- `turn6_operators.py`, `hotspot_zoom_harness.py` & `wave7_calibration.py` — Exact vendored Turn-6 operators, bilateral CT-only / 3-reader Wave-6 integration code, and Wave-7A soft-floor / `H5B-3cal` baseline reference.
- `SCROLL_ANATOMY.md` — Upstream Herculaneum papyrus physics reference.
- `WAVE7A_GT_CALIBRATION_SUMMARY.md`, `p4_wave7_calibration_diagnostics.png`, `p4_wave7_calibration_summary.json`, `p4_wave7_cross_window_18_audit.json` — **LIVE Wave-7A real-scroll GT calibration telemetry** (`32`-cube Stage-I gate + `8` real GT/margin windows across `PHerc1447` & unseen `PHerc0841` + `14`-window cross-audit against all `6` Wave-6 unread controls; `0.00 CU` local RTX 3080, `0 B` `P_3d` mutated).

---

## 1. Strategic Context & Two-Track Turn-7 Mandate

Phase 4 Wave 6 executed our full Turn-6 operator stack (`T6-A`, `T6-B`, `T6-C`) end-to-end on real Herculaneum micro-CT volumes (`G4` Blackwell `96 GB`, `15.20 CU` marginal burn, `36/36` Py3.14 tests + `3/3` Turn-6 CUDA benchmarks PASS). That real-scroll deployment delivered **two major wins** and isolated **three exact real-CT mathematical failure modes** plus one **high-leverage Stage-I neural representation opportunity** that directly govern Track A (`\$150K`, 25 days left) and First Letters (`\$50K`):

- **Major Win 1 (Anti-Hallucination & Sub-Voxel Thin-Shell Clarity):** Switching from Wave-5's `±2 vx` radial max-projection to isometric `1.0 vx` true-normal `0.5 vx` thin-shell sampling at CT-only `delta_nu_mid` collapsed Wave-5's inflated crack/blister rim blobs (`H5B-2 = 0.144–0.514`) by **`13×–64×`** across all 6 audited windows (`0` false-positive letter claims), with **`56.0×`** active-area suppression on blister control `PHerc0826 W1`, **`73.5%`** blister veto, and **`0 B`** `P_3d` mutation across all `30` frozen volumes.
- **Major Win 2 (3-Reader Speed & Unseen-Scroll Sheet Lift):** Shared-teacher `CompassRoPE` (`T3-2` fused SO(2) + `T3-2b` `FastConv3DStem`) + `reader-v3` + single-pass `prepare_rank_preserving_cube` (`t4_soft50_air88`) kept every 3-reader mode strictly **`<= 15.0 s/cube`** (`12.14–14.74 s/c`), and **`FusionV2-3R`** (`fusion_v2_b20_3reader`) lifted unseen `PHerc0841` real-sheet `H5B-2` AUROC by **`+4.29 pp`** (`0.5867 → 0.6296`) while maintaining `0.8073` mean 3D-AUC.

**Turn 7 combines TWO coordinated tracks in one unified tournament:**
1. **Zero-Retrain Closed-Form Physics & Scouting Track (`T7-A`, `T7-B`, `T7-C` — `0` training CU):** Fix the exact Wave-6 real-CT deterministic bottlenecks (`T6-C` hard-floor cliff, `H5B-3` multi-wrap cavity/wall mismatch, `< 1.5 s/wrap` thin-shell bookroll column scout) with zero hallucination risk.
2. **Unlocked Targeted Neural Training Track (`Challenge T7-D` — `25–40 Colab CU` Training Budget):** Now that our evaluation ruler is calibrated, we have explicitly authorized **`25–40 Colab Pro+/Ultra Compute Units`** (`~2–3.5 hours` on `G4` RTX PRO 6000 `96 GB` or `A100` `80 GB`) for a **targeted, strictly prize-compliant Stage-I neural upgrade** reusing our already-computed frozen `DinoVol` (`g256_compassrope_qknorm_step_781000`) 3D token pyramid so total Stage-I inference stays **`<= 15.0 s/cube`**!

### 1.1 Non-Negotiable Prize-Compliance & Anti-Hallucination Firewalls

1. **Strictly Prize-Legal Assets & Training Corpus Anti-Leakage:**
   - **Allowed Frozen / Cached Backbones & Readers:** `AlexSychovUN/atlas-mini-h-allowed`, frozen `scrollprize/g256_compassrope_qknorm_step_781000`, `reader-v3` (`384×384`, `D=17`, `LS=0.50`, `Q4^FFT`), fused `T3-2` (`SteerableSO2Stem3D`, `LS=0.25`), and `T3-2b` `best_ema` (`FastConv3DStem`, `LS=0.25`, `0.000000` blank/MacroVoid FPR).
   - **Disallowed:** `DINOVOL v3 9.6 um`, `jeff-sub8`, base `Qualzz20/atlas-mini-h`, any reserved top-1/3 Z voxel in training/calibration, any global segmentation fed into Stage-I ink inference.
   - **Strict Anti-Leakage for `T7-D` Neural Training:**
     - **Allowed training regions:** `PHerc1447` (strictly non-reserved lower-2/3 Z with `>= 256 px` spatial embargo dead-zone around any held-out evaluation cubes), `PHerc0009B`, `PHerc1667`, `PHerc. Paris. 4` (`w00_20231016151002`), and physics-mined hard-negative ink-free 3D crops (`D1`–`D7` artifacts) from allowed non-reserved regions.
     - **Strictly Held-Out Unseen Test Scroll:** **`PHerc0841`** (`0` training gradients, `0` pseudo-labels, `0` test-split hyperparameter peeking).
     - **3D Ink Prize Upper-Z Ban:** Strictly `0` training/calibration voxels from the highest-z one-third of all `13` eligible `8–9 µm` Grand Prize scroll volumes (`PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0268`, `PHerc0358`, `PHerc0800`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1218`, `PHerc1447`, `PHerc1545`).
2. **Stage-I vs. Stage-II Firewall & `<= 15.0 s/cube` Ceiling:**
   - **Stage I (`T7-A`, `T7-D`):** Operates strictly inside independent `256^3` (`<= 2.40 mm`, strictly `<= 2.50 mm`) crops using only the Exception-1 coarse per-slice scroll center, stitched linearly via `Hann^3` into immutable `SparseRibbonVolume`s (`P_3d`). Total Stage-I inference across ALL active readers MUST stay **`<= 15.0 s/cube`** on `G4` / `A100`.
   - **Stage II (`T7-B`, `T7-C`):** Strictly read-only viewing & physics-diagnostic camera (`0 B` of `P_3d` mutated, SHA-256 verified; `0` global surface feedback into Stage I).
3. **Zero-Hallucination & Confidentiality Invariants:**
   - CT surface trackers (`T6-A` / `T7-C`) must NEVER accept any ink probability or `P_3d` input.
   - All `T7-A` / `T7-D` operators must use ZERO generative priors, inpainting, diffusion, or Greek alphabet templates; `T7-A` must be strictly `D4`-equivariant (`< 1e-5` max abs error) and finite across `fp32`, `bf16`, and `fp16`.
   - **Confidentiality:** Zero raw unread coordinates in any report, test fixture, or figure.

---

## 2. Verified Empirical Wave-6 Telemetry & Three Exact Root-Cause Diagnoses

### 2.1 Stage-0 Real-Scroll 32-Cube Gate (`PHerc1447` + `PHerc0841`, `t4_soft50_air88`)

| Stage-I Variant | `1447` 3D-AUC | `0841` 3D-AUC | Mean 3D-AUC (`Δ`) | Sheet `H5B-2` (`0841`) | Blank `p99` (`1447` / `0841`) | `0841` `adapAir` | `s/cube` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fusion_v2_b20_2reader` | `0.7829` | `0.8361` | `0.8095` (`0.0000`) | `0.6069` (`0.5867`) | `0.3546` / `0.5828` | `0.0085` | `13.36` |
| **`fusion_v2_b20_3reader`** | **`0.7820`** | **`0.8326`** | **`0.8073` (`-0.0022`)** | **`0.6140` (`0.6296`)** | `0.3140` / `0.5220` | `0.0089` | **`13.36`** |
| `h6c3_epistemic_rv3lead` | `0.7715` | `0.7665` | `0.7690` (`-0.0405`) | `0.5210` (`0.5412`) | **`0.1641` / `0.2657`** | **`0.0064`** | `13.50` |
| `h6c3_epistemic_equal` | `0.7625` | `0.7382` | `0.7503` (`-0.0592`) | `0.5270` (`0.6162`) | `0.1722` / `0.2573` | `0.0067` | `13.50` |

### 2.2 Stage-1 Real-Scroll 6-Window Turn-6 Micro-Surface Zoom (`76` Crops, `0 B` `P_3d` Mutated)

| Window ID | Role | Voxel (`µm`) | CT `NCC` | Thick (`vx`) | Weave (`CT`) | W5 `±2 vx` `H5B-2` | W6 `0.5 vx` `Fus3` `H5B-2` | `H5B-3` | Blister / Fold Pen | Veto Area | `rv3 → T6-C` Cut | `r(rv3, Adp)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0125_W19` | Flat Cand. | `9.362` | `0.795` | `3.97` | `0.52` | `0.2657` | `0.0145` | `0.0000` | `0.60` / `0.44` | `46.7%` | `11.7×` | `0.517` |
| `PHerc1545_W18` | Flat Cand. | `9.362` | `0.787` | `3.85` | `0.62` | `0.1998` | `0.0092` | `0.0000` | `0.59` / `0.55` | `44.8%` | `14.4×` | `0.658` |
| `PHerc1545_W16` | Flat Cand. | `9.362` | `0.745` | `3.69` | `0.73` | `0.1437` | `0.0043` | `0.0000` | `0.34` / `0.39` | `53.8%` | `2.0×` | `0.540` |
| `PHerc1447_W6` | Flat/Tear | `8.640` | `0.478` | `4.54` | `0.33` | `0.4985` | `0.0379` | `0.0000` | `0.47` / `0.69` | `66.1%` | `3.7×` | `0.674` |
| `PHerc1447_W2` | Fold Ctrl | `8.640` | `0.612` | `4.74` | `0.39` | `0.2319` | `0.0036` | `0.0000` | `0.54` / `0.57` | `58.9%` | `2.4×` | `0.703` |
| `PHerc0826_W1` | Blister Ctrl | `9.362` | `0.533` | `3.67` | `0.56` | `0.5143` | `0.0188` | `0.0000` | `0.58` / `0.64` | `73.5%` | `56.0×` | `0.584` |

### 2.3 Three Exact Mathematical Root Causes Isolated by Code Audit

1. **Root Cause 1 — Hard-Floor LS Singularity in `T6-C` (`-4.05 pp` 3D-AUC):**
   - `calibrate_three_readers_for_t6c` maps raw probabilities via `clamp((p - p_bg) / scale, 0.0, 1.0)` (`p_bg = 0.25` for `reader-v3`, `0.125` for `T3-2`/`T3-2b`), and `fuse_epistemic_multireader_consensus` clamps `0.0 → eps = 1e-5` (`logit = -11.51`). On real faint unseen ink (`PHerc0841`), whenever *one* adapter fluctuates just `0.001` below `0.125` (`c = 0.0 → logit = -11.51`), `sigma_epi` explodes to `> 5.0` and `lcb_logit = mu_l - 0.95 * sigma_epi < -8.0` (`p < 3e-4`), destroying soft-tail rank ordering across faint strokes!
2. **Root Cause 2 — Isolated Single-Sheet Outer-Wall Assumptions in `H5B-3` (`turn6_operators.py` lines 1355–1470) vs. Real Multi-Wrap Mid-Lamina Herculaneum CT:**
   - `_build_t6b_3d_phantom` modeled an isolated `52 µm` (`5.6 vx`) sheet anchored at its outer wall (`ν = 0`) with zero neighbor wraps within `60 µm` and synthetic `FWHM = 24 µm` (`2.6 vx`).
   - On real Herculaneum scrolls (`3.5–4.5 vx` thick laminae, `4.0–5.5 vx` inter-wrap spacing, `t4_soft50_air88` splat `FWHM ≈ 42–52 µm`) sampled at mid-lamina `delta_nu_mid`:
     - **(a) False Dipolar Halo on Normal Thin Laminae:** Both the inner rising wall (`-T/2`, `+dCT/dν > 0`) and outer falling wall (`+T/2`, `-dCT/dν > 0`) sit inside `halo_band = [-26, +26] µm`, so `dipole_strength = min(pos_grad_max, neg_grad_max)` fires `fold_halo_penalty ≈ 0.40–0.55` even on completely flat `3.8 vx` papyrus sheets!
     - **(b) False Blister Cavity from Normal Inter-Wrap Air Gaps:** `cleft_depth_map` scans `ν ∈ [-45, +8] µm` against `lower_pk` in `[-60, j)`, mistaking the normal inter-wrap air gap beneath `delta_nu_inner` (with the adjacent inner neighbor wrap providing `lower_pk` at `-50 µm`!) for an internal split-lamina blister (`blister_dome_penalty ≈ 0.50–0.60` on flat intact sheets!).
     - **(c) Splat-PSF Normal FWHM Mismatch:** `fwhm_gate` begins decaying above `34 µm` (`3.6 vx`), penalizing real `t4_soft50_air88` splatted `P_3d` (`splat_offsets=(-3,+3)` + `0.5*std(-1..+2)`, empirical `FWHM ≈ 42–52 µm`).
3. **Root Cause 3 — Wide-Area Thin-Shell Scouting Speed & Stage-I Crack-Rim/Blister Confusion:**
   - Wave-5's `±2 vx` radial max-projection steered us to 6 crack/blister/blank sub-windows (`0` real Greek letters found in the 6 zoomed hotspots), while Stage-I readers (`reader-v3` and un-immunized adapters) still fire moderately on macro-tear rims (`PHerc1447_W6`, `r(rv3, Adp) = 0.674`) and fold creases (`PHerc1447_W2`, `r = 0.703`) — showing that BOTH faster Stage-II multi-line column scouting (`T7-C`) AND Stage-I hard-negative neural immunization (`T7-D`) have massive complementary upside!

### 2.4 Wave-7A Live Real-Scroll GT Calibration Telemetry (`PHerc1447` & Unseen `PHerc0841`, `0.00 CU` Local RTX 3080)

Before midnight, we completed our full **Wave-7A real-GT empirical calibration** (`32`-cube Stage-I gate + `8` non-overlapping real GT/margin windows [`452,875` real ink px across `PHerc1447` & strictly unseen `PHerc0841`] + `14`-window cross-audit against all `6` Wave-6 unread controls; `p3d_bytes_mutated == 0 B` SHA-256 verified). **Incorporate these five hard empirical constraints directly into your `T7-A..D` designs:**

1. **CT-Only Bilateral Epidermis (`max(inner, mid, outer)`) Beats Even `±2 vx` GT Band-Max (`+10.65 pp` over `delta_mid`!):**
   - Real Herculaneum carbon ink sits on whichever epidermis (`delta_inner` on `PHerc1447`, `delta_outer` on `PHerc0841_pos_0`, spanning `inner`–`outer` on `PHerc0841_pos_1`) faces the recto — offset **`-3.00 vx` (`-27.01 µm`)** from CT-only `delta_mid`!
   - Pooled pixelwise ROC-AUC (`6` GT pos windows): `thin_outer = 0.6212`, `thin_mid = 0.6721`, `thin_inner = 0.6742`, `thin_gt = 0.6868`, `±2 vx bandmax_gt = 0.7708`, **`fusion3_thin_bilat_max (100% CT-only) = 0.7786`** (beating `±2 vx` GT band-max on `5/6` windows, including `+21.96 pp` on `PHerc1447_pos_2`!). **`T7-C` MUST scan bilateral epidermis rather than `delta_mid` alone.**
2. **Real `t4_soft50_air88` Splatted Carbon Ink Empirical Normal `FWHM = 65–76 µm` (`7.3–8.5 vx`):**
   - Relative to GT: `FusionV2-3R` `FWHM = 7.66 vx` (`68.99 µm`, peak `-0.50 vx`); `H6C-3 Soft` `FWHM = 7.25 vx` (`65.29 µm`, peak `0.00 vx`). Relative to `delta_mid`: `FWHM = 8.14–8.46 vx` (`73.3–76.2 µm`, peak `-3.00 vx`). **`T7-B` (`H5B-4`) MUST widen its normal FWHM passband to `40–80 µm` (`4.5–9.0 vx`) and center on the epidermal peak inside `[delta_inner - 1.0, delta_outer + 1.0]`!**
3. **Why Wave-7A's `H6C-3 SoftFloor` Hit `#1` Unseen `PHerc0841` Sheet `H5B-2` (`0.6507`) Yet Lost Voxel `3D-AUC` (`0.7465` vs `FusionV2-3R` `0.8080`):**
   - `h6c3_softfloor_rv3lead` jumped `+11.11 pp` over hard-floor on unseen `0841` sheet `H5B-2` (`0.5396 → 0.6507`, `#1` overall!), cut `1447` neighbor bleed `-36%` (`0.2068 → 0.1315`), and crushed a real top-left tear false positive in `PHerc0841_margin_0` **`192×`** (`bilat H5B-2`: `0.0770 → 0.0004`, giving **`218.5×` pos/neg ratio** and **`1.0000` window AUC** across Part B!).
   - **YET** its uniform `p_floor = 0.025` pedestal + `0.46/0.54` log-odds geometric weighting dropped `3D-AUC` to `0.7465` and dimmed real Greek strokes (`p99 = 0.318–0.565` vs `FusionV2-3R` `0.845–0.999`). **`T7-A` (`H7C`) MUST anchor on a `0.0`-pedestal `FusionV2-3R` (`~0.80 reader-v3 + 0.20 adapters`) linear base with a strictly upper-tail multiplicative rogue-spike damper (`1.0` on faint/moderate ink) rather than `0.46/0.54` log-odds averaging!**
4. **Exact Bug Killing `H5B-3` & `H5B-3cal` (`0.0000` on 6/6 Real Greek-Ink Windows, `AUC = 0.5000`):**
   - `H5B-3cal` already fixed `normal_unimodality` (`0.25 → 0.94–1.00`) and cut `cavity_hot` `11.8×` (`0.287 → 0.024`), leaving **`lateral_stationarity_score == 0.000`** (`wave7_calibration.py:635`, `exp(-(v_eff / 0.30)^2)` where `v_eff = v_lat_hot + 0.85 * max(0, 0.82 - sym_align)` collapses to `0` on oblique/epidermal real ink!) as the exact zero-multiplier bug, plus residual `blister_dome_penalty = 0.40–0.42` on `3.4 vx` intact laminae. **`T7-B` (`H5B-4`) MUST replace `delta_mid`-centered `v_eff/0.30` with epidermal-peak-centered obliquity-tolerant kinematics and true sub-air cavity checks!**
5. **`14`-Window Cross-Scroll Baseline Already Reaches `ROC-AUC = 1.0000` (Validating `H7D-1` as `#1` `25–40 CU` Priority):**
   - Across all `14` real windows (`6` GT pos vs `2` `PHerc0841` margins + `6` Wave-6 unread controls), **`fusion3_thin_frac_ge_05`** (`thr=0.0139`, `5.82×` ratio) and **`fusion3_thin_p99`** (`thr=0.583`) already score **`ROC-AUC = 1.0000` / `PR-AUC = 1.0000`**, and `h5b2_fusion3_thin` scores **`0.9792`**. Visual QA confirms the remaining Stage-I gap is **tear-rim false positives** (`PHerc0841_margin_0`, `PHerc1447_W6`) coupled with **lower adapter recall vs `reader-v3`** — making **`H7D-1` (`T3-3` hard-negative + recall-boosted `DinoVol` adapter)** + **`H7D-2` (`1D` normal-ray calibrator)** the highest-ROI targets for our `25–40 CU` training budget!

---

## 3. Challenge `T7-A`: Rank-Preserving Smooth-Floor 3-Reader Epistemic Consensus (`H7C`)

### 3.1 Physical & Mathematical Problem Formulation
Design `fuse_rank_preserving_epistemic_3reader(raw_reader_probs, valid_mask=None, *, ls_floors=..., family_weights=..., tear_rim_risk=None, voxel_um=9.362, method="H7C-3")` operating directly on raw Stage-I `2D` sheet probabilities (`reader-v3` `LS=0.50`, `T3-2` `LS=0.25`, `T3-2b` `LS=0.25`) — advancing beyond our attached Wave-7A baseline `wave7_calibration.py`:
1. **Smooth-Floor / Bayesian-Beta LS Decompression:** Eliminate the `clamp(0) → 1e-5 → logit = -11.51` discontinuity so sub-floor fluctuations (`p <= p_bg`) map smoothly (`C^1`) to a bounded prior floor `p_prior ∈ [0.015, 0.04]` (logit `>= -4.2`), preserving finite, well-behaved log-odds variance everywhere.
2. **Asymmetric Amplitude- & Disagreement-Gated Epistemic Consensus:**
   - On **faint ink tails** (`reader-v3 ∈ [0.28, 0.60]` raw while one adapter sits near `0.11–0.18` raw), preserve **strict soft-tail rank monotonicity** (`Spearman rho >= 0.995` and `< 0.002` AUC loss vs `FusionV2-3R`).
   - On **high-amplitude single-reader rogue spikes** (`reader-v3 = 0.99` raw vs `T3-2 = T3-2b = 0.13` raw), activate strong epistemic damping so max rogue consensus is strictly **`< 0.08`** (`>= 12×` attenuation) and `epistemic_disagreement > 0.65`.
   - Preserve thin-stroke `3.5 vx` FWHM (`<= 1.05×` GT under `±1.0 vx` inter-reader shift), `< 1e-5` `D4` equivariance error, `< 50 ms/cube` (`M=3, K=40, 384×384`) on CUDA across `fp32`/`bf16`/`fp16`.

### 3.2 Hypothesis Tournament (`H7C-1` vs. `H7C-2` vs. `H7C-3`)
- **`H7C-1`:** Smooth-floor softplus LS inverse + constant mild log-odds LCB (`lam = 0.35`).
- **`H7C-2`:** Smooth-floor Bayesian-beta LS inverse + **amplitude- & dispersion-gated asymmetric LCB** (`lam_eff = lam_tail + (lam_peak - lam_tail) * gate_amp(max_logit) * gate_dis(sigma_epi)`).
- **`H7C-3`:** `H7C-2` + **smooth-support `D4` doubled-angle ridge-tangent reinforcement** restoring full peak confidence along multi-reader parallel strokes while maintaining strict soft-tail rank preservation and `< 0.08` rogue-spike suppression.

---

## 4. Challenge `T7-B`: Multi-Wrap-Aware, Lamina-Bounded 3D Normal-Stack Ink Discriminator (`H7B` / `H5B-4`)

### 4.1 Physical & Mathematical Problem Formulation
Design `score_multilamina_normal_stack_ink(p_aligned_stack, ct_aligned_stack, *, nu_offsets_vx, delta_nu_inner_vx=None, delta_nu_outer_vx=None, sheet_curvature_inv_mm=None, valid_mask=None, voxel_um=9.362, splat_fwhm_um=48.0, method="H7B-3")` improving upon our Wave-7A baseline `score_normal_stack_ink_physics_calibrated` in `wave7_calibration.py`:
1. **Realistic Multi-Wrap Benchmark Suite (`D1–D8` + Faint & Strong Ink):**
   - Every synthetic phantom MUST include **realistic `3.5–4.2 vx` compressed Herculaneum primary laminae WITH adjacent neighbor wraps at `±4.8 vx` (`±45 µm`)** AND realistic `t4_soft50_air88` splatted normal ink profiles (`FWHM = 4.2–5.2 vx`, peak amplitude both **strong `0.75`** and **faint real-scroll `0.32–0.45`**).
   - Distractor suite: `D1_fibers`, `D2_pinholes`, `D3_tear_rim`, `D4_diffuse_cloud`, `D5_blank_noise`, `D6_blister_dome` (split air cavity strictly *inside* the primary lamina + expanding lateral rings), `D7_fold_phase_halo` (high curvature + true single-wall bright overshoot above bulk parenchyma AND dark undershoot below local air), and **`D8_intact_multiwrap_blank_and_crack`** (normal multi-wrap stack with thin oblique fracture rim).
2. **Three Exact Physical Fixes Required:**
   - **Fix (i) — Intra-Lamina Bounded Cavity Scan:** Restrict `D6` split-lamina cavity detection strictly inside `[delta_nu_inner, delta_nu_outer]` with explicit neighbor-wrap exclusion (`blister_dome_penalty < 0.08` on intact multi-wrap sheets!).
   - **Fix (ii) — True Single-Wall Phase-Halo Detector:** Distinguish a normal `3.5 vx` flat lamina's rising inner wall + falling outer wall from a genuine X-ray phase-contrast dipole via same-wall overshoot-above-parenchyma + undershoot-below-air (or thickness-matched `erf`-residual ringing) coupled with `|kappa_sheet|` (`fold_halo_penalty < 0.08` on flat sheets!).
   - **Fix (iii) — Real Splat-PSF Normal Gate & Faint-Ink Recall:** Calibrate `fwhm_gate`, `lateral_stationarity`, and `amp_gate` so **faint real-scroll carbon ink (`peak = 0.35`, `FWHM = 4.8 vx`) on a multi-wrap sheet achieves `H5B-4 >= 0.15`** while ALL 8 distractors (`D1–D8`) score `< 0.015` (**`>= 10×` margin**, `< 3.0%` drift between `8.640` and `9.362 µm/vx`, `< 1.0 s` for `17×540×1280`).

### 4.2 Hypothesis Tournament (`H7B-1` vs. `H7B-2` vs. `H7B-3`)
- **`H7B-1`:** Lamina-bounded cavity + thickness-matched `erf`-residual phase-halo veto + splat-PSF normal gate.
- **`H7B-2`:** `H7B-1` + signed normal-displacement ridge-correlation lateral drift (`v_lat` weighted strictly on stroke-bandpass Hessian ridges).
- **`H7B-3`:** Unified multi-wrap `H5B-4` combining `H7B-2` + bilateral parenchyma intactness + sub-epidermal orthogonal weave bonus, calibrated for both faint (`0.35`) and strong (`0.75`) real splatted carbon ink.

---

## 5. Challenge `T7-C`: Vectorized `< 1.5 s/wrap` Thin-Shell Wide-Area Ribbon Scanner & Bookroll Column-Periodicity Scout (`H7A`)

### 5.1 Physical & Mathematical Problem Formulation
Design `scan_thin_shell_ribbon_and_column_periodicity(...)` so Wave-7/Wave-8 wide-area unread sweeps across `PHerc0125`, `PHerc1447`, `PHerc0358`, `PHerc0211`, `PHerc1203`, `PHerc1545`, and `PHerc. Paris. 4` NEVER waste CUs zooming into isolated crack rims again:
1. **Fast Vectorized / GPU-Accelerated Thin-Shell (`0.5 vx`) Ribbon Projection (`< 1.5 s` per `38 mm × 6 mm` wrap):**
   - Replace Wave-5's `±2 vx` radial max-projection and Wave-6's `4–5 min` Python-loop `49`-layer sampling with a fast vectorized/batched `SparseRibbonVolume` / PyTorch `grid_sample` (or chunk-batched LUT trilinear) thin-shell projector extracting `CT_mid(z, s)`, `P_thin(z, s)` (`±0.5 vx`), and a compact `9`-layer normal stack (`[-4, +4] vx`, step `1.0 vx`) in **`< 1.5 s` per full `38 mm × 6 mm` (`~640 × 4000 px`) synchronized wrap** with cryptographic `p3d_bytes_mutated == 0 B`.
2. **Bookroll Column-Periodicity & Multi-Wrap Continuity Scorer (`SCROLL_ANATOMY.md`):**
   - Herculaneum Greek prose rolls contain **columns of ~15–20 horizontal lines** (`~0.8–1.2 mm` line spacing in Z, spanning `~40–60%` of scroll height) repeating periodically across **consecutive wraps** (`~55–80 mm` tangential column pitch).
   - Formulate a strictly non-generative **axial line-band periodicity & multi-wrap coherence index** (`column_scout_score`) distinguishing genuine multi-line Greek prose column textures from isolated fracture rims, blister domes, and blank papyrus (`>= 10×` separation on multi-wrap synthetic bookroll benchmarks).

### 5.2 Hypothesis Tournament (`H7A-1` vs. `H7A-2` vs. `H7A-3`)
- **`H7A-1`:** Single-wrap thin-shell `H5B-4` max-window score (no multi-line or inter-wrap context).
- **`H7A-2`:** Axial Z-profile horizontal line-band FFT periodicity (`[0.5, 2.0] mm` line pitch) + single-wrap thin-shell `H5B-4`.
- **`H7A-3`:** Coupled **thin-shell `H5B-4` + axial horizontal line-band coherence + consecutive-wrap spatial-extent continuity** (`0` hallucination risk, `< 1.5 s/wrap` runtime).

---

## 6. Challenge `T7-D` (NEW — Unlocked `25–40 CU` Training Envelope): Shared-`DinoVol` Hard-Negative Artifact-Immunized & Direct-3D Neural Architecture Tournament (`H7D`)

### 6.1 Strategic Motivation & Hard Engineering Constraints
In Wave 6, even our best Stage-I 3-reader stack (`FusionV2-3R`) still showed high cross-reader correlation on **real macro-tear rims (`PHerc1447_W6`, `r = 0.674`) and fold creases (`PHerc1447_W2`, `r = 0.703`)** because none of the three Stage-I neural readers (`reader-v3`, `T3-2`, `T3-2b`) were explicitly trained against hard-negative 3D CT tear-rims, split blisters, and fold phase-halos! Meanwhile, in tightly crumpled or delaminated regions, `atlas-mini-h` `split_sheets` fragments 2D sheets before any 2D reader ever runs.

We now authorize **`25–40 Colab Pro+/Ultra Compute Units`** (`~2–3.5 hours` on `G4` `96 GB` or `A100` `80 GB`) to train ONE winning Stage-I neural upgrade under strict constraints:
1. **`<= 15.0 s/cube` Total Stage-I Latency Ceiling:** Our current 3-reader Stage-I pass takes `13.36 s/cube`. Any `T7-D` neural module MUST reuse the **already-computed** frozen `scrollprize/g256_compassrope_qknorm_step_781000` (`DinoVol` `CompassRoPE`) 3D token pyramid (adding `<= 0.6 s/cube` marginal latency, or replacing `T3-2b` for `+0.0 s/cube` net cost; or `<= 1.4 s/cube` if it runs as a direct 3D voxel student head alongside `reader-v3`).
2. **Zero Generative Hallucination & Strict Anti-Leakage:** Zero letter-template priors, zero diffusion/inpainting; strictly trained on allowed non-reserved regions (`PHerc1447` embargoed lower-2/3 Z, `PHerc0009B`, `PHerc1667`, `PHerc. Paris. 4`) with **`PHerc0841` strictly held-out unseen** and **zero reserved upper-Z voxels** from any of the 13 Grand Prize scrolls.
3. **Cross-Scroll Radiometric & Resolution Generalization:** Must incorporate `eb_phys3` physical radiometric normalization and resolution/contrast augmentation so gains transfer cleanly from `8.640 µm` (`PHerc1447`) to unseen `9.366 µm` (`PHerc0841`) and unread `9.362 µm` Grand Prize scrolls!

### 6.2 Neural Architecture, Hard-Negative Mining & Loss Tournament (`H7D-1` vs. `H7D-2` vs. `H7D-3`)
Evaluate and compare three distinct neural architectures, delivering production PyTorch `nn.Module` + training loss implementations and a clear **1st-choice recommendation** for our `25–40 CU` Wave-7B Colab training run:
- **`H7D-1` — Hard-Negative Artifact-Immunized Shared-Teacher Adapter (`T3-3`, `< 3.5M` trainable params, `<= 0.6 s/cube` marginal / `+0.0 s/cube` replacing `T3-2b`):**
  - Multi-scale `DinoVol` (`CompassRoPE`) pyramid adapter head (`D4`/steerable-equivariant or isotropic 3D-stem fusion) paired with an **Automated 3D CT Physics Hard-Negative Miner & Asymmetric Loss (`HardNegativePhysicsInkLoss`)**.
  - Explicitly computes per-voxel/per-sheet artifact risk weights (`w_tear_rim`, `w_blister_cavity`, `w_fold_phase_halo`, `w_fiber_crossing`) from raw CT during training and applies asymmetric focal + anti-bleed normal-slab contrast penalties so the neural adapter itself learns to output `p -> p_bg` on crack rims, blisters, and phase halos while maintaining/lifting faint carbon-ink recall (`3D-AUC >= 0.815+`, `0841` blank `p99 <= 0.15`)!
- **`H7D-2` — Cross-Fitted Strictly Non-Generative `1D` Normal-Ray & Multi-Reader Neural Calibrator (`< 4K` trainable params, `< 15 ms/cube`):**
  - Strictly **`1×1` lateral receptive field in `(z, s)`** (mathematically provable zero lateral glyph hallucination — verified by a unit test proving pixel `(z0, s0)` output has exact `0.0` gradient w.r.t. every neighbor pixel `(z != z0, s != s0)`!) operating solely along the `17`-voxel normal ray `(p_rv3, p_t32, p_t32b, local_CT_ray_17, local_thickness, local_curv)`.
  - Cross-fitted on embargoed `PHerc1447` folds (validated strictly unseen on `PHerc0841`), learning optimal nonlinear log-odds calibration + CT-ray artifact gating in `< 10 CU`.
- **`H7D-3` — Direct Segmentation-Free `256^3` 3D Voxel Ink Student Head on Frozen `DinoVol` Tokens (`<= 1.4 s/cube`):**
  - Lightweight 3D sparse/chunked voxel decoder fusing frozen `DinoVol` `/16, /8, /4` 3D tokens with an `eb_phys3` multi-scale 3D CT stem (`<= 6M` params) to predict 3D voxel ink logits directly inside a `256^3` crop **without** requiring `atlas-mini-h` `split_sheets` to succeed!
  - Trained with 3D normal-slab anti-bleed supervision (`positive` strictly on recto lamina voxels, hard `negative` on adjacent neighbor wraps at `±4–6 vx`, inter-wrap air gaps, and `D3`/`D6`/`D7` CT distractors) to maximize Track-A (`\$150K` 3D Ink Sprint) 3D-AUC in tightly folded regions!

---

## 7. Hard Acceptance Gates & Required Deliverables (`Return/` Subfolder)

Upload the following deliverables into `Round 7 Co-scientist/Return/`:
1. **`turn7_operators.py`** — Self-contained, clean Python 3.12+/3.14 PyTorch/NumPy/SciPy module with `try: import resource except ImportError: resource = None` (Windows + Linux compatible!), implementing all 4 winning components (`fuse_rank_preserving_epistemic_3reader`, `score_multilamina_normal_stack_ink`, `scan_thin_shell_ribbon_and_column_periodicity`, AND the `T7-D` PyTorch `nn.Module`s + `HardNegativePhysicsInkLoss`) + CLI `--benchmark-cuda --save-json <path>` verifying ALL hard gates:
   - **`T7-A`:** `D4` equivariance `< 1e-5`, rogue spike (`0.99` vs `2 × 0.13` raw) `< 0.08`, faint-ink soft-tail rank inversion `< 0.002` (`Spearman >= 0.995` even when 1 adapter dips to `0.11`), thin-stroke FWHM `<= 1.05×`, CUDA (`M=3, K=40, 384×384`) `< 50 ms/cube` & finite across `fp32`/`bf16`/`fp16`.
   - **`T7-B`:** Multi-wrap `3.8 vx` lamina (`±4.8 vx` neighbor wraps) faint (`0.35`) & strong (`0.75`) `true_ink_multiwrap` achieves `blister_dome_penalty < 0.08`, `fold_halo_penalty < 0.08`, `H5B-4 >= 0.15` (faint) / `>= 0.30` (strong), `100%` separation (`>= 10×` margin) over ALL 8 distractors (`D1–D8`), `< 3.0%` drift between `8.640` and `9.362 µm/vx`, `< 1.0 s` for `17×540×1280`.
   - **`T7-C`:** `< 1.5 s` per `640 × 4000` (`38 mm × 6 mm`) thin-shell wrap projection with `0 B` `P_3d` mutation (SHA-256 verified), `>= 10×` bookroll column-vs-crack-rim separation, and zero ink inputs to CT surface tracking.
   - **`T7-D`:** Working PyTorch forward/backward smoke pass on CUDA (`fp32`/`bf16`/`fp16`, finite grads & outputs) verifying parameter budgets (`H7D-1 < 3.5M`, `H7D-2 < 4K`, `H7D-3 < 6M`), `256^3` cube inference latency (`H7D-1 <= 0.6 s`, `H7D-2 <= 15 ms`, `H7D-3 <= 1.4 s`), exact `0.0` lateral neighbor gradient for `H7D-2` (mathematical zero-hallucination proof!), and `HardNegativePhysicsInkLoss` selectively up-weighting `D3`/`D6`/`D7` errors over flat blank background by `>= 4×`.
2. **`TURN7_TOURNAMENT_REPORT.md`** — Full mathematical derivations, hypothesis tournament tables (`H7C-1..3`, `H7B-1..3`, `H7A-1..3`, `H7D-1..3`), exact drop-in wiring guide for `wave7_calibration.py` / `hotspot_zoom_harness.py`, a concrete **`25–40 CU` Colab training recipe** (steps, LR schedule, batch/patch geometry, hard-negative mining curriculum, embargoed `PHerc1447` -> unseen `PHerc0841` promotion gates) ranking `H7D-1` vs `H7D-2` vs `H7D-3`, and honest failure-mode analysis.
3. **`turn7_operator_diagnostics.png`** (and `.svg`) — Multi-panel diagnostic plots comparing all tournament hypotheses across `T7-A`, `T7-B`, `T7-C`, and `T7-D` (latency/param Pareto + hard-negative loss response).
