# Google Labs Co-Scientist Turn-3 Research Brief — Zero-Air-Gap Pressed-Sheet 3D Anti-Bleed & Prize-Legal Teacher Feature Guidance

**Project:** Vesuvius Challenge Phase 3 (`3D Ink Detection Prize` Jan 10, 2027 + `Jan/Feb 2027 Progress Prizes` + private `PHerc. Paris. 4` Title)  
**Author / Team Lead:** Aaron Thomas Carpenter  
**Baseline Stack:** `ScrollPrize/villa@f182f60bd` + Patches `01..07` (`EB-Phys3` / `EB-Dual` + `SteerableSO2Stem3D` [`InstanceNorm`, `6.5e-6` C8 equivariance] + `AMbLSClDiceLoss` + `FiberAxisCanonicalizer` [$Q_4^{\text{FFT}}$] + `backproject_slab_recto_3d(..., mode="band_hessian")`)  
**Non-Negotiable Rules (`@sean` & Prize Compliance):**
- **Zero toy/synthetic accuracy claims:** Numerical tests strictly verify operator mathematics, physics, stability, and `fp16`/`bf16` hygiene; all accuracy claims are falsifiable on real held-out scrolls (`PHerc. 0841`, `PHerc. 1447`, `PHerc. 0814`, `256³` Track-A crops).
- **Strict 3D Ink Prize legality (`prize_3d_compliance.py`):** Every training/pseudo-label region must stay strictly below `floor(2*Z/3)` on all 13 Grand Prize 8–9 µm scrolls; crop inference `<= 2.5 mm` (`256³`); **NEVER** use leaked `DINOVOL v3 9.6 µm` (`villa #2946`, saw 27/28 ink labels) or `jeff-sub8`.

---

## 1. Empirical Phase-2 Results That Frame Turn 3

Stage 2A–2C validated four major wins and isolated **two exact physical/architectural bottlenecks** that remain unsolved:

- **Verified Wins:**
  1. Zero-retrain $Q_4^{\text{FFT}}$ lifted `reader-v3` across all 3 `PHerc. 0841` units (`+8.91 pp` mean `clDice`, `0841_agA +14.53 pp`, `0.000` regression on `1447`).
  2. `SteerableSO2Stem3D` (`InstanceNorm`) + `EB-Phys3`/`EB-Dual` + `AMbLSClDiceLoss` eliminated cross-scroll BN drift (`ema_val_loss 1.016 -> 0.917`), delivered a statistically significant `PHerc. 1447` win (`1447_w058 +0.0329`, 95% CI `[+0.0063, +0.0553]`; Track-A `PHerc1447` `3D-AUC 0.6287`, `+0.0436`), vaulted unseen `PHerc. 0814` **`+11.5 pp` AUROC (`0.571 -> 0.686`) / `+11.2 pp` AUPRC**, and cut Blank-Papyrus `FPR@0.5` **`-99.8%`** (`2.22% -> 0.0046%`).
  3. Decoupled `band_hessian` (`|d - c| <= 2` + peak-normalized recto gate) slashed `elai_air_spill` by **43%–53%** (`0.3309 -> 0.1886`, half of `reader-v3`'s `0.3764`) and `hessian_air_spill` by **66%** (`H_sheet` `0.754 -> 0.903`) while preserving **97.5%** of `3D-AUC` (fixing Wave-1's `-0.08` full-geodesic AUC drop).

- **Two Unsolved Bottlenecks for Co-Scientist Turn 3:**
  1. **Zero-Air-Gap Pressed-Sheet Neighbor Bleed (`elai_nbr_bleed` rose `0.314 -> 0.408` under `band_hessian` and `0.340 -> 0.580` under `NormalRayAirBarrier` on `PHerc. 1447`):**
     - On air-gapped wraps, geodesic air barriers crush spill. **However**, on tightly compressed Herculaneum wraps where a sheet's recto contacts the adjacent inner wrap's verso with **zero open air gap** (~40% of lifted rays in `PHerc0800`/`0343P`/`0211`/`1447`), `a_air(z) ≈ 0` provides no opacity barrier, and band-limiting `|d - c| <= 2` around an imperfect local surface peak can concentrate energy onto the pressed neighbor verso (`@Forrest` & `@FullsendCarter`'s Dec 11 Discord bottleneck).
  2. **Closing the `0.65 -> 0.88+` AUC Capacity Gap via Prize-Legal 3D Feature Guidance (No `#2946` Leakage):**
     - `reader-v3` (`384²`, large multi-scroll corpus) scores `0.8524` (`0841`) / `0.8161` (`1447`) / `0.8204` & `0.7700` (Track-A `256³`), whereas our 9-segment `192²` `P2-3`/`P2-4` models score `0.6535` / `0.6297` / `0.6025` & `0.6287`.
     - Inside `atlas-mini-h-allowed` (100% 3D-Ink-Prize-legal, trained strictly on `12,868` cubes outside reserved top-1/3 Z), we **already run `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`)** on every `256³` crop to extract local surfaces!

---

## 2. Two Focused Tournament Challenges Requested from Co-Scientist

### Challenge 3A — Pressed-Seam (Zero-Air-Gap) 3D Recto Attribution Without Hurting `3D-AUC`
Design and mathematically verify a drop-in upgrade to `backproject_slab_recto_3d` (and/or a lightweight post-`atlas-mini-h-allowed` normal-ray separator) that lowers `PHerc. 1447` `elai_nbr_bleed` from `0.31–0.41` to **`<= 0.15`** while maintaining `elai_air_spill <= 0.20`, `H_sheet >= 0.88`, and **`>= 0.00` `3D-AUC` delta** vs standard `(-1..+2)` extrusion on `reader-v3` and `P2-3`:
- Evaluate physics cues that survive **zero air gap**:
  1. **Signed Paganin Phase-Fringe Dipole Asymmetry** ($\partial_n I$ / $\partial_n^2 I$ / $\partial_n^3 I$ polarity across the recto-to-air vs recto-to-pressed-verso contact boundary);
  2. **Through-Depth Orthogonal Fiber-Orientation Discontinuity** (a single papyrus sheet transitions from horizontal verso fibers to perpendicular recto fibers across thickness $h \approx 100\text{–}150\,\mu\text{m}$, whereas a pressed inter-sheet contact jumps directly from sheet $k$'s recto to sheet $k{+}1$'s orthogonal verso — measurable via local depth-resolved $Q_2(z)$ / $Q_4(z)$ phase jump $\Delta\theta(z)$!);
  3. **Cross-Sheet Normal-Ray Competition (Joint Multi-Sheet Softmax Attribution)** inside each `256³` crop: because `atlas-mini-h-allowed` extracts *all* sheets $k = 1\dots K$ in the cube simultaneously, compare independent per-sheet splatting against **joint multi-sheet competitive attribution** (assigning every 3D voxel predominantly to the single sheet $k^*$ with highest surface-locked recto evidence minus pressed-seam distance penalty).
- Deliver: exact derivation, drop-in NumPy/PyTorch reference implementation compatible with `src/vesuvius_lab/crop3d_adapter.py`, and zero-air-gap pressed-seam stress test proving `nbr_bleed` reduction without attenuating true recto peak `bandmax4`.

### Challenge 3B — Prize-Legal Multi-Scale Feature Fusion & Calibration for `256³` Track-A Crops
Given a `256³` crop where prize-legal `atlas-mini-h-allowed` (`dinovol_teacher_backbone.pt`) already produces 3D volumetric embeddings + local sheet meshes:
1. Design a **low-CU (`<= 15 CU` on A100/L4), zero-leakage (`z < floor(2*Z/3)`) adapter/reader** that fuses our verified `SteerableSO2Stem3D` (`InstanceNorm`) + `EB-Phys3` high-frequency texture branch with frozen multi-scale `dinovol_teacher_backbone.pt` 3D structural tokens (avoiding `#2946` `DINOVOL v3 9.6 µm`), OR
2. Design a **zero-retrain / low-shot rank-calibrated multi-reader fusion** combining prize-legal `reader-v3` (with our verified $Q_4^{\text{FFT}}$ canonicalizer!) + `argus-v3` + our `SteerableSO2` calibrated `P2-3/P3-1` reader (exploiting our `-99.8%` blank-papyrus FPR to suppress `reader-v3` false-positive clouds on blank/damaged wraps without losing recall on faint strokes).
- Deliver: exact architectural/fusion equations, VRAM budget (`<= 16 GB` `fp16`/`bf16`), and falsifiable promotion gates (`0841 >= 0.88`, `1447 >= 0.83`, `elai_nbr_bleed <= 0.15`, `elai_air_spill <= 0.20`, `<= 15 s/cube`).
