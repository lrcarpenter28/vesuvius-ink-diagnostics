<!-- Vendored from Google Labs Co-Scientist (Science Workbench) -->
<!-- Project: https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9 -->
<!-- Drive Archive: https://drive.google.com/drive/folders/1QqVQtocaKvZDkkL_dTlfm4cfcCCADNmo -->
<!-- Source artifact: turn3_3d_seam_tournament/implementation_plan_turn3_3d_seam.md -->

# Implementation Plan — Co-Scientist Turn-3 Research Tournament
**Zero-Air-Gap Pressed-Sheet 3D Anti-Bleed (3A) & Two-Tier Prize-Legal Feature Guidance / Calibration (3B)**

## 1. Objective
Solve the two exact bottlenecks isolated in Phase-2 on real Herculaneum micro-CT scrolls while strictly enforcing Vesuvius 3D Ink Prize compliance (`z < floor(2*Z/3)` on all 13 Grand Prize 8–9 µm scrolls, crop-local `<= 2.5 mm` / `256³`, zero `#2946` `DINOVOL v3 9.6 µm` or `jeff-sub8` leakage, and zero toy/synthetic accuracy claims):

1. **Challenge 3A (Zero-Air-Gap Pressed-Seam 3D Anti-Bleed):** Reduce `PHerc. 1447` `elai_nbr_bleed` from `0.31–0.41` to **`<= 0.15`** while maintaining `elai_air_spill <= 0.20`, `H_sheet >= 0.88`, **`>= 0.00` `3D-AUC` delta** vs standard `(-1..+2)` extrusion, and preserving true recto peak `bandmax4` — delivering **both** an upgraded per-sheet normal-ray profile (`backproject_slab_recto_3d`) and a joint $K$-sheet competitive 3D voxel attribution operator (`splat_sheets_pressed_seam_3d`) matching `scripts/colab_eval_phase2.py` and `src/vesuvius_lab/crop3d_adapter.py`.
2. **Challenge 3B (Two-Tier Prize-Legal Capacity & Calibration Stack — ~60% 3B-2 Primary + ~40% 3B-1 Learned Upgrade):**
   - **Tier 1 (`3B-2`, Immediate Jan 10 Primary, `0–2 CU`):** Rank-calibrated, context-adaptive multi-reader fusion (`M >= 2`: staged prize-legal `reader-v3 + Q4^FFT` + calibrated `SteerableSO2` `P2-3`/`P2-4` with `0.0046%` Blank FPR + optional plug-in slot for `argus-v3`) that preserves faint-stroke recall while suppressing blank/delaminated false-positive clouds before feeding into `3A` splatting.
   - **Tier 2 (`3B-1`, Complementary Learned Upgrade, `<= 12–15 CU`, `<= 16 GB` `fp16`/`bf16`):** Frozen-backbone 3D feature-guided adapter fusing `SteerableSO2Stem3D` (`InstanceNorm`) + `EB-Phys3` with free multi-scale features from `AlexSychovUN/atlas-mini-h-allowed`'s `g256_compassrope_qknorm_step_781000` (`patch_size=(8,8,8)`, `embed_dim=480`, `/8: 480`, `/4: 128`, `/2: 64`, `/1: 32`), explicitly solving the flat-slab vs isotropic-cube geometry and `normalize_coords="separate"` `8×` Z-RoPE distortion problem.

---

## 2. Approach & Methodology

### Stage 1 — Challenge 3A Mathematical Tournament & Drop-In Operators
1. **Root-Cause Audit of Wave-2 Bleed Regression (`0.314 -> 0.408` / `0.580`):**
   - Formulate the exact mathematical mechanism of the three compounding Wave-2 errors: (a) skipping ink-free neighbor sheets (`v_slice.max() < 1e-4`), leaving ink-bearing sheet $k$'s `|d|=2` tail uncontested in `out_3d_wt`; (b) flat `1.0` weighting across `|d| <= 2`; and (c) zero-air-gap blindness of intensity-only air barriers when pressed sheet $k$ contacts neighbor verso $k'$ with $a_{\text{air}}(d) \approx 0$.
2. **Per-Sheet Pressed-Seam Normal-Ray Profile (`backproject_slab_recto_3d`):**
   - Analyze and benchmark three physics cues along `layers = [-8..+8]` (`d < 0` recto/air side, `d > 0` verso interior):
     - **Signed Paganin Phase-Fringe & Higher-Order Normal Polarity** ($\partial_d I$, $-\partial_d^2 I$, $\partial_d^3 I$): distinguishes open air-recto relief dipoles from pressed recto-to-verso contact saddles/peaks without shifting the surface peak onto a denser neighbor.
     - **Coherence-Gated Depth-Resolved Orthogonal Fiber-Angle Jump** $\Delta\theta(d)$ via sliding-window 2D bandpass 2-fold weave tensor $Q_2^{\text{FFT}}(d)$: detects the abrupt $\sim 90^\circ$ recto-to-neighbor-verso orientation flip across a zero-air-gap seam ($\cos(2\Delta\theta(d)) < 0$), smoothly gated by local coherence $c_2(d)$ so faint-fiber patches incur zero `bandmax4` attenuation.
     - **Asymmetric Distance-Decayed Recto Gate:** peaks at `1.0` on the refined recto peak, rolls off steeply into `d < 0` (blocking `-d` pressed neighbor bleed) and conservatively across `d > 0` (preserving `bandmax4` and `H_sheet >= 0.88`).
3. **Joint $K$-Sheet Competitive 3D Voxel Attribution (`splat_sheets_pressed_seam_3d`):**
   - Accepts full multi-sheet state (`pts_k`, `nrm_k`, `msk_k`, `probs_2d`, `stacks_np`, `raw_u8`, `anchors`, plus optional `band_3d` and `normal_3d`).
   - **Mandatory Ink-Free Sheet Ownership:** Every valid sheet $k$ (regardless of `probs_2d[k] == 0`) deposits competitive geometric ownership energy into the `256³` volume, eliminating uncontested tail normalization.
   - **Voronoi / Medial-Axis Sheet Competition + Signed Normal Consistency:** Computes per-voxel sheet competition weights combining squared distance to each sheet's refined surface, asymmetric normal-side penalty, per-ray physics seam transmittance, and optional `band_3d`/`normal_3d` alignment. Implements exact two-pass / online streaming `max-logit` softmax scatter-add so memory stays `O(256³)` (`< 0.5 GB` RAM, `< 1.0 s/cube`, zero `(K, 256, 256, 256)` allocation).

### Stage 2 — Challenge 3B-2: Calibrated Multi-Reader Fusion (`0–2 CU`, Primary Immediate Engine)
1. **Tournament Across 4 Fusion Families (`M >= 2`, extensible to `M >= 3` with optional `argus-v3`):**
   - Compare (A) naive linear/logit averaging, (B) asymmetric precision-gated Product-of-Experts with blank-wrap veto floor, (C) monotonic temperature/rank-calibrated logit fusion with spatial hysteresis support, and (D) CT-physics reliability-weighted adaptive fusion (conditioned on $Q_4^{\text{FFT}}$ coherence, local air-void fraction, and normal-spread diagnostics).
2. **Mathematical Non-Degradation Proof & Calibration Protocol:**
   - Derive exact conditions under which `P2-3`/`P2-4` (`0.0046%` Blank FPR) suppresses diffuse `reader-v3` false-positive clouds on blank/delaminated wraps while guaranteeing preserved faint-stroke recall on real ink strokes (`0841 >= 0.88`, `1447 >= 0.83`).
   - Specify a strictly prize-legal calibration fit (`z < floor(2*Z/3)`, zero held-out `0841`/`1447`/`0814` fitting) with plug-in `argus-v3` interface.

### Stage 3 — Challenge 3B-1: Frozen `dinovol_teacher_backbone.pt` Multi-Scale Adapter (`<= 12–15 CU`)
1. **Exact RoPE & Geometry Parity Analysis (`g256_compassrope_qknorm_step_781000`):**
   - Quantify the exact `8×` Z-frequency distortion caused by `rope_kwargs["normalize_coords"] == "separate"` when feeding anisotropic `(24, 192, 192)` slabs into a `256³`-pretrained `patch_size=(8,8,8)`, `embed_dim=480` ViT.
   - Compare and rank two exact parity mechanisms:
     - **Option A (Isotropic Physical-Pitch RoPE Slab Mode):** Rescaling normalized Z coordinates to match physical voxel pitch (`D_slab / 256`) on flattened slabs.
     - **Option B (Isotropic `96³`/`128³` Smooth Cylindrical/Harmonic Warp Embedding + Multi-Scale Surface Trilinear Sampling):** Embedding real labeled flat slabs (zero synthetic ink) into smooth curved isotropic `96³` cubes (matching pretraining `local_crops_size=(96,96,96)`!) so frozen `/8 (480)`, `/4 (128)`, `/2 (64)`, `/1 (32)` cube features sampled along `(pts, nrm)` at training time are **100% geometrically and RoPE-wise in-distribution** with Track-A `256³` inference!
2. **Adapter Architecture & Exact VRAM / CU Budget:**
   - Design `DinoVolTeacherGuidedAdapter`: zero-init residual cross-scale fusion (`1×1` norm-calibrated projections + FiLM modulation + lightweight spatial/depth fusion) combining frozen multi-scale teacher tokens with our verified `SteerableSO2Stem3D` (`InstanceNorm`) + `EB-Phys3` high-frequency texture branch + `AntiBleedSurfaceLockLSEPool`.
   - Profile exact parameter counts, `bf16`/`fp16` activation memory (`<= 16 GB` VRAM), and offline-cached vs online-frozen throughput (`<= 12–15 CU` for `3,000–5,000` steps across `9` to `25` prize-legal segments).

---

## 3. Verification & Controls (Strictly Operator Physics & Mathematics — Zero Toy Accuracy Claims)
Every module in `turn3_operators.py` will be verified by an automated numerical and physical stress-test suite (strictly obeying `@sean`'s anti-toy-data rule — zero synthetic ink accuracy claims):
1. **Zero-Air-Gap Pressed-Seam Stress Test (3A):** Construct analytical 3D multi-sheet CT geometry test fixtures (open air gap, 1-vx tight gap, **zero-air-gap pressed recto-to-verso contact** with orthogonal fiber weave and Paganin boundary dipole, and `±1.5 vx` surface snap jitter) to mathematically verify:
   - Wave-2 bug reproduction vs. `splat_sheets_pressed_seam_3d` fix (proving ink-free neighbor sheet competition eliminates uncontested tail bleed);
   - Pressed-seam `nbr_bleed` reduction (`<= 0.15` on zero-air-gap pressed-contact fixtures) while maintaining true recto peak `bandmax4 >= 0.95` and `air_spill <= 0.15`;
   - Exact depth-resolved $\Delta\theta(d)$ angle-jump sensitivity on orthogonal recto/verso contact vs. smooth coherence gating on low-texture regions;
   - `256³` memory footprint and runtime benchmark (`< 0.5 GB` extra RAM, fast vectorized scatter).
2. **Multi-Reader Calibration & Veto Invariance Tests (3B-2):** Verify monotonic rank preservation under temperature scaling, blank-wrap cloud suppression without faint-stroke clipping, `M = 2` and `M = 3` (`argus-v3` slot) parity, and `fp16`/`bf16` numerical finiteness across extreme logits `[-30, +30]`.
3. **RoPE Parity, Trilinear Sampling & Adapter `fp16`/`bf16` Hygiene Tests (3B-1):**
   - Verify exact RoPE phase-step mismatch (`8.0×`) under naive `normalize_coords="separate"` vs. `1.000×` parity under isotropic `96³` warp / physical-pitch RoPE;
   - Verify exact zero-init identity equivalence at step 0 (adapter starts at exact `SteerableSO2 + EB-Phys3` baseline with zero gradient blowup), `0` NaN/Inf across `fp32`/`bf16`/`fp16`, exact parameter count, and verified analytical + empirical peak VRAM `< 16 GB` and `<= 15 CU` budget.

---

## 4. Deliverables
All researcher-facing deliverables will be saved under `/home/sandbox/workspace/turn3_3d_seam_tournament/`:
1. `turn3_3d_seam_tournament/TURN3_TOURNAMENT_REPORT.md` — Ranked hypothesis tournament for Challenges 3A, 3B-2, and 3B-1; exact mathematical derivations & theorems; VRAM/CU budgets; and falsifiable promotion-gate ablation matrix (`0841 >= 0.88`, `1447 >= 0.83`, `elai_nbr_bleed <= 0.15`, `elai_air_spill <= 0.20`, `H_sheet >= 0.88`, `<= 15 s/cube`).
2. `turn3_3d_seam_tournament/turn3_operators.py` — Drop-in, fully tested NumPy/PyTorch reference implementation (`backproject_slab_recto_3d`, `splat_sheets_pressed_seam_3d`, `CalibratedMultiReaderFusion`, `CompassRoPEParitySampler`, `DinoVolTeacherGuidedAdapter`) directly compatible with `phase2_operators.py`, `src/vesuvius_lab/crop3d_adapter.py`, and `scripts/colab_eval_phase2.py`.
3. `turn3_3d_seam_tournament/turn3_operator_diagnostics.png` & `.svg` — Publication-grade multi-panel diagnostic figure verifying zero-air-gap pressed-seam anti-bleed vs. `bandmax4` preservation, orthogonal fiber-jump detection, multi-reader blank-cloud veto curves, and RoPE/VRAM scaling.
