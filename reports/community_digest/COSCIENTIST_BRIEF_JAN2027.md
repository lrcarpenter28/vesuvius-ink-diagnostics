# Google Labs Co-Scientist Hypothesis-Tournament Brief — Phase 2 (December 2026 -> January 2027)

**Workbench Project:** `https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9`  
**Prior Turn Foundation:** Turn 1 delivered the vendored physics operators (`src/vesuvius_lab/coscientist_operators.py`: `ScrollAnchorStats`, `EB-Dual` `C=2`, `EB-Phys3` `C=3`, `SurfaceLockAttnZPool`, `AMbLSHardNegLoss`), which were implemented, tested (`442 passed` upstream `ScrollPrize/villa` tests), and empirically validated across a 6-run (`Runs 0..5`) isotropic multi-scroll ablation (`12.14 CU` total on Colab Pro+ A100/L4).  
**Open-Source Release:** Code (`MIT`) at `https://github.com/lrcarpenter28/vesuvius-ink-diagnostics` | Weights (`CC-BY-NC 4.0`) at `https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize` | Live PR `https://github.com/ScrollPrize/villa/pull/2996`.

---

## 1. Verified Empirical Baseline from Our Turn-1 Stack (`Runs 0..5`, 3,000 Steps, Isotropic `7.91–9.60 µm`)

All 6 runs trained identically (`seed=42`, `vesuvius_unet_3d_stem_2d`, `patch_size=[17, 128, 128]`, `batch_size=16`, `num_iterations=3000`, `fp16`) on embargoed (`>= 256 px` moat, `0.00%` CT voxel leak, `0` split ink components) `PHerc. Paris. 4 w00` (L0 `7.91 µm`) + `PHerc. 0139 w016/w029` (L2 `9.60 µm`), evaluated zero-shot on unseen `PHerc. 0814` (L2 `8.00 µm`), `282,624 px` ink-free blank-papyrus blocks, and `479,744 px` 3D macroscopic crack/void regions (`17`-slice Z-mean `<= 0.65 * tau_otsu`):

| Run | Stack | Unseen `0814` AUPRC / AUROC | Intra-Scroll AUPRC / AUROC / F1 | `w00` L0 AUPRC | `0139/w016` (`87.5%` void) AUPRC | `0139/w029` (`45.1%` void) AUPRC / F1 | Blank Papyrus FPR@0.5 | 3D Macro-Void AUPRC / AUROC | AMP Overflows |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 0** | `robust_mad` (`C=1`), default stem, `Smooth 0.5` | `0.3179` / `0.4969` | `0.6479` / `0.5931` / `0.7611` | `0.6803` | `0.2983` | `0.2907` / `0.4739` | `81.20%` | `0.4969` / `0.6027` | `0` |
| **Run 1** | `scroll_anchored` (`C=1`), `AMbLS-HN`, `coscientist_sync` | `0.3413` / `0.4834` | `0.7346` / `0.6757` / `0.7611` | `0.7822` | `0.2544` | `0.4191` / `0.4525` | `8.62%` | `0.4951` / `0.5566` | `1` |
| **Run 2** | `EB-Dual` (`C=2`), default `max_z`, `AMbLS-HN` *(saddle)* | `0.3220` / `0.4808` | `0.6197` / `0.5273` / `0.7506` | `0.6688` | `0.2941` | `0.4118` / `0.4982` | `0.00%*` | `0.4275` / `0.4730` | `1` |
| **Run 3** | `EB-Dual` (`C=2`), `SurfaceLock-Attn-Z`, `AMbLS-HN` | `0.2895` / `0.4433` | `0.7262` / `0.6819` / `0.7643` | `0.7827` | `0.3116` | `0.2899` / `0.3865` | **`4.01%`** | `0.4655` / `0.5508` | **`0`** |
| **Run 4** | **`EB-Dual` (`C=2`), `surface_lock_lse` + `Dropout2d`, `600`-step `lam_hn` warmup, `AdamW` + `EMA`** | **`0.3565`** / `0.4718` | **`0.7875`** / **`0.7495`** / **`0.7796`** | **`0.8049`** | `0.3743` | `0.5012` / `0.4914` | `5.00%` | **`0.5554`** / `0.6109` | **`0`** |
| **Run 5** | **`EB-Phys3` (`C=3`, Paganin `-d²/dz²`), same Wave-3 stack** | `0.3501` / **`0.5233`** | `0.7772` / `0.7141` / `0.7654` | `0.7925` | **`0.3827`** | **`0.5147`** / **`0.5441`** | `5.12%` | `0.5531` / **`0.6117`** | **`0`** |

### Key Empirical Discoveries from Wave 2 & Wave 3
1. **Training-only `600`-step linear `lam_hn` warmup (`0 -> 0.35`, invariant `0.35` in `eval()`) + `AdamW` + lean `16`-channel `surface_lock_lse` + `Dropout2d(0.10)` + `EMA(0.995)`** completely eliminated Run 2's analytical constant-logit saddle ($z^* \approx -1.323, p^* \approx 0.210$) and Run 3's unseen-scroll overfitting (`0/100` AMP overflows).
2. **`EB-Dual` (Run 4) vs. `EB-Phys3` (Run 5) are physically complementary:** Run 4 leads aggregate AUPRC across unseen `0814` (`0.3565`), combined intra-scroll (`0.7875`), intact `w00` L0 (`0.8049`), and 3D Macro-Void (`0.5554`); Run 5 (adding Paganin $-\partial^2/\partial z^2$ normal curvature) leads heavily fractured `PHerc. 0139` (`w016` `0.3827`, `w029` **`0.5147` / F1 `0.5441` / AUROC `0.7216`**) and takes **#1 AUROC** on both unseen `0814` (`0.5233`) and 3D Macro-Void (`0.6117`).
3. **Engineering bug noticed:** Tracking `best_val_loss` from step `500` fired *before* `hn_warmup_steps=600` completed (`val_loss` was artificially lower while `lam_hn < 0.35`), whereas `ckpt_003000.pth` (EMA) outperformed step-500 by `+0.1251` Intra-Scroll AUPRC. Best-checkpoint selection must be gated to `step >= hn_warmup_steps`.

---

## 2. December 2026 Community State of the Art & Measured Failure Modes (Vesuvius Discord + `ScrollPrize/villa`)

1. **Standard Held-Out Benchmarks & Current Ceilings:**
   - **Held-out `PHerc. 0841 w00` (9.366 µm, ~1.4 cm²):** `Rectina m4` `0.936` ROC-AUC; `Argus V3` `0.935` AUC / `0.779` clDice; `Reader V3` `0.916` AUC; `Reader V4` `0.901`; stock `scrollprize/ink_9um` seeds `0.746–0.781` (whereas averaging all 14 `ink_9um` weights lifted mean AUC `0.839 -> 0.923`).
   - **Held-out `PHerc. 1447 w058 / w060` (8.64 µm):** `YoussefNader`'s `v8-in` (`4x` upsample *before* UNet + `InstanceNorm` + curated 9 µm-signal training set) reaches **`0.86 / 0.81` zero-shot AUC**.
   - **Native 3D Ink Detection (`256³` crops, `<= 2.5 mm`/side, NO global segmentation, strict top-1/3 Z holdout `floor(2*Z/3)` on all 13 GP scrolls):**
     - Pure 3D `stos` (`2.4 µm` scribble UNet) collapses at 9 µm (`0.51` AUC on `1447`, `0.545` on `0841`; fine-tuning `v8b` lifts `0841` between-core AUC `0.537 -> 0.618` while within-core drops `0.576 -> 0.535`).
     - **Winning 3D paradigm right now (`incrop-3d-ink`):** Prize-legal local surface finder **`atlas-mini-h-allowed`** (`0.985` found / `0.846` Dice on 300 held-out cubes, trained strictly outside reserved top-1/3 Z slices) + parabola peak refinement + normal-intersection auto-umbilicus (`0.0%` wrong-sign normals on `1447`, `0.6%` on `0841`) -> 2.5D reader (`reader-v3`, 17 layers) achieves **`0.86` AUC on `PHerc0841`** and **`0.81` AUC on `PHerc1447`**!
2. **Six Quantified Physical & ML Failure Modes Still Unsolved Across the Community:**
   - **F1 — Class imbalance + BCE/Dice failure (`@sean`, Dec 13):** Lead maintainer explicitly identified class imbalance under BCE/Dice + label scarcity as the #1 bottleneck in 3D ink.
   - **F2 — Adjacent-wrap bleed & air spill in 3D crops (`Elai` / `dr_faust3704`):** ~40% of lifted rays on `0800`/`0343P`/`0211` have a second CT peak within `±7` vx (~60 µm); raw 3D ink models show `nbr_bleed=0.589`, `leak=0.645`, `air_spill=0.88`, while blunt normal-contrast gating cuts leak `4.2×` only at the expense of `recto_AUC` (`0.638 -> 0.578`).
   - **F3 — Non-rotation-invariance of SOTA 2.5D readers (`stephane.gouttebroze`):** `Argus-v3` and `Reader-v3` fail badly at 45° fiber tilt; aligning papyrus fibers to pixel axes gave **`+9%` / `+20%` text contrast** on `0846B` and darkened background on `14/14` `0841` crops. Meanwhile `BispectrumHarmonicBCC3D` (`PR #2990`, 1.04M params) showed `SO(2) × Z2` invariants beat `MedNeXt3D` on `Paris4` (`0.880` vs `0.862` AUC) and zero-shot `1667`.
   - **F4 — Recto/Verso Z-flip asymmetry (`Jmsteph`):** Dropping Z-flip augmentation raised 3D ResNet-18 AP across **12/12 eval sets (`0.794 -> 0.849`)** and cut blank FP (`8.1% -> 6.4%`). Orientation matters (`@OBCD`: wrong depth direction loses `0.09–0.20` AUC; output-spread heuristic was right `60/60`).
   - **F5 — Native 9 µm PSF Blur & Air-Fraction Z-Score Drift (`@Jason`, `@Forrest`, `TequilaYuen`):** Native 9 µm scans exhibit an extra `~0.65`-px Gaussian blur relative to `4×`-pooled 2.4 µm scans, and standard patch z-scoring shifts systematically with local air-to-papyrus volume fraction.
   - **F6 — Anti-leakage constraints (NON-NEGOTIABLE):** (a) Zero training or pseudo-labeling inside top-1/3 Z (`floor(2*Z/3)`) of the 13 GP scrolls; (b) `DINOVOL v3 9.6 µm` pretrained weights saw 27/28 open ink labels (do not claim zero-shot using contaminated checkpoints); (c) zero synthetic/toy-only proofs (`@sean`'s pinned rule) — every hypothesis must verify on real held-out scrolls (`PHerc. 0841`, `PHerc. 1447`, `PHerc. 0814`, `PHerc. 0009B`).

---

## 3. Target Design Challenges for Co-Scientist Hypothesis Tournament

**Compute & Hardware Constraints:** Local control plane (`RTX 3080` 10 GB) for unit/CUDA smoke gates; Google Colab Pro+ (`A100` 40/80 GB, `G4` 96 GB, or `L4` 24 GB) with **`<= 20 CU` per experimental wave** (strongly preferring `< 15 CU`, `< 16 GB` VRAM models that run fast on `256³` crops and full `ink_9um` / `v8-patchpack` real-scroll corpora).

Please run a rigorous mathematical/physical hypothesis tournament and deliver **actionable, implementable PyTorch formulations** addressing three coupled questions:

### Challenge 1 — Unified Adjacent-Wrap Anti-Bleed & Surface-Locked 3D-to-2.5D Ink Architecture (for `<= 2.5 mm` 3D Crops AND Flat `ink_9um` Surfaces)
- When sampling a `17`- or `21`-slice normal subvolume around a crop-local surface (from prize-legal `atlas-mini-h-allowed` + parabola peak refinement, where ~40% of rays encounter a neighboring papyrus sheet within `±7` voxels at `~8–9 µm`), how should we mathematically upgrade **`SurfaceLockAttnZPool` / `surface_lock_lse` + `EB-Phys3`** so the model **suppresses neighboring-sheet `-d` bleed (`nbr_bleed`, `air_spill`) WITHOUT sacrificing `recto_AUC`**?
- Specifically analyze:
  1. **Signed-distance / sheet-boundary gating** along the local normal ray using the 1D CT density profile $I(z)$ (e.g., first-minimum air-valley truncation along $+z$ and $-z$ from the recto peak vs. learned asymmetric depth prior),
  2. **Recto-vs-verso asymmetric depth filters** (strictly disabling Z-flip and explicitly encoding signed offset from the air-papyrus recto interface), and
  3. **Input resolution & equivariance:** Should we adopt `YoussefNader`'s pre-UNet upsampling (`InstanceNorm` vs `EB-Dual`/`EB-Phys3`), local **fiber-axis canonical rotation** (via 2D structure tensor in the tangent plane), or lightweight **steerable / `SO(2)`-equivariant** stem convolutions?

### Challenge 2 — Optimal Loss, Calibration & Native-9 µm Domain-Shift Curriculum Under Severe Class Imbalance
- Building on `@sean`'s diagnosis (class imbalance + BCE/Dice bottleneck) and our empirical success with `AMbLS-HN` + `600`-step linear warmup:
  1. Derive an improved **calibrated thin-stroke + hard-negative loss** combining `AMbLS-HN` with **clDice / centerline-aware topology weighting** (to excel on both thick human labels and thin-stroke papyrologist legibility, as measured by `jamiejmann`'s `PHerc. 0841` `clDice` + `ROC-AUC` leaderboard) while avoiding the constant-logit saddle ($z^* \approx -1.323$) and handling uncertain stroke halos.
  2. Propose an exact **physics-faithful `2.4->9 µm` to native-`9 µm` PSF / noise / contrast domain-transfer augmentation** (modeling the measured `~0.65`-px Gaussian blur + Poisson/ring noise mismatch without violating `@sean`'s anti-toy-data rule, purely as real-data augmentation on real CT volumes).
  3. Specify the exact **post-warmup checkpointing & weight-space averaging (SWA / multi-snapshot EMA)** protocol that captures `Gowtham`'s `0.839 -> 0.923` weight-averaging gain without premature step-500 selection.

### Challenge 3 — Dual-Use Architecture & Experimental Ablation Matrix (`<= 15 CU` Budget)
- Design a **4-to-5-run falsifiable ablation matrix** on real prize-legal scrolls (training strictly outside reserved top-1/3 Z slices, validating zero-shot on **`PHerc. 0841 w00`**, **`PHerc. 1447 w058/w060`**, **`PHerc. 0814`**, and **`Elai`'s 3D anti-bleed benchmark**) that serves BOTH:
  - **Track A (Jan 10, 2027 — \$150,000 3D Ink Detection Prize):** Plugged into prize-legal crop-local `atlas-mini-h-allowed` surfaces (`incrop-3d-ink` pipeline) with auto-umbilicus + fiber alignment + anti-bleed `SurfaceLock` + `Run 4/5`-style `EB-Dual`/`EB-Phys3` ensemble.
  - **Track B (Jan 31, 2027 — \$20,000 Monthly Progress Prize & Jun 25, 2027 — \$50,000 `PHerc. Paris. 4` Title Prize):** Open-sourced cleanly on `jamiejmann`'s `PHerc. 0841` benchmark & `aligned21` (`ink_9um`) corpus, and applied privately to `PHerc. Paris. 4` candidate title windings.

### Requested Output Format from Co-Scientist
1. Ranked hypothesis tournament with explicit physical/mathematical derivations and failure-mode risk checks (including `fp16`/`bf16` numerical stability and `<= 16 GB` VRAM).
2. Drop-in PyTorch reference implementation (`phase2_operators.py`) for the winning operators (signed air-valley normal truncation, fiber-axis tangent canonicalization, clDice-aware `AMbLS-HN`, PSF-matched real-CT augmentation).
3. Exact 4-to-5-run ablation matrix with quantitative promotion gates on `PHerc. 0841` (ROC-AUC + clDice), `PHerc. 1447` (zero-shot AUC), `PHerc. 0814` (AUPRC), Blank-Papyrus FPR@0.5, and `Elai` 3D `recto_AUC` / `nbr_bleed` / `air_spill`.
