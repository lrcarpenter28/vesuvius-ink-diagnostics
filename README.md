# Vesuvius Control Plane — Leakage-Free Validation, Steerable Radiometry, 3D Anti-Bleed & Autonomous Colab Harness for `ScrollPrize/villa`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Upstream PR](https://img.shields.io/badge/ScrollPrize%2Fvilla-PR%20%232996-green)](https://github.com/ScrollPrize/villa/pull/2996)
[![Dec 2026 HF Mirror](https://img.shields.io/badge/%F0%9F%A4%97%20Dec%202026%20Weights-CC--BY--NC%204.0-yellow)](https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize)
[![Jan 2027 HF Mirror](https://img.shields.io/badge/%F0%9F%A4%97%20Jan%202027%20Phase%202-CC--BY--NC%204.0-blue)](https://huggingface.co/bedraggler/vesuvius-jan2027-progress-prize)

An open-source diagnostic, validation, physics-grounded radiometric-normalization, 3D-crop anti-bleed, and headless Colab Pro+ orchestration toolkit built around [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) for reproducible **Vesuvius Challenge** ink-detection research.

---

## Phase 2 Contributions (January 2027 Monthly Progress Prize Release)

Extending our December 2026 foundation with `patches/05..07`, Phase 2 evaluates five architectural, geometric, and compliance upgrades across **five strictly held-out evaluation suites** (`PHerc. 0841`, `PHerc. 1447`, Track-A `256³` volumetric crops via `atlas-mini-h-allowed`, `Elai`/Hessian $H_{nn}$ 3D Anti-Bleed, and Phase-1C Continuity on unseen `PHerc. 0814`, embargoed intra-scroll segments, 3D Macro-Void, and `282,624 px` Blank Papyrus):

1. **Zero-Retrain $Q_4^{\text{FFT}}$ `FiberAxisCanonicalizer` & Native `ConfiguredModel.patch_size` Fix (`src/vesuvius_lab/phase2_operators.py`, `scripts/colab_eval_phase2.py`):**
   - Bandpass 4-fold Fourier weave-axis canonicalization avoids the 45° spatial 4th-order cross-term sign flip on orthogonal papyrus weaves and boosts pretrained `reader-v3` across **all 3 held-out `PHerc. 0841` units with zero retraining** (`mean ROC-AUC 0.8320 -> 0.8395 [+0.0075]`, **`mean clDice_cv 0.5334 -> 0.6225 [+8.91 pp]`**, `0841_agA +14.53 pp clDice / -4.80 pp FA@80`) with `0.0000` regression on already-aligned `PHerc. 1447`.
   - Fixed scalar `int` `ConfiguredModel.patch_size` resolution in `colab_eval_phase2.py`, restoring `reader-v3`'s native `384×384` window (`0841` `0.8524`, `1447` `0.8161`, Track-A `256³` `0.7700 / 0.8204`) and fixing `@OBCD` spread orientation on `1447_w058` from wrong `FOR` to canonical `REV`.
2. **$C_8$ `SteerableSO2Stem3D` (`InstanceNorm` Hybrid Stem) + `AMbLSClDiceLoss` + `Native9umPSFTransferAug` (`patches/05..07`):**
   - Fixed the polar-harmonic origin singularity ($R_m(0) = 0$ for $m \ge 1$) in `SteerableSO2Stem3D._build_rotated_basis` (`0.6746 -> 6.5e-6` 90° C8 equivariance error) and built a `5.4×`-faster `1× SteerableSO2Stem3D(norm_type="instance", use_checkpoint=True) + 1× Conv3d` hybrid stem, eliminating Wave-1's post-Step-1,000 cross-scroll BN drift (`ema_val_loss 1.0155 -> 0.9172`).
   - Verified across both Wave 1 (`stage2c_step1000_diagnostic.json`) and Wave 2 that cosine-tail checkpoints (`ckpt_002400.pth` / late SWA) outperform early `val_loss` minima by `+0.037..+0.073` cross-scroll AUC.
   - **Statistically significant `PHerc. 1447` gain:** `p2_run3_final2400` reached **`1447_w058 = 0.6334` (`+0.0329` vs `P2-0`, paired 512-px 95% CI `[+0.0063, +0.0553]`)**, `1447` mean **`0.6297` (`+0.0262`)**, and Track-A `PHerc1447` **`3D-AUC = 0.6287` (`+0.0436`)**; complementary ensemble `p2_ens_34_final2400` hit **`0841_w00 = 0.6424` (`clDice 0.3650`, `+8.61 pp`)** and **`1447_w060 = 0.6282` (`+0.0218`)**.
   - **Unseen `PHerc. 0814` & Blank-Papyrus leap:** Unseen `0814` AUROC jumped **`0.5710 -> 0.6859` (`+11.49 pp`)**, AUPRC **`0.4031 -> 0.5147` (`+11.16 pp`)**, 3D Macro-Void AUROC **`0.5752 -> 0.6394` (`+6.42 pp`)**, and Blank-Papyrus `FPR@0.5` dropped **`-99.8%`** (`0.02222 -> 0.000046`).
3. **Decoupled `band_hessian` 3D Anti-Bleed Backprojection (`src/vesuvius_lab/crop3d_adapter.py`):**
   - Benchmarked side-by-side on identical cached `atlas-mini-h-allowed` sheet probabilities, `band_hessian` (`|d - c| <= 2` + peak-normalized recto gate) cuts `elai_air_spill` **43%–53%** (`P2-3`: `0.3309 -> 0.1886`, half of `reader-v3`'s `0.3764`) and `hessian_air_spill` **-66%** (`H_sheet 0.754 -> 0.903`) while retaining **97.5%** of `3D-AUC`.
4. **13-Scroll 3D Ink Prize Compliance Auditor (`src/vesuvius_lab/prize_3d_compliance.py`):**
   - Live S3-verified `floor(2*Z/3)` top-1/3 Z holdout bounds across all 13 Grand Prize 8–9 µm scrolls, `<= 2.5 mm` 3D crop-extent verification, and automated contamination guards blocking `#2946` (`DINOVOL v3 9.6 µm`) and `jeff-sub8` (`445 passed, 8 skipped` upstream Python 3.14 tests).

### Phase 2 (Stage 2B / 2C) Headline 5-Suite Benchmark Table

| Model / Variant | `0841_w00` AUC / `clDice` | `0841` Mean AUC | `1447_w058` AUC (95% CI vs `P2-0`) | `1447` Mean AUC | Track-A `PHerc1447` 3D-AUC / `air_spill` / `H_sheet` | Unseen `PHerc. 0814` AUROC / AUPRC | Blank Papyrus `FPR@0.5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` (`384²` ref) | `0.8899` / `0.7192` | `0.8524` | `0.8585` (`[+0.2132, +0.3047]`) | `0.8161` | `0.7700` / `0.3764` / `0.7523` | n/a | n/a |
| `p2_run0_control` (`swa_recal`) | `0.6281` / `0.2789` | **`0.6620`** | `0.6005` (ref) | `0.6035` | `0.5851` / `0.4933` / `0.7560` | `0.5710` / `0.4031` | `2.22%` |
| `p2_run3_so2_phys3` (`swa_peak`, std / `band_hessian`) | `0.6282` / `0.3297` | `0.6397` | `0.6208` (`[-0.0014, +0.0392]`) | `0.6154` | `0.6174` / `0.3309` / `0.7537` (`0.6007` / **`0.1886`** / **`0.9029`**) | `0.6693` / `0.5134` | `0.139%` |
| **`p2_run3_final2400`** (`ckpt_002400`) | `0.6369` / `0.3332` | `0.6452` | **`0.6334`** (**`[+0.0063, +0.0553]`**) | **`0.6297`** | **`0.6287`** / `0.3658` / `0.7554` | n/a | n/a |
| **`p2_run4_so2_ebdual`** (`best_ema` / `final2400`) | `0.6254` / `0.3272` | `0.6428` | `0.6017` (`[-0.0151, +0.0209]`) | `0.6023` | `0.5648` / `0.3657` / `0.7540` | **`0.6859`** / **`0.5147`** | **`0.0046%`** |
| **`p2_ens_34_final2400`** (`P2-3 + P2-4`) | **`0.6424`** / **`0.3650`** | `0.6535` | `0.6268` (**`[+0.0063, +0.0475]`**) | `0.6275` | `0.6028` / `0.3656` / `0.7547` (`0.5871` / `0.1995` / `0.9024`) | n/a | n/a |

See [reports/phase2_wave1/SUMMARY.md](reports/phase2_wave1/SUMMARY.md), [reports/phase2_wave2/SUMMARY.md](reports/phase2_wave2/SUMMARY.md), and [reports/jan2027_progress_prize_release/SUBMISSION_PACKAGE.md](reports/jan2027_progress_prize_release/SUBMISSION_PACKAGE.md) for full tables, paired bootstrap CIs, and visual comparisons.

---

## Phase 1 Contributions (December 2026 Monthly Progress Prize Release)

1. **Upstream Bugfix PR — Pure-Validation Patch Discovery Leakage & `float32` `TypeError` ([`ScrollPrize/villa#2996`](https://github.com/ScrollPrize/villa/pull/2996)):**
   - Fixed bitwise `~` negation on non-boolean `uint8`/`float32` `validation_mask` arrays in `patch_finding_default.py` and `patch_finding_subtiling.py` (`~np.uint8(1) == 254 != 0`), which caused **100.0% (`2,975 / 2,975`)** of pure-validation patches on `PHerc. 0139 / w016_2025010815` to leak into training patch lists and crashed on `float32` masks.
   - Reduced pure-validation patch leakage from **`100.0% -> 0.0%`**, verified across **`441+` upstream `vesuvius/tests/ink_detection` tests**, and recommended for merge by `villa-review` (`patches/01_fix_patch_finding_boolean_mask.patch`).

2. **$O(N)$ Connected-Component Spatial Embargo Splitter & 3D Macroscopic Void Evaluation Harness:**
   - `src/vesuvius_lab/embargo.py`: Deterministic, $O(N)$ region-level validation mask generator enforcing a **`>= 256 px` scale-0 spatial embargo dead-zone** (zero split ink components, `0.00%` CT voxel leakage across overlapping sliding windows) plus automatic discovery of verified ink-free **hard-negative blank-papyrus blocks**.
   - `scripts/colab_eval_p1c.py`: Four-regime evaluator measuring (a) unseen whole-scroll transfer (`PHerc. 0814`), (b) embargoed intra-scroll performance, (c) blank-papyrus hard-negative FPR@0.5 / FPR@0.25 / ECE, and (d) true through-thickness 3D macroscopic crack/void regions (`17`-slice Z-mean `<= 0.65 * tau_otsu` over `128×128` neighborhoods, replacing noisy single-slice 2D Otsu checks).

3. **Physically Scale-Matched Isotropic (`7.91–9.60 µm`) Multi-Scroll Harvester & 2-Minute Colab Python 3.14 Wheel Bootstrap:**
   - `scripts/colab_stage_isotropic_8um.py`: Aligns multi-scroll CT segments to isotropic physical voxel pitch (`PHerc. Paris. 4 / w00` Level-0 dense `4096×4096` ROI at `7.91 µm`, `PHerc. 0139 / w016 & w029` Level-2 at `9.60 µm`, unseen `PHerc. 0814` Level-2 at `8.00 µm`) in `~1.12 GB` with zero HTTP `429`s.
   - `scripts/colab_bootstrap_villa.sh` & `tools/colab_api.py`: Zero-GCP, detached Google Colab Pro+ CLI orchestrator with `--wheel-cache-repo` support that drops Python 3.14 C++/CUDA bootstrap (`volume-cartographer`, `vc-object-store`, `vc-reader`) from **~3.5 hours to ~2 minutes** while enforcing watchdog timeouts, `HF_TOKEN` isolation, and guaranteed session teardown.

4. **Physics-Grounded Cross-Scroll Radiometry, `SurfaceLock-Attn-Z` / `LogSumExp-Z` Depth Pooling & `AMbLS-HN` Hard-Negative Loss:**
   - `src/vesuvius_lab/coscientist_operators.py` & `patches/03_feat_coscientist_wave2_stack.patch` + `patches/04_feat_wave3_warmup_lse_regularization.patch`:
     - **`scroll_anchored`**, **`EB-Dual` (`C=2`: `[X_global, VM-EB-NC]`)**, and **`EB-Phys3` (`C=3`: adding Paganin $-\partial^2/\partial z^2$ normal curvature)** radiometric normalization anchored on coarse Otsu air/papyrus statistics (`ScrollAnchorStats`).
     - **`AMbLSHardNegAndDiceLoss`**: Replaces symmetric `0.5` BCE label smoothing (which caps negative logits at $z^* = -\ln 3 \approx -1.099$ and causes late-training FPR doubling) with asymmetric `0.00 / 0.95` smoothing, a quadratic hard-negative margin barrier ($z \le -2.0$ outside a 2-px stroke halo) with optional training-only linear warmup (`hn_warmup_steps`), MbLS logit cap ($|z| \le 5.0$), and ink-gated Soft Dice.
     - **`SurfaceLockAttnZPool` & `surface_lock_lse`**: Shared-depth gated attention with `5×5` lateral logit smoothing, centered Gaussian depth prior, null-void sink, and lean `16`-channel `[SurfaceLock-Attn-Z, LogSumExp-Z]` fusion + `Dropout2d`.

### Phase 1 Multi-Scroll Isotropic (`7.91–9.60 µm`) Ablation Summary

*All runs trained for `3,000` iterations (`seed=42`, `patch_size=[17, 128, 128]`, `batch_size=16`, `fp16`) on embargoed `PHerc. Paris. 4 (w00 L0)` + `PHerc. 0139 (w016, w029 L2)` with zero-shot validation on unseen `PHerc. 0814 (L2)`.*

| Run | Stack Summary | Unseen `PHerc. 0814` AUPRC (`Best` / `Final`) | Embargoed Intra-Scroll AUPRC (`Best` / `Final`) | `PHercParis4 w00` L0 AUPRC (`Final`) | Blank Papyrus Hard-Neg (`282k px`) FPR@0.5 (`Best -> Final`) | 3D Macro-Void AUPRC (`Best` / `Final`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Run 0** | `robust_mad` (`C=1`), default stem, `Smooth 0.5` | `0.3152` / `0.3179` | `0.6270` / `0.6480` | `0.6803` | `97.28% -> 81.19%` | `0.4608` / `0.4969` |
| **Run 1** | `scroll_anchored` (`C=1`), `AMbLS-HN`, `coscientist_sync` | `0.3491` / `0.3413` | `0.7471` / `0.7346` | `0.7822` | `11.44% -> 8.62%` | `0.5139` / `0.4951` |
| **Run 2** | `EB-Dual` (`C=2`), default `max_z` stem, `AMbLS-HN` (no warmup) | `0.3252` / `0.3220` | `0.6160` / `0.6197` | `0.6688` | `0.00%* -> 0.00%*` *(saddle)* | `0.4262` / `0.4275` |
| **Run 3** | `EB-Dual` (`C=2`), `SurfaceLock-Attn-Z`, `AMbLS-HN` | `0.2837` / `0.2895` | `0.6810` / `0.7262` | `0.7827` | `0.11% -> 4.01%` | `0.5274` / `0.4655` |
| **Run 4** | `EB-Dual` (`C=2`), `surface_lock_lse` + `Dropout2d`, `AMbLS-HN` (`600`-step warmup), `AdamW` + `EMA` | `0.3431` / **`0.3565`** | `0.6624` / **`0.7875`** | **`0.8049`** | `5.17% -> 5.00%` | **`0.5401`** / **`0.5554`** |
| **Run 5** | `EB-Phys3` (`C=3`), `surface_lock_lse` + `Dropout2d`, `AMbLS-HN` (`600`-step warmup), `AdamW` + `EMA` | `0.2830` / `0.3501` | `0.6787` / `0.7772` | `0.7925` | `2.68% -> 5.12%` | `0.4846` / `0.5531` |

See [reports/phase1c_wave3/SUMMARY.md](reports/phase1c_wave3/SUMMARY.md), [reports/phase1c_wave2/SUMMARY.md](reports/phase1c_wave2/SUMMARY.md), and [reports/dec2026_progress_prize_release/SUBMISSION_PACKAGE.md](reports/dec2026_progress_prize_release/SUBMISSION_PACKAGE.md) for full per-segment metrics and the 8-column visual comparison figure.

---

## Quickstart & Reproduction

### 1. Local Control-Plane Setup (`uv`, Python 3.12)
```bash
uv sync
uv run pytest -v
```
This runs all unit tests, embargo leakage proofs, 13-scroll 3D Ink Prize compliance audits, C8 steerable equivariance & $Q_4^{\text{FFT}}$ weave tests, `band_hessian` anti-bleed tests, live anonymous S3 OME-Zarr v3 streaming checks, and local CUDA `fp16` smoke tests.

### 2. Audit 3D Ink Detection Prize Compliance (`floor(2*Z/3)` & `<= 2.5 mm`)
```python
from vesuvius_lab.prize_3d_compliance import (
    audit_3d_crop_size,
    audit_training_region,
    audit_checkpoint_and_manifest_provenance,
)

assert audit_training_region("PHerc1447", z_min=0, z_max=15000).compliant
assert audit_3d_crop_size((256, 256, 256), voxel_size_um=9.362).compliant
assert all(
    f.compliant
    for f in audit_checkpoint_and_manifest_provenance(["atlas-mini-h-allowed", "reader-v3"], [])
)
```

### 3. Generate a Zero-Leakage Embargoed Split
```python
from vesuvius_lab.embargo import generate_embargoed_split

result = generate_embargoed_split(
    supervision_mask,
    inklabels_mask,
    patch_yx=(128, 128),
    embargo_px=256,
    target_val_ink_fraction=0.20,
    hardneg_min_side=256,
    seed=42,
)
assert result["metrics"]["post_embargo_leakage_audit"]["val_ct_voxel_leak_fraction"] == 0.0
assert result["metrics"]["split_ink_components"] == 0
```

### 4. Reproduce Phase 2 & Selective HF Mirroring (Headless, Zero GCP)
```bash
# One-time browser OAuth2 login + Hugging Face auth
uv run python tools/colab_api.py login
uv run hf auth login

# Dry-run selective server-side public HF mirror (keeps working repo strictly private)
uv run python scripts/mirror_progress_prize_hf.py --release jan2027 --dry-run

# Poll every 5-8 min via `poll` (resets Colab's ~20-min Jupyter idle timer) & tear down explicitly
uv run python tools/colab_api.py poll --session p2-wave2-eval --tail 35
uv run python tools/colab_api.py teardown --session p2-wave2-eval
```

---

## Repository Layout
```text
├── configs/                                  # Reproducible Phase 1 (Runs 0-5) & Phase 2 (P2-0..P2-4) JSON configs
├── patches/                                  # Clean git format-patch series targeting ScrollPrize/villa@f182f60bd
│   ├── 01_fix_patch_finding_boolean_mask.patch       # Live PR ScrollPrize/villa#2996
│   ├── 02_feat_scroll_anchored_normalization.patch   # Phase 1B global scroll-anchored baseline
│   ├── 03_feat_coscientist_wave2_stack.patch         # EB-Dual/Phys3, SurfaceLock-Attn-Z, AMbLS-HN
│   ├── 04_feat_wave3_warmup_lse_regularization.patch # AMbLS-HN warmup, lean SurfaceLock-LSE + Dropout2d
│   ├── 05_feat_phase2_warmup_gate_swa_zflip.patch    # Post-warmup checkpoint gate, SWA, Z-flip control
│   ├── 06_feat_phase2_coscientist_antibleed_so2_cldice.patch  # AntiBleed, SteerableSO2, AMbLSClDice, PSF aug
│   └── 07_feat_phase2_stage2c_so2_inorm_hybrid_aug.patch      # Polar-origin fix, InstanceNorm hybrid stem
├── reports/                                  # Complete manifests, JSON eval logs, visual figures & submission packages
├── scripts/                                  # Harvesters, 5-suite evaluator, HF mirror, wheel bootstrap & Colab runners
├── src/vesuvius_lab/                         # Embargo splitter, radiometry, Phase-1/2 operators, 3D adapter & compliance
├── tests/                                    # 42+ automated regression, leakage, compliance, mirror, S3 & CUDA tests
└── tools/colab_api.py                        # Detached Colab Pro+ CLI controller
```

## Attribution & License
- Author: **Aaron Thomas Carpenter** (with mathematical/physical operator hypotheses commissioned via Google Labs Co-Scientist Science Workbench, verified/fixed and vendored with provenance in `src/vesuvius_lab/coscientist_operators.py` and `src/vesuvius_lab/phase2_operators.py`).
- Upstream codebase: [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (MIT).
- Code license: **MIT** ([LICENSE](LICENSE)). Derived weights & evaluation artifacts: **CC-BY-NC 4.0** ([bedraggler/vesuvius-dec2026-progress-prize](https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize) | [bedraggler/vesuvius-jan2027-progress-prize](https://huggingface.co/bedraggler/vesuvius-jan2027-progress-prize)).
