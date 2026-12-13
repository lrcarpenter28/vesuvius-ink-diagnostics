# Vesuvius Control Plane — Leakage-Free Validation, Isotropic Radiometry & Autonomous Colab Harness for `ScrollPrize/villa`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Upstream PR](https://img.shields.io/badge/ScrollPrize%2Fvilla-PR%20%232996-green)](https://github.com/ScrollPrize/villa/pull/2996)
[![HF Weights & Abstract](https://img.shields.io/badge/%F0%9F%A4%97%20Weights%20%26%20Abstract-CC--BY--NC%204.0-yellow)](https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize)

An open-source diagnostic, validation, radiometric-normalization, and headless Colab Pro+ orchestration toolkit built around [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) for reproducible **Vesuvius Challenge** ink-detection research.

---

## Key Contributions (December 2026 Monthly Progress Prize Release)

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

---

## Multi-Scroll Isotropic (`7.91–9.60 µm`) Ablation Summary

*All runs trained for `3,000` iterations (`seed=42`, `patch_size=[17, 128, 128]`, `batch_size=16`, `fp16`) on embargoed `PHerc. Paris. 4 (w00 L0)` + `PHerc. 0139 (w016, w029 L2)` with zero-shot validation on unseen `PHerc. 0814 (L2)`.*

| Run | Stack Summary | Unseen `PHerc. 0814` AUPRC (`Best` / `Final`) | Embargoed Intra-Scroll AUPRC (`Best` / `Final`) | `PHercParis4 w00` L0 AUPRC (`Final`) | Blank Papyrus Hard-Neg (`282k px`) FPR@0.5 (`Best -> Final`) | 3D Macro-Void AUPRC (`Best` / `Final`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Run 0** | `robust_mad` (`C=1`), default stem, `Smooth 0.5` | `0.3152` / `0.3179` | `0.6270` / `0.6480` | `0.6803` | `97.28% -> 81.19%` | `0.4608` / `0.4969` |
| **Run 1** | `scroll_anchored` (`C=1`), `AMbLS-HN`, `coscientist_sync` | `0.3491` / `0.3413` | `0.7471` / `0.7346` | `0.7822` | `11.44% -> 8.62%` | `0.5139` / `0.4951` |
| **Run 2** | `EB-Dual` (`C=2`), default `max_z` stem, `AMbLS-HN` (no warmup) | `0.3252` / `0.3220` | `0.6160` / `0.6197` | `0.6688` | `0.00%* -> 0.00%*` *(saddle)* | `0.4262` / `0.4275` |
| **Run 3** | `EB-Dual` (`C=2`), `SurfaceLock-Attn-Z`, `AMbLS-HN` | `0.2837` / `0.2895` | `0.6810` / `0.7262` | `0.7827` | `0.11% -> 4.01%` | `0.5274` / `0.4655` |
| **Run 4** | `EB-Dual` (`C=2`), `surface_lock_lse` + `Dropout2d`, `AMbLS-HN` (`600`-step warmup), `AdamW` + `EMA` | `0.3431` / **`0.3565`** | `0.6624` / **`0.7875`** | **`0.8049`** | `5.17% -> 5.00%` | **`0.5401`** / **`0.5554`** |
| **Run 5** | `EB-Phys3` (`C=3`), `surface_lock_lse` + `Dropout2d`, `AMbLS-HN` (`600`-step warmup), `AdamW` + `EMA` | `0.2830` / `0.3501` | `0.6787` / `0.7772` | `0.7925` | `2.68% -> 5.12%` | `0.4846` / `0.5531` |

See [reports/phase1c_wave3/SUMMARY.md](reports/phase1c_wave3/SUMMARY.md), [reports/phase1c_wave2/SUMMARY.md](reports/phase1c_wave2/SUMMARY.md), and [reports/dec2026_progress_prize_release/SUBMISSION_PACKAGE.md](reports/dec2026_progress_prize_release/SUBMISSION_PACKAGE.md) for full per-segment metrics (`0139/w016` `0.3827`, `0139/w029` `0.5147` on Run 5), analytical diagnostics, and the 8-column visual comparison figure.

---

## Quickstart & Reproduction

### 1. Local Control-Plane Setup (`uv`, Python 3.12)
```bash
uv sync
uv run pytest -v
```
This runs all unit tests, embargo leakage proofs, radiometric invariance checks, live anonymous S3 OME-Zarr v3 streaming checks, and local CUDA `fp16` operator smoke tests.

### 2. Generate a Zero-Leakage Embargoed Split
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

### 3. Reproduce the Multi-Scroll Colab Ablation (Headless, Zero GCP)
```bash
# One-time browser OAuth2 login + Hugging Face auth
uv run python tools/colab_api.py login
uv run hf auth login

# Launch detached training & 4-regime evaluation with fast pre-compiled Python 3.14 wheels
uv run python tools/colab_api.py launch \
  --session p1c-wave3 \
  --gpu A100 \
  --max-minutes 120 \
  --bootstrap-villa \
  --wheel-cache-repo <your-hf-wheel-cache-repo> \
  --hf-repo <your-hf-artifact-repo> \
  --pass-hf-token \
  --upload colab-work/p1c_wave3_bundle.tar.gz:/content/p1c_wave3_bundle.tar.gz \
  --script scripts/colab_run_p1c_wave3.sh

# Poll & tear down cleanly on completion
uv run python tools/colab_api.py poll --session p1c-wave3
uv run python tools/colab_api.py teardown --session p1c-wave3
```

---

## Repository Layout
```text
├── configs/                                  # Reproducible Phase 1B, Wave 2 (Runs 0-3) & Wave 3 (Runs 4-5) JSON configs
├── patches/                                  # Clean git format-patch series targeting ScrollPrize/villa@f182f60bd
│   ├── 01_fix_patch_finding_boolean_mask.patch       # Live PR ScrollPrize/villa#2996
│   ├── 02_feat_scroll_anchored_normalization.patch   # Phase 1B global scroll-anchored baseline
│   ├── 03_feat_coscientist_wave2_stack.patch         # EB-Dual/Phys3, SurfaceLock-Attn-Z, AMbLS-HN
│   └── 04_feat_wave3_warmup_lse_regularization.patch # AMbLS-HN warmup, lean SurfaceLock-LSE + Dropout2d
├── reports/                                  # Complete manifests, JSON eval logs, visual figures & summaries
├── scripts/                                  # Isotropic harvester, 4-regime evaluator, wheel bootstrap & Colab runners
├── src/vesuvius_lab/                         # Embargo splitter, radiometry & vendored Co-Scientist operators
├── tests/                                    # 25+ automated regression, leakage, S3 streaming & CUDA tests
└── tools/colab_api.py                        # Detached Colab Pro+ CLI controller
```

## Attribution & License
- Author: **Aaron Thomas Carpenter** (with mathematical/physical operator designs commissioned via Google Labs Co-Scientist Science Workbench, vendored with provenance in `src/vesuvius_lab/coscientist_operators.py`).
- Upstream codebase: [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (MIT).
- Code license: **MIT** ([LICENSE](LICENSE)). Derived weights & evaluation artifacts: **CC-BY-NC 4.0** ([bedraggler/vesuvius-dec2026-progress-prize](https://huggingface.co/bedraggler/vesuvius-dec2026-progress-prize)).
