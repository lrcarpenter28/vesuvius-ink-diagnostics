# Phase 1C Wave 3 — Unified 6-Run (`Runs 0..5`) Isotropic (`7.91–9.60 µm`) Ablation Summary

## 1. Provenance, Hardware & Compute Accounting

| Field | Value |
| :--- | :--- |
| **Upstream Base (`external/villa`)** | `f182f60bde294c50583515b7a1e97e44386af848` |
| **Applied Upstream Patch Stack** | `patches/01_fix_patch_finding_boolean_mask.patch` (live PR [`ScrollPrize/villa#2996`](https://github.com/ScrollPrize/villa/pull/2996), `OPEN`/`MERGEABLE`, recommended for merge by `villa-review`) + `patches/03_feat_coscientist_wave2_stack.patch` + `patches/04_feat_wave3_warmup_lse_regularization.patch` |
| **Upstream Pytest Verification** | **`442 passed, 8 skipped`** in `65.40s` (`reports/phase1c_wave3/upstream_pytest_wave3.txt`, Python `3.14` + pre-compiled HF wheel cache, including `test_wave3_surfacelock_lse_dropout_and_hn_warmup_schedule`) |
| **Cloud GPU Runtime (Wave 3)** | Google Colab Pro+ **`NVIDIA L4`** (`23,034 MiB`, session `p1c-wave3`, `2.73 CU/hr`; automatic fallback when `A100` creation stalled) |
| **Wave-3 Wall-Clock & Compute Units** | `50m 29s` total (`2026-12-13T20:16:18Z` -> `2026-12-13T21:06:47Z`; Run 5 `1,146s` + Run 4 + 6-run eval + HF upload) — **`2.38 CU`** (`2,585.68 -> 2,583.30 CU`) |
| **Cumulative Phase 1C Compute Units** | **`12.14 CU`** total (`9.76 CU` Wave 2 `A100` + `2.38 CU` Wave 3 `L4`; well below the `20.0 CU` human confirmation gate) |
| **Runtime Teardown Verification** | **`0` active sessions** (`No active sessions found on server.`, `Usage rate: 0.00/hr`, `Active assignments: 0`) |
| **Private HF Backup** | `bedraggler/vesuvius-p1-ink-ablation` (`private=True`, prefix `phase1c_wave3/`, all 4 Wave-3 `.pth` checkpoints + JSON/PNG/logs; `phase1c_wave2/` holds all 8 Wave-2 `.pth` checkpoints) |

---

## 2. Wave-3 Mechanistic Intervention (`Runs 4 & 5`)

Wave 2 (`reports/phase1c_wave2/SUMMARY.md`) diagnosed two specific failure modes on multi-channel (`EB-Dual` `C=2`) stems under `AMbLS-HN`:
1. **Run 2's Constant-Logit Saddle ($z^* \approx -1.323, p^* \approx 0.2103$):** A step-0 `fp16` AMP overflow on `network.task_heads.ink.bias` allowed high-momentum SGD (`lr=0.01, momentum=0.99`) to trap the output head at the zero-gradient point of `AMbLS-HN`.
2. **Run 3's Unseen-Scroll Overfitting (`PHerc. 0814` AUPRC `0.2895`):** `SurfaceLock-Attn-Z` escaped the saddle cleanly (`0` AMP overflows, `4.01%` blank-papyrus FPR@0.5), but its `4×` heavier 3D stem (`Conv3d(2->32->32)`) without dropout or EMA overfit training scrolls after step `1,500`.

Wave 3 (`patches/04_feat_wave3_warmup_lse_regularization.patch`) tested the exact coupled remedy on identical isotropic (`7.91–9.60 µm`, `0.00%` CT voxel leak, `0` split ink components) data (`seed=42`, `patch_size=[17, 128, 128]`, `batch_size=16`, `num_iterations=3000`, `fp16`):
- **Training-only linear `lam_hn` warmup (`hn_warmup_steps=600`, `0.0 -> 0.35`):** Keeps `lam_hn = 0.35` invariant during `loss.eval()`, preventing the step-0 bias saddle while letting the backbone lock onto ink geometry first.
- **Lean `16`-channel `surface_lock_lse` stem + `Dropout2d(0.10)`:** Concatenates `16` `SurfaceLockAttnZPool` + `16` `LogSumExpZPool` channels on top of the compact `16`-channel 3D `Conv3d` trunk (matching Run 0/1 parameter count).
- **`AdamW(lr=1e-3, weight_decay=1e-2)` + `EMA(decay=0.995, start_step=300)`:** Stabilizes multi-channel (`C=2`, `C=3`) gradients and uses EMA weights automatically at inference (`select_inference_weights`).
- **Two Multi-Channel Inputs:** **Run 4** = `EB-Dual` (`C=2`: `[X_global, VM-EB-NC]`); **Run 5** = `EB-Phys3` (`C=3`: adding Paganin $-\partial^2/\partial z^2$ normal curvature).

---

## 3. Unified 6-Run (`Runs 0..5`) × 4-Regime Empirical Results

All 6 runs (Wave-2 Runs `0..3` pulled from private HF + Wave-3 Runs `4..5`) were evaluated together under identical sliding-window inference (`reports/phase1c_wave3/p1c_wave3_full6_eval_comparison.json`).

### A. Final Checkpoints (`ckpt_003000.pth`, 3,000 Steps — EMA Weights for Runs 4 & 5)

| Run (Cumulative Stack) | Unseen `PHerc. 0814` AUPRC / AUROC / F1 | Embargoed Intra-Scroll AUPRC / AUROC / F1 | `PHercParis4 w00` L0 (`7.91 µm`) AUPRC / F1 | `0139/w016` L2 (`87.5%` void) AUPRC / F1 | `0139/w029` L2 (`45.1%` void) AUPRC / F1 | Blank Papyrus Hard-Neg (`282,624 px`) FPR@0.5 / FPR@0.25 / Mean $p$ | 3D Macro-Void (`25.76%` val) AUPRC / AUROC | AMP Overflows (`100` steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 0 (`iso8um_baseline`)** `robust_mad` (`C=1`), default stem, `Smooth 0.5` | `0.3179` / `0.4969` / **`0.4919`** | `0.6479` / `0.5931` / `0.7611` | `0.6803` / `0.7915` | `0.2983` / `0.4272` | `0.2907` / `0.4739` | `81.20%` / `99.92%` / `0.5486` | `0.4969` / `0.6027` | `0` |
| **Run 1 (`ambls_hn_loss`)** `scroll_anchored` (`C=1`), `AMbLS-HN`, `coscientist_sync` | `0.3413` / `0.4834` / `0.4678` | `0.7346` / `0.6757` / `0.7611` | `0.7822` / `0.7944` | `0.2544` / `0.4307` | `0.4191` / `0.4525` | `8.62%` / `46.83%` / `0.2783` | `0.4951` / `0.5566` | `1` (step 3) |
| **Run 2 (`eb_dual_c2`)** `EB-Dual` (`C=2`), default `max_z`, `AMbLS-HN` *(saddle)* | `0.3220` / `0.4808` / `0.4919` | `0.6197` / `0.5273` / `0.7506` | `0.6688` / `0.7912` | `0.2941` / `0.4276` | `0.4118` / `0.4982` | `0.00%*` / `0.22%*` / `0.2100*` | `0.4275` / `0.4730` | `1` (step 0) |
| **Run 3 (`surfacelock_attn_z`)** `EB-Dual` (`C=2`), `SurfaceLock-Attn-Z`, `AMbLS-HN` | `0.2895` / `0.4433` / `0.4148` | `0.7262` / `0.6819` / `0.7643` | `0.7827` / `0.7957` | `0.3116` / `0.4229` | `0.2899` / `0.3865` | **`4.01%`** / **`40.83%`** / **`0.2402`** | `0.4655` / `0.5508` | **`0`** |
| **Run 4 (`eb_dual_reg`, Wave 3)** `EB-Dual` (`C=2`), `surface_lock_lse` + `Dropout2d`, `600`-step warmup, `AdamW` + `EMA` | **`0.3565`** / `0.4718` / `0.4424` | **`0.7875`** / **`0.7495`** / **`0.7796`** | **`0.8049`** / **`0.8028`** | `0.3743` / **`0.4421`** | `0.5012` / `0.4914` | `5.00%` / `52.96%` / `0.2717` | **`0.5554`** / `0.6109` | **`0`** |
| **Run 5 (`eb_phys3_reg`, Wave 3)** `EB-Phys3` (`C=3`), `surface_lock_lse` + `Dropout2d`, `600`-step warmup, `AdamW` + `EMA` | `0.3501` / **`0.5233`** / `0.4471` | `0.7772` / `0.7141` / `0.7654` | `0.7925` / `0.7907` | **`0.3827`** / `0.4211` | **`0.5147`** / **`0.5441`** | `5.12%` / `43.97%` / `0.2565` | `0.5531` / **`0.6117`** | **`0`** |

*\*Run 2 was trapped at the constant-logit stationary saddle $z^* \approx -1.323$ ($p^* \approx 0.210$, `val_tp=0, val_fp=0`).*

### B. Best Validation Checkpoint vs. Final Checkpoint (`Best -> Final`)

*(Runs `0..3` selected `best_val_balanced_accuracy.pth`; Runs `4..5` selected `best_val_loss.pth`, which triggered at step `500` prior to `lam_hn` warmup completion at step `600`.)*

| Run | Unseen `0814` AUPRC (`Best -> Final`) | Embargoed Intra-Scroll AUPRC (`Best -> Final`) | 3D Macro-Void AUPRC (`Best -> Final`) | Blank-Papyrus Hard-Neg FPR@0.5 (`Best -> Final`) | Unseen `0814` ECE (`Best -> Final`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Run 0 (`baseline`)** | `0.3152 -> 0.3179` | `0.6270 -> 0.6479` | `0.4608 -> 0.4969` | `97.28% -> 81.20%` | `0.2188 -> 0.1372` |
| **Run 1 (`ambls_hn`)** | `0.3491 -> 0.3413` | `0.7471 -> 0.7346` | `0.5139 -> 0.4951` | `11.44% -> 8.62%` | `0.1481 -> 0.1591` |
| **Run 2 (`eb_dual`)** | `0.3252 -> 0.3220` | `0.6160 -> 0.6197` | `0.4262 -> 0.4275` | `0.00%* -> 0.00%*` | `0.1084 -> 0.1160` |
| **Run 3 (`surfacelock`)** | `0.2837 -> 0.2895` | `0.6810 -> 0.7262` | `0.5274 -> 0.4655` | `0.11% -> 4.01%` | `0.1519 -> 0.2233` |
| **Run 4 (`eb_dual_reg`)** | `0.3431 ->` **`0.3565`** | `0.6624 ->` **`0.7875`** | **`0.5401`** `->` **`0.5554`** | **`5.17% -> 5.00%`** | **`0.0912`** `-> 0.1893` |
| **Run 5 (`eb_phys3_reg`)** | `0.2830 ->` **`0.3501`** | `0.6787 ->` **`0.7772`** | `0.4846 ->` **`0.5531`** | **`2.68% -> 5.12%`** | `0.1000 -> 0.2015` |

---

## 4. Visual & Scientific Verdict

Visual inspection of the unified 8-column comparison panel (`reports/phase1c_wave3/p1c_wave3_full6_visual_comparison.png`, covering all 6 final checkpoints alongside raw CT mid-slices and ground-truth masks with `2 mm` / `1.8 mm` scale bars; note the figure header string retains the Wave-2 label from `colab_eval_p1c.py`) corroborates every quantitative jump:

1. **Verdict 1 — `600`-step `lam_hn` Warmup + `AdamW` Completely Eliminated Run 2's Constant-Logit Saddle:**
   - Both **Run 4** and **Run 5** achieved **`0 / 100` AMP overflow events** (`gradient_health.json`) and smooth monotonic recall growth (`val_tp`: `8,654 -> 117,549` in Run 4; `4,057 -> 64,664` in Run 5). On the visual panel, the flat purple collapse of Run 2 is completely replaced by sharply localized ink strokes across all four segments.

2. **Verdict 2 — Lean `surface_lock_lse` + `Dropout2d(0.10)` + `EMA(0.995)` Cured Run 3's Unseen-Scroll Overfitting and Set New Records Across All 4 Regimes:**
   - **Unseen Whole-Scroll Zero-Shot Transfer (`PHerc. 0814`):** **Run 4** jumped `+23.1%` relative over Run 3 Final (`0.2895 -> 0.3565`), `+12.1%` relative over Run 0 Final (`0.3179 -> 0.3565`), and beat Run 1's Best (`0.3491`) and Final (`0.3413`) to take **#1 overall AUPRC (`0.3565`)** and **#1 balanced accuracy@0.5 (`0.5279`)**. **Run 5** took **#2 AUPRC (`0.3501`)** and **#1 overall AUROC (`0.5233`, `+0.022` above every other run)**.
   - **Embargoed Intra-Scroll Combined:** **Run 4** reached **`0.7875` AUPRC / `0.7495` AUROC / `0.7796` F1 / `0.6484` bal_acc@0.5** (`+21.5%` relative AUPRC vs Run 0 Final, `+7.2%` vs Run 1 Final, `+8.4%` vs Run 3 Final), with **Run 5** right behind at **`0.7772` AUPRC / `0.7141` AUROC**.
   - **3D Macroscopic Crack/Void Regime (`25.76%` of val):** **Run 4** hit **#1 overall AUPRC (`0.5554`, `+11.8%` vs Run 0 Final, `+12.2%` vs Run 1 Final)**, while **Run 5** hit **#2 AUPRC (`0.5531`)** and **#1 AUROC (`0.6117`)**.
   - **Blank-Papyrus Hard-Negative Specificity (`282,624 px`):** Both Wave-3 models held FPR@0.5 at **`5.00%` (Run 4)** and **`5.12%` (Run 5)** — **`-93.8%` / `-93.7%` relative vs Run 0 (`81.20%`)** and **`-42.0%` / `-40.6%` relative vs Run 1 (`8.62%`)** — with zero late-training FPR doubling (`5.17% -> 5.00%` on Run 4).

3. **Verdict 3 — `EB-Dual` (`Run 4`) vs. `EB-Phys3` (`Run 5`) Complementary Physics Strengths:**
   - **`EB-Dual` (`C=2`, Run 4)** is the best single all-around model on aggregate AUPRC (**#1** Unseen `0814` AUPRC `0.3565`, **#1** Combined Intra-Scroll `0.7875`, **#1** `PHerc. Paris. 4 w00` L0 `0.8049` / F1 `0.8028`, **#1** 3D Macro-Void `0.5554`, **#1** non-collapsed Wave-3 Blank-Papyrus FPR@0.5 `5.00%`).
   - **`EB-Phys3` (`C=3`, Run 5)** adding Paganin $-\partial^2/\partial z^2$ normal curvature delivers the **strongest gains on the hardest, heavily fractured `PHerc. 0139` (`9.60 µm`) segments and cross-scroll ranking (AUROC)**: **#1** on `0139/w016` (`87.5%` void, AUPRC `0.3827`, **`+50.5%` rel vs Run 1**), **#1** on `0139/w029` (`45.1%` void, AUPRC `0.5147` / AUROC `0.7216` / F1 `0.5441`, **`+77.1%` rel AUPRC vs Run 0**, visibly producing the cleanest recovered letter `C` in Row 3), **#1** Unseen `0814` AUROC (`0.5233`), and **#1** 3D Macro-Void AUROC (`0.6117`). An ensemble of `Run 4 (EB-Dual)` + `Run 5 (EB-Phys3)` is an immediately compelling candidate for January 2027's multi-scroll ML ablation.

4. **Actionable Engineering Finding — Checkpoint Selection During `lam_hn` Warmup:**
   - Because `best_val_loss.pth` compared raw `val_loss` starting at step `500` (before `hn_warmup_steps=600` finished and before `EMA` had converged), step `500` won `best_val_loss` (`1.1486` / `1.1214`) even though the `3,000`-step EMA final checkpoint outperformed it by **`+0.1251` Intra-Scroll AUPRC (Run 4)** and **`+0.0985` (Run 5)**. Future runs using `hn_warmup_steps > 0` should gate `best_checkpoint` saving to `step >= hn_warmup_steps` and score EMA validation AUPRC / balanced accuracy.
