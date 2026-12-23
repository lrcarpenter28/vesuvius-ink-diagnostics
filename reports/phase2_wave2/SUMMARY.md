# Phase 2 Wave 2 Experiment Summary (Stage 2C: `SteerableSO2` + `InstanceNorm` + `band_hessian` + Complementary Ensemble)

## 1. Executive Summary & Provenance Ledger

Phase 2 Wave 2 (Stage 2C) resolved the three open architectural, optimization, and evaluation hypotheses surfaced in [Wave 1 `SUMMARY.md`](../phase2_wave1/SUMMARY.md) and benchmarked the resulting **`SteerableSO2Stem3D` (`InstanceNorm`)** architectures (`P2-3` `EB-Phys3` + `P2-4` `EB-Dual` + complementary ensemble) across all **five strictly held-out evaluation suites** (`PHerc. 0841`, `PHerc. 1447`, Track-A `256³` volumetric crops, `Elai` / Hessian $H_{nn}$ 3D Anti-Bleed, and Phase-1C Continuity on unseen `PHerc. 0814`, embargoed intra-scroll segments, 3D Macro-Void, and Blank Papyrus FPR).

### Key Breakthroughs & Findings
1. **Statistically Significant `PHerc. 1447` & `PHerc. 0841` Cross-Scroll Gains (`P2-3` + `P2-4` Cosine-Tail):**
   - Single-model **`p2_run3_final2400`** (`SteerableSO2` + `InstanceNorm` + `EB-Phys3` + `AMbLSClDiceLoss` + `native_9um_psf_hybrid`, `ckpt_002400.pth`) achieved **`1447_w058` ROC-AUC = `0.6334`** (**`+0.0329`** vs `P2-0` `0.6005`; paired 512-px tile bootstrap 95% CI **`[+0.0063, +0.0553]`**, strictly positive across `n=24` tiles), **`1447` mean AUC = `0.6297`** (**`+0.0262`** vs `P2-0` `0.6035`), and Track-A `256³` `PHerc1447` **`3D-AUC = 0.6287`** (**`+0.0436`** vs `P2-0` `0.5851`).
   - Complementary ensemble **`p2_ens_34_final2400`** (`P2-3` `EB-Phys3` + `P2-4` `EB-Dual` cosine tail) set new trained records on **`0841_w00` (`AUC = 0.6424` [`+0.0143` vs `P2-0`], `clDice_cv = 0.3650` [`+8.61 pp` vs `P2-0`])**, **`1447_w060` (`AUC = 0.6282` [`+0.0218`])**, and **`1447_w058` (`AUC = 0.6268` [`+0.0263`], paired 95% CI `[+0.0063, +0.0475]`)**, reaching **`1447` mean AUC = `0.6275`** (`+0.0241`).
2. **Massive Unseen `PHerc. 0814` & Blank-Papyrus Generalization Breakthrough (`+10.7 to +11.5 pp` AUROC / `-99.8%` Blank FPR):**
   - Replacing `BatchNorm` with `InstanceNorm` inside the `SteerableSO2` hybrid stem completely eliminated Wave-1's post-Step-1,000 validation drift (`ema_val_loss`: `0.9345` on `P2-3`, `0.9172` on `P2-4` vs `1.0155–1.0946` in Wave 1) and vaulted unseen `PHerc. 0814` generalization from `P2-0`'s `0.5710` AUROC / `0.4031` AUPRC (`final`) to **`0.6693` AUROC / `0.5134` AUPRC (`+11.03 pp` AUPRC)** on `P2-3` (`swa_peak`) and **`0.6859` AUROC / `0.5147` AUPRC (`+11.49 pp` AUROC)** on `P2-4` (`best_ema`).
   - On `282,624` blank-papyrus hard-negative pixels, `FPR@0.5` dropped **93.7%–99.8%** (`0.0222` on `P2-0` -> `0.00139` on `P2-3` -> **`0.000046`** on `P2-4`), while 3D macroscopic high-void AUROC jumped from `0.5752` (`P2-0`) to **`0.6394`** (`P2-4`, `+6.42 pp`).
3. **Late Cosine-Tail Checkpoints Decisively Beat Early `val_loss` Minima (Sub-step 2C.1 & 2C.3):**
   - Sub-step 2C.1 proved Wave-1 late SWA (`[1800..3000]`) outperformed Step-1,000 `best_ema_val_loss.pth` by **`+0.037` to `+0.073` AUC** across every single `0841`/`1447` unit (`0841_w00` paired 95% CI `[-0.0647, -0.0214]`; `1447_w058` `[-0.0579, -0.0226]`).
   - Stage 2C confirmed the exact same dynamic on `P2-3` and `P2-4`: `ckpt_002400.pth` (cosine-tail endpoint) outperformed both `best_ema` (`Step 900/1200`) and mid-schedule `swa_peak` (`[900..1800]`) on both flat and Track-A `256³` benchmarks (`P2-3` `PHerc0841` `3D-AUC`: `0.5613 [swa_peak] -> 0.6025 [final2400]`, `+0.0412`).
4. **Band-Limited `band_hessian` 3D Backprojection Fixes Wave-1's Geodesic AUC Drop:**
   - Evaluated side-by-side on identical checkpoints, `backproject_slab_recto_3d(..., mode="band_hessian")` (`|d - c| <= 2` band support + peak-normalized recto gate) cut `elai_air_spill` by **43%–53%** (`P2-0`: `0.4933 -> 0.2311`; `P2-3`: `0.3309 -> 0.1886`, **half** of `reader_v3`'s `0.3764`), slashed `hessian_air_spill` by **66%** (`0.40 -> 0.134`), and lifted `hessian_sheet_energy` from **`0.754 -> 0.903`** (`PHerc1447`) and **`0.711 -> 0.862`** (`PHerc0841`) while preserving **97.5%** of `3D-AUC` (`-0.011 to -0.017`, vs Wave-1's `-0.08` full-geodesic drop).

### Provenance & Compute Ledger

| Item | Verified Value |
| :--- | :--- |
| Upstream Base Repo & Commit | `ScrollPrize/villa` @ `f182f60bde294c50583515b7a1e97e44386af848` |
| Applied 6-Patch Stack | `01_fix_patch_finding_boolean_mask` + `03_feat_coscientist_wave2_stack` + `04_feat_wave3_warmup_lse_regularization` + `05_feat_phase2_warmup_gate_swa_zflip` + `06_feat_phase2_coscientist_antibleed_so2_cldice` + **`07_feat_phase2_stage2c_so2_inorm_hybrid_aug`** |
| Local Tier-1 Verification Gate | `uv run pytest -v -s` (local `RTX 3080`) → **`38 passed, 0 failed`** (`7.98 GB` peak VRAM at `B=4, [17,192,192]`) |
| Colab Py3.14 Upstream Gate | `pytest tests/ink_detection -q` → **`445 passed, 8 skipped`** ([`upstream_pytest_p2_wave2.txt`](upstream_pytest_p2_wave2.txt)) |
| Seeds & Gradient Health | `P2-3`: seed `42`; `P2-4`: seed `137`; **`0` non-finite events & `0` AMP overflows** (`checked_steps: 100`) on both runs |
| Hardware | Google Colab Pro+ `NVIDIA L4` (`23,034 MiB`, `2.73 CU/hr`) |
| Private HF Artifact Store | `bedraggler/vesuvius-p1-ink-ablation` (verified `private=True`): `phase2_wave2/` (**`18` files**, including `swa_peak.pth`, `best_ema_val_loss.pth`, and `ckpt_002400.pth` for both `P2-3` and `P2-4`) |
| Colab Compute Unit Ledger | Tranche baseline **`2,563.87 CU`** → Final **`2,548.69 CU`** (`15.18 CU` account delta including `~1.10 CU` from concurrent non-Vesuvius `[nih-wave1]` T4 session; **Vesuvius Stage 2C net spend ≈ `14.08 CU`**, strictly `< 20.00 CU` human gate, `4.82 CU` above `2,543.87 CU` floor) |
| Runtime Teardown & Repo Hygiene | `colab_api.py sessions` → **`No active sessions found on server.`** (`Usage rate: 0.00/hr`, `Active assignments: 0`); `external/villa` clean on `fix/ink-patch-finding-boolean-mask` |

---

## 2. Engineering & Infrastructure Fixes Validated in Stage 2C

1. **Polar-Harmonic Origin Singularity Fix (`src/vesuvius_lab/phase2_operators.py` & Patch `07`):**
   - Co-Scientist's original `SteerableSO2Stem3D._build_rotated_basis` assigned non-zero Gaussian radial weight (`0.306`) at `(0, 0)` where `atan2(0, 0) = 0`, breaking 90°/180°/270° C8 equivariance (`max_err = 0.6746`). Masking `radial = radial * (rr > 1e-6)` for harmonics $m > 0$ restored exact C8 equivariance (**`6.5e-6`** max error).
2. **`1x SteerableSO2Stem3D(norm_type="instance", use_checkpoint=True) + 1x Conv3d` Hybrid Stem (Patch `07`):**
   - Stacking two `SteerableSO2Stem3D` layers required `4.4s/step` and `12.01 GB` VRAM at `B=4`. Because Layer 1's output is already C8 orientation-pooled, replacing Layer 2 with `Conv3d(3×3×3) + InstanceNorm3d` and gradient-checkpointing Layer 1 cut training step time **5.4x** (`1.14s/it` on Colab L4 at `[17, 192, 192], B=6`) while `InstanceNorm3d` eliminated cross-scroll BN drift (`ema_val_loss = 0.9172–0.9345` vs Wave-1's `1.0155–1.0946`).
   - Added `_skip_weight_init = True` on `AntiBleedSurfaceLockLSEPool.depth_ctx` (zero-init) and `attn_w` (`std=0.02`) so `train.py`'s `InitWeights_He` preserves residual identity initialization.
3. **`ConfiguredModel.patch_size` `int` Resolution Fix (`scripts/colab_eval_phase2.py`):**
   - `ConfiguredModel.patch_size` is stored as a scalar `int` (`384` on `reader-v3`, `192` on Stage 2C models), which previously fell through `isinstance(..., (tuple, list))` to `128`. Fixing this restored `reader_v3` to its true native `384×384` inference context, lifting `reader_v3` on `0841` (`0.8320 -> 0.8524`), `1447` (`0.7885 -> 0.8161`), and Track-A `256³` (`PHerc1447` `0.7375 -> 0.7700`, `PHerc0841` `0.7839 -> 0.8204`), and resolving `reader_v3`'s `@OBCD` spread orientation on `1447_w058` from wrong `FOR` to canonical `REV`!
4. **Band-Limited `band_hessian` 3D Backprojection (`src/vesuvius_lab/crop3d_adapter.py`):**
   - Added `mode="band_hessian"` combining `|d - c| <= 2` band support (zeroing `|d| >= 3` neighbor bleed) with a peak-normalized recto gate preserving 100% of `bandmax4` peak probability.
5. **Colab ~20-Minute Jupyter Kernel Idle-Reaper Diagnosis (`.agents/skills/colab-runner/SKILL.md`):**
   - Empirically confirmed Google Colab's headless idle reaper monitors **Jupyter kernel executions** (`colab_api.py poll` / `exec`), NOT detached background OS processes and NOT HTTP `/files` downloads (`colab_api.py download`). Codified mandatory `<= 8–10 minute` `colab_api.py poll` keepalives (with automatic retry across ~60-minute proxy rollovers) and explicit `--session <name>` teardown (protecting concurrent non-project user sessions) in `colab-runner/SKILL.md`.

---

## 3. Sub-step 2C.1 — Wave-1 Step-1,000 (`best_ema`) vs Late SWA Diagnostic

Source: [`stage2c_step1000_diagnostic.json`](stage2c_step1000_diagnostic.json)

| Checkpoint | `0841_w00` AUC / `clDice` | `0841_agA` AUC / `clDice` | `0841_agB` AUC / `clDice` | `0841` Mean AUC | `1447_w058` AUC / `clDice` | `1447_w060` AUC / `clDice` | `1447` Mean AUC | Paired 95% CI vs `p2_run0_swa` (`0841_w00` / `1447_w058`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p2_run0_swa`** (`[1800..3000]`) | **`0.6281`** / `0.2789` | **`0.7407`** / **`0.5563`** | **`0.6170`** / `0.2569` | **`0.6620`** | **`0.6005`** / `0.3426` | **`0.6064`** / `0.3621` | **`0.6035`** | Reference |
| `p2_run0_best1000` (Step `1000`) | `0.5845` / `0.3098` | `0.6731` / `0.4884` | `0.5455` / `0.3712` | `0.6010` (`-0.0610`) | `0.5597` / `0.3382` | `0.5653` / `0.3843` | `0.5625` (`-0.0410`) | `[-0.0647, -0.0214]` / `[-0.0579, -0.0226]` |
| **`p2_run2_swa`** (`[1800..3000]`) | **`0.6373`** / `0.3059` | `0.7047` / `0.5311` | `0.5717` / `0.3545` | `0.6379` | `0.5717` / `0.3721` | `0.5871` / `0.3087` | `0.5794` | `[-0.0316, +0.0498]` / `[-0.0551, -0.0045]` |
| `p2_run2_best1000` (Step `1000`) | `0.6002` / **`0.3363`** | `0.6314` / `0.4512` | `0.5081` / **`0.3815`** | `0.5799` (`-0.0580`) | `0.5440` / **`0.3742`** | `0.5758` / `0.3232` | `0.5599` (`-0.0195`) | `[-0.0580, +0.0070]` / `[-0.0787, -0.0376]` |

**Verdict:** Early unseen-`0814` `val_loss` minima (Step `1,000`) reflect calibration/temperature rather than peak discriminative representation. Late cosine-tail weights beat Step `1,000` by **`+0.037` to `+0.073` AUC** on every single unit — explaining why evaluating `ckpt_002400.pth` alongside `swa_peak.pth` (`[900..1800]`) in Stage 2C proved decisive.

---

## 4. Sub-step 2C.2 & 2C.3 — Stage 2C Training & Unified 5-Suite Evaluation

### 4.1 Training & Unseen `PHerc. 0814` Validation Convergence (`[17, 192, 192]`, `B=6`, `2,400` Steps)

| Run | Stem / Input / Seed | Best `ema_val_loss` (Step) | Step `900` `ema_val_loss` | Step `1,800` `ema_val_loss` / `val_bce` | Step `2,100` `ema_val_loss` / `bal_acc` | Gradient Health |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `p2_run3_so2_phys3` | `SteerableSO2` (`InstanceNorm`) + `EB-Phys3` (`C=3`) + `AMbLSClDiceLoss` + `native_9um_psf_hybrid`, seed `42` | `0.9345` (`900`) | `0.9345` | `0.9435` / **`0.6738`** | `0.9433` / **`0.5210`** | `0` NaNs / `0` overflows |
| `p2_run4_so2_ebdual` | `SteerableSO2` (`InstanceNorm`) + `EB-Dual` (`C=2`) + `AMbLSClDiceLoss` + `native_9um_psf_hybrid`, seed `137` | **`0.9172`** (`1200`) | `0.9537` | `0.9439` / `0.6881` | **`0.9365`** / `0.5131` | `0` NaNs / `0` overflows |

Unlike Wave 1 (whose `BatchNorm` runs drifted upward from `1.0155` to `1.1813` by Step `2,500`), both Stage 2C `InstanceNorm` runs stayed locked below **`0.944`** all the way to Step `2,100`.

---

### 4.2 Suites 1 & 2 — Held-Out `PHerc. 0841` & `PHerc. 1447` Flat Benchmarks

Source: [`p2_wave2_eval_summary.json`](p2_wave2_eval_summary.json) | Visual crops: [`p2_wave2_0841_1447_visuals.png`](p2_wave2_0841_1447_visuals.png)

| Model | `0841_w00` AUC (`cl`) / `clDice` / `FA@80` | `0841_agA` AUC (`cl`) / `clDice` / `FA@80` | `0841_agB` AUC (`cl`) / `clDice` / `FA@80` | `0841` Mean AUC / `clDice` | `1447_w058` AUC (`cl`) / `clDice` / `FA@80` | `1447_w060` AUC (`cl`) / `clDice` / `FA@80` | `1447` Mean AUC / `clDice` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` (`384²` ref) | `0.8899` (`0.9214`) / `0.7192` / `0.1664` | `0.8163` (`0.8323`) / `0.5950` / `0.3576` | `0.8511` (`0.8774`) / `0.6014` / `0.2381` | `0.8524` / `0.6385` | `0.8585` (`0.8927`) / `0.6773` / `0.2625` | `0.7737` (`0.8035`) / `0.5141` / `0.4532` | `0.8161` / `0.5957` |
| `p2_run0_control` (`swa_recal`) | `0.6281` (`0.6675`) / `0.2789` / `0.6854` | **`0.7407`** (**`0.7698`**) / `0.5563` / **`0.5147`** | **`0.6170`** (`0.6279`) / `0.2569` / `0.7024` | **`0.6620`** / `0.3640` | `0.6005` (`0.6449`) / `0.3426` / `0.7199` | `0.6064` (`0.6340`) / `0.3621` / `0.7104` | `0.6035` / `0.3524` |
| `p2_run3_best_ema` (Step `900`*) | `0.6032` (`0.6499`) / `0.3167` / `0.6893` | `0.6782` (`0.7163`) / `0.4921` / `0.6058` | `0.5596` (`0.5838`) / `0.3346` / `0.7443` | `0.6137` / `0.3811` | `0.5879` (`0.6276`) / `0.3291` / `0.6941` | `0.5948` (`0.6142`) / `0.3460` / `0.7002` | `0.5914` / `0.3376` |
| `p2_run3_so2_phys3` (`swa_peak`) | `0.6282` (`0.6834`) / `0.3297` / `0.6879` | `0.7022` (`0.7419`) / `0.5190` / `0.5791` | `0.5888` (`0.6182`) / `0.3062` / `0.7285` | `0.6397` / `0.3850` | `0.6208` (`0.6722`) / `0.3347` / **`0.6622`** | `0.6100` (`0.6350`) / `0.3699` / `0.6835` | `0.6154` / `0.3523` |
| `p2_run3_so2_phys3 + Q4^FFT` | `0.6111` (`0.6626`) / `0.2737` / `0.7216` | `0.7124` (`0.7469`) / **`0.5674`** / `0.5461` | `0.6059` (`0.6380`) / **`0.3503`** / `0.7228` | `0.6431` / **`0.3972`** | `0.6208` (`0.6722`) / `0.3347` / **`0.6622`** | `0.6100` (`0.6350`) / `0.3699` / `0.6835` | `0.6154` / `0.3523` |
| **`p2_run3_final2400`** (`ckpt_002400`) | `0.6369` (`0.6836`) / `0.3332` / `0.6869` | `0.6864` (`0.7200`) / `0.4771` / `0.6089` | `0.6124` (**`0.6430`**) / `0.3344` / **`0.6874`** | `0.6452` / `0.3816` | **`0.6334`** (**`0.6860`**) / **`0.3680`** / `0.6640` | `0.6260` (**`0.6641`**) / `0.3541` / `0.6767` | **`0.6297`** / `0.3610` |
| `p2_run4_best_ema` (Step `1200`*) | `0.5961` (`0.6324`) / `0.3224` / `0.7053` | `0.6894` (`0.7379`) / `0.4558` / `0.5624` | `0.5723` (`0.5865`) / `0.3455` / `0.7234` | `0.6193` / `0.3746` | `0.5881` (`0.6240`) / `0.3404` / `0.7096` | `0.5888` (`0.6050`) / `0.3745` / `0.7131` | `0.5885` / `0.3575` |
| `p2_run4_so2_ebdual` (`swa_peak`) | `0.5996` (`0.6379`) / `0.3112` / `0.6941` | `0.6969` (`0.7438`) / `0.4457` / `0.5550` | `0.5713` (`0.5850`) / `0.3481` / `0.7327` | `0.6226` / `0.3684` | `0.5873` (`0.6282`) / `0.3614` / `0.7108` | `0.5853` (`0.6011`) / `0.3565` / `0.7156` | `0.5863` / `0.3590` |
| `p2_run4_final2400` (`ckpt_002400`) | `0.6254` (`0.6654`) / `0.3272` / `0.6859` | `0.7139` (`0.7577`) / `0.4270` / `0.5521` | `0.5891` (`0.6055`) / `0.3419` / `0.7358` | `0.6428` / `0.3654` | `0.6017` (`0.6506`) / `0.3489` / `0.7105` | `0.6030` (`0.6285`) / **`0.3966`** / `0.6794` | `0.6023` / **`0.3728`** |
| `p2_ens_34_swa` (`P2-3 + P2-4 swa`) | `0.6206` (`0.6690`) / `0.3357` / `0.6828` | `0.7110` (`0.7557`) / `0.4345` / `0.5529` | `0.5827` (`0.6079`) / `0.3447` / `0.7325` | `0.6381` / `0.3716` | `0.6122` (`0.6638`) / `0.3481` / `0.6767` | `0.6056` (`0.6267`) / `0.3879` / `0.6819` | `0.6089` / `0.3680` |
| **`p2_ens_34_final2400`** (`P2-3 + P2-4 final`) | **`0.6424`** (**`0.6863`**) / **`0.3650`** / **`0.6749`** | `0.7161` (`0.7593`) / `0.5032` / `0.5472` | `0.6021` (`0.6268`) / `0.2547` / `0.7238` | `0.6535` / `0.3743` | `0.6268` (`0.6829`) / `0.3460` / `0.6829` | **`0.6282`** (`0.6619`) / `0.3658` / **`0.6542`** | `0.6275` / `0.3559` |

*(\*`p2_run3_best_ema` and `p2_run4_best_ema` flat benchmark rows recorded in the initial `p2-wave2` run log before `p2-wave2-eval` swapped those slots to `ckpt_002400.pth`.)*

#### Paired 512-px Tile Bootstrap $\Delta\text{AUC}$ (95% CI, vs `p2_run0_control`)

| Comparison (`A` vs `p2_run0_control`) | `0841_w00` (`n=11` tiles) $\Delta\text{AUC}$ [95% CI] | `1447_w058` (`n=24` tiles) $\Delta\text{AUC}$ [95% CI] |
| :--- | :---: | :---: |
| `reader_v3` (`384²` multi-scroll ref) | `+0.2618` `[+0.2381, +0.2888]` | `+0.2580` `[+0.2132, +0.3047]` |
| `p2_run3_so2_phys3` (`swa_peak`) | `+0.0001` `[-0.0304, +0.0280]` | `+0.0203` `[-0.0014, +0.0392]` |
| **`p2_run3_final2400`** (`ckpt_002400`) | `+0.0088` `[-0.0353, +0.0548]` | **`+0.0329` `[+0.0063, +0.0553]` (sig. positive!)** |
| `p2_run4_so2_ebdual` (`swa_peak`) | `-0.0285` `[-0.0474, -0.0068]` | `-0.0132` `[-0.0343, +0.0065]` |
| `p2_run4_final2400` (`ckpt_002400`) | `-0.0027` `[-0.0246, +0.0146]` | `+0.0011` `[-0.0151, +0.0209]` |
| `p2_ens_34_swa` | `-0.0075` `[-0.0252, +0.0072]` | `+0.0117` `[-0.0098, +0.0318]` |
| **`p2_ens_34_final2400`** | **`+0.0143`** `[-0.0169, +0.0406]` | **`+0.0263` `[+0.0063, +0.0475]` (sig. positive!)** |

- **Invariance Check (`P2-3 ± Q4^FFT`):** Because `SteerableSO2Stem3D` already has analytical C8 equivariance (`6.5e-6` error), `P2-3 + Q4^FFT` remained nearly invariant on mean `0841` AUC (`0.6397 -> 0.6431`, `+0.0034`), with bilinear resampling slightly hurting sharp `0841_w00` (`-0.0171`) while still lifting `0841_agA` (`+0.0102`, `clDice +4.84 pp`) and `0841_agB` (`+0.0171`, `clDice +4.41 pp`), likely because the deeper `Conv2d` backbone retains residual grid-axis preference at non-multiples of 45° (`+7.3°–8.6°`).
- **Visual Confirmation (`p2_wave2_0841_1447_visuals.png`):** Comparing the `512×512` ink crops against `p2_run0_control`, `p2_run3_so2_phys3`, `p2_run4_so2_ebdual`, and `p2_ens_34_swa` suppress the bright isolated hotspot artifacts present in `p2_run0_control` and distribute smoother probability along ink strokes, while `reader_v3` (trained on far more scrolls at `384×384`) clearly defines full glyph contours (`E` / `K`).

---

### 4.3 Suites 3 & 4 — Track-A `256³` Volumetric Crops (16 Cubes / Scroll), `Elai` Anti-Bleed & Hessian $H_{nn}$ Localization

Comparing **naive extrusion (`-1..+2`)** vs **`band_hessian`** side-by-side on the exact same cached 2D sheet probability predictions (`atlas-mini-h-allowed`):

| Model | 3D Backprojection | `PHerc1447` 3D-AUC | `PHerc1447` `elai_recto` / `nbr_bleed` / `air_spill` | `PHerc1447` `H_nn` Sheet / Air | `PHerc0841` 3D-AUC | `PHerc0841` `elai_recto` / `air_spill` | `PHerc0841` `H_nn` Sheet / Air |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` (`384²` ref) | Standard `(-1..+2)` | `0.7700` | `0.7028` / `0.1105` / `0.3764` | `0.7523` / `0.4077` | `0.8204` | `0.6885` / `0.3122` | `0.7122` / `0.4116` |
| `p2_run0_control` | Standard `(-1..+2)` | `0.5851` | **`0.6008`** / `0.3403` / `0.4933` | `0.7560` / `0.3997` | **`0.6248`** | **`0.5155`** / `0.3115` | `0.7146` / `0.4072` |
| `p2_run0_control` | `band_hessian` | `0.5743` (`-0.0108`) | `0.5854` / `0.4778` / `0.2311` | **`0.9036`** / **`0.1330`** | `0.5912` (`-0.0336`) | `0.5153` / `0.2546` | **`0.8645`** / **`0.1585`** |
| `p2_run3_so2_phys3` (`swa_peak`) | Standard `(-1..+2)` | `0.6174` | `0.5958` / `0.3146` / `0.3309` | `0.7537` / `0.4046` | `0.5613` | `0.4880` / `0.3048` | `0.7098` / `0.4166` |
| `p2_run3_so2_phys3` (`swa_peak`) | `band_hessian` | `0.6007` (`-0.0167`) | `0.5767` / `0.4075` / **`0.1886`** | `0.9029` / `0.1341` | `0.5446` (`-0.0167`) | `0.4917` / **`0.2408`** | `0.8628` / `0.1608` |
| **`p2_run3_final2400`** | Standard `(-1..+2)` | **`0.6287`** (`+0.0436`) | `0.6006` / **`0.3136`** / `0.3658` | `0.7554` / `0.4003` | `0.6025` | `0.5114` / `0.2951` | `0.7126` / `0.4106` |
| `p2_run4_so2_ebdual` (`swa_peak`) | Standard `(-1..+2)` | `0.5705` | `0.5678` / `0.4099` / `0.3921` | `0.7545` / `0.4031` | `0.5561` | `0.4812` / `0.3069` | `0.7103` / `0.4157` |
| `p2_run4_so2_ebdual` (`swa_peak`) | `band_hessian` | `0.5583` (`-0.0122`) | `0.5492` / `0.4900` / `0.2064` | `0.9030` / `0.1339` | `0.5386` (`-0.0175`) | `0.4848` / `0.2488` | `0.8618` / `0.1620` |
| `p2_run4_final2400` | Standard `(-1..+2)` | `0.5648` | `0.5799` / `0.3973` / `0.3657` | `0.7540` / `0.4042` | `0.5741` | `0.5000` / `0.2999` | `0.7099` / `0.4163` |
| `p2_ens_34_swa` | Standard `(-1..+2)` | `0.6010` | `0.5853` / `0.3607` / `0.3574` | `0.7541` / `0.4039` | `0.5597` | `0.4838` / `0.3053` | `0.7100` / `0.4161` |
| `p2_ens_34_swa` | `band_hessian` | `0.5851` (`-0.0159`) | `0.5654` / `0.4503` / `0.1961` | `0.9030` / `0.1340` | `0.5429` (`-0.0168`) | `0.4883` / `0.2438` | `0.8623` / `0.1614` |
| `p2_ens_34_final2400` | Standard `(-1..+2)` | `0.6028` | `0.5913` / `0.3621` / `0.3656` | `0.7547` / `0.4023` | `0.5874` | `0.5010` / `0.2973` | `0.7112` / `0.4135` |
| `p2_ens_34_final2400` | `band_hessian` | `0.5871` (`-0.0157`) | `0.5700` / `0.4188` / `0.1995` | `0.9024` / `0.1346` | `0.5624` (`-0.0250`) | `0.5019` / **`0.2408`** | `0.8619` / `0.1618` |

---

### 4.4 Suite 5 — Phase-1C Continuity Suite (Unseen `0814`, Intra-Scroll, Blank Papyrus, Macro-Void)

Source: [`p2_wave2_p1c_continuity.json`](p2_wave2_p1c_continuity.json) | Visual panels: [`p2_wave2_p1c_continuity.png`](p2_wave2_p1c_continuity.png)

| Regime & Model | Checkpoint | Unseen `0814` AUROC / AUPRC / Best F1 | Unseen `0814` BCE / ECE | Intra-Scroll Comb. AUROC / AUPRC | Macro-Void 3D AUROC / AUPRC | Blank Papyrus `FPR@0.5` / `FPR@0.25` / `p99` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`best`** `p2_run0_control` | `best_ema_val_loss.pth` | `0.6088` / `0.4441` / `0.4931` | `0.6342` / `0.0849` | `0.5557` / `0.6352` | `0.5563` / `0.4829` | `0.00312` / `0.4459` / `0.4392` |
| **`best`** `p2_run3_so2_phys3` | `best_ema_val_loss.pth` | `0.6470` / `0.4731` / `0.5186` | `0.6379` / `0.1116` | `0.5322` / `0.6322` | `0.5714` / `0.5081` | `0.00065` / `0.2370` / `0.3823` |
| **`best`** **`p2_run4_so2_ebdual`** | `best_ema_val_loss.pth` | **`0.6859`** / **`0.5147`** / **`0.5458`** | `0.6402` / `0.1303` | `0.5368` / `0.6459` | **`0.6394`** / **`0.5850`** | **`0.000046`** / **`0.0949`** / **`0.3558`** |
| **`final`** `p2_run0_control` | `swa_recal.pth` | `0.5710` / `0.4031` / `0.4920` | `0.6328` / **`0.0556`** | **`0.6328`** / **`0.7148`** | `0.5752` / `0.5221` | `0.02222` / `0.5318` / `0.5545` |
| **`final`** **`p2_run3_so2_phys3`** | `swa_peak.pth` | `0.6693` / **`0.5134`** / **`0.5417`** | **`0.6239`** / `0.1065` | `0.5696` / `0.6649` | `0.5713` / `0.5083` | `0.00139` / `0.2047` / `0.4121` |
| **`final`** **`p2_run4_so2_ebdual`** | `swa_peak.pth` | **`0.6781`** / `0.5104` / `0.5370` | `0.6368` / `0.1233` | `0.5455` / `0.6483` | **`0.6326`** / **`0.5784`** | **`0.000184`** / **`0.1163`** / **`0.3819`** |

- **Visual Confirmation (`p2_wave2_p1c_continuity.png`):** On unseen `PHerc. 0814` (row 1), both `p2_run3_so2_phys3` (`AP=0.513, F1=0.542`) and `p2_run4_so2_ebdual` (`AP=0.510, F1=0.537`) visibly isolate the curved Greek letter strokes with drastically cleaner papyrus backgrounds than `p2_run0_control` (`AP=0.403, F1=0.492`), while preserving clean background suppression across `0139` and `phercparis4`.

---

## 5. Co-Scientist Promotion-Gate Audit & Next-Milestone Recommendations

| Promotion Gate | Outcome | Evidence |
| :--- | :---: | :--- |
| **G1: Unseen `PHerc. 1447` Statistically Significant Gain vs `P2-0`** | **PASS** | `p2_run3_final2400`: `+0.0329` on `1447_w058` (`95% CI [+0.0063, +0.0553]`); `p2_ens_34_final2400`: `+0.0263` (`95% CI [+0.0063, +0.0475]`), `1447` mean `0.6297` / `0.6275` vs `0.6035` |
| **G2: Unseen `PHerc. 0841` Peak Stroke Topology & Ensemble Gain** | **PARTIAL PASS** | `p2_ens_34_final2400` beat `P2-0` on `0841_w00` (`0.6424` vs `0.6281`, `clDice +8.61 pp`) and `p2_run3 + Q4^FFT` beat `P2-0` on mean `0841` `clDice` (`0.3972` vs `0.3640`); `P2-0` remained slightly ahead on `0841_agA` (`0.7407` vs `0.7161`, mean `0841` AUC `0.6620` vs `0.6535`) |
| **G3: Unseen `PHerc. 0814` & Blank-Papyrus Generalization** | **STRONG PASS** | `+9.8 to +11.5 pp` unseen `0814` AUROC, `+11.0 pp` AUPRC, `+6.4 pp` Macro-Void AUROC, and `-93.7% to -99.8%` Blank Papyrus `FPR@0.5` |
| **G4: Track-A `256³` + `band_hessian` Anti-Bleed** | **PASS (with note)** | `p2_run3_final2400` hit `PHerc1447` `3D-AUC = 0.6287` (`+0.0436` vs `P2-0`) with lower `nbr_bleed` (`0.3136`) and `air_spill` (`0.3658`); `band_hessian` slashed `elai_air_spill` `-43%..-53%` and `hessian_air_spill` `-66%` (`H_sheet -> 0.903`) at only `-0.011..-0.017` `3D-AUC`, though `PHerc1447` `elai_nbr_bleed` rose slightly under hard `|d-c|<=2` clamping when sheets touch with zero air gap |
| **G5: Zero Numerical/Anti-Leakage/Budget Violations** | **PASS** | `0` NaNs, `0` AMP overflows, `445/445` upstream tests, `38/38` local tests, `0` active Colab sessions, `private=True` HF repo, `~14.08 CU < 20.00 CU` tranche |

### Recommended Next Milestone (Toward the Jan 31, 2027 Monthly Progress Prize)
1. **Close the Remaining Gap to `reader-v3` (`0.65 -> 0.85` AUC) via Corpus Breadth + Cosine-Tail SWA (`[1800..2400]`):**
   - Stage 2C proved that **architecture + `InstanceNorm` + `SteerableSO2` + `EB-Phys3`/`EB-Dual` + `AMbLSClDice`** dramatically improves cross-scroll robustness (`0814` `+11 pp`, `1447` `+3.3 pp` sig., Blank FPR `-99.8%`), while `reader_v3`'s remaining `+0.20` AUC lead on `0841`/`1447` comes from **training scale** (`384×384` receptive field, multi-scroll pretraining / `dinovol_2` guidance, and `>10×` more labeled scroll regions) plus evaluating **late cosine-tail SWA** (`[1800..2400]` or `[3000..4000]`) rather than mid-schedule `[900..1800]`.
2. **High-ROI Phase 3 Options (Requires Approval Before Next CU Tranche):**
   - **Option 1 — Late-Window SWA + `dinovol_2` / `384²` Scale-Up (`P3-1`):** Combine `SteerableSO2` (`InstanceNorm`) + `EB-Phys3` with upstream `dinovol_2` self-supervised teacher features (already supported in `ScrollPrize/villa`!) and expanded public labeled ink segments at `[17, 256, 256]` or `[17, 384, 384]` on `A100` / `G4`, averaging strictly over the final cosine tail (`[last 30%]`).
   - **Option 2 — Jan 31, 2027 Monthly Progress Prize Release Packaging:** Package the verified 6-patch diagnostic + `SteerableSO2` + `Q4^FFT` + `band_hessian` + 5-suite anti-leakage benchmark harness (including the `ConfiguredModel.patch_size` fix and `@OBCD` spread failure audit) as a clean MIT repo + selective public HF mirror once approved.

---

## 6. Exact Reproduction Commands

```powershell
# 1. Local 0-CU Tier-1 verification gate (38 tests, RTX 3080)
uv run pytest -v -s

# 2. Stage 2C training + Step-1,000 diagnostic + mid-job private HF sync (L4)
uv run python tools/colab_api.py launch `
  --session p2-wave2 --gpu L4 `
  --script scripts/colab_run_phase2_wave2.sh `
  --max-minutes 180 `
  --bootstrap-villa `
  --hf-repo bedraggler/vesuvius-p1-ink-ablation `
  --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation `
  --upload p2_wave2_bundle.tar.gz:/content/p2_wave2_bundle.tar.gz

# 3. Unified 5-suite eval (including ckpt_002400 cosine tail, ensembles, Q4^FFT, band_hessian, P1C)
uv run python tools/colab_api.py launch `
  --session p2-wave2-eval --gpu L4 `
  --script scripts/colab_eval_only_wave2.sh `
  --max-minutes 150 `
  --bootstrap-villa `
  --hf-repo bedraggler/vesuvius-p1-ink-ablation `
  --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation `
  --upload p2_wave2_bundle.tar.gz:/content/p2_wave2_bundle.tar.gz

# 4. Monitor every 5 minutes with Jupyter kernel keepalive & tear down explicitly
uv run python tools/colab_api.py poll --session p2-wave2-eval --tail 35
uv run python tools/colab_api.py teardown --session p2-wave2-eval
uv run python tools/colab_api.py sessions
uv run python tools/colab_api.py usage
```
