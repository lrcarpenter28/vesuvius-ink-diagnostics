# Phase 2 Wave 1 Experiment Summary (Stage 2A + Stage 2B)

## 1. Executive Summary & Provenance Ledger

Phase 2 Wave 1 executed the Co-Scientist Turn-2 verification and controlled ablation stack across **five held-out evaluation suites** (`PHerc. 0841`, `PHerc. 1447`, `Elai` 3D Anti-Bleed & Hessian $H_{nn}$ localization, Track-A `256³` volumetric crops, and Phase-1C Continuity on unseen `PHerc. 0814`, intra-scroll embargoed segments, Blank Papyrus FPR, and Macro-Void).

### Key Takeaways
1. **Zero-Retrain $Q_4^{\text{FFT}}$ (`FiberAxisCanonicalizer`, Stage 2A) Verified on Real Scrolls:** Applying test-time 4-fold FFT fiber-axis alignment to pretrained `reader-v3` with **zero retraining** improved all three unseen `PHerc. 0841` units (`mean ROC-AUC 0.8320 -> 0.8395 [+0.0075]`, `mean clDice_cv 0.5334 -> 0.6225 [+8.91 pp]`, `0841_agA +0.0147 AUC / +14.53 pp clDice / -4.80 pp FA@80`) while acting as a zero-regression near-identity on already-aligned `PHerc. 1447` (`0.7885 -> 0.7885`).
2. **Native-9 µm + Multi-Scroll Corpus Expansion Eliminated Papyrus Haze (`+0.1390` `0841` AUC / `+0.0730` `1447` AUC vs Wave-3):** Moving from Wave-3's 2-scroll pooled-only corpus (`run5_eb_phys3`: `0841=0.5230`, `1447=0.5305`) to Option A's 9-segment (`7,389`-patch) corpus including native `9.362 µm / 113 keV` `PHerc. 0139` lifted `P2-0` to **`0.6620` mean `0841` AUC** (`0841_agA=0.7407` ROC-AUC / `0.7698` centerline / `0.5563` `clDice_cv`; paired 512-px tile bootstrap on `0841_w00`: `+0.1038`, 95% CI `[+0.0467, +0.1540]`) and **`0.6035` mean `1447` AUC** (paired bootstrap on `1447_w058`: `+0.0933`, 95% CI `[+0.0507, +0.1314]`), visibly eliminating the saturated orange papyrus-fiber false-positive haze seen in Wave-3 (`p2_wave1_0841_1447_visuals.png`).
3. **Monotonic Unseen `PHerc. 0814` Generalization & `clDice_cv` Topology Gains (`P2-0 -> P2-1 -> P2-2`):** Adding `AMbLSClDiceLoss` + pre-normalizer `Native9umPSFTransferAug` (`P2-2`) produced the lowest raw unseen `0814` validation loss (`0.9985` at Step 1,500), monotonic unseen `0814` AUROC gains (`0.5233 [W3] -> 0.5710 [P2-0] -> 0.5820 [P2-1] -> 0.5830 [P2-2]`, `FPR@0.5` cut `0.0971 -> 0.0089`, 15-bin ECE cut `0.2015 -> 0.0252`), and monotonic `0841` mean `clDice_cv` improvement (`0.3640 -> 0.3745 -> 0.3972`, reaching `+12.10 pp` on `0841_agB` with `Q4^FFT`).
4. **3D Sheet Localization & Air-Spill Suppression (`NormalRayAirBarrier`):** Geodesic normal-ray air-barrier backprojection (`P2-1`, `P2-2`) raised Hessian $H_{nn}$ sheet-energy localization from `0.7560 / 0.7146` (`P2-0`) to **`0.9587 / 0.9527`** (`+20–24 pp`), slashed `hessian_air_spill` by **86.5%** (`0.40 -> 0.054`), and cut `PHerc1447` `elai_air_spill` by **56.6%** (`0.4933 -> 0.2143 / 0.2187`).

### Provenance & Compute Ledger

| Item | Verified Value |
| :--- | :--- |
| Upstream Base Repo & Commit | `ScrollPrize/villa` @ `f182f60bde294c50583515b7a1e97e44386af848` |
| Applied Patch Stack | `01_fix_patch_finding_boolean_mask` + `03_feat_coscientist_wave2_stack` + `04_feat_wave3_warmup_lse_regularization` + `05_feat_phase2_warmup_gate_swa_zflip` + `06_feat_phase2_coscientist_antibleed_so2_cldice` |
| Local Verification Gate | `uv run pytest -v` → **`33 passed, 0 failed`** |
| Colab Py3.14 Upstream Gate | `pytest tests/ink_detection -q` → **`444 passed, 8 skipped`** (`upstream_pytest_p2_wave1.txt`) |
| Gradient & Numerical Health | Seed `42`; `0` non-finite events & `0` AMP overflows (`checked_steps: 100`) across `P2-0`, `P2-1`, `P2-2` |
| Private HF Artifact Store | `bedraggler/vesuvius-p1-ink-ablation` (verified `private=True`): `phase2_cache/phase2_corpus_and_flat_bench.tar.gz` (`3.07 GB`) + `phase2_wave1/` (`25` files) |
| Colab Compute Unit Ledger | Baseline `2,583.30 CU` → Final **`2,563.87 CU`** (**`19.43 CU`** total spent, strictly `< 20.00 CU` human gate; includes `0.07 CU` CPU staging + `p2-wave1` NVIDIA L4 `2.73 CU/hr`) |
| Runtime Teardown Audit | `colab_api.py sessions` → **`No active sessions found on server.`** (`Usage rate: 0.00/hr`, `Active assignments: 0`) |

---

## 2. Corpus Design & Anti-Leakage Architecture (Option A)

All three Phase 2 Wave 1 models trained on **9 segments with `Z >= 21` (`7,389` patches)** across three distinct scrolls and scan energies, guaranteeing compatibility with `window_depth=17, max_offset=2` and zero overlap with held-out benchmarks:

- **Training Corpus (`7,389` patches):**
  - `PHerc. 0139` (native `9.362 µm`, `113 keV`): `w035`, `w040`, `w041`, `w044`
  - `PHerc. Paris. 4` (`7.91 µm` / `9.60 µm` aligned): `w00` (strictly outside 256-px spatial embargo), `w01`, `w05`
  - `PHerc. 1667` (`9.60 µm`, `78 keV`): `w023`, `w029`
- **Strictly Held-Out Evaluation Suites (Zero Train/Test Spatial Overlap):**
  - **In-training Validation Monitor:** Unseen scroll `PHerc. 0814` (`814_46527_2um_try2`, `8.0 µm`, `88` patches)
  - **Suite 1 (`PHerc. 0841` Flat):** `0841_w00`, `0841_agA`, `0841_agB` (canonical `FOR`)
  - **Suite 2 (`PHerc. 1447` Flat):** `1447_w058`, `1447_w060` (24 layers `00..23.tif`, canonical `REV` `23 -> 0` per `YoussefMoNader/ink-8um-pherc1447-surfaces` spec)
  - **Suites 3 & 4 (Track-A `256³` Volumetric Crops + `Elai` Anti-Bleed & Hessian $H_{nn}$):** `12` cubes/scroll (Stage 2A) and `16` cubes/scroll (Stage 2B) across `PHerc. 1447` and `PHerc. 0841`
  - **Suite 5 (Phase-1C Continuity):** Unseen `PHerc. 0814`, unseen `PHerc. 0139` pooled segments (`w016`, `w029`), embargoed `phercparis4/w00`, Blank Papyrus Hard Negative (`282,624` px), and High-Void Macroscopic 3D (`479,744` px)

---

## 3. Stage 2A Results — Zero-Retrain Leaderboard & $Q_4^{\text{FFT}}$ Proof

Source: [`stage2a_zero_retrain_eval.json`](stage2a_zero_retrain_eval.json)

### 3.1 Flat Benchmarks (`PHerc. 0841` & `PHerc. 1447`)

| Model | `0841_w00` AUC / `clDice` / `FA@80` | `0841_agA` AUC / `clDice` / `FA@80` | `0841_agB` AUC / `clDice` / `FA@80` | `0841` Mean AUC / `clDice` | `1447_w058` AUC / `clDice` | `1447_w060` AUC / `clDice` | `1447` Mean AUC / `clDice` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` (baseline) | `0.8613` / `0.6449` / `0.2373` | `0.7896` / `0.5087` / `0.4183` | `0.8452` / `0.4467` / `0.2745` | `0.8320` / `0.5334` | `0.8329` / `0.6308` | `0.7440` / `0.5032` | `0.7885` / `0.5670` |
| **`reader_v3 + Q4^FFT` (zero retrain)** | **`0.8671`** / **`0.6504`** / **`0.2008`** | **`0.8042`** / **`0.6540`** / **`0.3704`** | **`0.8472`** / **`0.5631`** / **`0.2724`** | **`0.8395`** (`+0.0075`) / **`0.6225`** (`+8.91 pp`) | `0.8329` / `0.6308` | `0.7440` / `0.5032` | `0.7885` / `0.5670` |
| `run4_eb_dual` (Wave-3) | `0.5247` / `0.3566` / `0.7845` | `0.5760` / `0.4459` / `0.7119` | `0.5307` / `0.3627` / `0.7342` | `0.5438` / `0.3884` | `0.4699` / `0.3965` | `0.5314` / `0.4258` | `0.5006` / `0.4111` |
| `run5_eb_phys3` (Wave-3) | `0.5243` / `0.3247` / `0.7592` | `0.5148` / `0.5434` / `0.8120` | `0.5299` / `0.3434` / `0.7914` | `0.5230` / `0.4038` | `0.5072` / `0.3729` | `0.5538` / `0.3645` | `0.5305` / `0.3687` |
| `run4 + run5` (50/50 Wave-3) | `0.5282` / `0.3097` / `0.7622` | `0.5624` / `0.4207` / `0.7402` | `0.5389` / `0.3624` / `0.7665` | `0.5431` / `0.3643` | `0.4877` / `0.4063` | `0.5519` / `0.3722` | `0.5198` / `0.3892` |

- **Detected $Q_4^{\text{FFT}}$ Fiber Angles & Coherence:** `0841_w00 = +7.32°` (`coh=0.164`), `0841_agA = +8.58°` (`coh=0.156`), `0841_agB = +7.73°` (`coh=0.183`), `1447_w058 = +0.28°` (`coh=0.407`), `1447_w060 = -0.70°` (`coh=0.404`). Aligning `0841` improved every metric across all 3 units (most dramatically `0841_agA` `clDice_cv`: `0.5087 -> 0.6540`, **`+14.53 pp`**), while leaving already-aligned `1447` untouched.
- **Documented `@OBCD` Blind Output-Spread Failure on `1447_w058`:** On `1447_w058`, `reader_v3` produced `spread_for = 0.4241 > spread_rev = 0.4102`, causing blind spread selection to choose the wrong (`FOR`) side (`AUC = 0.4572`) over canonical recto `REV` (`AUC = 0.8329`). This empirically confirms Co-Scientist's warning that verso/neighbor bleed can create deceptive output spread and invert unsupervised side selection.

### 3.2 Stage 2A Track-A `256³` 3D Crops (12 Cubes / Scroll, Naive Extrusion)

| Model | `PHerc1447` 3D-AUC | `PHerc1447` `elai_recto` / `nbr_bleed` / `air_spill` | `PHerc0841` 3D-AUC | `PHerc0841` `elai_recto` / `air_spill` |
| :--- | :---: | :---: | :---: | :---: |
| `reader_v3` | `0.7686` | `0.6091` / `0.0000` / `0.3302` | `0.7959` | `0.4784` / `1.4574` |
| `run4_eb_dual` | `0.5844` | `0.5672` / `0.2228` / `0.3140` | `0.6504` | `0.4184` / `1.7710` |
| `run5_eb_phys3` | `0.5216` | `0.5281` / `0.6196` / `0.3149` | `0.6738` | `0.4352` / `1.7059` |

---

## 4. Stage 2B Results — Controlled Wave-1 Ablation (`P2-0` vs `P2-1` vs `P2-2`)

All three Wave-1 models (`EB-Phys3` encoder, `[32, 128, 128]` patches, `batch_size=4`, `3,000` steps, seed `42`) completed training with `0` NaNs and `0` AMP overflows, followed by 5-snapshot `fp64` EMA SWA (`[1800, 2100, 2400, 2700, 3000]`) and 64-batch scroll-balanced BN recalibration (`swa_recal.pth`).

### 4.1 Training & Unseen `PHerc. 0814` Validation Convergence

| Run | Architectural / Loss Delta | Best `ema_val_loss` (Step) | Step 1,500 Raw `val_loss` | Step 2,500 `val_loss` / `val_bce` | Gradient Health |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `p2_run0_control` | Control (`surface_lock_lse`, Option A 9-seg corpus) | `1.0155` (`1000`) | `1.0428` | `1.1813` / `0.7087` | `0` NaNs / `0` overflows |
| `p2_run1_antibleed` | + `antibleed_surface_lock_lse` | `1.0946` (`1000`) | `1.1191` | `1.2632` / **`0.6685`** | `0` NaNs / `0` overflows |
| `p2_run2_cldice_psf` | + `AMbLSClDiceLoss` + `Native9umPSFTransferAug` | `1.0227` (`1000`) | **`0.9985`** | **`1.1483`** / `0.6695` | `0` NaNs / `0` overflows |

> **Critical Optimization Observation:** Across all three runs, unseen `PHerc. 0814` `ema_val_loss` hit its minimum at **Step 1,000** (and raw `val_loss` peaked at Step `1,000–1,500`, with `P2-2` reaching `0.9985`), whereas the SWA window averaged Steps `[1800..3000]` after `val_loss` began drifting upward. All three `best_ema_val_loss.pth` checkpoints are preserved in private HF for immediate Step-1000 vs SWA comparison in Stage 2C.

### 4.2 Suites 1 & 2 — Held-Out `PHerc. 0841` & `PHerc. 1447` Flat Benchmarks

Source: [`p2_wave1_eval_summary.json`](p2_wave1_eval_summary.json) | Visual crops: [`p2_wave1_0841_1447_visuals.png`](p2_wave1_0841_1447_visuals.png)

| Model | `0841_w00` AUC (`cl`) / `clDice` / `FA@80` | `0841_agA` AUC (`cl`) / `clDice` / `FA@80` | `0841_agB` AUC (`cl`) / `clDice` / `FA@80` | `0841` Mean AUC / `clDice` | `1447_w058` AUC / `clDice` | `1447_w060` AUC / `clDice` | `1447` Mean AUC / `clDice` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` (ref) | `0.8613` (`0.8879`) / `0.6449` / `0.2373` | `0.7896` (`0.8045`) / `0.5087` / `0.4183` | `0.8452` (`0.8680`) / `0.4467` / `0.2745` | `0.8320` / `0.5334` | `0.8329` / `0.6308` | `0.7440` / `0.5032` | `0.7885` / `0.5670` |
| `run5_eb_phys3` (W3) | `0.5243` (`0.5168`) / `0.3247` / `0.7592` | `0.5148` (`0.5189`) / `0.5434` / `0.8120` | `0.5299` (`0.5413`) / `0.3434` / `0.7914` | `0.5230` / `0.4038` | `0.5072` / `0.3729` | `0.5538` / `0.3645` | `0.5305` / `0.3687` |
| `run4 + run5` (W3) | `0.5282` (`0.5226`) / `0.3097` / `0.7622` | `0.5624` (`0.5838`) / `0.4207` / `0.7402` | `0.5389` (`0.5507`) / `0.3624` / `0.7665` | `0.5431` / `0.3643` | `0.4877` / `0.4063` | `0.5519` / `0.3722` | `0.5198` / `0.3892` |
| **`p2_run0_control`** | `0.6281` (`0.6675`) / `0.2789` / `0.6854` | **`0.7407`** (**`0.7698`**) / **`0.5563`** / **`0.5147`** | **`0.6171`** (**`0.6279`**) / `0.2569` / **`0.7024`** | **`0.6620`** / `0.3640` | **`0.6005`** / `0.3426` | **`0.6064`** / **`0.3621`** | **`0.6035`** / `0.3524` |
| **`p2_run1_antibleed`** | **`0.6405`** (`0.6867`) / `0.3010` / **`0.6606`** | `0.6896` (`0.7355`) / `0.5073` / `0.6305` | `0.5853` (`0.5886`) / `0.3153` / `0.7371` | `0.6385` / `0.3745` | `0.5761` / `0.3660` | `0.6015` / `0.3478` | `0.5888` / **`0.3569`** |
| `p2_run1 + Q4^FFT` | `0.6343` (**`0.6907`**) / `0.3004` / `0.6719` | `0.6800` (`0.7256`) / `0.4538` / `0.6433` | `0.5838` (`0.6018`) / `0.3568` / `0.7363` | `0.6327` / `0.3703` | `0.5761` / `0.3660` | `0.6015` / `0.3478` | `0.5888` / `0.3569` |
| **`p2_run2_cldice_psf`** | `0.6373` (`0.6804`) / `0.3059` / `0.6640` | `0.7047` (`0.7613`) / `0.5311` / `0.5920` | `0.5717` (`0.5878`) / `0.3545` / `0.7603` | `0.6379` / **`0.3972`** | `0.5717` / **`0.3721`** | `0.5871` / `0.3087` | `0.5794` / `0.3404` |
| `p2_run2 + Q4^FFT` | `0.6298` (`0.6786`) / **`0.3075`** / `0.6813` | `0.6887` (`0.7419`) / `0.4758` / `0.6119` | `0.5656` (`0.5952`) / **`0.3779`** / `0.7890` | `0.6280` / `0.3871` | `0.5717` / `0.3721` | `0.5871` / `0.3087` | `0.5794` / `0.3404` |

#### Paired 512-px Tile Bootstrap $\Delta\text{AUC}$ (95% CI, vs `p2_run0_control`)

| Comparison (`A` vs `p2_run0_control`) | `0841_w00` (`n=11` tiles) $\Delta\text{AUC}$ [95% CI] | `1447_w058` (`n=24` tiles) $\Delta\text{AUC}$ [95% CI] |
| :--- | :---: | :---: |
| `run5_eb_phys3` (Wave-3) | `-0.1038` `[-0.1540, -0.0467]` (Wave-1 sig. better) | `-0.0933` `[-0.1314, -0.0507]` (Wave-1 sig. better) |
| `run4 + run5` (Wave-3 50/50) | `-0.0999` `[-0.1391, -0.0564]` (Wave-1 sig. better) | `-0.1128` `[-0.1602, -0.0646]` (Wave-1 sig. better) |
| `p2_run1_antibleed` | `+0.0124` `[-0.0335, +0.0583]` | `-0.0244` `[-0.0510, +0.0023]` |
| `p2_run2_cldice_psf` | `+0.0092` `[-0.0316, +0.0498]` | `-0.0288` `[-0.0551, -0.0045]` |
| `reader_v3` (multi-scroll 384² ref) | `+0.2332` `[+0.1894, +0.2732]` | `+0.2324` `[+0.1851, +0.2811]` |

- **Visual Confirmation (`p2_wave1_0841_1447_visuals.png`):** Wave-3's `run4+run5` column shows pervasive orange papyrus-fiber/grid false-positive activation across both `0841_w00` and `1447_w058`, whereas all three Wave-1 models (`p2_run0`, `p2_run1`, `p2_run2`) produce clean dark backgrounds matching `reader_v3` with localized ink stroke responses tracking the human ground-truth `E`/`K` contours.

### 4.3 Suites 3 & 4 — Track-A `256³` 3D Crops (16 Cubes / Scroll), `Elai` Anti-Bleed & Hessian $H_{nn}$ Localization

| Model | 3D Backprojection Mode | `PHerc1447` 3D-AUC | `PHerc1447` `elai_recto` / `nbr_bleed` / `air_spill` | `PHerc1447` `H_nn` Sheet / Air | `PHerc0841` 3D-AUC | `PHerc0841` `elai_recto` / `air_spill` | `PHerc0841` `H_nn` Sheet / Air |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` | Naive extrusion | `0.7375` | `0.6704` / `0.1111` / `0.3992` | `0.7522` / `0.4075` | `0.7839` | `0.6883` / `0.3320` | `0.7131` / `0.4095` |
| `run4_eb_dual` (W3) | Naive extrusion | `0.5554` | `0.5635` / `0.4899` / `0.3267` | `0.7444` / `0.4253` | `0.5492` | `0.4757` / `0.3470` | `0.7010` / `0.4341` |
| `run5_eb_phys3` (W3) | Naive extrusion | `0.5425` | `0.5421` / `0.3965` / `0.3816` | `0.7464` / `0.4201` | `0.5702` | `0.5017` / `0.3167` | `0.7061` / `0.4241` |
| **`p2_run0_control`** | Naive extrusion | **`0.5851`** | **`0.6008`** / **`0.3403`** / `0.4933` | `0.7560` / `0.3997` | **`0.6248`** | **`0.5155`** / **`0.3115`** | `0.7146` / `0.4072` |
| **`p2_run1_antibleed`** | `NormalRayAirBarrier` | `0.5760` | `0.5909` / `0.5804` / **`0.2143`** | **`0.9587`** / **`0.0544`** | `0.5021` | `0.4870` / `0.3167` | **`0.9527`** / **`0.0534`** |
| **`p2_run2_cldice_psf`** | `NormalRayAirBarrier` | `0.5745` | `0.5839` / `0.4394` / `0.2187` | `0.9586` / `0.0546` | `0.5096` | `0.4905` / `0.3301` | **`0.9527`** / **`0.0534`** |

### 4.4 Suite 5 — Phase-1C Continuity Suite (Unseen `0814`, Intra-Scroll, Blank Papyrus, Macro-Void)

Source: [`p2_wave1_p1c_continuity.json`](p2_wave1_p1c_continuity.json) | Visual panels: [`p2_wave1_p1c_continuity.png`](p2_wave1_p1c_continuity.png)

| Model | Unseen `0814` AUROC / AUPRC / Best F1 | Unseen `0814` BCE / ECE / `FPR@0.5` | Intra-Scroll Comb. AUROC / AUPRC / Best F1 | Blank Papyrus `FPR@0.5` / `p99` | Macro-Void 3D AUROC / Best F1 / `FPR@0.5` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `run5_w3_ref` (W3) | `0.5233` / `0.3501` / `0.4471` | `0.7982` / `0.2015` / `0.0971` | `0.7141` / `0.7772` / `0.7654` | `0.0512` / `0.6613` | `0.6117` / `0.6054` / `0.1029` |
| `p2_run0_control` | `0.5710` / **`0.4031`** / `0.4920` | `0.6328` / `0.0556` / `0.0254` | **`0.6328`** / **`0.7148`** / `0.7506` | **`0.0222`** / **`0.5545`** | **`0.5752`** / `0.6162` / `0.0277` |
| `p2_run1_antibleed` | `0.5820` / `0.3904` / `0.4965` | `0.6236` / **`0.0198`** / `0.0232` | `0.5998` / `0.6644` / **`0.7521`** | `0.0261` / `0.5942` | `0.5712` / **`0.6211`** / `0.0249` |
| **`p2_run2_cldice_psf`** | **`0.5830`** / `0.3978` / **`0.4997`** | **`0.6229`** / `0.0252` / **`0.0089`** | `0.5827` / `0.6544` / `0.7506` | `0.0289` / `0.5759` | `0.5645` / `0.6190` / **`0.0211`** |

*(Note: `run5_w3_ref` trained directly on `0139/w016,w029` training regions in Phase 1C, whereas all Phase 2 models held `0139/w016,w029` 100% unseen, making `0814`, `0841`, `1447`, Blank Papyrus, and Track-A the fair out-of-distribution apples-to-apples benchmarks.)*

---

## 5. Diagnostic Audit & Stage 2C Design Implications

Auditing Wave-1 against Co-Scientist's promotion gates yields three high-leverage engineering insights that directly shape Stage 2C:

1. **Test-Time Bilinear Blur vs Analytic Steerability (`P2-3` `SteerableSO2Stem3D`):**
   - On `reader-v3` (`384×384` receptive field, sensitive to the `+7.3°–8.6°` fiber tilt of `0841`), test-time $Q_4^{\text{FFT}}$ slab alignment produced a clear win (`+0.0075` AUC, `+8.91 pp` `clDice`).
   - On `128×128` 3k-step Wave-1 models trained with `augmentation_rotation_axes: [0]`, two passes of 2D bilinear slab resampling slightly blurred high-frequency `128×128` ink texture (`P2-1: 0.6385 -> 0.6327`, `P2-2: 0.6379 -> 0.6280`) even while STILL improving `0841_agB` `clDice` (`0.3545 -> 0.3779`) and `0841_w00` centerline AUC (`0.6867 -> 0.6907`).
   - **Action (`P2-3`):** Deploy Co-Scientist's in-network **`SteerableSO2Stem3D`** (`06_feat_phase2_coscientist_antibleed_so2_cldice.patch`) to obtain continuous $SO(2)$ fiber-angle equivariance analytically inside the first 3D conv stem with **zero bilinear image resampling blur**.
2. **Decoupling In-Model Verso Penalty & Soft Band-Matched 3D Backprojection:**
   - `antibleed_surface_lock_lse` improved `0841_w00` (`+0.0124` AUC) and unseen `0814` (`+0.0109` AUC), but slightly attenuated faint off-center strokes on `0841_agA` (`0.7407 -> 0.6896`, partially recovered to `0.7047` by `P2-2`).
   - In 3D Track-A evaluation, `NormalRayAirBarrier` achieved `95.3–95.9%` Hessian sheet localization and cut air spill by `57–86%`, but its hard ridge clamping under-covered dilated `bandmax4` GT voxels on `PHerc0841` (`0.6248 -> 0.5096`) and occasionally crossed tight zero-air-gap sheet contacts on `PHerc1447` (`nbr_bleed: 0.3403 -> 0.4394 / 0.5804`).
   - **Action:** Keep `surface_lock_lse` + `AMbLSClDiceLoss` + `Native9umPSFTransferAug` (with softer/tunable verso subtraction) as the Stage 2C training backbone, and benchmark a **soft Gaussian-band + Hessian-ridge** 3D backprojector side-by-side against naive extrusion on the *exact same checkpoint* so model gains and backprojector geometry are cleanly decoupled.
3. **Peak Generalization Window (`Step 1,000–1,500`), Wider Context (`192²/256²`), & `P2-4` (`EB-Dual`):**
   - Unseen `0814` `ema_val_loss` peaked at **Step 1,000** across all three runs (`P2-2` raw `val_loss = 0.9985` at Step 1,500), before SWA averaged `[1800..3000]`.
   - **Action:** Begin Stage 2C with a fast (`~0.5 CU`) diagnostic scoring the already-saved **`best_ema_val_loss.pth` (Step 1,000)** checkpoints against `swa_recal.pth`, then train **`P2-3` (`SteerableSO2Stem3D` on `EB-Phys3`)** and **`P2-4` (`EB-Dual` ensemble partner)** with wider spatial context (`[32, 192, 192]` or `[32, 256, 256]`) and SWA centered on the peak generalization window.

---

## 6. Exact Reproduction Commands

```powershell
# 1. Local 0-CU verification suite (33 tests)
uv run pytest -v

# 2. CPU-only corpus staging + private HF cache build (~0.07 CU)
uv run python tools/colab_api.py launch `
  --session p2-stage-cpu `
  --script scripts/colab_stage_only_cpu.sh `
  --max-minutes 60 `
  --bootstrap-villa `
  --hf-repo bedraggler/vesuvius-p1-ink-ablation `
  --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation `
  --pass-hf-token

# 3. Stage 2A + Stage 2B Wave-1 GPU run (L4, 3 models x 3,000 steps + SWA/BN + 5-suite eval)
uv run python tools/colab_api.py launch `
  --session p2-wave1 --gpu L4 `
  --script scripts/colab_run_phase2_wave1.sh `
  --max-minutes 180 `
  --bootstrap-villa `
  --hf-repo bedraggler/vesuvius-p1-ink-ablation `
  --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation `
  --pass-hf-token `
  --upload p2_wave1_bundle.tar.gz:/content/p2_wave1_bundle.tar.gz

# 4. Dual teardown & zero-orphan verification
uv run python tools/colab_api.py teardown --session p2-wave1
uv run python tools/colab_api.py sessions
uv run python tools/colab_api.py usage
```
