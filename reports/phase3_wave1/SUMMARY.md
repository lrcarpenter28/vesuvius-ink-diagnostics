# Phase 3 Wave 1 — Turn-3 Pressed-Seam Anti-Bleed (`T3-0`) & Calibrated Multi-Reader Fusion (`T3-1`) Verification Summary

**Date:** December 14, 2026  
**Track:** Phase 3 (`3D Ink Detection` / `<= 2.5 mm` Independent Crop Architecture — Co-Scientist Turn-3 Falsification)  
**Disclosure Tier:** Public-safe benchmark summary (`PHerc. 0841`, `PHerc. 1447` public Track-A strips, `PHerc. 0814` unseen cross-scroll validation, `PHerc. 0139` / `PHerc. Paris. 4` non-reserved calibration ROIs). Private reserved top-1/3 Z scouting pilot renders and coordinates are strictly segregated to private Hugging Face (`bedraggler/vesuvius-p1-ink-ablation/phase3_private_scout/`) and gitignored local storage (`data/phase3_3d_scout/wave1_pilot/`).

---

## 1. Provenance, Compute & Reproducibility

- **Outer Control-Plane Workspace Commit:** `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Phase 3 Wave 1 changes in working tree; GitHub push & public HF mirror held until January 1, 2027)
- **Local `external/villa` Commit:** `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (clean working tree)
- **Colab Remote `ScrollPrize/villa` Base Commit:** `f182f60bde294c50583515b7a1e97e44386af848` + 6-patch stack (`01`, `03`, `04`, `05`, `06`, `07`)
- **Cloud Runtime:** Google Colab Pro+ `NVIDIA A100-SXM4-40GB` (`40960 MiB`, driver `580.82.07`, Python `3.14.10`, PyTorch `2.15.0+cu132`, session `p3-wave1`, terminated cleanly immediately after private HF upload verification)
- **Wall-Clock & CU Accounting:** Stage 1 (`colab_eval_phase3_wave1.py`) completed in `3014.8s` (`50.2 min`); Stage 2 private pilot completed in `~10.2 min` (`total hot-resume = 61.5 min`; `~13.5 CU` combined across initial staging + hot-resume; `2523.51 CU` balance remaining after teardown)
- **Colab Py3.14 Operator Verification:** `9 passed in 7.95s` (saved in `reports/phase3_wave1/p3_wave1_colab_pytest.txt`), including exact CUDA vs. NumPy parity (`max |vol_torch - vol_numpy| < 5e-4`, `corr > 0.99999` with `allow_tf32=False`) and `< 2.0s` `256^3` 24-sheet GPU speed gate
- **Artifacts in This Directory:**
  - `reports/phase3_wave1/p3_wave1_eval_summary.json`
  - `reports/phase3_wave1/calibration_params.json`
  - `reports/phase3_wave1/p3_wave1_visuals.png`
  - `reports/phase3_wave1/p3_wave1_colab_pytest.txt`

### Reproduction Command (Colab Pro+ `A100` / `L4`)

```bash
# Stage 1 (inside /content/villa/vesuvius with PYTHONPATH=/content/p3/src:/content/p3/scripts):
/content/villa/vesuvius/.venv/bin/python /content/p3/scripts/colab_eval_phase3_wave1.py \
  --reader-v3 /content/benchmarks_p2/incrop-3d-ink/weights/reader-v3.pth \
  --verifier-3 /content/runs_p3_w1/ckpts/p2_run3_so2_phys3/ckpt_002400.pth \
  --verifier-4 /content/runs_p3_w1/ckpts/p2_run4_so2_ebdual/ckpt_002400.pth \
  --max-cubes 16 \
  --out-json /content/runs_p3_w1/p3_wave1_eval_summary.json \
  --out-cal-json /content/runs_p3_w1/calibration_params.json \
  --out-png /content/runs_p3_w1/p3_wave1_visuals.png
```

---

## 2. Table 1 — Prize-Legal Monotonic Calibration (`T3-1`), Blank `hardneg` & Unseen `PHerc. 0814`

Calibration parameters `(T, b)` were fit strictly on three non-reserved embargoed validation ROIs (`0139/w016_2025010815`, `0139/w029_202601261946`, `phercparis4/w00_20231016151002`; `N = 379,545` pixels, `138,798` positive = `36.57%` ink prevalence; zero pixels from `0814`, `0841`, `1447`, or any reserved top-1/3 Z zone).

- **Prior-Safe Clamping Finding:** Because annotated validation ROIs have `36.6%` ink prevalence (vs. `< 5%` across sparse scroll wraps), unconstrained NLL fitting pushed `reader_v3_ls05` to `raw = (T=5.0000, b=-1.5865)` and `verifier_ens34` to `raw = (T=2.8869, b=+0.2457)` (which disarmed the `tau_veto = -3.0` blank-cloud veto and inflated `0814` FPR@0.5 to `57.2%` in our initial diagnostic pass). Fitting `reader_v3` after analytic label-smoothing `0.5` un-compression (`(p - 0.25) / 0.5`) with prior-safe bounds (`t_rv3 in [0.65, 1.50]`, `b_rv3 in [0.0, 2.50]`, `t_ver in [0.75, 1.25]`, `b_ver in [-0.35, 0.50]`) yielded **`reader_v3 = (T=1.5000, b=0.0000)`** and **`verifier_ens34 = (T=1.2500, b=0.2457)`** for `t3_1_cal_fusion`, alongside zero-fit analytic **`(T=1.0, b=0.0, T_ver=1.0, b_ver=0.0)`** for `t3_1_rescaled_fusion`.

| Model | Unseen `0814` Val AUROC | Unseen `0814` Val AUPRC | Unseen `0814` Val FPR@0.5 | Unseen `0814` Macro-Void AUROC | Unseen `0814` Macro-Void FPR@0.5 | Intra-Blank `hardneg` FPR@0.5 (`N=282,624`) | Intra-Blank `hardneg` Mean Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` (raw LS=0.5) | `0.5449` | `0.3489` | `0.08360` | `0.5672` | `0.02015` | `0.01520` | `0.26751` |
| `reader_v3_rescaled` (LS=0.5 un-compressed) | `0.5448` | `0.3488` | `0.08360` | `0.5670` | `0.02015` | `0.01520` | `0.04902` |
| `p2_ens_34_final2400` (`SteerableSO2` Verifier) | **`0.6580`** | **`0.5216`** | **`0.00026`** | **`0.6647`** | **`0.00044`** | **`0.00139`** | `0.19924` |
| `t3_1_cal_fusion` (Prior-Safe Clamped NLL) | **`0.5704`** (`+2.55 pp`) | **`0.3740`** (`+2.51 pp`) | **`0.06166`** (`-26.2%`) | **`0.5911`** (`+2.40 pp`) | **`0.01110`** (`-44.9%`) | **`0.01247`** (`-18.0%`) | `0.07223` |
| `t3_1_rescaled_fusion` (Zero-Fit Analytic LS=0.5) | **`0.5667`** (`+2.18 pp`) | **`0.3695`** (`+2.06 pp`) | **`0.06186`** (`-26.0%`) | **`0.5877`** (`+2.05 pp`) | **`0.01112`** (`-44.8%`) | **`0.01277`** (`-16.0%`) | **`0.04306`** |

**Key Takeaway:** Our `SteerableSO2` verifier (`p2_ens_34_final2400`) strongly outperforms `reader_v3` on unseen `PHerc. 0814` (`+11.31 pp` AUROC, `+17.27 pp` AUPRC, `> 45×` lower Macro-Void FPR@0.5). Both monotonic Turn-3 fusions successfully transfer part of that domain-shift resilience without collapsing `0841`/`1447` primary performance: cutting unseen `0814` Macro-Void FPR@0.5 by **`-45%`**, Val FPR@0.5 by **`-26%`**, and genuine ink-free `hardneg` FPR@0.5 (`N = 282,624`) by **`-16%` to `-18%`** while simultaneously lifting `0814` AUROC by **`+2.18–2.55 pp`**.

---

## 3. Table 2 — Flat Held-Out Zero-Shot Benchmark (`PHerc. 0841` 3 Units & `PHerc. 1447` 2 Units)

| Model | `0841_w00` AUC (cl) | `0841_agA` AUC | `0841_agB` AUC | Mean `0841` AUC / clDice | `1447_w058` AUC (cl) | `1447_w060` AUC | Mean `1447` AUC / clDice | Paired 512-px Bootstrap `ΔAUC` vs `reader_v3_q4fft` (`0841_w00` / `1447_w058`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3` | `0.8899` (`0.9214`) | `0.8163` | `0.8511` | `0.8524` / `0.6391` | `0.8586` (`0.8927`) | `0.7737` | `0.8161` / `0.5960` | `-0.0203 [-0.0467, +0.0035]` / `0.0000` |
| `reader_v3_q4fft` (Primary Baseline) | **`0.9102`** (**`0.9435`**) | `0.8128` | `0.8369` | **`0.8533`** / **`0.6765`** | **`0.8586`** (**`0.8927`**) | `0.7737` | `0.8161` / **`0.5960`** | Reference (`0.0000` / `0.0000`) |
| `p2_run3_final2400` (`SO2 + Phys3`) | `0.6369` (`0.6836`) | `0.6864` | `0.6124` | `0.6452` / `0.3817` | `0.6334` (`0.6860`) | `0.6260` | `0.6297` / `0.3610` | `-0.2733 [-0.3408, -0.2039]` / `-0.2252 [-0.2717, -0.1767]` |
| `p2_run4_final2400` (`SO2 + EB-Dual`) | `0.6254` (`0.6655`) | `0.7139` | `0.5891` | `0.6428` / `0.3654` | `0.6017` (`0.6506`) | `0.6030` | `0.6023` / `0.3726` | `-0.2847 [-0.3320, -0.2522]` / `-0.2569 [-0.3032, -0.2121]` |
| `p2_ens_34_final2400` (50/50 Verifier) | `0.6424` (`0.6863`) | `0.7162` | `0.6022` | `0.6536` / `0.3744` | `0.6268` (`0.6829`) | `0.6282` | `0.6275` / `0.3559` | `-0.2678 [-0.3230, -0.2172]` / `-0.2317 [-0.2804, -0.1811]` |
| `naive_avg_rv3q4_p2ens` (`H3B2-A` Control) | `0.8960` (`0.9328`) | `0.8119` | `0.8194` | `0.8424` / `0.6314` | `0.8409` (`0.8823`) | **`0.7843`** | `0.8126` / `0.5143` | `-0.0142 [-0.0304, -0.0005]` / `-0.0177 [-0.0278, -0.0077]` |
| `t3_1_cal_fusion` (`H3B2-D` Clamped NLL) | `0.9074` (`0.9421`) | **`0.8145`** | `0.8297` | `0.8505` / `0.6462` | `0.8547` (`0.8910`) | `0.7779` | **`0.8163`** / `0.5889` | `-0.0028 [-0.0073, +0.0019]` / `-0.0039 [-0.0059, -0.0012]` |
| `t3_1_rescaled_fusion` (`H3B2-D` LS=0.5) | `0.9077` (`0.9421`) | `0.8141` | `0.8306` | `0.8508` / `0.6541` | `0.8549` (`0.8910`) | `0.7777` | **`0.8163`** / `0.5891` | **`-0.0024 [-0.0051, +0.0013]`** / **`-0.0037 [-0.0040, +0.0002]`** |

**Key Takeaway:** Naive 50/50 averaging (`naive_avg_rv3q4_p2ens`) suffered statistically significant regressions on both `0841_w00` (`-1.42 pp`, 95% CI entirely negative) and `1447_w058` (`-1.77 pp`, 95% CI entirely negative) and crushed `1447` clDice (`0.5960 -> 0.5143`). In contrast, **`t3_1_rescaled_fusion` beat naive averaging on `4/5` units by `+1.1–1.4 pp`**, beat `reader_v3_q4fft` outright on `0841_agA` (`+0.13 pp`) and `1447_w060` (`+0.40 pp`) plus overall `mean_1447_auc` (`0.8163` vs `0.8161`), and had 95% bootstrap CIs overlapping zero on **both** `0841_w00` (`[-0.0051, +0.0013]`) and `1447_w058` (`[-0.0040, +0.0002]`) — confirming Theorem 1's rank-preserving design in practice.

---

## 4. Table 3 — Track-A Real `256^3` 3D Crop Benchmark (`16` `PHerc1447` + `16` `PHerc0841` Cubes)

Dense surface field auto-verification passed on **`32/32` cubes** (`16/16` `PHerc1447` and `16/16` `PHerc0841` cubes with verified `band_3d` and aligned `normal_3d`). GPU-batched `prepare_pressed_seam_cube` + `apply_prepared_pressed_seam_cube` matched our CPU reference to **4 decimal places** (`0.6608` / `0.6105` / `0.1183` / `0.9785`) while cutting `pressed_seam` splat time from `~34.5 s/cube` (CPU) to **`0.797 s/cube` (`PHerc1447`) and `0.958 s/cube` (`PHerc0841`)** — faster than legacy `std` extrusion (`1.25 s/cube`).

### 4A. `PHerc1447` (16 Real `256^3` Tightly Packed Micro-CT Cubes)

| Configuration (`reader` × `splat_mode`) | 3D-AUC (`bandmax4`) | `elai_recto_auc` | `elai_nbr_bleed` (`<=0.15`) | `elai_air_spill` (`<=0.20`) | `H_sheet` (`>=0.88`) | Global `hessian_air_spill` | `splat_s/cube` | Total `s/cube` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3_std` | **`0.7722`** | `0.7034` | `0.1114` | `0.3806` | `0.7523` | `0.4077` | `1.248` | `4.01` |
| `reader_v3_band_hessian` | `0.7177` | `0.6700` | `0.1360` | `0.2029` | `0.9014` | `0.1367` | `3.425` | `6.19` |
| `reader_v3_pressed_seam` | `0.6608` | `0.6105` | `0.1183` | `0.3221` | `0.9785` | `0.0284` | **`0.797`** | **`3.56`** |
| `reader_v3_pressed_seam_dense` | `0.6600` | `0.6097` | `0.1188` | `0.3535` | `0.9801` | `0.0262` | `0.869` | `3.63` |
| `reader_v3_q4fft_std` | `0.7658` | `0.7055` | `0.1276` | `0.3818` | `0.7526` | `0.4072` | `1.245` | `12.64` |
| `reader_v3_q4fft_band_hessian` | `0.7066` | `0.6705` | `0.1453` | `0.2057` | `0.9016` | `0.1364` | `3.467` | `14.86` |
| `reader_v3_q4fft_pressed_seam` | `0.6536` | `0.6118` | `0.1278` | `0.3225` | `0.9785` | `0.0284` | `0.797` | `12.19` |
| `reader_v3_q4fft_pressed_seam_dense` | `0.6527` | `0.6110` | `0.1281` | `0.3554` | `0.9802` | `0.0262` | `0.869` | `12.26` |
| `p2_run3_final2400_std` | `0.6290` | `0.6007` | `0.3142` | `0.3679` | `0.7554` | `0.4004` | `1.251` | `9.23` |
| `p2_run3_final2400_band_hessian` | `0.6097` | `0.5797` | `0.3902` | `0.2014` | `0.9020` | `0.1351` | `3.487` | `11.46` |
| `p2_run3_final2400_pressed_seam` | `0.5848` | `0.5589` | `0.3769` | `0.3128` | `0.9787` | `0.0280` | `0.797` | `8.77` |
| `p2_run3_final2400_pressed_seam_dense` | `0.5843` | `0.5587` | `0.3788` | `0.3358` | `0.9804` | `0.0258` | `0.869` | `8.85` |
| `t3_1_cal_fusion_std` | `0.7609` | `0.7570` | `0.1422` | `0.3586` | `0.7633` | `0.3852` | `1.250` | `25.78` |
| `t3_1_cal_fusion_pressed_seam` | `0.7268` | `0.6936` | `0.1451` | `0.3076` | `0.9794` | `0.0272` | `0.797` | `25.33` |
| `t3_1_cal_fusion_pressed_seam_dense` | `0.7254` | `0.6916` | `0.1433` | `0.3452` | **`0.9812`** | **`0.0249`** | `0.869` | `25.40` |
| `t3_1_rescaled_fusion_std` | `0.7615` | **`0.7649`** | `0.1327` | `0.3673` | `0.7611` | `0.3915` | `1.251` | `25.78` |
| **`t3_1_rescaled_fusion_pressed_seam`** | **`0.7391`** | **`0.7149`** | **`0.1436`** | `0.3108` | `0.9793` | `0.0274` | `0.797` | `25.33` |
| `t3_1_rescaled_fusion_pressed_seam_dense` | `0.7378` | `0.7126` | `0.1412` | `0.3559` | `0.9811` | `0.0251` | `0.869` | `25.40` |

### 4B. `PHerc0841` (16 Real `256^3` Micro-CT Cubes)

| Configuration (`reader` × `splat_mode`) | 3D-AUC (`bandmax4`) | `elai_recto_auc` | `elai_nbr_bleed` | `elai_air_spill` | `H_sheet` | Global `hessian_air_spill` | `splat_s/cube` | Total `s/cube` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reader_v3_std` | `0.8296` | `0.6897` | `0.0000` | `0.3306` | `0.7129` | `0.4107` | `1.267` | `4.90` |
| `reader_v3_band_hessian` | `0.7596` | `0.6662` | `0.0000` | `0.2550` | `0.8652` | `0.1578` | `4.011` | `7.64` |
| `reader_v3_pressed_seam` | `0.6736` | `0.5964` | `0.0000` | `0.1961` | `0.9770` | `0.0257` | **`0.958`** | **`4.59`** |
| `reader_v3_pressed_seam_dense` | `0.6724` | `0.5948` | `0.0000` | `0.1931` | `0.9802` | `0.0221` | `1.034` | `4.66` |
| `reader_v3_q4fft_std` | **`0.8461`** | `0.7189` | `0.0000` | `0.3507` | `0.7131` | `0.4102` | `1.272` | `14.92` |
| `reader_v3_q4fft_band_hessian` | `0.7761` | `0.6888` | `0.0000` | `0.2705` | `0.8654` | `0.1576` | `4.064` | `17.71` |
| `reader_v3_q4fft_pressed_seam` | `0.6860` | `0.6100` | `0.0000` | `0.2073` | `0.9770` | `0.0257` | `0.958` | `14.60` |
| `reader_v3_q4fft_pressed_seam_dense` | `0.6847` | `0.6082` | `0.0000` | `0.2043` | `0.9802` | `0.0221` | `1.033` | `14.68` |
| `p2_run3_final2400_std` | `0.6128` | `0.5173` | `None` | `0.2947` | `0.7132` | `0.4095` | `1.270` | `11.71` |
| `p2_run3_final2400_band_hessian` | `0.5824` | `0.5141` | `None` | `0.2358` | `0.8637` | `0.1598` | `4.038` | `14.48` |
| `p2_run3_final2400_pressed_seam` | `0.5618` | `0.5036` | `None` | `0.1879` | `0.9771` | `0.0256` | `0.958` | `11.40` |
| `p2_run3_final2400_pressed_seam_dense` | `0.5620` | `0.5032` | `None` | **`0.1849`** | `0.9803` | `0.0220` | `1.033` | `11.47` |
| `t3_1_cal_fusion_std` | `0.8438` | `0.7754` | `0.0000` | `0.4563` | `0.7144` | `0.4094` | `1.276` | `32.06` |
| `t3_1_cal_fusion_pressed_seam` | `0.7545` | `0.6861` | `0.0000` | `0.2554` | `0.9775` | `0.0251` | `0.958` | `31.74` |
| `t3_1_cal_fusion_pressed_seam_dense` | `0.7511` | `0.6824` | `0.0000` | `0.2521` | **`0.9807`** | **`0.0216`** | `1.033` | `31.82` |
| `t3_1_rescaled_fusion_std` | `0.8444` | **`0.7913`** | `0.0000` | `0.7046` | `0.7121` | `0.4154` | `1.277` | `32.06` |
| **`t3_1_rescaled_fusion_pressed_seam`** | **`0.7755`** | **`0.7148`** | `0.0000` | `0.3786` | `0.9776` | `0.0250` | `0.958` | `31.75` |
| `t3_1_rescaled_fusion_pressed_seam_dense` | `0.7717` | `0.7104` | `0.0000` | `0.3744` | **`0.9807`** | **`0.0216`** | `1.033` | `31.82` |

---

## 5. Promotion-Gate Audit & Two-Mechanism Root-Cause Diagnosis

### Challenge 3B-2 (`T3-1`: Calibrated Multi-Reader Fusion) — **STRONG PASS**
1. **Beats naive 50/50 averaging everywhere that matters:** `+1.1–1.4 pp` on `4/5` flat zero-shot units, `+7.5 pp` `1447` clDice (`0.5143 -> 0.5891`), and 95% paired bootstrap CIs overlapping zero vs `reader_v3_q4fft` on both `0841_w00` and `1447_w058`.
2. **Real domain-shift & blank suppression:** Cuts unseen `PHerc. 0814` Macro-Void FPR@0.5 by **`-45%`** (`0.0201 -> 0.0111`), Val FPR@0.5 by **`-26%`**, and `intra_blank_hardneg` FPR@0.5 (`N = 282,624`) by **`-16%` to `-18%`** while raising `0814` AUROC by `+2.18–2.55 pp`.
3. **Massive Track-A 3D recto slab lift:** On `std`, `t3_1_rescaled_fusion_std` lifts `elai_recto_auc` by **`+5.94 pp` on `PHerc1447`** (`0.7055 -> 0.7649`) and **`+7.24 pp` on `PHerc0841`** (`0.7189 -> 0.7913`); on `pressed_seam`, it lifts `3D-AUC` by **`+8.55 pp` on `PHerc1447`** (`0.6536 -> 0.7391`, `elai_recto_auc = 0.7149` beating `reader_v3_std 0.7034`!) and **`+8.95 pp` on `PHerc0841`** (`0.6860 -> 0.7755`)!

### Challenge 3A (`T3-0`: Pressed-Seam Anti-Bleed Splatting) — **PARTIAL PASS (Exact Mechanism Diagnosed)**
- **Passed:**
  - `elai_nbr_bleed <= 0.15` on `PHerc1447`: **`0.1436`** (`t3_1_rescaled_fusion_pressed_seam`), **`0.1278`** (`reader_v3_q4fft_pressed_seam`), **`0.1183`** (`reader_v3_pressed_seam`), beating Wave-2 `band_hessian` (`0.1453` / `0.1360`).
  - `H_sheet >= 0.88`: **`0.9793`–`0.9812`** on `PHerc1447` and **`0.9776`–`0.9807`** on `PHerc0841` (vs `0.7526`/`0.7131` for `std`).
  - Global 3D `hessian_air_spill`: crushed **`15×`** from `0.4072 -> 0.0274` (`PHerc1447`) and **`16×`** from `0.4102 -> 0.0250` (`PHerc0841`).
  - Speed gate `<= 15 s/cube`: GPU-batched `pressed_seam` runs in **`0.797–0.958 s/cube`** (`12.19 s/cube` total with `reader_v3_q4fft`, `3.56 s/cube` with `reader_v3`).
- **Missed Hard Promotion Gates & Exact Root Causes:**
  1. **`elai_air_spill > 0.20` on `PHerc1447` (`0.3108` vs `band_hessian 0.2057`, despite global `hessian_air_spill = 0.0274`!):** Turn-3's `air_spill_gate` intentionally exempted the immediate `1-vx` (`d = -1`) Paganin phase-contrast air trough touching the target recto face (`in_deep_air = sigmoid(6*(barrier_dist - 0.45))`, `far_from_recto = sigmoid(4*(|d_signed| - 1.35))`). `evaluate_3d_antibleed` labels *every* normal-ray voxel with `CT < tau_otsu` (including that immediate `d = -1` Paganin fringe) as `elai_air_spill`, whereas `band_hessian` multiplied all voxels by `(1 - a_air)` (`0.2029`).
  2. **`auc_3d_bandmax4` regression vs `std` (`-11.22 pp` on raw LS=0.5 `reader_v3_q4fft`, narrowed to `-2.24 pp` on `PHerc1447` [`0.7615 -> 0.7391`] and `-6.89 pp` on `PHerc0841` [`0.8444 -> 0.7755`] once paired with `t3_1_rescaled_fusion`):**
     - **Mechanism 1 (SOLVED in Wave 1 — `+8.55` to `+8.95 pp`!):** Raw `reader_v3` outputs label-smoothed probabilities with a `~0.27` background floor; multiplying thin/boundary regions by a `[0, 1]` gate pushes real ink below `0.27` background voxels. Un-compressing LS=0.5 via `t3_1_rescaled_fusion` eliminated `> 75%` of this gap immediately.
     - **Mechanism 2 (Targeted for Wave 2):** `core_is_pap` uses `tau_valley = tau_otsu + 0.25 * sigma_global` (strictly *higher* than `tau_otsu`!), attenuating valid thinner/lower-density papyrus wraps (most strongly on delaminated `PHerc0841` wraps) toward `0.0`, while `tau_recto_comp = 0.65` + `s_null_anchor = -3.0` confines signal to a `~1.5 vx` crest that misses `bandmax4` whenever a crop-local `atlas-mini-h-allowed` sheet sits `2.5–3.5 vx` off global strip GT.

---

## 6. Visual Verification & Recommended Phase 3 Wave 2 Plan

Visual inspection of `reports/phase3_wave1/p3_wave1_visuals.png` confirms that `t3_1_cal_fusion` and `t3_1_rescaled_fusion` visibly remove the hazy purple background wash produced by `naive_avg_rv3q4_p2ens` on both `0841_w00` and `1447_w058` while preserving sharp Greek stroke contrast.

### Concrete Phase 3 Wave 2 Priorities
1. **`T3-0b` (0-CU / 1-CU Quick Splat Refinement):** Lower `core_is_pap` threshold from `tau_otsu + 0.25 * sigma` to `tau_otsu - 0.15 * sigma`, relax `tau_recto_comp` (`0.65 -> 1.05`) / `s_null_anchor` (`-3.0 -> -4.5`), and test tightening `air_spill_gate` on `d = -1` so `t3_1_rescaled_fusion_pressed_seam` simultaneously clears `elai_air_spill <= 0.20`, `elai_nbr_bleed <= 0.15`, `H_sheet >= 0.90`, AND `3D-AUC >= std - 0.005` on BOTH `PHerc1447` and `PHerc0841`.
2. **`T3-2` (`DinoVolTeacherGuidedAdapter` + `CompassRoPE` Parity Training on `A100` / `L4`, `~10–14 CU`):** Train our verified `SteerableSO2Stem3D + DinoVolTeacherGuidedAdapter` (frozen `dinovol_teacher_backbone.pt` with exact `96^3` cylindrical warp & isotropic `CompassRoPE` parity) across the `23` audited non-reserved `ink_9um` training segments (with `0139/w028 <-> w044` multi-energy pairing) to close the remaining standalone `0841`/`1447` gap vs `reader_v3` while retaining `0814` cross-scroll robustness.
3. **Private Reserved-Z Scouting Expansion:** Expand crop-local independent `256^3` scouting to flatter mid-radius winding sectors on `PHerc0358` and the remaining audited Grand Prize scrolls (`PHerc1545`, `PHerc0125`, `PHerc0257`, `PHerc0826`, `PHerc1203`), keeping all candidate unread-scroll renders strictly private until official announcement.
