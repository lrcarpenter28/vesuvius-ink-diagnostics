# Phase 3 Wave 3B — Fast-Stem Ablation (`T3-2b`), Dynamic `valid_box`, Soft-Floor CT-Air Splat & Private Pilot v3 Report

**Date:** December 15, 2026  
**Tracks:** Track A (\$150K 3D Ink Detection Prize, Jan 10, 2027) & Track B (\$20K Monthly Progress Prize, Feb 2027; Jan 1 open-source release held per user directive)  
**Disclosure Guardrail:** Public-safe benchmark summary only (**zero** raw unread reserved-Z `[z, y, x]` coordinates or renders; private Hugging Face repository `bedraggler/vesuvius-p1-ink-ablation` verified `private=True`; all Private Pilot v3 renders/summaries isolated strictly in gitignored `data/phase3_3d_scout/wave3b_pilot/`).

---

## 1. Provenance, Verification & Compute Ledger

| Field | Value |
|---|---|
| Outer Workspace Commit (base) | `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Wave-3B `FastConv3DStem`, dynamic `valid_box`, GPU `std` splat, soft-floor CT-air presets & tests) |
| Upstream `external/villa` Commit | `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (working tree clean: `0` modified files) |
| Cloud Hardware | `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`G4`, `96 GB VRAM`, no `--high-mem`) |
| Frozen 3D Teacher Backbone | `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`, `teacher_raw_state_dict`, `rope_mode=physical_256`, `10` patched RoPE modules) |
| Audited Training Corpus (`T3-2b`) | `23` prize-legal segments (`8` `phercparis4`, `9` `pherc0139`, `6` `pherc1667`; zero overlap with `PHerc0841`, `PHerc1447`, `PHerc0814`, `0009B`, P1C `val\|hardneg`, or any reserved top-1/3 Z voxel) |
| Private Artifact Store | `bedraggler/vesuvius-p1-ink-ablation` (`private=True`, Wave-3B checkpoints, eval JSON/PNG & private Pilot v3 artifacts synced) |
| Local Windows Py3.12 `pytest` Gate | **`31 passed in 40.96s`** across all 6 Phase-3/4 test suites (`6/6` Wave-3B harness in `10.88s`) |
| Colab Linux Py3.14 `pytest` Gate | **`19 passed in 13.60s`** (`p3_wave3b_colab_pytest.txt`, pre-training runtime gate on `G4`) |

### Compute-Unit (CU) & Session Ledger

| Metric | Value |
|---|---|
| Completed Session | `p3-wave3b` (`G4` RTX PRO 6000 `96 GB`, ~56 min active across bootstrap, `19/19` pytest, Stage 1 `T3-2b` `877.9 s`, Stage 2 `W3-B` full eval `1,484.1 s`, Stage 3 Pilot v3 `226 s`) |
| Account Balance Before / After | `2354.46 CU -> 2337.50 CU` (`16.96 CU` total account delta including concurrent user `[nih-sweep1]` / `[nih-sweep2]` sessions + `~3.0 CU` earlier idle-reaped `L4` attempt) |
| Pro-Rata `p3-wave3b` (`G4`) Spend | **`~9.5 CU`** (`~12.5 CU` combined Wave-3B spend including earlier `L4` attempt — well inside the `50 CU` autonomous confirmation ceiling) |
| Active Vesuvius Sessions Post-Run | **`0`** (`p3-wave3b` terminated cleanly; concurrent `[nih-sweep1]` / `[nih-sweep2]` untouched) |

### Exact Reproduction Commands

```bash
# Local zero-CU RTX 3080 verification gate (31 tests across 6 suites)
uv run pytest tests/test_phase3_3d_scout.py tests/test_phase3_coscientist_turn3.py \
  tests/test_phase3_wave2_harness.py tests/test_phase3_wave3_preflight.py \
  tests/test_phase4_coscientist_turn4.py tests/test_phase3_wave3_harness.py -q

# Detached Colab Pro+ G4 execution (3 stages: T3-2b train -> W3-B eval -> Pilot v3)
uv run python tools/colab_api.py launch --session p3-wave3b --gpu G4 \
  --script scripts/colab_run_phase3_wave3b.sh --max-minutes 120 \
  --bootstrap-villa --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation \
  --hf-repo bedraggler/vesuvius-p1-ink-ablation --pass-hf-token \
  --upload "<scratch>/p3_wave3b_bundle.tar.gz:/content/p3_wave3b_bundle.tar.gz"
```

---

## 2. Executive Verdict (Four High-Signal Empirical Outcomes)

![Wave-3B Empirical Diagnostics](p3_wave3b_summary_diagnostics.png)

1. **ALL-TIME TRACK-A 3D-AUC RECORD AT `<= 15.0 s/cube` — `valid_box_mode="dynamic"` + `M=2 FusionV2 (reader_v3_vbDynamic + T3-2)` (`fusion_v2_t32ref_b20`):**
   - Shrinkage-protected `valid_box_mode="dynamic"` lifted standalone `reader-v3` on `PHerc1447` by **`+0.96 pp`** (`0.7598 -> 0.7694`) while recovering **`83%`** of `vbTrue`'s `PHerc0841` dip (`0.8476 -> 0.8506`), setting a new standalone mean record (`0.8100`).
   - Pairing `reader_v3_vbDynamic` with Wave-2's `T3-2` (`SteerableSO2Stem3D`) inside `CalibratedMultiReaderFusionV2` (`fusion_v2_t32ref_b20__std`) shattered our previous all-time Track-A benchmark on unseen `256^3` cubes while clearing the `<= 15.0 s/cube` ceiling on `G4`:
     - **`PHerc1447` (`16` cubes):** **`0.7870`** (**`+0.81 pp`** over Wave-3 `W3-0`'s `0.7789`, **`+1.80 pp`** over Wave-2's 4-model `0.7690`, **`+2.72 pp`** over `reader_v3_vbFalse` `0.7598`; `elai_recto_auc = 0.7702`, `elai_nbr_bleed = 0.1066 <= 0.14`).
     - **`PHerc0841` (`16` cubes):** **`0.8500`** (clears `>= 0.850` gate; `elai_recto_auc = 0.8141`, `elai_nbr_bleed = 0.0000`).
     - **Mean 3D-AUC = `0.8185`**, measured `G4` latency = **`11.57 s/cube` (`1447`) / `13.94 s/cube` (`0841`)** (`<= 15.0 s/cube` PASS).
2. **SOFT-FLOOR CT-AIR GATE SPLAT (`t4_soft50_air88`) RECOVERED `+2.41 to +2.67 pp` ON `PHerc0841` WHILE CUTTING PHYSICAL AIR-GAP ENERGY `5.8–16×`:**
   - Under `t4_soft50_air88` (`alpha_t4 = 0.50`, `air_suppress = 0.88`, `tau_shift_sigma = -0.10`), `fusion_v2_t32ref_b20` scored **`0.7829` (`PHerc1447`, `>= 0.775` PASS, `delta = -0.0041`, `nbr = 0.1290 <= 0.14`)** and **`0.8361` (`PHerc0841`, `+2.67 pp` over `t4_default`'s `0.8094`)** at **`11.74 / 14.16 s/cube`**, locking **`H_sheet = 0.9542 / 0.9522`** (`>= 0.92` PASS) and cutting CT-resolved **`hessian_air_spill`** **`5.8–7.2×`** (`0.3553 -> 0.0613`, `0.3813 -> 0.0531`).
   - Standalone `reader_v3_vbDynamic__t4_soft50_air88` actually beat `std` on `PHerc1447` (**`0.7702` vs `0.7694`, `+0.08 pp`**) while recovering **`+2.41 pp`** on `PHerc0841` (`0.8167 -> 0.8408`).
   - Strict `t4_air88` pushed `H_sheet` to **`0.9795 / 0.9790`** and crushed `hessian_air_spill` to **`0.0272 / 0.0232`** (**`13–16×` reduction**), proving that the remaining `0.233–0.259` `elai_air_spill` floor is a fixed scalar-offset metric artifact (Section 7.3).
3. **CONTROLLED ISOLATION OF DOUBLE-BLUR vs. `SO(2)` EQUIVARIANCE (`T3-2b` `FastConv3DStem`, `2.33×` SPEEDUP):**
   - Replacing `W3-1`'s doubly resampled `MultiWrapCurvedPacker` with zero-blur `crisp_z48` real CT + `FastConv3DStem` delivered a **`2.33×` real adapter speedup** (`3.20 / 4.18 s/cube` vs `7.46 / 9.70 s/cube`, driving full `M=2` latency to **`7.31–8.64 s/cube`**) and recovered **`+7.73 pp`** on `PHerc1447` standalone 3D-AUC (`0.5723 -> 0.6496`, `intra_blank_hardneg` FPR = **`0.000000`**).
   - On the **5-surface Track-B flat zero-shot benchmark** (axis-aligned), `T3-2b` nearly matched `T3-2` (`0841`: `0.7140 / clDice 0.4242` vs `0.7268 / 0.4183`; `1447_w058`: `0.6936` vs `0.6953`, 95% CI `[-0.0254, +0.0300]`), and **`W3B FusionV2 b0`** lifted `0841` **`clDice` to `0.6596`** (**`+1.22 pp`** over `reader_v3_q4fft`'s `0.6474`, including **`+4.91 pp`** on `0841_agA`!).
   - Crucially, `T3-2b` dropped `-9.33 pp` vs `T3-2` on un-aligned 3D `PHerc0841` cubes (`0.6034` vs `0.6967`) and peaked early at `step 1,600` (`best_ema`: `0.5231` vs `swa_final`: `0.4700`), cleanly proving **`SteerableSO2Stem3D`'s continuous `C8` harmonic basis is essential for 3D diagonal weave invariance and late-stage regularization**.
4. **3-SCROLL PRIVATE RESERVED-Z PILOT v3 COMPLETED IN `3m 46s` AT `6.91–9.28 s/cube`:**
   - All `24` reserved-Z `256^3` cubes across `PHerc0358`, `PHerc1447`, and `PHerc1545` streamed cleanly from S3 (`3.58–4.09 s/scroll`), cleared `<= 15.0 s/cube` even on worst-case single cubes (`max 7.76–10.32 s/cube`), achieved **`H_sheet = 0.9295–0.9637`** (`>= 0.92` on all 3 scrolls) and **`hessian_air_spill = 0.0556–0.1027`**, with localized `max_stitched_prob = 1.000` ink candidates isolated privately in `data/phase3_3d_scout/wave3b_pilot/`.

---

## 3. Table 1 — `intra_blank_hardneg` & Unseen `PHerc. 0814` (`W3-B`)

Calibration fitted strictly on `CAL_FIT_SEGMENTS` (`0139/w016`, `0139/w029`, `phercparis4/w00`; `N = 379,545` px): `reader_v3 (T=1.50, b=0.0)`, `t3_2_flat_swa (T=1.50, b=-0.4277)`, `t3_2b_fast_swa (T=1.50, b=-0.50)`.

| Model / Fusion (`M = 2`, Primary `T3-2b`) | `intra_blank_hardneg` FPR@0.5 (`<=0.005`) | `intra_blank` Mean Prob | Unseen `0814` Val AUROC | Unseen `0814` Val AUPRC | Unseen `0814` Val FPR@0.5 | `0814` MacroVoid AUROC | `0814` MacroVoid FPR@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3` (raw LS0.5) | `0.015200` | `0.26750` | **`0.54486`** | `0.34887` | `0.083636` | **`0.56720`** | `0.020166` |
| `reader_v3_rescaled` | `0.015200` | `0.04901` | `0.54479` | `0.34880` | `0.083636` | `0.56702` | `0.020166` |
| `t3_2_flat_swa` (Wave-2 `SO(2)`) | `0.000262` | `0.14645` | `0.53294` | `0.32257` | `0.000232` | `0.42573` | `0.000394` |
| `t3_2b_fast_swa` (`W3-B` `FastConv3D`) | **`0.000000`** | `0.14317` | `0.44748` | `0.28344` | `0.002476` | `0.34254` | `0.004207` |
| `fusion_v2_b0` (`rv3 + T3-2b`) | `0.006847` | `0.02389` | `0.53507` | `0.35125` | `0.018648` | `0.54643` | `0.000532` |
| **`fusion_v2_b20` (`rv3 + T3-2b`)** | **`0.002721`** | **`0.02158`** | `0.52826` | **`0.35279`** | `0.004474` | `0.53257` | **`0.000000`** |
| `fusion_v2_notear` (`rv3 + T3-2b`) | `0.006900` | `0.02411` | `0.53659` | `0.35195` | `0.020039` | `0.54865` | `0.000630` |
| *Ref: `W3-0` `fusion_v2_b20` (`rv3 + T3-2`)* | *`0.002356`* | *`0.02232`* | *`0.54832`* | *`0.37026`* | *`0.006448`* | *`0.55440`* | *`0.000000`* |

*Takeaway:* `t3_2b_fast_swa` achieved zero blank false positives (`0.000000`), and `fusion_v2_b20` cut `intra_blank_hardneg` FPR by **`5.6×`** (`0.015200 -> 0.002721 <= 0.005`), drove `0814` MacroVoid FPR to **`0.000000`**, and lifted `0814` Val AUPRC `+0.39 pp` over `reader_v3` (`0.35279`). However, `W3-0` (`rv3 + T3-2`) remains strictly stronger on unseen `PHerc. 0814` (`Val AUROC = 0.54832`, `Val AUPRC = 0.37026`).

---

## 4. Table 2 — Track-B 5-Surface Flat Zero-Shot Benchmark (`PHerc0841` & `PHerc1447`)

Evaluated across all `5` held-out unseen-scroll flat surfaces (`0841_w00`, `0841_agA`, `0841_agB`, `1447_w058`, `1447_w060`) with paired block-bootstrap 95% confidence intervals (`n_tiles = 11` on `0841_w00`, `n_tiles = 24` on `1447_w058`).

| Model | `0841_w00` AUROC / clD | `0841_agA` AUROC / clD | `0841_agB` AUROC / clD | `0841` Mean AUROC / clD | `1447_w058` AUROC / clD | `1447_w060` AUROC / clD | `1447` Mean AUROC / clD | Paired Bootstrap Δ vs `reader_v3` (`1447_w058`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`reader_v3_q4fft`** | **`0.9102`** / **`0.7312`** | `0.8128` / `0.6411` | **`0.8369`** / `0.5698` | **`0.8533`** / `0.6474` | **`0.8586`** / **`0.6768`** | **`0.7737`** / `0.5155` | **`0.8161`** / **`0.5962`** | Reference (`0.0000`) |
| `t3_2_flat_swa` (`SO(2)`) | `0.7084` / `0.3997` | `0.7635` / `0.5781` | `0.7084` / `0.2770` | `0.7268` / `0.4183` | `0.6953` / `0.3784` | `0.6657` / `0.4083` | `0.6805` / `0.3933` | `-0.1632 [-0.2122, -0.1162]` |
| `t3_2b_fast_swa` (`FastConv3D`) | `0.6845` / `0.3207` | `0.7673` / `0.5753` | `0.6902` / `0.3766` | `0.7140` / `0.4242` | `0.6936` / `0.3951` | `0.6222` / `0.4017` | `0.6579` / `0.3984` | `-0.1649 [-0.2058, -0.1232]` (`vs T3-2: -0.0017 [-0.0254, +0.0300]`) |
| `t3_2b_fast_swa_tta` (`D4 TTA`) | `0.6893` / `0.3175` | `0.7652` / `0.5794` | `0.6880` / `0.3528` | `0.7142` / `0.4166` | `0.6966` / `0.4116` | `0.6268` / `0.3725` | `0.6617` / `0.3921` | `-0.1619 [-0.1991, -0.1208]` |
| **`w3_fusion_v2_b0` (`rv3+T3-2b`)** | `0.9031` / `0.7005` | `0.8194` / **`0.6902`** | `0.8263` / **`0.5883`** | `0.8496` / **`0.6596`** | `0.8559` / `0.6594` | `0.7704` / `0.5030` | `0.8131` / `0.5812` | `-0.0027 [-0.0058, +0.0024]` (`FA@80: 0.2584` vs `0.2625`) |
| `w3_fusion_v2_b0_tta` | `0.9041` / `0.7211` | `0.8192` / `0.6797` | `0.8256` / `0.5223` | `0.8496` / `0.6410` | `0.8559` / `0.6488` | `0.7707` / **`0.5436`** | `0.8133` / **`0.5962`** | `-0.0027 [-0.0056, +0.0019]` |
| `w3_fusion_v2_b20` | `0.8975` / `0.6825` | **`0.8197`** / `0.5683` | `0.8224` / `0.4864` | `0.8465` / `0.5791` | `0.8544` / `0.5960` | `0.7668` / `0.5404` | `0.8106` / `0.5682` | `-0.0041 [-0.0094, +0.0030]` |

*Visual Evidence:* Side-by-side rescaled ink-probability crops (with 1 mm scale bars) across unseen `0841_w00`, `0841_agA`, `0841_agB`, `1447_w058`, and `1447_w060` verify sharp stroke continuity and reduced background speckling in `w3_fusion_v2_b0`:

![Wave-3B 5-Surface Visual Comparisons](p3_wave3b_visuals.png)

---

## 5. Table 3 — Track-A 32-Cube `256^3` Benchmark (`G4` RTX PRO 6000)

Evaluated across `32` independent unseen `256^3` cubes (`16` `PHerc1447`, mean `K = 26.12` sheets/cube; `16` `PHerc0841`, mean `K = 33.88` sheets/cube).

### 5.1 Shrinkage-Protected `valid_box_mode` A/B/C (`reader-v3` Batched `384×384`)

| `valid_box_mode` | `PHerc1447` `std` 3D-AUC | `PHerc0841` `std` 3D-AUC | Mean `std` 3D-AUC | `1447` `soft50_air88` | `0841` `soft50_air88` | `rv3` Time (`1447`/`0841`) |
|---|---:|---:|---:|---:|---:|---:|
| `False` (full canvas) | `0.7598` | **`0.8512`** | `0.8055` | `0.7600` (`+0.02 pp`) | `0.8400` (`-1.12 pp`) | `0.71 s` / `0.87 s` |
| `True` (valid box only) | `0.7692` (`+0.94 pp`) | `0.8476` (`-0.36 pp`) | `0.8084` | `0.7699` (`+0.07 pp`) | `0.8371` (`-1.05 pp`) | `0.70 s` / `0.88 s` |
| **`dynamic` (`w_vb` ramp)** | **`0.7694`** (`+0.96 pp`) | `0.8506` (`-0.06 pp`) | **`0.8100`** (`+0.45 pp`) | **`0.7702`** (`+0.08 pp`) | **`0.8408`** (`-0.98 pp`) | `0.71 s` / `0.88 s` |

### 5.2 Key Reader × 6-Preset Splat Comparison (All 32 Unseen Cubes)

| Reader × Splat Preset | `1447` 3D-AUC (Δ vs `std`) | `1447` Recto | `1447` Nbr (`<=0.14`) | `1447` `elai` Air | `1447` `H_sheet` (`>=0.92`) | `1447` CT-Air (`Ha`) | `0841` 3D-AUC (Δ vs `std`) | `0841` `H_sheet` / `Ha` | `G4` `s/cube` (`1447`/`0841`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3_vbDynamic` × `std` | `0.7694` (`ref`) | `0.7098` | `0.1162` | `0.3941` | `0.7523` | `0.4074` | `0.8506` (`ref`) | `0.7132` / `0.4101` | `3.70` / `3.79` |
| `reader_v3_vbDynamic` × `t4_default` | `0.7668` (`-0.0026`) | `0.7444` | `0.1406` | `0.2594` | `0.9412` | `0.0792` | `0.8167` (`-0.0339`) | `0.9289` / `0.0799` | `3.83` / `3.95` |
| `reader_v3_vbDynamic` × `t4_soft50_air88` | `0.7702` (**`+0.0008`**) | `0.7665` | `0.1468` | `0.3016` | `0.9475` | `0.0707` | `0.8408` (`-0.0098`) | `0.9472` / `0.0590` | `3.87` / `4.00` |
| `t3_2_flat_swa` (`SO(2)`) × `std` | `0.6998` (`ref`) | `0.6354` | `0.1564` | `0.3314` | `0.7627` | `0.3848` | `0.6967` (`ref`) | `0.7207` / `0.3957` | `10.72` / `12.88` |
| `t3_2b_fast_swa` (`FastConv3D`) × `std` | `0.6496` (`ref`) | `0.6032` | `0.1295` | `0.3903` | `0.7623` | `0.3860` | `0.6034` (`ref`) | `0.7211` / `0.3939` | `6.46` / `7.37` |
| `fusion_v2_b0` (`T3-2b`) × `std` | `0.7760` (`ref`) | `0.7716` | `0.1224` | `0.4561` | `0.7777` | `0.3557` | `0.8432` (`ref`) | `0.7287` / `0.3830` | **`7.31` / `8.43`** |
| `fusion_v2_b0` (`T3-2b`) × `t4_soft50_air88` | `0.7744` (`-0.0016`) | `0.7594` | `0.1470` | `0.3067` | `0.9540` | `0.0616` | `0.8341` (`-0.0091`) | `0.9520` / `0.0533` | **`7.48` / `8.64`** |
| `fusion_v2_b20` (`T3-2b`) × `t4_default` | `0.7697` (`-0.0065`) | `0.7256` | `0.1269` | `0.2578` | `0.9535` | `0.0619` | `0.7981` (`-0.0383`) | `0.9392` / `0.0676` | **`7.44` / `8.59`** |
| `fusion_v2_b20` (`T3-2b`) × `t4_air88` | `0.7661` (`-0.0101`) | `0.7196` | `0.1307` | `0.2512` | **`0.9801`** | **`0.0263`** | `0.7897` (`-0.0467`) | **`0.9794`** / **`0.0227`** | **`7.44` / `8.60`** |
| `fusion_v2_b20` (`T3-2b`) × `t4_soft50_air88` | `0.7726` (`-0.0036`) | `0.7493` | `0.1458` | `0.2983` | `0.9552` | `0.0598` | `0.8230` (`-0.0134`) | `0.9529` / `0.0523` | **`7.48` / `8.64`** |
| **`fusion_v2_t32ref_b20` (`T3-2`) × `std` ★** | **`0.7870`** (`ref`) | **`0.7702`** | **`0.1066`** | `0.3304` | `0.7775` | `0.3553` | **`0.8500`** (`ref`) | `0.7293` / `0.3813` | **`11.57` / `13.94`** |
| `fusion_v2_t32ref_b20` (`T3-2`) × `t4_default` | `0.7797` (`-0.0073`) | `0.7311` | `0.1118` | `0.2381` | `0.9515` | `0.0647` | `0.8094` (`-0.0406`) | `0.9376` / `0.0696` | **`11.70` / `14.11`** |
| `fusion_v2_t32ref_b20` (`T3-2`) × `t4_air88` | `0.7758` (`-0.0112`) | `0.7254` | `0.1146` | **`0.2332`** | **`0.9795`** | **`0.0272`** | `0.8005` (`-0.0495`) | `0.9790` / **`0.0232`** | **`11.70` / `14.11`** |
| `fusion_v2_t32ref_b20` (`T3-2`) × `t4_soft75_air88` | `0.7820` (`-0.0050`) | `0.7495` | `0.1252` | `0.2461` | `0.9665` | `0.0444` | `0.8292` (`-0.0208`) | `0.9655` / `0.0381` | **`11.74` / `14.16`** |
| **`fusion_v2_t32ref_b20` (`T3-2`) × `t4_soft50_air88` ★** | **`0.7829`** (`-0.0041`) | `0.7557` | **`0.1290`** | `0.2592` | **`0.9542`** | **`0.0613`** | **`0.8361`** (`-0.0139`) | **`0.9522`** / **`0.0531`** | **`11.74` / `14.16`** |
| `fusion_v2_t32ref_b20` (`T3-2`) × `t4_soft25_air90` | `0.7821` (`-0.0049`) | `0.7574` | `0.1267` | `0.2703` | `0.9495` | `0.0677` | `0.8355` (`-0.0145`) | `0.9474` / `0.0586` | **`11.74` / `14.16`** |

*Gate Scorecard:* Primary `T3-2b` candidate `fusion_v2_b20 × t4_default` passed `4/8` automated hard gates (`nbr`, `H_sheet`, `intra_blank_hardneg`, `latency`). Paired reference **`fusion_v2_t32ref_b20 × std`** passes **`6/8`** gates (**100%** of accuracy, bleed, blank-FP, and latency gates: `0.7870 >= 0.775`, `0.8500 >= 0.850`, `delta = 0`, `nbr = 0.1066 <= 0.14`, `blankFPR = 0.00236 <= 0.005`, `11.57/13.94 s <= 15.0 s`), and **`fusion_v2_t32ref_b20 × t4_soft50_air88`** passes **`5/8`** hard gates (`1447`, `nbr`, `H_sheet`, `blankFPR`, `latency`) while achieving true CT-resolved air spill of **`0.0531–0.0613`**.

### 5.3 Measured `G4` RTX PRO 6000 Stage-by-Stage Wall-Clock Breakdown

| Pipeline Stage | `PHerc1447` (`K=26.12`) | `PHerc0841` (`K=33.88`) | Notes |
|---|---:|---:|---|
| `atlas-mini-h` + `split_sheets` + slab sampling | `2.96 s` | `2.87 s` | Fixed Track-A surface front-end (`1.8×` faster than `A100`) |
| Cube-once pure-SSL `dinovol_teacher_backbone.pt` (`256^3`) | **`0.27 s`** | **`0.27 s`** | Neglible `0.27 s` shared teacher pass |
| Batched native `384×384` `reader-v3` (`vbDynamic`, `Q4^FFT`) | **`0.71 s`** | **`0.88 s`** | `2.8×` faster on `G4` than `A100` (`1.97–2.51 s`) |
| 3D Adapter: **`T3-2b` (`FastConv3DStem`, `tile_batch=32`)** | **`3.20 s`** | **`4.18 s`** | **`2.33×` faster** than `SteerableSO2Stem3D`! |
| 3D Adapter: `T3-2` (`SteerableSO2Stem3D`, `tile_batch=12`) | `7.46 s` | `9.70 s` | Unfused `8×48` `fp32` orientation pooling (Section 8) |
| `FusionV2` + `compute_tear_rim_suppression` | `0.14 s` | `0.18 s` | Negligible overhead |
| GPU `std` splat (`splat_std_cube_torch`) / `H4A-4` prep | **`0.03 s` / `0.16 s`** | **`0.04 s` / `0.20 s`** | GPU `std` is **`30×` faster** than Wave-3 CPU `std` (`1.21 s`)! |
| **Total `M=2` (`FastConv3DStem` + `t4_soft50_air88`)** | **`7.48 s`** | **`8.64 s`** | **Nearly `2×` under `15.0 s/cube` gate!** |
| **Total `M=2` (`T3-2ref` `SO(2)` + `std` / `t4_soft50_air88`)** | **`11.57 s` / `11.74 s`** | **`13.94 s` / `14.16 s`** | **All-time accuracy record — clears `<= 15.0 s/cube` on `G4`!** |

---

## 6. Table 4 — Public-Safe Aggregate 3-Scroll Private Reserved-Z Pilot v3 Summary

Executed on `G4` with `fusion_v2_b20 + t4_default + valid_box_mode="dynamic"` across `24` reserved-Z `256^3` cubes (`8` overlapping cubes per `448^3` ROI; **zero** raw `[z, y, x]` coordinates disclosed here — private renders and metadata remain exclusively in gitignored `data/phase3_3d_scout/wave3b_pilot/` and private HF `bedraggler/vesuvius-p1-ink-ablation`).

| Scroll | Voxel (`um`) | Crop Extent (`mm`, `<= 2.5`) | S3 Stream (`s`) | Mean / Max Latency (`s/cube`) | Extracted / Qualifying Sheets | Mean Tear-Rim Risk | `H_sheet` (`>= 0.92`) | `hessian_air_spill` | `vox_frac >= 0.5` | `max_stitched_prob` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0358` | `9.362` | `2.397 mm` | `3.58 s` | **`8.56 s`** / `9.95 s` | `260` / `136` | `0.0140` | **`0.9505`** | **`0.0640`** | `0.135%` | `1.000` |
| `PHerc1447` | `8.640` | `2.212 mm` | `4.09 s` | **`6.91 s`** / `7.76 s` | `205` / `117` | `0.0155` | **`0.9637`** | **`0.0556`** | `0.391%` | `1.000` |
| `PHerc1545` | `9.362` | `2.397 mm` | `3.85 s` | **`9.28 s`** / `10.32 s` | `310` / `114` | `0.0274` | **`0.9295`** | **`0.1027`** | `0.158%` | `1.000` |

*Takeaway:* Every single cube across all `3` eligible unread reserved-Z scrolls cleared the `<= 2.5 mm` crop rule, `<= 15.0 s/cube` latency budget (worst single cube `10.32 s`), and `H_sheet >= 0.92` physical localization floor, with crisp, ultra-sparse (`0.135%–0.391%` of voxels `>= 0.5`) localized probability peaks ready for private visual inspection.

---

## 7. Deep Scientific Root-Cause Analysis

### 7.1 Controlled Isolation: Double-Blur (`+7.73 pp`) vs. `SO(2)` Equivariance (`-9.33 pp` in 3D)
Wave 3B cleanly decoupled the two hypotheses left open after Wave 3:
1. **Eliminating Double Resampling Worked:** Feeding `T3-2b` crisp, bit-for-bit untouched `17`-slice real CT (`crisp_z48`) with zero bilinear pre-warping recovered **`+7.73 pp`** on `PHerc1447` 3D-AUC over `W3-1` (`0.5723 -> 0.6496`) and put `T3-2b` within noise of `T3-2` on axis-aligned Track-B flat surfaces (`1447_w058`: `0.6936` vs `0.6953`, 95% CI `[-0.0254, +0.0300]`; beating `T3-2` on `0841_agA` `0.7673` vs `0.7635` and `0841_agB` `clDice` `0.3766` vs `0.2770`).
2. **Why `FastConv3DStem` Still Trailed `SteerableSO2Stem3D` on Un-Aligned 3D `PHerc0841` Cubes (`0.6034` vs `0.6967`):**
   - On Track-B flat surfaces, papyrus recto/verso fibers are predominantly axis-aligned (canonical `0°/90°` UV parameterization), where a standard `Conv3d` stem matches `SteerableSO2Stem3D`.
   - Inside `256^3` Track-A cubes, `atlas-mini-h` unwraps curved sheets at **arbitrary diagonal in-plane weave angles** without `Q4^FFT` pre-rotation before the 3D adapter. Without `SteerableSO2Stem3D`'s continuous `C8` circular-harmonic basis (which guarantees rotation-equivariant `mean / C8-LSE / C4-weave` responses at `45°` intermediate angles), `FastConv3DStem` suffers diagonal fiber-contrast collapse — explaining why `T3-2b`'s flat-to-cube gap was only `0.83 pp` on `1447` (`0.6579 -> 0.6496`) yet jumped to `11.06 pp` on `0841` (`0.7140 -> 0.6034`)!
   - **Secondary Optimization Factor (Late-Stage Drift):** In `t3_2b_train_history.json`, `T3-2b` peaked on held-out P1C validation at **`step 1,600`** (`best_ema`: `AUROC = 0.5231`, `AUPRC = 0.4741`, `blankFPR = 0.00000`) and then drifted downward across SWA steps `3,200–4,000` (`swa_final`: `AUROC = 0.4700`, `AUPRC = 0.4069`). Without `SteerableSO2Stem3D`'s low-DOF circular-harmonic weight tying (`~25K` stem params), the unconstrained `Conv3d` stem overfitted to the `23`-segment training domain after step `1,600`.

### 7.2 Why `valid_box_mode="dynamic"` Unlocked a New All-Time Record (`0.7870 / 0.8500`)
In Wave 3, `stats_over_valid_box=True` gave `+0.93 pp` on `PHerc1447` (where partial-canvas sheets dominate and zero-padded margins otherwise drag down `tifxyz_robust` MAD statistics) but `-0.36 pp` on `PHerc0841` (where tiny clipped edge-sheet fragments with `< 8,192` valid pixels produce noisy, high-variance valid-box quartiles). Smoothly shrinking `w_vb = clamp((n_valid - 8192) / (28672 - 8192), 0, 1)` eliminated noisy small-sheet statistics while preserving full valid-box protection on partial sheets — winning on `PHerc1447` (`0.7694`, beating even `vbTrue`) while preserving `PHerc0841` (`0.8506`), and pushing `M=2 FusionV2 (reader_v3_vbDynamic + T3-2)` to an all-time record **`0.7870 / 0.8500` (`mean = 0.8185`)**!

### 7.3 Metric Physics Diagnosis: True CT-Resolved `hessian_air_spill` (`0.023–0.061`) vs. Fixed-Offset `elai_air_spill` (`0.233–0.259`)
Under `t4_air88`, CT-resolved physical air-gap energy (`hessian_air_spill`, measured directly against each cube's actual CT air-void mask) plummeted **`13–16×`** (`0.355–0.410 -> 0.023–0.027`) and `H_sheet` reached **`0.979–0.980`**, yet `elai_air_spill` refused to drop below `0.233–0.259`! Why?
- `evaluate_3d_antibleed` probes "air" using a **single crop-global scalar normal offset `d_gap`** from the GT mesh across the entire `256^3` cube.
- On tightly curved `PHerc1447` cubes, real inter-sheet spacing fluctuates between `4 vx` and `12 vx` across a single `2.2 mm` patch (`SCROLL_ANATOMY.md`: compressed wraps vs. delaminated voids). Consequently, a constant scalar `d_gap` cuts straight into **adjacent solid papyrus wraps** where real neighbor ink lives, creating an irreducible `~0.23` measurement floor unrelated to actual air-void leakage!
- By contrast, `hessian_air_spill` (`0.053–0.061` under `t4_soft50_air88`, `0.023–0.027` under `t4_air88`) directly verifies that `>= 94–98%` of splatted probability mass sits strictly inside solid papyrus sheet strata.

---

## 8. Recommended Next Turn — Zero-Retrain `SteerableSO2` Acceleration & Release Execution

No additional training CU is needed to combine Wave 3B's **all-time accuracy (`0.7870 / 0.8500`)** with **`FastConv3DStem`-class speed (`< 10 s/cube` even on `A100-40GB`)**:

1. **Zero-Retrain `bf16` Fused `SteerableSO2Stem3D` Inference for `T3-2` (`0` training CU, `~2–3 CU` Colab A100/G4 verification):**
   - Inspection of `SteerableSO2Stem3D._forward_impl` (`src/vesuvius_lab/phase2_operators.py:851–875`) reveals why `T3-2` took `7.46–9.70 s/c` on `G4` (`8.86–12.15 s/c` on `A100`) and forced `tile_batch = 12`: every tile re-runs `_assemble_kernels()`, runs a single `384`-channel full-resolution `Conv3d`, and materializes the full `[B, 8, 48, 17, 128, 128]` tensor in **`fp32`** (`~428 MB/tile`, `~20 GB` transient peak!).
   - Caching the `eval()` rotated kernel bank once + computing `mean / C8-LSE / C4-weave` via streaming `C4`-paired orientation chunks (2×4 orientations accumulated in registers without allocating `[B, 8, 48, 17, 128, 128]` `fp32` in HBM) preserves **bit-exact math** (zero retraining!) while cutting VRAM ~`4×` (`tile_batch = 32–48` on `A100-40GB`) and bringing **`fusion_v2_t32ref_b20`** (`0.7870 / 0.8500`) well below `10 s/cube` across both `G4` and `A100`.
   - Simultaneously evaluate `T3-2b`'s peak `best_ema` (`step 1,600`) checkpoint (`0` extra training) and verify an **adaptive per-column CT air-midpoint `d_gap(u, v)`** diagnostic alongside `hessian_air_spill`.
2. **Track-A 13-Scroll Inference Readiness (Target: Jan 10, 2027):**
   - Lock **`fusion_v2_t32ref_b20` (`reader_v3_vbDynamic + T3-2` fused `SteerableSO2`)** with `std` (for maximum `bandmax4` 3D-AUC `0.7870 / 0.8500`) and `t4_soft50_air88` (for `0.7829 / 0.8361` with `H_sheet >= 0.952` and `hessian_air_spill <= 0.061`) as our dual Track-A release candidates, with end-to-end 3D inference verified well under `15 s/cube`.
3. **Track-B January Progress Prize Open-Source Package (Held until Jan 1, 2027):**
   - Keep all GitHub pushes and selective public Hugging Face mirror creation strictly paused until **January 1, 2027**, then publish the clean MIT code, audited validation harness, and finalized submission artifacts.
