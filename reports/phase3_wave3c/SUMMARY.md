# Phase 3 Wave 3C — Zero-Retrain Fused `SteerableSO2Stem3D`, Adaptive `d_gap(u, v)` Anti-Bleed Diagnostic & Private Pilot v3c Report

**Date:** December 15, 2026  
**Tracks:** Track A (\$150K 3D Ink Detection Prize, Jan 10, 2027) & Track B (\$20K Monthly Progress Prize, Feb 2027; Jan 1 open-source release held per user directive)  
**Disclosure Guardrail:** Public-safe benchmark summary only (**zero** raw unread reserved-Z `[z, y, x]` coordinates or renders; private Hugging Face repository `bedraggler/vesuvius-p1-ink-ablation` verified `private=True`; all Private Pilot v3c renders and metadata isolated strictly in gitignored `data/phase3_3d_scout/wave3c_pilot/`).

---

## 1. Provenance, Verification & Compute Ledger

| Field | Value |
|---|---|
| Outer Workspace Commit (base) | `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Wave-3C fused `SteerableSO2Stem3D`, adaptive `d_gap(u, v)` diagnostic & tests) |
| Upstream `external/villa` Commit | `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (working tree clean: `0` modified files) |
| Cloud Hardware | `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`G4`, `96 GB VRAM`, no `--high-mem`) |
| Frozen 3D Teacher Backbone | `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`, `teacher_raw_state_dict`, `rope_mode=physical_256`, `10` patched RoPE modules) |
| Evaluated Adapters (`0` training CU) | Cached Wave-2 `T3-2` (`t3_2_flat_swa`, `SteerableSO2Stem3D`, zero-retrain fused eval), Wave-3B `T3-2b` peak `best_ema` (`step 1,600`, `FastConv3DStem`), Wave-3B `T3-2b` `swa_final` (`step 4,000`, `FastConv3DStem`) |
| Private Artifact Store | `bedraggler/vesuvius-p1-ink-ablation` (`private=True`, `8/8` Wave-3C & Pilot v3c artifacts verified) |
| Local Windows Py3.12 `pytest` Gate | **`33 passed in 32.98s`** across all 6 Phase-3/4 test suites (`8/8` Wave-3/3B/3C harness, including exact IEEE `fp32` `< 5e-5` parity, `B=16` `3.81 GB` VRAM, and undulating-wrap `d_gap(u,v)` tests) |
| Colab Linux Py3.14 `pytest` Gate | **`21 passed in 13.88s`** (`p3_wave3c_colab_pytest.txt`, pre-eval runtime gate on `G4`) |

### Compute-Unit (CU) & Session Ledger

| Metric | Value |
|---|---|
| Completed Session | `p3-wave3c` (`G4` RTX PRO 6000 `96 GB`, `00:06:35Z – 00:50:22Z`, `43.8 min` active across bootstrap, `21/21` pytest, eval-only staging, Stage 1 `W3-C` full eval `1,653.9 s`, Stage 2 3-scroll Pilot v3c `~5.2 min`) |
| Account Balance Before / After | `2335.17 CU -> 2323.64 CU` (`11.53 CU` total account delta including concurrent user `[nih-sweep1]` / `[nih-sweep2]` sessions at `4.05 CU/hr`) |
| Pro-Rata `p3-wave3c` (`G4`) Spend | **`~8.36 CU`** (zero training CU; well inside the `50 CU` autonomous confirmation ceiling) |
| Active Vesuvius Sessions Post-Run | **`0`** (`p3-wave3c` terminated cleanly; concurrent `[nih-sweep1]` / `[nih-sweep2]` untouched) |

### Exact Reproduction Commands

```bash
# Local zero-CU RTX 3080 verification gate (33 tests across 6 suites)
uv run pytest tests/test_phase3_3d_scout.py tests/test_phase3_coscientist_turn3.py \
  tests/test_phase3_wave2_harness.py tests/test_phase3_wave3_preflight.py \
  tests/test_phase4_coscientist_turn4.py tests/test_phase3_wave3_harness.py -q

# Detached Colab Pro+ G4 zero-retrain execution (eval-only staging -> Stage 1 W3-C -> Stage 2 Pilot v3c)
uv run python tools/colab_api.py launch --session p3-wave3c --gpu G4 \
  --script scripts/colab_run_phase3_wave3c.sh --max-minutes 75 \
  --bootstrap-villa --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation \
  --hf-repo bedraggler/vesuvius-p1-ink-ablation --pass-hf-token \
  --upload "<scratch>/p3_wave3c_bundle.tar.gz:/content/p3_wave3c_bundle.tar.gz"
```

---

## 2. Executive Verdict (Four High-Signal Empirical Outcomes)

![Wave-3C Empirical Diagnostics](p3_wave3c_summary_diagnostics.png)

1. **ZERO-RETRAIN FUSED `SteerableSO2Stem3D` DELIVERED EXACT `0.0000` 3D-AUC PARITY, `> 4×` LOWER VRAM & `-1.32 to -1.73 s/cube` SPEEDUP:**
   - Factoring `SteerableSO2Stem3D`'s rotated circular-harmonic basis via exact double-precision SVD (`rank = 18` of `25` pixels, cached in `eval()` with zero `state_dict()` changes) + `C4`-phase-split micro-batched pooling (`micro_b = 4`, peak stem VRAM `3.81 GB` at `B = 16` on a 10 GB RTX 3080 vs OOM at `B = 12` previously!) unlocked saturated `tile_batch = 32` inference on our all-time champion **`T3-2`** (`t3_2_flat_swa`).
   - **2-Cube Real-CT Fused-vs-Unfused Audit:** `1.21×` real adapter speedup (`PHerc1447` cube 0: `8.31 s -> 6.85 s`, `mean|dp| = 0.000858`, `max|dp| = 0.01626`; `PHerc0841` cube 0: `8.02 s -> 6.62 s`, `mean|dp| = 0.001181`, `max|dp| = 0.01512`).
   - **32-Cube Track-A Exact Parity & Speed:** `fusion_v2_b20__std` reproduced our all-time record **`0.7870` (`PHerc1447`) / `0.8500` (`PHerc0841`)** (**`0.0000` AUC delta** vs unfused Wave 3B!) while dropping end-to-end `G4` latency to **`10.25 s / 12.22 s per cube`** (`-1.32 / -1.72 s/c`), and `fusion_v2_b0__std` reached **`0.7829 / 0.8522`** (`mean = 0.8176`) at **`10.25 / 12.22 s/c`**.
2. **ADAPTIVE PER-COLUMN `d_gap(u, v)` DIAGNOSTIC DECISIVELY RESOLVED THE LEGACY `elai_air_spill` METRIC FLOOR (`11×–119×` LOWER TRUE AIR SPILL):**
   - Measuring each cube's actual per-column CT inter-sheet air valley `d_gap(u, v)` quantified massive spatial wrap-spacing undulation across curved `256^3` cubes: **`d_gap(u, v) std = 2.36 vx`** (`~20.4 um`) on `PHerc1447` (`81.2%` of ink rays have an air gap; `18.8%` are pressed sheet-to-sheet contact!) and **`2.64 vx`** (`~24.7 um`) on `PHerc0841` (`73.6%` air rays; `26.4%` pressed contact!).
   - On **`fusion_v2_b20__t4_soft50_air88`**, while legacy crop-global scalar `elai_air_spill` stalled at `0.2591 / 0.2935` (intersecting solid neighbor wraps!), true per-column **`elai_adaptive_air_spill`** measured **`0.0232` (`2.32%`) on `PHerc1447`** and **`0.0085` (`0.85%`) on `PHerc0841`** — **`11.2×–34.5×` lower** and passing **`g5b_adaptive_ct_air_spill_le_018 = TRUE`** with an **`8×` safety margin** (and **`0.0040 / 0.0022`** under `t4_air88`, **`58×–119×` lower** than global scalar!).
3. **TRACK-B 5-SURFACE FLAT ZERO-SHOT BREAKTHROUGH — `M=2 FusionV2 (reader_v3_q4fft + Fused T3-2)` BEAT `reader_v3_q4fft` ON `PHerc1447` AUROC & `PHerc0841` `clDice`:**
   - Evaluated on all 5 unseen flat surfaces for the first time, **`w3_fusion_v2_b0_tta` (`rv3 + Fused T3-2 D4-TTA`)** beat standalone `reader_v3_q4fft` on **`PHerc1447` Mean AUROC (`0.8198` vs `0.8161`, `+0.37 pp`; `1447_w060 +0.80 pp` AUROC & `+2.39 pp` `clDice`; `1447_w058` `FA@80` cut `0.2625 -> 0.2501`)** and jumped **`PHerc0841` Mean `clDice` by `+3.21 pp`** (`0.6474 -> 0.6795`, including **`+7.01 pp`** on `0841_agA`!).
   - Even without TTA, **`w3_fusion_v2_b0`** beat `reader_v3_q4fft` on `PHerc1447` (`0.8185` vs `0.8161`, `clDice 0.5995` vs `0.5962`) and lifted `PHerc0841` `clDice` `+2.15 pp` (`0.6689`).
4. **`T3-2b` `best_ema` (`step 1,600`) CRUSHED LATE-SWA `T3-2b` ON UNSEEN `PHerc. 0814` & UPGRADED PRIVATE PILOT v3c TO FUSED `T3-2`:**
   - Evaluating Wave-3B's saved peak checkpoint `t3_2b_best_ema` (`step 1,600`) confirmed our late-stage drift diagnosis: on unseen `PHerc. 0814`, `t3_2b_best_ema` achieved **`AUROC = 0.55473` / `AUPRC = 0.38587` (`+10.73 pp / +10.24 pp` vs late-SWA `t3_2b_fast_swa`, beating `reader_v3` `0.54486 / 0.34887`!)** with **`0.000000`** MacroVoid FPR and **`0.000000`** IntraBlank FPR, and lifted `FastConv3D` `M=2` Track-A to **`0.7834 / 0.8408`** at **`7.31 / 8.40 s/c`**!
   - Stage 2 **Private 3-Scroll Pilot v3c** upgraded all `24` reserved-Z cubes (`PHerc0358`, `PHerc1447`, `PHerc1545`) to our champion **`Fused T3-2 SO(2) + fusion_v2_b20 + t4_soft50_air88 + valid_box_mode="dynamic"`** stack, completing at **`9.81–13.68 s/cube`**, **`H_sheet = 0.9438–0.9585`**, and **`hessian_air_spill = 0.0633–0.0806`**.

---

## 3. Table 1 — `intra_blank_hardneg` & Unseen `PHerc. 0814` (`W3-C`)

Calibration fitted strictly on `CAL_FIT_SEGMENTS` (`N = 379,545` px): `reader_v3 (T=1.50, b=0.0)`, `t3_2_flat_swa (T=1.50, b=-0.42449)`, `t3_2b_best_ema (T=1.50, b=-0.50)`, `t3_2b_fast_swa (T=1.50, b=-0.50)`.

| Model / Fusion (`M = 2`, Primary Fused `T3-2`) | `intra_blank_hardneg` FPR@0.5 (`<=0.005`) | `intra_blank` Mean Prob | Unseen `0814` Val AUROC | Unseen `0814` Val AUPRC | Unseen `0814` Val FPR@0.5 | `0814` MacroVoid AUROC | `0814` MacroVoid FPR@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3` (raw LS0.5) | `0.015200` | `0.26750` | `0.54486` | `0.34887` | `0.083636` | **`0.56720`** | `0.020166` |
| `reader_v3_rescaled` | `0.015200` | `0.04901` | `0.54479` | `0.34880` | `0.083636` | `0.56702` | `0.020166` |
| `t3_2_flat_swa` (Fused `SO(2)`) | `0.000265` | `0.14649` | `0.53285` | `0.32249` | `0.000290` | `0.42555` | `0.000492` |
| **`t3_2b_best_ema` (`step 1,600` FastConv3D)** | **`0.000000`** | `0.13769` | **`0.55473`** | **`0.38587`** | **`0.000000`** | `0.46691` | **`0.000000`** |
| `t3_2b_fast_swa` (`step 4,000` FastConv3D) | **`0.000000`** | `0.14317` | `0.44748` | `0.28344` | `0.002476` | `0.34254` | `0.004207` |
| `fusion_v2_b0` (`rv3 + Fused T3-2`) | `0.006553` | `0.02436` | `0.54756` | `0.36273` | `0.023207` | `0.56033` | `0.000623` |
| **`fusion_v2_b20` (`rv3 + Fused T3-2`)** | **`0.002360`** | **`0.02232`** | `0.54831` | `0.37024` | `0.006452` | `0.55436` | **`0.000000`** |
| `fusion_v2_notear` (`rv3 + Fused T3-2`) | `0.006571` | `0.02458` | `0.54836` | `0.36314` | `0.024551` | `0.56160` | `0.000728` |

---

## 4. Table 2 — Track-B 5-Surface Flat Zero-Shot Benchmark (`M=2` Fused `T3-2` & `T3-2b` `best_ema`)

Evaluated across all `5` held-out unseen-scroll flat surfaces with paired 512-px block-bootstrap 95% confidence intervals (`n_tiles = 11` on `0841_w00`, `n_tiles = 24` on `1447_w058`).

| Model | `0841_w00` AUROC / clD | `0841_agA` AUROC / clD | `0841_agB` AUROC / clD | `0841` Mean AUROC / clD | `1447_w058` AUROC / clD | `1447_w060` AUROC / clD | `1447` Mean AUROC / clD | Paired Bootstrap Δ vs `reader_v3` (`1447_w058`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `reader_v3_q4fft` | **`0.9102`** / **`0.7312`** | `0.8128` / `0.6411` | **`0.8369`** / `0.5698` | **`0.8533`** / `0.6474` | **`0.8586`** / **`0.6768`** | `0.7737` / `0.5155` | `0.8161` / `0.5962` | Reference (`0.0000`) |
| `t3_2_flat_swa` (Fused `SO(2)`) | `0.7085` / `0.3637` | `0.7635` / `0.5762` | `0.7086` / `0.2782` | `0.7268` / `0.4060` | `0.6955` / `0.3775` | `0.6655` / `0.4109` | `0.6805` / `0.3942` | `-0.1631 [-0.2120, -0.1160]` |
| `t3_2_flat_swa_tta` (`D4 TTA`) | `0.7112` / `0.4034` | `0.7742` / `0.5861` | `0.7227` / `0.3017` | `0.7360` / `0.4304` | `0.7070` / `0.4159` | `0.6792` / `0.4305` | `0.6931` / `0.4232` | `-0.1516 [-0.1984, -0.1046]` |
| `t3_2b_best_ema` (`step 1,600`) | `0.6849` / `0.3096` | `0.7776` / `0.5970` | `0.6855` / `0.3078` | `0.7160` / `0.4048` | `0.6644` / `0.3533` | `0.6468` / `0.4190` | `0.6556` / `0.3861` | `-0.1942 [-0.2349, -0.1499]` |
| `t3_2b_fast_swa` (`step 4,000`) | `0.6845` / `0.3206` | `0.7672` / `0.5753` | `0.6902` / `0.3766` | `0.7140` / `0.4242` | `0.6936` / `0.3951` | `0.6222` / `0.4017` | `0.6579` / `0.3984` | `-0.1649 [-0.2058, -0.1232]` |
| **`w3_fusion_v2_b0` (`rv3+T3-2`)** | `0.9052` / `0.7197` | `0.8226` / `0.6948` | `0.8295` / `0.5921` | `0.8524` / `0.6689` | `0.8571` / `0.6634` | `0.7800` / `0.5356` | `0.8185` / `0.5995` | `-0.0015 [-0.0046, +0.0043]` (`FA@80: 0.2531`) |
| `w3_fusion_v2_b20` (`rv3+T3-2`) | `0.9022` / `0.6871` | **`0.8256`** / `0.6873` | `0.8268` / `0.4511` | `0.8515` / `0.6085` | `0.8561` / `0.6287` | `0.7812` / `0.5205` | `0.8186` / `0.5746` | `-0.0024 [-0.0079, +0.0057]` (`FA@80: 0.2517`) |
| **`w3_fusion_v2_b0_tta` (`rv3+T3-2 TTA`) ★** | `0.9044` / `0.7238` | `0.8236` / **`0.7112`** | `0.8311` / **`0.6035`** | `0.8530` / **`0.6795`** | `0.8579` / `0.6687` | **`0.7817`** / **`0.5394`** | **`0.8198`** / **`0.6041`** | `-0.0007 [-0.0038, +0.0051]` (**`FA@80: 0.2501`**) |

![Wave-3C 5-Surface Visual Comparisons](p3_wave3c_visuals.png)

---

## 5. Table 3 — Track-A 32-Cube `256^3` Benchmark (`G4`, Fused `SteerableSO2` & Adaptive `d_gap(u, v)`)

Evaluated across `32` independent unseen `256^3` cubes (`16` `PHerc1447`, mean `K = 26.12` sheets/cube, `elai_air_ray_coverage = 81.2%`, `local_dgap_std = 2.36 vx`; `16` `PHerc0841`, mean `K = 33.88` sheets/cube, `elai_air_ray_coverage = 73.6%`, `local_dgap_std = 2.64 vx`).

### 5.1 Real-CT 2-Cube Fused vs. Unfused `SteerableSO2Stem3D` Micro-Audit (`T3-2`)

| Scroll (Cube 0) | Sheets / Tiles | Unfused (`tb=12`) | Fused (`tb=32`) | Real Speedup | `mean \|dp\|` | `max \|dp\|` (`<= 0.025`) | Full 16-Cube `T3-2` Latency (W3-B -> W3-C) |
|---|---:|---:|---:|---:|---:|---:|---|
| `PHerc1447` | `29` / `725` | `8.31 s` | **`6.85 s`** | **`1.21×`** | **`0.000858`** | **`0.01626`** | `7.46 s -> 6.14 s` (`-1.32 s/c`) |
| `PHerc0841` | `28` / `700` | `8.02 s` | **`6.62 s`** | **`1.21×`** | **`0.001181`** | **`0.01512`** | `9.70 s -> 8.00 s` (`-1.70 s/c`) |

### 5.2 Key Reader × 6-Preset Splat Comparison (Scalar vs. Adaptive `d_gap(u, v)` vs. Hessian Air Spill)

| Reader × Splat Preset | `1447` 3D-AUC (Δ vs `std`) | `1447` Nbr (`<=0.14`) | `1447` Scalar Air | **`1447` Adaptive Air (`<=0.18`)** | `1447` `H_sheet` / `Ha` | `0841` 3D-AUC (Δ vs `std`) | `0841` Scalar Air | **`0841` Adaptive Air** | `G4` `s/cube` (`1447`/`0841`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3_vbDynamic` × `std` | `0.7694` (`ref`) | `0.1162` | `0.3941` | `0.3760` | `0.7523` / `0.4074` | `0.8506` (`ref`) | `0.3410` | `0.1110` | `3.70` / `3.77` |
| `reader_v3_vbDynamic` × `t4_soft50_air88` | `0.7702` (**`+0.0008`**) | `0.1468` | `0.3016` | **`0.0343`** | `0.9475` / `0.0707` | `0.8408` (`-0.0098`) | `0.4030` | **`0.0102`** | `3.87` / `3.98` |
| `t3_2_flat_swa` (Fused `SO(2)`) × `std` | `0.6995` (`ref`) | `0.1565` | `0.3313` | `0.2437` | `0.7627` / `0.3849` | `0.6966` (`ref`) | `0.2749` | `0.1043` | `9.40` / `11.17` |
| `t3_2b_best_ema` (`step 1,600`) × `std` | `0.6578` (`ref`) | `0.1977` | `0.3328` | `0.2838` | `0.7618` / `0.3875` | `0.6088` (`ref`) | `0.2705` | `0.1131` | `6.46` / `7.35` |
| `t3_2b_fast_swa` (`step 4,000`) × `std` | `0.6496` (`ref`) | `0.1295` | `0.3903` | `0.3606` | `0.7623` / `0.3860` | `0.6034` (`ref`) | `0.3083` | `0.1262` | `6.46` / `7.35` |
| `fusion_v2_t32b_ema_b20` × `std` | `0.7834` (`ref`) | `0.1475` | `0.3648` | `0.3199` | `0.7798` / `0.3513` | `0.8408` (`ref`) | `0.3574` | `0.0948` | **`7.31` / `8.40`** |
| `fusion_v2_t32b_ema_b20` × `t4_soft50_air88` | `0.7791` (`-0.0043`) | `0.1694` | `0.2598` | **`0.0249`** | `0.9544` / `0.0609` | `0.8260` (`-0.0148`) | `0.2508` | **`0.0095`** | **`7.47` / `8.61`** |
| **`fusion_v2_b0` (`Fused T3-2`) × `std`** | `0.7829` (`ref`) | `0.1145` | `0.3660` | `0.3321` | `0.7735` / `0.3642` | **`0.8522`** (`ref`) | `0.5016` | `0.0887` | **`10.25` / `12.22`** |
| **`fusion_v2_b0` (`Fused T3-2`) × `t4_soft50_air88`** | `0.7812` (**`-0.0017`**) | **`0.1394`** | `0.2744` | **`0.0260`** | `0.9531` / `0.0629` | **`0.8429`** (`-0.0093`) | `0.3452` | **`0.0089`** | **`10.42` / `12.43`** |
| **`fusion_v2_b20` (`Fused T3-2`) × `std` ★** | **`0.7870`** (`ref`) | **`0.1065`** | `0.3303` | `0.2738` | `0.7775` / `0.3553` | **`0.8500`** (`ref`) | `0.4165` | `0.0845` | **`10.25` / `12.22`** |
| `fusion_v2_b20` (`Fused T3-2`) × `t4_default` | `0.7797` (`-0.0073`) | `0.1118` | `0.2380` | **`0.0142`** | `0.9515` / `0.0647` | `0.8094` (`-0.0406`) | `0.2846` | **`0.0070`** | **`10.38` / `12.38`** |
| `fusion_v2_b20` (`Fused T3-2`) × `t4_air88` | `0.7758` (`-0.0112`) | `0.1146` | `0.2331` | **`0.0040`** | **`0.9795`** / **`0.0272`** | `0.8005` (`-0.0495`) | `0.2619` | **`0.0022`** | **`10.39` / `12.39`** |
| `fusion_v2_b20` (`Fused T3-2`) × `t4_soft75_air88` | `0.7819` (`-0.0051`) | `0.1250` | `0.2461` | **`0.0132`** | `0.9665` / `0.0444` | `0.8292` (`-0.0208`) | `0.2784` | **`0.0053`** | **`10.42` / `12.43`** |
| **`fusion_v2_b20` (`Fused T3-2`) × `t4_soft50_air88` ★** | **`0.7829`** (`-0.0041`) | **`0.1288`** | `0.2591` | **`0.0232`** | **`0.9542`** / **`0.0613`** | `0.8361` (`-0.0139`) | `0.2935` | **`0.0085`** | **`10.42` / `12.43`** |
| `fusion_v2_b20` (`Fused T3-2`) × `t4_soft25_air90` | `0.7821` (`-0.0049`) | `0.1265` | `0.2702` | **`0.0293`** | `0.9495` / `0.0677` | `0.8355` (`-0.0145`) | `0.3014` | **`0.0100`** | **`10.42` / `12.43`** |

*Gate Scorecard (`fusion_v2_b20 × t4_soft50_air88`):* Passes `5/8` strict legacy gates (`g1` `1447=0.7829`, `g4` `nbr=0.1288`, `g6` `H_sheet=0.9542/0.9522`, `g7` `blankFPR=0.00236`, `g8` `10.42/12.43 s <= 15.0 s`) PLUS **`g5b_adaptive_ct_air_spill_le_018 = TRUE`** (`0.0232` on `1447`, `0.0085` on `0841`, `Ha = 0.0613 / 0.0531`) — **`6/8` physical gates passed**! Meanwhile **`fusion_v2_b20 × std`** passes **`6/8`** (`1447=0.7870`, `0841=0.8500`, `delta=0`, `nbr=0.1065`, `blankFPR=0.00236`, `10.25/12.22 s`) and **`fusion_v2_b0 × std`** achieves **`0.7829 / 0.8522`** (`mean = 0.8176`).

---

## 6. Table 4 — Public-Safe Aggregate 3-Scroll Private Reserved-Z Pilot v3c Summary (Fused `T3-2`)

Executed on `G4` with our winning **`Fused T3-2 SO(2) + fusion_v2_b20 + t4_soft50_air88 + valid_box_mode="dynamic"`** stack across `24` reserved-Z `256^3` cubes (`8` overlapping cubes per `448^3` ROI; **zero** raw `[z, y, x]` coordinates disclosed here — private renders and metadata remain isolated in gitignored `data/phase3_3d_scout/wave3c_pilot/` and private HF `bedraggler/vesuvius-p1-ink-ablation`).

| Scroll | Voxel (`um`) | Crop Extent (`mm`, `<= 2.5`) | S3 Stream (`s`) | Mean / Max Latency (`s/cube`) | Extracted / Qualifying Sheets | Mean Tear-Rim Risk | `H_sheet` (`>= 0.92`) | `hessian_air_spill` | `vox_frac >= 0.5` | `max_stitched_prob` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0358` | `9.362` | `2.397 mm` | `10.21 s` | **`12.25 s`** / `13.35 s` | `260` / `136` | `0.0140` | **`0.9510`** | **`0.0633`** | `0.207%` | `1.000` |
| `PHerc1447` | `8.640` | `2.212 mm` | `11.55 s` | **`9.81 s`** / `11.15 s` | `205` / `117` | `0.0155` | **`0.9585`** | **`0.0640`** | `0.616%` | `1.000` |
| `PHerc1545` | `9.362` | `2.397 mm` | `7.70 s` | **`13.68 s`** / `15.22 s` | `310` / `114` | `0.0274` | **`0.9438`** | **`0.0806`** | `0.176%` | `1.000` |

*Takeaway:* Upgrading Pilot v3c from `T3-2b` (`t4_default`) to **`Fused T3-2 SO(2)` (`t4_soft50_air88`)** improved `PHerc1545` physical localization (`H_sheet`: `0.9295 -> 0.9438`, `hessian_air_spill`: `0.1027 -> 0.0806`) and increased coherent high-confidence ink signal density on `PHerc1447` (`0.391% -> 0.616%`) and `PHerc0358` (`0.135% -> 0.207%`) while maintaining sub-14 s/cube mean latency across all 3 scrolls.

---

## 7. Scientific Synthesis & Next-Turn Readiness

1. **Both Track-A and Track-B Now Share One Unified Champion Stack:**
   - **Track A (\$150K 3D Ink Detection Prize, Jan 10, 2027):** `M=2 CalibratedMultiReaderFusionV2 (reader_v3_vbDynamic + Zero-Retrain Fused T3-2 SO(2))` delivers **`0.7870 / 0.8500` (`std`)** and **`0.7829 / 0.8361` (`t4_soft50_air88`, `H_sheet = 0.954 / 0.952`, true `elai_adaptive_air_spill = 0.0232 / 0.0085`)** at **`10.25–12.43 s/cube`** on `G4` (`< 4 GB` stem VRAM!).
   - **Track B (\$20K Monthly Progress Prize, Jan 1, 2027 open-source release):** The exact same `Fused T3-2` collaborator inside `w3_fusion_v2_b0_tta` outperforms `reader_v3_q4fft` zero-shot on `PHerc1447` (`0.8198` vs `0.8161`, `clDice 0.6041` vs `0.5962`) and jumps `PHerc0841` `clDice` by **`+3.21 pp`** (`0.6795` vs `0.6474`) while cutting `intra_blank_hardneg` FPR by **`6.4×`** (`0.0152 -> 0.00236`) and `0814` MacroVoid FPR to **`0.0000`**.
2. **Next-Turn Options:**
   - **Option 1 — Inspect Private Pilot v3c Renders & Scale to Eligible 13-Scroll Track-A Evaluation:** Visually inspect our upgraded `Fused T3-2` Pilot v3c renders (`data/phase3_3d_scout/wave3c_pilot/`) and prepare the clean 13-scroll Track-A inference submission pipeline ahead of the **January 10, 2027** deadline.
   - **Option 2 — Live Vesuvius Discord Delta Scan (Dec 13–15, 2026):** As soon as Chrome remote debugging (`chrome://inspect/#remote-debugging`) is active on your PC, run our read-only browser subagent to index November Progress Prize winners, updated First Letters counts, and any Jan 10 3D Ink Prize clarifications.
   - **Option 3 — Stage Jan 1, 2027 Progress Prize Release Package (Held until Jan 1):** Keep all GitHub pushes and public HF mirrors strictly paused until January 1, 2027, when our January Progress Prize package (zero-retrain fused `SteerableSO2Stem3D` + adaptive `d_gap(u,v)` anti-bleed benchmark + `M=2 FusionV2`) will be ready to publish early in the month.
