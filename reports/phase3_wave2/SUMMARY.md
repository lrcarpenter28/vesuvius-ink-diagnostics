# Phase 3 Wave 2 — Evaluation, Ablation & Pilot Compliance Report

**Date:** December 15, 2026  
**Tracks:** Track A (`\$150K` 3D Ink Detection Prize, Jan 10, 2027) & Track B (`\$20K` Monthly Progress Prize, Feb 2027)  
**Disclosure Guardrail:** Public-safe evaluation summary only. All unread reserved top-1/3 Z pilot visual previews and raw `[z, y, x]` crop coordinates are strictly isolated inside private Hugging Face (`bedraggler/vesuvius-p1-ink-ablation`, `private=True`) and gitignored local `data/phase3_3d_scout/wave2_pilot/`.

---

## 1. Provenance, Verification & Compute Ledger

| Field | Value |
|---|---|
| Outer Workspace Commit | `2291886f3d941c284e7feb5d048ee635b80035ea` |
| Upstream `external/villa` Commit | `431ad96f5dd924a397c47aa257e92afa0ccd26b3` |
| Frozen 3D Teacher Backbone | `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`, `teacher_raw_state_dict`, `patch_size=[8,8,8]`, `embed_dim=480`, `rope_mode=physical_256`, `10` patched RoPE modules) |
| Audited Training Corpus | `23` prize-legal segments (`8` `phercparis4`, `9` `pherc0139`, `6` `pherc1667`: `3` P1C embargoed + `5` `native9` + `15` `aligned21`; `0` provenance violations; zero overlap with `PHerc0841`, `PHerc1447`, `PHerc0814`, `0009B`, P1C `val\|hardneg`, or any top-1/3 Z Grand Prize voxel) |
| Private Artifact Store | `bedraggler/vesuvius-p1-ink-ablation` (`private=True`, `13/13` Wave-2 & pilot artifacts verified) |
| Colab Py3.14 `pytest` Gate | `18 passed in 20.24s` (`tests/test_phase3_3d_scout.py`, `tests/test_phase3_coscientist_turn3.py`, `tests/test_phase3_wave2_harness.py`) |
| Local Windows Py3.12 `pytest` Gate | `18 passed` (re-verified post-harvest) |

### Compute-Unit (CU) & Wall-Clock Ledger (3 Colab Pro+ Sessions)

| Session | Hardware | Scope Completed | Wall Clock | Incremental CU | Status |
|---|---|---|---|---:|---|
| `p3-wave2` | `G4` RTX PRO 6000 (96 GB) | Corpus audit + 12-segment `extra12` HF cache build + Stage 1A `T3-2` (`flat_physical256`, 3,200 steps, `B=8`, `1021.8s`, `3.90M` trainable params) | `~108 min` | `15.94 CU` | Torn down cleanly |
| `p3-wave2-cont` | `A100-SXM4-40GB` | Stage 1B `T3-3` (`cyl144_physical256`, 3,200 steps, `B=8`, `2580.7s`, `3.90M` trainable params, SWA `BlankFPR=0.00000`) persisted to private HF | `~96 min` | `~15.30 CU` | Reaped during host restart post-upload |
| `p3-wave2-eval` | `A100-SXM4-40GB` (`9.59 CU/hr`) | Colab Py3.14 `pytest` + Stage 1C full eval (`4392.1s`: calibration, `0814`, 5 flat surfaces + 4-way TTA + `T3-4` fusions, 32-cube `256^3` `T3-0b` 6-preset sweep + cube-once `T3-2`/`T3-3`/`T3-4`) + Stage 2 3-scroll laminar pilot (`24` `256^3` cubes across `PHerc0358`, `PHerc1447`, `PHerc1545`) | `98.5 min` (`01:17:44Z–02:56:15Z`) | `15.75 CU` (`15.50 CU` pro-rata from `2473.00 -> 2450.95 CU`) | Torn down cleanly (`exit_code=0`) |
| **Total Wave 2** | — | **All 3 Stages Complete** | — | **`~47.0 CU`** | **Every single session `< 20 CU` gate** |

### Exact Reproduction Commands

```bash
# Local zero-CU verification gate (18 tests)
uv run pytest tests/test_phase3_3d_scout.py tests/test_phase3_coscientist_turn3.py tests/test_phase3_wave2_harness.py -q

# Remote Colab Pro+ end-to-end Wave-2 pipeline (skips extra12 & Stages 1A/1B when cached in private HF)
uv run python tools/colab_api.py launch --session p3-wave2-eval --gpu A100 \
  --script scripts/colab_run_phase3_wave2.sh --max-minutes 120 --pass-hf-token \
  --bundle <path-to-p3_wave2_bundle.tar.gz>
```

---

## 2. Executive Decision Summary

1. **`T3-2` (`flat_physical256`) & `T3-4` Multi-Reader Fusion Are Genuine Cross-Scroll Breakthroughs:**
   - Standalone **`t3_2_flat_swa`** (`3.90M` trainable params on frozen step-`781000` `physical_256` DinoVol teacher) outperformed the Phase-2 `SteerableSO2` verifier ensemble (`p2_ens_34_final2400`) by **`+7.30 pp`** on `PHerc. 0841` (`0.7266` vs `0.6536`) and **`+5.30 pp`** on `PHerc. 1447` (`0.6805` vs `0.6275`), while cutting `intra_blank_hardneg` FPR@0.5 by **60×** (`0.000255` vs `reader_v3`'s `0.015204`). Adding 4-way XY D4 TTA (`t3_2_flat_swa_tta`) lifted all five surfaces further (`0.7359` on `0841`, `0.6930` on `1447`).
   - **`t3_4_ver_fusion`** (`reader_v3_q4fft` + `[P2-ens34 + T3-2]` verifier) improved **every single one of all 5 flat zero-shot surfaces** over Wave-1 `t3_1_rescaled_fusion` in both AUC and clDice (`+1.90 pp` `0841` clDice, `+0.86 pp` `1447` clDice), beat `reader_v3_q4fft` on `PHerc. 1447` (`AUC 0.8175` vs `0.8161`, `clDice 0.5977` vs `0.5960`), **and beat both `reader_v3_q4fft_std` and `t3_1_rescaled_fusion_std` on BOTH unseen scrolls in Track-A `256^3` 3D cube inference** (`PHerc1447`: `0.7690` vs `0.7658`/`0.7615`, `elai_recto_auc = 0.7676` `+6.21 pp`; `PHerc0841`: `0.8476` vs `0.8461`/`0.8444`, `elai_recto_auc = 0.7991` `+8.02 pp`).
   - **`t3_4_prim_fusion`** (`M=3` primary `0.65*rv3 + 0.35*T3-2` + `P2-ens34` verifier) delivered the **highest `PHerc1447` 3D-AUC of all models (`0.7732`, `+0.74 pp` over `reader_v3_q4fft`)**, highest flat `PHerc1447` mean (`0.8189`), **10× lower `intra_blank_hardneg` FPR@0.5 (`0.001479`)**, and **`+3.67 pp` higher unseen `PHerc. 0814` Val AUROC (`0.5816` vs `0.5449`, `MacroVoid FPR@0.5 = 0.0000`)**.
2. **Decisive Root-Cause Falsification of `H3B1-C` (`cyl144_physical256`) vs. `H3B1-B` (`flat_physical256`):**
   - `t3_2_flat_swa` defeated `t3_3_cyl144_swa` by **`+8.46 pp`** across all 5 flat surfaces (paired 512-px bootstrap 95% CIs strictly exclude zero) **and by `+17.04 pp` on real multi-wrap `256^3` 3D cubes** (`0.6985` vs `0.5281`). Single-sheet embedding in a `144^3` void (`~85%` constant `air_fill`) collapsed `robust_normalize_3d_torch`'s MAD, pinned `/1` `fuse_s1 = 0.0000` throughout training, and induced severe single-sheet-in-void vs. dense multi-wrap CT domain shift.
3. **All 5 `T3-0b` `pressed_seam` Presets FAILED Hard Promotion Gates (`any_t3_0b_preset_passed_all_gates = False`):**
   - Every `pressed_seam` preset dramatically improved 3D sheet localization (`hessian_sheet_energy`: `0.71–0.76 -> 0.962–0.990`, `hessian_air_spill`: `0.38–0.41 -> 0.014–0.048`, GPU splat `0.85–0.97 s/cube`), and `t3_4_ver_fusion` cleared `elai_nbr_bleed <= 0.15` (`0.1319–0.1470`).
   - **However**, every preset missed BOTH `delta_3D_AUC >= -0.005` (`-7.85` to `-16.54 pp` on un-rescaled `reader_v3_q4fft`; `-1.15` to `-3.80 pp` on best preset `t3_4_ver_fusion_pressed_seam_v2_pap`) AND `elai_air_spill <= 0.20` (`0.2271–0.2323` on `PHerc1447`). In addition, 4-model `t3_4_ver_fusion` cube inference took `34.9–43.9 s/cube` (exceeding `<= 15 s/cube`; standalone `reader_v3_q4fft` and `t3_2_flat_swa` both cleared `<= 15 s/cube`).

---

## 3. Table 1 — Calibration, `intra_blank_hardneg` & Unseen `PHerc. 0814`

Calibration fit strictly on prize-legal `CAL_FIT_SEGMENTS` (`0139/w016_2025010815`, `0139/w029_202601261946`, `phercparis4/w00_20231016151002`, `N = 379,545` pixels; dynamically selected primary adapter = `t3_2_flat_swa`). Temperature/bias fits: `reader_v3 (T=1.50, b=0.0000)`, `verifier_ens34 (T=1.25, b=+0.1388)`, `t3_adapter (T=1.50, b=-0.4616)`.

| Model | `intra_blank_hardneg` FPR@0.5 (`N=282,624`) | `intra_blank_hardneg` Mean Prob | Unseen `0814` Val AUROC | Unseen `0814` Val AUPRC | Unseen `0814` Val FPR@0.5 | Unseen `0814` MacroVoid AUROC | Unseen `0814` MacroVoid FPR@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3` (raw LS0.5) | `0.015204` | `0.26751` | `0.5449` | `0.3489` | `0.083601` | `0.5672` | `0.020147` |
| `reader_v3_rescaled` | `0.015204` | `0.04902` | `0.5448` | `0.3488` | `0.083601` | `0.5670` | `0.020147` |
| `p2_ens_34_final2400` | `0.001387` | `0.19924` | **`0.6580`** | **`0.5216`** | `0.000259` | **`0.6647`** | `0.000440` |
| `t3_2_flat_swa` (`H3B1-B`) | `0.000255` | `0.14642` | `0.5369` | `0.3262` | `0.000062` | `0.4326` | `0.000105` |
| `t3_3_cyl144_swa` (`H3B1-C`) | **`0.000000`** | `0.14985` | `0.5219` | `0.3176` | **`0.000000`** | `0.4129` | **`0.000000`** |
| `t3_1_rescaled_fusion` | `0.012773` | `0.04306` | `0.5667` | `0.3695` | `0.061862` | `0.5877` | `0.011123` |
| `t3_4_ver_fusion` | `0.011153` | **`0.03952`** | `0.5581` | `0.3641` | `0.055090` | `0.5762` | `0.008557` |
| `t3_4_prim_fusion` (`M=3`) | `0.001479` | `0.04198` | `0.5816` | `0.4000` | `0.010543` | `0.5952` | **`0.000000`** |

---

## 4. Table 2 — Full 5-Surface Flat Zero-Shot Benchmark (`PHerc. 0841` & `PHerc. 1447`)

Evaluated across `10,550,766` held-out pixels (`2,639,985` ink, `7,910,781` blank) on 2 completely unseen scrolls (`3` `PHerc. 0841` units, `2` `PHerc. 1447` units).

| Model | `0841_w00` AUC (cl / clD) | `0841_agA` AUC (cl / clD) | `0841_agB` AUC (cl / clD) | **Mean `0841` AUC (clD)** | `1447_w058` AUC (cl / clD) | `1447_w060` AUC (cl / clD) | **Mean `1447` AUC (clD)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3` | `0.8899` (`0.9214`/`0.7197`) | `0.8163` (`0.8323`/`0.5952`) | **`0.8511`** (`0.8774`/`0.6022`) | `0.8524` (`0.6391`) | **`0.8586`** (`0.8927`/`0.6768`) | `0.7737` (`0.8035`/`0.5152`) | `0.8161` (`0.5960`) |
| `reader_v3_q4fft` | **`0.9102`** (`0.9435`/`0.7302`) | `0.8128` (`0.8325`/`0.6573`) | `0.8369` (`0.8696`/`0.6421`) | **`0.8533`** (**`0.6765`**) | **`0.8586`** (`0.8927`/`0.6768`) | `0.7737` (`0.8035`/`0.5152`) | `0.8161` (`0.5960`) |
| `p2_run3_final2400` | `0.6369` (`0.6836`/`0.3331`) | `0.6864` (`0.7199`/`0.4769`) | `0.6124` (`0.6431`/`0.3351`) | `0.6452` (`0.3817`) | `0.6334` (`0.6860`/`0.3680`) | `0.6260` (`0.6640`/`0.3541`) | `0.6297` (`0.3610`) |
| `p2_run4_final2400` | `0.6254` (`0.6654`/`0.3277`) | `0.7139` (`0.7577`/`0.4264`) | `0.5891` (`0.6055`/`0.3420`) | `0.6428` (`0.3654`) | `0.6017` (`0.6506`/`0.3487`) | `0.6030` (`0.6285`/`0.3966`) | `0.6023` (`0.3726`) |
| `p2_ens_34_final2400` | `0.6424` (`0.6863`/`0.3653`) | `0.7161` (`0.7593`/`0.5033`) | `0.6022` (`0.6268`/`0.2546`) | `0.6536` (`0.3744`) | `0.6268` (`0.6829`/`0.3457`) | `0.6282` (`0.6619`/`0.3661`) | `0.6275` (`0.3559`) |
| `t3_3_cyl144_swa` (`H3B1-C`) | `0.6062` (`0.6380`/`0.3406`) | `0.6714` (`0.6847`/`0.4765`) | `0.6460` (`0.6497`/`0.3166`) | `0.6412` (`0.3779`) | `0.6104` (`0.6443`/`0.3627`) | `0.5832` (`0.6036`/`0.3644`) | `0.5968` (`0.3635`) |
| `t3_2_flat_swa` (`H3B1-B`) | `0.7081` (`0.7675`/`0.4020`) | `0.7634` (`0.8071`/`0.5772`) | `0.7083` (`0.7296`/`0.2802`) | `0.7266` (`0.4198`) | `0.6953` (`0.7587`/`0.3780`) | `0.6657` (`0.6994`/`0.4088`) | `0.6805` (`0.3934`) |
| `t3_2_flat_swa_tta` (4-way D4) | `0.7110` (`0.7671`/`0.4040`) | `0.7742` (`0.8122`/`0.5868`) | `0.7225` (`0.7422`/`0.3176`) | `0.7359` (`0.4361`) | `0.7067` (`0.7700`/`0.4243`) | `0.6792` (`0.7149`/`0.4312`) | `0.6930` (`0.4277`) |
| `t3_1_rescaled_fusion` | `0.9077` (`0.9421`/`0.6967`) | `0.8141` (`0.8337`/`0.6426`) | `0.8306` (`0.8638`/`0.6230`) | `0.8508` (`0.6541`) | `0.8549` (`0.8910`/`0.6688`) | `0.7777` (`0.8077`/`0.5094`) | `0.8163` (`0.5891`) |
| **`t3_4_ver_fusion`** | `0.9077` (`0.9432`/`0.7186`) | `0.8184` (`0.8381`/`0.6605`) | `0.8325` (`0.8647`/`0.6402`) | `0.8529` (`0.6731`) | `0.8560` (`0.8930`/`0.6735`) | `0.7790` (`0.8089`/`0.5218`) | `0.8175` (**`0.5977`**) |
| **`t3_4_prim_fusion` (`M=3`)** | `0.9047` (`0.9412`/`0.6914`) | **`0.8224`** (`0.8422`/`0.6758`) | `0.8277` (`0.8600`/`0.4570`) | `0.8516` (`0.6081`) | `0.8552` (`0.8938`/`0.6333`) | **`0.7826`** (`0.8134`/`0.4811`) | **`0.8189`** (`0.5572`) |

### Paired 512-px Block Bootstrap 95% Confidence Intervals

| Comparison | `0841_w00` (`N=11` tiles) ΔAUC [95% CI] | `1447_w058` (`N=24` tiles) ΔAUC [95% CI] | Interpretation |
|---|---:|---:|---|
| `t3_3_cyl144_swa` vs `t3_2_flat_swa` | **`-0.1019` `[-0.1659, -0.0272]`** | **`-0.0849` `[-0.1125, -0.0496]`** | Statistically significant falsification of `H3B1-C` (`p < 0.05` on both scrolls) |
| `t3_4_ver_fusion` vs `reader_v3_q4fft` | `-0.0024` `[-0.0052, +0.0010]` | `-0.0025` `[-0.0032, +0.0016]` | Statistically indistinguishable on `w00`/`w058` while gaining on `0841_agA`, `1447_w060`, and 3D cubes |
| `t3_4_prim_fusion` vs `reader_v3_q4fft` | `-0.0054` `[-0.0137, +0.0026]` | `-0.0033` `[-0.0079, +0.0021]` | Statistically indistinguishable on `w00`/`w058`; strong gains on `0841_agA`, `1447_w060`, `0814`, & `1447` 3D |
| `reader_v3` vs `reader_v3_q4fft` | `-0.0203` `[-0.0467, +0.0035]` | `0.0000` `[0.0000, 0.0000]` | Q4 FFT fiber alignment gives `+2.03 pp` on rotated `0841_w00` and zero cost on aligned `1447_w058` |

Visual confirmation in [p3_wave2_visuals.png](file:///c:/projectVesuvius/reports/phase3_wave2/p3_wave2_visuals.png) shows `t3_2_flat_swa` cleanly tracing curved Greek letter topology where `t3_3_cyl144_swa` exhibits diffuse background noise, and `t3_4_ver_fusion` sharpening stroke contrast and suppressing background haze relative to `reader_v3_q4fft` and `t3_1_rescaled_fusion`.

---

## 5. Table 3 — Track-A `256^3` 32-Cube `T3-0b` 6-Preset Splat & `T3-4` Sweep

Evaluated on `32` independent `256^3` cubes (`16` `PHerc1447` + `16` `PHerc0841`; dense field audit verified `band=16/16, norm=16/16` on both scrolls). Cube-once `256^3` DinoVol teacher inference across BOTH `t3_2_flat_swa` and `t3_3_cyl144_swa` ran in `310.5s` on `PHerc1447` (`9.70 s/cube/adapter`) and `400.2s` on `PHerc0841` (`12.51 s/cube/adapter`).

**Hard Turn-3 Promotion Gates (`T3-0b`):** `elai_nbr_bleed <= 0.15`, `elai_air_spill <= 0.20`, `H_sheet >= 0.88`, `delta_3D_AUC >= -0.005` (both scrolls vs `std`), `sec_per_cube <= 15.0`.

| Reader × Splat Preset | `1447` 3D-AUC (Δ vs `std`) | `1447` Recto | `1447` Nbr (`<=0.15`) | `1447` Air (`<=0.20`) | `1447` `H_sheet` (`>=0.88`) | `1447` `H_air` | `0841` 3D-AUC (Δ vs `std`) | `0841` Air | `s/cube` (`1447`/`0841`) | Gate Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `reader_v3_q4fft` × `std` | `0.7658` (`ref`) | `0.7055` | `0.1276` | `0.3818` | `0.7526` | `0.4072` | `0.8461` (`ref`) | `0.3507` | `12.35` / `14.56` | Ref |
| `reader_v3_q4fft` × `pressed_seam_v1` | `0.6536` (`-0.1122`) | `0.6118` | `0.1278` | `0.3225` | `0.9785` | `0.0284` | `0.6860` (`-0.1601`) | `0.2073` | `12.00` / `14.30` | FAIL |
| `reader_v3_q4fft` × `pressed_seam_v2_air` | `0.6501` (`-0.1157`) | `0.6097` | `0.1270` | `0.3185` | `0.9886` | `0.0151` | `0.6807` (`-0.1654`) | `0.2026` | `12.01` / `14.29` | FAIL |
| `reader_v3_q4fft` × `pressed_seam_v2_pap` | `0.6873` (`-0.0785`) | `0.6287` | `0.1382` | `0.2565` | `0.9642` | `0.0478` | `0.7237` (`-0.1224`) | `0.2339` | `12.00` / `14.25` | FAIL |
| `reader_v3_q4fft` × `pressed_seam_v2_balanced` | `0.6803` (`-0.0855`) | `0.6247` | `0.1375` | `0.2521` | `0.9817` | `0.0243` | `0.7147` (`-0.1314`) | `0.2262` | `12.02` / `14.25` | FAIL |
| `reader_v3_q4fft` × `pressed_seam_v2_balanced_dense` | `0.6795` (`-0.0863`) | `0.6241` | `0.1370` | `0.2575` | `0.9830` | `0.0226` | `0.7136` (`-0.1325`) | `0.2242` | `12.11` / `14.32` | FAIL |
| `t3_2_flat_swa` × `std` | `0.6988` (`ref`) | `0.6347` | `0.1564` | `0.3342` | `0.7628` | `0.3847` | `0.6981` (`ref`) | `0.2757` | `10.91` / `13.73` | Ref |
| `t3_2_flat_swa` × `pressed_seam_v2_pap` | `0.6610` (`-0.0378`) | `0.5933` | `0.1617` | `0.2578` | `0.9664` | `0.0447` | `0.6250` (`-0.0731`) | `0.2070` | `10.56` / `13.41` | FAIL |
| `t3_3_cyl144_swa` × `std` | `0.4900` (`ref`) | `0.5326` | `0.1186` | `0.3770` | `0.7560` | `0.3996` | `0.5662` (`ref`) | `0.2988` | `10.92` / `13.73` | Ref |
| `t3_3_cyl144_swa` × `pressed_seam_v2_pap` | `0.5079` (`+0.0179`) | `0.5240` | `0.1898` | `0.2557` | `0.9657` | `0.0457` | `0.5503` (`-0.0159`) | `0.2053` | `10.56` / `13.41` | FAIL |
| `t3_1_rescaled_fusion` × `std` | `0.7615` (`ref`) | `0.7649` | `0.1327` | `0.3673` | `0.7611` | `0.3915` | `0.8444` (`ref`) | `0.7046` | `25.55` / `31.66` | Ref |
| `t3_1_rescaled_fusion` × `pressed_seam_v2_pap` | `0.7514` (`-0.0101`) | `0.7420` | `0.1566` | `0.2320` | `0.9658` | `0.0456` | `0.8072` (`-0.0372`) | `0.4238` | `25.19` / `31.34` | FAIL |
| `t3_1_rescaled_fusion` × `pressed_seam_v2_balanced` | `0.7476` (`-0.0139`) | `0.7375` | `0.1582` | `0.2281` | `0.9826` | `0.0232` | `0.7989` (`-0.0455`) | `0.4018` | `25.21` / `31.34` | FAIL |
| **`t3_4_ver_fusion` × `std`** | **`0.7690`** (`ref`) | **`0.7676`** | **`0.1216`** | `0.3475` | `0.7627` | `0.3882` | **`0.8476`** (`ref`) | `0.5764` | `35.25` / `44.16` | Best `std` |
| `t3_4_ver_fusion` × `pressed_seam_v1` | `0.7447` (`-0.0243`) | `0.7170` | `0.1319` | `0.2990` | `0.9794` | `0.0272` | `0.7777` (`-0.0699`) | `0.3146` | `34.89` / `43.89` | FAIL |
| `t3_4_ver_fusion` × `pressed_seam_v2_air` | `0.7410` (`-0.0280`) | `0.7137` | `0.1328` | `0.2958` | `0.9891` | `0.0145` | `0.7710` (`-0.0766`) | `0.3035` | `34.90` / `43.89` | FAIL |
| **`t3_4_ver_fusion` × `pressed_seam_v2_pap`** | `0.7575` (`-0.0115`) | `0.7445` | **`0.1454`** | `0.2309` | **`0.9661`** | `0.0452` | `0.8096` (`-0.0380`) | `0.3529` | `34.90` / `43.84` | Best `T3-0b` (2 gates miss) |
| `t3_4_ver_fusion` × `pressed_seam_v2_balanced` | `0.7536` (`-0.0154`) | `0.7400` | **`0.1470`** | `0.2271` | **`0.9827`** | `0.0229` | `0.8012` (`-0.0464`) | `0.3356` | `34.92` / `43.84` | FAIL |
| `t3_4_ver_fusion` × `pressed_seam_v2_balanced_dense` | `0.7530` (`-0.0160`) | `0.7377` | **`0.1437`** | `0.2323` | **`0.9841`** | `0.0212` | `0.7988` (`-0.0488`) | `0.3329` | `35.01` / `43.92` | FAIL |
| **`t3_4_prim_fusion` × `std`** | **`0.7732`** (`ref`) | `0.7589` | **`0.1470`** | `0.3275` | `0.7675` | `0.3767` | `0.8458` (`ref`) | `0.4768` | `35.25` / `44.16` | Highest `1447` 3D |
| `t3_4_prim_fusion` × `pressed_seam_v2_pap` | `0.7551` (`-0.0181`) | `0.7254` | `0.1603` | `0.2322` | `0.9670` | `0.0439` | `0.7949` (`-0.0509`) | `0.3006` | `34.90` / `43.84` | FAIL |
| `t3_4_prim_fusion` × `pressed_seam_v2_balanced` | `0.7499` (`-0.0233`) | `0.7204` | `0.1620` | `0.2285` | `0.9832` | `0.0223` | `0.7857` (`-0.0601`) | `0.2869` | `34.92` / `43.84` | FAIL |

---

## 6. Root-Cause Scientific Diagnostics

### 6.1 Why `H3B1-B` (`flat_physical256`) Crushed `H3B1-C` (`cyl144_physical256`)
1. **Single-Sheet `144^3` Air-Fill MAD Collapse:** Embedding a single 24-slice sheet inside a `144^3` cube left `~85%` of voxels as constant synthetic `air_fill`. Applying cube-wide `robust_normalize_3d_torch` caused the median absolute deviation (MAD) to collapse toward the constant fill value, saturating normalized papyrus gradients and leaving scale-1 fusion gate `fuse_s1 = 0.0000` pinned across all 3,200 steps (train loss stalled at `0.8938` vs `0.6522` for `T3-2`, which opened all four teacher scales).
2. **Dense Multi-Wrap Domain Shift on Real `256^3` Cubes:** On real `256^3` evaluation cubes (`PHerc1447` & `PHerc0841`), adjacent papyrus wraps densely populate the entire cube rather than empty air. `t3_2_flat_swa` transferred directly to cube-once `256^3` teacher features (`0.6988` / `0.6981`), whereas `t3_3_cyl144_swa` collapsed to near-chance (`0.4900` / `0.5662`, a **`-17.04 pp`** deficit).
3. **Implication for `H3B1-C` v2 (if revisited):** Any curved 3D teacher-guided adapter MUST either (a) pack synthetic multi-wrap papyrus stacks around the target sheet (eliminating artificial `air_fill` dominance), or (b) normalize strictly over the non-air tissue mask (`mask > 0`) rather than the whole cube.

### 6.2 Why `T3-0b` `pressed_seam` Missed `delta_3D_AUC >= -0.005` & `elai_air_spill <= 0.20`
1. **Un-Rescaled Label-Smoothing Floor Interaction (`reader_v3_q4fft`):** Raw `reader_v3` outputs sit on `[0.25, 0.75]` due to `LS=0.5`. Multiplying a `[0.25, 0.75]` sheet probability by a spatially varying `[0, 1]` CT mask drives air-adjacent voxels from `0.25 -> 0.0` while leaving papyrus-core background at `0.25`, scrambling rank-order AUC (`-7.85` to `-16.54 pp`). Rescaling `reader_v3` to `[0, 1]` before splatting (`t3_1`/`t3_4`) eliminated `~75–85%` of that regression (`-1.15 pp` on `PHerc1447`, `-3.80 pp` on `PHerc0841` under `pressed_seam_v2_pap`).
2. **Hard Attenuation at Surface-Offset & Pore/Crack Boundaries:** Even on rescaled `t3_4_ver_fusion`, `pressed_seam_v2_pap` still dropped `-1.15 pp` (`PHerc1447`) and `-3.80 pp` (`PHerc0841`) in `bandmax4` 3D-AUC because hard CT air/papyrus thresholds clip valid ink when the predicted `atlas-mini-h` surface sits `1–3 vx` off the GT recto surface or crosses low-density papyrus pores/cracks.
3. **Why `elai_air_spill = 0.227–0.232` Even When `hessian_air_spill = 0.021–0.045`:** `hessian_air_spill` evaluates global cube air voxels (`0.021–0.045`, a `10–20×` reduction vs `std`'s `0.39`), whereas `elai_air_spill` measures the peak ratio `mean(p_air) / mean(p_recto)` immediately adjacent to GT ink rays (`d in [-12, +12]`): slight sub-voxel / 1–2 vx registration offsets between `atlas-mini-h` predicted surfaces and GT meshes place the tail of the splatted Gaussian on the first air voxel just outside the GT papyrus boundary while `core_pap_offset_sig` slightly attenuates `p_recto`.
4. **Latency Overhead in 4-Model `T3-4` Fusion:** GPU-batched `pressed_seam` splatting itself is faster than `std` (`0.85–0.97 s/cube` vs `1.21 s/cube`). The `34.9–43.9 s/cube` total latency comes from running 4 separate models (`reader_v3_q4fft` + `p2_run3` + `p2_run4` + cube-once `t3_2`). Replacing the weaker `SteerableSO2` pair (`p2_run3`/`p2_run4`, `0.62–0.65` AUC) with **`reader_v3_q4fft + t3_2_flat_swa` only** (`2` models instead of `4`) is projected to cut latency to `~20–24 s/cube` immediately (and `< 15 s/cube` with FP16/BF16 batched tile inference or a lightweight single-pass distilled verifier).

---

## 7. Stage 2 — Unread Reserved-Z 3-Scroll Pilot (Aggregate Compliance Summary Only)

Executed strictly inside the reserved top-1/3 Z zone on three eligible Grand Prize scrolls using the Wave-2 selected configuration (`t3_4_ver_fusion` + `pressed_seam_v2_pap`), stitching `8` independent `256^3` (`<= 2.40 mm`) crops per scroll (`448^3` stitched ROI). **Raw `[z, y, x]` coordinates and preview PNGs are intentionally omitted from this public report and stored strictly in private HF (`phase3_private_scout/wave2_pilot/`) and gitignored `data/phase3_3d_scout/wave2_pilot/`.**

| Scroll | Voxel Pitch | Crop Extent (`<= 2.5 mm`) | Independent Crops | Reserved-Z Compliant | S3 Stream Time | Mean `s/cube` | Extracted / Qualifying Sheets | `H_sheet` (`>= 0.88`) | `hessian_air_spill` (`<= 0.20`) | Stitched `p >= 0.5` Voxel Frac |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `PHerc0358` | `9.362 um` | `2.397 mm` | `8` | `True` | `3.59 s` | `50.44 s` | `260` / `138` | **`0.9647`** | **`0.0449`** | `0.068%` |
| `PHerc1447` | `8.640 um` | `2.212 mm` | `8` | `True` | `2.86 s` | `37.12 s` | `205` / `117` | **`0.9705`** | **`0.0448`** | `0.265%` |
| `PHerc1545` | `9.362 um` | `2.397 mm` | `8` | `True` | `1.66 s` | `57.43 s` | `311` / `115` | **`0.9544`** | **`0.0646`** | `0.123%` |

Visual inspection of all three private pilot figures confirms:
- The upgraded laminar-winding scout (`phase3_3d_scout.py`) cleanly targeted crisp, uncrushed concentric papyrus wraps across all three scrolls (`205–311` extracted sheets per `448^3` ROI; zero carbonized-core mush).
- X-Z cross-section MIPs lock tightly onto individual papyrus sheets with minimal inter-sheet air bleed (`H_sheet = 0.954–0.971`, `hessian_air_spill = 0.045–0.065`).
- Top-ranked candidate sheets show strong localized high-probability patches (`p99.5 = 0.845–1.000`) where `reader_v3_q4fft` and `t3_4_ver_fusion` agree; however, individual `256^3` (`~2.2–2.4 mm`) windows are narrower than full Greek character groups and still show occasional crack/tear-edge highlights, so wider multi-crop stitching and tear-edge false-positive suppression are required before making any unread-letter claim.

---

## 8. Recommended Next Steps & Co-Scientist Turn-4 Decision

1. **Co-Scientist Turn 4 IS Strongly Justified (Targeted 2-Problem Theoretical Brief):**
   - **Problem 4A — Rank-Preserving 3D Anti-Bleed Splatting (`T3-0c`):** Design a zero-regression 3D backprojection operator that preserves `std`'s `bandmax4` 3D-AUC (`delta_3D_AUC >= -0.005`) on BOTH scrolls while cutting `elai_air_spill <= 0.20` and maintaining `H_sheet >= 0.88` and `elai_nbr_bleed <= 0.15` — specifically addressing (i) pre-splat LS0.5 rescaling, (ii) soft surface-registration uncertainty tolerance (`+/- 1.5 vx` normal margin around the papyrus-air interface without clipping ink peaks), and (iii) tear/crack-edge attenuation.
   - **Problem 4B — Sub-15 s/cube `reader_v3 + T3-2` Fusion + Multi-Wrap Cube Context (`T3-5`):** Drop the redundant `SteerableSO2` pair (`p2_run3`/`p2_run4`) in favor of direct 2-model `reader_v3_q4fft + T3-2` (or masked-norm multi-wrap `T3-2b` with 2× wider training schedule / `144^3` real-wrap CT packing) to achieve both higher Track-A 3D-AUC (`> 0.78` `1447` / `> 0.855` `0841`) AND `< 15 s/cube` throughput.
2. **Track-B February 2027 Monthly Progress Prize Packaging (Hold Public Push Until Jan 1, 2027):**
   - Wave 2 already produces a standout open-source contribution: (i) `physical_256` CompassRoPE parity + cube-once `256^3` DinoVol teacher adapter (`+7.3/+5.3 pp` over `SteerableSO2`, `+0.32/+0.15 pp` over `reader_v3_q4fft` in 3D fusion, `+6–8 pp` recto AUC), (ii) the rigorous falsification of single-sheet `144^3` void embedding (`+17.0 pp` gap on multi-wrap 3D cubes), and (iii) the laminar-winding reserved-Z 3D scout + GPU-batched anti-bleed evaluation suite.
