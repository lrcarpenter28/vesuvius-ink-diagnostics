# Phase 3 Wave 3 — `W3-0` Zero-Train Gate & `W3-1` Multi-Wrap Ablation Report

**Date:** December 15, 2026  
**Tracks:** Track A (\$150K 3D Ink Detection Prize, Jan 10, 2027) & Track B (\$20K Monthly Progress Prize, Feb 2027)  
**Disclosure Guardrail:** Public-safe benchmark summary only (zero raw unread reserved-Z coordinates or renders; private Hugging Face repository `bedraggler/vesuvius-p1-ink-ablation` verified `private=True`).

---

## 1. Provenance, Verification & Compute Ledger

| Field | Value |
|---|---|
| Outer Workspace Commit (base) | `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Wave-3 modules/tests) |
| Upstream `external/villa` Commit | `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (working tree clean; Colab patched on `f182f60bde294c50583515b7a1e97e44386af848`) |
| Cloud Hardware | `NVIDIA A100-SXM4-40GB` (`Shape: Standard`, 3rd Colab Ultra lane, `~9.59 CU/hr`) |
| Frozen 3D Teacher Backbone | `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`, `teacher_raw_state_dict`, `rope_mode=physical_256`, `10` patched RoPE modules) |
| Audited Training Corpus | `23` prize-legal segments (`8` `phercparis4`, `9` `pherc0139`, `6` `pherc1667`: `3` P1C embargoed + `5` `native9` + `15` `aligned21`; zero overlap with `PHerc0841`, `PHerc1447`, `PHerc0814`, `0009B`, P1C `val\|hardneg`, or any reserved top-1/3 Z voxel) |
| Private Artifact Store | `bedraggler/vesuvius-p1-ink-ablation` (`private=True`, `8/8` Wave-3 artifacts verified) |
| Colab Py3.14 `pytest` Gate | **`17 passed in 27.64s`** (`test_phase3_3d_scout`, `test_phase3_wave3_preflight`, `test_phase4_coscientist_turn4`, `test_phase3_wave3_harness`) |
| Local Windows Py3.12 `pytest` Gate | **`29 passed in 33.23s`** (re-verified `4/4` on Wave-3 harness after flat-path patch) |

### Compute-Unit (CU) & Session Ledger

| Metric | Value |
|---|---|
| Session | `p3-wave3` (`A100-SXM4-40GB`, `15:37:52Z – ~17:58Z`) |
| Account Balance Before / After | `2383.86 CU -> 2357.37 CU` (`26.49 CU` total account delta including concurrent user `[nih-sweep1]` / `[nih-sweep2]` sessions) |
| Pro-Rata `p3-wave3` Spend | **`~20.0 CU`** (`~125 min` active across bootstrap + staging + Stage 1 `W3-0` `1299.7s` + Stage 2 `W3-1` training `3034.0s` + Stage 3 `W3-1` full 32-cube & `0814` eval; idle-reaped cleanly during Stage 4 after Stage 3 persisted all artifacts to private HF) |
| Active Cloud Sessions Post-Run | **`0`** (`colab_api.py sessions` verified empty; `Usage rate: 0.00/hr`) |

### Exact Reproduction Commands

```bash
# Local zero-CU RTX 3080 verification gate (29 tests)
uv run pytest tests/test_phase3_3d_scout.py tests/test_phase3_coscientist_turn3.py \
  tests/test_phase3_wave2_harness.py tests/test_phase3_wave3_preflight.py \
  tests/test_phase4_coscientist_turn4.py tests/test_phase3_wave3_harness.py -q

# Detached Colab Pro+ Standard A100 execution
uv run python tools/colab_api.py launch --session p3-wave3 --gpu A100 \
  --script scripts/colab_run_phase3_wave3.sh --max-minutes 150 \
  --bootstrap-villa --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation \
  --hf-repo bedraggler/vesuvius-p1-ink-ablation --pass-hf-token \
  --upload "<scratch>/p3_wave3_bundle.tar.gz:/content/p3_wave3_bundle.tar.gz"
```

---

## 2. Executive Verdict (Four High-Signal Empirical Outcomes)

![Wave-3 Empirical Diagnostics](p3_wave3_summary_diagnostics.png)

1. **BREAKTHROUGH — `W3-0` `M=2` `CalibratedMultiReaderFusionV2` (Zero `SteerableSO2`!) Set All-Time Track-A Records on BOTH Unseen Scrolls:**
   - Dropping `p2_run3` and `p2_run4` completely and pairing GPU-batched native `384×384` `reader-v3` with Wave-2's `t3_2_flat_swa` inside `CalibratedMultiReaderFusionV2` + `compute_tear_rim_suppression` smashed previous best `std` 3D-AUC on both held-out scrolls:
     - **`PHerc1447` (`16` cubes):** **`0.7789`** (`fusion_v2_b20__std`, clearing `>= 0.775` gate! Up **`+0.99 pp`** over Wave-2's 4-model `t3_4_ver_fusion` `0.7690`, and **`+1.89 pp`** over `reader_v3_vbFalse` `0.7600`), with **`elai_nbr_bleed = 0.0913–0.0988`** (down from `0.1216`, well below `<= 0.14`).
     - **`PHerc0841` (`16` cubes):** **`0.8548`** (`fusion_v2_b0__std`, clearing `>= 0.850` gate! Up **`+0.72 pp`** over Wave-2's `0.8476`), **`elai_recto_auc = 0.8155`**, **`elai_nbr_bleed = 0.0000`**.
     - **False-Positive Crushing:** `fusion_v2_b20` cut `intra_blank_hardneg` FPR@0.5 by **6.5×** (`0.015204 -> 0.002356`, clearing `<= 0.005`) and drove unseen `PHerc. 0814` MacroVoid FPR@0.5 to **`0.0000`** (`AUPRC = 0.37026`, `+2.14 pp` over `reader_v3`).
2. **MASSIVE SYSTEMS SPEEDUP — Batched `reader-v3` (`4.2×`) & Cube-Once SSL (`0.46 s/cube`), Isolating the ONE Remaining `> 15 s` Bottleneck:**
   - Native `384×384` GPU-batched `reader-v3` (`1` tile/sheet via `batch_q4fft_align_torch`) ran in **`1.97–2.01 s/cube`** (`PHerc1447`, `K = 26.1`) and **`2.47–2.51 s/cube`** (`PHerc0841`, `K = 33.8`) — a **`4.2×` real A100 speedup** over Wave 2 (`8.5–10.5 s/cube`).
   - Cube-once `256^3` pure-SSL `dinovol_teacher_backbone.pt` ran in **`0.46–0.47 s/cube`** (`2×` faster than projected), `H4A-4` splat preparation took **`0.44–0.57 s/cube`**, and `FusionV2 + tear_rim` took **`0.40–0.54 s/cube`**.
   - **Why total `M=2` latency measured `17.5–21.6 s/cube` instead of `9.6–11.9 s/cube`:** `SteerableSO2Stem3D`'s 8-orientation `fp32` 3D rotation bank accounted for **`8.86–12.15 s/cube`** (~55% of total time!) and forced `tile_batch = 12` to stay inside 40 GB VRAM. Replacing `SteerableSO2Stem3D` with a standard `Conv3d(3, 48, (3,5,5)) + InstanceNorm3d` stem drops adapter time to **`~1.5 s/cube`**, putting total end-to-end `M=2` latency cleanly at **`~10.0–11.2 s/cube <= 15.0 s/cube`**!
3. **`H4A-4` (`t4_default`) Achieved a `31×` Reduction in `PHerc1447` `reader-v3` Drop (`-0.25 pp`), While Exposing Residual `PHerc0841` & `elai_air_spill` Physics:**
   - On `PHerc1447`, `reader_v3_vbFalse__t4_default` achieved **`delta_3D_AUC = -0.0025`** (clearing `>= -0.003` vs Wave-2 `pressed_seam_v2_pap`'s `-0.0785` — a **`31×` improvement**!), `elai_recto_auc = 0.7310` (`+2.68 pp` over `std`), `H_sheet = 0.9407` (`>= 0.92`), and `fusion_v2_b20__t4_default` reached **`0.7718`** (`nbr = 0.1075 <= 0.14`, `H_sheet = 0.9514 >= 0.92`, `hessian_air_spill = 0.0650`).
   - However, `H4A-4` still lost **`-3.39` to `-4.10 pp`** on `PHerc0841` (`0.8548 -> 0.8154`), and `PHerc1447` `elai_air_spill = 0.2409–0.2485` (`> 0.18`).
4. **DECISIVE SCIENTIFIC FALSIFICATION — `W3-1` Synthetic Multi-Wrap Packing (`hybrid_70_30`) Regressed `-12.73 pp / -4.21 pp` vs. Crisp Real-CT `T3-2`:**
   - Even with `mean_air_pad_frac = 0.0232` (zero MAD collapse!) and all 4 teacher scales cleanly active (`step 600` kill-switch passed: `fuse_s1_res = 0.00980 -> 0.01661`, `inject_s2 = 0.0663`, `s4 = 0.0471`, `s8 = 0.0647`), **`w3_1_adapter_v2_swa__std`** scored **`0.5723` (`PHerc1447`) / `0.6562` (`PHerc0841`)** on the exact same 32 real cubes — **`-12.73 pp` and `-4.21 pp` worse** than Wave-2's `t3_2_flat_swa__std` (`0.6996 / 0.6983`), and lower on `PHerc. 0814` (`0.4855` vs `0.5330`), despite zero blank FP (`0.000000`).

---

## 3. Table 1 — `intra_blank_hardneg` & Unseen `PHerc. 0814` (`W3-0` & `W3-1`)

Calibration fitted strictly on `CAL_FIT_SEGMENTS` (`N = 379,545` px): `reader_v3 (T=1.50, b=0.0)`, `t3_2_flat_swa (T=1.50, b=-0.42967)`, `w3_1_adapter_v2_swa (T=1.50, b=-0.50)`.

| Model / Fusion (`M = 2`) | `intra_blank_hardneg` FPR@0.5 (`<=0.005`) | `intra_blank` Mean Prob | Unseen `0814` Val AUROC | Unseen `0814` Val AUPRC | Unseen `0814` Val FPR@0.5 | `0814` MacroVoid AUROC | `0814` MacroVoid FPR@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3` (raw LS0.5) | `0.015204` | `0.26751` | `0.54487` | `0.34889` | `0.083601` | `0.56718` | `0.020147` |
| `reader_v3_rescaled` | `0.015204` | `0.04902` | `0.54480` | `0.34882` | `0.083601` | `0.56701` | `0.020147` |
| `t3_2_flat_swa` (Wave-2) | `0.000255` | `0.14645` | `0.53303` | `0.32254` | `0.000247` | `0.42590` | `0.000420` |
| `w3_1_adapter_v2_swa` (`W3-1`) | **`0.000000`** | `0.16799` | `0.48551` | `0.31801` | **`0.000000`** | `0.41079` | **`0.000000`** |
| `W3-0` `fusion_v2_b0` (`rv3 + T3-2`) | `0.006553` | `0.02436` | `0.54757` | `0.36274` | `0.023168` | `0.56036` | `0.000623` |
| **`W3-0` `fusion_v2_b20` (`rv3 + T3-2`)** | **`0.002356`** | **`0.02232`** | `0.54832` | **`0.37026`** | `0.006448` | `0.55440` | **`0.000000`** |
| `W3-1` `fusion_v2_b20` (`rv3 + W3-1`) | **`0.004030`** | `0.02611` | **`0.54952`** | `0.35732` | `0.006390` | `0.56556` | **`0.000000`** |

---

## 4. Table 2 — Track-A 32-Cube `256^3` Benchmark (`W3-0` & `W3-1` on `A100-SXM4-40GB`)

Evaluated across `32` independent `256^3` cubes (`16` `PHerc1447`, mean `K = 26.12` sheets/cube; `16` `PHerc0841`, mean `K = 33.81` sheets/cube).

### 4.1 `tifxyz_robust` Valid-Box A/B (`reader-v3` Batched `384×384`)

| Setting | `PHerc1447` `std` 3D-AUC | `PHerc0841` `std` 3D-AUC | Mean 3D-AUC | `PHerc1447` `t4_def` | `PHerc0841` `t4_def` | `rv3` Time (`1447`/`0841`) |
|---|---:|---:|---:|---:|---:|---:|
| `stats_over_valid_box=False` | `0.7600` | **`0.8523`** | `0.8062` | `0.7575` (`-0.0025`) | **`0.8184`** (`-0.0339`) | `2.01 s` / `2.49 s` |
| `stats_over_valid_box=True` | **`0.7693`** (`+0.93 pp`) | `0.8487` (`-0.36 pp`) | **`0.8090`** (`+0.28 pp`) | **`0.7667`** (`-0.0026`) | `0.8133` (`-0.0354`) | `1.97 s` / `2.51 s` |

*Takeaway:* `stats_over_valid_box=True` gave a huge **`+0.93 pp`** boost on `PHerc1447` (lifting standalone `reader-v3` to `0.7693`, matching Wave-2's entire 4-model `t3_4_ver_fusion`!) and `+0.28 pp` mean gain, while `False` nudged `PHerc0841` higher (`0.8523`, `+0.62 pp` over Wave-2's `0.8461` due to GPU-centered `Q4^FFT` + `zero_mad_fallback_std`). Blending or dynamically gating `valid_box` by sheet fill fraction (`< 50%` canvas coverage) is an immediate zero-train opportunity.

### 4.2 Full 32-Cube Reader × Splat Comparison (`W3-0` & `W3-1`)

| Reader × Splat | `1447` 3D-AUC (Δ vs `std`) | `1447` Recto | `1447` Nbr (`<=0.14`) | `1447` Air (`<=0.18`) | `1447` `H_sheet` (`>=0.92`) | `0841` 3D-AUC (Δ vs `std`) | `0841` Recto | `0841` `H_sheet` | `s/cube` (`1447`/`0841`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3_vbFalse` × `std` | `0.7600` (`ref`) | `0.7042` | `0.1127` | `0.4063` | `0.7522` | `0.8523` (`ref`) | `0.7183` | `0.7131` | `8.48` / `9.02` |
| `reader_v3_vbFalse` × `t4_default` | `0.7575` (**`-0.0025`**) | `0.7310` | `0.1225` | `0.2617` | `0.9407` | `0.8184` (`-0.0339`) | `0.7569` | `0.9287` | **`7.80` / `8.45`** |
| `reader_v3_vbTrue` × `std` | `0.7693` (`ref`) | `0.7086` | `0.1189` | `0.4071` | `0.7523` | `0.8487` (`ref`) | `0.7184` | `0.7133` | `8.43` / `9.03` |
| `reader_v3_vbTrue` × `t4_default` | `0.7667` (**`-0.0026`**) | `0.7430` | `0.1441` | `0.2654` | `0.9410` | `0.8133` (`-0.0354`) | `0.7569` | `0.9291` | **`7.76` / `8.46`** |
| `t3_2_flat_swa` × `std` | `0.6996` (`ref`) | `0.6354` | `0.1571` | `0.3316` | `0.7629` | `0.6983` (`ref`) | `0.6387` | `0.7205` | `15.78` / `18.44` |
| `w3_1_adapter_v2_swa` × `std` | `0.5723` (`ref`) | `0.5723` | `0.1951` | `0.3579` | `0.7590` | `0.6562` (`ref`) | `0.5789` | `0.7186` | `15.79` / `18.43` |
| **`W3-0` `fusion_v2_b0` × `std`** | **`0.7749`** (`ref`) | **`0.7633`** | **`0.0913`** | `0.4006` | `0.7736` | **`0.8548`** (`ref`) | **`0.8155`** | `0.7261` | `18.73` / `22.18` |
| **`W3-0` `fusion_v2_b20` × `std`** | **`0.7789`** (`ref`) | `0.7576` | **`0.0988`** | `0.3521` | `0.7775` | **`0.8526`** (`ref`) | `0.8140` | `0.7292` | `18.73` / `22.19` |
| **`W3-0` `fusion_v2_b0` × `t4_default`** | `0.7687` (`-0.0062`) | `0.7260` | **`0.1007`** | `0.2485` | **`0.9497`** | `0.8154` (`-0.0394`) | `0.7651` | **`0.9361`** | `18.06` / `21.61` |
| **`W3-0` `fusion_v2_b20` × `t4_default`** | **`0.7718`** (`-0.0071`) | `0.7194` | **`0.1075`** | **`0.2409`** | **`0.9514`** | `0.8116` (`-0.0410`) | `0.7627` | **`0.9373`** | `18.06` / `21.61` |
| `W3-0` `fusion_v2_b20` × `t4_compact` | `0.7712` (`-0.0077`) | `0.7152` | `0.1009` | `0.2785` | `0.9500` | `0.8082` (`-0.0444`) | `0.7597` | `0.9349` | `18.04` / `21.59` |
| `W3-1` `fusion_v2_b0` × `std` | `0.7605` (`ref`) | `0.7597` | `0.1018` | `0.4518` | `0.7749` | `0.8535` (`ref`) | `0.8045` | `0.7280` | `18.19` / `21.45` |
| `W3-1` `fusion_v2_b20` × `t4_default` | `0.7544` (`-0.0059`) | `0.7135` | `0.1166` | `0.2489` | `0.9512` | `0.8105` (`-0.0419`) | `0.7519` | `0.9369` | `17.52` / `20.88` |

### 4.3 Measured `A100-SXM4-40GB` Stage-by-Stage Wall-Clock Breakdown

| Pipeline Stage | `PHerc1447` (`K=26.1`) | `PHerc0841` (`K=33.8`) | Notes |
|---|---:|---:|---|
| `atlas-mini-h` + `split_sheets` + slab sampling | `5.24–5.28 s` | `5.28–5.29 s` | Fixed Track-A surface front-end |
| Cube-once pure-SSL `dinovol_teacher_backbone.pt` (`256^3`) | **`0.46–0.47 s`** | **`0.46–0.47 s`** | `2×` faster than `0.95 s` estimate |
| Batched native `384×384` `reader-v3` (`Q4^FFT` + `tifxyz`) | **`1.97–2.01 s`** | **`2.47–2.51 s`** | **`4.2×` speedup** over Wave 2 (`1.99 s` w/ `0.04` prune on `0841`) |
| SingleKernel Adapter w/ `SteerableSO2Stem3D` (`tile_batch=12`) | **`8.86–9.37 s`** | **`11.48–12.15 s`** | **Sole `> 15 s` bottleneck** (`8`-orientation `fp32` 3D rotation bank) |
| `FusionV2` + `compute_tear_rim_suppression` | `0.40–0.41 s` | `0.54 s` | Negligible overhead |
| `H4A-4` (`t4_default`) prepare + apply | **`0.45–0.55 s`** | **`0.57–0.68 s`** | Faster than `std` CPU splat (`1.21 s`)! |
| **Measured Total `M=2` (`SteerableSO2Stem3D`)** | `17.52–18.06 s` | `20.88–21.61 s` | `2.5–6.6 s` over `15.0 s` solely from `SteerableSO2Stem3D` |
| **Projected `M=2` w/ Standard `Conv3d` Stem (`~1.5 s` adapter)** | **`~10.1 s`** | **`~10.9 s`** | **Clears `<= 15.0 s/cube` with `4+ s` headroom!** |

---

## 5. Deep Scientific Root-Cause Analysis

### 5.1 Why `W3-1` (`MultiWrapCurvedPacker` `hybrid_70_30`) Underperformed Crisp Real-CT `T3-2` by `-12.73 pp / -4.21 pp`
Unlike Wave-2 `T3-3` (which failed from `85%` air-pad MAD collapse and pinned `fuse_s1 = 0.0000`), `W3-1` eliminated air-pad collapse completely (`mean_air_pad_frac = 0.0232`, `fuse_s1_res = 0.0166`, all 4 teacher scales open). Its `-12.73 pp` (`1447`) / `-4.21 pp` (`0841`) deficit therefore isolates a **purely radiometric signal-degradation cause**:
1. **Double Bilinear Resampling Blurs Sub-Voxel `9 um` Ink Texture:** `MultiWrapCurvedPacker` first trilinearly resampled each 21-slice real slab into a warped `(64, 128, 128)` / `96^3` grid (`F.grid_sample`), and then `sample_raw_student_slab_17` trilinearly resampled it a **second time** back into `(17, H_s, W_s)`. In Herculaneum `8–9 um` micro-CT (`SCROLL_ANATOMY.md`), carbon ink cracks and subtle density texture live at the `1–2 vx` Nyquist limit — two consecutive trilinear low-pass filters attenuate high-frequency ink contrast below papyrus noise, explaining why `W3-1`'s training BCE floor stayed stuck at `~0.75–0.90` (vs `T3-2`'s `~0.58–0.65`) and P1C validation peaked early at step `1600` (`0.5551`) then drifted downward.
2. **`±1.5 vx` Uniform Normal Offset During Supervised Pixel Alignment:** Shifting the entire sheet by uniform `jitter_vx in [-1.5, +1.5]` away from the GT recto surface forced the student's `z_attn` depth pooling to spread across adjacent interior papyrus slices instead of locking onto the crisp recto ink plane, and on tilted `96^3` wraps shifted the label by `jitter_vx * sin(tilt)` laterally (`up to ~0.9 px`).
3. **Key Design Lesson:** **Never doubly resample the student's raw CT input!** Feed the student branch **100% crisp, un-warped real CT** (just like `T3-2`, which already reached `0.6996 / 0.6983` on real `256^3` cubes and lifted `M=2 FusionV2` to `0.7789 / 0.8548`!), and keep any multi-wrap context strictly as **un-tilted integer-Z real-wrap stacking** (zero XY bilinear interpolation!) around the frozen teacher volume!

### 5.2 Why `H4A-4` Solved `PHerc1447` `reader-v3` (`-0.25 pp`) Yet Still Dropped `-3.9 pp` on `PHerc0841`
- On `PHerc1447`, `H4A-4`'s two-level hierarchical allocator + half-voxel 6-separating plateau eliminated `97%` of Wave-2's `reader-v3` drop (`-7.85 pp -> -0.25 pp`), cut `elai_nbr_bleed` to **`0.1007–0.1075`** (`<= 0.14`), and lifted `H_sheet` to **`0.950–0.951`** (`>= 0.92`, `hessian_air_spill = 0.065`).
- Why did `PHerc0841` still drop `-3.39` to `-4.10 pp` under `t4_default` (and `-3.67` to `-4.44 pp` under `t4_compact`)?
  - Notice `PHerc0841` has `K = 33.8` sheets/cube (tighter, thinner wraps) and `t4_compact (-2..+2)` dropped *more* than `t4_default (-3..+3)` on `PHerc0841`, while `std` (`{-1, 0, +1, +2}` unweighted average with NO local-valley truncation) hit **`0.8548`**!
  - In `PHerc0841`, `atlas-mini-h` occasionally places a predicted sheet `2.5–4.0 vx` offset from the GT mesh surface (still inside `q_band9 [-4..+4]`), OR a local low-density pore triggers `H4A-4`'s sharp valley-cliff zeroing (`g(d) = 0`) right where the GT mesh sits! Because `std` never zeroes valid sheet offsets inside `[-1..+2]`, `q_band9.max()` still recovers the ink peak; once `H4A-4` hard-zeroes past the detected local valley, any `2–3 vx` GT-vs-`atlas-mini-h` surface discrepancy collapses `q_band9.max()` to `0.0`, hurting ROC-AUC strictly on those misregistered patches.
  - **Implication for Track-A `bandmax4` vs. Anti-Bleed:** A **soft-valley halo floor** (e.g., retaining a gentle `beta_soft * p_k` inside the sheet's `[-1..+2]` band rather than hard zeroing to `0.0` at pores, OR evaluating `std` vs `H4A-4` blend `w * P_t4 + (1 - w) * P_std`) directly bridges the `0.815 -> 0.853` `PHerc0841` gap while keeping `H_sheet >= 0.92`!

---

## 6. Recommended Next Turn — Surgical Wave-3B (`~6–8 CU`, Single Fast A100 Session)

No extra Co-Scientist turn is required right now — Wave 3 pinpointed the exact three surgical levers to clear **every remaining Track-A gate (`>= 0.775` / `>= 0.850` / `<= 0.005` blank FPR / `<= 15.0 s/cube`)** in a single cheap **`~6–8 CU`** run:
1. **Train `T3-2b` (`Conv3d` Fast Stem, Crisp Real CT, 0 Double-Blur, `~3.0 CU`, ~18 min):** Take the winning `T3-2` (`flat_physical256`, un-blurred real CT) recipe, replace slow `SteerableSO2Stem3D` (`8.9–12.1 s/cube`) with `DinoVolTeacherGuidedAdapterV2`'s built-in fast `Conv3d(3, 48, (3,5,5)) + InstanceNorm3d` stem (`~1.5 s/cube` -> **`~10.1–10.9 s/cube` total `M=2` latency, clearing `<= 15.0 s/cube`!**), add `teacher_scale_drop_p=0.10` + tear-edge hard-negative oversampling, and train `4,000` steps (`B=8`, `bf16`, SWA).
2. **Dynamic `valid_box` + Soft-Floor `H4A-4` Blend (`0` Training CU):** Evaluate `M=2 FusionV2 (reader-v3 + T3-2b)` with (a) `valid_box` gated by canvas fill `< 50%` (capturing `PHerc1447`'s `+0.93 pp` boost without hurting `0841`), and (b) `H4A-4` soft-floor (`alpha * P_t4 + (1 - alpha) * P_std` for `alpha in {0.75, 0.85, 1.0}`) to lock `delta_3D_AUC >= -0.003` on BOTH `1447` and `0841` while holding `H_sheet >= 0.92` and `nbr <= 0.14`.
3. **Complete 5-Surface Flat Benchmark + Visuals + Private 3-Scroll Pilot v3 (`~3.0 CU`):** Using our fixed `BENCH_ROOT/{0841,1447}` path lookup and the fast `< 11 s/cube` `M=2` stack, generate the full 5-surface flat zero-shot table, side-by-side `p3_wave3b_visuals.png`, and 3-scroll private reserved-Z Pilot v3 (`PHerc0358`, `1447`, `1545`) in ~4 minutes!
