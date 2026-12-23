# Co-Scientist Turn-4 Research Tournament Brief: Rank-Preserving 3D Anti-Bleed Splatting, Multi-Wrap Contextual DinoVol Adapters & Sub-15 s/Cube Fusion

**Project:** Vesuvius Challenge — Herculaneum Micro-CT 3D Ink Detection & Cross-Scroll Transfer  
**Date:** December 15, 2026  
**Workspace Commits:** Outer `2291886f3d941c284e7feb5d048ee635b80035ea` | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3`  
**Prior Turn Anchor:** `turn3_3d_seam_tournament/TURN3_TOURNAMENT_REPORT.md` & `turn3_operators.py` (all vendored, unit-tested `18/18` passing on Windows Py3.12 and Linux Colab Py3.14, and empirically evaluated end-to-end on real Herculaneum scrolls in Phase 3 Wave 2).

---

## 1. Strategic Context, Deadlines & Non-Negotiable Prize-Compliance Rules

We have **26 days** remaining to **Track A (`\$150K` 3D Ink Detection Prize, January 10, 2027)**, followed by **Track B (`\$20K` February 2027 Monthly Progress Prize)** and **June 25, 2027 (`\$50K` First Letters & `PHerc. Paris. 4` Title Prizes)**.

### 1.1 Hard Compliance Boundaries (Zero Exceptions)
1. **Track-A Crop-Local Contract:** Inference runs strictly on independent 3D crops `<= 2.5 mm` per side (`256^3` at `8.0–9.6 um/vx` -> `2.05–2.46 mm`) inside the **reserved top-1/3 Z zone** (`z >= floor(2 * Z / 3)`) of the 13 eligible Grand Prize scroll volumes, with **zero external segmentation input**.
2. **Zero Reserved-Z & Holdout Leakage:**
   - **Strictly ALLOWED assets:**
     - `AlexSychovUN/atlas-mini-h-allowed` (surface extractor trained strictly on `12,868` non-reserved `z < floor(2*Z/3)` cubes; yields `pts_k`, `nrm_k`, `msk_k`, dense `band_3d`, dense `normal_3d`, plus free multi-scale features `tokens /8: 480`, `embed_skips /4: 128`, `/2: 64`, `/1: 32`, and `decoder.refine /1: 32`).
     - Frozen SSL teacher `scrollprize/g256_compassrope_qknorm_step_781000` (`teacher_raw_state_dict`, rev `b84d07080a77ae12a76df6bd3e5a46a6e302b0ae`, `patch_size=(8,8,8)`, `embed_dim=480`, `depth=10`, `num_heads=10`, `qk_norm=True`, `swiglu_mlp=True`, `rope_type="compass"`, `normalize_coords="separate"`).
     - `reader-v3` (Domenico Russo, `384x384` patch, `D=17` layers, `LS=0.5` -> raw `[0.25, 0.75]`) and optional plug-in slot for `argus-v3`.
     - Our **23-segment zero-leakage supervised corpus** (`8` `phercparis4`, `9` `pherc0139`, `6` `pherc1667`: `3` P1C embargoed + `5` `native9` + `15` `aligned21`; `0` provenance violations; strictly disjoint from `PHerc0841`, `PHerc1447`, `PHerc0814`, `0009B`, P1C `val|hardneg`, and all top-1/3 Z GP slices).
   - **Strictly DISALLOWED assets:** `DINOVOL v3 9.6 um` (`villa #2946`), `jeff-sub8`, base `Qualzz20/atlas-mini-h`, any reserved top-1/3 Z voxel in training/calibration, and any whole-scroll GP pseudo-labels.
3. **Anti-Toy-Data Discipline:** Never claim ink-detection accuracy from synthetic fixtures. Verification tests in `turn4_operators.py` must strictly verify operator mathematics, peak-rank invariance under 3D surface tilt, pressed-seam/air-gap isolation, normalization stability across variable air fractions, RoPE parity, GPU throughput, memory footprint, and `fp16`/`bf16` numerical stability.
4. **Wave-3 Compute & VRAM Envelope:** Each Wave-3 Colab Pro+ session (`1x A100-40GB/80GB` or `G4 RTX PRO 6000 96GB`) must stay strictly under **`<= 15–18 CU`** (`< 20 CU` human gate) and **`<= 16 GB` training VRAM** (`bfloat16`/`float16` AMP for neural modules, strict `float32` for all physics barriers, reductions, FFT/orientation tensors, and competitive splat accumulators).

---

## 2. Empirical Ground Truth from Phase 3 Wave 2 (Turn-3 Benchmarks on Real Scrolls)

Every Turn-3 operator was evaluated on real unseen Herculaneum micro-CT (`PHerc. 0814`, `PHerc. 0841`, `PHerc. 1447`, and 32 real `256^3` Track-A cubes). Wave 2 achieved **two major breakthroughs** and **isolated two exact failure mechanisms** that define Turn 4.

### 2.1 Table A — Calibration (`N=379,545`), `intra_blank_hardneg` (`N=282,624`) & Unseen `PHerc. 0814`

| Model | `intra_blank_hardneg` FPR@0.5 | `intra_blank_hardneg` Mean Prob | `0814` Val AUROC | `0814` Val AUPRC | `0814` MacroVoid AUROC | `0814` MacroVoid FPR@0.5 |
|---|---:|---:|---:|---:|---:|---:|
| `reader_v3` (raw LS0.5) | `0.015204` | `0.26751` | `0.5449` | `0.3489` | `0.5672` | `0.020147` |
| `p2_ens_34_final2400` (`SteerableSO2`) | `0.001387` | `0.19924` | **`0.6580`** | **`0.5216`** | **`0.6647`** | `0.000440` |
| `t3_2_flat_swa` (`H3B1-B`, 3.90M params) | `0.000255` | `0.14642` | `0.5369` | `0.3262` | `0.4326` | `0.000105` |
| `t3_3_cyl144_swa` (`H3B1-C`, 3.90M params) | **`0.000000`** | `0.14985` | `0.5219` | `0.3176` | `0.4129` | **`0.000000`** |
| `t3_1_rescaled_fusion` (`rv3 + P2-ens34`) | `0.012773` | `0.04306` | `0.5667` | `0.3695` | `0.5877` | `0.011123` |
| `t3_4_ver_fusion` (`rv3 + [P2+T3-2]`) | `0.011153` | **`0.03952`** | `0.5581` | `0.3641` | `0.5762` | `0.008557` |
| `t3_4_prim_fusion` (`M=3: 0.65 rv3 + 0.35 T3-2`) | `0.001479` | `0.04198` | `0.5816` | `0.4000` | `0.5952` | **`0.000000`** |

### 2.2 Table B — Full 5-Surface Flat Zero-Shot Benchmark (`10.55M` Held-Out Pixels)

| Model | `0841_w00` AUC (clD) | `0841_agA` AUC (clD) | `0841_agB` AUC (clD) | **Mean `0841` AUC (clD)** | `1447_w058` AUC (clD) | `1447_w060` AUC (clD) | **Mean `1447` AUC (clD)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3_q4fft` | **`0.9102`** (`0.7302`) | `0.8128` (`0.6573`) | `0.8369` (`0.6421`) | **`0.8533`** (**`0.6765`**) | **`0.8586`** (`0.6768`) | `0.7737` (`0.5152`) | `0.8161` (`0.5960`) |
| `p2_ens_34_final2400` | `0.6424` (`0.3653`) | `0.7161` (`0.5033`) | `0.6022` (`0.2546`) | `0.6536` (`0.3744`) | `0.6268` (`0.3457`) | `0.6282` (`0.3661`) | `0.6275` (`0.3559`) |
| `t3_3_cyl144_swa` (`H3B1-C`) | `0.6062` (`0.3406`) | `0.6714` (`0.4765`) | `0.6460` (`0.3166`) | `0.6412` (`0.3779`) | `0.6104` (`0.3627`) | `0.5832` (`0.3644`) | `0.5968` (`0.3635`) |
| **`t3_2_flat_swa` (`H3B1-B`)** | `0.7081` (`0.4020`) | `0.7634` (`0.5772`) | `0.7083` (`0.2802`) | `0.7266` (`0.4198`) | `0.6953` (`0.3780`) | `0.6657` (`0.4088`) | `0.6805` (`0.3934`) |
| **`t3_2_flat_swa_tta` (4-way D4)** | `0.7110` (`0.4040`) | `0.7742` (`0.5868`) | `0.7225` (`0.3176`) | `0.7359` (`0.4361`) | `0.7067` (`0.4243`) | `0.6792` (`0.4312`) | `0.6930` (`0.4277`) |
| `t3_1_rescaled_fusion` | `0.9077` (`0.6967`) | `0.8141` (`0.6426`) | `0.8306` (`0.6230`) | `0.8508` (`0.6541`) | `0.8549` (`0.6688`) | `0.7777` (`0.5094`) | `0.8163` (`0.5891`) |
| **`t3_4_ver_fusion`** | `0.9077` (`0.7186`) | `0.8184` (`0.6605`) | `0.8325` (`0.6402`) | `0.8529` (`0.6731`) | `0.8560` (`0.6735`) | `0.7790` (`0.5218`) | `0.8175` (**`0.5977`**) |
| **`t3_4_prim_fusion` (`M=3`)** | `0.9047` (`0.6914`) | **`0.8224`** (`0.6758`) | `0.8277` (`0.4570`) | `0.8516` (`0.6081`) | `0.8552` (`0.6333`) | **`0.7826`** (`0.4811`) | **`0.8189`** (`0.5572`) |

*Paired 512-px block bootstrap 95% CIs:* `t3_3_cyl144_swa` vs `t3_2_flat_swa` = `-0.1019 [-0.1659, -0.0272]` on `0841_w00` (`N=11` tiles) and `-0.0849 [-0.1125, -0.0496]` on `1447_w058` (`N=24` tiles) — statistically significant falsification of single-sheet `144^3` void embedding on both scrolls.

### 2.3 Table C — Track-A `256^3` 32-Cube (`16 PHerc1447 + 16 PHerc0841`) `T3-0b` Splat & `T3-4` Matrix

Dense `atlas-mini-h-allowed` field audit: `band_3d=16/16, normal_3d=16/16` on both scrolls. Cube-once `256^3` DinoVol teacher inference across BOTH adapters took `310.5s` on `PHerc1447` (`9.70 s/cube/adapter`) and `400.2s` on `PHerc0841` (`12.51 s/cube/adapter`).

| Reader × Splat Preset | `1447` 3D-AUC (Δ vs `std`) | `1447` Recto | `1447` Nbr (`<=0.15`) | `1447` Air (`<=0.20`) | `1447` `H_sheet` (`>=0.88`) | `1447` `H_air` | `0841` 3D-AUC (Δ vs `std`) | `0841` Air | `s/cube` (`1447`/`0841`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3_q4fft` × `std` | `0.7658` (`ref`) | `0.7055` | `0.1276` | `0.3818` | `0.7526` | `0.4072` | `0.8461` (`ref`) | `0.3507` | `12.35` / `14.56` |
| `reader_v3_q4fft` × `pressed_seam_v1` | `0.6536` (`-0.1122`) | `0.6118` | `0.1278` | `0.3225` | `0.9785` | `0.0284` | `0.6860` (`-0.1601`) | `0.2073` | `12.00` / `14.30` |
| `reader_v3_q4fft` × `pressed_seam_v2_pap` | `0.6873` (`-0.0785`) | `0.6287` | `0.1382` | `0.2565` | `0.9642` | `0.0478` | `0.7237` (`-0.1224`) | `0.2339` | `12.00` / `14.25` |
| `reader_v3_q4fft` × `pressed_seam_v2_balanced` | `0.6803` (`-0.0855`) | `0.6247` | `0.1375` | `0.2521` | `0.9817` | `0.0243` | `0.7147` (`-0.1314`) | `0.2262` | `12.02` / `14.25` |
| `t3_2_flat_swa` × `std` | `0.6988` (`ref`) | `0.6347` | `0.1564` | `0.3342` | `0.7628` | `0.3847` | `0.6981` (`ref`) | `0.2757` | `10.91` / `13.73` |
| `t3_2_flat_swa` × `pressed_seam_v2_pap` | `0.6610` (`-0.0378`) | `0.5933` | `0.1617` | `0.2578` | `0.9664` | `0.0447` | `0.6250` (`-0.0731`) | `0.2070` | `10.56` / `13.41` |
| `t3_3_cyl144_swa` × `std` | `0.4900` (`ref`) | `0.5326` | `0.1186` | `0.3770` | `0.7560` | `0.3996` | `0.5662` (`ref`) | `0.2988` | `10.92` / `13.73` |
| `t3_1_rescaled_fusion` × `std` | `0.7615` (`ref`) | `0.7649` | `0.1327` | `0.3673` | `0.7611` | `0.3915` | `0.8444` (`ref`) | `0.7046` | `25.55` / `31.66` |
| **`t3_4_ver_fusion` × `std`** | **`0.7690`** (`ref`) | **`0.7676`** | **`0.1216`** | `0.3475` | `0.7627` | `0.3882` | **`0.8476`** (`ref`) | `0.5764` | `35.25` / `44.16` |
| **`t3_4_ver_fusion` × `pressed_seam_v2_pap`** | `0.7575` (`-0.0115`) | `0.7445` | **`0.1454`** | `0.2309` | **`0.9661`** | `0.0452` | `0.8096` (`-0.0380`) | `0.3529` | `34.90` / `43.84` |
| `t3_4_ver_fusion` × `pressed_seam_v2_balanced` | `0.7536` (`-0.0154`) | `0.7400` | **`0.1470`** | `0.2271` | **`0.9827`** | `0.0229` | `0.8012` (`-0.0464`) | `0.3356` | `34.92` / `43.84` |
| `t3_4_ver_fusion` × `pressed_seam_v2_bal_dense` | `0.7530` (`-0.0160`) | `0.7377` | **`0.1437`** | `0.2323` | **`0.9841`** | `0.0212` | `0.7988` (`-0.0488`) | `0.3329` | `35.01` / `43.92` |
| **`t3_4_prim_fusion` × `std`** | **`0.7732`** (`ref`) | `0.7589` | **`0.1470`** | `0.3275` | `0.7675` | `0.3767` | `0.8458` (`ref`) | `0.4768` | `35.25` / `44.16` |
| `t3_4_prim_fusion` × `pressed_seam_v2_pap` | `0.7551` (`-0.0181`) | `0.7254` | `0.1603` | `0.2322` | `0.9670` | `0.0439` | `0.7949` (`-0.0509`) | `0.3006` | `34.90` / `43.84` |

### 2.4 Table D — Aggregate Stage-2 Unread Reserved-Z Pilot Telemetry (Coordinates Redacted)

Ran `t3_4_ver_fusion + pressed_seam_v2_pap` across `8` independent `256^3` (`<= 2.40 mm`) crops per scroll (`448^3` stitched ROI) on three eligible Grand Prize scrolls strictly in reserved top-1/3 Z:
- `PHerc0358` (`9.362 um`): `260` extracted sheets (`27–36` sheets/cube), `H_sheet = 0.9647`, `hessian_air_spill = 0.0449`, mean **`50.44 s/cube`**.
- `PHerc1447` (`8.640 um`): `205` extracted sheets (`22–30` sheets/cube), `H_sheet = 0.9705`, `hessian_air_spill = 0.0448`, mean **`37.12 s/cube`**.
- `PHerc1545` (`9.362 um`): `311` extracted sheets (`32–46` sheets/cube), `H_sheet = 0.9544`, `hessian_air_spill = 0.0646`, mean **`57.43 s/cube`**.
- **Qualitative visual observation from private pilot inspection:** Concentric laminar wraps are razor-sharp and X-Z MIPs lock tightly onto sheets with negligible air bleed, **but** several top-ranked 2D sheets exhibit false-positive rim highlights along abrupt papyrus tears, delamination holes, and `valid_mask` cutout edges where high-contrast Paganin edge fringes trigger `reader-v3`.

---

## 3. Challenge 4A (`T4-A`): Rank-Preserving, Tilt-Invariant 3D Anti-Bleed Splatting & Tear-Rim Suppression

**Goal:** Eliminate the `-1.15` to `-3.80 pp` (`PHerc1447`/`PHerc0841`) 3D-AUC drop of `pressed_seam_v2_pap` AND push `elai_air_spill` from `0.227–0.232` strictly to **`<= 0.16` (`<= 0.20` hard gate)** while preserving `H_sheet >= 0.92`, `elai_nbr_bleed <= 0.14`, and GPU splat latency `< 1.0 s/cube`.

### 3.1 Exact Mathematical Definitions of the Three 3D Benchmark Scorers

Design directly against the exact evaluation functionals used in `scripts/colab_eval_phase3_wave2.py` and `src/vesuvius_lab/phase2_metrics.py`:

1. **Standard Reference Splat (`_splat_std_cube`):**
   - For every valid sheet pixel `(k, y, x)` with `msk_k[k, y, x] == True`, accumulates `out_val[round(p + d*n)] += prob_2d[k, y, x]` and `out_wt[round(p + d*n)] += 1.0` for `d in {-1, 0, +1, +2}`, then outputs `out_val / out_wt`.
   - Notice its crucial mathematical invariant: on any uncontested sheet `k`, even if multiple `(d, y, x)` rays round to the same voxel `v`, `out[v] = (m * prob_2d) / m == prob_2d` identically — **zero tilt-dependent attenuation and zero CT-density rank modulation**.
2. **`auc_3d_bandmax4`:**
   - For every GT surface point `p_gt` with inward normal `n_gt` strictly inside `[8, 248)^3`:
     $$s_{\text{3D}}(p_{\text{gt}}) = \max_{d \in \{-4, -3, \dots, +4\}} P_{\text{3D}}\!\left(\operatorname{clip}\!\left(\operatorname{rint}(p_{\text{gt}} + d \cdot n_{\text{gt}}), 0, 255\right)\right)$$
   - `auc_3d_bandmax4 = ROC_AUC(y_gt, s_3D)`.
3. **`evaluate_3d_antibleed` (`score_antibleed_from_cache`):**
   - Samples `P_3D` via **trilinear interpolation** (`scipy.ndimage.map_coordinates(..., order=1, mode="nearest")`) along `offsets = [-12..+12]` from the GT surface `(sx, sy, sz)` along GT normals `(nx, ny, nz)` -> `pred_slab[H, W, 25]`.
   - `detect_sheet_geometry` computes the **cube-median CT profile** `prof[k] = median(ct_slab[:, :, k][surface_mask])` to locate scalar offsets `d_recto`, `d_gap_neg`, `d_gap_pos`, `d_nbr_neg`, `d_nbr_pos` (typically `|d_gap| in [3, 5]` vx and `|d_nbr| >= 7` vx).
   - `recto_map = max_{|d - d_recto| <= 2} pred_slab`, `elai_recto_auc = ROC_AUC(y_true, recto_map[m_eval])`.
   - `worst_nbr_auc = max_{side in {neg, pos}} ROC_AUC(y_side, max_{|d - d_nbr| <= 2} pred_slab)`.
   - `elai_nbr_bleed = max(0, worst_nbr_auc - 0.5) / max(elai_recto_auc - 0.5, 1e-4)`.
   - `bg_floor = percentile(pred_slab[supported], 10)`.
   - `exc_recto = mean(max(0, recto_map[m_ink] - bg_floor))`.
   - `gap_ks = {k : exists g in {d_gap_neg, d_gap_pos} with |offsets[k] - g| <= 1}`.
   - `gap_exc = mean(max(0, mean_{k in gap_ks}(pred_slab[..., k])[gap_mask] - bg_floor))`.
   - **`elai_air_spill = gap_exc / max(exc_recto, 1e-6)`**.
4. **`evaluate_unsupervised_3d_localization` (`score_unsup_from_cache` on `::4` subsampled cube):**
   - `tau = 0.5 * (p15(ct) + p85(ct))`, `papyrus = ct >= tau`, `air = ~papyrus`, `excess = max(0, pred - p10(pred))`.
   - `H_sheet = sum(excess[papyrus]) / sum(excess)`, `hessian_air_spill = mean(excess[air]) / mean(excess[papyrus])`.

### 3.2 Four Exact Failure Mechanisms Isolated in Wave 2 That `T4-A` Must Solve

1. **Failure 1 — Pre-Splat LS0.5 Floor Distortion:**
   Raw `reader-v3` probabilities live in `[0.25, 0.75]`. Multiplying `[0.25, 0.75]` by a spatially varying `[0, 1]` CT gate drags background pixels from `0.25 -> 0.0` at low-density spots while keeping bright mineral/kollesis background at `0.25`, causing `-7.85` to `-16.54 pp` `3D-AUC` collapse. **Requirement:** All 3D backprojection operators must assume/enforce a zero-anchored `[0, 1]` probability domain (e.g., applying `(p - 0.25)/0.5` rescaling for LS0.5 readers prior to spatial gating).
2. **Failure 2 — Intra-Sheet Voxel Collision / Surface-Tilt Self-Dilution (`turn3_operators.py:956-972`):**
   In `prepare_pressed_seam_cube`, `den_flat.index_add_(0, lidx, w_comp)` sums `w_comp` across **all `(d, y, x)` samples** rounding (`torch.round`) to voxel `lidx` while weighting the numerator by `w_comp * gate` (`gate < 1` off-peak). On tilted sheets (`|n_z|, |n_y|, |n_x| < 1`), consecutive integer depth steps `d` of the **SAME sheet `k`** collide on the **SAME voxel `v`**, making `sum_{s in sheet k -> v} (w_comp * gate) / sum_{s in sheet k -> v} w_comp < 1.0` strictly dependent on 3D surface tilt! This directly explains why steeper `PHerc0841` lost `-3.80 pp` (`-0.0380`) while flatter `PHerc1447` lost `-1.15 pp` (`-0.0115`) even on rescaled `t3_4_ver_fusion`!
   **Requirement:** Formulate a **two-level hierarchical competitive allocator**:
   - *Level 1 (Intra-Sheet Consolidation):* Aggregate each sheet `k`'s own samples hitting voxel `v` without self-dilution (e.g., per-sheet max-ownership `S_k(v) = max_{s in k -> v} S(s)`, max-envelope `g_k(v) = max_{s in k -> v} gate(s)`, and `p_k(v)` weighted only by peak-normalized same-sheet samples), **BEFORE**
   - *Level 2 (Inter-Sheet Competitive Ownership):* Compete strictly across distinct sheets `k != k'` plus null-void anchor `S_null`!
   Prove a **Peak-Rank Preservation Theorem**: for any isolated (or recto-winning) sheet `k`, `max_{d in [-4..+4]} P_3D(p + d*n) = P_2D` up to `< 1e-3` across arbitrary 3D surface orientations `(nz, ny, nx)` and `±1.5 vx` normal registration jitter!
3. **Failure 3 — `core_gate` Density Attenuation vs. `elai_air_spill = 0.227–0.232 (> 0.20)`:**
   In `backproject_slabs_batch_torch` (`turn3_operators.py:770`), `gate = (raw_gate / peak_val) * core_gate` still multiplies the peak voxel by `core_gate = sigmoid((x_sm - tau_core)/temp) in [core_pap_floor, 1.0]`, AND `deep_air_mult` multiplies again. This both scrambles `bandmax4` rank on porous/delaminated ink strokes AND shrinks `exc_recto` (the denominator of `elai_air_spill`). Simultaneously, `pressed_seam_v2_pap` used `support_range = (-3.0, +5.0)`, `splat_offsets = (-3, +4)`, and `sigma_verso_decay = 1.60`: combined with nearest-voxel rounding and `order=1` trilinear evaluation in `score_antibleed_from_cache`, Gaussian tails at `d = -3` and `d = +3..+4` bled directly into `|d - d_gap| <= 1` (`d_gap ≈ ±3..5 vx`), keeping `elai_air_spill = 0.2309` even though global `hessian_air_spill` was `0.0452`!
   **Requirement:** Decouple **peak amplitude invariance** (`gate == 1.0` on a registration-safe unit plateau around `c_peak`, zero `core_gate` peak attenuation on valid sheet pixels) from **sharp local-valley termination** (explicitly truncating/decaying strictly BEFORE local air valleys `d_gap_neg` / `d_gap_pos`, optionally using sub-voxel trilinear or compact `(-2..+2)` adaptive support so trilinear `order=1` sampling at `|d - d_gap| <= 1` sees `elai_air_spill <= 0.16`!).
4. **Failure 4 — Tear / Crack-Rim & `valid_mask`-Hole False-Positive Suppression:**
   Design a physically grounded, optional 2D/3D tear-rim regularizer (either inside `T4-A` or inside `CalibratedMultiReaderFusion v2`) that identifies abrupt papyrus-to-void termination + Paganin rim overshoot along sheet holes/cracks without eroding genuine carbon-ink strokes near crop boundaries.

### 3.3 Required Drop-In API (`turn4_operators.py`)
Must provide GPU-native PyTorch operators drop-in compatible with `scripts/colab_eval_phase3_wave2.py` (`pts_k`, `nrm_k`, `msk_k`, `probs_2d`, `stacks_np`, `raw_u8`, `anchors`, optional `band_3d`, `normal_3d`):
- `prepare_rank_preserving_cube(...) -> PreparedRankPreservingCube` (CT-only precomputation reusable across readers)
- `apply_prepared_rank_preserving_cube(prepared, probs_2d, *, rescale_ls05: bool = False) -> torch.Tensor | np.ndarray`
- Memory `< 0.5 GB` working VRAM on `256^3` (`K <= 48` sheets), runtime `< 1.0 s/cube` on A100.

---

## 4. Challenge 4B (`T4-B`): Multi-Wrap Contextual `DinoVolTeacherGuidedAdapter v2` & Sub-`15 s/cube` 2-Model Fusion

### 4.1 Part 4B-1 — Fixing `H3B1-C` Void-MAD Collapse & Lifting Standalone Adapter (`0.727/0.681 -> >= 0.78/0.75`)

Wave 2 produced a decisive diagnostic split:
- **`T3-2` (`flat_physical256`):** Opened all 4 teacher scales (`gates = 0.017, 0.060, 0.047, 0.077`), reached `0.7266` (`0841`) / `0.6805` (`1447`) flat (`0.7359` / `0.6930` with 4-way TTA) and `0.6988` / `0.6981` on real `256^3` cubes (`+7.30/+5.30 pp` over `SteerableSO2`).
- **`T3-3` (`cyl144_physical256`):** Failed by `-8.46 pp` flat and **`-17.04 pp` on real `256^3` cubes** (`0.4900` / `0.5662`) because embedding one 24-slice sheet inside a `144^3` cube left `~85%` constant synthetic `air_fill`, which collapsed `robust_normalize_3d_torch`'s global MAD statistic, pinned `/1` `fuse_s1 = 0.0000` for all 3,200 steps (train loss stuck at `0.8938` vs `0.6522`), and created severe single-sheet-in-void vs. dense multi-wrap CT domain shift.
- Notice also that even `T3-2` dropped slightly from `0.7266` (flat) to `0.6981` (cube-once `256^3`) on `PHerc0841`, showing residual single-slab vs. dense multi-wrap teacher-feature domain shift!

Please run a focused hypothesis tournament over:
1. **Tissue-Masked / Support-Aware Robust 3D Normalization (`robust_normalize_3d_masked_torch`):** Provably invariant to air-fill fraction `f_air in [0.0, 0.90]` while matching standard `robust_normalize_3d_torch` on dense `256^3` multi-wrap CT cubes (`< 1e-2` distribution shift).
2. **Real Multi-Wrap Synthetic Packing (`MultiWrapCurvedPacker`):** Instead of embedding 1 labeled slab into an empty `144^3` void, pack `3–5` real papyrus slabs drawn from our 23-segment training corpus (with realistic `6–14 vx` inter-wrap spacing, occasional zero-air pressed contacts, and random `±90 deg` / continuous weave rotations) around the target labeled slab before smooth cylindrical/harmonic bending into `96^3`/`128^3`/`144^3` (or multi-wrap `64x128x128` with `physical_256` RoPE). Evaluate compute cost (`<= 12–15 CU` for `4,000–6,000` steps on 1x A100/G4, `<= 16 GB` `bf16` VRAM) vs. domain-parity gain on real `256^3` cubes!
3. **Zero-Cost `atlas-mini-h-allowed` Feature & Training Upgrades:**
   - Should `DinoVolTeacherGuidedAdapter v2` ingest `decoder.refine` (`/1` 32-ch surface-refined features from `atlas-mini-h-allowed`, ALREADY free on every Track-A `256^3` cube!) — and if so, how do we prevent train/inference mismatch on flat training segments where `atlas-mini-h-allowed` isn't run (e.g., modality dropout or running frozen `atlas-mini-h-allowed` decoder on multi-wrap packed training cubes)?
   - Incorporate `±1.5 vx` normal-depth jitter augmentation during training (matching `atlas-mini-h` surface-snap jitter), plus `AMbLSClDiceLoss` / tear-edge hard-negative mining to lift standalone zero-shot accuracy from `0.727/0.681 -> >= 0.78/0.75`!

### 4.2 Part 4B-2 — Sub-`15 s/cube` End-to-End Track-A Pipeline & Unified 2-Model `CalibratedMultiReaderFusion v2`

Wave 2 A100 per-cube timing breakdown (`16` benchmark cubes/scroll; `22–46` sheets/cube on unread pilot scrolls):
- `atlas-mini-h-allowed` + `split_sheets`: `~3.5 s/cube` (already computes the `256^3` teacher pyramid once!)
- `reader_v3_q4fft` (`patch_xy=128, overlap=0.5, bs=24`, CPU `scipy.ndimage.rotate` per sheet): `~8.5–10.5 s/cube`
- `p2_run3 + p2_run4` (`SteerableSO2`): **`~13–17 s/cube`** (now **redundant** — `T3-2` beats `p2_ens_34` by `+7.3/+5.3 pp` with `5.4×` lower `intra_blank_hardneg` FPR!)
- Cube-once `256^3` `T3-2` adapter (`patch_xy=128, overlap=0.5, tile_batch=8`, per-sheet Python loop): `~9.7–12.5 s/cube` (`310.5s / 16 = 19.4 s/cube` for BOTH `T3-2` and `T3-3` sharing one `~1.0 s` ViT forward + `~9 s` per adapter tile loop)
- GPU `pressed_seam` splat: `~0.86 s/cube`
- **Total 4-model Wave-2 latency:** `35–44 s/cube` on benchmark cubes; `37–57 s/cube` on dense `30–46`-sheet unread pilot cubes (`2.5–3.8×` over our `<= 15.0 s/cube` Track-A target!).

**Design Requirements for Sub-`15 s/cube` Execution + 2-Model Fusion:**
1. **Drop `p2_run3`/`p2_run4` from Track-A (`M=2`: `reader-v3` + upgraded `T4` DinoVol adapter, keeping `argus-v3` as an optional `M=3` plug-in slot).**
2. **GPU-Batched Cross-Sheet Execution (`FastCubeSheetRunner`):**
   - Replace per-sheet CPU `scipy.ndimage.rotate` (`Q4^FFT` alignment/un-rotation) with GPU `F.grid_sample` batched across sheets (plus zero-rotation fast path when `|theta| < 2.5 deg` or low coherence).
   - Pack all valid tiles across all `K` sheets in a cube into a single batched `bf16`/`fp16` GPU pass (`tile_batch = 32..64`) for BOTH `reader-v3` (using native `256x256` or `384x384` patch where appropriate instead of `128x128` 4× redundant overlap!) AND `DinoVolTeacherGuidedAdapter v2`, plus safe pruning of tiny `< 4%` valid-area edge shards.
   - Provide an analytical + empirical GPU wall-clock budget proving **`<= 15.0 s/cube` end-to-end on A100** (including `atlas-mini-h`, `reader-v3`, cube-once `T4` adapter, fusion, and `T4-A` splat).
3. **Unified 2-Model `CalibratedMultiReaderFusion v2`:**
   - Wave 2 revealed a sharp complementarity between `t3_4_ver_fusion` (best `0841`/`1447` clDice `0.673/0.598` and `0841` 3D-AUC `0.8476`, `elai_nbr_bleed 0.1216`) and `t3_4_prim_fusion` (best `1447` 3D-AUC `0.7732`, `10×` lower `intra_blank_hardneg` FPR `0.00148`, `+3.67 pp` on `0814` Val AUROC `0.5816`, `MacroVoid FPR = 0.0000`).
   - Unify both strengths into a single monotonic, zero-retrain/low-shot **`M=2` (`reader-v3` + `T4` DinoVol adapter)** fusion law (plus tear-rim & blank-cloud veto) that achieves simultaneously: higher `PHerc1447` & `PHerc0841` 3D-AUC, high clDice, and `intra_blank_hardneg FPR@0.5 <= 0.005`!

---

## 5. Wave-3 Falsifiable Promotion Gates & Required Turn-4 Deliverables

### 5.1 Hard Wave-3 Promotion Gates (Real Held-Out Scrolls)

| Metric | Wave-2 Best (`t3_4_ver_std` / `v2_pap`) | Wave-3 Target (Hard Gate) |
|---|---:|---:|
| `PHerc1447` `3D-AUC` (`bandmax4`) | `0.7690` (`std`) / `0.7575` (`v2_pap`) | **`>= 0.775` AND `delta vs std >= -0.003`** (target `>= 0.000`) |
| `PHerc0841` `3D-AUC` (`bandmax4`) | `0.8476` (`std`) / `0.8096` (`v2_pap`) | **`>= 0.850` AND `delta vs std >= -0.003`** (target `>= 0.000`) |
| `PHerc1447` `elai_nbr_bleed` | `0.1216` (`std`) / `0.1454` (`v2_pap`) | **`<= 0.14`** (hard gate `<= 0.15`) |
| `PHerc1447` `elai_air_spill` | `0.3475` (`std`) / `0.2309` (`v2_pap`) | **`<= 0.18`** (hard gate `<= 0.20`) |
| `PHerc1447` & `PHerc0841` `H_sheet` | `0.76` (`std`) / `0.966` (`v2_pap`) | **`>= 0.92`** (hard gate `>= 0.88`) |
| `intra_blank_hardneg` FPR@0.5 (`N=282,624`) | `0.01115` (`ver`) / `0.00148` (`prim`) | **`<= 0.005`** |
| Standalone `T4` Adapter Flat Zero-Shot (`0841` / `1447`) | `0.7266` / `0.6805` (`T3-2`) | **`>= 0.77` / `>= 0.73`** (and `256^3` cube gap `<= 1.5 pp`) |
| End-to-End Track-A Cube Throughput (A100, fused) | `34.9–43.9 s/cube` | **`<= 15.0 s/cube`** (`T4-A` splat `< 1.0 s/cube`) |

### 5.2 Required Deliverables
1. **`turn4_rank_preserving_3d/TURN4_TOURNAMENT_REPORT.md`:** Ranked hypothesis tournament for `4A` and `4B`, formal proof of the **Two-Level Peak-Rank Preservation Theorem** (tilt invariance & zero self-dilution), analytical `elai_air_spill` derivation under `order=1` trilinear evaluation, `MultiWrapCurvedPacker` + masked normalization analysis, A100 latency budget breakdown, and prioritized Wave-3 execution matrix (`<= 15–18 CU` per session).
2. **`turn4_rank_preserving_3d/turn4_operators.py`:** Self-contained drop-in NumPy/PyTorch reference operators (`prepare_rank_preserving_cube`, `apply_prepared_rank_preserving_cube`, tear-rim detector, `robust_normalize_3d_masked_torch`, `MultiWrapCurvedPacker`, `CalibratedMultiReaderFusionV2`, GPU batched `Q4^FFT` align/unrotate helper) with built-in analytical stress tests (steep 30°/45°/60° tilted sheets verifying `|bandmax4 - p_2d| < 1e-3`, `±1.5 vx` jitter, tight `d_gap = ±3 vx` trilinear `elai_air_spill <= 0.15`, `0–90%` air-fraction MAD invariance, `fp16`/`bf16` finiteness, and `< 0.5 GB` working memory). **Zero synthetic-ink accuracy claims.**
3. **`figures/turn4_operator_diagnostics.png` & `.svg`:** Multi-panel diagnostic figure covering (A) tilt-angle self-dilution comparison (Turn-3 vs. Turn-4 two-level allocator across `0°–60°`), (B) `elai_air_spill` vs. `bandmax4` Pareto frontier across registration jitter `±1.5 vx`, (C) masked vs. unmasked 3D normalization MAD stability across `0–90%` air fraction, and (D) end-to-end A100 per-cube latency stack showing the path from `39 s/cube` down to `<= 15 s/cube`.
