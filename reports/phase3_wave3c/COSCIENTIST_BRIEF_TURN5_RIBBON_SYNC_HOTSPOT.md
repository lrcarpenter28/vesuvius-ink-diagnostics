# Co-Scientist Turn-5 Research Tournament Brief: Zero-Retrain `40 mm` Multi-Cube Sheet Synchronization, Unsupervised Greek Letter-Column Hotspot Ranking & Boundary-Free `384×384` Partial-Shard Context Continuation

**Project:** Vesuvius Challenge — Herculaneum Micro-CT 3D Ink Detection Sprint (`\$150K` January 10, 2027)  
**Date:** December 15, 2026  
**Workspace Commits:** Outer `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Wave-3B/3C operators & tests) | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (clean)  
**Prior Turn Anchor:** Turn-4 (`turn4_rank_preserving_3d/TURN4_TOURNAMENT_REPORT.md` & `turn4_operators.py`) — all operators vendored, verified (`33/33` local Py3.12 RTX 3080, `21/21` Colab `G4` Py3.14), and empirically benchmarked on real Herculaneum micro-CT across Wave 3, Wave 3B, and Wave 3C.

---

## 1. Strategic Context, 26-Day Sprint Bar & Strict Two-Stage Compliance Boundary

We have **26 days** remaining to the **Track A (`\$150K` 3D Ink Detection Prize, January 10, 2027)** submission cutoff, followed by **Track B (`\$20K` Monthly Progress Prize; January 1, 2027 public release staged)** and **June 25, 2027 (`\$50K` First Letters & `PHerc. Paris. 4` Title Prizes)**.

To win the **\$150K 3D Ink Detection Prize**, our pipeline must produce **at least 10 consecutive legible Greek letters** (`~35–42 mm` of continuous surface arc along a single papyrus wrap) inside the **reserved top-1/3 Z zone** (`z >= floor(2 * Z / 3)`) across **at least 5 distinct scrolls** out of the 13 eligible 8–9 µm Grand Prize volumes.

### 1.1 Zero-Retraining Sprint Policy (`0` Training CU in Turn 5)
Wave 3C locked our unified, prize-compliant champion 3D ink inference stack (`M = 2 CalibratedMultiReaderFusionV2`: `reader_v3_vbDynamic + Zero-Retrain Fused T3-2 SteerableSO2` with `t4_soft50_air88` splatting) at **`10.25–12.43 s/cube`** on `G4` RTX PRO 6000 (`96 GB`) with **record unseen 3D-AUC (`0.7870 / 0.8500` `std`, `0.7829 / 0.8361` `t4_soft50_air88`)**, **`6.4×` lower blank-papyrus FPR (`0.00236`)**, **`H_sheet = 0.954 / 0.952`**, and **`11.2×–34.5×` lower true per-column air spill (`0.0232 / 0.0085`)**.

Accordingly, **Turn 5 requires ZERO neural model retraining (`0` training CU)**. All three challenges target the exact inference and post-inference bottlenecks that separate a `4 mm` (`448^3`) crop proof-of-concept from reading **`>= 10` consecutive Greek letters across `>= 5` unread scrolls** before January 10, 2027.

### 1.2 Non-Negotiable Two-Stage Prize-Compliance Boundary (Zero Exceptions)
Every algorithm designed in Turn 5 MUST respect a strict firewall between **Stage I (Crop-Local 3D Ink Inference)** and **Stage II (Read-Only Post-Inference Viewing Camera & Pre-Ribbon Hotspot Triage)**:

1. **Stage I — Independent `<= 2.5 mm` Crop Inference (Frozen Prize Contract):**
   - Each `256^3` crop (`2.212 mm` at `8.640 um/vx`, `2.397 mm` at `9.362 um/vx`, strictly `<= 2.500 mm`) is inferred **100% independently** with **zero cross-crop conditioning and zero external segmentation input** (Exception 1 permits only coarse per-slice umbilicus `(y_u, x_u)` centers).
   - Independent crop outputs `P_crop[256, 256, 256]` are blended strictly via linear, deterministic separable `Hann^3` weighting (`edge_floor = 0.05`, `stride = 192` -> `64 vx` overlap along `Z, Y, X`) into an **immutable, read-only stitched 3D probability volume `P_3d[Z, Y, X]`** stored brick-sparsely along the curved ribbon (`SparseRibbonVolume`, `128^3` bricks).
   - **Challenge `T5-C`** operates strictly **inside Stage I on a single crop's `atlas-mini-h-allowed` local sheet shard** (zero cross-crop context, zero external segmentation, zero retraining).
2. **Stage II — Strictly Read-Only Post-Inference Ribbon Viewing Camera (`T5-A`) & Unsupervised Hotspot Scout (`T5-B`):**
   - **`T5-A` NEVER modifies `P_3d` voxel probabilities and NEVER feeds global segmentation back into Stage I ink detectors.** It operates strictly as a **read-only viewing/unwrapping camera** over the already-frozen stitched `P_3d` (plus raw CT and crop-local `atlas-mini-h-allowed` shards) so papyrologists and evaluators can inspect a continuous `~38–40 mm` papyrus sheet without wrap-jumping artifacts.
   - **`T5-B`** ranks candidate `448^3` probes (`8` independent cubes) and unwrapped `40 mm` strips unsupervised so `G4` compute targets high-likelihood Greek letter-column zones across our 8 priority scrolls (`PHerc1447`, First-Letters-proven **`PHerc0211`**, `PHerc1545`, `PHerc0125`, `PHerc0358`, `PHerc0257`, `PHerc0826`, `PHerc1203`).
3. **Allowed Assets & Zero Leakage:**
   - **Allowed:** `AlexSychovUN/atlas-mini-h-allowed` (`pts_k`, `nrm_k`, `msk_k`, `band_3d`, `normal_3d`), frozen `scrollprize/g256_compassrope_qknorm_step_781000`, `reader-v3` (`384×384`, `D=17`, `LS=0.5`), our Wave-2/3C zero-retrain fused `T3-2` (`SteerableSO2Stem3D`) and `T3-2b` `best_ema` checkpoints.
   - **Disallowed:** `DINOVOL v3 9.6 um` (`villa #2946`), `jeff-sub8`, base `Qualzz20/atlas-mini-h`, any reserved top-1/3 Z voxel in training/calibration, any whole-scroll segmentation fed into Stage I ink prediction.
4. **Anti-Toy-Data Discipline & Disclosure Hygiene:**
   - Never claim real-scroll ink AUROC from synthetic fixtures. Built-in tests in `turn5_operators.py` must strictly verify geometry, single-wrap continuity, non-crossing sheet physics, morphological scale invariance, `InstanceNorm2d` statistical invariance, boundary-gradient suppression, runtime, VRAM/RAM ceiling, and `fp16`/`bf16` finiteness.
   - **Confidentiality:** Raw unread reserved-Z `[z, y, x]` coordinates remain strictly private on local disk / private HF; this brief contains **only** public-safe aggregate telemetry.

---

## 2. Verified Empirical Ground Truth from Phase 3 Wave 3 / 3B / 3C (Real Scrolls)

Every Turn-4 operator and Wave-3B/3C upgrade has been benchmarked end-to-end on real unseen Herculaneum scrolls (`PHerc. 0814`, `PHerc. 0841`, `PHerc. 1447`, `32` Track-A `256^3` cubes, and `24` private reserved-Z pilot cubes on `G4` RTX PRO 6000).

### 2.1 Table A — `intra_blank_hardneg` (`N=282,624`) & Unseen `PHerc. 0814` (`W3-C`)

| Model / Fusion (`M = 2`, Primary Fused `T3-2`) | `intra_blank` FPR@0.5 (`<=0.005`) | `intra_blank` Mean Prob | Unseen `0814` Val AUROC | Unseen `0814` Val AUPRC | `0814` MacroVoid FPR@0.5 |
|---|---:|---:|---:|---:|---:|
| `reader_v3` (raw LS0.5) | `0.015200` | `0.26750` | `0.54486` | `0.34887` | `0.020166` |
| `t3_2_flat_swa` (Zero-Retrain Fused `SO(2)`) | `0.000265` | `0.14649` | `0.53285` | `0.32249` | `0.000492` |
| `t3_2b_best_ema` (`step 1,600` `FastConv3D`) | **`0.000000`** | `0.13769` | **`0.55473`** | **`0.38587`** | **`0.000000`** |
| `t3_2b_fast_swa` (`step 4,000` `FastConv3D`) | **`0.000000`** | `0.14317` | `0.44748` | `0.28344` | `0.004207` |
| `fusion_v2_b0` (`rv3 + Fused T3-2`) | `0.006553` | `0.02436` | `0.54756` | `0.36273` | `0.000623` |
| **`fusion_v2_b20` (`rv3 + Fused T3-2`) ★** | **`0.002360`** | **`0.02232`** | `0.54831` | `0.37024` | **`0.000000`** |

### 2.2 Table B — Track-B 5-Surface Flat Zero-Shot Benchmark (`W3-C`, `M=2` Fused `T3-2`)

| Model | `0841_w00` AUC/clD | `0841_agA` AUC/clD | `0841_agB` AUC/clD | **`0841` Mean AUC/clD** | `1447_w058` AUC/clD | `1447_w060` AUC/clD | **`1447` Mean AUC/clD** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3_q4fft` | **`0.9102`**/`0.7312` | `0.8128`/`0.6411` | **`0.8369`**/`0.5698` | **`0.8533`**/`0.6474` | **`0.8586`**/`0.6768` | `0.7737`/`0.5155` | `0.8161`/`0.5962` |
| `t3_2_flat_swa` (Fused `SO(2)`) | `0.7085`/`0.3637` | `0.7635`/`0.5762` | `0.7086`/`0.2782` | `0.7268`/`0.4060` | `0.6955`/`0.3775` | `0.6655`/`0.4109` | `0.6805`/`0.3942` |
| `t3_2_flat_swa_tta` (`D4 TTA`) | `0.7112`/`0.4034` | `0.7742`/`0.5861` | `0.7227`/`0.3017` | `0.7360`/`0.4304` | `0.7070`/`0.4159` | `0.6792`/`0.4305` | `0.6931`/`0.4232` |
| `w3_fusion_v2_b0` (`rv3+T3-2`) | `0.9052`/`0.7197` | `0.8226`/`0.6948` | `0.8295`/`0.5921` | `0.8524`/`0.6689` | `0.8571`/`0.6634` | `0.7800`/`0.5356` | `0.8185`/`0.5995` |
| **`w3_fusion_v2_b0_tta` ★** | `0.9044`/`0.7238` | `0.8236`/**`0.7112`** | `0.8311`/**`0.6035`** | `0.8530`/**`0.6795`** | `0.8579`/`0.6687` | **`0.7817`**/**`0.5394`** | **`0.8198`**/**`0.6041`** |

*Note:* `w3_fusion_v2_b0_tta` beat `reader_v3_q4fft` zero-shot on **`PHerc1447` AUROC (`+0.37 pp`) & `clDice` (`+0.79 pp`, `FA@80` cut `0.2625 -> 0.2501`)** and jumped **`PHerc0841` `clDice` by `+3.21 pp` (`+7.01 pp` on `0841_agA`)**.

### 2.3 Table C — Track-A 32-Cube `256^3` Benchmark (`W3-B`/`W3-C`, `G4` RTX PRO 6000)

- **Zero-Retrain SVD-Fused `SteerableSO2Stem3D`:** Exact `fp32` parity `< 5e-5` (`4.77e-6`), real-CT 2-cube `1.21×` speedup (`mean|dp| = 0.00086–0.00118`, `max|dp| = 0.015–0.016`), `3.81 GB` peak VRAM at `B=16` (`bf16`), and **`0.0000` 3D-AUC diff** vs unfused W3-B across all 32 cubes!
- **Adaptive Per-Column `d_gap(u, v)` Diagnostic Resolution:** Quantified real curved wrap-spacing undulation inside `256^3` cubes: **`local_dgap_std = 2.36 vx` (`~20.4 um`) on `PHerc1447`** (`81.2%` air-ray coverage, `18.8%` pressed sheet contact) and **`2.64 vx` (`~24.7 um`) on `PHerc0841`** (`73.6%` air-ray coverage, `26.4%` pressed contact). Legacy global-scalar `elai_air_spill` was intersecting neighboring solid wraps; true per-column **`elai_adaptive_air_spill`** dropped **`11.2×–119×`**.

| Reader × Splat Preset (`valid_box_mode="dynamic"`) | `1447` 3D-AUC (Δ vs `std`) | `1447` Nbr (`<=0.14`) | `1447` Scalar Air | **`1447` Adaptive Air (`<=0.18`)** | `1447` `H_sheet` / `Ha` | `0841` 3D-AUC (Δ vs `std`) | **`0841` Adaptive Air** | `G4` `s/cube` (`1447`/`0841`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reader_v3_vbDynamic` × `std` | `0.7694` (`ref`) | `0.1162` | `0.3941` | `0.3760` | `0.7523`/`0.4074` | `0.8506` (`ref`) | `0.1110` | `3.70` / `3.77` |
| `reader_v3_vbDynamic` × `t4_soft50_air88` | `0.7702` (`+0.0008`) | `0.1468` | `0.3016` | **`0.0343`** | `0.9475`/`0.0707` | `0.8408` (`-0.0098`) | **`0.0102`** | `3.87` / `3.98` |
| `t3_2_flat_swa` (Fused `SO(2)`) × `std` | `0.6995` (`ref`) | `0.1565` | `0.3313` | `0.2437` | `0.7627`/`0.3849` | `0.6966` (`ref`) | `0.1043` | `9.40` / `11.17` |
| `t3_2b_best_ema` (`FastConv3D`) × `std` | `0.6578` (`ref`) | `0.1977` | `0.3328` | `0.2838` | `0.7618`/`0.3875` | `0.6088` (`ref`) | `0.1131` | `6.46` / `7.35` |
| `fusion_v2_t32b_ema_b20` × `std` | `0.7834` (`ref`) | `0.1475` | `0.3648` | `0.3199` | `0.7798`/`0.3513` | `0.8408` (`ref`) | `0.0948` | **`7.31` / `8.40`** |
| **`fusion_v2_b0` (`Fused T3-2`) × `std`** | `0.7829` (`ref`) | `0.1145` | `0.3660` | `0.3321` | `0.7735`/`0.3642` | **`0.8522`** (`ref`) | `0.0887` | **`10.25` / `12.22`** |
| **`fusion_v2_b0` (`Fused T3-2`) × `t4_soft50_air88`** | `0.7812` (**`-0.0017`**) | **`0.1394`** | `0.2744` | **`0.0260`** | `0.9531`/`0.0629` | **`0.8429`** (`-0.0093`) | **`0.0089`** | **`10.42` / `12.43`** |
| **`fusion_v2_b20` (`Fused T3-2`) × `std` ★** | **`0.7870`** (`ref`) | **`0.1065`** | `0.3303` | `0.2738` | `0.7775`/`0.3553` | **`0.8500`** (`ref`) | `0.0845` | **`10.25` / `12.22`** |
| **`fusion_v2_b20` (`Fused T3-2`) × `t4_soft50_air88` ★** | **`0.7829`** (`-0.0041`) | **`0.1288`** | `0.2591` | **`0.0232`** | **`0.9542`/`0.0613`** | `0.8361` (`-0.0139`) | **`0.0085`** | **`10.42` / `12.43`** |
| `fusion_v2_b20` (`Fused T3-2`) × `t4_air88` | `0.7758` (`-0.0112`) | `0.1146` | `0.2331` | **`0.0040`** | **`0.9795`/`0.0272`** | `0.8005` (`-0.0495`) | **`0.0022`** | **`10.39` / `12.39`** |

### 2.4 Table D — Aggregate Private Pilot v3c Telemetry (Zero Coordinates) & Core Sprint Diagnosis

| Scroll | Voxel (`um`) | Crop Extent (`<= 2.5 mm`) | Mean Latency (`G4`) | Extracted / Qualifying Sheets | Mean Tear-Rim Risk | `H_sheet` (`>= 0.92`) | `hessian_air_spill` | `vox_frac >= 0.5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0358` | `9.362` | `2.397 mm` | **`12.25 s/c`** | `260` / `136` | `0.0140` | **`0.9510`** | **`0.0633`** | `0.207%` |
| `PHerc1447` | `8.640` | `2.212 mm` | **`9.81 s/c`** | `205` / `117` | `0.0155` | **`0.9585`** | **`0.0640`** | `0.616%` |
| `PHerc1545` | `9.362` | `2.397 mm` | **`13.68 s/c`** | `310` / `114` | `0.0274` | **`0.9438`** | **`0.0806`** | `0.176%` |

**Three Operational Bottlenecks Isolated from Visual Inspection of Private Pilot v3c:**
1. **Field-of-View Deficit (`4.0 mm` vs. `40 mm`):** A `448^3` (`2×2×2`) stitched ROI spans only `~3.87–4.19 mm`, which is **less than 1.5 Greek letters wide**! Proving `>= 10` consecutive letters requires stitching **`~38–40 mm` curved annular ribbons** (`~18–25` XY cells × `3` Z-steps = `~54–75` independent `256^3` crops, `~10–14 min` per scroll on `G4`), then unwrapping contiguous sheets across `20+` overlapping cubes **without jumping to an adjacent wrap**.
2. **Unsupervised Pre-Ribbon Hotspot Selection:** Running `~60` cubes blindly on an ink-free blank margin wastes ~`15 min` of `G4` time per scroll. Visual inspection of Pilot v3c shows isolated fiber streaks, tear rims, mineral pinholes, and diffuse papyrus clouds can still produce `max_stitched_prob = 1.0` pixels on blank sheets — we need a principled, scale-invariant morphological/spectral **Greek Letter-Column Hotspot Discriminator** to triage probes and rank unwrapped wraps.
3. **Hard Zero-Padding Boundaries Inside `reader-v3`'s `384×384` Canvas:** Individual `atlas-mini-h-allowed` curved sheet shards extracted from a `256^3` cube typically occupy `~170×210 px` (often irregular or diagonally clipped, `valid_frac in [0.15, 0.85]`) inside `reader-v3`'s fixed `384×384` patch canvas. Hard zero-filling outside `valid_mask` injects artificial high-contrast step edges along every shard perimeter AND shifts `InstanceNorm2d` mean/variance across `valid_frac`, explaining both residual shard-border glow and the `valid_box_mode` sensitivity discovered in Wave 3B (`+0.96 pp` on `PHerc1447` simply by tightening the crop box!).

---

## 3. Challenge `T5-A`: Zero-Jump `40 mm` Multi-Cube Sheet Synchronization & Read-Only Ribbon Viewing Camera

### 3.1 Physical & Mathematical Problem Formulation
In our curved ribbon harness (`src/vesuvius_lab/phase3_3d_scout.py`), Stage I tiles a curved annular sector around the Exception-1 umbilicus `(y_u(z), x_u(z))` with `N_c ~ 45–90` independent `256^3` crops (`stride = 192` -> `64 vx` overlap along `Z`, `Y`, and `X`):
- **Arc length:** `~38–40 mm` (`~4,100–4,600 vx` tangentially),
- **Radial half-band:** `±1.8–2.0 mm` (`~380–460 vx` radially, spanning `~15–30` concentric papyrus wraps),
- **Axial height:** `n_z_steps = 3` (`640 vx ≈ 5.5–6.0 mm`, scalable to `n_z_steps = 6` -> `~10–12 mm` for multi-line columns).
- Each cube `c` independently produces:
  1. Immutable Stage-I 3D ink predictions `P_crop^(c)[256, 256, 256]`, blended linearly via `Hann^3` into a read-only brick-sparse `SparseRibbonVolume` (`P_3d`),
  2. Per-cube `atlas-mini-h-allowed` local sheet instances `{(pts_k^(c), nrm_k^(c), msk_k^(c))}_{k=1}^{K_c}` (`K_c ~ 20–45` unordered local shards; sheet index `k` is arbitrary per cube, shards may split at tears or drop out near cube corners, and adjacent cubes can exhibit `±1.2 vx` normal registration jitter!),
  3. Brick-sparse raw CT intensity `I_3d` (`uint8`) along the exact same ribbon footprints.

**Core Failure Mode of Naive Unwrapping:**
- Pure cylindrical-shell slicing (`r = const`) cuts obliquely across **3 to 12 different wraps** over `40 mm` because real Herculaneum wraps undulate radially by `±15–35 vx` (`±130–320 um`), carry spiral pitch (`dr/dtheta != 0`), and pinch down to `4.5–6.0 vx` (`~40–55 um`) compressed contacts (`18.8%–26.4%` pressed-contact rate measured in Wave 3C!).
- Conversely, greedy pairwise nearest-neighbor stitching of per-cube `atlas-mini-h` shards fails at compressed contacts (`4.5 vx` gap + `±1.2 vx` jitter -> wrap-jump cascade!) and at local papyrus tears/delamination holes (`20–80 vx` gaps).

### 3.2 Hypothesis Tournament (`H5A-1` vs. `H5A-2` vs. `H5A-3`)
Run a rigorous mathematical and algorithmic tournament comparing three distinct read-only formulations:

1. **`H5A-1` — Overlap-Graph Min-Cost-Flow / Hungarian Sheet-ID Synchronization + CT-Valley-Barrier $C^1$ Spline Relaxation:**
   - Construct an overlap affinity graph between local shards `(c, k)` and `(c', k')` in adjacent cubes (`64 vx` overlap region) combining 3D spatial coincidence (`|p - p'|`), normal agreement (`n · n'`), AND a **geodesic CT air-valley crossing penalty** `B_air(p -> p')` (forbidding matches whose connecting segment crosses an inter-sheet air valley!).
   - Solve global cycle-consistent sheet-ID synchronization (e.g., spectral/Hungarian or min-cost flow enforcing 1-to-1 matching per cube-overlap edge + non-crossing radial order), then fit a $C^1$ cylindrical-polar spline `r_m(theta, z)` with explicit non-crossing separation constraints `r_{m+1}(theta, z) - r_m(theta, z) >= d_min`.
2. **`H5A-2` — Pure Read-Only Non-Crossing Cylindrical-Polar 3D Viterbi / Dynamic-Programming Foliation:**
   - Resample the brick-sparse CT ribbon directly into cylindrical-polar coordinates `(theta, z, r)` around `(y_u(z), x_u(z))` (bypassing per-cube sheet-ID permutations entirely!).
   - Jointly track `M` ordered non-crossing surfaces `r_1(theta, z) < r_2(theta, z) < ... < r_M(theta, z)` using coupled dynamic programming / multi-surface s-t graph-cut / 2D-to-3D Viterbi with CT papyrus-ridge data term, radial-gradient alignment, air-valley barrier, and smooth curvature regularization `(d^2 r / dtheta^2, d^2 r / dz^2)`.
3. **`H5A-3` — Hybrid `atlas-mini-h` Anchor-Synchronized Coupled Elevation Solver:**
   - Resample BOTH the CT ribbon AND the per-cube `atlas-mini-h-allowed` local tangent/normal field `(pts_k, nrm_k)` (converted to polar slope `(dr/dtheta, dr/dz)` — completely invariant to per-cube sheet-ID shuffling!) into the cylindrical-polar ribbon domain.
   - Solve a coupled non-crossing elevation optimization (`r_m(theta, z)`) anchored simultaneously to (i) local `atlas-mini-h` surface hits & slopes where present, (ii) CT papyrus ridges and geodesic air-valley barriers, and (iii) elastic sheet-stiffness interpolation across tear gaps / missing shards (`20–80 vx`) while strictly prohibiting wrap crossing!

### 3.3 Required Drop-In API & Acceptance Gates (`T5-A`)
- **Primary Function:** `synchronize_and_unwrap_ribbon_sheets(...) -> RibbonUnwrapResult`
  - Accepts read-only `SparseRibbonVolume` (or callback sampler `sample_p3d(pts_zyx)` + `sample_ct(pts_zyx)`), per-cube shard metadata `{origin_zyx, pts_k, nrm_k, msk_k}` (optional for pure CT fallback), `umbilicus_yx_fn(z)`, polar bounds `(theta_min, theta_max, r_min, r_max, z_min, z_max)`, and sampling options (`band_half_width_vx=2`, `projection="max"`).
  - Returns synchronized contiguous sheet trajectories `r_m(theta, z)` (with wrap IDs, tear/confidence masks, wrap-jump risk diagnostics) and **read-only** unwrapped 2D ink strips `ink_strips[m]: (H_z, W_theta)` + aligned CT surface/valley strips `ct_strips[m]: (H_z, W_theta)`.
- **Hard Verification Gates (Built-In Non-Toy Geometric Stress Suite):**
  1. **`>= 97%` single-wrap tracking accuracy** across a `40 mm` (`~4,400 vx` arc) synthetic curved multi-wrap geometry simultaneously combining:
     - `>= 6` tightly packed concentric/spiral wraps with compressed contacts down to **`4.5 vx`**,
     - Smooth harmonic radial undulation **`±25 vx`** (so fixed-radius `r = const` fails catastrophically at `< 25%`!),
     - Multiple **`20–80 vx` tears / missing-shard dropouts**,
     - **`±1.2 vx` per-cube normal registration jitter** and **100% randomized per-cube sheet-ID permutations**.
  2. **Strict Read-Only Invariance:** Cryptographic/checksum assertion proving `P_3d` voxels are **never modified** (`0` bytes altered).
  3. **Wall-Clock & RAM Envelope:** **`< 45 s`** total execution and **`< 6 GB` peak RAM** for a full `40 mm × 6 mm × 3.6 mm` ribbon (`~60` cubes).

---

## 4. Challenge `T5-B`: Unsupervised Greek Letter-Column Hotspot Discriminator

### 4.1 Physical Priors of Herculaneum Uncial Greek Script (`8.640–9.362 um/vx`)
Unlike generic edge energy or raw `max(P_3d)` thresholding, real Herculaneum Greek book-hand (uncial papyri in `PHerc. Paris. 4`, `PHerc. 1447`, `PHerc. 0211`, `PHerc. 0841`) obeys tight physical-scale and topological invariants independent of scan energy:
- **Ink stroke width (`w_stroke`):** `0.25–0.45 mm` (`27–52 vx` at `8.640–9.362 um`),
- **Letter body height (`h_char`):** `2.5–3.8 mm` (`270–440 vx`),
- **Character horizontal pitch (`p_char`):** `2.2–4.0 mm`,
- **Line-to-line vertical baseline spacing (`p_line`):** `5.0–8.5 mm` (`535–985 vx`),
- **Stroke morphology:** Curvilinear and multi-angle intersecting strokes (junctions/corners spanning `30°–120°`, high local orientation entropy inside stroke-bandpass responses, consistent stroke-width medial-axis thickness, spatial clustering into horizontal line bands rather than solitary specks or uniform full-sheet texture).

### 4.2 Five Real-Scroll False-Positive Distractor Classes to Reject
Observed directly in our Private Pilot v3c and `intra_blank_hardneg` error analyses:
1. **`D1` — `0°/90°` Papyrus Fiber / Kollesis Streaks:** High energy strictly at orthogonal `0°` / `90°` orientations with low angular entropy and elongated straight runs (`> 6 mm`) lacking character-height vertical modulation.
2. **`D2` — Bright Mineral Pinholes / Speckles:** High-amplitude isolated blobs (`< 0.15 mm` diameter, `< 15 vx`) lacking `0.25–0.45 mm` stroke elongation or connected medial-axis skeletons.
3. **`D3` — Tear / Crack / `valid_mask` Cutout Rim Fringes:** Thin 1-sided contours tightly co-localized with sharp CT papyrus-to-air step drops or `valid_mask` boundaries (high `ct_void_edge_corr`).
4. **`D4` — Diffuse Low-Frequency Density Blotches:** Broad smooth probability clouds (`> 2.0 mm` width) failing stroke-width bandpass selectivity (ratio of `[0.25–0.45 mm]` ridge/Frangi energy to low-pass energy is low).
5. **`D5` — Pure Blank-Papyrus / Background Noise Floor:** Low-contrast speckle or uniform elevated floor.

### 4.3 Required Drop-In API & Acceptance Gates (`T5-B`)
- **Primary Function:** `score_greek_column_hotspot(prob_2d, ct_2d=None, valid_mask=None, *, voxel_um=9.362, mode="auto") -> HotspotScoreResult`
  - Works seamlessly in two physical regimes:
    - `mode="probe"` (`~3.5–5.0 mm` square sheets from `448^3` 8-cube scout probes -> scores stroke-width scale selectivity, multi-angle junction/orientation entropy, tear-rim veto, connected stroke complexity),
    - `mode="ribbon"` (`~35–42 mm × 5–15 mm` unwrapped `T5-A` strips -> adds horizontal character-cluster periodicity along lines, sliding `10`-letter (`~35 mm`) window peak localization, and vertical line-band periodicity when axial height `>= 8 mm`).
  - Returns composite scalar `hotspot_score`, decomposed interpretable sub-scores (`stroke_band_score`, `angle_entropy_score`, `junction_complexity`, `tear_rim_penalty`, `fiber_anisotropy_penalty`, `line_coherence_score`), and top ranked `(u_mm, z_mm)` hotspot bounding boxes.
- **Hard Verification Gates (Built-In Non-Toy Morphological Stress Suite):**
  1. **Physical Resolution Invariance (`< 3%` drift):** Evaluating identical physical-mm motifs resampled at `8.640 um/vx` vs. `9.362 um/vx` must produce `< 3.0%` relative score drift (`|S_864 - S_936| / max(S_864, 1e-6) < 0.03`).
  2. **Zero-Overlap Separation Against All 5 Distractors:** Greek-scale multi-angle stroke motifs (both `4 mm` probe scale and `40 mm` multi-letter ribbon scale) must strictly outrank all 5 distractor classes (`D1–D5`) by a clean margin (`>= 2.0×` score ratio / `100%` rank separation across randomized orientations & amplitudes, with zero claims of real-CT ink AUROC).
  3. **Speed:** **`< 0.5 s`** per `512×512` probe sheet and **`< 5.0 s`** per `640×4400` (`40 mm`) ribbon strip.

---

## 5. Challenge `T5-C`: Boundary-Free `384×384` Partial-Shard Context Continuation for `reader-v3`

### 5.1 Root Cause Isolated in Wave 3B & Wave 3C
Inside `FastCubeSheetRunner` (`src/vesuvius_lab/wave3_pipeline.py`), each `atlas-mini-h-allowed` local sheet shard from a `256^3` cube is sampled into a `(D=17, H_s, W_s)` slab (`H_s, W_s` typically `120–240 px`, with non-rectangular curved/torn boolean `valid_mask`, `valid_frac in [0.15, 0.85]`) and placed onto `reader-v3`'s native `(D=17, 384, 384)` patch canvas (with `valid_box_mode="dynamic"` bounding-box framing).

Currently, every pixel with `~valid_mask` (both outside the tight shard bounding box and inside curved corners/tear cutouts) is **zero-filled** (`0.0`). Because `reader-v3` is a 6-stage `384×384` ConvNeXt/U-Net architecture using **`InstanceNorm2d`** and large receptive fields:
1. Hard zero-filling creates a massive artificial intensity cliff right along `∂(valid_mask)` that fires false-positive ink responses along every shard boundary and cube seam.
2. Zero-filling `(1 - valid_frac)` of the `384×384` canvas systematically distorts `InstanceNorm2d`'s channel mean $\mu$ and standard deviation $\sigma$ by a factor scaling with $\sqrt{\text{valid\_frac}}$! When `valid_frac = 0.25`, valid papyrus pixels are pushed `+1.5σ` to `+2.0σ` away from the training distribution seen on full `384×384` flat segments!

### 5.2 Hypothesis Tournament (`H5C-1` vs. `H5C-2` vs. `H5C-3`)
Design and benchmark a **zero-retraining, GPU-native PyTorch operator** comparing:
1. **`H5C-1` — Multi-Scale Screened-Poisson / Harmonic Extension + Stationary Band-Matched Tissue Variance Continuation:**
   - Smoothly extends interior boundary values across `~valid_mask` via a fast GPU multi-grid / push-pull harmonic solver (eliminating step cliffs at `∂(valid_mask)`), blended smoothly with distance-decayed stationary band-limited texture (matched to valid-interior `(mean, std)` and radial PSD) so outer canvas statistics never collapse `InstanceNorm2d`.
2. **`H5C-2` — Distance-Weighted Mirror / Voronoi Boundary Extrapolation + Moment-Matched Surrogate:**
   - Reflects interior tissue across the local boundary normal (or nearest valid pixel via jump-flooding / separable EDT on GPU) with smooth distance-gated relaxation toward valid-interior `(mean, std)` plus variance-preserving stationary noise.
3. **`H5C-3` — GPU Normalized-Convolution Mipmap Push-Pull Pyramid + Exact Per-Slice `(μ, σ)` Interior Moment Matching:**
   - Runs a fixed-depth (`L = 6`, `< 15 ms` on GPU for `K = 40, D = 17, 384×384`!) normalized-convolution downsample/upsample push-pull pyramid (`F.avg_pool2d` + bilinear upsample) strictly outside `valid_mask`, injects distance-ramped interior-matched micro-variance strictly in `~valid_mask` (zero at distance `0–2 px` from `∂(valid_mask)` to keep boundary gradients smooth, ramping to match valid tissue variance further out), and applies an exact closed-form moment calibration on `~valid_mask` alone so full-canvas `(μ, σ)` matches valid-interior `(μ, σ)` identically!

### 5.3 Required Drop-In API & Acceptance Gates (`T5-C`)
- **Primary Function:** `pad_partial_sheet_canvas_torch(slab, valid_mask, *, target_hw=(384, 384), seed=0) -> torch.Tensor`
  - Accepts `slab` `[K, D, H, W]` (or `[K, 1, D, H, W]`, `float32`/`bfloat16`/`float16`) and `valid_mask` `[K, H, W]` (`bool`/`float`), returns padded/continued tensor of shape `[K, D, 384, 384]` (or `[K, 1, D, 384, 384]`) on the same device/dtype.
  - Note: must also handle in-place continuation when `slab` is ALREADY `(384, 384)` with partial `valid_mask`!
- **Hard Verification Gates (Built-In Mathematical & GPU Benchmark Suite):**
  1. **Exact Interior Identity:** `max|out[valid_mask] - x[valid_mask]| == 0.0` (bit-exact preservation of every valid CT voxel).
  2. **`InstanceNorm2d` Mean & Std Invariance (`< 2%` across `valid_frac in [0.15, 1.0]`):** Tested across rectangular `170×210` shards, diagonal rotated wedges, concave tear cutouts, and corner-clipped shards:
     $$\frac{|\mu_{\text{full}} - \mu_{\text{valid}}|}{\max(\sigma_{\text{valid}}, 10^{-4})} < 0.02, \qquad \frac{|\sigma_{\text{full}} - \sigma_{\text{valid}}|}{\max(\sigma_{\text{valid}}, 10^{-4})} < 0.02$$
  3. **Boundary Step-Gradient Suppression (`> 10×`):** Mean `|∇I|` across the 1-px perimeter `∂(valid_mask)` reduced by **`> 10×`** relative to zero-padding, with zero overshoot beyond `[min(valid), max(valid)]` (within `<= 5%` tolerance) and zero high-frequency ringing.
  4. **GPU Throughput, VRAM & Edge-Case Safety:** **`< 0.15 s/cube`** for `K = 40, D = 17, 384×384` on A100/G4 (`< 1.0 GB` working VRAM; `< 0.6 s` on 10 GB RTX 3080), finite (`0` NaN/Inf) on `valid_frac = 0.01`, `valid_frac = 1.0`, all-zero `valid_mask`, and constant slices in `fp32`, `bf16`, and `fp16`.

---

## 6. Falsifiable Acceptance Gates & Required Turn-5 Deliverables

### 6.1 Summary Acceptance Gate Table

| Challenge | Primary Metric / Gate | Hard Acceptance Bar | Runtime & Memory Ceiling |
|---|---|---|---|
| **`T5-A`** (`synchronize_and_unwrap_ribbon_sheets`) | Single-wrap tracking accuracy across `40 mm` curved ribbon (`4.5 vx` contacts, `±25 vx` undulation, `20–80 vx` tears, `±1.2 vx` jitter, shuffled IDs) | **`>= 97.0%`** & **`0` bytes mutated** in `P_3d` | **`< 45 s`**, **`< 6 GB` RAM** |
| **`T5-B`** (`score_greek_column_hotspot`) | `8.640` vs `9.362 um` scale drift; separation vs 5 distractors (`D1–D5`) | **`< 3.0%` scale drift**; **`100%` rank separation** (`>= 2.0×` margin) | **`< 0.5 s/probe`**, **`< 5.0 s/ribbon`** |
| **`T5-C`** (`pad_partial_sheet_canvas_torch`) | Interior identity; `InstanceNorm2d` `(μ, σ)` invariance (`valid_frac in [0.15, 1.0]`); `∂(valid_mask)` gradient cut | **`0.0` interior diff**; **`< 2%` `(μ, σ)` drift**; **`> 10×` boundary grad cut** | **`< 0.15 s/cube`** (`K=40, D=17, 384²`), **`< 1.0 GB` VRAM** |

### 6.2 Required Deliverables
1. **`turn5_ribbon_sync_hotspot/TURN5_TOURNAMENT_REPORT.md`:**
   - Complete ranked hypothesis tournament for **`T5-A`** (`H5A-1` vs `H5A-2` vs `H5A-3`), **`T5-B`**, and **`T5-C`** (`H5C-1` vs `H5C-2` vs `H5C-3`).
   - Explicit mathematical derivation of the non-crossing sheet synchronization objective, scale-calibrated Greek morphological features, and exact moment-matched partial-canvas continuation.
   - Practical **Wave-4 Sprint Execution Budget** on `G4` RTX PRO 6000 (`~10.5–12.5 s/cube`) for scouting and unwrapping `40 mm` curved ribbons across `5–8` priority scrolls within our `<= 50 CU` autonomous session ceiling.
2. **`turn5_ribbon_sync_hotspot/turn5_operators.py`:**
   - Self-contained, clean, drop-in NumPy/SciPy/PyTorch reference implementations of:
     - `synchronize_and_unwrap_ribbon_sheets` (plus clean helper dataclasses & read-only sampler interface matching `SparseRibbonVolume`),
     - `score_greek_column_hotspot` (supporting both `probe` and `ribbon` modes),
     - `pad_partial_sheet_canvas_torch` (drop-in GPU tensor operator for `FastCubeSheetRunner` / `reader-v3`).
   - Built-in non-toy analytical/geometric verification suite (`if __name__ == "__main__":`) explicitly proving every gate in Table 6.1 (zero synthetic-ink accuracy claims).
3. **`figures/turn5_operator_diagnostics.png` & `.svg`:**
   - Multi-panel diagnostic figure:
     - **(A) `T5-A` `40 mm` Sheet Synchronization:** Single-wrap tracking accuracy across inter-wrap gap (`4.5–12 vx`) and radial undulation (`±25 vx`) vs fixed-radius cylinder & greedy nearest-neighbor baseline,
     - **(B) `T5-B` Hotspot Discriminator:** Score distributions for Greek-scale motifs vs all 5 distractors (`D1–D5`) plus `8.640 um` vs `9.362 um` scale-invariance parity plot,
     - **(C) `T5-C` Partial-Shard Continuation:** `InstanceNorm2d` `(μ, σ)` drift & boundary step-gradient ratio across `valid_frac in [0.15, 1.0]` (zero-pad vs `H5C-1/2/3`),
     - **(D) End-to-End 8-Scroll `40 mm` Sprint Compute Budget:** Per-scroll `G4` latency & CU breakdown (`Stage I` inference + `T5-C` + `T5-A` + `T5-B`).
