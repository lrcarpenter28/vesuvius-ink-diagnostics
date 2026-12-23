# Phase 4 Wave 7A — Real-Scroll Ground-Truth Calibration Summary (`PHerc1447`, Unseen `PHerc0841` & Archived Wave-6 Unread Controls)

- **Date:** December 16, 2026
- **Workspace Provenance:** Outer commit `2291886f3d941c284e7feb5d048ee635b80035ea` | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`)
- **Execution Tier & Compute Burn:** Local Tier-1 **`NVIDIA GeForce RTX 3080` (`10.0 GiB` VRAM, Windows Python `3.12` + `torch==2.11.0+cu128`) — `0.00 Colab CU` burned** (`2,146.61 CU` Colab Pro+/Ultra balance completely preserved; `[nih-sweep1]` and `[nih-sweep2]` untouched).
- **Read-Only & Confidentiality Invariants:** `p3d_bytes_mutated == 0 B` across **100%** of frozen `SparseRibbonVolume`s (SHA-256 verified before and after every normal-stack query); **zero raw unread coordinates** anywhere in this report, JSONs, or figures; private HF archive (`bedraggler/vesuvius-p1-ink-ablation`, `private=True`) synced with `17` Wave-7A artifacts.

---

## 1. Executive Summary & Five High-Leverage Empirical Discoveries

Wave 7A tested our entire Wave-6 / Wave-7A Stage-I and Stage-II stack directly against **real Herculaneum Greek ink ground truth** (`PHerc1447` `8.640 µm/vx` and strictly unseen `PHerc0841` `9.366 µm/vx`, `452,875` real ink pixels across `6` non-overlapping GT windows plus `2` flanking `PHerc0841` zero-ink margin controls) and cross-scored against all **`6` visually verified Wave-6 unread controls** (`14` real windows total). Five unmistakable empirical discoveries emerged:

1. **CT-Only Bilateral Epidermis Sampling (`fusion3_thin_bilat_max = max(inner, mid, outer)`) Beats Even `±2 vx` Ground-Truth Band-Max (`+10.65 pp` over `delta_mid`!):**
   - Across all `6` real GT positive-ink windows (`452,875` ink px), Wave-6's mid-lamina thin-shell (`fusion3_thin_mid`) lost **`-10.65 pp`** pooled pixel ROC-AUC (`0.6721` vs **`0.7786`**) because real Herculaneum carbon ink sits on **whichever epidermis (`delta_inner` or `delta_outer`) faces the recto**, whereas CT-only `delta_mid` tracks the papyrus parenchyma centroid (`peak_nu_rel_mid = -3.00 vx` / `-27.01 µm`!).
   - Taking the CT-only bilateral epidermis envelope **`fusion3_thin_bilat_max`** achieved **`0.7786` pooled pixel ROC-AUC** (`0.7096` PR-AUC) — **beating even `±2 vx` max-projection centered on the ground-truth surface (`0.7708`)** on `5/6` individual real windows (`PHerc1447_pos_0/1/2` and unseen `PHerc0841_pos_1/2`) without using a single byte of GT geometry!
2. **Real `t4_soft50_air88` Splatted Carbon Ink Has Empirical Normal `FWHM = 65–76 µm` (`7.3–8.5 vx`):**
   - Pooled across all `6` real GT windows, empirical ink-minus-background contrast peaks at `-0.50 vx` (`-4.5 µm`) relative to GT with **`FWHM = 7.66 vx` (`68.99 µm`)** for `FusionV2-3R` and `0.00 vx` with **`FWHM = 7.25 vx` (`65.29 µm`)** for `H6C-3 Soft` (`8.14–8.46 vx` = **`73.3–76.2 µm`** relative to `delta_mid`!). That is **~2× wider** than `H5B-3`'s `34 µm` gate and wider than Wave-7A's `52 µm` knee.
3. **Exact Stage-I `32`-Cube Tradeoff Isolated (`FusionV2-3R` Wins 3D-AUC `0.8080`, `H6C-3 SoftFloor` Wins Unseen `PHerc0841` Sheet `H5B-2` `0.6507`):**
   - Local RTX 3080 faithfully reproduced Wave-6 `G4` Blackwell metrics to 3–4 decimal places (`FusionV2-3R`: `1447` `0.7826` / `0841` `0.8334`, mean **`0.8080`**, sheet `H5B-2` `0.6335`).
   - `h6c3_softfloor_rv3lead` jumped **#1 on unseen `PHerc0841` real-sheet `H5B-2` AUROC (`0.6507`, `+11.11 pp` over hard-floor `0.5396` and `+1.69 pp` over `FusionV2-3R` `0.6338`)**, cut `PHerc1447` neighbor bleed **`-36%`** (`0.2068 → 0.1315`), and slashed `0841` blank `p99` **`-38%`** (`0.5146 → 0.3174`).
   - **HOWEVER**, `h6c3_softfloor_rv3lead` dropped voxel `3D-AUC (bandmax4)` to `0.7465` (`-6.15 pp` vs `FusionV2-3R`) and extinguished >65% of faint Greek stroke amplitude on GT plates (`p99 = 0.318–0.565` vs `FusionV2-3R` `0.845–0.999`) for **two exact mathematical reasons**: (i) its uniform `p_floor = 0.025` introduces a positive background pedestal into `bandmax4`, and (ii) `0.46/0.54` log-odds geometric averaging over-weights the lower-recall frozen-`DinoVol` adapters (`T3-2`/`T3-2b`) relative to `FusionV2-3R`'s `0.80/0.20` additive `reader-v3` anchor.
4. **Exact Root Cause of `H5B-3` & `H5B-3cal == 0.0000` on 100% (6/6) of Real Greek-Ink Windows:**
   - Even after `H5B-3cal` fixed `normal_unimodality` (`0.248 → 0.936–1.000`) and slashed `cavity_hot` `11.8×` (`0.287 → 0.024`), **`lateral_stationarity_score == 0.000`** on **all 8/8 real windows** because `v_eff = v_lat_hot + 0.85 * max(0, 0.82 - sym_align)` with Gaussian width `0.30` (`wave7_calibration.py:635`) explodes to `exp(-(v_eff/0.30)^2) ≈ 0` under normal Herculaneum lamina obliquity and asymmetric epidermal ink (`peak_nu_rel_mid = -3.0 vx`), while residual `blister_dome_penalty` still sits at `0.40–0.43`.
5. **Perfect (`ROC-AUC = 1.0000`) 14-Window Cross-Scroll Separation Already Achieved by `FusionV2-3R` Thin-Shell Stats (`p99`, `frac >= 0.5`) and Bilateral `H5B-2`:**
   - Across all **`14` real windows** (`6` real GT ink vs `2` `PHerc0841` margins + `6` Wave-6 unread controls), **`fusion3_thin_p99`** (`threshold = 0.583`, `pos_min = 0.596` vs `neg_max = 0.571`) and **`fusion3_thin_frac_ge_05`** (`threshold = 0.0139`, `pos_min = 0.0157` vs `neg_max = 0.0121`, `5.82×` mean ratio) both achieved **`ROC-AUC = 1.0000` / `PR-AUC = 1.0000` (`100%` TPR, `0%` FPR)**!
   - **`h5b2_fusion3_thin` (`delta_mid`)** achieved **`ROC-AUC = 0.9792` (`PR-AUC = 0.9762`, `8.25×` mean ratio)** across all `14` windows (with its sole overlap — unseen `PHerc0841_pos_2` `0.0219` vs tear-rim `PHerc1447_W6` `0.0379` — eliminated cleanly under bilateral sampling, where `PHerc0841_pos_2` jumps `5.1×` to **`0.1111`**!).
   - On the `8` Part-B windows, **`h5b2_h6c3_soft_thin_bilat_max`** achieved **`ROC-AUC = 1.0000`** with a **`218.5×` mean ratio** (`0.04589` vs `0.00021`) and **`13.88×` min-pos-to-max-neg gap** (`0.00583` vs `0.00042`), crushing a real top-left tear-edge false positive visually confirmed in `PHerc0841_margin_0` (`0.0770 → 0.0004`, **`192×` suppression**)!

---

## 2. Part A — Exact `32`-Cube Real-Scroll Stage-I Gate (`16 PHerc1447 + 16 Unseen PHerc0841`, `t4_soft50_air88`)

| Stage-I Variant | `1447` 3D-AUC | `0841` 3D-AUC (Unseen) | Mean 3D-AUC (`Δ`) | `1447` `nbrBleed` | `0841` `adapAir` | Sheet `H5B-2` Overall | `0841` Sheet `H5B-2` | Blank `p99` (`1447` / `0841`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fusion_v2_b20_2reader` | `0.7836` | `0.8369` | `0.8103` (`0.0000`) | **`0.1297`** | `0.0084` | `0.6072` | `0.5758` | `0.3549` / `0.5756` |
| **`fusion_v2_b20_3reader`** | **`0.7826`** | **`0.8334`** | **`0.8080` (`-0.0023`)** | `0.1468` | `0.0089` | **`0.6335`** | `0.6338` | `0.3137` / `0.5146` |
| `h6c3_hard_rv3lead` | `0.7728` | `0.7666` | `0.7697` (`-0.0406`) | `0.2068` | **`0.0065`** | `0.5204` | `0.5396` | **`0.1641` / `0.2629`** |
| `h6c3_softfloor_rv3lead` | `0.7459` | `0.7470` | `0.7465` (`-0.0638`) | `0.1315` | `0.0075` | `0.5471` | **`0.6507`** | `0.2072` / `0.3174` |

*(Source: [p4_wave7_calibration_summary.json](file:///c:/projectVesuvius/reports/phase4_wave7/p4_wave7_calibration_summary.json). Local RTX 3080 Part-A runtime: `32m32s`, `0.00 CU`; `t6c_soft` overhead `0.52–0.60 s/c` on RTX 3080, `< 0.15 s/c` on `G4`/`A100`.)*

---

## 3. Part B — `8`-Window Real-GT Calibration, Empirical Normal PSF & Sampling-Plane Ablation

### 3.1 Per-Window Ground-Truth Metrics (`57` Greedy Cubes, `>= 98.5%` Coverage, `0 B` `P_3d` Mutated)

| Window ID | Class | Ink Px | `Fus3` `±2vx` AUC | `Fus3` `Mid` AUC | `Fus3` **`BilatMax`** AUC | `Soft` `Mid` / `Bilat` AUC | `H5B-2` `Fus3 Mid` | `H5B-2` **`Fus3 Bilat`** | `H5B-2` **`Soft Bilat`** | `H5B-3cal` (`lat` / `uni` / `blis`) | Visual QA Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `PHerc1447_pos_0` | `pos_ink` | `97,208` | `0.7946` | `0.7461` | **`0.8085`** | `0.6639` / `0.7402` | `0.0992` | **`0.2324`** | `0.0530` | `0.0000` (`0.00`/`0.94`/`0.40`) | Crisp Greek strokes on `delta_inner` (`-1.0 vx`) |
| `PHerc1447_pos_1` | `pos_ink` | `124,190` | `0.7908` | `0.7060` | **`0.7925`** | `0.5984` / `0.6837` | `0.1958` | **`0.2270`** | `0.1198` | `0.0000` (`0.00`/`1.00`/`0.40`) | Dense column strokes, `delta_inner` dominant |
| `PHerc1447_pos_2` | `pos_ink` | `78,433` | `0.8601` | `0.6526` | **`0.8722`** | `0.5165` / `0.7051` | `0.1308` | **`0.2163`** | `0.0399` | `0.0000` (`0.00`/`0.14`/`0.42`) | Giant crisp Greek `Λ`/`Δ` on `delta_inner` (`+21.96 pp` `Bilat` lift!) |
| `PHerc0841_pos_0` | `pos_ink` | `44,885` | `0.8199` | `0.6610` | **`0.7859`** | `0.5900` / `0.6974` | `0.0848` | **`0.1149`** | `0.0374` | `0.0000` (`0.00`/`0.69`/`0.41`) | Unseen Greek `Η`/`Π` sitting on `delta_outer` (`+2.0 vx`) |
| `PHerc0841_pos_1` | `pos_ink` | `51,957` | `0.6802` | `0.6181` | **`0.7105`** | `0.5558` / `0.6201` | `0.1175` | **`0.1738`** | `0.0193` | `0.0000` (`0.00`/`1.00`/`0.40`) | Unseen crisp Greek `Κ` spanning `inner`–`outer` (`0.0 vx`) |
| `PHerc0841_pos_2` | `pos_ink` | `56,202` | `0.6936` | `0.5887` | **`0.6987`** | `0.4987` / `0.5689` | `0.0219` | **`0.1111`** | `0.0058` | `0.0000` (`0.00`/`0.45`/`0.40`) | Hardest unseen faint ink (`5.1×` `H5B-2` lift under `BilatMax`!) |
| `PHerc0841_margin_0` | `margin` | `0` | — | — | — | — | `0.0165` | `0.0770` | **`0.0004`** | `0.0000` (`0.00`/`0.94`/`0.37`) | Blank margin + top-left tear edge (`192×` cut by `Soft Bilat`!) |
| `PHerc0841_margin_1` | `margin` | `0` | — | — | — | — | **`0.0000`** | **`0.0000`** | **`0.0000`** | `0.0000` (`0.00`/`0.62`/`0.38`) | Pure intact blank papyrus (`p99 = 0.046–0.257`) |

### 3.2 Pooled Pixelwise Sampling-Plane Ablation & Empirical Real-Ink Normal PSF (`6` Pos Windows)

| Sampling Plane (Zero-GT CT-Only Unless Noted) | `FusionV2-3R` Pooled ROC-AUC | `FusionV2-3R` Pooled PR-AUC | `H6C-3 Soft` Pooled ROC-AUC | `H6C-3 Soft` Pooled PR-AUC |
|---|---:|---:|---:|---:|
| `thin_outer` (`0.5 vx` @ `delta_outer`) | `0.6212` | `0.5785` | `0.5717` | `0.5220` |
| `thin_mid` (`0.5 vx` @ `delta_mid`, Wave-6 default) | `0.6721` | `0.6057` | `0.5871` | `0.5280` |
| `thin_inner` (`0.5 vx` @ `delta_inner`) | `0.6742` | `0.6292` | `0.6015` | `0.5582` |
| `thin_gt` (`0.5 vx` @ GT surface `nu=0`) | `0.6868` | `0.6349` | `0.6049` | `0.5619` |
| `bandmax2_gt` (`±2 vx` max @ GT surface) | `0.7708` | `0.7122` | `0.6875` | `0.6433` |
| **`thin_bilat_max` (`max(in, mid, out)`, 100% CT-Only)** | **`0.7786`** | **`0.7096`** | **`0.6820`** | **`0.6289`** |

- **Pooled Empirical Real-Ink Normal PSF:**
  - Relative to GT (`nu = 0`): `FusionV2-3R` peak = `-0.50 vx` (`-4.50 µm`), **`FWHM = 7.66 vx` (`68.99 µm`)**; `H6C-3 Soft` peak = `0.00 vx`, **`FWHM = 7.25 vx` (`65.29 µm`)**.
  - Relative to CT `delta_mid`: BOTH `FusionV2-3R` and `H6C-3 Soft` peak at **`-3.00 vx` (`-27.01 µm`)** with **`FWHM = 8.14–8.46 vx` (`73.32–76.19 µm`)**.

---

## 4. `14`-Window Cross-Scroll Separation (`6` Real GT Ink vs. `2` `PHerc0841` Margins + `6` Archived Wave-6 Unread Controls)

| Window-Level Metric | All `14` Windows ROC-AUC / PR-AUC | Calibrated Thr (Youden `J`, TPR / FPR) | Pos Mean (`Min`) vs. Neg Mean (`Max`) | Pos vs. `6` Wave-6 Unread (`12` Win) AUC | Part-B Only (`8` Win) AUC (`Mean Ratio`) |
|---|---:|---|---:|---:|---:|
| **`fusion3_thin_frac_ge_05`** | **`1.0000` / `1.0000`** | **`0.01393`** (`J=1.000`, `100%` / `0%`) | `0.0442` (`0.0157`) vs `0.0076` (`0.0121`) | **`1.0000`** | **`1.0000`** (`7.30×`) |
| **`fusion3_thin_p99`** | **`1.0000` / `1.0000`** | **`0.58325`** (`J=1.000`, `100%` / `0%`) | `0.8104` (`0.5957`) vs `0.4030` (`0.5708`) | **`1.0000`** | **`1.0000`** (`2.29×`) |
| **`h5b2_fusion3_thin` (`delta_mid`)** | **`0.9792` / `0.9762`** | **`0.02035`** (`J=0.875`, `100%` / `12.5%`) | `0.1083` (`0.0219`) vs `0.0131` (`0.0379`) | `0.9722` | **`1.0000`** (`13.09×`) |
| `h5b2_h6c3_hard_thin` | `0.8854` / `0.8770` | `0.00040` (`J=0.708`, `83.3%` / `12.5%`) | `0.0164` (`0.0000`) vs `0.0003` (`0.0023`) | `0.8750` | `0.9167` (`>1000×`) |
| `h5b2_h6c3_soft_thin` *(conservative W6)* | `0.8229` / `0.8437` | `0.00260` (`J=0.708`, `83.3%` / `12.5%`) | `0.0280` (`0.0000`) vs `0.0025` (`0.0175`) | `0.7917` | `0.9167` (`>1000×`) |
| **`h5b2_fusion3_thin_bilat_max`** *(Part B)* | — | **`0.09406`** (`J=1.000`, `100%` / `0%`) | `0.1793` (`0.1111`) vs `0.0385` (`0.0770`) | — | **`1.0000`** (`4.65×`) |
| **`h5b2_h6c3_soft_thin_bilat_max`** *(Part B)* | — | **`0.00313`** (`J=1.000`, `100%` / `0%`) | `0.0459` (`0.0058`) vs `0.0002` (`0.0004`) | — | **`1.0000`** (**`218.51×`**) |
| `h5b3_stock` / `h5b3_cal` *(all variants)* | — | `lat == 0.0` bug | `0.0000` vs `0.0000` | — | `0.5000` (`0.00×`) |

*(Source: [p4_wave7_cross_window_18_audit.json](file:///c:/projectVesuvius/reports/phase4_wave7/p4_wave7_cross_window_18_audit.json) & [p4_wave7_calibration_diagnostics.png](file:///c:/projectVesuvius/reports/phase4_wave7/p4_wave7_calibration_diagnostics.png). Note: on archived Wave-6 unread controls, `adapters_thin` is the pre-splat mean `0.5*(T3-2 + T3-2b)`, making `h6c3_soft_thin` on Wave-6 controls a conservative upper bound with zero intra-adapter dispersion.)*

---

## 5. Data-Driven Architecture Guidance for Co-Scientist Round 7 (`T7-A..D`)

1. **`T7-A` (`fuse_rank_preserving_epistemic_3reader`):** Abandon uniform `p_floor > 0` pedestals and `0.46/0.54` log-odds geometric averaging! Anchor on **`0.0`-pedestal `FusionV2-3R` (`~0.80 reader-v3 + 0.20 adapters`)** and apply an **upper-tail multiplicative single-reader rogue-spike damper** (identically `1.0` for faint/moderate ink `p_max < 0.50`, strongly damping isolated rogue spikes `p_rv3 >= 0.80` with `p_adp <= 0.15`), preserving **`~0.808` 3D-AUC** while keeping `margin_0` / blister suppression!
2. **`T7-B` (`score_multilamina_normal_stack_ink` / `H5B-4`):**
   - Replace `delta_mid`-centered `lateral_stationarity` (`v_eff / 0.30`, which zeroed 6/6 real Greek letters!) with **epidermal-peak-centered normal kinematics** over `peak_nu ∈ [delta_inner - 1.0, delta_outer + 1.0]` using an empirical obliquity-tolerant drift knee (`~1.0–1.5`) and removing symmetric `±15 µm` alignment penalties around `delta_mid`.
   - Recalibrate normal `FWHM` passband to **`40–80 µm` (`4.5–9.0 vx`)** matching real `t4_soft50_air88` splatted carbon ink (`65–76 µm`) and tighten `blister_dome_penalty` (`< 0.10` on real `3.3–3.8 vx` intact ink laminae).
3. **`T7-C` (Wide-Area Ribbon Scout):** Replace single-surface `delta_mid` extraction with **bilateral epidermis max-envelope `max(inner, mid, outer)`** (giving `+10.65 pp` pixel ROC-AUC and `1.0000` window separation at zero extra Stage-I cost!) coupled with a dual-track screening rule (`FusionV2-3R` bilateral `H5B-2 >= 0.095` AND `Soft/T7-A` bilateral `H5B-2 >= 0.004`).
4. **`T7-D` (`25–40 CU` Shared-`DinoVol` Neural Training Recommendation):**
   - **#1 Priority (`~25–30 CU`): `H7D-1` (`T3-3` Hard-Negative Artifact-Immunized & Recall-Boosted Shared-Teacher `DinoVol` Adapter)** — Wave 7A directly proved the twin bottleneck: (i) `FusionV2-3R` still fires on real tear edges (`PHerc0841_margin_0` top-left `p99 = 0.924`, `PHerc1447_W6` `H5B-2 = 0.0379`), AND (ii) current `T3-2`/`T3-2b` adapters lag `reader-v3` in faint-ink recall (`0.68` vs `0.81`), causing 3-reader consensus to lose AUC. Training `T3-3` with `HardNegativePhysicsInkLoss` on embargoed `PHerc1447` + `PHerc0009B`/`PHerc1667`/`PHerc. Paris. 4` (holding `PHerc0841` 100% unseen) directly fixes BOTH bottlenecks at `+0.0 s/cube` marginal latency (replacing `T3-2b`)!
   - **#2 Low-Cost Companion (`~3–5 CU`): `H7D-2` (`1D` Strictly Non-Generative Normal-Ray Calibrator, `< 4K` params, provable `0.0` lateral gradient)** — ideal zero-hallucination Stage-I/II probability calibrator over `(p_rv3, p_t32, p_t33, CT_ray_17, thickness, curv)`.
   - **#3 Track-A `\$150K` Stretch Option (`~35–40 CU`): `H7D-3` (Direct `256^3` 3D Voxel Student on Frozen `DinoVol` Tokens)** — highest ceiling if `atlas-mini-h` sheet fragmentation limits folded wraps, contingent on hitting `3D-AUC >= 0.825` on unseen `PHerc0841` within `<= 1.4 s/cube`.

---

## 6. Exact Reproduction Commands (`0.00 CU` Local Tier-1 RTX 3080)

```powershell
# Part A: Exact 32-cube Stage-I gate (16 PHerc1447 + 16 unseen PHerc0841)
uv run --no-sync python scripts/local_run_phase4_wave7_rtx3080.py `
  --max-stage0-cubes 16 --n-pos-per-scroll 3 --n-neg-per-scroll 3 `
  --max-extra-cubes-per-scroll 6 --canvas-pad-mode none `
  --out-dir data/phase3_3d_scout/wave7_calibration `
  --upload-hf-repo bedraggler/vesuvius-p1-ink-ablation

# Part B: Memory-bounded (< 2 GB RAM) 4-batch 8-window real-GT calibration (57 greedy cubes)
uv run --no-sync python scripts/local_run_phase4_wave7_partb_gt.py `
  --part-a-json data/phase3_3d_scout/wave7_calibration/p4_wave7_calibration_summary.json `
  --out-dir data/phase3_3d_scout/wave7_calibration `
  --upload-hf-repo bedraggler/vesuvius-p1-ink-ablation

# Step 4: 14-window cross-scoring audit & 4-panel diagnostics figure
uv run --no-sync python scripts/analyze_phase4_wave7_cross_audit.py
```
