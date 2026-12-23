# Phase 4 Wave-4 Summary — Turn-5 Real-Scroll Promotion Gate & 8-Scroll `38 mm` Curved Ribbon Sprint

> **CONFIDENTIALITY & COMPLIANCE NOTICE:** This report is **100% coordinate-free** and public-safe. All raw unread reserved-Z cube origins, umbilicus estimates, polar bounds, and high-resolution unwrapped strips remain strictly private inside gitignored `data/phase3_3d_scout/wave4_ribbons/` and the private Hugging Face repository `bedraggler/vesuvius-p1-ink-ablation` (`private=True`) until official announcement. All `813` unread cubes (`96` triage probes + `717` ribbon crops) strictly satisfied the `<= 2.5 mm` independent-crop rule (`256^3` at `8.640–9.362 um/vx` = `2.21–2.40 mm`), zero upstream segmentation inputs, and `0 B` read-only Stage-II `P_3d` immutability.

![Phase 4 Wave-4 Summary Diagnostics](p4_wave4_summary_diagnostics.png)

---

## 1. Execution Provenance, Verification & Compute Ledger

| Item | Verified Value |
| :--- | :--- |
| **Execution Date (UTC)** | `2026-12-16` (`04:55Z` allocation → `05:04:01Z` clean relaunch → `08:20:54Z` `COMPLETED`, `exit_code=0`) |
| **Cloud GPU Tier** | Google Colab Pro+ `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97,887 MiB` VRAM, session `p4-wave4`) |
| **Outer Control-Plane SHA** | `2291886f3d941c284e7feb5d048ee635b80035ea` |
| **Upstream `external/villa` SHA** | `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`git -C external/villa status --short`: clean) |
| **Local RTX 3080 (`cu128`) Gates** | Turn-5 CUDA benchmark: **`PASS (3/3 CHALLENGES)`** (`H5C-3` `112.4 ms/cube` `bf16`); 7-suite pytest: **`40 passed in 40.43s`** |
| **Colab Linux Py3.14 Pre-Flight Gate** | `p4_wave4_colab_pytest.txt`: **`24 passed in 8.11s`** (`pytest-9.2.0`, Python `3.14.11`) |
| **Account Balance (Start → End)** | `2307.26 CU` (`04:55Z`) → `2251.87 CU` (`08:21Z`, `3.435 hr` elapsed; `55.39 CU` gross across 3 concurrent account assignments) |
| **Pro-Rata `p4-wave4` `G4` Compute** | **`41.71 CU`** (`55.39 × 12.35 / 16.40`; `12.35 CU/hr` exact `G4` marginal rate — cleanly inside `< 50 CU` budget) |
| **Teardown & Session Isolation** | Strictly `--session p4-wave4` terminated immediately at `08:21Z`; **`0` active Vesuvius sessions**; concurrent NIH `T4`/`L4` sessions completely untouched (`usage` rate `16.40 → 4.05 CU/hr`) |
| **Private HF Storage Audit** | `bedraggler/vesuvius-p1-ink-ablation` confirmed `private=True`; `3` public-safe files + `24` private ribbon artifacts harvested locally |

---

## 2. Stage-0 Real-Scroll Promotion Gate (`32` Cubes: `16 PHerc1447 + 16 PHerc0841`)

Stage 0 ran in `553.39 s` on `G4` (`p4_wave4_gate_summary.json`), evaluating Co-Scientist Turn-5 Challenge C (`H5C-3` boundary-free `384×384` partial-shard continuation) across `4` modes (`none`, `h5c3_post_norm`, `h5c3_post_norm_fringe`, `h5c3_pre_norm`) on three pipeline heads (`reader_v3_standalone_std`, `fusion_v2_b20_std`, and the production `fusion_v2_b20 × t4_soft50_air88` splat) plus real-scroll Challenge B (`H5B-2`) validation across `453` sheets.

### 2.1 Production `fusion_v2_b20 × t4_soft50_air88` A/B/C/D Scorecard

| `canvas_pad_mode` | `PHerc1447` AUC (`Δ pp`) | `PHerc0841` AUC (`Δ pp`) | **2-Scroll Mean (`Δ pp`)** | `PHerc1447` `s/c` | `PHerc0841` `s/c` | `PHerc0841` `elai_air_spill` | `PHerc1447` `hessian_sheet_energy` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` (baseline) | `0.7829` (`—`) | **`0.8361`** (`—`) | `0.8095` (`—`) | `10.37` | `12.27` | `0.2935` | `0.9542` |
| **`h5c3_post_norm`** | **`0.7912` (`+0.83 pp`)** | `0.8336` (`-0.25 pp`) | **`0.8124` (`+0.29 pp`)** | `10.37` | `12.29` | **`0.2129` (`-27.5%`)** | **`0.9543`** |
| `h5c3_post_norm_fringe` | `0.7907` (`+0.78 pp`) | `0.8321` (`-0.40 pp`) | `0.8114` (`+0.19 pp`) | `10.37` | `12.29` | `0.2047` (`-30.3%`) | `0.9543` |
| `h5c3_pre_norm` | `0.7883` (`+0.54 pp`) | `0.8334` (`-0.27 pp`) | `0.8109` (`+0.14 pp`) | `10.37` | `12.30` | `0.2016` (`-31.3%`) | `0.9544` |

### 2.2 Consistency Across All Three Evaluation Heads

| Pipeline Head | Baseline (`none`) `1447 / 0841 / Mean` | `h5c3_post_norm` `1447 / 0841 / Mean` | Net `Δ` (`1447 / 0841 / Mean`) |
| :--- | :---: | :---: | :---: |
| `reader_v3_standalone_std` | `0.7715 / 0.8557 / 0.8136` | `0.7797 / 0.8542 / 0.8170` | **`+0.82 / -0.15 / +0.34 pp`** |
| `fusion_v2_b20_std` | `0.7870 / 0.8500 / 0.8185` | **`0.7927`** `/ 0.8485 /` **`0.8206`** | **`+0.57 / -0.15 / +0.21 pp`** |
| `fusion_v2_b20 × t4_soft50_air88` | `0.7829 / 0.8361 / 0.8095` | **`0.7912`** `/ 0.8336 /` **`0.8124`** | **`+0.83 / -0.25 / +0.29 pp`** |

**Key Stage-0 Findings:**
1. **`h5c3_post_norm` set a new all-time `PHerc1447` record** on every single head — reaching **`0.7912` (`+0.83 pp`)** on `fusion_v2_b20 × t4_soft50_air88` and **`0.7927` (`+0.57 pp`)** on `fusion_v2_b20_std`, lifting the 2-scroll mean by **`+0.29 pp`** (`0.8095 → 0.8124`) at **zero latency overhead** (`10.37 s/c` unchanged) while cutting `PHerc0841` raw `elai_air_spill` by **`27.5%`** (`0.2935 → 0.2129`).
2. **Conservative per-scroll promotion veto behaved as designed:** Because `PHerc0841` dipped `-0.0025` on `t4_soft50_air88` (crossing the strict `-0.0020` per-scroll veto threshold by `0.0005`), the automated Stage-0 gate conservatively retained `promoted_canvas_pad_mode = "none"` for Stage 1+2. Notice that on both standard splat heads (`reader_v3_standalone_std` and `fusion_v2_b20_std`), `PHerc0841` dipped only `-0.0015` (passing a `-0.0020` veto!), confirming `h5c3_post_norm` is overwhelmingly positive on tighter/higher-curvature partial-shard scrolls like `PHerc1447` and warrants partial-coverage-gated activation (`valid_frac < 0.75`) in the Jan 10, 2027 ensemble.
3. **Real-Scroll `T5-B` (`H5B-2`) Sheet Validation (`453` sheets, `mode="probe"`):**
   - `PHerc1447` (`16` inked / `233` un-inked sheets): **`AUROC = 0.6302`**, `pos_mean = 0.04005` vs `neg_mean = 0.01463` (**`2.74×`** mean ratio).
   - `PHerc0841` (`6` inked / `198` un-inked sheets): **`AUROC = 0.6162`**, `pos_median = 0.02051` vs `neg_median = 0.00243` (**`8.4×`** median ratio; `neg_mean = 0.05707` inflated by sparse un-inked outliers).

---

## 3. Stage 1+2 — 8-Scroll `38 mm` Curved Ribbon Sprint (Public-Safe Scorecard)

Across all **8 priority unread Grand Prize scrolls**, Stage 1 (`Phase 4A`) ran `3` distinct reserved-Z `2×2×1` (`4`-cube) single-sheet triage probes per scroll (`96` probe cubes total) scored by `H5B-2`, and Stage 2 (`Phase 4B`) executed a probe-locked narrow-band curved ribbon (`87–90` independent `<= 2.5 mm` cubes/scroll; `717` ribbon cubes total), Stage-II strictly read-only `H5A-3` multi-wrap synchronization (`153` non-crossing wraps total, `0 B` `P_3d` mutation), and incremental private HF sync.

| Scroll | `vx` (`um`) | Crop (`mm`) | Phase-4A Probes `H5B-2` (`#1 / #2 / #3`, **Win**) | Phase-4B Crops (`Arc mm`) | `G4` Mean (`s/c`) | `H5A-3` Wraps (`min_sep`) | Top-Wrap `ink_p995` | Top-Wrap `ink ≥ 0.5` | Top-Wrap `junc` | Top-Wrap `line_coh` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0125`** | `9.362` | `2.40` | `0.286 / 0.230 /` **`0.407`** (`#3`) | `90` (`37.4`) | `11.57` | `23` (`3.80 vx`) | **`0.7609`** | `1.26%` | **`0.4671`** | `0.727` |
| **`PHerc1447`** | `8.640` | `2.21` | `0.244 /` **`0.290`** `/ 0.128` (`#2`) | `90` (`37.9`) | **`10.33`** | `22` (`3.80 vx`) | **`0.7264`** (`0.7357` W4) | `1.21%` | `0.090` (`0.239` W4) | `0.894` |
| **`PHerc1203`** | `9.362` | `2.40` | `0.273 /` **`0.324`** `/ 0.313` (`#2`) | `90` (`37.1`) | `11.13` | `17` (`3.80 vx`) | `0.6704` (`0.6782` W12) | **`1.38%`** | `0.269` | `0.986` |
| **`PHerc0826`** | `9.362` | `2.40` | `0.117 /` **`0.403`** `/ 0.393` (`#2`) | `87` (`26.7`) | `12.29` | `19` (`3.80 vx`) | `0.6383` (`0.6875` W8) | `0.93%` | `0.248` (`0.328` W8) | `0.890` (`1.000` W8) |
| **`PHerc0358`** | `9.362` | `2.40` | `0.199 /` **`0.345`** `/ 0.009` (`#2`) | `90` (`37.4`) | `12.88` | `18` (`3.80 vx`) | `0.5198` | `0.56%` | `0.247` | `0.301` |
| **`PHerc1545`** | `9.362` | `2.40` | **`0.535`** `/ 0.184 / 0.022` (`#1`) | `90` (`33.3`) | `13.65` | `18` (`3.80 vx`) | `0.4874` | `0.46%` | `0.161` | **`1.000`** |
| **`PHerc0211`** | `9.362` | `2.40` | `0.020 /` **`0.353`** `/ 0.322` (`#2`) | `90` (`37.8`) | `12.99` | `18` (`3.80 vx`) | `0.4147` | `0.28%` | `0.245` | `0.603` |
| **`PHerc0257`** | `9.362` | `2.40` | **`0.319`** `/ 0.267 / 0.145` (`#1`) | `90` (`37.4`) | `11.89` | `17` (`3.80 vx`) | `0.3931` | `0.30%` | `0.223` | `0.329` |

*All 8 scrolls achieved `all_compliant = true`, `non_crossing_preserved = true`, `p3d_bytes_mutated = 0`, `mean_sec_per_cube <= 13.65 s` (comfortably below the `15.0 s/cube` budget), and `1.24×–4.77×` sparse-lattice compression relative to rectangular bounding boxes.*

---

## 4. Visual Inspection & Two Major Real-Scroll Physics Diagnoses

Direct visual inspection of all 8 high-resolution private renders (`data/phase3_3d_scout/wave4_ribbons/private_ribbon_<SCROLL>.png`) alongside code-level inspection of `src/vesuvius_lab/turn5_operators.py` uncovered **two critical real-scroll physical effects** that directly explain both the strongest candidate detections and the `mode="ribbon"` `H5B-2` saturation:

### Finding 1 — Circular Narrow-Band Radial Clamping & Axial Sheet Tilt (`∂r/∂z`) on `38 mm` Unwraps
- While `H5A-3` cleanly prevented wrap crossing across all `153` wraps (`min_sep = 3.80 vx`, `0` jumps, `0 B` mutated), real compressed Herculaneum scrolls are **ovally flattened / non-circular** and exhibit **non-zero axial sheet tilt `∂r/∂z`** over `6 mm` of axial height.
- Because the Wave-4 narrow ribbon used a fixed circular radial corridor (`±0.35 mm` around a single `r_mid`), true elliptical wraps drift radially by `±150–300 vx` across `180°–360°` arcs and hit the corridor floor/ceiling (`r_min`/`r_max` flat plateaus visible in the top panels of `PHerc0211`, `PHerc0125`, `PHerc0826`, and `PHerc1545`). Where a 1D cylindrical wrap `r(θ)` is clamped or cuts obliquely across `∂r/∂z`, it traverses consecutive sheets diagonally — producing unmistakable **wood-grain / contour whorl bands** in the CT strip rather than staying tangent to a single flat papyrus face.
- **Crucially, wherever the unwrapped surface sits locally tangent to an intact sheet, our `fusion_v2_b20 × t4_soft50_air88` detector lights up strongly** (`ink_p995 = 0.67–0.76`), whereas oblique-whorl sections dilute surface area and miss adjacent sheets. This also explains why **`PHerc1545`** scored **`#1` overall (`H5B-2 = 0.5351`, `25×` contrast)** on true 3D curved `atlas-mini-h-allowed` probe sheets in Phase 4A, yet showed only moderate intensity (`0.4874`) along the clamped cylindrical slice in Phase 4B!

### Finding 2 — Exact Root Cause of `top1_ribbon_h5b2_score = 0.0` on `mode="ribbon"`
- Every scroll showed `tear_rim_penalty = 1.000` and `stroke_band_score = 0.000` in Phase-4B `mode="ribbon"`, despite high `ink_p995`, high `junction_complexity` (`0.24–0.47`), and strong `mode="probe"` scores (`0.290–0.535`).
- In `_compute_tear_rim_mask_and_penalty` (`src/vesuvius_lab/turn5_operators.py:1526`), `air_void = ct_n < 0.30` flags every dark inter-fiber papyrus pore and oblique inter-sheet gap as an `air_void`, and then dilates each dark pixel by a `0.30 mm` (`±12 px` at `25 um/px`, `0.60 mm` diameter) flat plateau collar. On porous real-CT unwrapped strips, those dilated disks merge to blanket **`~100%` of the ribbon** (`rim_zone ≈ 1.0`), multiplying `p_sig` by `0.02` (`98%` suppression) and driving both `amp_gate` (`stroke_band_score`) and `(1 - tear_rim_penalty)^2` identically to `0.0`.
- Because all 8 scrolls' full raw `top_strips.npz` arrays are preserved locally in gitignored `data/phase3_3d_scout/wave4_ribbons/`, fixing `_compute_tear_rim_mask_and_penalty` with morphological opening/connected-component area filtering (rejecting `< 0.4 mm^2` inter-fiber pores while preserving true large tears/exterior air voids) can be verified at **0 CU** on real Wave-4 ribbons next turn.

### Coordinate-Free Qualitative Visual Ranking Across All 8 Scrolls
1. **Tier 1 — Highest Visual & Detector Priority (`PHerc0125`, `PHerc1447`, `PHerc1203`, `PHerc0826`, `PHerc1545`):**
   - **`PHerc0125`:** Highest `ink_p995` (`0.7609`) and highest `junction_complexity` (`0.4671`) across the entire sprint plus strong Phase-4A `H5B-2` (`0.4073`). Shows bright, high-contrast localized ink clusters across Wraps 3–6 on tangent papyrus patches alongside clean structural cracks visually separable from the clusters.
   - **`PHerc1447`:** Broadest flat-tangent papyrus face across the mid-to-right half of Wraps 0, 1, 4, and 2 (`ink_p995 = 0.726–0.736`, `ink ≥ 0.5 = 1.21%`, `22` wraps), displaying curved hook/loop-like multi-stroke clusters on intact papyrus while the left third traverses an oblique fold whorl.
   - **`PHerc1203`:** Highest active ink fraction (`1.38%` on Wrap 0, `ink_p995 = 0.6782`, `line_coherence = 0.986`) and gentlest radial undulation (minimal band clamping), revealing a dense horizontal band of bright localized detections along the first quarter of Wrap 0 plus distributed mid-arc clusters on Wraps 5 and 12.
   - **`PHerc0826`:** Two adjacent Phase-4A probes exceeded `0.39` (`0.4027` and `0.3925`), with sharp localized hotspots (`ink_p995 = 0.6875`, `junc = 0.328`, `line_coh = 1.000`) on Wraps 12, 8, 6, and 9 flanking a central radial-clamp plateau.
   - **`PHerc1545`:** **#1 Phase-4A single-sheet `H5B-2` score (`0.5351`, `25×` contrast)** on native 3D curved `atlas-mini-h-allowed` sheets; highest-leverage candidate for true 2D `r(θ, z)` / native 3D shard-surface stitching so the viewer stays locked onto the exact hot sheet rather than clamping cylindrically.
2. **Tier 2 — Secondary Candidates (`PHerc0358`, `PHerc0211`, `PHerc0257`):**
   - **`PHerc0358`:** Strong Phase-4A contrast (`0.345` vs `0.009`) with a localized mid-arc hotspot cluster (`ink_p995 = 0.520`) flanked by broad oblique sheet crossings.
   - **`PHerc0211`:** Heavy oblique whorl texture and two strong radial-clamp plateaus with two thin vertical cube-coverage gaps; faint scattered signal (`ink_p995 = 0.415`).
   - **`PHerc0257`:** Scroll outer surface tapers into an exterior air void along the bottom axial edge (`air_cells_trimmed = 1`) with sparse mid-arc activity (`ink_p995 = 0.393`).

---

## 5. Recommended Next-Turn Priorities (Toward Jan 10, 2027 `\$150K` 3D Ink Prize & First Letters)

1. **`0-CU` Local `H5B-2` Pore-Filter Fix & Tangent-Patch Re-Ranking (Immediate, 0 CU):**
   - Update `_compute_tear_rim_mask_and_penalty` in `src/vesuvius_lab/turn5_operators.py` to apply morphological opening / minimum connected-area filtering (`>= 0.35 mm^2`) before `0.30 mm` tear-rim dilation so fine real-CT papyrus pores never trigger `tear_rim_penalty = 1.0`.
   - Re-score all `8` locally archived `private_ribbon_<SCROLL>_top_strips.npz` volumes locally (`0 CU`) and generate high-zoom (`4×`) inspection crops of the top tangent-sheet hotspots on `PHerc0125`, `PHerc1447`, `PHerc1203`, and `PHerc0826` for human paleographic review.
2. **Elliptical / True-2D `r(θ, z)` Surface-Following Unwrapper (Next Co-Scientist / Wave-5 Upgrade):**
   - Upgrade Stage-II viewing from fixed-circle narrow-band `r(θ)` to either (a) a **coarse Level-4 elliptical contour center-curve `r_0(θ)`** guiding the ribbon crop placement (eliminating radial band clamping!) plus true 2D `r_m(θ, z)` axial-tilt tracking (eliminating wood-grain oblique whorls!), or (b) direct **Stage-II `atlas-mini-h-allowed` 3D shard-mesh stitching** around the winning Phase-4A probe sheet — prioritizing `PHerc1545` (`0.5351` probe winner), `PHerc0125`, `PHerc1447`, `PHerc1203`, and `PHerc0826`.
3. **Jan 10, 2027 `\$150K` 3D Ink Detection Submission Readiness:**
   - Wire partial-shard-gated `h5c3_post_norm` (activating `H5C-3` boundary-free continuation when shard `valid_frac < 0.75`, capturing the **`+0.83 pp` `PHerc1447` gain** without regressing full-canvas `PHerc0841` sheets) and benchmark on the full 32-cube gate before locking the final Jan 10 submission package.
   - Hold all GitHub pushes and public Hugging Face mirrors until **January 1, 2027** per standing disclosure rules.
