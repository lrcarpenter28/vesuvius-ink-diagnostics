# Co-Scientist Turn-8 Research Tournament Brief: Coarse-to-Fine Intact Literary Habitat Funnel (`T8-A`), `SO(3)` / Cylindrical-Normal-Invariant Fast `<= 0.75 s/cube` 3D Voxel Scout (`T8-B`) & Multi-Wrap Radial-Bleed Veto + Contrast-Invariant `1×1` Ray Calibrator (`T8-C`)

**Project:** Vesuvius Challenge — Herculaneum Micro-CT 3D Ink Detection Sprint (`\$150K` January 10, 2027), Monthly Progress Prizes (`\$20K` / mo), and First Letters / `PHerc. Paris. 4` Title (`\$50K` June 25, 2027)  
**Date:** December 17, 2026  
**Workspace Provenance:** Outer commit `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Turn-7 operators `33/33` RTX 3080 CUDA gates + full 13-scroll reserved habitat profile + Wave-7B zero-leakage benchmark & unread sweeps) | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`)  
**Attached Context Files in `Round 8 Co-scientist`:**
- `HANDOFF_PROMPT_TURN8.md` — Workbench launcher prompt summarizing deliverables for `Round 8 Co-scientist/Return/`.
- `SUMMARY.md` & `p4_wave7b_summary_diagnostics.png` — Complete Wave-7B empirical report and 6-panel coordinate-free diagnostics figure.
- `p4_wave7b_stage1_zero_cu_gate.json` — Real-scroll Stage 7B-1 `32`-cube + `8`-window `H7B-4` GT/margin (`SoftFloor ROC-AUC = 1.0000`, `14.72×`) + `6`-control audit (`-35%` to `-55%` suppression).
- `p4_wave7b_neural_tournament_summary.json` — Zero-leakage Wave-7B `7`-variant `32`-cube & `5`-variant `452`-sheet `H5B-2` neural tournament scorecard (`T3-3`, `H7D-2`, `H7D-3`).
- `p4_wave7b_unread_scout_public.json` — Coordinate-free Stage 7B-4 `T7-C (H7A-3)` unread Grand Prize sweep telemetry (`PHerc0125`, `PHerc1545`, `PHerc0358`).
- `p4_13scroll_habitat_profile_public.json` — **NEW** Live anonymous S3 physical, radiometric, and coarse laminar profile across **all `13`** eligible `8–9 µm` Grand Prize scrolls (`4 × 8.640 µm / 116 keV` + `9 × 9.362 µm / 113 keV`).
- `turn7_rtx3080_cuda_verification.json` — Exact RTX 3080 hardware measurements (`33/33` hard gates).
- `turn7_operators.py` & `phase3_3d_scout.py` — Current Turn-7 operators (`H7C-3`, `H7B-4`, `H7A-3`, `H7D-1/2/3`) and S3 scouting / multi-sheet splatting codebase.
- `SCROLL_ANATOMY.md` — Upstream Herculaneum papyrus CT physics reference.

---

## 1. Strategic Mandate & The Core Search-Funnel Problem

Phase 4 Wave 7B proved mathematically and empirically that **our ink detectors and single-lamina physics verifiers already generalize to real Herculaneum ink**:
- `FusionV2-3R` (`fusion_v2_b20_3reader`) holds **`0.8334` zero-shot 3D-AUC** on strictly unseen `PHerc0841`, while `fusion_v2_t33_3reader` achieved **`#1` unseen `PHerc0841` 3D-AP = `0.7198` (`+0.50 pp`)** at `0.8327` AUC (`-0.07 pp` parity).
- **`h7c3_t33_3reader`** set a new zero-leakage record **`452`-sheet `H5B-2` AUROC = `0.6500`** (`+1.65 pp`; `PHerc1447 = 0.6963`), crushed neighbor bleed by **`-37.5%`** (`0.0918`), and cut blank `PHerc0841` background `neg_mean` by **`-53.6%`** (`0.02647`).
- On the real-scroll `8`-window GT/blank-margin benchmark, `H7B-4 SoftFloor` achieved **`ROC-AUC = 1.0000`** with **`14.72×` separation** (`pos_min = 0.01172 > neg_max = 0.00639`).

Yet when we swept three unread Grand Prize ribbons (`PHerc0125`, `PHerc1545`, `PHerc0358`) in Stage 7B-4, brutal visual QA across every 8-panel `1.0 vx` diagnostic zoom (`p3d_bytes_mutated == 0 B`) confirmed **zero verified Greek ink letters**. Every peak hotspot was a structural artifact exposed by our new normal-stack diagnostics — revealing three architectural bottlenecks that **Co-Scientist Round 8** must solve cleanly before our Colab Pro+/Ultra `G4`/`A100`/`H100` and local RTX 3080 scaling sprint:

1. **Bottleneck 1 — Wave-4 Anchor Lock-In (`< 0.1%` Scroll Area) Without an Intact Literary Habitat Scout (`T8-A`):** Waves 5–7B repeatedly re-swept `~22 mm × 4.2 mm` windows near coarse anchors (`4–8` wraps thick) that frequently fell near void-edge creases (`PHerc0125`), compressed wrap contacts (`PHerc1545`), or crumpled delamination (`PHerc0358`). Meanwhile, expanding our S3 scout from `8 -> 13` scrolls revealed three previously un-cataloged **`8.640 µm / 116 keV`** scrolls (`PHerc0268`, `PHerc0800`, `PHerc1218` — sharing the same scan family as inked `PHerc1447`), including huge crisp concentric regions on `PHerc0268` and `PHerc0800` plus round outer rings on `PHerc0191` and `PHerc0813`. We need a fast CT-only **Stage-00 Coarse-to-Fine Intact Literary Habitat Funnel** (`0` ink input) across all 13 scrolls, including heavily oval/crushed scrolls where global center-finding degrades (`eccentricity = 3.5–7.5`).
2. **Bottleneck 2 — `110×` Speed Gap & `90°` Normal-Orientation Bug in Fast Segmentation-Free 3D Scouting (`T8-B`):** Our full 3-reader Stage-I pipeline requires **`55–69 s/cube`** on an RTX 3080 (`~40–50 min` for `32` cubes), restricting area coverage. `H7D-3 DirectVoxelInkStudent3D` runs in **`0.53–0.55 s/cube` (`110×` faster)** — fast enough to sweep **`1,000` cubes in `~9 min`** locally (`< 2 min` on `G4`/`A100`/`H100`) — YET scored **`0.5255` (`1447`) / `0.4491` (`0841`)** because flat `(48, 128, 128)` `crisp_z48` training slabs always align the sheet normal with **`+Z`**, whereas inside real `256^3` scroll cubes wraps have radial normals in the **`(Y, X)` plane (`90°` rotated from `Z`)**! Fixing this turns `H7D-3 v2` into a genuine `<= 0.75 s/cube` wide-area funnel feeding top `5%` hotspots into `H7C-3(T3-3)` zoom verification.
3. **Bottleneck 3 — Cross-Wrap Radial-Bleed False Positives in `H7A-3` & Single-Scroll Contrast Shift in `H7D-2` (`T8-C`):** On `PHerc1545`, scalar `H7B-4` (`blis = 0.0016`, `fold = 0.0447`, `uni = 1.000`) passed, yet Panel 7 revealed a diagonal plume plunging from `nu = +1 vx` to `nu = +8 vx` across the inter-wrap gap, and adjacent wraps `W19`/`W18` mirrored the exact same `1.5–2.0 mm` amorphous blob (`InterWrap = 0.5483`, `0.82 mm` fiber pitch). Separately, `H7D-2` (`690`-param `1×1` ray MLP) boosted `PHerc1447` OOF sheet `H5B-2` by **`+16.18 pp` (`0.6655 -> 0.8273`)** with `0.0` lateral gradient, yet regressed on unseen `PHerc0841` (`0.5943`, `neg_p99 = 0.8085`) because of a `34`-intensity-unit median body shift (`94–128` uint8 across scrolls!).

### 1.1 Non-Negotiable Prize-Compliance, Hardware & Confidentiality Firewalls

All Round-8 algorithms, neural modules, and verification suites MUST respect every invariant below:
1. **Strictly Prize-Legal Assets & Zero-Leakage Training Discipline:**
   - **Disallowed assets (0 bytes):** `DINOVOL v3 9.6 um`, `jeff-sub8`, base `Qualzz20/atlas-mini-h`, any reserved upper-1/3 axial voxel in training/calibration/pseudo-labeling across all 13 GP scrolls, any global segmentation fed into Stage-I ink inference.
   - **Allowed backbones/readers:** `AlexSychovUN/atlas-mini-h-allowed`, frozen `scrollprize/g256_compassrope_qknorm_step_781000` (`DinoVol`, `s16 = 480 ch`, `s8 = 128 ch`, `s4 = 384 ch`), `reader-v3`, `T3-2`, `T3-2b`, and our new `T3-3` (`277,974` params, `ls_floor = [0.025, 0.925]`).
   - **Held-Out Test Scroll:** **`PHerc0841`** (`0` training gradients, `0` pseudo-labels, `0` hyperparameter tuning).
2. **Stage-I vs. Stage-II Firewall & Compute Budgets:**
   - **Stage-I (`T8-B` + 3-reader zoom):** Operates strictly inside independent `<= 2.50 mm` (`256^3`) cubes using at most the Exception-1 coarse slice center (or `0` global center for `T8-B` segmentation-free 3D!). Total Stage-I zoom budget remains **`<= 15.0 s/cube`** on `G4`/`A100`; wide `T8-B` scout target is **`<= 0.75 s/cube` on local RTX 3080 (`10.0 GiB` VRAM, `chunk_size=128`, peak `< 8.5 GiB`)**.
   - **Stage-00 (`T8-A`) & Stage-II (`T8-C` Part 1):** Strictly **CT-only** (`ct_tracking_uses_ink_input = False`) and **100% read-only** on frozen `P_3d` volumes (`p3d_bytes_mutated == 0 B`, SHA-256 verified).
   - **Zero Generative Hallucination:** Zero diffusion/inpainting/alphabet priors; **`H7D-2 v2` MUST retain provable `max_abs_neighbor_grad_overall == 0.0` (`1×1` lateral receptive field)**.
   - **Colab & Local Tier Compatibility:** Self-contained `turn8_operators.py` must run cleanly on both Windows Python `3.12+` (`RTX 3080`, `try: import resource except ImportError: resource = None`) and Ubuntu Linux Python `3.14` (`Colab G4 96 GB / A100 80 GB / H100`, up to `50 CU` budget unlocked for Round-8 training once gated locally at `0 CU`).
3. **Confidentiality:** **ZERO** raw scroll coordinates, pixel origins, center coordinates, angular bounds, or depth bounds in any report, test fixture, JSON, or figure!

---

## 2. Empirical Baseline: Wave-7B Scorecard & Complete 13-Scroll Habitat Profile

### 2.1 Wave-7B Neural Tournament (`32`-Cube & `452`-Sheet `H5B-2`, `0` Upper-1/3 Training Voxels, `0.00 CU`)

| Variant | `1447` 3D-AUC (`AP`) | `1447` Nbr Bleed | Unseen `0841` 3D-AUC (`AP`) | Overall `H5B-2` (`452`) | `1447` `H5B-2` | Unseen `0841` `H5B-2` | `0841` Blank `neg_mean` (`p99`) | Composite (`0841`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fusion_v2_b20_3reader` (Promoted Ctrl)** | **0.7826** (`0.5915`) | `0.1468` | **0.8334** (`0.7148`) | `0.6335` | `0.6655` | **0.6338** | `0.05701` (`0.5146`) | **0.7336** |
| `h7c3_stock_3reader` | `0.7658` (`0.5558`) | `0.1143` | `0.8180` (`0.7004`) | `0.6249` | `0.6579` | `0.6258` | `0.02768` (**0.4214**) | `0.7219` |
| `fusion_v2_t33_3reader` | `0.7575` (`0.5452`) | `0.1563` | `0.8327` (**0.7198**) | `0.5480` | `0.5799` | `0.5396` | `0.05919` (`0.6181`) | `0.6862` |
| **`h7c3_t33_3reader` (Record `H5B-2`)** | `0.7371` (`0.5338`) | **0.0918** | `0.8077` (`0.6887`) | **0.6500** | **0.6963** | `0.6288` | **0.02647** (`0.4468`) | `0.7183` |
| `h7d2_t33_calibrator1d` (`690`p, `0.0` nbr grad) | `0.7106` (`0.4786`) | `0.1081` | `0.7607` (`0.6272`) | `0.7243` | `0.8273` (OOF) | `0.5943` | `0.02346` (`0.8085`) | `0.6775` |
| `h7d3_direct_3d` (`0.53–0.55 s/cube`) | `0.5255` (`0.2401`) | `1.3664` | `0.4491` (`0.2297`) | — | — | — | — | — |
| `h7d3_hybrid_3d` | `0.7339` (`0.5301`) | `0.1458` | `0.8001` (`0.6856`) | — | — | — | — | — |

### 2.2 Wave-7B Unread Grand Prize Sweeps (`256^3 <= 2.50 mm` Crops, `p3d_bytes_mutated = 0 B`)

| Scroll | Crops (`Extent`) | Wraps | `H7B-4` Champ vs Ctrl | `Champ` (`Ctrl`) `p99` | `blis` / `fold` (`FWHM`) | `T7-C` `linePer` (`pitch`) / `InterWrap` | Honest Visual QA Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---|
| **`PHerc0125`** | `32` (`2.397 mm`) | `15` | `0.03534` vs `0.05374` | `0.6015` (`0.7386`) | `0.000` / **`0.134`** (`5.66 vx`) | `0.2466` (`0.68 mm`) / `0.2341` | Crushed vertical crease next to air cavity (`fold > 0.08`) |
| **`PHerc1545`** | `32` (`2.397 mm`) | `25` | `0.10961` vs `0.25538` | `0.6413` (`0.8893`) | `0.002` / `0.045` (`4.09 vx`) | `0.4286` (`0.82 mm`) / `0.5483` | **Radial contact bleed:** normal plume `+1 -> +8 vx`, copied across `W19/W18` |
| **`PHerc0358`** | `32` (`2.397 mm`) | `19` | `0.04256` vs `0.07837` | `0.5209` (`0.6639`) | `0.000` / **`0.094`** (`4.55 vx`) | `0.3993` (`1.02 mm`) / `0.1868` | Severely crumpled delamination folds; scalar `p99 < 0.583` already gated out |

### 2.3 Full 13-Scroll Anonymous S3 Habitat & Radiometric Profile (`p4_13scroll_habitat_profile_public.json`)

Live Level-4 (`16×` downsampled) CT profiling across **all 13** eligible Grand Prize scrolls uncovered two crucial physical facts:
1. **Three Newly Profiled `8.640 µm / 116 keV` Scrolls:** `PHerc0268` (`104.9 mm` cross-section, plump concentric wraps, `fg_fill = 0.425`), `PHerc0800` (`70.0 mm` reserved axial span, clean elliptical wraps, `lam = 0.831`), and `PHerc1218` (`67.0 mm` span, denser core) double our `8.640 µm` scroll targets from `1 -> 4` (matching `PHerc1447`).
2. **`+36%` Median Parenchyma Shift & Extreme Eccentricity Spread:** Across scrolls, `body_p50` spans **`94.0–128.0` uint8** (`otsu_tau = 80.0–105.0`, `body_p99 = 126.0–169.0`), directly explaining why `H7D-2` raw-intensity MLPs suffer cross-scroll shift, while cross-sectional `eccentricity_ratio` spans **`1.66–7.50`** (`PHerc0826 = 7.50`, `PHerc0257 = 4.10`, `PHerc1447 = 3.97`, `PHerc0358 = 3.50`) — where global circular/elliptical center anchors partially clip compressed flattened flanks!

| Scroll | Res (`µm`) / `keV` | Reserved Axial × Width (`mm`) | Eccentricity | FG Fill | `otsu_tau` / `body_p50` / `body_p99` | Void Frac | Mineral (`>=250`) | Center Conf | Top Lam Coh / Rad Align |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0268` | `8.640` / `116` | `42.72 × 104.93` | `1.91` | `0.425` | `103` / `122` / `160` | `0.0043` | `0.00028` | `2.13` | `0.762` / `0.859` |
| `PHerc0800` | `8.640` / `116` | `69.98 × 85.25` | `1.73` | `0.297` | `92` / `105` / `137` | `0.0055` | `0.00000` | `1.88` | `0.831` / `0.917` |
| `PHerc1218` | `8.640` / `116` | `66.95 × 65.60` | `2.30` | `0.243` | `105` / `128` / `169` | `0.0085` | `0.00013` | `1.78` | `0.719` / `0.824` |
| `PHerc1447` | `8.640` / `116` | `69.98 × 72.08` | `3.97` | `0.289` | `92` / `110` / `137` | `0.0048` | `0.00000` | `1.73` | `0.763` / `0.904` |
| `PHerc0125` | `9.362` / `113` | `64.19 × 78.52` | `2.08` | `0.178` | `83` / `103` / `131` | `0.0095` | `0.00000` | `1.81` | `0.714` / `0.870` |
| `PHerc0191` | `9.362` / `113` | `59.22 × 78.52` | `1.69` | `0.274` | `94` / `113` / `145` | `0.0036` | `0.00000` | `1.69` | `0.800` / `0.900` |
| `PHerc0211` | `9.362` / `113` | `60.59 × 74.41` | `2.19` | `0.286` | `95` / `116` / `155` | `0.0037` | `0.00013` | `1.57` | `0.766` / `0.913` |
| `PHerc0257` | `9.362` / `113` | `58.90 × 78.53` | `4.10` | `0.162` | `90` / `120` / `147` | `0.0045` | `0.00000` | `2.08` | `0.587` / `0.802` |
| `PHerc0358` | `9.362` / `113` | `46.01 × 72.86` | `3.50` | `0.286` | `94` / `104` / `145` | `0.0070` | `0.00004` | `1.96` | `0.857` / `0.946` |
| `PHerc0813` | `9.362` / `113` | `53.04 × 74.40` | `2.46` | `0.254` | `90` / `105` / `133` | `0.0051` | `0.00000` | `1.97` | `0.837` / `0.926` |
| `PHerc0826` | `9.362` / `113` | `52.80 × 76.48` | **`7.50`** | `0.139` | **`80` / `94` / `126`** | `0.0070` | `0.00000` | `1.90` | `0.821` / `0.911` |
| `PHerc1203` | `9.362` / `113` | `59.22 × 64.07` | `1.66` | `0.329` | `92` / `109` / `141` | `0.0028` | `0.00000` | `2.45` | `0.843` / `0.922` |
| `PHerc1545` | `9.362` / `113` | `65.41 × 70.27` | `2.64` | `0.162` | `92` / `117` / `146` | `0.0050` | `0.00000` | `1.80` | `0.605` / `0.819` |

---

## 3. Challenge `T8-A`: CT-Only Coarse-to-Fine "Intact Literary Habitat" Scout (`Stage-00`, `H8A-1..3`, `0` Training CU)

### 3.1 Physical & Mathematical Problem Formulation
Replace Wave-4's crude single-slice radial heuristic with a principled **CT-only two-stage laminar readability scout** (`rank_scroll_literary_habitats_coarse_to_fine(...)`, zero ink input, working cleanly with **either** a coarse scroll center OR `center_yx=None` for crushed oval scrolls like `PHerc0826` / `PHerc0257`):
1. **Stage-00 Coarse Plane Sweep (`Level-2` `4×` / `Level-4` `16×`, `< 0.50 s` per `512×512` tile):**
   - Measure local structure-tensor anisotropy (`(lambda_1 - lambda_2)/(lambda_1 + lambda_2 + eps)`), smooth tangent-field curvature (`|d(theta_sheet)/ds|` excluding sharp kinks/folds), regular inter-wrap sheet-to-air periodicity (`d_gap` in `[35, 125] µm`), and hard exclusion masks around external casing, macro-air cavities, and bright mineralized inclusions (`>= 250`).
   - Do NOT rely solely on circular radial alignment relative to the scroll core so flat crushed arms (`eccentricity > 3.5`) score accurately without edge clipping.
2. **Stage-00 Micro-Probe Verification (`Level-0` `128^3`, `< 0.25 s` per probe):**
   - On top Stage-00 candidate windows, verify microscopic papyrus preservation directly at full `8.640 / 9.362 µm` resolution: distinct `3.5–4.8 vx` dense parenchyma laminae separated by dark inter-wrap air troughs (no fused zero-gap contact mass as in `PHerc1545 W19`), orthogonal `recto/verso` cross-hatched fiber weave within intact laminae (vs isotropic crushed slush or sharp fractures as in `PHerc0125`), and axial persistence across the `128`-vx height (`~1.1–1.2 mm`).

### 3.2 Hypothesis Tournament & Hard Acceptance Gates
Compare three operators (`H8A-1` elliptical Gabor radial bandpass `[35, 130] µm`; `H8A-2` center-free 2D/3D structure-tensor coherence + gap-regularity + fold/void veto; `H8A-3` unified two-stage `Level-2 -> Level-0` laminar + cross-hatch weave & axial persistence scorer):
- **`>= 15×` habitat separation** between synthetic/realistic **intact flat multi-wrap weave** vs all five structural defects: `(a)` crumpled high-curvature delamination (`PHerc0358`-type), `(b)` void-edge fracture crease (`PHerc0125`-type), `(c)` fused zero-gap wrap contact (`PHerc1545`-type), `(d)` mineralized cluster, and `(e)` empty/casing region.
- **Exact coordinate-frame invariance & `center_yx=None` support:** `< 0.01` score difference under `90°` `D4` rotations/flips and `>= 10×` separation even when `center_yx=None` on an `ecc = 5.0` flattened scroll.
- **Scale & Latency Budget:** `< 3.0%` drift between `8.640` and `9.362 µm/vx`; **`< 0.50 s` per `512×512` `Level-2` slice** and **`< 0.25 s` per `128^3` `Level-0` probe** on RTX 3080 CUDA.

---

## 4. Challenge `T8-B`: `SO(3)` / Cylindrical-Normal-Invariant `<= 0.75 s/cube` 3D Voxel Ink Scout (`H8B-1..3` / `H7D-3 v2`)

### 4.1 Diagnosing Why `H7D-3` Scored `0.4491` & Defining the `110×` Funnel Goal
Wave-7B established exact latencies: `AtlasMiniH + DinoVol + T3-2/2b/33 + reader-v3 + H7C-3` takes **`55–69 s/cube`** on our RTX 3080 (`~13 s/cube` on A100), whereas `H7D-3 DirectVoxelInkStudent3D` runs in **`0.53–0.55 s/cube`**. However, `H7D-3` collapsed on real `256^3` scroll cubes (`PHerc1447 3D-AUC = 0.5255`, `PHerc0841 3D-AUC = 0.4491`) and drew stark horizontal lines in Panel 4 of every unread scroll zoom.

**Root Cause (Two-Part):**
1. Training used `(48, 128, 128)` flat segments whose sheet normal always points along `+Z`, while `DinoVol` (`g256_compassrope_qknorm_step_781000`) uses directional **3D `CompassRoPE` positional encodings** — so `DinoVol` tokens for `(Y, X)` radially wrapping sheets differ systematically from `+Z` flat sheets, AND the 3D convolutional decoder overfit to predicting thin `Z`-slices!
2. Naively rotating a thin `(48, 128, 128)` slab into `(128, 128, 128)` without filling realistic neighboring papyrus wraps leaves massive artificial empty-air blocks at `z < 0` / `z >= 48`!

### 4.2 Hypothesis Tournament & Hard Acceptance Gates
1. **Physics-Faithful `(128, 128, 128)` Oriented Multi-Wrap Synthesizer (`build_oriented_multiwrap_subvolume`):**
   - Given a `(48, H, W)` `crisp_z48` training slab, extract intact ink-free papyrus sheets & realistic tear/fiber distractors from random crops of the `23`-segment zero-leakage corpus to tile `5–9` concentric curved/undulating companion wraps (`4.5–8.5 vx` wrap spacing) above and below the inked central sheet across a dense `(128, 128, 128)` cube (`<= 0.05` artificial air truncation!), then warp/rotate along arbitrary `(Y, X)`, diagonal `(Y+Z)`, and cylindrical wrap normals (`±30°` pitch, `±15%` contrast jitter) **prior** to running frozen `DinoVol` `extract_teacher_pyramid`!
2. **Tournament (`H8B-1..3`, `DirectVoxelInkStudent3Dv2`, `< 4.0M` Params):**
   - **`H8B-1` (`SO(3)` Cube-Aug Baseline):** Existing `DirectVoxelInkStudent3D` trained purely with the new `(128, 128, 128)` cylindrical multi-wrap synthesizer + axis-permutation `D4/O_h` equivariant test-time or single-pass decoding.
   - **`H8B-2` (Structure-Tensor Normal-Sign-Invariant `±n_hat` Head):** Computes a fast multi-scale CT structure-tensor local normal frame `n_hat(z, y, x)` (`[s1, s2]` scales, bilinearly symmetric under `n_hat <-> -n_hat` via even quadratic moments `n_i n_j` and absolute directional CT normal derivatives `|n_hat · grad(CT)|`, `d^2 CT / dn^2`) and modulates frozen `DinoVol` `s16 + s8` features via gated normal-frame FiLM + isotropic 3D depthwise-separable refinement.
   - **`H8B-3` (Hybrid Normal-Steered `DirectVoxelInkStudent3Dv2` + 3D Normal-Profile Anti-Bleed Supervision):** Adds an auxiliary lightweight `3`-direction (`X, Y, Z`) symmetric normal-gradient ink localization objective (`+1` on the inked recto epidermis, `0` cleanly across `±4–9 vx` adjacent companion wraps and fracture rims) inside `HardNegativePhysicsInkLoss3D`.
- **Hard CUDA Gates (`RTX 3080`, `256^3` chunked `128^3`, `fp32/bf16/fp16` finite):**
  - Trainable params **`< 4.0M`**; `256^3` inference latency **`<= 0.75 s/cube`** on RTX 3080 (`peak VRAM < 8.5 GiB` via `chunk_size=128`).
  - **Orientation-Gap Gate:** Given the identical synthetic multi-wrap ink phantom evaluated under four sheet-normal orientations (`+Z`, `+Y`, `+X`, and `45°` oblique cylindrical), the winning design MUST prove **near-zero orientation collapse (`max_gap_AUC < 0.03`, `min_oriented_AUC >= 0.90` on clean phantom; vs severe gap under `+Z`-only baseline)**, targeting **`>= 0.78` unseen `PHerc0841` 3D-AUC** after Colab training!

---

## 5. Challenge `T8-C`: Multi-Wrap Cross-Correlation Bleed Veto (`H8C-1..2` / `H7B-5` + `H7A-4`) & Contrast-Anchored `1×1` Ray Calibrator (`H8C-3` / `H7D-2 v2`)

### 5.1 Part 1 — Separating Real Multi-Wrap Prose from `PHerc1545`-Style Radial Contact Bleed (`H7B-5` & `H7A-4`, `0` Training CU)
In Wave 7B, `PHerc1545 W19` cleared `H7B-4` scalar penalties (`blis = 0.0016`, `fold = 0.0447`, `uni = 1.000`) and scored `H7A-3 InterWrap = 0.5483`, yet Panel 7 & the contact sheet revealed an amorphous density anomaly bleeding from `nu = +1 -> +8 vx` radially into adjacent `W18` (`0.82 mm` pitch).

**Design `score_interwrap_decorrelated_prose(...)` (`p3d_bytes_mutated == 0 B`, `ct_tracking_uses_ink_input = False`, `< 1.0 s` per multi-wrap ribbon):**
1. **Pixel-Level Cross-Wrap Radial Bleed Veto (`NCC_2D` + Off-Midplane Plunge):**
   - Measure zero/small-lag normalized 2D cross-correlation **`NCC_2D(P_m, P_{m±1})`** between adjacent concentric wraps' bilateral maps over local sliding windows (aligned tangentially by `theta`) AND fraction of `P_3d` energy residing in the inter-wrap bridge `|nu| ∈ [4.5, 8.0] vx`: **high 2D stroke-map correlation across adjacent wraps proves radial CT bleed or structural defect contact** (ink strokes on different layers of rolled papyrus NEVER align pixel-for-pixel across wraps!).
2. **Decorrelated Column-Envelope Reward (`[2.2, 5.5] mm` Line Pitch):**
   - Conversely, genuine multi-wrap Greek prose (`σελίδες`) has **low `NCC_2D(P_m, P_{m±1})` (`< 0.15`)** while sharing significant `1D` axial **line-pitch spectral power specifically in `[2.2, 5.5] mm`** (penalizing dense `[0.6, 1.3] mm` papyrus fiber-strip harmonics like `0.82 mm` on `PHerc1545`!).
- **Hard Gates (`T8-C Part 1`):** `>= 20×` score suppression on **`D9_interwrap_radial_bleed_and_fiber_pitch`** (`PHerc1545 W19/W18` digital twin) vs **`true_multiwrap_decorrelated_greek_prose`** (`3.5 mm` line pitch, decorrelated glyphs per wrap), while preserving **`>= 85×`** margin over synthetic `D1–D8` and **`p3d_bytes_mutated == 0 B`**.

### 5.2 Part 2 — Contrast-Anchored Cross-Scroll Non-Generative `1×1` Normal-Ray Calibrator (`H8C-3` / `H7D-2 v2`)
Upgrade `NormalRayNonGenerativeCalibrator1D` (`< 4,000` params, `<= 15.0 ms` per `384×384` `K=40` cube on RTX 3080, **exact `max_abs_neighbor_grad_overall == 0.0`**) so the `+16.18 pp` `PHerc1447` `H5B-2` lift transfers cleanly across all `13` scrolls despite the empirically observed `94 -> 128` uint8 median parenchyma shift:
1. Replace raw slice intensities `CT(nu)` with **local-ray dimensionless contrast ratios** anchored to each scroll's global `[tau_otsu, mu_global, sigma_global]` AND the pixel's own `17`-slice normal profile `[CT_med_ray, CT_p90_ray - CT_p10_ray, CT(delta_mid) - min_air_gap]` plus bounded log-odds reader agreement/margin features.
2. **Hard Gates (`T8-C Part 2`):**
   - `trainable_params < 4,000`; RTX 3080 CUDA `cube_latency_ms <= 15.0 ms` (`fp32/bf16/fp16` finite).
   - **Exact Zero Lateral Receptive Field Proof:** `max_abs_neighbor_grad_overall == 0.0` (while `center_pixel_grad_norm > 0.1`).
   - **Affine Contrast/keV Stress Test:** Under simulated `±35%` CT contrast gain & `±20` uint8 pedestal shift matching `PHerc0826` (`body_p50 = 94`) vs `PHerc1218` (`body_p50 = 128`), calibrated output shift **`max |p_shifted - p_base| <= 0.02`** across ink & blank rays!

---

## 6. Required Deliverables (Save in `Round 8 Co-scientist/Return/`)

1. **`turn8_operators.py`:** Self-contained Windows + Linux Python `3.12+/3.14` module (with `try: import resource except ImportError: resource = None`), implementing all winning `T8-A` (`rank_scroll_literary_habitats_coarse_to_fine`, `H8A-1..3`), `T8-B` (`build_oriented_multiwrap_subvolume`, `DirectVoxelInkStudent3Dv2`, `HardNegativePhysicsInkLoss3D`, `H8B-1..3`), and `T8-C` (`score_interwrap_decorrelated_prose` `H7B-5`/`H7A-4`, `NormalRayNonGenerativeCalibrator1Dv2` `H7D-2 v2`) classes/functions, plus built-in `--benchmark-cuda --save-json` CLI passing 100% of hard gates on CUDA.
2. **`TURN8_TOURNAMENT_REPORT.md`:** Mathematical derivations, `H8A/H8B/H8C` tournament tables, integration guide for `phase3_3d_scout.py`, `run_phase4_wave7b_unread_scout.py` & Colab training scripts (`<= 50 CU`), and concrete ranking of candidate `8.640` vs `9.362 µm` scrolls for Wave-8 wide-area discovery.
3. **`turn8_operator_diagnostics.png`** and **`turn8_operator_diagnostics.svg`**.
