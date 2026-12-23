# Co-Scientist Turn-9A Research Tournament Brief: Multi-Band Axial Coverage (`T9-A`), Glyph-Stroke vs. Isotropic-Blob & Void-Rim Morphology Veto (`T9-B`), Post-Wave-8 Neural Discipline (`T9-C`) & Scroll-Local Empirical-Null / EVT Significance (`T9-D`)

**Project:** Vesuvius Challenge — Herculaneum Micro-CT 3D Ink Detection Sprint (`\$150K` January 10, 2027), Monthly Progress Prizes (`\$20K` / mo), and First Letters / `PHerc. Paris. 4` Title (`\$50K` June 25, 2027)  
**Companion Brief:** `CO_SCIENTIST_TURN9B_BRIEF.md` (`T9-E` `Jan 10` 3D Ink Sprint `D4` TTA / localization + `T9-F` phase-contrast dipole-fringe physics & `8.640 ↔ 9.362 µm` transfer) — keep **9A** focused strictly on the core discovery, coverage, morphology-veto, and calibration pipeline!  
**Date:** December 19, 2026  
**Workspace Provenance:** Outer commit `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Wave-8 `32`-cube neural tournament, Wave-9 final 5-scroll sweep completing **`12/12` unread eligible Grand Prize scrolls**, `22/22` pytest, `29/29` Turn-8 CUDA gates) | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`)  
**Compute Envelope:** Local `NVIDIA GeForce RTX 3080` (`10.0 GiB` VRAM, Windows Python `3.12`) + Google Colab Pro+/Ultra `G4` Blackwell (`95.0 GiB` VRAM, Linux Python `3.14`), **`1,933.25 CU` remaining**, `0` active sessions.  
**Attached Context Files Recommended for `Round 9 Co-scientist`:**
- `HANDOFF_PROMPT_TURN9.md` — Workbench launcher prompt summarizing required `Round 9 Co-scientist/Return/` deliverables.
- `reports/phase4_wave9/SUMMARY.md` & `p4_wave9_summary_diagnostics.png` — Complete Wave-9 report and **12/12 Grand Prize scroll master matrix** + 6-panel coordinate-free plot.
- `reports/phase4_wave9/p4_wave9_5scroll_sweep_public.json` — Wave-9 `5`-scroll telemetry (`PHerc0211`, `PHerc0257`, `PHerc0813`, `PHerc0826`, `PHerc1218`).
- `reports/phase4_wave8/SUMMARY.md`, `p4_wave8_neural_tournament_summary.json` & `p4_wave8_discovery_funnel_public.json` — Wave-8 `32`-cube scorecard & `4`-scroll funnel telemetry (`PHerc0268`, `PHerc0800`, `PHerc1203`, `PHerc0191`).
- `reports/phase4_wave7b/p4_wave7b_unread_scout_public.json` & `reports/phase4_wave7b/p4_13scroll_habitat_profile_public.json` *(if attached)* — Wave-7B telemetry (`PHerc0125`, `PHerc1545`, `PHerc0358`) and 13-scroll physical/radiometric profile.
- `src/vesuvius_lab/turn8_operators.py` & `scripts/run_phase4_wave9_5scroll_sweep.py` — Current Stage-00 `[PROBE-WATCHDOG]`, `H8C-2` `score_interwrap_decorrelated_prose(...)`, and Wave-9 runner.
- `external/villa/SCROLL_ANATOMY.md` — Upstream Herculaneum papyrus CT physics reference (consulted directly below).

---

## 1. Strategic Context & What Changed Since Round 8

Round 8 solved **Stage-00 real-CT probe firing** and settled two major neural hypotheses cleanly on `G4` Blackwell:
1. **`Stage-00` `[PROBE-WATCHDOG]` is now battle-proven across real CT:** All **`9/9` Wave-8+9 unread scrolls passed on Pass 1 (`213/270 = 78.9%` micro-probes fired, `0` Pass-2 fallbacks)** — `100/120` (`83.3%`) in Wave 8 and `113/150` (`75.3%`) in Wave 9 — completing **`12/12` unread eligible Grand Prize scroll coverage** (`PHerc1447` is the 13th catalog scroll = labeled benchmark).
2. **`fusion_v2_b20_3reader` remains the undefeated champion on unseen `PHerc0841`:** `3D-AUC = 0.8326`, `AP = 0.7149`, `PHerc1447` `3D-AUC = 0.7819` / `AP = 0.5908`, neg-sheet `p99 = 0.5220`, adaptive air spill `0.0089`.
3. **Both Wave-8 new neural variants failed hard validation and are retired:**
   - **`H8B-3` (`SO(3)` Direct 3D):** Rotating CT volumes *before* frozen `DinoVol` (`CompassRoPE`) fed non-axial wraps into a canonically oriented backbone, collapsing unseen `PHerc0841` `3D-AUC` to **`0.3837`** (`nbr_bleed = 0.8036` on `PHerc1447`).
   - **`H8C-3` (`Calibrator1Dv2`):** Raw-CT-conditioned `1×1` ray calibration preserved `max_abs_neighbor_grad_overall = 0.0` and affine invariance (`<= 2e-6`), yet amplified blank-sheet background noise (`PHerc0841` neg-sheet `p99 = 0.8304` vs `0.5220`, dropping `3D-AUC` by **`-0.0840`** to `0.7486`).
4. **Honest `12/12` visual QA verdict: `0/12` confirmed Greek letters on our initial single-band sweeps.** That negative result is **scientifically diagnostic**, not mysterious — it exposed **two primary bottlenecks** that limit discovery probability far more than adding another `0.01 AUC` on `PHerc0841`:
   - **Coverage Bottleneck (`T9-A`):** Every single one of the `12` unread scrolls was swept on **only one narrow `4.19–5.99 mm` axial ribbon** (~`5–8%` of eligible scroll height below the reserved upper-1/3 floor!). Meanwhile, `30–40%` of tangential ribbon area on crumpled/delaminated scrolls (`PHerc0211`, `PHerc0257`, `PHerc0826`, `PHerc1218`) was dark missing-material voids, spending GPU cycles on empty space.
   - **Morphology False-Positive Bottleneck (`T9-B`):** `H8C-2` (`NCC_2D` + `bridge_frac`) **worked exactly as intended on cross-wrap echoes** — crushing `PHerc0211` (`NCC = 0.6118 -> 0.00006`), `PHerc1218` (`0.4803 -> 0.00093`), `PHerc0800` (`0.4215 -> 0.00144`), `PHerc1203` (`0.3369 -> 0.00803`), and `PHerc0826` (`0.3235 -> 0.00113`). **Yet two isolated single-wrap non-echo artifacts bypassed `NCC_2D` + `bridge_frac` completely**, becoming the **#1 and #2 highest `H8C-2` scores across all `9` Wave-8+9 scrolls**: `PHerc0191` (`W5/W6`, `H8C-2 = 0.14565 / 0.07828`) and **`PHerc0813 W2` (`H8C-2 = 0.12229`, `NCC = 0.1496`, `br = 0.0172`, `Champ p99 = 0.7303`)** — an isolated **`~1.0 mm` bright circular/amorphous inclusion** right above a horizontal tear/crack lip!

### 1.1 Non-Negotiable Prize-Compliance, Hardware & Confidentiality Firewalls

1. **Strictly Prize-Legal Assets & Zero-Leakage Discipline:**
   - **Disallowed (0 bytes):** `DINOVOL v3 9.6 um`, `jeff-sub8`, base `Qualzz20/atlas-mini-h`, any reserved upper-1/3 axial voxel of the 13 Grand Prize scrolls in training/calibration/pseudo-labeling, and any global segmentation fed into Stage-I ink inference.
   - **Allowed backbones/readers:** `AlexSychovUN/atlas-mini-h-allowed`, frozen `scrollprize/g256_compassrope_qknorm_step_781000` (`DinoVol`), `reader-v3`, `T3-2`, `T3-2b`, `T3-3`.
   - **Held-Out Test Scroll:** **`PHerc0841`** (`0` training gradients, `0` pseudo-labels, `0` hyperparameter tuning).
2. **Stage-I vs. Stage-II Firewall & Compute Budgets:**
   - **Stage-I:** Independent `<= 2.50 mm` (`256^3`) crops only; zero segmentation input; target `<= 15.0 s/cube` on `G4`/`A100` (ideally **much faster** screening via `T9-A`!).
   - **Stage-00 & Stage-II (`T9-A` planner/void-gate, `T9-B` morphology veto):** Strictly **CT-only** (`ct_tracking_uses_ink_input = False`), **100% read-only** on frozen `P_3d` volumes (`p3d_bytes_mutated == 0 B`, SHA-256 verified), **zero generative hallucination / zero alphabet templates**!
   - **Cross-Platform Portability:** Self-contained `turn9_operators.py` must run cleanly on Windows Python `3.12+` (`RTX 3080`, `10.0 GiB`, `try: import resource except ImportError: resource = None`) and Ubuntu Linux Python `3.14` (`Colab G4` `95 GiB` Blackwell).
3. **Disclosure & Confidentiality:** Hold GitHub pushes and public HF mirrors until **January 1, 2027**; keep all First Letters candidate findings strictly private; **ZERO** raw scroll coordinates, pixel origins, center coordinates, angular bounds, or depth bounds in any report, test fixture, JSON, or figure!

---

## 2. Verified Empirical Foundation (`12/12` Scrolls + Wave-8 `32`-Cube Scorecard)

### 2.1 Wave-8 `32`-Cube Zero-Leakage Neural Scorecard (`p4_wave8_neural_tournament_summary.json`)

| Variant | `PHerc1447` 3D-AUC | `PHerc1447` AP | Unseen `PHerc0841` 3D-AUC | Unseen `PHerc0841` AP | `PHerc0841` Sheet `H5B-2` | `PHerc0841` Neg-Sheet `p99` | `PHerc0841` Adap. Air Spill | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`fusion_v2_b20_3reader`** | **`0.7819`** | **`0.5908`** | **`0.8326`** | **`0.7149`** | **`0.6288`** | `0.5220` | `0.0089` | **Promoted Champ** |
| `h7c3_t33_3reader` | `0.7364` | `0.5337` | `0.8078` | `0.6896` | `0.6212` | **`0.4493`** | **`0.0078`** | Active Comparator |
| `h8c3_t33_calibrator1d_v2` | `0.6836` | `0.4249` | `0.7486` | `0.5864` | `0.5758` | `0.8304` | `0.0102` | Retired (noise amp) |
| `h8b3_hybrid_3d` | `0.6791` | `0.4204` | `0.7429` | `0.5857` | — | — | `0.0103` | Retired |
| `h8b3_so3_direct_3d` | `0.4245` | `0.1936` | `0.3837` | `0.1893` | — | — | `0.1949` | Retired (orientation) |

*Marginal latency measured on `G4` Blackwell:* `T3-3` adapter = `0.558–0.752 s/cube`; `H8B-3` = `1.102–1.105 s/cube`. Full Wave-9 `42`-cube dual-model scroll sweep = `10.82–22.60 min` (`~3.71 CU/scroll`, `18.55 CU` for `5` scrolls).

### 2.2 Complete `12/12` Unread Grand Prize Scroll Matrix (Single `4.2–6.0 mm` Axial Band Each)

| Wave | Scroll | Res (µm) | Reserved Axial Span (mm)* | Arc × Axial Swept (mm) | Pass-1 Fired | Med Planarity | Top Wrap (`Champ`) | Zoom p99 | H8C-2 Prose | NCC_2D | Bridge Frac | Visual QA Verdict |
| :---: |---|---:|---:|:---:|---:|---:|---|---:|---:|---:|---:|---|
| 7B | `PHerc0125` | `9.362` | `64.19` | `21.41 × 4.19` | n/a | n/a | `W14` (`H7C-3`) | `0.6015` | n/a | n/a | n/a | 0 letters (vertical crease) |
| 7B | `PHerc0358` | `9.362` | `46.01` | `21.21 × 4.19` | n/a | n/a | `W0` (`H7C-3`) | `0.5209` | n/a | n/a | n/a | 0 letters (crumpled delam) |
| 7B | `PHerc1545` | `9.362` | `65.41` | `21.75 × 4.19` | n/a | n/a | `W19` (`H7C-3`) | `0.6413` | n/a | n/a | n/a | 0 letters (contact bleed) |
| 8 | `PHerc0268` | `8.640` | `42.72` | `37.46 × 5.53` | `25/30` | `0.6801` | `W11` (`H8C-3`) | `0.5875` | `0.07238` | `0.2261` | `0.0620` | 0 letters (crack/fissure) |
| 8 | `PHerc0800` | `8.640` | `69.98` | `37.07 × 5.53` | `23/30` | `0.7555` | `W0` (`H8C-3`) | `0.7340` | `0.00144` | `0.4215` | `0.0315` | 0 letters (fold echo) |
| 8 | `PHerc1203` | `9.362` | `59.22` | `36.15 × 5.99` | `24/30` | `0.7535` | `W13` (`H8C-3`) | `0.7060` | `0.00803` | `0.3369` | `0.0348` | 0 letters (tear/seam echo) |
| 8 | `PHerc0191` | `9.362` | `59.22` | `37.52 × 5.99` | `28/30` | `0.7754` | `W5` (`H8C-3`) | `0.6466` | **`0.14565`** | `0.2292` | `0.0779` | 0 letters (strip / `W6` blotch) |
| 9 | `PHerc0211` | `9.362` | `60.59` | `37.12 × 5.99` | `25/30` | `0.7073` | `W11` (`FusionV2`) | `0.5891` | `0.00006` | `0.6118` | `0.0820` | 0 letters (strip edges) |
| 9 | `PHerc0257` | `9.362` | `58.90` | `34.96 × 5.99` | `22/30` | `0.6514` | `W1` (`FusionV2`) | `0.5697` | `0.03438` | `0.2082` | `0.0686` | 0 letters (shear cracks) |
| 9 | `PHerc0813` | `9.362` | `53.04` | `37.51 × 5.99` | `26/30` | **`0.7865`** | `W2` (`FusionV2`) | **`0.7303`** | **`0.12229`** | **`0.1496`** | **`0.0172`** | 0 letters (`~1 mm` edge blob) |
| 9 | `PHerc0826` | `9.362` | `52.80` | `30.54 × 5.99` | `24/30` | `0.7283` | `W0` (`FusionV2`) | `0.5968` | `0.00113` | `0.3235` | `0.0957` | 0 letters (tear rim echo) |
| 9 | `PHerc1218` | `8.640` | `66.95` | `35.73 × 5.53` | `16/30` | `0.6236` | `W18` (`FusionV2`) | `0.4934` | `0.00093` | `0.4803` | `0.0722` | 0 letters (fold echo) |

*\*Reserved axial span = eligible lower-2/3 axial length below the reserved upper-1/3 floor (from `p4_13scroll_habitat_profile_public.json`). Every scroll above had **only `6.0–12.9%` of its eligible axial height** sampled on one ribbon — and only a ~`31–38 mm` tangential arc.*

### 2.3 Relevant `SCROLL_ANATOMY.md` Physics Constraints Grounding Turn 9
- **Foreign material & debris (lines 245–247):** Mineral grains or unrelated debris embedded in papyrus or lodged between windings produce sharp, localized high-Z anomalies that are *not* ink or papyrus — matching the `~1.0 mm` isolated inclusion on `PHerc0813 W2`.
- **Phase-contrast halos / fringes & blur (lines 284–293):** X-ray phase interference produces bright/dark fringes right along sharp air/tear discontinuities — explaining why crack/fissure/tear rims on `PHerc0268 W11`, `PHerc0826 W0`, `PHerc1203 W13`, and `PHerc0211 W11` trigger peak ink probabilities.
- **Missing material & fractures (lines 224–244):** Interrupted sheets leave wide void bands (`30–40%` of tangential ribbons in `PHerc0211`/`0257`/`0826`/`1218`), wasting GPU FLOPs unless masked before 3D inference.
- **Non-diagnostic cues (lines 334–363):** Ink may appear as raised texture, crackle, or subtle contrast change — with *no universal CT intensity* — so any morphology or void-rim veto must **never** hard-threshold raw CT intensity or demand uniform stroke density.

---

## 3. Challenge `T9-A`: Multi-Band Axial Coverage Planner & CT-Only Void-Skip Screening (`5–10×` More `cm² / CU`)

### 3.1 Problem Formulation
To push realistic First Letters hit probability across our `1,933.25 CU` reserve **before June 25, 2027** (and produce a killer **January 2027 Progress Prize** open-source coverage/screening toolkit), we need to scale from `1` axial band (`~2.0 cm²/scroll` × `~6–20` wraps) to **`5–10×` more intact sheet area per CU** without relaxing compliance (`<= 2.50 mm` crops, reserved upper-1/3 floor, `0` segmentation input, `0 B` `p3d` mutation).

### 3.2 Design Questions for Co-Scientist (`H9A-1..3`)
1. **Multi-Band Axial Scheduler (`plan_multiband_axial_sweeps(...)`):** How should we allocate non-overlapping `~6–10 mm` axial bands and multiple tangential arcs across the **entire eligible lower-2/3 axial span** of each scroll (starting with our top-4 flat-sheet shortlist: **`PHerc0813`** `plan=0.7865`, **`PHerc0191`** `plan=0.7754`, **`PHerc0800`** `plan=0.7555`, **`PHerc1203`** `plan=0.7535`, plus `8.640 µm` `PHerc0268` and `65.4 mm`-long `PHerc1545`)? Specifically:
   - Include **adaptive band spacing** guided by Stage-00 `[PROBE-WATCHDOG]` `Level-2`/`Level-4` intactness & delamination-free cross-sections (so we skip pulverized/crushed axial bands rather than wasting `G4` minutes on them!).
   - Account for Greek literary column geometry (**typical column heights `~40–100+ mm`, line spacing `~2–4 mm`, margins/intercolumnia `~10–20 mm`**): what minimum **axial × tangential tile stride** guarantees high probability of intersecting **at least `2–3` text lines** of a surviving prose column while avoiding redundant overlap?
2. **CT-Only Cube Validity / Delamination-Void Gate (`gate_cube_for_ink_inference(...)`):** Right now, `30–40%` of cubes inside a fixed `38 mm` ribbon arc on cracked/delaminated scrolls (`PHerc0211`, `PHerc0257`, `PHerc0826`, `PHerc1218`) land on huge air gaps or crushed noise. Formulate a fast (`< 5 ms/cube` CPU/GPU) **CT-only pre-inference skip gate** using parenchyma-fraction, intact-sheet continuity, and surface-area density that skips `< 15–20%` intact-papyrus cubes (strictly honoring `SCROLL_ANATOMY.md` so faint/delaminated *writable* sheets are never dropped!). Quantify expected `%` cube savings and false-skip rate on labeled `PHerc1447` + `PHerc0841`!
3. **Fast Two-Tier `FusionV2` Screening Without `SO(3)` Rotation Failure:** Since rotating CT before `CompassRoPE` collapsed `PHerc0841` (`0.3837`), design a **canonical-orientation-preserving Tier-1 screening configuration** — e.g., single-reader (`T3-3` or `reader-v3` alone), half-overlap / strided `256^3` tiling, or `z`-subsampling inside `FusionV2-b20` — that preserves **`>= 0.78–0.80` unseen `PHerc0841` `3D-AUC`** and high **top-`20%` recall (`>= 0.90` on inked cubes)** while running **`3–5×` faster per `cm²`**, escalating only flagged hotspots into full dual-model (`FusionV2-b20` + `H7C-3`) `1.0 vx` verification! Also evaluate whether skipping `H7C-3` during Tier-1 screening (running it only on top-`K` zoomed wraps) saves ~`40%` wall time cleanly.

---

## 4. Challenge `T9-B`: Morphology-Aware Glyph-Stroke vs. Isotropic-Blob & Void-Rim Veto (`score_interwrap_decorrelated_prose_v2`)

### 4.1 The Exact Empirical Failure Mode to Eliminate
Across all `9` Wave-8+9 scrolls, `H8C-2` (`NCC_2D` + `bridge_frac`) cleanly vetoed cross-wrap echoes (`NCC >= 0.32 -> H8C-2 <= 0.008`). **It failed specifically on two single-wrap non-echo anomalies:**
1. **`PHerc0813 W2` (`H8C-2 = 0.12229`, `NCC = 0.1496`, `br = 0.0172`, `Champ p99 = 0.7303`):** A **single bright `~1.0 mm` circular/amorphous inclusion** located immediately at the top crop edge above a horizontal tear/crack lip (`SCROLL_ANATOMY.md` foreign debris + phase-halo boundary!).
2. **`PHerc0191 W5/W6` (`H8C-2 = 0.14565 / 0.07828`, `NCC = 0.2292 / 0.179`):** Detached diagonal kollesis patch and single-wrap diffuse density blotch lacking character-stroke structure.
3. **Boundary-adjacent crack/fissure rims** (`PHerc0268 W11`, `PHerc0826 W0`, `PHerc1203 W13`, `PHerc0211 W11`): Linear high-gradient edges hugging black tears or vertical splits.

### 4.2 Design Questions for Co-Scientist (`H9B-1..3`)
Author a **strictly non-generative, zero-template** (`0` alphabet priors!), **read-only (`p3d_bytes_mutated == 0 B`)** Stage-II prose ranker **`score_interwrap_decorrelated_prose_v2(...)`** combining `H8C-2`'s proven `NCC_2D` + `bridge_frac` with **three physical morphology operators** (operating on the unwrapped `1.0 vx` probability map `P_2d(u, z)` plus co-registered local `CT_2d(u, z)` surface slice & tear mask):
1. **Stroke-Width vs. Isotropic-Blob & 1D-Fissure Decomposition (Hessian / Frangi / Local Thickness / Euler-Junction Proxy):**
   - Herculaneum literary Greek strokes exhibit **`~0.06–0.20 mm` stroke thickness (`~7–22 vx` at `9 µm`)**, **open curved/looped junctions** (distinct from a single `~1.0 mm` compact filled blob with low perimeter²/area ratio, AND distinct from a single straight `> 3 mm` unbranched tear line!).
   - Derive a closed-form, scale-invariant (`µm`-parameterized across `8.640` and `9.362 µm`!) **stroke-anisotropy + compactness + multi-orientation variance penalty** that **crushes** `~1.0 mm` isotropic blobs (`PHerc0813 W2`) and long straight fissures (`PHerc0826 W0`, `PHerc0268 W11`) while **retaining** real Herculaneum Greek ink (`PHerc1447` GT & unseen `PHerc0841` — including fragmented/crackle strokes!).
2. **Soft CT Tear-Rim & Phase-Halo Proximity Attenuation:**
   - Given the local `CT_2d` surface slice and delamination/void mask, construct a **smooth signed-distance attenuation weight** near steep air/missing-material boundaries (`|d_edge|` in `µm`, scaled by X-ray blur/phase fringe width ~`30–80 µm`).
   - Crucial safety guard: ensure **zero hard clipping** on interior intact-sheet ink pixels and handle `PHerc1447`/`PHerc0841` crackle/micro-voids gracefully (e.g., attenuate *only* boundaries adjacent to voids larger than `A_min`, not `1–3 vx` papyrus pores!).
3. **Multi-Character Population & Soft Horizontal-Line Coherence (`No Template Matching`):**
   - Distinguish **1 isolated anomaly** (even if sharp and single-wrap!) from a **population of `>= K` spatially separated (`~0.3–1.2 mm` pitch), similarly scaled stroke-bearing components** distributed across a `>= 2–3 mm` patch.
   - Include a **crop-edge / truncation discount** so a single bright half-blob sitting on the top/bottom crop border (exact `PHerc0813 W2` geometry!) cannot dominate a full wrap's rank!
4. **Hard Regression Note on Wave-9 Diagnostics:** Also specify clean **schema assertions** for ribbon contact-sheet rendering (fixing Wave-9's minor cosmetic `"WAVE-8"` header reuse and the `PHerc0826` `W1–W3` flat-zero comparator axial Z-curve plot quirk so every displayed wrap curve strictly matches its tensor's nonzero norm).

---

## 5. Challenge `T9-C`: Post-Wave-8 Neural / Ensemble Discipline — Retrain or Hold?

Give an **honest, evidence-based engineering recommendation** (do NOT force retraining if ROI is negative!):
- Given that **`H8B-3` (`0.3837`)** and **`H8C-3` (`0.7486`)** both regressed sharply against **`fusion_v2_b20_3reader` (`0.8326` `3D-AUC`, `0.7149` `AP`)** and **`h7c3_t33_3reader` (`0.8078`, `neg_sheet_p99 = 0.4493`)**:
  1. **Should we spend `20–40 CU` on ANY new neural training before executing a `T9-A + T9-B` multi-band sweep?**
  2. If **YES** (or as a narrow follow-on track), evaluate strictly canonical-orientation options only:
     - **(a) Zero-retrain rank/log-odds fusion** of `fusion_v2_b20_3reader` + `h7c3_t33_3reader` (leveraging `H7C-3`'s lower blank-sheet `neg_p99 = 0.4493` vs `0.5220`!) — testable in **minutes at `0 CU`** on our `32`-cube benchmark!
     - **(b) Cross-scroll air/parenchyma quantile normalization** (`p5–p95` inside intact body, NOT raw `uint8`!) applied strictly as a pre-calibrated adapter input (fixing `H8C-3`'s `34`-intensity-unit `body_p50` noise blowup!).
     - **(c) Hard-negative ink-free blob / tear-lip fine-tuning** of the lightweight `T3-3` head (`277k` params, `< 15 min` on `G4`) mined strictly from non-upper-1/3, non-`PHerc0841` labeled negative segments — explicitly guarding against hurting `PHerc0841` recall.
  3. Define **exact promotion / kill gates** (`PHerc0841` `3D-AUC >= 0.835` AND `AP >= 0.720` AND `neg_sheet_p99 <= 0.45`, OR `>= 3×` speedup at `<= 0.02 AUC` loss for Tier-1 screening!).

---

## 6. Challenge `T9-D`: Scroll-Local Empirical-Null / EVT Significance (`FDR q-value`) Calibration

### 6.1 The Exact Empirical Problem
Raw `p99` hit **`0.4934–0.7340`** across *every* Wave-8+9 unread scroll even with **`0/9` confirmed Greek letters** (`PHerc0813 W2 = 0.7303`, `PHerc0800 W0 = 0.7340`, `PHerc1203 W13 = 0.7060`, `PHerc0191 W5 = 0.6466`), because `8.640 µm / 116 keV` and `9.362 µm / 113 keV` scans exhibit markedly different parenchyma baselines (`body_p50 = 94–128` uint8), fiber contrast, and phase-halo noise floors. Comparing raw `p99` or heuristic `H8C-2` scalars across scrolls conflates scan energy/noise with real writing!

### 6.2 Design Questions for Co-Scientist (`H9D-1..2`)
1. **CT-Only Stratified Empirical Null (`fit_scroll_empirical_null(...)`):** Using strictly **unsupervised lower-2/3 CT strata** from each individual scroll (zero ink labels, zero reserved upper-1/3 voxels, `0` `PHerc0841` tuning), sample the background response distribution of `FusionV2-b20` and `H7C-3` across three explicit nuisance classes: (i) flat blank-interior papyrus weave, (ii) tear/void-adjacent rims, and (iii) high-curvature fold crests. Compare **non-parametric rank/tail exceedance** vs. **Extreme Value Theory (`Gumbel / GEV / Peaks-Over-Threshold GPD`)** tail modeling so rare extreme scores are calibrated accurately with modest sample counts (`n ~ 50–200` stratified patches/scroll).
2. **Spatial Cluster Significance & Benjamini-Hochberg FDR (`score_cluster_fdr_qvalues(...)`):** Convert per-pixel/per-component morphology-weighted `T9-B` scores into **scan-energy-invariant `p`-values and Benjamini-Hochberg `q`-values (`FDR < 1e-4` flag threshold)** at the connected-cluster / wrap level — accounting for spatial autocorrelation (`effective N_eff` via local correlation length, *not* naive pixel count!) so a single `~1.0 mm` bright edge inclusion cannot produce a fake `p = 10^-20` from correlated pixels!
3. **Cross-Scroll Verification Protocol:** Verify on labeled `PHerc1447` (`GT` vs blank margin) and strictly unseen `PHerc0841` (`0` tuning!) plus synthetic shifted-baseline null scrolls (`body_p50` shifted `±25 uint8` and scaled noise) that: (a) null false-discovery rate stays controlled (`<= alpha`), (b) real ink clusters remain strongly significant (`q << 1e-3`), and (c) cross-scroll rank ordering becomes invariant to global scan-energy shift!

---

## 7. Requested Deliverables for `Round 9A Co-scientist/Return/`

Please place all outputs cleanly inside `Round 9A Co-scientist/Return/` (matching Round 8's exemplary engineering quality):
1. **`Round_9A_Co_Scientist_Hypothesis_Tournament.md`** — Formal hypotheses (`H9A-1..3`, `H9B-1..3`, `H9C-1..3`, `H9D-1..2`), mathematical derivations grounded in `SCROLL_ANATOMY.md`, explicit `T9-C` retrain-vs-hold verdict, multi-band CU budget table (for `1,933.25 CU` reserve), and exact promotion/kill criteria + Wave-10 execution blueprint.
2. **`turn9a_operators.py`** — Clean, self-contained PyTorch/NumPy reference module implementing:
   - `plan_multiband_axial_sweeps(...)` (`T9-A`)
   - `gate_cube_for_ink_inference(...)` (`T9-A`)
   - `score_interwrap_decorrelated_prose_v2(...)` (`T9-B`, self-containing or importing `H8C-2` terms so `p3d_bytes_mutated == 0 B` SHA-256 verified)
   - `fit_scroll_empirical_null(...)` & `score_cluster_fdr_qvalues(...)` (`T9-D`, autocorrelation-adjusted EVT/GPD + BH-FDR!)
   - Realistic synthetic phantoms **explicitly reproducing**: (i) `PHerc0813 W2` `~1.0 mm` crop-edge blob next to a tear lip, (ii) `PHerc0826 W0` straight vertical fissure rim, (iii) `PHerc0191 W6` amorphous diffuse blotch, (iv) `PHerc1545`-style cross-wrap echo, (v) `±25 uint8` scan-energy-shifted null scrolls, AND (vi) genuine multi-character `0.3–0.6 mm` Greek-like curved-stroke prose rows (including crackled/fragmented strokes!) — asserting **perfect rank separation (`prose_min > max(all_artifacts)`)** AND **calibrated FDR control**!
   - Optional `--benchmark-cuda` CLI outputting coordinate-free JSON diagnostics (`turn9a_rtx3080_cuda_verification.json`).
   - Windows Py `3.12` + Linux Py `3.14` compatibility (`try: import resource except ImportError: resource = None`).
3. **`test_phase4_turn9a_operators.py`** — Deterministic `pytest` suite covering all hard invariants: reserved upper-1/3 floor compliance, zero-overlap multi-band tiling, void-skip false-negative guard, `p3d_bytes_mutated == 0 B`, `µm` scale invariance (`8.640` vs `9.362 µm`), crop-edge blob & tear-lip veto, fragmented-stroke prose preservation, EVT/BH-FDR false-discovery control under spatial autocorrelation, zero forbidden coordinate keys, and ribbon-curve sanity assertion.
4. **Compute & Risk Audit:** Explicit `G4` Blackwell wall-time and CU estimates for **Wave 10** (e.g., `4` priority scrolls × `4–6` axial bands each) vs. our **Jan 1, 2027 Progress Prize** open-source release package (highlighting `T9-A` + `T9-D` as standalone MIT community tooling vs. strictly private First Letters outputs!).

> **Confidentiality Reminder:** Keep all outputs strictly **coordinate-free** (no raw `[z, y, x]` triples, center coordinates, angular bounds, or depth bounds). Never touch `external/villa/` or use disallowed weights.
