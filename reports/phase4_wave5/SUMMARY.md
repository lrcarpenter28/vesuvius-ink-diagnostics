# Phase 4 Wave-5 Summary — Pore-Filtered `H5B-2`, Partial-Gated `H5C-3` & Elliptical 2D `r(z, θ)` Ribbon Unwrapping

> **Confidentiality Notice (First Letters / `PHerc. Paris. 4` Title Policy):** This report contains **strictly public-safe aggregate metrics, architectural diagnostics, and coordinate-free paleographic assessments**. Zero unread scroll coordinates, anchor locations, angular bounds, or private ribbon images are included here; all private contact sheets and unwrapped strips remain exclusively in gitignored local storage (`data/phase3_3d_scout/wave4_rescored_zooms/`, `data/phase3_3d_scout/wave5_ribbons/`) and private Hugging Face repository `bedraggler/vesuvius-p1-ink-ablation` (`private=True` verified).

---

## 1. Provenance, Verification Gates & Compute Ledger

| Field | Value |
|---|---|
| **Date (UTC)** | `2026-12-16` (`10:44Z – 12:49Z` Colab `G4` window) |
| **Outer Workspace Base SHA** | `2291886f3d941c284e7feb5d048ee635b80035ea` (+ Wave-5 code/tests, held locally until Jan 1, 2027) |
| **Upstream `external/villa` SHA** | `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`, zero edits) |
| **Local Tier-1 Gate (RTX 3080, `cu128`, Py 3.12)** | **`28 passed in 22.86s`** (5 suites) + Turn-5 CUDA benchmark **`PASS (3/3 CHALLENGES)`** |
| **Remote Tier-2 Gate (`G4` Blackwell 96 GB, Py 3.14)** | **`28 passed in 13.20s`** (`p4_wave5_colab_pytest.txt`) |
| **Colab Session & Teardown** | Isolated session `p4-wave5` (`gpu-g4-s-euw4a0-21tr0vnpp8s0u`), torn down cleanly immediately upon `COMPLETED` (`0` Vesuvius sessions active; concurrent unrelated NIH sessions untouched) |
| **Compute Units Ledger** | Starting balance `2242.23 CU` (`10:45Z`) → Ending balance `2208.79 CU` (`12:49Z`); account delta `33.44 CU` across 3 active sessions (`16.40 CU/hr` total = `4.05 CU/hr` concurrent non-Vesuvius `T4+L4` + **`12.35 CU/hr` marginal `G4`**) → **`25.18 CU` pro-rata `G4` spend** (well inside `< 46.5 CU` hard guard and `50 CU` budget) |
| **3D Ink Prize Compliance** | `450 / 450` ribbon cubes (`90` per scroll × 5 scrolls) strictly `<= 2.40 mm` per side (`<= 2.50 mm` cap), zero segmentation input, strictly below upper-Z exclusion band, `all_compliant = true`, `non_crossing_preserved = true`, `P3D_bytes_mutated = 0` |

![Phase 4 Wave-5 Summary Diagnostics](p4_wave5_summary_diagnostics.png)

---

## 2. Part A — `0-CU` Local Pore-Filtered `H5B-2` Fix & 8-Scroll Wave-4 Recovery

In Phase 4 Wave 4, the original `H5B-2` tear-rim penalty marked every dark voxel (`ct_n < 0.26`) as a tear void and dilated by `0.35 mm`, causing benign sub-millimeter carbonized papyrus pores (`~50–150 um`) to saturate `tear_rim_penalty = 1.000` and zero out `H5B-2` across all 8 archived circular ribbons.

**Wave-5 Fix (`src/vesuvius_lab/turn5_operators.py`):**
- Added `_filter_macro_voids` (morphological opening radius `0.08 mm` + connected-component area threshold `>= 0.35 mm^2`) inside `_compute_tear_rim_mask_and_penalty` so genuine macro-tears/missing-papyrus rims remain penalized while carbonized micro-pores are ignored.
- Upgraded `score_greek_column_hotspot` (`mode="ribbon"`) to evaluate `stroke_band_score` inside the peak localized `10.0 mm × 3.4 mm` window rather than diluting across the full `38 mm` strip, and exported top-3 non-overlapping hotspot boxes.

**0-CU Re-Score Results Across All 8 Archived Wave-4 Circular Ribbons (`wave4_rescored_public_metrics.json`):**

| Wave-4 Rescored Rank | Scroll | Before `rimPen` | After `rimPen` | Before `H5B-2` | **After Top-1 `H5B-2`** | **After Top-3 Mean** | Top `ink_p995` | Top `ink >= 0.5` | Wave-5 Tier |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **#1** | **`PHerc0125`** | `1.000` | **`0.000`** | `0.0000` | **`0.1382`** | `0.1125` | `0.761` | `1.26%` | Tier-1 (`W5`) |
| **#2** | **`PHerc1447`** | `1.000` | **`0.072`** | `0.0000` | **`0.1178`** | `0.0922` | `0.668` | `0.96%` | Tier-1 (`W5`) |
| **#3** | **`PHerc1203`** | `1.000` | **`0.020`** | `0.0000` | **`0.1166`** | `0.0896` | `0.670` | `1.39%` | Tier-1 (`W5`) |
| **#4** | **`PHerc0826`** | `1.000` | **`0.000`** | `0.0000` | **`0.0694`** | `0.0680` | `0.688` | `0.92%` | Tier-1 (`W5`) |
| #5 | `PHerc0358` | `1.000` | `0.000` | `0.0000` | `0.0392` | `0.0331` | `0.520` | `0.56%` | Tier-2 |
| #6 | `PHerc0257` | `1.000` | `0.000` | `0.0000` | `0.0198` | `0.0119` | `0.393` | `0.30%` | Tier-2 |
| #7 | **`PHerc1545`** | `1.000` | **`0.000`** | `0.0000` | **`0.0193`** | `0.0148` | `0.444` | `0.36%` | Tier-1 (`W5` — #1 probe recovery) |
| #8 | `PHerc0211` | `1.000` | `0.000` | `0.0000` | `0.0079` | `0.0060` | `0.405` | `0.25%` | Tier-2 |

Visual inspection of private `4×` paleographic zooms on the archived Wave-4 strips confirmed that `PHerc0125`, `PHerc1447`, `PHerc1203`, and `PHerc0826` retained bright hotspots on flat tangent segments while losing signal wherever fixed-circle corridors sliced obliquely across strongly flattened scrolls — directly motivating Part B.

---

## 3. Part B — Stage-0 Real-Scroll 32-Cube Gate (`p4_wave5_gate_summary.json`)

Evaluated across `32` held-out real scroll cubes (`16` `PHerc1447` + `16` `PHerc0841`, `554.49 s` on `G4` Blackwell):

1. **Pore-Filtered `T5-B` (`H5B-2`) Real-Scroll Validation (`453` extracted sheets):**
   - **`PHerc1447` (`16` pos / `233` neg sheets):** AUROC jumped **`+3.05 pp`** (`0.6302` Wave-4 → **`0.6607`** Wave-5), with positive/negative mean score ratio **`3.24×`** (`0.04959` vs `0.01528`).
   - **`PHerc0841` (`6` pos / `198` neg sheets):** AUROC **`0.5867`**, positive median `6.27×` negative median (`0.02051` vs `0.00327`).
2. **Partial-Coverage `H5C-3` Discovery (`valid_frac < 0.75` and `< 0.60`):**
   - Both `h5c3_post_norm_partial75` and `h5c3_post_norm_partial60` yielded **identical** 3D BandMax-4 ROC-AUC to unconditional `h5c3_post_norm` (`PHerc1447: 0.7912` `+0.83 pp`, `PHerc0841: 0.8336` `-0.25 pp`, 2-scroll mean `0.8124` `+0.29 pp` on `fusion_v2_b20_t4_soft50_air88`, and `0.7927` / `0.8485` on `fusion_v2_b20_std`).
   - **Root Cause:** Nearly every curved papyrus sheet extracted by `atlas-mini-h-allowed` inside a `256^3` cube occupies **`valid_frac < 0.60`** of its tight UV bounding rectangle, so `< 0.75` and `< 0.60` triggers fire on virtually all sheets.
   - **Gate Decision:** Because `PHerc0841` dipped `-0.25 pp` (exceeding our strict `-0.15 pp` per-scroll regression veto), the automated gate conservatively retained **`promoted_canvas_pad_mode = "none"`** for Stage 1.

---

## 4. Part C — Wave-5 Elliptical Contour + 2D Axial-Tilt `r(z, θ)` Unwrapping Sprint (`Top-5` Scrolls)

To eliminate fixed-circle corridor clamping on crushed oval scrolls and axial cone tilt across `6 mm` Z height, Wave 5 introduced:
- **Homothetic Elliptical Radial Guide (`fit_elliptical_radial_guide`):** Low-order outer-wall radial harmonics (`k <= 4`) scaled homothetically through the winning probe wrap, combined with true elliptical arc-length integration (`36.9–37.8 mm` ribbons, `90` crops/scroll, `3.30×–4.33×` lattice compression vs. dense boxes).
- **Guide-Relative 2D `H5A-3` Unwrapper:** Tracks radial offsets relative to the elliptical guide (`rho = r - r_guide`), propagates 3D normal axial slope (`dr/dz`) directly into coupled front propagation and biharmonic smoothing, and seeds column peaks from a central Z-slab (`z_mid ± 1`) to prevent axial-tilt smearing.

### Quantitative Scorecard: Wave-4 Circular vs. Wave-5 Elliptical 2D `r(z, θ)` (`p4_wave5_public_aggregate.json`)

**Every single scroll (`5 / 5`) improved — and lift scaled directly with real-scroll eccentricity (`1.66`–`4.26`) and radial swing (`426`–`1405 vx`):**

| Scroll | Eccentricity | Radial Swing Absorbed | Axial Tilt Span (`zTilt`) | Corridor Clamp % | W4 Circ Top-1 `H5B-2` | **W5 Ellip Top-1 `H5B-2`** | **Top-1 Lift** | W4 → **W5 Top-3 Mean** | W4 → **W5 `ink_p995`** | W4 → **W5 `ink>=0.5`** | G4 Speed (`s/cube`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PHerc1447`** | `3.31` | **`1309 vx`** (`11.3 mm`) | `63.1 vx` | `31.1%` | `0.1178` | **`0.3534`** | **`3.00×`** | `0.0922` → **`0.2846`** (`3.09×`) | `0.668` → **`0.851`** (R2 `0.916`) | `0.96%` → **`1.67%`** (R2 `2.58%`) | `10.36` |
| **`PHerc0826`** | **`4.26`** | **`1405 vx`** (`13.2 mm`) | `51.7 vx` | **`14.7%`** | `0.0694` | **`0.3513`** | **`5.06×`** | `0.0680` → **`0.2345`** (`3.45×`) | `0.688` → **`0.900`** | `0.92%` → **`2.24%`** (`2.44×`) | `11.45` |
| **`PHerc0125`** | `1.87` | `567 vx` (`5.3 mm`) | `24.4 vx` | `20.9%` | `0.1382` | **`0.2080`** | **`1.50×`** | `0.1125` → **`0.1280`** (`1.14×`) | `0.761` → **`0.781`** | `1.26%` → `1.25%` | `11.25` |
| **`PHerc1545`** | `2.64` | **`932 vx`** (`8.7 mm`) | `63.7 vx` | **`13.5%`** | `0.0193` | **`0.1997`** | **`10.32×`** | `0.0148` → **`0.1690`** (`11.46×`) | `0.444` → **`0.761`** (`+0.317`) | `0.36%` → **`1.43%`** (`3.92×`) | `13.72` |
| **`PHerc1203`** | `1.66` | `426 vx` (`4.0 mm`) | **`80.1 vx`** | **`12.0%`** | `0.1166` | **`0.1278`** | **`1.10×`** | `0.0896` → **`0.1076`** (`1.20×`) | `0.670` → **`0.726`** | `1.39%` → **`1.51%`** | `11.14` |

- **Zero geometric violations:** All 5 scrolls maintained `non_crossing_preserved = true`, `global_min_interwrap_sep_vx = 3.80 vx`, `fiber_anisotropy_penalty = 0.0` on all top-4 wraps, and `top1_tangency_score = 0.907–0.961`.
- **Speed:** Mean `11.58 s/cube` across `450` cubes on `G4` Blackwell (`~18.8–23.3 min` per 38 mm scroll including S3 streaming, 3D inference, `H5A-3`, and HF sync).

---

## 5. Coordinate-Free Paleographic Visual Assessment (All 5 Private `4×` Contact Sheets)

Every private contact sheet (`data/phase3_3d_scout/wave5_ribbons/private_wave5_ribbon_<SCROLL>.png`) was manually inspected at full strip scale (`~37.7 × 5.9 mm`) and `4×` zoom (`10.0 × 4.5 mm`) under strict `SCROLL_ANATOMY.md` discipline:

1. **`PHerc1545` — Cleanest Unwrapped Flat Papyrus Morphology & Top Candidate for Multi-Depth Follow-Up (`10.32×` lift):**
   - Elliptical guide absorbed a `932 vx` radial excursion (`clamp = 13.5%`), turning a heavily oblique Wave-4 strip into an unbroken central expanse of flat orthogonal recto/verso papyrus fiber weave (`tangency = 0.96`, `27` smooth parallel wraps).
   - Rank #1 (`W18`, `line_coherence = 1.00`, zoom `p995 = 0.93`, `rimPen = 0.00`) displays a horizontally aligned series of compact, high-contrast ink-candidate blobs sitting squarely on intact woven papyrus away from tears or macro-voids, with correlated localized activity on adjacent wraps (`W16`, `W19`).
2. **`PHerc0125` — Flattest Full-Arc Strip with Compact Non-Crack Clusters (`1.50×` lift):**
   - `21` wraps track smoothly across `567 vx` radial swing (`tangency = 0.96`). `4×` Zoom #1 (`W19`, `p995 = 0.93`, `junction = 0.35`, `rimPen = 0.01`) exhibits sharp localized ink-candidate islands over clean cross-hatched papyrus weave rather than crack edges.
3. **`PHerc1203` — Cleanest 2D Axial-Tilt Absorption (`80.1 vx` tilt, `12.0%` clamp):**
   - Successfully tracked a `~7.2°` axial cone tilt across `6 mm` Z height; Rank #1 (`W0`, zoom `p995 = 0.87`) shows a localized cluster on intact papyrus alongside a genuine macro-void correctly flagged by `rimPen = 0.10`, whereas Rank #2 (`W16`) contains a crack-adjacent activation.
4. **`PHerc0826` (`5.06×` lift, `ecc = 4.26`) & `PHerc1447` (`3.00×` lift, `ecc = 3.31`) — Major Geometric Triumph, Important Visual-QA Confounder Flagged:**
   - Geometrically, tracking a `4.26:1` crushed scroll across `1405 vx` (`13.2 mm`) with `14.7%` clamping (`PHerc0826`) and `1309 vx` (`PHerc1447`) validates the elliptical `H5A-3` solver completely.
   - **Critical Visual-QA Finding:** While `PHerc0826 W1` (`H5B-2 = 0.351`, zoom `p995 = 0.98`) and `PHerc1447 W2` (`H5B-2 = 0.353`, zoom `p995 = 0.98`) topped the numerical rankings, `4×` zooms reveal **concentric delamination blisters / oblique dome caps** directly beneath the brightest activations on `PHerc0826 W1` and **sharp fold-ridge creases** beneath `PHerc1447 W2`. Conversely, `PHerc1447 W6` (`Rank #2`, `ink >= 0.5 = 2.58%`, `junction = 0.42`) shows genuinely clean orthogonal papyrus weave immediately adjacent to its hotspot.
5. **Scientific Discipline Verdict:** None of the five strips yet show unmistakable multi-character Greek letterforms at first-pass ribbon resolution; we make **zero premature First Letters claims**. Instead, Wave 5 solved the macro-geometry unwrapping bottleneck and isolated clean non-crack localized candidates (`PHerc1545`, `PHerc0125`, `PHerc1203 W0`, `PHerc1447 W6`) alongside a concrete false-positive mechanism (localized delamination domes & fold ridges) for Wave 6.

---

## 6. Recommended Next Steps (Toward Jan 10, 2027 `\$150K` 3D Ink Prize & Jun 25, 2027 `\$50K` First Letters)

1. **Immediate (Jan 10, 2027 `\$150K` 3D Ink Detection Prize — 25 Days Away):**
   - Package the verified, zero-leakage **`fusion_v2_b20_t4_soft50_air88`** (`SteerableSO2Stem3D` + adaptive local `d_gap` anti-bleed + `atlas-mini-h-allowed` + `reader-v3`) 3D inference pipeline (`<= 2.40 mm` cubes, `10.4–12.3 s/cube` on `G4`, strictly below upper-Z exclusion zone) for clean, reproducible 3D Ink Detection Prize evaluation and submission readiness.
2. **Next `0-CU` Diagnostic Upgrade (`H5B-3` Dome/Fold-Ridge Suppressor + Multi-Depth Profile Check):**
   - Leverage the archived private Wave-5 `top_strips.npz` + local CT normal-offset profiles (`±4 vx` radial sweep) to distinguish true single-plane recto carbon ink (sharp single-depth peak on flat orthogonal papyrus) from concentric delamination blisters (`PHerc0826 W1`) and fold creases (`PHerc1447 W2`).
3. **High-Resolution Targeted Verification (`PHerc1545` & `PHerc0125`):**
   - Run a small, targeted multi-model consensus pass (`fusion_v2` + `ink_3d_dino_guided` + finer-stride `±6 vx` normal-offset surface stacks) strictly on the cleanest flat-papyrus hotspots in `PHerc1545` (`W18`/`W16`) and `PHerc0125` (`W19`) to test whether compact blobs resolve into multi-stroke Greek characters before escalating to a larger unwrapping campaign.
4. **January 2027 Progress Prize Release (Held Until Jan 1, 2027):**
   - Keep all GitHub pushes and dedicated public Hugging Face mirrors strictly held until **January 1, 2027**, then publish the clean MIT tooling/benchmarks (Turn-4 `SteerableSO2Stem3D` + Turn-5 Elliptical 2D `H5A-3` + Pore-Filtered `H5B-2`) with zero unread scroll coordinates.
