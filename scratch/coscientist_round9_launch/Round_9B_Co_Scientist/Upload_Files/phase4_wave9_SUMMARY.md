# Phase 4 Wave 9 — Final 5 Unread Grand Prize Scrolls & 12/12 Coverage Summary

**Status:** Complete & Audited (Private First Letters Scouting — **Coordinate-Free Public Report**)
**Date:** December 19, 2026
**Verdict:** **`0/5` confirmed Greek letters in Wave 9 (`0/12` across single narrow axial bands in Waves 7B + 8 + 9)** — full `12/12` unread eligible Grand Prize scroll coverage achieved under strict compliance guardrails (`PHerc1447` is the 13th catalog scroll = labeled benchmark).

---

## 1. Execution & Provenance

- **Compute Platform:** Google Colab Pro+/Ultra `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`G4`, `us-east5`), torn down cleanly (`0` active sessions, `0.00/hr` usage rate, remaining balance `1,933.25 CU`).
- **Wave-9 Cost & Runtime:** **`18.55 CU`** (`1,951.80 -> 1,933.25 CU`), **`77.44 min`** total wall time (~`3.71 CU/scroll`, ~`15.5 min/scroll`).
- **Models Compared (Zero-Retrain Promotion):** Winning **`fusion_v2_b20_3reader`** (`0.8326` unseen `PHerc0841` `3D-AUC`, `0.7819` `PHerc1447`) vs **`h7c3_t33_3reader`** (`0.8078` unseen `PHerc0841`). Retired `H8B-3` and `H8C-3` based on Wave-8 validation.
- **Upstream Pin:** `external/villa` @ `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (clean, unmodified).
- **Private Artifacts:** Synced to `bedraggler/vesuvius-p1-ink-ablation` (`private=True`) under `phase4_private_ribbons/wave9/` (`10` PNGs + `5` private JSONs) and `phase4_wave9/`. Local copies live inside gitignored `data/phase3_3d_scout/wave9_ribbons/`.
- **Disclosure Hold:** GitHub pushes and public Hugging Face mirrors remain held until **January 1, 2027**; all candidate First Letters outputs remain strictly private.

---

## 2. Wave-9 Five-Scroll Quantitative Results

All `5/5` scrolls passed `[PROBE-WATCHDOG]` on **Pass 1** (`113/150` fired = **`75.3%`**, `0` Pass-2 fallbacks), `all_crops_compliant_le_2p5mm == true`, `reserved_upper_third_floor_enforced == true`, `non_crossing_preserved == true`, `ct_tracking_uses_ink_input == false`, and `p3d_bytes_mutated == 0 B` for both models (`42` Stage-00 `Habitat-A` ribbon crops per scroll).

| Scroll | Voxel (µm) | Fired (Pass 1) | Top Comb | Med Weave | Med Planarity | Arc × Axial (mm) | Wraps | Zoom Wrap | Champ p99 (`f>=0.5`) | H7C-3 p99 | H8C-2 Prose | NCC_2D | Bridge Frac | H7B-4 | Wall (min) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PHerc0211** | 9.362 | 25/30 (83.3%) | 0.2926 | 0.1964 | 0.7073 | 37.12 × 5.99 | 14 | W11 | 0.5891 (0.0191) | 0.3767 | 0.00006 | 0.6118 | 0.0820 | 0.00767 | 15.57 |
| **PHerc0257** | 9.362 | 22/30 (73.3%) | 0.1836 | 0.1614 | 0.6514 | 34.96 × 5.99 | 7 | W1 | 0.5697 (0.0157) | 0.3949 | 0.03438 | 0.2082 | 0.0686 | 0.01769 | 14.33 |
| **PHerc0813** | 9.362 | 26/30 (86.7%) | 0.3120 | 0.2129 | 0.7865 | 37.51 × 5.99 | 12 | W2 | **0.7303 (0.0265)** | 0.5609 | **0.12229** | **0.1496** | **0.0172** | **0.06646** | 13.82 |
| **PHerc0826** | 9.362 | 24/30 (80.0%) | 0.3170 | 0.1251 | 0.7283 | 30.54 × 5.99 | 6 | W0 | 0.5968 (0.0156) | 0.4386 | 0.00113 | 0.3235 | 0.0957 | 0.03003 | 10.82 |
| **PHerc1218** | 8.640 | 16/30 (53.3%) | 0.1611 | 0.1778 | 0.6236 | 35.73 × 5.53 | 31 | W18 | 0.4934 (0.0096) | 0.3451 | 0.00093 | 0.4803 | 0.0722 | 0.02011 | 22.60 |

*Diagnostic Figure:* ![p4_wave9_summary_diagnostics.png](file:///c:/projectVesuvius/reports/phase4_wave9/p4_wave9_summary_diagnostics.png)

---

## 3. Honest Visual QA of All 10 Private Wave-9 Plates (5 Zoom + 5 Ribbon)

Every `1.0 vx` 6-panel zoom plate (clean zero-overlap titles) and 4-wrap bilateral ribbon contact sheet was visually inspected before scoring:

- **`PHerc0211` (`W11` zoom + `W0, W11, W10, W5` ribbon) — No letters:** Heavily folded, segmented vertical strips with large inter-strip voids across the left 29 mm; flatter weave on the rightmost 8 mm is quiet. Every hot highlight sits on sharp bright delamination/strip edges mirrored across wraps (`NCC_2D = 0.506–0.685`, cleanly vetoed to `H8C-2 = 0.00003–0.00006`).
- **`PHerc0257` (`W1` zoom + `W1, W3, W5, W6` ribbon) — No letters:** Flat papyrus sections broken by curved shear cracks and wide dark missing-surface gaps. Faint scattered warm responses align with fold rims and tear lips (`NCC_2D = 0.208–0.366`, `H8C-2 = 0.00131–0.03438`); no periodic text lines or glyph strokes.
- **`PHerc0813` (`W2` zoom + `W2, W5, W3, W1` ribbon) — No readable Greek letters (isolated physical anomaly):** Cleanest flat rectilinear papyrus geometry in Wave 9 (`planarity = 0.7865`, `ecc = 5.18`). `W2` scores highest (`H8C-2 = 0.12229`, `NCC_2D = 0.1496`, `br = 0.0172`, `Champ p99 = 0.7303`) due to a **single bright saturated ~1.0 mm circular/amorphous blob** at the top edge immediately above a horizontal tear/crack lip. Inspection of `W2, W5, W3, W1` confirms **no multi-stroke `0.3–0.5 mm` coherent Greek glyphs or line structure** anywhere in the ribbon. Because the ~1 mm inclusion is not echoed identically on neighboring wraps (only faint diffuse haze on `W5`), it bypassed `NCC_2D` + `bridge_frac`, exposing a concrete algorithmic gap (missing stroke-morphology / isotropic-blob veto).
- **`PHerc0826` (`W0` zoom + `W0–W3` ribbon) — No letters:** Densely curved/wrinkled fold bands with wide dark gaps; the single hot vertical streak sits directly on the rim of a black fissure/tear and echoes onto `W1–W2` (`NCC_2D = 0.324–0.606`, vetoed to `H8C-2 = 0.00000–0.00113`). *(Minor plotting note: on the ribbon sheet only, `W1–W3` comparator axial Z curves rendered flat at zero while zoom/title metrics remained intact.)*
- **`PHerc1218` (`W18` zoom + `W18, W30, W19, W29` ribbon) — No letters:** Tightly compressed `31`-wrap scroll with wide vertical delamination voids and a crumpled central seam. The amorphous warm cluster mirrors identically between `W18` and `W19` (`NCC_2D = 0.480–0.541`, vetoed to `H8C-2 = 0.00068–0.00093`).

*(Minor cosmetic note: reused ribbon helper retained `"WAVE-8"` in the magenta banner title of Wave-9 ribbon PNGs; data and metrics are strictly Wave 9.)*

---

## 4. Complete 12/12 Unread Eligible Grand Prize Scroll Master Matrix

Combined across **Wave 7B** (local `RTX 3080`, `0 CU`), **Wave 8** (`G4`, `18.27 CU`), and **Wave 9** (`G4`, `18.55 CU`). All `9/9` Wave-8+9 scrolls passed `[PROBE-WATCHDOG]` on **Pass 1** (**`213/270` = `78.9%`** fired, `0` Pass-2 fallbacks). Every scroll satisfied `<= 2.50 mm` crops, reserved upper-third floor, non-crossing wraps, `0 B` `p3d` mutation, and CT-only tracking.

| Wave | Scroll | Voxel (µm) | Arc × Axial (mm) | Wraps | Pass-1 Fired | Med Planarity | Top Wrap & Wave Champ | Zoom p99 | H8C-2 Prose | NCC_2D | Visual Verdict |
| :---: | --- | ---: | :---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| 7B | **PHerc0125** | 9.362 | 21.41 × 4.19 | 15 | n/a | n/a | W14 (`H7C-3`) | 0.6015 | n/a | n/a | 0 letters |
| 7B | **PHerc0358** | 9.362 | 21.21 × 4.19 | 19 | n/a | n/a | W0 (`H7C-3`) | 0.5209 | n/a | n/a | 0 letters |
| 7B | **PHerc1545** | 9.362 | 21.75 × 4.19 | 25 | n/a | n/a | W19 (`H7C-3`) | 0.6413 | n/a | n/a | 0 letters |
| 8 | **PHerc0268** | 8.640 | 37.46 × 5.53 | 24 | 25/30 (83.3%) | 0.6801 | W11 (`H8C-3`) | 0.5875 | 0.07238 | 0.2261 | 0 letters (crack/fissure) |
| 8 | **PHerc0800** | 8.640 | 37.07 × 5.53 | 14 | 23/30 (76.7%) | 0.7555 | W0 (`H8C-3`) | 0.7340 | 0.00144 | 0.4215 | 0 letters (fold echo) |
| 8 | **PHerc1203** | 9.362 | 36.15 × 5.99 | 14 | 24/30 (80.0%) | 0.7535 | W13 (`H8C-3`) | 0.7060 | 0.00803 | 0.3369 | 0 letters (seam echo) |
| 8 | **PHerc0191** | 9.362 | 37.52 × 5.99 | 10 | 28/30 (93.3%) | 0.7754 | W5 (`H8C-3`) | 0.6466 | 0.14565 | 0.2292 | 0 letters (strip/blotch) |
| 9 | **PHerc0211** | 9.362 | 37.12 × 5.99 | 14 | 25/30 (83.3%) | 0.7073 | W11 (`FusionV2-b20`) | 0.5891 | 0.00006 | 0.6118 | 0 letters (strip edges) |
| 9 | **PHerc0257** | 9.362 | 34.96 × 5.99 | 7 | 22/30 (73.3%) | 0.6514 | W1 (`FusionV2-b20`) | 0.5697 | 0.03438 | 0.2082 | 0 letters (shear cracks) |
| 9 | **PHerc0813** | 9.362 | 37.51 × 5.99 | 12 | 26/30 (86.7%) | 0.7865 | W2 (`FusionV2-b20`) | 0.7303 | 0.12229 | 0.1496 | 0 letters (~1 mm inclusion) |
| 9 | **PHerc0826** | 9.362 | 30.54 × 5.99 | 6 | 24/30 (80.0%) | 0.7283 | W0 (`FusionV2-b20`) | 0.5968 | 0.00113 | 0.3235 | 0 letters (tear rim echo) |
| 9 | **PHerc1218** | 8.640 | 35.73 × 5.53 | 31 | 16/30 (53.3%) | 0.6236 | W18 (`FusionV2-b20`) | 0.4934 | 0.00093 | 0.4803 | 0 letters (fold echo) |

---

## 5. Key Scientific Lessons & Recommended Next Turn

1. **Primary Coverage Bottleneck — Single Narrow Axial Band:** Every unread scroll (`12/12`) has been sampled on **only one `4.2–6.0 mm` axial band** (roughly ~`5–8%` of total eligible scroll length below the reserved upper-third floor). Missing ink on one narrow band does not rule out writing elsewhere along the scroll's preserved axial height.
2. **Primary Ranking Failure Mode — Isotropic Blob vs Glyph-Stroke Morphology:** `NCC_2D` + `bridge_frac` suppressed repeated fold/tear echoes across wraps (`PHerc0211`, `PHerc0800`, `PHerc0826`, `PHerc1203`, `PHerc1218`), yet isolated ~1 mm edge inclusions (`PHerc0813 W2`, `PHerc0191 W6`) slipped through (`H8C-2 = 0.122–0.146`). Next scoring revision needs a **stroke-width / ridge-anisotropy / connected-component line-coherence filter** calibrated against positive `PHerc1447` Greek letters (`0.3–0.5 mm` strokes across lines) vs tear lips and ~1 mm resin/mineral blobs.
3. **Top-Tier Geometry Shortlist for Multi-Band Axial Sweeps:** Cleanest flat rectilinear sheet geometry from Stage-00 `[PROBE-WATCHDOG]`: **`PHerc0813`** (`plan = 0.7865`, `26/30`), **`PHerc0191`** (`plan = 0.7754`, `28/30`), **`PHerc0800`** (`plan = 0.7555`, `23/30`), and **`PHerc1203`** (`plan = 0.7535`, `weave = 0.2519`, `24/30`).

### Recommended Next Actions (Prioritized)
1. **Option A (Recommended) — Draft Co-Scientist Turn 9 Brief:** Ground Turn 9 in the complete `12/12` empirical dataset — targeting (a) **fast multi-band axial coverage** across the eligible height of the top 4 flat-sheet scrolls (`PHerc0813`, `PHerc0191`, `PHerc0800`, `PHerc1203`) within our CU/time envelope, (b) **glyph-stroke vs isotropic-blob / tear-lip veto operators**, and (c) **lightweight screening pre-filters** so we can sweep `5–10×` more square centimeters of papyrus per CU before the **Jan 10, 2027** 3D Ink sprint / **Jun 25, 2027** First Letters deadline.
2. **Option B — Parallel Prep for Jan 1, 2027 Progress Prize Release:** Prepare the clean MIT/CC-BY-NC 4.0 January Progress Prize tooling package (already held privately until Jan 1) so it ships cleanly on day 1 of the new month.
