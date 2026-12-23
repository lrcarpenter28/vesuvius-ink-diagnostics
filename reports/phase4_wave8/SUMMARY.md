# Phase 4 Wave 8 Summary — Round-8 Verification, 32-Cube Tournament & 4-Scroll Unscouted Discovery Funnel

**Status:** COMPLETE (`0/4` confirmed Greek letter candidates; major pipeline & probe-firing wins + new unseen `PHerc0841` `3D-AUC = 0.8326` record).  
**Confidentiality:** Strictly coordinate-free public-safe summary. All private ribbon plates, zoomed `1.0 vx` surfaces, and per-scroll JSONs live exclusively under gitignored `data/phase3_3d_scout/wave8_ribbons/` and private `bedraggler/vesuvius-p1-ink-ablation/phase4_private_ribbons/wave8/`.

## 1. Provenance, Hardware & Compute Accounting
- **Outer repo HEAD:** `2291886f3d941c284e7feb5d048ee635b80035ea`
- **Upstream `external/villa` HEAD:** `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (clean; `0` local edits; Colab 6-patch stack pinned to `f182f60bde294c50583515b7a1e97e44386af848`)
- **Primary Colab GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`95.0 GiB` VRAM, Py `3.14.11`, Torch `2.15.0+cu132`) — Stages `8-0..8-4` (`2,161.5s`) and Stage `8-5` (`86.26 min` across 4 scrolls).
- **Stage `8-5` Compute Cost:** `1,970.07 -> 1,951.80 CU` (`18.27 CU` total for all 4 unscouted scrolls, `~4.57 CU/scroll`).
- **Warm Session Handoff:** `vesuvius-w8` (`gpu-g4-s-use5c0-30fxnvv04xtdk`) wiped clean (`222.9 / 235.7 GiB` free under `/content`) and intentionally left alive at `12.35 CU/hr` for follow-on user handoff.
- **Verification Gates:** `9/9` Turn-8 + Turn-7 `pytest` (`9.27s` on G4) and **`29/29`** Turn-8 CUDA hard gates (`turn8_colab_cuda_verification.json` & `turn8_rtx3080_cuda_verification.json`).
- **Exact Reproduction Commands:**
  - `uv run --no-sync python src/vesuvius_lab/turn8_operators.py --benchmark-cuda --save-json reports/phase4_coscientist_turn8/turn8_rtx3080_cuda_verification.json`
  - `uv run --no-sync python tools/colab_api.py launch --session vesuvius-w8 --adopt --gpu G4 --bootstrap-villa --wheel-cache-repo bedraggler/vesuvius-p1-ink-ablation --hf-repo bedraggler/vesuvius-p1-ink-ablation --pass-hf-token --upload "scratch/p4_wave8_bundle.tar.gz:/content/p4_wave8_bundle.tar.gz" --script scripts/colab_run_phase4_wave8.sh --max-minutes 180`
  - `uv run --no-sync python scripts/plot_phase4_wave8_diagnostics.py`

## 2. Stage-00 `[PROBE-WATCHDOG]` Real-CT Verification (Fixes A & B Proven)
Applying Round-8 Fixes A (vascular-bundle smoothness tolerance) and B (pressed Herculaneum lamina thickness window `6.80 ± 3.65 vx`) eliminated unpatched Turn-8's `0/12` false rejections: **`100/120` (`83.3%`)** live anonymous S3 `Level-0 128^3` micro-probes fired across all 4 unscouted scrolls with **`0` Pass-2 fallbacks**, `100%` compliance with `256^3 <= 2.50 mm`, and `100%` enforcement of the reserved upper-third floor.

| Scroll | Voxel (µm) | Fired | Top Comb / Micro / Coarse | Med Plan / Smooth | Med Curv (rad/mm) | Med Lam (vx) | Med Weave | Hab A–B Sep (mm) | Stage-00 (s) |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `PHerc0268` | `8.640` | `25/30` (`83.3%`) | `0.2181` / `0.0701` / `0.9062` | `0.680` / `0.923` | `6.478` | `11.67` | `0.1666` | `34.24` | `40.84` |
| `PHerc0800` | `8.640` | `23/30` (`76.7%`) | `0.2880` / `0.0910` / `0.9239` | `0.755` / `1.000` | `5.099` | `10.00` | `0.2054` | `25.10` | `28.67` |
| `PHerc1203` | `9.362` | `24/30` (`80.0%`) | `0.3146` / `0.1101` / `0.9568` | `0.753` / `1.000` | `4.988` | `10.00` | `0.2519` | `11.00` | `17.17` |
| `PHerc0191` | `9.362` | `28/30` (`93.3%`) | `0.2542` / `0.0914` / `0.8455` | `0.775` / `1.000` | `4.908` | `8.00` | `0.2194` | `27.75` | `22.61` |

## 3. 5-Variant `32`-Cube Zero-Leakage Neural & Calibration Tournament
- **Anti-leakage audit:** `H8B-3` trained on `23` zero-leakage segments (`0` quarantined/reserved upper-third voxels, `1,400` `SO(3)`/`cylindrical_xy`/`+Z` `128^3` pyramids, `max_air_trunc = 0.00000`, `8,000` steps). `H8C-3` cross-fitted strictly on `PHerc1447` (`301 px` spatial embargo, `122,214` excluded px, `0` `PHerc0841` train px, exact raw `uint8` CT contract, `max_abs_neighbor_grad_overall == 0.0`, `max_abs_prob_shift_anchored <= 2e-6`).
- **Promotion decision:** **`fusion_v2_b20_3reader`** (`reader-v3` + `T3-2` + `T3-3`) **PROMOTED** with an all-time unseen `PHerc0841` record (`3D-AUC = 0.8326`, `AP = 0.7149`, composite `0.7307`).

| Variant | `PHerc1447` 3D-AUC | `PHerc1447` AP | Unseen `PHerc0841` 3D-AUC | Unseen `PHerc0841` AP | `PHerc0841` Sheet `H5B-2` AUROC | `PHerc0841` Neg-Sheet `p99` | `PHerc0841` Adap. Air Spill |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`fusion_v2_b20_3reader` (PROMOTED)** | **`0.7819`** | **`0.5908`** | **`0.8326`** | **`0.7149`** | **`0.6288`** | **`0.5220`** | `0.0089` |
| `h7c3_t33_3reader` | `0.7364` | `0.5337` | `0.8078` | `0.6896` | `0.6212` | `0.4493` | `0.0078` |
| `h8c3_t33_calibrator1d_v2` | `0.6836` | `0.4249` | `0.7486` | `0.5864` | `0.5758` | `0.8304` | `0.0102` |
| `h8b3_hybrid_3d` | `0.6791` | `0.4204` | `0.7429` | `0.5857` | — | — | `0.0103` |
| `h8b3_so3_direct_3d` | `0.4245` | `0.1936` | `0.3837` | `0.1893` | — | — | `0.1949` |

**Key Negative Findings:**
1. **`H8B-3` (`SO(3)` Direct 3D):** Rotating CT volumes *before* the frozen `DinoVol` (`CompassRoPE`) teacher fed non-axial wraps through a canonically oriented backbone, collapsing unseen `PHerc0841` `3D-AUC` to `0.3837` (`-0.2166` vs Wave-7B `H7D-3`, `nbr_bleed = 0.8036` on `PHerc1447`). While Panel 4 visually confirmed removal of horizontal Z-slab banding, `H8B-3` saturated (`p99 = 0.856–0.957`) on cracks, folds, and delamination edges.
2. **`H8C-3` (`Calibrator1Dv2`):** Despite exact zero-lateral gradient and affine invariance (`<= 2e-6`), raw-CT conditioning amplified blank-sheet background noise (`PHerc0841` `neg_sheet_p99_mean = 0.8304` vs `0.5220` for `FusionV2-b20`), cutting unseen `3D-AUC` by `-0.0840` vs `FusionV2-b20`.

## 4. 4-Scroll Discovery Funnel (`Tier A -> Tier B -> Stage II`) & Brutally Honest Visual QA
Every scroll evaluated `84` Tier-A cubes (`2 x 42`), promoted the winning habitat into `42` full Tier-B cubes (`AtlasMiniH`, `T3-2`, `T3-3`, `reader-v3`, `H8C-3`), enforced non-crossing wrap synchronization (`non_crossing_preserved = true`), and passed strict read-only SHA-256 verification (`p3d_bytes_mutated = 0 B`, `ct_tracking_uses_ink_input = false`).

| Scroll | Winner | Arc (mm) / Wraps | `Ctrl` `p99` / `f>=0.5` | `H8C-3` `p99` / `f>=0.5` | `H8B-3` `p99` | `H8C-2` Prose | `NCC_2D` | Bridge Frac | Pitch (mm) | Runtime (min) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PHerc0268` | `Hab-B` (`W11`) | `37.46` / `24` | `0.2735` / `0.0001` | `0.5875` / `0.0247` | `0.9364` | `0.07238` | `0.2261` | `0.0620` | `2.864` | `25.59` |
| `PHerc0800` | `Hab-A` (`W0`) | `37.07` / `14` | `0.8077` / `0.0259` | `0.7340` / `0.0808` | `0.8940` | `0.00144` | `0.4215` | `0.0315` | `5.011` | `19.92` |
| `PHerc1203` | `Hab-A` (`W13`) | `36.15` / `14` | `0.6326` / `0.0189` | `0.7060` / `0.0570` | `0.8561` | `0.00803` | `0.3369` | `0.0348` | `3.345` | `16.26` |
| `PHerc0191` | `Hab-B` (`W5`) | `37.52` / `10` | `0.4291` / `0.0047` | `0.6466` / `0.0338` | `0.9568` | `0.14565` | `0.2292` | `0.0779` | `2.230` | `24.26` |

- **Per-Scroll Visual Inspection (`8/8` private plates read directly):**
  - **`PHerc0268` (`Hab-B W11`):** Horizontal crack/fissure across the lamina; `Ctrl FusionV2-3R` is dead quiet (`p99 = 0.2735`), whereas `H8C-3` boosts fiber-ridge/crack clutter and `H8B-3` saturates on crack lips. Adjacent wrap `W12` echoes the diagonal split band. **No letters.**
  - **`PHerc0800` (`Hab-A W0`):** Corrugated, delaminating wrap stack. Both `Ctrl` and `H8C-3` trace curved shear/fold ridges mirrored identically on `W1` (`NCC_2D = 0.4215 > 0.35`, correctly vetoed to `H8C-2 = 0.00144`). **No letters.**
  - **`PHerc1203` (`Hab-A W13`):** Very clean flat rectilinear papyrus sheet with orthogonal weave and a horizontal kollesis seam; peaks cluster strictly at the right-edge tear lip and seam line, echoing onto `W12` (`NCC_2D = 0.3369`, vetoed to `H8C-2 = 0.00803`). **No letters.**
  - **`PHerc0191` (`Hab-B W5` & `W6`):** `W5` shows a diagonal kollesis/detached strip patch (`Ctrl p99 = 0.4291`, no strokes). Adjacent wrap `W6` displays a localized diffuse, amorphous single-wrap density blotch (`Ctrl p99 = 0.615`, `NCC_2D = 0.179`, `H8C-2 = 0.07828`) lacking character stroke morphology — consistent with a mineral inclusion, resin deposit, or localized contact anomaly rather than readable Greek prose. **No letters confirmed.**

## 5. Recommended Next Strategic Turn
1. **Standardize Discovery on `fusion_v2_b20_3reader` (`0.8326` unseen `PHerc0841` `3D-AUC`) and retire `H8B-3` & `H8C-3` from Tier-A/B ranking:** Replacing `H8B-3` Tier-A with fast `reader-v3` + `T3-3` screening (`0.55–0.75 s/cube` marginal) removes both the `0.3837` ranking bias and the redundant second `DinoVol` pass (~`2x` faster per scroll).
2. **Use Validated `Stage-00` (`83.3%` real-CT probe fire rate) to sweep the remaining unscouted Grand Prize scrolls (`#5–#13`) with `FusionV2-b20-3R`:** Prioritize clean flat-sheet habitats like `PHerc1203`/`PHerc0191` and keep an eye on the **Jan 1, 2027** window for pushing our December/January Progress Prize releases (`\$20,000` Best of Month + tiered awards) and upstream `ScrollPrize/villa` PRs.
3. **Diagnostic figure:** See [p4_wave8_summary_diagnostics.png](file:///c:/projectVesuvius/reports/phase4_wave8/p4_wave8_summary_diagnostics.png).
