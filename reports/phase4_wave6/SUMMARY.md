# Phase 4 Wave 6 — Real-Scroll 32-Cube 3-Reader Gate & 6-Window Turn-6 Micro-Surface Zoom

> [!IMPORTANT]
> **STRICT PRIVATE DISCOVERY & ZERO-COORDINATE POLICY:** This public-safe report contains **zero** unread `[z, y, x]` coordinates, scroll-center coordinates, crop origins, window bounds, or raw unread scroll imagery. All 6 eight-panel diagnostic plates (`private_wave6_zoom_<SCROLL>_W<ID>.png`), compact `float16` surface/B-scan arrays (`_arrays.npz`), and full private metadata JSONs are archived exclusively inside our gitignored local directory (`data/phase3_3d_scout/wave6_zooms/`) and private Hugging Face repository (`bedraggler/vesuvius-p1-ink-ablation`, verified `private=True`).

![Phase 4 Wave 6 Coordinate-Free Summary Diagnostics](p4_wave6_summary_diagnostics.png)

## 1. Provenance, Compute Accounting & Verification Gates

- **Date Completed:** December 16, 2026 (`20:21:54Z`)
- **Outer Workspace Commit SHA:** `2291886f3d941c284e7feb5d048ee635b80035ea`
- **Upstream `external/villa` Commit SHA:** `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`VILLA_CLEAN`)
- **Colab GPU Runtime:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`G4`, isolated session `p4-wave6`, `77.7 min` wall time, `19:04:34Z–20:22:15Z`)
- **Compute Unit (CU) Cost & Isolated Teardown:**
  - Starting balance `2185.50 CU` -> post-teardown balance `2165.32 CU` (`20.18 CU` combined delta across 3 concurrent account sessions at `16.40 CU/hr` total rate).
  - Exact `p4-wave6` marginal pro-rata `G4` burn (`12.35 / 16.40 × 20.18`): **`15.20 CU`** (well below the `< 22 CU` Wave-6 guard and `< 50 CU` standing authorization).
  - Isolated `teardown --session p4-wave6` verified immediately on completion (`0` active Vesuvius sessions; concurrent non-Vesuvius account lanes untouched; usage rate returned cleanly to `4.05/hr`).
- **Automated Verification Gates:**
  - Local Windows RTX 3080 (`Py3.12` + `cu128`): `turn6_operators.py --benchmark-cuda` **`PASS (3/3 CHALLENGES)`** (`T6-C` CUDA `24.74–25.28 ms/cube` across `fp32`/`bf16`/`fp16`); 6-suite pytest **`36/36 PASSED`**.
  - Colab Linux Blackwell `G4` (`Py3.14` + `cu130`): 6-suite pytest **`36/36 PASSED`** (`p4_wave6_colab_pytest.txt`); `turn6_operators.py --benchmark-cuda` **`PASS (3/3 CHALLENGES)`** (`turn6_colab_verification.json`: `H6A-3` `540×1280×33` runtime **`0.423 s`** [`< 1.5 s`], `H6B-3` `540×1280×17` runtime **`0.347 s`** [`< 1.0 s`], `100%` 7-distractor separation `19.03×` min margin, `D6 = 0.0000`, `D7 = 0.0000`).
  - Cryptographic Read-Only Stage-II Integrity: **`p3d_bytes_mutated = 0 B`** across all `5 × 6 = 30` frozen `SparseRibbonVolume` probability volumes (`100%` SHA-256 preserved); **`0` ink arguments** in bilateral CT-only `T6-A` epidermis tracking (`track_bilateral_ct_epidermis_and_midplane`).
  - 3D Ink Detection Prize Compliance: **`100%` compliant** across all `76` independent `256^3` crops (`2.212 mm` at `8.640 µm/vx` and `2.397 mm` at `9.362 µm/vx`, strictly `<= 2.50 mm` and strictly inside the top-1/3 reserved evaluation zone).

---

## 2. Stage 0 — Real-Scroll 32-Cube 3-Reader Empirical Gate (`PHerc1447` + `PHerc0841`)

Using shared-teacher `CompassRoPE` evaluation (`T3-2` fused SO(2) + `T3-2b` `FastConv3DStem` in a single `256^3` teacher pass, `8.19–10.56 s/cube`), batched `384×384` `reader-v3` (`0.71–0.87 s/cube`, `canvas_pad_mode="none"`, `valid_box_mode="dynamic"`), and single-pass `prepare_rank_preserving_cube` (`t4_soft50_air88`), all four 2-reader and 3-reader Stage-I fusion modes ran strictly within the **`<= 15.0 s/cube`** sprint budget (`12.14–14.74 s/cube`, `T6-C` GPU consensus overhead only **`0.15–0.20 s/cube`**):

| Stage-I Variant (`t4_soft50_air88`) | `PHerc1447` 3D-AUC | `PHerc0841` 3D-AUC | Mean 3D-AUC (`Δ`) | `PHerc1447` Sheet `H5B-2` | `PHerc0841` Sheet `H5B-2` | Overall Sheet `H5B-2` (`Δ`) | Blank-Sheet `p99` (`1447` / `0841`) | `PHerc0841` `adapAir` | Mean `s/cube` | Gate Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fusion_v2_b20_2reader` (Wave-5 Baseline) | `0.7829` | `0.8361` | `0.8095` (`0.0000`) | `0.6599` | `0.5867` | `0.6069` (`0.0000`) | `0.3546` / `0.5828` | `0.0085` | `13.36` | Baseline |
| **`fusion_v2_b20_3reader` (`rv3 + mean(T3-2, T3-2b)`)** | **`0.7820`** | **`0.8326`** | **`0.8073` (`-0.0022`)** | `0.6365` | **`0.6296`** | **`0.6140` (`+0.0071`)** | **`0.3140` / `0.5220`** | `0.0089` | **`13.36`** | **PROMOTED (`0.7107`)** |
| `h6c3_epistemic_rv3lead` (`[0.46, 0.27, 0.27]`) | `0.7715` | `0.7665` | `0.7690` (`-0.0405`) | `0.5362` | `0.5412` | `0.5210` (`-0.0859`) | **`0.1641` / `0.2657`** | **`0.0064`** | `13.50` | Confirmation Veto |
| `h6c3_epistemic_equal` (`[1/3, 1/3, 1/3]`) | `0.7625` | `0.7382` | `0.7503` (`-0.0592`) | `0.5066` | `0.6162` | `0.5270` (`-0.0799`) | `0.1722` / `0.2573` | `0.0067` | `13.50` | Confirmation Veto |

### Key Stage-0 Architectural Finding
- **`FusionV2-3R` (`fusion_v2_b20_3reader`) wins Stage-I promotion** (`composite = 0.7107` vs `0.7082` baseline): adding `T3-2b` (`FastConv3DStem` `best_ema`) into the shared-teacher collaborator slot at `0.00 s/cube` extra splat cost lifted unseen `PHerc0841` real-sheet `H5B-2` AUROC by **`+4.29 pp`** (`0.5867 -> 0.6296`), lowered blank-sheet `p99` noise across both scrolls (`0.3546 -> 0.3140` on `PHerc1447`, `0.5828 -> 0.5220` on `PHerc0841`), and stayed within `0.0022` of the 2-reader 3D-AUC ceiling (`0.8073` at `13.36 s/cube`).
- **Complementary Dual-Channel Role of `T6-C` (`H6C-3`):** `H6C-3`'s multiplicative epistemic veto slashed blank-sheet `p99` floors by **`> 2.1×`** (`0.3546 -> 0.1641` on `PHerc1447`, `0.5828 -> 0.2657` on `PHerc0841`), reduced `PHerc0841` adaptive air spill by **`-25%`** (`0.0085 -> 0.0064`), and raised Hessian sheet energy to **`0.9563`**, while dropping soft-tail 3D-AUC (`-4.05 pp`) because faint unseen ink where `reader-v3` scores `0.35–0.50` and adapters score `0.05–0.12` gets strongly damped. Consequently, **`FusionV2-3R` is the optimal Stage-I recall/ranking volume**, while **`T6-C` (`H6C-3`) + Epistemic Disagreement serve as high-precision Stage-II confirmation and rogue-spike veto channels**.

---

## 3. Stage 1 — Targeted 6-Window Multi-Reader & Turn-6 Micro-Surface Zoom

All `76` independent `256^3` crops across `6` highest-priority Wave-5 windows (`4` flat-weave candidates + `2` blister/fold controls) were inferred with all 3 reader families, splatted into 5 frozen SHA-256-verified `SparseRibbonVolume` channels, reparameterized onto `1.0 vx` uniform Euclidean arc-length `(z, s)` frames, tracked with strictly CT-only bilateral `T6-A` (`delta_nu_inner`, `delta_nu_mid`, `delta_nu_outer`, `0.37–0.60 s/window`), and scored with `T6-B` (`H5B-3`):

| Window ID | Role | Voxel (`µm`) | Crops (`s/c`) | CT `NCC` | Thick (`vx`) | Weave (`CT`) | W5 `±2 vx` `H5B-2` | W6 `0.5 vx` `Fus3` `H5B-2` | W6 `0.5 vx` `T6-C` `H5B-2` | `H5B-3` | Blister / Fold Pen | Veto Area | `rv3 -> T6-C` `p>=0.5` Cut | `r(rv3, Adp)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0125_W19` | Flat Weave Cand. | `9.362` | `12` (`12.54`) | `0.795` | `3.97` | `0.52` | `0.2657` | `0.0145` | `0.0000` | `0.0000` | `0.60` / `0.44` | `46.7%` | `0.65% -> 0.056%` (`11.7×`) | `0.517` |
| `PHerc1545_W18` | Flat Weave Cand. | `9.362` | `11` (`18.06`) | `0.787` | `3.85` | `0.62` | `0.1998` | `0.0092` | `0.0000` | `0.0000` | `0.59` / `0.55` | `44.8%` | `0.73% -> 0.050%` (`14.4×`) | `0.658` |
| `PHerc1545_W16` | Flat Weave Cand. | `9.362` | `11` (`17.61`) | `0.745` | `3.69` | **`0.73`** | `0.1437` | `0.0043` | `0.0000` | `0.0000` | `0.34` / `0.39` | `53.8%` | `0.46% -> 0.234%` (`2.0×`) | `0.540` |
| `PHerc1447_W6` | Flat / Tear Edge | `8.640` | `17` (`10.97`) | `0.478` | `4.54` | `0.33` | `0.4985` | `0.0379` | `0.0023` | `0.0000` | `0.47` / **`0.69`** | `66.1%` | `0.96% -> 0.261%` (`3.7×`) | `0.674` |
| `PHerc1447_W2` | Fold Control | `8.640` | `16` (`9.20`) | `0.612` | `4.74` | `0.39` | `0.2319` | `0.0036` | `0.0000` | `0.0000` | `0.54` / `0.57` | `58.9%` | `0.53% -> 0.219%` (`2.4×`) | `0.703` |
| `PHerc0826_W1` | Blister Control | `9.362` | `9` (`12.37`) | `0.533` | `3.67` | `0.56` | `0.5143` | `0.0188` | `0.0000` | `0.0000` | `0.58` / `0.64` | **`73.5%`** | `1.21% -> 0.022%` (**`56.0×`**) | `0.584` |

### Honest Paleographic & Visual QA Verdict (All 6 Private 8-Panel Plates Inspected)

Visual inspection of all 6 private 8-panel plates (`CT mid-lamina`, `Wave-5 baseline`, `reader-v3`, `CompassRoPE adapters`, `FusionV2-3R`, `T6-C consensus`, `Disagreement + H5B-3 veto`, and `Central Normal B-scan`) yields an unambiguous, zero-hallucination scientific diagnosis:

1. **Zero Confirmed Greek Letter Strokes in the 6 Audited Wave-5 Windows:** None of the 6 windows displays coherent Greek uncial letterform sequences inside intact papyrus weave. All 6 scored `H5B-3 = 0.0000`, preventing any premature First Letters claim.
2. **Root Cause of Wave-5's High `H5B-2` Scores (`0.144–0.514`) Identified:**
   - **Radial `±2 vx` Max-Projection Thickening:** Comparing Panel 2 (Wave-5 `±2 vx` radial max-projected strip) directly against Panels 3–5 (`0.5 vx` true-normal thin-shell sampling at CT-locked `delta_nu_mid`) reveals a **`13×–64×`** collapse in `H5B-2` across all 6 windows (`0.5143 -> 0.0188` on `PHerc0826_W1`, `0.2657 -> 0.0145` on `PHerc0125_W19`, `0.4985 -> 0.0379` on `PHerc1447_W6`). Thickening thin, obliquely tilted fracture/delamination edges over `±2 vx` previously inflated crack boundaries into stroke-width glowing arcs.
   - **`PHerc0826_W1` (`blister_dome_control`) Exposed as Pure Delamination Rim Artifact:** Wave-5's prominent bright loops (`H5B-2 = 0.5143`) collapse into razor-thin fracture rims in `reader-v3` (`1.21%` active), are largely rejected by independent `CompassRoPE` adapters (`0.16%`, `IoU@0.35 = 0.118`), are crushed **`56.0×`** by `T6-C` (`0.022%`), and receive the highest `H5B-3` artifact veto fraction of all 6 windows (**`73.5%`**, `blister_split_cavity_frac = 51.7%`, `sheet_curvature_p95 = 5.06 mm^-1`).
   - **`PHerc1447_W6` & `PHerc1447_W2` Exposed as Tear-Cavity / Fold-Crease Edges:** Panel 1 mid-lamina CT reveals a prominent dark delamination/tear cavity spanning `PHerc1447_W6` (`fold_halo_penalty = 0.69`, `vetoFrac = 66.1%`) and steep crumpled folds in `PHerc1447_W2` (`fold_halo_penalty = 0.57`, `vetoFrac = 58.9%`). Every remaining dual-reader activation hugs the bright-white folded tear-cavity walls rather than flat papyrus interior.
   - **`PHerc0125_W19`, `PHerc1545_W18`, and `PHerc1545_W16` Confirm Intact Unwritten Papyrus Weave:** Panel 1 CT showcases crisp orthogonal horizontal/vertical papyrus fibers (`subsurface_fiber_weave_score = 0.52–0.73`, `CT NCC = 0.745–0.795`, lamina thickness `3.69–3.97 vx`), confirming that our Stage-II isometric CT-only geometry tracks real Herculaneum sheets cleanly — and that these specific three sub-windows are clean blank papyrus interiors bordered by minor fracture seams (`T6-C` cuts active area `11.7×–14.4×` on `0125_W19` and `1545_W18`).

---

## 4. Recommended Next Phase (Wave 7 — Positive-Ink Calibration & Broad Thin-Shell Scouting)

1. **Real Positive-Ink `H5B-3` & `T6-C` Recall Calibration (`~3–4 CU`):** Before running broader unread scouting, evaluate the exact Wave-6 Stage-II thin-shell (`0.5 vx`) + `H5B-3` + `T6-C` pipeline directly on **real ground-truth positive ink blocks** from `PHerc1447` and `PHerc0841` (`Stage-0` Track-A cubes). That will establish the true positive operating range of `H5B-3` (`lateral_stationarity_score`, `normal_unimodality_score`, `T6-C` threshold) on faint real carbon ink alongside the `0.0000` negative baseline now verified on all 6 Wave-6 windows.
2. **Thin-Shell (`0.5 vx`) `FusionV2-3R` Broad Unread Scouting (Toward \$150K 3D Ink Sprint & \$50K First Letters / `PHerc. Paris. 4` Title):** Replace Wave-5's `±2 vx` radial max-projection with `0.5 vx` true-normal CT-locked `delta_nu_mid` sampling driven by the Stage-0 promoted **`FusionV2-3R` (`13.36 s/cube`)** volume, reserving `T6-C` + Epistemic Disagreement as a high-precision second-pass confirmation filter when scouting undamaged axial bands across `PHerc0125`, `PHerc1447`, `PHerc0358`, `PHerc0211`, `PHerc1203`, and `PHerc. Paris. 4`.
3. **Disclosure Hold:** Per standing rules, all GitHub pushes and selective public Hugging Face mirror creations remain held until **January 1, 2027**; all unread scroll zoom plates stay strictly private.
