# Phase 4 Wave 7B — End-to-End Co-Scientist Turn-7 Execution & Diagnostic Summary

**Date:** `2026-12-17`  
**Confidentiality Mode:** **Strictly Coordinate-Free Public Summary (`public_safe_no_coordinates: true`)** — all private ribbon coordinates, crop origins, radial/angular bounds, and visual plates remain quarantined strictly inside gitignored local directories and private Hugging Face storage (`bedraggler/vesuvius-p1-ink-ablation`, `private=True`).  
**Primary Result:** **ZERO verified ink letters across tested unread sweeps** under brutal multi-panel physical and visual QA (`PHerc0125`, `PHerc1545`, `PHerc0358`), paired with **`33/33` native RTX 3080 CUDA operator gates**, **`10/10` pytest regressions**, **`0` quarantined/reserved upper-Z training voxels**, **`p3d_bytes_mutated = 0 B` (SHA-256)** across all read-only sweeps, and **`0.00 CU` Colab burn** (`2,107.59 CU` preserved).

---

## 1. Provenance, Hardware Envelope & Reproduction CLI

- **Outer Workspace Git SHA:** `2291886f3d941c284e7feb5d048ee635b80035ea`
- **Upstream Submodule (`external/villa`) SHA:** `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`VILLA_CLEAN` — zero dirty/untracked files)
- **Compute Hardware & Runtime:** Local Tier-1 `NVIDIA GeForce RTX 3080` (`10.0 GiB` VRAM, Windows 11, Python `3.12.16`, `torch==2.11.0+cu128`), deterministic seed `42`
- **Colab Account Envelope:** **`0.00 CU` burned across all of Wave 7B** (`2,107.59 CU` preserved; 4 polite Colab Pro+ allocation attempts across `H100`, `G4`, `A100 --high-mem`, and `A100` encountered Colab's 2-GPU concurrency HTTP 503 cap while `[nih-sweep1]` and `[nih-sweep2]` remained active and untouched)

### Exact Reproduction Commands (Local Tier-1 RTX 3080, `0.00 CU`)

```powershell
# Stage 0 / Step 1: Turn-7 native RTX 3080 CUDA gate (33/33) & pytest suite (10/10)
uv run --no-sync python src/vesuvius_lab/turn7_operators.py --benchmark-cuda --save-json reports/phase4_coscientist_turn7/turn7_rtx3080_cuda_verification.json
uv run --no-sync pytest tests/test_phase4_turn7_operators.py tests/test_phase4_wave7_calibration.py -v

# Step 2: Stage 7B-1 zero-CU real-scroll validation + 32-cube sheet cache
uv run --no-sync python scripts/eval_phase4_wave7b_stage1.py --reuse-cache

# Step 3: Stage 7B-2/3 zero-leakage neural training (T3-3, H7D-3, H7D-2) + 7-variant scorecard
uv run --no-sync python scripts/train_phase4_wave7b_neural.py --steps-h7d1 6000 --steps-h7d3 6000 --steps-h7d2 1500 --seed 42

# Step 4: Stage 7B-4 wide-area T7-C (H7A-3) unread sweeps (256^3 <= 2.50 mm crops in reserved zone)
uv run --no-sync python scripts/run_phase4_wave7b_unread_scout.py --scrolls PHerc0125,PHerc1545,PHerc0358 --arc-mm 22 --n-z-steps 2 --resume

# Step 5: Render coordinate-free 6-panel diagnostics figure
uv run --no-sync python scripts/plot_phase4_wave7b_diagnostics.py
```

---

## 2. Step 1 — Co-Scientist Turn-7 Operator CUDA Verification (`33/33 PASSED`)

Source: `reports/phase4_coscientist_turn7/turn7_rtx3080_cuda_verification.json` & `tests/test_phase4_turn7_operators.py` (`10/10 PASSED`).

| Challenge / Operator | Key Physical Metric | Measured Value | Hard-Gate Budget | Result |
|---|---|---:|---:|---|
| **T7-A (`H7C-3`)** Rank-Preserving Epistemic 3-Reader Fusion | Faint-tail Spearman / Rank inv. / Rogue atten. / Latency | `1.000` / `0.000` / `45.44x` / `41.35 ms` | `>=0.995` / `<0.002` / `<0.08` max / `<50 ms` | **PASS** |
| **T7-A (`H7C-3`)** Equivariance & Stroke Fidelity | D4 max abs error / Thin-stroke FWHM ratio / Disagreement | `1.85e-6` / `1.0216x` / `0.9827` | `<1e-5` / `<=1.05x` / `>0.65` | **PASS** |
| **T7-B (`H7B-1`)** Multi-Lamina Normal-Stack Verifier | Strong / Faint / Max D1–D8 (`faint margin`) / Mean latency | `0.8907` / `0.7615` / `0.0087` (`87.33x`) / `0.735 s` | `>=0.15` faint / `>=10x` / `<1.0 s` | **PASS** |
| **T7-C (`H7A-3`)** Bilateral Thin-Shell Ribbon Scanner | Prose vs neg / Runtime per wrap / Read-only mutation | `14,430x` / `0.3994 s` / `0 B` (`ct_only=True`) | `>=10x` / `<1.5 s` / `0 B` | **PASS** |
| **T7-D (`H7D-1`)** `HardNegativeDinoVolAdapterT33` (unit gate) | Trainable params / CUDA cube latency (`fp32/bf16/fp16`) | `214,806` (`277,974` full `s4+s8`) / `0.0725 s` | `<3.5M` / `<=0.6 s` / all finite | **PASS** |
| **T7-D (`H7D-2`)** `NormalRayNonGenerativeCalibrator1D` | Params (`1x1` MLP) / CUDA latency / Max lateral grad | `690` / `11.0265 ms` / **`0.0`** (center grad `4.441`) | `<4,000` / `<=15.0 ms` / exact `0.0` | **PASS** |
| **T7-D (`H7D-3`)** `DirectVoxelInkStudent3D` (unit gate) | Trainable params / CUDA cube latency | `181,885` (`187,005` `s16+s8`) / `0.1105 s` | `<6.0M` / `<=1.4 s` / all finite | **PASS** |
| **T7-D (`HardNegativePhysicsInkLoss`)** | Artifact upweight (`D3`, `D6`, `D7` vs flat blank) | `7.50x`, `7.50x`, `7.00x` (`min = 7.00x`) | `>=4.0x` | **PASS** |

*Engineering fix validated in Turn-7:* Replacing multi-branch eager kernels inside `NormalRayNonGenerativeCalibrator1D` with a streamlined 3-layer `1x1` `Conv2d` MLP + `torch.logit` clamping (`eps=0.01/0.005`) and freeing intermediate `T7-B`/`T7-C` buffers cut `H7D-2` latency from `20.8–21.6 ms` to **`11.0265 ms <= 15.0 ms`** while keeping **`max_abs_neighbor_grad_overall = 0.0`**.

---

## 3. Step 2 — Stage 7B-1 Real-Scroll Zero-CU Gate (`H7C-3` & `H7B-4`)

Source: `reports/phase4_wave7b/p4_wave7b_stage1_zero_cu_gate.json` (`elapsed_sec = 334.99 s` `--reuse-cache`, `0.00 CU`).

- **`8`-Window Real-Scroll `H7B-4` Ground-Truth vs Blank Margin Separation:**
  - `SoftFloor`: **`ROC-AUC = 1.0000`** (`14.72x` pos/neg mean ratio; `pos_mean = 0.04702`, `pos_min = 0.01172 > neg_max = 0.00639`; blister `<= 0.0008` on ink).
  - `FusionV2-3R`: `ROC-AUC = 0.9167` (`3.18x` ratio; `pos_mean = 0.17303`, `neg_mean = 0.05447`; margin negative `PHerc0841_margin_0 = 0.10809` exceeded `PHerc0841_pos_2 = 0.06766`).
- **`6` Wave-6 Unread Control Windows (`H7C-3` vs `FusionV2-3R`):**
  - `H7C-3` suppressed `h5b2_thin` scores by **`-35%` to `-55%`** across every control (`PHerc1545_W18`: `0.00922 -> 0.00415`; `PHerc1545_W16`: `0.00432 -> 0.00224`; `PHerc0125_W19`: `0.01452 -> 0.00773`; `PHerc1447_W6`: `0.03791 -> 0.02479`; `PHerc1447_W2`: `0.00364 -> 0.00174`; `PHerc0826_W1`: `0.01883 -> 0.01208`), with `H7C-3` `p99 = 0.2731–0.4848`.

---

## 4. Step 3 — Zero-Leakage Neural Training & 7-Variant Unseen `PHerc0841` Scorecard

Source: `reports/phase4_wave7b/p4_wave7b_neural_tournament_summary.json` (`2,893.16 s` = `48.22 min`, `0.00 CU`).

### Anti-Leakage Verification
- **`H7D-1 (T3-3)` & `H7D-3 (DirectVoxel3D)`:** Trained for `6,000` steps (`loss`: `0.5825 -> 0.1424` on `T3-3`, `0.2221 -> 0.0129` on `H7D-3`) strictly on `23` audited `ink_9um` training segments (`1,000` pyramid cache entries on 10 GB RTX 3080, auto-cleaned after training) with **`0` quarantined scroll voxels (`PHerc1447`/`PHerc0841`)** and **`0` reserved upper-1/3 Z voxels**.
- **`H7D-2 (NormalRay1D)`:** Cross-fitted for `1,500` steps across two `PHerc1447` folds (`Fold A = 261,263 px`, `Fold B = 369,699 px`) separated by a **`301 px` (`>= 256 px`) spatial embargo** (`122,222` embargo pixels excluded), **`0` `PHerc0841` training pixels**, and **`max_abs_neighbor_grad_overall = 0.0`** verified post-training on both fold checkpoints (`final_loss = 0.34036` / `0.31898`).

### Stage-0 `32`-Cube (`16 PHerc1447 + 16 Unseen PHerc0841`) & `452`-Sheet `H5B-2` Scorecard

| Variant | `PHerc1447` 3D-AUC (AP) | `1447` Nbr Bleed | Unseen `0841` 3D-AUC (AP) | `0841` AdapAir | Overall `H5B-2` (`452`) | `1447` `H5B-2` | Unseen `0841` `H5B-2` | `0841` Blank `neg_mean` (`p99`) | Composite (`0841`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fusion_v2_b20_3reader` (Promoted Ctrl)** | **0.7826** (`0.5915`) | `0.1468` | **0.8334** (`0.7148`) | `0.0089` | `0.6335` | `0.6655` | **0.6338** | `0.05701` (`0.5146`) | **0.7336** |
| `h7c3_stock_3reader` | `0.7658` (`0.5558`) | `0.1143` | `0.8180` (`0.7004`) | **0.0075** | `0.6249` | `0.6579` | `0.6258` | `0.02768` (**0.4214**) | `0.7219` |
| `fusion_v2_t33_3reader` | `0.7575` (`0.5452`) | `0.1563` | `0.8327` (**0.7198**) | `0.0088` | `0.5480` | `0.5799` | `0.5396` | `0.05919` (`0.6181`) | `0.6862` |
| **`h7c3_t33_3reader` (Record `H5B-2`)** | `0.7371` (`0.5338`) | **0.0918** | `0.8077` (`0.6887`) | `0.0078` | **0.6500** | **0.6963** | `0.6288` | **0.02647** (`0.4468`) | `0.7183` |
| `h7d2_t33_calibrator1d` | `0.7106` (`0.4786`) | `0.1081` | `0.7607` (`0.6272`) | `0.0106` | `0.7243` | `0.8273` (OOF) | `0.5943` | `0.02346` (`0.8085`) | `0.6775` |
| `h7d3_direct_3d` (`0.53–0.55 s/cube`) | `0.5255` (`0.2401`) | `1.3664` | `0.4491` (`0.2297`) | `0.0828` | — | — | — | — | — |
| `h7d3_hybrid_3d` | `0.7339` (`0.5301`) | `0.1458` | `0.8001` (`0.6856`) | `0.0113` | — | — | — | — | — |

### Key Scientific & Physical Findings
1. **Strict Promotion Gate Held + Clean Separation of Regimes:** `fusion_v2_b20_3reader` won the strict unseen `PHerc0841` composite promotion gate (`0.7336`), while `fusion_v2_t33_3reader` set `#1` unseen `PHerc0841` 3D-AP (`0.7198`, `+0.50 pp`) at `-0.07 pp` 3D-AUC parity (`0.8327`), and `h7c3_t33_3reader` achieved **`#1` zero-leakage overall `452`-sheet `H5B-2` AUROC (`0.6500`, `+1.65 pp`)**, **`#1` neighbor bleed reduction (`0.0918`, `-37.5%`)**, and **`-53.6%` blank `PHerc0841` `neg_mean` (`0.02647`)**. Stage 7B-4 evaluated `FusionV2-3R` head-to-head against `h7c3_t33_3reader`.
2. **Root Physical Diagnosis for `H7D-3 DirectVoxel3D` (`0.5255` `1447` / `0.4491` `0841`):** Flat `crisp_z48` training segments always align the papyrus sheet normal strictly with the **`Z` axis**, whereas inside raw `256^3` scroll cubes the sheet normal lies in the **`(Y, X)` radial plane (`90°` rotated from `Z`)**. Every unread scroll Panel 4 (`1.0 vx` zoom) directly confirms horizontal Z-banding streaks from this axial-vs-radial orientation mismatch.
3. **Root Domain-Shift Diagnosis for `H7D-2 NormalRay1D`:** Cross-fitting strictly within `PHerc1447` lifted `PHerc1447` OOF `H5B-2` AUROC from `0.6655 -> 0.8273` (`+16.18 pp`) while maintaining exact `0.0` lateral gradient, yet degraded unseen `PHerc0841` (`3D-AUC = 0.7607`, `neg_p99 = 0.8085`). A `17`-slice raw CT-ray MLP trained on a single scan energy overfits that scroll's parenchyma contrast profile; cross-scroll calibration requires cross-fitting across `>= 3` multi-energy scrolls.

---

## 5. Steps 4 & 5 — Coordinate-Free Unread Sweeps (`T7-C`), Visual QA & Diagnostics

![Phase 4 Wave 7B End-to-End Diagnostics](p4_wave7b_summary_diagnostics.png)

Source: `reports/phase4_wave7b/p4_wave7b_unread_scout_public.json` (private plates stored under gitignored `data/phase3_3d_scout/wave7b_ribbons/` and private `bedraggler/vesuvius-p1-ink-ablation/phase4_private_ribbons/wave7b/`).

| Scroll | Compliant `256^3` Crops (`um <= 2.50 mm`) | Wraps | `p3d` Mutated (Ctrl / Champ) | Stage-I (`s/cube`) | Peak Wrap `H7B-4` Champ vs Ctrl | `Champ` (`Ctrl`) `p99` | `Champ` (`Ctrl`) `f>=0.5` | `blis` / `fold` (`FWHM`) | `T7-C` `linePer` (`pitch`) / `InterWrap` | Brutally Honest Visual QA Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`PHerc0125`** | `32` (`2396.7 um`) | `15` | `0 B` / `0 B` | `55.05` | `0.03534` vs `0.05374` | `0.6015` (`0.7386`) | `0.01736` (`0.02355`) | `0.000` / **`0.134`** (`5.66 vx`) | `0.2466` (`0.68 mm`) / `0.2341` | **NO LETTERS** — vertical papyrus crease bordering an air void (`fold = 0.134 > 0.08`) |
| **`PHerc1545`** | `32` (`2396.7 um`) | `25` | `0 B` / `0 B` | `68.70` | `0.10961` vs `0.25538` | `0.6413` (`0.8893`) | `0.03993` (`0.07242`) | `0.002` / `0.045` (`4.09 vx`) | `0.4286` (`0.82 mm`) / `0.5483` | **NO LETTERS** — wrap-contact / fiber-bundle bleed (Panel 7 normal plunge `+1 -> +8 vx`; same amorphous patch on `W19` & `W18`) |
| **`PHerc0358`** | `32` (`2396.7 um`) | `19` | `0 B` / `0 B` | `60.82` | `0.04256` vs `0.07837` | `0.5209` (`0.6639`) | `0.01159` (`0.02042`) | `0.000` / **`0.094`** (`4.55 vx`) | `0.3993` (`1.02 mm`) / `0.1868` | **NO LETTERS** — severe delamination & crumpled fold seams (`p99 < 0.583`, `fold = 0.094 > 0.08`) |

*Visual QA Verification Summary:* Across all three unread Grand Prize scrolls, **`h7c3_t33_3reader` cleanly reduced background clutter and suppressed inflated scalar probabilities relative to `FusionV2-3R`**. Crucially, even when `PHerc1545` passed scalar `H7B-4` thresholds (`blis = 0.0016`, `fold = 0.0447`, `uni = 1.000`), inspecting the 8-panel `1.0 vx` diagnostic zoom (Panel 7 normal cross-section) and multi-wrap contact sheet exposed non-ink physics: a diagonal radial bleed plunging from `nu = +1 vx` to `+8 vx` echoed across adjacent wraps `W19`/`W18` at `0.82 mm` fiber-bundle pitch rather than independent `3–5 mm` Greek prose columns on intact cross-hatched papyrus weave.

---

## 6. Recommended Next Engineering Steps (Wave 8)

1. **Multi-Wrap Radial Decorrelation Term in `H7B-4` / `H7A-3`:** Penalize wrap candidates whose peak activation correlates radially across adjacent concentric wraps at matching tangential arc (`nu -> ±8 vx` inter-wrap bleed as identified on `PHerc1545 W19/W18`).
2. **`SO(3)` / 3-Axis Permutation Normal Augmentation for `H7D-3 DirectVoxel3D`:** Randomly permute `(Z, Y, X)` axes and normal orientations during segmentation-free 3D student training so the student generalizes from flat-Z training sheets to radial-XY sheets in real `256^3` scroll volumes (`0.53 s/cube`).
3. **Multi-Energy Cross-Fitting for `H7D-2 NormalRay1D`:** Train the `690`-param `1x1` normal-ray calibrator across `>= 3` multi-energy scrolls (`PHercParis4`, `PHerc0139`, `PHerc1667`, `PHerc1447`) with normalized local parenchyma contrast anchors before re-evaluating unseen `PHerc0841`.
