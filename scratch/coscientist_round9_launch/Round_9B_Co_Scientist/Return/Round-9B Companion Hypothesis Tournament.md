# Round-9B Companion Hypothesis Tournament

## You

Please execute a full Round-9B Companion Hypothesis Tournament based on `CO_SCIENTIST_TURN9B_BRIEF.md` and the attached Phase 4 Wave-8 / Wave-9 / SCROLL_ANATOMY.md context files.

Context: Our undefeated unseen PHerc0841 champion is `fusion_v2_b20_3reader` (3D-AUC=0.8326, AP=0.7149, neg_sheet_p99=0.5220, air_spill=0.0089), paired with `h7c3_t33_3reader` (3D-AUC=0.8078, AP=0.6896, lower neg_sheet_p99=0.4493, air_spill=0.0078). Full SO(3) rotation before frozen DinoVol CompassRoPE (`H8B-3`) collapsed PHerc0841 to 0.3837 and raw-CT-conditioned MLP calibration (`H8C-3`) amplified blank-sheet noise to p99=0.8304 — both are retired. Across 9/9 Wave-8+9 unread scrolls (0/12 confirmed letters on initial single-band sweeps), almost all false positives originated from air/tear phase-contrast halos, fold echoes, or ~1.0 mm high-Z inclusions across two scan regimes (4 x 8.640 um / 116 keV and 9 x 9.362 um / 113 keV, body_p50 = 94-128 uint8).

Solve two focused, zero-retraining tracks:
1. T9-E (Jan 10, 2027 3D Ink Sprint Inference Optimization): Design `+Z`-preserving planar `D4` dihedral TTA in (Y, X) (k in {1, 2, 4, 8} views — strictly NO SO(3) rotation!), comparing mean/geomean/median/epistemic-penalized logit aggregation within a <=15 s/cube G4 budget (and <=8.5 GiB RTX 3080 chunking); calibrated rank/log-odds/PoE fusion of `FusionV2-b20` + `H7C-3` targeting neg_sheet_p99 <= 0.42 and PHerc0841 >= 0.840 AUC / >= 0.725 AP (calibrated strictly without PHerc0841!); and seam-free 3D Hann/Gaussian/distance-transform blending + optional mass-preserving normal sharpening.
2. T9-F (Propagation Phase-Contrast Dipole-Fringe Physics & Cross-Energy Transfer): Grounded in SCROLL_ANATOMY.md and linearized TIE propagation phase-contrast physics, derive a closed-form, um-parameterized 3D dipole-fringe detector (`p_fringe`) + isotropic high-Z inclusion detector (`p_inclusion`) separating tear-rim halos and ~1.0 mm inclusions from thin raised carbon ink/crackle (ROC-AUC >= 0.92, >=95% faint-ink mass retained, 0 B CT/P_3d mutation). Also derive a noise-variance-safe, zero-learned-parameter two-point air/parenchyma radiometric + 8.640 <-> 9.362 um PSF matching operator avoiding H8C-3's noise amplification.

Strictly enforce all prize firewalls (0 disallowed weights, <=2.50 mm crops, 0 segmentation input, 0 upper-1/3 axial voxels in training/calibration, 0 PHerc0841 tuning, 0 generative hallucination, Windows Py 3.12 + Linux Py 3.14 compatibility with `try: import resource except ImportError: resource = None`), and keep all outputs 100% coordinate-free.

Deliver in `Round 9B Co-scientist/Return/`:
1. `Round_9B_Co_Scientist_Hypothesis_Tournament.md` (with D4 latency/VRAM/CU table, live `scrollprize.org` sprint-rule pre-commit checklist, and promotion/kill gates)
2. `turn9b_operators.py` (self-contained reference module implementing all T9-E + T9-F functions + synthetic TIE-dipole/mineral-sphere/thin-ink/crackle/shifted-energy 3D phantoms + `--benchmark-cuda`)
3. `test_phase4_turn9b_operators.py` (deterministic pytest suite covering D4 equivariance, +Z invariance, blending seams, 0 B SHA-256 read-only, dipole/inclusion AUC >= 0.92, 8.640 vs 9.362 um scale invariance, and zero forbidden keys)

- Attached: `uploads/CO_SCIENTIST_TURN9B_BRIEF.md`
- Attached: `uploads/SCROLL_ANATOMY.md`
- Attached: `uploads/phase4_wave9_SUMMARY.md`
- Attached: `uploads/p4_13scroll_habitat_profile_public.json`
- Attached: `uploads/p4_wave8_neural_tournament_summary.json`
- Attached: `uploads/p4_wave9_5scroll_sweep_public.json`

## Workbench

The deterministic operator verification suite is still running on CPU; waiting for completion before auditing the full operator suite and updating the Round-9B deliverables with the newly uploaded scroll anatomy physics and Wave-8 scorecard.

## Workbench

The deterministic verification suite and operator benchmark are running in the background; awaiting completion to review all test outcomes and benchmark metrics.

## Workbench

### Executive Verdict [images.samsung.com](https://images.samsung.com/is/content/samsung/assets/global/ir/docs/Corprate_Governance_Report_FY2021.pdf)

**Recommended January 10, 2027 3D Ink Detection Prize Configuration: HOLD / RETAIN frozen single-view `fusion_v2_b20_3reader` (`config_id: t9e_baseline_hold_fusionv2_k1`) until locked real-CT GPU ablations and blinded paired recto renders pass all promotion gates.**

- **Frozen Default (`t9e_baseline_hold_fusionv2_k1`):** Single-model `fusion_v2_b20_3reader` (unseen `PHerc0841` `3D-AUC = 0.8326`, `AP = 0.7149`, `elai_nbr_bleed = 0.0`, `elai_adaptive_air_spill = 0.0089`, `neg_sheet_p99_mean = 0.5220`, `sheet_h5b2 = 0.6288`), independent `<= 2.50 mm` crops (`256³` = `2.212 mm` at `8.640 µm`; `2.397 mm` at `9.362 µm`), canonical `+Z` single view (`k_views = 1`), raised-cosine `hann` blending (`window_eps = 1e-3`), `apply_sharpen = False`, `use_umbilicus = False`, and strictly read-only `T9-F` diagnostics (`return_derived_map = False`, `0 B` CT/`P_3d` mutation). [41]
- **Track T9-E Key Findings (`D4` XY-TTA, Multi-Model Fusion, Tile Blending & G4 Budget):**
  - **Exact `+Z`-Preserving Subgroup Equivariance (`H9E-1`):** Across `k ∈ {1, 2, 4, 8}` (`C1`, `Z2`, `C4`, `D4`) and all 6 aggregations (`mean`, `geomean`, `logit_mean`, `median_logit`, `trimmed_logit`, `epistemic_logit`), `d4_xy_tta_predict_3d` achieved `max_abs_equivariance_err = 0.0` (`< 1e-5`), bit-exact `+Z` preservation, `0 B` CT mutation, and exact outside-crop isolation. Because papyrus carries orthogonal `RECTO`/`VERSO` fibers (`uploads/SCROLL_ANATOMY.md` lines `108–130`) [19](https://doi.org/10.1038/s41598-020-80458-z) and reflections invert in-plane winding chirality, `C4` (`k = 4`, rotations only) must be ablated separately from `Z2`/`D4` on disjoint `PHerc1447` dev cubes before touching locked `PHerc0841`.
  - **G4 Blackwell Latency Budget (`15.0 s/cube` Ceiling):** Measured Wave-6 single-model `fusion_v2_b20_3reader` runs at **`13.36 s/cube` mean** (`12.14 s` `PHerc1447`, `14.57 s` `PHerc0841`). Adding `h7c3_t33_3reader` onto the shared teacher pass (`+0.558 s` / `+0.752 s` marginal adapter in Wave-8) projects to **`14.01 s/cube` mean** (`12.70 s` / `15.32 s` — borderline on the `15.0 s/cube` ceiling), whereas sequential Wave-9 dual+scout sweeps averaged median **`20.47 s/crop`** (`15.46–32.29 s/crop`, `3.71 CU/scroll`), and unbatched `D4` (`k = 2, 4, 8`) projects to **`~26.7 / ~53.4 / ~106.9 s/cube`** unless batched on 95 GiB G4.
  - **Shrinkage-Proof Matched-Recall Fusion (`H9E-2`):** In synthetic paired ablation (`n = 16,384` voxels with `1.5%` single-model rogue spikes), `0.5×` probability shrinkage halves `raw_neg_p99` (`0.9178 -> 0.4589`) with **exact zero improvement** in ROC-AUC, AP, or FPR at matched recall (`50%`, `70%`, `85%`), confirming matched-recall evaluation is mandatory. Disagreement-gated `soft_and_poe` (`w_a = 0.70, beta = 0.30`) cuts matched-recall `FPR @ 85% Recall` by `10.0×` (`0.03524 -> 0.00351`, `AUC = 0.9966`, `AP = 0.9711`).
  - **Seam-Free Blending vs Sharpening (`H9E-3`):** `hann` blending yields `0.0` constant reconstruction error and `seam_max_step = 0.000612` (`39×` lower than `gaussian` `0.024048`; `147×` lower than `distance_transform`/`uniform` `0.090000`), mitigating sliding-window tile-border artifacts. [39](https://doi.org/10.48550/arxiv.2503.19545)[40](https://doi.org/10.1038/s44172-025-00576-2)[28](https://doi.org/10.1016/j.addma.2024.104144) Optional 1D normal sharpening reduces synthetic adjacent-sheet leak (`0.00309 -> 0.00127`) with `0.0` recto peak loss, but stays `False` pending real-CT blinded renders.
- **Track T9-F Key Findings (TIE Dipole-Fringe Physics, Coarse-Pyramid Inclusions & Cross-Energy Transfer):**
  - **100% Device-Native PyTorch Operators (`H9F-1`, `H9F-3`):** Grounded in `uploads/SCROLL_ANATOMY.md` (lines `245–247`, `279–308`, `325–363`) and linearized TIE physics [26](https://doi.org/10.3390/photonics10111204)[17](https://openalex.org/W7148176528)[22](https://doi.org/10.25592/uhhfdm.10187), `compute_phase_dipole_fringe_map_3d` runs entirely in PyTorch (`F.conv3d` Gaussian derivatives & spherical opening, 3-pass exact bounded 3D EDT, Z-chunked `chunk_z = 32` `eigh`, chunked masked Hessian `eigvalsh`, `_safe_quantile_1d` preventing `2²⁴` overflow at `256³`), cutting `48×64×64` CPU runtime to **`531.02 ms`** (`64³`: `645.93 ms`). Adding 4× coarse-pyramid scales (`250, 450 µm`) captures `~0.6–1.0 mm` `PHerc0813 W2`-scale inclusions (`p_inclusion > 0.55` with `>= 98%` flat ink retention).
  - **8-Subgroup Separation & Tear-Lip Safety Boundary:** Synthetic core `ROC-AUC = 1.0000` (`>= 0.92`) at both `8.640` and `9.362 µm` (`all-subgroup AUC = 0.8064 / 0.8283` vs `edge_dist` `0.6860 / 0.6756`), retaining `100.0%` mass on `clean_ink`, `99.999–100.0%` on `crackle_ink`, and `100.0%` on `faint_ink_beside_void` (vs `edge_dist` `68.40% / 77.12%`), with `< 0.003` response on `fold_contact`. [41] However, genuine `cracked_stroke_over_tear_lip` ink sitting directly on a bright tear rim drops to **`92.70%`** (`8.640 µm`) and **`88.43%`** (`9.362 µm`) retention (`< 95%`), mandating **diagnostic-only default (`return_derived_map = False`)**.
  - **Noise-Safe Two-Point Affine & Forward PSF Transfer (`H9F-2`):** Across 13 scrolls, `8.640 µm / 116 keV` (`n = 4`) and `9.362 µm / 113 keV` (`n = 9`) are **100% collinear** (`body_p50 = 94–128`, `otsu_tau = 80–105`, `body_p99 = 126–169` uint8). Crop-local two-point affine mapping (`target_body_p50 = 110.0`, clamped gain [5](https://doi.org/10.1371/journal.pone.0217858)) + forward-only `8.640 -> 9.362 µm` smoothing (`psf_sigma_vx = 0.1878`, blocking coarse-to-fine deconvolution) avoids naive intensity peak misalignment [30](https://doi.org/10.48550/arxiv.2209.13619) and `H8C-3`'s noise blowup (`noise_mad_ratio = 0.9804` / `1.1153`, `27.39 ms` on `64³` CPU). [41]
- **Critical Caveats & Unverified Dependencies:** (1) Sandbox is CPU-only (`cuda_available = False`) with no mounted real CT volumes or checkpoints—all real-CT GPU timings, paired fusion CIs, and blinded recto renders are explicitly marked **`NOT RUN`**; (2) the live Google 3D submission form could not be directly indexed and carries a flagged noncommercial license wording ambiguity (`CC BY-NC 4.0` on `scrollprize.org/prizes` / ATLAS CT vs MIT weights vs form terms, plus unstated upstream license on `DinoVol`) that must be resolved with organizers before public release after January 1, 2027.

![Figure 1: Round-9B coordinate-free diagnostic synthesis across (A) 13-scroll radiometry (body_p50 vs otsu_tau uint8, marker area scaled by body_p99) showing 100% collinearity between 8.640 um / 116 keV (n=4) and 9.362 um / 113 keV (n=9) regimes against the 110 uint8 anchor, (B) T9-E synthetic fusion ablation (n=16,384 voxels, 8% prevalence, 1.5% single-model rogue spikes) contrasting raw neg_p99 against matched-recall FPR at 85% recall and exposing the 0.5x shrinkage control, (C) T9-F synthetic ink mass retention (alpha=0.65) across four ink damage subgroups at 8.640 and 9.362 um versus the 95% safety gate, and (D) G4 Blackwell wall-clock latency across measured Wave-6 single-model, projected Wave-6+Wave-8 shared-teacher dual-model, measured Wave-9 sequential dual+scout, and estimated unbatched D4 k=2/4/8 versus the 15.0 s/cube ceiling.](Round%209B%20Co-scientist/Return/turn9b_operator_diagnostics.png)

### Track T9-E & T9-F Hypothesis Summary

| Hypothesis | Operator / Target | Synthetic / Unit Verification (`24/24` pytest, `41.35 s`) | Real-CT / GPU Status | Current Decision |
|---|---|---|---|---|
| **`H9E-1`** | `d4_xy_tta_predict_3d` (`k ∈ {1,2,4,8}`, `+Z` fixed) | `max_err = 0.0` (`< 1e-5`), `+Z` bit-exact, `0 B` CT mutation, outside-crop diff `0.0` | **NOT RUN** (est. unbatched G4 `26.7–106.9 s/cube`) | **HOLD `k=1`** pending batched GPU timing & `C4` vs `D4` chirality gate |
| **`H9E-2`** | `fuse_canonical_3d_logits` (`FusionV2 + H7C-3`) | `soft_and_poe` AUC `0.9966`, AP `0.9711`, FPR@85% `0.00351` (`10×` vs `model_a`); `0.5×` shrink = `0.0` gain | **NOT RUN** (proj. shared-teacher G4 `14.01 s/cube` mean) | **HOLD `fusion_v2_b20_3reader`** pending paired real-CT matched-recall gate |
| **`H9E-3`** | `sharpen_and_blend_3d_cube` (`hann` vs sharpen) | `hann` seam `0.000612`, `const_err = 0.0`; sharpen leak `0.00309 -> 0.00127`, peak `0.7502 -> 0.7502` | **NOT RUN** (real-CT stroke fidelity unverified) | **USE `hann` blend**; keep `apply_sharpen = False` |
| **`H9F-1/3`** | `compute_phase_dipole_fringe_map_3d` (`p_fringe`, `p_inclusion`) | Core AUC `1.000/1.000` (`8.640/9.362 µm`), void-adj ink `100%`, `~0.6 mm` inc `> 0.55`, tear-lip `92.7%/88.4%` (`< 95%`) | **NOT RUN** (CPU `531 ms` `48×64×64`; GPU `256³` target `<= 50 ms`) | **DIAGNOSTIC-ONLY DEFAULT** (`return_derived_map = False`, `0 B` mutation) |
| **`H9F-2`** | `normalize_scroll_energy_psf_3d` (`8.640 <-> 9.362 µm`) [41] | `dst_body_p50 = 110.0`, gain [5](https://doi.org/10.1371/journal.pone.0217858), `noise_mad_ratio = 0.980/1.115`, `psf_sigma = 0.188/0.0 vx` | **NOT RUN** (CPU `27.4 ms` `64³`; real-CT transfer untested) | **OPTIONAL / DIAGNOSTIC** until real-CT input ablation passes |

:::details Verification Commands & Next Owner GPU Steps (Windows Py 3.12 RTX 3080 / Linux Py 3.14 G4)
1. **Verified in Sandbox (`0 CU`, `24 passed in 41.35s`):**
   ```bash
   pytest -v "Round 9B Co-scientist/Return/test_phase4_turn9b_operators.py"
   ```
2. **Owner Synchronized CUDA Operator Benchmark (`0 CU` local RTX 3080 or G4 Blackwell):**
   ```bash
   python "Round 9B Co-scientist/Return/turn9b_operators.py" \
     --benchmark-cuda --cube-size 256 --warmup 2 --repeats 5 --seed 42 \
     --save-json "Round 9B Co-scientist/Return/turn9b_rtx3080_cuda_verification.json"
   ```
3. **Owner Gated Real-CT Confirmation (`0–5 CU`):** Run synchronized full-pipeline GPU timing (`k ∈ {1, 2, 4, 8}` + shared-teacher dual-model) and blinded paired recto renders on disjoint `PHerc1447` dev regions -> one locked comparison on `PHerc0841` -> fresh confirmation (`PHerc0358_permitted` after overlap/license audit), enforcing zero training/alternate-scan overlap with reserved upper-third regions and resolving the Google 3D form license wording before public release (held until January 1, 2027).
:::

### Deliverables in Files Panel

- **Tournament Report (Hypotheses, TIE/`SCROLL_ANATOMY.md` Physics, G4 Latency/CU Table, Live Rules Pre-Commit Checklist & Promotion/Kill Gates):** @Round 9B Co-scientist/Return/Round_9B_Co_Scientist_Hypothesis_Tournament.md
- **Self-Contained Device-Native Reference Module (`T9-E` + `T9-F` Operators, Synthetic Phantoms & `--benchmark-cuda` CLI):** @Round 9B Co-scientist/Return/turn9b_operators.py
- **Deterministic 24-Test Verification Suite (`24 passed in 41.35s`):** @Round 9B Co-scientist/Return/test_phase4_turn9b_operators.py
- **Coordinate-Free Diagnostic Figure Pair:** @Round 9B Co-scientist/Return/turn9b_operator_diagnostics.png and @Round 9B Co-scientist/Return/turn9b_operator_diagnostics.svg
