# Co-Scientist Turn-9B Companion Research Tournament Brief: `Jan 10, 2027` 3D Ink Sprint `D4`-TTA & Thin-Surface Localization (`T9-E`) + Propagation Phase-Contrast Dipole-Fringe Physics & Cross-Energy Transfer (`T9-F`)

**Project:** Vesuvius Challenge — Herculaneum Micro-CT 3D Ink Detection Sprint (`\$150K` January 10, 2027 — **verify live `scrollprize.org` rules/cutoff before spending major GPU CU**), Monthly Progress Prizes (`\$20K` / mo), and First Letters / `PHerc. Paris. 4` Title (`\$50K` June 25, 2027)  
**Date:** December 19, 2026  
**Companion Brief:** `CO_SCIENTIST_TURN9_BRIEF.md` (**Commission 9A**: `T9-A` multi-band coverage, `T9-B` morphology veto, `T9-C` retrain-vs-hold, `T9-D` scroll-local null-FDR / EVT). Keep **Commission 9B** focused strictly on **inference-time 3D Ink Sprint accuracy (`T9-E`)** and **first-principles CT phase-contrast / cross-energy physics (`T9-F`)**!  
**Workspace Provenance:** Outer commit `2291886f3d941c284e7feb5d048ee635b80035ea` | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`)  
**Compute Envelope:** Local `NVIDIA GeForce RTX 3080` (`10.0 GiB` VRAM, Windows Python `3.12`) + Google Colab Pro+/Ultra `G4` Blackwell (`95.0 GiB` VRAM, Linux Python `3.14`), **`1,933.25 CU` remaining**, `0` active sessions.  
**Attached Context Files Recommended for `Round 9B Co-scientist`:**
- `HANDOFF_PROMPT_TURN9B.md` — Workbench launcher prompt for `Round 9B Co-scientist/Return/`.
- `reports/phase4_wave8/p4_wave8_neural_tournament_summary.json` — Verified `32`-cube scorecard & `marginal_latency_sec_per_cube`.
- `reports/phase4_wave9/SUMMARY.md` & `p4_wave9_5scroll_sweep_public.json` — Wave-9 telemetry and `12/12` empirical false-positive summary.
- `reports/phase4_wave7b/p4_13scroll_habitat_profile_public.json` *(if attached)* — `4 × 8.640 µm / 116 keV` vs `9 × 9.362 µm / 113 keV` radiometry (`body_p50 = 94–128`, `otsu_tau = 80–105`, `body_p99 = 126–169` uint8).
- `external/villa/SCROLL_ANATOMY.md` — Upstream CT contrast, phase-halo, fiber, crackle, and ink physics reference.

---

## 1. Strategic Mandate & Empirical Lessons Grounding Commission 9B

Our `fusion_v2_b20_3reader` champion already satisfies strict `3D Ink Detection` compliance (`<= 2.50 mm` independent `256^3` cubes, zero segmentation input, zero reserved upper-1/3 axial training voxels) and holds **`0.8326` unseen `PHerc0841` `3D-AUC` (`0.7149` `AP`)** alongside `h7c3_t33_3reader` (**`0.8078` `3D-AUC`, lower `neg_sheet_p99 = 0.4493`, lower adaptive air spill `0.0078`**).

Wave 8 & Wave 9 taught us **two rock-solid physical lessons** that motivate **two orthogonal, high-leverage Commission 9B tracks** (both **`0` backbone retraining**, fast to gate on `32` cubes at `0 CU` / `< 5 CU`):
1. **Respect `CompassRoPE`'s Canonical `+Z` Frame (`T9-E`):** Rotating volumes in full `SO(3)` before frozen `DinoVol` (`H8B-3`) collapsed unseen `PHerc0841` from `0.60+` to **`0.3837`** (`nbr_bleed = 0.8036`). However, the **`8`-element planar dihedral group `D4` in `(Y, X)`** (4 in-plane `90°` rotations × 2 reflections, fixing the `+Z` axis strictly!) preserves `CompassRoPE`'s canonical axial orientation! Combined with **rank/log-odds fusion of `FusionV2-b20` + `H7C-3`**, **thin-surface voxel-depth localization sharpness**, and **seam-free 3D Hann/Tukey tile blending**, `D4`-TTA offers a clean, prize-legal accuracy boost for the `Jan 10, 2027` 3D Ink Detection Sprint (`<= 15.0 s/cube` `G4` budget).
2. **Exploit First-Principles X-Ray Propagation Phase-Contrast Physics (`T9-F`):** Across `9/9` Wave-8+9 unread scrolls, almost every non-echo peak fell on either (a) **sharp air/tear/delamination boundaries** (`PHerc0211`, `PHerc0268`, `PHerc0826`, `PHerc1203`, `PHerc0813 W2` tear lip), (b) **fold/contact ridges** (`PHerc0800`, `PHerc1218`, `PHerc1545`), or (c) **isolated high-Z mineral/resin debris** (`PHerc0813 W2`, `PHerc0191 W6`). As documented in `SCROLL_ANATOMY.md` (lines `284–293`), propagation-based X-ray CT produces **paired bright-dark phase-contrast fringes (Fresnel/TIE Laplacian halos)** perpendicular to density step edges (`∂²I/∂n²`), whereas **raised carbon ink / crackle texture** on an intact papyrus face lacks a paired air-cavity negative trough! At the same time, **`8.640 µm / 116 keV`** (`4` scrolls incl. `PHerc1447`) and **`9.362 µm / 113 keV`** (`9` scrolls incl. `PHerc0841`) differ in voxel size (`+8.36%`), X-ray energy (`-3 keV`), effective PSF blur, and `body_p50` (`94–128` uint8, `+36%` spread!).

### 1.1 Non-Negotiable Prize-Compliance & Confidentiality Firewalls
1. **Strictly Prize-Legal Assets:** `AlexSychovUN/atlas-mini-h-allowed`, frozen `scrollprize/g256_compassrope_qknorm_step_781000` (`DinoVol`), `reader-v3`, `T3-2`, `T3-2b`, `T3-3`. **Zero bytes** of `DINOVOL v3 9.6 um`, `jeff-sub8`, or base `Qualzz20/atlas-mini-h`.
2. **3D Ink Detection Rules:** Independent **`<= 2.50 mm` (`256^3`) crops**, **zero segmentation input**, **zero reserved upper-1/3 axial voxels** in training/calibration/pseudo-labeling, **zero tuning on held-out `PHerc0841`**.
3. **Zero Generative Hallucination & Read-Only Safety:** Any `T9-F` dipole-fringe diagnostic or radiometric map must remain **read-only (`0 B` mutation on raw CT & frozen `P_3d`)**, non-generative, and explicitly guarded against stripping genuine faint ink or crackle (`SCROLL_ANATOMY.md` lines `330–337`).
4. **Portability & Confidentiality:** Windows Py `3.12` (`RTX 3080` `10.0 GiB`) + Linux Py `3.14` (`G4` `95.0 GiB`), `try: import resource except ImportError: resource = None`; **zero** raw scroll coordinates, pixel origins, center coordinates, angular bounds, or depth bounds; hold public pushes/mirrors until **January 1, 2027**.

---

## 2. Challenge `T9-E`: `Jan 10, 2027` 3D Ink Sprint Inference Optimization (`D4`-TTA, Thin-Surface Localization & Multi-Model Log-Odds Fusion)

### 2.1 Empirical Baseline (`p4_wave8_neural_tournament_summary.json`)

| Model | `PHerc1447` 3D-AUC / AP | Unseen `PHerc0841` 3D-AUC / AP | `0841` `nbr_bleed` | `0841` `neg_sheet_p99` | `0841` Adap. Air Spill |
|---|---:|---:|---:|---:|---:|
| **`fusion_v2_b20_3reader`** | **`0.7819` / `0.5908`** | **`0.8326` / `0.7149`** | **`0.0`** | `0.5220` | `0.0089` |
| **`h7c3_t33_3reader`** | `0.7364` / `0.5337` | `0.8078` / `0.6896` | **`0.0`** | **`0.4493`** | **`0.0078`** |

### 2.2 Design Questions for Co-Scientist (`H9E-1..3`)
1. **`+Z`-Preserving `D4` Dihedral Test-Time Augmentation (`d4_xy_tta_predict_3d(...)`):**
   - Formulate exact inverse-mapped `D4` inference (`k ∈ {1, 2, 4, 8}` canonical `(Y, X)` views, **strictly fixing `+Z`**, optional fast `4`-view rotation-only vs. `8`-view full dihedral) with **memory-safe chunking** (`<= 8.5 GiB` VRAM on RTX 3080, `<= 15.0 s/cube` total budget on `G4` Blackwell!).
   - Critically analyze **aggregation algebra**: arithmetic mean vs. geometric mean vs. **trimmed/median logit mean** vs. **epistemic-variance-penalized logit** (`mean_logit - lambda * std_logit`) — predicting mathematically which suppresses single-orientation phase-halo / crack artifacts *without* softening genuine thin strokes!
   - Also flag **CompassRoPE directional-bias risk** (does `D4` reflection/rotation ever break learned `RECTO`/`VERSO` fiber anisotropy inside `DinoVol`?) and design an **exact ablation table** (`k=1` vs `k=2` flip-only vs `k=4` rot90 vs `k=8` full `D4`, checking `PHerc1447` first so `PHerc0841` stays strictly zero-tuned!).
2. **Calibrated Rank / Log-Odds Fusion (`fuse_canonical_3d_logits(...)`):**
   - Combine `fusion_v2_b20_3reader` (higher AUC/AP) with `h7c3_t33_3reader` (sharper blank-sheet suppression `0.4493`, lower air spill `0.0078`) — comparing convex logit blend (`w * logit_A + (1-w) * logit_B`), **power/temperature-calibrated probability blend**, and **disagreement-gated product-of-experts (`min` / soft-AND)** specifically targeting `neg_sheet_p99 <= 0.42` AND `PHerc0841` `3D-AUC >= 0.840` / `AP >= 0.725`.
   - Enforce **strict zero-parameter or `PHerc1447`-only calibration** (never fit weights on `PHerc0841`!).
3. **3D Thin-Surface Voxel-Depth Localization & Seam-Free Blending (`sharpen_and_blend_3d_cube(...)`):**
   - Inside a `<= 2.50 mm` (`256^3`) prediction cube, compare **raised-cosine/Hann vs. Gaussian vs. distance-transform window blending** for overlapping sub-tiles, AND test whether a **zero-leakage 1D normal-axis sharpening kernel** (Laplacian-of-Gaussian suppression strictly inside low-gradient background voxels, preserving peak mass!) improves `3D-AUC` / voxel-level `AP` & `elai_adaptive_air_spill` without increasing `nbr_bleed`!

---

## 3. Challenge `T9-F`: Propagation Phase-Contrast Dipole-Fringe Physics Operator & `8.640 ↔ 9.362 µm` Scan-Energy Transfer

### 3.1 Physical & Mathematical Problem Formulation
In synchrotron propagation-based phase-contrast micro-CT (`SCROLL_ANATOMY.md` lines `279–308`), a sharp refractive-index jump $\Delta\delta$ at a papyrus/air interface (tear, crack, delamination gap, outer strip edge) produces a **characteristic bright-dark dipole fringe** along the local interface normal $\hat{n}$ governed by the linearized Transport-of-Intensity Equation (TIE):

$$I_{\text{obs}} \approx \left(I_0 - \frac{\lambda z_{\text{eff}}}{2\pi} \nabla_\perp^2 \phi\right) * G_{\sigma_{\text{PSF}}}$$

Notice the **physical asymmetry** vs. real Herculaneum carbon ink:
- **Air/Tear Phase-Halo Fringe:** Pairs a steep **bright crest** (`I > body_p50`) immediately adjacent to a **deep air trough** (`I < otsu_tau`, `< 0.5 * body_p50`) with antisymmetric / Laplacian-dipole signature along the air-boundary normal (`∂I/∂n` + `∂²I/∂n²` zero-crossing right at the edge).
- **Intact-Sheet Carbon Ink / Crackle:** Sits *on* continuous papyrus parenchyma (`both` lateral sides stay inside intact-body intensity range — no paired macro-air trough at the fringe distance `d_f ~ 25–75 µm`!) and exhibits raised surface texture or subtle micro-crackle without a coherent full-boundary dipole overshoot.
- **High-Z Mineral / Resin Inclusion (`PHerc0813 W2`):** Extreme localized intensity tail (often approaching or exceeding `body_p99 = 126–169` uint8, isotropic 3D core rather than thin `1–4 vx` surface coating!) with strong **ringing/radial symmetric halo** rather than thin planar sheet texture.

### 3.2 Design Questions for Co-Scientist (`H9F-1..3`)
1. **Closed-Form 3D Phase-Contrast Dipole-Fringe Detector (`compute_phase_dipole_fringe_map_3d(...)`):**
   - Derive a **self-contained, GPU-friendly PyTorch 3D operator** that computes continuous `[0, 1]` **dipole-fringe likelihood** (`p_fringe`) and **isotropic high-Z inclusion likelihood** (`p_inclusion`) directly from raw `uint8` CT inside `256^3` (or `128^3`) crops (`<= 50 ms` on `G4` / `<= 250 ms` on RTX 3080, read-only `0 B` mutation!).
   - Parameterize strictly in **physical `µm`** (not fixed voxels!) so fringe-width kernels scale cleanly across **`8.640 µm`** (`4` scrolls) and **`9.362 µm`** (`9` scrolls).
   - Return **safe soft-attenuation weights** (`w_clean = 1 - alpha * max(p_fringe, p_inclusion)`) — **never** modifying raw CT fed into frozen `DinoVol` unless proven via explicit ablation!
2. **`8.640 µm / 116 keV` ↔ `9.362 µm / 113 keV` Physical Radiometric & PSF Transfer (`normalize_scroll_energy_psf_3d(...)`):**
   - Across our 13-scroll profile, **`body_p50` spans `94.0–128.0` uint8 (`+36%`)**, `otsu_tau` spans `80.0–105.0`, and `body_p99` spans `126.0–169.0`!
   - Remember **Wave-8 negative lesson (`H8C-3`):** naive raw-intensity-conditioned MLP calibration **amplified blank-sheet noise** (`neg_sheet_p99 = 0.8304`!).
   - Derive an **exact, zero-learned-parameter, noise-variance-stabilized** CT cross-energy normalization mapping (e.g., robust median/MAD or air-parenchyma two-point affine + optional physical-`µm` isotropic PSF matching from `8.640 -> 9.362 µm`) and quantify explicitly whether it **stabilizes dipole-fringe thresholds and classical ink-texture statistics** across `PHerc1447` (`8.640 µm`) vs `PHerc0841` (`9.362 µm`) without amplifying parenchyma grain!
3. **Diagnostic Safety Gate on Real Inked Scrolls:**
   - Specify exact synthetic phantoms **AND** real `PHerc1447`/`PHerc0841` checks ensuring `p_fringe` and `p_inclusion` hit **`ROC-AUC >= 0.92`** separating phase-halo tear rims & isotropic mineral inclusions from thin raised surface ink **AND** preserve **`>= 95%` mass** on faint flat-sheet carbon ink!

---

## 4. Requested Deliverables for `Round 9B Co-scientist/Return/`

Please place all outputs cleanly inside `Round 9B Co-scientist/Return/`:
1. **`Round_9B_Co_Scientist_Hypothesis_Tournament.md`** — Formal hypotheses (`H9E-1..3`, `H9F-1..3`), TIE/phase-contrast derivation grounded in `SCROLL_ANATOMY.md`, exact `D4`-TTA wall-time / VRAM / `G4` CU table (`k=1,2,4,8`), **pre-commit check list for verifying live `scrollprize.org` `Jan 10` 3D Ink Sprint rules**, and explicit promotion/kill gates!
2. **`turn9b_operators.py`** — Clean, self-contained PyTorch/NumPy reference module implementing:
   - `d4_xy_tta_predict_3d(...)` (`T9-E`, `k ∈ {1,2,4,8}`, exact inverse symmetry, mean/geomean/median/epistemic-logit aggregation)
   - `fuse_canonical_3d_logits(...)` (`T9-E`, convex logit + power-prob + soft-AND PoE fusion)
   - `sharpen_and_blend_3d_cube(...)` (`T9-E`, Hann/Gaussian/distance-transform seam-free blending + optional mass-preserving normal sharpening)
   - `compute_phase_dipole_fringe_map_3d(...)` (`T9-F`, TIE bright-dark dipole + 3D isotropic inclusion likelihoods, `µm`-scaled!)
   - `normalize_scroll_energy_psf_3d(...)` (`T9-F`, two-point air/parenchyma variance-safe affine + `8.640 <-> 9.362 µm` PSF matcher)
   - Realistic synthetic 3D phantoms (TIE air-edge dipole halo, 3D mineral inclusion sphere, thin surface carbon ink, crackle ink, `8.640` vs `9.362 µm` shifted-energy cubes) + optional `--benchmark-cuda` JSON reporter (`turn9b_rtx3080_cuda_verification.json`).
   - Windows Py `3.12` + Linux Py `3.14` compatibility (`try: import resource except ImportError: resource = None`).
3. **`test_phase4_turn9b_operators.py`** — Deterministic `pytest` suite verifying: exact `D4` group equivariance/invariance (`max_err < 1e-5`), `+Z` axis preservation (zero `SO(3)` mixing), seam-free blending (`boundary_step < eps`), `0 B` raw CT & `P_3d` mutation (SHA-256), `p_fringe` & `p_inclusion` vs thin-ink separation (`ROC-AUC >= 0.92`, `>= 95%` faint-ink mass retained), `8.640 vs 9.362 µm` scale invariance, and zero forbidden coordinate keys.

> **Confidentiality Reminder:** Keep all outputs strictly **coordinate-free** (no raw `[z, y, x]` triples, center coordinates, angular bounds, or depth bounds). Never touch `external/villa/` or use disallowed weights.
