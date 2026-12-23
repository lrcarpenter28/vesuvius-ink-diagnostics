# Commission 9B Research Tournament Report: 3D Ink Detection Inference Optimization (`T9-E`) & Propagation Phase-Contrast Physics (`T9-F`)

**Date:** December 19, 2026  
**Target Prize:** Vesuvius Challenge — `$150,000` 3D Ink Detection Prize (Deadline: **January 10, 2027, 11:59 p.m. Pacific**)  
**Workspace Revision:** Outer commit `2291886f3d941c284e7feb5d048ee635b80035ea` | Upstream `ScrollPrize/villa` `431ad96f5dd924a397c47aa257e92afa0ccd26b3` (`clean`, unmodified)  
**Retraining Budget:** `0` backbone retraining (`0` fine-tuning steps)  
**Confidentiality & Coordinate Hygiene:** Strictly **coordinate-free** (`0` raw scroll coordinates, voxel origins, center coordinates, angular bounds, or depth bounds); public pushes and mirrors remain held until **January 1, 2027**.

---

## 1. Executive Verdict & Recommended Prize Inference Configuration

**Recommendation for the January 10, 2027 3D Ink Detection Prize: HOLD / RETAIN the frozen single-view baseline `fusion_v2_b20_3reader` (`config_id: t9e_baseline_hold_fusionv2_k1`) until locked real-CT GPU experiments pass the blinded readable-text and matched-recall gates.**

- **Frozen Recommended Configuration (`t9e_baseline_hold_fusionv2_k1`):**
  - **Model:** `fusion_v2_b20_3reader` alone (`model_b = None`), holding unseen `PHerc0841` `3D-AUC = 0.8326`, `AP = 0.7149`, `elai_nbr_bleed = 0.0`, `elai_adaptive_air_spill = 0.0089`, `neg_sheet_p99_mean = 0.5220`, `sheet_h5b2 = 0.6288`, `promoted_composite = 0.7307` (`uploads/p4_wave8_neural_tournament_summary.json`).
  - **Crop & Scope:** Single 3D CT crop `<= 2.50 mm` per side (`256^3` = `2.212 mm` at `8.640 µm`; `2.397 mm` at `9.362 µm`), fixed weights, identical inference settings across all scrolls, `use_umbilicus = False`, zero external segmentation, zero meshes during inference, zero scroll-wide statistics, zero scroll IDs, zero adaptive per-scroll parameters, and zero Commission 9A discovery logic.
  - **Views & Blending:** `k_views = 1` (canonical `+Z` orientation), `window_type = "hann"` (`window_eps = 1e-3`, strictly positive simple weighted blending across neighboring tile predictions), `apply_sharpen = False`.
  - **T9-F Policy:** `t9f_modify_p3d = False` (`return_derived_map = False`, diagnostic output only; `0 B` mutation on raw CT and frozen `P_3d`).
- **Why Promotion of `D4`-TTA (`k > 1`), Dual-Model Fusion, 1D Sharpening, or `T9-F` Filtering Remains OPEN / HOLD:**
  1. **Zero Real-CT GPU Execution in Sandbox:** This workbench environment is CPU-only (`Linux-4.19.0-gvisor-x86_64`, `Python 3.12.16`, `PyTorch 2.15.0+cpu`, `cuda_available = False`) without mounted real CT volumes, model checkpoints, or paired per-cube predictions. All algebraic invariants, synthetic ablations, device-native PyTorch equivalence checks, coarse-pyramid `~0.6 mm` inclusion checks, and **`24/24` deterministic unit tests passed** (`pytest` exit `0`, `41.35 s`), but real-CT readable-text renders, paired region-grouped CIs, and full-pipeline GPU timings are **NOT RUN**.
  2. **Exact G4 Blackwell Latency Budget (`15.0 s/cube` Ceiling):** Combining Wave-6 (`uploads/p4_wave6_gate_summary.json`) and Wave-8 (`uploads/p4_wave8_neural_tournament_summary.json`) G4 Blackwell measurements, single-model `fusion_v2_b20_3reader` runs at **`13.36 s/cube` mean** (`12.14 s` on `PHerc1447`, `14.57 s` on `PHerc0841`). Adding the `h7c3_t33_3reader` adapter onto the **shared teacher pass** (`+0.558 s` `PHerc1447` / `+0.752 s` `PHerc0841`) yields a projected **`14.01 s/cube` mean** (`12.70 s` / `15.32 s` — sitting right at the `15.0 s/cube` ceiling), whereas sequential Wave-9 dual+scout sweeps ran at median **`20.47 s/crop`** (`15.46–32.29 s/crop`, `77.44 min` across `210` crops), and unbatched `D4` (`k = 2, 4, 8`) scales linearly to **`~26.7 / ~53.4 / ~106.9 s/cube`** unless GPU-measured batching on `95 GiB` G4 compresses per-view wall time.
  3. **T9-F Tear-Lip Safety Boundary:** Even after physically separating lateral-tear TIE fringes from inter-wrap air gaps, adding 4× coarse-pyramid scales (`250, 450 µm`) for `~0.5–1.0 mm` `PHerc0813 W2`-scale inclusions, and restricting 3D Hessian scoring to bright candidates (`auc_core = 1.0000` at both `8.640` and `9.362 µm`; `100.0%` mass retention on `clean_ink`, `crackle_ink`, and `faint_ink_beside_void`), genuine `cracked_stroke_over_tear_lip` ink directly on a bright tear rim drops to **`92.70%`** retained at `8.640 µm` and **`88.43%`** at `9.362 µm` (below the `>= 95%` safety gate). Thus `T9-F` must remain strictly **diagnostic-only by default**.

![Figure 1: Round-9B coordinate-free diagnostic synthesis across (A) 13-scroll radiometry (body_p50 vs otsu_tau uint8, marker area scaled by body_p99) showing 100% collinearity between 8.640 um / 116 keV (n=4) and 9.362 um / 113 keV (n=9) regimes against the 110 uint8 anchor, (B) T9-E synthetic fusion ablation (n=16,384 voxels, 8% prevalence, 1.5% single-model rogue spikes) contrasting raw neg_p99 against matched-recall FPR at 85% recall and exposing the 0.5x shrinkage control, (C) T9-F synthetic ink mass retention (alpha=0.65) across four ink damage subgroups at 8.640 and 9.362 um versus the 95% safety gate, and (D) G4 Blackwell wall-clock latency across measured Wave-6 single-model, projected Wave-6+Wave-8 shared-teacher dual-model, measured Wave-9 sequential dual+scout, and estimated unbatched D4 k=2/4/8 versus the 15.0 s/cube ceiling.](turn9b_operator_diagnostics.png)

---

## 2. Prize Readiness Checklist, Asset Ancestry Audit & Workspace Inventory

### 2.1 Live Rules & Submission Form Check (Accessed: December 19, 2026)

| Check Item | Source / URL | Access Date & Status | Verified Rule / Finding | Action / Dependency |
|---|---|---|---|---|
| **Open Prizes Page** | `https://scrollprize.org/prizes` | **2026-12-19 — VERIFIED** | `$150,000` 3D Ink Detection Prize; deadline **January 10, 2027, 11:59 p.m. Pacific**. Single `<= 2.5 mm` crop; fixed weights & identical settings across all scrolls; no external segmentation/meshes/cross-crop context. Exception 1 (umbilicus — **omitted here**); Exception 2 (simple weighted blending across neighboring predictions). Reserved = highest-z third of each 8–9 µm 2027 Grand Prize volume + any alternate scan of same physical region. Target: `>= 10` consecutive letters on 1 line or 2 consecutive lines in `>= 5` reserved regions. Open release of code, weights, and training data by deadline (page permits `CC BY-NC 4.0`). | Freeze single-crop `<= 2.50 mm` inference and retain `k=1` baseline until real-CT blinded paired renders pass. |
| **3D Submission Form** | `https://docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA/viewform` | **2026-12-19 — OPEN (NOT DIRECTLY INDEXED)** | Direct Google Form text could not be fetched from sandbox web index. Per `uploads/TURN9_REVIEW.md`, the form requests a GitHub repository and its **license wording differs from the prize page regarding noncommercial terms**. | **UNVERIFIED DEPENDENCY:** Owner must open form directly and resolve noncommercial license wording with organizers before public release. |
| **Monthly Progress Prize** | `https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform` | **2026-12-19 — NOTED (OUT OF 9B SCOPE)** | Cutoff December 31, 2026 11:59 p.m. PT (`2027-01-01 02:59 a.m.` Indianapolis). Do **not** break the January 1, 2027 disclosure hold without explicit owner authorization. | Keep all public pushes/mirrors held until January 1, 2027. |
| **Blind Recovery Reference** | `https://github.com/l-pommeret/PHerc0358-first-letters` | **2026-12-19 — NOTED (EVAL ONLY)** | Published blind recovery on `PHerc0358` (meshes + control images). Per `uploads/TURN9_REVIEW.md`, use strictly as **offline evaluation reference** subject to region/license checks; never import weights or feed meshes into 3D inference. | Owner privately checks whether prior `PHerc0358` band overlapped published passage (`yes/no/unknown` only). |

### 2.2 Approved Asset Provenance, Exclusion & License Audit

**Eligibility Principle:** A checkpoint filename or Hugging Face repository name does **not** certify prize eligibility. Every weight, teacher, label source, and training physical region (including alternate scans of the same physical scroll region) must be verified before submission.

| Asset | Role | Observed Provenance (2026-12-19) | License / Provenance Ambiguity | Audit Status |
|---|---|---|---|---|
| `AlexSychovUN/atlas-mini-h-allowed` | Permitted ink teacher / model component | HF commit `8ac49132a135fdc6af692a25621360b4dda76c97` (`25.7M` params); trained on `ATLAS-15k` (`fabd0c5`) stated to exclude reserved upper-third slices. | Model card declares **MIT** for code/weights, while noting underlying CT data behind ATLAS is **CC BY-NC** — directly affected by the 3D form vs prize page license discrepancy. | **CONDITIONAL** (resolve CC BY-NC vs form wording + independently verify `ATLAS-15k` region coordinates against all alternate scans of reserved physical regions). |
| `scrollprize/g256_compassrope_qknorm_step_781000` (`DinoVol`) | Frozen 3D self-supervised backbone | Referenced in project brief and `atlas-mini-h-allowed` card as upstream Vesuvius backbone. | **No explicit license stated upstream** on the checkpoint card; exact pretraining volume/slice manifest not locally audited in this sandbox. | **FLAGGED AMBIGUITY** (owner must confirm organizer acceptance of `DinoVol` pretraining slices & license for 3D prize). |
| `reader-v3`, `T3-2`, `T3-2b`, `T3-3` (`fusion_v2_b20_3reader`, `h7c3_t33_3reader`) | Local adapters / 3-reader heads | `uploads/p4_wave8_neural_tournament_summary.json` records `23` train segments, `0` quarantined scroll voxels, `0` reserved upper-third voxels, `301 px` `PHerc1447` embargo (`122,214` excluded pixels), `0` `PHerc0841` train pixels. | Training-region coordinate list and alternate-scan overlap check (same physical region in different scans) are **not present in sandbox**; calibration/pseudo-label absence must be audited on full local training scripts. | **OPEN OWNER AUDIT** (generate private training-region coordinate list for organizers; verify zero alternate-scan overlap and zero pseudo-label leakage). |
| `DINOVOL v3 9.6 um`, `jeff-sub8`, base `Qualzz20/atlas-mini-h` | **PROHIBITED / EXCLUDED** | `0 B` referenced or used in Commission 9B code or configurations. | Disallowed under project compliance firewall. | **EXCLUDED (VERIFIED IN 9B CODE)** |

### 2.3 Actual Workspace, Telemetry & Hardware Inventory

| Category | Available in Sandbox (`2026-12-19`) | Missing / Unmounted (Marked `NOT RUN` / `OPEN`) |
|---|---|---|
| **Briefs, Physics & Reviews** | `uploads/CO_SCIENTIST_TURN9B_BRIEF.md`, `uploads/SCROLL_ANATOMY.md` (`364` lines, read in full), `uploads/TURN9_REVIEW.md`, `uploads/phase4_wave8_SUMMARY.md`, `uploads/phase4_wave9_SUMMARY.md`, `uploads/SUMMARY.md` | None for Turn-9B documentation; literature claims additionally grounded via project claims log (`read_claims_csv`). |
| **Scorecards & Telemetry** | `uploads/p4_wave8_neural_tournament_summary.json` (G4 Blackwell `94.97 GiB`, `32`-cube scorecard, `n=453` sheet H5B2, marginal latencies), `uploads/p4_wave6_gate_summary.json` (G4 Blackwell component timings: `shared_teacher_adp`, `reader_v3`, `t6c_consensus`, `fusion_v2_b20_3reader` total), `uploads/p4_wave7b_neural_tournament_summary.json` (RTX 3080 reference), `uploads/p4_wave9_5scroll_sweep_public.json` (5 scrolls × 42 crops = 210 crops on G4), `uploads/p4_13scroll_habitat_profile_public.json` (13 scrolls) | Per-cube raw prediction tensors (`P_3d` for `fusion_v2_b20_3reader` & `h7c3_t33_3reader`) required for real-CT paired fusion & region-grouped CIs. |
| **Real CT & Model Weights** | None (synthetic 3D phantoms & `AsymmetricSurrogate3D` only) | All real CT Zarr volumes (`PHerc1447`, `PHerc0841`, `PHerc0358`, 12 unread scrolls), `DinoVol` / `atlas-mini-h-allowed` / `fusion_v2_b20_3reader` / `h7c3_t33_3reader` weights, paired per-cube prediction caches, human-labeled real damage examples. |
| **Compute Hardware** | **Sandbox:** `Linux-4.19.0-gvisor-x86_64`, `Python 3.12.16`, `PyTorch 2.15.0+cpu`, `NumPy 2.3.5`, `SciPy 1.18.1`, `pytest 9.2.0`, `cuda_available = False` | **Owner Local:** `RTX 3080` (`10.0 GiB`, Windows Py `3.12`). **Owner Cloud:** Colab `G4` Blackwell (`94.97 GiB` / `95.0 GiB`, Linux Py `3.14`, `1,933.25 CU` remaining). Neither GPU is accessible from this sandbox. |

---

## 3. Pre-Registered Measurement Protocol & Blinded Development Proxy

Before running any GPU comparison, evaluation criteria and stop rules are frozen as follows:

1. **Primary Endpoint — Blinded Paired Recto Renders (Readable Text on Correct Sheet):**
   - Render each held-out physical passage for Candidate vs Baseline at a **fixed recto slab thickness** (e.g., `±2` voxels around the offline reference mesh surface, fixed linear intensity mapping anchored on baseline or fixed `[0.0, 1.0]` probability scale — never auto-stretched differently per model).
   - **Randomize left/right presentation (`A/B` blinded)** per passage with deterministic seed; include matched **blank-sheet controls** (known uninked papyrus) and **adjacent-sheet (`±1` wrap) controls** on the same crops.
   - **Offline Mesh Discipline:** Use meshes **strictly after** 3D cube predictions are fixed and saved; zero mesh input enters inference.
   - **Recorded Blinded Metrics (per independent physical region):**
     - `readable_run_max_letters`: longest consecutive legible Greek letter run on one line or across two consecutive lines (organizer target benchmark: `>= 10` consecutive letters on 1 line or 2 consecutive lines in `>= 5` reserved regions).
     - `reader_agreement`: inter-rater agreement across `>= 2` blinded readers (Cohen's κ / Krippendorff's α on pairwise preference and legibility grade).
     - `adjacent_sheet_bleed_ratio`: mean/p95 ink response on `±1` adjacent-wrap control relative to target recto sheet.
     - `depth_localization_fwhm_vx`: normal-axis full-width at half-maximum of predicted ink peak along the true recto surface.
2. **Disjoint Region Splits & Anti-Leakage Discipline:**
   - **Development / Selection Set:** Permitted, non-reserved `PHerc1447` regions **strictly disjoint** from all training segments (verify `>= 301 px` spatial embargo AND zero overlap with alternate scans of training or reserved upper-third regions before fitting/selecting any parameter). All operator choices (`k_views`, aggregation, fusion weights, blending window, sharpening toggle) are **frozen** on this development set.
   - **Previously Reviewed Locked Comparator (`PHerc0841`):** `PHerc0841` has already informed prior model selection (`0.8326` AUC / `0.7149` AP). Run **one locked comparison only**; never adjust weights, thresholds, or hyperparameters based on `PHerc0841`.
   - **Fresh Independent Confirmation Set:** Designate an independent non-overlapping confirmation set prior to unblinding — specifically (a) a permitted, non-reserved known-text passage such as the `PHerc0358` blind recovery region (`l-pommeret/PHerc0358-first-letters`, contingent on confirming zero overlap with reserved upper-third and training data) plus (b) strictly held-out, never-inspected physical regions of `PHerc1447` separated by `>= 2.50 mm` from all dev/train crops. **If no fresh independent confirmation set is available before submission, all `PHerc1447`/`PHerc0841` improvements must be labeled strictly `EXPLORATORY`.**
3. **Statistical Unit & Matched-Recall Diagnostics:**
   - **Independent Units:** Compute paired differences (`Delta = Candidate - Baseline`) and `95%` cluster-bootstrap / sign-flip confidence intervals grouped by **independent physical region (`n_regions`) or scroll (`n_scrolls`)** — **never** treat correlated 3D voxels as independent replicates.
   - **Matched-Recall Thresholded Evaluation:** Compare Precision, FPR, air spill, and negative-sheet bleed at **matched ink recall** (`Recall ∈ {0.50, 0.70, 0.85}` on positive recto ink masks) so uniform probability shrinkage (`p -> 0.5 * p`) cannot artificially improve `neg_sheet_p99` or air spill.
4. **Frozen Acceptable Limits & Stop Rules (Hold Baseline Immediately If Triggered):**
   - **Hard Hold Gate 1 (Readability):** Any degradation in blinded readable-letter run length, reader preference (`win_rate < 50%` or net regression on any inked passage), or visible stroke fragmentation -> **HOLD baseline**.
   - **Hard Hold Gate 2 (Sheet Localization):** Any statistically non-trivial increase in adjacent-sheet bleed (`Delta nbr_bleed > +0.005`), depth FWHM broadening (`> +0.25 vx`), or matched-recall FPR regression at `85%` recall -> **HOLD baseline**.
   - **Hard Hold Gate 3 (Engineering Budget):** Full-pipeline measured latency `> 15.0 s/cube` on G4 Blackwell (`<= 8.5 GiB` peak VRAM on RTX 3080) -> **HOLD `k=1` baseline**.
   - **Hard Hold Gate 4 (Missing Evidence):** If real-CT paired tests have not been executed -> **LEAVE PROMOTION OPEN and HOLD baseline**.

---

## 4. Challenge `T9-E`: Isolating 3D Inference Effects (Zero Retraining)

### 4.1 `H9E-1`: `+Z`-Preserving Planar Dihedral `D4` Test-Time Augmentation (`d4_xy_tta_predict_3d`)

- **Physical & Architectural Rationale:** Wave-8 (`uploads/p4_wave8_neural_tournament_summary.json`, `h8b3_so3_direct_3d`) demonstrated that arbitrary `SO(3)` rotations before frozen `DinoVol` (`CompassRoPE`) collapse `PHerc1447` to `0.4245` (`elai_nbr_bleed = 0.8036`) and unseen `PHerc0841` to **`0.3837`** (`AP = 0.1893`, `elai_adaptive_air_spill = 0.1949`) because axial rotary positional embeddings encode a canonical `+Z` scroll axis. While end-to-end `SO(3)`/`O(3)`-equivariant 3D architectures can learn pose-robust volumetric features during training [1](https://doi.org/10.59275/j.melba.2024-7189), zero-retrain inference on a frozen `CompassRoPE` backbone must strictly preserve `+Z` and restrict test-time symmetries to the 8-element planar dihedral group $D_4$ acting only on $(Y, X)$:
  - $k=1$: $C_1 = \{e\}$ (identity baseline).
  - $k=2$: $Z_2 = \{e, r_x\}$ (identity + specified $X$-reflection; valid order-2 subgroup).
  - $k=4$: $C_4 = \{e, \rho_{90}, \rho_{180}, \rho_{270}\}$ (four $(Y, X)$ rotations; valid order-4 subgroup).
  - $k=8$: $D_4 = C_4 \rtimes Z_2$ (all four rotations $\times$ two reflections; full order-8 dihedral group).
- **Subgroup Equivariance Theorem (Deterministic Execution):** Even when a learned single-view model $f$ is **not** $D_4$-equivariant (which must never be assumed), the full symmetrized predictor
  $$\bar{f}_G(X) = \operatorname{Agg}_{g \in G}\!\left(g^{-1}\, f(g \cdot X)\right)$$
  is **exactly $G$-equivariant** ($\bar{f}_G(h \cdot X) = h \cdot \bar{f}_G(X)$ for every $h \in G$) whenever $G \in \{C_1, Z_2, C_4, D_4\}$ is a valid subgroup, $g^{-1}$ is the exact inverse view transform, execution is deterministic, and $\operatorname{Agg}$ is permutation-invariant (accumulated in `float64` to eliminate floating-point associativity drift).
- **CompassRoPE Directional-Bias Risk (`RECTO`/`VERSO` & Fiber Chirality):** As established in `uploads/SCROLL_ANATOMY.md` (lines `108–130`), manufactured papyrus sheets carry approximately perpendicular `RECTO` (lengthwise / ideally circumferential) and `VERSO` (crosswise / ideally axial) fiber families [2](https://doi.org/10.1038/s41598-020-80458-z), and local bending or breakage can tilt sheets without swapping `RECTO`/`VERSO` identity. Reflections ($r_x$ in $Z_2$ and $D_4$) reverse in-plane handedness in $(Y, X)$ (inverting spiral winding chirality around the umbilicus) and can expose directional bias if `DinoVol` or `reader-v3` learned chirality-dependent cues from training scrolls. Consequently, **`k = 4` ($C_4$, orientation-preserving rotations only) MUST be ablated separately from `k = 2` ($Z_2$) and `k = 8` ($D_4$)** on `PHerc1447` development cubes before any view subset is promoted.
- **Aggregation Algebra Predictions:**
  - `mean` / `logit_mean`: variance-reducing linear/log-odds average; `O(1)` streaming memory (no stacked view tensor, keeping peak RTX 3080 VRAM equal to `k = 1`).
  - `geomean`: penalizes single-view near-zero misses more strongly than `mean`, suppressing one-orientation bright spikes while staying `O(1)` streaming.
  - `median_logit` / `trimmed_logit`: robust against 1–2 single-orientation crack/halo outliers on $k \in \{4, 8\}$, using CPU-offloaded view storage (`chunk_z` supported to cap VRAM `<= 8.5 GiB`).
  - `epistemic_logit` ($\mu_\ell - \lambda \sigma_\ell$, default $\lambda = 0.5$): explicitly penalizes orientation-unstable phase fringes without softening orientation-consistent ink strokes via streaming Welford online variance; must be evaluated strictly at matched ink recall because subtracting $\lambda \sigma_\ell$ shifts all logits downward (analogous to confidence miscalibration under distribution shift [3](https://doi.org/10.1007/s10618-024-01014-1)[4](https://doi.org/10.48550/arxiv.2310.17159)).
- **Verified Algebraic & Isolation Results (`turn9b_cpu_verification.json` + `24`-test `pytest`, Seed `42`):**
  - **Asymmetric Inverse Mapping & Exact `+Z` Preservation:** On an asymmetric rectangular tensor `(D=7, H=11, W=13)`, all 8 $D_4$ views inverted bit-identically (`max_abs_err = 0.0`), all 8 views on a square `(7, 11, 11)` slice were pairwise distinct, and every $z$-slice was a bit-identical multiset permutation of the original slice $z$ (`z_axis_preserved = True`).
  - **Single-View Non-Equivariance vs Symmetrized Subgroup Equivariance:** The `AsymmetricSurrogate3D` fixture intentionally violated single-view rotation equivariance (`single_view_err > 1e-2`), whereas all symmetrized predictors (`k ∈ {1, 2, 4, 8}` across all 6 aggregations `mean`, `geomean`, `logit_mean`, `median_logit`, `trimmed_logit`, `epistemic_logit`) achieved **`max_abs_equivariance_err = 0.0`** (`< 1e-5`), `ct_bytes_mutated = 0`, and bit-identical output when every voxel outside the crop in a parent volume was mutated to `255.0`.
  - **Real-CT Status:** **NOT RUN** (requires GPU execution of frozen `fusion_v2_b20_3reader` across `k ∈ {1, 2, 4, 8}` on permitted `PHerc1447` dev cubes).

### 4.2 `H9E-2`: Calibrated Multi-Model Fusion (`fuse_canonical_3d_logits`) & Shared 9A/9B Config

- **Verified Wave-8 Real-CT Single-Model Baselines (`uploads/p4_wave8_neural_tournament_summary.json`, G4 Blackwell, `n = 16` cubes/scroll, `n = 453` sheets):**

| Wave-8 Model (G4 Blackwell, Real CT) | `PHerc1447` 3D-AUC / AP | Unseen `PHerc0841` 3D-AUC / AP | `0841` `nbr_bleed` | `0841` `neg_sheet_p99` | `0841` Adap. Air Spill | `0841` `sheet_h5b2` | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **`fusion_v2_b20_3reader`** | **`0.7819` / `0.5908`** | **`0.8326` / `0.7149`** | **`0.0`** | `0.5220` | `0.0089` | **`0.6288`** | **CHAMPION (HOLD)** |
| **`h7c3_t33_3reader`** | `0.7364` / `0.5337` | `0.8078` / `0.6896` | **`0.0`** | **`0.4493`** | **`0.0078`** | `0.6212` | **FUSION PARTNER** |
| `h8c3_t33_calibrator1d_v2` | `0.6836` / `0.4249` | `0.7486` / `0.5864` | `0.0` | `0.8304` *(blowup)* | `0.0102` | `0.5758` | **RETIRED** |
| `h8b3_so3_direct_3d` | `0.4245` / `0.1936` | `0.3837` / `0.1893` | `null` (`0.8036` on `1447`) | N/A | `0.1949` | N/A | **RETIRED** |

- **Precondition Before Estimating Fusion Cost:** Before running or costing dual-model fusion on any crop, verify that both `fusion_v2_b20_3reader` and `h7c3_t33_3reader` predictions exist for the **exact identical `(Z, Y, X)` input crop** (enforced in `fuse_canonical_3d_logits` via strict shape/non-null checks). Post-hoc calibration parameters (temperature scaling $T_A, T_B$ and convex weight $w_A$) [5](https://doi.org/10.48550/arxiv.2209.09641)[3](https://doi.org/10.1007/s10618-024-01014-1) may only be fit on disjoint `PHerc1447` development regions — **never** on `PHerc0841`.
- **Synthetic Paired Fusion & Shrinkage-Control Ablation (`turn9b_cpu_verification.json`, `n = 16,384` simulated voxels, `8%` positive prevalence + `1.5%` single-model rogue spikes on `model_a` only, `w_a = 0.70`, `disagreement_beta = 0.30`):**

| Fusion Method (Simulation) | ROC-AUC (0–1) | AP (0–1) | Raw `neg_p99` (prob) | Prec @ 50% R | FPR @ 50% R | Prec @ 70% R | FPR @ 70% R | Prec @ 85% R | FPR @ 85% R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `model_a` (FusionV2-like) | 0.9732 | 0.6317 | 0.9178 | 0.7179 | 0.01676 | 0.7339 | 0.02166 | 0.6730 | 0.03524 |
| `shrunk_model_a_0p5x_control` | 0.9732 | 0.6317 | **0.4589** *(halved!)* | **0.7179** *(0 gain)* | **0.01676** | **0.7339** | **0.02166** | **0.6730** | **0.03524** |
| `convex_logit` (`w_a=0.70`) | 0.9907 | 0.8696 | 0.7189 | 0.8396 | 0.00815 | 0.8260 | 0.01259 | 0.8190 | 0.01603 |
| `power_prob` (`w_a=0.70`) | 0.9926 | 0.9201 | 0.6668 | 0.9684 | 0.00139 | 0.8406 | 0.01133 | 0.8147 | 0.01649 |
| `model_b` (H7C-3-like) | 0.9924 | 0.9561 | 0.4196 | 0.9984 | 0.00007 | 0.9901 | 0.00060 | 0.9383 | 0.00477 |
| `soft_and_poe` (`w_a=0.70, beta=0.30`) | **0.9966** | **0.9711** | **0.4117** | 0.9969 | 0.00013 | 0.9762 | 0.00146 | **0.9538** | **0.00351** |

- **Key Scientific Finding:** `shrunk_model_a_0p5x_control` halves `raw_neg_p99` (`0.9178 -> 0.4589`) yet yields **exact zero improvement** in ROC-AUC, AP, Precision, or FPR at every matched recall (`50%`, `70%`, `85%`), proving that raw `neg_sheet_p99` alone is gameable and matched-recall evaluation is mandatory. Where `model_a` suffers single-model rogue spikes, `soft_and_poe` cuts FPR at `85%` recall by `10.0×` (`0.03524 -> 0.00351`). On real CT, `h7c3_t33_3reader` has lower single-model AUC/AP than `fusion_v2_b20_3reader`; whether real-CT errors are complementary enough to reach `PHerc0841 >= 0.840` AUC / `>= 0.725` AP and `neg_sheet_p99 <= 0.42` is **NOT RUN**.
- **Frozen Fusion Configuration Shared with Commission 9A (`get_frozen_fusion_config`):**
  - Default active production config: `t9e_baseline_hold_fusionv2_k1` (`fusion_v2_b20_3reader` alone).
  - Frozen candidate specs for locked GPU ablation (zero `PHerc0841` tuning): `t9e_candidate_convex_logit_w070` (`w_a=0.70, T_a=1.0, T_b=1.0`) and `t9e_candidate_soft_and_poe_w070_b030` (`w_a=0.70, beta=0.30`).

### 4.3 `H9E-3`: Seam-Free Tile Blending vs Optional 1D Normal Sharpening (`sharpen_and_blend_3d_cube`)

- **Isolation Protocol:** 3D tile blending (`hann`, `gaussian`, `distance_transform`, `uniform`) and optional 1D normal-axis sharpening (`apply_sharpen = True/False`) are evaluated **independently** before combining winners. Because sliding-window inference and zero-padding near tile borders induce boundary discrepancies and tile-edge bias in 3D CT networks [6](https://doi.org/10.48550/arxiv.2503.19545)[7](https://doi.org/10.1038/s44172-025-00576-2)[8](https://doi.org/10.1016/j.addma.2024.104144), raised-cosine Hann tapering with a strictly positive floor (`window_eps = 1e-3`) suppresses interior-face border glow while guaranteeing positive weight sums everywhere under Exception 2 (simple weighted blending of overlapping neighboring crop predictions).
- **Synthetic Seam, Constant Reconstruction & Leakage Ablation (`turn9b_cpu_verification.json`, two overlapping `32×48×32` tiles over a `32×48×48` sheet volume with `+0.18` interior-face border glow):**

| Blending Window (Simulation) | Constant Recon Max Err (prob) | Min Weight Sum (dimensionless) | Seam Max Step (prob) | Adj-Sheet Leak Blend-Only (prob) | Adj-Sheet Leak Blend+Sharpen (prob) | Leak Non-Increasing? | Recto Peak Blend-Only -> +Sharpen (prob) |
|---|---:|---:|---:|---:|---:|:---:|---:|
| **`hann` (Recommended)** | **0.000000** | `2.40e-08` (`> 0`) | **0.000612** | **0.003094** | **0.001272** | `True` | `0.75019 -> 0.75019` |
| `gaussian` | 0.000000 | `3.50e-03` (`> 0`) | 0.024048 | 0.005140 | 0.003310 | `True` | `0.75224 -> 0.75224` |
| `distance_transform` | 0.000000 | `2.18e-02` (`> 0`) | 0.090000 | 0.005388 | 0.003552 | `True` | `0.75239 -> 0.75239` |
| `uniform` | 0.000000 | `1.00e+00` (`> 0`) | 0.090000 | 0.010399 | 0.008570 | `True` | `0.75750 -> 0.75750` |

- **Interpretation & Real-CT Status:** `hann` reduces boundary seam step by `39×` vs `gaussian` and `147×` vs `distance_transform`/`uniform` while maintaining `0.0` constant reconstruction error and strictly positive weight sums. Optional 1D normal sharpening reduces synthetic adjacent-sheet leakage (`0.00309 -> 0.00127`) with `0.0` peak loss, **but** remains `apply_sharpen = False` in the frozen baseline until real-CT blinded paired renders confirm it does not clip thin real strokes or mis-estimate normals on crumpled sheets (**NOT RUN**).

### 4.4 Full-Pipeline Latency, Peak VRAM & G4 Compute-Unit (CU) Accounting (`k = 1, 2, 4, 8`)

**Strict Accounting Rule:** Marginal adapter timings (`t33_adapter_marginal = 0.558 s` `PHerc1447` / `0.752 s` `PHerc0841` on G4 Blackwell; `10.78 / 13.24 s/cube` on RTX 3080) are **never** substituted for full end-to-end pipeline inference (`DinoVol` + `atlas-mini-h-allowed` shared teacher `8.194 / 10.555 s` + `reader_v3` `0.711 / 0.866 s` + consensus `0.146 / 0.199 s` + view transforms + tile blending, measured in `uploads/p4_wave6_gate_summary.json`).

| View Config / Pipeline Stage | Evidence Class | Hardware & Batch Size | Warmup / Repeats | Measured or Projected Latency (`s / 256^3 cube`, unless noted) | Peak Allocated VRAM / RAM | G4 CU Basis (`CU / 42-crop scroll`) | Engineering Gate Status (`<= 15.0 s/cube` G4, `<= 8.5 GiB` RTX 3080) |
|---|---|---|---|---|---|---|---|
| **Wave-6 Single Model (`fusion_v2_b20_3reader`, `k=1`)** | **Real CT Measurement (Prior)** (`p4_wave6_gate_summary.json`) | G4 Blackwell (`94.97 GiB`), `B=1` | `n=16` cubes/scroll | **`13.36 s/cube` mean** (`12.14 s` `PHerc1447`, `14.57 s` `PHerc0841`; teacher `8.19/10.56 s`, `reader_v3` `0.71/0.87 s`) | Not in public JSON (`<= 8.5 GiB` RTX 3080 target) | `~2.42 CU/scroll` *(est. proportional)* | **PASSES `15.0 s/cube` G4 target** |
| **Shared-Teacher Dual-Model (`FusionV2 + H7C-3`, `k=1`)** | **Component Projection** (`W6` total + `W8` `t33_adapter_marginal`) | G4 Blackwell (`94.97 GiB`), `B=1` | `W6` + `W8` `n=16` cubes/scroll | **Proj. `14.01 s/cube` mean** (`12.70 s` `PHerc1447`, `15.32 s` `PHerc0841`; `+0.558/+0.752 s` marginal adapter) | **NOT RUN** (shared teacher cache keeps VRAM close to `k=1`) | `~2.54 CU/scroll` *(est.)* | **BORDERLINE PASS (`14.01 s` mean vs `15.0 s` ceiling; verify on GPU)** |
| **Wave-9 Sequential Dual+Scout (`FusionV2` + `H7C-3`, `k=1`)** | **Real CT Measurement (Prior)** (`p4_wave9_5scroll_sweep_public.json`) | G4 Blackwell (`94.97 GiB`), `B=1` | `5` scrolls × `42` crops (`210` crops, `77.44 min`) | **Median `20.47 s/crop`** (`min 15.46` `PHerc0826`, `max 32.29` `PHerc1218`, incl. Stage-00 + ribbon/zoom) | Not logged in public JSON | **`3.71 CU/scroll`** (`18.55 CU` / 5 scrolls = `0.0883 CU/crop`) | **EXCEEDS `15.0 s/cube` when running 2 models + scouting sequentially** |
| **Surrogate CPU Timing (`k=1 / 2 / 4 / 8`, `64^3`)** | **Simulation — Surrogate Only** (`turn9b_cpu_verification.json`, `seed=42`) | Sandbox CPU (`PyTorch 2.15.0+cpu`), `B=1` | `2` warmup / `5` repeats | Median `6.91 / 14.09 / 20.61 / 37.87 ms`; p95 `8.15 / 15.81 / 22.05 / 41.13 ms` | `0.0023–0.0042 MiB` Python alloc | `0 CU` (sandbox) | Verifies sub-linear view-transform overhead; **NOT DinoVol latency** |
| **Full Pipeline `D4` `k=1` (Single Model)** | **PENDING / NOT RUN** | RTX 3080 & G4 Blackwell, `B=1` | Req: `>= 2` warmup, `>= 5` sync repeats | **NOT RUN** (Wave-6 G4 anchor: `13.36 s/cube` mean) | **NOT RUN** (Target `<= 8.5 GiB` RTX 3080) | **NOT RUN** | **HOLD `k=1` pending synchronized GPU benchmark** |
| **Full Pipeline `D4` `k=2` (`Z2` flip)** | **Estimate (Linear Unbatched) / NOT RUN** | RTX 3080 & G4 Blackwell, `B=1` | Req: `>= 2` warmup, `>= 5` sync repeats | **Est. `~26.72 s/cube`** G4 (`2 × 13.36 s`, unbatched); **NOT RUN** | **NOT RUN** (`O(1)` streaming keeps VRAM `≈ k=1`) | **Est. `~4.8–7.4 CU`** | **PROJECTED FAIL on `15.0 s/cube` G4 unless batched (`B=2` on 95 GiB)** |
| **Full Pipeline `D4` `k=4` (`C4` rot90)** | **Estimate (Linear Unbatched) / NOT RUN** | RTX 3080 & G4 Blackwell, `B=1` | Req: `>= 2` warmup, `>= 5` sync repeats | **Est. `~53.44 s/cube`** G4 (`4 × 13.36 s`, unbatched); **NOT RUN** | **NOT RUN** (`O(1)` streaming or CPU-offloaded median) | **Est. `~9.7–14.8 CU`** | **PROJECTED FAIL on `15.0 s/cube` G4** |
| **Full Pipeline `D4` `k=8` (Full `D4`)** | **Estimate (Linear Unbatched) / NOT RUN** | RTX 3080 & G4 Blackwell, `B=1` | Req: `>= 2` warmup, `>= 5` sync repeats | **Est. `~106.88 s/cube`** G4 (`8 × 13.36 s`, unbatched); **NOT RUN** | **NOT RUN** (`O(1)` streaming or CPU-offloaded median) | **Est. `~19.4–29.7 CU`** | **PROJECTED FAIL on `15.0 s/cube` G4 (`> 7×` budget)** |

---

## 5. Challenge `T9-F`: Phase-Contrast Dipole-Fringe & Cross-Regime Transfer

### 5.1 First-Principles Physics: Propagated Intensity vs Reconstructed 3D CT & `SCROLL_ANATOMY.md` Grounding

In synchrotron propagation-based phase-contrast micro-CT (`uploads/SCROLL_ANATOMY.md` lines `279–308`), free-space Fresnel propagation of an exit wave across a sharp refractive-index jump $\Delta\delta$ (tear, crack, delamination cavity, or strip boundary) produces bright-dark interference fringes governed in the near-field limit by the linearized Transport-of-Intensity Equation (TIE) [9](https://doi.org/10.3390/photonics10111204):
$$I_{\text{obs}}(\mathbf{r}_\perp, z_{\text{eff}}) \approx \left(I_0(\mathbf{r}_\perp) - \frac{\lambda z_{\text{eff}}}{2\pi}\nabla_\perp^2 \phi(\mathbf{r}_\perp)\right) * G_{\sigma_{\text{PSF}}}$$

**Critical Distinction:** Our 3D inputs are **reconstructed tomographic CT volumes** $V(z, y, x)$ (`uint8`), **not** raw 2D propagated radiographs $I_{\text{obs}}$. As explicitly warned in `uploads/SCROLL_ANATOMY.md` (lines `279–287`), CT intensity is a reconstructed image value—not a direct mass-density measurement or material label—and phase-shift halos around material boundaries arise from the imaging process rather than additional papyrus material. Relating the 2D projection TIE dipole to a 3D bright-dark overshoot in $V(z, y, x)$ requires six explicit assumptions, each of which can break on real charred Herculaneum scrolls:

1. **Weak-Scattering & Single-Material Linearization:** Single-distance uniqueness and linear Laplacian edge enhancement hold only in the weak-scattering limit around $\delta - i\beta = 0$ and homogeneous $\delta/\beta$ ratios [10](https://doi.org/10.1088/0266-5611/31/6/065003); heterogeneous carbon/mineral/resin interfaces violate homogeneity.
2. **Short Propagation Distance (First-Order TIE):** The TIE relies on a first-order Taylor expansion in propagation distance $z_{\text{eff}}$ [9](https://doi.org/10.3390/photonics10111204); strong multi-fringe Fresnel ringing violates the single bright-dark dipole model.
3. **Tomographic Linearity Without Phase-Retrieval Over-Blurring:** Filtered back-projection (FBP) maps projection-domain 2D Laplacian fringes to 3D normal-direction edge overshoots [11](https://doi.org/10.1107/s0909049512029731), whereas Paganin FFT-TIE phase retrieval suppresses high spatial frequencies and alters residual fringe profiles depending on discrete Fourier filtering near Nyquist [12](https://doi.org/10.1088/2040-8986/abbab9)[9](https://doi.org/10.3390/photonics10111204). Moreover, fiber cellular scattering and scan blur can merge nearby structures so that voxel size is not equal to effective resolution (`uploads/SCROLL_ANATOMY.md` lines `289–293`, `302–308`).
4. **Monochromaticity / Negligible Beam Hardening:** Polychromatic beam hardening distorts phase-fringe amplitude and shift [13](https://doi.org/10.1364/oe.25.024690), producing bright cupping unrelated to pure refraction.
5. **Non-Uniqueness of Bright CT Voxels & Ink Physics (`SCROLL_ANATOMY.md` lines `245–247`, `325–363`):** Herculaneum carbon-based inks provide intrinsically weak X-ray absorption contrast against carbonized papyrus (`SCROLL_ANATOMY.md` lines `330–333`) [14](https://openalex.org/W7148176528)[2](https://doi.org/10.1038/s41598-020-80458-z)[15](https://doi.org/10.25592/uhhfdm.10187); trace Ca/Al/Mg/Sr/Pb generally fail to create direct CT intensity contrast [16](https://doi.org/10.1371/journal.pone.0215775) (though localized lead admixtures remain possible in specific fragments [17](https://doi.org/10.1016/j.culher.2019.07.007)). Instead, carbon ink manifests primarily via subtle 3D structural micro-texture, slight surface relief, or crackle (`SCROLL_ANATOMY.md` lines `334–337`) [18](https://doi.org/10.1163/9789004444805_005)[14](https://openalex.org/W7148176528)[16](https://doi.org/10.1371/journal.pone.0215775)[19](https://doi.org/10.48550/arxiv.1602.08071), while embedded foreign mineral grains or debris (`SCROLL_ANATOMY.md` lines `245–247`) and compressed/folded windings (`lines 205–266`) create non-ink contrast. Because no single intensity or distance cue is diagnostic alone (`lines 339–363`), `p_fringe` and `p_inclusion` are treated strictly as **geometric-radiometric diagnostic hypotheses**, never composition classifiers.
6. **Exact Collinearity of Energy, Voxel Spacing, and Scroll Identity:** Across all 13 catalog scrolls (`uploads/p4_13scroll_habitat_profile_public.json`), the two scan regimes are **100% collinear**:
   - **`8.640 µm` / `116 keV` (`n = 4` scrolls, `256^3 = 2.212 mm`):** `PHerc0268` (`body_p50=122`, `otsu=103`, `p99=160`), `PHerc0800` (`105`, `92`, `137`), `PHerc1218` (`128`, `105`, `169`), `PHerc1447` (`110`, `92`, `137`).
   - **`9.362 µm` / `113 keV` (`n = 9` scrolls, `256^3 = 2.397 mm`):** `PHerc0125` (`103`, `83`, `131`), `PHerc0191` (`113`, `94`, `145`), `PHerc0211` (`116`, `95`, `155`), `PHerc0257` (`120`, `90`, `147`), `PHerc0358` (`104`, `94`, `145`), `PHerc0813` (`105`, `90`, `133`), `PHerc0826` (`94`, `80`, `126`), `PHerc1203` (`109`, `92`, `141`), `PHerc1545` (`117`, `92`, `146`).
   - **Consequence:** Because `voxel_um`, `scan_kev`, reconstruction filtering, and scroll preservation co-vary 1-to-1, **no empirical comparison can isolate the pure effect of X-ray energy (`116` vs `113 keV`) or claim exact PSF deconvolution from voxel spacing alone.**

### 5.2 `H9F-1` & `H9F-3`: Device-Native PyTorch Lateral-Tear Dipole & Multi-Scale 3D Inclusion Diagnostics (`compute_phase_dipole_fringe_map_3d`)

- **100% Device-Resident PyTorch Design (Physical-`µm` Parameterized, Crop-Local, Zero SciPy Round-Trips):**
  - **Sheet-Normal Projection (Resolving Inter-Wrap vs Lateral-Tear Conflation):** Every normal papyrus sheet sits `~30–50 µm` from the inter-wrap air gap along the sheet normal $\hat{n}_{\text{sheet}}$. A naive isotropic 3D air distance (`edge_dist`) penalizes healthy ink adjacent to inter-wrap gaps or lateral voids. Our operator computes separable 3D Gaussian derivatives (`F.conv3d`), 3D spherical macro-air opening (`macro_air_open_um = 24.0 µm`), exact 3-pass separable bounded 3D Euclidean distance transform (`_bounded_edt_3d_torch`), and Z-chunked (`chunk_z = 32`, capping RTX 3080 `eigh` VRAM on `256^3`) smoothed structure-tensor normals $\hat{n}_{\text{sheet}}$ (`sigma_win = 85 µm`), projecting the air-mask gradient into the **in-plane lateral tangent space** $\mathbf{g}_{\text{lat}} = \mathbf{g}_{\text{air}} - (\mathbf{g}_{\text{air}} \cdot \hat{n}_{\text{sheet}})\hat{n}_{\text{sheet}}$. A dipole fringe (`p_fringe`) fires only when a voxel shows a positive crest above parenchyma paired with a deep macro-air trough at `(fringe_dist_um + 6 µm) / voxel_um` (`fringe_dist_um = 28.0 µm`) along $-\hat{\mathbf{g}}_{\text{lat}}$ AND opposing lateral curvature ($\partial^2 I / \partial n_{\text{lat}}^2 < 0$).
  - **Multi-Scale Candidate-Masked 3D Isotropic Inclusion (`p_inclusion`) Including `~0.5–1.0 mm` Pyramid:** Evaluates chunked masked 3D Hessian eigenvalues $(\lambda_1, \lambda_2, \lambda_3)$ across compact grain scales `inclusion_radii_um = (32, 56, 90, 125) µm` (respecting minimum multi-voxel curvature kernel radii [8](https://doi.org/10.1016/j.addma.2024.104144)) PLUS a **4× avg-pooled coarse pyramid** (`coarse_inclusion_radii_um = (250, 450) µm`, active when `min(D,H,W) >= 32` and `min_extent_um >= 2.2 * r_um`) to capture `PHerc0813 W2`-scale (`~0.5–1.0 mm`) dense inclusions strictly on bright candidate voxels (`>= body_p50 + 3.0 * MAD`) using the negative-definite blobness ratio $|\lambda_1| / |\lambda_3|$ so planar `fold_contact` ridges and 2D surface ink do not trigger. Uses `_safe_quantile_1d` subsampling to avoid PyTorch's `2^24` `torch.quantile` tensor-size crash on `256^3` CUDA volumes.
  - **Mandatory Read-Only Default:** `return_derived_map = False` by default; both raw CT and frozen `P_3d` are verified bit-for-bit untouched via SHA-256 (`0 B` mutated).

- **Synthetic 8-Subgroup Method Ablation at `8.640 µm` and `9.362 µm` (Verbatim from `turn9b_cpu_verification.json`, `48×64×64` cubes, `alpha_attenuate = 0.65`, `seed = 42`):**

| Scan Scale & Method (Simulation) | Core AUC (`fringe+inc` vs `clean+crackle`) | All-Subgroup AUC (incl. `fold` vs all 4 ink) | `clean_ink` Retention (%) | `crackle_ink` Retention (%) | `faint_ink_beside_void` Retention (%) | `cracked_stroke_over_tear_lip` Retention (%) |
|---|---:|---:|---:|---:|---:|---:|
| **`8.640 µm` — `none`** | 0.5000 | 0.5000 | 100.00% | 100.00% | 100.00% | 100.00% |
| **`8.640 µm` — `edge_dist` (baseline)** | 1.0000 | 0.6860 | 100.00% | 100.00% | **68.40%** *(FAIL)* | **40.66%** *(FAIL)* |
| **`8.640 µm` — `p_fringe` only** | 0.7510 | 0.6227 | 100.00% | 100.00% | 100.00% | 92.70% |
| **`8.640 µm` — `p_inclusion` only** | 0.8335 | 0.7256 | 100.00% | 100.00% | 100.00% | 99.99% |
| **`8.640 µm` — `combined`** | **1.0000** | **0.8064** | **100.00%** | **100.00%** | **100.00%** | **92.70%** *(< 95%)* |
| **`9.362 µm` — `none`** | 0.5000 | 0.5000 | 100.00% | 100.00% | 100.00% | 100.00% |
| **`9.362 µm` — `edge_dist` (baseline)** | 1.0000 | 0.6756 | 100.00% | 100.00% | **77.12%** *(FAIL)* | **40.54%** *(FAIL)* |
| **`9.362 µm` — `p_fringe` only** | 0.7853 | 0.6254 | 100.00% | 100.00% | 100.00% | 88.43% |
| **`9.362 µm` — `p_inclusion` only** | 0.8012 | 0.7416 | 100.00% | 100.00% | 100.00% | 99.96% |
| **`9.362 µm` — `combined`** | **1.0000** | **0.8283** | **100.00%** | **100.00%** | **100.00%** | **88.43%** *(< 95%)* |

- **Per-Subgroup Mean Diagnostic Scores (`combined`, Simulation, `8.640 µm` / `9.362 µm`):**
  - `blank_weave` (`n = 3,072 / 3,072` ROI voxels): `0.0000 / 0.0000`.
  - `clean_ink` (`n = 936 / 861`): `0.0000 / 0.0000`.
  - `crackle_ink` (`n = 882 / 807`): `0.0000 / 0.00002` (`retention = 100.00% / 99.999%`).
  - `faint_ink_beside_void` (`n = 396 / 396`): **`0.0000 / 0.0000`** (vs `edge_dist` `0.4862 / 0.3521` — cleanly eliminates void-proximity collateral damage).
  - `fold_contact` (`n = 600 / 600`): **`0.0015 / 0.0026`** (`mean_p_fringe = 0.0000`, proving bright fold geometry alone does not trigger `p_fringe` or `p_inclusion`).
  - `tie_air_dipole_fringe` (`n = 320 / 360`): **`0.7329 / 0.7886`** (`p95 = 0.9819 / 0.9729`).
  - `isolated_inclusion` (`n = 461 / 341`): **`0.7213 / 0.7564`** (`p95 = 0.9997 / 0.9996`).
  - **Coarse-Pyramid `~0.6 mm` (`PHerc0813 W2`-Scale) Inclusion Check (`pytest`, `128^3` synthetic volume):** Verified `p_inclusion > 0.55` on `~0.6 mm` diameter spheres at both `8.640` and `9.362 µm` while retaining `>= 98%` flat-sheet ink mass.
  - `cracked_stroke_over_tear_lip` (`n = 294 / 252`): **`0.1123 / 0.1780`** (`p95 = 0.5872 / 0.6297`) — partial overlap occurs specifically where genuine ink physically sits atop a bright phase-fringe lip (`0..22 µm` from the tear edge).
- **Critical Decision from `H9F-1` / `H9F-3`:** Even in idealized phantoms, a stroke physically crossing a bright tear lip drops to `92.70%` / `88.43%` retention under `combined` attenuation (vs `40.66%` / `40.54%` under `edge_dist`). Consequently, **no automatic attenuation of `P_3d` is approved for prize inference.** `compute_phase_dipole_fringe_map_3d` ships strictly as a **read-only diagnostic overlay** (`return_derived_map = False`) and offline QA/9A analysis aid. Real-CT evaluation on independently labeled damage subgroups is **NOT RUN**.
- **Device-Native PyTorch CPU Timing (`turn9b_cpu_verification.json`):** `48×64×64` median **`531.02 ms`**, p95 **`549.72 ms`** (down from `873.57 ms` prior SciPy implementation); `64^3` median **`645.93 ms`**, p95 **`688.05 ms`**, peak Python alloc `0.0221 MiB`. GPU `256^3` target (`<= 50 ms` G4, `<= 250 ms` RTX 3080) is **NOT RUN**.

### 5.3 `H9F-2`: Variance-Safe Cross-Regime Transfer (`normalize_scroll_energy_psf_3d`)

- **Wave-8 Negative Lesson (`H8C-3`):** Learned intensity-conditioned calibration (`h8c3_t33_calibrator1d_v2`) amplified blank-sheet noise on unseen `PHerc0841` (`neg_sheet_p99_mean = 0.8304` vs `0.5220`, dropping `3D-AUC` to `0.7486`), and naive max/Z-score normalizations misalign intensity peaks across scans [20](https://doi.org/10.48550/arxiv.2209.13619).
- **Crop-Local Two-Point Affine + Approximate Forward PSF Matching:** Computes crop-local robust air (`air_p50`) and parenchyma (`body_p50`, `body_mad`) anchors strictly inside the `<= 2.50 mm` crop (`prize_legal = True`), maps `air_p50 -> 0.0` and `body_p50 -> 110.0` with **strictly clamped gain** $g \in [0.75, 1.15]$ (`min_gain = 0.75`, `max_gain = 1.15` — bounding `noise_mad_ratio` so parenchyma grain cannot blow up), and applies forward isotropic Gaussian smoothing (`psf_match_factor = 0.45`) **only** when transferring finer -> coarser (`8.640 -> 9.362 µm`, $\sigma_{\text{approx}} \approx 0.1878\text{ vx}$). Coarser -> finer (`9.362 -> 8.640 µm`) **prohibits deconvolution** (`psf_sigma_vx_applied = 0.0` + warning) to prevent high-frequency noise amplification. Any invocation passing external scroll-wide anchors (`scroll_anchors != None`) is automatically flagged **`prize_legal = False`** with a `NON_PRIZE_LEGAL` warning.
- **Verified Simulation Results (`turn9b_cpu_verification.json`, `seed = 42`):**
  - `8.640 -> 9.362 µm`: `prize_legal = True`, `src_body_p50 = 114.68 -> dst_body_p50 = 110.00`, `gain = 0.9661`, `noise_mad_ratio = 0.9804`, `psf_sigma_vx = 0.1878`, `ct_bytes_mutated = 0`.
  - `9.362 -> 9.362 µm`: `prize_legal = True`, `src_body_p50 = 101.43 -> dst_body_p50 = 110.00`, `gain = 1.0974`, `noise_mad_ratio = 1.1153` (`<= 1.15`), `psf_sigma_vx = 0.0`, `ct_bytes_mutated = 0`.
  - **Operator Timing (`64^3` CPU):** median **`27.39 ms`**, p95 **`29.61 ms`**.
- **Real-CT Transfer Status:** **NOT RUN** (must be tested as a separate input-ablation arm on real `PHerc1447` vs `PHerc0841` crops without modifying raw CT fed to frozen `DinoVol` unless real-CT blinded paired renders improve).

---

## 6. Master Evidence, Verification & Decision Ledger

Every claim below distinguishes its evidence class (`Prior Report`, `Estimate`, `Simulation`, `Real CT Measurement`, or `Pending / NOT RUN`), input revision, seed, hardware, sample size, uncertainty, and decision.

| ID / Hypothesis | Evidence Class | Input Revision / Source | Command / Reference | Hardware & Seed | Sample Count (`n`) | Result & Uncertainty | Decision |
|---|---|---|---|---|---|---|---|
| **Prize Rules (`scrollprize.org/prizes`)** | **Verified External** | Web check `2026-12-19` | Open Prizes check | N/A | 1 page | Deadline `2027-01-10 23:59 PT`; `<= 2.5 mm` crop; `>= 10` letters in `>= 5` reserved regions | **ENFORCED** in all code & configs |
| **3D Submission Form** | **OPEN / UNVERIFIED** | `docs.google.com/forms/...` + `TURN9_REVIEW.md` | Manual browser check needed | N/A | 0 (form unindexed) | License wording ambiguity vs prize page (noncommercial terms) | **OPEN** — Owner must verify before release |
| **Operator Unit Suite (`24` tests)** | **Simulation / Deterministic Code** | Outer `2291886f` + `Return/` | `pytest -v "Round 9B Co-scientist/Return/test_phase4_turn9b_operators.py"` | Sandbox CPU (`Py 3.12.16`, `torch 2.15.0+cpu`), seeds `7,11,42,99,123` | `24` test cases (`100%`) | **`24 passed in 41.35s`** (`0` failures; `0 B` CT/`P_3d` mutation; `0` coord keys; device-native PyTorch = SciPy; `~0.6 mm` inclusion pass) | **PASS** (code & algebraic invariants verified) |
| **`H9E-1` Subgroup Equivariance** | **Simulation** | `turn9b_cpu_verification.json` | `python3 turn9b_operators.py --cube-size 64 --warmup 2 --repeats 5 --seed 42` | Sandbox CPU, `seed=42` | `4` subgroups × `6` aggs | `max_abs_equivariance_err = 0.0` (`< 1e-5`); `+Z` bit-exact; outside-crop diff `0.0` | **ALGEBRA PASS**; Real-CT accuracy **NOT RUN** (hold `k=1`) |
| **`H9E-2` Synthetic Fusion & Shrinkage** | **Simulation** | `turn9b_cpu_verification.json` | Same CLI | Sandbox CPU, `seed=42` | `16,384` simulated voxels | `soft_and_poe` AUC `0.9966` / AP `0.9711` / FPR@85% `0.00351`; `0.5x` shrink = `0.0` gain at matched recall | **SIMULATION PASS**; Real-CT paired fusion **NOT RUN** (hold `fusion_v2_b20_3reader`) |
| **`H9E-3` Blend vs Sharpen** | **Simulation** | `turn9b_cpu_verification.json` | Same CLI | Sandbox CPU, `seed=42` | `4` windows × `2` modes | `hann` seam `0.000612` (`const_err=0.0`, `min_w=2.40e-8`); sharpen leak `0.00309 -> 0.00127`, recto peak `0.7502 -> 0.7502` | **USE HANN BLEND**; sharpening `False` pending real-CT renders (**NOT RUN**) |
| **Wave-6 + Wave-8 32-Cube G4 Scorecard** | **Real CT Measurement (Prior)** | `p4_wave6_gate_summary.json` + `p4_wave8_neural_tournament_summary.json` | Prior G4 Blackwell runs (`2026-12-16` / `17`) | G4 Blackwell (`94.97 GiB`), `seed=42` | `16` `PHerc1447` + `16` `PHerc0841` cubes; `453` sheets | `fusion_v2_b20_3reader`: `0841` AUC `0.8326`, AP `0.7149`, `sheet_h5b2` `0.6288`, `13.36 s/cube` mean; `h7c3_t33_3reader`: `0.8078`, `0.6896`, `0.6212`, `+0.56/+0.75 s` marginal | **BASELINE RETAINED** (`PHerc0841` locked; previously reviewed) |
| **Wave-9 5-Scroll G4 Telemetry** | **Real CT Measurement (Prior)** | `uploads/p4_wave9_5scroll_sweep_public.json` | Prior G4 run (`2026-12-19`) | G4 Blackwell (`94.97 GiB`) | `5` scrolls (`210` crops, `150` probes) | `77.44 min`, `18.55 CU` (`3.71 CU/scroll`), median `20.47 s/crop` `[15.46–32.29]`, `113/150` Pass-1 fired, `0/5` letters | Grounds full-pipeline G4 latency & CU costs |
| **`H9E` Full-Pipeline GPU `k=1,2,4,8` Timing** | **PENDING / NOT RUN** | Real checkpoints + CT | See §7.1 Command B & C | RTX 3080 & G4 Blackwell | `0` (not run) | Proj. G4 shared-teacher dual `k=1`: `14.01 s/cube`; unbatched `D4`: `26.7 / 53.4 / 106.9 s/cube` | **NOT RUN** — Must measure before promoting `k > 1` or dual-model fusion |
| **`H9F-1` & `H9F-3` 8-Subgroup + Coarse-Pyramid Diagnostics** | **Simulation** | `turn9b_cpu_verification.json` + `pytest` | Same CLI + `pytest` | Sandbox CPU, `seed=42` | `8` subgroups × `2` scales + `~0.6 mm` inclusion | `auc_core = 1.000/1.000`; `auc_all = 0.806/0.828` (vs `edge_dist` `0.686/0.676`); `faint_ink_beside_void` `100.0%`; `~0.6 mm` inclusion `> 0.55`; `cracked_stroke_over_tear_lip` `92.7% / 88.4%` (`< 95%`) | **DIAGNOSTIC-ONLY DEFAULT** (`return_derived_map=False`); Real-CT labeled subgroups **NOT RUN** |
| **`H9F-2` Cross-Regime Transfer** | **Simulation** | `turn9b_cpu_verification.json` | Same CLI | Sandbox CPU, `seed=42` | `2` transfers (`8.64->9.36`, `9.36->9.36`) | `body_p50 -> 110.0`, gain clamped `[0.75, 1.15]`, `noise_mad_ratio = 0.980 / 1.115`, `psf_sigma = 0.188 / 0.0 vx`, `prize_legal = True` | **DIAGNOSTIC/OPTIONAL**; Real-CT transfer **NOT RUN** |
| **Blinded Paired Recto Renders (`PHerc1447` / `PHerc0841` / Fresh Confirmation)** | **PENDING / NOT RUN** | Real CT + offline meshes | See §7.1 Command D | RTX 3080 / G4 + human panel | `0` passages | Not executed in CPU-only sandbox | **NOT RUN** — Required before any promotion over `fusion_v2_b20_3reader` |

---

## 7. Runnable Commands for Missing GPU / Real-CT Tests & Outstanding Owner Tasks

### 7.1 Runnable Commands (Windows Py 3.12 RTX 3080 & Linux Py 3.14 G4 Blackwell)

```bash
# Command A — Deterministic unit & safety-invariant verification (Windows Py 3.12 or Linux Py 3.14, 0 CU)
pytest -v "Round 9B Co-scientist/Return/test_phase4_turn9b_operators.py"

# Command B — Synchronized CUDA operator benchmark on RTX 3080 / G4 (generates coordinate-free JSON, 0 CU local)
python "Round 9B Co-scientist/Return/turn9b_operators.py" \
  --benchmark-cuda --cube-size 256 --warmup 2 --repeats 5 --seed 42 \
  --save-json "Round 9B Co-scientist/Return/turn9b_rtx3080_cuda_verification.json"

# Command C — Full-pipeline synchronized GPU latency & VRAM benchmark (owner wrapper around real DinoVol + reader-v3)
# Substitute <FULL_PIPELINE_RUNNER> with local Stage-0 inference entrypoint; measure k in {1,2,4,8} and dual-model fusion
# strictly with torch.cuda.synchronize(), warmup >= 2, repeats >= 5, batch_size=1, peak torch.cuda.max_memory_allocated().
python -u scripts/benchmark_turn9b_full_pipeline.py \
  --model-a fusion_v2_b20_3reader --model-b h7c3_t33_3reader \
  --k-views 1 2 4 8 --aggregations mean logit_mean epistemic_logit \
  --cube-extent-max-mm 2.50 --no-umbilicus --seed 42 \
  --out-json reports/phase4_turn9b/full_pipeline_gpu_latency.json

# Command D — Disjoint PHerc1447 development selection -> locked PHerc0841 & fresh confirmation blinded paired renders
# Verify zero PHerc1447 train/embargo/alternate-scan overlap BEFORE running; keep PHerc0841 locked (zero tuning).
python -u scripts/eval_turn9b_blinded_paired_renders.py \
  --dev-scroll PHerc1447 --locked-comparator PHerc0841 --fresh-confirm PHerc0358_permitted \
  --slab-half-thickness-vx 2 --randomize-sides --seed 42 \
  --include-blank-controls --include-adjacent-sheet-controls \
  --matched-recalls 0.50 0.70 0.85 \
  --out-dir data/phase4_turn9b_private_blinded_renders/
```

### 7.2 Outstanding Owner Tasks Before January 10, 2027 (11:59 p.m. Pacific)

1. **Verify 3D Submission Form & License Alignment (Blocking):** Directly inspect the Google 3D submission form and resolve the noncommercial license wording discrepancy (`CC BY-NC 4.0` on prize page / ATLAS CT data vs MIT weights vs form GitHub license terms, plus `scrollprize/g256_compassrope_qknorm_step_781000` missing upstream license) with the organizers before public release.
2. **Complete Ancestry & Alternate-Scan Overlap Audit (Blocking):** Privately verify that `ATLAS-15k`, `reader-v3`, `T3-2`, `T3-2b`, `T3-3`, and `DinoVol` contain **zero** voxels from the highest-z third of any 2027 Grand Prize volume **or any alternate scan of the same physical region**, zero calibration/pseudo-label leakage, and zero `PHerc0841` tuning.
3. **Assemble Separate Organizer-Only Submission Package (Outside Coordinate-Free Research Returns):**
   - Separate training-region coordinate list for organizers (kept private from public research notes until required by submission).
   - Standalone whole-volume / z-range inference script enforcing `<= 2.50 mm` independent crops, fixed weights, identical settings across scrolls, Hann blending only, and zero segmentation/mesh/cross-crop inputs.
   - End-to-end reproducibility instructions, concise method summary, and GitHub repository link with public code, weights, and training data released after the **January 1, 2027** hold and before **January 10, 2027, 11:59 p.m. Pacific**.
4. **Execute Gated Real-CT Confirmation Before Any Promotion (0–5 CU):** Run Commands A–D on real CT. Promote a T9-E candidate over `fusion_v2_b20_3reader` (`k=1`) **only** if blinded paired renders show non-regressing or improved consecutive readable letters, adjacent-sheet bleed does not increase, matched-recall FPR improves across independent physical regions, and measured full-pipeline latency/VRAM clears `<= 15.0 s/cube` (G4) and `<= 8.5 GiB` (RTX 3080). Otherwise, **submit the frozen `fusion_v2_b20_3reader` (`k=1`) baseline.**

## References

[1] I. Díaz, M. Geiger, and R. McKinley, [**Leveraging SO(3)-steerable convolutions for pose-robust semantic segmentation in 3D medical data**](https://doi.org/10.59275/j.melba.2024-7189), *The Journal of Machine Learning for Biomedical Imaging*, 2024. 10.59275/j.melba.2024-7189

[2] S. Stabile et al., [**A computational platform for the virtual unfolding of Herculaneum Papyri**](https://doi.org/10.1038/s41598-020-80458-z), 2021. 10.1038/s41598-020-80458-z

[3] P. González, A. Moreo, and F. Sebastiani, [**Binary quantification and dataset shift: an experimental investigation**](https://doi.org/10.1007/s10618-024-01014-1), 2024. 10.1007/s10618-024-01014-1

[4] D. Neo, S. Winkler, and T. Chen, [**MaxEnt Loss: Constrained Maximum Entropy for Calibration under Out-of-Distribution Shift**](https://doi.org/10.48550/arxiv.2310.17159), 2023. 10.48550/arxiv.2310.17159

[5] B. Murugesan, B. Liu, A. Galdrán, I. B. Ayed, and J. Dolz, [**Calibrating Segmentation Networks with Margin-based Label Smoothing**](https://doi.org/10.48550/arxiv.2209.09641), *Medical Image Analysis*, 2022. 10.48550/arxiv.2209.09641

[6] E. Buglakova, A. Archit, E. D'Imprima, J. Mahamid, C. Pape, and A. Kreshuk, [**Tiling artifacts and trade-offs of feature normalization in the segmentation of large biological images**](https://doi.org/10.48550/arxiv.2503.19545), 2025. 10.48550/arxiv.2503.19545

[7] J. Li and X. Wu, [**Memory-efficient full-volume inference for large-scale 3D dense prediction without performance degradation**](https://doi.org/10.1038/s44172-025-00576-2), 2026. 10.1038/s44172-025-00576-2

[8] F. Steinhilber, J. Lachambre, D. Cœurjolly, J. Buffière, G. Martin, and R. Dendievel, [**A methodology for the 3D characterization of surfaces using X-ray computed tomography: Application to additively manufactured parts**](https://doi.org/10.1016/j.addma.2024.104144), 2024. 10.1016/j.addma.2024.104144

[9] B. Yu et al., [**Enhancing Contrast of Spatial Details in X-ray Phase-Contrast Imaging through Modified Fourier Filtering**](https://doi.org/10.3390/photonics10111204), *Photonics*, 2023. 10.3390/photonics10111204

[10] S. Maretzke, [**A uniqueness result for propagation-based phase contrast imaging from a single measurement**](https://doi.org/10.1088/0266-5611/31/6/065003), 2015. 10.1088/0266-5611/31/6/065003

[11] R.-C. Chen et al., [**PITRE: software for phase-sensitive X-ray image processing and tomography reconstruction**](https://doi.org/10.1107/s0909049512029731), *Journal of Synchrotron Radiation*, 2012. 10.1107/s0909049512029731

[12] D. M. Paganin et al., [**Boosting spatial resolution by incorporating periodic boundary conditions into single-distance hard-x-ray phase retrieval**](https://doi.org/10.1088/2040-8986/abbab9), *Journal of Optics*, 2020. 10.1088/2040-8986/abbab9

[13] A. Yan, X. Wu, and H. Liu, [**Beam hardening correction in polychromatic x-ray grating interferometry**](https://doi.org/10.1364/oe.25.024690), *Optics Express*, 2017. 10.1364/oe.25.024690

[14] G. Angelotti, F. Nicolardi, P. Henderson, and W. B. Seales, [**Ink Detection from Surface Topography of the Herculaneum Papyri**](https://openalex.org/W7148176528), 2026.

[15] O. Bonnerot, G. Del Mastro, J. Hammerstaedt, V. Mocella, and I. Rabin, [**XRF Ink Analysis of Selected Fragments from the Herculaneum Collection of the Biblioteca Nazionale di Napoli**](https://doi.org/10.25592/uhhfdm.10187), 2022. 10.25592/uhhfdm.10187

[16] C. S. Parker, S. Parsons, J. Bandy, C. Chapman, F. Coppens, and W. B. Seales, [**From invisibility to readability: Recovering the ink of Herculaneum**](https://doi.org/10.1371/journal.pone.0215775), 2019. 10.1371/journal.pone.0215775

[17] H. E. Mahnke et al., [**Virtual unfolding of folded papyri**](https://doi.org/10.1016/j.culher.2019.07.007), 2019. 10.1016/j.culher.2019.07.007

[18] V. Damiani, [**Ink in Herculaneum: A Survey of Recent Perspectives**](https://doi.org/10.1163/9789004444805_005), *BRILL eBooks*, 2021. 10.1163/9789004444805_005

[19] I. Bukreeva et al., [**Enhanced X-ray-phase-contrast-tomography brings new clarity to the 2000-year-old 'voice' of Epicurean philosopher Philodemus**](https://doi.org/10.48550/arxiv.1602.08071), 2016. 10.48550/arxiv.1602.08071

[20] L. Vinas, A. Amini, J. Fischer, and A. Sudhyadhom, [**LapGM: A Multisequence MR Bias Correction and Normalization Model**](https://doi.org/10.48550/arxiv.2209.13619), *arXiv*, 2022. 10.48550/arxiv.2209.13619
