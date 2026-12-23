# Co-Scientist Round 10B · Continuity, Corridor Efficiency & Substrate/Stroke Morphology Tournament

**Commission 10B Return Package**  
**Scope:** Volumetric CT of carbonized papyrus at native voxel pitches `8.640 µm` and `9.362 µm` (eligible lower-two-thirds material only; local synthetic fixtures; immutable prediction volumes, neural weights, fusion, preprocessing, and legacy cutoffs; seed `42`; no active scientific skips or hard vetoes).

---

## 1. Executive Summary & Smallest Defensible Implementation

This tournament prioritizes **T10-A** (maximizing continuous, correctly tracked sheet length per unit of acquisition and inference cost while diagnosing failures under 100% cube coverage) and pairs it with **T10-C** (CT-only substrate classification and strictly separate, optional prediction-dependent stroke morphology descriptors).

### Key Measured Findings (Local Synthetic Benchmarks, Seed `42`)

1. **Corridor placement dominates continuous yield per cube (T10-A2):** On a corrugated band within the `±105` native-voxel guide search aperture under a matched budget of `30` XY cells (`90` 3D cubes across `3` axial steps), the legacy `14`-cell cap produces `7` dropout runs and `7.67 mm` longest usable run (`0.548 mm/XY cell`). Deduplicated two-row placement (`A2-M1`) still suffers `3` dropout runs (`21.78 mm`, `0.726 mm/XY cell`). Spending each marginal cube to improve the worst-supported arc segment with a moving search aperture (`A2-M2`) eliminates all dropouts (`0` holes, min boundary margin `+32.1 vox`), recovering **`34.89 mm`** (`1.163 mm/XY cell` — **+60.2% over two-row** and **matching the `54`-cell uncapped reference with 44.4% fewer cubes**). On a radial-exit excursion (`+135 vox` beyond guide), moving the search aperture with acquisition doubles continuous usable length (`35.48 mm` vs `16.38 mm` for fixed-aperture uncapped grids).
2. **Perfect cube coverage still fails via three separable non-coverage defects (T10-A2 & T10-A3):** Under `100.0%` cube coverage (`0` coverage holes, `0` radial exits, min cube margin `+32.0–32.1 vox`), longest usable sheet run drops from `34.65 mm` to `16.28 mm` (`cavity_under_perfect_coverage`), `16.89 mm` (`fold_under_perfect_coverage`), and `18.23 mm` (`track_switch_under_perfect_coverage`). Exact 3D arc integration and single-Jacobian surface area (`A3-M1`) match analytical cylinder ground truth to `4e-6` relative error at both `8.640 µm` and `9.362 µm`, while catching fold-back intervals (`2`), track-switch jumps (`1`), and uncovered native-CT tissue (`1.16 mm`) missed by pointwise baselines (which overstate longest run by `2.75×`: `11.84 mm` vs `4.30 mm`).
3. **Input validity triage cleanly separates corrupt chunks from weak valid probes (T10-A1):** Legacy unmasked fill/spread assigns score `1.000` to all-zero, NaN, and constant-fill chunks while scoring sparse intact tissue (`0.025`) and weak-probe bands (`0.000`) as empty. Scan-relative integrity + masked 3D structure-tensor planarity (`A1-M1`) rejects `3/3` confirmed invalid inputs (`corrupt_all_zero`, `corrupt_nan_slab`, `blank_constant_chunk`), retains sparse intact tissue (`p = 0.8125`) and `68°`-tilted sheets (`p = 0.8676`), flags low-contrast compressed sheets (`separability = 0.1366`) and genuine air (`p = 0.05`) in shadow only, and rescues an informative band where all default probe scores are `< 0.01` via targeted resampling (`p = 0.8998`).
4. **Global correlation hides localized cube-edge seams (T10-A4):** Under an asserted true half-stride XY shift (`(96, 96) mod 192`, fixed axial grid) with fixed support, global Pearson correlation remains **`r = 0.9041`**, yet 95th-percentile surface displacement at cube edges (`≤ 24 vox`) is **`12.87 µm`** vs **`2.48 µm`** in the interior (`5.2×` higher; paired block-bootstrap excess `+1.202 µm`, 95% CI `[1.066, 1.327] µm`), and threshold-crossing flips more than double (`0.00752` vs `0.00352`). Expanded support cuts edge `p95` displacement by `65.7%` (to `4.41 µm`), while separate axial half-stride perturbation (`104 mod 208`) shifts edge and interior uniformly (`4.66` vs `4.70 µm`, excess `-0.014 µm`).
5. **Full-ledger overhead and clustering invalidate naive skip-safety claims (T10-A5):** Charging probes, retries, failures (zero yield), I/O, sync, and shadow checks reduces effective local throughput by `40.1%` (`0.897 mm/s` vs naive `1.497 mm/s`). Actual cloud CU for local runs is `0.0`, so yield per actual cloud CU is strictly `null` (`undefined`). For `0` shadow skips across `389` clustered cubes spanning `12` independent groups, naive cube-level Clopper-Pearson claims `0.77% ≤ 1%` safety, whereas cluster-level Clopper-Pearson (`n_eff = 12`) yields **`22.09%`** and Kish DEFF at `ρ = 0.50` (`n_eff = 23.28`) yields **`12.07%`**. Reaching `≤ 1%` one-sided 95% upper risk at `k = 0` requires at least **`299` truly independent usable units**.
6. **Masked physical geometry rescues fold detection and cuts morphology review time by 63% (T10-C1 & T10-C2):** The legacy unmasked void-first intensity-derivative classifier achieves **`0.0%` recall on clean-boundary interior folds** and **`100.0%` false-positive rate on intact tiles with missing-data boundaries** (`32.3%` overall accuracy). Masked Weingarten curvature + inter-sheet compression + turn-back (`C1-M1`/`C1-M2`) achieves `100.0%` clean-boundary fold recall, `100.0%` `observable_cavity` flag preservation (even under low tissue support), and `0.0%` missing-boundary false alarms at both `8.640` and `9.362 µm` (mean stencil censoring `13.1%–13.2%`). For stroke geometry (`T10-C2`), physical skeleton width/length/persistence (`C2-M1`/`C2-M2`) cuts review time at matched `90%` positive recall from **`64.17 min`** (pointwise `p99`) to **`23.75 min`** (`-63.0%`) with C1 rim features and **`31.25 min`** (`-51.3%`) when optional C1 features are omitted, while keeping `85%–95%` recall on `tiny_real_mark` and `100%` recall on `thick_truncated_stroke` at a 30-min review budget.

### Ranked Operator Summary & Smallest Defensible Implementation

| Operator | Rank 1 (Recommended) | Rank 2 (Alternative) | Rank 3 (Baseline) | Smallest Defensible Stack? |
|---|---|---|---|---|
| **A1 · Triage & Separability** | `A1-M1` (Masked 3D Structure Tensor + Normal-Ray Modulation + Targeted Resampling) | `A1-M2` (Physical Shell 3D FFT + Beta-Binomial) | `A1-Base` (Sanitized Fill/Spread) | **Yes (`A1-M1`)**: separates all 11 regimes at 8.640/9.362 µm, low CPU cost (`0.94 s` / 11 probes) |
| **A2 · Corridor Design** | `A2-M2` (Minimax-Gap Adaptive + Moving Search Aperture) | `A2-M1` (Contiguous 2-Row Deduplicated) | `A2-Base` (Legacy Cap-14) | **Yes (`A2-M2`)**: zero dropouts at `B=30`, fixes radial exits, diagnoses perfect-coverage defects |
| **A3 · Continuity Metrology** | `A3-M1` (Exact Arc + Single Jacobian + Sliding Physical Windows) | `A3-M2` (Geodesic Surface Graph Cuts) | `A3-Base` (Pointwise Run Count) | **Yes (`A3-M1`)**: exact `4e-6` analytical error, window sensitivity, stack vs lamina separation |
| **A4 · Phase Stability Audit** | `A4-M2` (Phase-Asserted Common-Site + Paired Block Bootstrap Seam Test) | `A4-M1` (Phase-Asserted Common-Site Stratification) | `A4-Base` (Global Correlation Only) | **Yes (`A4-M1` core + `A4-M2` block CI)**: catches high-$r$ boundary seams with paired uncertainty |
| **A5 · Cost & Skip Risk** | `A5-M1` (Full Ledger + Cluster-Collapsed Clopper-Pearson 95% Bound) | `A5-M2` (Full Ledger + Kish DEFF & Jeffreys Band) | `A5-Base` (Naive Unadjusted) | **Yes (`A5-M1` + `A5-M2` sensitivity)**: enforces shadow-only skips & honest clustering uncertainty |
| **C1 · CT-Only Substrate** | `C1-M2` (Multi-Scale Normalized Weingarten + Compression + Turn-Back + Conflict Abstention) | `C1-M1` (Single-Scale Masked Weingarten + Turn-Back) | `C1-Base` (Legacy Void-First Deriv.) | **Yes (`C1-M1` smallest; `C1-M2` preferred on noisy real normals)**: strictly prediction-free |
| **C2 · Stroke Morphology** | `C2-M2` (Superlevel Lifespan + Ribbon Uniformity + Truncated-Stroke Rescue + Abstention) | `C2-M1` (Physical Skeleton Width/Branching/Persistence) | `C2-Base` (Pointwise `p99`) | **Yes (`C2-M1` smallest; `C2-M2` adds truncated rescue & explicit abstention)**: optional for B/D |

**Smallest Defensible Production Prototype (Zero Active Skips, CPU-Streamable in `< 250 MB` RSS):**  
Deploy **`A1-M1` + `A2-M2` + `A3-M1` + `A4-M1/M2` + `A5-M1`** first (T10-A priority) to eliminate legacy all-zero inference triggers, cap-14 dropouts, radial-exit blindness, and seam-blindness; attach **`C1-M1` (or `C1-M2` once real-CT normal jitter is calibrated)** as a read-only CT substrate annotator and **`C2-M1/M2`** strictly as optional, non-vetoing morphology descriptors handed off to Commission 10A (`B`/`D`) via `round10.v1`.

---

## 2. Shared Interface Specification: `round10.v1`

### 2.1 Architectural Firewall & Handoff Contract

```mermaid
flowchart LR
    CT["Native CT Volume<br/>(8.640 or 9.362 µm, Lower 2/3 Only)"] --> A["T10-A (10B)<br/>Triage, Corridor, Continuity,<br/>Phase Audit, Cost Ledger"]
    A -->|"Acquired Cubes + Tracks<br/>(round10.v1, pred=null)"| F["Frozen Inference Stack<br/>(Immutable Weights & Cutoffs)"]
    CT --> C1["T10-C1 (10B)<br/>CT-Only Substrate Classifier"]
    A --> C1
    F --> C2["T10-C2 (10B)<br/>Optional Stroke Morphology<br/>(No feedback to A or CT reg.)"]
    C1 -->|"Optional rim/cavity mask"| C2
    F --> BD["Commission 10A (B & D)<br/>Bidirectional Ownership & Review Nomination<br/>(Must run if C1/C2 missing)"]
    C1 -->|"geometry_flags"| BD
    C2 -.->|"Optional morphology_features"| BD
%% caption: Figure 0: Commission 10A/10B architectural firewall enforcing prediction-free T10-A and T10-C1 execution and optional downstream T10-C2 morphology handoff.
```

- **Unknown values:** Every `null` measurement in `round10.v1` MUST carry a non-empty entry in `null_reasons`. Unsupported pixels stay masked (`mask_acquired=false`, `mask_valid_interp=false`, `ct_stack` elements `null`) and are **never** coerced to `0.0`.
- **Track & acquisition discipline:** Consecutive track IDs do not imply physical adjacency. `acquisition_disposition` (owned by 10B/A) is strictly separated from `review_disposition` (owned by 10A/D).

### 2.2 Typed Schema Summary (`round10b_operators.py`)

- **`Round10PointRecord`**: `schema_version="round10.v1"`, `block_id`, `track_id`, `sample_id`, `voxel_pitch_um` (`8.640` | `9.362`), `position_zyx_vox` (`tuple[float, float, float]`), `tangent_u_zyx`, `tangent_v_zyx`, `normal_zyx` (unit length `‖n‖ = 1 ± 1e-4`), `sign_convention`, `transform_version`, `mid_surface_correction_vox`, `signed_depth_offsets_vox`, `ct_stack` (`tuple[float | None, ...]`), `frozen_pred_stack` (`None` in T10-A), `mask_acquired`, `mask_valid_sheet`, `mask_valid_interp`, `mask_tissue`, `area_mm2` (single-Jacobian integrated), `source_sample_ids`, `interpolation_weights` (strictly `> 0`, summing to `1.0` when `mask_valid_interp=True`), `null_reasons`.
- **`Round10ComponentRecord`**: `schema_version="round10.v1"`, `component_id`, `block_id`, `track_id`, `footprint_bbox_zyx_vox`, `area_mm2`, `neighboring_track_ids` (`{"plus_normal", "minus_normal"}` with explicit null reasons for unknown sides), `evidence_by_side`, `uncertainty_by_side`, `geometry_flags` (CT-only C1), `morphology_features` (optional prediction-dependent C2), `exclusion_reason`, `event_membership`, `acquisition_disposition`, `review_disposition`, `costs` (`local_wall_s`, `probe_s`, `io_s`, `sync_s`, `retry_s`, `actual_cloud_cu`, `yield_mm_per_actual_cloud_cu=None` on local runs, `model_cloud_cu_estimate`), `null_reasons`.

### 2.3 Tiny Verified Synthetic `round10.v1` Example

```json
{
  "schema_version": "round10.v1",
  "points": [
    {
      "schema_version": "round10.v1",
      "block_id": "blk_syn_001",
      "track_id": "trk_opaque_a7",
      "sample_id": "smp_0001",
      "voxel_pitch_um": 8.64,
      "position_zyx_vox": [1420.5, 812.25, 1104.75],
      "tangent_u_zyx": [0.0, 0.8, 0.6],
      "tangent_v_zyx": [1.0, 0.0, 0.0],
      "normal_zyx": [0.0, 0.6, -0.8],
      "sign_convention": "right_handed_zyx_outward_positive",
      "transform_version": "native_zyx_affine_v1",
      "mid_surface_correction_vox": 0.35,
      "signed_depth_offsets_vox": [-2.0, -1.0, 0.0, 1.0, 2.0],
      "ct_stack": [210.4, 485.2, 612.8, 492.0, 198.1],
      "frozen_pred_stack": null,
      "mask_acquired": true,
      "mask_valid_sheet": true,
      "mask_valid_interp": true,
      "mask_tissue": true,
      "area_mm2": 7.46496e-05,
      "source_sample_ids": ["vox_1420_812_1104", "vox_1420_812_1105"],
      "interpolation_weights": [0.65, 0.35],
      "null_reasons": {
        "frozen_pred_stack": "pre_inference_stage_t10a_prediction_free"
      }
    },
    {
      "schema_version": "round10.v1",
      "block_id": "blk_syn_001",
      "track_id": "trk_opaque_a7",
      "sample_id": "smp_0002",
      "voxel_pitch_um": 8.64,
      "position_zyx_vox": [1420.5, 813.25, 1104.75],
      "tangent_u_zyx": null,
      "tangent_v_zyx": null,
      "normal_zyx": null,
      "sign_convention": "right_handed_zyx_outward_positive",
      "transform_version": "native_zyx_affine_v1",
      "mid_surface_correction_vox": null,
      "signed_depth_offsets_vox": [-2.0, -1.0, 0.0, 1.0, 2.0],
      "ct_stack": [null, null, null, null, null],
      "frozen_pred_stack": null,
      "mask_acquired": false,
      "mask_valid_sheet": false,
      "mask_valid_interp": false,
      "mask_tissue": false,
      "area_mm2": null,
      "source_sample_ids": [],
      "interpolation_weights": [],
      "null_reasons": {
        "tangent_u_zyx": "unacquired_cube_boundary",
        "tangent_v_zyx": "unacquired_cube_boundary",
        "normal_zyx": "unacquired_cube_boundary",
        "mid_surface_correction_vox": "unacquired_cube_boundary",
        "ct_stack": "unacquired_cube_boundary_never_zero_imputed",
        "frozen_pred_stack": "pre_inference_stage_t10a_prediction_free",
        "area_mm2": "unsupported_pixel_masked"
      }
    }
  ],
  "components": [
    {
      "schema_version": "round10.v1",
      "component_id": "cmp_syn_0042",
      "block_id": "blk_syn_001",
      "track_id": "trk_opaque_a7",
      "footprint_bbox_zyx_vox": [1380, 1460, 790, 840, 1080, 1130],
      "area_mm2": 0.148,
      "neighboring_track_ids": {"plus_normal": "trk_opaque_b3", "minus_normal": null},
      "evidence_by_side": {"plus_normal": null, "minus_normal": null},
      "uncertainty_by_side": {"plus_normal": null, "minus_normal": null},
      "geometry_flags": {
        "substrate_class": "intact",
        "observable_cavity": false,
        "fold_crest": false,
        "tear": false,
        "mixed_defect": false,
        "stencil_censoring_frac": 0.04,
        "ct_only_verified": true
      },
      "morphology_features": {
        "connected_length_mm": 0.92,
        "skeleton_width_median_mm": 0.24,
        "in_exploratory_015_045mm_width_band": true,
        "branch_points": 1,
        "persistence_score": 0.78,
        "truncated_at_boundary": false,
        "support_flag": "full_support"
      },
      "exclusion_reason": null,
      "event_membership": null,
      "acquisition_disposition": "acquired_valid",
      "review_disposition": null,
      "costs": {
        "local_wall_s": 0.042,
        "probe_s": 0.006,
        "io_s": 0.008,
        "sync_s": 0.002,
        "retry_s": 0.0,
        "actual_cloud_cu": 0.0,
        "yield_mm_per_actual_cloud_cu": null,
        "model_cloud_cu_estimate": 0.0115
      },
      "null_reasons": {
        "neighbor_minus_normal": "outer_terminal_side_unindexed",
        "evidence_by_side": "owned_by_commission_10a_t10b",
        "uncertainty_by_side": "owned_by_commission_10a_t10b",
        "event_membership": "owned_by_commission_10a_t10d",
        "review_disposition": "owned_by_commission_10a_t10d",
        "yield_mm_per_actual_cloud_cu": "local_run_zero_actual_cloud_cu_undefined"
      }
    }
  ]
}
```

---

## 3. T10-A Tournament (Prioritized): Continuity, Validity & Corridor Design

![Figure 1: T10-A diagnostic summary on local synthetic fixtures (seed 42, 8.640 µm pitch). (A) Longest usable sheet run (mm) across clean, corrugated (budget 30 XY cells), radial-exit, and perfect-coverage defect scenarios (asterisks indicate 100% cube coverage with internal cavity, fold, or track switch). (B) T10-A1 separation of corrupt, empty, sparse, compressed, 68°-tilted, and weak-probe (<0.01) inputs comparing legacy raw scores against A1-M1 recoverability probability and normal-ray separability. (C) T10-A4 cube-edge (<=24 vox) versus interior (>24 vox) 95th-percentile surface displacement (µm) annotated with global Pearson r, illustrating the high-correlation seam trap. (D) T10-A5 exact Clopper-Pearson one-sided 95% upper risk bound (%) for k=0 discarded usable units versus effective independent sample size n_eff, contrasting naive cube-level N=389 against Kish (rho=0.5) and cluster-level (G=12) bounds.](assets/t10a_continuity_corridor_diagnostics.png)

### 3.1 Operator A1 · Input Validity, Scan-Relative Triage & Sheet Separability

#### Competing Mechanisms

1. **Baseline (`A1-Base`, Sanitized Fill + Spread) & Legacy Bug Reference (`A1-LegacyRaw`):**
   - *Equation:* Integrity check (`all finite`, `std > 1e-5`, non-all-zero) followed by $p_{\text{base}} = \text{clip}\!\left(f_{\text{tis}} \cdot \min\left(\frac{\sigma_{\text{val}}/\sigma_{\text{air}} - 1}{5}, 1\right), 0, 1\right)$ where $f_{\text{tis}} = \frac{1}{|M|}\sum_{x\in M} \mathbb{I}[(I(x)-\mu_{\text{air}})/\sigma_{\text{air}} > 3.5]$.
   - *Assumptions & Units:* Assumes sheet recoverability scales monotonically with global tissue volume fraction and intensity variance (CT intensity units, unitless $z$-score).
   - *Complexity:* $O(N_{\text{vox}})$ time, $O(N_{\text{vox}})$ streaming buffer (1 probe = `8 MB` float32 at `128³`).
   - *Abstention:* Rejects confirmed invalid inputs (`NaN`/Inf, all-zero, constant blank); emits shadow warning for $f_{\text{tis}} < 0.05$.
   - *Counterexample:* Fails on **sparse intact tissue** (11% crisp sheet in air gives low global fill and triggers false shadow empty warning) and cannot distinguish **low-contrast compressed sheets** from separable sheets (both have high fill).

2. **Competitor 1 (`A1-M1`, Masked 3D Structure Tensor + Normal-Ray Modulation + Targeted Resampling) — RANK 1:**
   - *Equations:* After confirmed integrity screening and exact-zero padding masking ($M_{\text{eff}}$), apply normalized Gaussian convolution $\tilde{I} = \frac{G_\sigma * (I \cdot M_{\text{eff}})}{G_\sigma * M_{\text{eff}} + \epsilon}$ and compute central differences strictly inside eroded interior support $M_{\text{in}} = \text{erode}_2(M_{\text{eff}})$. Over tissue/top-gradient voxels $E \subseteq M_{\text{in}}$, form the 3D structure tensor:
     $$J = \frac{1}{|E|}\sum_{x \in E} \nabla\tilde{I}(x)\nabla\tilde{I}(x)^\top, \quad \lambda_1 \ge \lambda_2 \ge \lambda_3 \ge 0$$
     Rotation-invariant planarity $C_{\text{plan}} = \frac{\lambda_1 - \lambda_2}{\lambda_1 + \epsilon} \in [0, 1]$ and gradient SNR $g_{\text{SNR}} = \sqrt{\lambda_1}/\sigma_{\text{air}}$. Projecting $\tilde{I}$ along dominant normal $\mathbf{e}_1$ into 1-voxel bins yields median profile $q(s)$ and normal-ray separability:
     $$M_{\text{sep}} = \frac{Q_{90}(q) - Q_{10}(q)}{[Q_{90}(q) - Q_{10}(q)] + \max(Q_{10}(q)-\mu_{\text{air}}, 0) + 3\sigma_{\text{air}}} \in [0, 1]$$
     Octant bootstrap (200 draws) produces a 95% uncertainty interval `[p_lo, p_hi]`. Whenever legacy probe score `< 0.01` or $f_{\text{tis}} < 0.05$ on a valid probe, deterministic shifted sub-probes within the band perform targeted resampling; weak valid probes emit `SHADOW_WARNING_RETAIN` only.
   - *Assumptions & Units:* Scan air reference $(\mu_{\text{air}}, \sigma_{\text{air}})$ estimated robustly from eligible lower-2/3 background; gradient SNR unitless; coordinates native voxels.
   - *Complexity:* $O(N_{\text{vox}})$ time (separable 3D Gaussian + $3\times 3$ eigendecomposition), $O(N_{\text{vox}})$ memory (`~24 MB` per `128³` probe).
   - *Abstention:* Hard reject ONLY on confirmed technical invalidity (`REJECT_CONFIRMED_INVALID`); all scientific low-signal states (`GENUINE_EMPTY_SPACE`, `LOW_CONTRAST_COMPRESSED`, `INFORMATIVE_WEAK_LEGACY_PROBES`) emit explicit reason codes + `SHADOW_WARNING_RETAIN`.
   - *Counterexample:* Tightly folded **concentric cylindrical curl** occupying the entire probe with normals spanning `360°` cancels global rank-1 anisotropy ($\lambda_1 \approx \lambda_2$, lowering $C_{\text{plan}}$); mitigated in production by sub-octant structure tensor pooling.

3. **Competitor 2 (`A1-M2`, Pitch-Scaled 3D FFT Shell Anisotropy + Beta-Binomial Posterior) — RANK 2:**
   - *Equations:* Apply 3D Hann window $W$ to mean-centered masked volume and compute power spectrum $P(\mathbf{k}) = |\mathcal{F}[W(I-\bar{I})]|^2$ over physical papyrus sheet-spacing shell $\mathcal{S} = \{\mathbf{k} : 1/400\,\mu\text{m}^{-1} \le \|\mathbf{k}\| \le 1/60\,\mu\text{m}^{-1}\}$ (explicitly invariant to `8.640` vs `9.362 µm` pitch). Measure log peak-to-high-frequency-noise ratio and top-1% shell energy concentration $A_{\text{spec}}$, mapped to a Beta-Binomial posterior $\text{Beta}(1 + k_{\text{pos}}, 1 + 8 - k_{\text{pos}})$ for $p_{\text{recoverable}}$ and 95% credible interval.
   - *Assumptions & Units:* Assumes sheet periodicity lies within `60–400 µm` and locally quasi-planar over probe width; wavevector $\|\mathbf{k}\|$ in $\mu\text{m}^{-1}$.
   - *Complexity:* $O(N_{\text{vox}} \log N_{\text{vox}})$ time via `rfftn`, $O(N_{\text{vox}})$ memory.
   - *Abstention:* Same hard technical reject + shadow-only scientific warnings.
   - *Counterexample:* A **single isolated sheet** with no parallel neighbors has a broadband $\text{sinc}^2$ spectrum rather than a narrow lamellar peak in $\mathcal{S}$, lowering $A_{\text{spec}}$ and underestimating $p_{\text{recoverable}}$ (`0.30` on `sparse_intact_tissue` vs `0.8125` for `A1-M1`).

#### Measured T10-A1 Stress Benchmark (`8.640 µm`, Seed `42`; identical pass/fail topology verified at `9.362 µm`)

| Fixture Regime | Ground Truth | Legacy Raw Score | `A1-M1` State | `A1-M1` $p_{\text{rec}}$ | `A1-M1` Sep. | `A1-M2` State | `A1-M2` $p_{\text{rec}}$ | Action (`M1`/`M2`) |
|---|---|---|---|---:|---:|---|---:|---|
| `corrupt_all_zero` | Invalid | `1.000` (BUG) | `INVALID_MISSING_OR_CORRUPT` | `0.000` | `0.000` | `INVALID_MISSING_OR_CORRUPT` | `0.000` | `REJECT_CONFIRMED_INVALID` |
| `corrupt_nan_slab` | Invalid | `1.000` (BUG) | `INVALID_MISSING_OR_CORRUPT` | `0.000` | `0.000` | `INVALID_MISSING_OR_CORRUPT` | `0.000` | `REJECT_CONFIRMED_INVALID` |
| `blank_constant_chunk` | Blank Chunk | `1.000` (BUG) | `INVALID_MISSING_OR_CORRUPT` | `0.000` | `0.000` | `INVALID_MISSING_OR_CORRUPT` | `0.000` | `REJECT_CONFIRMED_INVALID` |
| `genuine_empty_air` | Empty Space | `0.000` | `GENUINE_EMPTY_SPACE` | `0.050` | `0.018` | `GENUINE_EMPTY_SPACE` | `0.100` | `SHADOW_WARNING_RETAIN` |
| `partial_padding_boundary` | Partial Pad (`55%`) | `0.250` | `PARTIAL_PADDING` | `0.900` | `0.800` | `PARTIAL_PADDING` | `0.500` | `ACQUIRE_NORMAL` |
| `internal_macro_void` | Internal Void | `0.313` | `INTERNAL_VOID` | `0.840` | `0.809` | `RECOVERABLE_LAMINAR_SHEET` | `0.400` | `ACQUIRE_NORMAL` |
| `sparse_intact_tissue` | Sparse (`11%`) | `0.025` (Miss) | `SPARSE_INTACT_TISSUE` | `0.813` | `0.045` | `SPARSE_INTACT_TISSUE` | `0.300` | `ACQUIRE_NORMAL` |
| `low_contrast_compressed` | Compressed | `0.150` | `LOW_CONTRAST_COMPRESSED` | `0.685` | `0.137` | `LOW_CONTRAST_COMPRESSED` | `0.600` | `SHADOW_WARNING_RETAIN` |
| `highly_tilted_sheets_68deg` | Tilt `68°` | `0.301` | `RECOVERABLE_LAMINAR_SHEET` | `0.868` | `0.804` | `RECOVERABLE_LAMINAR_SHEET` | `0.600` | `ACQUIRE_NORMAL` |
| `informative_all_probes<0.01` | Weak Probes | `0.000` (Miss) | `INFORMATIVE_WEAK_LEGACY_PROBES` | `0.900` | `0.817` | `INFORMATIVE_WEAK_LEGACY_PROBES` | `0.600` | `SHADOW_WARNING_RETAIN` (Resampled) |
| `clean_recoverable_laminar` | Clean Sheet | `0.374` | `RECOVERABLE_LAMINAR_SHEET` | `0.875` | `0.800` | `RECOVERABLE_LAMINAR_SHEET` | `0.600` | `ACQUIRE_NORMAL` |

---

### 3.2 Operator A2 · Budget-Matched Corridor Design & Perfect-Coverage Defect Diagnosis

#### Competing Mechanisms

All planners operate on the identical `256³` cube lattice (`XY stride = 192`, `axial stride = 208`, `3` axial steps, `±105` native-voxel guide search radius, `≥ 8 vox` valid interior margin) over the same eligible physical band.

1. **Baseline (`A2-Base`, `LegacyCap14`) & Diagnostic Reference (`A2-Ref`, `UncappedFullGrid`):**
   - *Mechanism:* `LegacyCap14` selects the `14` XY lattice cells nearest the guide curve (dropping `40` cells vs the `54`-cell uncapped corridor here, closely reproducing the historical `31–37` dropped cells on broad bands). `UncappedFullGrid` acquires all `54` intersecting XY cells (`162` 3D cubes).
   - *Complexity:* $O(N_{\text{pts}} |\mathcal{C}|)$ time, $O(|\mathcal{C}|)$ memory.
   - *Counterexample:* `LegacyCap14` fails on every broad band (`7–10` dropout runs, `≤ 7.67 mm` continuous run); `UncappedFullGrid` wastes `44%` extra compute on smooth bands and still fails on **radial exits** (`16.38 mm` vs `35.48 mm`) when the search aperture stays frozen on the initial guide.

2. **Competitor 1 (`A2-M1`, `ContiguousTwoRowDeduplicated`) — RANK 2:**
   - *Mechanism:* Samples two parallel guide-normal rows at `±64 vox`, snaps to the `192`-stride lattice, deduplicates lattice collisions, and explicitly either reinvests freed collision slots toward worst-margin guide points (`spend_dedup_savings=True`) or reports `unused_xy_budget` explicitly.
   - *Complexity:* $O(N_{\text{pts}} B)$ time, $O(B)$ memory.
   - *Abstention / Diagnostics:* Reports `unused_xy_budget`, `radial_exit_pts`, `coverage_hole_pts`, and `perfect_coverage_defect` separately.
   - *Counterexample:* On corrugated sheets oscillating `±88 vox` (still strictly inside `±105 vox`) under tight budget `B = 30`, fixed `±64 vox` rows miss peaks (`3` dropout runs, `30` holes, min margin `-58.0 vox`, longest run drops to `21.78 mm`).

3. **Competitor 2 (`A2-M2`, `MinimaxGapAdaptiveCorridor`) — RANK 1:**
   - *Equations:* Define signed boundary margin of point $\mathbf{r}_s$ inside cube $c = (i, j)$ as:
     $$m(s, c) = \min\!\big(y_s - y_0(i),\; y_0(i)+256 - y_s,\; x_s - x_0(j),\; x_0(j)+256 - x_s\big)$$
     With moving search aperture centered on acquired local surface estimates, initialize at start anchor and iteratively allocate each marginal cube $c^* \in \mathcal{C}_{\text{pool}} \setminus \mathcal{C}_t$ up to exact budget $B$:
     - While any segment has $m_t(s) < 8\text{ vox}$: maximize newly covered arc count plus worst-point margin gain $\Delta m(s_{\text{worst}})$ and capped soft-min margin.
     - Once all segments clear `8 vox`: maximize $\min_s \max(m_t(s), m(s, c))$ (true minimax boundary clearance).
   - *Complexity:* $O(B \cdot N_{\text{pts}} \cdot |\mathcal{C}_{\text{pool}}|)$ time (`< 1.2 s` per band on CPU), $O(N_{\text{pts}} |\mathcal{C}_{\text{pool}}|)$ memory (`< 1 MB`).
   - *Abstention / Diagnostics:* Separately logs `radial_exit_pts` (aperture escape), `coverage_hole_pts` (within aperture but outside cubes), and `perfect_coverage_defect` (`cavity`, `fold`, or `track_switch` when `cube_coverage = 100%`).
   - *Counterexample:* If the live tracker experiences a **catastrophic track switch onto a false distant wrap**, a moving aperture could chase the wrong sheet unless gated by normal-step jump detection (`A3`) and CT-only local sheet continuity.

#### Measured T10-A2 Corridor & Perfect-Coverage Defect Table (`8.640 µm`, Seed `42`)

| Scenario (Budget $B_{\text{XY}}$) | Planner | Realized XY Cells | Unused Budget | Cov. Frac. | Dropouts | Radial Exits (pts) | Cov. Holes (pts) | Min Margin (vox) | Longest Usable Run (mm) | Yield (mm/XY Cell) | Perfect-Coverage Defect Diagnosis |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Clean** (`B=36`) | `A2-Base` Cap-14 | `14` | `22` | `0.797` | `9` | `0` | `81` | `-143.9` | `7.52` | `0.537` | `None` |
| **Clean** (`B=36`) | `A2-M1` 2-Row Dedup | `36` | `0` | `1.000` | `0` | `0` | `0` | `+32.0` | `34.65` | `0.962` | `None` |
| **Clean** (`B=36`) | `A2-M2` Minimax Adaptive | `36` | `0` | `1.000` | `0` | `0` | `0` | `+32.0` | `34.65` | `0.962` | `None` |
| **Clean** (`Ref`) | `A2-Ref` Uncapped | `54` | `0` | `1.000` | `0` | `0` | `0` | `+32.0` | `34.65` | `0.642` | `None` |
| **Corrugated** (`B=30`) | `A2-Base` Cap-14 | `14` | `16` | `0.743` | `7` | `0` | `103` | `-157.5` | `7.67` | `0.548` | `None` |
| **Corrugated** (`B=30`) | `A2-M1` 2-Row Dedup | `30` | `0` | `0.925` | `3` | `0` | `30` | `-58.0` | `21.78` | `0.726` | `None` |
| **Corrugated** (`B=30`) | **`A2-M2` Minimax Adaptive** | **`30`** | **`0`** | **`1.000`** | **`0`** | **`0`** | **`0`** | **`+32.1`** | **`34.89`** | **`1.163`** | `None` |
| **Corrugated** (`Ref`) | `A2-Ref` Uncapped | `54` | `0` | `1.000` | `0` | `0` | `0` | `+32.1` | `34.89` | `0.646` | `None` |
| **Radial Exit** (`B=36`) | `A2-Ref` Uncapped (Fixed Ap.) | `54` | `0` | `1.000` | `0` | `70` | `0` | `+32.0` | `16.38` | `0.303` | `None` (aperture exit) |
| **Radial Exit** (`B=36`) | `A2-M1` 2-Row (Fixed Ap.) | `36` | `0` | `0.917` | `1` | `70` | `0` | `-25.0` | `16.38` | `0.455` | `None` (aperture exit) |
| **Radial Exit** (`B=36`) | **`A2-M2` Minimax (Moving Ap.)** | **`36`** | **`0`** | **`1.000`** | **`0`** | **`0`** | **`0`** | **`+32.0`** | **`35.48`** | **`0.986`** | `None` |
| **Cavity** (`B=36`) | `A2-M2` Minimax Adaptive | `36` | `0` | `1.000` | `0` | `0` | `0` | `+32.0` | `16.28` | `0.452` | **`cavity_under_perfect_coverage`** |
| **Fold** (`B=36`) | `A2-M2` Minimax Adaptive | `36` | `0` | `1.000` | `0` | `0` | `0` | `+32.0` | `16.89` | `0.469` | **`fold_under_perfect_coverage`** |
| **Track Switch** (`B=36`) | `A2-M1` 2-Row Dedup | `36` | `0` | `1.000` | `0` | `0` | `0` | `+8.9` | `18.23` | `0.506` | **`track_switch_under_perfect_coverage`** |
| **Track Switch** (`B=36`) | `A2-M2` Minimax Adaptive | `36` | `0` | `1.000` | `0` | `0` | `0` | `+32.1` | `18.23` | `0.506` | **`track_switch_under_perfect_coverage`** |

---

### 3.3 Operator A3 · Continuity Metrology on a Common Surface

#### Competing Mechanisms

1. **Baseline (`A3-Base`, `PointwiseMaskRunLength`):** Counts contiguous valid column *points* times nominal median step, ignoring `±8` stack validity, single-Jacobian curvature, fold-backs, and radial track switches. *Counterexample:* Overstates longest run by `2.75×` on a multi-defect track (`11.84 mm` vs `4.30 mm`) because it bridges across folds and track switches, and creates an off-by-one bias (`18.113 mm` vs `18.000 mm`) by counting $N$ points instead of $N-1$ intervals.
2. **Competitor 1 (`A3-M1`, `StrictArcJacobianSlidingWindow`) — RANK 1:**
   - *Equations:* Given 3D surface positions $\mathbf{r}_{v,u} \in \mathbb{R}^3$ (native voxels) and pitch $p_{\text{mm}} = \text{pitch}_{\mu\text{m}} \times 10^{-3}$:
     - Arc increments over $U-1$ intervals: $\Delta s_u = \|\mathbf{r}_{v_{\text{mid}}, u+1} - \mathbf{r}_{v_{\text{mid}}, u}\|_2 \, p_{\text{mm}}$ (`mm`).
     - Single-Jacobian surface area per quad $(v, u)$ via exact two-triangle decomposition:
       $$A_{v,u} = \frac{1}{2}\left(\|(\mathbf{r}_{v+1,u}-\mathbf{r}_{v,u})\times(\mathbf{r}_{v,u+1}-\mathbf{r}_{v,u})\|_2 + \|(\mathbf{r}_{v+1,u}-\mathbf{r}_{v+1,u+1})\times(\mathbf{r}_{v,u+1}-\mathbf{r}_{v+1,u+1})\|_2\right) p_{\text{mm}}^2 \quad (\text{mm}^2)$$
     - Separate masks: `valid_stack_pm8` (valid 3D samples across `±8` native voxels, allowing legitimate air off-lamina) vs `valid_tissue_center` (confirmed tissue at tracked lamina).
     - Physical sliding window $[s_{i_0}, s_{i_1}]$ of width $W \in \{1.5, 3.0, 6.0, 10.0\}\text{ mm}$ is accepted iff: (i) $\ge 95\%$ of pixels satisfy `valid_stack_pm8 & valid_tissue_center & acquired`, (ii) zero entirely missing columns, (iii) $\min_u H_u \ge 2.0\text{ mm}$, and (iv) stable sheet identity ($\overline{\mathbf{n}_u \cdot \mathbf{n}_{u+1}} \ge 0.5$ and $\text{med}_v |\Delta \mathbf{r}_{v,u} \cdot \mathbf{n}_{v,u}| \le 12\text{ vox}$).
   - *Complexity:* $O(VU + U \log U)$ time, $O(VU)$ memory.
   - *Counterexample:* A narrow partial axial tear removing `4%` of pixels across a full column can pass the `95%` window average if the tear stops short of clearing the column; handled cleanly by inspecting `A3-M2` 2D component connectivity alongside `A3-M1`.
3. **Competitor 2 (`A3-M2`, `GraphGeodesicTopologyAwareContinuity`) — RANK 2:** Cuts 2D mesh edges across cavities, fold-backs, and normal-aligned jumps, returning exact single-Jacobian largest-component area and geodesic span. *Complexity:* $O(VU)$ time and memory. *Counterexample:* Sensitive to single-column transient noise unless combined with `A3-M1`'s physical sliding-window tolerance.

#### Measured T10-A3 Metrology & Window Sensitivity (`8.640` & `9.362 µm`, Seed `42`)

| Pitch (µm) | Surface | Operator | Longest Run (mm) | Valid / Total Area (mm²) | Arc / Area Rel. Err. | Folds | Jumps | Uncov. Tissue (mm) | Window Sensitivity (`1.5 / 3.0 / 6.0 / 10.0 mm`) |
|---:|---|---|---:|---|---:|---:|---:|---:|---|
| `8.640` | Analytical Cylinder (`18 mm × 3 mm`) | `A3-Base` | `18.1131` | `54.339 / —` | `—` | `0` | `0` | `0.00` | — |
| `8.640` | Analytical Cylinder (`18 mm × 3 mm`) | **`A3-M1`** | **`17.9999`** | **`53.9998 / 53.9998`** | **`4e-6 / 4e-6`** | `0` | `0` | `0.00` | `18.00 / 18.00 / 18.00 / 18.00 mm` |
| `8.640` | Recovered Multi-Defect Track | `A3-Base` | `11.8386` (Biased) | `54.48 / —` | — | `0` (Missed) | `0` (Missed) | `0.00` | — |
| `8.640` | Recovered Multi-Defect Track | **`A3-M1`** | **`4.2975`** | **`49.0831 / 54.9377`** | — | **`2`** | **`1`** | **`1.1600`** | **`4.30 / 4.30 / 0.00 / 0.00 mm`** |
| `9.362` | Analytical Cylinder (`18 mm × 3 mm`) | **`A3-M1`** | **`17.9999`** | **`53.9998 / 53.9998`** | **`4e-6 / 4e-6`** | `0` | `0` | `0.00` | `18.00 / 18.00 / 18.00 / 18.00 mm` |
| `9.362` | Recovered Multi-Defect Track | **`A3-M1`** | **`4.2974`** | **`49.1754 / 55.0371`** | — | **`2`** | **`1`** | **`1.1624`** | **`4.30 / 4.30 / 0.00 / 0.00 mm`** |

*(Note: On `recovered_track_multi_defect`, `valid_stack_pm8_frac = 0.9437` exceeds `valid_tissue_center_frac = 0.9062` because the acquired internal cavity contains valid 3D CT air samples across `±8` voxels without lamina tissue.)*

---

### 3.4 Operator A4 · Lattice Phase Stability & Seam Audit

#### Competing Mechanisms

1. **Baseline (`A4-Base`, `GlobalCorrelationOnly`):** Computes Pearson $r$ on supported sites and declares seam-free if $r \ge 0.90$. *Counterexample (Measured Below):* Reports **`r = 0.9041`** (`naive_ok = True`) despite a `5.2×` localized displacement spike (`12.87` vs `2.48 µm`) and `2.1×` higher threshold-crossing flip rate right at cube edges!
2. **Competitor 1 (`A4-M1`, `PhaseAssertedCommonSiteSeamAudit`) — RANK 2:** Enforces hard assertions `(origin_y - anchor_y) % 192 == expected_py`, `(origin_x - anchor_x) % 192 == expected_px`, and `(origin_z - anchor_z) % 208 == expected_pz`; intersects valid masks across all factorial arms (`common_mask`); stratifies surface displacement $|\Delta z|$ (`µm`), frozen-cutoff (`0.16`) crossing flips, and event survival by cube-edge distance $d_{\text{edge}} \le 24\text{ vox}$ vs $> 24\text{ vox}$. *Complexity:* $O(HW)$ time & memory.
3. **Competitor 2 (`A4-M2`, `BoundaryStratifiedPairedBootstrapSeamTest`) — RANK 1:** Partitions the common field into non-overlapping `32×32` spatial blocks, computes paired block-level edge-minus-interior excess displacement $\Delta_{\text{seam}, b} = \bar{d}_{\text{edge}, b} - \bar{d}_{\text{int}, b}$, and bootstraps (500 draws, seed 42) for a 95% CI. *Abstention:* Abstains if `< 2` blocks contain both edge and interior support (`≥ 16` sites each). *Counterexample:* A spatially uniform global offset (like pure axial shift `104 mod 208`) has $\Delta_{\text{seam}} \approx 0$ (`-0.014 µm`), so `A4-M2` MUST be read alongside overall `disp_p95_um` and `event_survival_rate` from `A4-M1`.

#### Measured T10-A4 2×2 (XY Phase × Support) + Separate Axial Perturbation (`8.640 µm`, Seed `42`)

| Factorial Comparison (Asserted Phase) | Common Sites | Global $r$ (Ref. Only) | Naive Seam-Free? | Edge `p95` Disp. (µm) | Interior `p95` Disp. (µm) | Edge Flip Rate | Interior Flip Rate | Event Survival | Paired Excess Edge Disp. (µm, 95% CI) | Seam Detected? |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `orig_fixed` `(0,0)` vs `half_xy_fixed` `(96,96)` | `82,944` | `0.9041` | **True (WRONG)** | **`12.87`** | `2.48` | **`0.00752`** | `0.00352` | `6/6` | **`+1.202` `[1.066, 1.327]`** | **Yes** |
| `orig_expanded` `(0,0)` vs `half_xy_expanded` `(96,96)` | `82,944` | `0.9608` | True | **`4.41`** | `2.48` | `0.00316` | `0.00343` | `6/6` | `+0.345` `[0.305, 0.383]` | Attenuated (`-65.7%`) |
| `orig_fixed` vs `orig_expanded` `(0,0)` | `82,944` | `0.9566` | True | `7.07` | `2.49` | `0.00490` | `0.00212` | `6/6` | `+0.497` `[0.376, 0.598]` | Yes (fixed edge) |
| `orig_fixed` `(Z=0)` vs `axial_half_fixed` `(Z=104 mod 208)` | `82,944` | `0.9630` | True | `4.66` | `4.70` | `0.00249` | `0.00370` | `6/6` | **`-0.014` `[-0.045, 0.018]`** | No XY seam (uniform Z) |

---

### 3.5 Operator A5 · Full-Ledger Cost Accounting & Shadow Skip Upper Risk Bound

#### Equations & Separately Documented Cloud CU Model

- **Full local-second yield** (including acquisition failures as `0.0` yield in numerator and full wall time in denominator):
  $$Y_{\text{mm/s}} = \frac{\sum_{b} L_b \cdot \mathbb{I}[\text{succeeded}_b]}{t_{\text{probe}} + t_{\text{inf}} + t_{\text{fail}} + t_{\text{retry}} + t_{\text{I/O}} + t_{\text{sync}} + t_{\text{shadow}}}, \qquad Y_{\text{cm}^2/\text{s}} = \frac{\sum_{b} A_{\text{uniq}, b} \cdot \mathbb{I}[\text{succeeded}_b]}{t_{\text{total}}}$$
- **Actual vs modeled cloud CU:** Local runs consume `actual_cloud_cu = 0.0`, so $Y_{\text{actual\_CU}} = \texttt{null}$ (`local_run_zero_actual_cloud_cu_yield_undefined`). Separately, the **analytical cloud CU cost model** (MODEL ESTIMATE, anchored to Turn 9's `3.71 CU` single-band sweep) is:
  $$\widehat{\text{CU}}_{\text{model}} = 0.082\,N_{\text{cubes\_attempted}} + 0.008\,N_{\text{probes}} + 0.082\,N_{\text{retries}} + 0.015\,\text{GB}_{\text{I/O}} + 0.005\,N_{\text{sync}}$$
- **One-sided 95% Clopper-Pearson upper risk bound** for discarding a usable independent unit ($k$ shadow discards out of $n_{\text{eff}}$ independent usable units; target $U_{0.95} \le 0.01$):
  $$U_{0.95}(k, n_{\text{eff}}) = \begin{cases} 1 - 0.05^{1/n_{\text{eff}}} & k = 0 \\ F^{-1}_{\text{Beta}(k+1,\, n_{\text{eff}}-k)}(0.95) & 0 < k < n_{\text{eff}} \end{cases}, \qquad n_{\text{eff}}^{\min}(k=0) = \left\lceil \frac{\ln 0.05}{\ln 0.99} \right\rceil = \mathbf{299}$$
  Under clustered sampling ($N$ cubes across $G$ independent physical groups, mean cluster size $\bar{m} = N/G$, intra-cluster correlation $\rho$), Kish effective sample size is $n_{\text{eff}}(\rho) = \frac{N}{1 + (\bar{m}-1)\rho}$, collapsing conservatively to $n_{\text{eff}}(1) = G$.

#### Competing Mechanisms & Measured Ledger (`8` Bands incl. `1` Failed Band + Historical `0/389` Clustered Panel)

| Operator | Local Yield (mm/s) | Unique Area Yield (cm²/s) | Overhead Share | Actual Cloud CU Yield | Model Cloud CU Est. (mm/CU) | Shadow Skip $U_{0.95}$ (`k=0`) | Skip Safety ($\le 1\%$)? | Active Skip Authorized? |
|---|---:|---:|---:|---|---:|---:|---|---|
| `A5-Base` (Naive Inference-Only, $N=389$) | `1.4972` (Biased) | `0.08683` (Biased) | Omitted | — | — | `0.767%` (FALSE PASS) | **True (INVALID)** | — |
| **`A5-M1` (Full Ledger + Cluster CP, $G=12$)** | **`0.8970`** | **`0.05203`** | **`40.08%`** | **`null` (`0.0` actual CU)** | `27.765 CU` (`7.657 mm/CU`)* | **`22.092%`** | **False** | **False (Shadow Only)** |
| **`A5-M2` (Full Ledger + Kish DEFF / Jeffreys)** | **`0.8970`** | **`0.05203`** | **`40.08%`** | **`null` (`0.0` actual CU)** | `27.765 CU` (`7.657 mm/CU`)* | `3.14%` ($\rho=.10$) / `6.59%` ($\rho=.25$) / `12.07%` ($\rho=.50$) / **`22.09%`** ($\rho=1.0$) | **False** | **False (Shadow Only)** |

*\*Model cloud CU is an analytical estimate, not measured cloud consumption. Complexity: $O(1)$ per band.*  
*Counterexample:* Even at optimistic intra-cluster correlation $\rho = 0.10$, `0/389` cubes across `12` locations gives $n_{\text{eff}} = 93.92$ and $U_{0.95} = 3.14\% > 1\%$; treating cubes as independent falsely drops $U_{0.95}$ below `1%`.

---

## 4. T10-C Tournament: CT-Only Substrate (C1) & Stroke Geometry (C2)

![Figure 2: T10-C diagnostic summary on local synthetic fixtures (seed 42). (A) CT-only substrate classification metrics across 8.640 and 9.362 µm pitches comparing legacy unmasked void-first intensity derivative against masked Weingarten/turn-back operators (n=96 tiles per pitch). (B) Legacy C1 confusion matrix at 8.640 µm showing 0/8 clean-boundary fold recall and 100% false alarms on missing-boundary intact tiles. (C) T10-C2 review burden (minutes) to achieve matched 90% positive event recall across both voxel pitches with and without optional C1 rim masks. (D) Positive subtype recall (%) at a matched 30-minute review budget showing rescue of tiny real marks and thick/truncated strokes relative to pointwise p99.](assets/t10c_substrate_morphology_diagnostics.png)

### 4.1 Operator C1 · CT-Only Substrate & Structural Defect Classifier (Strictly Prediction-Free)

**Epistemic Guardrail:** The legacy classifier assigned `0` fold-crest labels across `798` accepted `3 mm` tiles while two reviewers saw folds in selected larger fields of unverified membership in those `798` tiles; **no real-CT recall rate is inferred from that comparison**.

#### Competing Mechanisms

1. **Baseline (`C1-Base`, `LegacyVoidFirstIntensityDerivative`):** Routes macro-voids first (`mean(CT < 200) > 0.20`), then thresholds unmasked smoothed 2D CT intensity gradient (`‖∇I‖ > 75`).
   - *Counterexample (Measured):* On clean interior folds (smooth intact CT intensity, strong normal rotation), recall is **`0.0%` (`0/8`)**; on intact tiles with a missing-data zero-padded strip, unmasked gradients trigger **`100.0%` false-positive rate (`8/8`)**, mislabeling intact edges as cavities or folds!
2. **Competitor 1 (`C1-M1`, `MaskedWeingartenCompressionTurnBack`) — RANK 2 (Smallest Defensible):**
   - *Equations:* Erode valid interpolation + tissue mask by `3×3` stencil (`stencil_tissue`) so no derivative crosses missing/padded boundaries; log pre- and post-exclusion valid fraction and censoring fraction $f_{\text{cens}} = \frac{|M_{\text{acq}} \setminus M_{\text{stencil}}|}{|M_{\text{acq}}|}$. Compute physical shape-operator Frobenius norm in $\text{mm}^{-1}$:
     $$\|\nabla_S \mathbf{n}\|_F(y,x) = \sqrt{\left\|\frac{\partial \mathbf{n}}{\partial y_{\text{mm}}}\right\|_2^2 + \left\|\frac{\partial \mathbf{n}}{\partial x_{\text{mm}}}\right\|_2^2}$$
     Combine $Q_{95}(\|\nabla_S \mathbf{n}\|_F)$, normal turn-back $\min \cos\theta$, CT-only inter-sheet compression ratio $c_{\text{comp}} = Q_{10}(d_{\text{sheet}})/Q_{50}(d_{\text{sheet}})$, and acquired-mask-only air-component PCA elongation (compact void $\ge 0.35\,\text{mm}^2 \Rightarrow$ `observable_cavity`; linear fissure elongation $\ge 3.2 \Rightarrow$ `tear`). Crucially, `observable_cavity` is preserved even when `tissue_frac` is low or the tile abstains (`unknown`).
   - *Complexity:* $O(HW)$ time and memory per tile (`~6 ms` / tile on CPU).
   - *Counterexample:* Severe high-frequency per-pixel surface-normal jitter on rough unsmoothed tracks can inflate finite-difference $\|\nabla_S \mathbf{n}\|_F$.
3. **Competitor 2 (`C1-M2`, `MultiScaleMaskedHessianConflictAware`) — RANK 1 (Noise-Robust):**
   - *Mechanism:* Applies physical-scale normalized Gaussian convolution ($\sigma = 0.08\,\text{mm}$, automatically scaled by `voxel_pitch_um`) to the unit normal field before differentiating (`valid_core = w > 0.75`), computes continuous fold belief $b_{\text{fold}} \in [0, 1]$, and explicitly abstains (`unknown`) under high censoring (`> 35%`) with borderline belief (`0.38 ≤ b_fold < 0.55`).
   - *Complexity:* $O(HW)$ time and memory (`~7 ms` / tile).
   - *Counterexample:* Over-smoothing a razor-sharp micro-crease narrower than `0.08 mm` can damp peak curvature; mitigated by combining with `C1-M1` turn-back cosine.

#### Measured T10-C1 Benchmark Across Both Pitches (`n = 96` Tiles/Pitch, 50% Missing-Data Boundaries, Seed `42`)

| Pitch (µm) | Operator | Overall Acc. | Clean-Boundary Fold Recall | All-Fold Recall / Prec. | `observable_cavity` Flag Recall | Intact Missing-Boundary FP | Non-Unknown Coverage | Pre / Post Stencil Valid | Mean Censoring |
|---:|---|---:|---:|---|---:|---:|---:|---|---:|
| `8.640` | `C1-Base` Legacy | `0.3229` | **`0.0000`** | `0.4375 / 0.4375` | `0.7500` | **`1.0000`** | `1.0000` | `1.000 / 1.000` | `0.000` |
| `8.640` | `C1-M1` Masked Weingarten | `1.0000` | **`1.0000`** | `1.0000 / 1.0000` | **`1.0000`** | **`0.0000`** | `1.0000` | `0.700 / 0.696` | `0.132` |
| `8.640` | `C1-M2` Multi-Scale Conflict | `1.0000` | **`1.0000`** | `1.0000 / 1.0000` | **`1.0000`** | **`0.0000`** | `1.0000` | `0.700 / 0.696` | `0.132` |
| `9.362` | `C1-Base` Legacy | `0.3229` | **`0.0000`** | `0.4375 / 0.3333` | `0.7500` | **`1.0000`** | `1.0000` | `1.000 / 1.000` | `0.000` |
| `9.362` | `C1-M1` Masked Weingarten | `1.0000` | **`1.0000`** | `1.0000 / 1.0000` | **`1.0000`** | **`0.0000`** | `1.0000` | `0.704 / 0.700` | `0.131` |
| `9.362` | `C1-M2` Multi-Scale Conflict | `1.0000` | **`1.0000`** | `1.0000 / 1.0000` | **`1.0000`** | **`0.0000`** | `1.0000` | `0.704 / 0.700` | `0.131` |

*(Per-class breakdown for `C1-Base` at `8.640 µm`: `intact` recall `0.50`/prec `0.30`; `cavity` `1.00`/`0.30`; `tear` `0.00`/null; `fold` `0.44`/`0.44` [entirely from missing-boundary jumps!]; `mixed` `0.00`/null; `unknown` `0.00`/null [all `16` heavily missing tiles mislabeled `cavity`]. `C1-M1` & `C1-M2` achieve `1.00`/`1.00` across all 6 classes on the synthetic stress suite; real-CT performance remains unmeasured and left blank in Section 5.)*

---

### 4.2 Operator C2 · Prediction-Dependent Stroke Geometry & Morphology Descriptors

**Scope & Guardrails:** Morphology NEVER feeds back into acquisition (`A`) or CT registration. Width range **`0.15–0.45 mm`** is treated strictly as an **exploratory descriptor**, never a hard veto. Downstream Commission 10A (`B`/`D`) operates cleanly when `C1` or `C2` features are `null`.

#### Competing Mechanisms

1. **Baseline (`C2-Base`, `PointwiseP99Only`):** Ranks components by 99th-percentile frozen prediction value inside the footprint. *Counterexample:* Bright isotropic **specks**, razor-thin **interface glints**, **boundary fragments**, and **rim-following responses** routinely exceed genuine strokes in `p99`, inflating review burden for `90%` recall to `64.17 min` and collapsing `tiny_real_mark` recall at 30 min to **`0.0%`**.
2. **Competitor 1 (`C2-M1`, `PhysicalSkeletonWidthBranchingPersistence`) — RANK 2 (Smallest Defensible):** Computes physical area (`mm²`), PCA connected length (`mm`), medial distance-transform width (`2 · median(EDT)` in `mm`, with exploratory `0.15–0.45 mm` indicator), skeleton branch count, 7-level threshold persistence integral $\bar{R} = \frac{1}{7}\sum_{k=1}^7 \frac{|C \cap \{p \ge \tau_k\}|}{|C|}$, `boundary_contact_frac`, and optional C1 `rim_contact_frac`. Softly down-weights ultra-thin fibers (`< 0.10 mm`), isolated specks, boundary smears, and rim huggers without vetoing tiny marks or thick strokes. *Complexity:* $O(K \cdot HW)$ per patch. *Counterexample:* A short **truncated stroke** cut off near a tile edge with moderate boundary contact receives slight length attenuation unless rescued explicitly (`C2-M2`).
3. **Competitor 2 (`C2-M2`, `SuperlevelBarcodeAndCurvilinearRibbon`) — RANK 1:** Combines multi-threshold persistence with 0D superlevel lifespan $L_0 = (p_{\max} - \tau_0)\cdot f_{\ge 0.55 p_{\max}}$, ribbon width uniformity $\exp(-0.8\max(\text{CV}_w - 0.35, 0))$, **truncated-stroke rescue** (preserves full length factor when `truncated_at_boundary=True` and stroke width `≥ 0.22 mm` without hugging the full boundary), and **explicit abstention** (`abstain=True`, charged `+15 s` extra review time!) when `0.45 ≤ boundary_contact_frac ≤ 0.65`. *Complexity:* $O(K \cdot HW)$ per patch. *Counterexample:* A genuinely thick, irregular ink blot (`CV_w > 0.8`) can be down-weighted relative to clean uniform strokes; kept non-vetoing so D still preserves audit visibility.

#### Measured T10-C2 Matched-Recall (`90%`) & Matched-Budget (`30 min`) Comparison (`n = 160` Components/Pitch, `60` Positives / `100` Artifacts, Seed `42`)

| Pitch (µm) | Operator & C1 Coupling | Min to 90% Recall | Prec. @ 90% Recall | FP @ 90% Recall | Recall @ 30 min | Artifact FP @ 30 min | Subtype Recall @ 30 min (`Std / Tiny / Thick-Trunc`) | Abstentions |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| `8.640` | `C2-Base` Pointwise `p99` | `64.17` | `0.351` | `100` | `0.100` | `0.660` | `0.25 / 0.00 / 0.05` | `0` |
| `8.640` | `C2-M1` Skeleton (No C1) | `31.25` | `0.720` | `21` | `0.867` | `0.200` | `1.00 / 0.70 / 0.90` | `0` |
| `8.640` | **`C2-M1` Skeleton (+C1)** | **`23.75`** | **`0.947`** | **`3`** | `0.950` | `0.150` | `1.00 / 0.85 / 1.00` | `0` |
| `8.640` | `C2-M2` Barcode (No C1) | `31.25` | `0.720` | `21` | `0.867` | `0.200` | `1.00 / 0.65 / 0.95` | `20` |
| `8.640` | **`C2-M2` Barcode (+C1)** | **`23.75`** | **`0.947`** | **`3`** | **`0.967`** | **`0.140`** | **`1.00 / 0.90 / 1.00`** | `20` |
| `9.362` | `C2-Base` Pointwise `p99` | `64.17` | `0.351` | `100` | `0.067` | `0.680` | `0.15 / 0.00 / 0.05` | `0` |
| `9.362` | `C2-M1` Skeleton (No C1) | `31.67` | `0.711` | `22` | `0.867` | `0.200` | `1.00 / 0.65 / 0.95` | `0` |
| `9.362` | **`C2-M1` Skeleton (+C1)** | **`23.75`** | **`0.947`** | **`3`** | **`0.983`** | **`0.130`** | **`1.00 / 0.95 / 1.00`** | `0` |
| `9.362` | `C2-M2` Barcode (No C1) | `32.92` | `0.683` | `25` | `0.850` | `0.210` | `1.00 / 0.60 / 0.95` | `15` |
| `9.362` | `C2-M2` Barcode (+C1) | `24.58` | `0.915` | `5` | **`0.983`** | **`0.130`** | **`1.00 / 0.95 / 1.00`** | `15` |

---

## 5. Paired Ablation Table Design & Partition / Embargo Protocol

### 5.1 Partitioning, Physical Grouping & Embargo Rules (`verify_partition_and_embargo`)

1. **Development-Only Historical Panels:** All previously exposed stress cases and historical panels stay strictly in `development`. The legacy purported positive/negative CT pair (`85%` field overlap, both containing ink labels) is hard-blocked (`EXCLUDED_HISTORICAL_PAIR_IDS`) from `calibration` and `acceptance`.
2. **Physical-Event Grouping:** Neighboring faces (`+n`/`-n`), phase shifts (`0` vs `96 mod 192`), repeats, and all derived crops inherit one `physical_event_group_id` and cannot split across `development`, `calibration`, and `acceptance`.
3. **Scale-0 XY Embargo:** Every evaluation block (`development`, `calibration`, `acceptance`) must satisfy Chebyshev separation $\max(\Delta y, \Delta x) \ge \max(256\,\text{px}, \text{largest\_XY\_patch}) + h_{\text{eval}} + h_{\text{train}}$ from every learned-stage training footprint in the same scan domain.
4. **Mandatory Acceptance Strata & Descriptive LOBO:** The one-use `acceptance` partition must contain: (a) independently verified positives, (b) small and truncated positives, (c) separate parallel strokes, and (d) verified ink-free artifact blocks. Unknown labels stay `unknown`. Fixed `3 × 3 mm` leave-one-band-out (LOBO) summaries remain strictly descriptive—no inferential tail probabilities, EVT extrapolation, discovery flags, or text claims. Paired block-level uncertainty is reported per scan domain (`8.640 µm` and `9.362 µm` separately); retain the frozen baseline if evidence is insufficient.

### 5.2 Paired Ablation Matrix (Measured Synthetic vs Unavailable Real-CT / Cloud-CU Left Blank)

| Ablation Arm | Operators Enabled | Synthetic `8.640 µm` Measured (Seed `42`) | Synthetic `9.362 µm` Measured (Seed `42`) | Real-CT Dev (`8.640 µm`) | Real-CT Dev (`9.362 µm`) | One-Use Acceptance (Paired Δ & 95% Block CI) | Actual Cloud CU (Measured) |
|---|---|---|---|---|---|---|---|
| **Arm 0 (Frozen Baseline)** | `A1-Raw + A2-Cap14 + A3-Base + A4-Base + A5-Base + C1-Base + C2-Base` | Corrug. run `7.67 mm`; `0%` clean fold rec.; `64.17 min` @ `90%` C2 rec. | `0%` clean fold rec.; `64.17 min` @ `90%` C2 rec. | | | | |
| **Arm 1 (+T10-A1 Triage)** | Replace `A1-Raw` with `A1-M1` (Shadow-Only) | `3/3` invalid rejected; `8/8` valid/usable retained incl. `<0.01` resampled | `3/3` invalid rejected; `8/8` valid/usable retained | | | | |
| **Arm 2 (+T10-A2 Two-Row)** | Arm 1 + `A2-M1` (`B=30` corrug. / `B=36` exit) | Corrug. `21.78 mm` (`3` drops); Radial exit `16.38 mm` | *(Pitch-scaled identical topology)* | | | | |
| **Arm 3 (+T10-A2 Minimax)** | Arm 1 + `A2-M2` (Moving Aperture, `B=30`/`36`) | Corrug. **`34.89 mm`** (`0` drops); Radial exit **`35.48 mm`** | *(Pitch-scaled identical topology)* | | | | |
| **Arm 4 (+T10-A3/A4/A5)** | Arm 3 + `A3-M1` + `A4-M2` + `A5-M1/M2` | Arc/area err `4e-6`; Seam caught (`12.87 vs 2.48 µm`); `U95=22.09%` (`G=12`) | Arc/area err `4e-6`; multi-defect run `4.2974 mm` | | | | |
| **Arm 5 (+T10-C1 CT-Only)** | Arm 4 + `C1-M2` (CT-only, masked stencils) | Clean fold rec. `1.00`; Bnd. FP `0.00`; Cens. `13.2%` | Clean fold rec. `1.00`; Bnd. FP `0.00`; Cens. `13.1%` | | | | |
| **Arm 6 (+T10-C2 No C1)** | Arm 4 + `C2-M2` (`use_c1_features=False`) | `31.25 min` @ `90%` rec. (`prec=0.720`, `20` abs.) | `32.92 min` @ `90%` rec. (`prec=0.683`, `15` abs.) | | | | |
| **Arm 7 (Full Proposed)** | Arm 5 + `C2-M2` (`use_c1_features=True`) | **`23.75 min`** @ `90%` rec. (`prec=0.947`, `96.7%` rec @ 30m) | **`24.58 min`** @ `90%` rec. (`prec=0.915`, `98.3%` rec @ 30m) | | | | |

*(Blank cells in columns 5–8 indicate real-CT and cloud-CU evaluations that are unavailable under the local-synthetic-only commission rules and MUST NOT be imputed.)*

---

## 6. Runtime, Memory & I/O Benchmarks: Measurements vs Predictions

### 6.1 Actually Measured Performance (Local CPU Streaming, Seed `42`)

Measured directly via `run_streaming_resource_benchmark(seed=42)` using `time.perf_counter()`, `tracemalloc`, and `resource.getrusage(RUSAGE_SELF)` on Linux Python `3.12.16` (NumPy `2.3.5`, SciPy `1.18.1`):

| Stage / Resource Metric | Measured Value (Local CPU Synthetic) | Notes |
|---|---:|---|
| Total streaming wall time | **`8.8019 s`** | All T10-A & T10-C stages combined |
| — `T10-A1` triage (`11` probes × `48³`, `M1` + `M2`) | `0.9427 s` | `~43 ms` per probe per operator |
| — `T10-A2` corridor (`3` planners × `400` arc pts) | `3.5186 s` | Dominated by pairwise candidate-cell margin matrix |
| — `T10-A3` continuity (`2` surfaces, `M1` + `M2`) | `0.2149 s` | Exact 3D arc + single Jacobian + 4 window sizes |
| — `T10-A4` phase audit (`5` runs × `256×384`, `M2` bootstrap) | `0.1231 s` | Includes 500-draw paired block bootstrap |
| — `T10-C1` substrate (`96` tiles × `48×48`, `M1` + `M2`) | `1.3047 s` | `~6.8 ms` per tile per operator |
| — `T10-C2` morphology (`160` comps × `64×64`, `M1` + `M2`) | `2.6961 s` | `~8.4 ms` per component per operator |
| Simulated buffer copy I/O (`io_copy_s`) / sync (`sync_serialize_s`) | `0.00141 s` / `0.00179 s` | Local in-memory streaming copy & JSON record check |
| Total bytes streamed | **`33.04 MB`** | Explicit array byte accounting |
| Peak Python heap (`tracemalloc`) / Process max RSS | **`45.33 MB`** / **`211.35 MB`** | **`2.06%` of 10 GB budget** (`within_10gb_budget = True`) |
| Actual cloud CU / Yield per actual cloud CU | `0.0` / **`null`** | Strictly undefined on local run |

### 6.2 Analytical Scaling Predictions (NOT Measured — Explicitly Distinguished)

- **Full-scale `128³` probe triage (`8` probes/band, float32):** `128³ / 48³ = 18.96×` voxel volume (`8.0 MB` raw per probe). Predicted single-probe streaming memory is `~64 MB` (`< 1%` of a `10 GB` GPU or CPU host) and predicted CPU runtime for `A1-M1` is `~0.6–0.9 s` per `128³` probe (`~5–7 s` per 8-probe band), or `< 0.15 s` on a 10 GB GPU with CuPy/PyTorch separable 3D convolutions.
- **Full-scale `256³` cube band (`36` XY × `3` Z = `108` cubes):** Streaming 1 cube at a time (`64 MB` float32, `~256 MB` with halo/gradients) keeps peak memory strictly `< 1.0 GB`, leaving `> 9 GB` headroom on a `10 GB` GPU for the frozen neural inference model.
- **Real disk/network I/O caveat:** Local synthetic `io_copy_s` (`1.4 ms`) does NOT reflect real Zarr/chunked NVMe or remote object-store latency; full-ledger `A5-M1` must measure real wall-clock storage read time during real-CT development runs.

---

## 7. Falsifiable Reasons to Reject This Proposal (Kill Criteria)

Reject the affected operator(s) and **retain the frozen baseline** if any of the following occur during real-CT development or one-use acceptance testing:

1. **Corridor Moving-Aperture Drift (`A2-M2` Kill Criterion):** On real scrolls with dense touching wraps, moving the search aperture with live tracking increases track-switch rate by `> 2` percentage points or fails to increase `longest_stable_run_mm` per realized cube over `A2-M1` (`ContiguousTwoRowDeduplicated`) across paired bands.
2. **Triage Resampling Overhead Exceeds Yield Gain (`A1-M1` Kill Criterion):** Targeted resampling on weak-probe bands (`< 0.01`) consumes `> 15%` of total local wall time (including real chunk I/O) without recovering additional validated continuous sheet length, OR rejects even **one** manually confirmed valid-data chunk (`false invalid-input rejection > 0`).
3. **Underpowered Shadow Skip Risk (`A5` Kill Criterion):** Shadow skip evaluation cannot accumulate at least `299` truly independent usable physical units with `0` discards (or `U_0.95 > 1%` under cluster-collapsed Clopper-Pearson). Active skipping MUST remain permanently unauthorized.
4. **Excessive Stencil Censoring in Narrow Bands (`C1-M1/M2` Kill Criterion):** Masked `3×3` derivative stencils + multi-scale normalized smoothing censor `> 30%` of otherwise valid lamina area in narrow or fragmented real tiles, OR real-CT fold-crest precision on independently annotated aligned tiles falls below `0.50` (indicating curvature noise from tracking errors dominates true fold signal).
5. **Small/Truncated Stroke Harm in Morphology (`C2-M1/M2` Kill Criterion):** At matched review-time budget on the one-use acceptance partition, `C2-M1`/`C2-M2` loses `> 2` percentage points of recall on verified `tiny_real_mark` or `thick_truncated_stroke` positives relative to `C2-Base` (`pointwise p99`), OR fails to cut false-positive review burden by at least `20%` at matched `90%` recall.
6. **Seam-Test False Negative or Pitch Transfer Failure (`A4` / Two-Pitch Kill Criterion):** Expanding cube support fails to reduce boundary `p95` displacement or crossing-flip rate on real half-stride (`96 mod 192`) replays, OR any operator shows `> 10%` performance degradation between the `8.640 µm` and `9.362 µm` scan domains after physical-unit scaling.
7. **Firewall or Leakage Breach (Global Rejection):** Any trace of frozen prediction arrays entering `T10-A` or `T10-C1`, any active scientific skip/hard veto, or any violation of the `max(256 px, largest_XY_patch) + halo` embargo or physical-event partition grouping immediately invalidates the run.

---

## 8. Reproducibility & Verification Provenance

- **Environment:** Python `3.12.16`, NumPy `2.3.5`, SciPy `1.18.1`, pytest `9.2.0`, seed `42`.
- **Verification command:** `pytest -v test_round10b_operators.py` -> **`16 passed in 64.90s` (`exit code 0`)**.
- **Deliverables under `Round 10B Co-scientist/Return/`:**
  - `Round_10B_Co_Scientist_Hypothesis_Tournament.md` (this report)
  - `round10b_operators.py` (deterministic Python 3.12 reference implementation & `round10.v1` validator)
  - `test_round10b_operators.py` (16 falsifiable pytest suites across both pitches)
  - `round10b_measured_results.json` (exact JSON provenance of all measured tournament outputs)
  - `assets/t10a_continuity_corridor_diagnostics.png` & `.svg`
  - `assets/t10c_substrate_morphology_diagnostics.png` & `.svg`
