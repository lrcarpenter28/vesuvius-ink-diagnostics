# Co-Scientist Round 10A Hypothesis Tournament: Bidirectional Sheet Ownership (`T10-B`) & Anti-Transitive Budgeted Event Nomination (`T10-D`)

**Date:** December 20, 2026  
**Commission Scope:** Commission 10A (`T10-B` prioritized + `T10-D`), paired with shared versioned handoff schema `round10.v1` across Commission 10B (`T10-A` coverage planner & `T10-C` substrate/morphology features)  
**Primary Objective:** Prevent the #1 failure mode—**losing real writing when carbonized papyrus sheets touch**—and show **both sides of ambiguous contacts within a fixed reviewer-time budget**, with zero hard vetoes, zero active skips, and zero mutation of frozen prediction stacks.  
**Scan Domains Covered:** `8.640 µm/voxel` and `9.362 µm/voxel` (reported separately throughout)  
**Deterministic Seed & Verification Environment:** `seed = 42` | `Linux-4.19.0-gvisor-x86_64`, Python `3.12.16`, NumPy `2.3.5`, SciPy `1.18.1`, pytest `9.2.0` (`23/23` tests PASSED in `11.90 s`; real-CT / GPU measurements explicitly left blank)

---

## 1. Executive Verdict & Smallest Defensible Implementation

### 1.1 Headline Ranking & Recommendation

Across six assigned operators (`B1–B4`, `D1–D2`), we evaluated **18 explicit mechanisms** (one simple legacy baseline + two competing mechanisms per operator) under deterministic synthetic stress fixtures (`seed = 42`) spanning both `8.640 µm` and `9.362 µm` voxel pitches.

| Priority | Operator | Ranked Winner | Runner-Up (Why Not Winner) | Simple Baseline (Failure Mode) |
|:---:|---|---|---|---|
| **1 (Highest)** | **B1 · 3D Bidirectional Neighbors & Geometry** | **`B1-2` Physical Bidirectional 3D + Terminal-Ray Probe** | `B1-1` Both-sides index-adjacent (misses nonconsecutive tracks & unindexed outer sheets) | `B1-0` Legacy next-track-only prefix crop (overlooks `-1` touching sheet) |
| **2** | **B3 · Voxel-Level Source Attribution** | **`B3-2` Per-Pixel Max-Contributor Weight Tracing + Exclusive Recomputation** | `B3-1` Potential stencil union (overstates sharing on single-face contacts at `±3 vx`) | `B3-0` Geometric proximity `≤ 45 µm` (100% false-contact rate on `30 µm` single-face strokes) |
| **3** | **B2 · CT-Only Registration & Inverse Check** | **`B2-2` Disjoint-Tile True Reverse Correspondence + Held-Out Patch + Peak Margin** | `B2-1` Swapped-argument symmetric ZNCC (algebraically forces `~0 µm` inverse error on pure noise & periodic fibers) | `B2-0` Pooled prediction-mask shift search (leaks downstream predictions into geometry) |
| **4** | **B4 · Rim/Artifact Challenge & Dispositions** | **`B4-2` Multi-Cue Non-Veto 5-Disposition Router (Optional-C Safe)** | `B4-1` Legacy-cutoff hard veto (vetoes true truncated strokes and single-face contacts) | `B4-0` Legacy `0.16` + global correlation (misses serrated rims with global `r ≈ 0.30`) |
| **5** | **D1 · Anti-Transitive Event Grouping** | **`D1-2` Complete-Linkage Clique Clustering + Dual-Face Bundles** | `D1-1` Single-linkage connected components (transitively merges distinct `A` & `C` across bridge `B` and collapses parallel wraps) | `D1-0` Greedy spatial + whole-track suppression (destroys same-track separated marks & parallel wraps) |
| **6** | **D2 · Fixed-Budget Nomination & Safeguards** | **`D2-2` Sublinear Cost-Damped B+D Budgeted Nominator + Complete Audit Table** | `D2-1` Top-K score-only at matched budget (`12.5%` duplicate rate, `2.78 FP/cm²`, wastes budget on rims) | `D2-0` Legacy Top-1 per band (`35.3%` recall, `0/2` dual-face contacts visible) |

### 1.2 Smallest Defensible Implementation (Minimum Viable Deployment Package)

If real-CT deployment bandwidth is constrained, the **smallest defensible implementation** that closes Wave 10's primary failure modes without introducing unvalidated cutoffs or new models consists of **four strictly read-only modules** (`Round 10A Co-scientist/Return/turn10a_operators.py`, ~1,200 core LOC excluding fixtures, zero neural training, zero `P_3d` mutation):

1. **`B1-2` Bidirectional 3D Neighbor + Terminal Outer Ray Probe:** Queries all tracks in the local block (including nonconsecutive IDs) on both `+n` and `-n` sides using mid-surface + two-tangent normals, decomposes signed normal / Euclidean / tangential residuals, and casts CT-only outer rays beyond terminal tracks.
2. **`B2-2` CT-Only Disjoint-Tile Bidirectional Registration:** Masked FFT ZNCC over `±250 µm` (zero-inclusive, both signs) with disjoint-tile forward/reverse estimation, held-out CT patch ZNCC, and peak-to-second-peak margin (`r1 − r2`) to reject pure noise and periodic papyrus fibers.
3. **`B3-2` + `B4-2` Max-Contributor Weight Tracing & Non-Veto 5-Disposition Router:** Traces exact positive-weight trilinear contributors to each per-pixel thin-shell maximum (splitting ties equally, excluding zero weights and padding, requiring `±8 vx` stack support), recomputes exclusive-source response, abstains when exclusive evidence vanishes, separates serrated void rims from true truncated strokes via intact-tissue continuation, and routes into the five exact dispositions without any hard veto.
4. **`D1-2` + `D2-2` Anti-Transitive Dual-Face Grouping & Budgeted Nominator:** Prevents `A–B–C` transitive chaining, preserves same-track separated marks and parallel wraps, bundles touching ambiguous faces into dual-face review slots charged honestly against total reviewer time, allows `0..3` items per band (`0` on noise bands), and logs every opportunity in an audit table.

![Figure 1: Round 10A measured synthetic diagnostic synthesis across (A) B3 proximity vs. potential-stencil vs. actual max-contributor symmetric overlap at 8.640 µm showing zero max-contributor sharing on 30.2 µm single-face contacts and 0.644 sharing on touching contacts, (B) B2-2 CT-only true-inverse registration passing identical, even (+4, -6 px), and odd (-3, +5 px) shifts while rejecting independent noise and periodic papyrus fibers that defeat swapped-NCC, (C) T10-D matched-budget (960 s) comparison lifting verified recall from 0.35 to 0.76 with 0.00 duplicate rate, 0.00 conditional baseline loss, and 100% dual-face ambiguous visibility, and (D) paired block-level 95% recall-loss upper bounds versus the +2.0 pp non-inferiority margin highlighting the exact N >= 149 small-sample power safeguard on 4-block subgroups.](round10a_operator_diagnostics.png)

---

## 2. Shared Interface Specification (`round10.v1`) & Hard Firewalls

### 2.1 Governance & Epistemic Invariants

Every operator in `turn10a_operators.py` and `test_round10a_operators.py` enforces the following non-negotiable rules:

| Invariant | Enforcement Mechanism | Verification Status |
|---|---|---|
| **Local arrays & synthetic fixtures only** | Zero cloud calls, zero external downloads, zero neural training, zero raw scroll coordinates | **VERIFIED** (`turn10a_operators.py`) |
| **Immutable frozen predictions & cutoffs** | `array_sha256(pred_stack)` pre/post assertion inside `B3-2`; legacy `0.16` cutoff kept read-only | **VERIFIED** (`pytest`, `0 B` mutated) |
| **Eligible lower-two-thirds material only** | `lower_two_thirds_eligible` boolean hard-validated on both `Round10PointRecord` and `Round10ComponentRecord` | **VERIFIED** (`test_upper_one_third_material_rejected`) |
| **Excluded 85%-overlap calibration pair** | `validate_calibration_exclusions` blocks `legacy_85pct_overlap_pos_neg_pair` & `old_purported_pos_neg_ct_pair` | **VERIFIED** (`test_calibration_excludes_85pct_overlap_pair_and_enforces_xy_embargo`) |
| **No missing-as-zero coercion** | `Round10PointRecord.validate()` raises `ValueError` if any unacquired/invalid pixel holds a finite CT or pred value (including `0.0`); unknown scalars require `value=None` + `reason` | **VERIFIED** (`test_unsupported_missing_sample_as_zero_rejected`) |
| **CT-only registration & geometry firewall** | `B1-2` and `B2-2` never read predictions or labels (`B2-2` signature excludes `pred_stack`); replacing `pred_stack` with random noise produces `0.0` drift | **VERIFIED** (`test_ct_geometry_and_registration_invariant_to_predictions`) |
| **Optional Commission 10B (`C`) tolerance** | `morphology_features` partitions `ct_only_substrate` vs. `pred_dependent_shape`; both default to `None` and `B4-2`/`D1-2`/`D2-2` execute cleanly when absent | **VERIFIED** (`c_features_used == False` in pytest) |
| **Strictly descriptive `3 × 3 mm` LOBO** | `summarize_lobo_3x3mm_descriptive` fixes box size to `(3.0, 3.0)` mm and rejects any `p_value`, `tail_prob`, `evt`, `discovery_flag`, or `text_claim` field | **VERIFIED** (`test_lobo_3x3mm_strictly_descriptive_only`) |
| **Zero active skip / zero hard veto** | `B4-2` sets `hard_veto_applied = False` across all five dispositions; `B4-1` hard veto exists solely as a falsified tournament comparator | **VERIFIED** (`pytest`) |
| **Material identity kept open** | No operator emits "ink", "mineral", "salt", or "letter" claims; brightness/void/proximity alone never diagnose ink or sheet identity | **VERIFIED** (`material_identity_claimed == False`) |

### 2.2 Typed Schema (`round10.v1`)

#### A. Per-Point Record (`Round10PointRecord`)

| Field | Type / Shape | Units / Convention | Null & Masking Rule |
|---|---|---|---|
| `schema_version` | `str` | `"round10.v1"` | Required exact match |
| `block_id`, `track_id`, `sample_id` | `str` | Opaque local identifiers | Never expose raw scroll coordinates |
| `pitch_um` | `float` | `8.640` or `9.362` µm/vx | Validated against supported pitches |
| `position_zyx_vx` | `float64[..., 3]` | Native voxels, ZYX order | Local opaque block frame |
| `tangent_u_zyx`, `tangent_v_zyx` | `float64[..., 3]` | Unit vectors (ZYX) | Normalized surface partial derivatives |
| `unit_normal_zyx` | `float64[..., 3]` | Unit vector (ZYX) | $\hat{\mathbf{n}} = (\mathbf{t}_u \times \mathbf{t}_v)/\|\mathbf{t}_u \times \mathbf{t}_v\|$ |
| `mid_surface_correction_vx` | `float64` | Signed native voxels along $\hat{\mathbf{n}}$ | Applied before neighbor projection |
| `signed_depth_offsets_vx` | `float64[D]` | Signed native voxels (`[-8..+8]`) | Preserves `sign_convention` |
| `ct_stack`, `pred_stack` | `float32[..., D]` | Raw CT units / frozen pred `[0,1]` | `NaN` (`null` in JSON) wherever unsupported |
| `mask_acquired`, `mask_valid_sheet`, `mask_valid_interp`, `mask_tissue` | `bool[..., D]` | Explicit binary support masks | Support $= \text{acq} \land \text{sheet} \land \text{interp}$ |
| `area_mm2`, `area_reason` | `Optional[float]`, `Optional[str]` | $\text{mm}^2$ | `null` requires non-empty `area_reason` |
| `source_sample_ids`, `interp_weights` | `int64[..., K]`, `float32[..., K]` | Voxel IDs (`-1` absent), weights $\ge 0$ | Zero weights and padding excluded |
| `sign_convention`, `transform_version` | `str`, `str` | Explicit version strings | Preserved across all transforms |
| `lower_two_thirds_eligible` | `bool` | Axial eligibility flag | Must be `True` for processing |

#### B. Per-Component Record (`Round10ComponentRecord`)

| Field | Type | Separation / Semantics |
|---|---|---|
| `component_id`, `block_id`, `band_id`, `track_id` | `str` | Opaque IDs; `pitch_um` recorded per component |
| `footprint_pixel_count`, `footprint_bbox_uv`, `area_mm2`, `area_reason` | `int`, `4-tuple`, `Optional[float]`, `Optional[str]` | Local UV footprint + metric area (`null` + reason if unknown) |
| `neighbor_track_ids`, `neighbor_side_reasons` | `Dict["plus_side"\|"minus_side", Optional[str]]` | Supports nonconsecutive IDs & explicit `null` with unknown-side reason |
| `evidence_by_side`, `uncertainty_by_side` | `Dict["self"\|"plus_side"\|"minus_side", Dict]` | Signed normal, Euclidean, tangential, CT ZNCC, overlap, exclusivity, cycle error |
| `geometry_flags` | `Dict[str, bool]` | `projection_collision`, `fold_back`, `track_swap`, `surface_exit`, `terminal_track`, `unresolved_outer_interface`, `insufficient_stack_support` |
| `morphology_features` | `{"ct_only_substrate": Optional[Dict], "pred_dependent_shape": Optional[Dict]}` | Commission 10B (`C`) optional handoff; both may be `null` |
| `exclusion_reason` | `Optional[str]` | Structural ineligibility only (never an active skip or hard veto) |
| `event_id` | `Optional[str]` | Event membership assigned by `D1` |
| `acquisition_decision` | `str` | Strictly separated from downstream `review_disposition` |
| `review_disposition` | `str` | Exact 5-class enum: `supported_localization`, `ambiguous_contact`, `insufficient_support`, `unresolved_outer_interface`, `rim_adjacent_review` |
| `review_costs_sec` | `Dict[str, float]` | Itemized `base_view_sec`, `extra_views_sec`, `ambiguous_lane_sec`, `abstention_review_sec`, `total_review_sec` |

### 2.3 Tiny Validated Synthetic `round10.v1` Example

Generated and validated by `build_tiny_round10_v1_example()` (note unsupported tail voxel index `16` masked as `false`/`null`, never `0.0`, and optional `C` features omitted as `null`):

```json
{
  "schema_version": "round10.v1",
  "point_example": {
    "block_id": "blk_syn_001", "track_id": "trk_014", "sample_id": "smp_014_00012",
    "pitch_um": 8.64, "position_zyx_vx": [64.0, 40.5, 32.0],
    "tangent_u_zyx": [0.0, 0.0, 1.0], "tangent_v_zyx": [1.0, 0.0, 0.0],
    "unit_normal_zyx": [0.0, 1.0, 0.0], "mid_surface_correction_vx": 0.25,
    "signed_depth_offsets_vx": [-8, -7, "...", 7, 8],
    "ct_stack": [118.0, "...", 140.0, "...", 118.0, null],
    "pred_stack": [0.06, "...", 0.48, "...", 0.06, null],
    "masks": { "acquired": [true, "...", true, false], "valid_sheet": ["..."], "valid_interp": ["..."], "tissue": ["..."] },
    "area_mm2": 7.46496e-05, "area_reason": null,
    "sign_convention": "right_handed_tu_cross_tv_positive_outer_zyx",
    "transform_version": "local_native_zyx_v1", "lower_two_thirds_eligible": true
  },
  "component_example": {
    "component_id": "cmp_blk001_001", "block_id": "blk_syn_001", "band_id": "band_01", "track_id": "trk_014",
    "pitch_um": 8.64, "footprint_pixel_count": 48, "area_mm2": 0.003583,
    "neighbor_track_ids": { "plus_side": "trk_019", "minus_side": null },
    "neighbor_side_reasons": {
      "plus_side": "nonconsecutive_3d_nearest_tissue_supported",
      "minus_side": "terminal_track_ambiguous_outer_probe"
    },
    "morphology_features": { "ct_only_substrate": null, "pred_dependent_shape": null },
    "acquisition_decision": "acquired_eligible_lower_two_thirds",
    "review_disposition": "unresolved_outer_interface",
    "review_costs_sec": { "base_view_sec": 60.0, "extra_views_sec": 30.0, "ambiguous_lane_sec": 0.0, "abstention_review_sec": 0.0, "total_review_sec": 90.0 }
  }
}
```

---

## 3. T10-B Tournament: Bidirectional Ownership & Artifact Warnings (Prioritized)

### 3.1 Operator B1 · Bidirectional 3D Neighbor Discovery & Surface Geometry

#### Mathematical Formulation (`B1-2`)
Given surface parameterization $\mathbf{r}(u, v) \in \mathbb{R}^3$ (native ZYX voxels) and mid-surface correction $m(u, v)$ (vx):
$$\mathbf{t}_u = \frac{\partial_u \mathbf{r}}{\|\partial_u \mathbf{r}\|_2}, \qquad \mathbf{t}_v = \frac{\partial_v \mathbf{r}}{\|\partial_v \mathbf{r}\|_2}, \qquad \hat{\mathbf{n}} = \frac{\partial_u \mathbf{r} \times \partial_v \mathbf{r}}{\|\partial_u \mathbf{r} \times \partial_v \mathbf{r}\|_2}, \qquad \mathbf{r}_{\text{mid}} = \mathbf{r} + m\,\hat{\mathbf{n}}$$
Local surface area element in $\text{mm}^2$ at voxel pitch $p \in \{8.640, 9.362\}\ \mu\text{m}$:
$$dA = \|\partial_u \mathbf{r} \times \partial_v \mathbf{r}\|_2 \cdot \left(\frac{p}{1000}\right)^2$$
For every component vertex $\mathbf{r}_i$ and candidate neighbor vertex $\mathbf{q}_j$ on **any** track $t \ne t_{\text{self}}$ within $d_{\max} = 350\ \mu\text{m}/p$, define $\Delta \mathbf{r} = \mathbf{q}_j - \mathbf{r}_i$:
$$d_\perp = \Delta\mathbf{r} \cdot \hat{\mathbf{n}}_i \quad (\text{signed normal, } \mu\text{m} = p\,d_\perp), \qquad d_E = \|\Delta\mathbf{r}\|_2, \qquad d_\parallel = \sqrt{\max(0, d_E^2 - d_\perp^2)}$$
Side assignment partitions $d_\perp \ge 0$ (`plus_side`) and $d_\perp < 0$ (`minus_side`), filtered by $d_\parallel \le 120\ \mu\text{m}/p$ and requiring neighbor tissue support fraction $\ge 0.25$. Geometry flags trigger when:
- **Projection collision:** opposite-side sign flips on a single neighbor track ($\min(n_+, n_-) \ge \max(2, 0.15 N)$) or many-to-one collapse $1 - |\{\text{nn}_i\}|/N > 0.45$.
- **Fold-back:** $\text{median}(\hat{\mathbf{n}}_i \cdot \hat{\mathbf{n}}_{\text{nb}}) < 0$ or internal normal reversal $\hat{\mathbf{n}}_i \cdot \bar{\mathbf{n}} < 0.25$.
- **Track swap:** secondary track captures $\ge 15\%$ of matched points on the same side.
- **Terminal-track outer probe:** casts rays $\mathbf{r}_i \pm s\,\hat{\mathbf{n}}_i$ for $s \in [4, 18]$ native voxels (`34.6–155.5 µm` at `8.640 µm`; `37.5–168.5 µm` at `9.362 µm`) across component + 2-px surrounding tissue ring into raw CT; marks `confirmed_outer_void` only if $\ge 85\%$ of rays stay $\le 55$ CT and $\le 5\%$ hit tissue ($\ge 100$ CT), otherwise flags `unresolved_outer_interface`.

#### Competing Mechanisms, Complexity, Abstentions & Counterexamples

| Mechanism | Assumptions & Units | Complexity (Time / Space / I/O) | Abstention Rule | Falsifying Counterexample | Rank |
|---|---|---|---|---|---|
| **`B1-0` Legacy Unidirectional** | Track index $k+1$ is physical neighbor; prefix crop aligns UV arrays; voxels/µm | $O(HW)$ / $O(HW)$ / 2 tracks | None (silently leaves `minus_side` unchecked) | Wave 10 touching `-1` sheet (`trk_009` at `-19.0 µm` overlooked while checking `trk_011` at `+155.5 µm`) | 3 (Baseline) |
| **`B1-1` Both-Sides Index-Adjacent** | Physical neighbors must be $k \pm 1$; Euclidean nearest point in voxels/µm | $O(N_{\text{comp}}\log(HW))$ / $O(HW)$ / 3 tracks | Returns `None` only at track index endpoints | Nonconsecutive physical neighbor (`trk_042` at `+64.8 µm` sits between `trk_010` and `trk_011`); terminal track adjacent to unindexed outer sheet | 2 |
| **`B1-2` Physical Bidirectional 3D + Outer Ray Probe** | Smooth $C^1$ surface locally; ZYX native voxels & µm; raw CT available for terminal probes | $O(T_{\text{local}} (HW \log(HW) + N_{\text{comp}} \log(HW)))$ / $O(HW)$ streaming per track / $T_{\text{local}}$ tracks + 1 local CT sub-block | Records `null` + `unresolved_outer_interface` if outer probe hits unindexed tissue, exits volume, or is ambiguous | **Counterexample:** Two tightly folded sheets whose outer unindexed delamination lies beyond `18 vx` (`~160 µm`) or has CT intensity `< 100` (attenuated fragile papyrus) could be misclassified as outer void unless ray span or CT noise floor is adapted per scroll | **1 (Winner)** |

#### Measured Synthetic Results (`B1`, `seed = 42`)

| Scenario / Metric | `8.640 µm` Domain | `9.362 µm` Domain |
|---|---|---|
| `B1-0` Legacy neighbors (`minus` / `plus`) | `None` / `trk_011` (**misses `trk_009`**) | `None` / `trk_011` (**misses `trk_009`**) |
| `B1-1` Both-sides index (`minus` / `plus`) | `trk_009` / `trk_011` (**misses `trk_042`**) | `trk_009` / `trk_011` (**misses `trk_042`**) |
| `B1-2` Physical 3D (`minus` / `plus`) | **`trk_009` (`-19.01 µm`) / `trk_042` (`+64.80 µm`, nonconsecutive)** | **`trk_009` (`-20.60 µm`) / `trk_042` (`+70.22 µm`, nonconsecutive)** |
| `B1-2` Tangential residual / Tissue support | `0.00 µm` / `1.000` (both sides) | `0.00 µm` / `1.000` (both sides) |
| `B1-2` Terminal track (unindexed outer sheet) | `unindexed_outer_tissue_detected` (`hit=1.00`, `peak_CT=149.4`, `unresolved=True`) | `unindexed_outer_tissue_detected` (`hit=1.00`, `peak_CT=149.4`, `unresolved=True`) |
| `B1-2` Terminal track (confirmed outer void) | `confirmed_outer_void` (`void=1.00`, `peak_CT=35.5`, `unresolved=False`) | `confirmed_outer_void` (`void=1.00`, `peak_CT=35.5`, `unresolved=False`) |
| `B1-2` Pathologies (`fold_back` / `projection_collision`) | `True` / `True` | `True` / `True` |

---

### 3.2 Operator B2 · CT-Only Registration & True Inverse Verification

#### Mathematical Formulation (`B2-2`)
Strictly CT-only (`ct_a, ct_b` and valid tissue masks `M_a, M_b`; zero prediction inputs). Over declared physical search region $R_{\text{phys}} = 250\ \mu\text{m}$, integer lag bounds are $L = \lceil R_{\text{phys}} / p \rceil$ (`±29 px` at `8.640 µm`, `±27 px` at `9.362 µm`), strictly including `(0, 0)` and both signs. For any masked images $(A, M_A)$ and $(B, M_B)$, exact masked ZNCC at integer shift $(\Delta u, \Delta v)$ is computed in $O(H W \log(HW))$ via 6 linear-padded 2D FFT cross-correlations:
$$\text{ZNCC}(\Delta u, \Delta v) = \frac{S_{AB} - \frac{S_A S_B}{N}}{\sqrt{\left(S_{A^2} - \frac{S_A^2}{N}\right)\left(S_{B^2} - \frac{S_B^2}{N}\right)}}, \qquad N(\Delta u, \Delta v) = \sum_{u,v} M_A(u,v) M_B(u+\Delta u, v+\Delta v)$$
Native-pitch subpixel refinement fits a 1D parabola along $u$ and $v$ around interior peak $(i_u, i_v)$: $\delta_u = \text{clip}\!\left(\frac{1}{2}\frac{z_{i_u-1} - z_{i_u+1}}{z_{i_u-1} - 2 z_{i_u} + z_{i_u+1}}, -0.5, 0.5\right)$.

**Defeating the Swapped-Argument Algebraic Trap:** Running identical masked ZNCC on $(A, B)$ and $(B, A)$ satisfies $\text{ZNCC}_{BA}(-\Delta u, -\Delta v) \equiv \text{ZNCC}_{AB}(\Delta u, \Delta v)$ identically, forcing $\|\hat{\mathbf{s}}_{AB} + \hat{\mathbf{s}}_{BA}\|_2 \equiv 0$ even on independent white noise! Instead, `B2-2` partitions surfaces into spatially disjoint macro-tiles $\Omega_{\text{even}}$ and $\Omega_{\text{odd}}$:
1. **Forward fit** $\hat{\mathbf{s}}_{\text{fwd}}$ is estimated on $(A|_{\Omega_{\text{even}}}, B)$.
2. **Independent reverse fit** $\hat{\mathbf{s}}_{\text{rev}}$ is estimated on $(B|_{\Omega_{\text{odd}}}, A)$—no algebraic duality with $\hat{\mathbf{s}}_{\text{fwd}}$!
3. **True inverse cycle residual:** $\epsilon_{\text{cyc}} = p \cdot \|\hat{\mathbf{s}}_{\text{fwd}} + \hat{\mathbf{s}}_{\text{rev}}\|_2\ (\mu\text{m})$.
4. **Out-of-fit held-out CT patch validation:** $r_{\text{heldout}} = \text{ZNCC}(A|_{\Omega_{\text{odd}}}, B(\cdot + \hat{\mathbf{s}}_{\text{fwd}}))$.
5. **Peak ambiguity (anti-periodic fiber check):** $r_2 = \max_{\|(\Delta u, \Delta v) - \hat{\mathbf{s}}\|_2 \ge 3} \text{ZNCC}(\Delta u, \Delta v)$, requiring margin $\Delta r = r_1 - r_2 \ge 0.06$.
6. **Optional independent spatial landmarks:** median Euclidean error $p \cdot \text{median}_k \|\mathbf{x}_{A,k} + \hat{\mathbf{s}} - \mathbf{x}_{B,k}\|_2 \le \tau_{\text{cyc}}$.

#### Competing Mechanisms, Complexity, Abstentions & Counterexamples

| Mechanism | Assumptions & Units | Complexity (Time / Space / I/O) | Abstention Rule | Falsifying Counterexample | Rank |
|---|---|---|---|---|---|
| **`B2-0` Legacy Pooled-Activation-Mask Shift** | Prediction activation co-occurs at true physical alignment; px/µm | $O(HW \log(HW))$ / $O(HW)$ / 2 pred tiles | No valid active pixels | **Firewall violation & confirmation bias:** aligns two unrelated ink/artifact blobs on distinct fibers, artificially inflating prediction correlation | 3 (Baseline — Disqualified) |
| **`B2-1` CT-Only Swapped-Argument Symmetric ZNCC** | Translation in `±250 µm`; assumes swapped `(B,A)` tests invertibility | $O(HW \log(HW))$ / $O(HW)$ / 2 CT tiles | `N_joint < 64` | **Measured counterexample:** On independent noise (`r1=0.159`), inverse error is **`2.13 × 10⁻¹¹ µm`**; on periodic fibers (`r1=0.999`), inverse error is **`1.79 × 10⁻¹³ µm`** at wrong shift `(+16, -8) px`! | 2 |
| **`B2-2` Disjoint-Tile True Reverse + Held-Out Patch + Peak Margin** | Local rigidity within tile (`±250 µm`), non-periodic CT texture on at least one patch scale | $3 \times O(HW \log(HW))$ / $O(HW)$ / 2 CT tiles | Rejects (`identifiable=False`, `shift=None`) on weak `r_heldout`, low `r1`, `r1−r2 < 0.06`, `cycle_err > 40 µm` (sensitivity), or landmark mismatch | **Counterexample:** Strong non-rigid local warp or rotation (`> 10°`) across a large tile can inflate split-tile cycle error even when true local correspondence exists -> mitigated by sub-tiling (`<= 64×64` px patches) | **1 (Winner)** |

#### Measured Synthetic Registration Stress Battery (`seed = 42`)

| Stress Case | Method | `identifiable` | Recovered Shift `(du, dv)` px | Cycle / Inv Err (`8.640` / `9.362 µm`) | Peak ZNCC `r1` | Peak Margin `r1−r2` | Held-Out ZNCC | Lag Search Size (`8.640` / `9.362`) |
|---|---|:---:|---|---:|---:|---:|---:|---:|
| **Identical `(0, 0)`** | `B2-2` | **True** | `(0.000, 0.000)` | `0.037` / `0.040 µm` | `1.0000` | `0.4613` | `1.0000` | `3481` / `3025` |
| **Even Shift `(+4, -6)`** | `B2-2` | **True** | `(+3.996, -5.995)` | `0.150` / `0.163 µm` | `1.0000` | `0.4461` | `1.0000` | `3481` / `3025` |
| **Odd Shift `(-3, +5)`** | `B2-2` | **True** | `(-2.994, +4.997)` | `0.110` / `0.119 µm` | `1.0000` | `0.4537` | `1.0000` | `3481` / `3025` |
| **Independent Noise** | `B2-1` Trap | True (FAIL) | `(-6.789, +19.674)` | **`2.13e-11` / `2.30e-11 µm`** | `0.1585` | n/a | n/a | `3481` / `3025` |
| **Independent Noise** | `B2-2` True | **False (PASS)** | `None` | **`62.806` / `68.054 µm`** | `0.1585` | `0.0087` | `0.0849` | `3481` / `3025` |
| **Periodic Fibers** | `B2-1` Trap | True (FAIL) | `(+16.009, -7.996)` | **`1.79e-13` / `1.94e-13 µm`** | `0.9991` | n/a | n/a | `3481` / `3025` |
| **Periodic Fibers** | `B2-2` True | **False (PASS)** | `None` | `0.053` / `0.058 µm` | `0.9991` | **`0.000004`** | `0.9991` | `3481` / `3025` |

---

### 3.3 Operator B3 · Voxel-Level Source Attribution & Max-Contributor Overlap

#### Mathematical Formulation (`B3-2`)
Require full valid stack support through `±8` native voxels (`full_stack_support_2d`). Over common registered footprint $\Omega$ and thin-shell depth window $W$ (`±2 vx`, `±3 vx`, or pitch-matched physical depth `±26.0 µm`), let $w(p, d, v) > 0$ be the strictly positive trilinear interpolation weight (scaled by crop-blend weight $c_p > 0$, excluding zero weights, unsupported samples, and imputed padding) of source voxel $v$ at pixel $p$ and signed depth $d \in W$.

1. **Potential stencil contributor mass** (all depths $d \in W$):
   $$\tilde{w}^{\text{pot}}_A(p, v) = \frac{\sum_{d \in W} w_A(p, d, v)}{\sum_{v'} \sum_{d \in W} w_A(p, d, v')}$$
2. **Actual max-contributor mass** (explicit tie set $\mathcal{T}_A(p) = \{d \in W : |S_A(p, d) - \max_{d' \in W} S_A(p, d')| \le 10^{-7}\}$):
   $$\tilde{w}^{\max}_A(p, v) = \frac{1}{|\mathcal{T}_A(p)|} \sum_{d \in \mathcal{T}_A(p)} \frac{w_A(p, d, v)}{\sum_{v'} w_A(p, d, v')}$$
3. **Directional and symmetric overlap fractions** over common supported footprint $\Omega$:
   $$O^{\max}_{A\to B} = \frac{1}{|\Omega|}\sum_{p \in \Omega}\sum_{v \in \mathcal{V}^*_A(p) \cap \mathcal{V}^*_B(p)} \tilde{w}^{\max}_A(p, v), \qquad O^{\max}_{\text{sym}} = \frac{\sum_{p \in \Omega}\sum_v \min(\tilde{w}^{\max}_A(p,v), \tilde{w}^{\max}_B(p,v))}{\sum_{p \in \Omega}\sum_v \max(\tilde{w}^{\max}_A(p,v), \tilde{w}^{\max}_B(p,v))}$$
4. **Exclusive-source thin-shell response & abstention:** For each pixel $p$, restrict $A$'s depth set to $W^{\text{excl}}_A(p) = \{d \in W : \mathcal{V}_A(p, d) \cap \mathcal{V}^{\text{pot}}_B(p) = \emptyset\}$ (and symmetrically for $B$). Compute $S^{\text{excl}}_A(p) = \max_{d \in W^{\text{excl}}_A(p)} S_A(p, d)$ (or `NaN` if empty), report $\Delta r = r_{\text{all}} - r_{\text{excl}}$, and **abstain** (`abstain_no_exclusive_evidence = True`) if either geometric exclusive support falls below `20%` OR active response ($\ge 0.16$) came from shared max-contributors ($O^{\max}_{\text{sym}} \ge 0.45$) leaving neither face with above-cutoff exclusive signal ($< 0.16$).

#### Competing Mechanisms, Complexity, Abstentions & Counterexamples

| Mechanism | Assumptions & Units | Complexity (Time / Space / I/O) | Abstention Rule | Falsifying Counterexample | Rank |
|---|---|---|---|---|---|
| **`B3-0` Geometric Proximity Proxy** | Separation $\le 45\ \mu\text{m}$ implies shared signal | $O(|\Omega|)$ / $O(|\Omega|)$ / 2 surface coords | Empty common footprint | **Measured counterexample:** Single-face contacting mark at `30.24 µm` has `proximity_fraction = 1.00`, yet `max_contributor_overlap = 0.0018`! | 3 (Baseline) |
| **`B3-1` Potential Stencil Overlap** | Any voxel touched anywhere in `±2` / `±3 vx` counts equally | $O(|\Omega| \cdot |W| \cdot 8)$ / $O(|W|)$ per pixel / 2 stacks | Stack support `< 50%` over `±8 vx` | **Measured counterexample:** Single-face mark at `30.24 µm` (`±3 vx`) shows `potential_stencil_sym = 0.333` (>25% setting!) even though the true signal sits on `A`'s outer `-1.4 vx` depth (`max_contributor_sym = 0.0036`) | 2 |
| **`B3-2` Per-Pixel Max-Contributor Weight Tracing + Exclusive Recomputation** | Trilinear/crop-blend weights faithfully represent sampling operator; `±8 vx` stack available | $O(|\Omega| \cdot |W| \cdot 8)$ / $O(|W|)$ streaming per pixel / 2 stacks | Abstains on `< 50%` `±8 vx` stack support, `< 20%` geometric exclusive support, or zero exclusive signal above `0.16` | **Counterexample:** A 3D neural model with receptive field wider than the thin-shell sampling stencil (`> ±3 vx`) can leak context from an adjacent sheet into exclusive voxels even when `max_contributor_overlap = 0` — hence B3 measures *sampling-level* voxel sharing, not receptive-field independence! | **1 (Winner)** |

#### Measured Synthetic Attribution Table (`8.640 µm` / `9.362 µm`, `seed = 42`)

| Scenario & Depth Window | Med Sep (`µm`) | Prox $\le 45\ \mu\text{m}$ | Potential Sym | Max-Contrib Sym (`A→B` / `B→A`) | `r_all` → `r_excl` | Mean Excl (`A` / `B`) | Abstain? |
|---|---:|---:|---:|---:|---|---|:---:|
| **Shared Contact (`±2 vx`)** | `19.01` / `20.60` | `1.000` | `0.389` / `0.389` | **`0.644`** (`0.995` / `0.784`) | `0.999` → `0.682` | `0.102` / `0.109` | **True** |
| **Shared Contact (`±3 vx`)** | `19.01` / `20.60` | `1.000` | `0.522` / `0.522` | **`0.644`** (`0.995` / `0.784`) | `0.999` → `-0.034` | `0.066` / `0.064` | **True** |
| **Shared Contact (`±26.0 µm`)** | `19.01` / `20.60` | `1.000` | `0.522` / `0.389` | **`0.644`** (`0.995` / `0.784`) | `0.999` → `-0.034` / `0.682` | `0.066` / `0.102` | **True** |
| **Single-Face Contact (`±2 vx`)** | `30.24` / `32.77` | `1.000` | `0.176` / `0.176` | **`0.002`** | — | **`0.302` / `0.046`** | **False** |
| **Single-Face Contact (`±3 vx`)** | `30.24` / `32.77` | `1.000` | `0.333` / `0.333` | **`0.004`** | — | **`0.302` / `0.047`** | **False** |
| **Single-Face Contact (`±26.0 µm`)** | `30.24` / `32.77` | `1.000` | `0.333` / `0.176` | **`0.004`** / **`0.002`** | — | **`0.302` / `0.046`** | **False** |
| **Parallel Strokes (`±2 vx`)** | `60.48` / `65.53` | `0.000` | `0.000` | **`0.000`** | `0.993` → **`0.993`** | Active / Active | **False** |
| **Insufficient `±8 vx` Stack** | — | — | `None` | `None` | `None` | `None` | **True** (`stack_sup=0.0`) |

---

### 3.4 Operator B4 · Rim/Artifact Challenge & Five-Class Disposition Router

#### Mathematical Formulation (`B4-2`)
Let $V$ be the CT void mask ($\neg \text{mask\_tissue} \lor I_{\text{CT}} \le 60$) and $d_V(u, v) = p \cdot \text{EDT}(\neg V)$ be physical distance to nearest void in $\mu\text{m}$. Over valid component footprint $\Omega_c$ (with display ceiling $I_{\max} = 255$ and rim band $\tau_{\text{rim}} = 28\ \mu\text{m}$):
$$f_{\text{clip}} = \frac{1}{|\Omega_c|}\sum_{q \in \Omega_c} \mathbb{I}[I_{\text{CT}}(q) \ge I_{\max}], \qquad f_{\text{conf}} = \frac{1}{|\Omega_c|}\sum_{q \in \Omega_c} \mathbb{I}[d_V(q) \le \tau_{\text{rim}}], \qquad f_{\text{cont}} = \frac{1}{|\Omega_c|}\sum_{q \in \Omega_c} \mathbb{I}[d_V(q) > \tau_{\text{rim}} \land q \notin V]$$
Local intact background contrast compares $\text{median}_{q \in \Omega_c} I_{\text{CT}}(q)$ against a 3–8 px dilated intact tissue ring around $\Omega_c$, width is $W_c = 2 p \max_{q \in \Omega_c} \text{EDT}(\Omega_c)$, and exclusive neighbor asymmetry on side $s \in \{\text{plus}, \text{minus}\}$ is:
$$A_s = \frac{\bar{S}^{\text{excl}}_{\text{self}} - \bar{S}^{\text{excl}}_s}{\max(\bar{S}^{\text{excl}}_{\text{self}} + \bar{S}^{\text{excl}}_s, 10^{-6})} \in [-1, +1]$$
Legacy numbers (`40 µm` cycle, `0.10` CT corr, `45 µm` separation, `25%` sharing) are emitted strictly as a `0.5× / 1.0× / 1.5×` **sensitivity profile**, never treated as validated cutoffs. Every component routes without hard veto to one of the **five exact dispositions**:
1. `insufficient_support` (missing `±8 vx` stack support or empty valid mask)
2. `ambiguous_contact` (shared max-contributor contact without strong exclusive asymmetry, depleted exclusive evidence, or severe fold/collision/swap)
3. `unresolved_outer_interface` (terminal track with unindexed outer tissue or ambiguous outer ray probe)
4. `rim_adjacent_review` (void-adjacent with high confinement $f_{\text{conf}} \ge 0.72$, low intact continuation $f_{\text{cont}} < 0.30$, and clipping/high contrast/narrow rim width)
5. `supported_localization` (all other eligible components, including true truncated strokes with $f_{\text{cont}} \ge 0.30$, isolated tiny marks, parallel independent strokes, and single-face contacting marks with $A_s \ge 0.35$).

#### Competing Mechanisms, Complexity, Abstentions & Counterexamples

| Mechanism | Assumptions & Units | Complexity (Time / Space / I/O) | Abstention Rule | Falsifying Counterexample | Rank |
|---|---|---|---|---|---|
| **`B4-0` Legacy Global Corr + `0.16` Cutoff** | Global neighbor correlation `>= 0.50` flags shared signal; score `< 0.16` dropped | $O(1)$ / $O(1)$ / 0 extra I/O | Drops `< 0.16` | Serrated bright rim has global `r ~ 0.30` (passes as normal); correlated independent parallel strokes have `r = 0.993` (falsely flagged ambiguous!) | 3 (Baseline) |
| **`B4-1` Legacy-Cutoff Hard Veto** | Treats `40 µm`, `0.10`, `45 µm`, `25%`, and void adjacency as hard binary vetoes | $O(HW)$ / $O(HW)$ / 1 CT tile | Hard-vetoes into `insufficient_support` | **Measured counterexample:** Hard-vetoes **both** the true truncated stroke (`veto=True`) AND the genuine single-face contacting mark at `30.24 µm` (`veto=True`)! | 2 (Disqualified) |
| **`B4-2` Multi-Cue Non-Veto 5-Disposition Router** | True truncated strokes penetrate deeper than `28 µm` into intact tissue; material identity stays open | $O(HW)$ (EDT + morphological ring) / $O(HW)$ / 1 CT tile + B1/B3 summaries | Routes to `insufficient_support` or `unresolved_outer_interface` or `ambiguous_contact` (zero silent drops) | **Counterexample:** A very short genuine truncated stroke (`< 25 µm` long, e.g. a serif clipped right at a tear) has low `f_cont` and routes to `rim_adjacent_review` — **safe because `rim_adjacent_review` is NOT a hard veto**, though its lower review priority (`0.45`) could defer it under extreme budget tightness | **1 (Winner)** |

#### Measured Synthetic B4 Challenge & Disposition Results (`8.640` / `9.362 µm`)

| Stress Case | Clip Frac | Boundary Conf. | Intact Cont. | Width (`µm`) | `B4-1` Hard Veto | `B4-2` Non-Veto Disposition |
|---|---:|---:|---:|---:|:---:|---|
| **Bright Serrated Rim** | `1.000` | `1.000` | **`0.000`** | `17.28` / `18.72` | Vetoed (`True`) | **`rim_adjacent_review`** |
| **True Truncated Stroke** | `0.118` | `0.176` / `0.118` | **`0.824` / `0.882`** | `34.56` / `37.45` | **LOST (`veto=True`)** | **`supported_localization`** |
| **Single-Face Contact (`30.2 µm`)** | `0.000` | `0.000` | `1.000` | — (`asym=+0.736`) | **LOST (`veto=True`)** | **`supported_localization`** |
| **Shared Touching Contact** | — | — | — | — | Vetoed | **`ambiguous_contact`** |
| **Terminal Unindexed Outer** | — | — | — | — | — | **`unresolved_outer_interface`** |
| **Insufficient `±8 vx` Stack** | — | — | — | — | — | **`insufficient_support`** |

---

## 4. T10-D Tournament: Anti-Transitive Event Grouping & Budgeted Nomination

### 4.1 Operator D1 · Anti-Transitive Event Grouping & Dual-Face Retention

#### Mathematical Formulation (`D1-2`)
Define a symmetric direct-merge relation $E(i, j)$ between components $i, j$ in the same band iff:
1. $i$ and $j$ do **not** both have independent exclusive-source evidence ($O^{\max}_{\text{sym}}(i, j) < 0.25 \land \text{both\_excl}(i, j) \implies E(i, j) = \text{False}$), **AND**
2. $(O^{\max}_{\text{sym}}(i, j) \ge 0.25 \lor \text{ambiguous\_contact\_pair}(i, j)) \land \|\mathbf{c}_i - \mathbf{c}_j\|_2 \cdot p \le 120\ \mu\text{m}$.

Notice `track_id` equality is **never** an edge trigger. Components are grouped by deterministic greedy **complete-linkage (clique-diameter) clustering** ordered by descending $(\text{score}_i, \text{component\_id}_i)$: component $i$ joins existing cluster $G$ iff $\forall j \in G,\; E(i, j) = \text{True}$ (guaranteeing every cluster is a clique of diameter $\le 120\ \mu\text{m}$ and **mathematically forbidding transitive `A–B–C` mergers** when $E(A, C) = \text{False}$!). If a merged cluster spans touching ambiguous faces on distinct tracks, `visible_face_ids` explicitly packages the **top two distinct tracks** (`dual_face_bundle = True`) so the reviewer sees both sides together.

#### Competing Mechanisms, Complexity, Abstentions & Counterexamples

| Mechanism | Assumptions & Units | Complexity (Time / Space / I/O) | Abstention Rule | Falsifying Counterexample | Rank |
|---|---|---|---|---|---|
| **`D1-0` Greedy Spatial + Whole-Track Suppression** | At most one true feature per track or `250 µm` sphere | $O(M^2)$ / $O(M)$ / metadata only | None | **Measured:** `4` inappropriate mergers at `8.640 µm` (`3` at `9.362 µm`): suppresses same-track separated marks (`trk_20`), collapses parallel wraps (`trk_30/31`), collapses `A–C`, `0` dual-face bundles | 3 (Baseline) |
| **`D1-1` Single-Linkage Connected Components** | Transitive closure of overlap/proximity edges equals physical event identity | $O(M + E)$ / $O(M + E)$ / metadata only | None | **Measured:** `2` inappropriate mergers (`['T_b1_A', 'T_b1_C']` via bridge `B` + `['T_b3_parA', 'T_b3_parB']`), `0` dual-face bundles | 2 |
| **`D1-2` Complete-Linkage Clique + Dual-Face Bundles** | Same physical observation forms a bounded-diameter clique (`<= 120 µm`) of direct max-contributor overlap | $O(M^2)$ (small $M \le 10^3$/band) / $O(M)$ / metadata only | Unlinked components stay singleton events | **Counterexample:** A long curved single stroke split by a tracking tear into 3 sub-components spanning `> 120 µm` without mutual `A–C` overlap remains 2–3 separate events (safe for recall, mild risk of splitting one long stroke into 2 review slots) | **1 (Winner)** |

---

### 4.2 Operator D2 · Fixed-Budget Nomination, Audit Table & Paired Recall Safeguards

#### Mathematical Formulation (`D2-2`)
Every event $e$ produced by `D1-2` receives an itemized reviewer-time cost $C(e)$ (seconds) charged strictly against fixed total review budget $B_{\text{total}}$:
- `supported_localization` (1 face): $c_{\text{base}} = 60\text{ s}$
- `ambiguous_contact` (2 faces bundled): $c_{\text{base}} + c_{\text{extra\_face}} + c_{\text{ambig\_lane}} = 60 + 35 + 15 = 110\text{ s}$
- `unresolved_outer_interface`: $c_{\text{base}} + c_{\text{outer}} = 60 + 30 = 90\text{ s}$
- `rim_adjacent_review`: $c_{\text{base}} + c_{\text{rim}} = 60 + 25 = 85\text{ s}$
- `insufficient_support` (abstention audit lane, capped at `15%` of $B_{\text{total}}$): $c_{\text{abstain}} = 45\text{ s}$

**Key Lesson Learned from Falsifiable Testing:** Pure `score / cost` linear knapsack division (`1/1.833`) penalized honest `110 s` dual-face `ambiguous_contact` bundles below weaker `60 s` single views, causing `33.3%` conditional baseline loss! Similarly, discounting `unresolved_outer_interface` (`w = 0.92`) penalized terminal tracks merely for tracking uncertainty (`16.7%` loss). Using **area-invariant** event score $s(e) = \max_{c \in \text{vis}(e)} s_{\text{excl/frozen}}(c)$ (protecting small & truncated strokes) with risk weights $w(\text{supported}) = w(\text{ambiguous}) = w(\text{unresolved\_outer}) = 1.00$, $w(\text{rim}) = 0.45$, $w(\text{insufficient}) = 0.30$ and mild sublinear cost damping $(C(e)/60)^{0.15}$:
$$U(e) = \frac{s(e) \cdot w(\text{disp}(e)) \cdot (1 + 0.08\,\mathbb{I}[\text{dual\_face}(e)])}{\max(C(e)/60,\; 0.5)^{0.15}}$$
Subject to $0 \le n_{\text{band}} \le 3$, $s(e) \ge 0.16$ (so empty/noise bands return `0` items!), and $\sum_{e \in \text{nom}} C(e) \le B_{\text{total}}$. Every candidate opportunity (nominated, below threshold, band-capped, or excluded by capacity) is recorded verbatim in the audit table. **An ambiguous contact counts as retained ONLY if both faces are actually shown to a reviewer within $B_{\text{total}}$.**

#### Paired Recall-Loss One-Sided 95% Upper Bound & Exact Sample-Size Power Floor
Cluster observations by physical block/event $b \in \{1, \dots, K\}$ (grouping neighboring faces, shifts, repeats, and derived crops together). Define paired block-level recall loss:
$$\hat{\Delta}_{\text{loss}} = \frac{\sum_{b=1}^K (R^{\text{base}}_b - R^{\text{cand}}_b)}{\sum_{b=1}^K N_b}, \qquad d_b = \frac{R^{\text{base}}_b - R^{\text{cand}}_b}{N_b}$$
We compute three paired 1-sided 95% upper bounds against the `2.0 pp` ($\delta = 0.02$) non-inferiority margin—overall AND separately for **truncated strokes** and **small strokes**:
1. **Paired block cluster bootstrap** (`B = 2000`, `seed = 42`): $U_{0.95}^{\text{boot}} = Q_{0.95}(\{\hat{\Delta}^*_{\text{loss}}\})$.
2. **Paired block-level Student-t UCB:** $U_{0.95}^{t} = \bar{d} + t_{0.95,\,K-1} \cdot s_d / \sqrt{K}$.
3. **Exact one-sided 95% Clopper-Pearson block-loss rate UCB:** For $k_{\text{loss}} = \sum_b \mathbb{I}[d_b > 0]$ loss blocks out of $K$, $U_{0.95}^{\text{exact}} = 1 - 0.05^{1/K}$ (when $k_{\text{loss}} = 0$). **Critical power theorem:** even with **zero observed losses**, certifying $U_{0.95}^{\text{exact}} \le 0.02$ requires:
$$K \ge \left\lceil \frac{\ln(0.05)}{\ln(1 - 0.02)} \right\rceil = 149 \text{ independent verified blocks/events}$$
If $K$ is smaller (e.g., `n = 4` synthetic subgroup blocks) OR $\max(U_{0.95}^{\text{boot}}, U_{0.95}^{t}) > 0.02$, the safeguard **explicitly returns `retain_frozen_baseline_insufficient_or_failed_margin`**.

#### Competing Mechanisms, Complexity, Abstentions & Counterexamples

| Mechanism | Assumptions & Units | Complexity (Time / Space / I/O) | Abstention Rule | Falsifying Counterexample | Rank |
|---|---|---|---|---|---|
| **`D2-0` Legacy Top-1 Per Band** | Exactly 1 winner per band `>= 0.16`; `60 s`/item | $O(M \log M)$ / $O(M)$ / metadata | Band returns `0` only if all `< 0.16` | **Measured:** Recalls only `35.3%` (`6/17`), `0/2` dual-face ambiguous contacts visible, `0%` small-stroke recall, wastes top-1 slots on bright rims (`b1_rim_fp`, `b6_rim_fp`) | 3 (Baseline) |
| **`D2-1` Top-K Alone (`0..3`/band) at Matched Budget** | Frozen score alone ranks independent events; `60 s`/item | $O(M \log M)$ / $O(M)$ / metadata | Capacity cutoff at `960 s` | **Measured:** `12.5%` duplicate rate (`2` wasted slots on duplicate faces), `2.78 FP/cm²` (nominates both bright rims), lower recall (`70.6%` vs `76.5%`), lower `uniq/hr` (`45.0` vs `49.0`) | 2 |
| **`D2-2` Budgeted B+D Nominator + Audit Table** | Honest cost schedule; `0..3`/band; sublinear cost damping protects dual-face contacts | $O(M^2 + M \log M)$ / $O(M)$ / metadata | Empty/noise bands return `0`; abstention lane capped at `15%` budget; capacity exclusions logged | **Counterexample:** Under an ultra-tight budget (`B_total < 220 s`), paying `110 s` per dual-face contact could nominate fewer total events than `60 s` single-view Top-K — **explicitly surfaced in the matched-budget audit table and recall-loss UCB** | **1 (Winner)** |

#### Measured Matched-Budget T10-D Tournament Results (`B_total = 960 s`, `0.72 cm²`, Identical on `8.640` & `9.362 µm`, `seed = 42`)

| Metric (Frozen Candidate Universe, 9 Bands, 17 Verified Positives) | `D2-0` Legacy Top-1 | `D2-1` Top-K Alone | `D2-2` B+D Budgeted |
|---|---:|---:|---:|
| Review Time Used / Budget (`s`) | `480.0 / 960.0` | `960.0 / 960.0` | **`955.0 / 960.0`** |
| Items Nominated (`band_08` noise band items) | `8` (`0`) | `16` (`0`) | **`14` (`0`)** |
| **Verified Event Recall (Overall)** | `0.3529` (`6/17`) | `0.7059` (`12/17`) | **`0.7647` (`13/17`)** |
| Recall — Truncated Strokes (`n=4`) | `0.2500` (`1/4`) | `0.5000` (`2/4`) | **`0.7500` (`3/4`)** |
| Recall — Small Strokes (`n=4`) | `0.0000` (`0/4`) | `0.2500` (`1/4`) | **`0.2500` (`1/4`)** |
| Recall — Parallel Aligned Wraps (`n=2`) | `0.5000` (`1/2`) | `1.0000` (`2/2`) | **`1.0000` (`2/2`)** |
| Recall — Single-Face Contacting (`n=1`) | `0.0000` (`0/1`) | `1.0000` (`1/1`) | **`1.0000` (`1/1`)** |
| **Conditional Loss of Baseline Detections** | Baseline (`n/a`) | `0.0000` (`0/6`) | **`0.0000` (`0/6`)** |
| **False Reviews / Common Supported `cm²`** | `2.7778` (`2` FP) | `2.7778` (`2` FP) | **`1.3889` (`1` FP)** |
| **Unique Verified Events / Reviewer-Hour** | `45.00` | `45.00` | **`49.01`** |
| **Duplicate Nomination Rate** | `0.0000` | `0.1250` (`2` dup) | **`0.0000` (`0` dup)** |
| **Inappropriate Mergers (`D1`)** | `0` (no grouping) | `0` (no grouping) | **`0`** (`D1-0`: `4`/`3`; `D1-1`: `2`) |
| **Missing-Neighbor Rate (Nominated)** | `0.1250` | `0.0625` | `0.0714` (`1/14`, explicitly flagged `unresolved_outer`) |
| **Nominations Excluded by Capacity (in Audit Table)** | `0` | `6` | `6` (`22` total audit rows) |
| **Ambiguous Contacts w/ Both Faces Visible in Budget** | **`0 / 2` (`0.0%`)** | `2 / 2` (via duplicates) | **`2 / 2` (`100.0%`, dual-face bundles)** |

#### Measured Paired Recall-Loss 95% UCB Safeguards (`D2-2` vs `D2-0`, `margin = +2.0 pp`)

| Subgroup | `n_blocks` (`n_events`) | Loss Blocks | Point Loss | 95% Boot UCB | 95% Student-t UCB | Exact Clopper-Pearson UCB (`N_min=149`) | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| **Overall** | `8` (`17`) | `0` | **`-41.18 pp`** | **`-22.22 pp`** | **`-22.29 pp`** | `31.23 pp` (small synthetic $K$) | **Pass paired non-inferiority** (real-CT needs $K \ge 149$ for exact bound) |
| **Truncated Strokes** | `4` (`4`) | `0` | **`-50.00 pp`** | **`0.00 pp`** | `+17.94 pp` | `52.71 pp` (`K=4 < 149`) | **Retain baseline until real-CT $K$ powered** (0 observed loss) |
| **Small Strokes** | `4` (`4`) | `0` | **`-25.00 pp`** | **`0.00 pp`** | `+33.83 pp` | `52.71 pp` (`K=4 < 149`) | **Retain baseline until real-CT $K$ powered** (0 observed loss) |

---

## 5. Runtime, Peak Memory & I/O Measurements (Measured vs. Projected vs. Blank)

Every cell below distinguishes **MEASURED ON CPU SANDBOX** from **ANALYTICAL PROJECTION** and **UNAVAILABLE / BLANK** (real-CT GPU not run in sandbox):

| Measurement Category | `8.640 µm` Domain | `9.362 µm` Domain | Provenance Label |
|---|---:|---:|---|
| **Pytest Full Verification Suite (`23/23` tests)** | `11.90 s` total (both domains combined) | included | **MEASURED ON CPU SANDBOX** |
| **Streaming Tile Benchmark (`8` tiles, `64×64×17` pair, `B2-2` + `B3-2`)** | `2.8864 s` wall (`360.8 ms` mean, `377.2 ms` p95) | `2.8979 s` wall (`362.2 ms` mean, `375.7 ms` p95) | **MEASURED ON CPU SANDBOX** |
| **Peak Python Heap (`tracemalloc`)** | `3.910 MB` (`1.204 MB` steady-state) | `3.894 MB` (`1.202 MB` steady-state) | **MEASURED ON CPU SANDBOX** |
| **Process Max RSS (`resource.getrusage`)** | `191.988 MB` | `191.988 MB` | **MEASURED ON CPU SANDBOX** |
| **Streaming Bytes Read / Written** | `11,141,120 B` (`10.63 MiB`) / `16,007 B` (`3.681 MB/s`) | `11,141,120 B` (`10.63 MiB`) / `16,024 B` (`3.666 MB/s`) | **MEASURED ON CPU SANDBOX** |
| **`512×512×17` Pair + `1024×1024` FFT Working Set** | `230.0 MB` (`< 1.0 GB` -> fits `10 GB` GPU / CPU streaming) | `230.0 MB` (`< 1.0 GB` -> fits `10 GB` GPU / CPU streaming) | **ANALYTICAL PROJECTION ONLY** |
| **Real-CT `10 GB` RTX 3080 / CPU Band Latency** | *(blank — unavailable)* | *(blank — unavailable)* | **NOT RUN (NO REAL CT IN SANDBOX)** |
| **Real-CT Disk `.zarr` Random-Chunk I/O Throughput** | *(blank — unavailable)* | *(blank — unavailable)* | **NOT RUN (NO REAL CT IN SANDBOX)** |

---

## 6. Paired Ablation Table Design (Real-CT Acceptance & Development Template)

All comparisons execute on the **exact same frozen candidate universe**, **exact same frozen predictions**, and **matched total review-time budget** $B_{\text{total}}$, evaluated separately per scan domain (`8.640 µm` and `9.362 µm`) with paired block-level uncertainty. Unavailable real-CT columns are intentionally left blank:

| Ablation ID | Active Modules | Syn. Recall (`8.640` / `9.362 µm`) | Syn. Dual-Face Vis. | Syn. Dup Rate | Syn. FP/`cm²` | Real-CT `8.640 µm` Recall (95% UCB Loss) | Real-CT `8.640 µm` Trunc / Small Loss | Real-CT `8.640 µm` FP/`cm²` & Uniq/hr | Real-CT `9.362 µm` Recall (95% UCB Loss) | Real-CT `9.362 µm` Trunc / Small Loss | Real-CT `9.362 µm` FP/`cm²` & Uniq/hr |
|---|---|---:|---:|---:|---:|---|---|---|---|---|---|
| **A0** | Legacy Top-1 (`B1-0 + B2-0 + B3-0 + B4-0 + D2-0`) | `0.353` / `0.353` | `0/2` | `0.000` | `2.78` | | | | | | |
| **A1** | Top-K Alone (`0..3`/band, matched budget, `D2-1`) | `0.706` / `0.706` | `2/2`* | `0.125` | `2.78` | | | | | | |
| **A2** | `B1-1` Both-Sides Index Only + `D2-1` | *(ablation arm)* | | | | | | | | | |
| **A3** | `B1-2` Physical 3D + `B2-2` CT-Only + `B3-1` Stencil + `D2-2` | *(ablation arm)* | | | | | | | | | |
| **A4** | `B1-2 + B2-2 + B3-2` Max-Contrib + `B4-1` Hard Veto (Negative Control) | *(loses trunc & 1-face)* | | | | | | | | | |
| **A5** | `B1-2 + B2-2 + B3-2 + B4-2` + `D1-1` Connected Comp + `D2-2` | *(2 A-C/par mergers)* | | | | | | | | | |
| **A6 (Full)** | **`B1-2 + B2-2 + B3-2 + B4-2 + D1-2 + D2-2` (No C)** | **`0.765` / `0.765`** | **`2/2`** | **`0.000`** | **`1.39`** | | | | | | |
| **A7 (Full+C)** | `A6` + Optional Commission 10B `C` CT-substrate & shape | *(pending 10B)* | | | | | | | | | |

*\*`D2-1` showed both faces only by spending 2 separate single-view slots as duplicates (`duplicate_rate = 0.125`), rather than bundled dual-face contact review.*

---

## 7. Partitioning, Embargo & Acceptance Governance Protocol

1. **Historical Panels Stay Strictly in Development:** All previously inspected Wave 7B–10 stress panels (the 4 mm overlooked-side `0.559 vs 0.093` box, the `r ~ 0.75` shared pair, the `r ~ 0.30` serrated rim, and the terminal-track void feature) and all exposed labels stay in **Development** only. None supplies ownership truth.
2. **Calibration Exclusion:** The old purported positive/negative CT pair (`85%` shared field, both ink-labeled) is hard-excluded from all calibration, sensitivity sweeps, and acceptance (`validate_calibration_exclusions`).
3. **Physical-Event & Source-Footprint Grouping:** Partitioning units are physical 3D event clusters—each cluster binds together the target footprint, both neighboring faces, registered shifts (`±250 µm`), repeated wraps, and all derived crops so zero pixels leak across splits.
4. **Scale-0 XY Embargo:** Exclude all learned-stage training footprints plus a scale-0 XY embargo of at least $\max(256\text{ px},\; \text{largest XY patch}) + \text{footprint} + \text{halo}$ (`validate_scale0_xy_embargo`).
5. **Calibration vs. One-Use Acceptance Split:** Tune sensitivity parameters (`40 µm` cycle, `0.10` CT corr, `45 µm` separation, `25%` sharing) and freeze the entire `A0..A7` comparison protocol on Development/Calibration **before** touching the **one-use Acceptance partition**.
6. **Mandatory Acceptance Strata:** Acceptance must include independently verified positives, **truncated positives**, **small/isolated positives**, **separate parallel strokes on adjacent wraps**, and **verified ink-free artifact blocks** (rims/folds/delaminations). Unknown labels stay unknown—never scored as negatives.
7. **Descriptive-Only `3 × 3 mm` LOBO:** Report fixed `3 × 3 mm` leave-one-band-out summaries purely descriptively (mean, median, IQR, min, max, abstention counts, missing coverage, review burden)—zero inferential tail probabilities, zero EVT extrapolation, zero discovery flags, zero text claims.
8. **Default Retain-Baseline Decision Rule:** Report `8.640 µm` and `9.362 µm` domains separately. Retain the frozen baseline unless `A6` passes the 1-sided 95% paired recall-loss UCB $\le +2.0\text{ pp}$ overall AND satisfies the separate truncated-stroke and small-stroke safeguards with adequate block count, without hidden abstention/capacity-exclusion inflation.

---

## 8. Falsifiable Reasons to Reject This Proposal (Stop-Gates)

The researcher should **reject** the `B+D` (`A6`) proposal and retain the frozen baseline if **any** of the following measurable failure conditions occurs on frozen real-CT development or one-use acceptance data:

1. **Paired Recall Loss Exceeds Margin:** One-sided 95% paired block-level UCB on `Recall_baseline − Recall_BD` exceeds `+2.0 pp` overall, OR any verified truncated-stroke or small-stroke detection present in the frozen baseline is lost due to `B4-2` rim routing or `D2-2` capacity displacement.
2. **Unpowered Subgroup Acceptance:** Fewer than `N >= 149` independent verified blocks/events (or insufficient paired precision to bound loss below `+2.0 pp`) exist in the one-use acceptance partition—rendering non-inferiority uncertifiable.
3. **Receptive-Field Leakage Dominates Sampling Overlap:** On real CT, neural predictions bleed across adjacent sheets via the 3D network's receptive field (`> ±3 vx`) even when `B3-2` reports `max_contributor_overlap == 0.0`, causing false `supported_localization` calls on contacting faces where ownership is actually ambiguous.
4. **CT Registration Collapse on Real Carbonized Texture:** `B2-2` rejects `> 50%` of genuinely adjacent real-CT sheet pairs as `unidentifiable` (e.g., because real papyrus fibers are too periodic or inter-sheet CT correlation is genuinely `~0.07–0.08` even after mid-surface correction), forcing mass abstention that balloons `ambiguous_contact` dual-face review cost beyond budget.
5. **Dual-Face Budget Starvation:** Charging honest `110 s` dual-face views and `90 s` outer-interface views causes `D2-2` to review fewer unique verified events per hour than matched-budget `D2-1` Top-K alone, or pushes genuine touching-sheet contacts into `excluded_by_capacity` so reviewers never actually see both faces within budget.
6. **Terminal-Track Outer Probe Misclassification:** Real fragile outer papyrus sheets with low CT attenuation (`< 100` raw CT) fail the outer-ray tissue threshold and get falsely labeled `confirmed_outer_void`, hiding unindexed outer neighbors.
7. **Intact-Tissue Continuation Fails on Short Truncated Letters:** Real truncated strokes near tears turn out to be `< 28 µm` long, routing true writing into `rim_adjacent_review` (`w = 0.45`) where budget tightness drops them.
8. **Cross-Domain Drift Between `8.640` and `9.362 µm`:** Fixed physical settings (`±26 µm`, `28 µm` rim band, `40 µm` cycle, `120 µm` clique diameter) fail to transfer across scan energies/pitches (`8.640` vs `9.362 µm`), causing domain-specific regression.

---

## 9. Deliverable Artifact Index

| Artifact Path | Purpose & Verification |
|---|---|
| `Round 10A Co-scientist/Return/turn10a_operators.py` | Deterministic Python 3.12 NumPy/SciPy reference implementation (`round10.v1`, `B1-0..2`, `B2-0..2`, `B3-0..2`, `B4-0..2`, `D1-0..2`, `D2-0..2`, paired UCB safeguards, governance guards, synthetic fixtures, streaming profiler) |
| `Round 10A Co-scientist/Return/test_round10a_operators.py` | `23/23` deterministic pytest assertions PASSED in `11.90 s` across `8.640` & `9.362 µm` |
| `Round 10A Co-scientist/Return/round10a_benchmark_results.json` | Complete measured CPU synthetic tournament & streaming benchmark JSON (`119,312` bytes, `seed=42`) |
| `Round 10A Co-scientist/Return/round10a_operator_diagnostics.png` / `.svg` | 4-panel measured diagnostic figure (`B3` overlap decomposition, `B2-2` registration battery, `T10-D` matched-budget tournament, paired recall-loss 95% UCB safeguards) |
| `Round 10A Co-scientist/Return/Round_10A_Co_Scientist_Hypothesis_Tournament.md` | This tournament report |
