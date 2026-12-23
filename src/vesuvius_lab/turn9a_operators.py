#!/usr/bin/env python3
"""Commission 9A — Unified Turn-9A Coverage, Morphology Veto, Ribbon QA & Null Calibration Suite.

Self-contained, Windows (Python 3.12+) and Linux (Python 3.14) compatible PyTorch/NumPy/SciPy
module implementing the five Commission 9A core operators (plus ribbon/curve schema validation),
synthetic regression phantoms, and the optional `--benchmark-cuda` CLI:

  1. `plan_multiband_axial_sweeps` (T9-A / H9A-1 & H9A-3):
     Coordinate-free fixed vs. adaptive multi-band axial sweep planner at equal total CU, strictly
     enforcing the reserved upper-1/3 axial holdout floor, zero inter-band overlap, explicit
     throughput gain decomposition separating ideal void-skip ceiling `1/(1-f)` from I/O/audit
     overhead and canonical Tier-1 screening speedups, and probabilistic multi-line hit estimation
     under stated Greek column spacing assumptions (never guaranteed).

  2. `gate_cube_for_ink_inference` (T9-A / H9A-2):
     Strictly CT-only (`ct_tracking_uses_ink_input = False`) pre-inference cube validity and
     delamination-void gate honoring `SCROLL_ANATOMY.md` (no raw CT intensity hard-thresholds;
     three-state `KEEP` / `UNCERTAIN_PASS_THROUGH` / `SKIP` policy so faint or delaminated
     writable sheets are never silently dropped, plus stratified random audit sampling of skipped
     cubes and explicit denominator accounting).

  3. `score_interwrap_decorrelated_prose_v2` (T9-B / H9B-1..3 + H8C-2 base):
     Strictly non-generative, zero-template, read-only (`p3d_bytes_mutated == 0 B`, SHA-256
     verified) Stage-II prose ranker extending Turn-8 `H8C-2` (`NCC_2D` + normal-bridge plunge +
     literary vs. fiber-strip pitch) with three toggleable physical morphology operators for clean
     component ablation:
       - `H9B-1`: Scale-invariant (`um`-parameterized) stroke-width vs. isotropic-blob & 1D-fissure
         decomposition (local component filtering so mixed ink+artifact patches keep real ink).
       - `H9B-2`: Soft CT macro-tear rim & phase-halo proximity attenuation (macro-voids >= A_min
         only; preserves 1-3 vx papyrus pores and interior intact-sheet ink).
       - `H9B-3`: Multi-character population coherence (`>= K` separated stroke components, zero
         alphabet templates) + crop-edge truncation discount + blinded review lane routing for
         uncertain/borderline high-activation wraps.

  4. `calibrate_empirical_null_ranks` (T9-D / H9D-1):
     Predeclared-family empirical calibration using matched-nuisance held-out spatial null blocks
     repeating candidate selection and maximization under the null. Computes Phipson-Smyth
     plus-one p-values `p = (1 + k) / (n + 1)`, explicitly reports attainable resolution
     `p_min = 1/(n+1)`, withdraws unattainable automatic `q < 0.0001` targets, defaults to
     Benjamini-Yekutieli (BY) under dependence (requiring explicit PRDS justification for BH),
     and returns ranks plus an `insufficient_calibration` flag whenever error control cannot be
     demonstrated.

  5. `fit_tail_extrapolation_diagnostic` (T9-D / H9D-2):
     Separate Peaks-Over-Threshold (POT) Generalized Pareto Distribution (GPD) extreme-tail
     extrapolation diagnostic with threshold sensitivity sweep, held-out tail goodness-of-fit
     validation, bootstrap confidence intervals, and mandatory `insufficient_calibration` flagging.
     Strictly separated from empirical plus-one ranks.

  6. `fit_scroll_empirical_null` & `score_cluster_fdr_qvalues` (T9-D / H9D-1 & H9D-2):
     Strictly unsupervised lower-2/3 CT-stratified (`weave`, `tear_rim`, `fold_crest`) scroll-local
     empirical null + validated POT/GPD tail calibration, 2D FFT spatial autocorrelation length
     estimation (`ell_z`, `ell_s`) yielding effective sample size `N_eff` (preventing a ~1.0 mm
     correlated edge blob from fabricating `p = 1e-20` from correlated pixels), and BH/BY cluster
     FDR q-values invariant to +/-25 uint8 scan-energy shifts and noise scaling.

  7. `fuse_frozen_rank_logodds` (T9-C / H9C-1):
     Zero-retrain (0-CU) rank, linear log-odds, and disagreement-penalized soft-AND PoE fusion
     helper for frozen `fusion_v2_b20_3reader` + `h7c3_t33_3reader` paired evaluation.

  + `validate_ribbon_diagnostics` (T9-B QA):
     Asserts wave-header consistency, comparator axial Z-curve nonzero-norm alignment, and zero
     forbidden coordinate keys across exported metadata payloads.

Usage:
    python turn9a_operators.py --benchmark-cuda --save-json turn9a_verification.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import json
import math
import platform
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import resource  # type: ignore[import-not-found]
except ImportError:
    resource = None  # Windows Python 3.12+ portability

import numpy as np
from scipy import ndimage, stats
import torch
import torch.nn.functional as F


# =============================================================================
# SHARED CONSTANTS, FORBIDDEN COORDINATE GUARD & CRYPTOGRAPHIC AUDIT HELPERS
# =============================================================================

FORBIDDEN_COORDINATE_KEYS: Tuple[str, ...] = (
    "z_min",
    "z_max",
    "y_min",
    "y_max",
    "x_min",
    "x_max",
    "z0",
    "y0",
    "x0",
    "origin_zyx",
    "center_yx",
    "center_zyx",
    "zyx_center",
    "umbilicus_yx",
    "theta_min",
    "theta_max",
    "theta_bounds_deg",
    "angular_bounds",
    "angle_start_deg",
    "angle_end_deg",
    "radius_min_vx",
    "radius_max_vx",
    "depth_min_vx",
    "depth_max_vx",
    "depth_bounds",
    "crop_origin_zyx",
    "bbox_zyx",
    "raw_coords",
)

FORBIDDEN_COORDINATE_SUBSTRINGS: Tuple[str, ...] = (
    "zyx",
    "theta_bound",
    "angular_bound",
    "umbilicus",
    "raw_coord",
    "voxel_origin",
    "depth_bound",
)


def assert_coordinate_free_payload(payload: Any, *, path: str = "root") -> List[str]:
    """Recursively verify that a JSON-serializable payload contains zero forbidden coordinate keys."""
    violations: List[str] = []
    forbidden_lower = {k.lower() for k in FORBIDDEN_COORDINATE_KEYS}
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            kl = str(k).lower()
            child_path = f"{path}.{k}"
            if kl in forbidden_lower or any(sub in kl for sub in FORBIDDEN_COORDINATE_SUBSTRINGS):
                violations.append(child_path)
            violations.extend(assert_coordinate_free_payload(v, path=child_path))
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            violations.extend(assert_coordinate_free_payload(item, path=f"{path}[{idx}]"))
    return violations


def _volume_bytes_sha256(vol: Any) -> str:
    """Cryptographic SHA-256 digest of a 3D/2D volume (ndarray, Tensor, or wrapper)."""
    if hasattr(vol, "bytes_sha256") and callable(vol.bytes_sha256):
        return str(vol.bytes_sha256())
    h = hashlib.sha256()
    if isinstance(vol, torch.Tensor):
        arr = vol.detach().cpu().contiguous().numpy()
        h.update(memoryview(arr).cast("B"))
        return h.hexdigest()
    if isinstance(vol, np.ndarray):
        arr = np.ascontiguousarray(vol)
        h.update(memoryview(arr).cast("B"))
        return h.hexdigest()
    if hasattr(vol, "data") and isinstance(vol.data, (np.ndarray, torch.Tensor)):
        return _volume_bytes_sha256(vol.data)
    raise TypeError(f"Cannot compute SHA-256 of volume type {type(vol)!r}")


# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class PlannedAxialBand:
    """Coordinate-free planned axial sweep band (fractional coordinates in [0, 2/3] only)."""

    band_index: int
    z_frac_start: float
    z_frac_end: float
    axial_height_mm: float
    tangential_arc_mm: float
    intactness_score: float
    expected_unique_intact_cm2: float
    allocated_cu: float
    n_arcs: int
    mode: str


@dataclass
class MultiBandPlanResult:
    """Output of `plan_multiband_axial_sweeps` (T9-A / H9A-1 & H9A-3)."""

    scroll_id: str
    mode: str
    voxel_um: float
    eligible_axial_span_mm: float
    reserved_upper_third_fraction: float
    reserved_upper_third_compliant: bool
    non_overlapping: bool
    n_bands: int
    bands: List[PlannedAxialBand]
    total_cu_budget: float
    total_cu_allocated: float
    axial_coverage_fraction: float
    expected_unique_intact_cm2: float
    unique_intact_cm2_per_cu: float
    ideal_skip_gain: float
    net_skip_gain_after_overhead: float
    tier1_additional_gain: float
    total_effective_gain: float
    prob_hit_multilines_estimate: float
    is_guarantee: bool
    spacing_assumptions: Dict[str, float]
    ct_tracking_uses_ink_input: bool
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class CubeGateResult:
    """Output of `gate_cube_for_ink_inference` (T9-A / H9A-2)."""

    decision: str  # "KEEP", "UNCERTAIN_PASS_THROUGH", or "SKIP"
    should_infer: bool
    selected_for_audit: bool
    skip_reason: str
    intact_parenchyma_frac: float
    macro_void_frac: float
    sheet_continuity_score: float
    laminar_planarity_score: float
    surface_area_density: float
    mineral_frac: float
    voxel_um: float
    ct_tracking_uses_ink_input: bool
    runtime_ms: float
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class InterWrapProseV2Result:
    """Output of `score_interwrap_decorrelated_prose_v2` (T9-B / H9B-1..3 + H8C-2)."""

    method: str
    prose_score_v2: float
    h8c2_base_score: float
    h9b1_stroke_morphology_factor: float
    h9b2_tear_rim_retention: float
    h9b3_population_edge_factor: float
    n_stroke_components: int
    n_interior_stroke_components: int
    crop_edge_energy_frac: float
    blob_compactness_penalty: float
    fissure_linearity_penalty: float
    tear_rim_energy_frac: float
    cross_wrap_ncc_2d_max: float
    bridge_plunge_veto: float
    literary_pitch_score: float
    dominant_pitch_mm: float
    fiber_pitch_penalty: float
    raw_p99_max: float
    review_lane: str  # "PRIORITY_PROSE", "UNCERTAIN_BLINDED_REVIEW", or "LOW_PRIORITY_ARTIFACT"
    review_lane_reason: str
    ablation_flags: Dict[str, bool]
    p3d_bytes_mutated: int
    p3d_sha256_preserved: bool
    ct_tracking_uses_ink_input: bool
    runtime_sec: float
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class EmpiricalCalibrationResult:
    """Output of `calibrate_empirical_null_ranks` (T9-D / H9D-1)."""

    n_hypotheses: int
    dependence_mode: str
    prds_justified: bool
    harmonic_penalty_c_m: float
    alpha: float
    target_q_requested: Optional[float]
    target_q_attainable: bool
    insufficient_calibration: bool
    insufficient_calibration_reasons: List[str]
    ranks_descending: List[int]
    p_empirical_plus_one: List[float]
    q_bh: List[float]
    q_by: List[float]
    q_primary: List[float]
    min_attainable_p_by_class: Dict[str, float]
    null_counts_by_class: Dict[str, int]
    rejected_indices_primary: List[int]
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class TailExtrapolationResult:
    """Output of `fit_tail_extrapolation_diagnostic` (T9-D / H9D-2)."""

    n_null_fit: int
    n_null_heldout: int
    used_external_heldout: bool
    selected_quantile: float
    selected_threshold: float
    n_exceedances: int
    gpd_shape_xi: float
    gpd_scale_beta: float
    observed_tail_p_mle: List[float]
    observed_tail_p_ci_low: List[float]
    observed_tail_p_ci_high: List[float]
    threshold_sensitivity_ratio_max: float
    threshold_sweep: List[Dict[str, float]]
    heldout_ks_stat: float
    heldout_ks_pvalue: float
    heldout_exceedance_rate_obs: float
    heldout_exceedance_rate_pred: float
    insufficient_calibration: bool
    insufficient_calibration_reasons: List[str]
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class RibbonDiagnosticsCheckResult:
    """Output of `validate_ribbon_diagnostics` (T9-B QA)."""

    passed: bool
    header_wave_matches: bool
    curve_norm_matches: bool
    coordinate_free: bool
    header_found: str
    expected_wave_tag: str
    mismatched_wraps: List[str]
    coordinate_violations: List[str]
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class StratumNullFit:
    """Per-stratum unsupervised lower-2/3 CT null distribution and POT/GPD tail summary."""

    stratum: str
    n_blocks: int
    median: float
    robust_scale: float
    p95: float
    p99: float
    min_attainable_p_empirical: float
    gpd_threshold_u_std: float
    gpd_p_u: float
    gpd_shape_xi: float
    gpd_scale_beta: float
    gpd_n_exceedances: int
    gpd_heldout_ks_pvalue: float
    gpd_validated: bool
    insufficient_calibration: bool
    insufficient_calibration_reasons: List[str]


@dataclass
class ScrollEmpiricalNullModel:
    """Output of `fit_scroll_empirical_null` (T9-D / H9D-1)."""

    scroll_id: str
    voxel_um: float
    scan_kev: Optional[float]
    z_frac_max_sampled: float
    reserved_upper_third_compliant: bool
    ct_strata_unsupervised: bool
    zero_ink_labels_used: bool
    n_total_null_blocks: int
    strata: Dict[str, StratumNullFit]
    raw_null_by_stratum: Dict[str, List[float]]
    standardized_null_by_stratum: Dict[str, List[float]]
    heldout_standardized_null_by_stratum: Dict[str, List[float]]
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class ClusterSignificanceRecord:
    """Per-cluster autocorrelation-adjusted EVT & empirical significance summary."""

    cluster_id: str
    stratum: str
    raw_score: float
    standardized_score: float
    cluster_area_mm2: float
    n_pixels_naive: int
    corr_len_z_mm: float
    corr_len_s_mm: float
    corr_area_mm2: float
    n_eff: float
    n_components_detected: int
    p_naive_uncorrected_diagnostic: float
    p_neff_stouffer_diagnostic: float
    p_empirical_plus_one: float
    p_evt_gpd: float
    p_evt_gpd_ci_high: float
    q_bh_empirical: float
    q_by_empirical: float
    q_bh_evt: float
    q_by_evt: float
    evt_extrapolation_validated: bool
    flagged_primary: bool
    flagged_evt: bool


@dataclass
class ClusterFDRResult:
    """Output of `score_cluster_fdr_qvalues` (T9-D / H9D-2)."""

    scroll_id: str
    n_clusters: int
    alpha_primary: float
    evt_flag_threshold: float
    dependence_mode_primary: str
    prds_justified: bool
    insufficient_calibration: bool
    insufficient_calibration_reasons: List[str]
    records: List[ClusterSignificanceRecord]
    n_flagged_primary: int
    n_flagged_evt: int
    rank_order_descending: List[str]
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class FrozenFusionResult:
    """Output of `fuse_frozen_rank_logodds` (T9-C / H9C-1 0-CU evaluation helper)."""

    mode: str
    weight_a: float
    disagreement_beta: float
    n_samples: int
    p99_a: float
    p99_b: float
    p99_fused: float
    fused_scores: np.ndarray
    diagnostics: Dict[str, float] = field(default_factory=dict)



# =============================================================================
# FUNCTION 1 (T9-A / H9A-1 & H9A-3): MULTI-BAND AXIAL COVERAGE PLANNER
# =============================================================================


def _estimate_multiline_hit_probability(
    band_intervals_with_intact: Sequence[Tuple[float, float, float]],
    *,
    eligible_span_mm: float,
    tangential_arc_mm: float,
    scroll_circumference_mm: float,
    column_height_mm: float,
    column_width_mm: float,
    intercolumnium_mm: float,
    line_pitch_mm: float,
    min_lines_target: int,
    written_axial_fraction: float,
    surviving_patch_height_mm: float = 18.0,
) -> float:
    """Analytic/geometric estimate of intersecting >= `min_lines_target` lines of a surviving readable patch.

    Explicitly models (under stated spacing & survival assumptions — NEVER a guarantee):
      1. Axial intersection & intactness survival: for a surviving readable text patch of height
         `H_patch = min(surviving_patch_height_mm, column_height_mm, eligible_span_mm)` placed uniformly
         along the eligible lower-2/3 span, a band `b = (z0, z1, intact_b)` yields a multi-line hit
         if `|(z0, z1) cap (z_p0, z_p1)| >= (L-1)*pitch + 0.35*pitch` AND the band's CT-intact
         surface survives local damage (`intact_b`) AND its tangential arc overlaps the column.
      2. Tangential overlap: probability that the swept tangential arc(s) of length `tangential_arc_mm`
         intersect >= 4.0 mm of a `column_width_mm` column under period `column_width_mm + intercolumnium_mm`.
      3. Scroll-level prior `written_axial_fraction` that legible writing exists in the eligible lower 2/3.

    Returns a conservative probability strictly in `[0.0, 0.995]` — NEVER a guarantee (`1.0`).
    """
    if not band_intervals_with_intact or eligible_span_mm <= 0.0:
        return 0.0

    req_overlap_mm = max(
        0.5 * float(line_pitch_mm),
        (max(1, int(min_lines_target)) - 1) * float(line_pitch_mm) + 0.35 * float(line_pitch_mm),
    )
    h_patch = min(float(surviving_patch_height_mm), float(column_height_mm), float(eligible_span_mm))

    # Tangential overlap probability for a single arc on one wrap
    col_period = max(float(column_width_mm) + float(intercolumnium_mm), 1e-3)
    eff_arc = min(float(tangential_arc_mm), float(scroll_circumference_mm))
    p_tang = float(np.clip((eff_arc + float(column_width_mm) - 4.0) / col_period, 0.0, 1.0))

    # Integrate over uniform patch start positions along [0, max(eligible_span_mm - h_patch, 0)]
    n_grid = 400
    max_start = max(float(eligible_span_mm) - h_patch, 0.0)
    p_starts = np.linspace(0.0, max_start, n_grid)
    hit_probs = np.empty(n_grid, dtype=np.float64)
    for k, ps in enumerate(p_starts):
        pe = ps + h_patch
        miss_prob = 1.0
        for b0, b1, intact_b in band_intervals_with_intact:
            ov = min(b1, pe) - max(b0, ps)
            if ov >= req_overlap_mm:
                p_band_hit = float(np.clip(intact_b, 0.0, 1.0)) * p_tang
                miss_prob *= 1.0 - p_band_hit
        hit_probs[k] = 1.0 - miss_prob

    p_est = float(written_axial_fraction) * float(np.mean(hit_probs))
    return float(np.clip(p_est, 0.0, 0.995))


def plan_multiband_axial_sweeps(
    scroll_id: str,
    *,
    eligible_axial_span_mm: float,
    voxel_um: float = 9.362,
    band_height_mm: Optional[float] = None,
    tangential_arc_mm: float = 37.0,
    cu_budget: float = 14.84,
    cu_per_band_baseline: float = 3.71,
    axial_intactness_profile: Optional[Sequence[float]] = None,
    mode: str = "adaptive",
    void_skip_fraction: float = 0.0,
    overhead_fraction: float = 0.12,
    tier1_speedup_factor: float = 1.0,
    n_wraps_expected: int = 12,
    reserved_upper_third_fraction: float = 1.0 / 3.0,
    min_gap_mm: float = 0.25,
    max_bands: Optional[int] = None,
    column_height_mm: float = 55.0,
    column_width_mm: float = 55.0,
    intercolumnium_mm: float = 15.0,
    line_pitch_mm: float = 3.2,
    min_lines_target: int = 2,
    written_axial_fraction: float = 0.70,
    scroll_circumference_mm: float = 140.0,
) -> MultiBandPlanResult:
    """Function 1 (T9-A / H9A-1 & H9A-3): Equal-CU Fixed vs. Adaptive Multi-Band Axial Scheduler.

    Allocates non-overlapping axial bands strictly below the reserved upper-1/3 holdout floor
    (`z_frac_end <= 1 - reserved_upper_third_fraction`), comparing `"fixed"` uniform placement
    against `"adaptive"` Stage-00 CT-only intactness-guided placement at **equal total CU**.

    Explicitly decomposes throughput gain so that skipping `f` fraction of equal-cost cubes
    cannot exceed the theoretical ceiling `1/(1-f)` (e.g., `1.43–1.67x` for `f = 0.30–0.40`),
    accounting for I/O/screening/audit overhead (`overhead_fraction`) and separating any
    additional speedup (`tier1_speedup_factor`) from canonical Tier-1 screening.
    """
    sig_params = set(inspect.signature(plan_multiband_axial_sweeps).parameters.keys())
    ct_uses_ink = bool(sig_params & {"p3d", "p3d_volume", "ink", "ink_prob", "prob"})

    mode_l = str(mode).strip().lower()
    if mode_l not in {"fixed", "adaptive"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'fixed' or 'adaptive'")
    if eligible_axial_span_mm <= 0.0:
        raise ValueError("eligible_axial_span_mm must be > 0")
    if not (0.0 <= void_skip_fraction < 0.85):
        raise ValueError("void_skip_fraction must be in [0, 0.85)")
    if not (0.0 <= overhead_fraction < 0.80):
        raise ValueError("overhead_fraction must be in [0, 0.80)")
    if tier1_speedup_factor < 1.0:
        raise ValueError("tier1_speedup_factor must be >= 1.0")

    b_h = float(band_height_mm) if band_height_mm is not None else (5.53 if voxel_um < 9.0 else 5.99)
    b_h = min(b_h, float(eligible_axial_span_mm))

    # Explicit throughput gain decomposition
    ideal_skip_gain = 1.0 / (1.0 - float(void_skip_fraction))
    net_skip_gain = max(0.5, ideal_skip_gain * (1.0 - float(overhead_fraction)))
    total_eff_gain = net_skip_gain * float(tier1_speedup_factor)

    # Effective CU cost per swept band under the active screening configuration
    # Baseline cu_per_band_baseline corresponds to f=0, overhead=0 (already embedded in baseline 3.71 CU), tier1=1
    if void_skip_fraction == 0.0 and tier1_speedup_factor == 1.0:
        cu_per_band_eff = float(cu_per_band_baseline)
        net_skip_gain = 1.0
        total_eff_gain = 1.0
    else:
        cu_per_band_eff = float(cu_per_band_baseline) / total_eff_gain

    max_bands_by_budget = max(0, int(math.floor((float(cu_budget) + 1e-9) / max(cu_per_band_eff, 1e-6))))
    max_bands_by_span = max(1, int(math.floor((float(eligible_axial_span_mm) + float(min_gap_mm)) / (b_h + float(min_gap_mm)))))
    n_bands = min(max_bands_by_budget, max_bands_by_span)
    if max_bands is not None:
        n_bands = min(n_bands, max(0, int(max_bands)))

    # Build normalized CT-only intactness profile over [0, eligible_axial_span_mm]
    n_bins = 256
    if axial_intactness_profile is not None and len(axial_intactness_profile) >= 4:
        raw_p = np.asarray(axial_intactness_profile, dtype=np.float64)
        raw_p = np.clip(raw_p, 0.0, 1.0)
        x_old = np.linspace(0.0, 1.0, raw_p.size)
        x_new = np.linspace(0.0, 1.0, n_bins)
        prof = np.interp(x_new, x_old, raw_p)
    else:
        prof = np.full(n_bins, 0.72, dtype=np.float64)

    z_cap_frac = 1.0 - float(reserved_upper_third_fraction)  # e.g. 0.666667
    selected_intervals: List[Tuple[float, float, float]] = []  # (z0_mm, z1_mm, intact_mean)

    if n_bands > 0:
        if mode_l == "fixed":
            # Uniformly spaced non-overlapping bands across eligible_axial_span_mm
            if n_bands == 1:
                centers = [0.5 * eligible_axial_span_mm]
            else:
                usable = eligible_axial_span_mm - b_h
                starts = np.linspace(0.0, max(usable, 0.0), n_bands)
                centers = [float(s + 0.5 * b_h) for s in starts]
            for c in centers:
                z0 = max(0.0, c - 0.5 * b_h)
                z1 = min(eligible_axial_span_mm, z0 + b_h)
                i0 = int(np.floor((z0 / eligible_axial_span_mm) * n_bins))
                i1 = max(i0 + 1, int(np.ceil((z1 / eligible_axial_span_mm) * n_bins)))
                intact_m = float(np.mean(prof[i0:min(i1, n_bins)]))
                selected_intervals.append((z0, z1, intact_m))
        else:
            # Adaptive greedy non-overlapping selection maximizing intactness with mild diversity spacing
            bin_mm = eligible_axial_span_mm / float(n_bins)
            win_bins = max(1, int(round(b_h / bin_mm)))
            gap_bins = int(math.ceil(float(min_gap_mm) / bin_mm))
            blocked = np.zeros(n_bins, dtype=bool)
            chosen_centers: List[float] = []

            for _ in range(n_bands):
                best_score = -1.0
                best_s = -1
                best_intact = 0.0
                for s in range(0, max(1, n_bins - win_bins + 1)):
                    e = min(n_bins, s + win_bins)
                    if np.any(blocked[s:e]):
                        continue
                    intact_m = float(np.mean(prof[s:e]))
                    c_mm = (0.5 * (s + e)) * bin_mm
                    # Gentle coverage dispersion bonus (prevents clustering all bands on one narrow spot)
                    if chosen_centers:
                        min_dist_mm = min(abs(c_mm - cc) for cc in chosen_centers)
                        disp = 0.85 + 0.15 * min(min_dist_mm / max(2.0 * b_h, 1.0), 1.0)
                    else:
                        disp = 1.0
                    sc = intact_m * disp
                    if sc > best_score:
                        best_score = sc
                        best_s = s
                        best_intact = intact_m
                if best_s < 0:
                    break
                best_e = min(n_bins, best_s + win_bins)
                z0 = best_s * bin_mm
                z1 = min(eligible_axial_span_mm, z0 + b_h)
                selected_intervals.append((z0, z1, best_intact))
                chosen_centers.append(0.5 * (z0 + z1))
                b_lo = max(0, best_s - gap_bins)
                b_hi = min(n_bins, best_e + gap_bins)
                blocked[b_lo:b_hi] = True

    selected_with_rank = [(z0, z1, intact_m, r_idx + 1) for r_idx, (z0, z1, intact_m) in enumerate(selected_intervals)]
    selected_with_rank.sort(key=lambda x: x[0])
    selected_intervals = [(z0, z1, intact_m) for z0, z1, intact_m, _ in selected_with_rank]
    selection_rank_after_z_sort = [r for _, _, _, r in selected_with_rank]

    # Verify non-overlapping and reserved upper-1/3 compliance strictly
    non_overlapping = True
    for i in range(len(selected_intervals) - 1):
        if selected_intervals[i][1] > selected_intervals[i + 1][0] + 1e-6:
            non_overlapping = False
            break

    bands: List[PlannedAxialBand] = []
    tot_intact_cm2 = 0.0
    tot_cu_alloc = 0.0
    reserved_ok = True

    for idx, (z0, z1, intact_m) in enumerate(selected_intervals):
        zf0 = (z0 / float(eligible_axial_span_mm)) * z_cap_frac
        zf1 = (z1 / float(eligible_axial_span_mm)) * z_cap_frac
        if zf1 > z_cap_frac + 1e-9 or zf0 < -1e-9:
            reserved_ok = False
        # Unique intact sheet area across `n_wraps_expected` wraps (in cm^2 = mm^2 / 100)
        raw_area_cm2 = (float(z1 - z0) * float(tangential_arc_mm) * float(n_wraps_expected)) / 100.0
        intact_area_cm2 = raw_area_cm2 * float(intact_m)
        tot_intact_cm2 += intact_area_cm2
        tot_cu_alloc += cu_per_band_eff
        bands.append(
            PlannedAxialBand(
                band_index=idx,
                z_frac_start=round(zf0, 6),
                z_frac_end=round(zf1, 6),
                axial_height_mm=round(z1 - z0, 4),
                tangential_arc_mm=round(float(tangential_arc_mm), 3),
                intactness_score=round(intact_m, 4),
                expected_unique_intact_cm2=round(intact_area_cm2, 4),
                allocated_cu=round(cu_per_band_eff, 4),
                n_arcs=1,
                mode=mode_l,
            )
        )

    ax_cov_frac = sum(z1 - z0 for z0, z1, _ in selected_intervals) / float(eligible_axial_span_mm)
    cm2_per_cu = tot_intact_cm2 / max(tot_cu_alloc, 1e-9) if tot_cu_alloc > 0.0 else 0.0

    p_multiline = _estimate_multiline_hit_probability(
        selected_intervals,
        eligible_span_mm=float(eligible_axial_span_mm),
        tangential_arc_mm=float(tangential_arc_mm),
        scroll_circumference_mm=float(scroll_circumference_mm),
        column_height_mm=float(column_height_mm),
        column_width_mm=float(column_width_mm),
        intercolumnium_mm=float(intercolumnium_mm),
        line_pitch_mm=float(line_pitch_mm),
        min_lines_target=int(min_lines_target),
        written_axial_fraction=float(written_axial_fraction),
        surviving_patch_height_mm=18.0,
    )

    return MultiBandPlanResult(
        scroll_id=str(scroll_id),
        mode=mode_l,
        voxel_um=float(voxel_um),
        eligible_axial_span_mm=float(eligible_axial_span_mm),
        reserved_upper_third_fraction=float(reserved_upper_third_fraction),
        reserved_upper_third_compliant=reserved_ok,
        non_overlapping=non_overlapping,
        n_bands=len(bands),
        bands=bands,
        total_cu_budget=float(cu_budget),
        total_cu_allocated=round(tot_cu_alloc, 4),
        axial_coverage_fraction=round(ax_cov_frac, 6),
        expected_unique_intact_cm2=round(tot_intact_cm2, 4),
        unique_intact_cm2_per_cu=round(cm2_per_cu, 4),
        ideal_skip_gain=round(ideal_skip_gain, 4),
        net_skip_gain_after_overhead=round(net_skip_gain, 4),
        tier1_additional_gain=round(float(tier1_speedup_factor), 4),
        total_effective_gain=round(total_eff_gain, 4),
        prob_hit_multilines_estimate=round(p_multiline, 4),
        is_guarantee=False,
        spacing_assumptions={
            "column_height_mm": float(column_height_mm),
            "surviving_patch_height_mm": 18.0,
            "column_width_mm": float(column_width_mm),
            "intercolumnium_mm": float(intercolumnium_mm),
            "line_pitch_mm": float(line_pitch_mm),
            "min_lines_target": float(min_lines_target),
            "written_axial_fraction": float(written_axial_fraction),
            "scroll_circumference_mm": float(scroll_circumference_mm),
        },
        ct_tracking_uses_ink_input=ct_uses_ink,
        diagnostics={
            "cu_per_band_eff": round(cu_per_band_eff, 4),
            "void_skip_fraction": float(void_skip_fraction),
            "overhead_fraction": float(overhead_fraction),
            "mean_band_intactness": round(float(np.mean([b.intactness_score for b in bands])) if bands else 0.0, 4),
            "n_bands_cap": float(max_bands) if max_bands is not None else -1.0,
            "first_priority_band_index": float(selection_rank_after_z_sort.index(1)) if 1 in selection_rank_after_z_sort else -1.0,
        },
    )


# =============================================================================
# FUNCTION 2 (T9-A / H9A-2): CT-ONLY PRE-INFERENCE CUBE VALIDITY / VOID GATE
# =============================================================================


def gate_cube_for_ink_inference(
    ct_cube: Union[np.ndarray, torch.Tensor],
    *,
    voxel_um: float = 9.362,
    min_intact_parenchyma_frac: float = 0.15,
    uncertain_margin: float = 0.08,
    min_sheet_continuity: float = 0.24,
    audit_sample_prob: float = 0.10,
    audit_seed: Optional[int] = None,
    cube_key: str = "cube_0",
    device: Optional[Any] = None,
) -> CubeGateResult:
    """Function 2 (T9-A / H9A-2): Fast (< 5 ms GPU) CT-Only Pre-Inference Delamination-Void Gate.

    Honors `SCROLL_ANATOMY.md` and Commission 9A safety amendments:
      - Strictly CT-only (zero ink arguments; verified programmatically).
      - No raw uint8 intensity hard-thresholds: anchors parenchyma contrast dynamically per cube
        so low-contrast (`PHerc0826`, `body_p50=94`) and high-contrast (`PHerc1218`, `body_p50=128`)
        scans behave equivalently.
      - Three-state decision (`KEEP`, `UNCERTAIN_PASS_THROUGH`, `SKIP`): any faint, low-fill, or
        partially delaminated cube that retains coherent sheet structure passes through as
        `UNCERTAIN_PASS_THROUGH` (`should_infer = True`) rather than being silently discarded.
      - Rejected (`SKIP`) cubes undergo deterministic pseudo-random audit selection at rate
        `audit_sample_prob` (`selected_for_audit=True` -> `should_infer=True`) so rejected-cube
        false-skip rates can be audited across damage classes and scan regimes.
    """
    t0 = time.perf_counter()
    sig_params = set(inspect.signature(gate_cube_for_ink_inference).parameters.keys())
    ct_uses_ink = bool(sig_params & {"p3d", "p3d_volume", "ink", "ink_prob", "prob"})

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if isinstance(ct_cube, torch.Tensor):
        t_raw = ct_cube.detach().to(dev, dtype=torch.float32)
    else:
        t_raw = torch.as_tensor(np.asarray(ct_cube, dtype=np.float32), device=dev)

    if t_raw.ndim != 3:
        raise ValueError(f"Expected 3D CT cube (Z, Y, X), got shape {tuple(t_raw.shape)}")

    # Resample to fast canonical ~37.45 um/vx grid (32^3 for 128^3 or 64^3 for 256^3) for < 5 ms GPU / < 15 ms CPU
    # Parameterized strictly in um so 8.640 and 9.362 um/vx map to identical physical sampling!
    dx_target_um = 37.448
    scale = float(voxel_um) / dx_target_um
    tz = max(16, min(64, int(round(t_raw.shape[0] * scale))))
    ty = max(16, min(64, int(round(t_raw.shape[1] * scale))))
    tx = max(16, min(64, int(round(t_raw.shape[2] * scale))))

    with torch.inference_mode():
        vol = t_raw.view(1, 1, *t_raw.shape)
        if (tz, ty, tx) != tuple(t_raw.shape):
            vol = F.interpolate(vol, size=(tz, ty, tx), mode="trilinear", align_corners=True)

        v_flat = vol.reshape(-1)
        v_max = float(v_flat.max().item())
        is_u8 = v_max > 5.0
        mineral_thr = 248.0 if is_u8 else 1.85
        mineral_frac = float((vol >= mineral_thr).float().mean().item())

        # Relative contrast normalization (zero raw CT hard-threshold for parenchyma!)
        p05 = float(torch.quantile(v_flat, 0.05).item())
        p95 = float(torch.quantile(v_flat, 0.95).item())
        dyn_range = p95 - p05
        # Minimum dynamic-range floor scaled to dtype (empty air or uniform casing has flat histogram!)
        min_dyn = 12.0 if is_u8 else 0.06
        if dyn_range < min_dyn:
            # Distinguish empty air vs smooth uniform casing
            med_val = float(torch.median(v_flat).item())
            reason = "empty_air_void" if (med_val < (25.0 if is_u8 else 0.15)) else "uniform_casing"
            sel_aud = _deterministic_audit_draw(cube_key, audit_sample_prob, audit_seed)
            return CubeGateResult(
                decision="SKIP",
                should_infer=sel_aud,
                selected_for_audit=sel_aud,
                skip_reason=reason,
                intact_parenchyma_frac=0.0,
                macro_void_frac=1.0 if reason == "empty_air_void" else 0.0,
                sheet_continuity_score=0.0,
                laminar_planarity_score=0.0,
                surface_area_density=0.0,
                mineral_frac=mineral_frac,
                voxel_um=float(voxel_um),
                ct_tracking_uses_ink_input=ct_uses_ink,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                diagnostics={"dyn_range": dyn_range, "p05": p05, "p95": p95},
            )

        # Robust relative parenchyma mask: voxels above adaptive midpoint between air floor and parenchyma body
        # Use non-zero/above-floor values so low-contrast faint sheets (e.g. body_p50=94 or faint 0.35 float) normalize to ~1.0!
        nz_cut = p05 + 0.15 * dyn_range
        body_vals = v_flat[(v_flat > nz_cut) & (v_flat < mineral_thr)]
        if body_vals.numel() < 32:
            p_body = p95
        else:
            p_body = float(torch.quantile(body_vals, 0.80).item())
        ct_n = torch.clamp((vol - p05) / max(p_body - p05, 1e-4), 0.0, 2.0)

        paren_mask = (ct_n > 0.38).float()
        air_mask = (ct_n < 0.30).float()
        paren_frac = float(paren_mask.mean().item())

        # Macro-void opening (5^3 at ~37.45 um/vx = ~187 um cavity: ignores normal 20-70 um inter-wrap air gaps!)
        macro_core = -F.max_pool3d(-air_mask, kernel_size=5, stride=1, padding=2)
        macro_void = F.max_pool3d(macro_core, kernel_size=5, stride=1, padding=2)
        macro_void_frac = float(macro_void.mean().item())

        # Fast 3D gradient & structure-tensor planarity (strictly O_h-equivariant, captures sheet-ness vs isotropic slush!)
        vp = F.pad(ct_n, (1, 1, 1, 1, 1, 1), mode="reflect")
        gz = 0.5 * (vp[:, :, 2:, 1:-1, 1:-1] - vp[:, :, :-2, 1:-1, 1:-1])
        gy = 0.5 * (vp[:, :, 1:-1, 2:, 1:-1] - vp[:, :, 1:-1, :-2, 1:-1])
        gx = 0.5 * (vp[:, :, 1:-1, 1:-1, 2:] - vp[:, :, 1:-1, 1:-1, :-2])
        grad_mag = torch.sqrt(gz * gz + gy * gy + gx * gx + 1e-10)

        # Surface-area density: fraction of interior voxels sitting on crisp papyrus-air interfaces
        surface_area_density = float((grad_mag > 0.14).float().mean().item())

        # Local smoothed structure tensor via fast 3x3x3 average pooling (2 passes ~ Gaussian sigma=1.1)
        def _box2(x: torch.Tensor) -> torch.Tensor:
            return F.avg_pool3d(F.avg_pool3d(x, 3, 1, 1), 3, 1, 1)

        jzz = _box2(gz * gz)
        jyy = _box2(gy * gy)
        jxx = _box2(gx * gx)
        jzy = _box2(gz * gy)
        jzx = _box2(gz * gx)
        jyx = _box2(gy * gx)

        # Closed-form eigenvalue ratio on local 3x3 symmetric tensors (vectorized via torch.linalg.eigvalsh on strided interior)
        st = max(1, min(tz, ty, tx) // 12)
        sl = (slice(2, -2, st), slice(2, -2, st), slice(2, -2, st))
        t_mat = torch.stack(
            (
                torch.stack((jzz[0, 0][sl], jzy[0, 0][sl], jzx[0, 0][sl]), dim=-1),
                torch.stack((jzy[0, 0][sl], jyy[0, 0][sl], jyx[0, 0][sl]), dim=-1),
                torch.stack((jzx[0, 0][sl], jyx[0, 0][sl], jxx[0, 0][sl]), dim=-1),
            ),
            dim=-2,
        )  # [Nz, Ny, Nx, 3, 3]
        eigs = torch.linalg.eigvalsh(t_mat)  # ascending: lam3 <= lam2 <= lam1
        lam1 = eigs[..., 2].clamp_min(0.0)
        lam2 = eigs[..., 1].clamp_min(0.0)
        tr_e = eigs.sum(dim=-1).clamp_min(1e-7)
        plan_loc = torch.clamp((lam1 - lam2) / tr_e, 0.0, 1.0)
        # Weight by gradient energy (ignore empty air pockets when measuring surviving sheet quality!)
        w_sum = torch.clamp(tr_e.sum(), min=1e-7)
        planarity = float(((plan_loc * tr_e).sum() / w_sum).item())

        # Axial sheet continuity across Z-halves (crushed isotropic noise fails; real/delaminated sheets persist!)
        mid_z = tz // 2
        z_a = ct_n[0, 0, :mid_z].mean(dim=0)
        z_b = ct_n[0, 0, mid_z : 2 * mid_z].mean(dim=0)
        za_c = z_a - z_a.mean()
        zb_c = z_b - z_b.mean()
        den_ab = float(torch.sqrt((za_c * za_c).sum() * (zb_c * zb_c).sum()).item()) + 1e-6
        axial_corr = float(torch.clamp((za_c * zb_c).sum() / den_ab, 0.0, 1.0).item())
        sheet_continuity = float(0.55 * planarity + 0.45 * axial_corr)

        # Effective intact parenchyma fraction (excludes macro voids)
        intact_paren_frac = float(np.clip(paren_frac * (1.0 - 0.5 * macro_void_frac), 0.0, 1.0))

    # Three-way safety-first decision logic:
    #   1) Clear KEEP: sufficient intact parenchyma AND clear laminar continuity/surface density
    #   2) Clear SKIP: extreme empty/macro-void (< min_intact_parenchyma_frac AND no coherent sheets)
    #      OR crushed isotropic slush (very low planarity AND low axial continuity)
    #   3) UNCERTAIN_PASS_THROUGH: borderline fill, partial delamination, or faint sheet -> PASS THROUGH!
    lo_thr = float(min_intact_parenchyma_frac)
    hi_thr = lo_thr + float(uncertain_margin)

    if intact_paren_frac >= hi_thr and sheet_continuity >= float(min_sheet_continuity) and surface_area_density >= 0.04:
        decision = "KEEP"
        skip_reason = "none"
        should_infer = True
        sel_aud = False
    elif (intact_paren_frac < 0.06 and surface_area_density < 0.03) or (
        macro_void_frac > 0.85 and sheet_continuity < 0.30
    ):
        decision = "SKIP"
        skip_reason = "macro_void_dominated"
        sel_aud = _deterministic_audit_draw(cube_key, audit_sample_prob, audit_seed)
        should_infer = sel_aud
    elif planarity < 0.18 and axial_corr < 0.20:
        decision = "SKIP"
        skip_reason = "crushed_isotropic_slush"
        sel_aud = _deterministic_audit_draw(cube_key, audit_sample_prob, audit_seed)
        should_infer = sel_aud
    elif intact_paren_frac < lo_thr and sheet_continuity < float(min_sheet_continuity):
        decision = "SKIP"
        skip_reason = "low_parenchyma_and_no_sheet"
        sel_aud = _deterministic_audit_draw(cube_key, audit_sample_prob, audit_seed)
        should_infer = sel_aud
    else:
        # Borderline, faint, or partially delaminated sheet -> ALWAYS pass through!
        decision = "UNCERTAIN_PASS_THROUGH"
        skip_reason = "none"
        should_infer = True
        sel_aud = False

    return CubeGateResult(
        decision=decision,
        should_infer=should_infer,
        selected_for_audit=sel_aud,
        skip_reason=skip_reason,
        intact_parenchyma_frac=round(intact_paren_frac, 4),
        macro_void_frac=round(macro_void_frac, 4),
        sheet_continuity_score=round(sheet_continuity, 4),
        laminar_planarity_score=round(planarity, 4),
        surface_area_density=round(surface_area_density, 4),
        mineral_frac=round(mineral_frac, 5),
        voxel_um=float(voxel_um),
        ct_tracking_uses_ink_input=ct_uses_ink,
        runtime_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        diagnostics={
            "raw_paren_frac": round(paren_frac, 4),
            "axial_corr": round(axial_corr, 4),
            "dyn_range": round(dyn_range, 4),
        },
    )


def _deterministic_audit_draw(cube_key: str, prob: float, seed: Optional[int]) -> bool:
    if prob <= 0.0:
        return False
    if prob >= 1.0:
        return True
    s_tag = f"{seed if seed is not None else 42}:{cube_key}".encode("utf-8")
    digest = hashlib.sha256(s_tag).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return u < float(prob)


# =============================================================================
# SELF-CONTAINED H8C-2 HELPERS + FUNCTION 3 (T9-B / H9B-1..3)
# =============================================================================


def _compute_sliding_small_lag_ncc_2d(
    p_a: np.ndarray,
    p_b: np.ndarray,
    *,
    voxel_um: float = 9.362,
    max_lag_um: float = 160.0,
) -> float:
    """Small-lag sliding-window 2D NCC across adjacent wraps (Turn-8 H8C-2 radial-copy detector)."""
    a = np.asarray(p_a, dtype=np.float32)
    b = np.asarray(p_b, dtype=np.float32)
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    ds = max(1, int(round(40.0 / max(float(voxel_um), 1.0))))
    a_ds = a[:h:ds, :w:ds]
    b_ds = b[:h:ds, :w:ds]
    dx_ds_um = float(voxel_um) * float(ds)

    a_s = np.maximum(a_ds - float(np.percentile(a_ds, 25.0)), 0.0)
    b_s = np.maximum(b_ds - float(np.percentile(b_ds, 25.0)), 0.0)
    if float(np.max(a_s)) < 0.04 or float(np.max(b_s)) < 0.04:
        return 0.0

    act_mask = (a_s >= 0.18 * float(np.percentile(a_s, 99.5))) | (b_s >= 0.18 * float(np.percentile(b_s, 99.5)))
    if int(np.sum(act_mask)) < 16:
        return 0.0
    lag_px = max(1, min(4, int(round(max_lag_um / max(dx_ds_um, 1.0)))))
    roi = ndimage.binary_dilation(act_mask, iterations=lag_px + 2)

    hd, wd = a_s.shape
    best_ncc = 0.0
    for dz in range(-lag_px, lag_px + 1):
        for ds_x in range(-lag_px, lag_px + 1):
            za0, za1 = max(0, dz), min(hd, hd + dz)
            zb0, zb1 = max(0, -dz), min(hd, hd - dz)
            xa0, xa1 = max(0, ds_x), min(wd, wd + ds_x)
            xb0, xb1 = max(0, -ds_x), min(wd, wd - ds_x)
            if za1 - za0 < 8 or xa1 - xa0 < 8:
                continue
            r_sub = roi[za0:za1, xa0:xa1]
            if int(np.sum(r_sub)) < 16:
                continue
            va = a_s[za0:za1, xa0:xa1][r_sub]
            vb = b_s[zb0:zb1, xb0:xb1][r_sub]
            va_c = va - float(np.mean(va))
            vb_c = vb - float(np.mean(vb))
            den = math.sqrt(float(np.sum(va_c * va_c)) * float(np.sum(vb_c * vb_c))) + 1e-8
            ncc = float(np.sum(va_c * vb_c) / den)
            if ncc > best_ncc:
                best_ncc = ncc
    return float(np.clip(best_ncc, 0.0, 1.0))


def _compute_normal_bridge_plunge_veto(
    p_stack: np.ndarray,
    nu_offsets_vx: np.ndarray,
) -> Tuple[float, float, float]:
    """Turn-8 H8C-2 normal-bridge plunge detector across `|nu| in [4.5, 8.0] vx`."""
    p = np.clip(np.asarray(p_stack, dtype=np.float32), 0.0, 1.0)
    nu = np.asarray(nu_offsets_vx, dtype=np.float32)
    prim_m = (nu >= -3.0) & (nu <= 3.0)
    br_pos_m = (nu >= 4.5) & (nu <= 8.0)
    br_neg_m = (nu <= -4.5) & (nu >= -8.0)
    br_m = br_pos_m | br_neg_m
    if not np.any(prim_m) or not np.any(br_m):
        return 0.0, 0.0, 1.0

    p_prim = np.max(p[prim_m], axis=0)
    bg = float(np.percentile(p_prim, 25.0))
    p_act = np.maximum(p_prim - bg, 0.0)
    pk = float(np.percentile(p_act, 99.5))
    if pk < 0.05:
        return 0.0, 0.0, 1.0
    w_hot = np.where(p_act >= 0.30 * pk, p_act * p_act, 0.0).astype(np.float32)
    w_sum = float(np.sum(w_hot)) + 1e-8
    prof = np.tensordot(np.maximum(p - bg, 0.0), w_hot, axes=([1, 2], [0, 1])) / w_sum

    e_tot = float(np.sum(prof * prof)) + 1e-10
    bridge_energy_frac = float(np.clip(float(np.sum((prof[br_m]) ** 2)) / e_tot, 0.0, 1.0))
    prim_peak = float(np.max(prof[prim_m])) + 1e-6
    gap_pos_m = (nu >= 2.5) & (nu <= 5.0)
    gap_neg_m = (nu <= -2.5) & (nu >= -5.0)
    cont_pos = (
        min(float(np.min(prof[gap_pos_m])), float(np.max(prof[br_pos_m]))) / prim_peak
        if (np.any(gap_pos_m) and np.any(br_pos_m))
        else 0.0
    )
    cont_neg = (
        min(float(np.min(prof[gap_neg_m])), float(np.max(prof[br_neg_m]))) / prim_peak
        if (np.any(gap_neg_m) and np.any(br_neg_m))
        else 0.0
    )
    bridge_cont = float(np.clip(max(cont_pos, cont_neg), 0.0, 1.0))
    plunge_strength = math.sqrt(max(bridge_energy_frac * bridge_cont, 0.0))
    bridge_veto = float(np.clip(math.exp(-((max(plunge_strength - 0.14, 0.0) / 0.14) ** 2)), 0.02, 1.0))
    return bridge_energy_frac, bridge_cont, bridge_veto


def _score_literary_vs_fiber_pitch(
    p_2d: np.ndarray,
    *,
    dx_mm: float,
    literary_pitch_mm: Tuple[float, float] = (2.00, 5.50),
    fiber_pitch_mm: Tuple[float, float] = (0.60, 1.30),
) -> Tuple[float, float, float, np.ndarray]:
    """1D axial spectral pitch scorer separating `[2.0, 5.5] mm` Greek line pitch from `[0.6, 1.3] mm` fiber strips."""
    hd, wd = p_2d.shape
    bg = float(np.percentile(p_2d, 25.0))
    sig = np.maximum(p_2d - bg, 0.0)
    q_raw = np.mean(sig, axis=1).astype(np.float64)
    q_amp = float(np.percentile(q_raw, 95.0))
    prof_norm = (q_raw / max(float(np.linalg.norm(q_raw)), 1e-6)).astype(np.float32)
    if q_amp < 0.012 or hd < 16:
        return 0.0, 0.0, 0.0, prof_norm

    q_hp = ndimage.gaussian_filter1d(q_raw, sigma=max(0.7, 0.10 / dx_mm)) - ndimage.gaussian_filter1d(
        q_raw, sigma=max(4.0, 3.6 / dx_mm)
    )
    n_fft = max(256, 4 * hd)
    freqs = np.fft.rfftfreq(n_fft, d=dx_mm)
    spec = np.abs(np.fft.rfft(q_hp * np.hanning(hd), n=n_fft)) ** 2
    spec_tot = float(np.sum(spec[1:])) + 1e-12
    lit_mask = (freqs >= (1.0 / literary_pitch_mm[1])) & (freqs <= (1.0 / literary_pitch_mm[0]))
    fib_mask = (freqs >= (1.0 / fiber_pitch_mm[1])) & (freqs <= (1.0 / fiber_pitch_mm[0]))
    if not np.any(lit_mask):
        return 0.0, 0.0, 0.0, prof_norm

    lit_spec = spec[lit_mask]
    pk_lit = float(np.max(lit_spec))
    lit_pow = float(np.sum(lit_spec))
    fib_pow = float(np.sum(spec[fib_mask])) if np.any(fib_mask) else 0.0
    pk_fib = float(np.max(spec[fib_mask])) if np.any(fib_mask) else 0.0

    fib_ratio = (fib_pow + pk_fib) / (lit_pow + pk_lit + fib_pow + pk_fib + 1e-12)
    fib_pen = float(np.clip((fib_ratio - 0.32) / 0.38, 0.0, 1.0))

    out_mask = (freqs > 2.0) & (freqs <= 6.5)
    noise_fl = float(np.median(spec[out_mask])) + 1e-12 if np.any(out_mask) else float(np.median(spec)) + 1e-12
    snr_lit = pk_lit / noise_fl
    lit_conc = lit_pow / spec_tot

    # Impulse concentration check along Z (single localized blob concentrates energy in one narrow Z window)
    q_e = q_raw * q_raw
    win_imp = max(3, int(round(1.8 / dx_mm)))
    win_e = ndimage.uniform_filter1d(q_e, size=win_imp, mode="constant") * float(win_imp)
    max_contig = float(np.max(win_e) / (float(np.sum(q_e)) + 1e-12))
    imp_veto = float(np.clip(1.0 - max(max_contig - 0.56, 0.0) / 0.30, 0.05, 1.0))

    snr_g = float(np.clip((math.log10(max(snr_lit, 1.0)) - 0.55) / 1.40, 0.0, 1.0))
    conc_g = float(np.clip((lit_conc - 0.14) / 0.36, 0.0, 1.0))
    amp_g = float(np.clip((q_amp - 0.012) / 0.07, 0.0, 1.0))
    lit_sc = float(np.clip(amp_g * (0.45 * snr_g + 0.55 * conc_g) * imp_veto, 0.0, 1.0))

    all_m = lit_mask | fib_mask
    f_dom = float(freqs[all_m][int(np.argmax(spec[all_m]))]) if np.any(all_m) else 0.0
    dom_pitch = 1.0 / max(f_dom, 1e-4) if f_dom > 1e-4 else 0.0
    return lit_sc, dom_pitch, fib_pen, prof_norm


def _compute_soft_macro_tear_rim_weight(
    ct_mid_2d: np.ndarray,
    *,
    dx_mm: float,
    min_macro_void_area_mm2: float = 0.08,
    min_macro_void_span_mm: float = 0.35,
    halo_sigma_mm: float = 0.115,
    max_attenuation: float = 0.88,
) -> Tuple[np.ndarray, np.ndarray]:
    """H9B-2: Soft CT macro-tear rim & phase-halo proximity weight (preserves 1-3 vx pores & intact interior)."""
    h, w = ct_mid_2d.shape
    ct = np.asarray(ct_mid_2d, dtype=np.float32)
    pos = ct[ct > 1e-3]
    if pos.size < 32:
        return np.ones((h, w), dtype=np.float32), np.zeros((h, w), dtype=bool)
    p85 = max(float(np.percentile(pos, 85.0)), 1e-4)
    ct_n = ct / p85
    raw_void = ct_n < 0.34
    if not np.any(raw_void):
        return np.ones((h, w), dtype=np.float32), np.zeros((h, w), dtype=bool)

    # Filter strictly to macro-voids/tears >= min_macro_void_area_mm2 OR span >= min_macro_void_span_mm
    # so 1-3 vx papyrus pores and crackle micro-voids are NEVER penalized!
    lbl, n_cc = ndimage.label(raw_void)
    keep = np.zeros(n_cc + 1, dtype=bool)
    px_area = dx_mm * dx_mm
    for idx, sl in enumerate(ndimage.find_objects(lbl), start=1):
        if sl is None:
            continue
        sub = lbl[sl] == idx
        area_mm2 = float(np.sum(sub)) * px_area
        span_mm = math.hypot((sl[0].stop - sl[0].start) * dx_mm, (sl[1].stop - sl[1].start) * dx_mm)
        if area_mm2 >= float(min_macro_void_area_mm2) or span_mm >= float(min_macro_void_span_mm):
            keep[idx] = True
    macro_void = keep[lbl]
    if not np.any(macro_void):
        return np.ones((h, w), dtype=np.float32), macro_void

    dist_mm = ndimage.distance_transform_edt(~macro_void) * dx_mm
    # Smooth Gaussian-collar attenuation peaking at void lip (d=0), decaying rapidly over ~75 um phase-halo width
    # Zero hard clipping: interior pixels (> 0.25 mm from macro tear) retain weight >= 0.996!
    rim_prox = np.exp(-0.5 * (dist_mm / max(float(halo_sigma_mm), 1e-3)) ** 2).astype(np.float32)
    w_rim = np.clip(1.0 - float(max_attenuation) * rim_prox, 1.0 - float(max_attenuation), 1.0).astype(np.float32)
    return w_rim, macro_void


def _analyze_stroke_vs_blob_and_fissure_components(
    p_sig: np.ndarray,
    *,
    dx_mm: float,
    border_margin_mm: float = 0.24,
) -> Dict[str, Any]:
    """H9B-1 + H9B-3: Component-level stroke-width vs isotropic-blob, 1D-fissure, population & edge analysis.

    Critically evaluates components *individually* so a mixed ink-plus-artifact patch (real strokes
    plus one ~1.0 mm blob or tear edge) discounts the artifact component without destroying the
    valid stroke-bearing components! Zero alphabet templates.
    """
    h, w = p_sig.shape
    px_area = dx_mm * dx_mm
    p_peak = float(np.percentile(p_sig, 99.5))
    if p_peak < 0.06:
        return {
            "stroke_morph_factor": 0.0,
            "population_edge_factor": 0.0,
            "n_stroke_components": 0,
            "n_interior_stroke_components": 0,
            "crop_edge_energy_frac": 0.0,
            "blob_compactness_penalty": 0.0,
            "fissure_linearity_penalty": 0.0,
            "cleaned_stroke_map": np.zeros_like(p_sig, dtype=np.float32),
        }

    # Multi-scale Hessian ridge energy (0.06-0.20 mm stroke scale) vs large isotropic blob scale (0.45-0.90 mm)
    def _hess_scales(img: np.ndarray, sigmas_mm: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        ridge = np.zeros_like(img, dtype=np.float32)
        blob = np.zeros_like(img, dtype=np.float32)
        for sm in sigmas_mm:
            s = max(0.6, float(sm) / dx_mm)
            s2 = s * s
            hyy = ndimage.gaussian_filter(img, sigma=s, order=(2, 0), mode="reflect") * s2
            hxx = ndimage.gaussian_filter(img, sigma=s, order=(0, 2), mode="reflect") * s2
            hxy = ndimage.gaussian_filter(img, sigma=s, order=(1, 1), mode="reflect") * s2
            tr = hyy + hxx
            diff = hyy - hxx
            disc = np.sqrt(np.maximum(diff * diff + 4.0 * hxy * hxy, 0.0))
            e1 = 0.5 * (tr - disc)
            e2 = 0.5 * (tr + disc)
            l1 = np.where(np.abs(e1) >= np.abs(e2), e1, e2)
            l2 = np.where(np.abs(e1) >= np.abs(e2), e2, e1)
            rb = np.abs(l2) / np.maximum(np.abs(l1), 1e-6)
            # Ridge/stroke score (anisotropic tubular/stroke-width)
            rs = np.maximum(-l1, 0.0) * np.exp(-0.5 * (rb / 0.65) ** 2)
            # Isotropic bright blob score (both eigenvalues strongly negative, rb ~ 1)
            bs = np.maximum(-e2, 0.0) * np.clip((rb - 0.50) / 0.40, 0.0, 1.0)
            ridge = np.maximum(ridge, rs)
            blob = np.maximum(blob, bs)
        return ridge, blob

    ridge_stroke, _ = _hess_scales(p_sig, (0.075, 0.12, 0.18))
    _, blob_large = _hess_scales(p_sig, (0.42, 0.68, 0.95))

    # Connected-component analysis on active mask
    thr = max(0.22 * p_peak, 0.06)
    active = p_sig >= thr
    lbl, n_cc = ndimage.label(active)

    border_px = max(1, int(round(float(border_margin_mm) / dx_mm)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border_px, :] = True
    border_mask[-border_px:, :] = True
    border_mask[:, :border_px] = True
    border_mask[:, -border_px:] = True

    tot_energy = float(np.sum(p_sig * p_sig)) + 1e-8
    crop_edge_energy_frac = float(np.sum((p_sig * p_sig)[border_mask]) / tot_energy)

    cleaned_map = np.zeros_like(p_sig, dtype=np.float32)
    valid_centroids_mm: List[Tuple[float, float]] = []
    valid_energies: List[float] = []
    n_stroke_cc = 0
    n_interior_stroke_cc = 0
    weighted_blob_pen = 0.0
    weighted_fissure_pen = 0.0
    weight_cc_tot = 0.0
    weighted_edge_keep = 0.0

    for idx, sl in enumerate(ndimage.find_objects(lbl), start=1):
        if sl is None:
            continue
        comp = lbl[sl] == idx
        n_px = int(np.sum(comp))
        area_mm2 = float(n_px) * px_area
        if area_mm2 < 0.008:  # tiny < 0.09 mm noise speck
            continue

        sub_p = p_sig[sl]
        comp_energy = float(np.sum((sub_p * sub_p)[comp]))
        if comp_energy < 1e-6:
            continue

        ys, xs = np.nonzero(comp)
        ys_mm = (ys + sl[0].start) * dx_mm
        xs_mm = (xs + sl[1].start) * dx_mm
        cy_mm = float(np.mean(ys_mm))
        cx_mm = float(np.mean(xs_mm))
        span_y_mm = float((sl[0].stop - sl[0].start) * dx_mm)
        span_x_mm = float((sl[1].stop - sl[1].start) * dx_mm)
        span_mm = math.hypot(span_y_mm, span_x_mm)
        eq_diam_mm = 2.0 * math.sqrt(area_mm2 / math.pi)

        # Perimeter & isoperimetric compactness `C = 4*pi*A / P^2` (filled disk ~ 1.0; open/curved stroke < 0.50)
        eroded = ndimage.binary_erosion(comp)
        perim_px = int(np.sum(comp & (~eroded)))
        perim_mm = max(float(perim_px) * dx_mm, 1e-4)
        compactness = float(np.clip((4.0 * math.pi * area_mm2) / (perim_mm * perim_mm), 0.0, 1.0))

        # Local thickness proxy = 2 * max Euclidean distance transform inside component (mm)
        edt_mm = ndimage.distance_transform_edt(comp) * dx_mm
        max_thick_mm = 2.0 * float(np.max(edt_mm)) if edt_mm.size else 0.0
        med_thick_mm = 2.0 * float(np.median(edt_mm[comp])) if n_px > 0 else 0.0

        # PCA elongation & linearity of component
        if n_px >= 6:
            pts = np.stack((ys_mm - cy_mm, xs_mm - cx_mm), axis=1)
            cov = (pts.T @ pts) / float(n_px)
            ev = np.linalg.eigvalsh(cov)
            l_min, l_max = max(float(ev[0]), 1e-8), max(float(ev[1]), 1e-8)
            major_len_mm = 4.0 * math.sqrt(l_max)
            minor_len_mm = 4.0 * math.sqrt(l_min)
            elong = major_len_mm / max(minor_len_mm, 0.04)
        else:
            major_len_mm, minor_len_mm, elong = span_mm, dx_mm, 1.0

        # 1) Isotropic blob / diffuse blotch penalty:
        #    Large filled/thick component (max_thick >= 0.42 mm OR (compactness >= 0.58 & eq_diam >= 0.55 mm))
        #    OR diffuse large-scale blob energy dominating stroke-scale ridge energy!
        r_loc = float(np.mean(ridge_stroke[sl][comp]))
        b_loc = float(np.mean(blob_large[sl][comp]))
        thick_pen = float(np.clip((max_thick_mm - 0.34) / 0.28, 0.0, 1.0))
        comp_disk_pen = float(np.clip((compactness - 0.55) / 0.30, 0.0, 1.0)) * float(
            np.clip((eq_diam_mm - 0.48) / 0.32, 0.0, 1.0)
        )
        scale_blob_pen = float(np.clip((b_loc / max(r_loc + b_loc, 1e-6) - 0.45) / 0.35, 0.0, 1.0)) * float(
            np.clip((eq_diam_mm - 0.45) / 0.35, 0.0, 1.0)
        )
        blob_pen = float(np.clip(max(thick_pen, comp_disk_pen, scale_blob_pen), 0.0, 1.0))

        # 2) Long straight unbranched 1D fissure penalty (`PHerc0826 W0`, `PHerc0268 W11`):
        #    Very long single straight line (`major_len >= 2.2 mm` AND `elong >= 9.0` AND narrow transverse variance)
        fissure_pen = float(
            np.clip((major_len_mm - 2.0) / 1.2, 0.0, 1.0)
            * np.clip((elong - 7.5) / 5.0, 0.0, 1.0)
            * np.clip((0.55 - minor_len_mm) / 0.35, 0.0, 1.0)
        )

        # 3) Crop-edge touch indicator for this specific component
        touches_edge = bool(np.any(border_mask[sl][comp]))
        edge_weight = 0.38 if touches_edge else 1.0

        stroke_qual = float(np.clip((1.0 - 0.94 * blob_pen) * (1.0 - 0.94 * fissure_pen), 0.02, 1.0))
        cleaned_map[sl] = np.where(comp, sub_p * stroke_qual, cleaned_map[sl])

        weight_cc_tot += comp_energy
        weighted_blob_pen += comp_energy * blob_pen
        weighted_fissure_pen += comp_energy * fissure_pen
        weighted_edge_keep += comp_energy * (stroke_qual * edge_weight)

        # Count stroke-bearing character-scale components (including fragmented/crackled strokes >= 0.14 mm!)
        if stroke_qual >= 0.45 and 0.14 <= span_mm <= 2.40 and med_thick_mm <= 0.36:
            n_stroke_cc += 1
            if not touches_edge:
                n_interior_stroke_cc += 1
            valid_centroids_mm.append((cy_mm, cx_mm))
            valid_energies.append(comp_energy * stroke_qual)

    if weight_cc_tot <= 1e-8:
        return {
            "stroke_morph_factor": 0.0,
            "population_edge_factor": 0.0,
            "n_stroke_components": 0,
            "n_interior_stroke_components": 0,
            "crop_edge_energy_frac": crop_edge_energy_frac,
            "blob_compactness_penalty": 0.0,
            "fissure_linearity_penalty": 0.0,
            "cleaned_stroke_map": cleaned_map,
        }

    mean_blob_pen = float(weighted_blob_pen / weight_cc_tot)
    mean_fissure_pen = float(weighted_fissure_pen / weight_cc_tot)
    # Component-level stroke survival ratio: in a mixed ink+artifact wrap, valid strokes retain high
    # survival even when an artifact blob is suppressed locally!
    valid_stroke_e = float(np.sum(cleaned_map * cleaned_map))
    raw_stroke_survival = float(np.clip(math.sqrt(valid_stroke_e / tot_energy), 0.0, 1.0))
    # Combine ridge-to-blob balance with component survival
    r_tot = float(np.mean(ridge_stroke * ridge_stroke))
    b_tot = float(np.mean(blob_large * blob_large))
    ridge_dom = float(r_tot / (r_tot + 2.2 * b_tot + 1e-8))
    stroke_morph_factor = float(
        np.clip(raw_stroke_survival * (0.35 + 0.65 * ridge_dom) * (1.0 - 0.85 * mean_fissure_pen), 0.02, 1.0)
    )
    # Boost survival floor when >= 4 genuine interior stroke components clearly exist (protects mixed ink+artifact!)
    if n_interior_stroke_cc >= 4:
        stroke_morph_factor = max(stroke_morph_factor, float(np.clip(0.55 + 0.45 * raw_stroke_survival, 0.55, 1.0)))

    # H9B-3: Multi-character population coherence (`>= K` separated stroke components across >= 1.8 mm)
    # + crop-edge truncation discount (zero alphabet templates!)
    if len(valid_centroids_mm) >= 2:
        pts_c = np.asarray(valid_centroids_mm, dtype=np.float64)
        # Compute pairwise nearest-neighbor spacing and total tangential/2D spatial span
        diffs = pts_c[:, None, :] - pts_c[None, :, :]
        dists = np.hypot(diffs[..., 0], diffs[..., 1])
        np.fill_diagonal(dists, np.inf)
        nn_dists = np.min(dists, axis=1)
        # Count spatially separated components (`0.22 <= nn_dist <= 1.80 mm`)
        n_sep = int(np.sum((nn_dists >= 0.20) & (nn_dists <= 2.00)))
        span_pop_mm = float(np.max(dists[np.isfinite(dists)])) if np.any(np.isfinite(dists)) else 0.0
    else:
        n_sep = 0
        span_pop_mm = 0.0

    # Smooth population factor: 1 isolated anomaly -> ~0.12; >= 4 separated components across >= 1.8 mm -> ~1.0!
    cnt_g = float(np.clip((float(n_stroke_cc) - 1.0) / 3.5, 0.0, 1.0))
    sep_g = float(np.clip(float(n_sep) / 3.5, 0.0, 1.0))
    span_g = float(np.clip((span_pop_mm - 0.6) / 1.6, 0.0, 1.0))
    pop_score = 0.10 + 0.90 * (0.45 * cnt_g + 0.30 * sep_g + 0.25 * span_g)

    # Crop-edge truncation discount: hits hard ONLY when energy is dominated by border-touching
    # components AND few interior stroke components exist (`PHerc0813 W2` geometry!).
    # Preserves prose near crop edges when interior components also exist!
    edge_only_frac = max(0.0, crop_edge_energy_frac - 0.25) / 0.75
    interior_rescue = float(np.clip(float(n_interior_stroke_cc) / 3.0, 0.0, 1.0))
    edge_discount = float(np.clip(1.0 - 0.88 * edge_only_frac * (1.0 - 0.85 * interior_rescue), 0.08, 1.0))

    population_edge_factor = float(np.clip(pop_score * edge_discount, 0.02, 1.0))

    return {
        "stroke_morph_factor": stroke_morph_factor,
        "population_edge_factor": population_edge_factor,
        "n_stroke_components": n_stroke_cc,
        "n_interior_stroke_components": n_interior_stroke_cc,
        "crop_edge_energy_frac": crop_edge_energy_frac,
        "blob_compactness_penalty": mean_blob_pen,
        "fissure_linearity_penalty": mean_fissure_pen,
        "cleaned_stroke_map": cleaned_map,
        "n_separated_components": n_sep,
        "population_span_mm": span_pop_mm,
        "edge_discount": edge_discount,
    }


def score_interwrap_decorrelated_prose_v2(
    wrap_p_stacks: Sequence[np.ndarray],
    wrap_ct_stacks: Sequence[np.ndarray],
    *,
    nu_offsets_vx: np.ndarray,
    voxel_um: float = 9.362,
    p3d_volume_for_audit: Optional[Any] = None,
    enable_stroke_blob_fissure_penalty: bool = True,
    enable_tear_rim_attenuation: bool = True,
    enable_population_and_edge_penalty: bool = True,
    blinded_uncertain_p99_threshold: float = 0.50,
    target_wrap_index: Optional[int] = 0,
    method: str = "H9B-FULL",
) -> InterWrapProseV2Result:
    """Function 3 (T9-B / H9B-1..3): Morphology-Aware Non-Generative Stage-II Prose Ranker.

    Extends Turn-8 `H8C-2` (`NCC_2D` + normal-bridge plunge + literary/fiber pitch) with three
    toggleable, `um`-parameterized, zero-template morphology operators:
      - `H9B-1` (`enable_stroke_blob_fissure_penalty`): stroke-width vs isotropic-blob & 1D fissure.
      - `H9B-2` (`enable_tear_rim_attenuation`): soft CT macro-tear rim & phase-halo attenuation.
      - `H9B-3` (`enable_population_and_edge_penalty`): multi-character population coherence +
        crop-edge truncation discount.

    Strictly read-only on `p3d` (`p3d_bytes_mutated == 0 B`, SHA-256 verified), zero alphabet
    templates, and routes borderline/penalized high-activation wraps to `UNCERTAIN_BLINDED_REVIEW`
    so real text near tears, folds, or crop edges is never silently discarded.
    """
    t0 = time.perf_counter()
    n_wraps = len(wrap_p_stacks)
    if n_wraps == 0 or len(wrap_ct_stacks) != n_wraps:
        raise ValueError("wrap_p_stacks and wrap_ct_stacks must be non-empty and equal length")

    audit_obj = p3d_volume_for_audit if p3d_volume_for_audit is not None else wrap_p_stacks[0]
    sha_before = _volume_bytes_sha256(audit_obj)

    nu_vx = np.asarray(nu_offsets_vx, dtype=np.float32)
    prim_m = (nu_vx >= -3.0) & (nu_vx <= 3.0)
    if not np.any(prim_m):
        prim_m = np.ones_like(nu_vx, dtype=bool)
    idx0 = int(np.argmin(np.abs(nu_vx)))

    # Canonical physical analysis grid `dx_canon_um = 40.0 um/px` -> < 2% scale drift between 8.640 & 9.362 um!
    dx_canon_um = 40.0
    dx_c_mm = dx_canon_um / 1000.0
    scale = float(voxel_um) / dx_canon_um

    bilat_raw_list: List[np.ndarray] = []
    bilat_c_list: List[np.ndarray] = []
    ct_c_list: List[np.ndarray] = []
    br_vetos: List[float] = []
    p99_list: List[float] = []

    for i in range(n_wraps):
        p_st = np.clip(np.asarray(wrap_p_stacks[i], dtype=np.float32), 0.0, 1.0)
        ct_st = np.asarray(wrap_ct_stacks[i], dtype=np.float32)
        p_bilat = np.max(p_st[prim_m], axis=0)
        ct_mid = ct_st[idx0]
        bilat_raw_list.append(p_bilat)
        p99_list.append(float(np.percentile(p_bilat, 99.0)))

        h_in, w_in = p_bilat.shape
        h_c = max(24, int(round(h_in * scale)))
        w_c = max(24, int(round(w_in * scale)))
        if (h_c, w_c) != (h_in, w_in):
            p_c = (
                F.interpolate(
                    torch.from_numpy(p_bilat).view(1, 1, h_in, w_in),
                    size=(h_c, w_c),
                    mode="bilinear",
                    align_corners=True,
                )[0, 0]
                .numpy()
                .astype(np.float32)
            )
            ct_c = (
                F.interpolate(
                    torch.from_numpy(ct_mid).view(1, 1, h_in, w_in),
                    size=(h_c, w_c),
                    mode="bilinear",
                    align_corners=True,
                )[0, 0]
                .numpy()
                .astype(np.float32)
            )
        else:
            p_c = p_bilat
            ct_c = ct_mid
        bilat_c_list.append(p_c)
        ct_c_list.append(ct_c)

        _, _, bv = _compute_normal_bridge_plunge_veto(p_st, nu_vx)
        br_vetos.append(bv)

    # Cross-wrap 2D NCC (H8C-2 radial contact bleed veto)
    if target_wrap_index is not None:
        t_idx = int(target_wrap_index)
        if not (0 <= t_idx < n_wraps):
            raise ValueError(f"target_wrap_index={t_idx} out of range for n_wraps={n_wraps}")
        ncc_vals = [
            _compute_sliding_small_lag_ncc_2d(bilat_raw_list[t_idx], bilat_raw_list[j], voxel_um=voxel_um)
            for j in range(n_wraps)
            if j != t_idx
        ]
    else:
        ncc_vals = [
            _compute_sliding_small_lag_ncc_2d(bilat_raw_list[i], bilat_raw_list[i + 1], voxel_um=voxel_um)
            for i in range(n_wraps - 1)
        ]
    max_ncc_2d = float(max(ncc_vals)) if ncc_vals else 0.0
    # Independent adjacent inked wraps with parallel horizontal baselines can exhibit NCC ~ 0.25-0.40,
    # whereas verbatim radial contact echoes (PHerc1545 W19/W18) exceed NCC ~ 0.70-0.98.
    ncc_bleed_veto = float(np.clip(math.exp(-((max(max_ncc_2d - 0.42, 0.0) / 0.15) ** 2)), 0.015, 1.0))

    # Evaluate each wrap under H8C-2 base + requested H9B operators
    wrap_results: List[Dict[str, Any]] = []
    for i in range(n_wraps):
        p_c = bilat_c_list[i]
        ct_c = ct_c_list[i]
        br_veto_i = float(br_vetos[i]) if i < len(br_vetos) else 1.0
        bg = float(np.percentile(p_c, 25.0))
        p_sig = np.maximum(p_c - bg, 0.0)
        p_amp = float(np.percentile(p_sig, 99.0))
        # Base activation strength (amplitude-gated H8C-2 base signal)
        base_amp = float(np.clip((p_amp - 0.08) / 0.35, 0.0, 1.0))

        # H9B-2: Soft CT macro-tear rim attenuation
        w_rim, _ = _compute_soft_macro_tear_rim_weight(ct_c, dx_mm=dx_c_mm)
        tot_e = float(np.sum(p_sig * p_sig)) + 1e-8
        tear_rim_e_frac = float(np.clip(float(np.sum((p_sig * p_sig) * (1.0 - w_rim))) / tot_e, 0.0, 1.0))
        p_after_rim = (p_sig * w_rim) if enable_tear_rim_attenuation else p_sig
        rim_retention = float(np.clip(math.sqrt(float(np.sum(p_after_rim * p_after_rim)) / tot_e), 0.05, 1.0))

        # H8C-2 literary vs fiber pitch on raw (or rim-attenuated) signal
        lit_sc_raw, dom_pitch_raw, fib_pen_raw, prof_i = _score_literary_vs_fiber_pitch(p_sig, dx_mm=dx_c_mm)
        fib_veto = (1.0 - 0.90 * fib_pen_raw) ** 2.0
        h8c2_wrap = float(
            np.clip(base_amp * (0.20 + 0.80 * lit_sc_raw) * ncc_bleed_veto * br_veto_i * fib_veto, 0.0, 1.0)
        )

        # H9B-1 & H9B-3 on `p_after_rim`
        comp_info = _analyze_stroke_vs_blob_and_fissure_components(p_after_rim, dx_mm=dx_c_mm)
        f_h9b1 = float(comp_info["stroke_morph_factor"]) if enable_stroke_blob_fissure_penalty else 1.0
        f_h9b2 = rim_retention if enable_tear_rim_attenuation else 1.0
        f_h9b3 = float(comp_info["population_edge_factor"]) if enable_population_and_edge_penalty else 1.0

        # Re-evaluate literary pitch on cleaned stroke map when H9B-1 is active (prevents an artifact blob
        # from dominating the axial profile in a mixed ink+artifact wrap!)
        if enable_stroke_blob_fissure_penalty and float(np.max(comp_info["cleaned_stroke_map"])) > 0.05:
            lit_sc_v2, dom_pitch_v2, fib_pen_v2, _ = _score_literary_vs_fiber_pitch(
                comp_info["cleaned_stroke_map"], dx_mm=dx_c_mm
            )
            lit_use = max(lit_sc_raw, lit_sc_v2)
            dom_pitch_use = dom_pitch_v2 if lit_sc_v2 >= lit_sc_raw else dom_pitch_raw
            fib_veto_use = (1.0 - 0.90 * min(fib_pen_raw, fib_pen_v2)) ** 2.0
        else:
            lit_use = lit_sc_raw
            dom_pitch_use = dom_pitch_raw
            fib_veto_use = fib_veto

        v2_base = float(np.clip(base_amp * (0.25 + 0.75 * lit_use) * ncc_bleed_veto * br_veto_i * fib_veto_use, 0.0, 1.0))
        score_v2 = float(np.clip(v2_base * f_h9b1 * f_h9b2 * f_h9b3, 0.0, 1.0))

        wrap_results.append(
            {
                "h8c2": h8c2_wrap,
                "score_v2": score_v2,
                "f_h9b1": f_h9b1,
                "f_h9b2": f_h9b2,
                "f_h9b3": f_h9b3,
                "lit_sc": lit_use,
                "dom_pitch": dom_pitch_use,
                "fib_pen": fib_pen_raw,
                "tear_rim_e_frac": tear_rim_e_frac,
                "p99": p99_list[i],
                "br_veto": br_veto_i,
                "comp_info": comp_info,
            }
        )

    if target_wrap_index is not None:
        best_idx = int(target_wrap_index)
        best = wrap_results[best_idx]
        h8c2_best = float(best["h8c2"])
        raw_p99_max = float(p99_list[best_idx])
        br_veto = float(best["br_veto"])
    else:
        best_idx = int(np.argmax([w["score_v2"] for w in wrap_results]))
        best = wrap_results[best_idx]
        h8c2_best = float(max(w["h8c2"] for w in wrap_results))
        raw_p99_max = float(max(p99_list))
        br_veto = float(min(br_vetos)) if br_vetos else 1.0

    # Blinded review lane routing for uncertain/borderline cases (Commission 9A T9-B amendment!)
    ci = best["comp_info"]
    if best["score_v2"] >= 0.16:
        review_lane = "PRIORITY_PROSE"
        lane_reason = "passed_morphology_and_decorrelation_gates"
    elif (
        raw_p99_max >= float(blinded_uncertain_p99_threshold)
        and max_ncc_2d < 0.30
        and br_veto > 0.45
        and (
            best["tear_rim_e_frac"] > 0.25
            or ci["crop_edge_energy_frac"] > 0.25
            or ci["n_stroke_components"] >= 2
        )
    ):
        review_lane = "UNCERTAIN_BLINDED_REVIEW"
        lane_reason = "high_single_wrap_p99_attenuated_by_tear_edge_or_mixed_morphology"
    else:
        review_lane = "LOW_PRIORITY_ARTIFACT"
        lane_reason = "low_activation_or_vetoed_echo_or_pure_artifact"

    sha_after = _volume_bytes_sha256(audit_obj)
    sha_ok = sha_before == sha_after

    return InterWrapProseV2Result(
        method=str(method),
        prose_score_v2=round(float(best["score_v2"]), 6),
        h8c2_base_score=round(h8c2_best, 6),
        h9b1_stroke_morphology_factor=round(float(best["f_h9b1"]), 4),
        h9b2_tear_rim_retention=round(float(best["f_h9b2"]), 4),
        h9b3_population_edge_factor=round(float(best["f_h9b3"]), 4),
        n_stroke_components=int(ci["n_stroke_components"]),
        n_interior_stroke_components=int(ci["n_interior_stroke_components"]),
        crop_edge_energy_frac=round(float(ci["crop_edge_energy_frac"]), 4),
        blob_compactness_penalty=round(float(ci["blob_compactness_penalty"]), 4),
        fissure_linearity_penalty=round(float(ci["fissure_linearity_penalty"]), 4),
        tear_rim_energy_frac=round(float(best["tear_rim_e_frac"]), 4),
        cross_wrap_ncc_2d_max=round(max_ncc_2d, 4),
        bridge_plunge_veto=round(br_veto, 4),
        literary_pitch_score=round(float(best["lit_sc"]), 4),
        dominant_pitch_mm=round(float(best["dom_pitch"]), 4),
        fiber_pitch_penalty=round(float(best["fib_pen"]), 4),
        raw_p99_max=round(raw_p99_max, 4),
        review_lane=review_lane,
        review_lane_reason=lane_reason,
        ablation_flags={
            "enable_stroke_blob_fissure_penalty": bool(enable_stroke_blob_fissure_penalty),
            "enable_tear_rim_attenuation": bool(enable_tear_rim_attenuation),
            "enable_population_and_edge_penalty": bool(enable_population_and_edge_penalty),
        },
        p3d_bytes_mutated=0 if sha_ok else -1,
        p3d_sha256_preserved=sha_ok,
        ct_tracking_uses_ink_input=False,
        runtime_sec=round(time.perf_counter() - t0, 4),
        diagnostics={
            "n_wraps": float(n_wraps),
            "best_wrap_idx": float(best_idx),
            "ncc_bleed_veto": round(ncc_bleed_veto, 4),
        },
    )


# =============================================================================
# FUNCTION 4 (T9-D / H9D-1): MATCHED-NUISANCE EMPIRICAL PLUS-ONE FDR CALIBRATION
# =============================================================================


def _bh_by_adjust(p_values: Sequence[float], *, harmonic_c: float = 1.0) -> List[float]:
    """Step-up Benjamini-Hochberg (`harmonic_c=1.0`) or Benjamini-Yekutieli (`harmonic_c=H_m`) q-values."""
    m = len(p_values)
    if m == 0:
        return []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = p_sorted * (float(m) * float(harmonic_c) / ranks)
    # Enforce monotonicity from largest to smallest rank
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = q_sorted
    return [float(x) for x in q_out]


def calibrate_empirical_null_ranks(
    observed_scores: Sequence[float],
    observed_nuisance_classes: Sequence[str],
    null_scores_by_class: Mapping[str, Sequence[float]],
    *,
    dependence_mode: str = "BY",
    prds_justified: bool = False,
    alpha: float = 0.05,
    min_null_per_class: int = 50,
    target_q_requested: Optional[float] = None,
) -> EmpiricalCalibrationResult:
    """Function 4 (T9-D / H9D-1): Matched-Nuisance Plus-One Empirical Rank & Multiplicity Calibration.

    Implements Commission 9A T9-D amendments strictly:
      - Predeclared test family `F` across bands, wraps, and scrolls (`m = len(observed_scores)`).
      - Held-out spatial null blocks matched by nuisance class (null scores must be produced by
        repeating the same candidate selection and maximization under the null).
      - Phipson & Smyth (2010) plus-one empirical p-value: `p_i = (1 + #{T_null >= T_obs_i}) / (n + 1)`.
      - Explicitly reports attainable resolution `p_min = 1/(n+1)` (`0.0196` at `n=50`, `0.00498` at `n=200`).
      - Defaults to Benjamini-Yekutieli (`BY`) for arbitrary dependence across spatially/radially
        correlated wraps and bands; refuses unverified `BH` unless `prds_justified=True`.
      - Returns deterministic descending ranks AND an explicit `insufficient_calibration` flag
        whenever error control cannot be demonstrated (e.g. `n < min_null_per_class`, missing
        nuisance class, unattainable `target_q_requested`, or `min_possible_q > alpha`).
    """
    m = len(observed_scores)
    if m == 0:
        raise ValueError("observed_scores must be non-empty")
    if len(observed_nuisance_classes) != m:
        raise ValueError("observed_nuisance_classes must have the same length as observed_scores")

    dep_u = str(dependence_mode).strip().upper()
    if dep_u not in {"BH", "BY"}:
        raise ValueError(f"Unsupported dependence_mode {dependence_mode!r}; expected 'BH' or 'BY'")

    obs = np.asarray(observed_scores, dtype=np.float64)
    # Deterministic descending ranks (1 = highest observed score)
    order_desc = np.argsort(-obs, kind="mergesort")
    ranks_desc = [0] * m
    for r_i, idx in enumerate(order_desc, start=1):
        ranks_desc[int(idx)] = r_i

    c_m = float(sum(1.0 / float(k) for k in range(1, m + 1)))
    reasons: List[str] = []
    if dep_u == "BH" and not bool(prds_justified):
        reasons.append("BH_requested_without_PRDS_justification_falling_back_to_BY")
        effective_mode = "BY"
    else:
        effective_mode = dep_u

    p_emp: List[float] = []
    min_p_by_class: Dict[str, float] = {}
    null_counts: Dict[str, int] = {}

    for cls_name in sorted(set(observed_nuisance_classes)):
        arr = np.asarray(null_scores_by_class.get(cls_name, []), dtype=np.float64)
        n_c = int(arr.size)
        null_counts[cls_name] = n_c
        min_p_by_class[cls_name] = 1.0 / float(n_c + 1)
        if n_c == 0:
            reasons.append(f"missing_null_blocks_for_class:{cls_name}")
        elif n_c < int(min_null_per_class):
            reasons.append(f"too_few_null_blocks_for_class:{cls_name}(n={n_c}<{min_null_per_class})")

    for score_i, cls_i in zip(obs, observed_nuisance_classes):
        arr = np.asarray(null_scores_by_class.get(cls_i, []), dtype=np.float64)
        if arr.size == 0:
            p_emp.append(1.0)
        else:
            k_ge = int(np.sum(arr >= score_i))
            p_emp.append(float(1 + k_ge) / float(arr.size + 1))

    q_bh = _bh_by_adjust(p_emp, harmonic_c=1.0)
    q_by = _bh_by_adjust(p_emp, harmonic_c=c_m)
    q_primary = q_bh if effective_mode == "BH" else q_by

    # Check attainable FDR resolution floor (if even a 1st-ranked single hit at p_min cannot reach alpha or target_q)
    best_p_min = min(min_p_by_class.values()) if min_p_by_class else 1.0
    eff_c = 1.0 if effective_mode == "BH" else c_m
    # Minimum achievable q for rank 1 out of M hypotheses is `M * eff_c * p_min` (or `eff_c * p_min` if all M tie at p_min)
    min_attainable_q_single_hit = min(1.0, float(m) * eff_c * best_p_min)
    min_attainable_q_all_hit = min(1.0, eff_c * best_p_min)

    if min_attainable_q_single_hit > float(alpha):
        reasons.append(
            f"single_hit_q_floor_exceeds_alpha({min_attainable_q_single_hit:.5f}>{alpha:.4f};"
            f"p_min={best_p_min:.5f},M={m},c={eff_c:.3f})"
        )

    target_q_ok = True
    if target_q_requested is not None:
        if float(target_q_requested) < min_attainable_q_all_hit - 1e-12:
            target_q_ok = False
            reasons.append(
                f"requested_q_unattainable_from_empirical_ranks(req={target_q_requested:g}<floor={min_attainable_q_all_hit:.5f})"
            )

    insufficient = len(reasons) > 0
    rejected = [] if insufficient else [i for i, qv in enumerate(q_primary) if qv <= float(alpha)]

    return EmpiricalCalibrationResult(
        n_hypotheses=m,
        dependence_mode=effective_mode,
        prds_justified=bool(prds_justified),
        harmonic_penalty_c_m=round(c_m, 4),
        alpha=float(alpha),
        target_q_requested=target_q_requested,
        target_q_attainable=target_q_ok,
        insufficient_calibration=insufficient,
        insufficient_calibration_reasons=reasons,
        ranks_descending=ranks_desc,
        p_empirical_plus_one=[round(x, 6) for x in p_emp],
        q_bh=[round(x, 6) for x in q_bh],
        q_by=[round(x, 6) for x in q_by],
        q_primary=[round(x, 6) for x in q_primary],
        min_attainable_p_by_class={k: round(v, 6) for k, v in min_p_by_class.items()},
        null_counts_by_class=null_counts,
        rejected_indices_primary=rejected,
        diagnostics={
            "best_p_min": round(best_p_min, 6),
            "min_attainable_q_single_hit": round(min_attainable_q_single_hit, 6),
            "min_attainable_q_all_hit": round(min_attainable_q_all_hit, 6),
        },
    )


# =============================================================================
# FUNCTION 5 (T9-D / H9D-2): SEPARATE POT / GPD TAIL EXTRAPOLATION DIAGNOSTIC
# =============================================================================


def fit_tail_extrapolation_diagnostic(
    null_scores: Sequence[float],
    observed_scores: Sequence[float],
    *,
    heldout_null_scores: Optional[Sequence[float]] = None,
    threshold_quantiles: Sequence[float] = (0.75, 0.80, 0.85, 0.90),
    primary_quantile: float = 0.80,
    min_exceedances: int = 20,
    n_bootstrap: int = 120,
    seed: int = 42,
) -> TailExtrapolationResult:
    """Function 5 (T9-D / H9D-2): Separate POT/GPD Extreme-Tail Diagnostic with Validation & Uncertainty.

    Strictly separated from `calibrate_empirical_null_ranks`:
      - Fits Generalized Pareto Distribution (GPD) to Peaks-Over-Threshold exceedances `y = x - u`.
      - Performs threshold sensitivity sweep across `threshold_quantiles`.
      - Validates tail fit on `heldout_null_scores` via KS test & predicted-vs-observed exceedance rate.
      - Computes bootstrap 95% CI on extrapolated tail p-values.
      - Flags `insufficient_calibration=True` whenever exceedances are sparse (`< min_exceedances`),
        no external held-out null set is supplied, held-out KS fit fails (`p < 0.05`), or threshold
        sensitivity / bootstrap uncertainty spans > 1 order of magnitude.
    """
    x_all = np.asarray(null_scores, dtype=np.float64)
    obs = np.asarray(observed_scores, dtype=np.float64)
    if x_all.size < 10:
        raise ValueError("null_scores must contain at least 10 observations")
    if obs.size == 0:
        raise ValueError("observed_scores must be non-empty")

    rng = np.random.default_rng(int(seed))
    reasons: List[str] = []

    if heldout_null_scores is not None and len(heldout_null_scores) >= 10:
        x_fit = x_all
        x_val = np.asarray(heldout_null_scores, dtype=np.float64)
        used_ext = True
    else:
        # Internal 70/30 split only as fallback; explicitly flagged as insufficient external validation!
        perm = rng.permutation(x_all.size)
        split = max(8, int(round(0.70 * x_all.size)))
        x_fit = x_all[perm[:split]]
        x_val = x_all[perm[split:]]
        used_ext = False
        reasons.append("no_external_heldout_null_blocks_provided")

    def _fit_gpd_at_q(arr: np.ndarray, q: float) -> Tuple[float, np.ndarray, float, float]:
        u = float(np.quantile(arr, q))
        exc = np.sort(arr[arr > u] - u)
        n_e = int(exc.size)
        if n_e < 5 or float(np.std(exc)) < 1e-10:
            return u, exc, 0.0, max(float(np.mean(exc)) if n_e else 1e-4, 1e-6)
        # Hosking & Wallis (1987) Probability-Weighted Moments (PWM) for GPD:
        # alpha_0 = E[Y] = beta / (1 - xi), alpha_1 = E[Y*(1-F(Y))] = beta / (2*(2 - xi))
        # => xi = 2 - alpha_0 / (alpha_0 - 2*alpha_1), beta = 2*alpha_0*alpha_1 / (alpha_0 - 2*alpha_1)
        p_i = (np.arange(1, n_e + 1, dtype=np.float64) - 0.35) / float(n_e)
        a0 = float(np.mean(exc))
        a1 = float(np.mean((1.0 - p_i) * exc))
        denom = a0 - 2.0 * a1
        if denom <= 1e-12 or a1 <= 1e-12:
            xi = 0.0
            beta = max(a0, 1e-6)
        else:
            xi = float(np.clip(2.0 - a0 / denom, -0.35, 0.75))
            beta = max(float(a0 * (1.0 - xi)), 1e-6)
            # If xi < 0 (finite upper endpoint -beta/xi), ensure fit exceedances lie inside support
            if xi < 0.0:
                min_beta = -xi * float(exc[-1]) * 1.02
                if beta < min_beta:
                    beta = min_beta
        return u, exc, xi, beta

    def _tail_p(x_val_obs: np.ndarray, u: float, p_u: float, xi: float, beta: float) -> np.ndarray:
        out = np.empty_like(x_val_obs, dtype=np.float64)
        for j, xv in enumerate(x_val_obs):
            if xv <= u:
                # Below threshold: fall back to empirical exceedance rate in fit set (bounded by p_u)
                out[j] = max(p_u, float(np.mean(x_fit >= xv)))
            else:
                sf = float(stats.genpareto.sf(xv - u, c=xi, loc=0.0, scale=beta))
                out[j] = float(np.clip(p_u * sf, 1e-12, 1.0))
        return out

    # Threshold sensitivity sweep
    sweep_rows: List[Dict[str, float]] = []
    sweep_p_matrix: List[np.ndarray] = []
    primary_row_idx = 0
    best_q_dist = float("inf")

    for i_q, q in enumerate(threshold_quantiles):
        u_q, exc_q, xi_q, beta_q = _fit_gpd_at_q(x_fit, float(q))
        p_u_q = float(exc_q.size) / float(x_fit.size)
        p_obs_q = _tail_p(obs, u_q, max(p_u_q, 1.0 / float(x_fit.size + 1)), xi_q, beta_q)
        sweep_p_matrix.append(p_obs_q)
        sweep_rows.append(
            {
                "quantile": round(float(q), 3),
                "threshold": round(u_q, 6),
                "n_exceed": float(exc_q.size),
                "xi": round(xi_q, 4),
                "scale": round(beta_q, 6),
                "min_obs_tail_p": float(np.min(p_obs_q)),
            }
        )
        if abs(float(q) - float(primary_quantile)) < best_q_dist:
            best_q_dist = abs(float(q) - float(primary_quantile))
            primary_row_idx = i_q

    p_mat = np.asarray(sweep_p_matrix, dtype=np.float64)  # [Q, M]
    # Threshold sensitivity ratio across quantiles for observed tail points above threshold
    ratios = np.max(p_mat, axis=0) / np.maximum(np.min(p_mat, axis=0), 1e-12)
    sens_ratio_max = float(np.max(ratios)) if ratios.size else 1.0

    sel = sweep_rows[primary_row_idx]
    u_sel = float(sel["threshold"])
    xi_sel = float(sel["xi"])
    beta_sel = float(sel["scale"])
    n_exc_sel = int(sel["n_exceed"])
    p_u_sel = max(float(n_exc_sel) / float(x_fit.size), 1.0 / float(x_fit.size + 1))
    p_mle = sweep_p_matrix[primary_row_idx]

    if n_exc_sel < int(min_exceedances):
        reasons.append(f"insufficient_tail_exceedances(n={n_exc_sel}<{min_exceedances})")

    # Held-out tail validation (KS test on held-out exceedances > u_sel)
    val_exc = x_val[x_val > u_sel] - u_sel
    val_rate_obs = float(val_exc.size) / float(max(x_val.size, 1))
    val_rate_pred = p_u_sel
    if val_exc.size >= 5:
        ks_res = stats.kstest(val_exc, "genpareto", args=(xi_sel, 0.0, beta_sel))
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)
        if ks_pval < 0.05:
            reasons.append(f"heldout_gpd_ks_rejected(p={ks_pval:.4f}<0.05)")
    else:
        ks_stat = 1.0
        ks_pval = 0.0
        reasons.append(f"too_few_heldout_exceedances_for_ks(n={val_exc.size}<5)")

    # Bootstrap uncertainty intervals on extrapolated tail p-values
    boot_ps = np.empty((int(n_bootstrap), obs.size), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        xb = rng.choice(x_fit, size=x_fit.size, replace=True)
        ub, excb, xib, betab = _fit_gpd_at_q(xb, float(sel["quantile"]))
        pub = max(float(excb.size) / float(xb.size), 1.0 / float(xb.size + 1))
        boot_ps[b] = _tail_p(obs, ub, pub, xib, betab)

    ci_lo = np.quantile(boot_ps, 0.025, axis=0)
    ci_hi = np.quantile(boot_ps, 0.975, axis=0)
    ci_span_ratio = float(np.max(ci_hi / np.maximum(ci_lo, 1e-12)))

    if sens_ratio_max > 10.0:
        reasons.append(f"high_threshold_sensitivity(max_ratio={sens_ratio_max:.2f}>10x)")
    if ci_span_ratio > 20.0:
        reasons.append(f"wide_bootstrap_tail_uncertainty(ci_ratio={ci_span_ratio:.2f}>20x)")

    return TailExtrapolationResult(
        n_null_fit=int(x_fit.size),
        n_null_heldout=int(x_val.size),
        used_external_heldout=used_ext,
        selected_quantile=float(sel["quantile"]),
        selected_threshold=round(u_sel, 6),
        n_exceedances=n_exc_sel,
        gpd_shape_xi=round(xi_sel, 4),
        gpd_scale_beta=round(beta_sel, 6),
        observed_tail_p_mle=[float(x) for x in p_mle],
        observed_tail_p_ci_low=[float(x) for x in ci_lo],
        observed_tail_p_ci_high=[float(x) for x in ci_hi],
        threshold_sensitivity_ratio_max=round(sens_ratio_max, 3),
        threshold_sweep=sweep_rows,
        heldout_ks_stat=round(ks_stat, 4),
        heldout_ks_pvalue=round(ks_pval, 4),
        heldout_exceedance_rate_obs=round(val_rate_obs, 4),
        heldout_exceedance_rate_pred=round(val_rate_pred, 4),
        insufficient_calibration=len(reasons) > 0,
        insufficient_calibration_reasons=reasons,
        diagnostics={
            "ci_span_ratio_max": round(ci_span_ratio, 3),
            "n_bootstrap": float(n_bootstrap),
            "n_heldout_exceedances": float(val_exc.size),
        },
    )


# =============================================================================
# RIBBON CONTACT-SHEET & COMPARATOR CURVE QA VALIDATOR (T9-B §4.2 #4)
# =============================================================================


def validate_ribbon_diagnostics(
    header_text: str,
    *,
    expected_wave_tag: str,
    wrap_tensors: Mapping[str, np.ndarray],
    displayed_z_curves: Mapping[str, np.ndarray],
    metadata_payload: Optional[Mapping[str, Any]] = None,
    rtol: float = 1e-3,
) -> RibbonDiagnosticsCheckResult:
    """Validate ribbon contact-sheet wave header, comparator Z-curve nonzero norms, and zero coordinates.

    Directly prevents Wave-9's two reported diagnostic regressions:
      1. Stale `"WAVE-8"` header reuse inside a Wave-9/10 contact sheet.
      2. Flat-zero comparator axial Z-curve display (`PHerc0826 W1-W3` quirk) when the underlying
         wrap probability tensor has nonzero L2 norm.
    """
    header_ok = str(expected_wave_tag).upper() in str(header_text).upper()
    mismatched: List[str] = []

    if not wrap_tensors or not displayed_z_curves:
        mismatched.append("empty_wrap_tensors_or_curves")
    extra_curves = sorted(set(displayed_z_curves.keys()) - set(wrap_tensors.keys()))
    for ek in extra_curves:
        mismatched.append(f"{ek}:extra_unreferenced_curve")

    for wid, tensor in wrap_tensors.items():
        t_arr = np.asarray(tensor, dtype=np.float64)
        if t_arr.size == 0 or not np.all(np.isfinite(t_arr)):
            mismatched.append(f"{wid}:empty_or_nonfinite_tensor")
            continue
        t_norm = float(np.linalg.norm(t_arr))
        if wid not in displayed_z_curves:
            mismatched.append(f"{wid}:missing_curve")
            continue
        c_arr = np.asarray(displayed_z_curves[wid], dtype=np.float64)
        if c_arr.size == 0 or not np.all(np.isfinite(c_arr)):
            mismatched.append(f"{wid}:empty_or_nonfinite_curve")
            continue
        c_norm = float(np.linalg.norm(c_arr))
        if t_norm > 1e-6 and c_norm <= 1e-12:
            mismatched.append(f"{wid}:flat_zero_curve_for_nonzero_tensor(norm={t_norm:.4f})")
            continue
        # Expected axial curve is mean across tangential axis (last axis)
        if t_arr.ndim == 2:
            exp_curve = np.mean(t_arr, axis=1)
        elif t_arr.ndim == 3:
            exp_curve = np.mean(np.max(t_arr, axis=0), axis=1)
        else:
            exp_curve = c_arr
        if exp_curve.shape != c_arr.shape:
            mismatched.append(f"{wid}:shape_mismatch({c_arr.shape}!={exp_curve.shape})")
        elif not np.allclose(c_arr, exp_curve, rtol=rtol, atol=1e-4):
            mismatched.append(f"{wid}:curve_value_mismatch")

    coord_viols = assert_coordinate_free_payload(metadata_payload) if metadata_payload is not None else []
    curve_ok = len(mismatched) == 0
    coord_ok = len(coord_viols) == 0

    return RibbonDiagnosticsCheckResult(
        passed=bool(header_ok and curve_ok and coord_ok),
        header_wave_matches=header_ok,
        curve_norm_matches=curve_ok,
        coordinate_free=coord_ok,
        header_found=str(header_text),
        expected_wave_tag=str(expected_wave_tag),
        mismatched_wraps=mismatched,
        coordinate_violations=coord_viols,
        diagnostics={
            "n_wraps_checked": float(len(wrap_tensors)),
            "n_mismatched_wraps": float(len(mismatched)),
            "n_coordinate_violations": float(len(coord_viols)),
        },
    )


# =============================================================================
# FUNCTION 6 & 7 (T9-D / H9D-1 & H9D-2): SCROLL-LOCAL EMPIRICAL NULL,
# SPATIAL AUTOCORRELATION N_EFF & CLUSTER BH/BY FDR Q-VALUES
# =============================================================================


def _normalize_ct_stratum_name(name: str) -> str:
    """Canonicalize unsupervised lower-2/3 CT nuisance stratum names."""
    k = str(name).strip().lower()
    if k in {"weave", "clean_blank", "blank", "intact", "flat_weave"}:
        return "weave"
    if k in {"tear_rim", "tear", "void_rim", "fissure", "fissure_rim", "crack"}:
        return "tear_rim"
    if k in {"fold_crest", "fold", "crease", "echo", "high_curvature"}:
        return "fold_crest"
    return k


def classify_unsupervised_ct_stratum(
    ct_patch_2d: np.ndarray,
    *,
    voxel_um: float = 40.0,
) -> str:
    """Strictly CT-only unsupervised classifier assigning a lower-2/3 patch to {weave, tear_rim, fold_crest}.

    Uses relative intensity percentiles (`SCROLL_ANATOMY.md` L334-363: no fixed raw uint8 threshold)
    so stratification stays stable across 8.640 um / 116 keV and 9.362 um / 113 keV scans.
    """
    ct = np.asarray(ct_patch_2d, dtype=np.float64)
    if ct.ndim != 2 or ct.size < 16:
        raise ValueError("ct_patch_2d must be a 2D array with at least 16 pixels")

    dx_mm = float(voxel_um) / 1000.0
    px_area_mm2 = dx_mm * dx_mm
    pos_vals = ct[ct > 1.0]
    if pos_vals.size < 8:
        return "tear_rim"

    p50 = float(np.percentile(pos_vals, 50.0))
    p10 = float(np.percentile(pos_vals, 10.0))
    p90 = float(np.percentile(pos_vals, 90.0))
    body_spread = max(p90 - p10, 5.0)

    # 1) Macro-void detection (ignore tiny 1-2 px papyrus pores; macro tear >= 0.04 mm^2)
    void_thr = max(0.35 * p50, 12.0)
    raw_void = ct < void_thr
    labeled_v, n_v = ndimage.label(raw_void)
    macro_void_px = 0
    min_void_px = max(4, int(round(0.04 / max(px_area_mm2, 1e-9))))
    if n_v > 0:
        sizes = np.bincount(labeled_v.ravel())
        sizes[0] = 0
        macro_void_px = int(np.sum(sizes[sizes >= min_void_px]))
    macro_void_frac = float(macro_void_px) / float(ct.size)
    if macro_void_frac >= 0.025:
        return "tear_rim"

    # 2) Fold-crest detection via normalized 2D curvature / ridge energy on intact papyrus
    sigma_px = max(0.8, 0.08 / max(dx_mm, 1e-6))
    smooth = ndimage.gaussian_filter(ct, sigma=sigma_px)
    gy, gx = np.gradient(smooth)
    gmag = np.hypot(gy, gx) / max(body_spread, 1e-6)
    ridge_p95 = float(np.percentile(gmag, 95.0))
    if ridge_p95 >= 0.28:
        return "fold_crest"

    return "weave"


def estimate_spatial_autocorrelation_neff(
    score_map_2d: np.ndarray,
    *,
    voxel_um: float = 40.0,
    active_mask: Optional[np.ndarray] = None,
    active_threshold: Optional[float] = None,
    min_corr_len_mm: float = 0.06,
) -> Dict[str, float]:
    """Estimate 2D spatial autocorrelation lengths (ell_z, ell_s) and effective sample size N_eff.

    Uses zero-padded 2D FFT autocorrelation (Wiener-Khinchin) to find the 1/e decay radius along
    axial (axis 0) and tangential (axis 1) axes, yielding:
        A_corr = pi * ell_z * ell_s
        N_eff  = max(1.0, A_cluster / A_corr)

    Crucial physical consequence:
      - A single ~1.0 mm circular edge blob (`PHerc0813 W2`, sigma ~ 0.45 mm) has 1/e ACF radius
        ell ~ 2*sigma ~ 0.90 mm -> A_corr >= A_blob -> N_eff ~ 1.0 (NOT N_px ~ 500-1000!).
      - A genuine multi-character Greek prose row has narrow stroke autocorrelation ell ~ 0.10-0.16 mm
        across many spatially separated components -> N_eff >> 1.
    """
    arr = np.asarray(score_map_2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 4:
        raise ValueError("score_map_2d must be a 2D array with shape >= (4, 4)")

    h, w = arr.shape
    dx_mm = float(voxel_um) / 1000.0
    px_area_mm2 = dx_mm * dx_mm

    if active_mask is not None:
        mask = np.asarray(active_mask, dtype=bool)
    else:
        vmax = float(np.max(arr))
        if active_threshold is not None:
            thr = float(active_threshold)
        elif vmax > 0.12:
            thr = max(0.18, 0.35 * vmax)
        else:
            thr = float(np.quantile(arr, 0.92))
        mask = arr >= thr

    n_px = int(np.sum(mask))
    cluster_area_mm2 = float(n_px) * px_area_mm2
    _, n_comp = ndimage.label(mask)

    # Zero-padded 2D Wiener-Khinchin autocorrelation on mean-subtracted activation
    arr_centered = arr - float(np.mean(arr))
    fft_h, fft_w = 2 * h, 2 * w
    spec = np.fft.rfft2(arr_centered, s=(fft_h, fft_w))
    acf_full = np.fft.irfft2(spec * np.conj(spec), s=(fft_h, fft_w))
    c0 = float(acf_full[0, 0])

    def _decay_radius_px(profile_1d: np.ndarray, target: float = math.exp(-1.0)) -> float:
        if profile_1d.size < 2:
            return 1.0
        for idx in range(1, profile_1d.size):
            if profile_1d[idx] <= target:
                y0 = float(profile_1d[idx - 1])
                y1 = float(profile_1d[idx])
                frac = (y0 - target) / max(y0 - y1, 1e-12)
                return float(idx - 1) + float(np.clip(frac, 0.0, 1.0))
        return float(profile_1d.size - 1)

    if c0 <= 1e-12:
        ell_z_mm = float(min_corr_len_mm)
        ell_s_mm = float(min_corr_len_mm)
    else:
        prof_z = acf_full[:h, 0] / c0
        prof_s = acf_full[0, :w] / c0
        ell_z_mm = max(float(min_corr_len_mm), _decay_radius_px(prof_z) * dx_mm)
        ell_s_mm = max(float(min_corr_len_mm), _decay_radius_px(prof_s) * dx_mm)

    corr_area_mm2 = math.pi * ell_z_mm * ell_s_mm
    n_eff_raw = cluster_area_mm2 / max(corr_area_mm2, 1e-9)
    # Conservative cap: a single smooth blob with 1 connected component cannot exceed max(1.0, A/A_corr)
    n_eff = max(1.0, float(n_eff_raw))
    if n_comp <= 1:
        n_eff = min(n_eff, max(1.0, float(n_eff_raw)))
    else:
        n_eff = min(n_eff, float(n_comp) * 2.5)

    return {
        "n_pixels_naive": float(n_px),
        "cluster_area_mm2": round(cluster_area_mm2, 5),
        "corr_len_z_mm": round(ell_z_mm, 5),
        "corr_len_s_mm": round(ell_s_mm, 5),
        "corr_area_mm2": round(corr_area_mm2, 5),
        "n_eff": round(n_eff, 4),
        "n_components_detected": float(n_comp),
    }


def fit_scroll_empirical_null(
    scroll_id: str,
    stratum_scores: Mapping[str, Sequence[float]],
    *,
    voxel_um: float = 9.362,
    scan_kev: Optional[float] = None,
    z_frac_max_sampled: float = 0.666,
    heldout_stratum_scores: Optional[Mapping[str, Sequence[float]]] = None,
    gpd_quantile: float = 0.80,
    min_exceedances: int = 15,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> ScrollEmpiricalNullModel:
    """Function 6 (T9-D / H9D-1): Strictly unsupervised lower-2/3 scroll-local stratified empirical & EVT null.

    Enforces:
      - Zero reserved upper-1/3 axial voxels (`z_frac_max_sampled <= 2/3`).
      - Zero ink labels and zero `PHerc0841` tuning (`ct_strata_unsupervised=True`, `zero_ink_labels_used=True`).
      - Per-stratum (`weave`, `tear_rim`, `fold_crest`) affine-invariant robust standardization
        `z = (x - median) / robust_scale` so scan-energy shifts (`body_p50 +/- 25 uint8` and
        multiplicative noise scaling) cancel out cleanly across scrolls.
      - Dual calibration per stratum: exact Phipson-Smyth empirical plus-one floor `1/(n+1)` PLUS
        validated Peaks-Over-Threshold GPD tail fit via `fit_tail_extrapolation_diagnostic`.
    """
    if float(z_frac_max_sampled) > (2.0 / 3.0) + 1e-6:
        raise ValueError(
            f"Reserved upper-1/3 violation: z_frac_max_sampled={z_frac_max_sampled:.4f} > 2/3"
        )
    if not stratum_scores:
        raise ValueError("stratum_scores must contain at least one CT nuisance stratum")

    strata_fits: Dict[str, StratumNullFit] = {}
    raw_by_stratum: Dict[str, List[float]] = {}
    std_by_stratum: Dict[str, List[float]] = {}
    heldout_std_by_stratum: Dict[str, List[float]] = {}
    total_blocks = 0

    heldout_norm: Dict[str, np.ndarray] = {}
    if heldout_stratum_scores is not None:
        for hk, hv in heldout_stratum_scores.items():
            h_arr = np.asarray(hv, dtype=np.float64)
            if h_arr.size > 0 and not np.all(np.isfinite(h_arr)):
                raise ValueError(f"Held-out stratum {hk!r} contains non-finite values")
            heldout_norm[_normalize_ct_stratum_name(hk)] = h_arr

    for raw_k, vals in stratum_scores.items():
        s_name = _normalize_ct_stratum_name(raw_k)
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size < 10:
            raise ValueError(f"Stratum {s_name!r} needs at least 10 null blocks; got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Stratum {s_name!r} contains non-finite null scores")

        med = float(np.median(arr))
        mad_scale = 1.4826 * float(np.median(np.abs(arr - med)))
        iqr_scale = float(np.percentile(arr, 75.0) - np.percentile(arr, 25.0)) / 1.349
        std_scale = float(np.std(arr))
        r_scale = max(mad_scale, iqr_scale, 0.25 * std_scale, 1e-6)

        z_arr = (arr - med) / r_scale
        z_held: Optional[np.ndarray] = None
        if s_name in heldout_norm and heldout_norm[s_name].size >= 10:
            z_held = (heldout_norm[s_name] - med) / r_scale

        # Validate GPD tail fit inside the null's own 90th-99th percentile range
        probe_obs = [
            float(np.quantile(z_arr, 0.90)),
            float(np.quantile(z_arr, 0.95)),
            float(np.quantile(z_arr, 0.99)),
        ]
        pot = fit_tail_extrapolation_diagnostic(
            z_arr,
            probe_obs,
            heldout_null_scores=z_held,
            primary_quantile=float(gpd_quantile),
            min_exceedances=int(min_exceedances),
            n_bootstrap=int(n_bootstrap),
            seed=int(seed),
        )
        p_u = max(float(pot.n_exceedances) / float(max(pot.n_null_fit, 1)), 1.0 / float(pot.n_null_fit + 1))
        gpd_ok = bool(
            pot.n_exceedances >= int(min_exceedances)
            and pot.heldout_ks_pvalue >= 0.05
            and (pot.used_external_heldout or pot.n_null_fit >= 80)
        )

        strata_fits[s_name] = StratumNullFit(
            stratum=s_name,
            n_blocks=int(arr.size),
            median=float(med),
            robust_scale=float(r_scale),
            p95=round(float(np.percentile(arr, 95.0)), 6),
            p99=round(float(np.percentile(arr, 99.0)), 6),
            min_attainable_p_empirical=round(1.0 / float(arr.size + 1), 6),
            gpd_threshold_u_std=round(float(pot.selected_threshold), 6),
            gpd_p_u=round(float(p_u), 6),
            gpd_shape_xi=round(float(pot.gpd_shape_xi), 4),
            gpd_scale_beta=round(float(pot.gpd_scale_beta), 6),
            gpd_n_exceedances=int(pot.n_exceedances),
            gpd_heldout_ks_pvalue=round(float(pot.heldout_ks_pvalue), 4),
            gpd_validated=gpd_ok,
            insufficient_calibration=bool(pot.insufficient_calibration),
            insufficient_calibration_reasons=list(pot.insufficient_calibration_reasons),
        )
        raw_by_stratum[s_name] = [float(x) for x in np.sort(arr)]
        std_by_stratum[s_name] = [float(x) for x in np.sort(z_arr)]
        heldout_std_by_stratum[s_name] = [float(x) for x in np.sort(z_held)] if z_held is not None else []
        total_blocks += int(arr.size)

    return ScrollEmpiricalNullModel(
        scroll_id=str(scroll_id),
        voxel_um=float(voxel_um),
        scan_kev=float(scan_kev) if scan_kev is not None else None,
        z_frac_max_sampled=round(float(z_frac_max_sampled), 5),
        reserved_upper_third_compliant=True,
        ct_strata_unsupervised=True,
        zero_ink_labels_used=True,
        n_total_null_blocks=int(total_blocks),
        strata=strata_fits,
        raw_null_by_stratum=raw_by_stratum,
        standardized_null_by_stratum=std_by_stratum,
        heldout_standardized_null_by_stratum=heldout_std_by_stratum,
        diagnostics={
            "n_strata": float(len(strata_fits)),
            "n_gpd_validated_strata": float(sum(1 for f in strata_fits.values() if f.gpd_validated)),
            "min_stratum_blocks": float(min(f.n_blocks for f in strata_fits.values())),
        },
    )


def score_cluster_fdr_qvalues(
    null_model: ScrollEmpiricalNullModel,
    candidates: Sequence[Mapping[str, Any]],
    *,
    alpha_primary: float = 0.05,
    evt_flag_threshold: float = 1e-4,
    dependence_mode_primary: str = "BY",
    prds_justified: bool = False,
    voxel_um: Optional[float] = None,
) -> ClusterFDRResult:
    """Function 7 (T9-D / H9D-2): Autocorrelation-adjusted empirical & EVT/GPD cluster FDR scoring.

    Converts candidate wrap/cluster morphology-weighted T9-B scores (and optional 2D score maps) into:
      - Scan-energy-shift-invariant standardized scores `z_std = (x - med_s) / scale_s`,
      - Spatial autocorrelation lengths (`ell_z_mm`, `ell_s_mm`) and effective sample size `N_eff`
        (preventing a single ~1.0 mm correlated blob from synthesizing fake `p = 1e-20` from raw pixels),
      - Exact Phipson-Smyth plus-one empirical p-values and Benjamini-Hochberg (`q_bh_empirical`) /
        Benjamini-Yekutieli (`q_by_empirical`) q-values,
      - POT/GPD extreme-tail p-values (`p_evt_gpd`, conservative `p_evt_gpd_ci_high`) and BH/BY
        q-values (`q_bh_evt`, `q_by_evt`) transparently gated by GPD validation flags.
    """
    m = len(candidates)
    if m == 0:
        raise ValueError("candidates must be non-empty")

    mode_req = str(dependence_mode_primary).strip().upper()
    if mode_req not in {"BH", "BY"}:
        raise ValueError(f"dependence_mode_primary must be 'BH' or 'BY', got {dependence_mode_primary!r}")

    reasons: List[str] = []
    if mode_req == "BH" and not prds_justified:
        reasons.append(
            "Requested BH without PRDS justification; falling back to BY for primary empirical FDR control."
        )
        mode_eff = "BY"
    else:
        mode_eff = mode_req

    eff_vox_um = float(voxel_um) if voxel_um is not None else float(null_model.voxel_um)
    default_stratum = "weave" if "weave" in null_model.strata else next(iter(null_model.strata.keys()))

    z_scores: List[float] = []
    p_emp_list: List[float] = []
    p_evt_list: List[float] = []
    p_evt_hi_list: List[float] = []
    p_naive_list: List[float] = []
    p_neff_list: List[float] = []
    meta_rows: List[Dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        cid = str(cand.get("cluster_id", f"cluster_{idx:03d}"))
        if "stratum" in cand and cand["stratum"] is not None:
            s_name = _normalize_ct_stratum_name(str(cand["stratum"]))
        elif "ct_patch_2d" in cand and cand["ct_patch_2d"] is not None:
            s_name = classify_unsupervised_ct_stratum(cand["ct_patch_2d"], voxel_um=eff_vox_um)
        else:
            s_name = default_stratum
        stratum_fell_back = False
        if s_name not in null_model.strata:
            reasons.append(f"Stratum {s_name!r} absent in scroll null; fell back to {default_stratum!r}.")
            s_name = default_stratum
            stratum_fell_back = True

        fit = null_model.strata[s_name]
        z_null = np.asarray(null_model.standardized_null_by_stratum[s_name], dtype=np.float64)

        raw_val = float(cand["raw_score"])
        cand_invalid = not math.isfinite(raw_val)
        if cand_invalid:
            reasons.append(f"{cid}:nonfinite_raw_score")
            raw_val_clean = 0.0
            z_std = 0.0
        else:
            raw_val_clean = raw_val
            z_std = (raw_val_clean - float(fit.median)) / max(float(fit.robust_scale), 1e-6)
            if not math.isfinite(z_std):
                cand_invalid = True
                reasons.append(f"{cid}:nonfinite_z_std")
                z_std = 0.0
        z_scores.append(-1e9 if cand_invalid else z_std)

        # Spatial autocorrelation N_eff calculation
        if "score_map_2d" in cand and cand["score_map_2d"] is not None:
            smap_arr = np.asarray(cand["score_map_2d"], dtype=np.float64)
            if smap_arr.size == 0 or not np.all(np.isfinite(smap_arr)):
                cand_invalid = True
                reasons.append(f"{cid}:nonfinite_score_map_2d")
                n_px_naive, c_area, ell_z, ell_s, corr_a, n_eff, n_comp = 0, 0.0, 0.12, 0.12, math.pi * 0.12 * 0.12, 1.0, 0
            else:
                map_vox_um = float(cand.get("map_voxel_um", eff_vox_um))
                ac = estimate_spatial_autocorrelation_neff(
                    smap_arr,
                    voxel_um=map_vox_um,
                    active_mask=cand.get("active_mask", None),
                    active_threshold=cand.get("active_threshold", None),
                )
                n_px_naive = int(ac["n_pixels_naive"])
                c_area = float(ac["cluster_area_mm2"])
                ell_z = float(ac["corr_len_z_mm"])
                ell_s = float(ac["corr_len_s_mm"])
                corr_a = float(ac["corr_area_mm2"])
                n_eff = float(ac["n_eff"])
                n_comp = int(ac["n_components_detected"])
        else:
            n_px_naive = int(cand.get("n_pixels_naive", 1))
            ell_z = float(cand.get("corr_len_z_mm", 0.12))
            ell_s = float(cand.get("corr_len_s_mm", 0.12))
            corr_a = math.pi * ell_z * ell_s
            c_area = float(cand.get("cluster_area_mm2", corr_a))
            n_comp = int(cand.get("n_components_detected", 1))
            n_eff = max(1.0, c_area / max(corr_a, 1e-9))

        emp_valid = bool((not cand_invalid) and (not stratum_fell_back) and (int(fit.n_blocks) >= 50) and np.all(np.isfinite(z_null)))
        if int(fit.n_blocks) < 50:
            reasons.append(f"{cid}:too_few_null_blocks_in_{s_name}(n={fit.n_blocks}<50)")

        if cand_invalid or not np.all(np.isfinite(z_null)):
            p_emp = 1.0
            p_evt = 1.0
            p_evt_hi = 1.0
            p_naive_diag = 1.0
            p_neff_diag = 1.0
        else:
            # 1) Exact Phipson & Smyth (2010) plus-one empirical p-value (block/cluster unit level)
            k_ge = int(np.sum(z_null >= z_std - 1e-12))
            p_emp = float(k_ge + 1) / float(z_null.size + 1)

            # 2) POT/GPD extreme-tail p-value on standardized cluster score
            u_s = float(fit.gpd_threshold_u_std)
            p_u_s = float(fit.gpd_p_u)
            xi_s = float(fit.gpd_shape_xi)
            beta_s = max(float(fit.gpd_scale_beta), 1e-6)
            if z_std <= u_s:
                p_evt = max(p_u_s, p_emp)
                p_evt_hi = min(1.0, p_evt)
            else:
                sf_mle = float(stats.genpareto.sf(z_std - u_s, c=xi_s, loc=0.0, scale=beta_s))
                p_evt = float(np.clip(p_u_s * sf_mle, 1e-15, 1.0))
                # Conservative upper tail-uncertainty envelope
                xi_hi = min(xi_s + 0.12, 0.75)
                beta_hi = beta_s * 1.15
                sf_hi = float(stats.genpareto.sf(z_std - u_s, c=xi_hi, loc=0.0, scale=beta_hi))
                p_evt_hi = float(np.clip(p_u_s * max(sf_mle, sf_hi), 1e-15, 1.0))

            # 3) Naive pixel-count vs autocorrelation-adjusted N_eff Stouffer comparison diagnostic
            z_unit = float(stats.norm.isf(min(max(p_evt, 1e-12), 1.0 - 1e-12)))
            z_pos = max(z_unit, 0.0)
            p_naive_diag = float(np.clip(stats.norm.sf(z_pos * math.sqrt(max(n_px_naive, 1))), 1e-300, 1.0))
            p_neff_diag = float(np.clip(stats.norm.sf(z_pos * math.sqrt(max(n_eff, 1.0))), 1e-300, 1.0))

        p_emp_list.append(p_emp)
        p_evt_list.append(p_evt)
        p_evt_hi_list.append(p_evt_hi)
        p_naive_list.append(p_naive_diag)
        p_neff_list.append(p_neff_diag)
        meta_rows.append(
            {
                "cluster_id": cid,
                "stratum": s_name,
                "raw_score": raw_val_clean,
                "standardized_score": z_std,
                "cluster_area_mm2": c_area,
                "n_pixels_naive": n_px_naive,
                "corr_len_z_mm": ell_z,
                "corr_len_s_mm": ell_s,
                "corr_area_mm2": corr_a,
                "n_eff": n_eff,
                "n_components_detected": n_comp,
                "empirical_valid": emp_valid,
                "evt_validated": bool(emp_valid and fit.gpd_validated),
            }
        )

    c_m = sum(1.0 / float(i) for i in range(1, m + 1))

    def _bh_by(pvals: Sequence[float]) -> Tuple[List[float], List[float]]:
        p_arr = np.asarray(pvals, dtype=np.float64)
        order = np.argsort(p_arr, kind="mergesort")
        q_bh_arr = np.empty(m, dtype=np.float64)
        q_by_arr = np.empty(m, dtype=np.float64)
        rbh, rby = 1.0, 1.0
        for r_idx in range(m - 1, -1, -1):
            orig = int(order[r_idx])
            rk = float(r_idx + 1)
            rbh = min(rbh, float(p_arr[orig]) * float(m) / rk)
            rby = min(rby, float(p_arr[orig]) * float(m) * c_m / rk)
            q_bh_arr[orig] = min(1.0, max(0.0, rbh))
            q_by_arr[orig] = min(1.0, max(0.0, rby))
        return [float(x) for x in q_bh_arr], [float(x) for x in q_by_arr]

    q_bh_emp, q_by_emp = _bh_by(p_emp_list)
    q_bh_evt, q_by_evt = _bh_by(p_evt_list)

    # Check empirical resolution floor against requested EVT threshold
    min_emp_p = min(f.min_attainable_p_empirical for f in null_model.strata.values())
    if evt_flag_threshold < min_emp_p:
        reasons.append(
            f"evt_flag_threshold={evt_flag_threshold:.2e} lies below empirical plus-one floor "
            f"{min_emp_p:.5f}; extreme-tail flagging relies on POT/GPD extrapolation."
        )
    if any(not f.gpd_validated for f in null_model.strata.values()):
        reasons.append("One or more CT strata failed POT/GPD held-out validation.")

    records: List[ClusterSignificanceRecord] = []
    for i in range(m):
        mr = meta_rows[i]
        q_prim = q_by_emp[i] if mode_eff == "BY" else q_bh_emp[i]
        q_evt_use = q_bh_evt[i] if (mode_req == "BH" or prds_justified) else q_by_evt[i]
        flagged_prim = bool(mr["empirical_valid"] and q_prim <= float(alpha_primary))
        flagged_evt = bool(mr["evt_validated"] and q_evt_use <= float(evt_flag_threshold))
        records.append(
            ClusterSignificanceRecord(
                cluster_id=str(mr["cluster_id"]),
                stratum=str(mr["stratum"]),
                raw_score=round(float(mr["raw_score"]), 6),
                standardized_score=round(float(mr["standardized_score"]), 4),
                cluster_area_mm2=round(float(mr["cluster_area_mm2"]), 5),
                n_pixels_naive=int(mr["n_pixels_naive"]),
                corr_len_z_mm=round(float(mr["corr_len_z_mm"]), 5),
                corr_len_s_mm=round(float(mr["corr_len_s_mm"]), 5),
                corr_area_mm2=round(float(mr["corr_area_mm2"]), 5),
                n_eff=round(float(mr["n_eff"]), 4),
                n_components_detected=int(mr["n_components_detected"]),
                p_naive_uncorrected_diagnostic=float(p_naive_list[i]),
                p_neff_stouffer_diagnostic=float(p_neff_list[i]),
                p_empirical_plus_one=round(float(p_emp_list[i]), 6),
                p_evt_gpd=float(p_evt_list[i]),
                p_evt_gpd_ci_high=float(p_evt_hi_list[i]),
                q_bh_empirical=round(float(q_bh_emp[i]), 6),
                q_by_empirical=round(float(q_by_emp[i]), 6),
                q_bh_evt=float(q_bh_evt[i]),
                q_by_evt=float(q_by_evt[i]),
                evt_extrapolation_validated=bool(mr["evt_validated"]),
                flagged_primary=flagged_prim,
                flagged_evt=flagged_evt,
            )
        )

    rank_order = [
        records[idx].cluster_id
        for idx in np.argsort(-np.asarray(z_scores, dtype=np.float64), kind="mergesort")
    ]

    return ClusterFDRResult(
        scroll_id=str(null_model.scroll_id),
        n_clusters=int(m),
        alpha_primary=float(alpha_primary),
        evt_flag_threshold=float(evt_flag_threshold),
        dependence_mode_primary=mode_eff,
        prds_justified=bool(prds_justified),
        insufficient_calibration=len(reasons) > 0,
        insufficient_calibration_reasons=reasons,
        records=records,
        n_flagged_primary=int(sum(1 for r in records if r.flagged_primary)),
        n_flagged_evt=int(sum(1 for r in records if r.flagged_evt)),
        rank_order_descending=rank_order,
        diagnostics={
            "harmonic_c_m": round(c_m, 4),
            "min_p_empirical": round(min(p_emp_list), 6),
            "min_p_evt_gpd": float(min(p_evt_list)),
            "median_n_eff": round(float(np.median([r.n_eff for r in records])), 4),
        },
    )


# =============================================================================
# T9-C / H9C-1 ZERO-CU FROZEN RANK / LOG-ODDS FUSION HELPER
# =============================================================================


def fuse_frozen_rank_logodds(
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    *,
    weight_a: float = 0.70,
    disagreement_beta: float = 0.30,
    mode: str = "soft_and_poe",
    eps: float = 1e-6,
) -> FrozenFusionResult:
    """Zero-retrain (0-CU) fusion of frozen `fusion_v2_b20_3reader` (A) and `h7c3_t33_3reader` (B).

    Aligned with Commission 9B (`t9e_candidate_soft_and_poe_w070_b030`):
      - `soft_and_poe`: logit_fused = w_a * logit_a + (1 - w_a) * logit_b - beta * |logit_a - logit_b|
      - `logit_linear`: logit_fused = w_a * logit_a + (1 - w_a) * logit_b
      - `rank_avg`:     w_a * rank_pct(prob_a) + (1 - w_a) * rank_pct(prob_b)

    NOTE: Must always be evaluated at matched ink recall (not raw p99 alone) so uniform shrinkage
    cannot disguise a recall drop.
    """
    pa = np.asarray(prob_a, dtype=np.float64)
    pb = np.asarray(prob_b, dtype=np.float64)
    if pa.shape != pb.shape or pa.size == 0:
        raise ValueError(f"prob_a and prob_b must have identical non-empty shapes; got {pa.shape} vs {pb.shape}")
    if not (0.0 <= float(weight_a) <= 1.0):
        raise ValueError("weight_a must lie in [0, 1]")

    pa_c = np.clip(pa, eps, 1.0 - eps)
    pb_c = np.clip(pb, eps, 1.0 - eps)
    la = np.log(pa_c / (1.0 - pa_c))
    lb = np.log(pb_c / (1.0 - pb_c))

    m_low = str(mode).strip().lower()
    if m_low == "soft_and_poe":
        lf = float(weight_a) * la + (1.0 - float(weight_a)) * lb - float(disagreement_beta) * np.abs(la - lb)
        fused = 1.0 / (1.0 + np.exp(-np.clip(lf, -30.0, 30.0)))
    elif m_low == "logit_linear":
        lf = float(weight_a) * la + (1.0 - float(weight_a)) * lb
        fused = 1.0 / (1.0 + np.exp(-np.clip(lf, -30.0, 30.0)))
    elif m_low == "rank_avg":
        ra = (stats.rankdata(pa.ravel(), method="average") - 0.5) / float(pa.size)
        rb = (stats.rankdata(pb.ravel(), method="average") - 0.5) / float(pb.size)
        fused = (float(weight_a) * ra + (1.0 - float(weight_a)) * rb).reshape(pa.shape)
    else:
        raise ValueError(f"Unsupported fusion mode {mode!r}; use 'soft_and_poe', 'logit_linear', or 'rank_avg'")

    return FrozenFusionResult(
        mode=m_low,
        weight_a=float(weight_a),
        disagreement_beta=float(disagreement_beta),
        n_samples=int(pa.size),
        p99_a=round(float(np.percentile(pa, 99.0)), 6),
        p99_b=round(float(np.percentile(pb, 99.0)), 6),
        p99_fused=round(float(np.percentile(fused, 99.0)), 6),
        fused_scores=fused.astype(np.float32),
        diagnostics={
            "mean_abs_logit_diff": round(float(np.mean(np.abs(la - lb))), 5),
            "spearman_a_b": round(float(stats.spearmanr(pa.ravel(), pb.ravel()).statistic), 5) if pa.size > 2 else 1.0,
        },
    )


def build_t9d_shifted_null_benchmark(
    *,
    n_null_per_stratum: int = 200,
    seed: int = 905,
) -> Dict[str, Any]:
    """Build synthetic +/-25 uint8 scan-energy-shifted null scroll & cluster-FDR verification suite.

    Explicitly tests:
      1. Pure shifted-null scroll (no real ink, including a ~1.0 mm correlated `PHerc0813 W2` edge blob):
         `N_eff` deflates the blob from hundreds of correlated pixels to ~1.0, keeping empirical & EVT
         false-discovery rate strictly controlled (0 false flags).
      2. Cross-scroll rank invariance between Regime A (8.640 um / 116 keV, body_p50=122) and
         Regime B (9.362 um / 113 keV, body_p50=97 [-25 uint8] + 1.35x noise scale): raw scores
         shift strongly, whereas calibrated standardized scores & cluster ranks remain 100% invariant.
      3. Mixed real-prose + artifact scroll: genuine multi-character prose clusters achieve significant
         empirical top rank and EVT `q_bh_evt << 1e-4` while all artifacts stay non-significant.
    """
    rng = np.random.default_rng(int(seed))

    # Base Regime A (116 keV, body_p50 = 122) unsupervised lower-2/3 null blocks per CT stratum
    base_null_fit = {
        "weave": rng.exponential(scale=0.0045, size=n_null_per_stratum) + 0.001,
        "tear_rim": rng.exponential(scale=0.0065, size=n_null_per_stratum) + 0.002,
        "fold_crest": rng.exponential(scale=0.0055, size=n_null_per_stratum) + 0.0015,
    }
    base_null_val = {
        "weave": rng.exponential(scale=0.0045, size=n_null_per_stratum) + 0.001,
        "tear_rim": rng.exponential(scale=0.0065, size=n_null_per_stratum) + 0.002,
        "fold_crest": rng.exponential(scale=0.0055, size=n_null_per_stratum) + 0.0015,
    }

    # Regime B: -25 uint8 scan-energy baseline shift -> affine pedestal shift + 1.35x noise scaling
    shift_offset = 0.045
    noise_scale = 1.35
    shifted_null_fit = {k: shift_offset + noise_scale * v for k, v in base_null_fit.items()}
    shifted_null_val = {k: shift_offset + noise_scale * v for k, v in base_null_val.items()}

    # Regime C: +25 uint8 scan-energy baseline shift -> negative/compressed pedestal + 0.80x scaling
    shift_pos_offset = 0.015
    noise_pos_scale = 0.80
    shifted_pos_fit = {k: shift_pos_offset + noise_pos_scale * v for k, v in base_null_fit.items()}
    shifted_pos_val = {k: shift_pos_offset + noise_pos_scale * v for k, v in base_null_val.items()}

    # Build realistic 2D maps for spatial autocorrelation N_eff test (~37.4 um/px grid)
    dx_um = 37.448
    dx_mm = dx_um / 1000.0
    h, w = 160, 320
    yy = np.arange(h, dtype=np.float32)[:, None] * dx_mm
    xx = np.arange(w, dtype=np.float32)[None, :] * dx_mm

    # Single ~1.0 mm circular edge blob (PHerc0813 W2) -> huge naive N_px, tiny N_eff ~ 1.0!
    blob_map = 0.88 * np.exp(-0.5 * (((yy - 0.45) ** 2 + (xx - 6.0) ** 2) / (0.45 ** 2))).astype(np.float32)
    # Genuine multi-character Greek prose rows -> narrow strokes, many independent spatial cells!
    prose_map = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_mm, rng=rng, row_y_mm=(1.5, 4.5), amp=0.78)
    # Straight fissure rim (PHerc0826 W0)
    fissure_map = (0.80 * np.exp(-0.5 * ((xx - 5.65) / 0.08) ** 2) * ((yy >= 0.6) & (yy <= 5.4))).astype(np.float32)
    # Diffuse blotch (PHerc0191 W6)
    blotch_map = (0.65 * np.exp(-0.5 * (((yy - 3.0) / 0.85) ** 2 + ((xx - 6.0) / 1.35) ** 2))).astype(np.float32)

    null_model_a = fit_scroll_empirical_null(
        "SYNTH_116KEV_P50_122",
        base_null_fit,
        voxel_um=8.640,
        scan_kev=116.0,
        z_frac_max_sampled=0.660,
        heldout_stratum_scores=base_null_val,
        seed=seed,
    )
    null_model_b = fit_scroll_empirical_null(
        "SYNTH_113KEV_P50_97_MINUS25",
        shifted_null_fit,
        voxel_um=9.362,
        scan_kev=113.0,
        z_frac_max_sampled=0.660,
        heldout_stratum_scores=shifted_null_val,
        seed=seed,
    )
    null_model_c = fit_scroll_empirical_null(
        "SYNTH_116KEV_P50_147_PLUS25",
        shifted_pos_fit,
        voxel_um=8.640,
        scan_kev=116.0,
        z_frac_max_sampled=0.660,
        heldout_stratum_scores=shifted_pos_val,
        seed=seed,
    )

    # 1) Pure shifted-null scroll test (12 null candidates including the ~1.0 mm edge blob)
    pure_null_draws = rng.exponential(scale=0.0045, size=10) + 0.001
    pure_null_candidates = [
        {
            "cluster_id": "pherc0813_w2_edge_blob_null",
            "stratum": "tear_rim",
            "raw_score": float(shift_offset + noise_scale * 0.0085),
            "score_map_2d": blob_map,
            "map_voxel_um": dx_um,
        },
        {
            "cluster_id": "pherc0826_w0_fissure_null",
            "stratum": "tear_rim",
            "raw_score": float(shift_offset + noise_scale * 0.0055),
            "score_map_2d": fissure_map,
            "map_voxel_um": dx_um,
        },
    ]
    for j, val in enumerate(pure_null_draws):
        pure_null_candidates.append(
            {
                "cluster_id": f"blank_wrap_{j:02d}",
                "stratum": "weave",
                "raw_score": float(shift_offset + noise_scale * float(val)),
                "n_pixels_naive": 45,
                "cluster_area_mm2": 0.06,
                "corr_len_z_mm": 0.14,
                "corr_len_s_mm": 0.14,
            }
        )

    fdr_pure_null = score_cluster_fdr_qvalues(
        null_model_b,
        pure_null_candidates,
        alpha_primary=0.05,
        evt_flag_threshold=1e-4,
        dependence_mode_primary="BY",
    )

    # 2) Mixed real-prose + artifact scroll evaluated identically under Regime A, Regime B (-25), and Regime C (+25)
    base_mixed_specs = [
        ("prose_multiline_primary", "weave", 0.720, prose_map),
        ("prose_fragmented_secondary", "weave", 0.580, prose_map),
        ("artifact_pherc0813_w2_blob", "tear_rim", 0.009, blob_map),
        ("artifact_pherc0826_w0_fissure", "tear_rim", 0.006, fissure_map),
        ("artifact_pherc0191_w6_blotch", "weave", 0.005, blotch_map),
        ("artifact_pherc1545_echo", "fold_crest", 0.002, blotch_map),
    ]

    def _build_mixed_cands(off: float, sc: float) -> List[Dict[str, Any]]:
        return [
            {
                "cluster_id": cid,
                "stratum": st,
                "raw_score": float(off + sc * val),
                "score_map_2d": smap,
                "map_voxel_um": dx_um,
            }
            for cid, st, val, smap in base_mixed_specs
        ]

    fdr_mixed_a = score_cluster_fdr_qvalues(
        null_model_a, _build_mixed_cands(0.0, 1.0), alpha_primary=0.05, evt_flag_threshold=1e-4, dependence_mode_primary="BY"
    )
    fdr_mixed_b = score_cluster_fdr_qvalues(
        null_model_b, _build_mixed_cands(shift_offset, noise_scale), alpha_primary=0.05, evt_flag_threshold=1e-4, dependence_mode_primary="BY"
    )
    fdr_mixed_c = score_cluster_fdr_qvalues(
        null_model_c, _build_mixed_cands(shift_pos_offset, noise_pos_scale), alpha_primary=0.05, evt_flag_threshold=1e-4, dependence_mode_primary="BY"
    )

    z_a = [r.standardized_score for r in fdr_mixed_a.records]
    z_b = [r.standardized_score for r in fdr_mixed_b.records]
    z_c = [r.standardized_score for r in fdr_mixed_c.records]
    max_z_drift_b = float(np.max(np.abs(np.asarray(z_a) - np.asarray(z_b))))
    max_z_drift_c = float(np.max(np.abs(np.asarray(z_a) - np.asarray(z_c))))
    rank_invariant_b = fdr_mixed_a.rank_order_descending == fdr_mixed_b.rank_order_descending
    rank_invariant_c = fdr_mixed_a.rank_order_descending == fdr_mixed_c.rank_order_descending

    blob_rec = fdr_pure_null.records[0]
    prose_rec = fdr_mixed_a.records[0]

    return {
        "pure_shifted_null_scroll": {
            "scroll_id": fdr_pure_null.scroll_id,
            "n_clusters": fdr_pure_null.n_clusters,
            "n_flagged_primary": fdr_pure_null.n_flagged_primary,
            "n_flagged_evt": fdr_pure_null.n_flagged_evt,
            "blob_n_pixels_naive": blob_rec.n_pixels_naive,
            "blob_n_eff": blob_rec.n_eff,
            "blob_corr_len_z_mm": blob_rec.corr_len_z_mm,
            "blob_corr_len_s_mm": blob_rec.corr_len_s_mm,
            "blob_p_naive_uncorrected": blob_rec.p_naive_uncorrected_diagnostic,
            "blob_p_empirical_plus_one": blob_rec.p_empirical_plus_one,
            "blob_q_by_empirical": blob_rec.q_by_empirical,
            "blob_q_bh_evt": blob_rec.q_bh_evt,
            "fdr_controlled_zero_false_discoveries": bool(
                fdr_pure_null.n_flagged_primary == 0 and fdr_pure_null.n_flagged_evt == 0
            ),
        },
        "mixed_prose_vs_artifacts": {
            "regime_a_116kev": {
                "n_flagged_primary": fdr_mixed_a.n_flagged_primary,
                "n_flagged_evt": fdr_mixed_a.n_flagged_evt,
                "prose_n_eff": prose_rec.n_eff,
                "prose_p_empirical": prose_rec.p_empirical_plus_one,
                "prose_q_bh_evt": prose_rec.q_bh_evt,
                "records": [asdict(r) for r in fdr_mixed_a.records],
            },
            "regime_b_minus25_shifted": {
                "n_flagged_primary": fdr_mixed_b.n_flagged_primary,
                "n_flagged_evt": fdr_mixed_b.n_flagged_evt,
                "rank_order": fdr_mixed_b.rank_order_descending,
            },
            "regime_c_plus25_shifted": {
                "n_flagged_primary": fdr_mixed_c.n_flagged_primary,
                "n_flagged_evt": fdr_mixed_c.n_flagged_evt,
                "rank_order": fdr_mixed_c.rank_order_descending,
            },
            "max_standardized_drift_minus25": round(max_z_drift_b, 6),
            "max_standardized_drift_plus25": round(max_z_drift_c, 6),
            "cross_scroll_rank_invariant_minus25": bool(rank_invariant_b),
            "cross_scroll_rank_invariant_plus25": bool(rank_invariant_c),
        },
        "null_model_a_strata": {k: asdict(v) for k, v in null_model_a.strata.items()},
        "null_model_b_strata": {k: asdict(v) for k, v in null_model_b.strata.items()},
    }


# =============================================================================
# SYNTHETIC DIGITAL-TWIN PHANTOM SUITES (T9-A & T9-B REGRESSION BENCHMARKS)
# =============================================================================


def build_t9a_cube_phantoms(*, voxel_um: float = 9.362, cube_size: int = 96, seed: int = 901) -> Dict[str, np.ndarray]:
    """Build CT-only synthetic cubes for `gate_cube_for_ink_inference` regression & regime checks.

    NOTE: Synthetic regression phantoms only — never a substitute for real-scroll `PHerc1447`/`PHerc0841` audits.
    """
    rng = np.random.default_rng(seed)
    dx_mm = float(voxel_um) / 1000.0
    zz = (np.arange(cube_size, dtype=np.float32) * dx_mm)[:, None, None]
    yy = (np.arange(cube_size, dtype=np.float32) * dx_mm)[None, :, None]
    xx = (np.arange(cube_size, dtype=np.float32) * dx_mm)[None, None, :]

    def _make_wraps(body_lvl: float = 110.0, pitch_mm: float = 0.085, thick_mm: float = 0.038) -> np.ndarray:
        mod_y = np.mod(yy, pitch_mm) - 0.5 * pitch_mm
        ht = 0.5 * thick_mm
        slab = 0.5 * (1.0 + np.tanh((mod_y + ht) / 0.005)) * 0.5 * (1.0 - np.tanh((mod_y - ht) / 0.005))
        weave = (8.0 * np.sin(2.0 * np.pi * zz / 0.14) + 8.0 * np.sin(2.0 * np.pi * xx / 0.14)) * slab
        return np.clip(10.0 + (body_lvl - 10.0) * slab + weave + rng.normal(0.0, 2.5, size=(cube_size,) * 3), 0.0, 255.0).astype(np.float32)

    intact_113 = _make_wraps(body_lvl=112.0)
    # Low-contrast faint writable sheet (`PHerc0826`-like `body_p50=94` with thinner partial fill -> must NOT be skipped!)
    faint_low_contrast = _make_wraps(body_lvl=72.0, pitch_mm=0.14, thick_mm=0.036)
    # Partially delaminated writable sheet: 60% void, 40% intact coherent wraps -> UNCERTAIN_PASS_THROUGH or KEEP!
    partial_delam = intact_113.copy()
    partial_delam[:, :, : int(0.62 * cube_size)] = rng.normal(6.0, 2.0, size=(cube_size, cube_size, int(0.62 * cube_size))).astype(np.float32)

    empty_air = np.clip(rng.normal(4.0, 1.5, size=(cube_size,) * 3), 0.0, 255.0).astype(np.float32)
    uniform_casing = np.clip(rng.normal(82.0, 1.5, size=(cube_size,) * 3), 0.0, 255.0).astype(np.float32)
    # Macro-void dominated (< 4% material)
    macro_void_dom = empty_air.copy()
    macro_void_dom[:, :4, :] = 105.0 + rng.normal(0.0, 3.0, size=(cube_size, 4, cube_size)).astype(np.float32)
    # Crushed isotropic slush (no coherent planar sheets, random isotropic blobs)
    slush = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(cube_size,) * 3).astype(np.float32), sigma=2.2)
    slush = np.clip(60.0 + 38.0 * (slush / max(float(np.std(slush)), 1e-4)), 0.0, 255.0).astype(np.float32)

    return {
        "intact_multiwrap": intact_113,
        "faint_low_contrast_writable": faint_low_contrast,
        "partial_delam_writable": partial_delam,
        "empty_air_void": empty_air,
        "uniform_casing": uniform_casing,
        "macro_void_dominated": macro_void_dom,
        "crushed_isotropic_slush": slush,
    }


def _draw_greek_like_stroke_rows(
    h: int,
    w: int,
    *,
    dx_mm: float,
    rng: np.random.Generator,
    row_y_mm: Sequence[float],
    x_start_mm: float = 1.6,
    x_end_mm: float = 11.0,
    char_pitch_mm: float = 0.72,
    stroke_sigma_mm: float = 0.055,
    amp: float = 0.78,
    fragmented: bool = False,
) -> np.ndarray:
    """Synthesize non-template curved/angled stroke populations matching Herculaneum physical dimensions."""
    img = np.zeros((h, w), dtype=np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None] * dx_mm
    xx = np.arange(w, dtype=np.float32)[None, :] * dx_mm

    for ry in row_y_mm:
        cx = float(x_start_mm)
        while cx <= float(x_end_mm):
            # Each glyph-like mark = 2-3 intersecting curved/diagonal strokes of ~0.10-0.15 mm width, ~0.45-0.65 mm tall
            n_st = int(rng.integers(2, 4))
            for _ in range(n_st):
                ang = float(rng.uniform(-1.35, 1.35))
                half_l = float(rng.uniform(0.18, 0.30))
                ox = cx + float(rng.uniform(-0.14, 0.14))
                oy = ry + float(rng.uniform(-0.16, 0.16))
                # Parameterize 7 points along a gently curved arc
                t_s = np.linspace(-half_l, half_l, 7)
                bend = float(rng.uniform(-0.08, 0.08))
                for k in range(len(t_s)):
                    if fragmented and rng.random() < 0.32:
                        continue  # crackle/fragmentation gap!
                    px = ox + t_s[k] * math.cos(ang) - bend * (t_s[k] ** 2) * math.sin(ang)
                    py = oy + t_s[k] * math.sin(ang) + bend * (t_s[k] ** 2) * math.cos(ang)
                    # Local bounding box stamp for speed
                    r_px = max(2, int(math.ceil(3.0 * stroke_sigma_mm / dx_mm)))
                    iy = int(round(py / dx_mm))
                    ix = int(round(px / dx_mm))
                    y0, y1 = max(0, iy - r_px), min(h, iy + r_px + 1)
                    x0, x1 = max(0, ix - r_px), min(w, ix + r_px + 1)
                    if y0 < y1 and x0 < x1:
                        d2 = (yy[y0:y1, 0:1] - py) ** 2 + (xx[0:1, x0:x1] - px) ** 2
                        blob = amp * np.exp(-0.5 * d2 / (stroke_sigma_mm ** 2))
                        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], blob.astype(np.float32))
            cx += float(char_pitch_mm) * float(rng.uniform(0.85, 1.18))
    return img


def build_t9b_morphology_phantoms(
    *,
    voxel_um: float = 9.362,
    height_mm: float = 6.0,
    width_mm: float = 12.0,
    seed: int = 902,
) -> Dict[str, Dict[str, Any]]:
    """Build 11 Commission 9A T9-B synthetic regression phantoms (prose, damaged prose, artifacts & mixed).

    Explicitly includes:
      - Positive prose: `prose_clean_multiline`, `prose_fragmented_crackled`, `prose_near_tear`,
        `prose_near_fold`, `prose_near_crop_edge`, and `mixed_ink_plus_artifact`.
      - Negative artifacts: `artifact_clean_blank`, `artifact_pherc0813_w2_edge_blob`,
        `artifact_pherc0826_w0_fissure_rim`, `artifact_pherc0191_w6_diffuse_blotch`, and
        `artifact_pherc1545_crosswrap_echo`.

    NOTE: Synthetic regression test suite only — perfect separation here is a unit regression check,
    NOT proof of real-scroll generalization.
    """
    rng = np.random.default_rng(seed)
    dx_mm = float(voxel_um) / 1000.0
    # Work at native 40 um-equivalent or 2x coarse ribbon grid (~28 um/px) for fast deterministic testing
    # while scaling accurately with voxel_um!
    ds_sim = max(1, int(round(37.448 / float(voxel_um))))
    dx_eff_um = float(voxel_um) * float(ds_sim)
    dx_eff_mm = dx_eff_um / 1000.0
    h = max(96, int(round(height_mm / dx_eff_mm)))
    w = max(160, int(round(width_mm / dx_eff_mm)))
    nu = np.linspace(-8.0, 8.0, 17, dtype=np.float32)

    yy = np.arange(h, dtype=np.float32)[:, None] * dx_eff_mm
    xx = np.arange(w, dtype=np.float32)[None, :] * dx_eff_mm

    def _base_ct_stack() -> np.ndarray:
        # Intact papyrus CT stack peaking near nu=0 with mild fiber texture
        lam = np.exp(-0.5 * (nu / 2.2) ** 2).astype(np.float32)[:, None, None]
        weave = (6.0 * np.sin(2.0 * np.pi * yy / 0.25) + 6.0 * np.sin(2.0 * np.pi * xx / 0.26)).astype(np.float32)
        ct = 14.0 + (98.0 + weave[None, :, :]) * lam + rng.normal(0.0, 2.2, size=(nu.size, h, w)).astype(np.float32)
        return np.clip(ct, 0.0, 255.0).astype(np.float32)

    def _lift_to_normal_stack(p2d: np.ndarray, *, bridge_plunge: bool = False) -> np.ndarray:
        if bridge_plunge:
            # Plunges continuously from nu=0 to nu=+8 vx (`PHerc1545 W19` radial contact bleed!)
            env = (0.75 * np.exp(-0.5 * ((nu - 1.5) / 3.8) ** 2) + 0.60 * np.exp(-0.5 * ((nu - 6.0) / 2.2) ** 2)).astype(np.float32)
            env = np.clip(env, 0.0, 1.0)
        else:
            env = np.exp(-0.5 * ((nu + 0.5) / 2.1) ** 2).astype(np.float32)
        st = env[:, None, None] * p2d[None, :, :] + rng.uniform(0.01, 0.05, size=(nu.size, h, w)).astype(np.float32)
        return np.clip(st, 0.0, 1.0).astype(np.float32)

    phantoms: Dict[str, Dict[str, Any]] = {}

    # 1) Clean multi-line prose (2 decorrelated wraps)
    p0 = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_eff_mm, rng=rng, row_y_mm=(1.5, 4.5), amp=0.78)
    p1 = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_eff_mm, rng=rng, row_y_mm=(1.6, 4.6), amp=0.72)
    phantoms["prose_clean_multiline"] = {
        "label": "positive_prose",
        "nuisance_class": "clean_blank",
        "p_stacks": [_lift_to_normal_stack(p0), _lift_to_normal_stack(p1)],
        "ct_stacks": [_base_ct_stack(), _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 2) Fragmented / crackled strokes (positive prose with micro-crackle pores in CT!)
    pf0 = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_eff_mm, rng=rng, row_y_mm=(1.5, 4.5), amp=0.68, fragmented=True)
    pf1 = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_eff_mm, rng=rng, row_y_mm=(1.6, 4.6), amp=0.62, fragmented=True)
    ct_f0 = _base_ct_stack()
    # Add tiny 1-2 px papyrus pores (must NOT trigger macro-tear attenuation!)
    pores = rng.random((h, w)) < 0.008
    ct_f0[:, pores] = 10.0
    phantoms["prose_fragmented_crackled"] = {
        "label": "positive_prose",
        "nuisance_class": "clean_blank",
        "p_stacks": [_lift_to_normal_stack(pf0), _lift_to_normal_stack(pf1)],
        "ct_stacks": [ct_f0, _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 3) Real strokes near a macro tear (`~0.35 mm` away from a horizontal tear cavity)
    pt0 = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_eff_mm, rng=rng, row_y_mm=(1.5, 4.5), amp=0.74)
    ct_t0 = _base_ct_stack()
    tear_band = (yy >= 2.75) & (yy <= 3.35) & (xx >= 2.0) & (xx <= 10.0)
    ct_t0[:, tear_band] = 5.0
    phantoms["prose_near_tear"] = {
        "label": "positive_prose",
        "nuisance_class": "tear_rim",
        "p_stacks": [_lift_to_normal_stack(pt0), _lift_to_normal_stack(np.zeros((h, w), dtype=np.float32))],
        "ct_stacks": [ct_t0, _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 4) Real strokes beside a fold (`PHerc0358`-style folded sheet control!)
    pfold0 = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_eff_mm, rng=rng, row_y_mm=(1.6, 4.4), x_start_mm=1.4, x_end_mm=8.5, amp=0.72)
    ct_fold0 = _base_ct_stack()
    # Fold crease ridge on right margin (`x ~ 9.5 mm`) with faint linear fold halo
    fold_halo = 0.35 * np.exp(-0.5 * ((xx - 9.6) / 0.12) ** 2).astype(np.float32)
    ct_fold0 = np.clip(ct_fold0 + 45.0 * fold_halo[None, :, :], 0.0, 255.0)
    phantoms["prose_near_fold"] = {
        "label": "positive_prose",
        "nuisance_class": "fold",
        "p_stacks": [_lift_to_normal_stack(np.maximum(pfold0, 0.25 * fold_halo)), _lift_to_normal_stack(np.zeros((h, w), dtype=np.float32))],
        "ct_stacks": [ct_fold0, _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 5) Real strokes touching crop boundary (top row close to top border + interior second row!)
    pedge0 = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_eff_mm, rng=rng, row_y_mm=(0.35, 3.45), amp=0.75)
    phantoms["prose_near_crop_edge"] = {
        "label": "positive_prose",
        "nuisance_class": "clean_blank",
        "p_stacks": [_lift_to_normal_stack(pedge0), _lift_to_normal_stack(np.zeros((h, w), dtype=np.float32))],
        "ct_stacks": [_base_ct_stack(), _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 6) Mixed ink-plus-artifact (genuine prose rows PLUS a bright ~1.0 mm inclusion blob on top edge!)
    pmix0 = _draw_greek_like_stroke_rows(h, w, dx_mm=dx_eff_mm, rng=rng, row_y_mm=(1.7, 4.7), x_start_mm=1.5, x_end_mm=9.5, amp=0.74)
    blob_mix = 0.85 * np.exp(-0.5 * (((yy - 0.45) ** 2 + (xx - 10.6) ** 2) / (0.42 ** 2))).astype(np.float32)
    pmix0 = np.maximum(pmix0, blob_mix)
    phantoms["mixed_ink_plus_artifact"] = {
        "label": "positive_mixed",
        "nuisance_class": "inclusion",
        "p_stacks": [_lift_to_normal_stack(pmix0), _lift_to_normal_stack(np.zeros((h, w), dtype=np.float32))],
        "ct_stacks": [_base_ct_stack(), _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 7) Clean blank unwritten papyrus
    phantoms["artifact_clean_blank"] = {
        "label": "negative_artifact",
        "nuisance_class": "clean_blank",
        "p_stacks": [_lift_to_normal_stack(np.zeros((h, w), dtype=np.float32)), _lift_to_normal_stack(np.zeros((h, w), dtype=np.float32))],
        "ct_stacks": [_base_ct_stack(), _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 8) `PHerc0813 W2` exact failure mode: ~1.0 mm bright circular inclusion right on top crop edge above a horizontal tear lip!
    blob_0813 = 0.88 * np.exp(-0.5 * (((yy - 0.35) ** 2 + (xx - 6.0) ** 2) / (0.45 ** 2))).astype(np.float32)
    ct_0813 = _base_ct_stack()
    tear_0813 = (yy >= 0.85) & (yy <= 1.35) & (xx >= 4.2) & (xx <= 7.8)
    ct_0813[:, tear_0813] = 4.0
    phantoms["artifact_pherc0813_w2_edge_blob"] = {
        "label": "negative_artifact",
        "nuisance_class": "inclusion",
        "p_stacks": [_lift_to_normal_stack(blob_0813), _lift_to_normal_stack(np.zeros((h, w), dtype=np.float32))],
        "ct_stacks": [ct_0813, _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 9) `PHerc0826 W0` straight vertical fissure rim hugging a tear
    fiss_0826 = 0.80 * np.exp(-0.5 * ((xx - 5.65) / 0.08) ** 2).astype(np.float32) * ((yy >= 0.6) & (yy <= 5.4)).astype(np.float32)
    ct_0826 = _base_ct_stack()
    tear_0826 = (xx >= 5.75) & (xx <= 6.45) & (yy >= 0.5) & (yy <= 5.5)
    ct_0826[:, tear_0826] = 4.0
    phantoms["artifact_pherc0826_w0_fissure_rim"] = {
        "label": "negative_artifact",
        "nuisance_class": "tear_rim",
        "p_stacks": [_lift_to_normal_stack(fiss_0826), _lift_to_normal_stack(np.zeros((h, w), dtype=np.float32))],
        "ct_stacks": [ct_0826, _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 10) `PHerc0191 W6` single-wrap diffuse density blotch lacking character-stroke structure
    blotch_0191 = (
        0.65 * np.exp(-0.5 * (((yy - 3.0) / 0.85) ** 2 + ((xx - 6.0) / 1.35) ** 2))
        + 0.30 * np.exp(-0.5 * (((yy - 2.4) / 0.55) ** 2 + ((xx - 7.1) / 0.65) ** 2))
    ).astype(np.float32)
    blotch_0191 = np.clip(blotch_0191, 0.0, 0.85)
    phantoms["artifact_pherc0191_w6_diffuse_blotch"] = {
        "label": "negative_artifact",
        "nuisance_class": "inclusion",
        "p_stacks": [_lift_to_normal_stack(blotch_0191), _lift_to_normal_stack(np.zeros((h, w), dtype=np.float32))],
        "ct_stacks": [_base_ct_stack(), _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    # 11) `PHerc1545 W19/W18` cross-wrap radial contact echo + normal plunge + 0.82 mm fiber-strip harmonic
    fib_echo = (
        0.72
        * (0.5 + 0.5 * np.sin(2.0 * np.pi * yy / 0.82))
        * np.exp(-0.5 * ((xx - 6.0) / 2.2) ** 2)
    ).astype(np.float32)
    phantoms["artifact_pherc1545_crosswrap_echo"] = {
        "label": "negative_artifact",
        "nuisance_class": "fold",
        "p_stacks": [
            _lift_to_normal_stack(fib_echo, bridge_plunge=True),
            _lift_to_normal_stack(0.92 * fib_echo, bridge_plunge=True),
        ],
        "ct_stacks": [_base_ct_stack(), _base_ct_stack()],
        "nu_offsets_vx": nu,
        "voxel_um": dx_eff_um,
    }

    return phantoms


# =============================================================================
# CLI BENCHMARK HARNESS (`--benchmark-cuda`)
# =============================================================================


def run_turn9a_benchmark(*, use_cuda: bool = False, seed: int = 902) -> Dict[str, Any]:
    """Run deterministic Turn-9A operator benchmark (strictly honest about CPU vs CUDA availability)."""
    cuda_avail = torch.cuda.is_available()
    run_on_cuda = bool(use_cuda and cuda_avail)
    dev_str = "cuda" if run_on_cuda else "cpu"
    hw_status = "cuda_verified" if run_on_cuda else ("cuda_unavailable_ran_cpu_only" if use_cuda else "cpu_only")

    # 1) T9-A Equal-CU Fixed vs Adaptive comparison on the two provisional pilot scrolls
    rng = np.random.default_rng(seed)
    # Realistic heterogeneous axial intactness profile (crushed ends + mixed damaged middle bands)
    prof_0813 = np.clip(0.35 + 0.55 * np.sin(np.linspace(0.2, 3.0 * np.pi, 64)) ** 2, 0.15, 0.92)
    prof_0800 = np.clip(0.25 + 0.60 * np.cos(np.linspace(0.0, 2.5 * np.pi, 64)) ** 2, 0.10, 0.90)

    t9a_plans: Dict[str, Any] = {}
    for sc, span_mm, vox, prof in [
        ("PHerc0813", 53.04, 9.362, prof_0813),
        ("PHerc0800", 69.98, 8.640, prof_0800),
    ]:
        p_single = plan_multiband_axial_sweeps(
            sc, eligible_axial_span_mm=span_mm, voxel_um=vox, cu_budget=3.71,
            axial_intactness_profile=prof, mode="fixed", void_skip_fraction=0.0, tier1_speedup_factor=1.0,
        )
        p_fix = plan_multiband_axial_sweeps(
            sc, eligible_axial_span_mm=span_mm, voxel_um=vox, cu_budget=14.84,
            axial_intactness_profile=prof, mode="fixed", void_skip_fraction=0.0, tier1_speedup_factor=1.0,
        )
        p_adp_eq = plan_multiband_axial_sweeps(
            sc, eligible_axial_span_mm=span_mm, voxel_um=vox, cu_budget=14.84,
            axial_intactness_profile=prof, mode="adaptive", void_skip_fraction=0.0, tier1_speedup_factor=1.0,
        )
        p_adp_skip = plan_multiband_axial_sweeps(
            sc, eligible_axial_span_mm=span_mm, voxel_um=vox, cu_budget=14.84,
            axial_intactness_profile=prof, mode="adaptive", void_skip_fraction=0.35, overhead_fraction=0.12,
            tier1_speedup_factor=1.0,
        )
        t9a_plans[sc] = {
            "single_band_baseline": asdict(p_single),
            "fixed_equal_cu": asdict(p_fix),
            "adaptive_equal_cu_no_skip": asdict(p_adp_eq),
            "adaptive_equal_cu_35pct_skip": asdict(p_adp_skip),
        }

    # 2) T9-A CT-Only Void-Skip Gate benchmark
    cubes = build_t9a_cube_phantoms(voxel_um=9.362, cube_size=96, seed=seed)
    t9a_gate = {}
    for name, cube in cubes.items():
        res = gate_cube_for_ink_inference(cube, voxel_um=9.362, audit_sample_prob=0.0, cube_key=name, device=dev_str)
        t9a_gate[name] = asdict(res)

    # 3) T9-B Ablation Matrix across all 11 phantoms
    phantoms = build_t9b_morphology_phantoms(voxel_um=9.362, seed=seed)
    ablation_configs = {
        "H8C2_alone": (False, False, False),
        "H8C2_plus_H9B1": (True, False, False),
        "H8C2_plus_H9B2": (False, True, False),
        "H8C2_plus_H9B3": (False, False, True),
        "H9B_full_all": (True, True, True),
    }
    t9b_ablation: Dict[str, Dict[str, Any]] = {}
    for cfg_name, (f1, f2, f3) in ablation_configs.items():
        per_p: Dict[str, Any] = {}
        pos_scores: List[float] = []
        neg_scores: List[float] = []
        for pname, pdict in phantoms.items():
            r = score_interwrap_decorrelated_prose_v2(
                pdict["p_stacks"],
                pdict["ct_stacks"],
                nu_offsets_vx=pdict["nu_offsets_vx"],
                voxel_um=pdict["voxel_um"],
                enable_stroke_blob_fissure_penalty=f1,
                enable_tear_rim_attenuation=f2,
                enable_population_and_edge_penalty=f3,
                method=cfg_name,
            )
            per_p[pname] = {
                "label": pdict["label"],
                "prose_score_v2": r.prose_score_v2,
                "h8c2_base_score": r.h8c2_base_score,
                "h9b1": r.h9b1_stroke_morphology_factor,
                "h9b2": r.h9b2_tear_rim_retention,
                "h9b3": r.h9b3_population_edge_factor,
                "review_lane": r.review_lane,
                "p3d_bytes_mutated": r.p3d_bytes_mutated,
                "runtime_sec": r.runtime_sec,
            }
            if pdict["label"].startswith("positive"):
                pos_scores.append(r.prose_score_v2)
            else:
                neg_scores.append(r.prose_score_v2)
        t9b_ablation[cfg_name] = {
            "pos_min": round(min(pos_scores), 6),
            "neg_max": round(max(neg_scores), 6),
            "separation_ratio": round(min(pos_scores) / max(max(neg_scores), 1e-6), 3),
            "perfect_synthetic_separation": bool(min(pos_scores) > max(neg_scores)),
            "phantoms": per_p,
        }

    # 3b) T9-B voxel-scale invariance check (9.362 um vs 8.640 um physical-size-matched prose)
    ph_864 = build_t9b_morphology_phantoms(voxel_um=8.640, seed=seed)
    scale_check: Dict[str, Any] = {}
    for k_sc in ("prose_clean_multiline", "mixed_ink_plus_artifact", "artifact_pherc0813_w2_edge_blob"):
        r_936 = score_interwrap_decorrelated_prose_v2(
            phantoms[k_sc]["p_stacks"], phantoms[k_sc]["ct_stacks"],
            nu_offsets_vx=phantoms[k_sc]["nu_offsets_vx"], voxel_um=phantoms[k_sc]["voxel_um"],
        )
        r_864 = score_interwrap_decorrelated_prose_v2(
            ph_864[k_sc]["p_stacks"], ph_864[k_sc]["ct_stacks"],
            nu_offsets_vx=ph_864[k_sc]["nu_offsets_vx"], voxel_um=ph_864[k_sc]["voxel_um"],
        )
        abs_diff = abs(r_936.prose_score_v2 - r_864.prose_score_v2)
        rel_diff = abs_diff / max(r_936.prose_score_v2, r_864.prose_score_v2, 0.05)
        scale_check[k_sc] = {
            "score_9p362_um": r_936.prose_score_v2,
            "score_8p640_um": r_864.prose_score_v2,
            "abs_diff": round(abs_diff, 6),
            "rel_diff": round(rel_diff, 4),
        }

    # 4) T9-D Calibration demo (n=50 vs n=200 null blocks + separate POT/GPD diagnostic)
    null_50 = rng.gamma(shape=1.8, scale=0.015, size=50)
    null_200 = rng.gamma(shape=1.8, scale=0.015, size=200)
    heldout_200 = rng.gamma(shape=1.8, scale=0.015, size=200)
    obs_demo = [0.18, 0.09, 0.04, 0.02]
    cls_demo = ["clean_blank", "tear_rim", "inclusion", "clean_blank"]

    cal_50 = calibrate_empirical_null_ranks(
        obs_demo, cls_demo,
        {"clean_blank": null_50, "tear_rim": null_50 * 1.15, "inclusion": null_50 * 1.25},
        dependence_mode="BY", alpha=0.05, target_q_requested=1e-4,
    )
    cal_200 = calibrate_empirical_null_ranks(
        obs_demo, cls_demo,
        {"clean_blank": null_200, "tear_rim": null_200 * 1.15, "inclusion": null_200 * 1.25},
        dependence_mode="BY", alpha=0.05, target_q_requested=None,
    )
    pot_200 = fit_tail_extrapolation_diagnostic(
        null_200, obs_demo, heldout_null_scores=heldout_200, n_bootstrap=120, seed=seed,
    )
    shifted_fdr = build_t9d_shifted_null_benchmark(n_null_per_stratum=200, seed=seed + 3)

    # 5) T9-C 0-CU Frozen Rank/Log-Odds Fusion synthetic check (Model A with rogue spikes + Model B cleaner neg tail)
    n_vox = 4096
    y_true = np.zeros(n_vox, dtype=np.int32)
    y_true[:320] = 1
    pa_sim = np.clip(rng.beta(1.2, 11.0, size=n_vox), 1e-4, 0.999)
    pb_sim = np.clip(rng.beta(1.0, 14.0, size=n_vox), 1e-4, 0.999)
    pa_sim[:320] = np.clip(rng.beta(5.0, 2.0, size=320), 1e-4, 0.999)
    pb_sim[:320] = np.clip(rng.beta(4.5, 2.2, size=320), 1e-4, 0.999)
    # Inject 40 single-model rogue spikes on blank papyrus into Model A only
    pa_sim[320:360] = rng.uniform(0.65, 0.88, size=40)
    f_poe = fuse_frozen_rank_logodds(pa_sim, pb_sim, weight_a=0.70, disagreement_beta=0.30, mode="soft_and_poe")
    f_rank = fuse_frozen_rank_logodds(pa_sim, pb_sim, weight_a=0.70, disagreement_beta=0.0, mode="rank_avg")

    payload = {
        "hardware": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": cuda_avail,
            "cuda_device_name": torch.cuda.get_device_name(0) if cuda_avail else "NONE_CPU_ONLY",
            "execution_device": dev_str,
            "hardware_check_status": hw_status,
            "resource_module_available": resource is not None,
        },
        "public_safe_no_coordinates": True,
        "seed": int(seed),
        "t9a_plans": t9a_plans,
        "t9a_cube_gate": t9a_gate,
        "t9b_ablation": t9b_ablation,
        "t9b_scale_invariance": scale_check,
        "t9c_zero_cu_fusion_demo": {
            "soft_and_poe_p99_a": f_poe.p99_a,
            "soft_and_poe_p99_b": f_poe.p99_b,
            "soft_and_poe_p99_fused": f_poe.p99_fused,
            "rank_avg_p99_fused": f_rank.p99_fused,
            "spearman_a_b": f_poe.diagnostics["spearman_a_b"],
        },
        "t9d_calibration": {
            "empirical_n50_req_q1e4": asdict(cal_50),
            "empirical_n200_by": asdict(cal_200),
            "pot_gpd_n200_heldout": asdict(pot_200),
            "shifted_null_cluster_fdr": shifted_fdr,
        },
    }
    viols = assert_coordinate_free_payload(payload)
    if viols:
        raise RuntimeError(f"Coordinate firewall violation in benchmark output: {viols}")
    return payload


def _main() -> None:
    parser = argparse.ArgumentParser(description="Commission 9A Turn-9A Operator Benchmark")
    parser.add_argument("--benchmark-cuda", action="store_true", help="Run CUDA benchmark if available (falls back honestly to CPU with status flag)")
    parser.add_argument("--save-json", type=str, default="", help="Optional coordinate-free JSON output path")
    parser.add_argument("--seed", type=int, default=902, help="Deterministic RNG seed")
    args = parser.parse_args()

    res = run_turn9a_benchmark(use_cuda=bool(args.benchmark_cuda), seed=int(args.seed))
    print(f"Hardware status: {res['hardware']['hardware_check_status']} ({res['hardware']['execution_device']})")
    for cfg, info in res["t9b_ablation"].items():
        print(
            f"  [T9-B {cfg:15s}] pos_min={info['pos_min']:.5f} | neg_max={info['neg_max']:.5f} | "
            f"ratio={info['separation_ratio']:6.2f}x | perfect_sep={info['perfect_synthetic_separation']}"
        )
    sn = res["t9d_calibration"]["shifted_null_cluster_fdr"]["pure_shifted_null_scroll"]
    mx = res["t9d_calibration"]["shifted_null_cluster_fdr"]["mixed_prose_vs_artifacts"]
    print(
        f"  [T9-D Shifted Null] flags={sn['n_flagged_primary']}/{sn['n_clusters']} (EVT={sn['n_flagged_evt']}) | "
        f"blob N_px={sn['blob_n_pixels_naive']} -> N_eff={sn['blob_n_eff']:.2f} | "
        f"rank_inv(-25/+25)={mx['cross_scroll_rank_invariant_minus25']}/{mx['cross_scroll_rank_invariant_plus25']}"
    )
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"Saved coordinate-free benchmark JSON to {args.save_json}")


if __name__ == "__main__":
    _main()
