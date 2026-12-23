"""Round 10.1 Track 1 — Isolated `B1` Correspondence Controls & `B2` `2 × 2` Tournament.

All physical scales, gating criteria, and safety budgets are FROZEN at module top
before any real-CT development evaluation. Zero `B3` correlations, zero neural scores,
zero `A3`/`A4`/`D` couplings enter any `B2` decision.

Partition discipline: `DEVELOPMENT_HISTORICAL_EXPOSED_ONLY` (development diagnostics only).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab.round10_integration import (
    _bilinear_interp_strict_2d,
    compose_registered_neighbor_coords_uv,
    project_neighbor_to_target_physical_grid,
)

# =============================================================================
# PRE-DECLARED FROZEN PHYSICAL CONSTANTS (Declared before reading real results)
# =============================================================================

DOG_SIGMA_FINE_UM: float = 12.0
DOG_SIGMA_COARSE_UM: float = 75.0
DOG_TRUNCATE: float = 3.0
DOG_MIN_WEIGHT_FINE: float = 0.50
DOG_MIN_WEIGHT_COARSE: float = 0.35

B2_SEARCH_RADIUS_UM: float = 250.0
B2_MIN_JOINT_PX: int = 64
B2_MIN_SUB_PX: int = 32
B2_MIN_PEAK_ZNCC: float = 0.18
B2_MIN_HELDOUT_ZNCC: float = 0.15
B2_MIN_PEAK_MARGIN: float = 0.06
B2_CYCLE_TOL_UM: float = 40.0
B2_FIT_STABILITY_TOL_UM: float = 20.0

MAIN_LOBE_MAX_RADIUS_UM: float = 36.0
MAIN_LOBE_REL_FRAC: float = 0.50
MAIN_LOBE_MAX_DROP: float = 0.12
TOP_PLATEAU_DROP: float = 0.04
BROAD_FLAT_TOP_RADIUS_UM: float = 24.0
MAX_LOBE_ASPECT_RATIO: float = 3.0
MIN_PEAK_CURVATURE: float = 0.004
TIED_MODE_EPS: float = 1e-6

SYNTH_TRUTH_TOL_UM: float = 25.0
SYNTH_MAX_ACCEPTED_WRONG_RATE: float = 0.02
SYNTH_MAX_MEDIAN_ERR_UM: float = 10.0

B2_ARMS: Tuple[str, ...] = (
    "Raw_CT+Legacy_3px",
    "Raw_CT+Distinct_Outside_Lobe",
    "MaskNorm_DoG+Legacy_3px",
    "MaskNorm_DoG+Distinct_Outside_Lobe",
)

FROZEN_ROUND10_1_CONSTANTS: dict[str, Any] = {
    "dog_sigma_fine_um": DOG_SIGMA_FINE_UM,
    "dog_sigma_coarse_um": DOG_SIGMA_COARSE_UM,
    "dog_truncate": DOG_TRUNCATE,
    "dog_min_weight_fine": DOG_MIN_WEIGHT_FINE,
    "dog_min_weight_coarse": DOG_MIN_WEIGHT_COARSE,
    "b2_search_radius_um": B2_SEARCH_RADIUS_UM,
    "b2_min_joint_px": B2_MIN_JOINT_PX,
    "b2_min_sub_px": B2_MIN_SUB_PX,
    "b2_min_peak_zncc": B2_MIN_PEAK_ZNCC,
    "b2_min_heldout_zncc": B2_MIN_HELDOUT_ZNCC,
    "b2_min_peak_margin": B2_MIN_PEAK_MARGIN,
    "b2_cycle_tol_um": B2_CYCLE_TOL_UM,
    "b2_fit_stability_tol_um": B2_FIT_STABILITY_TOL_UM,
    "main_lobe_max_radius_um": MAIN_LOBE_MAX_RADIUS_UM,
    "main_lobe_rel_frac": MAIN_LOBE_REL_FRAC,
    "main_lobe_max_drop": MAIN_LOBE_MAX_DROP,
    "top_plateau_drop": TOP_PLATEAU_DROP,
    "broad_flat_top_radius_um": BROAD_FLAT_TOP_RADIUS_UM,
    "max_lobe_aspect_ratio": MAX_LOBE_ASPECT_RATIO,
    "min_peak_curvature": MIN_PEAK_CURVATURE,
    "tied_mode_eps": TIED_MODE_EPS,
    "synth_truth_tol_um": SYNTH_TRUTH_TOL_UM,
    "synth_max_accepted_wrong_rate": SYNTH_MAX_ACCEPTED_WRONG_RATE,
    "synth_max_median_err_um": SYNTH_MAX_MEDIAN_ERR_UM,
    "peak_connectivity": 8,
    "main_lobe_definition": "8-neighbor steepest-ascent watershed basin to global peak within r_cap_px union 3x3",
    "plateau_handling": "8-connected flat local-max plateau collapsed to highest/centroid representative",
    "boundary_policy": "border lag or orthogonal NaN neighbor flagged boundary_truncated_peak",
}


# =============================================================================
# 1. MASK-NORMALIZED DIFFERENCE OF GAUSSIANS
# =============================================================================


def compute_mask_normalized_dog_2d(
    img: np.ndarray,
    mask: np.ndarray,
    pitch_um: float,
    *,
    sigma_fine_um: float = DOG_SIGMA_FINE_UM,
    sigma_coarse_um: float = DOG_SIGMA_COARSE_UM,
    truncate: float = DOG_TRUNCATE,
    min_weight_fine: float = DOG_MIN_WEIGHT_FINE,
    min_weight_coarse: float = DOG_MIN_WEIGHT_COARSE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize each Gaussian scale independently by its own filtered valid mask."""
    arr = np.asarray(img, dtype=np.float64)
    m = np.asarray(mask, dtype=bool) & np.isfinite(arr)
    if not np.any(m):
        return np.full(arr.shape, np.nan, dtype=np.float64), np.zeros(arr.shape, dtype=bool)

    sig_f = float(sigma_fine_um) / float(pitch_um)
    sig_c = float(sigma_coarse_um) / float(pitch_um)
    mf = m.astype(np.float64)
    vals = np.where(m, arr, 0.0)

    num_f = ndi.gaussian_filter(vals, sigma=sig_f, mode="constant", cval=0.0, truncate=truncate)
    den_f = ndi.gaussian_filter(mf, sigma=sig_f, mode="constant", cval=0.0, truncate=truncate)
    num_c = ndi.gaussian_filter(vals, sigma=sig_c, mode="constant", cval=0.0, truncate=truncate)
    den_c = ndi.gaussian_filter(mf, sigma=sig_c, mode="constant", cval=0.0, truncate=truncate)

    valid_dog = m & (den_f >= float(min_weight_fine)) & (den_c >= float(min_weight_coarse))
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if np.any(valid_dog):
        out[valid_dog] = (num_f[valid_dog] / den_f[valid_dog]) - (num_c[valid_dog] / den_c[valid_dog])
    return out, valid_dog


# =============================================================================
# 2. SHARED-SCORE-SURFACE B2 2×2 EVALUATOR
# =============================================================================


def _line_saddle_value(z_grid: np.ndarray, p0: Tuple[int, int], p1: Tuple[int, int]) -> Optional[float]:
    steps = max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))
    if steps == 0:
        return float(z_grid[p0]) if np.isfinite(z_grid[p0]) else None
    us = np.rint(np.linspace(p0[0], p1[0], steps + 1)).astype(np.int64)
    vs = np.rint(np.linspace(p0[1], p1[1], steps + 1)).astype(np.int64)
    vals = z_grid[us, vs]
    fin = np.isfinite(vals)
    if not np.any(fin):
        return None
    return float(np.min(vals[fin]))


def _find_outside_local_maxima_8conn(
    z_full: np.ndarray,
    main_lobe_mask: np.ndarray,
) -> list[Tuple[int, int, float]]:
    """Find distinct 8-connected local maxima (including plateaus) strictly outside `main_lobe_mask`."""
    hu, hv = z_full.shape
    fin = np.isfinite(z_full)
    if not np.any(fin & (~main_lobe_mask)):
        return []
    z_neg = np.where(fin, z_full, -np.inf)
    # Compare against ALL 8-neighbors on z_full (including main_lobe_mask) so main-lobe flanks are NOT maxima
    max_nb = ndi.maximum_filter(z_neg, size=3, mode="constant", cval=-np.inf)
    is_lm = fin & (~main_lobe_mask) & (z_neg >= max_nb - 1e-12)
    if not np.any(is_lm):
        return []
    struct8 = np.ones((3, 3), dtype=int)
    lbl, n_cc = ndi.label(is_lm, structure=struct8)
    peaks: list[Tuple[int, int, float]] = []
    for cid in range(1, n_cc + 1):
        cu, cv = np.where(lbl == cid)
        vals = z_full[cu, cv]
        best_i = int(np.argmax(vals))
        peaks.append((int(cu[best_i]), int(cv[best_i]), float(vals[best_i])))
    peaks.sort(key=lambda t: (-t[2], t[0], t[1]))
    return peaks


def evaluate_b2_score_surface_both_peak_rules(
    img_a: np.ndarray,
    mask_a: np.ndarray,
    img_b: np.ndarray,
    mask_b: np.ndarray,
    pitch_um: float,
    *,
    search_radius_um: float = B2_SEARCH_RADIUS_UM,
    min_joint_pixels: int = B2_MIN_JOINT_PX,
    cycle_tolerance_um: float = B2_CYCLE_TOL_UM,
    ct_corr_sensitivity: float = 0.10,
    min_peak_margin: float = B2_MIN_PEAK_MARGIN,
    precomputed_prefix: str = "Raw_CT",
) -> dict[str, Any]:
    """Compute CT ZNCC score surfaces ONCE and evaluate both `Legacy_3px` and `Distinct_Outside_Lobe`."""
    h, w = img_a.shape
    max_lag = int(math.ceil(search_radius_um / pitch_um))
    eff_max_lag_u = min(max_lag, max(1, h // 2 - 2))
    eff_max_lag_v = min(max_lag, max(1, w // 2 - 2))

    uu, vv = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    tile_size = max(4, min(12, min(h, w) // 6))
    checker_even = (((uu // tile_size) + (vv // tile_size)) % 2) == 0
    checker_odd = ~checker_even

    ma = np.asarray(mask_a, dtype=bool) & np.isfinite(img_a)
    mb = np.asarray(mask_b, dtype=bool) & np.isfinite(img_b)
    ia = np.where(ma, np.asarray(img_a, dtype=np.float64), 0.0)
    ib = np.where(mb, np.asarray(img_b, dtype=np.float64), 0.0)

    fit_mask_a = ma & checker_even
    heldout_mask_a = ma & checker_odd
    rev_fit_mask_b = mb & checker_odd
    min_sub = max(24, min_joint_pixels // 2)

    z_full, n_full, lu, lv = op10a._masked_zncc_shift_grid(
        ia, ma, ib, mb, eff_max_lag_u, eff_max_lag_v, min_joint_pixels=min_joint_pixels
    )
    z_fwd, n_fwd, lu_f, lv_f = op10a._masked_zncc_shift_grid(
        ia, fit_mask_a, ib, mb, eff_max_lag_u, eff_max_lag_v, min_joint_pixels=min_sub
    )
    z_rev, n_rev, lu_r, lv_r = op10a._masked_zncc_shift_grid(
        ib, rev_fit_mask_b, ia, ma, eff_max_lag_u, eff_max_lag_v, min_joint_pixels=min_sub
    )

    fin_full = np.isfinite(z_full)
    surface_stats = {
        "preprocessing": precomputed_prefix,
        "tile_size_px": int(tile_size),
        "effective_lag_bounds_px": [int(eff_max_lag_u), int(eff_max_lag_v)],
        "lag_search_size": int(z_full.size),
        "n_valid_lags": int(np.sum(fin_full)),
        "overlap_px_min": int(np.min(n_full[fin_full])) if np.any(fin_full) else 0,
        "overlap_px_median": float(np.median(n_full[fin_full])) if np.any(fin_full) else 0.0,
        "overlap_px_at_peak": None,
    }

    def _insuff_dict(rule_name: str) -> dict[str, Any]:
        return {
            "arm": f"{precomputed_prefix}+{rule_name}",
            "preprocessing": precomputed_prefix,
            "peak_rule": rule_name,
            "ct_only": True,
            "identifiable": False,
            "status": "insufficient_joint_support",
            "reasons": ["insufficient_joint_support"],
            "applied_shift_uv_px": None,
            "fitted_shift_uv_px": None,
            "full_grid_shift_uv_px": None,
            "reverse_tile_shift_uv_px": None,
            "cycle_error_um": None,
            "fit_stability_um": None,
            "peak_zncc": None,
            "second_peak_zncc": None,
            "peak_margin": None,
            "peak_curvature_min": None,
            "heldout_zncc": None,
            "heldout_zncc_full_fit": None,
            "heldout_rmse_z": None,
            "joint_support_px": 0,
            "runner_up_disp_um": None,
            "z_saddle": None,
            "runner_up_prominence": None,
            "lobe_area_px": None,
            "lobe_equiv_radius_um": None,
            "edge_censored": None,
            "tied_modes": None,
            "broad_flat_peak": None,
            "missing_competitor_field": None,
            "same_lobe_fwd_vs_full": None,
        }

    if (not np.any(fin_full)) or (not np.any(np.isfinite(z_fwd))) or (not np.any(np.isfinite(z_rev))):
        return {
            "score_surface_stats": surface_stats,
            "legacy_3px": _insuff_dict("Legacy_3px"),
            "distinct_outside_lobe": _insuff_dict("Distinct_Outside_Lobe"),
        }

    iu_f, iv_f = np.unravel_index(int(np.nanargmax(z_fwd)), z_fwd.shape)
    du_f_sub, dv_f_sub, _ = op10a._subpixel_quadratic_refine(z_fwd, int(iu_f), int(iv_f))
    s_fwd = np.array([float(lu_f[iu_f]) + du_f_sub, float(lv_f[iv_f]) + dv_f_sub], dtype=np.float64)

    iu_r, iv_r = np.unravel_index(int(np.nanargmax(z_rev)), z_rev.shape)
    du_r_sub, dv_r_sub, _ = op10a._subpixel_quadratic_refine(z_rev, int(iu_r), int(iv_r))
    s_rev = np.array([float(lu_r[iu_r]) + du_r_sub, float(lv_r[iv_r]) + dv_r_sub], dtype=np.float64)

    iu_all, iv_all = np.unravel_index(int(np.nanargmax(z_full)), z_full.shape)
    peak_zncc = float(z_full[iu_all, iv_all])
    du_all_sub, dv_all_sub, curv_all = op10a._subpixel_quadratic_refine(z_full, int(iu_all), int(iv_all))
    s_full = np.array([float(lu[iu_all]) + du_all_sub, float(lv[iv_all]) + dv_all_sub], dtype=np.float64)
    joint_px = int(n_full[iu_all, iv_all])
    surface_stats["overlap_px_at_peak"] = joint_px

    cycle_err_um = float(np.linalg.norm(s_fwd + s_rev) * pitch_um)
    fit_stability_um = float(np.linalg.norm(s_fwd - s_full) * pitch_um)
    heldout_zncc, n_heldout, heldout_rmse_z = op10a._evaluate_shifted_zncc(
        ia, heldout_mask_a, ib, mb, float(s_fwd[0]), float(s_fwd[1]), min_joint_pixels=max(16, min_sub // 2)
    )
    heldout_zncc_full_fit, _, _ = op10a._evaluate_shifted_zncc(
        ia, heldout_mask_a, ib, mb, float(s_full[0]), float(s_full[1]), min_joint_pixels=max(16, min_sub // 2)
    )

    # --- Rule 1: Exact Legacy 3-px exclusion parity ---
    gu, gv = np.meshgrid(np.arange(z_full.shape[0]), np.arange(z_full.shape[1]), indexing="ij")
    far_mask = (np.hypot(gu - iu_all, gv - iv_all) >= 3.0) & fin_full
    sec_leg = float(np.max(z_full[far_mask])) if np.any(far_mask) else float("nan")
    mar_leg = float(peak_zncc - sec_leg) if np.isfinite(sec_leg) else float("nan")
    reasons_leg: list[str] = []
    if heldout_zncc is None or heldout_zncc < max(ct_corr_sensitivity, B2_MIN_HELDOUT_ZNCC):
        reasons_leg.append("weak_heldout_ct_correlation")
    if peak_zncc < max(ct_corr_sensitivity, B2_MIN_PEAK_ZNCC):
        reasons_leg.append("weak_peak_ct_correlation")
    if not np.isfinite(mar_leg) or mar_leg < min_peak_margin:
        reasons_leg.append("ambiguous_or_periodic_secondary_peak")
    if cycle_err_um > cycle_tolerance_um:
        reasons_leg.append("true_inverse_cycle_inconsistent")
    if fit_stability_um > 0.5 * cycle_tolerance_um:
        reasons_leg.append("unstable_split_tile_shift")
    id_leg = len(reasons_leg) == 0

    legacy_out = {
        "arm": f"{precomputed_prefix}+Legacy_3px",
        "preprocessing": precomputed_prefix,
        "peak_rule": "Legacy_3px",
        "ct_only": True,
        "identifiable": id_leg,
        "status": "identifiable_ct_registration" if id_leg else "+".join(reasons_leg),
        "reasons": reasons_leg,
        "applied_shift_uv_px": s_fwd.tolist() if id_leg else None,
        "fitted_shift_uv_px": s_fwd.tolist(),
        "full_grid_shift_uv_px": s_full.tolist(),
        "reverse_tile_shift_uv_px": s_rev.tolist(),
        "cycle_error_um": round(cycle_err_um, 4),
        "fit_stability_um": round(fit_stability_um, 4),
        "peak_zncc": round(peak_zncc, 6),
        "second_peak_zncc": None if not np.isfinite(sec_leg) else round(sec_leg, 6),
        "peak_margin": None if not np.isfinite(mar_leg) else round(mar_leg, 6),
        "peak_curvature_min": round(curv_all, 6),
        "heldout_zncc": None if heldout_zncc is None else round(heldout_zncc, 6),
        "heldout_zncc_full_fit": None if heldout_zncc_full_fit is None else round(heldout_zncc_full_fit, 6),
        "heldout_rmse_z": None if heldout_rmse_z is None else round(heldout_rmse_z, 6),
        "heldout_joint_px": int(n_heldout),
        "joint_support_px": joint_px,
    }

    # --- Rule 2: Distinct Local Maxima Outside Connected Main Lobe ---
    hu, hv = z_full.shape
    on_border = iu_all == 0 or iu_all == hu - 1 or iv_all == 0 or iv_all == hv - 1
    ortho_nan = False
    for du_o, dv_o in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nu_o, nv_o = iu_all + du_o, iv_all + dv_o
        if 0 <= nu_o < hu and 0 <= nv_o < hv and (not np.isfinite(z_full[nu_o, nv_o])):
            ortho_nan = True
    edge_censored = bool(on_border or ortho_nan)

    outside_3x3 = (np.maximum(np.abs(gu - iu_all), np.abs(gv - iv_all)) > 1) & fin_full
    tied_modes = bool(np.any(z_full[outside_3x3] >= peak_zncc - TIED_MODE_EPS)) if np.any(outside_3x3) else False

    lobe_thr = max(MAIN_LOBE_REL_FRAC * peak_zncc, peak_zncc - MAIN_LOBE_MAX_DROP)
    r_cap_px = max(3.0, MAIN_LOBE_MAX_RADIUS_UM / float(pitch_um))
    dist_pk = np.hypot(gu - iu_all, gv - iv_all)
    cand_lobe = fin_full & (z_full >= lobe_thr) & (dist_pk <= r_cap_px)

    # 8-neighbor steepest-ascent watershed basin membership (never crosses a saddle/valley)
    max_steps = int(math.ceil(r_cap_px)) + 4
    main_lobe_mask = (np.maximum(np.abs(gu - iu_all), np.abs(gv - iv_all)) <= 1) & fin_full
    pk_u, pk_v = int(iu_all), int(iv_all)
    cand_us, cand_vs = np.where(cand_lobe & (~main_lobe_mask))
    for u0, v0 in zip(cand_us.tolist(), cand_vs.tolist()):
        cu, cv = u0, v0
        reached = False
        for _ in range(max_steps):
            if cu == pk_u and cv == pk_v:
                reached = True
                break
            best_u, best_v = cu, cv
            best_val = float(z_full[cu, cv])
            best_d2 = (cu - pk_u) ** 2 + (cv - pk_v) ** 2
            for du_s in (-1, 0, 1):
                for dv_s in (-1, 0, 1):
                    if du_s == 0 and dv_s == 0:
                        continue
                    nu, nv = cu + du_s, cv + dv_s
                    if 0 <= nu < hu and 0 <= nv < hv and fin_full[nu, nv]:
                        zv = float(z_full[nu, nv])
                        d2 = (nu - pk_u) ** 2 + (nv - pk_v) ** 2
                        if zv > best_val + 1e-12 or (abs(zv - best_val) <= 1e-12 and d2 < best_d2):
                            best_val = zv
                            best_d2 = d2
                            best_u, best_v = nu, nv
            if best_u == cu and best_v == cv:
                break
            cu, cv = best_u, best_v
        if reached or (cu == pk_u and cv == pk_v):
            main_lobe_mask[u0, v0] = True

    lobe_area_px = int(np.sum(main_lobe_mask))
    lobe_equiv_radius_um = math.sqrt(lobe_area_px / math.pi) * float(pitch_um)
    top_plateau_mask = main_lobe_mask & (z_full >= peak_zncc - TOP_PLATEAU_DROP)
    top_equiv_radius_um = math.sqrt(int(np.sum(top_plateau_mask)) / math.pi) * float(pitch_um)
    if lobe_area_px >= 9:
        lu_m, lv_m = np.where(main_lobe_mask)
        coords = np.stack([lu_m.astype(np.float64), lv_m.astype(np.float64)], axis=0)
        cov = np.cov(coords)
        evals = np.linalg.eigvalsh(cov)
        lam_min = max(float(evals[0]), 0.0)
        lam_max = max(float(evals[1]), 0.0)
        lobe_aspect_ratio = math.sqrt((lam_max + 1e-6) / (lam_min + 1e-6))
    else:
        lobe_aspect_ratio = 1.0
    broad_flat_peak = bool(
        top_equiv_radius_um > BROAD_FLAT_TOP_RADIUS_UM
        or lobe_aspect_ratio > MAX_LOBE_ASPECT_RATIO
        or curv_all < MIN_PEAK_CURVATURE
    )

    # Check whether s_fwd falls inside the same connected main lobe as s_full
    iu_fn = int(np.rint(s_fwd[0] - float(lu[0])))
    iv_fn = int(np.rint(s_fwd[1] - float(lv[0])))
    in_grid_fn = 0 <= iu_fn < hu and 0 <= iv_fn < hv
    same_lobe_fwd_vs_full = bool(
        in_grid_fn and main_lobe_mask[iu_fn, iv_fn] and fit_stability_um <= B2_FIT_STABILITY_TOL_UM
    )

    lm_peaks = _find_outside_local_maxima_8conn(z_full, main_lobe_mask)
    missing_competitor_field = len(lm_peaks) == 0
    if missing_competitor_field:
        sec_lob: Optional[float] = None
        mar_lob: Optional[float] = None
        run_disp_um: Optional[float] = None
        z_sad: Optional[float] = None
        run_prom: Optional[float] = None
    else:
        iu_2, iv_2, sec_val = lm_peaks[0]
        sec_lob = float(sec_val)
        mar_lob = float(peak_zncc - sec_val)
        run_disp_um = float(math.hypot(iu_2 - iu_all, iv_2 - iv_all) * pitch_um)
        z_sad = _line_saddle_value(z_full, (int(iu_all), int(iv_all)), (iu_2, iv_2))
        run_prom = None if z_sad is None else float(sec_val - z_sad)

    reasons_lob: list[str] = []
    if heldout_zncc is None or heldout_zncc < max(ct_corr_sensitivity, B2_MIN_HELDOUT_ZNCC):
        reasons_lob.append("weak_heldout_ct_correlation")
    if peak_zncc < max(ct_corr_sensitivity, B2_MIN_PEAK_ZNCC):
        reasons_lob.append("weak_peak_ct_correlation")
    if edge_censored:
        reasons_lob.append("boundary_truncated_peak")
    if tied_modes:
        reasons_lob.append("tied_global_modes")
    if broad_flat_peak:
        reasons_lob.append("broad_flat_peak")
    if missing_competitor_field:
        reasons_lob.append("missing_competitor_field")
    elif mar_lob is not None and mar_lob < min_peak_margin:
        reasons_lob.append("ambiguous_or_periodic_secondary_peak")
    if cycle_err_um > cycle_tolerance_um:
        reasons_lob.append("true_inverse_cycle_inconsistent")
    if not same_lobe_fwd_vs_full:
        reasons_lob.append("applied_shift_outside_dominant_lobe")
    if fit_stability_um > 0.5 * cycle_tolerance_um:
        reasons_lob.append("unstable_split_tile_shift")
    id_lob = len(reasons_lob) == 0

    lobe_out = {
        "arm": f"{precomputed_prefix}+Distinct_Outside_Lobe",
        "preprocessing": precomputed_prefix,
        "peak_rule": "Distinct_Outside_Lobe",
        "ct_only": True,
        "identifiable": id_lob,
        "status": "identifiable_ct_registration" if id_lob else "+".join(reasons_lob),
        "reasons": reasons_lob,
        "applied_shift_uv_px": s_fwd.tolist() if id_lob else None,
        "fitted_shift_uv_px": s_fwd.tolist(),
        "full_grid_shift_uv_px": s_full.tolist(),
        "reverse_tile_shift_uv_px": s_rev.tolist(),
        "cycle_error_um": round(cycle_err_um, 4),
        "fit_stability_um": round(fit_stability_um, 4),
        "peak_zncc": round(peak_zncc, 6),
        "second_peak_zncc": None if sec_lob is None else round(sec_lob, 6),
        "peak_margin": None if mar_lob is None else round(mar_lob, 6),
        "peak_curvature_min": round(curv_all, 6),
        "heldout_zncc": None if heldout_zncc is None else round(heldout_zncc, 6),
        "heldout_zncc_full_fit": None if heldout_zncc_full_fit is None else round(heldout_zncc_full_fit, 6),
        "heldout_rmse_z": None if heldout_rmse_z is None else round(heldout_rmse_z, 6),
        "heldout_joint_px": int(n_heldout),
        "joint_support_px": joint_px,
        "n_distinct_outside_maxima": len(lm_peaks),
        "runner_up_disp_um": None if run_disp_um is None else round(run_disp_um, 3),
        "z_saddle": None if z_sad is None else round(z_sad, 6),
        "runner_up_prominence": None if run_prom is None else round(run_prom, 6),
        "lobe_area_px": lobe_area_px,
        "lobe_equiv_radius_um": round(lobe_equiv_radius_um, 3),
        "top_equiv_radius_um": round(top_equiv_radius_um, 3),
        "lobe_aspect_ratio": round(lobe_aspect_ratio, 3),
        "edge_censored": edge_censored,
        "tied_modes": tied_modes,
        "broad_flat_peak": broad_flat_peak,
        "missing_competitor_field": missing_competitor_field,
        "same_lobe_fwd_vs_full": same_lobe_fwd_vs_full,
    }

    return {
        "score_surface_stats": surface_stats,
        "legacy_3px": legacy_out,
        "distinct_outside_lobe": lobe_out,
    }


# =============================================================================
# 3. INDEPENDENT NATIVE A -> B AND B -> A 3D PHYSICAL CYCLE + WITHHELD MOAT
# =============================================================================


def evaluate_native_bidirectional_3d_cycle(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    s_ab_uv_px: Optional[Sequence[float]],
    s_ba_uv_px: Optional[Sequence[float]],
    *,
    use_dog: bool = False,
    img_a_override: Optional[np.ndarray] = None,
    mask_a_override: Optional[np.ndarray] = None,
    img_b_on_a_override: Optional[np.ndarray] = None,
    mask_b_on_a_override: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compose independent native `A -> B` and `B -> A` maps in 3D physical space + disjoint withheld moat."""
    pitch = float(surf_a.pitch_um)
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)

    out: dict[str, Any] = {
        "native_cycle_valid_px": 0,
        "native_cycle_uv_err_median_um": None,
        "native_cycle_uv_err_p95_um": None,
        "native_cycle_3d_err_median_um": None,
        "native_cycle_3d_err_p95_um": None,
        "withheld_split_status": "not_evaluated",
        "withheld_moat_px": int(math.ceil(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / pitch)) + 2),
        "withheld_zncc_disjoint": None,
        "withheld_joint_px": 0,
        "withheld_fit_shift_uv_px": None,
        "withheld_3d_cycle_err_median_um": None,
    }
    if s_ab_uv_px is None or s_ba_uv_px is None:
        out["withheld_split_status"] = "missing_forward_or_reverse_shift"
        return out

    ub_reg, vb_reg, ok_ab = compose_registered_neighbor_coords_uv(
        proj_ab["ub0_map"],
        proj_ab["vb0_map"],
        proj_ab["proj_valid_mask"],
        (float(s_ab_uv_px[0]), float(s_ab_uv_px[1])),
        surf_b.shape_uv,
    )
    ua_rev_map, va_rev_map, ok_ba = compose_registered_neighbor_coords_uv(
        proj_ba["ub0_map"],
        proj_ba["vb0_map"],
        proj_ba["proj_valid_mask"],
        (float(s_ba_uv_px[0]), float(s_ba_uv_px[1])),
        surf_a.shape_uv,
    )

    if np.any(ok_ab) and np.any(ok_ba):
        ua_back, ok_u = _bilinear_interp_strict_2d(ua_rev_map, ok_ba, ub_reg, vb_reg)
        va_back, ok_v = _bilinear_interp_strict_2d(va_rev_map, ok_ba, ub_reg, vb_reg)
        p_back, ok_p = _bilinear_interp_strict_2d(
            ga["mid_pos_zyx"], surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]), ua_back, va_back
        )
        joint_cyc = ok_ab & ok_u & ok_v & ok_p & surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
        n_cyc = int(np.sum(joint_cyc))
        out["native_cycle_valid_px"] = n_cyc
        if n_cyc > 0:
            uu, vv = np.meshgrid(np.arange(surf_a.shape_uv[0], dtype=np.float64), np.arange(surf_a.shape_uv[1], dtype=np.float64), indexing="ij")
            uv_err_um = np.hypot(ua_back[joint_cyc] - uu[joint_cyc], va_back[joint_cyc] - vv[joint_cyc]) * pitch
            p3d_err_um = np.linalg.norm(p_back[joint_cyc] - ga["mid_pos_zyx"][joint_cyc], axis=-1) * pitch
            out["native_cycle_uv_err_median_um"] = round(float(np.median(uv_err_um)), 4)
            out["native_cycle_uv_err_p95_um"] = round(float(np.percentile(uv_err_um, 95.0)), 4)
            out["native_cycle_3d_err_median_um"] = round(float(np.median(p3d_err_um)), 4)
            out["native_cycle_3d_err_p95_um"] = round(float(np.percentile(p3d_err_um, 95.0)), 4)

    # Footprint-disjoint withheld landmark strip separated by coarse-filter moat
    mid_a = int(np.argmin(np.abs(surf_a.depth_offsets_vx)))
    img_a = surf_a.ct_stack[:, :, mid_a].astype(np.float64) if img_a_override is None else img_a_override
    ma = (surf_a.valid_surface_2d & np.isfinite(img_a)) if mask_a_override is None else mask_a_override
    img_b_a = proj_ab["ct_b_on_a"].astype(np.float64) if img_b_on_a_override is None else img_b_on_a_override
    mb_a = (proj_ab["proj_valid_mask"] & np.isfinite(img_b_a)) if mask_b_on_a_override is None else mask_b_on_a_override

    moat_px = int(out["withheld_moat_px"])
    joint_a = ma & mb_a
    us_j, vs_j = np.where(joint_a)
    if us_j.size < 128:
        out["withheld_split_status"] = "insufficient_joint_area_for_moat_split"
        return out
    span_u = int(us_j.max() - us_j.min() + 1)
    span_v = int(vs_j.max() - vs_j.min() + 1)
    axis = 0 if span_u >= span_v else 1
    span = max(span_u, span_v)
    if span < moat_px + 96:
        out["withheld_split_status"] = "insufficient_span_for_disjoint_moat"
        return out

    lo_ax = int(us_j.min() if axis == 0 else vs_j.min())
    split_pos = lo_ax + int(0.60 * span)
    uu_g, vv_g = np.meshgrid(np.arange(ma.shape[0]), np.arange(ma.shape[1]), indexing="ij")
    coord = uu_g if axis == 0 else vv_g
    fit_m = ma & (coord < split_pos)
    wh_m = ma & (coord >= split_pos + moat_px)
    if int(np.sum(fit_m & mb_a)) < 64 or int(np.sum(wh_m & mb_a)) < 32:
        out["withheld_split_status"] = "insufficient_disjoint_strip_support"
        return out

    if use_dog:
        da_f, m_da_f = compute_mask_normalized_dog_2d(img_a, fit_m, pitch)
        db_f, m_db_f = compute_mask_normalized_dog_2d(img_b_a, mb_a & (coord < split_pos), pitch)
        da_w, m_da_w = compute_mask_normalized_dog_2d(img_a, wh_m, pitch)
        db_w, m_db_w = compute_mask_normalized_dog_2d(img_b_a, mb_a & (coord >= split_pos + moat_px), pitch)
    else:
        da_f, m_da_f = img_a, fit_m
        db_f, m_db_f = img_b_a, mb_a & (coord < split_pos)
        da_w, m_da_w = img_a, wh_m
        db_w, m_db_w = img_b_a, mb_a & (coord >= split_pos + moat_px)

    if int(np.sum(m_da_f)) < 32 or int(np.sum(m_db_f)) < 32 or int(np.sum(m_da_w)) < 16 or int(np.sum(m_db_w)) < 16:
        out["withheld_split_status"] = "insufficient_dog_valid_after_moat"
        return out

    max_lag = int(math.ceil(B2_SEARCH_RADIUS_UM / pitch))
    eff_u = min(max_lag, max(1, ma.shape[0] // 2 - 2))
    eff_v = min(max_lag, max(1, ma.shape[1] // 2 - 2))
    zf, _, lu, lv = op10a._masked_zncc_shift_grid(
        np.where(m_da_f, da_f, 0.0), m_da_f, np.where(m_db_f, db_f, 0.0), m_db_f, eff_u, eff_v, min_joint_pixels=32
    )
    if not np.any(np.isfinite(zf)):
        out["withheld_split_status"] = "no_valid_fit_lag_before_moat"
        return out
    iuf, ivf = np.unravel_index(int(np.nanargmax(zf)), zf.shape)
    du_s, dv_s, _ = op10a._subpixel_quadratic_refine(zf, int(iuf), int(ivf))
    s_fit = [float(lu[iuf]) + du_s, float(lv[ivf]) + dv_s]
    wz, wn, _ = op10a._evaluate_shifted_zncc(
        np.where(m_da_w, da_w, 0.0), m_da_w, np.where(m_db_w, db_w, 0.0), m_db_w, s_fit[0], s_fit[1], min_joint_pixels=16
    )
    out["withheld_split_status"] = "evaluated_disjoint_moat"
    out["withheld_fit_shift_uv_px"] = [round(s_fit[0], 4), round(s_fit[1], 4)]
    out["withheld_zncc_disjoint"] = None if wz is None else round(float(wz), 6)
    out["withheld_joint_px"] = int(wn)

    # Also measure 3D round-trip error inside the withheld strip using s_fit and s_ba_uv_px
    ub_w, vb_w, ok_ab_w = compose_registered_neighbor_coords_uv(
        proj_ab["ub0_map"], proj_ab["vb0_map"], proj_ab["proj_valid_mask"], (s_fit[0], s_fit[1]), surf_b.shape_uv
    )
    if np.any(ok_ab_w & wh_m) and np.any(ok_ba):
        ua_bw, ok_uw = _bilinear_interp_strict_2d(ua_rev_map, ok_ba, ub_w, vb_w)
        va_bw, ok_vw = _bilinear_interp_strict_2d(va_rev_map, ok_ba, ub_w, vb_w)
        pb_w, ok_pw = _bilinear_interp_strict_2d(
            ga["mid_pos_zyx"], surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]), ua_bw, va_bw
        )
        jm = ok_ab_w & wh_m & ok_uw & ok_vw & ok_pw & surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
        if np.any(jm):
            out["withheld_3d_cycle_err_median_um"] = round(
                float(np.median(np.linalg.norm(pb_w[jm] - ga["mid_pos_zyx"][jm], axis=-1) * pitch)), 4
            )
    return out


# =============================================================================
# 4. DETERMINISTIC 96-PAIR SYNTHETIC B2 GROUND-TRUTH BENCHMARK
# =============================================================================


def _make_textured_sheet(rng: np.random.Generator, h: int, w: int, pitch_um: float, *, cupping: float = 0.0) -> np.ndarray:
    """Create non-periodic textured papyrus-like sheet (multi-scale fibers + punctate pores/inclusions)."""
    raw = rng.normal(0.0, 1.0, (h, w))
    fine = ndi.gaussian_filter(raw, sigma=1.1) * 18.0
    fib_h = ndi.gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=(0.8, 7.5)) * 22.0
    fib_v = ndi.gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=(7.5, 0.8)) * 20.0
    # Punctate pores/inclusions breaking periodicity
    pts = rng.uniform(0.0, 1.0, (h, w)) < 0.012
    dots = ndi.gaussian_filter(pts.astype(np.float64), sigma=1.4) * 110.0
    base = 115.0 + fine + fib_h + fib_v + dots
    if cupping != 0.0:
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
        base = base + cupping * (0.65 * yy + 0.45 * xx + 0.55 * (yy * yy + xx * xx))
    return base


def _shift_image(img: np.ndarray, du: float, dv: float) -> np.ndarray:
    """Shift image so that `img_b[u + du, v + dv] ≈ img_a[u, v]` (matching `b2` convention!)."""
    # `_evaluate_shifted_zncc` samples img_b at (u + du, v + dv) to match img_a[u, v].
    # Thus img_b(x) = img_a(x - (du, dv)).
    return ndi.shift(img, shift=(du, dv), order=3, mode="reflect")


def run_b2_synthetic_ground_truth_benchmark(
    pitch_um: float = 8.640,
    seed: int = 42,
    h: int = 128,
    w: int = 128,
) -> dict[str, Any]:
    """Run frozen 96-pair ground-truth `B2` `2 × 2` benchmark across 8 positive & null families."""
    rng = np.random.default_rng(seed)
    cases: list[dict[str, Any]] = []

    def _add_case(family: str, expect_accept: bool, img_a: np.ndarray, mask_a: np.ndarray, img_b: np.ndarray, mask_b: np.ndarray, true_shift: Optional[Tuple[float, float]]) -> None:
        cases.append({
            "family": family,
            "expect_accept": expect_accept,
            "img_a": img_a,
            "mask_a": mask_a,
            "img_b": img_b,
            "mask_b": mask_b,
            "true_shift": true_shift,
        })

    ones = np.ones((h, w), dtype=bool)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")

    # 1. Zero shift + cupping gradient + noise (12)
    for _ in range(12):
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + 32.0 * (0.5 * yy - 0.3 * xx) + rng.normal(0.0, 2.5, (h, w))
        ib = base - 26.0 * (0.4 * yy + 0.5 * xx) + rng.normal(0.0, 2.5, (h, w))
        _add_case("zero_shift_cupping", True, ia, ones.copy(), ib, ones.copy(), (0.0, 0.0))

    # 2. Subpixel fractional shifts + cupping gradient (16)
    for _ in range(16):
        du = float(rng.uniform(-12.0, 12.0))
        dv = float(rng.uniform(-12.0, 12.0))
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + 36.0 * (0.6 * yy + 0.2 * xx + 0.4 * yy * yy) + rng.normal(0.0, 2.5, (h, w))
        ib = _shift_image(base, du, dv) - 24.0 * (0.3 * yy - 0.5 * xx) + rng.normal(0.0, 2.5, (h, w))
        _add_case("subpixel_shift_cupping", True, ia, ones.copy(), ib, ones.copy(), (du, dv))

    # 3. Mild rotation 1.5-3.0 deg / mild local distortion (12)
    for k in range(12):
        du = float(rng.uniform(-8.0, 8.0))
        dv = float(rng.uniform(-8.0, 8.0))
        ang = float(rng.uniform(1.5, 3.0)) * (1.0 if k % 2 == 0 else -1.0)
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + 18.0 * yy + rng.normal(0.0, 2.0, (h, w))
        ib = ndi.rotate(_shift_image(base, du, dv), angle=ang, reshape=False, order=3, mode="reflect")
        ib = ib - 18.0 * xx + rng.normal(0.0, 2.0, (h, w))
        _add_case("mild_rotation", True, ia, ones.copy(), ib, ones.copy(), (du, dv))

    # 4. Gapped / hole / torn-rim masks + subpixel shift (12)
    for _ in range(12):
        du = float(rng.uniform(-9.0, 9.0))
        dv = float(rng.uniform(-9.0, 9.0))
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + 20.0 * xx + rng.normal(0.0, 2.2, (h, w))
        ib = _shift_image(base, du, dv) - 20.0 * yy + rng.normal(0.0, 2.2, (h, w))
        ma = ones.copy()
        mb = ones.copy()
        hy, hx = int(rng.integers(28, h - 28)), int(rng.integers(28, w - 28))
        ma[hy - 10 : hy + 10, hx - 12 : hx + 12] = False
        mb[:12, :] = False
        _add_case("gapped_holes_subpixel", True, ia, ma, ib, mb, (du, dv))

    # 5. Pure periodic parallel fibers without cross-landmarks (12 — MUST ABSTAIN)
    uu_p, vv_p = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    for k in range(12):
        per_u = 10.0 + (k % 3) * 2.0
        per_v = 11.0 + ((k + 1) % 3) * 2.0
        ph_u = float(rng.uniform(0.0, 2.0 * math.pi))
        ph_v = float(rng.uniform(0.0, 2.0 * math.pi))
        fib = 35.0 * np.sin(2.0 * math.pi * uu_p / per_u + ph_u) + 35.0 * np.sin(2.0 * math.pi * vv_p / per_v + ph_v)
        ia = 115.0 + fib + rng.normal(0.0, 1.5, (h, w))
        ib = 115.0 + fib + rng.normal(0.0, 1.5, (h, w))
        _add_case("pure_periodic_fibers_null", False, ia, ones.copy(), ib, ones.copy(), None)

    # 6. Unrelated independent textured sheets + cupping gradient (12 — HARD NEGATIVE)
    for _ in range(12):
        ia = _make_textured_sheet(rng, h, w, pitch_um, cupping=30.0) + rng.normal(0.0, 2.5, (h, w))
        ib = _make_textured_sheet(rng, h, w, pitch_um, cupping=30.0) + rng.normal(0.0, 2.5, (h, w))
        _add_case("unrelated_sheets_null", False, ia, ones.copy(), ib, ones.copy(), None)

    # 7. Anisotropic noise / far-axis tomographic ring arcs (10 — HARD NEGATIVE: centers outside patch)
    for _ in range(10):
        rad_a = float(rng.uniform(2.5, 4.5))
        th_a = float(rng.uniform(0.0, 2.0 * math.pi))
        rad_b = float(rng.uniform(2.5, 4.5))
        th_b = th_a + float(rng.uniform(0.7, 2.0 * math.pi - 0.7))
        ca_y, ca_x = rad_a * math.sin(th_a), rad_a * math.cos(th_a)
        cb_y, cb_x = rad_b * math.sin(th_b), rad_b * math.cos(th_b)
        fa = float(rng.uniform(16.0, 22.0))
        fb = float(rng.uniform(25.0, 33.0))
        ph_b = float(rng.uniform(0.8, 2.4))
        rr_a = np.hypot(yy - ca_y, xx - ca_x)
        rr_b = np.hypot(yy - cb_y, xx - cb_x)
        na = ndi.gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=(1.0, 5.0)) * 20.0 + 14.0 * np.sin(fa * rr_a)
        nb = ndi.gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=(1.0, 5.0)) * 20.0 + 14.0 * np.sin(fb * rr_b + ph_b)
        _add_case("anisotropic_noise_rings_null", False, na, ones.copy(), nb, ones.copy(), None)

    # 8. Edge-truncated shifts >= 245 um (~28.4 px — MUST ABSTAIN)
    for k in range(10):
        big_shift = float(math.ceil(245.0 / pitch_um)) + 6.0
        du = big_shift if k % 2 == 0 else -big_shift
        dv = float(rng.uniform(-4.0, 4.0))
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + rng.normal(0.0, 2.0, (h, w))
        # Large translation with zero overlap outside edge (fill unrelated noise)
        ib = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        if du > 0:
            s_i = int(round(du))
            if s_i < h:
                ib[s_i:, :] = base[: h - s_i, :]
        else:
            s_i = int(round(-du))
            if s_i < h:
                ib[: h - s_i, :] = base[s_i:, :]
        _add_case("edge_truncated_shift_null", False, ia, ones.copy(), ib, ones.copy(), None)

    assert len(cases) == 96
    per_arm: dict[str, dict[str, Any]] = {
        arm: {
            "n_total": 0,
            "n_pos": 0,
            "n_null": 0,
            "n_accepted": 0,
            "n_correct_accepts": 0,
            "n_accepted_but_wrong": 0,
            "n_false_accepts_null": 0,
            "n_false_accepts_periodic": 0,
            "n_false_accepts_hard_neg": 0,
            "n_false_accepts_edge_trunc": 0,
            "n_abstained_pos": 0,
            "errors_um": [],
            "by_family": {},
        }
        for arm in B2_ARMS
    }

    for c in cases:
        ia, ma, ib, mb = c["img_a"], c["mask_a"], c["img_b"], c["mask_b"]
        da, m_da = compute_mask_normalized_dog_2d(ia, ma, pitch_um)
        db, m_db = compute_mask_normalized_dog_2d(ib, mb, pitch_um)
        r_raw = evaluate_b2_score_surface_both_peak_rules(ia, ma, ib, mb, pitch_um, precomputed_prefix="Raw_CT")
        r_dog = evaluate_b2_score_surface_both_peak_rules(da, m_da, db, m_db, pitch_um, precomputed_prefix="MaskNorm_DoG")
        arm_outs = (
            r_raw["legacy_3px"],
            r_raw["distinct_outside_lobe"],
            r_dog["legacy_3px"],
            r_dog["distinct_outside_lobe"],
        )
        fam = c["family"]
        for ao in arm_outs:
            st = per_arm[ao["arm"]]
            st["n_total"] += 1
            f_d = st["by_family"].setdefault(fam, {"n": 0, "accepted": 0, "correct": 0, "wrong": 0})
            f_d["n"] += 1
            acc = bool(ao["identifiable"])
            if acc:
                st["n_accepted"] += 1
                f_d["accepted"] += 1
            if c["expect_accept"]:
                st["n_pos"] += 1
                if acc and ao["applied_shift_uv_px"] is not None and c["true_shift"] is not None:
                    err = float(math.hypot(ao["applied_shift_uv_px"][0] - c["true_shift"][0], ao["applied_shift_uv_px"][1] - c["true_shift"][1]) * pitch_um)
                    st["errors_um"].append(err)
                    if err <= SYNTH_TRUTH_TOL_UM:
                        st["n_correct_accepts"] += 1
                        f_d["correct"] += 1
                    else:
                        st["n_accepted_but_wrong"] += 1
                        f_d["wrong"] += 1
                else:
                    st["n_abstained_pos"] += 1
            else:
                st["n_null"] += 1
                if acc:
                    st["n_false_accepts_null"] += 1
                    f_d["wrong"] += 1
                    if fam == "pure_periodic_fibers_null":
                        st["n_false_accepts_periodic"] += 1
                    elif fam in ("unrelated_sheets_null", "anisotropic_noise_rings_null"):
                        st["n_false_accepts_hard_neg"] += 1
                    elif fam == "edge_truncated_shift_null":
                        st["n_false_accepts_edge_trunc"] += 1

    summary: dict[str, Any] = {}
    for arm, st in per_arm.items():
        errs = st.pop("errors_um")
        acc_tot = max(1, st["n_accepted"])
        pos_tot = max(1, st["n_pos"])
        null_tot = max(1, st["n_null"])
        wrong_rate = st["n_accepted_but_wrong"] / acc_tot if st["n_accepted"] > 0 else 0.0
        med_err = float(np.median(errs)) if errs else None
        p95_err = float(np.percentile(errs, 95.0)) if errs else None
        gate_pass = bool(
            st["n_false_accepts_hard_neg"] == 0
            and st["n_false_accepts_periodic"] == 0
            and st["n_false_accepts_edge_trunc"] == 0
            and wrong_rate <= SYNTH_MAX_ACCEPTED_WRONG_RATE
            and (med_err is not None and med_err <= SYNTH_MAX_MEDIAN_ERR_UM)
        )
        summary[arm] = {
            **st,
            "correct_accept_rate_pos": round(st["n_correct_accepts"] / pos_tot, 4),
            "abstention_rate_all": round((st["n_total"] - st["n_accepted"]) / max(1, st["n_total"]), 4),
            "accepted_but_wrong_rate": round(wrong_rate, 4),
            "null_false_accept_rate": round(st["n_false_accepts_null"] / null_tot, 4),
            "median_error_um": None if med_err is None else round(med_err, 4),
            "p95_error_um": None if p95_err is None else round(p95_err, 4),
            "promotion_gate_pass": gate_pass,
        }
    return {"seed": seed, "pitch_um": pitch_um, "n_pairs": len(cases), "arms": summary}


# =============================================================================
# 5. B1 CORRESPONDENCE MECHANISM CONTROLS (NEAREST vs LOCAL METRIC vs TRIANGLE)
# =============================================================================


def _closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Ericson exact closest point on 3D triangle (a, b, c) returning `(closest_pt, w0, w1, w2)`."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, 1.0, 0.0, 0.0
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, 0.0, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab, 1.0 - v, v, 0.0
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, 0.0, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac, 1.0 - w, 0.0, w
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), 0.0, 1.0 - w, w
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return a + v * ab + w * ac, 1.0 - v - w, v, w


def _cell_area_map(pos_mid: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute per-vertex local surface area in vx^2 from valid finite tangent differences."""
    gu, gu_ok = op10a._masked_axis_diff(pos_mid, valid, axis=0)
    gv, gv_ok = op10a._masked_axis_diff(pos_mid, valid, axis=1)
    ok = valid & gu_ok & gv_ok
    area = np.full(valid.shape, np.nan, dtype=np.float64)
    if np.any(ok):
        c = np.cross(gu[ok], gv[ok])
        area[ok] = np.linalg.norm(c, axis=-1)
    return area


def _project_continuous_triangles(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    comp_mask_a: np.ndarray,
    *,
    max_search_um: float = 350.0,
    max_tangential_um: float = 120.0,
) -> dict[str, Any]:
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    pitch = float(surf_a.pitch_um)
    max_search_vx = float(max_search_um) / pitch
    max_tang_vx = float(max_tangential_um) / pitch

    a_valid = np.asarray(comp_mask_a, dtype=bool) & surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
    b_valid = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"])
    n_a_tot = int(np.sum(a_valid))
    ha, wa = surf_a.shape_uv
    ub_map = np.full((ha, wa), np.nan, dtype=np.float64)
    vb_map = np.full((ha, wa), np.nan, dtype=np.float64)
    ok_map = np.zeros((ha, wa), dtype=bool)

    if n_a_tot == 0 or not np.any(b_valid):
        return {"coverage": 0.0, "ub_map": ub_map, "vb_map": vb_map, "ok_map": ok_map, "multiplicity": {}, "area_ratios": [], "cos_vals": [], "source_area_um2": None, "target_area_um2": None}

    hb, wb = surf_b.shape_uv
    b_pts = gb["mid_pos_zyx"]
    b_nrm = gb["unit_normal_zyx"]
    b_us, b_vs = np.where(b_valid)
    tree = cKDTree(b_pts[b_us, b_vs])

    # Exact on-demand incident triangles for a vertex (bu, bv): at most 6 triangles in the 4 adjacent quads
    def _incident_triangles(bu: int, bv: int) -> list[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int, int]]]:
        tris: list[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int, int]]] = []
        for qu in range(max(0, bu - 1), min(hb - 1, bu + 1)):
            for qv in range(max(0, bv - 1), min(wb - 1, bv + 1)):
                if b_valid[qu, qv] and b_valid[qu + 1, qv] and b_valid[qu, qv + 1]:
                    if (bu, bv) in ((qu, qv), (qu + 1, qv), (qu, qv + 1)):
                        tris.append(((qu, qv), (qu + 1, qv), (qu, qv + 1), (qu, qv, 0)))
                if b_valid[qu + 1, qv] and b_valid[qu + 1, qv + 1] and b_valid[qu, qv + 1]:
                    if (bu, bv) in ((qu + 1, qv), (qu + 1, qv + 1), (qu, qv + 1)):
                        tris.append(((qu + 1, qv), (qu + 1, qv + 1), (qu, qv + 1), (qu, qv, 1)))
        return tris

    a_area = _cell_area_map(ga["mid_pos_zyx"], surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]))
    a_us, a_vs = np.where(a_valid)
    k_q = min(4, int(b_us.size))
    dists, idxs = tree.query(ga["mid_pos_zyx"][a_us, a_vs], k=k_q, distance_upper_bound=max_search_vx)
    if k_q == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    tri_hits: dict[Tuple[int, int, int], int] = {}
    area_ratios: list[float] = []
    cos_vals: list[float] = []
    t_areas: list[float] = []
    s_areas: list[float] = []
    for row_i, (au, av) in enumerate(zip(a_us.tolist(), a_vs.tolist())):
        pa = ga["mid_pos_zyx"][au, av]
        na = ga["unit_normal_zyx"][au, av]
        seen_t: set[Tuple[int, int, int]] = set()
        best_d = math.inf
        best_res: Optional[Tuple[float, float, float, Tuple[int, int, int], float]] = None
        for kk in range(k_q):
            if not np.isfinite(dists[row_i, kk]) or idxs[row_i, kk] >= b_us.size:
                continue
            bu, bv = int(b_us[idxs[row_i, kk]]), int(b_vs[idxs[row_i, kk]])
            for k0, k1, k2, tid in _incident_triangles(bu, bv):
                if tid in seen_t:
                    continue
                seen_t.add(tid)
                q, w0, w1, w2 = _closest_point_on_triangle(pa, b_pts[k0], b_pts[k1], b_pts[k2])
                delta = q - pa
                dn = float(np.dot(delta, na))
                dt = math.sqrt(max(0.0, float(np.dot(delta, delta)) - dn * dn))
                if dt > max_tang_vx:
                    continue
                d3 = float(np.linalg.norm(delta))
                if d3 < best_d:
                    best_d = d3
                    ub_c = w0 * k0[0] + w1 * k1[0] + w2 * k2[0]
                    vb_c = w0 * k0[1] + w1 * k1[1] + w2 * k2[1]
                    nb_vec = w0 * b_nrm[k0] + w1 * b_nrm[k1] + w2 * b_nrm[k2]
                    nb_len = float(np.linalg.norm(nb_vec))
                    cos_a = float(np.dot(na, nb_vec / max(nb_len, 1e-12)))
                    ba_tri = float(np.linalg.norm(np.cross(b_pts[k1] - b_pts[k0], b_pts[k2] - b_pts[k0])))
                    best_res = (ub_c, vb_c, cos_a, tid, ba_tri)
        if best_res is not None:
            ub_c, vb_c, cos_a, tid, ba_tri = best_res
            ub_map[au, av] = ub_c
            vb_map[au, av] = vb_c
            ok_map[au, av] = True
            tri_hits[tid] = tri_hits.get(tid, 0) + 1
            cos_vals.append(cos_a)
            ta = float(a_area[au, av])
            if np.isfinite(ta) and np.isfinite(ba_tri) and ba_tri > 1e-12:
                area_ratios.append(ta / ba_tri)
                t_areas.append(ta * pitch * pitch)
                s_areas.append(ba_tri * pitch * pitch)

    counts = np.asarray(list(tri_hits.values()), dtype=np.int64)
    n_hits = int(np.sum(ok_map))
    mult = {
        "unique_targets": int(counts.size),
        "total_hits": n_hits,
        "collision_ratio": round(1.0 - (counts.size / max(1, n_hits)), 4) if n_hits > 0 else None,
        "frac_gt_1": round(float(np.mean(counts > 1)), 4) if counts.size > 0 else None,
        "max_multiplicity": int(np.max(counts)) if counts.size > 0 else 0,
    }
    return {
        "coverage": round(n_hits / max(1, n_a_tot), 4),
        "ub_map": ub_map,
        "vb_map": vb_map,
        "ok_map": ok_map,
        "multiplicity": mult,
        "area_ratios": area_ratios,
        "cos_vals": cos_vals,
        "source_area_um2": round(float(np.median(s_areas)), 3) if s_areas else None,
        "target_area_um2": round(float(np.median(t_areas)), 3) if t_areas else None,
    }


def _fb_error_um(
    ub_ab: np.ndarray,
    vb_ab: np.ndarray,
    ok_ab: np.ndarray,
    ua_ba: np.ndarray,
    va_ba: np.ndarray,
    ok_ba: np.ndarray,
    mask_a: np.ndarray,
    mid_a: np.ndarray,
    valid_a: np.ndarray,
    pitch_um: float,
) -> Tuple[Optional[float], Optional[float]]:
    if not np.any(ok_ab & mask_a) or not np.any(ok_ba):
        return None, None
    ua_b, oku = _bilinear_interp_strict_2d(ua_ba, ok_ba, ub_ab, vb_ab)
    va_b, okv = _bilinear_interp_strict_2d(va_ba, ok_ba, ub_ab, vb_ab)
    p_b, okp = _bilinear_interp_strict_2d(mid_a, valid_a, ua_b, va_b)
    jm = mask_a & ok_ab & oku & okv & okp & valid_a
    if not np.any(jm):
        return None, None
    errs = np.linalg.norm(p_b[jm] - mid_a[jm], axis=-1) * float(pitch_um)
    return round(float(np.median(errs)), 4), round(float(np.percentile(errs, 95.0)), 4)


def compare_b1_correspondence_mechanisms(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    comp_mask_a: np.ndarray,
    *,
    max_search_um: float = 350.0,
    max_tangential_um: float = 120.0,
) -> dict[str, Any]:
    """Compare `discrete_nearest`, `local_metric`, and `continuous_triangle` on the same component."""
    pitch = float(surf_a.pitch_um)
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    va = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
    vb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"])
    cm = np.asarray(comp_mask_a, dtype=bool) & va
    n_cm = int(np.sum(cm))
    a_area = _cell_area_map(ga["mid_pos_zyx"], va)
    b_area = _cell_area_map(gb["mid_pos_zyx"], vb)

    # 1. Discrete nearest vertex
    b1_nn = op10a.b1_physical_bidirectional_3d(
        surf_a, [surf_a, surf_b], cm, max_search_um=max_search_um, max_tangential_um=max_tangential_um
    )
    b_us, b_vs = np.where(vb)
    ub_nn = np.full(surf_a.shape_uv, np.nan, dtype=np.float64)
    vb_nn = np.full(surf_a.shape_uv, np.nan, dtype=np.float64)
    ok_nn = np.zeros(surf_a.shape_uv, dtype=bool)
    nn_hits: dict[Tuple[int, int], int] = {}
    nn_cos: list[float] = []
    nn_ar: list[float] = []
    nn_ta: list[float] = []
    nn_sa: list[float] = []
    if n_cm > 0 and b_us.size > 0:
        tree_b = cKDTree(gb["mid_pos_zyx"][b_us, b_vs])
        aus, avs = np.where(cm)
        ds, idx = tree_b.query(ga["mid_pos_zyx"][aus, avs], k=1, distance_upper_bound=max_search_um / pitch)
        for au, av, d0, ii in zip(aus.tolist(), avs.tolist(), ds.tolist(), idx.tolist()):
            if not np.isfinite(d0) or ii >= b_us.size:
                continue
            bu, bv = int(b_us[ii]), int(b_vs[ii])
            delta = gb["mid_pos_zyx"][bu, bv] - ga["mid_pos_zyx"][au, av]
            dn = float(np.dot(delta, ga["unit_normal_zyx"][au, av]))
            dt = math.sqrt(max(0.0, float(np.dot(delta, delta)) - dn * dn))
            if dt > max_tangential_um / pitch:
                continue
            ub_nn[au, av] = float(bu)
            vb_nn[au, av] = float(bv)
            ok_nn[au, av] = True
            nn_hits[(bu, bv)] = nn_hits.get((bu, bv), 0) + 1
            nn_cos.append(float(np.dot(ga["unit_normal_zyx"][au, av], gb["unit_normal_zyx"][bu, bv])))
            ta, ba = float(a_area[au, av]), float(b_area[bu, bv])
            if np.isfinite(ta) and np.isfinite(ba) and ba > 1e-12:
                nn_ar.append(ta / ba)
                nn_ta.append(ta * pitch * pitch)
                nn_sa.append(ba * pitch * pitch)
    cnt_nn = np.asarray(list(nn_hits.values()), dtype=np.int64)
    n_nn_hit = int(np.sum(ok_nn))

    # Reverse discrete nearest (full B -> A) for FB error
    ua_nn_ba = np.full(surf_b.shape_uv, np.nan, dtype=np.float64)
    va_nn_ba = np.full(surf_b.shape_uv, np.nan, dtype=np.float64)
    ok_nn_ba = np.zeros(surf_b.shape_uv, dtype=bool)
    a_us, a_vs = np.where(va)
    if a_us.size > 0 and b_us.size > 0:
        tree_a = cKDTree(ga["mid_pos_zyx"][a_us, a_vs])
        ds_r, idx_r = tree_a.query(gb["mid_pos_zyx"][b_us, b_vs], k=1, distance_upper_bound=max_search_um / pitch)
        h_r = np.isfinite(ds_r) & (idx_r < a_us.size)
        if np.any(h_r):
            ua_nn_ba[b_us[h_r], b_vs[h_r]] = a_us[idx_r[h_r]].astype(np.float64)
            va_nn_ba[b_us[h_r], b_vs[h_r]] = a_vs[idx_r[h_r]].astype(np.float64)
            ok_nn_ba[b_us[h_r], b_vs[h_r]] = True
    fb_nn_med, fb_nn_p95 = _fb_error_um(ub_nn, vb_nn, ok_nn, ua_nn_ba, va_nn_ba, ok_nn_ba, cm, ga["mid_pos_zyx"], va, pitch)

    # 2. Local metric projection (repaired: inv_ok & tang_ok & interp_ok)
    p_ab = project_neighbor_to_target_physical_grid(surf_a, surf_b, max_search_um=max_search_um, max_tangential_um=max_tangential_um)
    p_ba = project_neighbor_to_target_physical_grid(surf_b, surf_a, max_search_um=max_search_um, max_tangential_um=max_tangential_um)
    ok_lm = cm & p_ab["proj_valid_mask"]
    n_lm_hit = int(np.sum(ok_lm))
    lm_cells: dict[Tuple[int, int], int] = {}
    lm_cos: list[float] = []
    lm_ar: list[float] = []
    lm_ta: list[float] = []
    lm_sa: list[float] = []
    if n_lm_hit > 0:
        lu_i, lv_i = np.where(ok_lm)
        ub_v = p_ab["ub0_map"][lu_i, lv_i]
        vb_v = p_ab["vb0_map"][lu_i, lv_i]
        nb_i, ok_ni = _bilinear_interp_strict_2d(gb["unit_normal_zyx"], vb, ub_v, vb_v)
        ba_i, ok_bi = _bilinear_interp_strict_2d(b_area, vb, ub_v, vb_v)
        for u0, v0, ubf, vbf, nvec, okn, bav, okb in zip(lu_i.tolist(), lv_i.tolist(), ub_v.tolist(), vb_v.tolist(), nb_i, ok_ni.tolist(), ba_i.tolist(), ok_bi.tolist()):
            cell = (int(round(ubf)), int(round(vbf)))
            lm_cells[cell] = lm_cells.get(cell, 0) + 1
            if okn:
                lm_cos.append(float(np.dot(ga["unit_normal_zyx"][u0, v0], nvec / max(float(np.linalg.norm(nvec)), 1e-12))))
            ta = float(a_area[u0, v0])
            if okb and np.isfinite(ta) and np.isfinite(bav) and bav > 1e-12:
                lm_ar.append(ta / bav)
                lm_ta.append(ta * pitch * pitch)
                lm_sa.append(bav * pitch * pitch)
    cnt_lm = np.asarray(list(lm_cells.values()), dtype=np.int64)
    fb_lm_med, fb_lm_p95 = _fb_error_um(
        p_ab["ub0_map"], p_ab["vb0_map"], p_ab["proj_valid_mask"],
        p_ba["ub0_map"], p_ba["vb0_map"], p_ba["proj_valid_mask"],
        cm, ga["mid_pos_zyx"], va, pitch,
    )

    # 3. Continuous triangle projection
    tr_ab = _project_continuous_triangles(surf_a, surf_b, cm, max_search_um=max_search_um, max_tangential_um=max_tangential_um)
    if np.any(tr_ab["ok_map"]):
        ub_hit = tr_ab["ub_map"][tr_ab["ok_map"]]
        vb_hit = tr_ab["vb_map"][tr_ab["ok_map"]]
        hb_s, wb_s = surf_b.shape_uv
        b_u0 = max(0, int(math.floor(float(np.min(ub_hit)))) - 2)
        b_u1 = min(hb_s, int(math.ceil(float(np.max(ub_hit)))) + 3)
        b_v0 = max(0, int(math.floor(float(np.min(vb_hit)))) - 2)
        b_v1 = min(wb_s, int(math.ceil(float(np.max(vb_hit)))) + 3)
        vb_sub = np.zeros_like(vb)
        vb_sub[b_u0:b_u1, b_v0:b_v1] = vb[b_u0:b_u1, b_v0:b_v1]
    else:
        vb_sub = np.zeros_like(vb)
    tr_ba = _project_continuous_triangles(surf_b, surf_a, vb_sub, max_search_um=max_search_um, max_tangential_um=max_tangential_um)
    fb_tr_med, fb_tr_p95 = _fb_error_um(
        tr_ab["ub_map"], tr_ab["vb_map"], tr_ab["ok_map"],
        tr_ba["ub_map"], tr_ba["vb_map"], tr_ba["ok_map"],
        cm, ga["mid_pos_zyx"], va, pitch,
    )

    def _ar_stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"median": None, "p10": None, "p90": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "median": round(float(np.median(a)), 4),
            "p10": round(float(np.percentile(a, 10.0)), 4),
            "p90": round(float(np.percentile(a, 90.0)), 4),
        }

    return {
        "n_comp_valid_px": n_cm,
        "discrete_nearest": {
            "coverage": round(n_nn_hit / max(1, n_cm), 4),
            "multiplicity": {
                "unique_targets": int(cnt_nn.size),
                "total_hits": n_nn_hit,
                "collision_ratio": round(1.0 - (cnt_nn.size / max(1, n_nn_hit)), 4) if n_nn_hit > 0 else None,
                "frac_gt_1": round(float(np.mean(cnt_nn > 1)), 4) if cnt_nn.size > 0 else None,
                "max_multiplicity": int(np.max(cnt_nn)) if cnt_nn.size > 0 else 0,
            },
            "area_ratio_target_over_source": _ar_stats(nn_ar),
            "target_area_per_sample_um2": round(float(np.median(nn_ta)), 3) if nn_ta else None,
            "source_area_per_sample_um2": round(float(np.median(nn_sa)), 3) if nn_sa else None,
            "normal_cosine_median": round(float(np.median(nn_cos)), 6) if nn_cos else None,
            "fb_error_median_um": fb_nn_med,
            "fb_error_p95_um": fb_nn_p95,
            "b1_many_to_one_flag": bool(b1_nn["collision_breakdown"]["many_to_one_collision"]),
        },
        "local_metric": {
            "coverage": round(n_lm_hit / max(1, n_cm), 4),
            "multiplicity": {
                "unique_targets": int(cnt_lm.size),
                "total_hits": n_lm_hit,
                "collision_ratio": round(1.0 - (cnt_lm.size / max(1, n_lm_hit)), 4) if n_lm_hit > 0 else None,
                "frac_gt_1": round(float(np.mean(cnt_lm > 1)), 4) if cnt_lm.size > 0 else None,
                "max_multiplicity": int(np.max(cnt_lm)) if cnt_lm.size > 0 else 0,
            },
            "area_ratio_target_over_source": _ar_stats(lm_ar),
            "target_area_per_sample_um2": round(float(np.median(lm_ta)), 3) if lm_ta else None,
            "source_area_per_sample_um2": round(float(np.median(lm_sa)), 3) if lm_sa else None,
            "normal_cosine_median": round(float(np.median(lm_cos)), 6) if lm_cos else None,
            "fb_error_median_um": fb_lm_med,
            "fb_error_p95_um": fb_lm_p95,
            "projection_diagnostics": p_ab["diagnostics"],
        },
        "continuous_triangle": {
            "coverage": tr_ab["coverage"],
            "multiplicity": tr_ab["multiplicity"],
            "area_ratio_target_over_source": _ar_stats(tr_ab["area_ratios"]),
            "target_area_per_sample_um2": tr_ab["target_area_um2"],
            "source_area_per_sample_um2": tr_ab["source_area_um2"],
            "normal_cosine_median": round(float(np.median(tr_ab["cos_vals"])), 6) if tr_ab["cos_vals"] else None,
            "fb_error_median_um": fb_tr_med,
            "fb_error_p95_um": fb_tr_p95,
        },
    }


def run_b1_synthetic_controls(pitch_um: float = 8.640) -> dict[str, Any]:
    """Evaluate `discrete_nearest`, `local_metric`, and `continuous_triangle` on 6 controlled regimes."""

    def _mk_surf(tid: str, idx: int, pos: np.ndarray, valid: np.ndarray, nrm_override: Optional[np.ndarray] = None) -> op10a.TrackSurface:
        h, w = valid.shape
        if nrm_override is not None:
            nu = nrm_override
        else:
            nu = np.zeros((h, w, 3), dtype=np.float64)
            nu[..., 1] = 1.0
        m3 = np.broadcast_to(valid[:, :, None], (h, w, 17)).copy()
        return op10a.TrackSurface(
            track_id=tid,
            track_order_index=idx,
            pitch_um=pitch_um,
            pos_zyx=np.where(valid[..., None], pos, np.nan),
            mid_correction_vx=np.zeros((h, w), dtype=np.float64),
            ct_stack=np.full((h, w, 17), 100.0, dtype=np.float32),
            pred_stack=np.full((h, w, 17), 0.5, dtype=np.float32),
            depth_offsets_vx=np.arange(-8.0, 9.0),
            mask_acquired=m3,
            mask_valid_sheet=m3,
            mask_valid_interp=m3,
            mask_tissue=m3,
            unit_normal_zyx=nu,
            normal_valid_mask=valid,
        )

    uu, vv = np.meshgrid(np.arange(20, dtype=np.float64), np.arange(20, dtype=np.float64), indexing="ij")
    ones = np.ones((20, 20), dtype=bool)
    comp = np.zeros((20, 20), dtype=bool)
    comp[4:16, 4:16] = True
    pos_a = np.stack([24.0 + (uu - 10.0), 24.0 + 0.0 * uu, 24.0 + (vv - 10.0)], axis=-1)
    sa = _mk_surf("a", 0, pos_a, ones)

    regimes: dict[str, dict[str, Any]] = {}
    # 1. equal_step_1
    pos_b1 = np.stack([24.0 + (uu - 10.0), 28.0 + 0.0 * uu, 24.0 + (vv - 10.0)], axis=-1)
    regimes["equal_step_1"] = compare_b1_correspondence_mechanisms(sa, _mk_surf("b", 1, pos_b1, ones), comp)

    # 2. unequal_step_2
    pos_b2 = np.stack([24.0 + 2.0 * (uu - 10.0) + 0.1, 28.0 + 0.0 * uu, 24.0 + (vv - 10.0)], axis=-1)
    regimes["unequal_step_2"] = compare_b1_correspondence_mechanisms(sa, _mk_surf("b", 1, pos_b2, ones), comp)

    # 3. subpixel_phase_0p5
    pos_b3 = np.stack([24.5 + (uu - 10.0), 28.0 + 0.0 * uu, 24.5 + (vv - 10.0)], axis=-1)
    regimes["subpixel_phase_0p5"] = compare_b1_correspondence_mechanisms(sa, _mk_surf("b", 1, pos_b3, ones), comp)

    # 4. oblique_25deg
    ang = math.radians(25.0)
    ca, sa_ang = math.cos(ang), math.sin(ang)
    n_obl = np.broadcast_to(np.array([0.0, ca, -sa_ang]), (20, 20, 3)).copy()
    pos_a_o = np.stack([24.0 + (uu - 10.0), 24.0 + sa_ang * (vv - 10.0), 24.0 + ca * (vv - 10.0)], axis=-1)
    pos_b_o = pos_a_o + 4.0 * n_obl + np.array([0.25, 0.0, 0.0])
    regimes["oblique_25deg"] = compare_b1_correspondence_mechanisms(
        _mk_surf("a", 0, pos_a_o, ones, n_obl), _mk_surf("b", 1, pos_b_o, ones, n_obl), comp
    )

    # 5. interior_holes
    vb_h = ones.copy()
    vb_h[8:12, 8:12] = False
    regimes["interior_holes"] = compare_b1_correspondence_mechanisms(sa, _mk_surf("b", 1, pos_b1, vb_h), comp)

    # 6. true_s_fold_compression (neighbor pinched along u + local sign tilt)
    u_pinch = (uu - 10.0) * (0.45 + 0.55 * np.tanh(0.4 * np.abs(uu - 10.0)))
    pos_b6 = np.stack([24.0 + u_pinch, 28.0 + 1.8 * np.sin(0.55 * (uu - 10.0)), 24.0 + (vv - 10.0)], axis=-1)
    gu6 = np.gradient(pos_b6, axis=0)
    gv6 = np.gradient(pos_b6, axis=1)
    n6 = -np.cross(gu6, gv6)
    n6 /= np.maximum(np.linalg.norm(n6, axis=-1, keepdims=True), 1e-12)
    regimes["true_s_fold_compression"] = compare_b1_correspondence_mechanisms(sa, _mk_surf("b", 1, pos_b6, ones, n6), comp)

    return regimes
