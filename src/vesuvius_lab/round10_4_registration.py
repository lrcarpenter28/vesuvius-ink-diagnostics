"""Round 10.4 Target-Locality Path Parity, Full-Context Reserve & Unavailable-Evidence Audit (`0.00 CU`).

Implements all four items in `reports/round10_3_ada_review/ADA_ROUND10_3_REVIEW.md`
strictly in new versioned code (zero edits to any historical file, zero threshold tuning):
  1. Exact finite filter + search + interpolation reserve radii (`full_context_buffered_reserve`
     vs `strict_target_only_reserve` Round 10.3 comparator) with availability completeness audits.
  2. Censored `±14 px` search-edge / NaN-border peak flagging, 6-state outcome separation
     (`early_refusal`, `absent_support`, `censored_boundary`, `weak_evidence`, `contradiction`,
     `agreement`), explicit prefilter/postfilter/joint target support-loss waterfall, and
     target-view shared-voxel diagnostics at the actual frozen proposal.
  3. Same-context-mask and same-frozen-DoG-proposal Raw CT comparators.
  4. Unified flank-only known-truth replays (24 real-CT warps, Family 9 split unrelated vs
     discordant-shift + paired correct controls, Seed-42102 on `128x128` & matched-halo `224x224`,
     and Seed-42104 borrowed-context unrelated-target benchmark) plus analytic sinusoidal
     contraction-bound reporting (`< 0.205 < 1.0`).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab.round10_1_b1_b2 import (
    B2_MIN_HELDOUT_ZNCC,
    B2_SEARCH_RADIUS_UM,
    DOG_SIGMA_COARSE_UM,
    DOG_TRUNCATE,
    SYNTH_TRUTH_TOL_UM,
    _make_textured_sheet,
    _shift_image,
    compute_mask_normalized_dog_2d,
    evaluate_b2_score_surface_both_peak_rules,
)
from vesuvius_lab.round10_3_registration import (
    _build_verified_disjoint_two_sheet_domains,
    _unique_corner_ids_checked,
    pullback_positive_bilinear_corners,
    solve_forward_displacement_from_inverse_warp,
)
from vesuvius_lab.round10_integration import _batch_trilinear_corner_ids


# =============================================================================
# 1. EXACT FINITE RESERVE RADII & TWO-ARM DISJOINT LOCALITY DOMAIN BUILDER
# =============================================================================


def compute_exact_finite_reserve_radii_px(
    pitch_um: float,
    *,
    use_dog_context: bool,
) -> dict[str, int]:
    """Compute exact SciPy truncated coarse DoG, search, interpolation & reserve radii (px)."""
    p = float(pitch_um)
    r_dog_px = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / p) + 0.5)
    max_lag_px = int(math.ceil(B2_SEARCH_RADIUS_UM / p))
    r_shift_interp_px = max_lag_px + 1
    strict_r_b_px = (max_lag_px + int(math.ceil(1.5 * DOG_SIGMA_COARSE_UM / p))) if use_dog_context else (max_lag_px + 2)
    return {
        "r_dog_px": r_dog_px,
        "max_lag_px": max_lag_px,
        "r_shift_interp_px": r_shift_interp_px,
        "strict_r_a_px": 0,
        "strict_r_b_on_a_px": strict_r_b_px,
        "full_context_r_a_px": r_dog_px if use_dog_context else 0,
        "full_context_r_b_on_a_px": (r_shift_interp_px + r_dog_px) if use_dog_context else r_shift_interp_px,
    }


def build_locality_domain_with_availability_audit(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    r_a_px: int,
    r_b_on_a_px: int,
    min_3d_sep_vx: float = 2.5,
) -> dict[str, Any]:
    """Reserve target (+ context radius) strictly out of fitting and audit actual availability."""
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    ma = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]) & np.isfinite(surf_a.ct_stack[:, :, 0])
    mb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"]) & np.isfinite(surf_b.ct_stack[:, :, 0])
    mba = proj_ab["proj_valid_mask"] & np.isfinite(proj_ab["ct_b_on_a"])
    cm = np.asarray(comp_mask_a, dtype=bool) & ma

    if np.any(cm):
        cheb = ndi.distance_transform_cdt(~cm, metric="chessboard")
        req_res_a = cm.copy() if int(r_a_px) == 0 else (cheb <= int(r_a_px))
        req_res_b_on_a = cheb <= int(r_b_on_a_px)
    else:
        req_res_a = np.zeros_like(ma, dtype=bool)
        req_res_b_on_a = np.zeros_like(ma, dtype=bool)

    res_a_init = ma & req_res_a
    res_b_init = mb & pullback_positive_bilinear_corners(proj_ab, mba & req_res_b_on_a, mb.shape)
    fit_a_init = ma & (~res_a_init)
    fit_b_init = mb & (~res_b_init)

    dom = _build_verified_disjoint_two_sheet_domains(
        surf_a, surf_b, proj_ab, proj_ba, fit_a_init, res_a_init, fit_b_init, res_b_init, vol_shape_zyx,
        min_3d_sep_vx=min_3d_sep_vx,
    )
    req_ext_a = int(np.sum(req_res_a & (~cm)))
    avl_ext_a = int(np.sum(dom["res_a"] & (~cm)))
    req_res_b = int(np.sum(req_res_b_on_a))
    avl_mba_r = int(np.sum(dom["mba_res"]))
    dom["availability_audit"] = {
        "theoretical_r_a_px": int(r_a_px),
        "theoretical_r_b_on_a_px": int(r_b_on_a_px),
        "requested_context_ext_a_px": req_ext_a,
        "available_context_ext_a_px": avl_ext_a,
        "context_ext_completeness_a": round(avl_ext_a / req_ext_a, 4) if req_ext_a > 0 else 1.0,
        "requested_res_b_on_a_px": req_res_b,
        "available_mba_res_px": avl_mba_r,
        "mba_res_completeness": round(avl_mba_r / req_res_b, 4) if req_res_b > 0 else 1.0,
        "fit_a_px": int(np.sum(dom["fit_a"])),
        "fit_b_px": int(np.sum(dom["fit_b"])),
        "mba_fit_px": int(np.sum(dom["mba_fit"])),
        "mab_fit_px": int(np.sum(dom["mab_fit"])),
    }
    return dom


# =============================================================================
# 2. CENSORED ±14 PX EDGE-PEAK LOCAL CHECK & TARGET-VIEW SHARED VOXELS
# =============================================================================


def evaluate_target_local_consistency_check_v2(
    img_a: np.ndarray,
    mask_a: np.ndarray,
    img_b: np.ndarray,
    mask_b: np.ndarray,
    target_mask: np.ndarray,
    s_patch_uv: Optional[Sequence[float]],
    pitch_um: float,
    *,
    refine_subpixel: bool = False,
    search_lag_px: int = 14,
    min_joint_pixels: int = 64,
) -> dict[str, Any]:
    """6-outcome local check separating early refusal, absent support, censoring, weak, contra, agree."""
    if s_patch_uv is None:
        return {
            "outcome": "early_refusal",
            "verdict": "early_patch_refusal",
            "reason": "patch_not_accepted",
            "flagged_by_local_check": False,
            "early_patch_refusal": True,
            "search_box_edge_peak": False,
            "nan_support_edge_peak": False,
            "peak_censored": False,
            "contradiction_is_censored_edge": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": None,
            "target_joint_px_at_proposal": 0,
            "local_shift_uv_px": None,
            "local_vs_proposal_offset_um": None,
        }

    ma = np.asarray(mask_a, dtype=bool) & np.isfinite(img_a)
    mb = np.asarray(mask_b, dtype=bool) & np.isfinite(img_b)
    tar = ma & np.asarray(target_mask, dtype=bool)
    if int(np.sum(tar)) < int(min_joint_pixels):
        return {
            "outcome": "absent_support",
            "verdict": "insufficient_evidence",
            "reason": "insufficient_target_support",
            "flagged_by_local_check": True,
            "early_patch_refusal": False,
            "search_box_edge_peak": False,
            "nan_support_edge_peak": False,
            "peak_censored": False,
            "contradiction_is_censored_edge": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": None,
            "target_joint_px_at_proposal": int(np.sum(tar)),
            "local_shift_uv_px": None,
            "local_vs_proposal_offset_um": None,
        }

    su, sv = float(s_patch_uv[0]), float(s_patch_uv[1])
    ia0 = np.where(ma, np.asarray(img_a, dtype=np.float64), 0.0)
    ib0 = np.where(mb, np.asarray(img_b, dtype=np.float64), 0.0)
    tz, tn, _ = op10a._evaluate_shifted_zncc(ia0, tar, ib0, mb, su, sv, min_joint_pixels=int(min_joint_pixels))
    zf_t, _, lu_t, lv_t = op10a._masked_zncc_shift_grid(
        ia0, tar, ib0, mb, int(search_lag_px), int(search_lag_px), min_joint_pixels=int(min_joint_pixels)
    )
    corr_out = None if (tz is None or not math.isfinite(float(tz))) else round(float(tz), 4)

    if corr_out is None:
        return {
            "outcome": "absent_support",
            "verdict": "insufficient_evidence",
            "reason": "missing_target_zncc_at_proposal",
            "flagged_by_local_check": True,
            "early_patch_refusal": False,
            "search_box_edge_peak": False,
            "nan_support_edge_peak": False,
            "peak_censored": False,
            "contradiction_is_censored_edge": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": None,
            "target_joint_px_at_proposal": int(tn),
            "local_shift_uv_px": None,
            "local_vs_proposal_offset_um": None,
        }

    if not np.any(np.isfinite(zf_t)):
        return {
            "outcome": "absent_support",
            "verdict": "insufficient_evidence",
            "reason": "missing_local_maximum",
            "flagged_by_local_check": True,
            "early_patch_refusal": False,
            "search_box_edge_peak": False,
            "nan_support_edge_peak": False,
            "peak_censored": False,
            "contradiction_is_censored_edge": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": corr_out,
            "target_joint_px_at_proposal": int(tn),
            "local_shift_uv_px": None,
            "local_vs_proposal_offset_um": None,
        }

    iu_t, iv_t = np.unravel_index(int(np.nanargmax(zf_t)), zf_t.shape)
    int_lu, int_lv = int(round(float(lu_t[iu_t]))), int(round(float(lv_t[iv_t])))
    search_edge = bool(abs(int_lu) == int(search_lag_px) or abs(int_lv) == int(search_lag_px))
    hu_z, hv_z = zf_t.shape
    nan_edge = False
    for du_n, dv_n in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nu_n, nv_n = int(iu_t) + du_n, int(iv_t) + dv_n
        if 0 <= nu_n < hu_z and 0 <= nv_n < hv_z and (not np.isfinite(zf_t[nu_n, nv_n])):
            nan_edge = True
    peak_censored = bool(search_edge or nan_edge)

    loc_u, loc_v = float(lu_t[iu_t]), float(lv_t[iv_t])
    if refine_subpixel:
        du_sub, dv_sub, _ = op10a._subpixel_quadratic_refine(zf_t, int(iu_t), int(iv_t))
        loc_u += float(du_sub)
        loc_v += float(dv_sub)
    offset_um = round(float(math.hypot(loc_u - su, loc_v - sv) * float(pitch_um)), 4)

    contra_edge = False
    if float(tz) < B2_MIN_HELDOUT_ZNCC:
        outcome, verdict, reason, flagged = "weak_evidence", "weak_local_evidence", "target_zncc_below_0p15", True
    elif offset_um > SYNTH_TRUTH_TOL_UM:
        outcome, verdict, reason, flagged = "contradiction", "contradictory_local_maximum", "local_peak_disagrees_gt_25um", True
        contra_edge = peak_censored
    elif peak_censored:
        outcome, verdict, reason, flagged = "censored_boundary", "censored_boundary_peak", "peak_on_search_or_support_boundary", True
    else:
        outcome, verdict, reason, flagged = "agreement", "locally_consistent", "passed_zncc_and_local_peak_consistency", False

    return {
        "outcome": outcome,
        "verdict": verdict,
        "reason": reason,
        "flagged_by_local_check": flagged,
        "early_patch_refusal": False,
        "search_box_edge_peak": search_edge,
        "nan_support_edge_peak": nan_edge,
        "peak_censored": peak_censored,
        "contradiction_is_censored_edge": contra_edge,
        "refine_subpixel": bool(refine_subpixel),
        "target_zncc_at_proposal": corr_out,
        "target_joint_px_at_proposal": int(tn),
        "local_shift_uv_px": [round(loc_u, 4), round(loc_v, 4)],
        "local_vs_proposal_offset_um": offset_um,
    }


def _shifted_bilinear_pullback_on_a(
    joint_centers_a: np.ndarray,
    s_ab_uv: Sequence[float],
    shape_a: Tuple[int, int],
) -> Tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Return union mask of `A`-grid partner cells sampled at `(u + su, v + sv)` plus pointwise lists."""
    h, w = int(shape_a[0]), int(shape_a[1])
    su, sv = float(s_ab_uv[0]), float(s_ab_uv[1])
    union_b_on_a = np.zeros((h, w), dtype=bool)
    au, av = np.where(joint_centers_a)
    if au.size == 0:
        return union_b_on_a, [], []
    ru = au.astype(np.float64) + su
    rv = av.astype(np.float64) + sv
    i0 = np.floor(ru).astype(np.int64)
    j0 = np.floor(rv).astype(np.int64)
    fu = ru - i0
    fv = rv - j0
    cu_list: list[np.ndarray] = []
    cv_list: list[np.ndarray] = []
    for di, wu in ((0, 1.0 - fu), (1, fu)):
        for dj, wv in ((0, 1.0 - fv), (1, fv)):
            pos = (wu * wv) > 1e-12
            cu = np.clip(i0 + di, 0, h - 1)
            cv = np.clip(j0 + dj, 0, w - 1)
            union_b_on_a[cu[pos], cv[pos]] = True
            cu_list.append(np.where(pos, cu, -1))
            cv_list.append(np.where(pos, cv, -1))
    return union_b_on_a, cu_list, cv_list


def compute_target_views_shared_voxels_at_proposal(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    domains: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    ma_r: np.ndarray,
    mb_r: np.ndarray,
    s_ab_uv: Sequence[float],
    vol_shape_zyx: Tuple[int, int, int],
    *,
    use_dog: bool,
) -> dict[str, Any]:
    """Audit CT voxel sharing between target view A and aligned target view B at `s_ab_uv`."""
    pitch = float(surf_a.pitch_um)
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    mid_a, mid_b = ga["mid_pos_zyx"], gb["mid_pos_zyx"]
    h, w = ma_r.shape
    su, sv = float(s_ab_uv[0]), float(s_ab_uv[1])
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    qu, qv = uu + su, vv + sv
    in_b = (qu >= 0.0) & (qu <= h - 1.0) & (qv >= 0.0) & (qv <= w - 1.0)
    mb_warp = ndi.map_coordinates(np.asarray(mb_r, dtype=np.float64), [qu, qv], order=1, mode="constant", cval=0.0)
    joint_centers = np.asarray(ma_r, dtype=bool) & np.asarray(comp_mask_a, dtype=bool) & in_b & (mb_warp >= 0.99)
    n_jc = int(np.sum(joint_centers))
    if n_jc == 0:
        return {
            "n_joint_centers": 0,
            "direct_center_shared_voxels": 0,
            "direct_center_jaccard": 0.0,
            "pointwise_shared_px": 0,
            "pointwise_shared_frac": 0.0,
            "filter_footprint_shared_voxels": 0 if use_dog else None,
            "filter_footprint_jaccard": 0.0 if use_dog else None,
        }

    # Direct union sharing
    union_b_on_a, cu_list, cv_list = _shifted_bilinear_pullback_on_a(joint_centers, s_ab_uv, (h, w))
    native_b_dir = pullback_positive_bilinear_corners(proj_ab, union_b_on_a & domains["mba_res"], surf_b.shape_uv)
    va_dir = _unique_corner_ids_checked(mid_a[joint_centers], vol_shape_zyx)
    vb_dir = _unique_corner_ids_checked(mid_b[native_b_dir], vol_shape_zyx)
    n_dir_sh = int(np.intersect1d(va_dir, vb_dir, assume_unique=True).size)
    n_dir_un = int(np.union1d(va_dir, vb_dir).size)

    # Pointwise per-target-pixel sharing: check each target pixel i's 8 trilinear corners vs B corners
    au, av = np.where(joint_centers)
    ids_a_pt = _batch_trilinear_corner_ids(mid_a[au, av], vol_shape_zyx)
    # Build per-native-B-pixel voxel lookup (only on native_b_dir for speed!)
    bu_d, bv_d = np.where(native_b_dir)
    ids_b_dir = _batch_trilinear_corner_ids(mid_b[bu_d, bv_d], vol_shape_zyx)
    b_vox_map: dict[tuple[int, int], set[int]] = {}
    for idx_b, (rb, cb) in enumerate(zip(bu_d.tolist(), bv_d.tolist())):
        row_ids = ids_b_dir[idx_b]
        b_vox_map[(rb, cb)] = set(int(v) for v in row_ids[row_ids >= 0].tolist())
    ub_map = np.asarray(proj_ab["ub0_map"], dtype=np.float64)
    vb_map = np.asarray(proj_ab["vb0_map"], dtype=np.float64)
    bh, bw = surf_b.shape_uv
    pw_shared = 0
    for idx_p in range(n_jc):
        a_set = set(int(v) for v in ids_a_pt[idx_p][ids_a_pt[idx_p] >= 0].tolist())
        if not a_set:
            continue
        hit_p = False
        for c_i in range(len(cu_list)):
            rr_a = int(cu_list[c_i][idx_p])
            cc_a = int(cv_list[c_i][idx_p])
            if rr_a < 0 or not bool(domains["mba_res"][rr_a, cc_a]):
                continue
            bu_f, bv_f = float(ub_map[rr_a, cc_a]), float(vb_map[rr_a, cc_a])
            if not (math.isfinite(bu_f) and math.isfinite(bv_f)):
                continue
            bi, bj = int(math.floor(bu_f)), int(math.floor(bv_f))
            bfu, bfv = bu_f - bi, bv_f - bj
            for di, wu in ((0, 1.0 - bfu), (1, bfu)):
                for dj, wv in ((0, 1.0 - bfv), (1, bfv)):
                    if wu * wv > 1e-12:
                        nb_set = b_vox_map.get((min(bi + di, bh - 1), min(bj + dj, bw - 1)))
                        if nb_set and not a_set.isdisjoint(nb_set):
                            hit_p = True
                            break
                if hit_p:
                    break
            if hit_p:
                break
        if hit_p:
            pw_shared += 1

    # Full DoG filter-footprint voxel sharing inside reserve masks
    f_sh: Optional[int] = None
    f_jac: Optional[float] = None
    if use_dog:
        r_dog = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / pitch) + 0.5)
        exp_a = domains["res_a"] & (ndi.distance_transform_cdt(~joint_centers, metric="chessboard") <= r_dog)
        exp_b_on_a = domains["mba_res"] & (ndi.distance_transform_cdt(~(union_b_on_a & domains["mba_res"]), metric="chessboard") <= r_dog)
        native_b_f = pullback_positive_bilinear_corners(proj_ab, exp_b_on_a, surf_b.shape_uv)
        va_f = _unique_corner_ids_checked(mid_a[exp_a], vol_shape_zyx)
        vb_f = _unique_corner_ids_checked(mid_b[native_b_f], vol_shape_zyx)
        f_sh = int(np.intersect1d(va_f, vb_f, assume_unique=True).size)
        f_un = int(np.union1d(va_f, vb_f).size)
        f_jac = round(f_sh / f_un, 6) if f_un > 0 else 0.0

    return {
        "n_joint_centers": n_jc,
        "direct_center_shared_voxels": n_dir_sh,
        "direct_center_jaccard": round(n_dir_sh / n_dir_un, 6) if n_dir_un > 0 else 0.0,
        "pointwise_shared_px": pw_shared,
        "pointwise_shared_frac": round(pw_shared / n_jc, 4),
        "filter_footprint_shared_voxels": f_sh,
        "filter_footprint_jaccard": f_jac,
    }


def _score_reserve_at_frozen_shift(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    dom: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    ia_r: np.ndarray,
    ma_r: np.ndarray,
    ib_r: np.ndarray,
    mb_r: np.ndarray,
    s_ab: Sequence[float],
    use_dog: bool,
    orig_comp_px: int,
    prefilter_tar_px: int,
) -> dict[str, Any]:
    pitch = float(surf_a.pitch_um)
    cm = np.asarray(comp_mask_a, dtype=bool)
    tar_r = ma_r & cm
    post_tar_px = int(np.sum(tar_r))
    out: dict[str, Any] = {
        "original_comp_px": int(orig_comp_px),
        "prefilter_target_reserve_px": int(prefilter_tar_px),
        "postfilter_target_px": post_tar_px,
        "joint_target_px_at_proposal": 0,
        "prefilter_retained_frac": round(prefilter_tar_px / max(1, orig_comp_px), 4),
        "postfilter_retained_frac": round(post_tar_px / max(1, orig_comp_px), 4),
        "joint_retained_frac_of_original": 0.0,
        "target_zncc_min16": None,
        "target_zncc_min64": None,
        "target_support_status": None,
        "int_local": evaluate_target_local_consistency_check_v2(ia_r, ma_r, ib_r, mb_r, cm, s_ab, pitch, refine_subpixel=False),
        "sub_local": evaluate_target_local_consistency_check_v2(ia_r, ma_r, ib_r, mb_r, cm, s_ab, pitch, refine_subpixel=True),
        "target_view_voxel_sharing": None,
    }
    if prefilter_tar_px == 0:
        out["target_support_status"] = "empty_original_target_in_reserve"
    elif post_tar_px == 0:
        out["target_support_status"] = "lost_all_target_pixels_after_filtering"
    elif not np.any(mb_r):
        out["target_support_status"] = "no_partner_reserve_support"
    else:
        tz16, tn16, _ = op10a._evaluate_shifted_zncc(
            np.where(ma_r, ia_r, 0.0), tar_r, np.where(mb_r, ib_r, 0.0), mb_r, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=16
        )
        tz64, _, _ = op10a._evaluate_shifted_zncc(
            np.where(ma_r, ia_r, 0.0), tar_r, np.where(mb_r, ib_r, 0.0), mb_r, float(s_ab[0]), float(s_ab[1]), min_joint_pixels=64
        )
        out["joint_target_px_at_proposal"] = int(tn16)
        out["joint_retained_frac_of_original"] = round(int(tn16) / max(1, orig_comp_px), 4)
        out["target_zncc_min16"] = None if tz16 is None else round(float(tz16), 6)
        out["target_zncc_min64"] = None if tz64 is None else round(float(tz64), 6)
        if post_tar_px < 64:
            out["target_support_status"] = "subthreshold_postfilter_target_lt64"
        elif int(tn16) < 16:
            out["target_support_status"] = "lost_at_partner_alignment_lt16"
        elif int(tn16) < 64:
            out["target_support_status"] = "lost_at_partner_alignment_16_to_63"
        else:
            out["target_support_status"] = "measurable_ge64"
        out["target_view_voxel_sharing"] = compute_target_views_shared_voxels_at_proposal(
            surf_a, surf_b, proj_ab, dom, cm, ma_r, mb_r, s_ab, vol_shape_zyx, use_dog=use_dog
        )
    return out


def evaluate_locality_domain_with_same_mask_raw_comparators(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    dom: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    eval_dog: bool = True,
    eval_raw: bool = True,
    eval_raw_at_dog_proposal: bool = False,
) -> dict[str, Any]:
    """Run flank-only fit and reserve scoring on `dom` with zero context leakage and waterfall stats."""
    pitch = float(surf_a.pitch_um)
    cm = np.asarray(comp_mask_a, dtype=bool)
    orig_comp_px = int(np.sum(cm))
    prefilter_tar_px = int(np.sum(dom["res_a"] & cm))
    results: dict[str, Any] = {
        "audit": dict(dom["audit"]),
        "availability_audit": dict(dom.get("availability_audit", {})),
    }

    def _run_arm(use_dog: bool, arm_key: str) -> Optional[list[float]]:
        prefix = "MaskNorm_DoG" if use_dog else "Raw_CT"
        fit_a, res_a = dom["fit_a"], dom["res_a"]
        fit_b, mba_fit, mba_res, mab_fit = dom["fit_b"], dom["mba_fit"], dom["mba_res"], dom["mab_fit"]
        ct_a, ct_b, ct_ba_fit, ct_ba_res, ct_ab_fit = dom["ct_a"], dom["ct_b"], dom["ct_ba_fit"], dom["ct_ba_res"], dom["ct_ab_fit"]

        base: dict[str, Any] = {
            "arm": arm_key,
            "use_dog": bool(use_dog),
            "fit_two_dir_pass": False,
            "fit_fwd_pass": False,
            "fit_rev_pass": False,
            "refusal_stage": None,
            "fit_fwd_reasons": [],
            "fit_rev_reasons": [],
            "frozen_shift_ab_uv_px": None,
            "frozen_shift_ba_uv_px": None,
            "original_comp_px": orig_comp_px,
            "prefilter_target_reserve_px": prefilter_tar_px,
            "postfilter_target_px": 0,
            "joint_target_px_at_proposal": 0,
            "prefilter_retained_frac": round(prefilter_tar_px / max(1, orig_comp_px), 4),
            "postfilter_retained_frac": 0.0,
            "joint_retained_frac_of_original": 0.0,
            "target_zncc_min16": None,
            "target_zncc_min64": None,
            "target_support_status": "not_evaluated_fit_refused",
            "int_local": evaluate_target_local_consistency_check_v2(ct_a, res_a, ct_ba_res, mba_res, cm, None, pitch, refine_subpixel=False),
            "sub_local": evaluate_target_local_consistency_check_v2(ct_a, res_a, ct_ba_res, mba_res, cm, None, pitch, refine_subpixel=True),
            "target_view_voxel_sharing": None,
        }
        if int(np.sum(fit_a & mba_fit)) < 64 or int(np.sum(fit_b & mab_fit)) < 64:
            base["refusal_stage"] = "insufficient_raw_fit_support"
            results[arm_key] = base
            return None

        if use_dog:
            ia_f, ma_f = compute_mask_normalized_dog_2d(ct_a, fit_a, pitch)
            ib_f, mb_f = compute_mask_normalized_dog_2d(ct_ba_fit, mba_fit, pitch)
            jb_f, mbn_f = compute_mask_normalized_dog_2d(ct_b, fit_b, pitch)
            ja_f, man_f = compute_mask_normalized_dog_2d(ct_ab_fit, mab_fit, pitch)
        else:
            ia_f, ma_f = ct_a, fit_a
            ib_f, mb_f = ct_ba_fit, mba_fit
            jb_f, mbn_f = ct_b, fit_b
            ja_f, man_f = ct_ab_fit, mab_fit

        if int(np.sum(ma_f)) < 64 or int(np.sum(mb_f)) < 64 or int(np.sum(mbn_f)) < 64 or int(np.sum(man_f)) < 64:
            base["refusal_stage"] = "insufficient_filtered_fit_support"
            results[arm_key] = base
            return None

        fwd = evaluate_b2_score_surface_both_peak_rules(ia_f, ma_f, ib_f, mb_f, pitch, precomputed_prefix=prefix)["distinct_outside_lobe"]
        rev = evaluate_b2_score_surface_both_peak_rules(jb_f, mbn_f, ja_f, man_f, pitch, precomputed_prefix=prefix)["distinct_outside_lobe"]
        f_ok = bool(fwd["identifiable"] and fwd["applied_shift_uv_px"] is not None)
        r_ok = bool(rev["identifiable"] and rev["applied_shift_uv_px"] is not None)
        both_ok = f_ok and r_ok
        base.update({
            "fit_fwd_pass": f_ok,
            "fit_rev_pass": r_ok,
            "fit_two_dir_pass": both_ok,
            "fit_fwd_reasons": list(fwd["reasons"]),
            "fit_rev_reasons": list(rev["reasons"]),
        })
        if not both_ok:
            base["refusal_stage"] = "fit_forward_rejected" if not f_ok else "fit_reverse_rejected"
            results[arm_key] = base
            return None

        s_ab = [float(fwd["applied_shift_uv_px"][0]), float(fwd["applied_shift_uv_px"][1])]
        s_ba = [float(rev["applied_shift_uv_px"][0]), float(rev["applied_shift_uv_px"][1])]
        base["frozen_shift_ab_uv_px"] = [round(s_ab[0], 4), round(s_ab[1], 4)]
        base["frozen_shift_ba_uv_px"] = [round(s_ba[0], 4), round(s_ba[1], 4)]

        if use_dog:
            ia_r, ma_r = compute_mask_normalized_dog_2d(ct_a, res_a, pitch)
            ib_r, mb_r = compute_mask_normalized_dog_2d(ct_ba_res, mba_res, pitch)
        else:
            ia_r, ma_r = ct_a, res_a
            ib_r, mb_r = ct_ba_res, mba_res

        scored = _score_reserve_at_frozen_shift(
            surf_a, surf_b, proj_ab, dom, cm, vol_shape_zyx,
            ia_r=ia_r, ma_r=ma_r, ib_r=ib_r, mb_r=mb_r, s_ab=s_ab,
            use_dog=use_dog, orig_comp_px=orig_comp_px, prefilter_tar_px=prefilter_tar_px,
        )
        base.update(scored)
        results[arm_key] = base
        return s_ab

    s_dog: Optional[list[float]] = None
    if eval_dog:
        s_dog = _run_arm(True, "MaskNorm_DoG")
    if eval_raw:
        _run_arm(False, "Raw_CT_on_same_context_masks")
    if eval_raw_at_dog_proposal:
        if s_dog is not None:
            scored_rd = _score_reserve_at_frozen_shift(
                surf_a, surf_b, proj_ab, dom, cm, vol_shape_zyx,
                ia_r=dom["ct_a"], ma_r=dom["res_a"], ib_r=dom["ct_ba_res"], mb_r=dom["mba_res"],
                s_ab=s_dog, use_dog=False, orig_comp_px=orig_comp_px, prefilter_tar_px=prefilter_tar_px,
            )
            results["Raw_CT_at_same_DoG_proposal"] = {
                "arm": "Raw_CT_at_same_DoG_proposal",
                "use_dog": False,
                "fit_two_dir_pass": True,
                "frozen_shift_ab_uv_px": [round(s_dog[0], 4), round(s_dog[1], 4)],
                **scored_rd,
            }
        else:
            results["Raw_CT_at_same_DoG_proposal"] = {
                "arm": "Raw_CT_at_same_DoG_proposal",
                "use_dog": False,
                "fit_two_dir_pass": False,
                "frozen_shift_ab_uv_px": None,
                "target_support_status": "not_evaluated_dog_fit_refused",
                "int_local": evaluate_target_local_consistency_check_v2(dom["ct_a"], dom["res_a"], dom["ct_ba_res"], dom["mba_res"], cm, None, pitch, refine_subpixel=False),
                "sub_local": evaluate_target_local_consistency_check_v2(dom["ct_a"], dom["res_a"], dom["ct_ba_res"], dom["mba_res"], cm, None, pitch, refine_subpixel=True),
            }
    return results


# =============================================================================
# 3. ANALYTIC SINUSOIDAL CONTRACTION WRAPPER & PLANAR 2D->3D EMBEDDING
# =============================================================================


def solve_forward_displacement_from_inverse_warp_v2(
    tu: np.ndarray,
    tv: np.ndarray,
    field_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    valid_b_mask: np.ndarray,
    grid_shape: Tuple[int, int],
    *,
    sinusoidal_amp_px: Optional[float] = None,
    sinusoidal_periods_uv: Optional[Tuple[float, float]] = None,
) -> dict[str, Any]:
    """Wrap Round 10.3 solver with accurate local-determinant label and analytic contraction bound."""
    sol = solve_forward_displacement_from_inverse_warp(tu, tv, field_fn, valid_b_mask, grid_shape)
    analytic_bound: Optional[float] = None
    analytic_contraction: Optional[bool] = None
    if sinusoidal_amp_px is not None and sinusoidal_periods_uv is not None:
        pu, pv = float(sinusoidal_periods_uv[0]), float(sinusoidal_periods_uv[1])
        analytic_bound = float(sinusoidal_amp_px) * (2.0 * math.pi / min(pu, pv))
        analytic_contraction = bool(analytic_bound < 1.0)
    sol["local_grid_jacobian_determinant_positive"] = bool(sol["is_globally_invertible"])
    sol["analytic_l_inf_row_sum_bound"] = None if analytic_bound is None else round(analytic_bound, 6)
    sol["analytic_global_contraction_on_r2"] = analytic_contraction
    return sol


def _wrap_2d_pair_as_planar_surfaces(
    ia: np.ndarray,
    ma: np.ndarray,
    ib: np.ndarray,
    mb: np.ndarray,
    pitch_um: float,
    *,
    z_sep_vx: float = 6.0,
) -> Tuple[op10a.TrackSurface, op10a.TrackSurface, dict[str, Any], dict[str, Any], Tuple[int, int, int]]:
    """Embed any 2D synthetic pair onto two separated planar `TrackSurface` sheets (`0` shared voxels)."""
    h, w = ia.shape
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    ma_b = np.asarray(ma, dtype=bool) & np.isfinite(ia)
    mb_b = np.asarray(mb, dtype=bool) & np.isfinite(ib)
    z0 = 2.0
    z1 = z0 + float(z_sep_vx)
    pos_a = np.stack([np.full_like(uu, z0), uu + 2.0, vv + 2.0], axis=-1)
    pos_b = np.stack([np.full_like(uu, z1), uu + 2.0, vv + 2.0], axis=-1)
    sa = op10a.TrackSurface(
        track_id="syn_a", track_order_index=0, pitch_um=float(pitch_um),
        pos_zyx=pos_a, mid_correction_vx=np.zeros((h, w)),
        ct_stack=np.asarray(ia, dtype=np.float32)[:, :, None], pred_stack=np.zeros((h, w, 1), dtype=np.float32),
        depth_offsets_vx=np.array([0.0]), mask_acquired=ma_b[:, :, None], mask_valid_sheet=ma_b[:, :, None],
        mask_valid_interp=ma_b[:, :, None], mask_tissue=ma_b[:, :, None],
    )
    sb = op10a.TrackSurface(
        track_id="syn_b", track_order_index=1, pitch_um=float(pitch_um),
        pos_zyx=pos_b, mid_correction_vx=np.zeros((h, w)),
        ct_stack=np.asarray(ib, dtype=np.float32)[:, :, None], pred_stack=np.zeros((h, w, 1), dtype=np.float32),
        depth_offsets_vx=np.array([0.0]), mask_acquired=mb_b[:, :, None], mask_valid_sheet=mb_b[:, :, None],
        mask_valid_interp=mb_b[:, :, None], mask_tissue=mb_b[:, :, None],
    )
    p_ab = {"ub0_map": uu, "vb0_map": vv, "proj_valid_mask": mb_b.copy(), "ct_b_on_a": np.asarray(ib, dtype=np.float64)}
    p_ba = {"ub0_map": uu, "vb0_map": vv, "proj_valid_mask": ma_b.copy(), "ct_b_on_a": np.asarray(ia, dtype=np.float64)}
    vol_shape = (int(math.ceil(z1)) + 8, h + 8, w + 8)
    return sa, sb, p_ab, p_ba, vol_shape


def _tally_6state(bucket: dict[str, int], chk: Mapping[str, Any], is_wrong: bool) -> None:
    prefix = "wrong" if is_wrong else "correct"
    oc = str(chk["outcome"])
    if oc == "early_refusal":
        bucket["early_refusal"] += 1
    elif oc == "absent_support":
        bucket[f"{prefix}_absent_support"] += 1
    elif oc == "censored_boundary":
        bucket[f"{prefix}_censored_boundary"] += 1
    elif oc in ("weak_evidence", "contradiction"):
        bucket[f"{prefix}_caught_or_blocked_weak_contra"] += 1
    elif oc == "agreement":
        bucket[f"{prefix}_kept_agreement"] += 1


def _empty_6state() -> dict[str, int]:
    return {
        "n": 0,
        "early_refusal": 0,
        "wrong_n": 0,
        "correct_n": 0,
        "wrong_absent_support": 0,
        "wrong_censored_boundary": 0,
        "wrong_caught_or_blocked_weak_contra": 0,
        "wrong_kept_agreement": 0,
        "correct_absent_support": 0,
        "correct_censored_boundary": 0,
        "correct_caught_or_blocked_weak_contra": 0,
        "correct_kept_agreement": 0,
    }


def _empty_nomatch_6state() -> dict[str, int]:
    return {
        "n": 0,
        "early_refusal": 0,
        "absent_support": 0,
        "censored_boundary": 0,
        "rejected_weak_evidence": 0,
        "rejected_contradiction": 0,
        "false_acceptance_agreement": 0,
    }


def _tally_nomatch(bucket: dict[str, int], chk: Mapping[str, Any]) -> None:
    oc = str(chk["outcome"])
    if oc == "early_refusal":
        bucket["early_refusal"] += 1
    elif oc == "absent_support":
        bucket["absent_support"] += 1
    elif oc == "censored_boundary":
        bucket["censored_boundary"] += 1
    elif oc == "weak_evidence":
        bucket["rejected_weak_evidence"] += 1
    elif oc == "contradiction":
        bucket["rejected_contradiction"] += 1
    elif oc == "agreement":
        bucket["false_acceptance_agreement"] += 1


def _eval_full_patch_ref_arm(
    ia: np.ndarray,
    ma: np.ndarray,
    ib: np.ndarray,
    mb: np.ndarray,
    cm: np.ndarray,
    pitch_um: float,
    *,
    use_dog: bool,
) -> dict[str, Any]:
    prefix = "MaskNorm_DoG" if use_dog else "Raw_CT"
    if use_dog:
        a_in, ma_in = compute_mask_normalized_dog_2d(ia, ma, pitch_um)
        b_in, mb_in = compute_mask_normalized_dog_2d(ib, mb, pitch_um)
    else:
        a_in, ma_in, b_in, mb_in = ia, ma, ib, mb
    fw = evaluate_b2_score_surface_both_peak_rules(a_in, ma_in, b_in, mb_in, pitch_um, precomputed_prefix=prefix)["distinct_outside_lobe"]
    rv = evaluate_b2_score_surface_both_peak_rules(b_in, mb_in, a_in, ma_in, pitch_um, precomputed_prefix=prefix)["distinct_outside_lobe"]
    both = bool(fw["identifiable"] and rv["identifiable"] and fw["applied_shift_uv_px"] is not None)
    s_p = fw["applied_shift_uv_px"] if both else None
    return {
        "fit_two_dir_pass": both,
        "frozen_shift_ab_uv_px": None if s_p is None else [round(float(s_p[0]), 4), round(float(s_p[1]), 4)],
        "int_local": evaluate_target_local_consistency_check_v2(a_in, ma_in, b_in, mb_in, cm, s_p, pitch_um, refine_subpixel=False),
        "sub_local": evaluate_target_local_consistency_check_v2(a_in, ma_in, b_in, mb_in, cm, s_p, pitch_um, refine_subpixel=True),
    }


def _run_2d_pair_three_paths(
    ia: np.ndarray,
    ma: np.ndarray,
    ib: np.ndarray,
    mb: np.ndarray,
    cm: np.ndarray,
    pitch_um: float,
    *,
    run_full_patch: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if run_full_patch:
        out["full_patch_reference"] = {
            "Raw_CT": _eval_full_patch_ref_arm(ia, ma, ib, mb, cm, pitch_um, use_dog=False),
            "MaskNorm_DoG": _eval_full_patch_ref_arm(ia, ma, ib, mb, cm, pitch_um, use_dog=True),
        }
    sa, sb, p_ab, p_ba, vshp = _wrap_2d_pair_as_planar_surfaces(ia, ma, ib, mb, pitch_um)
    rad = compute_exact_finite_reserve_radii_px(pitch_um, use_dog_context=True)
    dom_sd = build_locality_domain_with_availability_audit(
        sa, sb, p_ab, p_ba, cm, vshp, r_a_px=rad["strict_r_a_px"], r_b_on_a_px=rad["strict_r_b_on_a_px"]
    )
    rad_r = compute_exact_finite_reserve_radii_px(pitch_um, use_dog_context=False)
    dom_sr = build_locality_domain_with_availability_audit(
        sa, sb, p_ab, p_ba, cm, vshp, r_a_px=rad_r["strict_r_a_px"], r_b_on_a_px=rad_r["strict_r_b_on_a_px"]
    )
    dom_fc = build_locality_domain_with_availability_audit(
        sa, sb, p_ab, p_ba, cm, vshp, r_a_px=rad["full_context_r_a_px"], r_b_on_a_px=rad["full_context_r_b_on_a_px"]
    )
    sd_res = evaluate_locality_domain_with_same_mask_raw_comparators(sa, sb, p_ab, p_ba, dom_sd, cm, vshp, eval_dog=True, eval_raw=False)
    sr_res = evaluate_locality_domain_with_same_mask_raw_comparators(sa, sb, p_ab, p_ba, dom_sr, cm, vshp, eval_dog=False, eval_raw=True)
    fc_res = evaluate_locality_domain_with_same_mask_raw_comparators(sa, sb, p_ab, p_ba, dom_fc, cm, vshp, eval_dog=True, eval_raw=True, eval_raw_at_dog_proposal=True)
    out["strict_target_only_flank"] = {
        "MaskNorm_DoG": sd_res["MaskNorm_DoG"],
        "Raw_CT": sr_res["Raw_CT_on_same_context_masks"],
    }
    out["full_context_buffered_flank"] = {
        "MaskNorm_DoG": fc_res["MaskNorm_DoG"],
        "Raw_CT_on_same_context_masks": fc_res["Raw_CT_on_same_context_masks"],
        "Raw_CT_at_same_DoG_proposal": fc_res["Raw_CT_at_same_DoG_proposal"],
    }
    return out


# =============================================================================
# 4. UNIFIED KNOWN-TRUTH REPLAYS (WARPS, FAMILY 9 SPLIT, STRESS, BORROWED CTX)
# =============================================================================


def replay_24_warps_three_paths(real_ct_patches: Sequence[Mapping[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    """Replay the exact 24 real-CT elastic-warp draws through full-patch, strict, and full-context paths."""
    rng = np.random.default_rng(seed)
    paths_arms = (
        ("full_patch_reference", "Raw_CT"),
        ("full_patch_reference", "MaskNorm_DoG"),
        ("strict_target_only_flank", "Raw_CT"),
        ("strict_target_only_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "Raw_CT_on_same_context_masks"),
        ("full_context_buffered_flank", "Raw_CT_at_same_DoG_proposal"),
    )
    agg = {
        f"{p}::{a}": {"int": _empty_6state(), "sub": _empty_6state(), "med_errs": [], "postfilter_lt64": 0}
        for p, a in paths_arms
    }
    max_resid = 0.0
    max_row_sum = 0.0
    tot_px = 0
    obs_px = 0
    key_cases: dict[str, Any] = {}

    for patch in real_ct_patches:
        img = np.asarray(patch["ct_mid"], dtype=np.float64)
        mask = np.asarray(patch["valid_mask"], dtype=bool) & np.isfinite(img)
        cm = np.asarray(patch["comp_mask"], dtype=bool) & mask
        pitch = float(patch["pitch_um"])
        if int(np.sum(cm)) < 16 or int(np.sum(mask)) < 256:
            continue
        h, w = img.shape
        du0 = float(rng.uniform(-9.0, 9.0))
        dv0 = float(rng.uniform(-9.0, 9.0))
        amp_px = float(rng.uniform(10.0, 18.0)) / pitch
        per_u, per_v = max(64.0, float(h)), max(64.0, float(w))

        def field_fn(u_a: np.ndarray, v_a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return (
                du0 + amp_px * np.sin(2.0 * math.pi * v_a / per_v + 0.4),
                dv0 + amp_px * np.cos(2.0 * math.pi * u_a / per_u - 0.3),
            )

        uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        du_f, dv_f = field_fn(uu, vv)
        src_u, src_v = uu - du_f, vv - dv_f
        in_b = (src_u >= 0.0) & (src_u <= h - 1.0) & (src_v >= 0.0) & (src_v <= w - 1.0)
        val_clean = np.where(mask, img, float(np.median(img[mask])))
        ib_raw = ndi.map_coordinates(val_clean, [np.clip(src_u, 0, h - 1), np.clip(src_v, 0, w - 1)], order=1, mode="nearest")
        mb_raw = ndi.map_coordinates(mask.astype(np.float64), [np.clip(src_u, 0, h - 1), np.clip(src_v, 0, w - 1)], order=1, mode="constant", cval=0.0) >= 0.99
        mb = in_b & mb_raw
        yn = np.linspace(-1.0, 1.0, h)[:, None]
        xn = np.linspace(-1.0, 1.0, w)[None, :]
        ia = np.where(mask, img + 15.0 * (0.6 * yn + 0.4 * xn) + rng.normal(0.0, 2.2, (h, w)), np.nan)
        ib = np.where(mb, ib_raw - 15.0 * (0.4 * yn - 0.6 * xn + 0.35 * (yn * yn + xn * xn)) + rng.normal(0.0, 2.2, (h, w)), np.nan)

        sol = solve_forward_displacement_from_inverse_warp_v2(
            uu[cm], vv[cm], field_fn, mb, (h, w), sinusoidal_amp_px=amp_px, sinusoidal_periods_uv=(per_u, per_v)
        )
        tot_px += sol["n_total"]
        obs_px += sol["n_observable"]
        max_resid = max(max_resid, float(sol["max_inverse_residual_px"]))
        max_row_sum = max(max_row_sum, float(sol["analytic_l_inf_row_sum_bound"]))
        obs_m = sol["observable_mask"]

        res_3 = _run_2d_pair_three_paths(ia, mask, ib, mb, cm, pitch, run_full_patch=True)
        cid = str(patch["component_id"])
        rec_c: dict[str, Any] = {}
        for pname, aname in paths_arms:
            d = res_3[pname][aname]
            b = agg[f"{pname}::{aname}"]
            b["int"]["n"] += 1
            b["sub"]["n"] += 1
            if "postfilter_target_px" in d and d["fit_two_dir_pass"] and d["postfilter_target_px"] < 64:
                b["postfilter_lt64"] += 1
            if not d["fit_two_dir_pass"] or d["frozen_shift_ab_uv_px"] is None:
                b["int"]["early_refusal"] += 1
                b["sub"]["early_refusal"] += 1
                rec_c[f"{pname}::{aname}"] = {"fit_pass": False, "err_um": None, "sub_outcome": "early_refusal"}
                continue
            su, sv = float(d["frozen_shift_ab_uv_px"][0]), float(d["frozen_shift_ab_uv_px"][1])
            err_med = round(float(np.median(np.hypot(su - sol["true_du"][obs_m], sv - sol["true_dv"][obs_m]) * pitch)), 4)
            is_wrong = err_med > SYNTH_TRUTH_TOL_UM
            b["med_errs"].append(err_med)
            b["int"]["wrong_n" if is_wrong else "correct_n"] += 1
            b["sub"]["wrong_n" if is_wrong else "correct_n"] += 1
            _tally_6state(b["int"], d["int_local"], is_wrong)
            _tally_6state(b["sub"], d["sub_local"], is_wrong)
            rec_c[f"{pname}::{aname}"] = {
                "fit_pass": True,
                "err_um": err_med,
                "wrong": is_wrong,
                "postfilter_px": d.get("postfilter_target_px"),
                "int_outcome": d["int_local"]["outcome"],
                "sub_outcome": d["sub_local"]["outcome"],
            }
        if cid in ("PHerc0813_B02_w04_cc1821", "PHerc0813_B02_w05_cc1801"):
            key_cases[cid] = rec_c

    summary = {}
    for k, b in agg.items():
        summary[k] = {
            "median_of_target_medians_um": round(float(np.median(b["med_errs"])), 4) if b["med_errs"] else None,
            "postfilter_lt64_among_fit_pass": b["postfilter_lt64"],
            "integer_local": b["int"],
            "subpixel_local": b["sub"],
        }
    return {
        "seed": seed,
        "n_patches": len(real_ct_patches),
        "total_target_px": tot_px,
        "total_observable_valid_px": obs_px,
        "max_inverse_residual_px": max_resid,
        "max_analytic_l_inf_row_sum_bound": round(max_row_sum, 6),
        "analytic_contraction_proven_all": bool(max_row_sum < 1.0),
        "paths": summary,
        "key_missed_cases": key_cases,
    }


def replay_family9_split_three_paths(*, seed: int = 42, pitch_um: float = 8.640, h: int = 128, w: int = 128) -> dict[str, Any]:
    """Split Family 9 unrelated (`no-match`) from discordant-shift (`known-shift`) and paired controls."""
    rng = np.random.default_rng(seed)
    ones = np.ones((h, w), dtype=bool)
    # Advance RNG identically to Round 10.3 Family 3 so Family 9 draws match byte-for-byte
    for k in range(12):
        _ = rng.uniform(-8.0, 8.0)
        _ = rng.uniform(-8.0, 8.0)
        _ = rng.uniform(1.5, 3.0)
        _ = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        _ = rng.normal(0.0, 2.0, (h, w))
        _ = rng.normal(0.0, 2.0, (h, w))

    decoy_shift = (4.25, -3.50)
    discord_shift = (-7.50, 6.25)
    target_mask = np.zeros((h, w), dtype=bool)
    target_mask[68:100, 68:100] = True
    target_box = np.zeros((h, w), dtype=bool)
    target_box[64:104, 64:104] = True

    paths_arms = (
        ("full_patch_reference", "Raw_CT"),
        ("full_patch_reference", "MaskNorm_DoG"),
        ("strict_target_only_flank", "Raw_CT"),
        ("strict_target_only_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "Raw_CT_on_same_context_masks"),
        ("full_context_buffered_flank", "Raw_CT_at_same_DoG_proposal"),
    )
    unrel_agg = {f"{p}::{a}": {"int": _empty_nomatch_6state(), "sub": _empty_nomatch_6state()} for p, a in paths_arms}
    disc_agg = {f"{p}::{a}": {"int": _empty_6state(), "sub": _empty_6state()} for p, a in paths_arms}
    ctrl_agg = {f"{p}::{a}": {"int": _empty_6state(), "sub": _empty_6state()} for p, a in paths_arms}

    for k in range(12):
        mode = "unrelated_target" if k < 6 else "discordant_shift_target"
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + rng.normal(0.0, 2.0, (h, w))
        flank = _shift_image(base, decoy_shift[0], decoy_shift[1])
        right = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0) if mode == "unrelated_target" else _shift_image(base, discord_shift[0], discord_shift[1])
        n_b = rng.normal(0.0, 2.0, (h, w))
        ib_decoy = flank.copy()
        ib_decoy[target_box] = right[target_box]
        ib_decoy = ib_decoy + n_b
        ib_ctrl = flank + n_b

        r_dec = _run_2d_pair_three_paths(ia, ones, ib_decoy, ones, target_mask, pitch_um, run_full_patch=True)
        r_ctl = _run_2d_pair_three_paths(ia, ones, ib_ctrl, ones, target_mask, pitch_um, run_full_patch=True)

        for pname, aname in paths_arms:
            key = f"{pname}::{aname}"
            dd = r_dec[pname][aname]
            dc = r_ctl[pname][aname]
            if mode == "unrelated_target":
                # Never assign a fictitious target error to unrelated tissue!
                unrel_agg[key]["int"]["n"] += 1
                unrel_agg[key]["sub"]["n"] += 1
                _tally_nomatch(unrel_agg[key]["int"], dd["int_local"])
                _tally_nomatch(unrel_agg[key]["sub"], dd["sub_local"])
            else:
                disc_agg[key]["int"]["n"] += 1
                disc_agg[key]["sub"]["n"] += 1
                if dd["fit_two_dir_pass"] and dd["frozen_shift_ab_uv_px"] is not None:
                    err_um = math.hypot(dd["frozen_shift_ab_uv_px"][0] - discord_shift[0], dd["frozen_shift_ab_uv_px"][1] - discord_shift[1]) * pitch_um
                    iw = err_um > SYNTH_TRUTH_TOL_UM
                    disc_agg[key]["int"]["wrong_n" if iw else "correct_n"] += 1
                    disc_agg[key]["sub"]["wrong_n" if iw else "correct_n"] += 1
                    _tally_6state(disc_agg[key]["int"], dd["int_local"], iw)
                    _tally_6state(disc_agg[key]["sub"], dd["sub_local"], iw)
                else:
                    disc_agg[key]["int"]["early_refusal"] += 1
                    disc_agg[key]["sub"]["early_refusal"] += 1

            ctrl_agg[key]["int"]["n"] += 1
            ctrl_agg[key]["sub"]["n"] += 1
            if dc["fit_two_dir_pass"] and dc["frozen_shift_ab_uv_px"] is not None:
                err_c = math.hypot(dc["frozen_shift_ab_uv_px"][0] - decoy_shift[0], dc["frozen_shift_ab_uv_px"][1] - decoy_shift[1]) * pitch_um
                iw_c = err_c > SYNTH_TRUTH_TOL_UM
                ctrl_agg[key]["int"]["wrong_n" if iw_c else "correct_n"] += 1
                ctrl_agg[key]["sub"]["wrong_n" if iw_c else "correct_n"] += 1
                _tally_6state(ctrl_agg[key]["int"], dc["int_local"], iw_c)
                _tally_6state(ctrl_agg[key]["sub"], dc["sub_local"], iw_c)
            else:
                ctrl_agg[key]["int"]["early_refusal"] += 1
                ctrl_agg[key]["sub"]["early_refusal"] += 1

    return {
        "seed": seed,
        "pitch_um": pitch_um,
        "unrelated_no_correspondence_n6": unrel_agg,
        "discordant_shift_known_truth_n6": disc_agg,
        "paired_correct_controls_n12": ctrl_agg,
    }


def replay_seed42102_boundary_stress_flank_only(
    *,
    seed: int = 42102,
    canvas_size: int = 224,
    include_full_patch_ref: bool = True,
) -> dict[str, Any]:
    """Run Seed-42102 paired boundary stress through strict and full-context flank-only paths."""
    w = int(canvas_size)
    ctr = w // 2
    ones = np.ones((w, w), dtype=bool)
    flank_s = np.array([4.25, -3.5])
    radius_list = (0.0, 20.0, 28.0, 40.0)
    paths_arms: list[tuple[str, str]] = []
    if include_full_patch_ref:
        paths_arms.extend([("full_patch_reference", "Raw_CT"), ("full_patch_reference", "MaskNorm_DoG")])
    paths_arms.extend([
        ("strict_target_only_flank", "Raw_CT"),
        ("strict_target_only_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "Raw_CT_on_same_context_masks"),
        ("full_context_buffered_flank", "Raw_CT_at_same_DoG_proposal"),
    ])

    table: dict[str, Any] = {
        f"{int(r)}um": {f"{p}::{a}": {"int": _empty_6state(), "sub": _empty_6state()} for p, a in paths_arms}
        for r in radius_list
    }
    for p_cur in (8.640, 9.362):
        rng_s = np.random.default_rng(seed)
        for k in range(16):
            base = _make_textured_sheet(rng_s, w, w, p_cur)
            a_s = base + rng_s.normal(0.0, 2.0, (w, w))
            noise_s = rng_s.normal(0.0, 2.0, (w, w))
            plain = _shift_image(base, float(flank_s[0]), float(flank_s[1]))
            theta = 2.0 * math.pi * k / 16.0
            for radius in radius_list:
                r_key = f"{int(radius)}um"
                true_shift = flank_s + radius * np.array([math.sin(theta), math.cos(theta)]) / p_cur
                local = _shift_image(base, float(true_shift[0]), float(true_shift[1]))
                for size in (16, 32):
                    half = size // 2
                    cm_s = np.zeros((w, w), dtype=bool)
                    cm_s[ctr - half : ctr + half, ctr - half : ctr + half] = True
                    sup_s = np.zeros_like(cm_s)
                    sup_s[ctr - half - 11 : ctr + half + 11, ctr - half - 11 : ctr + half + 11] = True
                    b_s = np.where(sup_s, local, plain) + noise_s
                    res_3 = _run_2d_pair_three_paths(a_s, ones, b_s, ones, cm_s, p_cur, run_full_patch=include_full_patch_ref)
                    for pname, aname in paths_arms:
                        key = f"{pname}::{aname}"
                        d = res_3[pname][aname]
                        b = table[r_key][key]
                        b["int"]["n"] += 1
                        b["sub"]["n"] += 1
                        if not d["fit_two_dir_pass"] or d["frozen_shift_ab_uv_px"] is None:
                            b["int"]["early_refusal"] += 1
                            b["sub"]["early_refusal"] += 1
                            continue
                        sh = np.asarray(d["frozen_shift_ab_uv_px"], dtype=np.float64)
                        is_wrong = float(np.linalg.norm(true_shift - sh) * p_cur) > SYNTH_TRUTH_TOL_UM
                        b["int"]["wrong_n" if is_wrong else "correct_n"] += 1
                        b["sub"]["wrong_n" if is_wrong else "correct_n"] += 1
                        _tally_6state(b["int"], d["int_local"], is_wrong)
                        _tally_6state(b["sub"], d["sub_local"], is_wrong)
    return {"seed": seed, "canvas_size": w, "n_conditions_per_method": 256, "table": table}


def run_borrowed_context_unrelated_target_benchmark(
    *,
    seed: int = 42104,
    canvas_size: int = 224,
    draws_per_cell: int = 16,
) -> dict[str, Any]:
    """Test unrelated target inside matching `R_dog` context vs unrelated context vs true match."""
    w = int(canvas_size)
    ctr = w // 2
    ones = np.ones((w, w), dtype=bool)
    flank_s = (4.25, -3.50)
    rng = np.random.default_rng(seed)
    arms = (
        ("strict_target_only_flank", "MaskNorm_DoG"),
        ("strict_target_only_flank", "Raw_CT"),
        ("full_context_buffered_flank", "MaskNorm_DoG"),
        ("full_context_buffered_flank", "Raw_CT_on_same_context_masks"),
        ("full_context_buffered_flank", "Raw_CT_at_same_DoG_proposal"),
    )
    cells: dict[str, Any] = {}
    for p_cur in (8.640, 9.362):
        r_dog = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / p_cur) + 0.5)
        for side in (14, 24):
            ckey = f"p{str(p_cur).replace('.', 'p')}_s{side}"
            half = side // 2
            u0, u1 = ctr - half, ctr + half
            cm = np.zeros((w, w), dtype=bool)
            cm[u0:u1, u0:u1] = True
            du0, du1 = int(math.floor(u0 + flank_s[0])) - 1, int(math.ceil(u1 + flank_s[0])) + 1
            dv0, dv1 = int(math.floor(u0 + flank_s[1])) - 1, int(math.ceil(u1 + flank_s[1])) + 1
            dest_tight = np.zeros((w, w), dtype=bool)
            dest_tight[du0:du1, dv0:dv1] = True
            dest_wide = np.zeros((w, w), dtype=bool)
            dest_wide[max(0, du0 - r_dog) : min(w, du1 + r_dog), max(0, dv0 - r_dog) : min(w, dv1 + r_dog)] = True

            c_true = {f"{p}::{a}": {"int": _empty_6state(), "sub": _empty_6state()} for p, a in arms}
            c_match_ctx = {f"{p}::{a}": {"int": _empty_nomatch_6state(), "sub": _empty_nomatch_6state()} for p, a in arms}
            c_unrel_ctx = {f"{p}::{a}": {"int": _empty_nomatch_6state(), "sub": _empty_nomatch_6state()} for p, a in arms}

            for _ in range(draws_per_cell):
                base = _make_textured_sheet(rng, w, w, p_cur)
                unrel = _make_textured_sheet(rng, w, w, p_cur)
                na = rng.normal(0.0, 2.0, (w, w))
                nb = rng.normal(0.0, 2.0, (w, w))
                ia = base + na
                flank = _shift_image(base, flank_s[0], flank_s[1])
                ib_true = flank + nb
                ib_mc = np.where(dest_tight, unrel, flank) + nb
                ib_uc = np.where(dest_wide, unrel, flank) + nb

                rt = _run_2d_pair_three_paths(ia, ones, ib_true, ones, cm, p_cur, run_full_patch=False)
                rm = _run_2d_pair_three_paths(ia, ones, ib_mc, ones, cm, p_cur, run_full_patch=False)
                ru = _run_2d_pair_three_paths(ia, ones, ib_uc, ones, cm, p_cur, run_full_patch=False)
                for pname, aname in arms:
                    ak = f"{pname}::{aname}"
                    dt = rt[pname][aname]
                    c_true[ak]["int"]["n"] += 1
                    c_true[ak]["sub"]["n"] += 1
                    if dt["fit_two_dir_pass"] and dt["frozen_shift_ab_uv_px"] is not None:
                        iw = math.hypot(dt["frozen_shift_ab_uv_px"][0] - flank_s[0], dt["frozen_shift_ab_uv_px"][1] - flank_s[1]) * p_cur > SYNTH_TRUTH_TOL_UM
                        c_true[ak]["int"]["wrong_n" if iw else "correct_n"] += 1
                        c_true[ak]["sub"]["wrong_n" if iw else "correct_n"] += 1
                        _tally_6state(c_true[ak]["int"], dt["int_local"], iw)
                        _tally_6state(c_true[ak]["sub"], dt["sub_local"], iw)
                    else:
                        c_true[ak]["int"]["early_refusal"] += 1
                        c_true[ak]["sub"]["early_refusal"] += 1
                    c_match_ctx[ak]["int"]["n"] += 1
                    c_match_ctx[ak]["sub"]["n"] += 1
                    _tally_nomatch(c_match_ctx[ak]["int"], rm[pname][aname]["int_local"])
                    _tally_nomatch(c_match_ctx[ak]["sub"], rm[pname][aname]["sub_local"])
                    c_unrel_ctx[ak]["int"]["n"] += 1
                    c_unrel_ctx[ak]["sub"]["n"] += 1
                    _tally_nomatch(c_unrel_ctx[ak]["int"], ru[pname][aname]["int_local"])
                    _tally_nomatch(c_unrel_ctx[ak]["sub"], ru[pname][aname]["sub_local"])

            cells[ckey] = {
                "pitch_um": p_cur,
                "target_side_px": side,
                "r_dog_px": r_dog,
                "paired_true_match": c_true,
                "unrelated_target_matching_context": c_match_ctx,
                "unrelated_target_and_unrelated_context": c_unrel_ctx,
            }
    return {"seed": seed, "canvas_size": w, "draws_per_cell": draws_per_cell, "cells": cells}
