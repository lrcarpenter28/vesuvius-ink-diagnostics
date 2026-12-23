"""Round 10.2 Track 1 — Two-Direction `B2`, Pre-Split Zero-Shared-Footprint Transfer,
Known Local-Distortion Landmark Test, Partial-Copy Decoy Control, and Vectorized `B1` Common Bins.

Strictly reuses frozen Round 10.1 constants and evaluators from `vesuvius_lab.round10_1_b1_b2`
with ZERO edits to any historical source file (preserving 100% of Ada's manifest SHA-256 locks).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab.round10_1_b1_b2 import (
    B2_ARMS,
    B2_MIN_HELDOUT_ZNCC,
    B2_SEARCH_RADIUS_UM,
    DOG_SIGMA_COARSE_UM,
    FROZEN_ROUND10_1_CONSTANTS,
    SYNTH_MAX_ACCEPTED_WRONG_RATE,
    SYNTH_MAX_MEDIAN_ERR_UM,
    SYNTH_TRUTH_TOL_UM,
    _cell_area_map,
    _make_textured_sheet,
    _shift_image,
    compute_mask_normalized_dog_2d,
    evaluate_b2_score_surface_both_peak_rules,
)
from vesuvius_lab.round10_integration import (
    _batch_trilinear_corner_ids,
    _bilinear_interp_strict_2d,
    compose_registered_neighbor_coords_uv,
    project_neighbor_to_target_physical_grid,
)


# =============================================================================
# 1. EXPLICIT TWO-DIRECTION NATIVE B2 + TARGET-COMPONENT 3D ROUND-TRIP
# =============================================================================


def _compute_roundtrip_arrays(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    s_ab: Sequence[float],
    s_ba: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(dist_3d_um, dist_uv_um, support_mask)` on `surf_a`'s grid."""
    pitch = float(surf_a.pitch_um)
    ga = op10a.compute_two_tangent_geometry(surf_a)
    orig = ga["mid_pos_zyx"]
    valid_a = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
    ub_reg, vb_reg, ok_ab = compose_registered_neighbor_coords_uv(
        proj_ab["ub0_map"], proj_ab["vb0_map"], proj_ab["proj_valid_mask"],
        (float(s_ab[0]), float(s_ab[1])), surf_b.shape_uv,
    )
    ua_rev, va_rev, ok_ba = compose_registered_neighbor_coords_uv(
        proj_ba["ub0_map"], proj_ba["vb0_map"], proj_ba["proj_valid_mask"],
        (float(s_ba[0]), float(s_ba[1])), surf_a.shape_uv,
    )
    ha, wa = surf_a.shape_uv
    d3 = np.full((ha, wa), np.nan, dtype=np.float64)
    duv = np.full((ha, wa), np.nan, dtype=np.float64)
    sup = np.zeros((ha, wa), dtype=bool)
    if not (np.any(ok_ab) and np.any(ok_ba)):
        return d3, duv, sup
    ua_back, oku = _bilinear_interp_strict_2d(ua_rev, ok_ba, ub_reg, vb_reg)
    va_back, okv = _bilinear_interp_strict_2d(va_rev, ok_ba, ub_reg, vb_reg)
    p_back, okp = _bilinear_interp_strict_2d(orig, valid_a, ua_back, va_back)
    sup = ok_ab & oku & okv & okp & valid_a
    if np.any(sup):
        uu, vv = np.meshgrid(np.arange(ha, dtype=np.float64), np.arange(wa, dtype=np.float64), indexing="ij")
        d3[sup] = np.linalg.norm(p_back[sup] - orig[sup], axis=-1) * pitch
        duv[sup] = np.hypot(ua_back[sup] - uu[sup], va_back[sup] - vv[sup]) * pitch
    return d3, duv, sup


def _summarize_mask_dist(dist_um: np.ndarray, mask: np.ndarray, denom_px: int) -> dict[str, Any]:
    vals = dist_um[mask]
    n_val = int(vals.size)
    med = round(float(np.median(vals)), 4) if n_val > 0 else None
    p95 = round(float(np.percentile(vals, 95.0)), 4) if n_val > 0 else None
    return {
        "n_valid_px": n_val,
        "denom_px": int(denom_px),
        "coverage_frac": round(n_val / max(1, int(denom_px)), 4),
        "median_um": med,
        "p95_um": p95,
        "p95_gt_40um": bool(p95 is not None and p95 > 40.0),
    }


def evaluate_two_direction_b2_and_component_cycle(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    comp_mask_a: np.ndarray,
) -> dict[str, Any]:
    """Evaluate all 4 frozen `B2` arms in both native directions with patch & target-component round-trips."""
    pitch = float(surf_a.pitch_um)
    ct_a = surf_a.ct_stack[:, :, 0]
    ma = surf_a.valid_surface_2d & np.isfinite(ct_a)
    ct_ba = proj_ab["ct_b_on_a"]
    mba = proj_ab["proj_valid_mask"] & np.isfinite(ct_ba)

    ct_b = surf_b.ct_stack[:, :, 0]
    mb = surf_b.valid_surface_2d & np.isfinite(ct_b)
    ct_ab = proj_ba["ct_b_on_a"]
    mab = proj_ba["proj_valid_mask"] & np.isfinite(ct_ab)

    raw_fwd = evaluate_b2_score_surface_both_peak_rules(ct_a, ma, ct_ba, mba, pitch, precomputed_prefix="Raw_CT")
    raw_rev = evaluate_b2_score_surface_both_peak_rules(ct_b, mb, ct_ab, mab, pitch, precomputed_prefix="Raw_CT")

    da, mda = compute_mask_normalized_dog_2d(ct_a, ma, pitch)
    dba, mdba = compute_mask_normalized_dog_2d(ct_ba, mba, pitch)
    db, mdb = compute_mask_normalized_dog_2d(ct_b, mb, pitch)
    dab, mdab = compute_mask_normalized_dog_2d(ct_ab, mab, pitch)

    dog_fwd = evaluate_b2_score_surface_both_peak_rules(da, mda, dba, mdba, pitch, precomputed_prefix="MaskNorm_DoG")
    dog_rev = evaluate_b2_score_surface_both_peak_rules(db, mdb, dab, mdab, pitch, precomputed_prefix="MaskNorm_DoG")

    cm = np.asarray(comp_mask_a, dtype=bool)
    comp_px = int(np.sum(cm))
    patch_px = int(np.sum(ma))

    mapping = (
        ("Raw_CT+Legacy_3px", raw_fwd["legacy_3px"], raw_rev["legacy_3px"]),
        ("Raw_CT+Distinct_Outside_Lobe", raw_fwd["distinct_outside_lobe"], raw_rev["distinct_outside_lobe"]),
        ("MaskNorm_DoG+Legacy_3px", dog_fwd["legacy_3px"], dog_rev["legacy_3px"]),
        ("MaskNorm_DoG+Distinct_Outside_Lobe", dog_fwd["distinct_outside_lobe"], dog_rev["distinct_outside_lobe"]),
    )

    arms_out: dict[str, Any] = {}
    rt_cache: dict[tuple[tuple[float, float], tuple[float, float]], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for arm_name, fwd, rev in mapping:
        f_id = bool(fwd["identifiable"])
        r_id = bool(rev["identifiable"])
        two_id = bool(f_id and r_id)
        disc = bool(f_id and (not r_id))
        f_fit = fwd["fitted_shift_uv_px"]
        r_fit = rev["fitted_shift_uv_px"]
        diag_patch: Optional[dict[str, Any]] = None
        diag_comp: Optional[dict[str, Any]] = None
        diag_uv_comp: Optional[dict[str, Any]] = None
        if f_fit is not None and r_fit is not None:
            key = ((round(f_fit[0], 10), round(f_fit[1], 10)), (round(r_fit[0], 10), round(r_fit[1], 10)))
            if key not in rt_cache:
                rt_cache[key] = _compute_roundtrip_arrays(surf_a, surf_b, proj_ab, proj_ba, f_fit, r_fit)
            d3, duv, sup = rt_cache[key]
            diag_patch = _summarize_mask_dist(d3, sup, patch_px)
            diag_comp = _summarize_mask_dist(d3, sup & cm, comp_px)
            diag_uv_comp = _summarize_mask_dist(duv, sup & cm, comp_px)

        arms_out[arm_name] = {
            "arm": arm_name,
            "forward_identifiable": f_id,
            "forward_status": fwd["status"],
            "forward_fitted_shift_uv_px": f_fit,
            "forward_applied_shift_uv_px": fwd["applied_shift_uv_px"],
            "forward_peak_zncc": fwd["peak_zncc"],
            "forward_heldout_zncc": fwd["heldout_zncc"],
            "forward_peak_margin": fwd["peak_margin"],
            "forward_cycle_error_um": fwd["cycle_error_um"],
            "reverse_identifiable": r_id,
            "reverse_status": rev["status"],
            "reverse_reasons": rev["reasons"],
            "reverse_fitted_shift_uv_px": r_fit,
            "reverse_applied_shift_uv_px": rev["applied_shift_uv_px"],
            "reverse_peak_zncc": rev["peak_zncc"],
            "reverse_heldout_zncc": rev["heldout_zncc"],
            "reverse_peak_margin": rev["peak_margin"],
            "two_direction_identifiable": two_id,
            "discordant_forward_pass_reverse_fail": disc,
            "two_direction_applied_shift_ab_uv_px": f_fit if two_id else None,
            "diagnostic_roundtrip_patch": diag_patch,
            "diagnostic_roundtrip_component": diag_comp,
            "diagnostic_roundtrip_component_uv": diag_uv_comp,
            "applied_two_direction_roundtrip_component": diag_comp if two_id else None,
        }
    return {"component_px": comp_px, "patch_valid_px": patch_px, "arms": arms_out}


# =============================================================================
# 2. STRICTLY PRE-SPLIT, ZERO-SHARED-FOOTPRINT EXPLORATORY STRIP TRANSFER
# =============================================================================


def _unique_active_voxels(pts_zyx: np.ndarray, vol_shape: Tuple[int, int, int]) -> set[int]:
    if pts_zyx.shape[0] == 0:
        return set()
    ids = _batch_trilinear_corner_ids(pts_zyx, vol_shape).reshape(-1)
    return set(int(v) for v in ids[ids >= 0].tolist())


def _trim_3d_separated_masks(
    pts_mid: np.ndarray,
    mask_fit: np.ndarray,
    mask_res: np.ndarray,
    vol_shape: Tuple[int, int, int],
    *,
    min_3d_sep_vx: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray, int, Optional[float]]:
    """Trim boundary pixels so `fit` and `reserved` share ZERO 3D trilinear source voxels."""
    mf = mask_fit & np.all(np.isfinite(pts_mid), axis=-1)
    mr = mask_res & np.all(np.isfinite(pts_mid), axis=-1)
    if not np.any(mf) or not np.any(mr):
        return mf, mr, 0, None

    fu, fv = np.where(mf)
    ru, rv = np.where(mr)
    p_fit = pts_mid[fu, fv]
    p_res = pts_mid[ru, rv]
    # Remove any fit pixel within min_3d_sep_vx of any reserved pixel
    tree_r = cKDTree(p_res)
    df, _ = tree_r.query(p_fit, k=1)
    keep_f = df > float(min_3d_sep_vx)
    mf2 = np.zeros_like(mf)
    mf2[fu[keep_f], fv[keep_f]] = True
    if not np.any(mf2):
        return mf2, mr, 0, None

    # Double-check exact trilinear voxel intersection; trim any residual toucher from fit
    p_fit2 = pts_mid[mf2]
    v_fit = _unique_active_voxels(p_fit2, vol_shape)
    v_res = _unique_active_voxels(p_res, vol_shape)
    shared = v_fit & v_res
    if shared:
        f2u, f2v = np.where(mf2)
        ids = _batch_trilinear_corner_ids(pts_mid[f2u, f2v], vol_shape)
        bad = np.isin(ids, np.fromiter(shared, dtype=np.int64)).any(axis=-1)
        mf2[f2u[bad], f2v[bad]] = False
        v_fit = _unique_active_voxels(pts_mid[mf2], vol_shape)
        shared = v_fit & v_res

    if np.any(mf2) and np.any(mr):
        d_min_vx = float(np.min(tree_r.query(pts_mid[mf2], k=1)[0]))
    else:
        d_min_vx = None
    return mf2, mr, len(shared), d_min_vx


def evaluate_presplit_zero_shared_footprint_transfer(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    *,
    use_dog: bool,
    vol_shape_local: Optional[Tuple[int, int, int]] = None,
) -> dict[str, Any]:
    """Split raw CT domains BEFORE filtering/fitting/peak choice with verified 0 shared 3D voxels."""
    pitch = float(surf_a.pitch_um)
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    mid_a = ga["mid_pos_zyx"]
    mid_b = gb["mid_pos_zyx"]

    if vol_shape_local is None:
        all_pts = np.concatenate([
            mid_a[np.all(np.isfinite(mid_a), axis=-1)],
            mid_b[np.all(np.isfinite(mid_b), axis=-1)],
        ], axis=0)
        if all_pts.shape[0] == 0:
            return {"status": "no_finite_geometry"}
        hi = np.ceil(np.max(all_pts, axis=0)).astype(np.int64) + 8
        vol_shape_local = (max(32, int(hi[0])), max(32, int(hi[1])), max(32, int(hi[2])))

    moat_px = max(16, int(math.ceil(2.0 * (DOG_SIGMA_COARSE_UM / pitch))))
    out: dict[str, Any] = {
        "status": "not_evaluated",
        "use_dog": bool(use_dog),
        "moat_px": moat_px,
        "shared_source_voxel_count_a": None,
        "shared_source_voxel_count_b": None,
        "realized_min_3d_separation_a_um": None,
        "realized_min_3d_separation_b_um": None,
        "fit_shift_ab_uv_px": None,
        "fit_shift_ba_uv_px": None,
        "reserved_zncc": None,
        "reserved_joint_px": 0,
        "reserved_3d_cycle_median_um": None,
        "reserved_comp_3d_cycle_median_um": None,
    }

    ct_a = surf_a.ct_stack[:, :, 0].astype(np.float64)
    ma = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]) & np.isfinite(ct_a)
    ct_ba = proj_ab["ct_b_on_a"].astype(np.float64)
    mba = proj_ab["proj_valid_mask"] & np.isfinite(ct_ba)
    joint_a = ma & mba
    us_j, vs_j = np.where(joint_a)
    if us_j.size < 128:
        out["status"] = "insufficient_joint_area_for_presplit"
        return out

    span_u = int(us_j.max() - us_j.min() + 1)
    span_v = int(vs_j.max() - vs_j.min() + 1)
    axis = 0 if span_u >= span_v else 1
    span = max(span_u, span_v)
    if span < moat_px + 80:
        out["status"] = "insufficient_span_for_presplit_moat"
        return out

    lo_ax = int(us_j.min() if axis == 0 else vs_j.min())
    split_pos = lo_ax + int(0.60 * span)
    uu_a, vv_a = np.meshgrid(np.arange(ma.shape[0]), np.arange(ma.shape[1]), indexing="ij")
    coord_a = uu_a if axis == 0 else vv_a

    # Split A raw masks BEFORE DoG filtering and trim for 0 shared 3D trilinear source voxels
    fit_a_raw = ma & (coord_a < split_pos)
    res_a_raw = ma & (coord_a >= split_pos + moat_px)
    fit_a, res_a, sh_a, sep_a = _trim_3d_separated_masks(mid_a, fit_a_raw, res_a_raw, vol_shape_local, min_3d_sep_vx=2.5)
    out["shared_source_voxel_count_a"] = int(sh_a)
    out["realized_min_3d_separation_a_um"] = None if sep_a is None else round(sep_a * pitch, 3)

    # Split B native raw masks via projected A-coordinate map BEFORE DoG filtering
    ct_b = surf_b.ct_stack[:, :, 0].astype(np.float64)
    mb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"]) & np.isfinite(ct_b)
    ct_ab = proj_ba["ct_b_on_a"].astype(np.float64)
    mab = proj_ba["proj_valid_mask"] & np.isfinite(ct_ab)
    a_coord_on_b = proj_ba["ub0_map"] if axis == 0 else proj_ba["vb0_map"]
    ok_cb = proj_ba["proj_valid_mask"] & np.isfinite(a_coord_on_b)
    fit_b_raw = mb & ok_cb & (a_coord_on_b < float(split_pos))
    res_b_raw = mb & ok_cb & (a_coord_on_b >= float(split_pos + moat_px))
    fit_b, res_b, sh_b, sep_b = _trim_3d_separated_masks(mid_b, fit_b_raw, res_b_raw, vol_shape_local, min_3d_sep_vx=2.5)
    out["shared_source_voxel_count_b"] = int(sh_b)
    out["realized_min_3d_separation_b_um"] = None if sep_b is None else round(sep_b * pitch, 3)

    # Keep matching partner projections strictly inside fit / reserved halves
    mba_fit = mba & (coord_a < split_pos)
    mba_res = mba & (coord_a >= split_pos + moat_px)
    mab_fit = mab & ok_cb & (a_coord_on_b < float(split_pos))
    mab_res = mab & ok_cb & (a_coord_on_b >= float(split_pos + moat_px))

    if int(np.sum(fit_a & mba_fit)) < 48 or int(np.sum(res_a & mba_res)) < 24:
        out["status"] = "insufficient_presplit_strip_support_a"
        return out
    if int(np.sum(fit_b & mab_fit)) < 48:
        out["status"] = "insufficient_presplit_strip_support_b"
        return out

    if use_dog:
        ia_f, ma_f = compute_mask_normalized_dog_2d(ct_a, fit_a, pitch)
        ib_f, mb_f = compute_mask_normalized_dog_2d(ct_ba, mba_fit, pitch)
        ia_r, ma_r = compute_mask_normalized_dog_2d(ct_a, res_a, pitch)
        ib_r, mb_r = compute_mask_normalized_dog_2d(ct_ba, mba_res, pitch)
        jb_f, mbn_f = compute_mask_normalized_dog_2d(ct_b, fit_b, pitch)
        ja_f, man_f = compute_mask_normalized_dog_2d(ct_ab, mab_fit, pitch)
    else:
        ia_f, ma_f = ct_a, fit_a
        ib_f, mb_f = ct_ba, mba_fit
        ia_r, ma_r = ct_a, res_a
        ib_r, mb_r = ct_ba, mba_res
        jb_f, mbn_f = ct_b, fit_b
        ja_f, man_f = ct_ab, mab_fit

    if int(np.sum(ma_f)) < 32 or int(np.sum(mb_f)) < 32 or int(np.sum(ma_r)) < 16 or int(np.sum(mb_r)) < 16:
        out["status"] = "insufficient_filtered_presplit_support"
        return out
    if int(np.sum(mbn_f)) < 32 or int(np.sum(man_f)) < 32:
        out["status"] = "insufficient_filtered_presplit_reverse_support"
        return out

    max_lag = int(math.ceil(B2_SEARCH_RADIUS_UM / pitch))
    eff_u_a = min(max_lag, max(1, ma_f.shape[0] // 2 - 2))
    eff_v_a = min(max_lag, max(1, ma_f.shape[1] // 2 - 2))
    zf_ab, _, lu_a, lv_a = op10a._masked_zncc_shift_grid(
        np.where(ma_f, ia_f, 0.0), ma_f, np.where(mb_f, ib_f, 0.0), mb_f, eff_u_a, eff_v_a, min_joint_pixels=32
    )
    eff_u_b = min(max_lag, max(1, mbn_f.shape[0] // 2 - 2))
    eff_v_b = min(max_lag, max(1, mbn_f.shape[1] // 2 - 2))
    zf_ba, _, lu_b, lv_b = op10a._masked_zncc_shift_grid(
        np.where(mbn_f, jb_f, 0.0), mbn_f, np.where(man_f, ja_f, 0.0), man_f, eff_u_b, eff_v_b, min_joint_pixels=32
    )
    if (not np.any(np.isfinite(zf_ab))) or (not np.any(np.isfinite(zf_ba))):
        out["status"] = "no_valid_presplit_fit_lag"
        return out

    iua, iva = np.unravel_index(int(np.nanargmax(zf_ab)), zf_ab.shape)
    dua, dva, _ = op10a._subpixel_quadratic_refine(zf_ab, int(iua), int(iva))
    s_ab_fit = [float(lu_a[iua]) + dua, float(lv_a[iva]) + dva]

    iub, ivb = np.unravel_index(int(np.nanargmax(zf_ba)), zf_ba.shape)
    dub, dvb, _ = op10a._subpixel_quadratic_refine(zf_ba, int(iub), int(ivb))
    s_ba_fit = [float(lu_b[iub]) + dub, float(lv_b[ivb]) + dvb]

    wz, wn, _ = op10a._evaluate_shifted_zncc(
        np.where(ma_r, ia_r, 0.0), ma_r, np.where(mb_r, ib_r, 0.0), mb_r, s_ab_fit[0], s_ab_fit[1], min_joint_pixels=16
    )
    d3, _, sup = _compute_roundtrip_arrays(surf_a, surf_b, proj_ab, proj_ba, s_ab_fit, s_ba_fit)
    res_sup = sup & res_a
    res_cm_sup = res_sup & np.asarray(comp_mask_a, dtype=bool)
    out.update({
        "status": "evaluated_presplit_zero_shared",
        "fit_shift_ab_uv_px": [round(s_ab_fit[0], 4), round(s_ab_fit[1], 4)],
        "fit_shift_ba_uv_px": [round(s_ba_fit[0], 4), round(s_ba_fit[1], 4)],
        "reserved_zncc": None if wz is None else round(float(wz), 6),
        "reserved_joint_px": int(wn),
        "reserved_3d_cycle_median_um": round(float(np.median(d3[res_sup])), 4) if np.any(res_sup) else None,
        "reserved_comp_3d_cycle_median_um": round(float(np.median(d3[res_cm_sup])), 4) if np.any(res_cm_sup) else None,
    })
    return out


# =============================================================================
# 3. REAL-CT KNOWN LOCAL-DISTORTION GROUND-TRUTH LANDMARK TEST
# =============================================================================


def evaluate_realct_known_local_distortion_benchmark(
    real_ct_patches: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Warp real-CT midplanes by known subpixel translation + non-rigid wave + cupping + noise."""
    rng = np.random.default_rng(seed)
    stats: dict[str, dict[str, Any]] = {
        "Raw_CT+Distinct_Outside_Lobe": {"n": 0, "accepted": 0, "correct": 0, "wrong": 0, "med_errs_um": [], "p95_errs_um": []},
        "MaskNorm_DoG+Distinct_Outside_Lobe": {"n": 0, "accepted": 0, "correct": 0, "wrong": 0, "med_errs_um": [], "p95_errs_um": []},
    }
    cases_detail: list[dict[str, Any]] = []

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
        uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        yn = np.linspace(-1.0, 1.0, h)[:, None]
        xn = np.linspace(-1.0, 1.0, w)[None, :]
        # Smooth elastic wave displacement where img_b(u + du_f, v + dv_f) ≈ img_a(u, v)
        du_f = du0 + amp_px * np.sin(2.0 * math.pi * vv / max(64.0, float(w)) + 0.4)
        dv_f = dv0 + amp_px * np.cos(2.0 * math.pi * uu / max(64.0, float(h)) - 0.3)
        # Build img_b by inverse lookup: img_b[u, v] = img_a[u - du_f, v - dv_f]
        src_u = uu - du_f
        src_v = vv - dv_f
        in_b = (src_u >= 0.0) & (src_u <= h - 1.0) & (src_v >= 0.0) & (src_v <= w - 1.0)
        val_clean = np.where(mask, img, float(np.median(img[mask])))
        ib_raw = ndi.map_coordinates(val_clean, [np.clip(src_u, 0, h - 1), np.clip(src_v, 0, w - 1)], order=1, mode="nearest")
        mb_raw = ndi.map_coordinates(mask.astype(np.float64), [np.clip(src_u, 0, h - 1), np.clip(src_v, 0, w - 1)], order=1, mode="constant", cval=0.0) >= 0.99
        mb = in_b & mb_raw
        # Realistic cross-wrap cupping gradient (30 gray levels) + noise (sigma=2.2)
        ia = np.where(mask, img + 15.0 * (0.6 * yn + 0.4 * xn) + rng.normal(0.0, 2.2, (h, w)), np.nan)
        ib = np.where(mb, ib_raw - 15.0 * (0.4 * yn - 0.6 * xn + 0.35 * (yn * yn + xn * xn)) + rng.normal(0.0, 2.2, (h, w)), np.nan)

        da, mda = compute_mask_normalized_dog_2d(ia, mask, pitch)
        db, mdb = compute_mask_normalized_dog_2d(ib, mb, pitch)
        r_raw = evaluate_b2_score_surface_both_peak_rules(ia, mask, ib, mb, pitch, precomputed_prefix="Raw_CT")["distinct_outside_lobe"]
        r_dog = evaluate_b2_score_surface_both_peak_rules(da, mda, db, mdb, pitch, precomputed_prefix="MaskNorm_DoG")["distinct_outside_lobe"]

        row_d: dict[str, Any] = {"component_id": str(patch["component_id"]), "band_id": str(patch["band_id"]), "warp_amp_um": round(amp_px * pitch, 3)}
        for res in (r_raw, r_dog):
            arm = res["arm"]
            st = stats[arm]
            st["n"] += 1
            acc = bool(res["identifiable"])
            med_e = None
            p95_e = None
            if acc and res["applied_shift_uv_px"] is not None:
                su, sv = float(res["applied_shift_uv_px"][0]), float(res["applied_shift_uv_px"][1])
                errs = np.hypot(su - du_f[cm], sv - dv_f[cm]) * pitch
                med_e = round(float(np.median(errs)), 4)
                p95_e = round(float(np.percentile(errs, 95.0)), 4)
                st["accepted"] += 1
                st["med_errs_um"].append(med_e)
                st["p95_errs_um"].append(p95_e)
                if med_e <= SYNTH_TRUTH_TOL_UM:
                    st["correct"] += 1
                else:
                    st["wrong"] += 1
            row_d[arm] = {"identifiable": acc, "status": res["status"], "comp_med_err_um": med_e, "comp_p95_err_um": p95_e}
        cases_detail.append(row_d)

    summary = {}
    for arm, st in stats.items():
        me = st.pop("med_errs_um")
        pe = st.pop("p95_errs_um")
        summary[arm] = {
            **st,
            "accept_rate": round(st["accepted"] / max(1, st["n"]), 4),
            "accepted_but_wrong_rate": round(st["wrong"] / max(1, st["accepted"]), 4) if st["accepted"] > 0 else 0.0,
            "median_of_comp_median_err_um": round(float(np.median(me)), 4) if me else None,
            "median_of_comp_p95_err_um": round(float(np.median(pe)), 4) if pe else None,
        }
    return {"seed": seed, "n_patches": len(cases_detail), "arms": summary, "cases": cases_detail}


# =============================================================================
# 4. UPGRADED SYNTHETIC B2 BENCHMARK (EXACT ROTATED LANDMARKS + PARTIAL COPY)
# =============================================================================


def _warp_exact_translation_rotation(img: np.ndarray, du: float, dv: float, angle_deg: float) -> Tuple[np.ndarray, Any]:
    """Apply `T_trans(du, dv)` followed by rotation `angle_deg` around center `(cu, cv)` with exact GT map.

    Returns `(img_b, gt_disp_fn)` where `img_b[u + du_t, v + dv_t] ≈ img_a[u, v]`.
    """
    h, w = img.shape
    cu, cv = 0.5 * (h - 1), 0.5 * (w - 1)
    th = math.radians(angle_deg)
    c_t, s_t = math.cos(th), math.sin(th)
    # Forward map x -> p = x + (du, dv) -> R*(p - c) + c
    # Inverse lookup for output pixel q: p = R^T*(q - c) + c, x = p - (du, dv)
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    qu, qv = uu - cu, vv - cv
    pu = c_t * qu + s_t * qv + cu
    pv = -s_t * qu + c_t * qv + cv
    xu = pu - du
    xv = pv - dv
    out = ndi.map_coordinates(img, [xu, xv], order=3, mode="reflect")

    def gt_disp(u_arr: np.ndarray, v_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pu_f = u_arr + du - cu
        pv_f = v_arr + dv - cv
        q_u = c_t * pu_f - s_t * pv_f + cu
        q_v = s_t * pu_f + c_t * pv_f + cv
        return q_u - u_arr, q_v - v_arr

    return out, gt_disp


def run_b2_synthetic_spatial_landmark_and_partial_copy_benchmark(
    pitch_um: float = 8.640,
    seed: int = 42,
    h: int = 128,
    w: int = 128,
) -> dict[str, Any]:
    """Upgraded synthetic benchmark: exact rotated `5×5` landmarks + Family 9 partial-copy decoy control."""
    rng = np.random.default_rng(seed)
    ones = np.ones((h, w), dtype=bool)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")

    # 5x5 landmark grid covering interior + central 32x32 target mask
    lm_u, lm_v = np.meshgrid(np.linspace(20.0, h - 21.0, 5), np.linspace(20.0, w - 21.0, 5), indexing="ij")
    lm_u_f, lm_v_f = lm_u.ravel(), lm_v.ravel()
    target_mask = np.zeros((h, w), dtype=bool)
    target_mask[68:100, 68:100] = True
    tu_f, tv_f = np.where(target_mask)
    tu_f = tu_f.astype(np.float64)
    tv_f = tv_f.astype(np.float64)

    # Family 3 exact rotated+translated landmarks (12 pairs)
    rot_res = {a: {"n": 0, "accepted": 0, "lm_med_um": [], "lm_p95_um": [], "target_med_um": [], "target_wrong": 0} for a in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe")}
    for k in range(12):
        du = float(rng.uniform(-8.0, 8.0))
        dv = float(rng.uniform(-8.0, 8.0))
        ang = float(rng.uniform(1.5, 3.0)) * (1.0 if k % 2 == 0 else -1.0)
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + 18.0 * yy + rng.normal(0.0, 2.0, (h, w))
        ib_raw, gt_fn = _warp_exact_translation_rotation(base, du, dv, ang)
        ib = ib_raw - 18.0 * xx + rng.normal(0.0, 2.0, (h, w))
        da, mda = compute_mask_normalized_dog_2d(ia, ones, pitch_um)
        db, mdb = compute_mask_normalized_dog_2d(ib, ones, pitch_um)
        rr = evaluate_b2_score_surface_both_peak_rules(ia, ones, ib, ones, pitch_um, precomputed_prefix="Raw_CT")["distinct_outside_lobe"]
        rd = evaluate_b2_score_surface_both_peak_rules(da, mda, db, mdb, pitch_um, precomputed_prefix="MaskNorm_DoG")["distinct_outside_lobe"]
        gdu_lm, gdv_lm = gt_fn(lm_u_f, lm_v_f)
        gdu_t, gdv_t = gt_fn(tu_f, tv_f)
        for o in (rr, rd):
            st = rot_res[o["arm"]]
            st["n"] += 1
            if o["identifiable"] and o["applied_shift_uv_px"] is not None:
                su, sv = float(o["applied_shift_uv_px"][0]), float(o["applied_shift_uv_px"][1])
                lm_e = np.hypot(su - gdu_lm, sv - gdv_lm) * pitch_um
                tg_e = np.hypot(su - gdu_t, sv - gdv_t) * pitch_um
                st["accepted"] += 1
                st["lm_med_um"].append(float(np.median(lm_e)))
                st["lm_p95_um"].append(float(np.percentile(lm_e, 95.0)))
                st["target_med_um"].append(float(np.median(tg_e)))
                if float(np.median(tg_e)) > SYNTH_TRUTH_TOL_UM:
                    st["target_wrong"] += 1

    rot_summary = {
        a: {
            "n": s["n"],
            "accepted": s["accepted"],
            "target_wrong": s["target_wrong"],
            "median_landmark_err_um": round(float(np.median(s["lm_med_um"])), 4) if s["lm_med_um"] else None,
            "p95_landmark_err_um": round(float(np.median(s["lm_p95_um"])), 4) if s["lm_p95_um"] else None,
            "median_target_err_um": round(float(np.median(s["target_med_um"])), 4) if s["target_med_um"] else None,
        }
        for a, s in rot_res.items()
    }

    # Family 9: Partial-copy target mismatch decoy control (12 pairs)
    # Surrounding majority flank (~78% area, outside target_mask [64:104, 64:104]) holds decoy_shift,
    # while target_mask holds unrelated texture (6 pairs) or discordant_shift (6 pairs).
    decoy_shift = (4.25, -3.50)
    discord_shift = (-7.50, 6.25)
    pc_stats = {
        a: {"n": 0, "whole_patch_accepted": 0, "target_mismatch_false_accepts": 0, "flagged_by_consistency_guard": 0}
        for a in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe")
    }
    pc_cases: list[dict[str, Any]] = []
    target_box = np.zeros((h, w), dtype=bool)
    target_box[64:104, 64:104] = True
    for k in range(12):
        mode = "unrelated_target" if k < 6 else "discordant_shift_target"
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        ia = base + rng.normal(0.0, 2.0, (h, w))
        flank = _shift_image(base, decoy_shift[0], decoy_shift[1])
        if mode == "unrelated_target":
            right = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        else:
            right = _shift_image(base, discord_shift[0], discord_shift[1])
        ib = flank.copy()
        ib[target_box] = right[target_box]
        ib = ib + rng.normal(0.0, 2.0, (h, w))

        da, mda = compute_mask_normalized_dog_2d(ia, ones, pitch_um)
        db, mdb = compute_mask_normalized_dog_2d(ib, ones, pitch_um)
        rr = evaluate_b2_score_surface_both_peak_rules(ia, ones, ib, ones, pitch_um, precomputed_prefix="Raw_CT")["distinct_outside_lobe"]
        rd = evaluate_b2_score_surface_both_peak_rules(da, mda, db, mdb, pitch_um, precomputed_prefix="MaskNorm_DoG")["distinct_outside_lobe"]

        for o, img_a_s, m_a_s, img_b_s, m_b_s in ((rr, ia, ones, ib, ones), (rd, da, mda, db, mdb)):
            st = pc_stats[o["arm"]]
            st["n"] += 1
            acc = bool(o["identifiable"])
            s_patch = o["applied_shift_uv_px"]
            target_zncc = None
            disp_um = None
            flagged = False
            if acc and s_patch is not None:
                st["whole_patch_accepted"] += 1
                is_target_wrong = (
                    True if mode == "unrelated_target"
                    else (math.hypot(float(s_patch[0]) - discord_shift[0], float(s_patch[1]) - discord_shift[1]) * pitch_um > SYNTH_TRUTH_TOL_UM)
                )
                if is_target_wrong:
                    st["target_mismatch_false_accepts"] += 1
                # Target-local vs whole-patch consistency diagnostic
                tz, _, _ = op10a._evaluate_shifted_zncc(
                    np.where(m_a_s, img_a_s, 0.0), m_a_s & target_mask,
                    np.where(m_b_s, img_b_s, 0.0), m_b_s,
                    float(s_patch[0]), float(s_patch[1]), min_joint_pixels=64,
                )
                target_zncc = None if tz is None else round(float(tz), 4)
                zf_t, _, lu_t, lv_t = op10a._masked_zncc_shift_grid(
                    np.where(m_a_s, img_a_s, 0.0), m_a_s & target_mask,
                    np.where(m_b_s, img_b_s, 0.0), m_b_s, 14, 14, min_joint_pixels=64,
                )
                if np.any(np.isfinite(zf_t)):
                    iu_t, iv_t = np.unravel_index(int(np.nanargmax(zf_t)), zf_t.shape)
                    s_loc = (float(lu_t[iu_t]), float(lv_t[iv_t]))
                    disp_um = round(float(math.hypot(s_loc[0] - s_patch[0], s_loc[1] - s_patch[1]) * pitch_um), 3)
                flagged = bool((target_zncc is None) or (target_zncc < B2_MIN_HELDOUT_ZNCC) or (disp_um is not None and disp_um > SYNTH_TRUTH_TOL_UM))
                if flagged:
                    st["flagged_by_consistency_guard"] += 1
            else:
                flagged = True
                st["flagged_by_consistency_guard"] += 1
            pc_cases.append({"pair_idx": k, "mode": mode, "arm": o["arm"], "whole_patch_accepted": acc, "target_zncc_at_patch_shift": target_zncc, "local_vs_patch_disp_um": disp_um, "flagged_decoy": flagged})

    return {
        "seed": seed,
        "pitch_um": pitch_um,
        "family3_exact_rotated_landmarks": rot_summary,
        "family9_partial_copy_decoy_control": {"arms": pc_stats, "n_pairs": 12, "cases": pc_cases[:6]},
    }


# =============================================================================
# 5. VECTORIZED B1 COMMON PHYSICAL BINS, SIGNED DISTORTION & TARGET CLIPPING
# =============================================================================


def _batch_closest_point_on_triangles(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Ericson closest point on `(M, 3)` triangle arrays returning `(q, w0, w1, w2)`."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    m = p.shape[0]
    w0 = np.zeros(m, dtype=np.float64)
    w1 = np.zeros(m, dtype=np.float64)
    w2 = np.zeros(m, dtype=np.float64)
    done = np.zeros(m, dtype=bool)

    r1 = (d1 <= 0.0) & (d2 <= 0.0)
    w0[r1] = 1.0
    done |= r1

    r2 = (~done) & (d3 >= 0.0) & (d4 <= d3)
    w1[r2] = 1.0
    done |= r2

    r3 = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v3 = np.where(r3, d1 / np.maximum(d1 - d3, 1e-18), 0.0)
    w0[r3] = 1.0 - v3[r3]
    w1[r3] = v3[r3]
    done |= r3

    r4 = (~done) & (d6 >= 0.0) & (d5 <= d6)
    w2[r4] = 1.0
    done |= r4

    r5 = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    u5 = np.where(r5, d2 / np.maximum(d2 - d6, 1e-18), 0.0)
    w0[r5] = 1.0 - u5[r5]
    w2[r5] = u5[r5]
    done |= r5

    r6 = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    u6 = np.where(r6, (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-18), 0.0)
    w1[r6] = 1.0 - u6[r6]
    w2[r6] = u6[r6]
    done |= r6

    r7 = ~done
    denom = 1.0 / np.maximum(va + vb + vc, 1e-18)
    v7 = vb * denom
    w7 = vc * denom
    w0[r7] = 1.0 - v7[r7] - w7[r7]
    w1[r7] = v7[r7]
    w2[r7] = w7[r7]

    q = w0[:, None] * a + w1[:, None] * b + w2[:, None] * c
    return q, w0, w1, w2


def _project_triangles_vectorized(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    mask_a: np.ndarray,
    *,
    max_search_um: float = 350.0,
    max_tangential_um: float = 120.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized continuous triangle projection returning `(ub_map, vb_map, ok_map)`."""
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    pitch = float(surf_a.pitch_um)
    max_search_vx = float(max_search_um) / pitch
    max_tang_vx = float(max_tangential_um) / pitch
    ha, wa = surf_a.shape_uv
    hb, wb = surf_b.shape_uv

    ub_map = np.full((ha, wa), np.nan, dtype=np.float64)
    vb_map = np.full((ha, wa), np.nan, dtype=np.float64)
    ok_map = np.zeros((ha, wa), dtype=bool)
    a_valid = np.asarray(mask_a, dtype=bool) & surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
    b_valid = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"])
    if not np.any(a_valid) or not np.any(b_valid):
        return ub_map, vb_map, ok_map

    b_pts = gb["mid_pos_zyx"]
    b_us, b_vs = np.where(b_valid)
    tree = cKDTree(b_pts[b_us, b_vs])
    a_us, a_vs = np.where(a_valid)
    pa_all = ga["mid_pos_zyx"][a_us, a_vs]
    na_all = ga["unit_normal_zyx"][a_us, a_vs]

    k_q = min(4, int(b_us.size))
    dists, idxs = tree.query(pa_all, k=k_q, distance_upper_bound=max_search_vx)
    if k_q == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # Collect unique (row_i, qu, qv, half) candidate triangles in bulk
    row_list: list[np.ndarray] = []
    k0u_l, k0v_l, k1u_l, k1v_l, k2u_l, k2v_l = [], [], [], [], [], []
    quad_offs = ((-1, -1), (-1, 0), (0, -1), (0, 0))
    for kk in range(k_q):
        hit = np.isfinite(dists[:, kk]) & (idxs[:, kk] < b_us.size)
        if not np.any(hit):
            continue
        ri = np.where(hit)[0]
        bu = b_us[idxs[hit, kk]]
        bv = b_vs[idxs[hit, kk]]
        for du_q, dv_q in quad_offs:
            qu = bu + du_q
            qv = bv + dv_q
            in_q = (qu >= 0) & (qu < hb - 1) & (qv >= 0) & (qv < wb - 1)
            if not np.any(in_q):
                continue
            r_q, q_u, q_v = ri[in_q], qu[in_q], qv[in_q]
            t0 = b_valid[q_u, q_v] & b_valid[q_u + 1, q_v] & b_valid[q_u, q_v + 1]
            if np.any(t0):
                row_list.append(r_q[t0])
                k0u_l.append(q_u[t0]); k0v_l.append(q_v[t0])
                k1u_l.append(q_u[t0] + 1); k1v_l.append(q_v[t0])
                k2u_l.append(q_u[t0]); k2v_l.append(q_v[t0] + 1)
            t1 = b_valid[q_u + 1, q_v] & b_valid[q_u + 1, q_v + 1] & b_valid[q_u, q_v + 1]
            if np.any(t1):
                row_list.append(r_q[t1])
                k0u_l.append(q_u[t1] + 1); k0v_l.append(q_v[t1])
                k1u_l.append(q_u[t1] + 1); k1v_l.append(q_v[t1] + 1)
                k2u_l.append(q_u[t1]); k2v_l.append(q_v[t1] + 1)

    if not row_list:
        return ub_map, vb_map, ok_map

    rows = np.concatenate(row_list)
    k0u = np.concatenate(k0u_l); k0v = np.concatenate(k0v_l)
    k1u = np.concatenate(k1u_l); k1v = np.concatenate(k1v_l)
    k2u = np.concatenate(k2u_l); k2v = np.concatenate(k2v_l)

    q_pts, w0, w1, w2 = _batch_closest_point_on_triangles(
        pa_all[rows], b_pts[k0u, k0v], b_pts[k1u, k1v], b_pts[k2u, k2v]
    )
    delta = q_pts - pa_all[rows]
    dn = np.einsum("ij,ij->i", delta, na_all[rows])
    d2 = np.einsum("ij,ij->i", delta, delta)
    dt = np.sqrt(np.maximum(0.0, d2 - dn * dn))
    keep = dt <= max_tang_vx
    if not np.any(keep):
        return ub_map, vb_map, ok_map

    rows_k = rows[keep]
    d3_k = np.sqrt(d2[keep])
    ub_k = w0[keep] * k0u[keep] + w1[keep] * k1u[keep] + w2[keep] * k2u[keep]
    vb_k = w0[keep] * k0v[keep] + w1[keep] * k1v[keep] + w2[keep] * k2v[keep]

    # Pick minimum 3D distance per query point via lexsort/first occurrence
    order = np.lexsort((d3_k, rows_k))
    r_s = rows_k[order]
    first = np.empty(r_s.shape[0], dtype=bool)
    first[0] = True
    first[1:] = r_s[1:] != r_s[:-1]
    sel = order[first]
    win_r = rows_k[sel]
    ub_map[a_us[win_r], a_vs[win_r]] = ub_k[sel]
    vb_map[a_us[win_r], a_vs[win_r]] = vb_k[sel]
    ok_map[a_us[win_r], a_vs[win_r]] = True
    return ub_map, vb_map, ok_map


def _common_bin_collision_ratio(ub: np.ndarray, vb: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """Identical floor-anchored unit physical bins `(floor(u), floor(v))` (no banker's rounding)."""
    n = int(np.sum(mask))
    if n == 0:
        return None
    bu = np.floor(ub[mask] + 1e-9).astype(np.int64)
    bv = np.floor(vb[mask] + 1e-9).astype(np.int64)
    keys = np.stack([bu, bv], axis=1)
    n_uniq = int(np.unique(keys, axis=0).shape[0])
    return round(1.0 - (n_uniq / max(1, n)), 4)


def _signed_area_distortion_stats(
    ga: Mapping[str, np.ndarray],
    gb: Mapping[str, np.ndarray],
    ub_map: np.ndarray,
    vb_map: np.ndarray,
    ok_map: np.ndarray,
    comp_mask: np.ndarray,
    valid_b: np.ndarray,
) -> dict[str, Any]:
    p_proj, ok_p = _bilinear_interp_strict_2d(gb["mid_pos_zyx"], valid_b, ub_map, vb_map)
    n_b_proj, ok_n = _bilinear_interp_strict_2d(gb["unit_normal_zyx"], valid_b, ub_map, vb_map)
    ok_all = ok_map & ok_p & ok_n
    gu_a, gua_ok = op10a._masked_axis_diff(ga["mid_pos_zyx"], ok_all, axis=0)
    gv_a, gva_ok = op10a._masked_axis_diff(ga["mid_pos_zyx"], ok_all, axis=1)
    gu_p, gup_ok = op10a._masked_axis_diff(p_proj, ok_all, axis=0)
    gv_p, gvp_ok = op10a._masked_axis_diff(p_proj, ok_all, axis=1)
    m = np.asarray(comp_mask, dtype=bool) & ok_all & gua_ok & gva_ok & gup_ok & gvp_ok
    if not np.any(m):
        return {"n_valid": 0, "orientation_reversals": 0, "signed_ar_median": None, "signed_ar_p10": None}
    ca = np.cross(gu_a[m], gv_a[m])
    da = np.linalg.norm(ca, axis=-1)
    cp = np.cross(gu_p[m], gv_p[m])
    nb = n_b_proj[m]
    nb /= np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-12)
    valid_d = da > 1e-12
    if not np.any(valid_d):
        return {"n_valid": 0, "orientation_reversals": 0, "signed_ar_median": None, "signed_ar_p10": None}
    sar = np.einsum("ij,ij->i", nb[valid_d], cp[valid_d]) / da[valid_d]
    return {
        "n_valid": int(np.sum(valid_d)),
        "orientation_reversals": int(np.sum(sar < 0.0)),
        "signed_ar_median": round(float(np.median(sar)), 4),
        "signed_ar_p10": round(float(np.percentile(sar, 10.0)), 4),
    }


def _target_clip_mask_and_stats(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    comp_mask: np.ndarray,
    *,
    max_search_um: float = 350.0,
    max_tangential_um: float = 120.0,
    max_metric_cond: float = 1e4,
) -> dict[str, Any]:
    """Measure `±1.5` metric-offset clipping strictly inside `comp_mask` separately from whole patch."""
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    pitch = float(surf_a.pitch_um)
    a_val = np.asarray(comp_mask, dtype=bool) & surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
    b_val = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"])
    clip_mask = np.zeros(surf_a.shape_uv, dtype=bool)
    if not np.any(a_val) or not np.any(b_val):
        return {"target_inv_ok": 0, "target_clip_1p5_hits": 0, "target_clip_pct": None, "clip_mask": clip_mask}

    b_us, b_vs = np.where(b_val)
    gu_b, gu_ok = op10a._masked_axis_diff(gb["mid_pos_zyx"], b_val, axis=0)
    gv_b, gv_ok = op10a._masked_axis_diff(gb["mid_pos_zyx"], b_val, axis=1)
    tree = cKDTree(gb["mid_pos_zyx"][b_us, b_vs])
    a_us, a_vs = np.where(a_val)
    dists, nn = tree.query(ga["mid_pos_zyx"][a_us, a_vs], k=1, distance_upper_bound=max_search_um / pitch)
    hit = np.isfinite(dists) & (nn < b_us.size)
    if not np.any(hit):
        return {"target_inv_ok": 0, "target_clip_1p5_hits": 0, "target_clip_pct": None, "clip_mask": clip_mask}
    hu, hv = a_us[hit], a_vs[hit]
    bu, bv = b_us[nn[hit]], b_vs[nn[hit]]
    dp = ga["mid_pos_zyx"][hu, hv] - gb["mid_pos_zyx"][bu, bv]
    gu, gv = gu_b[bu, bv], gv_b[bu, bv]
    g_ok = gu_ok[bu, bv] & gv_ok[bu, bv]
    gu_s = np.where(g_ok[:, None], gu, 0.0)
    gv_s = np.where(g_ok[:, None], gv, 0.0)
    g00 = np.einsum("ij,ij->i", gu_s, gu_s)
    g01 = np.einsum("ij,ij->i", gu_s, gv_s)
    g11 = np.einsum("ij,ij->i", gv_s, gv_s)
    det = g00 * g11 - g01 * g01
    trace = g00 + g11
    disc = np.sqrt(np.maximum(0.0, (g00 - g11) ** 2 + 4.0 * g01 * g01))
    cond = (0.5 * (trace + disc)) / np.maximum(0.5 * (trace - disc), 1e-18)
    inv_ok = g_ok & (det > 1e-8) & (cond <= max_metric_cond)
    r0 = np.einsum("ij,ij->i", dp, gu_s)
    r1 = np.einsum("ij,ij->i", dp, gv_s)
    raw_du = np.zeros_like(det)
    raw_dv = np.zeros_like(det)
    raw_du[inv_ok] = (g11[inv_ok] * r0[inv_ok] - g01[inv_ok] * r1[inv_ok]) / det[inv_ok]
    raw_dv[inv_ok] = (-g01[inv_ok] * r0[inv_ok] + g00[inv_ok] * r1[inv_ok]) / det[inv_ok]
    clipped = inv_ok & ((np.abs(raw_du) >= 1.5) | (np.abs(raw_dv) >= 1.5))
    clip_mask[hu[clipped], hv[clipped]] = True
    n_inv = int(np.sum(inv_ok))
    n_clp = int(np.sum(clipped))
    return {
        "target_inv_ok": n_inv,
        "target_clip_1p5_hits": n_clp,
        "target_clip_pct": round(100.0 * n_clp / max(1, n_inv), 3) if n_inv > 0 else None,
        "clip_mask": clip_mask,
    }


def compare_b1_mechanisms_common_bins(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    *,
    max_search_um: float = 350.0,
    max_tangential_um: float = 120.0,
) -> dict[str, Any]:
    """Compare `discrete_nearest`, `local_metric`, and vectorized `continuous_triangle` on common bins."""
    pitch = float(surf_a.pitch_um)
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    va = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
    vb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"])
    cm = np.asarray(comp_mask_a, dtype=bool) & va
    n_cm = int(np.sum(cm))

    # 1. Discrete nearest
    ub_nn = np.full(surf_a.shape_uv, np.nan, dtype=np.float64)
    vb_nn = np.full(surf_a.shape_uv, np.nan, dtype=np.float64)
    ok_nn = np.zeros(surf_a.shape_uv, dtype=bool)
    b_us, b_vs = np.where(vb)
    a_us, a_vs = np.where(va)
    if n_cm > 0 and b_us.size > 0:
        tb = cKDTree(gb["mid_pos_zyx"][b_us, b_vs])
        cu, cv = np.where(cm)
        ds, ix = tb.query(ga["mid_pos_zyx"][cu, cv], k=1, distance_upper_bound=max_search_um / pitch)
        h = np.isfinite(ds) & (ix < b_us.size)
        if np.any(h):
            bu, bv = b_us[ix[h]], b_vs[ix[h]]
            delta = gb["mid_pos_zyx"][bu, bv] - ga["mid_pos_zyx"][cu[h], cv[h]]
            dn = np.einsum("ij,ij->i", delta, ga["unit_normal_zyx"][cu[h], cv[h]])
            dt = np.sqrt(np.maximum(0.0, np.sum(delta * delta, axis=-1) - dn * dn))
            ok_t = dt <= max_tangential_um / pitch
            ub_nn[cu[h][ok_t], cv[h][ok_t]] = bu[ok_t].astype(np.float64)
            vb_nn[cu[h][ok_t], cv[h][ok_t]] = bv[ok_t].astype(np.float64)
            ok_nn[cu[h][ok_t], cv[h][ok_t]] = True
    ua_nn_ba = np.full(surf_b.shape_uv, np.nan, dtype=np.float64)
    va_nn_ba = np.full(surf_b.shape_uv, np.nan, dtype=np.float64)
    ok_nn_ba = np.zeros(surf_b.shape_uv, dtype=bool)
    if a_us.size > 0 and b_us.size > 0:
        ta = cKDTree(ga["mid_pos_zyx"][a_us, a_vs])
        ds_r, ix_r = ta.query(gb["mid_pos_zyx"][b_us, b_vs], k=1, distance_upper_bound=max_search_um / pitch)
        hr = np.isfinite(ds_r) & (ix_r < a_us.size)
        if np.any(hr):
            ua_nn_ba[b_us[hr], b_vs[hr]] = a_us[ix_r[hr]].astype(np.float64)
            va_nn_ba[b_us[hr], b_vs[hr]] = a_vs[ix_r[hr]].astype(np.float64)
            ok_nn_ba[b_us[hr], b_vs[hr]] = True

    # 2. Local metric
    ub_lm, vb_lm, ok_lm = proj_ab["ub0_map"], proj_ab["vb0_map"], proj_ab["proj_valid_mask"]
    ua_lm_ba, va_lm_ba, ok_lm_ba = proj_ba["ub0_map"], proj_ba["vb0_map"], proj_ba["proj_valid_mask"]

    # 3. Vectorized continuous triangle (bbox-restricted reverse)
    ub_tr, vb_tr, ok_tr = _project_triangles_vectorized(surf_a, surf_b, cm, max_search_um=max_search_um, max_tangential_um=max_tangential_um)
    vb_sub = np.zeros_like(vb)
    if np.any(ok_tr):
        bu0 = max(0, int(math.floor(float(np.min(ub_tr[ok_tr])))) - 2)
        bu1 = min(surf_b.shape_uv[0], int(math.ceil(float(np.max(ub_tr[ok_tr])))) + 3)
        bv0 = max(0, int(math.floor(float(np.min(vb_tr[ok_tr])))) - 2)
        bv1 = min(surf_b.shape_uv[1], int(math.ceil(float(np.max(vb_tr[ok_tr])))) + 3)
        vb_sub[bu0:bu1, bv0:bv1] = vb[bu0:bu1, bv0:bv1]
    ua_tr_ba, va_tr_ba, ok_tr_ba = _project_triangles_vectorized(surf_b, surf_a, vb_sub, max_search_um=max_search_um, max_tangential_um=max_tangential_um)

    # Matched coverage across ALL 3 methods inside comp_mask
    matched = cm & ok_nn & ok_lm & ok_tr
    n_matched = int(np.sum(matched))

    def _fb_stats(ub_m: np.ndarray, vb_m: np.ndarray, ok_m: np.ndarray, ua_b: np.ndarray, va_b: np.ndarray, ok_b: np.ndarray, qmask: np.ndarray) -> Tuple[Optional[float], Optional[float], np.ndarray]:
        err_arr = np.full(surf_a.shape_uv, np.nan, dtype=np.float64)
        if not np.any(qmask & ok_m) or not np.any(ok_b):
            return None, None, err_arr
        ubk, oku = _bilinear_interp_strict_2d(ua_b, ok_b, ub_m, vb_m)
        vbk, okv = _bilinear_interp_strict_2d(va_b, ok_b, ub_m, vb_m)
        pbk, okp = _bilinear_interp_strict_2d(ga["mid_pos_zyx"], va, ubk, vbk)
        jm = qmask & ok_m & oku & okv & okp & va
        if not np.any(jm):
            return None, None, err_arr
        err_arr[jm] = np.linalg.norm(pbk[jm] - ga["mid_pos_zyx"][jm], axis=-1) * pitch
        return round(float(np.median(err_arr[jm])), 4), round(float(np.percentile(err_arr[jm], 95.0)), 4), err_arr

    nn_med, nn_p95, _ = _fb_stats(ub_nn, vb_nn, ok_nn, ua_nn_ba, va_nn_ba, ok_nn_ba, matched)
    lm_med, lm_p95, lm_errs = _fb_stats(ub_lm, vb_lm, ok_lm, ua_lm_ba, va_lm_ba, ok_lm_ba, matched)
    tr_med, tr_p95, _ = _fb_stats(ub_tr, vb_tr, ok_tr, ua_tr_ba, va_tr_ba, ok_tr_ba, matched)

    tclip = _target_clip_mask_and_stats(surf_a, surf_b, cm, max_search_um=max_search_um, max_tangential_um=max_tangential_um)
    clp_m = tclip.pop("clip_mask")
    fin_lm = np.isfinite(lm_errs) & cm
    lm_err_unclip = round(float(np.median(lm_errs[fin_lm & (~clp_m)])), 4) if np.any(fin_lm & (~clp_m)) else None
    lm_err_clip = round(float(np.median(lm_errs[fin_lm & clp_m])), 4) if np.any(fin_lm & clp_m) else None

    p_diag = proj_ab["diagnostics"]
    patch_inv = int(p_diag["n_metric_inv_ok"])
    patch_clp = int(p_diag["n_clip_1p5_hits"])
    return {
        "n_comp_valid_px": n_cm,
        "n_matched_all3_px": n_matched,
        "discrete_nearest": {
            "coverage": round(int(np.sum(cm & ok_nn)) / max(1, n_cm), 4),
            "common_bin_coll_matched": _common_bin_collision_ratio(ub_nn, vb_nn, matched),
            "fb_med_um_matched": nn_med,
            "fb_p95_um_matched": nn_p95,
        },
        "local_metric": {
            "coverage": round(int(np.sum(cm & ok_lm)) / max(1, n_cm), 4),
            "common_bin_coll_matched": _common_bin_collision_ratio(ub_lm, vb_lm, matched),
            "fb_med_um_matched": lm_med,
            "fb_p95_um_matched": lm_p95,
            "signed_distortion": _signed_area_distortion_stats(ga, gb, ub_lm, vb_lm, ok_lm, cm, vb),
            "fb_med_um_unclipped_target": lm_err_unclip,
            "fb_med_um_clipped_target": lm_err_clip,
        },
        "continuous_triangle": {
            "coverage": round(int(np.sum(cm & ok_tr)) / max(1, n_cm), 4),
            "common_bin_coll_matched": _common_bin_collision_ratio(ub_tr, vb_tr, matched),
            "fb_med_um_matched": tr_med,
            "fb_p95_um_matched": tr_p95,
            "signed_distortion": _signed_area_distortion_stats(ga, gb, ub_tr, vb_tr, ok_tr, cm, vb),
        },
        "clipping_telemetry": {
            **tclip,
            "patch_inv_ok": patch_inv,
            "patch_clip_1p5_hits": patch_clp,
            "patch_clip_pct": round(100.0 * patch_clp / max(1, patch_inv), 3) if patch_inv > 0 else None,
        },
    }
