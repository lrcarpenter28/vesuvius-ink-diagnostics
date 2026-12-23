"""Round 10.3 Registration Corrections & Companion Hygiene Addendum (`0.00 CU`).

Implements every correction requested in `reports/round10_2_ada_review/ADA_ROUND10_2_REVIEW.md`
strictly in new versioned code (zero edits to any historical file, zero threshold tuning):
  1. Exact inverse-warp forward truth solver (`y - d(y) = x`) with Jacobian non-uniqueness checks.
  2. Target-local consistency control distinguishing early patch refusals, missing local estimates,
     weak local evidence (`< 0.15`), contradictory local maxima (`> 25 um`), and agreement.
  3. Real-CT known elastic-warp benchmark v2 (`seed=42`, 24 patches) + Family 3 renamed p95 +
     Family 9 paired correct controls + Seed-42102 256-condition paired boundary stress test.
  4. Common two-surface bounding frame (`T 238`), explicit out-of-frame hard failures, cross-sheet
     3D trilinear voxel trimming, strict permitted-corner reprojection (`M 338`), fit-only decisions
     freezing the transform before reserve/target scoring (`T 373`/`M 387`), and target-locality splits.
  5. Handedness-normalized `B1` signed area distortion (`M 897`/`T 378`) + 5-way derivative-stencil
     audit + synthetic orientation-convention & mirror-inversion controls.
  6. Companion addendum helpers: 3D Euclidean midpoint halo nominal vs integrated two-tangent
     Jacobian physical areas (`H 42`/`H 71`) and full 5-invariant `D` nomination shuffle check (`H 216`).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab.round10_1_b1_b2 import (
    B2_MIN_HELDOUT_ZNCC,
    B2_SEARCH_RADIUS_UM,
    DOG_SIGMA_COARSE_UM,
    SYNTH_TRUTH_TOL_UM,
    _make_textured_sheet,
    _shift_image,
    compute_mask_normalized_dog_2d,
    evaluate_b2_score_surface_both_peak_rules,
)
from vesuvius_lab.round10_1_companion_hygiene import _nominate_on_fixed_events
from vesuvius_lab.round10_2_registration import (
    _compute_roundtrip_arrays,
    _target_clip_mask_and_stats,
    _warp_exact_translation_rotation,
)
from vesuvius_lab.round10_integration import (
    _batch_trilinear_corner_ids,
    _bilinear_interp_strict_2d,
    compose_registered_neighbor_coords_uv,
    reverse_track_surface_orientation,
)


# =============================================================================
# 1. EXACT INVERSE-WARP FORWARD TRUTH SOLVER & LOCAL CONSISTENCY CONTROLS
# =============================================================================


def _warp_jacobian_det(
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    field_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    eps: float = 1e-4,
) -> np.ndarray:
    """Central finite-difference determinant of `J_Phi(y) = I - Dd(y)` for `Phi(y) = y - d(y)`."""
    du_pu, dv_pu = field_fn(u_arr + eps, v_arr)
    du_mu, dv_mu = field_fn(u_arr - eps, v_arr)
    du_pv, dv_pv = field_fn(u_arr, v_arr + eps)
    du_mv, dv_mv = field_fn(u_arr, v_arr - eps)
    inv_2e = 0.5 / eps
    j00 = 1.0 - (du_pu - du_mu) * inv_2e
    j01 = -(du_pv - du_mv) * inv_2e
    j10 = -(dv_pu - dv_mu) * inv_2e
    j11 = 1.0 - (dv_pv - dv_mv) * inv_2e
    return j00 * j11 - j01 * j10


def solve_forward_displacement_from_inverse_warp(
    tu: np.ndarray,
    tv: np.ndarray,
    field_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    valid_b_mask: np.ndarray,
    grid_shape: Tuple[int, int],
    *,
    max_iter: int = 60,
    tol_px: float = 1e-11,
) -> dict[str, Any]:
    """Solve `y - d(y) = x` when destination `B(y)` inverse-samples source `A(y - d(y))`.

    Detects non-convergence, local/global Jacobian non-uniqueness (folded warps), and unsupported
    destination footprints. Returns exact observable masks and `true_du, true_dv = y - x`.
    """
    h, w = int(grid_shape[0]), int(grid_shape[1])
    xu = np.asarray(tu, dtype=np.float64).ravel()
    xv = np.asarray(tv, dtype=np.float64).ravel()
    n_tot = int(xu.size)

    # Global destination-grid invertibility diagnostic
    gu, gv = np.indices((h, w), dtype=np.float64)
    det_grid = _warp_jacobian_det(gu, gv, field_fn, eps=1e-4)
    min_grid_det = float(np.nanmin(det_grid)) if det_grid.size else float("nan")
    globally_invertible = bool(np.isfinite(min_grid_det) and min_grid_det > 1e-6)

    if n_tot == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        return {
            "true_du": empty_f,
            "true_dv": empty_f,
            "y_u": empty_f,
            "y_v": empty_f,
            "resid_px": empty_f,
            "converged_mask": empty_b,
            "unique_inverse_mask": empty_b,
            "dest_supported_mask": empty_b,
            "observable_mask": empty_b,
            "n_total": 0,
            "n_observable": 0,
            "n_nonconverged": 0,
            "n_nonunique": 0,
            "n_unsupported_dest": 0,
            "max_inverse_residual_px": 0.0,
            "min_grid_jacobian_det": min_grid_det,
            "is_globally_invertible": globally_invertible,
        }

    du0, dv0 = field_fn(xu, xv)
    yu = xu + du0
    yv = xv + dv0
    for _ in range(max_iter):
        du_k, dv_k = field_fn(yu, yv)
        nu = xu + du_k
        nv = xv + dv_k
        if np.all(np.isfinite(nu)) and np.all(np.isfinite(nv)):
            res_k = np.hypot(nu - du_k - xu, nv - dv_k - xv)
            yu, yv = nu, nv
            if float(np.max(res_k)) <= tol_px:
                break
        else:
            yu = np.where(np.isfinite(nu), nu, yu)
            yv = np.where(np.isfinite(nv), nv, yv)

    du_f, dv_f = field_fn(yu, yv)
    resid = np.hypot(yu - du_f - xu, yv - dv_f - xv)
    bad_idx = np.where((~np.isfinite(resid)) | (resid > tol_px))[0]

    # Damped 2x2 finite-difference Newton fallback strictly on non-converged points
    if bad_idx.size > 0:
        eps = 1e-4
        inv_2e = 0.5 / eps
        for i in bad_idx.tolist():
            xi, yi_x = float(xu[i]), float(xv[i])
            cy, cz = float(yu[i]), float(yv[i])
            if not (math.isfinite(cy) and math.isfinite(cz)):
                continue
            r_cur = float(resid[i]) if math.isfinite(resid[i]) else float("inf")
            for _ in range(25):
                f0u, f0v = field_fn(np.array([cy]), np.array([cz]))
                fu = cy - float(f0u[0]) - xi
                fv = cz - float(f0v[0]) - yi_x
                r_now = math.hypot(fu, fv)
                if not math.isfinite(r_now) or r_now <= tol_px:
                    r_cur = r_now
                    break
                du_pu, dv_pu = field_fn(np.array([cy + eps]), np.array([cz]))
                du_mu, dv_mu = field_fn(np.array([cy - eps]), np.array([cz]))
                du_pv, dv_pv = field_fn(np.array([cy]), np.array([cz + eps]))
                du_mv, dv_mv = field_fn(np.array([cy]), np.array([cz - eps]))
                j00 = 1.0 - (float(du_pu[0]) - float(du_mu[0])) * inv_2e
                j01 = -(float(du_pv[0]) - float(du_mv[0])) * inv_2e
                j10 = -(float(dv_pu[0]) - float(dv_mu[0])) * inv_2e
                j11 = 1.0 - (float(dv_pv[0]) - float(dv_mv[0])) * inv_2e
                det = j00 * j11 - j01 * j10
                if (not math.isfinite(det)) or abs(det) <= 1e-8:
                    break
                step_u = (j11 * fu - j01 * fv) / det
                step_v = (-j10 * fu + j00 * fv) / det
                accepted = False
                alpha = 1.0
                for _ in range(8):
                    ty = cy - alpha * step_u
                    tz = cz - alpha * step_v
                    tfu, tfv = field_fn(np.array([ty]), np.array([tz]))
                    tr = math.hypot(ty - float(tfu[0]) - xi, tz - float(tfv[0]) - yi_x)
                    if math.isfinite(tr) and tr < r_now:
                        cy, cz, r_cur = ty, tz, tr
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    break
            yu[i], yv[i], resid[i] = cy, cz, r_cur

    converged = np.isfinite(yu) & np.isfinite(yv) & np.isfinite(resid) & (resid <= tol_px)
    det_at_y = np.full(n_tot, np.nan, dtype=np.float64)
    if np.any(converged):
        det_at_y[converged] = _warp_jacobian_det(yu[converged], yv[converged], field_fn, eps=1e-4)
    unique_inv = converged & np.isfinite(det_at_y) & (det_at_y > 1e-6)
    if not globally_invertible:
        # Mark points whose Jacobian is non-positive OR where multiple grid sites can fold onto x
        # by testing whether Phi(grid) maps another distant destination close to x.
        if np.any(unique_inv):
            phi_u = gu - field_fn(gu, gv)[0]
            phi_v = gv - field_fn(gu, gv)[1]
            # Flag any point where a second disconnected cell also has det <= 0 nearby
            bad_det_pts = np.column_stack([phi_u[det_grid <= 1e-6], phi_v[det_grid <= 1e-6]])
            if bad_det_pts.shape[0] > 0:
                bt = cKDTree(bad_det_pts)
                dists, _ = bt.query(np.column_stack([xu, xv]), k=1)
                unique_inv &= dists > 2.5

    in_b = np.isfinite(yu) & np.isfinite(yv) & (yu >= 0.0) & (yu <= h - 1.0) & (yv >= 0.0) & (yv <= w - 1.0)
    sup_vals = ndi.map_coordinates(
        np.asarray(valid_b_mask, dtype=np.float64),
        [np.where(in_b, yu, -10.0), np.where(in_b, yv, -10.0)],
        order=1,
        mode="constant",
        cval=0.0,
    )
    dest_sup = in_b & (sup_vals >= 1.0 - 1e-9)
    observable = unique_inv & dest_sup
    max_res = float(np.max(resid[converged])) if np.any(converged) else float("nan")
    return {
        "true_du": yu - xu,
        "true_dv": yv - xv,
        "y_u": yu,
        "y_v": yv,
        "resid_px": resid,
        "converged_mask": converged,
        "unique_inverse_mask": unique_inv,
        "dest_supported_mask": dest_sup,
        "observable_mask": observable,
        "n_total": n_tot,
        "n_observable": int(np.sum(observable)),
        "n_nonconverged": int(np.sum(~converged)),
        "n_nonunique": int(np.sum(converged & (~unique_inv))),
        "n_unsupported_dest": int(np.sum(~dest_sup)),
        "max_inverse_residual_px": max_res,
        "min_grid_jacobian_det": min_grid_det,
        "is_globally_invertible": globally_invertible,
    }


def evaluate_target_local_consistency_check(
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
    """Explicitly separate early patch refusals, missing local maxima, weak evidence & contradiction."""
    if s_patch_uv is None:
        return {
            "verdict": "early_patch_refusal",
            "reason": "patch_not_accepted",
            "flagged_by_local_check": False,
            "early_patch_refusal": True,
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
            "verdict": "insufficient_evidence",
            "reason": "insufficient_target_support",
            "flagged_by_local_check": True,
            "early_patch_refusal": False,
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
            "verdict": "insufficient_evidence",
            "reason": "missing_target_zncc_at_proposal",
            "flagged_by_local_check": True,
            "early_patch_refusal": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": None,
            "target_joint_px_at_proposal": int(tn),
            "local_shift_uv_px": None,
            "local_vs_proposal_offset_um": None,
        }

    if not np.any(np.isfinite(zf_t)):
        return {
            "verdict": "insufficient_evidence",
            "reason": "missing_local_maximum",
            "flagged_by_local_check": True,
            "early_patch_refusal": False,
            "refine_subpixel": bool(refine_subpixel),
            "target_zncc_at_proposal": corr_out,
            "target_joint_px_at_proposal": int(tn),
            "local_shift_uv_px": None,
            "local_vs_proposal_offset_um": None,
        }

    iu_t, iv_t = np.unravel_index(int(np.nanargmax(zf_t)), zf_t.shape)
    loc_u, loc_v = float(lu_t[iu_t]), float(lv_t[iv_t])
    if refine_subpixel:
        du_sub, dv_sub, _ = op10a._subpixel_quadratic_refine(zf_t, int(iu_t), int(iv_t))
        loc_u += float(du_sub)
        loc_v += float(dv_sub)
    offset_um = round(float(math.hypot(loc_u - su, loc_v - sv) * float(pitch_um)), 4)

    if float(tz) < B2_MIN_HELDOUT_ZNCC:
        verdict, reason, flagged = "weak_local_evidence", "target_zncc_below_0p15", True
    elif offset_um > SYNTH_TRUTH_TOL_UM:
        verdict, reason, flagged = "contradictory_local_maximum", "local_peak_disagrees_gt_25um", True
    else:
        verdict, reason, flagged = "locally_consistent", "passed_zncc_and_local_peak_consistency", False

    return {
        "verdict": verdict,
        "reason": reason,
        "flagged_by_local_check": flagged,
        "early_patch_refusal": False,
        "refine_subpixel": bool(refine_subpixel),
        "target_zncc_at_proposal": corr_out,
        "target_joint_px_at_proposal": int(tn),
        "local_shift_uv_px": [round(loc_u, 4), round(loc_v, 4)],
        "local_vs_proposal_offset_um": offset_um,
    }


def evaluate_realct_known_local_distortion_benchmark_v2(
    real_ct_patches: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Replay the 24 real-CT elastic-warp cases with exact `y - d(y) = x` truth and local controls."""
    rng = np.random.default_rng(seed)
    arms_k = ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe")
    stats: dict[str, dict[str, Any]] = {
        a: {
            "n": 0,
            "both_dir_pass": 0,
            "orig_meds": [],
            "exact_meds": [],
            "exact_p95s": [],
            "target_med_gt_25um": 0,
            "target_p95_gt_25um": 0,
            "controls": {
                "patch_only": {"kept": 0, "wrong_kept": 0, "correct_blocked": 0},
                "integer_local": {"kept": 0, "wrong_kept": 0, "correct_blocked": 0},
                "subpixel_local": {"kept": 0, "wrong_kept": 0, "correct_blocked": 0},
            },
        }
        for a in arms_k
    }
    cases_detail: list[dict[str, Any]] = []
    tot_target_px = 0
    tot_valid_px = 0
    max_resid_all = 0.0
    max_ref_change_um = 0.0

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

        def field_fn(u_a: np.ndarray, v_a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return (
                du0 + amp_px * np.sin(2.0 * math.pi * v_a / max(64.0, float(w)) + 0.4),
                dv0 + amp_px * np.cos(2.0 * math.pi * u_a / max(64.0, float(h)) - 0.3),
            )

        uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        du_f, dv_f = field_fn(uu, vv)
        src_u = uu - du_f
        src_v = vv - dv_f
        in_b = (src_u >= 0.0) & (src_u <= h - 1.0) & (src_v >= 0.0) & (src_v <= w - 1.0)
        val_clean = np.where(mask, img, float(np.median(img[mask])))
        ib_raw = ndi.map_coordinates(val_clean, [np.clip(src_u, 0, h - 1), np.clip(src_v, 0, w - 1)], order=1, mode="nearest")
        mb_raw = ndi.map_coordinates(mask.astype(np.float64), [np.clip(src_u, 0, h - 1), np.clip(src_v, 0, w - 1)], order=1, mode="constant", cval=0.0) >= 0.99
        mb = in_b & mb_raw
        yn = np.linspace(-1.0, 1.0, h)[:, None]
        xn = np.linspace(-1.0, 1.0, w)[None, :]
        ia = np.where(mask, img + 15.0 * (0.6 * yn + 0.4 * xn) + rng.normal(0.0, 2.2, (h, w)), np.nan)
        ib = np.where(mb, ib_raw - 15.0 * (0.4 * yn - 0.6 * xn + 0.35 * (yn * yn + xn * xn)) + rng.normal(0.0, 2.2, (h, w)), np.nan)

        tu, tv = uu[cm], vv[cm]
        sol = solve_forward_displacement_from_inverse_warp(tu, tv, field_fn, mb, (h, w))
        tot_target_px += sol["n_total"]
        tot_valid_px += sol["n_observable"]
        if math.isfinite(sol["max_inverse_residual_px"]):
            max_resid_all = max(max_resid_all, sol["max_inverse_residual_px"])
        obs_m = sol["observable_mask"]
        ref_chg = float(np.max(np.hypot(sol["true_du"][obs_m] - du_f[cm][obs_m], sol["true_dv"][obs_m] - dv_f[cm][obs_m]) * pitch))
        max_ref_change_um = max(max_ref_change_um, ref_chg)

        da, mda = compute_mask_normalized_dog_2d(ia, mask, pitch)
        db, mdb = compute_mask_normalized_dog_2d(ib, mb, pitch)

        row_d: dict[str, Any] = {
            "component_id": str(patch["component_id"]),
            "band_id": str(patch["band_id"]),
            "warp_amp_um": round(amp_px * pitch, 3),
            "n_target_px": sol["n_total"],
            "n_observable_px": sol["n_observable"],
            "max_inverse_residual_px": sol["max_inverse_residual_px"],
            "reference_change_max_um": round(ref_chg, 4),
            "is_globally_invertible": sol["is_globally_invertible"],
        }

        for prefix, a_in, ma_in, b_in, mb_in in (
            ("Raw_CT", ia, mask, ib, mb),
            ("MaskNorm_DoG", da, mda, db, mdb),
        ):
            fw = evaluate_b2_score_surface_both_peak_rules(a_in, ma_in, b_in, mb_in, pitch, precomputed_prefix=prefix)["distinct_outside_lobe"]
            rv = evaluate_b2_score_surface_both_peak_rules(b_in, mb_in, a_in, ma_in, pitch, precomputed_prefix=prefix)["distinct_outside_lobe"]
            arm = fw["arm"]
            st = stats[arm]
            st["n"] += 1
            both_pass = bool(fw["identifiable"] and rv["identifiable"] and fw["applied_shift_uv_px"] is not None)
            if both_pass:
                st["both_dir_pass"] += 1
                su, sv = float(fw["applied_shift_uv_px"][0]), float(fw["applied_shift_uv_px"][1])
                e_orig = np.hypot(su - du_f[cm], sv - dv_f[cm]) * pitch
                e_exact = np.hypot(su - sol["true_du"][obs_m], sv - sol["true_dv"][obs_m]) * pitch
                orig_med = round(float(np.median(e_orig)), 4)
                exact_med = round(float(np.median(e_exact)), 4)
                exact_p95 = round(float(np.percentile(e_exact, 95.0)), 4)
                st["orig_meds"].append(orig_med)
                st["exact_meds"].append(exact_med)
                st["exact_p95s"].append(exact_p95)
                is_wrong = exact_med > SYNTH_TRUTH_TOL_UM
                if is_wrong:
                    st["target_med_gt_25um"] += 1
                if exact_p95 > SYNTH_TRUTH_TOL_UM:
                    st["target_p95_gt_25um"] += 1

                g_int = evaluate_target_local_consistency_check(a_in, ma_in, b_in, mb_in, cm, (su, sv), pitch, refine_subpixel=False)
                g_sub = evaluate_target_local_consistency_check(a_in, ma_in, b_in, mb_in, cm, (su, sv), pitch, refine_subpixel=True)

                for cname, kept in (
                    ("patch_only", True),
                    ("integer_local", not g_int["flagged_by_local_check"]),
                    ("subpixel_local", not g_sub["flagged_by_local_check"]),
                ):
                    cs = st["controls"][cname]
                    if kept:
                        cs["kept"] += 1
                        if is_wrong:
                            cs["wrong_kept"] += 1
                    elif not is_wrong:
                        cs["correct_blocked"] += 1
                row_d[arm] = {
                    "fwd_pass": bool(fw["identifiable"]),
                    "rev_pass": bool(rv["identifiable"]),
                    "both_dir_pass": True,
                    "original_med_err_um": orig_med,
                    "exact_valid_med_err_um": exact_med,
                    "exact_valid_p95_err_um": exact_p95,
                    "wrong_gt_25um": is_wrong,
                    "integer_local": g_int,
                    "subpixel_local": g_sub,
                }
            else:
                row_d[arm] = {
                    "fwd_pass": bool(fw["identifiable"]),
                    "rev_pass": bool(rv["identifiable"]),
                    "both_dir_pass": False,
                    "original_med_err_um": None,
                    "exact_valid_med_err_um": None,
                    "exact_valid_p95_err_um": None,
                    "wrong_gt_25um": None,
                }
        cases_detail.append(row_d)

    arms_sum = {}
    for arm, st in stats.items():
        arms_sum[arm] = {
            "n": st["n"],
            "both_dir_pass": st["both_dir_pass"],
            "original_median_of_target_medians_um": round(float(np.median(st["orig_meds"])), 4) if st["orig_meds"] else None,
            "corrected_median_of_target_medians_um": round(float(np.median(st["exact_meds"])), 4) if st["exact_meds"] else None,
            "median_of_target_p95s_um": round(float(np.median(st["exact_p95s"])), 4) if st["exact_p95s"] else None,
            "target_med_gt_25um": st["target_med_gt_25um"],
            "target_p95_gt_25um": st["target_p95_gt_25um"],
            "controls": st["controls"],
        }
    return {
        "seed": seed,
        "n_patches": len(cases_detail),
        "total_target_px": tot_target_px,
        "total_observable_valid_px": tot_valid_px,
        "max_inverse_residual_px": max_resid_all,
        "max_reference_change_um": round(max_ref_change_um, 4),
        "arms": arms_sum,
        "cases": cases_detail,
    }


def run_upgraded_synthetic_and_paired_boundary_benchmark(
    *,
    seed_landmarks: int = 42,
    seed_stress: int = 42102,
    pitch_um: float = 8.640,
    h: int = 128,
    w: int = 128,
) -> dict[str, Any]:
    """Run Family 3 (renamed p95), Family 9 (+ paired correct controls), and Seed-42102 stress test."""
    rng = np.random.default_rng(seed_landmarks)
    ones = np.ones((h, w), dtype=bool)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    lm_u, lm_v = np.meshgrid(np.linspace(20.0, h - 21.0, 5), np.linspace(20.0, w - 21.0, 5), indexing="ij")
    lm_u_f, lm_v_f = lm_u.ravel(), lm_v.ravel()
    target_mask = np.zeros((h, w), dtype=bool)
    target_mask[68:100, 68:100] = True
    tu_f, tv_f = np.where(target_mask)
    tu_f, tv_f = tu_f.astype(np.float64), tv_f.astype(np.float64)

    arms_k = ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe")

    # Family 3: Exact rotated+translated landmarks (12 pairs) — explicitly labeled median-of-case p95
    rot_res = {a: {"n": 0, "accepted": 0, "lm_med": [], "lm_p95": [], "tg_med": [], "tg_p95": [], "target_wrong": 0} for a in arms_k}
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
                st["lm_med"].append(float(np.median(lm_e)))
                st["lm_p95"].append(float(np.percentile(lm_e, 95.0)))
                st["tg_med"].append(float(np.median(tg_e)))
                st["tg_p95"].append(float(np.percentile(tg_e, 95.0)))
                if float(np.median(tg_e)) > SYNTH_TRUTH_TOL_UM:
                    st["target_wrong"] += 1

    family3 = {
        a: {
            "n": s["n"],
            "accepted": s["accepted"],
            "target_wrong": s["target_wrong"],
            "median_landmark_err_um": round(float(np.median(s["lm_med"])), 4) if s["lm_med"] else None,
            "median_of_case_p95_landmark_err_um": round(float(np.median(s["lm_p95"])), 4) if s["lm_p95"] else None,
            "median_target_err_um": round(float(np.median(s["tg_med"])), 4) if s["tg_med"] else None,
            "median_of_case_p95_target_err_um": round(float(np.median(s["tg_p95"])), 4) if s["tg_p95"] else None,
        }
        for a, s in rot_res.items()
    }

    # Family 9: 12 partial-copy decoys + 12 paired identical-flank correct controls
    decoy_shift = (4.25, -3.50)
    discord_shift = (-7.50, 6.25)
    target_box = np.zeros((h, w), dtype=bool)
    target_box[64:104, 64:104] = True

    def _init_f9_arm() -> dict[str, Any]:
        return {
            "decoy_n": 0,
            "decoy_early_patch_refusals": 0,
            "decoy_patch_accepted_wrong": 0,
            "int_local_catches_on_wrong_accepted": 0,
            "int_local_wrong_kept": 0,
            "int_local_catch_reasons": {},
            "sub_local_catches_on_wrong_accepted": 0,
            "sub_local_wrong_kept": 0,
            "sub_local_catch_reasons": {},
            "paired_correct_n": 0,
            "paired_correct_early_patch_refusals": 0,
            "paired_correct_patch_accepted": 0,
            "paired_correct_int_blocked": 0,
            "paired_correct_sub_blocked": 0,
        }

    f9_stats = {a: _init_f9_arm() for a in arms_k}
    for k in range(12):
        mode = "unrelated_target" if k < 6 else "discordant_shift_target"
        base = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0)
        n_a = rng.normal(0.0, 2.0, (h, w))
        ia = base + n_a
        flank = _shift_image(base, decoy_shift[0], decoy_shift[1])
        right = _make_textured_sheet(rng, h, w, pitch_um, cupping=0.0) if mode == "unrelated_target" else _shift_image(base, discord_shift[0], discord_shift[1])
        n_b = rng.normal(0.0, 2.0, (h, w))
        ib_decoy = flank.copy()
        ib_decoy[target_box] = right[target_box]
        ib_decoy = ib_decoy + n_b
        ib_ctrl = flank + n_b

        for is_decoy, ib_cur in ((True, ib_decoy), (False, ib_ctrl)):
            da, mda = compute_mask_normalized_dog_2d(ia, ones, pitch_um)
            db, mdb = compute_mask_normalized_dog_2d(ib_cur, ones, pitch_um)
            for prefix, a_s, ma_s, b_s, mb_s in (
                ("Raw_CT", ia, ones, ib_cur, ones),
                ("MaskNorm_DoG", da, mda, db, mdb),
            ):
                fw = evaluate_b2_score_surface_both_peak_rules(a_s, ma_s, b_s, mb_s, pitch_um, precomputed_prefix=prefix)["distinct_outside_lobe"]
                st = f9_stats[fw["arm"]]
                s_p = fw["applied_shift_uv_px"] if fw["identifiable"] else None
                gi = evaluate_target_local_consistency_check(a_s, ma_s, b_s, mb_s, target_mask, s_p, pitch_um, refine_subpixel=False)
                gs = evaluate_target_local_consistency_check(a_s, ma_s, b_s, mb_s, target_mask, s_p, pitch_um, refine_subpixel=True)
                if is_decoy:
                    st["decoy_n"] += 1
                    if s_p is None:
                        st["decoy_early_patch_refusals"] += 1
                    else:
                        st["decoy_patch_accepted_wrong"] += 1
                        if gi["flagged_by_local_check"]:
                            st["int_local_catches_on_wrong_accepted"] += 1
                            st["int_local_catch_reasons"][gi["reason"]] = st["int_local_catch_reasons"].get(gi["reason"], 0) + 1
                        else:
                            st["int_local_wrong_kept"] += 1
                        if gs["flagged_by_local_check"]:
                            st["sub_local_catches_on_wrong_accepted"] += 1
                            st["sub_local_catch_reasons"][gs["reason"]] = st["sub_local_catch_reasons"].get(gs["reason"], 0) + 1
                        else:
                            st["sub_local_wrong_kept"] += 1
                else:
                    st["paired_correct_n"] += 1
                    if s_p is None:
                        st["paired_correct_early_patch_refusals"] += 1
                    else:
                        st["paired_correct_patch_accepted"] += 1
                        if gi["flagged_by_local_check"]:
                            st["paired_correct_int_blocked"] += 1
                        if gs["flagged_by_local_check"]:
                            st["paired_correct_sub_blocked"] += 1

    # Seed-42102 paired boundary stress test (exact match to Ada's check_guard.py)
    pitch_list = (8.640, 9.362)
    flank_s = np.array([4.25, -3.5])
    radius_list = (0.0, 20.0, 28.0, 40.0)
    stress_rows: list[dict[str, Any]] = []
    for p_cur in pitch_list:
        rng_s = np.random.default_rng(seed_stress)
        for k in range(16):
            base = _make_textured_sheet(rng_s, w, w, p_cur)
            a_s = base + rng_s.normal(0.0, 2.0, (w, w))
            noise_s = rng_s.normal(0.0, 2.0, (w, w))
            plain = _shift_image(base, float(flank_s[0]), float(flank_s[1]))
            theta = 2.0 * math.pi * k / 16.0
            for radius in radius_list:
                true_shift = flank_s + radius * np.array([math.sin(theta), math.cos(theta)]) / p_cur
                local = _shift_image(base, float(true_shift[0]), float(true_shift[1]))
                for size in (16, 32):
                    half = size // 2
                    cm_s = np.zeros((w, w), dtype=bool)
                    cm_s[64 - half : 64 + half, 64 - half : 64 + half] = True
                    sup_s = np.zeros_like(cm_s)
                    sup_s[64 - half - 11 : 64 + half + 11, 64 - half - 11 : 64 + half + 11] = True
                    b_s = np.where(sup_s, local, plain) + noise_s
                    row_s: dict[str, Any] = {"case": k, "pitch_um": p_cur, "side_px": size, "flank_target_diff_um": radius}
                    for dog in (False, True):
                        tag = "dog" if dog else "raw"
                        ia_c, ma_c, ib_c, mb_c = (a_s, ones, b_s, ones)
                        pfx = "Raw_CT"
                        if dog:
                            ia_c, ma_c = compute_mask_normalized_dog_2d(a_s, ones, p_cur)
                            ib_c, mb_c = compute_mask_normalized_dog_2d(b_s, ones, p_cur)
                            pfx = "MaskNorm_DoG"
                        fw = evaluate_b2_score_surface_both_peak_rules(ia_c, ma_c, ib_c, mb_c, p_cur, precomputed_prefix=pfx)["distinct_outside_lobe"]
                        rv = evaluate_b2_score_surface_both_peak_rules(ib_c, mb_c, ia_c, ma_c, p_cur, precomputed_prefix=pfx)["distinct_outside_lobe"]
                        both = bool(fw["identifiable"] and rv["identifiable"] and fw["applied_shift_uv_px"] is not None)
                        if not both:
                            row_s[tag] = {"both_dir_pass": False}
                            continue
                        sh = np.asarray(fw["applied_shift_uv_px"], dtype=np.float64)
                        err_um = float(np.linalg.norm(true_shift - sh) * p_cur)
                        wrong = err_um > SYNTH_TRUTH_TOL_UM
                        gi = evaluate_target_local_consistency_check(ia_c, ma_c, ib_c, mb_c, cm_s, sh.tolist(), p_cur, refine_subpixel=False)
                        gs = evaluate_target_local_consistency_check(ia_c, ma_c, ib_c, mb_c, cm_s, sh.tolist(), p_cur, refine_subpixel=True)
                        row_s[tag] = {
                            "both_dir_pass": True,
                            "error_um": round(err_um, 4),
                            "wrong": wrong,
                            "int_flagged": gi["flagged_by_local_check"],
                            "int_reason": gi["reason"],
                            "sub_flagged": gs["flagged_by_local_check"],
                            "sub_reason": gs["reason"],
                        }
                    stress_rows.append(row_s)

    stress_table: dict[str, Any] = {}
    for radius in radius_list:
        r_key = f"{int(radius)}um"
        sub = [r for r in stress_rows if r["flank_target_diff_um"] == radius]
        stress_table[r_key] = {}
        for tag in ("raw", "dog"):
            passed = [r[tag] for r in sub if r[tag]["both_dir_pass"]]
            wr = [x for x in passed if x["wrong"]]
            co = [x for x in passed if not x["wrong"]]
            stress_table[r_key][tag] = {
                "n_conditions": len(sub),
                "both_dir_pass": len(passed),
                "wrong_n": len(wr),
                "correct_n": len(co),
                "int_wrong_kept": sum(1 for x in wr if not x["int_flagged"]),
                "int_correct_blocked": sum(1 for x in co if x["int_flagged"]),
                "sub_wrong_kept": sum(1 for x in wr if not x["sub_flagged"]),
                "sub_correct_blocked": sum(1 for x in co if x["sub_flagged"]),
            }

    return {
        "seed_landmarks": seed_landmarks,
        "seed_stress": seed_stress,
        "pitch_um": pitch_um,
        "family3_exact_rotated_landmarks": family3,
        "family9_partial_copy_and_paired_controls": f9_stats,
        "seed42102_paired_boundary_stress": {
            "n_conditions_per_method": len(stress_rows),
            "note": "64 correlated conditions per radius row reusing 16 texture/direction draws across 2 pitches x 2 sizes.",
            "table": stress_table,
        },
    }


# =============================================================================
# 2. COMMON TWO-SURFACE FRAME, STRICT ZERO-SHARED REPROJECTION & FIT-ONLY TESTS
# =============================================================================


def compute_common_two_surface_frame(
    pts_a_sub: np.ndarray,
    nrm_a_sub: np.ndarray,
    dmid_a_sub: np.ndarray,
    obs_a_sub: np.ndarray,
    pts_b_sub: np.ndarray,
    nrm_b_sub: np.ndarray,
    dmid_b_sub: np.ndarray,
    obs_b_sub: np.ndarray,
    *,
    pad_vx: float = 16.0,
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Build ONE integer origin & volume shape enclosing BOTH `A` and `B` midplanes + margin."""
    chunks: list[np.ndarray] = []
    for pts, nrm, dmid, obs in (
        (pts_a_sub, nrm_a_sub, dmid_a_sub, obs_a_sub),
        (pts_b_sub, nrm_b_sub, dmid_b_sub, obs_b_sub),
    ):
        p = np.asarray(pts, dtype=np.float64)
        n = np.asarray(nrm, dtype=np.float64)
        d = np.asarray(dmid, dtype=np.float64)
        ok = np.asarray(obs, dtype=bool) & np.all(np.isfinite(p), axis=-1) & np.all(np.isfinite(n), axis=-1) & np.isfinite(d)
        n_norm = np.linalg.norm(np.where(ok[..., None], n, 0.0), axis=-1)
        ok &= n_norm > 1e-8
        if np.any(ok):
            n_u = n[ok] / n_norm[ok, None]
            chunks.append(p[ok] + d[ok, None] * n_u)
    if not chunks:
        raise ValueError("Cannot build common two-surface frame: zero finite midplane points on both surfaces.")
    all_mid = np.concatenate(chunks, axis=0)
    origin = np.floor(np.min(all_mid, axis=0) - float(pad_vx)).astype(np.int64).astype(np.float64)
    hi = np.ceil(np.max(all_mid, axis=0) + float(pad_vx)).astype(np.int64).astype(np.float64)
    shape = tuple(max(32, int(v)) for v in (hi - origin + 4.0))
    return origin, shape


def assert_all_used_points_in_frame(
    pts_zyx: np.ndarray,
    used_mask: np.ndarray,
    vol_shape: Tuple[int, int, int],
    *,
    label: str = "surface",
) -> None:
    """Raise `ValueError` immediately if ANY used 3D point falls outside valid trilinear bounds."""
    m = np.asarray(used_mask, dtype=bool)
    if not np.any(m):
        return
    pts = np.asarray(pts_zyx, dtype=np.float64)[m]
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"Non-finite used 3D coordinate in {label}.")
    hi = np.asarray([float(vol_shape[0]) - 2.000001, float(vol_shape[1]) - 2.000001, float(vol_shape[2]) - 2.000001], dtype=np.float64)
    oob = np.any((pts < 0.0) | (pts > hi[None, :]), axis=-1)
    if np.any(oob):
        raise ValueError(f"{int(np.sum(oob))} used point(s) in {label} fall outside common frame {vol_shape}.")


def pullback_positive_bilinear_corners(
    proj: Mapping[str, Any],
    receiver_mask: np.ndarray,
    source_shape: Tuple[int, int],
) -> np.ndarray:
    """Return native source pixels receiving positive bilinear weight (`> 1e-12`) from `receiver_mask`."""
    sh, sw = int(source_shape[0]), int(source_shape[1])
    hit = np.zeros((sh, sw), dtype=bool)
    use = np.asarray(receiver_mask, dtype=bool) & proj["proj_valid_mask"]
    if not np.any(use):
        return hit
    u = np.asarray(proj["ub0_map"], dtype=np.float64)[use]
    v = np.asarray(proj["vb0_map"], dtype=np.float64)[use]
    ok_uv = np.isfinite(u) & np.isfinite(v) & (u >= 0.0) & (u <= sh - 1.0) & (v >= 0.0) & (v <= sw - 1.0)
    u, v = u[ok_uv], v[ok_uv]
    i = np.floor(u).astype(np.int64)
    j = np.floor(v).astype(np.int64)
    fu = u - i
    fv = v - j
    for di, wu in ((0, 1.0 - fu), (1, fu)):
        for dj, wv in ((0, 1.0 - fv), (1, fv)):
            pos = (wu * wv) > 1e-12
            if np.any(pos):
                hit[np.minimum(i[pos] + di, sh - 1), np.minimum(j[pos] + dj, sw - 1)] = True
    return hit


def _unique_corner_ids_checked(pts_zyx: np.ndarray, vol_shape: Tuple[int, int, int]) -> np.ndarray:
    if pts_zyx.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    ids = _batch_trilinear_corner_ids(pts_zyx, vol_shape)
    if not np.all(np.any(ids >= 0, axis=-1)):
        raise ValueError(f"Out-of-frame trilinear corner ID encountered in volume shape {vol_shape}.")
    return np.unique(ids[ids >= 0])


def _build_verified_disjoint_two_sheet_domains(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    fit_a_init: np.ndarray,
    res_a_init: np.ndarray,
    fit_b_init: np.ndarray,
    res_b_init: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    min_3d_sep_vx: float = 2.5,
) -> dict[str, Any]:
    """Cross-sheet & within-sheet trim + strict permitted-corner reprojection + 0-overlap assertions."""
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    mid_a, mid_b = ga["mid_pos_zyx"], gb["mid_pos_zyx"]
    ct_a = surf_a.ct_stack[:, :, 0].astype(np.float64)
    ct_b = surf_b.ct_stack[:, :, 0].astype(np.float64)
    ma = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]) & np.isfinite(ct_a)
    mb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"]) & np.isfinite(ct_b)

    res_a = ma & np.asarray(res_a_init, dtype=bool)
    res_b = mb & np.asarray(res_b_init, dtype=bool)
    fit_a = ma & np.asarray(fit_a_init, dtype=bool) & (~res_a)
    fit_b = mb & np.asarray(fit_b_init, dtype=bool) & (~res_b)

    assert_all_used_points_in_frame(mid_a, fit_a | res_a, vol_shape_zyx, label="surf_a")
    assert_all_used_points_in_frame(mid_b, fit_b | res_b, vol_shape_zyx, label="surf_b")

    # Within-sheet 3D separation trim (against own reserve) and cross-sheet 3D separation trim
    res_pts_list = [mid_a[res_a]] if np.any(res_a) else []
    if np.any(res_b):
        res_pts_list.append(mid_b[res_b])
    if res_pts_list:
        res_tree = cKDTree(np.concatenate(res_pts_list, axis=0))
        if np.any(fit_a):
            fu, fv = np.where(fit_a)
            df, _ = res_tree.query(mid_a[fu, fv], k=1)
            fit_a[fu[df <= float(min_3d_sep_vx)], fv[df <= float(min_3d_sep_vx)]] = False
        if np.any(fit_b):
            fu, fv = np.where(fit_b)
            df, _ = res_tree.query(mid_b[fu, fv], k=1)
            fit_b[fu[df <= float(min_3d_sep_vx)], fv[df <= float(min_3d_sep_vx)]] = False

    # Exact 8-corner trilinear voxel conflict trim across BOTH sheets
    v_res_all = np.union1d(
        _unique_corner_ids_checked(mid_a[res_a], vol_shape_zyx),
        _unique_corner_ids_checked(mid_b[res_b], vol_shape_zyx),
    )
    if v_res_all.size > 0:
        for mf, mid_s in ((fit_a, mid_a), (fit_b, mid_b)):
            if np.any(mf):
                fu, fv = np.where(mf)
                ids = _batch_trilinear_corner_ids(mid_s[fu, fv], vol_shape_zyx)
                bad = np.isin(ids, v_res_all).any(axis=-1)
                mf[fu[bad], fv[bad]] = False

    # Strict permitted-corner reprojection (M 338 repair: all positive bilinear corners in mask!)
    ct_ba_fit, ok_ba_fit = _bilinear_interp_strict_2d(ct_b, fit_b, proj_ab["ub0_map"], proj_ab["vb0_map"])
    mba_fit = proj_ab["proj_valid_mask"] & ok_ba_fit & np.isfinite(ct_ba_fit)
    ct_ba_res, ok_ba_res = _bilinear_interp_strict_2d(ct_b, res_b, proj_ab["ub0_map"], proj_ab["vb0_map"])
    mba_res = proj_ab["proj_valid_mask"] & ok_ba_res & np.isfinite(ct_ba_res)

    ct_ab_fit, ok_ab_fit = _bilinear_interp_strict_2d(ct_a, fit_a, proj_ba["ub0_map"], proj_ba["vb0_map"])
    mab_fit = proj_ba["proj_valid_mask"] & ok_ab_fit & np.isfinite(ct_ab_fit)
    ct_ab_res, ok_ab_res = _bilinear_interp_strict_2d(ct_a, res_a, proj_ba["ub0_map"], proj_ba["vb0_map"])
    mab_res = proj_ba["proj_valid_mask"] & ok_ab_res & np.isfinite(ct_ab_res)

    # Pullbacks & hard assertions on zero cross-leakage and zero shared voxels
    pb_fit = pullback_positive_bilinear_corners(proj_ab, mba_fit, mb.shape)
    pb_res = pullback_positive_bilinear_corners(proj_ab, mba_res, mb.shape)
    pa_fit = pullback_positive_bilinear_corners(proj_ba, mab_fit, ma.shape)
    pa_res = pullback_positive_bilinear_corners(proj_ba, mab_res, ma.shape)

    assert int(np.sum(pa_fit & (~fit_a))) == 0, "Reverse fit projection pulled unpermitted A corner"
    assert int(np.sum(pb_fit & (~fit_b))) == 0, "Forward fit projection pulled unpermitted B corner"
    assert int(np.sum(pb_res & (~res_b))) == 0, "Forward reserve projection pulled unpermitted B corner"
    assert int(np.sum(pa_res & (~res_a))) == 0, "Reverse reserve projection pulled unpermitted A corner"
    assert int(np.sum(pb_fit & pb_res)) == 0, "Projected fit/reserve reused same native B pixel"
    assert int(np.sum(pa_fit & pa_res)) == 0, "Projected fit/reserve reused same native A pixel"

    v_fit_used = np.union1d(
        _unique_corner_ids_checked(mid_a[fit_a | pa_fit], vol_shape_zyx),
        _unique_corner_ids_checked(mid_b[fit_b | pb_fit], vol_shape_zyx),
    )
    v_res_used = np.union1d(
        _unique_corner_ids_checked(mid_a[res_a | pa_res], vol_shape_zyx),
        _unique_corner_ids_checked(mid_b[res_b | pb_res], vol_shape_zyx),
    )
    shared_vox = int(np.intersect1d(v_fit_used, v_res_used, assume_unique=True).size)
    assert shared_vox == 0, f"Post-reprojection shared input voxels must be 0, got {shared_vox}"

    pitch = float(surf_a.pitch_um)
    min_sep_a_um = None
    if np.any(fit_a) and np.any(res_a):
        min_sep_a_um = round(float(np.min(cKDTree(mid_a[res_a]).query(mid_a[fit_a], k=1)[0])) * pitch, 3)
    min_sep_b_um = None
    if np.any(fit_b) and np.any(res_b):
        min_sep_b_um = round(float(np.min(cKDTree(mid_b[res_b]).query(mid_b[fit_b], k=1)[0])) * pitch, 3)

    return {
        "fit_a": fit_a,
        "res_a": res_a,
        "fit_b": fit_b,
        "res_b": res_b,
        "ct_a": ct_a,
        "ct_b": ct_b,
        "ct_ba_fit": ct_ba_fit,
        "mba_fit": mba_fit,
        "ct_ba_res": ct_ba_res,
        "mba_res": mba_res,
        "ct_ab_fit": ct_ab_fit,
        "mab_fit": mab_fit,
        "ct_ab_res": ct_ab_res,
        "mab_res": mab_res,
        "audit": {
            "shared_input_voxels": shared_vox,
            "shared_native_projection_b_pixels": int(np.sum(pb_fit & pb_res)),
            "shared_native_projection_a_pixels": int(np.sum(pa_fit & pa_res)),
            "outside_frame_points_a": 0,
            "outside_frame_points_b": 0,
            "fit_available_voxels": int(v_fit_used.size),
            "reserve_available_voxels": int(v_res_used.size),
            "min_3d_sep_a_um": min_sep_a_um,
            "min_3d_sep_b_um": min_sep_b_um,
        },
    }


def _evaluate_fit_only_then_frozen_reserve(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    domains: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    *,
    use_dog: bool,
) -> dict[str, Any]:
    """Select & freeze transform strictly on fit masks, then evaluate reserve & target support."""
    pitch = float(surf_a.pitch_um)
    prefix = "MaskNorm_DoG" if use_dog else "Raw_CT"
    cm = np.asarray(comp_mask_a, dtype=bool)
    audit = dict(domains["audit"])

    fit_a, res_a = domains["fit_a"], domains["res_a"]
    fit_b, res_b = domains["fit_b"], domains["res_b"]
    mba_fit, mba_res = domains["mba_fit"], domains["mba_res"]
    mab_fit = domains["mab_fit"]
    ct_a, ct_b = domains["ct_a"], domains["ct_b"]
    ct_ba_fit, ct_ba_res = domains["ct_ba_fit"], domains["ct_ba_res"]
    ct_ab_fit = domains["ct_ab_fit"]

    res_tar_raw_px = int(np.sum(res_a & cm))
    base_out: dict[str, Any] = {
        "arm": f"{prefix}+Distinct_Outside_Lobe",
        "use_dog": bool(use_dog),
        "audit": audit,
        "reserved_target_raw_px": res_tar_raw_px,
        "reserved_target_filtered_px": 0,
        "fit_two_dir_pass": False,
        "fit_fwd_pass": False,
        "fit_rev_pass": False,
        "refusal_stage": None,
        "fit_fwd_reasons": [],
        "fit_rev_reasons": [],
        "frozen_shift_ab_uv_px": None,
        "frozen_shift_ba_uv_px": None,
        "reserved_full_joint_px": 0,
        "reserved_full_zncc": None,
        "reserved_target_joint_px": 0,
        "reserved_target_zncc_min16": None,
        "reserved_target_zncc_min64": None,
        "target_support_status": "not_evaluated_fit_refused",
        "reserved_target_int_local": None,
        "reserved_target_sub_local": None,
        "reserved_3d_cycle_median_um": None,
        "reserved_target_3d_cycle_median_um": None,
        "reserved_target_cycle_available": False,
        "diagnostic_rejected_unconstrained_peak": None,
    }

    if int(np.sum(fit_a & mba_fit)) < 64 or int(np.sum(fit_b & mab_fit)) < 64:
        base_out["refusal_stage"] = "insufficient_raw_fit_support"
        return base_out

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
        base_out["refusal_stage"] = "insufficient_filtered_fit_support"
        return base_out

    fwd_fit = evaluate_b2_score_surface_both_peak_rules(ia_f, ma_f, ib_f, mb_f, pitch, precomputed_prefix=prefix)["distinct_outside_lobe"]
    rev_fit = evaluate_b2_score_surface_both_peak_rules(jb_f, mbn_f, ja_f, man_f, pitch, precomputed_prefix=prefix)["distinct_outside_lobe"]
    f_ok = bool(fwd_fit["identifiable"] and fwd_fit["applied_shift_uv_px"] is not None)
    r_ok = bool(rev_fit["identifiable"] and rev_fit["applied_shift_uv_px"] is not None)
    both_ok = f_ok and r_ok
    base_out.update({
        "fit_fwd_pass": f_ok,
        "fit_rev_pass": r_ok,
        "fit_two_dir_pass": both_ok,
        "fit_fwd_reasons": list(fwd_fit["reasons"]),
        "fit_rev_reasons": list(rev_fit["reasons"]),
    })

    if not both_ok:
        base_out["refusal_stage"] = "fit_forward_rejected" if not f_ok else "fit_reverse_rejected"
        # Isolate any unconstrained peak strictly inside diagnostic field (never primary reserve metrics!)
        if fwd_fit["fitted_shift_uv_px"] is not None:
            base_out["diagnostic_rejected_unconstrained_peak"] = [round(float(v), 4) for v in fwd_fit["fitted_shift_uv_px"]]
        return base_out

    # Freeze transform strictly from fit-only decision BEFORE touching any reserve intensities!
    s_ab = [float(fwd_fit["applied_shift_uv_px"][0]), float(fwd_fit["applied_shift_uv_px"][1])]
    s_ba = [float(rev_fit["applied_shift_uv_px"][0]), float(rev_fit["applied_shift_uv_px"][1])]
    base_out["frozen_shift_ab_uv_px"] = [round(s_ab[0], 4), round(s_ab[1], 4)]
    base_out["frozen_shift_ba_uv_px"] = [round(s_ba[0], 4), round(s_ba[1], 4)]

    if use_dog:
        ia_r, ma_r = compute_mask_normalized_dog_2d(ct_a, res_a, pitch)
        ib_r, mb_r = compute_mask_normalized_dog_2d(ct_ba_res, mba_res, pitch)
    else:
        ia_r, ma_r = ct_a, res_a
        ib_r, mb_r = ct_ba_res, mba_res

    base_out["reserved_target_filtered_px"] = int(np.sum(ma_r & cm))
    if np.any(ma_r) and np.any(mb_r):
        fz, fn, _ = op10a._evaluate_shifted_zncc(
            np.where(ma_r, ia_r, 0.0), ma_r, np.where(mb_r, ib_r, 0.0), mb_r, s_ab[0], s_ab[1], min_joint_pixels=16
        )
        base_out["reserved_full_joint_px"] = int(fn)
        base_out["reserved_full_zncc"] = None if fz is None else round(float(fz), 6)

    tar_r = ma_r & cm
    if int(np.sum(tar_r)) == 0:
        base_out["target_support_status"] = "no_target_pixels_in_reserve"
    elif np.any(mb_r):
        tz16, tn16, _ = op10a._evaluate_shifted_zncc(
            np.where(ma_r, ia_r, 0.0), tar_r, np.where(mb_r, ib_r, 0.0), mb_r, s_ab[0], s_ab[1], min_joint_pixels=16
        )
        tz64, _, _ = op10a._evaluate_shifted_zncc(
            np.where(ma_r, ia_r, 0.0), tar_r, np.where(mb_r, ib_r, 0.0), mb_r, s_ab[0], s_ab[1], min_joint_pixels=64
        )
        base_out["reserved_target_joint_px"] = int(tn16)
        base_out["reserved_target_zncc_min16"] = None if tz16 is None else round(float(tz16), 6)
        base_out["reserved_target_zncc_min64"] = None if tz64 is None else round(float(tz64), 6)
        if int(tn16) >= 64:
            base_out["target_support_status"] = "evaluable_ge64"
            base_out["reserved_target_int_local"] = evaluate_target_local_consistency_check(
                ia_r, ma_r, ib_r, mb_r, cm, s_ab, pitch, refine_subpixel=False, min_joint_pixels=64
            )
            base_out["reserved_target_sub_local"] = evaluate_target_local_consistency_check(
                ia_r, ma_r, ib_r, mb_r, cm, s_ab, pitch, refine_subpixel=True, min_joint_pixels=64
            )
        elif int(tn16) >= 16:
            base_out["target_support_status"] = "sparse_16_to_63"
        else:
            base_out["target_support_status"] = "insufficient_lt16_joint"
    else:
        base_out["target_support_status"] = "no_partner_reserve_support"

    # Reserve-only 3D round-trip (uses strictly reserve coordinate maps only!)
    p_ab_res = {**proj_ab, "proj_valid_mask": mba_res}
    p_ba_res = {**proj_ba, "proj_valid_mask": domains["mab_res"]}
    d3_r, _, sup_r = _compute_roundtrip_arrays(surf_a, surf_b, p_ab_res, p_ba_res, s_ab, s_ba)
    res_sup = sup_r & res_a
    res_tar_sup = res_sup & cm
    if np.any(res_sup):
        base_out["reserved_3d_cycle_median_um"] = round(float(np.median(d3_r[res_sup])), 4)
    if np.any(res_tar_sup):
        base_out["reserved_target_3d_cycle_median_um"] = round(float(np.median(d3_r[res_tar_sup])), 4)
        base_out["reserved_target_cycle_available"] = True
    return base_out


def evaluate_repaired_strip_and_target_locality_splits(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    proj_ba: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
) -> dict[str, Any]:
    """Run BOTH repaired strip transfer and target-locality splits with verified 0-shared inputs."""
    pitch = float(surf_a.pitch_um)
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    ma = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"]) & np.isfinite(surf_a.ct_stack[:, :, 0])
    mb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"]) & np.isfinite(surf_b.ct_stack[:, :, 0])
    mba = proj_ab["proj_valid_mask"] & np.isfinite(proj_ab["ct_b_on_a"])
    mab = proj_ba["proj_valid_mask"] & np.isfinite(proj_ba["ct_b_on_a"])
    cm = np.asarray(comp_mask_a, dtype=bool) & ma
    max_lag = int(math.ceil(B2_SEARCH_RADIUS_UM / pitch))

    # --- A. Repaired 60/40 Strip Split ---
    strip_out: dict[str, Any] = {}
    moat_px = max(16, int(math.ceil(2.0 * (DOG_SIGMA_COARSE_UM / pitch))))
    us_j, vs_j = np.where(ma & mba)
    if us_j.size >= 128 and max(int(us_j.max() - us_j.min() + 1), int(vs_j.max() - vs_j.min() + 1)) >= moat_px + 80:
        span_u = int(us_j.max() - us_j.min() + 1)
        span_v = int(vs_j.max() - vs_j.min() + 1)
        axis = 0 if span_u >= span_v else 1
        span = max(span_u, span_v)
        lo_ax = int(us_j.min() if axis == 0 else vs_j.min())
        split_pos = lo_ax + int(0.60 * span)
        uu_a, vv_a = np.indices(ma.shape)
        coord_a = uu_a if axis == 0 else vv_a
        a_on_b = proj_ba["ub0_map"] if axis == 0 else proj_ba["vb0_map"]
        ok_cb = mab & np.isfinite(a_on_b)

        fit_a_i = ma & (coord_a < split_pos)
        res_a_i = ma & (coord_a >= split_pos + moat_px)
        pb_res_i = pullback_positive_bilinear_corners(proj_ab, mba & (coord_a >= split_pos + moat_px), mb.shape)
        pb_fit_i = pullback_positive_bilinear_corners(proj_ab, mba & (coord_a < split_pos), mb.shape)
        res_b_i = mb & ((ok_cb & (a_on_b >= float(split_pos + moat_px))) | pb_res_i)
        fit_b_i = mb & ((ok_cb & (a_on_b < float(split_pos))) | pb_fit_i) & (~res_b_i)

        dom_strip = _build_verified_disjoint_two_sheet_domains(
            surf_a, surf_b, proj_ab, proj_ba, fit_a_i, res_a_i, fit_b_i, res_b_i, vol_shape_zyx
        )
        strip_out["moat_px"] = moat_px
        strip_out["status"] = "evaluated"
        strip_out["audit"] = dom_strip["audit"]
        strip_out["Raw_CT+Distinct_Outside_Lobe"] = _evaluate_fit_only_then_frozen_reserve(
            surf_a, surf_b, proj_ab, proj_ba, dom_strip, cm, use_dog=False
        )
        strip_out["MaskNorm_DoG+Distinct_Outside_Lobe"] = _evaluate_fit_only_then_frozen_reserve(
            surf_a, surf_b, proj_ab, proj_ba, dom_strip, cm, use_dog=True
        )
    else:
        strip_out["status"] = "insufficient_strip_span"
        strip_out["moat_px"] = moat_px
        strip_out["audit"] = {"shared_input_voxels": 0, "shared_native_projection_b_pixels": 0, "outside_frame_points_a": 0, "outside_frame_points_b": 0}
        strip_out["Raw_CT+Distinct_Outside_Lobe"] = None
        strip_out["MaskNorm_DoG+Distinct_Outside_Lobe"] = None

    # --- B. Target-Locality Split (reserves actual target + complete partner search+filter reach) ---
    loc_out: dict[str, Any] = {}
    if np.any(cm):
        cheb_dist = ndi.distance_transform_cdt(~cm, metric="chessboard")
        for use_dog, arm_key, reach_px in (
            (False, "Raw_CT+Distinct_Outside_Lobe", max_lag + 2),
            (True, "MaskNorm_DoG+Distinct_Outside_Lobe", max_lag + int(math.ceil(1.5 * DOG_SIGMA_COARSE_UM / pitch))),
        ):
            dil = cheb_dist <= int(reach_px)
            res_a_loc = cm.copy()
            res_b_loc = mb & pullback_positive_bilinear_corners(proj_ab, mba & dil, mb.shape)
            fit_a_loc = ma & (~res_a_loc)
            fit_b_loc = mb & (~res_b_loc)
            dom_loc = _build_verified_disjoint_two_sheet_domains(
                surf_a, surf_b, proj_ab, proj_ba, fit_a_loc, res_a_loc, fit_b_loc, res_b_loc, vol_shape_zyx
            )
            ev = _evaluate_fit_only_then_frozen_reserve(surf_a, surf_b, proj_ab, proj_ba, dom_loc, cm, use_dog=use_dog)
            ev["reach_px"] = int(reach_px)
            loc_out[arm_key] = ev
    else:
        loc_out["Raw_CT+Distinct_Outside_Lobe"] = None
        loc_out["MaskNorm_DoG+Distinct_Outside_Lobe"] = None

    return {"repaired_strip_split": strip_out, "target_locality_split": loc_out}


# =============================================================================
# 3. HANDEDNESS-NORMALIZED B1 SIGNED DISTORTION, STENCIL AUDIT & CONTROLS
# =============================================================================


def evaluate_normalized_b1_signed_distortion_and_stencil(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    comp_mask_a: np.ndarray,
    *,
    near_zero_tol: float = 1e-8,
) -> dict[str, Any]:
    """Normalize `sar` by `sign(dot(n_a, cross(gu_a, gv_a)))` and audit `other` negative stencils."""
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)
    va = surf_a.valid_surface_2d & (~ga["degenerate_normal_mask"])
    vb = surf_b.valid_surface_2d & (~gb["degenerate_normal_mask"])
    cm = np.asarray(comp_mask_a, dtype=bool)
    p_proj, okp = _bilinear_interp_strict_2d(gb["mid_pos_zyx"], vb, proj_ab["ub0_map"], proj_ab["vb0_map"])
    n_proj, okn = _bilinear_interp_strict_2d(gb["unit_normal_zyx"], vb, proj_ab["ub0_map"], proj_ab["vb0_map"])
    valid = proj_ab["proj_valid_mask"] & okp & okn

    support = cm & valid
    crosses = []
    for surf_pos in (ga["mid_pos_zyx"], p_proj):
        du, oku = op10a._masked_axis_diff(surf_pos, valid, axis=0)
        dv, okv = op10a._masked_axis_diff(surf_pos, valid, axis=1)
        support &= oku & okv
        crosses.append(np.cross(du, dv))
    ca_full, cp_full = crosses
    sup_u, sup_v = np.where(support)
    if sup_u.size == 0:
        empty = {"total": 0, "negative": 0, "near_zero": 0, "positive": 0}
        return {
            "n_valid": 0,
            "original_negative": 0,
            "hand_negative": 0,
            "hand_near_zero": 0,
            "clipped": empty,
            "other": empty,
            "other_negative_stencil_audit": {
                "stencil_neighbor_clipped": 0,
                "one_sided_or_degeneracy_neighbor": 0,
                "normal_disagreement_le_0": 0,
                "normal_oblique_0_to_0p5": 0,
                "clean_central_stencil_aligned_normals_negative": 0,
            },
        }

    ca = ca_full[sup_u, sup_v]
    cp = cp_full[sup_u, sup_v]
    da = np.linalg.norm(ca, axis=-1)
    good = da > 1e-12
    gu, gv = sup_u[good], sup_v[good]
    ca, cp, da = ca[good], cp[good], da[good]
    na = ga["unit_normal_zyx"][gu, gv]
    nb = n_proj[gu, gv]
    nb_u = nb / np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-12)

    orig = np.einsum("ij,ij->i", nb_u, cp) / da
    handed = np.einsum("ij,ij->i", na, ca) / da
    h_ok = np.abs(handed) > float(near_zero_tol)
    normed = np.where(h_ok, orig * np.sign(handed), np.nan)

    tclip = _target_clip_mask_and_stats(surf_a, surf_b, cm)
    clip_mask = tclip["clip_mask"]
    flagged = clip_mask[gu, gv]

    def _tally(sel: np.ndarray) -> dict[str, int]:
        vals = normed[sel & h_ok]
        return {
            "total": int(vals.size),
            "negative": int(np.sum(vals < -near_zero_tol)),
            "near_zero": int(np.sum(np.abs(vals) <= near_zero_tol)),
            "positive": int(np.sum(vals > near_zero_tol)),
        }

    # 5-way mutually exclusive derivative-stencil audit on `other` negative cells
    cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    clip_nb = ndi.binary_dilation(clip_mask, structure=cross3)
    h_a, w_a = valid.shape
    bad_ax = np.zeros((h_a, w_a), dtype=bool)
    bad_ax[0, :] = True
    bad_ax[-1, :] = True
    bad_ax[:, 0] = True
    bad_ax[:, -1] = True
    invalid_or_degen = (~valid) | ga["degenerate_normal_mask"]
    bad_ax |= ndi.binary_dilation(invalid_or_degen, structure=cross3)

    other_neg_idx = np.where((~flagged) & h_ok & (normed < -near_zero_tol))[0]
    b_audit = {
        "stencil_neighbor_clipped": 0,
        "one_sided_or_degeneracy_neighbor": 0,
        "normal_disagreement_le_0": 0,
        "normal_oblique_0_to_0p5": 0,
        "clean_central_stencil_aligned_normals_negative": 0,
    }
    for idx in other_neg_idx.tolist():
        uu_i, vv_i = int(gu[idx]), int(gv[idx])
        ndot = float(np.dot(na[idx], nb_u[idx]))
        if bool(clip_nb[uu_i, vv_i]):
            b_audit["stencil_neighbor_clipped"] += 1
        elif bool(bad_ax[uu_i, vv_i]):
            b_audit["one_sided_or_degeneracy_neighbor"] += 1
        elif ndot <= 0.0:
            b_audit["normal_disagreement_le_0"] += 1
        elif ndot <= 0.5:
            b_audit["normal_oblique_0_to_0p5"] += 1
        else:
            b_audit["clean_central_stencil_aligned_normals_negative"] += 1

    other_t = _tally(~flagged)
    assert sum(b_audit.values()) == other_t["negative"]

    return {
        "n_valid": int(orig.size),
        "original_negative": int(np.sum(orig < 0.0)),
        "hand_negative": int(np.sum(handed < 0.0)),
        "hand_near_zero": int(np.sum(~h_ok)),
        "clipped": _tally(flagged),
        "other": other_t,
        "other_negative_stencil_audit": b_audit,
    }


def _make_curved_sheet_surface(h: int = 32, w: int = 32, *, pitch_um: float = 8.640, degenerate: bool = False) -> op10a.TrackSurface:
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    if degenerate:
        pos = np.stack([np.zeros_like(uu), uu, np.zeros_like(vv)], axis=-1)
    else:
        zz = 0.02 * ((uu - 16.0) ** 2 - (vv - 16.0) ** 2)
        pos = np.stack([zz, uu, vv], axis=-1)
    ones = np.ones((h, w, 1), dtype=bool)
    return op10a.TrackSurface(
        track_id="syn_a",
        track_order_index=0,
        pitch_um=pitch_um,
        pos_zyx=pos,
        mid_correction_vx=np.zeros((h, w), dtype=np.float64),
        ct_stack=np.full((h, w, 1), 100.0, dtype=np.float32),
        pred_stack=np.zeros((h, w, 1), dtype=np.float32),
        depth_offsets_vx=np.array([0.0], dtype=np.float64),
        mask_acquired=ones.copy(),
        mask_valid_sheet=ones.copy(),
        mask_valid_interp=ones.copy(),
        mask_tissue=ones.copy(),
    )


def _flip_axis0_preserving_physical_normal(s: op10a.TrackSurface) -> op10a.TrackSurface:
    g = op10a.compute_two_tangent_geometry(s)
    return op10a.TrackSurface(
        track_id=s.track_id,
        track_order_index=s.track_order_index,
        pitch_um=s.pitch_um,
        pos_zyx=s.pos_zyx[::-1, :, :].copy(),
        mid_correction_vx=s.mid_correction_vx[::-1, :].copy(),
        ct_stack=s.ct_stack[::-1, :, :].copy(),
        pred_stack=s.pred_stack[::-1, :, :].copy(),
        depth_offsets_vx=s.depth_offsets_vx.copy(),
        mask_acquired=s.mask_acquired[::-1, :, :].copy(),
        mask_valid_sheet=s.mask_valid_sheet[::-1, :, :].copy(),
        mask_valid_interp=s.mask_valid_interp[::-1, :, :].copy(),
        mask_tissue=s.mask_tissue[::-1, :, :].copy(),
        unit_normal_zyx=g["unit_normal_zyx"][::-1, :, :].copy(),
        tangent_u_zyx=(-g["tangent_u_zyx"][::-1, :, :]).copy(),
        tangent_v_zyx=g["tangent_v_zyx"][::-1, :, :].copy(),
        normal_valid_mask=(~g["degenerate_normal_mask"])[::-1, :].copy(),
    )


def run_b1_orientation_convention_controls() -> dict[str, Any]:
    """Verify identity maps across 4 conventions (`0` neg), mirror inversion (`100%` neg), & degen quarantine."""
    h, w = 32, 32
    s_std = _make_curved_sheet_surface(h, w)
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    cm = np.zeros((h, w), dtype=bool)
    cm[4:28, 4:28] = True
    ok = np.ones((h, w), dtype=bool)

    def _eval_pair(sa: op10a.TrackSurface, sb: op10a.TrackSurface, ub: np.ndarray, vb: np.ndarray) -> dict[str, Any]:
        proj = {"ub0_map": ub, "vb0_map": vb, "proj_valid_mask": ok}
        return evaluate_normalized_b1_signed_distortion_and_stencil(sa, sb, proj, cm)

    s_rev = reverse_track_surface_orientation(s_std, swap_uv_axes=False)
    s_swp = reverse_track_surface_orientation(s_std, swap_uv_axes=True)
    s_ax0 = _flip_axis0_preserving_physical_normal(s_std)

    id_std = _eval_pair(s_std, s_std, uu, vv)
    id_rev = _eval_pair(s_rev, s_rev, uu, vv)
    id_swp = _eval_pair(s_swp, s_swp, uu, vv)
    id_ax0 = _eval_pair(s_ax0, s_ax0, uu, vv)
    inv_std = _eval_pair(s_std, s_std, uu, (w - 1.0) - vv)
    inv_rev = _eval_pair(s_rev, s_rev, uu, (w - 1.0) - vv)

    s_deg = _make_curved_sheet_surface(h, w, degenerate=True)
    deg_res = _eval_pair(s_deg, s_deg, uu, vv)

    def _brief(d: Mapping[str, Any]) -> dict[str, int]:
        return {
            "n_valid": d["n_valid"],
            "original_negative": d["original_negative"],
            "hand_negative": d["hand_negative"],
            "hand_near_zero": d["hand_near_zero"],
            "normed_negative": d["clipped"]["negative"] + d["other"]["negative"],
            "normed_positive": d["clipped"]["positive"] + d["other"]["positive"],
        }

    return {
        "identity_standard": _brief(id_std),
        "identity_normals_reversed": _brief(id_rev),
        "identity_uv_swapped_and_reversed": _brief(id_swp),
        "identity_axis0_flipped_consistent_normal": _brief(id_ax0),
        "mirror_inverted_standard": _brief(inv_std),
        "mirror_inverted_normals_reversed": _brief(inv_rev),
        "degenerate_rank1_quarantine": _brief(deg_res),
    }


# =============================================================================
# 4. COMPANION ADDENDUM: JACOBIAN HALO AREAS & FULL 5-INVARIANT `D` SHUFFLE
# =============================================================================


def compute_halo_nominal_and_jacobian_physical_areas(
    surf_self: op10a.TrackSurface,
    s_nb_aligned: op10a.TrackSurface,
    comp_mask: np.ndarray,
    nb_region_mask: np.ndarray,
    *,
    required_stack_half_vx: int = op10a.DEFAULT_STACK_HALF_DEPTH_VX,
    label: str = "3d_euclidean_midpoint_radius_35um",
) -> dict[str, Any]:
    """Report nominal `count * pitch^2` AND integrated two-tangent Jacobian physical area."""
    gb = op10a.compute_two_tangent_geometry(s_nb_aligned)
    req_b = np.abs(s_nb_aligned.depth_offsets_vx) <= required_stack_half_vx + 1e-6
    sup_b = np.all(s_nb_aligned.valid_support_3d[:, :, req_b], axis=-1) & (~gb["degenerate_normal_mask"])
    cm = np.asarray(comp_mask, dtype=bool)
    ext_req = np.asarray(nb_region_mask, dtype=bool) & (~cm)
    ext_sup = ext_req & sup_b
    px_area_mm2 = (float(surf_self.pitch_um) / 1000.0) ** 2
    area_b = gb["area_mm2"]
    return {
        "label": label,
        "non_geodesic_fold_caveat": "3D Euclidean distance on sampled midpoints; folds can bring distant wraps nearby.",
        "requested_exterior_px": int(np.sum(ext_req)),
        "supported_exterior_px": int(np.sum(ext_sup)),
        "requested_exterior_nominal_area_mm2": round(float(np.sum(ext_req)) * px_area_mm2, 6),
        "supported_exterior_nominal_area_mm2": round(float(np.sum(ext_sup)) * px_area_mm2, 6),
        "requested_exterior_jacobian_area_mm2": round(float(np.nansum(area_b[ext_req])), 6) if np.any(ext_req) else 0.0,
        "supported_exterior_jacobian_area_mm2": round(float(np.nansum(area_b[ext_sup])), 6) if np.any(ext_sup) else 0.0,
    }


def _nomination_signature(nom: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "budget_used_sec": float(nom["budget_used_sec"]),
        "selected_face_ids": list(nom["selected_face_ids"]),
        "events": [
            {
                "member_ids": tuple(sorted(str(m) for m in e["member_ids"])),
                "visible_face_ids": tuple(str(v) for v in e["visible_face_ids"]),
                "score_source": str(e["score_source"]),
                "score": round(float(e["score"]), 8) if e["score"] is not None else None,
                "review_cost_sec": float(e["review_cost_sec"]),
            }
            for e in nom["nominated"]
        ],
    }


def verify_d_full_nomination_shuffle_invariance(
    candidates: Sequence[op10a.CandidateComponent],
    *,
    budgets: Sequence[float] = (240.0, 360.0, 480.0),
    n_perms: int = 10,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Assert membership, selected members, visible faces, tie-breaks, score source & charged time."""
    by_id = {c.component_id: c for c in candidates}
    bands = sorted({c.band_id for c in candidates})

    def _compute_full_sig(c_list: Sequence[op10a.CandidateComponent]) -> dict[str, Any]:
        evs = op10a.d1_anti_transitive_dual_face(c_list, seed_order_mode="score_independent_id")["events"]
        mem = sorted(tuple(sorted(str(m) for m in e["member_ids"])) for e in evs)
        sigs: dict[str, Any] = {"canonical_membership": mem, "per_band": {}, "pooled": {}}
        for bid in bands:
            ev_b = [e for e in evs if e["band_id"] == bid]
            sigs["per_band"][bid] = {
                f"{int(b)}s": {
                    "frozen": _nomination_signature(_nominate_on_fixed_events(ev_b, by_id, b, use_exclusive_score=False)),
                    "exclusive": _nomination_signature(_nominate_on_fixed_events(ev_b, by_id, b, use_exclusive_score=True)),
                }
                for b in budgets
            }
        sigs["pooled"] = {
            f"{int(b)}s": {
                "frozen": _nomination_signature(_nominate_on_fixed_events(evs, by_id, b, use_exclusive_score=False)),
                "exclusive": _nomination_signature(_nominate_on_fixed_events(evs, by_id, b, use_exclusive_score=True)),
            }
            for b in budgets
        }
        return sigs

    base_sig = _compute_full_sig(candidates)
    mismatches = 0
    for p in range(n_perms):
        rng = np.random.default_rng(base_seed + p)
        perm = [candidates[int(k)] for k in rng.permutation(len(candidates))]
        if _compute_full_sig(perm) != base_sig:
            mismatches += 1
    return {
        "n_permutations": int(n_perms),
        "base_seed": int(base_seed),
        "budgets_sec": [float(b) for b in budgets],
        "fields_checked": [
            "canonical_membership",
            "nominated_member_ids_order_and_tiebreaks",
            "visible_face_ids",
            "selected_face_ids",
            "score_source_and_score",
            "budget_used_sec",
        ],
        "mismatches": mismatches,
        "invariant": mismatches == 0,
    }
