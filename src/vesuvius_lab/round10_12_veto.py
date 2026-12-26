"""Round 10.12 Track 2 — Deployable Corrected Parent Arm & Single External-Flank `Q^T(Y - origin)` Veto.

Pure-Python versioned module implementing Decisions `47`, `51`, and `53` (`0.00 CU`) with ZERO
modifications to pinned `round10_1..11` modules or `vesuvius_fast.pyd`.

Components:
1. `evaluate_round10_12_corrected_parent_arm(...)`:
   - Runs pinned unmodified `native x13c` (`cand_arm.evaluate_round10_11_candidate_x13c`).
   - Estimates raw 3D noise on strictly disjoint outward `d2` (`{1.75, 2.75, 3.75} vx`)
     buffered-ring support via `meas.estimate_raw_3d_noise_stencil_aware_v1012` (zero generator
     labels; abstains `ABSTAIN_R1012_NOISE_UNIDENTIFIED` when unidentifiable — no silent fallback).
   - Runs `corrected x11g` and `corrected x13c` inside a strictly scoped `try/finally` hook replacing:
     * Stage-6 `_joint_multistation_pair_cov` -> `meas.compute_exact_smoothed_pair_cov_v1012`
       (`1e-6` PSD guard + full `chi2_w` curve logging);
     * `LIVE` Sibling 1 (`round10_10:389`) & Sibling 2 (`round10_11:312` `CVQ`) anchor noise
       floors -> exact signed demixed + bilinearly resampled `v_n_obs_centered`, `v_n_res_centered`
       via `meas.compute_exact_demixed_anchor_noise_vars_v1012`.
2. `evaluate_external_flank_25pair_veto_v1012(...)`:
   - Geometry-only disjoint physical support inventory (`0` raw voxel-ID overlap across
     `(target_A, target_B_search)`, `(flank_A, flank_B_search)`, `(flank, target)`, and
     `proposal.v_fit_ids` vs both windows) using compact `4x4` Keys cubic footprints.
   - Common physical tangent frame `Q` pullback (`Q^T (Y - origin)`) with Jacobian fold/condition
     guards and strictly compact `4x4` Keys cubic sampling (`sup.keys_cubic_sample_2d`).
   - Completely BLIND to `proposal.trans_um` / `proposal.lin_mat`: fits within-side drift
     `g_flank` on the external flank and tests held-out target cross-station matched-support
     `S_H1_pred` vs strongest-common `S_H0_common` and free-drift `S_H1_free`.
   - Strict row-by-row monotonicity: can ONLY preserve a signed decision (`SUPPORT`/`CONTRADICT`)
     of `corrected x13c` or reduce it to `ABSTAIN`.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from vesuvius_lab import round10_10_registration as r10_10
from vesuvius_lab import round10_11_candidate_arm as cand_arm
from vesuvius_lab import round10_11_registration as r10_11
from vesuvius_lab import round10_12_measurement as meas
from vesuvius_lab import round10_12_support as sup

DECISION_VERDICTS: Tuple[str, str] = ("SUPPORT", "CONTRADICT")
ABSTAIN_NOISE_UNIDENTIFIED: str = "ABSTAIN_R1012_NOISE_UNIDENTIFIED"
ABSTAIN_SUPPORT: str = "ABSTAIN_R1012_INSUFFICIENT_DISJOINT_SUPPORT"
ABSTAIN_NORMALS: str = "ABSTAIN_R1012_AMBIGUOUS_NORMALS"
ABSTAIN_CHART: str = "ABSTAIN_R1012_DEGENERATE_CHART_MAP"
ABSTAIN_VETO_COMMON: str = "ABSTAIN_R1012_VETO_COMMON_OR_WEAK_SHIFT"
ABSTAIN_VETO_DRIFT: str = "ABSTAIN_R1012_VETO_DRIFT_MISMATCH"
ABSTAIN_VETO_PEAK: str = "ABSTAIN_R1012_VETO_LOW_TARGET_PEAK"


@dataclasses.dataclass(frozen=True)
class VetoConfigV1012:
    """Frozen parameters for the single external-flank `Q^T(Y - origin)` veto."""

    station_set: str = "outward4"  # "outward4" (16 pairs) | "all5" (25 pairs)
    min_pixels: int = 100
    target_radius_um: float = 95.0
    flank_width_um: float = 220.0
    flank_height_um: float = 220.0
    flank_gaps_um: Tuple[float, ...] = (140.0, 200.0, 260.0)
    max_shift_um: float = 65.0
    min_shift_um: float = 6.0
    max_slope_um_per_vx: float = 4.5
    min_overlap_frac: float = 0.65
    min_normal_dot: float = 0.70
    max_jac_cond: float = 8.0
    # Decision thresholds (calibrated on 1069600|10696302, frozen before 303!)
    min_peak_ncc: float = 0.28
    min_margin: float = 0.20
    max_drift_err_um_per_vx: float = 0.75
    min_g0_sep_um_per_vx: float = 0.50
    max_flank_unexpl_frac: float = 0.45
    min_flank_ncc: float = 0.20


def _offsets_for_station_set(station_set: str) -> Tuple[float, ...]:
    if station_set == "outward4":
        return sup.OFFSETS_OUTWARD_VX
    if station_set == "all5":
        return sup.OFFSETS_ALL_VX
    raise ValueError(f"Unsupported station_set={station_set!r}; expected 'outward4' or 'all5'")


def _estimate_ring_noise_v1012(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    target_mask: np.ndarray,
    buffered_src_mask: np.ndarray,
    pitch_um: float,
    vol_shape: Tuple[int, int, int],
    *,
    outward_sign: float = -1.0,
) -> dict[str, Any]:
    """Estimate raw 3D noise on strictly disjoint outward `d2` buffered-ring support."""
    s_a = surface_src_d0
    sample_fn = vol_sampler["sample_fn"]
    tgt_b = np.asarray(target_mask, dtype=bool)
    ring_m = np.asarray(buffered_src_mask, dtype=bool) & np.asarray(s_a.valid_mask, dtype=bool) & (~tgt_b)
    if int(np.count_nonzero(ring_m)) < 64:
        return {"identifiable": False, "reason": meas.ABSTAIN_NOISE_INSUFFICIENT_SUPPORT}

    # Collect target raw voxel IDs across all 5 native stations to guarantee strict disjointness.
    _, tgt_ids_u, _ = sup.enumerate_station_raw_voxel_ids(
        sample_fn, "A", s_a, tgt_b, pitch_um, outward_sign, sup.OFFSETS_ALL_VX
    )
    d_offs = (1.75, 2.75, 3.75)
    s_out = [
        sample_fn("A", s_a.positions_um + (float(outward_sign) * float(pitch_um) * dd) * s_a.normals, ring_m)
        for dd in d_offs
    ]
    indep_ok = ring_m & s_out[0][1] & s_out[1][1] & s_out[2][1]
    return meas.estimate_raw_3d_noise_stencil_aware_v1012(
        s_out[0][0], s_out[1][0], s_out[2][0],
        s_out[0][2], s_out[0][3], s_out[1][2], s_out[1][3], s_out[2][2], s_out[2][3],
        indep_ok, tgt_ids_u, vol_shape,
    )


def _exact_anchor_piecewise_v1012(
    la_demix: np.ndarray,
    lb_demix: np.ndarray,
    ma_use: np.ndarray,
    mb_use: np.ndarray,
    src_surf: Any,
    dst_surf: Any,
    dst_rc_perp: Tuple[np.ndarray, np.ndarray, np.ndarray],
    n_orig: int,
    piece_fits: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    uv_origin_phys: np.ndarray,
    uv_scale_phys: float,
    *,
    c_hat: Sequence[float],
    ids_a_outer: Sequence[np.ndarray],
    wts_a_outer: Sequence[np.ndarray],
    ids_b_outer: Sequence[np.ndarray],
    wts_b_outer: Sequence[np.ndarray],
    vol_shape: Tuple[int, int, int],
    noise_model: meas.NoiseModelV1012,
    min_joint_pixels: int,
    cfg: Mapping[str, Any],
    smooth_sigma_px: float = 1.35,
) -> dict[str, Any]:
    """Exact-propagation counterpart to `LIVE` Siblings 1 (`round10_10:389`) & 2 (`round10_11:312`)."""
    union = np.zeros_like(ma_use, dtype=bool)
    maps: list[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    dets: list[float] = []
    conds: list[float] = []
    for mask_k, th_k, meta in piece_fits:
        A_F = np.asarray(meta["A_F"], dtype=np.float64)
        t_F = np.asarray(meta["t_F"], dtype=np.float64)
        det_F = float(np.linalg.det(A_F))
        if (not np.isfinite(det_F)) or det_F <= float(cfg["physical_anchor_min_det_F"]):
            return {
                "checked": False, "consistent": False, "outcome": "DEGENERATE_OR_NONINVERTIBLE_TOTAL_MAP",
                "det_F": None if not np.isfinite(det_F) else round(det_F, 6), "cond_F": None,
                "n_anchor_orig": 0, "n_original_eligible": n_orig,
            }
        cond_F = float(np.linalg.cond(A_F))
        if (not np.isfinite(cond_F)) or cond_F >= float(cfg["physical_anchor_max_cond_F"]):
            return {
                "checked": False, "consistent": False, "outcome": "DEGENERATE_OR_NONINVERTIBLE_TOTAL_MAP",
                "det_F": round(det_F, 6), "cond_F": None if not np.isfinite(cond_F) else round(cond_F, 6),
                "n_anchor_orig": 0, "n_original_eligible": n_orig,
            }
        mk = np.asarray(mask_k, dtype=bool)
        union |= mk
        maps.append((mk, np.linalg.inv(A_F), t_F))
        dets.append(det_F)
        conds.append(cond_F)

    det_rep = round(dets[0], 6) if len(dets) == 1 else round(float(min(dets)), 6)
    cond_rep = round(conds[0], 6) if len(conds) == 1 else round(float(max(conds)), 6)

    rr_p, cc_p, ok_p = dst_rc_perp
    m_base = union & np.asarray(ma_use, dtype=bool) & np.asarray(ok_p, dtype=bool)
    v_b_perp, ok_uv_g = r10_10._bilinear_map_array_at_rc_b(
        dst_surf.uv_coords_um, dst_surf.valid_mask & np.asarray(mb_use, dtype=bool), rr_p, cc_p, ok_p, m_base
    )
    lb_at_g, ok_lb_g = r10_10._bilinear_map_array_at_rc_b(lb_demix, np.asarray(mb_use, dtype=bool), rr_p, cc_p, ok_p, m_base)
    m_cand = m_base & ok_uv_g & ok_lb_g & np.isfinite(la_demix) & np.isfinite(lb_at_g)
    n_cand = int(np.count_nonzero(m_cand))
    if n_cand < int(min_joint_pixels) or (not r10_10.strict_majority_ok(n_cand, n_orig)):
        return {
            "checked": False, "consistent": False, "outcome": "UNCHECKED_INSUFFICIENT_ANCHOR_SUPPORT",
            "det_F": det_rep, "cond_F": cond_rep, "n_anchor_orig": n_cand, "n_original_eligible": n_orig,
        }

    ay, ax = np.where(m_cand)
    if len(maps) == 1:
        q_a = (v_b_perp[ay, ax] - maps[0][2][None, :]) @ maps[0][1].T
    else:
        q_a = np.full((ay.size, 2), np.nan, dtype=np.float64)
        for mk, A_inv, t_F in maps:
            sel = mk[ay, ax]
            q_a[sel] = (v_b_perp[ay[sel], ax[sel]] - t_F[None, :]) @ A_inv.T

    rr_a, cc_a = src_surf.uv_to_rc(q_a)
    la_finv_v, ok_finv = r10_10._fast_bilinear_sample_single(
        np.where(ma_use, la_demix, 0.0), np.asarray(ma_use, dtype=bool), rr_a, cc_a
    )
    m_both = np.zeros_like(m_cand, dtype=bool)
    m_both[ay[ok_finv], ax[ok_finv]] = True
    n_both = int(np.count_nonzero(m_both))
    if n_both < int(min_joint_pixels) or (not r10_10.strict_majority_ok(n_both, n_orig)):
        return {
            "checked": False, "consistent": False, "outcome": "UNCHECKED_INSUFFICIENT_ANCHOR_SUPPORT",
            "det_F": det_rep, "cond_F": cond_rep, "n_anchor_orig": n_both, "n_original_eligible": n_orig,
        }

    la_finv_2d = np.zeros_like(la_demix, dtype=np.float64)
    la_finv_2d[ay[ok_finv], ax[ok_finv]] = la_finv_v[ok_finv]
    rr_a_2d = np.zeros_like(la_demix, dtype=np.float64)
    cc_a_2d = np.zeros_like(la_demix, dtype=np.float64)
    ok_a_2d = np.zeros_like(m_both, dtype=bool)
    rr_a_2d[ay[ok_finv], ax[ok_finv]] = rr_a[ok_finv]
    cc_a_2d[ay[ok_finv], ax[ok_finv]] = cc_a[ok_finv]
    ok_a_2d[ay[ok_finv], ax[ok_finv]] = True

    sg = float(smooth_sigma_px)
    m_f = m_both.astype(np.float64)
    den = np.maximum(ndi.gaussian_filter(m_f, sigma=sg, mode="constant", cval=0.0), 1e-12)
    o_obs_g = ndi.gaussian_filter(np.where(m_both, 0.5 * (lb_at_g - la_demix), 0.0), sigma=sg, mode="constant", cval=0.0) / den
    o_prd_g = ndi.gaussian_filter(np.where(m_both, 0.5 * (la_finv_2d - la_demix), 0.0), sigma=sg, mode="constant", cval=0.0) / den
    lb_sm = ndi.gaussian_filter(np.where(m_both, lb_at_g, 0.0), sigma=sg, mode="constant", cval=0.0) / den
    la_finv_sm = ndi.gaussian_filter(np.where(m_both, la_finv_2d, 0.0), sigma=sg, mode="constant", cval=0.0) / den

    ex = meas.compute_exact_demixed_anchor_noise_vars_v1012(
        c_hat, ids_a_outer, wts_a_outer, ids_b_outer, wts_b_outer,
        ma_use, mb_use, rr_p, cc_p, ok_p, rr_a_2d, cc_a_2d, ok_a_2d,
        m_both, vol_shape, noise_model, sigma_sm=sg,
    )
    v_n_obs = max(float(ex["v_n_obs_centered"]), 1e-12)
    v_n_res = max(float(ex["v_n_res_centered"]), 1e-12)

    ov = o_obs_g[m_both]
    pv = o_prd_g[m_both]
    rv = ov - pv
    var_obs = float(np.var(ov))
    z_obs = var_obs / v_n_obs
    if z_obs <= float(cfg["physical_anchor_odd_sig_z_thr"]):
        return {
            "checked": True, "consistent": False, "outcome": "WEAK_OR_NOISE_ONLY_PHYSICAL_DIFFERENCE_IDENTITY_CLOSED",
            "det_F": det_rep, "cond_F": cond_rep, "n_anchor_orig": n_both, "n_original_eligible": n_orig,
            "z_obs_odd": round(z_obs, 4), "odd_corr": None, "unexpl_frac": None, "direct_bg_afinv_corr": None,
            "v_n_obs_exact_cen": round(v_n_obs, 8), "v_n_res_exact_cen": round(v_n_res, 8),
        }

    var_res = float(np.var(rv))
    var_sig = max(var_obs - v_n_obs, 1e-12)
    unexpl = max(0.0, var_res - v_n_res) / var_sig
    oc, pc = ov - float(np.mean(ov)), pv - float(np.mean(pv))
    p_std = float(np.std(pc))
    odd_corr = 0.0 if p_std < math.sqrt(0.15 * v_n_obs) else float(np.mean(oc * pc)) / max(float(np.std(oc)) * p_std, 1e-12)

    lb_v = lb_sm[m_both] - float(np.mean(lb_sm[m_both]))
    la_fv = la_finv_sm[m_both] - float(np.mean(la_finv_sm[m_both]))
    d_den = float(np.std(lb_v)) * float(np.std(la_fv))
    direct_corr = float(np.mean(lb_v * la_fv)) / max(d_den, 1e-12) if d_den > 1e-12 else 0.0

    consistent = bool(
        odd_corr >= float(cfg["physical_anchor_min_odd_corr"])
        and unexpl <= float(cfg["physical_anchor_max_unexpl_frac"])
        and direct_corr >= float(cfg["physical_anchor_min_direct_corr"])
    )
    return {
        "checked": True,
        "consistent": consistent,
        "outcome": "CONSISTENT_PHYSICAL_ANCHOR" if consistent else "STATIC_COMMON_OR_UNEXPLAINED_PHYSICAL_RESIDUAL",
        "det_F": det_rep,
        "cond_F": cond_rep,
        "n_anchor_orig": n_both,
        "n_original_eligible": n_orig,
        "z_obs_odd": round(z_obs, 4),
        "odd_corr": round(odd_corr, 4),
        "unexpl_frac": round(unexpl, 4),
        "direct_bg_afinv_corr": round(direct_corr, 4),
        "v_n_obs_exact_cen": round(v_n_obs, 8),
        "v_n_res_exact_cen": round(v_n_res, 8),
        "median_phys_total_shift_um": round(
            float(np.median(np.linalg.norm(q_a[ok_finv] - src_surf.uv_coords_um[ay[ok_finv], ax[ok_finv]], axis=-1))), 4
        ),
    }


def _compose_total_map_v1012(
    th_k: np.ndarray,
    uv_origin_phys: np.ndarray,
    uv_scale_phys: float,
    affine_A: np.ndarray,
    trans_um: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    uv_orig = np.asarray(uv_origin_phys, dtype=np.float64).ravel()
    s_uv = max(float(uv_scale_phys), 1e-6)
    th = np.asarray(th_k, dtype=np.float64).ravel()
    M_d = np.array([[th[2], th[3]], [th[4], th[5]]], dtype=np.float64) / s_uv
    t_d = np.array([th[0], th[1]], dtype=np.float64) - M_d @ uv_orig
    return np.asarray(affine_A, dtype=np.float64) + M_d, np.asarray(trans_um, dtype=np.float64).ravel() + t_d


def evaluate_round10_12_corrected_parent_arm(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: np.ndarray,
    dst_buffered_mask: np.ndarray,
    n_null: int = 99,
    stencil_policy: str = "x11g_decided",
    run_native: bool = True,
) -> dict[str, Any]:
    """Run paired `native x13c`, `corrected x11g`, and `corrected x13c` on one observation."""
    pitch = float(surface_src_d0.pitch_um)
    vol_shape = tuple(int(v) for v in vol_sampler["vol_shape_zyx"])
    out: dict[str, Any] = {}

    if run_native:
        out["native"] = cand_arm.evaluate_round10_11_candidate_x13c(
            vol_sampler, surface_src_d0, surface_dst_d0, target_mask, proposal,
            surrogate_seed=int(surrogate_seed),
            src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
            n_null=int(n_null), stencil_policy=stencil_policy,
        )
    else:
        out["native"] = None

    est = _estimate_ring_noise_v1012(
        vol_sampler, surface_src_d0, target_mask, src_buffered_mask, pitch, vol_shape
    )
    out["noise_estimate"] = {
        "identifiable": bool(est["identifiable"]),
        "reason": est.get("reason"),
        "kind": est["noise_model"].kind if est["identifiable"] else None,
        "bg_var_hat": round(float(est["bg_var_hat"]), 6) if est["identifiable"] else None,
    }
    if not est["identifiable"]:
        out["corrected"] = {
            "x11g_verdict": "ABSTAIN", "x11g_reason": ABSTAIN_NOISE_UNIDENTIFIED,
            "x13c_verdict": "ABSTAIN", "x13c_reason": ABSTAIN_NOISE_UNIDENTIFIED,
            "noise_abstain_reason": est.get("reason"),
        }
        return out

    nm: meas.NoiseModelV1012 = est["noise_model"]
    # Capture exact stencils & c_hat per evaluation call without `sys.settrace`.
    ctx: dict[str, Any] = {"ids_a": None, "wts_a": None, "ids_b": None, "wts_b": None, "c_hat": None, "stage6_cov": []}

    orig_joint_cov = r10_10._joint_multistation_pair_cov
    orig_combine = r10_10._combine_multi_station_footprints
    orig_anchor = r10_10.check_physical_anchor_total_map_consistency
    orig_frozen_anchor = cand_arm._FROZEN_ANCHOR
    orig_apw = cand_arm.anchor_piecewise_v1011
    orig_nuis = r10_10._estimate_defensible_3d_nuisances_v108

    def _joint_cov_hook(ids_a_l, wts_a_l, ids_b_l, wts_b_l, mask_2d, v_shape, bg_var_in, sig_sm, **kw):
        cov = meas.compute_exact_smoothed_pair_cov_v1012(
            ids_a_l, wts_a_l, ids_b_l, wts_b_l, v_shape, mask_2d, nm, sigma_sm=float(sig_sm)
        )
        ctx["stage6_cov"].append({"psd_ok": bool(cov["psd_ok"]), "min_eig_ratio": float(cov["min_eig_ratio"])})
        if not cov["psd_ok"]:
            raise r10_11.CovarianceEnvelopeNonPSDError(f"Round 10.12 PSD guard failed: {cov['min_eig_ratio']:.3e}")
        ctx["ids_a_outer"] = [np.asarray(x) for x in ids_a_l[1:]]
        ctx["wts_a_outer"] = [np.asarray(x) for x in wts_a_l[1:]]
        ctx["ids_b_outer"] = [np.asarray(x) for x in ids_b_l[1:]]
        ctx["wts_b_outer"] = [np.asarray(x) for x in wts_b_l[1:]]
        ctx["vol_shape"] = tuple(int(v) for v in v_shape)
        return cov["sig_e"], cov["sig_o"]

    def _combine_hook(cv, ids_list, wts_list, coeffs, mask_use, v_shape):
        # First call after Stage 6 is A's outer demixing (captures exact `c_hat`).
        if coeffs is not None:
            ctx["c_hat"] = [float(x) for x in np.asarray(coeffs, dtype=np.float64).ravel()]
        return orig_combine(cv, ids_list, wts_list, coeffs, mask_use, v_shape)

    def _anchor_hook(
        la_d, lb_d, ma_u, mb_u, s_src, s_dst, prop_in, dst_rc_p, orig_g, n_or, th_in, uv_o, uv_sc, bg_d,
        *, lambda_par_vx=0.0, min_joint_pixels=64, cfg=r10_10.FROZEN_ROUND10_10_CONFIG, smooth_sigma_px=1.15,
    ):
        if ctx.get("c_hat") is None or ctx.get("ids_a_outer") is None:
            return orig_anchor(
                la_d, lb_d, ma_u, mb_u, s_src, s_dst, prop_in, dst_rc_p, orig_g, n_or, th_in, uv_o, uv_sc, bg_d,
                lambda_par_vx=lambda_par_vx, min_joint_pixels=min_joint_pixels, cfg=cfg, smooth_sigma_px=smooth_sigma_px,
            )
        A_F, t_F = _compose_total_map_v1012(th_in, uv_o, float(uv_sc), prop_in.affine_A, prop_in.trans_um)
        return _exact_anchor_piecewise_v1012(
            la_d, lb_d, ma_u, mb_u, s_src, s_dst, dst_rc_p, int(n_or),
            [(np.asarray(orig_g, dtype=bool), th_in, {"A_F": A_F, "t_F": t_F})],
            uv_o, float(uv_sc),
            c_hat=ctx["c_hat"],
            ids_a_outer=ctx["ids_a_outer"], wts_a_outer=ctx["wts_a_outer"],
            ids_b_outer=ctx["ids_b_outer"], wts_b_outer=ctx["wts_b_outer"],
            vol_shape=ctx["vol_shape"], noise_model=nm,
            min_joint_pixels=int(min_joint_pixels), cfg=cfg, smooth_sigma_px=float(smooth_sigma_px),
        )

    def _apw_hook(
        la_d, lb_d, ma_u, mb_u, s_src, s_dst, prop_in, dst_rc_p, pieces, n_or, uv_o, uv_sc, bg_d,
        *, lambda_par_vx=0.0, min_joint_pixels=64, cfg=r10_10.FROZEN_ROUND10_10_CONFIG, smooth_sigma_px=1.15,
    ):
        if ctx.get("c_hat") is None or ctx.get("ids_a_outer") is None:
            return orig_apw(
                la_d, lb_d, ma_u, mb_u, s_src, s_dst, prop_in, dst_rc_p, n_or, pieces, uv_o, uv_sc, bg_d,
                lambda_par_vx=lambda_par_vx, min_joint_pixels=min_joint_pixels, cfg=cfg, smooth_sigma_px=smooth_sigma_px,
            )
        pf_comp = []
        for mk, th_k in pieces:
            A_F, t_F = _compose_total_map_v1012(th_k, uv_o, float(uv_sc), prop_in.affine_A, prop_in.trans_um)
            pf_comp.append((mk, th_k, {"A_F": A_F, "t_F": t_F}))
        return _exact_anchor_piecewise_v1012(
            la_d, lb_d, ma_u, mb_u, s_src, s_dst, dst_rc_p, int(n_or), pf_comp, uv_o, float(uv_sc),
            c_hat=ctx["c_hat"],
            ids_a_outer=ctx["ids_a_outer"], wts_a_outer=ctx["wts_a_outer"],
            ids_b_outer=ctx["ids_b_outer"], wts_b_outer=ctx["wts_b_outer"],
            vol_shape=ctx["vol_shape"], noise_model=nm,
            min_joint_pixels=int(min_joint_pixels), cfg=cfg, smooth_sigma_px=float(smooth_sigma_px),
        )

    def _nuis_hook(*args, **kwargs):
        res = orig_nuis(*args, **kwargs)
        # Feed our deployable independent-support raw noise variance into downstream SNR/ray checks.
        return {
            **res,
            "bg_var": float(nm.bg_var),
            "bg_std": float(math.sqrt(max(float(nm.bg_var), 1e-12))),
            "bg_source": "r1012_independent_support_stencil_aware",
        }

    r10_10._joint_multistation_pair_cov = _joint_cov_hook
    r10_10._combine_multi_station_footprints = _combine_hook
    r10_10.check_physical_anchor_total_map_consistency = _anchor_hook
    cand_arm._FROZEN_ANCHOR = _anchor_hook
    cand_arm.anchor_piecewise_v1011 = _apw_hook
    r10_10._estimate_defensible_3d_nuisances_v108 = _nuis_hook
    try:
        corr = cand_arm.evaluate_round10_11_candidate_x13c(
            vol_sampler, surface_src_d0, surface_dst_d0, target_mask, proposal,
            surrogate_seed=int(surrogate_seed),
            src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
            n_null=int(n_null), stencil_policy=stencil_policy,
        )
    finally:
        r10_10._joint_multistation_pair_cov = orig_joint_cov
        r10_10._combine_multi_station_footprints = orig_combine
        r10_10.check_physical_anchor_total_map_consistency = orig_anchor
        cand_arm._FROZEN_ANCHOR = orig_frozen_anchor
        cand_arm.anchor_piecewise_v1011 = orig_apw
        r10_10._estimate_defensible_3d_nuisances_v108 = orig_nuis

    corr["r1012_stage6_cov_checks"] = ctx["stage6_cov"]
    out["corrected"] = corr
    return out


# =============================================================================
# PART B: EXTERNAL-FLANK `Q^T(Y - origin)` `16/25`-PAIR MULTIPLICATIVE VETO
# =============================================================================


def _compute_common_tangent_frame_q(
    src_surf: Any,
    dst_surf: Any,
    tgt_mask: np.ndarray,
    *,
    min_normal_dot: float,
) -> dict[str, Any]:
    na = np.asarray(src_surf.normals, dtype=np.float64)[tgt_mask]
    nb = np.asarray(dst_surf.normals, dtype=np.float64)
    nb_ok = np.asarray(dst_surf.valid_mask, dtype=bool)
    if na.shape[0] == 0 or not np.any(nb_ok):
        return {"ok": False, "reason": ABSTAIN_NORMALS}
    n_a_mean = np.mean(na, axis=0)
    n_a_norm = float(np.linalg.norm(n_a_mean))
    if not np.isfinite(n_a_norm) or n_a_norm < 1e-6:
        return {"ok": False, "reason": ABSTAIN_NORMALS}
    n_patch = n_a_mean / n_a_norm
    n_b_med = np.median(nb[nb_ok], axis=0)
    n_b_norm = float(np.linalg.norm(n_b_med))
    if not np.isfinite(n_b_norm) or n_b_norm < 1e-6:
        return {"ok": False, "reason": ABSTAIN_NORMALS}
    dot_ab = float(np.dot(n_patch, n_b_med / n_b_norm))
    if abs(dot_ab) < float(min_normal_dot):
        return {"ok": False, "reason": ABSTAIN_NORMALS}

    # Build orthonormal tangent frame `Q = [e1, e2]` aligned with source tangent u/v.
    tu_m = np.median(np.asarray(src_surf.tangents_u, dtype=np.float64)[tgt_mask], axis=0)
    e1 = tu_m - float(np.dot(tu_m, n_patch)) * n_patch
    e1_n = float(np.linalg.norm(e1))
    if e1_n < 1e-6:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n_patch[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e1 = ref - float(np.dot(ref, n_patch)) * n_patch
        e1_n = float(np.linalg.norm(e1))
    e1 /= e1_n
    e2 = np.cross(n_patch, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)
    origin = np.mean(np.asarray(src_surf.positions_um, dtype=np.float64)[tgt_mask], axis=0)
    Q = np.column_stack([e1, e2])  # (3, 2)
    return {"ok": True, "origin": origin, "n_patch": n_patch, "Q": Q, "dot_ab": dot_ab}


def _check_chart_jacobian_ok(
    p_2d: np.ndarray,
    mask: np.ndarray,
    max_cond: float,
) -> Tuple[bool, float]:
    """Check finite-difference Jacobian `dp/d(col, row)` has positive determinant & bounded cond."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    keep = (ys > 0) & (ys < h - 1) & (xs > 0) & (xs < w - 1)
    if not np.any(keep):
        return True, 1.0
    yk, xk = ys[keep], xs[keep]
    # Subsample up to 128 interior points for deterministic fast check.
    step = max(1, yk.size // 128)
    yk, xk = yk[::step], xk[::step]
    dp_dx = 0.5 * (p_2d[yk, xk + 1] - p_2d[yk, xk - 1])
    dp_dy = 0.5 * (p_2d[yk + 1, xk] - p_2d[yk - 1, xk])
    valid_fd = np.all(np.isfinite(dp_dx), axis=-1) & np.all(np.isfinite(dp_dy), axis=-1)
    if not np.any(valid_fd):
        return True, 1.0
    dp_dx, dp_dy = dp_dx[valid_fd], dp_dy[valid_fd]
    # J = [dp/dx, dp/dy]
    dets = dp_dx[:, 0] * dp_dy[:, 1] - dp_dx[:, 1] * dp_dy[:, 0]
    if float(np.min(dets)) <= 0.0:
        return False, float("inf")
    tr = np.sum(dp_dx ** 2, axis=-1) + np.sum(dp_dy ** 2, axis=-1)
    disc = np.sqrt(np.maximum(tr * tr - 4.0 * dets * dets, 0.0))
    lam1 = 0.5 * (tr + disc)
    lam2 = np.maximum(0.5 * (tr - disc), 1e-12)
    max_c = float(np.max(np.sqrt(lam1 / lam2)))
    return bool(max_c <= float(max_cond)), max_c


def _pullback_station_to_common_grid(
    vals_2d: np.ndarray,
    valid_2d: np.ndarray,
    p_2d: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Invert `p_2d(r, c) = (grid_x, grid_y)` via damped Newton & sample with compact 4x4 Keys cubic."""
    h, w = vals_2d.shape
    gh, gw = grid_x.shape
    px = p_2d[..., 0]
    py = p_2d[..., 1]

    # Initial guess from valid interior center via linear fit `p ≈ p0 + J * [c - c0, r - r0]`
    vy, vx = np.nonzero(valid_2d & np.isfinite(px) & np.isfinite(py))
    if vy.size < 16:
        return np.full((gh, gw), np.nan, dtype=np.float64), np.zeros((gh, gw), dtype=bool)
    step = max(1, vy.size // 400)
    ys_s, xs_s = vy[::step].astype(np.float64), vx[::step].astype(np.float64)
    A = np.column_stack([xs_s, ys_s, np.ones_like(xs_s)])
    bx = px[vy[::step], vx[::step]]
    by = py[vy[::step], vx[::step]]
    cx, _, _, _ = np.linalg.lstsq(A, bx, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, by, rcond=None)
    M = np.array([[cx[0], cx[1]], [cy[0], cy[1]]], dtype=np.float64)
    t = np.array([cx[2], cy[2]], dtype=np.float64)
    if abs(float(np.linalg.det(M))) < 1e-8:
        return np.full((gh, gw), np.nan, dtype=np.float64), np.zeros((gh, gw), dtype=bool)
    Minv = np.linalg.inv(M)

    gx_f = grid_x.ravel()
    gy_f = grid_y.ravel()
    dx_f = gx_f - t[0]
    dy_f = gy_f - t[1]
    cc = Minv[0, 0] * dx_f + Minv[0, 1] * dy_f
    rr = Minv[1, 0] * dx_f + Minv[1, 1] * dy_f

    # 3 damped Newton refinements using bilinear lookup of `p_2d` and local FD Jacobian.
    for _ in range(3):
        inb = (rr >= 1.0) & (rr <= h - 2.0) & (cc >= 1.0) & (cc <= w - 2.0)
        if not np.any(inb):
            break
        ri, ci = rr[inb], cc[inb]
        r0 = np.floor(ri).astype(np.int64)
        c0 = np.floor(ci).astype(np.int64)
        fr, fc = ri - r0, ci - c0
        w00 = (1.0 - fr) * (1.0 - fc)
        w01 = (1.0 - fr) * fc
        w10 = fr * (1.0 - fc)
        w11 = fr * fc
        p_x_cur = w00 * px[r0, c0] + w01 * px[r0, c0 + 1] + w10 * px[r0 + 1, c0] + w11 * px[r0 + 1, c0 + 1]
        p_y_cur = w00 * py[r0, c0] + w01 * py[r0, c0 + 1] + w10 * py[r0 + 1, c0] + w11 * py[r0 + 1, c0 + 1]
        dp_dc_x = (1.0 - fr) * (px[r0, c0 + 1] - px[r0, c0]) + fr * (px[r0 + 1, c0 + 1] - px[r0 + 1, c0])
        dp_dc_y = (1.0 - fr) * (py[r0, c0 + 1] - py[r0, c0]) + fr * (py[r0 + 1, c0 + 1] - py[r0 + 1, c0])
        dp_dr_x = (1.0 - fc) * (px[r0 + 1, c0] - px[r0, c0]) + fc * (px[r0 + 1, c0 + 1] - px[r0, c0 + 1])
        dp_dr_y = (1.0 - fc) * (py[r0 + 1, c0] - py[r0, c0]) + fc * (py[r0 + 1, c0 + 1] - py[r0, c0 + 1])
        det = dp_dc_x * dp_dr_y - dp_dc_y * dp_dr_x
        ex = gx_f[inb] - p_x_cur
        ey = gy_f[inb] - p_y_cur
        good = np.isfinite(det) & (np.abs(det) > 1e-6) & np.isfinite(ex) & np.isfinite(ey)
        if not np.any(good):
            break
        dc_s = np.clip((dp_dr_y[good] * ex[good] - dp_dr_x[good] * ey[good]) / det[good], -2.0, 2.0)
        dr_s = np.clip((-dp_dc_y[good] * ex[good] + dp_dc_x[good] * ey[good]) / det[good], -2.0, 2.0)
        idx_all = np.flatnonzero(inb)[good]
        cc[idx_all] += dc_s
        rr[idx_all] += dr_s

    rr_2d = rr.reshape(gh, gw)
    cc_2d = cc.reshape(gh, gw)
    return sup.keys_cubic_sample_2d(vals_2d, rr_2d, cc_2d, valid_mask=valid_2d)


def _masked_ncc_fft_surface(
    a_img: np.ndarray,
    a_mask: np.ndarray,
    b_img: np.ndarray,
    b_mask: np.ndarray,
    max_lag_px: int,
    min_ov_px: int,
) -> np.ndarray:
    """Compute exact zero-mean masked NCC at shifts `(dy, dx)` in `[-max_lag_px, +max_lag_px]^2`.

    Convention: `ncc[dy + L, dx + L]` correlates `a_img[y, x]` with `b_img[y + dy, x + dx]`,
    i.e., peak at `(dy, dx)` means features in `B` are shifted by `+(dx, dy)` relative to `A`.
    """
    L = int(max_lag_px)
    h, w = a_img.shape
    fh = int(1 << (h + 2 * L - 1).bit_length())
    fw = int(1 << (w + 2 * L - 1).bit_length())

    ma = np.asarray(a_mask, dtype=np.float64)
    mb = np.asarray(b_mask, dtype=np.float64)
    xa = np.where(a_mask & np.isfinite(a_img), a_img, 0.0)
    xb = np.where(b_mask & np.isfinite(b_img), b_img, 0.0)

    fa = np.fft.rfft2(xa, s=(fh, fw))
    fa2 = np.fft.rfft2(xa * xa, s=(fh, fw))
    fma = np.fft.rfft2(ma, s=(fh, fw))
    fb = np.fft.rfft2(xb, s=(fh, fw))
    fb2 = np.fft.rfft2(xb * xb, s=(fh, fw))
    fmb = np.fft.rfft2(mb, s=(fh, fw))

    # corr(dy, dx) = sum A[y, x] B[y + dy, x + dx] = irfft2(conj(fa) * fb)
    ca = np.conj(fa)
    cma = np.conj(fma)
    cnt = np.fft.irfft2(cma * fmb, s=(fh, fw))
    sab = np.fft.irfft2(ca * fb, s=(fh, fw))
    sa = np.fft.irfft2(ca * fmb, s=(fh, fw))
    sb = np.fft.irfft2(cma * fb, s=(fh, fw))
    sa2 = np.fft.irfft2(np.conj(fa2) * fmb, s=(fh, fw))
    sb2 = np.fft.irfft2(cma * fb2, s=(fh, fw))

    # Extract shifts `dy in [-L..L], dx in [-L..L]` via wrap indices.
    iy = np.arange(-L, L + 1) % fh
    ix = np.arange(-L, L + 1) % fw
    grid = np.ix_(iy, ix)
    cnt_s = cnt[grid]
    out = np.full((2 * L + 1, 2 * L + 1), np.nan, dtype=np.float64)
    ok = cnt_s >= float(min_ov_px)
    if not np.any(ok):
        return out
    c_o = cnt_s[ok]
    num = sab[grid][ok] - (sa[grid][ok] * sb[grid][ok]) / c_o
    va = np.maximum(sa2[grid][ok] - (sa[grid][ok] ** 2) / c_o, 0.0)
    vb = np.maximum(sb2[grid][ok] - (sb[grid][ok] ** 2) / c_o, 0.0)
    den = np.sqrt(va * vb)
    vals = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    out[ok] = np.clip(vals, -1.0, 1.0)
    return out


def _keys_sample_ncc(
    ncc: np.ndarray,
    lag_px_x: np.ndarray,
    lag_px_y: np.ndarray,
    max_lag_px: int,
) -> np.ndarray:
    """C1-smooth compact 4x4 Keys cubic sampling of the discrete FFT NCC surface.

    Eliminates the integer-knot snapping of bilinear interpolation on concave sub-pixel peaks.
    """
    L = int(max_lag_px)
    fx = np.asarray(lag_px_x, dtype=np.float64) + L
    fy = np.asarray(lag_px_y, dtype=np.float64) + L
    ok = np.isfinite(ncc)
    vals, vm = sup.keys_cubic_sample_2d(np.where(ok, ncc, 0.0), fy, fx, valid_mask=ok)
    return np.where(vm, np.clip(vals, -1.0, 1.0), np.nan)


def _score_ncc_surface_bank(
    nccs: Sequence[np.ndarray],
    dzs: Sequence[float],
    deltas_x_um: np.ndarray,
    deltas_y_um: np.ndarray,
    gx_um_per_vx: np.ndarray,
    gy_um_per_vx: np.ndarray,
    pitch_um: float,
    max_lag_px: int,
) -> np.ndarray:
    """Mean Keys-cubic NCC across `(nccs, dzs)` evaluated at `(delta + g * dz) / pitch_um`."""
    acc = np.zeros(np.broadcast(deltas_x_um, gx_um_per_vx).shape, dtype=np.float64)
    cnt = np.zeros_like(acc, dtype=np.float64)
    inv_p = 1.0 / float(pitch_um)
    for ncc, dz in zip(nccs, dzs):
        lx = (deltas_x_um + gx_um_per_vx * float(dz)) * inv_p
        ly = (deltas_y_um + gy_um_per_vx * float(dz)) * inv_p
        vals = _keys_sample_ncc(ncc, lx, ly, max_lag_px)
        ok = np.isfinite(vals)
        acc = np.where(ok, acc + np.where(ok, vals, 0.0), acc)
        cnt = np.where(ok, cnt + 1.0, cnt)
    return np.where(cnt >= max(1.0, 0.5 * len(nccs)), acc / np.maximum(cnt, 1.0), np.nan)


def _fit_flank_within_side_drift(
    a_imgs: Sequence[np.ndarray],
    a_masks: Sequence[np.ndarray],
    b_imgs: Sequence[np.ndarray],
    b_masks: Sequence[np.ndarray],
    zeta_a: Sequence[float],
    zeta_b: Sequence[float],
    pitch_um: float,
    max_slope: float,
    min_ov_frac: float,
) -> dict[str, Any]:
    """Fit sub-pixel within-side drift `g_flank` (µm/vx) on the disjoint external flank.

    Uses 1st-order optical flow `I_j(q) - I_i(q) ≈ -dz * (g . grad I_mean)` (zero integer-grid
    snapping!) plus exact variance-explained & residual diagnostics distinguishing single-slope
    tilted true shifts (`C19`) from mixed static+oblique common fields (`C14`).
    """
    p = float(pitch_um)
    side_slopes: list[np.ndarray] = []
    g_rows: list[np.ndarray] = []
    b_rows: list[np.ndarray] = []
    n_pairs = 0
    for imgs, msks, zetas in ((a_imgs, a_masks, zeta_a), (b_imgs, b_masks, zeta_b)):
        sr, sb = [], []
        for i in range(len(imgs)):
            for j in range(i + 1, len(imgs)):
                dz = float(zetas[j] - zetas[i])
                if abs(dz) < 0.25:
                    continue
                m = ndi.binary_erosion(msks[i] & msks[j] & np.isfinite(imgs[i]) & np.isfinite(imgs[j]), iterations=2)
                if int(np.count_nonzero(m)) < 40:
                    continue
                im = 0.5 * (np.where(m, imgs[i], 0.0) + np.where(m, imgs[j], 0.0))
                di = imgs[j] - imgs[i]
                gy, gx = np.gradient(im, p, p)
                G = np.column_stack([-dz * gx[m], -dz * gy[m]])
                sr.append(G)
                sb.append(di[m])
                g_rows.append(G)
                b_rows.append(di[m])
                n_pairs += 1
        if sr:
            gs, _, _, _ = np.linalg.lstsq(np.vstack(sr), np.concatenate(sb), rcond=None)
            side_slopes.append(gs)

    if not g_rows:
        return {"ok": False, "g_x": 0.0, "g_y": 0.0, "ncc": float("nan"), "n_pairs": 0, "flank_r2": 0.0, "flank_res_var": 0.0}

    G_all = np.vstack(g_rows)
    b_all = np.concatenate(b_rows)
    g_hat, _, _, _ = np.linalg.lstsq(G_all, b_all, rcond=None)
    gn = float(np.linalg.norm(g_hat))
    if gn > float(max_slope):
        g_hat = g_hat * (float(max_slope) / gn)
    # Also compute exact 2-step nonlinear residual using compact Keys shift on the longest pair.
    pred = G_all @ g_hat
    tot_var = float(np.var(b_all))
    res_var = float(np.var(b_all - pred))
    r2 = max(0.0, 1.0 - res_var / max(tot_var, 1e-12)) if tot_var > 1e-12 else 0.0
    ab_disagree = float(np.linalg.norm(side_slopes[0] - side_slopes[1])) if len(side_slopes) == 2 else 0.0
    # Compute smooth Keys-cubic pooled NCC at `g_hat` for telemetry.
    max_lag_px = max(3, int(math.ceil((float(max_slope) * 4.0 + 4.0) / p)))
    nccs, dzs = [], []
    for imgs, msks, zetas in ((a_imgs, a_masks, zeta_a), (b_imgs, b_masks, zeta_b)):
        for i in range(len(imgs)):
            for j in range(i + 1, len(imgs)):
                ov = int(np.count_nonzero(msks[i] & msks[j]))
                if ov < 40:
                    continue
                nc = _masked_ncc_fft_surface(imgs[i], msks[i], imgs[j], msks[j], max_lag_px=max_lag_px, min_ov_px=max(30, int(min_ov_frac * ov)))
                if np.any(np.isfinite(nc)):
                    nccs.append(nc)
                    dzs.append(float(zetas[j] - zetas[i]))
    ncc_at_g = float(_score_ncc_surface_bank(nccs, dzs, np.zeros(1), np.zeros(1), np.array([g_hat[0]]), np.array([g_hat[1]]), p, max_lag_px)[0]) if nccs else float("nan")
    return {
        "ok": True,
        "g_x": float(g_hat[0]),
        "g_y": float(g_hat[1]),
        "ncc": ncc_at_g,
        "n_pairs": n_pairs,
        "flank_r2": round(r2, 5),
        "flank_tot_var": round(tot_var, 5),
        "flank_res_var": round(res_var, 5),
        "flank_ab_disagree": round(ab_disagree, 5),
    }


def evaluate_external_flank_25pair_veto_v1012(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    cfg: VetoConfigV1012 = VetoConfigV1012(),
    outward_sign_a: float = -1.0,
    outward_sign_b: float = +1.0,
) -> dict[str, Any]:
    """Single external-flank `Q^T(Y - origin)` cross-station veto (blind to `proposal` shift!)."""
    s_a, s_b = surface_src_d0, surface_dst_d0
    pitch = float(s_a.pitch_um)
    sample_fn = vol_sampler["sample_fn"]
    offsets = _offsets_for_station_set(cfg.station_set)
    fit_ids = np.asarray(proposal.v_fit_ids, dtype=np.int64) if getattr(proposal, "v_fit_ids", None) is not None else np.empty(0, dtype=np.int64)
    fit_ids = np.unique(fit_ids[fit_ids >= 0]) if fit_ids.size > 0 else np.empty(0, dtype=np.int64)

    tgt_base = np.asarray(target_mask, dtype=bool) & np.asarray(s_a.valid_mask, dtype=bool)
    if int(np.count_nonzero(tgt_base)) < int(cfg.min_pixels):
        return {"veto_pass": False, "abstain_reason": ABSTAIN_SUPPORT, "detail": "tgt_base_lt_min"}

    # Step 1: Geometry-only disjoint physical support inventory (`0` raw voxel-ID overlap!).
    dst_tgt_fp = sup.enumerate_compact_footprint_mask_2d(
        s_a.uv_coords_um, tgt_base, s_b.uv_coords_um, s_b.valid_mask.shape,
        search_vx=int(math.ceil(cfg.max_shift_um / pitch)) + 1,
        kernel_radius_px=sup.KEYS_SUPPORT_RADIUS,
        use_iir_padded_margin=False,
    ) & np.asarray(s_b.valid_mask, dtype=bool)
    tgt_ids_a, tgt_a_u, _ = sup.enumerate_station_raw_voxel_ids(sample_fn, "A", s_a, tgt_base, pitch, outward_sign_a, offsets)
    _, tgt_b_u, _ = sup.enumerate_station_raw_voxel_ids(sample_fn, "B", s_b, dst_tgt_fp, pitch, outward_sign_b, offsets)
    forbid_tgt_a = np.union1d(tgt_b_u, fit_ids)
    tgt_clean = sup.exclude_pixels_sharing_ids(tgt_base, tgt_ids_a, forbid_tgt_a)
    if int(np.count_nonzero(tgt_clean)) < int(cfg.min_pixels):
        return {"veto_pass": False, "abstain_reason": ABSTAIN_SUPPORT, "detail": "tgt_clean_lt_min"}
    _, tgt_clean_a_u, _ = sup.enumerate_station_raw_voxel_ids(sample_fn, "A", s_a, tgt_clean, pitch, outward_sign_a, offsets)
    tgt_union_u = np.union1d(tgt_clean_a_u, tgt_b_u)

    # Search left and right external flanks at increasing gap steps; keep all valid strictly disjoint flanks.
    valid_flanks: list[dict[str, Any]] = []
    for side_lbl, m_key in (("left", "flank_L"), ("right", "flank_R")):
        for gap_um in cfg.flank_gaps_um:
            masks_uv = sup.build_disk_and_flank_masks_v2(
                s_a.uv_coords_um,
                target_radius_um=cfg.target_radius_um,
                flank_width_um=cfg.flank_width_um,
                flank_height_um=cfg.flank_height_um,
                gap_um=gap_um,
            )
            fl_raw = masks_uv[m_key] & np.asarray(s_a.valid_mask, dtype=bool)
            if int(np.count_nonzero(fl_raw)) < int(cfg.min_pixels):
                continue
            dst_fl_fp = sup.enumerate_compact_footprint_mask_2d(
                s_a.uv_coords_um, fl_raw, s_b.uv_coords_um, s_b.valid_mask.shape,
                search_vx=int(math.ceil(30.0 / pitch)) + 2,
                kernel_radius_px=sup.KEYS_SUPPORT_RADIUS,
                use_iir_padded_margin=False,
            ) & np.asarray(s_b.valid_mask, dtype=bool)
            fl_ids_a, _, _ = sup.enumerate_station_raw_voxel_ids(sample_fn, "A", s_a, fl_raw, pitch, outward_sign_a, offsets)
            fl_ids_b, fl_b_u, _ = sup.enumerate_station_raw_voxel_ids(sample_fn, "B", s_b, dst_fl_fp, pitch, outward_sign_b, offsets)
            forbid_fl_a = np.union1d(np.union1d(fl_b_u, tgt_union_u), fit_ids)
            fl_clean_a = sup.exclude_pixels_sharing_ids(fl_raw, fl_ids_a, forbid_fl_a)
            forbid_fl_b = np.union1d(tgt_union_u, fit_ids)
            fl_clean_b = sup.exclude_pixels_sharing_ids(dst_fl_fp, fl_ids_b, forbid_fl_b)
            if int(np.count_nonzero(fl_clean_a)) < int(cfg.min_pixels) or int(np.count_nonzero(fl_clean_b)) < int(cfg.min_pixels):
                continue
            _, fl_a_u, _ = sup.enumerate_station_raw_voxel_ids(sample_fn, "A", s_a, fl_clean_a, pitch, outward_sign_a, offsets)
            _, fl_b_clean_u, _ = sup.enumerate_station_raw_voxel_ids(sample_fn, "B", s_b, fl_clean_b, pitch, outward_sign_b, offsets)
            ov_ft = int(np.intersect1d(np.union1d(fl_a_u, fl_b_clean_u), tgt_union_u, assume_unique=True).size)
            ov_ab = int(np.intersect1d(fl_a_u, fl_b_clean_u, assume_unique=True).size)
            if ov_ft == 0 and ov_ab == 0:
                valid_flanks.append({
                    "side": side_lbl, "gap_um": float(gap_um),
                    "mask_a": fl_clean_a, "mask_b": fl_clean_b,
                    "raw_ov_flank_target": ov_ft, "raw_ov_flank_ab": ov_ab,
                })
                break
    if not valid_flanks:
        return {"veto_pass": False, "abstain_reason": ABSTAIN_SUPPORT, "detail": "no_disjoint_external_flank"}

    # Step 2: Common physical tangent frame `Q` & Jacobian check.
    frame = _compute_common_tangent_frame_q(s_a, s_b, tgt_clean, min_normal_dot=cfg.min_normal_dot)
    if not frame["ok"]:
        return {"veto_pass": False, "abstain_reason": frame["reason"]}
    origin, n_patch, Q = frame["origin"], frame["n_patch"], frame["Q"]

    # Map station 3D coordinates to `Q^T(Y - origin)` and normal coord `zeta` (vx) on cropped chart boxes.
    def _sample_and_project_window(
        mask_a: np.ndarray,
        mask_b: np.ndarray,
        pad_um: float,
    ) -> dict[str, Any]:
        # Crop A & B windows tightly around valid pixels (+ compact halo for Keys 4x4).
        halo = 6
        ya, xa = np.nonzero(mask_a)
        ha, wa = mask_a.shape
        ra0, ra1 = max(0, int(ya.min()) - halo), min(ha, int(ya.max()) + halo + 1)
        ca0, ca1 = max(0, int(xa.min()) - halo), min(wa, int(xa.max()) + halo + 1)
        yb, xb = np.nonzero(mask_b)
        hb, wb = mask_b.shape
        rb0, rb1 = max(0, int(yb.min()) - halo), min(hb, int(yb.max()) + halo + 1)
        cb0, cb1 = max(0, int(xb.min()) - halo), min(wb, int(xb.max()) + halo + 1)

        pos_a0 = s_a.positions_um[ra0:ra1, ca0:ca1]
        nrm_a0 = s_a.normals[ra0:ra1, ca0:ca1]
        val_a0 = s_a.valid_mask[ra0:ra1, ca0:ca1]
        pos_b0 = s_b.positions_um[rb0:rb1, cb0:cb1]
        nrm_b0 = s_b.normals[rb0:rb1, cb0:cb1]
        val_b0 = s_b.valid_mask[rb0:rb1, cb0:cb1]

        # Common physical tangent grid covering `mask_a` in `Q^T(Y - origin)` at `pitch` spacing.
        pa_ref = (pos_a0 - origin[None, None, :]) @ Q
        ma_sub = mask_a[ra0:ra1, ca0:ca1]
        pa_m = pa_ref[ma_sub]
        gx0 = float(pa_m[:, 0].min()) - pad_um
        gx1 = float(pa_m[:, 0].max()) + pad_um
        gy0 = float(pa_m[:, 1].min()) - pad_um
        gy1 = float(pa_m[:, 1].max()) + pad_um
        gx_1d = np.arange(gx0, gx1 + 0.5 * pitch, pitch)
        gy_1d = np.arange(gy0, gy1 + 0.5 * pitch, pitch)
        grid_x, grid_y = np.meshgrid(gx_1d, gy_1d)

        a_imgs, a_msks, z_a = [], [], []
        b_imgs, b_msks, z_b = [], [], []
        for d in offsets:
            ya_pt = pos_a0 + (float(outward_sign_a) * pitch * float(d)) * nrm_a0
            pa_d = (ya_pt - origin[None, None, :]) @ Q
            ok_j, _ = _check_chart_jacobian_ok(pa_d, ma_sub, cfg.max_jac_cond)
            if not ok_j:
                return {"ok": False, "reason": ABSTAIN_CHART}
            z_d = float(np.median(((ya_pt - origin[None, None, :]) @ n_patch)[ma_sub])) / pitch
            vals_a, oka, _, _ = sample_fn("A", ya_pt, val_a0)
            ia, oma = _pullback_station_to_common_grid(vals_a, oka, pa_d, grid_x, grid_y)
            a_imgs.append(ia); a_msks.append(oma); z_a.append(z_d)

            yb_pt = pos_b0 + (float(outward_sign_b) * pitch * float(d)) * nrm_b0
            pb_d = (yb_pt - origin[None, None, :]) @ Q
            mb_sub = mask_b[rb0:rb1, cb0:cb1]
            ok_jb, _ = _check_chart_jacobian_ok(pb_d, mb_sub, cfg.max_jac_cond)
            if not ok_jb:
                return {"ok": False, "reason": ABSTAIN_CHART}
            zb_d = float(np.median(((yb_pt - origin[None, None, :]) @ n_patch)[mb_sub])) / pitch
            vals_b, okb, _, _ = sample_fn("B", yb_pt, val_b0)
            ib, omb = _pullback_station_to_common_grid(vals_b, okb, pb_d, grid_x, grid_y)
            b_imgs.append(ib); b_msks.append(omb); z_b.append(zb_d)

        # Restrict A's mask strictly to the clean disjoint mask projected onto the common grid!
        tgt_on_grid, _ = _pullback_station_to_common_grid(ma_sub.astype(np.float64), val_a0, pa_ref, grid_x, grid_y)
        keep_a_g = np.isfinite(tgt_on_grid) & (tgt_on_grid >= 0.5)
        a_msks = [m & keep_a_g for m in a_msks]
        return {"ok": True, "a_imgs": a_imgs, "a_msks": a_msks, "z_a": z_a, "b_imgs": b_imgs, "b_msks": b_msks, "z_b": z_b}

    # Step 3: Fit within-side drift `g_flank` on the strictly disjoint primary external flank.
    fl0 = valid_flanks[0]
    fl_win = _sample_and_project_window(fl0["mask_a"], fl0["mask_b"], pad_um=0.0)
    if not fl_win["ok"]:
        return {"veto_pass": False, "abstain_reason": fl_win["reason"], "detail": "flank_chart_fail"}
    fl_fit = _fit_flank_within_side_drift(
        fl_win["a_imgs"], fl_win["a_msks"], fl_win["b_imgs"], fl_win["b_msks"],
        fl_win["z_a"], fl_win["z_b"], pitch, cfg.max_slope_um_per_vx, cfg.min_overlap_frac,
    )
    if not fl_fit["ok"]:
        return {"veto_pass": False, "abstain_reason": ABSTAIN_SUPPORT, "detail": "flank_drift_fit_failed"}

    # Diagnostic check on second independent flank if available!
    fl2_diag = None
    if len(valid_flanks) >= 2:
        fl1 = valid_flanks[1]
        fl1_win = _sample_and_project_window(fl1["mask_a"], fl1["mask_b"], pad_um=0.0)
        if fl1_win["ok"]:
            fl2_fit = _fit_flank_within_side_drift(
                fl1_win["a_imgs"], fl1_win["a_msks"], fl1_win["b_imgs"], fl1_win["b_msks"],
                fl1_win["z_a"], fl1_win["z_b"], pitch, cfg.max_slope_um_per_vx, cfg.min_overlap_frac,
            )
            fl2_diag = {
                "ok": bool(fl2_fit["ok"]),
                "drift_agree_um_per_vx": round(float(math.hypot(fl2_fit["g_x"] - fl_fit["g_x"], fl2_fit["g_y"] - fl_fit["g_y"])), 4) if fl2_fit["ok"] else None,
            }

    # Step 4: Evaluate held-out target cross-station matched-support NCC surface (`16` or `25` pairs!).
    tgt_win = _sample_and_project_window(tgt_clean, dst_tgt_fp, pad_um=0.0)
    if not tgt_win["ok"]:
        return {"veto_pass": False, "abstain_reason": tgt_win["reason"], "detail": "target_chart_fail"}

    max_dz = max(abs(float(zb - za)) for za in tgt_win["z_a"] for zb in tgt_win["z_b"])
    max_lag_um = float(cfg.max_shift_um) + float(cfg.max_slope_um_per_vx) * max_dz + 2.0
    max_lag_px = int(math.ceil(max_lag_um / pitch))

    cross_nccs: list[np.ndarray] = []
    cross_dzs: list[float] = []
    for i in range(len(offsets)):
        for j in range(len(offsets)):
            ov = int(np.count_nonzero(tgt_win["a_msks"][i]))
            if ov < 40:
                continue
            ncc = _masked_ncc_fft_surface(
                tgt_win["a_imgs"][i], tgt_win["a_msks"][i],
                tgt_win["b_imgs"][j], tgt_win["b_msks"][j],
                max_lag_px=max_lag_px, min_ov_px=max(30, int(cfg.min_overlap_frac * ov)),
            )
            if np.any(np.isfinite(ncc)):
                cross_nccs.append(ncc)
                cross_dzs.append(float(tgt_win["z_b"][j] - tgt_win["z_a"][i]))
    if len(cross_nccs) < max(4, (len(offsets) * len(offsets)) // 2):
        return {"veto_pass": False, "abstain_reason": ABSTAIN_SUPPORT, "detail": "too_few_cross_pairs"}

    # (a0) Common-through-zero evaluated AT the independently flank-predicted drift `g_flank`.
    gfx, gfy = float(fl_fit["g_x"]), float(fl_fit["g_y"])
    s_h0_at_gf = float(_score_ncc_surface_bank(
        cross_nccs, cross_dzs, np.zeros(1), np.zeros(1), np.array([gfx]), np.array([gfy]), pitch, max_lag_px
    )[0])
    if not np.isfinite(s_h0_at_gf):
        s_h0_at_gf = 0.0

    # (a1) Strongest unconstrained common-through-zero explanation `S_H0_free` (`delta_0 = 0, |g_0| <= max_slope`)
    cg = np.arange(-float(cfg.max_slope_um_per_vx), float(cfg.max_slope_um_per_vx) + 1e-6, 0.25)
    g0x, g0y = np.meshgrid(cg, cg)
    r0_ok = np.hypot(g0x, g0y) <= float(cfg.max_slope_um_per_vx) + 1e-6
    h0_sc = _score_ncc_surface_bank(cross_nccs, cross_dzs, np.zeros_like(g0x), np.zeros_like(g0x), g0x, g0y, pitch, max_lag_px)
    h0_sc = np.where(r0_ok & np.isfinite(h0_sc), h0_sc, -np.inf)
    h0_bi = np.unravel_index(int(np.argmax(h0_sc)), h0_sc.shape)
    s_h0_common = float(h0_sc[h0_bi]) if np.isfinite(h0_sc[h0_bi]) else 0.0
    g0_hat = (float(g0x[h0_bi]), float(g0y[h0_bi]))
    g0_sep = float(math.hypot(g0_hat[0] - gfx, g0_hat[1] - gfy))

    # (b) Flank-predicted nonzero-intercept physical shift `S_H1_pred` (`|delta_0| >= min_shift_um`)
    d_step = max(2.0, 0.25 * pitch)
    dg = np.arange(-float(cfg.max_shift_um), float(cfg.max_shift_um) + 1e-6, d_step)
    dx_g, dy_g = np.meshgrid(dg, dg)
    d_rad = np.hypot(dx_g, dy_g)
    d_ok = (d_rad >= float(cfg.min_shift_um)) & (d_rad <= float(cfg.max_shift_um) + 1e-6)
    h1p_sc = _score_ncc_surface_bank(cross_nccs, cross_dzs, dx_g, dy_g, np.full_like(dx_g, gfx), np.full_like(dx_g, gfy), pitch, max_lag_px)
    h1p_sc = np.where(d_ok & np.isfinite(h1p_sc), h1p_sc, -np.inf)
    if not np.any(np.isfinite(h1p_sc)):
        return {"veto_pass": False, "abstain_reason": ABSTAIN_SUPPORT, "detail": "h1_pred_empty"}
    h1p_bi = np.unravel_index(int(np.argmax(h1p_sc)), h1p_sc.shape)
    s_h1_pred = float(h1p_sc[h1p_bi])
    d0_hat = (float(dx_g[h1p_bi]), float(dy_g[h1p_bi]))

    # (c) Free-drift target refinement around `(d0_hat, g_flank)` to compute `drift_err`.
    fg = np.arange(-1.5, 1.5001, 0.25)
    fgx, fgy = np.meshgrid(gfx + fg, gfy + fg)
    f_ok = np.hypot(fgx, fgy) <= float(cfg.max_slope_um_per_vx) + 1e-6
    h1f_sc = _score_ncc_surface_bank(
        cross_nccs, cross_dzs,
        np.full_like(fgx, d0_hat[0]), np.full_like(fgx, d0_hat[1]),
        fgx, fgy, pitch, max_lag_px,
    )
    h1f_sc = np.where(f_ok & np.isfinite(h1f_sc), h1f_sc, -np.inf)
    h1f_bi = np.unravel_index(int(np.argmax(h1f_sc)), h1f_sc.shape)
    s_h1_free = float(h1f_sc[h1f_bi]) if np.isfinite(h1f_sc[h1f_bi]) else s_h1_pred
    g1_hat = (float(fgx[h1f_bi]), float(fgy[h1f_bi]))
    drift_err = float(math.hypot(g1_hat[0] - gfx, g1_hat[1] - gfy))
    # Margin at the independently flank-predicted drift `g_flank`!
    margin_gf = float(s_h1_pred - s_h0_at_gf)
    margin_free = float(s_h1_pred - s_h0_common)
    # Free-drift gain: on oblique C14 with mixed static+drifting, g1_hat pulls away from g_flank!
    h1_gain = float(s_h1_free - s_h1_pred)

    if s_h1_pred < float(cfg.min_peak_ncc):
        pass_ok, ab_rsn = False, ABSTAIN_VETO_PEAK
    elif margin_gf < float(cfg.min_margin):
        pass_ok, ab_rsn = False, ABSTAIN_VETO_COMMON
    elif (margin_free < 0.0) and (g0_sep < float(cfg.min_g0_sep_um_per_vx)):
        pass_ok, ab_rsn = False, ABSTAIN_VETO_COMMON
    elif drift_err > float(cfg.max_drift_err_um_per_vx):
        pass_ok, ab_rsn = False, ABSTAIN_VETO_DRIFT
    else:
        pass_ok, ab_rsn = True, None

    return {
        "veto_pass": bool(pass_ok),
        "abstain_reason": ab_rsn,
        "station_set": cfg.station_set,
        "n_cross_pairs": len(cross_nccs),
        "n_flank_pairs": int(fl_fit["n_pairs"]),
        "n_valid_flanks": len(valid_flanks),
        "raw_ov_flank_target": int(fl0["raw_ov_flank_target"]),
        "raw_ov_flank_ab": int(fl0["raw_ov_flank_ab"]),
        "tgt_clean_px": int(np.count_nonzero(tgt_clean)),
        "flank_a_clean_px": int(np.count_nonzero(fl0["mask_a"])),
        "flank_b_clean_px": int(np.count_nonzero(fl0["mask_b"])),
        "s_h1_pred": round(s_h1_pred, 5),
        "s_h0_at_gflank": round(s_h0_at_gf, 5),
        "s_h0_common": round(s_h0_common, 5),
        "s_h1_free": round(s_h1_free, 5),
        "margin": round(margin_gf, 5),
        "margin_free": round(margin_free, 5),
        "h1_gain": round(h1_gain, 5),
        "g0_sep_um_per_vx": round(g0_sep, 5),
        "drift_err_um_per_vx": round(drift_err, 5),
        "flank_ncc": round(float(fl_fit["ncc"]), 5),
        "flank_r2": float(fl_fit.get("flank_r2", 0.0)),
        "flank_tot_var": float(fl_fit.get("flank_tot_var", 0.0)),
        "flank_res_var": float(fl_fit.get("flank_res_var", 0.0)),
        "flank_ab_disagree": float(fl_fit.get("flank_ab_disagree", 0.0)),
        "g_flank_um_per_vx": [round(gfx, 4), round(gfy, 4)],
        "g0_hat_um_per_vx": [round(g0_hat[0], 4), round(g0_hat[1], 4)],
        "g1_hat_um_per_vx": [round(g1_hat[0], 4), round(g1_hat[1], 4)],
        "delta0_hat_um": [round(d0_hat[0], 3), round(d0_hat[1], 3)],
        "second_flank_diag": fl2_diag,
    }


def apply_monotonic_veto(
    parent_verdict: str,
    parent_reason: str,
    veto_res: Mapping[str, Any],
) -> Tuple[str, str]:
    """Strict monotonicity contract (Decision 47): preserve signed decision or reduce to `ABSTAIN`."""
    pv = str(parent_verdict)
    if pv not in DECISION_VERDICTS:
        return pv, str(parent_reason)
    if bool(veto_res.get("veto_pass")):
        return pv, str(parent_reason)
    return "ABSTAIN", str(veto_res.get("abstain_reason") or ABSTAIN_VETO_COMMON)
