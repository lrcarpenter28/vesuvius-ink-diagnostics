"""Round 10.11 — Committed Candidate Arm `x13c` (`NX` + `CVQ` + Linear-Bound + `1.00`-vx Gate + Chart-Lag Guard).

Promotes the verified Round 10.11 candidate pipeline from development shadows into committed `src/`
with zero imports from `reports/` and zero modifications to historical `round10_5`..`round10_10`
modules (preserving 100% of `reports/round10_10_registration/manifest.json` `source_sha256` digests):

  1. Lattice-invariant consistent noise estimator `NX` (`repaired_nuisance_estimator` +
     sample-unit Station-1 ray-filter floor), plus `FROZEN`, `N1`, and `N1N2` modes;
  2. Input-conditioned whitening-free PSD covariance envelope (`round10_11_registration`);
  3. Four-fold leave-one-quadrant-out physical anchor (`CVQ`, `guard_halfwidth_pitches = 1.25`)
     and linear-bound abstention (`lin_frob >= 0.28 - 1e-9`);
  4. `1.00`-voxel physical inverse-map total-displacement contact gate
     (`median ||F^{-1}(G(u)) - u||_2 < 1.00 * pitch_um`) and uncertified veto relabel
     (`VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED`);
  5. Chart-coordinate outer-station lag-ratio guard `x13c` (`ChartFrame`, `RigidPeakUV`,
     both `drop1` & `drop2` ratios formed and `<= 0.25`), plus the pre-registered
     `x13c_oneratio` shadow column (`>= 1` formed ratio, all formed `<= 0.25`, Open Decision 26)
     and decoupled outer-station-pair line helper `compute_station_pair_line_shadow` (Open Decision 25);
  6. Optional descriptive baseline `exp1010` (`FROZEN` noise estimator WITH `v1011` PSD fallback,
     Open Decision 28).
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize as opt

from vesuvius_lab import round10_6_registration as r10_6
from vesuvius_lab import round10_8_registration as r10_8
from vesuvius_lab import round10_10_registration as r10_10
from vesuvius_lab import round10_11_registration as r10_11
from vesuvius_lab.round10_5_registration import load_coscientist_verifier_readonly

# Canonical Round 10.11 candidate arm constants (frozen from Notes 008–011)
DECISION_VERDICTS: Tuple[str, str] = ("SUPPORT", "CONTRADICT")
NOISE_MODES: Tuple[str, ...] = ("FROZEN", "N1", "N1N2", "NX")
GATE_VOXELS_V1011: float = 1.00
CVQ_GUARD_HALFWIDTH_PITCHES: float = 1.25
LINEAR_BOUND_FROBENIUS: float = 0.28
LINEAR_BOUND_TOL: float = 1e-9
LINEAR_BOUND_NEAR_FRAC: float = 0.90

DROPS_V1011: Tuple[int, int] = (1, 2)
N_NULL_REDUCED_V1011: int = 2
PF_MIN_V1011: float = 0.05
X13C_SEARCH_VX: int = 6
X13C_MARGIN_VX: int = 10
X13C_MIN_PIXELS: int = 100
X13C_MIN_LAG_UM: float = 0.5
X13C_REGULAR_TOL_UM: float = 1e-6
X13C_SNAP_TOL_SAMPLES: float = 1e-9
X13C_RATIO_LIMIT: float = 0.25

REASON_GATE_V1011 = "ABSTAIN_TOTAL_DISPLACEMENT_BELOW_ONE_VOXEL_CONTACT_GUARD"
REASON_VETO_V1011 = "VETO_OUTWARD_PROPOSAL_MISMATCH_UNCERTIFIED"
REASON_LIN_BOUND_V1011 = "ABSTAIN_FIT_ENDED_ON_LINEAR_BOUND"
REASON_CVQ_UNAVAILABLE_V1011 = "ABSTAIN_PHYSICAL_ANCHOR_CROSSFIT_UNAVAILABLE"
REASON_CVQ_FAILED_V1011 = "ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED"
REASON_LAGC_INCONSISTENT_V1011 = "ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG"
REASON_LAGC_UNAVAILABLE_V1011 = "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE"
REASON_SPAN_INCONSISTENT_V1011 = "ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_DISPLACEMENT"
REASON_SPAN_UNAVAILABLE_V1011 = "ABSTAIN_OUTER_STATION_SPAN_CHECK_UNAVAILABLE"

_RHO_GRID = np.round(np.arange(0.0, 0.95 + 1e-9, 0.025), 6)
_NOISE_IDENTITY_TOL = 1e-9
_MAX_PX_STENCIL_CURVES = 400
_MAX_PX_STATION_FACTOR = 2000

_FROZEN_CFG = r10_10.FROZEN_ROUND10_10_CONFIG
_FROZEN_NUIS = r10_10._estimate_defensible_3d_nuisances_v108
_FROZEN_RAYFILT = r10_10._ray_filt_with_telemetry
_FROZEN_INNER = r10_10._evaluate_m3_profile_inner_on_demixed
_FROZEN_ANCHOR = r10_10.check_physical_anchor_total_map_consistency


# =============================================================================
# 1. LATTICE-INVARIANT CONSISTENT NOISE ESTIMATOR (`NX`)
# =============================================================================


def _voxel_coords(ids: np.ndarray, vol_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    _nz, ny, nx = (int(v) for v in vol_shape)
    idx = np.where(ids >= 0, ids, 0).astype(np.int64)
    return idx // (ny * nx), (idx // nx) % ny, idx % nx


def _poly(d2: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.bincount(d2.ravel(), weights=w.ravel(), minlength=int(d2.max()) + 1)


def _eval_poly(coef: np.ndarray, rho: Any) -> np.ndarray:
    m = np.arange(coef.size, dtype=np.float64)
    return np.array([float(np.sum(coef * np.power(float(r), m))) for r in np.atleast_1d(rho)], dtype=np.float64)


def _subsample_rc(ys: np.ndarray, xs: np.ndarray, n_max: int) -> Tuple[np.ndarray, np.ndarray]:
    if ys.size > n_max:
        step = max(1, ys.size // n_max)
        return ys[::step], xs[::step]
    return ys, xs


def _gather_stencils(
    ids_list: Sequence[np.ndarray],
    coef_list: Sequence[np.ndarray],
    ys: np.ndarray,
    xs: np.ndarray,
    vol_shape: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = np.concatenate([i[ys, xs] for i in ids_list], axis=-1)
    c = np.concatenate([w[ys, xs] for w in coef_list], axis=-1).astype(np.float64)
    c = np.where(ids >= 0, c, 0.0)
    z, y, x = _voxel_coords(ids, vol_shape)
    return c, z, y, x


def compute_stencil_noise_curves(
    ids_list: Sequence[np.ndarray],
    coef_list: Sequence[np.ndarray],
    ok: np.ndarray,
    vol_shape: Tuple[int, int, int],
    max_px: int = _MAX_PX_STENCIL_CURVES,
) -> Optional[dict[str, Any]]:
    """Exact second-order statistics of `sum_k coef_k x(voxel_k)` under `rho^(d^2)` on `_RHO_GRID`."""
    m_l1 = ok[:, :-1] & ok[:, 1:]
    ys, xs = np.where(m_l1)
    if ys.size < 32:
        return None
    ys, xs = _subsample_rc(ys, xs, max_px)
    cp, zp, yp, xp = _gather_stencils(ids_list, coef_list, ys, xs, vol_shape)
    cq, zq, yq, xq = _gather_stencils(ids_list, coef_list, ys, xs + 1, vol_shape)

    def _dz2(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
        return (za[:, :, None] - zb[:, None, :]) ** 2

    def _dl2(ya: np.ndarray, xa: np.ndarray, yb: np.ndarray, xb: np.ndarray) -> np.ndarray:
        return (ya[:, :, None] - yb[:, None, :]) ** 2 + (xa[:, :, None] - xb[:, None, :]) ** 2

    w_pq = cp[:, :, None] * cq[:, None, :]
    w_pp = cp[:, :, None] * cp[:, None, :]
    w_qq = cq[:, :, None] * cq[:, None, :]
    dz_pp = _dz2(zp, zp)
    dl_pp = _dl2(yp, xp, yp, xp)
    s_pq = _eval_poly(_poly(_dz2(zp, zq) + _dl2(yp, xp, yq, xq), w_pq), _RHO_GRID)
    s_pp = _eval_poly(_poly(dz_pp + dl_pp, w_pp), _RHO_GRID)
    s_qq = _eval_poly(_poly(_dz2(zq, zq) + _dl2(yq, xq, yq, xq), w_qq), _RHO_GRID)
    s_pp_col = _eval_poly(_poly(dz_pp, w_pp), _RHO_GRID)
    g = s_pq / np.sqrt(np.maximum(s_pp * s_qq, 1e-300))
    lat = s_pp / np.maximum(s_pp_col, 1e-300)
    return {"g_grid": g, "L_grid": lat, "S_grid": s_pp / float(ys.size), "n_px": int(ys.size)}


def invert_lateral_correlation(r_meas: float, g_grid: np.ndarray, tol: float = _NOISE_IDENTITY_TOL) -> float:
    """Invert stencil-implied lateral lag-1 correlation to voxel-level `rho_hat`."""
    if float(np.max(np.abs(g_grid - _RHO_GRID))) < tol:
        return float(r_meas)
    g_mono = np.maximum.accumulate(g_grid)
    if r_meas <= g_mono[0]:
        return 0.0
    return float(np.interp(r_meas, g_mono, _RHO_GRID))


def compute_station_variance_factors(
    ids: np.ndarray,
    wts: np.ndarray,
    mask: np.ndarray,
    vol_shape: Tuple[int, int, int],
    rho: float,
    max_px: int = _MAX_PX_STATION_FACTOR,
) -> Tuple[float, float]:
    """Return `(lateral_factor, full_sample_factor)` of a station's trilinear stencil under `rho^(d^2)`."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 1.0, 1.0
    ys, xs = _subsample_rc(ys, xs, max_px)
    c, z, y, x = _gather_stencils([ids], [wts], ys, xs, vol_shape)
    dz2 = (z[:, :, None] - z[:, None, :]) ** 2
    dl2 = (y[:, :, None] - y[:, None, :]) ** 2 + (x[:, :, None] - x[:, None, :]) ** 2
    ww = c[:, :, None] * c[:, None, :]
    num = float(_eval_poly(_poly(dz2 + dl2, ww), rho)[0])
    den = float(_eval_poly(_poly(dz2, ww), rho)[0])
    lat = num / den if den > 1e-300 else 1.0
    lat = 1.0 if abs(lat - 1.0) < _NOISE_IDENTITY_TOL else float(lat)
    return lat, float(num / float(ys.size))


def _committed_atten(r: float) -> float:
    return max(1.0 - (4.0 / 3.0) * r + (1.0 / 3.0) * (r ** 4), 0.08)


# =============================================================================
# 2. LEAVE-ONE-QUADRANT-OUT PHYSICAL ANCHOR (`CVQ`) & LINEAR-BOUND CHECK
# =============================================================================


def anchor_piecewise_v1011(
    la_demix: np.ndarray,
    lb_demix: np.ndarray,
    ma_use: np.ndarray,
    mb_use: np.ndarray,
    src_surf: Any,
    dst_surf: Any,
    proposal: Any,
    dst_rc_perp: Tuple[np.ndarray, np.ndarray, np.ndarray],
    pieces: Sequence[Tuple[np.ndarray, np.ndarray]],
    n_original_eligible: int,
    uv_origin_phys: np.ndarray,
    uv_scale_phys: float,
    bg_var_demix: float,
    *,
    lambda_par_vx: float = 0.0,
    smooth_sigma_px: float = 1.15,
    min_joint_pixels: int = 64,
    cfg: Mapping[str, Any] = _FROZEN_CFG,
) -> dict[str, Any]:
    """Committed physical-anchor arithmetic evaluated piecewise over disjoint `(mask, theta_phys)` sets."""
    n_orig = int(n_original_eligible)
    uv_orig = np.asarray(uv_origin_phys, dtype=np.float64).ravel()
    s_uv = max(float(uv_scale_phys), 1e-6)
    A_P = np.asarray(proposal.affine_A, dtype=np.float64)
    t_P = np.asarray(proposal.trans_um, dtype=np.float64).ravel()

    maps: list[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    dets: list[float] = []
    conds: list[float] = []
    union = np.zeros(np.asarray(ma_use).shape, dtype=bool)
    for mask_k, th_k in pieces:
        th = np.asarray(th_k, dtype=np.float64).ravel()
        M_d = np.array([[th[2], th[3]], [th[4], th[5]]], dtype=np.float64) / s_uv
        t_d = np.array([th[0], th[1]], dtype=np.float64) - M_d @ uv_orig
        A_F = A_P + M_d
        t_F = t_P + t_d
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
        assert not np.any(union & mk), "piecewise anchor masks must be disjoint"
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
        assert np.all(np.isfinite(q_a))

    rr_a, cc_a = src_surf.uv_to_rc(q_a)
    la_finv_v, ok_finv = r10_10._fast_bilinear_sample_single(np.where(ma_use, la_demix, 0.0), np.asarray(ma_use, dtype=bool), rr_a, cc_a)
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

    sg = float(smooth_sigma_px)
    m_f = m_both.astype(np.float64)
    den = np.maximum(ndi.gaussian_filter(m_f, sigma=sg, mode="constant", cval=0.0), 1e-12)
    o_obs_g = ndi.gaussian_filter(np.where(m_both, 0.5 * (lb_at_g - la_demix), 0.0), sigma=sg, mode="constant", cval=0.0) / den
    o_prd_g = ndi.gaussian_filter(np.where(m_both, 0.5 * (la_finv_2d - la_demix), 0.0), sigma=sg, mode="constant", cval=0.0) / den
    lb_sm = ndi.gaussian_filter(np.where(m_both, lb_at_g, 0.0), sigma=sg, mode="constant", cval=0.0) / den
    la_finv_sm = ndi.gaussian_filter(np.where(m_both, la_finv_2d, 0.0), sigma=sg, mode="constant", cval=0.0) / den

    imp = np.zeros((15, 15), dtype=np.float64)
    imp[7, 7] = 1.0
    g_imp = ndi.gaussian_filter(imp, sigma=sg)
    num_g2 = ndi.correlate(m_f, g_imp * g_imp, mode="constant", cval=0.0)
    kern_e = float(np.mean(num_g2[m_both] / (den[m_both] ** 2)))
    if float(lambda_par_vx) > 0.25:
        lam = float(lambda_par_vx)
        kern_e = min(1.0, kern_e * max(1.0, (2.0 * math.pi * lam * lam) / (1.0 + (lam / sg) ** 2)))
    v_n_obs = max(0.5 * float(bg_var_demix) * kern_e, 1e-12)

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
        }

    var_res = float(np.var(rv))
    var_sig = max(var_obs - v_n_obs, 1e-12)
    unexpl = max(0.0, var_res - v_n_obs) / var_sig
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
        "median_phys_total_shift_um": round(
            float(np.median(np.linalg.norm(q_a[ok_finv] - src_surf.uv_coords_um[ay[ok_finv], ax[ok_finv]], axis=-1))), 4
        ),
    }


def _lin_frob(theta: np.ndarray, uv_scale: float) -> float:
    return float(np.linalg.norm(np.asarray(theta, dtype=np.float64).ravel()[2:] / max(float(uv_scale), 1e-6)))


def _disp_vec(theta: np.ndarray, un: np.ndarray) -> np.ndarray:
    th = np.asarray(theta, dtype=np.float64).ravel()
    return np.stack([th[0] + th[2] * un[:, 0] + th[3] * un[:, 1], th[1] + th[4] * un[:, 0] + th[5] * un[:, 1]], axis=1)


def _compute_cvq_and_linear_bound(rec: Mapping[str, Any], cap: Mapping[str, Any]) -> dict[str, Any]:
    v0 = str(rec["verdict"])
    out: dict[str, Any] = {
        "exp1010_verdict": v0,
        "exp1010_reason": str(rec["reason"]),
        "anchor_stage_reached": bool("anchor_args" in cap),
        "verdict": v0,
        "reason": str(rec["reason"]),
        "decision_removed": False,
        "fold_fit_exceptions": [],
    }
    if "anchor_args" not in cap:
        assert v0 == "ABSTAIN"
        return out

    cv, s_src, s_dst, ma_use, mb_use, target_mask, proposal, frozen_lm, direct_src = cap["inner_args"]
    seed = int(cap["inner_kwargs"]["surrogate_seed"])
    fit = cap["inner_out"]["fit"]
    (la, lb, ma_a, mb_a, s_src_a, s_dst_a, prop_a, dst_rc_perp, orig_geom, n_orig, th_full, uv_o, uv_s, bgv) = cap["anchor_args"]
    akw = dict(cap["anchor_kwargs"])
    frozen_anchor = cap["anchor_out"]
    uv_o = np.asarray(uv_o, dtype=np.float64).ravel()
    uv_s = float(uv_s)
    orig_mask = np.asarray(frozen_lm["orig_eligible_mask_2d"], dtype=bool)
    orig_geom = np.asarray(orig_geom, dtype=bool)

    same = anchor_piecewise_v1011(
        la, lb, ma_a, mb_a, s_src_a, s_dst_a, prop_a, dst_rc_perp, [(orig_geom, th_full)], int(n_orig), uv_o, uv_s, bgv, **akw
    )
    assert same == frozen_anchor, f"Piecewise anchor parity mismatch: {same} vs {frozen_anchor}"

    lf = _lin_frob(th_full, uv_s)
    lf_fit = float(fit["win"]["aff"]["lin_frob"])
    assert abs(lf - lf_fit) < 1e-9
    out["lin_frob"] = round(lf, 6)
    out["linear_bound_active"] = bool(lf >= LINEAR_BOUND_FROBENIUS - LINEAR_BOUND_TOL)
    out["linear_bound_near"] = bool(lf >= LINEAR_BOUND_NEAR_FRAC * LINEAR_BOUND_FROBENIUS)

    uv = np.asarray(s_src.uv_coords_um, dtype=np.float64)
    pitch = float(s_src.sample_pitch_um)
    g = CVQ_GUARD_HALFWIDTH_PITCHES * pitch
    un_orig = (uv[orig_mask] - uv_o) / max(uv_s, 1e-6)
    du, dv = uv[..., 0] - uv_o[0], uv[..., 1] - uv_o[1]

    exc_log: list[dict[str, Any]] = []
    q_recs: list[dict[str, Any]] = []
    q_pieces: list[Tuple[np.ndarray, np.ndarray]] = []
    q_union = np.zeros(orig_mask.shape, dtype=bool)
    for qi, (su, sv) in enumerate(((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))):
        test = (su * du >= g) & (sv * dv >= g)
        train = (su * du <= -g) | (sv * dv <= -g)
        assert not np.any(test & train)
        lm_q = dict(frozen_lm)
        lm_q["orig_eligible_mask_2d"] = orig_mask & train
        lm_q["n_original_eligible"] = int(np.count_nonzero(orig_mask & train))
        where = "loqo_heldout_" + ("+" if su > 0 else "-") + ("+" if sv > 0 else "-")
        try:
            fit_q = r10_8._compute_common_coord_dual_channel_fit_and_ci_v108(
                cv, s_src, s_dst, np.asarray(target_mask, dtype=bool) & train, proposal, ma_use, mb_use, lm_q,
                ci_seed=seed + 1000003 * (5 + qi), direct_sign_src=direct_src, n_boot=0,
            )
        except Exception as exc:  # noqa: BLE001
            exc_log.append({"where": where, "type": type(exc).__name__, "message": str(exc)[:240]})
            fit_q = {"valid": False, "reason": f"FOLD_FIT_EXCEPTION_{type(exc).__name__}"}

        qr: dict[str, Any] = {
            "heldout_quadrant": ("+" if su > 0 else "-") + ("+" if sv > 0 else "-"),
            "n_train_original": lm_q["n_original_eligible"],
            "n_test_original": int(np.count_nonzero(orig_mask & test)),
            "fit_valid": bool(fit_q.get("valid", False)),
            "fit_reason": None if fit_q.get("valid", False) else str(fit_q.get("reason")),
        }
        if fit_q.get("valid", False):
            th_q = np.asarray(fit_q["theta_phys"], dtype=np.float64).copy()
            qr["n_train_fitted"] = int(fit_q["n_final_fitted"])
            qr["winning_channel"] = str(fit_q["winning_channel"])
            qr["lin_frob"] = round(_lin_frob(th_q, uv_s), 6)
            qr["error_estimate_um"] = round(float(fit_q["error_estimate_um"]), 4)
            qr["vs_full_map_disagreement_median_um"] = round(
                float(np.median(np.linalg.norm(_disp_vec(th_q, un_orig) - _disp_vec(th_full, un_orig), axis=1))), 4
            )
            q_pieces.append((orig_geom & test, th_q))
        q_union |= test
        q_recs.append(qr)

    n_heldout_orig = int(np.count_nonzero(orig_mask & q_union))
    loqo: dict[str, Any] = {"folds": q_recs, "n_fits_valid": len(q_pieces), "n_heldout_original": n_heldout_orig}
    if len(q_pieces) == 4:
        pooled_q = anchor_piecewise_v1011(
            la, lb, ma_a, mb_a, s_src_a, s_dst_a, prop_a, dst_rc_perp, q_pieces, n_heldout_orig, uv_o, uv_s, bgv, **akw
        )
        loqo["pooled_heldout_anchor"] = pooled_q
        cvq = bool(pooled_q.get("checked", False) and pooled_q.get("consistent", False))
    else:
        loqo["pooled_heldout_anchor"] = None
        cvq = False

    out["fold_fit_exceptions"] = exc_log
    out["loqo"] = loqo
    out["crossfit_available"] = bool(len(q_pieces) == 4)
    out["rule_CVQ_pass"] = cvq

    if v0 in DECISION_VERDICTS:
        if out["linear_bound_active"]:
            out["verdict"], out["reason"], out["decision_removed"] = "ABSTAIN", REASON_LIN_BOUND_V1011, True
        elif not out["crossfit_available"]:
            has_psd_exc = any(e.get("type") == "CovarianceEnvelopeNonPSDError" for e in exc_log)
            out["verdict"] = "ABSTAIN"
            out["reason"] = r10_11.REASON_COVARIANCE_ENVELOPE_NON_PSD if has_psd_exc else REASON_CVQ_UNAVAILABLE_V1011
            out["decision_removed"] = True
        elif not out["rule_CVQ_pass"]:
            out["verdict"], out["reason"], out["decision_removed"] = "ABSTAIN", REASON_CVQ_FAILED_V1011, True
    return out


# =============================================================================
# 3. DISPLACEMENT STATISTICS, SPAN PREDICTION & CHART-COORDINATE LAG TEST (`x13c`)
# =============================================================================


def compute_displacement_stats_v1011(cap: Mapping[str, Any]) -> dict[str, Any]:
    """Compute `inv` (`F^{-1}(G(u)) - u`), `fwd` (`F(u) - u`), and `rel` (`F(u) - G(u)`) on anchor landmarks."""
    if "anchor_args" not in cap:
        return {"available": False, "why": "anchor stage not reached"}
    (la, lb, ma_a, mb_a, s_src, s_dst, prop, dst_rc_perp, orig_geom, _n_orig, th_full, uv_o, uv_s, _bgv) = cap["anchor_args"]
    th = np.asarray(th_full, dtype=np.float64).ravel()
    uv_orig = np.asarray(uv_o, dtype=np.float64).ravel()
    s_uv = max(float(uv_s), 1e-6)
    M_d = np.array([[th[2], th[3]], [th[4], th[5]]], dtype=np.float64) / s_uv
    t_d = np.array([th[0], th[1]], dtype=np.float64) - M_d @ uv_orig
    A_F = np.asarray(prop.affine_A, dtype=np.float64) + M_d
    t_F = np.asarray(prop.trans_um, dtype=np.float64).ravel() + t_d
    det_F = float(np.linalg.det(A_F))
    if (not np.isfinite(det_F)) or det_F <= float(_FROZEN_CFG["physical_anchor_min_det_F"]):
        return {"available": False, "why": "degenerate total map"}

    ma_b, mb_b = np.asarray(ma_a, dtype=bool), np.asarray(mb_a, dtype=bool)
    rr_p, cc_p, ok_p = dst_rc_perp
    m_base = np.asarray(orig_geom, dtype=bool) & ma_b & np.asarray(ok_p, dtype=bool)
    v_b_perp, ok_uv_g = r10_10._bilinear_map_array_at_rc_b(s_dst.uv_coords_um, s_dst.valid_mask & mb_b, rr_p, cc_p, ok_p, m_base)
    lb_at_g, ok_lb_g = r10_10._bilinear_map_array_at_rc_b(lb, mb_b, rr_p, cc_p, ok_p, m_base)
    m_cand = m_base & ok_uv_g & ok_lb_g & np.isfinite(la) & np.isfinite(lb_at_g)
    if not np.any(m_cand):
        return {"available": False, "why": "no anchor landmarks"}
    ay, ax = np.where(m_cand)
    q_a = (v_b_perp[ay, ax] - t_F[None, :]) @ np.linalg.inv(A_F).T
    rr_a, cc_a = s_src.uv_to_rc(q_a)
    _, ok_finv = r10_10._fast_bilinear_sample_single(np.where(ma_b, la, 0.0), ma_b, rr_a, cc_a)
    if not np.any(ok_finv):
        return {"available": False, "why": "no anchor landmarks after the inverse map"}

    u = np.asarray(s_src.uv_coords_um, dtype=np.float64)[ay[ok_finv], ax[ok_finv]]
    g = v_b_perp[ay[ok_finv], ax[ok_finv]]
    inv = q_a[ok_finv] - u
    fwd = u @ A_F.T + t_F[None, :] - u
    rel = u @ A_F.T + t_F[None, :] - g
    out: dict[str, Any] = {"available": True, "n_landmarks": int(u.shape[0]), "det_F": round(det_F, 6)}
    for name, v in (("inv", inv), ("fwd", fwd), ("rel", rel)):
        out[f"{name}_med_norm_um"] = float(np.median(np.linalg.norm(v, axis=1)))
        mv = np.median(v, axis=0)
        out[f"{name}_med_u_um"], out[f"{name}_med_v_um"] = float(mv[0]), float(mv[1])
    rep = (cap.get("anchor_out") or {}).get("median_phys_total_shift_um")
    if rep is not None:
        assert abs(float(rep) - out["inv_med_norm_um"]) <= 6e-5, (rep, out["inv_med_norm_um"])
    return out


def compute_fit_forward_stat_v1011(cap: Mapping[str, Any], src_uv: np.ndarray) -> Optional[float]:
    """`median ||F(u) - u||_2` over the fit's retained landmarks (descriptive comparator beside `d_gate_um`)."""
    if "inner_out" not in cap or "anchor_args" not in cap:
        return None
    fit = cap["inner_out"]["fit"]
    if not fit.get("valid", False):
        return None
    lm = cap["inner_args"][7]
    prop = cap["inner_args"][6]
    fm = np.asarray(fit["fitted_orig_mask_2d"], dtype=bool)
    if not np.any(fm):
        return None
    uv = np.asarray(src_uv, dtype=np.float64)[fm]
    th = np.asarray(fit["theta_phys"], dtype=np.float64).ravel()
    un = (uv - np.asarray(lm["uv_origin_phys"], dtype=np.float64).ravel()) / max(float(lm["uv_scale_phys"]), 1e-6)
    d = np.stack([th[0] + th[2] * un[:, 0] + th[3] * un[:, 1], th[1] + th[4] * un[:, 0] + th[5] * un[:, 1]], axis=1)
    A_P = np.asarray(prop.affine_A, dtype=np.float64)
    t_P = np.asarray(prop.trans_um, dtype=np.float64).ravel()
    f = uv @ (A_P - np.eye(2)).T + t_P[None, :] + d
    return float(np.median(np.linalg.norm(f, axis=1)))


def plain_logistic_span(nu: Sequence[float], w: Optional[float]) -> Optional[float]:
    """Extrapolation span (voxels of total separation) of the outer-station linear demixing stencil."""
    nu_f = [float(x) for x in nu]
    if len(nu_f) < 2 or w is None or float(w) <= 0.0:
        return None
    pw = np.array([1.0 / (1.0 + math.exp(min(60.0, x / float(w)))) for x in nu_f], dtype=np.float64)
    X = np.column_stack([np.ones(len(nu_f), dtype=np.float64), pw])
    XtX = X.T @ X
    if abs(float(np.linalg.det(XtX))) < 1e-14:
        return None
    c = X @ np.linalg.solve(XtX, np.array([1.0, 0.0], dtype=np.float64))
    return float(np.sum(c * 2.0 * np.asarray(nu_f, dtype=np.float64)))


def span_prediction(nu: Sequence[float], w_frozen: Optional[float], w_reduced: Optional[float], drop: int) -> Optional[float]:
    """Predicted relative displacement reduction `1 - L(k) / L` when dropping `drop` outer stations."""
    nu_f = [float(x) for x in nu]
    if len(nu_f) - int(drop) < 2:
        return None
    l_f = plain_logistic_span(nu_f, w_frozen)
    l_r = plain_logistic_span(nu_f[: len(nu_f) - int(drop)], w_reduced)
    return None if (l_f is None or l_r is None or abs(l_f) < 1e-9) else (1.0 - l_r / l_f)


class ChartFrame:
    """Realized physical chart frame `u = u0 + col * step`, `v = v0 + row * step` verified on every sample."""

    def __init__(self, uv: np.ndarray):
        uv = np.asarray(uv, dtype=np.float64)
        h, w = int(uv.shape[0]), int(uv.shape[1])
        self.shape = (h, w)
        self.u0, self.v0 = float(uv[0, 0, 0]), float(uv[0, 0, 1])
        su = float(uv[0, w - 1, 0] - uv[0, 0, 0]) / (w - 1)
        sv = float(uv[h - 1, 0, 1] - uv[0, 0, 1]) / (h - 1)
        self.step = su
        dev_u = float(np.max(np.abs(uv[..., 0] - (self.u0 + np.arange(w, dtype=np.float64)[None, :] * su))))
        dev_v = float(np.max(np.abs(uv[..., 1] - (self.v0 + np.arange(h, dtype=np.float64)[:, None] * sv))))
        self.max_dev_um = max(dev_u, dev_v)
        self.regular = bool(
            np.isfinite(self.max_dev_um)
            and self.max_dev_um <= X13C_REGULAR_TOL_UM
            and su > 0.0
            and sv > 0.0
            and abs(su - sv) <= 1e-9 * su
        )


class RigidPeakUV:
    """Chart-coordinate normalized cross-correlation lag finder for `x13c` (identical to `gaal14_lag_uv.RigidPeakUV`)."""

    def __init__(
        self,
        la: np.ndarray,
        lb: np.ndarray,
        ma: np.ndarray,
        mb: np.ndarray,
        tgt: np.ndarray,
        uv_a: np.ndarray,
        uv_b: np.ndarray,
        pitch: float,
    ):
        self.fa, self.fb = ChartFrame(uv_a), ChartFrame(uv_b)
        self.pitch = float(pitch)
        self.why: Optional[str] = None
        la, lb = np.asarray(la, dtype=np.float64), np.asarray(lb, dtype=np.float64)
        if not (self.fa.regular and self.fb.regular):
            self.why = "a chart is not a regular square grid"
            return
        if la.shape != self.fa.shape or lb.shape != self.fb.shape:
            self.why = "an image does not have the shape of its chart"
            return
        a_ok = np.asarray(tgt, dtype=bool) & np.asarray(ma, dtype=bool) & np.isfinite(la)
        b_ok = np.asarray(mb, dtype=bool) & np.isfinite(lb)
        if int(a_ok.sum()) < X13C_MIN_PIXELS:
            self.why = "too few valid pixels in the target disk"
            return
        ii, jj = np.nonzero(a_ok)
        uv_a = np.asarray(uv_a, dtype=np.float64)
        r0 = (uv_a[ii, jj, 1] - self.fb.v0) / self.fb.step
        c0 = (uv_a[ii, jj, 0] - self.fb.u0) / self.fb.step
        self.snapped = bool(
            max(float(np.max(np.abs(r0 - np.rint(r0)))), float(np.max(np.abs(c0 - np.rint(c0))))) <= X13C_SNAP_TOL_SAMPLES
        )
        if self.snapped:
            r0, c0 = np.rint(r0), np.rint(c0)
        pad = X13C_SEARCH_VX + X13C_MARGIN_VX
        rlo = max(int(math.floor(float(r0.min()) + 1e-6)) - pad, 0)
        rhi = min(int(math.ceil(float(r0.max()) - 1e-6)) + pad + 1, lb.shape[0])
        clo = max(int(math.floor(float(c0.min()) + 1e-6)) - pad, 0)
        chi = min(int(math.ceil(float(c0.max()) - 1e-6)) + pad + 1, lb.shape[1])
        if rhi - rlo < 4 or chi - clo < 4:
            self.why = "the target disk does not fall inside the other chart"
            return
        self.a = la[ii, jj]
        self.coef = ndi.spline_filter(np.where(b_ok, lb, 0.0)[rlo:rhi, clo:chi], order=3, mode="mirror")
        self.bmask = ndi.binary_erosion(b_ok, iterations=2)[rlo:rhi, clo:chi].astype(np.float64)
        self.r0, self.c0 = r0 - float(rlo), c0 - float(clo)
        self.rho = self.fa.step / self.fb.step
        self.kappa = self.fa.step / self.pitch

    def corr(self, lu: float, lv: float) -> Tuple[float, int]:
        r = self.r0 + (lv / self.pitch) * self.rho
        c = self.c0 + (lu / self.pitch) * self.rho
        ms = ndi.map_coordinates(self.bmask, [r, c], order=1, mode="constant", cval=0.0)
        m = ms > 0.999
        n = int(m.sum())
        if n < X13C_MIN_PIXELS:
            return -2.0, n
        bs = ndi.map_coordinates(self.coef, [r[m], c[m]], order=3, mode="mirror", prefilter=False)
        am = self.a[m]
        av, bv = am - am.mean(), bs - bs.mean()
        den = math.sqrt(float((av * av).sum()) * float((bv * bv).sum()))
        return (float((av * bv).sum() / den) if den > 0 else -2.0), n

    def best(self) -> dict[str, Any]:
        if self.why is not None:
            return {"available": False, "why": self.why}
        grid = [
            (self.corr(du * self.pitch, dv * self.pitch)[0], du, dv)
            for dv in range(-X13C_SEARCH_VX, X13C_SEARCH_VX + 1)
            for du in range(-X13C_SEARCH_VX, X13C_SEARCH_VX + 1)
        ]
        c0, du0, dv0 = max(grid)
        if c0 <= -1.5:
            return {"available": False, "why": "no lag with enough valid pixels"}
        x0 = np.array([du0 * self.pitch, dv0 * self.pitch], dtype=np.float64)
        res = opt.minimize(
            lambda p: -self.corr(float(p[0]), float(p[1]))[0],
            x0,
            method="Nelder-Mead",
            options={
                "initial_simplex": np.array([x0, x0 + [2.0, 0.0], x0 + [0.0, 2.0]]),
                "xatol": 0.02,
                "fatol": 1e-8,
                "maxiter": 300,
            },
        )
        lu, lv = float(res.x[0]), float(res.x[1])
        c, n = self.corr(lu, lv)
        second = max((cc for cc, du, dv in grid if max(abs(du - du0), abs(dv - dv0)) >= 3), default=float("nan"))
        return {
            "available": True,
            "lag_u_um": lu * self.kappa,
            "lag_v_um": lv * self.kappa,
            "corr": c,
            "pixels": n,
            "on_search_boundary": bool(max(abs(du0), abs(dv0)) >= X13C_SEARCH_VX),
            "highest_corr_three_or_more_steps_away": float(second),
            "lag_u_x13b_unit": lu,
            "lag_v_x13b_unit": lv,
            "kappa": self.kappa,
            "snapped": self.snapped,
        }


def compute_station_pair_line_shadow(
    vol_sampler: Mapping[str, Any],
    surface_src: Any,
    surface_dst: Any,
    target_mask: np.ndarray,
    *,
    mode: str = "along_normal",
    deltas_vx: Sequence[float] = (1.0, 1.75, 2.5, 3.25),
    radius_um: float = 95.0,
) -> dict[str, Any]:
    """Decoupled descriptive outer-station-pair lag line `lag(sep) = d + g * sep` (Open Decision 25).

    Read-only shadow telemetry: never modifies `x13c` verdicts.
    """
    cv = load_coscientist_verifier_readonly()
    pitch = float(surface_src.pitch_um)
    tgt = np.asarray(target_mask, dtype=bool)
    tgt_b = cv._make_target_mask(surface_dst.uv_coords_um, "disk", float(radius_um))

    def _station(side: str, surf: Any, off_vx: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = np.asarray(surf.positions_um, dtype=np.float64)
        vm = np.asarray(surf.valid_mask, dtype=bool)
        if mode == "along_normal":
            n = np.asarray(surf.normals, dtype=np.float64)
            moved = pos + float(off_vx) * pitch * n
        elif mode == "along_z":
            moved = pos.copy()
            moved[..., 2] += float(off_vx) * pitch
        else:
            raise ValueError(f"Unknown station-pair mode: {mode}")
        vals, ok, _, _ = vol_sampler["sample_fn"](side, moved, vm)
        return np.where(ok, vals, 0.0), np.asarray(ok, dtype=bool), moved[..., 2]

    seps, lags, corrs, edge, usable = [], [], [], [], []
    for dlt in deltas_vx:
        ia, oka, za = _station("A", surface_src, -float(dlt))
        ib, okb, zb = _station("B", surface_dst, +float(dlt))
        ma, mb = tgt & oka, tgt_b & okb
        sep = (float(zb[mb].mean()) - float(za[ma].mean())) / pitch if (ma.any() and mb.any()) else float("nan")
        pk = RigidPeakUV(ia, ib, oka, okb, tgt, surface_src.uv_coords_um, surface_dst.uv_coords_um, pitch).best()
        seps.append(sep)
        if pk.get("available"):
            lags.append((float(pk["lag_u_um"]), float(pk["lag_v_um"])))
            corrs.append(float(pk["corr"]))
            edge.append(bool(pk["on_search_boundary"]))
            usable.append(bool(np.isfinite(sep) and not pk["on_search_boundary"]))
        else:
            lags.append((float("nan"), float("nan")))
            corrs.append(float("nan"))
            edge.append(False)
            usable.append(False)

    out: dict[str, Any] = {
        "mode": mode,
        "n_pairs_used": int(sum(usable)),
        "d_u_um": None,
        "d_v_um": None,
        "d_norm_um": None,
        "d_norm_vx": None,
        "g_u_um_per_vx": None,
        "g_v_um_per_vx": None,
        "g_norm_um_per_vx": None,
        "largest_residual_um": None,
        "trend_share": None,
        "why_undefined": None,
    }
    if sum(usable) < 3:
        out["why_undefined"] = f"only {int(sum(usable))} of {len(deltas_vx)} pairs gave an interior lag"
        return out

    sep_arr = np.asarray([s for s, u in zip(seps, usable) if u], dtype=np.float64)
    Y = np.asarray([lg for lg, u in zip(lags, usable) if u], dtype=np.float64)
    X = np.stack([np.ones_like(sep_arr), sep_arr], axis=1)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ coef
    d, g = coef[0], coef[1]
    n_out = float(np.hypot(*Y[-1]))
    share = None
    if n_out >= 0.25:
        uh = Y[-1] / n_out
        fit_out = float((d + g * sep_arr[-1]) @ uh)
        share = float((g * sep_arr[-1]) @ uh / fit_out) if abs(fit_out) > 1e-9 else None
    out.update({
        "d_u_um": round(float(d[0]), 4),
        "d_v_um": round(float(d[1]), 4),
        "d_norm_um": round(float(np.hypot(*d)), 4),
        "d_norm_vx": round(float(np.hypot(*d)) / pitch, 4),
        "g_u_um_per_vx": round(float(g[0]), 4),
        "g_v_um_per_vx": round(float(g[1]), 4),
        "g_norm_um_per_vx": round(float(np.hypot(*g)), 4),
        "largest_residual_um": round(float(np.abs(np.hypot(resid[:, 0], resid[:, 1])).max()), 4),
        "trend_share": None if share is None else round(share, 4),
    })
    return out


# =============================================================================
# 4. MAIN COMMITTED CANDIDATE ARM EVALUATOR (`evaluate_round10_11_candidate_x13c`)
# =============================================================================


def _round_opt(x: Any, n: int = 4) -> Any:
    return None if x is None else round(float(x), n)


def _label_reason(verdict: str, reason: str) -> str:
    return REASON_VETO_V1011 if verdict == "CONTRADICT" else str(reason)


def _apply_x13c_rule(
    ratios: Mapping[int, Optional[float]],
    *,
    limit: float = X13C_RATIO_LIMIT,
    require_both: bool = True,
) -> Tuple[bool, str, dict[str, Any]]:
    """Apply either the primary two-ratio `x13c` rule (`require_both=True`) or shadow `x13c_oneratio` (`require_both=False`)."""
    detail: dict[str, Any] = {}
    formed: list[float] = []
    exceeded = False
    for d in DROPS_V1011:
        k = f"drop{d}_lagc_ratio"
        v = ratios.get(d)
        if v is None:
            detail[k] = "unavailable"
        else:
            vf = float(v)
            detail[k] = round(vf, 4)
            formed.append(vf)
            if vf > float(limit):
                exceeded = True
    if exceeded:
        return False, REASON_LAGC_INCONSISTENT_V1011, detail
    if require_both:
        if len(formed) < len(DROPS_V1011):
            return False, REASON_LAGC_UNAVAILABLE_V1011, detail
    else:
        if len(formed) < 1:
            return False, REASON_LAGC_UNAVAILABLE_V1011, detail
    return True, "", detail


def evaluate_round10_11_candidate_x13c(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    n_null: int = r10_10.FROZEN_N_NULL_10_10,
    noise_mode: str = "NX",
    stencil_policy: str = "x11g_decided",
    x13c_limit: float = X13C_RATIO_LIMIT,
    gate_voxels: float = GATE_VOXELS_V1011,
    include_baseline_exp1010: bool = False,
    include_pair_line_shadow: bool = False,
) -> dict[str, Any]:
    """Evaluate the committed Round 10.11 candidate arm `x13c` and every intermediate layer (`0.00 CU`).

    Layers returned in the row dict:
      - `exp1010_psdfb_verdict` / `_reason`: `exp1010` under `noise_mode` with `v1011` input-conditioned PSD fallback;
      - `x11_verdict` / `_reason`: `+ CVQ` 4-fold held-out anchor + linear-bound abstention + veto relabel;
      - `x11g_verdict` / `_reason`: `+ 1.00`-vx inverse-map displacement gate;
      - `x13c_verdict` / `_reason`: **PRIMARY CANDIDATE** (`x11g` + chart-coordinate two-ratio lag guard `<= 0.25`);
      - `x13c_oneratio_verdict` / `_reason`: **PRE-REGISTERED SHADOW** (`>= 1` formed ratio, all formed `<= 0.25`);
      - `baseline_exp1010_verdict` / `_reason` (when `include_baseline_exp1010=True`): descriptive `FROZEN`-noise
        `exp1010` evaluated WITH `v1011` PSD fallback (Open Decision 28).
    """
    if noise_mode not in NOISE_MODES:
        raise ValueError(f"Unsupported noise_mode={noise_mode!r}; expected one of {NOISE_MODES}")
    if stencil_policy not in ("never", "x11g_decided", "exp1010_decided", "anchor_stage"):
        raise ValueError(f"Unsupported stencil_policy={stencil_policy!r}")

    pitch = float(vol_sampler["pitch_um"])
    tgt_bool = np.asarray(target_mask, dtype=bool)
    kw_eval = dict(
        surrogate_seed=int(surrogate_seed),
        src_buffered_mask=src_buffered_mask,
        dst_buffered_mask=dst_buffered_mask,
    )

    # Scoped in-process state (always restored in finally!)
    sample_registry: dict[int, Tuple[Any, ...]] = {}
    noise_state: dict[str, Any] = {"mode": noise_mode, "rho_hat": 0.0, "vol_shape": None}
    noise_diag: dict[str, Any] = {}
    capture: dict[str, Any] = {}
    psd_stats: dict[str, Any] = {
        "input_singular_routed": 0,
        "backstop_exception_routed": 0,
        "committed_raised": 0,
        "fallback_used": 0,
        "fallback_failed": 0,
        "last_message": None,
    }

    def _wrapped_sample(side: str, pos_xyz_um: np.ndarray, base_valid: np.ndarray) -> Tuple[Any, ...]:
        out = vol_sampler["sample_fn"](side, pos_xyz_um, base_valid)
        sample_registry[id(out[0])] = out
        return out

    vs_wrapped = dict(vol_sampler)
    vs_wrapped["sample_fn"] = _wrapped_sample

    def _nuis_hook(vs_arg, s_src, s_dst, fm_src, fm_dst, *, n_hat_out_src_xyz=None, n_hat_out_dst_xyz=None):
        res = _FROZEN_NUIS(
            vs_arg, s_src, s_dst, fm_src, fm_dst,
            n_hat_out_src_xyz=n_hat_out_src_xyz, n_hat_out_dst_xyz=n_hat_out_dst_xyz,
        )
        noise_diag.clear()
        noise_state["rho_hat"] = 0.0
        vol_shape = tuple(int(v) for v in vs_arg["vol_shape_zyx"])
        noise_state["vol_shape"] = vol_shape
        noise_diag["bg_var_committed"] = res.get("bg_var")
        noise_diag["bg_source_committed"] = res.get("bg_source")
        if (not res.get("valid", False)) or res.get("bg_source") != "outward_slab_normal_d2_stencil_calibrated":
            return res

        p_um = float(vs_arg["pitch_um"])
        sfn = vs_arg["sample_fn"]
        ms = np.asarray(fm_src, dtype=bool) & s_src.valid_mask & np.isfinite(s_src.intensities)
        md = np.asarray(fm_dst, dtype=bool) & s_dst.valid_mask & np.isfinite(s_dst.intensities)
        sides: list[dict[str, Any]] = []
        corrs: list[float] = []
        s6 = math.sqrt(6.0)
        for lbl, surf, mask, n_xyz in (("A", s_src, ms, n_hat_out_src_xyz), ("B", s_dst, md, n_hat_out_dst_xyz)):
            if n_xyz is None:
                continue
            n_u = np.asarray(n_xyz, dtype=np.float64)
            ok_n = mask & (np.linalg.norm(n_u, axis=-1) > 0.5)
            if int(np.count_nonzero(ok_n)) < 64:
                continue
            v0, o0, i0, w0 = sfn(lbl, surf.positions_um + (0.5 * p_um) * n_u, ok_n)
            v1, o1, i1, w1 = sfn(lbl, surf.positions_um + (1.5 * p_um) * n_u, ok_n)
            v2, o2, i2, w2 = sfn(lbl, surf.positions_um + (2.5 * p_um) * n_u, ok_n)
            ok3 = o0 & o1 & o2
            if int(np.count_nonzero(ok3)) < 64:
                continue
            d2 = (v0 - 2.0 * v1 + v2) / s6
            v_raw = float(np.var(d2[ok3]))
            fac = r10_8._d2_exact_stencil_var_factor(i0, w0, i1, w1, i2, w2, ok3)
            side_d: dict[str, Any] = {"cal": None, "r": None, "curves": None}
            if math.isfinite(v_raw) and fac > 1e-6:
                side_d["cal"] = v_raw / fac
            m_l1 = ok3[:, :-1] & ok3[:, 1:]
            if int(np.count_nonzero(m_l1)) >= 32 and v_raw > 1e-12:
                a0 = d2[:, :-1][m_l1] - float(np.mean(d2[:, :-1][m_l1]))
                a1 = d2[:, 1:][m_l1] - float(np.mean(d2[:, 1:][m_l1]))
                dn = math.sqrt(float(np.dot(a0, a0) * np.dot(a1, a1)))
                if dn > 1e-12:
                    side_d["r"] = float(np.clip(np.dot(a0, a1) / dn, -0.5, 0.98))
                    corrs.append(side_d["r"])
                    side_d["curves"] = compute_stencil_noise_curves(
                        [i0, i1, i2], [w0 / s6, -2.0 * w1 / s6, w2 / s6], ok3, vol_shape, _MAX_PX_STENCIL_CURVES
                    )
            sides.append(side_d)

        cal_vars = [s["cal"] for s in sides if s["cal"] is not None]
        if not cal_vars:
            return res
        bg_cal = float(np.median(cal_vars))
        r_lat1 = float(np.clip(np.median(corrs), 0.0, 0.95)) if corrs else None
        replay = bg_cal / _committed_atten(r_lat1) if (r_lat1 is not None and r_lat1 > 0.25) else bg_cal
        assert abs(replay - float(res["bg_var"])) <= 1e-12 * max(1.0, abs(float(res["bg_var"])))

        rhos = [
            s["r"] if s["curves"] is None else invert_lateral_correlation(s["r"], s["curves"]["g_grid"], _NOISE_IDENTITY_TOL)
            for s in sides
            if s["r"] is not None
        ]
        rho_hat = float(np.clip(np.median(rhos), 0.0, 0.95)) if rhos else None

        def _lat_ratio(s: Mapping[str, Any], rho: float) -> float:
            if s["curves"] is None:
                return 1.0
            lg = s["curves"]["L_grid"]
            if float(np.max(np.abs(lg - 1.0))) < _NOISE_IDENTITY_TOL:
                return 1.0
            return float(lg[0] / max(float(np.interp(rho, _RHO_GRID, lg)), 1e-12))

        if rho_hat is None:
            bg_new, bg_exact = bg_cal, bg_cal
        else:
            lat_med = float(np.median([s["cal"] * _lat_ratio(s, rho_hat) for s in sides if s["cal"] is not None]))
            bg_new = lat_med if rho_hat <= 0.25 else lat_med / _committed_atten(rho_hat)
            exact_vals = []
            for s in sides:
                if s["cal"] is None:
                    continue
                if s["curves"] is None:
                    exact_vals.append(s["cal"])
                else:
                    sg = s["curves"]["S_grid"]
                    exact_vals.append(s["cal"] * float(sg[0]) / max(float(np.interp(rho_hat, _RHO_GRID, sg)), 1e-12))
            bg_exact = float(np.median(exact_vals))

        noise_state["rho_hat"] = 0.0 if rho_hat is None else float(rho_hat)
        noise_diag.update({
            "bg_var_stencil_calibrated": bg_cal,
            "r_lat1_measured": r_lat1,
            "rho_hat": rho_hat,
            "bg_var_repaired_N1": bg_new,
            "bg_var_exact_under_model": bg_exact,
            "committed_inflation_factor": float(res["bg_var"]) / bg_cal if bg_cal > 0 else None,
        })
        if noise_state["mode"] == "FROZEN":
            return res
        if noise_state["mode"] == "NX":
            return {
                **res,
                "bg_source": "outward_slab_normal_d2_GAAL_NX_EXACT_UNDER_MODEL",
                "bg_var": bg_exact,
                "bg_std": float(math.sqrt(max(bg_exact, 1e-12))),
            }
        return {
            **res,
            "bg_source": "outward_slab_normal_d2_stencil_calibrated_GAAL_N1_STENCIL_AWARE",
            "bg_var": bg_new,
            "bg_std": float(math.sqrt(max(bg_new, 1e-12))),
        }

    def _ray_hook(y0, ym, y1, m_in, need_sh, *, bg_var, bg_std, tissue_tau, cfg=_FROZEN_CFG, track_mask=None):
        fac = 1.0
        if noise_state["mode"] in ("N1N2", "NX"):
            ent = sample_registry.get(id(y1))
            if ent is None or ent[0] is not y1 or noise_state.get("vol_shape") is None:
                raise RuntimeError("station stencil not found for sample-unit floor")
            lat, full = compute_station_variance_factors(
                ent[2], ent[3], np.asarray(m_in, dtype=bool), noise_state["vol_shape"], float(noise_state["rho_hat"]), _MAX_PX_STATION_FACTOR
            )
            fac = lat if noise_state["mode"] == "N1N2" else full
        noise_diag.setdefault("station_floor_factors", []).append(round(float(fac), 6))
        return _FROZEN_RAYFILT(
            y0, ym, y1, m_in, need_sh, bg_var=float(bg_var) * fac, bg_std=bg_std, tissue_tau=tissue_tau, cfg=cfg, track_mask=track_mask
        )

    def _tap_inner(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = _FROZEN_INNER(*args, **kwargs)
        capture["inner_args"], capture["inner_kwargs"], capture["inner_out"] = args, kwargs, res
        return res

    def _tap_anchor(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = _FROZEN_ANCHOR(*args, **kwargs)
        capture["anchor_args"], capture["anchor_kwargs"], capture["anchor_out"] = args, kwargs, res
        return res

    def _extract_demixed_pair(cap_d: Mapping[str, Any]) -> Optional[Tuple[np.ndarray, ...]]:
        if "anchor_args" not in cap_d:
            return None
        la, lb, ma_a, mb_a, s_src, s_dst = cap_d["anchor_args"][:6]
        return (
            np.array(la, dtype=np.float64, copy=True),
            np.array(lb, dtype=np.float64, copy=True),
            np.array(ma_a, dtype=bool, copy=True),
            np.array(mb_a, dtype=bool, copy=True),
            np.asarray(s_src.uv_coords_um, dtype=np.float64),
            np.asarray(s_dst.uv_coords_um, dtype=np.float64),
        )

    def _run_once(k_extra_override: Optional[int], n_null_call: int) -> Tuple[dict[str, Any], dict[str, Any], Optional[Tuple[np.ndarray, ...]]]:
        capture.clear()
        prev_cfg = r10_10.FROZEN_ROUND10_10_CONFIG
        if k_extra_override is not None:
            r10_10.FROZEN_ROUND10_10_CONFIG = {**_FROZEN_CFG, "m3_max_extra_outer_stations": int(k_extra_override)}
        try:
            rec_call = r10_10.evaluate_exp1010_physical_anchor_shadow(
                vs_wrapped, surface_src_d0, surface_dst_d0, tgt_bool, proposal, n_null=int(n_null_call), **kw_eval
            )
            cap_copy = dict(capture)
            pair = _extract_demixed_pair(cap_copy)
        finally:
            r10_10.FROZEN_ROUND10_10_CONFIG = prev_cfg
            capture.clear()
        return rec_call, cap_copy, pair

    # Save previous hooks to guarantee clean restoration
    prev_nuis = r10_10._estimate_defensible_3d_nuisances_v108
    prev_ray = r10_10._ray_filt_with_telemetry
    prev_inner = r10_10._evaluate_m3_profile_inner_on_demixed
    prev_anchor = r10_10.check_physical_anchor_total_map_consistency

    r10_10._estimate_defensible_3d_nuisances_v108 = _nuis_hook
    r10_10._ray_filt_with_telemetry = _ray_hook
    r10_10._evaluate_m3_profile_inner_on_demixed = _tap_inner
    r10_10.check_physical_anchor_total_map_consistency = _tap_anchor

    psd_abstain = False
    ev_exc: Optional[str] = None
    main_pair: Optional[Tuple[np.ndarray, ...]] = None
    reduced_pairs: dict[int, Optional[Tuple[np.ndarray, ...]]] = {}
    reduced_stats: dict[str, Any] = {}
    main_noise_diag: dict[str, Any] = {}

    try:
        with r10_11.enable_whitening_free_psd_fallback(psd_stats):
            try:
                rec, cap, main_pair = _run_once(None, int(n_null))
                r10_11.sanitize_nuisance_audit_rounding(rec)
            except r10_11.CovarianceEnvelopeNonPSDError as exc:
                psd_abstain = True
                ev_exc = f"CovarianceEnvelopeNonPSDError: {str(exc)[:160]}"
                rec, cap, main_pair = {"verdict": "ABSTAIN", "reason": r10_11.REASON_COVARIANCE_ENVELOPE_NON_PSD}, {}, None
            except Exception as exc:  # noqa: BLE001
                ev_exc = f"{type(exc).__name__}: {str(exc)[:200]}"
                rec, cap, main_pair = {"verdict": "EXCEPTION", "reason": "EVALUATOR_RAISED_" + type(exc).__name__}, {}, None

            main_noise_diag = dict(noise_diag)
            if rec["verdict"] == "EXCEPTION" or psd_abstain:
                sh = {
                    "verdict": "ABSTAIN",
                    "reason": r10_11.REASON_COVARIANCE_ENVELOPE_NON_PSD if psd_abstain else "ABSTAIN_EVALUATOR_EXCEPTION",
                    "decision_removed": False,
                    "anchor_stage_reached": False,
                    "fold_fit_exceptions": [],
                }
            else:
                sh = _compute_cvq_and_linear_bound(rec, cap)

            disp = compute_displacement_stats_v1011(cap)
            fwd_fit = compute_fit_forward_stat_v1011(cap, surface_src_d0.uv_coords_um)
            d_gate = (rec.get("physical_anchor_audit") or {}).get("median_phys_total_shift_um")

            v11, r11 = str(sh["verdict"]), str(sh["reason"])
            v11g, r11g = v11, r11
            if v11 in DECISION_VERDICTS:
                assert d_gate is not None
                if float(d_gate) < float(gate_voxels) * pitch:
                    v11g, r11g = "ABSTAIN", REASON_GATE_V1011

            want_stencil = {
                "never": False,
                "x11g_decided": v11g in DECISION_VERDICTS,
                "exp1010_decided": str(rec["verdict"]) in DECISION_VERDICTS,
                "anchor_stage": bool(disp.get("available")),
            }[stencil_policy]

            reduced_stats = {"computed": bool(want_stencil)}
            if want_stencil:
                ps3 = rec.get("profile_summary") or {}
                n3 = int(ps3.get("n_outer_stations") or 0)
                nu3 = [float(x) for x in (ps3.get("nu_outer_means_vx") or [])]
                reduced_stats["n_outer_frozen"] = n3
                for drop in DROPS_V1011:
                    k_extra = n3 - 1 - drop
                    pre = f"drop{drop}_"
                    if k_extra < 1 or not disp.get("available"):
                        reduced_stats[pre + "why_unavailable"] = (
                            "fewer than two outer stations would remain" if k_extra < 1 else "no displacement at the frozen stencil"
                        )
                        continue
                    try:
                        rec_r, cap_r, pair_r = _run_once(k_extra, N_NULL_REDUCED_V1011)
                        reduced_pairs[k_extra] = pair_r
                    except Exception as exc:  # noqa: BLE001
                        reduced_stats[pre + "why_unavailable"] = f"reduced run raised {type(exc).__name__}: {str(exc)[:120]}"
                        continue

                    ps_r = rec_r.get("profile_summary") or {}
                    pa_r = rec_r.get("physical_anchor_audit") or {}
                    reduced_stats[pre + "n_outer"] = ps_r.get("n_outer_stations")
                    reduced_stats[pre + "reason"] = str(rec_r["reason"])
                    reduced_stats[pre + "w_hat"] = ps_r.get("w_hat")
                    reduced_stats[pre + "nu_outer_means_vx"] = ps_r.get("nu_outer_means_vx")
                    reduced_stats[pre + "anchor_consistent"] = pa_r.get("consistent")
                    dr = compute_displacement_stats_v1011(cap_r)
                    if not dr.get("available"):
                        reduced_stats[pre + "why_unavailable"] = "reduced run produced no fit: " + str(rec_r["reason"])
                        continue
                    if int(ps_r.get("n_outer_stations") or 0) != n3 - drop:
                        reduced_stats[pre + "why_unavailable"] = (
                            f"reduced run realised {ps_r.get('n_outer_stations')} outer stations, not {n3 - drop}"
                        )
                        continue
                    du = disp["inv_med_u_um"] - dr["inv_med_u_um"]
                    dv = disp["inv_med_v_um"] - dr["inv_med_v_um"]
                    nrm = float(np.hypot(disp["inv_med_u_um"], disp["inv_med_v_um"]))
                    along_diff = float((du * disp["inv_med_u_um"] + dv * disp["inv_med_v_um"]) / nrm) if nrm > 1e-9 else 0.0
                    ar = float(along_diff / nrm) if nrm > 1e-9 else None
                    pf = span_prediction(nu3, ps3.get("w_hat"), ps_r.get("w_hat"), drop) if ar is not None else None
                    reduced_stats[pre + "inv_med_norm_um"] = dr["inv_med_norm_um"]
                    reduced_stats[pre + "inv_med_u_um"] = dr["inv_med_u_um"]
                    reduced_stats[pre + "inv_med_v_um"] = dr["inv_med_v_um"]
                    reduced_stats[pre + "along_rel"] = ar
                    reduced_stats[pre + "span_pred"] = pf
                    if ar is not None and pf is not None and abs(pf) >= PF_MIN_V1011:
                        reduced_stats[pre + "span_ratio"] = float(ar / pf)
                    else:
                        reduced_stats[pre + "why_unavailable"] = (
                            "no span ratio: the two stencils have nearly the same predicted span"
                            if (ar is not None and pf is not None)
                            else "no span ratio: the span of a stencil could not be computed"
                        )
    finally:
        r10_10._estimate_defensible_3d_nuisances_v108 = prev_nuis
        r10_10._ray_filt_with_telemetry = prev_ray
        r10_10._evaluate_m3_profile_inner_on_demixed = prev_inner
        r10_10.check_physical_anchor_total_map_consistency = prev_anchor
        sample_registry.clear()

    # Build chart-coordinate lag statistics (`x13c` + `x13c_oneratio` shadow)
    pa = rec.get("physical_anchor_audit") or {}
    ps = rec.get("profile_summary") or {}
    lq = sh.get("loqo") or {}
    pq = lq.get("pooled_heldout_anchor") or {}
    fx = sh.get("fold_fit_exceptions") or []

    d_inv_u_r = _round_opt(disp.get("inv_med_u_um"))
    d_inv_v_r = _round_opt(disp.get("inv_med_v_um"))
    nu_str = None if ps.get("nu_outer_means_vx") is None else "|".join(str(x) for x in ps["nu_outer_means_vx"])

    lagc: dict[str, Any] = {
        "lagc_stats_computed": bool(reduced_stats.get("computed")),
        "chart_step_src_um": None,
        "chart_step_dst_um": None,
        "chart_frames_regular": None,
        "chart_dst_minus_src_index_at_centre": None,
        "lagc_u_um": None,
        "lagc_v_um": None,
        "lagc_norm_um": None,
        "lagc_corr": None,
        "lagc_pixels": None,
        "lagc_on_search_boundary": None,
        "lagc_second_corr": None,
        "lagc_minus_fit_um": None,
    }
    for d in DROPS_V1011:
        for k in ("lagc_u_um", "lagc_v_um", "lagc_corr", "lagc_on_search_boundary", "lagc_along_rel", "lagc_ratio", "lagc_why_unavailable"):
            lagc[f"drop{d}_{k}"] = None

    ratios_map: dict[int, Optional[float]] = {d: None for d in DROPS_V1011}
    if lagc["lagc_stats_computed"]:
        n3 = int(ps.get("n_outer_stations") or 0)
        nu3 = [float(x) for x in str(nu_str).split("|")] if nu_str else []
        if main_pair is not None:
            fa, fb = ChartFrame(main_pair[4]), ChartFrame(main_pair[5])
            lagc.update({
                "chart_step_src_um": round(fa.step, 6),
                "chart_step_dst_um": round(fb.step, 6),
                "chart_frames_regular": bool(fa.regular and fb.regular),
                "chart_dst_minus_src_index_at_centre": round((0.0 - fb.u0) / fb.step - (0.0 - fa.u0) / fa.step, 4),
            })
            pk0 = RigidPeakUV(main_pair[0], main_pair[1], main_pair[2], main_pair[3], tgt_bool, main_pair[4], main_pair[5], pitch).best()
        else:
            pk0 = {"available": False, "why": "no demixed pair at the frozen stencil"}

        m_vec: Optional[Tuple[float, float]] = None
        if pk0.get("available"):
            m_vec = (float(pk0["lag_u_um"]), float(pk0["lag_v_um"]))
            lagc.update({
                "lagc_u_um": round(m_vec[0], 4),
                "lagc_v_um": round(m_vec[1], 4),
                "lagc_norm_um": round(math.hypot(*m_vec), 4),
                "lagc_corr": round(float(pk0["corr"]), 4),
                "lagc_pixels": int(pk0["pixels"]),
                "lagc_on_search_boundary": bool(pk0["on_search_boundary"]),
                "lagc_second_corr": round(float(pk0["highest_corr_three_or_more_steps_away"]), 4),
            })
            if d_inv_u_r is not None and d_inv_v_r is not None:
                lagc["lagc_minus_fit_um"] = round(math.hypot(m_vec[0] + float(d_inv_u_r), m_vec[1] + float(d_inv_v_r)), 4)

        for drop in DROPS_V1011:
            pre = f"drop{drop}_"
            pair_k = reduced_pairs.get(n3 - 1 - drop)
            pkk = (
                RigidPeakUV(pair_k[0], pair_k[1], pair_k[2], pair_k[3], tgt_bool, pair_k[4], pair_k[5], pitch).best()
                if pair_k is not None
                else None
            )
            mk: Optional[Tuple[float, float]] = None
            if pkk is not None and pkk.get("available"):
                mk = (float(pkk["lag_u_um"]), float(pkk["lag_v_um"]))
                lagc.update({
                    pre + "lagc_u_um": round(mk[0], 4),
                    pre + "lagc_v_um": round(mk[1], 4),
                    pre + "lagc_corr": round(float(pkk["corr"]), 4),
                    pre + "lagc_on_search_boundary": bool(pkk["on_search_boundary"]),
                })
            why: Optional[str] = None
            sp_pred_r = _round_opt(reduced_stats.get(pre + "span_pred"), 5)
            if m_vec is None:
                why = "no lag at the frozen stencil: " + str(pk0.get("why"))
            elif pk0["on_search_boundary"]:
                why = "the lag at the frozen stencil is on the edge of the search window"
            elif math.hypot(*m_vec) < X13C_MIN_LAG_UM:
                why = "the lag at the frozen stencil is too short to divide by"
            elif sp_pred_r is None:
                why = "the arm formed no span prediction: " + str(reduced_stats.get(pre + "why_unavailable"))
            elif pkk is None:
                why = "no demixed pair at the reduced stencil"
            elif mk is None:
                why = "no lag at the reduced stencil: " + str(pkk.get("why"))
            else:
                pred = span_prediction(nu3, ps.get("w_hat"), reduced_stats.get(pre + "w_hat"), drop)
                assert pred is not None and abs(round(float(pred), 5) - float(sp_pred_r)) <= 1e-9
                along = ((m_vec[0] - mk[0]) * m_vec[0] + (m_vec[1] - mk[1]) * m_vec[1]) / (m_vec[0] * m_vec[0] + m_vec[1] * m_vec[1])
                lagc[pre + "lagc_along_rel"] = round(along, 5)
                if pkk["on_search_boundary"]:
                    why = "the lag at the reduced stencil is on the edge of the search window"
                elif abs(pred) < PF_MIN_V1011:
                    why = "no lag ratio: the two stencils have nearly the same predicted span"
                else:
                    rat_val = round(along / pred, 5)
                    lagc[pre + "lagc_ratio"] = rat_val
                    ratios_map[drop] = rat_val
            lagc[pre + "lagc_why_unavailable"] = why

    v11_lab, r11_lab = v11, _label_reason(v11, r11)
    v11g_lab, r11g_lab = v11g, _label_reason(v11g, r11g)

    v13c, r13c, lagc_applied, lagc_detail = v11g_lab, r11g_lab, False, None
    v13c_1r, r13c_1r, lagc_1r_detail = v11g_lab, r11g_lab, None
    if v11g_lab in DECISION_VERDICTS:
        assert lagc["lagc_stats_computed"], "x13c requires reduced-stencil stats whenever x11g decides"
        keep_2, why_2, lagc_detail = _apply_x13c_rule(ratios_map, limit=float(x13c_limit), require_both=True)
        lagc_applied = True
        if not keep_2:
            v13c, r13c = "ABSTAIN", why_2
        keep_1, why_1, lagc_1r_detail = _apply_x13c_rule(ratios_map, limit=float(x13c_limit), require_both=False)
        if not keep_1:
            v13c_1r, r13c_1r = "ABSTAIN", why_1

    row: dict[str, Any] = {
        "method": "round10_11_candidate_x13c",
        "noise_mode": noise_mode,
        "pitch_um": pitch,
        "exp1010_psdfb_verdict": str(rec["verdict"]),
        "exp1010_psdfb_reason": str(rec["reason"]),
        "evaluator_exception": ev_exc,
        "psd_input_singular_routed_n": int(psd_stats["input_singular_routed"]),
        "psd_backstop_exception_routed_n": int(psd_stats["backstop_exception_routed"]),
        "psd_committed_raised_n": int(psd_stats["committed_raised"]),
        "psd_fallback_used_n": int(psd_stats["fallback_used"]),
        "x11_verdict": v11_lab,
        "x11_reason": r11_lab,
        "x11g_verdict": v11g_lab,
        "x11g_reason": r11g_lab,
        "x13c_verdict": v13c,
        "x13c_reason": r13c,
        "lagc_guard_applied": lagc_applied,
        "lagc_detail": None if lagc_detail is None else json.dumps(lagc_detail, sort_keys=True),
        "x13c_oneratio_verdict": v13c_1r,
        "x13c_oneratio_reason": r13c_1r,
        "x13c_oneratio_n_formed_ratios": sum(1 for v in ratios_map.values() if v is not None),
        "x13c_oneratio_detail": None if lagc_1r_detail is None else json.dumps(lagc_1r_detail, sort_keys=True),
        "anchor_stage": bool(sh.get("anchor_stage_reached")),
        "anchor_outcome": pa.get("outcome"),
        "anchor_consistent": pa.get("consistent"),
        "anchor_unexpl_frac": pa.get("unexpl_frac"),
        "anchor_odd_corr": pa.get("odd_corr"),
        "anchor_direct_corr": pa.get("direct_bg_afinv_corr"),
        "anchor_z_obs_odd": pa.get("z_obs_odd"),
        "d_gate_um": d_gate,
        "d_gate_vx": None if d_gate is None else round(float(d_gate) / pitch, 4),
        "gate_below_one_voxel": None if d_gate is None else bool(float(d_gate) < float(gate_voxels) * pitch),
        "d_inv_med_norm_um": _round_opt(disp.get("inv_med_norm_um")),
        "d_inv_med_u_um": d_inv_u_r,
        "d_inv_med_v_um": d_inv_v_r,
        "d_fwd_med_norm_um": _round_opt(disp.get("fwd_med_norm_um")),
        "d_rel_med_norm_um": _round_opt(disp.get("rel_med_norm_um")),
        "d_fwd_fit_landmarks_um": _round_opt(fwd_fit),
        "lin_frob": sh.get("lin_frob"),
        "lin_bound_active": sh.get("linear_bound_active"),
        "cvq_available": sh.get("crossfit_available"),
        "cvq_pass": sh.get("rule_CVQ_pass"),
        "cvq_unexpl_frac": pq.get("unexpl_frac"),
        "cvq_odd_corr": pq.get("odd_corr"),
        "cvq_median_total_shift_um": pq.get("median_phys_total_shift_um"),
        "fold_fit_exceptions_n": len(fx),
        "fold_fit_exception_first": None if not fx else f"{fx[0]['where']}|{fx[0]['type']}|{fx[0]['message']}"[:200],
        "n_outer_stations": ps.get("n_outer_stations"),
        "w_hat": ps.get("w_hat"),
        "w_lo": ps.get("w_lo"),
        "w_hi": ps.get("w_hi"),
        "nu_outer_means_vx": nu_str,
        "bg_var_committed_over_calibrated": _round_opt(main_noise_diag.get("committed_inflation_factor")),
        "rho_hat": _round_opt(main_noise_diag.get("rho_hat")),
        "stencil_stats_computed": bool(reduced_stats.get("computed")),
        **lagc,
    }
    for k in (
        "error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um",
        "error_ci_low_um", "error_ci_high_um", "n_original_eligible", "n_final_fitted",
        "n_ray_continuity_kept", "lost_from_original_frac", "n_eff", "p_out_op_null",
        "corr_at_proposal", "corr_peak", "winning_channel",
    ):
        row[k] = rec.get(k)
    for drop in DROPS_V1011:
        pre = f"drop{drop}_"
        for k in ("n_outer", "reason", "w_hat", "anchor_consistent", "why_unavailable"):
            row[pre + k] = reduced_stats.get(pre + k)
        for k in ("inv_med_norm_um", "inv_med_u_um", "inv_med_v_um", "span_ratio", "along_rel", "span_pred"):
            row[pre + k] = _round_opt(reduced_stats.get(pre + k), 5)
        row[pre + "nu_outer_means_vx"] = (
            None if reduced_stats.get(pre + "nu_outer_means_vx") is None
            else "|".join(str(x) for x in reduced_stats[pre + "nu_outer_means_vx"])
        )

    if include_baseline_exp1010:
        # Open Decision 28: descriptive baseline `exp1010` (`FROZEN` noise) ALWAYS runs WITH `v1011` PSD fallback.
        base_rec = r10_11.evaluate_exp1010_with_psd_fallback_v1011(
            vol_sampler,
            surface_src_d0,
            surface_dst_d0,
            tgt_bool,
            proposal,
            surrogate_seed=int(surrogate_seed),
            src_buffered_mask=src_buffered_mask,
            dst_buffered_mask=dst_buffered_mask,
            n_null=int(n_null),
        )
        row["baseline_exp1010_verdict"] = str(base_rec["verdict"])
        row["baseline_exp1010_reason"] = str(base_rec["reason"])
        row["baseline_exp1010_error_estimate_um"] = base_rec.get("error_estimate_um")
        row["baseline_exp1010_nonrigid_ci_low_um"] = base_rec.get("nonrigid_orig_ci_low_um")
        row["baseline_exp1010_nonrigid_ci_high_um"] = base_rec.get("nonrigid_orig_ci_high_um")

    if include_pair_line_shadow:
        pl = compute_station_pair_line_shadow(vol_sampler, surface_src_d0, surface_dst_d0, tgt_bool, mode="along_normal")
        for k, v in pl.items():
            row[f"pl_{k}"] = v

    return row
