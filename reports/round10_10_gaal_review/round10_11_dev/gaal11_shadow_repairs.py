"""Round 10.11 dev prototype: a CROSS-VALIDATED physical anchor and a LINEAR-BOUND flag for `exp1010`.

WHAT IS WRONG WITH THE COMMITTED ANCHOR (first-round finding, restated as a mechanism)
`check_physical_anchor_total_map_consistency` asks whether the six-parameter map `F` explains the odd
difference between the two demixed layers.  But `F` was FITTED on those same landmarks, and the fit minimises
the very residual the anchor then inspects: to first order the fit regresses the odd difference on six
gradient fields of the source layer.  With `p = 6` free parameters and only a few tens of independent
samples inside a `95 um` disk, an in-sample explained fraction of `0.45` (the committed gate) is reached by
chance alone at a rate of a few percent, and much more often when landmark retention is low.  That is the
profile of the three false SUPPORTs found in the first round (retention `0.54 - 0.64`, a fitted area change
of `8 - 23 %`, the common field carrying the direct correlation).

THE REPAIR PROTOTYPED HERE
The same question is asked OUT OF SAMPLE.  The original landmarks are divided into four quadrants through
their centroid, with a guard band along both split lines.  For each quadrant the committed fit is re-run on
the landmarks of the OTHER three quadrants only, and the held-out quadrant is scored with that map.  The
committed anchor arithmetic and the committed thresholds are then applied once, over the four held-out
quadrants together (every landmark scored with a map that was fitted without it).  Nothing is tuned: there
is no new threshold.

  rule `CVQ` (primary)   all four leave-one-quadrant-out fits are valid AND the pooled held-out anchor is
                         CONSISTENT under the committed thresholds and support rules.

DESIGN HISTORY (kept because the order of events matters)
  v1  two half-disk folds per axis, rule `CVA2` (pooled held-out anchor CONSISTENT for both axes), fixed
      before any result.  Its first run, on one replay world, showed the held-out statistic rejecting the
      overfitted maps decisively (unexplained fraction `2 - 4` against `0.37` in-sample) and also showed
      that it is not usable: half of a patchy disk often falls below the committed 64-voter floor, so one
      of the four fits was invalid on most rows and 7 of 8 correct decisions were lost.
  v2  leave-one-quadrant-out (this file), fixed after that single replay world and before any other world
      was run and before any fresh entropy was drawn.  The change answers a support problem; the gate
      values are still the committed ones.  The v1 half-split statistics can still be computed and
      reported as secondary rules (`CVA1`, `CVA2`, `CVF4`) so that the comparison stays visible.
  v2.1  after the first replay of a whole first-round block (Block T, old worlds) and before any fresh
      entropy was drawn.  That replay died on an `AssertionError` raised INSIDE THE COMMITTED fit
      (`loewner_psd_upper_envelope`, numeric tolerance on the interval's covariance envelope) while fitting
      one fold.  Two changes, neither of which touches the rule: (i) an exception in a fold fit is caught
      and the fold counts as invalid, so the shadow abstains (fail closed) and the event is recorded;
      (ii) the secondary half-split statistics are computed only on request (`secondary=True`), because
      they double the cost and decide nothing.

LINEAR-BOUND FLAG
`_fast_constrained_affine_fit` rescales the linear part whenever its Frobenius norm exceeds `0.28`.  A map
that ends on that bound is a truncated map, and its interval cannot be trusted (first round: 37 of 115
intervals missed under `16 - 30 deg` rotations).  The flag reports it; the shadow arm abstains on it.

THE SHADOW ARM `exp1011_shadow`
`verdict = exp1010 verdict`, except that a SUPPORT / CONTRADICT becomes ABSTAIN when the fit ended on the
linear bound or when the cross-validated anchor is not CONSISTENT (or could not be evaluated).  It can only
remove decisions.  The frozen evaluator is not modified: two of its internal calls are wrapped in-process so
that the wrapper receives exactly the arrays the frozen code computed.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

import gaal11_common as C  # noqa: F401  (path setup)

import vesuvius_lab.round10_10_registration as R10
import vesuvius_lab.round10_8_registration as R8

SPEC: dict[str, Any] = {
    "spec_id": "gaal_exp1011_shadow_v2p1",
    "split_through": "centroid of the original eligible landmarks (`uv_origin_phys`)",
    "guard_halfwidth_pitches": 1.25,  # landmarks closer than this to a split line belong to no quadrant / half
    "fold_fit": "committed `_compute_common_coord_dual_channel_fit_and_ci_v108`, target restricted to the training landmarks, n_boot = 0",
    "quadrant_training_set": "landmarks at least one guard half-width on the far side of either split line (the other three quadrants)",
    "anchor_thresholds": "committed `FROZEN_ROUND10_10_CONFIG` values, unchanged",
    "pooled_min_joint_pixels": "committed (64), with the committed strict majority, over the held-out landmarks together",
    "primary_rule": "CVQ: four valid leave-one-quadrant-out fits AND pooled held-out anchor CONSISTENT",
    "secondary_rules": (
        "CVA1: pooled held-out anchor CONSISTENT for the two half-disk folds split along u",
        "CVA2: the same for the u-split AND the v-split",
        "CVF4: committed anchor CONSISTENT on each of the four held-out half-disks (support floor 32)",
    ),
    "split_axes": ("u", "v"),
    "per_fold_min_joint_pixels": 32,  # secondary rule CVF4 only: half of the committed 64
    "linear_bound_frobenius": 0.28,  # `max_lin_frob` default of `_fast_constrained_affine_fit`
    "linear_bound_tolerance": 1e-9,
    "linear_bound_near_fraction": 0.90,  # telemetry only: `lin_frob >= 0.9 * 0.28`
    "shadow_rule": "a signed exp1010 decision is kept only if the fit did not end on the linear bound and the primary rule passes",
    "fold_fit_exception_policy": "any exception raised by a fold fit makes that fold invalid (fail closed); the event is recorded",
    "secondary_half_splits_computed": "only when requested (`secondary=True`); they never enter the verdict",
}

_FROZEN_INNER = R10._evaluate_m3_profile_inner_on_demixed
_FROZEN_ANCHOR = R10.check_physical_anchor_total_map_consistency
CAPTURE: dict[str, Any] = {}


def _tap_inner(*args: Any, **kwargs: Any) -> dict[str, Any]:
    out = _FROZEN_INNER(*args, **kwargs)
    CAPTURE["inner_args"], CAPTURE["inner_kwargs"], CAPTURE["inner_out"] = args, kwargs, out
    return out


def _tap_anchor(*args: Any, **kwargs: Any) -> dict[str, Any]:
    out = _FROZEN_ANCHOR(*args, **kwargs)
    CAPTURE["anchor_args"], CAPTURE["anchor_kwargs"], CAPTURE["anchor_out"] = args, kwargs, out
    return out


def install_tap() -> None:
    """Wrap the two internal calls (this process only).  The wrappers return the frozen results untouched."""
    R10._evaluate_m3_profile_inner_on_demixed = _tap_inner
    R10.check_physical_anchor_total_map_consistency = _tap_anchor


def remove_tap() -> None:
    R10._evaluate_m3_profile_inner_on_demixed = _FROZEN_INNER
    R10.check_physical_anchor_total_map_consistency = _FROZEN_ANCHOR


def anchor_piecewise(
    la_demix: np.ndarray,
    lb_demix: np.ndarray,
    ma_use: np.ndarray,
    mb_use: np.ndarray,
    src_surf: Any,
    dst_surf: Any,
    proposal: Any,
    dst_rc_perp: tuple,
    pieces: Sequence[tuple[np.ndarray, np.ndarray]],
    n_original_eligible: int,
    uv_origin_phys: np.ndarray,
    uv_scale_phys: float,
    bg_var_demix: float,
    *,
    lambda_par_vx: float = 0.0,
    smooth_sigma_px: float = 1.15,
    min_joint_pixels: int = 64,
    cfg: Mapping[str, Any] = R10.FROZEN_ROUND10_10_CONFIG,
) -> dict[str, Any]:
    """The committed anchor arithmetic, line for line, except that the map may differ between landmark sets.

    `pieces` is a sequence of `(landmark_mask, theta_phys)` with disjoint masks.  With a single piece
    `(orig_elig_geom_mask, theta_phys)` the result is identical to the committed function (asserted on every
    evaluation by `shadow_from_capture`).
    """
    n_orig = int(n_original_eligible)
    uv_orig = np.asarray(uv_origin_phys, dtype=np.float64).ravel()
    s_uv = max(float(uv_scale_phys), 1e-6)
    A_P = np.asarray(proposal.affine_A, dtype=np.float64)
    t_P = np.asarray(proposal.trans_um, dtype=np.float64).ravel()
    maps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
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
            return {"checked": False, "consistent": False, "outcome": "DEGENERATE_OR_NONINVERTIBLE_TOTAL_MAP",
                    "det_F": None if not np.isfinite(det_F) else round(det_F, 6), "cond_F": None, "n_anchor_orig": 0, "n_original_eligible": n_orig}
        cond_F = float(np.linalg.cond(A_F))
        if (not np.isfinite(cond_F)) or cond_F >= float(cfg["physical_anchor_max_cond_F"]):
            return {"checked": False, "consistent": False, "outcome": "DEGENERATE_OR_NONINVERTIBLE_TOTAL_MAP",
                    "det_F": round(det_F, 6), "cond_F": None if not np.isfinite(cond_F) else round(cond_F, 6), "n_anchor_orig": 0, "n_original_eligible": n_orig}
        mk = np.asarray(mask_k, dtype=bool)
        assert not np.any(union & mk), "pieces must be disjoint"
        union |= mk
        maps.append((mk, np.linalg.inv(A_F), t_F))
        dets.append(det_F)
        conds.append(cond_F)
    det_rep = round(dets[0], 6) if len(dets) == 1 else round(float(min(dets)), 6)
    cond_rep = round(conds[0], 6) if len(conds) == 1 else round(float(max(conds)), 6)

    rr_p, cc_p, ok_p = dst_rc_perp
    m_base = union & np.asarray(ma_use, dtype=bool) & np.asarray(ok_p, dtype=bool)
    v_b_perp, ok_uv_g = R10._bilinear_map_array_at_rc_b(
        dst_surf.uv_coords_um, dst_surf.valid_mask & np.asarray(mb_use, dtype=bool), rr_p, cc_p, ok_p, m_base
    )
    lb_at_g, ok_lb_g = R10._bilinear_map_array_at_rc_b(lb_demix, np.asarray(mb_use, dtype=bool), rr_p, cc_p, ok_p, m_base)
    m_cand = m_base & ok_uv_g & ok_lb_g & np.isfinite(la_demix) & np.isfinite(lb_at_g)
    n_cand = int(np.count_nonzero(m_cand))
    if n_cand < int(min_joint_pixels) or (not R10.strict_majority_ok(n_cand, n_orig)):
        return {"checked": False, "consistent": False, "outcome": "UNCHECKED_INSUFFICIENT_ANCHOR_SUPPORT",
                "det_F": det_rep, "cond_F": cond_rep, "n_anchor_orig": n_cand, "n_original_eligible": n_orig}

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
    la_finv_v, ok_finv = R10._fast_bilinear_sample_single(np.where(ma_use, la_demix, 0.0), np.asarray(ma_use, dtype=bool), rr_a, cc_a)
    m_both = np.zeros_like(m_cand, dtype=bool)
    m_both[ay[ok_finv], ax[ok_finv]] = True
    n_both = int(np.count_nonzero(m_both))
    if n_both < int(min_joint_pixels) or (not R10.strict_majority_ok(n_both, n_orig)):
        return {"checked": False, "consistent": False, "outcome": "UNCHECKED_INSUFFICIENT_ANCHOR_SUPPORT",
                "det_F": det_rep, "cond_F": cond_rep, "n_anchor_orig": n_both, "n_original_eligible": n_orig}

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
        return {"checked": True, "consistent": False, "outcome": "WEAK_OR_NOISE_ONLY_PHYSICAL_DIFFERENCE_IDENTITY_CLOSED",
                "det_F": det_rep, "cond_F": cond_rep, "n_anchor_orig": n_both, "n_original_eligible": n_orig,
                "z_obs_odd": round(z_obs, 4), "odd_corr": None, "unexpl_frac": None, "direct_bg_afinv_corr": None}

    var_res = float(np.var(rv))
    var_sig = max(var_obs - v_n_obs, 1e-12)
    unexpl = max(0.0, var_res - v_n_obs) / var_sig
    oc, pc = ov - float(np.mean(ov)), pv - float(np.mean(pv))
    p_std = float(np.std(pc))
    if p_std < math.sqrt(0.15 * v_n_obs):
        odd_corr = 0.0
    else:
        odd_corr = float(np.mean(oc * pc)) / max(float(np.std(oc)) * p_std, 1e-12)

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
        "median_phys_total_shift_um": round(float(np.median(np.linalg.norm(q_a[ok_finv] - src_surf.uv_coords_um[ay[ok_finv], ax[ok_finv]], axis=-1))), 4),
    }


def _lin_frob(theta: np.ndarray, uv_scale: float) -> float:
    return float(np.linalg.norm(np.asarray(theta, dtype=np.float64).ravel()[2:] / max(float(uv_scale), 1e-6)))


def _disp(theta: np.ndarray, un: np.ndarray) -> np.ndarray:
    th = np.asarray(theta, dtype=np.float64).ravel()
    return np.stack([th[0] + th[2] * un[:, 0] + th[3] * un[:, 1], th[1] + th[4] * un[:, 0] + th[5] * un[:, 1]], axis=1)


_PICK = ("checked", "consistent", "outcome", "z_obs_odd", "odd_corr", "unexpl_frac", "direct_bg_afinv_corr", "median_phys_total_shift_um", "det_F", "cond_F", "n_anchor_orig", "n_original_eligible")


def _pick(d: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    return None if d is None else {k: d.get(k) for k in _PICK}


def _fold_fit(where: str, log: list, cv: Any, s_src: Any, s_dst: Any, tgt: np.ndarray, proposal: Any, ma_use: Any, mb_use: Any, lm: Mapping[str, Any], **kw: Any) -> dict[str, Any]:
    """The committed fit on a subset of landmarks.  Any exception makes the fold invalid (fail closed) and is logged."""
    try:
        return R8._compute_common_coord_dual_channel_fit_and_ci_v108(cv, s_src, s_dst, tgt, proposal, ma_use, mb_use, lm, **kw)
    except Exception as exc:  # noqa: BLE001  (includes the committed numeric `assert`s and RuntimeWarnings raised as errors)
        log.append({"where": where, "type": type(exc).__name__, "message": str(exc)[:240]})
        return {"valid": False, "reason": f"FOLD_FIT_EXCEPTION_{type(exc).__name__}"}


def shadow_from_capture(rec: Mapping[str, Any], cap: Mapping[str, Any], spec: Mapping[str, Any] = SPEC, *, secondary: bool = False) -> dict[str, Any]:
    """Compute the `exp1011_shadow` record for one evaluation from what the tap captured."""
    v0 = str(rec["verdict"])
    out: dict[str, Any] = {
        "spec_id": spec["spec_id"],
        "exp1010_verdict": v0,
        "exp1010_reason": str(rec["reason"]),
        "anchor_stage_reached": bool("anchor_args" in cap),
        "verdict": v0,
        "reason": str(rec["reason"]),
        "decision_removed": False,
    }
    if "anchor_args" not in cap:
        assert v0 == "ABSTAIN", "a signed exp1010 decision always passes through the anchor"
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

    # (1) the re-implementation must reproduce the committed function exactly when given one map
    same = anchor_piecewise(la, lb, ma_a, mb_a, s_src_a, s_dst_a, prop_a, dst_rc_perp, [(orig_geom, th_full)], int(n_orig), uv_o, uv_s, bgv, **akw)
    assert same == frozen_anchor, f"piecewise anchor does not reproduce the committed anchor: {same} vs {frozen_anchor}"

    # (2) linear-bound flag on the map the anchor and the verdict used
    lf = _lin_frob(th_full, uv_s)
    lf_fit = float(fit["win"]["aff"]["lin_frob"])
    assert abs(lf - lf_fit) < 1e-9
    cap_v = float(spec["linear_bound_frobenius"])
    out["lin_frob"] = round(lf, 6)
    out["linear_bound_active"] = bool(lf >= cap_v - float(spec["linear_bound_tolerance"]))
    out["linear_bound_near"] = bool(lf >= float(spec["linear_bound_near_fraction"]) * cap_v)
    out["insample_anchor"] = _pick(frozen_anchor)
    out["n_eff_fit"] = None if fit.get("n_eff") is None else round(float(fit["n_eff"]), 3)

    # (3) SECONDARY (design v1, on request only): two half-disk folds per split axis
    uv = np.asarray(s_src.uv_coords_um, dtype=np.float64)
    pitch = float(s_src.sample_pitch_um)
    g = float(spec["guard_halfwidth_pitches"]) * pitch
    un_orig = (uv[orig_mask] - uv_o) / max(uv_s, 1e-6)
    n_fold_ok = 0
    n_fold_consistent = 0
    pooled_ok: dict[str, bool] = {}
    exc_log: list[dict[str, Any]] = []
    out["fold_fit_exceptions"] = exc_log
    for ax_i, ax_name in enumerate(spec["split_axes"] if secondary else ()):
        d = uv[..., ax_i] - uv_o[ax_i]
        halves = (d <= -g, d >= g)
        thetas: list[Optional[np.ndarray]] = [None, None]
        fold_recs: list[dict[str, Any]] = []
        for k in (0, 1):
            train, test = halves[k], halves[1 - k]
            lm_k = dict(frozen_lm)
            lm_k["orig_eligible_mask_2d"] = orig_mask & train
            lm_k["n_original_eligible"] = int(np.count_nonzero(orig_mask & train))
            fit_k = _fold_fit(
                f"half_{ax_name}_train_{('low', 'high')[k]}", exc_log,
                cv, s_src, s_dst, np.asarray(target_mask, dtype=bool) & train, proposal, ma_use, mb_use, lm_k,
                ci_seed=seed + 1000003 * (1 + k + 2 * ax_i), direct_sign_src=direct_src, n_boot=0,
            )
            fr: dict[str, Any] = {
                "train_half": ("low", "high")[k],
                "n_train_original": lm_k["n_original_eligible"],
                "n_test_original": int(np.count_nonzero(orig_mask & test)),
                "fit_valid": bool(fit_k.get("valid", False)),
                "fit_reason": None if fit_k.get("valid", False) else str(fit_k.get("reason")),
            }
            if fit_k.get("valid", False):
                th_k = np.asarray(fit_k["theta_phys"], dtype=np.float64).copy()
                thetas[k] = th_k
                fr["n_train_fitted"] = int(fit_k["n_final_fitted"])
                fr["winning_channel"] = str(fit_k["winning_channel"])
                fr["lin_frob"] = round(_lin_frob(th_k, uv_s), 6)
                fr["error_estimate_um"] = round(float(fit_k["error_estimate_um"]), 4)
                a_k = _FROZEN_ANCHOR(
                    la, lb, ma_a, mb_a, s_src_a, s_dst_a, prop_a, dst_rc_perp, orig_geom & test, fr["n_test_original"], th_k, uv_o, uv_s, bgv,
                    **{**akw, "min_joint_pixels": int(spec["per_fold_min_joint_pixels"])},
                )
                fr["heldout_anchor"] = _pick(a_k)
                n_fold_ok += 1
                n_fold_consistent += int(bool(a_k.get("consistent", False)))
            fold_recs.append(fr)
        ax_rec: dict[str, Any] = {"folds": fold_recs, "both_fold_fits_valid": bool(thetas[0] is not None and thetas[1] is not None)}
        if ax_rec["both_fold_fits_valid"]:
            pieces = [(orig_geom & halves[1], thetas[0]), (orig_geom & halves[0], thetas[1])]
            n_pool = int(np.count_nonzero(orig_mask & (halves[0] | halves[1])))
            pooled = anchor_piecewise(la, lb, ma_a, mb_a, s_src_a, s_dst_a, prop_a, dst_rc_perp, pieces, n_pool, uv_o, uv_s, bgv, **akw)
            ax_rec["pooled_heldout_anchor"] = _pick(pooled)
            ax_rec["fold_map_disagreement_median_um"] = round(float(np.median(np.linalg.norm(_disp(thetas[0], un_orig) - _disp(thetas[1], un_orig), axis=1))), 4)
            ax_rec["fold_vs_full_map_disagreement_median_um"] = round(float(max(
                np.median(np.linalg.norm(_disp(thetas[k], un_orig) - _disp(th_full, un_orig), axis=1)) for k in (0, 1))), 4)
            pooled_ok[ax_name] = bool(pooled.get("checked", False) and pooled.get("consistent", False))
        else:
            ax_rec["pooled_heldout_anchor"] = None
            pooled_ok[ax_name] = False
        out[f"split_{ax_name}"] = ax_rec

    if secondary:
        out["n_fold_fits_valid"] = n_fold_ok
        out["n_folds_heldout_consistent"] = n_fold_consistent
        out["rule_CVA1_pass"] = bool(pooled_ok.get("u", False))
        out["rule_CVA2_pass"] = bool(all(pooled_ok.get(a, False) for a in spec["split_axes"]))
        out["rule_CVF4_pass"] = bool(n_fold_ok == 4 and n_fold_consistent == 4)

    # (4) PRIMARY: leave-one-quadrant-out, pooled over the four held-out quadrants
    du, dv = uv[..., 0] - uv_o[0], uv[..., 1] - uv_o[1]
    q_recs: list[dict[str, Any]] = []
    q_pieces: list[tuple[np.ndarray, np.ndarray]] = []
    q_union = np.zeros(orig_mask.shape, dtype=bool)
    q_thetas: list[np.ndarray] = []
    for qi, (su, sv) in enumerate(((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))):
        test = (su * du >= g) & (sv * dv >= g)
        train = (su * du <= -g) | (sv * dv <= -g)
        assert not np.any(test & train)
        lm_q = dict(frozen_lm)
        lm_q["orig_eligible_mask_2d"] = orig_mask & train
        lm_q["n_original_eligible"] = int(np.count_nonzero(orig_mask & train))
        fit_q = _fold_fit(
            "loqo_heldout_" + ("+" if su > 0 else "-") + ("+" if sv > 0 else "-"), exc_log,
            cv, s_src, s_dst, np.asarray(target_mask, dtype=bool) & train, proposal, ma_use, mb_use, lm_q,
            ci_seed=seed + 1000003 * (5 + qi), direct_sign_src=direct_src, n_boot=0,
        )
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
            qr["vs_full_map_disagreement_median_um"] = round(float(np.median(np.linalg.norm(_disp(th_q, un_orig) - _disp(th_full, un_orig), axis=1))), 4)
            q_pieces.append((orig_geom & test, th_q))
            q_thetas.append(th_q)
        q_union |= test
        q_recs.append(qr)
    loqo: dict[str, Any] = {"folds": q_recs, "n_fits_valid": len(q_pieces), "n_heldout_original": int(np.count_nonzero(orig_mask & q_union))}
    if len(q_pieces) == 4:
        pooled_q = anchor_piecewise(la, lb, ma_a, mb_a, s_src_a, s_dst_a, prop_a, dst_rc_perp, q_pieces, loqo["n_heldout_original"], uv_o, uv_s, bgv, **akw)
        loqo["pooled_heldout_anchor"] = _pick(pooled_q)
        loqo["fold_vs_full_map_disagreement_max_um"] = max(float(q["vs_full_map_disagreement_median_um"]) for q in q_recs)
        loqo["fold_lin_frob_max"] = max(float(q["lin_frob"]) for q in q_recs)
        cvq = bool(pooled_q.get("checked", False) and pooled_q.get("consistent", False))
    else:
        loqo["pooled_heldout_anchor"] = None
        cvq = False
    out["loqo"] = loqo
    out["crossfit_available"] = bool(len(q_pieces) == 4)
    out["rule_CVQ_pass"] = cvq

    if v0 in ("SUPPORT", "CONTRADICT"):
        if out["linear_bound_active"]:
            out["verdict"], out["reason"], out["decision_removed"] = "ABSTAIN", "ABSTAIN_FIT_ENDED_ON_LINEAR_BOUND", True
        elif not out["crossfit_available"]:
            out["verdict"], out["reason"], out["decision_removed"] = "ABSTAIN", "ABSTAIN_PHYSICAL_ANCHOR_CROSSFIT_UNAVAILABLE", True
        elif not out["rule_CVQ_pass"]:
            out["verdict"], out["reason"], out["decision_removed"] = "ABSTAIN", "ABSTAIN_PHYSICAL_ANCHOR_NOT_CROSS_VALIDATED", True
    return out


def evaluate_exp1010_with_shadow(vs: Any, sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, *, secondary: bool = False, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the frozen `exp1010` evaluator (tap installed) and derive the `exp1011_shadow` record."""
    assert R10._evaluate_m3_profile_inner_on_demixed is _tap_inner and R10.check_physical_anchor_total_map_consistency is _tap_anchor, "install_tap() first"
    CAPTURE.clear()
    rec = R10.evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop, **kw)
    sh = shadow_from_capture(rec, CAPTURE, secondary=secondary)
    CAPTURE.clear()
    return rec, sh
