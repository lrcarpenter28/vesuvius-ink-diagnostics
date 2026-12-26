"""Note 017, step 3: the derived statistics and the candidate rules of Part D, as pure functions of one row of the Part D tables.

This file is fixed by digest in the design freeze before any world of 1069600|10696123 is drawn, so that what is computed from
the rows, and which rules are compared, cannot be shaped by the rows.  Nothing here reads a verdict of any arm.

Conventions.  Offsets of the stations from their surfaces: 0, 0.75, 1.75, 2.75 and 3.75 voxels, side A inward-to-outward by
-d along its normal and side B by +d.  A cross-sheet pair (i, j) is A(-d_i) against B(+d_j); its separation in depth is
S = sep_00 + d_i + d_j voxels.  Lags are in um in chart coordinates (u, v); "voxel" is the pitch of the volume.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

OFFSETS = (0.0, 0.75, 1.75, 2.75, 3.75)
DIAG = (0, 6, 12, 18, 24)  # the five pairs with d_i = d_j
MID_ADD_VX = 3.75  # d_A + d_B at the middle of the envelope
NULL_STAGE_REASONS = ("ABSTAIN_OUTWARD_NULL_NOT_REJECTED", "ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA", "ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY")

# (name, conditions): a scene-direction "passes" a candidate when every condition (statistic, side) holds: the statistic is available
# and lies on the named side of its cut.
CANDIDATES = (
    ("C1_arm_both_ratios_below", (("r_max", "below"),)),
    ("C2_arm_both_ratios_within", (("r_absmax", "below"),)),
    ("C3_arm_first_ratio_below", (("r1", "below"),)),
    ("C4_arm_line_intercept_at_least", (("arm_line_d_vx", "above"),)),
    ("C5_plane25_intercept_at_least", (("pl25_d0_vx", "above"),)),
    ("C6_plane25_zero_separation_share_at_least", (("zs25", "above"),)),
    ("C7_diag5_intercept_at_least", (("d5_d0_vx", "above"),)),
    ("C8_stack25_intercept_evidence_at_least", (("st_dint", "above"),)),
    ("C9_stack25_static_minus_oblique_at_least", (("st_sv", "above"),)),
    ("C10_stack5_intercept_evidence_at_least", (("sd_dint", "above"),)),
    ("C11_cross_minus_within_drift_at_most", (("drift_excess_um_per_vx", "below"),)),
    ("C12_plane25_intercept_and_drift_agreement", (("pl25_d0_vx", "above"), ("drift_excess_um_per_vx", "below"))),
    ("C13_stack25_free_intercept_at_least", (("st_free_d0_vx", "above"),)),
    ("C14_stack25_intercept_evidence_and_drift_agreement", (("st_dint", "above"), ("drift_excess_um_per_vx", "below"))),
)
# cuts that exist already: the arm's own limit of 0.25 on its ratios, and one voxel for the four-pair intercept of Note 015
FIXED_CUTS = {"C1_arm_both_ratios_below": (0.25,), "C2_arm_both_ratios_within": (0.25,), "C3_arm_first_ratio_below": (0.25,), "C4_arm_line_intercept_at_least": (1.0,)}
CUT_POPULATION_KIND = "K1_oblique_alone"  # the cuts of the levels below are read from the rows of this kind in the first half of the parents
NO_CORRESPONDENCE_KINDS = ("K0_unrelated", "K1_oblique_alone", "K6_static_common_alone")
REAL_SHIFT_KINDS = ("K2_shift_alone", "K3_shift_beside_static_common", "K4_shift_on_oblique", "K5_tilted_shift")
# levels: at level q a condition "above" takes the smallest cut that at most a share 1 - q of the cut population (rows where the statistic
# is available) exceeds, a condition "below" the largest cut that at most a share 1 - q of it lies under; at 1.0 no row of the cut
# population passes the condition
QUANTILE_CUTS = (0.90, 0.95, 0.99, 0.995, 0.999, 1.0)
# In a candidate with two conditions the condition on an anchored statistic is not cut on the oblique-alone rows: its cut is the value
# that a share ANCHOR_SHARE of the real-shift rows of ANCHOR_KINDS in the first half of the parents pass.  The other condition then
# takes, at level q, the cut at which at most a share 1 - q of the oblique-alone rows of the cut population pass BOTH conditions.
ANCHORED_STATISTICS = ("drift_excess_um_per_vx",)
ANCHOR_KINDS = ("K2_shift_alone", "K3_shift_beside_static_common", "K5_tilted_shift")
ANCHOR_SHARE = 0.95
OPEN_CUT = 1.0e300  # a cut that every available value passes: -OPEN_CUT for "above", +OPEN_CUT for "below"


def arr(s: Any) -> np.ndarray:
    return np.array([float(x) for x in str(s).split("|")], dtype=np.float64)


def lags(row: dict[str, Any], name: str) -> np.ndarray:
    return np.stack([arr(row[f"{name}_lag_u"]), arr(row[f"{name}_lag_v"])], axis=-1)


def edges(row: dict[str, Any], name: str) -> np.ndarray:
    return np.array([c == "1" for c in str(row[f"{name}_edge"])], dtype=bool)


def _lsq(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, float]:
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ coef
    return coef, float(np.sqrt(np.mean(np.sum(res * res, axis=1))))


def _num(x: Any) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def derive(row: dict[str, Any]) -> dict[str, Any]:
    """Every derived statistic of one scene-direction.  A statistic that cannot be formed is None."""
    out: dict[str, Any] = {}
    pitch, sep0 = float(row["pitch_um"]), float(row["sep_00_vx"])
    d = np.array(OFFSETS, dtype=np.float64)
    di, dj = np.repeat(d, 5), np.tile(d, 5)

    # --- the 25 cross-sheet lags: a plane lag = c + a d_A + b d_B, and what it leaves at zero separation
    L = lags(row, "x")
    ok = np.isfinite(L).all(axis=1) & ~edges(row, "x")
    out["x_usable"] = int(ok.sum())
    out["x_lag00_um"] = float(np.hypot(*L[0])) if ok[0] else None
    out["x_corr00"] = _num(arr(row["x_corr"])[0])
    out["x_corr_mean"] = float(np.nanmean(arr(row["x_corr"]))) if np.isfinite(arr(row["x_corr"])).any() else None
    g25 = None
    for k in ("pl25_d0_um", "pl25_d0_vx", "pl25_g_um_per_vx", "pl25_asym_um_per_vx", "pl25_rms_um", "pl25_mid_um", "zs25", "pl25_d0_u", "pl25_d0_v", "pl25_g_u", "pl25_g_v"):
        out[k] = None
    if int(ok.sum()) >= 6:
        coef, rms = _lsq(np.stack([np.ones(25), di, dj], axis=1)[ok], L[ok])
        c, a, b = coef
        g25 = 0.5 * (a + b)
        d0 = c - g25 * sep0
        mid = c + g25 * MID_ADD_VX
        out.update({"pl25_d0_um": float(np.hypot(*d0)), "pl25_d0_vx": float(np.hypot(*d0)) / pitch, "pl25_g_um_per_vx": float(np.hypot(*g25)), "pl25_asym_um_per_vx": float(np.hypot(*(a - b))),
                    "pl25_rms_um": rms, "pl25_mid_um": float(np.hypot(*mid)), "pl25_d0_u": float(d0[0]), "pl25_d0_v": float(d0[1]), "pl25_g_u": float(g25[0]), "pl25_g_v": float(g25[1])})
        m2 = float(mid @ mid)
        out["zs25"] = float(d0 @ mid) / m2 if m2 >= 0.25 else None

    # --- the five pairs with equal offsets: a line lag = c + g S
    for k in ("d5_d0_um", "d5_d0_vx", "d5_g_um_per_vx", "zs5"):
        out[k] = None
    okd = ok[list(DIAG)]
    if int(okd.sum()) >= 3:
        S = sep0 + 2.0 * d
        coef, _ = _lsq(np.stack([np.ones(5), S], axis=1)[okd], L[list(DIAG)][okd])
        d0, g5 = coef
        mid = d0 + g5 * (sep0 + MID_ADD_VX)
        out.update({"d5_d0_um": float(np.hypot(*d0)), "d5_d0_vx": float(np.hypot(*d0)) / pitch, "d5_g_um_per_vx": float(np.hypot(*g5))})
        m2 = float(mid @ mid)
        out["zs5"] = float(d0 @ mid) / m2 if m2 >= 0.25 else None

    # --- within a side: A(0) against A(-d) and B(0) against B(+d); a line through the origin, lag = w d
    w = {}
    for side in ("wa", "wb"):
        W = lags(row, side)
        okw = np.isfinite(W).all(axis=1) & ~edges(row, side)
        w[side] = (W[okw] * d[1:][okw][:, None]).sum(axis=0) / float((d[1:][okw] ** 2).sum()) if int(okw.sum()) >= 2 else None
        cw = arr(row[f"{side}_corr"])
        out[f"{side}_corr_375"] = _num(cw[3])
        out[f"{side}_lag_375_um"] = float(np.hypot(*W[3])) if okw[3] else None
    out["w_drift_um_per_vx"] = out["w_inconsistency_um_per_vx"] = out["dilution"] = out["drift_excess_um_per_vx"] = None
    if w["wa"] is not None and w["wb"] is not None:
        drift = 0.5 * (w["wb"] - w["wa"])  # a texture that moves by t per voxel of depth gives w_A = -t and w_B = +t
        out["w_drift_um_per_vx"] = float(np.hypot(*drift))
        out["w_inconsistency_um_per_vx"] = float(np.hypot(*(w["wa"] + w["wb"])))
        if g25 is not None:
            # what the cross-sheet lag gains per voxel of separation beyond what the lag inside a side gains per voxel of depth
            out["drift_excess_um_per_vx"] = float(np.hypot(*(g25 - drift)))
            if float(g25 @ g25) >= 0.0625:
                out["dilution"] = float(drift @ g25) / float(g25 @ g25)
    cs = [c for c in (out["wa_corr_375"], out["wb_corr_375"]) if c is not None]
    out["w_coherence_375"] = min(cs) if cs else None

    # --- differenced fields: A(0) - A(-d_i) against B(+d_j) - B(0), i, j = 1..4; what is fixed inside a side cancels
    M = lags(row, "dx")
    q = arr(row["dx_corr"])
    okx = np.isfinite(M).all(axis=1) & ~edges(row, "dx")
    Sx = sep0 + 0.5 * (np.repeat(d[1:], 4) + np.tile(d[1:], 4))
    for k in ("dx_e_um", "dx_h_um_per_vx", "dx_rms_um", "dx_minus_x_slope_um_per_vx"):
        out[k] = None
    if int(okx.sum()) >= 4:
        coef, rms = _lsq(np.stack([np.ones(16), Sx], axis=1)[okx], M[okx])
        e, h = coef
        out.update({"dx_e_um": float(np.hypot(*e)), "dx_h_um_per_vx": float(np.hypot(*h)), "dx_rms_um": rms})
        if g25 is not None:
            out["dx_minus_x_slope_um_per_vx"] = float(np.hypot(*(h - g25)))
    out["dx_corr_44"] = _num(q[15])
    out["dx_corr_max"] = float(np.nanmax(q)) if np.isfinite(q).any() else None
    out["dx_lag44_um"] = float(np.hypot(*M[15])) if okx[15] else None

    # --- the target disc in halves, at the pairs (0,0), (1.75,1.75), (3.75,3.75): how far the halves disagree
    H = lags(row, "hx").reshape(3, 4, 2)
    okh = (np.isfinite(H).all(axis=2) & ~edges(row, "hx").reshape(3, 4))
    for k, tag in enumerate(("00", "22", "44")):
        pts = H[k][okh[k]]
        out[f"hx_spread_{tag}_um"] = float(max(np.hypot(*(p - r)) for p in pts for r in pts)) if len(pts) >= 2 else None
        out[f"hx_usable_{tag}"] = int(len(pts))

    # --- the stack of the correlation grids over station pairs (computed in the run): static, oblique and free models
    for pre in ("st", "sd"):
        ps, po, pf = _num(row.get(f"{pre}_static_p")), _num(row.get(f"{pre}_obl_p")), _num(row.get(f"{pre}_free_p"))
        have = ps is not None and po is not None and pf is not None
        out[f"{pre}_dint"] = (pf - po) if have else None
        out[f"{pre}_dslope"] = (pf - ps) if have else None
        out[f"{pre}_sv"] = (ps - po) if have else None
        out[f"{pre}_free_p"] = pf
        out[f"{pre}_free_d0_vx"] = float(math.hypot(float(row[f"{pre}_free_d0u"]), float(row[f"{pre}_free_d0v"]))) / pitch if have else None
        out[f"{pre}_free_g_um_per_vx"] = float(math.hypot(float(row[f"{pre}_free_gu"]), float(row[f"{pre}_free_gv"]))) if have else None
        out[f"{pre}_static_vx"] = float(math.hypot(float(row[f"{pre}_static_u"]), float(row[f"{pre}_static_v"]))) / pitch if have else None
        out[f"{pre}_obl_g_um_per_vx"] = float(math.hypot(float(row[f"{pre}_obl_gu"]), float(row[f"{pre}_obl_gv"]))) if have else None

    # --- the committed arm's lag statistics (two surrogates, anchor-stage policy; no verdict is read)
    r1, r2 = _num(row.get("arm_drop1_lagc_ratio")), _num(row.get("arm_drop2_lagc_ratio"))
    out["r1"], out["r2"] = r1, r2
    out["ratios_formed"] = int(r1 is not None) + int(r2 is not None)
    out["r_max"] = max(r1, r2) if (r1 is not None and r2 is not None) else None
    out["r_min"] = min(r1, r2) if (r1 is not None and r2 is not None) else None
    out["r_absmax"] = max(abs(r1), abs(r2)) if (r1 is not None and r2 is not None) else None
    out["arm_line_d_vx"] = _num(row.get("arm_pl_d_norm_vx"))
    out["arm_line_g_um_per_vx"] = _num(row.get("arm_pl_g_norm_um_per_vx"))
    out["arm_lagc_um"] = _num(row.get("arm_lagc_norm_um"))
    out["arm_anchor_stage"] = bool(row.get("arm_anchor_stage"))
    out["arm_all_gates_before_the_null_passed"] = bool(row.get("arm_exp1010_psdfb_reason") in NULL_STAGE_REASONS)
    out["arm_gate_at_least_one_voxel"] = (None if row.get("arm_gate_below_one_voxel") is None else (not bool(row.get("arm_gate_below_one_voxel"))))
    return out


def passes(value: Any, direction: str, cut: float) -> bool:
    """One condition.  An unavailable statistic never passes.  "below" is strict, "above" includes the cut."""
    v = _num(value)
    if v is None:
        return False
    return v < cut if direction == "below" else v >= cut


def passes_all(derived: dict[str, Any], conditions: Any, cuts: Any) -> bool:
    """A candidate: every condition must hold."""
    return all(passes(derived.get(stat), side, float(cut)) for (stat, side), cut in zip(conditions, cuts))


def level_cut(values: Any, side: str, q: float, n_population: Optional[int] = None) -> Optional[float]:
    """The cut of one condition at level q, from the available values of the cut population (see QUANTILE_CUTS).

    With `n_population`, `values` are those of the rows of the cut population that pass the other, anchored condition, and
    `n_population` counts the whole cut population: the cut then lets at most a share 1 - q of the whole population pass both."""
    v = np.sort(np.array([x for x in (_num(t) for t in values) if x is not None], dtype=np.float64))
    n = int(v.size)
    n_pop = n if n_population is None else int(n_population)
    if n_pop == 0:
        return None
    k = int(math.floor((1.0 - float(q)) * n_pop + 1e-9))  # how many rows of the cut population may pass
    if k >= n:  # every row in `values` may pass
        return -OPEN_CUT if side == "above" else OPEN_CUT
    if side == "above":  # passing is v >= cut: the cut lies just above the (k+1)-th largest value
        return float(np.nextafter(v[n - 1 - k], np.inf))
    return float(v[k])  # passing is v < cut: the cut is the (k+1)-th smallest value


def anchor_cut(values: Any, side: str, share: float) -> Optional[float]:
    """The cut of one condition that a share `share` of the available values pass (rounded up to a whole row)."""
    v = np.sort(np.array([x for x in (_num(t) for t in values) if x is not None], dtype=np.float64))
    n = int(v.size)
    if n == 0:
        return None
    m = max(1, min(n, int(math.ceil(float(share) * n - 1e-9))))  # how many rows must pass
    if side == "below":  # passing is v < cut: the cut lies just above the m-th smallest value
        return float(np.nextafter(v[m - 1], np.inf))
    return float(v[n - m])  # passing is v >= cut: the cut is the m-th largest value


def one_sided_upper_95(k: int, n: int) -> Optional[float]:
    """Clopper-Pearson one-sided 95 % upper bound for k of n."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    from scipy import stats

    return float(stats.beta.ppf(0.95, k + 1, n - k))


def frac(k: int, n: int) -> Optional[float]:
    """Three places, half rounded up, from the two counts."""
    if n <= 0:
        return None
    return math.floor(1000.0 * k / n + 0.5) / 1000.0
