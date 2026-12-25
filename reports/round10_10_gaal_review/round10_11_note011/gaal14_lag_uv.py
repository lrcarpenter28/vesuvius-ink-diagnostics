"""Layer `x13c`: the lag test of `x13b` (Note 009), with the lag measured in the charts' own physical coordinates.

WHY A THIRD DESIGN
`x13b` (`gaal13_lag.py`, frozen) compares pixel `(i, j)` of the demixed image of side A with pixel
`(i + lag_v / pitch, j + lag_u / pitch)` of the demixed image of side B.  That is the same place on the papyrus only
when the two charts are sampled alike.  In cells 2 and 3 of the committed paper design the destination chart is
sampled `1.08` times coarser; at the chart centre the two arrays are then 5.5 samples apart, the best match lies
outside the search window, and the test failed closed on 26 of 41 decisions of the rehearsal (Note 009).  Note 010
(Decision 14) asks for the same test read in physical chart coordinates `(u, v)`.

WHAT CHANGES: ONE THING, WHERE SIDE B IS READ
For a pixel of A at chart coordinate `u_a` and a trial lag `l`, side B is read at chart coordinate `u_a + l`, and
that coordinate is located in B's array through B's own coordinate grid.

    frame    each chart's REALISED frame, `uv = origin + index * step`, read off the chart's `uv_coords_um` and checked
             against every sample of it.  A chart that is not a regular square grid leaves the test unavailable (the
             arm then abstains).  This is deliberately NOT `SampledSurface.uv_to_rc`: on the committed `linspace`
             charts that conversion divides by the NOMINAL sample pitch, which is not the spacing the chart was laid
             out with, and puts the chart centre off by up to 2.5 um (Note 007, `gaal_grid_scale_bias`; Note 010,
             Decision 17).  On a chart laid out at its exact pitch the two conversions are the same.
    search   whole steps of A's grid within `SEARCH_VX` steps of zero, then the same continuous refinement as `x13b`.
    unit     the lag is reported in um of the realised frame.  `x13b` reported steps times the voxel pitch; on a
             `linspace` chart the two differ by the factor `step / pitch` (0.1 to 0.5 percent).  The ratio the rule
             reads does not depend on the unit.
    rule     unchanged: `lag_ratio_k = along_rel_k / pred_k`; a decision of `x11g` is kept only if both ratios can be
             formed and neither exceeds the limit of the specification.  Constants unchanged.

WHY THE FRAME IS A SAFETY MATTER, NOT A NICETY
The rule divides the CHANGE of the lag by the lag.  A structure that drifts with depth gives `lag = s * L`.  Add the
same offset `b` to every lag (a mis-registration of the two arrays) and the ratio becomes
`(sL . (sL + b)) / |sL + b|^2`: it falls towards zero as `b` grows along the drift, and a drifting structure then
reads as a displaced sheet.  With array indices on the `1.08` charts `b` is about 50 um, and only the search window
kept that from being read.  So the lag has to be measured in a frame in which two charts that show the same place
give zero.

EQUAL GRIDS
When both charts have the same grid, side B is read at exactly the positions `x13b` reads (the positions are snapped
to whole samples when the two grids coincide to `1e-9` sample), in the same crop, with the same spline.
`n11_x13c_equal_grid_regression.py` measures how closely the two layers then agree on every row of Run E.

`install()` rebinds three names of the frozen `gaal12_arm` INSIDE THE CALLING PROCESS, as `gaal13_lag.install()`
does; nothing in `gaal12_arm.py` or `gaal13_lag.py` is edited.  To have both lag layers on a row (the regression),
call this module's `install()` first and `gaal13_lag.install()` second.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize as opt

HERE = Path(__file__).resolve().parent
N9 = HERE.parent / "round10_11_note009"
if str(N9) not in sys.path:
    sys.path.insert(0, str(N9))

import gaal12_arm as A  # noqa: E402  (frozen, Note 009)

SPEC_FILE = HERE / "n11_span_guard_v3_spec.json"
SEARCH_VX, MARGIN_VX, MIN_PIXELS = 6, 10, 100
MIN_LAG_UM = 0.5
REGULAR_TOL_UM = 1e-6  # a chart whose coordinates leave `origin + index * step` by more than this is not read
SNAP_TOL_SAMPLES = 1e-9  # two grids that coincide this closely at every voter are treated as coinciding
REASON_LAGC_INCONSISTENT = "ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_CHART_LAG"
REASON_LAGC_UNAVAILABLE = "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE"
LAGC_STATS = ("lagc_u_um", "lagc_v_um", "lagc_corr", "lagc_on_search_boundary", "lagc_along_rel", "lagc_ratio", "lagc_why_unavailable")
LAGC_COLS = (
    "lagc_stats_computed", "chart_step_src_um", "chart_step_dst_um", "chart_frames_regular", "chart_dst_minus_src_index_at_centre",
    "lagc_u_um", "lagc_v_um", "lagc_norm_um", "lagc_corr", "lagc_pixels", "lagc_on_search_boundary", "lagc_second_corr", "lagc_minus_fit_um",
    *[f"drop{d}_{k}" for d in A.DROPS for k in LAGC_STATS],
    "x13c_verdict", "x13c_reason", "lagc_guard_applied", "lagc_detail",
)
LAYERS14 = (*A.LAYERS, ("x13c", "x13c_verdict"))
KEEP_RAW = False  # the regression sets this: unrounded lags in the unit of `x13b` are then returned beside the columns


class ChartFrame:
    """The realised frame of one chart: `u = u0 + col * step`, `v = v0 + row * step`, checked against the chart."""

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
        self.regular = bool(np.isfinite(self.max_dev_um) and self.max_dev_um <= REGULAR_TOL_UM and su > 0.0 and sv > 0.0 and abs(su - sv) <= 1e-9 * su)


class RigidPeakUV:
    """Lag (u, v) that maximises the normalised correlation of `la` at `u_a` with `lb` at `u_a + lag`, over the target disk.

    The search variable is the one `x13b` uses (steps of A's grid times the voxel pitch), so that on equal grids the
    two searches visit the same positions; the result is converted to um of the realised frame by `self.kappa`.
    """

    def __init__(self, la: np.ndarray, lb: np.ndarray, ma: np.ndarray, mb: np.ndarray, tgt: np.ndarray, uv_a: np.ndarray, uv_b: np.ndarray, pitch: float):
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
        if int(a_ok.sum()) < MIN_PIXELS:
            self.why = "too few valid pixels in the target disk"
            return
        ii, jj = np.nonzero(a_ok)  # row-major: the order of `x13b`'s masked crop
        uv_a = np.asarray(uv_a, dtype=np.float64)
        r0 = (uv_a[ii, jj, 1] - self.fb.v0) / self.fb.step  # where each voter of A sits in B's array, at zero lag
        c0 = (uv_a[ii, jj, 0] - self.fb.u0) / self.fb.step
        self.snapped = bool(max(float(np.max(np.abs(r0 - np.rint(r0)))), float(np.max(np.abs(c0 - np.rint(c0))))) <= SNAP_TOL_SAMPLES)
        if self.snapped:
            r0, c0 = np.rint(r0), np.rint(c0)
        pad = SEARCH_VX + MARGIN_VX
        rlo, rhi = max(int(math.floor(float(r0.min()) + 1e-6)) - pad, 0), min(int(math.ceil(float(r0.max()) - 1e-6)) + pad + 1, lb.shape[0])
        clo, chi = max(int(math.floor(float(c0.min()) + 1e-6)) - pad, 0), min(int(math.ceil(float(c0.max()) - 1e-6)) + pad + 1, lb.shape[1])
        if rhi - rlo < 4 or chi - clo < 4:
            self.why = "the target disk does not fall inside the other chart"
            return
        self.a = la[ii, jj]
        self.coef = ndi.spline_filter(np.where(b_ok, lb, 0.0)[rlo:rhi, clo:chi], order=3, mode="mirror")
        self.bmask = ndi.binary_erosion(b_ok, iterations=2)[rlo:rhi, clo:chi].astype(np.float64)  # two pixels in from the edge of the valid B region
        self.r0, self.c0 = r0 - float(rlo), c0 - float(clo)
        self.rho = self.fa.step / self.fb.step  # steps of B's grid per step of A's grid
        self.kappa = self.fa.step / self.pitch  # um of the realised frame per um of `x13b`'s unit

    def corr(self, lu: float, lv: float) -> tuple[float, int]:
        """`lu`, `lv` in the unit of `x13b`: steps of A's grid times the voxel pitch."""
        r = self.r0 + (lv / self.pitch) * self.rho
        c = self.c0 + (lu / self.pitch) * self.rho
        ms = ndi.map_coordinates(self.bmask, [r, c], order=1, mode="constant", cval=0.0)
        m = ms > 0.999
        n = int(m.sum())
        if n < MIN_PIXELS:
            return -2.0, n
        bs = ndi.map_coordinates(self.coef, [r[m], c[m]], order=3, mode="mirror", prefilter=False)  # lb at u_a + lag
        am = self.a[m]
        av, bv = am - am.mean(), bs - bs.mean()
        den = math.sqrt(float((av * av).sum()) * float((bv * bv).sum()))
        return (float((av * bv).sum() / den) if den > 0 else -2.0), n

    def best(self) -> dict[str, Any]:
        if self.why is not None:
            return {"available": False, "why": self.why}
        grid = [(self.corr(du * self.pitch, dv * self.pitch)[0], du, dv) for dv in range(-SEARCH_VX, SEARCH_VX + 1) for du in range(-SEARCH_VX, SEARCH_VX + 1)]
        c0, du0, dv0 = max(grid)
        if c0 <= -1.5:
            return {"available": False, "why": "no lag with enough valid pixels"}
        x0 = np.array([du0 * self.pitch, dv0 * self.pitch])
        res = opt.minimize(lambda p: -self.corr(float(p[0]), float(p[1]))[0], x0, method="Nelder-Mead",
                           options={"initial_simplex": np.array([x0, x0 + [2.0, 0.0], x0 + [0.0, 2.0]]), "xatol": 0.02, "fatol": 1e-8, "maxiter": 300})
        lu, lv = float(res.x[0]), float(res.x[1])
        c, n = self.corr(lu, lv)
        second = max((cc for cc, du, dv in grid if max(abs(du - du0), abs(dv - dv0)) >= 3), default=float("nan"))
        return {"available": True, "lag_u_um": lu * self.kappa, "lag_v_um": lv * self.kappa, "corr": c, "pixels": n, "on_search_boundary": bool(max(abs(du0), abs(dv0)) >= SEARCH_VX),
                "highest_corr_three_or_more_steps_away": float(second), "lag_u_x13b_unit": lu, "lag_v_x13b_unit": lv, "kappa": self.kappa, "snapped": self.snapped}


# ----------------------------------------------------------------------------------------------------------------
# the three evaluations of the frozen arm, observed
# ----------------------------------------------------------------------------------------------------------------

_ORIG: dict[str, Any] = {}
_STATE: dict[str, Any] = {"ctx": None, "calls": [], "installed": False}


def _frozen_wrap(vs: Any, sa0: Any, sb0: Any, tgt: Any, prop: Any, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    rec, cap = _ORIG["frozen"](vs, sa0, sb0, tgt, prop, **kw)
    pair = None
    if "anchor_args" in cap:
        la, lb, ma_a, mb_a, s_src, s_dst = cap["anchor_args"][:6]
        pair = (np.array(la, dtype=np.float64, copy=True), np.array(lb, dtype=np.float64, copy=True), np.array(ma_a, dtype=bool, copy=True), np.array(mb_a, dtype=bool, copy=True),
                np.asarray(s_src.uv_coords_um, dtype=np.float64), np.asarray(s_dst.uv_coords_um, dtype=np.float64))
    _STATE["calls"].append({"k_extra": _STATE["ctx"], "pair": pair})
    return rec, cap


def _reduced_wrap(k_extra: int, *args: Any, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    _STATE["ctx"] = int(k_extra)
    try:
        return _ORIG["reduced"](k_extra, *args, **kw)
    finally:
        _STATE["ctx"] = None


def load_spec() -> Optional[dict[str, Any]]:
    """The frozen parameters of the test, or `None` while it is still being designed (statistics only)."""
    if not SPEC_FILE.exists():
        return None
    spec = json.loads(SPEC_FILE.read_text(encoding="utf-8"))
    assert (int(spec["search_vx"]) == SEARCH_VX and int(spec["margin_vx"]) == MARGIN_VX and int(spec["min_pixels"]) == MIN_PIXELS and float(spec["min_lag_um"]) == MIN_LAG_UM
            and float(spec["pf_min"]) == A.PF_MIN and float(spec["regular_tol_um"]) == REGULAR_TOL_UM), "the test was frozen with other constants than this module computes with"
    return spec


def _peak(call: Optional[Mapping[str, Any]], tgt: np.ndarray, pitch: float) -> Optional[dict[str, Any]]:
    if call is None or call["pair"] is None:
        return None
    la, lb, ma, mb, uv_a, uv_b = call["pair"]
    return RigidPeakUV(la, lb, ma, mb, tgt, uv_a, uv_b, pitch).best()


def lag_statistics_uv(row: Mapping[str, Any], calls: list[dict[str, Any]], tgt: np.ndarray) -> dict[str, Any]:
    """The lag of the demixed pair in chart coordinates at the frozen stencil and at both reduced ones, and the two ratios.

    Formed under the same conditions as in `gaal13_lag.lag_statistics`; the code follows it line by line.
    """
    out: dict[str, Any] = {k: None for k in LAGC_COLS}
    raw: dict[str, Any] = {}
    reduced = {int(c["k_extra"]): c for c in calls if c["k_extra"] is not None}
    direct = [c for c in calls if c["k_extra"] is None]
    out["lagc_stats_computed"] = bool(row.get("stencil_stats_computed"))
    if not out["lagc_stats_computed"]:
        assert not reduced, "reduced runs on a row the frozen arm says it made none for"
        return out
    assert direct, "reduced-stencil statistics without the run at the frozen stencil"
    main = direct[0]  # the arm's own evaluation; a second direct call is the repeat without the PSD fallback
    pitch = float(row["pitch_um"])
    n3 = int(row.get("n_outer_stations") or 0)
    nu3 = [float(x) for x in str(row["nu_outer_means_vx"]).split("|")] if row.get("nu_outer_means_vx") else []
    if main["pair"] is not None:
        fa, fb = ChartFrame(main["pair"][4]), ChartFrame(main["pair"][5])
        out.update({"chart_step_src_um": round(fa.step, 6), "chart_step_dst_um": round(fb.step, 6), "chart_frames_regular": bool(fa.regular and fb.regular),
                    "chart_dst_minus_src_index_at_centre": round((0.0 - fb.u0) / fb.step - (0.0 - fa.u0) / fa.step, 4)})
    pk0 = _peak(main, tgt, pitch) or {"available": False, "why": "no demixed pair at the frozen stencil"}
    m: Optional[tuple[float, float]] = None
    if pk0.get("available"):
        m = (float(pk0["lag_u_um"]), float(pk0["lag_v_um"]))
        raw["k0"] = [pk0["lag_u_x13b_unit"], pk0["lag_v_x13b_unit"], pk0["corr"], pk0["pixels"], pk0["kappa"], pk0["snapped"]]
        out.update({"lagc_u_um": round(m[0], 4), "lagc_v_um": round(m[1], 4), "lagc_norm_um": round(math.hypot(*m), 4), "lagc_corr": round(pk0["corr"], 4), "lagc_pixels": pk0["pixels"],
                    "lagc_on_search_boundary": pk0["on_search_boundary"], "lagc_second_corr": round(pk0["highest_corr_three_or_more_steps_away"], 4)})
        if row.get("d_inv_med_u_um") is not None and row.get("d_inv_med_v_um") is not None:
            # the arm's statistic is on the inverse map and the lag is forward: the same displacement has opposite signs
            out["lagc_minus_fit_um"] = round(math.hypot(m[0] + float(row["d_inv_med_u_um"]), m[1] + float(row["d_inv_med_v_um"])), 4)
    for drop in A.DROPS:
        pre = f"drop{drop}_"
        pkk = _peak(reduced.get(n3 - 1 - drop), tgt, pitch)
        mk: Optional[tuple[float, float]] = None
        if pkk is not None and pkk.get("available"):
            mk = (float(pkk["lag_u_um"]), float(pkk["lag_v_um"]))
            raw[f"k{drop}"] = [pkk["lag_u_x13b_unit"], pkk["lag_v_x13b_unit"], pkk["corr"], pkk["pixels"], pkk["kappa"], pkk["snapped"]]
            out.update({pre + "lagc_u_um": round(mk[0], 4), pre + "lagc_v_um": round(mk[1], 4), pre + "lagc_corr": round(pkk["corr"], 4), pre + "lagc_on_search_boundary": pkk["on_search_boundary"]})
        why: Optional[str] = None
        if m is None:
            why = "no lag at the frozen stencil: " + str(pk0.get("why"))
        elif pk0["on_search_boundary"]:
            why = "the lag at the frozen stencil is on the edge of the search window"
        elif math.hypot(*m) < MIN_LAG_UM:
            why = "the lag at the frozen stencil is too short to divide by"
        elif row.get(pre + "span_pred") is None:
            why = "the arm formed no span prediction: " + str(row.get(pre + "why_unavailable"))
        elif pkk is None:
            why = "no demixed pair at the reduced stencil"
        elif mk is None:
            why = "no lag at the reduced stencil: " + str(pkk.get("why"))
        else:
            pred = A.span_prediction(nu3, row["w_hat"], row[pre + "w_hat"], drop)
            assert pred is not None and abs(round(float(pred), 5) - float(row[pre + "span_pred"])) <= 1e-9, ("the span prediction is not the frozen arm's", pred, row[pre + "span_pred"])
            along = ((m[0] - mk[0]) * m[0] + (m[1] - mk[1]) * m[1]) / (m[0] * m[0] + m[1] * m[1])
            out[pre + "lagc_along_rel"] = round(along, 5)
            if pkk["on_search_boundary"]:
                why = "the lag at the reduced stencil is on the edge of the search window"
            elif abs(pred) < A.PF_MIN:
                why = "no lag ratio: the two stencils have nearly the same predicted span"
            else:
                out[pre + "lagc_ratio"] = round(along / pred, 5)
        out[pre + "lagc_why_unavailable"] = why
    if KEEP_RAW:
        out["_lagc_raw"] = raw
    return out


def lagc_guard_decision(stats: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """`(keep, reason, detail)`: the frozen arm's own decision function, read on the chart-lag ratios."""
    keep, why, detail = A.span_guard_decision({f"drop{d}_lagc_ratio": stats.get(f"drop{d}_lagc_ratio") for d in A.DROPS}, spec)
    return keep, {A.REASON_SPAN_INCONSISTENT: REASON_LAGC_INCONSISTENT, A.REASON_SPAN_UNAVAILABLE: REASON_LAGC_UNAVAILABLE}.get(why, why), detail


def run_arm14(vs: Any, sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, **kw: Any) -> dict[str, Any]:
    """`gaal12_arm.run_arm`, unchanged, with the columns of layer `x13c` added to its row."""
    assert _STATE["installed"], "install() first"
    _STATE["calls"], _STATE["ctx"] = [], None
    try:
        row = _ORIG["run_arm"](vs, sa0, sb0, tgt, prop, **kw)
        calls = list(_STATE["calls"])
    finally:
        _STATE["calls"], _STATE["ctx"] = [], None
    extra = lag_statistics_uv(row, calls, np.asarray(tgt, dtype=bool))
    v, r = str(row["x11g_verdict"]), row["x11g_reason"]  # x13c: the chart-lag test on the decisions of x11g
    spec = load_spec()
    applied, detail = False, None
    if spec is not None and v in A.DEC:
        assert extra["lagc_stats_computed"], "the lag test needs the reduced-stencil runs of every row it judges"
        keep, why, detail = lagc_guard_decision(extra, spec)
        applied = True
        if not keep:
            v, r = "ABSTAIN", why
    extra.update({"x13c_verdict": v, "x13c_reason": r, "lagc_guard_applied": applied, "lagc_detail": None if detail is None else json.dumps(detail, sort_keys=True)})
    assert not (set(extra) & set(row)), "a column of this layer would overwrite one of the frozen arm"
    return {**row, **extra}


def install() -> None:
    """Rebind the three names in this process, around whatever is bound now.  Idempotent."""
    if _STATE["installed"]:
        return
    _ORIG.update(frozen=A._frozen_eval, reduced=A._reduced_eval, run_arm=A.run_arm)
    A._frozen_eval, A._reduced_eval, A.run_arm = _frozen_wrap, _reduced_wrap, run_arm14
    _STATE["installed"] = True
