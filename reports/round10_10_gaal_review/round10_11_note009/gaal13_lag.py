"""Layer `x13`: the frozen arm of Note 009 plus a second span test, read on the IMAGES instead of on the fit.

DESIGNED AFTER RUN C, on rows already seen.  Run C (`n9_span_guard_confirmation.py`, namespace `10696115`) missed its
bar C1 in one unit of 48.  The frozen guard of layer `x12` reads the displacement that the evaluator's FIT reports.  On
13 oblique decided rows in 4 units that displacement does not move when outer stations are dropped, although the pair
of demixed images the evaluator registers still shows the oblique structure: the lag at which the two images match
best moves with the stencil's span (`n9_posthoc_demixed_pair_correlation.py`, `n9_v2_design_rigid_peak_replay.py`).

This layer applies the frozen guard's own rule to that lag.

    lag(k)        the lateral lag (u, v) at which the demixed image of side A matches the demixed image of side B best,
                  inside the target disk, at the frozen stencil (`k = 0`) and with one and two outer stations fewer;
    along_rel_k   ((lag - lag(k)) . lag) / |lag|^2
    pred_k        1 - L(k) / L, the relative change the stencil's span predicts: the SAME number the frozen arm uses
                  (`gaal12_arm.span_prediction`, from the recorded station depths and each run's own fitted width);
    lag_ratio_k   along_rel_k / pred_k:  near 0 for a displaced sheet, near 1 for a structure that drifts with depth.

The lag is found by a search over whole voxels within `SEARCH_VX` voxels of zero and a continuous refinement with
cubic interpolation.  It does not depend on the proposal and it uses no fitted map.

RULE (`n9_span_guard_v2_spec.json`): a signed decision is kept only if both lag ratios can be formed and neither
exceeds the limit in the specification; otherwise the arm abstains with one of the two reasons below.  Two layers
apply it:

    x13    to the decisions of `x12`: the fit test of the frozen guard AND the lag test (both must pass);
    x13b   to the decisions of `x11g`: the lag test IN PLACE OF the fit test.

`x13` can only turn a decision of `x12` into an abstention, and `x13b` a decision of `x11g`.  Every decision of `x13`
is also a decision of `x13b`.

Nothing in `gaal12_arm.py` is edited: it is frozen.  `install()` rebinds three names of that module INSIDE THE CALLING
PROCESS (`_frozen_eval`, `_reduced_eval`, `run_arm`), so that the frozen world runners in `gaal12_worlds.py`, which call
`gaal12_arm.run_arm` and spread its row into theirs, return the columns of this layer as well.  The frozen arm runs
exactly as before; this module only looks at the image pairs its three evaluations produced.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize as opt

import gaal12_arm as A

HERE = Path(__file__).resolve().parent
SPEC_FILE = HERE / "n9_span_guard_v2_spec.json"
SEARCH_VX, MARGIN_VX, MIN_PIXELS = 6, 10, 100
MIN_LAG_UM = 0.5  # below this the lag at the frozen stencil is too short to divide by; the gate of `x11g` keeps decisions far above it
REASON_LAG_INCONSISTENT = "ABSTAIN_OUTER_STATION_SPAN_INCONSISTENT_IMAGE_LAG"
REASON_LAG_UNAVAILABLE = "ABSTAIN_OUTER_STATION_IMAGE_LAG_CHECK_UNAVAILABLE"
LAG_STATS = ("lag_u_um", "lag_v_um", "lag_corr", "lag_on_search_boundary", "lag_along_rel", "lag_ratio", "lag_why_unavailable")
LAG_COLS = (
    "lag_stats_computed", "lag_u_um", "lag_v_um", "lag_norm_um", "lag_corr", "lag_pixels", "lag_on_search_boundary", "lag_second_corr", "lag_minus_fit_um",
    *[f"drop{d}_{k}" for d in A.DROPS for k in LAG_STATS],
    "x13_verdict", "x13_reason", "x13b_verdict", "x13b_reason", "lag_guard_applied", "lag_detail",
)
LAYERS13 = (*A.LAYERS, ("x13", "x13_verdict"), ("x13b", "x13b_verdict"))


class RigidPeak:
    """Lag (u, v) in um that maximises the normalised correlation of `la(x)` with `lb(x + lag)` over the target disk."""

    def __init__(self, la: np.ndarray, lb: np.ndarray, ma: np.ndarray, mb: np.ndarray, tgt: np.ndarray, pitch: float):
        a_ok = np.asarray(tgt, dtype=bool) & np.asarray(ma, dtype=bool) & np.isfinite(la)
        b_ok = np.asarray(mb, dtype=bool) & np.isfinite(lb)
        self.ok = bool(a_ok.sum() >= MIN_PIXELS)
        if not self.ok:
            return
        ii, jj = np.nonzero(a_ok)
        pad = SEARCH_VX + MARGIN_VX
        sl = (slice(max(int(ii.min()) - pad, 0), int(ii.max()) + pad + 1), slice(max(int(jj.min()) - pad, 0), int(jj.max()) + pad + 1))
        self.pitch = float(pitch)
        self.amask = a_ok[sl]
        self.a = np.where(a_ok, la, 0.0)[sl]
        self.coef = ndi.spline_filter(np.where(b_ok, lb, 0.0)[sl], order=3, mode="mirror")
        self.bmask = ndi.binary_erosion(b_ok, iterations=2)[sl].astype(np.float64)  # two pixels in from the edge of the valid B region

    def corr(self, lu: float, lv: float) -> tuple[float, int]:
        sh = (-lv / self.pitch, -lu / self.pitch)
        ms = ndi.shift(self.bmask, sh, order=1, mode="constant", cval=0.0)
        m = self.amask & (ms > 0.999)
        n = int(m.sum())
        if n < MIN_PIXELS:
            return -2.0, n
        bs = ndi.shift(self.coef, sh, order=3, mode="mirror", prefilter=False)  # bs(x) = lb(x + lag)
        av, bv = self.a[m] - self.a[m].mean(), bs[m] - bs[m].mean()
        den = math.sqrt(float((av * av).sum()) * float((bv * bv).sum()))
        return (float((av * bv).sum() / den) if den > 0 else -2.0), n

    def best(self) -> dict[str, Any]:
        if not self.ok:
            return {"available": False, "why": "too few valid pixels in the target disk"}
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
        return {"available": True, "lag_u_um": lu, "lag_v_um": lv, "corr": c, "pixels": n, "on_search_boundary": bool(max(abs(du0), abs(dv0)) >= SEARCH_VX),
                "highest_corr_three_or_more_voxels_away": float(second)}


# ----------------------------------------------------------------------------------------------------------------
# the three evaluations of the frozen arm, observed
# ----------------------------------------------------------------------------------------------------------------

_ORIG: dict[str, Any] = {}
_STATE: dict[str, Any] = {"ctx": None, "calls": []}


def _frozen_wrap(vs: Any, sa0: Any, sb0: Any, tgt: Any, prop: Any, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    rec, cap = _ORIG["frozen"](vs, sa0, sb0, tgt, prop, **kw)
    pair = None
    if "anchor_args" in cap:
        la, lb, ma_a, mb_a = cap["anchor_args"][:4]
        pair = (np.array(la, dtype=np.float64, copy=True), np.array(lb, dtype=np.float64, copy=True), np.array(ma_a, dtype=bool, copy=True), np.array(mb_a, dtype=bool, copy=True))
    _STATE["calls"].append({"k_extra": _STATE["ctx"], "pair": pair})
    return rec, cap


def _reduced_wrap(k_extra: int, *args: Any, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    _STATE["ctx"] = int(k_extra)
    try:
        return _ORIG["reduced"](k_extra, *args, **kw)  # calls `gaal12_arm._frozen_eval`, which is `_frozen_wrap` once installed
    finally:
        _STATE["ctx"] = None


def load_spec() -> Optional[dict[str, Any]]:
    """The frozen parameters of the lag test, or `None` while it is still being designed (statistics only)."""
    if not SPEC_FILE.exists():
        return None
    spec = json.loads(SPEC_FILE.read_text(encoding="utf-8"))
    assert int(spec["search_vx"]) == SEARCH_VX and int(spec["min_pixels"]) == MIN_PIXELS and float(spec["min_lag_um"]) == MIN_LAG_UM and float(spec["pf_min"]) == A.PF_MIN, \
        "the lag test was frozen with other constants than this module computes with"
    return spec


def lag_statistics(row: Mapping[str, Any], calls: list[dict[str, Any]], tgt: np.ndarray) -> dict[str, Any]:
    """Lag of the demixed pair at the frozen stencil and at both reduced ones, and the two lag ratios.

    Computed on every row where the frozen arm made its reduced runs.  A ratio is formed under the same conditions as
    the frozen arm's own (its span prediction exists and is not too small), and only from lags that lie inside the
    search window.
    """
    out: dict[str, Any] = {k: None for k in LAG_COLS}
    reduced = {int(c["k_extra"]): c for c in calls if c["k_extra"] is not None}
    direct = [c for c in calls if c["k_extra"] is None]
    # the same rows as the frozen arm's own reduced-stencil statistics; a reduced run the arm could not make (too few
    # outer stations, no displacement) leaves that lag ratio unformed, and the rule then abstains
    out["lag_stats_computed"] = bool(row.get("stencil_stats_computed"))
    if not out["lag_stats_computed"]:
        assert not reduced, "reduced runs on a row the frozen arm says it made none for"
        return out
    assert direct, "reduced-stencil statistics without the run at the frozen stencil"
    main = direct[0]  # the arm's own evaluation; a second direct call is the repeat without the PSD fallback
    pitch = float(row["pitch_um"])
    n3 = int(row.get("n_outer_stations") or 0)
    nu3 = [float(x) for x in str(row["nu_outer_means_vx"]).split("|")] if row.get("nu_outer_means_vx") else []
    pk0 = RigidPeak(*main["pair"], tgt, pitch).best() if main["pair"] is not None else {"available": False, "why": "no demixed pair at the frozen stencil"}
    m: Optional[tuple[float, float]] = None
    if pk0.get("available"):
        m = (float(pk0["lag_u_um"]), float(pk0["lag_v_um"]))
        out.update({"lag_u_um": round(m[0], 4), "lag_v_um": round(m[1], 4), "lag_norm_um": round(math.hypot(*m), 4), "lag_corr": round(pk0["corr"], 4), "lag_pixels": pk0["pixels"],
                    "lag_on_search_boundary": pk0["on_search_boundary"], "lag_second_corr": round(pk0["highest_corr_three_or_more_voxels_away"], 4)})
        if row.get("d_inv_med_u_um") is not None and row.get("d_inv_med_v_um") is not None:
            # the arm's statistic is on the inverse map and the lag is forward: the same displacement has opposite signs
            out["lag_minus_fit_um"] = round(math.hypot(m[0] + float(row["d_inv_med_u_um"]), m[1] + float(row["d_inv_med_v_um"])), 4)
    for drop in A.DROPS:
        pre = f"drop{drop}_"
        c = reduced.get(n3 - 1 - drop)
        # the lag at the reduced stencil is recorded whenever that run produced a pair, whether or not a ratio can be formed from it
        pkk = RigidPeak(*c["pair"], tgt, pitch).best() if (c is not None and c["pair"] is not None) else None
        mk: Optional[tuple[float, float]] = None
        if pkk is not None and pkk.get("available"):
            mk = (float(pkk["lag_u_um"]), float(pkk["lag_v_um"]))
            out.update({pre + "lag_u_um": round(mk[0], 4), pre + "lag_v_um": round(mk[1], 4), pre + "lag_corr": round(pkk["corr"], 4), pre + "lag_on_search_boundary": pkk["on_search_boundary"]})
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
            out[pre + "lag_along_rel"] = round(along, 5)
            if pkk["on_search_boundary"]:
                why = "the lag at the reduced stencil is on the edge of the search window"
            elif abs(pred) < A.PF_MIN:
                why = "no lag ratio: the two stencils have nearly the same predicted span"
            else:
                out[pre + "lag_ratio"] = round(along / pred, 5)
        out[pre + "lag_why_unavailable"] = why
    return out


def lag_guard_decision(stats: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """`(keep, reason, detail)`: the frozen arm's own decision function, read on the lag ratios with this layer's reasons."""
    keep, why, detail = A.span_guard_decision({f"drop{d}_lag_ratio": stats.get(f"drop{d}_lag_ratio") for d in A.DROPS}, spec)
    return keep, {A.REASON_SPAN_INCONSISTENT: REASON_LAG_INCONSISTENT, A.REASON_SPAN_UNAVAILABLE: REASON_LAG_UNAVAILABLE}.get(why, why), detail


def run_arm13(vs: Any, sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, **kw: Any) -> dict[str, Any]:
    """`gaal12_arm.run_arm`, unchanged, with the columns of layer `x13` added to its row."""
    assert A._frozen_eval is _frozen_wrap and A._reduced_eval is _reduced_wrap, "install() first"
    _STATE["calls"], _STATE["ctx"] = [], None
    try:
        row = _ORIG["run_arm"](vs, sa0, sb0, tgt, prop, **kw)
        calls = list(_STATE["calls"])
    finally:
        _STATE["calls"], _STATE["ctx"] = [], None
    extra = lag_statistics(row, calls, np.asarray(tgt, dtype=bool))
    v13, r13 = str(row["x12_verdict"]), row["x12_reason"]      # x13: the lag test on what the fit test kept
    v13b, r13b = str(row["x11g_verdict"]), row["x11g_reason"]  # x13b: the lag test in place of the fit test
    spec = load_spec()
    applied, detail = False, None
    if spec is not None and v13b in A.DEC:  # every decision of x12 is a decision of x11g, so this covers both layers
        assert extra["lag_stats_computed"], "the lag test needs the reduced-stencil runs of every row it judges"
        keep, why, detail = lag_guard_decision(extra, spec)
        applied = True
        if not keep:
            v13b, r13b = "ABSTAIN", why
            if v13 in A.DEC:
                v13, r13 = "ABSTAIN", why
    assert v13 not in A.DEC or v13b == v13, "a decision of x13 that x13b does not make"
    extra.update({"x13_verdict": v13, "x13_reason": r13, "x13b_verdict": v13b, "x13b_reason": r13b, "lag_guard_applied": applied,
                  "lag_detail": None if detail is None else json.dumps(detail, sort_keys=True)})
    assert not (set(extra) & set(row)), "a column of this layer would overwrite one of the frozen arm"
    return {**row, **extra}


def install() -> None:
    """Rebind the three names in this process.  Idempotent."""
    if A.run_arm is run_arm13:
        return
    _ORIG.update(frozen=A._frozen_eval, reduced=A._reduced_eval, run_arm=A.run_arm)
    A._frozen_eval, A._reduced_eval, A.run_arm = _frozen_wrap, _reduced_wrap, run_arm13


def uninstall() -> None:
    if A.run_arm is run_arm13:
        A._frozen_eval, A._reduced_eval, A.run_arm = _ORIG["frozen"], _ORIG["reduced"], _ORIG["run_arm"]
