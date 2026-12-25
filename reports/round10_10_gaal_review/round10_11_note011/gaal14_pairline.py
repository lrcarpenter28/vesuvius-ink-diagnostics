"""The station-pair lag line on a curved chart, in chart coordinates.  A READING, not a guard: no verdict, no limit.

Notes 009 (sections 4.6, 4.13, 7.8) read, on flat worlds and raw planes,

        lag(separation) = d + g * separation

through the lags of best match of four outer-station pairs.  `d`, the lag at zero separation, is what a displaced
sheet contributes; `g` is what a drift with depth contributes, whatever causes it.  Note 010 (Decision 15) asks for
one bounded look at the same line on curved, unequally sampled charts.

WHAT A STATION PAIR IS HERE
The two tracked surfaces are the source chart (the lower sheet of the volume as evaluated) and the destination chart
(the upper one).  Station `k` of the source is the source surface moved by `delta_k` voxels AWAY from the other sheet,
station `k` of the destination likewise on its side.  Two ways of moving are read:

    along_normal   each sample moves along its own surface normal, as the evaluator's rays do.  This is the reading
                   that exists on a real scan.  On a folded chart the samples spread sideways as they move out.
    along_z        each sample moves straight along the depth axis of the synthetic volume, so that its chart
                   coordinates stay exactly its lateral position.  A reference that only a synthetic volume has.

Each station image is sampled with the committed unified sampler, on its own chart.  The lag of best match of pair
`k` is found with the peak finder of layer `x13c` (`gaal14_lag_uv.RigidPeakUV`): chart coordinates, each chart read
in its realised frame, the same search window.  The separation of pair `k` is the mean depth of the destination's
station minus the mean depth of the source's station over their target disks, in voxels.

THE LINE is fitted by least squares to the lag VECTORS (two components) of the pairs whose peak was found away from
the edge of the search window; at least three pairs are needed.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gaal14_lag_uv as LU  # noqa: E402  (its peak finder is used unchanged)

DELTAS_VX = (1.0, 1.75, 2.5, 3.25)  # distance of each station from its own tracked surface, in voxels
MIN_PAIRS = 3
RADIUS_UM = 95.0
MODES = ("along_normal", "along_z")
PL_KEYS = ("n_pairs_used", "sep_vx", "lag_u_um", "lag_v_um", "corr", "on_search_boundary", "d_u_um", "d_v_um", "d_norm_um", "d_norm_vx", "g_u_um_per_vx", "g_v_um_per_vx", "g_norm_um_per_vx",
           "largest_residual_um", "outermost_lag_norm_um", "trend_share", "why_undefined")
PL_COLS = tuple(f"{pre}_{k}" for pre in ("pl", "plz") for k in PL_KEYS)


def line_fit(lags: Sequence[Sequence[float]], seps: Sequence[float]) -> dict[str, Any]:
    """Least squares `lag = d + g * separation` on both components.  `d` in um, `g` in um per voxel of separation."""
    sep = np.asarray(seps, dtype=np.float64)
    Y = np.asarray(lags, dtype=np.float64)
    X = np.stack([np.ones_like(sep), sep], axis=1)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ coef
    d, g = coef[0], coef[1]
    # Note 009's "trend share": the part of the outermost lag that the drift accounts for, along the outermost lag
    n_out = float(np.hypot(*Y[-1]))
    share = None
    if n_out >= 0.25:
        uh = Y[-1] / n_out
        fit_out = float((d + g * sep[-1]) @ uh)
        share = float((g * sep[-1]) @ uh / fit_out) if abs(fit_out) > 1e-9 else None
    return {"d_uv": d, "g_uv": g, "largest_residual_um": float(np.abs(np.hypot(resid[:, 0], resid[:, 1])).max()), "outermost_lag_norm_um": n_out, "trend_share": share}


def station_image(vs: Mapping[str, Any], side: str, surf: Any, offset_vx: float, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image, validity and depth (um) of a surface moved by `offset_vx` voxels (signed: positive is towards larger depth index)."""
    pitch = float(surf.pitch_um)
    pos = np.asarray(surf.positions_um, dtype=np.float64)
    if mode == "along_normal":
        n = np.asarray(surf.normals, dtype=np.float64)
        nz_valid = n[..., 2][np.asarray(surf.valid_mask, dtype=bool)]
        assert nz_valid.size and float(np.min(nz_valid)) > 0.0, "the chart's normals are expected to point towards larger depth"
        moved = pos + float(offset_vx) * pitch * n
    elif mode == "along_z":
        moved = pos.copy()
        moved[..., 2] += float(offset_vx) * pitch
    else:
        raise ValueError(mode)
    vals, ok, _, _ = vs["sample_fn"](side, moved, np.asarray(surf.valid_mask, dtype=bool))
    return np.where(ok, vals, 0.0), np.asarray(ok, dtype=bool), moved[..., 2]


def pair_line(cv: Any, pair: Mapping[str, Any], mode: str, *, deltas: Sequence[float] = DELTAS_VX) -> dict[str, Any]:
    """The line of one scene and direction.  `pair` is what `gaal14_scenes.build_pair` returns."""
    sa, sb, vs, tgt = pair["sa"], pair["sb"], pair["vs"], np.asarray(pair["tgt"], dtype=bool)
    pitch = float(sa.pitch_um)
    tgt_b = cv._make_target_mask(sb.uv_coords_um, "disk", RADIUS_UM)
    seps, lags, corrs, edge, usable = [], [], [], [], []
    for dlt in deltas:
        ia, oka, za = station_image(vs, "A", sa, -float(dlt), mode)  # the source is the lower sheet: away from the other sheet is towards smaller depth
        ib, okb, zb = station_image(vs, "B", sb, +float(dlt), mode)
        ma, mb = tgt & oka, tgt_b & okb
        sep = (float(zb[mb].mean()) - float(za[ma].mean())) / pitch if (ma.any() and mb.any()) else float("nan")
        pk = LU.RigidPeakUV(ia, ib, oka, okb, tgt, sa.uv_coords_um, sb.uv_coords_um, pitch).best()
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
        "n_pairs_used": int(sum(usable)), "sep_vx": "|".join(f"{x:.4f}" for x in seps), "lag_u_um": "|".join(f"{x[0]:.4f}" for x in lags), "lag_v_um": "|".join(f"{x[1]:.4f}" for x in lags),
        "corr": "|".join(f"{x:.4f}" for x in corrs), "on_search_boundary": "|".join("1" if e else "0" for e in edge),
        "d_u_um": None, "d_v_um": None, "d_norm_um": None, "d_norm_vx": None, "g_u_um_per_vx": None, "g_v_um_per_vx": None, "g_norm_um_per_vx": None,
        "largest_residual_um": None, "outermost_lag_norm_um": None, "trend_share": None, "why_undefined": None,
    }
    if sum(usable) < MIN_PAIRS:
        out["why_undefined"] = f"only {int(sum(usable))} of {len(deltas)} pairs gave a lag away from the edge of the search window"
        return out
    fit = line_fit([l for l, u in zip(lags, usable) if u], [s for s, u in zip(seps, usable) if u])
    d, g = fit["d_uv"], fit["g_uv"]
    out.update({"d_u_um": round(float(d[0]), 4), "d_v_um": round(float(d[1]), 4), "d_norm_um": round(float(np.hypot(*d)), 4), "d_norm_vx": round(float(np.hypot(*d)) / pitch, 4),
                "g_u_um_per_vx": round(float(g[0]), 4), "g_v_um_per_vx": round(float(g[1]), 4), "g_norm_um_per_vx": round(float(np.hypot(*g)), 4),
                "largest_residual_um": round(fit["largest_residual_um"], 4), "outermost_lag_norm_um": round(fit["outermost_lag_norm_um"], 4),
                "trend_share": None if fit["trend_share"] is None else round(fit["trend_share"], 4)})
    return out


def both_lines(cv: Any, pair: Mapping[str, Any]) -> dict[str, Any]:
    """Columns `pl_*` (stations along the normals) and `plz_*` (stations along the depth axis) of one scene and direction."""
    out: dict[str, Any] = {}
    for pre, mode in (("pl", "along_normal"), ("plz", "along_z")):
        res = pair_line(cv, pair, mode)
        out.update({f"{pre}_{k}": res[k] for k in PL_KEYS})
    return out


def error_against(row: Mapping[str, Any], pre: str, d_true_uv: Optional[Sequence[float]], g_true_uv: Optional[Sequence[float]]) -> dict[str, Any]:
    """Distance of the fitted `d` and `g` from what the builder put in (None where the builder put in no single value)."""
    out: dict[str, Any] = {f"{pre}_d_error_um": None, f"{pre}_g_error_um_per_vx": None}
    if row.get(f"{pre}_d_u_um") is None:
        return out
    if d_true_uv is not None:
        out[f"{pre}_d_error_um"] = round(math.hypot(float(row[f"{pre}_d_u_um"]) - float(d_true_uv[0]), float(row[f"{pre}_d_v_um"]) - float(d_true_uv[1])), 4)
    if g_true_uv is not None:
        out[f"{pre}_g_error_um_per_vx"] = round(math.hypot(float(row[f"{pre}_g_u_um_per_vx"]) - float(g_true_uv[0]), float(row[f"{pre}_g_v_um_per_vx"]) - float(g_true_uv[1])), 4)
    return out
