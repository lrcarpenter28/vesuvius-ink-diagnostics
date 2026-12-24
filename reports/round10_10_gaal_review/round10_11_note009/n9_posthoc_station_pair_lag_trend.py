"""POST HOC, descriptive, not pre-registered.  Does the lag between the two sides of an outer-station pair grow with
the pair's separation?  A look at every world of Run C, without the evaluator.

Why: Run C missed its bar C1 in one unit, and 13 oblique decided rows in 4 units pass the frozen span test because
the evaluator's fitted displacement does not move when outer stations are dropped.  `n9_posthoc_world20_station_
correlation.py` showed, on two of those worlds, that the station planes themselves still carry the signature of an
oblique structure: the lag of best match grows with the separation of the pair.  This script measures that on all 48
units of Run C and on every material, to see how wide the gap to real sheet displacements is.  It is evidence for a
lead, on worlds already seen; it is not a guard and it carries no bar.

What it does, per unit and material (the worlds are re-derived with the frozen builder, no new draw, and each rebuilt
volume is checked against the SHA-256 prefix the battery recorded):

  * reads the plane on the A side and on the B side of each outer-station pair of the frozen stencil on flat worlds
    (1.75, 2.75, 3.75 and 4.75 voxels from the midpoint) by linear interpolation in depth;
  * finds the lateral lag that maximises the normalised correlation of the two planes over the target disk (search on
    whole voxels within 5 voxels, then a continuous refinement with cubic interpolation);
  * projects the four lags on the direction of the outermost one and fits  lag_k = d + s * separation_k  by least
    squares.  A real sheet displacement gives the same lag at every pair (s = 0); a structure shared by both sheets
    that drifts sideways with depth gives a lag proportional to the separation (d = 0).
  * reports the "trend share"  s * separation_4 / (d + s * separation_4): the part of the outermost lag that the
    drift with depth accounts for.  About 0 for a real displacement, about 1 for an oblique shared structure.

Simplifications, all mine: linear interpolation in depth (the evaluator has its own ray sampler and its own station
footprints), raw planes with no filtering, flat charts only (on curved charts the stations follow common normals and
this script does not apply), and one global maximum per pair.

Usage:  python -B -W error::RuntimeWarning n9_posthoc_station_pair_lag_trend.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize as opt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import n9_span_guard_confirmation as RC  # noqa: E402  (frozen module: its world builder is reused, nothing is run)

G = A.G
ROWS = HERE / "n9_span_guard_confirmation_rows.csv"
OUT = HERE / "n9_posthoc_station_pair_lag_trend.json"
NU_VX = (1.75, 2.75, 3.75, 4.75)
TARGET_RADIUS_UM = 95.0
SEARCH_VX, MARGIN_VX = 5, 10
DEC = ("SUPPORT", "CONTRADICT")
FROZEN_LIMIT = 0.25  # the frozen limit of the span guard


def plane(vol: np.ndarray, z: float) -> np.ndarray:
    k = int(math.floor(z))
    t = z - k
    return (1.0 - t) * vol[k] + t * vol[min(k + 1, vol.shape[0] - 1)]


class Pair:
    """Normalised correlation of A(x) with B(x + lag) over the target disk, lag = (u, v) in um, continuous."""

    def __init__(self, pa: np.ndarray, pb: np.ndarray, mask: np.ndarray, pitch: float):
        ii, jj = np.nonzero(mask)
        pad = SEARCH_VX + MARGIN_VX
        sl = (slice(max(int(ii.min()) - pad, 0), int(ii.max()) + pad + 1), slice(max(int(jj.min()) - pad, 0), int(jj.max()) + pad + 1))
        self.mask, self.pitch = mask[sl], float(pitch)
        a = pa[sl][self.mask]
        self.av = a - a.mean()
        self.an = float(np.sqrt((self.av * self.av).sum()))
        self.coef = ndi.spline_filter(pb[sl], order=3, mode="reflect")
        self.n_eval = 0

    def corr(self, lu: float, lv: float) -> float:
        self.n_eval += 1
        bs = ndi.shift(self.coef, (-lv / self.pitch, -lu / self.pitch), order=3, mode="reflect", prefilter=False)  # bs(x) = B(x + lag)
        b = bs[self.mask]
        bv = b - b.mean()
        den = self.an * math.sqrt(float((bv * bv).sum()))
        return float((self.av * bv).sum() / den) if den > 0 else 0.0

    def best(self) -> dict[str, Any]:
        grid = [(self.corr(du * self.pitch, dv * self.pitch), du, dv) for dv in range(-SEARCH_VX, SEARCH_VX + 1) for du in range(-SEARCH_VX, SEARCH_VX + 1)]
        c0, du0, dv0 = max(grid)
        x0 = np.array([du0 * self.pitch, dv0 * self.pitch])
        res = opt.minimize(lambda p: -self.corr(float(p[0]), float(p[1])), x0, method="Nelder-Mead",
                           options={"initial_simplex": np.array([x0, x0 + [2.0, 0.0], x0 + [0.0, 2.0]]), "xatol": 0.02, "fatol": 1e-8, "maxiter": 300})
        lu, lv = float(res.x[0]), float(res.x[1])
        second = max((c for c, du, dv in grid if max(abs(du - du0), abs(dv - dv0)) >= 3), default=float("nan"))
        return {"lag_u_um": lu, "lag_v_um": lv, "corr": float(-res.fun), "on_search_boundary": bool(max(abs(lu), abs(lv)) >= (SEARCH_VX - 0.25) * self.pitch),
                "highest_corr_three_or_more_voxels_away": float(second)}


def trend(lags: list[tuple[float, float]]) -> dict[str, Any]:
    sep = np.array([2.0 * nu for nu in NU_VX])
    Lm = np.asarray(lags, dtype=np.float64)
    n4 = float(np.hypot(*Lm[-1]))
    if n4 < 0.25:
        return {"outermost_lag_um": n4, "defined": False}
    uh = Lm[-1] / n4
    ell = Lm @ uh
    perp = Lm - np.outer(ell, uh)
    X = np.stack([np.ones_like(sep), sep], axis=1)
    (d, s), *_ = np.linalg.lstsq(X, ell, rcond=None)
    fit4 = float(d + s * sep[-1])
    return {"outermost_lag_um": n4, "defined": True, "lag_along_um": [float(x) for x in ell], "largest_offset_across_um": float(np.abs(np.hypot(perp[:, 0], perp[:, 1])).max()),
            "intercept_d_um": float(d), "slope_s_um_per_vx": float(s), "trend_share": float(s * sep[-1] / fit4) if abs(fit4) > 1e-9 else float("nan"),
            "innermost_over_outermost": float(ell[0] / ell[-1]), "direction_uv": [float(uh[0]), float(uh[1])]}


def _q(vals: list[Optional[float]]) -> Optional[dict[str, Any]]:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return None
    qs = np.quantile(v, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {"n": int(v.size), **{k: round(float(x), 4) for k, x in zip(("min", "q05", "q25", "median", "q75", "q95", "max"), qs)}}


def group_of(material: str) -> str:
    if material.startswith("oblique_"):
        return "oblique shared structure"
    if material.startswith("mixture_"):
        return "mixture: oblique structure beside a real 18 um shift"
    return "real sheet displacement"


def main() -> int:
    runtime = G.assert_governed_runtime()
    import gaal11_flat_lib as F

    L = F.L
    assert '"limit": 0.25' in (HERE / "n9_span_guard_spec.json").read_text(encoding="utf-8")
    csv.field_size_limit(2**31 - 1)
    with open(ROWS, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    recorded: dict[tuple, set] = {}
    passing: Counter = Counter()  # oblique rows exp1010 decided whose two span ratios are both formed and at most the frozen limit
    for r in rows:
        recorded.setdefault((int(r["world"]), r["family"], r["material"]), set()).add(r["volume_sha256_16"])
        if r["truth_class"] == "NO_CORRESPONDENCE" and r["exp1010_psdfb_verdict"] in DEC and r["drop1_span_ratio"] not in ("", "None") and r["drop2_span_ratio"] not in ("", "None") \
                and max(float(r["drop1_span_ratio"]), float(r["drop2_span_ratio"])) <= FROZEN_LIMIT:
            passing[(int(r["world"]), r["family"], r["material"])] += 1
    t0 = time.time()
    entries: list[dict[str, Any]] = []
    n = L.N_XY
    c_off = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    for world in range(RC.N_WORLDS):
        for family in L.FAMILIES:
            if (world, family, "oblique_common80_var_s2") not in recorded:
                continue
            w = RC.oblique_world_n9(RC.NS_GUARD_CONFIRM, world, family, source_id=world)
            pitch, dv_uv = float(w["pitch"]), w["dv_uv"]
            mask = np.hypot((yy - c_off) * pitch, (xx - c_off) * pitch) <= TARGET_RADIUS_UM
            seen: set = set()
            for case in w["cases"]:
                mat = case["material"]
                if mat in seen:
                    continue
                seen.add(mat)
                vol = case["vol"]
                sha16 = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()[:16]
                assert recorded[(world, family, mat)] == {sha16}, ("the rebuilt volume is not the one the battery evaluated", world, family, mat)
                pairs = [Pair(plane(vol, L.MID - nu), plane(vol, L.MID + nu), mask, pitch).best() for nu in NU_VX]
                tr = trend([(p["lag_u_um"], p["lag_v_um"]) for p in pairs])
                entries.append({
                    "world": world, "family": family, "pitch_um": pitch, "material": mat, "group": group_of(mat), "true_shift_um": case.get("true_shift_ab_um"), "slope_um_per_vx": case.get("shear_um_per_vx"),
                    "drift_direction_uv": [round(float(x), 4) for x in dv_uv], "oblique_rows_passing_the_frozen_span_test": int(passing.get((world, family, mat), 0)),
                    "pairs": [{"nu_vx": nu, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}} for nu, p in zip(NU_VX, pairs)],
                    "trend": {k: ([round(float(x), 4) for x in v] if isinstance(v, list) else (round(v, 4) if isinstance(v, float) else v)) for k, v in tr.items()},
                })
            print(f"[{time.time() - t0:7.1f}s] world {world:2d} {family[:2]} pitch {pitch:g}: {len(seen)} materials", flush=True)

    def sel(pred) -> list[dict[str, Any]]:
        return [e for e in entries if pred(e)]

    def block(es: list[dict[str, Any]]) -> dict[str, Any]:
        d = [e for e in es if e["trend"].get("defined")]
        return {"unit_materials": len(es), "units": len({(e["world"], e["family"]) for e in es}), "outermost_lag_too_small_to_define_a_direction": len(es) - len(d),
                "any_pair_on_the_search_boundary": sum(1 for e in es if any(p["on_search_boundary"] for p in e["pairs"])),
                "trend_share": _q([e["trend"]["trend_share"] for e in d]), "innermost_over_outermost": _q([e["trend"]["innermost_over_outermost"] for e in d]),
                "slope_s_um_per_vx": _q([e["trend"]["slope_s_um_per_vx"] for e in d]), "intercept_d_um": _q([e["trend"]["intercept_d_um"] for e in d]),
                "largest_offset_across_um": _q([e["trend"]["largest_offset_across_um"] for e in d]), "peak_corr_innermost_pair": _q([e["pairs"][0]["corr"] for e in es]), "peak_corr_outermost_pair": _q([e["pairs"][-1]["corr"] for e in es])}

    mats = sorted({e["material"] for e in entries}, key=lambda m: (group_of(m), m.split("_var_")[0] if "_var_" in m else m, float(m.rsplit("_s", 1)[1]) if "_var_s" in m else 0.0))
    obl, real, mix = sel(lambda e: e["group"].startswith("oblique")), sel(lambda e: e["group"].startswith("real")), sel(lambda e: e["group"].startswith("mixture"))
    units = sorted({(e["world"], e["family"]) for e in entries})

    def separated(lim: float) -> dict[str, Any]:
        def ok_obl(e: dict[str, Any]) -> bool:
            return bool(e["trend"].get("defined") and e["trend"]["trend_share"] > lim)

        def ok_real(e: dict[str, Any]) -> bool:
            return bool(e["trend"].get("defined") and e["trend"]["trend_share"] <= lim)

        return {"oblique_unit_materials_above": [sum(1 for e in obl if ok_obl(e)), len(obl)], "real_unit_materials_at_or_below": [sum(1 for e in real if ok_real(e)), len(real)],
                "units_with_every_oblique_material_above": sum(1 for u in units if all(ok_obl(e) for e in obl if (e["world"], e["family"]) == u)),
                "units_with_every_real_material_at_or_below": sum(1 for u in units if all(ok_real(e) for e in real if (e["world"], e["family"]) == u)),
                "oblique_unit_materials_at_or_below_listed": [f"w{e['world']} {e['family'][:2]} {e['material']} share {e['trend'].get('trend_share')}" for e in obl if not ok_obl(e)][:40],
                "real_unit_materials_above_listed": [f"w{e['world']} {e['family'][:2]} {e['material']} share {e['trend'].get('trend_share')}" for e in real if not ok_real(e)][:40]}

    doc = {
        "what": "post hoc, descriptive, no bar: the lag of best match of each outer-station pair against the pair's separation, on the worlds of Run C (already drawn and evaluated); flat charts, raw planes, linear interpolation in depth",
        "runtime": runtime,
        "namespace_already_drawn": RC.NS_GUARD_CONFIRM, "units": len(units), "unit_materials": len(entries), "station_offsets_vx": list(NU_VX), "separations_vx": [2.0 * nu for nu in NU_VX],
        "target_disk_radius_um": TARGET_RADIUS_UM, "search_vx": SEARCH_VX, "every_rebuilt_volume_matches_the_recorded_sha256_prefix": True,
        "expected_if_ideal": {"real sheet displacement": {"trend_share": 0.0, "innermost_over_outermost": 1.0}, "oblique shared structure": {"trend_share": 1.0, "innermost_over_outermost": round(NU_VX[0] / NU_VX[-1], 4)}},
        "by_group": {"oblique shared structure": block(obl), "real sheet displacement": block(real), "mixture: oblique structure beside a real 18 um shift": block(mix)},
        "by_material": {m: block(sel(lambda e, m=m: e["material"] == m)) for m in mats},
        "by_pitch": {f"{p:g}|{g}": block(sel(lambda e, p=p, g=g: e["pitch_um"] == p and e["group"] == g)) for p in sorted({e["pitch_um"] for e in entries}) for g in ("oblique shared structure", "real sheet displacement")},
        "by_family": {f"{f_[:2]}|{g}": block(sel(lambda e, f_=f_, g=g: e["family"] == f_ and e["group"] == g)) for f_ in sorted({e["family"] for e in entries}) for g in ("oblique shared structure", "real sheet displacement")},
        "unit_materials_with_oblique_rows_that_pass_the_frozen_span_test": [
            {"world": e["world"], "family": e["family"], "material": e["material"], "rows_passing": e["oblique_rows_passing_the_frozen_span_test"], "trend_share": e["trend"].get("trend_share"),
             "innermost_over_outermost": e["trend"].get("innermost_over_outermost"), "lag_along_um": e["trend"].get("lag_along_um"), "slope_s_um_per_vx": e["trend"].get("slope_s_um_per_vx"), "intercept_d_um": e["trend"].get("intercept_d_um")}
            for e in obl if e["oblique_rows_passing_the_frozen_span_test"] > 0],
        "a_limit_on_the_trend_share_read_on_these_worlds_no_bar": {f"{lim:g}": separated(lim) for lim in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)},
        "entries": entries,
    }
    sha = G.write_json(OUT, doc)
    brief = {k: v for k, v in doc.items() if k != "entries"}
    print(json.dumps(brief, indent=1))
    print(OUT.name, "sha256", sha, f"| {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
