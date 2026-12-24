"""POST HOC, descriptive, not pre-registered: the station-pair lag line of section 4.6, read on the worlds of Probe T.

Run after Probe T has been scored.  It draws no new entropy: the worlds of namespace `10696118` are built again with
the probe's frozen builder, and every rebuilt volume is checked against the SHA-256 prefix the probe recorded.

Why.  Probe T asks what the evaluator and the two span tests do with a REAL match seen along a tilted normal.  A test
that abstains when the displacement moves with the stencil is safe there and decides nothing.  The line of section 4.6
does something else with the same information: it fits

    lag(separation) = d + g * separation

to the lags of the four outer-station pairs.  `d`, the lag at zero separation, is what a displaced sheet contributes;
`g` is what a drift with depth contributes, whatever causes it.  On Run C's worlds (`n9_posthoc_station_pair_lag_
trend.json`) `d` read the real shift on displaced sheets and about zero on a shared oblique structure.  This script
reads `d` and `g` where both are present at once: a real 18 um shift AND a drift of every texture.

What it does, per unit and material, with the functions of `n9_posthoc_station_pair_lag_trend.py`:
  * the plane on the A side and on the B side of each outer-station pair (1.75, 2.75, 3.75 and 4.75 voxels from the
    midpoint, linear interpolation in depth), and the lag of best match over the target disk;
  * a least-squares line through the four lag VECTORS against the separation (two components, so that a tilt across
    the shift is read as well as one along it);
  * `d` against the real shift, `g` against the applied tilt.

The search window is widened from 5 to 7 voxels: at 3 um per voxel along the shift the outermost pair is 46 um apart.

IT IS NOT A GUARD AND NOT A DESIGN.  Nothing is frozen, no limit is read, no layer is built, and the worlds drift
rigidly, so the line is there by construction.  What the numbers add is how well `d` and `g` can be read at the
evaluator's disk size and noise level.  Simplifications, all mine: raw planes, linear interpolation in depth, no
filtering, flat charts only, one global maximum per pair.

    python -B -W error::RuntimeWarning n9_posthoc_tilt_station_pair_intercept.py [--selftest]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import n9_posthoc_station_pair_lag_trend as SP  # noqa: E402  (its plane reader and its pair search are reused)
import n9_tilted_normal_probe as TP  # noqa: E402  (frozen module: its world builder is reused, nothing is evaluated)

C, G = A.C, A.G
SEARCH_VX_HERE = 7
STEM = "n9_posthoc_tilt_station_pair_intercept"


def line_fit(lags: list[tuple[float, float]]) -> dict[str, Any]:
    """Least squares `lag = d + g * separation` on both components.  `d` in um, `g` in um per voxel of separation."""
    sep = np.array([2.0 * nu for nu in SP.NU_VX])
    Y = np.asarray(lags, dtype=np.float64)
    X = np.stack([np.ones_like(sep), sep], axis=1)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ coef
    return {"d_uv": coef[0], "g_uv": coef[1], "largest_residual_um": float(np.abs(np.hypot(resid[:, 0], resid[:, 1])).max())}


def _q(vals: list[Optional[float]]) -> Optional[list[float]]:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    return None if v.size == 0 else [round(float(x), 3) for x in np.quantile(v, [0.0, 0.05, 0.5, 0.95, 1.0])]


def main() -> int:
    runtime = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="the probe's two self-test worlds (already seen), one slope; checks the code path")
    a = ap.parse_args()
    import gaal11_flat_lib as F

    L = F.L
    SP.SEARCH_VX = SEARCH_VX_HERE  # the pair search reads this name when it is called
    stem_rows = f"{TP.STEM}_selftest_rows.csv" if a.selftest else f"{TP.STEM}_rows.csv"
    rows_p = HERE / stem_rows
    assert rows_p.exists(), "Probe T must have been run and scored first"
    if not a.selftest:
        summ = json.loads((HERE / f"{TP.STEM}_summary.json").read_text(encoding="utf-8"))
        assert summ["is_selftest_not_the_frozen_run"] is False and summ["units_failed_to_run"] == [] and summ["rows_csv_sha256"] == G.sha256_file(rows_p), "the probe's summary does not match its rows"
    csv.field_size_limit(2**31 - 1)
    with open(rows_p, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    recorded: dict[tuple, set] = {}
    for r in rows:
        recorded.setdefault((int(r["world"]), r["family"], r["material"]), set()).add(r["volume_sha256_16"])
    ns = int(C.NS11_SELFTEST) if a.selftest else TP.NS_TILT
    units = sorted({(w, f) for w, f, _ in recorded})
    kw = dict(slopes=(2.0,), directions=("along", "across")) if a.selftest else {}
    n = L.N_XY
    c_off = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    t0 = time.time()
    entries: list[dict[str, Any]] = []
    for world, family in units:
        A.refuse_reserved(ns, world)
        w = TP.tilted_world_n9(ns, world, family, source_id=world, **kw)
        pitch, dv_uv = float(w["pitch"]), np.asarray(w["dv_uv"], dtype=np.float64)
        mask = np.hypot((yy - c_off) * pitch, (xx - c_off) * pitch) <= SP.TARGET_RADIUS_UM
        seen: set = set()
        for case in w["cases"]:
            mat = case["material"]
            if mat in seen:
                continue
            seen.add(mat)
            vol = case["vol"]
            sha16 = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()[:16]
            assert recorded[(world, family, mat)] == {sha16}, ("the rebuilt volume is not the one the probe evaluated", world, family, mat)
            pairs = [SP.Pair(SP.plane(vol, L.MID - nu), SP.plane(vol, L.MID + nu), mask, pitch).best() for nu in SP.NU_VX]
            fit = line_fit([(p["lag_u_um"], p["lag_v_um"]) for p in pairs])
            s, t_uv = float(case["shear_um_per_vx"]), np.asarray(case["tilt_uv"], dtype=np.float64)
            d_true, g_true = float(TP.SHIFT_UM) * dv_uv, s * t_uv
            d, g = fit["d_uv"], fit["g_uv"]
            entries.append({
                "world": world, "family": family, "pitch_um": pitch, "material": mat, "tilt_direction": case["tilt_direction"], "tilt_slope_um_per_vx": s,
                "pairs": [{"nu_vx": nu, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()}} for nu, p in zip(SP.NU_VX, pairs)],
                "any_pair_on_the_search_boundary": bool(any(p["on_search_boundary"] for p in pairs)),
                "d_uv_um": [round(float(x), 4) for x in d], "d_true_uv_um": [round(float(x), 4) for x in d_true], "d_error_um": round(float(np.hypot(*(d - d_true))), 4),
                "d_along_the_shift_um": round(float(d @ dv_uv), 4), "d_across_the_shift_um": round(float(-d[0] * dv_uv[1] + d[1] * dv_uv[0]), 4), "d_norm_um": round(float(np.hypot(*d)), 4),
                "g_uv_um_per_vx": [round(float(x), 4) for x in g], "g_error_um_per_vx": round(float(np.hypot(*(g - g_true))), 4),
                "g_along_the_tilt_um_per_vx": None if s == 0 else round(float(g @ t_uv), 4), "g_norm_um_per_vx": round(float(np.hypot(*g)), 4),
                "outermost_lag_norm_um": round(float(np.hypot(pairs[-1]["lag_u_um"], pairs[-1]["lag_v_um"])), 4),
                "outermost_lag_error_against_the_shift_um": round(float(np.hypot(pairs[-1]["lag_u_um"] - d_true[0], pairs[-1]["lag_v_um"] - d_true[1])), 4),
                "largest_residual_of_the_line_um": round(fit["largest_residual_um"], 4), "peak_corr_innermost|outermost": [round(pairs[0]["corr"], 4), round(pairs[-1]["corr"], 4)],
            })
        print(f"[{time.time() - t0:7.1f}s] world {world:4d} {family[:2]} pitch {pitch:g}: {len(seen)} materials", flush=True)

    def block(es: list[dict[str, Any]]) -> dict[str, Any]:
        return {"unit_materials": len(es), "units": len({(e["world"], e["family"]) for e in es}), "any_pair_on_the_search_boundary": sum(1 for e in es if e["any_pair_on_the_search_boundary"]),
                "d_error_um_min_q05_median_q95_max": _q([e["d_error_um"] for e in es]), "d_along_the_shift_um": _q([e["d_along_the_shift_um"] for e in es]), "d_across_the_shift_um": _q([e["d_across_the_shift_um"] for e in es]),
                "d_norm_um": _q([e["d_norm_um"] for e in es]), "g_error_um_per_vx": _q([e["g_error_um_per_vx"] for e in es]), "g_along_the_tilt_um_per_vx": _q([e["g_along_the_tilt_um_per_vx"] for e in es]),
                "g_norm_um_per_vx": _q([e["g_norm_um_per_vx"] for e in es]), "outermost_lag_error_against_the_shift_um": _q([e["outermost_lag_error_against_the_shift_um"] for e in es]),
                "largest_residual_of_the_line_um": _q([e["largest_residual_of_the_line_um"] for e in es]), "peak_corr_outermost_pair": _q([e["peak_corr_innermost|outermost"][1] for e in es]),
                "d_below_one_voxel_unit_materials": sum(1 for e in es if e["d_norm_um"] < e["pitch_um"]), "d_error_above_5um_unit_materials": sum(1 for e in es if e["d_error_um"] > 5.0)}

    cells = sorted({(e["tilt_direction"], e["tilt_slope_um_per_vx"]) for e in entries}, key=lambda c: (("none", "along", "against", "across").index(c[0]), c[1]))
    tilted = [e for e in entries if e["tilt_direction"] != "none"]
    doc = {
        "what": ("post hoc, descriptive, no bar: a line through the lags of the four outer-station pairs against their separation, on the worlds of Probe T (already drawn and scored). "
                 "d is the lag at zero separation, g the drift per voxel of separation. Raw planes, linear interpolation in depth, flat charts. Not a guard, not a design."),
        "is_selftest_code_path_only": bool(a.selftest), "runtime": runtime, "namespace_already_drawn": ns, "rows_file": stem_rows, "rows_file_sha256": G.sha256_file(rows_p),
        "units": len(units), "unit_materials": len(entries), "station_offsets_vx": list(SP.NU_VX), "search_vx": SEARCH_VX_HERE, "target_disk_radius_um": SP.TARGET_RADIUS_UM,
        "every_rebuilt_volume_matches_the_recorded_sha256_prefix": True, "real_shift_um": TP.SHIFT_UM,
        "module_sha256": {n_: G.sha256_file(HERE / n_) for n_ in (f"{STEM}.py", "n9_posthoc_station_pair_lag_trend.py", "n9_tilted_normal_probe.py")},
        "by_cell": {f"{d_}|{s:g}": block([e for e in entries if e["tilt_direction"] == d_ and e["tilt_slope_um_per_vx"] == s]) for d_, s in cells},
        "all_tilted": block(tilted), "by_pitch_tilted": {f"{p:g}": block([e for e in tilted if e["pitch_um"] == p]) for p in sorted({e["pitch_um"] for e in tilted})},
        "by_family_tilted": {f_[:2]: block([e for e in tilted if e["family"] == f_]) for f_ in sorted({e["family"] for e in tilted})},
        "entries": entries,
    }
    out = HERE / (f"{STEM}_selftest.json" if a.selftest else f"{STEM}.json")
    sha = G.write_json(out, doc)
    for k, v in doc["by_cell"].items():
        print(k, json.dumps(v))
    print("all tilted", json.dumps(doc["all_tilted"]))
    print(out.name, "sha256", sha, f"| {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
