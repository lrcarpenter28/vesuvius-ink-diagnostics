"""POST HOC, descriptive, not pre-registered.  What does the evaluator's own demixed image pair look like on an
oblique row whose fitted displacement does not move with the stencil?

`n9_posthoc_world20_station_correlation.py` looks at the station planes of the world.  This script looks one step
later, at the two images the frozen evaluator actually registers: the demixed pair it builds from its outer stations
(`la`, `lb`), captured with the tap the arm already uses, at the frozen stencil and at the two reduced stencils.
The evaluator is the committed one, unmodified; only the number of extra outer stations is rebound for the reduced
runs, exactly as the frozen arm does it.  The world is one already drawn and evaluated in Run C (no new draw).

For each stencil it reports the normalised correlation of `la(x)` with `lb(x + lag)` over the target disk on a 2 um
lag grid: the highest local maxima, the value where the evaluator's fit ended, and the value where an oblique
structure alone would put the match under the plain-logistic span.

Usage:  python -B -W error::RuntimeWarning n9_posthoc_demixed_pair_correlation.py --world 20 --family F3_voronoi_cellular --material oblique_common50_var_s3 --offset off_+18
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import n9_span_guard_confirmation as RC  # noqa: E402  (frozen module: its world builder is reused, nothing is run)

C, G, X = A.C, A.G, A.X
ROWS = HERE / "n9_span_guard_confirmation_rows.csv"
LAG_MAX_UM, LAG_STEP_UM = 44.0, 2.0


def corr_surface(la: np.ndarray, lb: np.ndarray, ma: np.ndarray, mb: np.ndarray, pitch: float) -> dict[str, Any]:
    lags = np.arange(-LAG_MAX_UM, LAG_MAX_UM + 1e-9, LAG_STEP_UM)
    out = np.full((lags.size, lags.size), np.nan)
    n_used = np.zeros((lags.size, lags.size), dtype=int)
    lb0, mbf = np.where(mb, lb, 0.0), mb.astype(np.float64)
    for i, lv in enumerate(lags):  # v = row axis
        for j, lu in enumerate(lags):  # u = column axis
            sh = (-lv / pitch, -lu / pitch)
            bs = ndi.shift(lb0, sh, order=1, mode="constant", cval=0.0)
            ms = ndi.shift(mbf, sh, order=1, mode="constant", cval=0.0)
            m = ma & (ms > 0.999)
            if int(m.sum()) < 100:
                continue
            av, bv = la[m] - la[m].mean(), bs[m] - bs[m].mean()
            den = math.sqrt(float((av * av).sum()) * float((bv * bv).sum()))
            out[i, j] = float((av * bv).sum() / den) if den > 0 else np.nan
            n_used[i, j] = int(m.sum())
    return {"lags_um": lags, "corr": out, "n": n_used}


def peaks(cs: dict[str, Any], n: int = 4) -> list[dict[str, float]]:
    lags, c = cs["lags_um"], np.where(np.isfinite(cs["corr"]), cs["corr"], -9.0)
    mx = (c == ndi.maximum_filter(c, size=5, mode="nearest")) & (c > -1.0)
    idx = sorted(((float(c[i, j]), i, j) for i, j in zip(*np.nonzero(mx))), reverse=True)[:n]
    return [{"corr": round(v, 4), "lag_u_um": float(lags[j]), "lag_v_um": float(lags[i]), "pixels": int(cs["n"][i, j])} for v, i, j in idx]


def at(cs: dict[str, Any], u: float, v: float) -> Any:
    lags = cs["lags_um"]
    x = cs["corr"][int(np.argmin(np.abs(lags - v))), int(np.argmin(np.abs(lags - u)))]
    return None if not np.isfinite(x) else round(float(x), 4)


def main() -> int:
    G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=20)
    ap.add_argument("--family", default="F3_voronoi_cellular")
    ap.add_argument("--material", default="oblique_common50_var_s3")
    ap.add_argument("--offset", default="off_+18")
    ap.add_argument("--direction", default="A_to_B")
    args = ap.parse_args()
    import gaal11_flat_lib as F

    L, CV = F.L, F.CV
    w = RC.oblique_world_n9(RC.NS_GUARD_CONFIRM, args.world, args.family, source_id=args.world)
    cs_ = [c for c in w["cases"] if c["material"] == args.material and c["offset_label"] == args.offset]
    assert len(cs_) == 1
    case = cs_[0]
    with open(ROWS, newline="", encoding="utf-8") as fh:
        row = [r for r in csv.DictReader(fh) if int(r["world"]) == args.world and r["family"] == args.family and r["material"] == args.material
               and r["offset_label"] == args.offset and r["direction"] == args.direction]
    assert len(row) == 1
    row = row[0]
    pitch, dv_uv, sd, slope = w["pitch"], w["dv_uv"], w["surrogate_seed"], float(case.get("shear_um_per_vx") or 0.0)  # 0 on a real shift: the "oblique prediction" is then not meaningful
    rev = args.direction == "B_to_A"
    vol = case["vol"]
    vy = vol[::-1].copy() if rev else vol
    p_uv = (-case["prop_uv_ab"]) if rev else case["prop_uv_ab"]
    prop = CV.ProposalFit(args.direction, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    sa = CV._build_surface_grid("A", vy, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
    sb = CV._build_surface_grid("B", vy, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
    tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
    _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
    vs = L.make_unified_dense_ray_sampler(vy, vy, pitch_um=pitch)
    sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
    kw = dict(surrogate_seed=int(sd), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=2)
    X.install_tap()
    A.install_psd_fallback()
    sgn = -1.0 if rev else 1.0  # into the frame of the un-reversed volume
    doc: dict[str, Any] = {
        "what": "post hoc look at the demixed image pair the frozen evaluator registers, on one row already evaluated in Run C; descriptive, no bar",
        "world": args.world, "family": args.family, "material": args.material, "proposal": args.offset, "direction": args.direction, "pitch_um": pitch,
        "drift_direction_uv": [round(float(x), 4) for x in dv_uv], "slope_um_per_vx": slope, "true_shift_ab_um": case.get("true_shift_ab_um"),
        "true_shift_uv_um_in_this_run": None if case.get("true_shift_ab_um") is None else [round(sgn * float(case["true_shift_ab_um"]) * float(x), 2) for x in dv_uv], "row_verdicts": {k: row[k] for k in ("exp1010_psdfb_verdict", "x11_verdict", "x11g_verdict", "x12_verdict")},
        "lag_grid_um": {"max": LAG_MAX_UM, "step": LAG_STEP_UM}, "stencils": [],
    }
    try:
        for drop in (0, 1, 2):
            rec, cap = A._frozen_eval(vs, sa0, sb0, tgt, prop, **kw) if drop == 0 else A._reduced_eval(3 - drop, vs, sa0, sb0, tgt, prop, **kw)
            ps = (rec.get("profile_summary") or {})
            ent: dict[str, Any] = {"outer_stations_dropped": drop, "verdict_with_two_null_draws": rec.get("verdict"), "reason": rec.get("reason"),
                                   "n_outer_stations": ps.get("n_outer_stations"), "fitted_width_vx": ps.get("w_hat"), "nu_outer_means_vx": ps.get("nu_outer_means_vx")}
            ds = A.displacement_stats(cap)
            if not ds.get("available"):
                ent["no_demixed_pair"] = ds.get("why")
                doc["stencils"].append(ent)
                continue
            col_u, col_v = ("d_inv_med_u_um", "d_inv_med_v_um") if drop == 0 else (f"drop{drop}_inv_med_u_um", f"drop{drop}_inv_med_v_um")
            if row.get(col_u) not in ("", "None", None):  # the same fit as the battery recorded
                assert abs(float(row[col_u]) - ds["inv_med_u_um"]) < 2e-3 and abs(float(row[col_v]) - ds["inv_med_v_um"]) < 2e-3, (row[col_u], row[col_v], ds)
            # the recorded statistic is the inverse map; in a reversed run the volume is flipped as well
            fitted = [-ds["inv_med_u_um"], -ds["inv_med_v_um"]]
            span = A.plain_logistic_span(ps.get("nu_outer_means_vx") or [], ps.get("w_hat"))
            la, lb, ma_a, mb_a = (np.asarray(x) for x in cap["anchor_args"][:4])
            disk = np.asarray(tgt, dtype=bool) & ma_a.astype(bool) & np.isfinite(la)
            cs = corr_surface(np.where(np.isfinite(la), la, 0.0), np.where(np.isfinite(lb), lb, 0.0), disk, mb_a.astype(bool) & np.isfinite(lb), pitch)
            pred = None if (span is None or slope == 0.0) else [sgn * slope * span * float(dv_uv[0]), sgn * slope * span * float(dv_uv[1])]
            ent.update({
                "fitted_forward_displacement_uv_um_in_this_run": [round(x, 2) for x in fitted],
                "plain_logistic_span_vx": None if span is None else round(span, 3),
                "oblique_structure_alone_predicts_uv_um_in_this_run": None if pred is None else [round(x, 2) for x in pred],
                "disk_pixels": int(disk.sum()),
                "demixed_pair_top_local_maxima": peaks(cs),
                "demixed_pair_corr_at_the_fitted_displacement": at(cs, fitted[0], fitted[1]),
                "demixed_pair_corr_at_the_oblique_prediction": None if pred is None else at(cs, pred[0], pred[1]),
            })
            fit = (cap.get("inner_out") or {}).get("fit") or {}
            th = fit.get("theta_phys")
            if th is not None:
                ent["fit_theta_phys"] = [round(float(x), 4) for x in np.asarray(th, dtype=np.float64).ravel()]
            doc["stencils"].append(ent)
    finally:
        A.remove_psd_fallback()
    out = HERE / f"n9_posthoc_demixed_pair_world{args.world}_{args.family[:2]}_{args.material}_{args.offset.replace('+', 'p').replace('-', 'm')}_{args.direction}.json"
    sha = G.write_json(out, doc)
    print(json.dumps(doc, indent=1))
    print(out.name, "sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
