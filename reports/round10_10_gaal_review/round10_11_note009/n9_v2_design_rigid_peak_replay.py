"""DESIGN STAGE for a second span test, on worlds ALREADY SEEN (Run C, namespace `10696115`).  Not a confirmation.

Run C missed its bar C1 in one unit.  The frozen guard tests the displacement that the evaluator's FIT reports, and on
13 oblique decided rows in 4 units that displacement does not move when outer stations are dropped, although the
image pair the evaluator registers still shows the oblique structure: the lag of best match of the demixed pair moves
with the stencil as the span predicts (`n9_posthoc_demixed_pair_correlation.py`, six rows).

This script measures that on every row of Run C that the frozen evaluator decided.  For each such row it runs the
untouched evaluator again at the frozen stencil and at the two reduced stencils (two null draws each, the fit only;
exactly what the frozen arm does), takes the demixed image pair of each run from the tap the arm already uses, and
finds the lag of best match of the pair inside the target disk: a search over whole voxels within 6 voxels of zero,
then a continuous refinement with cubic interpolation.  With that lag `m_rigid` in place of the fit's median
displacement it forms the same quantities as the frozen guard:

    along_rel_k = ((m - m(k)) . m) / |m|^2      pred_k = 1 - L(k) / L      ratio_k = along_rel_k / pred_k

The frozen guard's own ratios are recomputed beside them and checked against the row table of Run C.

Every number this script produces describes rows that have been seen.  Whatever rule is read off them is a design
choice made on seen worlds and needs its own freeze and its own fresh namespace.

    python -B -W error::RuntimeWarning n9_v2_design_rigid_peak_replay.py --workers 3
"""

from __future__ import annotations

import argparse
import csv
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
import gaal12_pool as P  # noqa: E402
import n9_span_guard_confirmation as RC  # noqa: E402  (frozen module: its world builder is reused, nothing of it is run)

C, G, X = A.C, A.G, A.X
ROWS = HERE / "n9_span_guard_confirmation_rows.csv"
STEM = "n9_v2_design_rigid_peak_replay"
SEARCH_VX, MARGIN_VX, MIN_PIXELS = 6, 10, 100
DEC = A.DEC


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
        self.n_eval = 0

    def corr(self, lu: float, lv: float) -> tuple[float, int]:
        self.n_eval += 1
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


def _ratio(m: Optional[tuple], mk: Optional[tuple], pred: Optional[float]) -> tuple[Optional[float], Optional[float]]:
    """`(along_rel, ratio)` as the frozen guard forms them."""
    if m is None or mk is None:
        return None, None
    n2 = m[0] * m[0] + m[1] * m[1]
    if n2 <= 0:
        return None, None
    along = ((m[0] - mk[0]) * m[0] + (m[1] - mk[1]) * m[1]) / n2
    return along, (None if (pred is None or abs(pred) < A.PF_MIN) else along / pred)


def _unit(args: tuple) -> list[dict[str, Any]]:
    world, family = args
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    L, CV = F.L, F.CV
    csv.field_size_limit(2**31 - 1)
    with open(ROWS, newline="", encoding="utf-8") as fh:
        todo = [r for r in csv.DictReader(fh) if int(r["world"]) == world and r["family"] == family and r["exp1010_psdfb_verdict"] in DEC]
    if not todo:
        return []
    w = RC.oblique_world_n9(RC.NS_GUARD_CONFIRM, world, family, source_id=world)
    pitch, sd = float(w["pitch"]), int(w["surrogate_seed"])
    cases = {(c["material"], c["offset_label"]): c for c in w["cases"]}
    X.install_tap()
    A.install_psd_fallback()
    scene: dict[tuple, tuple] = {}
    out: list[dict[str, Any]] = []
    try:
        for r in todo:
            case = cases[(r["material"], r["offset_label"])]
            rev = r["direction"] == "B_to_A"
            key = (r["material"], rev)
            if key not in scene:
                vy = case["vol"][::-1].copy() if rev else case["vol"]
                sa = CV._build_surface_grid("A", vy, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
                sb = CV._build_surface_grid("B", vy, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
                tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                vs = L.make_unified_dense_ray_sampler(vy, vy, pitch_um=pitch)
                sa0, sb0, _ = L.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                scene = {key: (sa, sb, tgt, vs, sa0, sb0)}  # one scene in memory at a time
            sa, sb, tgt, vs, sa0, sb0 = scene[key]
            p_uv = (-case["prop_uv_ab"]) if rev else case["prop_uv_ab"]
            prop = CV.ProposalFit(r["direction"], np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
            kw = dict(surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=A.N_NULL_REDUCED)
            runs: list[dict[str, Any]] = []
            for drop in (0, 1, 2):
                n_frozen = int(r["n_outer_stations"]) if r["n_outer_stations"] not in ("", "None") else 0
                if drop > 0 and n_frozen - drop < 2:
                    runs.append({"available": False, "why": "fewer than two outer stations would remain"})
                    continue
                rec, cap = A._frozen_eval(vs, sa0, sb0, tgt, prop, **kw) if drop == 0 else A._reduced_eval(n_frozen - 1 - drop, vs, sa0, sb0, tgt, prop, **kw)
                ps = rec.get("profile_summary") or {}
                ds = A.displacement_stats(cap)
                if not ds.get("available"):
                    runs.append({"available": False, "why": f"no fit: {rec.get('reason')}"})
                    continue
                la, lb, ma_a, mb_a = (np.asarray(x) for x in cap["anchor_args"][:4])
                pk = RigidPeak(la, lb, ma_a, mb_a, tgt, pitch).best()
                runs.append({"available": True, "w_hat": ps.get("w_hat"), "nu": ps.get("nu_outer_means_vx"), "n_outer_stations": ps.get("n_outer_stations"),
                             "fit_u": ds["inv_med_u_um"], "fit_v": ds["inv_med_v_um"], "peak": pk})
            row: dict[str, Any] = {k: r[k] for k in ("world", "family", "pitch_um", "material", "truth_class", "offset_label", "direction", "true_shift_um", "shear_um_per_vx",
                                                     "exp1010_psdfb_verdict", "x11_verdict", "x11g_verdict", "x12_verdict", "x12_reason", "n_outer_stations", "w_hat",
                                                     "drop1_span_ratio", "drop2_span_ratio", "drop1_rel_diff", "drop2_rel_diff", "d_gate_um", "lin_frob")}
            r0 = runs[0]
            row["frozen_run_available"] = bool(r0.get("available"))
            if r0.get("available"):
                assert abs(float(r["d_inv_med_u_um"]) - r0["fit_u"]) < 2e-3 and abs(float(r["d_inv_med_v_um"]) - r0["fit_v"]) < 2e-3, "this replay is not the fit the battery recorded"
                pk0 = r0["peak"]
                row.update({"fit_u_um": round(r0["fit_u"], 4), "fit_v_um": round(r0["fit_v"], 4), "peak_available": bool(pk0.get("available"))})
                if pk0.get("available"):
                    # the fit statistic is the inverse map, the peak is a forward lag: opposite signs for the same displacement
                    row.update({"peak_u_um": round(pk0["lag_u_um"], 4), "peak_v_um": round(pk0["lag_v_um"], 4), "peak_corr": round(pk0["corr"], 4), "peak_pixels": pk0["pixels"],
                                "peak_on_search_boundary": pk0["on_search_boundary"], "peak_second_corr": round(pk0["highest_corr_three_or_more_voxels_away"], 4),
                                "peak_minus_fit_forward_um": round(math.hypot(pk0["lag_u_um"] + r0["fit_u"], pk0["lag_v_um"] + r0["fit_v"]), 4)})
                for drop in (1, 2):
                    rk = runs[drop]
                    if not rk.get("available"):
                        row[f"drop{drop}_why_unavailable"] = rk.get("why")
                        continue
                    pred = A.span_prediction(r0["nu"] or [], r0["w_hat"], rk["w_hat"], drop)
                    al, ra = _ratio((r0["fit_u"], r0["fit_v"]), (rk["fit_u"], rk["fit_v"]), pred)
                    row.update({f"drop{drop}_w_hat": rk["w_hat"], f"drop{drop}_span_pred": None if pred is None else round(pred, 5),
                                f"drop{drop}_fit_along_rel": None if al is None else round(al, 5), f"drop{drop}_fit_ratio": None if ra is None else round(ra, 5)})
                    if ra is not None and r[f"drop{drop}_span_ratio"] not in ("", "None"):
                        assert abs(ra - float(r[f"drop{drop}_span_ratio"])) < 2e-3, ("the recomputed span ratio is not the one the battery recorded", ra, r[f"drop{drop}_span_ratio"])
                    pkk = rk["peak"]
                    if pk0.get("available") and pkk.get("available"):
                        al, ra = _ratio((pk0["lag_u_um"], pk0["lag_v_um"]), (pkk["lag_u_um"], pkk["lag_v_um"]), pred)
                        row.update({f"drop{drop}_peak_u_um": round(pkk["lag_u_um"], 4), f"drop{drop}_peak_v_um": round(pkk["lag_v_um"], 4), f"drop{drop}_peak_corr": round(pkk["corr"], 4),
                                    f"drop{drop}_peak_on_search_boundary": pkk["on_search_boundary"],
                                    f"drop{drop}_peak_along_rel": None if al is None else round(al, 5), f"drop{drop}_peak_ratio": None if ra is None else round(ra, 5)})
            out.append(row)
    finally:
        A.remove_psd_fallback()
    return out


COLS = ("world", "family", "pitch_um", "material", "truth_class", "offset_label", "direction", "true_shift_um", "shear_um_per_vx", "exp1010_psdfb_verdict", "x11_verdict", "x11g_verdict",
        "x12_verdict", "x12_reason", "n_outer_stations", "w_hat", "drop1_w_hat", "drop2_w_hat", "d_gate_um", "lin_frob", "drop1_span_ratio", "drop2_span_ratio", "drop1_rel_diff", "drop2_rel_diff",
        "frozen_run_available", "fit_u_um", "fit_v_um", "peak_available", "peak_u_um", "peak_v_um", "peak_corr", "peak_pixels", "peak_on_search_boundary", "peak_second_corr", "peak_minus_fit_forward_um",
        "drop1_span_pred", "drop1_fit_along_rel", "drop1_fit_ratio", "drop1_peak_u_um", "drop1_peak_v_um", "drop1_peak_corr", "drop1_peak_on_search_boundary", "drop1_peak_along_rel", "drop1_peak_ratio",
        "drop1_why_unavailable", "drop2_span_pred", "drop2_fit_along_rel", "drop2_fit_ratio", "drop2_peak_u_um", "drop2_peak_v_um", "drop2_peak_corr", "drop2_peak_on_search_boundary",
        "drop2_peak_along_rel", "drop2_peak_ratio", "drop2_why_unavailable")


def main() -> int:
    runtime = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="", help="world:family, for a quick check of the code path")
    args = ap.parse_args()
    import gaal11_flat_lib as F

    fams = F.L.FAMILIES
    tasks = [(w, f) for w in range(RC.N_WORLDS) for f in fams]
    stem = STEM
    if args.only:
        wv, fv = args.only.split(":")
        tasks = [(int(wv), fv)]
        stem = STEM + "_check"
    stamp = {"script": Path(__file__).name, "rows_sha256": G.sha256_file(ROWS), "modules": A.module_digests({"gaal12_arm.py": HERE, Path(__file__).name: HERE})}
    parts = HERE / f"_parts_{stem}"
    t0 = time.time()
    results, failed, ledger = P.run_units(_unit, tasks, workers=args.workers, parts_dir=parts, key_fn=lambda t: f"w{t[0]:04d}_{t[1][:2]}", stamp=stamp)
    rows = [r for k in sorted(results) for r in results[k]]
    sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, COLS)
    if not failed:
        P.remove_parts(parts)
    doc = {"what": "design stage on worlds already seen (Run C): the lag of best match of the demixed pair at the frozen and the reduced stencils; not a confirmation, no bar",
           "runtime": runtime, "namespace_already_drawn": RC.NS_GUARD_CONFIRM, "rows_decided_by_the_frozen_evaluator": len(rows), "units_failed": failed, "ledger": ledger,
           "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": sha, "module_sha256": stamp["modules"], "source_rows_sha256": stamp["rows_sha256"],
           "search_vx": SEARCH_VX, "frozen_run_available": dict(Counter(str(r.get("frozen_run_available")) for r in rows)),
           "peak_available": dict(Counter(str(r.get("peak_available")) for r in rows)), "elapsed_s": round(time.time() - t0, 1)}
    print(json.dumps(doc, indent=1))
    print(f"{stem}_summary.json sha256", G.write_json(HERE / f"{stem}_summary.json", doc))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
