"""Does the displacement `exp1010` certifies on an oblique common structure follow the span of its outer stations? (`0.00 CU`)

A COUNTERFACTUAL DIAGNOSTIC. It is not a repair and not a candidate, and nothing here should be read as a method.

It replays worlds of the oblique-structure confirmation (`dev10`, namespace `10696109`, same entropy tuples, so the
same worlds; nothing new is drawn) through the untouched frozen evaluator three times, with the number of extra
outer stations set to 1, 2 and 3. Three is the frozen value. The setting is changed by rebinding the evaluator
module's configuration name to a copy inside this process; no repository file is modified, and the name is restored
afterwards. With 3 the run must reproduce the `dev10` rows exactly, which is checked and reported.

Why: in `dev10` the fitted displacement on the oblique material was the slope times 8 to 10 voxels, although the
structure moves only the slope times 0.85 voxel between the two surfaces. My reading was that the evaluator measures
the structure's drift across the span of its outer stations. If so, removing stations must shrink the fitted
displacement on the oblique material and leave it unchanged on a real shift.

PREDICTIONS, written before this script was first run (after the `dev10` rows had been seen):
  P1  oblique material: in every unit and slope where the anchor statistics exist for two settings, the median fitted
      displacement is smaller with fewer stations.
  P2  known 18 um shift: the median fitted displacement differs by less than 1 um between any two settings.
Units: the first four units, in (world, family) order, that had a false decision of `exp1010` at slope 3 in `dev10`.
Materials: slopes 2 and 3 and the known-shift control, every proposal, both directions.

    python -B -W error::RuntimeWarning dev12_station_span_counterfactual.py            (the run)
    python -B -W error::RuntimeWarning dev12_station_span_counterfactual.py --smoke    (code-path check, not a result)
"""

from __future__ import annotations

import csv
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G
SETTINGS = (1, 2, 3)  # extra outer stations; 3 is the frozen value
N_UNITS = 4
SLOPES = (2.0, 3.0)
DEC = ("SUPPORT", "CONTRADICT")
PREDICTION = {
    "P1": "oblique material: wherever the anchor statistics exist for two settings in one unit and slope, the median fitted displacement is smaller with fewer stations",
    "P2": "known 18 um shift: the median fitted displacement differs by less than 1 um between any two settings",
    "written": "before the first run of this script, after the dev10 rows had been seen",
    "smoke_seen_before_the_run": "one unit (world 1, cellular), slope 3 and the control, 5 proposal rows, one direction, run once with --smoke after the predictions were written and before the "
                                 "full run; it showed oblique medians of 20.1, 27.3 and 29.2 um for 1, 2 and 3 extra stations and control medians of 18.35, 17.48 and 17.13 um, so P2 as written "
                                 "(less than 1 um) was already missed by 0.22 um in that unit; the predictions were left as written",
}


def _pick_units() -> list[tuple[int, str]]:
    csv.field_size_limit(2**31 - 1)
    with (HERE / "dev10_oblique_structure_pinned_rows.csv").open(newline="", encoding="utf-8") as fh:
        bad = {(int(r["world"]), r["family"]) for r in csv.DictReader(fh)
               if r["exp1010_false_decision"] == "True" and r["material"] == "oblique_common80_var_s3"}
    return sorted(bad)[:N_UNITS]


def _dev10_reference(units: list[tuple[int, str]]) -> dict[tuple, dict[str, str]]:
    with (HERE / "dev10_oblique_structure_pinned_rows.csv").open(newline="", encoding="utf-8") as fh:
        return {(int(r["world"]), r["family"], r["material"], r["offset_label"], r["direction"]): r for r in csv.DictReader(fh) if (int(r["world"]), r["family"]) in units}


def _predicted_span_vx(nu_outer: list[float], w_hat: float, sep0_vx: float) -> Any:
    """Total separation the demixing stencil weights imply, from the recorded mean station offsets and width.
    A plain logistic at the mean offsets stands in for the evaluator's stencil-averaged one, so this is approximate."""
    if not nu_outer or len(nu_outer) < 2 or not w_hat or w_hat <= 0:
        return None
    pw = np.array([1.0 / (1.0 + math.exp(min(60.0, (0.5 * sep0_vx + nu) / w_hat))) for nu in nu_outer])
    X = np.column_stack([np.ones(len(nu_outer)), pw])
    XtX = X.T @ X
    if abs(float(np.linalg.det(XtX))) < 1e-14:
        return None
    c = X @ np.linalg.solve(XtX, np.array([1.0, 0.0]))
    seps = np.array([sep0_vx + 2.0 * nu for nu in nu_outer])
    return {"weights": [round(float(x), 4) for x in c], "station_total_separations_vx": [round(float(x), 3) for x in seps], "weighted_span_vx": round(float(np.sum(c * seps)), 3)}


def main() -> int:
    rt = G.assert_governed_runtime()
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="code-path check: one unit, slope 3 and the control, two proposals each, one direction; writes dev12_smoke_* files; not a result")
    a = ap.parse_args()
    import dev10_oblique_structure_confirmation as D10  # frozen; imported read-only for its world builder
    import gaal11_flat_lib as F
    import vesuvius_lab.round10_10_registration as R10
    from vesuvius_lab.round10_8_registration import make_unified_dense_ray_sampler, reobserve_surfaces_with_unified_ray_d0

    L, CV = F.L, F.CV
    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    sw = G.Stopwatch()
    units = _pick_units()[:1] if a.smoke else _pick_units()
    ref = _dev10_reference(units)
    stem = "dev12_smoke_station_span_counterfactual" if a.smoke else "dev12_station_span_counterfactual"
    frozen_cfg = R10.FROZEN_ROUND10_10_CONFIG
    assert int(frozen_cfg["m3_max_extra_outer_stations"]) == 3
    keep_mats = {f"oblique_common80_var_s{s:g}" for s in ((3.0,) if a.smoke else SLOPES)} | {"known_shift_valid18_w0.55"}
    rows: list[dict[str, Any]] = []
    try:
        for world, family in units:
            w = D10.oblique_world(D10.NS10_OBLIQUE, world, family, source_id=world)
            pitch, sd = w["pitch"], w["surrogate_seed"]
            seen_per_mat: dict[str, int] = defaultdict(int)
            for cs in w["cases"]:
                if cs["material"] not in keep_mats:
                    continue
                seen_per_mat[cs["material"]] += 1
                if a.smoke and (seen_per_mat[cs["material"]] > 2 and cs["offset_label"] != "off_+34"):
                    continue
                vol = cs["vol"]
                for d_lbl in (("A_to_B",) if a.smoke else ("A_to_B", "B_to_A")):
                    rev = d_lbl == "B_to_A"
                    vy_d = vol[::-1].copy() if rev else vol
                    p_uv = (-cs["prop_uv_ab"]) if rev else cs["prop_uv_ab"]
                    prop_d = CV.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                    sa = CV._build_surface_grid("A", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID - 0.5 * L.DZ))
                    sb = CV._build_surface_grid("B", vy_d, pitch, pitch, L.HALF_EXTENT_UM, pitch * (L.MID + 0.5 * L.DZ))
                    tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                    _, ma, mb = L.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
                    vs = make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
                    sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                    for k in SETTINGS:
                        R10.FROZEN_ROUND10_10_CONFIG = frozen_cfg if k == 3 else {**frozen_cfg, "m3_max_extra_outer_stations": k}
                        exc = None
                        try:
                            rec = R10.evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=L.FROZEN_N_NULL_10_10)
                        except Exception as e:  # noqa: BLE001  (a counterfactual setting may be outside what the frozen code expects)
                            exc = f"{type(e).__name__}: {str(e)[:200]}"
                            rec = {"verdict": "EXCEPTION", "reason": "EVALUATOR_RAISED_" + type(e).__name__}
                        finally:
                            R10.FROZEN_ROUND10_10_CONFIG = frozen_cfg
                        pa = rec.get("physical_anchor_audit") or {}
                        ps = rec.get("profile_summary") or {}
                        nu = ps.get("nu_outer_means_vx")
                        rows.append({
                            "world": world, "family": family, "pitch_um": pitch, "material": cs["material"], "slope_um_per_vx": cs.get("shear_um_per_vx"),
                            "offset_label": cs["offset_label"], "direction": d_lbl, "extra_outer_stations": k,
                            "verdict": rec["verdict"], "reason": rec["reason"], "error_estimate_um": rec.get("error_estimate_um"),
                            "n_outer_stations": ps.get("n_outer_stations"), "nu_outer_means_vx": None if nu is None else "|".join(str(x) for x in nu), "w_hat": ps.get("w_hat"),
                            "anchor_outcome": pa.get("outcome"), "anchor_consistent": pa.get("consistent"), "anchor_unexpl_frac": pa.get("unexpl_frac"), "anchor_odd_corr": pa.get("odd_corr"),
                            "anchor_direct_corr": pa.get("direct_bg_afinv_corr"), "anchor_median_total_shift_um": pa.get("median_phys_total_shift_um"),
                            "predicted_weighted_span_vx": (_predicted_span_vx(nu, ps.get("w_hat"), L.DZ) or {}).get("weighted_span_vx") if nu else None,
                            "evaluator_exception": exc,
                        })
            print(f"[{sw.s():8.1f}s] unit done ({world}, {family})", flush=True)
    finally:
        R10.FROZEN_ROUND10_10_CONFIG = frozen_cfg

    # faithfulness: with the frozen setting this loop must reproduce the dev10 rows
    mism, joined = [], 0
    for r in rows:
        if r["extra_outer_stations"] != 3:
            continue
        q = ref.get((r["world"], r["family"], r["material"], r["offset_label"], r["direction"]))
        if q is None:
            mism.append({"key": [r["world"], r["family"], r["material"], r["offset_label"], r["direction"]], "what": "no dev10 row"})
            continue
        joined += 1
        qe = None if q["error_estimate_um"] in ("", "None") else float(q["error_estimate_um"])
        re_ = r["error_estimate_um"]
        same = (qe is None and re_ is None) or (qe is not None and re_ is not None and abs(qe - float(re_)) <= 6e-5)
        if q["exp1010_verdict"] != r["verdict"] or q["exp1010_reason"] != r["reason"] or not same:
            mism.append({"key": [r["world"], r["family"], r["material"], r["offset_label"], r["direction"]], "dev10": [q["exp1010_verdict"], q["exp1010_reason"], q["error_estimate_um"]], "here": [r["verdict"], r["reason"], re_]})

    def med(rr: list[dict[str, Any]], key: str) -> Any:
        v = [float(r[key]) for r in rr if r[key] is not None]
        return None if not v else round(st.median(v), 4)

    cells: dict[str, Any] = {}
    p1_pairs, p1_ok, p2_diffs = 0, 0, []
    by = defaultdict(list)
    for r in rows:
        by[(r["world"], r["family"], r["material"], r["extra_outer_stations"])].append(r)
    for (world, family) in units:
        for mat in sorted(keep_mats):
            line: dict[str, Any] = {}
            for k in SETTINGS:
                rr = by[(world, family, mat, k)]
                slope = rr[0]["slope_um_per_vx"] if rr else None
                sh = med(rr, "anchor_median_total_shift_um")
                line[str(k)] = {
                    "rows": len(rr), "rows_with_anchor_statistics": sum(1 for r in rr if r["anchor_median_total_shift_um"] is not None),
                    "anchor_consistent_rows": sum(1 for r in rr if r["anchor_consistent"] is not None and bool(r["anchor_consistent"])),
                    "decisions": sum(1 for r in rr if r["verdict"] in DEC), "exceptions": sum(1 for r in rr if r["evaluator_exception"]),
                    "median_fitted_displacement_um": sh, "median_over_slope_vx": None if (sh is None or not slope) else round(sh / slope, 3),
                    "median_predicted_weighted_span_vx": med(rr, "predicted_weighted_span_vx"), "median_unexplained": med(rr, "anchor_unexpl_frac"),
                    "n_outer_stations": sorted({r["n_outer_stations"] for r in rr if r["n_outer_stations"] is not None}),
                }
            cells[f"{world}|{family}|{mat}"] = line
            vals = [(k, line[str(k)]["median_fitted_displacement_um"]) for k in SETTINGS if line[str(k)]["median_fitted_displacement_um"] is not None]
            if mat.startswith("oblique_"):
                for i in range(len(vals)):
                    for j in range(i + 1, len(vals)):
                        p1_pairs += 1
                        p1_ok += int(vals[i][1] < vals[j][1])
            else:
                for i in range(len(vals)):
                    for j in range(i + 1, len(vals)):
                        p2_diffs.append(abs(vals[i][1] - vals[j][1]))
    pooled: dict[str, Any] = {}
    for mat in sorted(keep_mats):
        pooled[mat] = {}
        for k in SETTINGS:
            rr = [r for r in rows if r["material"] == mat and r["extra_outer_stations"] == k]
            sh = med(rr, "anchor_median_total_shift_um")
            slope = rr[0]["slope_um_per_vx"] if rr else None
            pooled[mat][str(k)] = {"rows": len(rr), "rows_with_anchor_statistics": sum(1 for r in rr if r["anchor_median_total_shift_um"] is not None),
                                   "anchor_consistent_rows": sum(1 for r in rr if r["anchor_consistent"] is not None and bool(r["anchor_consistent"])), "decisions": sum(1 for r in rr if r["verdict"] in DEC),
                                   "median_fitted_displacement_um": sh, "median_over_slope_vx": None if (sh is None or not slope) else round(sh / slope, 3),
                                   "median_predicted_weighted_span_vx": med(rr, "predicted_weighted_span_vx")}
    cols = list(rows[0].keys())
    p = HERE / f"{stem}_rows.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    body = {
        "script": "dev12_station_span_counterfactual", "runtime": rt, "world_primitives": F.PROV,
        "status": "counterfactual diagnostic on the evaluator's station count, in-process only; replay of dev10 worlds; not a repair, not a candidate",
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": D10.NS10_OBLIQUE, "note": "replay of worlds already drawn by dev10; no new draw", "reserved_validation_roots_spent": False},
        "prediction": PREDICTION, "units": [list(u) for u in units], "settings_extra_outer_stations": list(SETTINGS), "frozen_setting": 3, "n_rows": len(rows), "elapsed_s": sw.s(),
        "rows_csv": p.name, "rows_csv_sha256": G.sha256_file(p),
        "frozen_setting_reproduces_dev10": {"rows_joined": joined, "mismatches": len(mism), "first_mismatches": mism[:5]},
        "P1_oblique_smaller_with_fewer_stations": {"pairs_compared": p1_pairs, "pairs_in_the_predicted_direction": p1_ok, "met": bool(p1_pairs > 0 and p1_ok == p1_pairs)},
        "P2_known_shift_unchanged": {"pairs_compared": len(p2_diffs), "largest_difference_um": None if not p2_diffs else round(max(p2_diffs), 4), "met": bool(p2_diffs and max(p2_diffs) < 1.0)},
        "pooled_by_material_and_setting": pooled, "by_unit_material_setting": cells,
        "exceptions": sum(1 for r in rows if r["evaluator_exception"]),
    }
    body["smoke"] = bool(a.smoke)
    sha = G.write_json(HERE / f"{stem}_summary.json", body)
    for k in ("units", "n_rows", "elapsed_s", "frozen_setting_reproduces_dev10", "P1_oblique_smaller_with_fewer_stations", "P2_known_shift_unchanged", "exceptions"):
        print(k, body[k])
    for mat, v in pooled.items():
        for k, c in v.items():
            print("  ", mat, "extra stations", k, c)
    print(f"{stem}_summary.json sha256", sha)
    return 3 if mism else 0


if __name__ == "__main__":
    sys.exit(main())
