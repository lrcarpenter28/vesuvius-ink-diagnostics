"""Design analysis for the span guard: reads the replay rows (worlds already seen) and tabulates candidate statistics.

No evaluator is run here.  The output, `n9_guard_design_analysis.json`, is the evidence the guard's frozen
specification (`n9_span_guard_spec.json`) points to.  Everything in it comes from worlds that earlier batteries had
already drawn; nothing here is a confirmation.

For a row on which the frozen evaluator made a signed decision, with `m` the median displacement vector of the
frozen stencil and `m(k)` the same with `k` outer stations fewer:

    along_rel_k  = ((m - m(k)) . m) / |m|^2     fraction by which the fitted displacement GROWS when the stations
                                                 dropped in run k are added back
    pred_k       = 1 - L(k) / L                 the same fraction for a displacement that is proportional to the
                                                 span over which the demixing stencil extrapolates
    span_ratio_k = along_rel_k / pred_k         about 1 for a structure that drifts sideways along the normal,
                                                 about 0 for a real displacement between two sheets

`L` is the stencil's extrapolated span: `sum_i c_i * 2 nu_i`, with `c = X (X'X)^-1 [1, 0]`, `X = [1, p_i]`,
`p_i = 1 / (1 + exp(nu_i / w))`, `nu_i` the recorded half-separations of the outer stations and `w` the transition
width the run fitted.  The reduced runs re-fit `w` and often choose another value than the frozen run; the span
depends on `w`, so `pred_k` uses each run's own width.  That is what the first look at part A showed: on the oblique
material `along_rel` alone ranges from -0.06 to +0.25, while `span_ratio` stays near 1 (median 0.87).

The evaluator averages the logistic over its sampling stencil; the plain logistic at the mean station depth used
here is an approximation of that, computable from the recorded outputs alone.  The two span functions and `PF_MIN`
are imported from the arm module, so the guard and this analysis share one definition.

    python -B n9_guard_design_analysis.py            (replay rows)
    python -B n9_guard_design_analysis.py --smoke    (the one-unit code-path files)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gaal12_arm import PF_MIN, plain_logistic_span, span_prediction  # noqa: E402  (one definition: the guard and this analysis compute the span the same way)

DEC = ("SUPPORT", "CONTRADICT")
QS = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
STATION_DEPTHS = [1.75, 2.75, 3.75, 4.75]


def _f(x: Any) -> Optional[float]:
    return None if x in (None, "", "None") else float(x)


def _nu(r: dict[str, Any]) -> list[float]:
    return [float(x) for x in str(r["nu_outer_means_vx"]).split("|") if x.strip() not in ("", "None")]


def ratios_from_row(r: dict[str, Any]) -> dict[int, dict[str, Optional[float]]]:
    """`along_rel`, `pred` and `ratio` of both reduced runs, from the columns the design replay wrote."""
    mu, mv = _f(r["d_inv_med_u_um"]), _f(r["d_inv_med_v_um"])
    nrm = None if mu is None or mv is None else math.hypot(mu, mv)
    out: dict[int, dict[str, Optional[float]]] = {}
    for k in (1, 2):
        al = _f(r[f"drop{k}_along_diff_um"])
        ar = None if (al is None or not nrm or nrm <= 1e-9) else al / nrm
        pf = span_prediction(_nu(r), _f(r["w_hat"]), _f(r[f"drop{k}_w_hat"]), k) if ar is not None else None
        out[k] = {"along_um": al, "along_rel": ar, "pred": pf, "ratio": None if (ar is None or pf is None or abs(pf) < PF_MIN) else ar / pf}
    return out


def load(kind: str) -> dict[str, list[dict[str, Any]]]:
    csv.field_size_limit(2**31 - 1)
    out: dict[str, list[dict[str, Any]]] = {}
    for part in ("A", "B", "C"):
        p = HERE / f"n9_guard_design_{kind}_part{part}_rows.csv"
        with p.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            r["_d3"] = _f(r["d_inv_med_norm_um"])
            r["_pitch"] = float(r["pitch_um"])
            ra = ratios_from_row(r)
            for k in (1, 2):
                r[f"_along{k}"], r[f"_alongrel{k}"], r[f"_pred{k}"], r[f"_ratio{k}"] = ra[k]["along_um"], ra[k]["along_rel"], ra[k]["pred"], ra[k]["ratio"]
            r["_unit"] = (part, r["world"], r["family"])
            r["_e_dec"] = r["exp1010_psdfb_verdict"] in DEC
            r["_g_dec"] = r["x11g_verdict"] in DEC
            r["_slope"] = _f(r.get("shear_um_per_vx")) if part == "A" else None
            r["_shift"] = _f(r.get("true_shift_um"))
        out[part] = rows
    return out


def quant(vals: list[float]) -> Any:
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), **{("min" if q == 0.0 else "max" if q == 1.0 else f"q{int(round(100 * q)):02d}"): round(float(np.quantile(a, q)), 4) for q in QS}}


def _larger(r: dict[str, Any]) -> Optional[float]:
    v = [x for x in (r["_ratio1"], r["_ratio2"]) if x is not None]
    return max(v) if v else None


def describe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"rows": len(rows), "units": len({r["_unit"] for r in rows}), "outer_stations": dict(Counter(str(r["n_outer_stations"]) for r in rows)),
                           "fitted_displacement_um": quant([r["_d3"] for r in rows if r["_d3"] is not None]),
                           "widths_frozen|drop1|drop2": dict(Counter(f"{r['w_hat']}|{r['drop1_w_hat']}|{r['drop2_w_hat']}" for r in rows).most_common(12)),
                           "station_depths": dict(Counter(str(r["nu_outer_means_vx"]) for r in rows).most_common(4))}
    for k in (1, 2):
        out[f"drop{k}_no_displacement"] = dict(Counter(str(r[f"drop{k}_why_unavailable"])[:70] for r in rows if r[f"_along{k}"] is None))
        out[f"drop{k}_ratio_not_formed"] = sum(1 for r in rows if r[f"_ratio{k}"] is None)
        out[f"drop{k}_displacement_but_no_ratio"] = sum(1 for r in rows if r[f"_ratio{k}"] is None and r[f"_along{k}"] is not None)
        for nm in ("alongrel", "pred", "ratio"):
            out[f"drop{k}_{nm}"] = quant([r[f"_{nm}{k}"] for r in rows if r[f"_{nm}{k}"] is not None])
    out["larger_of_the_two_ratios_where_both_formed"] = quant([max(r["_ratio1"], r["_ratio2"]) for r in rows if r["_ratio1"] is not None and r["_ratio2"] is not None])
    return out


def make_rule(t1: Optional[float], t2: Optional[float], need2: bool = True, two_sided: bool = False) -> Callable[[dict[str, Any]], bool]:
    """`True` = the row is KEPT: every listed ratio is formed and at or below its limit.  With `need2=False` a second
    ratio that is not formed is skipped instead of removing the row."""
    def keep(r: dict[str, Any]) -> bool:
        for k, lim, need in ((1, t1, True), (2, t2, need2)):
            if lim is None:
                continue
            v = r[f"_ratio{k}"]
            if v is None:
                if need:
                    return False
                continue
            if (abs(v) if two_sided else v) > lim:
                return False
        return True
    return keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    d = load("smoke" if a.smoke else "replay")
    A_, B_, C_ = d["A"], d["B"], d["C"]
    obl = [r for r in A_ if r["truth_class"] == "NO_CORRESPONDENCE"]
    ctlA = [r for r in A_ if r["truth_class"] in ("CORRECT", "WRONG")]
    ctlB = [r for r in B_ if r["truth_class"] in ("CORRECT", "WRONG")]
    ctlC = [r for r in C_ if r["truth_class"] in ("CORRECT", "WRONG")]
    stC = [r for r in C_ if r["truth_class"] == "NO_CORRESPONDENCE"]
    othB = [r for r in B_ if r["truth_class"] not in ("CORRECT", "WRONG")]

    def ok(r: dict[str, Any], col: str) -> bool:
        v, tt = r[col], r["truth_class"]
        return bool(v in DEC and ((v == "SUPPORT" and tt == "CORRECT") or (v == "CONTRADICT" and tt == "WRONG")))

    shifts_B = sorted({r["_shift"] for r in ctlB if r["_shift"] is not None})
    groups = {
        "oblique|exp1010 SUPPORT": [r for r in obl if r["exp1010_psdfb_verdict"] == "SUPPORT"],
        "oblique|exp1010 CONTRADICT": [r for r in obl if r["exp1010_psdfb_verdict"] == "CONTRADICT"],
        "oblique|x11g SUPPORT": [r for r in obl if r["x11g_verdict"] == "SUPPORT"],
        "oblique|x11g CONTRADICT": [r for r in obl if r["x11g_verdict"] == "CONTRADICT"],
        **{f"oblique slope {s:g}|exp1010 decided": [r for r in obl if r["_e_dec"] and r["_slope"] == s] for s in (1.0, 2.0, 3.0, 4.0)},
        "known 18 um flat (dev10 control)|exp1010 correct": [r for r in ctlA if ok(r, "exp1010_psdfb_verdict")],
        **{f"Block T shift {t:g} um flat|exp1010 correct": [r for r in ctlB if ok(r, "exp1010_psdfb_verdict") and r["_shift"] == t] for t in shifts_B},
        "Block T all|exp1010 correct": [r for r in ctlB if ok(r, "exp1010_psdfb_verdict")],
        "Block T all|x11g correct": [r for r in ctlB if ok(r, "x11g_verdict")],
        "Block T rows without a known shift|exp1010 decided": [r for r in othB if r["_e_dec"]],
        "contact battery known 18 um half-voxel NX|exp1010 correct": [r for r in ctlC if ok(r, "exp1010_psdfb_verdict")],
        "contact battery known 18 um half-voxel NX|x11g correct": [r for r in ctlC if ok(r, "x11g_verdict")],
        **{f"contact battery known 18 um|{g}|{nz}|x11g correct": [r for r in ctlC if ok(r, "x11g_verdict") and r["geometry"] == g and r["noise_model"] == nz]
           for g in ("separated_dz2p50", "asymmetric_pinch_fold") for nz in ("white", "correlated_sigma0p6vx")},
        "contact battery static common|exp1010 decided (false)": [r for r in stC if r["_e_dec"]],
        "any known shift|exp1010 wrong sign": [r for r in ctlA + ctlB + ctlC if r["_e_dec"] and not ok(r, "exp1010_psdfb_verdict")],
    }
    out: dict[str, Any] = {"what": "design analysis on worlds already seen; no confirmation", "source": "smoke" if a.smoke else "replay", "pf_min": PF_MIN,
                           "rows": {k: len(v) for k, v in d.items()},
                           "block_T_truth_classes": dict(Counter(r["truth_class"] for r in B_)), "contact_battery_truth_classes": dict(Counter(r["truth_class"] for r in C_)),
                           "span_by_width_plain_logistic_at_the_flat_station_depths": {
                               str(w): {"L_4_stations": round(plain_logistic_span(STATION_DEPTHS, w), 3), "L_3": round(plain_logistic_span(STATION_DEPTHS[:3], w), 3),
                                        "L_2": round(plain_logistic_span(STATION_DEPTHS[:2], w), 3)} for w in (0.2, 0.3, 0.42, 0.55, 0.75, 1.0, 1.35, 1.8, 2.4, 3.2)},
                           "groups": {k: describe(v) for k, v in groups.items()}}

    cands: dict[str, Callable[[dict[str, Any]], bool]] = {}
    for t in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        cands[f"ratio1<={t}"] = make_rule(t, None)
        cands[f"ratio2<={t}"] = (lambda tt: (lambda r: r["_ratio2"] is not None and r["_ratio2"] <= tt))(t)
        cands[f"ratio1<={t} & ratio2<={t} (both needed)"] = make_rule(t, t)
        cands[f"ratio1<={t} & ratio2<={t} (second skipped if not formed)"] = make_rule(t, t, need2=False)
    for t1, t2 in ((0.20, 0.30), (0.25, 0.35), (0.25, 0.40), (0.30, 0.40), (0.30, 0.50), (0.35, 0.50), (0.40, 0.60)):
        cands[f"ratio1<={t1} & ratio2<={t2} (both needed)"] = make_rule(t1, t2)
        cands[f"ratio1<={t1} & ratio2<={t2} (second skipped if not formed)"] = make_rule(t1, t2, need2=False)
    for t in (0.30, 0.50):
        cands[f"|ratio1|<={t} & |ratio2|<={t} (both needed, two-sided)"] = make_rule(t, t, two_sided=True)
    ctl_sets = {"flat_dev10_18um": [r for r in ctlA if ok(r, "x11g_verdict")],
                "flat_blockT_12um_and_above": [r for r in ctlB if ok(r, "x11g_verdict") and (r["_shift"] or 0) >= 12.0],
                "flat_blockT_below_12um": [r for r in ctlB if ok(r, "x11g_verdict") and (r["_shift"] or 0) < 12.0],
                "contact_halfvoxel_NX_18um": [r for r in ctlC if ok(r, "x11g_verdict")],
                "contact_halfvoxel_NX_18um_pinch_fold_only": [r for r in ctlC if ok(r, "x11g_verdict") and r["geometry"] == "asymmetric_pinch_fold"]}
    e_fs = [r for r in obl if r["exp1010_psdfb_verdict"] == "SUPPORT"]
    g_fs = [r for r in obl if r["x11g_verdict"] == "SUPPORT"]
    e_dec = [r for r in obl if r["_e_dec"]]
    st_dec = [r for r in stC if r["_e_dec"]]
    table = []
    for name, keep in cands.items():
        ent = {"rule": name,
               "oblique_exp1010_false_SUPPORT_rows": len(e_fs), "survive_rule": sum(1 for r in e_fs if keep(r)), "units_surviving": len({r["_unit"] for r in e_fs if keep(r)}),
               "oblique_x11g_false_SUPPORT_rows": len(g_fs), "x11g_survive_rule": sum(1 for r in g_fs if keep(r)), "x11g_units_surviving": len({r["_unit"] for r in g_fs if keep(r)}),
               "oblique_exp1010_decided_rows_any_sign_surviving|of": [sum(1 for r in e_dec if keep(r)), len(e_dec)],
               "static_common_false_decisions_of_exp1010_surviving|of": [sum(1 for r in st_dec if keep(r)), len(st_dec)]}
        for cn, cs in ctl_sets.items():
            ent[f"retention_{cn}"] = None if not cs else [sum(1 for r in cs if keep(r)), len(cs), round(sum(1 for r in cs if keep(r)) / len(cs), 4)]
        pooled = [r for cn in ("flat_dev10_18um", "flat_blockT_12um_and_above", "contact_halfvoxel_NX_18um") for r in ctl_sets[cn]]
        ent["retention_pooled_12um_and_above"] = None if not pooled else [sum(1 for r in pooled if keep(r)), len(pooled), round(sum(1 for r in pooled if keep(r)) / len(pooled), 4)]
        table.append(ent)
    out["candidate_rules"] = table

    lows = sorted([r for r in e_dec if _larger(r) is not None], key=_larger)[:14]
    ctl_all = [r for cs in (ctlA, ctlB, ctlC) for r in cs if ok(r, "x11g_verdict")]
    highs = sorted([r for r in ctl_all if _larger(r) is not None], key=lambda r: -_larger(r))[:24]
    keys = ("world", "family", "pitch_um", "material", "direction", "exp1010_psdfb_verdict", "x11g_verdict", "w_hat", "drop1_w_hat", "drop2_w_hat", "n_outer_stations")

    def _show(r: dict[str, Any]) -> dict[str, Any]:
        return {**{k: r[k] for k in keys}, "part": r["_unit"][0], "shift_um": r["_shift"], "fitted_um": r["_d3"],
                **{f"{nm}{k}": (None if r[f"_{nm}{k}"] is None else round(r[f"_{nm}{k}"], 3)) for k in (1, 2) for nm in ("alongrel", "pred", "ratio")}}

    out["lowest_oblique_rows_by_larger_ratio"] = [_show(r) for r in lows]
    out["highest_real_shift_rows_by_larger_ratio"] = [_show(r) for r in highs]
    out["real_shift_rows_with_a_displacement_but_no_ratio"] = [_show(r) for r in ctl_all if any(r[f"_ratio{k}"] is None for k in (1, 2))][:40]
    dst = HERE / ("n9_guard_design_analysis_smoke.json" if a.smoke else "n9_guard_design_analysis.json")
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for k, v in out["groups"].items():
        print(f"\n== {k}: rows {v['rows']} units {v['units']} stations {v['outer_stations']}")
        if not v["rows"]:
            continue
        print("   fitted um", v["fitted_displacement_um"])
        for kk in ("drop1_alongrel", "drop1_pred", "drop1_ratio", "drop2_alongrel", "drop2_pred", "drop2_ratio", "larger_of_the_two_ratios_where_both_formed"):
            print("  ", kk, v[kk])
        print("   widths", v["widths_frozen|drop1|drop2"])
        print("   depths", v["station_depths"])
        print("   ratio not formed:", v["drop1_ratio_not_formed"], v["drop2_ratio_not_formed"], "| of which a displacement existed:", v["drop1_displacement_but_no_ratio"], v["drop2_displacement_but_no_ratio"],
              "| no displacement:", v["drop1_no_displacement"], v["drop2_no_displacement"])
    print()
    for ent in table:
        print(ent)
    print("\nlowest oblique:")
    for r in out["lowest_oblique_rows_by_larger_ratio"]:
        print("  ", r)
    print("highest real shift:")
    for r in out["highest_real_shift_rows_by_larger_ratio"]:
        print("  ", r)
    print("real shift, displacement but no ratio:", len(out["real_shift_rows_with_a_displacement_but_no_ratio"]))
    for r in out["real_shift_rows_with_a_displacement_but_no_ratio"][:12]:
        print("  ", r)
    print(dst.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
