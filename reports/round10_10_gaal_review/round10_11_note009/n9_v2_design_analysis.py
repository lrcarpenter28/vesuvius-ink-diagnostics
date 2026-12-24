"""Design analysis for the lag test (layer `x13`), from the replay of Run C's decided rows.  WORLDS ALREADY SEEN.

Reads `n9_v2_design_rigid_peak_replay_rows.csv` (the lag of the demixed pair at the frozen and the two reduced
stencils, on every row of Run C that the frozen evaluator decided) and the rows of Run C, and tabulates what a limit
on the larger of the two lag ratios would have done there.  A lag ratio is treated as formed under the conditions
`gaal13_lag.lag_statistics` uses: the frozen arm formed its span prediction for that reduced run, and neither lag is
on the edge of the search window.

Everything here describes rows that were seen before the lag test was designed.  It is the basis for the limit that
is then frozen, and for nothing else.

    python -B -W error::RuntimeWarning n9_v2_design_analysis.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402

G = A.G
DEC = A.DEC
KEY = ("world", "family", "material", "offset_label", "direction")
LIMITS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70)
FIT_LIMIT = 0.25  # the frozen guard's


def _read(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(v: Any) -> Optional[float]:
    return None if v in ("", "None", None) else float(v)


def main() -> int:
    runtime = G.assert_governed_runtime()
    spec = A.load_span_spec()
    assert float(spec["tests"][0]["limit"]) == FIT_LIMIT
    rep = _read(HERE / "n9_v2_design_rigid_peak_replay_rows.csv")
    run_c = {tuple(r[k] for k in KEY): r for r in _read(HERE / "n9_span_guard_confirmation_rows.csv")}
    rows: list[dict[str, Any]] = []
    for r in rep:
        c = run_c[tuple(r[k] for k in KEY)]
        assert c["exp1010_psdfb_verdict"] in DEC and c["x12_verdict"] == r["x12_verdict"]
        lag: dict[int, Optional[float]] = {}
        for d in A.DROPS:
            formed = (c[f"drop{d}_span_pred"] not in ("", "None") and r["peak_on_search_boundary"] == "False" and r[f"drop{d}_peak_on_search_boundary"] == "False"
                      and abs(float(c[f"drop{d}_span_pred"])) >= A.PF_MIN)
            lag[d] = _f(r[f"drop{d}_peak_ratio"]) if formed else None
        fit = {d: _f(c[f"drop{d}_span_ratio"]) for d in A.DROPS}
        rows.append({**{k: r[k] for k in KEY}, "pitch_um": c["pitch_um"], "truth_class": c["truth_class"], "exp": c["exp1010_psdfb_verdict"], "x11": c["x11_verdict"], "x11g": c["x11g_verdict"],
                     "x12": c["x12_verdict"], "x11_reason": c["x11_reason"], "lag1": lag[1], "lag2": lag[2], "fit1": fit[1], "fit2": fit[2],
                     "lag_larger": None if (lag[1] is None or lag[2] is None) else max(lag[1], lag[2]), "fit_larger": None if (fit[1] is None or fit[2] is None) else max(fit[1], fit[2]),
                     "lag_smaller": None if (lag[1] is None or lag[2] is None) else min(lag[1], lag[2]), "lag_abs_larger": None if (lag[1] is None or lag[2] is None) else max(abs(lag[1]), abs(lag[2])),
                     "peak_corr": _f(r["peak_corr"]), "peak_minus_fit": _f(r["peak_minus_fit_forward_um"]), "true_shift_um": _f(c["true_shift_um"]),
                     "boundary": [r["peak_on_search_boundary"], r["drop1_peak_on_search_boundary"], r["drop2_peak_on_search_boundary"]]})
    uk = lambda r: (r["world"], r["family"])  # noqa: E731
    gk = lambda r: (r["world"], r["family"], r["material"], r["direction"])  # noqa: E731  (the lag does not depend on the proposal: rows of one group share it)
    obl = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    mix = [r for r in rows if r["material"].startswith("mixture_")]
    ctl = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG") and not r["material"].startswith("mixture_")]
    c2 = [r for r in ctl if r["material"] in ("known_shift_valid15_w0.55", "known_shift_valid18_w0.55", "known_shift_valid24_w0.55")]

    def q(vals: list[float]) -> Any:
        return None if not vals else {"n": len(vals), "min": round(min(vals), 4), "q01": round(float(np.quantile(vals, 0.01)), 4), "q05": round(float(np.quantile(vals, 0.05)), 4),
                                      "median": round(float(np.median(vals)), 4), "q95": round(float(np.quantile(vals, 0.95)), 4), "q99": round(float(np.quantile(vals, 0.99)), 4), "max": round(max(vals), 4)}

    def grp(sel: list[dict[str, Any]]) -> dict[str, Any]:
        return {"rows": len(sel), "units": len({uk(r) for r in sel}), "both_lag_ratios_formed": sum(1 for r in sel if r["lag_larger"] is not None),
                "larger_lag_ratio": q([r["lag_larger"] for r in sel if r["lag_larger"] is not None]), "larger_fit_ratio": q([r["fit_larger"] for r in sel if r["fit_larger"] is not None]),
                "lag_correlation": q([r["peak_corr"] for r in sel if r["peak_corr"] is not None]), "lag_minus_fit_um": q([r["peak_minus_fit"] for r in sel if r["peak_minus_fit"] is not None])}

    fit_pass = lambda r: r["fit_larger"] is not None and r["fit_larger"] <= FIT_LIMIT  # noqa: E731
    lag_pass = lambda r, lim: r["lag_larger"] is not None and r["lag_larger"] <= lim  # noqa: E731
    two_sided = lambda r, lim: r["lag_abs_larger"] is not None and r["lag_abs_larger"] <= lim  # noqa: E731
    blind = [r for r in obl if fit_pass(r)]
    groups = {
        "oblique, every row exp1010 decided": grp(obl),
        "oblique, exp1010 SUPPORT": grp([r for r in obl if r["exp"] == "SUPPORT"]),
        "oblique, x11g decided": grp([r for r in obl if r["x11g"] in DEC]),
        "oblique, rows that pass the fit test (the blind spot of the frozen guard)": grp(blind),
        "known shift, x11g decided (all shifts and widths)": grp([r for r in ctl if r["x11g"] in DEC]),
        "known shift, x12 decided (all shifts and widths)": grp([r for r in ctl if r["x12"] in DEC]),
        **{f"known shift, x12 decided, {m}": grp([r for r in ctl if r["x12"] in DEC and r["material"] == m]) for m in sorted({r["material"] for r in ctl})},
        "known shift, x12 decided, pitch 8.64": grp([r for r in ctl if r["x12"] in DEC and r["pitch_um"] == "8.64"]),
        "known shift, x12 decided, pitch 9.362": grp([r for r in ctl if r["x12"] in DEC and r["pitch_um"] == "9.362"]),
        "mixture +2, x11g decided": grp([r for r in mix if "s+2" in r["material"] and r["x11g"] in DEC]),
        "mixture -2, exp1010 decided": grp([r for r in mix if "s-2" in r["material"]]),
    }
    by_limit: dict[str, Any] = {}
    for lim in LIMITS:
        lp = [r for r in obl if lag_pass(r, lim)]
        both = [r for r in lp if fit_pass(r)]
        left = [r for r in obl if r["x12"] in DEC and lag_pass(r, lim)]
        left_b = [r for r in obl if r["x11g"] in DEC and lag_pass(r, lim)]
        base = [r for r in c2 if r["x11g"] in DEC]
        k12 = [r for r in base if r["x12"] in DEC]
        k13 = [r for r in k12 if lag_pass(r, lim)]
        ent = {
            "oblique rows passing the lag test alone | units | SUPPORT": [len(lp), len({uk(r) for r in lp}), sum(1 for r in lp if r["exp"] == "SUPPORT")],
            "oblique rows passing BOTH tests, no held-out anchor | units | SUPPORT": [len(both), len({uk(r) for r in both}), sum(1 for r in both if r["exp"] == "SUPPORT")],
            "oblique decisions left in the arm (x12 and lag) | units | SUPPORT": [len(left), len({uk(r) for r in left}), sum(1 for r in left if r["x12"] == "SUPPORT")],
            "oblique decisions left with the lag test in place of the fit test (x11g and lag) | units | SUPPORT": [len(left_b), len({uk(r) for r in left_b}), sum(1 for r in left_b if r["x11g"] == "SUPPORT")],
            "distinct oblique lags (unit, material, direction) passing the lag test | of": [len({gk(r) for r in lp}), len({gk(r) for r in obl})],
            "C2 rows: x11g correct | kept by x12 | kept by x12 and lag | retention over x11g": [len(base), len(k12), len(k13), round(len(k13) / len(base), 4)],
            "lag test alone on C2 rows (no fit test): kept of x11g | fraction": [sum(1 for r in base if lag_pass(r, lim)), round(sum(1 for r in base if lag_pass(r, lim)) / len(base), 4)],
            # not the rule that is frozen: the same limit applied to the size of the ratio, so that a lag that moves AGAINST the span also removes the decision
            "two-sided reading, lag test alone on C2 rows: kept of x11g | fraction": [sum(1 for r in base if two_sided(r, lim)), round(sum(1 for r in base if two_sided(r, lim)) / len(base), 4)],
        }
        for m in sorted({r["material"] for r in ctl}):
            b = [r for r in ctl if r["material"] == m and r["x11g"] in DEC]
            ent[f"{m}: x11g | x12 | x12 and lag | lag alone"] = [len(b), sum(1 for r in b if r["x12"] in DEC), sum(1 for r in b if r["x12"] in DEC and lag_pass(r, lim)), sum(1 for r in b if lag_pass(r, lim))]
        for m in sorted({r["material"] for r in mix}):
            b = [r for r in mix if r["material"] == m and r["x11g"] in DEC]
            ent[f"{m}: x11g | x12 | x12 and lag | lag alone"] = [len(b), sum(1 for r in b if r["x12"] in DEC), sum(1 for r in b if r["x12"] in DEC and lag_pass(r, lim)), sum(1 for r in b if lag_pass(r, lim))]
        by_limit[f"{lim:g}"] = ent
    x12_dec = [r for r in rows if r["x12"] in DEC]
    x11g_dec = [r for r in rows if r["x11g"] in DEC]
    # one value per distinct oblique lag: the tail that a limit has to stay below
    per_group: dict[tuple, list[float]] = {}
    for r in obl:
        if r["lag_larger"] is not None:
            per_group.setdefault(gk(r), []).append(r["lag_larger"])
    spread = max((max(v) - min(v) for v in per_group.values()), default=0.0)
    group_vals = sorted(min(v) for v in per_group.values())
    doc = {
        "what": "design analysis for the lag test on rows already seen (Run C); the basis for the frozen limit and for nothing else", "runtime": runtime,
        "replay_rows_sha256": G.sha256_file(HERE / "n9_v2_design_rigid_peak_replay_rows.csv"), "run_c_rows_sha256": G.sha256_file(HERE / "n9_span_guard_confirmation_rows.csv"),
        "rows": len(rows), "oblique_rows": len(obl), "known_shift_rows": len(ctl), "mixture_rows": len(mix), "fit_limit_frozen": FIT_LIMIT,
        "groups": groups, "by_lag_limit": by_limit,
        "blind_spot_rows_listed": [{**{k: r[k] for k in KEY}, "exp1010": r["exp"], "x11": r["x11"], "x12": r["x12"], "fit_ratios": [r["fit1"], r["fit2"]], "lag_ratios": [r["lag1"], r["lag2"]],
                                    "lag_correlation": r["peak_corr"], "lag_minus_fit_um": r["peak_minus_fit"]} for r in sorted(blind, key=lambda r: (int(r["world"]), r["material"]))],
        "lag_ratio_not_formed_on_x12_decisions": {"rows": sum(1 for r in x12_dec if r["lag_larger"] is None), "of": len(x12_dec), "boundary_flags": dict(Counter("|".join(r["boundary"]) for r in x12_dec if r["lag_larger"] is None))},
        "lag_ratio_not_formed_on_x11g_decisions": {"rows": sum(1 for r in x11g_dec if r["lag_larger"] is None), "of": len(x11g_dec),
                                                   "by_truth_class": dict(Counter(r["truth_class"] for r in x11g_dec if r["lag_larger"] is None))},
        "smaller_lag_ratio_on_known_shift_x11g_decisions": q([r["lag_smaller"] for r in ctl if r["x11g"] in DEC and r["lag_smaller"] is not None]),
        "smaller_lag_ratio_on_C2_rows_x11g_decisions": q([r["lag_smaller"] for r in c2 if r["x11g"] in DEC and r["lag_smaller"] is not None]),
        "distinct_oblique_lags": {"groups_unit_material_direction": len(per_group), "units": len({k[:2] for k in per_group}), "largest_spread_of_the_larger_ratio_within_a_group": round(spread, 5),
                                  "larger_lag_ratio_over_groups": q(group_vals), "the_twelve_lowest": [round(v, 4) for v in group_vals[:12]],
                                  "groups_at_or_below": {f"{lim:g}": sum(1 for v in group_vals if v <= lim) for lim in LIMITS}},
        "lowest_larger_lag_ratio_on_oblique_rows_listed": [{**{k: r[k] for k in KEY}, "exp1010": r["exp"], "x12": r["x12"], "lag_larger": r["lag_larger"], "fit_larger": r["fit_larger"]}
                                                           for r in sorted([r for r in obl if r["lag_larger"] is not None], key=lambda r: r["lag_larger"])[:12]],
        "highest_larger_lag_ratio_on_known_shift_x12_decisions_listed": [{**{k: r[k] for k in KEY}, "pitch_um": r["pitch_um"], "x12": r["x12"], "lag_larger": r["lag_larger"], "fit_larger": r["fit_larger"]}
                                                                         for r in sorted([r for r in ctl if r["x12"] in DEC and r["lag_larger"] is not None], key=lambda r: -r["lag_larger"])[:12]],
    }
    for k, v in groups.items():
        print(f"{k}: rows {v['rows']}, units {v['units']}, formed {v['both_lag_ratios_formed']}\n     lag  {v['larger_lag_ratio']}\n     fit  {v['larger_fit_ratio']}\n     corr {v['lag_correlation']}")
    for k, v in by_limit.items():
        print("LIMIT", k)
        for kk, vv in v.items():
            print("     ", kk, vv)
    print("blind spot rows:")
    for r in doc["blind_spot_rows_listed"]:
        print("    ", r)
    print("lowest oblique:")
    for r in doc["lowest_larger_lag_ratio_on_oblique_rows_listed"]:
        print("    ", r)
    print("highest known shift:")
    for r in doc["highest_larger_lag_ratio_on_known_shift_x12_decisions_listed"]:
        print("    ", r)
    print("not formed on x12 decisions:", doc["lag_ratio_not_formed_on_x12_decisions"])
    print("not formed on x11g decisions:", doc["lag_ratio_not_formed_on_x11g_decisions"])
    print("distinct oblique lags:", doc["distinct_oblique_lags"])
    print("smaller lag ratio, known shift, x11g decided:", doc["smaller_lag_ratio_on_known_shift_x11g_decisions"])
    print("smaller lag ratio, C2 rows, x11g decided:", doc["smaller_lag_ratio_on_C2_rows_x11g_decisions"])
    print("n9_v2_design_analysis.json sha256", G.write_json(HERE / "n9_v2_design_analysis.json", doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
