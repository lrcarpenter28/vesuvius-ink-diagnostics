"""How far the fitted displacement is from the true one when a real shift sits beside a static common field
(`0.00 CU`; reads row files and counts; draws nothing, evaluates nothing).

WHY
In the pinned Block M the frozen arm made three false decisions in one unit: the true shift was 40 um, the
fit put it at 16 um.  This tabulation asks whether that is one odd unit or the visible end of a bias: for
every row of the mixture batteries where the in-sample anchor recorded a fitted displacement, it compares
that displacement, and the evaluator's error estimate and interval, with the truth, by static common share.
The interval is scored against the realised median over the chart grid (`grid_realised_error_um`), which is the
truth the committed coverage readout uses; `pinned_interval_coverage_tabulation.py` does the same per battery.

STATUS
Descriptive, written after the Block M rows had been seen (2026-12-23) and before the rows of the fresh-world
confirmation (`dev13`) existed.  It proposes no rule and no threshold.  Rows inside a unit are correlated.

INPUTS (none modified)
  pinned_blockM_replay_unit_w*_rows.csv   the twelve first-round units, replayed with both arms
  dev13_mixture_pinned_rows.csv           the confirmation on fresh worlds, when it exists

    python -B -W error::RuntimeWarning pinned_mixture_displacement_bias_tabulation.py
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G
MAT = re.compile(r"^mix_true(?P<t>[0-9.]+)_staticcommon(?P<c>[0-9.]+)$")


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _q(v: list[float]) -> Optional[dict[str, Any]]:
    if not v:
        return None
    a = np.asarray(v, dtype=float)
    return {"n": int(a.size), "min": round(float(a.min()), 3), "q25": round(float(np.quantile(a, 0.25)), 3), "median": round(float(np.median(a)), 3),
            "q75": round(float(np.quantile(a, 0.75)), 3), "max": round(float(a.max()), 3)}


def load(name: str, paths: list[Path]) -> list[dict[str, Any]]:
    out = []
    for p in paths:
        with p.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                m = MAT.match(r["material"])
                assert m, r["material"]
                r["_battery"], r["_true"], r["_share"] = name, float(m["t"]), m["c"]
                out.append(r)
    return out


def tabulate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t in sorted({r["_true"] for r in rows}):
        for c in sorted({r["_share"] for r in rows}, key=float):
            sel = [r for r in rows if r["_true"] == t and r["_share"] == c]
            fit = [(r, _f(r["anchor_median_total_shift_um"])) for r in sel]
            fit = [(r, v) for r, v in fit if v is not None]
            dec = [r for r in sel if r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT")]
            kept = [r for r in dec if r["x11_verdict"] in ("SUPPORT", "CONTRADICT")]

            def est_err(rs: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
                # truth = the realised median over the chart grid, as in the committed coverage readout
                d = [(_f(r["error_estimate_um"]), _f(r["grid_realised_error_um"]), _f(r["nonrigid_orig_ci_low_um"]), _f(r["nonrigid_orig_ci_high_um"])) for r in rs]
                d = [x for x in d if None not in x]
                if not d:
                    return None
                return {"n": len(d), "estimate_minus_realised_true_residual_um": _q([e - tr for e, tr, _, _ in d]),
                        "interval_misses_the_realised_true_residual": int(sum(not (lo - 1e-9 <= tr <= hi + 1e-9) for _, tr, lo, hi in d))}

            out[f"true {t:g} um | static common {c}"] = {
                "rows": len(sel), "units": len({(r["_battery"], r["world"], r["family"]) for r in sel}),
                "rows_with_a_fitted_displacement": len(fit),
                "fitted_displacement_um": _q([v for _, v in fit]),
                "fitted_over_true": _q([v / t for _, v in fit]),
                "rows_fitted_below_half_the_true_shift": int(sum(v < 0.5 * t for _, v in fit)),
                "rows_with_the_in_sample_anchor_consistent": int(sum(r["anchor_consistent"] == "True" for r, _ in fit)),
                "fitted_over_true_where_the_anchor_is_consistent": _q([v / t for r, v in fit if r["anchor_consistent"] == "True"]),
                "exp1010_decisions": {"n": len(dec), "false": int(sum(r["exp1010_false_decision"] == "True" for r in dec)),
                                      "fitted_over_true": _q([_f(r["anchor_median_total_shift_um"]) / t for r in dec if _f(r["anchor_median_total_shift_um"]) is not None]),
                                      "estimate_against_truth": est_err(dec)},
                "kept_by_the_repaired_arm": {"n": len(kept), "false": int(sum(r["x11_false_decision"] == "True" for r in kept)),
                                             "fitted_over_true": _q([_f(r["anchor_median_total_shift_um"]) / t for r in kept if _f(r["anchor_median_total_shift_um"]) is not None]),
                                             "estimate_against_truth": est_err(kept)},
                "rows_with_the_fit_on_the_linear_bound": int(sum(r["lin_bound_active"] == "True" for r in sel)),
            }
    return out


def main() -> int:
    rt = G.assert_governed_runtime()
    batteries = {"blockM_replay": sorted(HERE.glob("pinned_blockM_replay_unit_w*_rows.csv"))}
    assert len(batteries["blockM_replay"]) == 12, len(batteries["blockM_replay"])
    d13 = HERE / "dev13_mixture_pinned_rows.csv"
    if d13.exists():
        batteries["dev13_confirmation"] = [d13]
    body: dict[str, Any] = {
        "script": "pinned_mixture_displacement_bias_tabulation", "runtime": rt,
        "status": "descriptive; written after the Block M rows were seen and before the dev13 rows existed; proposes no rule; rows within a unit are correlated",
        "fitted_displacement": "anchor_median_total_shift_um, the in-sample physical anchor's median total shift; recorded only on rows that reached the anchor",
        "inputs": {name: {p.name: G.sha256_file(p) for p in paths} for name, paths in batteries.items()},
        "by_battery": {},
    }
    allrows: list[dict[str, Any]] = []
    for name, paths in batteries.items():
        rows = load(name, paths)
        allrows += rows
        body["by_battery"][name] = tabulate(rows)
    if len(batteries) > 1:
        body["pooled"] = tabulate(allrows)
    sha = G.write_json(HERE / "pinned_mixture_displacement_bias_tabulation.json", body)
    for name, tab in body["by_battery"].items():
        print("==", name)
        for k, v in tab.items():
            fo, d = v["fitted_over_true"], v["exp1010_decisions"]
            print(f"  {k:36s} fits {v['rows_with_a_fitted_displacement']:4d}  fitted/true median {None if fo is None else fo['median']}  "
                  f"range {None if fo is None else (fo['min'], fo['max'])}  below half {v['rows_fitted_below_half_the_true_shift']:3d}  "
                  f"decisions {d['n']:3d} (false {d['false']})  kept {v['kept_by_the_repaired_arm']['n']:3d}  on bound {v['rows_with_the_fit_on_the_linear_bound']}")
    print("pinned_mixture_displacement_bias_tabulation.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
