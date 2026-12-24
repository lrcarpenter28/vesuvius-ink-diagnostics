"""The reported interval beside a static common field, by the share of the static field (`0.00 CU`; descriptive).

The interval of `exp1010` (`nonrigid_orig_ci_low_um`, `nonrigid_orig_ci_high_um`) has a statistical part built with
a two-sided 95 % multiplier (`stats.t.ppf(0.975, df)` in `round10_6_registration.py`).  The evaluator then widens
it by bounds for the landmarks the fit dropped and by an envelope over admissible widths
(`_nr_bounds_for_fit` in `round10_10_registration.py`).  So it should miss on at most 5 % of decisions.  `pinned_interval_coverage_tabulation.json` gives the pooled count on the mixture batteries.  Pooled, the
miss rate is close to nominal, and that hides how it depends on the static share.  This file splits the same
count by share, for both arms, on the Block M replay (12 units) and on the `dev13` confirmation (32 units).

Truth is `grid_realised_error_um`, the realised median residual over the chart grid, as in the committed readout.
A decided row is covered when low <= truth <= high.  The p value is a one-sided exact binomial test of the miss
count against 5 %; rows of one unit are correlated, so it is a guide and not a calibrated test.

Written after the rows it reads.  No bar is scored and no threshold is chosen.

Output: `pinned_interval_by_share_tabulation.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from scipy import stats

HERE = Path(__file__).resolve().parent
EPS = 1e-9
NOMINAL_MISS = 0.05
DEC = ("SUPPORT", "CONTRADICT")
MAT = re.compile(r"^mix_true(?P<t>[0-9.]+)_staticcommon(?P<f>[0-9.]+)$")
SOURCES = {
    "blockM_replay_12_units": sorted(HERE.glob("pinned_blockM_replay_unit_*_rows.csv")),
    "dev13_confirmation_32_units": [HERE / "dev13_mixture_pinned_rows.csv"],
}
ARMS = (("exp1010", "exp1010_verdict"), ("repaired_arm", "x11_verdict"))


def _f(x: Any) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _cell(recs: list[tuple[dict[str, str], float, float, float]]) -> dict[str, Any]:
    miss = [x for x in recs if not (x[1] - EPS <= x[3] <= x[2] + EPS)]
    n, k = len(recs), len(miss)
    return {
        "decided_with_an_interval": n, "missed": k, "miss_rate": None if not n else round(k / n, 4),
        "truth_below_the_interval": sum(1 for x in miss if x[3] < x[1] - EPS), "truth_above_the_interval": sum(1 for x in miss if x[3] > x[2] + EPS),
        "units_with_a_decision": len({(x[0]["world"], x[0]["family"]) for x in recs}), "units_with_a_miss": len({(x[0]["world"], x[0]["family"]) for x in miss}),
        "interval_width_um_median": None if not n else round(st.median(x[2] - x[1] for x in recs), 2),
        "one_sided_binomial_p_against_the_nominal_miss_rate": None if not n else round(float(stats.binomtest(k, n, NOMINAL_MISS, alternative="greater").pvalue), 5),
    }


def tabulate(paths: list[Path]) -> Optional[dict[str, Any]]:
    paths = [p for p in paths if p.exists()]
    if not paths:
        return None
    rows: list[dict[str, str]] = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    out: dict[str, Any] = {"files": len(paths), "rows": len(rows), "units": len({(r["world"], r["family"]) for r in rows}),
                           "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    for arm, vcol in ARMS:
        by: dict[str, list] = defaultdict(list)
        by_shift: dict[str, list] = defaultdict(list)
        for r in rows:
            if r[vcol] not in DEC:
                continue
            lo, hi, tr = _f(r["nonrigid_orig_ci_low_um"]), _f(r["nonrigid_orig_ci_high_um"]), _f(r["grid_realised_error_um"])
            m = MAT.match(r["material"])
            if None in (lo, hi, tr) or m is None:
                continue
            by[m.group("f")].append((r, lo, hi, tr))
            by_shift[f"true{m.group('t')}_share{m.group('f')}"].append((r, lo, hi, tr))
        allr = [x for v in by.values() for x in v]
        hi_share = [x for k, v in by.items() if float(k) >= 0.5 for x in v]
        out[arm] = {"all_shares": _cell(allr), "by_static_common_share": {k: _cell(by[k]) for k in sorted(by, key=float)},
                    "shares_of_0p5_and_above": _cell(hi_share), "by_true_shift_and_share": {k: _cell(by_shift[k]) for k in sorted(by_shift)},
                    "verdicts_of_the_missed_rows": dict(Counter(x[0][vcol] for x in allr if not (x[1] - EPS <= x[3] <= x[2] + EPS)))}
    return out


def main() -> None:
    out: dict[str, Any] = {
        "what": "interval coverage of the decisions made beside a static common field, split by the share of the static field; descriptive, written after the rows",
        "nominal": "statistical part two-sided 95 % (t multiplier at 0.975), then widened by the evaluator, so a miss rate of at most 0.05 per decision is what it claims",
        "truth": "grid_realised_error_um, the realised median residual over the chart grid",
    }
    for name, paths in SOURCES.items():
        out[name] = tabulate(paths)
    op = HERE / "pinned_interval_by_share_tabulation.json"
    op.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name in SOURCES:
        t = out[name]
        if t is None:
            print(name, "not present")
            continue
        print("==", name, "rows", t["rows"], "units", t["units"])
        for arm, _ in ARMS:
            a = t[arm]
            c = a["all_shares"]
            print(f"  {arm:12s} all shares: missed {c['missed']} of {c['decided_with_an_interval']} ({c['miss_rate']}) in {c['units_with_a_miss']} units | shares >= 0.5: "
                  f"{a['shares_of_0p5_and_above']['missed']} of {a['shares_of_0p5_and_above']['decided_with_an_interval']} ({a['shares_of_0p5_and_above']['miss_rate']}) in {a['shares_of_0p5_and_above']['units_with_a_miss']} units")
            for k, v in a["by_static_common_share"].items():
                print(f"       share {k}: missed {v['missed']:3d} of {v['decided_with_an_interval']:3d} ({v['miss_rate']}) below {v['truth_below_the_interval']} above {v['truth_above_the_interval']} units {v['units_with_a_miss']} of {v['units_with_a_decision']} p {v['one_sided_binomial_p_against_the_nominal_miss_rate']}")
    print(op.name, "sha256", hashlib.sha256(op.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
