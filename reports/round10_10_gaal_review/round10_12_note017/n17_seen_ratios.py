"""Note 017, for clause (d) of Decision 42: where the lag-drop ratios far below zero sit in the COMMITTED rows of Stage 3.

Reads the row tables of Notes 013 and 015 (all 64 parents of 1069700|10697005, seen worlds) and tabulates them.  Builds no world,
draws nothing, evaluates nothing.  POST HOC and descriptive: it was first run as a scratch tabulation while Part D was running,
after the design freeze of Part D; it has no bar and no cut-point is taken from it.

    python -B -W error::RuntimeWarning n17_seen_ratios.py
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
OUT = HERE / "n17_seen_ratios.json"
TABLES = [REVIEW / "round10_11_note013" / "n13_stage3a_rows.csv"] + [REVIEW / "round10_11_note015" / f"n15_stage3b_rows_B{i}.csv" for i in (1, 2, 3)]
FAR_BELOW = -0.25
DRIFTING_CELLS = (14, 16, 19)  # the cells of the schedule in which something moves with depth: oblique shared structure, and real shifts whose sheets tilt


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def right(verdict: str, truth: str) -> bool:
    """As in the rules of Stage 3b: a SUPPORT of a CORRECT proposal or a CONTRADICT of a WRONG one."""
    return (verdict == "SUPPORT" and truth == "CORRECT") or (verdict == "CONTRADICT" and truth == "WRONG")


def is_false(verdict: str, truth: str) -> bool:
    """The committed rule of Stage 3 (`n13_stage3a.is_false`): a SUPPORT of anything but a CORRECT proposal, or a CONTRADICT of a CORRECT one.
    A CONTRADICT where no correspondence exists is neither right in the sense above nor false."""
    return (verdict == "SUPPORT" and truth != "CORRECT") or (verdict == "CONTRADICT" and truth == "CORRECT")


def dist(values: list[float]) -> dict[str, Any]:
    v = np.sort(np.array(values, dtype=np.float64))
    n = int(v.size)
    if n == 0:
        return {"rows_with_a_first_ratio": 0}
    p5, p50, p95 = (float(x) for x in np.percentile(v, [5, 50, 95]))
    return {"rows_with_a_first_ratio": n, "p05": round(p5, 4), "median": round(p50, 4), "p95": round(p95, 4), "smallest": round(float(v[0]), 4), "below_minus_0p25": int((v < FAR_BELOW).sum()), "below_minus_1": int((v < -1.0).sum()),
            "at_or_above_0p25": int((v >= 0.25).sum())}


def main() -> None:
    rows: list[dict[str, str]] = []
    for p in TABLES:
        with p.open(newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    pairs = sorted({(int(r["root"]), int(r["namespace"])) for r in rows})
    parents = sorted({int(r["parent_idx"]) for r in rows})
    decisions = [r for r in rows if r["x13c_verdict"] in ("SUPPORT", "CONTRADICT")]
    by_cell: dict[int, dict[str, Any]] = {}
    far_all: list[float] = []
    for cell in sorted({int(r["cell"]) for r in decisions}):
        dc = [r for r in decisions if int(r["cell"]) == cell]
        far = []
        for r in dc:
            formed = [x for x in (num(r["drop1_lagc_ratio"]), num(r["drop2_lagc_ratio"])) if x is not None]
            if formed and min(formed) < FAR_BELOW:
                far.append((min(formed), r))
        far_all.extend(x for x, _ in far)
        by_cell[cell] = {"stratum": sorted({r["stratum"] for r in dc}), "chart_b_pitch_factor": sorted({float(r["sample_pitch_b_factor"]) for r in dc}), "decisions": len(dc), "SUPPORT": sum(1 for r in dc if r["x13c_verdict"] == "SUPPORT"), "CONTRADICT": sum(1 for r in dc if r["x13c_verdict"] == "CONTRADICT"),
                         "decisions_with_a_ratio_far_below_zero": len(far), "of_them_SUPPORT": sum(1 for _, r in far if r["x13c_verdict"] == "SUPPORT"),
                         "of_them_CONTRADICT": sum(1 for _, r in far if r["x13c_verdict"] == "CONTRADICT"),
                         "of_them_right": sum(1 for _, r in far if right(r["x13c_verdict"], r["realized_truth_class"])),
                         "of_them_false": sum(1 for _, r in far if is_false(r["x13c_verdict"], r["realized_truth_class"])),
                         "median_of_the_smaller_ratio_among_them": None if not far else round(float(np.median([x for x, _ in far])), 4), "smallest_ratio_among_them": None if not far else round(min(x for x, _ in far), 5)}
    static = [c for c in by_cell if c not in DRIFTING_CELLS]
    first: dict[str, Any] = {}
    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        x = num(r["drop1_lagc_ratio"])
        if x is None:
            continue
        cell = int(r["cell"])
        groups[(cell, "all")].append(x)
        if cell in (14, 16, 19):
            groups[(cell, f"slope {float(r['slope_um_per_vx']):g}" + (f", {r['tilt_direction']}" if r["tilt_direction"] else ""))].append(x)
    for (cell, tag), v in sorted(groups.items(), key=lambda t: (t[0][0], t[0][1] != "all", t[0][1])):
        first.setdefault(str(cell), {})[tag] = dist(v)
    n_far = sum(c["decisions_with_a_ratio_far_below_zero"] for c in by_cell.values())
    false_rows = [r for r in decisions if is_false(r["x13c_verdict"], r["realized_truth_class"])]
    false_ratios = [[int(r["parent_idx"]), int(r["cell"]), int(r["obs_index_in_slot"]), r["direction"], num(r["drop1_lagc_ratio"]), num(r["drop2_lagc_ratio"])] for r in false_rows]
    false_values = [x for row in false_ratios for x in row[4:] if x is not None]
    out = {"what": "Note 017, clause (d) of Decision 42: the lag-drop ratios far below zero in the committed rows of Stage 3 (Notes 013 and 015; 1069700|10697005, all 64 parents; seen worlds). A tabulation: no world is built and nothing is drawn. "
                   "POST HOC and descriptive: no bar, and no cut-point is taken from it. 0.00 CU.",
           "tables_read": {p.name: sha_file(p) for p in TABLES}, "rows_read": len(rows), "pairs_in_the_rows": [list(p) for p in pairs], "parents_in_the_rows": len(parents),
           "far_below_zero_means_below": FAR_BELOW, "decisions_of_x13c": len(decisions), "SUPPORT": sum(1 for r in decisions if r["x13c_verdict"] == "SUPPORT"),
           "CONTRADICT": sum(1 for r in decisions if r["x13c_verdict"] == "CONTRADICT"), "decisions_with_a_ratio_far_below_zero": n_far, "smallest_ratio_among_them": round(min(far_all), 5),
           "cells_in_which_something_moves_with_depth": list(DRIFTING_CELLS),
           "of_them_in_the_other_cells": sum(by_cell[c]["decisions_with_a_ratio_far_below_zero"] for c in static),
           "of_them_in_cells_14_16_19": sum(by_cell[c]["decisions_with_a_ratio_far_below_zero"] for c in by_cell if c in DRIFTING_CELLS),
           "of_them_right": sum(c["of_them_right"] for c in by_cell.values()), "of_them_false": sum(c["of_them_false"] for c in by_cell.values()),
           "decisions_neither_right_nor_false_[a CONTRADICT where no correspondence exists]": sum(1 for r in decisions if not right(r["x13c_verdict"], r["realized_truth_class"]) and not is_false(r["x13c_verdict"], r["realized_truth_class"])),
           "false_decisions_of_x13c": len(false_rows), "their_ratios_[parent,cell,observation,direction,first ratio,second ratio]": false_ratios,
           "smallest_ratio_of_a_false_decision": None if not false_values else round(min(false_values), 5), "largest_ratio_of_a_false_decision": None if not false_values else round(max(false_values), 5),
           "decisions_by_cell": {str(c): v for c, v in by_cell.items()},
           "first_ratio_of_every_row_that_has_one_[by cell, then by scene; percentiles by linear interpolation]": first,
           "script_sha256": sha_file(Path(__file__)), "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("rows_read", "pairs_in_the_rows", "parents_in_the_rows", "decisions_of_x13c", "SUPPORT", "CONTRADICT", "decisions_with_a_ratio_far_below_zero", "smallest_ratio_among_them",
                                          "of_them_in_the_other_cells", "of_them_in_cells_14_16_19", "of_them_right", "of_them_false", "false_decisions_of_x13c",
                                          "their_ratios_[parent,cell,observation,direction,first ratio,second ratio]", "smallest_ratio_of_a_false_decision", "largest_ratio_of_a_false_decision")}, indent=1))
    for c, v in out["decisions_by_cell"].items():
        print(c, {k: v[k] for k in ("decisions", "decisions_with_a_ratio_far_below_zero", "of_them_SUPPORT", "of_them_CONTRADICT", "of_them_false", "median_of_the_smaller_ratio_among_them", "smallest_ratio_among_them")})
    for c, g in first.items():
        for tag, d in g.items():
            print(c, tag, d)


if __name__ == "__main__":
    main()
