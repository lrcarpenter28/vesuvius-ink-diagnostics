"""Note 017, for the Part H proposal: the committed rows of Stage 3 by PAIR OF DIRECTIONS: did one direction decide, or both?

Reads the COMMITTED row tables of Notes 013 and 015 (all 64 parents of 1069700|10697005, seen worlds).  Every volume was
evaluated from A to B and from B to A for each proposal; this script puts the two rows of a volume and proposal side by side
and counts what a rule "a decision stands only when both directions give it" would have kept of each layer's decisions.
Builds no world, draws nothing, evaluates nothing.

POST HOC, descriptive, and on seen worlds: written after the first half of Part D had been seen (where the oblique-alone
volumes that passed a guard passed mostly in one direction only), while its second half was running.  It has no bar and it
selects nothing.  By Decision 40 a replay of these parents can be a regression check and no more: that the three false
SUPPORTs of Stage 3b stand in one direction only is necessary for such a rule, and shows nothing about fresh worlds.

Right and false are the committed definitions (`n13_stage3a.is_false`): right is a SUPPORT of CORRECT or a CONTRADICT of
WRONG; false is a SUPPORT of anything but CORRECT, or a CONTRADICT of CORRECT.

    python -B -W error::RuntimeWarning n17_seen_pairs.py
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
OUT = HERE / "n17_seen_pairs.json"
TABLES = [REVIEW / "round10_11_note013" / "n13_stage3a_rows.csv"] + [REVIEW / "round10_11_note015" / f"n15_stage3b_rows_B{i}.csv" for i in (1, 2, 3)]
LAYERS = ("baseline_exp1010", "exp1010_psdfb", "x11", "x11g", "x13c", "x13c_oneratio")
DIRECTIONS = ("A_to_B", "B_to_A")
DECISIONS = ("SUPPORT", "CONTRADICT")


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def is_right(verdict: str, truth: str) -> bool:
    return (verdict == "SUPPORT" and truth == "CORRECT") or (verdict == "CONTRADICT" and truth == "WRONG")


def is_false(verdict: str, truth: str) -> bool:
    return (verdict == "SUPPORT" and truth != "CORRECT") or (verdict == "CONTRADICT" and truth == "CORRECT")


def frac(k: int, n: int) -> Any:
    return None if n == 0 else round(k / n + 1e-12, 3)


def tally(pairs: list[tuple[dict[str, str], dict[str, str]]], lay: str) -> dict[str, Any]:
    c: Counter = Counter()
    parents_false: set[int] = set()
    parents_false_kept: set[int] = set()
    for a, b in pairs:
        va, vb = a[f"{lay}_verdict"], b[f"{lay}_verdict"]
        same = va == vb and va in DECISIONS
        c["pairs"] += 1
        c["pairs_in_which_both_directions_decide_alike"] += int(same)
        c["pairs_in_which_one_direction_supports_and_the_other_contradicts"] += int({va, vb} == set(DECISIONS))
        c["pairs_in_which_one_direction_decides_and_the_other_does_not"] += int((va in DECISIONS) != (vb in DECISIONS))
        false_here = False
        for r, v in ((a, va), (b, vb)):
            t = r["realized_truth_class"]
            if v not in DECISIONS:
                continue
            c["decisions"] += 1
            c["decisions_kept"] += int(same)
            if is_right(v, t):
                c[f"right_{v}"] += 1
                c[f"right_{v}_kept"] += int(same)
            elif is_false(v, t):
                c[f"false_{v}"] += 1
                c[f"false_{v}_kept"] += int(same)
                false_here = True
            else:
                c["neither_right_nor_false"] += 1
                c["neither_right_nor_false_kept"] += int(same)
        if false_here:
            c["pairs_with_a_false_decision"] += 1
            parents_false.add(int(a["parent_idx"]))
            if same:
                c["pairs_with_a_false_decision_kept"] += 1
                parents_false_kept.add(int(a["parent_idx"]))
    keys = ("pairs", "pairs_in_which_both_directions_decide_alike", "pairs_in_which_one_direction_decides_and_the_other_does_not", "pairs_in_which_one_direction_supports_and_the_other_contradicts",
            "decisions", "decisions_kept", "right_SUPPORT", "right_SUPPORT_kept", "right_CONTRADICT", "right_CONTRADICT_kept", "false_SUPPORT", "false_SUPPORT_kept", "false_CONTRADICT", "false_CONTRADICT_kept",
            "neither_right_nor_false", "neither_right_nor_false_kept", "pairs_with_a_false_decision", "pairs_with_a_false_decision_kept")
    out: dict[str, Any] = {k: int(c[k]) for k in keys}
    out["right_decisions"] = out["right_SUPPORT"] + out["right_CONTRADICT"]
    out["right_decisions_kept"] = out["right_SUPPORT_kept"] + out["right_CONTRADICT_kept"]
    out["false_decisions"] = out["false_SUPPORT"] + out["false_CONTRADICT"]
    out["false_decisions_kept"] = out["false_SUPPORT_kept"] + out["false_CONTRADICT_kept"]
    out["share_of_right_decisions_kept"] = frac(out["right_decisions_kept"], out["right_decisions"])
    out["share_of_right_SUPPORT_kept"] = frac(out["right_SUPPORT_kept"], out["right_SUPPORT"])
    out["share_of_false_decisions_kept"] = frac(out["false_decisions_kept"], out["false_decisions"])
    out["parents_with_a_false_decision"] = len(parents_false)
    out["parents_with_a_false_decision_kept"] = len(parents_false_kept)
    return out


def main() -> None:
    rows: list[dict[str, str]] = []
    for p in TABLES:
        with p.open(newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    root_ns = sorted({(int(r["root"]), int(r["namespace"])) for r in rows})
    parents = sorted({int(r["parent_idx"]) for r in rows})
    grouped: dict[tuple, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in rows:
        key = (int(r["parent_idx"]), r["family"], r["pitch_um"], int(r["cell"]), r["volume_sha256_16"], r["subcase_label"])
        assert r["direction"] in DIRECTIONS and r["direction"] not in grouped[key], "a volume and proposal with a direction twice"
        grouped[key][r["direction"]] = r
    assert all(len(v) == 2 for v in grouped.values()), "a volume and proposal without both directions"
    pairs = [(v["A_to_B"], v["B_to_A"]) for _, v in sorted(grouped.items(), key=lambda kv: kv[0])]
    cells = sorted({int(a["cell"]) for a, _ in pairs})
    by_layer: dict[str, Any] = {}
    for lay in LAYERS:
        d = {"all_cells": tally(pairs, lay), "by_cell": {str(c): tally([p for p in pairs if int(p[0]["cell"]) == c], lay) for c in cells}}
        d["by_cell"] = {c: v for c, v in d["by_cell"].items() if v["decisions"] > 0}
        by_layer[lay] = d
    # the false decisions of x13c, pair by pair
    x_false = []
    for a, b in pairs:
        for r, other in ((a, b), (b, a)):
            v, t = r["x13c_verdict"], r["realized_truth_class"]
            if v in DECISIONS and is_false(v, t):
                x_false.append([int(r["parent_idx"]), int(r["cell"]), int(r["obs_index_in_slot"]), r["direction"], v, other["x13c_verdict"], other["exp1010_psdfb_verdict"]])
    out = {"what": "Note 017, for the Part H proposal: the committed rows of Stage 3 (Notes 013 and 015; 1069700|10697005, all 64 parents; seen worlds) put side by side by volume, proposal and direction, and what a rule "
                   "\"a decision stands only when both directions give it\" would have kept of each layer's decisions. A tabulation: no world is built and nothing is drawn. POST HOC, descriptive, seen worlds: no bar, "
                   "nothing is selected by it, and by Decision 40 it can be a regression check and no more. 0.00 CU.",
           "when": "written after the first half of Part D had been seen, while its second half was running",
           "tables_read": {p.name: sha_file(p) for p in TABLES}, "rows": len(rows), "pairs_in_the_rows": [list(p) for p in root_ns], "parents_in_the_rows": len(parents),
           "pairs_of_directions": len(pairs), "pairs_whose_two_directions_differ_in_truth_class": sum(1 for a, b in pairs if a["realized_truth_class"] != b["realized_truth_class"]),
           "kept": "a decision is kept when the other direction of the same volume and proposal gives the same verdict (SUPPORT with SUPPORT, CONTRADICT with CONTRADICT)",
           "by_layer": by_layer,
           "false_decisions_of_x13c_[parent,cell,observation,direction,verdict,x13c in the other direction,reference in the other direction]": x_false,
           "script_sha256": sha_file(Path(__file__)), "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("rows", "pairs_in_the_rows", "parents_in_the_rows", "pairs_of_directions", "pairs_whose_two_directions_differ_in_truth_class",
                                          "false_decisions_of_x13c_[parent,cell,observation,direction,verdict,x13c in the other direction,reference in the other direction]")}, indent=1))
    for lay in LAYERS:
        print(lay, json.dumps(by_layer[lay]["all_cells"]))


if __name__ == "__main__":
    main()
