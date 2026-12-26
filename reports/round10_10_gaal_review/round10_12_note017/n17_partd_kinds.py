"""Note 017, step 3: a third tabulation fixed BETWEEN the two halves of Part D: each kind of real shift on its own.

NOT part of the design freeze, and weaker than it, like the two addenda.  The reading of the freeze and both addenda pool
the plain shifts (K2) with the shift beside static shared structure (K3) into one yield, "plain".  A look at the first
half, kind by kind, shows that the pooled figure hides a difference: the primaries of the freeze let nearly every plain
shift pass and far fewer of the shifts beside static structure.  Schedule B has a cell for each (cell 0 and cell 15), and
cell 15 carries a stop rule of its own (`S2c`), so the difference bears on which cut a head-to-head should carry.

What I had seen when the part `plan` wrote its file: everything the plans of the two addenda and of the regression check
on seen rows name, and the first half of Part D split by kind (the counts the plan records).  No row of the second half
had been gathered or read; its unit files were being written by the run and I had opened none.

For the named operating points (the committed rule, the two primaries of the freeze, the two both-directions primaries
of the first addendum), with the cut-points of the first half, and for each group of scenes:

  guard     scene-directions in which the guard statistic passes, whatever the reference would do
  signable  scene-directions the reference could sign: every gate before the null passed and the gate of one voxel met
  one       signable and the guard passes                 (the form `one` of the second addendum)
  guard2    the same, and the other direction of the volume passes the guard too

Groups: K2 at 15 and at 18 um; K3; K5 by drift direction and slope; K6 by share; K0.  Two expectations for the second
half, both of them checks that the second half repeats the first.

    python -B -W error::RuntimeWarning n17_partd_kinds.py plan     (before the second half is gathered)
    python -B -W error::RuntimeWarning n17_partd_kinds.py run      (after the reading of the freeze exists)

Builds no world and draws nothing.  0.00 CU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import n17_partd_addendum as A1  # noqa: E402
import n17_partd_addendum2 as A2  # noqa: E402
import n17_partd_select as SEL  # noqa: E402
from n17_partd_select import passed, sha, utc  # noqa: E402

PLAN = HERE / "n17_partd_kinds_plan.json"
OUT = HERE / "n17_partd_kinds.json"
E1_K3 = (0.46, 0.66)
E1_K2_AT_LEAST = 0.94
E2_GAIN_AT_LEAST = 0.05
EXPECTATIONS = [
    {"id": "KE1", "statement": f"On the second half the all-shares primary of the freeze lets between {E1_K3[0]} and {E1_K3[1]} of the scene-directions of K3 pass (the guard alone), and at least {E1_K2_AT_LEAST} of K2 at each of the two shifts.",
     "basis": "first half: 107 of 192 = 0.557 on K3; 188 and 187 of 192 on K2", "confidence": "about four chances in five; it says that the second half repeats the first and no more"},
    {"id": "KE2", "statement": f"On the second half the primary of the family of the shares 0.50 to 0.80 lets at least {E2_GAIN_AT_LEAST} more of the scene-directions of K3 pass than the all-shares primary does.",
     "basis": "first half: 127 against 107 of 192, a gain of 0.104; the two differ in one cut-point only, so the gain cannot be negative", "confidence": "about nine chances in ten"},
]


def kind_of(r: dict[str, Any]) -> str:
    return str(r["kind"]).split("_")[0]


def groups() -> list[tuple[str, Callable[[dict[str, Any]], bool]]]:
    out: list[tuple[str, Callable[[dict[str, Any]], bool]]] = [
        ("K2|15 um", lambda r: kind_of(r) == "K2" and abs(float(r["true_shift_um"]) - 15.0) < 1e-9),
        ("K2|18 um", lambda r: kind_of(r) == "K2" and abs(float(r["true_shift_um"]) - 18.0) < 1e-9),
        ("K3", lambda r: kind_of(r) == "K3"),
    ]
    for odir in ("along", "across", "along_opposing"):
        for slope in (0.5, 1.0, 2.0, 3.0):
            out.append((f"K5|{odir}|slope {slope:g}", lambda r, odir=odir, slope=slope: kind_of(r) == "K5" and r["_odir"] == odir and abs(float(r["_slope"]) - slope) < 1e-9))
    for sh in ("0.35", "0.80"):
        out.append((f"K6|share {sh}", lambda r, sh=sh: kind_of(r) == "K6" and A1.share_of(r) == sh))
    out.append(("K0", lambda r: kind_of(r) == "K0"))
    return out


def tabulate(rows: Sequence[dict[str, Any]], ops: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    signable = [A1.gates_ok(r) for r in rows]
    for label, op in ops.items():
        g = [bool(passed(op, r)) for r in rows]
        fl = A2.forms_of(op, rows)
        per: dict[str, Any] = {}
        for name, f in groups():
            idx = [i for i, r in enumerate(rows) if f(r)]
            per[name] = {"scene_directions": len(idx), "guard": sum(1 for i in idx if g[i]), "signable": sum(1 for i in idx if signable[i]), "one": sum(1 for i in idx if fl["one"][i]),
                         "guard2": sum(1 for i in idx if fl["guard2"][i])}
        out[label] = {"name": op["name"], "cuts": op["cuts"], "groups": per}
    return out


def named_ops() -> dict[str, dict[str, Any]]:
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    plan1 = json.loads(A1.PLAN.read_text(encoding="utf-8"))
    by = {o["name"]: o for o in sel["operating_points"]}
    return {label: by[nm] for label, nm in A2.named(sel, plan1).items()}


def part_plan() -> None:
    if PLAN.exists():
        raise SystemExit("the plan exists; it is written once")
    present = sorted(p.name for p in HERE.glob("n17_partd_rows_H2*.csv")) + [n for n in ("n17_partd_analysis.json", "n17_partd_run_ledger_H2.json", "n17_partd_posthoc.json", "n17_partd_addendum.json", "n17_partd_addendum2.json")
                                                                           if (HERE / n).exists()]
    if present:
        raise SystemExit(f"a table or a reading of the second half exists already: {present}")
    ops = named_ops()
    h1 = SEL.load("H1")
    doc = {"what": "Note 017, step 3: the plan of a third tabulation of Part D, each kind of real shift on its own (described in the script). Written BETWEEN the two halves, after the plans of the two addenda and of the regression check on "
                   "seen rows, and before any row of the second half was gathered. Outside the design freeze and weaker than it. Builds no world. 0.00 CU.",
           "what_i_had_seen": "everything the plans of the two addenda and of the regression check on seen rows name, and the first half split by kind (the counts under `first_half`); no row of the second half",
           "script_sha256": sha(Path(__file__)), "freeze_sha256": sha(HERE / "n17_partd_freeze.json"), "derive_sha256": sha(HERE / "n17_partd_derive.py"), "select_script_sha256": sha(HERE / "n17_partd_select.py"),
           "selected_sha256": sha(HERE / "n17_partd_selected.json"), "first_addendum_plan_sha256": sha(A1.PLAN), "second_addendum_plan_sha256": sha(A2.PLAN),
           "seen_guard_plan_sha256": sha(HERE / "n17_seen_guard_plan.json") if (HERE / "n17_seen_guard_plan.json").exists() else None,
           "tables_or_readings_of_the_second_half_present_when_written": present,
           "unit_files_of_the_second_half_on_disk_when_written": len(list((HERE / "_partd_units").glob("H2_*.json"))), "unit_files_of_the_second_half_read_by_me_when_written": 0,
           "columns": {"guard": "scene-directions in which the guard statistic passes", "signable": "scene-directions the reference could sign: every gate before the null passed and the gate of one voxel met",
                       "one": "signable and the guard passes", "guard2": "the same, and the other direction of the volume passes the guard too"},
           "named_operating_points": {label: op["name"] for label, op in ops.items()},
           "expectations": EXPECTATIONS, "expectation_numbers": {"KE1_K3_between": list(E1_K3), "KE1_K2_at_least": E1_K2_AT_LEAST, "KE2_gain_at_least": E2_GAIN_AT_LEAST},
           "it_decides_nothing": "No rule of the freeze is read in this counting and nothing is selected by it. The conclusion of Note 017 is the one the freeze prescribes.",
           "first_half": tabulate(h1, ops), "written_utc": utc()}
    PLAN.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: doc[k] for k in ("script_sha256", "tables_or_readings_of_the_second_half_present_when_written", "unit_files_of_the_second_half_on_disk_when_written", "written_utc")}, indent=1))


def share(c: dict[str, int], key: str = "guard") -> float:
    return c[key] / c["scene_directions"]


def part_run() -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if not (HERE / "n17_partd_analysis.json").exists():
        raise SystemExit("the reading of the freeze comes first")
    ops = named_ops()
    assert {label: op["name"] for label, op in ops.items()} == plan["named_operating_points"]
    h1, h2 = SEL.load("H1"), SEL.load("H2")
    t1, t2 = tabulate(h1, ops), tabulate(h2, ops)
    assert t1 == plan["first_half"], "the first half no longer gives the counts the plan recorded"
    all_shares, s50 = "primary of the freeze, all_shares", "primary of the freeze, shares_0p50_to_0p80"
    g = t2[all_shares]["groups"]
    k3_all, k3_s50 = share(g["K3"]), share(t2[s50]["groups"]["K3"])
    numbers = {"KE1": {"K3": [g["K3"]["guard"], g["K3"]["scene_directions"], round(k3_all, 4)], "K2|15 um": [g["K2|15 um"]["guard"], g["K2|15 um"]["scene_directions"], round(share(g["K2|15 um"]), 4)],
                       "K2|18 um": [g["K2|18 um"]["guard"], g["K2|18 um"]["scene_directions"], round(share(g["K2|18 um"]), 4)]},
               "KE2": {"K3_all_shares_cut": round(k3_all, 4), "K3_cut_on_shares_0p50_to_0p80": round(k3_s50, 4), "gain": round(k3_s50 - k3_all, 4)}}
    held = {"KE1": bool(E1_K3[0] <= k3_all <= E1_K3[1] and share(g["K2|15 um"]) >= E1_K2_AT_LEAST and share(g["K2|18 um"]) >= E1_K2_AT_LEAST), "KE2": bool(k3_s50 - k3_all >= E2_GAIN_AT_LEAST)}
    doc = {"what": "Note 017, step 3: the third tabulation of Part D fixed between its halves: each kind of real shift on its own, both halves, with the cut-points of the first half. Outside the design freeze. Builds no world. 0.00 CU.",
           "plan_sha256": sha(PLAN), "plan_written_utc": plan["written_utc"], "script_sha256": sha(Path(__file__)), "script_is_the_one_the_plan_names": sha(Path(__file__)) == plan["script_sha256"],
           "selected_sha256": sha(HERE / "n17_partd_selected.json"), "analysis_sha256": sha(HERE / "n17_partd_analysis.json"),
           "rows": {"H1": len(h1), "H2": len(h2)}, "columns": plan["columns"], "named_operating_points": plan["named_operating_points"],
           "first_half": t1, "second_half": t2,
           "expectations": [{**e, "held": held[e["id"]], "numbers": numbers[e["id"]]} for e in EXPECTATIONS], "expectations_[id,held]": [[e["id"], held[e["id"]]] for e in EXPECTATIONS],
           "written_utc": utc()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"expectations": doc["expectations_[id,held]"], "numbers": numbers, "script_is_the_one_the_plan_names": doc["script_is_the_one_the_plan_names"], "written_utc": doc["written_utc"]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("plan", "run"))
    a = ap.parse_args()
    {"plan": part_plan, "run": part_run}[a.part]()


if __name__ == "__main__":
    main()
