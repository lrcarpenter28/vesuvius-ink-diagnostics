"""Note 017, step 3: four further tabulations of the Part D rows, for the Part H proposal.  NOT part of the design freeze.

They were fixed while the run was going on and before any row of 1069600|10696123 had been read (see `n17_partd_posthoc_plan.json`,
written by the part `plan` of this script: it records the digest of this file and that no table and no reading of Part D existed).
They are still outside the freeze: they have no bar and no prediction, and nothing is selected by them.  Builds no world.  0.00 CU.

  S1  the operating points among the rows the reference could sign: scene-directions where every gate of the reference before
      the null passed and the gate of one voxel is met (as close to "signed" as a call with two surrogates comes)
  S2  every operating point together with the committed two-ratio rule (C1 at its limit of 0.25): what a guard added to the
      lag-drop test, and not put in its place, lets pass and keeps
  S3  the two primary operating points by parent: how many parents hold an oblique-alone volume that passes
  S4  where the reference could sign on oblique structure alone: counts by share and slope, and by lattice position, direction and noise

    python -B -W error::RuntimeWarning n17_partd_posthoc.py plan     (before the first half is gathered)
    python -B -W error::RuntimeWarning n17_partd_posthoc.py run      (after the reading of the freeze exists)
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import n17_partd_derive as D  # noqa: E402
import n17_partd_select as SEL  # noqa: E402
from n17_partd_select import K1, K2, K3, K4, K5, count, is_mild_tilt, is_on_oblique50, is_plain, passed  # noqa: E402

PLAN = HERE / "n17_partd_posthoc_plan.json"
OUT = HERE / "n17_partd_posthoc.json"
COMMITTED_RULE = {"candidate": "C1_arm_both_ratios_below", "cuts": [0.25]}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gates_ok(r: dict[str, Any]) -> bool:
    """Every gate of the reference before the null passed, and the gate of one voxel is met (as in the reading of the freeze)."""
    return bool(r["_d"]["arm_all_gates_before_the_null_passed"] and r["_d"]["arm_gate_at_least_one_voxel"] is True)


def groups_of(rows: Sequence[dict[str, Any]], flags: Sequence[bool], only: Callable[[dict[str, Any]], bool] = lambda r: True) -> dict[str, Any]:
    """Pass counts for the populations the freeze reads an operating point on, among the rows for which `only` holds."""
    def sub(f: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        idx = [i for i, r in enumerate(rows) if only(r) and f(r)]
        return count([rows[i] for i in idx], [flags[i] for i in idx])

    out = {"K1_" + fam: sub(lambda r, f=f: r["kind"] == K1 and f(r)) for fam, f in SEL.FAMILIES}
    out["K1_share_0p35"] = sub(lambda r: r["kind"] == K1 and abs(r["share"] - 0.35) < 1e-9)
    out.update({"plain_K2_K3": sub(is_plain), "on_oblique_K4_share_0p50": sub(is_on_oblique50), "mild_tilt_K5_slopes_0p5_1": sub(is_mild_tilt)})
    return out


def by_parent(rows: Sequence[dict[str, Any]], flags: Sequence[bool], f: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    vols: dict[int, dict[tuple, bool]] = defaultdict(dict)
    for r, fl in zip(rows, flags):
        if f(r):
            v = vols[int(r["parent_idx"])]
            v[r["_vol"]] = v.get(r["_vol"], False) or bool(fl)
    per = {str(p): [sum(v.values()), len(v)] for p, v in sorted(vols.items())}
    return {"parents": len(per), "parents_with_a_volume_passing": sum(1 for k, _ in per.values() if k > 0), "volumes_passing_[k,n]_by_parent": per}


def tabulate(halves: dict[str, Sequence[dict[str, Any]]], ops: Sequence[dict[str, Any]], primaries: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    k1_fam = {fam: (lambda r, f=f: r["kind"] == K1 and f(r)) for fam, f in SEL.FAMILIES}

    # S4: where the reference could sign on oblique structure alone
    load: dict[str, Any] = {}
    for h, rows in halves.items():
        k1 = [r for r in rows if r["kind"] == K1]

        def tally(key: Callable[[dict[str, Any]], str]) -> dict[str, list[int]]:
            g: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for r in k1:
                e = g[key(r)]
                e[0] += int(gates_ok(r))
                e[1] += 1
            return {k: v for k, v in sorted(g.items())}

        load[h] = {"all_[could sign, rows]": [sum(1 for r in k1 if gates_ok(r)), len(k1)], "volumes_with_a_direction_that_could_sign": len({r["_vol"] for r in k1 if gates_ok(r)}), "volumes": len({r["_vol"] for r in k1}),
                   "by_share": tally(lambda r: f"{r['share']:.2f}"), "by_share_and_slope": tally(lambda r: f"{r['share']:.2f}|{r['_slope']:g}"), "by_drift_direction": tally(lambda r: str(r["_odir"])),
                   "by_lattice_direction_and_noise": tally(lambda r: f"{r['lattice_position']}|{r['direction']}|{r['noise_model']}"), "by_family": tally(lambda r: str(r["family"]))}
    out["S4_K1_rows_the_reference_could_sign"] = load

    # S1 and S2: every operating point among the rows the reference could sign, and together with the committed rule
    table = []
    for op in ops:
        ent: dict[str, Any] = {"name": op["name"], "candidate": op["candidate"], "level": op["level"], "cut_population": op["cut_population"], "cuts": op["cuts"]}
        for h, rows in halves.items():
            fl = [passed(op, r) for r in rows]
            both = [a and passed(COMMITTED_RULE, r) for a, r in zip(fl, rows)]
            ent[h] = {"S1_among_rows_the_reference_could_sign": groups_of(rows, fl, gates_ok), "S2_with_the_committed_rule": groups_of(rows, both),
                      "S2_with_the_committed_rule_among_rows_the_reference_could_sign": groups_of(rows, both, gates_ok)}
        table.append(ent)
    out["operating_points"] = table
    out["the_committed_rule_alone"] = {h: {"all_rows": groups_of(rows, [passed(COMMITTED_RULE, r) for r in rows]), "among_rows_the_reference_could_sign": groups_of(rows, [passed(COMMITTED_RULE, r) for r in rows], gates_ok)}
                                       for h, rows in halves.items()}
    out["no_guard_at_all"] = {h: {"among_rows_the_reference_could_sign": groups_of(rows, [True] * len(rows), gates_ok)} for h, rows in halves.items()}

    # S3: the primaries by parent
    by_name = {op["name"]: op for op in ops}
    prim: dict[str, Any] = {}
    for fam, p in primaries.items():
        name = p.get("primary")
        if name is None:
            prim[fam] = None
            continue
        op = by_name[name]
        ent = {"name": name, "cuts": op["cuts"]}
        for h, rows in halves.items():
            fl = [passed(op, r) for r in rows]
            ent[h] = {"K1_volumes_of_the_family": by_parent(rows, fl, k1_fam[fam]), "K1_volumes_of_the_family_among_rows_the_reference_could_sign": by_parent(rows, fl, lambda r: k1_fam[fam](r) and gates_ok(r))}
        prim[fam] = ent
    out["S3_primaries_by_parent"] = prim
    return out


def part_plan() -> None:
    if PLAN.exists():
        raise SystemExit("the plan exists; it is written once")
    present = sorted(p.name for p in HERE.glob("n17_partd_rows_H*.csv")) + [n for n in ("n17_partd_selected.json", "n17_partd_analysis.json", "n17_partd_run_ledger_H1.json", "n17_partd_run_ledger_H2.json") if (HERE / n).exists()]
    if present:
        raise SystemExit(f"a table or a reading of Part D exists already: {present}")
    doc = {"what": "Note 017, step 3: the plan of four further tabulations of the Part D rows (S1 to S4, described in the script). Written while the run was going on, before any table of Part D was gathered and before any row of it "
                   "was read. Outside the design freeze: no bar, no prediction, nothing is selected by them. 0.00 CU.",
           "script_sha256": sha(Path(__file__)), "freeze_sha256": sha(HERE / "n17_partd_freeze.json"), "derive_sha256": sha(HERE / "n17_partd_derive.py"), "select_script_sha256": sha(HERE / "n17_partd_select.py"),
           "tables_or_readings_of_part_d_present_when_written": present, "unit_files_on_disk_when_written": len(list((HERE / "_partd_units").glob("*.json"))),
           "unit_files_read_by_me_when_written": 0, "written_utc": utc()}
    PLAN.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(doc, indent=1))


def part_run() -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    an = json.loads((HERE / "n17_partd_analysis.json").read_text(encoding="utf-8"))
    halves = {"H1": SEL.load("H1"), "H2": SEL.load("H2")}
    body = tabulate(halves, sel["operating_points"], sel["primaries"])
    doc = {"what": "Note 017, step 3: four further tabulations of the Part D rows (S1 to S4), with the cut-points of the first half as `n17_partd_selected.json` holds them. Outside the design freeze: no bar, no prediction, "
                   "nothing is selected by them. Builds no world. 0.00 CU.",
           "plan_sha256": sha(PLAN), "plan_written_utc": plan["written_utc"], "script_sha256": sha(Path(__file__)), "script_is_the_one_the_plan_names": plan["script_sha256"] == sha(Path(__file__)),
           "selected_sha256": sha(HERE / "n17_partd_selected.json"), "analysis_sha256": sha(HERE / "n17_partd_analysis.json"), "analysis_written_utc": an["written_utc"], "rows": {h: len(r) for h, r in halves.items()},
           "the_rows_the_reference_could_sign": "scene-directions where every gate of the reference before the null passed and the gate of one voxel is met, in a call of the arm with two surrogates",
           **body, "written_utc": utc()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT.name, "| operating points", len(body["operating_points"]), "| script as planned:", doc["script_is_the_one_the_plan_names"])


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "plan":
        part_plan()
    elif part == "run":
        part_run()
    else:
        raise SystemExit("usage: n17_partd_posthoc.py plan | run")
