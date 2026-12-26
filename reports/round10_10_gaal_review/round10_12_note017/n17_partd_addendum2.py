"""Note 017, step 3: a second addendum to Part D, fixed BETWEEN its two halves: which form of "both directions"?

NOT part of the design freeze, and weaker than it, like the first addendum (`n17_partd_addendum.py`).  What I had seen when the
part `plan` wrote its file: everything the first addendum's plan names; the first-half table of that addendum; and the committed
stop rules of the rehearsal read on the committed rows of Stage 3 with a both-directions form of each layer
(`n17_seen_rules_bothdir.py`, seen worlds).  There a rule "a decision stands only when both directions give it" takes the three
false SUPPORTs of `x13c` away and misses the yield floor at 9.362 um, because it needs the reference to sign twice.  No row of
the second half of Part D had been gathered or read; its unit files were being written by the run and I had opened none.

A guard statistic can be asked of both directions without asking the reference to sign twice.  This addendum puts three forms
side by side, for every operating point of the selection with the cut-points of the first half:

  one     the direction could be signed by the reference and passes the guard            (how the committed arm is built)
  guard2  the same, and the OTHER direction of the volume passes the guard too           (the guard of both, the reference of one)
  both    both directions could be signed and both pass the guard                        (the decision of both)

"Could be signed" is the definition of the reading of the freeze: every gate of the reference before the null passed and the
gate of one voxel is met, in a call with two surrogates.  With two surrogates the null never rejects, so these are upper
counts of what the full arm would sign, common to the three forms.  Where a candidate's statistic is not formed in a direction
(the arm's ratios, when the arm did not reach its anchor stage there), that direction does not pass the guard.

  C1  for oblique structure alone (by family and by share), unrelated sheets and static shared structure: volumes in which at
      least one direction passes a form, which are the volumes a false SUPPORT could come from
  C2  for real shifts: scene-directions passing a form, over all scene-directions of the population (K2 and K3; K4 at a share
      of 0.50, along and across; K5 at slopes 0.5 and 1.0), which is how a rehearsal counts yield
  C3  five predictions for the second half, written with the first half in view

    python -B -W error::RuntimeWarning n17_partd_addendum2.py plan     (before the second half is gathered)
    python -B -W error::RuntimeWarning n17_partd_addendum2.py run      (after the reading of the freeze exists)

Builds no world and draws nothing.  0.00 CU.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import n17_partd_addendum as A1  # noqa: E402
import n17_partd_derive as D  # noqa: E402
import n17_partd_select as SEL  # noqa: E402
from n17_partd_select import K1, is_mild_tilt, is_on_oblique50, is_plain, passed, sha, utc  # noqa: E402

PLAN = HERE / "n17_partd_addendum2_plan.json"
OUT = HERE / "n17_partd_addendum2.json"
FORMS = ("one", "guard2", "both")
COMMITTED_RULE = "C1_arm_both_ratios_below@fixed"
PC1_KEEP, PC2_KEEP_AT_MOST, PC3_KEEP_AT_MOST, PC4_SHARE, PC5_VOLUMES = 0.93, 0.88, 0.88, 0.5, 2
PREDICTIONS = [
    {"id": "PC1", "statement": "On the second half, under each of the two primary operating points of the freeze, the form `guard2` keeps at least 0.93 of the scene-directions that the form `one` keeps on K2 and K3, "
                               "and at least 0.93 on K5 at slopes 0.5 and 1.0.",
     "basis": "first half: 0.978 and 0.973 on K2 and K3, 0.979 and 0.979 on K5", "confidence": "about four chances in five"},
    {"id": "PC2", "statement": "On the second half, under each of the two primary operating points of the freeze, the form `both` keeps at most 0.88 of the scene-directions that the form `one` keeps on K2 and K3.",
     "basis": "first half: 0.830 and 0.828; and the committed rows of Stage 3, where a decision in both directions keeps 0.72 of the right SUPPORTs of `x13c`", "confidence": "about four chances in five"},
    {"id": "PC3", "statement": "On the second half, under the committed rule (C1 with its fixed cut), the form `guard2` keeps at most 0.88 of the scene-directions that the form `one` keeps on K2 and K3: the arm forms its "
                               "ratios in a direction only where it reached its anchor stage there, so for this rule the guard of both directions is nearly the decision of both.",
     "basis": "first half: 0.798 (and 0.779 for the form `both`)", "confidence": "about four chances in five"},
    {"id": "PC4", "statement": "On the second half, under the committed rule, the oblique-alone volumes in which a direction passes the form `guard2` are at most half of those in which a direction passes the form `one` "
                               "(no volume under the form `one` counts as held).",
     "basis": "first half: 4 of 14", "confidence": "about two chances in three: the counts are small"},
    {"id": "PC5", "statement": "On the second half, under each of the two primary operating points of the freeze, at most 2 of the 3,072 oblique-alone volumes have a direction that passes the form `one`.",
     "basis": "first half: 0 and 0", "confidence": "about three chances in four"},
]


def forms_of(op: Optional[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> dict[str, list[bool]]:
    """For every row, whether its direction passes each form. `op` None is no guard at all: the gates of the reference alone."""
    g = [True if op is None else bool(passed(op, r)) for r in rows]
    s = [A1.gates_ok(r) for r in rows]
    by_vol: dict[Any, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_vol[r["_vol"]].append(i)
    out = {f: [False] * len(rows) for f in FORMS}
    for idx in by_vol.values():
        assert len(idx) == 2, "a volume without exactly two directions"
        for i, j in ((idx[0], idx[1]), (idx[1], idx[0])):
            out["one"][i] = s[i] and g[i]
            out["guard2"][i] = s[i] and g[i] and g[j]
            out["both"][i] = s[i] and g[i] and s[j] and g[j]
    return out


def tally(rows: Sequence[dict[str, Any]], fl: dict[str, list[bool]], f: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    idx = [i for i, r in enumerate(rows) if f(r)]
    vols = {rows[i]["_vol"] for i in idx}
    out: dict[str, Any] = {"n_sd": len(idx), "n_vol": len(vols)}
    for form in FORMS:
        out[f"k_sd_{form}"] = sum(1 for i in idx if fl[form][i])
        out[f"k_vol_{form}"] = len({rows[i]["_vol"] for i in idx if fl[form][i]})
    return out


def populations(rows: Sequence[dict[str, Any]], fl: dict[str, list[bool]]) -> dict[str, Any]:
    out: dict[str, Any] = {"K1_" + fam: tally(rows, fl, lambda r, f=f: r["kind"] == K1 and f(r)) for fam, f in SEL.FAMILIES}
    out["K1_by_share"] = {sh: tally(rows, fl, lambda r, sh=sh: r["kind"] == K1 and A1.share_of(r) == sh) for sh in A1.SHARES}
    out.update({"plain_K2_K3": tally(rows, fl, is_plain), "on_oblique_K4_share_0p50": tally(rows, fl, is_on_oblique50), "mild_tilt_K5_slopes_0p5_1": tally(rows, fl, is_mild_tilt),
                "K0": tally(rows, fl, lambda r: r["kind"] == A1.K0), "K6_by_share": {sh: tally(rows, fl, lambda r, sh=sh: r["kind"] == A1.K6 and A1.share_of(r) == sh) for sh in ("0.35", "0.80")}})
    return out


def table_of(ops: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": op["name"], "candidate": op["candidate"], "level": op["level"], "cut_population": op["cut_population"], "cuts": op["cuts"], "counts": populations(rows, forms_of(op, rows))} for op in ops]


def named(sel: dict[str, Any], plan1: dict[str, Any]) -> dict[str, str]:
    out = {"the committed rule": COMMITTED_RULE}
    for fam, p in sel["primaries"].items():
        out[f"primary of the freeze, {fam}"] = p["primary"]
    for fam, p in plan1["primary_both_directions_operating_points"].items():
        out[f"both-directions primary of the first addendum, {fam}"] = p["primary"]
    return out


def pick(table: Sequence[dict[str, Any]], names: dict[str, str]) -> dict[str, Any]:
    by = {t["name"]: t for t in table}
    return {label: {"name": nm, "counts": by[nm]["counts"]} for label, nm in names.items()}


def kept(c: dict[str, Any], form: str) -> Optional[float]:
    return None if c["k_sd_one"] == 0 else c[f"k_sd_{form}"] / c["k_sd_one"]


def part_plan() -> None:
    if PLAN.exists():
        raise SystemExit("the plan exists; it is written once")
    present = sorted(p.name for p in HERE.glob("n17_partd_rows_H2*.csv")) + [n for n in ("n17_partd_analysis.json", "n17_partd_run_ledger_H2.json", "n17_partd_posthoc.json", "n17_partd_addendum.json") if (HERE / n).exists()]
    if present:
        raise SystemExit(f"a table or a reading of the second half exists already: {present}")
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    plan1 = json.loads(A1.PLAN.read_text(encoding="utf-8"))
    h1 = SEL.load("H1")
    table = table_of(sel["operating_points"], h1)
    names = named(sel, plan1)
    doc = {"what": "Note 017, step 3: the plan of a second addendum to Part D: three forms of asking a guard of the two directions of a volume (described in the script). Written BETWEEN the two halves, after the plan of the first "
                   "addendum and before any row of the second half was gathered. Outside the design freeze and weaker than it. Builds no world. 0.00 CU.",
           "what_i_had_seen": "everything the plan of the first addendum names, the first-half table of that addendum, and the committed stop rules read on the committed rows of Stage 3 with a both-directions form of each layer "
                              "(`n17_seen_rules_bothdir.json`); and a dry test of this script on the rows of the first half; no row of the second half",
           "script_sha256": sha(Path(__file__)), "freeze_sha256": sha(HERE / "n17_partd_freeze.json"), "derive_sha256": sha(HERE / "n17_partd_derive.py"), "select_script_sha256": sha(HERE / "n17_partd_select.py"),
           "selected_sha256": sha(HERE / "n17_partd_selected.json"), "selected_written_utc": sel["written_utc"], "first_addendum_script_sha256": sha(HERE / "n17_partd_addendum.py"),
           "first_addendum_plan_sha256": sha(A1.PLAN), "first_addendum_plan_written_utc": plan1["written_utc"],
           "seen_rules_file_sha256": sha(HERE / "n17_seen_rules_bothdir.json") if (HERE / "n17_seen_rules_bothdir.json").exists() else None,
           "tables_or_readings_of_the_second_half_present_when_written": present,
           "unit_files_of_the_second_half_on_disk_when_written": len(list((HERE / "_partd_units").glob("H2_*.json"))), "unit_files_of_the_second_half_read_by_me_when_written": 0,
           "forms": {"one": "the direction could be signed by the reference and passes the guard", "guard2": "the same, and the other direction of the volume passes the guard too",
                     "both": "both directions could be signed and both pass the guard"},
           "counting": "for populations without a correspondence: volumes in which at least one direction passes the form; for real shifts: scene-directions passing the form over all scene-directions of the population",
           "named_operating_points": names, "the_named_operating_points_on_the_first_half": pick(table, names), "the_gates_of_the_reference_alone_on_the_first_half": populations(h1, forms_of(None, h1)),
           "predictions": PREDICTIONS, "prediction_numbers": {"PC1_kept_at_least": PC1_KEEP, "PC2_kept_at_most": PC2_KEEP_AT_MOST, "PC3_kept_at_most": PC3_KEEP_AT_MOST, "PC4_share_at_most": PC4_SHARE, "PC5_volumes_at_most": PC5_VOLUMES},
           "it_decides_nothing": "No rule of the freeze is read in this counting and nothing is selected by it. The conclusion of Note 017 is the one the freeze prescribes.",
           "first_half": table, "written_utc": utc()}
    PLAN.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: doc[k] for k in ("script_sha256", "first_addendum_plan_written_utc", "tables_or_readings_of_the_second_half_present_when_written", "unit_files_of_the_second_half_on_disk_when_written", "written_utc")}, indent=1))


def part_run() -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    an = json.loads((HERE / "n17_partd_analysis.json").read_text(encoding="utf-8"))
    assert sha(HERE / "n17_partd_selected.json") == plan["selected_sha256"], "the selection is not the one the plan names"
    h1, h2 = SEL.load("H1"), SEL.load("H2")
    t1, t2 = table_of(sel["operating_points"], h1), table_of(sel["operating_points"], h2)
    first_half_reproduced = json.loads(json.dumps(t1)) == plan["first_half"]
    names = plan["named_operating_points"]
    n1, n2 = pick(t1, names), pick(t2, names)
    two = [lab for lab in names if lab.startswith("primary of the freeze")]
    pc1: dict[str, bool] = {}
    pc2: dict[str, bool] = {}
    pc5: dict[str, bool] = {}
    for lab in two:
        c = n2[lab]["counts"]
        for pop in ("plain_K2_K3", "mild_tilt_K5_slopes_0p5_1"):
            k = kept(c[pop], "guard2")
            pc1[f"{lab}: {pop}"] = bool(k is not None and k >= PC1_KEEP)
        k = kept(c["plain_K2_K3"], "both")
        pc2[lab] = bool(k is not None and k <= PC2_KEEP_AT_MOST)
        pc5[lab] = bool(c["K1_all_shares"]["k_vol_one"] <= PC5_VOLUMES)
    c = n2["the committed rule"]["counts"]
    k = kept(c["plain_K2_K3"], "guard2")
    pc3 = {"the committed rule": bool(k is not None and k <= PC3_KEEP_AT_MOST)}
    pc4 = {"the committed rule": bool(c["K1_all_shares"]["k_vol_one"] == 0 or c["K1_all_shares"]["k_vol_guard2"] <= PC4_SHARE * c["K1_all_shares"]["k_vol_one"])}
    preds = [{"id": i, "held": all(parts.values()), "parts": parts} for i, parts in (("PC1", pc1), ("PC2", pc2), ("PC3", pc3), ("PC4", pc4), ("PC5", pc5))]
    doc = {"what": "Note 017, step 3: the second addendum to Part D: three forms of asking a guard of the two directions of a volume, with the cut-points of the first half. Fixed between the two halves; outside the design "
                   "freeze and weaker than it. Builds no world. 0.00 CU.",
           "plan_sha256": sha(PLAN), "plan_written_utc": plan["written_utc"], "script_sha256": sha(Path(__file__)), "script_is_the_one_the_plan_names": plan["script_sha256"] == sha(Path(__file__)),
           "selected_sha256": sha(HERE / "n17_partd_selected.json"), "analysis_sha256": sha(HERE / "n17_partd_analysis.json"), "analysis_written_utc": an["written_utc"], "rows": {"H1": len(h1), "H2": len(h2)},
           "the_first_half_table_of_the_plan_is_reproduced": first_half_reproduced, "forms": plan["forms"], "counting": plan["counting"],
           "named_operating_points": {lab: {"name": nm, "H1": n1[lab]["counts"], "H2": n2[lab]["counts"]} for lab, nm in names.items()},
           "the_gates_of_the_reference_alone": {"H1": populations(h1, forms_of(None, h1)), "H2": populations(h2, forms_of(None, h2))},
           "predictions": preds, "predictions_[id,held]": [[p["id"], p["held"]] for p in preds],
           "operating_points": [{"name": a["name"], "candidate": a["candidate"], "level": a["level"], "cut_population": a["cut_population"], "cuts": a["cuts"], "H1": a["counts"], "H2": b["counts"]} for a, b in zip(t1, t2)],
           "written_utc": utc()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT.name, "| script as planned:", doc["script_is_the_one_the_plan_names"], "| first half reproduced:", first_half_reproduced)
    print(json.dumps({"predictions": doc["predictions_[id,held]"]}, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "plan":
        part_plan()
    elif part == "run":
        part_run()
    else:
        raise SystemExit("usage: n17_partd_addendum2.py plan | run")
