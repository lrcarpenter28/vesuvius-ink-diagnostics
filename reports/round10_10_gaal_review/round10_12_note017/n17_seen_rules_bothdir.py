"""Note 017, for the Part H proposal: the committed stop rules read with a BOTH-DIRECTIONS form of each layer (seen worlds).

Reads the COMMITTED row tables of Notes 013 and 015 (all 64 parents of 1069700|10697005, seen worlds) with their schema
files, puts the two directions of every volume and proposal side by side, and writes for each layer a verdict of a
"both-directions form": the verdict of the layer when the other direction of the same volume and proposal gives the same
decision (SUPPORT with SUPPORT, CONTRADICT with CONTRADICT), and ABSTAIN otherwise.  Then it calls the committed scorer
(`score_v2_schedule_stop_rules` of `src/vesuvius_lab/round10_11_v2_builder.py`, unchanged) once with the committed columns,
which has to reproduce the pooled reading of Note 015, and once with each both-directions form as the candidate.

Builds no world, draws nothing, evaluates nothing.  POST HOC, descriptive, and on seen worlds: written after the first half
of Part D had been seen and while its second half was running.  It has no bar and selects nothing.  By Decision 40 a replay
of these parents can be a regression check and no more.  What it gives is what such a rule would have cost against the
yield rules of the rehearsal, measured with the full arm, which the two-surrogate statistics of Part D cannot give.

The reference column of the scorer (for the retention clause of S2c) and the columns of the shadow stay the committed ones.

    python -B -W error::RuntimeWarning n17_seen_rules_bothdir.py
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
OUT = HERE / "n17_seen_rules_bothdir.json"
N13, N15 = REVIEW / "round10_11_note013", REVIEW / "round10_11_note015"
TABLES = [(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")] + [(N15 / f"n15_stage3b_rows_B{i}.csv", N15 / "n15_stage3b_rows_schema.json") for i in (1, 2, 3)]
LAYERS = ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio")
DIRECTIONS = ("A_to_B", "B_to_A")
DECISIONS = ("SUPPORT", "CONTRADICT")
BUILDER_SHA256_OF_NOTE_016 = "3a1477f8dd16b420b5b4307af5786c3fcfabc6de6bb61076514ea71292ee0d79"


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_table(path: Path, schema_path: Path) -> list[dict[str, Any]]:
    """The reading of `n13_stage3a.read_table`: every column in the type its schema file names; an empty field is None."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))["columns"]
    conv = {"bool": lambda s: {"True": True, "False": False}[s], "int": int, "float": float, "str": str, "json": json.loads}
    out = []
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append({c: (None if r[c] == "" else conv[schema[c]](r[c])) for c in schema})
    return out


def short(s: dict[str, Any]) -> dict[str, Any]:
    """The parts of the scorer's answer this note reads."""
    s1, s2, s2c = s["S1_safety"], s["S2_yield"], s["S2c_cell_15"]
    return {"S1": {"false_decision_rows": s1["false_decision_rows"], "parents_with_false_decision": s1["parents_with_false_decision"], "false_parent_ids": s1["false_parent_ids"], "status": s1["status"]},
            "S2": {"by_pitch": s2["by_pitch"], "primary_status": s2["primary_status"], "correlated_subfloor_status": s2["correlated_subfloor_status"], "status": s2["status"],
                   "primary_floor": s2["primary_floor"], "correlated_subfloor": s2["correlated_subfloor"]},
            "S2b": {"status": s["S2b_realisation"]["status"]},
            "S2c": {"by_pitch_support": s2c["by_pitch_support"], "pooled_support": s2c["pooled_support"], "retention_vs_nx_exp1010": s2c["retention_vs_nx_exp1010"],
                    "clause_absolute_met": s2c["clause_absolute_met"], "clause_retention_met": s2c["clause_retention_met"], "status": s2c["status"]},
            "by_cell_and_pitch": s["by_cell_and_pitch"], "white_noise_by_pitch": s["white_noise_by_pitch"], "cell19_mild_tilt_diagnostic_curve": s["cell19_mild_tilt_diagnostic_curve"],
            "all_stop_rules_met": s["all_stop_rules_met"]}


def main() -> None:
    from vesuvius_lab import round10_11_v2_builder as v2b

    builder = Path(v2b.__file__)
    rows: list[dict[str, Any]] = []
    for p, sch in TABLES:
        rows.extend(read_table(p, sch))
    grouped: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        key = (r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["volume_sha256_16"], r["subcase_label"])
        assert r["direction"] in DIRECTIONS and r["direction"] not in grouped[key], "a volume and proposal with a direction twice"
        grouped[key][r["direction"]] = r
    assert all(len(v) == 2 for v in grouped.values()), "a volume and proposal without both directions"
    changed = {lay: 0 for lay in LAYERS}
    for v in grouped.values():
        a, b = v["A_to_B"], v["B_to_A"]
        for lay in LAYERS:
            va, vb = a[f"{lay}_verdict"], b[f"{lay}_verdict"]
            same = va == vb and va in DECISIONS
            for r, x in ((a, va), (b, vb)):
                r[f"{lay}_bothdir_verdict"] = x if same else "ABSTAIN"
                changed[lay] += int(x in DECISIONS and not same)
    committed = v2b.score_v2_schedule_stop_rules(rows)
    forms = {"x13c_as_committed": short(committed)}
    for lay, label in (("x13c", "x13c_asked_of_both_directions"), ("x13c_oneratio", "the_one_ratio_shadow_asked_of_both_directions"), ("x11g", "x11g_asked_of_both_directions_and_no_lag_test"),
                       ("exp1010_psdfb", "the_reference_asked_of_both_directions_and_no_guard")):
        forms[label] = short(v2b.score_v2_schedule_stop_rules(rows, candidate_col=f"{lay}_bothdir_verdict"))
    c = forms["x13c_as_committed"]
    out = {"what": "Note 017, for the Part H proposal: the committed stop rules of the rehearsal (the scorer of the builder in src/, unchanged) read on the committed rows of Stage 3 (Notes 013 and 015; 1069700|10697005, all 64 "
                   "parents; seen worlds), once with the committed columns and once with a both-directions form of a layer as the candidate. A tabulation: no world is built and nothing is drawn. POST HOC, descriptive, seen "
                   "worlds: no bar, nothing is selected by it, and by Decision 40 it can be a regression check and no more. 0.00 CU.",
           "when": "written after the first half of Part D had been seen, while its second half was running",
           "both_directions_form": "the verdict of the layer when the other direction of the same volume and proposal gives the same decision (SUPPORT with SUPPORT, CONTRADICT with CONTRADICT), and ABSTAIN otherwise; "
                                   "the reference column of the scorer and the columns of the shadow stay the committed ones",
           "tables_read": {p.name: sha_file(p) for p, _ in TABLES}, "schema_files_read": sorted({s.name: sha_file(s) for _, s in TABLES}.items()),
           "scorer": "vesuvius_lab.round10_11_v2_builder.score_v2_schedule_stop_rules", "builder_sha256": sha_file(builder), "builder_is_the_one_of_note_016": bool(sha_file(builder) == BUILDER_SHA256_OF_NOTE_016),
           "rows": len(rows), "parents_in_the_rows": len({r["parent_idx"] for r in rows}), "pairs_of_directions": len(grouped),
           "decisions_turned_into_ABSTAIN_by_the_form_[by layer]": changed,
           "the_committed_reading_is_reproduced": {"S1_false_rows_and_parents": [c["S1"]["false_decision_rows"], c["S1"]["parents_with_false_decision"]],
                                                   "S2_support_by_pitch": {k: v["cells0and2_support"] for k, v in c["S2"]["by_pitch"].items()},
                                                   "as_note_015_reports_it": bool(c["S1"]["false_decision_rows"] == 3 and c["S1"]["false_parent_ids"] == [43]
                                                                                  and c["S2"]["by_pitch"]["8.64"]["cells0and2_support"][:2] == [331, 757] and c["S2"]["by_pitch"]["9.362"]["cells0and2_support"][:2] == [243, 762]
                                                                                  and c["S2"]["by_pitch"]["8.64"]["cell3_veto"][:2] == [178, 378] and c["S2"]["by_pitch"]["9.362"]["cell3_veto"][:2] == [135, 378])},
           "forms": forms, "script_sha256": sha_file(Path(__file__)), "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("rows", len(rows), "| pairs", len(grouped), "| builder of Note 016:", out["builder_is_the_one_of_note_016"], "| committed reading reproduced:", out["the_committed_reading_is_reproduced"]["as_note_015_reports_it"])
    for label, f in forms.items():
        s2 = f["S2"]["by_pitch"]
        print(f"{label:52s} S1 {f['S1']['false_decision_rows']} rows in {f['S1']['parents_with_false_decision']} parents | S2 "
              + " ; ".join(f"{k}: {v['cells0and2_support'][2]} / {v['cell3_veto'][2]} (corr {v['correlated_cells0and2_support'][2]} / {v['correlated_cell3_veto'][2]})" for k, v in s2.items())
              + f" | {f['S2']['primary_status']}, sub-floor {f['S2']['correlated_subfloor_status']} | S2c {f['S2c']['pooled_support'][2]} {f['S2c']['status']} | all {f['all_stop_rules_met']}")


if __name__ == "__main__":
    main()
