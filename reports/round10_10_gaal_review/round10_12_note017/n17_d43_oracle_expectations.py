"""Note 017, step 2, an addition: what I expect of the layers of the arm under the covariance of the LAW OF THE NOISE, before they are run.

The audit of Decision 43 ran every layer under the counterfactual covariance (the noise model the code assumes, propagated exactly)
and kept, for every main call, the Stage 6 statistics under the law the noise was really drawn from as well.  It did not run the
layers under that law.  This file fixes what I expect of such a run, from what the audit's tables already hold.  It builds no world
and evaluates nothing.  The run itself is `n17_d43_audit.py run --mode oracle`, a mode of the audit script as it stands; it replays
the same 98 seen units of 1069700|10697005 and draws nothing.  0.00 CU.

    python -B -W error::RuntimeWarning n17_d43_oracle_expectations.py
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OUT = HERE / "n17_d43_oracle_expectations.json"
COMBOS = (("chart_samples_on_voxel_centres", "A_to_B"), ("chart_samples_on_voxel_centres", "B_to_A"), ("chart_samples_half_way_between_voxels", "A_to_B"), ("chart_samples_half_way_between_voxels", "B_to_A"))
SAMPLE_PARENTS = (0, 5, 10, 15, 19, 22, 25, 28, 35, 38, 41, 44, 48, 53, 58, 63)
SAMPLE_CELLS = (2, 3, 10, 14, 16, 19)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    if OUT.exists():
        raise SystemExit("the expectations exist; they are written once")
    present = [n for n in ("n17_d43_oracle_rows.csv", "n17_d43_oracle_stage6.csv", "n17_d43_oracle_run_ledger.json") if (HERE / n).exists()]
    units = sorted(p.name for p in (HERE / "_d43_units").glob("oracle_*.json")) if (HERE / "_d43_units").exists() else []
    if present or units:
        raise SystemExit(f"a result of the run exists already: {present} {units[:3]}")
    an = json.loads((HERE / "n17_d43_analysis.json").read_text(encoding="utf-8"))
    s6, rows = read("n17_d43_stage6.csv"), read("n17_d43_rows.csv")
    key = lambda r: (r["parent_idx"], r["family"], r["cell"], r["pitch_um"], r["obs_index_in_slot"], r["direction"])  # noqa: E731
    by = {key(r): r for r in rows}
    # the sample is the slots of the six cells on the 16 parents; the two regression slots of Decision 40 are on parents 4 and 43
    sample = [s for s in s6 if int(s["parent_idx"]) in SAMPLE_PARENTS and int(s["cell"]) in SAMPLE_CELLS]
    assert len(sample) == 8256, len(sample)
    c14 = [s for s in sample if s["cell"] == "14"]
    assert len(c14) == 4608
    cb = lambda s: COMBOS.index((s["lattice_position"], s["direction"]))  # noqa: E731

    def four(pred: Any) -> list[int]:
        v = [0, 0, 0, 0]
        for s in sample:
            if pred(s):
                v[cb(s)] += 1
        return v

    ref = lambda s: by[key(s)]["exp1010_psdfb_verdict"]  # noqa: E731
    other = lambda s: s["cell"] in ("2", "3", "10", "16", "19")  # noqa: E731
    implied = {
        "reference_signed_under_the_counterfactual": four(lambda s: ref(s) in ("SUPPORT", "CONTRADICT")),
        "of_them_passing_stage_6_under_the_law_of_the_noise": four(lambda s: ref(s) in ("SUPPORT", "CONTRADICT") and s["exit_oracle"] == "PASS"),
        "main_calls_passing_stage_6_under_the_law_of_the_noise_and_not_under_the_counterfactual": four(lambda s: s["exit_oracle"] == "PASS" and s["exit_smoothed"] != "PASS"),
        "x11g_false_SUPPORT_on_cell_14_under_the_counterfactual": four(lambda s: s["cell"] == "14" and by[key(s)]["x11g_verdict"] == "SUPPORT"),
        "of_those_x11g_rows_passing_stage_6_under_the_law_of_the_noise": four(lambda s: s["cell"] == "14" and by[key(s)]["x11g_verdict"] == "SUPPORT" and s["exit_oracle"] == "PASS"),
        "x13c_SUPPORT_of_CORRECT_in_the_other_cells_under_the_counterfactual": four(lambda s: other(s) and by[key(s)]["x13c_verdict"] == "SUPPORT" and s["realized_truth_class"] == "CORRECT"),
        "of_those_x13c_rows_passing_stage_6_under_the_law_of_the_noise": four(lambda s: other(s) and by[key(s)]["x13c_verdict"] == "SUPPORT" and s["realized_truth_class"] == "CORRECT" and s["exit_oracle"] == "PASS"),
        "CORRECT_rows_of_the_other_cells_passing_stage_6_[counterfactual, law of the noise]": [four(lambda s: other(s) and s["realized_truth_class"] == "CORRECT" and s["exit_smoothed"] == "PASS"),
                                                                                              four(lambda s: other(s) and s["realized_truth_class"] == "CORRECT" and s["exit_oracle"] == "PASS")],
    }
    exits = {m: {e: [sum(1 for s in sample if (s["lattice_position"], s["direction"]) == cb and s[f"exit_{m}"] == e) for cb in COMBOS] for e in sorted({s[f"exit_{m}"] for s in sample})} for m in ("code", "smoothed", "oracle")}
    knew_c14: dict[str, Any] = {}
    for nm in ("white", "correlated_gaussian_sigma_0p6_vx"):
        sub = [s for s in c14 if s["noise_model"] == nm]
        signed = [s for s in sub if by[key(s)]["exp1010_psdfb_verdict"] == "SUPPORT"]
        knew_c14[nm] = {"main_calls": len(sub), "exit_under_the_counterfactual": dict(Counter(s["exit_smoothed"] for s in sub)), "exit_under_the_law_of_the_noise": dict(Counter(s["exit_oracle"] for s in sub)),
                        "false_SUPPORTs_of_the_reference_under_the_counterfactual_by_combination": [sum(1 for s in signed if cb(s) == i) for i in range(4)],
                        "of_them_passing_stage_6_under_the_law_of_the_noise": [sum(1 for s in signed if cb(s) == i and s["exit_oracle"] == "PASS") for i in range(4)],
                        "calls_passing_under_the_law_of_the_noise_and_not_under_the_counterfactual": [sum(1 for s in sub if cb(s) == i and s["exit_oracle"] == "PASS" and s["exit_smoothed"] != "PASS") for i in range(4)]}
    doc = {
        "what": "Note 017, step 2, an addition to the audit of Decision 43: expectations Y1 to Y6 for a run of every layer of the arm on the audit's sample with the covariance of the law of the noise put in "
                "(`n17_d43_audit.py run --mode oracle`; seen worlds of 1069700|10697005 only, nothing drawn). Written before that run. 0.00 CU.",
        "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "why_this_run": "The counterfactual of the audit is itself miscalibrated (expectation X6, part a): too wide at the lattice half way under white noise and too narrow under correlated noise. The layers under a covariance "
                        "that is right show what load a calibrated profile gate puts on the guards, which is the stress arm I propose for Part H. No evaluator has this covariance on real data; it is a yardstick.",
        "what_i_knew_when_writing": {
            "the audit of this note": "its run under the counterfactual and its reading (`n17_d43_analysis.json`), with the Stage 6 statistics of every main call under all three covariances",
            "stage_6_exits_of_the_main_calls_of_the_sample_by_combination": exits,
            "what_those_exits_imply_if_only_stage_6_uses_the_covariance_[by combination]": implied,
            "cell_14_of_the_sample": knew_c14,
            "reference_signed_under_the_counterfactual_by_combination": an["all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields"]["exp1010_psdfb"]["signed"],
            "reference_false_support_on_cell_14_[as committed, counterfactual]": [an["X7"]["total_now"], an["X7"]["total_changed"]],
            "x13c_support_of_correct_in_cells_2_3_10_16_19_[as committed, counterfactual]": [an["X8"]["x13c_support_of_correct_now"], an["X8"]["x13c_support_of_correct_changed"]],
            "nothing_of": "the run under the law of the noise; any row of Part D (its run was going on and no table of it had been gathered)",
        },
        "assumption_the_run_tests": "that the covariance enters the reference only at Stage 6, so that a main call which passes Stage 6 under two covariances ends the same way under both",
        "expectations": [
            {"id": "Y1", "about": "the reference by combination",
             "expectation": "On the 8,256 rows of the sample the reference signs 520 to 630 rows in each of the four combinations of lattice position and direction. The two directions agree within 5 % at each lattice position. "
                            "The largest over the smallest is between 1.05 and 1.20 (2.200 as committed, 1.047 under the counterfactual), with more rows signed on voxel centres than half way: the counterfactual is too wide at "
                            "half way under white noise and lets through 45 to 48 signed rows there which a calibrated gate stops.",
             "would_count_against": "a combination outside 520 to 630, directions more than 5 % apart at a lattice position, a ratio outside 1.05 to 1.20, or more rows signed half way than on centres", "confidence": "medium"},
            {"id": "Y2", "about": "cell 14, the reference",
             "expectation": "The reference's false SUPPORTs on cell 14 of the sample (4,608 rows) number 275 to 310 (165 as committed, 296 under the counterfactual): 195 to 215 under white noise and 80 to 98 under correlated noise. "
                            "A calibrated gate puts about the same load on the guards as the counterfactual does. The four combinations stay unequal, by a factor of 1.35 to 1.80, because under correlated noise the lattice half way "
                            "holds far fewer of them (8 and 17 against 33 and 27 under the counterfactual) for a reason that is not in Stage 6.",
             "would_count_against": "a total outside 275 to 310, a noise model outside its interval, or a ratio outside 1.35 to 1.80", "confidence": "medium"},
            {"id": "Y3", "about": "cell 14, the guarded layers",
             "expectation": "`x13c` signs no false SUPPORT on cell 14 of the sample (at most one row), and neither does the one-ratio shadow. `x11g` signs 78 to 95 (41 as committed, 91 under the counterfactual).",
             "would_count_against": "two or more false SUPPORTs of `x13c` or of the shadow on cell 14 of the sample, or `x11g` outside 78 to 95", "confidence": "medium"},
            {"id": "Y4", "about": "the other cells (2, 3, 10, 16, 19)",
             "expectation": "`x13c` signs 540 to 585 CORRECT proposals (402 as committed, 555 under the counterfactual), and no layer makes more than two false decisions in these cells.",
             "would_count_against": "a count outside 540 to 585, or three or more false decisions of one layer", "confidence": "medium"},
            {"id": "Y5", "about": "the two regression slots of Decision 40",
             "expectation": "`x13c` signs false SUPPORTs on the same three rows of parent 43 (observations 29, 40 and 41, `B_to_A`) and on no other row of the two slots; the rows of parent 4 stay refused.",
             "would_count_against": "another set of rows", "confidence": "medium to high"},
            {"id": "Y6", "about": "my copy of the Stage 6 arithmetic under another covariance",
             "expectation": "The rows of the sample that the reference ends with the even-profile reason number within two of 102, 85, 111 and 84 in the four combinations, which is what my copy of Stage 6 computed for the main calls "
                            "under the law of the noise; with the odd-profile reason within two of 14, 14, 8 and 12, and with the reason of common texture only within two of 36, 38, 30 and 30.",
             "would_count_against": "a combination off by more than two", "confidence": "high"},
        ],
        "inputs": {n: sha(HERE / n) for n in ("n17_d43_analysis.json", "n17_d43_stage6.csv", "n17_d43_rows.csv", "n17_d43_audit.py", "n17_d43_validate.json", "n17_d43_expectations.json")},
        "script_sha256": sha(Path(__file__)),
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(doc["what_i_knew_when_writing"], indent=1)[:3500])
    print("written", doc["written_utc"])



if __name__ == "__main__":
    main()
