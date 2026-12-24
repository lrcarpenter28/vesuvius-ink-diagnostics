"""Descriptive tabulation of the simplified rehearsal (`dev06`) and its unrelated-sheets replay (`dev06b`),
stand-in beside pinned (`0.00 CU`; reads row files and the two replay records; draws nothing; scores no bar).

The bars R1 and the floors R2 / R3 are scored by the frozen script itself and copied by `pinned_scorecard.py`.
This file holds the other figures quoted in sections 11.2, 11.3 and 14 of `PINNED_RERUN_RESULTS.md`:
decisions and landmark-loss abstentions by pitch and noise estimate, the two near-boundary cells, the tilted
correct cell, and anchor passes on the unrelated-sheets cell counted by parent.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(HERE))
import gaal_probe_common as G  # noqa: E402  (the copy in this directory)

RT = G.assert_governed_runtime()
MODES = ("FROZEN", "N1N2", "NX")
SIGNED = ("SUPPORT", "CONTRADICT")


def read_rows(label: str) -> list[dict[str, str]]:
    with open(DEV / f"dev06_eight_cell_rehearsal_simplified_{label}_rows.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def rehearsal(label: str) -> dict[str, Any]:
    rows = read_rows(label)
    out: dict[str, Any] = {"rows": len(rows), "parents": len({r["parent"] for r in rows})}
    by: dict[str, Any] = {}
    for mode in MODES:
        for pitch in ("8.64", "9.362"):
            q = [r for r in rows if r["mode"] == mode and r["pitch_um"] == pitch]
            by[f"{mode}|{pitch}"] = {
                "rows": len(q),
                "left_at_the_landmark_loss_gate": sum(r["reason"] == "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS" for r in q),
                "exp1010_signed_decisions": sum(r["verdict"] in SIGNED for r in q),
                "repaired_arm_signed_decisions": sum(r["x11_verdict"] in SIGNED for r in q),
                "exp1010_false_decisions": sum(r["false_decision"] == "True" for r in q),
                "repaired_arm_false_decisions": sum(r["x11_false_decision"] == "True" for r in q),
            }
    out["by_estimate_and_pitch"] = by
    out["correct_decisions_removed_by_the_repaired_arm"] = [
        {"parent": int(r["parent"]), "family": r["texture_family"], "cell": int(r["cell"]), "pitch_um": float(r["pitch_um"]),
         "direction": r["direction"], "mode": r["mode"], "exp1010_verdict": r["verdict"], "repaired_arm_reason": r["x11_reason"]}
        for r in rows if r["verdict"] in SIGNED and r["x11_verdict"] not in SIGNED and r["false_decision"] != "True"
    ]
    near: dict[str, Any] = {}
    for mode in MODES:
        q = [r for r in rows if r["mode"] == mode and r["cell"] in ("6", "7")]
        near[mode] = {"rows": len(q), "signed_decisions": sum(r["verdict"] in SIGNED for r in q) + sum(r["x11_verdict"] in SIGNED for r in q),
                      "reasons": dict(Counter(r["reason"] for r in q))}
    out["near_boundary_cells_6_and_7"] = near
    tilted: dict[str, Any] = {}
    for mode in MODES:
        q = [r for r in rows if r["mode"] == mode and r["cell"] == "2"]
        tilted[mode] = {"rows": len(q), "SUPPORT": sum(r["verdict"] == "SUPPORT" for r in q),
                        "ended_at_the_interval_abstention": sum(r["reason"] == "ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE" for r in q)}
    out["tilted_correct_cell_2"] = tilted
    c1 = [r for r in rows if r["cell"] == "1"]
    unrel: dict[str, Any] = {"rows": len(c1), "signed_decisions_exp1010": sum(r["verdict"] in SIGNED for r in c1),
                             "signed_decisions_repaired_arm": sum(r["x11_verdict"] in SIGNED for r in c1)}
    reach = [r for r in c1 if r["anchor_outcome"] not in ("", "None")]
    ins = [r for r in c1 if r["anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"]
    cv = [r for r in c1 if r["cvq_pass"] == "True"]
    unrel["rows_reaching_the_anchor"] = len(reach)
    unrel["in_sample_anchor_consistent"] = {"rows": len(ins), "parents": len({r["parent"] for r in ins}), "of_parents": len({r["parent"] for r in c1}),
                                           "by_estimate": dict(Counter(r["mode"] for r in ins))}
    unrel["heldout_anchor_passed"] = {"rows": len(cv), "parents": len({r["parent"] for r in cv}), "by_estimate": dict(Counter(r["mode"] for r in cv)),
                                     "full_fit_on_the_linear_bound": sum(r["lin_bound_active"] == "True" for r in cv),
                                     "reasons_given_by_exp1010": dict(Counter(r["reason"] for r in cv))}
    out["unrelated_sheets_cell_1"] = unrel
    return out


def replay(label: str) -> dict[str, Any]:
    f = DEV / f"dev06b_replay_unrelated_anchor_{label}.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    hp = [r for r in d["rows"] if r["cvq_pass"] is True]
    return {
        "file_sha256": G.sha256_file(f), "parents_replayed": d["parents_replayed"], "rows_replayed": d["rows_replayed"],
        "rows_equal_to_the_rehearsal_row_file": d["rows_equal_to_the_rehearsal_row_file"],
        "rows_where_the_heldout_anchor_passed": len(hp),
        "of_those": {
            "full_fit_on_the_linear_bound": sum(r["lin_bound_active"] is True for r in hp),
            "with_three_or_four_fold_fits_on_the_bound": sum(r["n_folds_on_linear_bound"] >= 3 for r in hp),
            "in_sample_anchor_did_not_pass": sum(r["in_sample_anchor"]["outcome"] != "CONSISTENT_PHYSICAL_ANCHOR" for r in hp),
            "reasons_given_by_exp1010": dict(Counter(r["reason"] for r in hp)),
            "decisions_by_exp1010": sum(r["verdict"] in SIGNED for r in hp),
            "decisions_by_the_repaired_arm": sum(r["x11_verdict"] in SIGNED for r in hp),
            "heldout_median_displacement_um_range": [min(r["heldout_anchor"]["median_phys_total_shift_um"] for r in hp), max(r["heldout_anchor"]["median_phys_total_shift_um"] for r in hp)] if hp else None,
            "heldout_unexplained_fraction_range": [min(r["heldout_anchor"]["unexpl_frac"] for r in hp), max(r["heldout_anchor"]["unexpl_frac"] for r in hp)] if hp else None,
            "by_family": dict(Counter(r["texture_family"] for r in hp)),
        },
    }


def main() -> None:
    out: dict[str, Any] = {"script": "pinned_rehearsal_tabulation", "runtime": RT,
                           "what": "descriptive; the frozen script scores R1 to R3 itself, and nothing here is a bar",
                           "zero_of_24_parents_upper95": round(G.clopper_pearson_upper(0, 24), 4)}
    for label in ("standin", "pinned"):
        out[label] = {"rehearsal": rehearsal(label), "unrelated_sheets_replay": replay(label)}
    dst = HERE / "pinned_rehearsal_tabulation.json"
    G.write_json(dst, out)
    for label in ("standin", "pinned"):
        r = out[label]["rehearsal"]
        u = r["unrelated_sheets_cell_1"]
        print(label, {k: (v["left_at_the_landmark_loss_gate"], v["exp1010_signed_decisions"], v["repaired_arm_signed_decisions"]) for k, v in r["by_estimate_and_pitch"].items()})
        print("   unrelated cell: in-sample", u["in_sample_anchor_consistent"], "| held-out", u["heldout_anchor_passed"]["rows"], "rows in", u["heldout_anchor_passed"]["parents"], "parents")
        print("   replay:", {k: v for k, v in out[label]["unrelated_sheets_replay"]["of_those"].items() if k != "reasons_given_by_exp1010"})
    print("zero of 24 upper95:", out["zero_of_24_parents_upper95"])
    print(dst.name, "sha256", G.sha256_file(dst))


if __name__ == "__main__":
    main()
