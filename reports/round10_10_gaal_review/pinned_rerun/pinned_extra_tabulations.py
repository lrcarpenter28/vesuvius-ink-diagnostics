"""Tabulations that Weaver's reply to Note 006 calls for and that no frozen script computes (`0.00 CU`; counts only).

Everything here is DESCRIPTIVE.  The two rules below were written by Weaver and Landon after they read the stand-in
results, so the stand-in column cannot test them; the pinned column was produced after they were written and on worlds
nobody had seen, which makes it a first look, on designs that were not built for these rules.  No threshold is chosen here.

A. Decision 3 - "zero parents with any false SUPPORT" for the context candidate `V9`, read on `dev04b` and `dev04c`:
   parents with a false SUPPORT, parents with a false CONTRADICT, and what the proposed reclassification (a displaced
   mismatch on a pair without correspondence becomes a veto, not a CONTRADICT claim) would leave as a signed claim.
   Also the price of reading every CONTRADICT as a veto: how many CONTRADICTs on true same-sheet pairs there are.

B. Decision 2 - a minimum total physical displacement gate of about 1.0 to 1.25 voxel pitches:
   B1  where the row files carry the fitted total shift (`dev02`, flat worlds, committed noise estimate): the
       distribution of that shift, in voxel pitches, over correct decisions on true-shift rows and over rows without
       correspondence whose anchor passed; what a gate at 1.0 and at 1.25 pitches would remove from each;
   B2  where they do not (`dev03` cross, `dev03b`, curved builder, repaired estimates): for a proposal at offset zero
       the evaluator's error estimate IS its estimate of the total displacement, so the false SUPPORTs there are
       listed with that estimate in voxel pitches, next to the correct SUPPORTs at the same offset label if any.

Reads `_standin` and `_pinned` row files of round10_11_dev.  Draws nothing, evaluates nothing.

    python -B -W error::RuntimeWarning pinned_extra_tabulations.py
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G
DEC = ("SUPPORT", "CONTRADICT")
GATES_VX = (1.0, 1.25)


def _rows(name: str) -> Optional[list[dict[str, str]]]:
    p = DEV_DIR / name
    if not p.exists():
        return None
    csv.field_size_limit(2**31 - 1)
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _q(v: list[float]) -> Optional[dict[str, Any]]:
    if not v:
        return None
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "min": round(float(a.min()), 3), "q05": round(float(np.quantile(a, 0.05)), 3), "median": round(float(np.median(a)), 3),
            "q95": round(float(np.quantile(a, 0.95)), 3), "max": round(float(a.max()), 3)}


def context_decision3(label: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stem in ("dev04b_context_followup", "dev04c_context_confirmation"):
        rr = _rows(f"{stem}_{label}_rows.csv")
        if rr is None:
            out[stem] = None
            continue
        unit = lambda r: (r["family"], r["parent"])  # noqa: E731
        units = {unit(r) for r in rr}
        res: dict[str, Any] = {"pairs": len(rr), "parents": len(units)}
        for v in ("V0", "V9"):
            if f"{v}_outcome" not in rr[0]:
                continue
            false_rows = [r for r in rr if r[f"{v}_outcome"] == "false"]
            fs = [r for r in false_rows if r[f"{v}_verdict"] == "SUPPORT"]
            fc = [r for r in false_rows if r[f"{v}_verdict"] == "CONTRADICT"]
            correct = [r for r in rr if r[f"{v}_outcome"] == "correct"]
            res[v] = {
                "false_decision_pairs": len(false_rows), "parents_with_any_false_decision": len({unit(r) for r in false_rows}),
                "false_SUPPORT_pairs": len(fs), "parents_with_any_false_SUPPORT": len({unit(r) for r in fs}),
                "decision3_bar_zero_parents_with_a_false_SUPPORT_met": bool(len(fs) == 0),
                "false_CONTRADICT_pairs": len(fc), "parents_with_any_false_CONTRADICT": len({unit(r) for r in fc}),
                "false_CONTRADICT_by_group": dict(Counter(r["group"] for r in fc)), "false_CONTRADICT_by_truth_class": dict(Counter(r["truth_class"] for r in fc)),
                "false_SUPPORT_by_group": dict(Counter(r["group"] for r in fs)),
                "correct_decision_pairs": len(correct), "correct_by_verdict": dict(Counter(r[f"{v}_verdict"] for r in correct)),
                "correct_CONTRADICT_by_group": dict(Counter(r["group"] for r in correct if r[f"{v}_verdict"] == "CONTRADICT")),
            }
        out[stem] = res
    return out


def gate_b1(label: str) -> Optional[dict[str, Any]]:
    rr = _rows(f"dev02_anchor_confirmation_{label}_rows.csv")
    if rr is None:
        return None

    def vx(r: dict[str, str], col: str) -> Optional[float]:
        return None if r.get(col, "") in ("", "None") else float(r[col]) / float(r["pitch_um"])

    ts_ok = [r for r in rr if r["truth_class"] in ("CORRECT", "WRONG") and r["x11_verdict"] in DEC and r["x11_false_decision"] != "True"]
    nc_in = [r for r in rr if r["truth_class"] == "NO_CORRESPONDENCE" and r["anchor_consistent"] == "True"]
    nc_cv = [r for r in nc_in if r["cvq_pass"] == "True"]
    bad10 = [r for r in rr if r["exp1010_false_decision"] == "True"]
    bad11 = [r for r in rr if r["x11_false_decision"] == "True"]
    out: dict[str, Any] = {"rows": len(rr)}
    for name, sel, col in (("correct_decisions_of_the_repaired_arm_on_true_shift_rows", ts_ok, "cvq_median_total_shift_um"),
                           ("no_correspondence_rows_in_sample_anchor_consistent", nc_in, "anchor_median_total_shift_um"),
                           ("no_correspondence_rows_held_out_anchor_consistent", nc_cv, "cvq_median_total_shift_um"),
                           ("false_decisions_of_exp1010", bad10, "anchor_median_total_shift_um"), ("false_decisions_of_the_repaired_arm", bad11, "cvq_median_total_shift_um")):
        v = [x for x in (vx(r, col) for r in sel) if x is not None]
        out[name] = {"rows": len(sel), "fitted_total_shift_in_voxel_pitches": _q(v), **{f"below_gate_{g:g}vx": int(sum(1 for x in v if x < g)) for g in GATES_VX}}
    return out


def gate_b2(label: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stem in ("dev03_lattice_cross", "dev03b_package_confirmation"):
        rr = _rows(f"{stem}_{label}_rows.csv")
        if rr is None:
            out[stem] = None
            continue
        res: dict[str, Any] = {"rows": len(rr)}
        for arm, vcol, fcol in (("exp1010", "verdict", "false_decision"), ("exp1011_shadow", "x11_verdict", "x11_false_decision")):
            bad = [r for r in rr if r[fcol] == "True"]
            zero_sup = [r for r in bad if r["proposal_label"] == "offset_0um" and r[vcol] == "SUPPORT" and r["error_estimate_um"] not in ("", "None")]
            est_vx = [float(r["error_estimate_um"]) / float(r["pitch_um"]) for r in zero_sup]
            res[arm] = {
                "false_decision_rows": len(bad), "units": len({(r["world"], r["family"]) for r in bad}), "by_verdict_and_proposal": dict(Counter(f"{r[vcol]}|{r['proposal_label']}" for r in bad)),
                "false_SUPPORTs_at_offset_zero": {"rows": len(zero_sup), "estimated_total_displacement_in_voxel_pitches": _q(est_vx),
                                                  **{f"below_gate_{g:g}vx": int(sum(1 for x in est_vx if x < g)) for g in GATES_VX},
                                                  "estimated_total_displacement_um": _q([float(r["error_estimate_um"]) for r in zero_sup])},
            }
        ts = [r for r in rr if r["truth_class"] in ("CORRECT", "WRONG") and r["x11_verdict"] in DEC and r["x11_false_decision"] != "True"]
        res["correct_decisions_of_the_repaired_arm_on_true_shift_rows"] = {"rows": len(ts), "true_shift_um_in_this_battery": 18.0,
                                                                         "true_shift_in_voxel_pitches": sorted({round(18.0 / float(r["pitch_um"]), 3) for r in ts})}
        out[stem] = res
    return out


def main() -> int:
    rt = G.assert_governed_runtime()
    body: dict[str, Any] = {"script": "pinned_extra_tabulations", "runtime": rt,
                            "status": "DESCRIPTIVE: the rules read here were written after the stand-in results; the pinned column post-dates the rules but its designs were not built for them; no threshold is chosen"}
    for label in ("standin", "pinned"):
        body[label] = {"A_decision3_context": context_decision3(label), "B1_displacement_gate_flat_worlds_committed_estimate": gate_b1(label), "B2_displacement_gate_curved_builder": gate_b2(label)}
    sha = G.write_json(HERE / "pinned_extra_tabulations.json", body)
    for label in ("standin", "pinned"):
        a = body[label]["A_decision3_context"]
        for stem, v in a.items():
            print(label, stem, None if v is None else {k: (vv if not isinstance(vv, dict) else {kk: vv[kk] for kk in ("parents_with_any_false_decision", "parents_with_any_false_SUPPORT", "parents_with_any_false_CONTRADICT", "correct_by_verdict")}) for k, vv in v.items()})
        b1 = body[label]["B1_displacement_gate_flat_worlds_committed_estimate"]
        print(label, "B1", None if b1 is None else {k: v for k, v in b1.items() if k != "rows"})
        for stem, v in body[label]["B2_displacement_gate_curved_builder"].items():
            print(label, "B2", stem, None if v is None else {k: v[k] for k in ("exp1010", "exp1011_shadow")})
    print("pinned_extra_tabulations.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
