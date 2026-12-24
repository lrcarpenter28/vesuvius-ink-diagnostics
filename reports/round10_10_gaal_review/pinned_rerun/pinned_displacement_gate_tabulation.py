"""What a minimum-displacement gate would remove, on the pinned rows already on disk (`0.00 CU`; reads files only).

Weaver's reply to Note 006 (Decision 2) proposes to hold the contact case with a scope statement AND a gate on the
fitted total physical displacement between the two sheets, with a lower bound of about 1.0 to 1.25 voxel pitches.
This script reads, for every pinned battery that records the fitted displacement of the physical anchor
(`anchor_median_total_shift_um`), the decisions of `exp1010` and, where the rows carry it, of `exp1011_shadow`,
and counts how many correct and how many false decisions have a fitted displacement below 1.0 and below 1.25
voxel pitches.  It draws nothing and chooses no threshold: the two values are the ones named in the reply.

Descriptive, written after all of these rows had been seen.  The gate itself is not implemented anywhere; the
count is of decisions whose recorded in-sample fitted displacement falls below the value.

    python -B -W error::RuntimeWarning pinned_displacement_gate_tabulation.py
"""

from __future__ import annotations

import csv
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G
GATES_VX = (1.0, 1.25)
DEC = ("SUPPORT", "CONTRADICT")
FIRST_ROUND = {  # battery -> rows file written by the pinned rerun (first-round row format, one row per arm)
    "T_true_shifts": "probe01_blockT_rows.csv", "R_unrelated_and_static_common": "probe01_blockR_rows.csv", "S_sheared_common": "probe01_blockS_rows.csv",
    "amplification": "probe06_static_common_amplification_rows.csv", "M_mixtures": "probe03_blockM_rows.csv",
}
PAIRED = {  # battery -> (directory, rows file) in the paired row format (both arms on one row)
    "dev02_anchor_confirmation": (DEV_DIR, "dev02_anchor_confirmation_pinned_rows.csv"), "dev10_oblique_structure": (HERE, "dev10_oblique_structure_pinned_rows.csv"),
    "dev11_unrelated_sheets": (HERE, "dev11_unrelated_sheets_pinned_rows.csv"), "dev13_mixtures": (HERE, "dev13_mixture_pinned_rows.csv"),
}
TRUE_SHIFT = re.compile(r"(?:known_shift_valid|mix_true)(?P<t>[0-9.]+)")


def _f(x: Any) -> Any:
    return None if x in (None, "", "None") else float(x)


def _vx(r: dict[str, str]) -> Any:
    s = _f(r.get("anchor_median_total_shift_um"))
    return None if s is None else s / float(r["pitch_um"])


def _cell(sel: list[dict[str, str]]) -> dict[str, Any]:
    v = sorted(x for x in (_vx(r) for r in sel) if x is not None)
    out: dict[str, Any] = {"decisions": len(sel), "with_a_fitted_displacement": len(v)}
    if v:
        out["fitted_displacement_voxel_pitches_min_median_max"] = [round(v[0], 3), round(st.median(v), 3), round(v[-1], 3)]
    for g in GATES_VX:
        out[f"below_{g:g}vx"] = sum(1 for x in v if x < g)
    return out


def _by_true_shift(sel: list[dict[str, str]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in sel:
        m = TRUE_SHIFT.search(r["material"])
        if m:
            groups[f"{float(m.group('t')):g}um_pitch{r['pitch_um']}"].append(r)
    return {k: {"true_shift_voxel_pitches": round(float(k.split("um")[0]) / float(k.split("pitch")[1]), 3), **_cell(v)} for k, v in sorted(groups.items(), key=lambda kv: (float(kv[0].split("um")[0]), kv[0]))}


def main() -> int:
    rt = G.assert_governed_runtime()
    csv.field_size_limit(2**31 - 1)
    out: dict[str, Any] = {
        "script": "pinned_displacement_gate_tabulation", "runtime": rt, "gates_voxel_pitches": list(GATES_VX),
        "status": "descriptive, written after the rows were seen; the gate is not implemented, the counts are of decisions whose recorded in-sample fitted displacement is below the value",
        "displacement_used": "anchor_median_total_shift_um divided by the voxel pitch (the in-sample physical anchor's median total shift), for both arms",
        "batteries": {}, "inputs": {},
    }
    tot = {"exp1010_correct": [], "exp1010_false": [], "exp1011_shadow_correct": [], "exp1011_shadow_false": []}
    for name, fn in FIRST_ROUND.items():
        p = HERE / fn
        if not p.exists():
            out["batteries"][name] = None
            continue
        with p.open(newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["method"] == "exp1010_m3_physical_anchor_shadow"]
        out["inputs"][fn] = G.sha256_file(p)
        dec = [r for r in rows if r["verdict"] in DEC]
        ok = [r for r in dec if r["false_decision_by_committed_rule"] != "True"]
        bad = [r for r in dec if r["false_decision_by_committed_rule"] == "True"]
        tot["exp1010_correct"] += ok
        tot["exp1010_false"] += bad
        out["batteries"][name] = {"rows": len(rows), "exp1010": {"correct_decisions": _cell(ok), "false_decisions": _cell(bad), "correct_decisions_by_true_shift": _by_true_shift(ok)}}
    for name, (d, fn) in PAIRED.items():
        p = d / fn
        if not p.exists():
            out["batteries"][name] = None
            continue
        with p.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        out["inputs"][fn] = G.sha256_file(p)
        rec: dict[str, Any] = {"rows": len(rows)}
        for arm, vcol, fcol in (("exp1010", "exp1010_verdict", "exp1010_false_decision"), ("exp1011_shadow", "x11_verdict", "x11_false_decision")):
            dec = [r for r in rows if r[vcol] in DEC]
            ok = [r for r in dec if r[fcol] != "True"]
            bad = [r for r in dec if r[fcol] == "True"]
            tot[f"{arm}_correct"] += ok
            tot[f"{arm}_false"] += bad
            rec[arm] = {"correct_decisions": _cell(ok), "false_decisions": _cell(bad), "correct_decisions_by_true_shift": _by_true_shift(ok)}
        out["batteries"][name] = rec
    # Block M replay: the twelve first-round units replayed with both arms.  exp1010's decisions there are the ones
    # already counted from probe03_blockM_rows.csv, so only the shadow arm is added to the pool.
    unit_files = sorted(HERE.glob("pinned_blockM_replay_unit_w*_rows.csv"))
    if unit_files:
        rows = []
        for uf in unit_files:
            with uf.open(newline="", encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
        rec = {"rows": len(rows), "unit_files": len(unit_files)}
        for arm, vcol, fcol in (("exp1010", "exp1010_verdict", "exp1010_false_decision"), ("exp1011_shadow", "x11_verdict", "x11_false_decision")):
            dec = [r for r in rows if r[vcol] in DEC]
            ok = [r for r in dec if r[fcol] != "True"]
            bad = [r for r in dec if r[fcol] == "True"]
            if arm == "exp1011_shadow":
                tot[f"{arm}_correct"] += ok
                tot[f"{arm}_false"] += bad
            rec[arm] = {"correct_decisions": _cell(ok), "false_decisions": _cell(bad), "correct_decisions_by_true_shift": _by_true_shift(ok)}
        out["batteries"]["M_mixtures_replay_both_arms"] = rec
    else:
        out["batteries"]["M_mixtures_replay_both_arms"] = None
    out["all_batteries_pooled"] = {k: _cell(v) for k, v in tot.items()}
    out["note_on_pooling"] = ("exp1010 is pooled over the first-round row files and the paired-format batteries; the shadow arm over the paired-format "
                              "batteries and the Block M replay units (whose exp1010 decisions are already counted from the first-round file)")
    sha = G.write_json(HERE / "pinned_displacement_gate_tabulation.json", out)
    for name, rec in out["batteries"].items():
        if rec is None:
            print(name, "rows file not present")
            continue
        for arm in ("exp1010", "exp1011_shadow"):
            if arm in rec:
                print(f"{name:32s} {arm:15s} correct {rec[arm]['correct_decisions']} | false {rec[arm]['false_decisions']}")
    t = out["batteries"].get("T_true_shifts")
    if t:
        for k, v in t["exp1010"]["correct_decisions_by_true_shift"].items():
            print("   T", k, v)
    print("pooled", out["all_batteries_pooled"])
    print("pinned_displacement_gate_tabulation.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
