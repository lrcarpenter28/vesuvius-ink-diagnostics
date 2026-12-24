"""Pool the unit replays of the pinned mixture battery (first-round Block M) with the repaired arm (`0.00 CU`).

Reads the `pinned_blockM_replay_unit_w*_rows.csv` files written by `pinned_blockM_replay_unit.py` (one per unit,
same worlds as the pinned rerun, no new entropy) and writes `pinned_blockM_replay_pool.json`.

What it answers: on material where a real shift sits beside a static common field, how many of the correct decisions
of `exp1010` does the repaired arm (`exp1011_shadow`) keep, and what does it do with the false ones? The retention
bar of the anchor confirmation (`dev02`, at least 0.90 kept) was measured on a known shift with NO common field, so
this is a different material and the bar is shown beside the result only for comparison; no bar was set for it.
Descriptive, decided after the first unit replay was seen.

    python -B -W error::RuntimeWarning pinned_blockM_replay_pool.py
"""

from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round10_11_dev"))

import gaal11_common as C  # noqa: E402

G = C.G
DEC = ("SUPPORT", "CONTRADICT")
MAT = re.compile(r"^mix_true(?P<t>[0-9.]+)_staticcommon(?P<f>[0-9.]+)$")


def _f(x: str) -> float | None:
    return None if x in ("", "None") else float(x)


def _q(v: list[Any]) -> Any:
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return {"n": len(v), "min": round(v[0], 4), "median": round(st.median(v), 4), "max": round(v[-1], 4)}


def main() -> int:
    rt = G.assert_governed_runtime()
    csv.field_size_limit(2**31 - 1)
    files = sorted(HERE.glob("pinned_blockM_replay_unit_w*_rows.csv"))
    rows: list[dict[str, str]] = []
    units: list[dict[str, Any]] = []
    for p in files:
        s = json.loads((HERE / p.name.replace("_rows.csv", "_summary.json")).read_text(encoding="utf-8"))
        with p.open(newline="", encoding="utf-8") as fh:
            rr = list(csv.DictReader(fh))
        rows += rr
        ok = [r for r in rr if r["exp1010_verdict"] in DEC and r["exp1010_false_decision"] != "True"]
        kept = [r for r in ok if r["x11_verdict"] in DEC]
        units.append({"world": s["unit"]["world"], "family": s["unit"]["family"], "pitch_um": s["unit"]["pitch_um"], "rows": len(rr), "rows_file": p.name, "rows_file_sha256": G.sha256_file(p),
                      "exp1010_matches_the_rerun": s["exp1010_reproduces_the_rerun"]["mismatches"] == 0 and s["exp1010_reproduces_the_rerun"]["rows_joined"] == len(rr),
                      "exp1010_correct_decisions": len(ok), "kept_by_the_repaired_arm": len(kept), "share_kept": None if not ok else round(len(kept) / len(ok), 4),
                      "exp1010_false_decisions": sum(1 for r in rr if r["exp1010_false_decision"] == "True"), "repaired_arm_false_decisions": sum(1 for r in rr if r["x11_false_decision"] == "True"),
                      "elapsed_s": s["elapsed_s"]})
    ok = [r for r in rows if r["exp1010_verdict"] in DEC and r["exp1010_false_decision"] != "True"]
    kept = [r for r in ok if r["x11_verdict"] in DEC]
    gone = [r for r in ok if r["x11_verdict"] not in DEC]
    bad10 = [r for r in rows if r["exp1010_false_decision"] == "True"]
    bad11 = [r for r in rows if r["x11_false_decision"] == "True"]

    def strat(r: dict[str, str]) -> tuple[str, str]:
        m = MAT.match(r["material"])
        return (m.group("f"), m.group("t"))

    by_share: dict[str, Any] = {}
    for f in sorted({strat(r)[0] for r in rows}, key=float):
        o = [r for r in ok if strat(r)[0] == f]
        k = [r for r in o if r["x11_verdict"] in DEC]
        by_share[f] = {"rows_evaluated": sum(1 for r in rows if strat(r)[0] == f), "exp1010_correct_decisions": len(o), "kept": len(k), "share_kept": None if not o else round(len(k) / len(o), 4),
                       "units_with_a_correct_decision_of_exp1010": len({(r["world"], r["family"]) for r in o}), "units_with_one_kept": len({(r["world"], r["family"]) for r in k}),
                       "removed_by_reason": dict(Counter(r["x11_reason"] for r in o if r["x11_verdict"] not in DEC)),
                       "by_true_shift_um": {t: {"exp1010_correct_decisions": sum(1 for r in o if strat(r)[1] == t), "kept": sum(1 for r in k if strat(r)[1] == t)} for t in sorted({strat(r)[1] for r in o}, key=float)}}
    by_fam: dict[str, Any] = defaultdict(lambda: {"exp1010_correct_decisions": 0, "kept": 0})
    for r in ok:
        key = f"{r['family']}|{r['pitch_um']}"
        by_fam[key]["exp1010_correct_decisions"] += 1
        by_fam[key]["kept"] += int(r["x11_verdict"] in DEC)

    def stats(rr: list[dict[str, str]]) -> dict[str, Any]:
        return {"rows": len(rr), "in_sample_unexplained": _q([_f(r["anchor_unexpl_frac"]) for r in rr]), "held_out_unexplained": _q([_f(r["cvq_unexpl_frac"]) for r in rr]),
                "held_out_odd_corr": _q([_f(r["cvq_odd_corr"]) for r in rr]), "held_out_direct_corr": _q([_f(r["cvq_direct_corr"]) for r in rr]),
                "linear_part_frobenius": _q([_f(r["lin_frob"]) for r in rr]), "fold_vs_full_map_max_um": _q([_f(r["cvq_fold_vs_full_max_um"]) for r in rr])}

    lin = [r for r in rows if r["lin_bound_active"] == "True"]
    body = {
        "script": "pinned_blockM_replay_pool", "runtime": rt, "status": "descriptive replay of existing worlds; no bar was set for this material before the rows were seen",
        "n_units_replayed": len(units), "n_rows": len(rows), "all_units_match_the_rerun_for_exp1010": all(u["exp1010_matches_the_rerun"] for u in units), "units": units,
        "exp1010": {"correct_decisions": len(ok), "false_decision_rows": len(bad10), "units_with_a_false_decision": len({(r["world"], r["family"]) for r in bad10})},
        "exp1011_shadow": {"correct_decisions_kept": len(kept), "share_of_exp1010_correct_decisions_kept": None if not ok else round(len(kept) / len(ok), 4),
                           "false_decision_rows": len(bad11), "units_with_a_false_decision": len({(r["world"], r["family"]) for r in bad11}),
                           "reason_on_the_false_decisions_of_exp1010": dict(Counter(r["x11_reason"] if r["x11_verdict"] not in DEC else "KEPT_" + r["x11_verdict"] for r in bad10)),
                           "correct_decisions_removed_by_reason": dict(Counter(r["x11_reason"] for r in gone)),
                           "units_with_any_correct_decision_of_exp1010": len({(r["world"], r["family"]) for r in ok}), "units_with_any_correct_decision_kept": len({(r["world"], r["family"]) for r in kept}),
                           "per_unit_share_kept": _q([u["share_kept"] for u in units])},
        "retention_bar_of_dev02_for_comparison_only": {"bar": 0.90, "measured_there_on": "a known 18 um shift with no common field", "applies_here": False},
        "by_static_common_share": by_share, "by_family_and_pitch": dict(sorted(by_fam.items())),
        "correct_decisions_kept": stats(kept), "correct_decisions_removed": stats(gone),
        "linear_bound_flag": {"rows_flagged": len(lin), "of_rows": len(rows), "flagged_rows_that_were_correct_decisions_of_exp1010": sum(1 for r in lin if r["exp1010_verdict"] in DEC and r["exp1010_false_decision"] != "True"),
                              "flagged_rows_that_were_false_decisions_of_exp1010": sum(1 for r in lin if r["exp1010_false_decision"] == "True"),
                              "by_static_common_share": dict(sorted(Counter(strat(r)[0] for r in lin).items()))},
    }
    sha = G.write_json(HERE / "pinned_blockM_replay_pool.json", body)
    for k in ("n_units_replayed", "n_rows", "all_units_match_the_rerun_for_exp1010", "exp1010", "exp1011_shadow"):
        print(k, body[k])
    for f, v in by_share.items():
        print("  static common", f, {k: v[k] for k in ("rows_evaluated", "exp1010_correct_decisions", "kept", "share_kept", "removed_by_reason", "by_true_shift_um")})
    print("  kept", body["correct_decisions_kept"])
    print("  removed", body["correct_decisions_removed"])
    print("  linear bound", body["linear_bound_flag"])
    print("pinned_blockM_replay_pool.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
