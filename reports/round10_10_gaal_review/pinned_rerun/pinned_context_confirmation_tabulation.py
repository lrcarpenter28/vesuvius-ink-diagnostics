"""The context-verifier follow-up and confirmation, stand-in beside pinned, from the row files (`0.00 CU`; descriptive).

`dev04b` (48 parents, exploratory for `V9`) and `dev04c` (48 fresh parents, `V9` pre-registered) were run on the
stand-in textures for Note 006 and again on the pinned verifier.  The frozen summaries hold the pre-registered
endpoints.  This file adds what the written record quotes and the summaries do not hold in one place:

* the false pairs of the committed verifier (`V0`) by group, verdict and static share, with parent counts;
* parents with a false SUPPORT and with a false CONTRADICT, per variant (the bar of Decision 3 is the first);
* what `V9` returned on the static-common pairs and on jumps and bumps;
* the gate arithmetic on switched-centre target tiles: how many pass the decoy rank gate, how many pass it
  together with the search-aware null at 0.002, how many of those became a `V9` decision, and the reason
  when they did not;
* exact tests of stand-in against pinned.  They compare two sets of worlds drawn from the same entropy tuples
  with different texture generators, so they are a guide and not a calibrated test.

Written after the rows it reads.  No bar is scored here, no threshold is chosen, and no random number is drawn.

Output: `pinned_context_confirmation_tabulation.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from scipy import stats

HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "round10_11_dev"
RUNS = {"dev04b": "dev04b_context_followup", "dev04c": "dev04c_context_confirmation"}
LABELS = ("standin", "pinned")
VARIANTS = ("V0", "V3s", "V5", "V6", "V7", "V8", "V9")
DEC = ("SUPPORT", "CONTRADICT")
STATIC_GROUPS = ("An", "Aw", "D")
SWITCHED_NO_COMMON = ("S6n", "S6w")
SEARCH_NULL_LEVEL = 0.002


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rows(stem: str, lab: str) -> Optional[list[dict[str, str]]]:
    p = DEV / f"{stem}_{lab}_rows.csv"
    if not p.exists():
        return None
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _upper(k: int, n: int) -> Optional[float]:
    if n == 0:
        return None
    return 1.0 if k == n else round(float(stats.beta.ppf(0.95, k + 1, n - k)), 5)


def _parent(r: dict[str, str]) -> tuple[str, str]:
    return (r["family"], r["parent"])


def _is_false(r: dict[str, str], v: str) -> bool:
    return r[f"{v}_outcome"] == "false"


def _f(x: str) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def per_variant(rows: list[dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    parents = {_parent(r) for r in rows}
    for v in VARIANTS:
        if f"{v}_verdict" not in rows[0]:
            continue
        fal = [r for r in rows if _is_false(r, v)]
        cor = [r for r in rows if r[f"{v}_outcome"] == "correct"]
        ps = {_parent(r) for r in fal if r[f"{v}_verdict"] == "SUPPORT"}
        pc = {_parent(r) for r in fal if r[f"{v}_verdict"] == "CONTRADICT"}
        out[v] = {
            "parents": len(parents),
            "false_pairs": len(fal),
            "false_SUPPORT_pairs": sum(1 for r in fal if r[f"{v}_verdict"] == "SUPPORT"),
            "false_CONTRADICT_pairs": sum(1 for r in fal if r[f"{v}_verdict"] == "CONTRADICT"),
            "parents_with_any_false_decision": len(ps | pc),
            "parents_with_any_false_SUPPORT": len(ps),
            "parents_with_any_false_CONTRADICT": len(pc),
            "upper95_one_sided_parents_with_any_false_decision": _upper(len(ps | pc), len(parents)),
            "upper95_one_sided_parents_with_any_false_SUPPORT": _upper(len(ps), len(parents)),
            "correct_decisions": len(cor),
            "correct_by_verdict": dict(sorted(Counter(r[f"{v}_verdict"] for r in cor).items())),
            "correct_by_group_and_verdict": {f"{g}|{vd}": n for (g, vd), n in sorted(Counter((r["group"], r[f"{v}_verdict"]) for r in cor).items())},
            "false_by_group_and_verdict": {f"{g}|{vd}": n for (g, vd), n in sorted(Counter((r["group"], r[f"{v}_verdict"]) for r in fal).items())},
            "false_rows_listed": [
                {k: r[k] for k in ("family", "parent", "pitch_um", "group", "regime", f"{v}_verdict", f"{v}_reason", "V9_verdict", "V9_reason",
                                   "target_dy", "target_dx", "target_r", "target_ps", "target_bnd", "target_dp", "target_dz") if k in r}
                for r in fal
            ] if len(fal) <= 20 else f"{len(fal)} rows; see the row file",
        }
    return out


def committed_by_share(rows: list[dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g in STATIC_GROUPS:
        for share in sorted({r["common_var_frac"] for r in rows if r["group"] == g}, key=float):
            q = [r for r in rows if r["group"] == g and r["common_var_frac"] == share]
            fal = [r for r in q if _is_false(r, "V0")]
            out[f"{g}|static_share_{share}"] = {
                "regime": sorted({r["regime"] for r in q})[0], "pairs": len(q),
                "V0_verdict_and_outcome": {f"{a}|{b}": n for (a, b), n in sorted(Counter((r["V0_verdict"], r["V0_outcome"]) for r in q).items())},
                "parents_with_a_false_decision": len({_parent(r) for r in fal}),
                "V9_verdicts": dict(sorted(Counter(r["V9_verdict"] for r in q).items())) if "V9_verdict" in q[0] else None,
            }
    for g in SWITCHED_NO_COMMON:
        q = [r for r in rows if r["group"] == g]
        if not q:
            continue
        fal = [r for r in q if _is_false(r, "V0")]
        out[f"{g}|no_common_field"] = {
            "pairs": len(q),
            "V0_verdict_and_outcome": {f"{a}|{b}": n for (a, b), n in sorted(Counter((r["V0_verdict"], r["V0_outcome"]) for r in q).items())},
            "parents_with_a_false_decision": len({_parent(r) for r in fal}),
            "V9_verdicts": dict(sorted(Counter(r["V9_verdict"] for r in q).items())) if "V9_verdict" in q[0] else None,
        }
    return out


def gate_arithmetic(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Switched-centre target tiles: one per (parent, partner sheet); the narrow and the wide zone share it."""
    # the same definitions as `_gate_counts` in the frozen `dev08_headline_numbers.py`
    tg = [r for r in rows if r["group"] in SWITCHED_NO_COMMON and r["target_valid"] == "True"]
    per_parent = Counter(_parent(r) for r in tg)
    rank = [r for r in tg if r["target_drank"] == "True"]
    both = [r for r in rank if _f(r["target_ps"]) is not None and _f(r["target_ps"]) <= SEARCH_NULL_LEVEL]
    dec = [r for r in both if r["V9_verdict"] in DEC]
    assert all(r in both for r in tg if r["V9_verdict"] in DEC), "a V9 decision on a switched centre that did not pass both gates"
    return {
        "switched_centre_target_tiles_without_common_field": len(tg),
        "targets_per_parent": sorted(set(per_parent.values())),
        "pass_the_decoy_rank_gate": len(rank), "pass_the_decoy_rank_gate_upper95": _upper(len(rank), len(tg)),
        "pass_the_decoy_rank_gate_and_the_search_null_0p002": len(both), "pass_both_upper95": _upper(len(both), len(tg)),
        "of_which_became_a_V9_decision": len(dec),
        "V9_decisions_by_verdict": dict(sorted(Counter(r["V9_verdict"] for r in dec).items())),
        "V9_reason_when_both_gates_passed_and_no_decision": dict(sorted(Counter(r["V9_reason"] for r in both if r["V9_verdict"] not in DEC).items())),
        "parents_holding_a_tile_that_passed_both": len({_parent(r) for r in both}),
        "tiles_that_passed_both_listed": [
            {k: r[k] for k in ("family", "parent", "pitch_um", "group", "regime", "V3s_verdict", "V5_verdict", "V7_verdict", "V8_verdict", "V9_verdict", "V9_reason",
                               "target_dy", "target_dx", "target_r", "target_ps", "target_bnd", "target_dp", "target_dz")}
            for r in both
        ],
    }


def fisher(a: int, n1: int, b: int, n2: int) -> float:
    return round(float(stats.fisher_exact([[a, n1 - a], [b, n2 - b]], alternative="two-sided")[1]), 5)


def main() -> None:
    out: dict[str, Any] = {
        "script": "pinned_context_confirmation_tabulation (descriptive; written after the rows it reads)",
        "inputs": {},
        "by_run_and_label": {},
        "pooled_two_runs": {},
        "standin_against_pinned_exact_tests": {},
        "note": ("The exact tests compare two sets of worlds that share entropy tuples and differ in the texture generator. "
                 "A parent is the independent unit; pair counts within a parent are correlated."),
    }
    keep: dict[tuple[str, str], list[dict[str, str]]] = {}
    for run, stem in RUNS.items():
        for lab in LABELS:
            rows = _rows(stem, lab)
            if rows is None:
                out["by_run_and_label"][f"{run}|{lab}"] = None
                continue
            p = DEV / f"{stem}_{lab}_rows.csv"
            out["inputs"][p.name] = _sha(p)
            keep[(run, lab)] = rows
            out["by_run_and_label"][f"{run}|{lab}"] = {
                "pairs": len(rows), "parents": len({_parent(r) for r in rows}),
                "pairs_by_group_and_truth": {f"{g}|{t}": n for (g, t), n in sorted(Counter((r["group"], r["truth_class"]) for r in rows).items())},
                "per_variant": per_variant(rows),
                "committed_verifier_by_group_and_static_share": committed_by_share(rows),
                "static_common_pairs": {
                    "pairs": sum(1 for r in rows if r["group"] in STATIC_GROUPS),
                    "V0_false": sum(1 for r in rows if r["group"] in STATIC_GROUPS and _is_false(r, "V0")),
                    "V9_verdicts": dict(sorted(Counter(r["V9_verdict"] for r in rows if r["group"] in STATIC_GROUPS).items())),
                },
                "gate_arithmetic_on_switched_centre_targets": gate_arithmetic(rows),
            }
    for lab in LABELS:
        if ("dev04b", lab) not in keep or ("dev04c", lab) not in keep:
            out["pooled_two_runs"][lab] = None
            continue
        b, c = keep[("dev04b", lab)], keep[("dev04c", lab)]
        ga_b, ga_c = gate_arithmetic(b), gate_arithmetic(c)
        tiles = ga_b["switched_centre_target_tiles_without_common_field"] + ga_c["switched_centre_target_tiles_without_common_field"]
        rank = ga_b["pass_the_decoy_rank_gate"] + ga_c["pass_the_decoy_rank_gate"]
        both = ga_b["pass_the_decoy_rank_gate_and_the_search_null_0p002"] + ga_c["pass_the_decoy_rank_gate_and_the_search_null_0p002"]
        dec = ga_b["of_which_became_a_V9_decision"] + ga_c["of_which_became_a_V9_decision"]
        reasons: Counter = Counter()
        for ga in (ga_b, ga_c):
            reasons.update(ga["V9_reason_when_both_gates_passed_and_no_decision"])
        pv: dict[str, Any] = {}
        for v in ("V0", "V3s", "V5", "V8", "V9"):
            pa = {("b",) + _parent(r) for r in b} | {("c",) + _parent(r) for r in c}
            fs = {("b",) + _parent(r) for r in b if _is_false(r, v) and r[f"{v}_verdict"] == "SUPPORT"} | {("c",) + _parent(r) for r in c if _is_false(r, v) and r[f"{v}_verdict"] == "SUPPORT"}
            fc = {("b",) + _parent(r) for r in b if _is_false(r, v) and r[f"{v}_verdict"] == "CONTRADICT"} | {("c",) + _parent(r) for r in c if _is_false(r, v) and r[f"{v}_verdict"] == "CONTRADICT"}
            pv[v] = {
                "parents": len(pa), "parents_with_any_false_decision": len(fs | fc), "parents_with_any_false_SUPPORT": len(fs), "parents_with_any_false_CONTRADICT": len(fc),
                "upper95_one_sided_any_false_decision": _upper(len(fs | fc), len(pa)), "upper95_one_sided_any_false_SUPPORT": _upper(len(fs), len(pa)),
                "false_pairs": sum(1 for r in b + c if _is_false(r, v)),
                "correct_decisions": sum(1 for r in b + c if r[f"{v}_outcome"] == "correct"),
            }
        p_both = both / tiles if tiles else None
        out["pooled_two_runs"][lab] = {
            "label": "DESCRIPTIVE: `dev04b` was exploratory for V9",
            "per_variant": pv,
            "gate_arithmetic": {
                "switched_centre_target_tiles_without_common_field": tiles, "pass_the_decoy_rank_gate": rank, "pass_both": both,
                "pass_both_rate": None if p_both is None else round(p_both, 5), "pass_both_upper95": _upper(both, tiles),
                "of_which_became_a_V9_decision": dec, "V9_decision_rate_per_target_upper95": _upper(dec, tiles),
                "V9_reason_when_both_gates_passed_and_no_decision": dict(sorted(reasons.items())),
                "share_of_parents_expected_to_hold_a_tile_passing_both_at_22_targets": None if p_both is None else round(1.0 - (1.0 - p_both) ** 22, 4),
            },
        }
    if all((r, lab) in keep for r in RUNS for lab in LABELS):
        def nfp(run: str, lab: str, v: str) -> tuple[int, int]:
            rows = keep[(run, lab)]
            return len({_parent(r) for r in rows if _is_false(r, v)}), len({_parent(r) for r in rows})
        t: dict[str, Any] = {}
        for v in ("V3s", "V5", "V8", "V9"):
            ks, ns = nfp("dev04c", "standin", v)
            kp, np_ = nfp("dev04c", "pinned", v)
            t[f"{v}_parents_with_a_false_decision_dev04c"] = {"standin": f"{ks} of {ns}", "pinned": f"{kp} of {np_}", "fisher_exact_two_sided_p": fisher(kp, np_, ks, ns)}
        s, p = out["pooled_two_runs"]["standin"], out["pooled_two_runs"]["pinned"]
        ks, ns = s["per_variant"]["V9"]["parents_with_any_false_decision"], s["per_variant"]["V9"]["parents"]
        kp, np_ = p["per_variant"]["V9"]["parents_with_any_false_decision"], p["per_variant"]["V9"]["parents"]
        t["V9_parents_with_a_false_decision_two_runs"] = {"standin": f"{ks} of {ns}", "pinned": f"{kp} of {np_}", "fisher_exact_two_sided_p": fisher(kp, np_, ks, ns)}
        gs, gp = s["gate_arithmetic"], p["gate_arithmetic"]
        t["switched_centre_targets_passing_both_gates_two_runs"] = {
            "standin": f"{gs['pass_both']} of {gs['switched_centre_target_tiles_without_common_field']}", "pinned": f"{gp['pass_both']} of {gp['switched_centre_target_tiles_without_common_field']}",
            "fisher_exact_two_sided_p": fisher(gp["pass_both"], gp["switched_centre_target_tiles_without_common_field"], gs["pass_both"], gs["switched_centre_target_tiles_without_common_field"]),
        }
        if gs["pass_both"] and gp["pass_both"]:
            t["V9_decisions_among_targets_that_passed_both_gates_two_runs"] = {
                "standin": f"{gs['of_which_became_a_V9_decision']} of {gs['pass_both']}", "pinned": f"{gp['of_which_became_a_V9_decision']} of {gp['pass_both']}",
                "fisher_exact_two_sided_p": fisher(gp["of_which_became_a_V9_decision"], gp["pass_both"], gs["of_which_became_a_V9_decision"], gs["pass_both"]),
            }
        out["standin_against_pinned_exact_tests"] = t
    dst = HERE / "pinned_context_confirmation_tabulation.json"
    dst.write_text(json.dumps(out, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    for lab in LABELS:
        d = out["pooled_two_runs"].get(lab)
        if d:
            print(lab, "two runs: V9", d["per_variant"]["V9"], "| gates", {k: d["gate_arithmetic"][k] for k in ("pass_the_decoy_rank_gate", "pass_both", "of_which_became_a_V9_decision", "V9_reason_when_both_gates_passed_and_no_decision")})
    print(json.dumps(out["standin_against_pinned_exact_tests"], indent=1))
    print(dst.name, "sha256", _sha(dst))


if __name__ == "__main__":
    main()
