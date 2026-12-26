"""Note 017, sections 6.8 and 7: what I looked at after the regression check on seen rows failed its yield expectations.

Post hoc in the plainest sense: designed after both halves of Part D were read and after the regression check
(`n17_seen_guard.py analyse`) had shown that the primaries of the freeze refuse most right decisions on the tilted
sheets and on the folds of the seen rows.  Nothing is drawn: the rows of Part D (1069600|10696123, spent) and the seen
rows of 1069700|10697005 as the regression check rebuilt them.  No cut is fixed here; every cut is one that the first
half of Part D fixed.  By Decisions 40 and 42c nothing may be accepted from the seen rows, and nothing is.

Three things are tabulated.

1. Seen rows, by cell, for the right decisions of `x11g`: which half of the guard C14 refuses them (the intercept
   evidence of the 25-pair stack, or the agreement between the cross-sheet gain and the drift inside a side), and the
   medians of the quantities behind the second half.
2. Seen rows: the committed scorer on three more columns, each a set of decisions of `x11g` that stand:
     L    the committed lag test passes (the row is a decision of `x13c`) and the light intercept guard passes
          (C10 at level 0.99 with the cut of shares 0.50 to 0.80; the regression plan named this column);
     Ea   L, or the primary of the freeze for all shares passes;
     Eb   L, or the primary of the freeze for shares 0.50 to 0.80 passes.
3. Part D, both halves: the same three rules, and their parts, on the oblique-alone rows and on the real shifts.

  python -B -W error::RuntimeWarning n17_followup.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
for _p in (HERE, REVIEW, REVIEW / "round10_11_note013", REVIEW / "round10_11_note015", REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import n17_partd_addendum as A1  # noqa: E402
import n17_partd_addendum2 as A2  # noqa: E402
import n17_partd_derive as D  # noqa: E402
import n17_partd_select as SEL  # noqa: E402
import n17_seen_guard as SG  # noqa: E402
import n17_seen_rules_bothdir as RB  # noqa: E402
from n17_partd_select import passed, sha, utc  # noqa: E402

OUT = HERE / "n17_followup.json"
COMMITTED_RULE = "C1_arm_both_ratios_below@fixed"
G14A = "primary of the freeze, all_shares"
G14B = "primary of the freeze, shares_0p50_to_0p80"
LIGHT = "both-directions primary of the first addendum, shares_0p50_to_0p80"
MEDIANS = (("st_dint", "intercept evidence of the 25-pair stack"), ("drift_excess_um_per_vx", "cross-sheet gain minus drift inside a side, um per voxel"),
           ("pl25_g_um_per_vx", "cross-sheet gain, um per voxel of separation"), ("w_drift_um_per_vx", "drift inside a side, mirrored part, um per voxel"),
           ("w_inconsistency_um_per_vx", "drift inside a side, part common to both sides, um per voxel"), ("pl25_asym_um_per_vx", "cross-sheet gain, difference between the two sides, um per voxel"),
           ("dilution", "share of the cross-sheet gain that the drift inside a side accounts for"), ("pl25_d0_vx", "lag left at zero separation by the 25-pair plane, voxels"))
PARTD_RULES = ("lag", "light", "g14a", "g14b", "L", "Ea", "Eb")
SEEN_RULES = ("L", "Ea", "Eb")
RULE_TEXT = {"lag": "the committed lag test (both ratios of the arm below 0.25)", "light": "the light intercept guard alone (C10 at level 0.99, cut of shares 0.50 to 0.80)",
             "g14a": "the primary of the freeze for all shares (C14 at level 0.999)", "g14b": "the primary of the freeze for shares 0.50 to 0.80 (C14 at level 0.999)",
             "L": "the lag test and the light intercept guard", "Ea": "the lag test and the light intercept guard, or the primary of the freeze for all shares",
             "Eb": "the lag test and the light intercept guard, or the primary of the freeze for shares 0.50 to 0.80"}


def forms_from(g: Sequence[bool], rows: Sequence[dict[str, Any]]) -> dict[str, list[bool]]:
    """As `n17_partd_addendum2.forms_of`, for any rule given row by row."""
    s = [A1.gates_ok(r) for r in rows]
    by_vol: dict[Any, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_vol[r["_vol"]].append(i)
    out = {f: [False] * len(rows) for f in A2.FORMS}
    for idx in by_vol.values():
        assert len(idx) == 2, "a volume without exactly two directions"
        for i, j in ((idx[0], idx[1]), (idx[1], idx[0])):
            out["one"][i] = s[i] and g[i]
            out["guard2"][i] = s[i] and g[i] and g[j]
            out["both"][i] = s[i] and g[i] and s[j] and g[j]
    return out


def part_d(ops: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for half in ("H1", "H2"):
        rows = SEL.load(half)
        base = {k: [bool(passed(ops[k], r)) for r in rows] for k in ("lag", "light", "g14a", "g14b")}
        n = len(rows)
        flags = dict(base)
        flags["L"] = [base["lag"][i] and base["light"][i] for i in range(n)]
        flags["Ea"] = [flags["L"][i] or base["g14a"][i] for i in range(n)]
        flags["Eb"] = [flags["L"][i] or base["g14b"][i] for i in range(n)]
        rec: dict[str, Any] = {"rows": n, "the_gates_of_the_reference_alone": A2.populations(rows, A2.forms_of(None, rows))}
        for k in PARTD_RULES:
            rec[k] = A2.populations(rows, forms_from(flags[k], rows))
            # every oblique-alone volume in which a direction passes the rule, whether or not the reference could sign it
            k1 = [i for i, r in enumerate(rows) if r["kind"] == SEL.K1]
            rec[k]["K1_passing_whatever_the_gates"] = {
                fam: {"k_vol": len({rows[i]["_vol"] for i in k1 if f(rows[i]) and flags[k][i]}), "n_vol": len({rows[i]["_vol"] for i in k1 if f(rows[i])})} for fam, f in SEL.FAMILIES}
            rec[k]["K1_passing_whatever_the_gates"]["share_0p35"] = {"k_vol": len({rows[i]["_vol"] for i in k1 if A1.share_of(rows[i]) == "0.35" and flags[k][i]}),
                                                                      "n_vol": len({rows[i]["_vol"] for i in k1 if A1.share_of(rows[i]) == "0.35"})}
        out[half] = rec
    return out


def seen(ops: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from vesuvius_lab import round10_11_v2_builder as v2b

    rows = SG.committed()
    tasks = SG.tasks_from(rows)
    units = [json.loads((SG.UNITS_DIR / (SG.unit_key(t) + ".json")).read_text(encoding="utf-8")) if (SG.UNITS_DIR / (SG.unit_key(t) + ".json")).exists() else None for t in tasks]
    if any(u is None for u in units):
        raise SystemExit("the unit files of the regression check are not in this folder (they are working files; `n17_seen_guard.py run` rebuilds them)")
    derived: dict[tuple, Optional[dict[str, Any]]] = {}
    sep: dict[tuple, float] = {}
    for u in units:
        for r in u["rows"]:
            d = D.derive(r) if r["station_lags_formed"] else None
            for j in r["observations_in_slot"]:
                k = (r["parent_idx"], r["family"], r["pitch_um"], r["cell"], int(j))
                derived[k] = d
                sep[k] = float(r["sep_00_vx"])
    for r in rows:
        r["_k"] = (r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"])
    cand = dict(D.CANDIDATES)

    def guard(op: dict[str, Any], r: dict[str, Any]) -> bool:
        d = derived.get(r["_k"])
        return bool(d is not None and D.passes_all(d, cand[op["candidate"]], op["cuts"]))

    cells = {int(c["cell"]): c for c in v2b.CELLS_V2}
    stat14 = cand[ops["g14a"]["candidate"]]
    assert [s for s, _ in stat14] == ["st_dint", "drift_excess_um_per_vx"], stat14

    # 1. by cell: which half of the guard refuses the right decisions of x11g
    by_cell: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["x11g_verdict"] in SG.DECISIONS and SG.is_right(r["x11g_verdict"], r["realized_truth_class"]):
            by_cell[int(r["cell"])].append(r)
    table = []
    for cell in sorted(by_cell):
        rs = by_cell[cell]
        ds = [derived.get(r["_k"]) for r in rs]
        rec: dict[str, Any] = {"cell": cell, "stratum": cells[cell]["stratum"], "geometry": cells[cell]["geometry"], "grid_factor": float(cells[cell]["spb"]), "right_decisions_of_x11g": len(rs),
                               "statistics_formed": sum(1 for d in ds if d is not None), "median_separation_at_the_surface_pair_vx": round(float(np.median([sep[r["_k"]] for r in rs])), 3), "halves": {}, "medians": {}}
        for key in ("g14a", "g14b"):
            c1, c2 = ops[key]["cuts"]
            (s1, dir1), (s2, dir2) = stat14
            p1 = [d is not None and D.passes(d.get(s1), dir1, c1) for d in ds]
            p2 = [d is not None and D.passes(d.get(s2), dir2, c2) for d in ds]
            rec["halves"][key] = {"intercept_evidence_passes": int(sum(p1)), "drift_agreement_passes": int(sum(p2)), "both_pass": int(sum(a and b for a, b in zip(p1, p2))), "of": len(rs)}
            assert rec["halves"][key]["both_pass"] == sum(1 for r in rs if guard(ops[key], r))
        for stat, _ in MEDIANS:
            vals = [d[stat] for d in ds if d is not None and d.get(stat) is not None]
            rec["medians"][stat] = None if not vals else round(float(np.median(vals)), 4)
        table.append(rec)

    # 2. the committed scorer on three more columns
    def is_decision(r: dict[str, Any], lay: str) -> bool:
        return r[f"{lay}_verdict"] in SG.DECISIONS

    def keep(rule: str, r: dict[str, Any]) -> bool:
        lane_l = is_decision(r, "x13c") and guard(ops["light"], r)
        if rule == "L":
            return lane_l
        return lane_l or guard(ops["g14a" if rule == "Ea" else "g14b"], r)

    assert all(is_decision(r, "x11g") for r in rows if is_decision(r, "x13c")), "a decision of x13c that is not one of x11g"
    rules: dict[str, Any] = {}
    for rule in SEEN_RULES:
        col = f"fu_{rule}_verdict"
        by: dict[str, dict[str, Any]] = {}
        for r in rows:
            kept = is_decision(r, "x11g") and keep(rule, r)
            r[col] = r["x11g_verdict"] if kept else "ABSTAIN"
            if not is_decision(r, "x11g"):
                continue
            v, t = r["x11g_verdict"], r["realized_truth_class"]
            for key in (str(r["cell"]), "all"):
                c = by.setdefault(key, {"right": 0, "right_kept": 0, "false": 0, "false_kept": 0, "_parents": set()})
                if SG.is_right(v, t):
                    c["right"] += 1
                    c["right_kept"] += int(kept)
                if SG.is_false(v, t):
                    c["false"] += 1
                    if kept:
                        c["false_kept"] += 1
                        c["_parents"].add(r["parent_idx"])
        for c in by.values():
            c["parents_with_a_false_decision_kept"] = sorted(c.pop("_parents"))
        rules[rule] = {"what": RULE_TEXT[rule], "stop_rules": RB.short(v2b.score_v2_schedule_stop_rules(rows, candidate_col=col)),
                       "by_cell": dict(sorted(by.items(), key=lambda kv: (kv[0] == "all", int(kv[0]) if kv[0] != "all" else 0)))}
    return {"rows": len(rows), "slots_rebuilt": len(units), "by_cell_of_the_right_decisions_of_x11g": table, "medians_explained": {k: v for k, v in MEDIANS}, "rules": rules,
            "builder_sha256": sha(REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py")}


def main() -> None:
    plan = json.loads((HERE / "n17_seen_guard_plan.json").read_text(encoding="utf-8"))
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    by_name = {op["name"]: op for op in sel["operating_points"]}
    named = plan["operating_points"]
    ops = {"lag": by_name[COMMITTED_RULE], "light": by_name[named[LIGHT]["name"]], "g14a": by_name[named[G14A]["name"]], "g14b": by_name[named[G14B]["name"]]}
    for key, label in (("light", LIGHT), ("g14a", G14A), ("g14b", G14B)):
        assert list(ops[key]["cuts"]) == list(named[label]["cuts"]), key
    doc = {"what": "Note 017, sections 6.8 and 7: what I looked at after the regression check on seen rows failed its yield expectations. Designed after every reading of this note; weaker than all of them. "
                   "Nothing is drawn and no cut is fixed here: every cut is one the first half of Part D fixed. By Decisions 40 and 42c nothing is accepted from the seen rows. 0.00 CU.",
           "operating_points": {k: {"name": v["name"], "candidate": v["candidate"], "level": v["level"], "cut_population": v["cut_population"], "cuts": v["cuts"]} for k, v in ops.items()},
           "rules": RULE_TEXT,
           "seen_rows_of_1069700_10697005": seen(ops),
           "part_d_1069600_10696123": part_d(ops),
           "inputs_sha256": {n: sha(HERE / n) for n in ("n17_seen_guard_plan.json", "n17_partd_selected.json", "n17_seen_guard.json", "n17_seen_guard_run_ledger.json", "n17_partd_analysis.json")},
           "script_sha256": sha(Path(__file__)), "written_utc": utc()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    s = doc["seen_rows_of_1069700_10697005"]
    for rec in s["by_cell_of_the_right_decisions_of_x11g"]:
        h = rec["halves"]["g14a"]
        print(f"cell {rec['cell']:2d} {rec['geometry']:24s} x{rec['grid_factor']:.2f} sep {rec['median_separation_at_the_surface_pair_vx']:5.2f} | right {rec['right_decisions_of_x11g']:5d} | intercept {h['intercept_evidence_passes']:5d} drift {h['drift_agreement_passes']:5d} both {h['both_pass']:5d}"
              f" | gain {rec['medians']['pl25_g_um_per_vx']} drift {rec['medians']['w_drift_um_per_vx']} common {rec['medians']['w_inconsistency_um_per_vx']} excess {rec['medians']['drift_excess_um_per_vx']}")
    for rule, rec in s["rules"].items():
        a, sr = rec["by_cell"]["all"], rec["stop_rules"]
        print(f"seen {rule:3s} false kept {a['false_kept']} in {a['parents_with_a_false_decision_kept']} | right kept {a['right_kept']}/{a['right']} | {json.dumps(sr)[:420]}")
    for half in ("H1", "H2"):
        for k in PARTD_RULES:
            p = doc["part_d_1069600_10696123"][half][k]
            a, b = p["K1_all_shares"], p["K1_shares_0p50_to_0p80"]
            print(f"{half} {k:5s} K1 signable-and-passing volumes {a['k_vol_one']}/{a['n_vol']} (shares 0.50+: {b['k_vol_one']}/{b['n_vol']}) | plain {p['plain_K2_K3']['k_sd_one']} | on oblique 0.50 {p['on_oblique_K4_share_0p50']['k_sd_one']}"
                  f" | mild tilt {p['mild_tilt_K5_slopes_0p5_1']['k_sd_one']} | K1 passing whatever the gates {p['K1_passing_whatever_the_gates']['all_shares']['k_vol']}")
    print("wrote", OUT.name)


if __name__ == "__main__":
    main()
