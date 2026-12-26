"""Note 017, step 3: an addendum to Part D, fixed BETWEEN its two halves: the guard asked of both directions of a volume.

NOT part of the design freeze, and weaker than it: this was written after I had seen the first half.  What I had seen when the
part `plan` wrote its file: the operating points of the first half as `n17_partd_selected.json` and its printout give them;
from the counts of that file (passing scene-directions minus passing volumes), for nine operating points, how many volumes
pass in one direction and how many in both; and, from a dry test of this script on the rows of the first half, the same for
every operating point.  There the oblique-alone volumes that passed a primary operating point of the freeze passed in one
direction only (6 of 6, and 14 of 15), while real shifts passed mostly in both (232 of 250, 240 of 262).  No row of the second
half had been gathered or read; its unit files were being written by the run and I had opened none.

The idea: a real shift is a property of the pair of sheets and has to show whichever chart is the source; a pass in one
direction alone is more likely a chance bump of that direction's resampling.  So a guard may ask its statistic of both
directions and pass a volume only when both pass.

  B1  every operating point of the selection, with the cut-points of the first half: volumes whose two directions both pass,
      for oblique structure alone (by family and by share), for unrelated sheets and static shared structure, and the yields
      counted by volume (both directions passing) on K2 and K3, on K4 at a share of 0.50 (along and across) and on K5 at
      slopes 0.5 and 1.0
  B2  for each family, the primary both-directions operating point: the rule of the freeze with "both directions" in the
      place of "either direction" (safety bound 0.5 % of the family's K1 volumes of H1, largest smallest yield, the same ties),
      fixed on the first half by the part `plan`
  B3  five predictions for the second half, written with the first half in view
  B4  the rules R1 and R2 of the freeze applied to the second half in the same counting (volumes, both directions)
  B5  the same counts with the reference's own gates: volumes in which both directions could be signed by the reference
      (every gate before the null passed and the gate of one voxel met, in a call with two surrogates) and pass the guard

    python -B -W error::RuntimeWarning n17_partd_addendum.py plan     (after the cut-points exist, before the second half is gathered)
    python -B -W error::RuntimeWarning n17_partd_addendum.py run      (after the reading of the freeze exists)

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
import n17_partd_derive as D  # noqa: E402
import n17_partd_select as SEL  # noqa: E402
from n17_partd_select import K1, K2, K3, K4, K5, is_mild_tilt, is_on_oblique50, is_plain, passed, sha, utc  # noqa: E402

PLAN = HERE / "n17_partd_addendum_plan.json"
OUT = HERE / "n17_partd_addendum.json"
K0, K6 = "K0_unrelated", "K6_static_common_alone"
SHARES = ("0.35", "0.50", "0.65", "0.80")
FAMILY_SHARES = {"all_shares": SHARES, "shares_0p50_to_0p80": SHARES[1:]}
PB1_BOUND, PB2_TOLERANCE, PB3_SHARE, PB4_SHARE = 0.01, 0.08, 1.0 / 3.0, 0.85
PREDICTIONS = [
    {"id": "PB1", "statement": "On the second half, for the primary both-directions operating point of each family, the one-sided 95 % upper bound on the share of the family's oblique-alone volumes that pass in both directions is at most 0.01 "
                               "(that is at most 21 of 3,072 volumes, and at most 14 of 2,304).",
     "basis": "first half: 12 of 3,072 and 9 of 2,304, with cut-points chosen on that half", "confidence": "about three chances in four"},
    {"id": "PB2", "statement": "On the second half, each of the three yields of each primary both-directions operating point, counted by volume, lies within 0.08 of its value on the first half.",
     "basis": "the two halves are replicates of one design; volumes of one parent are not independent", "confidence": "about two chances in three"},
    {"id": "PB3", "statement": "On the second half, under each of the two primary operating points of the freeze, at most one third of the oblique-alone volumes that pass in either direction pass in both "
                               "(no volume passing in either direction counts as held).",
     "basis": "first half: 0 of 6 and 1 of 15; over all operating points of the first half the share ran from 0 to about 0.45", "confidence": "about two chances in three: the counts are small"},
    {"id": "PB4", "statement": "On the second half, under each of the two primary operating points of the freeze, at least 0.85 of the K2 and K3 volumes that pass in either direction pass in both.",
     "basis": "first half: 232 of 250 and 240 of 262", "confidence": "about nine chances in ten"},
    {"id": "PB5", "statement": "On the second half the rule R1 of the freeze, counted by volume with both directions passing, is met in neither family.",
     "basis": "first half: no operating point meets it in either family", "confidence": "about five chances in six"},
]


def share_of(r: dict[str, Any]) -> str:
    return f"{float(r['share']):.2f}"


def gates_ok(r: dict[str, Any]) -> bool:
    """Every gate of the reference before the null passed, and the gate of one voxel is met (the definition of `n17_partd_posthoc.py` and of the reading of the freeze)."""
    return bool(r["_d"]["arm_all_gates_before_the_null_passed"] and r["_d"]["arm_gate_at_least_one_voxel"] is True)


def volumes(rows: Sequence[dict[str, Any]], flags: Sequence[bool], f: Callable[[dict[str, Any]], bool], only: Optional[Callable[[dict[str, Any]], bool]] = None) -> dict[str, Any]:
    """The volumes of the rows for which `f` holds: how many there are, how many pass in either direction and how many in both.

    With `only`, a direction counts as passing when it passes the operating point and `only` holds for it; the volumes counted stay the same."""
    v: dict[tuple, list[bool]] = defaultdict(list)
    for r, fl in zip(rows, flags):
        if f(r):
            v[r["_vol"]].append(bool(fl) and (only is None or bool(only(r))))
    assert all(len(x) == 2 for x in v.values()), "a volume without exactly two directions"
    n, either, both = len(v), sum(1 for x in v.values() if any(x)), sum(1 for x in v.values() if all(x))
    return {"n_vol": n, "k_either": either, "k_both": both, "share_both": D.frac(both, n), "upper95_both": None if n == 0 else round(D.one_sided_upper_95(both, n), 5)}


def populations(rows: Sequence[dict[str, Any]], fl: Sequence[bool], only: Optional[Callable[[dict[str, Any]], bool]] = None) -> dict[str, Any]:
    out: dict[str, Any] = {"K1_" + fam: volumes(rows, fl, lambda r, f=f: r["kind"] == K1 and f(r), only) for fam, f in SEL.FAMILIES}
    out["K1_by_share"] = {sh: volumes(rows, fl, lambda r, sh=sh: r["kind"] == K1 and share_of(r) == sh, only) for sh in SHARES}
    out.update({"plain_K2_K3": volumes(rows, fl, is_plain, only), "on_oblique_K4_share_0p50": volumes(rows, fl, is_on_oblique50, only), "mild_tilt_K5_slopes_0p5_1": volumes(rows, fl, is_mild_tilt, only),
                "K0": volumes(rows, fl, lambda r: r["kind"] == K0, only), "K6_by_share": {sh: volumes(rows, fl, lambda r, sh=sh: r["kind"] == K6 and share_of(r) == sh, only) for sh in ("0.35", "0.80")}})
    return out


def summary(op: dict[str, Any], rows: Sequence[dict[str, Any]], detail: bool = False) -> dict[str, Any]:
    fl = [passed(op, r) for r in rows]
    out = populations(rows, fl)
    out["with_the_gates_of_the_reference"] = populations(rows, fl, gates_ok)
    if detail:
        def by(kind: str, key: Callable[[dict[str, Any]], str]) -> dict[str, Any]:
            keys = sorted({key(r) for r in rows if r["kind"] == kind})
            return {k: volumes(rows, fl, lambda r, k=k: r["kind"] == kind and key(r) == k) for k in keys}

        lat_noise = sorted({f"{r['lattice_position']}|{r['noise_model']}" for r in rows})
        out["detail"] = {"K1_by_share_and_slope": by(K1, lambda r: f"{share_of(r)}|{r['_slope']:g}"), "K1_by_slope": by(K1, lambda r: f"{r['_slope']:g}"), "K1_by_drift_direction": by(K1, lambda r: str(r["_odir"])),
                         "K1_by_lattice_position_and_noise": by(K1, lambda r: f"{r['lattice_position']}|{r['noise_model']}"), "K1_by_family": by(K1, lambda r: str(r["family"])), "K1_by_pitch": by(K1, lambda r: f"{float(r['pitch_um']):g}"),
                         "K2_by_shift": by(K2, lambda r: f"{abs(float(r['true_shift_um'])):g}"), "K3": volumes(rows, fl, lambda r: r["kind"] == K3),
                         "K4_by_share_and_direction": by(K4, lambda r: f"{share_of(r)}|{r['_odir']}"), "K4_by_share_slope_and_direction": by(K4, lambda r: f"{share_of(r)}|{r['_slope']:g}|{r['_odir']}"),
                         "K5_by_slope_and_direction": by(K5, lambda r: f"{r['_slope']:g}|{r['_odir']}"),
                         "plain_and_mild_tilt_by_lattice_position_and_noise": {k: volumes(rows, fl, lambda r, k=k: (is_plain(r) or is_mild_tilt(r)) and f"{r['lattice_position']}|{r['noise_model']}" == k) for k in lat_noise}}
    return out


def no_guard(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The gates of the reference alone: volumes in which either direction, and both, could be signed."""
    return populations(rows, [True] * len(rows), gates_ok)


def yields(s: dict[str, Any]) -> tuple[float, float, float]:
    """(plain, on oblique structure, mild tilt), counted by volume with both directions passing."""
    def y(c: dict[str, Any]) -> float:
        return c["k_both"] / c["n_vol"] if c["n_vol"] else 0.0

    return (y(s["plain_K2_K3"]), y(s["on_oblique_K4_share_0p50"]), y(s["mild_tilt_K5_slopes_0p5_1"]))


def table_of(ops: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for op in ops:
        s = summary(op, rows)
        yp, yo, yt = yields(s)
        out.append({"name": op["name"], "candidate": op["candidate"], "level": op["level"], "cut_population": op["cut_population"], "cuts": op["cuts"], "counts": s,
                    "yield_plain": yp, "yield_on_oblique": yo, "yield_tilt": yt})
    return out


def primaries_of(table: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The rule of the freeze for a family's primary operating point, with volumes passing in both directions in the place of volumes passing in either."""
    order = [n for n, _ in D.CANDIDATES]

    def rank(t: dict[str, Any], key: Callable[[dict[str, Any]], float]) -> tuple:
        lvl = 2.0 if t["level"] == "fixed" else float(t["level"])
        return (key(t), lvl, -order.index(t["candidate"]))

    out: dict[str, Any] = {}
    for fam, _ in SEL.FAMILIES:
        pool = [t for t in table if SEL.in_family(t, fam)]
        bound = SEL.safety_bound(pool[0]["counts"]["K1_" + fam]["n_vol"])
        safe = [t for t in pool if t["counts"]["K1_" + fam]["k_both"] <= bound]
        three = [t for t in safe if min(t["yield_plain"], t["yield_on_oblique"], t["yield_tilt"]) >= SEL.MIN_YIELD_FOR_THE_FIRST_RULE]
        if three:
            p = max(three, key=lambda t: rank(t, lambda u: min(u["yield_plain"], u["yield_on_oblique"], u["yield_tilt"])))
            rule = "largest min(yield_plain, yield_on_oblique, yield_tilt) within the safety bound, yields and safety counted by volume with both directions passing"
        else:
            p = max(safe, key=lambda t: rank(t, lambda u: min(u["yield_plain"], u["yield_tilt"])))
            rule = "no operating point within the safety bound has all three yields at 0.25 or more: largest min(yield_plain, yield_tilt) within the safety bound"
        c = p["counts"]
        out[fam] = {"safety_bound_K1_volumes": bound, "operating_points_in_the_family": len(pool), "within_the_safety_bound": len(safe), "rule_used": rule, "primary": p["name"], "primary_cuts": p["cuts"],
                    "first_half": {"K1_volumes_of_the_family_passing_in_both_directions": [c["K1_" + fam]["k_both"], c["K1_" + fam]["n_vol"]], "K1_volumes_of_the_family_passing_in_either_direction": c["K1_" + fam]["k_either"],
                                   "K1_volumes_at_share_0p35_passing_in_both_directions": [c["K1_by_share"]["0.35"]["k_both"], c["K1_by_share"]["0.35"]["n_vol"]],
                                   "K0_volumes_passing_in_both_directions": [c["K0"]["k_both"], c["K0"]["n_vol"]],
                                   "yield_plain": round(p["yield_plain"], 4), "yield_on_oblique": round(p["yield_on_oblique"], 4), "yield_tilt": round(p["yield_tilt"], 4)}}
    return out


def conclusion(table: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """R1 and R2 of the freeze on a table of the second half, counted by volume with both directions passing."""
    out: dict[str, Any] = {}
    for fam, shares in FAMILY_SHARES.items():
        top = 3 if fam == "all_shares" else 2
        r1, r2 = [], []
        for t in table:
            if not SEL.in_family(t, fam):
                continue
            k1, by_share = t["counts"]["K1_" + fam], t["counts"]["K1_by_share"]
            yp, yo, yt = t["yield_plain"], t["yield_on_oblique"], t["yield_tilt"]
            if k1["k_both"] <= top and all(by_share[sh]["k_both"] <= 2 for sh in shares) and yp >= 0.80 and yo >= 0.50 and yt >= 0.50:
                r1.append(t["name"])
            if k1["upper95_both"] is not None and k1["upper95_both"] <= 0.01 and yp >= 0.80 and yt >= 0.50:
                r2.append(t["name"])
        out[fam] = {"rule_that_applies": "R1_a_clean_rule" if r1 else ("R2_a_usable_frontier" if r2 else "R3_neither"), "operating_points_meeting_R1": r1, "operating_points_meeting_R2": r2}
    return out


def freeze_primaries(sel: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_name = {t["name"]: t for t in sel["operating_points"]}
    return {fam: by_name[p["primary"]] for fam, p in sel["primaries"].items() if p.get("primary")}


def one_or_both(ops: dict[str, dict[str, Any]], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for fam, op in ops.items():
        s = summary(op, rows)
        out[fam] = {"name": op["name"], "K1_all_shares_[both, either]": [s["K1_all_shares"]["k_both"], s["K1_all_shares"]["k_either"]], "K1_of_the_family_[both, either]": [s["K1_" + fam]["k_both"], s["K1_" + fam]["k_either"]],
                    "plain_K2_K3_[both, either]": [s["plain_K2_K3"]["k_both"], s["plain_K2_K3"]["k_either"]], "on_oblique_K4_share_0p50_[both, either]": [s["on_oblique_K4_share_0p50"]["k_both"], s["on_oblique_K4_share_0p50"]["k_either"]],
                    "mild_tilt_K5_[both, either]": [s["mild_tilt_K5_slopes_0p5_1"]["k_both"], s["mild_tilt_K5_slopes_0p5_1"]["k_either"]]}
    return out


def part_plan() -> None:
    if PLAN.exists():
        raise SystemExit("the plan exists; it is written once")
    present = sorted(p.name for p in HERE.glob("n17_partd_rows_H2*.csv")) + [n for n in ("n17_partd_analysis.json", "n17_partd_run_ledger_H2.json", "n17_partd_posthoc.json") if (HERE / n).exists()]
    if present:
        raise SystemExit(f"a table or a reading of the second half exists already: {present}")
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    h1 = SEL.load("H1")
    table = table_of(sel["operating_points"], h1)
    doc = {"what": "Note 017, step 3: the plan of an addendum to Part D, the guard asked of both directions of a volume (B1 to B5, described in the script). Written BETWEEN the two halves: after the cut-points of the first half were "
                   "written and seen, before any row of the second half was gathered. Outside the design freeze and weaker than it. Builds no world. 0.00 CU.",
           "what_i_had_seen": "the operating points of the first half (`n17_partd_selected.json` and its printout); for nine of them, from the counts of that file, how many volumes pass in one direction and how many in both; "
                              "and from a dry test of this script on the rows of the first half the same for every operating point; no row of the second half",
           "script_sha256": sha(Path(__file__)), "freeze_sha256": sha(HERE / "n17_partd_freeze.json"), "derive_sha256": sha(HERE / "n17_partd_derive.py"), "select_script_sha256": sha(HERE / "n17_partd_select.py"),
           "selected_sha256": sha(HERE / "n17_partd_selected.json"), "selected_written_utc": sel["written_utc"], "tables_or_readings_of_the_second_half_present_when_written": present,
           "unit_files_of_the_second_half_on_disk_when_written": len(list((HERE / "_partd_units").glob("H2_*.json"))), "unit_files_of_the_second_half_read_by_me_when_written": 0,
           "counting": "a volume has two scene-directions; it passes an operating point here when both pass; yields are shares of volumes",
           "primary_both_directions_operating_points": primaries_of(table), "the_primaries_of_the_freeze_on_the_first_half": one_or_both(freeze_primaries(sel), h1),
           "predictions": PREDICTIONS, "prediction_numbers": {"PB1_upper_bound_at_most": PB1_BOUND, "PB2_yields_within": PB2_TOLERANCE, "PB3_share_at_most": round(PB3_SHARE, 4), "PB4_share_at_least": PB4_SHARE},
           "rules_for_the_reading": "R1 and R2 of the freeze, on the second half with the cut-points of the first, over the operating points of a family, with volumes passing in both directions in the place of volumes passing in either "
                                    "and yields counted by volume. They decide nothing in Note 017: the conclusion of the note is the one the freeze prescribes.",
           "the_gates_of_the_reference_alone_on_the_first_half": no_guard(h1), "first_half": table, "written_utc": utc()}
    PLAN.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: doc[k] for k in ("script_sha256", "selected_written_utc", "tables_or_readings_of_the_second_half_present_when_written", "unit_files_of_the_second_half_on_disk_when_written",
                                          "primary_both_directions_operating_points", "the_primaries_of_the_freeze_on_the_first_half", "written_utc")}, indent=1))


def part_run() -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    an = json.loads((HERE / "n17_partd_analysis.json").read_text(encoding="utf-8"))
    assert sha(HERE / "n17_partd_selected.json") == plan["selected_sha256"], "the selection is not the one the plan names"
    h1, h2 = SEL.load("H1"), SEL.load("H2")
    t1, t2 = table_of(sel["operating_points"], h1), table_of(sel["operating_points"], h2)
    first_half_reproduced = json.loads(json.dumps(t1)) == plan["first_half"]
    prim = plan["primary_both_directions_operating_points"]
    by1, by2 = {t["name"]: t for t in t1}, {t["name"]: t for t in t2}
    ops = {t["name"]: t for t in sel["operating_points"]}
    reading: dict[str, Any] = {}
    pb1: dict[str, bool] = {}
    pb2: dict[str, bool] = {}
    for fam, p in prim.items():
        a, b = by1[p["primary"]], by2[p["primary"]]
        k1 = b["counts"]["K1_" + fam]
        reading[fam] = {"name": p["primary"], "cuts": p["primary_cuts"], "safety_bound_K1_volumes_of_the_first_half": p["safety_bound_K1_volumes"],
                        "within_the_safety_bound_of_the_first_half_on_the_second": k1["k_both"] <= p["safety_bound_K1_volumes"],
                        "H1": {"counts": summary(ops[p["primary"]], h1, detail=True), "yield_plain": a["yield_plain"], "yield_on_oblique": a["yield_on_oblique"], "yield_tilt": a["yield_tilt"]},
                        "H2": {"counts": summary(ops[p["primary"]], h2, detail=True), "yield_plain": b["yield_plain"], "yield_on_oblique": b["yield_on_oblique"], "yield_tilt": b["yield_tilt"]}}
        pb1[fam] = k1["upper95_both"] is not None and k1["upper95_both"] <= PB1_BOUND
        for y in ("yield_plain", "yield_on_oblique", "yield_tilt"):
            pb2[f"{fam}: {y}"] = abs(b[y] - a[y]) <= PB2_TOLERANCE
    fz = freeze_primaries(sel)
    fz2 = one_or_both(fz, h2)
    pb3 = {fam: (v["K1_all_shares_[both, either]"][1] == 0 or v["K1_all_shares_[both, either]"][0] <= PB3_SHARE * v["K1_all_shares_[both, either]"][1]) for fam, v in fz2.items()}
    pb4 = {fam: (v["plain_K2_K3_[both, either]"][1] > 0 and v["plain_K2_K3_[both, either]"][0] >= PB4_SHARE * v["plain_K2_K3_[both, either]"][1]) for fam, v in fz2.items()}
    concl = conclusion(t2)
    pb5 = {fam: v["rule_that_applies"] != "R1_a_clean_rule" for fam, v in concl.items()}
    preds = [{"id": i, "held": all(parts.values()), "parts": parts} for i, parts in (("PB1", pb1), ("PB2", pb2), ("PB3", pb3), ("PB4", pb4), ("PB5", pb5))]
    doc = {"what": "Note 017, step 3: the addendum to Part D, the guard asked of both directions of a volume (B1 to B5), with the cut-points of the first half. Fixed between the two halves; outside the design freeze and weaker "
                   "than it. Builds no world. 0.00 CU.",
           "plan_sha256": sha(PLAN), "plan_written_utc": plan["written_utc"], "script_sha256": sha(Path(__file__)), "script_is_the_one_the_plan_names": plan["script_sha256"] == sha(Path(__file__)),
           "selected_sha256": sha(HERE / "n17_partd_selected.json"), "analysis_sha256": sha(HERE / "n17_partd_analysis.json"), "analysis_written_utc": an["written_utc"], "rows": {"H1": len(h1), "H2": len(h2)},
           "the_first_half_table_of_the_plan_is_reproduced": first_half_reproduced, "counting": plan["counting"],
           "primary_both_directions_operating_points": reading,
           "the_primaries_of_the_freeze_[volumes passing in both directions, in either]": {"H1": plan["the_primaries_of_the_freeze_on_the_first_half"], "H2": fz2},
           "the_primaries_of_the_freeze_in_detail": {fam: {"name": op["name"], "H1": summary(op, h1, detail=True), "H2": summary(op, h2, detail=True)} for fam, op in fz.items()},
           "the_gates_of_the_reference_alone": {"H1": no_guard(h1), "H2": no_guard(h2)},
           "conclusion_by_the_rules_of_the_freeze_in_this_counting": concl, "predictions": preds, "predictions_[id,held]": [[p["id"], p["held"]] for p in preds],
           "operating_points": [{"name": a["name"], "candidate": a["candidate"], "level": a["level"], "cut_population": a["cut_population"], "cuts": a["cuts"],
                                 "H1": {k: a[k] for k in ("counts", "yield_plain", "yield_on_oblique", "yield_tilt")}, "H2": {k: b[k] for k in ("counts", "yield_plain", "yield_on_oblique", "yield_tilt")}} for a, b in zip(t1, t2)],
           "written_utc": utc()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT.name, "| script as planned:", doc["script_is_the_one_the_plan_names"], "| first half reproduced:", first_half_reproduced)
    print(json.dumps({"conclusion": {k: {"rule": v["rule_that_applies"], "R1": len(v["operating_points_meeting_R1"]), "R2": len(v["operating_points_meeting_R2"])} for k, v in concl.items()}, "predictions": doc["predictions_[id,held]"]}, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "plan":
        part_plan()
    elif part == "run":
        part_run()
    else:
        raise SystemExit("usage: n17_partd_addendum.py plan | run")
