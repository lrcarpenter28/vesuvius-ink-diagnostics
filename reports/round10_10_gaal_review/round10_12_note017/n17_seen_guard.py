"""Note 017, for the Part H proposal: operating points of Part D as the guard, on the SEEN rows of Stage 3 (a regression check).

Worlds: 1069700|10697005, all 64 parents (Notes 013 and 015; seen).  NOTHING NEW IS DRAWN: every slot is rebuilt by the builder
of `src/` from the stage's own seed sequences, and every observation is checked against the volume digest and the observation
digest the stage recorded.  For each volume in which a layer decides in at least one direction, the station lags of Part D
(the first tier of `n17_partd.py`, unchanged: stations at 0, 0.75, 1.75, 2.75 and 3.75 voxels outward on each side; no
surrogate and no call of the arm) are computed in both directions.  The verdicts are the committed ones, made with the full null.

An operating point of Part D is then put in as a guard: its statistic is the one of Part D, its cut-points are the ones read on
the first half of Part D (fresh worlds of 1069600|10696123).  No cut-point and no operating point is chosen here (Decision 42c),
and by Decision 40 a replay of these parents is a regression check and no more.  What it gives that Part D cannot: the guard on
rows the reference signed with the full null, on every cell of the schedule (Part D holds one geometry and no wrong proposal),
read by the committed scorer.

    forms    one     the guard is asked of the direction that decides
             guard2  the guard is asked of both directions of the volume
    bases    the layer whose decision the guard filters: `x11g` (the guard in place of the lag test), `x13c` (the guard beside
             the lag test), `exp1010_psdfb` (the guard on the reference, without the other gates of `x11g`)

    python -B -W error::RuntimeWarning n17_seen_guard.py drytest            (four slots; prints no statistic)
    python -B -W error::RuntimeWarning n17_seen_guard.py plan               (operating points, forms, expectations; before any unit)
    python -B -W error::RuntimeWarning n17_seen_guard.py run --workers 7
    python -B -W error::RuntimeWarning n17_seen_guard.py analyse
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
for _p in (str(REPO / "src"), str(REVIEW), str(N13), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STEM = "n17_seen_guard"
SEEN_ROOT, SEEN_NS = 1069700, 10697005  # the only worlds this script builds: all are seen
RESERVED = (1070000, 1080000)
PLAN, OUT = HERE / f"{STEM}_plan.json", HERE / f"{STEM}.json"
STATS, STATS_SCHEMA = HERE / f"{STEM}_stats.csv", HERE / f"{STEM}_stats_schema.json"
LEDGER = HERE / f"{STEM}_run_ledger.json"
UNITS_DIR = HERE / "_seen_guard_units"
LAYERS = ("exp1010_psdfb", "x11g", "x13c")
DECISIONS = ("SUPPORT", "CONTRADICT")
CELL_ORDER = (14, 0, 2, 3, 15)  # these first: the cells the stop rules read
FORMS = ("one", "guard2")
BASES = (("x11g", "in place of the lag test"), ("x13c", "beside the lag test"), ("exp1010_psdfb", "on the reference, without the other gates of x11g"))
ARM_STATISTICS = ("r1", "r2", "r_max", "r_min", "r_absmax", "arm_line_d_vx")  # these need a call of the arm: not formed here
REGRESSION_ROWS = ((43, "F4_bandpass_warped", 9.362, 14, 29, "false SUPPORT of x13c"), (43, "F4_bandpass_warped", 9.362, 14, 40, "false SUPPORT of x13c"),
                   (43, "F4_bandpass_warped", 9.362, 14, 41, "false SUPPORT of x13c"), (4, "F4_bandpass_warped", 8.64, 14, 40, "near-miss of Note 015: x11g signs, x13c abstains"),
                   (4, "F4_bandpass_warped", 8.64, 14, 41, "near-miss of Note 015: x11g signs, x13c abstains"))
DRY_SLOTS = ((43, "F4_bandpass_warped", 9.362, 14), (0, "F3_voronoi_cellular", 8.64, 2), (0, "F3_voronoi_cellular", 8.64, 3), (0, "F3_voronoi_cellular", 8.64, 5))

EXPECTATIONS = {
    "G1": "Regression rows of Decision 40. Under each of the two primaries of the freeze the guard does not pass in the direction of any of the three false SUPPORT rows of x13c (parent 43, band-pass, 9.362 um, cell 14, "
          "observations 29, 40 and 41), nor of observations 40 and 41 of parent 4 (band-pass, 8.640 um). About nine chances in ten. The values of the volume of observations 40 and 41 of parent 43 were in the preview I read "
          "before the freeze, so that part proves little; the other two volumes are new to me.",
    "G2": "Cell 14 over the 64 parents. x11g makes 181 false decisions there, in 41 parents. With a primary of the freeze in place of the lag test (form one), at most 6 false decisions remain, in at most 2 parents; this for "
          "each of the two primaries. About four chances in five.",
    "G3": "Yield. With the all-shares primary in place of the lag test (form one), at least 0.80 of the right decisions of x11g are kept, over all cells (the lag test keeps 4,531 of 6,368 = 0.712). About three chances in five: "
          "Part D holds one geometry and no wrong proposal, and I do not know what the statistics do on the tilted sheets of cells 2 and 3 or on the folds of cells 4 and 5.",
    "G4": "The yield rule S2. With either primary of the freeze in place of the lag test (form one), the primary floor of S2 (0.25) is met at both pitches. About three chances in five.",
    "G5": "Asking the guard of both directions (guard2) keeps at least 0.95 of the right decisions that form one keeps (all-shares primary, on x11g). About seven chances in ten (0.978 on the plain shifts of the first half of Part D).",
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")


def committed() -> list[dict[str, Any]]:
    """The committed rows of Stage 3, typed by their schema files (read only)."""
    import n17_seen_rules_bothdir as RB

    rows: list[dict[str, Any]] = []
    for p, sch in RB.TABLES:
        rows.extend(RB.read_table(p, sch))
    return rows


def tasks_from(rows: list[dict[str, Any]]) -> list[tuple]:
    """One task per slot (parent, family, pitch, cell) in which a layer decides: the volumes to compute and what the stage recorded of every observation."""
    by_slot: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        assert r["root"] == SEEN_ROOT and r["namespace"] == SEEN_NS
        by_slot[(int(r["parent_idx"]), str(r["family"]), float(r["pitch_um"]), int(r["cell"]))].append(r)
    tasks = []
    for slot, rs in by_slot.items():
        need = sorted({r["volume_sha256_16"] for r in rs if any(r[f"{lay}_verdict"] in DECISIONS for lay in LAYERS)})
        if not need:
            continue
        rs = sorted(rs, key=lambda r: r["obs_index_in_slot"])
        assert [r["obs_index_in_slot"] for r in rs] == list(range(len(rs))), slot
        tasks.append((slot[0], slot[1], slot[2], slot[3], need, [[r["obs_index_in_slot"], r["direction"], r["volume_sha256_16"], r["obs_digest"], r["subcase_label"]] for r in rs]))
    order = {c: i for i, c in enumerate(CELL_ORDER)}
    tasks.sort(key=lambda t: (order.get(t[3], 99), t[3], t[0], t[1], t[2]))
    return tasks


def unit_key(task: tuple) -> str:
    return f"p{int(task[0]):02d}_{str(task[1]).split('_')[0]}_{str(task[2]).replace('.', 'p')}_c{int(task[3]):02d}"


def unit(task: tuple) -> dict[str, Any]:
    """Rebuild one seen slot, check it against the stage's digests, and compute the station lags of the volumes that are needed, in both directions."""
    parent, family, pitch, cell, need, expected = task
    import numpy as np

    import gaal_probe_common as G
    import n13_stage3a as S3
    import n17_partd as P
    from vesuvius_lab import round10_5_registration as r10_5
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    prow = v2b.build_validation_schedule_v2_schedule_b()[int(parent)]
    assert int(prow["parent_idx"]) == int(parent)
    t0 = time.perf_counter()
    obs = v2b.materialize_v2_cell_observations(prow, family, int(cell), float(pitch), root_ns=SEEN_ROOT, experiment_ns=SEEN_NS, texture_backend=P.TEXTURE_BACKEND)  # outside the accelerator block, as in Stage 3
    sec_build = time.perf_counter() - t0
    out: dict[str, Any] = {"task": [int(parent), family, float(pitch), int(cell)], "observations": len(obs), "observations_the_stage_recorded": len(expected), "observations_that_differ_from_the_stage": [],
                           "rows": [], "station_lags_raised": [], "resolved_backend": [], "seconds_build": round(sec_build, 2), "seconds_station_lags": 0.0}
    if len(obs) != len(expected):
        out["observations_that_differ_from_the_stage"] = ["the number of observations"]
        return out

    def station_input_digest(o: Any) -> str:
        h = hashlib.sha256()
        h.update(np.packbits(np.asarray(o.target_mask, dtype=bool)).tobytes())
        for sf in (o.surface_src_d0, o.surface_dst_d0):
            for a in (sf.positions_um, sf.normals, sf.uv_coords_um):
                h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
            h.update(np.packbits(np.asarray(sf.valid_mask, dtype=bool)).tobytes())
        return h.hexdigest()[:16]

    groups: dict[tuple, list[int]] = {}
    need_set = set(need)
    for j, o in enumerate(obs):
        tup = [int(x) for x in o.entropy_tuple]
        assert tup[0] == SEEN_ROOT and tup[1] == SEEN_NS and tup[2] == int(parent) and not (set(tup) & set(RESERVED))
        e = expected[j]
        if not (int(e[0]) == j and str(o.direction) == e[1] and str(o.volume_sha256_16) == e[2] and S3._obs_digest(o) == e[3] and str(o.subcase_label) == e[4]):
            out["observations_that_differ_from_the_stage"].append(j)
        if str(o.volume_sha256_16) in need_set:
            groups.setdefault((str(o.volume_sha256_16), str(o.direction), station_input_digest(o)), []).append(j)
    cv = r10_5.load_coscientist_verifier_readonly()
    t1 = time.perf_counter()
    with accel.enable_round10_fast_hotpaths(backend=P.BACKEND) as resolved:
        out["resolved_backend"] = [str(resolved)]
        for (v_sha, d_lbl, dig), idx in groups.items():
            o = obs[idx[0]]
            row: dict[str, Any] = {"root": SEEN_ROOT, "namespace": SEEN_NS, "parent_idx": int(parent), "family": family, "pitch_um": float(pitch), "cell": int(cell), "volume_sha256_16": v_sha, "direction": d_lbl,
                                   "observations_in_slot": [int(j) for j in idx], "station_input_digest": dig, "station_lags_formed": True}
            try:
                row.update(P.tier1(o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, float(pitch), cv))
            except Exception as exc:  # noqa: BLE001  (recorded and counted; a guard that cannot be formed abstains)
                row["station_lags_formed"] = False
                out["station_lags_raised"].append({"volume_sha256_16": v_sha, "direction": d_lbl, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
            out["rows"].append(row)
    out["seconds_station_lags"] = round(time.perf_counter() - t1, 2)
    return out


def _unit_star(task: tuple) -> tuple:
    if (UNITS_DIR / (unit_key(task) + ".json")).exists():
        return task, None
    return task, unit(task)


def named_operating_points() -> dict[str, dict[str, Any]]:
    """The operating points this check names: all were fixed on the first half of Part D, before this script was written."""
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    apl = json.loads((HERE / "n17_partd_addendum_plan.json").read_text(encoding="utf-8"))
    ops = {o["name"]: o for o in sel["operating_points"]}
    out = {}
    for fam in ("all_shares", "shares_0p50_to_0p80"):
        n = sel["primaries"][fam]["primary"]
        assert ops[n]["cuts"] == sel["primaries"][fam]["primary_cuts"]
        out[f"primary of the freeze, {fam}"] = {"name": n, "candidate": ops[n]["candidate"], "cuts": ops[n]["cuts"]}
    for fam in ("all_shares", "shares_0p50_to_0p80"):
        n = apl["primary_both_directions_operating_points"][fam]["primary"]
        assert ops[n]["cuts"] == apl["primary_both_directions_operating_points"][fam]["primary_cuts"]
        out[f"both-directions primary of the first addendum, {fam}"] = {"name": n, "candidate": ops[n]["candidate"], "cuts": ops[n]["cuts"]}
    return out


def part_drytest() -> None:
    """Four seen slots through the unit: digests, groups and whether the statistics form.  No value of a statistic is printed or kept."""
    rows = committed()
    tasks = {(t[0], t[1], t[2], t[3]): t for t in tasks_from(rows)}
    for slot in DRY_SLOTS:
        if slot not in tasks:
            print(slot, "| no layer decides in this slot")
            continue
        u = unit(tasks[slot])
        formed = sum(1 for r in u["rows"] if r["station_lags_formed"])
        full = sum(1 for r in u["rows"] if r.get("st_free_p") is not None)
        print(slot, "| observations", u["observations"], "| differing from the stage", len(u["observations_that_differ_from_the_stage"]), "| volumes needed", len(tasks[slot][4]), "| volume-directions computed", len(u["rows"]),
              "| lags formed", formed, "| full stack", full, "| raised", len(u["station_lags_raised"]), "| backend", u["resolved_backend"], "| seconds build", u["seconds_build"], "lags", u["seconds_station_lags"], flush=True)
        for e in u["station_lags_raised"][:3]:
            print("   raised:", e["error"][:200])
    print("slots in which a layer decides:", len(tasks), "| volumes:", sum(len(t[4]) for t in tasks.values()), "| by cell:", sorted(Counter(t[3] for t in tasks.values()).items()))


def part_plan() -> None:
    if UNITS_DIR.exists() and any(UNITS_DIR.iterdir()):
        raise SystemExit("the plan is written before any unit")
    earlier = None
    if PLAN.exists():  # no unit exists: the plan may be written again, and the new one names the one it replaces
        old = json.loads(PLAN.read_text(encoding="utf-8"))
        earlier = (old.get("earlier_plans") or []) + [{"written_utc": old["written_utc"], "sha256": sha(PLAN), "script_sha256": old["script_sha256"], "operating_points_equal": None, "expectations_equal": None}]
    rows = committed()
    tasks = tasks_from(rows)
    import n17_seen_rules_bothdir as RB

    h2_units = len(list((HERE / "_partd_units").glob("H2_*.json")))
    plan = {"what": "Note 017, for the Part H proposal: the plan of a regression check of operating points of Part D on the SEEN rows of Stage 3 (1069700|10697005, all 64 parents). The worlds are rebuilt from the stage's seed "
                    "sequences and checked against its digests; nothing new is drawn. The verdicts are the committed ones. Outside the design freeze of Part D: no bar, and nothing is selected by it (Decisions 40 and 42c). 0.00 CU.",
            "what_i_had_seen": "The first half of Part D and the operating points selected on it; the committed rows of Stage 3; the preview of the freeze (eight slots of cell 14's stream, among them the failing slot of parent 43 "
                               "without its slope of 0.5 um per voxel). Not the second half of Part D: its tables did not exist and I had opened none of its unit files.",
            "tables_or_readings_of_the_second_half_of_part_d_present_when_written": sorted(p.name for p in HERE.glob("n17_partd_rows_H2*")) + sorted(p.name for p in HERE.glob("n17_partd_analysis.json")),
            "unit_files_of_the_second_half_of_part_d_on_disk_when_written": h2_units, "unit_files_of_the_second_half_of_part_d_read_by_me_when_written": 0,
            "worlds": [SEEN_ROOT, SEEN_NS], "new_entropy": "none", "operating_points": named_operating_points(), "forms": {"one": "the guard is asked of the direction that decides", "guard2": "the guard is asked of both directions of the volume"},
            "bases": {b: t for b, t in BASES}, "regression_rows_[parent, family, pitch, cell, observation, what]": [list(r) for r in REGRESSION_ROWS],
            "statistics": "the first tier of n17_partd.py (station lags in the envelope of 3.75 voxels; no arm call) and n17_partd_derive.py, both unchanged; an operating point whose statistic needs the arm is not formed here: "
                          "the committed lag ratios are in the rows already",
            "slots_to_rebuild": len(tasks), "volumes_to_compute_in_both_directions": sum(len(t[4]) for t in tasks), "slots_by_cell": {str(k): v for k, v in sorted(Counter(t[3] for t in tasks).items())},
            "expectations": EXPECTATIONS, "earlier_plans": earlier,
            "why_an_earlier_plan_was_replaced": None if earlier is None else "the analysis part of the script was completed and dry-tested on made-up statistics; no unit had been computed and no statistic of a seen row had been formed "
                                                                             "outside the four slots of the dry test, of which nothing was printed or kept",
            "selected_sha256": sha(HERE / "n17_partd_selected.json"), "first_addendum_plan_sha256": sha(HERE / "n17_partd_addendum_plan.json"), "partd_script_sha256": sha(HERE / "n17_partd.py"),
            "derive_sha256": sha(HERE / "n17_partd_derive.py"), "tables_read": {p.name: sha(p) for p, _ in RB.TABLES}, "script_sha256": sha(Path(__file__)), "written_utc": utc()}
    if earlier is not None:
        earlier[-1]["operating_points_equal"] = bool(old["operating_points"] == plan["operating_points"])
        earlier[-1]["expectations_equal"] = bool(old["expectations"] == plan["expectations"])
    write_json(PLAN, plan)
    print(json.dumps({k: plan[k] for k in ("operating_points", "slots_to_rebuild", "volumes_to_compute_in_both_directions", "slots_by_cell", "unit_files_of_the_second_half_of_part_d_on_disk_when_written", "written_utc")}, indent=1))


def part_run(workers: int, cells: Optional[list[int]]) -> None:
    import multiprocessing as mp

    if not PLAN.exists():
        raise SystemExit("no unit before the plan")
    UNITS_DIR.mkdir(exist_ok=True)
    tasks = tasks_from(committed())
    if cells:
        tasks = [t for t in tasks if t[3] in cells]
    todo = [t for t in tasks if not (UNITS_DIR / (unit_key(t) + ".json")).exists()]
    print(f"{utc()} slots: {len(tasks)} planned, {len(tasks) - len(todo)} done, {len(todo)} to run on {workers} workers", flush=True)
    t0 = time.perf_counter()
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=int(workers), maxtasksperchild=60) as pool:
            for n_done, (t, res) in enumerate(pool.imap_unordered(_unit_star, todo), 1):
                if res is None:
                    continue
                import n17_partd as P

                tmp = UNITS_DIR / (unit_key(t) + f".json.tmp{os.getpid()}")
                tmp.write_text(json.dumps(res, default=P._default), encoding="utf-8", newline="\n")
                os.replace(tmp, UNITS_DIR / (unit_key(t) + ".json"))
                if n_done % 25 == 0 or n_done == len(todo) or res["observations_that_differ_from_the_stage"] or res["station_lags_raised"]:
                    print(f"{utc()} done {n_done}/{len(todo)} {unit_key(t)} rows {len(res['rows'])} differing {len(res['observations_that_differ_from_the_stage'])} raised {len(res['station_lags_raised'])} "
                          f"(build {res['seconds_build']}, lags {res['seconds_station_lags']})", flush=True)
    print(f"{utc()} all slots present; wall seconds of this invocation {round(time.perf_counter() - t0, 1)}", flush=True)


def is_false(verdict: str, truth: str) -> bool:
    """The false decision of the scorer: SUPPORT of anything but CORRECT, or CONTRADICT of CORRECT."""
    return (verdict == "SUPPORT" and truth != "CORRECT") or (verdict == "CONTRADICT" and truth == "CORRECT")


def is_right(verdict: str, truth: str) -> bool:
    return (verdict == "SUPPORT" and truth == "CORRECT") or (verdict == "CONTRADICT" and truth == "WRONG")


def part_analyse() -> None:
    import n13_stage3a as S3
    import n17_partd_derive as D
    import n17_seen_rules_bothdir as RB
    from vesuvius_lab import round10_11_v2_builder as v2b

    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = committed()
    tasks = tasks_from(rows)
    missing = [unit_key(t) for t in tasks if not (UNITS_DIR / (unit_key(t) + ".json")).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} slots are not on disk yet")
    units = [json.loads((UNITS_DIR / (unit_key(t) + ".json")).read_text(encoding="utf-8")) for t in tasks]
    differing = sum(len(u["observations_that_differ_from_the_stage"]) for u in units)
    slots_differing = [u["task"] for u in units if u["observations_that_differ_from_the_stage"]]
    stat_rows = [r for u in units for r in u["rows"]]
    derived: dict[tuple, Optional[dict[str, Any]]] = {}
    not_derived = 0
    for r in stat_rows:
        d = None
        if r["station_lags_formed"]:
            try:
                d = D.derive(r)
            except Exception:  # noqa: BLE001  (counted; a guard that cannot be formed abstains)
                not_derived += 1
        for j in r["observations_in_slot"]:
            k = (r["parent_idx"], r["family"], r["pitch_um"], r["cell"], int(j))
            assert k not in derived
            derived[k] = d
    pairs: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        r["_k"] = (r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"])
        pairs[(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["volume_sha256_16"], r["subcase_label"])][r["direction"]] = r
    for v in pairs.values():
        v["A_to_B"]["_partner"], v["B_to_A"]["_partner"] = v["B_to_A"], v["A_to_B"]
    decided = [r for r in rows if any(r[f"{lay}_verdict"] in DECISIONS for lay in LAYERS)]
    assert all(r["_k"] in derived and r["_partner"]["_k"] in derived for r in decided), "a decided row without its statistics"
    cand = dict(D.CANDIDATES)

    def guard(op: dict[str, Any], r: dict[str, Any]) -> bool:
        d = derived.get(r["_k"])
        return bool(d is not None and D.passes_all(d, cand[op["candidate"]], op["cuts"]))

    def keeps(op: dict[str, Any], form: str, r: dict[str, Any]) -> bool:
        return guard(op, r) and (form == "one" or guard(op, r["_partner"]))

    def tally(base: str, flags: Optional[dict[int, bool]]) -> dict[str, Any]:
        """Decisions of a layer, and what a set of kept rows leaves of them; by cell and over all cells."""
        by: dict[str, dict[str, Any]] = {}
        for r in rows:
            v = r[f"{base}_verdict"]
            if v not in DECISIONS:
                continue
            kept = True if flags is None else flags[id(r)]
            t = r["realized_truth_class"]
            for key in (str(r["cell"]), "all"):
                c = by.setdefault(key, {"decisions": 0, "kept": 0, "right": 0, "right_kept": 0, "right_SUPPORT": 0, "right_SUPPORT_kept": 0, "false": 0, "false_kept": 0, "_false_parents": set(), "_false_parents_kept": set(),
                                        "_false_volumes": set(), "_false_volumes_kept": set()})
                c["decisions"] += 1
                c["kept"] += int(kept)
                if is_right(v, t):
                    c["right"] += 1
                    c["right_kept"] += int(kept)
                    if v == "SUPPORT":
                        c["right_SUPPORT"] += 1
                        c["right_SUPPORT_kept"] += int(kept)
                if is_false(v, t):
                    c["false"] += 1
                    c["_false_parents"].add(r["parent_idx"])
                    c["_false_volumes"].add(r["volume_sha256_16"])
                    if kept:
                        c["false_kept"] += 1
                        c["_false_parents_kept"].add(r["parent_idx"])
                        c["_false_volumes_kept"].add(r["volume_sha256_16"])
        for c in by.values():
            c["parents_with_a_false_decision"], c["parents_with_a_false_decision_kept"] = len(c.pop("_false_parents")), sorted(c.pop("_false_parents_kept"))
            c["volumes_with_a_false_decision"], c["volumes_with_a_false_decision_kept"] = len(c.pop("_false_volumes")), len(c.pop("_false_volumes_kept"))
        return dict(sorted(by.items(), key=lambda kv: (kv[0] == "all", int(kv[0]) if kv[0] != "all" else 0)))

    committed_score = RB.short(v2b.score_v2_schedule_stop_rules(rows))
    reproduced = bool(committed_score["S1"]["false_decision_rows"] == 3 and committed_score["S1"]["false_parent_ids"] == [43] and committed_score["S2"]["by_pitch"]["8.64"]["cells0and2_support"][:2] == [331, 757]
                      and committed_score["S2"]["by_pitch"]["9.362"]["cells0and2_support"][:2] == [243, 762])
    layers = {lay: tally(lay, None) for lay in LAYERS}
    layer_scores = {lay: RB.short(v2b.score_v2_schedule_stop_rules(rows, candidate_col=f"{lay}_verdict")) for lay in LAYERS}  # no guard added: what a guard on this layer starts from
    named = plan["operating_points"]
    result: dict[str, Any] = {}
    n_col = 0
    for label, op in named.items():
        result[label] = {"name": op["name"], "cuts": op["cuts"], "forms": {}}
        for base, _ in BASES:
            for form in FORMS:
                flags = {id(r): keeps(op, form, r) for r in rows if r[f"{base}_verdict"] in DECISIONS}
                col = f"sg{n_col}_verdict"
                n_col += 1
                for r in rows:
                    r[col] = r[f"{base}_verdict"] if (r[f"{base}_verdict"] in DECISIONS and flags[id(r)]) else "ABSTAIN"
                result[label]["forms"][f"{base}|{form}"] = {"stop_rules": RB.short(v2b.score_v2_schedule_stop_rules(rows, candidate_col=col)), "by_cell": tally(base, flags)}

    # the regression rows of Decision 40
    by_key = {r["_k"]: r for r in rows}
    shown = ("st_dint", "drift_excess_um_per_vx", "sd_dint", "st_free_d0_vx", "pl25_d0_vx", "pl25_g_um_per_vx", "w_drift_um_per_vx", "x_usable")
    regression = []
    for parent, family, pitch, cell, j, what in REGRESSION_ROWS:
        r = by_key[(parent, family, pitch, cell, j)]
        d, dp = derived.get(r["_k"]), derived.get(r["_partner"]["_k"])
        regression.append({"parent_idx": parent, "family": family, "pitch_um": pitch, "cell": cell, "observation": j, "what": what, "direction": r["direction"], "subcase_label": r["subcase_label"], "volume_sha256_16": r["volume_sha256_16"],
                           "verdicts": {lay: r[f"{lay}_verdict"] for lay in LAYERS}, "committed_lag_ratios": [r["drop1_lagc_ratio"], r["drop2_lagc_ratio"]],
                           "statistics": None if d is None else {k: d.get(k) for k in shown}, "statistics_of_the_other_direction": None if dp is None else {k: dp.get(k) for k in shown},
                           "guard_passes": {label: guard(op, r) for label, op in named.items()}, "guard_passes_in_the_other_direction": {label: guard(op, r["_partner"]) for label, op in named.items()}})

    # every operating point of the selection whose statistic is formed here: light counts, no scorer
    sel = json.loads((HERE / "n17_partd_selected.json").read_text(encoding="utf-8"))
    every = []
    for op in sel["operating_points"]:
        if any(stat in ARM_STATISTICS for stat, _ in cand[op["candidate"]]):
            continue
        rec: dict[str, Any] = {"name": op["name"], "candidate": op["candidate"], "level": op["level"], "cut_population": op["cut_population"], "cuts": op["cuts"]}
        for form in FORMS:
            t = tally("x11g", {id(r): keeps(op, form, r) for r in rows if r["x11g_verdict"] in DECISIONS})
            rec[form] = {"cell_14_false_kept": t.get("14", {}).get("false_kept", 0), "cell_14_parents_with_a_false_decision_kept": len(t.get("14", {}).get("parents_with_a_false_decision_kept", [])),
                         "right_kept_[k,n]": [t["all"]["right_kept"], t["all"]["right"]],
                         "right_kept_by_cell_[k,n]": {c: [t[c]["right_kept"], t[c]["right"]] for c in ("0", "2", "3", "15", "16", "19") if c in t}}
        every.append(rec)

    # the expectations
    pf = {fam: result[f"primary of the freeze, {fam}"] for fam in ("all_shares", "shares_0p50_to_0p80")}
    g1 = all(not reg["guard_passes"][f"primary of the freeze, {fam}"] for reg in regression for fam in pf)
    c14 = {fam: pf[fam]["forms"]["x11g|one"]["by_cell"].get("14", {"false_kept": 0, "parents_with_a_false_decision_kept": []}) for fam in pf}
    g2 = all(c14[fam]["false_kept"] <= 6 and len(c14[fam]["parents_with_a_false_decision_kept"]) <= 2 for fam in pf)
    a1, a2 = pf["all_shares"]["forms"]["x11g|one"]["by_cell"]["all"], pf["all_shares"]["forms"]["x11g|guard2"]["by_cell"]["all"]
    g3 = a1["right_kept"] >= 0.80 * a1["right"]
    g4 = all(pf[fam]["forms"]["x11g|one"]["stop_rules"]["S2"]["primary_status"] == "MET" for fam in pf)
    g5 = a2["right_kept"] >= 0.95 * a1["right_kept"]
    expectations = [{"id": k, "expectation": plan["expectations"][k], "held": bool(h), "numbers": n} for k, h, n in (
        ("G1", g1, {reg["what"] + f", parent {reg['parent_idx']}, observation {reg['observation']}": reg["guard_passes"] for reg in regression}),
        ("G2", g2, {fam: [c14[fam]["false_kept"], c14[fam].get("false", 0), len(c14[fam]["parents_with_a_false_decision_kept"])] for fam in pf}),
        ("G3", g3, {"right_decisions_of_x11g_kept_[k,n]": [a1["right_kept"], a1["right"]], "kept_by_the_lag_test_[k,n]": [layers["x13c"]["all"]["right"], layers["x11g"]["all"]["right"]]}),
        ("G4", g4, {fam: {"status": pf[fam]["forms"]["x11g|one"]["stop_rules"]["S2"]["primary_status"],
                          "by_pitch": {p: [v["cells0and2_support"], v["cell3_veto"]] for p, v in pf[fam]["forms"]["x11g|one"]["stop_rules"]["S2"]["by_pitch"].items()}} for fam in pf}),
        ("G5", g5, {"right_kept_guard2_[k,n of form one]": [a2["right_kept"], a1["right_kept"]]}))]

    # the statistics on file
    for r in stat_rows:
        r.setdefault("sep_00_vx", None)
    S3.write_table(stat_rows, STATS, STATS_SCHEMA)
    STATS_SCHEMA.write_bytes(STATS_SCHEMA.read_bytes().replace(b"\r\n", b"\n"))
    ledger = {"what": "Note 017: run ledger of the regression check on seen rows of Stage 3 (1069700|10697005; a replay, nothing new drawn). 0.00 CU.", "slots": len(units), "observations_rebuilt": sum(u["observations"] for u in units),
              "observations_that_differ_from_the_stage": differing, "slots_with_a_differing_observation": slots_differing, "volume_directions_computed": len(stat_rows),
              "volume_directions_whose_station_lags_raised": sum(len(u["station_lags_raised"]) for u in units), "the_errors_raised": dict(Counter(e["error"][:120] for u in units for e in u["station_lags_raised"]).most_common(8)),
              "volume_directions_not_derived": not_derived, "volume_directions_without_a_full_stack": sum(1 for r in stat_rows if r.get("st_free_p") is None),
              "volume_directions_with_more_than_one_station_input": sum(1 for v in Counter((r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["volume_sha256_16"], r["direction"]) for r in stat_rows).values() if v > 1),
              "resolved_backend": sorted({b for u in units for b in u["resolved_backend"]}), "core_seconds": {"build": round(sum(u["seconds_build"] for u in units), 1), "station_lags": round(sum(u["seconds_station_lags"] for u in units), 1)},
              "table": {STATS.name: {"rows": len(stat_rows), "sha256": sha(STATS)}}, "plan_sha256": sha(PLAN), "script_sha256": sha(Path(__file__)), "written_utc": utc()}
    write_json(LEDGER, ledger)
    out = {"what": "Note 017, for the Part H proposal: operating points of Part D as the guard on the SEEN rows of Stage 3 (1069700|10697005, all 64 parents), read by the committed scorer. The worlds are rebuilt and checked against "
                   "the stage's digests; nothing new is drawn; the verdicts are the committed ones, made with the full null. Cut-points are those of the first half of Part D. Outside the freeze, on seen worlds: a regression "
                   "check in the sense of Decision 40, no bar, nothing is selected by it. 0.00 CU.",
           "plan_sha256": sha(PLAN), "plan_written_utc": plan["written_utc"], "script_sha256": sha(Path(__file__)), "script_is_the_one_the_plan_names": bool(sha(Path(__file__)) == plan["script_sha256"]),
           "rows": len(rows), "parents_in_the_rows": len({r["parent_idx"] for r in rows}), "the_committed_reading_is_reproduced": reproduced, "builder_sha256": sha(Path(v2b.__file__)),
           "builder_is_the_one_of_note_016": bool(sha(Path(v2b.__file__)) == RB.BUILDER_SHA256_OF_NOTE_016), "run_ledger_sha256": sha(LEDGER), "observations_that_differ_from_the_stage": differing,
           "forms": plan["forms"], "bases": plan["bases"], "layers_as_committed": layers, "stop_rules_as_committed": committed_score, "stop_rules_of_each_layer_with_no_guard_added": layer_scores, "operating_points": result, "regression_rows": regression,
           "expectations": expectations, "expectations_[id,held]": [[e["id"], e["held"]] for e in expectations], "every_operating_point_formed_here_on_x11g": every, "written_utc": utc()}
    write_json(OUT, out)
    print("rows", len(rows), "| slots", len(units), "| differing observations", differing, "| volume-directions", len(stat_rows), "| raised", ledger["volume_directions_whose_station_lags_raised"], "| committed reading reproduced:", reproduced)
    for lay in LAYERS:
        a = layers[lay]["all"]
        print(f"{lay:14s} decisions {a['decisions']} right {a['right']} false {a['false']} in {a['parents_with_a_false_decision']} parents")
    for label, res in result.items():
        for key, f in res["forms"].items():
            s, a = f["stop_rules"], f["by_cell"]["all"]
            s2 = s["S2"]["by_pitch"]
            print(f"{label[:44]:44s} {key:22s} S1 {s['S1']['false_decision_rows']} rows in {s['S1']['parents_with_false_decision']} parents | right kept {a['right_kept']}/{a['right']} | S2 "
                  + " ; ".join(f"{k}: {v['cells0and2_support'][2]} / {v['cell3_veto'][2]}" for k, v in s2.items()) + f" | {s['S2']['primary_status']}, sub-floor {s['S2']['correlated_subfloor_status']} | S2c {s['S2c']['status']} | all {s['all_stop_rules_met']}")
    print("expectations:", out["expectations_[id,held]"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("drytest", "plan", "run", "analyse"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cells", type=int, nargs="*", default=None)
    a = ap.parse_args()
    if a.workers > 7:
        raise SystemExit("at most 7 workers on this machine")
    if a.part == "drytest":
        part_drytest()
    elif a.part == "plan":
        part_plan()
    elif a.part == "run":
        part_run(a.workers, a.cells)
    else:
        part_analyse()


if __name__ == "__main__":
    main()
