"""Note 015, Stage 3b: the other 48 parents of Schedule B on the rehearsal root (`0.00 CU`, local CPU).

A REHEARSAL ON DEV WORLDS.  Root 1069700, namespace 10697005: the namespace under which Stage 3a drew its 16 parents,
so that the 64 parents are Schedule B under one namespace (Note 014, Decision 29).  The reserved roots 1070000 and
1080000 are refused in every position.  Nothing here is a validation result and no hold changes with it.

Every unit runs through the worker of the frozen Stage 3a driver, `n13_stage3a.unit`, which is not changed: the same
builder call, the same arm arguments, the same backend name, the same row.  That worker refuses any parent outside the
Stage 3a fraction, as it should.  Here, in the worker process only, its guard is replaced by the guard of this file,
which

    refuses a reserved root in any position, and any root or namespace but 1069700 and 10697005;
    allows a parent of Stage 3b only when the Stage 3b design freeze exists, its design digest is the one the task
        carries and the one this file computes, and the modules and the accelerator binary are the ones it pins;
    allows a parent of Stage 3a only for the three units of the self-test (worlds Stage 3a has built), and then hands
        the decision to the frozen guard.

No file of Stage 3a is changed.  The 48 parents are the three other cosets of the relation I = ABCE = ABDF = CDEF; each
is as balanced as the fraction Stage 3a drew.  The units run coset by coset (blocks B1, B2, B3), and the row table is
written as one file per block with one schema.

    python -B -W error::RuntimeWarning n15_stage3b.py --part design               # arithmetic; no world, no random number
    python -B -W error::RuntimeWarning n15_stage3b.py --part selftest --workers 3 # three seen units of Stage 3a through this path
    python -B -W error::RuntimeWarning n15_stage3b.py --part freeze               # written once, before any world of Stage 3b
    python -B -W error::RuntimeWarning n15_stage3b.py --part run --workers 7      # the 384 units, resumable unit by unit

The reading of the stage is not in this file: see `n15_stage3b_rules.py` (fixed before the draw) and the analysis
script, whose digest is recorded before the last unit is on disk.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver of Stage 3a: its worker, constants and table reader; the file is not changed)

STEM = "n15_stage3b"
FROZEN_DRIVER_SHA256 = "b2ec6418aa9d3ad15cde88343c51fccae0a8315e35131bb65fc6f16a130e2bb9"  # n13_stage3a.py as Stage 3a ran it
BLOCKS = {"B1": (0, 1), "B2": (1, 0), "B3": (1, 1)}   # parity of the factor levels over the generator words ABCE and ABDF; (0, 0) is Stage 3a
SELFTEST_UNITS = ((0, S.F3, 8.640), (53, S.F5, 8.640), (63, S.F5, 9.362))  # seen worlds: most signed decisions; most routed calls; correlated noise, half way, ribbed
SECONDS = ("seconds_build_slot", "seconds_evaluation")


# ---------------------------------------------------------------------------------------------------------------------
# the 48 parents
# ---------------------------------------------------------------------------------------------------------------------
def coset(parent: int) -> tuple[int, int]:
    return tuple(sum(S.bit(parent, f) for f in w) % 2 for w in S.GENERATOR_WORDS)  # type: ignore[return-value]


def block_of(parent: int) -> str:
    c = coset(parent)
    return "A" if c == (0, 0) else next(lab for lab, v in BLOCKS.items() if v == c)


def block_parents(label: str) -> tuple[int, ...]:
    return tuple(p for p in range(64) if coset(p) == BLOCKS[label])


def stage3b_parents() -> tuple[int, ...]:
    return tuple(p for lab in BLOCKS for p in block_parents(lab))


def design_block() -> dict[str, Any]:
    """The design of Stage 3a with the other 48 parents.  Its digest is what the guard compares."""
    d = dict(S.design_block())
    d["stage"] = "3b"
    d["parents"] = list(stage3b_parents())
    d["coset_blocks"] = {lab: {"parity_over_the_generator_words": list(BLOCKS[lab]), "parents": list(block_parents(lab))} for lab in BLOCKS}
    d["unit_of_work"] = "one (parent, family, pitch) block: 384 units, run block B1, then B2, then B3"
    d["worker"] = "n13_stage3a.unit, the worker of Stage 3a, unchanged"
    d["worker_file_sha256"] = FROZEN_DRIVER_SHA256
    d["stage_3a_design_digest"] = S.design_digest()
    d["if_a_unit_does_not_resolve_to_rust"] = "the unit is refused and nothing of it is recorded; the stage is then not complete"
    d["differs_from_the_stage_3a_design_in"] = "the parents and the number of units, and the keys added here; every argument of the builder and of the arm is the one Stage 3a used"
    return d


def design_digest() -> str:
    return S.sha(json.dumps(design_block(), sort_keys=True).encode("utf-8"))


def freeze_path() -> Path:
    return HERE / f"{STEM}_design_freeze.json"


def design_checks() -> dict[str, Any]:
    """Arithmetic only: no world is built and no random number is drawn."""
    from vesuvius_lab import round10_11_v2_builder as v2b

    sched = v2b.build_validation_schedule_v2_schedule_b()
    par = stage3b_parents()
    seen = S.fraction_parents()
    claims: list[dict[str, Any]] = []
    claims.append({"claim": "the frozen driver of Stage 3a is the file Stage 3a ran (its digest is the one in the stage's unit record)",
                   "ok": bool(S.file_sha(N13 / "n13_stage3a.py") == FROZEN_DRIVER_SHA256 == json.loads((N13 / "n13_stage3a_units.json").read_text(encoding="utf-8"))["script_sha256"])})
    claims.append({"claim": "the 48 parents are the 64 parents of the builder's schedule less the 16 of Stage 3a, in three blocks of 16 that share no parent",
                   "ok": bool(len(sched) == 64 and sorted(par) == sorted(set(range(64)) - set(seen)) and len(set(par)) == 48 and all(len(block_parents(lab)) == 16 for lab in BLOCKS)
                              and len(set().union(*(set(block_parents(lab)) for lab in BLOCKS))) == 48), "blocks": {lab: list(block_parents(lab)) for lab in BLOCKS}})

    def balance(ps: Sequence[int]) -> tuple[list[int], list[int], list[int]]:
        one = sorted({n for f in S.FACTORS for n in Counter(S.bit(p, f) for p in ps).values()})
        two = sorted({n for a, b in itertools.combinations(S.FACTORS, 2) for n in Counter((S.bit(p, a), S.bit(p, b)) for p in ps).values()})
        three = sorted({n for a, b, c in itertools.combinations(S.FACTORS, 3) for n in Counter((S.bit(p, a), S.bit(p, b), S.bit(p, c)) for p in ps).values()})
        return one, two, three

    def full(ps: Sequence[int]) -> bool:
        return (all(len(Counter(S.bit(p, f) for p in ps)) == 2 for f in S.FACTORS) and all(len(Counter((S.bit(p, a), S.bit(p, b)) for p in ps)) == 4 for a, b in itertools.combinations(S.FACTORS, 2))
                and all(len(Counter((S.bit(p, a), S.bit(p, b), S.bit(p, c)) for p in ps)) == 8 for a, b, c in itertools.combinations(S.FACTORS, 3)))

    per_block = {lab: balance(block_parents(lab)) for lab in BLOCKS}
    claims.append({"claim": "in each block every factor is at each level in 8 parents, every pair of factors at each of its four level pairs in 4, and every three factors at each of their eight level triples in 2: each block is as balanced as Stage 3a",
                   "ok": bool(all(v == ([8], [4], [2]) and full(block_parents(lab)) for lab, v in per_block.items()))})
    claims.append({"claim": "over the 48 parents every factor is at each level in 24 parents, every pair at each level pair in 12, every three at each level triple in 6; so 24 parents carry each noise model and 12 each noise model with each lattice position",
                   "ok": bool(balance(par) == ([24], [12], [6]) and full(par))})
    claims.append({"claim": "the 16 parents of Stage 3a and the 48 of Stage 3b together are the 64 parents of Schedule B, each once", "ok": bool(sorted(tuple(seen) + tuple(par)) == list(range(64)))})
    fam_cells = {fam: [int(c["cell"]) for c in v2b.cells_for_family_v2(fam)] for fam in S.FAMILIES}
    per_fam = {fam: sum(int(c["obs_per_pitch"]) for c in v2b.cells_for_family_v2(fam)) for fam in S.FAMILIES}

    def tuples_of(ps: Sequence[int]) -> set[tuple]:
        out = set()
        for p in ps:
            for fam in S.FAMILIES:
                fi = int(v2b.FAMILY_INDEX_V2[fam])
                out.add((S.ROOT, S.NS_STAGE3A, p, 9000 + fi))
                for c in fam_cells[fam]:
                    for pi in range(2):
                        out.add((S.ROOT, S.NS_STAGE3A, p, 1000 * fi + 10 * c + pi))
        return out

    t3b, t3a = tuples_of(par), tuples_of(seen)
    claims.append({"claim": "the stage's entropy tuples are distinct (48 x (4 + 148) = 7,296), all under root 1069700 and namespace 10697005, none is a tuple of Stage 3a, and no reserved value is in any position",
                   "ok": bool(len(t3b) == 48 * (4 + 148) and not (t3b & t3a) and all(t[0] == S.ROOT and t[1] == S.NS_STAGE3A and not (set(t) & set(S.RESERVED)) for t in t3b)), "tuples": len(t3b)})
    claims.append({"claim": "the stage holds 384 units and 47,040 directed observations (980 a parent)", "ok": bool(len(tasks("x")) == 384 and 48 * 2 * sum(per_fam.values()) == 47040 and len({S.key_of(t) for t in tasks("x")}) == 384)})
    d = design_block()
    same_as_3a = {k: d[k] == S.design_block()[k] for k in S.design_block() if k not in ("parents", "unit_of_work")}
    claims.append({"claim": "every key of the Stage 3a design but the parents and the unit count is unchanged in the Stage 3b design (builder call, arm arguments, backend, floors, scorer)", "ok": bool(all(same_as_3a.values())), "keys": sorted(same_as_3a)})
    levels = {name: tuple(lv) for name, lv in v2b.NUISANCE_FACTORS_V2}
    return {"parents": list(par), "blocks": {lab: list(block_parents(lab)) for lab in BLOCKS}, "parent_levels": {str(p): {f: sched[p][f] for f in S.FACTORS} for p in par}, "factor_levels": {f: list(levels[f]) for f in S.FACTORS},
            "parents_by_noise_model_and_lattice_position": {f"{levels['noise_model'][n]}|{levels['lattice_position'][a]}": [p for p in sorted(par) if S.bit(p, "noise_model") == n and S.bit(p, "lattice_position") == a] for n in (0, 1) for a in (0, 1)},
            "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims))}


# ---------------------------------------------------------------------------------------------------------------------
# the guard and the worker
# ---------------------------------------------------------------------------------------------------------------------
def guard(root: int, ns: int, parent: int, family: str, pitch: float, cells: Optional[Sequence[int]], obs_slice: Optional[Sequence[int]], freeze_digest: Optional[str]) -> None:
    """The only worlds this file may build: the 48 parents of the frozen Stage 3b, and three seen units of Stage 3a for the self-test."""
    if set((int(root), int(ns), int(parent))) & set(S.RESERVED):
        raise RuntimeError("a reserved validation root is never instantiated on dev")
    if (int(root), int(ns)) != (S.ROOT, S.NS_STAGE3A):
        raise RuntimeError(f"root {root} and namespace {ns} are not ones this file may build")
    if int(parent) in S.fraction_parents():
        if not any(int(parent) == p and family == f and abs(float(pitch) - x) < 1e-9 for p, f, x in SELFTEST_UNITS):
            raise RuntimeError("of Stage 3a only the three units of the self-test are built again here")
        frozen = S._n15_frozen_guard if getattr(S, "_n15_guard_installed", False) else S.assert_allowed
        frozen(root, ns, parent, family, pitch, cells, obs_slice, freeze_digest)  # the guard of Stage 3a decides: its freeze, its digest, whole units only
        return
    fp = freeze_path()
    if not fp.exists():
        raise RuntimeError("no world of Stage 3b is built before its design freeze is written")
    fz = json.loads(fp.read_text(encoding="utf-8"))
    if not (fz["design_digest"] == design_digest() == freeze_digest):
        raise RuntimeError("the design differs from the frozen design")
    if fz["module_sha256"] != S.module_digests():
        raise RuntimeError("a module or the accelerator binary differs from the one the freeze pins")
    if int(parent) not in stage3b_parents() or family not in S.FAMILIES or not any(abs(float(pitch) - p) < 1e-9 for p in S.PITCHES) or cells is not None or obs_slice is not None:
        raise RuntimeError("not a unit of the frozen stage")


def install_guard() -> None:
    """In this process only: the frozen worker looks its guard up by name at call time, so the name is pointed at the guard above.  No file is changed."""
    if not getattr(S, "_n15_guard_installed", False):
        S._n15_frozen_guard = S.assert_allowed
        S.assert_allowed = guard
        S._n15_guard_installed = True


def worker(task: tuple) -> dict[str, Any]:
    install_guard()
    res = S.unit(task)
    if any(b != S.MUST_RESOLVE_TO for b in res["resolved_backend"]):
        raise RuntimeError(f"the backend resolved to {res['resolved_backend']}, not {S.MUST_RESOLVE_TO}: the unit is refused")
    return res


def tasks(digest: str) -> list[tuple]:
    return [(S.ROOT, S.NS_STAGE3A, p, fam, pitch, None, None, digest) for lab in BLOCKS for p in block_parents(lab) for fam in S.FAMILIES for pitch in S.PITCHES]


# ---------------------------------------------------------------------------------------------------------------------
# the row table: one file per block, one schema
# ---------------------------------------------------------------------------------------------------------------------
def rows_path(label: str) -> Path:
    return HERE / f"{STEM}_rows_{label}.csv"


def schema_path() -> Path:
    return HERE / f"{STEM}_rows_schema.json"


def _write_one(rows: list[dict[str, Any]], cols: list[str], schema: dict[str, str], path: Path) -> None:
    """One file, cell for cell as `write_table` of the frozen driver writes it."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            out = []
            for c in cols:
                v = r.get(c)
                if v is None:
                    out.append("")
                elif schema[c] == "json":
                    out.append(json.dumps(v, sort_keys=True, default=S._default))
                elif schema[c] == "float":
                    out.append(repr(float(v)))
                else:
                    out.append(v)
            w.writerow(out)


def write_tables(rows: list[dict[str, Any]], paths: dict[str, Path], schema_file: Path) -> dict[str, str]:
    """`rows` in the order of `collect`; `paths` maps a block label to its file.  The schema is taken over all rows, so the files share it."""
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    schema = {c: S._tag([r.get(c) for r in rows]) for c in cols}
    schema_file.write_text(json.dumps({"what": "the type of every column of the row table; an empty field is None", "columns": schema}, indent=1) + "\n", encoding="utf-8", newline="\n")
    by_block: dict[str, list[dict[str, Any]]] = {lab: [] for lab in paths}
    for r in rows:
        by_block[block_of(r["parent_idx"])].append(r)
    for lab, path in paths.items():
        _write_one(by_block[lab], cols, schema, path)
        back = S.read_table(path, schema_file)
        assert len(back) == len(by_block[lab])
        for a, b in zip(by_block[lab], back):
            for c in cols:
                x, y = a.get(c), b[c]
                if schema[c] == "json" and x is not None:
                    x = json.loads(json.dumps(x, sort_keys=True, default=S._default))
                ok = (x == y) or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
                assert ok, f"the table does not read back as written: column {c}: {x!r} against {y!r}"
    return schema


def read_rows() -> list[dict[str, Any]]:
    """The 47,040 rows of Stage 3b, typed, in the order of `collect`."""
    rows: list[dict[str, Any]] = []
    for lab in BLOCKS:
        rows.extend(S.read_table(rows_path(lab), schema_path()))
    rows.sort(key=lambda r: (r["parent_idx"], S.FAMILIES.index(r["family"]), r["pitch_um"], r["cell"], r["obs_index_in_slot"]))
    return rows


def assemble(results: dict[str, Any], parts: Path, *, paths: dict[str, Path], schema_file: Path, record_file: Path, planned_rows: int, head: dict[str, Any]) -> dict[str, Any]:
    """The row table and the unit record from finished units.  The run and the self-test both end here."""
    finished = {k: json.loads((parts / f"{k}.json").read_text(encoding="utf-8"))["finished_utc"] for k in sorted(results)}
    rows, failures = S.collect(results)
    schema = write_tables(rows, paths, schema_file)
    units = {k: {kk: res[kk] for kk in ("resolved_backend", "seconds_build", "seconds_evaluation", "seconds_unit")} | {"rows": len(res["rows"]), "failures": len(res["failures"]), "finished_utc": finished[k]} for k, res in sorted(results.items())}
    doc = {**head, "first_unit_finished_utc": min(finished.values()), "last_unit_finished_utc": max(finished.values()), "units": units, "build_failures": failures, "rows": len(rows), "planned_rows": int(planned_rows),
           "columns": len(schema), "rows_sha256": {lab: S.file_sha(path) for lab, path in paths.items()}, "rows_by_block": dict(sorted(Counter(block_of(r["parent_idx"]) for r in rows).items())),
           "rows_schema_sha256": S.file_sha(schema_file)}
    record_file.write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    return doc


def provenance() -> dict[str, Any]:
    p = S.provenance()
    p.update({"script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "frozen_stage_3a_driver": "n13_stage3a.py", "frozen_stage_3a_driver_sha256": S.file_sha(N13 / "n13_stage3a.py")})
    return p


# ---------------------------------------------------------------------------------------------------------------------
# the parts
# ---------------------------------------------------------------------------------------------------------------------
def part_design() -> int:
    d = design_checks()
    doc = {"what": "Note 015, Stage 3b: the other 48 parents of Schedule B in three balanced blocks, checked by arithmetic. No world is built and no random number is drawn.", **provenance(), "design": design_block(),
           "design_digest": design_digest(), **d}
    (HERE / f"{STEM}_design_check.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for c in d["claims"]:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:260])
    print("blocks", d["blocks"], "| design digest", design_digest())
    return 0 if d["all_claims_hold"] else 1


def _refused(args: tuple) -> Optional[str]:
    try:
        guard(*args)
    except RuntimeError as exc:
        return str(exc)
    return None


def part_selftest(workers: int) -> int:
    """Seen worlds only: three units Stage 3a built are built again through this path and compared with the stage's rows.  Run before the freeze."""
    import gaal12_pool as P
    from n13_stage3a_replay import same
    from vesuvius_lab import round10_11_v2_builder as v2b

    if freeze_path().exists():
        print("the self-test is a check before the freeze; the freeze exists, so it is not run again")
        return 1
    install_guard()
    fz3a = json.loads(S.freeze_path().read_text(encoding="utf-8"))
    d3a, d3b = S.design_digest(), design_digest()
    new_parent = stage3b_parents()[0]
    cases = [
        ("a parent of Stage 3b before the Stage 3b freeze exists", (S.ROOT, S.NS_STAGE3A, new_parent, S.F3, 8.640, None, None, d3b), "before its design freeze"),
        ("the reserved root 1070000 as root", (1070000, S.NS_STAGE3A, new_parent, S.F3, 8.640, None, None, d3b), "reserved"),
        ("the reserved root 1080000 as namespace", (S.ROOT, 1080000, new_parent, S.F3, 8.640, None, None, d3b), "reserved"),
        ("the tests' namespace 10697099", (S.ROOT, S.NS_SEEN, 0, S.F4, 8.640, (14,), None, None), "not ones this file may build"),
        ("another root", (1069600, S.NS_STAGE3A, new_parent, S.F3, 8.640, None, None, d3b), "not ones this file may build"),
        ("a unit of Stage 3a that is not one of the three", (S.ROOT, S.NS_STAGE3A, 5, S.F3, 8.640, None, None, d3a), "only the three units"),
        ("a self-test unit cut to some of its observations", (S.ROOT, S.NS_STAGE3A, 0, S.F3, 8.640, None, (0, 1), d3a), "not a unit of the frozen stage"),
        ("a self-test unit with one cell only", (S.ROOT, S.NS_STAGE3A, 0, S.F3, 8.640, (0,), None, d3a), "not a unit of the frozen stage"),
        ("a self-test unit that carries the Stage 3b digest", (S.ROOT, S.NS_STAGE3A, 0, S.F3, 8.640, None, None, d3b), "differs from the frozen design"),
    ]
    got = [(label, _refused(args), want) for label, args, want in cases]
    try:
        worker((S.ROOT, S.NS_STAGE3A, new_parent, S.F3, 8.640, None, None, d3b))
        through_worker = None
    except RuntimeError as exc:
        through_worker = str(exc)
    claims: list[dict[str, Any]] = [
        {"claim": "the guard refuses, without building anything: a parent of Stage 3b before the freeze, either reserved root, another root or namespace, a unit of Stage 3a outside the three, a cut unit, and a unit with the wrong design digest",
         "ok": bool(all(msg is not None and want in msg for _, msg, want in got)), "cases": [{"case": label, "refused_with": msg} for label, msg, _ in got]},
        {"claim": "the frozen worker, with this guard in place, refuses a unit of Stage 3b before the freeze exists (called here in this process; it stops before the builder is called)",
         "ok": bool(through_worker is not None and "before its design freeze" in through_worker), "refused_with": through_worker},
        {"claim": "the modules and the accelerator binary are the ones the Stage 3a freeze pins, and the frozen driver is the file Stage 3a ran",
         "ok": bool(fz3a["module_sha256"] == S.module_digests() and S.file_sha(N13 / "n13_stage3a.py") == FROZEN_DRIVER_SHA256)},
    ]
    stage_rows = S.read_table(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")
    cols = [c for c in stage_rows[0].keys() if c not in SECONDS]
    by_key = {(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"]): r for r in stage_rows}
    stage_units = json.loads((N13 / "n13_stage3a_units.json").read_text(encoding="utf-8"))["units"]
    parts = HERE / f"{STEM}_selftest_parts"
    stamp = {"what": f"{STEM} selftest", "script": S.file_sha(HERE / f"{STEM}.py"), "modules": S.module_digests(), "stage_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv")}
    todo = [(S.ROOT, S.NS_STAGE3A, p, fam, pitch, None, None, d3a) for p, fam, pitch in SELFTEST_UNITS]
    results, failed, ledger = P.run_units(worker, todo, workers=min(int(workers), len(todo)), parts_dir=parts, key_fn=S.key_of, stamp=stamp, label="unit")
    if failed or len(results) != len(todo):
        print(f"NOT COMPLETE: {len(results)} of {len(todo)} units on disk; {len(failed)} failed in this invocation. Run the same command again to resume.")
        for f in failed:
            print("   ", f)
        return 2
    units = []
    tot = {"rows": 0, "cells_compared": 0, "cells_that_differ": 0, "columns_that_differ": Counter(), "first_differences": [], "rows_with_a_routed_call": 0, "routed_calls": 0, "signed_decisions_of_x13c": 0, "keys_not_in_the_stage_table": Counter()}
    for t in todo:
        res = results[S.key_of(t)]
        n_diff = 0
        for r in res["rows"]:
            st = by_key[(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"])]
            for k in r:
                if k not in st:
                    tot["keys_not_in_the_stage_table"][k] += 1
            for c in cols:
                tot["cells_compared"] += 1
                if not same(r.get(c), st[c]):
                    tot["cells_that_differ"] += 1
                    n_diff += 1
                    tot["columns_that_differ"][c] += 1
                    if len(tot["first_differences"]) < 30:
                        tot["first_differences"].append({"unit": S.key_of(t), "cell": r["cell"], "obs": r["obs_index_in_slot"], "column": c, "now": r.get(c), "stage": st[c]})
            tot["rows_with_a_routed_call"] += int(bool(st["psd_input_singular_routed_n"]))
            tot["routed_calls"] += int(st["psd_input_singular_routed_n"] or 0)
            tot["signed_decisions_of_x13c"] += int(st["x13c_verdict"] in S.DECIDED)
        tot["rows"] += len(res["rows"])
        su = stage_units[S.key_of(t)]
        units.append({"parent_idx": t[2], "family": t[3], "pitch_um": t[4], "rows": len(res["rows"]), "rows_in_the_stage": su["rows"], "build_failures": len(res["failures"]), "resolved_backend": res["resolved_backend"],
                      "cells_that_differ": n_diff, "seconds_unit_now": res["seconds_unit"], "seconds_unit_in_the_stage": su["seconds_unit"]})
    tot["columns_that_differ"], tot["keys_not_in_the_stage_table"] = dict(tot["columns_that_differ"]), dict(tot["keys_not_in_the_stage_table"])
    claims.append({"claim": "the three units ran whole on rust with no build failure and hold the rows they hold in the stage", "ok": bool(all(u["resolved_backend"] == [S.MUST_RESOLVE_TO] and u["build_failures"] == 0 and u["rows"] == u["rows_in_the_stage"] for u in units))})
    claims.append({"claim": "through this path the three units give the stage's rows in every column but the two columns of seconds, and no key the stage table lacks", "ok": bool(tot["cells_that_differ"] == 0 and not tot["keys_not_in_the_stage_table"]),
                   "rows": tot["rows"], "columns_compared": len(cols), "cells_compared": tot["cells_compared"], "cells_that_differ": tot["cells_that_differ"]})
    claims.append({"claim": "the rows compared hold routed envelope calls and signed decisions of x13c", "ok": bool(tot["routed_calls"] > 0 and tot["signed_decisions_of_x13c"] > 0), "routed_calls": tot["routed_calls"], "signed_decisions_of_x13c": tot["signed_decisions_of_x13c"]})
    # the table writer of this file against the frozen one, on these rows
    rows, _fail = S.collect(results)
    a_csv, a_sch, b_csv, b_sch = parts / "frozen_writer.csv", parts / "frozen_writer_schema.json", parts / "this_writer.csv", parts / "this_writer_schema.json"
    sch_a = S.write_table(rows, a_csv, a_sch)
    cols_all: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols_all:
                cols_all.append(k)
    sch_b = {c: S._tag([r.get(c) for r in rows]) for c in cols_all}
    _write_one(rows, cols_all, sch_b, b_csv)
    claims.append({"claim": "the table writer of this file writes the same bytes as the frozen writer on the same rows, with the same schema", "ok": bool(a_csv.read_bytes() == b_csv.read_bytes() and sch_a == sch_b), "rows": len(rows), "columns": len(cols_all)})
    paths = {"A": parts / "assembled_A.csv"}
    planned_three = sum(int(c["obs_per_pitch"]) for _p, fam, _x in SELFTEST_UNITS for c in v2b.cells_for_family_v2(fam))
    rec = assemble(results, parts, paths=paths, schema_file=parts / "assembled_schema.json", record_file=parts / "assembled_units.json", planned_rows=planned_three, head={"what": "self-test", "ledger": ledger})
    back = json.loads((parts / "assembled_units.json").read_text(encoding="utf-8"))
    claims.append({"claim": "the step that ends the run (row table by block, unit record) works on these three units: the file of the block reads back cell for cell and holds the frozen writer's bytes, and the record names every unit with its rows, seconds and finishing time",
                   "ok": bool(paths["A"].read_bytes() == a_csv.read_bytes() and rec["rows"] == rec["planned_rows"] == len(rows) and back["rows_by_block"] == {"A": len(rows)} and sorted(back["units"]) == sorted(S.key_of(t) for t in todo)
                              and all(u["rows"] > 0 and u["seconds_unit"] > 0 and u["finished_utc"] and u["resolved_backend"] == [S.MUST_RESOLVE_TO] for u in back["units"].values())
                              and back["rows_sha256"]["A"] == S.file_sha(paths["A"]) and back["first_unit_finished_utc"] <= back["last_unit_finished_utc"]), "rows": rec["rows"], "planned_rows": rec["planned_rows"]})
    doc = {"what": "Note 015, Stage 3b self-test: the guard, and three units Stage 3a built (seen worlds) built again through the Stage 3b path and compared with the stage's rows. No new entropy; nothing here is part of Stage 3b.",
           **provenance(), "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "new_entropy": False, "units": [list(u) for u in SELFTEST_UNITS]}, "stage_3a_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv"), "ledger": ledger,
           "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims)), "units": units, "totals": tot, "columns_not_compared": list(SECONDS), "design_digest_of_stage_3b_as_this_script_computes_it": d3b}
    (HERE / f"{STEM}_selftest.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    P.remove_parts(parts)
    for c in claims:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:260], "|", {k: v for k, v in c.items() if k not in ("claim", "ok", "cases")})
    for u in units:
        print("   ", u)
    return 0 if doc["all_claims_hold"] else 1


def part_run(workers: int) -> int:
    import gaal12_pool as P
    from vesuvius_lab import round10_11_v2_builder as v2b

    units_path = HERE / f"{STEM}_units.json"
    if units_path.exists():
        print("the stage is complete and is not run again:", units_path.name, "| sha256", S.file_sha(units_path))
        return 0
    fz = json.loads(freeze_path().read_text(encoding="utf-8"))
    assert fz["design_digest"] == design_digest(), "the design differs from the frozen design"
    assert fz["module_sha256"] == S.module_digests(), "a module or the accelerator binary changed since the freeze"
    assert fz["script_sha256"] == S.file_sha(HERE / f"{STEM}.py") and fz["frozen_stage_3a_driver_sha256"] == S.file_sha(N13 / "n13_stage3a.py") == FROZEN_DRIVER_SHA256, "this driver or the frozen driver changed since the freeze"
    parts = HERE / f"{STEM}_parts"
    stamp = {"what": "stage3b", "design_digest": fz["design_digest"], "modules": fz["module_sha256"], "freeze_sha256": S.file_sha(freeze_path())}
    todo = tasks(fz["design_digest"])
    assert len(todo) == 384
    results, failed, ledger = P.run_units(worker, todo, workers=workers, parts_dir=parts, key_fn=S.key_of, stamp=stamp, label="block")
    led_path = HERE / f"{STEM}_ledger.json"
    led = json.loads(led_path.read_text(encoding="utf-8")) if led_path.exists() else {"invocations": []}
    led["invocations"].append({**ledger, "units_failed": failed})
    led_path.write_text(json.dumps(led, indent=1) + "\n", encoding="utf-8", newline="\n")
    if failed or len(results) != len(todo):
        print(f"NOT COMPLETE: {len(results)} of {len(todo)} units on disk; {len(failed)} failed in this invocation. Run the same command again to resume.")
        return 2
    planned = {(p, fam, int(c["cell"]), pitch): int(c["obs_per_pitch"]) for p in stage3b_parents() for fam in S.FAMILIES for c in v2b.cells_for_family_v2(fam) for pitch in S.PITCHES}
    head = {"what": "Note 015, Stage 3b: the units as they ran. The reading is in the analysis written beside it.", **provenance(), "freeze_sha256": S.file_sha(freeze_path()), "freeze_written_utc": fz["written_utc"],
            "design_digest": fz["design_digest"], "ledger": led, "workers_last_invocation": workers}
    doc = assemble(results, parts, paths={lab: rows_path(lab) for lab in BLOCKS}, schema_file=schema_path(), record_file=units_path, planned_rows=int(sum(planned.values())), head=head)
    P.remove_parts(parts)
    print(f"complete: {doc['rows']} rows of {doc['planned_rows']} planned | build failures {len(doc['build_failures'])} | rows sha256 {doc['rows_sha256']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("design", "selftest", "freeze", "run"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    assert 1 <= a.workers <= 7, "at most seven workers on this machine"
    if a.part == "design":
        return part_design()
    if a.part == "selftest":
        return part_selftest(a.workers)
    if a.part == "freeze":
        import n15_stage3b_freeze as FZ  # the freeze text lives beside this script so that the driver stays short

        return FZ.write_freeze()
    return part_run(a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
