"""Reproduce the committed Round 10.10 proposal-crossed table with the untouched verifier (`0.00 CU`, CPU only).

WHAT
The committed table `reports/round10_10_registration/round10_10_proposal_crossed_rows.csv` (11,040 rows, 28
columns) is the output of two committed worker functions: `_flat_world_worker_1010(j)` for the eight flat toy
worlds and `_curved_parent_worker_1010(p)` for the four curved parents.  In the first round the verifier file
was not in the checkout, so I could verify the pack's digests and replay only the 2,880 rows that need no
verifier texture.  With the pinned verifier present, this script calls the two committed functions UNCHANGED on
this machine and compares every committed column of every row.

It is a deterministic re-execution of committed, already exposed development worlds (entropy root `1060000`).
No new random number is drawn, nothing is selected or tuned, and the reserved roots `1070000` and `1080000`
appear nowhere.  Nothing is written outside this directory.  Finished tasks are kept in `repro_parts/`, so an
interrupted run resumes.

    python -B -W error::RuntimeWarning pinned_reproduce_committed_table.py --workers 1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402  (frozen harness; puts the first-round directory and `src/` on sys.path)

G = C.G
PARTS = HERE / "repro_parts"
COMMITTED_CSV = G.REPO_ROOT / "reports" / "round10_10_registration" / "round10_10_proposal_crossed_rows.csv"
NUMERIC_COLS = ("pitch_um", "proposal_signed_um", "true_median_error_um", "error_estimate_um", "error_ci_low_um", "error_ci_high_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um")
TASKS = [f"flat_w{j:02d}" for j in range(8)] + [f"curved_p{p}" for p in range(4)]


def _fmt(v: Any) -> str:
    """What `csv.DictWriter` writes for a value: `''` for None, `str(v)` otherwise."""
    return "" if v is None else str(v)


def run_task(task: str) -> dict[str, Any]:
    rt = G.assert_governed_runtime()
    from vesuvius_lab.round10_10_registration import FROZEN_N_NULL_10_10, _curved_parent_worker_1010, _flat_world_worker_1010

    t0 = time.time()
    if task.startswith("flat_w"):
        rows, _hashes = _flat_world_worker_1010((int(task[len("flat_w"):]), int(FROZEN_N_NULL_10_10)))
    else:
        rows, _pinch, _intended = _curved_parent_worker_1010((int(task[len("curved_p"):]), int(FROZEN_N_NULL_10_10)))
    return {"task": task, "n_null": int(FROZEN_N_NULL_10_10), "elapsed_s": round(time.time() - t0, 1), "runtime": rt,
            "rows": [{k: _fmt(v) for k, v in r.items()} for r in rows]}


def compare(parts: list[dict[str, Any]]) -> dict[str, Any]:
    with COMMITTED_CSV.open("r", encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        cols = list(rd.fieldnames or [])
        committed = list(rd)
    key = lambda r: (r["block"], r["case_id"], r["method"])  # noqa: E731
    ref = {key(r): r for r in committed}
    assert len(ref) == len(committed), "committed keys are not unique"
    mine_rows = [r for p in parts for r in p["rows"]]
    mine = {key(r): r for r in mine_rows}
    assert len(mine) == len(mine_rows), "reproduced keys are not unique"
    only_ref, only_mine = sorted(set(ref) - set(mine)), sorted(set(mine) - set(ref))
    n_all_exact = n_all_num = n_verdict = n_reason = n_vol = 0
    max_d = 0.0
    col_bad: Counter = Counter()
    by_block: dict[str, Counter] = {}
    by_method: dict[str, Counter] = {}
    mism: list[dict[str, Any]] = []
    for k, r in ref.items():
        m = mine.get(k)
        if m is None:
            continue
        assert set(m.keys()) <= set(cols), "the reproduction has a column that the committed table lacks"
        m = {c: m.get(c, "") for c in cols}  # `csv.DictWriter` writes '' for a key that a row does not carry
        bad_exact = [c for c in cols if m[c] != r[c]]
        bad_num = []
        for c in bad_exact:
            if c in NUMERIC_COLS and m[c] != "" and r[c] != "":
                d = abs(float(m[c]) - float(r[c]))
                max_d = max(max_d, d)
                if d > 1e-9 * max(1.0, abs(float(r[c]))):
                    bad_num.append(c)
            else:
                bad_num.append(c)
        for c in bad_exact:
            col_bad[c] += 1
        n_all_exact += int(not bad_exact)
        n_all_num += int(not bad_num)
        n_verdict += int(m["verdict"] == r["verdict"])
        n_reason += int(m["reason"] == r["reason"])
        n_vol += int(m["volume_sha256"] == r["volume_sha256"])
        for name, grp in ((r["block"], by_block), (r["method"], by_method)):
            b = grp.setdefault(name, Counter())
            b["rows"] += 1
            b["all_28_columns_identical"] += int(not bad_exact)
            b["verdict_identical"] += int(m["verdict"] == r["verdict"])
        if bad_exact and len(mism) < 40:
            mism.append({"case_id": r["case_id"], "method": r["method"], "columns": {c: {"committed": r[c], "reproduced": m[c]} for c in bad_exact}})
    n_cmp = len(set(ref) & set(mine))
    vols_ref = {(r["parent_source_id"], r["material"]): r["volume_sha256"] for r in committed}
    vols_mine = {(r["parent_source_id"], r["material"]): r["volume_sha256"] for r in mine_rows}
    return {
        "committed_rows": len(committed), "committed_columns": len(cols), "reproduced_rows": len(mine_rows), "rows_compared": n_cmp,
        "rows_only_in_committed": len(only_ref), "rows_only_in_reproduction": len(only_mine),
        "rows_with_all_28_columns_string_identical": n_all_exact,
        "rows_identical_allowing_1e-9_relative_on_numeric_columns": n_all_num,
        "rows_with_identical_verdict": n_verdict, "rows_with_identical_reason": n_reason, "rows_with_identical_volume_sha256": n_vol,
        "volumes_parent_x_material": {"committed": len(vols_ref), "reproduced": len(vols_mine), "identical_sha256": sum(1 for k, v in vols_ref.items() if vols_mine.get(k) == v)},
        "max_abs_difference_on_numeric_columns": max_d if math.isfinite(max_d) else None,
        "columns_with_any_string_difference": dict(col_bad),
        "by_block": {k: dict(v) for k, v in sorted(by_block.items())}, "by_method": {k: dict(v) for k, v in sorted(by_method.items())},
        "first_mismatches": mism, "examples_only_in_committed": [list(k) for k in only_ref[:5]], "examples_only_in_reproduction": [list(k) for k in only_mine[:5]],
    }


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tasks", nargs="*", default=None, help="subset of tasks (default: all twelve)")
    a = ap.parse_args()
    import rerun_with_pinned_verifier as R  # frozen; importing it runs nothing

    vs = R.verifier_state()
    if not vs["pinned"]:
        print("REFUSING TO RUN: verifier state", vs)
        return 3
    PARTS.mkdir(exist_ok=True)
    tasks = [t for t in TASKS if a.tasks is None or t in set(a.tasks)]
    todo = [t for t in tasks if not (PARTS / f"{t}.json").exists()]
    print(f"{len(tasks) - len(todo)} of {len(tasks)} tasks already done; running {todo} with {a.workers} worker(s)", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
            futs = {ex.submit(run_task, t): t for t in todo}
            for fut in as_completed(futs):
                res = fut.result()
                G.write_json(PARTS / f"{res['task']}.json", res)
                print(f"  {res['task']}: {len(res['rows'])} rows in {res['elapsed_s']} s", flush=True)
    parts = [json.loads((PARTS / f"{t}.json").read_text(encoding="utf-8")) for t in tasks if (PARTS / f"{t}.json").exists()]
    cmp = compare(parts)
    complete = len(parts) == len(TASKS)
    out = {
        "probe": "pinned_reproduce_committed_table (committed worker functions re-executed unchanged; no new random draws)",
        "runtime": rt, "verifier": vs, "committed_table": "reports/round10_10_registration/round10_10_proposal_crossed_rows.csv", "committed_table_sha256": G.sha256_file(COMMITTED_CSV),
        "seed_policy": "read-only re-execution of committed development entropy (root 1060000); no new draws; 1070000 and 1080000 untouched",
        "tasks_done": [p["task"] for p in parts], "all_twelve_tasks_done": complete, "elapsed_s_by_task": {p["task"]: p["elapsed_s"] for p in parts},
        "sum_elapsed_s": round(sum(float(p["elapsed_s"]) for p in parts), 1), "n_null": sorted({p["n_null"] for p in parts}),
        "comparison": cmp,
    }
    sha = G.write_json(HERE / "pinned_reproduce_committed_table.json", out)
    print(json.dumps({k: cmp[k] for k in ("committed_rows", "reproduced_rows", "rows_compared", "rows_with_all_28_columns_string_identical", "rows_identical_allowing_1e-9_relative_on_numeric_columns",
                                         "rows_with_identical_verdict", "rows_with_identical_volume_sha256", "max_abs_difference_on_numeric_columns", "columns_with_any_string_difference")}))
    print("all twelve tasks done:", complete, "| pinned_reproduce_committed_table.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
