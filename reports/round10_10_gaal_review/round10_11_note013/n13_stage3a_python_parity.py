"""Note 013, after Stage 3a: three whole units of the stage once more in pure Python (`0.00 CU`, local CPU).

WRITTEN AFTER THE STAGE WAS READ.  NO NEW ENTROPY: the three units were built and evaluated by Stage 3a under the
accelerator (rehearsal root 1069700, namespace 10697005).  Here the frozen driver's own worker runs them again in pure
Python and every column of the row table is compared with the stage's.  The committed input-conditioned PSD routing is
part of the entry point on either backend.

How the backend is switched.  The frozen worker refuses any design whose digest differs from the frozen one, and the
backend name is part of that design, so the name is left alone (my first attempt renamed it and the worker refused all
three units, as it should).  In the worker process only, the accelerator's context manager is asked for `python`
whatever name it is given; with that name it patches no function in and yields `python`.  No file is changed.

Why these three.  Note 011 found the one difference between the backends on a ribbed row whose envelope call the old
assertion decided by rounding; Note 012 routes such calls on their input.  Stage 3a routed 15 calls on 9 rows.  The
three units hold 7 of those rows and 12 of the 15 calls:

    parent 53, ribbed family, 8.640 um     4 rows with routed calls (7 calls), cell 14
    parent 25, ribbed family, 9.362 um     2 rows with routed calls (4 calls), cell 14
    parent 25, faint family,  9.362 um     1 row with a routed call, cell 3, on which every layer signs a veto

EXPECTATION, written before this script ran: 0 cells differ in any column but the seconds and the name of the backend
(as on the 90 rows of Part R and on the Run F unit of the arm audit), and the routing counters are equal row by row.

    python -B -W error::RuntimeWarning n13_stage3a_python_parity.py --workers 3     # resumable, unit by unit
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver; the file is not changed)
from n13_stage3a_replay import same, stage_is_complete  # noqa: E402

STEM = "n13_stage3a_python_parity"
UNITS = ((53, S.F5, 8.640), (25, S.F5, 9.362), (25, S.F6, 9.362))
NOT_COMPARED = ("seconds_build_slot", "seconds_evaluation", "resolved_backend")
ROUTING = ("psd_input_singular_routed_n", "psd_backstop_exception_routed_n", "psd_committed_raised_n", "psd_fallback_used_n")


def worker(task: tuple) -> dict[str, Any]:
    parent, family, pitch = task
    stage_is_complete()
    if (int(parent), family, float(pitch)) not in {(p, f, x) for p, f, x in UNITS}:
        raise RuntimeError("not one of the three units of this check")
    from vesuvius_lab import round10_registration_accel as accel

    if not getattr(accel, "_n13_python_only", False):  # in this process only; nothing is written anywhere
        committed = accel.enable_round10_fast_hotpaths

        def python_only(*, backend: str = "auto", include_verifier_f3: bool = True):  # noqa: ARG001
            return committed(backend="python", include_verifier_f3=include_verifier_f3)

        accel.enable_round10_fast_hotpaths = python_only
        accel._n13_python_only = True
    fz = json.loads(S.freeze_path().read_text(encoding="utf-8"))
    return S.unit((S.ROOT, S.NS_STAGE3A, int(parent), family, float(pitch), None, None, fz["design_digest"]))


def key_of(task: tuple) -> str:
    parent, family, pitch = task
    return f"python_p{int(parent):02d}_{family.split('_')[0]}_{str(pitch).replace('.', 'p')}"


def main() -> int:
    import gaal12_pool as P

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    stage_is_complete()
    stage_rows = S.read_table(HERE / "n13_stage3a_rows.csv", HERE / "n13_stage3a_rows_schema.json")
    cols = [c for c in stage_rows[0].keys() if c not in NOT_COMPARED]
    by_key = {(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"]): r for r in stage_rows}
    stage_units = json.loads((HERE / "n13_stage3a_units.json").read_text(encoding="utf-8"))["units"]
    parts = HERE / f"{STEM}_parts"
    stamp = {"what": STEM, "script": S.file_sha(HERE / f"{STEM}.py"), "modules": S.module_digests(), "stage_rows_sha256": S.file_sha(HERE / "n13_stage3a_rows.csv"), "arm": S.ARM}
    tasks = [tuple(u) for u in UNITS]
    results, failed, ledger = P.run_units(worker, tasks, workers=a.workers, parts_dir=parts, key_fn=key_of, stamp=stamp, label="unit")
    if failed or len(results) != len(tasks):
        print(f"NOT COMPLETE: {len(results)} of {len(tasks)} units on disk; {len(failed)} failed in this invocation. Run the same command again to resume.")
        for f in failed:
            print("   ", f)
        return 2
    units = []
    tot = {"rows": 0, "cells_compared": 0, "cells_that_differ": 0, "columns_that_differ": Counter(), "first_differences": [], "rows_with_a_routed_call": 0, "routed_calls": 0, "rows_where_a_layer_signs": 0}
    for t in tasks:
        res = results[key_of(t)]
        n_diff = 0
        backends = sorted(set(res["resolved_backend"]))
        for r in res["rows"]:
            st = by_key[(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"])]
            assert st["resolved_backend"] == "rust" and r["resolved_backend"] == "python"
            for c in cols:
                tot["cells_compared"] += 1
                if not same(r.get(c), st[c]):
                    tot["cells_that_differ"] += 1
                    n_diff += 1
                    tot["columns_that_differ"][c] += 1
                    if len(tot["first_differences"]) < 30:
                        tot["first_differences"].append({"unit": key_of(t), "cell": r["cell"], "obs": r["obs_index_in_slot"], "column": c, "python": r.get(c), "rust": st[c]})
            tot["rows_with_a_routed_call"] += int(bool(st["psd_input_singular_routed_n"]))
            tot["routed_calls"] += int(st["psd_input_singular_routed_n"] or 0)
            tot["rows_where_a_layer_signs"] += int(any(st[c] in S.DECIDED for c in S.LAYERS))
        tot["rows"] += len(res["rows"])
        stage_u = stage_units[f"{S.NS_STAGE3A}_p{int(t[0]):02d}_{t[1].split('_')[0]}_{str(t[2]).replace('.', 'p')}"]
        units.append({"parent_idx": t[0], "family": t[1], "pitch_um": t[2], "rows": len(res["rows"]), "rows_in_the_stage": stage_u["rows"], "build_failures": len(res["failures"]), "resolved_backend": backends,
                      "cells_that_differ": n_diff, "seconds_evaluation_python": res["seconds_evaluation"], "seconds_evaluation_rust_in_the_stage": stage_u["seconds_evaluation"],
                      "python_over_rust": round(res["seconds_evaluation"] / stage_u["seconds_evaluation"], 2)})
    tot["columns_that_differ"] = dict(tot["columns_that_differ"])
    claims = [
        {"claim": "the three units ran in pure Python: every row names the backend python, no slot failed to build, no evaluation raised that did not raise in the stage, and each unit has the rows it has in the stage",
         "ok": bool(all(u["resolved_backend"] == ["python"] and u["build_failures"] == 0 and u["rows"] == u["rows_in_the_stage"] for u in units))},
        {"claim": "pure Python and the accelerator give the same value in every column of the row table but the seconds and the name of the backend", "ok": bool(tot["cells_that_differ"] == 0), "rows": tot["rows"],
         "columns_compared": len(cols), "cells_compared": tot["cells_compared"], "cells_that_differ": tot["cells_that_differ"]},
        {"claim": "the rows compared hold routed envelope calls, and the four routing counters are among the columns that are equal", "ok": bool(tot["routed_calls"] > 0 and all(c in cols for c in ROUTING) and not any(c in tot["columns_that_differ"] for c in ROUTING)),
         "rows_with_a_routed_call": tot["rows_with_a_routed_call"], "routed_calls": tot["routed_calls"]},
    ]
    doc = {"what": "Note 013, after Stage 3a: three whole units of the stage once more in pure Python, compared with the stage's rows. Written after the stage was read; no new entropy; no bar of the stage.", **S.provenance(),
           "script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "stage_rows_sha256": S.file_sha(HERE / "n13_stage3a_rows.csv"), "arm": S.ARM, "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "new_entropy": False},
           "ledger": ledger, "claims": claims, "all_expectations_met": bool(all(c["ok"] for c in claims)), "units": units, "totals": tot, "columns_not_compared": list(NOT_COMPARED)}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8")
    P.remove_parts(parts)
    for c in claims:
        print(("ok   " if c["ok"] else "MISS ") + c["claim"][:230], "|", {k: v for k, v in c.items() if k not in ("claim", "ok")})
    for u in units:
        print("   ", u)
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
