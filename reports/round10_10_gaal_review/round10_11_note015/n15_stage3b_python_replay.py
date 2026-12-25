"""Note 015, after Stage 3b: three whole units of the stage once more in pure Python (`0.00 CU`, local CPU).

NO NEW ENTROPY: the three units were built and evaluated by Stage 3b under the accelerator (rehearsal root 1069700,
namespace 10697005).  Here the worker of the frozen Stage 3a driver, the one the stage ran through, runs them again
in pure Python, and every column of the row table is compared with the stage's.

Which three is not chosen here: `spot_units` of `n15_stage3b_rules.py`, fixed before the draw, picks them from the
rows of the stage (the unit with the most routed envelope calls; of the others, the one with the most signed decisions
of x13c; of the others, the one with the most decisions of x11g that x13c removes).  Note 014 asks for units that hold
routed calls and a higher density of signed decisions, so that the two backends are compared on active decisions as
well as on abstentions.

How the backend is switched.  The frozen worker refuses any design whose digest differs from the frozen one, and the
backend name is part of that design, so the name is left alone.  In the worker process only, the accelerator's context
manager is asked for `python` whatever name it is given; with that name it patches no function in and yields `python`.
The committed input-conditioned PSD routing is part of the entry point on either backend.  No file is changed.

This file was written while the stage ran; its digest is in the analysis freeze.

    python -B -W error::RuntimeWarning n15_stage3b_python_replay.py --workers 3     # resumable, unit by unit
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
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver of Stage 3a; the file is not changed)
import n15_stage3b as B  # noqa: E402
import n15_stage3b_rules as R  # noqa: E402
from n13_stage3a_replay import same  # noqa: E402

STEM = "n15_stage3b_python_replay"
NOT_COMPARED = ("seconds_build_slot", "seconds_evaluation", "resolved_backend")
ROUTING = ("psd_input_singular_routed_n", "psd_backstop_exception_routed_n", "psd_committed_raised_n", "psd_fallback_used_n")


def stage_is_complete() -> None:
    for p in [HERE / f"{B.STEM}_units.json", B.schema_path()] + [B.rows_path(lab) for lab in B.BLOCKS]:
        if not p.exists():
            raise RuntimeError("this replay runs only after Stage 3b is complete; " + p.name + " is absent")


def worker(task: tuple) -> dict[str, Any]:
    parent, family, pitch = task
    stage_is_complete()
    if int(parent) not in B.stage3b_parents():
        raise RuntimeError("not a unit of Stage 3b")
    from vesuvius_lab import round10_registration_accel as accel

    if not getattr(accel, "_n15_python_only", False):  # in this process only; nothing is written anywhere
        committed = accel.enable_round10_fast_hotpaths

        def python_only(*, backend: str = "auto", include_verifier_f3: bool = True):  # noqa: ARG001
            return committed(backend="python", include_verifier_f3=include_verifier_f3)

        accel.enable_round10_fast_hotpaths = python_only
        accel._n15_python_only = True
    B.install_guard()  # the guard of Stage 3b: the frozen design, the pinned modules, whole units only
    fz = json.loads(B.freeze_path().read_text(encoding="utf-8"))
    return S.unit((S.ROOT, S.NS_STAGE3A, int(parent), family, float(pitch), None, None, fz["design_digest"]))


def key_of(task: tuple) -> str:
    parent, family, pitch = task
    return f"python_p{int(parent):02d}_{family.split('_')[0]}_{str(pitch).replace('.', 'p')}"


def main() -> int:
    import gaal12_pool as P
    import gaal_probe_common as G

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    assert 1 <= a.workers <= 7
    G.assert_governed_runtime()
    stage_is_complete()
    stage_rows = B.read_rows()
    ud = json.loads((HERE / f"{B.STEM}_units.json").read_text(encoding="utf-8"))
    assert all(S.file_sha(B.rows_path(lab)) == ud["rows_sha256"][lab] for lab in B.BLOCKS), "the row files are not the ones the unit record names"
    chosen = R.spot_units(stage_rows)
    tasks = [(u["parent_idx"], u["family"], u["pitch_um"]) for u in chosen["units"]]
    assert len(set(tasks)) == 3
    cols = [c for c in stage_rows[0].keys() if c not in NOT_COMPARED]
    by_key = {(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"]): r for r in stage_rows}
    stage_totals = {"routed_calls": int(sum(r["psd_input_singular_routed_n"] or 0 for r in stage_rows)), "rows_with_a_routed_call": int(sum(1 for r in stage_rows if (r["psd_input_singular_routed_n"] or 0) > 0)),
                    "signed_decisions_of_x13c": int(sum(1 for r in stage_rows if r["x13c_verdict"] in S.DECIDED)), "rows": len(stage_rows)}
    parts = HERE / f"{STEM}_parts"
    stamp = {"what": STEM, "script": S.file_sha(HERE / f"{STEM}.py"), "modules": S.module_digests(), "stage_rows_sha256": ud["rows_sha256"], "arm": S.ARM, "units": [list(t) for t in tasks]}
    results, failed, ledger = P.run_units(worker, tasks, workers=min(a.workers, len(tasks)), parts_dir=parts, key_fn=key_of, stamp=stamp, label="unit")
    if failed or len(results) != len(tasks):
        print(f"NOT COMPLETE: {len(results)} of {len(tasks)} units on disk; {len(failed)} failed in this invocation. Run the same command again to resume.")
        for f in failed:
            print("   ", f)
        return 2
    units = []
    tot: dict[str, Any] = {"rows": 0, "cells_compared": 0, "cells_that_differ": 0, "columns_that_differ": Counter(), "first_differences": [], "rows_with_a_routed_call": 0, "routed_calls": 0, "rows_where_a_layer_signs": 0,
                           "signed_decisions_of_x13c": 0, "decisions_of_x11g_that_x13c_removes": 0, "keys_not_in_the_stage_table": Counter()}
    for t, why in zip(tasks, chosen["units"]):
        res = results[key_of(t)]
        n_diff = 0
        for r in res["rows"]:
            st = by_key[(r["parent_idx"], r["family"], r["pitch_um"], r["cell"], r["obs_index_in_slot"])]
            assert st["resolved_backend"] == "rust" and r["resolved_backend"] == "python"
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
                        tot["first_differences"].append({"unit": key_of(t), "cell": r["cell"], "obs": r["obs_index_in_slot"], "column": c, "python": r.get(c), "rust": st[c]})
            tot["rows_with_a_routed_call"] += int(bool(st["psd_input_singular_routed_n"]))
            tot["routed_calls"] += int(st["psd_input_singular_routed_n"] or 0)
            tot["rows_where_a_layer_signs"] += int(any(st[c] in S.DECIDED for c in S.LAYERS))
            tot["signed_decisions_of_x13c"] += int(st["x13c_verdict"] in S.DECIDED)
            tot["decisions_of_x11g_that_x13c_removes"] += int(st["x11g_verdict"] in S.DECIDED and st["x13c_verdict"] not in S.DECIDED)
        tot["rows"] += len(res["rows"])
        stage_u = ud["units"][f"{S.NS_STAGE3A}_p{int(t[0]):02d}_{t[1].split('_')[0]}_{str(t[2]).replace('.', 'p')}"]
        units.append({"parent_idx": t[0], "block": B.block_of(t[0]), "family": t[1], "pitch_um": t[2], "chosen_for": why["chosen_for"], "routed_calls_in_the_stage": why["routed_calls"], "signed_by_x13c_in_the_stage": why["signed_by_x13c"],
                      "x11g_decisions_x13c_removes_in_the_stage": why["x11g_decisions_x13c_removes"], "rows": len(res["rows"]), "rows_in_the_stage": stage_u["rows"], "build_failures": len(res["failures"]),
                      "resolved_backend": sorted(set(res["resolved_backend"])), "cells_that_differ": n_diff, "seconds_evaluation_python": res["seconds_evaluation"], "seconds_evaluation_rust_in_the_stage": stage_u["seconds_evaluation"],
                      "python_over_rust": round(res["seconds_evaluation"] / stage_u["seconds_evaluation"], 2)})
    tot["columns_that_differ"], tot["keys_not_in_the_stage_table"] = dict(tot["columns_that_differ"]), dict(tot["keys_not_in_the_stage_table"])
    claims = [
        {"claim": "the three units ran in pure Python: every row names the backend python, no slot failed to build, and each unit has the rows it has in the stage",
         "ok": bool(all(u["resolved_backend"] == ["python"] and u["build_failures"] == 0 and u["rows"] == u["rows_in_the_stage"] for u in units))},
        {"claim": "pure Python and the accelerator give the same value in every column of the row table but the seconds and the name of the backend, and pure Python returns no key the stage table lacks",
         "ok": bool(tot["cells_that_differ"] == 0 and not tot["keys_not_in_the_stage_table"]), "rows": tot["rows"], "columns_compared": len(cols), "cells_compared": tot["cells_compared"], "cells_that_differ": tot["cells_that_differ"]},
        {"claim": "the rows compared hold signed decisions of x13c and decisions of x11g that x13c removes, and routed envelope calls if the stage holds any; the four routing counters are among the columns that are equal",
         "ok": bool(tot["signed_decisions_of_x13c"] > 0 and tot["decisions_of_x11g_that_x13c_removes"] > 0 and (tot["routed_calls"] > 0 or stage_totals["routed_calls"] == 0) and all(c in cols for c in ROUTING)
                    and not any(c in tot["columns_that_differ"] for c in ROUTING)),
         "rows_with_a_routed_call": tot["rows_with_a_routed_call"], "routed_calls": tot["routed_calls"], "signed_decisions_of_x13c": tot["signed_decisions_of_x13c"], "decisions_of_x11g_that_x13c_removes": tot["decisions_of_x11g_that_x13c_removes"],
         "in_the_whole_stage": stage_totals},
    ]
    doc = {"what": "Note 015, after Stage 3b: three whole units of the stage once more in pure Python, compared with the stage's rows. No new entropy; not a bar of the stage.", **B.provenance(), "script": f"{STEM}.py",
           "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "stage_rows_sha256": ud["rows_sha256"], "arm": S.ARM, "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "new_entropy": False}, "how_the_units_were_chosen": chosen["rule"],
           "ledger": ledger, "claims": claims, "all_expectations_met": bool(all(c["ok"] for c in claims)), "units": units, "totals": tot, "columns_not_compared": list(NOT_COMPARED)}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    P.remove_parts(parts)
    for c in claims:
        print(("ok   " if c["ok"] else "MISS ") + c["claim"][:230], "|", {k: v for k, v in c.items() if k not in ("claim", "ok")})
    for u in units:
        print("   ", u)
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
