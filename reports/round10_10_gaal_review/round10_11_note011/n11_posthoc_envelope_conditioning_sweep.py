"""Post hoc: from which conditioning on the committed envelope's assertion is decided by rounding.

`0.00 CU`.  NO NEW ENTROPY, no world built and no accelerator involved: pure Python on the matrices that
`n11_posthoc_backend_difference.py --step rows` recorded in its pure-Python pass.  A description; no bar.

Why.  In the recorded calls the first matrix is either singular (its smallest eigenvalue is about 1e-16 of its
largest) or far from it (3e-4 or more).  Nothing lies between.  So the recording shows that the assertion is decided
by rounding on singular inputs and is stable on the others, and it cannot show where the one turns into the other.
A rule that chooses the bound from the input needs that place.

What.  For each of the 330 calls on score matrices (even call index, eps 1e-12) the first matrix keeps its
eigenvectors and its five largest eigenvalues, and its smallest eigenvalue is set to r times the largest, for
r = 1e-3 down to 1e-15.  The second matrix is unchanged.  The quantity the committed assertion tests is then
evaluated in all 720 orders of the six fit parameters.  Relabelling the parameters permutes the rows and columns of
both matrices together, which is exact, so the mathematics is the same in every order and only the floating-point
arithmetic inside the envelope differs.  The matrices as recorded are carried as a fourteenth variant, and their
counts must equal those of the envelope step of the diagnosis.

These matrices are SYNTHETIC.  They are not rows of any world, and nothing here says how often such an input occurs.

    python -B -W error::RuntimeWarning n11_posthoc_envelope_conditioning_sweep.py [--workers 3]
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import n11_posthoc_backend_difference as D  # noqa: E402  (its copy of the committed envelope without assertions is reused unchanged)

A, G, C, P, S = D.A, D.G, D.C, D.P, D.S
STEM = "n11_posthoc_envelope_conditioning_sweep"
PARTS = HERE / f"{STEM}_parts"
RATIOS = tuple(10.0 ** -k for k in range(3, 16))
ORDERS = tuple(itertools.permutations(range(6)))
TOLERANCE = -1e-7  # the committed assertion: smallest eigenvalue of (envelope minus either matrix) >= -1e-7 * scale
AS_RECORDED = "as_recorded"


def _name(r: float) -> str:
    return f"{r:.0e}"


def _unit(args: tuple) -> dict[str, Any]:
    (world,) = args
    import vesuvius_lab.round10_6_registration as R6
    import vesuvius_lab.round10_11_registration as R11

    G.assert_governed_runtime()
    orig = R6.loewner_psd_upper_envelope
    assert R11._STRICT_WHITENED_LOEWNER is orig and orig is A._FROZEN_ENVELOPE, "nothing may stand in for the committed envelope in this process"
    rows = [r for r in D._load(f"{D.STEM}_calls.json")["rows"]["python"] if r["world"] == world]
    out = []
    t0 = time.perf_counter()
    for r in rows:
        for ci in range(0, len(r["calls"]), 2):
            c = r["calls"][ci]
            Am, Bm, eps = np.asarray(c["A"], dtype=np.float64), np.asarray(c["B"], dtype=np.float64), float(c["eps"])
            assert eps == 1e-12 and Am.shape == Bm.shape == (6, 6), "a call on score matrices is expected"
            ev, vec = np.linalg.eigh(0.5 * (Am + Am.T))
            variants: list[tuple[str, float | None, np.ndarray]] = [(AS_RECORDED, None, Am)]
            for ratio in RATIOS:
                e2 = ev.copy()
                e2[0] = ratio * ev[-1]
                Ar = (vec * e2) @ vec.T
                variants.append((_name(ratio), ratio, 0.5 * (Ar + Ar.T)))
            per = {}
            for name, ratio, Av in variants:
                t_id = D.transparent(Av, Bm, eps)
                assert D._raises(orig, Av, Bm, eps)[0] == t_id["fires"], "the copy without assertions must give the outcome of the committed envelope"
                fires, q = 0, []
                for p in ORDERS:
                    ix = np.ix_(p, p)
                    t = D.transparent(np.ascontiguousarray(Av[ix]), np.ascontiguousarray(Bm[ix]), eps)
                    fires += int(t["fires"])
                    q.append(t["min_eig_over_scale"])
                qa = np.asarray(q, dtype=np.float64)
                per[name] = {"requested_ratio": ratio, "realised_ratio": float(t_id["ratio_a"]), "eigenvalues_below_the_clip": int(t_id["clipped_a"]), "fires": fires,
                             "lowest": float(qa.min()), "median": float(np.median(qa)), "highest": float(qa.max())}
            out.append({"world": world, "row": r["row"], "call": ci, "singular_as_recorded": bool(ev[0] < eps), "raised_as_recorded": bool(c["raised"]),
                        "smallest_over_largest_eigenvalue_as_recorded": float(ev[0] / ev[-1]), "variants": per})
    return {"calls": out, "seconds": round(time.perf_counter() - t0, 1)}


def _block(sub: list[dict[str, Any]], name: str) -> dict[str, Any]:
    v = [c["variants"][name] for c in sub]
    n = len(ORDERS)
    lowest = min(x["lowest"] for x in v)
    return {
        "calls": len(v), "evaluations": len(v) * n, "fires": sum(x["fires"] for x in v),
        "calls_on_which_no_order_fires": sum(x["fires"] == 0 for x in v), "calls_on_which_some_but_not_all_orders_fire": sum(0 < x["fires"] < n for x in v),
        "calls_on_which_every_order_fires": sum(x["fires"] == n for x in v),
        "tested_quantity_lowest_over_all_evaluations": lowest, "share_of_the_tolerance_used_at_the_lowest": lowest / TOLERANCE,
        "tested_quantity_lowest_per_call": D._q([x["lowest"] for x in v]),
        "spread_of_the_tested_quantity_over_the_orders_per_call": D._q([x["highest"] - x["lowest"] for x in v]),
        "calls_with_the_smallest_eigenvalue_below_the_clip": sum(x["eigenvalues_below_the_clip"] > 0 for x in v), "realised_ratio": D._q([x["realised_ratio"] for x in v]),
    }


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    A.refuse_reserved(S.NS14_SEEN)
    calls_file, env_file = HERE / f"{D.STEM}_calls.json", HERE / f"{D.STEM}_envelope.json"
    calls_sha, env_sha = G.sha256_file(calls_file), G.sha256_file(env_file)
    mods = dict(S.MODULES)
    mods[Path(D.__file__).name] = HERE
    mods[Path(__file__).name] = HERE
    stamp = {"battery": STEM, "modules": A.module_digests(mods), "calls_sha256": calls_sha, "ratios": [_name(r) for r in RATIOS]}
    res, failed, ledger = P.run_units(_unit, [(w,) for w in D.WORLDS], workers=a.workers, parts_dir=PARTS, key_fn=(lambda t: f"sweep_w{t[0]:02d}"), stamp=stamp)
    if failed:
        print("FAILED", failed)
        return 2
    calls = sorted((c for k in sorted(res) for c in res[k]["calls"]), key=lambda c: (c["world"], c["row"], c["call"]))
    sing, reg = [c for c in calls if c["singular_as_recorded"]], [c for c in calls if not c["singular_as_recorded"]]

    # the matrices as recorded must give the counts of the envelope step, which called the committed envelope itself in every order
    env = D._load(f"{D.STEM}_envelope.json")
    assert env["input"]["sha256"] == calls_sha, "the envelope step read another recording than this one"
    seen = {(r["world"], r["row"], s["call"]): s["relabel_raises"] for r in env["rows_with_a_singular_input"] for s in r["singular_calls"]}
    assert {(c["world"], c["row"], c["call"]) for c in sing} == set(seen), "the singular calls are not those of the envelope step"
    assert all(c["variants"][AS_RECORDED]["fires"] == seen[(c["world"], c["row"], c["call"])] for c in sing), "the counts on the recorded singular matrices are not those of the envelope step"
    assert all(c["variants"][AS_RECORDED]["fires"] == 0 for c in reg) and env["calls_with_regular_inputs"]["relabel_raises_of_evaluations"][0] == 0, "a regular recorded matrix raised"
    assert not any(c["raised_as_recorded"] for c in reg), "the committed envelope raised on a regular recorded matrix"

    names = [AS_RECORDED] + [_name(r) for r in RATIOS]
    table = {origin: {n: _block(sub, n) for n in names} for origin, sub in (("all_calls", calls), ("first_matrix_singular_as_recorded", sing), ("first_matrix_regular_as_recorded", reg))}
    synth = table["all_calls"]
    firing = [r for r in RATIOS if synth[_name(r)]["fires"] > 0]
    mixed = [r for r in RATIOS if synth[_name(r)]["calls_on_which_some_but_not_all_orders_fire"] > 0]
    quiet = [r for r in RATIOS if all(synth[_name(x)]["fires"] == 0 for x in RATIOS if x >= r)]
    out = {
        "script": STEM, "what": "post hoc diagnosis on synthetic matrices built from recorded ones; a description, no bar", "is_post_hoc": True, "fresh_entropy_drawn": False, "worlds_built": 0,
        "the_matrices_are_synthetic": "the first matrix of a recorded call with its smallest eigenvalue replaced; not a row of any world, and no statement about how often such an input occurs",
        "runtime": rt, "module_sha256": stamp["modules"], "ledger": ledger, "units_failed_to_run": failed,
        "input": {"calls": {"file": calls_file.name, "sha256": calls_sha}, "envelope": {"file": env_file.name, "sha256": env_sha}},
        "calls": len(calls), "which_calls": "the calls on score matrices (even call index, eps 1e-12) of the pure-Python pass", "orders": len(ORDERS),
        "ratios": [_name(r) for r in RATIOS], "ratio_means": "the smallest eigenvalue of the first matrix over its largest, as requested; `realised_ratio` is what the matrix built in floating point has",
        "tested_quantity": "smallest eigenvalue of (envelope minus either matrix) over the scale; the committed assertion asks for at least -1e-7", "tolerance": TOLERANCE,
        "the_recorded_matrices_give_the_counts_of_the_envelope_step": True,
        "largest_ratio_at_which_an_evaluation_fires": max(firing, default=None), "largest_ratio_at_which_the_orders_disagree_on_a_call": max(mixed, default=None),
        "smallest_ratio_down_to_which_no_evaluation_fires": min(quiet, default=None),
        "by_ratio": table,
        "by_call": [{k: c[k] for k in ("world", "row", "call", "singular_as_recorded", "raised_as_recorded", "smallest_over_largest_eigenvalue_as_recorded")}
                    | {"fires_of_720": {n: c["variants"][n]["fires"] for n in names}, "lowest_tested_quantity": {n: c["variants"][n]["lowest"] for n in names}} for c in calls],
    }
    sha = G.write_json(HERE / f"{STEM}.json", out)
    P.remove_parts(PARTS)
    print("calls", len(calls), "| singular as recorded", len(sing), "| seconds in worker", [res[k]["seconds"] for k in sorted(res)])
    print(f"{'ratio':>12} {'fires':>9} {'of':>9} {'no order':>9} {'some':>6} {'every':>6} {'lowest tested':>15} {'share of tol':>13} {'below clip':>11}")
    for n in names:
        b = synth[n]
        print(f"{n:>12} {b['fires']:>9} {b['evaluations']:>9} {b['calls_on_which_no_order_fires']:>9} {b['calls_on_which_some_but_not_all_orders_fire']:>6} {b['calls_on_which_every_order_fires']:>6} "
              f"{b['tested_quantity_lowest_over_all_evaluations']:>15.3e} {b['share_of_the_tolerance_used_at_the_lowest']:>13.3e} {b['calls_with_the_smallest_eigenvalue_below_the_clip']:>11}")
    print("largest ratio at which an evaluation fires:", out["largest_ratio_at_which_an_evaluation_fires"], "| at which the orders disagree:", out["largest_ratio_at_which_the_orders_disagree_on_a_call"],
          "| no evaluation fires down to:", out["smallest_ratio_down_to_which_no_evaluation_fires"])
    print(f"{STEM}.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
