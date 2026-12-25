"""Note 013, step 1 - Part R once more: pure Python against the accelerator, leaf by leaf, under the routing of `9fe8109`.

`0.00 CU`.  NO NEW ENTROPY.  The 90 rows are the ribbed rows of Part R of Note 011 (audit root `1069600`, namespace
`10696112`, worlds 2, 7 and 12, cell id 2), replayed with the frozen set-up and scene lines of
`round10_11_note011/n11_posthoc_backend_difference.py`, which are imported read-only.  What is new is the code under
test: `round10_11_registration.evaluate_exp1010_with_psd_fallback_v1011` as committed at `9fe8109`, which sends an
ill-conditioned first matrix to the whitening-free bound BEFORE the whitened envelope is tried, and rounds two audit
numbers to 12 decimals.

In Note 011 the two backends parted ways on one of these rows, because the committed assertion fired on 22 of the 23
singular calls in pure Python and on all 23 under the accelerator.  This script asks whether that is gone.

PASSES (each a set of worker processes, one per world and backend)
    recorded     a recorder stands where the entry point looks up `loewner_psd_upper_envelope_v1011`.  It copies the two
                 matrices of every call, calls the committed function unchanged, and notes which way the call went.
    unrecorded   the same rows with nothing wrapped at all: the entry point exactly as committed.  The leaves of the
                 two passes must be equal, which shows the recorder changes nothing.

COMPARISONS (all in the parent process, on the dumps)
    * every leaf of the record, Python against the accelerator, row by row; the counter block separately;
    * the routing of every call, Python against the accelerator; the eigenvalue ratio the rule tests, and how far the
      nearest call on either side is from the threshold;
    * the matrices of every call against the frozen recording of Note 011, per backend;
    * the leaves under the accelerator against the frozen dump made under the old wheel and the old routing
      (`round10_11_rebuild_check/rows_shipped.json`).

No file of `src/` is edited.  The recorder exists in the worker processes of the first pass only.

    python -B -W error::RuntimeWarning n13_part_r_parity.py [--workers 6]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N11 = REVIEW / "round10_11_note011"
STEM = "n13_part_r_parity"
WORLDS = (2, 7, 12)
BACKENDS = (("python", "python"), ("accelerated", "auto"))
FROZEN_CALLS = N11 / "n11_posthoc_backend_difference_calls.json"
FROZEN_OLD_ACCEL = REVIEW / "round10_11_rebuild_check" / "rows_shipped.json"
TELEMETRY_LEAF = "psd_envelope_fallback_telemetry"
THRESHOLDS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12, 1e-14, 1e-16)
ROUNDED_NOW = ("nuisance_audit.bg_var", "nuisance_audit.bg_std")


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def bits(m: Any) -> bytes:
    return np.asarray(m, dtype=np.float64).tobytes()


# ----------------------------------------------------------------------------------------------------------------
# the worker
# ----------------------------------------------------------------------------------------------------------------


def unit(args: tuple) -> dict[str, Any]:
    world, label, backend, recorded = args
    sys.path.insert(0, str(N11))
    import n11_posthoc_backend_difference as D  # noqa: E402  (frozen; only its replay helpers are used)
    import vesuvius_lab.round10_11_registration as R11  # noqa: E402

    assert tuple(D.WORLDS) == WORLDS
    F, w = D._setup(world)
    calls: list[dict[str, Any]] = []
    orig = R11.loewner_psd_upper_envelope_v1011
    if recorded:
        def recorder(Am, Bm, *, eps=1e-12, n_random_probes=32, rel_eig_thr=R11.SINGULAR_REL_EIG_THR_V1011, stats_out=None):
            a = np.array(Am, dtype=np.float64, copy=True)
            b = np.array(Bm, dtype=np.float64, copy=True)
            before = dict(stats_out) if stats_out is not None else {}
            rec: dict[str, Any] = {"A": a, "B": b, "eps": float(eps), "rel_eig_thr": float(rel_eig_thr), "raised": None, "has_stats": stats_out is not None}
            calls.append(rec)
            try:
                out = orig(Am, Bm, eps=eps, n_random_probes=n_random_probes, rel_eig_thr=rel_eig_thr, stats_out=stats_out)
            except Exception as exc:  # noqa: BLE001  (recorded and passed on unchanged)
                rec["raised"] = type(exc).__name__
                raise
            finally:
                after = stats_out if stats_out is not None else {}
                for k in ("input_singular_routed", "backstop_exception_routed", "committed_raised", "fallback_used", "fallback_failed"):
                    rec[k] = int(after.get(k, 0)) - int(before.get(k, 0))
            rec["M_env"] = np.array(out[0], dtype=np.float64, copy=True)
            rec["audit"] = {k: float(v) for k, v in out[1].items()}
            return out

        R11.loewner_psd_upper_envelope_v1011 = recorder

    rows = []
    t0 = time.perf_counter()
    try:
        with D.G14.accelerated(backend) as resolved:
            threads = D._rayon_threads() if resolved == "rust" else None
            for i, key, scene, vol_sha in D._scenes(F, w):
                calls.clear()
                t1 = time.perf_counter()
                rec = D._full_record(scene)
                secs = time.perf_counter() - t1
                tel = dict(rec.get(TELEMETRY_LEAF) or {})
                kept = []
                for c in calls:
                    a_sym = 0.5 * (c["A"] + c["A"].T)  # the lines of the committed rule
                    ev = np.linalg.eigvalsh(a_sym)
                    b_sym = 0.5 * (c["B"] + c["B"].T)
                    evb = np.linalg.eigvalsh(b_sym)
                    kept.append({
                        "A_sha256": sha(bits(c["A"])), "B_sha256": sha(bits(c["B"])), "M_env_sha256": sha(bits(c["M_env"])) if "M_env" in c else None,
                        "eps": c["eps"], "rel_eig_thr": c["rel_eig_thr"], "raised": c["raised"], "has_stats": c["has_stats"],
                        "min_eig_A": float(ev[0]), "max_eig_A": float(ev[-1]), "min_eig_B": float(evb[0]), "max_eig_B": float(evb[-1]),
                        "rule_says_routed": bool((float(ev[-1]) <= c["eps"]) or (float(ev[0]) < c["rel_eig_thr"] * float(ev[-1]))),
                        "routed_on_input": c["input_singular_routed"], "backstop": c["backstop_exception_routed"], "committed_raised": c["committed_raised"],
                        "fallback_used": c["fallback_used"], "fallback_failed": c["fallback_failed"],
                        "whitening_free_in_audit": bool(c.get("audit", {}).get("whitening_free_fallback", 0.0) == 1.0),
                    })
                rows.append({"world": world, "row": i, "offset_label": key[0], "direction": key[1], "entropy_tuple": "-".join(str(x) for x in w["entropy_tuple"]),
                             "volume_sha256_16": vol_sha, "scene_sha256_16": D._scene_digest(scene), "leaves": D._leaves(rec), "telemetry": tel, "calls": kept, "seconds": round(secs, 3)})
    finally:
        R11.loewner_psd_upper_envelope_v1011 = orig
    pyd = None
    if resolved == "rust":
        import vesuvius_fast

        p = Path(vesuvius_fast.__file__).resolve().parent / "vesuvius_fast.pyd"
        pyd = {"binary_sha256": sha(p.read_bytes()), "binary_bytes": p.stat().st_size, "binary_in_site_packages": "site-packages" in p.parts}
    return {"world": world, "label": label, "recorded": bool(recorded), "resolved_backend": resolved, "rayon_threads": threads, "seconds": round(time.perf_counter() - t0, 1), "binary": pyd, "rows": rows,
            "threshold_in_force": float(R11.SINGULAR_REL_EIG_THR_V1011)}


# ----------------------------------------------------------------------------------------------------------------
# comparisons
# ----------------------------------------------------------------------------------------------------------------


def same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def rel(a: Any, b: Any) -> float | None:
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool) and a == a and b == b:
        return abs(float(a) - float(b)) / max(abs(float(a)), abs(float(b)), 1e-300)
    return None


ABSENT = "<absent from this record>"


def leaf_diff(x: dict[str, Any], y: dict[str, Any], nx: str, ny: str) -> list[dict[str, Any]]:
    return [{"leaf": k, nx: x.get(k, ABSENT), ny: y.get(k, ABSENT), "relative_difference": rel(x.get(k, ABSENT), y.get(k, ABSENT))}
            for k in sorted(set(x) | set(y)) if not same(x.get(k, ABSENT), y.get(k, ABSENT))]


def compare_leaves(xs: dict[tuple, dict], ys: dict[tuple, dict], nx: str, ny: str, skip: tuple[str, ...] = ()) -> dict[str, Any]:
    n_leaves, diffs, rows_diff, vr = 0, [], 0, 0
    for k in sorted(xs):
        lx = {a: b for a, b in xs[k]["leaves"].items() if a not in skip}
        ly = {a: b for a, b in ys[k]["leaves"].items() if a not in skip}
        n_leaves += len(set(lx) | set(ly))
        d = leaf_diff(lx, ly, nx, ny)
        rows_diff += bool(d)
        vr += int(any(x["leaf"] in ("verdict", "reason") for x in d))
        diffs += [{"world": k[0], "row": k[1], **x} for x in d]
    rels = [x["relative_difference"] for x in diffs if x["relative_difference"] is not None]
    return {"rows": len(xs), "leaves_compared": n_leaves, "rows_with_a_differing_leaf": rows_diff, "leaves_differing": len(diffs), "verdict_or_reason_differs_on_rows": vr,
            "largest_relative_difference": max(rels) if rels else None, "leaves_that_differ_by_name": dict(Counter(x["leaf"] for x in diffs).most_common()),
            "the_differing_leaves": diffs[:60], "leaves_skipped": list(skip)}


def quantiles(v: list[float]) -> dict[str, Any] | None:
    if not v:
        return None
    a = np.sort(np.asarray(v, dtype=np.float64))
    return {"n": int(a.size), "min": float(a[0]), "q05": float(np.quantile(a, 0.05)), "median": float(np.median(a)), "q95": float(np.quantile(a, 0.95)), "max": float(a[-1])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--from-dump", action="store_true", help="redo the comparisons from the rows this script dumped; nothing is replayed")
    a = ap.parse_args()
    dump_json, dump_rows = HERE / f"{STEM}.json", HERE / f"{STEM}_rows.jsonl"
    if a.from_dump:
        prev = json.loads(dump_json.read_text(encoding="utf-8"))
        units, started, ended = prev["units"], prev["started_utc"], prev["ended_utc"]
        dump = [json.loads(ln) for ln in dump_rows.read_text(encoding="utf-8").splitlines()]

        def rows_of(label: str, recorded: bool) -> dict[tuple, dict]:
            return {(r["world"], r["row"]): {k: v for k, v in r.items() if k not in ("backend", "recorded")} for r in dump if r["backend"] == label and r["recorded"] == recorded}
    else:
        for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            assert os.environ.get(k) == "1", f"{k} must be 1"
        os.environ["RAYON_NUM_THREADS"] = "1"
        started = utc()
        tasks = [(w, label, backend, rec) for rec in (True, False) for (label, backend) in BACKENDS for w in WORLDS]
        with mp.get_context("spawn").Pool(min(int(a.workers), len(tasks))) as pool:
            res = pool.map(unit, tasks, chunksize=1)
        ended = utc()
        units = [{k: v for k, v in u.items() if k != "rows"} for u in res]

        def rows_of(label: str, recorded: bool) -> dict[tuple, dict]:
            return {(r["world"], r["row"]): r for u in res if u["label"] == label and u["recorded"] == recorded for r in u["rows"]}

    py, ac = rows_of("python", True), rows_of("accelerated", True)
    py0, ac0 = rows_of("python", False), rows_of("accelerated", False)
    assert len(py) == len(ac) == len(py0) == len(ac0) == 90 and set(py) == set(ac) == set(py0) == set(ac0)
    assert {u["resolved_backend"] for u in units if u["label"] == "python"} == {"python"} and {u["resolved_backend"] for u in units if u["label"] == "accelerated"} == {"rust"}
    assert {u["rayon_threads"] for u in units if u["label"] == "accelerated"} == {1}
    thr = {u["threshold_in_force"] for u in units}
    assert len(thr) == 1
    thr = thr.pop()

    out: dict[str, Any] = {
        "what_this_is": ("Part R of Note 011 replayed under the routing committed at 9fe8109: 90 ribbed rows (1069600|10696112, worlds 2, 7, 12), pure Python against the accelerator, "
                         "every leaf of the record of the committed entry point. No new entropy. No bar: a description."),
        "is_post_hoc_on_seen_worlds": True, "fresh_entropy_drawn": False,
        "head": __import__("subprocess").run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        "started_utc": started, "ended_utc": ended, "comparisons_written_utc": utc(), "comparisons_redone_from_the_dump_without_a_replay": bool(a.from_dump), "units": units, "threshold_in_force": thr,
        "rows_dump": {"file": f"{STEM}_rows.jsonl", "sha256": sha(dump_rows.read_bytes()) if a.from_dump else None},
        "frozen_inputs": {"n11_posthoc_backend_difference_calls.json": sha(FROZEN_CALLS.read_bytes()), "round10_11_rebuild_check/rows_shipped.json": sha(FROZEN_OLD_ACCEL.read_bytes()),
                          "n11_posthoc_backend_difference.py": sha((N11 / "n11_posthoc_backend_difference.py").read_bytes())},
        "module_sha256": {"round10_11_registration.py": sha((REPO / "src/vesuvius_lab/round10_11_registration.py").read_bytes()),
                          "round10_registration_accel.py": sha((REPO / "src/vesuvius_lab/round10_registration_accel.py").read_bytes()), Path(__file__).name: sha(Path(__file__).read_bytes())},
    }

    # 0. the worlds are the same ones, and the recorder changes nothing
    out["same_scenes"] = {
        "rows_whose_volume_and_scene_digests_agree_between_the_backends": sum(py[k]["volume_sha256_16"] == ac[k]["volume_sha256_16"] and py[k]["scene_sha256_16"] == ac[k]["scene_sha256_16"] for k in py),
        "rows": len(py),
    }
    out["recorder_changes_nothing"] = {
        "python": compare_leaves(py, py0, "recorded", "unrecorded"), "accelerated": compare_leaves(ac, ac0, "recorded", "unrecorded"),
        "counter_blocks_equal_on_rows": {"python": sum(py[k]["telemetry"] == py0[k]["telemetry"] for k in py), "accelerated": sum(ac[k]["telemetry"] == ac0[k]["telemetry"] for k in ac)},
    }

    # 1. leaf by leaf, Python against the accelerator
    out["python_against_accelerated__every_leaf"] = compare_leaves(py0, ac0, "python", "accelerated")
    out["python_against_accelerated__counter_block"] = {
        "rows_on_which_the_block_is_equal": sum(py0[k]["telemetry"] == ac0[k]["telemetry"] for k in py0),
        "rows_that_differ": [{"world": k[0], "row": k[1], "python": py0[k]["telemetry"], "accelerated": ac0[k]["telemetry"]} for k in sorted(py0) if py0[k]["telemetry"] != ac0[k]["telemetry"]][:20],
        "sums": {lab: {c: sum(int(rr[k]["telemetry"].get(c) or 0) for k in rr) for c in ("input_singular_routed", "backstop_exception_routed", "committed_raised", "fallback_used", "fallback_failed")}
                 for lab, rr in (("python", py0), ("accelerated", ac0))},
        "rows_with_a_routed_call": {lab: sum(int(rr[k]["telemetry"].get("input_singular_routed") or 0) > 0 for k in rr) for lab, rr in (("python", py0), ("accelerated", ac0))},
    }
    # what the comparison would be without the rounding of the two audit numbers: read from the frozen dump of Note 011
    out["python_against_accelerated__verdicts"] = {
        "verdict_and_reason_equal_on_rows": sum(py0[k]["leaves"].get("verdict") == ac0[k]["leaves"].get("verdict") and py0[k]["leaves"].get("reason") == ac0[k]["leaves"].get("reason") for k in py0),
        "verdicts": dict(Counter(f"{py0[k]['leaves'].get('verdict')}|{py0[k]['leaves'].get('reason')}" for k in py0).most_common()),
    }

    # 2. the routing of every call
    def calls_of(rr: dict[tuple, dict]) -> dict[tuple, dict]:
        return {(k[0], k[1], j): c for k in sorted(rr) for j, c in enumerate(rr[k]["calls"])}

    cp, ca = calls_of(py), calls_of(ac)
    assert set(cp) == set(ca)
    routing: dict[str, Any] = {"calls_per_backend": len(cp)}
    for lab, cc in (("python", cp), ("accelerated", ca)):
        routed = [k for k, c in cc.items() if c["routed_on_input"]]
        ratio = {k: (c["min_eig_A"] / c["max_eig_A"] if c["max_eig_A"] > 0 else float("-inf")) for k, c in cc.items()}
        routing[lab] = {
            "routed_on_input": len(routed), "rows_with_a_routed_call": len({k[:2] for k in routed}), "backstop": sum(c["backstop"] for c in cc.values()), "committed_raised": sum(c["committed_raised"] for c in cc.values()),
            "fallback_failed": sum(c["fallback_failed"] for c in cc.values()), "raised_out_of_the_function": sum(c["raised"] is not None for c in cc.values()),
            "calls_where_my_copy_of_the_rule_disagrees_with_what_the_function_did": sum(bool(c["routed_on_input"]) != c["rule_says_routed"] for c in cc.values()),
            "calls_without_a_counter_dict": sum(not c["has_stats"] for c in cc.values()),
            "routed_calls_whose_audit_names_the_whitening_free_bound": sum(c["whitening_free_in_audit"] for k, c in cc.items() if c["routed_on_input"]),
            "other_calls_whose_audit_names_the_whitening_free_bound": sum(c["whitening_free_in_audit"] for k, c in cc.items() if not c["routed_on_input"]),
            "ratio_min_over_max_eigenvalue_of_A": {
                "routed": quantiles([ratio[k] for k in routed]), "not_routed": quantiles([ratio[k] for k in cc if k not in set(routed)]),
                "largest_among_routed": max((ratio[k] for k in routed), default=None), "smallest_among_not_routed": min((ratio[k] for k in cc if k not in set(routed)), default=None),
            },
            "calls_routed_at_other_thresholds": {f"{t:g}": sum(1 for k in cc if (cc[k]["max_eig_A"] <= cc[k]["eps"]) or (cc[k]["min_eig_A"] < t * cc[k]["max_eig_A"])) for t in THRESHOLDS},
            "singular_by_the_definition_of_note_011__an_eigenvalue_of_either_matrix_below_the_clip": sum(1 for c in cc.values() if c["min_eig_A"] < c["eps"] or c["min_eig_B"] < c["eps"]),
            "of_which_routed": sum(1 for c in cc.values() if (c["min_eig_A"] < c["eps"] or c["min_eig_B"] < c["eps"]) and c["routed_on_input"]),
            "calls_with_B_below_the_clip_and_A_regular": sum(1 for c in cc.values() if c["min_eig_B"] < c["eps"] and not c["routed_on_input"]),
        }
    set_p, set_a = {k for k, c in cp.items() if c["routed_on_input"]}, {k for k, c in ca.items() if c["routed_on_input"]}
    routing["same_calls_routed_on_both_backends"] = set_p == set_a
    routing["routed_calls"] = [{"world": k[0], "row": k[1], "call": k[2], "ratio_python": cp[k]["min_eig_A"] / cp[k]["max_eig_A"], "ratio_accelerated": ca[k]["min_eig_A"] / ca[k]["max_eig_A"],
                                "max_eig_A": cp[k]["max_eig_A"]} for k in sorted(set_p | set_a)]
    routing["matrices_bit_identical_between_the_backends"] = {"A": sum(cp[k]["A_sha256"] == ca[k]["A_sha256"] for k in cp), "B": sum(cp[k]["B_sha256"] == ca[k]["B_sha256"] for k in cp),
                                                              "envelope_returned": sum(cp[k]["M_env_sha256"] == ca[k]["M_env_sha256"] for k in cp), "of": len(cp)}
    nr = [k for k in cp if k not in set_p and k not in set_a]
    routing["largest_relative_difference_of_the_ratio_between_the_backends_on_calls_not_routed"] = max(
        (abs(cp[k]["min_eig_A"] / cp[k]["max_eig_A"] - ca[k]["min_eig_A"] / ca[k]["max_eig_A"]) / abs(cp[k]["min_eig_A"] / cp[k]["max_eig_A"]) for k in nr), default=None)
    out["routing"] = routing

    # 3. the matrices against the frozen recording of Note 011
    frozen = json.loads(FROZEN_CALLS.read_text(encoding="utf-8"))["rows"]
    against_frozen: dict[str, Any] = {}
    for lab, cc in (("python", cp), ("accelerated", ca)):
        fz = {(r["world"], r["row"], j): c for r in frozen[lab] for j, c in enumerate(r["calls"])}
        assert set(fz) == set(cc)
        moved = []
        for k in sorted(cc):
            for which in ("A", "B"):
                if sha(bits(fz[k][which])) != cc[k][which + "_sha256"]:
                    old_ev = np.linalg.eigvalsh(0.5 * (np.asarray(fz[k][which], dtype=np.float64) + np.asarray(fz[k][which], dtype=np.float64).T))
                    row_calls = [c for kk, c in sorted(cc.items()) if kk[:2] == k[:2]]
                    moved.append({"world": k[0], "row": k[1], "call": k[2], "matrix": which, "largest_eigenvalue_then": float(old_ev[-1]), "largest_eigenvalue_now": cc[k]["max_eig_" + which],
                                  "old_assertion_fired_on_the_calls_of_this_row": [bool(c["raised"]) for kk, c in sorted(fz.items()) if kk[:2] == k[:2]],
                                  "routed_on_input_now_on_the_calls_of_this_row": [bool(c["routed_on_input"]) for c in row_calls]})
        against_frozen[lab] = {
            "calls": len(cc), "A_bit_identical": sum(sha(bits(fz[k]["A"])) == cc[k]["A_sha256"] for k in cc), "B_bit_identical": sum(sha(bits(fz[k]["B"])) == cc[k]["B_sha256"] for k in cc),
            "matrices_that_moved": moved,
            "calls_on_which_the_old_assertion_fired": sum(bool(fz[k]["raised"]) for k in cc),
            "of_which_routed_on_input_now": sum(bool(fz[k]["raised"]) and bool(cc[k]["routed_on_input"]) for k in cc),
            "routed_now_where_the_old_assertion_did_not_fire": [{"world": k[0], "row": k[1], "call": k[2]} for k in sorted(cc) if cc[k]["routed_on_input"] and not fz[k]["raised"]],
        }
    out["matrices_against_the_frozen_recording_of_note_011"] = against_frozen
    out["matrices_against_the_frozen_recording_of_note_011__reading"] = (
        "In pure Python one matrix moved: the first matrix of call 3 of world 2, row 16. Call 2 of that row is the one singular call on which the old assertion did not fire in pure Python, so the old run "
        "returned the whitened envelope there; the routing now returns the whitening-free bound, and the first matrix of the next call is built from what the call before it returned. Under the accelerator the old "
        "assertion fired on that call, so nothing moved. This is the change the routing was made for, not a new difference.")

    # 4. the accelerator now against the accelerator under the old wheel and the old routing
    old = {(r["world"], r["row"]): r for u in json.loads(FROZEN_OLD_ACCEL.read_text(encoding="utf-8"))["units"] for r in u["rows"]}
    assert set(old) == set(ac0)
    out["accelerated_now_against_the_frozen_dump_under_the_old_wheel_and_old_routing"] = {
        "all_leaves": compare_leaves(old, ac0, "old", "now"),
        "all_leaves_but_the_two_rounded_now": compare_leaves(old, ac0, "old", "now", skip=ROUNDED_NOW),
        "the_two_rounded_leaves__old_value_rounded_to_12_decimals_equals_the_new_value_on_rows": {
            leaf: sum(1 for k in old if isinstance(old[k]["leaves"].get(leaf), float) and round(old[k]["leaves"][leaf], 12) == ac0[k]["leaves"].get(leaf)) for leaf in ROUNDED_NOW},
        "scene_digests_equal_on_rows": sum(old[k]["scene_sha256_16"] == ac0[k]["scene_sha256_16"] and old[k]["volume_sha256_16"] == ac0[k]["volume_sha256_16"] for k in old),
    }
    # the old Python rows: only the fields the frozen table kept
    fz_rows = {(r["world"], r["row"]): r for r in frozen["python"]}
    pairs = (("c11_verdict", "verdict"), ("c11_reason", "reason"), ("c11_error_estimate_um", "error_estimate_um"), ("c11_ci_low_um", "nonrigid_orig_ci_low_um"), ("c11_ci_high_um", "nonrigid_orig_ci_high_um"),
             ("c11_n_final_fitted", "n_final_fitted"), ("c11_n_eff", "n_eff"), ("c11_corr_at_proposal", "corr_at_proposal"), ("c11_corr_peak", "corr_peak"),
             ("c11_n_original_eligible", "n_original_eligible"), ("c11_lost_from_original_frac", "lost_from_original_frac"))
    present = [(fa, la) for fa, la in pairs if all(fa in r for r in fz_rows.values()) and any(la in py0[k]["leaves"] for k in py0)]
    chg = [{"world": k[0], "row": k[1], "field": la, "old": fz_rows[k][fa], "now": py0[k]["leaves"].get(la, ABSENT)} for k in sorted(py0) for fa, la in present if not same(fz_rows[k][fa], py0[k]["leaves"].get(la, ABSENT))]
    out["python_now_against_the_frozen_table_under_the_old_routing"] = {"fields_compared": [la for _, la in present], "rows": len(py0), "cells_compared": len(py0) * len(present), "cells_that_changed": len(chg), "changes": chg[:40]}

    # timings
    out["seconds_per_row"] = {lab: quantiles([rr[k]["seconds"] for k in rr]) for lab, rr in (("python", py0), ("accelerated", ac0))}
    out["seconds_per_row"]["ratio_of_the_means_python_over_accelerated"] = float(np.mean([py0[k]["seconds"] for k in py0]) / np.mean([ac0[k]["seconds"] for k in ac0]))

    c = out["python_against_accelerated__every_leaf"]
    claims = {
        "the recorder changes nothing: every leaf and every counter block equal with and without it, on both backends": all(out["recorder_changes_nothing"][b]["leaves_differing"] == 0 for b in ("python", "accelerated"))
        and all(v == 90 for v in out["recorder_changes_nothing"]["counter_blocks_equal_on_rows"].values()),
        "both backends were given the same scenes": out["same_scenes"]["rows_whose_volume_and_scene_digests_agree_between_the_backends"] == 90,
        "verdict and reason are equal between the backends on all 90 rows": out["python_against_accelerated__verdicts"]["verdict_and_reason_equal_on_rows"] == 90,
        "every leaf is equal between the backends on all 90 rows": c["leaves_differing"] == 0,
        "the counter block is equal between the backends on all 90 rows": out["python_against_accelerated__counter_block"]["rows_on_which_the_block_is_equal"] == 90,
        "the same calls are routed on both backends, 23 of 660 each": routing["same_calls_routed_on_both_backends"] and routing["python"]["routed_on_input"] == routing["accelerated"]["routed_on_input"] == 23,
        "no call reached the backstop, none failed, on either backend": all(routing[b]["backstop"] == 0 and routing[b]["fallback_failed"] == 0 and routing[b]["raised_out_of_the_function"] == 0 for b in ("python", "accelerated")),
        "under the accelerator the matrices of every call equal the frozen recording of Note 011 bit for bit": against_frozen["accelerated"]["matrices_that_moved"] == [],
        "in pure Python they do too, except the first matrix of the call that follows the one call whose branch changed (world 2, row 16, call 3)":
            [(m["world"], m["row"], m["call"], m["matrix"]) for m in against_frozen["python"]["matrices_that_moved"]] == [(2, 16, 3, "A")]
            and against_frozen["python"]["routed_now_where_the_old_assertion_did_not_fire"] == [{"world": 2, "row": 16, "call": 2}],
        "every call on which the old assertion fired is routed on input now": all(v["calls_on_which_the_old_assertion_fired"] == v["of_which_routed_on_input_now"] for v in against_frozen.values()),
        "under the accelerator nothing but the two rounded audit numbers moved against the old wheel and the old routing": out["accelerated_now_against_the_frozen_dump_under_the_old_wheel_and_old_routing"]["all_leaves_but_the_two_rounded_now"]["leaves_differing"] == 0,
    }
    out["claims"] = claims
    out["all_claims_hold"] = all(claims.values())
    txt = json.dumps(out, indent=1, allow_nan=False) + "\n"
    dump_json.write_bytes(txt.encode("utf-8"))
    if not a.from_dump:  # the rows themselves, one per line, so that the comparisons can be redone without a replay
        lines = [json.dumps({"backend": lab, "recorded": recd, **{k: v for k, v in rr[key].items()}}, allow_nan=False, separators=(",", ":"))
                 for lab, recd, rr in (("python", False, py0), ("accelerated", False, ac0), ("python", True, py), ("accelerated", True, ac)) for key in sorted(rr)]
        dump_rows.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    for k, v in claims.items():
        print("ok  " if v else "FAIL", k)
    print("leaves:", {k: c[k] for k in ("rows", "leaves_compared", "rows_with_a_differing_leaf", "leaves_differing", "largest_relative_difference", "leaves_that_differ_by_name")})
    print("routing:", {b: {k: routing[b][k] for k in ("routed_on_input", "rows_with_a_routed_call", "backstop", "committed_raised")} for b in ("python", "accelerated")})
    print("ratio:", {b: {k: routing[b]["ratio_min_over_max_eigenvalue_of_A"][k] for k in ("largest_among_routed", "smallest_among_not_routed")} for b in ("python", "accelerated")})
    print("other thresholds:", routing["python"]["calls_routed_at_other_thresholds"], routing["accelerated"]["calls_routed_at_other_thresholds"])
    print("matrices between backends:", routing["matrices_bit_identical_between_the_backends"])
    print("against frozen:", against_frozen)
    print("old accel vs now:", {k: (v["leaves_differing"], v["leaves_that_differ_by_name"]) for k, v in out["accelerated_now_against_the_frozen_dump_under_the_old_wheel_and_old_routing"].items() if isinstance(v, dict) and "leaves_differing" in v})
    print("python vs frozen table:", out["python_now_against_the_frozen_table_under_the_old_routing"]["cells_that_changed"], out["python_now_against_the_frozen_table_under_the_old_routing"]["changes"][:6])
    print("seconds per row:", out["seconds_per_row"])
    print(f"{STEM}.json sha256", sha(txt.encode("utf-8")))
    return 0 if out["all_claims_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
