"""Replay ONE unit of the pinned mixture battery (first-round Block M) with the repaired arm alongside (`0.00 CU`).

The frozen replay script `dev01_anchor_replay.py` covers Blocks R, S, T and the amplification battery, not Block M.
This script does for one Block M unit what that script does for the others: it rebuilds the world with the frozen
builder `probe03_mixture_battery.build_world_M` (same entropy tuple as the rerun, so the same world), evaluates
every case in both directions through `gaal11_flat_lib.evaluate_world` (frozen `exp1010` plus `exp1011_shadow`),
checks that `exp1010` reproduces the rows the pinned rerun wrote, and tabulates what the repaired arm did.

No new entropy is drawn: the namespace is the first-round one, reused on purpose (a replay).

    python -B -W error::RuntimeWarning pinned_blockM_replay_unit.py --world 3 --family F4_bandpass_warped
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G
DEC = ("SUPPORT", "CONTRADICT")


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--family", required=True)
    a = ap.parse_args()

    import gaal11_flat_lib as F
    import gaal11_shadow_repairs as X
    import probe03_mixture_battery as P3  # frozen first-round script, imported read-only for its world builder

    assert not bool(F.PROV.get("is_standin", True)), "this replay is of the pinned rerun: the real verifier is required"
    assert Path(P3.__file__).resolve().parent == C.FROZEN_DIR, "the world builder must be the frozen first-round one"
    sw = G.Stopwatch()
    w = P3.build_world_M("M", a.world, a.family)
    w["source"], w["stratum"] = "first_round_replay", "plain"
    rows = F.evaluate_world(w, F.L.FROZEN_N_NULL_10_10)

    # does `exp1010` here reproduce what the rerun wrote for this unit?
    csv.field_size_limit(2**31 - 1)
    with (HERE / "probe03_blockM_rows.csv").open(newline="", encoding="utf-8") as fh:
        ref = {(r["material"], r["offset_label"], r["direction"]): r for r in csv.DictReader(fh)
               if r["method"] == "exp1010_m3_physical_anchor_shadow" and int(r["world"]) == a.world and r["family"] == a.family}
    mism, joined = [], 0
    for r in rows:
        q = ref.get((r["material"], r["offset_label"], r["direction"]))
        if q is None:
            mism.append({"key": [r["material"], r["offset_label"], r["direction"]], "what": "row missing in the rerun file"})
            continue
        joined += 1
        # the rerun file stores the estimate to four decimals, so the comparison allows that rounding and no more
        same_est = (q["error_estimate_um"] in ("", "None") and r["error_estimate_um"] is None) or (
            q["error_estimate_um"] not in ("", "None") and r["error_estimate_um"] is not None and abs(float(q["error_estimate_um"]) - float(r["error_estimate_um"])) <= 6e-5)
        if q["verdict"] != r["exp1010_verdict"] or q["reason"] != r["exp1010_reason"] or not same_est or q["volume_sha256_16"] != r["volume_sha256_16"]:
            mism.append({"key": [r["material"], r["offset_label"], r["direction"]], "rerun": [q["verdict"], q["reason"], q["error_estimate_um"]], "replay": [r["exp1010_verdict"], r["exp1010_reason"], r["error_estimate_um"]]})

    bad10 = [r for r in rows if bool(r["exp1010_false_decision"])]
    bad11 = [r for r in rows if bool(r["x11_false_decision"])]
    ok10 = [r for r in rows if r["exp1010_verdict"] in DEC and not bool(r["exp1010_false_decision"])]
    ok11 = [r for r in rows if r["x11_verdict"] in DEC and not bool(r["x11_false_decision"])]
    keep = ("material", "truth_class", "offset_label", "direction", "true_error_um", "exp1010_verdict", "x11_verdict", "x11_reason", "error_estimate_um", "anchor_unexpl_frac", "anchor_odd_corr", "anchor_direct_corr",
            "anchor_median_total_shift_um", "cvq_pass", "cvq_unexpl_frac", "cvq_odd_corr", "cvq_direct_corr", "cvq_median_total_shift_um", "cvq_fold_vs_full_max_um", "lin_frob", "lin_bound_active", "n_final_fitted", "p_out_op_null")
    stem = f"pinned_blockM_replay_unit_w{a.world}_{a.family.split('_')[0]}"
    csv_sha = F.write_rows_csv(HERE / f"{stem}_rows.csv", rows)
    body = {
        "script": "pinned_blockM_replay_unit", "runtime": rt, "world_primitives": F.PROV, "spec": X.SPEC,
        "seed_policy": {"root": C.AUDIT_ROOT, "namespace": "first-round Block M namespace reused on purpose (replay)", "entropy_tuple": w["entropy_tuple"], "reserved_validation_roots_spent": False},
        "unit": {"block": "M", "world": a.world, "family": a.family, "pitch_um": w["pitch"]}, "n_rows": len(rows), "elapsed_s": sw.s(), "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha,
        "exp1010_reproduces_the_rerun": {"rows_joined": joined, "mismatches": len(mism), "first_mismatches": mism[:5]},
        "exp1010": {"false_decision_rows": len(bad10), "by_verdict": dict(Counter(r["exp1010_verdict"] for r in bad10)), "correct_decisions": len(ok10)},
        "exp1011_shadow": {"false_decision_rows": len(bad11), "by_verdict": dict(Counter(r["x11_verdict"] for r in bad11)), "correct_decisions": len(ok11),
                           "reason_given_on_the_exp1010_false_rows": dict(Counter(r["x11_reason"] for r in bad10)),
                           "correct_decisions_of_exp1010_removed": sum(1 for r in ok10 if r["x11_verdict"] not in DEC)},
        "false_decision_rows_of_exp1010": [{k: r[k] for k in keep} for r in bad10],
        "frozen_paired_summary": F.summarise(rows, 1),
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", body)
    for k in ("unit", "n_rows", "elapsed_s", "exp1010_reproduces_the_rerun", "exp1010", "exp1011_shadow"):
        print(k, body[k])
    for r in body["false_decision_rows_of_exp1010"]:
        print("  ", r)
    print(f"{stem}_summary.json sha256", sha)
    return 3 if mism else 0


if __name__ == "__main__":
    sys.exit(main())
