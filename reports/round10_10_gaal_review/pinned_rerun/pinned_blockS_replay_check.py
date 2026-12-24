"""Block S (a common field sheared along the normal) on the real verifier: what the repaired arm does with it (`0.00 CU`).

The pinned rerun of first-round Block S (`probe01_blockS_rows.csv` in this directory) is where `exp1010` made false
decisions that the stand-in worlds did not produce.  The frozen replay script `dev01_anchor_replay.py --block S`
re-evaluates the SAME worlds (same entropy, same verifier) with `exp1011_shadow` paired to `exp1010` on every row.
This script joins the two row files, checks that the replay reproduces the `exp1010` verdicts of the rerun exactly,
and tabulates what the cross-validated anchor and the linear-bound flag did on the rows where `exp1010` erred.

It reads two row files and counts.  It draws nothing and evaluates nothing.

    python -B -W error::RuntimeWarning pinned_blockS_replay_check.py
"""

from __future__ import annotations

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
ARM = "exp1010_m3_physical_anchor_shadow"
DEC = ("SUPPORT", "CONTRADICT")


def _f(x: str) -> Any:
    return None if x in ("", "None", None) else round(float(x), 4)


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return False


def main() -> int:
    rt = G.assert_governed_runtime()
    p_first = HERE / "probe01_blockS_rows.csv"
    p_replay = DEV_DIR / "dev01_replay_blockS_pinned_rows.csv"
    if not (p_first.exists() and p_replay.exists()):
        print("missing input:", [str(p.name) for p in (p_first, p_replay) if not p.exists()])
        return 2
    key = lambda r: (str(int(float(r["world"]))), r["family"], r["material"], r["offset_label"], r["direction"])  # noqa: E731
    first = {key(r): r for r in csv.DictReader(p_first.open(newline="", encoding="utf-8")) if r["method"] == ARM}
    replay = list(csv.DictReader(p_replay.open(newline="", encoding="utf-8")))

    mism: list[dict[str, Any]] = []
    joined = 0
    for r in replay:
        fr = first.get(key(r))
        if fr is None:
            mism.append({"row": list(key(r)), "why": "not in the rerun row file"})
            continue
        joined += 1
        for k_new, k_old in (("exp1010_verdict", "verdict"), ("exp1010_reason", "reason"), ("anchor_outcome", "anchor_outcome"), ("anchor_unexpl_frac", "anchor_unexpl_frac"),
                             ("anchor_odd_corr", "anchor_odd_corr"), ("error_estimate_um", "error_estimate_um"), ("volume_sha256_16", "volume_sha256_16")):
            if not _same(r[k_new], fr[k_old]):
                mism.append({"row": list(key(r)), "field": k_new, "replay": r[k_new], "rerun": fr[k_old]})

    unit = lambda r: (r["world"], r["family"])  # noqa: E731
    units = sorted({unit(r) for r in replay})
    bad10 = [r for r in replay if r["exp1010_verdict"] in DEC]  # every row of Block S lacks sheet correspondence by the battery's labelling rule
    bad11 = [r for r in replay if r["x11_verdict"] in DEC]
    cons = [r for r in replay if r["anchor_consistent"] == "True"]
    cons_cv = [r for r in cons if r["cvq_available"] == "True"]

    def _detail(r: dict[str, str]) -> dict[str, Any]:
        return {"world": int(float(r["world"])), "family": r["family"], "pitch_um": float(r["pitch_um"]), "material": r["material"], "shear_um_per_vx": _f(r["shear_um_per_vx"]),
                "surface_apparent_shift_um": _f(r["surface_apparent_shift_um"]), "offset_label": r["offset_label"], "direction": r["direction"],
                "exp1010_verdict": r["exp1010_verdict"], "error_estimate_um": _f(r["error_estimate_um"]), "x11_verdict": r["x11_verdict"], "x11_reason": r["x11_reason"],
                "in_sample": {"unexpl_frac": _f(r["anchor_unexpl_frac"]), "odd_corr": _f(r["anchor_odd_corr"]), "direct_corr": _f(r["anchor_direct_corr"]), "median_total_shift_um": _f(r["anchor_median_total_shift_um"]), "det_F": _f(r["anchor_det_F"])},
                "held_out": {"available": r["cvq_available"], "pass": r["cvq_pass"], "unexpl_frac": _f(r["cvq_unexpl_frac"]), "odd_corr": _f(r["cvq_odd_corr"]), "direct_corr": _f(r["cvq_direct_corr"]),
                             "median_total_shift_um": _f(r["cvq_median_total_shift_um"]), "fold_vs_full_max_um": _f(r["cvq_fold_vs_full_max_um"])},
                "lin_frob": _f(r["lin_frob"]), "lin_bound_active": r["lin_bound_active"],
                "landmarks_fitted_of_original": [int(float(r["n_final_fitted"])) if r["n_final_fitted"] else None, int(float(r["n_original_eligible"])) if r["n_original_eligible"] else None]}

    by_mat: dict[str, Any] = {}
    for mat in sorted({r["material"] for r in replay}):
        rr = [r for r in replay if r["material"] == mat]
        cc = [r for r in rr if r["anchor_consistent"] == "True"]
        by_mat[mat] = {"rows": len(rr), "in_sample_anchor_consistent": len(cc), "of_which_held_out_evaluated": sum(1 for r in cc if r["cvq_available"] == "True"),
                       "of_which_held_out_consistent": sum(1 for r in cc if r["cvq_pass"] == "True"), "exp1010_decisions": sum(1 for r in rr if r["exp1010_verdict"] in DEC),
                       "exp1011_shadow_decisions": sum(1 for r in rr if r["x11_verdict"] in DEC), "rows_with_fit_on_linear_bound": sum(1 for r in rr if r["lin_bound_active"] == "True")}

    body = {
        "script": "pinned_blockS_replay_check", "runtime": rt,
        "inputs": {p_first.name: G.sha256_file(p_first), "round10_11_dev/" + p_replay.name: G.sha256_file(p_replay)},
        "labelling_rule": "every material of Block S is a common field sheared along the normal over unrelated sheets (or alone); no row has sheet-to-sheet correspondence, so any signed decision is false by the battery's rule",
        "replay_reproduces_the_rerun": {"rows_replayed": len(replay), "rows_joined": joined, "mismatches": len(mism), "first_mismatches": mism[:10]},
        "units": len(units),
        "exp1010": {"false_decision_rows": len(bad10), "units_with_any": len({unit(r) for r in bad10}), "by_verdict": dict(Counter(r["exp1010_verdict"] for r in bad10)),
                    "by_material": dict(Counter(r["material"] for r in bad10)), "by_offset": dict(Counter(r["offset_label"] for r in bad10)), "by_pitch": dict(Counter(r["pitch_um"] for r in bad10))},
        "exp1011_shadow": {"false_decision_rows": len(bad11), "units_with_any": len({unit(r) for r in bad11}), "by_verdict": dict(Counter(r["x11_verdict"] for r in bad11)),
                           "reason_given_on_the_exp1010_false_rows": dict(Counter(r["x11_reason"] for r in bad10))},
        "anchor_on_rows_without_correspondence": {
            "in_sample_consistent_rows": len(cons), "in_sample_consistent_units": len({unit(r) for r in cons}),
            "held_out_evaluated": len(cons_cv), "held_out_consistent": sum(1 for r in cons_cv if r["cvq_pass"] == "True"),
            "held_out_consistent_units": len({unit(r) for r in cons_cv if r["cvq_pass"] == "True"}),
            "rows_with_fit_on_linear_bound_among_in_sample_consistent": sum(1 for r in cons if r["lin_bound_active"] == "True"),
            "exp1010_reason_on_held_out_consistent_rows": dict(Counter(r["exp1010_reason"] for r in cons_cv if r["cvq_pass"] == "True")),
        },
        "by_material": by_mat,
        "exp1010_false_rows": [_detail(r) for r in bad10],
        "exp1011_shadow_false_rows": [_detail(r) for r in bad11],
    }
    sha = G.write_json(HERE / "pinned_blockS_replay_check.json", body)
    for k in ("replay_reproduces_the_rerun", "exp1010", "exp1011_shadow", "anchor_on_rows_without_correspondence"):
        print(k, {kk: vv for kk, vv in body[k].items() if kk != "first_mismatches"})
    for m, v in by_mat.items():
        if v["in_sample_anchor_consistent"] or v["exp1010_decisions"]:
            print("  ", m, v)
    print("pinned_blockS_replay_check.json sha256", sha)
    return 0 if not mism else 3


if __name__ == "__main__":
    sys.exit(main())
