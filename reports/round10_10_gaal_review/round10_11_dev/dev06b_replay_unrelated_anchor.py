"""Dev 06b - REPLAY of the rehearsal's unrelated-sheets cell with the anchor diagnostics kept (`0.00 CU`).

WHY
The rehearsal's row file records only whether the cross-validated anchor passed.  On its unrelated-sheets
cell (cell 1) that anchor passed on some rows, which it never did on the flat recipe.  This script
re-evaluates cell 1 of the parents concerned and keeps what the in-sample and the held-out anchor measured
and where the four fold fits ended, so that the pass can be described and not only counted.

WHAT IT IS
A deterministic replay.  It imports the frozen rehearsal runner, restricts the committed schedule to cell 1
in process (the textures of a parent are drawn before the cell loop, so the scenes are the same), wraps the
shadow evaluator to keep its record, and asserts that every replayed row equals the row file in verdict,
reason, shadow reason and cross-validation outcome.  It draws NO new random numbers: the entropy is the
rehearsal's own (dev root `1069700`, namespace `10697001`).  `1070000` is never instantiated.  Nothing is
chosen from these rows.
"""

from __future__ import annotations

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()
ANCHOR_KEYS = ("outcome", "odd_corr", "unexpl_frac", "direct_bg_afinv_corr", "z_obs_odd", "median_phys_total_shift_um", "n_anchor_orig")
FOLD_KEYS = ("heldout_quadrant", "n_train_original", "n_test_original", "fit_valid", "lin_frob", "error_estimate_um", "vs_full_map_disagreement_median_um")
LIN_BOUND = 0.28


def replay_parent(p_idx: int) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import dev06_eight_cell_rehearsal as D6
    import gaal11_shadow_repairs as X
    import vesuvius_lab.round10_10_registration as R10

    committed_design = R10.build_paper_only_validation_design_v1010

    def _cell_1_only() -> dict[str, Any]:
        d = copy.deepcopy(committed_design())
        for p in d["parent_cell_schedule_24x8"]:
            p["cells"] = [c for c in p["cells"] if c["cell"] == 1]
        return d

    captured: list[tuple[dict[str, Any], dict[str, Any]]] = []
    shadow_eval = X.evaluate_exp1010_with_shadow

    def _keep(*a: Any, **k: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        rec, sh = shadow_eval(*a, **k)
        captured.append((rec, sh))
        return rec, sh

    R10.build_paper_only_validation_design_v1010 = _cell_1_only
    X.evaluate_exp1010_with_shadow = _keep
    try:
        rows = D6.run_parent((False, p_idx))
    finally:
        R10.build_paper_only_validation_design_v1010 = committed_design
        X.evaluate_exp1010_with_shadow = shadow_eval
    assert len(rows) == len(captured) == 6, (len(rows), len(captured))  # one pitch x two directions x three noise modes
    out = []
    for r, (rec, sh) in zip(rows, captured):
        lq = sh.get("loqo") or {}
        pa = rec.get("physical_anchor_audit") or {}
        ho = lq.get("pooled_heldout_anchor") or {}
        folds = [{k: q.get(k) for k in FOLD_KEYS} for q in (lq.get("folds") or [])]
        out.append({
            "parent": r["parent"], "texture_family": r["texture_family"], "pitch_um": r["pitch_um"], "direction": r["direction"], "mode": r["mode"],
            "verdict": r["verdict"], "reason": r["reason"], "x11_verdict": r["x11_verdict"], "x11_reason": r["x11_reason"],
            "cvq_pass": r["cvq_pass"], "lin_bound_active": r["lin_bound_active"], "error_estimate_um": r["error_estimate_um"],
            "in_sample_anchor": {k: pa.get(k) for k in ANCHOR_KEYS} if pa else None,
            "heldout_anchor": {k: ho.get(k) for k in ANCHOR_KEYS} if ho else None,
            "folds": folds,
            "n_folds_on_linear_bound": sum(1 for q in folds if q.get("lin_frob") is not None and float(q["lin_frob"]) >= LIN_BOUND - 1e-9),
            "fold_vs_full_map_disagreement_max_um": lq.get("fold_vs_full_map_disagreement_max_um"),
            "entropy_tuple": r["entropy_tuple"],
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    _, prov = G.install_world_primitives()
    src = C.out_path("dev06_eight_cell_rehearsal_simplified", prov, "_rows.csv")
    with open(src, encoding="utf-8", newline="") as fh:
        ref = [r for r in csv.DictReader(fh) if r["cell"] == "1"]
    assert len(ref) == 24 * 6, len(ref)  # in the committed schedule a parent realises cell 1 at one pitch
    parents = sorted({int(r["parent"]) for r in ref if r["cvq_pass"] == "True" or r["verdict"] in ("SUPPORT", "CONTRADICT")})
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for part in ex.map(replay_parent, parents) for r in part]
    key = lambda r: (str(r["parent"]), str(r["pitch_um"]), r["direction"], r["mode"])  # noqa: E731
    ref_by = {key(r): r for r in ref}
    norm = lambda v: "" if v is None else str(v)  # noqa: E731
    mismatch = [key(r) for r in rows if (r["verdict"], r["reason"], r["x11_reason"], norm(r["cvq_pass"])) !=
                (ref_by[key(r)]["verdict"], ref_by[key(r)]["reason"], ref_by[key(r)]["x11_reason"], ref_by[key(r)]["cvq_pass"])]
    assert not mismatch, f"replay differs from the rehearsal row file: {mismatch}"

    passed = [r for r in rows if r["cvq_pass"] is True]
    rng = lambda xs: None if not xs else [round(min(xs), 4), round(max(xs), 4)]  # noqa: E731
    summ = {
        "probe": "dev06b_replay_unrelated_anchor (deterministic replay of rehearsal cell 1; no new random draws)",
        "runtime": RT, "world_primitives": prov,
        "seed_policy": C.seed_policy(C.NS11_REHEARSAL, root=C.DEV_REHEARSAL_ROOT, note="replayed read-only; the rehearsal drew these tuples"),
        "module_sha256": {n: G.sha256_file(C.DEV_DIR / n) for n in ("dev06_eight_cell_rehearsal.py", "gaal11_shadow_repairs.py", "gaal11_noise_repair.py", "gaal11_common.py")},
        "rehearsal_rows_csv": src.name, "rehearsal_rows_csv_sha256": G.sha256_file(src),
        "parents_replayed": parents, "rows_replayed": len(rows), "rows_equal_to_the_rehearsal_row_file": len(rows) - len(mismatch),
        "unrelated_cell_all_24_parents_from_the_row_file": {
            m: {"rows": sum(1 for r in ref if r["mode"] == m),
                "rows_reaching_the_anchor": sum(1 for r in ref if r["mode"] == m and r["anchor_outcome"] != ""),
                "in_sample_anchor_consistent": sum(1 for r in ref if r["mode"] == m and r["anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"),
                "cross_validated_anchor_passed": sum(1 for r in ref if r["mode"] == m and r["cvq_pass"] == "True"),
                "parents_with_a_cross_validated_pass": sorted({int(r["parent"]) for r in ref if r["mode"] == m and r["cvq_pass"] == "True"}),
                "exp1010_decisions": sum(1 for r in ref if r["mode"] == m and r["verdict"] in ("SUPPORT", "CONTRADICT")),
                "exp1011_shadow_decisions": sum(1 for r in ref if r["mode"] == m and r["x11_verdict"] in ("SUPPORT", "CONTRADICT"))}
            for m in ("FROZEN", "N1N2", "NX")},
        "rows_where_the_cross_validated_anchor_passed": {
            "n": len(passed),
            "reason_given_by_exp1010": {k: sum(1 for r in passed if r["reason"] == k) for k in sorted({r["reason"] for r in passed})},
            "heldout_unexplained_fraction_range": rng([float(r["heldout_anchor"]["unexpl_frac"]) for r in passed]),
            "heldout_odd_corr_range": rng([float(r["heldout_anchor"]["odd_corr"]) for r in passed]),
            "heldout_direct_corr_range": rng([float(r["heldout_anchor"]["direct_bg_afinv_corr"]) for r in passed]),
            "heldout_median_physical_total_shift_um_range": rng([float(r["heldout_anchor"]["median_phys_total_shift_um"]) for r in passed]),
            "rows_with_at_least_three_of_four_fold_fits_on_the_linear_bound": sum(1 for r in passed if r["n_folds_on_linear_bound"] >= 3),
            "rows_with_any_fold_fit_on_the_linear_bound": sum(1 for r in passed if r["n_folds_on_linear_bound"] >= 1),
            "rows_where_the_in_sample_anchor_did_not_pass": sum(1 for r in passed if (r["in_sample_anchor"] or {}).get("outcome") != "CONSISTENT_PHYSICAL_ANCHOR"),
            "rows_that_became_a_decision_by_exp1011_shadow": sum(1 for r in passed if r["x11_verdict"] in ("SUPPORT", "CONTRADICT")),
        },
        "the_one_exp1010_decision_on_this_cell": [
            {k: r[k] for k in ("parent", "pitch_um", "direction", "mode", "verdict", "reason", "x11_reason", "cvq_pass", "lin_bound_active", "error_estimate_um", "in_sample_anchor", "heldout_anchor", "n_folds_on_linear_bound")}
            for r in rows if r["verdict"] in ("SUPPORT", "CONTRADICT")],
        "rows": rows,
    }
    js = C.out_path("dev06b_replay_unrelated_anchor", prov, ".json")
    sha = G.write_json(js, summ)
    print(json_line(summ))
    print(js.name, "sha256", sha)


def json_line(summ: dict[str, Any]) -> str:
    import json
    return json.dumps({k: summ[k] for k in ("parents_replayed", "rows_replayed", "rows_equal_to_the_rehearsal_row_file", "unrelated_cell_all_24_parents_from_the_row_file",
                                             "rows_where_the_cross_validated_anchor_passed", "the_one_exp1010_decision_on_this_cell")}, indent=1)


if __name__ == "__main__":
    main()
