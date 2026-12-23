"""Dev 03c - REPLAY of the package-confirmation unit(s) in which the repaired arm made a false decision (`0.00 CU`).

WHY
`dev03b` missed its pre-registered zero bar: `exp1011_shadow` made a false SUPPORT in one unit.  The row file
says that the cross-validated anchor passed there but not what it measured.  This script re-evaluates the
unit(s) concerned and keeps the in-sample and the held-out anchor records and the four fold fits.

WHAT IT IS
A deterministic replay through the frozen `dev03b_package_confirmation.run_unit_b`, with the shadow evaluator
wrapped in process so that its record is kept.  Every replayed row is asserted equal to the `dev03b` row file
(verdict, reason, shadow verdict and reason, error estimate).  NO new random numbers are drawn: the entropy
is `dev03b`'s own (audit root `1069600`, namespace `10696108`).  `1070000` is never instantiated.  Nothing is
chosen from these rows and no rule is proposed here.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()
ANCHOR_KEYS = ("outcome", "odd_corr", "unexpl_frac", "direct_bg_afinv_corr", "z_obs_odd", "median_phys_total_shift_um", "n_anchor_orig", "det_F", "cond_F")
FOLD_KEYS = ("heldout_quadrant", "n_train_original", "n_test_original", "fit_valid", "lin_frob", "error_estimate_um", "vs_full_map_disagreement_median_um")
ROW_KEYS = ("world", "family", "pitch_um", "geometry", "noise_model", "material", "direction", "proposal_label", "truth_class", "mode", "verdict", "reason", "x11_verdict", "x11_reason",
            "error_estimate_um", "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "n_final_fitted", "n_eff", "cvq_pass", "lin_bound_active", "bg_var_used",
            "target_px_with_separation_below_1vx_frac", "entropy_tuple")


def replay_unit(task: tuple) -> list[dict[str, Any]]:
    G.assert_governed_runtime()
    import dev03b_package_confirmation as B
    import gaal11_shadow_repairs as X

    captured: list[tuple[dict[str, Any], dict[str, Any]]] = []
    shadow_eval = X.evaluate_exp1010_with_shadow

    def _keep(*a: Any, **k: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        rec, sh = shadow_eval(*a, **k)
        captured.append((rec, sh))
        return rec, sh

    X.evaluate_exp1010_with_shadow = _keep
    try:
        rows = B.run_unit_b(task)
    finally:
        X.evaluate_exp1010_with_shadow = shadow_eval
    assert len(rows) == len(captured), (len(rows), len(captured))
    out = []
    for r, (rec, sh) in zip(rows, captured):
        lq = sh.get("loqo") or {}
        pa = rec.get("physical_anchor_audit") or {}
        ho = lq.get("pooled_heldout_anchor") or {}
        d = {k: r.get(k) for k in ROW_KEYS}
        d["in_sample_anchor"] = {k: pa.get(k) for k in ANCHOR_KEYS} if pa else None
        d["heldout_anchor"] = {k: ho.get(k) for k in ANCHOR_KEYS} if ho else None
        d["folds"] = [{k: q.get(k) for k in FOLD_KEYS} for q in (lq.get("folds") or [])]
        d["fold_vs_full_map_disagreement_max_um"] = lq.get("fold_vs_full_map_disagreement_max_um")
        out.append(d)
    return out


def main() -> None:
    import dev03b_package_confirmation as B

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    _, prov = G.install_world_primitives()
    src = C.out_path("dev03b_package_confirmation", prov, "_rows.csv")
    with open(src, encoding="utf-8", newline="") as fh:
        ref = list(csv.DictReader(fh))
    units = sorted({(int(r["world"]), r["family"]) for r in ref if r["x11_false_decision"] == "True"})
    tasks = [(B.NS11_PACKAGE_CONFIRM, w, fam) for w, fam in units]
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(tasks)))) as ex:
        rows = [r for part in ex.map(replay_unit, tasks) for r in part]
    key = lambda r: (str(r["world"]), r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"], r["proposal_label"], r["mode"])  # noqa: E731
    ref_by = {key(r): r for r in ref}
    norm = lambda v: "" if v is None else str(v)  # noqa: E731

    def _same(r: dict[str, Any]) -> bool:
        o = ref_by[key(r)]
        est_ok = (norm(r["error_estimate_um"]) == o["error_estimate_um"]) or (o["error_estimate_um"] != "" and r["error_estimate_um"] is not None
                                                                              and abs(float(o["error_estimate_um"]) - float(r["error_estimate_um"])) < 1e-3)
        return (r["verdict"], r["reason"], r["x11_verdict"], r["x11_reason"]) == (o["verdict"], o["reason"], o["x11_verdict"], o["x11_reason"]) and est_ok

    mismatch = [key(r) for r in rows if not _same(r)]
    assert not mismatch, f"replay differs from the dev03b row file: {mismatch[:5]}"
    nc = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    keep = [r for r in nc if r["cvq_pass"] is True or r["verdict"] in ("SUPPORT", "CONTRADICT")]
    summ = {
        "probe": "dev03c_replay_package_false_support (deterministic replay of dev03b units; no new random draws)",
        "runtime": RT, "world_primitives": prov,
        "seed_policy": C.seed_policy(B.NS11_PACKAGE_CONFIRM, note="replayed read-only; dev03b drew these tuples"),
        "module_sha256": {n: G.sha256_file(C.DEV_DIR / n) for n in ("dev03b_package_confirmation.py", "dev03_lattice_cross.py", "gaal11_shadow_repairs.py", "gaal11_noise_repair.py", "gaal11_lattice_lib.py", "gaal11_common.py")},
        "dev03b_rows_csv": src.name, "dev03b_rows_csv_sha256": G.sha256_file(src),
        "units_replayed": [f"world {w} {fam}" for w, fam in units], "rows_replayed": len(rows), "rows_equal_to_the_dev03b_row_file": len(rows) - len(mismatch),
        "false_decisions_by_exp1011_shadow": [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE" and r["x11_verdict"] in ("SUPPORT", "CONTRADICT")],
        "no_correspondence_rows_where_the_cross_validated_anchor_passed_or_exp1010_decided": keep,
        "true_shift_rows_of_the_same_unit_for_scale": {
            "n_with_heldout_anchor": sum(1 for r in rows if r["truth_class"] != "NO_CORRESPONDENCE" and r["heldout_anchor"]),
            "heldout_median_physical_total_shift_um_range": (lambda v: None if not v else [round(min(v), 3), round(max(v), 3)])(
                [float(r["heldout_anchor"]["median_phys_total_shift_um"]) for r in rows if r["truth_class"] != "NO_CORRESPONDENCE" and r["heldout_anchor"] and r["heldout_anchor"].get("median_phys_total_shift_um") is not None]),
            "heldout_unexplained_fraction_range": (lambda v: None if not v else [round(min(v), 4), round(max(v), 4)])(
                [float(r["heldout_anchor"]["unexpl_frac"]) for r in rows if r["truth_class"] != "NO_CORRESPONDENCE" and r["heldout_anchor"] and r["heldout_anchor"].get("unexpl_frac") is not None]),
        },
    }
    js = C.out_path("dev03c_replay_package_false_support", prov, ".json")
    sha = G.write_json(js, summ)
    import json
    print(json.dumps({k: summ[k] for k in ("units_replayed", "rows_replayed", "rows_equal_to_the_dev03b_row_file", "true_shift_rows_of_the_same_unit_for_scale")}))
    for r in keep:
        print(json.dumps({k: r[k] for k in ("geometry", "noise_model", "direction", "proposal_label", "mode", "verdict", "reason", "x11_reason", "error_estimate_um", "cvq_pass", "in_sample_anchor", "heldout_anchor", "folds")}))
    print(js.name, "sha256", sha)


if __name__ == "__main__":
    main()
