"""Dev 03b - CONFIRMATION that the noise repair is safe only together with the cross-validated anchor (`0.00 CU`).

WHERE THIS STANDS
`dev03 --part cross` (namespace `10696103`, 16 units) answered its safety question with a result I had not
predicted.  Half-way between voxels the committed pipeline decides nothing, because the inflated noise estimate
stops every row at Station 1.  Both repaired estimates let those rows through, and on them the frozen arm
`exp1010` made false SUPPORTs on the material without correspondence in 3 of 16 units (4 of 16 over all
positions, one of them with the committed code).  The cross-validated anchor (`exp1011_shadow`) removed all ten
rows and made no false decision in any cell.  Sixteen units bound its per-unit rate only at 17 %.

That was a question, not a bar.  This run exposes the claim to fresh entropy with a bar.

WHAT IS FROZEN
The unit function of `dev03_lattice_cross.py`, called unchanged; `gaal11_lattice_lib.py`,
`gaal11_noise_repair.py` and `gaal11_shadow_repairs.py`, byte for byte (digests in
`dev03b_design_freeze.json`).  Only the two module constants that select lattice positions and estimator modes
are narrowed, inside each worker, before the unit function is called:
    lattice position   HALF_VOXEL only (the position where the committed pipeline is silent)
    estimator modes    N1N2 (minimal repair) and NX (consistent repair)
Everything else is as in the cross: both geometries, white and correlated noise, both materials
(`known_shift18` and `common80_amp_unrelated`), both directions, two proposals: 64 rows per unit.
Audit root `1069600`, NEW namespace `10696108` (`--selftest` uses `10696105`, source ids 700 + world).

ENDPOINTS, AND WHAT COUNTS AS FAILING (written before namespace `10696108` was drawn)
  P1  safety of the package, PRIMARY.  Units (world x family) with ANY false decision by `exp1011_shadow`
      under either repaired estimate.  Bar: zero.
  P2  the hazard, prediction.  Units with any false decision by `exp1010` under either repaired estimate.
      `dev03` showed 3 of 16 at this position.  Prediction: at least one unit.  If the true rate were 3 in 16,
      32 units would show at least one with probability `1 - (13/16)^32 > 0.99`.  If none is seen, the `dev03`
      observation did not replicate and that is what will be reported.
  P3  read-out: the shadow's reason on every false row of `exp1010`; the fraction of `exp1010`'s correct
      decisions on the true-shift material that the shadow keeps (no bar; `dev03` gave 0.995).
  An evaluator exception or a failed unit fails the run.

SIZE.  16 worlds x 2 families = 32 units.  That is what the remaining wall time of this session allows, not a
power calculation: zero events in 32 units bound the per-unit rate at 8.9 % (one-sided 95 %).

`1070000` is never instantiated.  No rule, gate or threshold is changed or chosen from these rows.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import gaal11_common as C

G = C.G

NS11_PACKAGE_CONFIRM = 10696108  # new second-slot namespace under the audit root; not used by any earlier run
POSITIONS = ("HALF_VOXEL",)
MODES = {"EXACT_LATTICE": (), "ON_LATTICE": (), "HALF_VOXEL": ("N1N2", "NX")}
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
DEC = ("SUPPORT", "CONTRADICT")


def _narrow() -> Any:
    """Narrow the two selection constants of the frozen runner (in this process only) and return the module."""
    import dev03_lattice_cross as D3

    D3.PHASES = POSITIONS
    D3.PHASE_MODES = dict(MODES)
    return D3


def run_unit_b(args: tuple) -> list[dict[str, Any]]:
    ns, world, family = args
    return _narrow().run_unit(("cross", ns, world, family))


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    units = sorted({(r["world"], r["family"]) for r in rows})
    assert len(units) == n_units, (len(units), n_units)
    bad10 = [r for r in rows if r["false_decision"]]
    bad11 = [r for r in rows if r["x11_false_decision"]]
    u10 = sorted({(r["world"], r["family"]) for r in bad10})
    u11 = sorted({(r["world"], r["family"]) for r in bad11})
    tr = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG")]
    nc = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    ok10 = [r for r in tr if r["verdict"] in DEC and not r["false_decision"]]
    kept = [r for r in ok10 if r["x11_verdict"] == r["verdict"]]
    by_mode: dict[str, Any] = {}
    for m in MODES["HALF_VOXEL"]:
        sel = [r for r in rows if r["mode"] == m]
        by_mode[m] = {
            "rows": len(sel), "landmark_loss_exits": sum(1 for r in sel if r["reason"] == "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"),
            "exp1010_decisions": sum(1 for r in sel if r["verdict"] in DEC), "exp1010_false_rows": sum(1 for r in sel if r["false_decision"]),
            "exp1010_units_with_any_false": len({(r["world"], r["family"]) for r in sel if r["false_decision"]}),
            "exp1011_decisions": sum(1 for r in sel if r["x11_verdict"] in DEC), "exp1011_false_rows": sum(1 for r in sel if r["x11_false_decision"]),
            "exp1011_units_with_any_false": len({(r["world"], r["family"]) for r in sel if r["x11_false_decision"]}),
        }
    keep_cols = ("world", "family", "pitch_um", "volume_side_vx", "geometry", "noise_model", "material", "direction", "proposal_label", "truth_class", "mode",
                 "verdict", "reason", "x11_verdict", "x11_reason", "n_original_eligible", "n_final_fitted", "error_estimate_um", "nonrigid_orig_ci_high_um",
                 "anchor_unexpl_frac", "cvq_available", "cvq_unexpl_frac", "lin_bound_active")
    return {
        "n_rows": len(rows), "n_independent_units": n_units, "true_shift_rows": len(tr), "no_correspondence_rows": len(nc),
        "P1_primary": {
            "units_with_any_false_decision_by_exp1011_shadow": len(u11), "false_rows": len(bad11), "bar_zero_met": bool(len(u11) == 0),
            "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u11), n_units), 4),
            "false_rows_listed": [{k: r.get(k) for k in keep_cols} for r in bad11][:60],
        },
        "P2_hazard": {
            "units_with_any_false_decision_by_exp1010": len(u10), "false_rows": len(bad10), "prediction_at_least_one_unit_met": bool(len(u10) >= 1),
            "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u10), n_units), 4),
            "false_rows_by_verdict": dict(Counter(r["verdict"] for r in bad10)), "false_rows_by_truth_class": dict(Counter(r["truth_class"] for r in bad10)),
            "false_rows_by_mode": dict(Counter(r["mode"] for r in bad10)), "false_rows_by_noise": dict(Counter(r["noise_model"] for r in bad10)),
            "false_rows_by_proposal": dict(Counter(r["proposal_label"] for r in bad10)), "false_rows_by_family": dict(Counter(r["family"] for r in bad10)),
            "units_listed": [f"world {w} {f[:2]}" for w, f in u10],
            "false_rows_listed": [{k: r.get(k) for k in keep_cols} for r in bad10][:60],
        },
        "P3_readout": {
            "shadow_reason_on_exp1010_false_rows": dict(Counter(r["x11_reason"] for r in bad10)),
            "exp1010_correct_decisions_on_true_shift": len(ok10), "kept_by_exp1011_shadow": len(kept), "fraction_kept": None if not ok10 else round(len(kept) / len(ok10), 4),
            "exp1010_wrong_sign_on_true_shift": sum(1 for r in tr if r["false_decision"]), "exp1011_wrong_sign_on_true_shift": sum(1 for r in tr if r["x11_false_decision"]),
        },
        "by_mode": by_mode,
        "fold_fit_exceptions_total": sum(int(r["fold_fit_exceptions_n"] or 0) for r in rows),
        "evaluator_exception_rows": sum(1 for r in rows if r["verdict"] == "EXCEPTION"),
    }


def main() -> None:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selftest", action="store_true", help="code-path check on the SELFTEST namespace, source ids 700 + world")
    a = ap.parse_args()
    import gaal11_noise_repair as NR
    import gaal11_shadow_repairs as X

    D3 = _narrow()
    _, prov = G.install_world_primitives()
    ns = C.NS11_SELFTEST if a.selftest else NS11_PACKAGE_CONFIRM
    tasks = [(ns, (700 + w) if a.selftest else w, fam) for w in range(a.worlds) for fam in FAMILIES]
    sw = G.Stopwatch()
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_unit_b, t): t for t in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fu.result())
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} done {futs[fu][1:]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                failed.append({"unit": [str(x) for x in futs[fu][1:]], "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                print(f"[{sw.s():8.1f}s] unit {i}/{len(tasks)} FAILED {futs[fu][1:]} {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    stem = "dev03b_selftest_package_confirmation" if a.selftest else "dev03b_package_confirmation"
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in D3.CROSS_COLS[:15]))
    csv_path = C.out_path(stem, prov, "_rows.csv")
    csv_sha = D3._write_csv(csv_path, D3.CROSS_COLS, rows)
    body = summarise(rows, len(tasks) - len(failed)) if rows else {}
    summary = {
        "script": "dev03b_package_confirmation", "is_selftest_not_the_preregistered_run": bool(a.selftest), "runtime": rt, "world_primitives": prov,
        "noise_repair_spec": NR.SPEC_NOISE, "shadow_spec_id": X.SPEC["spec_id"],
        "module_sha256": {n: G.sha256_file(C.DEV_DIR / n) for n in ("dev03_lattice_cross.py", "gaal11_lattice_lib.py", "gaal11_noise_repair.py", "gaal11_shadow_repairs.py", "gaal11_common.py", "dev03b_package_confirmation.py")},
        "positions": list(POSITIONS), "modes": list(MODES["HALF_VOXEL"]),
        "seed_policy": C.seed_policy(ns, note="source id = world id (700 + world in the self-test), cell id = family index; namespace 10696108 is defined in this script"),
        "worlds": a.worlds, "families": list(FAMILIES), "elapsed_s": sw.s(), "units_failed_to_run": failed,
        "rows_csv": csv_path.name, "rows_csv_sha256": csv_sha,
        **body,
    }
    js_path = C.out_path(stem, prov, "_summary.json")
    sha = G.write_json(js_path, summary)
    print("n_rows", len(rows), "units", len(tasks), "elapsed_s", round(sw.s(), 1), "failed", failed)
    if body:
        print("P1", {k: v for k, v in body["P1_primary"].items() if k != "false_rows_listed"})
        for r in body["P1_primary"]["false_rows_listed"]:
            print("    P1 false row", r)
        print("P2", {k: v for k, v in body["P2_hazard"].items() if k != "false_rows_listed"})
        for r in body["P2_hazard"]["false_rows_listed"]:
            print("    P2 false row", {k: r[k] for k in ("world", "family", "pitch_um", "geometry", "noise_model", "direction", "proposal_label", "mode", "verdict", "x11_verdict", "x11_reason", "anchor_unexpl_frac", "cvq_unexpl_frac")})
        print("P3", body["P3_readout"])
        for m, v in body["by_mode"].items():
            print(m, v)
        print("fold_fit_exceptions_total", body["fold_fit_exceptions_total"], "evaluator exceptions", body["evaluator_exception_rows"])
    print(js_path.name, "sha256", sha)
    if failed or (body and body["evaluator_exception_rows"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
