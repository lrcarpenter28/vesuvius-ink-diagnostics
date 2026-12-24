"""POST HOC, ON WORLDS ALREADY SEEN: layer `x13` on the worlds of the lifting battery (Run A).

Run E tests the lag test on flat charts near the lattice under the committed noise estimate.  The lifting battery has
what Run E lacks: curved charts, sheets in contact, correlated voxel noise, charts half a voxel off the lattice and
the consistent noise estimate.  This script reads what the lag test costs there, on worlds that were drawn and scored
before the lag test was frozen:

  * the units of Run A (namespace `10696114`, already drawn) are built again from the same entropy with the frozen
    cell list, restricted to the consistent estimate and to the static-common rows and the true shifts of 15 and
    18 um (the rows of bars L1 and L2b), and evaluated with the lag layer installed;
  * every column Run A wrote for those rows must come out identical, character for character;
  * what `x13` removes from the decisions of `x12` is tabulated by geometry, noise model, lattice position and pitch.

No bar.  Nothing here was pre-registered.  `x13` can only remove decisions of `x12`, so on the safety rows it cannot do
worse than `x12` did in Run A; what is measured here is cost.

    python -B -W error::RuntimeWarning n9_posthoc_x13_on_lifting_worlds.py --workers 7 [--worlds 24]
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_pool as P  # noqa: E402
import gaal12_worlds as W  # noqa: E402
import gaal13_lag as V2  # noqa: E402
import n9_lifting_bar as LB  # noqa: E402  (frozen: namespace, cell list)

G = A.G
STEM = "n9_posthoc_x13_on_lifting_worlds"
ROWS_A = HERE / "n9_lifting_bar_rows.csv"
SHIFTS_HERE = (15.0, 18.0)
KEY = ("world", "family", "lattice_phase", "geometry", "noise_model", "material", "direction", "proposal_label", "noise_mode")
LIMITS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70)


def cells_here() -> tuple:
    return tuple({**c, "modes": (LB.ARM_MODE,)} for c in LB.cells(False) if (c["shift_um"] is None or float(c["shift_um"]) in SHIFTS_HERE))


def _unit(args: tuple) -> list[dict[str, Any]]:
    world, family = args
    G.assert_governed_runtime()
    A.refuse_reserved(LB.NS_LIFTING, world)
    import gaal11_lattice_lib as LL
    import vesuvius_lab.round10_10_registration as R10

    V2.install()
    assert V2.load_spec() is not None, "freeze the lag test first"
    cv, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the real verifier is required"
    f = LL.unit_fields(cv, LB.NS_LIFTING, world, family)  # a world of Run A: already drawn, nothing fresh
    rows = W.eval_lattice_cells(cv, f, cells_here(), R10.FROZEN_N_NULL_10_10, stencil_policy="x11g_decided", span_spec=A.load_span_spec(), battery="A_lifting_bar")
    assert all("x13_verdict" in r for r in rows), "the lag layer did not reach the rows"
    return rows


def _read(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _ok(r: dict[str, Any], col: str) -> bool:
    return bool(r[col] in A.DEC and not A.is_false_decision(str(r[col]), str(r["truth_class"])))


def main() -> int:
    runtime = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--worlds", type=int, default=LB.N_WORLDS, help="the first N worlds of Run A (both families each)")
    a = ap.parse_args()
    assert V2.SPEC_FILE.exists() and A.SPAN_SPEC_FILE.exists() and ROWS_A.exists(), "both guards must be frozen and Run A finished"
    spec2 = V2.load_spec()
    tasks = [(w, fam) for w in range(a.worlds) for fam in LB.FAMILIES]
    stamp = {"script": Path(__file__).name, "modules": A.module_digests({"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "gaal13_lag.py": HERE, "n9_lifting_bar.py": HERE, Path(__file__).name: HERE}),
             "spec": G.sha256_file(A.SPAN_SPEC_FILE), "spec_v2": G.sha256_file(V2.SPEC_FILE), "rows_a": G.sha256_file(ROWS_A), "worlds": a.worlds}
    parts = HERE / f"{STEM}_parts"
    res, failed, ledger = P.run_units(_unit, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[0]:04d}_{t[1][:2]}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]]
    cols = W.LATTICE_COLS + A.ARM_COLS + V2.LAG_COLS
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in KEY))
    sha = A.write_rows_csv(HERE / f"{STEM}_rows.csv", rows, cols)

    mine = {tuple(r[k] for k in KEY): r for r in _read(HERE / f"{STEM}_rows.csv")}  # read back, so that both sides went through the same writer
    assert len(mine) == len(rows), "the row key is not unique"
    ref = {tuple(r[k] for k in KEY): r for r in _read(ROWS_A)}
    frozen_cols = W.LATTICE_COLS + A.ARM_COLS
    missing = [list(k) for k in mine if k not in ref]
    mism = [{"row": list(k), "column": c, "run_a": ref[k][c], "here": r[c]} for k, r in mine.items() if k in ref for c in frozen_cols if r[c] != ref[k][c]]

    def _larger(r: dict[str, Any], key: str) -> Any:
        x, y = r[f"drop1_{key}"], r[f"drop2_{key}"]
        return None if (x is None or y is None) else max(float(x), float(y))

    def _q(vals: list[float]) -> Any:
        return None if not vals else {"n": len(vals), "min": round(min(vals), 4), "q05": round(float(np.quantile(vals, 0.05)), 4), "median": round(float(np.median(vals)), 4),
                                      "q95": round(float(np.quantile(vals, 0.95)), 4), "max": round(max(vals), 4)}

    def _lag_keep(r: dict[str, Any], lim: float) -> bool:
        return bool(V2.lag_guard_decision(r, {"tests": [{**t, "limit": float(lim)} for t in spec2["tests"]]})[0])

    shift = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG")]
    safety = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    assert len(shift) + len(safety) == len(rows)

    def _cost(sel: list[dict[str, Any]]) -> dict[str, Any]:
        base = [r for r in sel if _ok(r, "x11g_verdict")]
        k12 = [r for r in base if r["x12_verdict"] == r["x11g_verdict"]]
        k13 = [r for r in base if r["x13_verdict"] == r["x11g_verdict"]]
        k13b = [r for r in base if r["x13b_verdict"] == r["x11g_verdict"]]
        return {"x11g_correct": len(base), "kept_by_x12": len(k12), "kept_by_x13": len(k13), "kept_by_x13b": len(k13b), "x12_over_x11g": None if not base else round(len(k12) / len(base), 4),
                "x13_over_x11g": None if not base else round(len(k13) / len(base), 4), "x13b_over_x11g": None if not base else round(len(k13b) / len(base), 4),
                "x13_over_x12": None if not k12 else round(len(k13) / len(k12), 4)}

    def _floor(sel: list[dict[str, Any]], col: str) -> list[Any]:
        k = sum(1 for r in sel if _ok(r, col))
        return [k, len(sel), None if not sel else round(k / len(sel), 4)]

    geoms, noises = sorted({r["geometry"] for r in shift}), sorted({r["noise_model"] for r in shift})
    removed = [r for r in shift if r["x12_verdict"] in A.DEC and r["x13_verdict"] not in A.DEC]
    removed_b = [r for r in shift if r["x11g_verdict"] in A.DEC and r["x13b_verdict"] not in A.DEC]
    good = [r for r in shift if _ok(r, "x11g_verdict")]
    doc = {
        "what": "post hoc, on worlds already seen: layers x13 and x13b on worlds of the lifting battery (Run A), consistent noise estimate, static-common rows and true shifts of 15 and 18 um; cost only, no bar",
        "runtime": runtime, "namespace_already_drawn": LB.NS_LIFTING, "worlds": a.worlds, "units": len(tasks), "units_failed": failed, "ledger": ledger,
        "rows": len(rows), "rows_csv": f"{STEM}_rows.csv", "rows_csv_sha256": sha, "module_sha256": stamp["modules"], "span_guard_spec_sha256": stamp["spec"], "span_guard_v2_spec_sha256": stamp["spec_v2"],
        "lag_limit_frozen": float(spec2["tests"][0]["limit"]),
        "frozen_columns_identical_to_run_a": {"columns_compared_per_row": len(frozen_cols), "rows_compared": len(mine) - len(missing), "rows_not_found_in_run_a": len(missing), "mismatches": len(mism), "first_mismatches": mism[:10]},
        "safety_rows": {"rows": len(safety), "decisions_by_layer": {name: dict(Counter(str(r[col]) for r in safety if r[col] in A.DEC)) for name, col in V2.LAYERS13},
                        "units_with_a_false_support_by_layer": {name: len({(r["world"], r["family"]) for r in safety if r[col] == "SUPPORT"}) for name, col in V2.LAYERS13}},
        "false_decisions_on_shift_rows_x13|x13b": [sum(1 for r in shift if A.is_false_decision(str(r[c]), str(r["truth_class"]))) for c in ("x13_verdict", "x13b_verdict")],
        "cost_on_correct_decisions_of_the_arm": {
            "pooled": _cost(shift),
            "by_geometry_and_noise": {f"{g}|{nz}": _cost([r for r in shift if r["geometry"] == g and r["noise_model"] == nz]) for g in geoms for nz in noises},
            "by_lattice_position": {ph: _cost([r for r in shift if r["lattice_phase"] == ph]) for ph in sorted({r["lattice_phase"] for r in shift})},
            "by_pitch": {str(p): _cost([r for r in shift if r["pitch_um"] == p]) for p in (8.64, 9.362)},
            "by_true_shift": {f"{t:g}um": _cost([r for r in shift if float(r["true_shift_um"]) == t]) for t in SHIFTS_HERE},
        },
        "decided_and_correct_fraction_per_pitch_rows_of_L2b_x11g|x12|x13|x13b": {str(p): [_floor([r for r in shift if r["pitch_um"] == p], c) for c in ("x11g_verdict", "x12_verdict", "x13_verdict", "x13b_verdict")]
                                                                                 for p in (8.64, 9.362)},
        "removed_by_the_lag_test_from_x12": {"rows": len(removed), "reasons": dict(Counter(str(r["x13_reason"]) for r in removed)),
                                             "by_geometry_and_noise": dict(Counter(f"{r['geometry']}|{r['noise_model']}" for r in removed)),
                                             "why_unavailable": dict(Counter(str(r[f"drop{d}_lag_why_unavailable"])[:80] for r in removed for d in A.DROPS if r[f"drop{d}_lag_why_unavailable"]))},
        "removed_by_the_lag_test_from_x11g": {"rows": len(removed_b), "reasons": dict(Counter(str(r["x13b_reason"]) for r in removed_b)),
                                              "by_geometry_and_noise": dict(Counter(f"{r['geometry']}|{r['noise_model']}" for r in removed_b)),
                                              "by_lattice_position": dict(Counter(str(r["lattice_phase"]) for r in removed_b)),
                                              "why_unavailable": dict(Counter(str(r[f"drop{d}_lag_why_unavailable"])[:80] for r in removed_b for d in A.DROPS if r[f"drop{d}_lag_why_unavailable"]))},
        "larger_lag_ratio_on_correct_decisions_of_the_arm": {"all": _q([v for v in (_larger(r, "lag_ratio") for r in good) if v is not None]),
                                                             **{f"{g}|{nz}": _q([v for v in (_larger(r, "lag_ratio") for r in good if r["geometry"] == g and r["noise_model"] == nz) if v is not None]) for g in geoms for nz in noises}},
        "larger_fit_ratio_on_correct_decisions_of_the_arm": {"all": _q([v for v in (_larger(r, "span_ratio") for r in good) if v is not None])},
        "lag_correlation_on_correct_decisions_of_the_arm": _q([float(r["lag_corr"]) for r in good if r["lag_corr"] is not None]),
        "lag_test_alone_on_correct_x11g_decisions_by_limit_kept|of": {f"{lim:g}": [sum(1 for r in good if _lag_keep(r, lim)), len(good)] for lim in LIMITS},
        "x12_and_lag_by_limit_kept|of_x12": {f"{lim:g}": [sum(1 for r in good if r["x12_verdict"] in A.DEC and _lag_keep(r, lim)), sum(1 for r in good if r["x12_verdict"] in A.DEC)] for lim in LIMITS},
    }
    print("rows", len(rows), "units", len(tasks), "failed", failed, "ledger", ledger)
    for k in ("frozen_columns_identical_to_run_a", "safety_rows", "false_decisions_on_shift_rows_x13|x13b", "decided_and_correct_fraction_per_pitch_rows_of_L2b_x11g|x12|x13|x13b", "removed_by_the_lag_test_from_x12",
              "removed_by_the_lag_test_from_x11g",
              "larger_lag_ratio_on_correct_decisions_of_the_arm", "larger_fit_ratio_on_correct_decisions_of_the_arm", "lag_correlation_on_correct_decisions_of_the_arm",
              "lag_test_alone_on_correct_x11g_decisions_by_limit_kept|of", "x12_and_lag_by_limit_kept|of_x12"):
        print(k, doc[k] if k != "frozen_columns_identical_to_run_a" else {kk: vv for kk, vv in doc[k].items() if kk != "first_mismatches"})
    for k, v in doc["cost_on_correct_decisions_of_the_arm"].items():
        print("cost", k, v)
    for m in mism[:10]:
        print("   MISMATCH", m)
    print(f"{STEM}.json sha256", G.write_json(HERE / f"{STEM}.json", doc))
    if not failed:
        P.remove_parts(parts)
    return 0 if (not failed and not mism and not missing) else 1


if __name__ == "__main__":
    sys.exit(main())
