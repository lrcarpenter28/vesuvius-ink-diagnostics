"""POST HOC, ON WORLDS ALREADY SEEN: layer `x13` on the scenes of the eight-cell rehearsal (Run B).

Run E tests the lag test on flat charts near the lattice.  It says nothing about what the test costs on the committed
curved scenes (tilted partial overlap, pinch fold) or under the consistent noise estimate.  This script reads that
cost on the 24 parents of the rehearsal, which were drawn and scored before the lag test existed:

  * the frozen rehearsal worker (`n9_rehearsal_committed_builder.run_parent`, imported, not copied) is run again with
    the lag layer installed.  Dev root `1069700`, namespace `10697002`: the same entropy, nothing fresh;
  * every column the rehearsal wrote must come out identical, character for character.  That is checked, and it is a
    second run-to-run determinism check of the frozen arm on curved scenes;
  * what `x13` then removes from the decisions of `x12` is tabulated.

No bar.  Nothing here was pre-registered, and the scenes were seen before the lag test was designed.  The rehearsal
makes no false decision in any layer, so this script can only measure cost.

    python -B -W error::RuntimeWarning n9_posthoc_x13_on_rehearsal_scenes.py --workers 7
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
import gaal13_lag as V2  # noqa: E402
import n9_rehearsal_committed_builder as RB  # noqa: E402  (frozen)

G = A.G
STEM = "n9_posthoc_x13_on_rehearsal_scenes"
ROWS_B = HERE / "n9_rehearsal_committed_builder_rows.csv"
KEY = ("parent", "cell", "direction", "noise_mode")
LIMITS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70)


def _parent(args: tuple) -> list[dict[str, Any]]:
    V2.install()
    assert V2.load_spec() is not None, "freeze the lag test first"
    out = RB.run_parent(args)
    assert all("x13_verdict" in r for r in out["rows"]), "the lag layer did not reach the rows"
    return out["rows"]


def _read(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _ok(r: dict[str, Any], col: str) -> bool:
    return bool(r[col] in A.DEC and not A.is_false_decision(str(r[col]), str(r["realized_truth_type"])))


def main() -> int:
    runtime = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    assert V2.SPEC_FILE.exists() and A.SPAN_SPEC_FILE.exists(), "both guards must be frozen"
    spec2 = V2.load_spec()
    tasks = [(False, p) for p in range(24)]
    stamp = {"script": Path(__file__).name, "modules": A.module_digests({"gaal12_arm.py": HERE, "gaal13_lag.py": HERE, "n9_rehearsal_committed_builder.py": HERE, Path(__file__).name: HERE}),
             "spec": G.sha256_file(A.SPAN_SPEC_FILE), "spec_v2": G.sha256_file(V2.SPEC_FILE), "rows_b": G.sha256_file(ROWS_B)}
    parts = HERE / f"{STEM}_parts"
    res, failed, ledger = P.run_units(_parent, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"p{t[1]:02d}", stamp=stamp, label="parent")
    rows = [r for k in sorted(res) for r in res[k]]
    rows.sort(key=lambda r: (r["parent"], r["cell"], r["direction"], RB.MODES.index(r["noise_mode"])))
    cols = RB.META_COLS + A.ARM_COLS + V2.LAG_COLS
    sha = A.write_rows_csv(HERE / f"{STEM}_rows.csv", rows, cols)

    mine = {tuple(r[k] for k in KEY): r for r in _read(HERE / f"{STEM}_rows.csv")}  # read back, so that both sides went through the same writer
    ref = {tuple(r[k] for k in KEY): r for r in _read(ROWS_B)}
    frozen_cols = RB.META_COLS + A.ARM_COLS
    mism = [{"row": list(k), "column": c, "run_b": ref[k][c], "here": r[c]} for k, r in mine.items() for c in frozen_cols if r[c] != ref[k][c]]

    def _larger(r: dict[str, Any], key: str) -> Any:
        x, y = r[f"drop1_{key}"], r[f"drop2_{key}"]
        return None if (x is None or y is None) else max(float(x), float(y))

    def _q(vals: list[float]) -> Any:
        return None if not vals else {"n": len(vals), "min": round(min(vals), 4), "q05": round(float(np.quantile(vals, 0.05)), 4), "median": round(float(np.median(vals)), 4),
                                      "q95": round(float(np.quantile(vals, 0.95)), 4), "max": round(max(vals), 4)}

    def _lag_keep(r: dict[str, Any], lim: float) -> bool:
        return bool(V2.lag_guard_decision(r, {"tests": [{**t, "limit": float(lim)} for t in spec2["tests"]]})[0])

    out: dict[str, Any] = {}
    for mode in RB.MODES:
        sub = [r for r in rows if r["noise_mode"] == mode]
        d11g = [r for r in sub if r["x11g_verdict"] in A.DEC]
        d12 = [r for r in sub if r["x12_verdict"] in A.DEC]
        d13 = [r for r in sub if r["x13_verdict"] in A.DEC]
        d13b = [r for r in sub if r["x13b_verdict"] in A.DEC]
        removed = [r for r in d12 if r["x13_verdict"] not in A.DEC]
        removed_b = [r for r in d11g if r["x13b_verdict"] not in A.DEC]
        cc, wc = [r for r in sub if r["cell"] in (0, 2)], [r for r in sub if r["cell"] == 3]

        def _floor(sel: list[dict[str, Any]], col: str, want: str, truth: str) -> list[Any]:
            k = sum(1 for r in sel if r[col] == want and str(r["realized_truth_type"]) == truth)
            return [k, len(sel), None if not sel else round(k / len(sel), 4)]

        out[mode] = {
            "rows": len(sub),
            "signed_decisions_x11g|x12|x13|x13b": [len(d11g), len(d12), len(d13), len(d13b)],
            "of_which_correct_x11g|x12|x13|x13b": [sum(1 for r in sub if _ok(r, c)) for c in ("x11g_verdict", "x12_verdict", "x13_verdict", "x13b_verdict")],
            "false_decisions_x13|x13b": [sum(1 for r in sub if A.is_false_decision(str(r[c]), str(r["realized_truth_type"]))) for c in ("x13_verdict", "x13b_verdict")],
            "x13b_keeps_of_x11g_decisions": [len(d13b), len(d11g), None if not d11g else round(len(d13b) / len(d11g), 4)],
            "x13_keeps_of_x12_decisions": [len(d13), len(d12), None if not d12 else round(len(d13) / len(d12), 4)],
            "x13_keeps_of_x11g_decisions": [len(d13), len(d11g), None if not d11g else round(len(d13) / len(d11g), 4)],
            "removed_by_the_lag_test": {"rows": len(removed), "reasons": dict(Counter(str(r["x13_reason"]) for r in removed)), "by_cell": dict(Counter(f"cell{r['cell']}" for r in removed)),
                                        "by_pitch": dict(Counter(str(r["pitch_um"]) for r in removed)), "verdicts_of_x12": dict(Counter(str(r["x12_verdict"]) for r in removed)),
                                        "why_unavailable": dict(Counter(str(r[f"drop{d}_lag_why_unavailable"])[:80] for r in removed for d in A.DROPS if r[f"drop{d}_lag_why_unavailable"]))},
            "removed_by_the_lag_test_from_x11g": {"rows": len(removed_b), "reasons": dict(Counter(str(r["x13b_reason"]) for r in removed_b)), "by_cell": dict(Counter(f"cell{r['cell']}" for r in removed_b)),
                                                  "by_pitch": dict(Counter(str(r["pitch_um"]) for r in removed_b)), "verdicts_of_x11g": dict(Counter(str(r["x11g_verdict"]) for r in removed_b)),
                                                  "of_which_correct": sum(1 for r in removed_b if _ok(r, "x11g_verdict"))},
            "by_cell_x11g|x12|x13|x13b": {f"cell{c}": [sum(1 for r in sub if r["cell"] == c and r[col] in A.DEC) for col in ("x11g_verdict", "x12_verdict", "x13_verdict", "x13b_verdict")] for c in range(8)},
            "R2_correct_core_cells_0_2_x11g|x12|x13|x13b": [_floor(cc, c, "SUPPORT", "CORRECT") for c in ("x11g_verdict", "x12_verdict", "x13_verdict", "x13b_verdict")],
            "R2_wrong_core_cell_3_x11g|x12|x13|x13b": [_floor(wc, c, "CONTRADICT", "WRONG") for c in ("x11g_verdict", "x12_verdict", "x13_verdict", "x13b_verdict")],
            "larger_lag_ratio_on_x11g_decisions": _q([v for v in (_larger(r, "lag_ratio") for r in d11g) if v is not None]),
            "larger_lag_ratio_on_x12_decisions": _q([v for v in (_larger(r, "lag_ratio") for r in d12) if v is not None]),
            "larger_fit_ratio_on_x11g_decisions": _q([v for v in (_larger(r, "span_ratio") for r in d11g) if v is not None]),
            "lag_correlation_on_x11g_decisions": _q([float(r["lag_corr"]) for r in d11g if r["lag_corr"] is not None]),
            "lag_minus_fit_um_on_x11g_decisions": _q([float(r["lag_minus_fit_um"]) for r in d11g if r["lag_minus_fit_um"] is not None]),
            "lag_test_alone_on_x11g_decisions_by_limit_kept|of": {f"{lim:g}": [sum(1 for r in d11g if _lag_keep(r, lim)), len(d11g)] for lim in LIMITS},
            "x12_and_lag_by_limit_kept|of_x12": {f"{lim:g}": [sum(1 for r in d12 if _lag_keep(r, lim)), len(d12)] for lim in LIMITS},
        }
    doc = {
        "what": "post hoc, on worlds already seen: layers x13 and x13b on the 24 parents of the rehearsal (Run B); cost only, no bar", "runtime": runtime,
        "root": RB.ROOT_REHEARSAL, "namespace_already_drawn": RB.NS_REHEARSAL_COMMITTED, "parents": len(tasks), "parents_failed": failed, "ledger": ledger,
        "rows": len(rows), "rows_csv": f"{STEM}_rows.csv", "rows_csv_sha256": sha, "module_sha256": stamp["modules"], "span_guard_spec_sha256": stamp["spec"], "span_guard_v2_spec_sha256": stamp["spec_v2"],
        "lag_limit_frozen": float(spec2["tests"][0]["limit"]),
        "frozen_columns_identical_to_run_b": {"columns_compared_per_row": len(frozen_cols), "rows_compared": len(mine), "rows_in_run_b": len(ref), "mismatches": len(mism), "first_mismatches": mism[:10]},
        "by_noise_estimate": out,
    }
    print("rows", len(rows), "failed", failed, "ledger", ledger)
    print("frozen columns identical to Run B:", {k: v for k, v in doc["frozen_columns_identical_to_run_b"].items() if k != "first_mismatches"})
    for m in mism[:10]:
        print("   MISMATCH", m)
    for mode, v in out.items():
        print(mode)
        for k, vv in v.items():
            print("    ", k, vv)
    print(f"{STEM}.json sha256", G.write_json(HERE / f"{STEM}.json", doc))
    if not failed:
        P.remove_parts(parts)
    return 0 if (not failed and not mism and len(mine) == len(ref)) else 1


if __name__ == "__main__":
    sys.exit(main())
