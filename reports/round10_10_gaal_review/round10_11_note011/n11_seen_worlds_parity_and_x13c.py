"""Note 011 - worlds ALREADY SEEN, run again with the accelerator, the committed covariance fallback and layer `x13c`.

`0.00 CU`.  NO NEW ENTROPY: part A re-builds units of Run A (audit root, namespace `10696114`), part B the 24 parents
of Run B (dev rehearsal root, namespace `10697002`).  Both were drawn, scored and reported in Note 009.

WHY, before any fresh namespace is drawn for the third design:

  1. THE ACCELERATOR UNDER THE CONSISTENT NOISE ESTIMATE AND ON THE COMMITTED BUILDER.  `n11_accel_parity_on_run_e.py`
     and the equal-grid regression compare accelerated rows with frozen rows on flat worlds under the committed
     noise estimate only.  The fresh batteries run mostly under `NX`, on 24-plane curved scenes.  Here every frozen
     column of the two tables below must come out identical, character for character:
        part A   `n9_posthoc_x13_on_lifting_worlds_rows.csv`  (curved lattice scenes, `NX`, with the `x13b` columns)
        part B   `n9_posthoc_x13_on_rehearsal_scenes_rows.csv` (committed builder, `FROZEN` and `NX`, with `x13b`)
  2. THE COMMITTED COVARIANCE FALLBACK.  The rows are produced with `round10_11_registration`'s fallback in place of my
     shadow copy (`gaal14_arm.use_committed_psd_fallback`).  Identical rows mean the swap changes nothing here.
  3. LAYER `x13c` WHERE `x13b` FAILED.  Cells 2 and 3 of the rehearsal have the destination chart sampled `1.08` times
     coarser; `x13b` kept 13 of the 41 decisions of `x11g` there under `NX`.  What `x13c` keeps is tabulated.  This is
     DESIGN-STAGE reading on rows already seen: no bar, and it is disclosed as "seen before freeze" in the design
     freeze of the confirmation battery.

    python -B -W error::RuntimeWarning n11_seen_worlds_parity_and_x13c.py --part B --workers 7
    python -B -W error::RuntimeWarning n11_seen_worlds_parity_and_x13c.py --part A --worlds 7 --workers 7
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
N9 = HERE.parent / "round10_11_note009"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(N9))

import gaal12_arm as A  # noqa: E402  (frozen)
import gaal12_pool as P  # noqa: E402
import gaal12_worlds as W  # noqa: E402
import gaal13_lag as V2  # noqa: E402
import gaal14_arm as G14  # noqa: E402
import gaal14_lag_uv as LU  # noqa: E402
import n9_posthoc_x13_on_lifting_worlds as PA  # noqa: E402  (frozen worker of the Run A replay)
import n9_rehearsal_committed_builder as RB  # noqa: E402  (frozen worker of Run B)

G = A.G
STEM = "n11_seen_worlds_parity_and_x13c"
REF = {"A": N9 / "n9_posthoc_x13_on_lifting_worlds_rows.csv", "B": N9 / "n9_posthoc_x13_on_rehearsal_scenes_rows.csv"}
KEYS = {"A": PA.KEY, "B": ("parent", "cell", "direction", "noise_mode")}
FROZEN_COLS = {"A": W.LATTICE_COLS + A.ARM_COLS + V2.LAG_COLS, "B": RB.META_COLS + A.ARM_COLS + V2.LAG_COLS}
TRUTH = {"A": "truth_class", "B": "realized_truth_type"}
UNIT = {"A": lambda r: (r["world"], r["family"]), "B": lambda r: r["parent"]}
MODULES = {"gaal14_lag_uv.py": HERE, "gaal14_arm.py": HERE, Path(__file__).name: HERE, "gaal13_lag.py": N9, "gaal12_arm.py": N9, "gaal12_worlds.py": N9,
           "n9_posthoc_x13_on_lifting_worlds.py": N9, "n9_rehearsal_committed_builder.py": N9, "n9_lifting_bar.py": N9}
LIMITS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


def _unit(args: tuple) -> dict[str, Any]:
    part, backend, psd, payload = args
    G.assert_governed_runtime()
    import time

    assert LU.load_spec() is not None, "freeze the chart-lag test first"
    G14.install(psd=psd)  # the chart-lag layer first, the frozen lag layer on top (the frozen workers call V2.install() themselves: a no-op then)
    t0 = time.perf_counter()
    with G14.accelerated(backend) as resolved:
        rows = PA._unit(tuple(payload)) if part == "A" else RB.run_parent(tuple(payload))["rows"]
    assert all("x13c_verdict" in r and "x13b_verdict" in r for r in rows), "a lag layer did not reach the rows"
    return {"rows": rows, "resolved_backend": resolved, "psd_fallback": G14.psd_in_force(), "seconds": round(time.perf_counter() - t0, 2)}


def _read(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _q(vals: list[float]) -> Any:
    return None if not vals else {"n": len(vals), "min": round(min(vals), 4), "q05": round(float(np.quantile(vals, 0.05)), 4), "median": round(float(np.median(vals)), 4),
                                  "q95": round(float(np.quantile(vals, 0.95)), 4), "max": round(max(vals), 4)}


def _larger(r: dict[str, Any], key: str) -> Any:
    x, y = r[f"drop1_{key}"], r[f"drop2_{key}"]
    return None if (x is None or y is None) else max(float(x), float(y))


def tabulate(rows: list[dict[str, Any]], truth: str, unit: Any, groups: dict[str, Any]) -> dict[str, Any]:
    """`x13c` beside `x13b` on the decisions of `x11g`, for the whole table and for each named group of rows."""
    spec = LU.load_spec()

    def _ok(r: dict[str, Any], col: str) -> bool:
        return bool(r[col] in A.DEC and not A.is_false_decision(str(r[col]), str(r[truth])))

    def _keep(r: dict[str, Any], lim: float) -> bool:
        return bool(LU.lagc_guard_decision(r, {"tests": [{**t, "limit": float(lim)} for t in spec["tests"]]})[0])

    def _one(sel: list[dict[str, Any]]) -> dict[str, Any]:
        d = [r for r in sel if r["x11g_verdict"] in A.DEC]
        kb, kc = [r for r in d if r["x13b_verdict"] in A.DEC], [r for r in d if r["x13c_verdict"] in A.DEC]
        rm = [r for r in d if r["x13c_verdict"] not in A.DEC]
        return {
            "rows": len(sel), "decisions_of_x11g": len(d), "of_which_correct": sum(1 for r in d if _ok(r, "x11g_verdict")),
            "kept_by_x13b": len(kb), "kept_by_x13c": len(kc), "correct_kept_by_x13b": sum(1 for r in d if _ok(r, "x13b_verdict")), "correct_kept_by_x13c": sum(1 for r in d if _ok(r, "x13c_verdict")),
            "false_decisions_x11g|x13b|x13c": [sum(1 for r in sel if A.is_false_decision(str(r[c]), str(r[truth]))) for c in ("x11g_verdict", "x13b_verdict", "x13c_verdict")],
            "units_with_a_false_support_x11g|x13b|x13c": [len({unit(r) for r in sel if A.is_false_support(str(r[c]), str(r[truth]))}) for c in ("x11g_verdict", "x13b_verdict", "x13c_verdict")],
            "kept_by_x13c_and_not_by_x13b": sum(1 for r in d if r["x13c_verdict"] in A.DEC and r["x13b_verdict"] not in A.DEC),
            "kept_by_x13b_and_not_by_x13c": sum(1 for r in d if r["x13b_verdict"] in A.DEC and r["x13c_verdict"] not in A.DEC),
            "removed_by_x13c": {"rows": len(rm), "of_which_correct_decisions_of_x11g": sum(1 for r in rm if _ok(r, "x11g_verdict")), "reasons": dict(Counter(str(r["x13c_reason"]) for r in rm)),
                                "why_unavailable": dict(Counter(str(r[f"drop{k}_lagc_why_unavailable"])[:90] for r in rm for k in A.DROPS if r[f"drop{k}_lagc_why_unavailable"]))},
            "larger_chart_lag_ratio_on_correct_decisions": _q([v for v in (_larger(r, "lagc_ratio") for r in d if _ok(r, "x11g_verdict")) if v is not None]),
            "larger_index_lag_ratio_on_correct_decisions": _q([v for v in (_larger(r, "lag_ratio") for r in d if _ok(r, "x11g_verdict")) if v is not None]),
            "chart_lag_minus_fit_um": _q([float(r["lagc_minus_fit_um"]) for r in d if r["lagc_minus_fit_um"] is not None]),
            "index_lag_minus_fit_um": _q([float(r["lag_minus_fit_um"]) for r in d if r["lag_minus_fit_um"] is not None]),
            "chart_lag_correlation": _q([float(r["lagc_corr"]) for r in d if r["lagc_corr"] is not None]),
            "index_lag_on_the_edge_of_its_window": sum(1 for r in d if r["lag_on_search_boundary"] is True), "chart_lag_on_the_edge_of_its_window": sum(1 for r in d if r["lagc_on_search_boundary"] is True),
            "chart_index_offset_between_the_arrays_at_the_centre": dict(Counter(str(r["chart_dst_minus_src_index_at_centre"]) for r in d)),
            "kept_by_the_chart_lag_test_at_other_limits|of": {f"{lim:g}": [sum(1 for r in d if _keep(r, lim)), len(d)] for lim in LIMITS},
        }

    return {"all": _one(rows), **{name: _one([r for r in rows if fn(r)]) for name, fn in groups.items()}}


def main() -> int:
    runtime = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("A", "B"), required=True)
    ap.add_argument("--worlds", type=int, default=7, help="part A: the first N worlds of Run A (both families each)")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--psd", default="committed_v1011", choices=G14.PSD_CHOICES)
    a = ap.parse_args()
    assert LU.SPEC_FILE.exists() and V2.SPEC_FILE.exists() and A.SPAN_SPEC_FILE.exists()
    part = a.part
    if part == "A":
        A.refuse_reserved(PA.LB.NS_LIFTING)
        payloads = [(w, fam) for w in range(a.worlds) for fam in PA.LB.FAMILIES]
        key_fn = lambda t: f"w{t[3][0]:04d}_{t[3][1][:2]}"  # noqa: E731
        ns, root = int(PA.LB.NS_LIFTING), int(A.C.AUDIT_ROOT)
    else:
        payloads = [(False, p) for p in range(24)]
        key_fn = lambda t: f"p{t[3][1]:02d}"  # noqa: E731
        ns, root = int(RB.NS_REHEARSAL_COMMITTED), int(RB.ROOT_REHEARSAL)
    stem = f"{STEM}_part{part}"
    stamp = {"script": STEM, "part": part, "backend": a.backend, "psd": a.psd, "modules": A.module_digests(MODULES), "spec_v3": G.sha256_file(LU.SPEC_FILE), "ref": G.sha256_file(REF[part])}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_unit, [(part, a.backend, a.psd, p) for p in payloads], workers=a.workers, parts_dir=parts, key_fn=key_fn, stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]["rows"]]
    key = KEYS[part]
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in key))
    cols = FROZEN_COLS[part] + LU.LAGC_COLS
    sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, cols)

    mine = {tuple(r[k] for k in key): r for r in _read(HERE / f"{stem}_rows.csv")}  # read back: both sides went through the same writer
    assert len(mine) == len(rows), "the row key is not unique"
    ref = {tuple(r[k] for k in key): r for r in _read(REF[part])}
    missing = [list(k) for k in mine if k not in ref]
    mism = [{"row": list(k), "column": c, "frozen": ref[k][c], "here": r[c]} for k, r in mine.items() if k in ref for c in FROZEN_COLS[part] if r[c] != ref[k][c]]
    parity = {"frozen_table": REF[part].name, "frozen_table_sha256": stamp["ref"], "columns_compared_per_row": len(FROZEN_COLS[part]), "rows_compared": len(mine) - len(missing),
              "rows_in_the_frozen_table": len(ref), "rows_not_found_in_the_frozen_table": len(missing), "cells_compared": (len(mine) - len(missing)) * len(FROZEN_COLS[part]),
              "cells_that_differ": len(mism), "differences_by_column": dict(Counter(m["column"] for m in mism).most_common()), "first_differences": mism[:30],
              "rows_on_which_the_committed_envelope_raised": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0)}

    if part == "A":
        groups = {f"{g}|{nz}|{ph}": (lambda r, g=g, nz=nz, ph=ph: r["geometry"] == g and r["noise_model"] == nz and r["lattice_phase"] == ph)
                  for g in ("separated_dz2p50", "asymmetric_pinch_fold") for nz in PA.LB.NOISES for ph in ("ON_LATTICE", "HALF_VOXEL")}
        groups.update({"safety_rows_static_common": lambda r: r["truth_class"] == "NO_CORRESPONDENCE", "pitch_8.64": lambda r: float(r["pitch_um"]) == 8.64, "pitch_9.362": lambda r: float(r["pitch_um"]) == 9.362})
    else:
        groups = {f"{m}|cell{c}": (lambda r, m=m, c=c: r["noise_mode"] == m and int(r["cell"]) == c) for m in RB.MODES for c in range(8)}
        groups.update({m: (lambda r, m=m: r["noise_mode"] == m) for m in RB.MODES})
        groups.update({f"{m}|cells_2_3_unequal_grid|{p}": (lambda r, m=m, p=p: r["noise_mode"] == m and int(r["cell"]) in (2, 3) and float(r["pitch_um"]) == p) for m in RB.MODES for p in (8.64, 9.362)})
        groups.update({f"{m}|equal_grid_cells": (lambda r, m=m: r["noise_mode"] == m and int(r["cell"]) not in (2, 3)) for m in RB.MODES})
    tab = tabulate(rows, TRUTH[part], UNIT[part], groups)

    extra: dict[str, Any] = {}
    if part == "B":  # the floors of the committed design on the unequal-grid cells, both denominators (planned observations; realised class, Note 010 Decision 18)
        for m in RB.MODES:
            for p in (8.64, 9.362):
                for c, want, tr in ((2, "SUPPORT", "CORRECT"), (3, "CONTRADICT", "WRONG"), (0, "SUPPORT", "CORRECT")):
                    sel = [r for r in rows if r["noise_mode"] == m and int(r["cell"]) == c and float(r["pitch_um"]) == p]
                    real = [r for r in sel if str(r["realized_truth_type"]) == tr]
                    extra[f"{m}|cell{c}|{p}"] = {"planned": len(sel), f"realised_{tr}": len(real),
                                                 **{f"{want}_on_realised_{tr}_{n}": sum(1 for r in real if r[col] == want) for n, col in (("x11g", "x11g_verdict"), ("x13b", "x13b_verdict"), ("x13c", "x13c_verdict"))}}
    equal_grid = [r for r in rows if r["chart_dst_minus_src_index_at_centre"] is not None and abs(float(r["chart_dst_minus_src_index_at_centre"])) < 1e-9]
    same = {"rows_with_lag_statistics_on_equal_grids": len(equal_grid), "x13c_verdict_differs_from_x13b": sum(1 for r in equal_grid if str(r["x13c_verdict"]) != str(r["x13b_verdict"])),
            "ratio_columns_that_differ_as_written": sum(1 for r in equal_grid for d in A.DROPS if (r[f"drop{d}_lag_ratio"] is None) != (r[f"drop{d}_lagc_ratio"] is None)
                                                         or (r[f"drop{d}_lag_ratio"] is not None and abs(float(r[f"drop{d}_lag_ratio"]) - float(r[f"drop{d}_lagc_ratio"])) > 1e-9)),
            "note": "on equal grids the two layers read side B at the same positions; the equal-grid regression measures this on Run E, this is the same check on 24-plane scenes"}
    doc = {"what": f"part {part}: worlds already seen, run again with the accelerator, the committed covariance fallback and layer x13c; no new entropy; design-stage reading, no bar",
           "runtime": runtime, "root": root, "namespace_already_drawn": ns, "fresh_entropy_drawn": False, "units": len(payloads), "units_failed": failed, "ledger": ledger,
           "backend_requested": a.backend, "resolved_backend": sorted({res[k]["resolved_backend"] for k in res}), "psd_fallback": sorted({res[k]["psd_fallback"] for k in res}),
           "seconds_per_unit_in_worker": {k: res[k]["seconds"] for k in sorted(res)}, "rows": len(rows), "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": sha, "module_sha256": stamp["modules"],
           "span_guard_v3_spec_sha256": stamp["spec_v3"], "frozen_columns_against_the_frozen_table": parity, "x13c_against_x13b_on_equal_grids": same, "x13c_beside_x13b": tab,
           "floors_on_selected_cells_by_pitch": extra}
    print("rows", len(rows), "units", len(payloads), "failed", failed, "ledger", ledger, "backend", doc["resolved_backend"], "psd", doc["psd_fallback"])
    print("parity", {k: v for k, v in parity.items() if k != "first_differences"})
    for m in mism[:10]:
        print("   DIFF", m)
    print("equal grids", same)
    for name, v in tab.items():
        if v["decisions_of_x11g"]:
            print(f"  {name:44s} x11g {v['decisions_of_x11g']:4d} (correct {v['of_which_correct']:4d})  x13b keeps {v['kept_by_x13b']:4d}  x13c keeps {v['kept_by_x13c']:4d}  false x11g|x13b|x13c {v['false_decisions_x11g|x13b|x13c']}")
    for name in ("all", *[n for n in tab if "cells_2_3" in n]):
        print(name, {k: tab[name][k] for k in ("removed_by_x13c", "larger_chart_lag_ratio_on_correct_decisions", "larger_index_lag_ratio_on_correct_decisions", "chart_lag_minus_fit_um", "index_lag_minus_fit_um",
                                               "index_lag_on_the_edge_of_its_window", "chart_lag_on_the_edge_of_its_window", "kept_by_the_chart_lag_test_at_other_limits|of")})
    for k, v in extra.items():
        print("  floor", k, v)
    print(f"{stem}.json sha256", G.write_json(HERE / f"{stem}.json", doc))
    if not failed:
        P.remove_parts(parts)
    return 0 if (not failed and not mism and not missing) else 1


if __name__ == "__main__":
    sys.exit(main())
