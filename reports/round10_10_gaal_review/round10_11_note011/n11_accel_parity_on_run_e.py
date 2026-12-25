"""Note 011, step 1 - is the accelerator of Note 010 exact on MY rows?  (`0.00 CU`, CPU only, no new entropy.)

Weaver's own check (`scripts/verify_gaal_accel_parity.py`) passed on this machine, but its thresholds are `1e-14` and
`1e-9`, three rows, and some kernels are stated as not bit-exact (`1.1e-15`, `1.8e-15`).  A battery writes verdicts,
and a verdict can turn on a comparison.  So before the accelerator is used in any battery of Note 011, units of a
battery that is ALREADY FROZEN are run again with it and every column of every row is compared with the frozen table.

    worlds     Run E of Note 009 (`n9_span_guard_v2_confirmation.py`, namespace `10696117`): drawn, evaluated and
               reported in Note 009.  Nothing fresh is drawn here; the worker is the frozen battery's own `_unit`.
    backends   `auto` (resolves to `rust` when the wheel is installed) and `python` (the accelerator off), the same
               units under each, one after the other, never at the same time (8 cores).
    compared   all 139 columns of `n9_span_guard_v2_confirmation_rows.csv`, as strings, after the same CSV writer.
    timed      wall seconds per unit inside the worker, with as many workers as units and nothing else running.

    python -B -W error::RuntimeWarning n11_accel_parity_on_run_e.py --units 7 --workers 7
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
N9 = HERE.parent / "round10_11_note009"
sys.path.insert(0, str(N9))

import gaal12_arm as A  # noqa: E402  (frozen, Note 009)
import gaal12_pool as P  # noqa: E402
import n9_span_guard_v2_confirmation as RE  # noqa: E402  (frozen: Run E; only its `_unit`, columns and namespace are used)

G = A.G
STEM = "n11_accel_parity_on_run_e"
FROZEN_ROWS = N9 / "n9_span_guard_v2_confirmation_rows.csv"
KEY = ("world", "family", "material", "offset_label", "direction")
VERDICT_COLS = ("exp1010_verdict", "exp1010_psdfb_verdict", "x11_verdict", "x11g_verdict", "x12_verdict", "x13_verdict", "x13b_verdict")


def _unit(args: tuple) -> dict[str, Any]:
    backend, ns, world, family = args
    G.assert_governed_runtime()
    t0 = time.perf_counter()
    if backend == "python":
        resolved, rows = "python", RE._unit((ns, world, family, False))
    else:
        from vesuvius_lab.round10_registration_accel import enable_round10_fast_hotpaths

        with enable_round10_fast_hotpaths(backend=backend) as resolved:
            rows = RE._unit((ns, world, family, False))
    import os

    return {"rows": rows, "resolved_backend": str(resolved), "seconds": round(time.perf_counter() - t0, 2), "rayon_threads_env": os.environ.get("RAYON_NUM_THREADS")}


def _read(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    runtime = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=int, default=7, help="the first N units of Run E in its own task order (world, then family)")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--backends", default="auto,python")
    a = ap.parse_args()
    import gaal11_flat_lib as F

    ns = int(RE.NS_GUARD_V2_CONFIRM)
    A.refuse_reserved(ns)
    units = [(w, fam) for w in range(RE.N_WORLDS) for fam in F.L.FAMILIES][: a.units]
    frozen = {tuple(r[k] for k in KEY): r for r in _read(FROZEN_ROWS)}
    doc: dict[str, Any] = {
        "what": "units of Run E (Note 009, namespace 10696117, already drawn) run again with and without the accelerator; every column compared with the frozen row table",
        "runtime": runtime, "namespace_already_drawn": ns, "fresh_entropy_drawn": False, "units": [f"world {w} {f[:2]}" for w, f in units],
        "frozen_rows_csv_sha256": G.sha256_file(FROZEN_ROWS), "columns_compared_per_row": len(RE.COLS), "workers": a.workers, "by_backend": {},
    }
    secs: dict[str, dict[str, float]] = {}
    for backend in [b.strip() for b in a.backends.split(",") if b.strip()]:
        stamp = {"script": STEM, "backend": backend, "ns": ns, "frozen_rows": doc["frozen_rows_csv_sha256"], "modules": A.module_digests({Path(__file__).name: HERE, "n9_span_guard_v2_confirmation.py": N9})}
        parts = HERE / f"{STEM}_parts_{backend}"
        res, failed, ledger = P.run_units(_unit, [(backend, ns, w, fam) for w, fam in units], workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[2]:04d}_{t[3][:2]}", stamp=stamp)
        rows = [r for k in sorted(res) for r in res[k]["rows"]]
        out_csv = HERE / f"{STEM}_rows_{backend}.csv"
        sha = A.write_rows_csv(out_csv, rows, RE.COLS)
        mine = {tuple(r[k] for k in KEY): r for r in _read(out_csv)}  # read back: both sides went through the same writer
        assert len(mine) == len(rows), "the row key is not unique"
        missing = [list(k) for k in mine if k not in frozen]
        mism = [{"row": list(k), "column": c, "frozen": frozen[k][c], "here": r[c]} for k, r in mine.items() if k in frozen for c in RE.COLS if r[c] != frozen[k][c]]
        by_col = Counter(m["column"] for m in mism)
        secs[backend] = {k: float(res[k]["seconds"]) for k in sorted(res)}
        doc["by_backend"][backend] = {
            "resolved_backend": sorted({res[k]["resolved_backend"] for k in res}), "rayon_threads_env_in_workers": sorted({str(res[k]["rayon_threads_env"]) for k in res}),
            "units_run": len(res), "units_failed": failed, "ledger": ledger, "rows": len(rows), "rows_csv": out_csv.name, "rows_csv_sha256": sha,
            "rows_compared": len(mine) - len(missing), "rows_not_found_in_the_frozen_table": len(missing),
            "cells_compared": (len(mine) - len(missing)) * len(RE.COLS), "cells_that_differ": len(mism), "rows_with_any_difference": len({tuple(m["row"]) for m in mism}),
            "differences_by_column": dict(by_col.most_common()), "verdict_cells_that_differ": sum(by_col.get(c, 0) for c in VERDICT_COLS),
            "first_differences": mism[:40], "seconds_per_unit_in_worker": secs[backend], "seconds_all_units": round(sum(secs[backend].values()), 1),
        }
        print(backend, {k: v for k, v in doc["by_backend"][backend].items() if k not in ("first_differences", "seconds_per_unit_in_worker", "ledger")}, flush=True)
        for m in mism[:12]:
            print("   DIFF", m, flush=True)
        if not failed:
            P.remove_parts(parts)
    if "python" in secs and len(secs) > 1:
        other = next(b for b in secs if b != "python")
        common = sorted(set(secs["python"]) & set(secs[other]))
        if common:
            doc["speed"] = {"compared": [other, "python"], "units": len(common), "seconds_python": round(sum(secs["python"][k] for k in common), 1), "seconds_accelerated": round(sum(secs[other][k] for k in common), 1),
                            "ratio_python_over_accelerated": round(sum(secs["python"][k] for k in common) / max(sum(secs[other][k] for k in common), 1e-9), 3),
                            "per_unit_ratio": {k: round(secs["python"][k] / max(secs[other][k], 1e-9), 3) for k in common}}
            print("speed", doc["speed"], flush=True)
    print(f"{STEM}.json sha256", G.write_json(HERE / f"{STEM}.json", doc))
    bad = any(v["cells_that_differ"] or v["units_failed"] or v["rows_not_found_in_the_frozen_table"] for v in doc["by_backend"].values())
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
