"""A resumable unit pool for the Note 009 batteries.

Each battery is a list of independent units (a world and family, or a parent).  A unit's rows are written to disk the
moment it finishes, so a battery that is interrupted (the machine restarted during the pinned rerun of Note 007)
starts again where it stopped and does not redo finished units.  Rows always pass through the part file, resumed or
not, so the two paths cannot differ in how a value is written.

The part files are working files: the battery script assembles its row table from them and then removes the folder.
A part is only reused when it was written by the same battery, namespace and module digests.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence


def _default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o).__name__}")


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_units(worker: Callable[[tuple], Any], tasks: Sequence[tuple], *, workers: int, parts_dir: Path, key_fn: Callable[[tuple], str], stamp: dict[str, Any],
              label: str = "unit") -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run `worker` over `tasks`.  Returns `(results by key, failures, ledger)`; results are what the part files hold."""
    parts_dir.mkdir(exist_ok=True)
    stamp_js = json.dumps(stamp, sort_keys=True)
    results: dict[str, Any] = {}
    reused: list[str] = []
    todo: list[tuple] = []
    for t in tasks:
        p = parts_dir / f"{key_fn(t)}.json"
        if p.exists():
            doc = json.loads(p.read_text(encoding="utf-8"))
            if json.dumps(doc.get("stamp"), sort_keys=True) == stamp_js:
                results[key_fn(t)] = doc["result"]
                reused.append(key_fn(t))
                continue
            p.unlink()  # written by another design: never mixed in
        todo.append(t)
    failed: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    started = _utc()
    if reused:
        print(f"[resume] {len(reused)} of {len(tasks)} {label}s already on disk; running {len(todo)}", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(int(workers), len(todo)))) as ex:
            futs = {ex.submit(worker, t): t for t in todo}
            for i, fu in enumerate(as_completed(futs), 1):
                t = futs[fu]
                k = key_fn(t)
                try:
                    res = fu.result()
                except Exception as exc:  # noqa: BLE001  (reported by the caller; never hidden)
                    failed.append({label: k, "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
                    print(f"[{time.perf_counter() - t0:8.1f}s] {label} {i}/{len(todo)} FAILED {k} {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                    continue
                tmp = parts_dir / f"{k}.json.tmp"
                tmp.write_text(json.dumps({"stamp": stamp, "finished_utc": _utc(), "result": res}, default=_default), encoding="utf-8")
                os.replace(tmp, parts_dir / f"{k}.json")
                results[k] = json.loads((parts_dir / f"{k}.json").read_text(encoding="utf-8"))["result"]
                print(f"[{time.perf_counter() - t0:8.1f}s] {label} {i}/{len(todo)} done {k}", flush=True)
    ledger = {"started_utc": started, "ended_utc": _utc(), "elapsed_s_this_invocation": round(time.perf_counter() - t0, 1), "units_total": len(tasks),
              "units_run_in_this_invocation": len(todo) - len(failed), "units_reused_from_an_interrupted_invocation": len(reused), "workers": int(workers)}
    return results, failed, ledger


def remove_parts(parts_dir: Path) -> None:
    """Remove the working folder once the row table has been assembled from it."""
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
