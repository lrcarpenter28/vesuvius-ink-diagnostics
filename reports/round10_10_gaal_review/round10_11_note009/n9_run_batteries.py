"""Step-wise, resumable driver for the frozen batteries of Note 009 (`0.00 CU`, CPU only).

It calls each battery script once, in a fixed order (guard confirmation, rehearsal, ribbed probe, lifting bar), with the governed flags, writes the battery's output to a log
and appends one line to `n9_batteries_ledger.jsonl`.  On a restart, batteries the ledger records with exit code 0 are
skipped; a battery that was interrupted starts again and reuses the units it had already finished (`gaal12_pool`).
A battery that returns a non-zero code does not stop the next one: they are independent, and every failure is
in the ledger and in the battery's own summary.

The driver draws no random number and evaluates nothing itself.  Each battery refuses to run without its design
freeze, and checks that the guard and its own modules are unchanged since that freeze.

    python -B -W error::RuntimeWarning n9_run_batteries.py --workers 6
    python -B -W error::RuntimeWarning n9_run_batteries.py --status
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "n9_batteries_ledger.jsonl"
RESERVED = ("1070000", "1080000")


def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def plan(w: str) -> list[tuple[str, list[str]]]:
    out = [
        ("C_span_guard_confirmation", ["n9_span_guard_confirmation.py", "--workers", w]),
        ("B_rehearsal_committed_builder", ["n9_rehearsal_committed_builder.py", "--parents", "24", "--workers", w]),
        ("D_ribbed_alias_probe", ["n9_ribbed_alias_probe.py", "--workers", w]),
        ("A_lifting_bar", ["n9_lifting_bar.py", "--worlds", "24", "--workers", w]),
    ]
    for sid, argv in out:
        assert not any(tok in " ".join(argv) for tok in RESERVED), sid
    return out


def read_ledger() -> list[dict[str, Any]]:
    if not LEDGER.exists():
        return []
    return [json.loads(ln) for ln in LEDGER.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    steps = plan(str(a.workers))
    led = read_ledger()
    done = {r["id"] for r in led if r.get("exit_code") == 0}
    if a.status:
        for sid, _ in steps:
            rr = [r for r in led if r["id"] == sid]
            print(f"  {sid:34s} " + ("-" if not rr else " | ".join(f"exit {r['exit_code']} {r['elapsed_s']:.0f} s ended {r['ended_utc']}" for r in rr)))
        return 0
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert os.environ.get(k) == "1", f"{k} must be 1"
    worst = 0
    for sid, argv in steps:
        if sid in done:
            print(_utc(), "already finished:", sid, flush=True)
            continue
        cmd = [sys.executable, "-B", "-W", "error::RuntimeWarning", *argv]
        t0, started = time.time(), _utc()
        with open(HERE / f"n9_{sid}.log", "a", encoding="utf-8") as fh:
            fh.write(f"===== {started} {' '.join(argv)}\n")
            fh.flush()
            rc = subprocess.run(cmd, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ)).returncode
        line = {"id": sid, "argv": argv, "exit_code": int(rc), "elapsed_s": round(time.time() - t0, 1), "started_utc": started, "ended_utc": _utc(), "workers": int(a.workers)}
        with open(LEDGER, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(line) + "\n")
        print(_utc(), line, flush=True)
        worst = max(worst, abs(int(rc)))
    print(_utc(), "ALL STEPS ATTEMPTED; worst exit code", worst, flush=True)
    return 0 if worst == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
