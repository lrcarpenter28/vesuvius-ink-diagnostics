"""Step-wise, resumable driver for the pinned-verifier rerun (`0.00 CU`, CPU only).

WHY THIS EXISTS
`rerun_with_pinned_verifier.py` (frozen in the dev directory; its digest is in `dev_manifest.json`) runs its 22
steps in one process and writes its log only at the very end.  It was launched on 2026-12-23 at 16:23:49 UTC and
the machine restarted at 16:27:19 UTC, in the first battery, with nothing finished.  With the untouched verifier
every battery is slower than it was with the stand-in textures, so the whole sequence is long enough for a
second interruption to matter.

WHAT IT DOES
Calls the frozen script once per step, in the frozen order, from the dev directory:

    python -B -W error::RuntimeWarning rerun_with_pinned_verifier.py --only <step id> --workers <w>

The frozen script builds each step's command line and working directory, checks the verifier digest and makes
the script copies, exactly as a single-process run does; this driver only decides WHICH step to ask for next.
After each call it copies the one-step `pinned_rerun_log.json` into `step_logs/` and appends one line to
`pinned_steps_ledger.jsonl`.  On a restart, steps that the ledger records with exit code 0 are skipped.  The
first failing step stops the sequence, as in the frozen script.

WHAT IT DOES NOT DO
It draws no random number, evaluates nothing itself and changes no frozen file.  The reserved validation roots
`1070000` and `1080000` appear nowhere in the step commands (asserted below).

    python -B -W error::RuntimeWarning run_pinned_steps.py --workers 6
    python -B -W error::RuntimeWarning run_pinned_steps.py --status
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402
import rerun_with_pinned_verifier as R  # noqa: E402  (frozen; importing it runs nothing)

G = C.G
LEDGER = HERE / "pinned_steps_ledger.jsonl"
STEP_LOGS = HERE / "step_logs"
RESERVED_ROOTS = ("1070000", "1080000")
FIRST_LAUNCH_NOTE = ("single-process launch 2026-12-23T16:23:49Z was cut short by a machine restart at 16:27:19Z during the first battery; "
                     "no step had finished and no output had been written")


def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_ledger() -> list[dict[str, Any]]:
    if not LEDGER.exists():
        return []
    return [json.loads(ln) for ln in LEDGER.read_text(encoding="utf-8").splitlines() if ln.strip()]


def plan(w: str) -> list[tuple[str, str, list[str]]]:
    out = [("first_round", sid, argv) for sid, argv in R.first_round_steps(w)] + [("dev", sid, argv) for sid, argv in R.dev_steps(w)]
    for _, sid, argv in out:
        assert not any(tok in " ".join(argv) for tok in RESERVED_ROOTS), sid
    assert len({sid for _, sid, _ in out}) == len(out)
    return out


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--status", action="store_true", help="print the ledger against the plan and exit")
    a = ap.parse_args()
    w = str(a.workers)
    steps = plan(w)
    led = read_ledger()
    done = {r["id"] for r in led if r.get("exit_code") == 0}
    if a.status:
        by = {r["id"]: r for r in led}
        for where, sid, _ in steps:
            r = by.get(sid)
            print(f"  [{where:11s}] {sid:38s} " + ("-" if r is None else f"exit {r['exit_code']}  {r['elapsed_s']:>9.1f} s  ended {r['ended_utc']}"))
        print(f"{len(done)} of {len(steps)} steps finished with exit code 0")
        return 0
    vs = R.verifier_state()
    if not vs["pinned"]:
        print("REFUSING TO RUN: verifier state", vs)
        return 3
    STEP_LOGS.mkdir(exist_ok=True)
    print(f"{_utc()} resumable pinned rerun: {len(done)} of {len(steps)} steps already finished; workers {w}", flush=True)
    for where, sid, argv in steps:
        if sid in done:
            continue
        cmd = [sys.executable, "-B", "-W", "error::RuntimeWarning", "rerun_with_pinned_verifier.py", "--only", sid, "--workers", w]
        t0, started = time.time(), _utc()
        with open(STEP_LOGS / f"driver__{sid}.out", "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=str(DEV_DIR), stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ)).returncode
        one = HERE / "pinned_rerun_log.json"
        rec: dict[str, Any] = {}
        status = None
        if one.exists():
            d = json.loads(one.read_text(encoding="utf-8"))
            status = d.get("status")
            recs = [s for s in d.get("steps", []) if s.get("id") == sid]
            rec = recs[0] if recs else {}
            shutil.copyfile(one, STEP_LOGS / f"pinned_rerun_log__{sid}.json")
            one.unlink()
        line = {"id": sid, "where": where, "argv": argv, "exit_code": rec.get("exit_code", None if rc == 0 else int(rc)), "frozen_script_return_code": int(rc), "frozen_script_status": status,
                "elapsed_s": rec.get("elapsed_s", round(time.time() - t0, 1)), "started_utc": started, "ended_utc": _utc(), "workers": int(w), "verifier_sha256": vs["sha256"]}
        with open(LEDGER, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(line) + "\n")
        print(_utc(), line, flush=True)
        if line["exit_code"] != 0 or rc != 0:
            print(f"STOPPED_AT_{sid}", flush=True)
            return 2
    led = read_ledger()
    ok = [r for r in led if r.get("exit_code") == 0]
    G.write_json(HERE / "pinned_steps_summary.json", {
        "script": "run_pinned_steps", "generated_utc": _utc(), "runtime": rt, "verifier": vs, "status": "COMPLETE" if len({r["id"] for r in ok}) == len(steps) else "INCOMPLETE",
        "frozen_script": "round10_11_dev/rerun_with_pinned_verifier.py", "frozen_script_sha256": G.sha256_file(DEV_DIR / "rerun_with_pinned_verifier.py"),
        "how_the_frozen_script_was_called": "once per step with `--only <step id> --workers <w>`, in the frozen order", "why": FIRST_LAUNCH_NOTE,
        "steps_in_plan": [sid for _, sid, _ in steps], "ledger": led, "sum_elapsed_s_of_finished_steps": round(sum(float(r["elapsed_s"]) for r in ok), 1),
        "reserved_roots_1070000_and_1080000_spent": False,
    })
    print(_utc(), "COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
