"""Records what Weaver's own verification steps (Note 010 section 3.2) return on this machine.  `0.00 CU`.

Step 2 of the protocol has two commands:
    python -B -W error::RuntimeWarning scripts/verify_gaal_accel_parity.py --backend auto
    python -B -W error::RuntimeWarning -m pytest tests/test_round10_registration_rust_parity.py tests/test_round10_10_context_and_physical_anchor.py

This script runs both as subprocesses, exactly so (single-threaded BLAS; the test run with `-p no:cacheprovider` so
that no cache directory is left in the repository, and with `src` on the module path), and writes
`n11_weaver_checks.json`.  It also takes in the output of the FIRST run of the parity script, which I made before any
accelerated run of this note and kept outside the repository, so that the order "self-check first, accelerator
after" can be read from one file.

Nothing private goes into the output: paths are reduced to names relative to the repository, and a failure is
recorded as the test's id, the exception type and one line of its message.

    python -B -W error::RuntimeWarning n11_record_weaver_checks.py --first-auto <file> --first-scipy <file>
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PARITY = "scripts/verify_gaal_accel_parity.py"
TESTS = ("tests/test_round10_registration_rust_parity.py", "tests/test_round10_10_context_and_physical_anchor.py")
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _utc(ts: float | None = None) -> str:
    d = _dt.datetime.now(_dt.timezone.utc) if ts is None else _dt.datetime.fromtimestamp(ts, _dt.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _env() -> dict[str, str]:
    env = dict(os.environ)
    for k in THREADS:
        env[k] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONPATH"] = str(REPO / "src")
    return env


def _clean(s: str) -> str:
    """Repository paths become relative; anything else that looks like an absolute path is cut to its last name."""
    s = s.replace(str(REPO) + os.sep, "").replace(str(REPO).replace("\\", "/") + "/", "").replace(str(REPO).replace("\\", "\\\\") + "\\\\", "")
    s = re.sub(r"[A-Za-z]:[\\/]+(?:[^\\/\s'\":]+[\\/]+)*([^\\/\s'\":]+)", r"\1", s)
    return s.strip()


def run_parity(backend: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-B", "-W", "error::RuntimeWarning", PARITY, "--backend", backend], cwd=str(REPO), env=_env(), capture_output=True, text=True)
    out: dict[str, Any] = {"command": f"python -B -W error::RuntimeWarning {PARITY} --backend {backend}", "started_utc": _utc(time.time() - (time.perf_counter() - t0)), "seconds": round(time.perf_counter() - t0, 1),
                           "exit_code": r.returncode, "stderr_empty": not r.stderr.strip()}
    try:
        out["printed"] = json.loads(r.stdout)
    except json.JSONDecodeError:
        out["printed"] = None
        out["stdout_first_lines"] = [_clean(x) for x in r.stdout.splitlines()[:8]]
    return out


def run_tests() -> dict[str, Any]:
    t0 = time.perf_counter()
    cmd = [sys.executable, "-B", "-W", "error::RuntimeWarning", "-m", "pytest", "-p", "no:cacheprovider", "--tb=line", "-q", *TESTS]
    r = subprocess.run(cmd, cwd=str(REPO), env=_env(), capture_output=True, text=True)
    lines = r.stdout.splitlines()
    failed = [x.split(" ", 1)[1].split(" - ")[0].strip() for x in lines if x.startswith("FAILED ")]
    causes = [_clean(x)[:260] for x in lines if re.search(r"(Error|Exception)\b", x) and not x.startswith("FAILED ")]
    tail = next((x.strip().strip("=").strip() for x in reversed(lines) if re.search(r"\b(passed|failed|error)", x)), None)
    m_p, m_f = re.search(r"(\d+) passed", tail or ""), re.search(r"(\d+) failed", tail or "")
    return {
        "command": "python -B -W error::RuntimeWarning -m pytest -p no:cacheprovider --tb=line -q " + " ".join(TESTS),
        "note": "Weaver's command with three additions: no cache directory, one-line tracebacks, quiet output; `src` is on the module path",
        "started_utc": _utc(time.time() - (time.perf_counter() - t0)), "seconds": round(time.perf_counter() - t0, 1), "exit_code": r.returncode,
        "passed": None if not m_p else int(m_p.group(1)), "failed": 0 if (m_p and not m_f) else (None if not m_f else int(m_f.group(1))), "summary_line": tail,
        "failed_tests": failed, "one_line_causes_as_printed": causes,
    }


def first_run(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    return {"kept_outside_the_repository": True, "file_written_utc": _utc(p.stat().st_mtime), "file_sha256": _sha(p), "printed": json.loads(p.read_text(encoding="utf-8"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-auto", default=None, help="saved output of the first run with --backend auto")
    ap.add_argument("--first-scipy", default=None, help="saved output of the first run with --backend scipy_fast")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    for d in ("src", "tests", "scripts"):
        assert not [p for p in (REPO / d).rglob("__pycache__")], f"a bytecode directory exists under {d} before the run"
    out: dict[str, Any] = {
        "what": "Weaver's verification steps of Note 010 section 3.2, as they ran on this machine", "written_utc": _utc(),
        "python": sys.version.split()[0], "thread_env_in_the_subprocesses": {k: "1" for k in THREADS},
        "parity_script_sha256": _sha(REPO / PARITY), "test_files_sha256": {t: _sha(REPO / t) for t in TESTS},
        "parity_script_first_run_before_any_accelerated_run": {"auto": first_run(a.first_auto), "scipy_fast": first_run(a.first_scipy)},
        "parity_script_rerun_after_the_batteries": {"auto": run_parity("auto")},
    }
    if not a.skip_tests:
        out["the_two_test_files"] = run_tests()
        f = out["the_two_test_files"]
        out["my_reading_of_the_failures"] = {
            "tests/test_round10_10_context_and_physical_anchor.py::test_deduplicated_air_lag_decomposition_exact_identity_and_counts":
                "imports scripts/local_replay_wave10_targets.py, which imports torch; torch is not installed in this environment. An environment gap, not an accelerator fault.",
            "tests/test_round10_10_context_and_physical_anchor.py::test_historical_10_9_manifests_and_review_untouched":
                "opens reports/round10_9_ada_review/audit_manifest.json, which this checkout does not hold (git tracks no file under that directory). An environment gap, not an accelerator fault.",
        } if f["failed_tests"] else {}
        out["failures_are_exactly_the_two_explained"] = sorted(f["failed_tests"]) == sorted(out["my_reading_of_the_failures"])
    leftovers = [str(p.relative_to(REPO)).replace("\\", "/") for d in ("src", "tests", "scripts") for p in (REPO / d).rglob("__pycache__")] + [x for x in (".pytest_cache",) if (REPO / x).exists()]
    out["cache_or_bytecode_directories_left_in_the_repository"] = leftovers
    pr = out["parity_script_rerun_after_the_batteries"]["auto"]["printed"] or {}
    out["rerun_status"] = pr.get("status")
    out["rerun_resolved_backend"] = pr.get("resolved_backend")
    dst = HERE / "n11_weaver_checks.json"
    dst.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("rerun_status", "rerun_resolved_backend", "cache_or_bytecode_directories_left_in_the_repository")}))
    if not a.skip_tests:
        print(json.dumps({k: out["the_two_test_files"][k] for k in ("passed", "failed", "failed_tests", "summary_line", "seconds")}), out.get("failures_are_exactly_the_two_explained"))
    print(dst.name, "sha256", _sha(dst))
    return 0 if (out["rerun_status"] == "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED" and not leftovers) else 2


if __name__ == "__main__":
    sys.exit(main())
