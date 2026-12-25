"""Runs Weaver's own verification steps (Note 010 section 3.2) under a rebuilt accelerator binary and records what they return.

The two commands are the ones `n11_record_weaver_checks.py` of Note 011 ran under the committed wheel, run the same way:

    python -B -W error::RuntimeWarning scripts/verify_gaal_accel_parity.py --backend auto
    python -B -W error::RuntimeWarning -m pytest -p no:cacheprovider --tb=line -q tests/test_round10_registration_rust_parity.py tests/test_round10_10_context_and_physical_anchor.py

The one difference is the module path of the child processes: the folder given as the first argument, which holds the
rebuilt `vesuvius_fast` package, comes before `src` and before the project environment.  Nothing is installed.  Before
the two commands a third child process reports which binary that path resolves to, so the digest of the binary that
ran is in the output.  Writes one file.

    python -B -W error::RuntimeWarning weaver_checks_under_rebuild.py <folder holding the rebuilt package> [<out json>]
"""
from __future__ import annotations

import datetime as _dt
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
PROBE = ("import hashlib, json, pathlib, vesuvius_fast; p = pathlib.Path(vesuvius_fast.__file__).resolve().parent / 'vesuvius_fast.pyd'; "
         "print(json.dumps({'binary_sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'binary_bytes': p.stat().st_size, 'binary_in_site_packages': 'site-packages' in p.parts}))")


def utc(ts: float | None = None) -> str:
    d = _dt.datetime.now(_dt.timezone.utc) if ts is None else _dt.datetime.fromtimestamp(ts, _dt.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def env(package_folder: Path) -> dict[str, str]:
    e = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e[k] = "1"
    e["PYTHONIOENCODING"] = "utf-8"
    e["HF_HUB_OFFLINE"] = "1"
    e["PYTHONPATH"] = os.pathsep.join([str(package_folder), str(REPO / "src")])
    return e


def clean(s: str) -> str:
    """Repository paths become relative; anything else that looks like an absolute path is cut to its last name."""
    s = s.replace(str(REPO) + os.sep, "").replace(str(REPO).replace("\\", "/") + "/", "")
    return re.sub(r"[A-Za-z]:[\\/]+(?:[^\\/\s'\":]+[\\/]+)*([^\\/\s'\":]+)", r"\1", s).strip()


def run(cmd: list[str], e: dict[str, str]) -> tuple[subprocess.CompletedProcess, dict[str, Any]]:
    t0, w0 = time.perf_counter(), time.time()
    r = subprocess.run([sys.executable, "-B", "-W", "error::RuntimeWarning", *cmd], cwd=str(REPO), env=e, capture_output=True, text=True)
    return r, {"started_utc": utc(w0), "seconds": round(time.perf_counter() - t0, 1), "exit_code": r.returncode}


def main() -> int:
    package_folder = Path(sys.argv[1]).resolve()
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "weaver_checks_under_rebuild.json"
    e = env(package_folder)
    out: dict[str, Any] = {"what_this_is": "Weaver's verification steps of Note 010 section 3.2, run under a rebuilt accelerator binary that is loaded from a folder outside the project environment. 0.00 CU."}

    r, meta = run(["-c", PROBE], e)
    out["binary_the_child_processes_load"] = {**meta, **(json.loads(r.stdout) if r.returncode == 0 else {"stderr_last_line": clean(r.stderr.strip().splitlines()[-1]) if r.stderr.strip() else None})}

    r, meta = run([PARITY, "--backend", "auto"], e)
    try:
        printed = json.loads(r.stdout)
    except json.JSONDecodeError:
        printed = None
    out["parity_script"] = {"command": f"python -B -W error::RuntimeWarning {PARITY} --backend auto", **meta, "stderr_empty": not r.stderr.strip(), "printed": printed}

    r, meta = run(["-m", "pytest", "-p", "no:cacheprovider", "--tb=line", "-q", *TESTS], e)
    lines = r.stdout.splitlines()
    tail = next((x.strip().strip("=").strip() for x in reversed(lines) if re.search(r"\b(passed|failed|error)", x)), None)
    m_p, m_f = re.search(r"(\d+) passed", tail or ""), re.search(r"(\d+) failed", tail or "")
    out["the_two_test_files"] = {
        "command": "python -B -W error::RuntimeWarning -m pytest -p no:cacheprovider --tb=line -q " + " ".join(TESTS), **meta,
        "passed": None if not m_p else int(m_p.group(1)), "failed": 0 if (m_p and not m_f) else (None if not m_f else int(m_f.group(1))), "summary_line": tail,
        "failed_tests": [x.split(" ", 1)[1].split(" - ")[0].strip() for x in lines if x.startswith("FAILED ")],
        "one_line_causes_as_printed": [clean(x)[:260] for x in lines if re.search(r"(Error|Exception)\b", x) and not x.startswith("FAILED ")],
    }

    out["cache_or_bytecode_directories_left_in_the_repository"] = sorted(
        str(p.relative_to(REPO)).replace("\\", "/") for d in ("src", "tests", "scripts", "crates") for p in (REPO / d).rglob("*") if p.is_dir() and p.name in ("__pycache__", ".pytest_cache"))
    out["written_utc"] = utc()
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    p = out["parity_script"]["printed"] or {}
    t = out["the_two_test_files"]
    print(json.dumps({"binary": out["binary_the_child_processes_load"], "status": p.get("status"), "backend": p.get("resolved_backend"), "passed": t["passed"], "failed": t["failed"], "failed_tests": t["failed_tests"],
                      "left_in_the_repository": out["cache_or_bytecode_directories_left_in_the_repository"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
