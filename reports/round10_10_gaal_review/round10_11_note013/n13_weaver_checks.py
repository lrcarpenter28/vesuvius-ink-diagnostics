"""Note 013, step 1 - Weaver's own verification steps (Note 012 section 4, item 1) under the wheel committed at `9fe8109`.

Runs, as child processes with `src` on the module path and nothing else changed:

    python -B -W error::RuntimeWarning scripts/verify_gaal_accel_parity.py --backend auto
    python -B -W error::RuntimeWarning -m pytest -p no:cacheprovider --tb=line -q -rA <one test file>

for the three test files the work order names and for the fourth one that Note 012 counts in "34 passed".  Before them
a child process reports which accelerator binary the environment resolves to, so the digest of the binary that ran is
in the output.  The tests replay worlds that were drawn before (Run F world 0 of `1069600|10696119`, and Weaver's
smoke namespace `1069700|10697099`); this script draws nothing itself.  Writes one file.

    python -B -W error::RuntimeWarning n13_weaver_checks.py [<out json>]
"""
from __future__ import annotations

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
TESTS = (
    "tests/test_round10_registration_rust_parity.py",
    "tests/test_round10_11_candidate_and_v2_builder.py",
    "tests/test_rust_vesuvius_fast_parity.py",
    "tests/test_round10_10_context_and_physical_anchor.py",
)
NAMED_IN_THE_WORK_ORDER = TESTS[:3]
WHEEL = REPO / "crates" / "vesuvius_fast" / "wheels" / "vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"
PROBE = ("import hashlib, json, pathlib, vesuvius_fast; p = pathlib.Path(vesuvius_fast.__file__).resolve().parent / 'vesuvius_fast.pyd'; "
         "print(json.dumps({'binary_sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'binary_bytes': p.stat().st_size, 'binary_in_site_packages': 'site-packages' in p.parts}))")


def utc(ts: float | None = None) -> str:
    d = _dt.datetime.now(_dt.timezone.utc) if ts is None else _dt.datetime.fromtimestamp(ts, _dt.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def env() -> dict[str, str]:
    e = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        e[k] = "1"
    e["PYTHONIOENCODING"] = "utf-8"
    e["HF_HUB_OFFLINE"] = "1"
    e["PYTHONPATH"] = str(REPO / "src")
    return e


def clean(s: str) -> str:
    """Repository paths become relative; anything else that looks like an absolute path is cut to its last name."""
    s = s.replace(str(REPO) + os.sep, "").replace(str(REPO).replace("\\", "/") + "/", "")
    return re.sub(r"[A-Za-z]:[\\/]+(?:[^\\/\s'\":]+[\\/]+)*([^\\/\s'\":]+)", r"\1", s).strip()


def run(cmd: list[str], e: dict[str, str]) -> tuple[subprocess.CompletedProcess, dict[str, Any]]:
    t0, w0 = time.perf_counter(), time.time()
    r = subprocess.run([sys.executable, "-B", "-W", "error::RuntimeWarning", *cmd], cwd=str(REPO), env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r, {"started_utc": utc(w0), "seconds": round(time.perf_counter() - t0, 1), "exit_code": r.returncode}


def git_status() -> list[str]:
    r = subprocess.run(["git", "-C", str(REPO), "status", "--short"], capture_output=True, text=True, check=True)
    return sorted(ln.rstrip() for ln in r.stdout.splitlines())


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "n13_weaver_checks.json"
    e = env()
    before = git_status()
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    import zipfile
    z = zipfile.ZipFile(WHEEL)
    wheel_pyd = hashlib.sha256(z.read([n for n in z.namelist() if n.endswith(".pyd")][0])).hexdigest()
    out: dict[str, Any] = {
        "what_this_is": "Weaver's verification steps of Note 012 section 4 item 1, run under the committed wheel as installed. 0.00 CU. Replays of worlds drawn before; this script draws nothing.",
        "head": head, "committed_wheel_sha256": hashlib.sha256(WHEEL.read_bytes()).hexdigest(), "binary_of_the_committed_wheel_sha256": wheel_pyd,
    }

    r, meta = run(["-c", PROBE], e)
    probe = json.loads(r.stdout) if r.returncode == 0 else {"stderr_last_line": clean(r.stderr.strip().splitlines()[-1]) if r.stderr.strip() else None}
    out["binary_the_child_processes_load"] = {**meta, **probe, "is_the_binary_of_the_committed_wheel": probe.get("binary_sha256") == wheel_pyd}

    r, meta = run([PARITY, "--backend", "auto"], e)
    try:
        printed = json.loads(r.stdout)
    except json.JSONDecodeError:
        printed = None
    out["parity_script"] = {"command": f"python -B -W error::RuntimeWarning {PARITY} --backend auto", **meta, "stderr_empty": not r.stderr.strip(), "printed": printed,
                            "stdout_tail_if_not_json": None if printed is not None else [clean(x)[:300] for x in r.stdout.splitlines()[-12:]],
                            "stderr_tail": [clean(x)[:300] for x in r.stderr.splitlines()[-6:]]}

    files: dict[str, Any] = {}
    for t in TESTS:
        r, meta = run(["-m", "pytest", "-p", "no:cacheprovider", "--tb=line", "-q", "-rA", t], e)
        lines = r.stdout.splitlines()
        tail = next((x.strip().strip("=").strip() for x in reversed(lines) if re.search(r"\b(passed|failed|error)", x)), None)
        m_p, m_f, m_e = re.search(r"(\d+) passed", tail or ""), re.search(r"(\d+) failed", tail or ""), re.search(r"(\d+) error", tail or "")
        files[t] = {
            "command": "python -B -W error::RuntimeWarning -m pytest -p no:cacheprovider --tb=line -q -rA " + t, **meta,
            "named_in_the_work_order": t in NAMED_IN_THE_WORK_ORDER,
            "passed": 0 if (tail and not m_p) else (None if not m_p else int(m_p.group(1))), "failed": 0 if (tail and not m_f) else (None if not m_f else int(m_f.group(1))),
            "errors": 0 if (tail and not m_e) else (None if not m_e else int(m_e.group(1))), "summary_line": tail,
            "passed_tests": [x.split(" ", 1)[1].strip() for x in lines if x.startswith("PASSED ")],
            "failed_tests": [x.split(" ", 1)[1].split(" - ")[0].strip() for x in lines if x.startswith("FAILED ")],
            "one_line_causes_as_printed": [clean(x)[:300] for x in lines if re.search(r"(Error|Exception)\b", x) and not x.startswith(("FAILED ", "PASSED "))],
        }
    out["test_files"] = files
    named = [files[t] for t in NAMED_IN_THE_WORK_ORDER]
    out["totals"] = {
        "the_three_files_of_the_work_order_passed|failed": [sum(f["passed"] or 0 for f in named), sum(f["failed"] or 0 for f in named)],
        "all_four_files_passed|failed": [sum(f["passed"] or 0 for f in files.values()), sum(f["failed"] or 0 for f in files.values())],
        "seconds_all_four": round(sum(f["seconds"] for f in files.values()), 1),
    }
    out["cache_or_bytecode_directories_left_in_the_repository"] = sorted(
        str(p.relative_to(REPO)).replace("\\", "/") for d in ("src", "tests", "scripts", "crates") for p in (REPO / d).rglob("*") if p.is_dir() and p.name in ("__pycache__", ".pytest_cache"))
    after = git_status()
    out["git_status_lines_that_appeared_or_went"] = sorted(set(before) ^ set(after))
    out["written_utc"] = utc()
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    p = out["parity_script"]["printed"] or {}
    print(json.dumps({"binary": out["binary_the_child_processes_load"], "status": p.get("status"), "backend": p.get("resolved_backend"), "parity_exit": out["parity_script"]["exit_code"],
                      "files": {t: [f["passed"], f["failed"], f["errors"], f["seconds"], f["failed_tests"]] for t, f in files.items()}, "totals": out["totals"],
                      "left_in_the_repository": out["cache_or_bytecode_directories_left_in_the_repository"], "git_status_changes": out["git_status_lines_that_appeared_or_went"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
