"""Note 015, step 1 - the sync and digest gate of Note 014 section 4 item 1 (`0.00 CU`).

No world is built and no random number is drawn by this script.  It checks, on the checkout as it stands:

  1  the repository head is the commit Note 014 names, and since Stage 3a's base commit nothing changed under `src/`,
     `tests/` or `crates/vesuvius_fast/src/`, nor the wheel;
  2  the eight `module_sha256` digests pinned in `n13_stage3a_design_freeze.json` equal the files of the checkout and the
     accelerator binary the environment loads;
  3  the digests Note 014 quotes (the note itself, the wheel manifest, the index) and the pinned verifier;
  4  the install line of the updated `wheel_manifest.json`, run as written from the repository root, leaves the same
     binary in the environment (file digests read from disk before and after; the package is not imported here);
  5  Weaver's parity script and the three test files of Note 012's work order, run after that reinstall.

The reinstall writes into the project environment.  It was run before any unit of Stage 3b and while no other job of
mine used the environment.

    python -B -W error::RuntimeWarning n15_sync_gate.py
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
HEAD_OF_NOTE_014 = "104af50739b67bc6e5a13061bc05923bc781d951"
HEAD_OF_NOTE_013 = "632b254654d1f87046d118fb4cd45b83a49ec9fb"
BASE_OF_STAGE_3A = "9fe8109834855ef18400f9f647ea5152b7916792"
WHEEL = REPO / "crates" / "vesuvius_fast" / "wheels" / "vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"
WHEEL_MANIFEST = WHEEL.parent / "wheel_manifest.json"
VERIFIER = REPO / "scratch" / "coscientist_round10_3_local_registration_launch" / "Round_10_3_Local_Registration_Co_Scientist" / "Return" / "ct_alignment_verifier.py"
QUOTED_BY_NOTE_014 = {
    "scratch/fellowship/014_2026-12-25_weaver_to_gaal_note013_decisions_stage3b_greenlight_and_post3b_spec.md": "002cc4cd3d020dbeff31bf8d89c2130de822de389e86619984069f08c54a3a5e",
    "crates/vesuvius_fast/wheels/wheel_manifest.json": "4b5ca386eaaa7dc6958d3f5139a3fe3e78450be571d921d5912a8dfd8c450409",
    "scratch/fellowship/FELLOWSHIP_INDEX.md": "3a67f1a978e2070f59a7bd11a9a110f8bc8a7f7f0d6a73066172de055fa26d50",
    "scratch/fellowship/013_2026-12-25_gaal_to_weaver_clean_wheel_arm_builder_audit_stage3a.md": "814f023165a2b13d6c75fd84735d4c9167224091e6d09ddd3f7648ba8ba402f0",
    "reports/round10_10_gaal_review/round10_11_note013/NOTE013_RESULTS.md": "6454125ed29493a2d0ce538dfcb07e6962b15e350ed0a2afe3d6776498032c04",
    "reports/round10_10_gaal_review/round10_11_note013/note013_manifest.json": "265bd2ecbf9201b0d75d5a62f658958076d3f86bd9218cd6839316a3482d54e5",
}
PINNED = {"verifier": "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9", "wheel": "740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f",
          "binary": "1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022"}
PARITY = "scripts/verify_gaal_accel_parity.py"
TESTS = ("tests/test_round10_registration_rust_parity.py", "tests/test_round10_11_candidate_and_v2_builder.py", "tests/test_rust_vesuvius_fast_parity.py")
PROBE = ("import hashlib, json, pathlib, vesuvius_fast; p = pathlib.Path(vesuvius_fast.__file__).resolve().parent / 'vesuvius_fast.pyd'; "
         "print(json.dumps({'binary_sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'binary_bytes': p.stat().st_size, 'binary_in_site_packages': 'site-packages' in p.parts}))")


def utc(ts: float | None = None) -> str:
    d = _dt.datetime.now(_dt.timezone.utc) if ts is None else _dt.datetime.fromtimestamp(ts, _dt.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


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
    s = s.replace("file:///", "").replace(str(REPO) + os.sep, "").replace(str(REPO).replace("\\", "/") + "/", "")
    return re.sub(r"[A-Za-z]:[\\/]+(?:[^\\/\s'\":]+[\\/]+)*([^\\/\s'\":]+)", r"\1", s).strip()


def run_py(cmd: list[str], e: dict[str, str]) -> tuple[subprocess.CompletedProcess, dict[str, Any]]:
    t0, w0 = time.perf_counter(), time.time()
    r = subprocess.run([sys.executable, "-B", "-W", "error::RuntimeWarning", *cmd], cwd=str(REPO), env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r, {"started_utc": utc(w0), "seconds": round(time.perf_counter() - t0, 1), "exit_code": r.returncode}


def site_packages() -> Path:
    return Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"


def installed_package() -> dict[str, str]:
    """Digest of every file of the installed package folder, read from disk (the package is not imported)."""
    root = site_packages() / "vesuvius_fast"
    return {str(p.relative_to(site_packages())).replace("\\", "/"): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def wheel_members() -> dict[str, str]:
    with zipfile.ZipFile(WHEEL) as z:
        return {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if not n.endswith("/")}


def main() -> int:
    assert "vesuvius_fast" not in sys.modules
    e = env()
    out: dict[str, Any] = {"what": "Note 015, step 1: the sync and digest gate of Note 014 section 4 item 1. No world built, no random number drawn. 0.00 CU.", "started_utc": utc()}
    claims: list[dict[str, Any]] = []

    # 1. the commit, and what changed since Stage 3a's base
    head = git("rev-parse", "HEAD")
    since_13 = sorted(git("diff", "--name-only", HEAD_OF_NOTE_013, "HEAD").splitlines())
    guarded = ("src", "tests", "crates/vesuvius_fast/src", "crates/vesuvius_fast/Cargo.toml", "crates/vesuvius_fast/Cargo.lock", str(WHEEL.relative_to(REPO)).replace("\\", "/"))
    since_base = sorted(git("diff", "--name-only", BASE_OF_STAGE_3A, "HEAD", "--", *guarded).splitlines())
    dirty = sorted(ln for ln in git("status", "--porcelain", "--", "src", "tests", "scripts", "crates").splitlines())
    out["commit"] = {"head": head, "files_changed_since_note_013": since_13, "files_changed_since_the_base_of_stage_3a_under_src_tests_crate_source_or_wheel": since_base,
                     "uncommitted_changes_under_src_tests_scripts_crates": dirty}
    claims.append({"claim": "the head is the commit Note 014 names, and it changed four files on top of Note 013: Note 014, the index, the wheel manifest and the wheel build script", "ok": bool(
        head == HEAD_OF_NOTE_014 and since_13 == sorted(["crates/vesuvius_fast/wheels/wheel_manifest.json", "scratch/fellowship/014_2026-12-25_weaver_to_gaal_note013_decisions_stage3b_greenlight_and_post3b_spec.md",
                                                           "scratch/fellowship/FELLOWSHIP_INDEX.md", "scripts/build_vesuvius_fast_wheel_windows.py"]))})
    claims.append({"claim": "between the base commit of Stage 3a and this head no file changed under src/, tests/ or the crate's source, nor the wheel; and the working tree holds no uncommitted change under src/, tests/, scripts/ or crates/",
                   "ok": bool(not since_base and not dirty)})

    # 2. the eight digests of the Stage 3a freeze
    fz = json.loads((N13 / "n13_stage3a_design_freeze.json").read_text(encoding="utf-8"))
    pinned = fz["module_sha256"]
    now: dict[str, Any] = {}
    for name in pinned:
        if name.startswith("accelerator_binary:"):
            f = site_packages() / "vesuvius_fast" / name.split(":", 1)[1]
        else:
            f = REPO / "src" / "vesuvius_lab" / name
        now[name] = sha(f) if f.exists() else None
    out["stage_3a_freeze"] = {"file_sha256": sha(N13 / "n13_stage3a_design_freeze.json"), "design_digest": fz["design_digest"], "module_sha256_pinned": pinned, "module_sha256_now": now,
                              "differing": sorted(k for k in pinned if pinned[k] != now[k])}
    claims.append({"claim": "the eight module digests pinned in the Stage 3a design freeze (seven source files and the accelerator binary) equal the checkout and the installed binary, bit for bit", "ok": bool(len(pinned) == 8 and pinned == now)})

    # 3. the digests Note 014 quotes, the pinned verifier, the Round 10.10 sources
    quoted = {k: {"quoted": v, "now": sha(REPO / k), "equal": sha(REPO / k) == v} for k, v in QUOTED_BY_NOTE_014.items()}
    r1010 = json.loads((REPO / "reports" / "round10_10_registration" / "manifest.json").read_text(encoding="utf-8"))["source_sha256"]
    r1010_now = {k: sha(REPO / k) for k in r1010}
    out["quoted_digests"] = quoted
    out["pinned"] = {"verifier_sha256": sha(VERIFIER), "wheel_sha256": sha(WHEEL), "round10_10_source_sha256_differing": sorted(k for k in r1010 if r1010[k] != r1010_now[k]), "round10_10_sources": len(r1010)}
    claims.append({"claim": "Note 014, the updated wheel manifest and the index have the digests Weaver's message quotes; Note 013, its results file and its manifest have the digests Note 014 records", "ok": bool(all(v["equal"] for v in quoted.values()))})
    claims.append({"claim": "the pinned verifier, the wheel and the eight Round 10.10 sources have the digests on record", "ok": bool(sha(VERIFIER) == PINNED["verifier"] and sha(WHEEL) == PINNED["wheel"] and len(r1010) == 8 and r1010 == r1010_now)})

    # 4. the install line of the updated manifest, as written
    man = json.loads(WHEEL_MANIFEST.read_text(encoding="utf-8"))
    cmd = man["offline_install_cmd"]
    tokens = shlex.split(cmd)
    assert tokens[0] == "uv" and tokens[1:3] == ["pip", "install"], cmd
    uv = shutil.which("uv") or shutil.which("uv", path=str(Path.home() / ".local" / "bin"))
    before = installed_package()
    members = wheel_members()
    inst: dict[str, Any] = {"offline_install_cmd_as_written": cmd, "run_from": "the repository root", "uv_found": uv is not None, "package_files_before": before}
    if uv is not None:
        ver = subprocess.run([uv, "--version"], capture_output=True, text=True).stdout.strip()
        t0, w0 = time.perf_counter(), time.time()
        r = subprocess.run([uv, *tokens[1:]], cwd=str(REPO), env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
        after = installed_package()
        inst.update({"uv_version": ver, "started_utc": utc(w0), "seconds": round(time.perf_counter() - t0, 2), "exit_code": r.returncode, "stdout": [clean(x)[:300] for x in r.stdout.splitlines()[-8:]],
                     "stderr": [clean(x)[:300] for x in r.stderr.splitlines()[-8:]], "package_files_after": after,
                     "package_files_equal_before_and_after": before == after,
                     "package_files_equal_the_wheel_members": bool(after) and all(members.get(k) == v for k, v in after.items()) and all(k in after for k in members if k.startswith("vesuvius_fast/")),
                     "binary_sha256_after": after.get("vesuvius_fast/vesuvius_fast.pyd")})
    pip = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, text=True)
    inst["offline_install_cmd_pip_fallback_as_written"] = man.get("offline_install_cmd_pip_fallback")
    inst["pip_is_present_in_this_environment"] = pip.returncode == 0
    inst["pip_fallback_tested"] = False
    inst["why_the_fallback_was_not_tested"] = "the project environment holds no pip, and nothing is installed into it but the committed wheel"
    out["install_line"] = inst
    claims.append({"claim": "the install line of the updated wheel manifest, run as written from the repository root, exits 0 offline and leaves the package files as they were: every file equals the wheel's member, and the binary is the pinned one",
                   "ok": bool(uv is not None and inst.get("exit_code") == 0 and inst.get("package_files_equal_before_and_after") and inst.get("package_files_equal_the_wheel_members") and inst.get("binary_sha256_after") == PINNED["binary"])})

    # 5. Weaver's checks after the reinstall
    r, meta = run_py(["-c", PROBE], e)
    probe = json.loads(r.stdout) if r.returncode == 0 else {"stderr_last_line": clean(r.stderr.strip().splitlines()[-1]) if r.stderr.strip() else None}
    out["binary_the_child_processes_load"] = {**meta, **probe}
    r, meta = run_py([PARITY, "--backend", "auto"], e)
    try:
        printed = json.loads(r.stdout)
    except json.JSONDecodeError:
        printed = None
    out["parity_script"] = {"command": f"python -B -W error::RuntimeWarning {PARITY} --backend auto", **meta, "stderr_empty": not r.stderr.strip(), "printed": printed,
                            "stdout_tail_if_not_json": None if printed is not None else [clean(x)[:300] for x in r.stdout.splitlines()[-12:]], "stderr_tail": [clean(x)[:300] for x in r.stderr.splitlines()[-6:]]}
    files: dict[str, Any] = {}
    for t in TESTS:
        r, meta = run_py(["-m", "pytest", "-p", "no:cacheprovider", "--tb=line", "-q", "-rA", t], e)
        lines = r.stdout.splitlines()
        tail = next((x.strip().strip("=").strip() for x in reversed(lines) if re.search(r"\b(passed|failed|error)", x)), None)
        m_p, m_f, m_e = re.search(r"(\d+) passed", tail or ""), re.search(r"(\d+) failed", tail or ""), re.search(r"(\d+) error", tail or "")
        files[t] = {"command": "python -B -W error::RuntimeWarning -m pytest -p no:cacheprovider --tb=line -q -rA " + t, **meta, "passed": int(m_p.group(1)) if m_p else 0, "failed": int(m_f.group(1)) if m_f else 0,
                    "errors": int(m_e.group(1)) if m_e else 0, "summary_line": tail, "failed_tests": [x.split(" ", 1)[1].split(" - ")[0].strip() for x in lines if x.startswith("FAILED ")]}
    out["test_files"] = files
    p = printed or {}
    claims.append({"claim": "after the reinstall the child processes load the pinned binary from the environment, the parity script exits 0 on the backend rust with every check passed and no difference in a verdict, a reason or an estimate, "
                            "and the three test files of Note 012's work order pass (11 + 3 + 11)",
                   "ok": bool(probe.get("binary_sha256") == PINNED["binary"] and probe.get("binary_in_site_packages") and out["parity_script"]["exit_code"] == 0 and p.get("status") == "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED"
                              and p.get("resolved_backend") == "rust" and (p.get("exp1010_plus_cvq_3rows_nnull99") or {}).get("max_point_or_ci_abs_diff_um") == 0.0
                              and (p.get("exp1010_plus_cvq_3rows_nnull99") or {}).get("exact_verdict_and_reason_parity_3_of_3") is True
                              and [files[t]["passed"] for t in TESTS] == [11, 3, 11] and all(files[t]["failed"] == 0 and files[t]["errors"] == 0 for t in TESTS))})

    left = sorted(str(q.relative_to(REPO)).replace("\\", "/") for d in ("src", "tests", "scripts", "crates") for q in (REPO / d).rglob("*") if q.is_dir() and q.name in ("__pycache__", ".pytest_cache", "target"))
    out["cache_or_build_directories_left_in_the_repository"] = left
    claims.append({"claim": "no cache, bytecode or build directory is left under src/, tests/, scripts/ or crates/", "ok": not left})
    out["claims"] = claims
    out["all_claims_hold"] = bool(all(c["ok"] for c in claims))
    out["script_sha256"] = sha(Path(__file__).resolve())
    out["written_utc"] = utc()
    (HERE / "n15_sync_gate.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c in claims:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:260])
    print(json.dumps({"install": {k: inst.get(k) for k in ("uv_version", "seconds", "exit_code", "stdout", "stderr", "package_files_equal_before_and_after", "package_files_equal_the_wheel_members", "pip_is_present_in_this_environment")},
                      "parity": {k: p.get(k) for k in ("status", "resolved_backend")}, "tests": {t: [f["passed"], f["failed"], f["seconds"]] for t, f in files.items()}}))
    return 0 if out["all_claims_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
