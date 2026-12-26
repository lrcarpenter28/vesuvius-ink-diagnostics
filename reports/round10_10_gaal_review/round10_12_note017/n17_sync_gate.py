"""Note 017, step 1 - the sync and digest gate of Note 016 section 3 item 1 (`0.00 CU`).

No world is built and no random number is drawn by this script.  It checks, on the checkout as it stands:

  1  the repository head is the commit Note 016 names, one commit on top of the commit of Note 015, and what that commit
     changed;
  2  of the eight `module_sha256` digests pinned in the design freeze of Stage 3b, seven equal the checkout and the
     installed binary, and the eighth, the Schedule-B builder, has the digest Note 016 names for the patched file;
  3  the digests Note 016 quotes (the note, the patched builder, the gate report, the index, Note 015 and its files),
     that the index gained lines only, and the pinned verifier, wheel and Round 10.10 sources;
  4  what Weaver's gate report records about its own inputs: the builder, the arm and my two cell 9 tables;
  5  Weaver's parity script and the three test files of the work order (29 tests).

Nothing is installed.  The script reads files, asks git, and runs the parity script and pytest as child processes.

    python -B -W error::RuntimeWarning n17_sync_gate.py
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
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
N15 = REVIEW / "round10_11_note015"
HEAD_OF_NOTE_016 = "8189ba6fc589d80d437540f06754bd565e41c31a"
HEAD_OF_NOTE_015 = "6718b3c2e6798aae8b5323108665fb73447d982a"
WHEEL = REPO / "crates" / "vesuvius_fast" / "wheels" / "vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"
VERIFIER = REPO / "scratch" / "coscientist_round10_3_local_registration_launch" / "Round_10_3_Local_Registration_Co_Scientist" / "Return" / "ct_alignment_verifier.py"
NOTE_016 = "scratch/fellowship/016_2026-12-25_weaver_to_gaal_note015_hard_stop_rulings_v2_hardening_and_round10_12_charter.md"
BUILDER = "src/vesuvius_lab/round10_11_v2_builder.py"
GATE = "reports/round10_11_v2_hardening_gate/note016_v2_hardening_gate.json"
INDEX = "scratch/fellowship/FELLOWSHIP_INDEX.md"
CHANGED_BY_NOTE_016 = sorted([GATE, NOTE_016, INDEX, "scripts/verify_note016_v2_builder_hardening.py", BUILDER, "tests/test_round10_11_candidate_and_v2_builder.py"])
QUOTED_BY_NOTE_016 = {
    NOTE_016: "7e774365f212af19f8d0f27e5da374f3dd449d01e4917bed2382e64a0d6b9d44",
    BUILDER: "3a1477f8dd16b420b5b4307af5786c3fcfabc6de6bb61076514ea71292ee0d79",
    GATE: "a77c623d21a963b2d175fee398d61603153ec6e41ee5b89caa8b971a4b6c2762",
    INDEX: "58048432a8ade29b0cd4fc305b7010c4e64363245a36b741dbc656d5e03aa0a6",
    "scratch/fellowship/015_2026-12-25_gaal_to_weaver_stage3b_hard_stop_s1_oblique_share050.md": "59739f7c68ced49b6de916769131336ec9b83d6dbd0dafc41108a67969e3957c",
    "reports/round10_10_gaal_review/round10_11_note015/NOTE015_RESULTS.md": "77f92c9307d131f573f14124d25bafd94500fe2f85eee99821e255ca623c5302",
    "reports/round10_10_gaal_review/round10_11_note015/note015_manifest.json": "f382dc052ae0aec5270737f8bdb6615fd5e82bdbf248a10d2f2668935660e564",
}
INDEX_AT_NOTE_015 = "bdd3b3e1a47cb2a19d5eac22e01397ea24457e9779c8e0a0e3e94929e83e2025"
PINNED = {"verifier": "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9", "wheel": "740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f",
          "binary": "1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022", "arm": "66f34df891bdf9e0d32dbd6c55a81294cbfd86022bc7acff1bb12cdac0d08e82"}
PARITY = "scripts/verify_gaal_accel_parity.py"
TESTS = ("tests/test_round10_registration_rust_parity.py", "tests/test_round10_11_candidate_and_v2_builder.py", "tests/test_rust_vesuvius_fast_parity.py")
PASSED_EXPECTED = [11, 7, 11]
PROBE = ("import hashlib, json, pathlib, vesuvius_fast; p = pathlib.Path(vesuvius_fast.__file__).resolve().parent / 'vesuvius_fast.pyd'; "
         "print(json.dumps({'binary_sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'binary_bytes': p.stat().st_size, 'binary_in_site_packages': 'site-packages' in p.parts}))")


def utc(ts: float | None = None) -> str:
    d = _dt.datetime.now(_dt.timezone.utc) if ts is None else _dt.datetime.fromtimestamp(ts, _dt.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args: str, text: bool = True) -> Any:
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=text, check=True)
    return r.stdout.strip() if text else r.stdout


def env() -> dict[str, str]:
    e = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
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


def main() -> int:
    assert "vesuvius_fast" not in sys.modules
    e = env()
    out: dict[str, Any] = {"what": "Note 017, step 1: the sync and digest gate of Note 016 section 3 item 1. No world built, no random number drawn, nothing installed. 0.00 CU.", "started_utc": utc()}
    claims: list[dict[str, Any]] = []

    # 1. the commit and what it changed
    head = git("rev-parse", "HEAD")
    on_top = git("rev-list", "--count", f"{HEAD_OF_NOTE_015}..HEAD")
    since_15 = sorted(git("diff", "--name-only", HEAD_OF_NOTE_015, "HEAD").splitlines())
    status_15 = sorted(git("diff", "--name-status", HEAD_OF_NOTE_015, "HEAD").splitlines())
    dirty = sorted(ln for ln in git("status", "--porcelain", "--", "src", "tests", "scripts", "crates").splitlines())
    mine = sorted(git("diff", "--name-only", HEAD_OF_NOTE_015, "HEAD", "--", "reports/round10_10_gaal_review", "scratch/fellowship/015_2026-12-25_gaal_to_weaver_stage3b_hard_stop_s1_oblique_share050.md").splitlines())
    out["commit"] = {"head": head, "branch": git("branch", "--show-current"), "commits_on_top_of_note_015": int(on_top), "files_changed_since_note_015": status_15,
                     "files_of_mine_changed_since_note_015": mine, "uncommitted_changes_under_src_tests_scripts_crates": dirty}
    claims.append({"claim": "the head is the commit Note 016 names, one commit on top of the commit of Note 015; it changed six files: Note 016, the index, the gate report, the gate script, the Schedule-B builder and one test file",
                   "ok": bool(head == HEAD_OF_NOTE_016 and on_top == "1" and since_15 == CHANGED_BY_NOTE_016)})
    claims.append({"claim": "that commit changed no file of my review folders and not Note 015, and the working tree holds no uncommitted change under src/, tests/, scripts/ or crates/", "ok": bool(not mine and not dirty)})

    # 2. the eight digests of the Stage 3b freeze
    fz = json.loads((N15 / "n15_stage3b_design_freeze.json").read_text(encoding="utf-8"))
    pinned = fz["module_sha256"]
    now: dict[str, Any] = {}
    for name in pinned:
        f = site_packages() / "vesuvius_fast" / name.split(":", 1)[1] if name.startswith("accelerator_binary:") else REPO / "src" / "vesuvius_lab" / name
        now[name] = sha(f) if f.exists() else None
    differing = sorted(k for k in pinned if pinned[k] != now[k])
    out["stage_3b_freeze"] = {"file_sha256": sha(N15 / "n15_stage3b_design_freeze.json"), "module_sha256_pinned": pinned, "module_sha256_now": now, "differing": differing}
    claims.append({"claim": "of the eight module digests pinned in the design freeze of Stage 3b, seven equal the checkout and the installed binary bit for bit (the candidate arm and the binary among them); "
                            "the one that differs is the Schedule-B builder, and it has the digest Note 016 names for the patched file",
                   "ok": bool(len(pinned) == 8 and differing == ["round10_11_v2_builder.py"] and now["round10_11_v2_builder.py"] == QUOTED_BY_NOTE_016[BUILDER]
                              and now["round10_11_candidate_arm.py"] == PINNED["arm"] and now["accelerator_binary:vesuvius_fast.pyd"] == PINNED["binary"])})

    # 3. the digests Note 016 quotes, the index, the pinned files
    quoted = {k: {"quoted": v, "now": sha(REPO / k), "equal": sha(REPO / k) == v} for k, v in QUOTED_BY_NOTE_016.items()}
    index_then = hashlib.sha256(git("cat-file", "blob", f"{HEAD_OF_NOTE_015}:{INDEX}", text=False)).hexdigest()
    numstat = git("diff", "--numstat", HEAD_OF_NOTE_015, "HEAD", "--", INDEX).split()[:2]
    r1010 = json.loads((REPO / "reports" / "round10_10_registration" / "manifest.json").read_text(encoding="utf-8"))["source_sha256"]
    r1010_now = {k: sha(REPO / k) for k in r1010}
    out["quoted_digests"] = quoted
    out["index"] = {"sha256_at_the_commit_of_note_015": index_then, "lines_added_and_removed_since": numstat}
    out["pinned"] = {"verifier_sha256": sha(VERIFIER), "wheel_sha256": sha(WHEEL), "round10_10_source_sha256_differing": sorted(k for k in r1010 if r1010[k] != r1010_now[k]), "round10_10_sources": sorted(r1010)}
    claims.append({"claim": "Note 016, the patched builder, the gate report and the index have the digests Weaver's message quotes; Note 015, its results file and its manifest have the digests Note 016 records; "
                            "the index gained 19 lines and lost none since the commit of Note 015",
                   "ok": bool(all(v["equal"] for v in quoted.values()) and index_then == INDEX_AT_NOTE_015 and numstat == ["19", "0"])})
    claims.append({"claim": "the pinned verifier, the wheel and the eight Round 10.10 sources (round10_9_registration.py among them) have the digests on record",
                   "ok": bool(sha(VERIFIER) == PINNED["verifier"] and sha(WHEEL) == PINNED["wheel"] and len(r1010) == 8 and r1010 == r1010_now and any(k.endswith("round10_9_registration.py") for k in r1010))})

    # 4. what the gate report records about its inputs
    g = json.loads((REPO / GATE).read_text(encoding="utf-8"))
    tables = {"stage3a_cell9": N13 / "n13_stage3a_replay_cell9_rows.csv", "stage3b_cell9": N15 / "n15_stage3b_cell9_replay_rows.csv"}
    assert all(p.exists() for p in tables.values())
    by_digest = {sha(p): str(p.relative_to(REPO)).replace("\\", "/") for d in (N13, N15) for p in sorted(d.glob("*.csv"))}
    found = {k: by_digest.get(v) for k, v in g["gaal_replay_csv_sha256"].items()}
    out["gate_report"] = {"status": g["status"], "generated_utc": g["generated_utc"], "compute_units": g["compute_units"], "fresh_entropy_drawn": g["fresh_entropy_drawn"], "reserved_roots_touched": g["reserved_roots_touched"],
                          "replayed_namespace": g["replayed_namespace"], "patched_v2_builder_sha256": g["patched_v2_builder_sha256"], "unchanged_candidate_arm_sha256": g["unchanged_candidate_arm_sha256"],
                          "my_tables_it_names_by_digest": found, "cell9": {k: v for k, v in g["cell9_gate_decision30_31"].items() if not isinstance(v, (list, dict)) or k == "untrimmed_rows"},
                          "other_19_cells": g["other_19_cells_bit_identity"],
                          "rescore_all_stop_rules_met": {k: v.get("all_stop_rules_met") for k, v in g["hardened_scorer_rescore_decision33"].items()}}
    c9 = g["cell9_gate_decision30_31"]
    claims.append({"claim": "Weaver's gate report names the patched builder and the unchanged arm by the digests on disk, and the two cell 9 tables it compared with are my replay tables of Notes 013 and 015, byte for byte; "
                            "it records 3,072 of 3,072 observations matching them, no residual overlap, no fresh entropy, no reserved root and 0.00 CU",
                   "ok": bool(g["status"] == "ALL_POST_STAGE3B_HARDENING_GATES_PASSED" and g["patched_v2_builder_sha256"] == sha(REPO / BUILDER) and g["unchanged_candidate_arm_sha256"] == PINNED["arm"]
                              and len(found) == 2 and all(found.get(k) == str(p.relative_to(REPO)).replace("\\", "/") for k, p in tables.items())
                              and c9["observations_checked"] == 3072 and c9["exact_matches_to_gaal_replay_tables"] == 3072 and c9["mismatches"] == 0 and c9["residual_fit_overlap_rows"] == 0
                              and g["fresh_entropy_drawn"] is False and g["reserved_roots_touched"] is False and g["compute_units"] == 0.0 and g["replayed_namespace"] == [1069700, 10697005])})

    # 5. Weaver's checks on this machine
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
                    "errors": int(m_e.group(1)) if m_e else 0, "summary_line": tail, "failed_tests": [x.split(" ", 1)[1].split(" - ")[0].strip() for x in lines if x.startswith("FAILED ")],
                    "passed_tests": [clean(x.split(" ", 1)[1].strip())[:160] for x in lines if x.startswith("PASSED ")]}
    out["test_files"] = files
    p = printed or {}
    claims.append({"claim": "the child processes load the pinned binary from the environment, the parity script exits 0 on the backend rust with every check passed and no difference in a verdict, a reason or an estimate, "
                            "and the three test files of the work order pass (11 + 7 + 11 = 29)",
                   "ok": bool(probe.get("binary_sha256") == PINNED["binary"] and probe.get("binary_in_site_packages") and out["parity_script"]["exit_code"] == 0 and p.get("status") == "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED"
                              and p.get("resolved_backend") == "rust" and (p.get("exp1010_plus_cvq_3rows_nnull99") or {}).get("max_point_or_ci_abs_diff_um") == 0.0
                              and (p.get("exp1010_plus_cvq_3rows_nnull99") or {}).get("exact_verdict_and_reason_parity_3_of_3") is True
                              and [files[t]["passed"] for t in TESTS] == PASSED_EXPECTED and all(files[t]["failed"] == 0 and files[t]["errors"] == 0 for t in TESTS))})

    left = sorted(str(q.relative_to(REPO)).replace("\\", "/") for d in ("src", "tests", "scripts", "crates") for q in (REPO / d).rglob("*") if q.is_dir() and q.name in ("__pycache__", ".pytest_cache", "target"))
    out["cache_or_build_directories_left_in_the_repository"] = left
    claims.append({"claim": "no cache, bytecode or build directory is left under src/, tests/, scripts/ or crates/", "ok": not left})
    out["claims"] = claims
    out["all_claims_hold"] = bool(all(c["ok"] for c in claims))
    out["script_sha256"] = sha(Path(__file__).resolve())
    out["written_utc"] = utc()
    (HERE / "n17_sync_gate.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c in claims:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:260])
    print(json.dumps({"parity": {k: p.get(k) for k in ("status", "resolved_backend")}, "tests": {t: [f["passed"], f["failed"], f["errors"], f["seconds"]] for t, f in files.items()},
                      "differing_modules": differing, "tables_found": found}))
    return 0 if out["all_claims_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
