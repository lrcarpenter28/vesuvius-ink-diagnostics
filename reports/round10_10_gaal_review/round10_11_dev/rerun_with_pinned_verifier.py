"""Plan step 1, as one command: rerun the fresh-world batteries with the PINNED Co-Scientist verifier (`0.00 CU`).

WHY THIS EXISTS
Every textured world of this review was built with labelled stand-in primitives, because the verifier file was
not in the checkout.  Weaver's reply says it is committed at `ddc3ec93bba0`; that commit was not on the remote
when the dev runs were made.  This script is what to run once the file is in the working tree.  It refuses to
run anything unless the file is present with the pinned digest.

WHAT IT DOES
  1. checks `ct_alignment_verifier.py` against `7d708765...d8f9` (the digest of the committed manifests);
  2. copies the first-round probe scripts into `reports/round10_10_gaal_review/pinned_rerun/` - a NEW
     directory, so that the first-round outputs (whose digests are quoted in the first-round note) are not
     overwritten.  One line of the copied harness changes (`HERE.parents[1]` -> `HERE.parents[2]`, the copy
     sits one level deeper); nothing else;
  3. runs the first-round batteries that depend on the world primitives there, with the commands recorded in
     the first-round manifest;
  4. runs the Round 10.11 dev runners in this directory; they label their own outputs `_pinned`, next to the
     `_standin` files.

WHAT IT DOES NOT DO
  * the stand-in parity probe, the dissection of first-round worlds 4 and 20 and the two replays (`dev00`,
    `dev01`): those are about specific stand-in worlds;
  * anything on the reserved validation root: the namespaces are the dev namespaces of the stand-in runs.  Same
    entropy with a different texture generator gives different worlds, so these are new experiments, not
    replays; the pre-registered modules must not change in between (`write_dev_manifest.py` checks them
    against the freeze files).

STATUS: `--dry-run` and `--prepare-only` were exercised in this checkout.  Steps 3 and 4 have never run with the
real verifier (it was not available); the first failing step stops the sequence and is reported.

    python -B -W error::RuntimeWarning rerun_with_pinned_verifier.py --dry-run
    python -B -W error::RuntimeWarning rerun_with_pinned_verifier.py --workers 6
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import gaal11_common as C

G = C.G
PINNED_DIR = C.FROZEN_DIR / "pinned_rerun"
SKIP_COPY = {"write_audit_manifest.py"}
PATCH_OLD = "REPO_ROOT = HERE.parents[1]"
PATCH_NEW = "REPO_ROOT = HERE.parents[2]  # this copy sits one directory deeper than the first-round snapshot"


def first_round_steps(w: str) -> list[tuple[str, list[str]]]:
    return [
        ("probe01_block_S", ["probe01_flat_battery.py", "--block", "S", "--worlds", "6", "--arms", "exp1010", "m2veto", "--workers", w]),
        ("probe01_block_T", ["probe01_flat_battery.py", "--block", "T", "--worlds", "8", "--arms", "exp1010", "--workers", w]),
        ("probe01_block_R", ["probe01_flat_battery.py", "--block", "R", "--worlds", "8", "--arms", "exp1010", "--workers", w]),
        ("probe06_amplification", ["probe06_static_common_amplification.py", "--world-start", "8", "--world-stop", "24", "--workers", w]),
        ("pooled_fresh_world_tabulation", ["gaal_pooled_fresh_world_tabulation.py"]),
        ("probe03_block_M", ["probe03_mixture_battery.py", "--worlds", "6", "--workers", w]),
        ("probe05_affine_proposals", ["probe05_affine_proposals.py", "--worlds", "8", "--workers", w]),
        ("probe02_context_verifier_F3", ["probe02_context_verifier.py", "--parents", "16", "--family", "F3_voronoi_cellular", "--out", "probe02_context_verifier_F3.json"]),
        ("probe02_context_verifier_F4", ["probe02_context_verifier.py", "--parents", "16", "--family", "F4_bandpass_warped", "--out", "probe02_context_verifier_F4.json"]),
        ("probe04_lattice_phase", ["probe04_station1_lattice_phase.py", "--worlds", "4"]),
        ("probe08_pinch_fold_vs_lattice_phase", ["probe08_pinch_fold_vs_lattice_phase.py", "--worlds", "8", "--workers", w]),
    ]


def dev_steps(w: str) -> list[tuple[str, list[str]]]:
    return [
        ("dev02_anchor_confirmation", ["dev02_anchor_confirmation.py", "--workers", w]),
        ("dev05_linear_bound", ["dev05_linear_bound.py", "--workers", w]),
        ("dev03_lattice_estimator", ["dev03_lattice_cross.py", "--part", "estimator", "--workers", w]),
        ("dev03_lattice_cross", ["dev03_lattice_cross.py", "--part", "cross", "--workers", w]),
        ("dev03b_package_confirmation", ["dev03b_package_confirmation.py", "--worlds", "16", "--workers", w]),
        ("dev04_context_controls", ["dev04_context_controls.py", "--workers", w]),
        ("dev04b_context_followup", ["dev04b_context_followup.py", "--workers", w]),
        ("dev04c_context_confirmation", ["dev04c_context_confirmation.py", "--workers", w]),
        ("dev06_eight_cell_rehearsal", ["dev06_eight_cell_rehearsal.py", "--parents", "24", "--workers", w]),
        # the two diagnostic replays come last: they pick their units from the row files just written, and a failure here cannot block a battery
        ("dev03c_replay_package_false_support", ["dev03c_replay_package_false_support.py", "--workers", w]),
        ("dev06b_replay_unrelated_anchor", ["dev06b_replay_unrelated_anchor.py", "--workers", w]),
    ]


def verifier_state() -> dict[str, Any]:
    from vesuvius_lab import round10_5_registration as r5

    vpath = Path(r5.COSCI_10_3_RETURN_DIR).resolve() / "ct_alignment_verifier.py"
    if not vpath.exists():
        return {"present": False, "sha256": None, "pinned": False}
    got = G.sha256_file(vpath)
    return {"present": True, "sha256": got, "pinned": bool(got == G.VERIFIER_PINNED_SHA256)}


def prepare_copy() -> list[str]:
    PINNED_DIR.mkdir(exist_ok=True)
    copied = []
    for p in sorted(C.FROZEN_DIR.glob("*.py")):
        if p.name in SKIP_COPY:
            continue
        txt = p.read_text(encoding="utf-8")
        if p.name == "gaal_probe_common.py":
            assert txt.count(PATCH_OLD) == 1, "harness layout changed; refusing to guess"
            txt = txt.replace(PATCH_OLD, PATCH_NEW)
        (PINNED_DIR / p.name).write_bytes(txt.encode("utf-8"))
        copied.append(p.name)
    return copied


def run_step(cwd: Path, sid: str, argv: list[str], log_dir: Path) -> dict[str, Any]:
    cmd = [sys.executable, "-B", "-W", "error::RuntimeWarning", *argv]
    t0 = time.time()
    with open(log_dir / f"{sid}.log", "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ)).returncode
    return {"id": sid, "cwd": cwd.name, "argv": argv, "exit_code": int(rc), "elapsed_s": round(time.time() - t0, 1)}


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="list the steps and the verifier state; write nothing")
    ap.add_argument("--prepare-only", action="store_true", help="make the script copies and stop (does not need the verifier)")
    ap.add_argument("--only", nargs="*", default=None, help="step ids to run (default: all)")
    a = ap.parse_args()
    w = str(a.workers)
    vs = verifier_state()
    plan = [("first_round", s) for s in first_round_steps(w)] + [("dev", s) for s in dev_steps(w)]
    if a.only:
        plan = [x for x in plan if x[1][0] in set(a.only)]
    print("verifier:", vs)
    for where, (sid, argv) in plan:
        print(f"  [{where:11s}] {sid:36s} {' '.join(argv)}")
    if a.dry_run:
        print("dry run: nothing written, nothing executed")
        return 0
    if a.prepare_only:
        copied = prepare_copy()
        print(f"prepared {PINNED_DIR.name}/ with {len(copied)} script copies; nothing executed")
        return 0
    if not vs["pinned"]:
        print("REFUSING TO RUN: the pinned verifier file is " + ("absent" if not vs["present"] else "present with a different digest"))
        return 3
    copied = prepare_copy()
    results: list[dict[str, Any]] = []
    status = "COMPLETE"
    for where, (sid, argv) in plan:
        cwd = PINNED_DIR if where == "first_round" else C.DEV_DIR
        rec = run_step(cwd, sid, argv, PINNED_DIR)
        results.append(rec)
        print(rec, flush=True)
        if rec["exit_code"] != 0:
            status = f"STOPPED_AT_{sid}"
            break
    G.write_json(PINNED_DIR / "pinned_rerun_log.json", {
        "script": "rerun_with_pinned_verifier", "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "runtime": rt,
        "verifier": vs, "status": status, "script_copies": copied, "harness_line_changed_in_the_copy": {"from": PATCH_OLD, "to": PATCH_NEW},
        "steps": results, "reserved_root_1070000_spent": False,
    })
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())
