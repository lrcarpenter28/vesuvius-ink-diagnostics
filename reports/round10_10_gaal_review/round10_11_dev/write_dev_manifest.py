"""Writes `dev_manifest.json` for Gaal's Round 10.11 DEVELOPMENT directory (`0.00 CU`; nothing here is validation).

Records, for every file in this directory: SHA-256, size and role; and, checked at the moment of writing:

  * the first-round snapshot one directory up is byte-identical to the digests in its own `audit_manifest.json`;
  * every design-freeze file still matches the modules it froze, and every pre-registered output was written
    after its freeze;
  * no entropy tuple recorded in any row file - first round or dev - contains the reserved validation root,
    and the (root, namespace) pairs that were actually drawn are the registered ones;
  * the repository helper's coordinate-free check passes on both directories, and a stricter scan of every
    file of every type finds none of its tokens;
  * the repository is at the reviewed commit with a single tracked file changed (the Fellowship index).

Nothing outside this directory is written.
"""

from __future__ import annotations

import csv
import datetime as _dt
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()

from vesuvius_lab.round10_10_registration import assert_round10_10_dir_coordinate_free  # noqa: E402

EXPECTED_HEAD = "893d2b46fe5d8c77e6f446e578fc2d6d38ec8b01"
WEAVER_COMMIT_NAMED_IN_REPLY = "ddc3ec93bba0d102da328e6a979ef43504a1d42e"
PINNED_VERIFIER_SHA256 = "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9"
FIRST_ROUND_MANIFEST_SHA256 = "d7df719d805c3a72e0e274391874e45a914ac19d9c6a9a9016c7f46c777ff827"
PREFIX = "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B -W error::RuntimeWarning "
# The five tokens the repository helper forbids, assembled from fragments so that no file here contains one.
FORBIDDEN = ("s3" + "://", "vesuvius-challenge" + "-open-data", "vol_origin" + "_zyx", "global" + "_zyx", "valid" + "_origins")
ALLOWED_TRACKED_CHANGES = {"scratch/fellowship/FELLOWSHIP_INDEX.md"}
MANIFEST_NAME = "dev_manifest.json"

L = "standin" if bool(PROV.get("is_standin", True)) else "pinned"

RUNS: list[dict[str, Any]] = [
    {"id": "dev00_known_false_supports", "plan_step": 2, "script": "dev00_known_false_supports.py", "command": PREFIX + "dev00_known_false_supports.py",
     "outputs": [f"dev00_known_false_supports_{L}.json"], "root": 1069600, "namespace": 10696001, "new_random_draws": False,
     "kind": "replay of first-round worlds 4 and 20 (the three known false SUPPORTs); the repair was shaped here"},
    {"id": "dev01_anchor_replay_block_T", "plan_step": 2, "script": "dev01_anchor_replay.py", "command": PREFIX + "dev01_anchor_replay.py --block T --workers 6",
     "outputs": [f"dev01_replay_blockT_{L}_rows.csv", f"dev01_replay_blockT_{L}_summary.json"], "root": 1069600, "namespace": 10696004, "new_random_draws": False,
     "kind": "replay of first-round Block T (true shifts): cost check before the freeze"},
    {"id": "dev02_anchor_confirmation", "plan_step": 2, "script": "dev02_anchor_confirmation.py", "command": PREFIX + "dev02_anchor_confirmation.py --workers 6",
     "outputs": [f"dev02_anchor_confirmation_{L}_rows.csv", f"dev02_anchor_confirmation_{L}_summary.json"], "root": 1069600, "namespace": 10696101, "new_random_draws": True,
     "freeze": "dev02_design_freeze.json", "kind": "PRE-REGISTERED confirmation of the cross-validated anchor on fresh entropy"},
    {"id": "dev05_linear_bound", "plan_step": 2, "script": "dev05_linear_bound.py", "command": PREFIX + "dev05_linear_bound.py --workers 2",
     "outputs": [f"dev05_linear_bound_{L}_rows.csv", f"dev05_linear_bound_{L}_summary.json"], "root": 1069600, "namespace": 10696102, "new_random_draws": True,
     "kind": "linear-bound flag battery; endpoints written in the script before the namespace was drawn"},
    {"id": "dev03_lattice_estimator", "plan_step": 3, "script": "dev03_lattice_cross.py", "command": PREFIX + "dev03_lattice_cross.py --part estimator --workers 6",
     "outputs": [f"dev03_lattice_estimator_{L}_rows.csv", f"dev03_lattice_estimator_{L}_summary.json"], "root": 1069600, "namespace": 10696103, "new_random_draws": True,
     "kind": "noise estimate by lattice position and noise model (the evaluation stops at the estimate)"},
    {"id": "dev03_lattice_cross", "plan_step": 3, "script": "dev03_lattice_cross.py", "command": PREFIX + "dev03_lattice_cross.py --part cross --workers 6",
     "outputs": [f"dev03_lattice_cross_{L}_rows.csv", f"dev03_lattice_cross_{L}_summary.json"], "root": 1069600, "namespace": 10696103, "new_random_draws": True,
     "kind": "full pipeline: lattice position x geometry x noise model x material under FROZEN / N1N2 / NX; questions written in the script before the namespace was drawn"},
    {"id": "dev03b_package_confirmation", "plan_step": 3, "script": "dev03b_package_confirmation.py", "command": PREFIX + "dev03b_package_confirmation.py --worlds 16 --workers 8",
     "outputs": [f"dev03b_package_confirmation_{L}_rows.csv", f"dev03b_package_confirmation_{L}_summary.json"], "root": 1069600, "namespace": 10696108, "new_random_draws": True,
     "freeze": "dev03b_design_freeze.json", "kind": "PRE-REGISTERED confirmation that the repaired noise estimate is safe together with the cross-validated anchor (half-voxel position, both repaired estimates)"},
    {"id": "dev03c_replay_package_false_support", "plan_step": 3, "script": "dev03c_replay_package_false_support.py", "command": PREFIX + "dev03c_replay_package_false_support.py --workers 1",
     "outputs": [f"dev03c_replay_package_false_support_{L}.json"], "root": 1069600, "namespace": 10696108, "new_random_draws": False,
     "kind": "deterministic replay of the dev03b unit in which the repaired arm made a false decision, with the anchor records kept; asserts equality with the dev03b row file; diagnostic, not evidence of its own"},
    {"id": "dev04_context_controls", "plan_step": 4, "script": "dev04_context_controls.py", "command": PREFIX + "dev04_context_controls.py --workers 2",
     "outputs": [f"dev04_context_controls_{L}_rows.csv", f"dev04_context_controls_{L}_summary.json"], "root": 1069600, "namespace": 10696104, "new_random_draws": True,
     "freeze": "dev04_design_freeze.json", "kind": "PRE-REGISTERED context-verifier controls (candidate V3s)"},
    {"id": "dev04b_context_followup", "plan_step": 4, "script": "dev04b_context_followup.py", "command": PREFIX + "dev04b_context_followup.py --workers 2",
     "outputs": [f"dev04b_context_followup_{L}_rows.csv", f"dev04b_context_followup_{L}_summary.json"], "root": 1069600, "namespace": 10696106, "new_random_draws": True,
     "freeze": "dev04b_design_freeze.json", "kind": "PRE-REGISTERED follow-up (candidate V5; boundary-peak and decoy variants exploratory)"},
    {"id": "dev04c_context_confirmation", "plan_step": 4, "script": "dev04c_context_confirmation.py", "command": PREFIX + "dev04c_context_confirmation.py --workers 2",
     "outputs": [f"dev04c_context_confirmation_{L}_rows.csv", f"dev04c_context_confirmation_{L}_summary.json"], "root": 1069600, "namespace": 10696107, "new_random_draws": True,
     "freeze": "dev04c_design_freeze.json", "kind": "PRE-REGISTERED confirmation of the variant that survived the follow-up (primary V9)"},
    {"id": "dev06_eight_cell_rehearsal", "plan_step": 5, "script": "dev06_eight_cell_rehearsal.py", "command": PREFIX + "dev06_eight_cell_rehearsal.py --parents 24 --workers 2",
     "outputs": [f"dev06_eight_cell_rehearsal_simplified_{L}_rows.csv", f"dev06_eight_cell_rehearsal_simplified_{L}_summary.json"], "root": 1069700, "namespace": 10697001, "new_random_draws": True,
     "kind": "SIMPLIFIED dev rehearsal of the committed 24 x 8 schedule (not the committed scene builder)"},
    {"id": "dev06b_replay_unrelated_anchor", "plan_step": 5, "script": "dev06b_replay_unrelated_anchor.py", "command": PREFIX + "dev06b_replay_unrelated_anchor.py --workers 6",
     "outputs": [f"dev06b_replay_unrelated_anchor_{L}.json"], "root": 1069700, "namespace": 10697001, "new_random_draws": False,
     "kind": "deterministic replay of rehearsal cell 1 (unrelated sheets) for the parents with a cross-validated pass or a decision, with the anchor records kept; asserts equality with the dev06 row file; diagnostic, not evidence of its own"},
    {"id": "dev07_revised_validation_design", "plan_step": 5, "script": "dev07_revised_validation_design.py", "command": PREFIX + "dev07_revised_validation_design.py",
     "outputs": ["dev07_revised_validation_design_paper_only.json"], "root": None, "namespace": None, "new_random_draws": False,
     "kind": "paper-only revised design; instantiates no SeedSequence"},
    {"id": "dev08_headline_numbers", "plan_step": None, "script": "dev08_headline_numbers.py", "command": PREFIX + "dev08_headline_numbers.py",
     "outputs": ["dev08_headline_numbers.json"], "root": None, "namespace": None, "new_random_draws": False,
     "kind": "recomputes every number quoted in the note from the row files and summaries; evaluates nothing and draws nothing"},
    {"id": "dev09_envelope_assert_reproducer", "plan_step": None, "script": "dev09_envelope_assert_reproducer.py", "command": PREFIX + "dev09_envelope_assert_reproducer.py",
     "outputs": ["dev09_envelope_assert_reproducer.json"], "root": 1069600, "namespace": 10696105, "new_random_draws": True,
     "kind": "property test of the committed interval-envelope function on synthetic 6 x 6 matrices (no scene is built); self-test namespace, source ids 900+"},
    {"id": "selftests", "plan_step": None, "script": "(each runner with --selftest)", "command": "see `selftest_commands`",
     "outputs": [f"dev03_selftest_estimator_{L}_rows.csv", f"dev03_selftest_estimator_{L}_summary.json", f"dev03_selftest_cross_{L}_rows.csv", f"dev03_selftest_cross_{L}_summary.json",
                 f"dev04_selftest_context_controls_{L}_summary.json", f"dev04b_selftest_context_followup_{L}_rows.csv", f"dev04b_selftest_context_followup_{L}_summary.json",
                 f"dev04c_selftest_context_confirmation_{L}_rows.csv", f"dev04c_selftest_context_confirmation_{L}_summary.json",
                 f"dev05_selftest_linear_bound_{L}_rows.csv", f"dev05_selftest_linear_bound_{L}_summary.json", f"dev06_selftest_eight_cell_rehearsal_{L}_rows.csv"],
     "root": 1069600, "namespace": 10696105, "new_random_draws": True, "kind": "code-path checks on the self-test namespace; not evidence"},
]
SELFTEST_COMMANDS = [
    PREFIX + "dev03_lattice_cross.py --part estimator --selftest --worlds 2 --families F4_bandpass_warped",
    PREFIX + "dev03_lattice_cross.py --part cross --selftest --worlds 1 --families F4_bandpass_warped",
    PREFIX + "dev04_context_controls.py --selftest --parents 1",
    PREFIX + "dev04b_context_followup.py --selftest --parents 1 --workers 2",
    PREFIX + "dev04c_context_confirmation.py --selftest --parents 1 --workers 2",
    PREFIX + "dev05_linear_bound.py --selftest --worlds 1 --families F4_bandpass_warped --workers 1",
    PREFIX + "dev06_eight_cell_rehearsal.py --selftest --parents 2 --workers 1",
]
NAMESPACE_REGISTER = {
    "1069600|10696101": "dev02 anchor confirmation (source id = world; cell id = family index + 10 x stratum index)",
    "1069600|10696102": "dev05 linear-bound battery",
    "1069600|10696103": "dev03 lattice estimator and lattice cross (the two parts share the worlds)",
    "1069600|10696104": "dev04 context controls",
    "1069600|10696105": "self-tests of every runner (dev03 worlds 0-1; dev02 patchy-envelope floor, worlds 0-4; dev04 parents 0-1; dev04b source ids 700 + parent; dev04c source ids 800 + parent; dev05 world 0; dev06 source ids 500 + parent)",
    "1069600|10696106": "dev04b context follow-up (constant defined in that script)",
    "1069600|10696107": "dev04c context confirmation (constant defined in that script)",
    "1069600|10696108": "dev03b package confirmation (constant defined in that script; source id = world, cell id = family index); replayed read-only by dev03c",
    "1069700|10697001": "dev06 simplified eight-cell rehearsal (source id = parent; cell id = pitch index); cell 1 replayed read-only by dev06b",
    "1069600|10696001": "first-round entropy replayed read-only by dev00 (worlds 4 and 20)",
    "1069600|10696004": "first-round entropy replayed read-only by dev01 (Block T)",
}
ROLES = {
    "gaal11_common.py": "shared dev harness: dev-root RNG spawner that refuses the reserved root in any position and any root outside the two green-lit dev roots",
    "gaal11_shadow_repairs.py": "step 2 prototype: cross-validated (leave-one-quadrant-out) physical anchor and linear-bound flag, as an in-process shadow of `exp1010`",
    "gaal11_flat_lib.py": "flat-world builders and row scoring shared by dev00 / dev01 / dev02 (first-round Block R / T recipes; `plain` and `patchy` strata)",
    "gaal11_noise_repair.py": "step 3 prototype: lattice-position-invariant noise estimate (minimal `N1N2` and consistent `NX`), in-process wrappers only",
    "gaal11_lattice_lib.py": "curved-builder scenes with a controlled lattice position and noise model (shared by dev03)",
    "gaal11_context_shadow.py": "step 4 prototype v1: committed tile matcher replayed line for line plus search-aware null, zero-displacement guard, strain prior and near checkpoints",
    "gaal11_context_shadow2.py": "step 4 follow-up: boundary-peak abstention and decoy rank gate on top of the frozen v1 module",
    "dev02_design_freeze.json": "design freeze written before namespace 10696101 was drawn",
    "dev04_design_freeze.json": "design freeze written before namespace 10696104 was drawn",
    "dev04b_design_freeze.json": "design freeze written before namespace 10696106 was drawn",
    "dev04c_design_freeze.json": "design freeze written before namespace 10696107 was drawn",
    "dev03b_design_freeze.json": "design freeze written before namespace 10696108 was drawn",
    "write_dev_manifest.py": "this manifest writer",
    "rerun_with_pinned_verifier.py": "plan step 1 as one command for when the pinned verifier file is in the checkout; refuses to run without it (dry-run and copy step exercised, the batteries themselves never run with the real verifier)",
    "GAAL_ROUND10_11_DEV_RESULTS.md": "the full written return that Fellowship Note 006 summarises",
}


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(G.REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout.rstrip()


def _utc(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entropy_scan(directory: Path) -> dict[str, Any]:
    """Every `entropy_tuple` cell of every CSV in `directory`: reserved root absent; (root, namespace) pairs listed."""
    out: dict[str, Any] = {}
    csv.field_size_limit(2**31 - 1)
    for p in sorted(directory.glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            cols = [c for c in (rd.fieldnames or []) if "entropy" in c]
            if not cols:
                out[p.name] = {"entropy_columns": [], "note": "no entropy column in this file"}
                continue
            pairs: dict[str, int] = {}
            n_cells = 0
            for row in rd:
                for c in cols:
                    cell = (row.get(c) or "").strip()
                    if not cell:
                        continue
                    n_cells += 1
                    vals = [int(x) for x in re.findall(r"\d+", cell)]  # tuples are written as `a-b-c-d` or `a|b|c|d`
                    assert len(vals) >= 2, f"unparseable entropy tuple in {p.name}: {cell}"
                    assert int(C.RESERVED_VALIDATION_ROOT) not in vals, f"reserved root found in {p.name}: {cell}"
                    key = f"{vals[0]}|{vals[1]}"
                    pairs[key] = pairs.get(key, 0) + 1
            out[p.name] = {"entropy_columns": cols, "cells_parsed": n_cells, "root_namespace_pairs": pairs}
    return out


def _freeze_check(here: Path, run: dict[str, Any]) -> dict[str, Any]:
    fz = json.loads((here / run["freeze"]).read_text(encoding="utf-8"))
    cur = {n: G.sha256_file(here / n) for n in fz["sha256"]}
    outs = {o: (_utc((here / o).stat().st_mtime) if (here / o).exists() else None) for o in run["outputs"]}
    after = [t is not None and t >= fz["utc"] for t in outs.values()]
    return {
        "freeze_file": run["freeze"], "freeze_utc": fz["utc"],
        "frozen_modules_unchanged_since_freeze": {n: bool(cur[n] == fz["sha256"][n]) for n in cur},
        "all_frozen_modules_unchanged": bool(all(cur[n] == fz["sha256"][n] for n in cur)),
        "output_mtime_utc": outs, "every_output_written_after_the_freeze": bool(all(after)) if after else None,
        "limits_of_this_check": "file times and digests on one machine, recorded by the author; it shows consistency, it is not an independent time-stamp",
    }


def _scan_tokens(paths: list[Path], skip: set[str]) -> dict[str, list[int]]:
    hits: dict[str, list[int]] = {}
    for p in paths:
        if p.is_file() and p.name not in skip:
            txt = p.read_text(encoding="utf-8", errors="replace")
            h = [i for i, t in enumerate(FORBIDDEN) if t in txt]
            if h:
                hits[p.name] = h
    return hits


def main() -> None:
    here = C.DEV_DIR
    first = C.FROZEN_DIR
    fellowship = G.REPO_ROOT / "scratch" / "fellowship"
    assert_round10_10_dir_coordinate_free(here)
    assert_round10_10_dir_coordinate_free(first)
    helper_src = inspect.getsource(assert_round10_10_dir_coordinate_free)
    assert all(repr(t)[1:-1] in helper_src for t in FORBIDDEN), "token list out of step with the repository helper"
    hits = _scan_tokens(sorted(here.iterdir()), {MANIFEST_NAME})
    assert not hits, f"forbidden token(s) present in the dev directory: {hits}"
    gaal_notes = sorted(list(fellowship.glob("005_*gaal*.md")) + list(fellowship.glob("006_*gaal*.md")))
    note_hits = _scan_tokens(gaal_notes, set())
    assert not note_hits, f"forbidden token(s) in a Fellowship note of this review: {note_hits}"
    index_path = fellowship / "FELLOWSHIP_INDEX.md"
    index_hits = _scan_tokens([index_path], set())
    assert not index_hits, f"forbidden token(s) in the Fellowship index: {index_hits}"
    for p_note in gaal_notes + [here / "GAAL_ROUND10_11_DEV_RESULTS.md"]:
        assert "PENDING_" not in p_note.read_text(encoding="utf-8"), f"unfilled placeholder in {p_note.name}"

    # first-round snapshot: byte-identical to its own manifest
    fr_manifest_path = first / "audit_manifest.json"
    fr_manifest = json.loads(fr_manifest_path.read_text(encoding="utf-8"))
    fr_mismatch = [n for n, rec in fr_manifest["files"].items() if (not (first / n).exists()) or G.sha256_file(first / n) != rec["sha256"]]
    fr_extra = sorted(p.name for p in first.iterdir() if p.is_file() and p.name not in fr_manifest["files"] and p.name != "audit_manifest.json")
    fr_manifest_sha = G.sha256_file(fr_manifest_path)
    assert not fr_mismatch, f"first-round snapshot changed: {fr_mismatch}"
    assert fr_manifest_sha == FIRST_ROUND_MANIFEST_SHA256, "first-round audit manifest changed"

    head = _git("rev-parse", "HEAD")
    tracked_changed = sorted(ln[3:].strip() for ln in _git("status", "--porcelain", "--untracked-files=no").splitlines() if ln.strip())
    assert set(tracked_changed) <= ALLOWED_TRACKED_CHANGES, f"unexpected tracked change(s): {tracked_changed}"
    untracked = [ln[3:] for ln in _git("status", "--porcelain", "--untracked-files=all").splitlines() if ln.startswith("??")]
    idx_numstat = _git("diff", "--numstat", "--", "scratch/fellowship/FELLOWSHIP_INDEX.md").split()
    weaver_commit_present = subprocess.run(["git", "-C", str(G.REPO_ROOT), "cat-file", "-e", WEAVER_COMMIT_NAMED_IN_REPLY + "^{commit}"], capture_output=True).returncode == 0
    remote_main = None
    try:
        ls = subprocess.run(["git", "-C", str(G.REPO_ROOT), "ls-remote", "origin", "refs/heads/main"], capture_output=True, text=True, timeout=60)
        remote_main = ls.stdout.split()[0] if ls.returncode == 0 and ls.stdout.split() else None
    except Exception:  # noqa: BLE001  (offline is not an error for a manifest)
        remote_main = None
    verifier = G.REPO_ROOT / "scratch" / "coscientist_round10_3_local_registration_launch" / "Round_10_3_Local_Registration_Co_Scientist" / "Return" / "ct_alignment_verifier.py"

    entropy_dev = _entropy_scan(here)
    entropy_first = _entropy_scan(first)
    drawn = sorted({k for rec in entropy_dev.values() for k in rec.get("root_namespace_pairs", {})})
    unregistered = [k for k in drawn if k not in NAMESPACE_REGISTER]
    assert not unregistered, f"entropy drawn from an unregistered (root, namespace): {unregistered}"
    assert all(k.split("|")[0] in ("1069600", "1069700") for k in drawn), drawn

    files: dict[str, Any] = {}
    for p in sorted(here.iterdir()):
        if not p.is_file() or p.name == MANIFEST_NAME:
            continue
        role = ROLES.get(p.name)
        if role is None:
            owner = [r["id"] for r in RUNS if p.name == r["script"] or p.name in r["outputs"]]
            role = ("runner script" if p.suffix == ".py" else "run output") + (f" ({', '.join(owner)})" if owner else "")
        files[p.name] = {"sha256": G.sha256_file(p), "bytes": p.stat().st_size, "role": role}
    runs = []
    for r in RUNS:
        rec = dict(r)
        rec["outputs_present"] = {o: bool(o in files) for o in r["outputs"]}
        rec["complete"] = bool(all(rec["outputs_present"].values()))
        if "freeze" in r and (here / r["freeze"]).exists():
            rec["freeze_check"] = _freeze_check(here, r)
        js = [o for o in r["outputs"] if o.endswith("_summary.json") and o in files]
        if js and r["id"] != "selftests":
            s = json.loads((here / js[0]).read_text(encoding="utf-8"))
            rec["elapsed_s"] = s.get("elapsed_s")
            rec["units_failed_to_run"] = s.get("units_failed_to_run")
        runs.append(rec)
    missing = sorted(o for r in runs for o, ok in r["outputs_present"].items() if not ok)

    manifest = {
        "schema_version": "gaal_round10_11_dev_manifest_v1",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": "Gaal (independent reviewer, Fellowship Note 006)",
        "scope": "DEVELOPMENT_ONLY: the five-step `0.00 CU` plan green-lit in Weaver's reply to the first-round review; no validation screen was executed and no frozen file was changed",
        "cloud_cu_spent": 0.0,
        "gpu_used": False,
        "fresh_validation_sources_spent": 0,
        "validation_screen_executed": False,
        "reserved_validation_root_1070000_unused": True,
        "reserved_root_enforcement": {
            "spawner": "gaal11_common.spawn_dev_rngs raises if 1070000 appears in any position of an entropy tuple, and for any root other than 1069600 / 1069700",
            "row_file_scan": "every entropy tuple recorded in every row file of this directory and of the first-round directory was parsed when this manifest was written; none contains 1070000",
            "context_null_streams": "gaal11_context_shadow.py also replays the committed verifier's own tile-null stream, whose first two entropy slots are the committed Round 10.10 dev constants, so that committed tile records are reproduced exactly; its own null uses the audit root. Neither stream starts from the reserved root.",
        },
        "seed_policy": {
            "dev_roots": {"1069600": "audit root (fresh batteries)", "1069700": "dev rehearsal root"},
            "root_namespace_register": NAMESPACE_REGISTER,
            "root_namespace_pairs_found_in_dev_row_files": drawn,
            "first_round_namespaces": "10696001 - 10696011 (see the first-round manifest); reused here only for the two labelled replays",
        },
        "repository": {
            "head": head,
            "head_matches_first_round_reviewed_commit": head == EXPECTED_HEAD,
            "weaver_commit_named_in_reply": WEAVER_COMMIT_NAMED_IN_REPLY,
            "weaver_commit_present_in_this_checkout": bool(weaver_commit_present),
            "remote_main_when_this_manifest_was_written": remote_main,
            "pinned_verifier_file_present": bool(verifier.exists()),
            "pinned_verifier_sha256_expected": PINNED_VERIFIER_SHA256,
            "pinned_verifier_sha256_found": G.sha256_file(verifier) if verifier.exists() else None,
            "tracked_files_modified": tracked_changed,
            "index_diff_added_removed_lines": idx_numstat[:2],
            "untracked_paths_created_by_this_review": sorted(u for u in untracked if u.startswith(("reports/round10_10_gaal_review/", "scratch/fellowship/005_2026-12-23_gaal", "scratch/fellowship/006_"))),
            "untracked_paths_not_created_by_this_review": sorted(u for u in untracked if not u.startswith(("reports/round10_10_gaal_review/", "scratch/fellowship/005_2026-12-23_gaal", "scratch/fellowship/006_"))),
            "commits_or_pushes_made": False,
        },
        "first_round_snapshot": {
            "path": "reports/round10_10_gaal_review/",
            "audit_manifest_sha256": fr_manifest_sha,
            "audit_manifest_sha256_matches_the_digest_quoted_in_the_first_round_note": True,
            "files_checked_against_that_manifest": len(fr_manifest["files"]),
            "files_changed_since": fr_mismatch,
            "files_added_since": fr_extra,
        },
        "runtime": RT,
        "world_primitives": PROV,
        "standin_scope_note": (
            "Weaver's reply says the pinned Co-Scientist verifier is committed at " + WEAVER_COMMIT_NAMED_IN_REPLY[:12] + "; that commit was not on the remote and the file was not in "
            "this checkout when these runs were made, so every textured world here uses the labelled stand-in primitives of the first round "
            "(file names carry `_standin`). Every runner switches to the untouched verifier automatically when the file is present with the pinned digest and then writes `_pinned` files next to these."
        ),
        "in_process_wrappers_disclosed": {
            "gaal11_shadow_repairs": "wraps `_evaluate_m3_profile_inner_on_demixed` and `check_physical_anchor_total_map_consistency` to capture their arguments; both wrappers return the committed results unchanged; the shadow verdict is computed afterwards",
            "gaal11_noise_repair": "wraps `_estimate_defensible_3d_nuisances_v108`, the ray filter and the sampler for the `N1N2` and `NX` modes; `FROZEN` mode returns the committed results unchanged",
            "gaal11_context_shadow": "does not wrap anything: it re-implements the committed tile matcher and asserts equality with the committed record on every tile and every pair",
            "repository_files_modified": False,
        },
        "coordinate_free_check": {
            "repository_helper": "assert_round10_10_dir_coordinate_free passed on this directory and on the first-round directory, before and after this manifest was written",
            "token_list": "the five tokens in that helper's source (not repeated here)",
            "stricter_all_file_types_scan_of_this_directory": "passed",
            "fellowship_notes_of_this_review_scanned": {p.name: "clean" for p in gaal_notes},
            "fellowship_notes_of_this_review_sha256": {p.name: G.sha256_file(p) for p in gaal_notes},
            "fellowship_index_scanned_when_this_manifest_was_written": "clean (the index is updated with this manifest's digest afterwards and scanned again by hand)",
        },
        "entropy_scan": {"dev_directory": entropy_dev, "first_round_directory_pairs": sorted({k for rec in entropy_first.values() for k in rec.get("root_namespace_pairs", {})})},
        "runs": runs,
        "selftest_commands": SELFTEST_COMMANDS,
        "expected_outputs_missing": missing,
        "files": files,
    }
    sha = G.write_json(here / MANIFEST_NAME, manifest)
    assert_round10_10_dir_coordinate_free(here)
    assert_round10_10_dir_coordinate_free(first)
    print(json.dumps({k: manifest[k] for k in ("generated_utc", "repository", "first_round_snapshot", "expected_outputs_missing")}, indent=1))
    for r in runs:
        fc = r.get("freeze_check")
        print(r["id"], "| complete", r["complete"], "| freeze ok", None if fc is None else (fc["all_frozen_modules_unchanged"], fc["every_output_written_after_the_freeze"]))
    print("pairs drawn", drawn)
    print(len(files), "files recorded |", MANIFEST_NAME, "sha256", sha)


if __name__ == "__main__":
    sys.exit(main())
