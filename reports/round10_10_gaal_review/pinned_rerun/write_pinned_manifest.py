"""Writes `pinned_manifest.json` for the pinned-verifier rerun (plan step 1; `0.00 CU`; nothing here is validation).

Records SHA-256, size and role of every file the pinned rerun produced (this directory, recursively, and the
`*_pinned*` files the dev runners wrote next to their stand-in outputs), and checks, at the moment of writing:

  * the verifier file is present and hashes to the pinned digest;
  * every file listed in the two frozen manifests (first round, dev) is byte-identical to its recorded digest,
    and the two manifests and Fellowship Note 006 still have the digests Weaver and Landon verified;
  * the first-round scripts copied into this directory equal the frozen originals, except the one harness line
    that the frozen rerun script patches (the repository root is one level further up from here);
  * no entropy tuple recorded in any row file of the rerun contains either reserved validation root, and the
    (root, namespace) pairs drawn are the ones the stand-in runs used (same designs, different texture generator),
    plus five new namespaces, 10696109 to 10696113, for the fresh-world batteries `dev10`, `dev11`, `dev13`,
    `dev14` and `dev15`, each with its design frozen before the namespace was drawn;
  * no script of this directory names either reserved root as a seed (the token appears only in guards);
  * the repository helper's coordinate-free check passes on every directory touched, and a stricter scan of
    every text file finds none of its tokens;
  * the ledger of the resumable driver: every step, its exit code and its wall time.

Nothing outside this directory is written.

    python -B -W error::RuntimeWarning write_pinned_manifest.py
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

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
FIRST_DIR = HERE.parent
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G
RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()

from vesuvius_lab.round10_10_registration import assert_round10_10_dir_coordinate_free  # noqa: E402

PINNED_VERIFIER_SHA256 = "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9"
FIRST_ROUND_MANIFEST_SHA256 = "d7df719d805c3a72e0e274391874e45a914ac19d9c6a9a9016c7f46c777ff827"
DEV_MANIFEST_SHA256 = "f90a781bac9591912e4748304f3b0f994881441685d16989efbfb6792c60ba47"
NOTE_006_SHA256 = "619976cbfe111881c44a46ac29988c3cabf49a995e57afbff5e943a25c0c8ec6"
WEAVER_NOTE_005_SHA256 = "91118d2c029bee1bee1df7bf2887bb2a23b4f4dc547e1e039250f99a09e22315"
WEAVER_COMMIT = "ddc3ec93bba0d102da328e6a979ef43504a1d42e"
REVIEW_COMMIT_PUSHED = "7322464d28df4ecdaeb87f4c90276557429e7b7f"
RESERVED_ROOTS = (int(C.RESERVED_VALIDATION_ROOT), 1070000 + 10000)  # the second one was reserved in Weaver's reply to Note 006
# The five tokens the repository helper forbids, assembled from fragments so that no file here contains one.
FORBIDDEN = ("s3" + "://", "vesuvius-challenge" + "-open-data", "vol_origin" + "_zyx", "global" + "_zyx", "valid" + "_origins")
MANIFEST_NAME = "pinned_manifest.json"
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".log", ".out"}
# 10696109, 10696110 and 10696111 are the three namespaces drawn for the first time during the pinned rerun: the
# fresh-world confirmations `dev10` (oblique common structure), `dev11` (unrelated sheets) and `dev13` (a real shift
# beside a static common field), each with its design frozen first.
ALLOWED_PAIRS = {f"1069600|{ns}" for ns in list(range(10696001, 10696012)) + list(range(10696101, 10696114))} | {"1069700|10697001"}

ROLES = {
    "run_pinned_steps.py": "resumable driver: runs the frozen `rerun_with_pinned_verifier.py` one step at a time and keeps a ledger, so that an interruption costs at most the step in flight",
    "pinned_steps_ledger.jsonl": "one line per finished step: argv, exit code, wall time, verifier digest",
    "pinned_steps_summary.json": "written by the driver when the last step ends",
    "pinned_steps_driver_stdout.log": "console output of the driver",
    "pinned_reproduce_committed_table.py": "re-executes the two committed worker functions on the committed development worlds with the real verifier and compares all 28 columns with the committed table",
    "pinned_reproduce_committed_table.json": "result of that comparison",
    "pinned_reproduce_committed_table_stdout.log": "console output of the reproduction",
    "pinned_headline_numbers.py": "applies the frozen `dev08_headline_numbers` functions, unchanged, to the `_pinned` row files",
    "pinned_headline_numbers.json": "the headline numbers of the dev batteries on the real verifier",
    "pinned_scorecard.py": "scores every pre-registered bar, as written, on the stand-in and on the pinned worlds",
    "pinned_scorecard.json": "the scorecard quoted in Fellowship Note 007",
    "pinned_vs_standin_flat.csv": "every scalar of the headline files and first-round summaries, stand-in beside pinned",
    "write_pinned_manifest.py": "this manifest writer",
    "pinned_blockS_replay_check.py": "joins the pinned sheared-field battery with its replay under the repaired arm and tabulates what the repair did on each false decision",
    "pinned_blockS_replay_check.json": "result of that join",
    "dev01_replay_blockS_pinned_stdout.log": "console output of the frozen replay script run on the pinned sheared-field worlds",
    "dev10_oblique_structure_confirmation.py": "fresh-world confirmation of the false decisions on a common structure inclined to the sheet normal (new namespace 10696109, design frozen first)",
    "dev10_design_freeze.json": "the design freeze of that confirmation, written before its namespace was drawn",
    "dev10_oblique_structure_pinned_rows.csv": "rows of the confirmation (32 units, both arms)",
    "dev10_oblique_structure_pinned_summary.json": "endpoints O1 to O5 of the confirmation",
    "dev10_oblique_structure_stdout.log": "console output of the confirmation",
    "dev10_selftest_oblique_structure_pinned_rows.csv": "one-world code-path self-test on the self-test namespace, run before the freeze; not evidence",
    "dev10_selftest_oblique_structure_pinned_summary.json": "summary of that self-test; its counts are copied into the freeze",
    "dev11_unrelated_sheets_confirmation.py": "fresh-world confirmation of the false decisions on unrelated sheets (new namespace 10696110, design frozen first)",
    "dev11_design_freeze.json": "the design freeze of that confirmation, written before its namespace was drawn",
    "dev11_unrelated_sheets_pinned_rows.csv": "rows of the confirmation (80 units, both arms)",
    "dev11_unrelated_sheets_pinned_summary.json": "endpoints U1 to U4 of the confirmation",
    "dev11_unrelated_sheets_stdout.log": "console output of the confirmation",
    "dev11_selftest_unrelated_sheets_pinned_rows.csv": "one-world code-path self-test on the self-test namespace, run before the freeze; not evidence",
    "dev11_selftest_unrelated_sheets_pinned_summary.json": "summary of that self-test; its counts are copied into the freeze",
    "dev01_replay_blockR_unit0F4_pinned_stdout.log": "console output of the frozen replay script run on the one pinned Block R unit with false decisions (world 0, band-pass family)",
    "dev01_replay_blockP6_unit21F3_pinned_stdout.log": "console output of the frozen replay script run on the one pinned amplification unit with a false decision (world 21, cellular family)",
    "dev12_station_span_counterfactual.py": "counterfactual diagnostic: four dev10 units replayed with 1, 2 and 3 extra outer stations (the configuration name is rebound in the process; no file is changed, no new entropy)",
    "dev12_station_span_counterfactual_rows.csv": "rows of the counterfactual (4 units x 3 settings)",
    "dev12_station_span_counterfactual_summary.json": "predictions P1 and P2 of the counterfactual and its tabulation",
    "dev12_station_span_counterfactual_stdout.log": "console output of the counterfactual",
    "dev12_smoke_station_span_counterfactual_rows.csv": "one-unit smoke run of the counterfactual, looked at before the full run (recorded in the script)",
    "dev12_smoke_station_span_counterfactual_summary.json": "summary of that smoke run",
    "dev13_mixture_confirmation.py": "fresh-world confirmation of the mixture results, a real shift beside a static common field (new namespace 10696111, design frozen first)",
    "dev13_design_freeze.json": "the design freeze of that confirmation, written before its namespace was drawn",
    "dev13_mixture_pinned_rows.csv": "rows of the confirmation (32 units, both arms)",
    "dev13_mixture_pinned_summary.json": "endpoints M1 to M4 of the confirmation",
    "dev13_mixture_stdout.log": "console output of the confirmation",
    "dev13_selftest_mixture_pinned_rows.csv": "one-world code-path self-test on the self-test namespace, run before the freeze; not evidence",
    "dev13_selftest_mixture_pinned_summary.json": "summary of that self-test; its counts are copied into the freeze",
    "dev13_selftest_stdout.log": "console output of that self-test",
    "dev14_other_families_probe.py": "first look at the two verifier test families that no Round 10.10 battery uses, F5 and F6 (new namespace 10696112, design frozen first)",
    "dev14_design_freeze.json": "the design freeze of that probe, written before its namespace was drawn",
    "dev14_other_families_pinned_rows.csv": "rows of the probe (32 units, both arms)",
    "dev14_other_families_pinned_summary.json": "endpoints N1 to N4 of the probe",
    "dev14_other_families_stdout.log": "console output of the probe",
    "dev14_selftest_other_families_pinned_rows.csv": "one-world code-path self-test on the self-test namespace, run before the freeze; not evidence",
    "dev14_selftest_other_families_pinned_summary.json": "summary of that self-test; its counts are copied into the freeze",
    "dev14_selftest_stdout.log": "console output of that self-test",
    "dev15_weak_texture_probe.py": "the faint verifier family at the contrast and noise of the verifier benchmark's weak-texture scenario (new namespace 10696113, design frozen first)",
    "dev15_design_freeze.json": "the design freeze of that probe, written before its namespace was drawn",
    "dev15_weak_texture_pinned_rows.csv": "rows of the probe (16 units, both arms)",
    "dev15_weak_texture_pinned_summary.json": "endpoints W1 to W6 of the probe",
    "dev15_weak_texture_stdout.log": "console output of the probe",
    "dev15_selftest_weak_texture_pinned_rows.csv": "one-world code-path self-test on the self-test namespace, run before the freeze; not evidence",
    "dev15_selftest_weak_texture_pinned_summary.json": "summary of that self-test; its counts are copied into the freeze",
    "dev15_selftest_stdout.log": "console output of that self-test (it notes the first attempt, which stopped before any evaluation)",
    "dev15_ray_filter_replay.py": "replays the sixteen dev15 tuples through the frozen evaluator to read which stage of the outward ray filter removed the landmarks; descriptive, written after the rows, no new entropy",
    "dev15_ray_filter_replay.json": "the loss counts of the three filter stages and the background variance the evaluator estimated",
    "pinned_interval_by_share_tabulation.py": "descriptive: the reported interval beside a static common field, split by the share of the static field, both arms, on the mixture replay and on dev13",
    "pinned_interval_by_share_tabulation.json": "that tabulation",
    "pinned_dev14_tabulation.py": "descriptive: the dev14 rows by family and material, including the rows on which the frozen evaluator raised (endpoint N5)",
    "pinned_dev14_tabulation.json": "that tabulation",
    "pinned_blockM_replay_unit.py": "replays one unit of the pinned mixture battery with the repaired arm alongside and checks that `exp1010` reproduces the rerun's rows (no new entropy)",
    "pinned_blockM_replay_pool.py": "pools the twelve unit replays of the pinned mixture battery",
    "pinned_blockM_replay_pool.json": "what the repaired arm kept and removed on the pinned mixture battery",
    "pinned_blockM_replay_all_units_stdout.log": "console output of the eleven unit replays run in one loop",
    "pinned_blockM_replay_unit_w3_F4_stdout.log": "console output of the first unit replay (the unit with the false decisions)",
    "pinned_dev10_dev11_tabulations.py": "descriptive tabulations of the dev10 and dev11 rows, written after the rows were seen",
    "pinned_dev10_dev11_tabulations.json": "those tabulations",
    "pinned_anchor_margin_tabulation.py": "descriptive: the in-sample anchor statistics of `exp1010` on correct and on false decisions, stand-in and pinned, and a grid of tighter thresholds",
    "pinned_anchor_margin_tabulation.json": "that tabulation",
    "pinned_displacement_gate_tabulation.py": "descriptive: what a minimum-displacement gate of 1.0 or 1.25 voxel pitches would remove, on every pinned battery with a fitted displacement",
    "pinned_displacement_gate_tabulation.json": "that tabulation",
    "pinned_mixture_displacement_bias_tabulation.py": "descriptive: fitted against true displacement, and the reported interval against the true residual, on the mixture rows by static common share",
    "pinned_mixture_displacement_bias_tabulation.json": "that tabulation",
    "pinned_interval_coverage_tabulation.py": "descriptive: coverage of the reported interval against the realised true residual (the committed readout), stand-in and pinned, by battery and by arm",
    "pinned_interval_coverage_tabulation.json": "that tabulation",
    "pinned_geometry_name_check.py": "passes each geometry name of the committed paper design to the committed geometry function, with no random draw, to see which the builder accepts",
    "pinned_geometry_name_check.json": "the result: cells 6 and 7 name a geometry the builder rejects",
    "pinned_timing_table.py": "wall time of every step of the pinned rerun beside the stand-in run of the same step, from the ledger and the stand-in summaries",
    "pinned_timing_table.json": "that table",
    "dev14_rib_angle_replay.py": "replays the texture and geometry streams of the sixteen ribbed tuples of dev14 to read off the rib angles; descriptive, written after the rows, no new entropy",
    "dev14_rib_angle_replay.json": "rib angles per ribbed unit beside the anchor passes of that unit; the check written before the angles were read is not met as written",
    "pinned_new_endpoints.py": "copies the endpoints of the batteries added during the rerun (dev10 to dev15) out of their own summaries, for the scorecard of the written return",
    "pinned_new_endpoints.json": "those endpoints",
    "pinned_provenance_table.py": "checks that each of the five design freezes was written before its run started and that every frozen file still matches it",
    "pinned_provenance_table.json": "that table",
    "pinned_extra_tabulations.py": "descriptive counts for the two rules proposed in the reply to Note 006 (zero parents with a false SUPPORT; a minimum-displacement gate)",
    "pinned_extra_tabulations.json": "those counts, stand-in beside pinned",
    "pinned_context_confirmation_tabulation.py": "descriptive: the context follow-up and confirmation from the row files, stand-in beside pinned (committed verifier by group and static share, parents with a false SUPPORT, the gate arithmetic on switched-centre targets, exact tests)",
    "pinned_context_confirmation_tabulation.json": "that tabulation",
    "pinned_rehearsal_tabulation.py": "descriptive: the simplified rehearsal and its unrelated-sheets replay from the row files, stand-in beside pinned (decisions and landmark-loss abstentions by pitch and estimate, the near-boundary and tilted cells, anchor passes on the unrelated cell by parent)",
    "pinned_rehearsal_tabulation.json": "that tabulation",
    "pinned_generator_timing.py": "wall time of one texture field per family and canvas from the pinned generator (re-draws a field dev04c already drew; no new entropy; nothing scored)",
    "pinned_generator_timing.json": "those times",
    "PINNED_RERUN_RESULTS.md": "the written return that Fellowship Note 007 summarises",
}


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(G.REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout.rstrip()


def _utc(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entropy_scan(paths: list[Path]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    csv.field_size_limit(2**31 - 1)
    for p in paths:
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
                    vals = [int(x) for x in re.findall(r"\d+", cell)]
                    assert len(vals) >= 2, f"unparseable entropy tuple in {p.name}: {cell}"
                    assert not any(rr in vals for rr in RESERVED_ROOTS), f"reserved root found in {p.name}: {cell}"
                    key = f"{vals[0]}|{vals[1]}"
                    pairs[key] = pairs.get(key, 0) + 1
            out[p.name] = {"entropy_columns": cols, "cells_parsed": n_cells, "root_namespace_pairs": pairs}
    return out


def _scan_tokens(paths: list[Path], skip: set[str]) -> dict[str, list[int]]:
    hits: dict[str, list[int]] = {}
    for p in paths:
        if p.is_file() and p.name not in skip and p.suffix.lower() in TEXT_SUFFIXES:
            txt = p.read_text(encoding="utf-8", errors="replace")
            h = [i for i, t in enumerate(FORBIDDEN) if t in txt]
            if h:
                hits[str(p.relative_to(HERE.parent)).replace("\\", "/")] = h
    return hits


def _reserved_root_mentions(paths: list[Path]) -> dict[str, Any]:
    """Where a reserved root is written in a script of this directory. Guards and prose only; a seed use would be a call."""
    out: dict[str, Any] = {}
    for p in paths:
        if p.suffix != ".py":
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        hit = [(i + 1, ln.strip()[:160]) for i, ln in enumerate(lines) if any(str(rr) in ln for rr in RESERVED_ROOTS)]
        seeded = [h for h in hit if re.search(r"SeedSequence\s*\(|default_rng\s*\(|spawn_(dev|gaal)_rngs\s*\(", h[1])]
        if hit:
            out[p.name] = {"lines_mentioning_a_reserved_root": len(hit), "of_which_construct_a_generator": len(seeded)}
        assert not seeded, f"a reserved root is passed to a generator in {p.name}: {seeded}"
    return out


def main() -> int:
    first, dev, here = FIRST_DIR, DEV_DIR, HERE
    fellowship = G.REPO_ROOT / "scratch" / "fellowship"
    sub_dirs = sorted(d for d in here.iterdir() if d.is_dir() and d.name != "__pycache__")
    for d in [here, *sub_dirs, dev, first, fellowship]:
        assert_round10_10_dir_coordinate_free(d)
    helper_src = inspect.getsource(assert_round10_10_dir_coordinate_free)
    assert all(repr(t)[1:-1] in helper_src for t in FORBIDDEN), "token list out of step with the repository helper"

    here_files = sorted(p for p in here.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != MANIFEST_NAME)
    dv_manifest = json.loads((dev / "dev_manifest.json").read_text(encoding="utf-8"))
    dev_pinned = sorted(p for p in dev.iterdir() if p.is_file() and "_pinned" in p.name and p.name not in dv_manifest["files"])  # the frozen rerun script has the word in its name
    hits = _scan_tokens(here_files + dev_pinned, set())
    assert not hits, f"forbidden token(s) present: {hits}"
    note_007 = sorted(fellowship.glob("007_*gaal*.md"))
    note_hits = _scan_tokens(note_007 + [fellowship / "FELLOWSHIP_INDEX.md"], set())
    assert not note_hits, f"forbidden token(s) in Note 007 or the index: {note_hits}"

    # ----- frozen material -----
    verifier = G.REPO_ROOT / "scratch" / "coscientist_round10_3_local_registration_launch" / "Round_10_3_Local_Registration_Co_Scientist" / "Return" / "ct_alignment_verifier.py"
    assert verifier.exists() and G.sha256_file(verifier) == PINNED_VERIFIER_SHA256, "verifier missing or not the pinned file"
    assert not bool(PROV.get("is_standin", True)), "the harness did not load the pinned verifier"
    fr_manifest = json.loads((first / "audit_manifest.json").read_text(encoding="utf-8"))
    fr_changed = [n for n, rec in fr_manifest["files"].items() if (not (first / n).exists()) or G.sha256_file(first / n) != rec["sha256"]]
    dv_changed = [n for n, rec in dv_manifest["files"].items() if (not (dev / n).exists()) or G.sha256_file(dev / n) != rec["sha256"]]
    dv_added = sorted(p.name for p in dev.iterdir() if p.is_file() and p.name not in dv_manifest["files"] and p.name != "dev_manifest.json")
    fr_added = sorted(p.name for p in first.iterdir() if p.is_file() and p.name not in fr_manifest["files"] and p.name != "audit_manifest.json")
    note_006 = sorted(fellowship.glob("006_*gaal*.md"))
    note_005w = sorted(fellowship.glob("005_*weaver_to_gaal*.md"))
    frozen = {
        "first_round_audit_manifest_sha256": G.sha256_file(first / "audit_manifest.json"),
        "first_round_files_checked": len(fr_manifest["files"]), "first_round_files_changed": fr_changed, "first_round_files_added": fr_added,
        "dev_manifest_sha256": G.sha256_file(dev / "dev_manifest.json"),
        "dev_files_checked": len(dv_manifest["files"]), "dev_files_changed": dv_changed, "dev_files_added_since": dv_added,
        "note_006_sha256": G.sha256_file(note_006[0]) if note_006 else None,
        "weaver_note_005_sha256": G.sha256_file(note_005w[0]) if note_005w else None,
    }
    assert not fr_changed, f"first-round snapshot changed: {fr_changed}"
    assert not dv_changed, f"dev snapshot changed: {dv_changed}"
    assert frozen["first_round_audit_manifest_sha256"] == FIRST_ROUND_MANIFEST_SHA256, "first-round manifest changed"
    assert frozen["dev_manifest_sha256"] == DEV_MANIFEST_SHA256, "dev manifest changed"
    assert frozen["note_006_sha256"] == NOTE_006_SHA256, "Note 006 changed"
    assert frozen["weaver_note_005_sha256"] == WEAVER_NOTE_005_SHA256, "Weaver's Note 005 is not the file whose digest was quoted"
    assert all("_pinned" in n for n in dv_added), f"a file without the pinned label was added to the dev directory: {dv_added}"

    # ----- the copied first-round scripts -----
    copies: dict[str, Any] = {}
    for p in sorted(here.glob("*.py")):
        src = first / p.name
        if not src.exists():
            continue
        a, b = src.read_text(encoding="utf-8").splitlines(), p.read_text(encoding="utf-8").splitlines()
        diff = [(i + 1, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
        copies[p.name] = {"identical": bool(a == b), "lines_that_differ": [{"line": i, "frozen": x.strip(), "copy": y.strip()} for i, x, y in diff], "same_line_count": len(a) == len(b)}
        assert a == b or (p.name == "gaal_probe_common.py" and len(a) == len(b) and len(diff) == 1 and "REPO_ROOT" in diff[0][1]), f"unexpected difference in the copy of {p.name}"

    # ----- entropy -----
    entropy = _entropy_scan(sorted(here.glob("*.csv")) + [p for p in dev_pinned if p.suffix == ".csv"])
    drawn = sorted({k for rec in entropy.values() for k in rec.get("root_namespace_pairs", {})})
    assert all(k in ALLOWED_PAIRS for k in drawn), f"entropy outside the namespaces of the stand-in runs: {[k for k in drawn if k not in ALLOWED_PAIRS]}"
    mentions = _reserved_root_mentions(sorted(here.glob("*.py")))

    # ----- repository -----
    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    parents = _git("rev-list", "--parents", "-n", "1", "HEAD").split()[1:]
    tracked_changed = sorted(ln[3:].strip() for ln in _git("status", "--porcelain", "--untracked-files=no").splitlines() if ln.strip())
    untracked = [ln[3:] for ln in _git("status", "--porcelain", "--untracked-files=all").splitlines() if ln.startswith("??")]
    try:
        origin_main = _git("rev-parse", "origin/main")
    except Exception:  # noqa: BLE001
        origin_main = None
    villa = G.REPO_ROOT / "external" / "villa"

    # ----- the runs -----
    ledger = []
    lp = here / "pinned_steps_ledger.jsonl"
    if lp.exists():
        ledger = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
    summary = json.loads((here / "pinned_steps_summary.json").read_text(encoding="utf-8")) if (here / "pinned_steps_summary.json").exists() else None

    files: dict[str, Any] = {}
    for p in here_files:
        rel = str(p.relative_to(here)).replace("\\", "/")
        role = ROLES.get(rel)
        if role is None:
            if rel.startswith("step_logs/"):
                role = "per-step record kept by the resumable driver"
            elif rel.startswith("pinned_blockM_replay_unit_w"):
                role = "replay of one unit of the pinned mixture battery with the repaired arm alongside (same world as the rerun, no new entropy)"
            elif rel.startswith("repro_parts/"):
                role = "rows of one committed development world, as returned by the committed worker function with the real verifier"
            elif p.suffix == ".py" and (first / p.name).exists():
                role = "copy of a first-round script (see `copied_first_round_scripts`)"
            elif p.suffix == ".log":
                role = "console output of one battery"
            else:
                role = "output of a first-round battery rerun with the real verifier" if p.suffix in (".csv", ".json") else "file of the pinned rerun"
        files[rel] = {"sha256": G.sha256_file(p), "bytes": p.stat().st_size, "role": role, "mtime_utc": _utc(p.stat().st_mtime)}
    dev_files = {p.name: {"sha256": G.sha256_file(p), "bytes": p.stat().st_size, "mtime_utc": _utc(p.stat().st_mtime)} for p in dev_pinned}

    manifest = {
        "schema_version": "gaal_round10_11_pinned_rerun_manifest_v1",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": "Gaal (independent reviewer, Fellowship Note 007)",
        "scope": "DEVELOPMENT_ONLY: plan step 1, the rerun of every battery of this review with the untouched Co-Scientist verifier; no validation screen was executed and no frozen file was changed",
        "cloud_cu_spent": 0.0, "gpu_used": False, "fresh_validation_sources_spent": 0, "validation_screen_executed": False,
        "reserved_validation_roots_unused": {str(rr): True for rr in RESERVED_ROOTS},
        "reserved_root_enforcement": {
            "harness": "the first-round and dev spawners raise if the first reserved root appears in any position of an entropy tuple; the dev spawner also refuses every root other than the two green-lit dev roots, which excludes the second reserved root",
            "driver": "run_pinned_steps.py asserts that neither token appears in any argument it passes on",
            "row_file_scan": "every entropy tuple recorded in every row file of the rerun was parsed when this manifest was written; none contains either reserved root",
            "script_scan": mentions,
        },
        "seed_policy": {
            "what_was_drawn": "the same (root, namespace, source, cell) tuples as the stand-in runs, through the verifier's own texture generator, so these are new worlds on frozen designs, not replays of the stand-in worlds",
            "root_namespace_pairs_found_in_row_files": drawn,
            "new_namespaces": "10696109 to 10696113 under the audit root, drawn once each by dev10_oblique_structure_confirmation.py, dev11_unrelated_sheets_confirmation.py, dev13_mixture_confirmation.py, dev14_other_families_probe.py and dev15_weak_texture_probe.py, each after its design freeze was written; the one-world self-tests of those scripts used the self-test namespace 10696105 at source ids 1000, 1002, 1004, 1006 and 1008",
            "replays_without_new_entropy": "pinned_blockM_replay_unit.py (the twelve mixture units), dev12_station_span_counterfactual.py (four dev10 units), dev14_rib_angle_replay.py (the texture and geometry streams of the sixteen ribbed dev14 tuples) and dev15_ray_filter_replay.py (the sixteen dev15 tuples) rebuild worlds already drawn",
            "committed_development_entropy_re_executed_read_only": "the flat toy worlds and curved parents of the committed Round 10.10 battery, by calling the committed worker functions unchanged (pinned_reproduce_committed_table.py)",
        },
        "repository": {
            "head": head, "branch": branch, "head_parents": parents, "origin_main": origin_main, "weaver_commit_merged": WEAVER_COMMIT, "weaver_commit_is_a_parent_of_head_or_an_ancestor": bool(
                subprocess.run(["git", "-C", str(G.REPO_ROOT), "merge-base", "--is-ancestor", WEAVER_COMMIT, "HEAD"], capture_output=True).returncode == 0),
            "review_commit_pushed_earlier": REVIEW_COMMIT_PUSHED, "tracked_files_modified_and_uncommitted": tracked_changed,
            "untracked_paths": sorted(untracked)[:400], "untracked_paths_count": len(untracked),
            "upstream_villa_checkout_present": bool(villa.exists()),
            "pinned_verifier_sha256_found": G.sha256_file(verifier),
        },
        "frozen_material_check": frozen,
        "copied_first_round_scripts": copies,
        "runtime": RT, "world_primitives": PROV,
        "coordinate_free_check": {
            "repository_helper_passed_on": [str(d.relative_to(G.REPO_ROOT)).replace("\\", "/") for d in [here, *sub_dirs, dev, first, fellowship]],
            "stricter_scan_of_every_text_file_of_the_rerun": "passed",
            "note_007_and_index_scanned": [p.name for p in note_007] + ["FELLOWSHIP_INDEX.md"],
            "note_007_sha256": {p.name: G.sha256_file(p) for p in note_007},
        },
        "entropy_scan": entropy,
        "driver_ledger": ledger,
        "driver_summary_status": None if summary is None else summary.get("status"),
        "steps_finished_with_exit_code_zero": sum(1 for e in ledger if e.get("exit_code") == 0), "steps_total": 22,
        "wall_time_s_total_of_finished_steps": round(sum(float(e.get("elapsed_s", 0.0)) for e in ledger), 1),
        "files_in_this_directory": files,
        "pinned_files_written_into_the_dev_directory": dev_files,
    }
    sha = G.write_json(here / MANIFEST_NAME, manifest)
    for d in [here, *sub_dirs, dev, first, fellowship]:
        assert_round10_10_dir_coordinate_free(d)
    print(json.dumps({k: manifest[k] for k in ("generated_utc", "frozen_material_check", "steps_finished_with_exit_code_zero", "wall_time_s_total_of_finished_steps")}, indent=1))
    print("copied scripts that differ:", {k: v["lines_that_differ"] for k, v in copies.items() if not v["identical"]})
    print("pairs drawn", drawn)
    print(len(files), "files here,", len(dev_files), "pinned files in the dev directory |", MANIFEST_NAME, "sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
