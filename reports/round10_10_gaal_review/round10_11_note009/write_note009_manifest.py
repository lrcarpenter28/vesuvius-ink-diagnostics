"""Writes `note009_manifest.json` for the Note 009 work (`0.00 CU`; development only; nothing here is validation).

Records SHA-256, size and role of every file of this directory and checks, at the moment of writing:

  * the verifier file is present and hashes to the pinned digest;
  * every file listed in the three earlier manifests of this review (first round, dev, pinned rerun) is
    byte-identical to its recorded digest, the three manifests have the digests quoted in Notes 006 and 007, and
    Fellowship Notes 005 (Weaver's), 006, 007 and 008 have the digests on record;
  * no tracked file of the repository is modified, and `src/` and `tests/` equal the commit the branch started from;
  * no entropy tuple recorded in any row file of this directory contains either reserved validation root, and the
    (root, namespace) pairs drawn are exactly the ones the design freezes name;
  * every design freeze was written before the first row of its battery, and every module a freeze names still has
    the digest the freeze recorded;
  * the second guard design was frozen after Run C ended and before the freeze of Run E, and its design evidence is
    the files on disk;
  * the predictions for the station-pair line were written before the row table of Run E existed, and the reading
    names those predictions and that row table;
  * each run of the second design on worlds already seen (the parents of Run B, the worlds of Run A) reproduced the
    frozen arm's columns of the frozen run without a mismatch;
  * no script of this directory passes either reserved root to a generator (the tokens appear only in guards);
  * the repository helper's coordinate-free check passes on every directory touched, and a stricter scan of every
    text file here, of Note 009, of the index and of the paste message finds none of its tokens.

Nothing outside this directory is written.

    python -B -W error::RuntimeWarning write_note009_manifest.py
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
REVIEW_DIR = HERE.parent
DEV_DIR = REVIEW_DIR / "round10_11_dev"
PINNED_DIR = REVIEW_DIR / "pinned_rerun"
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G
RT = G.assert_governed_runtime()
CV, PROV = G.install_world_primitives()

from vesuvius_lab.round10_10_registration import assert_round10_10_dir_coordinate_free  # noqa: E402

PINNED_VERIFIER_SHA256 = "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9"
FIRST_ROUND_MANIFEST_SHA256 = "d7df719d805c3a72e0e274391874e45a914ac19d9c6a9a9016c7f46c777ff827"
DEV_MANIFEST_SHA256 = "f90a781bac9591912e4748304f3b0f994881441685d16989efbfb6792c60ba47"
PINNED_MANIFEST_SHA256 = "4dc852ec894375c68cb36a83a75457d828a4549e2b031431058c4813b388fbcb"
NOTE_SHA256 = {
    "005_*weaver_to_gaal*.md": "91118d2c029bee1bee1df7bf2887bb2a23b4f4dc547e1e039250f99a09e22315",
    "006_*gaal*.md": "619976cbfe111881c44a46ac29988c3cabf49a995e57afbff5e943a25c0c8ec6",
    "007_*gaal*.md": "d602b9ca6a1b698192ed879bc1edfe601a74fd0509edc2c7b9258e25d921ef12",
    "008_*weaver_to_gaal*.md": "49dbd0f02c38a740233760434808eb9efe92d433a25b9a610a0457faaf3cc1cd",
}
BRANCH_BASE = "f3d9ceba4d57d6afbbe1e364081fe1d9f4512498"  # origin/main when the branch was cut (Weaver's reply to Note 007)
RESERVED_ROOTS = (int(C.RESERVED_VALIDATION_ROOT), 1070000 + 10000)
# The five tokens the repository helper forbids, assembled from fragments so that no file here contains one.
FORBIDDEN = ("s3" + "://", "vesuvius-challenge" + "-open-data", "vol_origin" + "_zyx", "global" + "_zyx", "valid" + "_origins")
MANIFEST_NAME = "note009_manifest.json"
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".log", ".out"}
# (root, namespace) pairs a row file of this directory may carry, and what each is.
PAIRS = {
    "1069600|10696114": "fresh: Run A, the lifting battery",
    "1069600|10696115": "fresh: Run C, the span guard confirmation",
    "1069600|10696116": "fresh: Run D, the ribbed alias probe",
    "1069600|10696117": "fresh: Run E, the confirmation of the second guard design",
    "1069600|10696118": "fresh: Probe T, a real match seen along a tilted normal",
    "1069700|10697002": "fresh: Run B, the eight-cell rehearsal through the committed builder",
    "1069600|10696109": "replay of worlds already seen (dev10), for the guard's design",
    "1069600|10696004": "replay of worlds already seen (first-round Block T), for the guard's design",
    "1069600|10696108": "replay of worlds already seen (dev03b contact battery), for the guard's design",
    "1069600|10696105": "self-test namespace (code-path checks; not evidence)",
}
BATTERIES = {  # stem -> (design freeze, namespace pair the frozen run draws)
    "n9_span_guard_confirmation": ("n9_guard_confirm_design_freeze.json", "1069600|10696115"),
    "n9_rehearsal_committed_builder": ("n9_rehearsal_design_freeze.json", "1069700|10697002"),
    "n9_ribbed_alias_probe": ("n9_ribbed_design_freeze.json", "1069600|10696116"),
    "n9_lifting_bar": ("n9_lifting_design_freeze.json", "1069600|10696114"),
    "n9_span_guard_v2_confirmation": ("n9_guard_v2_confirm_design_freeze.json", "1069600|10696117"),  # present only if the second design went to a confirmation
    "n9_tilted_normal_probe": ("n9_tilted_probe_design_freeze.json", "1069600|10696118"),  # present only if the probe was run
}

ROLES = {
    "gaal12_arm.py": "the layered candidate arm of Note 008 (exp1010, x11, x11g, x12) as in-process shadows on the untouched evaluator; used by every battery here",
    "gaal12_worlds.py": "evaluation of one flat world or one unit of lattice cells through the arm; shared by the batteries",
    "gaal12_pool.py": "resumable unit-level process pool: one part file per finished unit, so that an interruption costs the units in flight",
    "n9_guard_design_replay.py": "design stage of the span guard: replays worlds already seen (dev10, Block T, contact battery) with one and two outer stations fewer; no new entropy",
    "n9_guard_design_analysis.py": "design stage: the span ratio on the replayed rows and the table of candidate rules",
    "n9_guard_design_analysis.json": "that analysis; the guard's specification points to it",
    "n9_guard_design_analysis_smoke.json": "the analysis run on the one-unit code-path files; not evidence",
    "n9_write_span_spec.py": "writes the guard's frozen specification, with the limit chosen from the analysis and the reason for it",
    "n9_span_guard_spec.json": "the frozen specification of the outer-station span-consistency guard",
    "n9_arm_ratio_check.py": "checks, on replayed units, that the arm as extended after the replay reproduces every replayed column, computes the analysis's ratio and applies the frozen rule",
    "n9_span_guard_confirmation.py": "Run C: confirmation of the span guard on fresh worlds (namespace 10696115)",
    "n9_guard_confirm_design_freeze.json": "design freeze of Run C, written before its namespace was drawn",
    "n9_lifting_bar.py": "Run A: the lifting battery of Note 008 section 2.3 (namespace 10696114), bars L1 and L2, diagnostic L3",
    "n9_lifting_design_freeze.json": "design freeze of Run A, written before its namespace was drawn",
    "n9_rehearsal_committed_builder.py": "Run B: the eight-cell rehearsal through the committed continuous-parent scene builder (dev root 1069700, namespace 10697002)",
    "n9_rehearsal_design_freeze.json": "design freeze of Run B, written before its namespace was drawn",
    "n9_ribbed_alias_probe.py": "Run D: one-period alias and stronger two-dimensional modulation on the ribbed family (namespace 10696116), safety only",
    "n9_ribbed_design_freeze.json": "design freeze of Run D, written before its namespace was drawn",
    "n9_run_batteries.py": "resumable driver: runs the four frozen batteries one after another and keeps a ledger",
    "n9_batteries_ledger.jsonl": "one line per finished battery: argv, exit code, wall time",
    "n9_batteries_driver_stdout.log": "console output of the driver",
    "n9_C_span_guard_confirmation.log": "console output of Run C under the driver",
    "n9_B_rehearsal_committed_builder.log": "console output of Run B under the driver",
    "n9_D_ribbed_alias_probe.log": "console output of Run D under the driver",
    "n9_A_lifting_bar.log": "console output of Run A under the driver",
    "n9_posthoc_tabulations.py": "descriptive tabulations on the row tables, written after the designs were frozen and read after the runs: no bar, nothing pre-registered; also recomputes the dev12 stencil span for the erratum, from frozen rows read-only",
    "n9_posthoc_tabulations.json": "output of those tabulations; every number in it describes rows that had been seen",
    "n9_posthoc_tabulations.log": "console output of the tabulation script",
    "n9_posthoc_world20_station_correlation.py": "post hoc, after Run C: rebuilds one world of Run C from its entropy tuple and correlates the planes on the two sides of each outer-station pair over lateral lags",
    "n9_posthoc_demixed_pair_correlation.py": "post hoc, after Run C: captures the pair of demixed images the frozen evaluator registers, at the frozen and the two reduced stencils, and correlates it over lateral lags (six rows of Run C)",
    "n9_posthoc_station_pair_lag_trend.py": "post hoc, after Run C: the lag of best match of each outer-station pair against its separation, on every world of Run C rebuilt from its entropy tuple; a lead, not a guard",
    "n9_posthoc_station_pair_lag_trend.json": "output of the station-pair lag trend; every number in it describes worlds that had been seen",
    "n9_v2_design_rigid_peak_replay.py": "design stage of the second guard design, on rows already seen: the lag of the demixed pair at the frozen and the two reduced stencils, for every row of Run C the frozen evaluator decided; no new entropy",
    "n9_v2_design_rigid_peak_replay_rows.csv": "that replay: one row per decided row of Run C",
    "n9_v2_design_rigid_peak_replay_summary.json": "that replay: run record and digests",
    "n9_v2_design_analysis.py": "design stage of the second guard design: what a limit on the lag ratio would have done on the replayed rows of Run C",
    "n9_v2_design_analysis.json": "that analysis; the specification of the lag test points to it",
    "gaal13_lag.py": "layer x13: the frozen arm, unchanged, plus the frozen guard's rule read on the lag of the demixed image pair; installed in-process, nothing in gaal12_arm.py or src/ is edited",
    "n9_write_span_v2_spec.py": "writes the frozen specification of the lag test, with the limit chosen from the analysis and the reason for it",
    "n9_span_guard_v2_spec.json": "the frozen specification of the lag test (second design of the span guard)",
    "n9_arm13_check.py": "checks on three units of Run C (already seen) that installing layer x13 leaves every column of the frozen arm identical and that its lag statistics equal the replay's",
    "n9_arm13_check.json": "result of that check",
    "n9_arm13_check_rows.csv": "rows of that check (worlds of Run C, already seen)",
    "n9_span_guard_v2_confirmation.py": "Run E: confirmation of the second guard design (layer x13) on fresh worlds (namespace 10696117); Run C's design, unchanged",
    "n9_guard_v2_confirm_design_freeze.json": "design freeze of Run E, written before its namespace was drawn",
    "n9_E_span_guard_v2_confirmation.log": "console output of Run E",
    "n9_tilted_normal_probe.py": "Probe T: a real match seen along a tilted normal (namespace 10696118): the whole material sheared, every layer; predictions, no bar, tunes nothing",
    "n9_tilted_probe_design_freeze.json": "design freeze of Probe T, with its predictions, written before its namespace was drawn",
    "n9_T_tilted_normal_probe.log": "console output of Probe T",
    "n9_T_tilted_normal_probe_selftest.log": "console output of Probe T's self-test (builder checks and two units of the self-test namespace); not evidence",
    "n9_posthoc_tilt_station_pair_intercept.py": "post hoc, after Probe T was scored: the station-pair lag line of the Run C trend script read on the probe's worlds (the lag at zero separation and the drift per voxel); a lead, not a guard and not a design",
    "n9_posthoc_tilt_station_pair_intercept.json": "output of that script; every number in it describes worlds that had been seen",
    "n9_posthoc_tilt_station_pair_intercept.log": "console output of that script",
    "n9_posthoc_tilt_station_pair_intercept_selftest.json": "code-path run of that script on the probe's two self-test worlds; not evidence",
    "n9_prestated_pair_line_on_run_e.py": "the station-pair lag line of the Run C trend script read once on the worlds of Run E, against predictions written before the row table of Run E existed; a description of a lead, no bar, not a guard and not a design",
    "n9_prestated_pair_line_on_run_e_predictions.json": "those predictions, written once, with the UTC time and the statement that the row table of Run E did not exist yet",
    "n9_prestated_pair_line_on_run_e.json": "the reading on the worlds of Run E, with each prediction set against it and the same counts on Run C by the same code",
    "n9_prestated_pair_line_on_run_e.log": "console output of that reading",
    "n9_prestated_pair_line_on_run_e_predictions.log": "console output of writing the predictions",
    "n9_posthoc_x13_on_rehearsal_scenes.py": "post hoc, on worlds already seen: layer x13 on the 24 parents of the rehearsal (Run B); cost only, no bar",
    "n9_posthoc_x13_on_rehearsal_scenes.json": "output of that script",
    "n9_posthoc_x13_on_rehearsal_scenes_rows.csv": "rows of that script (parents of Run B, already seen)",
    "n9_posthoc_x13_on_lifting_worlds.py": "post hoc, on worlds already seen: layer x13 on worlds of the lifting battery (Run A), consistent estimate, static-common rows and true shifts of 15 and 18 um; cost only, no bar",
    "n9_posthoc_x13_on_lifting_worlds.json": "output of that script",
    "n9_posthoc_x13_on_lifting_worlds_rows.csv": "rows of that script (worlds of Run A, already seen)",
    "n9_posthoc_x13_on_lifting_worlds.log": "console output of that script",
    "n9_posthoc_chart_frame_truth.py": "post hoc, on rows already seen: the label offset of the synthetic charts measured from the two directions of each scene, the fit against the labelled shift and against the shift in the chart's frame, and the 1.00-voxel gate re-read in that frame; evaluates nothing",
    "n9_posthoc_chart_frame_truth.json": "output of that script; every number in it describes rows that had been seen",
    "n9_posthoc_chart_frame_truth.log": "console output of that script",
    "write_note009_manifest.py": "this manifest writer",
    "NOTE009_RESULTS.md": "the written return that Fellowship Note 009 summarises",
}


def _role(rel: str) -> str:
    if rel in ROLES:
        return ROLES[rel]
    for stem, what in (("n9_span_guard_confirmation", "Run C"), ("n9_lifting_bar", "Run A"), ("n9_rehearsal_committed_builder", "Run B"), ("n9_ribbed_alias_probe", "Run D"),
                       ("n9_span_guard_v2_confirmation", "Run E"), ("n9_tilted_normal_probe", "Probe T")):
        if rel.startswith(stem + "_selftest"):
            return f"{what} self-test on the self-test namespace, run before the freeze; a code-path check, not evidence"
        if rel == stem + "_rows.csv":
            return f"{what}: every row of the frozen run"
        if rel == stem + "_summary.json":
            return f"{what}: the endpoints of the frozen run, scored by the script that the freeze names"
    if rel.startswith("n9_posthoc_demixed_pair_world") or rel.startswith("n9_posthoc_world") and rel.endswith("_station_correlation.json"):
        return "post hoc output for one row or one world of Run C (already seen)"
    if rel.startswith("n9_guard_design_replay_part"):
        return "design replay of worlds already seen (part A dev10, B Block T, C contact battery): rows, summary or console output"
    if rel.startswith("n9_guard_design_smoke"):
        return "one-unit code-path run of the design replay; not evidence"
    if rel.startswith("n9_arm_ratio_check"):
        return "output of the arm check against the replay"
    if rel.endswith(".log"):
        return "console output"
    return "file of the Note 009 work"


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


def _scan_tokens(paths: list[Path]) -> dict[str, list[int]]:
    hits: dict[str, list[int]] = {}
    for p in paths:
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES:
            txt = p.read_text(encoding="utf-8", errors="replace")
            h = [i for i, t in enumerate(FORBIDDEN) if t in txt]
            if h:
                hits[p.name] = h
    return hits


def _reserved_root_mentions(paths: list[Path]) -> dict[str, Any]:
    """Where a reserved root is written in a script of this directory.  Guards and prose only; a seed use would be a call."""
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


def _check_listed(base: Path, listed: dict[str, Any]) -> list[str]:
    return [n for n, rec in listed.items() if (not (base / n).exists()) or G.sha256_file(base / n) != rec["sha256"]]


def main() -> int:
    here = HERE
    fellowship = G.REPO_ROOT / "scratch" / "fellowship"
    sub_dirs = sorted(d for d in here.iterdir() if d.is_dir() and d.name != "__pycache__")
    pinned_subs = sorted(d for d in PINNED_DIR.iterdir() if d.is_dir() and d.name != "__pycache__")
    checked_dirs = [here, *sub_dirs, PINNED_DIR, *pinned_subs, DEV_DIR, REVIEW_DIR, fellowship]
    for d in checked_dirs:
        assert_round10_10_dir_coordinate_free(d)
    helper_src = inspect.getsource(assert_round10_10_dir_coordinate_free)
    assert all(repr(t)[1:-1] in helper_src for t in FORBIDDEN), "token list out of step with the repository helper"

    here_files = sorted(p for p in here.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != MANIFEST_NAME)
    assert not sub_dirs, f"a parts directory is left over (a battery did not finish cleanly): {[d.name for d in sub_dirs]}"
    hits = _scan_tokens(here_files)
    assert not hits, f"forbidden token(s) present: {hits}"
    note_009 = sorted(fellowship.glob("009_*gaal*.md"))
    paste_009 = sorted(fellowship.glob("PASTE_PROMPT_FOR_WEAVER_FROM_GAAL_NOTE_009*.txt"))
    note_hits = _scan_tokens(note_009 + paste_009 + [fellowship / "FELLOWSHIP_INDEX.md"])
    assert not note_hits, f"forbidden token(s) in Note 009, the paste message or the index: {note_hits}"

    # ----- frozen material -----
    verifier = G.REPO_ROOT / "scratch" / "coscientist_round10_3_local_registration_launch" / "Round_10_3_Local_Registration_Co_Scientist" / "Return" / "ct_alignment_verifier.py"
    assert verifier.exists() and G.sha256_file(verifier) == PINNED_VERIFIER_SHA256, "verifier missing or not the pinned file"
    assert not bool(PROV.get("is_standin", True)), "the harness did not load the pinned verifier"
    fr_manifest = json.loads((REVIEW_DIR / "audit_manifest.json").read_text(encoding="utf-8"))
    dv_manifest = json.loads((DEV_DIR / "dev_manifest.json").read_text(encoding="utf-8"))
    pn_manifest = json.loads((PINNED_DIR / "pinned_manifest.json").read_text(encoding="utf-8"))
    fr_changed = _check_listed(REVIEW_DIR, fr_manifest["files"])
    dv_changed = _check_listed(DEV_DIR, dv_manifest["files"])
    pn_changed = _check_listed(PINNED_DIR, pn_manifest["files_in_this_directory"])
    pn_dev_changed = _check_listed(DEV_DIR, pn_manifest["pinned_files_written_into_the_dev_directory"])
    fr_added = sorted(p.name for p in REVIEW_DIR.iterdir() if p.is_file() and p.name not in fr_manifest["files"] and p.name != "audit_manifest.json")
    dv_added = sorted(p.name for p in DEV_DIR.iterdir() if p.is_file() and p.name not in dv_manifest["files"] and p.name not in pn_manifest["pinned_files_written_into_the_dev_directory"] and p.name != "dev_manifest.json")
    pn_added = sorted(str(p.relative_to(PINNED_DIR)).replace("\\", "/") for p in PINNED_DIR.rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts and str(p.relative_to(PINNED_DIR)).replace("\\", "/") not in pn_manifest["files_in_this_directory"] and p.name != "pinned_manifest.json")
    notes: dict[str, Any] = {}
    for pat, want in NOTE_SHA256.items():
        found = sorted(fellowship.glob(pat))
        assert len(found) == 1, f"expected one file for {pat}, found {[p.name for p in found]}"
        got = G.sha256_file(found[0])
        notes[found[0].name] = {"sha256": got, "as_on_record": bool(got == want)}
        assert got == want, f"{found[0].name} is not the file whose digest is on record"
    frozen = {
        "first_round_audit_manifest_sha256": G.sha256_file(REVIEW_DIR / "audit_manifest.json"), "first_round_files_checked": len(fr_manifest["files"]), "first_round_files_changed": fr_changed, "first_round_files_added": fr_added,
        "dev_manifest_sha256": G.sha256_file(DEV_DIR / "dev_manifest.json"), "dev_files_checked": len(dv_manifest["files"]), "dev_files_changed": dv_changed, "dev_files_added_since_the_pinned_rerun": dv_added,
        "pinned_manifest_sha256": G.sha256_file(PINNED_DIR / "pinned_manifest.json"), "pinned_files_checked": len(pn_manifest["files_in_this_directory"]), "pinned_files_changed": pn_changed, "pinned_files_added_since": pn_added,
        "pinned_files_in_the_dev_directory_checked": len(pn_manifest["pinned_files_written_into_the_dev_directory"]), "pinned_files_in_the_dev_directory_changed": pn_dev_changed,
        "fellowship_notes": notes,
    }
    assert not (fr_changed or dv_changed or pn_changed or pn_dev_changed), f"a frozen file changed: {fr_changed + dv_changed + pn_changed + pn_dev_changed}"
    assert not (fr_added or dv_added or pn_added), f"a file was added to a frozen directory: {fr_added + dv_added + pn_added}"
    assert frozen["first_round_audit_manifest_sha256"] == FIRST_ROUND_MANIFEST_SHA256 and frozen["dev_manifest_sha256"] == DEV_MANIFEST_SHA256 and frozen["pinned_manifest_sha256"] == PINNED_MANIFEST_SHA256, "an earlier manifest changed"

    # ----- repository -----
    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    tracked_changed = sorted(ln[3:].strip() for ln in _git("status", "--porcelain", "--untracked-files=no").splitlines() if ln.strip())
    untracked = [ln[3:] for ln in _git("status", "--porcelain", "--untracked-files=all").splitlines() if ln.startswith("??")]
    src_tests_equal_base = bool(subprocess.run(["git", "-C", str(G.REPO_ROOT), "diff", "--quiet", BRANCH_BASE, "--", "src", "tests"], capture_output=True).returncode == 0)
    try:
        origin_main = _git("rev-parse", "origin/main")
    except Exception:  # noqa: BLE001
        origin_main = None
    villa = G.REPO_ROOT / "external" / "villa"
    index_only = [t for t in tracked_changed if t.replace("\\", "/") != "scratch/fellowship/FELLOWSHIP_INDEX.md"]
    assert not index_only, f"a tracked file other than the Fellowship index is modified: {index_only}"
    assert src_tests_equal_base, "src/ or tests/ differ from the commit the branch started from"

    # ----- entropy -----
    entropy = _entropy_scan(sorted(here.glob("*.csv")))
    drawn = sorted({k for rec in entropy.values() for k in rec.get("root_namespace_pairs", {})})
    assert all(k in PAIRS for k in drawn), f"entropy outside the namespaces this work names: {[k for k in drawn if k not in PAIRS]}"
    mentions = _reserved_root_mentions(sorted(here.glob("*.py")))

    # ----- freezes before rows, modules unchanged since -----
    batteries: dict[str, Any] = {}
    for stem, (freeze_name, pair) in BATTERIES.items():
        fz, rows_p, sum_p = here / freeze_name, here / f"{stem}_rows.csv", here / f"{stem}_summary.json"
        rec: dict[str, Any] = {"design_freeze": freeze_name, "freeze_present": fz.exists(), "rows_present": rows_p.exists(), "summary_present": sum_p.exists()}
        if fz.exists():
            fr = json.loads(fz.read_text(encoding="utf-8"))
            rec["freeze_sha256"] = G.sha256_file(fz)
            rec["frozen_utc"] = fr.get("frozen_utc")
            mods = fr.get("module_sha256") or {}
            where = {"gaal11_flat_lib.py": DEV_DIR, "gaal11_shadow_repairs.py": DEV_DIR, "gaal11_noise_repair.py": DEV_DIR, "gaal11_common.py": DEV_DIR, "gaal11_lattice_lib.py": DEV_DIR, "gaal_flat_battery_lib.py": REVIEW_DIR,
                     "gaal_probe_common.py": REVIEW_DIR}
            changed = []
            for name, want in mods.items():
                base = where.get(name, here)
                if (base / name).exists() and G.sha256_file(base / name) != want:
                    changed.append(name)
            rec["modules_named_by_the_freeze"] = len(mods)
            rec["modules_changed_since_the_freeze"] = changed
            assert not changed, f"{stem}: a module changed after the freeze: {changed}"
        if sum_p.exists():
            sm = json.loads(sum_p.read_text(encoding="utf-8"))
            rec["summary_sha256"] = G.sha256_file(sum_p)
            rec["summary_names_this_freeze"] = bool(sm.get("design_freeze_sha256") == rec.get("freeze_sha256"))
            rec["rows_csv_sha256_matches_the_summary"] = bool(rows_p.exists() and sm.get("rows_csv_sha256") == G.sha256_file(rows_p))
            led = sm.get("ledger") or {}
            rec["run_started_utc"], rec["run_ended_utc"] = led.get("started_utc"), led.get("ended_utc")
            rec["freeze_written_before_the_run_started"] = bool(rec.get("frozen_utc") and led.get("started_utc") and rec["frozen_utc"] <= led["started_utc"])
            rec["units_failed_to_run"] = sm.get("units_failed_to_run", sm.get("parents_failed_to_run"))
            assert rec["units_failed_to_run"] == [], f"{stem}: units failed to run: {rec['units_failed_to_run']}"
            assert rec["summary_names_this_freeze"] and rec["rows_csv_sha256_matches_the_summary"] and rec["freeze_written_before_the_run_started"], f"{stem}: provenance check failed: {rec}"
            pairs_here = (entropy.get(f"{stem}_rows.csv") or {}).get("root_namespace_pairs") or {}
            rec["root_namespace_pairs_in_rows"] = pairs_here
            assert set(pairs_here) == {pair}, f"{stem}: rows carry {sorted(pairs_here)}, the freeze names {pair}"
        batteries[stem] = rec
    spec_p = here / "n9_span_guard_spec.json"
    spec = json.loads(spec_p.read_text(encoding="utf-8")) if spec_p.exists() else None
    first_freeze = min((b["frozen_utc"] for b in batteries.values() if b.get("frozen_utc")), default=None)
    guard = None if spec is None else {"spec_sha256": G.sha256_file(spec_p), "frozen_utc": spec.get("frozen_utc"), "tests": spec.get("tests"), "pf_min": spec.get("pf_min"),
                                       "frozen_before_every_design_freeze": bool(first_freeze is not None and spec.get("frozen_utc") <= first_freeze),
                                       "every_battery_names_this_spec": bool(all(json.loads((here / f).read_text(encoding="utf-8")).get("span_guard_spec_sha256") == G.sha256_file(spec_p)
                                                                                 for f, _ in BATTERIES.values() if (here / f).exists()))}

    # ----- the second design of the guard (the lag test, layers x13 and x13b): present only if it was frozen -----
    spec2_p = here / "n9_span_guard_v2_spec.json"
    guard2: Any = None
    if spec2_p.exists():
        s2 = json.loads(spec2_p.read_text(encoding="utf-8"))
        ev = s2.get("design_evidence") or {}
        e_fz = here / "n9_guard_v2_confirm_design_freeze.json"
        e_fr = json.loads(e_fz.read_text(encoding="utf-8")) if e_fz.exists() else None
        e_rec = batteries.get("n9_span_guard_v2_confirmation") or {}
        c_end = batteries["n9_span_guard_confirmation"].get("run_ended_utc")
        ck_p = here / "n9_arm13_check.json"
        ck = json.loads(ck_p.read_text(encoding="utf-8")) if ck_p.exists() else None
        guard2 = {
            "spec_sha256": G.sha256_file(spec2_p), "frozen_utc": s2.get("frozen_utc"), "tests": s2.get("tests"),
            "frozen_after_run_c_ended": bool(c_end and s2.get("frozen_utc") and c_end <= s2["frozen_utc"]),
            "names_the_first_design": bool(spec_p.exists() and s2.get("first_design_spec_sha256") == G.sha256_file(spec_p)),
            "modules_named_by_the_spec_changed_since": sorted(n for n, want in (s2.get("module_sha256") or {}).items() if (here / n).exists() and G.sha256_file(here / n) != want),
            "design_analysis_is_the_file_on_disk": bool(ev.get("analysis_sha256") == G.sha256_file(here / "n9_v2_design_analysis.json")),
            "replay_rows_are_the_file_on_disk": bool(ev.get("replay_rows_csv_sha256") == G.sha256_file(here / "n9_v2_design_rigid_peak_replay_rows.csv")),
            "run_e_design_freeze_present": bool(e_fr is not None),
            "run_e_freeze_names_this_spec": None if e_fr is None else bool(e_fr.get("span_guard_v2_spec_sha256") == G.sha256_file(spec2_p)),
            "frozen_before_the_run_e_design_freeze": None if e_fr is None else bool(s2["frozen_utc"] <= e_fr["frozen_utc"]),
            "run_e_started_after_its_freeze": e_rec.get("freeze_written_before_the_run_started"),
            "arm_check_on_seen_units": None if ck is None else {
                "sha256": G.sha256_file(ck_p), "both_hold": bool(ck.get("both_hold")), "rows": ck.get("rows"), "spec_present_when_run": ck.get("lag_spec_present_when_run"),
                "frozen_arm_column_mismatches": ck["frozen_arm_unchanged"]["mismatches"], "lag_values_compared": ck["lag_statistics_equal_the_replay"]["values_compared"],
                "lag_mismatches": ck["lag_statistics_equal_the_replay"]["mismatches"], "largest_lag_difference": ck["lag_statistics_equal_the_replay"]["largest_absolute_difference"],
                "rule_mismatches": None if ck.get("layers_decide_as_the_rule_says") is None else ck["layers_decide_as_the_rule_says"]["mismatches"],
                "lag_module_unchanged_since": bool((ck.get("module_sha256") or {}).get("gaal13_lag.py") == G.sha256_file(here / "gaal13_lag.py")),
            },
        }
        assert guard2["frozen_after_run_c_ended"] and guard2["names_the_first_design"] and not guard2["modules_named_by_the_spec_changed_since"], f"second guard design: {guard2}"
        assert guard2["design_analysis_is_the_file_on_disk"] and guard2["replay_rows_are_the_file_on_disk"], f"second guard design: the design evidence is not the files on disk: {guard2}"
        if e_fr is not None:
            assert guard2["run_e_freeze_names_this_spec"] and guard2["frozen_before_the_run_e_design_freeze"], f"second guard design: Run E's freeze does not follow the spec: {guard2}"
            assert ck is not None and guard2["arm_check_on_seen_units"]["both_hold"] and guard2["arm_check_on_seen_units"]["lag_module_unchanged_since"], f"second guard design: the arm check does not hold: {guard2}"

    # ----- the station-pair line read once on the worlds of Run E, against predictions written before the row table of Run E existed -----
    pre_p, pre_out, pre_py = here / "n9_prestated_pair_line_on_run_e_predictions.json", here / "n9_prestated_pair_line_on_run_e.json", here / "n9_prestated_pair_line_on_run_e.py"
    prestated: Any = None
    if pre_p.exists():
        pp = json.loads(pre_p.read_text(encoding="utf-8"))
        e_led = batteries.get("n9_span_guard_v2_confirmation") or {}
        po = json.loads(pre_out.read_text(encoding="utf-8")) if pre_out.exists() else None
        prestated = {
            "predictions_sha256": G.sha256_file(pre_p), "written_utc": pp.get("written_utc"), "row_table_of_run_e_present_when_written": pp.get("row_table_of_run_e_present_when_written"),
            "written_before_run_e_ended": bool(pp.get("written_utc") and e_led.get("run_ended_utc") and pp["written_utc"] <= e_led["run_ended_utc"]), "run_e_ended_utc": e_led.get("run_ended_utc"),
            "modules_named_by_the_predictions_changed_since": sorted(n for n, want in (pp.get("module_sha256") or {}).items() if G.sha256_file(here / n) != want),
            "names_the_run_e_design_freeze": bool(pp.get("run_e_design_freeze_sha256") == G.sha256_file(here / "n9_guard_v2_confirm_design_freeze.json")),
            "reading_present": bool(po is not None),
            "reading_names_these_predictions": None if po is None else bool(po.get("predictions_file_sha256") == G.sha256_file(pre_p)),
            "reading_is_on_the_row_table_of_run_e_on_disk": None if po is None else bool(po.get("rows_file_of_run_e_sha256") == G.sha256_file(here / "n9_span_guard_v2_confirmation_rows.csv")),
            "predictions_held": None if po is None else {v["key"]: v["held"] for v in po["predictions_against_the_reading"]}, "all_held": None if po is None else po.get("all_held"),
        }
        assert pre_py.exists() and prestated["row_table_of_run_e_present_when_written"] is False and prestated["written_before_run_e_ended"], f"pre-stated reading: the predictions do not precede the row table of Run E: {prestated}"
        assert not prestated["modules_named_by_the_predictions_changed_since"] and prestated["names_the_run_e_design_freeze"], f"pre-stated reading: a module changed after the predictions were written: {prestated}"
        if po is not None:
            assert prestated["reading_names_these_predictions"] and prestated["reading_is_on_the_row_table_of_run_e_on_disk"], f"pre-stated reading: the reading does not belong to these predictions: {prestated}"

    # ----- post hoc: the second design run again on worlds already seen; the frozen arm's columns must come out as in the frozen run -----
    seen_again: dict[str, Any] = {}
    for name, key, rows_name, frozen_rows in (("n9_posthoc_x13_on_rehearsal_scenes.json", "frozen_columns_identical_to_run_b", "n9_posthoc_x13_on_rehearsal_scenes_rows.csv", "n9_rehearsal_committed_builder_rows.csv"),
                                              ("n9_posthoc_x13_on_lifting_worlds.json", "frozen_columns_identical_to_run_a", "n9_posthoc_x13_on_lifting_worlds_rows.csv", "n9_lifting_bar_rows.csv")):
        jp = here / name
        if not jp.exists():
            seen_again[name] = {"present": False}
            continue
        jd = json.loads(jp.read_text(encoding="utf-8"))
        chk = jd[key]
        seen_again[name] = {"present": True, "sha256": G.sha256_file(jp), "status": "post hoc, on worlds already seen; cost only, no bar", "units": jd.get("units", jd.get("parents")),
                            "units_failed": jd.get("units_failed", jd.get("parents_failed")), "ledger": jd.get("ledger"), "frozen_run_rows_file": frozen_rows,
                            "columns_compared_per_row": chk.get("columns_compared_per_row"), "rows_compared": chk.get("rows_compared"), "column_mismatches_against_the_frozen_run": chk.get("mismatches"),
                            "rows_file_is_the_one_on_disk": bool(jd.get("rows_csv_sha256") == G.sha256_file(here / rows_name)),
                            "lag_spec_is_the_frozen_one": bool(spec2_p.exists() and jd.get("span_guard_v2_spec_sha256") == G.sha256_file(spec2_p)),
                            "modules_changed_since": sorted(n for n, want in (jd.get("module_sha256") or {}).items() if (here / n).exists() and G.sha256_file(here / n) != want)}
        assert chk.get("mismatches") == 0 and seen_again[name]["units_failed"] == [] and seen_again[name]["rows_file_is_the_one_on_disk"] and seen_again[name]["lag_spec_is_the_frozen_one"], f"post hoc run on seen worlds, {name}: {seen_again[name]}"
        assert not seen_again[name]["modules_changed_since"], f"post hoc run on seen worlds, {name}: a module changed after it ran: {seen_again[name]['modules_changed_since']}"
        # the whole seen set, not the one-world check of the code path: 24 parents of Run B, 48 units of Run A
        seen_again[name]["all_units_of_the_frozen_run"] = bool(seen_again[name]["units"] == (24 if "rehearsal" in name else 48))
        assert seen_again[name]["all_units_of_the_frozen_run"], f"post hoc run on seen worlds, {name}: {seen_again[name]['units']} units, not the whole set"

    # ----- the arm as extended after the design replay: checked against the replay on one unit of part A and one of part C -----
    arm_check: dict[str, Any] = {}
    for part in ("A", "C"):
        ap = here / f"n9_arm_ratio_check_part{part}.json"
        assert ap.exists(), f"the arm check for part {part} has not run"
        ac = json.loads(ap.read_text(encoding="utf-8"))
        arm_check[part] = {"sha256": G.sha256_file(ap), "unit": ac.get("unit"), "rows": ac.get("rows"), "all_three_hold": bool(ac.get("all_three_hold")),
                           "columns_compared": ac["1_columns_of_the_replay_reproduced"]["columns_compared"], "column_mismatches": ac["1_columns_of_the_replay_reproduced"]["mismatches"],
                           "ratios_compared": ac["2_span_ratio_equals_the_analysis"]["ratios_compared"], "largest_ratio_difference": ac["2_span_ratio_equals_the_analysis"]["largest_absolute_difference"],
                           "rows_judged_by_the_guard": ac["3_guard_verdict_is_the_frozen_rule"]["rows_judged"], "guard_verdict_mismatches": ac["3_guard_verdict_is_the_frozen_rule"]["mismatches"],
                           "names_the_frozen_spec": bool(spec_p.exists() and ac.get("span_guard_spec_sha256") == G.sha256_file(spec_p)),
                           "arm_module_unchanged_since": bool(ac.get("module_sha256", {}).get("gaal12_arm.py") == G.sha256_file(here / "gaal12_arm.py")),
                           "worlds_module_unchanged_since": bool(ac.get("module_sha256", {}).get("gaal12_worlds.py") == G.sha256_file(here / "gaal12_worlds.py"))}
        assert all(arm_check[part][k] for k in ("all_three_hold", "names_the_frozen_spec", "arm_module_unchanged_since", "worlds_module_unchanged_since")), f"arm check part {part}: {arm_check[part]}"

    # ----- the self-tests were run on the modules that were then frozen -----
    selftests: dict[str, Any] = {}
    for stem, (freeze_name, _pair) in BATTERIES.items():
        sp, fz = here / f"{stem}_selftest_summary.json", here / freeze_name
        if not sp.exists():
            selftests[stem] = {"present": False}
            continue
        st = json.loads(sp.read_text(encoding="utf-8"))
        same = None
        if fz.exists():
            frm = json.loads(fz.read_text(encoding="utf-8")).get("module_sha256") or {}
            same = bool(all(frm.get(k) == v for k, v in (st.get("module_sha256") or {}).items()))
        selftests[stem] = {"present": True, "sha256": G.sha256_file(sp), "marked_as_selftest": bool(st.get("is_selftest_not_the_frozen_run")),
                           "units_failed_to_run": st.get("units_failed_to_run", st.get("parents_failed_to_run")),
                           "span_guard_spec_is_the_frozen_one": bool(spec_p.exists() and st.get("span_guard_spec_sha256") == G.sha256_file(spec_p)),
                           "modules_equal_the_frozen_ones": same}

    ledger = []
    lp = here / "n9_batteries_ledger.jsonl"
    if lp.exists():
        ledger = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]

    files = {str(p.relative_to(here)).replace("\\", "/"): {"sha256": G.sha256_file(p), "bytes": p.stat().st_size, "role": _role(str(p.relative_to(here)).replace("\\", "/")), "mtime_utc": _utc(p.stat().st_mtime)}
             for p in here_files}
    manifest = {
        "schema_version": "gaal_round10_11_note009_manifest_v1",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": "Gaal (independent reviewer, Fellowship Note 009)",
        "scope": "DEVELOPMENT_ONLY: the three items Note 008 section 4 assigns (lifting battery, eight-cell rehearsal through the committed builder, span guard prototype and confirmation), the optional ribbed probe, a second design of the guard with its own confirmation, and one probe of my own (a real match under a tilted normal); no validation screen was executed and no frozen file was changed",
        "cloud_cu_spent": 0.0, "gpu_used": False, "fresh_validation_sources_spent": 0, "validation_screen_executed": False,
        "accelerator": "none: every run is pure Python on the CPU; the opt-in compiled kernels added to the repository after Note 007 were not built or used (no compiler toolchain on this machine)",
        "reserved_validation_roots_unused": {str(rr): True for rr in RESERVED_ROOTS},
        "reserved_root_enforcement": {
            "harness": "the spawners raise if the first reserved root appears in any position of an entropy tuple and refuse every root other than the two green-lit dev roots, which excludes the second reserved root; the arm module refuses both",
            "driver": "n9_run_batteries.py asserts that neither token appears in any argument it passes on",
            "row_file_scan": "every entropy tuple recorded in every row file of this directory was parsed when this manifest was written; none contains either reserved root",
            "script_scan": mentions,
        },
        "seed_policy": {"root_namespace_pairs_found_in_row_files": {k: PAIRS[k] for k in drawn}, "pairs_this_work_may_draw": PAIRS,
                        "evaluator_internal_streams": "the committed evaluator and scene builder seed their own operator and surrogate streams from constants inside src/; those do not begin with a dev root and cannot without editing src/ (the rehearsal summary lists their leading elements; none is a reserved root)"},
        "repository": {"head": head, "branch": branch, "branch_base": BRANCH_BASE, "head_is_the_branch_base": bool(head == BRANCH_BASE), "origin_main": origin_main,
                       "tracked_files_modified_and_uncommitted": tracked_changed, "src_and_tests_equal_the_branch_base": src_tests_equal_base,
                       "untracked_paths_count": len(untracked), "untracked_paths_outside_this_directory": sorted(u for u in untracked if "round10_11_note009/" not in u.replace("\\", "/"))[:40],
                       "upstream_villa_checkout_present": bool(villa.exists()),
                       "upstream_villa_head": "not available: external/villa is absent from this checkout, so SCROLL_ANATOMY.md was not consulted here; the scope of the oblique-structure hazard rests on Weaver's reading in Note 008",
                       "pinned_verifier_sha256_found": G.sha256_file(verifier)},
        "frozen_material_check": frozen,
        "span_guard": guard,
        "span_guard_second_design": guard2,
        "station_pair_line_prestated_on_run_e": prestated,
        "second_design_run_again_on_seen_worlds": seen_again,
        "arm_check_against_the_design_replay": arm_check,
        "selftests_before_the_freezes": selftests,
        "batteries": batteries,
        "runtime": RT, "world_primitives": PROV,
        "coordinate_free_check": {"repository_helper_passed_on": [str(d.relative_to(G.REPO_ROOT)).replace("\\", "/") for d in checked_dirs],
                                  "stricter_scan_of_every_text_file_here": "passed",
                                  "note_009_paste_message_and_index_scanned": [p.name for p in note_009 + paste_009] + ["FELLOWSHIP_INDEX.md"],
                                  "note_009_sha256": {p.name: G.sha256_file(p) for p in note_009}},
        "entropy_scan": entropy,
        "driver_ledger": ledger,
        "files_in_this_directory": files,
    }
    sha = G.write_json(here / MANIFEST_NAME, manifest)
    for d in checked_dirs:
        assert_round10_10_dir_coordinate_free(d)
    print(json.dumps({k: manifest[k] for k in ("generated_utc", "frozen_material_check", "span_guard", "span_guard_second_design", "arm_check_against_the_design_replay", "selftests_before_the_freezes", "batteries")}, indent=1)[:12000])
    print("pairs drawn", drawn)
    print(len(files), "files here |", MANIFEST_NAME, "sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
