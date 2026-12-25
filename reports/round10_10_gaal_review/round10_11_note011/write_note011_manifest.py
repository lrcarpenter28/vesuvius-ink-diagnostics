"""Writes `note011_manifest.json` for the Note 011 work (`0.00 CU`; development only; nothing here is validation).

Records SHA-256, size and role of every file of this directory and checks, at the moment of writing:

  * the verifier file is present and hashes to the pinned digest;
  * every file listed in the four earlier manifests of this review (first round, dev, pinned rerun, Note 009) is
    byte-identical to its recorded digest, nothing was added to those directories, the four manifests have the
    digests on record, and Fellowship Notes 005 (Weaver's), 006, 007, 008, 009 and 010 have the digests on record;
  * no tracked file of the repository is modified apart from the Fellowship index, and `src/`, `tests/`, `scripts/`
    and `crates/` equal the commit the branch started from;
  * the accelerator installed in the environment is the wheel committed in the repository, with the digest Note 010
    quotes, and every battery records the backend it resolved to;
  * Weaver's self-check passed, and its output was written, before the first run of this directory started, and it
    passed again when it was repeated after the last run;
  * the specification, the predictions register and the four design freezes carry file times within a minute of
    the times they record, so the file system does not show any of them rewritten since;
  * no entropy tuple recorded in any row file of this directory contains either reserved validation root, and the
    (root, namespace) pairs drawn are exactly the ones the design freezes name;
  * the third guard's specification was frozen before the equal-grid regression started, the regression passed its
    gate and ended before the first design freeze, and every freeze names that specification;
  * the register of predictions was written before either replay of seen worlds started and before every design
    freeze, and each design-notes file and each freeze carries its block of the register unchanged;
  * every design freeze was written before the first row of its battery, every module a freeze names still has the
    digest the freeze recorded, and each self-test ran on those same modules;
  * each replay of seen worlds compared against the frozen table that is on disk and found no differing cell;
  * every pair of tables compared between the accelerator and pure Python is byte-identical on disk, with ONE
    exception that is recorded and bounded instead of hidden: the ribbed replay of Run S part R, where the committed
    envelope assertion fires on one more row under the accelerator than in pure Python.  There the check is that the
    two tables differ in the eight named columns only (the assertion's message, its counters, and the verdict of
    `exp1010` as committed on that one row), that a second accelerator run is byte-identical to the first, and that
    the pure-Python run reproduces the frozen `dev14` rows;
  * the post hoc diagnosis of that exception replays the same three seen units and nothing else, reproduces both
    frozen Part R tables cell for cell, each of its steps read the file the step before it wrote, and its modules are
    unchanged since; its sweep on synthetic matrices read that same recording; and every count and bound that the
    results document, the note and the index quote from either is asserted against the file it comes from;
  * no script of this directory passes either reserved root to a generator (the tokens appear only in guards);
  * the repository helper's coordinate-free check passes on every directory touched, and a stricter scan of every
    text file here, of Note 011, of the index and of the paste message finds none of its tokens.

Nothing outside this directory is written.

    python -B -W error::RuntimeWarning write_note011_manifest.py
"""

from __future__ import annotations

import csv
import datetime as _dt
import importlib.metadata as _md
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
N9_DIR = REVIEW_DIR / "round10_11_note009"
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
NOTE009_MANIFEST_SHA256 = "36b32f0a378c4046de207b303f55e957e0a685d183a1c100d5744e3d0f1ca4ea"
NOTE_SHA256 = {
    "005_*weaver_to_gaal*.md": "91118d2c029bee1bee1df7bf2887bb2a23b4f4dc547e1e039250f99a09e22315",
    "006_*gaal*.md": "619976cbfe111881c44a46ac29988c3cabf49a995e57afbff5e943a25c0c8ec6",
    "007_*gaal*.md": "d602b9ca6a1b698192ed879bc1edfe601a74fd0509edc2c7b9258e25d921ef12",
    "008_*weaver_to_gaal*.md": "49dbd0f02c38a740233760434808eb9efe92d433a25b9a610a0457faaf3cc1cd",
    "009_*gaal*.md": "2956824939314366664679e4f9e59798ef0ac94e1bb2a8a14f16510b5ac066d1",
    "010_*weaver_to_gaal*.md": "06e9f4dae49c12a8314f52f66daa7fb3918eaf99d87d107ef5f74d3f06bcef86",
}
BRANCH_BASE = "c414d0f6d5c3308081f4d130bbf6aba2ef46471e"  # origin/main when the branch was cut (Note 010, the wheel and the committed covariance fallback)
WHEEL_REL = "crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"
WHEEL_SHA256_IN_NOTE_010 = "dee29439f08a6da33faaac26fd4fb73a52c46870be4c1eeca24388e44346d116"
SPEC_V3_SHA256 = "de76ccc920c27543b96d13cc1cc75d4554b769301e66d299f8b3e8f9d1734054"
RESERVED_ROOTS = (int(C.RESERVED_VALIDATION_ROOT), 1070000 + 10000)
# The five tokens the repository helper forbids, assembled from fragments so that no file here contains one.
FORBIDDEN = ("s3" + "://", "vesuvius-challenge" + "-open-data", "vol_origin" + "_zyx", "global" + "_zyx", "valid" + "_origins")
MANIFEST_NAME = "note011_manifest.json"
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".log", ".out"}
# (root, namespace) pairs a row file of this directory may carry, and what each is.
PAIRS = {
    "1069600|10696119": "fresh: Run F, the confirmation battery of the third guard",
    "1069600|10696120": "fresh: Run P, the curved-chart probe of the station-pair line",
    "1069600|10696121": "fresh: Run S part W, the faint family at standard and at weak contrast",
    "1069700|10697003": "fresh: Run H, first replicate of the committed 24 x 8 schedule",
    "1069700|10697004": "fresh: Run H, second replicate of the committed 24 x 8 schedule",
    "1069600|10696117": "replay of worlds already seen (Run E of Note 009): accelerator parity and the equal-grid regression gate",
    "1069600|10696114": "replay of worlds already seen (Run A of Note 009)",
    "1069700|10697002": "replay of parents already seen (Run B of Note 009)",
    "1069600|10696112": "replay of worlds already seen (dev14, ribbed family): Run S part R, and the post hoc diagnosis of the backend difference on the same three units",
    "1069600|10696105": "self-test namespace (code-path checks; not evidence)",
}
BATTERIES = {  # stem -> (design freeze, design notes, block of the register, pairs the frozen run draws)
    "n11_x13c_confirmation": ("n11_x13c_confirm_design_freeze.json", "n11_x13c_confirm_design_notes.json", "run_F_x13c_confirmation", {"1069600|10696119"}),
    "n11_rehearsal_x13c_committed_builder": ("n11_rehearsal_x13c_design_freeze.json", "n11_rehearsal_x13c_design_notes.json", "run_H_rehearsal_committed_builder", {"1069700|10697003", "1069700|10697004"}),
    "n11_pair_line_probe": ("n11_pair_line_probe_design_freeze.json", "n11_pair_line_probe_design_notes.json", "run_P_pair_line_probe", {"1069600|10696120"}),
    "n11_faint_weak_scope_check_partW": ("n11_faint_weak_scope_design_freeze.json", "n11_faint_weak_scope_design_notes.json", "run_S_faint_and_weak_texture", {"1069600|10696121"}),
}
BACKEND_PAIRS = (  # tables written by the same code on the accelerator and in pure Python
    ("n11_accel_parity_on_run_e_rows_auto.csv", "n11_accel_parity_on_run_e_rows_python.csv"),
    ("n11_x13c_confirmation_selftest_rows.csv", "n11_x13c_confirmation_selftest_py_rows.csv"),
    ("n11_pair_line_probe_selftest_rows.csv", "n11_pair_line_probe_selftest_py_rows.csv"),
    ("n11_faint_weak_scope_check_partW_selftest_rows.csv", "n11_faint_weak_scope_check_partW_selftest_py_rows.csv"),
)
# Run S part R is the one comparison in which the two backends do NOT write the same table.  What is allowed to differ:
PART_R = {"rust": "n11_faint_weak_scope_check_partR", "python": "n11_faint_weak_scope_check_partR_py", "rust_repeated": "n11_faint_weak_scope_check_partR_again"}
PART_R_LABEL, PART_R_REPEAT_LABEL = "runS_partR_rust_vs_python", "runS_partR_rust_repeated"
PART_R_MESSAGE_COLUMNS = {"c11_last_message", "evaluator_exception"}  # the assertion's text, which prints an eigenvalue to 17 digits
PART_R_FLIP_COLUMNS = {"c11_committed_raised_n", "c11_fallback_used_n", "psd_committed_raised_n", "psd_fallback_used_n", "exp1010_verdict", "exp1010_reason"}  # only on the row where one backend raises and the other does not

ROLES = {
    "gaal14_lag_uv.py": "layer x13c: the frozen arm, unchanged, plus the lag test read in the physical coordinates of the two charts; installed in-process, nothing in the frozen modules or in src/ is edited",
    "n11_write_span_guard_v3_spec.py": "writes the frozen specification of the chart-lag test",
    "n11_span_guard_v3_spec.json": "the frozen specification of the chart-lag test (third design of the span guard)",
    "gaal14_arm.py": "adapter: every layer's columns from one call, the committed covariance fallback of round10_11_registration as the arm's hook, and the accelerator as a context manager around row evaluation",
    "gaal14_scenes.py": "curved scenes with charts laid out at exact nominal pitch (Note 010 Decision 17.2), oblique shared structure, tilted-normal real shifts and shift-beside-static mixtures; shared by Runs F and P",
    "gaal14_pairline.py": "the outer-station-pair line (lag against separation) read in chart coordinates, along the normals and along the depth axis",
    "n11_accel_parity_on_run_e.py": "accelerator against pure Python on seven units of Run E (already seen), every frozen column",
    "n11_accel_parity_on_run_e.json": "result of that comparison",
    "n11_accel_parity_on_run_e_rows_auto.csv": "rows of that comparison under the accelerator (worlds of Run E, already seen)",
    "n11_accel_parity_on_run_e_rows_python.csv": "rows of that comparison in pure Python (worlds of Run E, already seen)",
    "n11_x13c_equal_grid_regression.py": "the equal-grid regression gate of Note 010 Decision 14: x13c against x13b on all 48 units of Run E (already seen); no new entropy",
    "n11_x13c_equal_grid_regression.json": "result of the gate",
    "n11_x13c_equal_grid_regression_rows.csv": "rows of the gate (worlds of Run E, already seen)",
    "n11_seen_worlds_parity_and_x13c.py": "replays of seen worlds under the accelerator with layer x13c beside x13b: part A, seven worlds of Run A; part B, the 24 parents of Run B",
    "n11_seen_worlds_parity_and_x13c_partA.json": "result of part A",
    "n11_seen_worlds_parity_and_x13c_partA_rows.csv": "rows of part A (worlds of Run A, already seen)",
    "n11_seen_worlds_parity_and_x13c_partB.json": "result of part B",
    "n11_seen_worlds_parity_and_x13c_partB_rows.csv": "rows of part B (parents of Run B, already seen)",
    "n11_predictions_written_first.json": "my numeric predictions for the four batteries, written before either replay and before every freeze",
    "n11_write_design_notes.py": "writes each battery's design notes: its block of the register, and what the rows already seen showed before the freeze",
    "n11_compare_backend_rows.py": "compares two row tables cell by cell and appends the result to n11_backend_parity.json",
    "n11_backend_parity.json": "every accelerator-against-Python comparison of a table written by this note's own code",
    "n11_x13c_confirmation.py": "Run F: confirmation battery of the third guard on curved and unequal-grid scenes (namespace 10696119), bars F1 to F4",
    "n11_x13c_confirm_design_notes.json": "Run F: predictions and what had been seen, written before the freeze",
    "n11_x13c_confirm_design_freeze.json": "design freeze of Run F, written before its namespace was drawn",
    "n11_rehearsal_x13c_committed_builder.py": "Run H: two fresh replicates of the committed 24 x 8 schedule through the committed scene builder (dev root 1069700, namespaces 10697003 and 10697004), bars H1 to H3",
    "n11_rehearsal_x13c_design_notes.json": "Run H: predictions and what had been seen, written before the freeze",
    "n11_rehearsal_x13c_design_freeze.json": "design freeze of Run H, written before its namespaces were drawn",
    "n11_pair_line_probe.py": "Run P: bounded exploratory probe of the station-pair line on curved and unequal-grid charts (namespace 10696120); predictions, no bar, tunes nothing",
    "n11_pair_line_probe_design_notes.json": "Run P: predictions and what had been seen, written before the freeze",
    "n11_pair_line_probe_design_freeze.json": "design freeze of Run P, written before its namespace was drawn",
    "n11_faint_weak_scope_check.py": "Run S: the faint family at the two ends of its standard range and at the benchmark's weak setting through the committed Round 10.11 entry point (part W, namespace 10696121), and a replay of dev14's ribbed rows on which the committed bound raises (part R)",
    "n11_faint_weak_scope_design_notes.json": "Run S: predictions and what had been seen, written before the freeze",
    "n11_faint_weak_scope_design_freeze.json": "design freeze of Run S part W, written before its namespace was drawn",
    "n11_lag_ratio_reader.py": "descriptive reader: the larger chart-lag ratio on genuine-shift material across this note's row tables; written after the self-tests and before the scope check drew anything; no bar",
    "n11_lag_ratio_reader.json": "output of that reader on the frozen runs",
    "n11_lag_ratio_reader_selftest.json": "output of that reader on the self-test tables; not evidence",
    "n11_validation_design_v2.py": "the 64-parent validation design, version 2, on paper only: draws nothing, instantiates no generator",
    "n11_validation_design_v2_paper_only.json": "that design: cells, schedules, balance audits, exact-pitch chart layout, scoring, stop rules, open decisions",
    "n11_posthoc_tabulations.py": "descriptive tabulations on the row tables, read after the runs: no bar, nothing pre-registered",
    "n11_posthoc_tabulations.json": "output of those tabulations; every number in it describes rows that had been seen",
    "n11_posthoc_tabulations_selftest.json": "output of those tabulations on the self-test tables; not evidence",
    "n11_posthoc_lag_ratio_noise_scan.py": "post hoc diagnostic on ONE seen world (the self-test world of Run S, self-test namespace): the chart-lag ratio of a real shift against the voxel noise; no new entropy, no bar",
    "n11_posthoc_lag_ratio_noise_scan.json": "output of that diagnostic; a description of one seen world",
    "n11_posthoc_lag_ratio_noise_scan_rows.csv": "rows of that diagnostic (self-test namespace, world 1110, one noise draw at several amplitudes)",
    "n11_weaver_checks.json": "what Weaver's own verification steps returned on this machine (parity script, the two test files)",
    "n11_record_weaver_checks.py": "runs Weaver's parity script and the two test files again and records them beside the saved first run",
    "n11_tilt_band_reading.py": "post hoc reader: from what tilt the lag-ratio rule abstains on a real shift (first-order arithmetic, the frozen rows of Probe T of Note 009, the tilted rows of Run P); no bar",
    "n11_tilt_band_reading.json": "output of that reader on the frozen runs",
    "n11_tilt_band_reading_selftest.json": "output of that reader with Run P's self-test rows in place of Run P; not evidence",
    "n11_posthoc_note_tables.py": "post hoc tables quoted in the results document that no battery summary holds (Run F by pitch and noise on the tilted geometry, Run H by replicate and cell, Run P by geometry and beside a static field, Run S by condition, the two forms of the gate statistic, and how the lag test removes a decision in each run and in the frozen rows of Run E and Probe T of Note 009, which it only reads); written after the runs; no bar",
    "n11_posthoc_note_tables.json": "output of those tables; every number in it describes rows that had been seen",
    "n11_posthoc_backend_difference.py": ("post hoc diagnosis of the one row on which the two backends differ (the three ribbed units of dev14 that Run S part R replays; no new entropy, no bar): records what each backend hands "
                                          "the committed envelope, tests on the recorded matrices whether the committed assertion is decided by rounding, compares the whole record of the entry point between the backends "
                                          "under three rules for a singular input, and switches the accelerated functions on one at a time"),
    "n11_posthoc_backend_difference_calls.json": "that diagnosis, step 1: per row and backend the entry point's fields and the two matrices of every call of the committed envelope, to the last digit; one thread against eight",
    "n11_posthoc_backend_difference_envelope.json": "that diagnosis, step 2 (pure Python on the recorded matrices): singular inputs, the committed assertion under relabelling and under last-place changes, the two bounds compared",
    "n11_posthoc_backend_difference_branch.json": "that diagnosis, step 3: the whole record of the committed entry point on all 90 rows, pure Python against the accelerator, under three rules for a singular input",
    "n11_posthoc_backend_difference_toggle.json": "that diagnosis, step 4: each function the accelerator rebinds switched on alone and off alone, on two rows of one seen world",
    "n11_posthoc_envelope_conditioning_sweep.py": ("post hoc, pure Python on SYNTHETIC matrices built from the recorded ones (no world, no new entropy, no bar): the smallest eigenvalue of the first matrix is set to a chosen fraction "
                                                   "of the largest and the quantity the committed assertion tests is evaluated in all 720 orders of the fit parameters, to find from which conditioning on the assertion is decided by rounding"),
    "n11_posthoc_envelope_conditioning_sweep.json": "its output: per ratio the evaluations that fire, the calls on which the orders disagree, and the lowest tested quantity against the tolerance",
    "write_note011_manifest.py": "this manifest writer",
    "NOTE011_RESULTS.md": "the written return that Fellowship Note 011 summarises",
}
STEMS = (("n11_x13c_confirmation", "Run F"), ("n11_rehearsal_x13c_committed_builder", "Run H"), ("n11_pair_line_probe", "Run P"), ("n11_faint_weak_scope_check_partW", "Run S part W"),
         ("n11_faint_weak_scope_check_partR", "Run S part R"))


def _role(rel: str) -> str:
    if rel in ROLES:
        return ROLES[rel]
    for stem, what in STEMS:
        if rel.startswith(stem + "_selftest"):
            return f"{what} self-test on the self-test namespace, run before the freeze (the files tagged py are the same rows in pure Python); a code-path check, not evidence"
        if rel == stem + "_rows.csv":
            return f"{what}: every row of the frozen run"
        if rel == stem + "_summary.json":
            return f"{what}: the endpoints of the frozen run, scored by the script that the freeze names"
        if rel in (stem + "_py_rows.csv", stem + "_py_summary.json"):
            return f"{what}: the same rows in pure Python, for the backend comparison"
        if rel in (stem + "_again_rows.csv", stem + "_again_summary.json"):
            return f"{what}: a second run under the accelerator, to see whether the accelerator repeats itself exactly (it does)"
    if rel.endswith(".log"):
        return "console output"
    return "file of the Note 011 work"


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(G.REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout.rstrip()


def _utc(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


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
        seeded = [h for h in hit if re.search(r"SeedSequence\s*\(|default_rng\s*\(|spawn_(dev|gaal|role)_rngs\s*\(", h[1])]
        if hit:
            out[p.name] = {"lines_mentioning_a_reserved_root": len(hit), "of_which_construct_a_generator": len(seeded)}
        assert not seeded, f"a reserved root is passed to a generator in {p.name}: {seeded}"
    return out


def _check_listed(base: Path, listed: dict[str, Any]) -> list[str]:
    return [n for n, rec in listed.items() if (not (base / n).exists()) or G.sha256_file(base / n) != rec["sha256"]]


def _module_changed(mods: dict[str, str]) -> list[str]:
    """A module named by a freeze may live here or in one of the frozen directories; it is unchanged if one of the
    files of that name still has the recorded digest."""
    changed = []
    for name, want in mods.items():
        found = [d / name for d in (HERE, N9_DIR, DEV_DIR, PINNED_DIR, REVIEW_DIR) if (d / name).exists()]
        if not found or not any(G.sha256_file(p) == want for p in found):
            changed.append(name)
    return changed


def main() -> int:
    here = HERE
    fellowship = G.REPO_ROOT / "scratch" / "fellowship"
    sub_dirs = sorted(d for d in here.iterdir() if d.is_dir() and d.name != "__pycache__")
    pinned_subs = sorted(d for d in PINNED_DIR.iterdir() if d.is_dir() and d.name != "__pycache__")
    checked_dirs = [here, *sub_dirs, N9_DIR, PINNED_DIR, *pinned_subs, DEV_DIR, REVIEW_DIR, fellowship]
    for d in checked_dirs:
        assert_round10_10_dir_coordinate_free(d)
    helper_src = inspect.getsource(assert_round10_10_dir_coordinate_free)
    assert all(repr(t)[1:-1] in helper_src for t in FORBIDDEN), "token list out of step with the repository helper"

    here_files = sorted(p for p in here.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != MANIFEST_NAME)
    assert not sub_dirs, f"a parts directory is left over (a battery did not finish cleanly): {[d.name for d in sub_dirs]}"
    cache_dirs = sorted(str(p.relative_to(G.REPO_ROOT)).replace("\\", "/") for base in (REVIEW_DIR, G.REPO_ROOT / "src", G.REPO_ROOT / "tests", G.REPO_ROOT / "scripts") for p in base.rglob("__pycache__"))
    assert not cache_dirs, f"bytecode directories were left behind: {cache_dirs}"
    hits = _scan_tokens(here_files)
    assert not hits, f"forbidden token(s) present: {hits}"
    note_011 = sorted(fellowship.glob("011_*gaal*.md"))
    paste_011 = sorted(fellowship.glob("PASTE_PROMPT_FOR_WEAVER_FROM_GAAL_NOTE_011*.txt"))
    note_hits = _scan_tokens(note_011 + paste_011 + [fellowship / "FELLOWSHIP_INDEX.md"])
    assert not note_hits, f"forbidden token(s) in Note 011, the paste message or the index: {note_hits}"

    # ----- frozen material -----
    verifier = G.REPO_ROOT / "scratch" / "coscientist_round10_3_local_registration_launch" / "Round_10_3_Local_Registration_Co_Scientist" / "Return" / "ct_alignment_verifier.py"
    assert verifier.exists() and G.sha256_file(verifier) == PINNED_VERIFIER_SHA256, "verifier missing or not the pinned file"
    assert not bool(PROV.get("is_standin", True)), "the harness did not load the pinned verifier"
    fr_manifest, dv_manifest, pn_manifest, n9_manifest = _load(REVIEW_DIR / "audit_manifest.json"), _load(DEV_DIR / "dev_manifest.json"), _load(PINNED_DIR / "pinned_manifest.json"), _load(N9_DIR / "note009_manifest.json")
    fr_changed = _check_listed(REVIEW_DIR, fr_manifest["files"])
    dv_changed = _check_listed(DEV_DIR, dv_manifest["files"])
    pn_changed = _check_listed(PINNED_DIR, pn_manifest["files_in_this_directory"])
    pn_dev_changed = _check_listed(DEV_DIR, pn_manifest["pinned_files_written_into_the_dev_directory"])
    n9_changed = _check_listed(N9_DIR, n9_manifest["files_in_this_directory"])
    fr_added = sorted(p.name for p in REVIEW_DIR.iterdir() if p.is_file() and p.name not in fr_manifest["files"] and p.name != "audit_manifest.json")
    dv_added = sorted(p.name for p in DEV_DIR.iterdir() if p.is_file() and p.name not in dv_manifest["files"] and p.name not in pn_manifest["pinned_files_written_into_the_dev_directory"] and p.name != "dev_manifest.json")
    pn_added = sorted(str(p.relative_to(PINNED_DIR)).replace("\\", "/") for p in PINNED_DIR.rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts and str(p.relative_to(PINNED_DIR)).replace("\\", "/") not in pn_manifest["files_in_this_directory"] and p.name != "pinned_manifest.json")
    n9_added = sorted(str(p.relative_to(N9_DIR)).replace("\\", "/") for p in N9_DIR.rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts and str(p.relative_to(N9_DIR)).replace("\\", "/") not in n9_manifest["files_in_this_directory"] and p.name != "note009_manifest.json")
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
        "note009_manifest_sha256": G.sha256_file(N9_DIR / "note009_manifest.json"), "note009_files_checked": len(n9_manifest["files_in_this_directory"]), "note009_files_changed": n9_changed, "note009_files_added_since": n9_added,
        "fellowship_notes": notes,
    }
    assert not (fr_changed or dv_changed or pn_changed or pn_dev_changed or n9_changed), f"a frozen file changed: {fr_changed + dv_changed + pn_changed + pn_dev_changed + n9_changed}"
    assert not (fr_added or dv_added or pn_added or n9_added), f"a file was added to a frozen directory: {fr_added + dv_added + pn_added + n9_added}"
    assert (frozen["first_round_audit_manifest_sha256"] == FIRST_ROUND_MANIFEST_SHA256 and frozen["dev_manifest_sha256"] == DEV_MANIFEST_SHA256 and frozen["pinned_manifest_sha256"] == PINNED_MANIFEST_SHA256
            and frozen["note009_manifest_sha256"] == NOTE009_MANIFEST_SHA256), "an earlier manifest changed"

    # ----- repository -----
    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    tracked_changed = sorted(ln[3:].strip() for ln in _git("status", "--porcelain", "--untracked-files=no").splitlines() if ln.strip())
    untracked = [ln[3:] for ln in _git("status", "--porcelain", "--untracked-files=all").splitlines() if ln.startswith("??")]
    code_equal_base = bool(subprocess.run(["git", "-C", str(G.REPO_ROOT), "diff", "--quiet", BRANCH_BASE, "--", "src", "tests", "scripts", "crates"], capture_output=True).returncode == 0)
    try:
        origin_main = _git("rev-parse", "origin/main")
    except Exception:  # noqa: BLE001
        origin_main = None
    villa = G.REPO_ROOT / "external" / "villa"
    index_only = [t for t in tracked_changed if t.replace("\\", "/") != "scratch/fellowship/FELLOWSHIP_INDEX.md"]
    assert not index_only, f"a tracked file other than the Fellowship index is modified: {index_only}"
    assert code_equal_base, "src/, tests/, scripts/ or crates/ differ from the commit the branch started from"
    # The index is append-only: against the branch base every changed line must be an added one.
    numstat = _git("diff", "--numstat", BRANCH_BASE, "--", "scratch/fellowship/FELLOWSHIP_INDEX.md").split()
    index_lines_added, index_lines_removed = (int(numstat[0]), int(numstat[1])) if len(numstat) >= 2 else (0, 0)
    assert index_lines_removed == 0, f"the Fellowship index lost or changed {index_lines_removed} line(s); it is append-only"

    # ----- the accelerator -----
    wheel = G.REPO_ROOT / WHEEL_REL
    dist = _md.distribution("vesuvius-fast")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    import vesuvius_fast  # noqa: PLC0415

    pyd = sorted(Path(vesuvius_fast.__file__).resolve().parent.glob("*.pyd"))
    accel = {
        "package": "vesuvius-fast", "version_installed": dist.version, "wheel": WHEEL_REL, "wheel_sha256": G.sha256_file(wheel), "wheel_sha256_is_the_one_note_010_quotes": bool(G.sha256_file(wheel) == WHEEL_SHA256_IN_NOTE_010),
        "installed_from_the_committed_wheel": bool(str(direct.get("url", "")).replace("\\", "/").endswith(WHEEL_REL)),
        "compiled_module_sha256": {p.name: G.sha256_file(p) for p in pyd},
        "built_from_the_committed_rust_source": "NOT VERIFIED: no Rust toolchain was installed here; the wheel was taken as committed",
        "device": "CPU only; this code has no GPU path", "opt_in": "used only inside gaal14_arm.accelerated(...), around row evaluation",
        "what_it_rebinds": "several r10 hot paths of the committed registration modules and the verifier's two-dimensional texture generator",
    }
    assert accel["wheel_sha256_is_the_one_note_010_quotes"] and accel["installed_from_the_committed_wheel"], f"the accelerator is not the committed wheel: {accel}"

    # ----- entropy -----
    entropy = _entropy_scan(sorted(here.glob("*.csv")))
    drawn = sorted({k for rec in entropy.values() for k in rec.get("root_namespace_pairs", {})})
    assert all(k in PAIRS for k in drawn), f"entropy outside the namespaces this work names: {[k for k in drawn if k not in PAIRS]}"
    mentions = _reserved_root_mentions(sorted(here.glob("*.py")))

    # ----- the third guard: frozen, then the regression gate, then the freezes -----
    spec_p, reg_p = here / "n11_span_guard_v3_spec.json", here / "n11_x13c_equal_grid_regression.json"
    spec, reg = _load(spec_p), _load(reg_p)
    register_p = here / "n11_predictions_written_first.json"
    register = _load(register_p)

    # ----- freezes before rows, modules unchanged since, predictions unchanged -----
    batteries: dict[str, Any] = {}
    for stem, (freeze_name, notes_name, block, pairs) in BATTERIES.items():
        fz, rows_p, sum_p, nt = here / freeze_name, here / f"{stem}_rows.csv", here / f"{stem}_summary.json", here / notes_name
        assert fz.exists() and rows_p.exists() and sum_p.exists() and nt.exists(), f"{stem}: freeze, notes, rows or summary missing"
        fr, sm, nd = _load(fz), _load(sum_p), _load(nt)
        led = sm.get("ledger") or {}
        changed = _module_changed(fr.get("module_sha256") or {})
        pairs_here = (entropy.get(f"{stem}_rows.csv") or {}).get("root_namespace_pairs") or {}
        rec = {
            "design_freeze": freeze_name, "freeze_sha256": G.sha256_file(fz), "frozen_utc": fr.get("frozen_utc"), "modules_named_by_the_freeze": len(fr.get("module_sha256") or {}), "modules_changed_since_the_freeze": changed,
            "freeze_names_the_third_guard_spec": bool(fr.get("span_guard_v3_spec_sha256") == G.sha256_file(spec_p)),
            "predictions_in_the_freeze_equal_the_register": bool(fr.get("predictions_written_before_the_draw") == register[block]),
            "predictions_in_the_notes_equal_the_register": bool(nd.get("predictions") == register[block]),
            "notes_sha256": G.sha256_file(nt), "notes_written_utc": nd.get("written_utc"), "notes_written_before_the_freeze": bool(nd.get("written_utc") and nd["written_utc"] <= fr["frozen_utc"]),
            "summary_sha256": G.sha256_file(sum_p), "summary_names_this_freeze": bool(sm.get("design_freeze_sha256") == G.sha256_file(fz)),
            "rows_csv_sha256_matches_the_summary": bool(sm.get("rows_csv_sha256") == G.sha256_file(rows_p)),
            "run_started_utc": led.get("started_utc"), "run_ended_utc": led.get("ended_utc"), "workers": led.get("workers"), "elapsed_s": led.get("elapsed_s_this_invocation"),
            "units_reused_from_an_interrupted_invocation": led.get("units_reused_from_an_interrupted_invocation"),
            "freeze_written_before_the_run_started": bool(fr.get("frozen_utc") and led.get("started_utc") and fr["frozen_utc"] <= led["started_utc"]),
            "units_failed_to_run": sm.get("units_failed_to_run", sm.get("parents_failed_to_run")), "accel_backend": sm.get("accel_backend"), "n_rows": sm.get("n_rows"),
            "root_namespace_pairs_in_rows": pairs_here, "register_block": block,
        }
        assert not changed, f"{stem}: a module changed after the freeze: {changed}"
        assert rec["units_failed_to_run"] == [], f"{stem}: units failed to run: {rec['units_failed_to_run']}"
        assert rec["summary_names_this_freeze"] and rec["rows_csv_sha256_matches_the_summary"] and rec["freeze_written_before_the_run_started"], f"{stem}: provenance check failed: {rec}"
        assert rec["freeze_names_the_third_guard_spec"] and rec["predictions_in_the_freeze_equal_the_register"] and rec["predictions_in_the_notes_equal_the_register"] and rec["notes_written_before_the_freeze"], f"{stem}: {rec}"
        assert set(pairs_here) == pairs, f"{stem}: rows carry {sorted(pairs_here)}, the freeze names {sorted(pairs)}"
        assert rec["accel_backend"] == ["rust"], f"{stem}: backend {rec['accel_backend']}"
        batteries[stem] = rec
    first_freeze = min(b["frozen_utc"] for b in batteries.values())

    replays: dict[str, Any] = {}
    for name, frozen_dir in (("n11_seen_worlds_parity_and_x13c_partA.json", N9_DIR), ("n11_seen_worlds_parity_and_x13c_partB.json", N9_DIR)):
        jd = _load(here / name)
        chk = jd["frozen_columns_against_the_frozen_table"]
        replays[name] = {
            "sha256": G.sha256_file(here / name), "units": jd["units"], "units_failed": jd["units_failed"], "rows": jd["rows"], "ledger": jd["ledger"], "resolved_backend": jd["resolved_backend"],
            "fresh_entropy_drawn": jd["fresh_entropy_drawn"], "frozen_table": chk["frozen_table"], "frozen_table_is_the_file_on_disk": bool(chk["frozen_table_sha256"] == G.sha256_file(frozen_dir / chk["frozen_table"])),
            "cells_compared": chk["cells_compared"], "cells_that_differ": chk["cells_that_differ"], "rows_file_is_the_one_on_disk": bool(jd["rows_csv_sha256"] == G.sha256_file(here / jd["rows_csv"])),
            "names_the_third_guard_spec": bool(jd["span_guard_v3_spec_sha256"] == G.sha256_file(spec_p)), "modules_changed_since": _module_changed(jd.get("module_sha256") or {}),
            "started_after_the_register_was_written": bool(register["written_utc"] <= jd["ledger"]["started_utc"]), "ended_before_the_first_design_freeze": bool(jd["ledger"]["ended_utc"] <= first_freeze),
        }
        r = replays[name]
        assert r["cells_that_differ"] == 0 and r["units_failed"] == [] and r["fresh_entropy_drawn"] is False and r["frozen_table_is_the_file_on_disk"] and r["rows_file_is_the_one_on_disk"], f"{name}: {r}"
        assert r["names_the_third_guard_spec"] and not r["modules_changed_since"] and r["started_after_the_register_was_written"] and r["ended_before_the_first_design_freeze"], f"{name}: {r}"

    r0 = reg["R0_frozen_columns_against_the_frozen_table"]
    guard = {
        "spec_sha256": G.sha256_file(spec_p), "frozen_utc": spec["frozen_utc"], "tests": spec["tests"], "module": spec["module"], "module_unchanged_since_the_spec": bool(spec["module_sha256"] == G.sha256_file(here / spec["module"])),
        "regression": {"sha256": G.sha256_file(reg_p), "gate_passed": reg["GATE_passed"], "is_a_preview_on_a_subset": reg["is_a_preview_on_a_subset_not_the_gate"], "units": reg["units"], "units_failed": reg["units_failed"], "rows": reg["rows"],
                       "ledger": reg["ledger"], "resolved_backend": reg["resolved_backend"], "fresh_entropy_drawn": reg["fresh_entropy_drawn"], "frozen_cells_compared": r0["cells_compared"], "frozen_cells_that_differ": r0["cells_that_differ"],
                       "rows_whose_verdict_differs": reg["R1_verdicts"]["rows_whose_verdict_differs"], "frozen_table_is_the_file_on_disk": bool(reg["frozen_rows_csv_sha256"] == G.sha256_file(N9_DIR / "n9_span_guard_v2_confirmation_rows.csv")),
                       "rows_file_is_the_one_on_disk": bool(reg["rows_csv_sha256"] == G.sha256_file(here / reg["rows_csv"])), "names_this_spec": bool(reg["span_guard_v3_spec_sha256"] == G.sha256_file(spec_p)),
                       "modules_changed_since": _module_changed(reg.get("module_sha256") or {})},
        "spec_frozen_before_the_regression_started": bool(spec["frozen_utc"] <= reg["ledger"]["started_utc"]),
        "regression_ended_before_the_first_design_freeze": bool(reg["ledger"]["ended_utc"] <= first_freeze),
        "first_design_freeze_utc": first_freeze,
    }
    g = guard["regression"]
    assert guard["spec_sha256"] == SPEC_V3_SHA256 and guard["module_unchanged_since_the_spec"] and guard["spec_frozen_before_the_regression_started"] and guard["regression_ended_before_the_first_design_freeze"], f"third guard: {guard}"
    assert g["gate_passed"] is True and g["is_a_preview_on_a_subset"] is False and g["units"] == 48 and g["units_failed"] == [] and g["frozen_cells_that_differ"] == 0 and g["rows_whose_verdict_differs"] == 0, f"regression: {g}"
    assert g["frozen_table_is_the_file_on_disk"] and g["rows_file_is_the_one_on_disk"] and g["names_this_spec"] and not g["modules_changed_since"] and g["fresh_entropy_drawn"] is False, f"regression: {g}"

    predictions = {
        "register_sha256": G.sha256_file(register_p), "written_utc": register["written_utc"],
        "written_before_both_replays_started": bool(all(r["started_after_the_register_was_written"] for r in replays.values())),
        "written_before_every_design_freeze": bool(register["written_utc"] <= first_freeze),
        "written_while_the_regression_was_running": bool(reg["ledger"]["started_utc"] <= register["written_utc"] <= reg["ledger"]["ended_utc"]),
        "every_freeze_and_every_notes_file_carries_its_block_unchanged": bool(all(b["predictions_in_the_freeze_equal_the_register"] and b["predictions_in_the_notes_equal_the_register"] for b in batteries.values())),
    }
    assert predictions["written_before_both_replays_started"] and predictions["written_before_every_design_freeze"] and predictions["every_freeze_and_every_notes_file_carries_its_block_unchanged"], f"predictions: {predictions}"

    # ----- write-once files: the file system agrees with the times they record -----
    def _epoch(stamp: str) -> float:
        return _dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc).timestamp()

    write_once: dict[str, Any] = {}
    for wp, stamp in [(spec_p, spec["frozen_utc"]), (register_p, register["written_utc"])] + [(here / fz, _load(here / fz)["frozen_utc"]) for fz, _n, _b, _p in BATTERIES.values()]:
        gap = round(wp.stat().st_mtime - _epoch(stamp), 1)
        write_once[wp.name] = {"time_recorded_in_the_file": stamp, "file_time_utc": _utc(wp.stat().st_mtime), "file_time_minus_recorded_s": gap, "within_a_minute": bool(abs(gap) <= 60.0)}
    assert all(v["within_a_minute"] for v in write_once.values()), f"a write-once file carries a file time away from the time it records: {write_once}"

    # ----- the self-tests were run on the modules that were then frozen -----
    selftests: dict[str, Any] = {}
    for stem, (freeze_name, _n, _b, _p) in BATTERIES.items():
        sp = here / f"{stem}_selftest_summary.json"
        st, frm = _load(sp), _load(here / freeze_name).get("module_sha256") or {}
        selftests[stem] = {"sha256": G.sha256_file(sp), "marked_as_selftest": bool(st.get("is_selftest_not_the_frozen_run")), "units_failed_to_run": st.get("units_failed_to_run", st.get("parents_failed_to_run")),
                           "rows": st.get("n_rows"), "ledger": st.get("ledger"), "modules_equal_the_frozen_ones": bool(all(frm.get(k) == v for k, v in (st.get("module_sha256") or {}).items())),
                           "ended_before_the_freeze": bool((st.get("ledger") or {}).get("ended_utc", "9") <= _load(here / freeze_name)["frozen_utc"])}
        assert selftests[stem]["marked_as_selftest"] and selftests[stem]["units_failed_to_run"] == [] and selftests[stem]["modules_equal_the_frozen_ones"] and selftests[stem]["ended_before_the_freeze"], f"{stem} self-test: {selftests[stem]}"

    # ----- accelerator against pure Python -----
    backend_pairs = {}
    for a, b in BACKEND_PAIRS:
        pa, pb = here / a, here / b
        assert pa.exists() and pb.exists(), f"a table of the backend comparison is missing: {a}, {b}"
        backend_pairs[f"{a} | {b}"] = {"sha256_a": G.sha256_file(pa), "sha256_b": G.sha256_file(pb), "byte_identical": bool(G.sha256_file(pa) == G.sha256_file(pb)), "bytes": pa.stat().st_size}
        assert backend_pairs[f"{a} | {b}"]["byte_identical"], f"the two backends wrote different tables: {a}, {b}"
    bp = _load(here / "n11_backend_parity.json")
    ap = _load(here / "n11_accel_parity_on_run_e.json")
    backend = {"tables_byte_identical_on_disk": backend_pairs,
               "comparisons_recorded": {r["label"]: {k: r[k] for k in ("rows_compared", "cells_compared", "cells_differing", "files_byte_identical")} for r in bp["records"]},
               "run_e_units": {"units": ap["units"], "cells_compared": ap["by_backend"]["auto"]["cells_compared"], "cells_that_differ": ap["by_backend"]["auto"]["cells_that_differ"], "speed": ap["speed"]},
               "frozen_rows_reproduced_under_the_accelerator": {"run_e_all_48_units": g["frozen_cells_compared"], "run_a_seven_worlds": replays["n11_seen_worlds_parity_and_x13c_partA.json"]["cells_compared"],
                                                                "run_b_24_parents": replays["n11_seen_worlds_parity_and_x13c_partB.json"]["cells_compared"], "cells_that_differ_in_all_three": 0}}
    assert all(v["cells_differing"] == 0 for k, v in backend["comparisons_recorded"].items() if k != PART_R_LABEL) and backend["run_e_units"]["cells_that_differ"] == 0

    # ----- Run S part R: the one place where the two backends differ -----
    def _rows(stem: str) -> dict[tuple, dict[str, str]]:
        with (here / f"{stem}_rows.csv").open(encoding="utf-8", newline="") as fh:
            return {tuple(r[k] for k in ("world", "material", "offset_label", "direction")): r for r in csv.DictReader(fh)}

    pr_sum = {k: _load(here / f"{stem}_summary.json") for k, stem in PART_R.items()}
    pr_rows = {k: _rows(stem) for k, stem in PART_R.items()}
    assert set(pr_rows["rust"]) == set(pr_rows["python"]) == set(pr_rows["rust_repeated"]) and len(pr_rows["rust"]) == 90, "part R: the three tables do not hold the same 90 rows"
    cols = list(next(iter(pr_rows["rust"].values())))
    diff_cols: dict[str, int] = {}
    flipped, message_only = [], []
    for k in sorted(pr_rows["rust"]):
        d = [c for c in cols if pr_rows["rust"][k][c] != pr_rows["python"][k][c]]
        for c in d:
            diff_cols[c] = diff_cols.get(c, 0) + 1
        if set(d) - PART_R_MESSAGE_COLUMNS:
            flipped.append({"row": list(k), "columns": sorted(d), "accelerator": [pr_rows["rust"][k]["exp1010_verdict"], pr_rows["rust"][k]["exp1010_reason"]],
                            "pure_python": [pr_rows["python"][k]["exp1010_verdict"], pr_rows["python"][k]["exp1010_reason"]]})
        elif d:
            message_only.append(list(k))
    raised = {k: sorted(r for r, row in pr_rows[k].items() if row["evaluator_exception"] not in ("", "None")) for k in PART_R}
    rec_r = next(r for r in bp["records"] if r["label"] == PART_R_LABEL)
    rec_rr = next(r for r in bp["records"] if r["label"] == PART_R_REPEAT_LABEL)
    part_r = {
        "what": ("the three ribbed units of dev14 in which the committed evaluator stops on its Loewner assertion, replayed on both backends; the frozen dev14 rows are the reference. "
                 "This is the only comparison of this note in which the accelerator and pure Python do not write the same table."),
        "summaries_sha256": {k: G.sha256_file(here / f"{stem}_summary.json") for k, stem in PART_R.items()}, "rows_sha256": {k: G.sha256_file(here / f"{stem}_rows.csv") for k, stem in PART_R.items()},
        "backend_of_each_run": {k: pr_sum[k]["accel_backend"] for k in PART_R}, "ledger_of_each_run": {k: pr_sum[k]["ledger"] for k in PART_R}, "units_failed_in_each_run": {k: pr_sum[k]["units_failed_to_run"] for k in PART_R},
        "modules_changed_since_each_run": {k: _module_changed(pr_sum[k].get("module_sha256") or {}) for k in PART_R},
        "rows_on_which_exp1010_as_committed_raised": {k: len(v) for k, v in raised.items()},
        "rows_raising_under_the_accelerator_only": [list(r) for r in sorted(set(raised["rust"]) - set(raised["python"]))],
        "rows_raising_in_pure_python_only": [list(r) for r in sorted(set(raised["python"]) - set(raised["rust"]))],
        "pure_python_against_the_frozen_dev14_rows": {"rows_differing_on_the_frozen_columns": pr_sum["python"]["rows_differing_from_dev14_on_the_frozen_columns"],
                                                     "the_same_rows_raise": pr_sum["python"]["rows_on_which_exp1010_as_committed_raised"]["the_same_rows"]},
        "accelerator_against_the_frozen_dev14_rows": {"rows_differing_on_the_frozen_columns": pr_sum["rust"]["rows_differing_from_dev14_on_the_frozen_columns"],
                                                     "the_same_rows_raise": pr_sum["rust"]["rows_on_which_exp1010_as_committed_raised"]["the_same_rows"]},
        "accelerator_against_pure_python": {"cells_compared": rec_r["cells_compared"], "cells_differing": rec_r["cells_differing"], "rows_with_a_difference": rec_r["rows_with_a_difference"], "cells_differing_by_column": dict(sorted(diff_cols.items())),
                                            "rows_differing_in_the_assertion_message_only": len(message_only), "rows_differing_in_more_than_the_message": flipped,
                                            "columns_that_may_differ": sorted(PART_R_MESSAGE_COLUMNS | PART_R_FLIP_COLUMNS)},
        "accelerator_run_twice": {"byte_identical": bool(G.sha256_file(here / f"{PART_R['rust']}_rows.csv") == G.sha256_file(here / f"{PART_R['rust_repeated']}_rows.csv")), "cells_differing": rec_rr["cells_differing"]},
        "in_the_row_tables_every_column_outside_the_named_ones_is_the_same_on_both_backends": bool(set(diff_cols) <= (PART_R_MESSAGE_COLUMNS | PART_R_FLIP_COLUMNS)),
        "what_the_row_tables_do_not_hold": ("the row tables carry the verdict, the reason and the headline numbers of each layer; the whole record of the entry point was compared afterwards, "
                                            "and it is not identical on the two backends: see post_hoc_where_the_backends_part_ways"),
        "committed_entry_point_raised_on_rows": {k: pr_sum[k]["committed_entry_point"]["rows_on_which_the_entry_point_raised"] for k in PART_R},
        "fallback_used_and_failed_on_rows": {k: [pr_sum[k]["committed_entry_point"]["rows_on_which_the_fallback_was_used"], pr_sum[k]["committed_entry_point"]["rows_on_which_the_fallback_failed"]] for k in PART_R},
        "the_committed_envelope_raised_or_the_fallback_was_used_in_any_other_row_table_of_this_directory": None,
    }
    other = {}
    for p in sorted(here.glob("*_rows.csv")):
        if p.name.startswith("n11_faint_weak_scope_check_partR"):
            continue
        with p.open(encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh)
            cc = [c for c in (rd.fieldnames or []) if c.endswith("committed_raised_n") or c.endswith("fallback_used_n") or c == "evaluator_exception"]
            n = sum(1 for r in rd if any((r[c] not in ("", "None", "0", "0.0")) for c in cc)) if cc else None
        other[p.name] = n
    part_r["the_committed_envelope_raised_or_the_fallback_was_used_in_any_other_row_table_of_this_directory"] = other
    assert rec_r["cells_differing"] == sum(diff_cols.values()) and rec_r["table_a_sha256"] == part_r["rows_sha256"]["rust"] and rec_r["table_b_sha256"] == part_r["rows_sha256"]["python"], "part R: the parity record is not about the tables on disk"
    assert part_r["in_the_row_tables_every_column_outside_the_named_ones_is_the_same_on_both_backends"], f"part R: a column outside the named ones differs between the backends: {sorted(set(diff_cols) - PART_R_MESSAGE_COLUMNS - PART_R_FLIP_COLUMNS)}"
    assert part_r["accelerator_run_twice"]["byte_identical"] and rec_rr["cells_differing"] == 0, "part R: the accelerator did not repeat itself"
    assert part_r["pure_python_against_the_frozen_dev14_rows"] == {"rows_differing_on_the_frozen_columns": 0, "the_same_rows_raise": True}, f"part R: pure Python does not reproduce dev14: {part_r['pure_python_against_the_frozen_dev14_rows']}"
    assert all(v == [] for v in part_r["units_failed_in_each_run"].values()) and all(v == [] for v in part_r["modules_changed_since_each_run"].values()), f"part R: {part_r['units_failed_in_each_run']} {part_r['modules_changed_since_each_run']}"
    assert part_r["backend_of_each_run"] == {"rust": ["rust"], "python": ["python"], "rust_repeated": ["rust"]}, f"part R: {part_r['backend_of_each_run']}"
    assert all(v == 0 for v in part_r["committed_entry_point_raised_on_rows"].values()) and all(v[1] == 0 for v in part_r["fallback_used_and_failed_on_rows"].values()), "part R: the committed entry point raised or its fallback failed"
    assert all(v in (0, None) for v in other.values()), f"the committed envelope raised outside part R: {other}"
    backend["run_s_part_r_where_the_backends_differ"] = part_r

    # ----- post hoc: where the two backends part ways on those rows, and what would end it -----
    ph_stem = "n11_posthoc_backend_difference"
    ph = {k: _load(here / f"{ph_stem}_{k}.json") for k in ("calls", "envelope", "branch", "toggle")}
    ph_sha = {k: G.sha256_file(here / f"{ph_stem}_{k}.json") for k in ph}
    ph_tuples = sorted({r["entropy_tuple"] for b in ("python", "accelerated") for r in ph["calls"]["rows"][b]})
    for tup in ph_tuples:
        vals = [int(x) for x in re.findall(r"\d+", tup)]
        assert not any(rr in vals for rr in RESERVED_ROOTS) and f"{vals[0]}|{vals[1]}" == "1069600|10696112", f"the post hoc replay holds an entropy tuple it should not: {tup}"
    p_env, p_br, p_tg, p_th = ph["envelope"], ph["branch"], ph["toggle"], ph["calls"]["one_thread_against_eight"]
    same_rule = p_br["rows_with_a_singular_input__python_against_accelerated_under_the_same_rule"]
    reg_rows = p_br["rows_without_a_singular_input__python_against_accelerated"]
    two_bounds = p_br["rows_with_a_singular_input__the_two_bounds_on_the_same_backend"]
    call_keys = ("calls", "rows", "raised_python", "raised_accelerated", "raised_on_one_backend_only", "class", "class_in_pure_python_alone", "relabel_raises_of_evaluations", "nudge_raises_of_copies", "fallback_bound_failed")
    leaf_keys = ("rows", "leaves_compared", "rows_with_a_differing_leaf", "leaves_differing", "of_which_in_the_last_digits_only", "of_which_visible", "verdict_or_reason_differs_on_rows", "largest_relative_difference", "last_digit_leaves")
    posthoc = {
        "what": ("written after part R, on the same three seen units and with no new entropy, to learn why one row differs between the backends, whether rebuilding the accelerator could remove the difference, "
                 "and what would; a description with no bar"),
        "files_sha256": ph_sha, "fresh_entropy_drawn": False, "entropy_tuples_replayed": ph_tuples,
        "ledgers": {k: {kk: v["ledger"][kk] for kk in ("started_utc", "ended_utc")} for k, v in ph.items()},
        "units_failed_in_each_step": {k: v["units_failed_to_run"] for k, v in ph.items() if "units_failed_to_run" in v},
        "modules_changed_since_each_step": {k: _module_changed(v["module_sha256"]) for k, v in ph.items()},
        "each_step_read_the_file_the_step_before_wrote": bool(p_env["input"]["sha256"] == ph_sha["calls"] and p_br["input"]["sha256"] == ph_sha["envelope"]),
        "backends_and_threads_of_the_passes": ph["calls"]["passes"],
        "the_recording_reproduces_the_frozen_part_r_tables": {k: {"cells_compared": v["cells_compared"], "cells_differing": v["cells_differing"], "the_frozen_table_is_the_one_on_disk": bool(v["frozen_table_sha256"] == G.sha256_file(here / v["frozen_table"]))}
                                                              for k, v in p_env["the_recording_reproduces_the_frozen_part_R_tables"].items()},
        "rows_on_which_the_committed_envelope_raised": p_env["rows_on_which_the_committed_envelope_raised"],
        "calls_of_the_committed_envelope": p_env["calls"], "calls_with_bit_identical_inputs_on_the_two_backends": p_env["inputs_across_backends"]["calls_with_bit_identical_inputs"],
        "two_ways_of_calling_an_input_singular": p_env["two_ways_of_calling_an_input_singular"],
        "calls_with_a_singular_input": {k: p_env["calls_with_a_singular_input"][k] for k in call_keys}, "calls_with_regular_inputs": {k: p_env["calls_with_regular_inputs"][k] for k in call_keys},
        "rows_by_class": p_env["rows_by_class"], "rows_by_class_in_pure_python_alone": p_env["rows_by_class_in_pure_python_alone"],
        "one_thread_against_eight": {k: v for k, v in p_th.items() if k != "source_reading"},
        "functions_the_accelerator_rebinds": p_tg["names_the_accelerator_rebinds"],
        "functions_that_alone_change_what_the_envelope_is_given": sorted(g for g, v in p_tg["by_function"].items() if v["alone_it_changes_a_matrix_on_rows"] > 0),
        "functions_that_alone_change_a_leaf_of_the_record": sorted(g for g, v in p_tg["by_function"].items() if any(n > 0 for n in v["alone_leaves_differing_from_python"])),
        "whole_record__python_against_accelerator": {"rows_without_a_singular_input": {k: reg_rows[k] for k in leaf_keys}, "rows_with_a_singular_input_by_rule": {r: {k: same_rule[r][k] for k in leaf_keys} for r in same_rule}},
        "whole_record__the_two_bounds_on_the_same_backend": {b: {k: v[k] for k in ("rows", "rows_on_which_a_leaf_changes", "leaves_changing", "largest_relative_difference", "verdict_or_reason_changes_on_rows")} for b, v in two_bounds.items()},
    }
    assert posthoc["each_step_read_the_file_the_step_before_wrote"] and all(v == [] for v in posthoc["modules_changed_since_each_step"].values()) and all(v == [] for v in posthoc["units_failed_in_each_step"].values()), \
        f"post hoc diagnosis: a step is stale or failed: {posthoc['modules_changed_since_each_step']} {posthoc['units_failed_in_each_step']}"
    assert all(v["cells_differing"] == 0 and v["the_frozen_table_is_the_one_on_disk"] for v in posthoc["the_recording_reproduces_the_frozen_part_r_tables"].values()), "post hoc diagnosis: the recording is not the frozen part R"
    assert posthoc["rows_on_which_the_committed_envelope_raised"] == {"python": part_r["rows_on_which_exp1010_as_committed_raised"]["python"], "accelerated": part_r["rows_on_which_exp1010_as_committed_raised"]["rust"]}, \
        "post hoc diagnosis: the raise counts are not those of part R"
    assert p_th["matrices_bit_identical"] == p_th["matrices_compared"] and p_th["row_fields_differing"] == 0, "post hoc diagnosis: the thread count changed a number"
    # The sentences the results document rests on this diagnosis (section 9.7).  If one of them stops being true, the document has to change.
    ph_claims = {
        "no_call_with_regular_inputs_raises_on_either_backend_or_under_any_relabelling_or_last_place_change": bool(
            posthoc["calls_with_regular_inputs"]["raised_python"] == 0 == posthoc["calls_with_regular_inputs"]["raised_accelerated"]
            and posthoc["calls_with_regular_inputs"]["relabel_raises_of_evaluations"][0] == 0 and posthoc["calls_with_regular_inputs"]["nudge_raises_of_copies"][0] == 0),
        "every_raise_is_on_a_call_with_a_singular_input": bool(posthoc["calls_with_regular_inputs"]["raised_python"] + posthoc["calls_with_regular_inputs"]["raised_accelerated"] == 0),
        "both_backends_and_both_criteria_name_the_same_calls_singular": bool(posthoc["two_ways_of_calling_an_input_singular"]["calls_on_which_all_four_agree"] == posthoc["calls_of_the_committed_envelope"]),
        "the_fallback_bound_never_failed": bool(posthoc["calls_with_a_singular_input"]["fallback_bound_failed"] == 0 == posthoc["calls_with_regular_inputs"]["fallback_bound_failed"]),
        "the_affine_fit_alone_accounts_for_what_the_envelope_is_given": bool(posthoc["functions_that_alone_change_what_the_envelope_is_given"] == ["affine_fit"]),
        "verdict_and_reason_are_the_same_on_both_backends_on_every_row_under_every_rule": bool(reg_rows["verdict_or_reason_differs_on_rows"] == 0 and all(v["verdict_or_reason_differs_on_rows"] == 0 for v in same_rule.values())),
        "verdict_and_reason_do_not_depend_on_the_bound": bool(all(v["verdict_or_reason_changes_on_rows"] == 0 for v in two_bounds.values())),
        "with_the_bound_chosen_by_the_input_no_leaf_differs_between_the_backends_beyond_the_last_digits": bool(reg_rows["of_which_visible"] == 0 and same_rule["fallback_on_singular"]["of_which_visible"] == 0),
        "as_committed_a_leaf_differs_between_the_backends_beyond_the_last_digits": bool(same_rule["committed"]["of_which_visible"] > 0),
    }
    posthoc["claims_the_results_document_makes_from_it"] = ph_claims
    assert all(ph_claims.values()), f"post hoc diagnosis: a sentence of the results document is no longer true: {[k for k, v in ph_claims.items() if not v]}"

    # the conditioning sweep: synthetic matrices built from the recorded ones, to place the threshold of a rule that chooses the bound from the input
    sweep_file = here / "n11_posthoc_envelope_conditioning_sweep.json"
    sw = _load(sweep_file)
    sweep_keys = ("calls", "evaluations", "fires", "calls_on_which_no_order_fires", "calls_on_which_some_but_not_all_orders_fire", "calls_on_which_every_order_fires",
                  "tested_quantity_lowest_over_all_evaluations", "share_of_the_tolerance_used_at_the_lowest", "calls_with_the_smallest_eigenvalue_below_the_clip")
    sweep = {
        "what": "pure Python on synthetic matrices (the first matrix of a recorded call with its smallest eigenvalue replaced); no world, no new entropy, no bar, and no statement about how often such an input occurs",
        "sha256": G.sha256_file(sweep_file), "ledger": {kk: sw["ledger"][kk] for kk in ("started_utc", "ended_utc")}, "units_failed": sw["units_failed_to_run"],
        "modules_changed_since": _module_changed(sw["module_sha256"]),
        "read_the_recording_and_the_envelope_step_that_are_on_disk": bool(sw["input"]["calls"]["sha256"] == ph_sha["calls"] and sw["input"]["envelope"]["sha256"] == ph_sha["envelope"]),
        "the_recorded_matrices_give_the_counts_of_the_envelope_step": sw["the_recorded_matrices_give_the_counts_of_the_envelope_step"],
        "calls": sw["calls"], "orders": sw["orders"], "tolerance": sw["tolerance"],
        "largest_ratio_at_which_an_evaluation_fires": sw["largest_ratio_at_which_an_evaluation_fires"],
        "largest_ratio_at_which_the_orders_disagree_on_a_call": sw["largest_ratio_at_which_the_orders_disagree_on_a_call"],
        "smallest_ratio_down_to_which_no_evaluation_fires": sw["smallest_ratio_down_to_which_no_evaluation_fires"],
        "by_ratio_all_calls": {n: {k: b[k] for k in sweep_keys} for n, b in sw["by_ratio"]["all_calls"].items()},
    }
    assert sweep["modules_changed_since"] == [] and sweep["units_failed"] == [] and sweep["read_the_recording_and_the_envelope_step_that_are_on_disk"] and sweep["the_recorded_matrices_give_the_counts_of_the_envelope_step"], \
        f"conditioning sweep: stale, failed, or run on another recording: {sweep['modules_changed_since']} {sweep['units_failed']}"
    posthoc["conditioning_sweep_on_synthetic_matrices"] = sweep

    # Every count and bound that section 9.7 of the results document, section 6 of the note and the index quote from these files, checked here against the file it comes from.
    # An exact count is asserted equal; a rounded bound is asserted as the inequality the text states.
    quoted: dict[str, Any] = {}

    def _eq(name: str, got: Any, want: Any) -> None:
        quoted[name] = got
        assert got == want, f"post hoc diagnosis: the documents quote {want!r} for `{name}` and the file has {got!r}"

    def _within(name: str, got: float, lo: float, hi: float) -> None:
        quoted[name] = got
        assert lo <= got <= hi, f"post hoc diagnosis: the documents put `{name}` between {lo!r} and {hi!r} and the file has {got!r}"

    import numpy as _np  # only for the eigenvalues of the recorded first matrices, below

    cs, cr = p_env["calls_with_a_singular_input"], p_env["calls_with_regular_inputs"]
    inp = p_env["inputs_across_backends"]
    marg = p_env["two_ways_of_calling_an_input_singular"]["margins_by_kind_of_call"]
    passes = ph["calls"]["passes"]
    _eq("calls_of_the_envelope_per_backend", p_env["calls"], 660)
    _eq("calls_per_row", p_env["calls_per_row"], {"6": 60, "10": 30})
    _eq("worlds_by_calls_per_row", sorted({(r["world"], len(r["calls"])) for r in ph["calls"]["rows"]["python"]}), [(2, 6), (7, 10), (12, 6)])
    _eq("calls_by_kind", p_env["the_two_kinds_of_call"]["calls"], {"score_matrices": 330, "covariances": 330})
    _eq("singular_calls_by_kind", p_env["the_two_kinds_of_call"]["calls_with_a_singular_input"], {"score_matrices": 23, "covariances": 0})
    _eq("which_matrix_is_singular", p_env["which_matrix_is_singular"], {"A:1 B:0": 23})
    _eq("backends_of_the_three_passes", [passes[k]["resolved_backend"] for k in ("python", "accelerated", "accelerated_eight_threads")], [["python"], ["rust"], ["rust"]])
    _eq("threads_of_the_two_accelerated_passes", [passes[k]["rayon_threads"] for k in ("accelerated", "accelerated_eight_threads")], [["1"], ["8"]])
    _eq("one_thread_against_eight", [p_th[k] for k in ("matrices_bit_identical", "matrices_compared", "calls_with_the_same_outcome_and_message", "calls_compared", "row_fields_differing", "row_fields_compared")], [360, 360, 180, 180, 0, 750])
    _eq("cells_of_each_frozen_part_r_table", [v["cells_compared"] for v in p_env["the_recording_reproduces_the_frozen_part_R_tables"].values()], [1620, 1620])
    _eq("rows_raising", p_env["rows_on_which_the_committed_envelope_raised"], {"python": 10, "accelerated": 11})
    _eq("calls_with_bit_identical_inputs", inp["calls_with_bit_identical_inputs"], 0)
    _eq("calls_before_any_differing_branch", inp["calls_before_any_differing_branch"], 657)
    _eq("calls_after_a_differing_branch", [(c["world"], c["row"], c["call"]) for c in inp["calls_after_a_differing_branch"]], [(2, 16, 3), (2, 16, 4), (2, 16, 5)])
    _within("input_difference_first_matrix_median", inp["relative_difference_A_before_any_differing_branch"]["median"], 5.5e-15, 6.5e-15)
    _within("input_difference_second_matrix_median", inp["relative_difference_B_before_any_differing_branch"]["median"], 1.5e-15, 2.5e-15)
    _within("input_difference_largest", max(inp["relative_difference_A_before_any_differing_branch"]["max"], inp["relative_difference_B_before_any_differing_branch"]["max"]), 0.0, 1.2e-13)
    _eq("singular_calls_and_rows", [cs["calls"], cs["rows"]], [23, 11])
    _eq("singular_calls_raising", [cs["raised_python"], cs["raised_accelerated"], cs["raised_on_one_backend_only"]], [22, 23, 1])
    _eq("singular_relabelled", cs["relabel_raises_of_evaluations"], [16376, 16560])
    _eq("singular_last_place_copies", cs["nudge_raises_of_copies"], [4531, 4600])
    _eq("singular_calls_changing_with_the_order", cs["calls_on_which_some_but_not_all_orders_raise"], 16)
    _eq("singular_calls_by_class", [cs["class"], cs["class_in_pure_python_alone"]], [{"always_raises": 6, "decided_by_rounding": 17}] * 2)
    _eq("regular_calls", [cr["calls"], cr["raised_python"], cr["raised_accelerated"]], [637, 0, 0])
    _eq("regular_relabelled", cr["relabel_raises_of_evaluations"], [0, 458640])
    _eq("regular_last_place_copies", cr["nudge_raises_of_copies"], [0, 127400])
    _eq("fallback_bound_failed", [cs["fallback_bound_failed"], cr["fallback_bound_failed"]], [0, 0])
    _eq("rows_by_class", [p_env["rows_by_class"], p_env["rows_by_class_in_pure_python_alone"]], [{"always_raises": 1, "decided_by_rounding": 10, "never_raises": 79}] * 2)
    _within("regular_lowest_tested_quantity", cr["lowest_min_eig_over_scale_over_the_720_orders"]["min"], -2.5e-13, 0.0)
    _within("singular_tested_quantity_nearest_zero", cs["min_eig_over_scale_python"]["max"], -1.7e-8, -1.6e-8)
    _within("singular_tested_quantity_lowest_over_the_orders", cs["lowest_min_eig_over_scale_over_the_720_orders"]["min"], -1.1e-3, -1.0e-3)
    _within("singular_smallest_over_largest_abs", marg["score_matrices"]["relative__singular_calls_largest_ratio_abs"], 0.0, 3e-16)
    _within("regular_smallest_over_largest_score_matrices", marg["score_matrices"]["relative__regular_calls_smallest_ratio"], 3.2e-4, 3.3e-4)
    _within("regular_smallest_over_largest_covariances", marg["covariances"]["relative__regular_calls_smallest_ratio"], 2.5e-3, 2.6e-3)
    _within("regular_smallest_eigenvalue_score_matrices", marg["score_matrices"]["absolute__regular_calls_smallest_eigenvalue_of_either_matrix"], 1.6e-3, 1.7e-3)
    _within("regular_smallest_eigenvalue_covariances", marg["covariances"]["absolute__regular_calls_smallest_eigenvalue_of_either_matrix"], 0.85, 0.86)
    _within("singular_whitened_against_fallback_min", cs["whitened_against_fallback_relative_difference"]["min"], 0.011, 0.012)
    _within("singular_whitened_against_fallback_max", cs["whitened_against_fallback_relative_difference"]["max"], 0.145, 0.146)
    _within("singular_inputs_across_backends_min", cs["before_any_differing_branch__inputs_python_against_accelerated"]["min"], 7.5e-16, 8.5e-16)
    _within("singular_inputs_across_backends_max", cs["before_any_differing_branch__inputs_python_against_accelerated"]["max"], 8.0e-15, 8.5e-15)
    _within("singular_whitened_bound_across_backends_min", cs["before_any_differing_branch__whitened_bound_python_against_accelerated"]["min"], 2.4e-6, 2.5e-6)
    _within("singular_whitened_bound_across_backends_max", cs["before_any_differing_branch__whitened_bound_python_against_accelerated"]["max"], 3.1e-4, 3.2e-4)
    _within("singular_fallback_bound_across_backends_max", cs["before_any_differing_branch__fallback_bound_python_against_accelerated"]["max"], 0.0, 3.7e-15)
    _within("regular_whitened_bound_across_backends_max", cr["before_any_differing_branch__whitened_bound_python_against_accelerated"]["max"], 0.0, 1.1e-13)
    # the largest eigenvalue of the first matrix on the 23 singular calls, from the recorded matrices themselves
    rec = {(r["world"], r["row"]): r for r in ph["calls"]["rows"]["python"]}
    top = [float(_np.linalg.eigvalsh(0.5 * (_np.array(rec[(r["world"], r["row"])]["calls"][c["call"]]["A"], dtype=float) + _np.array(rec[(r["world"], r["row"])]["calls"][c["call"]]["A"], dtype=float).T))[-1])
           for r in p_env["rows_with_a_singular_input"] for c in r["singular_calls"]]
    _eq("singular_calls_read_from_the_recording", len(top), 23)
    _within("singular_first_matrix_largest_eigenvalue_min", min(top), 4.6, 4.7)
    _within("singular_first_matrix_largest_eigenvalue_max", max(top), 6.6, 6.7)
    # the row that differs
    flip = [r for r in p_env["rows_with_a_singular_input"] if r["raised_python"] != r["raised_accelerated"]]
    _eq("rows_raising_on_one_backend_only", [(r["world"], r["row"], r["offset_label"], r["direction"], [c["call"] for c in r["singular_calls"]]) for r in flip], [(2, 16, "off_-23", "A_to_B", [2])])
    fc = flip[0]["singular_calls"][0]
    _eq("the_row_that_differs_orders_and_copies", [fc["raised_python"], fc["raised_accelerated"], fc["relabel_raises"], fc["relabel_orders"], fc["nudge_raises"], fc["nudge_copies"]], [False, True, 672, 720, 177, 200])
    _within("the_row_that_differs_tested_quantity_python", fc["min_eig_over_scale_python"], -1.62e-8, -1.60e-8)
    _within("the_row_that_differs_tested_quantity_accelerated", fc["min_eig_over_scale_accelerated"], -4.06e-7, -4.04e-7)
    # the whole record
    _eq("record_rows_without_a_singular_input", [reg_rows[k] for k in ("rows", "leaves_compared", "leaves_differing", "of_which_in_the_last_digits_only", "of_which_visible", "rows_with_a_differing_leaf")], [79, 16293, 129, 129, 0, 71])
    _eq("record_leaves_differing_in_the_last_digits", [sorted(reg_rows["last_digit_leaves"])] + [sorted(same_rule[r]["last_digit_leaves"]) for r in same_rule], [["nuisance_audit.bg_std", "nuisance_audit.bg_var"]] * 4)
    for rule, want in (("committed", [11, 2237, 18, 17, 1]), ("fallback_on_singular", [11, 2237, 17, 17, 0]), ("whitened_on_singular", [11, 2237, 35, 17, 18])):
        _eq(f"record_rows_with_a_singular_input__{rule}", [same_rule[rule][k] for k in ("rows", "leaves_compared", "leaves_differing", "of_which_in_the_last_digits_only", "of_which_visible")], want)
    _eq("rows_with_a_last_digit_difference", reg_rows["rows_with_a_differing_leaf"] + same_rule["fallback_on_singular"]["rows_with_a_differing_leaf"], 80)
    _within("last_digit_difference_largest", max(reg_rows["largest_relative_difference"], same_rule["fallback_on_singular"]["largest_relative_difference"]), 0.0, 7.2e-16)
    _eq("the_one_rounded_number_as_committed", [(v["world"], v["row"], v["leaf"], v["python"], v["accelerated"]) for v in same_rule["committed"]["visible"]], [(2, 16, "width_envelope_table[1].nr_ci_hi_um", 89.4993, 89.6755)])
    wv = same_rule["whitened_on_singular"]["visible"]
    _eq("whitened_on_singular_rows_with_a_rounded_difference", len({(v["world"], v["row"]) for v in wv}), 7)
    _within("whitened_on_singular_largest_absolute_difference_um", max(abs(v["python"] - v["accelerated"]) for v in wv), 0.0, 0.0204)
    _eq("two_bounds_rows_on_which_a_leaf_changes", [two_bounds[b]["rows_on_which_a_leaf_changes"] for b in ("python", "accelerated")], [9, 9])
    _within("two_bounds_largest_relative_change", max(two_bounds[b]["largest_relative_difference"] for b in two_bounds), 0.0155, 0.0160)
    hi = sorted(x["relative_difference"] for r in p_br["by_row_with_a_singular_input"] for x in r["python__fallback_against_whitened"] if x["leaf"] == "nonrigid_orig_ci_high_um")
    _eq("rows_on_which_the_upper_end_of_the_interval_moves", len(hi), 6)
    _within("upper_end_smallest_relative_move", hi[0], 1.0e-4, 1.1e-4)
    _within("upper_end_largest_relative_move", hi[-1], 0.0119, 0.0120)
    _eq("as_committed_python_takes", [sum("fallback_on_singular" in r["python__committed_equals"] for r in p_br["by_row_with_a_singular_input"]),
                                      [(r["world"], r["row"]) for r in p_br["by_row_with_a_singular_input"] if r["python__committed_equals"] == ["whitened_on_singular"]]], [10, [(2, 16)]])
    _eq("as_committed_the_accelerator_takes_the_fallback_bound_on_rows", sum("fallback_on_singular" in r["accelerated__committed_equals"] for r in p_br["by_row_with_a_singular_input"]), 11)
    _eq("verdict_and_reason_of_the_rows_with_a_singular_input", sorted({tuple(vr) for r in p_br["by_row_with_a_singular_input"] for b in ("python", "accelerated") for vr in r["verdict_and_reason"][b].values()}),
        [("ABSTAIN", "ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED")])
    # one function at a time
    bf = p_tg["by_function"]
    _eq("functions_switched", sorted(bf), ["affine_fit", "lag_grid", "operator_null", "shift_tables", "stencil_variance", "surface_scan", "weighted_refit"])
    _eq("switching_all_on_by_hand_equals_the_accelerator_as_shipped", p_tg["switching_every_function_on_by_hand_equals_the_accelerator_as_shipped"], True)
    _eq("affine_fit", [bf["affine_fit"][k] for k in ("alone_it_changes_a_matrix_on_rows", "alone_it_reproduces_every_matrix_of_the_full_accelerator_on_rows", "without_it_every_matrix_equals_python_on_rows", "alone_which_leaves", "without_it_which_leaves")],
        [2, 2, 2, ["width_envelope_table[1].nr_ci_hi_um"], ["nuisance_audit.bg_var"]])
    _eq("stencil_variance", [bf["stencil_variance"][k] for k in ("alone_it_changes_a_matrix_on_rows", "alone_leaves_differing_from_python", "alone_which_leaves")], [0, [0, 1], ["nuisance_audit.bg_var"]])
    _eq("the_other_five_alone", sorted({(bf[g]["alone_it_changes_a_matrix_on_rows"], tuple(bf[g]["alone_leaves_differing_from_python"])) for g in bf if g not in ("affine_fit", "stencil_variance")}), [(0, (0, 0))])
    # the sweep
    sw_all = sw["by_ratio"]["all_calls"]
    _eq("sweep_calls_orders_evaluations", [sw["calls"], sw["orders"], sw_all["1e-06"]["evaluations"]], [330, 720, 237600])
    _eq("sweep_fires_and_calls_on_which_the_orders_disagree", {n: [sw_all[n]["fires"], sw_all[n]["calls_on_which_some_but_not_all_orders_fire"]] for n in sw_all if n not in ("1e-14", "1e-15")},
        {"as_recorded": [16376, 16], "1e-03": [0, 0], "1e-04": [0, 0], "1e-05": [0, 0], "1e-06": [0, 0], "1e-07": [0, 0], "1e-08": [0, 0], "1e-09": [34, 5], "1e-10": [4452, 78], "1e-11": [50977, 308],
         "1e-12": [180454, 329], "1e-13": [226531, 310]})
    _eq("sweep_where_it_turns", [sw["largest_ratio_at_which_an_evaluation_fires"], sw["largest_ratio_at_which_the_orders_disagree_on_a_call"], sw["smallest_ratio_down_to_which_no_evaluation_fires"]], [1e-09, 1e-09, 1e-08])
    # each interval is the set of values that round to the figure in the table of section 9.7
    for n, (lo, hi_) in {"1e-03": (1.5e-6, 2.5e-6), "1e-04": (1.5e-5, 2.5e-5), "1e-05": (1.5e-4, 2.5e-4), "1e-06": (1.5e-3, 2.5e-3), "1e-07": (0.0135, 0.0145), "1e-08": (0.235, 0.245), "1e-09": (1.95, 2.05), "1e-10": (17.5, 18.5),
                         "1e-11": (204.5, 205.5), "1e-12": (1591.5, 1592.5), "1e-13": (9517.5, 9518.5), "as_recorded": (10575.0, 10585.0)}.items():
        _within(f"sweep_share_of_the_tolerance_used__{n}", sw_all[n]["share_of_the_tolerance_used_at_the_lowest"], lo, hi_)
    _eq("sweep_calls_below_the_clip", [sw_all[n]["calls_with_the_smallest_eigenvalue_below_the_clip"] for n in ("1e-12", "1e-13", "1e-14")], [0, 290, 330])
    # the build: what the lock file of the crate lists (quoted in section 12.1 and in the answer to the human in the session)
    lock_packages = len(re.findall(r"(?m)^\[\[package\]\]", (G.REPO_ROOT / "crates" / "vesuvius_fast" / "Cargo.lock").read_text(encoding="utf-8")))
    _eq("packages_in_the_lock_file_of_the_crate", lock_packages, 31)
    posthoc["counts_and_bounds_the_documents_quote"] = quoted
    backend["post_hoc_where_the_backends_part_ways"] = posthoc

    files = {str(p.relative_to(here)).replace("\\", "/"): {"sha256": G.sha256_file(p), "bytes": p.stat().st_size, "role": _role(str(p.relative_to(here)).replace("\\", "/")), "mtime_utc": _utc(p.stat().st_mtime)}
             for p in here_files}
    # ----- Weaver's self-check came first -----
    weaver = _load(here / "n11_weaver_checks.json")
    first_check = weaver["parity_script_first_run_before_any_accelerated_run"]["auto"]
    rerun_check = weaver["parity_script_rerun_after_the_batteries"]["auto"]
    starts: dict[str, str] = {}
    for jp in sorted(here.glob("*.json")):
        if jp.name in (MANIFEST_NAME, "n11_weaver_checks.json"):
            continue
        jd = _load(jp)
        if not isinstance(jd, dict):
            continue
        if isinstance(jd.get("ledger"), dict) and jd["ledger"].get("started_utc"):
            starts[jp.name] = jd["ledger"]["started_utc"]
        for bk, bv in (jd.get("by_backend") or {}).items():
            if isinstance(bv, dict) and isinstance(bv.get("ledger"), dict) and bv["ledger"].get("started_utc"):
                starts[f"{jp.name}:{bk}"] = bv["ledger"]["started_utc"]
    earliest = min(starts.items(), key=lambda kv: kv[1])
    latest_end = max(((_load(here / n.split(":")[0]).get("ledger") or {}).get("ended_utc") or "") for n in starts if ":" not in n)
    self_check_order = {
        "first_self_check_output_written_utc": first_check["file_written_utc"], "first_self_check_printed_status": first_check["printed"]["status"],
        "first_self_check_resolved_backend": first_check["printed"]["resolved_backend"],
        "first_self_check_exact_parity_3_of_3": first_check["printed"]["exp1010_plus_cvq_3rows_nnull99"]["exact_verdict_and_reason_parity_3_of_3"],
        "first_self_check_rayon_threads_in_child_workers": [w["rayon_threads"] for w in first_check["printed"]["child_worker_rayon_guard"]],
        "runs_with_a_ledger_in_this_directory": len(starts), "earliest_run_started_utc": earliest[1], "earliest_run": earliest[0],
        "self_check_was_written_before_the_earliest_run_started": bool(first_check["file_written_utc"] <= earliest[1]),
        "self_check_repeated_utc": rerun_check["started_utc"], "self_check_repeated_status": rerun_check["printed"]["status"], "latest_run_ended_utc": latest_end,
        "self_check_was_repeated_after_the_latest_run_ended": bool(latest_end <= rerun_check["started_utc"]),
        "test_files_passed_and_failed": [weaver["the_two_test_files"]["passed"], weaver["the_two_test_files"]["failed"]],
        "the_failing_tests_are_exactly_the_two_with_an_environment_cause": weaver["failures_are_exactly_the_two_explained"],
    }
    assert (self_check_order["first_self_check_printed_status"] == "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED" and self_check_order["first_self_check_resolved_backend"] == "rust"
            and self_check_order["first_self_check_exact_parity_3_of_3"] is True and self_check_order["first_self_check_rayon_threads_in_child_workers"] == [1, 1]
            and self_check_order["self_check_was_written_before_the_earliest_run_started"]), f"Weaver's self-check did not come first: {self_check_order}"
    assert (self_check_order["self_check_repeated_status"] == "ALL_PARITY_AND_GOVERNANCE_CHECKS_PASSED" and self_check_order["self_check_was_repeated_after_the_latest_run_ended"]
            and self_check_order["the_failing_tests_are_exactly_the_two_with_an_environment_cause"] is True), f"Weaver's self-check, repeated: {self_check_order}"
    manifest = {
        "schema_version": "gaal_round10_11_note011_manifest_v1",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": "Gaal (independent reviewer, Fellowship Note 011)",
        "scope": ("DEVELOPMENT_ONLY: the items Note 010 section 4 assigns (install and self-verify the accelerator; the third guard x13c with its equal-grid regression gate and fresh confirmation battery; a rehearsal through "
                  "the committed builder; one bounded curved-chart probe of the station-pair line; the faint and weak-texture scope check; the 64-parent design on paper, version 2); no validation screen was executed and "
                  "no frozen file was changed"),
        "cloud_cu_spent": 0.0, "gpu_used": False, "fresh_validation_sources_spent": 0, "validation_screen_executed": False,
        "accel_backend": "rust", "accelerator": accel, "weaver_self_check_before_and_after": self_check_order, "weaver_verification_steps_on_this_machine": weaver,
        "reserved_validation_roots_unused": {str(rr): True for rr in RESERVED_ROOTS},
        "reserved_root_enforcement": {
            "harness": "the spawners raise if the first reserved root appears in any position of an entropy tuple and refuse every root other than the two green-lit dev roots, which excludes the second reserved root; the arm module refuses both",
            "row_file_scan": "every entropy tuple recorded in every row file of this directory was parsed when this manifest was written; none contains either reserved root",
            "script_scan": mentions,
        },
        "seed_policy": {"root_namespace_pairs_found_in_row_files": {k: PAIRS[k] for k in drawn}, "pairs_this_work_may_draw": PAIRS,
                        "evaluator_internal_streams": ("the committed evaluator and scene builder seed their own operator and surrogate streams from constants inside src/ (Note 010 Decision 19 keeps them fixed); "
                                                       "the rehearsal summary lists their leading elements; none is a reserved root")},
        "repository": {"head": head, "branch": branch, "branch_base": BRANCH_BASE, "head_is_the_branch_base": bool(head == BRANCH_BASE), "origin_main": origin_main,
                       "tracked_files_modified_and_uncommitted": tracked_changed, "src_tests_scripts_and_crates_equal_the_branch_base": code_equal_base,
                       "fellowship_index_lines_added_and_removed_against_the_branch_base": [index_lines_added, index_lines_removed],
                       "untracked_paths_count": len(untracked), "untracked_paths_outside_this_directory": sorted(u for u in untracked if "round10_11_note011/" not in u.replace("\\", "/"))[:40],
                       "upstream_villa_checkout_present": bool(villa.exists()),
                       "upstream_villa_head": ("not available: external/villa is absent from this checkout, so SCROLL_ANATOMY.md was not consulted here; Note 010 section 1.1 quotes it and states the upstream head it read"),
                       "pinned_verifier_sha256_found": G.sha256_file(verifier)},
        "frozen_material_check": frozen,
        "third_guard": guard,
        "predictions": predictions,
        "write_once_files_and_their_file_times": {"what": ("the time each file records against the time the file system holds for it, on this machine when the manifest was written; "
                                                           "a file time is not proof, and it does not survive a checkout elsewhere"), "files": write_once},
        "replays_of_seen_worlds": replays,
        "accelerator_against_pure_python": backend,
        "selftests_before_the_freezes": selftests,
        "batteries": batteries,
        "runtime": RT, "world_primitives": PROV,
        "coordinate_free_check": {"repository_helper_passed_on": [str(d.relative_to(G.REPO_ROOT)).replace("\\", "/") for d in checked_dirs],
                                  "stricter_scan_of_every_text_file_here": "passed",
                                  "note_011_paste_message_and_index_scanned": [p.name for p in note_011 + paste_011] + ["FELLOWSHIP_INDEX.md"],
                                  "note_011_sha256": {p.name: G.sha256_file(p) for p in note_011}},
        "bytecode_directories_left_in_the_review_tree_or_in_src_tests_scripts": cache_dirs,
        "entropy_scan": entropy,
        "files_in_this_directory": files,
    }
    sha = G.write_json(here / MANIFEST_NAME, manifest)
    for d in checked_dirs:
        assert_round10_10_dir_coordinate_free(d)
    print(json.dumps({k: manifest[k] for k in ("generated_utc", "frozen_material_check", "third_guard", "predictions", "selftests_before_the_freezes", "batteries")}, indent=1)[:14000])
    print("pairs drawn", drawn)
    print(len(files), "files here |", MANIFEST_NAME, "sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
