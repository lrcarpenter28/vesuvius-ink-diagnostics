"""Writes `note015_manifest.json` for the Note 015 work (`0.00 CU`; development only; nothing here is validation).

Records SHA-256, size and role of every file of this directory and checks, at the moment of writing:

  * the repository is at the commit of Note 014, no tracked file differs from it apart from the Fellowship index (so
    every frozen folder, every earlier note, `src/`, `tests/`, `scripts/` and `crates/` are byte-identical to that
    commit), and the only untracked paths are this directory, Note 015 and the local paste messages;
  * the pinned verifier, Note 013 and Note 014 have the digests on record, and the frozen files of Stage 3a
    (driver, rows, freeze) are the ones the freeze of Stage 3b names;
  * the accelerator in the environment is the binary of the committed clean wheel;
  * the design freeze of Stage 3b was written before its first unit started, by the scripts that are on disk; the
    modules and the accelerator binary still have the digests the freeze names; the unit record and the summary name
    one design digest and the row files that are on disk;
  * the analysis freeze was written before the last unit of the stage finished, and the summary was written by the
    analysis script that freeze names (or records the change and its reason);
  * the freeze of the pair-line addendum was written while the stage ran, and its result by the script that freeze
    names;
  * the pure-Python replay ran after the stage ended, on the units the frozen rule picks, and drew nothing new;
  * the cell 9 replay (an extra) was fixed and self-tested while the stage ran, ran after it through the replay worker
    Note 013 committed, and drew nothing new;
  * every entropy tuple of the three row files is under `1069700|10697005`, on a parent of its block, no parent of
    Stage 3a appears, and neither reserved validation root appears as a number in any row table;
  * no script of this directory hands a reserved root to a generator;
  * the repository helper's coordinate-free check passes on this directory, and a stricter scan of every text file
    here, of Note 015, of the index additions and of the paste message finds none of its tokens;
  * none of them holds the name of the user account of this machine, a carriage return, or (in the prose files) a
    dollar sign or an at-sign;
  * the five post hoc results (the reader of the false rows, the three passes that take one slot apart, the reader
    of the direction pattern) were written after the stage ended, each by the script that is on disk, against the
    row tables on disk; none drew anything new, the three passes name the stage's pair and no reserved root, every
    claim they make of themselves holds, and the second and third pass name the first pass as it is on disk;
  * every table row and sentence that `note015_figures.py` lists stands in Note 015, and every figure in it equals
    the field of the result file it is tied to, written as the note writes it and in the order listed.

Nothing outside this directory is written.

    python -B -W error::RuntimeWarning write_note015_manifest.py
"""
from __future__ import annotations

import csv
import datetime as _dt
import getpass
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
FELLOWSHIP = REPO / "scratch" / "fellowship"
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STEM = "n15_stage3b"
MANIFEST_NAME = "note015_manifest.json"
WORK_ORDER_HEAD = "104af50739b67bc6e5a13061bc05923bc781d951"
PINNED_VERIFIER_SHA256 = "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9"
NOTE_SHA256 = {"013_*gaal_to_weaver*.md": "814f023165a2b13d6c75fd84735d4c9167224091e6d09ddd3f7648ba8ba402f0", "014_*weaver_to_gaal*.md": "002cc4cd3d020dbeff31bf8d89c2130de822de389e86619984069f08c54a3a5e"}
STAGE_3A = {"n13_stage3a.py": "b2ec6418aa9d3ad15cde88343c51fccae0a8315e35131bb65fc6f16a130e2bb9", "n13_stage3a_rows.csv": "c57190fc46c86adf6910e1d1386eb343512beb4c92eb615d7267e011886b6523",
            "n13_stage3a_design_freeze.json": "93f7e09f675f9df875daa0267670e68d5a7a0e22f911ce8e219c393fc10ba021"}
WHEEL_REL = "crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"
WHEEL_SHA256 = "740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f"
BINARY_SHA256 = "1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022"
RESERVED = (1070000, 1080000)
ROOT, NAMESPACE = 1069700, 10697005
FORBIDDEN = ("s3" + "://", "vesuvius-challenge" + "-open-data", "vol_origin" + "_zyx", "global" + "_zyx", "valid" + "_origins")
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".log", ".out"}
NOTE_GLOB = "015_*gaal_to_weaver*.md"
PASTE_NAME = "PASTE_PROMPT_FOR_WEAVER_FROM_GAAL_NOTE_015.txt"
ALLOWED_UNTRACKED_PREFIXES = ("reports/round10_10_gaal_review/round10_11_note015/", "scratch/fellowship/015_", "scratch/fellowship/005_2026-12-23_gaal_to_weaver_round10_10_review.md", "scratch/fellowship/PASTE_PROMPT_FOR_WEAVER_FROM_GAAL_NOTE_")
ALLOWED_MODIFIED = ("scratch/fellowship/FELLOWSHIP_INDEX.md",)
BLOCKS = ("B1", "B2", "B3")
PAIRS = {"1069700|10697005": "FRESH for the 48 parents of Stage 3b (approved by Note 014, Decision 29; frozen in n15_stage3b_design_freeze.json before the draw). The same pair holds the 16 parents of Stage 3a, drawn for Note 013. "
                             "With this stage the namespace holds all 64 parents of Schedule B and is spent. Replayed afterwards, with nothing new drawn, by n15_stage3b_python_replay.py (three whole units) and by n15_stage3b_cell9_replay.py (cell 9 of every unit); three seen units of Stage 3a were built again by the driver's self-test "
                             "and two seen cell 9 slots of Stage 3a by the self-test of the cell 9 replay. After the reading, the three passes of n15_stage3b_s1_slot_dissection built the two cell 14 slots of parent 43 in the band-pass family again "
                             "from the stage's own tuples and took one of them apart; they drew nothing new."}
POST_HOC = {"reader_of_the_false_rows": f"{STEM}_s1_posthoc", "slot_taken_apart_first_pass": f"{STEM}_s1_slot_dissection", "slot_taken_apart_second_pass": f"{STEM}_s1_slot_dissection_pass2",
            "slot_taken_apart_third_pass": f"{STEM}_s1_slot_dissection_pass3", "reader_of_the_direction_pattern": f"{STEM}_direction_posthoc"}
ROLES = {
    "n15_sync_gate.py": "work order item 1: the repository at the commit of Note 014, the eight module digests of the Stage 3a freeze, the offline install line of the wheel manifest, Weaver's parity script and tests",
    "n15_sync_gate.json": "its result",
    f"{STEM}_forecast.py": "a forecast for the 48 unseen parents from the 16 seen ones (seen rows only); it also holds the definitions of the figures the predictions and the analysis share",
    f"{STEM}_forecast.json": "its output: the ranges the design freeze quotes",
    f"{STEM}_rules.py": "the readings fixed before the draw: Decision 34 on counts, the label of one set of rows and of the stage, the direction table and its call, the shadow's recovery, the parent bound, the rule that picks the units for the replay",
    f"{STEM}_rules_selftest.json": "its self-test on the rows of Stage 3a and on made-up rows",
    f"{STEM}.py": "work order items 2 and 3: the driver of Stage 3b. Parts: design (arithmetic), selftest (three seen units), freeze, run (resumable). It builds every unit through the frozen worker of Stage 3a",
    f"{STEM}_design_check.json": "the 48 parents in three balanced blocks, checked by arithmetic; no world",
    f"{STEM}_selftest.json": "result of the driver's self-test: the guard, and three seen units of Stage 3a built again and compared",
    "n15_load_sample.py": "takes the share of busy logical processors before the launch; records no name of any program",
    "n15_load_sample.json": "its result, quoted by the freeze as the load assumption of the time estimate",
    f"{STEM}_freeze.py": "the text of the design freeze: authority, bars, Decision 34 as written in Note 014, what follows each outcome, what was known, my predictions, the time estimate",
    f"{STEM}_design_freeze.json": "DESIGN FREEZE OF STAGE 3b, written before its first unit was drawn",
    f"{STEM}_analysis.py": "work order item 3: the reading of the stage for the 48 unseen parents alone, the 64 pooled and each block of 16; written and tested on Stage 3a rows while the stage ran",
    f"{STEM}_analysis_selftest.json": "its self-test on the rows of Stage 3a alone",
    f"{STEM}_analysis_freeze.json": "the analysis as it stood while the stage ran: digests recorded before the last unit finished and before any row of the stage was read",
    f"{STEM}_python_replay.py": "work order item 3: three whole units of the stage once more in pure Python, picked by the rule fixed before the draw; no new entropy",
    f"{STEM}_python_replay.json": "its result",
    f"{STEM}_pairline.py": "an addendum fixed while the stage ran: the station-pair line as a gate (the rule Note 014, Decision 36, names for Round 10.12), computed from columns of the stage's rows; a description with no bar; no new entropy",
    f"{STEM}_pairline_selftest.json": "its self-test on the rows of Stage 3a alone, with the stand-in ranges its freeze quotes",
    f"{STEM}_pairline_freeze.json": "its freeze: the rule, the two computed layers and my predictions, written while the stage ran and before any row of the stage was read",
    f"{STEM}_pairline.json": "its result for the 48 unseen parents alone, the 64 pooled and each block",
    f"{STEM}_cell9_replay.py": "an extra beyond the work order: cell 9 of the stage's own worlds evaluated again as built and with the fit-touching pixels taken out, through the worker of n13_stage3a_replay.py unchanged; "
                               "fixed and self-tested while the stage ran; no new entropy; no bar",
    f"{STEM}_cell9_replay_selftest.json": "its self-test on two seen cell 9 slots of Stage 3a",
    f"{STEM}_cell9_replay.json": "its result on the 2,304 cell 9 observations of the 48 parents, with the probability given to each expectation before the run",
    f"{STEM}_cell9_replay_rows.csv": "its row table: the overlap and every as-built and trimmed verdict, row by row, for the builder patch of Note 014, Decision 30, to be compared with",
    f"{STEM}_cell9_replay_rows_schema.json": "column types of that table",
    f"{STEM}_ledger.json": "the invocations of the run",
    f"{STEM}_rows_B1.csv": "ROWS OF STAGE 3b, block B1: 16 parents, 15,680 directed observations (dev rehearsal root; not validation)",
    f"{STEM}_rows_B2.csv": "ROWS OF STAGE 3b, block B2: 16 parents, 15,680 directed observations (dev rehearsal root; not validation)",
    f"{STEM}_rows_B3.csv": "ROWS OF STAGE 3b, block B3: 16 parents, 15,680 directed observations (dev rehearsal root; not validation)",
    f"{STEM}_rows_schema.json": "column types of the three row tables",
    f"{STEM}_units.json": "the 384 units as they ran",
    f"{STEM}_summary.json": "RESULT OF STAGE 3b: the stage reading, the stop rules for the 48 alone and the 64 pooled, Decision 34, the direction table, the predictions beside the outcome, the tabulations, the runtime",
    f"{STEM}_s1_posthoc.py": "POST HOC, after the stage was read: a reader of the row tables around the false decisions of x13c (cell 14 by share and slope, the station-pair line on every scene, other limits of the lag test on seen worlds, "
                             "the two directions by each factor of the schedule); builds no world; no bar",
    f"{STEM}_s1_posthoc.json": "its result",
    f"{STEM}_s1_slot_dissection.py": "POST HOC: the slot of the false decisions built again from the stage's own tuples and taken apart (the oblique structure alone, with one sheet, the sheets alone), with the expectations written before its first run; no new entropy; no bar",
    f"{STEM}_s1_slot_dissection.json": "its result",
    f"{STEM}_s1_slot_dissection_pass2.py": "POST HOC, second pass: the same slot without its noise and with the two sheet textures exchanged; expectations written before its first run; no new entropy; no bar",
    f"{STEM}_s1_slot_dissection_pass2.json": "its result",
    f"{STEM}_s1_slot_dissection_pass3.py": "POST HOC, third pass: the same slot with the same noise values in four other arrangements; expectations written before its first run; no value drawn; no bar",
    f"{STEM}_s1_slot_dissection_pass3.json": "its result",
    f"{STEM}_direction_posthoc.py": "POST HOC: a reader of the row tables for the direction pattern (decisions by lattice position and direction, for the cells with chart B on a coarser grid and for the others; mask and target sizes by direction); "
                                    "the pattern was seen before the file was written; builds no world; no bar",
    f"{STEM}_direction_posthoc.json": "its result",
    "note015_figures.py": "ties the tables and a number of sentences of Note 015 to the fields of the result files they quote; called by this manifest writer",
    "write_note015_results.py": "lays the figures of the result files out as NOTE015_RESULTS.md; computes nothing of its own beyond fractions from two counts",
    "NOTE015_RESULTS.md": "the tables behind Note 015 (generated from the result files)",
    "write_note015_manifest.py": "this manifest writer",
}
_S48, _S64 = ("scopes", "the_48_unseen_parents_alone"), ("scopes", "the_64_parents_pooled")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


def dig(doc: Any, path: tuple) -> Any:
    for k in path:
        doc = doc[k]
    return doc


def load(name: str) -> Any:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def main() -> int:
    import gaal_probe_common as G
    import n13_stage3a as S
    import n15_stage3b as B
    import n15_stage3b_rules as R
    from vesuvius_lab.round10_10_registration import assert_round10_10_dir_coordinate_free

    rt = G.assert_governed_runtime()
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, **detail: Any) -> None:
        checks.append({"check": name, "ok": bool(ok), **detail})

    # ---- the repository
    head = git("rev-parse", "HEAD").strip()
    branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
    status = [ln for ln in git("status", "--porcelain", "--untracked-files=all").splitlines() if ln.strip()]
    modified = sorted(ln[3:] for ln in status if not ln.startswith("??"))
    untracked = sorted(ln[3:] for ln in status if ln.startswith("??"))
    check("the repository is at the commit of Note 014, which the work order names", head == WORK_ORDER_HEAD, head=head, branch=branch)
    check("no tracked file differs from that commit apart from the Fellowship index", all(m in ALLOWED_MODIFIED for m in modified), modified=modified)
    stray = [u for u in untracked if not u.startswith(ALLOWED_UNTRACKED_PREFIXES)]
    check("the only untracked paths are this directory, Note 015 and the local paste messages", not stray, stray=stray, untracked_outside_this_directory=[u for u in untracked if not u.startswith(ALLOWED_UNTRACKED_PREFIXES[0])])
    for area in ("src", "tests", "scripts", "crates"):
        check(f"`{area}/` equals the commit: nothing modified, nothing added", not any(m.startswith(area + "/") for m in modified) and not any(u.startswith(area + "/") for u in untracked))
    caches = [str(p.relative_to(REPO)).replace("\\", "/") for pat in ("__pycache__", ".pytest_cache", "target") for base in ("src", "tests", "scripts", "crates") for p in (REPO / base).rglob(pat)]
    check("no bytecode, test cache or build directory was left in Weaver's trees", not caches, found=caches)
    if modified:
        diff = git("diff", "--numstat", "HEAD", "--", *ALLOWED_MODIFIED).split()
        check("the index was changed by added lines only", len(diff) >= 2 and diff[1] == "0", numstat=diff[:3])

    # ---- digests on record
    ver = REPO / "scratch" / "coscientist_round10_3_local_registration_launch" / "Round_10_3_Local_Registration_Co_Scientist" / "Return" / "ct_alignment_verifier.py"
    check("the pinned verifier has the digest on record", ver.exists() and sha_file(ver) == PINNED_VERIFIER_SHA256)
    for pat, want in NOTE_SHA256.items():
        found = sorted(FELLOWSHIP.glob(pat))
        check(f"the note matching {pat} has the digest on record", len(found) == 1 and sha_file(found[0]) == want, files=[f.name for f in found])
    check("the frozen files of Stage 3a (driver, rows, design freeze) have the digests on record", all(sha_file(N13 / n) == d for n, d in STAGE_3A.items()))
    wheel = REPO / WHEEL_REL
    with zipfile.ZipFile(wheel) as z:
        pyd = [n for n in z.namelist() if n.endswith(".pyd")]
        inner = hashlib.sha256(z.read(pyd[0])).hexdigest() if len(pyd) == 1 else None
    import vesuvius_fast

    inst = Path(vesuvius_fast.__file__).resolve().parent
    inst_pyd = sorted(inst.glob("*.pyd"))
    check("the committed wheel and its binary have the digests Notes 012 and 014 quote", sha_file(wheel) == WHEEL_SHA256 and inner == BINARY_SHA256)
    check("the accelerator in the environment is the binary of the committed wheel", len(inst_pyd) == 1 and sha_file(inst_pyd[0]) == BINARY_SHA256)

    # ---- the order of freezes and draws
    fz, afz, ud, sm, gate = load(f"{STEM}_design_freeze.json"), load(f"{STEM}_analysis_freeze.json"), load(f"{STEM}_units.json"), load(f"{STEM}_summary.json"), load("n15_sync_gate.json")
    led = load(f"{STEM}_ledger.json")["invocations"]
    dc, st, rs, ast, ls = load(f"{STEM}_design_check.json"), load(f"{STEM}_selftest.json"), load(f"{STEM}_rules_selftest.json"), load(f"{STEM}_analysis_selftest.json"), load("n15_load_sample.json")
    known = fz["known_when_this_was_written"]["files_of_this_folder_sha256"]
    check("the sync gate ran first and all of its claims hold", gate["all_claims_hold"] is True and gate["written_utc"] <= fz["written_utc"], gate_written=gate["written_utc"])
    check("the design freeze of Stage 3b was written before its first unit started", fz["written_utc"] <= led[0]["started_utc"], freeze=fz["written_utc"], first_unit_started=led[0]["started_utc"])
    check("the design check, the two self-tests and the load sample came before the freeze, with the driver the freeze names, and every claim of theirs holds",
          max(dc["written_utc"], st["written_utc"], rs["written_utc"], ls["sampled_utc"]) <= fz["written_utc"] and dc["script_sha256"] == st["script_sha256"] == fz["script_sha256"] and dc["all_claims_hold"] and st["all_claims_hold"] and rs["all_claims_hold"])
    check("the files the freeze recorded (rules, forecast, freeze text, driver, sync gate) are unchanged since", all(sha_file(HERE / n) == d for n, d in known.items()), files=sorted(known))
    check("the modules and the accelerator binary still have the digests the freeze names", fz["module_sha256"] == S.module_digests())
    check("the driver is the script the freeze names, and the frozen driver of Stage 3a is the one it pins", fz["script_sha256"] == sha_file(HERE / f"{STEM}.py") and fz["frozen_stage_3a_driver_sha256"] == sha_file(N13 / "n13_stage3a.py"))
    check("the freeze on disk is the freeze the unit record and the summary name", ud["freeze_sha256"] == sm["design_freeze_sha256"] == sha_file(HERE / f"{STEM}_design_freeze.json"))
    check("units, summary and freeze name one design digest, and it is the design the script computes", ud["design_digest"] == sm["design_digest"] == fz["design_digest"] == B.design_digest())
    check("units and summary name the three row tables that are on disk", all(ud["rows_sha256"][lab] == sm["rows_sha256"][lab] == sha_file(B.rows_path(lab)) for lab in BLOCKS) and ud["rows_schema_sha256"] == sha_file(B.schema_path()))
    check("384 units on record, none failed in the last invocation, no slot failed to build, and every planned row is there", len(ud["units"]) == 384 and not led[-1]["units_failed"] and not ud["build_failures"] and ud["rows"] == ud["planned_rows"] == 47040,
          invocations=len(led), rows=ud["rows"])
    check("the analysis freeze was written before the last unit of the stage finished and before the unit record existed", afz["written_utc"] < ud["last_unit_finished_utc"] and afz["the_stage_at_this_moment"]["the_unit_record_exists"] is False
          and afz["the_stage_at_this_moment"]["a_row_file_exists"] is False, analysis_freeze=afz["written_utc"], units_finished_then=afz["the_stage_at_this_moment"]["units_finished"], last_unit_finished=ud["last_unit_finished_utc"])
    same_analysis = afz["analysis_script_sha256"] == sm["analysis_script_sha256"] == sha_file(HERE / f"{STEM}_analysis.py")
    check("the summary was written by the analysis script the analysis freeze names, and that script is on disk unchanged (or the summary records the change and its reason)",
          same_analysis or (sm["analysis_freeze"]["this_file_changed_since"] is True and bool(sm["analysis_freeze"]["changed_because"]) and sm["analysis_script_sha256"] == sha_file(HERE / f"{STEM}_analysis.py")),
          unchanged=same_analysis, changed_because=sm["analysis_freeze"]["changed_because"])
    check("the analysis self-test ran before the analysis freeze, with the script that freeze names, and every claim of it holds", ast["written_utc"] <= afz["written_utc"] and ast["script_sha256"] == afz["analysis_script_sha256"] and ast["all_claims_hold"] is True
          and afz["analysis_selftest_sha256"] == sha_file(HERE / f"{STEM}_analysis_selftest.json"))
    check("the rules, the forecast script and the replay script are the files the analysis freeze names", afz["rules_sha256"] == sha_file(HERE / f"{STEM}_rules.py") and afz["forecast_script_sha256"] == sha_file(HERE / f"{STEM}_forecast.py")
          and afz["python_replay_script_sha256"] == sha_file(HERE / f"{STEM}_python_replay.py") and afz["design_freeze_sha256"] == sha_file(HERE / f"{STEM}_design_freeze.json"))
    check("the summary says the stage ran as frozen", sm["ran_as_frozen"]["clean"] is True and all(c["ok"] for c in sm["ran_as_frozen"]["claims"]), failing=[c["claim"] for c in sm["ran_as_frozen"]["claims"] if not c["ok"]])

    # ---- the pair-line addendum
    pfz, pst, pl = load(f"{STEM}_pairline_freeze.json"), load(f"{STEM}_pairline_selftest.json"), load(f"{STEM}_pairline.json")
    check("the freeze of the pair-line addendum was written before the last unit of the stage finished and before the unit record or a row file existed, after its self-test, every claim of which holds",
          pfz["written_utc"] < ud["last_unit_finished_utc"] and pfz["the_stage_at_this_moment"]["the_unit_record_exists"] is False and pfz["the_stage_at_this_moment"]["a_row_file_exists"] is False and pst["written_utc"] <= pfz["written_utc"]
          and pst["all_claims_hold"] is True and pfz["selftest_sha256"] == sha_file(HERE / f"{STEM}_pairline_selftest.json"), freeze=pfz["written_utc"], units_finished_then=pfz["the_stage_at_this_moment"]["units_finished"])
    check("its result was written by the script its freeze names, which is on disk unchanged, against the row tables on disk, and it drew nothing new",
          pfz["script_sha256"] == pl["script_sha256"] == pst["script_sha256"] == sha_file(HERE / f"{STEM}_pairline.py") and pl["freeze_sha256"] == sha_file(HERE / f"{STEM}_pairline_freeze.json") and pl["rows_sha256"] == ud["rows_sha256"]
          and pl["seeds"]["new_entropy"] is False)

    # ---- the replay
    rp = load(f"{STEM}_python_replay.json")
    picked = [(u["parent_idx"], u["family"], u["pitch_um"]) for u in sm["units_for_the_pure_python_replay"]["units"]]
    check("the pure-Python replay ran after the stage ended, with the script the analysis freeze names, against the row tables on disk, and drew nothing new",
          rp["ledger"]["started_utc"] >= led[-1]["ended_utc"] and rp["script_sha256"] == afz["python_replay_script_sha256"] and rp["stage_rows_sha256"] == ud["rows_sha256"] and rp["seeds"]["new_entropy"] is False,
          replay_started=rp["ledger"]["started_utc"], stage_ended=led[-1]["ended_utc"])
    check("its units are the three the rule fixed before the draw picks on the stage's rows", [(u["parent_idx"], u["family"], u["pitch_um"]) for u in rp["units"]] == picked, units=picked)
    check("the summary was written after the replay and read it", sm["written_utc"] >= rp["written_utc"], summary=sm["written_utc"], replay=rp["written_utc"])
    check("the modules are unchanged since the replay ran", rp["module_sha256"] == S.module_digests())

    # ---- the cell 9 replay (an extra)
    c9, c9st = load(f"{STEM}_cell9_replay.json"), load(f"{STEM}_cell9_replay_selftest.json")
    n13_replay = json.loads((N13 / "n13_stage3a_replay.json").read_text(encoding="utf-8"))
    check("the cell 9 replay was fixed while the stage ran: its self-test was written before the last unit finished and before the unit record existed, with the script that is on disk, and every claim of it holds",
          c9st["written_utc"] < ud["last_unit_finished_utc"] and c9st["the_stage_at_this_moment"]["the_unit_record_exists"] is False and c9st["all_claims_hold"] is True
          and c9st["script_sha256"] == sha_file(HERE / f"{STEM}_cell9_replay.py"), selftest=c9st["written_utc"], units_finished_then=c9st["the_stage_at_this_moment"]["units_finished"])
    check("its result was written by that script after the stage ended, against the row tables on disk, through the replay worker Note 013 committed, and drew nothing new",
          c9["script_sha256"] == c9st["script_sha256"] and c9["ledger"]["started_utc"] >= led[-1]["ended_utc"] and c9["stage_rows_sha256"] == ud["rows_sha256"] and c9["seeds"]["new_entropy"] is False
          and c9["frozen_replay_of_note_013_sha256"] == c9st["frozen_replay_of_note_013_sha256"] == n13_replay["script_sha256"] == sha_file(N13 / "n13_stage3a_replay.py") and c9["module_sha256"] == S.module_digests(),
          started=c9["ledger"]["started_utc"], stage_ended=led[-1]["ended_utc"])
    c9_rows = list(csv.DictReader((HERE / f"{STEM}_cell9_replay_rows.csv").open(newline="", encoding="utf-8")))
    c9_tuples = [json.loads(r["entropy_tuple"]) for r in c9_rows]
    check("its row table is the one its result names: 2,304 rows, every entropy tuple under the stage's pair and on a parent of Stage 3b, six rows a slot, and no reserved root",
          c9["rows_sha256"] == sha_file(HERE / f"{STEM}_cell9_replay_rows.csv") and c9["rows_schema_sha256"] == sha_file(HERE / f"{STEM}_cell9_replay_rows_schema.json") and len(c9_rows) == 2304
          and all(t[0] == ROOT and t[1] == NAMESPACE and int(t[2]) == int(r["parent_idx"]) and not (set(int(x) for x in t) & set(RESERVED)) for t, r in zip(c9_tuples, c9_rows))
          and {int(r["parent_idx"]) for r in c9_rows} == set(B.stage3b_parents()) and c9["cell_9_trimmed_against_as_built"]["rows"] == 2304, rows=len(c9_rows))

    # ---- after the reading: the post hoc readers and passes
    post = {k: load(stem + ".json") for k, stem in POST_HOC.items()}
    first = post["slot_taken_apart_first_pass"]
    passes = [post[k] for k in ("slot_taken_apart_first_pass", "slot_taken_apart_second_pass", "slot_taken_apart_third_pass")]
    readers = [post[k] for k in ("reader_of_the_false_rows", "reader_of_the_direction_pattern")]
    check("each of the five post hoc results was written after the stage ended, by the script that is on disk, against the row tables on disk",
          all(d["written_utc"] > led[-1]["ended_utc"] and d["script"] == stem + ".py" and d["script_sha256"] == sha_file(HERE / (stem + ".py")) and d["rows_sha256"] == ud["rows_sha256"] for (k, stem), d in zip(POST_HOC.items(), post.values())),
          written={k: d["written_utc"] for k, d in post.items()}, stage_ended=led[-1]["ended_utc"])
    check("none of them drew anything new: the two readers built no world, and the three passes name the stage's pair, tuples of parent 43 only, and no reserved root",
          all(d["seeds"]["new_entropy"] is False for d in post.values()) and all(d["seeds"]["worlds_built"] == 0 for d in readers)
          and all(d["seeds"]["root"] == ROOT and d["seeds"]["namespace"] == NAMESPACE and d["seeds"]["reserved_roots_instantiated"] is False and d["compute_units"] == 0.0 for d in passes)
          and all(t[:3] == [ROOT, NAMESPACE, 43] for d in passes for t in (d["seeds"].get("scene_tuples") or [d["seeds"]["scene_tuple"]])))
    check("every claim the three passes make of themselves holds, on the modules and the accelerator binary the design freeze names",
          all(d["all_claims_hold"] is True and all(c["holds"] is True for c in d["claims"]) and d["module_sha256"] == S.module_digests() for d in passes), claims=[len(d["claims"]) for d in passes])
    check("the second and third pass name the first pass as it is on disk: its script and its result",
          all(d["first_pass"]["script_sha256"] == sha_file(HERE / (POST_HOC["slot_taken_apart_first_pass"] + ".py")) and d["first_pass"]["result_sha256"] == sha_file(HERE / (POST_HOC["slot_taken_apart_first_pass"] + ".json"))
              and d["first_pass"]["written_utc"] == first["written_utc"] < d["written_utc"] for d in passes[1:]))
    check("the two readers read the rows of Stage 3a that are on record beside the stage's own", all(d["stage_3a_rows_sha256"] == STAGE_3A["n13_stage3a_rows.csv"] for d in readers))

    # ---- entropy pairs and reserved roots in the row tables
    pairs_seen: dict[str, Any] = {}
    word = re.compile(r"(?<![0-9.])(?:%s)(?![0-9.])" % "|".join(str(r) for r in RESERVED))
    seen_parents = set(S.fraction_parents())
    all_parents: set[int] = set()
    for lab in BLOCKS:
        p = B.rows_path(lab)
        pairs: set[str] = set()
        parents: set[int] = set()
        hits = n = wrong_parent = 0
        with p.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                n += 1
                t = json.loads(row["entropy_tuple"])
                pairs.add(f"{t[0]}|{t[1]}")
                parents.add(int(row["parent_idx"]))
                wrong_parent += int(int(t[2]) != int(row["parent_idx"]))
                hits += int(any(int(x) in RESERVED for x in t))
        raw = p.read_text(encoding="utf-8")
        all_parents |= parents
        pairs_seen[p.name] = {"rows": n, "pairs": sorted(pairs), "parents": sorted(parents), "tuples_with_a_reserved_value": hits, "tuples_on_another_parent_than_their_row": wrong_parent, "reserved_numbers_anywhere_in_the_file": len(word.findall(raw))}
        check(f"{p.name}: 15,680 rows, every entropy tuple under {ROOT}|{NAMESPACE} and on the parent of its row, the parents are those of block {lab}, and no reserved root appears",
              n == 15680 and pairs == {f"{ROOT}|{NAMESPACE}"} and parents == set(B.block_parents(lab)) and hits == 0 and wrong_parent == 0 and len(word.findall(raw)) == 0, **pairs_seen[p.name])
    check("the three row tables hold the 48 parents of the design, and none of the 16 parents Stage 3a drew", all_parents == set(B.stage3b_parents()) and not (all_parents & seen_parents) and len(all_parents | seen_parents) == 64)
    guard_lines: dict[str, int] = {}
    bad_lines: list[str] = []
    for p in sorted(HERE.glob("*.py")):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if word.search(line):
                guard_lines[p.name] = guard_lines.get(p.name, 0) + 1
                if re.search(r"SeedSequence|default_rng|root_ns\s*=\s*(?:%s)" % "|".join(str(r) for r in RESERVED), line):
                    bad_lines.append(f"{p.name}:{i}")
    check("no script of this directory hands a reserved root to a generator", not bad_lines, lines_naming_a_reserved_root_by_script=guard_lines, offending=bad_lines)

    # ---- coordinate-free and hygiene
    assert_round10_10_dir_coordinate_free(HERE)
    check("the repository helper's coordinate-free check passes on this directory", True)
    note = sorted(FELLOWSHIP.glob(NOTE_GLOB))
    check("Note 015 is present, once", len(note) == 1, files=[n.name for n in note])
    prose = [p for p in (note + [FELLOWSHIP / PASTE_NAME]) if p.exists()]
    index_added = [ln[1:] for ln in git("diff", "HEAD", "--", "scratch/fellowship/FELLOWSHIP_INDEX.md").splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    user = getpass.getuser().lower()
    scan: dict[str, Any] = {"files_scanned": 0, "forbidden_tokens": [], "user_name": [], "carriage_returns": [], "dollar_in_prose": [], "at_sign_in_prose": []}
    for p in sorted(x for x in HERE.iterdir() if x.is_file() and x.suffix in TEXT_SUFFIXES and x.name != MANIFEST_NAME) + prose:
        raw = p.read_bytes()
        txt = raw.decode("utf-8")
        scan["files_scanned"] += 1
        if any(t in txt for t in FORBIDDEN):
            scan["forbidden_tokens"].append(p.name)
        if user in txt.lower():
            scan["user_name"].append(p.name)
        if b"\r" in raw:
            scan["carriage_returns"].append(p.name)
        if p in prose and "$" in txt:
            scan["dollar_in_prose"].append(p.name)
        if p in prose and "@" in txt:
            scan["at_sign_in_prose"].append(p.name)
    added = "\n".join(index_added)
    scan["index_added_lines"] = len(index_added)
    scan["index_additions_clean"] = bool(not any(t in added for t in FORBIDDEN) and user not in added.lower() and "$" not in added and "@" not in added)
    check("no text file here, nor the note or the paste message, holds a token the helper forbids", not scan["forbidden_tokens"], files=scan["forbidden_tokens"])
    check("none holds the name of the user account of this machine", not scan["user_name"], files=scan["user_name"])
    check("none holds a carriage return: every file of this directory was written with Unix line endings", not scan["carriage_returns"], files=scan["carriage_returns"])
    check("the note and the paste message hold no dollar sign and no at-sign", not scan["dollar_in_prose"] and not scan["at_sign_in_prose"])
    check("the lines added to the index are clean in the same four ways", scan["index_additions_clean"], lines=len(index_added))

    # ---- figures the note quotes
    import note015_figures as F

    tied: list[dict[str, Any]] = []
    tie_problems: list[dict[str, Any]] = []
    if note:
        note_text = note[0].read_text(encoding="utf-8")
        tied, tie_problems = F.tie(note_text)
        check("every table row and sentence listed in note015_figures.py stands in Note 015, and every figure in it equals the field of the result file it is tied to, written as the note writes it and in the order listed",
              bool(tied) and not tie_problems, rows_and_sentences=len(tied), figures=sum(len(r["figures"]) for r in tied), problems=tie_problems)
        stated = f"{sum(len(r['figures']) for r in tied):,} figures in {len(tied)} table rows and sentences"
        check("the note says how many figures are tied, and says the number found here", stated in note_text, found=stated)

    # ---- the file list
    files = []
    unknown = []
    for p in sorted(x for x in HERE.iterdir() if x.is_file() and x.name != MANIFEST_NAME):
        if p.name not in ROLES:
            unknown.append(p.name)
        files.append({"file": p.name, "sha256": sha_file(p), "bytes": p.stat().st_size, "role": ROLES.get(p.name, "UNLISTED")})
    missing = sorted(n for n in ROLES if not (HERE / n).exists())
    leftovers = sorted(x.name for x in HERE.iterdir() if x.is_dir())
    check("every file of this directory has a role on record, every file with a role is here, and no working directory was left behind", not unknown and not missing and not leftovers, unlisted=unknown, missing=missing, directories=leftovers)

    doc = {"what": "Manifest of the Note 015 work: the work order of Note 014 (sync and digest gate, design freeze, Stage 3b on the 48 remaining parents of Schedule B, the readings for the 48 alone and the 64 pooled, the pure-Python replay), "
                   "two addenda fixed while the stage ran (the pair-line gate, the cell 9 replay) and, after the reading, five post hoc results on the false decisions and on the direction pattern. "
                   "Development only; nothing here is a validation result; no hold changes.",
           "written_utc": utc(), "repository_head": head, "branch": branch, "runtime": rt, "compute_units": 0.0, "reserved_roots": list(RESERVED), "reserved_roots_instantiated": False, "pairs": PAIRS, "pairs_seen_in_row_tables": pairs_seen,
           "note": None if not note else {"file": note[0].name, "sha256": sha_file(note[0])},
           "paste_message": None if not (FELLOWSHIP / PASTE_NAME).exists() else {"file": PASTE_NAME, "scanned_when_this_manifest_was_written": True, "digest_not_recorded": "the paste message is untracked and is rewritten after the commit it names"},
           "stage_3b": {"design_freeze_sha256": sha_file(HERE / f"{STEM}_design_freeze.json"), "design_freeze_written_utc": fz["written_utc"], "first_unit_started_utc": led[0]["started_utc"], "analysis_freeze_sha256": sha_file(HERE / f"{STEM}_analysis_freeze.json"),
                        "analysis_freeze_written_utc": afz["written_utc"], "last_unit_finished_utc": ud["last_unit_finished_utc"], "design_digest": fz["design_digest"], "rows_sha256": {lab: sha_file(B.rows_path(lab)) for lab in BLOCKS},
                        "summary_sha256": sha_file(HERE / f"{STEM}_summary.json"), "stage_reading": sm["stage_reading"]["stage_reading"], "ran_as_frozen": sm["ran_as_frozen"]["clean"],
                        "reading_of_the_48_unseen_parents_alone": dig(sm, _S48 + ("reading", "reading")), "reading_of_the_64_parents_pooled": dig(sm, _S64 + ("reading", "reading")),
                        "units_for_the_pure_python_replay": picked, "pure_python_cells_that_differ": rp["totals"]["cells_that_differ"], "pure_python_cells_compared": rp["totals"]["cells_compared"],
                        "cell_9_replay_expectations_met": c9["all_expectations_met"], "cell_9_replay_rows_where_a_verdict_of_x13c_changes": c9["verdicts_by_layer"]["x13c_verdict"]["rows_where_the_verdict_changes"]},
           "index_note": "the pack row this note adds to the index, and the paste message, receive the digests of the note, of the results file and of this manifest after this file is written: "
                         "each such edit replaces a placeholder with a hexadecimal digest on a line that was already there, and adds or removes no line",
           "after_the_reading": {k: {"result": POST_HOC[k] + ".json", "result_sha256": sha_file(HERE / (POST_HOC[k] + ".json")), "script_sha256": d["script_sha256"], "written_utc": d["written_utc"], "new_entropy": d["seeds"]["new_entropy"]}
                                 for k, d in post.items()},
           "scan": scan,
           "figures_tied_to_the_result_files": {"by": "note015_figures.py", "rows_and_sentences": len(tied), "figures": sum(len(r["figures"]) for r in tied), "problems": tie_problems,
                                                "rows": [{"where": r["where"], "text": r["text"], "figures": len(r["figures"])} for r in tied]},
           "checks": checks, "all_checks_pass": bool(all(c["ok"] for c in checks)), "files": files}
    (HERE / MANIFEST_NAME).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c in checks:
        if not c["ok"]:
            print("FAIL", c["check"], json.dumps({k: v for k, v in c.items() if k not in ("check", "ok")})[:500])
    print(f"checks {sum(1 for c in checks if c['ok'])} of {len(checks)} pass | files {len(files)} | manifest sha256 {sha_file(HERE / MANIFEST_NAME)}")
    return 0 if doc["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
