"""Writes `note017_manifest.json` for the Note 017 work (`0.00 CU`; development only; nothing here is validation).

Records SHA-256, size and role of every file of this directory and checks, at the moment of writing:

  * the repository is at the commit of Note 016, no tracked file differs from it apart from the Fellowship index (so
    every frozen folder, every earlier note, `src/`, `tests/`, `scripts/` and `crates/` are byte-identical to that
    commit), and the only untracked paths are this directory, Note 017 and the local paste messages;
  * the pinned verifier, Notes 015 and 016, the patched builder, the unchanged arm, the wheel and its binary have the
    digests on record, and the accelerator in the environment is that binary;
  * step 2: the expectations of the audit were written before its tables were read, before its validation and before
    its run; each result names the script that is on disk; the run is clean and every rebuilt observation equals its
    committed row by digest; every entropy tuple of the audit's rows is a seen one under `1069700|10697005`;
  * step 2, the addition: the expectations of the run of every layer under the covariance of the law of the noise were
    written after the reading of the audit and before that run started; the run is clean in the same way; its rows are
    on seen tuples only;
  * step 3: the self-test and the rehearsal came before the design freeze, with the run script and the statistics
    module the freeze names; the freeze was written before the first unit; the run script, the statistics module and
    the selection script are the files the freeze names; the cut-points were written after the first half was
    gathered and before the second half was; the reading names the freeze, the selection and the tables on disk;
  * every row of the four Part D tables is under `1069600|10696123`, on a parent of its half, and neither reserved
    validation root, nor a pair that was not to be drawn, appears in any table;
  * no script of this directory hands a reserved root to a generator;
  * the repository helper's coordinate-free check passes on this directory, and a stricter scan of every text file
    here, of Note 017, of the index additions and of the paste message finds none of its tokens, no name of the user
    account of this machine, a carriage return only in the files that are kept as they were written (the run logs and
    the schema files the frozen table writer of Note 013 wrote) and (in the prose files) no dollar sign and no at-sign;
  * Note 017, the message for Weaver and the lines for the index are what `note017_build.py` renders from their
    templates and the result files, so every figure and table they quote is the field of a result file.

Nothing outside this directory is written.

    python -B -W error::RuntimeWarning write_note017_manifest.py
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
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note013", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MANIFEST_NAME = "note017_manifest.json"
WORK_ORDER_HEAD = "8189ba6fc589d80d437540f06754bd565e41c31a"
PINNED_VERIFIER_SHA256 = "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9"
NOTE_SHA256 = {"015_*gaal_to_weaver*.md": "59739f7c68ced49b6de916769131336ec9b83d6dbd0dafc41108a67969e3957c", "016_*weaver_to_gaal*.md": "7e774365f212af19f8d0f27e5da374f3dd449d01e4917bed2382e64a0d6b9d44"}
SRC_SHA256 = {"src/vesuvius_lab/round10_11_v2_builder.py": "3a1477f8dd16b420b5b4307af5786c3fcfabc6de6bb61076514ea71292ee0d79", "src/vesuvius_lab/round10_11_candidate_arm.py": "66f34df891bdf9e0d32dbd6c55a81294cbfd86022bc7acff1bb12cdac0d08e82",
              "reports/round10_11_v2_hardening_gate/note016_v2_hardening_gate.json": "a77c623d21a963b2d175fee398d61603153ec6e41ee5b89caa8b971a4b6c2762"}
EXPECTATIONS_SHA256 = "37d57b90b03a61f4dc33f1a5f88ebb2a2f92dd2e0e32ed1cd07a20679e46e0ee"
ORACLE_EXPECTATIONS_SHA256 = "e32eaf93d2c4892af10bb1843a8020192b95f22f12ad2f57e59d0f52d78c362e"
ORACLE_OUTPUTS = ("n17_d43_oracle_rows.csv", "n17_d43_oracle_rows_schema.json", "n17_d43_oracle_stage6.csv", "n17_d43_oracle_stage6_schema.json", "n17_d43_oracle_run_ledger.json", "n17_d43_oracle_run.log", "n17_d43_oracle_analyse.py",
                  "n17_d43_oracle_analysis.json")
ORACLE_POSTHOC = ("n17_d43_oracle_width.py", "n17_d43_oracle_width.json")
WHEEL_REL = "crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"
WHEEL_SHA256 = "740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f"
BINARY_SHA256 = "1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022"
RESERVED = (1070000, 1080000)
NOT_YET = ((1069700, 10697006), (1069600, 10696124))
AUDIT_PAIR, PARTD_PAIR = (1069700, 10697005), (1069600, 10696123)
FORBIDDEN = ("s3" + "://", "vesuvius-challenge" + "-open-data", "vol_origin" + "_zyx", "global" + "_zyx", "valid" + "_origins")
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".log", ".out"}
# Files that hold Windows line endings and are kept byte for byte.  The run logs were written by the shell from the standard
# output of the processes; the schema files of the audit were written by the frozen table writer of Note 013.  Ledgers and
# readings in this directory record the digests of several of them, so none is rewritten.
CRLF_AS_WRITTEN = ("n17_d43_run.log", "n17_d43_oracle_run.log", "n17_partd_run.log", "n17_seen_guard_run.log",
                   "n17_d43_rows_schema.json", "n17_d43_stage6_schema.json", "n17_d43_oracle_rows_schema.json", "n17_d43_oracle_stage6_schema.json")
ALLOWED_UNTRACKED_PREFIXES = ("reports/round10_10_gaal_review/round10_12_note017/", "scratch/fellowship/017_", "scratch/fellowship/005_2026-12-23_gaal_to_weaver_round10_10_review.md", "scratch/fellowship/PASTE_PROMPT_FOR_WEAVER_FROM_GAAL_NOTE_")
ALLOWED_MODIFIED = ("scratch/fellowship/FELLOWSHIP_INDEX.md",)
PAIRS = {"1069700|10697005": "SEEN. All 64 parents were drawn for Notes 013 and 015 and the namespace is spent. Step 2 (the audit of Decision 43) rebuilt 98 units of it from their own tuples and compared every observation with its committed row; "
                             "the self-test, the previews and the rehearsal of step 3 rebuilt further slots of it, some rearranged without noise or with other mixing weights; the regression check of section 6.7 rebuilt the 2,242 slots in which a layer decides. "
                             "Nothing new was drawn.",
         "1069600|10696199": "SEEN. One world of the unit test of the helper in `src/` (Weaver's test namespace), rebuilt by the rehearsal of step 3. Nothing new was drawn.",
         "1069600|10696123": "FRESH for Round 10.12 Part D (approved by Note 016, Decisions 42 and 45; frozen in n17_partd_freeze.json before the draw): 32 parents, three families, two pitches, 86 scenes: 16,512 volumes. With this note the namespace is spent.",
         "1069600|10696124": "NOT DRAWN. Named by Note 016 for a conditional Part H; this note returns under Option A.",
         "1069700|10697006": "NOT DRAWN. Note 016: do not draw yet."}
ROLES = {
    "n17_sync_gate.py": "work order item 1: the repository at the commit of Note 016, the digests its message quotes, the eight module digests of the Stage 3b freeze, Weaver's parity script and the three test files",
    "n17_sync_gate.json": "its result",
    "n17_d43_expectations.py": "work order item 2: the expectations X1 to X9 of the audit and the model of the covariance they rest on; builds no world",
    "n17_d43_expectations.json": "EXPECTATIONS OF THE AUDIT, written before any table was read for it and before any world was replayed",
    "n17_d43_audit.py": "work order item 2: the audit of Decision 43. Parts: tables (counts from the committed rows), validate (four seen units with the covariance function instrumented but unchanged), run (the 98 units with another covariance put in), "
                        "analyse. Seen worlds only",
    "n17_d43_tables.json": "counts from the committed row tables of Notes 013 and 015 by lattice position and direction (expectations X1 and X9)",
    "n17_d43_validate.json": "the validation of the audit's machinery before its run",
    "n17_d43_rows.csv": "ROWS OF THE AUDIT: every layer of the arm on 8,352 seen observations with the covariance of the smoothed station fields put in (a counterfactual on seen worlds; not validation)",
    "n17_d43_rows_schema.json": "column types of that table",
    "n17_d43_stage6.csv": "the Stage 6 quantities of every main call of the audit under the code's covariance, the counterfactual one and the one of the law the noise was drawn from",
    "n17_d43_stage6_schema.json": "column types of that table",
    "n17_d43_run_ledger.json": "the audit run: units, digests against the committed rows, cost",
    "n17_d43_run.log": "the audit run's own log",
    "n17_d43_analyse.py": "the reading of the audit: each expectation beside its outcome",
    "n17_d43_analysis.json": "RESULT OF THE AUDIT",
    "n17_d43_oracle_expectations.py": "an addition to item 2: the expectations Y1 to Y6 of a run of every layer under the covariance of the law the noise was drawn from; builds no world",
    "n17_d43_oracle_expectations.json": "EXPECTATIONS OF THAT RUN, written after the reading of the audit and before the run",
    "n17_d43_oracle_rows.csv": "ROWS OF THAT RUN: every layer of the arm on the same 8,352 seen observations with the covariance of the law of the noise put in (a yardstick on seen worlds, which no evaluator has; not validation)",
    "n17_d43_oracle_rows_schema.json": "column types of that table",
    "n17_d43_oracle_stage6.csv": "the Stage 6 quantities of every main call of that run",
    "n17_d43_oracle_stage6_schema.json": "column types of that table",
    "n17_d43_oracle_run_ledger.json": "that run: units, digests against the committed rows, cost",
    "n17_d43_oracle_run.log": "that run's own log",
    "n17_d43_oracle_analyse.py": "the reading of that run: the three covariances side by side, each expectation beside its outcome",
    "n17_d43_oracle_analysis.json": "RESULT OF THAT RUN",
    "n17_d43_oracle_width.py": "POST HOC, after the reading of that run, seen worlds: tabulates the span of the admissible widths of the profile of each observation under the three covariances, and splits the change of three counts between two "
                               "covariances into the part through the profile statistics and the part past them; builds no world; no bar and no expectation before it",
    "n17_d43_oracle_width.json": "that tabulation",
    "n17_partd.py": "work order item 3: the driver of Round 10.12 Part D. Parts: selftest, preview and rehearsal (seen worlds), freeze, run (resumable), tables",
    "n17_partd_derive.py": "the statistics of Part D derived from a row, the candidate rules and how a cut is read from a sample",
    "n17_partd_selftest.json": "result of the driver's self-test on seen worlds",
    "n17_partd_seen_preview.json": "a preview of the statistics on eight seen slots, made before the freeze and quoted by it",
    "n17_partd_rehearsal.json": "all 86 scenes through both tiers on two seen worlds, before the freeze",
    "n17_partd_freeze.py": "the text of the design freeze: authority, design, statistics, candidates, how the result is read, what a negative ratio means, my predictions, the limits",
    "n17_partd_freeze.json": "DESIGN FREEZE OF PART D, written before any world of 1069600|10696123 was drawn",
    "n17_partd_run.log": "the run's own log: one line a unit",
    "n17_partd_runlog.py": "reads that log: when the run started and ended, how many units it logged, its exit code",
    "n17_partd_runlog.json": "its result",
    "n17_partd_rows_H1_centres.csv": "ROWS OF PART D, first half of the parents, lattice on voxel centres: 8,256 scene-directions (audit root; statistics only; not validation)",
    "n17_partd_rows_H1_halfway.csv": "ROWS OF PART D, first half, lattice half way between voxels: 8,256 scene-directions",
    "n17_partd_rows_H2_centres.csv": "ROWS OF PART D, second half, lattice on voxel centres: 8,256 scene-directions",
    "n17_partd_rows_H2_halfway.csv": "ROWS OF PART D, second half, lattice half way between voxels: 8,256 scene-directions",
    "n17_partd_rows_H1_centres_schema.json": "column types", "n17_partd_rows_H1_halfway_schema.json": "column types", "n17_partd_rows_H2_centres_schema.json": "column types", "n17_partd_rows_H2_halfway_schema.json": "column types",
    "n17_partd_run_ledger_H1.json": "the run, first half: units, volumes, backend, cost, digests of the two tables",
    "n17_partd_run_ledger_H2.json": "the run, second half; names the selection under which it was gathered",
    "n17_partd_select.py": "takes the cut-points from the first half and names the primary operating point of each family by the rule of the freeze; fixed by digest in the freeze",
    "n17_partd_selected.json": "THE CUT-POINTS AND THE PRIMARY OPERATING POINTS, written before any row of the second half was gathered",
    "n17_partd_analyse.py": "the reading of Part D: every operating point on both halves, the distributions, the 5 x 5 matrices, the ratios, each prediction beside its outcome, the rules R1 to R3",
    "n17_partd_analysis.json": "RESULT OF PART D",
    "n17_seen_ratios.py": "POST HOC, for clause (d) of Decision 42: tabulates the lag-drop ratios far below zero in the committed rows of Notes 013 and 015 (seen worlds); builds no world; no bar",
    "n17_seen_ratios.json": "its result",
    "n17_seen_cell14.py": "POST HOC, for the size of Part H: counts oblique shared structure (cell 14) in the committed rows of Notes 013 and 015 by volume (seen worlds); builds no world; no bar, and no cut-point of a guard is taken from it",
    "n17_seen_cell14.json": "its result",
    "n17_partd_posthoc.py": "OUTSIDE THE FREEZE: four further tabulations of the Part D rows for the Part H proposal (S1 to S4), fixed while the run was going on and before any row was read; builds no world; no bar",
    "n17_partd_posthoc_plan.json": "the plan of those tabulations: the digest of their script, written before any table of Part D was gathered",
    "n17_partd_posthoc.json": "their result",
    "n17_partd_addendum.py": "OUTSIDE THE FREEZE AND WEAKER THAN IT: an addendum fixed BETWEEN the two halves of Part D, after the first half had been seen: the guard asked of both directions of a volume (B1 to B5); builds no world; decides nothing",
    "n17_partd_addendum_plan.json": "the plan of the addendum: the digest of its script, its primary operating points from the first half and five predictions, written before any row of the second half was gathered",
    "n17_partd_addendum.json": "its result",
    "n17_partd_addendum2.py": "OUTSIDE THE FREEZE AND WEAKER THAN IT: a second addendum fixed BETWEEN the two halves of Part D, after the plan of the first: three forms of asking a guard of the two directions of a volume "
                              "(the reference and the guard of one direction; the guard of both; the decision of both); builds no world; decides nothing",
    "n17_partd_addendum2_plan.json": "the plan of the second addendum: the digest of its script, its first-half table and five predictions, written before any row of the second half was gathered",
    "n17_partd_addendum2.json": "its result",
    "n17_partd_kinds.py": "OUTSIDE THE FREEZE AND WEAKER THAN IT: a third tabulation fixed BETWEEN the two halves of Part D: the named operating points on each kind of real shift separately (plain shifts, a shift beside static "
                          "shared structure, tilted shifts by direction and slope) and on scenes without a correspondence; builds no world; two expectations that the second half repeats the first",
    "n17_partd_kinds_plan.json": "its plan: the digest of its script, the counts of the first half and two expectations, written before any row of the second half was gathered",
    "n17_partd_kinds.json": "its result",
    "n17_seen_rules_bothdir.py": "POST HOC, seen worlds, for the Part H proposal: the committed scorer of the builder in src/, unchanged, called on the committed rows of Notes 013 and 015 once with the committed columns and once with "
                                 "a both-directions form of a layer as the candidate; builds no world; no bar; a regression check and no more",
    "n17_seen_rules_bothdir.json": "its result; the plan of the second addendum records its digest",
    "n17_seen_guard.py": "POST HOC, seen worlds, for the Part H proposal: rebuilds the slots of 1069700|10697005 in which a layer decides (a replay checked against the stage's digests; nothing new drawn), computes the "
                         "station lags of Part D there, and gives the committed scorer an operating point of Part D as the guard; cut-points are those of the first half of Part D; no bar; a regression check and no more",
    "n17_seen_guard_plan.json": "its plan: operating points, forms and five expectations, written before any of its units and before any row of the second half of Part D was gathered",
    "n17_seen_guard_run.log": "its run's own log",
    "n17_seen_guard_run_ledger.json": "its run ledger: slots rebuilt, observations checked against the stage's digests, seconds",
    "n17_seen_guard_stats.csv": "the station lags of every volume-direction it computed (seen worlds)",
    "n17_seen_guard_stats_schema.json": "the column types of that table",
    "n17_seen_guard.json": "its result: the stop rules with each operating point as the guard, the regression rows of Decision 40, the expectations marked",
    "n17_seen_guard_cell9.py": "POST HOC, seen worlds: looks at the two slots of cell 9 whose observations the replay found differing from the stage, and shows that only the observation digest differs and that every such observation carries the "
                               "trim flag of Note 016 (Decisions 30 and 31); builds two seen slots again; no bar",
    "n17_seen_guard_cell9.json": "its result",
    "n17_followup.py": "POST HOC IN FULL, designed after the regression check had failed its yield expectations: splits the guard of Part D into its two conditions by cell on the seen rows, and reads a rule with two ways through "
                       "(the lag test with a light intercept guard, or a primary of Part D) on the seen rows and on both halves of Part D; cut-points are those of the first half of Part D, the form of the rule was prompted by seen rows; "
                       "builds no world; no bar; decides nothing",
    "n17_followup.json": "its result",
    "n17_seen_pairs.py": "POST HOC, seen worlds: puts the committed rows of Notes 013 and 015 side by side by volume, proposal and direction, and counts what a both-directions rule would have kept; builds no world; no bar; a regression check and no more",
    "n17_seen_pairs.json": "its result",
    "n17_parth_basis.py": "POST HOC, seen worlds, for the Part H proposal: cell 14 of the committed rows of Notes 013 and 015 by volume, split by share and slope and by share and family, and the seconds an evaluation took; builds no world; no bar",
    "n17_parth_basis.json": "its result",
    "n17_parth_proposal.py": "the arithmetic of the Part H proposal: sizes and costs of its two stages from measured seconds and counts; builds no world, draws nothing; no bar and no selection",
    "n17_parth_proposal.json": "its result",
    "write_note017_results.py": "lays the figures of the result files out as NOTE017_RESULTS.md and holds the named tables the note quotes; computes nothing of its own beyond fractions from two counts",
    "NOTE017_RESULTS.md": "the tables behind Note 017 (generated from the result files)",
    "note017_template.md": "the prose of Note 017 with named places for its figures and tables",
    "note017_index_template.md": "the lines this note adds to the Fellowship index, with named places for their figures",
    "note017_paste_template.txt": "the message for Weaver, with named places for its figures",
    "note017_build.py": "fills the named places from the result files and writes Note 017 and the message; called again by this manifest writer",
    "write_note017_manifest.py": "this manifest writer",
}
OPTIONAL = ("n17_partd_posthoc2.py", "n17_partd_posthoc2.json") + ORACLE_OUTPUTS + ORACLE_POSTHOC


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*args: str) -> str:
    # the output is decoded as UTF-8 whatever the code page of the console is: the index lines hold characters outside ASCII
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def load(name: str) -> Any:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def main() -> int:
    import gaal_probe_common as G
    import n17_partd as R
    import note017_build as B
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
    check("the repository is at the commit of Note 016, which the work order names", head == WORK_ORDER_HEAD, head=head, branch=branch)
    check("no tracked file differs from that commit apart from the Fellowship index", all(m in ALLOWED_MODIFIED for m in modified), modified=modified)
    stray = [u for u in untracked if not u.startswith(ALLOWED_UNTRACKED_PREFIXES)]
    check("the only untracked paths are this directory, Note 017 and the local paste messages", not stray, stray=stray, untracked_outside_this_directory=[u for u in untracked if not u.startswith(ALLOWED_UNTRACKED_PREFIXES[0])])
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
    check("the patched builder, the unchanged arm and Weaver's gate report have the digests Note 016 names", all(sha_file(REPO / n) == d for n, d in SRC_SHA256.items()))
    wheel = REPO / WHEEL_REL
    with zipfile.ZipFile(wheel) as z:
        pyd = [n for n in z.namelist() if n.endswith(".pyd")]
        inner = hashlib.sha256(z.read(pyd[0])).hexdigest() if len(pyd) == 1 else None
    import vesuvius_fast

    inst_pyd = sorted(Path(vesuvius_fast.__file__).resolve().parent.glob("*.pyd"))
    check("the committed wheel and its binary have the digests on record", sha_file(wheel) == WHEEL_SHA256 and inner == BINARY_SHA256)
    check("the accelerator in the environment is the binary of the committed wheel", len(inst_pyd) == 1 and sha_file(inst_pyd[0]) == BINARY_SHA256)

    # ---- step 1
    gate = load("n17_sync_gate.json")
    check("the sync gate was written by the script on disk and all of its claims hold", gate["all_claims_hold"] is True and all(c["ok"] for c in gate["claims"]) and gate["script_sha256"] == sha_file(HERE / "n17_sync_gate.py"),
          claims=len(gate["claims"]), written=gate["written_utc"])

    # ---- step 2: the audit
    ex, tb, val, led, an = load("n17_d43_expectations.json"), load("n17_d43_tables.json"), load("n17_d43_validate.json"), load("n17_d43_run_ledger.json"), load("n17_d43_analysis.json")
    audit_sha, exp_sha = sha_file(HERE / "n17_d43_audit.py"), sha_file(HERE / "n17_d43_expectations.json")
    check("the expectations of the audit have the digest recorded when they were written, and their script is on disk unchanged", exp_sha == EXPECTATIONS_SHA256 and ex["script_sha256"] == sha_file(HERE / "n17_d43_expectations.py"))
    check("the expectations were written after the sync gate and before the tables were read, before the validation and before the run",
          gate["written_utc"] <= ex["written_utc"] < min(tb["first_read_utc"] if "first_read_utc" in tb else tb["written_utc"], val["written_utc"], led["written_utc"]),
          expectations=ex["written_utc"], tables=tb.get("first_read_utc", tb["written_utc"]), validation=val["written_utc"], run_ended=led["written_utc"])
    check("the tables, the validation, the run and the reading name these expectations", tb["expectations_file_sha256"] == val["expectations_file_sha256"] == led["expectations_file_sha256"] == an["inputs"]["n17_d43_expectations.json"] == exp_sha)
    check("the validation and the run were written by the audit script that is on disk", val["script_sha256"] == led["script_sha256"] == audit_sha, on_disk=audit_sha[:12])
    import contextlib
    import io

    import n17_d43_audit as A

    captured: dict[str, Any] = {}
    keep = A.write_json
    A.write_json = lambda path, obj: captured.__setitem__(Path(path).name, json.loads(json.dumps(obj, default=A._default)))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            A.part_tables()
    finally:
        A.write_json = keep
    again = captured.get("n17_d43_tables.json", {})
    differing = sorted(k for k in set(tb) | set(again) if k not in ("script_sha256", "written_utc") and tb.get(k) != again.get(k))
    check("the tables of the committed rows were written by an earlier state of the audit script (its `validate` and `run` parts were finished afterwards), and the script on disk reproduces that file field for field apart from its own digest and the time",
          bool(again) and not differing and tb["script_sha256"] != audit_sha, tables_script=tb["script_sha256"][:12], on_disk=audit_sha[:12], fields_compared=len(again) - 2, differing=differing)
    check("the validation holds and came before the run, and the run names it", val["all_hold"] is True and val["written_utc"] < led["written_utc"] and led["validation_sha256"] == sha_file(HERE / "n17_d43_validate.json"))
    dg = led["digests_against_the_committed_rows"]
    check("the audit run is clean: 98 units, 8,352 observations on the backend rust, each equal to its committed row by digest, and no evaluation raised",
          led["clean"] is True and led["units"] == 98 and led["observations"] == 8352 == dg["rows_compared"] and dg["rows_whose_digests_differ_or_are_missing"] == 0 and led["resolved_backend"] == ["rust"] and led["evaluations_that_raised"] == 0)
    check("the two tables of the audit are the ones its ledger names", all(sha_file(HERE / n) == d for n, d in led["tables"].items()), tables=sorted(led["tables"]))
    check("the reading of the audit was written by the script on disk from the files on disk", an["script_sha256"] == sha_file(HERE / "n17_d43_analyse.py") and all(sha_file(HERE / n) == d for n, d in an["inputs"].items()), inputs=sorted(an["inputs"]))
    # a number standing by itself: not inside a longer number, a decimal fraction or a hexadecimal digest
    word = re.compile(r"(?<![0-9A-Fa-f.])(?:%s)(?![0-9A-Fa-f.])" % "|".join(str(r) for r in RESERVED))
    not_yet_word = re.compile(r"(?<![0-9A-Fa-f.])(?:%s)(?![0-9A-Fa-f.])" % "|".join(str(ns) for _, ns in NOT_YET))
    committed: dict[tuple, set[str]] = {}  # an entropy tuple names a slot, and a slot holds several volumes
    for folder, pattern in ((REVIEW / "round10_11_note013", "n13_stage3a_rows.csv"), (REVIEW / "round10_11_note015", "n15_stage3b_rows_B*.csv")):
        for p in sorted(folder.glob(pattern)):
            with p.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    committed.setdefault(tuple(json.loads(row["entropy_tuple"])), set()).add(row["volume_sha256_16"])
    n = bad_pair = unseen = hits = 0
    with (HERE / "n17_d43_rows.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n += 1
            t = tuple(json.loads(row["entropy_tuple"]))
            bad_pair += int((t[0], t[1]) != AUDIT_PAIR or (int(row["root"]), int(row["namespace"])) != AUDIT_PAIR)
            unseen += int(row["volume_sha256_16"] not in committed.get(t, ()))
            hits += int(any(int(x) in RESERVED for x in t))
    raw = (HERE / "n17_d43_rows.csv").read_text(encoding="utf-8") + (HERE / "n17_d43_stage6.csv").read_text(encoding="utf-8")
    check("every row of the audit is under 1069700|10697005, on an entropy tuple of a committed row of Notes 013 and 015 with the same volume digest, and no reserved root appears in its tables",
          n == 8352 and bad_pair == 0 and unseen == 0 and hits == 0 and len(word.findall(raw)) == 0, rows=n, committed_tuples=len(committed), rows_on_an_unseen_tuple_or_volume=unseen)

    # ---- step 2, the addition: every layer under the covariance of the law of the noise
    oex = load("n17_d43_oracle_expectations.json")
    oexp_sha = sha_file(HERE / "n17_d43_oracle_expectations.json")
    check("the expectations of the run under the law of the noise have the digest recorded when they were written, their script is on disk unchanged, and they were written after the reading of the audit, from the files that are on disk",
          oexp_sha == ORACLE_EXPECTATIONS_SHA256 and oex["script_sha256"] == sha_file(HERE / "n17_d43_oracle_expectations.py") and an["written_utc"] <= oex["written_utc"] and all(sha_file(HERE / nm) == dgst for nm, dgst in oex["inputs"].items()),
          reading_of_the_audit=an["written_utc"], expectations=oex["written_utc"])
    oracle_present = [nm for nm in ORACLE_OUTPUTS if (HERE / nm).exists()]
    oracle_ran = len(oracle_present) == len(ORACLE_OUTPUTS)
    check("the run under the law of the noise left all of its files, or it was not made and left only its reading script", oracle_ran or oracle_present in ([], ["n17_d43_oracle_analyse.py"]), present=oracle_present)
    oracle_doc: Any = None
    if oracle_ran:
        lo, oa = load("n17_d43_oracle_run_ledger.json"), load("n17_d43_oracle_analysis.json")
        olog = [ln for ln in (HERE / "n17_d43_oracle_run.log").read_text(encoding="utf-8").splitlines() if re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z ", ln)]
        dgo = lo["digests_against_the_committed_rows"]
        check("that run started after its expectations were written, was made by the audit script on disk, and is clean: 98 units, 8,352 observations on the backend rust, each equal to its committed row by digest, and no evaluation raised",
              bool(olog) and oex["written_utc"] < olog[0][:20] and lo["script_sha256"] == audit_sha and lo["clean"] is True and lo["units"] == 98 and lo["observations"] == 8352 == dgo["rows_compared"]
              and dgo["rows_whose_digests_differ_or_are_missing"] == 0 and lo["resolved_backend"] == ["rust"] and lo["evaluations_that_raised"] == 0 and "law the builder drew the noise from" in lo["covariance_put_in"]
              and lo["validation_sha256"] == sha_file(HERE / "n17_d43_validate.json"), expectations=oex["written_utc"], started=olog[0][:20] if olog else None, ended=lo["written_utc"])
        check("the two tables of that run are the ones its ledger names", all(sha_file(HERE / nm) == dgst for nm, dgst in lo["tables"].items()), tables=sorted(lo["tables"]))
        check("the reading of that run was written by the script on disk from the files on disk, after the run", oa["script_sha256"] == sha_file(HERE / "n17_d43_oracle_analyse.py") and all(sha_file(HERE / nm) == dgst for nm, dgst in oa["inputs"].items())
              and oa["expectations_written_utc"] == oex["written_utc"] and oa["written_utc"] >= lo["written_utc"], inputs=sorted(oa["inputs"]))
        n = bad_pair = unseen = hits = 0
        with (HERE / "n17_d43_oracle_rows.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                n += 1
                t = tuple(json.loads(row["entropy_tuple"]))
                bad_pair += int((t[0], t[1]) != AUDIT_PAIR or (int(row["root"]), int(row["namespace"])) != AUDIT_PAIR)
                unseen += int(row["volume_sha256_16"] not in committed.get(t, ()))
                hits += int(any(int(x) in RESERVED for x in t))
        raw = (HERE / "n17_d43_oracle_rows.csv").read_text(encoding="utf-8") + (HERE / "n17_d43_oracle_stage6.csv").read_text(encoding="utf-8")
        check("every row of that run is under 1069700|10697005, on an entropy tuple of a committed row of Notes 013 and 015 with the same volume digest, and no reserved root appears in its tables",
              n == 8352 and bad_pair == 0 and unseen == 0 and hits == 0 and len(word.findall(raw)) == 0, rows=n, rows_on_an_unseen_tuple_or_volume=unseen)
        width_present = [nm for nm in ORACLE_POSTHOC if (HERE / nm).exists()]
        check("the post hoc tabulation of that run is here with its script, or neither is", len(width_present) in (0, len(ORACLE_POSTHOC)), present=width_present)
        if len(width_present) == len(ORACLE_POSTHOC):
            ow = load("n17_d43_oracle_width.json")
            agree = ow["the_counts_agree_with_the_reading_of_the_run"]
            check("the post hoc tabulation of the admissible widths was written by the script on disk from the files on disk, after the reading of that run, on the 8,256 rows of the sample, and its counts are those of the reading",
                  ow["script_sha256"] == sha_file(HERE / "n17_d43_oracle_width.py") and ow["audit_script_sha256"] == audit_sha and all(sha_file(HERE / nm) == dgst for nm, dgst in ow["inputs"].items())
                  and ow["written_utc"] >= oa["written_utc"] == ow["reading_of_the_third_run_written_utc"] and ow["observations"] == 8256
                  and agree["Y2_[as committed, counterfactual, law of the noise]"] == agree["Y2_in_the_reading"] == [oa["Y2"]["total_as_committed"], oa["Y2"]["total_under_the_counterfactual"], oa["Y2"]["total"]]
                  and agree["Y4_[as committed, counterfactual, law of the noise]"] == agree["Y4_in_the_reading"]
                  and agree["signed_by_the_reference_under_the_law_of_the_noise"] == agree["signed_in_the_reading"] == sum(oa["Y1"]["signed_by_combination"]),
                  reading=oa["written_utc"], tabulation=ow["written_utc"], inputs=sorted(ow["inputs"]))
        oracle_doc = {"expectations_sha256": oexp_sha, "expectations_written_utc": oex["written_utc"], "run_started_utc": olog[0][:20], "run_ended_utc": lo["written_utc"], "analysis_sha256": sha_file(HERE / "n17_d43_oracle_analysis.json"),
                      "expectations_[id,holds]": oa["expectations_[id,holds]"], "core_hours": round(lo["core_seconds_units"] / 3600.0, 2),
                      "post_hoc_tabulation_of_the_admissible_widths": None if len(width_present) != len(ORACLE_POSTHOC) else {"written_utc": ow["written_utc"], "sha256": sha_file(HERE / "n17_d43_oracle_width.json")}}

    # ---- step 3: Part D
    st, rh, pv, fz = load("n17_partd_selftest.json"), load("n17_partd_rehearsal.json"), load("n17_partd_seen_preview.json"), load("n17_partd_freeze.json")
    l1, l2, sel, pa = load("n17_partd_run_ledger_H1.json"), load("n17_partd_run_ledger_H2.json"), load("n17_partd_selected.json"), load("n17_partd_analysis.json")
    d = fz["digests"]
    run_sha, der_sha, sel_sha, fz_sha = sha_file(HERE / "n17_partd.py"), sha_file(HERE / "n17_partd_derive.py"), sha_file(HERE / "n17_partd_select.py"), sha_file(HERE / "n17_partd_freeze.json")
    check("the self-test and the rehearsal came before the freeze, with the run script and the statistics module the freeze names, and every claim of theirs holds",
          st["written_utc"] <= rh["written_utc"] <= fz["written_utc"] and st["all_claims_hold"] is True and all(c["holds"] for c in st["claims"]) and rh["all_86_scenes_passed_through_both_tiers_in_both_directions"] is True
          and st["script_sha256"] == rh["script_sha256"] == fz["script_sha256"] == run_sha and st["derive_sha256"] == rh["derive_sha256"] == fz["derive_sha256"] == der_sha
          and d["selftest_sha256"] == sha_file(HERE / "n17_partd_selftest.json") and d["rehearsal_sha256"] == sha_file(HERE / "n17_partd_rehearsal.json"), selftest=st["written_utc"], rehearsal=rh["written_utc"], freeze=fz["written_utc"])
    check("the preview the freeze quotes is on disk unchanged, and the freeze says with which earlier state of the scripts it was made",
          d["seen_preview_sha256"] == sha_file(HERE / "n17_partd_seen_preview.json") and d["seen_preview_script_sha256"] == pv["script_sha256"] and d["seen_preview_derive_sha256"] == pv["derive_sha256"] and pv["written_utc"] <= fz["written_utc"])
    check("the rehearsal and the self-test built seen worlds only", sorted(tuple(t[:2]) for t in rh["entropy_tuples_used_[root,namespace,parent,stream code]"]) == sorted([(1069600, 10696199), AUDIT_PAIR]),
          tuples=rh["entropy_tuples_used_[root,namespace,parent,stream code]"])
    check("the freeze script, the selection script, the builder and the arm are the files the freeze names",
          d["freeze_script_sha256"] == sha_file(HERE / "n17_partd_freeze.py") and d["select_script_sha256"] == sel_sha and d["builder_sha256"] == sha_file(REPO / "src/vesuvius_lab/round10_11_v2_builder.py")
          and d["candidate_arm_sha256"] == sha_file(REPO / "src/vesuvius_lab/round10_11_candidate_arm.py") and d["repository_head"] == head)
    log = (HERE / "n17_partd_run.log").read_text(encoding="utf-8").splitlines()
    first = log[0] if log else ""
    finished = [ln for ln in log if " done " in ln]
    check("the freeze was written before the run started: the first line of the run's log names the freeze, a later time and no unit done",
          fz["written_utc"] < first[:20] and f"freeze written {fz['written_utc']}" in first and " 0 done" in first and len(finished) >= 192 and finished[0][:20] > fz["written_utc"], freeze=fz["written_utc"], first_line=first, units_logged=len(finished))
    rl = load("n17_partd_runlog.json")
    check("the reading of the run's log was made by the script on disk from the log on disk: 192 distinct units logged as done, every invocation ended with exit code 0, and the only line of another form is the driver's closing line of each invocation",
          rl["script_sha256"] == sha_file(HERE / "n17_partd_runlog.py") and rl["log_sha256"] == sha_file(HERE / "n17_partd_run.log") and rl["distinct_units_logged_as_done"] == 192 and rl["exit_codes_all_zero"] is True
          and rl["freeze_written_before_the_start"] is True and len(rl["lines_of_another_form"]) <= rl["invocations"] and all("all units present; wall seconds of this invocation" in ln for ln in rl["lines_of_another_form"]),
          lines_of_another_form=rl["lines_of_another_form"], invocations=rl["invocations"], started=rl["started_utc"], last_unit=rl["last_unit_done_utc"], exits=rl["exit_lines_[code,time]"])
    for h, led_h in (("H1", l1), ("H2", l2)):
        check(f"the run ledger of {h} is clean, names the freeze and the run script, and its two tables are on disk as it names them",
              led_h["clean"] is True and led_h["freeze_sha256"] == fz_sha and led_h["script_sha256"] == run_sha and led_h["units"] == 96 and led_h["volumes"] == 8256 and led_h["scene_directions"] == 16512
              and led_h["resolved_backend"] == ["rust"] and led_h["rows_whose_arm_raised"] == 0 and all(sha_file(HERE / n) == e["sha256"] for n, e in led_h["tables"].items()),
              rows_without_a_full_stack=led_h["rows_without_a_full_stack"], written=led_h["written_utc"])
    check("the cut-points were written after the first half was gathered and before the second half was, by the selection script the freeze names, on the tables of the first half that are on disk",
          l1["written_utc"] <= sel["written_utc"] <= l2["written_utc"] and sel["second_half_tables_present_when_written"] is False and sel["select_script_sha256"] == sel_sha and sel["freeze_sha256"] == fz_sha
          and sel["derive_sha256"] == der_sha and sel["run_ledger_H1_sha256"] == sha_file(HERE / "n17_partd_run_ledger_H1.json") and sel["tables_H1"] == l1["tables"] and l1["selected_sha256_when_gathered"] is None
          and l2["selected_sha256_when_gathered"] == sha_file(HERE / "n17_partd_selected.json"), first_half=l1["written_utc"], selection=sel["written_utc"], second_half=l2["written_utc"],
          second_half_units_on_disk_when_the_selection_was_written=sel["second_half_units_on_disk_when_written"])
    same_reader = d["analyse_script_sha256_at_the_freeze"] == sha_file(HERE / "n17_partd_analyse.py")
    check("the reading of Part D names the freeze, the selection, the statistics module and the selection script on disk, was written by the reading script on disk, and judges the predictions on the numbers the freeze holds",
          pa["freeze_sha256"] == fz_sha and pa["selected_sha256"] == sha_file(HERE / "n17_partd_selected.json") and pa["derive_sha256"] == der_sha and pa["select_script_sha256"] == sel_sha
          and pa["analyse_script_sha256"] == sha_file(HERE / "n17_partd_analyse.py") and pa["written_utc"] >= l2["written_utc"] and [p["id"] for p in pa["predictions"]] == [p["id"] for p in fz["predictions"]] == list(fz["prediction_numbers"]),
          reading_script_unchanged_since_the_freeze=same_reader)
    pl, ph = load("n17_partd_posthoc_plan.json"), load("n17_partd_posthoc.json")
    ph_sha = sha_file(HERE / "n17_partd_posthoc.py")
    check("the four further tabulations (S1 to S4) were fixed before any table of Part D was gathered: their plan names the script on disk, was written before the ledger of the first half, and their result was written after the reading of the freeze",
          pl["script_sha256"] == ph_sha == ph["script_sha256"] and ph["script_is_the_one_the_plan_names"] is True and pl["tables_or_readings_of_part_d_present_when_written"] == [] and fz["written_utc"] < pl["written_utc"] < l1["written_utc"]
          and ph["plan_sha256"] == sha_file(HERE / "n17_partd_posthoc_plan.json") and ph["selected_sha256"] == sha_file(HERE / "n17_partd_selected.json") and ph["analysis_sha256"] == sha_file(HERE / "n17_partd_analysis.json")
          and ph["written_utc"] >= pa["written_utc"], plan=pl["written_utc"], units_on_disk_when_the_plan_was_written=pl["unit_files_on_disk_when_written"], result=ph["written_utc"])
    apl, ad = load("n17_partd_addendum_plan.json"), load("n17_partd_addendum.json")
    ad_sha = sha_file(HERE / "n17_partd_addendum.py")
    check("the addendum (the guard asked of both directions) was fixed between the two halves: its plan names the script on disk and the selection, was written after the selection and before the ledger of the second half with no table or "
          "reading of the second half present, its result was written after the reading of the freeze, and the first-half table of the plan is reproduced",
          apl["script_sha256"] == ad_sha == ad["script_sha256"] and ad["script_is_the_one_the_plan_names"] is True and apl["tables_or_readings_of_the_second_half_present_when_written"] == []
          and apl["selected_sha256"] == sha_file(HERE / "n17_partd_selected.json") == ad["selected_sha256"] and sel["written_utc"] < apl["written_utc"] < l2["written_utc"]
          and ad["plan_sha256"] == sha_file(HERE / "n17_partd_addendum_plan.json") and ad["analysis_sha256"] == sha_file(HERE / "n17_partd_analysis.json") and ad["written_utc"] >= pa["written_utc"]
          and ad["the_first_half_table_of_the_plan_is_reproduced"] is True and [p["id"] for p in ad["predictions"]] == [p["id"] for p in apl["predictions"]],
          plan=apl["written_utc"], second_half_units_on_disk_when_the_plan_was_written=apl["unit_files_of_the_second_half_on_disk_when_written"], result=ad["written_utc"])
    apl2, ad2 = load("n17_partd_addendum2_plan.json"), load("n17_partd_addendum2.json")
    ad2_sha = sha_file(HERE / "n17_partd_addendum2.py")
    check("the second addendum (three forms of asking a guard of the two directions) was fixed between the two halves: its plan names the script on disk, the selection, the plan of the first addendum and the stop-rule reading on seen rows, "
          "was written after the plan of the first addendum and before the ledger of the second half with no table or reading of the second half present, its result was written after the reading of the freeze, and the first-half table "
          "of the plan is reproduced",
          apl2["script_sha256"] == ad2_sha == ad2["script_sha256"] and ad2["script_is_the_one_the_plan_names"] is True and apl2["tables_or_readings_of_the_second_half_present_when_written"] == []
          and apl2["selected_sha256"] == sha_file(HERE / "n17_partd_selected.json") == ad2["selected_sha256"] and apl2["first_addendum_plan_sha256"] == sha_file(HERE / "n17_partd_addendum_plan.json")
          and apl2["first_addendum_script_sha256"] == ad_sha and apl2["seen_rules_file_sha256"] == sha_file(HERE / "n17_seen_rules_bothdir.json") and apl["written_utc"] < apl2["written_utc"] < l2["written_utc"]
          and ad2["plan_sha256"] == sha_file(HERE / "n17_partd_addendum2_plan.json") and ad2["analysis_sha256"] == sha_file(HERE / "n17_partd_analysis.json") and ad2["written_utc"] >= pa["written_utc"]
          and ad2["the_first_half_table_of_the_plan_is_reproduced"] is True and [p["id"] for p in ad2["predictions"]] == [p["id"] for p in apl2["predictions"]],
          plan=apl2["written_utc"], second_half_units_on_disk_when_the_plan_was_written=apl2["unit_files_of_the_second_half_on_disk_when_written"], result=ad2["written_utc"])
    kpl, kd = load("n17_partd_kinds_plan.json"), load("n17_partd_kinds.json")
    kd_sha = sha_file(HERE / "n17_partd_kinds.py")
    check("the tabulation by kind of real shift was fixed between the two halves: its plan names the script on disk, the selection and the plans of the two addenda and of the regression check on seen rows, was written after them and "
          "before the ledger of the second half with no table or reading of the second half present, its result was written after the reading of the freeze, and the counts of the first half in the plan are reproduced",
          kpl["script_sha256"] == kd_sha == kd["script_sha256"] and kd["script_is_the_one_the_plan_names"] is True and kpl["tables_or_readings_of_the_second_half_present_when_written"] == []
          and kpl["selected_sha256"] == sha_file(HERE / "n17_partd_selected.json") == kd["selected_sha256"] and kpl["first_addendum_plan_sha256"] == sha_file(HERE / "n17_partd_addendum_plan.json")
          and kpl["second_addendum_plan_sha256"] == sha_file(HERE / "n17_partd_addendum2_plan.json") and kpl["seen_guard_plan_sha256"] == sha_file(HERE / "n17_seen_guard_plan.json")
          and apl2["written_utc"] < kpl["written_utc"] < l2["written_utc"] and kd["plan_sha256"] == sha_file(HERE / "n17_partd_kinds_plan.json") and kd["analysis_sha256"] == sha_file(HERE / "n17_partd_analysis.json")
          and kd["written_utc"] >= pa["written_utc"] and kd["first_half"] == kpl["first_half"] and [e["id"] for e in kd["expectations"]] == [e["id"] for e in kpl["expectations"]],
          plan=kpl["written_utc"], second_half_units_on_disk_when_the_plan_was_written=kpl["unit_files_of_the_second_half_on_disk_when_written"], result=kd["written_utc"])
    pp = load("n17_parth_proposal.json")
    check("the arithmetic of the Part H proposal was written by the script on disk from the files on disk: the four committed tables, the basis file, the two run ledgers and the run-log summary of Part D, the reading of the freeze and the follow-up of the regression check",
          pp["script_sha256"] == sha_file(HERE / "n17_parth_proposal.py") and all(sha_file(HERE / n) == d for n, d in pp["inputs_sha256"].items()) and pp["rows"] == 62720 and pp["parents_in_the_rows"] == 64
          and len(pp["tables_read"]) == 4 and all(sha_file(next(REVIEW.glob(f"round10_11_note01[35]/{n}"))) == dgst for n, dgst in pp["tables_read"].items()), inputs=sorted(pp["inputs_sha256"]), written=pp["written_utc"])
    rb = load("n17_seen_rules_bothdir.json")
    check("the stop-rule reading on seen rows was written by the script on disk from the four committed tables with the scorer of the builder of Note 016, and its reading with the committed columns is the pooled reading of Note 015: "
          "62,720 rows on 64 parents, 31,360 pairs of directions, three false rows in parent 43",
          rb["script_sha256"] == sha_file(HERE / "n17_seen_rules_bothdir.py") and rb["rows"] == 62720 and rb["pairs_of_directions"] == 31360 and rb["parents_in_the_rows"] == 64 and rb["builder_is_the_one_of_note_016"] is True
          and rb["builder_sha256"] == sha_file(REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py") and rb["the_committed_reading_is_reproduced"]["as_note_015_reports_it"] is True
          and rb["written_utc"] < apl2["written_utc"] and all(sha_file(next(REVIEW.glob(f"round10_11_note01[35]/{n}"))) == dgst for n, dgst in rb["tables_read"].items()), tables=sorted(rb["tables_read"]), written=rb["written_utc"])
    sg, sgp, sgl, sg9 = load("n17_seen_guard.json"), load("n17_seen_guard_plan.json"), load("n17_seen_guard_run_ledger.json"), load("n17_seen_guard_cell9.json")
    with (HERE / "n17_seen_guard_stats.csv").open(newline="", encoding="utf-8") as fh:
        sg_pairs = sorted({(int(r["root"]), int(r["namespace"])) for r in csv.DictReader(fh)})
    check("the regression check on seen rows: its plan was written before any of its units and before the ledger of the second half of Part D, with no table or reading of the second half present; it names the selection, the plan of the "
          "first addendum, the Part D script and the derivation on disk; every rebuilt observation equals the stage's digests but twelve, in two slots of cell 9, whose proposal masks the builder of Note 016 trims (Decisions 30 and 31): there the volumes are equal and only the observation "
          "digest differs; only worlds of 1069700|10697005 are in its table; the committed reading of Note 015 is reproduced with the "
          "scorer of the builder of Note 016",
          sgp["tables_or_readings_of_the_second_half_of_part_d_present_when_written"] == [] and sgp["written_utc"] < l2["written_utc"] and sgp["written_utc"] < sgl["written_utc"] <= sg["written_utc"]
          and sgp["selected_sha256"] == sha_file(HERE / "n17_partd_selected.json") and sgp["first_addendum_plan_sha256"] == sha_file(HERE / "n17_partd_addendum_plan.json")
          and sgp["partd_script_sha256"] == sha_file(HERE / "n17_partd.py") and sgp["derive_sha256"] == sha_file(HERE / "n17_partd_derive.py")
          and sg["plan_sha256"] == sha_file(HERE / "n17_seen_guard_plan.json") and sg["script_sha256"] == sha_file(HERE / "n17_seen_guard.py") == sgl["script_sha256"] and sg["run_ledger_sha256"] == sha_file(HERE / "n17_seen_guard_run_ledger.json")
          and sgl["observations_that_differ_from_the_stage"] == 12 and [s9[3] for s9 in sgl["slots_with_a_differing_observation"]] == [9, 9] and sg9["slots_the_replay_found_differing"] == sg9["slots_looked_at"] == 2
          and sg9["every_one_is_a_slot_of_cell_9"] is True and sg9["the_only_field_that_differs_is_the_observation_digest"] is True and sg9["every_observation_of_them_carries_the_trim_flag_of_note_016"] is True
          and sg9["builder_is_the_one_of_note_016"] is True and sg9["run_ledger_sha256"] == sha_file(HERE / "n17_seen_guard_run_ledger.json") and sg9["script_sha256"] == sha_file(HERE / "n17_seen_guard_cell9.py")
          and sgl["slots"] == sgp["slots_to_rebuild"] and sgl["volume_directions_computed"] >= 2 * sgp["volumes_to_compute_in_both_directions"]
          and sgl["resolved_backend"] == ["rust"] and sgl["table"]["n17_seen_guard_stats.csv"]["sha256"] == sha_file(HERE / "n17_seen_guard_stats.csv") and sg_pairs == [(1069700, 10697005)]
          and sg["rows"] == 62720 and sg["parents_in_the_rows"] == 64 and sg["the_committed_reading_is_reproduced"] is True and sg["builder_is_the_one_of_note_016"] is True
          and sg["builder_sha256"] == sha_file(REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py") and all(sha_file(next(REVIEW.glob(f"round10_11_note01[35]/{n}"))) == dgst for n, dgst in sgp["tables_read"].items())
          and [e["id"] for e in sg["expectations"]] == sorted(sgp["expectations"]),
          plan=sgp["written_utc"], earlier_plans=sgp["earlier_plans"], script_is_the_one_the_plan_names=sg["script_is_the_one_the_plan_names"], slots=sgl["slots"], volume_directions=sgl["volume_directions_computed"],
          raised=sgl["volume_directions_whose_station_lags_raised"], expectations=sg["expectations_[id,held]"], differing_slots=sgl["slots_with_a_differing_observation"])
    fu = load("n17_followup.json")
    check("the follow-up of the regression check is post hoc in full: it was written after the reading of the regression check, by the script on disk, from the plan, the selection, the reading and the ledger of the regression check and the "
          "reading of Part D that are on disk; it reads the 62,720 committed rows and the 2,242 rebuilt slots with the scorer of the builder of Note 016 and draws nothing",
          fu["script_sha256"] == sha_file(HERE / "n17_followup.py") and all(sha_file(HERE / nm) == dgst for nm, dgst in fu["inputs_sha256"].items()) and fu["written_utc"] > sg["written_utc"] and fu["written_utc"] > pa["written_utc"]
          and fu["seen_rows_of_1069700_10697005"]["rows"] == 62720 and fu["seen_rows_of_1069700_10697005"]["slots_rebuilt"] == sgl["slots"]
          and fu["seen_rows_of_1069700_10697005"]["builder_sha256"] == sha_file(REPO / "src" / "vesuvius_lab" / "round10_11_v2_builder.py"),
          regression_check_read=sg["written_utc"], follow_up=fu["written_utc"], inputs=sorted(fu["inputs_sha256"]))
    spj = load("n17_seen_pairs.json")
    check("the tabulation by pair of directions was written by the script on disk from the four committed tables: 62,720 rows of 1069700|10697005 on 64 parents, 31,360 pairs of directions",
          spj["script_sha256"] == sha_file(HERE / "n17_seen_pairs.py") and spj["rows"] == 62720 and spj["pairs_of_directions"] == 31360 and spj["pairs_in_the_rows"] == [list(AUDIT_PAIR)] and spj["parents_in_the_rows"] == 64
          and all(sha_file(next(REVIEW.glob(f"round10_11_note01[35]/{n}"))) == dgst for n, dgst in spj["tables_read"].items()), tables=sorted(spj["tables_read"]))
    hb = load("n17_parth_basis.json")
    check("the basis of the Part H proposal was written by the script on disk from the four committed tables: 62,720 rows of 1069700|10697005 on 64 parents, 4,096 volumes of cell 14",
          hb["script_sha256"] == sha_file(HERE / "n17_parth_basis.py") and hb["rows"] == 62720 and hb["cell_14"]["volumes"] == 4096 and hb["cell_14"]["rows"] == 24576 and hb["pairs_in_the_rows"] == [list(AUDIT_PAIR)]
          and hb["parents_in_the_rows"] == 64 and all(sha_file(next(REVIEW.glob(f"round10_11_note01[35]/{n}"))) == dgst for n, dgst in hb["tables_read"].items()), tables=sorted(hb["tables_read"]))
    sr = load("n17_seen_ratios.json")
    check("the tabulation of ratios in the committed rows was written by the script on disk from the four committed tables, which hold 62,720 rows of 1069700|10697005 on 64 parents",
          sr["script_sha256"] == sha_file(HERE / "n17_seen_ratios.py") and sr["rows_read"] == 62720 and sr["pairs_in_the_rows"] == [list(AUDIT_PAIR)] and sr["parents_in_the_rows"] == 64
          and all(sha_file(next(REVIEW.glob(f"round10_11_note01[35]/{n}"))) == dgst for n, dgst in sr["tables_read"].items()), tables=sorted(sr["tables_read"]))
    sc = load("n17_seen_cell14.json")
    check("the count of oblique structure by volume was written by the script on disk from the four committed tables: 24,576 rows of cell 14 of 1069700|10697005 on 64 parents, every one without a correspondence",
          sc["script_sha256"] == sha_file(HERE / "n17_seen_cell14.py") and sc["rows_of_cell_14"] == 24576 and sc["pairs_in_the_rows"] == [list(AUDIT_PAIR)] and sc["parents_in_the_rows"] == 64
          and sc["truth_class_of_the_rows"] == {"NO_CORRESPONDENCE": 24576} and all(sha_file(next(REVIEW.glob(f"round10_11_note01[35]/{n}"))) == dgst for n, dgst in sc["tables_read"].items()), volumes=sc["volumes"])
    parents = dict(R.parents_of_the_study())
    tables: dict[str, Any] = {}
    all_ok = True
    volumes: set[tuple] = set()
    for h in ("H1", "H2"):
        for lat in ("centres", "halfway"):
            p = HERE / f"n17_partd_rows_{h}_{lat}.csv"
            rows = bad = wrong_half = 0
            seen_parents: set[int] = set()
            with p.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    rows += 1
                    pi = int(row["parent_idx"])
                    seen_parents.add(pi)
                    bad += int((int(row["root"]), int(row["namespace"])) != PARTD_PAIR)
                    wrong_half += int(row["half"] != h or parents.get(pi) != h)
                    volumes.add((pi, int(row["stream_code"])))
            text = p.read_text(encoding="utf-8")
            reserved = len(word.findall(text))
            not_yet = len(not_yet_word.findall(text))
            tables[p.name] = {"rows": rows, "parents": sorted(seen_parents), "rows_under_another_pair": bad, "rows_on_a_parent_of_the_other_half": wrong_half, "reserved_numbers_anywhere_in_the_file": reserved, "namespaces_not_to_be_drawn_anywhere_in_the_file": not_yet}
            ok = rows == 8256 and bad == 0 and wrong_half == 0 and reserved == 0 and not_yet == 0 and len(seen_parents) == 8
            all_ok = all_ok and ok
    check("each of the four Part D tables holds 8,256 rows under 1069600|10696123 on eight parents of its half, and neither a reserved root nor a namespace that was not to be drawn appears in any of them", all_ok, **tables)
    check("the four tables hold 16,512 volumes, each on a stream of its own: 32 parents, three families, two pitches, 86 scenes", len(volumes) == 16512 and len({v[0] for v in volumes}) == 32, volumes=len(volumes))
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
    note = FELLOWSHIP / B.NOTE_NAME
    paste = FELLOWSHIP / B.PASTE_NAME
    check("Note 017 is present, once", note.exists() and len(sorted(FELLOWSHIP.glob("017_*.md"))) == 1, files=[p.name for p in sorted(FELLOWSHIP.glob("017_*.md"))])
    prose = [p for p in (note, paste) if p.exists()]
    index_added = [ln[1:] for ln in git("diff", "HEAD", "--", "scratch/fellowship/FELLOWSHIP_INDEX.md").splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    user = getpass.getuser().lower()
    scan: dict[str, Any] = {"files_scanned": 0, "forbidden_tokens": [], "user_name": [], "carriage_returns": [], "dollar_in_prose": [], "at_sign_in_prose": []}
    for p in sorted(x for x in HERE.iterdir() if x.is_file() and x.suffix in TEXT_SUFFIXES and x.name != MANIFEST_NAME) + prose:
        raw_b = p.read_bytes()
        txt = raw_b.decode("utf-8")
        scan["files_scanned"] += 1
        if any(t in txt for t in FORBIDDEN):
            scan["forbidden_tokens"].append(p.name)
        if user in txt.lower():
            scan["user_name"].append(p.name)
        if b"\r" in raw_b:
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
    check("a carriage return occurs only in files that are kept as they were written (the run logs, which the shell wrote from the standard output of the processes, and the schema files that the frozen table writer of Note 013 wrote for the audit); every other file here, the note and the paste message have Unix line endings",
          set(scan["carriage_returns"]) <= set(CRLF_AS_WRITTEN), files_with_a_carriage_return=scan["carriage_returns"])
    check("the note and the paste message hold no dollar sign and no at-sign", not scan["dollar_in_prose"] and not scan["at_sign_in_prose"])
    check("the lines added to the index are clean in the same four ways", scan["index_additions_clean"], lines=len(index_added))

    # ---- the note, the message and the index lines are what the templates render
    rendered: dict[str, Any] = {}
    note_text, used = B.render(B.TEMPLATE)
    rendered["note"] = used
    check("Note 017 on disk is its template rendered from the result files, byte for byte", note.exists() and note.read_text(encoding="utf-8") == note_text, **used)
    stated = f"{used['values'] + used['fractions']:,} figures and {used['tables']} tables"
    check("the note says how many of its figures and tables are filled in from the result files, and says the numbers found here", stated in note_text, found=stated)
    if B.PASTE_TEMPLATE.exists():
        paste_text, used_p = B.render(B.PASTE_TEMPLATE)
        rendered["paste_message"] = used_p
        check("the message for Weaver on disk is its template rendered from the result files", paste.exists() and paste.read_text(encoding="utf-8") == paste_text, **used_p)
    if B.INDEX_TEMPLATE.exists():
        index_text, used_i = B.render(B.INDEX_TEMPLATE)
        rendered["index_lines"] = used_i
        want = [ln for ln in index_text.split("\n") if ln.strip()]
        check("every line the index template renders is among the lines added to the index, and no other line was added", sorted(want) == sorted(ln for ln in index_added if ln.strip()), rendered_lines=len(want), added_lines=len(index_added))

    # ---- the file list
    files = []
    unknown = []
    for p in sorted(x for x in HERE.iterdir() if x.is_file() and x.name != MANIFEST_NAME):
        if p.name not in ROLES:
            unknown.append(p.name)
        files.append({"file": p.name, "sha256": sha_file(p), "bytes": p.stat().st_size, "role": ROLES.get(p.name, "UNLISTED")})
    missing = sorted(nm for nm in ROLES if not (HERE / nm).exists() and nm not in OPTIONAL)
    leftovers = sorted(x.name for x in HERE.iterdir() if x.is_dir())
    check("every file of this directory has a role on record, every file with a role is here, and no working directory was left behind", not unknown and not missing and not leftovers, unlisted=unknown, missing=missing, directories=leftovers)

    prim = {fam: (None if p is None else {"operating_point": p["name"].replace("@", " at level "), "cuts": p["cuts"]}) for fam, p in pa["primary_operating_points"].items()}
    doc = {"what": "Manifest of the Note 017 work: the work order of Note 016 (sync and digest gate; the zero-entropy audit of Decision 43 on seen worlds; Round 10.12 Part D on 1069600|10696123, statistics only), returned under Option A "
                   "with a proposal for Part H. Development only; nothing here is a validation result; no hold changes.",
           "written_utc": utc(), "repository_head": head, "branch": branch, "runtime": rt, "compute_units": 0.0, "reserved_roots": list(RESERVED), "reserved_roots_instantiated": False,
           "pairs": {**PAIRS, "1069700|10697005": PAIRS["1069700|10697005"] + (" The 98 units were rebuilt a second time for the run under the covariance of the law of the noise, with the same comparison." if oracle_ran else "")}, "part_d_tables": tables,
           "note": None if not note.exists() else {"file": note.name, "sha256": sha_file(note)},
           "paste_message": None if not paste.exists() else {"file": paste.name, "scanned_when_this_manifest_was_written": True, "digest_not_recorded": "the paste message is untracked and is rewritten after the commit it names"},
           "audit_of_decision_43": {"expectations_sha256": exp_sha, "expectations_written_utc": ex["written_utc"], "run_ended_utc": led["written_utc"], "analysis_sha256": sha_file(HERE / "n17_d43_analysis.json"),
                                    "expectations_[id,holds]": an["expectations_[id,holds]"], "core_hours": round(led["core_seconds_units"] / 3600.0, 2)},
           "audit_under_the_law_of_the_noise": oracle_doc if oracle_doc is not None else {"expectations_sha256": oexp_sha, "expectations_written_utc": oex["written_utc"], "run": "not made"},
           "part_d": {"freeze_sha256": fz_sha, "freeze_written_utc": fz["written_utc"], "first_line_of_the_run_log": first, "ledger_H1_written_utc": l1["written_utc"], "selection_written_utc": sel["written_utc"], "ledger_H2_written_utc": l2["written_utc"],
                      "analysis_written_utc": pa["written_utc"], "analysis_sha256": sha_file(HERE / "n17_partd_analysis.json"), "selected_sha256": sha_file(HERE / "n17_partd_selected.json"),
                      "reading_script_unchanged_since_the_freeze": same_reader, "primary_operating_points": prim, "conclusion": {f: c["rule_that_applies"] for f, c in pa["conclusion_by_the_rules_of_the_freeze"].items()},
                      "predictions_[id,held]": pa["predictions_[id,held]"], "core_hours": round((l1["core_seconds"]["units"] + l2["core_seconds"]["units"]) / 3600.0, 2)},
           "regression_check_on_seen_rows": {"plan_sha256": sha_file(HERE / "n17_seen_guard_plan.json"), "plan_written_utc": sgp["written_utc"], "read_utc": sg["written_utc"], "result_sha256": sha_file(HERE / "n17_seen_guard.json"),
                                             "expectations_[id,held]": sg["expectations_[id,held]"], "observations_that_differ_from_the_stage": sgl["observations_that_differ_from_the_stage"],
                                             "follow_up_post_hoc": {"written_utc": fu["written_utc"], "sha256": sha_file(HERE / "n17_followup.json")}},
           "index_note": "the pack row this note adds to the index, and the paste message, receive the digests of the note, of the results file and of this manifest after this file is written: "
                         "each such edit replaces a placeholder with a hexadecimal digest on a line that was already there, and adds or removes no line",
           "scan": scan, "rendered_from_the_result_files": rendered, "checks": checks, "all_checks_pass": bool(all(c["ok"] for c in checks)), "files": files}
    (HERE / MANIFEST_NAME).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c in checks:
        if not c["ok"]:
            print("FAIL", c["check"], json.dumps({k: v for k, v in c.items() if k not in ("check", "ok")})[:700])
    print(f"checks {sum(1 for c in checks if c['ok'])} of {len(checks)} pass | files {len(files)} | manifest sha256 {sha_file(HERE / MANIFEST_NAME)}")
    return 0 if doc["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
