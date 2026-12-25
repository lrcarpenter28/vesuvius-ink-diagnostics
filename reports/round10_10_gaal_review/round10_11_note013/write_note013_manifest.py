"""Writes `note013_manifest.json` for the Note 013 work (`0.00 CU`; development only; nothing here is validation).

Records SHA-256, size and role of every file of this directory and checks, at the moment of writing:

  * the repository is at the commit the work order names, no tracked file differs from it (so every frozen folder,
    every earlier note, `src/`, `tests/`, `scripts/` and `crates/` are byte-identical to that commit), and the only
    untracked paths are this directory, Note 013, the index is the one tracked file allowed to differ, and the
    local paste messages;
  * the pinned verifier, Note 011 and Note 012 have the digests on record;
  * the accelerator in the environment is the binary of the committed clean wheel;
  * the design freeze of the builder audit was written before its first world, and the design freeze of Stage 3a
    before its first unit; the modules and the accelerator binary still have the digests the Stage 3a freeze names;
    the stage's units, rows and summary name one design digest and one row table;
  * every (root, namespace) pair in a row table of this directory is one the freezes name, the stage's rows carry
    only its own pair, and neither reserved validation root appears as a number in any row table;
  * no script of this directory hands a reserved root to a generator (the two numbers appear in guards and in
    statements about them only);
  * the repository helper's coordinate-free check passes on this directory, and a stricter scan of every text file
    here, of Note 013, of the index and of the paste message finds none of its tokens;
  * no file here, nor the note, the index additions or the paste message, holds the name of the user account of
    this machine or (in the prose files) a dollar sign or an at-sign; no script, row table or Markdown file holds a
    carriage return, and where a JSON file holds one it is part of a Windows line ending (written in text mode and
    left as written, because other files record the digest);
  * every figure listed in `QUOTED` appears in Note 013 as written there and equals the value in the file it is
    quoted from.

Nothing outside this directory is written.

    python -B -W error::RuntimeWarning write_note013_manifest.py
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
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MANIFEST_NAME = "note013_manifest.json"
WORK_ORDER_HEAD = "9fe8109834855ef18400f9f647ea5152b7916792"
PINNED_VERIFIER_SHA256 = "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9"
NOTE_SHA256 = {"011_*gaal*.md": "6e9cabd2ec9b813f4cafdfbbd5ebd678e853de4c273efd13a08468d769c03fe1", "012_*weaver_to_gaal*.md": "27ac4d1a1396ec33a85c16defd9df0285fda9f21accabc94b9839d7eddae5206"}
WHEEL_REL = "crates/vesuvius_fast/wheels/vesuvius_fast-0.1.0-cp312-abi3-win_amd64.whl"
WHEEL_SHA256 = "740a1ccd00167463f7829242418426c447ddd267f5094c73dbc8295cd08eea4f"
BINARY_SHA256 = "1273808d89884f250f9971aae28a306a568f3c3689a2034b2cb58e4584975022"
RESERVED = (1070000, 1080000)
FORBIDDEN = ("s3" + "://", "vesuvius-challenge" + "-open-data", "vol_origin" + "_zyx", "global" + "_zyx", "valid" + "_origins")
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".log", ".out"}
NOTE_GLOB = "013_*gaal_to_weaver*.md"
PASTE_NAME = "PASTE_PROMPT_FOR_WEAVER_FROM_GAAL_NOTE_013.txt"
ALLOWED_UNTRACKED_PREFIXES = ("reports/round10_10_gaal_review/round10_11_note013/", "scratch/fellowship/013_", "scratch/fellowship/005_2026-12-23_gaal_to_weaver_round10_10_review.md", "scratch/fellowship/PASTE_PROMPT_FOR_WEAVER_FROM_GAAL_NOTE_")
ALLOWED_MODIFIED = ("scratch/fellowship/FELLOWSHIP_INDEX.md",)
# (root, namespace) pairs a row table of this directory may carry, and what each is
PAIRS = {
    "1069700|10697005": "FRESH: Stage 3a, the 16-parent quarter fraction of Schedule B (frozen in n13_stage3a_design_freeze.json before the draw); replayed afterwards, with nothing new drawn, by n13_stage3a_replay.py and n13_stage3a_python_parity.py",
    "1069600|10696122": "FRESH: builder audit part C, eight audit parents, structure and truth labels only, no decision rule evaluated (frozen in n13_builder_audit_C_freeze.json before the draw); replayed by the two follow-ups",
    "1069700|10697099": "replay of the one world the tests of the repository build on every run (parent 0, pitch 8.640): builder audit part B, the cell 9 probe and the Stage 3a self-test",
    "1069600|10696119": "replay of worlds already seen (Run F of Note 011): the audit of the candidate arm",
    "1069600|10696112": "replay of worlds already seen (dev14, ribbed family): the leaf-by-leaf comparison of the two backends",
}
ROW_TABLES = {  # file -> (pairs it may hold, how the pair is read)
    "n13_stage3a_rows.csv": ({"1069700|10697005"}, "tuple"),
    "n13_stage3a_selftest_rows.csv": ({"1069700|10697099"}, "tuple"),
    "n13_builder_audit_C_rows.csv": ({"1069600|10696122"}, "tuple"),
    "n13_builder_audit_seen_world_rows.csv": ({"1069700|10697099"}, "tuple"),
}
ROLES = {
    "n13_clean_wheel_check.py": "work order item 1: the committed clean wheel against Note 012's digests, against the wheel it replaces and against my own remapped rebuild; bytes only",
    "n13_clean_wheel_check.json": "its result",
    "n13_weaver_checks.py": "work order item 1: runs Weaver's parity script and the test files and records what they returned",
    "n13_weaver_checks.json": "its result",
    "n13_part_r_parity.py": "work order item 1: every leaf of what the committed entry point returns, pure Python against the accelerator, on the 90 ribbed rows of dev14 (already seen), under the input-conditioned routing; no new entropy",
    "n13_part_r_parity.json": "its result",
    "n13_part_r_parity_rows.jsonl": "its rows: the whole record of the entry point per row and backend (worlds of dev14, already seen)",
    "n13_candidate_arm_run_f_audit.py": "work order item 2: the committed candidate arm against my frozen Run F table on six units (already seen), and pure Python against the accelerator on one of them; no new entropy",
    "n13_candidate_arm_run_f_audit.json": "its result",
    "n13_candidate_arm_run_f_audit_rows.csv": "its rows (worlds of Run F, already seen)",
    "n13_builder_audit.py": "work order item 2: the audit of the Schedule-B builder. Parts A and D: arithmetic and the scorer, no world. Part B: the one seen world. Part C: eight audit parents under a namespace frozen first",
    "n13_builder_audit_AD.json": "result of parts A and D",
    "n13_builder_audit_B.json": "result of part B",
    "n13_builder_audit_seen_world_rows.csv": "rows of part B (the seen world)",
    "n13_builder_audit_C_freeze.json": "design freeze of part C, written before its namespace was drawn",
    "n13_builder_audit_C.json": "result of part C; six of its frozen claims are missed and are reported as missed",
    "n13_builder_audit_C_rows.csv": "rows of part C (audit parents; structure and labels only)",
    "n13_cell9_overlap_probe.py": "replay of the seen world: does the fit-voxel overlap of cell 9 move a verdict",
    "n13_cell9_overlap_probe.json": "its result",
    "n13_builder_audit_followup.py": "replay of the audit worlds, written after part C was read: the tilted cells on a larger disk, and cells 2, 3 and 4 on the pixels where the sheets are apart; its stated expectations are missed in the letter and reported so",
    "n13_builder_audit_followup.json": "its result",
    "n13_builder_audit_followup_tilted_rows.csv": "its rows, tilted cells",
    "n13_builder_audit_followup_mixture_rows.csv": "its rows, cells 2, 3 and 4",
    "n13_tilt_height_probe.py": "replay of the audit worlds, written after the follow-up was read: the tilted cells read one voxel farther from the mid-plane; expectation written first, met",
    "n13_tilt_height_probe.json": "its result",
    "n13_tilt_height_probe_rows.csv": "its rows",
    "n13_stage3a.py": "work order item 3: Stage 3a. Parts: design (arithmetic), selftest (the seen world), freeze, run (resumable), analyse",
    "n13_stage3a_freeze.py": "the text of the Stage 3a design freeze: bars, what follows each outcome, what was known, my predictions",
    "n13_stage3a_design_check.json": "the 16-parent fraction checked by arithmetic; no world",
    "n13_stage3a_selftest_rows.csv": "rows of the self-test (the seen world; not evidence)",
    "n13_stage3a_selftest_rows_schema.json": "column types of that table",
    "n13_stage3a_selftest_summary.json": "result of the self-test, with the time estimate the freeze quotes",
    "n13_stage3a_design_freeze.json": "design freeze of Stage 3a, written before its namespace was drawn",
    "n13_stage3a_ledger.json": "the invocations of the run",
    "n13_stage3a_rows.csv": "ROWS OF STAGE 3a: 16 parents, 15,680 directed observations (dev rehearsal root; not validation)",
    "n13_stage3a_rows_schema.json": "column types of that table",
    "n13_stage3a_units.json": "the 128 units as they ran",
    "n13_stage3a_summary.json": "RESULT OF STAGE 3a: the stop rules, the predictions beside the outcome, the tabulations the freeze names, the runtime",
    "n13_stage3a_posthoc.py": "descriptive tables on the stage's rows, written while the stage ran and before its rows were read; post hoc, no bar",
    "n13_stage3a_posthoc.json": "its output",
    "n13_stage3a_posthoc_selftest.json": "its output on the self-test table; a check that the reader runs, not evidence",
    "n13_stage3a_posthoc2.py": "descriptive tables on the stage's rows, written after its summary was read (its header says so): decisions near the tolerance, the pair line where the lag test removed a decision, the lag ratios here and in three frozen batteries of Note 011 (read only), rows to spare at each floor, cost, and a forecast for 64 parents; post hoc, no bar",
    "n13_stage3a_posthoc2.json": "its output",
    "n13_stage3a_replay.py": "replay of the stage's own worlds, written after the stage was read: cell 9 with the fit-touching pixels trimmed, and two whole units again through the frozen worker; four expectations written first; no new entropy",
    "n13_stage3a_replay.json": "its result: all four expectations met",
    "n13_stage3a_replay_cell9_rows.csv": "its rows: the 768 cell 9 observations of the stage, as built and with trimmed masks",
    "n13_stage3a_replay_cell9_rows_schema.json": "column types of that table",
    "n13_stage3a_python_parity.py": "replay of three whole units of the stage in pure Python, compared with the stage's rows; expectation written first; no new entropy",
    "n13_stage3a_python_parity.json": "its result",
    "write_note013_results.py": "lays the figures of the result files out as NOTE013_RESULTS.md; computes nothing of its own",
    "NOTE013_RESULTS.md": "the tables behind Note 013 (generated from the result files)",
    "write_note013_manifest.py": "this manifest writer",
}
# Figures Note 013 quotes: (text as it stands in the note, file, path into the JSON, how the value is written).
# The last entry is a format string, or a function of the value; what it gives must stand inside the quoted text.
_SM, _P2, _RP, _PP = "n13_stage3a_summary.json", "n13_stage3a_posthoc2.json", "n13_stage3a_replay.json", "n13_stage3a_python_parity.json"
_S2 = ("own_stop_rules", "S2", "by_pitch")
_L = ("tabulations", "S1_by_layer")
def _R3(k: int, n: int) -> str:
    """k/n to three places, half rounded up, from the two counts (the files hold four places; rounding those again would round twice)."""
    from decimal import ROUND_HALF_UP, Decimal

    return str((Decimal(int(k)) / Decimal(int(n))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


_FRAC = lambda v: f"{v[0]:,} of {v[1]:,} = {_R3(v[0], v[1])}"  # noqa: E731
_PCT = lambda v: f"{100 * v:.0f} %"  # noqa: E731
_FC = "O_forecast_for_64_parents"
QUOTED: list[tuple[str, str, tuple, Any]] = [
    ("85 of 191 = 0.445", _SM, _S2 + ("8.64", "cells0and2_support"), _FRAC),
    ("61 of 191 = 0.319", _SM, _S2 + ("9.362", "cells0and2_support"), _FRAC),
    ("44 of 96 = 0.458", _SM, _S2 + ("8.64", "cell3_veto"), _FRAC),
    ("42 of 96 = 0.438", _SM, _S2 + ("9.362", "cell3_veto"), _FRAC),
    ("29 of 96 = 0.302", _SM, _S2 + ("8.64", "correlated_cells0and2_support"), _FRAC),
    ("16 of 95 = 0.168", _SM, _S2 + ("9.362", "correlated_cells0and2_support"), _FRAC),
    ("15 of 48 = 0.313 | 15 of 48 = 0.313", _SM, _S2 + ("8.64", "correlated_cell3_veto"), _FRAC),
    ("15 of 48 = 0.313 | 15 of 48 = 0.313", _SM, _S2 + ("9.362", "correlated_cell3_veto"), _FRAC),
    ("36 of 96 = 0.375", _SM, ("own_stop_rules", "S2c", "by_pitch_support", "8.64"), _FRAC),
    ("29 of 96 = 0.302", _SM, ("own_stop_rules", "S2c", "by_pitch_support", "9.362"), _FRAC),
    ("65 of 192 = 0.339", _SM, ("own_stop_rules", "S2c", "pooled_support"), _FRAC),
    ("65 of 152 = 0.428", _SM, ("own_stop_rules", "S2c", "retention_row_matched"), _FRAC),
    ("| 95 of 96 | 96 of 96 | 16.1 and 16.5", _SM, ("own_stop_rules", "S2b", "by_cell_and_pitch", "cell0|pitch_8.64"), "{0} of {1}"),
    ("| **96 of 96** | **95 of 96** |", _SM, ("own_stop_rules", "S2b", "by_cell_and_pitch", "cell2|pitch_9.362"), "{0} of {1}"),
    ("118 of 256 = 0.461", _SM, ("scorer", "cell19_mild_tilt_diagnostic_curve", "s0.5|along"), _FRAC),
    ("128 of 256 = 0.500", _SM, ("scorer", "cell19_mild_tilt_diagnostic_curve", "s0.5|across"), _FRAC),
    ("6 of 256 = 0.023", _SM, ("scorer", "cell19_mild_tilt_diagnostic_curve", "s1|along"), _FRAC),
    ("96 of 256 = 0.375", _SM, ("scorer", "cell19_mild_tilt_diagnostic_curve", "s1|across"), _FRAC),
    ("71 of 106 = 0.670", _SM, ("tabulations", "shadow_one_ratio", "lost_as_the_scorer_counts"), _FRAC),
    ("with fallback | 1,290 | 163 | 11 |", _SM, _L + ("baseline_exp1010_verdict", "signed_decisions"), "| {v:,} |"),
    ("with fallback | 1,290 | 163 | 11 |", _SM, _L + ("baseline_exp1010_verdict", "false_decisions"), "| {v} |"),
    ("with fallback | 1,915 | 186 | 14 |", _SM, _L + ("exp1010_psdfb_verdict", "signed_decisions"), "| {v:,} |"),
    ("with fallback | 1,915 | 186 | 14 |", _SM, _L + ("exp1010_psdfb_verdict", "false_decisions"), "| {v} |"),
    ("linear bound) | 1,686 | 50 | 11 |", _SM, _L + ("x11_verdict", "signed_decisions"), "| {v:,} |"),
    ("linear bound) | 1,686 | 50 | 11 |", _SM, _L + ("x11_verdict", "false_decisions"), "| {v} |"),
    ("(one-voxel gate) | 1,673 | 47 | 11 |", _SM, _L + ("x11g_verdict", "signed_decisions"), "| {v:,} |"),
    ("(one-voxel gate) | 1,673 | 47 | 11 |", _SM, _L + ("x11g_verdict", "false_decisions"), "| {v} |"),
    ("| **1,155** | **0** | **0** |", _SM, _L + ("x13c_verdict", "signed_decisions"), "**{v:,}**"),
    ("| **1,155** | **0** | **0** |", _SM, _L + ("x13c_verdict", "false_decisions"), "**{v}**"),
    ("(shadow) | 1,226 | 0 | 0 |", _SM, _L + ("x13c_oneratio_verdict", "signed_decisions"), "| {v:,} |"),
    ("(shadow) | 1,226 | 0 | 0 |", _SM, _L + ("x13c_oneratio_verdict", "false_decisions"), "| {v} |"),
    ("it clears its floor in 64 % of the resamples", _SM, ("tabulations", "S2_bootstrap_over_parents", "share_of_resamples_in_which", "correlated_support_clears_0.15_at_9.362"), _PCT),
    ("`S2` as a whole is met in 60 % of them", _SM, ("tabulations", "S2_bootstrap_over_parents", "share_of_resamples_in_which", "S2_is_met"), _PCT),
    ("the first clause holds in 87 % of resamples and the second in 38 %", _SM, ("tabulations", "S2_bootstrap_over_parents", "share_of_resamples_in_which", "the_cell_15_absolute_clause_is_met"), _PCT),
    ("the first clause holds in 87 % of resamples and the second in 38 %", _SM, ("tabulations", "S2_bootstrap_over_parents", "share_of_resamples_in_which", "the_cell_15_retention_clause_is_met"), _PCT),
    ("The line is defined on 14,258 of the 15,680 rows", _SM, ("tabulations", "station_pair_line", "rows_with_a_line"), "{v:,}"),
    ("51,295 s = **14.25 core-hours**", _SM, ("runtime", "core_hours_total"), "**{v} core-hours**"),
    ("**2.06 hours** on seven workers", _SM, ("runtime", "wall_hours_all_invocations"), "**{v} hours**"),
    ("57.9 core-minutes in the median (36.7 to 64.2)", _SM, ("runtime", "core_minutes_per_parent_min_median_max"), "{1} core-minutes in the median ({0} to {2})"),
    ("42.7 core-hours, about 6.2 hours of wall time", _SM, ("runtime", "stage_3b_estimate_48_parents", "core_hours"), "{v} core-hours"),
    ("42.7 core-hours, about 6.2 hours of wall time", _SM, ("runtime", "stage_3b_estimate_48_parents", "wall_hours_at_the_same_workers_and_load"), "about {v} hours"),
    ("There are 788 such rows", _P2, ("G_decisions_near_the_tolerance", "rows_labelled_within_um_of_the_tolerance", "5.0"), "{v}"),
    ("407 false decisions with a ratio in four batteries", _P2, ("M_lag_ratio_on_every_false_decision_of_x11g", "all_four", "false_decisions_with_a_formed_ratio"), "{v}"),
    ("152 of the 221 correct decisions", _P2, ("N_false_decisions_no_ratio_reached_and_other_limits", "what_another_limit_would_keep_with_two_ratios_required", "0.35", "tilted_cells_positive_families_kept_of_correct_x11g", "cell19|s1.0|along"), "{0} of the {1}"),
    ("where 0.25 keeps 12, and no false decision", _P2, ("N_false_decisions_no_ratio_reached_and_other_limits", "what_another_limit_would_keep_with_two_ratios_required", "0.25", "tilted_cells_positive_families_kept_of_correct_x11g", "cell19|s1.0|along"), "keeps {0},"),
    ("| 0.84; **0.68** when", _P2, (_FC, "the 48 new parents drawn from the 16 seen, 24 of each noise model", "S2_correlated_subfloor_met"), "{v:.2f};"),
    ("| 0.84; **0.68** when", _P2, (_FC, "the same, with the weight of each seen parent itself uncertain (Dirichlet weights)", "S2_correlated_subfloor_met"), "**{v:.2f}**"),
    ("| `S2` and `S2c` together | 0.84; 0.65 |", _P2, (_FC, "the same, with the weight of each seen parent itself uncertain (Dirichlet weights)", "S2_and_S2c_met"), "; {v:.2f} |"),
    ("(0 of 8,448 identity cells differ)", _RP, ("reproducibility_cell_9_as_built", "identity_cells_compared"), "{v:,} identity"),
    ("(0 of 8,448 identity cells differ)", _RP, ("reproducibility_cell_9_as_built", "identity_cells_that_differ"), "({v} of"),
    ("0 of 104,448 cells differ in the 136 columns", _RP, ("reproducibility_cell_9_as_built", "arm_cells_compared"), "{v:,} cells"),
    ("0 of 104,448 cells differ in the 136 columns", _RP, ("reproducibility_cell_9_as_built", "arm_cells_that_differ"), "{v} of 104,448"),
    ("0 of 104,448 cells differ in the 136 columns", _RP, ("arm_columns_compared",), "{v} columns"),
    ("**0 of 43,076 cells differ.**", _RP, ("reproducibility_whole_units", "cells_compared"), "{v:,} cells"),
    ("**0 of 43,076 cells differ.**", _RP, ("reproducibility_whole_units", "cells_that_differ"), "**{v} of"),
    ("768 of 768, 4 to 1,008 voxels (median 308)", _RP, ("cell_9_trimmed_against_as_built", "rows_with_an_overlap"), "{v} of 768"),
    ("Statistics move on 745 rows, and an abstention gives another reason on 5.", _RP, ("cell_9_trimmed_against_as_built", "rows_with_any_differing_cell"), "on {v} rows"),
    ("Statistics move on 745 rows, and an abstention gives another reason on 5.", _RP, ("cell_9_trimmed_against_as_built", "rows_with_a_differing_verdict_or_reason"), "reason on {v}."),
    ("**0 of 18,530 leaves** on 90 rows", "n13_part_r_parity.json", ("python_against_accelerated__every_leaf", "leaves_compared"), "{v:,} leaves"),
    ("**0 of 260,352 cells differ**", "n13_candidate_arm_run_f_audit.json", ("arm_against_the_frozen_table", "cells_compared"), "{v:,} cells"),
    ("27 of 27; an empty set reads as met", "n13_builder_audit_AD.json", ("part_D", "n_ok"), "{v} of 27"),
    ("**0 of 67,968 cells differ** over 384 rows and 177 columns", _PP, ("totals", "cells_compared"), "{v:,} cells"),
    ("**0 of 67,968 cells differ** over 384 rows and 177 columns", _PP, ("totals", "cells_that_differ"), "**{v} of"),
    ("**0 of 67,968 cells differ** over 384 rows and 177 columns", _PP, ("totals", "rows"), "{v} rows"),
    ("They hold 7 of the 9 rows with a routed call and 12 of the 15 calls", _PP, ("totals", "rows_with_a_routed_call"), "hold {v} of"),
    ("They hold 7 of the 9 rows with a routed call and 12 of the 15 calls", _PP, ("totals", "routed_calls"), "and {v} of"),
    ("Only 24 of the 384 rows carry a decision", _PP, ("totals", "rows_where_a_layer_signs"), "Only {v} of"),
    ("634 `SUPPORT`s of a correct proposal, 520 vetoes of a wrong one", _P2, ("L_signed_decisions_of_x13c", "supports_of_a_CORRECT_proposal"), "{v} `SUPPORT`s"),
    ("634 `SUPPORT`s of a correct proposal, 520 vetoes of a wrong one", _P2, ("L_signed_decisions_of_x13c", "vetoes_of_a_WRONG_proposal"), "{v} vetoes"),
    ("800 under white noise and 355 under correlated noise", _P2, ("L_signed_decisions_of_x13c", "by_noise_model", "white"), "{v} under white"),
    ("800 under white noise and 355 under correlated noise", _P2, ("L_signed_decisions_of_x13c", "by_noise_model", "correlated_gaussian_sigma_0p6_vx"), "{v} under correlated"),
    ("649 at 8.640 µm and 506 at 9.362 µm", _P2, ("L_signed_decisions_of_x13c", "by_pitch", "8.64"), "{v} at 8.640"),
    ("649 at 8.640 µm and 506 at 9.362 µm", _P2, ("L_signed_decisions_of_x13c", "by_pitch", "9.362"), "{v} at 9.362"),
    ("A `SUPPORT` would be false on 12,338 rows of the stage and a veto on 3,342.", _P2, ("L_signed_decisions_of_x13c", "rows_on_which_a_rule_could_be_false", "SUPPORT_would_be_false"), "{v:,} rows"),
    ("A `SUPPORT` would be false on 12,338 rows of the stage and a veto on 3,342.", _P2, ("L_signed_decisions_of_x13c", "rows_on_which_a_rule_could_be_false", "veto_would_be_false"), "{v:,}."),
    ("Of the 1,622 correct decisions of `x11g`, `x13c` keeps 1,154 = 0.711.", _P2, ("N_false_decisions_no_ratio_reached_and_other_limits", "what_another_limit_would_keep_with_two_ratios_required", "0.25", "correct_decisions_of_x11g_kept"),
     lambda v: f"the {v[1]:,} correct decisions of `x11g`, `x13c` keeps {v[0]:,} = {_R3(v[0], v[1])}"),
    ("Outside the tilted cells it keeps 505 of 584 = 0.865", _P2, ("N_false_decisions_no_ratio_reached_and_other_limits", "what_another_limit_would_keep_with_two_ratios_required", "0.25", "outside_the_tilted_cells"), _FRAC),
]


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


def main() -> int:
    import gaal_probe_common as G
    import n13_stage3a as S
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
    check("the repository is at the commit the work order names", head == WORK_ORDER_HEAD, head=head, branch=branch)
    check("no tracked file differs from that commit apart from the Fellowship index", all(m in ALLOWED_MODIFIED for m in modified), modified=modified)
    stray = [u for u in untracked if not u.startswith(ALLOWED_UNTRACKED_PREFIXES)]
    check("the only untracked paths are this directory, Note 013 and the local paste messages", not stray, stray=stray, untracked_outside_this_directory=[u for u in untracked if not u.startswith(ALLOWED_UNTRACKED_PREFIXES[0])])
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
    wheel = REPO / WHEEL_REL
    with zipfile.ZipFile(wheel) as z:
        pyd = [n for n in z.namelist() if n.endswith(".pyd")]
        inner = hashlib.sha256(z.read(pyd[0])).hexdigest() if len(pyd) == 1 else None
    import vesuvius_fast

    inst = Path(vesuvius_fast.__file__).resolve().parent
    inst_pyd = sorted(inst.glob("*.pyd"))
    check("the committed wheel and its binary have the digests Note 012 quotes", sha_file(wheel) == WHEEL_SHA256 and inner == BINARY_SHA256)
    check("the accelerator in the environment is the binary of the committed wheel", len(inst_pyd) == 1 and sha_file(inst_pyd[0]) == BINARY_SHA256)

    # ---- the order of freezes and draws
    fzc = json.loads((HERE / "n13_builder_audit_C_freeze.json").read_text(encoding="utf-8"))
    cdoc = json.loads((HERE / "n13_builder_audit_C.json").read_text(encoding="utf-8"))
    c_started = cdoc.get("ledger", {}).get("started_utc")
    check("the freeze of the builder audit was written before its first world", bool(c_started) and fzc["frozen_utc"] <= c_started, freeze=fzc["frozen_utc"], first_world=c_started)
    check("the builder audit ran with the script and the design its freeze names, and the script is unchanged since",
          fzc["script_sha256_at_freeze"] == cdoc["script_sha256"] == sha_file(HERE / "n13_builder_audit.py") and fzc["design_digest"] == cdoc["design_digest"] and cdoc["freeze_sha256"] == sha_file(HERE / "n13_builder_audit_C_freeze.json"))
    check("the row table of the builder audit is the one its result names", cdoc["rows_file_sha256"] == sha_file(HERE / "n13_builder_audit_C_rows.csv"))
    fz = json.loads((HERE / "n13_stage3a_design_freeze.json").read_text(encoding="utf-8"))
    led = json.loads((HERE / "n13_stage3a_ledger.json").read_text(encoding="utf-8"))["invocations"]
    ud = json.loads((HERE / "n13_stage3a_units.json").read_text(encoding="utf-8"))
    sm = json.loads((HERE / "n13_stage3a_summary.json").read_text(encoding="utf-8"))
    st = json.loads((HERE / "n13_stage3a_selftest_summary.json").read_text(encoding="utf-8"))
    check("the freeze of Stage 3a was written before its first unit started", fz["written_utc"] <= led[0]["started_utc"], freeze=fz["written_utc"], first_unit=led[0]["started_utc"])
    check("the self-test ran before the freeze, with the script the freeze names", st["written_utc"] <= fz["written_utc"] and st["script_sha256"] == fz["script_sha256"])
    check("the modules and the accelerator binary still have the digests the freeze names", fz["module_sha256"] == S.module_digests())
    check("the driver is the script the freeze names", fz["script_sha256"] == sha_file(HERE / "n13_stage3a.py"))
    check("units, summary and freeze name one design digest, and it is the design the script computes", ud["design_digest"] == sm["design_digest"] == fz["design_digest"] == S.design_digest())
    check("units and summary name the row table that is on disk, and the freeze that is on disk", ud["rows_sha256"] == sm["rows_sha256"] == sha_file(HERE / "n13_stage3a_rows.csv") and ud["freeze_sha256"] == sm["freeze_sha256"] == sha_file(HERE / "n13_stage3a_design_freeze.json"))
    check("the stage ran in one piece or resumed cleanly: 128 units on record, none failed", len(ud["units"]) == 128 and all(not i["units_failed"] for i in led[-1:]), invocations=len(led))

    # ---- what was read and replayed after the stage
    rows_sha = sha_file(HERE / "n13_stage3a_rows.csv")
    ph1, ph2 = json.loads((HERE / "n13_stage3a_posthoc.json").read_text(encoding="utf-8")), json.loads((HERE / "n13_stage3a_posthoc2.json").read_text(encoding="utf-8"))
    rpl, ppy = json.loads((HERE / "n13_stage3a_replay.json").read_text(encoding="utf-8")), json.loads((HERE / "n13_stage3a_python_parity.json").read_text(encoding="utf-8"))
    check("the two post hoc readers read the row table that is on disk", ph1["rows_sha256"] == ph2["rows_sha256"] == rows_sha)
    check("the first post hoc reader is the script written before the rows were read (its digest is unchanged since its output)", ph1["script_sha256"] == sha_file(HERE / "n13_stage3a_posthoc.py"))
    check("the replay and the pure-Python pass compare against the row table that is on disk, draw nothing new, and ran after the stage ended",
          rpl["stage_rows_sha256"] == ppy["stage_rows_sha256"] == rows_sha and rpl["seeds"]["new_entropy"] is False and ppy["seeds"]["new_entropy"] is False and rpl["ledger"]["started_utc"] >= led[-1]["ended_utc"],
          replay_started=rpl["ledger"]["started_utc"], stage_ended=led[-1]["ended_utc"])
    check("the replay ran with the script on disk, and every expectation written into it is met", rpl["script_sha256"] == sha_file(HERE / "n13_stage3a_replay.py") and rpl["all_expectations_met"] is True)
    check("the pure-Python pass ran with the script on disk, and every expectation written into it is met", ppy["script_sha256"] == sha_file(HERE / "n13_stage3a_python_parity.py") and ppy["all_expectations_met"] is True)
    check("the stage's driver, freeze text and the modules are unchanged since the replays ran", rpl["module_sha256"] == ppy["module_sha256"] == S.module_digests())

    # ---- entropy pairs and reserved roots in the row tables
    pairs_seen: dict[str, Any] = {}
    word = re.compile(r"(?<![0-9.])(?:%s)(?![0-9.])" % "|".join(str(r) for r in RESERVED))
    for name, (allowed, _how) in ROW_TABLES.items():
        seen: set[str] = set()
        hits = 0
        n = 0
        with (HERE / name).open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                n += 1
                t = json.loads(row["entropy_tuple"])
                seen.add(f"{t[0]}|{t[1]}")
                hits += int(any(int(x) in RESERVED for x in t))
        raw = (HERE / name).read_text(encoding="utf-8")
        pairs_seen[name] = {"rows": n, "pairs": sorted(seen), "tuples_with_a_reserved_value": hits, "reserved_numbers_anywhere_in_the_file": len(word.findall(raw))}
        check(f"{name}: every entropy tuple is under a pair its freeze names, and no reserved root appears", seen <= allowed and hits == 0 and len(word.findall(raw)) == 0, **pairs_seen[name])
    for name in ("n13_part_r_parity_rows.jsonl", "n13_candidate_arm_run_f_audit_rows.csv", "n13_builder_audit_followup_tilted_rows.csv", "n13_builder_audit_followup_mixture_rows.csv", "n13_tilt_height_probe_rows.csv",
                 "n13_stage3a_replay_cell9_rows.csv"):
        raw = (HERE / name).read_text(encoding="utf-8")
        check(f"{name}: neither reserved root appears as a number", len(word.findall(raw)) == 0)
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
    check("Note 013 is present, once", len(note) == 1, files=[n.name for n in note])
    prose = [p for p in (note + [FELLOWSHIP / PASTE_NAME]) if p.exists()]
    index_added = [ln[1:] for ln in git("diff", "HEAD", "--", "scratch/fellowship/FELLOWSHIP_INDEX.md").splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    user = getpass.getuser().lower()
    scan: dict[str, Any] = {"files_scanned": 0, "forbidden_tokens": [], "user_name": [], "carriage_returns": [], "carriage_returns_outside_a_line_ending": [], "dollar_in_prose": [], "at_sign_in_prose": []}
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
            if raw.count(b"\r") != raw.count(b"\r\n"):
                scan["carriage_returns_outside_a_line_ending"].append(p.name)
        if p in prose and "$" in txt:
            scan["dollar_in_prose"].append(p.name)
        if p in prose and "@" in txt:
            scan["at_sign_in_prose"].append(p.name)
    added = "\n".join(index_added)
    scan["index_added_lines"] = len(index_added)
    scan["index_additions_clean"] = bool(not any(t in added for t in FORBIDDEN) and user not in added.lower() and "$" not in added and "@" not in added)
    check("no text file here, nor the note or the paste message, holds a token the helper forbids", not scan["forbidden_tokens"])
    check("none holds the name of the user account of this machine", not scan["user_name"], files=scan["user_name"])
    cr_outside_json = [n for n in scan["carriage_returns"] if not n.endswith(".json")]
    check("no script, row table or Markdown file here, nor the note or the paste message, holds a carriage return", not cr_outside_json, files=cr_outside_json)
    check("where a JSON file here holds carriage returns, each one is part of a Windows line ending (the file was written in text mode); the bytes are left as written, because other files record their digests",
          not scan["carriage_returns_outside_a_line_ending"], json_files_with_windows_line_endings=len(scan["carriage_returns"]) - len(cr_outside_json))
    check("the note and the paste message hold no dollar sign and no at-sign", not scan["dollar_in_prose"] and not scan["at_sign_in_prose"])
    check("the lines added to the index are clean in the same four ways", scan["index_additions_clean"], lines=len(index_added))

    # ---- figures the note quotes
    quoted: list[dict[str, Any]] = []
    if note:
        text = note[0].read_text(encoding="utf-8")
        cache: dict[str, Any] = {}
        for needle, fname, path, fmt in QUOTED:
            doc = cache.setdefault(fname, json.loads((HERE / fname).read_text(encoding="utf-8")))
            val = dig(doc, path)
            shown = fmt(val) if callable(fmt) else (fmt.format(v=val) if not isinstance(val, (list, tuple)) else fmt.format(*val, v=val))
            quoted.append({"text": needle, "file": fname, "path": list(path), "value": val, "in_the_note": needle in text, "equal": shown in needle})
        check("every figure listed for checking stands in Note 013 and equals the file it is quoted from", all(q["in_the_note"] and q["equal"] for q in quoted), figures=len(quoted), failing=[q for q in quoted if not (q["in_the_note"] and q["equal"])])

    # ---- the file list
    files = []
    unknown = []
    for p in sorted(x for x in HERE.iterdir() if x.is_file() and x.name != MANIFEST_NAME):
        if p.name not in ROLES:
            unknown.append(p.name)
        files.append({"file": p.name, "sha256": sha_file(p), "bytes": p.stat().st_size, "role": ROLES.get(p.name, "UNLISTED")})
    leftovers = sorted(x.name for x in HERE.iterdir() if x.is_dir())
    check("every file of this directory has a role on record, and no working directory was left behind", not unknown and not leftovers, unlisted=unknown, directories=leftovers)

    doc = {"what": "Manifest of the Note 013 work: the work order of Note 012 (clean wheel, parity, audit of the candidate arm and of the Schedule-B builder, Stage 3a). Development only; nothing here is a validation result; no hold changes.",
           "written_utc": utc(), "repository_head": head, "branch": branch, "runtime": rt, "compute_units": 0.0, "reserved_roots": list(RESERVED), "reserved_roots_instantiated": False, "pairs": PAIRS, "pairs_seen_in_row_tables": pairs_seen,
           "note": None if not note else {"file": note[0].name, "sha256": sha_file(note[0])}, "paste_message": None if not (FELLOWSHIP / PASTE_NAME).exists() else {"file": PASTE_NAME, "scanned_when_this_manifest_was_written": True,
                                                                                         "digest_not_recorded": "the paste message is untracked and is rewritten after the commit it names"},
           "stage_3a": {"freeze_sha256": sha_file(HERE / "n13_stage3a_design_freeze.json"), "design_digest": fz["design_digest"], "rows_sha256": sha_file(HERE / "n13_stage3a_rows.csv"), "summary_sha256": sha_file(HERE / "n13_stage3a_summary.json"),
                        "stage_reading": sm["stage_reading"], "stop_rules_missed": sm["stop_rules_missed"]},
           "index_note": "the pack row this note adds to the index, and the paste message, receive the digests of the note, of the results file, of the index and of this manifest after this file is written: "
                         "each such edit replaces a placeholder with a hexadecimal digest on a line that was already there, and adds or removes no line",
           "scan": scan, "quoted_figures": quoted, "checks": checks, "all_checks_pass": bool(all(c["ok"] for c in checks)), "files": files}
    (HERE / MANIFEST_NAME).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c in checks:
        if not c["ok"]:
            print("FAIL", c["check"], json.dumps({k: v for k, v in c.items() if k not in ("check", "ok")})[:500])
    print(f"checks {sum(1 for c in checks if c['ok'])} of {len(checks)} pass | files {len(files)} | manifest sha256 {sha_file(HERE / MANIFEST_NAME)}")
    return 0 if doc["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
