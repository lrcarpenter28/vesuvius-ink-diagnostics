"""Note 015, Stage 3b: the design freeze (written once, before any world of the 48 parents is built).

`python -B -W error::RuntimeWarning n15_stage3b.py --part freeze` calls `write_freeze()`.  The file it writes holds

    the design and its digest, the 48 parents and their three balanced blocks, the seeds and the backend;
    the stop rules as Notes 012 and 014 rule them, and the two-branch rule of Decision 34 copied from Note 014 line for line;
    how the two readings (the 48 unseen parents alone, the 64 parents pooled) are used, and every table that will be reported;
    what was known when it was written, the reviewer's predictions, and the time estimate with its load assumption.

It refuses to overwrite itself, and the guard of the driver builds no world of the stage until it exists.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
NOTE_014 = "014_2026-12-25_weaver_to_gaal_note013_decisions_stage3b_greenlight_and_post3b_spec.md"
NOTE_014_SHA256 = "002cc4cd3d020dbeff31bf8d89c2130de822de389e86619984069f08c54a3a5e"
HEAD = "104af50739b67bc6e5a13061bc05923bc781d951"
SCOPES = ("the_48_new_parents_alone", "the_64_parents_pooled")
PITCH = ("8.64", "9.362")

# The figures whose ranges are scored first: the ones the stop rules and the shadow bar are made of (23 for each reading, as at Stage 3a).
HEADLINE = ([f"x13c|{k}|{p}" for p in PITCH for k in ("support", "veto", "correlated_support", "correlated_veto")] + [f"realisation|cell{c}|{p}" for c in (0, 2, 3) for p in PITCH]
            + ["x13c|cell15_support|8.64", "x13c|cell15_support|9.362", "x13c|cell15_support|pooled", "retention|cell15_supports_of_the_reference"]
            + [f"x13c|cell19|s{s}|{d}" for s in ("0.5", "1") for d in ("along", "across")] + ["shadow|recovery_as_the_scorer_counts"])
REALISATION_RANGE = [0.95, 1.0]  # by judgment: where the 16 seen parents realise 96 of 96 a resampling cannot give a range

# The reviewer's own calls.  They are not bars.  Each number is the probability I give the statement before the draw.
CALLS: dict[str, Any] = {
    "written_by": "Gaal, before the draw",
    "stop_rules": {
        "the_48_new_parents_alone": {"S1_met": 0.75, "S2_primary_met": 0.97, "S2_correlated_subfloor_met": 0.62, "S2b_met": 0.995, "S2c_met": 0.90, "shadow_bar_met": 0.67, "all_stop_rules_met": 0.41},
        "the_64_parents_pooled": {"S1_met": 0.75, "S2_primary_met": 0.995, "S2_correlated_subfloor_met": 0.69, "S2b_met": 0.999, "S2c_met": 0.96, "shadow_bar_met": 0.67, "all_stop_rules_met": 0.49},
    },
    "stage_reading_on_the_64_parents_if_the_stage_runs_clean": {
        "EVERY_STOP_RULE_MET": 0.49, "SCOPE_CEILING_DECISION_34B": 0.22, "HARD_STOP_S1_FALSE_DECISION": 0.25, "PAUSE_A_STOP_RULE_IS_MISSED": 0.03, "HARD_STOP_DECISION_34A_GUARD_INDUCED_COLLAPSE": 0.01},
    "decision_34_given_no_false_decision": {
        "the_64_parents_pooled": {"no_miss_at_9.362": 0.69, "branch_34B": 0.29, "branch_34A": 0.01, "a_miss_with_neither_branch": 0.01},
        "the_48_new_parents_alone": {"no_miss_at_9.362": 0.62, "branch_34B": 0.32, "branch_34A": 0.01, "a_miss_with_neither_branch": 0.05}},
    "direction_split_at_8.640_um_on_the_48_new_parents_alone": {"CONFIRMED_ON_THESE_PARENTS": 0.25, "NOT_REPRODUCED_ON_THESE_PARENTS": 0.60, "OPEN": 0.15},
    "other": {
        "the stage runs clean: every planned observation built and evaluated, no evaluation raises, every unit on rust": 0.95,
        "no row carries a fold-fit exception": 0.80,
        "the backstop and committed-raised counters of the PSD routing are zero on every row": 0.95,
        "the three units run again in pure Python differ from the stage in no cell": 0.93,
        "the one-ratio shadow signs no false decision on the 48 parents": 0.68,
        "at least one of the three new blocks reads the correlated-noise SUPPORT fraction of cells 0 and 2 at 9.362 um under 0.15": 0.80,
        "every false decision of x11g on the 48 parents that forms a lag ratio has its largest ratio over 0.40 (the limit is 0.25; the smallest seen so far is 0.457 in 407)": 0.60,
    },
    "how_sure": {
        "S1_met": ("about three in four. x13c has signed no false decision in four batteries; on the 16 seen parents it removed all 47 false decisions of x11g, every one on the oblique shared structure of cell 14. The 48 parents should hold "
                   "about 140 more (71 to 217). Over 407 such decisions seen so far the largest lag ratio was never under 0.457 against the limit of 0.25, with 4 at or under 0.5, 11 at or under 0.6 and 27 at or under 0.7: a tail that "
                   "thins by about 2.7 for each 0.1 and would put about one decision in a thousand under the limit, so about one chance in seven of an escape among 140. No decision of x13c was labelled within 5 um of the 25 um "
                   "tolerance, and the estimate was within 2.2 um of the label on the twelve nearest, so a false decision by a near-tolerance label is unlikely (a few in a hundred). The rest is what 16 parents cannot show: 48 "
                   "combinations of the six factors that no run has held; I put that at one in ten. One false decision in any of 47,040 rows misses the bar."),
        "S2_correlated_subfloor_met": ("about three in five on the 48 alone and seven in ten pooled. Stage 3a cleared the SUPPORT floor at 9.362 um by one row (16 of 95); nothing selected those 16 parents, so that fraction is an unbiased "
                                       "reading of the 64, and a new sample of 24 correlated-noise parents falls under 0.15 about two times in five. The veto floor and both floors at 8.640 um have room."),
        "S2c_met": "about nine in ten on the 48 alone: the absolute clause had 0.30 at 9.362 um against 0.20 and 0.34 pooled against 0.25; the retention clause (0.43 against 0.45) will probably stay unmet, about three in five",
        "shadow_bar_met": "about two in three: recovery sat at 0.67 against 0.50 and should clear; the bar also needs no false decision of the shadow, which signs about 6 % more rows than x13c",
        "all_stop_rules_met": "about one in two pooled and two in five on the 48 alone; at Stage 3a I called four of seven yes-or-no outcomes wrong, all too low, so these calls now rest on the stage's own counts and not on earlier batteries",
        "direction": ("about one in four that the split is confirmed. On the 16 parents it has a two-sided exchange share of 0.05 (SUPPORT) and 0.008 (veto), but it was found after the stage among some forty splits, cell 0 (equal grids) "
                      "shows a third of it, and at 9.362 um cells 0 and 2 split in opposite directions. If it is real at the size seen, 48 parents confirm it about four times in five; if it is not, about three in a hundred."),
    },
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def _note_lines(repo: Path, first: int, last: int) -> list[str]:
    text = (repo / "scratch" / "fellowship" / NOTE_014).read_bytes()
    import hashlib

    assert hashlib.sha256(text).hexdigest() == NOTE_014_SHA256, "Note 014 is not the file Weaver committed"
    lines = text.decode("utf-8").split("\n")
    return [ln.rstrip("\r") for ln in lines[first - 1:last]]


def write_freeze() -> int:
    import n15_stage3b as B

    S = B.S
    path = B.freeze_path()
    if path.exists():
        print("the freeze exists and is not written again:", path.name, "| sha256", S.file_sha(path))
        return 1
    repo = B.REPO
    assert _git(repo, "rev-parse", "HEAD").strip() == HEAD, "the checkout is not at the commit of Note 014"
    assert _git(repo, "status", "--porcelain", "--", "src", "tests", "scripts", "crates").strip() == "", "there is an uncommitted change under src, tests, scripts or crates"
    assert not any(HERE.glob(f"{B.STEM}_parts/*")) and not (HERE / f"{B.STEM}_units.json").exists() and not any(HERE.glob(f"{B.STEM}_rows_*.csv")), "something of the stage exists before its freeze"
    checks = B.design_checks()
    assert checks["all_claims_hold"], "the 48 parents must check before they are frozen"

    def load(name: str) -> dict[str, Any]:
        return json.loads((HERE / name).read_text(encoding="utf-8"))

    st, rs, fc, sg, load_now = load(f"{B.STEM}_selftest.json"), load(f"{B.STEM}_rules_selftest.json"), load(f"{B.STEM}_forecast.json"), load("n15_sync_gate.json"), load("n15_load_sample.json")
    assert st["all_claims_hold"] and st["script_sha256"] == S.file_sha(HERE / f"{B.STEM}.py"), "the self-test must have passed with this driver"
    assert st["design_digest_of_stage_3b_as_this_script_computes_it"] == B.design_digest()
    assert rs["all_claims_hold"] and rs["script_sha256"] == S.file_sha(HERE / f"{B.STEM}_rules.py"), "the rules must have passed their self-test as they are now"
    assert fc["script_sha256"] == S.file_sha(HERE / f"{B.STEM}_forecast.py"), "the forecast must have been written by the forecast script as it is now"
    assert sg["all_claims_hold"], "the sync gate must hold"
    d29, d34 = _note_lines(repo, 33, 38), _note_lines(repo, 65, 69)
    assert d29[0].startswith("### 1.1 Open Decision 29") and d29[-1].lstrip().startswith("3. ") and "1070000" in d29[-1], "the lines of Decision 29 are not where they were"
    assert d34[0].startswith("### 1.6 Open Decision 34") and "Branch 34-A" in d34[2] and "Branch 34-B" in d34[3] and "retention of `exp1010_psdfb`" in d34[4], "the lines of Decision 34 are not where they were"
    fz3a = json.loads(S.freeze_path().read_text(encoding="utf-8"))
    modules = S.module_digests()
    assert modules == fz3a["module_sha256"], "the modules and the binary must be the ones Stage 3a pinned"

    # ---- ranges: the 2.5th to 97.5th percentile of the forecast (Dirichlet weights, the wider of the two stratifications), used as nine-in-ten ranges
    wide = fc["ranges_2.5_to_97.5_wider_of_the_two_stratifications_dirichlet"]
    ranges: dict[str, Any] = {}
    for scope in SCOPES:
        head, rest = {}, {}
        for name, rng in wide[scope].items():
            if rng is None:
                continue
            if name.startswith("realisation|"):
                rng = REALISATION_RANGE
            (head if name in HEADLINE else rest)[name] = rng
        assert sorted(head) == sorted(HEADLINE), sorted(set(HEADLINE) ^ set(head))
        ranges[scope] = {"headline": head, "secondary": rest}
    counts = fc["count_ranges_2.5_to_97.5_on_the_48_new_parents"]
    count_ranges = {k: v for k, v in counts.items() if k != "core_seconds" and not k.startswith(("false_decisions|x13c", "rows_with_a_fold", "rows_whose"))}
    seen = fc["seen_on_the_16_parents"]
    stage3a = json.loads((B.N13 / "n13_stage3a_summary.json").read_text(encoding="utf-8"))

    known = {name: S.file_sha(HERE / name) for name in ("n15_sync_gate.py", "n15_sync_gate.json", f"{B.STEM}_forecast.py", f"{B.STEM}_forecast.json", f"{B.STEM}_rules.py", f"{B.STEM}_rules_selftest.json", f"{B.STEM}.py",
                                                         f"{B.STEM}_freeze.py", f"{B.STEM}_design_check.json", f"{B.STEM}_selftest.json", "n15_load_sample.py", "n15_load_sample.json")}
    known_3a = {name: S.file_sha(B.N13 / name) for name in ("n13_stage3a.py", "n13_stage3a_design_freeze.json", "n13_stage3a_rows.csv", "n13_stage3a_rows_schema.json", "n13_stage3a_units.json", "n13_stage3a_summary.json",
                                                            "n13_stage3a_posthoc.json", "n13_stage3a_posthoc2.json", "n13_stage3a_python_parity.json")}
    core_h = round(3 * float(stage3a["runtime"]["core_seconds_total"]) / 3600.0, 1)
    wall_3a = float(stage3a["runtime"]["wall_seconds_all_invocations"])
    quiet_wall_h = round(3 * wall_3a / 3600.0, 1)
    busy = float(load_now["logical_processors_busy_on_average"])
    n_log = int(load_now["logical_processors"])

    doc = {
        "what": ("Note 015, Stage 3b: design freeze. Written before any world of the 48 remaining parents of Schedule B was built. A rehearsal on the dev rehearsal root: nothing it produces is a validation result and no hold changes with it."),
        **B.provenance(),
        "authority": {"note": NOTE_014, "note_sha256": NOTE_014_SHA256, "commit": HEAD, "decision_29_as_written": d29,
                      "holds": "all validation-screen, freeze, method-promotion, Real-CT attribution, zero-shift, LOBO and Wave 11 holds stay in force; the reserved roots 1070000 and 1080000 stay unspent"},
        "design": B.design_block(), "design_digest": B.design_digest(),
        "parents": {k: checks[k] for k in ("parents", "blocks", "parent_levels", "factor_levels", "parents_by_noise_model_and_lattice_position")},
        "design_claims": checks["claims"],
        "planned": {"parents": 48, "units": 384, "directed_observations": 47040, "per_parent": 980, "blocks": {lab: {"parents": 16, "units": 128, "directed_observations": 15680} for lab in B.BLOCKS},
                    "order": "block B1, then B2, then B3; within a block by parent, family and pitch. Each block is as balanced as Stage 3a, so the four blocks (Stage 3a and the three here) are four balanced quarter fractions of one factorial"},
        "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "namespace_used_before": "by Stage 3a, for its 16 parents (15,680 observations). The 48 parents of this stage have never been drawn under it; no tuple of this stage is a tuple of Stage 3a",
                  "tuples": "[root, namespace, parent, 9000 + family] and [root, namespace, parent, 1000 x family + 10 x cell + pitch], as the builder lays them out; 7,296 distinct tuples",
                  "reserved_roots": list(S.RESERVED), "reserved_roots_are": "refused by the builder, by the frozen worker and by the guard of this stage in every position; never instantiated",
                  "seen_worlds_replayed_before_the_freeze": "three units of Stage 3a (parent 0 cellular 8.640 um, parent 53 ribbed 8.640 um, parent 63 ribbed 9.362 um): built by Stage 3a already, so no new entropy"},
        "backend": {"name": S.BACKEND, "must_resolve_to": S.MUST_RESOLVE_TO, "if_it_does_not": "the unit is refused and nothing of it is recorded",
                    "psd_routing": ("the committed input-conditioned v1011 routing is inside the entry point `evaluate_round10_11_candidate_x13c`; no argument switches it off and it is the same on either backend. Every row carries its four "
                                    "counters (input-singular routed, backstop exception routed, committed raised, fallback used). The baseline column on the FROZEN noise estimate is evaluated with the same fallback (Note 012, Decision 28)."),
                    "threads": "one thread for BLAS, OpenMP, numexpr and Rayon in every worker; Python run with -B -W error::RuntimeWarning",
                    "module_sha256": modules, "same_as_the_stage_3a_freeze": True},
        "bars": {
            "source": "Note 012, Decisions 21 to 28, as `score_v2_schedule_stop_rules` of the pinned builder computes them on typed rows; `own_stop_rules` of the frozen Stage 3a driver computes each again without rounding and any difference is reported",
            "S1": "no parent with a false decision of x13c: a SUPPORT of a proposal that is not CORRECT, or a veto of a CORRECT one; every family, cell, pitch, noise model and direction",
            "S2": "cellular, band-pass and faint families: SUPPORT fraction of realised CORRECT on cells 0 and 2 pooled, and veto fraction of realised WRONG on cell 3, each 0.25 or more at each pitch; under correlated noise alone each 0.15 or more",
            "S2b": "cells 0, 2 and 3 realise the intended class in 0.60 or more of their observations at each pitch",
            "S2c": "cell 15, true proposal, realised CORRECT: SUPPORT 0.20 or more at each pitch and 0.25 or more pooled, or x13c SUPPORTs numbering 0.45 or more of the reference's under NX",
            "shadow": ("the one-ratio shadow: no parent with a false decision, and half or more of the correct x11g decisions that x13c gave up as unavailable recovered. Reported beside the stop rules, not one of them. The scorer counts rows "
                       "without a correspondence in the recovery denominator; Note 014 (Decision 33) rules that they are left out, so both counts are given and the bar is read with each"),
            "reported_without_a_bar": ["the cell 19 curve by slope and direction", "cells 16, 17 and 18", "the baseline column on the FROZEN noise estimate", "the station-pair line", "the PSD routing counters and the fold-fit exception counter",
                                       "the direction table", "seconds per parent"],
        },
        "decision_34": {
            "as_written_in_note_014": d34,
            "implemented_in": f"{B.STEM}_rules.py, function decision_34", "rules_sha256": S.file_sha(HERE / f"{B.STEM}_rules.py"),
            "how_it_is_applied_here": [
                "Each comparison is made on counts, never on a rounded fraction: under 0.15 means 20 k < 3 n; 0.20 or more means 5 k >= n; a retention of 0.75 or more means 4 k_both >= 3 k_reference.",
                "A stratum is the correlated-noise rows at 9.362 um of the cellular, band-pass and faint families: cells 0 and 2 with a realised CORRECT proposal (the fraction is SUPPORTs), or cell 3 with a realised WRONG proposal (the fraction "
                "is vetoes). The reference is the column `exp1010_psdfb_verdict`.",
                "Retention is row-matched: of the rows of the stratum on which the reference decides correctly, the share on which x13c makes the same decision.",
                "The two strata are adjudicated one by one. Branch 34-A applies if either missed stratum meets its condition. Branch 34-B applies if every missed stratum meets the retention and reference conditions and S1, the primary "
                "floor of S2, S2b and S2c are met on the same rows.",
                "The rule is applied twice with the same code: to the 64 parents pooled and to the 48 unseen parents alone; where the text says `0 / 64` the 48-parent reading uses its own rows.",
            ],
            "gaps_in_the_text_and_how_I_read_them": [
                "A sub-floor miss at 8.640 um is not covered: it is a plain miss of S2 and the stage reads as a pause.",
                "If a stratum is missed, the reference is under 0.20, x13c keeps 0.75 or more of the reference's correct decisions, but another stop rule is missed, neither branch applies as written; the stage reads by the other rule.",
                "If the reference makes no correct decision in a missed stratum the retention has no denominator; I call that not evaluable and neither branch, and would ask for a ruling. It cannot arise unless the reference's fraction falls "
                "from 0.18 to zero.",
                "Branch 34-B is recorded even when x13c is under 0.10, where the revised clause of the branch would itself not be met; the output says for each stratum whether the revised clause would be met.",
                "These readings are mine and are Weaver's to overrule; the counts they rest on are all in the output, so another reading can be applied without a new run.",
            ],
        },
        "two_readings": {
            "the_48_unseen_parents_alone": "the reading that is free of anything Stage 3a showed: these parents were not drawn when the stage was approved, when the rule of Decision 34 was written, or when this file was written",
            "the_64_parents_pooled": "Schedule B whole; the reading Decision 34 names first. Its 16 parents of Stage 3a were read before Stage 3b was approved, and the approval followed their passing",
            "how_they_are_used": ("Every stop rule and every table is given for both, side by side, and for each of the four blocks of 16 parents. The stage has one label, fixed by `stage_reading` of the rules file: it is the reading of the 64 "
                                  "parents pooled, and it names the 48 unseen parents when they read otherwise. A rule that is met on 64 and missed on the 48 alone is reported in those words, not as met."),
            "reading_labels": ["EVERY_STOP_RULE_MET", "SCOPE_CEILING_DECISION_34B", "PAUSE_A_STOP_RULE_IS_MISSED", "HARD_STOP_DECISION_34A_GUARD_INDUCED_COLLAPSE", "HARD_STOP_S1_FALSE_DECISION", "PAUSE_THE_STAGE_DID_NOT_RUN_CLEAN"],
            "clean_means": "all 384 units on disk, every planned observation built and evaluated (47,040 rows), no evaluation raised, every unit on rust, every entropy tuple under root 1069700 and namespace 10697005 with no reserved value",
        },
        "tables_to_be_reported": {
            "for": "the 48 unseen parents alone, the 64 parents pooled, and each block of 16 (Stage 3a, B1, B2, B3)",
            "S1": "every layer (baseline, reference, x11, x11g, x13c, one-ratio shadow): signed decisions, false SUPPORTs and false vetoes, parents with a false decision, by cell, vetoes without correspondence; for x13c and the shadow the "
                  "one-sided 95 % upper bound on the share of parents with a false decision (Clopper-Pearson: 0.0605 for 0 of 48, 0.0457 for 0 of 64); every false row of x13c or of the shadow with its tuple and digest",
            "S2": "the two fractions at each pitch; under correlated noise; the Decision 34 counts (reference fraction, retention) at both pitches; under white noise; cells 0 and 2 apart; by family; by faint corner; by lattice position; "
                  "by family and noise model; resampling over parents (share of resamples in which each floor clears)",
            "S2b": "cells 0, 2 and 3 at each pitch",
            "S2c": "SUPPORT of the true proposal at each pitch and pooled, the reference's SUPPORTs, the retention as the scorer has it and row-matched, each clause",
            "shadow": "false decisions and parents; recovery with the scorer's denominator and with the one Note 014 rules; rows recovered and lost by cell",
            "cell_19": "SUPPORT of the true proposal by slope (0.5, 1.0 um a voxel) and direction (along, across the shift)",
            "direction": "A_to_B against B_to_A at each pitch for cells 0 and 2 pooled, cell 0, cell 2 and cell 3, for x13c and for the reference, with a slot-level exchange test (`direction_table` of the rules file). The call on the split "
                         "Stage 3a showed at 8.640 um is made on the 48 unseen parents alone, because the 16 seen parents are where the split was found; the pooled table is given beside it",
            "routing_and_exceptions": "rows and calls with each PSD routing counter, by family and cell; rows with a fold-fit exception; rows with an evaluator message; evaluations that raised; slots that failed to build",
            "pure_python": "three units chosen by `spot_units` of the rules file from the rows of the stage (most routed calls; then most signed decisions of x13c; then most x11g decisions that x13c removes), run again in pure Python through "
                           "the frozen worker and compared in every column but the seconds and the backend name",
            "lag_ratios": "the largest formed lag ratio on every false decision of x11g, against the limit of 0.25",
            "predictions": "every range and call of this file beside its outcome",
            "cost": "sum of unit seconds, wall time, seconds per parent",
        },
        "no_interim_reading": ("Nothing of the stage is tabulated before all 384 units are on disk. While it runs I read only how many units have finished and whether any failed. The analysis script is written while the stage runs and is "
                               "tested on the rows of Stage 3a alone; its digest is recorded in `n15_stage3b_analysis_freeze.json` before the last unit is on disk. It may add tables; it may not change a rule or a call of this file."),
        "what_follows": {
            "if_every_stop_rule_is_met": "Note 015 reports it for both readings. The rehearsal on Schedule B is then complete; validation, freeze and promotion stay on hold for the joint review and the hardening patch of Note 014",
            "if_S1_is_missed": "hard stop. Every false row is listed with its tuple and digest so that it can be built again; I change nothing",
            "if_decision_34_branch_A_applies": "hard stop, as Note 014 rules: the guards cost the base evaluator too much in that stratum",
            "if_decision_34_branch_B_applies": "recorded as a scope ceiling of the base evaluator, as Note 014 rules; the revised sub-floor clause is Weaver's to write before any validation freeze, and the note says whether these rows would meet it",
            "if_another_yield_rule_is_missed": "pause; the fractions are listed by noise model, cell, family, corner, lattice position and direction",
            "if_S2b_is_missed": "pause; the builder, not the arm, needs attention",
            "if_the_stage_does_not_run_clean": "pause; the slot, row or unit is listed with its tuple and the exception text",
            "whatever_the_outcome": "the 64 parents are then seen worlds for this design: any change to the builder, the arm or a limit after this stage needs a namespace of its own for a full rehearsal",
        },
        "known_when_this_was_written": {
            "files_of_this_folder_sha256": known, "files_of_stage_3a_sha256": known_3a,
            "stage_3a_on_16_parents": {"scorer": {k: stage3a["scorer"][k] for k in ("S1_safety", "S2_yield", "S2b_realisation", "S2c_cell_15", "cell19_mild_tilt_diagnostic_curve", "shadow_x13c_oneratio", "all_stop_rules_met")},
                                       "stage_reading": stage3a["stage_reading"]},
            "sync_gate": {"claims": [c["claim"] if isinstance(c, dict) and "claim" in c else str(c) for c in sg.get("claims", [])][:12], "all_claims_hold": sg["all_claims_hold"]},
            "self_test": {"claims": [c["claim"] for c in st["claims"]], "all_claims_hold": st["all_claims_hold"], "cells_compared": st["totals"]["cells_compared"], "cells_that_differ": st["totals"]["cells_that_differ"], "units": st["units"]},
            "rules_self_test": {"claims": [c["claim"] for c in rs["claims"]], "all_claims_hold": rs["all_claims_hold"]},
            "nothing_of_stage_3b": "no world of the 48 parents has been built and no row of them exists",
        },
        "predictions": {
            "written_by": CALLS["written_by"],
            "basis": ["the 15,680 rows of Stage 3a and nothing else of this builder: `n15_stage3b_forecast.py` resamples the 16 seen parents to stand in for the 48 unseen ones, 20,000 times, within noise model and within noise model and lattice position",
                      "the weight of each seen parent is itself drawn (Dirichlet), because a forecast of new parents must carry the uncertainty of what 16 parents say about the 64 as well as the spread of a new sample",
                      fc["why_the_wider_ranges"],
                      "a resampling cannot show what the 16 parents do not hold: it gives S1 no chance of failing and gives a realisation of 96 in 96 no range; those calls are judgment and are marked so"],
            "ranges_are": "nine-in-ten ranges for the fraction named, for each reading; I expect about one in ten to miss. `realisation` ranges are by judgment",
            "ranges": ranges,
            "counts_on_the_48_new_parents": {"ranges": count_ranges, "false_decisions_of_x13c": 0, "false_decisions_of_the_one_ratio_shadow": 0, "rows_with_a_fold_fit_exception": 0, "rows_whose_evaluation_raised": 0, "slots_that_fail_to_build": 0,
                                             "seen_on_the_16_parents": seen["counts"]},
            "probability_that_each_is_true": {k: CALLS[k] for k in ("stop_rules", "stage_reading_on_the_64_parents_if_the_stage_runs_clean", "decision_34_given_no_false_decision", "direction_split_at_8.640_um_on_the_48_new_parents_alone", "other")},
            "how_sure": CALLS["how_sure"],
            "forecast_shares": {k: {scope: v[scope]["share_of_resamples_in_which"] for scope in SCOPES} for k, v in fc["forecasts"].items()},
            "direction_forecast": {k: v for k, v in fc["direction"].items() if k.startswith("x13c|") and k.endswith("|8.64")},
        },
        "time_estimate": {
            "basis": "Stage 3a as it ran: 16 parents of the same schedule through the same worker on 7 workers on this machine",
            "sum_of_unit_seconds_in_hours_if_the_load_is_as_at_stage_3a": core_h, "forecast_range_hours": [round(counts["core_seconds"][0] / 3600.0, 1), round(counts["core_seconds"][1] / 3600.0, 1)],
            "wall_hours_on_7_workers_if_the_load_is_as_at_stage_3a": quiet_wall_h,
            "load_assumption": ("The machine is shared with other programs and other sessions. Stage 3a took 2.06 hours of wall time for 14.25 hours of unit seconds. A sample taken just before this freeze, with no job of this session running, "
                                f"found {busy} of {n_log} logical processors busy on average. Seven workers beside that load ask for more than the machine has, so each unit takes longer than at Stage 3a and the wall time grows in proportion. "
                                "The figure holds only while the load stays about what it was at Stage 3a."),
            "load_sample": load_now,
            "wall_hours_expected_range": [6.0, 8.5], "sum_of_unit_seconds_in_hours_expected_range": [39.0, 59.0],
            "on_three_workers_before_the_freeze": "the three seen units took 0.58 to 0.82 of their Stage 3a seconds, so a unit's seconds measure the load as much as the work",
        },
        "run": {"workers": 7, "driver": "resumable unit by unit; a finished unit is written to disk at once and is not run again; the same command resumes after an interruption", "gpu": "none: the committed Round 10 code has no GPU path",
                "compute_units": 0.0, "command": "python -B -W error::RuntimeWarning n15_stage3b.py --part run --workers 7"},
    }
    path.write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    print("freeze written:", path.name, "| design digest", doc["design_digest"], "| sha256", S.file_sha(path), "| written", doc["written_utc"])
    return 0
