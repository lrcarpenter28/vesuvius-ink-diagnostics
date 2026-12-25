"""Note 013, Stage 3a: the design freeze (written once, before any world of the stage is built).

`python -B -W error::RuntimeWarning n13_stage3a.py --part freeze` calls `write_freeze()`.  The file it writes holds
the design and its digest, the bars as Note 012 rules them, what happens after each outcome, what was already known
when it was written, the reviewer's predictions, and the time estimate.  It refuses to overwrite itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

# The reviewer's predictions.  They are not bars.  Each range is for the fraction the 16 parents will give.
PREDICTIONS: dict[str, Any] = {
    "written_by": "Gaal, before the draw",
    "basis": [
        "Run H of Note 011 (another builder, white noise only, cell 2 at 15 um): cells 0 and 2 SUPPORT 0.40 at 8.640 and 0.21 at 9.362 (0.36 and 0.32 over 72 parents); cell 3 veto 0.63 and 0.49",
        "Run P of Note 011 (12 worlds, the proposal exactly on the truth): under correlated noise x13c SUPPORTs about half as often as under white noise (0.50 against 0.90) and vetoes a 34 um error 0.26 against 0.74",
        "Run P, 18 um beside a static share of 0.35: SUPPORT of the true proposal 0.47 under white noise and 0.13 under correlated noise; x13c keeps 0.50 of the reference's SUPPORTs",
        "part C of the builder audit of this note (8 audit parents, this builder, no decision rule): cells 0, 2 and 3 realise their class in 0.96 to 1.00 of the observations",
        "the self-test of this stage on the one seen world (parent 0 under the tests' namespace: white noise, on the lattice, band-pass, 8.640): no false decision in 136 rows; cells 0 and 2: 3 SUPPORTs of 4; cell 3: 1 veto of 2; "
        "cell 15: the reference SUPPORTs both true proposals and x11g drops both by the one-voxel contact guard (the gate reads 0.86 to 0.89 voxel; in Run P it read 1.2 to 1.7 voxels in the middle half of the rows); "
        "cell 19: x13c SUPPORTs the true proposal in 6 of 8 rows and vetoes the wrong one in 6 of 8",
    ],
    "ranges": {
        "cells0and2_support|8.64": [0.22, 0.45], "cells0and2_support|9.362": [0.15, 0.38],
        "cell3_veto|8.64": [0.28, 0.55], "cell3_veto|9.362": [0.22, 0.48],
        "correlated_cells0and2_support|8.64": [0.08, 0.33], "correlated_cells0and2_support|9.362": [0.05, 0.28],
        "correlated_cell3_veto|8.64": [0.08, 0.38], "correlated_cell3_veto|9.362": [0.05, 0.32],
        "realisation_cell0|8.64": [0.85, 1.0], "realisation_cell0|9.362": [0.85, 1.0], "realisation_cell2|8.64": [0.85, 1.0], "realisation_cell2|9.362": [0.85, 1.0],
        "realisation_cell3|8.64": [0.90, 1.0], "realisation_cell3|9.362": [0.90, 1.0],
        "cell15_support|8.64": [0.04, 0.36], "cell15_support|9.362": [0.04, 0.34], "cell15_support|pooled": [0.06, 0.34], "cell15_retention": [0.12, 0.60],
        "cell19|s0.5|along": [0.20, 0.55], "cell19|s0.5|across": [0.20, 0.55], "cell19|s1|along": [0.03, 0.30], "cell19|s1|across": [0.10, 0.45],
        "shadow_recovery": [0.45, 1.0],
    },
    "flags": {"S1_met": True, "S2_primary_met": False, "S2_correlated_subfloor_met": False, "S2b_met": True, "S2c_met": False, "shadow_bar_met": True, "all_stop_rules_met": False},
    "how_sure": {
        "S1_met": "about two in three; the rows most likely to break it are decisions on proposals whose label lies within a few um of the 25 um tolerance in the geometries where the surfaces come close (cells 2 to 7), the 6,144 oblique rows "
                  "without a correspondence (cell 14), where one SUPPORT is enough, and the worlds that combine correlated noise with the faint family, which no run with this builder has held",
        "S2_primary_met": "about two in five; the SUPPORT fraction at 9.362 um is the figure I expect nearest the floor, because half the parents carry correlated noise and Run H, which had none, gave 0.21 to 0.32 there",
        "S2_correlated_subfloor_met": "about one in three; correlated noise halved the SUPPORTs of x13c and cut its vetoes to a third in Run P, and each fraction rests on 8 parents",
        "S2b_met": "nearly certain, from the audit worlds",
        "S2c_met": "about two in five; both clauses sat within a few points of their floors in Run P, and on the seen world the one-voxel contact guard removed both SUPPORTs of the reference",
        "shadow_bar_met": "about two in three",
        "all_stop_rules_met": "about one in fifteen",
    },
    "runtime": {"core_minutes_per_parent": [40.0, 65.0], "wall_hours_for_16_parents_on_7_workers": [1.6, 2.6]},
}


def write_freeze() -> int:
    import n13_stage3a as S

    path = S.freeze_path()
    if path.exists():
        print("the freeze exists and is not written again:", path.name, "| sha256", S.file_sha(path))
        return 1
    checks = S.design_checks()
    assert checks["all_claims_hold"], "the fraction must check before it is frozen"
    st_path = HERE / f"{S.STEM}_selftest_summary.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    assert st["all_claims_hold"], "the self-test must pass before the freeze"
    assert st["script_sha256"] == S.file_sha(HERE / f"{S.STEM}.py"), "the self-test must have been run with this script"
    known = {}
    for name in ("n13_builder_audit_AD.json", "n13_builder_audit_B.json", "n13_builder_audit_C.json", "n13_builder_audit_followup.json", "n13_tilt_height_probe.json", "n13_cell9_overlap_probe.json", f"{S.STEM}_selftest_summary.json", f"{S.STEM}_selftest_rows.csv",
                 f"{S.STEM}_design_check.json"):
        known[name] = S.file_sha(HERE / name)
    doc = {
        "what": "Note 013, Stage 3a: design freeze. Written before any world of namespace 10697005 was built. A rehearsal on the dev rehearsal root: nothing it produces is a validation result and no hold changes with it.",
        **S.provenance(),
        "design": S.design_block(), "design_digest": S.design_digest(),
        "fraction": {k: checks[k] for k in ("parents", "factor_levels", "parent_levels", "defining_words", "alias_sets_of_two_factor_interactions", "cells_by_family_block", "observations_per_family_block_and_pitch")},
        "planned": {"parents": 16, "units": 128, "directed_observations": 15680, "per_parent": 980},
        "why_this_fraction": ("Note 012 asks for a balanced 16-parent quarter fraction. Six two-level factors in 16 runs reach resolution IV at most, so no main effect is aliased with a two-factor interaction and two-factor interactions are aliased "
                              "among themselves. The generators put lattice position, noise model and faint corner in different pairs, so those three with any one sign factor form a full 2^4; the interactions among the three are aliased only "
                              "with interactions between two sign factors."),
        "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "namespace_used_before": False, "tuples": "[root, namespace, parent, 9000 + family] and [root, namespace, parent, 1000 x family + 10 x cell + pitch], as the builder lays them out",
                  "reserved_roots": list(S.RESERVED), "reserved_roots_are": "refused by the builder and by this script in every position; never instantiated",
                  "stage_3b": "would draw the other 48 parents under the same namespace, so that the 64 parents are Schedule B under one namespace; that is the reviewer's proposal and is Weaver's to rule"},
        "bars": {
            "source": "Note 012, Decisions 21 to 28, as `score_v2_schedule_stop_rules` computes them on typed rows; this script computes each again without rounding and reports any difference",
            "S1": "no parent with a false decision of x13c: a SUPPORT of a proposal that is not CORRECT, or a veto of a CORRECT one; every family, cell, pitch, noise model and direction; white and correlated noise are also listed apart",
            "S2": "cellular, band-pass and faint families: SUPPORT fraction of realised CORRECT on cells 0 and 2 pooled, and veto fraction of realised WRONG on cell 3, each 0.25 or more at each pitch; under correlated noise alone each 0.15 or more",
            "S2b": "cells 0, 2 and 3 realise the intended class in 0.60 or more of their observations at each pitch",
            "S2c": "cell 15, true proposal: SUPPORT 0.20 or more at each pitch and 0.25 or more pooled, or x13c SUPPORTs numbering 0.45 or more of the reference's under NX",
            "shadow": "the one-ratio shadow: no parent with a false decision and half or more of the correct x11g decisions that x13c gave up as unavailable recovered; reported beside the stop rules, not one of them",
            "reported_without_a_bar": ["the cell 19 curve by slope and direction", "cells 16, 17 and 18", "the baseline column on the FROZEN noise estimate", "the station-pair line", "the PSD routing counters", "seconds per parent"],
        },
        "what_16_parents_can_show": ("A zero-tolerance safety bar is as strict on 16 parents as on 64: one false decision misses it. A yield fraction from 16 parents is wide: each is listed with the interval that resampling the 16 parents gives "
                                     "and with the share of resamples in which its floor clears. A floor cleared here by a small margin is not a promise that 64 parents clear it."),
        "what_follows": {
            "if_the_stage_is_clean_and_every_stop_rule_is_met": "Note 013 reports the measured cost and the estimate for the other 48 parents; Stage 3b is Weaver's and Landon's call",
            "if_a_slot_fails_to_build_or_an_evaluation_raises": "pause; the slot or row is listed with its tuple",
            "if_S1_is_missed": "pause; every false row is listed with its tuple and digest so that it can be built again",
            "if_S2_or_S2c_is_missed": "pause; the fractions are listed by noise model, cell, family, corner and lattice position",
            "if_S2b_is_missed": "pause; the builder, not the arm, needs attention",
            "if_anything_is_changed_after_this_stage": "the 16 parents are then seen worlds for the changed design, and a full rehearsal needs a namespace of its own",
        },
        "known_when_this_was_written": {
            "files_sha256": known,
            "from_the_builder_audit": [
                "cell 9: fit voxels lie under the buffered masks of every displaced proposal (384 of 384 on the audit worlds, 6 to 1,012 voxels, all in the destination mask); on the seen world trimming them moves no verdict and no reason",
                "9 of 1,408 ring-fitted observations on the audit worlds had their buffered masks trimmed by the builder's own repair; the invariant holds on the masks handed over",
                "cells 16 and 19: the builder's truth (18 um plus 2.5 voxels x slope) is confirmed; read one voxel farther from the mid-plane the registered displacement differs from the builder's rule by -0.02 um in the mean along the shift; "
                "at the builder's 1.25 voxels it reads 0.36 um less because each chart holds a small share of the other sheet; the class is right in 1,024 of 1,024 rows",
                "cells 2 and 3 (partial overlap): a rigid registration over the whole target reads less than the label (cell 2 by 1.8 um, cell 3 by 0.5 um in the mean); on the pixels where both surfaces are 0.75 voxel or more from the mid-plane "
                "the mean difference is under 0.15 um (sd 2.1 um), on the other pixels it is -4.0 and -9.5 um; world by world the difference on the separated pixels runs from -4.9 to +3.8 um, so this registration cannot confirm a class "
                "whose label lies within about 5 um of the tolerance",
                "labels near the tolerance: cell 3 is labelled within 5 um of it in 8 of 96 rows of the positive families (lowest 28.7 um; in that block the registration reads 23.7 to 25.6 um on the separated pixels); "
                "cells 6, 7 and 12 sit at the tolerance by design (cell 12: 27.7 to 28.8 um in every row)",
                "cell 15: the label is the shift of the moving part by construction (error 0 or 34 um); the correlation peak of the two charts lies at 6 to 17 um of the 18 um (median 13.5 um) because the static part draws it towards zero",
                "cell 4 (pinch fold): registration over the whole target reads 0.9 um less than the label in the mean (sd 1.8 um), no class differs; the separated-pixel test does not apply to it",
                "worlds built inside and outside the accelerator block, and with either texture backend, are bit-identical on every slot compared",
                "no slot failed to build on the audit worlds (7,840 observations) and a second build is bit-identical",
            ],
            "from_the_self_test": {"rows": st["tabulations"]["rows"], "false_decisions_by_layer": {k: v["false_decisions"] for k, v in st["tabulations"]["S1_by_layer"].items()},
                                   "signed_decisions_by_layer": {k: v["signed_decisions"] for k, v in st["tabulations"]["S1_by_layer"].items()}, "scorer": {k: st["scorer"][k] for k in ("S2_yield", "S2c_cell_15", "cell19_mild_tilt_diagnostic_curve")}},
        },
        "predictions": PREDICTIONS,
        "time_estimate": {**st["estimate_for_the_stage"], "seconds_per_observation_on_the_seen_world": st["runtime"]["seconds_per_observation_evaluation"]},
        "run": {"workers": 7, "driver": "resumable unit by unit; a finished unit is written to disk at once and is not run again", "gpu": "none: the committed Round 10 code has no GPU path", "compute_units": 0.0},
    }
    path.write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8")
    print("freeze written:", path.name, "| design digest", doc["design_digest"], "| sha256", S.file_sha(path))
    return 0
