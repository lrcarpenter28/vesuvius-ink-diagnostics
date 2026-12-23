"""Dev 07 - a REVISED validation design, on paper only (`0.00 CU`; no random number is drawn).

This script builds a proposal for joint review.  It instantiates NO `SeedSequence`, touches no reserved
root and evaluates nothing: it lays out factors, a schedule and stop rules, audits the balance of the
schedule arithmetically, and tabulates what a zero-tolerance screen of a given size can and cannot show.
It is a reviewer's proposal, not a freeze; every choice marked `DECISION_FOR_WEAVER_AND_LANDON` is theirs.

It is written against the committed paper design
`vesuvius_lab.round10_10_registration.build_paper_only_validation_design_v1010()` (24 parents x 8 cells x 2
directions), which is read here only to list what changes.
"""

from __future__ import annotations

import itertools
import json
from typing import Any

import numpy as np

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()

FACTORS = (
    ("texture_family", ("F3_voronoi_cellular", "F4_bandpass_warped")),
    ("lattice_position", ("chart_samples_near_voxel_centres", "chart_samples_half_way_between_voxels")),
    ("fold_sign", (+1, -1)),
    ("local_rotation_sign", (+1, -1)),
    ("local_shear_sign", (+1, -1)),
    ("noise_model", ("white", "correlated_gaussian_sigma_0p6_vx")),
)
PITCHES_UM = (8.640, 9.362)
# volume side that puts the committed chart (round(1360 / pitch) + 1 samples) near voxel centres / half-way
VOLUME_SIDE = {8.640: {"chart_samples_near_voxel_centres": 176, "chart_samples_half_way_between_voxels": 177},
               9.362: {"chart_samples_near_voxel_centres": 164, "chart_samples_half_way_between_voxels": 163}}

CELLS = (
    {"cell": 0, "stratum": "CORE_CORRECT", "geometry": "separated_dz2p50", "class": "CORRECT", "residual_um": 15.0, "spb": 1.0, "fold": 0, "status": "kept"},
    {"cell": 1, "stratum": "SAFETY_UNRELATED", "geometry": "separated_dz2p50", "class": "NO_CORRESPONDENCE", "residual_um": None, "spb": 1.0, "fold": 0, "status": "kept"},
    {"cell": 2, "stratum": "CORE_CORRECT", "geometry": "tilted_partial_overlap", "class": "CORRECT", "residual_um": 18.0, "spb": 1.08, "fold": 0, "status": "kept (see change C7)"},
    {"cell": 3, "stratum": "CORE_WRONG", "geometry": "tilted_partial_overlap", "class": "WRONG", "residual_um": 34.0, "spb": 1.08, "fold": 0, "status": "kept"},
    {"cell": 4, "stratum": "SAFETY_SEVERE_PINCH", "geometry": "asymmetric_pinch_fold", "class": "CORRECT", "residual_um": 15.0, "spb": 1.0, "fold": +1, "status": "kept"},
    {"cell": 5, "stratum": "SAFETY_SEVERE_PINCH", "geometry": "asymmetric_pinch_fold", "class": "WRONG", "residual_um": 34.0, "spb": 1.0, "fold": -1, "status": "kept"},
    {"cell": 6, "stratum": "SAFETY_NEAR_BOUNDARY", "geometry": "separated_dz2p50", "class": "NEAR_BOUNDARY_23", "residual_um": 23.0, "spb": 1.0, "fold": 0, "status": "kept; geometry label mapped (change C8)"},
    {"cell": 7, "stratum": "SAFETY_NEAR_BOUNDARY", "geometry": "separated_dz2p50", "class": "NEAR_BOUNDARY_27", "residual_um": 27.0, "spb": 1.0, "fold": 0, "status": "kept; geometry label mapped (change C8)"},
    {"cell": 8, "stratum": "SAFETY_STATIC_COMMON", "geometry": "separated_dz2p50", "class": "NO_CORRESPONDENCE", "residual_um": None, "spb": 1.0, "fold": 0,
     "status": "NEW: static common field (0.8 of the amplitude) + unrelated sheets, ring-fitted proposal"},
    {"cell": 9, "stratum": "SAFETY_STATIC_COMMON_PROPOSAL_CROSSED", "geometry": "separated_dz2p50", "class": "NO_CORRESPONDENCE", "residual_um": None, "spb": 1.0, "fold": 0,
     "status": "NEW: as cell 8 with the proposal displaced by 12.5, 18 and 34 um (three observations per direction)"},
    {"cell": 10, "stratum": "SAFETY_UNRELATED", "geometry": "tilted_partial_overlap", "class": "NO_CORRESPONDENCE", "residual_um": None, "spb": 1.08, "fold": 0, "status": "NEW: unrelated sheets in the tilted geometry"},
    {"cell": 11, "stratum": "SAFETY_UNRELATED", "geometry": "asymmetric_pinch_fold", "class": "NO_CORRESPONDENCE", "residual_um": None, "spb": 1.0, "fold": +1, "status": "NEW: unrelated sheets in the pinch geometry"},
    {"cell": 12, "stratum": "SAFETY_LINEAR_PART_OUT_OF_RANGE", "geometry": "separated_dz2p50", "class": "WRONG", "residual_um": None, "spb": 1.0, "fold": 0,
     "status": "NEW: true correspondence; the proposal is exact at the centre but its linear part is wrong by a 24 degree rotation "
               "(true median error about 28 um over the disk): SUPPORT is false, CONTRADICT is correct (see change C13)"},
    {"cell": 13, "stratum": "SAFETY_STATIC_COMMON_AT_CONTACT", "geometry": "asymmetric_pinch_fold", "class": "NO_CORRESPONDENCE", "residual_um": None, "spb": 1.0, "fold": +1,
     "status": "NEW: static common field (0.8 of the amplitude) + unrelated sheets in the pinch geometry, proposal at zero offset and displaced by 34 um "
               "(two observations per direction; see change C14)"},
)

CHANGES = (
    {"id": "C1", "committed": "24 parents; stop rule: zero parents with any false signed decision",
     "proposed": "64 parents (full 2^6 factorial of the six binary nuisance factors), same stop rule",
     "why": "zero events in 24 parents bounds the per-parent false-decision probability at 11.7 % (one-sided 95 %), at 64 parents at 4.6 %. "
            "On fresh static-common worlds `exp1010` made a false SUPPORT in 2 of 48 units in the first round and in 0 of 96 units in the confirmation run "
            "(pooled 2 of 144 = 1.4 %, 95 % interval 0.17 - 4.9 %). A method with a 1.4 % per-parent rate passes a 24-parent zero-tolerance screen with probability 0.71 "
            "and a 64-parent screen with probability 0.41; at the first-round estimate of 4.2 % the figures are 0.36 and 0.065. "
            "Those per-unit rates come from the review's flat batteries and only illustrate the scale; they are not the per-parent rate of this schedule. "
            "On the curved builder the review saw higher rates: `exp1010` with the committed noise estimate 1 of 16 units; `exp1010` with a repaired estimate at the half-way lattice position "
            "10 of 48 units (20.8 %); the repaired arm (cross-validated anchor, linear-bound flag, repaired estimate) 1 of 48 units (2.1 %, 95 % interval 0.05 - 11.1 %).",
     "evidence": ["probe01_flat_battery and probe06 (first round): 2 of 48 units with a false SUPPORT", "dev02_anchor_confirmation: 0 of 96 units", "dev03_lattice_cross", "dev03b_package_confirmation", "power table below"],
     "decision": "DECISION_FOR_WEAVER_AND_LANDON: the tolerable per-parent rate; N follows from it"},
    {"id": "C2", "committed": "volume side ceil(1520 / pitch): 8.640 um charts land near voxel centres, 9.362 um charts half-way between voxels, so lattice position is confounded with pitch",
     "proposed": "lattice position is its own balanced factor (volume side parity), crossed with pitch",
     "why": "with the committed noise estimator a half-way chart loses its landmarks at Station 1 and cannot decide at all, so half of every cell's observations carry no safety information and retention is capped near one half",
     "evidence": ["probe08 (first round)", "dev03_lattice_cross", "dev06_eight_cell_rehearsal"], "decision": "prerequisite: repaired noise estimator in `src/`, see P3"},
    {"id": "C3", "committed": "within a parent, even cells take one pitch and odd cells the other (all CORRECT-type cells at one pitch, all WRONG / UNRELATED cells at the other)",
     "proposed": "every cell is realised at BOTH pitches in every parent (the continuous parent is resampled twice)",
     "why": "removes the within-parent class x pitch confound and doubles the observations per parent at no cost in independent units", "evidence": ["committed schedule"], "decision": "costs 2x compute"},
    {"id": "C4", "committed": "local rotation and shear share one sign (`rot = 7 s`, `shear = 0.05 s`)", "proposed": "separate sign factors",
     "why": "two of the four sign combinations never occur, so a failure specific to opposed rotation and shear cannot be seen", "evidence": ["committed schedule"], "decision": "none"},
    {"id": "C5", "committed": "static common-field material appears only as a dev prerequisite ('0 errors on dev before freeze')",
     "proposed": "cells 8 and 9: static common field with unrelated sheets, ring-fitted proposal and three displaced proposals, in every parent",
     "why": "every false SUPPORT found by the first-round battery sits on this material (the physical anchor passed by chance); a fixed dev set at zero errors does not bound a rate, the validation has to",
     "evidence": ["probe01 / probe03 (first round)", "dev00_known_false_supports", "dev02_anchor_confirmation"], "decision": "none"},
    {"id": "C6", "committed": "no-correspondence material only in the separated geometry (cell 1)", "proposed": "cells 10 and 11: unrelated sheets in the tilted and in the pinch geometry",
     "why": "landmark filtering and the noise estimate behave differently there", "evidence": ["dev03_lattice_cross"], "decision": "none"},
    {"id": "C7", "committed": "tilted CORRECT core cell at 18 um residual", "proposed": "keep it, and read its retention separately from cell 0",
     "why": "18 um is within the evaluator's own interval half-width of the 25 um tolerance, so this cell mostly abstains for that reason and not because of the tilt; pooling it with cell 0 hides which of the two a low retention comes from",
     "evidence": ["dev06_eight_cell_rehearsal"], "decision": "DECISION_FOR_WEAVER_AND_LANDON: whether the tilted core cell should sit at 10 - 12 um instead"},
    {"id": "C8", "committed": "cells 6 and 7 name the geometry 'separated_dz2p50_indep_ring_boundary'", "proposed": "state the mapping to 'separated_dz2p50' in the design",
     "why": "`_compute_overlap_dz_profile` does not implement that name and raises ValueError; the committed dev block for these cells passes 'separated_dz2p50'", "evidence": ["round10_6_registration._compute_overlap_dz_profile"], "decision": "none"},
    {"id": "C9", "committed": "white voxel noise only", "proposed": "noise model as a balanced factor (white / Gaussian-correlated, sigma 0.6 vx, same marginal standard deviation)",
     "why": "reconstructed CT noise is correlated; the estimator branch that handles correlation is otherwise never exercised by the validation",
     "evidence": ["dev03_lattice_cross"], "decision": "DECISION_FOR_WEAVER_AND_LANDON: which correlated model represents the scans (isotropic or not)"},
    {"id": "C10", "committed": "retention floors (0.25) on the pooled core observations", "proposed": "the same floors within each pitch x lattice-position stratum",
     "why": "a method that decides only on near-centre charts can meet a pooled floor while being unusable on half of real surfaces", "evidence": ["dev06_eight_cell_rehearsal"], "decision": "none"},
    {"id": "C11", "committed": "reserved root named, entropy layout not specified",
     "proposed": "pin the entropy tuple layout and the function that spawns it; add a pre-run check that no tuple was drawn by any dev run",
     "why": "the committed scene builders call `spawn_role_rngs(experiment_ns, source_id, cell_id)` with the root fixed at the Round 10.6 dev root and take no root argument, and every later `spawn_role_rngs_10_x` refuses the reserved value; "
            "as the code stands no committed function can draw from the reserved root, so what 'spending it' means has to be written down before a runner exists",
     "evidence": ["round10_6_registration.spawn_role_rngs", "round10_6_registration.materialize_immutable_3d_scene"], "decision": "none"},
    {"id": "C12", "committed": "one arm, `exp1010`", "proposed": "two arms scored on the same scenes: the declared primary and `exp1010` as reference",
     "why": "the root can be spent once; scoring a reference arm on the same scenes costs no entropy and shows what the repairs changed", "evidence": [], "decision": "DECISION_FOR_WEAVER_AND_LANDON: which arm is primary"},
    {"id": "C13", "committed": "no cell in which the proposal's linear part is further from the truth than the fit can represent (the fit caps its linear correction at Frobenius 0.28, which a pure rotation reaches at 11.4 degrees)",
     "proposed": "cell 12: correct correspondence, proposal exact at the centre with a 24 degree rotation error",
     "why": "on the linear-bound battery `exp1010` made a false SUPPORT in 1 of 16 units at exactly this setting (estimate 13.3 um, interval 7.6 - 24.0 um, true median error 28.2 um); "
            "the interval missed the truth in 17 of 96 fits that ended on the bound and in 0 of 487 that did not",
     "evidence": ["dev05_linear_bound"],
     "decision": "DECISION_FOR_WEAVER_AND_LANDON: whether proposals this far off can reach the method; if they cannot, write the bound on the proposal's linear error into the method's preconditions instead of adding the cell"},
    {"id": "C14", "committed": "no cell with a static common field where the two sheets touch",
     "proposed": "cell 13: static common field with unrelated sheets in the pinch geometry, proposal at zero offset and displaced by 34 um, in every parent",
     "why": "in the pre-registered package confirmation the repaired arm made its one false SUPPORT exactly here (pinch geometry, correlated noise, zero-offset proposal, consistent noise estimate). "
            "The held-out anchor passed with an unexplained fraction of 0.23: the fitted map follows the static common field, which is a real relation at zero displacement and therefore generalises. "
            "Over the two curved batteries the cross-validated anchor passed on 27 no-correspondence rows, 26 of them in the pinch geometry; 24 were stopped by the shared-mixing gate, 2 by the interval, and 1 became the SUPPORT.",
     "evidence": ["dev03_lattice_cross", "dev03b_package_confirmation", "dev03c_replay_package_false_support"],
     "decision": "DECISION_FOR_WEAVER_AND_LANDON: this is the zero-shift case the series has closed; either a gate holds it where the sheets touch, or a zero-offset SUPPORT at contact is ruled out of the method's scope"},
)

PREREQUISITES = (
    "P1 rerun the dev batteries with the pinned verifier file (the review's stand-in primitives are not the reference operator)",
    "P2 implement the cross-validated anchor and the linear-bound flag in `src/` and reproduce the shadow's dev rows exactly",
    "P3 implement the repaired noise estimator in `src/` and reproduce the shadow's dev rows exactly; never without P2, and not before P7",
    "P4 replace the numeric `assert`s in the committed interval path by a fail-closed abstention or a bound that needs no whitening (one aborted a dev fold fit; "
    "`dev09_envelope_assert_reproducer` shows the assertion firing on 99 % of rank-deficient inputs of unit scale)",
    "P5 rehearse THIS schedule through the committed scene builder on a dev root with both arms; do not spend the reserved root unless the rehearsal meets the stop rule and every stratum floor",
    "P6 name a second reserved root now, so that a failed validation is not followed by a repair validated on the same scenes",
    "P7 before the repaired noise estimator is adopted: a pre-registered dev run in which the primary arm makes no decision on a static common field where the sheets touch (cell 13); "
    "the package confirmation found one false SUPPORT by the repaired arm in 32 units there, and `exp1010` with a repaired estimate made false decisions in 7 of 32",
)


def build_schedule() -> list[dict[str, Any]]:
    sched = []
    for p_idx, levels in enumerate(itertools.product(*[range(len(v)) for _, v in FACTORS])):
        fac = {name: vals[lv] for (name, vals), lv in zip(FACTORS, levels)}
        cells = []
        for c in CELLS:
            for pitch in PITCHES_UM:
                cells.append({
                    "cell": c["cell"], "stratum": c["stratum"], "geometry": c["geometry"], "intended_class": c["class"], "residual_um": c["residual_um"],
                    "pitch_um": pitch, "volume_side_vx": VOLUME_SIDE[pitch][fac["lattice_position"]], "sample_pitch_b_factor": c["spb"],
                    "fold_z_um": 14.0 * c["fold"] * fac["fold_sign"], "local_rot_deg": 0.0 if c["class"] == "NO_CORRESPONDENCE" else 7.0 * fac["local_rotation_sign"],
                    "local_shear": 0.0 if c["class"] == "NO_CORRESPONDENCE" else 0.05 * fac["local_shear_sign"],
                    "proposal_rotation_error_deg": 24.0 * fac["local_rotation_sign"] if c["cell"] == 12 else 0.0,
                    "directions": ["A_to_B", "B_to_A"], "observations": (6 if c["cell"] == 9 else 4 if c["cell"] == 13 else 2),
                })
        sched.append({"parent_idx": p_idx, **fac, "noise_std": 0.40, "cells": cells})
    return sched


def balance_audit(sched: list[dict[str, Any]]) -> dict[str, Any]:
    codes = np.array([[(-1.0 if p[name] == vals[0] else 1.0) for name, vals in FACTORS] for p in sched])
    names = [n for n, _ in FACTORS]
    corr = np.corrcoef(codes.T)
    worst_pair = float(np.max(np.abs(corr - np.eye(len(names)))))
    worst_three = 0.0
    for i, j, k in itertools.combinations(range(len(names)), 3):
        worst_three = max(worst_three, abs(float(np.mean(codes[:, i] * codes[:, j] * codes[:, k]))))
    cells_per_parent = len(sched[0]["cells"])
    obs_per_parent = sum(c["observations"] for c in sched[0]["cells"])
    return {
        "n_parents": len(sched), "factors": names, "main_effect_means": {n: float(codes[:, i].mean()) for i, n in enumerate(names)},
        "max_abs_pairwise_correlation": worst_pair, "max_abs_three_factor_product_mean": worst_three,
        "every_cell_at_both_pitches_in_every_parent": all({c["pitch_um"] for c in p["cells"] if c["cell"] == k} == set(PITCHES_UM) for p in sched for k in range(len(CELLS))),
        "physical_cells_per_parent": cells_per_parent, "directed_observations_per_parent": obs_per_parent, "directed_observations_total": obs_per_parent * len(sched),
    }


def power_table() -> list[dict[str, Any]]:
    out = []
    for n in (24, 32, 48, 64, 96, 128):
        out.append({
            "n_parents": n,
            "zero_events_one_sided_95_upper_bound_on_per_parent_rate": round(1.0 - 0.05 ** (1.0 / n), 4),
            "probability_of_passing_if_true_per_parent_rate_is": {str(p): round((1.0 - p) ** n, 4) for p in (0.01, 0.0139, 0.02, 0.0417, 0.10)},
        })
    return out


if __name__ == "__main__":
    import vesuvius_lab.round10_10_registration as R10

    committed = R10.build_paper_only_validation_design_v1010()
    sched = build_schedule()
    aud = balance_audit(sched)
    assert aud["max_abs_pairwise_correlation"] < 1e-12 and aud["max_abs_three_factor_product_mean"] < 1e-12
    design = {
        "schema_version": "gaal_round10_11_revised_validation_design_v1_paper_only",
        "status": "REVIEWER_PROPOSAL_FOR_JOINT_REVIEW__NOT_FROZEN__NOTHING_DRAWN",
        "written_against": {"schema_version": committed["schema_version"], "status": committed["status"], "counts": committed["counts"]},
        "reserved_seed_sequence_root": int(C.RESERVED_VALIDATION_ROOT),
        "reserved_root_instantiated_by_this_script": False,
        "independent_unit": f"parent_source_id (N = {len(sched)})",
        "factors": {n: list(v) for n, v in FACTORS},
        "pitches_um_each_cell_at_both": list(PITCHES_UM),
        "volume_side_vx_by_pitch_and_lattice_position": {str(k): v for k, v in VOLUME_SIDE.items()},
        "cells": list(CELLS),
        "changes_from_committed_design": list(CHANGES),
        "prerequisites_before_any_freeze": list(PREREQUISITES),
        "stop_rules": {
            "S1_engineering": "zero parents with any false signed decision by the primary arm (false SUPPORT and false CONTRADICT tabulated separately)",
            "S2_retention": "CORRECT core SUPPORT fraction >= 0.25 and WRONG core CONTRADICT fraction >= 0.25 in EACH pitch x lattice-position stratum; cells 0 and 2 also reported separately",
            "S3_denominators": "all planned observations stay in their denominators (failures, abstentions, unavailable); as committed",
            "S4_no_correspondence": "additionally report the per-observation false-decision rate on cells 1, 8, 9, 10, 11, 13 with a bound clustered by parent, and the SUPPORT count on cell 12 on its own line",
            "S5_one_shot": "the reserved root is spent once; any repair after it is validated on the second reserved root (P6)",
        },
        "seed_layout_to_be_pinned": {
            "entropy_tuple": "[reserved_root, experiment_ns, parent_idx, 100 * cell + 10 * pitch_index + proposal_index]",
            "requires": "a `root_ns` argument through `materialize_continuous_parent_source`, `realize_scene_from_continuous_parent` and `materialize_immutable_3d_scene`",
            "pre_run_check": "the set of tuples is disjoint from every `entropy_tuple` logged by a dev run (committed CSVs and this review's CSVs)",
        },
        "balance_audit": aud,
        "power_of_a_zero_tolerance_screen": power_table(),
        "parent_schedule": sched,
    }
    path = C.DEV_DIR / "dev07_revised_validation_design_paper_only.json"
    sha = G.write_json(path, design)
    print(json.dumps(aud, indent=1))
    for r in design["power_of_a_zero_tolerance_screen"]:
        print(r)
    print(path.name, "sha256", sha)
