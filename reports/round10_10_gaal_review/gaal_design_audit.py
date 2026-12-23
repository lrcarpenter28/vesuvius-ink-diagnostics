"""Independent audit of the paper-only `24 x 8 x 2 = 384` validation design (`0.00 CU`; read-only).

Reads the committed `round10_10_proposed_validation_design.json`; nothing is simulated and the reserved
SeedSequence root `1070000` is not instantiated anywhere in this file (it is only read back as an integer
from the committed JSON to confirm it is still flagged unspent).
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

import gaal_probe_common as G

RT = G.assert_governed_runtime()
PACK = G.REPO_ROOT / "reports/round10_10_registration"
CURVED_HALF_EXTENT_UM = 680.0  # default `grid_half_um` of `materialize_immutable_3d_scene`


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 12)


def chart_offset(pitch_nominal: float, half: float) -> dict[str, float]:
    n_side = int(round(2.0 * half / pitch_nominal)) + 1
    sp = 2.0 * half / (n_side - 1)
    off = half * (sp / pitch_nominal - 1.0)
    return {"nominal_sample_pitch_um": round(pitch_nominal, 5), "n_side": n_side, "realised_spacing_um": round(sp, 6), "per_axis_centre_offset_um": round(off, 4), "max_label_shift_um": round(abs(off) * math.sqrt(2.0), 4)}


def main() -> None:
    d = json.loads((PACK / "round10_10_proposed_validation_design.json").read_text(encoding="utf-8"))
    sched = d["parent_cell_schedule_24x8"]
    n_par = len(sched)
    out: dict[str, Any] = {"probe": "gaal_design_audit", "runtime": RT, "design_status": d["status"], "reserved_root_flagged_spent": d["reserved_root_spent_in_10_10"]}

    # ---- 1. counts ------------------------------------------------------------------------
    n_cells = sum(len(p["cells"]) for p in sched)
    out["counts"] = {"parents": n_par, "physical_cells": n_cells, "directed_observations": 2 * n_cells,
                     "cells_by_stratum": dict(Counter(c["stratum"] for p in sched for c in p["cells"])),
                     "independent_units": n_par,
                     "note": "the two directions of a cell are the same volume observed from each side; 384 directed observations carry 24 independent parents"}

    # ---- 2. factor table and aliasing -----------------------------------------------------
    fam = np.array([1.0 if p["texture_family"].startswith("F3") else -1.0 for p in sched])
    pbit = np.array([1.0 if p["cells"][0]["pitch_um"] == 8.64 else -1.0 for p in sched])
    fold = np.array([float(np.sign(p["cells"][4]["fold_z_um"])) for p in sched])
    deform = np.array([float(p["cells"][0]["deform_sign"]) for p in sched])
    rot = np.array([float(np.sign(p["local_rot_deg"])) for p in sched])
    shear = np.array([float(np.sign(p["local_shear"])) for p in sched])
    rep = np.array([p["parent_idx"] // 8 for p in sched], dtype=float)
    out["family_aliasing"] = {
        "one_way": {"pitch": _corr(fam, pbit), "fold": _corr(fam, fold), "deform": _corr(fam, deform)},
        "two_way": {"pitch_x_fold": _corr(fam, pbit * fold), "pitch_x_deform": _corr(fam, pbit * deform), "fold_x_deform": _corr(fam, fold * deform)},
        "three_way_pitch_x_fold_x_deform": _corr(fam, pbit * fold * deform),
        "family_counts_within_each_pitch_fold_deform_combination": {
            f"pitch{int(a):+d}_fold{int(b):+d}_deform{int(c):+d}": {"F3": int(np.sum((pbit == a) & (fold == b) & (deform == c) & (fam > 0))), "F4": int(np.sum((pbit == a) & (fold == b) & (deform == c) & (fam < 0)))}
            for a, b, c in itertools.product((1.0, -1.0), repeat=3)
        },
        "where_the_three_way_alias_can_bite": "only in cells 4 and 5 (the pinch cells are the only ones with a non-zero fold); cells 0-3 and 6-7 have no fold factor, and family is exactly balanced against pitch x deform there",
        "committed_audit_scope": "1-way and 2-way only; the fold correlation it reports as 0.0 for cells 0-3 and 6-7 is 'not applicable' (constant fold), not a measured balance",
    }
    out["other_aliasing"] = {
        "local_rot_sign_vs_local_shear_sign": _corr(rot, shear),
        "distinct_rot_shear_sign_combinations_used": sorted({(int(a), int(b)) for a, b in zip(rot, shear)}),
        "consequence": "rotation sign and shear sign always agree, so only 2 of the 4 local linear maps are exercised and their effects cannot be separated",
        "family_vs_replicate_block": _corr(fam, rep),
    }

    # ---- 3. within-parent structure -------------------------------------------------------
    same_pitch_correct_cells = sum(1 for p in sched if p["cells"][0]["pitch_um"] == p["cells"][2]["pitch_um"])
    core_class_pitch_split = sum(1 for p in sched if p["cells"][3]["pitch_um"] != p["cells"][0]["pitch_um"])
    nb_split = sum(1 for p in sched if p["cells"][6]["pitch_um"] != p["cells"][7]["pitch_um"])
    out["within_parent_structure"] = {
        "parents_where_both_core_CORRECT_cells_share_one_pitch": same_pitch_correct_cells,
        "parents_where_core_WRONG_cell_is_at_the_other_pitch": core_class_pitch_split,
        "parents_where_boundary_23_and_27_cells_are_at_different_pitches": nb_split,
        "consequence": "class and pitch are balanced ACROSS parents but perfectly confounded WITHIN each parent, so no within-parent CORRECT-vs-WRONG contrast at matched pitch exists (the development gentle-pinch series did have one)",
        "pitch_by_cell_across_parents": {f"cell_{ci}": dict(Counter(str(p["cells"][ci]["pitch_um"]) for p in sched)) for ci in range(8)},
        "jump_um_by_cell": {f"cell_{ci}": sched[0]["cells"][ci]["jump_um"] for ci in range(8)},
    }

    # ---- 4. chart-scale offset inherited by each cell (same chart builder as the flat battery) ----
    rows = []
    for ci in range(8):
        c0 = sched[0]["cells"][ci]
        for pitch in (8.64, 9.362):
            a = chart_offset(pitch, CURVED_HALF_EXTENT_UM)
            b = chart_offset(pitch * float(c0["sample_pitch_b_factor"]), CURVED_HALF_EXTENT_UM)
            rows.append({"cell": ci, "stratum": c0["stratum"], "jump_um": c0["jump_um"], "pitch_um": pitch,
                         "A_to_B_destination_chart_B": b, "B_to_A_destination_chart_A": a})
    out["chart_scale_offset_by_cell"] = {
        "assumption": f"curved scenes use `_build_surface_from_z_profile` with half-extent {CURVED_HALF_EXTENT_UM} um (the `materialize_immutable_3d_scene` default); inferred from code, not re-simulated (needs the verifier's DisplacementField)",
        "rows": rows,
        "boundary_cells": "cells 6 and 7 sit at 23 and 27 um, i.e. 2 um either side of the 25 um tolerance; the label-versus-estimator-frame discrepancy is up to 2.50 um (8.640) or 1.78 um (9.362), so the two strata overlap in the frame the estimator sees",
    }

    # ---- 5. operating characteristic of the zero-failure stop rule --------------------------
    oc = []
    for p in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20):
        oc.append({"true_per_parent_false_decision_risk": p, "prob_screen_passes_0_of_24": round((1 - p) ** 24, 4), "prob_screen_passes_0_of_59": round((1 - p) ** 59, 4)})
    committed = d["operating_thresholds_and_stop_rules"]["binomial_screen_illustrations"]
    out["stop_rule_operating_characteristic"] = {
        "table": oc,
        "committed_illustrations_recomputed": {
            "zero_of_24_one_sided_95_upper_bound": [committed["zero_of_24_one_sided_95_upper_bound"], round(1 - 0.05 ** (1 / 24), 6)],
            "detect_prob_at_5pct_true_parent_risk": [committed["detect_prob_at_5pct_true_parent_risk"], round(1 - 0.95 ** 24, 6)],
            "n_zero_event_parents_needed_for_5pct_upper_bound": [committed["n_zero_event_parents_needed_for_5pct_upper_bound"], int(math.ceil(math.log(0.05) / math.log(0.95)))],
        },
        "reading": "a method whose true per-parent risk of a false signed decision is 5% still passes the 0/24 screen about 29% of the time; one at 2% passes about 62% of the time. A pass bounds the risk only below 11.7%.",
    }

    # ---- 6. what development evidence exists for each screen cell ---------------------------
    with (PACK / "round10_10_proposal_crossed_rows.csv").open("r", newline="", encoding="utf-8") as f:
        dev = [r for r in csv.DictReader(f) if r["method"] == "exp1010_m3_physical_anchor_shadow" and r["block"] != "F1010_flat_proposal_crossed"]
    by_mat = defaultdict(list)
    for r in dev:
        by_mat[r["material"]].append(r)

    def _summ(mat: str) -> dict[str, Any]:
        sub = by_mat.get(mat, [])
        errs = sorted(float(r["true_median_error_um"]) for r in sub if r["true_median_error_um"] != "")
        return {"n_directed_rows": len(sub), "n_parents": len({r["parent_source_id"] for r in sub}),
                "realized_truth": dict(Counter(r["realized_truth_type"] for r in sub)),
                "verdicts": dict(Counter(r["verdict"] for r in sub)),
                "realized_error_um_min_max": [errs[0], errs[-1]] if errs else None}

    rehearsal = {
        "cell_0_CORE_CORRECT_separated_jump15": {"closest_dev_material": "blockC_separated_CORRECT (jump 18, not 15)", **_summ("blockC_separated_CORRECT"), "exact_cell_rehearsed_on_dev": False},
        "cell_1_UNRELATED_separated": {"closest_dev_material": "blockC_separated_UNREL", **_summ("blockC_separated_UNREL"), "exact_cell_rehearsed_on_dev": True},
        "cell_2_CORE_CORRECT_tilted_jump18": {"closest_dev_material": "blockC_tilted_spb108_CORRECT", **_summ("blockC_tilted_spb108_CORRECT"), "exact_cell_rehearsed_on_dev": True},
        "cell_3_CORE_WRONG_tilted_jump34": {"closest_dev_material": None, "n_directed_rows": 0, "exact_cell_rehearsed_on_dev": False},
        "cell_4_PINCH_CORRECT_jump15_fold14": {"closest_dev_material": "gentle_pinch7p0_CORRECT (jump 18, fold 7, not 15 / 14)", **_summ("gentle_pinch7p0_CORRECT"), "exact_cell_rehearsed_on_dev": False},
        "cell_5_PINCH_WRONG_jump34_fold14": {"closest_dev_material": "blockC_pinch14_WRONG", **_summ("blockC_pinch14_WRONG"), "exact_cell_rehearsed_on_dev": True},
        "cell_6_NEAR_BOUNDARY_23": {"closest_dev_material": None, "n_directed_rows": 0, "exact_cell_rehearsed_on_dev": False},
        "cell_7_NEAR_BOUNDARY_27": {"closest_dev_material": None, "n_directed_rows": 0, "exact_cell_rehearsed_on_dev": False},
    }
    core_correct = by_mat.get("blockC_separated_CORRECT", []) + by_mat.get("blockC_tilted_spb108_CORRECT", [])
    n_cc = len(core_correct)
    n_cc_real_correct = sum(1 for r in core_correct if r["realized_truth_type"] == "CORRECT")
    n_cc_support = sum(1 for r in core_correct if r["verdict"] == "SUPPORT")
    floors = d["operating_thresholds_and_stop_rules"]
    out["development_rehearsal_of_screen_cells"] = {
        "cells": rehearsal,
        "cells_never_run_on_development_parents": [k for k, v in rehearsal.items() if not v["exact_cell_rehearsed_on_dev"]],
        "core_CORRECT_retention_on_dev": {
            "directed_rows_on_core_CORRECT_geometries": n_cc,
            "realized_CORRECT": n_cc_real_correct,
            "SUPPORT": n_cc_support,
            "retention_over_planned_rows": round(n_cc_support / n_cc, 4) if n_cc else None,
            "retention_over_realized_CORRECT_rows": round(n_cc_support / n_cc_real_correct, 4) if n_cc_real_correct else None,
            "screen_floor": floors["min_useful_core_retention_correct_support"],
        },
        "core_WRONG_retention_on_dev": {"directed_rows": 0, "note": "no development row exists for the screen's only actionable WRONG cell (tilted, jump 34)", "screen_floor": floors["min_useful_core_retention_wrong_contradict"]},
        "all_curved_signed_decisions_on_dev": sum(1 for r in dev if r["verdict"] != "ABSTAIN"),
        "all_curved_rows_on_dev": len(dev),
    }

    # ---- 7. strata the screen does not contain ---------------------------------------------
    geoms = sorted({c["geometry"] for p in sched for c in p["cells"]})
    classes = sorted({c["intended_class"] for p in sched for c in p["cells"]})
    out["coverage_gaps"] = {
        "geometries_in_screen": geoms,
        "intended_classes_in_screen": classes,
        "static_common_field_cell_present": any("common" in c["geometry"] or "common" in c["stratum"].lower() for p in sched for c in p["cells"]),
        "proposal_crossed_cell_present": False,
        "committed_prerequisite_text": floors["fixed_dev_regression_prerequisite"],
        "reading": "the screen contains no static-common cell and no proposal-crossed cell, so a pass says nothing about the failure class that sank 10.8 and 10.9; the design defers this to a development prerequisite, which was satisfied on the same 8 worlds the anchor thresholds were chosen on",
        "denominator_rule_text": floors["denominator_rule"],
        "denominator_ambiguity": "the rule does not say whether a planned-CORRECT cell that REALIZES as WRONG stays in the CORRECT-retention denominator; on development 2 of 8 separated CORRECT rows realized as WRONG",
    }
    sha = G.write_json(G.HERE / "gaal_design_audit.json", out)
    print(json.dumps({k: out[k] for k in ("counts", "family_aliasing", "other_aliasing", "within_parent_structure")}, indent=1)[:5000])
    print(json.dumps(out["stop_rule_operating_characteristic"], indent=1))
    print(json.dumps(out["development_rehearsal_of_screen_cells"], indent=1))
    print("offset rows:")
    for r in rows:
        print("  cell", r["cell"], r["stratum"], "jump", r["jump_um"], "pitch", r["pitch_um"], "AtoB", r["A_to_B_destination_chart_B"]["per_axis_centre_offset_um"], "BtoA", r["B_to_A_destination_chart_A"]["per_axis_centre_offset_um"])
    print("sha256", sha)


if __name__ == "__main__":
    main()
