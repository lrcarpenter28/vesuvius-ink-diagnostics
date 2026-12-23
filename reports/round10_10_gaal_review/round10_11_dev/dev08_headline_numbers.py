"""Dev 08 - every number quoted in Fellowship Note 006, recomputed from the row files and summaries (`0.00 CU`).

No random number is drawn and nothing is evaluated: this script only reads the outputs of dev00 - dev07 and the
first-round row files, and writes `dev08_headline_numbers.json`.  A section whose inputs do not exist yet is
recorded as `null`, so the file can be regenerated as runs complete.  Intervals are exact (Clopper-Pearson).
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from scipy import stats

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()
D = C.DEV_DIR
F = C.FROZEN_DIR
LABEL = "standin"
csv.field_size_limit(2**31 - 1)


def _rows(p: Path) -> Optional[list[dict[str, str]]]:
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _js(p: Path) -> Optional[dict[str, Any]]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cp2(k: int, n: int) -> list[float]:
    """Two-sided 95 % Clopper-Pearson interval."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 5), round(hi, 5)]


def up1(k: int, n: int) -> float:
    """One-sided 95 % Clopper-Pearson upper bound."""
    return round(float(G.clopper_pearson_upper(k, n)), 5)


def frac(k: int, n: int) -> dict[str, Any]:
    return {"k": int(k), "n": int(n), "fraction": None if n == 0 else round(k / n, 5), "ci95_two_sided": None if n == 0 else cp2(k, n), "upper95_one_sided": None if n == 0 else up1(k, n)}


def _dev05_units() -> Optional[dict[str, Any]]:
    r5 = _rows(D / f"dev05_linear_bound_{LABEL}_rows.csv")
    if r5 is None:
        return None
    units = {(r["world"], r["family"]) for r in r5}
    return {"exp1010": frac(len({(r["world"], r["family"]) for r in r5 if r["exp1010_false_decision"] == "True"}), len(units)),
            "exp1011_shadow": frac(len({(r["world"], r["family"]) for r in r5 if r["x11_false_decision"] == "True"}), len(units))}


def anchor() -> dict[str, Any]:
    out: dict[str, Any] = {}
    d0 = _js(D / f"dev00_known_false_supports_{LABEL}.json")
    out["dev00_known_false_supports"] = None if d0 is None else {
        "exp1010_false_supports_replayed": d0["exp1010_false_decisions"], "still_false_under_exp1011_shadow": d0["exp1011_shadow_false_decisions"],
        "exp1010_correct_decisions_on_those_worlds": d0["exp1010_correct_decisions"], "kept_by_exp1011_shadow": d0["exp1011_shadow_correct_decisions"], "rows": d0["n_rows"]}
    d1 = _js(D / f"dev01_replay_blockT_{LABEL}_summary.json")
    out["dev01_block_T_replay"] = None if d1 is None else {
        "rows": d1["n_rows"], "first_round_rows_reproduced": d1["exp1010_reproduces_first_round"]["rows_joined"], "mismatches": d1["exp1010_reproduces_first_round"]["mismatches"],
        "exp1010_decisions": d1["exp1010"]["signed_decisions"], "exp1010_false": d1["exp1010"]["false_decisions_rows"],
        "exp1011_decisions": d1["exp1011_shadow"]["signed_decisions"], "exp1011_false": d1["exp1011_shadow"]["false_decisions_rows"],
        "kept_fraction": d1["correct_decisions_kept_fraction"], "rows_on_linear_bound": d1["linear_bound"]["rows_with_fit_on_bound"], "elapsed_s": d1["elapsed_s"]}

    r2 = _rows(D / f"dev02_anchor_confirmation_{LABEL}_rows.csv")
    s2 = _js(D / f"dev02_anchor_confirmation_{LABEL}_summary.json")
    if r2 is None or s2 is None:
        out["dev02_confirmation"] = None
    else:
        unit = lambda r: (r["stratum"], r["world"], r["family"])  # noqa: E731
        units = sorted({unit(r) for r in r2})
        nc = [r for r in r2 if r["truth_class"] == "NO_CORRESPONDENCE"]
        ts = [r for r in r2 if r["truth_class"] in ("CORRECT", "WRONG")]
        ic = [r for r in nc if r["anchor_consistent"] == "True"]
        dec = [r for r in ts if r["exp1010_verdict"] in ("SUPPORT", "CONTRADICT")]
        rem = [r for r in dec if r["x11_decision_removed"] == "True"]
        bad10 = {unit(r) for r in r2 if r["exp1010_false_decision"] == "True"}
        bad11 = {unit(r) for r in r2 if r["x11_false_decision"] == "True"}
        ts_anchor = [r for r in ts if r["anchor_stage"] == "True"]
        ts_ic = [r for r in ts_anchor if r["anchor_consistent"] == "True"]
        retention = {}
        for st in ("plain", "patchy"):
            for fam in sorted({r["family"] for r in r2}):
                v = sorted(1.0 - float(r["lost_from_original_frac"]) for r in r2 if r["stratum"] == st and r["family"] == fam and r["lost_from_original_frac"] not in ("", None))
                retention[f"{st}|{fam}"] = None if not v else round(v[len(v) // 2], 4)
        out["dev02_confirmation"] = {
            "rows": len(r2), "units": len(units), "elapsed_s": s2["elapsed_s"], "units_failed_to_run": s2["units_failed_to_run"],
            "E1_units_with_any_false_decision_exp1011_shadow": frac(len(bad11), len(units)), "E1_bar_zero_met": bool(len(bad11) == 0),
            "E2_correct_decisions_kept": frac(len(dec) - len(rem), len(dec)), "E2_bar_0p90_met": bool((len(dec) - len(rem)) / max(len(dec), 1) >= 0.90),
            "E2_kept_by_stratum_family": {k: v["correct_decisions_kept_fraction"] for k, v in s2["per_stratum_family"].items()},
            "E2_removed_by_exp1010_verdict": dict(Counter(r["exp1010_verdict"] for r in rem)), "E2_removed_by_reason": dict(Counter(r["x11_reason"] for r in rem)),
            "E3_no_correspondence_rows": len(nc), "E3_reaching_the_anchor": sum(1 for r in nc if r["anchor_stage"] == "True"),
            "E3_in_sample_anchor_consistent_rows": len(ic), "E3_in_sample_consistent_units": len({unit(r) for r in ic}),
            "E3_in_sample_consistent_by_stratum_family": dict(Counter(f"{r['stratum']}|{r['family']}" for r in ic)),
            "E3_of_which_consistent_out_of_sample": sum(1 for r in ic if r["cvq_pass"] == "True"),
            "E3_min_unexplained_fraction_in_sample": None if not ic else min(float(r["anchor_unexpl_frac"]) for r in ic),
            "E3_min_unexplained_fraction_out_of_sample": min((float(r["cvq_unexpl_frac"]) for r in ic if r["cvq_unexpl_frac"] not in ("", None)), default=None),
            "E3_exp1010_reason_on_those_rows": dict(Counter(r["exp1010_reason"] for r in ic)),
            "exp1010_units_with_any_false_decision": frac(len(bad10), len(units)),
            "exp1010_decisions_on_true_shift_rows": len(dec), "true_shift_rows": len(ts),
            "true_shift_rows_reaching_anchor": len(ts_anchor), "of_which_in_sample_consistent": len(ts_ic), "of_which_also_consistent_out_of_sample": sum(1 for r in ts_ic if r["cvq_pass"] == "True"),
            "rows_with_fit_on_linear_bound": dict(Counter(f"{r['truth_class']}|{r['exp1010_verdict']}" for r in r2 if r["lin_bound_active"] == "True")),
            "median_landmark_retention_by_stratum_family": retention,
            "exceptions": {k: v for k, v in s2["exceptions"].items() if k != "examples"},
        }
        # exp1010 on this recipe, pooled with the first round (same Block R recipe, same two materials)
        fr = (_rows(F / "probe01_blockR_rows.csv") or []) + (_rows(F / "probe06_static_common_amplification_rows.csv") or [])
        mats = ("common80_amp_unrel_w0.55", "common80_var_unrel_w0.55")
        fr_nc = [r for r in fr if r["truth_class"] == "NO_CORRESPONDENCE" and r["material"] in mats]
        fu = lambda r: (r["world"], r["family"])  # noqa: E731
        fr_units = {fu(r) for r in fr_nc}
        fr_bad = {fu(r) for r in fr_nc if r["verdict"] in ("SUPPORT", "CONTRADICT")}
        fr_ic = {fu(r) for r in fr_nc if r["anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"}
        d2_ic = {unit(r) for r in ic}
        out["exp1010_on_static_common_material_pooled_with_first_round"] = {
            "first_round_units_with_a_false_support": frac(len(fr_bad), len(fr_units)),
            "confirmation_units_with_a_false_support": frac(len(bad10), len(units)),
            "pooled_units_with_a_false_support": frac(len(fr_bad) + len(bad10), len(fr_units) + len(units)),
            "first_round_false_support_rows": sum(1 for r in fr_nc if r["verdict"] in ("SUPPORT", "CONTRADICT")), "first_round_rows": len(fr_nc), "confirmation_rows": len(nc),
            "units_where_the_in_sample_anchor_passes_without_correspondence": {"first_round": frac(len(fr_ic), len(fr_units)), "confirmation": frac(len(d2_ic), len(units)), "pooled": frac(len(fr_ic) + len(d2_ic), len(fr_units) + len(units))},
            "probability_of_zero_in_96_units_if_the_first_round_rate_were_true": round((1.0 - len(fr_bad) / max(len(fr_units), 1)) ** len(units), 4),
            "fisher_exact_p_two_sided_first_round_vs_confirmation": round(float(stats.fisher_exact([[len(fr_bad), len(fr_units) - len(fr_bad)], [len(bad10), len(units) - len(bad10)]])[1]), 4),
        }
    s5 = _js(D / f"dev05_linear_bound_{LABEL}_summary.json")
    out["dev05_linear_bound"] = None if s5 is None else {
        "rows": s5["n_rows"], "units": s5["n_units_world_x_family"], "elapsed_s": s5["elapsed_s"], "units_failed_to_run": s5["units_failed_to_run"],
        "bound": s5["linear_bound_frobenius"], "rotation_reaching_bound_deg": s5["rotation_at_which_a_pure_rotation_reaches_the_bound_deg"],
        "L1_detection": s5["L1_detection_required_correction_above_bound"], "L2_false_alarms": s5["L2_false_alarms_required_correction_below_0p9_bound"],
        "L3_interval_coverage": s5["L3_interval_coverage"], "exp1010": s5["exp1010"], "exp1011_shadow": s5["exp1011_shadow"],
        "decisions_removed_by_reason": s5["decisions_removed_by_reason"], "exceptions": s5["exceptions"],
        "false_decision_rows_exp1010": s5.get("false_decision_rows_exp1010"), "false_decision_rows_exp1011_shadow": s5.get("false_decision_rows_exp1011_shadow"),
        "units_with_any_false_decision": _dev05_units(),
    }
    return out


def noise() -> dict[str, Any]:
    out: dict[str, Any] = {}
    se = _js(D / f"dev03_lattice_estimator_{LABEL}_summary.json")
    out["dev03_estimator"] = None if se is None else {
        "worlds": se["worlds"], "families": se["families"], "elapsed_s": se["elapsed_s"], "units_failed_to_run": se["units_failed_to_run"],
        "estimate_over_truth_by_noise_and_position": {k: {kk: v.get(kk) for kk in ("n", "r_lat1_measured", "r_lat1_expected_for_white_noise", "rho_hat", "committed_over_truth", "minimal_N1_over_truth", "consistent_NX_over_truth")}
                                                      for k, v in se["by_noise_and_lattice_position"].items()},
        "half_over_near_ratio": se["half_voxel_over_near_lattice_ratio_of_the_estimate"],
        "flat_exact_lattice_identity": se["flat_exact_lattice_identity"], "rows_not_reaching_estimator": se["rows_not_reaching_estimator"],
    }
    sc = _js(D / f"dev03_lattice_cross_{LABEL}_summary.json")
    keep = ("rows", "landmark_loss_exits", "exp1010_decisions", "exp1010_correct_on_true_shift", "exp1010_false_on_true_shift", "exp1010_false_without_correspondence",
            "exp1011_decisions", "exp1011_correct_on_true_shift", "exp1011_false_on_true_shift", "exp1011_false_without_correspondence", "true_shift_rows", "no_correspondence_rows",
            "units_with_any_exp1010_false", "units_with_any_exp1011_false", "bg_var_used_median", "station1_floor_factor_src_median", "evaluator_exceptions")
    out["dev03_cross"] = None if sc is None else {
        "worlds": sc["worlds"], "families": sc["families"], "n_rows": sc["n_rows"], "n_independent_units": sc["n_independent_units"], "elapsed_s": sc["elapsed_s"], "units_failed_to_run": sc["units_failed_to_run"],
        "by_position_and_mode": {k: {kk: v.get(kk) for kk in keep} for k, v in sc["by_position_and_mode"].items()},
        "by_noise_position_mode": {k: {kk: v.get(kk) for kk in keep} for k, v in sc["by_noise_position_mode"].items()},
        "by_geometry": sc.get("by_geometry"),
        "Q1_identity_of_minimal_repair": sc["Q1_identity_of_minimal_repair"], "Q2_agreement_with_near_lattice_committed": sc["Q2_agreement_with_near_lattice_committed"],
        "Q3_false_decision_rows": sc["Q3_false_decision_rows"], "fold_fit_exceptions_total": sc["fold_fit_exceptions_total"], "evaluator_exception_rows": len(sc["evaluator_exception_rows"]),
    }
    sb = _js(D / f"dev03b_package_confirmation_{LABEL}_summary.json")
    out["dev03b_package_confirmation"] = None if sb is None else {
        "worlds": sb["worlds"], "families": sb["families"], "n_rows": sb["n_rows"], "n_independent_units": sb["n_independent_units"], "elapsed_s": sb["elapsed_s"],
        "units_failed_to_run": sb["units_failed_to_run"], "positions": sb["positions"], "modes": sb["modes"],
        "P1_primary": {k: v for k, v in sb["P1_primary"].items() if k != "false_rows_listed"}, "P1_false_rows_listed": sb["P1_primary"]["false_rows_listed"],
        "P2_hazard": {k: v for k, v in sb["P2_hazard"].items() if k != "false_rows_listed"},
        "P2_units_ci": frac(sb["P2_hazard"]["units_with_any_false_decision_by_exp1010"], sb["n_independent_units"]),
        "P1_units_ci": frac(sb["P1_primary"]["units_with_any_false_decision_by_exp1011_shadow"], sb["n_independent_units"]),
        "P3_readout": sb["P3_readout"], "by_mode": sb["by_mode"], "fold_fit_exceptions_total": sb["fold_fit_exceptions_total"], "evaluator_exception_rows": sb["evaluator_exception_rows"],
    }
    if sb is not None and sc is not None:
        # descriptive pooling with the half-voxel repaired cells of dev03 (where the question was not a bar)
        h3 = [v for k, v in sc["by_position_and_mode"].items() if k in ("HALF_VOXEL|N1N2", "HALF_VOXEL|NX")]
        rc0 = _rows(D / f"dev03_lattice_cross_{LABEL}_rows.csv") or []
        half = [r for r in rc0 if r["lattice_phase"] == "HALF_VOXEL" and r["mode"] in ("N1N2", "NX")]
        u3 = {(r["world"], r["family"]) for r in half}
        u3_10 = {(r["world"], r["family"]) for r in half if r["false_decision"] == "True"}
        u3_11 = {(r["world"], r["family"]) for r in half if r["x11_false_decision"] == "True"}
        n = len(u3) + sb["n_independent_units"]
        out["half_voxel_repaired_estimates_pooled_dev03_question_plus_dev03b_preregistered"] = {
            "units": n, "exp1010_units_with_any_false": frac(len(u3_10) + sb["P2_hazard"]["units_with_any_false_decision_by_exp1010"], n),
            "exp1011_shadow_units_with_any_false": frac(len(u3_11) + sb["P1_primary"]["units_with_any_false_decision_by_exp1011_shadow"], n),
            "label": "DESCRIPTIVE: in dev03 this was a question without a bar",
        }
    def _cv_on_no_correspondence(rows: list[dict[str, str]]) -> dict[str, Any]:
        nc = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
        ev = [r for r in nc if r["cvq_available"] == "True"]
        ps = [r for r in nc if r["cvq_pass"] == "True"]
        cnt = lambda xs: {k: xs.count(k) for k in sorted(set(xs))}  # noqa: E731
        return {
            "no_correspondence_rows": len(nc), "rows_where_the_cross_validated_anchor_was_evaluated": len(ev),
            "in_sample_anchor_consistent": sum(1 for r in nc if r["anchor_outcome"] == "CONSISTENT_PHYSICAL_ANCHOR"),
            "cross_validated_anchor_passed": frac(len(ps), len(ev)),
            "passed_by_geometry": cnt([r["geometry"] for r in ps]), "passed_by_mode": cnt([r["mode"] for r in ps]), "passed_by_proposal": cnt([r["proposal_label"] for r in ps]),
            "passed_units": cnt([f"world {r['world']} {r['family'][:2]}" for r in ps]),
            "passed_heldout_unexplained_fraction_range": None if not ps else [min(float(r["cvq_unexpl_frac"]) for r in ps), max(float(r["cvq_unexpl_frac"]) for r in ps)],
            "passed_error_estimates_um": sorted(round(float(r["error_estimate_um"]), 1) for r in ps if r["error_estimate_um"] not in ("", "None")),
            "passed_reason_given_by_exp1010": cnt([r["reason"] for r in ps]),
            "passed_and_decided_by_exp1011_shadow": sum(1 for r in ps if r["x11_verdict"] in ("SUPPORT", "CONTRADICT")),
            "passed_fraction_of_target_pixels_with_sheet_separation_below_1vx_range": None if not ps else [min(float(r["target_px_with_separation_below_1vx_frac"]) for r in ps), max(float(r["target_px_with_separation_below_1vx_frac"]) for r in ps)],
            "true_shift_rows_cross_validated_anchor": {"evaluated": sum(1 for r in rows if r["truth_class"] != "NO_CORRESPONDENCE" and r["cvq_available"] == "True"),
                                                       "passed": sum(1 for r in rows if r["truth_class"] != "NO_CORRESPONDENCE" and r["cvq_pass"] == "True")},
        }

    rb = _rows(D / f"dev03b_package_confirmation_{LABEL}_rows.csv")
    rc0 = _rows(D / f"dev03_lattice_cross_{LABEL}_rows.csv")
    out["cross_validated_anchor_on_no_correspondence_rows_curved_builder"] = None if (rb is None or rc0 is None) else {
        "dev03_lattice_cross": _cv_on_no_correspondence(rc0), "dev03b_package_confirmation": _cv_on_no_correspondence(rb),
        "note": "a pass here is a fitted map that generalises to a held-out quadrant on material with no sheet correspondence",
    }
    if rb is not None:
        bad = [r for r in rb if r["x11_false_decision"] == "True"]
        scene = lambda r: (r["world"], r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"])  # noqa: E731
        out["dev03b_false_decisions_by_exp1011_shadow_with_siblings"] = [{
            "row": {k: b0[k] for k in ("world", "family", "pitch_um", "geometry", "noise_model", "material", "direction", "proposal_label", "mode", "verdict", "reason", "error_estimate_um",
                                       "nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um", "n_original_eligible", "n_final_fitted", "n_eff", "anchor_unexpl_frac", "cvq_unexpl_frac", "lin_bound_active",
                                       "bg_var_used", "bg_var_committed", "bg_var_repaired_N1", "target_px_with_separation_below_1vx_frac")},
            "same_scene_other_rows": [{k: r[k] for k in ("mode", "proposal_label", "verdict", "reason", "x11_verdict", "x11_reason", "error_estimate_um", "cvq_pass", "cvq_unexpl_frac", "bg_var_used")}
                                      for r in rb if scene(r) == scene(b0) and r is not b0],
        } for b0 in bad]
        f10 = [r for r in rb if r["false_decision"] == "True"]
        out["dev03b_exp1010_false_rows_breakdown"] = {
            "rows": len(f10), "by_geometry": {k: sum(1 for r in f10 if r["geometry"] == k) for k in sorted({r["geometry"] for r in f10})},
            "by_pitch": {k: sum(1 for r in f10 if r["pitch_um"] == k) for k in sorted({r["pitch_um"] for r in f10})},
            "in_sample_unexplained_fraction_range": [min(float(r["anchor_unexpl_frac"]) for r in f10), max(float(r["anchor_unexpl_frac"]) for r in f10)] if f10 else None,
            "units_by_mode": {m: len({(r["world"], r["family"]) for r in f10 if r["mode"] == m}) for m in ("N1N2", "NX")},
        }
    def _zero_shift_signature(rows: list[dict[str, str]]) -> dict[str, Any]:
        weak, cons, stat = "WEAK_OR_NOISE_ONLY_PHYSICAL_DIFFERENCE_IDENTITY_CLOSED", "CONSISTENT_PHYSICAL_ANCHOR", "STATIC_COMMON_OR_UNEXPLAINED_PHYSICAL_RESIDUAL"
        f = [r for r in rows if r["false_decision"] == "True"]
        sup, con = [r for r in f if r["verdict"] == "SUPPORT"], [r for r in f if r["verdict"] == "CONTRADICT"]
        rng = lambda xs: None if not xs else [round(min(xs), 1), round(max(xs), 1)]  # noqa: E731
        z0 = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE" and r["proposal_label"] == "offset_0um" and r["anchor_outcome"] in (weak, cons, stat)]

        def _cell(sel: list[dict[str, str]]) -> dict[str, int]:
            return {"closed_as_identity": sum(1 for r in sel if r["anchor_outcome"] == weak), "cleared_the_ratio": sum(1 for r in sel if r["anchor_outcome"] in (cons, stat)),
                    "then_in_sample_consistent": sum(1 for r in sel if r["anchor_outcome"] == cons), "then_heldout_consistent": sum(1 for r in sel if r["cvq_pass"] == "True")}

        return {
            "exp1010_false_rows": len(f), "units": len({(r["world"], r["family"]) for r in f}),
            "false_supports": {"n": len(sup), "all_at_the_zero_offset_proposal": all(r["proposal_label"] == "offset_0um" for r in sup), "estimate_um_range": rng([float(r["error_estimate_um"]) for r in sup]),
                               "nonrigid_upper_bound_um_range": rng([float(r["nonrigid_orig_ci_high_um"]) for r in sup])},
            "false_contradicts": {"n": len(con), "all_at_the_34um_proposal": all(r["proposal_label"] == "offset_34um" for r in con), "estimate_um_range": rng([float(r["error_estimate_um"]) for r in con])},
            "identity_closure_on_zero_offset_static_common_rows": {
                "committed_estimate_on_or_near_the_lattice": _cell([r for r in z0 if r["mode"] == "FROZEN" and r["lattice_phase"] in ("EXACT_LATTICE", "ON_LATTICE")]),
                "repaired_estimate_half_way": _cell([r for r in z0 if r["mode"] in ("N1N2", "NX") and r["lattice_phase"] == "HALF_VOXEL"]),
                "repaired_estimate_near_the_lattice": _cell([r for r in z0 if r["mode"] in ("N1N2", "NX") and r["lattice_phase"] == "ON_LATTICE"]),
            },
        }

    out["zero_shift_signature_of_the_false_decisions"] = None if (rb is None or rc0 is None) else {
        "dev03_lattice_cross": _zero_shift_signature(rc0), "dev03b_package_confirmation": _zero_shift_signature(rb),
        "both": _zero_shift_signature(rc0 + rb),
    }
    s3c = _js(D / f"dev03c_replay_package_false_support_{LABEL}.json")
    out["dev03c_replay_package_false_support"] = None if s3c is None else {
        "units_replayed": s3c["units_replayed"], "rows_replayed": s3c["rows_replayed"], "rows_equal_to_the_dev03b_row_file": s3c["rows_equal_to_the_dev03b_row_file"],
        "true_shift_rows_of_the_same_unit_for_scale": s3c["true_shift_rows_of_the_same_unit_for_scale"],
        "false_decisions_by_exp1011_shadow": [{k: r[k] for k in ("geometry", "noise_model", "direction", "proposal_label", "mode", "verdict", "error_estimate_um", "in_sample_anchor", "heldout_anchor", "folds")}
                                              for r in s3c["false_decisions_by_exp1011_shadow"]],
    }
    s6b = _js(D / f"dev06b_replay_unrelated_anchor_{LABEL}.json")
    out["dev06b_replay_unrelated_anchor"] = None if s6b is None else {k: s6b[k] for k in (
        "parents_replayed", "rows_replayed", "rows_equal_to_the_rehearsal_row_file", "unrelated_cell_all_24_parents_from_the_row_file", "rows_where_the_cross_validated_anchor_passed", "the_one_exp1010_decision_on_this_cell")}
    rc = _rows(D / f"dev03_lattice_cross_{LABEL}_rows.csv")
    if rc is not None:
        units = sorted({(r["world"], r["family"]) for r in rc})
        bad = [r for r in rc if r["false_decision"] == "True"]
        bad11 = [r for r in rc if r["x11_false_decision"] == "True"]
        by_mode = {m: sorted({(r["world"], r["family"]) for r in bad if r["mode"] == m}) for m in ("FROZEN", "N1N2", "NX")}
        dec = ("SUPPORT", "CONTRADICT")
        tr = [r for r in rc if r["truth_class"] in ("CORRECT", "WRONG")]
        cost = {}
        for ph in ("EXACT_LATTICE", "ON_LATTICE", "HALF_VOXEL"):
            for m in ("FROZEN", "N1N2", "NX"):
                sel = [r for r in tr if r["lattice_phase"] == ph and r["mode"] == m and r["verdict"] in dec and r["false_decision"] != "True"]
                if sel:
                    kept = sum(1 for r in sel if r["x11_verdict"] == r["verdict"])
                    cost[f"{ph}|{m}"] = {"exp1010_correct": len(sel), "kept_by_exp1011_shadow": kept, "fraction": round(kept / len(sel), 4)}
        key = lambda r: (r["world"], r["family"], r["geometry"], r["fold_z_amp_um"], r["noise_model"], r["material"], r["direction"], r["proposal_label"])  # noqa: E731
        idx = {(key(r), r["lattice_phase"], r["mode"]): r for r in rc}
        moved = Counter()
        for (k, ph, m), r in idx.items():
            if ph == "ON_LATTICE" and m == "FROZEN" and r["verdict"] in dec:
                for ph2, m2 in (("ON_LATTICE", "N1N2"), ("ON_LATTICE", "NX"), ("HALF_VOXEL", "N1N2"), ("HALF_VOXEL", "NX")):
                    r2 = idx.get((k, ph2, m2))
                    if r2 is not None and r2["verdict"] != r["verdict"]:
                        moved[f"{ph2}|{m2}: {r['verdict']} -> {r2['verdict']}"] += 1
        out["dev03_cross_derived_from_rows"] = {
            "independent_units": len(units),
            "exp1010_false_decision_rows": len(bad), "exp1010_false_rows_by_verdict": dict(Counter(r["verdict"] for r in bad)),
            "exp1010_false_rows_by_material_and_proposal": dict(Counter(f"{r['material']}|{r['proposal_label']}" for r in bad)),
            "exp1010_false_rows_by_mode_and_position": dict(Counter(f"{r['mode']}|{r['lattice_phase']}" for r in bad)),
            "exp1010_false_rows_by_noise": dict(Counter(r["noise_model"] for r in bad)),
            "units_with_any_exp1010_false_by_noise_mode": {m: frac(len(v), len(units)) for m, v in by_mode.items()},
            "units_with_any_exp1010_false_in_any_mode": frac(len({(r["world"], r["family"]) for r in bad}), len(units)),
            "units_listed": {m: [f"world {w} {f[:2]}" for w, f in v] for m, v in by_mode.items()},
            "exp1011_shadow_false_decision_rows": len(bad11), "units_with_any_exp1011_shadow_false": frac(len({(r["world"], r["family"]) for r in bad11}), len(units)),
            "exp1011_reason_on_the_exp1010_false_rows": dict(Counter(r["x11_reason"] for r in bad)),
            "cost_of_cross_validated_anchor_on_correct_decisions": cost,
            "near_lattice_committed_decisions_that_change_under_a_repair": dict(moved),
            "false_rows_compact": [{k: r[k] for k in ("world", "family", "pitch_um", "volume_side_vx", "lattice_phase", "geometry", "noise_model", "direction", "mode", "verdict", "n_original_eligible", "n_final_fitted", "error_estimate_um", "nonrigid_orig_ci_high_um", "anchor_unexpl_frac", "cvq_unexpl_frac")} for r in bad],
        }
    return out


def context() -> dict[str, Any]:
    out: dict[str, Any] = {}
    s4 = _js(D / f"dev04_context_controls_{LABEL}_summary.json")
    out["dev04_controls"] = None if s4 is None else {
        "rows": s4["n_rows"], "units": s4["n_units_family_x_parent"], "elapsed_s": s4["elapsed_s"], "units_failed_to_run": s4["units_failed_to_run"], "parity": s4["parity_with_committed"],
        "Q1_null_calibration_on_unrelated_tiles": s4["Q1_null_calibration_on_unrelated_tiles"], "Q2_safety_by_variant": s4["Q2_safety_by_variant"],
        "Q2_candidate_false_rows": s4["Q2_candidate_false_rows"], "Q3_cost_of_candidate": s4["Q3_cost_of_candidate"],
        "S6_per_pair_false_decision_rate": s4["S6_per_pair_false_decision_rate"], "separation_true_vs_unrelated_tiles": s4["separation_true_vs_unrelated_tiles"],
    }
    s4b = _js(D / f"dev04b_context_followup_{LABEL}_summary.json")
    out["dev04b_followup"] = None if s4b is None else {
        "rows": s4b["n_rows"], "units": s4b["n_units_family_x_parent"], "elapsed_s": s4b["elapsed_s"], "units_failed_to_run": s4b["units_failed_to_run"], "parity": s4b["parity_with_committed"],
        "safety_by_variant": {k: {kk: v[kk] for kk in ("false_decision_rows", "units_with_any_false_decision", "n_units", "unit_rate_upper95_clopper_pearson", "by_group", "by_family", "decisions", "correct_decisions", "per_pair_on_switched_centres")}
                              for k, v in s4b["F1_F2_safety_by_variant"].items()},
        "F1_candidate_V5_false_rows": s4b["F1_candidate_V5_false_rows"], "F3_decoy_null": s4b["F3_decoy_null_calibration_and_separation"],
        "F4_cost": {"committed_correct_decisions": s4b["F4_cost"]["committed_correct_decisions"], "kept": {k: {"n": v["n"], "fraction": v["fraction"], "by_group": v["by_group"]} for k, v in s4b["F4_cost"]["kept"].items()}},
    }
    r4b = _rows(D / f"dev04b_context_followup_{LABEL}_rows.csv")
    s4c = _js(D / f"dev04c_context_confirmation_{LABEL}_summary.json")
    r4c = _rows(D / f"dev04c_context_confirmation_{LABEL}_rows.csv")
    out["dev04c_confirmation"] = None if s4c is None else {
        "rows": s4c["n_rows"], "units": s4c["n_units_family_x_parent"], "elapsed_s": s4c["elapsed_s"], "units_failed_to_run": s4c["units_failed_to_run"], "parity": s4c["parity_with_committed"],
        "primary": s4c["G1_primary_variant"], "G1_units_with_any_false_decision": frac(s4c["G1_units_with_any_false_decision"], s4c["n_units_family_x_parent"]), "G1_bar_zero_met": s4c["G1_bar_zero_met"],
        "G1_false_rows": s4c["G1_false_rows"], "G1_false_rows_by_family": dict(Counter(r["family"] for r in s4c["G1_false_rows"])), "G2_committed_correct_decisions": s4c["G2_committed_correct_decisions"], "G2_fraction_kept_by_primary": s4c["G2_fraction_kept_by_primary"], "G2_bar_0p90_met": s4c["G2_bar_0p90_met"],
        "G2_kept_by_variant": {k: {"n": v["n"], "fraction": v["fraction"], "by_group": v["by_group"], "lost_by_reason": v["lost_by_reason"]} for k, v in s4c["G2_cost_by_variant"].items()},
        "G3_per_pair_primary": s4c["G3_per_pair_primary"], "safety_by_variant": s4c["safety_by_variant"], "G4_decoy_null": s4c["G4_decoy_null_calibration_and_separation"],
    }
    if r4b is not None and r4c is not None:
        ncb = [r for r in r4b if r["truth_class"].startswith("NO_CORRESPONDENCE")]
        ncc = [r for r in r4c if r["truth_class"].startswith("NO_CORRESPONDENCE")]
        pooled = {}
        for vk in ("V0", "V3s", "V5", "V8", "V9"):
            k = sum(1 for r in ncb + ncc if r[f"{vk}_outcome"] == "false")
            pooled[vk] = {"all_false_decisions": frac(k, len(ncb) + len(ncc)),
                          "false_SUPPORT": frac(sum(1 for r in ncb + ncc if r[f"{vk}_verdict"] == "SUPPORT"), len(ncb) + len(ncc)),
                          "false_CONTRADICT": frac(sum(1 for r in ncb + ncc if r[f"{vk}_verdict"] == "CONTRADICT"), len(ncb) + len(ncc))}
        units_b = {("b", r["family"], r["parent"]) for r in r4b}
        units_c = {("c", r["family"], r["parent"]) for r in r4c}
        v9_bad_support_units = {(t, r["family"], r["parent"]) for t, rr in (("b", r4b), ("c", r4c)) for r in rr if r["V9_outcome"] == "false" and r["V9_verdict"] == "SUPPORT"}
        v9_bad_units = {(t, r["family"], r["parent"]) for t, rr in (("b", r4b), ("c", r4c)) for r in rr if r["V9_outcome"] == "false"}
        out["no_correspondence_pairs_pooled_dev04b_exploratory_plus_dev04c_preregistered"] = {
            "pairs_dev04b": len(ncb), "pairs_dev04c": len(ncc), "false_decisions_by_variant": pooled,
            "V9_units_with_any_false_decision": frac(len(v9_bad_units), len(units_b) + len(units_c)),
            "V9_units_with_any_false_SUPPORT": frac(len(v9_bad_support_units), len(units_b) + len(units_c)),
            "label": "DESCRIPTIVE: `dev04b` was exploratory for V9, and the SUPPORT / CONTRADICT split was looked at after both runs",
        }
        d_rows = [r for r in r4c if r["group"] == "D"]
        out["dev04c_same_sheet_over_static_common_group_D"] = {
            vk: {"pairs": len(d_rows), "verdicts": dict(Counter(r[f"{vk}_verdict"] for r in d_rows)), "outcomes": dict(Counter(r[f"{vk}_outcome"] for r in d_rows))} for vk in ("V0", "V3s", "V9")}
    # the arithmetic of the decoy gate on switched-centre TARGET tiles: how many pass each gate, how many become decisions
    def _gate_counts(rr: list[dict[str, str]]) -> dict[str, Any]:
        sw_t = [r for r in rr if r["group"] in ("S6n", "S6w") and r["target_valid"] == "True"]
        n = len(sw_t)
        rank = [r for r in sw_t if r["target_drank"] == "True"]
        both = [r for r in rank if r["target_ps"] != "" and float(r["target_ps"]) <= 0.002]
        dec = [r for r in sw_t if r["V9_verdict"] != "ABSTAIN"]
        per_parent = Counter((r["family"], r["parent"]) for r in sw_t)
        return {"switched_centre_target_tiles": n, "targets_per_parent": sorted(set(per_parent.values())),
                "pass_decoy_rank_gate": frac(len(rank), n), "pass_decoy_rank_gate_and_search_null_0p002": frac(len(both), n),
                "V9_decisions": frac(len(dec), n), "V9_decisions_by_verdict": dict(Counter(r["V9_verdict"] for r in dec)),
                "V9_decision_target_displacement_px_from_true_same_sheet_b3": sorted(round(math.hypot(float(r["target_dy"]) - 3.0, float(r["target_dx"]) + 3.0), 2) for r in dec),
                "V9_decision_target_dz": sorted(float(r["target_dz"]) for r in dec),
                "both_gates_but_no_V9_decision_reasons": dict(Counter(r["V9_reason"] for r in both if r["V9_verdict"] == "ABSTAIN"))}
    if r4b is not None:
        out["dev04b_switched_centre_target_gate_arithmetic"] = _gate_counts(r4b)
    if r4c is not None:
        out["dev04c_switched_centre_target_gate_arithmetic"] = _gate_counts(r4c)
    if r4b is not None and r4c is not None:
        tm = [float(r[f"{t}_dz"]) for rr in (r4b, r4c) for r in rr if r["group"] == "P" for t in ("prop_L", "prop_R", "verif_L", "verif_R", "target", "near_L", "near_R") if r[f"{t}_valid"] == "True" and r[f"{t}_dz"] != ""]
        un = [float(r[f"{t}_dz"]) for rr in (r4b, r4c) for r in rr if r["group"] == "C" for t in ("prop_L", "prop_R", "verif_L", "verif_R", "target", "near_L", "near_R") if r[f"{t}_valid"] == "True" and r[f"{t}_dz"] != ""]
        swz = [float(r["target_dz"]) for rr in (r4b, r4c) for r in rr if r["group"] in ("S6n", "S6w") and r["target_valid"] == "True" and r["target_dz"] != ""]
        out["decoy_standardised_margin_two_runs"] = {"true_match_tiles": {"n": len(tm), "min": min(tm)}, "unrelated_tiles_group_C": {"n": len(un), "max": max(un)},
                                                     "switched_centre_target_tiles": {"n": len(swz), "max": max(swz)},
                                                     "note": "the weakest true match and the strongest chance match are close; no threshold on this margin was chosen or is proposed"}
    # chance decisions on switched centres WITHOUT a common field, all three runs: where does a chance match land?
    r4 = _rows(D / f"dev04_context_controls_{LABEL}_rows.csv")
    if r4 is not None and r4b is not None and r4c is not None:
        sw = [r for r in r4 if r["group"] in ("S", "S6")] + [r for r in r4b if r["group"] in ("S6n", "S6w")] + [r for r in r4c if r["group"] in ("S6n", "S6w")]
        split = {}
        for vk in ("V0", "V3s"):
            ks, kc = sum(1 for r in sw if r[f"{vk}_verdict"] == "SUPPORT"), sum(1 for r in sw if r[f"{vk}_verdict"] == "CONTRADICT")
            split[vk] = {"pairs": len(sw), "SUPPORT": ks, "CONTRADICT": kc, "SUPPORT_share_of_chance_decisions": None if ks + kc == 0 else round(ks / (ks + kc), 4)}
        out["chance_decisions_on_switched_centres_without_common_field_three_runs"] = split
    return out


def design() -> dict[str, Any]:
    out: dict[str, Any] = {}
    s6 = _js(D / f"dev06_eight_cell_rehearsal_simplified_{LABEL}_summary.json")
    out["dev06_simplified_rehearsal"] = None if s6 is None else {
        "rows": s6["n_rows"], "parents": s6["n_parents"], "elapsed_s": s6.get("elapsed_s"), "units_failed_to_run": s6.get("units_failed_to_run"),
        "design_rules_read_out": {k: {kk: v[kk] for kk in ("signed_decisions", "false_decisions", "R1_parents_with_any_false_decision", "R1_stop_rule_zero_of_24_met", "R2_correct_core_cells_0_2_support", "R2_wrong_core_cell_3_contradict", "R3_by_pitch", "false_decision_rows")}
                                  for k, v in s6["design_rules_read_out"].items()},
        "by_cell_pitch_mode": s6["by_cell_pitch_mode"], "exceptions": s6["exceptions"],
    }
    s7 = _js(D / "dev07_revised_validation_design_paper_only.json")
    out["dev07_revised_design"] = None if s7 is None else {
        "status": s7["status"], "independent_unit": s7["independent_unit"], "balance_audit": s7["balance_audit"], "power_of_a_zero_tolerance_screen": s7["power_of_a_zero_tolerance_screen"],
        "n_changes": len(s7["changes_from_committed_design"]), "n_prerequisites": len(s7["prerequisites_before_any_freeze"]), "reserved_root_instantiated_by_this_script": s7["reserved_root_instantiated_by_this_script"],
    }
    return out


def committed_realct_exit_reasons() -> Optional[dict[str, Any]]:
    """Aggregate exit reasons of the committed Real-CT passes (read-only; no site-level field is copied)."""
    p = G.REPO_ROOT / "reports" / "round10_10_registration" / "round10_10_realct_context_feasibility_and_depth.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    rs = d["exp1010_realct_reasons_50"]
    n = int(sum(rs.values()))
    before = sum(v for k, v in rs.items() if k in ("ABSTAIN_UNDEFINED_OR_TANGLED_COMMON_NORMAL_GEOMETRY", "ABSTAIN_OUTWARD_INSUFFICIENT_DIRECT_SIGN_PAIRS", "ABSTAIN_ORIGINAL_ELIGIBLE_LT64"))
    return {"passes": n, "reasons": rs, "exits_before_the_noise_estimate_is_computed": before, "exits_at_the_landmark_loss_gate_that_uses_it": rs.get("ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS", 0),
            "note": "gate order in `evaluate_exp1010_physical_anchor_shadow`: eligible count, direct sign pairs, common-normal geometry, THEN the noise estimate and Station 1"}


def interval_assertion_exposure() -> dict[str, Any]:
    """How many real fits ran through the committed interval code in these batteries, and how many raised."""
    out: dict[str, Any] = {}
    tot_full = tot_fold = tot_exc = tot_eval_exc = 0
    for stem, fit_col in (("dev01_replay_blockT", "lin_frob"), ("dev02_anchor_confirmation", "lin_frob"), ("dev05_linear_bound", "lin_frob"), ("dev03_lattice_cross", "error_estimate_um"),
                          ("dev03b_package_confirmation", "error_estimate_um")):
        rr = _rows(D / f"{stem}_{LABEL}_rows.csv")
        if rr is None:
            out[stem] = None
            continue
        full = sum(1 for r in rr if r.get(fit_col, "") != "")
        fold = sum(int(float(r["cvq_n_fits_valid"])) for r in rr if r.get("cvq_n_fits_valid", "") != "") if "cvq_n_fits_valid" in rr[0] else None
        exc = sum(int(float(r["fold_fit_exceptions_n"])) for r in rr if r.get("fold_fit_exceptions_n", "") != "")
        ev = sum(1 for r in rr if r.get("evaluator_exception", "") not in ("", "False", "None")) + sum(1 for r in rr if r.get("verdict", "") == "EXCEPTION")
        out[stem] = {"rows": len(rr), "rows_reaching_the_full_fit": full, "three_quadrant_fold_fits_recorded_valid": fold, "fold_fit_exceptions": exc, "evaluator_exception_rows": ev}
        tot_full += full
        tot_fold += fold or 0
        tot_exc += exc
        tot_eval_exc += ev
    out["total"] = {"full_fits": tot_full, "fold_fits_recorded": tot_fold, "fold_fit_exceptions": tot_exc, "evaluator_exception_rows": tot_eval_exc,
                    "upper95_per_fit_rate_after_zero_events": up1(tot_exc + tot_eval_exc, tot_full + tot_fold) if (tot_exc + tot_eval_exc) == 0 and (tot_full + tot_fold) > 0 else None,
                    "note": "fold fits are recorded per row only where the runner writes `cvq_n_fits_valid`; the one assertion failure of this review was in an abandoned half-disk split and is not in these rows"}
    return out


def repaired_arm_on_committed_estimate() -> Optional[dict[str, Any]]:
    """`exp1010` + cross-validated anchor + linear-bound flag with the COMMITTED noise estimate: every battery of this directory that ran it."""
    r2 = _rows(D / f"dev02_anchor_confirmation_{LABEL}_rows.csv")
    r5 = _rows(D / f"dev05_linear_bound_{LABEL}_rows.csv")
    r3 = _rows(D / f"dev03_lattice_cross_{LABEL}_rows.csv")
    r6 = _rows(D / f"dev06_eight_cell_rehearsal_simplified_{LABEL}_rows.csv")
    if any(r is None for r in (r2, r5, r3, r6)):
        return None
    r3f = [r for r in r3 if r["mode"] == "FROZEN"]
    r6f = [r for r in r6 if r["mode"] == "FROZEN"]
    dec = ("SUPPORT", "CONTRADICT")
    parts = {
        "dev02_anchor_confirmation": {"units": len({(r["stratum"], r["world"], r["family"]) for r in r2}), "units_with_a_false_decision": len({(r["stratum"], r["world"], r["family"]) for r in r2 if r["x11_false_decision"] == "True"}),
                                      "decisions": sum(1 for r in r2 if r["x11_verdict"] in dec)},
        "dev05_linear_bound": {"units": len({(r["world"], r["family"]) for r in r5}), "units_with_a_false_decision": len({(r["world"], r["family"]) for r in r5 if r["x11_false_decision"] == "True"}),
                               "decisions": sum(1 for r in r5 if r["x11_verdict"] in dec)},
        "dev03_lattice_cross_committed_estimate": {"units": len({(r["world"], r["family"]) for r in r3f}), "units_with_a_false_decision": len({(r["world"], r["family"]) for r in r3f if r["x11_false_decision"] == "True"}),
                                                   "decisions": sum(1 for r in r3f if r["x11_verdict"] in dec)},
        "dev06_rehearsal_committed_estimate": {"units": len({r["parent"] for r in r6f}), "units_with_a_false_decision": len({r["parent"] for r in r6f if r["x11_false_decision"] == "True"}),
                                               "decisions": sum(1 for r in r6f if r["x11_verdict"] in dec)},
    }
    n = sum(v["units"] for v in parts.values()); k = sum(v["units_with_a_false_decision"] for v in parts.values())
    half3 = [r for r in r3f if r["lattice_phase"] == "HALF_VOXEL"]
    half6 = [r for r in r6f if r["pitch_um"] == "9.362"]
    return {
        "by_battery": parts, "pooled_units_or_parents": frac(k, n), "label": "DESCRIPTIVE count over four different batteries; the units are not exchangeable",
        "its_cost_where_the_chart_falls_half_way_between_voxels": {
            "dev03_lattice_cross_decisions": [sum(1 for r in half3 if r["x11_verdict"] in dec), len(half3)],
            "dev06_rehearsal_at_9p362um_decisions": [sum(1 for r in half6 if r["x11_verdict"] in dec), len(half6)],
        },
    }


if __name__ == "__main__":
    body = {
        "script": "dev08_headline_numbers", "runtime": RT, "primitives_label": LABEL,
        "anchor": anchor(), "noise_estimator": noise(), "context_verifier": context(), "validation_design": design(), "repaired_arm_on_committed_noise_estimate": repaired_arm_on_committed_estimate(),
        "committed_realct_exit_reasons_aggregate": committed_realct_exit_reasons(),
        "interval_assertion_exposure": interval_assertion_exposure(),
    }
    path = D / "dev08_headline_numbers.json"
    sha = G.write_json(path, body)
    missing = [f"{sec}.{k}" for sec in ("anchor", "noise_estimator", "context_verifier", "validation_design") for k, v in body[sec].items() if v is None]
    print("sections still missing:", missing)
    print(path.name, "sha256", sha)
