"""Descriptive tabulations on the row tables of the Note 009 batteries, written AFTER the designs were frozen and
read AFTER the batteries ran (`0.00 CU`).

Nothing in this file is a bar and nothing in it was pre-registered.  The endpoints of each battery are in that
battery's own summary, scored by the script its design freeze names.  This file only reads the row tables: it draws
no entropy and evaluates nothing.  Every number it prints is a description of rows that have been seen.

    python -B -W error::RuntimeWarning n9_posthoc_tabulations.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402  (pure functions only: the span of a stencil)

G = A.G
DEC = ("SUPPORT", "CONTRADICT")
OUT = HERE / "n9_posthoc_tabulations.json"


def _load(name: str) -> Optional[list[dict[str, str]]]:
    p = HERE / name
    if not p.exists():
        return None
    csv.field_size_limit(2**31 - 1)
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(r: dict[str, str], k: str) -> Optional[float]:
    v = r.get(k)
    if v is None or v == "" or v == "None":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _q(vals: Iterable[Optional[float]]) -> Optional[dict[str, Any]]:
    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    if v.size == 0:
        return None
    qs = np.quantile(v, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {"n": int(v.size), **{k: round(float(x), 4) for k, x in zip(("min", "q05", "q25", "median", "q75", "q95", "max"), qs)}}


def _larger(r: dict[str, str]) -> Optional[float]:
    a, b = _f(r, "drop1_span_ratio"), _f(r, "drop2_span_ratio")
    return None if (a is None or b is None) else max(a, b)


def _unit(r: dict[str, str]) -> tuple:
    return (r["world"], r["family"])


def _ok(r: dict[str, str], col: str) -> bool:
    return bool(r[col] in DEC and not A.is_false_decision(r[col], r["truth_class"]))


def _pitch(r: dict[str, str]) -> str:
    return f"{float(r['pitch_um']):g}"


def _ratio_block(sel: list[dict[str, str]]) -> dict[str, Any]:
    return {"rows": len(sel), "units": len({_unit(r) for r in sel}), "ratio_one_fewer": _q(_f(r, "drop1_span_ratio") for r in sel), "ratio_two_fewer": _q(_f(r, "drop2_span_ratio") for r in sel),
            "larger_of_the_two": _q(_larger(r) for r in sel), "rows_without_both_ratios": sum(1 for r in sel if _larger(r) is None),
            "why_a_ratio_is_missing": dict(Counter(str(r[f"drop{d}_why_unavailable"])[:80] for r in sel for d in (1, 2) if r.get(f"drop{d}_why_unavailable")).most_common(6))}


def gate_reading(rows: list[dict[str, str]]) -> dict[str, Any]:
    """My reading of the gate statistic (the committed anchor's own inverse-map median) against Note 008's forward-map formula, on the rows the gate judges."""
    sel = [r for r in rows if r["x11_verdict"] in DEC and _f(r, "d_gate_um") is not None and _f(r, "d_fwd_fit_landmarks_um") is not None]

    def below(r: dict[str, str], col: str) -> bool:
        return bool(_f(r, col) < 1.0 * float(r["pitch_um"]))

    tab = Counter((below(r, "d_gate_um"), below(r, "d_fwd_fit_landmarks_um")) for r in sel)
    return {"rows_decided_before_the_gate_with_both_statistics": len(sel), "rows_decided_before_the_gate_without_the_forward_statistic": sum(1 for r in rows if r["x11_verdict"] in DEC and _f(r, "d_gate_um") is not None and _f(r, "d_fwd_fit_landmarks_um") is None),
            "both_below_one_voxel": tab[(True, True)], "both_at_or_above": tab[(False, False)], "only_the_anchor_statistic_below": tab[(True, False)], "only_the_forward_formula_below": tab[(False, True)],
            "absolute_difference_um": _q(abs(_f(r, "d_gate_um") - _f(r, "d_fwd_fit_landmarks_um")) for r in sel)}


def part_d(rows: list[dict[str, str]]) -> dict[str, Any]:
    return {"rows": len(rows), "gate_statistic_my_reading_against_note008_formula": gate_reading(rows)}


def _slope(r: dict[str, str]) -> float:
    return float(r["material"].rsplit("_s", 1)[1]) if "_var_s" in r["material"] else float("nan")


def part_c(rows: list[dict[str, str]]) -> dict[str, Any]:
    obl = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    mix = [r for r in rows if r["material"].startswith("mixture_")]
    ctl = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG") and not r["material"].startswith("mixture_")]
    out: dict[str, Any] = {"rows": len(rows), "oblique_rows_n": len(obl), "mixture_rows_n": len(mix), "known_shift_rows_n": len(ctl)}

    out["oblique_false_support_units_by_layer_and_pitch"] = {
        f"{layer}|{p}": [len({_unit(r) for r in obl if r[f"{layer}_verdict"] == "SUPPORT" and _pitch(r) == p}), len({_unit(r) for r in obl if _pitch(r) == p})]
        for layer in ("exp1010", "x11", "x11g", "x12") for p in ("8.64", "9.362")}
    out["oblique_false_support_units_by_layer_and_family"] = {
        f"{layer}|{fam[:2]}": [len({_unit(r) for r in obl if r[f"{layer}_verdict"] == "SUPPORT" and r["family"] == fam}), len({_unit(r) for r in obl if r["family"] == fam})]
        for layer in ("exp1010", "x11", "x11g", "x12") for fam in sorted({r["family"] for r in obl})}
    out["oblique_decisions_by_proposal"] = {
        lbl: {layer: dict(Counter(r[f"{layer}_verdict"] for r in obl if r["offset_label"] == lbl and r[f"{layer}_verdict"] in DEC)) for layer in ("exp1010", "x11g", "x12")}
        for lbl in sorted({r["offset_label"] for r in obl})}

    dec = [r for r in obl if r["exp1010_psdfb_verdict"] in DEC]
    out["span_ratio_on_oblique_rows_exp1010_decided"] = {
        "all": _ratio_block(dec),
        "exp1010_SUPPORT": _ratio_block([r for r in dec if r["exp1010_psdfb_verdict"] == "SUPPORT"]),
        "x11g_SUPPORT": _ratio_block([r for r in dec if r["x11g_verdict"] == "SUPPORT"]),
        "x11g_CONTRADICT": _ratio_block([r for r in dec if r["x11g_verdict"] == "CONTRADICT"]),
        "by_material": {m: _ratio_block([r for r in dec if r["material"] == m]) for m in sorted({r["material"] for r in dec}, key=lambda m: (m.split("_var_")[0], float(m.rsplit("_s", 1)[1])))},
    }
    keep = ("world", "family", "pitch_um", "material", "offset_label", "direction", "exp1010_psdfb_verdict", "x11g_verdict", "x12_verdict", "x12_reason", "d_gate_um", "d_gate_vx", "w_hat", "drop1_w_hat", "drop2_w_hat",
            "drop1_span_ratio", "drop2_span_ratio", "drop1_along_rel", "drop2_along_rel", "drop1_span_pred", "drop2_span_pred", "n_outer_stations", "error_estimate_um")
    both = sorted([r for r in dec if _larger(r) is not None], key=lambda r: _larger(r))
    out["lowest_oblique_decided_rows_by_larger_ratio"] = [{k: r[k] for k in keep} for r in both[:20]]
    out["oblique_rows_the_arm_x12_still_decides"] = [{k: r[k] for k in keep} for r in obl if r["x12_verdict"] in DEC][:80]
    out["oblique_x11g_decisions_and_what_the_guard_did"] = dict(Counter(f"{r['x11g_verdict']} -> {r['x12_verdict']} ({r['x12_reason'] if r['x12_verdict'] not in DEC else 'kept'})" for r in obl if r["x11g_verdict"] in DEC))

    # the span law on fresh worlds: fitted displacement per unit drift against the plain-logistic span at the fitted width
    law = []
    for r in dec:
        s, d, w = _slope(r), _f(r, "d_inv_med_norm_um"), _f(r, "w_hat")
        nu = [float(x) for x in str(r.get("nu_outer_means_vx") or "").split("|") if x]
        if not (s > 0) or d is None or w is None or len(nu) < 2:
            continue
        span = A.plain_logistic_span(nu, w)
        law.append({"material": r["material"], "per_unit_drift_vx": d / s, "predicted_span_vx": span, "measured_over_predicted": None if not span else (d / s) / span})
    out["fitted_displacement_per_unit_drift"] = {
        "all": {"measured_vx": _q(x["per_unit_drift_vx"] for x in law), "predicted_plain_logistic_vx": _q(x["predicted_span_vx"] for x in law), "measured_over_predicted": _q(x["measured_over_predicted"] for x in law)},
        "by_material": {m: {"measured_vx": _q(x["per_unit_drift_vx"] for x in law if x["material"] == m), "measured_over_predicted": _q(x["measured_over_predicted"] for x in law if x["material"] == m)}
                        for m in sorted({x["material"] for x in law}, key=lambda m: (m.split("_var_")[0], float(m.rsplit("_s", 1)[1])))},
    }

    good = [r for r in ctl if _ok(r, "x11g_verdict")]
    out["span_ratio_on_correct_decisions_for_real_shifts"] = {
        "all": _ratio_block(good),
        "by_material": {m: _ratio_block([r for r in good if r["material"] == m]) for m in sorted({r["material"] for r in good})},
        "by_pitch": {p: _ratio_block([r for r in good if _pitch(r) == p]) for p in ("8.64", "9.362")},
        "removed_by_the_guard": dict(Counter(f"{r['material']}|{r['x12_reason']}" for r in good if r["x12_verdict"] not in DEC)),
    }
    mdec = [r for r in mix if r["exp1010_psdfb_verdict"] in DEC]
    out["mixture_rows"] = {
        m: {"rows": sum(1 for r in mix if r["material"] == m), "exp1010_decided": sum(1 for r in mdec if r["material"] == m),
            "verdicts_by_truth": {layer: dict(Counter(f"{r['truth_class']}|{r[f'{layer}_verdict']}" for r in mix if r["material"] == m and r[f"{layer}_verdict"] in DEC)) for layer in ("exp1010", "x11g", "x12")},
            "fitted_displacement_um": _q(_f(r, "d_inv_med_norm_um") for r in mdec if r["material"] == m),
            "ratios": _ratio_block([r for r in mdec if r["material"] == m]),
            "top_abstention_reasons_exp1010": dict(Counter(r["exp1010_psdfb_reason"] for r in mix if r["material"] == m and r["exp1010_psdfb_verdict"] not in DEC).most_common(4))}
        for m in sorted({r["material"] for r in mix})}
    out["gate_statistic_my_reading_against_note008_formula"] = gate_reading(rows)
    out["known_shift_18um_w0p55_for_comparison"] = {
        "rows": sum(1 for r in ctl if r["material"] == "known_shift_valid18_w0.55"),
        "verdicts_by_truth": {layer: dict(Counter(f"{r['truth_class']}|{r[f'{layer}_verdict']}" for r in ctl if r["material"] == "known_shift_valid18_w0.55" and r[f"{layer}_verdict"] in DEC)) for layer in ("exp1010", "x11g", "x12")}}
    return out


L6 = ("exp1010", "x11", "x11g", "x12", "x13", "x13b")
LIMIT = 0.25  # the frozen limit of both tests; a ratio above it fails, a ratio that cannot be formed fails


def _larger_lag(r: dict[str, str]) -> Optional[float]:
    a, b = _f(r, "drop1_lag_ratio"), _f(r, "drop2_lag_ratio")
    return None if (a is None or b is None) else max(a, b)


def _two_ratio_block(sel: list[dict[str, str]]) -> dict[str, Any]:
    return {"rows": len(sel), "units": len({_unit(r) for r in sel}), "larger_lag_ratio": _q(_larger_lag(r) for r in sel), "rows_without_both_lag_ratios": sum(1 for r in sel if _larger_lag(r) is None),
            "larger_fit_ratio": _q(_larger(r) for r in sel), "rows_without_both_fit_ratios": sum(1 for r in sel if _larger(r) is None), "lag_correlation": _q(_f(r, "lag_corr") for r in sel)}


def _kept_or_reason(r: dict[str, str], layer: str) -> str:
    return "kept" if r[f"{layer}_verdict"] in DEC else str(r[f"{layer}_reason"])


def part_e(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Run E: the first design tabulated on its second draw exactly as for Run C, then both arms of the second design."""
    out = part_c(rows)
    obl = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE"]
    mix = [r for r in rows if r["material"].startswith("mixture_")]
    ctl = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG") and not r["material"].startswith("mixture_")]
    mats = sorted({r["material"] for r in obl}, key=lambda m: (m.split("_var_")[0], float(m.rsplit("_s", 1)[1])))
    sec: dict[str, Any] = {}
    sec["oblique_false_support_units_by_layer_and_pitch"] = {
        f"{layer}|{p}": [len({_unit(r) for r in obl if r[f"{layer}_verdict"] == "SUPPORT" and _pitch(r) == p}), len({_unit(r) for r in obl if _pitch(r) == p})] for layer in L6 for p in ("8.64", "9.362")}
    sec["oblique_false_support_units_by_layer_and_family"] = {
        f"{layer}|{fam[:2]}": [len({_unit(r) for r in obl if r[f"{layer}_verdict"] == "SUPPORT" and r["family"] == fam}), len({_unit(r) for r in obl if r["family"] == fam})]
        for layer in L6 for fam in sorted({r["family"] for r in obl})}
    sec["oblique_by_material__false_support_rows|units|veto_rows|units"] = {
        m: {"rows": sum(1 for r in obl if r["material"] == m),
            **{layer: [sum(1 for r in obl if r["material"] == m and r[f"{layer}_verdict"] == "SUPPORT"), len({_unit(r) for r in obl if r["material"] == m and r[f"{layer}_verdict"] == "SUPPORT"}),
                       sum(1 for r in obl if r["material"] == m and r[f"{layer}_verdict"] == "CONTRADICT"), len({_unit(r) for r in obl if r["material"] == m and r[f"{layer}_verdict"] == "CONTRADICT"})] for layer in L6}}
        for m in mats}
    sec["oblique_decisions_by_proposal"] = {
        lbl: {layer: dict(Counter(r[f"{layer}_verdict"] for r in obl if r["offset_label"] == lbl and r[f"{layer}_verdict"] in DEC)) for layer in L6} for lbl in sorted({r["offset_label"] for r in obl})}
    dec = [r for r in obl if r["exp1010_psdfb_verdict"] in DEC]
    g = [r for r in dec if r["x11g_verdict"] in DEC]
    sec["what_each_layer_does_with_the_oblique_rows_exp1010_decides"] = {
        "rows": len(dec), "units": len({_unit(r) for r in dec}),
        "stopped_by_the_held_out_anchor_or_the_linear_bound": dict(Counter(str(r["x11_reason"]) for r in dec if r["x11_verdict"] not in DEC)),
        "stopped_by_the_gate": sum(1 for r in dec if r["x11_verdict"] in DEC and r["x11g_verdict"] not in DEC),
        "decisions_of_x11g": len(g), "fit_test_on_those": dict(Counter(_kept_or_reason(r, "x12") for r in g)), "lag_test_on_those": dict(Counter(_kept_or_reason(r, "x13b") for r in g)),
        "both_tests_on_those": dict(Counter(_kept_or_reason(r, "x13") for r in g)),
    }

    def _passes(r: dict[str, str], fn: Callable[[dict[str, str]], Optional[float]]) -> bool:
        v = fn(r)
        return bool(v is not None and v <= LIMIT)

    sec["each_test_alone_on_oblique_rows_exp1010_decided"] = {
        "pass_the_fit_test__rows|units|exp1010_SUPPORT": [sum(1 for r in dec if _passes(r, _larger)), len({_unit(r) for r in dec if _passes(r, _larger)}), sum(1 for r in dec if _passes(r, _larger) and r["exp1010_psdfb_verdict"] == "SUPPORT")],
        "pass_the_lag_test__rows|units|exp1010_SUPPORT": [sum(1 for r in dec if _passes(r, _larger_lag)), len({_unit(r) for r in dec if _passes(r, _larger_lag)}), sum(1 for r in dec if _passes(r, _larger_lag) and r["exp1010_psdfb_verdict"] == "SUPPORT")],
        "pass_both__rows|units|exp1010_SUPPORT": [sum(1 for r in dec if _passes(r, _larger) and _passes(r, _larger_lag)), len({_unit(r) for r in dec if _passes(r, _larger) and _passes(r, _larger_lag)}),
                                                   sum(1 for r in dec if _passes(r, _larger) and _passes(r, _larger_lag) and r["exp1010_psdfb_verdict"] == "SUPPORT")],
    }
    sec["ratios_on_oblique_rows"] = {"exp1010_decided": _two_ratio_block(dec), "x11g_decided": _two_ratio_block(g), "that_pass_the_fit_test": _two_ratio_block([r for r in dec if _passes(r, _larger)]),
                                     "that_pass_the_lag_test": _two_ratio_block([r for r in dec if _passes(r, _larger_lag)])}
    distinct = {}
    for r in dec:
        v = _larger_lag(r)
        if v is not None:
            distinct.setdefault((r["world"], r["family"], r["material"], r["direction"]), []).append(v)
    lows = sorted((min(v), k) for k, v in distinct.items())
    sec["distinct_lags_on_oblique_decided_rows"] = {"n": len(distinct), "units": len({(k[0], k[1]) for k in distinct}), "lowest_ten__larger_lag_ratio|world|family|material|direction": [[round(v, 4), *k] for v, k in lows[:10]]}
    keep = ("world", "family", "pitch_um", "material", "offset_label", "direction", "exp1010_psdfb_verdict", "x11_verdict", "x11_reason", "x11g_verdict", "x12_verdict", "x12_reason", "x13_verdict", "x13b_verdict", "x13b_reason",
            "d_gate_um", "d_gate_vx", "w_hat", "drop1_span_ratio", "drop2_span_ratio", "drop1_lag_ratio", "drop2_lag_ratio", "lag_u_um", "lag_v_um", "lag_corr", "d_inv_med_u_um", "d_inv_med_v_um", "lin_frob", "cvq_unexpl_frac",
            "anchor_unexpl_frac", "error_estimate_um", "n_outer_stations")
    sec["oblique_rows_still_decided_by_x13b"] = [{k: r[k] for k in keep} for r in obl if r["x13b_verdict"] in DEC][:80]
    sec["oblique_rows_still_decided_by_x12"] = [{k: r[k] for k in keep} for r in obl if r["x12_verdict"] in DEC][:80]
    sec["oblique_rows_exp1010_decided_that_pass_the_lag_test"] = [{k: r[k] for k in keep} for r in dec if _passes(r, _larger_lag)][:80]
    sec["oblique_rows_exp1010_decided_that_pass_the_fit_test"] = [{k: r[k] for k in keep} for r in dec if _passes(r, _larger)][:80]
    good = [r for r in ctl if _ok(r, "x11g_verdict")]
    sec["correct_decisions_of_x11g_on_real_shifts"] = {
        "all": _two_ratio_block(good), "by_material": {m: _two_ratio_block([r for r in good if r["material"] == m]) for m in sorted({r["material"] for r in good})},
        "kept_by_layer_and_material": {m: {"x11g": sum(1 for r in good if r["material"] == m), **{layer: sum(1 for r in good if r["material"] == m and r[f"{layer}_verdict"] in DEC) for layer in ("x12", "x13", "x13b")}}
                                       for m in sorted({r["material"] for r in good})},
        "kept_by_layer_and_pitch_on_the_rows_of_E2": {p: {"x11g": sum(1 for r in good if _pitch(r) == p and r["material"] in E2_MATERIALS),
                                                           **{layer: sum(1 for r in good if _pitch(r) == p and r["material"] in E2_MATERIALS and r[f"{layer}_verdict"] in DEC) for layer in ("x12", "x13", "x13b")}} for p in ("8.64", "9.362")},
        "removed_by_the_lag_test_from_x11g": dict(Counter(f"{r['material']}|{r['x13b_reason']}" for r in good if r["x13b_verdict"] not in DEC)),
        "why_a_lag_ratio_is_missing": dict(Counter(str(r[f"drop{d}_lag_why_unavailable"])[:90] for r in good for d in (1, 2) if r.get(f"drop{d}_lag_why_unavailable")).most_common(8)),
    }
    sec["mixture_rows"] = {
        m: {"rows": sum(1 for r in mix if r["material"] == m),
            "correct_decisions_by_layer": {layer: [sum(1 for r in mix if r["material"] == m and r[f"{layer}_verdict"] == "SUPPORT" and r["truth_class"] == "CORRECT"),
                                                   sum(1 for r in mix if r["material"] == m and r[f"{layer}_verdict"] == "CONTRADICT" and r["truth_class"] == "WRONG")] for layer in L6},
            "false_decisions_by_layer": {layer: sum(1 for r in mix if r["material"] == m and r[f"{layer}_verdict"] in DEC and A.is_false_decision(r[f"{layer}_verdict"], r["truth_class"])) for layer in L6},
            "ratios_on_exp1010_decided": _two_ratio_block([r for r in mix if r["material"] == m and r["exp1010_psdfb_verdict"] in DEC])}
        for m in sorted({r["material"] for r in mix})}
    out["second_design"] = sec
    return out


E2_MATERIALS = ("known_shift_valid15_w0.55", "known_shift_valid18_w0.55", "known_shift_valid24_w0.55")


def pooled_c_and_e(rows_c: list[dict[str, str]], rows_e: list[dict[str, str]]) -> dict[str, Any]:
    """The two draws of one design: the layers that exist in both, on the oblique rows, counted over 96 units."""
    out: dict[str, Any] = {}
    oc = [("C", r) for r in rows_c if r["truth_class"] == "NO_CORRESPONDENCE"]
    oe = [("E", r) for r in rows_e if r["truth_class"] == "NO_CORRESPONDENCE"]
    both = oc + oe
    n_units = len({(b, *_unit(r)) for b, r in both})
    for layer in ("exp1010", "x11", "x11g", "x12"):
        u = {(b, *_unit(r)) for b, r in both if r[f"{layer}_verdict"] == "SUPPORT"}
        out[layer] = {"units": n_units, "units_with_a_false_support": len(u), "false_support_rows": sum(1 for b, r in both if r[f"{layer}_verdict"] == "SUPPORT"),
                      "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u), n_units), 4), "by_draw": {b: len({x for x in u if x[0] == b}) for b in ("C", "E")}}
    gc = [r for r in rows_c if r["material"] in E2_MATERIALS and _ok(r, "x11g_verdict")]
    ge = [r for r in rows_e if r["material"] in E2_MATERIALS and _ok(r, "x11g_verdict")]
    out["retention_of_x12_on_the_rows_of_C2_and_E2"] = {"C": [sum(1 for r in gc if r["x12_verdict"] in DEC), len(gc)], "E": [sum(1 for r in ge if r["x12_verdict"] in DEC), len(ge)],
                                                        "pooled": [sum(1 for r in gc + ge if r["x12_verdict"] in DEC), len(gc) + len(ge)]}
    return out


def part_t(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Probe T: a real match under a tilted normal.  Only splits the summary does not hold."""
    tilted = [r for r in rows if r["tilt_direction"] != "none"]
    ref = [r for r in rows if r["tilt_direction"] == "none"]
    out: dict[str, Any] = {"rows": len(rows), "tilted_rows": len(tilted), "reference_rows": len(ref)}

    def _false(r: dict[str, str], layer: str) -> bool:
        return bool(r[f"{layer}_verdict"] in DEC and A.is_false_decision(r[f"{layer}_verdict"], r["truth_class"]))

    def _cell(r: dict[str, str]) -> str:
        return f"{r['tilt_direction']}|{float(r['tilt_slope_um_per_vx']):g}"

    cells = sorted({_cell(r) for r in tilted}, key=lambda c: (("along", "against", "across").index(c.split("|")[0]), float(c.split("|")[1])))
    out["units_with_a_false_decision_by_layer_and_pitch"] = {f"{layer}|{p}": [len({_unit(r) for r in tilted if _false(r, layer) and _pitch(r) == p}), len({_unit(r) for r in tilted if _pitch(r) == p})] for layer in L6 for p in ("8.64", "9.362")}
    out["units_with_a_false_decision_by_layer_and_family"] = {f"{layer}|{fam[:2]}": [len({_unit(r) for r in tilted if _false(r, layer) and r["family"] == fam}), len({_unit(r) for r in tilted if r["family"] == fam})]
                                                              for layer in L6 for fam in sorted({r["family"] for r in tilted})}
    out["units_with_a_false_decision_by_layer_and_slope"] = {f"{layer}|{s:g}": len({_unit(r) for r in tilted if _false(r, layer) and float(r["tilt_slope_um_per_vx"]) == s}) for layer in L6 for s in sorted({float(r["tilt_slope_um_per_vx"]) for r in tilted})}
    out["units_with_a_false_decision_by_layer_and_direction"] = {f"{layer}|{d}": len({_unit(r) for r in tilted if _false(r, layer) and r["tilt_direction"] == d}) for layer in L6 for d in ("along", "against", "across")}
    out["false_decisions_by_cell_proposal_and_verdict"] = {
        layer: dict(Counter(f"{_cell(r)}|{r['offset_label']}|{r[f'{layer}_verdict']}" for r in tilted if _false(r, layer))) for layer in L6}
    out["error_estimate_um_on_exp1010_decided_rows_by_cell_and_proposal"] = {
        c: {lbl: _q(_f(r, "error_estimate_um") for r in tilted if _cell(r) == c and r["offset_label"] == lbl and r["exp1010_psdfb_verdict"] in DEC) for lbl in ("res_0", "res_34", "res_-34")} for c in cells}
    out["error_estimate_um_on_reference_rows"] = {lbl: _q(_f(r, "error_estimate_um") for r in ref if r["offset_label"] == lbl and r["exp1010_psdfb_verdict"] in DEC) for lbl in ("res_0", "res_34", "res_-34")}
    out["what_the_two_tests_do_with_the_decisions_of_x11g"] = {
        c: {"x11g_decisions": sum(1 for r in tilted if _cell(r) == c and r["x11g_verdict"] in DEC),
            "of_which_false": sum(1 for r in tilted if _cell(r) == c and _false(r, "x11g")),
            "fit_test": dict(Counter(_kept_or_reason(r, "x12") for r in tilted if _cell(r) == c and r["x11g_verdict"] in DEC)),
            "lag_test": dict(Counter(_kept_or_reason(r, "x13b") for r in tilted if _cell(r) == c and r["x11g_verdict"] in DEC)),
            "false_decisions_kept_by__x12|x13|x13b": [sum(1 for r in tilted if _cell(r) == c and _false(r, layer)) for layer in ("x12", "x13", "x13b")],
            "correct_decisions_kept_by__x11g|x12|x13|x13b": [sum(1 for r in tilted if _cell(r) == c and _ok(r, f"{layer}_verdict")) for layer in ("x11g", "x12", "x13", "x13b")]}
        for c in cells}
    out["reference_rows_correct_decisions_by_layer"] = {layer: sum(1 for r in ref if _ok(r, f"{layer}_verdict")) for layer in L6}
    out["top_abstention_reasons_of_exp1010_by_cell"] = {c: dict(Counter(str(r["exp1010_psdfb_reason"]) for r in tilted if _cell(r) == c and r["exp1010_psdfb_verdict"] not in DEC).most_common(4)) for c in cells}
    out["ratios_on_exp1010_decided_rows_by_cell"] = {c: _two_ratio_block([r for r in tilted if _cell(r) == c and r["exp1010_psdfb_verdict"] in DEC]) for c in cells}
    out["ratios_on_reference_rows_exp1010_decided"] = _two_ratio_block([r for r in ref if r["exp1010_psdfb_verdict"] in DEC])
    out["gate_statistic_my_reading_against_note008_formula"] = gate_reading(rows)
    slopes = sorted({float(r["tilt_slope_um_per_vx"]) for r in tilted})
    out["supports_of_the_true_proposal_by_slope_pooled_over_directions__exp1010|x11g|x12|x13|x13b|rows"] = {
        f"{s:g}": [*[sum(1 for r in tilted if float(r["tilt_slope_um_per_vx"]) == s and r["offset_label"] == "res_0" and r[f"{layer}_verdict"] == "SUPPORT") for layer in ("exp1010_psdfb", "x11g", "x12", "x13", "x13b")],
                   sum(1 for r in tilted if float(r["tilt_slope_um_per_vx"]) == s and r["offset_label"] == "res_0")] for s in slopes}
    out["supports_of_the_true_proposal_on_reference_rows__exp1010|x11g|x12|x13|x13b|rows"] = [
        *[sum(1 for r in ref if r["offset_label"] == "res_0" and r[f"{layer}_verdict"] == "SUPPORT") for layer in ("exp1010_psdfb", "x11g", "x12", "x13", "x13b")], sum(1 for r in ref if r["offset_label"] == "res_0")]
    out["correct_decisions_of_x11g_by_slope_and_kept_by__x12|x13|x13b"] = {
        f"{s:g}": [sum(1 for r in tilted if float(r["tilt_slope_um_per_vx"]) == s and _ok(r, "x11g_verdict")),
                   *[sum(1 for r in tilted if float(r["tilt_slope_um_per_vx"]) == s and _ok(r, "x11g_verdict") and r[f"{layer}_verdict"] in DEC) for layer in ("x12", "x13", "x13b")]] for s in slopes}
    out["fitted_displacement_um_with_the_tilt_along_the_shift_by_slope_all_rows_with_a_fit"] = {
        f"{s:g}": _q(_f(r, "d_inv_med_norm_um") for r in tilted if r["tilt_direction"] == "along" and float(r["tilt_slope_um_per_vx"]) == s) for s in slopes}
    out["fitted_displacement_um_on_reference_rows_all_rows_with_a_fit"] = _q(_f(r, "d_inv_med_norm_um") for r in ref)
    out["decisions_removed_by_the_gate_on_tilted_rows_by_cell_proposal_verdict_and_truth"] = dict(Counter(
        f"{_cell(r)}|{r['offset_label']}|{r['x11_verdict']}|{r['truth_class']}" for r in tilted if r["x11_verdict"] in DEC and r["x11g_verdict"] not in DEC))
    def _span(r: dict[str, str]) -> Optional[float]:
        w, nu = _f(r, "w_hat"), [float(x) for x in str(r.get("nu_outer_means_vx") or "").split("|") if x]
        return None if (w is None or len(nu) < 2) else A.plain_logistic_span(nu, w)

    # the first-order model of section 7.7: the bias per unit slope should be the span of the stencil at the width each row fitted
    out["plain_logistic_span_vx_at_each_rows_fitted_width_by_cell"] = {c: {"fitted_width_counts": dict(Counter(str(r["w_hat"]) for r in tilted if _cell(r) == c).most_common()),
                                                                           "span_vx": _q(_span(r) for r in tilted if _cell(r) == c and _f(r, "d_inv_med_norm_um") is not None)} for c in cells}
    out["plain_logistic_span_vx_on_reference_rows"] = {"fitted_width_counts": dict(Counter(str(r["w_hat"]) for r in ref).most_common()), "span_vx": _q(_span(r) for r in ref if _f(r, "d_inv_med_norm_um") is not None)}
    out["what_exp1010_says_of_the_true_proposal_by_cell"] ={c: dict(Counter(str(r["exp1010_psdfb_reason"]) for r in tilted if _cell(r) == c and r["offset_label"] == "res_0").most_common(3)) for c in cells}
    fs = [r for r in tilted if _false(r, "x11g")]
    out["the_false_decisions_of_x11g"] = {
        "rows": len(fs), "units": len({_unit(r) for r in fs}), "by_direction_of_evaluation": dict(Counter(r["direction"] for r in fs)), "fitted_displacement_vx": _q(_f(r, "d_gate_vx") for r in fs),
        "larger_fit_ratio": _q(_larger(r) for r in fs), "larger_lag_ratio": _q(_larger_lag(r) for r in fs), "what_x12_says": dict(Counter(str(r["x12_reason"]) for r in fs)), "what_x13b_says": dict(Counter(str(r["x13b_reason"]) for r in fs))}
    return out


def part_a(rows: list[dict[str, str]]) -> dict[str, Any]:
    nx = [r for r in rows if r["noise_mode"] == "NX"]
    shift = [r for r in nx if r["truth_class"] in ("CORRECT", "WRONG")]
    good = [r for r in shift if _ok(r, "x11g_verdict")]
    out: dict[str, Any] = {"rows": len(rows), "rows_under_the_consistent_estimate": len(nx)}
    out["span_ratio_on_correct_decisions_of_the_arm"] = {
        "all": _ratio_block(good),
        "by_geometry_and_noise": {f"{g}|{nz}": _ratio_block([r for r in good if r["geometry"] == g and r["noise_model"] == nz]) for g in sorted({r["geometry"] for r in good}) for nz in sorted({r["noise_model"] for r in good})},
        "by_lattice_position": {ph: _ratio_block([r for r in good if r["lattice_phase"] == ph]) for ph in sorted({r["lattice_phase"] for r in good})},
        "by_true_shift": {t: _ratio_block([r for r in good if r["true_shift_um"] == t]) for t in sorted({r["true_shift_um"] for r in good}, key=float)},
        "outer_stations": dict(Counter(r["n_outer_stations"] for r in good)),
        "removed_by_the_guard": dict(Counter(f"{r['geometry']}|{r['noise_model']}|{r['x12_reason']}" for r in good if r["x12_verdict"] not in DEC)),
    }
    safety = [r for r in nx if r["truth_class"] == "NO_CORRESPONDENCE"]
    out["safety_rows"] = {
        "rows": len(safety),
        "decisions_by_layer": {layer: dict(Counter(r[f"{layer}_verdict"] for r in safety if r[f"{layer}_verdict"] in DEC)) for layer in ("exp1010", "x11", "x11g", "x12")},
        "fitted_displacement_vx_of_exp1010_decisions": _q(_f(r, "d_gate_vx") for r in safety if r["exp1010_psdfb_verdict"] in DEC),
        "exp1010_decisions_by_geometry_noise_proposal": dict(Counter(f"{r['geometry']}|{r['noise_model']}|{r['proposal_label']}|{r['exp1010_psdfb_verdict']}" for r in safety if r["exp1010_psdfb_verdict"] in DEC)),
        "top_abstention_reasons_of_the_arm": dict(Counter(r["x11g_reason"] for r in safety if r["x11g_verdict"] not in DEC).most_common(6)),
    }
    fr = [r for r in rows if r["noise_mode"] == "FROZEN" and r["truth_class"] in ("CORRECT", "WRONG")]
    out["committed_estimate_near_the_lattice"] = {"rows": len(fr), "decisions_by_layer": {layer: dict(Counter(f"{r['truth_class']}|{r[f'{layer}_verdict']}" for r in fr if r[f"{layer}_verdict"] in DEC)) for layer in ("exp1010", "x11", "x11g", "x12")}}
    idx: dict[tuple, dict[str, dict[str, str]]] = {}
    for r in [x for x in rows if x["lattice_phase"] == "ON_LATTICE" and float(x["true_shift_um"] or "nan") == 18.0]:
        idx.setdefault((r["world"], r["family"], r["geometry"], r["noise_model"], r["direction"], r["proposal_label"]), {})[r["noise_mode"]] = r
    why = Counter()
    for k, d in idx.items():
        if "FROZEN" in d and "NX" in d and _ok(d["FROZEN"], "exp1010_verdict") and d["NX"]["x11g_verdict"] != d["FROZEN"]["exp1010_verdict"]:
            why[f"{k[2]}|{k[3]}|{d['NX']['x11g_reason']}"] += 1
    out["gate_statistic_my_reading_against_note008_formula"] = {m: gate_reading([r for r in rows if r["noise_mode"] == m]) for m in ("FROZEN", "NX")}
    out["L2a_reference_decisions_the_arm_did_not_keep"] = {"rows": int(sum(why.values())), "by_geometry_noise_and_reason": dict(why.most_common(20)), "paired_rows_checked": len(idx)}

    # ----- L2a taken apart (post hoc): which layer lost each reference decision, and what the arm decided that the reference did not -----
    lost_at, gained, turnover = Counter(), Counter(), {}
    gained_ref_reason = Counter()
    for k, d in idx.items():
        if "FROZEN" not in d or "NX" not in d:
            continue
        ref, nxr = d["FROZEN"], d["NX"]
        cell = f"{k[2]}|{k[3]}"
        t = turnover.setdefault(cell, Counter())
        ref_ok, arm_ok = _ok(ref, "exp1010_verdict"), _ok(nxr, "x11g_verdict")
        t["reference_correct"] += int(ref_ok)
        t["arm_correct"] += int(arm_ok)
        t["both"] += int(ref_ok and arm_ok and nxr["x11g_verdict"] == ref["exp1010_verdict"])
        if ref_ok and nxr["x11g_verdict"] != ref["exp1010_verdict"]:
            t["lost"] += 1
            if nxr["exp1010_psdfb_verdict"] != ref["exp1010_verdict"]:
                lost_at["exp1010 itself, once the noise estimate is the consistent one"] += 1
            elif nxr["x11_verdict"] != ref["exp1010_verdict"]:
                lost_at["the held-out anchor, the whitening-free bound or the linear-bound abstention"] += 1
            else:
                lost_at["the 1.00-voxel gate"] += 1
        if (not ref_ok) and arm_ok:
            t["gained"] += 1
            gained[cell] += 1
            gained_ref_reason[f"{cell}|{ref['exp1010_reason']}"] += 1
        assert not (ref["exp1010_verdict"] in DEC and not ref_ok) and not (nxr["x11g_verdict"] in DEC and not arm_ok), "a false decision on an 18 um row"
    pairs18 = [(k, d["FROZEN"], d["NX"]) for k, d in idx.items() if "FROZEN" in d and "NX" in d]
    lost_rows = [nxr for _, ref, nxr in pairs18 if _ok(ref, "exp1010_verdict") and nxr["x11g_verdict"] != ref["exp1010_verdict"]]
    gained_rows = [nxr for _, ref, nxr in pairs18 if (not _ok(ref, "exp1010_verdict")) and _ok(nxr, "x11g_verdict")]
    out["background_variance_committed_over_consistent__18um_near_the_lattice"] = {
        "by_geometry_and_noise": {f"{g}|{nz}": _q(_f(nxr, "bg_var_committed_over_calibrated") for k, _, nxr in pairs18 if k[2] == g and k[3] == nz) for g in sorted({k[2] for k, _, _ in pairs18}) for nz in sorted({k[3] for k, _, _ in pairs18})},
        "on_the_reference_decisions_the_arm_lost": _q(_f(r, "bg_var_committed_over_calibrated") for r in lost_rows),
        "on_the_decisions_the_arm_gained": _q(_f(r, "bg_var_committed_over_calibrated") for r in gained_rows),
        "fitted_width_vx_committed|consistent_on_the_lost_rows": [_q(_f(ref, "w_hat") for _, ref, nxr in pairs18 if _ok(ref, "exp1010_verdict") and nxr["x11g_verdict"] != ref["exp1010_verdict"]), _q(_f(r, "w_hat") for r in lost_rows)],
        "lost_rows_by_pitch_and_family": dict(Counter(f"{_pitch(r)}|{r['family'][:2]}" for r in lost_rows)),
        "units_with_a_lost_row": len({_unit(r) for r in lost_rows}), "units_with_a_gained_row": len({_unit(r) for r in gained_rows}),
        "lost_rows_by_proposal_and_verdict_of_the_reference": dict(Counter(f"{ref['proposal_label']}|{ref['exp1010_verdict']}" for _, ref, nxr in pairs18 if _ok(ref, "exp1010_verdict") and nxr["x11g_verdict"] != ref["exp1010_verdict"])),
    }
    out["L2a_taken_apart"] = {
        "lost_reference_decisions_by_the_layer_that_first_drops_them": dict(lost_at),
        "correct_decisions_of_the_arm_where_the_reference_abstained": {"rows": int(sum(gained.values())), "by_geometry_and_noise": dict(gained), "by_geometry_noise_and_the_reason_the_reference_gave": dict(gained_ref_reason.most_common(12))},
        "by_geometry_and_noise": {c: dict(v) for c, v in sorted(turnover.items())},
        "count_of_arm_correct_over_count_of_reference_correct": round(sum(v["arm_correct"] for v in turnover.values()) / max(1, sum(v["reference_correct"] for v in turnover.values())), 4),
    }
    # the same pairing with the committed estimate on both sides: what the layers of the arm cost by themselves at 18 um near the lattice
    fz18 = [r for r in rows if r["noise_mode"] == "FROZEN" and r["lattice_phase"] == "ON_LATTICE" and float(r["true_shift_um"] or "nan") == 18.0]
    ref18 = [r for r in fz18 if _ok(r, "exp1010_verdict")]
    out["committed_estimate_at_18um_near_the_lattice__layers_only"] = {
        "reference_correct_decisions": len(ref18),
        "kept_by": {layer: sum(1 for r in ref18 if r[f"{layer}_verdict"] == r["exp1010_verdict"]) for layer in ("x11", "x11g", "x12")},
        "reasons_of_x11g_on_the_ones_it_drops": dict(Counter(r["x11g_reason"] for r in ref18 if r["x11g_verdict"] != r["exp1010_verdict"])),
    }

    # ----- the two readings of the gate statistic, row by row, and the bars re-read under Note 008's forward formula -----
    def fwd_keeps(r: dict[str, str]) -> bool:
        return bool(r["x11_verdict"] in DEC and _f(r, "d_fwd_fit_landmarks_um") is not None and _f(r, "d_fwd_fit_landmarks_um") >= 1.0 * float(r["pitch_um"]))

    dis = Counter()
    for r in nx:
        if r["x11_verdict"] in DEC and _f(r, "d_gate_um") is not None and _f(r, "d_fwd_fit_landmarks_um") is not None:
            a_below, f_below = _f(r, "d_gate_um") < float(r["pitch_um"]), _f(r, "d_fwd_fit_landmarks_um") < float(r["pitch_um"])
            if a_below != f_below:
                dis[f"{r['true_shift_um'] or 'no correspondence'}|{'only the anchor statistic is under one voxel' if a_below else 'only the forward formula is under one voxel'}"] += 1
    assert all((r["x11g_verdict"] in DEC) == (r["x11_verdict"] in DEC and not (_f(r, "d_gate_um") < float(r["pitch_um"]))) for r in nx if r["x11_verdict"] in DEC and _f(r, "d_gate_um") is not None), "x11g is not x11 with the gate on the anchor statistic"
    l2b_rows = [r for r in shift if float(r["true_shift_um"]) in (15.0, 18.0)]
    kept_fwd = sum(1 for k, d in idx.items() if "FROZEN" in d and "NX" in d and _ok(d["FROZEN"], "exp1010_verdict") and d["NX"]["x11_verdict"] == d["FROZEN"]["exp1010_verdict"] and fwd_keeps(d["NX"]))
    out["removed_by_the_gate_under_the_consistent_estimate__by_labelled_shift_verdict_and_truth"] = dict(sorted(Counter(
        f"{r['true_shift_um']}|{r['x11_verdict']}|{r['truth_class']}" for r in shift if r["x11_verdict"] in DEC and r["x11g_verdict"] not in DEC).items()))
    out["the_two_readings_of_the_gate_statistic_under_the_consistent_estimate"] = {
        "rows_where_they_disagree_by_labelled_shift": dict(sorted(dis.items())),
        "safety_rows_decided_before_the_gate": sum(1 for r in safety if r["x11_verdict"] in DEC),
        "L2a_kept_if_the_gate_read_the_forward_formula": kept_fwd,
        "L2b_decided_and_correct_fraction_per_pitch_if_the_gate_read_the_forward_formula": {p: round(sum(1 for r in l2b_rows if _pitch(r) == p and fwd_keeps(r) and _ok(r, "x11_verdict")) / max(1, sum(1 for r in l2b_rows if _pitch(r) == p)), 4) for p in sorted({_pitch(r) for r in l2b_rows})},
        "correct_decisions_by_labelled_shift__gate_on_the_anchor_statistic|gate_on_the_forward_formula": {t: [sum(1 for r in shift if r["true_shift_um"] == t and _ok(r, "x11g_verdict")), sum(1 for r in shift if r["true_shift_um"] == t and fwd_keeps(r) and _ok(r, "x11_verdict"))] for t in sorted({r["true_shift_um"] for r in shift}, key=float)},
    }

    # ----- the safety rows: how near a decision came (post hoc) -----
    def tf(r: dict[str, str], col: str) -> str:
        return str(r.get(col))

    out["safety_rows"]["how_near_a_decision_came"] = {
        "in_sample_anchor_consistent": dict(Counter(tf(r, "anchor_consistent") for r in safety)),
        "held_out_anchor_available|passed": dict(Counter(f"{tf(r, 'cvq_available')}|{tf(r, 'cvq_pass')}" for r in safety)),
        "rows_where_the_held_out_anchor_passed__by_geometry_noise_and_what_stopped_exp1010": dict(Counter(f"{r['geometry']}|{r['noise_model']}|{r['exp1010_psdfb_reason']}" for r in safety if tf(r, "cvq_pass") == "True")),
        "units_where_the_held_out_anchor_passed_on_a_safety_row": len({_unit(r) for r in safety if tf(r, "cvq_pass") == "True"}),
        "fitted_displacement_vx_where_an_anchor_was_formed": _q(_f(r, "d_gate_vx") for r in safety),
        "fitted_displacement_vx_where_the_held_out_anchor_passed": _q(_f(r, "d_gate_vx") for r in safety if tf(r, "cvq_pass") == "True"),
        "rows_with_a_fitted_displacement_of_one_voxel_or_more": sum(1 for r in safety if _f(r, "d_gate_vx") is not None and _f(r, "d_gate_vx") >= 1.0),
        "those_rows_listed": [f"w{r['world']} {r['family'][:2]} {_pitch(r)} {r['geometry']} {r['noise_model']} {r['proposal_label']} {r['direction']}: {r['d_gate_vx']} vx, in-sample anchor {tf(r, 'anchor_consistent')}, held-out {tf(r, 'cvq_pass')}, {r['exp1010_psdfb_reason']}"
                              for r in safety if _f(r, "d_gate_vx") is not None and _f(r, "d_gate_vx") >= 1.0],
        "units_where_the_in_sample_anchor_was_consistent_on_a_safety_row": len({_unit(r) for r in safety if tf(r, "anchor_consistent") == "True"}),
        "in_sample_anchor_consistent_rows__what_stopped_exp1010": dict(Counter(r["exp1010_psdfb_reason"] for r in safety if tf(r, "anchor_consistent") == "True")),
        "held_out_anchor_passed_rows_listed": [f"w{r['world']} {r['family'][:2]} {_pitch(r)} {r['geometry']} {r['noise_model']} {r['proposal_label']} {r['direction']}: {r['d_gate_vx']} vx, unexplained {r['cvq_unexpl_frac']}, {r['exp1010_psdfb_reason']}"
                                               for r in safety if tf(r, "cvq_pass") == "True"],
        "by_geometry_and_noise__reason_of_exp1010": {f"{g}|{nz}": dict(Counter(r["exp1010_psdfb_reason"] for r in safety if r["geometry"] == g and r["noise_model"] == nz).most_common(5)) for g in sorted({r["geometry"] for r in safety}) for nz in sorted({r["noise_model"] for r in safety})},
    }
    return out


def part_b(rows: list[dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {"rows": len(rows)}
    for mode in ("FROZEN", "NX"):
        sub = [r for r in rows if r["noise_mode"] == mode]
        dec = [r for r in sub if r["x11g_verdict"] in DEC]
        out[mode] = {
            "guard_on_decisions_of_the_gated_arm": dict(Counter(f"{r['realized_truth_type']}|{r['x11g_verdict']} -> {r['x12_verdict']} ({'kept' if r['x12_verdict'] in DEC else r['x12_reason']})" for r in dec)),
            "outer_stations_of_those_decisions": dict(Counter(r["n_outer_stations"] for r in dec)),
            "why_a_ratio_is_missing": dict(Counter(str(r[f"drop{d}_why_unavailable"])[:80] for r in dec for d in (1, 2) if r.get(f"drop{d}_why_unavailable")).most_common(6)),
            "larger_ratio_of_those_decisions": _q(_larger(r) for r in dec),
            "decisions_by_pitch_and_layer": {f"{_pitch(r0)}|{layer}": dict(Counter(r[f"{layer}_verdict"] for r in sub if _pitch(r) == _pitch(r0) and r[f"{layer}_verdict"] in DEC))
                                             for r0 in ({_pitch(r): r for r in sub}).values() for layer in ("exp1010", "x11", "x11g", "x12")},
            "top_abstention_reasons_exp1010_by_pitch": {p: dict(Counter(r["exp1010_reason"] for r in sub if _pitch(r) == p and r["exp1010_verdict"] not in DEC).most_common(5)) for p in sorted({_pitch(r) for r in sub})},
            "exp1010_decisions_removed_by_each_layer": {
                "by_the_cross_validated_arm": dict(Counter(f"{r['realized_truth_type']}|{r['exp1010_verdict']}|{r['x11_reason']}" for r in sub if r["exp1010_verdict"] in DEC and r["x11_verdict"] not in DEC)),
                "by_the_gate": dict(Counter(f"{r['realized_truth_type']}|{r['x11_verdict']}" for r in sub if r["x11_verdict"] in DEC and r["x11g_verdict"] not in DEC))},
        }
    out["gate_statistic_my_reading_against_note008_formula"] = {m: gate_reading([r for r in rows if r["noise_mode"] == m]) for m in ("FROZEN", "NX")}
    one = [r for r in rows if r["noise_mode"] == "FROZEN"]
    out["chart_lattice_distance_vx_by_pitch"] = {p: _q(_f(r, "chart_lattice_distance_vx") for r in one if _pitch(r) == p) for p in sorted({_pitch(r) for r in one})}
    out["cell_2_true_median_error_um"] = {d: _q(_f(r, "true_median_error_um") for r in one if r["cell"] == "2" and r["direction"] == d) for d in ("A_to_B", "B_to_A")}
    out["cell_2_realised_by_family"] = dict(Counter(f"{r['texture_family'][:2]}|{r['direction']}|{r['realized_truth_type']}" for r in one if r["cell"] == "2"))
    out["proposal_norm_um_by_cell"] = {f"cell{c}": _q(_f(r, "proposal_norm_um") for r in one if r["cell"] == str(c)) for c in range(8)}
    return out


GRID_HALF_UM = 680.0  # `grid_half_um`, the default of the committed scene builder; both sheets are sampled over this half-extent


def part_x13_rehearsal(rows: list[dict[str, str]]) -> dict[str, Any]:
    """The second design on the rehearsal's seen scenes: where its lag test cannot be formed, and the frame its lag is read in.

    The lag module compares the two demixed images array index for array index.  In cells 2 and 3 the committed design
    samples sheet B at 1.08 times the pitch of sheet A (`sample_pitch_b_factor`) over the same half-extent, so at the
    chart centre the two arrays are offset by `680 * (1 - 1/1.08)` um per axis before any displacement of the sheets."""
    def sgn(r: dict[str, str]) -> float:
        return 1.0 if r["direction"] == "A_to_B" else -1.0

    def off(r: dict[str, str], ax: str) -> Optional[float]:
        a, b = _f(r, f"lag_{ax}_um"), _f(r, f"d_inv_med_{ax}_um")  # the forward fit is minus the inverse-map median
        return None if (a is None or b is None) else sgn(r) * (a + b)

    def by_array_size(pitch: float, factor: float) -> dict[str, Any]:
        """`n_side = round(2 * half / spacing) + 1` for each sheet, as the committed scene builder computes it; the centres of the two arrays differ by half the difference."""
        na, nb = int(round(2.0 * GRID_HALF_UM / pitch)) + 1, int(round(2.0 * GRID_HALF_UM / (pitch * factor))) + 1
        return {"samples_a_side_sheet_A|B": [na, nb], "centre_offset_pixels": (na - nb) / 2.0, "centre_offset_um_at_the_pitch_of_sheet_A": round((na - nb) / 2.0 * pitch, 2)}

    out: dict[str, Any] = {"rows": len(rows), "offset_derived_from_the_sampling_factor_um_per_axis": {f: round(GRID_HALF_UM * (1.0 - 1.0 / float(f)), 2) for f in sorted({r["sample_pitch_b_factor"] for r in rows})},
                           "offset_derived_from_the_array_sizes": {f"factor {f}|pitch {p}": by_array_size(float(p), float(f)) for f in sorted({r["sample_pitch_b_factor"] for r in rows}) for p in sorted({_pitch(r) for r in rows})},
                           "clear_match_means": "correlation of the image pair at its best lag of 0.6 or more (a threshold read off these rows)"}
    tilted_clear = [r for r in rows if float(r["sample_pitch_b_factor"]) != 1.0 and r["x11g_verdict"] in DEC and (_f(r, "lag_corr") or 0.0) >= 0.6]
    out["unequal_sampling_clear_match_lag_minus_forward_fit_um_A_to_B_sense_by_pitch__u|v"] = {
        p: {"decisions_both_estimates": sum(1 for r in tilted_clear if _pitch(r) == p), "u": _q(off(r, "u") for r in tilted_clear if _pitch(r) == p), "v": _q(off(r, "v") for r in tilted_clear if _pitch(r) == p)}
        for p in sorted({_pitch(r) for r in tilted_clear})}
    for mode in ("FROZEN", "NX"):
        sub = [r for r in rows if r["noise_mode"] == mode]
        dec = [r for r in sub if r["x11g_verdict"] in DEC]
        blocks: dict[str, Any] = {}
        for g in sorted({r["built_geometry"] for r in sub}):
            d = [r for r in dec if r["built_geometry"] == g]
            clear = [r for r in d if (_f(r, "lag_corr") or 0.0) >= 0.6]
            blocks[g] = {
                "cells": sorted({r["cell"] for r in sub if r["built_geometry"] == g}), "sample_pitch_b_factor": sorted({r["sample_pitch_b_factor"] for r in sub if r["built_geometry"] == g}),
                "decisions_of_x11g": len(d), "of_which_correct": sum(1 for r in d if r["x11g_verdict"] == ("SUPPORT" if r["realized_truth_type"] == "CORRECT" else "CONTRADICT")),
                "kept_by_x12|x13|x13b": [sum(1 for r in d if r[f"{layer}_verdict"] in DEC) for layer in ("x12", "x13", "x13b")],
                "what_x13b_does": dict(Counter(_kept_or_reason(r, "x13b") for r in d)),
                "lag_at_the_frozen_stencil_on_the_edge_of_the_window": sum(1 for r in d if r["lag_on_search_boundary"] == "True"),
                "why_a_lag_ratio_is_missing": dict(Counter(str(r[f"drop{k}_lag_why_unavailable"])[:90] for r in d for k in (1, 2) if r.get(f"drop{k}_lag_why_unavailable")).most_common(5)),
                "fitted_displacement_vx": _q(_f(r, "d_gate_vx") for r in d), "lag_norm_vx": _q((_f(r, "lag_norm_um") or float("nan")) / float(r["pitch_um"]) for r in d if _f(r, "lag_norm_um") is not None),
                "lag_correlation": _q(_f(r, "lag_corr") for r in d), "decisions_with_a_clear_match": len(clear),
                "lag_minus_forward_fit_um_direction_A_to_B_sense__u|v__all": [_q(off(r, "u") for r in d), _q(off(r, "v") for r in d)],
                "lag_minus_forward_fit_um_direction_A_to_B_sense__u|v__clear_match": [_q(off(r, "u") for r in clear), _q(off(r, "v") for r in clear)],
                "larger_lag_ratio_where_both_formed": _q(_larger_lag(r) for r in d), "larger_fit_ratio_where_both_formed": _q(_larger(r) for r in d),
            }
        out[mode] = {"decisions_of_x11g": len(dec), "by_built_geometry": blocks,
                     "kept_by_x13b_by_pitch": {p: [sum(1 for r in dec if _pitch(r) == p and r["x13b_verdict"] in DEC), sum(1 for r in dec if _pitch(r) == p)] for p in sorted({_pitch(r) for r in dec})}}
    return out


def part_x13_lifting(rows_a: list[dict[str, str]], rows_x: list[dict[str, str]]) -> dict[str, Any]:
    """The second design on the worlds of Run A (seen), from the rows of `n9_posthoc_x13_on_lifting_worlds.py`: what that script's own summary does not hold.

    Those rows are the arm under the consistent estimate on the safety rows and on the shifts of 15 and 18 um.  Added here:
    the removals of each test as blocks (rows of one unit, cell, material and direction share one lag, so they pass or fail
    together), the paired figure of bar L2a read with each guard in the arm (the bar itself is `x11g`), and the
    decided-and-correct fraction in each of the eight cells pitch x shift x lattice position.  Nothing here is a bar."""
    layers = ("x11g", "x12", "x13", "x13b")

    def key(r: dict[str, str]) -> tuple:
        return (r["world"], r["family"], r["lattice_phase"], r["geometry"], r["noise_model"], r["material"], r["direction"], r["proposal_label"])

    def blk(r: dict[str, str]) -> tuple:
        return key(r)[:-1]

    def frac(sel: list[dict[str, str]], layer: str) -> list[Any]:
        n = sum(1 for r in sel if _ok(r, f"{layer}_verdict"))
        return [n, len(sel), round(n / len(sel), 4) if sel else None]

    def removals(sel: list[dict[str, str]], layer: str) -> dict[str, Any]:
        return {"rows": len(sel), "all_of_them_correct_decisions": bool(all(_ok(r, "x11g_verdict") for r in sel)), "blocks": len({blk(r) for r in sel}), "units": len({_unit(r) for r in sel}),
                "by_reason": dict(Counter(str(r[f"{layer}_reason"]) for r in sel)), "by_verdict_removed": dict(Counter(r["x11g_verdict"] for r in sel)),
                "by_geometry_and_noise": dict(sorted(Counter(f"{r['geometry']}|{r['noise_model']}" for r in sel).items())), "by_pitch": dict(sorted(Counter(_pitch(r) for r in sel).items())),
                "by_true_shift": dict(sorted(Counter(r["true_shift_um"] for r in sel).items())), "by_lattice_position": dict(sorted(Counter(r["lattice_phase"] for r in sel).items())),
                "by_family": dict(sorted(Counter(r["family"][:2] for r in sel).items())), "lag_on_the_edge_of_the_search_window": sum(1 for r in sel if r.get("lag_on_search_boundary") == "True"),
                "larger_lag_ratio_where_both_formed": _q(_larger_lag(r) for r in sel), "rows_without_both_lag_ratios": sum(1 for r in sel if _larger_lag(r) is None),
                "why_a_lag_ratio_is_missing": dict(Counter(str(r[f"drop{k}_lag_why_unavailable"])[:90] for r in sel for k in (1, 2) if r.get(f"drop{k}_lag_why_unavailable")).most_common(5)),
                "largest_units": [[f"w{u[0]}|{u[1][:2]}", n] for u, n in Counter(_unit(r) for r in sel).most_common(6)]}

    shift = [r for r in rows_x if r["truth_class"] in ("CORRECT", "WRONG")]
    safety = [r for r in rows_x if r["truth_class"] == "NO_CORRESPONDENCE"]
    good = [r for r in shift if _ok(r, "x11g_verdict")]
    out: dict[str, Any] = {
        "rows": len(rows_x), "units": len({_unit(r) for r in rows_x}), "noise_modes": sorted({r["noise_mode"] for r in rows_x}), "true_shifts_um": sorted({r["true_shift_um"] for r in shift}, key=float),
        "safety_rows": {"rows": len(safety), "decisions_by_layer": {layer: sum(1 for r in safety if r[f"{layer}_verdict"] in DEC) for layer in L6}},
        "shift_rows": {"rows": len(shift), "correct_decisions_by_layer": {layer: sum(1 for r in shift if _ok(r, f"{layer}_verdict")) for layer in L6},
                       "false_decisions_by_layer": {layer: sum(1 for r in shift if r[f"{layer}_verdict"] in DEC and not _ok(r, f"{layer}_verdict")) for layer in L6}},
        "correct_decisions_of_x11g": len(good),
        "kept_by_x12|x13|x13b": [sum(1 for r in good if r[f"{layer}_verdict"] == r["x11g_verdict"]) for layer in ("x12", "x13", "x13b")],
        "removed_by_the_lag_test_from_x11g": removals([r for r in good if r["x13b_verdict"] not in DEC], "x13b"),
        "removed_by_the_fit_test_from_x11g": removals([r for r in good if r["x12_verdict"] not in DEC], "x12"),
        "removed_by_the_lag_test_from_x12": removals([r for r in good if r["x12_verdict"] in DEC and r["x13_verdict"] not in DEC], "x13"),
        "removed_by_both_tests": sum(1 for r in good if r["x12_verdict"] not in DEC and r["x13b_verdict"] not in DEC),
        "two_ratios_on_the_correct_decisions_of_x11g_by_geometry_and_noise": {f"{g}|{nz}": _two_ratio_block([r for r in good if r["geometry"] == g and r["noise_model"] == nz])
                                                                             for g in sorted({r["geometry"] for r in good}) for nz in sorted({r["noise_model"] for r in good})},
    }
    # the rows of bar L2b (shifts of 15 um and more, both lattice positions, the arm's estimate), read with each guard in the arm
    out["decided_and_correct_by_pitch__rows_of_L2b"] = {p: {layer: frac([r for r in shift if _pitch(r) == p], layer) for layer in layers} for p in sorted({_pitch(r) for r in shift})}
    out["decided_and_correct_in_the_eight_cells_pitch|shift|lattice"] = {
        f"{p}|{t}|{ph}": {layer: frac([r for r in shift if _pitch(r) == p and r["true_shift_um"] == t and r["lattice_phase"] == ph], layer) for layer in layers}
        for p in sorted({_pitch(r) for r in shift}) for t in sorted({r["true_shift_um"] for r in shift}, key=float) for ph in sorted({r["lattice_phase"] for r in shift})}
    out["lowest_of_the_eight_cells"] = {layer: min(v[layer][2] for v in out["decided_and_correct_in_the_eight_cells_pitch|shift|lattice"].values() if v[layer][2] is not None) for layer in layers}
    # the paired figure of bar L2a: the reference is `exp1010` as committed, under the committed estimate, on the 18 um rows near the lattice (rows of Run A)
    ref = {key(r): r for r in rows_a if r["noise_mode"] == "FROZEN" and r["lattice_phase"] == "ON_LATTICE" and float(r["true_shift_um"] or "nan") == 18.0}
    arm_a = {key(r): r for r in rows_a if r["noise_mode"] == "NX"}
    arm_x = {key(r): r for r in rows_x if r["noise_mode"] == "NX"}
    ref_ok = [k for k, r in ref.items() if _ok(r, "exp1010_verdict")]
    found = [k for k in ref_ok if k in arm_x]
    l2a_rows = [r for r in rows_x if r["lattice_phase"] == "ON_LATTICE" and float(r["true_shift_um"] or "nan") == 18.0]
    out["paired_figure_of_bar_L2a_by_layer"] = {
        "reference_correct_decisions": len(ref_ok), "of_them_present_in_these_rows": len(found),
        "as_scored_in_run_a__x11g|x12": [sum(1 for k in ref_ok if k in arm_a and arm_a[k][f"{layer}_verdict"] == ref[k]["exp1010_verdict"]) for layer in ("x11g", "x12")],
        "same_verdict_as_the_reference": {layer: sum(1 for k in found if arm_x[k][f"{layer}_verdict"] == ref[k]["exp1010_verdict"]) for layer in layers},
        "by_geometry_and_noise": {f"{g}|{nz}": {"reference_correct": sum(1 for k in found if k[3] == g and k[4] == nz),
                                                **{layer: sum(1 for k in found if k[3] == g and k[4] == nz and arm_x[k][f"{layer}_verdict"] == ref[k]["exp1010_verdict"]) for layer in layers}}
                                  for g in sorted({k[3] for k in found}) for nz in sorted({k[4] for k in found})},
        "correct_decisions_on_the_same_scenes_and_proposals": {"rows": len(l2a_rows), **{layer: sum(1 for r in l2a_rows if _ok(r, f"{layer}_verdict")) for layer in layers}},
    }
    return out


def part_trend_intercept(trend: dict[str, Any]) -> dict[str, Any]:
    """The INTERCEPT of the station-pair lag line of `n9_posthoc_station_pair_lag_trend.json` (worlds of Run C, seen): the lag at zero separation.

    That file reports the trend share.  This reads the other coefficient of the same line from its entries: what the line
    says the displacement is once the part that grows with the separation is taken out.  One voxel is the scope of the gate."""
    ents = [e for e in trend["entries"] if e["trend"].get("defined")]
    out: dict[str, Any] = {"unit_materials_with_a_line": len(ents), "unit_materials_without": len(trend["entries"]) - len(ents)}
    obl = [e for e in ents if e["group"] == "oblique shared structure"]
    big = [e for e in obl if abs(e["trend"]["intercept_d_um"]) >= e["pitch_um"]]
    out["oblique_shared_structure"] = {
        "unit_materials": len(obl), "units": len({(e["world"], e["family"]) for e in obl}), "intercept_um": _q(e["trend"]["intercept_d_um"] for e in obl), "abs_intercept_vx": _q(abs(e["trend"]["intercept_d_um"]) / e["pitch_um"] for e in obl),
        "abs_intercept_of_one_voxel_or_more": len(big), "units_with_one": len({(e["world"], e["family"]) for e in big}),
        "listed": [{"world": e["world"], "family": e["family"][:2], "pitch_um": e["pitch_um"], "material": e["material"], "intercept_um": e["trend"]["intercept_d_um"], "slope_um_per_vx": e["trend"]["slope_s_um_per_vx"],
                    "a_pair_on_the_search_boundary": any(p["on_search_boundary"] for p in e["pairs"]), "lowest_pair_correlation": round(min(p["corr"] for p in e["pairs"]), 3)} for e in big],
        "by_share": {sh: {"unit_materials": len(s_), "abs_intercept_vx": _q(abs(e["trend"]["intercept_d_um"]) / e["pitch_um"] for e in s_), "one_voxel_or_more": sum(1 for e in s_ if abs(e["trend"]["intercept_d_um"]) >= e["pitch_um"])}
                     for sh in ("common80", "common50") for s_ in [[e for e in obl if sh in e["material"]]]},
    }
    real = [e for e in ents if e["group"] == "real sheet displacement"]
    out["real_sheet_displacement"] = {
        "unit_materials": len(real), "intercept_minus_true_shift_um": _q(e["trend"]["intercept_d_um"] - e["true_shift_um"] for e in real),
        "by_material": {m: _q(e["trend"]["intercept_d_um"] - e["true_shift_um"] for e in real if e["material"] == m) for m in sorted({e["material"] for e in real})},
        "intercept_under_one_voxel": sum(1 for e in real if abs(e["trend"]["intercept_d_um"]) < e["pitch_um"]), "abs_error_above_3um": sum(1 for e in real if abs(e["trend"]["intercept_d_um"] - e["true_shift_um"]) > 3.0),
        "fitted_slope_um_per_vx": _q(e["trend"]["slope_s_um_per_vx"] for e in real),
    }
    mix = [e for e in ents if e["group"].startswith("mixture")]
    out["mixture_oblique_beside_a_real_18um_shift"] = {m: {"unit_materials": sum(1 for e in mix if e["material"] == m), "intercept_um": _q(e["trend"]["intercept_d_um"] for e in mix if e["material"] == m),
                                                           "intercept_within_3um_of_18": sum(1 for e in mix if e["material"] == m and abs(e["trend"]["intercept_d_um"] - 18.0) <= 3.0)} for m in sorted({e["material"] for e in mix})}
    return out


def part_tilt_intercept(doc: dict[str, Any]) -> dict[str, Any]:
    """The station-pair line of `n9_posthoc_tilt_station_pair_intercept.json` (worlds of Probe T, seen), pooled over the three tilt directions.

    That file reports each direction and slope.  This pools the directions, and adds the two counts a reader would ask for: how
    often the lag at zero separation is under one voxel (the scope of the gate of Note 008) on a real 18 um shift, and how often
    it is more than 3 um from the shift."""
    ents = doc["entries"]
    shift = float(doc["real_shift_um"])

    def block(es: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "unit_materials": len(es), "units": len({(e["world"], e["family"]) for e in es}), "any_pair_on_the_search_boundary": sum(1 for e in es if e["any_pair_on_the_search_boundary"]),
            "d_along_the_shift_um": _q(e["d_along_the_shift_um"] for e in es), "d_across_the_shift_um": _q(e["d_across_the_shift_um"] for e in es), "d_minus_the_shift_size_um": _q(e["d_error_um"] for e in es),
            "d_more_than_3um_from_the_shift": sum(1 for e in es if e["d_error_um"] > 3.0), "d_under_one_voxel": sum(1 for e in es if e["d_norm_um"] < e["pitch_um"]), "d_norm_vx": _q(e["d_norm_um"] / e["pitch_um"] for e in es),
            "g_along_the_tilt_um_per_vx": _q(e["g_along_the_tilt_um_per_vx"] for e in es if e.get("g_along_the_tilt_um_per_vx") is not None), "g_norm_um_per_vx": _q(e["g_norm_um_per_vx"] for e in es),
            "outermost_pair_alone_error_against_the_shift_um": _q(e["outermost_lag_error_against_the_shift_um"] for e in es), "largest_residual_of_the_line_um": _q(e["largest_residual_of_the_line_um"] for e in es),
            "lowest_pair_correlation": _q(min(p["corr"] for p in e["pairs"]) for e in es),
        }

    tilted = [e for e in ents if e["tilt_direction"] != "none"]
    out: dict[str, Any] = {"real_shift_um": shift, "no_tilt": block([e for e in ents if e["tilt_direction"] == "none"]), "all_tilted": block(tilted),
                           "by_slope_um_per_vx_pooled_over_directions": {str(s): block([e for e in tilted if float(e["tilt_slope_um_per_vx"]) == s]) for s in sorted({float(e["tilt_slope_um_per_vx"]) for e in tilted})},
                           "by_direction_pooled_over_slopes": {d: block([e for e in tilted if e["tilt_direction"] == d]) for d in sorted({e["tilt_direction"] for e in tilted})}}
    worst = sorted(tilted, key=lambda e: -e["d_error_um"])[:5]
    out["the_five_largest_d_errors"] = [{"world": e["world"], "family": e["family"][:2], "pitch_um": e["pitch_um"], "material": e["material"], "d_error_um": e["d_error_um"], "d_along_the_shift_um": e["d_along_the_shift_um"],
                                         "lowest_pair_correlation": round(min(p["corr"] for p in e["pairs"]), 3)} for e in worst]
    return out


def part_design_replay(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Recounts on the design replay (worlds seen before the guard was frozen): how often a reduced run fits another width."""
    def differs(r: dict[str, str], k: int) -> bool:
        a, b = _f(r, "w_hat"), _f(r, f"drop{k}_w_hat")
        return bool(a is not None and b is not None and a != b)

    def block(sel: list[dict[str, str]]) -> dict[str, Any]:
        return {"rows": len(sel), "one_station_fewer_fits_another_width": sum(1 for r in sel if differs(r, 1)), "two_stations_fewer_fits_another_width": sum(1 for r in sel if differs(r, 2)),
                "either": sum(1 for r in sel if differs(r, 1) or differs(r, 2)), "reduced_width_missing_one|two": [sum(1 for r in sel if _f(r, "drop1_w_hat") is None), sum(1 for r in sel if _f(r, "drop2_w_hat") is None)]}

    obl = [r for r in rows if r["truth_class"] == "NO_CORRESPONDENCE" and r["exp1010_psdfb_verdict"] in DEC]
    ctl = [r for r in rows if r["truth_class"] in ("CORRECT", "WRONG") and _ok(r, "x11g_verdict")]
    return {"oblique_rows_exp1010_decided": block(obl), "real_18um_shift_correct_decisions_of_the_gated_arm": block(ctl)}


def part_dev12_erratum(rows: list[dict[str, str]]) -> dict[str, Any]:
    """The station counterfactual of Note 007 (`dev12`, frozen rows, read-only) with the recorded station depths read correctly.

    `nu_outer_means_vx` is the half-separation between the two stations of a pair (`compute_common_normal_dual_endpoint_nu`),
    so the total separation is `2 nu`.  The `predicted_weighted_span_vx` column of those rows was computed by the frozen
    `dev12` script with `0.85 + 2 nu` and a logistic at `0.425 + nu`: the surface separation counted twice."""
    out: dict[str, Any] = {}
    for mat in sorted({r["material"] for r in rows if r["material"].startswith("oblique_")}):
        for k in ("1", "2", "3"):
            sel = [r for r in rows if r["material"] == mat and r["extra_outer_stations"] == k and _f(r, "anchor_median_total_shift_um") is not None and r.get("nu_outer_means_vx") and _f(r, "w_hat")]
            if not sel:
                continue
            slope = float(sel[0]["slope_um_per_vx"])
            meas = [_f(r, "anchor_median_total_shift_um") / slope for r in sel]
            new = [A.plain_logistic_span([float(x) for x in r["nu_outer_means_vx"].split("|")], float(r["w_hat"])) for r in sel]
            out[f"{mat}|extra_outer_stations_{k}"] = {
                "rows": len(sel), "median_fitted_displacement_um": round(float(np.median([_f(r, "anchor_median_total_shift_um") for r in sel])), 2),
                "measured_displacement_per_unit_drift_vx": _q(meas), "span_as_printed_in_the_frozen_rows_vx": _q(_f(r, "predicted_weighted_span_vx") for r in sel),
                "span_with_the_depths_read_correctly_vx": _q(new), "measured_over_corrected_span": _q(m / n for m, n in zip(meas, new) if n),
                "widths_fitted": dict(Counter(r["w_hat"] for r in sel))}
    return out


def main() -> int:
    G.assert_governed_runtime()
    doc: dict[str, Any] = {
        "what": "descriptive tabulations written after the designs were frozen and read after the batteries ran; nothing here is a bar or was pre-registered",
        "module_sha256": {"n9_posthoc_tabulations.py": G.sha256_file(Path(__file__)), "gaal12_arm.py": G.sha256_file(HERE / "gaal12_arm.py")},
    }
    parts: tuple[tuple[str, str, Callable[[list[dict[str, str]]], dict[str, Any]]], ...] = (
        ("C_span_guard_confirmation", "n9_span_guard_confirmation_rows.csv", part_c),
        ("E_span_guard_v2_confirmation", "n9_span_guard_v2_confirmation_rows.csv", part_e),
        ("T_tilted_normal_probe", "n9_tilted_normal_probe_rows.csv", part_t),
        ("A_lifting_bar", "n9_lifting_bar_rows.csv", part_a),
        ("B_rehearsal_committed_builder", "n9_rehearsal_committed_builder_rows.csv", part_b),
        ("D_ribbed_alias_probe", "n9_ribbed_alias_probe_rows.csv", part_d),
        ("X_second_design_on_the_rehearsal_scenes_seen", "n9_posthoc_x13_on_rehearsal_scenes_rows.csv", part_x13_rehearsal),
        ("design_replay_dev10_worlds_seen_before_the_freeze", "n9_guard_design_replay_partA_rows.csv", part_design_replay),
    )
    d12 = HERE.parent / "pinned_rerun" / "dev12_station_span_counterfactual_rows.csv"
    if d12.exists():
        with open(d12, newline="", encoding="utf-8") as fh:
            doc["erratum_dev12_span_of_the_stencil"] = {"rows_file": "../pinned_rerun/" + d12.name, "rows_file_sha256": G.sha256_file(d12), **part_dev12_erratum(list(csv.DictReader(fh)))}
    for key, name, fn in parts:
        rows = _load(name)
        if rows is None:
            doc[key] = {"rows_file_present": False}
            continue
        doc[key] = {"rows_file": name, "rows_file_sha256": G.sha256_file(HERE / name), **fn(rows)}
    tj = HERE / "n9_posthoc_station_pair_lag_trend.json"
    doc["station_pair_line_intercept_on_the_worlds_of_run_c"] = ({"file": tj.name, "file_sha256": G.sha256_file(tj), **part_trend_intercept(json.loads(tj.read_text(encoding="utf-8")))} if tj.exists() else {"file_present": False})
    pj = HERE / "n9_posthoc_tilt_station_pair_intercept.json"
    doc["station_pair_line_on_the_worlds_of_probe_t"] = ({"file": pj.name, "file_sha256": G.sha256_file(pj), **part_tilt_intercept(json.loads(pj.read_text(encoding="utf-8")))} if pj.exists() else {"file_present": False})
    rc, re_ = _load("n9_span_guard_confirmation_rows.csv"), _load("n9_span_guard_v2_confirmation_rows.csv")
    doc["C_and_E_pooled_two_draws_of_one_design"] = {"both_row_files_present": False} if (rc is None or re_ is None) else {"both_row_files_present": True, **pooled_c_and_e(rc, re_)}
    xname = "n9_posthoc_x13_on_lifting_worlds_rows.csv"
    ra, rx = _load("n9_lifting_bar_rows.csv"), _load(xname)
    doc["X_second_design_on_the_worlds_of_run_a_seen"] = ({"both_row_files_present": False} if (ra is None or rx is None)
                                                         else {"both_row_files_present": True, "rows_file": xname, "rows_file_sha256": G.sha256_file(HERE / xname), **part_x13_lifting(ra, rx)})
    sha = G.write_json(OUT, doc)
    print(json.dumps(doc, indent=1)[:200000])
    print(OUT.name, "sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
