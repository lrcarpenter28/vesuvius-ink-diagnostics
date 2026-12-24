"""The endpoints of the batteries that were added during the pinned rerun, read from their own summaries (`0.00 CU`).

`pinned_scorecard.py` scores the bars of Note 006 on both sets of worlds.  The batteries listed here have no
stand-in counterpart: they were designed after the rerun showed failures the stand-in had hidden.  Each endpoint
was written into a design-freeze file (dev10, dev11, dev13, dev14, dev15) or into the script (dev12) before its rows
existed, and each is scored by its own frozen script.  This file copies the verdicts out of those summaries so
that the scorecard of the written return is produced by a script.  It re-scores nothing and draws nothing.

Kinds: a `bar` is a pass condition for the method; a `prediction` is an expectation with no pass or fail
attached to the method; `no bar` is a count reported for information.

Output: `pinned_new_endpoints.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent


def js(name: str) -> Optional[dict[str, Any]]:
    p = HERE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def sha(name: str) -> Optional[str]:
    p = HERE / name
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main() -> None:
    rows: list[dict[str, Any]] = []

    def add(battery: str, namespace: Any, units: Any, eid: str, kind: str, text: str, value: Any, met: Optional[bool]) -> None:
        rows.append({"battery": battery, "namespace": namespace, "units": units, "endpoint": eid, "kind": kind, "as_written": text, "value": value, "met": met})

    d = js("dev10_oblique_structure_pinned_summary.json")
    if d:
        ns, n = d["seed_policy"]["namespace"], d["n_units_world_x_family"]
        o1, o2, o4 = d["O1_replication_exp1010_at_slope_3"], d["O2_repaired_arm_on_the_oblique_material"], d["O4_positive_control_known_shift"]
        add("dev10 oblique shared structure", ns, n, "O1", "prediction", "exp1010 makes a false decision at slope 3 in at least one unit",
            {"units": o1["units_with_any_false_decision"], "of": o1["of"], "rows": o1["false_decision_rows"]}, o1["prediction_at_least_one_unit_met"])
        add("dev10 oblique shared structure", ns, n, "O2", "bar", "zero units with a false decision by the repaired arm on the oblique material",
            {"units": o2["units_with_any_false_decision"], "of": o2["of"], "rows": o2["false_decision_rows"],
             "exp1010_units": o2["exp1010_units_with_any_false_decision"], "exp1010_rows": o2["exp1010_false_decision_rows"]}, o2["bar_zero_met"])
        add("dev10 oblique shared structure", ns, n, "O4", "bar", "no wrong-sign decision on the known 18 um shift, either arm",
            {"exp1010_decisions": o4["exp1010"]["decisions"], "exp1010_wrong_sign": o4["exp1010"]["wrong_sign"],
             "repaired_arm_decisions": o4["exp1011_shadow"]["decisions"], "repaired_arm_wrong_sign": o4["exp1011_shadow"]["wrong_sign"]}, o4["bar_zero_wrong_sign_met"])

    d = js("dev11_unrelated_sheets_pinned_summary.json")
    if d:
        ns, n = d["seed_policy"]["namespace"], d["n_units_world_x_family"]
        u1, u2 = d["U1_replication_exp1010"], d["U2_repaired_arm_on_unrelated_sheets"]
        add("dev11 unrelated sheets", ns, n, "U1", "prediction", "exp1010 makes a false decision in at least one unit",
            {"units": u1["units_with_any_false_decision"], "of": u1["of"], "rows": u1["false_decision_rows"], "upper95": u1["unit_rate_upper95_clopper_pearson"]}, u1["prediction_at_least_one_unit_met"])
        add("dev11 unrelated sheets", ns, n, "U2", "bar", "zero units with a false decision by the repaired arm",
            {"units": u2["units_with_any_false_decision"], "of": u2["of"], "rows": u2["false_decision_rows"], "upper95": u2["unit_rate_upper95_clopper_pearson"]}, u2["bar_zero_met"])

    d = js("dev12_station_span_counterfactual_summary.json")
    if d:
        p1, p2 = d["P1_oblique_smaller_with_fewer_stations"], d["P2_known_shift_unchanged"]
        add("dev12 station counterfactual (replay of four dev10 units)", d["seed_policy"]["namespace"], len(d["units"]), "P1", "prediction",
            d["prediction"]["P1"], {"pairs_in_the_predicted_direction": p1["pairs_in_the_predicted_direction"], "of": p1["pairs_compared"]}, p1["met"])
        add("dev12 station counterfactual (replay of four dev10 units)", d["seed_policy"]["namespace"], len(d["units"]), "P2", "prediction",
            d["prediction"]["P2"], {"largest_difference_um": p2["largest_difference_um"], "pairs_compared": p2["pairs_compared"]}, p2["met"])

    d = js("dev13_mixture_pinned_summary.json")
    if d:
        ns, n = d["seed_policy"]["namespace"], d["n_units_world_x_family"]
        m1, m2, m3 = d["M1_replication_exp1010"], d["M2_repaired_arm_on_mixtures"], d["M3_cost_of_the_repaired_arm"]
        add("dev13 shift beside a static common field", ns, n, "M1", "prediction", "exp1010 makes a false decision in at least one unit",
            {"units": m1["units_with_any_false_decision"], "of": m1["of"], "rows": m1["false_decision_rows"], "upper95": m1["unit_rate_upper95_clopper_pearson"]}, m1["prediction_at_least_one_unit_met"])
        add("dev13 shift beside a static common field", ns, n, "M2", "bar", "zero units with a false decision by the repaired arm",
            {"units": m2["units_with_any_false_decision"], "of": m2["of"], "rows": m2["false_decision_rows"], "upper95": m2["unit_rate_upper95_clopper_pearson"]}, m2["bar_zero_met"])
        cost = {"exp1010_correct_decisions": m3["exp1010_correct_decisions"], "kept_by_the_repaired_arm": m3["kept_by_the_repaired_arm"], "share_kept": m3["share_kept"],
                "share_kept_by_common_share": m3["share_kept_by_common_share"]}
        add("dev13 shift beside a static common field", ns, n, "M3a", "prediction", "the repaired arm keeps less than 0.90 of the correct decisions of exp1010 (pooled)", cost, m3["prediction_a_below_the_dev02_bar_0p90_met"])
        add("dev13 shift beside a static common field", ns, n, "M3b", "prediction", "that share lies between 0.50 and 0.75", cost, m3["prediction_b_between_0p50_and_0p75_met"])
        add("dev13 shift beside a static common field", ns, n, "M3c", "prediction", "that share falls as the static common share rises from 0.2 to 0.35 to 0.5", cost, m3["prediction_c_share_falls_with_the_common_share_met"])

    d = js("dev14_other_families_pinned_summary.json")
    if d:
        ns, n = d["seed_policy"]["namespace"], d["n_units_world_x_family"]
        for fam, r in d["N1_exp1010"].items():
            add("dev14 the two unused verifier families", ns, n, f"N1 {fam}", "no bar", "units with any false decision by exp1010, on unrelated sheets and on the known shift",
                {"units": r["units_with_any_false_decision"], "of": r["of_units"], "on_unrelated_sheets": r["on_unrelated_sheets"], "on_the_known_shift": r["on_the_known_shift"], "rows": r["false_decision_rows"]}, None)
        for fam, r in d["N2_repaired_arm_bar_zero"].items():
            add("dev14 the two unused verifier families", ns, n, f"N2 {fam}", "bar", "zero units with a false decision by the repaired arm on this family",
                {"units": r["units_with_any_false_decision"], "of": r["of_units"], "rows": r["false_decision_rows"], "upper95": r["unit_rate_upper95_clopper_pearson"]}, r["bar_zero_met"])
        for fam, r in d["N3_yield_on_the_known_shift"].items():
            add("dev14 the two unused verifier families", ns, n, f"N3 {fam}", "no bar", "share of known-shift rows with a signed decision, per arm",
                {"rows": r["rows"], "exp1010_decisions": r["exp1010"]["signed_decisions"], "exp1010_correct": r["exp1010"]["correct_decisions"], "exp1010_units_with_any_decision": r["exp1010"]["units_with_any_decision"],
                 "repaired_arm_decisions": r["exp1011_shadow"]["signed_decisions"], "repaired_arm_correct": r["exp1011_shadow"]["correct_decisions"]}, None)
        for fam, r in d["by_family"].items():
            k = next((m for m in r if isinstance(r[m], dict) and m.startswith("known_shift")), None)
            if k is None:
                continue
            ks = r[k]
            add("dev14 the two unused verifier families", ns, n, f"N4 {fam}", "no bar", "fitted displacement against the true 18 um; interval coverage on decided rows",
                {"fitted_um": ks.get("N4_fitted_displacement_um_on_rows_with_an_anchor_fit"), "rows_fitted_outside_12_to_24_um": ks.get("N4_rows_fitted_outside_12_to_24_um"),
                 "exp1010_interval": ks["exp1010"].get("N4_interval_on_decided_rows"), "repaired_arm_interval": ks["exp1011_shadow"].get("N4_interval_on_decided_rows")}, None)
        add("dev14 the two unused verifier families", ns, n, "N5", "no bar", "rows on which the frozen evaluator itself raised (detail in pinned_dev14_tabulation.json)", d.get("exceptions"), None)

    d = js("dev15_weak_texture_pinned_summary.json")
    if d:
        ns, n, b = d["seed_policy"]["namespace"], d["n_units"], "dev15 the faint family at the benchmark's contrast and noise"
        w1, w2, w3 = d["W1_exp1010_no_bar"], d["W2_repaired_arm_bar_zero"], d["W3_yield_on_the_known_shift"]
        add(b, ns, n, "W1", "no bar", "units with any false decision by exp1010, on unrelated sheets and on the known shift",
            {"units": w1["units_with_any_false_decision"], "of": w1["of_units"], "on_unrelated_sheets": w1["on_unrelated_sheets"], "on_the_known_shift": w1["on_the_known_shift"], "rows": w1["false_decision_rows"]}, None)
        add(b, ns, n, "W2", "bar", "zero units with a false decision by the repaired arm",
            {"units": w2["units_with_any_false_decision"], "of": w2["of_units"], "rows": w2["false_decision_rows"], "upper95": w2["unit_rate_upper95_clopper_pearson"]}, w2["bar_zero_met"])
        add(b, ns, n, "W3", "no bar", "share of known-shift rows with a signed decision, per arm; beside dev14 at full contrast",
            {"rows": w3["rows"], "exp1010_decisions": w3["exp1010"]["signed_decisions"], "repaired_arm_decisions": w3["exp1011_shadow"]["signed_decisions"], "dev14_at_full_contrast": w3["dev14_same_family_at_full_contrast"]}, None)
        add(b, ns, n, "W4", "no bar", "fitted displacement and interval coverage on the known shift", {"rows_reaching_the_anchor": d["W4_fit_and_interval"]["rows_reaching_the_anchor"]}, None)
        add(b, ns, n, "W5", "no bar", "rows on which the frozen evaluator itself raised", d["W5_exceptions"], None)
        g = d["W6_gates_on_the_unrelated_sheets"]
        add(b, ns, n, "W6", "no bar", "gates on the unrelated sheets", {"rows": g["rows"], "rows_with_an_operator_null_p_value": g["rows_with_an_operator_null_p_value"], "rows_reaching_the_anchor": g["rows_reaching_the_anchor"], "exp1010_reasons": g["exp1010_reasons"]}, None)

    bars = [r for r in rows if r["kind"] == "bar"]
    preds = [r for r in rows if r["kind"] == "prediction"]
    out = {
        "what": "endpoints of the batteries added during the pinned rerun, copied from their own summaries; nothing is re-scored here",
        "inputs_sha256": {n: sha(n) for n in ("dev10_oblique_structure_pinned_summary.json", "dev11_unrelated_sheets_pinned_summary.json", "dev12_station_span_counterfactual_summary.json",
                                              "dev13_mixture_pinned_summary.json", "dev14_other_families_pinned_summary.json", "dev15_weak_texture_pinned_summary.json")},
        "endpoints": rows,
        "bars": {"n": len(bars), "met": sum(1 for r in bars if r["met"] is True), "not_met": [f"{r['battery']} {r['endpoint']}" for r in bars if r["met"] is False]},
        "predictions": {"n": len(preds), "met": sum(1 for r in preds if r["met"] is True), "not_met": [f"{r['battery']} {r['endpoint']}" for r in preds if r["met"] is False]},
    }
    op = HERE / "pinned_new_endpoints.json"
    op.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for r in rows:
        print(f"{r['battery'][:44]:44s} {r['endpoint']:24s} {r['kind']:10s} met={r['met']!s:5s} {json.dumps(r['value'])[:170]}")
    print("bars", out["bars"]); print("predictions", out["predictions"])
    print(op.name, "sha256", hashlib.sha256(op.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
