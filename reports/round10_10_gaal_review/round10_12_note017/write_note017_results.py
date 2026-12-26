"""Lays the figures of the result files of the Note 017 work out as tables: `NOTE017_RESULTS.md`.

It computes nothing of its own beyond a fraction from two counts (three places, half rounded up) and the sum of a row.
Every table has a name; `note017_build.py` puts the tables that Note 017 quotes into the note by name, so that a figure of
the note is the figure of a result file by construction.

    python -B -W error::RuntimeWarning write_note017_results.py
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

HERE = Path(__file__).resolve().parent
OUT = HERE / "NOTE017_RESULTS.md"
COMBO_KEYS = ("on_centres A_to_B", "on_centres B_to_A", "half_way A_to_B", "half_way B_to_A")
COMBO_HEAD = ["on centres, `A_to_B`", "on centres, `B_to_A`", "half way, `A_to_B`", "half way, `B_to_A`"]
LAYER_NAMES = {"baseline_exp1010": "`exp1010` on the frozen noise estimate (descriptive)", "exp1010_psdfb": "reference (`exp1010` with the routing)", "x11": "`x11`", "x11g": "`x11g`", "x13c": "`x13c`",
               "x13c_oneratio": "one-ratio shadow"}
KIND_NAMES = {"K0_unrelated": "K0 unrelated sheets", "K1_oblique_alone": "K1 oblique structure alone", "K2_shift_alone": "K2 real shift alone", "K3_shift_beside_static_common": "K3 shift beside static common 0.35",
              "K4_shift_on_oblique": "K4 shift on oblique structure", "K5_tilted_shift": "K5 tilted shift", "K6_static_common_alone": "K6 static common alone"}
FAMILY_NAMES = {"all_shares": "all shares", "shares_0p50_to_0p80": "shares 0.50 to 0.80"}
FAMILY_K1 = {"all_shares": "K1_all_shares", "shares_0p50_to_0p80": "K1_shares_0p50_to_0p80"}
PITCH = {"8.64": "8.640 µm", "9.362": "9.362 µm"}
LEVEL_ORDER = {"0.9": 0, "0.95": 1, "0.99": 2, "0.995": 3, "0.999": 4, "1.0": 5, "fixed": 6}


def load(name: str) -> Any:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def q(x: Any, places: int) -> str:
    """A number at a fixed number of decimals, half rounded up."""
    if x is None:
        return "n/a"
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def frac(k: int, n: int) -> str:
    if not n:
        return "n/a"
    return str((Decimal(int(k)) / Decimal(int(n))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def kn(k: int, n: int) -> str:
    return f"{int(k):,} of {int(n):,}"


def knf(k: int, n: int) -> str:
    return f"{int(k):,} of {int(n):,} = {frac(k, n)}"


def cell(x: Any) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x).replace("|", ", ")


def table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        assert len(r) == len(header), (header, r)
        out.append("| " + " | ".join(cell(c) for c in r) + " |")
    return out


def four(v: Sequence[Any], f: Callable[[Any], str] = cell) -> list[str]:
    assert len(v) == 4, v
    return [f(x) for x in v]


PRETTY = (("chart_samples_on_voxel_centres", "on centres"), ("chart_samples_half_way_between_voxels", "half way"), ("correlated_gaussian_sigma_0p6_vx", "correlated noise"), ("along_opposing", "along, opposing"),
          ("A_to_B", "`A_to_B`"), ("B_to_A", "`B_to_A`"), ("F3_voronoi_cellular", "F3"), ("F4_bandpass_warped", "F4"), ("F6_low_snr_faint", "F6"), ("F5_periodic_ribbed", "F5"))


def pretty(g: Any) -> str:
    """A group label of a result file in the words of the note."""
    t = str(g)
    if t == "white" or t.endswith("|white"):
        t = t[:-5] + "white noise"
    for a, b in PRETTY:
        t = t.replace(a, b)
    return t.replace("|", ", ")


def level_text(t: dict[str, Any]) -> str:
    return "fixed" if t["level"] == "fixed" else repr(float(t["level"]))


def op_label(t: dict[str, Any]) -> str:
    code = t["candidate"].split("_")[0]
    return f"{code}, fixed cut" if t["level"] == "fixed" else f"{code} at level {level_text(t)}"


def cuts_text(t: dict[str, Any]) -> str:
    return "; ".join(f"{float(c):.4g}" for c in t["cuts"])


# --------------------------------------------------------------------------------------------------------- step 1 and step 2
def sync_tables() -> dict[str, list[str]]:
    g = load("n17_sync_gate.json")
    return {"sync_claims": table(["Claim of the sync and digest gate", "Holds"], [[c["claim"], c["ok"]] for c in g["claims"]])}


def audit_tables() -> dict[str, list[str]]:
    a, t, e, led, val = load("n17_d43_analysis.json"), load("n17_d43_tables.json"), load("n17_d43_expectations.json"), load("n17_d43_run_ledger.json"), load("n17_d43_validate.json")
    out: dict[str, list[str]] = {}
    held = dict(a["expectations_[id,holds]"])
    out["d43_expectations"] = table(["", "About", "Confidence I gave", "Outcome"], [[x["id"], x["about"], x["confidence"], "held" if held[x["id"]] else "**failed**"] for x in e["expectations"]])

    x1 = t["X1"]["reading"]
    out["d43_committed"] = table(["Reference layer, 64 parents, cells with chart B on the coarser grid"] + COMBO_HEAD + ["Equal to Note 016"], [
        ["rows signed"] + four(x1["signed"]["mine"]) + [x1["signed"]["equal"]],
        ["rows ending with the even-profile reason"] + four(x1["even_profile_reason"]["mine"]) + [x1["even_profile_reason"]["equal"]],
        ["rows ending with the odd-profile reason"] + four(x1["odd_profile_reason"]["mine"]) + [x1["odd_profile_reason"]["equal"]],
        ["cell 14, rows signed"] + four(x1["cell14_signed"]["mine"]) + [x1["cell14_signed"]["equal"]],
        ["cell 14, false `SUPPORT`s among them"] + four(x1["cell14_false_support_mine"]) + ["not given there"],
    ])
    m = t["cell14_means_of_row_columns_[mean,rows_with_a_value]"]
    out["d43_flat_columns"] = table(["Cell 14, 64 parents, mean of a row column"] + COMBO_HEAD, [
        ["`rho_hat`"] + [q(v[0], 4) for v in m["rho_hat"]], ["`p_out_op_null`"] + [q(v[0], 4) for v in m["p_out_op_null"]], ["`corr_peak`"] + [q(v[0], 4) for v in m["corr_peak"]],
        ["noise variance as committed over the calibrated one"] + [q(v[0], 4) for v in m["bg_var_committed_over_calibrated"]],
    ])
    eq = t["reference_at_equal_chart_pitch"]
    out["d43_equal_pitch"] = table(["Reference layer, 64 parents, cells at equal chart pitch"] + COMBO_HEAD, [
        ["rows"] + four(eq["rows"]), ["rows signed"] + four(eq["signed"]), ["rows ending with the even-profile reason"] + four(eq["even_profile_reason"]),
        ["of these, in white-noise worlds"] + four(t["reference_at_equal_chart_pitch_white_noise_only"]["even_profile_reason"]),
        ["share with the even-profile reason"] + [q(v, 4) for v in a["X9"]["share_of_rows_with_the_even_profile_reason"]],
    ])

    v = a["variance_of_the_smoothed_fields_over_what_the_code_assumes"]
    lat = a["lateral_length_the_evaluator_estimated"]
    rows = []
    for noise, label in (("white", "white"), ("correlated_gaussian_sigma_0p6_vx", "correlated")):
        for pitch in ("8.64", "9.362"):
            ents = [v[f"{noise}|{pitch}|{c}"] for c in COMBO_KEYS]
            rows.append([f"{label} noise, {PITCH[pitch]}: variance the smoothed even field has, over the code's (exact, median)"] + [q(x["exact_over_code_e_median"], 2) for x in ents])
            rows.append([f"{label} noise, {PITCH[pitch]}: the same, measured on the realised noise of the seen worlds (pooled)"] + [q(x["realised_over_code_e_pooled"], 2) for x in ents])
            rows.append([f"{label} noise, {PITCH[pitch]}: variance under the code's own noise model taken through the smoothing, over the exact one (median)"] + [q(x["smoothed_code_model_over_exact_e_median"], 2) for x in ents])
        ls = [lat[f"{noise}|{c}"] for c in COMBO_KEYS]
        rows.append([f"{label} noise: lateral correlation length the evaluator estimates, voxels (median)"] + [q(x["median_length_vx"], 2) for x in ls])
        rows.append([f"{label} noise: factor that length puts on the code's own covariance (median)"] + [q(x["code_sigma_over_code_sigma_at_length_zero_even_median"], 2) for x in ls])
    out["d43_variance"] = table(["Main calls of the 16 parents"] + COMBO_HEAD, rows)
    x2, x5 = a["X2"]["exact_over_code_even_field_median_by_combination_white"], a["X5"]["exact_over_code_even_field_median_by_combination_correlated"]
    rows = [["white noise: variance the smoothed even field has, over the code's diagonal (exact, median over both pitches)"] + [q(x2[c], 2) for c in COMBO_KEYS],
            ["correlated noise: the same"] + [q(x5[c], 2) for c in COMBO_KEYS]]
    for noise, label in (("white", "white"), ("correlated_gaussian_sigma_0p6_vx", "correlated")):
        ls = [lat[f"{noise}|{c}"] for c in COMBO_KEYS]
        rows.append([f"{label} noise: lateral correlation length the evaluator estimates, voxels (median)"] + [q(x["median_length_vx"], 2) for x in ls])
        rows.append([f"{label} noise: factor that length puts on the code's own covariance (median)"] + [q(x["code_sigma_over_code_sigma_at_length_zero_even_median"], 2) for x in ls])
    for noise, label in (("white", "white"), ("correlated_gaussian_sigma_0p6_vx", "correlated")):
        for pitch in ("8.64", "9.362"):
            ents = [v[f"{noise}|{pitch}|{c}"] for c in COMBO_KEYS]
            rows.append([f"{label} noise, {PITCH[pitch]}: the counterfactual covariance over the exact one (median)"] + [q(x["smoothed_code_model_over_exact_e_median"], 2) for x in ents])
    out["d43_variance_short"] = table(["Main calls of the 16 parents"] + COMBO_HEAD, rows)

    g = a["stage6_gate_under_the_three_covariances"]
    rows = []
    for noise, label in (("all", "all worlds"), ("white", "white noise"), ("correlated_gaussian_sigma_0p6_vx", "correlated noise")):
        s = g[noise]
        for cov, cname in (("code", "the code's"), ("smoothed", "smoothed fields, the code's noise model (the counterfactual)"), ("oracle", "smoothed fields, the law the noise was drawn from (no evaluator has it)")):
            rows.append([label, "share of main calls with `gof_even_joint` above 2.5", cname] + [q(x, 3) for x in s[f"share_gof_even_above_2p5_{cov}"]])
        for cov, cname in (("code", "the code's"), ("smoothed", "the counterfactual"), ("oracle", "the law of the noise")):
            rows.append([label, "share with `gof_odd_joint` above 2.5", cname] + [q(x, 3) for x in s[f"share_gof_odd_above_2p5_{cov}"]])
        for cov, cname in (("code", "the code's"), ("smoothed", "the counterfactual"), ("oracle", "the law of the noise")):
            rows.append([label, "the same statistic on the realised noise alone, even profile, median (1 when calibrated)", cname] + [q(x, 2) for x in s[f"median_noise_only_even_{cov}"]])
    out["d43_gate"] = table(["Worlds", "Quantity", "Covariance"] + COMBO_HEAD, rows)
    covs = (("code", "the code's"), ("smoothed", "the counterfactual"), ("oracle", "the law of the noise"))
    rows = [["all worlds: share of main calls with `gof_even_joint` above 2.5", cname] + [q(x, 3) for x in g["all"][f"share_gof_even_above_2p5_{cov}"]] for cov, cname in covs]
    rows += [["all worlds: share with `gof_odd_joint` above 2.5", cname] + [q(x, 3) for x in g["all"][f"share_gof_odd_above_2p5_{cov}"]] for cov, cname in covs]
    for noise, label in (("white", "white"), ("correlated_gaussian_sigma_0p6_vx", "correlated")):
        rows += [[f"{label} noise: the even statistic on the realised noise alone, median (1 when calibrated)", cname] + [q(x, 2) for x in g[noise][f"median_noise_only_even_{cov}"]] for cov, cname in covs]
    rows += [["correlated noise: share of main calls with `gof_even_joint` above 2.5", cname] + [q(x, 3) for x in g["correlated_gaussian_sigma_0p6_vx"][f"share_gof_even_above_2p5_{cov}"]] for cov, cname in covs]
    out["d43_gate_short"] = table(["Quantity", "Covariance"] + COMBO_HEAD, rows)

    nm = a["numerators_free_of_sigma_cells_2_3_10"]["all"]
    out["d43_numerators"] = table(["Cells 2, 3 and 10, stations weighted equally, median"] + COMBO_HEAD + ["Largest over smallest"], [
        ["mean square of the even residual"] + [q(x, 5) for x in nm["even_residual_mean_square_equal_weights"]["median"]] + [q(nm["even_residual_mean_square_equal_weights"]["largest_over_smallest_median"], 3)],
        ["mean square of the odd residual"] + [q(x, 5) for x in nm["odd_residual_mean_square_equal_weights"]["median"]] + [q(nm["odd_residual_mean_square_equal_weights"]["largest_over_smallest_median"], 3)],
    ])

    c14 = a["cell14"]
    rows = []
    for lay in ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio"):
        now, ch = c14[lay]["false_support_now"], c14[lay]["false_support_changed"]
        rows.append([LAYER_NAMES[lay], "as committed"] + four(now) + [sum(now)])
        rows.append([LAYER_NAMES[lay], "with the covariance of the smoothed fields"] + four(ch) + [sum(ch)])
    for noise, label in (("white", "reference, white-noise worlds"), ("correlated_gaussian_sigma_0p6_vx", "reference, correlated-noise worlds")):
        ent = c14[f"reference_false_support_{noise}"]
        rows.append([label, "as committed"] + four(ent["now"]) + [sum(ent["now"])])
        rows.append([label, "with the covariance of the smoothed fields"] + four(ent["changed"]) + [sum(ent["changed"])])
    out["d43_cell14"] = table(["False `SUPPORT`s on cell 14, 16 parents, 4,608 rows", "Covariance"] + COMBO_HEAD + ["All"], rows)
    sc = c14["false_support_by_scene"]
    out["d43_cell14_scenes"] = table(["Scene of cell 14", "Rows", "Reference, as committed", "Reference, changed", "`x13c`, as committed", "`x13c`, changed"],
                                     [[k, s["rows"], s["reference_now"], s["reference_changed"], s["x13c_now"], s["x13c_changed"]] for k, s in sc.items()])

    oc = a["cells_2_3_10_16_19"]
    rows = []
    for lay in ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio"):
        s = oc[lay]
        rows.append([LAYER_NAMES[lay], "as committed"] + four(s["support_of_correct_now_by_combination"]) + [s["support_of_correct_now"], s["false_decisions_now"]])
        rows.append([LAYER_NAMES[lay], "with the covariance of the smoothed fields"] + four(s["support_of_correct_changed_by_combination"]) + [s["support_of_correct_changed"], s["false_decisions_changed"]])
    out["d43_other_cells"] = table([f"`SUPPORT` of a `CORRECT` proposal, cells 2, 3, 10, 16, 19 ({oc['correct_rows']:,} such rows of {oc['rows']:,})", "Covariance"] + COMBO_HEAD + ["All", "False decisions"], rows)
    bc = oc["by_cell_x13c"]
    out["d43_other_cells_by_cell"] = table(["Cell", "Rows", "`CORRECT` rows", "`x13c` signs, as committed", "`x13c` signs, changed", "False, as committed", "False, changed"],
                                           [[k, s["rows"], s["correct_rows"], s["support_of_correct_now"], s["support_of_correct_changed"], s["false_now"], s["false_changed"]] for k, s in bc.items()])

    now, ch = a["all_sample_rows_by_layer_with_the_code_s_sigma"], a["all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields"]
    rows = []
    for lay in ("exp1010_psdfb", "x13c"):
        for what, label in (("signed", "rows signed"), ("even_profile_reason", "even-profile reason"), ("odd_profile_reason", "odd-profile reason")):
            rows.append([LAYER_NAMES[lay], label, "as committed"] + four(now[lay][what]) + [sum(now[lay][what])])
            rows.append([LAYER_NAMES[lay], label, "changed"] + four(ch[lay][what]) + [sum(ch[lay][what])])
    out["d43_all_rows"] = table([f"All {a['observations']:,} rows of the sample", "Count", "Covariance"] + COMBO_HEAD + ["All"], rows)
    asy = a["asymmetry_of_the_reference_[largest_over_smallest_of_the_four]"]
    out["d43_asymmetry"] = table(["Reference layer: largest over smallest of the four combinations", "As committed", "With the covariance of the smoothed fields"], [
        ["rows signed", q(asy["signed_now"], 3), q(asy["signed_changed"], 3)], ["even-profile reason", q(asy["even_profile_reason_now"], 3), q(asy["even_profile_reason_changed"], 3)],
        ["odd-profile reason", q(asy["odd_profile_reason_now"], 3), "none left at the lattice half way" if asy["odd_profile_reason_changed"] is None else q(asy["odd_profile_reason_changed"], 3)]])

    rs = a["regression_slots_of_decision_40"]
    out["d43_regression"] = table([f"False `SUPPORT`s in the two regression slots of Decision 40 ({rs['rows']} rows)", "As committed", "With the covariance of the smoothed fields"],
                                  [[LAYER_NAMES[lay], rs["false_support_now_by_layer"][lay], rs["false_support_changed_by_layer"][lay]] for lay in ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio")])
    cand = [r for r in rs["rows_signed_by_the_reference_or_the_candidate_before_or_after"] if "SUPPORT" in (r["x13c_now"], r["x13c_changed"])]
    out["d43_regression_rows"] = table(["Parent", "Observation", "Direction", "Share", "Slope", "Proposal", "`x13c`, as committed", "`x13c`, changed"],
                                       [[r["parent"], r["obs"], f"`{r['direction']}`", q(r["share"], 2), q(r["slope"], 1), f"`{r['proposal']}`", f"`{r['x13c_now']}`", f"`{r['x13c_changed']}`"] for r in cand])
    dg = led["digests_against_the_committed_rows"]
    out["d43_run"] = table(["The audit run", ""], [
        ["covariance put in", led["covariance_put_in"]], ["units", led["units"]], ["observations", led["observations"]], ["backend", ", ".join(led["resolved_backend"]) if isinstance(led["resolved_backend"], list) else led["resolved_backend"]],
        ["observations compared with their committed rows by digest", dg.get("rows_compared", dg.get("compared"))], ["of these, differing or missing", dg.get("rows_whose_digests_differ_or_are_missing", dg.get("differ"))],
        ["evaluations that raised", led["evaluations_that_raised"]], ["core-hours", q(led["core_seconds_units"] / 3600.0, 2)], ["hours of wall time", q(led["seconds_wall_of_this_invocation"] / 3600.0, 2)], ["workers", led["workers"]],
        ["clean", led["clean"]], ["validation before the run (four units, covariance unchanged): rows equal to the committed ones", f"{val['rows_against_the_committed_rows']['rows_compared'] - val['rows_against_the_committed_rows']['rows_whose_digests_differ_or_are_missing']} of {val['rows_against_the_committed_rows']['rows_compared']}"],
        ["validation: my copy of the Stage 6 arithmetic equal to the evaluator's to four decimals", kn(val["my_stage6_copy_against_the_evaluator"]["calls_equal_to_4_decimals_and_same_width"], val["my_stage6_copy_against_the_evaluator"]["calls_compared"])],
    ])
    return out


COV3 = (("as_committed", "as committed (the code's)"), ("counterfactual", "the counterfactual"), ("law_of_the_noise", "the law of the noise (no evaluator has it)"))


def audit_oracle_tables() -> dict[str, list[str]]:
    """Every layer of the arm on the audit's sample under three covariances (the addition to the audit of Decision 43)."""
    a, e = load("n17_d43_oracle_analysis.json"), load("n17_d43_oracle_expectations.json")
    out: dict[str, list[str]] = {}
    held = dict(a["expectations_[id,holds]"])
    out["d43o_expectations"] = table(["", "About", "Confidence I gave", "Outcome"], [[x["id"], x["about"], x["confidence"], "held" if held[x["id"]] else "**failed**"] for x in e["expectations"]])
    al = a["all_sample_rows_by_layer"]
    rows = []
    for lay in ("exp1010_psdfb", "x13c"):
        for what, label in (("signed", "rows signed"), ("even_profile_reason", "even-profile reason"), ("odd_profile_reason", "odd-profile reason"), ("common_texture_only_reason", "reason of common texture only")):
            for t, tname in COV3:
                rows.append([LAYER_NAMES[lay], label, tname] + four(al[lay][t][what]) + [sum(al[lay][t][what])])
    out["d43o_all_rows"] = table([f"All {a['observations']:,} rows of the sample", "Count", "Covariance"] + COMBO_HEAD + ["All"], rows)
    asy = a["asymmetry_of_the_reference_signed_[largest_over_smallest_of_the_four]"]
    out["d43o_asymmetry"] = table(["Reference layer, rows signed: largest over smallest of the four combinations"] + [tname for _, tname in COV3], [["all rows of the sample"] + [q(asy[t], 3) for t, _ in COV3]])
    c14 = a["cell14"]
    rows = []
    for lay in ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio"):
        for t, tname in COV3:
            rows.append([LAYER_NAMES[lay], tname] + four(c14[lay][t]) + [sum(c14[lay][t])])
    for noise, label in (("white", "reference, white-noise worlds"), ("correlated_gaussian_sigma_0p6_vx", "reference, correlated-noise worlds")):
        for t, tname in COV3:
            rows.append([label, tname] + four(c14[f"reference_{noise}"][t]) + [sum(c14[f"reference_{noise}"][t])])
    out["d43o_cell14"] = table([f"False `SUPPORT`s on cell 14, 16 parents, {sum(c14['rows_per_combination']):,} rows", "Covariance"] + COMBO_HEAD + ["All"], rows)
    out["d43o_cell14_scenes"] = table(["Scene of cell 14", "Rows"] + [f"Reference, {tname}" for _, tname in COV3] + [f"`x13c`, {tname}" for _, tname in COV3],
                                      [[k, v["rows"]] + [v[f"reference_{t}"] for t, _ in COV3] + [v[f"x13c_{t}"] for t, _ in COV3] for k, v in c14["false_support_by_scene"].items()])
    oc = a["cells_2_3_10_16_19"]
    rows = []
    for lay in ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio"):
        for t, tname in COV3:
            v = oc[lay][t]
            rows.append([LAYER_NAMES[lay], tname] + four(v["support_of_correct"]) + [sum(v["support_of_correct"]), v["false_decisions"]])
    out["d43o_other_cells"] = table([f"`SUPPORT` of a `CORRECT` proposal, cells 2, 3, 10, 16, 19 ({oc['correct_rows']:,} such rows of {oc['rows']:,})", "Covariance"] + COMBO_HEAD + ["All", "False decisions"], rows)
    out["d43o_other_cells_by_cell"] = table(["Cell", "`CORRECT` rows"] + [f"`x13c` signs, {tname}" for _, tname in COV3], [[k, v["correct_rows"]] + [v[t] for t, _ in COV3] for k, v in oc["x13c_by_cell"].items()])
    rs = a["regression_slots_of_decision_40"]
    out["d43o_regression"] = table([f"False `SUPPORT`s in the two regression slots of Decision 40 ({rs['rows']} rows)"] + [tname for _, tname in COV3],
                                   [[LAYER_NAMES[lay]] + [rs["false_support_by_layer"][lay][t] for t, _ in COV3] for lay in ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio")])
    cand = [r for r in rs["rows_signed_by_the_reference_or_by_x13c_under_any_of_the_three"] if "SUPPORT" in [r[f"x13c_{t}"] for t, _ in COV3]]
    out["d43o_regression_rows"] = table(["Parent", "Observation", "Direction", "Share", "Slope", "Proposal"] + [f"`x13c`, {tname}" for _, tname in COV3],
                                        [[r["parent"], r["obs"], f"`{r['direction']}`", q(r["share"], 2), q(r["slope"], 1), f"`{r['proposal']}`"] + [f"`{r[f'x13c_{t}']}`" for t, _ in COV3] for r in cand])
    run = a["run_under_the_law_of_the_noise"]
    out["d43o_run"] = table(["The run under the law of the noise", ""], [
        ["units", run["units"]], ["observations", run["observations"]], ["backend", ", ".join(run["resolved_backend"])], ["observations whose digests differ from the committed rows", a["rows_whose_digests_differ_from_the_committed_rows"]],
        ["evaluations that raised", run["evaluations_that_raised"]], ["core-hours", q(run["core_seconds_units"] / 3600.0, 2)], ["hours of wall time", q(run["seconds_wall_of_this_invocation"] / 3600.0, 2)], ["workers", run["workers"]],
        ["clean", run["clean"]], ["expectations written", a["expectations_written_utc"]], ["run ledger written", run["written_utc"]]])
    if (HERE / "n17_d43_oracle_width.json").exists():
        out.update(audit_oracle_width_tables())
    return out


def audit_oracle_width_tables() -> dict[str, list[str]]:
    """POST HOC, after the reading of the run under the law of the noise: the span of the admissible widths, and where three counts change between two covariances."""
    w = load("n17_d43_oracle_width.json")
    out: dict[str, list[str]] = {}
    rows, short = [], []
    for name, v in w["span_of_the_admissible_widths_by_noise_model_and_lattice_position"].items():
        nwe, nwe_old = v["law_of_the_noise_against_the_counterfactual_[narrower,equal,wider]"], v["law_of_the_noise_against_as_committed_[narrower,equal,wider]"]
        rows.append([name, v["rows"]] + [q(v["median_span_vx"][t], 2) for t, _ in COV3] + [q(v["mean_span_vx"][t], 2) for t, _ in COV3] + list(nwe) + list(nwe_old))
        short.append([name, v["rows"]] + [q(v["mean_span_vx"][t], 2) for t, _ in COV3] + [nwe_old[2], nwe[0], nwe[2]])
    out["d43o_width"] = table(["Reference layer: span of the admissible widths of the profile, voxels (POST HOC)", "Rows"] + [f"Median, {tname}" for _, tname in COV3] + [f"Mean, {tname}" for _, tname in COV3]
                              + ["Under the law of the noise against the counterfactual: narrower", "equal", "wider", "Against as committed: narrower", "equal", "wider"], rows)
    out["d43o_width_short"] = table(["Span of the admissible widths of the profile, voxels (POST HOC)", "Rows", "Mean, as committed", "Mean, the counterfactual", "Mean, the law of the noise",
                                     "Rows whose span under the law of the noise is wider than as committed", "narrower than under the counterfactual", "wider than under the counterfactual"], short)
    pairs = (("from_the_counterfactual_to_the_law_of_the_noise", "the counterfactual", "cf"), ("from_as_committed_to_the_law_of_the_noise", "as committed", "old"))
    label = {"Y2": "false `SUPPORT`s of the reference on cell 14", "Y4": "`SUPPORT` of a `CORRECT` proposal by `x13c`, cells 2, 3, 10, 16, 19", "all_rows": "rows signed by the reference"}
    for key, first_name, tag in pairs:
        rows, short, reasons = [], [], []
        under = "As committed" if tag == "old" else "Under the counterfactual"
        for cnt, both in w[key]["both_noise_models"].items():
            for nname, v in list(w[key]["by_noise_model"][cnt].items()) + [("both noise models", both)]:
                if nname == "what":
                    continue
                worlds = nname if nname == "both noise models" else f"{nname} noise"
                c, g, pb = v["counted_[first, law of the noise]"], v["through_the_profile_statistics_[gained, lost]"], v["past_the_profile_statistics_under_both_[gained, lost]"]
                gs, ls = v["gained_by_span_[narrower,equal,wider]"], v["lost_by_span_[narrower,equal,wider]"]
                rows.append([label[cnt], worlds, c[0], c[1], g[0], g[1], v["rows_past_the_profile_statistics_under_both"], pb[0], pb[1]] + list(gs) + list(ls)
                            + [v["changed_among_rows_of_equal_span"], v["lost_with_one_of_the_two_reasons_of_the_admissible_widths"]])
                if nname == "both noise models":
                    short.append([label[cnt], c[0], c[1], g[0], g[1], pb[0], f"{gs[0]}, {gs[1]}, {gs[2]}", pb[1], f"{ls[0]}, {ls[1]}, {ls[2]}"])
                else:
                    for side, rk in (("lost under the law of the noise: its reason there", "reasons_under_the_law_of_the_noise_of_the_rows_lost"),
                                     (f"gained under the law of the noise: its reason under {first_name}", "reasons_under_the_first_of_the_rows_gained")):
                        for reason, n in v[rk].items():
                            reasons.append([label[cnt], worlds, side, f"`{reason}`", n])
        out[f"d43o_width_counts_{tag}"] = table([f"Count on the sample, from {first_name} to the law of the noise (POST HOC)", "Worlds", under, "Under the law of the noise", "Through the profile statistics: gained", "lost",
                                                 "Rows past the profile statistics under both", "Among them: gained", "lost", "Gained, span narrower", "equal", "wider", "Lost, span narrower", "equal", "wider",
                                                 "Changed among rows of equal span", "Lost with one of the two reasons of the admissible widths"], rows)
        out[f"d43o_width_counts_{tag}_short"] = table([f"Count on the sample, from {first_name} to the law of the noise (POST HOC)", under, "Under the law of the noise", "Through the profile statistics: gained", "lost",
                                                       "Past them under both: gained", "their span (narrower, equal, wider)", "Past them under both: lost", "their span (narrower, equal, wider)"], short)
        out[f"d43o_width_reasons_{tag}"] = table([f"Count, from {first_name} to the law of the noise (POST HOC)", "Worlds", "Rows past the profile statistics under both whose verdict changes", "Reason", "Rows"], reasons)
    return out


def posthoc_tables() -> dict[str, list[str]]:
    """The four tabulations of the Part D rows outside the freeze (S1 to S4)."""
    ph = load("n17_partd_posthoc.json")
    out: dict[str, list[str]] = {}
    ops = ph["operating_points"]
    pops = (("K1_all_shares", "K1 oblique alone, all shares"), ("K1_shares_0p50_to_0p80", "K1 at shares 0.50 to 0.80"), ("K1_share_0p35", "K1 at share 0.35"), ("plain_K2_K3", "K2 and K3, plain shifts"),
            ("on_oblique_K4_share_0p50", "K4 at share 0.50, along and across"), ("mild_tilt_K5_slopes_0p5_1", "K5 at slopes 0.5 and 1"))

    def sd(c: dict[str, Any]) -> str:
        return "none to count" if not c["n_sd"] else knf(c["k_sd"], c["n_sd"])

    def vol(c: dict[str, Any]) -> str:
        return "none to count" if not c["n_vol"] else kn(c["k_vol"], c["n_vol"])

    def yld(c: dict[str, Any]) -> str:
        return "n/a" if not c["n_sd"] else frac(c["k_sd"], c["n_sd"])

    ng, cr = ph["no_guard_at_all"], ph["the_committed_rule_alone"]
    out["ph_could_sign"] = table(["Scene-directions the reference could sign"] + [f"{h}: could sign, of all" for h in ("H1", "H2")],
                                 [[label] + [knf(ng[h]["among_rows_the_reference_could_sign"][key]["n_sd"], cr[h]["all_rows"][key]["n_sd"]) for h in ("H1", "H2")] for key, label in pops])
    rows = []
    for key, label in pops:
        r = [label]
        for h in ("H1", "H2"):
            a_, g_ = cr[h]["all_rows"][key], cr[h]["among_rows_the_reference_could_sign"][key]
            r += [sd(a_), vol(a_) if key.startswith("K1") else "", sd(g_)]
        rows.append(r)
    out["ph_committed_rule"] = table(["The committed rule alone (both ratios below 0.25)"] + [f"{h}: {x}" for h in ("H1", "H2") for x in ("scene-directions passing", "volumes passing", "passing among those the reference could sign")], rows)

    for fam in FAMILY_NAMES:
        k1 = FAMILY_K1[fam]
        rows, rows2, keep = [], [], []
        for t in ops_in_family(ops, fam):
            keep.append(t["level"] == "fixed" or float(t["level"]) in (0.99, 0.999))  # the short forms for the note: these rows were fixed before the second half was read
            g1, g2 = t["H1"]["S1_among_rows_the_reference_could_sign"], t["H2"]["S1_among_rows_the_reference_could_sign"]
            rows.append([op_label(t), cuts_text(t), sd(g1[k1]), sd(g2[k1]), vol(g2[k1]), sd(g2["K1_share_0p35"]), yld(g2["plain_K2_K3"]), yld(g2["on_oblique_K4_share_0p50"]), yld(g2["mild_tilt_K5_slopes_0p5_1"])])
            a1, a2 = t["H1"]["S2_with_the_committed_rule"], t["H2"]["S2_with_the_committed_rule"]
            b1, b2 = t["H1"]["S2_with_the_committed_rule_among_rows_the_reference_could_sign"], t["H2"]["S2_with_the_committed_rule_among_rows_the_reference_could_sign"]
            rows2.append([op_label(t), vol(a1[k1]), vol(a2[k1]), sd(b1[k1]), sd(b2[k1]), yld(a2["plain_K2_K3"]), yld(a2["on_oblique_K4_share_0p50"]), yld(a2["mild_tilt_K5_slopes_0p5_1"]),
                          yld(b2["plain_K2_K3"]), yld(b2["on_oblique_K4_share_0p50"]), yld(b2["mild_tilt_K5_slopes_0p5_1"])])
        out[f"ph_gated_{fam}"] = table(["Operating point", "Cut(s), from H1", "H1: K1 of the family passing, among scene-directions the reference could sign", "H2: the same", "H2: volumes", "H2: K1 at share 0.35",
                                        "H2: yield, K2 and K3", "H2: yield, K4 at share 0.50", "H2: yield, K5 at slopes 0.5 and 1"], rows)
        out[f"ph_conj_{fam}"] = table(["Operating point, together with the committed rule", "H1: K1 volumes of the family passing both", "H2: the same", "H1: K1 passing both, among scene-directions the reference could sign", "H2: the same",
                                       "H2: yield, K2 and K3", "H2: yield, K4 at share 0.50", "H2: yield, K5 at slopes 0.5 and 1", "H2, among those the reference could sign: yield, K2 and K3", "the same, K4 at share 0.50",
                                       "the same, K5 at slopes 0.5 and 1"], rows2)
        out[f"ph_gated_short_{fam}"] = out[f"ph_gated_{fam}"][:2] + [ln for ln, k in zip(out[f"ph_gated_{fam}"][2:], keep) if k]
        out[f"ph_conj_short_{fam}"] = out[f"ph_conj_{fam}"][:2] + [ln for ln, k in zip(out[f"ph_conj_{fam}"][2:], keep) if k]

    rows = []
    for fam, name in FAMILY_NAMES.items():
        p = ph["S3_primaries_by_parent"].get(fam)
        if p is None:
            continue
        for h in ("H1", "H2"):
            a_, g_ = p[h]["K1_volumes_of_the_family"], p[h]["K1_volumes_of_the_family_among_rows_the_reference_could_sign"]
            hit = "; ".join(f"parent {k}: {v[0]} of {v[1]}" for k, v in a_["volumes_passing_[k,n]_by_parent"].items() if v[0]) or "none"
            hit_g = "; ".join(f"parent {k}: {v[0]} of {v[1]}" for k, v in g_["volumes_passing_[k,n]_by_parent"].items() if v[0]) or "none"
            rows.append([name, h, a_["parents"], a_["parents_with_a_volume_passing"], hit, g_["parents"], g_["parents_with_a_volume_passing"], hit_g])
    out["ph_parents"] = table(["Family (its primary)", "Half", "Parents", "Parents with a K1 volume of the family passing", "Which", "Parents with a K1 scene-direction the reference could sign", "of them with a volume passing", "Which"], rows)

    s4 = ph["S4_K1_rows_the_reference_could_sign"]

    def both(get: Callable[[dict[str, Any]], Optional[list[int]]]) -> list[str]:
        cells = []
        for h in ("H1", "H2"):
            v = get(s4[h])
            cells.append("n/a" if v is None else knf(v[0], v[1]))
        return cells

    rows = [["all"] + both(lambda d: d["all_[could sign, rows]"])]
    rows += [[f"share {k}"] + both(lambda d, k=k: d["by_share"].get(k)) for k in sorted(set(s4["H1"]["by_share"]) | set(s4["H2"]["by_share"]))]
    rows += [[f"share {k.split('|')[0]}, slope {k.split('|')[1]}"] + both(lambda d, k=k: d["by_share_and_slope"].get(k)) for k in sorted(set(s4["H1"]["by_share_and_slope"]) | set(s4["H2"]["by_share_and_slope"]), key=lambda x: (x.split("|")[0], float(x.split("|")[1])))]
    out["ph_k1_load"] = table(["K1 scene-directions the reference could sign", "H1", "H2"], rows)
    rows = [["volumes with a direction that could sign, of all"] + [knf(s4[h]["volumes_with_a_direction_that_could_sign"], s4[h]["volumes"]) for h in ("H1", "H2")]]
    for key, label in (("by_drift_direction", "drift"), ("by_lattice_direction_and_noise", ""), ("by_family", "family")):
        rows += [[(label + " " + pretty(k)).strip()] + both(lambda d, k=k, key=key: d[key].get(k)) for k in sorted(set(s4["H1"][key]) | set(s4["H2"][key]))]
    out["ph_k1_load_where"] = table(["K1 scene-directions the reference could sign", "H1", "H2"], rows)
    return out


def seen_ratio_tables() -> dict[str, list[str]]:
    """The lag-drop ratios far below zero in the committed rows of Stage 3 (post hoc, seen worlds)."""
    sr = load("n17_seen_ratios.json")
    rows = []
    for c, v in sr["decisions_by_cell"].items():
        rows.append([c, ", ".join(f"`{x}`" for x in v["stratum"]), v["decisions"], v["decisions_with_a_ratio_far_below_zero"], v["of_them_SUPPORT"], v["of_them_CONTRADICT"], v["of_them_false"],
                     "n/a" if v["median_of_the_smaller_ratio_among_them"] is None else q(v["median_of_the_smaller_ratio_among_them"], 3), "n/a" if v["smallest_ratio_among_them"] is None else q(v["smallest_ratio_among_them"], 3)])
    rows.append(["all", "", sr["decisions_of_x13c"], sr["decisions_with_a_ratio_far_below_zero"], sum(v["of_them_SUPPORT"] for v in sr["decisions_by_cell"].values()), sum(v["of_them_CONTRADICT"] for v in sr["decisions_by_cell"].values()),
                 sr["of_them_false"], "", q(sr["smallest_ratio_among_them"], 3)])
    out = {"sr_decisions": table(["Cell", "Stratum", "Decisions of `x13c`", "with a ratio below -0.25", "of them `SUPPORT`", "of them `CONTRADICT`", "of them false", "median of the smaller ratio", "smallest ratio"], rows)}
    rows = []
    for c, g in sr["first_ratio_of_every_row_that_has_one_[by cell, then by scene; percentiles by linear interpolation]"].items():
        for tag, d in g.items():
            if d["rows_with_a_first_ratio"] < 20:
                continue
            n = d["rows_with_a_first_ratio"]
            rows.append([c, "all scenes" if tag == "all" else tag, n, q(d["p05"], 3), q(d["median"], 3), q(d["p95"], 3), knf(d["below_minus_0p25"], n), knf(d["at_or_above_0p25"], n)])
    out["sr_first_ratio"] = table(["Cell", "Scenes", "Rows with a first ratio", "5th", "median", "95th", "below -0.25", "at or above 0.25 (refused by the committed rule)"], rows)
    return out


def per100k(x: Any) -> str:
    """A small rate as a number per 100,000, one decimal."""
    return q(float(x) * 1e5, 1)


def seen_cell14_tables() -> dict[str, list[str]]:
    """Oblique shared structure in the committed rows of Stage 3, counted by volume (post hoc, seen worlds; for the size of Part H)."""
    sc = load("n17_seen_cell14.json")
    rows = []
    for sh, d in sc["by_share"].items():
        for lay in ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio"):
            v = d[lay]
            rows.append([sh, LAYER_NAMES[lay], knf(v["volumes_with_a_false_SUPPORT"], d["volumes"]), v["rows_with_a_false_SUPPORT"], kn(v["parents_with_a_false_SUPPORT"], sc["parents_in_the_rows"])])
    out = {"sc_layers": table(["Share", "Layer", "Volumes with a false `SUPPORT`", "Rows with a false `SUPPORT`", "Parents with one"], rows)}
    rows = []
    for sh, d in sc["by_share"].items():
        for t, (k, n) in d["reference_false_SUPPORT_rows_by_proposal_[rows signed, rows]"].items():
            rows.append([sh, f"`{t}`", knf(k, n)])
    out["sc_proposals"] = table(["Share", "Proposal", "Rows the reference signs"], rows)
    rows = []
    for name, a in sc["what_a_rehearsal_asks_for_[if false SUPPORTs fall on volumes independently, and only at the lower share]"].items():
        c9, c5 = a["chance_0.9_of_no_false_volume"], a["chance_0.5_of_no_false_volume"]
        rows.append([name, a["volumes_at_the_lower_share"], per100k(c9["rate_per_volume_at_most"]), c9["volumes_without_a_false_SUPPORT_that_bound_the_rate_there_at_95"],
                     per100k(c5["rate_per_volume_at_most"]), c5["volumes_without_a_false_SUPPORT_that_bound_the_rate_there_at_95"]])
    out["sc_sizes"] = table(["Set", "Volumes at a share of 0.50", "Rate per 100,000 volumes for a chance of 0.9 of no false volume", "Volumes with none that show that rate (one-sided 95 %)",
                             "Rate per 100,000 volumes for a chance of 0.5", "Volumes with none that show that rate"], rows)
    out["sc_bounds"] = table(["Volumes with no false `SUPPORT`", "One-sided 95 % bound on the rate, per 100,000 volumes"],
                             [[int(n), per100k(b)] for n, b in sc["bound_from_no_false_SUPPORT_in_n_volumes_[one-sided 95 %]"].items()])
    return out


def seen_pairs_tables() -> dict[str, list[str]]:
    """The committed rows of Stage 3 by pair of directions: what a both-directions rule would have kept (post hoc, seen worlds)."""
    sp = load("n17_seen_pairs.json")
    rows = []
    for lay in ("exp1010_psdfb", "x11g", "x13c", "x13c_oneratio"):
        a = sp["by_layer"][lay]["all_cells"]
        rows.append([LAYER_NAMES[lay], knf(a["right_decisions_kept"], a["right_decisions"]), knf(a["right_SUPPORT_kept"], a["right_SUPPORT"]), knf(a["right_CONTRADICT_kept"], a["right_CONTRADICT"]),
                     kn(a["false_decisions_kept"], a["false_decisions"]) if a["false_decisions"] < 20 else knf(a["false_decisions_kept"], a["false_decisions"]),
                     f"{a['parents_with_a_false_decision_kept']} (from {a['parents_with_a_false_decision']})", a["pairs_in_which_one_direction_supports_and_the_other_contradicts"]])
    out = {"sp_layers": table(["Layer", "Right decisions kept", "Right `SUPPORT` kept", "Right `CONTRADICT` kept", "False decisions kept", "Parents with a false decision", "Pairs where one direction supports and the other contradicts"], rows)}
    rows = []
    ref_cells, x_cells = sp["by_layer"]["exp1010_psdfb"]["by_cell"], sp["by_layer"]["x13c"]["by_cell"]

    def kept(v: Any, what: str) -> str:
        if v is None or not v[what]:
            return "none"
        return knf(v[what + "_kept"], v[what]) if v[what] >= 20 else kn(v[what + "_kept"], v[what])

    for c in sorted(set(ref_cells) | set(x_cells), key=int):
        v, r = x_cells.get(c), ref_cells.get(c)
        if not any(u is not None and (u["right_decisions"] or u["false_decisions"]) for u in (v, r)):
            continue
        rows.append([c, kept(v, "right_decisions"), kept(v, "false_decisions"), kept(r, "right_decisions"), kept(r, "false_decisions")])
    out["sp_cells"] = table(["Cell", "`x13c`: right decisions kept", "`x13c`: false decisions kept", "reference: right decisions kept", "reference: false decisions kept"], rows)
    key = "false_decisions_of_x13c_[parent,cell,observation,direction,verdict,x13c in the other direction,reference in the other direction]"
    out["sp_x13c_false"] = table(["Parent", "Cell", "Observation", "Direction", "Verdict of `x13c`", "`x13c` in the other direction", "Reference in the other direction"],
                                 [[r[0], r[1], r[2], f"`{r[3]}`", f"`{r[4]}`", f"`{r[5]}`", f"`{r[6]}`"] for r in sorted(sp[key])])
    return out


def parth_basis_tables() -> dict[str, list[str]]:
    """Where the layers signed oblique structure in the committed rows of Stage 3, and what an evaluation cost (post hoc, seen worlds; for the Part H proposal)."""
    hb = load("n17_parth_basis.json")
    c = hb["cell_14"]

    def rows_of(d: dict[str, Any], second: Callable[[str], str]) -> list[list[Any]]:
        return [[k.split("|")[0], second(k.split("|")[1]), v["volumes"], v["exp1010_psdfb"], v["x11g"], v["x13c"]] for k, v in d.items()]

    head = ["Volumes", "the reference signs", "`x11g` signs", "`x13c` signs"]
    out = {"hb_share_slope": table(["Share", "Slope, µm per voxel"] + head, rows_of(c["volumes_with_a_SUPPORT_[by share and slope in um per voxel]"], lambda t: t)),
           "hb_share_family": table(["Share", "Family"] + head, rows_of(c["volumes_with_a_SUPPORT_[by share and family]"], pretty))}
    sec = hb["seconds_of_an_evaluation_[every layer, 99 surrogates; seven workers on eight logical processors]"]
    b = hb["seconds_of_building_cell_14"]
    out["hb_seconds"] = table(["The committed runs of Stage 3 (seven workers)", "Rows", "Seconds a row, mean", "median", "Core-hours"],
                              [["cell 14, every layer, 99 surrogates", sec["cell_14"]["rows"], q(sec["cell_14"]["mean"], 2), q(sec["cell_14"]["median"], 2), q(sec["cell_14"]["sum_core_hours"], 2)],
                               ["all cells", sec["all_cells"]["rows"], q(sec["all_cells"]["mean"], 2), q(sec["all_cells"]["median"], 2), q(sec["all_cells"]["sum_core_hours"], 2)],
                               [f"building cell 14: {b['slots']} slots, {q(b['a_volume'], 2)} seconds a volume", "", "", "", q(b["sum"] / 3600.0, 2)]])
    return out


RB_FORMS = (("x13c_as_committed", "`x13c` as committed"), ("x13c_asked_of_both_directions", "`x13c`, a decision asked of both directions"),
            ("the_one_ratio_shadow_asked_of_both_directions", "one-ratio shadow, asked of both directions"), ("x11g_asked_of_both_directions_and_no_lag_test", "`x11g` asked of both directions, no lag test"),
            ("the_reference_asked_of_both_directions_and_no_guard", "reference asked of both directions, no guard"))


def seen_rules_tables() -> dict[str, list[str]]:
    """The committed stop rules read on the committed rows of Stage 3 with a both-directions form of each layer (post hoc, seen worlds; for the Part H proposal)."""
    rb = load("n17_seen_rules_bothdir.json")

    def f3(v: Sequence[Any]) -> str:
        return knf(v[0], v[1])

    rows, rows_c = [], []
    for key, name in RB_FORMS:
        f = rb["forms"][key]
        a, b = f["S2"]["by_pitch"]["8.64"], f["S2"]["by_pitch"]["9.362"]
        rows.append([name, f"{f['S1']['false_decision_rows']} in {f['S1']['parents_with_false_decision']}", f3(a["cells0and2_support"]), f3(a["cell3_veto"]), f3(b["cells0and2_support"]), f3(b["cell3_veto"]),
                     f["S2"]["primary_status"].replace("_", " ").lower(), f3(f["S2c"]["pooled_support"])])
        rows_c.append([name, f3(a["correlated_cells0and2_support"]), f3(a["correlated_cell3_veto"]), f3(b["correlated_cells0and2_support"]), f3(b["correlated_cell3_veto"]), f["S2"]["correlated_subfloor_status"].replace("_", " ").lower()])
    out = {"rb_forms": table(["Candidate column given to the committed scorer", "`S1`: false rows, in parents", "`S2` at 8.640 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3", "`S2` at 9.362 µm: `SUPPORT` on cells 0 and 2",
                              "veto on cell 3", "`S2` against the floor of 0.25", "`S2c`: `SUPPORT` on cell 15, pooled"], rows),
           "rb_correlated": table(["Candidate column given to the committed scorer", "correlated noise, 8.640 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3", "correlated noise, 9.362 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3",
                                   "against the sub-floor of 0.15"], rows_c)}
    return out


SG_TAGS = {"primary of the freeze, all_shares": "freeze_all_shares", "primary of the freeze, shares_0p50_to_0p80": "freeze_shares_0p50_to_0p80",
           "both-directions primary of the first addendum, all_shares": "both_all_shares", "both-directions primary of the first addendum, shares_0p50_to_0p80": "both_shares_0p50_to_0p80"}
SG_OP_WORDS = {"primary of the freeze, all_shares": "primary of the freeze, all shares", "primary of the freeze, shares_0p50_to_0p80": "primary of the freeze, shares 0.50 to 0.80",
               "both-directions primary of the first addendum, all_shares": "both-directions primary of the first addendum, all shares",
               "both-directions primary of the first addendum, shares_0p50_to_0p80": "both-directions primary of the first addendum, shares 0.50 to 0.80"}
SG_BASES = {"x11g": "in place of the lag test (on `x11g`)", "x13c": "beside the lag test (on `x13c`)", "exp1010_psdfb": "on the reference, without the other gates of `x11g`"}
SG_FORMS = {"one": "asked of the deciding direction", "guard2": "asked of both directions"}
SG_LAYERS = {"exp1010_psdfb": "reference, no guard", "x11g": "`x11g`, no lag test", "x13c": "`x13c` as committed (the lag test)"}
SG_HEAD = ["`S1`: false rows, in parents", "right decisions kept", "`S2` at 8.640 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3", "`S2` at 9.362 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3", "`S2` against the floor of 0.25",
           "`S2c`: `SUPPORT` on cell 15, pooled"]
SG_HEAD_C = ["correlated noise, 8.640 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3", "correlated noise, 9.362 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3", "against the sub-floor of 0.15"]


def seen_guard_tables() -> dict[str, list[str]]:
    """Operating points of Part D as the guard on the seen rows of Stage 3, read by the committed scorer (a regression check; seen worlds)."""
    sg, pl, led = load("n17_seen_guard.json"), load("n17_seen_guard_plan.json"), load("n17_seen_guard_run_ledger.json")
    out: dict[str, list[str]] = {}

    def f3(v: Sequence[Any]) -> str:
        return knf(v[0], v[1])

    def score_cells(f: dict[str, Any], right: str) -> list[str]:
        a, b = f["S2"]["by_pitch"]["8.64"], f["S2"]["by_pitch"]["9.362"]
        return [f"{f['S1']['false_decision_rows']} in {f['S1']['parents_with_false_decision']}", right, f3(a["cells0and2_support"]), f3(a["cell3_veto"]), f3(b["cells0and2_support"]), f3(b["cell3_veto"]),
                f["S2"]["primary_status"].replace("_", " ").lower(), f3(f["S2c"]["pooled_support"])]

    def corr_cells(f: dict[str, Any]) -> list[str]:
        a, b = f["S2"]["by_pitch"]["8.64"], f["S2"]["by_pitch"]["9.362"]
        return [f3(a["correlated_cells0and2_support"]), f3(a["correlated_cell3_veto"]), f3(b["correlated_cells0and2_support"]), f3(b["correlated_cell3_veto"]), f["S2"]["correlated_subfloor_status"].replace("_", " ").lower()]

    ops = pl["operating_points"]

    def in_words(name: str) -> str:  # the name of an operating point without its at-sign
        head, _, tail = name.partition("@")
        level, _, pop = tail.partition("|")
        return f"{head.split('_')[0]} at level {level}" + (f", {pop}" if pop else "")

    out["sg_plan"] = table(["Operating point (fixed on the first half of Part D)", "In the selection", "Cut(s)"], [[SG_OP_WORDS[k], in_words(v["name"]), "; ".join(f"{float(c):.4g}" for c in v["cuts"])] for k, v in ops.items()])
    out["sg_run"] = table(["The replay", ""], [
        ["plan written", pl["written_utc"]], ["unit files of the second half of Part D on disk then (none read)", pl["unit_files_of_the_second_half_of_part_d_on_disk_when_written"]],
        ["slots rebuilt (parent, family, pitch, cell)", led["slots"]], ["observations rebuilt", led["observations_rebuilt"]], ["observations that differ from the stage's digests", led["observations_that_differ_from_the_stage"]],
        ["volume-directions with station lags computed", led["volume_directions_computed"]], ["of them, the computation raised", led["volume_directions_whose_station_lags_raised"]],
        ["of them, without a full stack of 25 pairs", led["volume_directions_without_a_full_stack"]], ["backend", ", ".join(led["resolved_backend"])],
        ["core-hours: building, station lags", f"{q(led['core_seconds']['build'] / 3600.0, 2)}, {q(led['core_seconds']['station_lags'] / 3600.0, 2)}"],
        ["the committed reading of Note 015 is reproduced", sg["the_committed_reading_is_reproduced"]], ["the script is the one the plan names", sg["script_is_the_one_the_plan_names"]]])
    lay = sg["layers_as_committed"]
    sc = sg["stop_rules_of_each_layer_with_no_guard_added"]
    base_rows = [[SG_LAYERS[k]] + score_cells(sc[k], knf(lay[k]["all"]["right"], lay["x11g"]["all"]["right"]) if k != "exp1010_psdfb" else f"{lay[k]['all']['right']:,}") for k in ("exp1010_psdfb", "x11g", "x13c")]
    base_rows_c = [[SG_LAYERS[k]] + corr_cells(sc[k]) for k in ("exp1010_psdfb", "x11g", "x13c")]
    out["sg_layers"] = table(["Layer, as committed"] + SG_HEAD, base_rows)

    def right(label: str, key: str) -> str:
        a = sg["operating_points"][label]["forms"][key]["by_cell"]["all"]
        return knf(a["right_kept"], a["right"])

    short, short_c = [base_rows[1], base_rows[2]], [base_rows_c[1], base_rows_c[2]]
    for label, tag in SG_TAGS.items():
        res = sg["operating_points"][label]
        rows, rows_c = [], []
        for key, f in res["forms"].items():
            base, form = key.split("|")
            name = f"{SG_BASES[base]}, {SG_FORMS[form]}"
            rows.append([name] + score_cells(f["stop_rules"], right(label, key)))
            rows_c.append([name] + corr_cells(f["stop_rules"]))
            if tag.startswith("freeze_") and key in ("x11g|one", "x11g|guard2", "x13c|one"):
                short.append([f"{SG_OP_WORDS[label]}: {name}"] + score_cells(f["stop_rules"], right(label, key)))
                short_c.append([f"{SG_OP_WORDS[label]}: {name}"] + corr_cells(f["stop_rules"]))
        out[f"sg_forms_{tag}"] = table([f"{SG_OP_WORDS[label]}, as the guard"] + SG_HEAD, rows)
        out[f"sg_correlated_{tag}"] = table([f"{SG_OP_WORDS[label]}, as the guard"] + SG_HEAD_C, rows_c)
        # by cell, on x11g
        one, two, both = res["forms"]["x11g|one"]["by_cell"], res["forms"]["x11g|guard2"]["by_cell"], res["forms"]["x13c|one"]["by_cell"]
        rows = []
        for c, v in one.items():
            x13 = lay["x13c"].get(c, {"right": 0, "false": 0})
            b = both.get(c, {"right_kept": 0, "false_kept": 0})
            rows.append(["all cells" if c == "all" else f"cell {c}", v["right"], v["false"], knf(x13["right"], v["right"]) if v["right"] else "none", x13["false"], knf(v["right_kept"], v["right"]) if v["right"] else "none", v["false_kept"],
                         knf(two[c]["right_kept"], v["right"]) if v["right"] else "none", two[c]["false_kept"], knf(b["right_kept"], v["right"]) if v["right"] else "none", b["false_kept"]])
        out[f"sg_cells_{tag}"] = table(["Decisions of `x11g`", "right", "false", "lag test: right kept", "false kept", f"the guard, {SG_FORMS['one']}: right kept", "false kept", f"the guard, {SG_FORMS['guard2']}: right kept", "false kept",
                                        "the guard and the lag test: right kept", "false kept"], rows)
    out["sg_forms"] = table(["Candidate column given to the committed scorer"] + SG_HEAD, short)
    out["sg_correlated"] = table(["Candidate column given to the committed scorer"] + SG_HEAD_C, short_c)

    def num(d: Optional[dict[str, Any]], k: str, places: int) -> str:
        return "n/a" if d is None or d.get(k) is None else q(d[k], places)

    rows = []
    for r in sg["regression_rows"]:
        st = r["statistics"]
        rows.append([f"parent {r['parent_idx']}, {pretty(r['family'])}, {PITCH[repr(float(r['pitch_um']))]}, observation {r['observation']} ({r['subcase_label']}, {pretty(r['direction'])})", r["what"],
                     "; ".join("n/a" if x is None else q(x, 3) for x in r["committed_lag_ratios"]), num(st, "st_dint", 4), num(st, "drift_excess_um_per_vx", 3)]
                    + [cell(bool(r["guard_passes"][k])) for k in SG_TAGS])
    out["sg_regression"] = table(["Regression row (Decision 40)", "What it is", "Committed lag ratios", "Intercept evidence of the 25-pair stack", "Cross-sheet minus within-side drift, µm per voxel"]
                                 + [f"passes: {SG_OP_WORDS[k]}" for k in SG_TAGS], rows)
    out["sg_expectations"] = table(["", "Expectation, written before any unit", "Held"], [[e["id"], e["expectation"], e["held"]] for e in sg["expectations"]])
    out["sg_expectation_numbers"] = table(["", "Held", "Numbers"], [[e["id"], e["held"], json.dumps(e["numbers"]).replace("|", ", ")] for e in sg["expectations"]])
    rows = []
    for t in sg["every_operating_point_formed_here_on_x11g"]:
        a, b = t["one"], t["guard2"]
        rows.append([op_label(t) + ("" if t["cut_population"] == "all_shares" else ", cut on shares 0.50 to 0.80"), cuts_text(t), a["cell_14_false_kept"], a["cell_14_parents_with_a_false_decision_kept"], f3(a["right_kept_[k,n]"])]
                    + [f3(a["right_kept_by_cell_[k,n]"][c]) if c in a["right_kept_by_cell_[k,n]"] else "none" for c in ("0", "2", "3", "15", "16", "19")] + [b["cell_14_false_kept"], f3(b["right_kept_[k,n]"])])
    out["sg_every"] = table(["Operating point, in place of the lag test", "Cut(s), from the first half of Part D", "false decisions kept on cell 14 (of 181)", "in parents", "right decisions kept"]
                            + [f"right kept, cell {c}" for c in ("0", "2", "3", "15", "16", "19")] + ["asked of both directions: false kept on cell 14", "right decisions kept"], rows)
    return out


AD2_POPS = (("K1_all_shares", "K1, all shares", "vol"), ("K1_shares_0p50_to_0p80", "K1, shares 0.50 to 0.80", "vol"), ("K0", "K0 unrelated sheets", "vol"), ("plain_K2_K3", "K2 and K3", "sd"),
            ("on_oblique_K4_share_0p50", "K4 at share 0.50, along and across", "sd"), ("mild_tilt_K5_slopes_0p5_1", "K5 at slopes 0.5 and 1.0", "sd"))
AD2_FORMS = ("one", "guard2", "both")
AD2_TAGS = {"the committed rule": "committed", "primary of the freeze, all_shares": "freeze_all_shares", "primary of the freeze, shares_0p50_to_0p80": "freeze_shares_0p50_to_0p80",
            "both-directions primary of the first addendum, all_shares": "both_all_shares", "both-directions primary of the first addendum, shares_0p50_to_0p80": "both_shares_0p50_to_0p80"}


def followup_tables() -> dict[str, list[str]]:
    """What I looked at after the regression check failed its yield expectations (post hoc; seen rows and the rows of Part D; nothing drawn)."""
    fu = load("n17_followup.json")
    sr, pd_ = fu["seen_rows_of_1069700_10697005"], fu["part_d_1069600_10696123"]
    out: dict[str, list[str]] = {}

    def f3(v: Sequence[Any]) -> str:
        return knf(v[0], v[1])

    rows = []
    for c in sr["by_cell_of_the_right_decisions_of_x11g"]:
        a, b, m, n = c["halves"]["g14a"], c["halves"]["g14b"], c["medians"], c["right_decisions_of_x11g"]
        rows.append([f"cell {c['cell']}", c["geometry"].replace("_", " "), q(c["grid_factor"], 2), q(c["median_separation_at_the_surface_pair_vx"], 2), n, knf(a["intercept_evidence_passes"], n), knf(b["intercept_evidence_passes"], n),
                     knf(a["drift_agreement_passes"], n), knf(a["both_pass"], n), knf(b["both_pass"], n), q(m["pl25_g_um_per_vx"], 2), q(m["w_drift_um_per_vx"], 2), q(m["w_inconsistency_um_per_vx"], 2), q(m["drift_excess_um_per_vx"], 3),
                     q(m["dilution"], 2)])
    out["fu_cells"] = table(["Right decisions of `x11g` on the seen rows", "Geometry", "Grid factor", "Median separation of the sheets at the surface pair, voxels", "Right decisions",
                             "Intercept evidence passes: cut of all shares", "cut of shares 0.50 to 0.80", "Drift agreement passes (one cut for both primaries)", "Both pass: primary for all shares", "primary for shares 0.50 to 0.80",
                             "Median cross-sheet gain, µm per voxel of separation", "Median drift inside a side: the mirrored part", "the part common to both sides", "Median of gain minus mirrored drift (the cut is 0.202)",
                             "Median share of the gain that the mirrored drift accounts for"], rows)

    names = {"L": "the lag test, and the light intercept guard beside it", "Ea": "that, or the primary for all shares", "Eb": "that, or the primary for shares 0.50 to 0.80"}
    rows, rows_c = [], []
    for k, label in names.items():
        f, allc = sr["rules"][k]["stop_rules"], sr["rules"][k]["by_cell"]["all"]
        a, b = f["S2"]["by_pitch"]["8.64"], f["S2"]["by_pitch"]["9.362"]
        rows.append([label, f"{f['S1']['false_decision_rows']} in {f['S1']['parents_with_false_decision']}", knf(allc["right_kept"], allc["right"]), f3(a["cells0and2_support"]), f3(a["cell3_veto"]), f3(b["cells0and2_support"]),
                     f3(b["cell3_veto"]), f["S2"]["primary_status"].replace("_", " ").lower(), f3(f["S2c"]["pooled_support"]), f["S2c"]["status"].replace("_", " ").lower()])
        rows_c.append([label, f3(a["correlated_cells0and2_support"]), f3(a["correlated_cell3_veto"]), f3(b["correlated_cells0and2_support"]), f3(b["correlated_cell3_veto"]),
                       f["S2"]["correlated_subfloor_status"].replace("_", " ").lower(), f["S2b"]["status"].replace("_", " ").lower()])
    out["fu_seen_rules"] = table(["A decision of `x11g` stands where", "`S1`: false rows, in parents", "right decisions kept", "`S2` at 8.640 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3",
                                  "`S2` at 9.362 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3", "`S2` against the floor of 0.25", "`S2c`: `SUPPORT` on cell 15, pooled", "`S2c`"], rows)
    out["fu_seen_correlated"] = table(["A decision of `x11g` stands where", "correlated noise, 8.640 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3", "correlated noise, 9.362 µm: `SUPPORT` on cells 0 and 2", "veto on cell 3",
                                       "against the sub-floor of 0.15", "`S2b`"], rows_c)
    cells = [c for c in sr["rules"]["L"]["by_cell"]]
    rows = []
    for c in cells:
        rec = [("all cells" if c == "all" else f"cell {c}"), sr["rules"]["L"]["by_cell"][c]["right"], sr["rules"]["L"]["by_cell"][c]["false"]]
        for k in names:
            x = sr["rules"][k]["by_cell"][c]
            rec += [knf(x["right_kept"], x["right"]) if x["right"] else "none", x["false_kept"]]
        rows.append(rec)
    out["fu_seen_cells"] = table(["Decisions of `x11g`", "right", "false", "the lag test and the light intercept guard: right kept", "false kept", "that, or the primary for all shares: right kept", "false kept",
                                  "that, or the primary for shares 0.50 to 0.80: right kept", "false kept"], rows)

    pn = {"lag": "the committed lag test", "light": "the light intercept guard alone", "g14a": "the primary for all shares", "g14b": "the primary for shares 0.50 to 0.80", "L": "the lag test and the light intercept guard",
          "Ea": "that, or the primary for all shares", "Eb": "that, or the primary for shares 0.50 to 0.80"}
    rows, rows_y = [], []
    for k, label in pn.items():
        rec, rec_y = [label], [label]
        for half in ("H1", "H2"):
            p, g = pd_[half][k], pd_[half]["the_gates_of_the_reference_alone"]
            lo, hi, w = p["K1_by_share"]["0.35"], p["K1_shares_0p50_to_0p80"], p["K1_passing_whatever_the_gates"]
            rec += [kn(lo["k_vol_one"], lo["n_vol"]), kn(hi["k_vol_one"], hi["n_vol"]), kn(w["share_0p35"]["k_vol"], w["share_0p35"]["n_vol"]), kn(w["shares_0p50_to_0p80"]["k_vol"], w["shares_0p50_to_0p80"]["n_vol"])]
            rec_y += [knf(p[pop]["k_sd_one"], g[pop]["k_sd_one"]) for pop in ("plain_K2_K3", "on_oblique_K4_share_0p50", "mild_tilt_K5_slopes_0p5_1")]
        rows.append(rec)
        rows_y.append(rec_y)
    head = []
    for half in ("first half", "second half"):
        head += [f"{half}: oblique-alone volumes the reference could sign in a direction that passes, share 0.35", "shares 0.50 to 0.80", "volumes with a passing direction whatever the gates, share 0.35", "shares 0.50 to 0.80"]
    out["fu_partd_k1"] = table(["Rule, on the rows of Part D"] + head, rows)
    head = []
    for half in ("first half", "second half"):
        head += [f"{half}: of the scene-directions the reference could sign, passing: plain shifts", "shifts on oblique structure, share 0.50", "mildly tilted shifts"]
    out["fu_partd_yield"] = table(["Rule, on the rows of Part D"] + head, rows_y)
    return out


def addendum2_tables() -> dict[str, list[str]]:
    """The second addendum to Part D, fixed between its two halves: three forms of asking a guard of the two directions of a volume."""
    ad, plan = load("n17_partd_addendum2.json"), load("n17_partd_addendum2_plan.json")
    out = {"ad2_plan": table(["The second addendum", ""], [
        ["plan of the first addendum written", plan["first_addendum_plan_written_utc"]], ["plan of the second addendum written", plan["written_utc"]],
        ["tables or readings of the second half present then", ", ".join(plan["tables_or_readings_of_the_second_half_present_when_written"]) or "none"],
        ["unit files of the second half on disk then (written by the run; none read)", plan["unit_files_of_the_second_half_on_disk_when_written"]],
        ["reading of the freeze written", ad["analysis_written_utc"]], ["second addendum read", ad["written_utc"]], ["script is the one the plan names", ad["script_is_the_one_the_plan_names"]],
        ["the first-half table of the plan is reproduced", ad["the_first_half_table_of_the_plan_is_reproduced"]]])}
    out["ad2_forms"] = table(["Form", "A direction passes when"], [[f"`{k}`", v] for k, v in plan["forms"].items()])
    held = {p["id"]: p for p in ad["predictions"]}
    out["ad2_predictions"] = table(["Id", "Prediction, written between the halves", "Confidence then", "Held", "Parts that did not hold"],
                                   [[p["id"], p["statement"], p["confidence"], held[p["id"]]["held"], "; ".join(k for k, v in held[p["id"]]["parts"].items() if not v) or "none"] for p in plan["predictions"]])

    def cells(c: dict[str, Any], unit: str) -> list[Any]:
        return [c[f"k_{unit}_{form}"] for form in AD2_FORMS]

    def rows_of(c1: dict[str, Any], c2: dict[str, Any]) -> list[list[Any]]:
        rows = [[label, "volumes with a passing direction" if unit == "vol" else "scene-directions passing", c1[k][f"n_{unit}"]] + cells(c1[k], unit) + cells(c2[k], unit) for k, label, unit in AD2_POPS]
        rows += [[f"K1 at share {sh}", "volumes with a passing direction", c1["K1_by_share"][sh]["n_vol"]] + cells(c1["K1_by_share"][sh], "vol") + cells(c2["K1_by_share"][sh], "vol") for sh in c1["K1_by_share"]]
        return rows

    head = ["counted as", "in a half", "H1: `one`", "H1: `guard2`", "H1: `both`", "H2: `one`", "H2: `guard2`", "H2: `both`"]
    by_name = {t["name"]: t for t in ad["operating_points"]}
    for label, v in ad["named_operating_points"].items():
        op = by_name[v["name"]]
        out[f"ad2_{AD2_TAGS[label]}"] = table([f"{op_label(op)}, cut(s) {cuts_text(op)}"] + head, rows_of(v["H1"], v["H2"]))
    g = ad["the_gates_of_the_reference_alone"]
    out["ad2_gates"] = table(["No guard: the gates of the reference alone"] + head, rows_of(g["H1"], g["H2"]))
    head = ["Operating point", "Cut(s), from H1", "H2: K1 volumes of the family with a direction passing `one`", "`guard2`", "`both`", "H2: K2 and K3 scene-directions passing `one`", "`guard2`", "`both`",
            "H2: K4 at share 0.50, `one`", "`guard2`", "`both`", "H2: K5 at slopes 0.5 and 1.0, `one`", "`guard2`", "`both`"]
    for fam in FAMILY_NAMES:
        k1 = FAMILY_K1[fam]
        rows = []
        for t in ops_in_family(ad["operating_points"], fam):
            c = t["H2"]
            rows.append([op_label(t), cuts_text(t)] + cells(c[k1], "vol") + cells(c["plain_K2_K3"], "sd") + cells(c["on_oblique_K4_share_0p50"], "sd") + cells(c["mild_tilt_K5_slopes_0p5_1"], "sd"))
        out[f"ad2_ops_{fam}"] = table(head, rows)
    return out


AD_POPS = (("K1_all_shares", "K1, all shares"), ("K1_shares_0p50_to_0p80", "K1, shares 0.50 to 0.80"), ("plain_K2_K3", "K2 and K3"), ("on_oblique_K4_share_0p50", "K4 at share 0.50, along and across"),
           ("mild_tilt_K5_slopes_0p5_1", "K5 at slopes 0.5 and 1.0"), ("K0", "K0 unrelated sheets"))


def addendum_tables() -> dict[str, list[str]]:
    """The addendum to Part D, fixed between its two halves: the guard asked of both directions of a volume."""
    ad, plan = load("n17_partd_addendum.json"), load("n17_partd_addendum_plan.json")
    out = {"ad_plan": table(["The addendum", ""], [
        ["cut-points of the first half written", plan["selected_written_utc"]], ["plan of the addendum written", plan["written_utc"]],
        ["tables or readings of the second half present then", ", ".join(plan["tables_or_readings_of_the_second_half_present_when_written"]) or "none"],
        ["unit files of the second half on disk then (written by the run; none read)", plan["unit_files_of_the_second_half_on_disk_when_written"]],
        ["reading of the freeze written", ad["analysis_written_utc"]], ["addendum read", ad["written_utc"]], ["script is the one the plan names", ad["script_is_the_one_the_plan_names"]],
        ["the first-half table of the plan is reproduced", ad["the_first_half_table_of_the_plan_is_reproduced"]]])}
    held = {p["id"]: p for p in ad["predictions"]}
    out["ad_predictions"] = table(["Id", "Prediction, written between the halves", "Confidence then", "Held", "Parts that did not hold"],
                                  [[p["id"], p["statement"], p["confidence"], held[p["id"]]["held"], "; ".join(k for k, v in held[p["id"]]["parts"].items() if not v) or "none"] for p in plan["predictions"]])

    def both(c: dict[str, Any]) -> str:
        return knf(c["k_both"], c["n_vol"])

    rows = []
    for fam, name in FAMILY_NAMES.items():
        p = ad["primary_both_directions_operating_points"][fam]
        op = next(t for t in ad["operating_points"] if t["name"] == p["name"])
        for h in ("H1", "H2"):
            c = p[h]["counts"]
            k1 = c[FAMILY_K1[fam]]
            rows.append([name, op_label(op), cuts_text(op), h, both(k1), q(k1["upper95_both"], 4), k1["k_either"], both(c["K1_by_share"]["0.35"]), both(c["K0"]), both(c["plain_K2_K3"]), both(c["on_oblique_K4_share_0p50"]),
                         both(c["mild_tilt_K5_slopes_0p5_1"])])
    out["ad_primaries"] = table(["Family", "Primary both-directions operating point", "Cut(s), from H1", "Half", "K1 volumes of the family passing in both directions", "one-sided 95 % bound", "passing in either direction",
                                 "K1 volumes at share 0.35 passing in both", "K0 volumes passing in both", "yield by volume, K2 and K3", "yield by volume, K4 at share 0.50", "yield by volume, K5 at slopes 0.5 and 1.0"], rows)
    rows = []
    fz = ad["the_primaries_of_the_freeze_[volumes passing in both directions, in either]"]
    for fam, name in FAMILY_NAMES.items():
        for h in ("H1", "H2"):
            v = fz[h][fam]
            op = next(t for t in ad["operating_points"] if t["name"] == v["name"])
            rows.append([name, op_label(op), h] + [kn(*v[k]) for k in ("K1_all_shares_[both, either]", "K1_of_the_family_[both, either]", "plain_K2_K3_[both, either]", "on_oblique_K4_share_0p50_[both, either]", "mild_tilt_K5_[both, either]")])
    out["ad_freeze_primaries"] = table(["Family", "Primary operating point of the freeze", "Half", "K1, all shares: volumes passing in both directions, of those passing in either", "K1 of the family", "K2 and K3",
                                        "K4 at share 0.50", "K5 at slopes 0.5 and 1.0"], rows)
    concl = ad["conclusion_by_the_rules_of_the_freeze_in_this_counting"]
    out["ad_conclusion"] = table(["Family", "Rule that applies, counted by volume with both directions passing", "Operating points meeting R1", "Operating points meeting R2"],
                                 [[FAMILY_NAMES[fam], v["rule_that_applies"].replace("_", " "), len(v["operating_points_meeting_R1"]), len(v["operating_points_meeting_R2"])] for fam, v in concl.items()])
    g = ad["the_gates_of_the_reference_alone"]
    out["ad_gates"] = table(["Volumes", "in a half", "H1: a direction the reference could sign", "H1: both directions", "H2: a direction the reference could sign", "H2: both directions"],
                            [[label, g["H1"][k]["n_vol"], g["H1"][k]["k_either"], g["H1"][k]["k_both"], g["H2"][k]["k_either"], g["H2"][k]["k_both"]] for k, label in AD_POPS]
                            + [[f"K1 at share {sh}", g["H1"]["K1_by_share"][sh]["n_vol"], g["H1"]["K1_by_share"][sh]["k_either"], g["H1"]["K1_by_share"][sh]["k_both"], g["H2"]["K1_by_share"][sh]["k_either"],
                                g["H2"]["K1_by_share"][sh]["k_both"]] for sh in g["H1"]["K1_by_share"]])
    head = ["Operating point", "Cut(s), from H1", "H1: K1 volumes of the family passing in both directions", "H2: the same", "H2: one-sided 95 % bound", "H2: passing in either", "H2: K1 at share 0.35 in both",
            "H2: yield by volume, K2 and K3", "H2: K4 at share 0.50", "H2: K5 at slopes 0.5 and 1.0", "H2, guard and gates of the reference: K1 of the family, either direction", "both directions",
            "H2, guard and gates, both directions: K2 and K3", "K4 at share 0.50", "K5 at slopes 0.5 and 1.0"]
    for fam in FAMILY_NAMES:
        k1 = FAMILY_K1[fam]
        meet = set(concl[fam]["operating_points_meeting_R2"])
        rows, rows_meet = [], []
        for t in ops_in_family(ad["operating_points"], fam):
            c1, c2 = t["H1"]["counts"], t["H2"]["counts"]
            w = c2["with_the_gates_of_the_reference"]
            row = [op_label(t), cuts_text(t), kn(c1[k1]["k_both"], c1[k1]["n_vol"]), kn(c2[k1]["k_both"], c2[k1]["n_vol"]), q(c2[k1]["upper95_both"], 4), c2[k1]["k_either"], kn(c2["K1_by_share"]["0.35"]["k_both"], c2["K1_by_share"]["0.35"]["n_vol"]),
                   both(c2["plain_K2_K3"]), both(c2["on_oblique_K4_share_0p50"]), both(c2["mild_tilt_K5_slopes_0p5_1"]), w[k1]["k_either"], w[k1]["k_both"], both(w["plain_K2_K3"]), both(w["on_oblique_K4_share_0p50"]),
                   both(w["mild_tilt_K5_slopes_0p5_1"])]
            rows.append(row)
            if t["name"] in meet:
                rows_meet.append(row)
        out[f"ad_ops_{fam}"] = table(head, rows)
        if rows_meet:
            out[f"ad_meeting_R2_{fam}"] = table(head, rows_meet)
    for tag, src in (("both", {fam: (v["name"], v["H1"]["counts"], v["H2"]["counts"]) for fam, v in ad["primary_both_directions_operating_points"].items()}),
                     ("freeze", {fam: (v["name"], v["H1"], v["H2"]) for fam, v in ad["the_primaries_of_the_freeze_in_detail"].items()})):
        for fam, (name, c1, c2) in src.items():
            op = next(t for t in ad["operating_points"] if t["name"] == name)
            rows = []
            for k, label in AD_POPS:
                rows.append([label, c1[k]["n_vol"]] + [x for c in (c1, c2) for x in (c[k]["k_either"], c[k]["k_both"], c["with_the_gates_of_the_reference"][k]["k_either"], c["with_the_gates_of_the_reference"][k]["k_both"])])
            for sh in c1["K1_by_share"]:
                rows.append([f"K1 at share {sh}", c1["K1_by_share"][sh]["n_vol"]] + [x for c in (c1, c2) for x in (c["K1_by_share"][sh]["k_either"], c["K1_by_share"][sh]["k_both"],
                                                                                                               c["with_the_gates_of_the_reference"]["K1_by_share"][sh]["k_either"], c["with_the_gates_of_the_reference"]["K1_by_share"][sh]["k_both"])])
            out[f"ad_{tag}_gated_{fam}"] = table([f"Volumes ({op_label(op)}, cut(s) {cuts_text(op)})", "in a half", "H1: guard passes in either direction", "H1: in both", "H1: guard and the gates of the reference, either direction",
                                                  "H1: guard and gates, both directions", "H2: guard passes in either direction", "H2: in both", "H2: guard and gates, either direction", "H2: guard and gates, both directions"], rows)
            d1, d2 = c1["detail"], c2["detail"]
            for key, short, what in (("K1_by_share_and_slope", "k1", "K1: share, slope in µm per voxel"), ("K4_by_share_and_direction", "k4", "K4: share, direction of the drift"), ("K5_by_slope_and_direction", "k5", "K5: slope, direction of the tilt"),
                                     ("K2_by_shift", "k2", "K2: shift in µm"), ("K1_by_lattice_position_and_noise", "k1_lattice_noise", "K1: lattice position, noise"),
                                     ("plain_and_mild_tilt_by_lattice_position_and_noise", "real_lattice_noise", "K2, K3 and K5 at slopes 0.5 and 1.0: lattice position, noise")):
                out[f"ad_{tag}_{short}_{fam}"] = table([what, "Volumes in a half", "H1: passing in either direction", "H1: in both", "H2: passing in either direction", "H2: in both"],
                                                      [[pretty(k), d1[key][k]["n_vol"], d1[key][k]["k_either"], knf(d1[key][k]["k_both"], d1[key][k]["n_vol"]), d2[key][k]["k_either"], knf(d2[key][k]["k_both"], d2[key][k]["n_vol"])] for k in d1[key]])
    return out


KD_OPS = (("the committed rule", "the committed rule"), ("primary of the freeze, all_shares", "primary of the freeze, all shares"),
          ("primary of the freeze, shares_0p50_to_0p80", "primary of the freeze, shares 0.50 to 0.80"),
          ("both-directions primary of the first addendum, all_shares", "both-directions primary, all shares"),
          ("both-directions primary of the first addendum, shares_0p50_to_0p80", "both-directions primary, shares 0.50 to 0.80"))
KD_SHORT = (("K2|15 um", "K2, static shift of 15 µm"), ("K2|18 um", "K2, static shift of 18 µm"), ("K3", "K3, shift of 18 µm beside static common structure"),
            ("K5|along|slope 0.5", "K5, tilted shift, 0.5 µm per voxel, along"), ("K5|along|slope 1", "K5, 1, along"), ("K5|along|slope 2", "K5, 2, along"), ("K5|across|slope 2", "K5, 2, across"),
            ("K5|along_opposing|slope 1", "K5, 1, opposing the shift"), ("K6|share 0.35", "K6, static common structure alone, share 0.35"), ("K6|share 0.80", "K6, share 0.80"), ("K0", "K0, unrelated sheets"))


def kinds_tables() -> dict[str, list[str]]:
    """The third tabulation fixed between the halves: each kind of real shift on its own (`n17_partd_kinds.json`)."""
    kd, plan = load("n17_partd_kinds.json"), load("n17_partd_kinds_plan.json")
    out: dict[str, list[str]] = {}

    def in_words(name: str) -> str:  # the name of an operating point without its at-sign
        cand, _, rest = name.partition("@")
        level, _, pop = rest.partition("|")
        return f"{cand.split('_')[0]} at {'its fixed cut' if level == 'fixed' else 'level ' + level}{', ' + pop if pop else ''}"

    out["kd_plan"] = table(["Operating point", "Which", "Cut-points (from the first half)"], [[words, in_words(kd["named_operating_points"][label]), "; ".join(q(c, 6) for c in kd["second_half"][label]["cuts"])] for label, words in KD_OPS])
    for half, key in (("h1", "first_half"), ("h2", "second_half")):
        t = kd[key]
        groups = list(t[KD_OPS[0][0]]["groups"])
        out[f"kd_guard_{half}"] = table(["Scenes: scene-directions in which the guard passes", "Scene-directions"] + [w for _, w in KD_OPS],
                                        [[g, t[KD_OPS[0][0]]["groups"][g]["scene_directions"]] + [knf(t[label]["groups"][g]["guard"], t[label]["groups"][g]["scene_directions"]) for label, _ in KD_OPS] for g in groups])
        for form in ("one", "guard2"):
            out[f"kd_{form}_{half}"] = table([f"Scenes: signable scene-directions in which the form `{form}` passes", "Signable"] + [w for _, w in KD_OPS],
                                             [[g, t[KD_OPS[0][0]]["groups"][g]["signable"]] + [knf(t[label]["groups"][g][form], t[label]["groups"][g]["signable"]) if t[label]["groups"][g]["signable"] else "n/a" for label, _ in KD_OPS]
                                              for g in groups])
    t = kd["second_half"]
    three = KD_OPS[:3]
    rows = []
    for g, words in KD_SHORT:
        c0 = t[three[0][0]]["groups"][g]
        rows.append([words, c0["scene_directions"]] + [knf(t[label]["groups"][g]["guard"], c0["scene_directions"]) for label, _ in three] + [c0["signable"]]
                    + [kn(t[label]["groups"][g]["one"], c0["signable"]) for label, _ in three])
    out["kd_short"] = table(["Scenes of the second half", "Scene-directions", "guard passes: the committed rule", "primary, all shares", "primary, shares 0.50 to 0.80", "Signable by the reference",
                             "of them passing: the committed rule", "primary, all shares", "primary, shares 0.50 to 0.80"], rows)
    out["kd_expectations"] = table(["", "Expectation", "Confidence I gave", "Outcome", "Numbers"],
                                   [[e["id"], e["statement"], e["confidence"], "held" if e["held"] else "**failed**", "`" + json.dumps(e["numbers"]).replace("|", "/") + "`"] for e in kd["expectations"]])
    assert plan["expectations"] == [{k: v for k, v in e.items() if k not in ("held", "numbers")} for e in kd["expectations"]]
    return out


def parth_proposal_tables() -> dict[str, list[str]]:
    """The arithmetic of the Part H proposal (`n17_parth_proposal.json`)."""
    pp = load("n17_parth_proposal.json")
    out: dict[str, list[str]] = {}
    m = pp["measured"]
    out["pp_measured"] = table(["Measured on this machine", "Seconds"], [
        ["the station lags of a volume, both directions (Part D)", q(m["seconds_of_the_station_lags_of_a_volume_[two directions]"], 2)],
        ["building a volume (Part D)", q(m["seconds_of_building_a_volume_[Part D]"], 2)],
        ["the full arm on a volume of cell 14, six rows with 99 surrogates (Stage 3)", q(m["seconds_of_the_full_arm_on_a_volume_of_cell_14_[six rows]"], 2)],
        ["building a slot of cell 14: one draw of textures and noise, eight volumes (Stage 3)", q(pp["stage_K"]["seconds_of_building_a_slot_[Stage 3]"], 2)],
        ["a slot of oblique structure, guard first", q(pp["stage_K"]["seconds_of_a_slot_guard_first"], 1)],
        ["the same with the full arm on every volume", q(pp["stage_K"]["seconds_of_a_slot_with_the_full_arm"], 1)]])
    per = pp["a_parent_of_schedule_b_[by cell: rows, volumes, seconds]"]
    out["pp_parent"] = table(["Cell", "Rows in a parent", "Volumes in a parent", "Seconds of the arm", "Seconds of the station lags"],
                             [[c, q(v["rows"], 0), q(v["volumes"], 0), q(v["seconds_of_the_arm"], 0), q(v["seconds_of_the_station_lags"], 0)] for c, v in per.items()])
    sy = pp["stage_Y"]
    rows = []
    for label, key in (("cells " + ", ".join(str(c) for c in sy["cells_the_yield_rules_are_read_on"]), "yield_cells_alone"),
                       ("the same and cells " + ", ".join(str(c) for c in sy["further_cells_[folds; real shifts on tilted sheets]"]), "with_the_further_cells")):
        for e in sy[key]:
            rows.append([label, e["parents"], e["rows"], e["volumes"], q(e["core_hours_of_the_arm"], 1), q(e["core_hours_of_the_station_lags"], 1), q(e["core_hours"], 1), q(e["hours_on_seven_workers"], 1)])
    out["pp_stage_y"] = table(["Stage Y", "Fresh parents", "Rows", "Volumes", "Core-hours of the arm", "of the station lags", "Core-hours", "Hours on seven workers"], rows)
    sk = pp["stage_K"]
    pass_rows = [["primary of Part D, " + fam.replace("_", " ").replace("0p", "0."), knf(v["K1_volumes_at_shares_0p50_to_0p80_in_which_a_direction_passes_[both halves]"][0], v["K1_volumes_at_shares_0p50_to_0p80_in_which_a_direction_passes_[both halves]"][1]),
                  q(v["upper95"], 4), knf(v["K1_volumes_at_share_0p35_in_which_a_direction_passes_[both halves]"][0], v["K1_volumes_at_share_0p35_in_which_a_direction_passes_[both halves]"][1])]
                 for fam, v in sk["how_often_the_primaries_of_part_d_let_oblique_structure_pass"].items()]
    lp = sk.get("how_often_the_light_intercept_guard_lets_oblique_structure_pass")
    if lp is not None:
        pass_rows.append(["the light intercept guard", knf(*lp["K1_volumes_at_shares_0p50_to_0p80_in_which_a_direction_passes_[both halves]"][:2]), q(lp["upper95"], 4), knf(*lp["K1_volumes_at_share_0p35_in_which_a_direction_passes_[both halves]"][:2])])
    out["pp_pass"] = table(["Guard, whatever the gates of the reference say", "Oblique-alone volumes at shares 0.50 to 0.80 in which a direction passes, both halves", "one-sided 95 % bound", "the same at a share of 0.35"], pass_rows)
    lean = "core_hours_guard_first_with_a_lean_extraction_[an estimate by the count of peaks, not measured]"
    out["pp_targets"] = table(["For", "Slots of oblique structure in it", "Chance of no false slot", "False slots per 10,000 at most", "Slots without one that show it (95 %)", "Volumes", "Core-hours, guard first",
                               "Hours on seven workers", "Core-hours with a lean extraction (an estimate)", "Core-hours with the full arm on every volume"],
                              [[e["for"], e["slots_of_oblique_structure_in_it"], q(e["chance_of_no_false_slot"], 1), q(e["rate_per_10000_slots"], 1), e["slots_without_a_false_SUPPORT_that_bound_the_rate_there_at_95"], e["volumes"],
                                q(e["core_hours_guard_first"], 1), q(e["hours_on_seven_workers_guard_first"], 1), q(e[lean], 1), q(e["core_hours_with_the_full_arm_on_every_volume"], 1)]
                               for e in sk["what_a_target_asks_for"]])
    out["pp_counts"] = table(["Blocks of " + f"{sk['block_of_slots']:,} slots", "Slots", "Volumes", "False slots found", "Per 10,000 slots: point", "one-sided 95 % bound", "Chance of a clean rehearsal at the point rate", "at the bound",
                              "Chance of 24 clean parents at the bound", "Core-hours, guard first"],
                             [[e["blocks"], e["slots"], e["volumes"], e["false_slots_found"], q(e["rate_per_10000_slots_point"], 1), q(e["rate_per_10000_slots_upper95"], 1), q(e["chance_of_a_clean_rehearsal_at_the_point_rate"], 2),
                               q(e["chance_of_a_clean_rehearsal_at_the_bound"], 2), q(e["chance_of_24_clean_parents_at_the_bound"], 2), q(e["core_hours_guard_first"], 1) if "core_hours_guard_first" in e else ""]
                              for e in sk["what_a_count_shows"]])
    pw = sk.get("what_a_true_rate_gives_[early stop at the second false slot]")
    if pw:
        out["pp_power"] = table(["A true rate that leaves a rehearsal clean with chance", "False slots per 10,000", "Blocks", "Slots", "False slots expected", "Chance of none", "of exactly one", "of two or more"],
                                [[q(e["true_rate_leaves_a_rehearsal_clean_with_chance"], 2), q(e["rate_per_10000_slots"], 2), e["blocks"], e["slots"], q(e["expected_false_slots"], 2), q(e["chance_of_no_false_slot"], 2),
                                  q(e["chance_of_exactly_one"], 2), q(e["chance_of_two_or_more"], 2)] for e in pw if e["blocks"] in (4, 7, 14)])
    if pp.get("options"):
        yk = "core_hours_stage_Y_[64 parents, the yield cells and the further cells]"
        out["pp_options"] = table(["Blocks of stage K", "Slots of stage K", "Core-hours: stage Y on 64 parents", "the calibration stratum", "the rest of stage K, guard first", "Core-hours in all", "Hours on seven workers",
                                    "Chance of a clean rehearsal at the 95 % bound: no false slot", "one false slot"],
                                   [[e["blocks_of_stage_K"], e["slots_of_stage_K"], q(e[yk], 1), q(e["core_hours_calibration_stratum"], 1), q(e["core_hours_rest_of_stage_K_guard_first"], 1), q(e["core_hours"], 1),
                                     q(e["hours_on_seven_workers"], 1), q(e["chance_of_a_clean_rehearsal_at_the_bound_if_no_false_slot"], 2), q(e["chance_of_a_clean_rehearsal_at_the_bound_if_one_false_slot"], 2)] for e in pp["options"]])
    cal = sk.get("calibration_stratum")
    if cal:
        names = {"exp1010_psdfb": "the reference", "x11g": "`x11g`", "x13c": "`x13c`"}
        seen = cal["seen_rows_of_stage_3_[volumes of cell 14 with a false SUPPORT, of all]"]
        exp = cal["volumes_with_a_false_SUPPORT_expected_in_the_stratum_at_the_seen_rates"]
        out["pp_calibration"] = table([f"A stratum of {cal['slots']:,} slots ({cal['volumes']:,} volumes) with the full arm on every row: {q(cal['core_hours_with_the_full_arm_on_every_volume'], 1)} core-hours",
                                       "Volumes of cell 14 with a false `SUPPORT` in the seen rows of Stage 3", "Expected in the stratum at that rate"],
                                      [[names[lay], kn(seen[lay][0], seen[lay][1]), q(exp[lay], 1)] for lay in seen])
    return out


def cost_tables() -> dict[str, list[str]]:
    """What each step cost, from the files the steps wrote themselves."""
    led, val, rl, rh = load("n17_d43_run_ledger.json"), load("n17_d43_validate.json"), load("n17_partd_runlog.json"), load("n17_partd_rehearsal.json")
    l1, l2 = load("n17_partd_run_ledger_H1.json"), load("n17_partd_run_ledger_H2.json")
    rows = [
        ["2", f"the counterfactual run of the audit: {led['units']} units, {led['observations']:,} observations, {led['workers']} workers", q(led["core_seconds_units"] / 3600.0, 2), q(led["seconds_wall_of_this_invocation"] / 3600.0, 2)],
        ["3", f"the rehearsal before the freeze: {rh['scene_directions']} scene-directions, one process", q(rh["seconds"] / 3600.0, 2), q(rh["seconds"] / 3600.0, 2)],
        ["3", f"Part D: {rl['distinct_units_logged_as_done']} units, {l1['scene_directions'] + l2['scene_directions']:,} scene-directions, {', '.join(str(w) for w in rl['workers'])} workers", q(rl["unit_seconds_sum"] / 3600.0, 2),
         q(rl["seconds_from_start_to_the_last_unit"] / 3600.0, 2)],
    ]
    if (HERE / "n17_d43_oracle_run_ledger.json").exists():
        lo = load("n17_d43_oracle_run_ledger.json")
        rows.insert(1, ["2", f"the same units under the law of the noise: {lo['units']} units, {lo['observations']:,} observations, {lo['workers']} workers", q(lo["core_seconds_units"] / 3600.0, 2), q(lo["seconds_wall_of_this_invocation"] / 3600.0, 2)])
    if (HERE / "n17_seen_guard_run_ledger.json").exists():
        lg = load("n17_seen_guard_run_ledger.json")
        wall = ""
        log = HERE / "n17_seen_guard_run.log"
        if log.exists():
            import datetime as _dt
            stamps = [ln[:20] for ln in log.read_text(encoding="utf-8").splitlines() if len(ln) > 20 and ln[4] == "-" and ln[10] == "T" and ln[19] == "Z"]
            if len(stamps) >= 2:
                t = [_dt.datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ") for x in (stamps[0], stamps[-1])]
                wall = q((t[1] - t[0]).total_seconds() / 3600.0, 2)
        rows.append(["section 6.7", f"the seen rows of Stage 3 rebuilt for the regression check: {lg['slots']:,} slots, {lg['volume_directions_computed']:,} volume-directions, station lags only",
                     q((lg["core_seconds"]["build"] + lg["core_seconds"]["station_lags"]) / 3600.0, 2), wall])
    return {"cost": table(["Item", "What ran", "Core-hours", "Hours of wall time"], rows)}


def runlog_tables() -> dict[str, list[str]]:
    rl = load("n17_partd_runlog.json")
    lo, md, hi = rl["unit_seconds_[least,median,most]"]
    b, s_, a = rl["seconds_sum_[build,station lags and stacks,arm]"]
    return {"pd_runlog": table(["The Part D run, from its own log", ""], [
        ["first line", f"`{rl['first_line']}`"], ["invocations", rl["invocations"]], ["workers", ", ".join(str(w) for w in rl["workers"])], ["units logged as done", rl["distinct_units_logged_as_done"]],
        ["last unit of the first half done", rl["last_unit_of_each_half_done_utc"]["H1"]], ["first unit of the second half done", rl["first_unit_of_H2_done_utc"]], ["last unit done", rl["last_unit_done_utc"]],
        ["hours from the start to the last unit", q(rl["seconds_from_start_to_the_last_unit"] / 3600.0, 2)], ["seconds a unit: least, median, most", f"{q(lo, 0)}, {q(md, 0)}, {q(hi, 0)}"],
        ["core-hours, all units", q(rl["unit_seconds_sum"] / 3600.0, 2)], ["of which building, station lags and stacks, the arm", f"{q(b / 3600.0, 2)}, {q(s_ / 3600.0, 2)}, {q(a / 3600.0, 2)}"],
        ["exit code of each invocation", ", ".join(str(e[0]) for e in rl["exit_lines_[code,time]"])]])}


# ------------------------------------------------------------------------------------------------------------------ step 3
def summary_cells(s: dict[str, Any], fam: str) -> list[str]:
    k1, k35 = s[FAMILY_K1[fam]], s["K1_share_0p35"]
    yp, yo, yt = s["plain_K2_K3"], s["on_oblique_K4_share_0p50"], s["mild_tilt_K5_slopes_0p5_1"]
    return [kn(k1["k_vol"], k1["n_vol"]), q(k1["upper95_vol"], 4), kn(k35["k_vol"], k35["n_vol"]), frac(yp["k_sd"], yp["n_sd"]), frac(yo["k_sd"], yo["n_sd"]), frac(yt["k_sd"], yt["n_sd"])]


SUMMARY_HEAD = ["K1 volumes passing, the family's shares", "one-sided 95 % bound", "K1 volumes passing at share 0.35", "yield, K2 and K3", "yield, K4 at share 0.50", "yield, K5 at slopes 0.5 and 1"]


def ops_in_family(ops: Sequence[dict[str, Any]], fam: str) -> list[dict[str, Any]]:
    keep = [t for t in ops if t["cut_population"] in ("none", fam)]
    return sorted(keep, key=lambda t: (int(t["candidate"].split("_")[0][1:]), LEVEL_ORDER[level_text(t)]))


def partd_tables(an: dict[str, Any], sel: dict[str, Any], fz: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    ops = an["operating_points"]
    out["pd_candidates"] = table(["", "Name in the files", "Passes when"], [[n.split("_")[0], f"`{n}`", " and ".join(f"`{c[0]}` {'at or above' if c[1] in ('above', 'ge', '>=') else 'below'} its cut" for c in conds)]
                                                                           for n, conds in fz["candidates"]["list_[name,conditions]"]])
    for fam in FAMILY_NAMES:
        rows = [[op_label(t), cuts_text(t)] + summary_cells(t["H1"], fam) + summary_cells(t["H2"], fam) for t in ops_in_family(ops, fam)]
        out[f"pd_ops_{fam}"] = table(["Operating point", "Cut(s), from H1"] + ["H1: " + h for h in SUMMARY_HEAD] + ["H2: " + h for h in SUMMARY_HEAD], rows)
        rows = [[op_label(t), cuts_text(t)] + summary_cells(t["H2"], fam) for t in ops_in_family(ops, fam)]
        out[f"pd_ops_h2_{fam}"] = table(["Operating point", "Cut(s), from H1"] + ["H2: " + h for h in SUMMARY_HEAD], rows)
        # the short form for the note; which rows it shows was fixed before the second half was read: the fixed cuts and the levels 0.99 and 0.999
        short = [t for t in ops_in_family(ops, fam) if t["level"] == "fixed" or float(t["level"]) in (0.99, 0.999)]
        k1 = FAMILY_K1[fam]
        rows = [[op_label(t), cuts_text(t), kn(t["H1"][k1]["k_vol"], t["H1"][k1]["n_vol"])] + summary_cells(t["H2"], fam) for t in short]
        out[f"pd_frontier_{fam}"] = table(["Operating point", "Cut(s), from H1", "H1: K1 volumes passing, the family's shares"] + ["H2: " + h for h in SUMMARY_HEAD], rows)

    pr, prs = an["primary_operating_points"], sel["primaries"]
    rows = []
    for fam, name in FAMILY_NAMES.items():
        p, s = pr[fam], prs[fam]
        if p is None:
            rows.append([name, "none", "", s["safety_bound_K1_volumes"], s["operating_points_in_the_family"], s["within_the_safety_bound"], s["rule_used"]])
            continue
        t = next(x for x in ops if x["name"] == p["name"])
        rows.append([name, op_label(t), cuts_text(t), s["safety_bound_K1_volumes"], s["operating_points_in_the_family"], s["within_the_safety_bound"], s["rule_used"]])
    out["pd_primaries"] = table(["Family", "Primary operating point", "Cut(s), from H1", "K1 volumes allowed on H1", "Operating points in the family", "Within that bound", "Rule used"], rows)
    rows = []
    for fam, name in FAMILY_NAMES.items():
        p = pr[fam]
        if p is None:
            continue
        for h in ("H1", "H2"):
            rows.append([name, h] + summary_cells(p[h], fam))
    out["pd_primary_halves"] = table(["Family", "Half"] + SUMMARY_HEAD, rows)

    def cnt(c: Optional[dict[str, Any]], vol: bool = False) -> str:
        if c is None:
            return "n/a"
        return f"{kn(c['k_vol'], c['n_vol'])} ({q(c['upper95_vol'], 4)})" if vol else knf(c["k_sd"], c["n_sd"])

    for fam in FAMILY_NAMES:
        p = pr[fam]
        if p is None:
            continue
        b = p["H2_breakdown"]
        rows = [["K1, all", cnt(b["K1_all"], True)]]
        for key, label in (("K1_by_share", "K1 at share"), ("K1_by_slope", "K1 at slope"), ("K1_by_oblique_direction", "K1, drift"), ("K1_by_lattice_position", "K1, lattice"), ("K1_by_noise_model", "K1, noise"),
                           ("K1_by_direction", "K1, direction"), ("K1_by_family", "K1, family"), ("K1_by_pitch", "K1, pitch"), ("K1_by_faint_corner", "K1, corner")):
            rows += [[f"{label} {pretty(g)}", cnt(c, True)] for g, c in b[key].items()]
        rows += [["K0 unrelated sheets", cnt(b["K0"], True)]] + [[f"K6 static common alone at share {g}", cnt(c, True)] for g, c in b["K6_by_share"].items()]
        out[f"pd_primary_safety_{fam}"] = table([f"H2, primary of the family {FAMILY_NAMES[fam]}: no correspondence", "Volumes passing in either direction (one-sided 95 % bound)"], rows)
        rows = [[f"K2 shift alone, {g} µm", cnt(c)] for g, c in b["K2_by_shift"].items()] + [["K3 shift beside static common", cnt(b["K3"])]]
        rows += [[f"K4 shift on oblique structure, share {g} (along and across)", cnt(c)] for g, c in b["K4_by_share"].items()]
        rows += [[f"K4 at share 0.50, drift {pretty(g)}", cnt(c)] for g, c in b["K4_by_direction_at_share_0p50"].items()]
        rows += [[f"K5 tilted shift, slope and direction {pretty(g)}", cnt(c)] for g, c in b["K5_by_slope_and_direction"].items()] + [["K5, all", cnt(b["K5_all"])]]
        rows += [[f"real shifts (K2, K3, K5), {pretty(g)}", cnt(c)] for g, c in b["real_shift_by_lattice_and_direction"].items()]
        rows += [[f"real shifts (K2, K3, K5), {pretty(g)}", cnt(c)] for g, c in b["real_shift_by_noise_model"].items()] + [[f"real shifts (K2, K3, K5), {pretty(g)}", cnt(c)] for g, c in b["real_shift_by_family"].items()]
        out[f"pd_primary_yield_{fam}"] = table([f"H2, primary of the family {FAMILY_NAMES[fam]}: real shifts", "Scene-directions passing"], rows)
        ss = b["K1_by_share_and_slope"]
        shares, slopes = sorted({k.split("|")[0] for k in ss}), sorted({k.split("|")[1] for k in ss}, key=float)
        out[f"pd_primary_share_slope_{fam}"] = table([f"H2, primary of the family {FAMILY_NAMES[fam]}: K1 volumes passing; rows share, columns slope in µm per voxel"] + slopes,
                                                     [[sh] + [kn(ss[f"{sh}|{sl}"]["k_vol"], ss[f"{sh}|{sl}"]["n_vol"]) if f"{sh}|{sl}" in ss else "n/a" for sl in slopes] for sh in shares])
        k4 = b["K4_by_share_slope_direction"]
        dirs = sorted({k.split("|")[2] for k in k4})
        out[f"pd_primary_k4_{fam}"] = table([f"H2, primary of the family {FAMILY_NAMES[fam]}: K4 scene-directions passing", "Slope"] + [f"drift {pretty(d)}" for d in dirs],
                                            [[f"share {sh}", sl] + [cnt(k4.get(f"{sh}|{sl}|{d}")) for d in dirs] for sh in sorted({k.split("|")[0] for k in k4}) for sl in sorted({k.split("|")[1] for k in k4}, key=float)])
        gg = b["where_every_gate_before_the_null_passed_and_the_gate_of_one_voxel_is_met"]
        rows = [["K1, all", cnt(gg["K1_all"])]] + [[f"K1 at share {g}", cnt(c)] for g, c in gg["K1_by_share"].items()] + [[KIND_NAMES[g], cnt(c)] for g, c in gg["real_shift_by_kind"].items()]
        out[f"pd_primary_gated_{fam}"] = table([f"H2, primary of the family {FAMILY_NAMES[fam]}: among scene-directions where every gate of the reference before the null passed and the gate of one voxel is met", "Passing"], rows)

    cn = an["conclusion_by_the_rules_of_the_freeze"]
    out["pd_conclusion"] = table(["Family", "Rule that applies", "Operating points meeting R1", "Operating points meeting R2"],
                                 [[FAMILY_NAMES[f], c["rule_that_applies"].split("_")[0], len(c["operating_points_meeting_R1"]), len(c["operating_points_meeting_R2"])] for f, c in cn.items()])
    by_name = {t["name"]: t for t in ops}
    for fam, c in cn.items():
        for rule in ("R1", "R2"):
            names = c[f"operating_points_meeting_{rule}"]
            out[f"pd_meeting_{rule}_{fam}"] = table(["Operating point", "Cut(s), from H1"] + ["H2: " + h for h in SUMMARY_HEAD], [[op_label(by_name[n]), cuts_text(by_name[n])] + summary_cells(by_name[n]["H2"], fam) for n in names]) if names else ["None."]

    about = {p["id"]: p["about"] for p in fz["predictions"]}
    conf = {p["id"]: p["confidence"] for p in fz["predictions"]}
    out["pd_predictions"] = table(["", "About", "Confidence I gave", "Outcome", "Parts that failed"],
                                  [[p["id"], about[p["id"]], conf[p["id"]], "held" if p["held"] else "**failed**", "; ".join(k for k, v in p["parts"].items() if not v) or "none"] for p in an["predictions"]])
    out["pd_prediction_numbers"] = table(["", "Numbers it is judged on"], [[p["id"], "`" + json.dumps(p["numbers"]).replace("|", "/").replace("@", " at level ") + "`"] for p in an["predictions"]])

    dist = an["distributions_[kind|share|slope|direction][statistic]"]

    def dist_table(stat: str, groups: Sequence[str], places: int) -> list[str]:
        rows = []
        for g in groups:
            if g not in dist:
                continue
            d = dist[g][stat]
            pc = d.get("percentiles_[5,25,50,75,95,99]")
            rows.append([g, d["rows"], d["available"]] + ([q(x, places) for x in pc] + [q(d["min"], places), q(d["max"], places)] if pc else ["n/a"] * 8))
        return table([f"`{stat}`", "Scene-directions", "Available", "5th", "25th", "median", "75th", "95th", "99th", "min", "max"], rows)

    pooled = [g for g in dist if g.endswith("|all") or g.endswith("all slopes and directions") or g.startswith(("K2_shift_alone|", "K3_shift", "K6_static_common_alone|share"))]
    pooled = sorted(set(pooled))
    for stat, places in (("st_dint", 4), ("sd_dint", 4), ("st_sv", 4), ("pl25_d0_vx", 3), ("d5_d0_vx", 3), ("arm_line_d_vx", 3), ("pl25_g_um_per_vx", 3), ("pl25_asym_um_per_vx", 3), ("zs25", 3), ("st_free_d0_vx", 3), ("dilution", 3),
                         ("drift_excess_um_per_vx", 3), ("w_drift_um_per_vx", 3), ("w_coherence_375", 3), ("dx_corr_44", 3), ("dx_h_um_per_vx", 3), ("dx_e_um", 2), ("r1", 3), ("r2", 3), ("r_max", 3), ("r_min", 3), ("x_corr00", 3), ("x_corr_mean", 3), ("w_inconsistency_um_per_vx", 3), ("hx_spread_00_um", 2), ("hx_spread_44_um", 2)):
        out[f"pd_dist_{stat}"] = dist_table(stat, pooled, places)
    fine = sorted(g for g in dist if g not in pooled and g.count("|") >= 2)
    for stat, places in (("st_dint", 4), ("pl25_d0_vx", 3), ("drift_excess_um_per_vx", 3), ("dilution", 3), ("r1", 3)):
        out[f"pd_dist_by_scene_{stat}"] = dist_table(stat, fine, places)

    # a short form for the note: medians by scene; its rows and columns were fixed before the second half was read
    env_rows = (("K2_shift_alone|18 um", "K2, static shift of 18 µm"), ("K3_shift_beside_static_common", "K3, shift beside static common structure"),
                ("K5_tilted_shift|slope 1|along", "K5, tilted shift, 1 µm per voxel, along"), ("K5_tilted_shift|slope 2|along", "K5, 2, along"), ("K5_tilted_shift|slope 2|across", "K5, 2, across"),
                ("K5_tilted_shift|slope 2|along_opposing", "K5, 2, opposing the shift"),
                ("K1_oblique_alone|share 0.35|slope 2|along", "K1, oblique alone, share 0.35, 2 µm per voxel, along"), ("K1_oblique_alone|share 0.50|slope 0.5|along", "K1, share 0.50, 0.5, along"),
                ("K1_oblique_alone|share 0.50|slope 2|along", "K1, share 0.50, 2, along"), ("K1_oblique_alone|share 0.50|slope 2|across", "K1, share 0.50, 2, across"),
                ("K1_oblique_alone|share 0.80|slope 2|along", "K1, share 0.80, 2, along"),
                ("K4_shift_on_oblique|share 0.50|slope 2|along", "K4, shift on oblique, share 0.50, 2, along"), ("K4_shift_on_oblique|share 0.50|slope 2|across", "K4, share 0.50, 2, across"),
                ("K4_shift_on_oblique|share 0.50|slope 2|along_opposing", "K4, share 0.50, 2, opposing the shift"),
                ("K6_static_common_alone|share 0.35", "K6, static common structure alone, share 0.35"), ("K0_unrelated", "K0, unrelated sheets"))
    env_cols = (("x_corr00", 3), ("pl25_g_um_per_vx", 2), ("w_drift_um_per_vx", 2), ("drift_excess_um_per_vx", 3), ("pl25_d0_vx", 2), ("st_dint", 4), ("w_coherence_375", 3))
    rows = []
    for g, words in env_rows:
        if g not in dist:
            continue
        row = [words, dist[g]["st_dint"]["rows"]]
        for stat, places in env_cols:
            pc = dist[g][stat].get("percentiles_[5,25,50,75,95,99]")
            row.append("n/a" if not pc else q(pc[2], places))
        rows.append(row)
    out["pd_envelope_short"] = table(["Scenes (medians over scene-directions)", "Scene-directions", "correlation at the central pair", "lag gained per voxel of separation, µm (`pl25_g`)", "drift inside a side, µm per voxel (`w_drift`)",
                                      "their difference (`drift_excess`)", "lag at zero separation, voxels (`pl25_d0`)", "`st_dint`", "coherence inside a side at 3.75 voxels"], rows)

    rt = an["ratios"]
    rows = []
    for g in sorted(rt):
        e = rt[g]
        if not (g.endswith("|all") or g.endswith("all slopes") or g.startswith(("K2_", "K3_", "K5_"))):
            continue
        pc = e.get("first_ratio_percentiles_[5,25,50,75,95]")

        def sh(key: str) -> str:
            return knf(e[key]["k"], e[key]["n"]) if key in e else "n/a"

        rows.append([g, e["scene_directions"], e["every_gate_before_the_null_passed"], e["anchor_stage_reached"], e["first_ratio_formed"], "n/a" if not pc else q(pc[0], 3), "n/a" if not pc else q(pc[2], 3), "n/a" if not pc else q(pc[4], 3),
                     sh("first_ratio_below_-0p25"), sh("first_ratio_below_-1"), sh("first_ratio_below_0p25"), e["both_ratios_formed"], sh("smaller_ratio_below_-0p25"), sh("both_below_0p25_(the committed rule)"), sh("both_within_0p25_(two-sided)")])
    out["pd_ratios"] = table(["Scenes", "Scene-directions", "Every gate before the null passed", "Anchor stage reached", "First ratio formed", "5th", "median", "95th", "first ratio below -0.25", "below -1", "below 0.25 (passes one-sided)",
                              "Both ratios formed", "smaller below -0.25", "both below 0.25 (the committed rule)", "both within 0.25 (two-sided)"], rows)

    # a short form for the note; its rows were fixed before the second half was read
    short_rows = (("K2_shift_alone|18 um", "K2, static shift of 18 µm"), ("K3_shift_beside_static_common", "K3, shift beside static common structure"),
                  ("K5_tilted_shift|slope 0.5|along", "K5, tilted shift, drift along the shift, 0.5 µm per voxel"), ("K5_tilted_shift|slope 1|along", "the same, 1"), ("K5_tilted_shift|slope 2|along", "the same, 2"),
                  ("K5_tilted_shift|slope 3|along", "the same, 3"), ("K5_tilted_shift|slope 0.5|along_opposing", "K5, tilted shift, drift opposing the shift, 0.5 µm per voxel"),
                  ("K5_tilted_shift|slope 1|along_opposing", "the same, 1"), ("K5_tilted_shift|slope 2|along_opposing", "the same, 2"), ("K5_tilted_shift|slope 3|along_opposing", "the same, 3"),
                  ("K1_oblique_alone|share 0.50|slope 0.5|along", "K1, oblique alone, share 0.50, along, 0.5 µm per voxel"), ("K1_oblique_alone|share 0.50|slope 1|along", "the same, 1"),
                  ("K1_oblique_alone|share 0.50|slope 2|along", "the same, 2"), ("K1_oblique_alone|share 0.50|slope 3|along", "the same, 3"), ("K1_oblique_alone|all", "K1, every share, slope and direction"),
                  ("K6_static_common_alone|share 0.35", "K6, static common structure alone, share 0.35"), ("K0_unrelated", "K0, unrelated sheets"))
    rows = []
    for g, words in short_rows:
        if g not in rt:
            continue
        e = rt[g]
        pc = e.get("first_ratio_percentiles_[5,25,50,75,95]")

        def sh2(key: str) -> str:
            return knf(e[key]["k"], e[key]["n"]) if key in e else "n/a"

        rows.append([words, kn(e["first_ratio_formed"], e["scene_directions"]), "n/a" if not pc else q(pc[0], 2), "n/a" if not pc else q(pc[2], 2), "n/a" if not pc else q(pc[4], 2), sh2("first_ratio_below_-0p25"),
                     sh2("both_below_0p25_(the committed rule)"), sh2("both_within_0p25_(two-sided)")])
    out["pd_ratios_short"] = table(["Scenes", "First ratio formed, of scene-directions", "5th percentile", "median", "95th percentile", "first ratio below -0.25", "both ratios below 0.25 (the committed rule), of rows with both",
                                    "both within 0.25 of zero (two-sided)"], rows)

    lm = an["lag_matrices_5x5"]
    offs = ["0", "0.75", "1.75", "2.75", "3.75"]

    def lag_table(g: str, key: str, title: str, places: int) -> list[str]:
        if g not in lm or key not in lm[g]:
            return ["Not available."]
        mm = lm[g][key]
        return table([f"{title}: {g} ({lm[g]['scene_directions']:,} scene-directions); rows d_A, columns d_B, voxels"] + offs, [[offs[i]] + [q(x, places) for x in mm[i]] for i in range(5)])

    for g in sorted(lm):
        tag = g.replace("|", "_").replace(" ", "_").replace(".", "p")
        key = "median_lag_along_the_built_shift_um_[d_A major, d_B minor]" if g.startswith(("K2", "K3", "K4", "K5")) else "median_lag_along_the_built_drift_um_[d_A major, d_B minor]"
        out[f"pd_lag_{tag}"] = lag_table(g, key, "Median lag along the built shift, µm" if "shift" in key else "Median lag along the built drift, µm", 2)
        if g.startswith(("K4", "K5")):
            out[f"pd_lagdrift_{tag}"] = lag_table(g, "median_lag_along_the_built_drift_um_[d_A major, d_B minor]", "Median lag along the built drift, µm", 2)
        out[f"pd_corr_{tag}"] = lag_table(g, "median_corr_at_the_peak_[d_A major, d_B minor]", "Median correlation at the peak", 3)

    bc = an["by_lattice_position_direction_and_noise_model"]
    rows = []
    for cmb in sorted(bc):
        for kind in ("K1_oblique_alone", "K2_shift_alone", "K4_shift_on_oblique", "K5_tilted_shift"):
            e = bc[cmb][kind]
            rows.append([pretty(cmb), KIND_NAMES[kind], e["scene_directions"], e["every_gate_before_the_null_passed"], e["anchor_stage"], q(e["median_x_corr00"], 3), q(e["median_pl25_d0_vx"], 3), q(e["median_st_dint"], 4)])
    out["pd_by_combination"] = table(["Lattice position, direction, noise model", "Kind", "Scene-directions", "Every gate before the null passed", "Anchor stage reached", "median `x_corr00`", "median `pl25_d0_vx`", "median `st_dint`"], rows)
    kg = an["K1_rows_where_every_gate_before_the_null_passed"]
    out["pd_k1_gated"] = table(["K1 scene-directions of both halves", "Every gate before the null passed", "and the gate of one voxel met"],
                               [["all", kg["all"], kg["and_gate_of_one_voxel_met"]]] + [[f"share {g}", v[0], v[1]] for g, v in kg["by_share_[gates passed, and one voxel]"].items()])
    return out


def run_tables(an: dict[str, Any], fz: dict[str, Any]) -> dict[str, list[str]]:
    rows = []
    for h in ("H1", "H2"):
        led = an["run_ledgers"][h]
        rows.append([h, led["units"], led["volumes"], led["scene_directions"], ", ".join(led["resolved_backend"]), led["rows_whose_arm_raised"], led["rows_without_a_full_stack"], led["streams_with_more_than_one_volume"],
                     q(led["core_seconds"]["units"] / 3600.0, 2), q(led["core_seconds"]["build"] / 3600.0, 2), q(led["core_seconds"]["station_lags"] / 3600.0, 2), q(led["core_seconds"]["arm"] / 3600.0, 2), led["clean"]])
    return {"pd_run": table(["Half", "Units", "Volumes", "Scene-directions", "Backend", "Rows whose arm raised", "Rows without a full stack", "Streams with more than one volume", "Core-hours", "of which building",
                             "of which station lags and stacks", "of which the arm", "Clean"], rows)}


SECTIONS: list[tuple[str, list[str]]] = [
    ("1. Sync and digest gate", ["sync_claims"]),
    ("2. Decision 43 audit: the expectations", ["d43_expectations"]),
    ("2.1 The committed row tables", ["d43_committed", "d43_flat_columns", "d43_equal_pitch"]),
    ("2.2 The covariance", ["d43_variance_short", "d43_variance", "d43_numerators"]),
    ("2.3 The Stage 6 gate under three covariances", ["d43_gate_short", "d43_gate"]),
    ("2.4 What the change does to the decisions", ["d43_all_rows", "d43_asymmetry", "d43_cell14", "d43_cell14_scenes", "d43_other_cells", "d43_other_cells_by_cell", "d43_regression", "d43_regression_rows"]),
    ("2.5 The run", ["d43_run"]),
]
ORACLE_SECTION = ("2.6 An addition: every layer under the covariance of the law of the noise", ["d43o_expectations", "d43o_all_rows", "d43o_asymmetry", "d43o_cell14", "d43o_cell14_scenes", "d43o_other_cells", "d43o_other_cells_by_cell",
                                                                                              "d43o_regression", "d43o_regression_rows", "d43o_run"])
ORACLE_WIDTH_SECTION = ("2.7 After the reading of that run (post hoc): where else the covariance acts",
                        ["d43o_width", "d43o_width_counts_cf", "d43o_width_reasons_cf", "d43o_width_counts_old", "d43o_width_reasons_old"])


def collect() -> dict[str, list[str]]:
    tables = {**sync_tables(), **audit_tables()}
    if (HERE / "n17_d43_oracle_analysis.json").exists():
        tables.update(audit_oracle_tables())
    if (HERE / "n17_seen_ratios.json").exists():
        tables.update(seen_ratio_tables())
    if (HERE / "n17_seen_cell14.json").exists():
        tables.update(seen_cell14_tables())
    if (HERE / "n17_seen_pairs.json").exists():
        tables.update(seen_pairs_tables())
    if (HERE / "n17_parth_basis.json").exists():
        tables.update(parth_basis_tables())
    if (HERE / "n17_partd_addendum.json").exists():
        tables.update(addendum_tables())
    if (HERE / "n17_seen_rules_bothdir.json").exists():
        tables.update(seen_rules_tables())
    if (HERE / "n17_partd_addendum2.json").exists():
        tables.update(addendum2_tables())
    if (HERE / "n17_partd_posthoc.json").exists():
        tables.update(posthoc_tables())
    if (HERE / "n17_partd_kinds.json").exists():
        tables.update(kinds_tables())
    if (HERE / "n17_parth_proposal.json").exists():
        tables.update(parth_proposal_tables())
    if (HERE / "n17_seen_guard.json").exists():
        tables.update(seen_guard_tables())
    if (HERE / "n17_followup.json").exists():
        tables.update(followup_tables())
    if (HERE / "n17_partd_analysis.json").exists():
        an, sel, fz = load("n17_partd_analysis.json"), load("n17_partd_selected.json"), load("n17_partd_freeze.json")
        tables.update(run_tables(an, fz))
        tables.update(runlog_tables())
        tables.update(cost_tables())
        tables.update(partd_tables(an, sel, fz))
    return tables


def partd_sections(tables: dict[str, list[str]]) -> list[tuple[str, list[str]]]:
    if "pd_conclusion" not in tables:
        return []
    names = sorted(tables)
    return [
        ("3. Round 10.12 Part D: the run", ["pd_run", "pd_runlog", "cost"]),
        ("3.1 The candidates and the primary operating points", ["pd_candidates", "pd_primaries", "pd_primary_halves", "pd_conclusion"] + [n for n in names if n.startswith("pd_meeting_")]),
        ("3.2 The primary operating points on the second half", [n for n in names if n.startswith(("pd_primary_safety_", "pd_primary_share_slope_", "pd_primary_yield_", "pd_primary_k4_", "pd_primary_gated_"))]),
        ("3.3 Every operating point, both halves", ["pd_ops_all_shares", "pd_ops_shares_0p50_to_0p80", "pd_frontier_all_shares", "pd_frontier_shares_0p50_to_0p80"]),
        ("3.4 The predictions", ["pd_predictions", "pd_prediction_numbers"]),
        ("3.5 Distributions, pooled", ["pd_envelope_short"] + [n for n in names if n.startswith("pd_dist_") and not n.startswith("pd_dist_by_scene_")]),
        ("3.6 Distributions by scene", [n for n in names if n.startswith("pd_dist_by_scene_")]),
        ("3.7 The lag-drop ratios of the arm", ["pd_ratios", "pd_ratios_short", "pd_k1_gated", "pd_by_combination"]),
        ("3.8 The 5 x 5 matrices", [n for n in names if n.startswith(("pd_lag_", "pd_lagdrift_", "pd_corr_"))]),
        ("3.9 Post hoc: ratios far below zero in the committed rows of Stage 3 (seen worlds)", [n for n in ("sr_decisions", "sr_first_ratio") if n in tables]),
        ("3.10 Outside the freeze, fixed before any row was read: the rows the reference could sign, the committed rule beside each candidate, the primaries by parent", [n for n in names if n.startswith("ph_")]),
        ("3.11 For the size of Part H: oblique structure in the committed rows of Stage 3, by volume (seen worlds)", [n for n in ("sc_layers", "sc_proposals", "sc_sizes", "sc_bounds") if n in tables]),
        ("3.12 Outside the freeze, fixed between the two halves: the guard asked of both directions of a volume", [n for n in names if n.startswith("ad_")]),
        ("3.12b Outside the freeze, fixed between the two halves: three forms of asking a guard of the two directions", [n for n in names if n.startswith("ad2_")]),
        ("3.12c Outside the freeze, fixed between the two halves: each kind of real shift on its own", [n for n in names if n.startswith("kd_")]),
        ("3.13 The committed rows of Stage 3 by pair of directions, and the committed stop rules with a both-directions form of each layer (seen worlds)", [n for n in ("sp_layers", "sp_cells", "sp_x13c_false", "rb_forms", "rb_correlated") if n in tables]),
        ("3.14 For the Part H proposal: where the layers signed oblique structure in the committed rows of Stage 3, and what a row cost (seen worlds)", [n for n in ("hb_share_slope", "hb_share_family", "hb_seconds") if n in tables]),
        ("3.15 A regression check: operating points of Part D as the guard on the seen rows of Stage 3, read by the committed scorer (a replay, nothing new drawn)", [n for n in names if n.startswith("sg_")]),
        ("3.15b Post hoc, after the regression check failed its yield expectations: which half of the guard refuses, and two more rules (seen rows and the rows of Part D; nothing drawn, no cut fixed)", [n for n in names if n.startswith("fu_")]),
        ("3.16 The Part H proposal: sizes and costs (arithmetic on measured seconds; nothing drawn)", [n for n in ("pp_measured", "pp_parent", "pp_stage_y", "pp_pass", "pp_targets", "pp_counts", "pp_power", "pp_calibration", "pp_options") if n in tables]),
    ]


def main() -> None:
    tables = collect()
    lines = ["# Note 017: the tables behind it", "", "Generated by `write_note017_results.py` from the result files of this folder. Development only; `0.00 CU`; nothing here is a validation result.",
             "Fractions are given to three places, half rounded up, from the two counts. A table is named in backticks above it; Note 017 quotes tables by these names.", ""]
    used: set[str] = set()
    for title, names in SECTIONS + ([ORACLE_SECTION] if "d43o_run" in tables else []) + ([ORACLE_WIDTH_SECTION] if "d43o_width" in tables else []) + partd_sections(tables):
        lines += [f"## {title}", ""]
        for n in names:
            lines += [f"`{n}`", ""] + tables[n] + [""]
            used.add(n)
    rest = sorted(set(tables) - used)
    if rest:
        lines += ["## Further tables", ""]
        for n in rest:
            lines += [f"`{n}`", ""] + tables[n] + [""]
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}: {len(tables)} tables, {len(lines)} lines")


if __name__ == "__main__":
    main()
