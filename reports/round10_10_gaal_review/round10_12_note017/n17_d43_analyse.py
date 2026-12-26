"""Note 017, step 2: the analysis of the Decision 43 audit.  Reads the tables `n17_d43_audit.py run` wrote and the committed rows of
Notes 013 and 015; builds nothing, draws nothing.  0.00 CU.

Three covariances are compared on every main call of the arm that reached Stage 6:
  code      what `_joint_multistation_pair_cov` returns
  smoothed  the covariance of the smoothed station fields under the noise model the code itself assumes (white, or its separable
            exponential with the lengths it estimated); this one was PUT IN for the re-run of every layer
  oracle    the covariance of the smoothed station fields under the law the builder drew the noise from, with the true voxel
            variance (a diagnostic only: an evaluator cannot know it)

Run:  python -B -W error::RuntimeWarning n17_d43_analyse.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n17_d43_audit as A  # noqa: E402

STEM = A.STEM
COMBOS = A.COMBOS
LAYERS = A.LAYERS
SUPPRESSED = (1, 2)  # on centres B_to_A, half way A_to_B
WHITE, CORR = "white", "correlated_gaussian_sigma_0p6_vx"


def fl(s: Any) -> np.ndarray:
    return np.array([float(x) for x in str(s).split("|")], dtype=np.float64)


def q(v: Any, p: float) -> float:
    return float(np.percentile(np.asarray(v, dtype=np.float64), p))


def med(v: Any) -> Any:
    v = [float(x) for x in v]
    return None if not v else round(float(np.median(v)), 4)


def r3(x: float) -> float:
    return round(float(x), 3)


def combo_of(r: dict[str, Any]) -> int:
    return COMBOS.index((A.LAT[r["lattice_position"]], r["direction"]))


def signed(v: Any) -> bool:
    return v in ("SUPPORT", "CONTRADICT")


def main() -> None:
    import n13_stage3a as S

    exp = json.loads(A.EXPECT.read_text(encoding="utf-8"))
    led = json.loads((HERE / f"{STEM}_run_ledger.json").read_text(encoding="utf-8"))
    assert led["clean"], "the run ledger is not clean"
    new_rows = S.read_table(HERE / f"{STEM}_rows.csv", HERE / f"{STEM}_rows_schema.json")
    s6_rows = S.read_table(HERE / f"{STEM}_stage6.csv", HERE / f"{STEM}_stage6_schema.json")
    cols = ["parent_idx", "family", "cell", "pitch_um", "obs_index_in_slot", "lattice_position", "noise_model", "direction", "realized_truth_class", "common_variance_share", "slope_um_per_vx", "subcase_label", "volume_sha256_16", "obs_digest"]
    for lay in LAYERS:
        cols += [f"{lay}_verdict", f"{lay}_reason"]
    old = {A.key_of_row(r): r for r in A.read_committed(cols, sorted(set(A.PARENTS) | {p for p, _, _, _ in A.EXTRA_SLOTS}))}
    extra_keys = {(p, f, round(pi, 3)) for p, f, pi, _ in A.EXTRA_SLOTS}

    def is_extra(r: dict[str, Any]) -> bool:
        return (int(r["parent_idx"]), str(r["family"]), round(float(r["pitch_um"]), 3)) in extra_keys and int(r["parent_idx"]) not in A.PARENTS

    main_rows = [r for r in new_rows if not is_extra(r)]
    extra_rows = [r for r in new_rows if is_extra(r)]
    s6 = {A.key_of_row(r): r for r in s6_rows}
    assert len(main_rows) == 8256 and len(extra_rows) == 96, (len(main_rows), len(extra_rows))
    pairs = [(old[A.key_of_row(r)], r) for r in main_rows]
    assert all(o["obs_digest"] == n["obs_digest"] for o, n in pairs)
    out: dict[str, Any] = {"what": "Note 017, step 2: the analysis of the Decision 43 audit (seen worlds of 1069700|10697005; 16 parents of Stage 3a, cells 2, 3, 10, 14, 16, 19; two regression slots apart). 0.00 CU.",
                           "order_of_the_four_combinations": [f"{a} {b}" for a, b in COMBOS], "observations": len(main_rows), "rows_per_combination": [sum(1 for r in main_rows if combo_of(r) == i) for i in range(4)]}

    # ----------------------------------------------------------------------------------------------- the 16 parents as they are now
    now: dict[str, Any] = {}
    for lay in LAYERS:
        now[lay] = {"signed": [sum(1 for o, _ in pairs if combo_of(o) == i and signed(o[f"{lay}_verdict"])) for i in range(4)],
                    "even_profile_reason": [sum(1 for o, _ in pairs if combo_of(o) == i and o[f"{lay}_reason"] == A.EVEN_REASON) for i in range(4)],
                    "odd_profile_reason": [sum(1 for o, _ in pairs if combo_of(o) == i and o[f"{lay}_reason"] == A.ODD_REASON) for i in range(4)]}
    new: dict[str, Any] = {}
    for lay in LAYERS:
        new[lay] = {"signed": [sum(1 for _, n in pairs if combo_of(n) == i and signed(n[f"{lay}_verdict"])) for i in range(4)],
                    "even_profile_reason": [sum(1 for _, n in pairs if combo_of(n) == i and n[f"{lay}_reason"] == A.EVEN_REASON) for i in range(4)],
                    "odd_profile_reason": [sum(1 for _, n in pairs if combo_of(n) == i and n[f"{lay}_reason"] == A.ODD_REASON) for i in range(4)]}
    out["all_sample_rows_by_layer_with_the_code_s_sigma"] = now
    out["all_sample_rows_by_layer_with_sigma_of_the_smoothed_fields"] = new

    def spread(v: list[int]) -> Any:
        return None if min(v) == 0 else r3(max(v) / min(v))

    out["asymmetry_of_the_reference_[largest_over_smallest_of_the_four]"] = {
        "signed_now": spread(now["exp1010_psdfb"]["signed"]), "signed_changed": spread(new["exp1010_psdfb"]["signed"]),
        "even_profile_reason_now": spread(now["exp1010_psdfb"]["even_profile_reason"]), "even_profile_reason_changed": spread(new["exp1010_psdfb"]["even_profile_reason"]),
        "odd_profile_reason_now": spread(now["exp1010_psdfb"]["odd_profile_reason"]), "odd_profile_reason_changed": spread(new["exp1010_psdfb"]["odd_profile_reason"])}

    # ----------------------------------------------------------------------------------------------- the main calls that reached Stage 6
    calls = [(n, s6[A.key_of_row(n)]) for n in main_rows if s6[A.key_of_row(n)]["main_call_reached_stage6"]]
    out["main_calls_that_reached_stage6"] = {"all": len(calls), "by_combination": [sum(1 for n, _ in calls if combo_of(n) == i) for i in range(4)],
                                             "by_noise_model_and_combination": {nm: [sum(1 for n, _ in calls if combo_of(n) == i and n["noise_model"] == nm) for i in range(4)] for nm in (WHITE, CORR)}}

    def ratios(n: dict[str, Any], s: dict[str, Any]) -> dict[str, float]:
        scale = float(s["true_var"]) / float(s["bg_var"])
        d: dict[str, float] = {}
        for eo in ("e", "o"):
            code = fl(s[f"diag_{eo}_code"]) * scale
            d[f"oracle_over_code_{eo}"] = float(np.mean(fl(s[f"diag_{eo}_oracle"]) / code))
            d[f"smoothed_over_oracle_{eo}"] = float(np.mean(fl(s[f"diag_{eo}_smoothed"]) / fl(s[f"diag_{eo}_oracle"])))
            d[f"code_mean_{eo}"] = float(np.mean(code))
            d[f"oracle_mean_{eo}"] = float(np.mean(fl(s[f"diag_{eo}_oracle"])))
            d[f"realised_mean_{eo}"] = float(np.mean(fl(s[f"noise_second_moment_{eo}"])))
            d[f"code_lambda0_over_code_{eo}"] = float(np.mean(fl(s[f"diag_{eo}_code_lambda0"]) / fl(s[f"diag_{eo}_code"])))
        return d

    rat = [(n, s, ratios(n, s)) for n, s in calls]
    model = {(round(float(m["pitch_um"]), 3), m["lattice"], m["direction"]): m for m in exp["model"]["rows"]}

    # X2 and X5: the variance the smoothed fields have, over the variance the code assumes (true voxel variance put in)
    var_tab: dict[str, Any] = {}
    x2_ok = True
    x2_detail = []
    for nm in (WHITE, CORR):
        for pitch in A.PITCHES:
            for i, cb in enumerate(COMBOS):
                sub = [(n, s, d) for n, s, d in rat if n["noise_model"] == nm and combo_of(n) == i and abs(float(n["pitch_um"]) - pitch) < 1e-9]
                if not sub:
                    continue
                slots = len({(n["parent_idx"], n["family"], n["cell"], n["volume_sha256_16"]) for n, _, _ in sub})
                e: dict[str, Any] = {"main_calls": len(sub), "distinct_noise_volumes": slots}
                for eo in ("e", "o"):
                    e[f"exact_over_code_{eo}_median"] = med([d[f"oracle_over_code_{eo}"] for _, _, d in sub])
                    e[f"realised_over_code_{eo}_pooled"] = r3(sum(d[f"realised_mean_{eo}"] for _, _, d in sub) / sum(d[f"code_mean_{eo}"] for _, _, d in sub))
                    e[f"realised_over_exact_{eo}_pooled"] = r3(sum(d[f"realised_mean_{eo}"] for _, _, d in sub) / sum(d[f"oracle_mean_{eo}"] for _, _, d in sub))
                    e[f"smoothed_code_model_over_exact_{eo}_median"] = med([d[f"smoothed_over_oracle_{eo}"] for _, _, d in sub])
                if nm == WHITE:
                    m = model[(round(pitch, 3), cb[0], cb[1])]
                    e["model_true_over_code"] = round(float(m["true_over_code"]), 4)
                    for eo in ("e", "o"):
                        meas = e[f"realised_over_code_{eo}_pooled"]
                        within = abs(meas / e["model_true_over_code"] - 1.0) <= 0.20 and meas > 1.1
                        e[f"realised_{eo}_within_20_percent_of_the_model_and_above_1p1"] = bool(within)
                        x2_ok = x2_ok and within
                        x2_detail.append([pitch, f"{cb[0]} {cb[1]}", eo, meas, e["model_true_over_code"], bool(within)])
                var_tab[f"{nm}|{pitch}|{cb[0]} {cb[1]}"] = e
    out["variance_of_the_smoothed_fields_over_what_the_code_assumes"] = var_tab
    exact_white = {f"{cb[0]} {cb[1]}": med([d["oracle_over_code_e"] for n, _, d in rat if n["noise_model"] == WHITE and combo_of(n) == i]) for i, cb in enumerate(COMBOS)}
    exact_corr = {f"{cb[0]} {cb[1]}": med([d["oracle_over_code_e"] for n, _, d in rat if n["noise_model"] == CORR and combo_of(n) == i]) for i, cb in enumerate(COMBOS)}
    out["X2"] = {"holds": bool(x2_ok), "rows_[pitch,combination,field,measured,model,within]": x2_detail, "exact_over_code_even_field_median_by_combination_white": exact_white,
                 "smallest_exact_over_code_white": min(v for v in exact_white.values()), "all_four_above_1": bool(all(v > 1.0 for v in exact_white.values()))}
    cv = [exact_corr[f"{cb[0]} {cb[1]}"] for cb in COMBOS]
    wv = [exact_white[f"{cb[0]} {cb[1]}"] for cb in COMBOS]
    out["X5"] = {"exact_over_code_even_field_median_by_combination_correlated": exact_corr, "all_above_1p5": bool(all(v > 1.5 for v in cv)),
                 "ordering_within_each_lattice_as_under_white": bool(((cv[1] > cv[0]) == (wv[1] > wv[0])) and ((cv[2] > cv[3]) == (wv[2] > wv[3]))),
                 "holds": bool(all(v > 1.5 for v in cv) and ((cv[1] > cv[0]) == (wv[1] > wv[0])) and ((cv[2] > cv[3]) == (wv[2] > wv[3])))}

    # X3: the lateral length the evaluator estimated
    lam: dict[str, Any] = {}
    for nm in (WHITE, CORR):
        for i, cb in enumerate(COMBOS):
            sub = [(n, s, d) for n, s, d in rat if n["noise_model"] == nm and combo_of(n) == i]
            lv = [float(s["lambda_par_vx"]) for _, s, _ in sub]
            lam[f"{nm}|{cb[0]} {cb[1]}"] = {"main_calls": len(sub), "share_with_length_zero": r3(np.mean([x == 0.0 for x in lv])), "share_with_length_above_0p25": r3(np.mean([x > 0.25 for x in lv])), "median_length_vx": med(lv),
                                             "code_sigma_over_code_sigma_at_length_zero_even_median": med([1.0 / d["code_lambda0_over_code_e"] for _, _, d in sub if d["code_lambda0_over_code_e"] > 0])}
    out["lateral_length_the_evaluator_estimated"] = lam
    w = [lam[f"{WHITE}|{cb[0]} {cb[1]}"] for cb in COMBOS]
    out["X3"] = {"white_on_centres_share_with_length_zero": [w[0]["share_with_length_zero"], w[1]["share_with_length_zero"]], "white_half_way_share_with_length_above_0p25": [w[2]["share_with_length_above_0p25"], w[3]["share_with_length_above_0p25"]],
                 "white_half_way_factor_on_the_code_s_sigma": [w[2]["code_sigma_over_code_sigma_at_length_zero_even_median"], w[3]["code_sigma_over_code_sigma_at_length_zero_even_median"]],
                 "holds": bool(w[0]["share_with_length_zero"] > 0.5 and w[1]["share_with_length_zero"] > 0.5 and w[2]["share_with_length_above_0p25"] > 0.5 and w[3]["share_with_length_above_0p25"] > 0.5
                               and all(1.3 <= x <= 2.2 for x in (w[2]["code_sigma_over_code_sigma_at_length_zero_even_median"], w[3]["code_sigma_over_code_sigma_at_length_zero_even_median"])))}

    # X4: the numerators, cells 2, 3, 10
    num: dict[str, Any] = {}
    for label, sel in (("all", lambda n: True), (WHITE, lambda n: n["noise_model"] == WHITE), (CORR, lambda n: n["noise_model"] == CORR)):
        e = {}
        for key in ("even_residual_mean_square_equal_weights", "odd_residual_mean_square_equal_weights"):
            v = [[float(s[key]) for n, s in calls if int(n["cell"]) in (2, 3, 10) and combo_of(n) == i and sel(n)] for i in range(4)]
            e[key] = {"main_calls": [len(x) for x in v], "median": [None if not x else float(f"{np.median(x):.6g}") for x in v], "mean": [None if not x else float(f"{np.mean(x):.6g}") for x in v]}
            mm = [np.median(x) for x in v if x]
            e[key]["largest_over_smallest_median"] = r3(max(mm) / min(mm))
        num[label] = e
    out["numerators_free_of_sigma_cells_2_3_10"] = num
    out["X4"] = {"largest_over_smallest_median_even": num["all"]["even_residual_mean_square_equal_weights"]["largest_over_smallest_median"], "largest_over_smallest_median_odd": num["all"]["odd_residual_mean_square_equal_weights"]["largest_over_smallest_median"],
                 "holds": bool(num["all"]["even_residual_mean_square_equal_weights"]["largest_over_smallest_median"] < 1.25 and num["all"]["odd_residual_mean_square_equal_weights"]["largest_over_smallest_median"] < 1.25)}

    # the gate of Stage 6 under the three covariances, and X6
    gate: dict[str, Any] = {}
    for label, sel in (("all", lambda n: True), (WHITE, lambda n: n["noise_model"] == WHITE), (CORR, lambda n: n["noise_model"] == CORR)):
        g: dict[str, Any] = {"main_calls": [sum(1 for n, _ in calls if combo_of(n) == i and sel(n)) for i in range(4)]}
        for tag in ("code", "smoothed", "oracle"):
            g[f"share_gof_even_above_2p5_{tag}"] = [r3(np.mean([float(s[f"gof_even_{tag}"]) > 2.5 for n, s in calls if combo_of(n) == i and sel(n)])) for i in range(4)]
            g[f"share_gof_odd_above_2p5_{tag}"] = [r3(np.mean([float(s[f"gof_odd_{tag}"]) > 2.5 for n, s in calls if combo_of(n) == i and sel(n)])) for i in range(4)]
            g[f"median_gof_even_{tag}"] = [med([float(s[f"gof_even_{tag}"]) for n, s in calls if combo_of(n) == i and sel(n)]) for i in range(4)]
            g[f"median_gof_odd_{tag}"] = [med([float(s[f"gof_odd_{tag}"]) for n, s in calls if combo_of(n) == i and sel(n)]) for i in range(4)]
            g[f"median_noise_only_even_{tag}"] = [med([float(s[f"noise_only_even_{tag}"]) for n, s in calls if combo_of(n) == i and sel(n)]) for i in range(4)]
            g[f"median_noise_only_odd_{tag}"] = [med([float(s[f"noise_only_odd_{tag}"]) for n, s in calls if combo_of(n) == i and sel(n)]) for i in range(4)]
            ex = Counter()
            for n, s in calls:
                if sel(n):
                    ex[(s[f"exit_{tag}"], combo_of(n))] += 1
            g[f"exit_{tag}"] = {k: [ex[(k, i)] for i in range(4)] for k in sorted({k for k, _ in ex})}
        gate[label] = g
    out["stage6_gate_under_the_three_covariances"] = gate
    ga, gw, gc = gate["all"], gate[WHITE], gate[CORR]
    a_ok = all(0.85 <= x <= 1.15 for x in gw["median_noise_only_even_smoothed"])
    b_halved = [ga["share_gof_even_above_2p5_smoothed"][i] < 0.5 * ga["share_gof_even_above_2p5_code"][i] for i in range(4)]
    sp_code = max(ga["share_gof_even_above_2p5_code"]) - min(ga["share_gof_even_above_2p5_code"])
    sp_sm = max(ga["share_gof_even_above_2p5_smoothed"]) - min(ga["share_gof_even_above_2p5_smoothed"])
    out["X6"] = {"a_white_noise_only_even_median_smoothed": gw["median_noise_only_even_smoothed"], "a_white_noise_only_even_median_code": gw["median_noise_only_even_code"], "a_white_noise_only_even_median_oracle": gw["median_noise_only_even_oracle"], "a_holds": bool(a_ok),
                 "b_share_even_above_2p5_code": ga["share_gof_even_above_2p5_code"], "b_share_even_above_2p5_smoothed": ga["share_gof_even_above_2p5_smoothed"], "b_share_even_above_2p5_oracle": ga["share_gof_even_above_2p5_oracle"],
                 "b_halved_in_each_combination": [bool(x) for x in b_halved], "b_spread_code": r3(sp_code), "b_spread_smoothed": r3(sp_sm), "b_holds": bool(all(b_halved) and sp_sm < 0.5 * sp_code),
                 "c_correlated_noise_only_even_median_smoothed": gc["median_noise_only_even_smoothed"], "c_correlated_noise_only_even_median_oracle": gc["median_noise_only_even_oracle"], "c_holds": bool(all(0.6 <= x <= 1.8 for x in gc["median_noise_only_even_smoothed"]))}
    out["X6"]["holds"] = bool(out["X6"]["a_holds"] and out["X6"]["b_holds"] and out["X6"]["c_holds"])

    # X7: cell 14
    c14 = [(o, n) for o, n in pairs if int(o["cell"]) == 14]
    assert all(o["realized_truth_class"] == "NO_CORRESPONDENCE" for o, _ in c14)
    t14: dict[str, Any] = {"rows_per_combination": [sum(1 for o, _ in c14 if combo_of(o) == i) for i in range(4)]}
    for lay in LAYERS:
        t14[lay] = {"false_support_now": [sum(1 for o, _ in c14 if combo_of(o) == i and o[f"{lay}_verdict"] == "SUPPORT") for i in range(4)],
                    "false_support_changed": [sum(1 for _, n in c14 if combo_of(n) == i and n[f"{lay}_verdict"] == "SUPPORT") for i in range(4)],
                    "veto_now": [sum(1 for o, _ in c14 if combo_of(o) == i and o[f"{lay}_verdict"] == "CONTRADICT") for i in range(4)],
                    "veto_changed": [sum(1 for _, n in c14 if combo_of(n) == i and n[f"{lay}_verdict"] == "CONTRADICT") for i in range(4)]}
    for nm in (WHITE, CORR):
        t14[f"reference_false_support_{nm}"] = {"now": [sum(1 for o, _ in c14 if combo_of(o) == i and o["noise_model"] == nm and o["exp1010_psdfb_verdict"] == "SUPPORT") for i in range(4)],
                                                "changed": [sum(1 for o, n in c14 if combo_of(o) == i and o["noise_model"] == nm and n["exp1010_psdfb_verdict"] == "SUPPORT") for i in range(4)]}
    by_scene: dict[str, Any] = {}
    for o, n in c14:
        k = f"share {o['common_variance_share']} slope {o['slope_um_per_vx']}"
        e = by_scene.setdefault(k, {"rows": 0, "reference_now": 0, "reference_changed": 0, "x13c_now": 0, "x13c_changed": 0})
        e["rows"] += 1
        e["reference_now"] += int(o["exp1010_psdfb_verdict"] == "SUPPORT")
        e["reference_changed"] += int(n["exp1010_psdfb_verdict"] == "SUPPORT")
        e["x13c_now"] += int(o["x13c_verdict"] == "SUPPORT")
        e["x13c_changed"] += int(n["x13c_verdict"] == "SUPPORT")
    t14["false_support_by_scene"] = dict(sorted(by_scene.items()))
    trans = Counter()
    for o, n in c14:
        a = o["exp1010_psdfb_verdict"] if signed(o["exp1010_psdfb_verdict"]) else str(o["exp1010_psdfb_reason"])
        b = n["exp1010_psdfb_verdict"] if signed(n["exp1010_psdfb_verdict"]) else str(n["exp1010_psdfb_reason"])
        trans[(a, b)] += 1
    t14["reference_transitions_[now,changed,rows]"] = [[a, b, c] for (a, b), c in sorted(trans.items(), key=lambda kv: -kv[1])]
    x13_new_false = [[list(A.key_of_row(n)), n["direction"], A.LAT[n["lattice_position"]], n["noise_model"], n["common_variance_share"], n["slope_um_per_vx"], n["subcase_label"], o["x13c_verdict"], o["x13c_reason"]]
                     for o, n in c14 if n["x13c_verdict"] == "SUPPORT"]
    t14["x13c_false_supports_changed_[key,direction,lattice,noise,share,slope,proposal,verdict_now,reason_now]"] = x13_new_false
    out["cell14"] = t14
    ref = t14["exp1010_psdfb"]
    rises = [ref["false_support_changed"][i] >= 1.5 * ref["false_support_now"][i] for i in SUPPRESSED]
    tot_now, tot_new = sum(ref["false_support_now"]), sum(ref["false_support_changed"])
    x13_add = sum(t14["x13c"]["false_support_changed"]) - sum(t14["x13c"]["false_support_now"])
    out["X7"] = {"reference_false_support_now": ref["false_support_now"], "reference_false_support_changed": ref["false_support_changed"], "rise_of_at_least_half_in_each_suppressed_combination": [bool(x) for x in rises],
                 "largest_over_smallest_now": spread(ref["false_support_now"]), "largest_over_smallest_changed": spread(ref["false_support_changed"]),
                 "total_now": tot_now, "total_changed": tot_new, "total_change_fraction": None if tot_now == 0 else r3(tot_new / tot_now - 1.0),
                 "x13c_false_support_now": t14["x13c"]["false_support_now"], "x13c_false_support_changed": t14["x13c"]["false_support_changed"], "x13c_additional": int(x13_add),
                 "holds": bool(all(rises) and (spread(ref["false_support_changed"]) or 9e9) < 2.0 and tot_now > 0 and 0.20 <= tot_new / tot_now - 1.0 <= 1.20 and x13_add <= 5)}

    # X8: the other cells
    oth = [(o, n) for o, n in pairs if int(o["cell"]) in (2, 3, 10, 16, 19)]
    t8: dict[str, Any] = {}
    for lay in LAYERS:
        t8[lay] = {"support_of_correct_now": sum(1 for o, _ in oth if o["realized_truth_class"] == "CORRECT" and o[f"{lay}_verdict"] == "SUPPORT"),
                   "support_of_correct_changed": sum(1 for o, n in oth if o["realized_truth_class"] == "CORRECT" and n[f"{lay}_verdict"] == "SUPPORT"),
                   "false_decisions_now": sum(1 for o, _ in oth if A.is_false(o[f"{lay}_verdict"], o["realized_truth_class"])),
                   "false_decisions_changed": sum(1 for o, n in oth if A.is_false(n[f"{lay}_verdict"], o["realized_truth_class"])),
                   "support_of_correct_now_by_combination": [sum(1 for o, _ in oth if combo_of(o) == i and o["realized_truth_class"] == "CORRECT" and o[f"{lay}_verdict"] == "SUPPORT") for i in range(4)],
                   "support_of_correct_changed_by_combination": [sum(1 for o, n in oth if combo_of(o) == i and o["realized_truth_class"] == "CORRECT" and n[f"{lay}_verdict"] == "SUPPORT") for i in range(4)]}
    t8["correct_rows"] = sum(1 for o, _ in oth if o["realized_truth_class"] == "CORRECT")
    t8["rows"] = len(oth)
    t8["by_cell_x13c"] = {str(c): {"rows": sum(1 for o, _ in oth if int(o["cell"]) == c), "correct_rows": sum(1 for o, _ in oth if int(o["cell"]) == c and o["realized_truth_class"] == "CORRECT"),
                                   "support_of_correct_now": sum(1 for o, _ in oth if int(o["cell"]) == c and o["realized_truth_class"] == "CORRECT" and o["x13c_verdict"] == "SUPPORT"),
                                   "support_of_correct_changed": sum(1 for o, n in oth if int(o["cell"]) == c and o["realized_truth_class"] == "CORRECT" and n["x13c_verdict"] == "SUPPORT"),
                                   "false_now": sum(1 for o, _ in oth if int(o["cell"]) == c and A.is_false(o["x13c_verdict"], o["realized_truth_class"])),
                                   "false_changed": sum(1 for o, n in oth if int(o["cell"]) == c and A.is_false(n["x13c_verdict"], o["realized_truth_class"]))} for c in (2, 3, 10, 16, 19)}
    t8["x13c_false_decisions_changed_[key,direction,lattice,noise,truth,verdict,proposal]"] = [[list(A.key_of_row(n)), n["direction"], A.LAT[n["lattice_position"]], n["noise_model"], o["realized_truth_class"], n["x13c_verdict"], n["subcase_label"]]
                                                                                               for o, n in oth if A.is_false(n["x13c_verdict"], o["realized_truth_class"])]
    out["cells_2_3_10_16_19"] = t8
    c = t8["x13c"]
    rise = None if c["support_of_correct_now"] == 0 else c["support_of_correct_changed"] / c["support_of_correct_now"] - 1.0
    out["X8"] = {"x13c_support_of_correct_now": c["support_of_correct_now"], "x13c_support_of_correct_changed": c["support_of_correct_changed"], "rise_fraction": None if rise is None else r3(rise),
                 "x13c_false_decisions_now": c["false_decisions_now"], "x13c_false_decisions_changed": c["false_decisions_changed"],
                 "holds": bool(rise is not None and 0.10 <= rise <= 0.80 and c["false_decisions_changed"] - c["false_decisions_now"] <= 3)}

    # the reasons of the reference, all sample rows, before and after
    reasons = Counter()
    for o, n in pairs:
        reasons[("now", o["exp1010_psdfb_verdict"] if signed(o["exp1010_psdfb_verdict"]) else str(o["exp1010_psdfb_reason"]), combo_of(o))] += 1
        reasons[("changed", n["exp1010_psdfb_verdict"] if signed(n["exp1010_psdfb_verdict"]) else str(n["exp1010_psdfb_reason"]), combo_of(n))] += 1
    names = sorted({k[1] for k in reasons}, key=lambda nme: -sum(reasons[("now", nme, i)] + reasons[("changed", nme, i)] for i in range(4)))
    out["reference_outcomes_all_sample_rows_[now_by_combination,changed_by_combination]"] = {nme: [[reasons[("now", nme, i)] for i in range(4)], [reasons[("changed", nme, i)] for i in range(4)]] for nme in names}

    # the two regression slots of Decision 40
    reg = []
    for n in extra_rows:
        o = old[A.key_of_row(n)]
        assert o["obs_digest"] == n["obs_digest"]
        if any(o[f"{lay}_verdict"] != n[f"{lay}_verdict"] for lay in LAYERS) or signed(o["x13c_verdict"]) or signed(n["x13c_verdict"]) or signed(o["exp1010_psdfb_verdict"]) or signed(n["exp1010_psdfb_verdict"]):
            reg.append({"parent": int(n["parent_idx"]), "pitch_um": float(n["pitch_um"]), "obs": int(n["obs_index_in_slot"]), "direction": n["direction"], "share": o["common_variance_share"], "slope": o["slope_um_per_vx"], "proposal": o["subcase_label"],
                        "reference_now": o["exp1010_psdfb_verdict"], "reference_changed": n["exp1010_psdfb_verdict"], "x13c_now": o["x13c_verdict"], "x13c_changed": n["x13c_verdict"], "x13c_reason_changed": n["x13c_reason"],
                        "oneratio_now": o["x13c_oneratio_verdict"], "oneratio_changed": n["x13c_oneratio_verdict"]})
    out["regression_slots_of_decision_40"] = {"rows": len(extra_rows), "false_support_now_by_layer": {lay: sum(1 for n in extra_rows if old[A.key_of_row(n)][f"{lay}_verdict"] == "SUPPORT") for lay in LAYERS},
                                              "false_support_changed_by_layer": {lay: sum(1 for n in extra_rows if n[f"{lay}_verdict"] == "SUPPORT") for lay in LAYERS}, "rows_signed_by_the_reference_or_the_candidate_before_or_after": reg}

    tabs = json.loads((HERE / f"{STEM}_tables.json").read_text(encoding="utf-8"))
    out["X1"] = tabs["X1"]["holds"]
    out["X9"] = tabs["X9"]
    out["expectations_[id,holds]"] = [["X1", bool(tabs["X1"]["holds"])], ["X2", out["X2"]["holds"]], ["X3", out["X3"]["holds"]], ["X4", out["X4"]["holds"]], ["X5", out["X5"]["holds"]],
                                      ["X6", out["X6"]["holds"]], ["X7", out["X7"]["holds"]], ["X8", out["X8"]["holds"]], ["X9", bool(tabs["X9"]["holds"])]]
    out["inputs"] = {n: A.file_sha(HERE / n) for n in (f"{STEM}_rows.csv", f"{STEM}_stage6.csv", f"{STEM}_run_ledger.json", f"{STEM}_tables.json", "n17_d43_expectations.json")}
    out["script_sha256"] = A.file_sha(Path(__file__))
    out["written_utc"] = A.utc()
    A.write_json(HERE / f"{STEM}_analysis.json", out)
    print(json.dumps({k: out[k] for k in ("expectations_[id,holds]", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "asymmetry_of_the_reference_[largest_over_smallest_of_the_four]")}, indent=1)[:9000])


if __name__ == "__main__":
    main()
