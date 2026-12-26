"""Note 017, step 2, an addition: the reading of the run of every layer under the covariance of the LAW OF THE NOISE.

Reads the rows `n17_d43_audit.py run --mode oracle` wrote, the rows of the counterfactual run and the committed rows of Notes 013
and 015, and sets the three beside each other.  Marks each added expectation (Y1 to Y6) held or failed.  Builds nothing, draws
nothing.  0.00 CU.

    python -B -W error::RuntimeWarning n17_d43_oracle_analyse.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n17_d43_audit as A  # noqa: E402

STEM = A.STEM
COMBOS = A.COMBOS
LAYERS = A.LAYERS
WHITE, CORR = "white", "correlated_gaussian_sigma_0p6_vx"
COMMON_ONLY_REASON = "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE"
EXPECT = HERE / "n17_d43_oracle_expectations.json"
OUT = HERE / "n17_d43_oracle_analysis.json"
THREE = ("as_committed", "counterfactual", "law_of_the_noise")


def combo_of(r: dict[str, Any]) -> int:
    return COMBOS.index((A.LAT[r["lattice_position"]], r["direction"]))


def signed(v: Any) -> bool:
    return v in ("SUPPORT", "CONTRADICT")


def four(rows: Sequence[dict[str, Any]], truth: Sequence[dict[str, Any]], pred: Any) -> list[int]:
    v = [0, 0, 0, 0]
    for r, o in zip(rows, truth):
        if pred(r, o):
            v[combo_of(o)] += 1
    return v


def spread(v: Sequence[int]) -> Any:
    return None if min(v) == 0 else round(max(v) / min(v), 3)


def analyse(old_main: list[dict[str, Any]], cf_main: list[dict[str, Any]], or_main: list[dict[str, Any]], old_extra: list[dict[str, Any]], cf_extra: list[dict[str, Any]], or_extra: list[dict[str, Any]]) -> dict[str, Any]:
    """`old_*` the committed rows, `cf_*` the rows under the counterfactual, `or_*` the rows under the law of the noise, row for row."""
    sets = dict(zip(THREE, (old_main, cf_main, or_main)))
    out: dict[str, Any] = {"order_of_the_four_combinations": [f"{a} {b}" for a, b in COMBOS], "observations": len(old_main), "three_covariances": list(THREE)}

    by_layer: dict[str, Any] = {}
    for lay in LAYERS:
        by_layer[lay] = {t: {"signed": four(rows, old_main, lambda r, o: signed(r[f"{lay}_verdict"])), "even_profile_reason": four(rows, old_main, lambda r, o: r[f"{lay}_reason"] == A.EVEN_REASON),
                             "odd_profile_reason": four(rows, old_main, lambda r, o: r[f"{lay}_reason"] == A.ODD_REASON), "common_texture_only_reason": four(rows, old_main, lambda r, o: r[f"{lay}_reason"] == COMMON_ONLY_REASON)}
                         for t, rows in sets.items()}
    out["all_sample_rows_by_layer"] = by_layer
    ref = by_layer["exp1010_psdfb"]
    out["asymmetry_of_the_reference_signed_[largest_over_smallest_of_the_four]"] = {t: spread(ref[t]["signed"]) for t in THREE}

    is14 = lambda o: int(o["cell"]) == 14  # noqa: E731
    c14: dict[str, Any] = {"rows_per_combination": four(old_main, old_main, lambda r, o: is14(o))}
    for lay in LAYERS:
        c14[lay] = {t: four(rows, old_main, lambda r, o: is14(o) and r[f"{lay}_verdict"] == "SUPPORT") for t, rows in sets.items()}
    for nm in (WHITE, CORR):
        c14[f"reference_{nm}"] = {t: four(rows, old_main, lambda r, o: is14(o) and o["noise_model"] == nm and r["exp1010_psdfb_verdict"] == "SUPPORT") for t, rows in sets.items()}
    scenes: dict[str, Any] = {}
    for i, o in enumerate(old_main):
        if not is14(o):
            continue
        e = scenes.setdefault(f"share {o['common_variance_share']} slope {o['slope_um_per_vx']}", {"rows": 0, **{f"reference_{t}": 0 for t in THREE}, **{f"x13c_{t}": 0 for t in THREE}})
        e["rows"] += 1
        for t, rows in sets.items():
            e[f"reference_{t}"] += int(rows[i]["exp1010_psdfb_verdict"] == "SUPPORT")
            e[f"x13c_{t}"] += int(rows[i]["x13c_verdict"] == "SUPPORT")
    c14["false_support_by_scene"] = dict(sorted(scenes.items()))
    c14["x13c_false_supports_under_the_law_of_the_noise_[parent,family,pitch,obs,direction,lattice,noise,share,slope,proposal]"] = [
        [int(o["parent_idx"]), o["family"], float(o["pitch_um"]), int(o["obs_index_in_slot"]), o["direction"], A.LAT[o["lattice_position"]], o["noise_model"], o["common_variance_share"], o["slope_um_per_vx"], o["subcase_label"]]
        for r, o in zip(or_main, old_main) if is14(o) and r["x13c_verdict"] == "SUPPORT"]
    out["cell14"] = c14

    oth = lambda o: int(o["cell"]) in (2, 3, 10, 16, 19)  # noqa: E731
    t8: dict[str, Any] = {"rows": sum(1 for o in old_main if oth(o)), "correct_rows": sum(1 for o in old_main if oth(o) and o["realized_truth_class"] == "CORRECT")}
    for lay in LAYERS:
        t8[lay] = {t: {"support_of_correct": four(rows, old_main, lambda r, o: oth(o) and o["realized_truth_class"] == "CORRECT" and r[f"{lay}_verdict"] == "SUPPORT"),
                       "false_decisions": sum(1 for r, o in zip(rows, old_main) if oth(o) and A.is_false(r[f"{lay}_verdict"], o["realized_truth_class"]))} for t, rows in sets.items()}
    t8["x13c_by_cell"] = {str(c): {"correct_rows": sum(1 for o in old_main if int(o["cell"]) == c and o["realized_truth_class"] == "CORRECT"),
                                   **{t: sum(1 for r, o in zip(rows, old_main) if int(o["cell"]) == c and o["realized_truth_class"] == "CORRECT" and r["x13c_verdict"] == "SUPPORT") for t, rows in sets.items()}} for c in (2, 3, 10, 16, 19)}
    out["cells_2_3_10_16_19"] = t8

    esets = dict(zip(THREE, (old_extra, cf_extra, or_extra)))
    reg_rows = []
    for i, o in enumerate(old_extra):
        if any(signed(rows[i]["x13c_verdict"]) or signed(rows[i]["exp1010_psdfb_verdict"]) for rows in esets.values()):
            reg_rows.append({"parent": int(o["parent_idx"]), "pitch_um": float(o["pitch_um"]), "obs": int(o["obs_index_in_slot"]), "direction": o["direction"], "share": o["common_variance_share"], "slope": o["slope_um_per_vx"],
                             "proposal": o["subcase_label"], **{f"reference_{t}": rows[i]["exp1010_psdfb_verdict"] for t, rows in esets.items()}, **{f"x13c_{t}": rows[i]["x13c_verdict"] for t, rows in esets.items()}})
    out["regression_slots_of_decision_40"] = {"rows": len(old_extra), "false_support_by_layer": {lay: {t: sum(1 for r in rows if r[f"{lay}_verdict"] == "SUPPORT") for t, rows in esets.items()} for lay in LAYERS},
                                              "rows_signed_by_the_reference_or_by_x13c_under_any_of_the_three": reg_rows}

    # ---- the added expectations
    L = "law_of_the_noise"
    sg = ref[L]["signed"]
    apart = [abs(sg[0] - sg[1]) / (0.5 * (sg[0] + sg[1])), abs(sg[2] - sg[3]) / (0.5 * (sg[2] + sg[3]))]
    y1 = {"signed_by_combination": sg, "largest_over_smallest": spread(sg), "directions_apart_at_each_lattice_position": [round(x, 3) for x in apart], "on_centres_minus_half_way": sg[0] + sg[1] - sg[2] - sg[3],
          "holds": bool(all(520 <= x <= 630 for x in sg) and all(x <= 0.05 for x in apart) and 1.05 <= max(sg) / min(sg) <= 1.20 and sg[0] + sg[1] > sg[2] + sg[3])}
    r14 = c14["exp1010_psdfb"][L]
    w14, k14 = sum(c14[f"reference_{WHITE}"][L]), sum(c14[f"reference_{CORR}"][L])
    y2 = {"reference_false_support_by_combination": r14, "total": sum(r14), "white": w14, "correlated": k14, "largest_over_smallest": spread(r14), "total_as_committed": sum(c14["exp1010_psdfb"]["as_committed"]),
          "total_under_the_counterfactual": sum(c14["exp1010_psdfb"]["counterfactual"]),
          "holds": bool(275 <= sum(r14) <= 310 and 195 <= w14 <= 215 and 80 <= k14 <= 98 and min(r14) > 0 and 1.35 <= max(r14) / min(r14) <= 1.80)}
    x13, one, g11 = sum(c14["x13c"][L]), sum(c14["x13c_oneratio"][L]), sum(c14["x11g"][L])
    y3 = {"x13c_false_support_on_cell_14": x13, "one_ratio_shadow_false_support_on_cell_14": one, "x11g_false_support_on_cell_14": g11, "holds": bool(x13 <= 1 and one <= 1 and 78 <= g11 <= 95)}
    sup = sum(t8["x13c"][L]["support_of_correct"])
    worst = max(t8[lay][L]["false_decisions"] for lay in LAYERS)
    y4 = {"x13c_support_of_correct": sup, "x13c_support_of_correct_as_committed": sum(t8["x13c"]["as_committed"]["support_of_correct"]), "x13c_support_of_correct_under_the_counterfactual": sum(t8["x13c"]["counterfactual"]["support_of_correct"]),
          "most_false_decisions_of_one_layer": worst, "holds": bool(540 <= sup <= 585 and worst <= 2)}
    got = sorted((int(o["parent_idx"]), int(o["obs_index_in_slot"]), o["direction"]) for r, o in zip(or_extra, old_extra) if r["x13c_verdict"] == "SUPPORT")
    y5 = {"rows_x13c_signs_SUPPORT_[parent,obs,direction]": [list(g) for g in got], "holds": bool(got == [(43, 29, "B_to_A"), (43, 40, "B_to_A"), (43, 41, "B_to_A")])}
    ev, od, co = ref[L]["even_profile_reason"], ref[L]["odd_profile_reason"], ref[L]["common_texture_only_reason"]
    near = lambda v, w: all(abs(a - b) <= 2 for a, b in zip(v, w))  # noqa: E731
    y6 = {"even_profile_reason": ev, "odd_profile_reason": od, "common_texture_only_reason": co, "expected": [[102, 85, 111, 84], [14, 14, 8, 12], [36, 38, 30, 30]],
          "holds": bool(near(ev, [102, 85, 111, 84]) and near(od, [14, 14, 8, 12]) and near(co, [36, 38, 30, 30]))}
    out.update({"Y1": y1, "Y2": y2, "Y3": y3, "Y4": y4, "Y5": y5, "Y6": y6})
    out["expectations_[id,holds]"] = [[k, out[k]["holds"]] for k in ("Y1", "Y2", "Y3", "Y4", "Y5", "Y6")]
    return out


def main() -> None:
    import n13_stage3a as S

    led = json.loads((HERE / f"{STEM}_oracle_run_ledger.json").read_text(encoding="utf-8"))
    assert led["clean"], "the run ledger is not clean"
    exp = json.loads(EXPECT.read_text(encoding="utf-8"))
    assert exp["written_utc"] < led["written_utc"]
    cols = ["parent_idx", "family", "cell", "pitch_um", "obs_index_in_slot", "lattice_position", "noise_model", "direction", "realized_truth_class", "common_variance_share", "slope_um_per_vx", "subcase_label", "volume_sha256_16", "obs_digest"]
    for lay in LAYERS:
        cols += [f"{lay}_verdict", f"{lay}_reason"]
    old = {A.key_of_row(r): r for r in A.read_committed(cols, sorted(set(A.PARENTS) | {p for p, _, _, _ in A.EXTRA_SLOTS}))}
    cf = {A.key_of_row(r): r for r in S.read_table(HERE / f"{STEM}_rows.csv", HERE / f"{STEM}_rows_schema.json")}
    orc = S.read_table(HERE / f"{STEM}_oracle_rows.csv", HERE / f"{STEM}_oracle_rows_schema.json")
    assert len(orc) == len(cf) == 8352 and all(A.key_of_row(r) in cf and A.key_of_row(r) in old for r in orc)
    assert all(old[A.key_of_row(r)]["obs_digest"] == r["obs_digest"] == cf[A.key_of_row(r)]["obs_digest"] for r in orc)
    main_rows = [r for r in orc if int(r["parent_idx"]) in A.PARENTS]
    extra_rows = [r for r in orc if int(r["parent_idx"]) not in A.PARENTS]
    assert len(main_rows) == 8256 and len(extra_rows) == 96
    pick = lambda src, rows: [src[A.key_of_row(r)] for r in rows]  # noqa: E731
    body = analyse(pick(old, main_rows), pick(cf, main_rows), main_rows, pick(old, extra_rows), pick(cf, extra_rows), extra_rows)
    doc = {"what": "Note 017, step 2, an addition: every layer of the arm on the audit's sample under three covariances: as committed, under the counterfactual of the audit, and under the covariance of the law the noise was drawn from "
                   "(a yardstick: no evaluator has it on real data). Seen worlds of 1069700|10697005 only; the 16 parents of Stage 3a, cells 2, 3, 10, 14, 16, 19; the two regression slots apart. 0.00 CU.",
           "run_under_the_law_of_the_noise": {k: led[k] for k in ("units", "observations", "resolved_backend", "evaluations_that_raised", "core_seconds_units", "seconds_wall_of_this_invocation", "workers", "clean", "written_utc")},
           "rows_whose_digests_differ_from_the_committed_rows": led["digests_against_the_committed_rows"]["rows_whose_digests_differ_or_are_missing"],
           "expectations_written_utc": exp["written_utc"], **body,
           "inputs": {n: A.file_sha(HERE / n) for n in (f"{STEM}_oracle_rows.csv", f"{STEM}_oracle_run_ledger.json", f"{STEM}_rows.csv", EXPECT.name)},
           "script_sha256": A.file_sha(Path(__file__)), "written_utc": A.utc()}
    A.write_json(OUT, doc)
    print(json.dumps({k: doc[k] for k in ("expectations_[id,holds]", "Y1", "Y2", "Y3", "Y4", "Y5", "Y6", "asymmetry_of_the_reference_signed_[largest_over_smallest_of_the_four]")}, indent=1))


if __name__ == "__main__":
    main()
