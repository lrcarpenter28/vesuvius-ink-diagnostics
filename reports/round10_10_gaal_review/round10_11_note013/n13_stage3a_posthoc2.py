"""Note 013, Stage 3a: a second set of descriptive tables (`0.00 CU`, no world built, no random number drawn).

WRITTEN AFTER THE SUMMARY AND THE FIRST POST HOC TABLES WERE READ.  Every table here was chosen knowing the outcome.
None is a bar, none was predicted, and a pattern found here is a question for a fresh battery, not a result.

    G   every signed decision of every layer on a row whose labelled error lies near the tolerance of 25 um
    H   the decoupled station-pair line on the rows where the lag test removed a decision of x11g, split by whether the
        removed decision was false (oblique shared structure) or correct (mostly the tilted cells)
    I   the lag ratios the test compares with its limit, on the tilted cells by slope and direction and on the false
        decisions of x11g
    M   the lag ratio on every false decision of x11g: this stage and three frozen batteries of Note 011 (read only)
    N   the false decisions of x11g that no ratio reached, and what another limit would keep (a reading, not a proposal)
    O   a forecast for the 64-parent reading, if the other 48 parents are like these 16 (not a result)
    J   how many rows each floor of the stop rules was cleared by
    K   core minutes per parent by lattice position and noise model
    L   the signed decisions of x13c by cell and kind

    python -B -W error::RuntimeWarning n13_stage3a_posthoc2.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import n13_stage3a as S  # noqa: E402  (the frozen driver: its table reader and constants only)

STEM = "n13_stage3a_posthoc2"
TOL = 25.0


def q(v: Sequence[float]) -> Optional[list[float]]:
    v = [float(x) for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return None if not v else [round(float(x), 4) for x in np.quantile(np.asarray(v), [0.0, 0.25, 0.5, 0.75, 1.0])]


def fr(k: int, n: int) -> list[Any]:
    return [int(k), int(n), None if n == 0 else round(k / n, 4)]


def correct(verdict: Any, truth: str) -> bool:
    return (verdict == "SUPPORT" and truth == "CORRECT") or (verdict == "CONTRADICT" and truth == "WRONG")


def main() -> int:
    rows = S.read_table(HERE / "n13_stage3a_rows.csv", HERE / "n13_stage3a_rows_schema.json")
    summ = json.loads((HERE / "n13_stage3a_summary.json").read_text(encoding="utf-8"))
    units = json.loads((HERE / "n13_stage3a_units.json").read_text(encoding="utf-8"))

    # ---- G. decisions near the tolerance
    lab = [r for r in rows if r["true_median_error_um"] is not None]
    G: dict[str, Any] = {"rows_with_a_labelled_error": len(lab), "rows_labelled_within_um_of_the_tolerance": {str(w): sum(1 for r in lab if abs(r["true_median_error_um"] - TOL) <= w) for w in (1.0, 2.0, 3.0, 5.0)},
                         "by_cell_within_5um": dict(sorted(Counter(f"cell{r['cell']:02d}" for r in lab if abs(r["true_median_error_um"] - TOL) <= 5.0).items())), "by_layer": {}}
    for col in S.LAYERS:
        sup = [r for r in lab if r[col] == "SUPPORT"]
        con = [r for r in lab if r[col] == "CONTRADICT"]
        G["by_layer"][col] = {"signed_within_um_of_the_tolerance": {str(w): sum(1 for r in sup + con if abs(r["true_median_error_um"] - TOL) <= w) for w in (1.0, 2.0, 3.0, 5.0)},
                              "largest_labelled_error_of_a_SUPPORT_um": None if not sup else round(max(r["true_median_error_um"] for r in sup), 3),
                              "smallest_labelled_error_of_a_veto_um": None if not con else round(min(r["true_median_error_um"] for r in con), 3),
                              "labelled_error_of_the_SUPPORTs_min_q1_median_q3_max": q([r["true_median_error_um"] for r in sup]), "labelled_error_of_the_vetoes_min_q1_median_q3_max": q([r["true_median_error_um"] for r in con]),
                              "supports": len(sup), "vetoes": len(con)}
    near = sorted((r for r in lab if r["x13c_verdict"] in S.DECIDED), key=lambda r: abs(r["true_median_error_um"] - TOL))[:12]
    G["the_twelve_decisions_of_x13c_nearest_the_tolerance"] = [{"parent_idx": r["parent_idx"], "family": r["family"], "cell": r["cell"], "pitch_um": r["pitch_um"], "direction": r["direction"], "subcase_label": r["subcase_label"],
                                                               "noise_model": r["noise_model"], "true_median_error_um": round(r["true_median_error_um"], 3), "realized_truth_class": r["realized_truth_class"], "x13c_verdict": r["x13c_verdict"],
                                                               "error_estimate_um": r.get("error_estimate_um"), "error_ci_low_um": r.get("error_ci_low_um"), "error_ci_high_um": r.get("error_ci_high_um"), "entropy_tuple": r["entropy_tuple"]} for r in near]

    # ---- H. the pair line where the lag test removed a decision of x11g
    removed = [r for r in rows if r["x11g_verdict"] in S.DECIDED and r["x13c_verdict"] not in S.DECIDED]
    kept = [r for r in rows if r["x13c_verdict"] in S.DECIDED]

    def pl_block(g: Sequence[dict[str, Any]]) -> dict[str, Any]:
        w = [r for r in g if r["pl_d_norm_vx"] is not None]
        return {"rows": len(g), "rows_with_a_line": len(w), "why_no_line": dict(Counter(str(r["pl_why_undefined"]) for r in g if r["pl_d_norm_vx"] is None).most_common(4)),
                "intercept_norm_vx_min_q1_median_q3_max": q([r["pl_d_norm_vx"] for r in w]), "slope_norm_um_per_vx_min_q1_median_q3_max": q([r["pl_g_norm_um_per_vx"] for r in w]),
                "trend_share_min_q1_median_q3_max": q([r["pl_trend_share"] for r in w]), "largest_residual_um_min_q1_median_q3_max": q([r["pl_largest_residual_um"] for r in w]),
                "intercept_at_or_over_vx": {str(t): fr(sum(1 for r in w if r["pl_d_norm_vx"] >= t), len(w)) for t in (0.5, 0.75, 1.0, 1.5)},
                "rows_with_a_line_and_no_trend_share": sum(1 for r in w if r["pl_trend_share"] is None),
                "trend_share_at_or_under": {str(t): fr(sum(1 for r in w if r["pl_trend_share"] is not None and r["pl_trend_share"] <= t), sum(1 for r in w if r["pl_trend_share"] is not None)) for t in (0.25, 0.5, 0.75)}}

    H: dict[str, Any] = {"decisions_of_x11g_the_lag_test_removed": len(removed), "by_reason": dict(Counter(r["x13c_reason"] for r in removed)),
                         "false_ones": pl_block([r for r in removed if S.is_false(r["x11g_verdict"], r["realized_truth_class"])]),
                         "correct_ones": pl_block([r for r in removed if correct(r["x11g_verdict"], r["realized_truth_class"])]),
                         "correct_ones_by_cell": {f"cell{c:02d}": pl_block([r for r in removed if r["cell"] == c and correct(r["x11g_verdict"], r["realized_truth_class"])]) for c in sorted({r["cell"] for r in removed})
                                                  if any(r["cell"] == c and correct(r["x11g_verdict"], r["realized_truth_class"]) for r in removed)},
                         "decisions_x13c_keeps": pl_block(kept),
                         "all_false_decisions_of_the_reference_arm": pl_block([r for r in rows if S.is_false(r["exp1010_psdfb_verdict"], r["realized_truth_class"])]),
                         "cell_14_every_row": pl_block([r for r in rows if r["cell"] == 14]),
                         "cell_19_true_proposals_by_slope_and_direction": {f"s{r0}|{d0}": pl_block([r for r in rows if r["cell"] == 19 and r["is_true_proposal"] and r["slope_um_per_vx"] == r0 and r["tilt_direction"] == d0])
                                                                           for r0 in (0.5, 1.0) for d0 in ("along", "across")},
                         "cell_16_true_proposals_by_slope_and_direction": {f"s{r0}|{d0}": pl_block([r for r in rows if r["cell"] == 16 and r["is_true_proposal"] and r["slope_um_per_vx"] == r0 and r["tilt_direction"] == d0])
                                                                           for r0 in (2.0, 3.0) for d0 in ("along", "across")}}

    # ---- I. the lag ratios
    def ratio_block(g: Sequence[dict[str, Any]]) -> dict[str, Any]:
        out = {"rows": len(g)}
        for k in ("drop1_lagc_ratio", "drop2_lagc_ratio"):
            v = [r[k] for r in g if r.get(k) is not None]
            out[k] = {"formed": len(v), "min_q1_median_q3_max": q(v), "over_the_limit_of_0.25_as_the_rule_reads_it": fr(sum(1 for x in v if x > 0.25), len(v))}
        out["reasons_of_x13c"] = dict(Counter(r["x13c_reason"] for r in g).most_common(5))
        return out

    dec11 = [r for r in rows if r["x11g_verdict"] in S.DECIDED]
    I: dict[str, Any] = {"rows_where_x11g_decides": len(dec11),
                         "false_decisions_of_x11g": ratio_block([r for r in dec11 if S.is_false(r["x11g_verdict"], r["realized_truth_class"])]),
                         "cells_0_2_3_where_x11g_decides": ratio_block([r for r in dec11 if r["cell"] in (0, 2, 3)]),
                         "cell_15_where_x11g_decides": ratio_block([r for r in dec11 if r["cell"] == 15]),
                         "cell_19_by_slope_and_direction": {f"s{r0}|{d0}": ratio_block([r for r in dec11 if r["cell"] == 19 and r["slope_um_per_vx"] == r0 and r["tilt_direction"] == d0]) for r0 in (0.5, 1.0) for d0 in ("along", "across")},
                         "cell_16_by_slope_and_direction": {f"s{r0}|{d0}": ratio_block([r for r in dec11 if r["cell"] == 16 and r["slope_um_per_vx"] == r0 and r["tilt_direction"] == d0]) for r0 in (2.0, 3.0) for d0 in ("along", "across")}}

    # ---- M. the lag ratio on every false decision of x11g, in this stage and in three frozen batteries of Note 011 (read only)
    def false_ratio_block(path: Path, truth_col: str) -> dict[str, Any]:
        import csv

        with path.open(newline="", encoding="utf-8") as fh:
            tab = list(csv.DictReader(fh))
        num = lambda s: None if s in ("", "None") else float(s)  # noqa: E731
        false = [r for r in tab if (r["x11g_verdict"] == "SUPPORT" and r[truth_col] != "CORRECT") or (r["x11g_verdict"] == "CONTRADICT" and r[truth_col] == "CORRECT")]
        largest, formed = [], Counter()
        for r in false:
            v = [x for x in (num(r["drop1_lagc_ratio"]), num(r["drop2_lagc_ratio"])) if x is not None]
            formed[str(len(v))] += 1
            if v:
                largest.append(max(v))
        return {"rows": len(tab), "false_decisions_of_x11g": len(false), "ratios_formed_per_false_row": dict(formed), "verdict_of_x13c_on_them": dict(Counter(r["x13c_verdict"] for r in false)),
                "largest_formed_ratio_min_q1_median_q3_max": q(largest), "at_or_under": {str(t): sum(1 for x in largest if x <= t) for t in (0.25, 0.4, 0.5, 0.6, 0.7)}, "_largest": largest}

    n11 = HERE.parent / "round10_11_note011"
    M: dict[str, Any] = {"what": "on a false decision the rule needs a formed ratio over its limit of 0.25; the smallest of these says how far the limit sits from the false decisions seen so far",
                         "Run F of Note 011 (confirmation battery)": false_ratio_block(n11 / "n11_x13c_confirmation_rows.csv", "truth_class"),
                         "Run P of Note 011 (pair-line probe)": false_ratio_block(n11 / "n11_pair_line_probe_rows.csv", "truth_class"),
                         "equal-grid regression of Note 011 (the worlds of Note 009)": false_ratio_block(n11 / "n11_x13c_equal_grid_regression_rows.csv", "truth_class"),
                         "Stage 3a": false_ratio_block(HERE / "n13_stage3a_rows.csv", "realized_truth_class")}
    pooled = [x for k, v in M.items() if isinstance(v, dict) for x in v.pop("_largest")]
    M["all_four"] = {"false_decisions_with_a_formed_ratio": len(pooled), "smallest": round(min(pooled), 4), "at_or_under": {str(t): sum(1 for x in pooled if x <= t) for t in (0.25, 0.4, 0.5, 0.6, 0.7)}}

    # ---- N. the false decisions of x11g that no ratio reached, and what another limit would keep (a reading, not a proposal)
    def lag_rule(r: dict, limit: float, need: int) -> str:
        """The rule of the arm as I read it: a formed ratio over the limit removes the decision; so do too few formed ratios."""
        v = [x for x in (r["drop1_lagc_ratio"], r["drop2_lagc_ratio"]) if x is not None]
        if any(x > limit for x in v):
            return "inconsistent"
        return "unavailable" if len(v) < need else "kept"

    dec11 = [r for r in rows if r["x11g_verdict"] in S.DECIDED]
    rule_two = sum(1 for r in dec11 if (lag_rule(r, 0.25, 2) == "kept") != (r["x13c_verdict"] in S.DECIDED))
    rule_one = sum(1 for r in dec11 if (lag_rule(r, 0.25, 1) == "kept") != (r["x13c_oneratio_verdict"] in S.DECIDED))
    false11 = [r for r in dec11 if S.is_false(r["x11g_verdict"], r["realized_truth_class"])]
    right11 = [r for r in dec11 if correct(r["x11g_verdict"], r["realized_truth_class"])]
    no_ratio = [r for r in false11 if r["drop1_lagc_ratio"] is None and r["drop2_lagc_ratio"] is None]

    def tilt_group(r: dict) -> Optional[str]:
        if r["cell"] not in (16, 19) or r["family"] not in S.POSITIVE:
            return None
        return f"cell{r['cell']}|s{r['slope_um_per_vx']}|{r['tilt_direction']}"

    sweep: dict[str, Any] = {}
    for limit in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.75):
        kept_right = [r for r in right11 if lag_rule(r, limit, 2) == "kept"]
        by_group: dict[str, list[int]] = {}
        for r in right11:
            g = tilt_group(r)
            if g is not None:
                by_group.setdefault(g, [0, 0])
                by_group[g][1] += 1
                by_group[g][0] += int(lag_rule(r, limit, 2) == "kept")
        sweep[f"{limit:.2f}"] = {"false_decisions_of_x11g_kept": sum(1 for r in false11 if lag_rule(r, limit, 2) == "kept"), "correct_decisions_of_x11g_kept": fr(len(kept_right), len(right11)),
                                 "outside_the_tilted_cells": fr(sum(1 for r in kept_right if r["cell"] not in (16, 19)), sum(1 for r in right11 if r["cell"] not in (16, 19))),
                                 "tilted_cells_positive_families_kept_of_correct_x11g": {g: by_group[g] for g in sorted(by_group)}}
    N = {"what": "post hoc. The limit of 0.25 is frozen; these rows have now been read, so any other value needs a fresh battery of its own. The smallest ratio on a false decision in earlier batteries is 0.41 (Probe T of Note 009) and 0.46 (the equal-grid regression).",
         "my_reading_of_the_rule_reproduces_x13c_on_the_rows_where_x11g_decides": {"rows": len(dec11), "rows_that_differ_two_ratio_rule": rule_two, "rows_that_differ_one_ratio_rule": rule_one},
         "false_decisions_of_x11g_by_family": dict(Counter(r["family"] for r in false11)),
         "false_decisions_of_x11g_with_no_ratio_formed": {"rows": len(no_ratio), "units": sorted({(r["parent_idx"], r["family"], r["pitch_um"], r["direction"]) for r in no_ratio}),
                                                          "subcases": sorted(r["subcase_label"] for r in no_ratio), "why_unavailable": dict(Counter(str(r["drop1_lagc_why_unavailable"]) for r in no_ratio)),
                                                          "lag_norm_um_min_max": [min(r["lagc_norm_um"] for r in no_ratio), max(r["lagc_norm_um"] for r in no_ratio)] if no_ratio else None,
                                                          "verdict_of_the_one_ratio_shadow": dict(Counter(r["x13c_oneratio_verdict"] for r in no_ratio)),
                                                          "pair_line_defined_on": sum(1 for r in no_ratio if r.get("pl_d_norm_vx") is not None)},
         "what_another_limit_would_keep_with_two_ratios_required": sweep}

    # ---- O. a forecast for the 64-parent reading, if the other 48 parents are like these 16 (not a result)
    def forecast_64(resamples: int = 20000, seed: int = 20261225) -> dict[str, Any]:
        parents = sorted({r["parent_idx"] for r in rows})
        ix = {pp: i for i, pp in enumerate(parents)}
        noise_of = {r["parent_idx"]: r["noise_model"] for r in rows}
        strata = [np.array([ix[pp] for pp in parents if noise_of[pp] == nm]) for nm in sorted(set(noise_of.values()))]
        assert [len(a) for a in strata] == [8, 8]
        pos = [r for r in rows if r["family"] in S.POSITIVE]
        tab: dict[str, np.ndarray] = {}

        def add(name: str, sel: Sequence[dict], hit: Any) -> None:
            a = np.zeros((2, len(parents)))
            for r in sel:
                a[1, ix[r["parent_idx"]]] += 1
                if hit(r):
                    a[0, ix[r["parent_idx"]]] += 1
            tab[name] = a

        for pt in S.PITCHES:
            pp_ = [r for r in pos if abs(r["pitch_um"] - pt) < 1e-9]
            c02 = [r for r in pp_ if r["cell"] in (0, 2) and r["realized_truth_class"] == "CORRECT"]
            c3 = [r for r in pp_ if r["cell"] == 3 and r["realized_truth_class"] == "WRONG"]
            c15 = [r for r in pp_ if r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
            add(f"support|{pt}", c02, lambda r: r["x13c_verdict"] == "SUPPORT")
            add(f"veto|{pt}", c3, lambda r: r["x13c_verdict"] == "CONTRADICT")
            add(f"corr_support|{pt}", [r for r in c02 if r["noise_model"] == S.CORR], lambda r: r["x13c_verdict"] == "SUPPORT")
            add(f"corr_veto|{pt}", [r for r in c3 if r["noise_model"] == S.CORR], lambda r: r["x13c_verdict"] == "CONTRADICT")
            add(f"cell15|{pt}", c15, lambda r: r["x13c_verdict"] == "SUPPORT")
            add(f"cell15_reference|{pt}", c15, lambda r: r["exp1010_psdfb_verdict"] == "SUPPORT")
        names = list(tab)
        T = np.stack([tab[n] for n in names])  # figure x (hits, rows) x parent
        rng = np.random.default_rng(seed)
        out: dict[str, Any] = {}
        for label, dirichlet in (("the 48 new parents drawn from the 16 seen, 24 of each noise model", False), ("the same, with the weight of each seen parent itself uncertain (Dirichlet weights)", True)):
            w = np.ones((resamples, len(parents)))  # the 16 seen parents count once
            for st in strata:
                pr = rng.dirichlet(np.ones(len(st)), size=resamples) if dirichlet else np.full((resamples, len(st)), 1.0 / len(st))
                extra = np.stack([rng.multinomial(24, pr[i]) for i in range(resamples)])
                w[:, st] += extra
            tot = np.einsum("rp,fkp->rfk", w, T)  # resample x figure x (hits, rows)
            f = {n: (tot[:, i, 0], tot[:, i, 1]) for i, n in enumerate(names)}
            ge = lambda n, floor_pct: 100.0 * f[n][0] >= floor_pct * f[n][1] - 1e-9  # noqa: E731
            prim = np.ones(resamples, bool)
            sub = np.ones(resamples, bool)
            c15_pitch = np.ones(resamples, bool)
            for pt in S.PITCHES:
                prim &= ge(f"support|{pt}", 25) & ge(f"veto|{pt}", 25)
                sub &= ge(f"corr_support|{pt}", 15) & ge(f"corr_veto|{pt}", 15)
                c15_pitch &= ge(f"cell15|{pt}", 20)
            k15 = sum(f[f"cell15|{pt}"][0] for pt in S.PITCHES)
            n15 = sum(f[f"cell15|{pt}"][1] for pt in S.PITCHES)
            kref = sum(f[f"cell15_reference|{pt}"][0] for pt in S.PITCHES)
            c_abs = c15_pitch & (100.0 * k15 >= 25 * n15 - 1e-9)
            c_ret = 20.0 * k15 >= 9 * kref - 1e-9
            share = lambda a: round(float(np.mean(a)), 4)  # noqa: E731
            block = {"S2_primary_met": share(prim), "S2_correlated_subfloor_met": share(sub), "S2_met": share(prim & sub), "S2c_absolute_clause_met": share(c_abs), "S2c_retention_clause_met": share(c_ret), "S2c_met": share(c_abs | c_ret),
                     "S2_and_S2c_met": share(prim & sub & (c_abs | c_ret)), "figures_95_interval": {}}
            for pt in S.PITCHES:
                for n in (f"support|{pt}", f"veto|{pt}", f"corr_support|{pt}", f"corr_veto|{pt}", f"cell15|{pt}"):
                    v = f[n][0] / f[n][1]
                    block["figures_95_interval"][n] = [round(float(x), 4) for x in np.quantile(v, [0.025, 0.5, 0.975])]
            block["correlated_subfloor_by_figure"] = {n: share(ge(n, 15)) for n in names if n.startswith("corr_")}
            out[label] = block
        return {"what": "a forecast, not a result: the 16 parents of Stage 3a as they are, and 48 more resampled from them. It says nothing about S1 (no false decision has been seen, so there is nothing to resample) and it assumes the other three cosets are like this one.",
                "resamples": resamples, "seed": seed, **out}

    O = forecast_64()

    # ---- J. how many rows each floor was cleared by
    sc = summ["scorer"]
    J: dict[str, Any] = {}

    def margin(name: str, kn: Sequence[Any], floor: float) -> None:
        k, n = int(kn[0]), int(kn[1])
        need = int(math.ceil(floor * n - 1e-12))
        J[name] = {"count": k, "of": n, "fraction": None if n == 0 else round(k / n, 4), "floor": floor, "smallest_count_that_clears": need, "rows_to_spare": k - need}

    for p, blk in sc["S2_yield"]["by_pitch"].items():
        margin(f"S2 support, cells 0 and 2 | {p}", blk["cells0and2_support"], 0.25)
        margin(f"S2 veto, cell 3 | {p}", blk["cell3_veto"], 0.25)
        margin(f"S2 correlated support, cells 0 and 2 | {p}", blk["correlated_cells0and2_support"], 0.15)
        margin(f"S2 correlated veto, cell 3 | {p}", blk["correlated_cell3_veto"], 0.15)
    for k, v in sc["S2b_realisation"]["by_cell_and_pitch"].items():
        margin(f"S2b {k}", v, 0.60)
    for p, v in sc["S2c_cell_15"]["by_pitch_support"].items():
        margin(f"S2c support | {p}", v, 0.20)
    margin("S2c support | pooled", sc["S2c_cell_15"]["pooled_support"], 0.25)
    margin("S2c retention (not met; the absolute clause carries the rule)", [sc["S2c_cell_15"]["pooled_support"][0], sc["S2c_cell_15"]["reference_nx_exp1010_supports"]], 0.45)
    sh = sc["shadow_x13c_oneratio"]
    margin("shadow recovery", [sh["recovered_by_oneratio"], sh["x13c_unavailable_lost_correct_rows"]], 0.50)

    # ---- K. the cost by lattice position and noise model
    per_parent: dict[int, float] = defaultdict(float)
    for k, u in units["units"].items():
        per_parent[int(k.split("_")[1][1:])] += float(u["seconds_unit"])
    lev = {int(r["parent_idx"]): (r["lattice_position"], r["noise_model"]) for r in rows}
    grp: dict[str, list[float]] = defaultdict(list)
    for p, s in per_parent.items():
        grp[f"{lev[p][0]} | {lev[p][1]}"].append(s / 60.0)
    sec_cell = defaultdict(list)
    for r in rows:
        sec_cell[f"cell{r['cell']:02d}"].append(r["seconds_evaluation"])
    K = {"core_minutes_per_parent": {str(p): round(s / 60.0, 1) for p, s in sorted(per_parent.items())}, "core_minutes_per_parent_mean_by_lattice_position_and_noise_model": {k: [round(float(np.mean(v)), 1), len(v)] for k, v in sorted(grp.items())},
         "core_hours_total": round(sum(per_parent.values()) / 3600.0, 2), "seconds_per_observation_mean_by_cell": {k: round(float(np.mean(v)), 2) for k, v in sorted(sec_cell.items())},
         "share_of_the_core_time_by_cell": {k: round(float(np.sum(v)) / float(sum(r["seconds_evaluation"] for r in rows)), 4) for k, v in sorted(sec_cell.items())},
         "note": "the other 48 parents hold each combination of lattice position and noise model 12 times, as these 16 hold each 4 times, so three times the measured total is the estimate"}

    # ---- L. the signed decisions of x13c
    L = {"signed": sum(1 for r in rows if r["x13c_verdict"] in S.DECIDED), "supports_of_a_CORRECT_proposal": sum(1 for r in rows if r["x13c_verdict"] == "SUPPORT" and r["realized_truth_class"] == "CORRECT"),
         "vetoes_of_a_WRONG_proposal": sum(1 for r in rows if r["x13c_verdict"] == "CONTRADICT" and r["realized_truth_class"] == "WRONG"),
         "vetoes_without_correspondence": sum(1 for r in rows if r["x13c_verdict"] == "CONTRADICT" and r["realized_truth_class"] == "NO_CORRESPONDENCE"),
         "false": sum(1 for r in rows if S.is_false(r["x13c_verdict"], r["realized_truth_class"])),
         "by_cell_and_kind": {f"cell{c:02d}": dict(Counter(f"{r['x13c_verdict']} of {r['realized_truth_class']}" for r in rows if r["cell"] == c and r["x13c_verdict"] in S.DECIDED)) for c in sorted({r["cell"] for r in rows})
                              if any(r["cell"] == c and r["x13c_verdict"] in S.DECIDED for r in rows)},
         "by_family": dict(Counter(r["family"] for r in rows if r["x13c_verdict"] in S.DECIDED)), "by_noise_model": dict(Counter(r["noise_model"] for r in rows if r["x13c_verdict"] in S.DECIDED)),
         "by_pitch": dict(Counter(str(r["pitch_um"]) for r in rows if r["x13c_verdict"] in S.DECIDED)),
         "rows_on_which_a_rule_could_be_false": {"SUPPORT_would_be_false": sum(1 for r in rows if r["realized_truth_class"] != "CORRECT"), "veto_would_be_false": sum(1 for r in rows if r["realized_truth_class"] == "CORRECT")}}

    doc = {"what": "Note 013, Stage 3a: second descriptive tables. Written after the summary and the first post hoc tables were read; chosen knowing the outcome; no number here is a bar and none was predicted.",
           "written_utc": S.utc(), "rows": len(rows), "rows_sha256": S.file_sha(HERE / "n13_stage3a_rows.csv"), "script_sha256": S.file_sha(HERE / f"{STEM}.py"),
           "G_decisions_near_the_tolerance": G, "H_pair_line_where_the_lag_test_removed_a_decision": H, "I_lag_ratios": I, "M_lag_ratio_on_every_false_decision_of_x11g": M, "N_false_decisions_no_ratio_reached_and_other_limits": N, "O_forecast_for_64_parents": O, "J_rows_to_spare_at_each_floor": J, "K_cost": K, "L_signed_decisions_of_x13c": L}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8")
    print("G", json.dumps({k: v for k, v in G.items() if k not in ("by_layer", "the_twelve_decisions_of_x13c_nearest_the_tolerance")}))
    for col in S.LAYERS:
        print("G", col, json.dumps(G["by_layer"][col]))
    for r in G["the_twelve_decisions_of_x13c_nearest_the_tolerance"][:6]:
        print("G near", json.dumps(r))
    for k, v in H.items():
        print("H", k, json.dumps(v)[:1500])
    for k, v in I.items():
        print("I", k, json.dumps(v)[:1500])
    for k, v in M.items():
        print("M", k, json.dumps(v))
    for k, v in N.items():
        print("N", k, json.dumps(v, default=S._default)[:400])
    for k, v in O.items():
        print("O", k, json.dumps(v))
    print("K", json.dumps(K))
    print("L", json.dumps(L))
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
