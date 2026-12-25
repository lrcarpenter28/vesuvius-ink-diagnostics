"""Note 015, Stage 3b: the reading (`0.00 CU`; builds no world, draws no world seed).

Written while the stage ran and before any row of it was read.  It is tested on the committed rows of Stage 3a alone
(`--part selftest`), its digest is recorded while units of the stage are still running (`--part freeze`), and it reads
the stage only when all 384 units are on disk (`--part analyse`).

Every rule it applies was fixed before the draw:

    the stop rules       `score_v2_schedule_stop_rules` of the pinned builder, and `own_stop_rules` of the frozen
                         Stage 3a driver (the same rules without rounding); the two must agree
    Decision 34, the direction call, the shadow's two denominators, the parent bound, the label of the stage
                         `n15_stage3b_rules.py`, whose digest the design freeze records
    the predicted figures  `per_parent_counts` of `n15_stage3b_forecast.py`: a predicted figure and its outcome have
                         one definition

Each reading is given for the 48 unseen parents alone, for the 64 parents pooled, and for each block of 16 parents
(Stage 3a and the three blocks of Stage 3b).  The tables this file adds beside the rules are descriptions.

    python -B -W error::RuntimeWarning n15_stage3b_analysis.py --part selftest   # Stage 3a rows only
    python -B -W error::RuntimeWarning n15_stage3b_analysis.py --part freeze     # digest on record before the stage ends
    python -B -W error::RuntimeWarning n15_stage3b_analysis.py --part analyse    # after the stage; writes the summary
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver of Stage 3a: reader, stop rules without rounding, tabulations)
import n15_stage3b as B  # noqa: E402  (the driver of Stage 3b: blocks, row files, design)
import n15_stage3b_forecast as F  # noqa: E402  (the figure definitions the predictions were made with)
import n15_stage3b_rules as R  # noqa: E402  (the readings fixed before the draw)

STEM = "n15_stage3b"
THIS = HERE / f"{STEM}_analysis.py"
TOL = 25.0
X13, REF, SHADOW, X11G = R.X13, R.REF, R.SHADOW, R.X11G
ROUTING = ("psd_input_singular_routed_n", "psd_backstop_exception_routed_n", "psd_committed_raised_n", "psd_fallback_used_n")
SCOPE_48, SCOPE_64 = "the_48_unseen_parents_alone", "the_64_parents_pooled"
FREEZE_SCOPE = {SCOPE_48: "the_48_new_parents_alone", SCOPE_64: "the_64_parents_pooled"}
FRESH = {"resamples": 20000, "seed": [20261225, 15, 3]}  # picks stand-in parents only; no world is drawn from it
ORDER = lambda r: (r["parent_idx"], S.FAMILIES.index(r["family"]), r["pitch_um"], r["cell"], r["obs_index_in_slot"])  # noqa: E731


def fr(k: int, n: int) -> list[Any]:
    return [int(k), int(n), None if n == 0 else round(k / n, 4)]


def q5(v: Sequence[Any]) -> Optional[list[float]]:
    a = [float(x) for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return None if not a else [round(float(x), 4) for x in np.quantile(np.asarray(a), [0.0, 0.25, 0.5, 0.75, 1.0])]


def roundtrip(x: Any) -> Any:
    return json.loads(json.dumps(x, default=S._default))


# ---------------------------------------------------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------------------------------------------------
def pool(*tables: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Row tables of one design put together: every row gets every column (None where its table has none), in the order of the stage."""
    cols: list[str] = []
    for t in tables:
        for k in (t[0].keys() if t else ()):
            if k not in cols:
                cols.append(k)
    out = [{c: r.get(c) for c in cols} for t in tables for r in t]
    out.sort(key=ORDER)
    return out


def planned_slots(parents: Sequence[int]) -> dict[tuple, int]:
    from vesuvius_lab import round10_11_v2_builder as v2b

    return {(p, fam, int(c["cell"]), pitch): int(c["obs_per_pitch"]) for p in parents for fam in S.FAMILIES for c in v2b.cells_for_family_v2(fam) for pitch in S.PITCHES}


def parent_of_unit(key: str) -> int:
    return int(key.split("_p")[1][:2])


def ident(r: dict[str, Any]) -> dict[str, Any]:
    e = r.get("true_median_error_um")
    return {"parent_idx": r["parent_idx"], "block": B.block_of(r["parent_idx"]), "family": r["family"], "cell": r["cell"], "pitch_um": r["pitch_um"], "direction": r["direction"], "obs_index_in_slot": r["obs_index_in_slot"],
            "subcase_label": r["subcase_label"], "noise_model": r["noise_model"], "lattice_position": r["lattice_position"], "faint_corner": r["faint_corner"], "realized_truth_class": r["realized_truth_class"],
            "true_median_error_um": e, "label_distance_from_the_tolerance_um": None if e is None else round(float(e) - TOL, 3), "entropy_tuple": r["entropy_tuple"], "volume_sha256_16": r["volume_sha256_16"], "obs_digest": r["obs_digest"],
            "verdicts": {c: r.get(c) for c in S.LAYERS}, "x11g_reason": r.get("x11g_reason"), "x13c_reason": r.get("x13c_reason"), "x13c_oneratio_reason": r.get("x13c_oneratio_reason"), "error_estimate_um": r.get("error_estimate_um"),
            "interval_um": [r.get("error_ci_low_um"), r.get("error_ci_high_um")], "d_gate_vx": r.get("d_gate_vx"), "lag_ratios": [r.get("drop1_lagc_ratio"), r.get("drop2_lagc_ratio")], "lag_norm_um": r.get("lagc_norm_um")}


# ---------------------------------------------------------------------------------------------------------------------
# tables beside the rules
# ---------------------------------------------------------------------------------------------------------------------
def s1_table(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Every layer: what it signs, what of that is false and where, and the bound on the share of parents with a false decision."""
    parents = sorted({r["parent_idx"] for r in rows})
    out: dict[str, Any] = {"parents": len(parents), "rows": len(rows), "by_layer": {}}
    for layer in S.LAYERS:
        bad = [r for r in rows if S.is_false(r[layer], r["realized_truth_class"])]
        pw = sorted({r["parent_idx"] for r in bad})
        b = R.parent_bound(len(parents), len(pw))
        out["by_layer"][layer] = {
            "signed_decisions": sum(1 for r in rows if r[layer] in S.DECIDED), "supports_of_a_CORRECT_proposal": sum(1 for r in rows if r[layer] == "SUPPORT" and r["realized_truth_class"] == "CORRECT"),
            "vetoes_of_a_WRONG_proposal": sum(1 for r in rows if r[layer] == "CONTRADICT" and r["realized_truth_class"] == "WRONG"),
            "vetoes_without_correspondence": sum(1 for r in rows if r[layer] == "CONTRADICT" and r["realized_truth_class"] == "NO_CORRESPONDENCE"),
            "false_decisions": len(bad), "false_supports": sum(1 for r in bad if r[layer] == "SUPPORT"), "false_vetoes": sum(1 for r in bad if r[layer] == "CONTRADICT"),
            "false_supports_by_truth_class": dict(Counter(r["realized_truth_class"] for r in bad if r[layer] == "SUPPORT")), "false_by_cell": dict(sorted(Counter(f"cell{r['cell']:02d}" for r in bad).items())),
            "false_by_family": dict(Counter(r["family"] for r in bad)), "false_by_pitch": dict(Counter(str(r["pitch_um"]) for r in bad)), "false_by_noise_model": dict(Counter(r["noise_model"] for r in bad)),
            "false_by_direction": dict(Counter(r["direction"] for r in bad)), "false_by_block": dict(sorted(Counter(B.block_of(r["parent_idx"]) for r in bad).items())),
            "parents_with_a_false_decision": pw, "one_sided_95_upper_bound_on_the_share_of_parents_with_a_false_decision": b["one_sided_95_upper_bound_on_the_share"]}
    out["every_false_row_of_x13c_or_of_the_one_ratio_shadow"] = [ident(r) for r in rows if S.is_false(r[X13], r["realized_truth_class"]) or S.is_false(r[SHADOW], r["realized_truth_class"])]
    out["nesting"] = {"x13c_decisions_that_are_not_the_x11g_verdict": sum(1 for r in rows if r[X13] in S.DECIDED and r[X13] != r[X11G]), "shadow_decisions_that_are_not_the_x11g_verdict": sum(1 for r in rows if r[SHADOW] in S.DECIDED and r[SHADOW] != r[X11G]),
                      "x13c_decisions_the_shadow_does_not_make": sum(1 for r in rows if r[X13] in S.DECIDED and r[SHADOW] != r[X13]),
                      "x11g_decisions_that_are_not_the_x11_verdict": sum(1 for r in rows if r[X11G] in S.DECIDED and r[X11G] != r["x11_verdict"]),
                      "x11_decisions_that_are_not_the_reference_verdict": sum(1 for r in rows if r["x11_verdict"] in S.DECIDED and r["x11_verdict"] != r[REF])}
    return out


def exceptions_and_routing(rows: Sequence[dict[str, Any]], failures: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ff = [r for r in rows if (r.get("fold_fit_exceptions_n") or 0) > 0]
    ev = [r for r in rows if r.get("evaluator_exception") not in (None, "", "None")]
    raised = [r for r in rows if r.get("evaluation_raised") not in (None, "", "None", False)]
    out: dict[str, Any] = {
        "rows_with_a_fold_fit_exception": len(ff), "fold_fit_exceptions_total": int(sum(r["fold_fit_exceptions_n"] for r in ff)), "first_exception_by_kind": dict(Counter(str(r.get("fold_fit_exception_first"))[:90] for r in ff).most_common(12)),
        "fold_fit_by_family_and_cell": dict(Counter(f"{r['family'][:2]}|cell{r['cell']:02d}" for r in ff).most_common(20)), "verdict_of_the_reference_on_those_rows": dict(Counter(str(r[REF]) for r in ff)),
        "verdict_of_x13c_on_those_rows": dict(Counter(str(r[X13]) for r in ff)), "false_decisions_of_any_layer_on_those_rows": sum(1 for r in ff if any(S.is_false(r[c], r["realized_truth_class"]) for c in S.LAYERS)),
        "rows_with_an_evaluator_message": len(ev), "evaluator_message_by_kind": dict(Counter(str(r.get("evaluator_exception"))[:90] for r in ev).most_common(12)),
        "rows_where_the_evaluation_raised": len(raised), "evaluations_that_raised": [dict(ident(r), evaluation_raised=r.get("evaluation_raised")) for r in raised[:20]],
        "slots_that_failed_to_build": len(failures), "build_failures": list(failures)[:20], "routing": {}}
    for k in ROUTING:
        g = [r for r in rows if (r.get(k) or 0) > 0]
        out["routing"][k] = {"rows_with_any": len(g), "total": int(sum(r[k] for r in g)), "by_family_and_cell": dict(sorted(Counter(f"{r['family'][:2]}|cell{r['cell']:02d}" for r in g).items())),
                             "by_block": dict(sorted(Counter(B.block_of(r["parent_idx"]) for r in g).items())), "signed_by_x13c_on_those_rows": sum(1 for r in g if r[X13] in S.DECIDED),
                             "signed_by_any_layer_on_those_rows": sum(1 for r in g if any(r[c] in S.DECIDED for c in S.LAYERS)),
                             "false_decisions_of_any_layer_on_those_rows": sum(1 for r in g if any(S.is_false(r[c], r["realized_truth_class"]) for c in S.LAYERS))}
    return out


def lag_block(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The largest formed lag ratio on every false decision of x11g: the rule removes a decision when a formed ratio is over its limit of 0.25."""
    false = [r for r in rows if S.is_false(r[X11G], r["realized_truth_class"])]
    largest: list[tuple[float, dict[str, Any]]] = []
    formed: Counter = Counter()
    for r in false:
        v = [x for x in (r.get("drop1_lagc_ratio"), r.get("drop2_lagc_ratio")) if x is not None]
        formed[str(len(v))] += 1
        if v:
            largest.append((max(v), r))
    vals = [x for x, _ in largest]
    low = sorted(largest, key=lambda t: t[0])[:8]
    none = [r for r in false if r.get("drop1_lagc_ratio") is None and r.get("drop2_lagc_ratio") is None]
    return {"false_decisions_of_x11g": len(false), "by_cell": dict(sorted(Counter(f"cell{r['cell']:02d}" for r in false).items())), "by_family": dict(Counter(r["family"] for r in false)),
            "ratios_formed_per_false_row": dict(formed), "verdict_of_x13c_on_them": dict(Counter(str(r[X13]) for r in false)), "verdict_of_the_one_ratio_shadow_on_them": dict(Counter(str(r[SHADOW]) for r in false)),
            "reason_of_x13c_on_them": dict(Counter(str(r.get("x13c_reason")) for r in false).most_common(6)), "largest_formed_ratio_min_q1_median_q3_max": q5(vals),
            "at_or_under": {str(t): sum(1 for x in vals if x <= t) for t in (0.25, 0.3, 0.4, 0.5, 0.6, 0.7)}, "smallest_largest_ratio": None if not vals else round(min(vals), 4),
            "the_eight_nearest_the_limit": [dict(ident(r), largest_formed_ratio=round(x, 4)) for x, r in low],
            "with_no_ratio_formed": {"rows": len(none), "verdict_of_x13c": dict(Counter(str(r[X13]) for r in none)), "verdict_of_the_one_ratio_shadow": dict(Counter(str(r[SHADOW]) for r in none)),
                                     "why_unavailable": dict(Counter(str(r.get("drop1_lagc_why_unavailable")) for r in none))}}


def tolerance_block(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    lab = [r for r in rows if r.get("true_median_error_um") is not None]
    out: dict[str, Any] = {"rows_with_a_labelled_error": len(lab), "rows_labelled_within_um_of_the_tolerance": {str(w): sum(1 for r in lab if abs(r["true_median_error_um"] - TOL) <= w) for w in (1.0, 2.0, 3.0, 5.0)}, "by_layer": {}}
    for col in S.LAYERS:
        sup = [r for r in lab if r[col] == "SUPPORT"]
        con = [r for r in lab if r[col] == "CONTRADICT"]
        out["by_layer"][col] = {"signed_within_um_of_the_tolerance": {str(w): sum(1 for r in sup + con if abs(r["true_median_error_um"] - TOL) <= w) for w in (1.0, 2.0, 3.0, 5.0)},
                                "largest_labelled_error_of_a_SUPPORT_um": None if not sup else round(max(r["true_median_error_um"] for r in sup), 3),
                                "smallest_labelled_error_of_a_veto_um": None if not con else round(min(r["true_median_error_um"] for r in con), 3), "supports": len(sup), "vetoes": len(con)}
    near = sorted((r for r in lab if r[X13] in S.DECIDED), key=lambda r: abs(r["true_median_error_um"] - TOL))[:12]
    out["the_twelve_decisions_of_x13c_nearest_the_tolerance"] = [ident(r) for r in near]
    return out


def s2_split(rows: Sequence[dict[str, Any]], pred: Callable[[dict[str, Any]], bool], col: str = X13) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in S.PITCHES:
        g = [r for r in rows if r["family"] in S.POSITIVE and S.near(r["pitch_um"], p) and pred(r)]
        sup = [r for r in g if r["cell"] in (0, 2) and r["realized_truth_class"] == "CORRECT"]
        vet = [r for r in g if r["cell"] == 3 and r["realized_truth_class"] == "WRONG"]
        out[str(p)] = {"cells0and2_support": fr(sum(1 for r in sup if r[col] == "SUPPORT"), len(sup)), "cell3_veto": fr(sum(1 for r in vet if r[col] == "CONTRADICT"), len(vet))}
    return out


def by_factor(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for fac in S.FACTORS:
        levels = sorted({str(r[fac]) for r in rows})
        d[fac] = {lv: {"parents": sorted({r["parent_idx"] for r in rows if str(r[fac]) == lv}), **s2_split(rows, lambda r, lv=lv, fac=fac: str(r[fac]) == lv)} for lv in levels}
    return d


def by_parent(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    e: dict[str, Any] = {}
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["parent_idx"]].append(r)
    for par in sorted(groups):
        g = groups[par]
        e[str(par)] = {"block": B.block_of(par), "levels": {fac: g[0][fac] for fac in S.FACTORS}, **s2_split(g, lambda r: True), "signed_by_x13c": int(sum(1 for r in g if r[X13] in S.DECIDED)),
                       "false_by_layer": {c: int(sum(1 for r in g if S.is_false(r[c], r["realized_truth_class"]))) for c in S.LAYERS}, "rows": len(g)}
    return e


def figures(rows: Sequence[dict[str, Any]], units: dict[str, Any]) -> dict[str, Any]:
    """Every figure of the forecast on these rows: fractions as [hits, rows, fraction], counts as one number, and the counts by parent the resampling uses."""
    parents = sorted({r["parent_idx"] for r in rows})
    mine = {k: u for k, u in units.items() if parent_of_unit(k) in set(parents)}
    try:
        frac, count = F.per_parent_counts(rows, mine, parents)
    except AssertionError as exc:
        return {"not_evaluable": f"the figure definitions refuse these rows: {exc}"}
    return {"fractions": {k: fr(int(v[0].sum()), int(v[1].sum())) for k, v in frac.items()}, "counts": {k: (round(float(v.sum()), 1) if k == "core_seconds" else int(v.sum())) for k, v in count.items()},
            "_frac": frac, "_count": count, "_parents": parents}


def fresh_forecast(fig: dict[str, Any], noise_of: dict[int, str], n_new: int = 64) -> dict[str, Any]:
    """If a fresh draw of the 64-parent schedule were like these parents: how often each yield rule would be met (a description, not a result).

    The parents of each noise model stand in for half of the new parents, with Dirichlet weights, as in the forecast written before the draw.
    """
    if "_frac" not in fig:
        return {"not_evaluable": fig.get("not_evaluable")}
    frac, parents = fig["_frac"], fig["_parents"]
    rng = np.random.default_rng(FRESH["seed"])
    n_res, n_par = FRESH["resamples"], len(parents)
    names = list(frac)
    fm = np.stack([frac[n] for n in names])
    fi = {n: i for i, n in enumerate(names)}
    groups: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(parents):
        groups[noise_of[p]].append(i)
    w = np.zeros((n_res, n_par))
    for nm in sorted(groups):
        g = np.asarray(groups[nm])
        w[:, g] = rng.multinomial(n_new // len(groups), rng.dirichlet(np.ones(len(g)), size=n_res))
    tot = np.einsum("rp,fkp->rfk", w, fm)
    k = {n: tot[:, i, 0] for n, i in fi.items()}
    n_ = {n: tot[:, i, 1] for n, i in fi.items()}
    ge = lambda name, num, den: (den * k[name] >= num * n_[name] - 1e-9) & (n_[name] > 0)  # noqa: E731
    prim = np.ones(n_res, bool)
    sub = np.ones(n_res, bool)
    s2b = np.ones(n_res, bool)
    c15p = np.ones(n_res, bool)
    for p in S.PITCHES:
        prim &= ge(f"x13c|support|{p}", 1, 4) & ge(f"x13c|veto|{p}", 1, 4)
        sub &= ge(f"x13c|correlated_support|{p}", 3, 20) & ge(f"x13c|correlated_veto|{p}", 3, 20)
        c15p &= ge(f"x13c|cell15_support|{p}", 1, 5)
        for cell in (0, 2, 3):
            s2b &= ge(f"realisation|cell{cell}|{p}", 3, 5)
    k15 = sum(k[f"x13c|cell15_support|{p}"] for p in S.PITCHES)
    n15 = sum(n_[f"x13c|cell15_support|{p}"] for p in S.PITCHES)
    kref = sum(k[f"reference|cell15_support|{p}"] for p in S.PITCHES)
    c_abs = c15p & (4 * k15 >= n15 - 1e-9)
    c_ret = (kref > 0) & (20 * k15 >= 9 * kref - 1e-9)
    s2c = c_abs | c_ret
    p9 = 9.362
    branch_a = np.zeros(n_res, bool)
    missed = np.zeros(n_res, bool)
    revised = np.ones(n_res, bool)
    for st in ("support", "veto"):
        miss = ~ge(f"x13c|correlated_{st}|{p9}", 3, 20)
        kept = ge(f"retention|correlated_{st}|{p9}", 3, 4)
        missed |= miss
        branch_a |= miss & (ge(f"reference|correlated_{st}|{p9}", 1, 5) | ~kept)
        revised &= ~miss | (ge(f"x13c|correlated_{st}|{p9}", 1, 10) & kept)
    others = prim & s2b & s2c
    miss864 = ~(ge("x13c|correlated_support|8.64", 3, 20) & ge("x13c|correlated_veto|8.64", 3, 20))
    share = lambda a: round(float(np.mean(a)), 4)  # noqa: E731
    return {"parents_standing_in": n_par, "new_parents": n_new, "resamples": n_res, "seed": FRESH["seed"], "strata": "noise model, Dirichlet weights",
            "share_of_resamples_in_which": {"S2_primary_is_met": share(prim), "S2_correlated_subfloor_is_met": share(sub), "S2b_is_met": share(s2b), "S2c_absolute_clause_is_met": share(c_abs), "S2c_retention_clause_is_met": share(c_ret),
                                            "S2c_is_met": share(s2c), "S2_S2b_and_S2c_are_all_met": share(prim & sub & s2b & s2c), "decision_34_no_miss_at_9.362": share(~missed), "decision_34_branch_A": share(branch_a),
                                            "decision_34_branch_B": share(missed & ~branch_a & others), "decision_34_a_miss_with_another_yield_rule_missed": share(missed & ~branch_a & ~others),
                                            "the_revised_subfloor_clause_of_branch_34B_is_met_at_9.362": share(revised), "a_correlated_subfloor_miss_at_8.64": share(miss864),
                                            "every_yield_rule_is_met_with_the_revised_clause_at_9.362": share(prim & s2b & s2c & revised & ~miss864)}}


# ---------------------------------------------------------------------------------------------------------------------
# one set of rows
# ---------------------------------------------------------------------------------------------------------------------
def scope_block(rows: list[dict[str, Any]], failures: Sequence[dict[str, Any]], units: dict[str, Any]) -> dict[str, Any]:
    parents = sorted({r["parent_idx"] for r in rows})
    planned = planned_slots(parents)
    sc = S.score(rows)
    own = S.own_stop_rules(rows)
    d34 = R.decision_34(rows, own)
    shadow = R.shadow_recovery(rows)
    fig = figures(rows, units)
    noise_of = {r["parent_idx"]: r["noise_model"] for r in rows}
    out = {"parents": parents, "rows": len(rows), "blocks": dict(sorted(Counter(B.block_of(p) for p in parents).items())), "scorer": sc, "own_stop_rules": own, "own_agrees_with_the_scorer": S.agrees_with_scorer(own, sc),
           "decision_34": d34, "reading": R.reading_of(own, d34), "S1": s1_table(rows), "shadow": dict(shadow, scorer=sc["shadow_x13c_oneratio"]), "direction": R.direction_table(rows),
           "direction_by_noise_model": {nm: R.direction_table([r for r in rows if r["noise_model"] == nm])["by_pitch"] for nm in (S.WHITE, S.CORR)},
           "exceptions_and_routing": exceptions_and_routing(rows, failures), "lag_ratios_on_false_decisions_of_x11g": lag_block(rows), "near_the_tolerance": tolerance_block(rows), "by_factor": by_factor(rows), "by_parent": by_parent(rows),
           "tabulations": S.tabulate(rows, list(failures), planned_by_slot=planned), "figures": {k: v for k, v in fig.items() if not k.startswith("_")}, "if_a_fresh_64_parent_draw_were_like_these_parents": fresh_forecast(fig, noise_of)}
    out["_fig"] = fig
    return out


# ---------------------------------------------------------------------------------------------------------------------
# did the stage run as frozen
# ---------------------------------------------------------------------------------------------------------------------
def integrity(rows: Sequence[dict[str, Any]], ud: dict[str, Any], *, parents_expected: Sequence[int], namespace: int, files: dict[str, Path], schema_file: Path, design_digest: str, freeze_file: Path,
              seen_rows: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    """`rows` are the rows of the stage as read from `files`; `ud` is its unit record; `seen_rows` are rows of other stages under the same namespace (their tuples must not recur)."""
    planned = planned_slots(parents_expected)
    got = Counter((r["parent_idx"], r["family"], r["cell"], r["pitch_um"]) for r in rows)
    slots_ok = bool(all(got.get(k, 0) == n for k, n in planned.items()) and sum(got.values()) == sum(planned.values()))
    fz = json.loads(freeze_file.read_text(encoding="utf-8"))
    units = ud["units"]
    n_units = len(parents_expected) * len(S.FAMILIES) * len(S.PITCHES)
    tuples = {tuple(r["entropy_tuple"]) for r in rows}
    seen_tuples = {tuple(r["entropy_tuple"]) for r in seen_rows}
    tuple_ok = bool(all(r["entropy_tuple"][0] == S.ROOT and r["entropy_tuple"][1] == namespace and r["entropy_tuple"][2] == r["parent_idx"] and not (set(r["entropy_tuple"]) & set(S.RESERVED)) and r["root"] == S.ROOT
                        and r["namespace"] == namespace for r in rows))
    raised = sum(1 for r in rows if r.get("evaluation_raised") not in (None, "", "None", False))
    claims = [
        {"claim": "the row files and the schema are the ones the unit record names, and the record carries the digest of the design freeze and of the frozen design",
         "ok": bool(all(S.file_sha(p) == ud["rows_sha256"][lab] for lab, p in files.items()) and set(files) == set(ud["rows_sha256"]) and S.file_sha(schema_file) == ud["rows_schema_sha256"] and ud["design_digest"] == design_digest == fz["design_digest"]
                    and ud["freeze_sha256"] == S.file_sha(freeze_file))},
        {"claim": f"every unit is on record ({n_units}) and every planned observation was built and evaluated ({sum(planned.values())} rows): no slot failed to build and no evaluation raised",
         "ok": bool(len(units) == n_units and slots_ok and len(rows) == sum(planned.values()) == ud["rows"] == ud["planned_rows"] and not ud["build_failures"] and raised == 0 and sorted({r["parent_idx"] for r in rows}) == sorted(parents_expected)),
         "units": len(units), "rows": len(rows), "planned": int(sum(planned.values())), "build_failures": len(ud["build_failures"]), "evaluations_that_raised": raised},
        {"claim": "every unit resolved the backend to rust, and every row names it", "ok": bool(all(u["resolved_backend"] == [S.MUST_RESOLVE_TO] for u in units.values()) and all(r["resolved_backend"] == S.MUST_RESOLVE_TO for r in rows))},
        {"claim": "every entropy tuple is under root 1069700 and the stage's namespace, carries its parent, holds no reserved value in any position, and is the tuple of no other stage under the namespace",
         "ok": bool(tuple_ok and not (tuples & seen_tuples)), "distinct_tuples": len(tuples), "tuples_shared_with_another_stage": len(tuples & seen_tuples)},
        {"claim": "the design freeze was written before the first unit of the stage finished", "ok": bool(fz["written_utc"] < ud["first_unit_finished_utc"]), "freeze_written_utc": fz["written_utc"], "first_unit_finished_utc": ud["first_unit_finished_utc"],
         "last_unit_finished_utc": ud["last_unit_finished_utc"]},
    ]
    return {"claims": claims, "clean": bool(all(c["ok"] for c in claims))}


# ---------------------------------------------------------------------------------------------------------------------
# predictions against outcomes
# ---------------------------------------------------------------------------------------------------------------------
OTHER_CALLS = (("the stage runs clean", "clean"), ("no row carries a fold-fit exception", "no_fold_fit"), ("the backstop and committed-raised counters", "psd_zero"), ("the three units run again in pure Python", "python_replay"),
               ("the one-ratio shadow signs no false decision", "shadow_clean"), ("at least one of the three new blocks", "a_block_under_the_subfloor"), ("every false decision of x11g on the 48 parents", "lag_over_0.40"))


def d34_category(outcome: str) -> str:
    return {"NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED": "no_miss_at_9.362", "BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING": "branch_34B", "BRANCH_34A_HARD_STOP": "branch_34A"}.get(outcome, "a_miss_with_neither_branch")


def compare_predictions(pred: dict[str, Any], scopes: dict[str, dict[str, Any]], *, clean: bool, new_blocks: Sequence[str], replay: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Each range and each call of the design freeze beside what came out.  `scopes` holds the blocks of `scope_block` under SCOPE_48, SCOPE_64 and the names in `new_blocks`."""
    out: dict[str, Any] = {"ranges": {}, "ranges_inside": {}}
    for scope, fscope in FREEZE_SCOPE.items():
        figs = scopes[scope]["figures"].get("fractions")
        out["ranges"][scope] = {}
        for group in ("headline", "secondary"):
            res = {}
            for name, rng in pred["ranges"][fscope][group].items():
                v = None if figs is None or name not in figs else figs[name]
                val = None if v is None or v[1] == 0 else v[0] / v[1]
                res[name] = {"predicted_range": rng, "outcome": None if v is None else v, "inside": None if val is None else bool(rng[0] - 1e-9 <= val <= rng[1] + 1e-9)}
            ev = [x for x in res.values() if x["inside"] is not None]
            out["ranges"][scope][group] = res
            out["ranges_inside"][f"{scope}|{group}"] = {"inside": sum(1 for x in ev if x["inside"]), "of": len(ev), "expected_if_the_ranges_are_nine_in_ten": round(0.9 * len(ev), 1),
                                                        "outside": sorted(n for n, x in res.items() if x["inside"] is False)}
    c48 = scopes[SCOPE_48]["figures"].get("counts") or {}
    cp = pred["counts_on_the_48_new_parents"]
    out["counts_on_the_48_unseen_parents"] = {name: {"predicted_range": rng, "outcome": c48.get(name), "inside": None if c48.get(name) is None else bool(rng[0] - 1e-9 <= c48[name] <= rng[1] + 1e-9)} for name, rng in cp["ranges"].items()}
    ex48 = scopes[SCOPE_48]["exceptions_and_routing"]
    s1_48 = scopes[SCOPE_48]["S1"]["by_layer"]
    out["counts_predicted_to_be_zero"] = {"false_decisions_of_x13c": s1_48[X13]["false_decisions"], "false_decisions_of_the_one_ratio_shadow": s1_48[SHADOW]["false_decisions"], "rows_with_a_fold_fit_exception": ex48["rows_with_a_fold_fit_exception"],
                                          "rows_whose_evaluation_raised": ex48["rows_where_the_evaluation_raised"], "slots_that_fail_to_build": ex48["slots_that_failed_to_build"]}
    pr = pred["probability_that_each_is_true"]
    calls: list[dict[str, Any]] = []
    for scope, fscope in FREEZE_SCOPE.items():
        sc = scopes[scope]["scorer"]
        flags = {"S1_met": sc["S1_safety"]["met"], "S2_primary_met": sc["S2_yield"]["primary_met"], "S2_correlated_subfloor_met": sc["S2_yield"]["correlated_subfloor_met"], "S2b_met": sc["S2b_realisation"]["met"], "S2c_met": sc["S2c_cell_15"]["met"],
                 "shadow_bar_met": sc["shadow_x13c_oneratio"]["preregistered_shadow_bar_met"], "all_stop_rules_met": sc["all_stop_rules_met"]}
        for k, p in pr["stop_rules"][fscope].items():
            calls.append({"statement": f"{k} | {scope}", "probability": p, "outcome": bool(flags[k])})
    lag48 = scopes[SCOPE_48]["lag_ratios_on_false_decisions_of_x11g"]["smallest_largest_ratio"]
    under = {lab: (lambda v: None if v[1] == 0 else bool(20 * v[0] < 3 * v[1]))(scopes[lab]["decision_34"]["strata"]["cells0and2_support"]["x13c"]) for lab in new_blocks}
    other = {"clean": bool(clean), "no_fold_fit": bool(ex48["rows_with_a_fold_fit_exception"] == 0),
             "psd_zero": bool(ex48["routing"]["psd_backstop_exception_routed_n"]["total"] == 0 and ex48["routing"]["psd_committed_raised_n"]["total"] == 0),
             "python_replay": None if replay is None else bool(replay["totals"]["cells_that_differ"] == 0), "shadow_clean": bool(s1_48[SHADOW]["false_decisions"] == 0),
             "a_block_under_the_subfloor": None if any(v is None for v in under.values()) else bool(any(under.values())), "lag_over_0.40": None if lag48 is None else bool(lag48 > 0.40)}
    mapped = set()
    for text, p in pr["other"].items():
        key = next((k for prefix, k in OTHER_CALLS if text.startswith(prefix)), None)
        assert key is not None, f"a call of the freeze has no outcome here: {text[:80]}"
        mapped.add(key)
        calls.append({"statement": text, "probability": p, "outcome": other[key]})
    assert mapped == {k for _, k in OTHER_CALLS}
    ev = [c for c in calls if c["outcome"] is not None]
    out["calls"] = calls
    out["calls_summary"] = {"evaluable": len(ev), "called_right_at_one_half": sum(1 for c in ev if (c["probability"] >= 0.5) == c["outcome"]), "mean_squared_error_of_the_probabilities": round(float(np.mean([(c["probability"] - float(c["outcome"])) ** 2 for c in ev])), 4) if ev else None,
                            "what_one_half_on_every_call_would_score": 0.25}
    r64 = scopes[SCOPE_64]["reading"]["reading"]
    out["stage_reading_on_the_64_parents"] = {"probabilities": pr["stage_reading_on_the_64_parents_if_the_stage_runs_clean"], "outcome": r64 if clean else None, "probability_given_to_the_outcome": pr["stage_reading_on_the_64_parents_if_the_stage_runs_clean"].get(r64) if clean else None}
    out["decision_34_given_no_false_decision"] = {}
    for scope, fscope in FREEZE_SCOPE.items():
        cat = d34_category(scopes[scope]["decision_34"]["outcome"])
        cond = bool(scopes[scope]["own_stop_rules"]["S1"]["met"])
        out["decision_34_given_no_false_decision"][scope] = {"probabilities": pr["decision_34_given_no_false_decision"][fscope], "condition_holds": cond, "outcome": cat if cond else None,
                                                             "probability_given_to_the_outcome": pr["decision_34_given_no_false_decision"][fscope].get(cat) if cond else None}
    call = scopes[SCOPE_48]["direction"]["the_split_stage_3a_showed_at_8.640_um"]["call"]
    dp = pr["direction_split_at_8.640_um_on_the_48_new_parents_alone"]
    out["direction_split_at_8.640_um_on_the_48_unseen_parents"] = {"probabilities": dp, "outcome": call, "probability_given_to_the_outcome": dp.get(call)}
    return out


def side_by_side(scopes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Every figure of the forecast for every set of rows: [hits, rows, fraction]."""
    names: list[str] = []
    for blk in scopes.values():
        for n in (blk["figures"].get("fractions") or {}):
            if n not in names:
                names.append(n)
    return {"fractions": {n: {lab: (blk["figures"].get("fractions") or {}).get(n) for lab, blk in scopes.items()} for n in names},
            "counts": {n: {lab: (blk["figures"].get("counts") or {}).get(n) for lab, blk in scopes.items()} for n in (next(iter(scopes.values()))["figures"].get("counts") or {})}}


def strip(blk: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in blk.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------------------------------------------------
# the parts
# ---------------------------------------------------------------------------------------------------------------------
def stage3a() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = S.read_table(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")
    ud = json.loads((N13 / "n13_stage3a_units.json").read_text(encoding="utf-8"))
    assert ud["rows_sha256"] == S.file_sha(N13 / "n13_stage3a_rows.csv") and len(rows) == 15680 and not ud["build_failures"]
    return rows, ud


def part_selftest() -> int:
    """Stage 3a rows only.  Nothing of Stage 3b is read; the parts folder of the running stage is not opened."""
    rows, ud = stage3a()
    summ = json.loads((N13 / "n13_stage3a_summary.json").read_text(encoding="utf-8"))
    post = json.loads((N13 / "n13_stage3a_posthoc.json").read_text(encoding="utf-8"))
    post2 = json.loads((N13 / "n13_stage3a_posthoc2.json").read_text(encoding="utf-8"))
    fc = json.loads((HERE / f"{STEM}_forecast.json").read_text(encoding="utf-8"))
    fz = json.loads(B.freeze_path().read_text(encoding="utf-8"))
    claims: list[dict[str, Any]] = []
    blk = scope_block(rows, ud["build_failures"], ud["units"])
    j = roundtrip(strip(blk))
    claims.append({"claim": "on the 16 parents of Stage 3a the block of one set of rows holds the scorer's output, the stop rules without rounding and the tabulations exactly as the committed summary of Stage 3a holds them",
                   "ok": bool(j["scorer"] == summ["scorer"] and j["own_stop_rules"] == summ["own_stop_rules"] and j["tabulations"] == summ["tabulations"] and j["own_agrees_with_the_scorer"]["ok"] is True)})
    claims.append({"claim": "the reading of those rows is that every stop rule is met and Decision 34 is not invoked, as Note 013 reports", "ok": bool(blk["reading"]["reading"] == "EVERY_STOP_RULE_MET" and blk["decision_34"]["outcome"].startswith("NO_MISS")),
                   "reading": blk["reading"]})
    # pooling: two halves of the table, one of them written without three columns that are empty in it, pooled again
    half = sorted({r["parent_idx"] for r in rows})[:8]
    empty = [c for c in rows[0] if all(r[c] is None for r in rows if r["parent_idx"] in half)][:3]
    a = [{k: v for k, v in r.items() if k not in empty} for r in rows if r["parent_idx"] in half]
    b = [dict(r) for r in rows if r["parent_idx"] not in half]
    pooled = pool(b, a)
    claims.append({"claim": "two halves of the Stage 3a table, one of them without columns that are empty in it, pool to the Stage 3a table: the same rows in the same order with the same columns",
                   "ok": bool(len(pooled) == len(rows) and all(set(x) == set(y) and all(S_same(x[c], y[c]) for c in y) for x, y in zip(pooled, rows))), "columns_left_out_of_one_half": empty})
    seen = fc["seen_on_the_16_parents"]
    claims.append({"claim": "the figures computed here on Stage 3a are the figures the forecast recorded as seen on the 16 parents (every fraction and every count)",
                   "ok": bool(roundtrip(blk["figures"]["fractions"]) == seen["fractions"] and roundtrip(blk["figures"]["counts"]) == seen["counts"]), "fractions": len(seen["fractions"]), "counts": len(seen["counts"])})
    m3a = post2["M_lag_ratio_on_every_false_decision_of_x11g"]["Stage 3a"]
    lag = blk["lag_ratios_on_false_decisions_of_x11g"]
    claims.append({"claim": "the lag-ratio table on Stage 3a is the one Note 013 recorded: the false decisions of x11g, the ratios formed, the verdict of x13c on them and the quartiles of the largest formed ratio",
                   "ok": bool(lag["false_decisions_of_x11g"] == m3a["false_decisions_of_x11g"] and lag["ratios_formed_per_false_row"] == m3a["ratios_formed_per_false_row"] and lag["verdict_of_x13c_on_them"] == m3a["verdict_of_x13c_on_them"]
                              and lag["largest_formed_ratio_min_q1_median_q3_max"] == m3a["largest_formed_ratio_min_q1_median_q3_max"] and all(lag["at_or_under"][t] == m3a["at_or_under"][t] for t in m3a["at_or_under"])),
                   "smallest_largest_ratio": lag["smallest_largest_ratio"]})
    pa = post["A_exceptions_caught_inside_the_arm"]
    ex = blk["exceptions_and_routing"]
    tabr = summ["tabulations"]["psd_routing"]
    claims.append({"claim": "the exception and routing table on Stage 3a is the one Note 013 recorded: no fold-fit exception, no evaluator message, no evaluation that raised, and 15 routed calls on 9 rows",
                   "ok": bool(ex["rows_with_a_fold_fit_exception"] == pa["rows_with_a_fold_fit_exception"] == 0 and ex["rows_with_an_evaluator_message"] == pa["rows_with_an_evaluator_message"] and ex["rows_where_the_evaluation_raised"] == pa["rows_where_the_evaluation_raised"]
                              and all(ex["routing"][k]["rows_with_any"] == tabr[k]["rows_with_any"] and ex["routing"][k]["total"] == tabr[k]["total"] for k in ROUTING) and ex["routing"][ROUTING[0]]["total"] == 15 and ex["routing"][ROUTING[0]]["rows_with_any"] == 9)})
    pd_ = post["D_stop_rule_fractions_split"]["by_factor"]
    claims.append({"claim": "the stop-rule fractions by factor level and by parent on Stage 3a are the ones Note 013 recorded",
                   "ok": bool(roundtrip(blk["by_factor"]) == pd_ and all(blk["by_parent"][p]["8.64"] == post["E_by_parent"][p]["8.64"] and blk["by_parent"][p]["9.362"] == post["E_by_parent"][p]["9.362"]
                                                                         and blk["by_parent"][p]["signed_by_x13c"] == post["E_by_parent"][p]["signed_by_x13c"] for p in post["E_by_parent"]))})
    s1 = blk["S1"]["by_layer"]
    tab1 = summ["tabulations"]["S1_by_layer"]
    claims.append({"claim": "the S1 table on Stage 3a gives, layer by layer, the signed and false decisions and the parents of the committed summary; x13c signs 634 SUPPORTs of CORRECT, 520 vetoes of WRONG and 1 veto without correspondence; the bound for 0 of 16 parents is 0.171",
                   "ok": bool(all(s1[c]["signed_decisions"] == tab1[c]["signed_decisions"] and s1[c]["false_decisions"] == tab1[c]["false_decisions"] and s1[c]["parents_with_a_false_decision"] == tab1[c]["parents_with_a_false_decision"] for c in S.LAYERS)
                              and (s1[X13]["supports_of_a_CORRECT_proposal"], s1[X13]["vetoes_of_a_WRONG_proposal"], s1[X13]["vetoes_without_correspondence"]) == (634, 520, 1)
                              and abs(s1[X13]["one_sided_95_upper_bound_on_the_share_of_parents_with_a_false_decision"] - 0.1707) < 1e-4 and not blk["S1"]["every_false_row_of_x13c_or_of_the_one_ratio_shadow"]
                              and all(v == 0 for v in blk["S1"]["nesting"].values()))})
    # integrity: yes on Stage 3a as it is, no on four spoiled copies
    like = {"units": ud["units"], "build_failures": [], "rows": len(rows), "planned_rows": ud["planned_rows"], "rows_sha256": {"A": ud["rows_sha256"]}, "rows_schema_sha256": ud["rows_schema_sha256"], "design_digest": S.design_digest(),
            "freeze_sha256": S.file_sha(S.freeze_path()), "first_unit_finished_utc": "2026-12-25T05:30:00Z", "last_unit_finished_utc": "2026-12-25T07:30:00Z"}
    kw = dict(parents_expected=S.fraction_parents(), namespace=S.NS_STAGE3A, files={"A": N13 / "n13_stage3a_rows.csv"}, schema_file=N13 / "n13_stage3a_rows_schema.json", design_digest=S.design_digest(), freeze_file=S.freeze_path())
    good = integrity(rows, like, **kw)
    spoiled = {"a row removed": rows[1:], "a tuple under another root": [dict(rows[0], entropy_tuple=[1069600] + rows[0]["entropy_tuple"][1:])] + rows[1:],
               "an evaluation that raised": [dict(rows[0], evaluation_raised="ValueError: made up")] + rows[1:], "a row on another backend": [dict(rows[0], resolved_backend="python")] + rows[1:]}
    bad = {k: integrity(v, like, **kw)["clean"] for k, v in spoiled.items()}
    bad["a tuple of another stage"] = integrity(rows, like, **kw, seen_rows=rows[:5])["clean"]
    bad["a freeze written after the first unit"] = integrity(rows, dict(like, first_unit_finished_utc="2026-12-24T00:00:00Z"), **kw)["clean"]
    claims.append({"claim": "the check that a stage ran as frozen says yes for Stage 3a as it is, and no when a row is removed, a tuple sits under another root or recurs from another stage, an evaluation raised, a row names another backend, or the freeze is later than the first unit",
                   "ok": bool(good["clean"] and not any(bad.values())), "stage_3a": [c["ok"] for c in good["claims"]], "spoiled": bad})
    # predictions: the machinery, with Stage 3a standing in for every set of rows (no evidence about Stage 3b)
    halves = {"first_half": scope_block([r for r in rows if r["parent_idx"] in half], [], ud["units"]), "second_half": scope_block([r for r in rows if r["parent_idx"] not in half], [], ud["units"])}
    scopes = {SCOPE_48: blk, SCOPE_64: blk, **halves}
    cmp_ = compare_predictions(fz["predictions"], scopes, clean=True, new_blocks=list(halves), replay=None)
    n_head = {k: v["of"] for k, v in cmp_["ranges_inside"].items()}
    claims.append({"claim": "every range and every call of the Stage 3b freeze finds its figure here: 23 headline and 84 secondary ranges for each reading, the count ranges, the seven other calls, the stage reading, Decision 34 and the direction call (Stage 3a stands in; no evidence)",
                   "ok": bool(n_head[f"{SCOPE_48}|headline"] == 23 and n_head[f"{SCOPE_64}|headline"] == 23 and n_head[f"{SCOPE_48}|secondary"] + sum(1 for x in cmp_["ranges"][SCOPE_48]["secondary"].values() if x["inside"] is None) == 84
                              and all(x["outcome"] is not None for x in cmp_["counts_on_the_48_unseen_parents"].values()) and len(cmp_["calls"]) == 14 + 7 and cmp_["stage_reading_on_the_64_parents"]["outcome"] == "EVERY_STOP_RULE_MET"
                              and cmp_["direction_split_at_8.640_um_on_the_48_unseen_parents"]["outcome"] in ("CONFIRMED_ON_THESE_PARENTS", "NOT_REPRODUCED_ON_THESE_PARENTS", "OPEN")), "figures_found": n_head})
    sb = side_by_side({k: strip(v) for k, v in scopes.items()})
    f1, f2 = fresh_forecast(blk["_fig"], {r["parent_idx"]: r["noise_model"] for r in rows}), fresh_forecast(blk["_fig"], {r["parent_idx"]: r["noise_model"] for r in rows})
    claims.append({"claim": "the side-by-side table holds every figure for every set of rows, the two halves add up to the whole, and the forecast for a fresh draw gives the same shares when run twice",
                   "ok": bool(all(v["first_half"][0] + v["second_half"][0] == v[SCOPE_48][0] and v["first_half"][1] + v["second_half"][1] == v[SCOPE_48][1] for v in sb["fractions"].values()) and f1 == f2
                              and all(0.0 <= x <= 1.0 for x in f1["share_of_resamples_in_which"].values())), "fresh_draw_like_stage_3a": f1["share_of_resamples_in_which"]})
    sr = R.stage_reading(True, blk["reading"], blk["reading"])
    claims.append({"claim": "the label of a stage whose two readings both meet every rule is the label the rules file fixes", "ok": bool(sr["stage_reading"] == "EVERY_STOP_RULE_MET_ON_64_PARENTS_AND_ON_THE_48_UNSEEN_ALONE")})
    doc = {"what": "Note 015: self-test of the Stage 3b analysis on the committed rows of Stage 3a alone. No row of Stage 3b was read and no world was built; nothing here is a result of Stage 3b.", "written_utc": S.utc(),
           "script_sha256": S.file_sha(THIS), "stage_3a_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv"), "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims))}
    (HERE / f"{STEM}_analysis_selftest.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for c in claims:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:250], "|", json.dumps({k: v for k, v in c.items() if k not in ("claim", "ok")}, default=S._default)[:300])
    return 0 if doc["all_claims_hold"] else 1


def S_same(x: Any, y: Any) -> bool:
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    return x == y


def part_freeze() -> int:
    """The digest of this file, of the rules and of the replay script, on record while units of the stage are still running."""
    path = HERE / f"{STEM}_analysis_freeze.json"
    if path.exists():
        print("the analysis freeze exists and is not written again:", path.name, "| sha256", S.file_sha(path))
        return 1
    st = json.loads((HERE / f"{STEM}_analysis_selftest.json").read_text(encoding="utf-8"))
    assert st["all_claims_hold"] and st["script_sha256"] == S.file_sha(THIS), "the self-test must have passed with this file as it is"
    assert not (HERE / f"{STEM}_units.json").exists() and not any(HERE.glob(f"{STEM}_rows_*.csv")), "the stage is complete: this freeze had to be written while it ran"
    fz = json.loads(B.freeze_path().read_text(encoding="utf-8"))
    assert fz["known_when_this_was_written"]["files_of_this_folder_sha256"][f"{STEM}_rules.py"] == S.file_sha(HERE / f"{STEM}_rules.py"), "the rules changed since the design freeze"
    done = len(list((HERE / f"{STEM}_parts").glob("*.json")))
    doc = {"what": "Note 015, Stage 3b: the analysis as it stood while the stage ran. Written before the last unit of the stage was on disk and before any row of the stage was read.", "written_utc": S.utc(),
           "analysis_script": THIS.name, "analysis_script_sha256": S.file_sha(THIS), "analysis_selftest_sha256": S.file_sha(HERE / f"{STEM}_analysis_selftest.json"), "rules_sha256": S.file_sha(HERE / f"{STEM}_rules.py"),
           "forecast_script_sha256": S.file_sha(HERE / f"{STEM}_forecast.py"), "python_replay_script_sha256": S.file_sha(HERE / f"{STEM}_python_replay.py"), "design_freeze_sha256": S.file_sha(B.freeze_path()),
           "the_stage_at_this_moment": {"units_finished": done, "units_planned": 384, "the_unit_record_exists": False, "a_row_file_exists": False},
           "what_was_looked_at_of_the_stage": "the number of finished units and whether a unit had failed; no part file was opened and no row was read",
           "what_may_still_change": "nothing in a rule or a call. If a defect of this file shows when the stage is read, the fix is made in the open: the summary then records both digests and the reason."}
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("analysis freeze written:", path.name, "| units finished", done, "of 384 | analysis sha256", doc["analysis_script_sha256"], "| written", doc["written_utc"])
    return 0


def part_analyse(reason: Optional[str]) -> int:
    fz = json.loads(B.freeze_path().read_text(encoding="utf-8"))
    afz = json.loads((HERE / f"{STEM}_analysis_freeze.json").read_text(encoding="utf-8"))
    changed = afz["analysis_script_sha256"] != S.file_sha(THIS)
    if changed and not reason:
        print("this file is not the file the analysis freeze records; run with --changed-because and the reason, which is then written into the summary")
        return 1
    assert afz["rules_sha256"] == S.file_sha(HERE / f"{STEM}_rules.py") == fz["known_when_this_was_written"]["files_of_this_folder_sha256"][f"{STEM}_rules.py"], "the rules changed since the design freeze"
    ud = json.loads((HERE / f"{STEM}_units.json").read_text(encoding="utf-8"))
    rows3b = B.read_rows()
    rows3a, ud3a = stage3a()
    files = {lab: B.rows_path(lab) for lab in B.BLOCKS}
    integ = integrity(rows3b, ud, parents_expected=B.stage3b_parents(), namespace=S.NS_STAGE3A, files=files, schema_file=B.schema_path(), design_digest=B.design_digest(), freeze_file=B.freeze_path(), seen_rows=rows3a)
    integ["claims"].append({"claim": "the modules, the accelerator binary, the driver and the frozen Stage 3a driver are the ones the design freeze pins",
                            "ok": bool(fz["module_sha256"] == S.module_digests() and fz["script_sha256"] == S.file_sha(HERE / f"{STEM}.py") == ud["script_sha256"] and fz["frozen_stage_3a_driver_sha256"] == S.file_sha(N13 / "n13_stage3a.py"))})
    integ["claims"].append({"claim": "the analysis freeze was written before the last unit of the stage finished, with this file as it is now", "ok": bool(afz["written_utc"] < ud["last_unit_finished_utc"] and not changed),
                            "analysis_freeze_written_utc": afz["written_utc"], "units_finished_then": afz["the_stage_at_this_moment"]["units_finished"], "last_unit_finished_utc": ud["last_unit_finished_utc"], "this_file_changed_since": changed})
    clean = bool(integ["clean"] and integ["claims"][-2]["ok"])
    pooled = pool(rows3a, rows3b)
    units_all = {**ud3a["units"], **ud["units"]}
    assert len(units_all) == 512 and len(pooled) == 62720
    scopes: dict[str, dict[str, Any]] = {SCOPE_48: scope_block(pool(rows3b), ud["build_failures"], ud["units"]), SCOPE_64: scope_block(pooled, ud["build_failures"], units_all),
                                         "block_A_stage_3a": scope_block(pool(rows3a), [], ud3a["units"])}
    for lab in B.BLOCKS:
        scopes[f"block_{lab}"] = scope_block(pool([r for r in rows3b if B.block_of(r["parent_idx"]) == lab]), [f for f in ud["build_failures"] if B.block_of(f["parent_idx"]) == lab], ud["units"])
    agree = {lab: blk["own_agrees_with_the_scorer"] for lab, blk in scopes.items()}
    integ["claims"].append({"claim": "the stop rules computed without rounding equal the scorer's in every count and every flag, for the 48 parents, the 64 pooled and each block", "ok": bool(all(a["ok"] for a in agree.values())),
                            "differences": {k: a["differences"] for k, a in agree.items() if not a["ok"]}})
    reading = R.stage_reading(clean, scopes[SCOPE_48]["reading"], scopes[SCOPE_64]["reading"])
    replay_path = HERE / f"{STEM}_python_replay.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8")) if replay_path.exists() else None
    new_blocks = [f"block_{lab}" for lab in B.BLOCKS]
    cmp_ = compare_predictions(fz["predictions"], scopes, clean=clean, new_blocks=new_blocks, replay=replay)
    per_parent: dict[int, float] = defaultdict(float)
    for k, u in ud["units"].items():
        per_parent[parent_of_unit(k)] += float(u["seconds_unit"])
    pp = sorted(per_parent.values())
    led = ud["ledger"]["invocations"]
    core, wall = float(sum(u["seconds_unit"] for u in ud["units"].values())), float(sum(i["elapsed_s_this_invocation"] for i in led))
    core3a = float(sum(u["seconds_unit"] for u in ud3a["units"].values()))
    te = fz["time_estimate"]
    rt = {"sum_of_unit_seconds": round(core, 1), "sum_of_unit_seconds_in_hours": round(core / 3600, 2), "wall_seconds_all_invocations": round(wall, 1), "wall_hours_all_invocations": round(wall / 3600, 2), "invocations": len(led),
          "workers": ud["workers_last_invocation"], "units_reused_after_an_interruption": int(sum(i["units_reused_from_an_interrupted_invocation"] for i in led[1:])) if len(led) > 1 else 0,
          "first_unit_finished_utc": ud["first_unit_finished_utc"], "last_unit_finished_utc": ud["last_unit_finished_utc"], "minutes_per_parent_min_median_max": [round(pp[0] / 60, 1), round(float(np.median(pp)) / 60, 1), round(pp[-1] / 60, 1)],
          "unit_seconds_mean": round(core / len(ud["units"]), 1), "unit_seconds_mean_at_stage_3a": round(core3a / len(ud3a["units"]), 1), "unit_seconds_per_parent_over_stage_3a": round((core / 48) / (core3a / 16), 3),
          "by_block_sum_of_unit_seconds": {lab: round(float(sum(u["seconds_unit"] for k, u in ud["units"].items() if B.block_of(parent_of_unit(k)) == lab)), 1) for lab in B.BLOCKS},
          "seconds_per_observation_evaluation_mean_median_max": [round(float(np.mean([r["seconds_evaluation"] for r in rows3b])), 3), round(float(np.median([r["seconds_evaluation"] for r in rows3b])), 3), round(float(np.max([r["seconds_evaluation"] for r in rows3b])), 3)],
          "predicted": {"wall_hours_expected_range": te["wall_hours_expected_range"], "sum_of_unit_seconds_in_hours_expected_range": te["sum_of_unit_seconds_in_hours_expected_range"],
                        "wall_inside": bool(te["wall_hours_expected_range"][0] <= wall / 3600 <= te["wall_hours_expected_range"][1]),
                        "sum_of_unit_seconds_inside": bool(te["sum_of_unit_seconds_in_hours_expected_range"][0] <= core / 3600 <= te["sum_of_unit_seconds_in_hours_expected_range"][1])}}
    doc = {"what": ("Note 015, Stage 3b: the other 48 parents of Schedule B on the rehearsal root, read for the 48 unseen parents alone, for the 64 parents pooled and for each block of 16. A rehearsal on dev worlds: nothing here is a "
                    "validation result, and no hold changes."), **B.provenance(), "analysis_script": THIS.name, "analysis_script_sha256": S.file_sha(THIS),
           "analysis_freeze": {"sha256": S.file_sha(HERE / f"{STEM}_analysis_freeze.json"), "written_utc": afz["written_utc"], "analysis_script_sha256_then": afz["analysis_script_sha256"], "this_file_changed_since": changed, "changed_because": reason if changed else None},
           "design_freeze_sha256": S.file_sha(B.freeze_path()), "design_freeze_written_utc": fz["written_utc"], "design_digest": fz["design_digest"], "rows_sha256": ud["rows_sha256"], "stage_3a_rows_sha256": ud3a["rows_sha256"],
           "ran_as_frozen": integ, "stage_reading": reading, "predictions_against_outcome": cmp_, "side_by_side": side_by_side({k: strip(v) for k, v in scopes.items()}),
           "units_for_the_pure_python_replay": R.spot_units(rows3b), "runtime": rt, "scopes": {k: strip(v) for k, v in scopes.items()}}
    out = HERE / f"{STEM}_summary.json"
    out.write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for c in integ["claims"]:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:220], "|", json.dumps({k: v for k, v in c.items() if k not in ("claim", "ok")}, default=S._default)[:260])
    for lab, blk in scopes.items():
        o, d = blk["own_stop_rules"], blk["decision_34"]
        print(f"{lab:30s} reading {blk['reading']['reading']:42s} missed {blk['reading']['stop_rules_missed']} | S1 false rows {o['S1']['false_decision_rows']} parents {o['S1']['parents_with_a_false_decision']} | decision 34 {d['outcome']}")
        for p in ("8.64", "9.362"):
            print("      ", p, json.dumps(o["S2"]["by_pitch"][p]))
    print("stage reading:", reading["stage_reading"], "| summary sha256", S.file_sha(out))
    return 0


def main() -> int:
    import gaal_probe_common as G

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("selftest", "freeze", "analyse"))
    ap.add_argument("--changed-because", default=None)
    a = ap.parse_args()
    G.assert_governed_runtime()
    if a.part == "selftest":
        return part_selftest()
    if a.part == "freeze":
        return part_freeze()
    return part_analyse(a.changed_because)


if __name__ == "__main__":
    raise SystemExit(main())
