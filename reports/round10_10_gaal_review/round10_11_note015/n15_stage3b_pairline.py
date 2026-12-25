"""Note 015, an addendum fixed while Stage 3b ran: the station-pair line as a gate, read on the rows of the stage.

The arm computes the decoupled station-pair line beside every observation; it guards nothing.  Note 013 read it on the
rows of Stage 3a after the fact: the 47 false decisions of `x11g` had a zero-separation intercept of at most 0.57 voxel,
and 452 of the 460 correct decisions that the lag test removed (and that had a line) had one voxel or more.  Note 014,
Decision 36, names the rule Round 10.12 is to test: a decision of `x11g` is kept when the intercept is one voxel or more
(`pl_d_norm_vx >= 1.0`).  A finding read after the fact needs rows it was not read on.  The 48 parents of Stage 3b are
such rows, and they cost nothing more: the columns are in the row table already.

This file reads that rule as two layers that exist nowhere in the arm and are computed here from columns of the rows:

    pair_line_gate       the verdict of `x11g` where the line is defined and its intercept is >= 1.0 voxel; else abstain
    x13c_or_pair_line    the verdict of `x13c` where it signs; else the verdict of `pair_line_gate`

It was written, tested on the committed rows of Stage 3a alone, and frozen with its predictions while Stage 3b ran,
before any row of the stage was read (the freeze records how many units had finished).  It is a description.  No bar
of the stage, no stop rule and no hold depends on it, and the stage's label is fixed elsewhere (`n15_stage3b_rules.py`).
It draws no entropy and builds no world.  It is not Round 10.12: Schedule B holds oblique shared structure at one share
only (0.80) and no real shift on top of shared structure, which is what that battery is for.

    python -B -W error::RuntimeWarning n15_stage3b_pairline.py --part selftest    # Stage 3a rows only
    python -B -W error::RuntimeWarning n15_stage3b_pairline.py --part freeze      # while the stage runs
    python -B -W error::RuntimeWarning n15_stage3b_pairline.py --part analyse     # after the stage is complete
"""
from __future__ import annotations

import argparse
import json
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

import n13_stage3a as S  # noqa: E402  (the frozen driver of Stage 3a: tables, truth labels, constants)
import n15_stage3b as B  # noqa: E402
import n15_stage3b_rules as R  # noqa: E402

STEM = "n15_stage3b_pairline"
THIS = HERE / f"{STEM}.py"
LIMIT_VX = 1.0                      # Note 014, Decision 36
OTHER_LIMITS = (0.75, 1.5)          # reported beside it; no prediction is made for them
X11G, X13, REF = "x11g_verdict", "x13c_verdict", "exp1010_psdfb_verdict"
GATE, UNION = "pair_line_gate", "x13c_or_pair_line"
RESAMPLES = 20000
SEED = [20261225, 15, 4]            # picks stand-in parents only; no world is drawn from it
NEW_PER_SEEN = 3
SCOPE_48, SCOPE_64 = "the_48_unseen_parents_alone", "the_64_parents_pooled"


def fr(k: int, n: int) -> list[Any]:
    return [int(k), int(n), None if n == 0 else round(k / n, 4)]


def q5(v: Sequence[float]) -> Optional[list[float]]:
    return None if len(v) == 0 else [round(float(x), 4) for x in np.quantile(np.asarray(v, float), [0.0, 0.25, 0.5, 0.75, 1.0])]


def passes(r: dict, limit: float = LIMIT_VX) -> bool:
    """The line is defined and its zero-separation intercept is at least `limit` voxels."""
    return r.get("pl_d_norm_vx") is not None and float(r["pl_d_norm_vx"]) >= limit


def verdict(r: dict, layer: str, limit: float = LIMIT_VX) -> str:
    if layer == GATE:
        return r[X11G] if (r[X11G] in S.DECIDED and passes(r, limit)) else "ABSTAIN"
    if layer == UNION:
        return r[X13] if r[X13] in S.DECIDED else verdict(r, GATE, limit)
    return r[layer]


def layer_block(rows: Sequence[dict], f: Callable[[dict], str]) -> dict[str, Any]:
    signed = [r for r in rows if f(r) in S.DECIDED]
    false = [r for r in signed if S.is_false(f(r), r["realized_truth_class"])]
    parents = len({r["parent_idx"] for r in rows})
    with_false = sorted({r["parent_idx"] for r in false})
    return {"signed_decisions": len(signed), "supports_of_a_CORRECT_proposal": sum(1 for r in signed if f(r) == "SUPPORT" and r["realized_truth_class"] == "CORRECT"),
            "vetoes_of_a_WRONG_proposal": sum(1 for r in signed if f(r) == "CONTRADICT" and r["realized_truth_class"] == "WRONG"),
            "vetoes_without_correspondence": sum(1 for r in signed if f(r) == "CONTRADICT" and r["realized_truth_class"] == "NO_CORRESPONDENCE"),
            "false_decisions": len(false), "false_supports": sum(1 for r in false if f(r) == "SUPPORT"), "false_vetoes": sum(1 for r in false if f(r) == "CONTRADICT"),
            "false_by_cell": dict(sorted(Counter(f"cell{r['cell']:02d}" for r in false).items())), "false_by_family": dict(sorted(Counter(r["family"] for r in false).items())),
            "parents_with_a_false_decision": with_false, "one_sided_95_upper_bound_on_the_share_of_parents_with_a_false_decision": R.parent_bound(parents, len(with_false))["one_sided_95_upper_bound_on_the_share"] if parents else None}


def strata_block(rows: Sequence[dict], f: Callable[[dict], str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pos = [r for r in rows if r["family"] in S.POSITIVE]
    for p in S.PITCHES:
        for nm, short in ((None, "all"), (S.WHITE, "white"), (S.CORR, "correlated")):
            c02, c3 = R.stratum_rows(rows, p, (0, 2), "CORRECT", nm), R.stratum_rows(rows, p, (3,), "WRONG", nm)
            out[f"{p}|{short}|cells0and2_support"] = fr(sum(1 for r in c02 if f(r) == "SUPPORT"), len(c02))
            out[f"{p}|{short}|cell3_veto"] = fr(sum(1 for r in c3 if f(r) == "CONTRADICT"), len(c3))
        c15 = [r for r in pos if R.at(r, p) and r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
        out[f"{p}|cell15_support"] = fr(sum(1 for r in c15 if f(r) == "SUPPORT"), len(c15))
    c15 = [r for r in pos if r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
    out["pooled|cell15_support"] = fr(sum(1 for r in c15 if f(r) == "SUPPORT"), len(c15))
    for cell, slopes in ((19, (0.5, 1.0)), (16, (2.0, 3.0))):
        cc = [r for r in rows if r["cell"] == cell and r["realized_truth_class"] == "CORRECT"]
        for sl in slopes:
            for td in ("along", "across"):
                g = [r for r in cc if r["slope_um_per_vx"] == sl and r["tilt_direction"] == td]
                out[f"cell{cell}|s{sl:g}|{td}|support"] = fr(sum(1 for r in g if f(r) == "SUPPORT"), len(g))
    return out


def intercept_block(g: Sequence[dict]) -> dict[str, Any]:
    w = [r for r in g if r.get("pl_d_norm_vx") is not None]
    return {"rows": len(g), "rows_with_a_line": len(w), "why_no_line": dict(Counter(str(r.get("pl_why_undefined")) for r in g if r.get("pl_d_norm_vx") is None).most_common(4)),
            "intercept_norm_vx_min_q1_median_q3_max": q5([r["pl_d_norm_vx"] for r in w]), "intercept_at_or_over_vx": {str(t): fr(sum(1 for r in w if r["pl_d_norm_vx"] >= t), len(w)) for t in (0.5, 0.75, 1.0, 1.5)},
            "by_cell_with_a_line_and_under_one_voxel": dict(sorted(Counter(f"cell{r['cell']:02d}" for r in w if r["pl_d_norm_vx"] < LIMIT_VX).items()))}


def ident(r: dict) -> dict[str, Any]:
    return {"parent_idx": r["parent_idx"], "block": B.block_of(r["parent_idx"]), "family": r["family"], "cell": r["cell"], "pitch_um": r["pitch_um"], "direction": r["direction"], "obs_index_in_slot": r["obs_index_in_slot"],
            "subcase_label": r.get("subcase_label"), "noise_model": r["noise_model"], "realized_truth_class": r["realized_truth_class"], "true_median_error_um": r.get("true_median_error_um"), "x11g_verdict": r[X11G], "x13c_verdict": r[X13],
            "x13c_reason": r.get("x13c_reason"), "pl_d_norm_vx": r.get("pl_d_norm_vx"), "pl_g_norm_um_per_vx": r.get("pl_g_norm_um_per_vx"), "pl_trend_share": r.get("pl_trend_share"), "pl_n_pairs_used": r.get("pl_n_pairs_used"),
            "drop1_lagc_ratio": r.get("drop1_lagc_ratio"), "drop2_lagc_ratio": r.get("drop2_lagc_ratio"), "entropy_tuple": r["entropy_tuple"], "obs_digest": r.get("obs_digest")}


FIGURES: dict[str, tuple[Callable[[dict], bool], Callable[[dict], bool]]] = {}  # name -> (the rows it is over, the rows that count)


def _figures() -> dict[str, tuple[Callable[[dict], bool], Callable[[dict], bool]]]:
    if FIGURES:
        return FIGURES
    right = lambda v, r: (v == "SUPPORT" and r["realized_truth_class"] == "CORRECT") or (v == "CONTRADICT" and r["realized_truth_class"] == "WRONG")  # noqa: E731
    core = lambda r, p, cells, want: r["family"] in S.POSITIVE and R.at(r, p) and r["cell"] in cells and r["realized_truth_class"] == want  # noqa: E731
    for p in S.PITCHES:
        for layer in (GATE, UNION):
            FIGURES[f"{layer}|support|{p}"] = (lambda r, p=p: core(r, p, (0, 2), "CORRECT"), lambda r, layer=layer: verdict(r, layer) == "SUPPORT")
            FIGURES[f"{layer}|veto|{p}"] = (lambda r, p=p: core(r, p, (3,), "WRONG"), lambda r, layer=layer: verdict(r, layer) == "CONTRADICT")
            FIGURES[f"{layer}|correlated_support|{p}"] = (lambda r, p=p: core(r, p, (0, 2), "CORRECT") and r["noise_model"] == S.CORR, lambda r, layer=layer: verdict(r, layer) == "SUPPORT")
    for td in ("along", "across"):
        for sl in (0.5, 1.0):
            FIGURES[f"{GATE}|cell19|s{sl:g}|{td}"] = (lambda r, sl=sl, td=td: r["cell"] == 19 and r["realized_truth_class"] == "CORRECT" and r["slope_um_per_vx"] == sl and r["tilt_direction"] == td, lambda r: verdict(r, GATE) == "SUPPORT")
    FIGURES[f"{GATE}|cell15_support|pooled"] = (lambda r: r["family"] in S.POSITIVE and r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT", lambda r: verdict(r, GATE) == "SUPPORT")
    FIGURES["removed_correct_with_a_line|intercept_at_or_over_one_voxel"] = (lambda r: r[X11G] in S.DECIDED and r[X13] not in S.DECIDED and right(r[X11G], r) and r.get("pl_d_norm_vx") is not None, lambda r: passes(r))
    FIGURES["kept_by_x13c|passes_the_gate"] = (lambda r: r[X13] in S.DECIDED, lambda r: passes(r))
    FIGURES["correct_decisions_of_x11g|kept_by_the_gate"] = (lambda r: right(r[X11G], r), lambda r: passes(r))
    FIGURES["signed_by_the_union_over_signed_by_x13c"] = (lambda r: r[X13] in S.DECIDED, lambda r: True)  # the denominator; the numerator is the count `signed|x13c_or_pair_line`
    return FIGURES


COUNTS: dict[str, Callable[[dict], float]] = {
    f"signed|{GATE}": lambda r: verdict(r, GATE) in S.DECIDED, f"signed|{UNION}": lambda r: verdict(r, UNION) in S.DECIDED, "signed|x13c": lambda r: r[X13] in S.DECIDED, "signed|x11g": lambda r: r[X11G] in S.DECIDED,
    f"false|{GATE}": lambda r: S.is_false(verdict(r, GATE), r["realized_truth_class"]), f"false|{UNION}": lambda r: S.is_false(verdict(r, UNION), r["realized_truth_class"]),
    "false|x11g": lambda r: S.is_false(r[X11G], r["realized_truth_class"]), "false|x11g_with_a_line": lambda r: S.is_false(r[X11G], r["realized_truth_class"]) and r.get("pl_d_norm_vx") is not None,
}


NO_RANGE = (f"false|{GATE}", f"false|{UNION}")


def per_parent(rows: Sequence[dict], parents: Sequence[int]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    ix = {p: i for i, p in enumerate(parents)}
    frac = {n: np.zeros((2, len(parents))) for n in _figures()}
    count = {n: np.zeros(len(parents)) for n in COUNTS}
    for r in rows:
        i = ix[r["parent_idx"]]
        for n, (sel, hit) in _figures().items():
            if sel(r):
                frac[n][1, i] += 1
                frac[n][0, i] += float(hit(r))
        for n, val in COUNTS.items():
            count[n][i] += float(val(r))
    return frac, count


def totals(frac: dict[str, np.ndarray], count: dict[str, np.ndarray]) -> dict[str, Any]:
    out = {"fractions": {n: fr(int(v[0].sum()), int(v[1].sum())) for n, v in frac.items() if n != "signed_by_the_union_over_signed_by_x13c"}, "counts": {n: int(v.sum()) for n, v in count.items()}}
    out["ratio_signed_by_the_union_over_signed_by_x13c"] = None if count["signed|x13c"].sum() == 0 else round(float(count[f"signed|{UNION}"].sum() / count["signed|x13c"].sum()), 4)
    return out


def stand_in_ranges(rows3a: Sequence[dict]) -> dict[str, Any]:
    """Ranges for the 48 unseen parents from the 16 seen ones: each noise model's 8 seen parents stand in for 24 new ones, with Dirichlet weights.

    The 2.5 to 97.5 % span is used as a nine-in-ten range, as in the design freeze, because resampling 8 parents understates the spread of a new sample.
    """
    parents = sorted({r["parent_idx"] for r in rows3a})
    frac, count = per_parent(rows3a, parents)
    noise_of = {r["parent_idx"]: r["noise_model"] for r in rows3a}
    rng = np.random.default_rng(SEED)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(parents):
        groups[noise_of[p]].append(i)
    w = np.zeros((RESAMPLES, len(parents)))
    for g in groups.values():
        g = np.asarray(g)
        w[:, g] = rng.multinomial(NEW_PER_SEEN * len(g), rng.dirichlet(np.ones(len(g)), size=RESAMPLES))
    out: dict[str, Any] = {"fractions": {}, "counts": {}}
    for n, v in frac.items():
        if n == "signed_by_the_union_over_signed_by_x13c":
            continue
        k, m = w @ v[0], w @ v[1]
        ok = m > 0
        out["fractions"][n] = None if not ok.any() else [round(float(x), 2) for x in np.percentile(k[ok] / m[ok], [2.5, 97.5])]
    for n, v in count.items():
        if n in NO_RANGE:
            continue  # no false decision of either layer has been seen, so no resample holds one; the calls carry these two
        out["counts"][n] = [float(np.floor(x)) if j == 0 else float(np.ceil(x)) for j, x in enumerate(np.percentile(w @ v, [2.5, 97.5]))]
    ratio = (w @ count[f"signed|{UNION}"]) / (w @ count["signed|x13c"])
    out["ratio_signed_by_the_union_over_signed_by_x13c"] = [round(float(x), 2) for x in np.percentile(ratio, [2.5, 97.5])]
    return out


def scope_block(rows: Sequence[dict]) -> dict[str, Any]:
    parents = sorted({r["parent_idx"] for r in rows})
    right = lambda v, r: (v == "SUPPORT" and r["realized_truth_class"] == "CORRECT") or (v == "CONTRADICT" and r["realized_truth_class"] == "WRONG")  # noqa: E731
    removed = [r for r in rows if r[X11G] in S.DECIDED and r[X13] not in S.DECIDED]
    layers = {name: (lambda r, name=name: verdict(r, name)) for name in (X11G, X13, GATE, UNION)}
    frac, count = per_parent(rows, parents)
    false_new = [r for r in rows if S.is_false(verdict(r, GATE), r["realized_truth_class"]) or S.is_false(verdict(r, UNION), r["realized_truth_class"])]
    blk: dict[str, Any] = {
        "parents": parents, "rows": len(rows), "rows_with_a_line": sum(1 for r in rows if r.get("pl_d_norm_vx") is not None), "limit_vx": LIMIT_VX,
        "layers": {name: layer_block(rows, f) for name, f in layers.items()},
        "strata": {name: strata_block(rows, f) for name, f in layers.items()},
        "figures": totals(frac, count),
        "nesting": {"decisions_of_the_gate_that_x11g_does_not_make": sum(1 for r in rows if verdict(r, GATE) in S.DECIDED and verdict(r, GATE) != r[X11G]),
                    "decisions_of_x13c_that_the_union_does_not_make": sum(1 for r in rows if r[X13] in S.DECIDED and verdict(r, UNION) != r[X13]),
                    "decisions_of_the_union_that_x11g_does_not_make": sum(1 for r in rows if verdict(r, UNION) in S.DECIDED and verdict(r, UNION) != r[X11G])},
        "intercept": {"decisions_of_x11g_the_lag_test_removed": len(removed), "removed_by_reason": dict(Counter(str(r.get("x13c_reason")) for r in removed)),
                      "false_decisions_of_x11g": intercept_block([r for r in rows if S.is_false(r[X11G], r["realized_truth_class"])]),
                      "false_decisions_of_x11g_by_family": {fam: intercept_block([r for r in rows if r["family"] == fam and S.is_false(r[X11G], r["realized_truth_class"])]) for fam in S.FAMILIES},
                      "correct_decisions_of_x11g_the_lag_test_removed": intercept_block([r for r in removed if right(r[X11G], r)]),
                      "decisions_x13c_keeps": intercept_block([r for r in rows if r[X13] in S.DECIDED]),
                      "false_decisions_of_the_reference": intercept_block([r for r in rows if S.is_false(r[REF], r["realized_truth_class"])]),
                      "false_decisions_of_the_reference_that_pass_the_gate_by_cell_and_what_x11g_does": dict(sorted(Counter(f"cell{r['cell']:02d}|x11g {r[X11G]}" for r in rows if S.is_false(r[REF], r["realized_truth_class"]) and passes(r)).items())),
                      "largest_intercept_on_a_false_decision_of_x11g_vx": max((r["pl_d_norm_vx"] for r in rows if S.is_false(r[X11G], r["realized_truth_class"]) and r.get("pl_d_norm_vx") is not None), default=None)},
        "every_false_row_of_the_gate_or_of_the_union": [ident(r) for r in false_new][:200], "false_rows_of_the_gate_or_of_the_union": len(false_new),
        "other_limits": {str(t): {name: {"signed_decisions": sum(1 for r in rows if verdict(r, name, t) in S.DECIDED), "false_decisions": sum(1 for r in rows if S.is_false(verdict(r, name, t), r["realized_truth_class"])),
                                         "parents_with_a_false_decision": len({r["parent_idx"] for r in rows if S.is_false(verdict(r, name, t), r["realized_truth_class"])})} for name in (GATE, UNION)} for t in OTHER_LIMITS},
    }
    return blk


def stage3a() -> list[dict[str, Any]]:
    return S.read_table(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")


CALLS = (
    ("gate_no_false", f"`{GATE}` makes no false decision", 0.65),
    ("union_no_false", f"`{UNION}` makes no false decision", 0.55),
    ("no_false_x11g_at_0.75", "no false decision of `x11g` that has a line has an intercept of 0.75 voxel or more", 0.58),
    ("removed_correct_pass", "of the correct decisions of `x11g` that the lag test removed and that have a line, 0.96 or more have an intercept of one voxel or more", 0.90),
    ("cell19_recovered", f"at cell 19, 1.0 um a voxel along the shift, `{GATE}` supports 0.30 or more of the true proposals", 0.95),
    ("union_signs_more", f"`{UNION}` signs at least 1.25 times as many decisions as `x13c`", 0.96),
    ("ceiling_not_lifted", f"under correlated noise at 9.362 um the cells 0+2 SUPPORT fraction of `{UNION}` is under 0.20", 0.60),
    ("gate_keeps_x13c", "0.97 or more of the decisions `x13c` keeps pass the gate", 0.93),
)


def call_outcomes(blk: dict[str, Any]) -> dict[str, Optional[bool]]:
    f, c, ic = blk["figures"]["fractions"], blk["figures"]["counts"], blk["intercept"]
    ge = lambda v, num, den: None if v[1] == 0 else bool(den * v[0] >= num * v[1])  # noqa: E731   k/n >= num/den, on counts
    rem, cor = f["removed_correct_with_a_line|intercept_at_or_over_one_voxel"], f[f"{UNION}|correlated_support|9.362"]
    return {"gate_no_false": bool(c[f"false|{GATE}"] == 0), "union_no_false": bool(c[f"false|{UNION}"] == 0), "no_false_x11g_at_0.75": bool(ic["false_decisions_of_x11g"]["intercept_at_or_over_vx"]["0.75"][0] == 0),
            "removed_correct_pass": ge(rem, 24, 25), "cell19_recovered": ge(f[f"{GATE}|cell19|s1|along"], 3, 10), "union_signs_more": None if c["signed|x13c"] == 0 else bool(4 * c[f"signed|{UNION}"] >= 5 * c["signed|x13c"]),
            "ceiling_not_lifted": None if cor[1] == 0 else bool(5 * cor[0] < cor[1]), "gate_keeps_x13c": ge(f["kept_by_x13c|passes_the_gate"], 97, 100)}


def part_selftest() -> int:
    rows = stage3a()
    blk = scope_block(rows)
    H = json.loads((N13 / "n13_stage3a_posthoc2.json").read_text(encoding="utf-8"))["H_pair_line_where_the_lag_test_removed_a_decision"]
    sm3a = json.loads((N13 / "n13_stage3a_summary.json").read_text(encoding="utf-8"))
    ic = blk["intercept"]
    same = lambda a, b: all(a[k] == b[k] for k in ("rows", "rows_with_a_line", "why_no_line", "intercept_norm_vx_min_q1_median_q3_max", "intercept_at_or_over_vx"))  # noqa: E731
    own = sm3a["own_stop_rules"]["S2"]["by_pitch"]
    claims = [
        {"claim": "on the rows of Stage 3a the intercept tables equal table H of Note 013 (false decisions of x11g, correct decisions the lag test removed, decisions x13c keeps, false decisions of the reference)",
         "ok": bool(ic["decisions_of_x11g_the_lag_test_removed"] == H["decisions_of_x11g_the_lag_test_removed"] and ic["removed_by_reason"] == H["by_reason"] and same(ic["false_decisions_of_x11g"], H["false_ones"])
                    and same(ic["correct_decisions_of_x11g_the_lag_test_removed"], H["correct_ones"]) and same(ic["decisions_x13c_keeps"], H["decisions_x13c_keeps"]) and same(ic["false_decisions_of_the_reference"], H["all_false_decisions_of_the_reference_arm"]))},
        {"claim": "the layer table gives x11g and x13c the counts of the committed Stage 3a summary (signed and false decisions), and the strata of x13c equal the stop rule's counts",
         "ok": bool(all(blk["layers"][c]["signed_decisions"] == sm3a["tabulations"]["S1_by_layer"][c]["signed_decisions"] and blk["layers"][c]["false_decisions"] == sm3a["tabulations"]["S1_by_layer"][c]["false_decisions"] for c in (X11G, X13))
                    and all(blk["strata"][X13][f"{p}|all|cells0and2_support"][:2] == own[str(p)]["cells0and2_support"][:2] and blk["strata"][X13][f"{p}|all|cell3_veto"][:2] == own[str(p)]["cell3_veto"][:2]
                            and blk["strata"][X13][f"{p}|correlated|cells0and2_support"][:2] == own[str(p)]["correlated_cells0and2_support"][:2] for p in S.PITCHES))},
        {"claim": "the gate only removes decisions of x11g, the union only adds decisions of x11g to those of x13c, and with no row passing the gate the union is x13c and the gate signs nothing",
         "ok": bool(all(v == 0 for v in blk["nesting"].values()) and all(verdict(r, UNION, float("inf")) == (r[X13] if r[X13] in S.DECIDED else "ABSTAIN") and verdict(r, GATE, float("inf")) == "ABSTAIN" for r in rows))},
        {"claim": "the per-parent counts add up to the tables (every figure and count of the predictions)",
         "ok": bool(blk["figures"]["counts"][f"signed|{GATE}"] == blk["layers"][GATE]["signed_decisions"] and blk["figures"]["counts"][f"false|{UNION}"] == blk["layers"][UNION]["false_decisions"]
                    and blk["figures"]["fractions"][f"{GATE}|support|8.64"][:2] == blk["strata"][GATE]["8.64|all|cells0and2_support"][:2] and blk["figures"]["fractions"][f"{UNION}|correlated_support|9.362"][:2] == blk["strata"][UNION]["9.362|correlated|cells0and2_support"][:2]
                    and blk["figures"]["fractions"][f"{GATE}|cell19|s1|along"][:2] == blk["strata"][GATE]["cell19|s1|along|support"][:2] and blk["figures"]["fractions"]["kept_by_x13c|passes_the_gate"][:2] == [1146, 1155]
                    and blk["figures"]["fractions"]["removed_correct_with_a_line|intercept_at_or_over_one_voxel"][:2] == [452, 460])},
        {"claim": "the stand-in ranges are repeatable (same seed, same ranges) and each holds the value seen on Stage 3a",
         "ok": bool(stand_in_ranges(rows) == stand_in_ranges(rows) and all(v is None or v[0] <= blk["figures"]["fractions"][n][2] <= v[1] for n, v in stand_in_ranges(rows)["fractions"].items()))},
        {"claim": "every call has an outcome on the rows of Stage 3a", "ok": bool(all(v is not None for v in call_outcomes(blk).values()) and set(call_outcomes(blk)) == {c[0] for c in CALLS})},
    ]
    # the reading end to end, on made-up rows: the rows of Stage 3a three times over, under the parent numbers of the three blocks (not rows of Stage 3b; nothing is learned from them)
    seen = sorted({r["parent_idx"] for r in rows})
    made_up = [{**r, "parent_idx": dict(zip(seen, B.block_parents(lab)))[r["parent_idx"]]} for lab in B.BLOCKS for r in rows]
    res = analyse(predictions_block(stand_in_ranges(rows)), made_up, rows)
    pa, f16 = res["predictions_against_outcome"], blk["figures"]
    claims.append({"claim": "the reading runs end to end on made-up rows (the rows of Stage 3a under the parent numbers of the three blocks): six sets of rows, every count three and four times the seen one, every range and call with an outcome, every range inside",
                   "ok": bool(list(res["scopes"]) == [SCOPE_48, SCOPE_64, "block_A_stage_3a", "block_B1", "block_B2", "block_B3"] and len(res["scopes"][SCOPE_48]["parents"]) == 48 and len(res["scopes"][SCOPE_64]["parents"]) == 64
                              and all(res["scopes"][SCOPE_48]["figures"]["counts"][n] == 3 * v and res["scopes"][SCOPE_64]["figures"]["counts"][n] == 4 * v and res["scopes"]["block_B2"]["figures"]["counts"][n] == v for n, v in f16["counts"].items())
                              and all(r["inside"] is True for r in list(pa["ranges"].values()) + list(pa["counts"].values()) + [pa["ratio_signed_by_the_union_over_signed_by_x13c"]]) and pa["ranges_inside"]["of"] == len(pa["ranges"]) + len(pa["counts"]) + 1
                              and all(c["outcome"] is True for c in pa["calls"]) and pa["calls_summary"]["evaluable"] == len(CALLS) and res["scopes"]["block_A_stage_3a"]["layers"] == blk["layers"]),
                   "ranges_scored": pa["ranges_inside"]["of"], "calls_scored": pa["calls_summary"]["evaluable"]})
    doc = {"what": "Note 015, the pair-line addendum: self-test on the committed rows of Stage 3a alone. No row of Stage 3b was read and no world was built; nothing here is evidence about the stage.", "written_utc": S.utc(),
           "script_sha256": S.file_sha(THIS), "stage_3a_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv"), "claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims)),
           "seen_on_the_16_parents_of_stage_3a": {"layers": blk["layers"], "figures": blk["figures"], "strata": {k: blk["strata"][k] for k in (GATE, UNION)}, "calls": call_outcomes(blk), "other_limits": blk["other_limits"],
                                                  "largest_intercept_on_a_false_decision_of_x11g_vx": ic["largest_intercept_on_a_false_decision_of_x11g_vx"]},
           "stand_in_ranges_for_the_48_unseen_parents": stand_in_ranges(rows)}
    (HERE / f"{STEM}_selftest.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for c in claims:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:240])
    print("seen on Stage 3a:", json.dumps({k: (v["signed_decisions"], v["false_decisions"]) for k, v in blk["layers"].items()}), "| calls", call_outcomes(blk))
    return 0 if doc["all_claims_hold"] else 1


def predictions_block(ranges: dict[str, Any]) -> dict[str, Any]:
    return {"ranges": ranges,
            "ranges_are": "the 2.5 to 97.5 % span of 20,000 stand-in draws (each noise model's 8 seen parents stand in for 24 new ones, Dirichlet weights), used as nine-in-ten ranges",
            "probability_that_each_is_true": [{"key": k, "statement": s, "probability": p} for k, s, p in CALLS],
            "how_sure": ("Least sure about the first three. On Stage 3a every false decision of x11g sat in cell 14, where the displacement comes from shared structure and vanishes at zero separation, so a small intercept is what the "
                         "mechanism gives (41 lines, the largest intercept 0.57 voxel). Three things could put a false decision through the gate on 48 more parents, and I put them at about one in twelve, one in seven and one in ten: "
                         "a cell 14 line that is badly estimated; a ribbed unit whose alias lag falls inside the search window (on Stage 3a the six false ribbed decisions had no line, because the lag sat one rib period out on the "
                         "edge of the window; an interior alias would give a line with an intercept of a rib period); and a false decision of x11g outside cell 14, which carries no reason for a small intercept. Together that is "
                         "about two chances in three of a clean sheet for the gate, where the 16 seen parents alone would suggest much more. The union can also fail through x13c alone, to which the design freeze gives one chance "
                         "in four on these parents; the two failures share causes, so the union gets 0.55 and not the product.")}


def analyse(pred: dict[str, Any], rows3b: Sequence[dict], rows3a: Sequence[dict]) -> dict[str, Any]:
    """The reading: every set of rows, and the predictions for the 48 unseen parents beside their outcomes."""
    scopes = {SCOPE_48: scope_block(rows3b), SCOPE_64: scope_block(list(rows3a) + list(rows3b)), "block_A_stage_3a": scope_block(rows3a)}
    for lab in B.BLOCKS:
        scopes[f"block_{lab}"] = scope_block([r for r in rows3b if B.block_of(r["parent_idx"]) == lab])
    b48 = scopes[SCOPE_48]
    ranges: dict[str, Any] = {}
    for n, rg in pred["ranges"]["fractions"].items():
        v = b48["figures"]["fractions"][n]
        ranges[n] = {"predicted_range": rg, "outcome": v, "inside": None if (rg is None or v[1] == 0) else bool(rg[0] - 5e-5 <= v[0] / v[1] <= rg[1] + 5e-5)}
    counts: dict[str, Any] = {}
    for n, rg in pred["ranges"]["counts"].items():
        v = b48["figures"]["counts"][n]
        counts[n] = {"predicted_range": rg, "outcome": v, "inside": bool(rg[0] <= v <= rg[1])}
    rg, v = pred["ranges"]["ratio_signed_by_the_union_over_signed_by_x13c"], b48["figures"]["ratio_signed_by_the_union_over_signed_by_x13c"]
    ratio = {"predicted_range": rg, "outcome": v, "inside": None if v is None else bool(rg[0] - 5e-5 <= v <= rg[1] + 5e-5)}
    oc = call_outcomes(b48)
    calls = [{"key": c["key"], "statement": c["statement"], "probability": c["probability"], "outcome": oc[c["key"]]} for c in pred["probability_that_each_is_true"]]
    ev = [c for c in calls if c["outcome"] is not None]
    inside = [r["inside"] for r in list(ranges.values()) + list(counts.values()) + [ratio] if r["inside"] is not None]
    return {"predictions_against_outcome": {"ranges": ranges, "counts": counts, "ratio_signed_by_the_union_over_signed_by_x13c": ratio,
                                            "ranges_inside": {"inside": int(sum(inside)), "of": len(inside), "expected_if_the_ranges_are_nine_in_ten": round(0.9 * len(inside), 1)}, "calls": calls,
                                            "calls_summary": {"evaluable": len(ev), "called_right_at_one_half": int(sum(1 for c in ev if (c["probability"] >= 0.5) == c["outcome"])),
                                                              "mean_squared_error_of_the_probabilities": None if not ev else round(float(np.mean([(c["probability"] - float(c["outcome"])) ** 2 for c in ev])), 4),
                                                              "what_one_half_on_every_call_would_score": 0.25}},
            "scopes": scopes}


def part_freeze() -> int:
    out = HERE / f"{STEM}_freeze.json"
    assert not out.exists(), "the freeze of the pair-line addendum is written once"
    units_path, parts = HERE / f"{B.STEM}_units.json", HERE / f"{B.STEM}_parts"
    assert not units_path.exists() and not any(B.rows_path(lab).exists() for lab in B.BLOCKS), "the stage is complete: this freeze had to be written while it ran"
    st = json.loads((HERE / f"{STEM}_selftest.json").read_text(encoding="utf-8"))
    assert st["all_claims_hold"] and st["script_sha256"] == S.file_sha(THIS), "run the self-test with this file as it is first"
    done = len(list(parts.glob("*.json"))) if parts.exists() else 0
    doc = {"what": "Note 015, the pair-line addendum: the rule, the two computed layers and my predictions for the 48 unseen parents, written while Stage 3b ran and before any row of the stage was read. A description: no bar, no stop rule "
                   "and no hold depends on it. It draws no entropy. It is not Round 10.12.",
           "written_utc": S.utc(), "script": THIS.name, "script_sha256": S.file_sha(THIS), "selftest_sha256": S.file_sha(HERE / f"{STEM}_selftest.json"), "rules_sha256": S.file_sha(HERE / f"{B.STEM}_rules.py"),
           "design_freeze_sha256": S.file_sha(B.freeze_path()), "the_stage_at_this_moment": {"units_finished": done, "units_planned": 384, "the_unit_record_exists": False, "a_row_file_exists": False},
           "what_was_looked_at_of_the_stage": "the number of finished units; no part file was opened and no row was read",
           "authority": "Note 014, Decision 36, names the rule (`pl_d_norm_vx >= 1.0`) and holds the launch of Round 10.12 until after Note 015. This reading launches nothing: it uses columns the stage's rows already hold.",
           "the_rule": {"limit_vx": LIMIT_VX, GATE: "the verdict of x11g where the station-pair line is defined and its zero-separation intercept (`pl_d_norm_vx`) is at least 1.0 voxel; otherwise an abstention",
                        UNION: "the verdict of x13c where it signs; otherwise the verdict of the gate", "other_limits_reported_without_a_prediction": list(OTHER_LIMITS)},
           "what_it_can_and_cannot_show": ["It can show whether the separation read after the fact on 16 parents holds on 48 parents it was not read on, in the cells Schedule B has.",
                                           "It cannot stand in for Round 10.12: Schedule B has oblique shared structure at a share of 0.80 only, no real shift on top of shared structure, and its ribbed family was not built to probe the gate.",
                                           "A false decision of the gate here would be a finding against the rule as it stands. No false decision here would not make the rule safe."],
           "seen_on_the_16_parents_of_stage_3a": st["seen_on_the_16_parents_of_stage_3a"], "predictions_for_the_48_unseen_parents": predictions_block(st["stand_in_ranges_for_the_48_unseen_parents"])}
    out.write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    print("frozen", out.name, "| sha256", S.file_sha(out), "| units finished at this moment:", done)
    return 0


def part_analyse() -> int:
    fz = json.loads((HERE / f"{STEM}_freeze.json").read_text(encoding="utf-8"))
    assert fz["script_sha256"] == S.file_sha(THIS), "this file is not the file its freeze records"
    ud = json.loads((HERE / f"{B.STEM}_units.json").read_text(encoding="utf-8"))
    assert fz["written_utc"] < ud["last_unit_finished_utc"], "the freeze was not written before the stage ended"
    rows3b, rows3a = B.read_rows(), stage3a()
    assert len(rows3b) == 47040 and len(rows3a) == 15680 and all(S.file_sha(B.rows_path(lab)) == ud["rows_sha256"][lab] for lab in B.BLOCKS)
    res = analyse(fz["predictions_for_the_48_unseen_parents"], rows3b, rows3a)
    doc = {"what": "Note 015, the pair-line addendum: the station-pair line as a gate, read on the rows of Stage 3b for the 48 unseen parents alone, the 64 pooled and each block. A description fixed before the rows were read: no bar, "
                   "no stop rule and no hold depends on it. It is not Round 10.12.",
           **B.provenance(), "script": THIS.name, "script_sha256": S.file_sha(THIS), "freeze_sha256": S.file_sha(HERE / f"{STEM}_freeze.json"), "freeze_written_utc": fz["written_utc"], "units_finished_at_the_freeze": fz["the_stage_at_this_moment"]["units_finished"],
           "last_unit_finished_utc": ud["last_unit_finished_utc"], "rows_sha256": ud["rows_sha256"], "stage_3a_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv"), "seeds": {"root": S.ROOT, "namespace": S.NS_STAGE3A, "new_entropy": False}, **res}
    out = HERE / f"{STEM}.json"
    out.write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for lab, blk in res["scopes"].items():
        print(f"{lab:30s}", json.dumps({k: (v["signed_decisions"], v["false_decisions"], len(v["parents_with_a_false_decision"])) for k, v in blk["layers"].items()}), "| largest intercept on a false x11g decision", blk["intercept"]["largest_intercept_on_a_false_decision_of_x11g_vx"])
    for c in res["predictions_against_outcome"]["calls"]:
        print("   call", c["probability"], c["outcome"], c["statement"][:150])
    ri = res["predictions_against_outcome"]["ranges_inside"]
    print("ranges inside:", ri["inside"], "of", ri["of"], "| written", out.name, "| sha256", S.file_sha(out))
    return 0


def main() -> int:
    import gaal_probe_common as G

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("selftest", "freeze", "analyse"))
    a = ap.parse_args()
    G.assert_governed_runtime()
    return {"selftest": part_selftest, "freeze": part_freeze, "analyse": part_analyse}[a.part]()


if __name__ == "__main__":
    raise SystemExit(main())
