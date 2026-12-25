"""Note 015, Stage 3b: the readings that are fixed BEFORE the draw (`0.00 CU`; no world built, no world seed drawn).

The design freeze of Stage 3b records this file's digest.  Everything here takes typed rows and returns counts:

  decision_34        the two-branch rule of Note 014 for a missed correlated-noise sub-floor at 9.362 um, applied as
                     written, with every count it rests on (and the same counts at 8.640 um, which the rule does not cover)
  direction_table    A_to_B against B_to_A by pitch and by cell 0, 2, 3, for x13c and the reference arm, with a
                     slot-level exchange test, and the call on the split Stage 3a showed at 8.640 um
  shadow_recovery    the one-ratio shadow's recovery with the scorer's denominator and with the one Note 014 rules
  parent_bound       the one-sided 95 % bound on the share of parents with a false decision
  spot_units         which three units are run again in pure Python after the stage
  reading_of         which stop rules one set of rows meets and what that set reads
  stage_reading      the one label of the stage: the 64 parents pooled, with the 48 unseen parents alone beside it
  self_test          every function on the committed rows of Stage 3a and on small made-up rows

The stop rules themselves are not here: they are `score_v2_schedule_stop_rules` of the pinned builder and, without
rounding, `own_stop_rules` of the frozen Stage 3a driver.

    python -B -W error::RuntimeWarning n15_stage3b_rules.py        # the self-test; writes n15_stage3b_rules_selftest.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver of Stage 3a: constants, table reader, stop rules without rounding)

REF, X13, SHADOW, X11G = "exp1010_psdfb_verdict", "x13c_verdict", "x13c_oneratio_verdict", "x11g_verdict"
UNAVAILABLE = "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE"
PITCH_OF_DECISION_34 = 9.362
EXCHANGES = 20000
EXCHANGE_SEED = [20261225, 15, 2]  # exchanges directions within a slot; no world is drawn from it
STRATA = (("cells0and2_support", (0, 2), "CORRECT", "SUPPORT"), ("cell3_veto", (3,), "WRONG", "CONTRADICT"))
DIRECTION_FIGURES = STRATA + (("cell0_support", (0,), "CORRECT", "SUPPORT"), ("cell2_support", (2,), "CORRECT", "SUPPORT"))


def fr(k: int, n: int) -> list[Any]:
    return [int(k), int(n), None if n == 0 else round(k / n, 4)]


def right(verdict: Any, truth: str) -> bool:
    return (verdict == "SUPPORT" and truth == "CORRECT") or (verdict == "CONTRADICT" and truth == "WRONG")


def at(r: dict, p: float) -> bool:
    return abs(float(r["pitch_um"]) - float(p)) < 1e-6


def stratum_rows(rows: Sequence[dict], pitch: float, cells: Sequence[int], want: str, noise: Optional[str]) -> list[dict]:
    return [r for r in rows if r["family"] in S.POSITIVE and at(r, pitch) and r["cell"] in cells and r["realized_truth_class"] == want and (noise is None or r["noise_model"] == noise)]


# ---------------------------------------------------------------------------------------------------------------------
# Decision 34
# ---------------------------------------------------------------------------------------------------------------------
def _stratum_counts(rows: Sequence[dict], pitch: float, cells: Sequence[int], want: str, verdict: str) -> dict[str, Any]:
    g = stratum_rows(rows, pitch, cells, want, S.CORR)
    n = len(g)
    kx = sum(1 for r in g if r[X13] == verdict)
    kr = sum(1 for r in g if r[REF] == verdict)
    kb = sum(1 for r in g if r[X13] == verdict and r[REF] == verdict)
    d: dict[str, Any] = {"rows": n, "x13c": fr(kx, n), "reference_exp1010_psdfb": fr(kr, n), "x13c_among_the_reference_correct_decisions": fr(kb, kr), "x13c_correct_decisions_the_reference_does_not_make": kx - kb,
                         "x13c_below_0.15": None if n == 0 else bool(20 * kx < 3 * n), "x13c_at_least_0.10": None if n == 0 else bool(10 * kx >= n), "reference_at_least_0.20": None if n == 0 else bool(5 * kr >= n),
                         "retention_at_least_0.75": None if kr == 0 else bool(4 * kb >= 3 * kr)}
    if n == 0:
        d["status"] = "NOT_EVALUABLE_NO_ROW"
    elif not d["x13c_below_0.15"]:
        d["status"] = "SUBFLOOR_MET"
    elif kr == 0:
        d["status"] = "MISSED_RETENTION_NOT_EVALUABLE"
    elif d["reference_at_least_0.20"] or not d["retention_at_least_0.75"]:
        d["status"] = "MISSED_CONDITION_OF_BRANCH_34A"
    else:
        d["status"] = "MISSED_CONDITION_OF_BRANCH_34B"
    d["revised_clause_of_branch_34B_would_be_met"] = None if n == 0 else bool((not d["x13c_below_0.15"]) or (d["x13c_at_least_0.10"] and d["retention_at_least_0.75"] is True))
    return d


def decision_34(rows: Sequence[dict], own: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Note 014, section 1.6, applied as written.  Comparisons are made on counts, never on a rounded fraction.

    `own` is the stop rules of the same rows (`own_stop_rules` of the frozen Stage 3a driver); it is computed here unless the self-test passes one in.
    """
    own = S.own_stop_rules(rows) if own is None else own
    others = {"S1_met": bool(own["S1"]["met"]), "S2_primary_met": bool(own["S2"]["primary_met"]), "S2b_met": bool(own["S2b"]["met"]), "S2c_met": bool(own["S2c"]["met"])}
    strata = {name: _stratum_counts(rows, PITCH_OF_DECISION_34, cells, want, verdict) for name, cells, want, verdict in STRATA}
    st = [v["status"] for v in strata.values()]
    if any(s == "NOT_EVALUABLE_NO_ROW" for s in st):
        outcome = "NOT_EVALUABLE"
    elif all(s == "SUBFLOOR_MET" for s in st):
        outcome = "NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED"
    elif any(s == "MISSED_CONDITION_OF_BRANCH_34A" for s in st):
        outcome = "BRANCH_34A_HARD_STOP"
    elif any(s == "MISSED_RETENTION_NOT_EVALUABLE" for s in st):
        outcome = "MISSED_AND_NEITHER_BRANCH_APPLIES_RETENTION_NOT_EVALUABLE"
    elif all(others.values()):
        outcome = "BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING"
    else:
        outcome = "MISSED_AND_NEITHER_BRANCH_APPLIES_ANOTHER_RULE_IS_MISSED"
    not_covered = {name: _stratum_counts(rows, 8.640, cells, want, verdict) for name, cells, want, verdict in STRATA}
    return {"pitch_um": PITCH_OF_DECISION_34, "noise_model": S.CORR, "strata": strata, "the_other_rules_branch_34B_requires": others, "outcome": outcome,
            "at_8.640_um_which_the_rule_does_not_cover": not_covered,
            "a_miss_at_8.640_um": bool(any(v["x13c_below_0.15"] for v in not_covered.values() if v["x13c_below_0.15"] is not None))}


# ---------------------------------------------------------------------------------------------------------------------
# direction
# ---------------------------------------------------------------------------------------------------------------------
def _slot_table(rows: Sequence[dict], pitch: float, cells: Sequence[int], want: str, verdict: str, col: str) -> np.ndarray:
    """slot x (hit A_to_B, realised A_to_B, hit B_to_A, realised B_to_A); a slot is one (parent, family, cell)."""
    slots: dict[tuple, dict[str, tuple[int, int]]] = defaultdict(dict)
    for r in rows:
        if r["family"] in S.POSITIVE and at(r, pitch) and r["cell"] in cells:
            real = int(r["realized_truth_class"] == want)
            assert r["direction"] not in slots[(r["parent_idx"], r["family"], r["cell"])], "one observation per direction in a slot of cells 0, 2 and 3"
            slots[(r["parent_idx"], r["family"], r["cell"])][r["direction"]] = (int(real and r[col] == verdict), real)
    out = []
    for key in sorted(slots):
        d = slots[key]
        assert set(d) == {"A_to_B", "B_to_A"}, key
        out.append((*d["A_to_B"], *d["B_to_A"]))
    return np.asarray(out, dtype=np.int64).reshape(-1, 4)


def _split(t: np.ndarray) -> np.ndarray:
    s = t.sum(axis=-2).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[..., 2] / s[..., 3] - s[..., 0] / s[..., 1]


def direction_table(rows: Sequence[dict]) -> dict[str, Any]:
    """B_to_A minus A_to_B, counts pooled as in the stop rule; the exchange test swaps the two directions within a slot."""
    rng = np.random.default_rng(EXCHANGE_SEED)
    out: dict[str, Any] = {"statistic": "fraction in the direction B_to_A minus fraction in the direction A_to_B", "exchanges": EXCHANGES, "seed": EXCHANGE_SEED, "by_pitch": {}}
    for p in S.PITCHES:
        blk: dict[str, Any] = {}
        for name, cells, want, verdict in DIRECTION_FIGURES:
            for tag, col in (("x13c", X13), ("reference_exp1010_psdfb", REF)):
                t = _slot_table(rows, p, cells, want, verdict, col)
                if t.shape[0] == 0 or t[:, 1].sum() == 0 or t[:, 3].sum() == 0:
                    blk[f"{tag}|{name}"] = None
                    continue
                obs = float(_split(t))
                sw = rng.random((EXCHANGES, t.shape[0])) < 0.5
                null = _split(np.where(sw[..., None], t[None, :, [2, 3, 0, 1]], t[None, :, :]))
                null = null[np.isfinite(null)]
                blk[f"{tag}|{name}"] = {"A_to_B": fr(int(t[:, 0].sum()), int(t[:, 1].sum())), "B_to_A": fr(int(t[:, 2].sum()), int(t[:, 3].sum())), "split": round(obs, 4), "slots": int(t.shape[0]),
                                        "share_of_exchanges_with_a_split_at_least_as_large_in_size": round(float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), 4),
                                        "share_of_exchanges_with_a_split_at_least_as_far_towards_B_to_A": round(float(np.mean(null >= obs - 1e-12)), 4)}
        out["by_pitch"][str(p)] = blk
    a, b = out["by_pitch"]["8.64"].get("x13c|cells0and2_support"), out["by_pitch"]["8.64"].get("x13c|cell3_veto")
    if a is None or b is None:
        call = "NOT_EVALUABLE"
    else:
        one = [a["share_of_exchanges_with_a_split_at_least_as_far_towards_B_to_A"], b["share_of_exchanges_with_a_split_at_least_as_far_towards_B_to_A"]]
        if a["split"] > 0 and b["split"] > 0 and min(one) <= 0.025:
            call = "CONFIRMED_ON_THESE_PARENTS"
        elif min(one) > 0.10:
            call = "NOT_REPRODUCED_ON_THESE_PARENTS"
        else:
            call = "OPEN"
    out["the_split_stage_3a_showed_at_8.640_um"] = {"hypothesis": "at 8.640 um x13c decides more often in the direction B_to_A than in A_to_B, on cells 0 and 2 (SUPPORT of realised CORRECT) and on cell 3 (veto of realised WRONG)",
                                                    "rule": "CONFIRMED if both splits are positive and at least one one-sided share is 0.025 or less (two figures); NOT_REPRODUCED if neither one-sided share is 0.10 or less; OPEN otherwise",
                                                    "call": call}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the shadow, the parent bound, the spot units
# ---------------------------------------------------------------------------------------------------------------------
def shadow_recovery(rows: Sequence[dict]) -> dict[str, Any]:
    lost = [r for r in rows if r[X11G] in S.DECIDED and not S.is_false(r[X11G], r["realized_truth_class"]) and r["x13c_reason"] == UNAVAILABLE]
    strict = [r for r in lost if r["realized_truth_class"] in ("CORRECT", "WRONG")]
    bad = [r for r in rows if S.is_false(r[SHADOW], r["realized_truth_class"])]
    rec_s, rec_t = sum(1 for r in lost if r[SHADOW] == r[X11G]), sum(1 for r in strict if r[SHADOW] == r[X11G])
    return {"false_decision_rows": len(bad), "parents_with_a_false_decision": sorted({r["parent_idx"] for r in bad}), "recovery_as_the_scorer_counts": fr(rec_s, len(lost)),
            "recovery_over_realised_CORRECT_or_WRONG_rows_as_note_014_rules": fr(rec_t, len(strict)), "rows_without_a_correspondence_in_the_scorer_denominator": len(lost) - len(strict),
            "bar_met_with_the_scorer_denominator": bool(not bad and (not lost or 2 * rec_s >= len(lost))), "bar_met_with_the_denominator_of_note_014": bool(not bad and (not strict or 2 * rec_t >= len(strict))),
            "recovered_by_cell": dict(sorted(Counter(f"cell{r['cell']:02d}" for r in strict if r[SHADOW] == r[X11G]).items())), "lost_by_cell": dict(sorted(Counter(f"cell{r['cell']:02d}" for r in strict).items()))}


def parent_bound(parents: int, with_a_false_decision: int) -> dict[str, Any]:
    """One-sided 95 % upper bound on the share of parents that hold a false decision (Clopper-Pearson)."""
    from scipy.stats import beta

    n, k = int(parents), int(with_a_false_decision)
    ub = 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))
    return {"parents": n, "parents_with_a_false_decision": k, "one_sided_95_upper_bound_on_the_share": round(ub, 4)}


def unit_key(r: dict) -> tuple:
    return (int(r["parent_idx"]), str(r["family"]), float(r["pitch_um"]))


def spot_units(rows: Sequence[dict]) -> dict[str, Any]:
    """Three units for the pure-Python replay, by a rule fixed before the draw.  Ties go to the smaller parent, then the family order of the schedule, then the smaller pitch."""
    stat: dict[tuple, dict[str, int]] = defaultdict(lambda: {"routed_calls": 0, "rows_with_a_routed_call": 0, "signed_by_x13c": 0, "x11g_decisions_x13c_removes": 0, "rows": 0})
    for r in rows:
        s = stat[unit_key(r)]
        s["rows"] += 1
        s["routed_calls"] += int(r.get("psd_input_singular_routed_n") or 0)
        s["rows_with_a_routed_call"] += int((r.get("psd_input_singular_routed_n") or 0) > 0)
        s["signed_by_x13c"] += int(r[X13] in S.DECIDED)
        s["x11g_decisions_x13c_removes"] += int(r[X11G] in S.DECIDED and r[X13] not in S.DECIDED)
    order = lambda k: (k[0], S.FAMILIES.index(k[1]), k[2])  # noqa: E731
    chosen: list[tuple] = []
    why: list[str] = []
    for field, text in (("routed_calls", "the most routed envelope calls"), ("signed_by_x13c", "the most signed decisions of x13c among the units not yet chosen"),
                        ("x11g_decisions_x13c_removes", "the most decisions of x11g that x13c removes among the units not yet chosen")):
        cand = sorted((k for k in stat if k not in chosen), key=lambda k: (-stat[k][field], order(k)))
        chosen.append(cand[0])
        why.append(text)
    return {"rule": "1. the unit with the most routed envelope calls; 2. of the others, the unit with the most signed decisions of x13c; 3. of the others, the unit with the most decisions of x11g that x13c removes. Ties: smaller parent, family order, smaller pitch.",
            "units": [{"parent_idx": k[0], "family": k[1], "pitch_um": k[2], "chosen_for": w, **stat[k]} for k, w in zip(chosen, why)]}


# ---------------------------------------------------------------------------------------------------------------------
# the reading
# ---------------------------------------------------------------------------------------------------------------------
def reading_of(own: dict[str, Any], d34: dict[str, Any]) -> dict[str, Any]:
    """One set of rows (the 48 unseen parents, or the 64 pooled): the stop rules it misses and what it reads.

    `own` is `own_stop_rules` of the frozen Stage 3a driver on those rows, `d34` is `decision_34` on the same rows.
    """
    missed = [name for name, met in (("S1", own["S1"]["met"]), ("S2_primary", own["S2"]["primary_met"]), ("S2_correlated_subfloor", own["S2"]["correlated_subfloor_met"]), ("S2b", own["S2b"]["met"]), ("S2c", own["S2c"]["met"]))
              if not met]
    if "S1" in missed:
        label = "HARD_STOP_S1_FALSE_DECISION"
    elif d34["outcome"] == "BRANCH_34A_HARD_STOP":
        label = "HARD_STOP_DECISION_34A_GUARD_INDUCED_COLLAPSE"
    elif not missed:
        label = "EVERY_STOP_RULE_MET"
    elif missed == ["S2_correlated_subfloor"] and d34["outcome"] == "BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING" and not d34["a_miss_at_8.640_um"]:
        label = "SCOPE_CEILING_DECISION_34B"
    else:
        label = "PAUSE_A_STOP_RULE_IS_MISSED"
    return {"stop_rules_missed": missed, "decision_34": d34["outcome"], "reading": label}


def stage_reading(clean: bool, r48: dict[str, Any], r64: dict[str, Any]) -> dict[str, Any]:
    """The stage reads as the 64 parents pooled read (Note 014, Decision 34: `On the 64-parent reading (and checked separately on the 48 unseen parents)`).

    The 48 unseen parents alone are given beside it, and the label says so when the two differ.  A stage that did not run clean reads as a pause whatever its rows say.
    """
    if not clean:
        label = "PAUSE_THE_STAGE_DID_NOT_RUN_CLEAN"
    elif r48["reading"] == r64["reading"]:
        label = r64["reading"] + "_ON_64_PARENTS_AND_ON_THE_48_UNSEEN_ALONE"
    else:
        label = r64["reading"] + "_ON_64_PARENTS_BUT_THE_48_UNSEEN_ALONE_READ_" + r48["reading"]
    return {"stage_reading": label, "ran_clean": bool(clean), "the_64_parents_pooled": r64, "the_48_unseen_parents_alone": r48, "the_two_readings_agree": bool(r48["reading"] == r64["reading"])}


# ---------------------------------------------------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------------------------------------------------
def _made_up(n: int, kx: int, kr: int, kb: int, *, cell: int = 0, want: str = "CORRECT", verdict: str = "SUPPORT") -> list[dict]:
    """`n` correlated-noise rows at 9.362 um of one stratum: `kb` where both decide, `kx - kb` x13c only, `kr - kb` the reference only."""
    rows = []
    for i in range(n):
        x = verdict if i < kx else "ABSTAIN"
        ref = verdict if (i < kb or kx <= i < kx + (kr - kb)) else "ABSTAIN"
        rows.append({"parent_idx": i % 8, "family": S.F3, "pitch_um": 9.362, "cell": cell, "realized_truth_class": want, "noise_model": S.CORR, X13: x, REF: ref, X11G: ref, SHADOW: x, "x13c_reason": "r", "is_true_proposal": None,
                     "direction": "A_to_B"})
    return rows


def self_test() -> dict[str, Any]:
    from vesuvius_lab import round10_11_candidate_arm as CA

    claims: list[dict[str, Any]] = []
    claims.append({"claim": "the reason string this file reads for an unavailable lag check is the arm's constant", "ok": bool(CA.REASON_LAGC_UNAVAILABLE_V1011 == UNAVAILABLE)})
    rows = S.read_table(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")
    summ = json.loads((N13 / "n13_stage3a_summary.json").read_text(encoding="utf-8"))
    d34 = decision_34(rows)
    s, v = d34["strata"]["cells0and2_support"], d34["strata"]["cell3_veto"]
    claims.append({"claim": "Decision 34 on the 16 parents of Stage 3a: support stratum 16 of 95 for x13c and 17 of 95 for the reference, x13c keeps 16 of 17; veto stratum 15 of 48 and 20 of 48, x13c keeps 15 of 20; no miss, the rule is not invoked",
                   "ok": bool(s["x13c"][:2] == [16, 95] and s["reference_exp1010_psdfb"][:2] == [17, 95] and s["x13c_among_the_reference_correct_decisions"][:2] == [16, 17] and v["x13c"][:2] == [15, 48]
                              and v["reference_exp1010_psdfb"][:2] == [20, 48] and v["x13c_among_the_reference_correct_decisions"][:2] == [15, 20] and d34["outcome"] == "NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED"
                              and s["x13c_correct_decisions_the_reference_does_not_make"] == 0 and v["x13c_correct_decisions_the_reference_does_not_make"] == 0),
                   "outcome": d34["outcome"], "strata": {k: {kk: x[kk] for kk in ("x13c", "reference_exp1010_psdfb", "x13c_among_the_reference_correct_decisions", "status")} for k, x in d34["strata"].items()}})
    sc = summ["scorer"]["S2_yield"]["by_pitch"]["9.362"]
    claims.append({"claim": "those counts equal the scorer's correlated-noise counts at 9.362 um in the committed summary of Stage 3a", "ok": bool(s["x13c"][:2] == sc["correlated_cells0and2_support"][:2] and v["x13c"][:2] == sc["correlated_cell3_veto"][:2])})

    def outcome_of(support: tuple[int, int, int, int], veto: tuple[int, int, int, int], *, others_met: bool = True) -> str:
        made = _made_up(*support) + _made_up(*veto, cell=3, want="WRONG", verdict="CONTRADICT")
        return decision_34(made, own={"S1": {"met": others_met}, "S2": {"primary_met": True}, "S2b": {"met": True}, "S2c": {"met": True}})["outcome"]

    cases = [
        ("both strata at or over 0.15 (15 of 100, 8 of 48)", outcome_of((100, 15, 18, 15), (48, 8, 20, 8)), "NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED"),
        ("support 14 of 100, reference 18 of 100 (under 0.20), x13c keeps 14 of 18 (0.78)", outcome_of((100, 14, 18, 14), (48, 15, 20, 15)), "BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING"),
        ("the same with another stop rule missed", outcome_of((100, 14, 18, 14), (48, 15, 20, 15), others_met=False), "MISSED_AND_NEITHER_BRANCH_APPLIES_ANOTHER_RULE_IS_MISSED"),
        ("support 14 of 100, reference 20 of 100 (0.20)", outcome_of((100, 14, 20, 14), (48, 15, 20, 15)), "BRANCH_34A_HARD_STOP"),
        ("support 13 of 100, reference 18 of 100, x13c keeps 13 of 18 (0.72)", outcome_of((100, 13, 18, 13), (48, 15, 20, 15)), "BRANCH_34A_HARD_STOP"),
        ("support 12 of 100, reference 16 of 100, x13c keeps exactly 12 of 16 (0.75)", outcome_of((100, 12, 16, 12), (48, 15, 20, 15)), "BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING"),
        ("veto 7 of 48 (0.146), reference 9 of 48 (0.19), x13c keeps 7 of 9", outcome_of((100, 20, 22, 20), (48, 7, 9, 7)), "BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING"),
        ("veto 7 of 48, reference 10 of 48 (0.21)", outcome_of((100, 20, 22, 20), (48, 7, 10, 7)), "BRANCH_34A_HARD_STOP"),
        ("support 0 of 100 and the reference 0 of 100", outcome_of((100, 0, 0, 0), (48, 15, 20, 15)), "MISSED_AND_NEITHER_BRANCH_APPLIES_RETENTION_NOT_EVALUABLE"),
        ("no row in the veto stratum", outcome_of((100, 20, 22, 20), (0, 0, 0, 0)), "NOT_EVALUABLE"),
        ("exactly 0.15 (15 of 100) is met, one row fewer is not", outcome_of((100, 15, 15, 15), (48, 15, 20, 15)), "NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED"),
    ]
    claims.append({"claim": "Decision 34 on made-up rows: each branch, each boundary (0.15, 0.20 and 0.75 are met when reached exactly), an empty stratum and a reference without a correct decision give the outcome written beside them",
                   "ok": bool(all(got == want for _, got, want in cases)), "cases": [{"case": c, "outcome": got, "expected": want} for c, got, want in cases]})

    dt = direction_table(rows)
    b = dt["by_pitch"]
    want_counts = {"8.64": {"x13c|cells0and2_support": ([37, 95], [48, 96]), "x13c|cell3_veto": ([16, 48], [28, 48])}, "9.362": {"x13c|cells0and2_support": ([29, 96], [32, 95]), "x13c|cell3_veto": ([21, 48], [21, 48])}}
    tab = summ["tabulations"]["S2_beside_the_gate"]
    ok_dir = all(b[p][k]["A_to_B"][:2] == a and b[p][k]["B_to_A"][:2] == bb for p, d in want_counts.items() for k, (a, bb) in d.items())
    ok_tab = all(b[p]["x13c|cells0and2_support"][dr][:2] == tab[p]["by_direction"][dr]["support"][:2] and b[p]["x13c|cell3_veto"][dr][:2] == tab[p]["by_direction"][dr]["veto"][:2] for p in ("8.64", "9.362") for dr in ("A_to_B", "B_to_A"))
    claims.append({"claim": "the direction table on Stage 3a gives the counts of Note 013 (8.640 um: SUPPORT 37 of 95 against 48 of 96, veto 16 of 48 against 28 of 48) and of the committed summary at both pitches; cells 0 and 2 apart add up to the pooled counts",
                   "ok": bool(ok_dir and ok_tab and all(b[p]["x13c|cell0_support"][dr][0] + b[p]["x13c|cell2_support"][dr][0] == b[p]["x13c|cells0and2_support"][dr][0] for p in b for dr in ("A_to_B", "B_to_A"))),
                   "at_8.64": {k: {kk: x[kk] for kk in ("A_to_B", "B_to_A", "split", "share_of_exchanges_with_a_split_at_least_as_large_in_size", "share_of_exchanges_with_a_split_at_least_as_far_towards_B_to_A")} for k, x in b["8.64"].items()},
                   "call_on_the_16_parents_that_suggested_the_hypothesis": dt["the_split_stage_3a_showed_at_8.640_um"]["call"]})
    swapped = [dict(r, direction=("B_to_A" if r["direction"] == "A_to_B" else "A_to_B")) for r in rows]
    ds = direction_table(swapped)["by_pitch"]["8.64"]
    claims.append({"claim": "with the two direction names exchanged on every row the splits change sign and nothing else", "ok": bool(all(abs(ds[k]["split"] + b["8.64"][k]["split"]) < 1e-9 and ds[k]["A_to_B"] == b["8.64"][k]["B_to_A"] for k in ds))})

    sh = shadow_recovery(rows)
    scs = summ["scorer"]["shadow_x13c_oneratio"]
    claims.append({"claim": "the shadow's recovery with the scorer's denominator equals the scorer's (71 of 106 on Stage 3a), and the denominator Note 014 rules is the same there because no lost row is without a correspondence",
                   "ok": bool(sh["recovery_as_the_scorer_counts"][:2] == [scs["recovered_by_oneratio"], scs["x13c_unavailable_lost_correct_rows"]] == [71, 106] and sh["recovery_over_realised_CORRECT_or_WRONG_rows_as_note_014_rules"][:2] == [71, 106]
                              and sh["false_decision_rows"] == 0 and sh["bar_met_with_the_scorer_denominator"] is True), "shadow": {k: sh[k] for k in sh if not k.endswith("by_cell")}})
    made = [{"parent_idx": 0, "family": S.F3, "pitch_um": 8.64, "cell": 1, "realized_truth_class": "NO_CORRESPONDENCE", X11G: "CONTRADICT", X13: "ABSTAIN", SHADOW: "CONTRADICT", "x13c_reason": UNAVAILABLE},
            {"parent_idx": 0, "family": S.F3, "pitch_um": 8.64, "cell": 3, "realized_truth_class": "WRONG", X11G: "CONTRADICT", X13: "ABSTAIN", SHADOW: "ABSTAIN", "x13c_reason": UNAVAILABLE}]
    m = shadow_recovery(made)
    claims.append({"claim": "a veto without a correspondence that the shadow gives back counts in the scorer's denominator and not in the one Note 014 rules (made-up rows: 1 of 2 against 0 of 1)",
                   "ok": bool(m["recovery_as_the_scorer_counts"][:2] == [1, 2] and m["recovery_over_realised_CORRECT_or_WRONG_rows_as_note_014_rules"][:2] == [0, 1] and m["rows_without_a_correspondence_in_the_scorer_denominator"] == 1)})

    pb = [parent_bound(16, 0), parent_bound(48, 0), parent_bound(64, 0), parent_bound(64, 1)]
    claims.append({"claim": "the parent bound is 0.171 for 0 of 16 (the figure of Note 013), 0.0605 for 0 of 48 and 0.0457 for 0 of 64, and it grows with one false parent",
                   "ok": bool(abs(pb[0]["one_sided_95_upper_bound_on_the_share"] - 0.1707) < 1e-4 and abs(pb[1]["one_sided_95_upper_bound_on_the_share"] - 0.0605) < 1e-4 and abs(pb[2]["one_sided_95_upper_bound_on_the_share"] - 0.0457) < 1e-4
                              and pb[3]["one_sided_95_upper_bound_on_the_share"] > pb[2]["one_sided_95_upper_bound_on_the_share"]), "bounds": pb})

    su = spot_units(rows)
    keys = [(u["parent_idx"], u["family"], u["pitch_um"]) for u in su["units"]]
    claims.append({"claim": "the rule for the pure-Python units picks three different units of Stage 3a; the first is the unit with the most routed calls there (parent 53, ribbed family, 8.640 um: 7 calls), which Note 013 ran in pure Python",
                   "ok": bool(len(set(keys)) == 3 and keys[0] == (53, S.F5, 8.64) and su["units"][0]["routed_calls"] == 7), "units": su["units"]})
    def own_of(s1: bool = True, prim: bool = True, sub: bool = True, s2b: bool = True, s2c: bool = True) -> dict[str, Any]:
        return {"S1": {"met": s1}, "S2": {"primary_met": prim, "correlated_subfloor_met": sub}, "S2b": {"met": s2b}, "S2c": {"met": s2c}}

    def d34_of(outcome: str, miss864: bool = False) -> dict[str, Any]:
        return {"outcome": outcome, "a_miss_at_8.640_um": miss864}

    no_miss, b34, a34, other = "NO_MISS_AT_9.362_DECISION_34_NOT_INVOKED", "BRANCH_34B_DOCUMENTED_BASE_EVALUATOR_SCOPE_CEILING", "BRANCH_34A_HARD_STOP", "MISSED_AND_NEITHER_BRANCH_APPLIES_ANOTHER_RULE_IS_MISSED"
    rcases = [
        ("every rule met", reading_of(own_of(), d34_of(no_miss))["reading"], "EVERY_STOP_RULE_MET"),
        ("a false decision, whatever else", reading_of(own_of(s1=False, sub=False), d34_of(a34))["reading"], "HARD_STOP_S1_FALSE_DECISION"),
        ("sub-floor missed at 9.362 um, branch 34-A", reading_of(own_of(sub=False), d34_of(a34))["reading"], "HARD_STOP_DECISION_34A_GUARD_INDUCED_COLLAPSE"),
        ("sub-floor missed at 9.362 um only, branch 34-B", reading_of(own_of(sub=False), d34_of(b34))["reading"], "SCOPE_CEILING_DECISION_34B"),
        ("sub-floor missed at 9.362 um with branch 34-B and at 8.640 um too", reading_of(own_of(sub=False), d34_of(b34, True))["reading"], "PAUSE_A_STOP_RULE_IS_MISSED"),
        ("sub-floor missed at 8.640 um only", reading_of(own_of(sub=False), d34_of(no_miss, True))["reading"], "PAUSE_A_STOP_RULE_IS_MISSED"),
        ("S2c missed", reading_of(own_of(s2c=False), d34_of(no_miss))["reading"], "PAUSE_A_STOP_RULE_IS_MISSED"),
        ("sub-floor and S2c missed", reading_of(own_of(sub=False, s2c=False), d34_of(other))["reading"], "PAUSE_A_STOP_RULE_IS_MISSED"),
        ("the primary floor missed", reading_of(own_of(prim=False), d34_of(no_miss))["reading"], "PAUSE_A_STOP_RULE_IS_MISSED"),
    ]
    met, ceil = reading_of(own_of(), d34_of(no_miss)), reading_of(own_of(sub=False), d34_of(b34))
    scases = [
        ("clean, both read alike", stage_reading(True, met, met)["stage_reading"], "EVERY_STOP_RULE_MET_ON_64_PARENTS_AND_ON_THE_48_UNSEEN_ALONE"),
        ("clean, the 64 meet every rule and the 48 alone read a scope ceiling", stage_reading(True, ceil, met)["stage_reading"], "EVERY_STOP_RULE_MET_ON_64_PARENTS_BUT_THE_48_UNSEEN_ALONE_READ_SCOPE_CEILING_DECISION_34B"),
        ("not clean", stage_reading(False, met, met)["stage_reading"], "PAUSE_THE_STAGE_DID_NOT_RUN_CLEAN"),
    ]
    claims.append({"claim": "the reading of a set of rows and the label of the stage, on made-up outcomes: a false decision and branch 34-A are hard stops, branch 34-B alone is a scope ceiling, any other miss is a pause, and the label names the 48 unseen parents when they read otherwise",
                   "ok": bool(all(got == want for _, got, want in rcases + scases)), "cases": [{"case": c, "reading": got, "expected": want} for c, got, want in rcases + scases]})
    own16 = S.own_stop_rules(rows)
    r16 = reading_of(own16, d34)
    claims.append({"claim": "on the 16 parents of Stage 3a the reading is that every stop rule is met, as Note 013 reports", "ok": bool(r16["reading"] == "EVERY_STOP_RULE_MET" and r16["stop_rules_missed"] == [] and summ["scorer"]["all_stop_rules_met"] is True), "reading": r16})
    return {"claims": claims, "all_claims_hold": bool(all(c["ok"] for c in claims))}


def main() -> int:
    import gaal_probe_common as G

    G.assert_governed_runtime()
    st = self_test()
    doc = {"what": "Note 015, Stage 3b: self-test of the readings fixed before the draw, on the committed rows of Stage 3a (seen) and on made-up rows. No world built; nothing here is a result of Stage 3b.",
           "written_utc": S.utc(), "script_sha256": S.file_sha(HERE / "n15_stage3b_rules.py"), "stage_3a_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv"), **st}
    (HERE / "n15_stage3b_rules_selftest.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for c in st["claims"]:
        print(("ok   " if c["ok"] else "FAIL ") + c["claim"][:250])
    for c in st["claims"]:
        for k in ("at_8.64", "units", "bounds", "shadow", "strata"):
            if k in c:
                print("   ", k, json.dumps(c[k], default=S._default)[:1500])
    return 0 if st["all_claims_hold"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
