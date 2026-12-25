"""Note 015, before the Stage 3b freeze: what the 16 parents of Stage 3a say about the other 48 (`0.00 CU`).

SEEN ROWS ONLY.  Reads the committed row table of Stage 3a (rehearsal root 1069700, namespace 10697005, 16 parents).
Builds no world, evaluates no rule on a new observation, and draws no world seed: the random numbers here only pick
which of the 16 seen parents stand in for the 48 unseen ones.  It is a forecast, written so that the predictions of the
Stage 3b freeze rest on a file and not on memory.  Nothing in it is a result.

The 48 parents of Stage 3b are the three other cosets of the quarter fraction Stage 3a drew.  Each coset holds every
level of every factor in 8 parents and every pair of levels of two factors in 4, as Stage 3a does, so the 48 hold 24
parents of each noise model and 12 of each combination of noise model and lattice position.

Four forecasts, 20,000 resamples each:
    strata by noise model (8 seen parents stand in for 24 new ones), with equal weights or Dirichlet weights;
    strata by noise model and lattice position (4 seen stand in for 12 new), with equal weights or Dirichlet weights.
With Dirichlet weights the share of each seen parent in the population is itself uncertain; that is the wider and, I
think, the more honest version, and the ranges the freeze quotes are taken from it.

Each figure is given for the 48 new parents alone and for the 64 pooled (the 16 seen as they are plus the 48).
The direction table has a second forecast under the null of no direction effect: the two directions of a pair are
exchanged at random within each slot.

    python -B -W error::RuntimeWarning n15_stage3b_forecast.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver of Stage 3a: its table reader and constants only)

STEM = "n15_stage3b_forecast"
RESAMPLES = 20000
SEED = [20261225, 15, 1]  # picks stand-in parents only; no world is drawn from it
NEW_PER_SEEN = 3          # 48 new parents for 16 seen
Q = (2.5, 5.0, 25.0, 50.0, 75.0, 95.0, 97.5)
REF, X13, SHADOW, X11G = "exp1010_psdfb_verdict", "x13c_verdict", "x13c_oneratio_verdict", "x11g_verdict"
UNAVAILABLE = "ABSTAIN_OUTER_STATION_CHART_LAG_CHECK_UNAVAILABLE"


def right(v: Any, t: str) -> bool:
    return (v == "SUPPORT" and t == "CORRECT") or (v == "CONTRADICT" and t == "WRONG")


def at(r: dict, p: float) -> bool:
    return abs(float(r["pitch_um"]) - p) < 1e-9


def per_parent_counts(rows: Sequence[dict], units: dict[str, Any], parents: Sequence[int]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Every figure of the forecast as counts by parent: fractions as (hits, rows) x parent, counts as one number a parent.

    The analysis of Stage 3b calls this on the rows of the stage, so that a predicted figure and its outcome have one definition.
    `units` maps a unit key of the driver to its record (for the seconds).
    """
    ix = {p: i for i, p in enumerate(parents)}
    P = len(parents)
    pos = [r for r in rows if r["family"] in S.POSITIVE]
    # ---- per-parent counts: fractions as (hits, rows), counts as one number
    frac: dict[str, np.ndarray] = {}
    count: dict[str, np.ndarray] = {}

    def add(name: str, sel: Sequence[dict], hit: Callable[[dict], bool]) -> None:
        a = np.zeros((2, P))
        for r in sel:
            a[1, ix[r["parent_idx"]]] += 1
            if hit(r):
                a[0, ix[r["parent_idx"]]] += 1
        frac[name] = a

    def addc(name: str, value: Callable[[dict], float]) -> None:
        a = np.zeros(P)
        for r in rows:
            a[ix[r["parent_idx"]]] += float(value(r))
        count[name] = a

    for p in S.PITCHES:
        pp = [r for r in pos if at(r, p)]
        c02 = [r for r in pp if r["cell"] in (0, 2) and r["realized_truth_class"] == "CORRECT"]
        c3 = [r for r in pp if r["cell"] == 3 and r["realized_truth_class"] == "WRONG"]
        for tag, col in (("x13c", X13), ("reference", REF), ("shadow", SHADOW), ("x11g", X11G)):
            add(f"{tag}|support|{p}", c02, lambda r, col=col: r[col] == "SUPPORT")
            add(f"{tag}|veto|{p}", c3, lambda r, col=col: r[col] == "CONTRADICT")
            for nm, short in ((S.WHITE, "white"), (S.CORR, "correlated")):
                add(f"{tag}|{short}_support|{p}", [r for r in c02 if r["noise_model"] == nm], lambda r, col=col: r[col] == "SUPPORT")
                add(f"{tag}|{short}_veto|{p}", [r for r in c3 if r["noise_model"] == nm], lambda r, col=col: r[col] == "CONTRADICT")
        # what Decision 34 calls retention: of the reference's correct decisions in the stratum, the share x13c also makes
        add(f"retention|correlated_support|{p}", [r for r in c02 if r["noise_model"] == S.CORR and r[REF] == "SUPPORT"], lambda r: r[X13] == "SUPPORT")
        add(f"retention|correlated_veto|{p}", [r for r in c3 if r["noise_model"] == S.CORR and r[REF] == "CONTRADICT"], lambda r: r[X13] == "CONTRADICT")
        for cell in (0, 2):
            add(f"x13c|cell{cell}_support|{p}", [r for r in c02 if r["cell"] == cell], lambda r: r[X13] == "SUPPORT")
            add(f"x13c|cell{cell}_correlated_support|{p}", [r for r in c02 if r["cell"] == cell and r["noise_model"] == S.CORR], lambda r: r[X13] == "SUPPORT")
        for fam in S.POSITIVE:
            add(f"x13c|support|{fam[:2]}|{p}", [r for r in c02 if r["family"] == fam], lambda r: r[X13] == "SUPPORT")
            add(f"x13c|veto|{fam[:2]}|{p}", [r for r in c3 if r["family"] == fam], lambda r: r[X13] == "CONTRADICT")
        for dr in ("A_to_B", "B_to_A"):
            for tag, col in (("x13c", X13), ("reference", REF)):
                add(f"{tag}|support|{dr}|{p}", [r for r in c02 if r["direction"] == dr], lambda r, col=col: r[col] == "SUPPORT")
                add(f"{tag}|veto|{dr}|{p}", [r for r in c3 if r["direction"] == dr], lambda r, col=col: r[col] == "CONTRADICT")
        for cell, want in ((0, "CORRECT"), (2, "CORRECT"), (3, "WRONG")):
            add(f"realisation|cell{cell}|{p}", [r for r in pp if r["cell"] == cell], lambda r, want=want: r["realized_truth_class"] == want)
        c15 = [r for r in pp if r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
        add(f"x13c|cell15_support|{p}", c15, lambda r: r[X13] == "SUPPORT")
        add(f"reference|cell15_support|{p}", c15, lambda r: r[REF] == "SUPPORT")
    c15_all = [r for r in pos if r["cell"] == 15 and r["is_true_proposal"] is True and r["realized_truth_class"] == "CORRECT"]
    add("x13c|cell15_support|pooled", c15_all, lambda r: r[X13] == "SUPPORT")
    add("retention|cell15_supports_of_the_reference", [r for r in c15_all if r[REF] == "SUPPORT"], lambda r: r[X13] == "SUPPORT")
    assert all(r[REF] == "SUPPORT" for r in c15_all if r[X13] == "SUPPORT"), "x13c only removes decisions of the reference, so the row-matched retention is the scorer's ratio of counts"
    c19 = [r for r in rows if r["cell"] == 19 and r["realized_truth_class"] == "CORRECT"]
    for sl in (0.5, 1.0):
        for td in ("along", "across"):
            add(f"x13c|cell19|s{sl:g}|{td}", [r for r in c19 if r["slope_um_per_vx"] == sl and r["tilt_direction"] == td], lambda r: r[X13] == "SUPPORT")
    lost = [r for r in rows if r[X11G] in S.DECIDED and not S.is_false(r[X11G], r["realized_truth_class"]) and r["x13c_reason"] == UNAVAILABLE]
    add("shadow|recovery_as_the_scorer_counts", lost, lambda r: r[SHADOW] == r[X11G])
    add("shadow|recovery_with_a_correspondence_only", [r for r in lost if r["realized_truth_class"] in ("CORRECT", "WRONG")], lambda r: r[SHADOW] == r[X11G])
    add("x13c|share_kept_of_the_correct_decisions_of_x11g", [r for r in rows if right(r[X11G], r["realized_truth_class"])], lambda r: r[X13] == r[X11G])

    for layer in S.LAYERS:
        addc(f"false_decisions|{layer}", lambda r, layer=layer: S.is_false(r[layer], r["realized_truth_class"]))
        addc(f"signed_decisions|{layer}", lambda r, layer=layer: r[layer] in S.DECIDED)
        addc(f"vetoes_without_correspondence|{layer}", lambda r, layer=layer: r[layer] == "CONTRADICT" and r["realized_truth_class"] == "NO_CORRESPONDENCE")
    addc("rows_with_a_routed_envelope_call", lambda r: (r.get("psd_input_singular_routed_n") or 0) > 0)
    addc("routed_envelope_calls", lambda r: (r.get("psd_input_singular_routed_n") or 0))
    addc("rows_with_a_fold_fit_exception", lambda r: (r.get("fold_fit_exceptions_n") or 0) > 0)
    addc("rows_whose_evaluation_raised", lambda r: r.get("evaluation_raised") is not None)
    sec = np.zeros(P)
    for k, u in units.items():
        sec[ix[int(k.split("_p")[1][:2])]] += float(u["seconds_unit"])
    count["core_seconds"] = sec
    return frac, count


def main() -> int:
    from vesuvius_lab import round10_11_candidate_arm as CA

    assert CA.REASON_LAGC_UNAVAILABLE_V1011 == UNAVAILABLE
    rows = S.read_table(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")
    units = json.loads((N13 / "n13_stage3a_units.json").read_text(encoding="utf-8"))["units"]
    parents = sorted({r["parent_idx"] for r in rows})
    assert tuple(parents) == S.PARENTS_BY_HAND
    ix = {p: i for i, p in enumerate(parents)}
    P = len(parents)
    noise_of = {r["parent_idx"]: r["noise_model"] for r in rows}
    lat_of = {r["parent_idx"]: r["lattice_position"] for r in rows}
    pos = [r for r in rows if r["family"] in S.POSITIVE]

    frac, count = per_parent_counts(rows, units, parents)

    seen_f = {k: [int(v[0].sum()), int(v[1].sum()), None if v[1].sum() == 0 else round(float(v[0].sum() / v[1].sum()), 4)] for k, v in frac.items()}
    seen_c = {k: (round(float(v.sum()), 1) if k == "core_seconds" else int(v.sum())) for k, v in count.items()}
    seen_parents_with = {layer: int(np.count_nonzero(count[f"false_decisions|{layer}"])) for layer in S.LAYERS}

    # ---- the stand-in draws
    schemes = {"strata by noise model": lambda p: (noise_of[p],), "strata by noise model and lattice position": lambda p: (noise_of[p], lat_of[p])}
    names_f, names_c = list(frac), list(count)
    F = np.stack([frac[n] for n in names_f])      # figure x (hits, rows) x parent
    C = np.stack([count[n] for n in names_c])     # count x parent
    fi = {n: i for i, n in enumerate(names_f)}
    rng = np.random.default_rng(SEED)

    def draw(key: Callable[[int], tuple], dirichlet: bool) -> np.ndarray:
        groups: dict[tuple, list[int]] = defaultdict(list)
        for p in parents:
            groups[key(p)].append(ix[p])
        w = np.zeros((RESAMPLES, P))
        for g in groups.values():
            g = np.asarray(g)
            pr = rng.dirichlet(np.ones(len(g)), size=RESAMPLES) if dirichlet else np.full((RESAMPLES, len(g)), 1.0 / len(g))
            w[:, g] = rng.multinomial(NEW_PER_SEEN * len(g), pr)
        assert np.all(w.sum(axis=1) == NEW_PER_SEEN * P)
        return w

    def block(w: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        tot_new = np.einsum("rp,fkp->rfk", w, F)
        tot_all = tot_new + F.sum(axis=2)[None, :, :]
        cnt_new = w @ C.T
        for scope, tot in (("the_48_new_parents_alone", tot_new), ("the_64_parents_pooled", tot_all)):
            k = {n: tot[:, i, 0] for n, i in fi.items()}
            n_ = {n: tot[:, i, 1] for n, i in fi.items()}
            figs = {}
            for n in names_f:
                with np.errstate(invalid="ignore", divide="ignore"):
                    v = np.where(n_[n] > 0, k[n] / np.where(n_[n] > 0, n_[n], 1.0), np.nan)
                ok = np.isfinite(v)
                figs[n] = None if not ok.any() else {"percentiles_2.5_5_25_50_75_95_97.5": [round(float(x), 4) for x in np.percentile(v[ok], Q)], "resamples_with_no_row": int((~ok).sum())}
            ge = lambda name, num, den: (den * k[name] >= num * n_[name] - 1e-9) & (n_[name] > 0)  # noqa: E731   k/n >= num/den
            prim = np.ones(RESAMPLES, bool)
            sub = np.ones(RESAMPLES, bool)
            s2b = np.ones(RESAMPLES, bool)
            c15p = np.ones(RESAMPLES, bool)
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
            shadow = 2 * k["shadow|recovery_as_the_scorer_counts"] >= n_["shadow|recovery_as_the_scorer_counts"] - 1e-9
            # Decision 34, at 9.362 um under correlated noise, stratum by stratum
            p9 = 9.362
            branch_a = np.zeros(RESAMPLES, bool)
            missed = np.zeros(RESAMPLES, bool)
            for st in ("support", "veto"):
                miss = ~ge(f"x13c|correlated_{st}|{p9}", 3, 20)
                ref_high = ge(f"reference|correlated_{st}|{p9}", 1, 5)
                kept = ge(f"retention|correlated_{st}|{p9}", 3, 4)
                missed |= miss
                branch_a |= miss & (ref_high | ~kept)
            others = prim & s2b & s2c
            branch_b = missed & ~branch_a & others
            neither = missed & ~branch_a & ~others
            miss864 = ~(ge("x13c|correlated_support|8.64", 3, 20) & ge("x13c|correlated_veto|8.64", 3, 20))
            share = lambda a: round(float(np.mean(a)), 4)  # noqa: E731
            out[scope] = {"share_of_resamples_in_which": {
                "S2_primary_is_met": share(prim), "S2_correlated_subfloor_is_met": share(sub), "S2_is_met": share(prim & sub), "S2b_is_met": share(s2b), "S2c_absolute_clause_is_met": share(c_abs),
                "S2c_retention_clause_is_met": share(c_ret), "S2c_is_met": share(s2c), "the_shadow_recovers_half_or_more": share(shadow), "S2_S2b_and_S2c_are_all_met": share(prim & sub & s2b & s2c),
                "the_correlated_support_at_9.362_clears_0.15": share(ge(f"x13c|correlated_support|{p9}", 3, 20)), "the_correlated_veto_at_9.362_clears_0.15": share(ge(f"x13c|correlated_veto|{p9}", 3, 20)),
                "the_reference_correlated_support_at_9.362_is_0.20_or_more": share(ge(f"reference|correlated_support|{p9}", 1, 5)),
                "x13c_keeps_0.75_or_more_of_the_reference_correlated_supports_at_9.362": share(ge(f"retention|correlated_support|{p9}", 3, 4)),
                "decision_34_no_miss_at_9.362": share(~missed), "decision_34_branch_A": share(branch_a), "decision_34_branch_B": share(branch_b),
                "decision_34_a_miss_at_9.362_with_another_yield_rule_missed_too": share(neither), "a_correlated_subfloor_miss_at_8.64_which_decision_34_does_not_cover": share(miss864)},
                "figures": figs}
        cnts = {}
        for i, n in enumerate(names_c):
            v = cnt_new[:, i]
            cnts[n] = {"percentiles_2.5_5_25_50_75_95_97.5": [round(float(x), 1) for x in np.percentile(v, Q)], "share_of_resamples_with_none": round(float(np.mean(v == 0)), 4)}
        par_with = {}
        for layer in S.LAYERS:
            has = (count[f"false_decisions|{layer}"] > 0).astype(float)
            v = w @ has
            par_with[layer] = [round(float(x), 1) for x in np.percentile(v, Q)]
        out["counts_on_the_48_new_parents"] = cnts
        out["parents_with_a_false_decision_among_the_48_new_percentiles"] = par_with
        return out

    forecasts: dict[str, Any] = {}
    for sname, key in schemes.items():
        for wname, dirichlet in (("equal weights", False), ("Dirichlet weights", True)):
            forecasts[f"{sname}; {wname}"] = block(draw(key, dirichlet))

    # ---- the ranges the freeze quotes: 5th to 95th percentile, the wider of the two stratifications under Dirichlet weights, rounded outward
    wide = [k for k in forecasts if k.endswith("Dirichlet weights")]
    ranges: dict[str, Any] = {}
    for scope in ("the_48_new_parents_alone", "the_64_parents_pooled"):
        ranges[scope] = {}
        for n in names_f:
            qs = [forecasts[k][scope]["figures"][n] for k in wide]
            if any(q is None for q in qs):
                ranges[scope][n] = None
                continue
            lo = min(q["percentiles_2.5_5_25_50_75_95_97.5"][1] for q in qs)
            hi = max(q["percentiles_2.5_5_25_50_75_95_97.5"][5] for q in qs)
            ranges[scope][n] = [round(float(np.floor(lo * 100 + 1e-9) / 100), 2), round(float(np.ceil(hi * 100 - 1e-9) / 100), 2)]
    ranges_wide: dict[str, Any] = {}
    for scope in ("the_48_new_parents_alone", "the_64_parents_pooled"):
        ranges_wide[scope] = {}
        for n in names_f:
            qs = [forecasts[k][scope]["figures"][n] for k in wide]
            if any(q is None for q in qs):
                ranges_wide[scope][n] = None
                continue
            lo = min(q["percentiles_2.5_5_25_50_75_95_97.5"][0] for q in qs)
            hi = max(q["percentiles_2.5_5_25_50_75_95_97.5"][6] for q in qs)
            ranges_wide[scope][n] = [round(float(np.floor(lo * 100 + 1e-9) / 100), 2), round(float(np.ceil(hi * 100 - 1e-9) / 100), 2)]
    count_ranges_wide = {}
    for n in names_c:
        lo = min(forecasts[k]["counts_on_the_48_new_parents"][n]["percentiles_2.5_5_25_50_75_95_97.5"][0] for k in wide)
        hi = max(forecasts[k]["counts_on_the_48_new_parents"][n]["percentiles_2.5_5_25_50_75_95_97.5"][6] for k in wide)
        count_ranges_wide[n] = [float(np.floor(lo)), float(np.ceil(hi))]
    count_ranges = {}
    for n in names_c:
        lo = min(forecasts[k]["counts_on_the_48_new_parents"][n]["percentiles_2.5_5_25_50_75_95_97.5"][1] for k in wide)
        hi = max(forecasts[k]["counts_on_the_48_new_parents"][n]["percentiles_2.5_5_25_50_75_95_97.5"][5] for k in wide)
        count_ranges[n] = [float(np.floor(lo)), float(np.ceil(hi))]

    # ---- direction: the split seen at 8.640 um, a slot-level exchange test on the 16 parents, and what 48 parents would show either way
    def slot_table(p: float, cells: Sequence[int], want: str, verdict: str, col: str) -> np.ndarray:
        """parent x slot x (hit A_to_B, realised A_to_B, hit B_to_A, realised B_to_A); a slot is one (family, cell) pair of a parent."""
        slots: dict[tuple, dict[str, tuple[int, int]]] = defaultdict(dict)
        for r in pos:
            if at(r, p) and r["cell"] in cells:
                real = int(r["realized_truth_class"] == want)
                slots[(r["parent_idx"], r["family"], r["cell"])][r["direction"]] = (int(real and r[col] == verdict), real)
        per_parent: dict[int, list[tuple]] = defaultdict(list)
        for (par, _fam, _cell), d in sorted(slots.items()):
            assert set(d) == {"A_to_B", "B_to_A"}
            per_parent[par].append((*d["A_to_B"], *d["B_to_A"]))
        n_slots = {len(v) for v in per_parent.values()}
        assert len(n_slots) == 1 and sorted(per_parent) == parents
        return np.asarray([per_parent[q] for q in parents], dtype=np.int64)

    def split(t: np.ndarray) -> np.ndarray:
        """B_to_A fraction minus A_to_B fraction; `t` is (..., parent, slot, 4) and the last two axes but one are pooled."""
        s = t.sum(axis=(-3, -2)).astype(float)
        return s[..., 2] / s[..., 3] - s[..., 0] / s[..., 1]

    direction: dict[str, Any] = {"statistic": "fraction in the direction B_to_A minus fraction in the direction A_to_B, counts pooled as in the stop rule",
                                 "exchange_test": "within each slot the two directions are exchanged with probability one half, slots independent; 20,000 exchanges; two-sided share at or beyond the observed split"}
    noise_groups: dict[str, np.ndarray] = {nm: np.asarray([ix[q] for q in parents if noise_of[q] == nm]) for nm in (S.WHITE, S.CORR)}
    for p in S.PITCHES:
        for name, cells, want, verdict in (("cells0and2_support", (0, 2), "CORRECT", "SUPPORT"), ("cell3_veto", (3,), "WRONG", "CONTRADICT"), ("cell0_support", (0,), "CORRECT", "SUPPORT"), ("cell2_support", (2,), "CORRECT", "SUPPORT")):
            for tag, col in (("x13c", X13), ("reference", REF)):
                t = slot_table(p, cells, want, verdict, col)
                obs = float(split(t))
                sw = rng.random((RESAMPLES, *t.shape[:2])) < 0.5
                tx = np.where(sw[..., None], t[None, ..., [2, 3, 0, 1]], t[None, ...])
                null16 = split(tx)
                # 48 new parents: 24 of each noise model drawn from the 8 seen (Dirichlet weights), as observed and with the directions exchanged
                pick = np.zeros((RESAMPLES, NEW_PER_SEEN * P), dtype=np.int64)
                c0 = 0
                for g in noise_groups.values():
                    pr = rng.dirichlet(np.ones(len(g)), size=RESAMPLES)
                    cum = np.cumsum(pr, axis=1)
                    u = rng.random((RESAMPLES, NEW_PER_SEEN * len(g)))
                    which = np.minimum((u[:, :, None] > cum[:, None, :]).sum(axis=2), len(g) - 1)
                    pick[:, c0:c0 + NEW_PER_SEEN * len(g)] = g[which]
                    c0 += NEW_PER_SEEN * len(g)
                t48 = t[pick]                                    # resample x 48 x slot x 4
                as_seen = split(t48)
                sw48 = rng.random(t48.shape[:3]) < 0.5
                null48 = split(np.where(sw48[..., None], t48[..., [2, 3, 0, 1]], t48))
                direction[f"{tag}|{name}|{p}"] = {
                    "seen_on_the_16_parents": {"A_to_B": [int(t[..., 0].sum()), int(t[..., 1].sum())], "B_to_A": [int(t[..., 2].sum()), int(t[..., 3].sum())], "split": round(obs, 4)},
                    "exchange_test_on_the_16_parents": {"two_sided_share": round(float(np.mean(np.abs(null16) >= abs(obs) - 1e-12)), 4), "null_split_percentiles_2.5_5_50_95_97.5": [round(float(x), 4) for x in np.percentile(null16, (2.5, 5, 50, 95, 97.5))]},
                    "split_on_48_new_parents_if_the_seen_split_is_real_percentiles_5_50_95": [round(float(x), 4) for x in np.percentile(as_seen, (5, 50, 95))],
                    "split_on_48_new_parents_if_there_is_no_direction_effect_percentiles_5_50_95": [round(float(x), 4) for x in np.percentile(null48, (5, 50, 95))]}
    obs_all = [abs(direction[f"x13c|{n}|{p}"]["seen_on_the_16_parents"]["split"]) for p in S.PITCHES for n in ("cells0and2_support", "cell3_veto")]
    direction["tables_looked_at_for_x13c"] = {"number": len(obs_all), "note": "two pitches and the two figures of the stop rule (cells 0 and 2 are also listed apart); the split at 8.640 um was found after the stage among many splits (six factors, family, "
                                              "direction, noise model, two pitches), so a two-sided share of 0.05 in one table is weak evidence by itself; what the unseen parents show is the test"}
    direction["how_the_two_directions_differ_in_the_builder"] = ("B_to_A is built from the volume reversed along the normal, and in the cells with unequal grids (2 and 3, factor 1.08) the coarser chart is the source in B_to_A and the destination in A_to_B; "
                                                                 "cell 0 has equal grids, so a split in cell 0 cannot come from the grid ratio")

    doc = {"what": "Note 015, before the Stage 3b freeze: a forecast for the 48 unseen parents from the 16 seen parents of Stage 3a. Seen rows only; no world built; nothing here is a result.",
           "written_utc": S.utc(), "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "stage_3a_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv"), "stage_3a_units_sha256": S.file_sha(N13 / "n13_stage3a_units.json"),
           "resamples": RESAMPLES, "seed_for_the_stand_in_draws": SEED, "new_parents_per_seen_parent": NEW_PER_SEEN,
           "it_cannot_say": "anything about S1 for x13c: no false decision of x13c has been seen, so no resample holds one. The freeze states that probability from the margins instead.",
           "seen_on_the_16_parents": {"fractions": seen_f, "counts": seen_c, "parents_with_a_false_decision_by_layer": seen_parents_with},
           "forecasts": forecasts, "ranges_5_to_95_wider_of_the_two_stratifications_dirichlet": ranges, "count_ranges_5_to_95_on_the_48_new_parents": count_ranges,
           "ranges_2.5_to_97.5_wider_of_the_two_stratifications_dirichlet": ranges_wide, "count_ranges_2.5_to_97.5_on_the_48_new_parents": count_ranges_wide,
           "why_the_wider_ranges": ("a resampling of 8 seen parents for each noise model understates the spread of a new sample by about a fifth (seven degrees of freedom, and the divisor of the variance); "
                                    "the freeze therefore quotes the 2.5th to 97.5th percentile as its nine-in-ten range"), "direction": direction}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for k, v in forecasts.items():
        for scope in ("the_48_new_parents_alone", "the_64_parents_pooled"):
            print(k, "|", scope, "|", json.dumps(v[scope]["share_of_resamples_in_which"]))
    key = [n for n in names_f if n.startswith(("x13c|support|8", "x13c|support|9", "x13c|veto|8", "x13c|veto|9", "x13c|correlated", "x13c|white", "x13c|cell0_", "x13c|cell2_", "reference|correlated", "retention", "x13c|cell15",
                                               "reference|cell15", "x13c|cell19", "shadow|rec", "realisation", "x13c|share"))]
    for n in key:
        print(f"{n:55s} seen {seen_f[n]}  48: {ranges_wide['the_48_new_parents_alone'][n]}  64: {ranges_wide['the_64_parents_pooled'][n]}")
    for n in names_c:
        print(f"{n:55s} seen {seen_c[n]}  48: {count_ranges_wide[n]}")
    for k, v in direction.items():
        if "|" in k:
            print(k, json.dumps(v))
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
