"""Post hoc tables quoted in NOTE011_RESULTS.md that no battery summary holds (`0.00 CU`; reads CSV files only).

Draws nothing and runs no evaluator.  Everything here was computed AFTER the batteries had run, on their frozen row
tables: descriptions, never bars.  The script exists so that each such number in the results document can be
recomputed from a file in this directory instead of resting on a one-off tabulation.

  Run F (confirmation battery)   the tilted `1.08` geometry by pitch and noise: yield of x11g / x13b / x13c, units of
                                 a pitch with no veto, and why x11g abstains on the wrong proposals.
  Run H (rehearsal)              yield of every layer under the consistent estimate by replicate, pitch and core
                                 cell; the same cell on the 24 seen parents of Run B (replayed in this note with
                                 x13c beside x13b); why x13c removes decisions, by cell group; the lag of the image
                                 pair against the search window.
  Run P (station-pair line)      the intercept by geometry, noise, pitch, family and unit; the shift beside a static
                                 shared field (yield by layer, pitch and noise; coverage of the arm's interval; the
                                 committed evaluator's reasons); a rule on the intercept beside x13c; the arm's
                                 interval on its SUPPORTs under a tilted normal.  (The distance between the arm's
                                 fitted displacement and the intercept is in the battery's own summary, which
                                 applies the sign convention of the fit; it is not recomputed here.)
  Run S (faint family), Part W   where it exists: yield and retention by condition, pitch and world.

False decision (Note 008 Decision 9): a SUPPORT of anything but a CORRECT proposal, or a veto of a CORRECT one.

    python -B -W error::RuntimeWarning n11_posthoc_note_tables.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

HERE = Path(__file__).resolve().parent
OUT = HERE / "n11_posthoc_note_tables.json"
DEC = ("SUPPORT", "CONTRADICT")
LAYERS = ("exp1010", "x11", "x11g", "x13b", "x13c")
RUN_F = "n11_x13c_confirmation_rows.csv"
RUN_H = "n11_rehearsal_x13c_committed_builder_rows.csv"
RUN_B = "n11_seen_worlds_parity_and_x13c_partB_rows.csv"
RUN_P = "n11_pair_line_probe_rows.csv"
RUN_S = "n11_faint_weak_scope_check_partW_rows.csv"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read(name: str) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fl(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def quant(vals: Iterable[float | None], q: float) -> float | None:
    s = sorted(v for v in vals if v is not None)
    if not s:
        return None
    i = q * (len(s) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (i - lo), 4)


def frac(a: int, b: int) -> list[Any]:
    return [a, b, (round(a / b, 4) if b else None)]


def is_false(v: str, t: str) -> bool:
    return (v == "SUPPORT" and t != "CORRECT") or (v == "CONTRADICT" and t == "CORRECT")


def group(rows: list[dict[str, str]], key: Callable[[dict[str, str]], Any]) -> dict[Any, list[dict[str, str]]]:
    g: dict[Any, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return dict(sorted(g.items(), key=lambda kv: str(kv[0])))


# ----------------------------------------------------------------------------------------------------- Run F
def run_f() -> dict[str, Any]:
    rows = [r for r in read(RUN_F) if r["material_class"] == "TRUE_SHIFT" and r["geometry"] == "tilted_partial_overlap"]
    out: dict[str, Any] = {"file": RUN_F, "sha256": sha(HERE / RUN_F), "geometry": "tilted_partial_overlap with the 1.08 chart", "by_pitch": {}}
    for pitch, sub in group(rows, lambda r: r["pitch_um"]).items():
        cor = [r for r in sub if r["truth_class"] == "CORRECT"]
        wr = [r for r in sub if r["truth_class"] == "WRONG"]
        units = {(r["world"], r["family"]) for r in sub}
        with_veto = {(r["world"], r["family"]) for r in wr if r["x13c_verdict"] == "CONTRADICT"}
        blk: dict[str, Any] = {
            "units_at_this_pitch": len(units), "units_with_no_veto_by_x13c": len(units - with_veto),
            "SUPPORT_on_CORRECT": {lay: frac(sum(1 for r in cor if r[f"{lay}_verdict"] == "SUPPORT"), len(cor)) for lay in ("x11g", "x13b", "x13c")},
            "veto_on_WRONG": {lay: frac(sum(1 for r in wr if r[f"{lay}_verdict"] == "CONTRADICT"), len(wr)) for lay in ("x11g", "x13b", "x13c")},
            "x11g_reasons_on_WRONG_rows_it_does_not_veto": dict(Counter(r["x11g_reason"] for r in wr if r["x11g_verdict"] != "CONTRADICT").most_common(6)),
            "by_noise": {},
        }
        for noise, s2 in group(sub, lambda r: r["noise_model"]).items():
            c2 = [r for r in s2 if r["truth_class"] == "CORRECT"]
            w2 = [r for r in s2 if r["truth_class"] == "WRONG"]
            blk["by_noise"][noise] = {"SUPPORT_on_CORRECT_by_x13c": frac(sum(1 for r in c2 if r["x13c_verdict"] == "SUPPORT"), len(c2)),
                                      "veto_on_WRONG_by_x13c": frac(sum(1 for r in w2 if r["x13c_verdict"] == "CONTRADICT"), len(w2)),
                                      "veto_on_WRONG_by_x11g": frac(sum(1 for r in w2 if r["x11g_verdict"] == "CONTRADICT"), len(w2))}
        out["by_pitch"][pitch] = blk
    return out


# ----------------------------------------------------------------------------------------------------- Run H
def _core_yield(rows: list[dict[str, str]]) -> dict[str, Any]:
    """SUPPORT on realised CORRECT of cells 0 and 2, veto on realised WRONG of cell 3, per layer."""
    out: dict[str, Any] = {}
    sets = {"cell0_SUPPORT_on_realised_CORRECT": [r for r in rows if r["cell"] == "0" and r["realized_truth_type"] == "CORRECT"],
            "cell2_SUPPORT_on_realised_CORRECT": [r for r in rows if r["cell"] == "2" and r["realized_truth_type"] == "CORRECT"],
            "cells0and2_SUPPORT_on_realised_CORRECT": [r for r in rows if r["cell"] in ("0", "2") and r["realized_truth_type"] == "CORRECT"],
            "cell3_veto_on_realised_WRONG": [r for r in rows if r["cell"] == "3" and r["realized_truth_type"] == "WRONG"]}
    for name, sub in sets.items():
        want = "CONTRADICT" if "veto" in name else "SUPPORT"
        out[name] = {lay: frac(sum(1 for r in sub if r[f"{lay}_verdict"] == want), len(sub)) for lay in LAYERS}
    c2, c3 = sets["cell2_SUPPORT_on_realised_CORRECT"], sets["cell3_veto_on_realised_WRONG"]
    out["cells2and3_pooled_correct_decisions_over_realised"] = {
        lay: frac(sum(1 for r in c2 if r[f"{lay}_verdict"] == "SUPPORT") + sum(1 for r in c3 if r[f"{lay}_verdict"] == "CONTRADICT"), len(c2) + len(c3)) for lay in LAYERS}
    return out


def run_h() -> dict[str, Any]:
    rows = [r for r in read(RUN_H) if r["noise_mode"] == "NX"]
    out: dict[str, Any] = {"file": RUN_H, "sha256": sha(HERE / RUN_H), "noise_estimate": "consistent (NX)", "core_yield": {}}
    for pitch, sub in group(rows, lambda r: r["pitch_um"]).items():
        out["core_yield"][f"both_replicates|{pitch}"] = _core_yield(sub)
        for ns, s2 in group(sub, lambda r: r["namespace"]).items():
            out["core_yield"][f"{ns}|{pitch}"] = _core_yield(s2)
    # the same cell on the 24 parents of Run B (seen before x13c was designed; replayed in this note)
    seen = [r for r in read(RUN_B) if r["noise_mode"] == "NX"]
    out["run_B_seen_parents_replayed"] = {"file": RUN_B, "sha256": sha(HERE / RUN_B), "core_yield": {p: _core_yield(s) for p, s in group(seen, lambda r: r["pitch_um"]).items()}}
    three: dict[str, Any] = {}
    for pitch in sorted({r["pitch_um"] for r in rows}):
        parts = [("run_B_seen", [r for r in seen if r["pitch_um"] == pitch])] + [(ns, [r for r in rows if r["pitch_um"] == pitch and r["namespace"] == ns]) for ns in sorted({r["namespace"] for r in rows})]
        tot_a = tot_b = 0
        rec: dict[str, Any] = {}
        for name, sub in parts:
            c2 = [r for r in sub if r["cell"] == "2" and r["realized_truth_type"] == "CORRECT"]
            a = sum(1 for r in c2 if r["x13c_verdict"] == "SUPPORT")
            rec[name] = frac(a, len(c2))
            tot_a += a
            tot_b += len(c2)
        rec["all_72_parents"] = frac(tot_a, tot_b)
        three[pitch] = rec
    out["cell2_SUPPORT_by_x13c_on_three_draws_of_24_parents"] = three
    # the committed evaluator's reasons on cell 2, realised CORRECT
    out["cell2_realised_CORRECT_exp1010_reasons"] = {p: dict(Counter(r["exp1010_reason"] for r in s if r["cell"] == "2" and r["realized_truth_type"] == "CORRECT").most_common(8))
                                                     for p, s in group(rows, lambda r: r["pitch_um"]).items()}
    # why x13c removes decisions of x11g, and the lag against the search window
    dec = [r for r in rows if r["x11g_verdict"] in DEC]
    why: dict[str, Any] = {}
    for name, sel in (("cells_2_and_3_unequal_grid", lambda r: r["cell"] in ("2", "3")), ("the_six_equal_grid_cells", lambda r: r["cell"] not in ("2", "3")), ("all_cells", lambda r: True)):
        sub = [r for r in dec if sel(r)]
        gone = [r for r in sub if r["x13c_verdict"] not in DEC]
        on_edge = [r for r in gone if r["lagc_on_search_boundary"] == "True"]
        no_fit = [r for r in gone if r["x13c_reason"].endswith("UNAVAILABLE") and r["lagc_on_search_boundary"] != "True"]
        why[name] = {"decisions_of_x11g": len(sub), "all_correct": not any(is_false(r["x11g_verdict"], r["realized_truth_type"]) for r in sub),
                     "kept_by_x13c": frac(len(sub) - len(gone), len(sub)), "kept_by_x13b": frac(sum(1 for r in sub if r["x13b_verdict"] in DEC), len(sub)),
                     "removed": len(gone), "removed_reasons": dict(Counter(r["x13c_reason"] for r in gone)),
                     "removed_with_the_lag_on_the_edge_of_the_search_window": len(on_edge), "removed_because_a_reduced_run_gave_no_fit": len(no_fit),
                     "removed_with_a_ratio_above_the_limit": sum(1 for r in gone if r["x13c_reason"].endswith("INCONSISTENT_CHART_LAG")),
                     "chart_lag_norm_um": {"median": quant((fl(r["lagc_norm_um"]) for r in sub), 0.5), "q95": quant((fl(r["lagc_norm_um"]) for r in sub), 0.95), "max": quant((fl(r["lagc_norm_um"]) for r in sub), 1.0)}}
    out["why_x13c_removes_decisions_of_x11g"] = why
    out["search_window_um_per_axis"] = {p: round(6 * float(p), 3) for p in sorted({r["pitch_um"] for r in rows})}
    out["kept_by_cell"] = {c: frac(sum(1 for r in s if r["x13c_verdict"] in DEC), len(s)) for c, s in group(dec, lambda r: r["cell"]).items()}
    out["realised_residual_um_by_cell"] = {c: {"median": quant((fl(r["true_median_error_um"]) for r in s), 0.5), "max": quant((fl(r["true_median_error_um"]) for r in s), 1.0)}
                                           for c, s in group(rows, lambda r: r["cell"]).items()}
    return out


def floor_resampling() -> dict[str, Any]:
    """How often would a screen clear the 0.25 floors, if its core cells behaved like the 72 parents of the committed
    builder seen so far (24 of Run B, 48 of Run H)?

    In the committed design a parent holds cells 0 and 2 at one pitch and cell 3 at the other, so the parents fall
    into two groups of 36.  Parents are resampled with replacement, the same number from each group, 20,000 times.
    No world is drawn and no evaluator runs: the resampling picks whole parents out of the two row tables.  The
    generators are Python's `random.Random`; they are not SeedSequences and have nothing to do with any world.
    Post hoc, descriptive, and resting on 72 parents, 24 of which had been seen before x13c was designed (no number
    of x13c was tuned on them).

    Scenarios:
      32 per group   the committed layout at 64 parents (each core cell at one pitch per parent);
      48 per group   version 2 of the paper design, schedule A: every cell at both pitches in every parent, and 48 of
                     the 64 parents belong to a positive family;
      192 per group  version 2, schedule B: 64 parents x 3 positive family blocks.
    The last two treat the two pitches of one parent as independent blocks, which they are not (they would share
    their textures), and take the cellular and band-pass rates for the faint family, which no run supports.
    """
    import random

    lays = ("exp1010", "x11g", "x13c")
    pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name, ns_col in ((RUN_B, None), (RUN_H, "namespace")):
        rows = [r for r in read(name) if r["noise_mode"] == "NX"]
        for _, sub in group(rows, lambda r: ((r[ns_col] if ns_col else "run_B"), r["parent"])).items():
            p02 = {r["pitch_um"] for r in sub if r["cell"] in ("0", "2")}
            p3 = {r["pitch_um"] for r in sub if r["cell"] == "3"}
            assert len(p02) == 1 and len(p3) == 1 and p02 != p3, "a parent of the committed design holds cells 0 and 2 at one pitch and cell 3 at the other"
            rec: dict[str, Any] = {"pitch_of_cell_3": next(iter(p3))}
            for lay in lays:
                c0 = [r for r in sub if r["cell"] == "0" and r["realized_truth_type"] == "CORRECT"]
                c2 = [r for r in sub if r["cell"] == "2" and r["realized_truth_type"] == "CORRECT"]
                c3 = [r for r in sub if r["cell"] == "3" and r["realized_truth_type"] == "WRONG"]
                rec[lay] = [sum(1 for r in c0 if r[f"{lay}_verdict"] == "SUPPORT"), len(c0), sum(1 for r in c2 if r[f"{lay}_verdict"] == "SUPPORT"), len(c2),
                            sum(1 for r in c3 if r[f"{lay}_verdict"] == "CONTRADICT"), len(c3)]
            pool[next(iter(p02))].append(rec)
    groups = sorted(pool)
    assert len(groups) == 2
    other = {groups[0]: groups[1], groups[1]: groups[0]}
    assert all(x["pitch_of_cell_3"] == other[g] for g in groups for x in pool[g])
    out: dict[str, Any] = {"parents_in_the_pool_by_pitch_of_cells_0_and_2": {p: len(v) for p, v in sorted(pool.items())}, "resamples": 20000, "floor": 0.25,
                           "generator": "random.Random(11) for the first scenario, 12 and 13 for the others; resamples whole parents of seen row tables; not a SeedSequence, no world drawn",
                           "labels": "every fraction is labelled by the pitch of its own rows; the cell 3 rows at one pitch come from the parents whose cells 0 and 2 sit at the other",
                           "pooled_over_the_pool": {}, "scenarios": {}}
    for lay in lays:
        out["pooled_over_the_pool"][lay] = {p: {"cells0and2_SUPPORT_on_realised_CORRECT": frac(sum(x[lay][0] + x[lay][2] for x in pool[p]), sum(x[lay][1] + x[lay][3] for x in pool[p])),
                                                "cell2_SUPPORT_on_realised_CORRECT": frac(sum(x[lay][2] for x in pool[p]), sum(x[lay][3] for x in pool[p])),
                                                "cell3_veto_on_realised_WRONG": frac(sum(x[lay][4] for x in pool[other[p]]), sum(x[lay][5] for x in pool[other[p]]))} for p in groups}
    n_rep = 20000
    for label, n_per_group, seed in (("committed_layout_64_parents__32_per_group", 32, 11), ("paper_design_v2_schedule_A__48_blocks_per_pitch", 48, 12),
                                     ("paper_design_v2_schedule_B__192_blocks_per_pitch", 192, 13)):
        rng = random.Random(seed)
        counts = {lay: Counter() for lay in lays}
        for _ in range(n_rep):
            draw = {p: [pool[p][rng.randrange(len(pool[p]))] for _ in range(n_per_group)] for p in groups}
            for lay in counts:
                ok02, ok2, ok3 = {}, {}, {}
                for p in groups:
                    a = sum(x[lay][0] + x[lay][2] for x in draw[p])
                    b = sum(x[lay][1] + x[lay][3] for x in draw[p])
                    ok02[p] = b > 0 and a / b >= 0.25
                    a2 = sum(x[lay][2] for x in draw[p])
                    b2 = sum(x[lay][3] for x in draw[p])
                    ok2[p] = b2 > 0 and a2 / b2 >= 0.25
                    a3 = sum(x[lay][4] for x in draw[p])
                    b3 = sum(x[lay][5] for x in draw[p])
                    ok3[other[p]] = b3 > 0 and a3 / b3 >= 0.25
                counts[lay]["cells0and2_pooled_both_pitches"] += all(ok02.values())
                counts[lay]["cell2_alone_both_pitches"] += all(ok2.values())
                counts[lay]["cell3_veto_both_pitches"] += all(ok3.values())
                counts[lay]["cells0and2_pooled_and_cell3_both_pitches"] += all(ok02.values()) and all(ok3.values())
                for p in groups:
                    counts[lay][f"cells0and2_pooled|{p}"] += ok02[p]
                    counts[lay][f"cell2_alone|{p}"] += ok2[p]
                    counts[lay][f"cell3_veto|{p}"] += ok3[p]
        out["scenarios"][label] = {"blocks_drawn_per_group": n_per_group, "share_of_resamples_clearing_the_floor": {lay: {k: round(v / n_rep, 4) for k, v in sorted(c.items())} for lay, c in counts.items()}}
    return out


# ----------------------------------------------------------------------------------------------------- Run P
def _line_block(sd: list[dict[str, str]]) -> dict[str, Any]:
    d = [fl(r["pl_d_norm_um"]) for r in sd]
    e = [fl(r["pl_d_error_um"]) for r in sd]
    e_ok = [v for v in e if v is not None]
    dvx = [fl(r["pl_d_norm_vx"]) for r in sd]
    ts = [fl(r["pl_trend_share"]) for r in sd]
    return {"scene_directions": len(sd), "units": len({(r["world"], r["family"]) for r in sd}),
            "d_um": {"q05": quant(d, 0.05), "median": quant(d, 0.5), "q95": quant(d, 0.95), "max": quant(d, 1.0)},
            "d_error_um": ({"median": quant(e_ok, 0.5), "q95": quant(e_ok, 0.95), "max": quant(e_ok, 1.0)} if e_ok else None),
            "within_3um": (sum(1 for v in e_ok if v <= 3.0) if e_ok else None), "within_5um": (sum(1 for v in e_ok if v <= 5.0) if e_ok else None),
            "d_below_one_voxel": sum(1 for v in dvx if v is not None and v < 1.0), "drift_share_above_0p4": sum(1 for v in ts if v is not None and v > 0.4)}


def run_p() -> dict[str, Any]:
    rows = read(RUN_P)
    out: dict[str, Any] = {"file": RUN_P, "sha256": sha(HERE / RUN_P), "noise_estimate": "consistent (NX)"}
    sd: dict[tuple[str, ...], dict[str, str]] = {}
    for r in rows:
        sd.setdefault((r["world"], r["family"], r["geometry"], r["noise_model"], r["material"], r["direction"]), r)
    scenes = list(sd.values())
    out["scene_directions"] = len(scenes)
    out["pairs_used"] = dict(Counter(r["pl_n_pairs_used"] for r in scenes))
    line: dict[str, Any] = {}
    for cls, sub in group(scenes, lambda r: r["material_class"]).items():
        blk: dict[str, Any] = {"all": _line_block(sub)}
        for name, key in (("by_material", lambda r: r["material"]), ("by_geometry", lambda r: r["geometry"]), ("by_noise", lambda r: r["noise_model"]),
                          ("by_pitch", lambda r: r["pitch_um"]), ("by_family", lambda r: r["family"])):
            blk[name] = {k: _line_block(v) for k, v in group(sub, key).items()}
        line[cls] = blk
    out["the_intercept"] = line
    per_unit: dict[str, Any] = {}
    ts = group([r for r in scenes if r["material_class"] == "TRUE_SHIFT"], lambda r: (r["world"], r["family"]))
    per_unit["true_shift_units_by_scene_directions_within_3um_of_12"] = dict(sorted(Counter(sum(1 for r in v if (fl(r["pl_d_error_um"]) or 9e9) <= 3.0) for v in ts.values()).items()))
    ob = group([r for r in scenes if r["material_class"] == "OBLIQUE_COMMON"], lambda r: (r["world"], r["family"]))
    per_unit["oblique_units_by_scene_directions_below_one_voxel_of_36"] = dict(sorted(Counter(sum(1 for r in v if (fl(r["pl_d_norm_vx"]) or 9e9) < 1.0) for v in ob.values()).items()))
    out["per_unit"] = per_unit

    # the shift beside a static shared field (the paper design's cell 15), and the plain shift beside it
    static: dict[str, Any] = {}
    for mat in ("known_shift_18um", "shift18_beside_static35_var", "shift18_beside_static50_var"):
        sub = [r for r in rows if r["material"] == mat]
        cor = [r for r in sub if r["truth_class"] == "CORRECT"]
        wr = [r for r in sub if r["truth_class"] == "WRONG"]
        blk = {"rows_with_the_true_proposal": len(cor), "rows_with_the_wrong_proposal": len(wr), "layers": {}}
        for lay in LAYERS:
            sup = [r for r in cor if r[f"{lay}_verdict"] == "SUPPORT"]
            cover = [r for r in sup if (fl(r["error_ci_low_um"]) is not None and fl(r["error_ci_high_um"]) is not None and fl(r["error_ci_low_um"]) <= 0.0 <= fl(r["error_ci_high_um"]))]
            blk["layers"][lay] = {
                "SUPPORT_of_the_true_proposal": frac(len(sup), len(cor)),
                "by_pitch": {p: frac(sum(1 for r in s if r[f"{lay}_verdict"] == "SUPPORT"), len(s)) for p, s in group(cor, lambda r: r["pitch_um"]).items()},
                "by_noise": {p: frac(sum(1 for r in s if r[f"{lay}_verdict"] == "SUPPORT"), len(s)) for p, s in group(cor, lambda r: r["noise_model"]).items()},
                "veto_of_the_wrong_proposal": frac(sum(1 for r in wr if r[f"{lay}_verdict"] == "CONTRADICT"), len(wr)),
                # the other reading of "decided and correct": over BOTH proposals of the cell
                "decided_and_correct_over_both_proposals": frac(len(sup) + sum(1 for r in wr if r[f"{lay}_verdict"] == "CONTRADICT"), len(cor) + len(wr)),
                "decided_and_correct_over_both_proposals_by_pitch": {
                    p: frac(sum(1 for r in s if (r["truth_class"] == "CORRECT" and r[f"{lay}_verdict"] == "SUPPORT") or (r["truth_class"] == "WRONG" and r[f"{lay}_verdict"] == "CONTRADICT")), len(s))
                    for p, s in group(cor + wr, lambda r: r["pitch_um"]).items()},
                "false_decision_rows": sum(1 for r in sub if is_false(r[f"{lay}_verdict"], r["truth_class"])),
                "interval_covers_the_designed_residual_on_its_SUPPORTs": frac(len(cover), len(sup)),
                "error_estimate_um_on_its_SUPPORTs": {"q05": quant((fl(r["error_estimate_um"]) for r in sup), 0.05), "median": quant((fl(r["error_estimate_um"]) for r in sup), 0.5), "q95": quant((fl(r["error_estimate_um"]) for r in sup), 0.95)},
            }
        blk["x13c_SUPPORTs_over_those_of_exp1010"] = frac(sum(1 for r in cor if r["x13c_verdict"] == "SUPPORT"), sum(1 for r in cor if r["exp1010_verdict"] == "SUPPORT"))
        right = lambda r, lay: (r["truth_class"] == "CORRECT" and r[f"{lay}_verdict"] == "SUPPORT") or (r["truth_class"] == "WRONG" and r[f"{lay}_verdict"] == "CONTRADICT")  # noqa: E731
        blk["x13c_correct_decisions_over_those_of_exp1010_both_proposals"] = frac(sum(1 for r in cor + wr if right(r, "x13c")), sum(1 for r in cor + wr if right(r, "exp1010")))
        blk["x13c_correct_decisions_over_those_of_exp1010_both_proposals_by_pitch"] = {
            p: frac(sum(1 for r in s if right(r, "x13c")), sum(1 for r in s if right(r, "exp1010"))) for p, s in group(cor + wr, lambda r: r["pitch_um"]).items()}
        blk["SUPPORTs_of_exp1010_removed_by_the_held_out_anchor"] = dict(Counter(r["x11_reason"] for r in cor if r["exp1010_verdict"] == "SUPPORT" and r["x11_verdict"] != "SUPPORT"))
        blk["exp1010_reasons_on_the_wrong_proposal"] = dict(Counter(r["exp1010_reason"] for r in wr).most_common(6))
        static[mat] = blk
    out["beside_a_static_shared_field"] = static
    out["wrong_proposal_rows_beside_static_where_the_interval_straddles"] = sum(
        1 for r in rows if r["material_class"] == "SHIFT_BESIDE_STATIC" and r["truth_class"] == "WRONG" and r["exp1010_reason"] == "ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE")

    # a rule on the intercept, beside x13c, on the decisions of x11g
    rule: dict[str, Any] = {"rule": "keep a decision of x11g only if the intercept is one voxel or more (the counting threshold of the frozen predictions; not a guard, no bar)", "by_class": {}}
    tot = {"correct": 0, "correct_kept_by_rule": 0, "correct_kept_by_x13c": 0, "false": 0, "false_kept_by_rule": 0, "false_kept_by_x13c": 0}
    for cls, sub in group([r for r in rows if r["x11g_verdict"] in DEC], lambda r: r["material_class"]).items():
        bad = [r for r in sub if is_false(r["x11g_verdict"], r["truth_class"])]
        good = [r for r in sub if not is_false(r["x11g_verdict"], r["truth_class"])]
        big = lambda r: (fl(r["pl_d_norm_vx"]) is not None and fl(r["pl_d_norm_vx"]) >= 1.0)  # noqa: E731
        rec = {"decisions_of_x11g": len(sub), "false": len(bad), "units_with_a_false_one": len({(r["world"], r["family"]) for r in bad}),
               "correct_kept_by_the_rule": frac(sum(1 for r in good if big(r)), len(good)), "correct_kept_by_x13c": frac(sum(1 for r in good if r["x13c_verdict"] in DEC), len(good)),
               "false_kept_by_the_rule": frac(sum(1 for r in bad if big(r)), len(bad)), "false_kept_by_x13c": frac(sum(1 for r in bad if r["x13c_verdict"] in DEC), len(bad))}
        rule["by_class"][cls] = rec
        tot["correct"] += len(good)
        tot["correct_kept_by_rule"] += rec["correct_kept_by_the_rule"][0]
        tot["correct_kept_by_x13c"] += rec["correct_kept_by_x13c"][0]
        tot["false"] += len(bad)
        tot["false_kept_by_rule"] += rec["false_kept_by_the_rule"][0]
        tot["false_kept_by_x13c"] += rec["false_kept_by_x13c"][0]
    rule["totals"] = tot
    out["a_rule_on_the_intercept_beside_x13c"] = rule
    til = [r for r in rows if r["material_class"] == "TILTED_TRUE_SHIFT" and r["x11g_verdict"] in DEC]
    out["tilted_decisions_of_x11g"] = {"rows": len(til), "SUPPORT_of_the_true_proposal": sum(1 for r in til if r["x11g_verdict"] == "SUPPORT"), "veto_of_the_wrong_one": sum(1 for r in til if r["x11g_verdict"] == "CONTRADICT"),
                                       "kept_by_x13c": dict(Counter(f"{r['material']}|{r['x13c_verdict']}" for r in til if r["x13c_verdict"] in DEC))}
    # the arm's interval on its SUPPORTs of the true proposal under a tilted normal.  Two readings of the truth:
    #   at the intercept, the proposal at the in-plane shift has residual 0;
    #   between the two surfaces themselves the displacement is that shift plus the shear across the gap between the
    #   sheets, so the same proposal has a residual of slope x gap.  The gap is read from the measured separations of
    #   the station pairs (each pair lies 2 x its outward offset further apart than the surfaces).
    offsets_vx = (1.0, 1.75, 2.5, 3.25)

    def gap_vx(r: dict[str, str]) -> float:
        seps = [float(x) for x in r["pl_sep_vx"].split("|")]
        assert len(seps) == len(offsets_vx), "four station pairs expected"
        return sum(s - 2.0 * o for s, o in zip(seps, offsets_vx)) / len(seps)

    out["gap_between_the_surfaces_vx_by_geometry"] = {g: {"median": quant((gap_vx(r) for r in s), 0.5), "min": quant((gap_vx(r) for r in s), 0.0), "max": quant((gap_vx(r) for r in s), 1.0)}
                                                      for g, s in group(scenes, lambda r: r["geometry"]).items()}
    cov: dict[str, Any] = {}
    for lay in ("exp1010", "x11g"):
        sup = [r for r in rows if r["material_class"] == "TILTED_TRUE_SHIFT" and r["truth_class"] == "CORRECT" and r[f"{lay}_verdict"] == "SUPPORT"]
        have = [r for r in sup if fl(r["error_ci_low_um"]) is not None and fl(r["error_ci_high_um"]) is not None]
        ok0 = [r for r in have if fl(r["error_ci_low_um"]) <= 0.0 <= fl(r["error_ci_high_um"])]
        surf = [float(r["slope_um_per_vx"]) * gap_vx(r) for r in sup]
        ok_s = [r for r in have if fl(r["error_ci_low_um"]) <= float(r["slope_um_per_vx"]) * gap_vx(r) <= fl(r["error_ci_high_um"])]
        over = [fl(r["error_estimate_um"]) - float(r["slope_um_per_vx"]) * gap_vx(r) for r in sup if fl(r["error_estimate_um"]) is not None]
        cov[lay] = {"SUPPORTs_of_the_true_proposal": len(sup), "slopes_um_per_vx": sorted({float(r["slope_um_per_vx"]) for r in sup}),
                    "interval_covers_zero_the_residual_at_the_intercept": len(ok0),
                    "residual_between_the_surfaces_um": {"min": quant(surf, 0.0), "max": quant(surf, 1.0)}, "interval_covers_the_residual_between_the_surfaces": len(ok_s),
                    "error_estimate_um": {"min": quant((fl(r["error_estimate_um"]) for r in sup), 0.0), "median": quant((fl(r["error_estimate_um"]) for r in sup), 0.5), "max": quant((fl(r["error_estimate_um"]) for r in sup), 1.0)},
                    "error_estimate_minus_the_residual_between_the_surfaces_um": {"min": quant(over, 0.0), "median": quant(over, 0.5), "max": quant(over, 1.0)},
                    "interval_low_end_um": {"min": quant((fl(r["error_ci_low_um"]) for r in sup), 0.0), "median": quant((fl(r["error_ci_low_um"]) for r in sup), 0.5)}}
    out["interval_on_SUPPORTs_under_a_tilted_normal"] = cov
    return out


# ----------------------------------------------------------------------------------------------------- Run S
def gate_forms() -> dict[str, Any]:
    """Decision 16 fixes the gate on the inverse-map median and asks for the forward form beside it.  How often the two
    put a row on different sides of one voxel, on the rows where the layer before the gate (x11) decides."""
    out: dict[str, Any] = {"gate": "abstain when the statistic is under 1.00 voxel", "canonical": "d_inv_med_norm_um (equal to d_gate_um on every row that has both)", "telemetry": "d_fwd_med_norm_um"}
    for label, name in (("run_F", RUN_F), ("run_H_mode_NX", RUN_H), ("run_P", RUN_P)):
        rows = read(name)
        if "noise_mode" in rows[0]:
            rows = [r for r in rows if r["noise_mode"] == "NX"]
        have = [r for r in rows if fl(r["d_inv_med_norm_um"]) is not None and fl(r["d_fwd_med_norm_um"]) is not None]
        assert all(fl(r["d_gate_um"]) is None or fl(r["d_gate_um"]) == fl(r["d_inv_med_norm_um"]) for r in have), "the gate statistic is the inverse-map median"
        dec = [r for r in have if r["x11_verdict"] in DEC]

        def sides(s: list[dict[str, str]]) -> dict[str, Any]:
            a = [r for r in s if fl(r["d_inv_med_norm_um"]) < float(r["pitch_um"]) <= fl(r["d_fwd_med_norm_um"])]
            b = [r for r in s if fl(r["d_fwd_med_norm_um"]) < float(r["pitch_um"]) <= fl(r["d_inv_med_norm_um"])]
            return {"rows": len(s), "inverse_gates_and_forward_would_not": len(a), "forward_would_gate_and_inverse_does_not": len(b),
                    "of_the_latter_false_decisions_of_x11g": sum(1 for r in b if is_false(r["x11g_verdict"], r["truth_class"] if "truth_class" in r else r["realized_truth_type"]))}

        diff = [abs(fl(r["d_inv_med_norm_um"]) - fl(r["d_fwd_med_norm_um"])) for r in have]
        out[label] = {"rows_with_both_forms": len(have), "abs_difference_um": {"median": quant(diff, 0.5), "q95": quant(diff, 0.95), "max": quant(diff, 1.0)},
                      "all_rows": sides(have), "rows_where_x11_decides": sides(dec)}
    return out


def run_s() -> dict[str, Any] | str:
    if not (HERE / RUN_S).exists():
        return f"{RUN_S} does not exist"
    rows = read(RUN_S)
    out: dict[str, Any] = {"file": RUN_S, "sha256": sha(HERE / RUN_S), "columns_used": ["condition", "noise_mode", "pitch_um", "truth_class", "world"], "by_condition_and_noise_estimate": {}}
    for (cond, mode), sub in group(rows, lambda r: (r["condition"], r["noise_mode"])).items():
        cor = [r for r in sub if r["truth_class"] == "CORRECT"]
        wr = [r for r in sub if r["truth_class"] == "WRONG"]
        nc = [r for r in sub if r["truth_class"] == "NO_CORRESPONDENCE"]
        blk: dict[str, Any] = {"rows": len(sub), "CORRECT": len(cor), "WRONG": len(wr), "NO_CORRESPONDENCE": len(nc), "other_truth_classes": dict(Counter(r["truth_class"] for r in sub if r["truth_class"] not in ("CORRECT", "WRONG", "NO_CORRESPONDENCE"))), "layers": {}}
        for lay in LAYERS:
            bad = [r for r in sub if is_false(r[f"{lay}_verdict"], r["truth_class"])]
            blk["layers"][lay] = {
                "signed": sum(1 for r in sub if r[f"{lay}_verdict"] in DEC), "false_decision_rows": len(bad), "worlds_with_a_false_decision": len({r["world"] for r in bad}),
                "SUPPORT_on_CORRECT": frac(sum(1 for r in cor if r[f"{lay}_verdict"] == "SUPPORT"), len(cor)), "veto_on_WRONG": frac(sum(1 for r in wr if r[f"{lay}_verdict"] == "CONTRADICT"), len(wr)),
                "by_pitch": {p: {"SUPPORT_on_CORRECT": frac(sum(1 for r in s if r["truth_class"] == "CORRECT" and r[f"{lay}_verdict"] == "SUPPORT"), sum(1 for r in s if r["truth_class"] == "CORRECT")),
                                 "veto_on_WRONG": frac(sum(1 for r in s if r["truth_class"] == "WRONG" and r[f"{lay}_verdict"] == "CONTRADICT"), sum(1 for r in s if r["truth_class"] == "WRONG"))}
                             for p, s in group(sub, lambda r: r["pitch_um"]).items()},
                "signed_on_NO_CORRESPONDENCE": sum(1 for r in nc if r[f"{lay}_verdict"] in DEC),
            }
        d11 = [r for r in sub if r["x11g_verdict"] in DEC]
        blk["x13c_keeps_of_the_decisions_of_x11g"] = frac(sum(1 for r in d11 if r["x13c_verdict"] in DEC), len(d11))
        blk["x13c_reasons_on_removed"] = dict(Counter(r["x13c_reason"] for r in d11 if r["x13c_verdict"] not in DEC))
        blk["x13c_keeps_by_world"] = {w: frac(sum(1 for r in s if r["x13c_verdict"] in DEC), len(s)) for w, s in group(d11, lambda r: r["world"]).items()}
        big = []
        for r in d11:
            a, b = fl(r.get("drop1_lagc_ratio")), fl(r.get("drop2_lagc_ratio"))
            if a is not None and b is not None:
                big.append(max(a, b))
        blk["larger_chart_lag_ratio_on_the_decisions_of_x11g"] = {"n": len(big), "median": quant(big, 0.5), "q90": quant(big, 0.9), "q95": quant(big, 0.95), "max": quant(big, 1.0), "above_0p25": sum(1 for v in big if v > 0.25)}
        out["by_condition_and_noise_estimate"][f"{cond}|{mode}"] = blk
    return out


# ------------------------------------------------------------------- how the lag test removes a decision of x11g
NOTE009 = HERE.parent / "round10_11_note009"
RUN_E = "n9_span_guard_v2_confirmation_rows.csv"
PROBE_T = "n9_tilted_normal_probe_rows.csv"
LIMIT = 0.25
KINDS = ("kept", "removed_a_formed_ratio_over_the_limit", "removed_one_ratio_formed_and_it_is_under_the_limit", "removed_no_ratio_formed")


def _decision_class(v: str, t: str) -> str:
    if is_false(v, t):
        return "false"
    if (v == "SUPPORT" and t == "CORRECT") or (v == "CONTRADICT" and t == "WRONG"):
        return "correct"
    return "veto_where_no_class_is_scored"


def _removal_kind(r: dict[str, str], guard: str, c1: str, c2: str) -> str:
    if r[f"{guard}_verdict"] in DEC:
        return KINDS[0]
    formed = [v for v in (fl(r.get(c1)), fl(r.get(c2))) if v is not None]
    if any(v > LIMIT for v in formed):
        return KINDS[1]
    if len(formed) == 1:
        return KINDS[2]
    if not formed:
        return KINDS[3]
    raise AssertionError("a decision was removed with both ratios formed and neither over the limit")


def _split(rows: list[dict[str, str]], truth: str, guard: str, c1: str, c2: str) -> dict[str, Any]:
    """The decisions of x11g in `rows`, by class of decision and by what the lag test did with them."""
    dec = [r for r in rows if r["x11g_verdict"] in DEC]
    out: dict[str, Any] = {"decisions_of_x11g": len(dec)}
    for cls in ("correct", "false", "veto_where_no_class_is_scored"):
        sub = [r for r in dec if _decision_class(r["x11g_verdict"], r[truth]) == cls]
        kinds = Counter(_removal_kind(r, guard, c1, c2) for r in sub)
        blk: dict[str, Any] = {"n": len(sub), **{k: kinds.get(k, 0) for k in KINDS}}
        if cls == "correct" and sub:
            blk["share_kept"] = round(kinds.get(KINDS[0], 0) / len(sub), 4)
            blk["share_kept_if_one_formed_ratio_under_the_limit_were_enough"] = round((kinds.get(KINDS[0], 0) + kinds.get(KINDS[2], 0)) / len(sub), 4)
            reasons: Counter[str] = Counter()
            for r in sub:
                if _removal_kind(r, guard, c1, c2) in KINDS[2:]:
                    for c in (c1, c2):
                        why = r.get(c.replace("_ratio", "_why_unavailable"))
                        if fl(r.get(c)) is None and why is not None:
                            reasons[why.split(": ")[-1] if why else "no reason recorded"] += 1
            if reasons:
                blk["why_a_ratio_was_not_formed__last_clause_of_the_recorded_reason"] = dict(reasons.most_common())
        if cls == "false" and sub:
            both, one = [], []
            for r in sub:
                formed = [v for v in (fl(r.get(c1)), fl(r.get(c2))) if v is not None]
                (both if len(formed) == 2 else one if len(formed) == 1 else []).append(max(formed) if formed else None)
            blk["with_both_ratios_formed"] = {"n": len(both), "smallest_of_the_larger_ratio": quant(both, 0.0)}
            blk["with_one_ratio_formed"] = {"n": len(one), "smallest_ratio": quant(one, 0.0)}
            blk["a_rule_asking_for_one_formed_ratio_would_let_through"] = kinds.get(KINDS[0], 0) + kinds.get(KINDS[2], 0)
        out[cls] = blk
    return out


def how_the_lag_test_removes() -> dict[str, Any]:
    """Post hoc.  Every decision of x11g that the lag test removed, by whether a ratio was over the limit or a ratio could not be formed.

    Runs F, P, H and S are this note's tables (the chart lag, layer x13c).  Run E and Probe T are frozen tables of
    Note 009, read and never written (the index lag, layer x13b; one sampling grid, where the two lags are the same).
    """
    lagc = ("drop1_lagc_ratio", "drop2_lagc_ratio")
    lagi = ("drop1_lag_ratio", "drop2_lag_ratio")
    f, p, h, s = read(RUN_F), read(RUN_P), read(RUN_H), read(RUN_S)
    csv.field_size_limit(2**31 - 1)
    with open(NOTE009 / RUN_E, encoding="utf-8", newline="") as fh:
        e = list(csv.DictReader(fh))
    with open(NOTE009 / PROBE_T, encoding="utf-8", newline="") as fh:
        t = list(csv.DictReader(fh))
    out: dict[str, Any] = {
        "what": ("post hoc: the decisions of x11g and what the lag test did with each; 'kept' means the guarded layer returns a signed verdict; the three ways of removal are exclusive, "
                 "and a row with a formed ratio over the limit is counted there whether or not the other ratio was formed"),
        "limit": LIMIT, "kinds": list(KINDS),
        "frozen_tables_of_note_009_read_only": {RUN_E: sha(NOTE009 / RUN_E), PROBE_T: sha(NOTE009 / PROBE_T)},
        "noise_estimates_in_each_table": {"run_F": sorted({r["noise_mode"] for r in f}), "run_P": sorted({r["noise_mode"] for r in p}), "run_H": sorted({r["noise_mode"] for r in h}),
                                          "run_S": sorted({r["noise_mode"] for r in s}), "run_E": sorted({r["noise_mode"] for r in e}), "probe_T": sorted({r["noise_mode"] for r in t})},
    }
    out["run_F"] = {"all": _split(f, "truth_class", "x13c", *lagc),
                    "by_noise_model": {k: _split(v, "truth_class", "x13c", *lagc) for k, v in group(f, lambda r: r["noise_model"]).items()},
                    "by_geometry": {k: _split(v, "truth_class", "x13c", *lagc) for k, v in group(f, lambda r: r["geometry"]).items()},
                    "by_material_class": {k: _split(v, "truth_class", "x13c", *lagc) for k, v in group(f, lambda r: r["material_class"]).items()},
                    "cellular_family_under_correlated_noise": _split([r for r in f if r["family"] == "F3_voronoi_cellular" and r["noise_model"] != "white"], "truth_class", "x13c", *lagc),
                    "noise_models": sorted({r["noise_model"] for r in f}), "families": sorted({r["family"] for r in f})}
    out["run_P"] = {"all": _split(p, "truth_class", "x13c", *lagc),
                    "by_material_class": {k: _split(v, "truth_class", "x13c", *lagc) for k, v in group(p, lambda r: r["material_class"]).items()},
                    "beside_a_static_field_by_share": {k: _split(v, "truth_class", "x13c", *lagc) for k, v in group([r for r in p if r["material_class"] == "SHIFT_BESIDE_STATIC"], lambda r: r["static_variance_share"]).items()}}
    out["run_H"] = {m: {"all_cells": _split(v, "realized_truth_type", "x13c", *lagc), "cells_2_and_3": _split([r for r in v if r["cell"] in ("2", "3")], "realized_truth_type", "x13c", *lagc)}
                    for m, v in group(h, lambda r: r["noise_mode"]).items()}
    out["run_S_part_W"] = {f"{c}|{m}": _split(v, "truth_class", "x13c", *lagc) for (c, m), v in group(s, lambda r: (r["condition"], r["noise_mode"])).items()}
    out["run_E_of_note_009"] = _split(e, "truth_class", "x13b", *lagi)
    out["probe_T_of_note_009"] = _split(t, "truth_class", "x13b", *lagi)
    blocks = {"run_E_of_note_009": [out["run_E_of_note_009"]], "probe_T_of_note_009": [out["probe_T_of_note_009"]], "run_F": [out["run_F"]["all"]], "run_P": [out["run_P"]["all"]],
              "run_H": [b["all_cells"] for b in out["run_H"].values()], "run_S_part_W": list(out["run_S_part_W"].values())}
    tot: dict[str, Any] = {}
    for name, bl in blocks.items():
        tot[name] = {"false_decisions_of_x11g": sum(b["false"]["n"] for b in bl), "removed_by_a_formed_ratio_over_the_limit": sum(b["false"][KINDS[1]] for b in bl),
                     "kept_by_the_guarded_layer": sum(b["false"][KINDS[0]] for b in bl), "removed_only_because_a_ratio_was_not_formed": sum(b["false"][KINDS[2]] + b["false"][KINDS[3]] for b in bl),
                     "of_the_false_ones_with_one_ratio_formed": sum(b["false"].get("with_one_ratio_formed", {}).get("n", 0) for b in bl),
                     "correct_decisions_a_one_formed_ratio_rule_would_give_back": sum(b["correct"][KINDS[2]] for b in bl),
                     "vetoes_without_a_scored_class_it_would_give_back": sum(b["veto_where_no_class_is_scored"][KINDS[2]] for b in bl)}
    out["totals_by_run"] = tot
    out["totals"] = {k: sum(v[k] for v in tot.values()) for k in next(iter(tot.values()))}
    return out


def main() -> int:
    doc: dict[str, Any] = {"what": "post hoc tables quoted in NOTE011_RESULTS.md that no battery summary holds; descriptions, never bars; nothing drawn, no evaluator run",
                           "false_decision": "a SUPPORT of anything but a CORRECT proposal, or a veto of a CORRECT one (Note 008 Decision 9)",
                           "run_F": run_f(), "run_H": run_h(), "floors_on_resampled_parents_of_the_committed_builder": floor_resampling(), "run_P": run_p(), "the_two_forms_of_the_gate_statistic": gate_forms(), "run_S_part_W": run_s(),
                           "how_the_lag_test_removes_a_decision_of_x11g": how_the_lag_test_removes()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    hw = doc["how_the_lag_test_removes_a_decision_of_x11g"]
    for name, blk in hw["totals_by_run"].items():
        print("removal", name, json.dumps(blk))
    print("removal totals", json.dumps(hw["totals"]))
    f, h, p = doc["run_F"], doc["run_H"], doc["run_P"]
    for pitch, blk in f["by_pitch"].items():
        print("F tilted 1.08", pitch, "SUPPORT", blk["SUPPORT_on_CORRECT"], "veto", blk["veto_on_WRONG"], "units without a veto", blk["units_with_no_veto_by_x13c"], "of", blk["units_at_this_pitch"])
        for n, b in blk["by_noise"].items():
            print("     ", n, b)
    for k, v in h["core_yield"].items():
        print("H", k, {n: b["x13c"] for n, b in v.items()})
    print("H three draws", json.dumps(h["cell2_SUPPORT_by_x13c_on_three_draws_of_24_parents"]))
    for k, v in h["why_x13c_removes_decisions_of_x11g"].items():
        print("H why", k, json.dumps(v))
    print("H window", h["search_window_um_per_axis"], "kept by cell", json.dumps(h["kept_by_cell"]))
    rs = doc["floors_on_resampled_parents_of_the_committed_builder"]
    print("resampling pool", rs["parents_in_the_pool_by_pitch_of_cells_0_and_2"])
    for lay, blk in rs["pooled_over_the_pool"].items():
        print("   pooled", lay, json.dumps(blk))
    for label, sc in rs["scenarios"].items():
        for lay, blk in sc["share_of_resamples_clearing_the_floor"].items():
            print("   clears", label, lay, json.dumps(blk))
    for cls, blk in p["the_intercept"].items():
        print("P line", cls, json.dumps(blk["all"]))
    print("P per unit", json.dumps(p["per_unit"]))
    for mat, blk in p["beside_a_static_shared_field"].items():
        print("P static", mat, {lay: (b["SUPPORT_of_the_true_proposal"], b["interval_covers_the_designed_residual_on_its_SUPPORTs"]) for lay, b in blk["layers"].items()}, "x13c over exp1010", blk["x13c_SUPPORTs_over_those_of_exp1010"])
    print("P rule", json.dumps(p["a_rule_on_the_intercept_beside_x13c"]["totals"]))
    for k, v in doc["the_two_forms_of_the_gate_statistic"].items():
        if isinstance(v, dict):
            print("gate forms", k, json.dumps(v))
    s = doc["run_S_part_W"]
    if isinstance(s, dict):
        for k, blk in s["by_condition_and_noise_estimate"].items():
            print("S", k, {lay: (b["signed"], b["false_decision_rows"]) for lay, b in blk["layers"].items()}, "x13c keeps", blk["x13c_keeps_of_the_decisions_of_x11g"])
    else:
        print("S", s)
    print(OUT.name, "sha256", sha(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
