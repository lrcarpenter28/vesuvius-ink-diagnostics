"""Note 015, after Stage 3b was read: the false decisions of `x13c`, looked at from the rows (`0.00 CU`).

WRITTEN AFTER THE STAGE WAS READ.  POST HOC.  Nothing here was fixed before the draw, nothing here is a bar, and
nothing here changes the reading of the stage: `S1` is missed and that stands.  This script reads the row tables of
Stage 3a and Stage 3b.  It builds no world and draws no random number.

What it lays out, so that the failure can be studied without opening 62,720 rows:

  1. every row on which `x13c` or the one-ratio shadow signs a false decision, with the columns of the lag test;
  2. every row of cell 14 on which `x11g` signs in a unit that holds such a row (the unit as a whole);
  3. cell 14 over the 64 parents: where `x11g` signs, by variance share of the oblique structure and by slope, and the
     largest lag ratio formed on each false decision of `x11g`, for Stage 3a and Stage 3b apart;
  4. the station-pair line on cell 14: its slope over the slope the builder put in, and its intercept, by share;
     and how the lag ratio follows that slope;
  5. the rule of `x13c` is one-sided (a ratio passes when it is at or under the limit, however far below zero):
     how many kept decisions hold a ratio under minus the limit;
  6. a sweep of the limit on these seen worlds: what each limit would have signed and what it would have cost.
     The 64 parents are seen worlds for this design.  A limit chosen from this table is fitted to them and would have
     to be confirmed on parents never drawn, under a namespace of its own.
  7. the two directions on the core cells, split by each of the six factors of the schedule in turn (all six, so that
     no factor is picked by its result): cells 0 and 2 SUPPORT and cell 3 veto, for `x13c` and for the reference arm.

    python -B -W error::RuntimeWarning n15_stage3b_s1_posthoc.py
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
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402
import n15_stage3b as B  # noqa: E402
import n15_stage3b_rules as R  # noqa: E402

STEM = "n15_stage3b_s1_posthoc"
X11G, X13, SHADOW, REF = "x11g_verdict", "x13c_verdict", "x13c_oneratio_verdict", "exp1010_psdfb_verdict"
LIMIT = 0.25
SWEEP = (0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.40)
THRESHOLDS = (0.25, 0.30, 0.40, 0.50, 0.60, 0.70)
LAG_COLUMNS = ("lagc_u_um", "lagc_v_um", "lagc_norm_um", "lagc_corr", "lagc_second_corr", "lagc_on_search_boundary", "lagc_minus_fit_um", "drop1_lagc_u_um", "drop1_lagc_v_um", "drop1_lagc_corr", "drop1_lagc_along_rel",
               "drop1_lagc_ratio", "drop1_span_pred", "drop1_w_hat", "drop2_lagc_u_um", "drop2_lagc_v_um", "drop2_lagc_corr", "drop2_lagc_along_rel", "drop2_lagc_ratio", "drop2_span_pred", "drop2_w_hat", "w_hat", "w_lo", "w_hi",
               "error_estimate_um", "error_ci_low_um", "error_ci_high_um", "corr_at_proposal", "corr_peak", "p_out_op_null", "n_eff", "anchor_unexpl_frac", "anchor_odd_corr", "cvq_unexpl_frac", "d_gate_vx", "pl_d_u_um", "pl_d_v_um",
               "pl_d_norm_vx", "pl_g_u_um_per_vx", "pl_g_v_um_per_vx", "pl_g_norm_um_per_vx", "pl_n_pairs_used", "pl_largest_residual_um", "prop_trans_u_um", "prop_trans_v_um", "n_target_px")
IDENT = ("parent_idx", "family", "cell", "pitch_um", "direction", "obs_index_in_slot", "subcase_label", "noise_model", "lattice_position", "fold_sign", "local_rotation_sign", "local_shear_sign", "faint_corner", "geometry",
         "sample_pitch_b_factor", "realized_truth_class", "slope_um_per_vx", "common_variance_share", "entropy_tuple", "surrogate_seed", "volume_sha256_16", "obs_digest")


def q7(v: Sequence[float]) -> Optional[list[float]]:
    return None if len(v) == 0 else [round(float(x), 4) for x in np.quantile(np.asarray(v, dtype=np.float64), [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])]


def ratios_of(r: dict) -> list[float]:
    return [float(x) for x in (r["drop1_lagc_ratio"], r["drop2_lagc_ratio"]) if x is not None]


def largest(r: dict) -> Optional[float]:
    v = ratios_of(r)
    return max(v) if v else None


def right(verdict: Any, truth: str) -> bool:
    return (verdict == "SUPPORT" and truth == "CORRECT") or (verdict == "CONTRADICT" and truth == "WRONG")


def show(r: dict) -> dict[str, Any]:
    return {**{k: r[k] for k in IDENT}, "block": block_of(r["parent_idx"]), **{c: r[c] for c in S.LAYERS}, "x13c_reason": r["x13c_reason"], "x13c_oneratio_reason": r["x13c_oneratio_reason"], **{k: r.get(k) for k in LAG_COLUMNS}}


def block_of(parent: int) -> str:
    return "A" if int(parent) in S.fraction_parents() else B.block_of(parent)


def keeps(r: dict, limit: float, two_sided: bool) -> bool:
    """The rule of `x13c` at another limit: both ratios formed, and each at or under the limit (and, two-sided, at or over minus the limit)."""
    v = (r["drop1_lagc_ratio"], r["drop2_lagc_ratio"])
    if v[0] is None or v[1] is None:
        return False
    return all(float(x) <= limit and (not two_sided or float(x) >= -limit) for x in v)


def verdict_at(r: dict, limit: float, two_sided: bool) -> str:
    return r[X11G] if (r[X11G] in S.DECIDED and keeps(r, limit, two_sided)) else "ABSTAIN"


def fr(k: int, n: int) -> list[Any]:
    return [int(k), int(n), None if n == 0 else round(k / n, 6)]


def yield_block(rows: Sequence[dict], verdict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in S.PITCHES:
        for noise, tag in ((None, ""), (S.CORR, "correlated_")):
            c02 = R.stratum_rows(rows, p, (0, 2), "CORRECT", noise)
            c3 = R.stratum_rows(rows, p, (3,), "WRONG", noise)
            out[f"{tag}support|{p}"] = fr(sum(1 for r in c02 if verdict(r) == "SUPPORT"), len(c02))
            out[f"{tag}veto|{p}"] = fr(sum(1 for r in c3 if verdict(r) == "CONTRADICT"), len(c3))
        c15 = [r for r in rows if r["family"] in S.POSITIVE and R.at(r, p) and r["cell"] == 15 and r["is_true_proposal"] and r["realized_truth_class"] == "CORRECT"]
        out[f"cell15_support|{p}"] = fr(sum(1 for r in c15 if verdict(r) == "SUPPORT"), len(c15))
    for slope in (0.5, 1.0):
        for td in ("along", "across"):
            g = [r for r in rows if r["family"] in S.POSITIVE and r["cell"] == 19 and r["is_true_proposal"] and r["slope_um_per_vx"] == slope and str(r["tilt_direction"]).startswith(td)]
            out[f"cell19|s{slope:g}|{td}"] = fr(sum(1 for r in g if verdict(r) == "SUPPORT"), len(g))
    return out


def main() -> int:
    import gaal_probe_common as G

    G.assert_governed_runtime()
    ud = json.loads((HERE / f"{B.STEM}_units.json").read_text(encoding="utf-8"))
    assert all(S.file_sha(B.rows_path(lab)) == ud["rows_sha256"][lab] for lab in B.BLOCKS)
    rows3b = B.read_rows()
    rows3a = S.read_table(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")
    rows = rows3b + rows3a
    assert len(rows3b) == 47040 and len(rows3a) == 15680 and len({r["parent_idx"] for r in rows}) == 64
    scopes = {"the_48_unseen_parents_alone": rows3b, "the_64_parents_pooled": rows, "block_A_stage_3a": rows3a}

    # the rule recomputed from the two ratio columns equals the verdict columns on every row (a check of this reader)
    assert all(verdict_at(r, LIMIT, False) == r[X13] for r in rows), "the rule recomputed from the ratio columns does not give the x13c column"
    assert all((r[X11G] if (r[X11G] in S.DECIDED and ratios_of(r) and all(x <= LIMIT for x in ratios_of(r))) else "ABSTAIN") == r[SHADOW] for r in rows), "the one-ratio rule recomputed does not give the shadow column"

    # ---- 1 and 2: the false rows and their units
    false_rows = [r for r in rows if S.is_false(r[X13], r["realized_truth_class"]) or S.is_false(r[SHADOW], r["realized_truth_class"])]
    units = sorted({(r["parent_idx"], r["family"], r["pitch_um"]) for r in false_rows})
    unit_blocks = []
    for (p, fam, pitch) in units:
        u = [r for r in rows if r["parent_idx"] == p and r["family"] == fam and R.at(r, pitch)]
        signed = sorted([r for r in u if r["cell"] == 14 and r[X11G] in S.DECIDED], key=lambda r: r["obs_index_in_slot"])
        other_pitch = [r for r in rows if r["parent_idx"] == p and r["family"] == fam and not R.at(r, pitch) and r["cell"] == 14]
        def line_block(sel: Sequence[dict]) -> list[dict[str, Any]]:
            return [{"pitch_um": r["pitch_um"], "direction": r["direction"], "scene": r["subcase_label"].rsplit("_off_", 1)[0], "slope_of_the_line_over_the_slope_built_in": None if r["pl_g_norm_um_per_vx"] is None else round(r["pl_g_norm_um_per_vx"] / r["slope_um_per_vx"], 4),
                     "intercept_vx": r["pl_d_norm_vx"], "pairs_used": r["pl_n_pairs_used"], "largest_residual_um": r["pl_largest_residual_um"]} for r in sorted(sel, key=lambda r: (r["pitch_um"], r["direction"], r["obs_index_in_slot"])) if r["subcase_label"].endswith("_off_0")]
        unit_blocks.append({"parent_idx": p, "block": block_of(p), "family": fam, "pitch_um": pitch, "rows_in_the_unit": len(u), "false_rows_of_x13c": sum(1 for r in u if S.is_false(r[X13], r["realized_truth_class"])),
                            "false_rows_of_the_shadow": sum(1 for r in u if S.is_false(r[SHADOW], r["realized_truth_class"])), "false_rows_of_x11g": sum(1 for r in u if S.is_false(r[X11G], r["realized_truth_class"])),
                            "right_decisions_of_x13c_in_the_unit": sum(1 for r in u if right(r[X13], r["realized_truth_class"])), "verdicts_of_x11g_on_cell_14_by_direction": {d: dict(Counter(r[X11G] for r in u if r["cell"] == 14 and r["direction"] == d)) for d in ("A_to_B", "B_to_A")},
                            "rows_of_cell_14_where_x11g_signs": [show(r) for r in signed], "the_line_in_this_unit": line_block([r for r in u if r["cell"] == 14]), "the_line_at_the_other_pitch_of_the_same_parent_and_family": line_block(other_pitch)})

    # ---- 3: cell 14 where x11g signs
    c14 = [r for r in rows if r["cell"] == 14]
    def cell14_block(sel: Sequence[dict]) -> dict[str, Any]:
        fx = [r for r in sel if S.is_false(r[X11G], r["realized_truth_class"])]
        out: dict[str, Any] = {"rows": len(sel), "signed_by_x11g": sum(1 for r in sel if r[X11G] in S.DECIDED), "false_decisions_of_x11g": len(fx), "of_which_x13c_keeps": sum(1 for r in fx if r[X13] in S.DECIDED),
                               "of_which_the_shadow_keeps": sum(1 for r in fx if r[SHADOW] in S.DECIDED), "by_share_and_slope": {}, "by_share": {}}
        for sh in (0.8, 0.5):
            g = [r for r in fx if r["common_variance_share"] == sh]
            lv = [largest(r) for r in g if largest(r) is not None]
            out["by_share"][str(sh)] = {"rows_of_cell_14": sum(1 for r in sel if r["common_variance_share"] == sh), "false_decisions_of_x11g": len(g), "with_two_ratios": sum(1 for r in g if len(ratios_of(r)) == 2), "with_one_ratio": sum(1 for r in g if len(ratios_of(r)) == 1),
                                        "with_no_ratio": sum(1 for r in g if len(ratios_of(r)) == 0), "x13c_keeps": sum(1 for r in g if r[X13] in S.DECIDED), "the_shadow_keeps": sum(1 for r in g if r[SHADOW] in S.DECIDED),
                                        "largest_formed_ratio_min_p5_q1_median_q3_p95_max": q7(lv), "largest_formed_ratio_at_or_under": {str(t): sum(1 for x in lv if x <= t) for t in THRESHOLDS},
                                        "parents": len({r["parent_idx"] for r in g}), "by_family": dict(Counter(r["family"].split("_")[0] for r in g)), "by_pitch": dict(Counter(str(r["pitch_um"]) for r in g)),
                                        "by_noise_model": dict(Counter(r["noise_model"] for r in g)), "by_direction": dict(Counter(r["direction"] for r in g)), "by_lattice_position": dict(Counter(r["lattice_position"] for r in g))}
            for s in (0.5, 1.0, 2.0, 3.0):
                gs = [r for r in g if r["slope_um_per_vx"] == s]
                lvs = [largest(r) for r in gs if largest(r) is not None]
                out["by_share_and_slope"][f"share {sh}|slope {s:g}"] = {"false_decisions_of_x11g": len(gs), "x13c_keeps": sum(1 for r in gs if r[X13] in S.DECIDED), "largest_formed_ratio_min_median_max": None if not lvs else [round(min(lvs), 4), round(float(np.median(lvs)), 4), round(max(lvs), 4)],
                                                                        "at_or_under_0.25": sum(1 for x in lvs if x <= 0.25), "at_or_under_0.4": sum(1 for x in lvs if x <= 0.4)}
        return out
    cell14 = {"the_64_parents_pooled": cell14_block(c14), "block_A_stage_3a": cell14_block([r for r in c14 if block_of(r["parent_idx"]) == "A"]), "the_48_unseen_parents_alone": cell14_block([r for r in c14 if block_of(r["parent_idx"]) != "A"])}
    per_unit: dict[tuple, list] = defaultdict(list)
    for r in c14:
        if S.is_false(r[X11G], r["realized_truth_class"]) and largest(r) is not None:
            per_unit[(r["parent_idx"], r["family"], r["pitch_um"], r["direction"])].append(r)
    closest = [{"parent_idx": k[0], "block": block_of(k[0]), "family": k[1], "pitch_um": k[2], "direction": k[3], "noise_model": v[0]["noise_model"], "lattice_position": v[0]["lattice_position"], "false_decisions_of_x11g_with_a_ratio": len(v),
                "smallest_largest_ratio": round(min(largest(r) for r in v), 5), "on": sorted({r["subcase_label"] for r in v if largest(r) == min(largest(x) for x in v)}), "x13c_keeps": sum(1 for r in v if r[X13] in S.DECIDED)}
               for k, v in sorted(per_unit.items(), key=lambda kv: min(largest(r) for r in kv[1]))[:15]]

    # ---- 4: the station-pair line on cell 14 (one row per scene and direction: the proposal at zero)
    def line_stats(sel: Sequence[dict]) -> dict[str, Any]:
        g = [r for r in sel if r["subcase_label"].endswith("_off_0")]
        w = [r for r in g if r["pl_g_norm_um_per_vx"] is not None]
        rel = [r["pl_g_norm_um_per_vx"] / r["slope_um_per_vx"] for r in w]
        return {"scene_directions": len(g), "with_a_line": len(w), "slope_of_the_line_over_the_slope_built_in_min_p5_q1_median_q3_p95_max": q7(rel), "under_0.5": sum(1 for x in rel if x < 0.5), "under_0.6": sum(1 for x in rel if x < 0.6),
                "intercept_vx_min_p5_q1_median_q3_p95_max": q7([r["pl_d_norm_vx"] for r in w]), "intercept_at_or_over_one_voxel": sum(1 for r in w if r["pl_d_norm_vx"] >= 1.0)}
    line = {}
    for fams, tag in ((S.POSITIVE, "cellular_bandpass_faint"), ((S.F5,), "ribbed")):
        for sh in (0.8, 0.5):
            base = [r for r in c14 if r["family"] in fams and r["common_variance_share"] == sh]
            line[f"{tag}|share {sh}"] = {"all": line_stats(base), **{f"pitch {p}": line_stats([r for r in base if R.at(r, p)]) for p in S.PITCHES}, **{nm: line_stats([r for r in base if r["noise_model"] == nm]) for nm in (S.WHITE, S.CORR)},
                                         **{f"slope {s:g}": line_stats([r for r in base if r["slope_um_per_vx"] == s]) for s in (0.5, 1.0, 2.0, 3.0)}}
    pairs = [(r["pl_g_norm_um_per_vx"] / r["slope_um_per_vx"], largest(r)) for r in c14 if S.is_false(r[X11G], r["realized_truth_class"]) and largest(r) is not None and r["pl_g_norm_um_per_vx"] is not None and r["family"] in S.POSITIVE]
    arr = np.asarray(pairs, dtype=np.float64)
    follow = {"rows": int(len(arr)), "what": "false decisions of x11g on cell 14, cellular, band-pass and faint families, with a ratio and a line", "correlation_of_the_relative_slope_of_the_line_with_the_largest_ratio": round(float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]), 4),
              "rows_with_a_relative_slope_under_0.6": int((arr[:, 0] < 0.6).sum()), "of_which_the_largest_ratio_is_at_or_under_0.4": int(((arr[:, 0] < 0.6) & (arr[:, 1] <= 0.4)).sum()),
              "rows_with_a_relative_slope_of_0.6_or_more": int((arr[:, 0] >= 0.6).sum()), "of_which_the_largest_ratio_is_at_or_under_0.4_": int(((arr[:, 0] >= 0.6) & (arr[:, 1] <= 0.4)).sum())}

    # ---- 5: the rule is one-sided
    def side_block(sel: Sequence[dict]) -> dict[str, Any]:
        kept = [r for r in sel if r[X13] in S.DECIDED]
        neg = [r for r in kept if min(ratios_of(r)) < -LIMIT]
        return {"decisions_of_x11g": len(sel), "kept_by_x13c": len(kept), "kept_with_a_ratio_under_minus_the_limit": len(neg), "of_which_right": sum(1 for r in neg if right(r[X13], r["realized_truth_class"])),
                "of_which_false": sum(1 for r in neg if S.is_false(r[X13], r["realized_truth_class"])), "by_cell": dict(Counter(f"cell{r['cell']:02d}" for r in neg)),
                "smallest_ratio_on_a_kept_decision": None if not kept else round(min(min(ratios_of(r)) for r in kept), 5), "ratios_of_kept_decisions_min_p5_q1_median_q3_p95_max": q7([x for r in kept for x in ratios_of(r)]),
                "shadow_keeps_with_one_ratio_only": sum(1 for r in sel if r[SHADOW] in S.DECIDED and len(ratios_of(r)) == 1), "of_which_that_ratio_is_under_minus_the_limit": sum(1 for r in sel if r[SHADOW] in S.DECIDED and len(ratios_of(r)) == 1 and ratios_of(r)[0] < -LIMIT)}
    one_sided = {k: side_block([r for r in v if r[X11G] in S.DECIDED]) for k, v in scopes.items()}

    # ---- 6: the limit, swept on seen worlds
    sweep = {}
    for two_sided in (False, True):
        for lim in SWEEP:
            entry = {}
            for k, v in scopes.items():
                vd = {id(r): verdict_at(r, lim, two_sided) for r in v}
                bad = [r for r in v if S.is_false(vd[id(r)], r["realized_truth_class"])]
                entry[k] = {"signed": sum(1 for r in v if vd[id(r)] in S.DECIDED), "right": sum(1 for r in v if right(vd[id(r)], r["realized_truth_class"])), "false": len(bad), "parents_with_a_false_decision": sorted({r["parent_idx"] for r in bad}),
                            "false_rows": [[r["parent_idx"], r["family"].split("_")[0], r["cell"], r["pitch_um"], r["direction"], r["subcase_label"]] for r in bad][:12], **yield_block(v, lambda r: vd[id(r)])}
            sweep[f"limit {lim:g}|{'two-sided' if two_sided else 'one-sided, as committed'}"] = entry
    same = sweep[f"limit {LIMIT:g}|one-sided, as committed"]
    for k, v in scopes.items():
        assert same[k]["signed"] == sum(1 for r in v if r[X13] in S.DECIDED) and same[k]["false"] == sum(1 for r in v if S.is_false(r[X13], r["realized_truth_class"]))

    # ---- 7: the two directions on the core cells, by each factor of the schedule in turn
    FACTORS = ("lattice_position", "fold_sign", "local_rotation_sign", "local_shear_sign", "noise_model", "faint_corner")
    def dir_cell(sel: Sequence[dict], col: str, want: str) -> dict[str, Any]:
        out = {}
        for d in ("A_to_B", "B_to_A"):
            g = [r for r in sel if r["direction"] == d]
            out[d] = fr(sum(1 for r in g if r[col] == want), len(g))
        a, b = out["A_to_B"], out["B_to_A"]
        out["B_to_A_minus_A_to_B"] = None if (a[2] is None or b[2] is None) else round(b[2] - a[2], 4)
        return out
    def dir_block(sel: Sequence[dict]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for pitch in S.PITCHES:
            for strat, cells, truth, want in (("cells_0_and_2_support", (0, 2), "CORRECT", "SUPPORT"), ("cell_0_support", (0,), "CORRECT", "SUPPORT"), ("cell_2_support", (2,), "CORRECT", "SUPPORT"), ("cell_3_veto", (3,), "WRONG", "CONTRADICT")):
                g = R.stratum_rows(sel, pitch, cells, truth, None)
                out[f"{strat}|{pitch}"] = {"x13c": dir_cell(g, X13, want), "reference": dir_cell(g, REF, want)}
        return out
    direction = {}
    for k, v in scopes.items():
        direction[k] = {"all": dir_block(v)}
        for f in FACTORS:
            levels = sorted({str(r[f]) for r in v})
            assert len(levels) == 2, (f, levels)
            for lv in levels:
                direction[k][f"{f} = {lv}"] = dir_block([r for r in v if str(r[f]) == lv])

    doc = {"what": "Note 015, after Stage 3b was read: the false decisions of x13c looked at from the rows. POST HOC: written after the stage was read; no bar; changes no reading; builds no world; draws nothing.",
           "written_utc": S.utc(), "script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "rows_sha256": ud["rows_sha256"], "stage_3a_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv"),
           "seeds": {"new_entropy": False, "worlds_built": 0}, "limit_of_the_committed_rule": LIMIT,
           "checks_of_this_reader": ["the two-ratio rule recomputed from the ratio columns gives the x13c column on all 62,720 rows", "the one-ratio rule recomputed gives the shadow column on all 62,720 rows",
                                     "the sweep at the committed limit, one-sided, gives the signed and false counts of the x13c column in each set of rows"],
           "false_rows_of_x13c_or_of_the_shadow": [show(r) for r in sorted(false_rows, key=lambda r: (r["parent_idx"], r["family"], r["pitch_um"], r["obs_index_in_slot"]))],
           "units_that_hold_one": unit_blocks, "cell_14_where_x11g_signs": cell14, "units_closest_to_the_limit": closest, "station_pair_line_on_cell_14": line, "the_ratio_follows_the_relative_slope_of_the_line": follow,
           "the_rule_is_one_sided": one_sided, "limit_sweep_on_seen_worlds": {"warning": "the 64 parents are seen worlds; a limit taken from this table is fitted to them and needs parents never drawn before it means anything", "by_limit": sweep},
           "the_two_directions_by_each_factor_of_the_schedule": {"what": "cells 0 and 2 SUPPORT of realised CORRECT and cell 3 veto of realised WRONG, cellular, band-pass and faint families, by direction; first on all rows of the set, then on each level of each of the six factors in turn. "
                                                                         "Each entry is [count, of, fraction]. Read after the fact; twelve splits are shown so that none is picked by its result.", "factors": list(FACTORS), "by_set": direction}}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    print("false rows of x13c or of the shadow:", len(false_rows), "| units:", [(u["parent_idx"], u["family"].split("_")[0], u["pitch_um"], u["false_rows_of_x13c"], u["false_rows_of_the_shadow"]) for u in unit_blocks])
    for k, v in cell14.items():
        print(k, "| false x11g on cell 14:", v["false_decisions_of_x11g"], "| x13c keeps", v["of_which_x13c_keeps"], "| shadow keeps", v["of_which_the_shadow_keeps"], "|", {sh: (b["false_decisions_of_x11g"], b["largest_formed_ratio_min_p5_q1_median_q3_p95_max"]) for sh, b in v["by_share"].items()})
    print("one-sided:", json.dumps(one_sided["the_64_parents_pooled"]))
    for name, e in sweep.items():
        p = e["the_64_parents_pooled"]
        print(f"{name:42s} signed {p['signed']:5d} right {p['right']:5d} false {p['false']} parents {p['parents_with_a_false_decision']} | 8.64 {p['support|8.64'][2]:.3f} {p['veto|8.64'][2]:.3f} | 9.362 {p['support|9.362'][2]:.3f} {p['veto|9.362'][2]:.3f} | corr 9.362 {p['correlated_support|9.362'][2]:.3f} {p['correlated_veto|9.362'][2]:.3f}")
    for k in ("the_48_unseen_parents_alone", "the_64_parents_pooled"):
        for name, blk in direction[k].items():
            print(f"direction | {k[:14]} | {name[:44]:44s} | " + " | ".join(f"{key.split('|')[0][:7]}{key.split('|')[1]} x13c {blk[key]['x13c']['B_to_A_minus_A_to_B']:+.3f} ref {blk[key]['reference']['B_to_A_minus_A_to_B']:+.3f}" for key in blk if key.startswith(("cells_0_and_2", "cell_3"))))
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
