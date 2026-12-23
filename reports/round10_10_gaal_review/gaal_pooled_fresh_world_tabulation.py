"""Pooled tabulation over the fresh-world flat batteries (reads this directory's row CSVs only; no simulation).

Inputs (all `exp1010_m3_physical_anchor_shadow` rows, audit root `1069600`, stand-in textures):
  probe01_blockR_rows.csv   committed materials replicated on fresh worlds 0-7
  probe06_..._rows.csv      the three no-correspondence materials on fresh worlds 8-23
  probe01_blockT_rows.csv   genuine known-shift sweep (true decisions only; used for the cost side)
  probe01_blockS_rows.csv   oblique common field (no-correspondence; used for the anchor-leak side)

Questions:
  1. Pooled false-decision rate of `exp1010` on no-correspondence material, per independent unit
     (unit = world x texture family; each unit has its own entropy stream).
  2. How often the physical anchor reports `CONSISTENT_PHYSICAL_ANCHOR` without a correspondence.
  3. Anchor score distributions for genuine decisions against no-correspondence rows, and what single
     thresholds would trade.
  4. Two bidirectional rules as tabulations only (not tuned, not proposed for adoption without a fresh test):
       RULE_REVERSE_ANCHOR   the opposite direction's anchor must also be CONSISTENT;
       RULE_SAME_VERDICT     the opposite direction must return the same signed verdict.
     The reverse-anchor rule was written down in probe06 BEFORE probe06 ran; Block R is where it was first seen.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict

import numpy as np

import gaal_probe_common as G

RT = G.assert_governed_runtime()
ARM = "exp1010_m3_physical_anchor_shadow"
CONS = "CONSISTENT_PHYSICAL_ANCHOR"
SOURCES = {"R": "probe01_blockR_rows.csv", "P06": "probe06_static_common_amplification_rows.csv", "T": "probe01_blockT_rows.csv", "S": "probe01_blockS_rows.csv"}
GENUINE = ("CORRECT", "WRONG", "EXACT_BOUNDARY_25UM")


def load(tag: str) -> list[dict]:
    with (G.HERE / SOURCES[tag]).open(encoding="utf-8", newline="") as fh:
        out = [dict(r, source=tag) for r in csv.DictReader(fh) if r["method"] == ARM]
    return out


def unit(r: dict) -> tuple:
    return (r["source"], r["world"], r["family"])


def case_key(r: dict) -> tuple:
    return (r["source"], r["world"], r["family"], r["material"], r["offset_label"], r.get("shear_um_per_vx", ""))


def quant(v, ps=(0, 5, 25, 50, 75, 95, 100)) -> dict:
    v = np.asarray([float(x) for x in v], dtype=float)
    return {f"p{p}": round(float(np.percentile(v, p)), 4) for p in ps} if v.size else {}


def main() -> None:
    rows = {k: load(k) for k in SOURCES}
    allr = [r for k in SOURCES for r in rows[k]]
    other = {}
    by_case = defaultdict(dict)
    for r in allr:
        by_case[case_key(r)][r["direction"]] = r
    for r in allr:
        d = by_case[case_key(r)]
        o = d.get("B_to_A" if r["direction"] == "A_to_B" else "A_to_B")
        other[id(r)] = o

    # ---- 1. false decisions on no-correspondence material (blocks R and probe06) --------------------
    nc = [r for r in rows["R"] + rows["P06"] if r["truth_class"] == "NO_CORRESPONDENCE"]
    false_rows = [r for r in nc if r["verdict"] != "ABSTAIN"]
    units_all = sorted({unit(r) for r in nc})
    units_bad = sorted({unit(r) for r in false_rows})
    fam_units = Counter(u[2] for u in units_all)
    fam_bad = Counter(u[2] for u in units_bad)
    pitch_units = Counter(r["pitch_um"] for r in {unit(r): r for r in nc}.values())
    pitch_bad = Counter(r["pitch_um"] for r in {unit(r): r for r in false_rows}.values())
    false_table = [{
        "source": r["source"], "world": r["world"], "family": r["family"], "pitch_um": r["pitch_um"], "material": r["material"],
        "offset_label": r["offset_label"], "direction": r["direction"], "verdict": r["verdict"],
        "error_estimate_um": r["error_estimate_um"], "error_ci_high_um": r["error_ci_high_um"], "nonrigid_orig_ci_high_um": r["nonrigid_orig_ci_high_um"],
        "n_eff": r["n_eff"], "corr_at_proposal": r["corr_at_proposal"],
        "anchor_unexpl_frac": r["anchor_unexpl_frac"], "anchor_odd_corr": r["anchor_odd_corr"], "anchor_det_F": r["anchor_det_F"], "anchor_z_obs_odd": r["anchor_z_obs_odd"],
        "opposite_direction_verdict": (other[id(r)] or {}).get("verdict"), "opposite_direction_reason": (other[id(r)] or {}).get("reason"),
        "opposite_direction_anchor_outcome": (other[id(r)] or {}).get("anchor_outcome"),
        "entropy_tuple": r["entropy_tuple"],
    } for r in false_rows]
    sec1 = {
        "no_correspondence_rows": len(nc),
        "independent_units": len(units_all),
        "false_decision_rows": len(false_rows),
        "units_with_any_false_decision": len(units_bad),
        "unit_rate": round(len(units_bad) / len(units_all), 4),
        "unit_rate_upper95_one_sided_clopper_pearson": round(G.clopper_pearson_upper(len(units_bad), len(units_all)), 4),
        "by_source": {s: {"units": len({unit(r) for r in nc if r["source"] == s}), "units_with_false_decision": len({unit(r) for r in false_rows if r["source"] == s}), "false_rows": sum(1 for r in false_rows if r["source"] == s)} for s in ("R", "P06")},
        "by_family_units": {f: {"units": fam_units[f], "with_false_decision": fam_bad.get(f, 0)} for f in sorted(fam_units)},
        "by_pitch_units": {p: {"units": pitch_units[p], "with_false_decision": pitch_bad.get(p, 0)} for p in sorted(pitch_units)},
        "by_material_rows": {m: {"rows": sum(1 for r in nc if r["material"] == m), "false": sum(1 for r in false_rows if r["material"] == m)} for m in sorted({r["material"] for r in nc})},
        "false_rows": false_table,
        "probability_a_24_parent_zero_event_screen_passes_at_this_unit_rate": round((1.0 - len(units_bad) / len(units_all)) ** 24, 4),
        "caveat": "stand-in texture families, flat worlds, committed material recipes; the committed battery (8 worlds, verifier textures) had 0",
    }

    # ---- 2. anchor CONSISTENT without correspondence -----------------------------------------------
    nc_all = [r for r in rows["R"] + rows["P06"] + rows["S"] if r["truth_class"] == "NO_CORRESPONDENCE"]
    reached = [r for r in nc_all if r["anchor_outcome"]]
    leak = [r for r in reached if r["anchor_outcome"] == CONS]
    sec2 = {
        "rows_that_reached_the_anchor": len(reached),
        "anchor_reported_CONSISTENT": len(leak),
        "fraction": round(len(leak) / max(len(reached), 1), 4),
        "by_source": {s: {"reached": sum(1 for r in reached if r["source"] == s), "consistent": sum(1 for r in leak if r["source"] == s),
                           "units": len({unit(r) for r in nc_all if r["source"] == s}), "units_with_any": len({unit(r) for r in leak if r["source"] == s})} for s in ("R", "P06", "S")},
        "by_material": dict(sorted(Counter(r["material"] for r in leak).items())),
        "what_stopped_them": dict(sorted(Counter(r["reason"] for r in leak).items())),
        "opposite_direction_anchor_among_them": dict(sorted(Counter(((other[id(r)] or {}).get("anchor_outcome") or "NOT_REACHED") for r in leak).items())),
    }

    # ---- 3. anchor score distributions ----------------------------------------------------------------
    gen_dec = [r for r in rows["R"] + rows["T"] if r["truth_class"] in GENUINE and r["verdict"] != "ABSTAIN"]
    assert all(r["false_decision_by_committed_rule"] != "True" for r in gen_dec)
    scored_nc = [r for r in reached if r["anchor_unexpl_frac"] not in ("", None)]
    thr = []
    for t in (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45, 0.55):
        thr.append({"unexpl_frac_max": t, "genuine_decisions_kept": sum(float(r["anchor_unexpl_frac"]) <= t for r in gen_dec), "of": len(gen_dec),
                    "no_correspondence_rows_admitted": sum(float(r["anchor_unexpl_frac"]) <= t for r in scored_nc), "of_scored": len(scored_nc),
                    "false_decisions_surviving": sum(float(r["anchor_unexpl_frac"]) <= t for r in false_rows), "of_false": len(false_rows)})
    det = []
    for lo, hi in ((0.95, 1.05), (0.90, 1.10), (0.85, 1.15), (0.80, 1.20)):
        det.append({"det_F_window": [lo, hi], "genuine_decisions_kept": sum(lo <= float(r["anchor_det_F"]) <= hi for r in gen_dec), "of": len(gen_dec),
                    "anchor_consistent_no_correspondence_rows_admitted": sum(lo <= float(r["anchor_det_F"]) <= hi for r in leak), "of_leak": len(leak),
                    "false_decisions_surviving": sum(lo <= float(r["anchor_det_F"]) <= hi for r in false_rows), "of_false": len(false_rows)})
    sec3 = {
        "genuine_decided_rows": {"n": len(gen_dec), "unexpl_frac": quant(r["anchor_unexpl_frac"] for r in gen_dec), "odd_corr": quant(r["anchor_odd_corr"] for r in gen_dec), "det_F": quant(r["anchor_det_F"] for r in gen_dec), "z_obs_odd": quant(r["anchor_z_obs_odd"] for r in gen_dec)},
        "no_correspondence_anchor_consistent_rows": {"n": len(leak), "unexpl_frac": quant(r["anchor_unexpl_frac"] for r in leak), "odd_corr": quant(r["anchor_odd_corr"] for r in leak), "det_F": quant(r["anchor_det_F"] for r in leak), "z_obs_odd": quant(r["anchor_z_obs_odd"] for r in leak)},
        "committed_thresholds": {"unexpl_frac_max": 0.55, "odd_corr_min": 0.55, "z_obs_min": 2.4, "direct_corr_min": 0.30, "det_F_min": 0.25, "cond_F_max": 20.0},
        "single_threshold_trade_unexpl_frac": thr,
        "single_window_trade_det_F": det,
        "reading": "no single score separates the two populations; the overlap is what a fixed-threshold in-sample check looks like after a six-parameter fit on roughly 20-30 effective samples",
    }

    # ---- 4. bidirectional rules (tabulation only) -----------------------------------------------------
    def rule_table(sel):
        out = {"n": len(sel)}
        out["opposite_anchor_consistent"] = sum(1 for r in sel if (other[id(r)] or {}).get("anchor_outcome") == CONS)
        out["opposite_same_signed_verdict"] = sum(1 for r in sel if (other[id(r)] or {}).get("verdict") == r["verdict"])
        out["opposite_contrary_signed_verdict"] = sum(1 for r in sel if (other[id(r)] or {}).get("verdict") not in (None, "ABSTAIN", r["verdict"]))
        return out
    sec4 = {
        "true_decisions_blocks_R_and_T": rule_table(gen_dec),
        "false_decisions_blocks_R_and_P06": rule_table(false_rows),
        "true_decisions_by_class": {c: rule_table([r for r in gen_dec if r["truth_class"] == c]) for c in GENUINE},
        "status": "development candidate only: first seen on Block R (2 events), written down before probe06 and then met 1 fresh event; three events cannot calibrate a rule",
    }

    # ---- 5. landmark retention: where the committed evidence lives, and where the false decisions are ----
    def ret(r: dict) -> float:
        return int(r["n_final_fitted"]) / max(int(r["n_original_eligible"]), 1)

    with (G.REPO_ROOT / "reports" / "round10_10_registration" / "round10_10_proposal_crossed_rows.csv").open(encoding="utf-8", newline="") as fh:
        committed = [r for r in csv.DictReader(fh) if r["method"] == ARM]
    com_dec = [r for r in committed if r["verdict"] != "ABSTAIN"]
    fams = ("F3_voronoi_cellular", "F4_bandpass_warped")
    gate_trade = []
    for t in (0.55, 0.65, 0.75, 0.85, 0.90):
        gate_trade.append({
            "retention_min": t,
            "true_decisions_kept": sum(ret(r) >= t for r in gen_dec), "of": len(gen_dec),
            "true_decisions_kept_by_family": {f: f"{sum(ret(r) >= t for r in gen_dec if r['family'] == f)}/{sum(1 for r in gen_dec if r['family'] == f)}" for f in fams},
            "false_decisions_surviving": sum(ret(r) >= t for r in false_rows), "of_false": len(false_rows),
            "anchor_consistent_no_correspondence_rows_remaining": sum(ret(r) >= t for r in leak), "of_leak": len(leak),
            "committed_decisions_kept": sum(ret(r) >= t for r in com_dec), "of_committed": len(com_dec),
        })
    sec5 = {
        "definition": "retention = n_final_fitted / n_original_eligible; the evaluator requires only a strict majority (> 0.5)",
        "committed_decisions": {"n": len(com_dec), "retention": quant(ret(r) for r in com_dec), "by_block": dict(sorted(Counter(r["block"] for r in com_dec).items()))},
        "fresh_world_true_decisions_by_family": {f: {"n": sum(1 for r in gen_dec if r["family"] == f), "retention": quant(ret(r) for r in gen_dec if r["family"] == f)} for f in fams},
        "fresh_world_false_decisions": [{"source": r["source"], "world": r["world"], "family": r["family"], "n_final_fitted": int(r["n_final_fitted"]), "n_original_eligible": int(r["n_original_eligible"]), "retention": round(ret(r), 4)} for r in false_rows],
        "anchor_consistent_no_correspondence_rows_by_family": {f: {"n": sum(1 for r in leak if r["family"] == f), "retention": quant(ret(r) for r in leak if r["family"] == f)} for f in fams},
        "retention_gate_trade": gate_trade,
        "reading": "every committed decision has retention >= 0.89; the false decisions found here have retention 0.54-0.64, a band the committed battery never decided in",
        "status": "descriptive for the committed column; the gate trade is post hoc on three events and is a development candidate only",
    }

    # ---- 6. does either stand-in family route through the gates like the committed worlds? --------------
    def reason_share(sel_rows) -> dict:
        c = Counter(r["reason"] for r in sel_rows)
        n = max(sum(c.values()), 1)
        return {k: round(v / n, 3) for k, v in c.most_common(5)}

    mats = ("known_shift_valid18_w0.55", "common80_amp_unrel_w0.55", "common80_var_unrel_w0.55", "disjoint_unrelated_w0.55")
    fresh = rows["R"] + rows["P06"]
    sec6 = {m: {
        "committed_flat_8_worlds_verifier_F3": {"n": sum(1 for r in committed if r["material"] == m), "top_reasons": reason_share([r for r in committed if r["material"] == m])},
        **{f"fresh_{f}": {"n": sum(1 for r in fresh if r["material"] == m and r["family"] == f), "top_reasons": reason_share([r for r in fresh if r["material"] == m and r["family"] == f])} for f in fams},
    } for m in mats}
    sec6["committed_flat_battery_texture_families"] = "one: every committed flat world draws `F3_voronoi_cellular` from the verifier (round10_10_registration.py, `_flat_world_worker_1010`)"
    sec6["reading"] = "the stand-in F4 family routes through the gates almost exactly as the committed worlds do and stays at zero; the stand-in F3 family is patchier (many landmark-loss exits, low retention) and is where the false decisions occur"

    out = {
        "probe": "gaal_pooled_fresh_world_tabulation",
        "runtime": RT,
        "arm": ARM,
        "inputs": {k: {"file": v, "sha256": G.sha256_file(G.HERE / v), "exp1010_rows": len(rows[k])} for k, v in SOURCES.items()},
        "false_decisions_on_no_correspondence_material": sec1,
        "anchor_consistent_without_correspondence": sec2,
        "anchor_score_distributions": sec3,
        "bidirectional_rules_tabulation": sec4,
        "landmark_retention": sec5,
        "gate_routing_by_texture_family": sec6,
    }
    sha = G.write_json(G.HERE / "gaal_pooled_fresh_world_tabulation.json", out)
    import json
    print(json.dumps({k: v for k, v in sec1.items() if k != "false_rows"}, indent=1))
    for r in false_table:
        print("  FALSE:", r)
    print(json.dumps(sec2, indent=1))
    print(json.dumps(sec3, indent=1)[:3500])
    print(json.dumps(sec4, indent=1))
    print(json.dumps(sec5, indent=1))
    print(json.dumps(sec6, indent=1))
    print("sha256", sha)


if __name__ == "__main__":
    main()
