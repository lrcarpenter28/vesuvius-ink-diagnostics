"""Pinned-verifier results beside the stand-in results, bar by bar (`0.00 CU`; reads files, draws nothing).

Inputs (all produced earlier, none modified here):
  stand-in   round10_11_dev/dev08_headline_numbers.json            (frozen, quoted in Fellowship Note 006)
             the first-round summaries in reports/round10_10_gaal_review/   (frozen)
  pinned     pinned_rerun/pinned_headline_numbers.json             (the same frozen functions on the `_pinned` rows)
             the first-round summaries rewritten by the pinned rerun in pinned_rerun/
             pinned_rerun/pinned_steps_ledger.jsonl                (wall time of every pinned step)

Outputs:
  pinned_scorecard.json           every pre-registered bar exactly as written, scored on both sets of worlds
  pinned_vs_standin_flat.csv      every scalar of the two headline files and of the first-round summaries, side by side

A bar is scored by the predicate that was written before its namespace was drawn; nothing is re-defined here.
Rows inside a unit are correlated, so every bar counts units (a world x texture family, or a parent).

    python -B -W error::RuntimeWarning pinned_scorecard.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent / "round10_11_dev"
FROZEN_DIR = HERE.parent
sys.path.insert(0, str(DEV_DIR))

import gaal11_common as C  # noqa: E402

G = C.G

SKIP_KEYS = {"rows", "records", "runtime", "world_primitives", "rows_csv_sha256", "elapsed_s"}
MAX_LIST = 40


def _js(p: Path) -> Optional[dict[str, Any]]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def g(d: Any, *path: Any) -> Any:
    for k in path:
        if d is None:
            return None
        if isinstance(d, dict):
            d = d.get(k)
        elif isinstance(d, list) and isinstance(k, int) and -len(d) <= k < len(d):
            d = d[k]
        else:
            return None
    return d


def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Every scalar leaf, keyed by its path. Long lists are summarised by their length."""
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k in SKIP_KEYS:
                continue
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(d, list):
        if len(d) > MAX_LIST:
            out[prefix + ".<len>"] = len(d)
        elif all(not isinstance(x, (dict, list)) for x in d):
            out[prefix] = json.dumps(d)
        else:
            out[prefix + ".<len>"] = len(d)
            for i, v in enumerate(d):
                out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def kn(d: Any) -> Optional[str]:
    return None if not isinstance(d, dict) or "k" not in d else f"{d['k']} of {d['n']}"


# ---------------------------------------------------------------------------------------------------------------
# the pre-registered bars, as written in the scripts and freeze files of round10_11_dev and scored in Note 006
# each entry: (step, battery, bar as written, value extractor, met extractor); `met` None = a question with no numeric bar
# ---------------------------------------------------------------------------------------------------------------
Bar = tuple[str, str, str, Callable[[dict[str, Any]], Any], Callable[[dict[str, Any]], Optional[bool]]]


def _rule(h: dict[str, Any], key: str) -> Any:
    return g(h, "validation_design", "dev06_simplified_rehearsal", "design_rules_read_out", key)


def _floors(r: Any) -> Optional[dict[str, Any]]:
    if r is None:
        return None
    by_pitch = {p: {"correct_core_support": g(v, "correct_core_support", "fraction"), "wrong_core_contradict": g(v, "wrong_core_contradict", "fraction"),
                    "both_meet_0p25": bool(g(v, "correct_core_support", "meets_0p25_floor") and g(v, "wrong_core_contradict", "meets_0p25_floor"))} for p, v in (r.get("R3_by_pitch") or {}).items()}
    return {"pooled_correct_core_support": g(r, "R2_correct_core_cells_0_2_support", "fraction"), "pooled_wrong_core_contradict": g(r, "R2_wrong_core_cell_3_contradict", "fraction"),
            "pooled_both_meet_0p25": bool(g(r, "R2_correct_core_cells_0_2_support", "meets_0p25_floor") and g(r, "R2_wrong_core_cell_3_contradict", "meets_0p25_floor")), "by_pitch": by_pitch}


def _floors_met(r: Any) -> Optional[bool]:
    f = _floors(r)
    return None if f is None else bool(f["pooled_both_meet_0p25"] and all(v["both_meet_0p25"] for v in f["by_pitch"].values()))


def _ctx_zero(h: dict[str, Any], battery: str, block: str, variant: str) -> Any:
    v = g(h, "context_verifier", battery, block, variant)
    return None if v is None else f"{v['units_with_any_false_decision']} of {v['n_units']} units ({v['false_decision_rows']} rows)"


def _ctx_zero_met(h: dict[str, Any], battery: str, block: str, variant: str) -> Optional[bool]:
    v = g(h, "context_verifier", battery, block, variant)
    return None if v is None else bool(v["units_with_any_false_decision"] == 0)


BARS: list[Bar] = [
    ("2", "dev02 anchor confirmation", "E1: zero units with a false decision by the repaired arm (`exp1011_shadow`)",
     lambda h: kn(g(h, "anchor", "dev02_confirmation", "E1_units_with_any_false_decision_exp1011_shadow")), lambda h: g(h, "anchor", "dev02_confirmation", "E1_bar_zero_met")),
    ("2", "dev02 anchor confirmation", "E2: at least 0.90 of the correct decisions of `exp1010` kept",
     lambda h: g(h, "anchor", "dev02_confirmation", "E2_correct_decisions_kept"), lambda h: g(h, "anchor", "dev02_confirmation", "E2_bar_0p90_met")),
    ("2", "dev05 linear bound", "L1: flag raised on at least 0.95 of fits whose required correction exceeds the bound",
     lambda h: g(h, "anchor", "dev05_linear_bound", "L1_detection"),
     lambda h: None if g(h, "anchor", "dev05_linear_bound", "L1_detection", "fraction") is None else bool(g(h, "anchor", "dev05_linear_bound", "L1_detection", "fraction") >= 0.95)),
    ("2", "dev05 linear bound", "L2: flag raised on at most 0.05 of fits whose required correction is below 0.9 of the bound",
     lambda h: {k: g(h, "anchor", "dev05_linear_bound", "L2_false_alarms", k) for k in ("rows_reaching_fit", "flag_raised", "fraction")} if g(h, "anchor", "dev05_linear_bound") else None,
     lambda h: None if g(h, "anchor", "dev05_linear_bound", "L2_false_alarms", "fraction") is None else bool(g(h, "anchor", "dev05_linear_bound", "L2_false_alarms", "fraction") <= 0.05)),
    ("3", "dev03 lattice cross", "Q1 identity: on the flat chart exactly on the lattice the minimal repair equals the committed code in every verdict, reason and number",
     lambda h: g(h, "noise_estimator", "dev03_cross", "Q1_identity_of_minimal_repair", "EXACT_LATTICE|separated_dz2p50_fold0"),
     lambda h: None if g(h, "noise_estimator", "dev03_cross") is None else bool(
         g(h, "noise_estimator", "dev03_cross", "Q1_identity_of_minimal_repair", "EXACT_LATTICE|separated_dz2p50_fold0", "pairs_with_a_different_verdict_or_reason") == 0
         and g(h, "noise_estimator", "dev03_cross", "Q1_identity_of_minimal_repair", "EXACT_LATTICE|separated_dz2p50_fold0", "pairs_with_any_different_number") == 0)),
    ("3", "dev03 lattice cross", "Q2 invariance (a question, no numeric bar): half-way between voxels, do the repairs reproduce the signed decisions the committed code makes near the lattice",
     lambda h: {k: g(h, "noise_estimator", "dev03_cross", "Q2_agreement_with_near_lattice_committed", k) for k in ("HALF_VOXEL|FROZEN", "HALF_VOXEL|N1N2", "HALF_VOXEL|NX")} if g(h, "noise_estimator", "dev03_cross") else None,
     lambda h: None),
    ("3", "dev03 lattice cross", "Q3 safety (a question, scored as zero units): units with a false decision, `exp1010` in any estimate mode",
     lambda h: kn(g(h, "noise_estimator", "dev03_cross_derived_from_rows", "units_with_any_exp1010_false_in_any_mode")),
     lambda h: None if g(h, "noise_estimator", "dev03_cross_derived_from_rows") is None else bool(g(h, "noise_estimator", "dev03_cross_derived_from_rows", "units_with_any_exp1010_false_in_any_mode", "k") == 0)),
    ("3", "dev03 lattice cross", "Q3 safety (a question, scored as zero units): units with a false decision, `exp1011_shadow`",
     lambda h: kn(g(h, "noise_estimator", "dev03_cross_derived_from_rows", "units_with_any_exp1011_shadow_false")),
     lambda h: None if g(h, "noise_estimator", "dev03_cross_derived_from_rows") is None else bool(g(h, "noise_estimator", "dev03_cross_derived_from_rows", "units_with_any_exp1011_shadow_false", "k") == 0)),
    ("3", "dev03b package confirmation", "P1: zero units with a false decision by the repaired arm under a repaired estimate",
     lambda h: None if g(h, "noise_estimator", "dev03b_package_confirmation") is None else
     f"{g(h, 'noise_estimator', 'dev03b_package_confirmation', 'P1_primary', 'units_with_any_false_decision_by_exp1011_shadow')} of {g(h, 'noise_estimator', 'dev03b_package_confirmation', 'n_independent_units')}",
     lambda h: g(h, "noise_estimator", "dev03b_package_confirmation", "P1_primary", "bar_zero_met")),
    ("3", "dev03b package confirmation", "P2 (a prediction): `exp1010` under the same estimates makes a false decision in at least one unit",
     lambda h: None if g(h, "noise_estimator", "dev03b_package_confirmation") is None else
     f"{g(h, 'noise_estimator', 'dev03b_package_confirmation', 'P2_hazard', 'units_with_any_false_decision_by_exp1010')} of {g(h, 'noise_estimator', 'dev03b_package_confirmation', 'n_independent_units')}",
     lambda h: g(h, "noise_estimator", "dev03b_package_confirmation", "P2_hazard", "prediction_at_least_one_unit_met")),
    ("4", "dev04 context controls", "zero units with a false decision, candidate `V3s`",
     lambda h: _ctx_zero(h, "dev04_controls", "Q2_safety_by_variant", "V3s"), lambda h: _ctx_zero_met(h, "dev04_controls", "Q2_safety_by_variant", "V3s")),
    ("4", "dev04b context follow-up", "zero units with a false decision, candidate `V5`",
     lambda h: _ctx_zero(h, "dev04b_followup", "safety_by_variant", "V5"), lambda h: _ctx_zero_met(h, "dev04b_followup", "safety_by_variant", "V5")),
    ("4", "dev04c context confirmation", "G1: zero units with a false decision, primary candidate `V9`",
     lambda h: kn(g(h, "context_verifier", "dev04c_confirmation", "G1_units_with_any_false_decision")), lambda h: g(h, "context_verifier", "dev04c_confirmation", "G1_bar_zero_met")),
    ("4", "dev04c context confirmation", "G2: at least 0.90 of the committed verifier's correct decisions kept by `V9`",
     lambda h: g(h, "context_verifier", "dev04c_confirmation", "G2_fraction_kept_by_primary"), lambda h: g(h, "context_verifier", "dev04c_confirmation", "G2_bar_0p90_met")),
    ("5", "dev06 simplified rehearsal", "R1 stop rule of the committed design: zero of 24 parents with a false decision, committed estimate, `exp1010`",
     lambda h: g(_rule(h, "FROZEN|exp1010"), "R1_parents_with_any_false_decision"), lambda h: g(_rule(h, "FROZEN|exp1010"), "R1_stop_rule_zero_of_24_met")),
    ("5", "dev06 simplified rehearsal", "R2/R3 retention floors of the committed design (0.25, pooled and at each pitch), committed estimate, `exp1010`",
     lambda h: _floors(_rule(h, "FROZEN|exp1010")), lambda h: _floors_met(_rule(h, "FROZEN|exp1010"))),
    ("5", "dev06 simplified rehearsal", "R1 stop rule, minimal repaired estimate, `exp1010`",
     lambda h: g(_rule(h, "N1N2|exp1010"), "R1_parents_with_any_false_decision"), lambda h: g(_rule(h, "N1N2|exp1010"), "R1_stop_rule_zero_of_24_met")),
    ("5", "dev06 simplified rehearsal", "R1 stop rule, consistent repaired estimate, `exp1010`",
     lambda h: g(_rule(h, "NX|exp1010"), "R1_parents_with_any_false_decision"), lambda h: g(_rule(h, "NX|exp1010"), "R1_stop_rule_zero_of_24_met")),
    ("5", "dev06 simplified rehearsal", "R1 stop rule, minimal repaired estimate, repaired arm",
     lambda h: g(_rule(h, "N1N2|exp1011_shadow"), "R1_parents_with_any_false_decision"), lambda h: g(_rule(h, "N1N2|exp1011_shadow"), "R1_stop_rule_zero_of_24_met")),
    ("5", "dev06 simplified rehearsal", "R2/R3 retention floors, minimal repaired estimate, repaired arm",
     lambda h: _floors(_rule(h, "N1N2|exp1011_shadow")), lambda h: _floors_met(_rule(h, "N1N2|exp1011_shadow"))),
    ("5", "dev06 simplified rehearsal", "R1 stop rule, consistent repaired estimate, repaired arm",
     lambda h: g(_rule(h, "NX|exp1011_shadow"), "R1_parents_with_any_false_decision"), lambda h: g(_rule(h, "NX|exp1011_shadow"), "R1_stop_rule_zero_of_24_met")),
    ("5", "dev06 simplified rehearsal", "R2/R3 retention floors, consistent repaired estimate, repaired arm",
     lambda h: _floors(_rule(h, "NX|exp1011_shadow")), lambda h: _floors_met(_rule(h, "NX|exp1011_shadow"))),
]

# first-round batteries: the summary file each one writes (same file name in the frozen directory and in pinned_rerun/)
FIRST_ROUND = [
    ("probe01_block_S", "probe01_blockS_summary.json"), ("probe01_block_T", "probe01_blockT_summary.json"), ("probe01_block_R", "probe01_blockR_summary.json"),
    ("probe06_amplification", "probe06_static_common_amplification_summary.json"), ("pooled_fresh_world_tabulation", "gaal_pooled_fresh_world_tabulation.json"),
    ("probe03_block_M", "probe03_blockM_summary.json"), ("probe05_affine_proposals", "probe05_affine_proposals.json"),
    ("probe02_context_verifier_F3", "probe02_context_verifier_F3.json"), ("probe02_context_verifier_F4", "probe02_context_verifier_F4.json"),
    ("probe04_lattice_phase", "probe04_station1_lattice_phase.json"), ("probe08_pinch_fold_vs_lattice_phase", "probe08_pinch_fold_vs_lattice_phase.json"),
]


def main() -> int:
    rt = G.assert_governed_runtime()
    hs = _js(DEV_DIR / "dev08_headline_numbers.json")
    hp = _js(HERE / "pinned_headline_numbers.json")
    assert hs is not None, "the frozen stand-in headline file is missing"
    if hp is None:
        print("pinned_headline_numbers.json is missing: run pinned_headline_numbers.py first")
        return 2
    assert hs["primitives_label"] == "standin" and hp["primitives_label"] == "pinned"

    bars = []
    for step, battery, text, val, met in BARS:
        bars.append({"step": step, "battery": battery, "bar_as_written": text,
                     "standin": {"value": val(hs), "met": met(hs)}, "pinned": {"value": val(hp), "met": met(hp)}})
    changed = [b for b in bars if b["standin"]["met"] is not None and b["pinned"]["met"] is not None and b["standin"]["met"] != b["pinned"]["met"]]
    not_run = [b for b in bars if b["pinned"]["value"] is None]

    # ----- flat side-by-side table: the two headline files, then each first-round summary -----
    flat_rows: list[dict[str, Any]] = []
    fs, fp = flatten({k: v for k, v in hs.items() if k not in ("script", "primitives_label", "committed_realct_exit_reasons_aggregate")}), flatten(
        {k: v for k, v in hp.items() if k not in ("script", "primitives_label", "frozen_functions_from", "frozen_functions_sha256", "first_round_rows_read_from", "dev_rows_read_from", "committed_realct_exit_reasons_aggregate")})
    for k in sorted(set(fs) | set(fp)):
        flat_rows.append({"source": "dev_headline", "path": k, "standin": fs.get(k, ""), "pinned": fp.get(k, ""), "same": fs.get(k, "") == fp.get(k, "")})
    first_round: dict[str, Any] = {}
    for sid, fname in FIRST_ROUND:
        a, b = _js(FROZEN_DIR / fname), _js(HERE / fname)
        first_round[sid] = {"file": fname, "standin_present": a is not None, "pinned_present": b is not None,
                            "pinned_world_primitives": None if b is None else g(b, "world_primitives", "source") or g(b, "world_primitives", "label") or g(b, "world_primitives")}
        if a is None or b is None:
            continue
        fa, fb = flatten(a), flatten(b)
        for k in sorted(set(fa) | set(fb)):
            flat_rows.append({"source": sid, "path": k, "standin": fa.get(k, ""), "pinned": fb.get(k, ""), "same": fa.get(k, "") == fb.get(k, "")})
    with (HERE / "pinned_vs_standin_flat.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "path", "standin", "pinned", "same"])
        w.writeheader()
        w.writerows(flat_rows)

    # ----- wall time of each step -----
    ledger = []
    lp = HERE / "pinned_steps_ledger.jsonl"
    if lp.exists():
        ledger = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
    standin_elapsed = {}
    for sid, fname in FIRST_ROUND:
        standin_elapsed[sid] = g(_js(FROZEN_DIR / fname), "elapsed_s")
    for sid, path in (("dev02_anchor_confirmation", ("anchor", "dev02_confirmation", "elapsed_s")), ("dev05_linear_bound", ("anchor", "dev05_linear_bound", "elapsed_s")),
                      ("dev03_lattice_estimator", ("noise_estimator", "dev03_estimator", "elapsed_s")), ("dev03b_package_confirmation", ("noise_estimator", "dev03b_package_confirmation", "elapsed_s")),
                      ("dev04_context_controls", ("context_verifier", "dev04_controls", "elapsed_s")), ("dev04b_context_followup", ("context_verifier", "dev04b_followup", "elapsed_s")),
                      ("dev04c_context_confirmation", ("context_verifier", "dev04c_confirmation", "elapsed_s")), ("dev06_eight_cell_rehearsal", ("validation_design", "dev06_simplified_rehearsal", "elapsed_s"))):
        standin_elapsed[sid] = g(hs, *path)
    timings = [{"id": e["id"], "pinned_wall_s": e["elapsed_s"], "pinned_exit_code": e["exit_code"], "standin_battery_elapsed_s": standin_elapsed.get(e["id"]),
                "ratio": None if not standin_elapsed.get(e["id"]) else round(e["elapsed_s"] / standin_elapsed[e["id"]], 2)} for e in ledger]

    body = {
        "script": "pinned_scorecard", "runtime": rt,
        "inputs": {"standin_headline_sha256": G.sha256_file(DEV_DIR / "dev08_headline_numbers.json"), "pinned_headline_sha256": G.sha256_file(HERE / "pinned_headline_numbers.json")},
        "bars": bars,
        "bars_whose_outcome_differs_between_standin_and_pinned": [{"step": b["step"], "battery": b["battery"], "bar_as_written": b["bar_as_written"], "standin_met": b["standin"]["met"], "pinned_met": b["pinned"]["met"]} for b in changed],
        "bars_not_available_on_pinned": [b["bar_as_written"] for b in not_run],
        "first_round_files": first_round,
        "timings": timings, "pinned_wall_s_total": round(sum(e["elapsed_s"] for e in ledger), 1), "pinned_steps_finished": sum(1 for e in ledger if e["exit_code"] == 0),
        "flat_table": {"file": "pinned_vs_standin_flat.csv", "rows": len(flat_rows), "rows_that_differ": sum(1 for r in flat_rows if not r["same"])},
        "note": "the pinned runs draw the same entropy tuples as the stand-in runs but through a different texture generator, so they are new worlds on frozen designs, not replays",
    }
    sha = G.write_json(HERE / "pinned_scorecard.json", body)
    for b in bars:
        print(f"[{b['step']}] {b['battery']}: {b['bar_as_written'][:88]}")
        print(f"      stand-in met={b['standin']['met']}  value={json.dumps(b['standin']['value'])[:150]}")
        print(f"      pinned   met={b['pinned']['met']}  value={json.dumps(b['pinned']['value'])[:150]}")
    print("outcome differs on", len(changed), "bars; not available on pinned:", len(not_run))
    print("pinned_scorecard.json sha256", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
