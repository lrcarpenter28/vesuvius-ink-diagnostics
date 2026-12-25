"""Writes `NOTE013_RESULTS.md`: the tables behind Fellowship Note 013, taken from the result files of this directory.

Nothing is computed here that a result file does not already hold: this script reads the JSON files (and nothing else)
and lays their figures out.  It draws no random number and builds no world.

    python -B -W error::RuntimeWarning write_note013_results.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OUT = "NOTE013_RESULTS.md"
LAYER_NAMES = {"baseline_exp1010_verdict": "baseline (`FROZEN` noise)", "exp1010_psdfb_verdict": "reference (`NX`)", "x11_verdict": "`x11`", "x11g_verdict": "`x11g`", "x13c_verdict": "`x13c`",
               "x13c_oneratio_verdict": "`x13c_oneratio`"}
CLAIM_FILES = ("n13_clean_wheel_check.json", "n13_weaver_checks.json", "n13_part_r_parity.json", "n13_candidate_arm_run_f_audit.json", "n13_builder_audit_AD.json", "n13_builder_audit_B.json", "n13_builder_audit_C.json",
               "n13_cell9_overlap_probe.json", "n13_builder_audit_followup.json", "n13_tilt_height_probe.json", "n13_stage3a_design_check.json", "n13_stage3a_selftest_summary.json", "n13_stage3a_summary.json",
               "n13_stage3a_replay.json", "n13_stage3a_python_parity.json")


def load(name: str) -> Any:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def is_fraction(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 3 and isinstance(v[0], int) and isinstance(v[1], int) and not isinstance(v[0], bool) and isinstance(v[2], (int, float)) and v[0] <= v[1]


def show(v: Any) -> str:
    if is_fraction(v):
        return f"{v[0]:,} of {v[1]:,} = {v[2]:.4f}" if v[1] else "0 of 0"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}" if abs(v) >= 10000 else str(v)
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1000 else f"{v:,.1f}"
    if v is None:
        return "none"
    if isinstance(v, list):
        return "[" + ", ".join(show(x) if not isinstance(x, (list, dict)) else json.dumps(x) for x in v) + "]"
    return str(v)


def cell(text: Any) -> str:
    """Text for a table cell: no pipe, no line break."""
    return str(text).replace("|", " / ").replace("\n", " ")


def is_leaf(x: Any) -> bool:
    if isinstance(x, dict):
        return False
    if isinstance(x, list) and not is_fraction(x):
        return not any(isinstance(e, (dict, list)) for e in x)
    return True


def one_line(d: dict) -> str:
    return "; ".join(f"{k}: {show(v)}" for k, v in d.items())


def bullets(obj: Any, depth: int = 0, limit: int = 60, width: int = 420) -> list[str]:
    """A nested dict as a nested list.  A dict of plain values goes on one line while it fits; a list of records gets a line each."""
    out: list[str] = []
    pad = "  " * depth
    if not isinstance(obj, dict):
        return [f"{pad}- {show(obj)}"]
    for i, (k, v) in enumerate(obj.items()):
        if i >= limit:
            out.append(f"{pad}- ... {len(obj) - limit} more in the file")
            break
        key = f"`{k}`"
        if isinstance(v, dict):
            if not v:
                out.append(f"{pad}- {key}: none")
            elif all(is_leaf(x) for x in v.values()) and len(one_line(v)) <= width:
                out.append(f"{pad}- {key}: {one_line(v)}")
            else:
                out.append(f"{pad}- {key}:")
                out += bullets(v, depth + 1, limit, width)
        elif isinstance(v, list) and v and all(isinstance(e, dict) for e in v):
            out.append(f"{pad}- {key}: {len(v)} records" + ("" if len(v) <= 12 else ", the first 12 here and all of them in the file"))
            for e in v[:12]:
                out.append(f"{pad}  - " + ("; ".join(f"{kk}: {show(vv) if is_leaf(vv) else json.dumps(vv)}" for kk, vv in e.items())))
        else:
            out.append(f"{pad}- {key}: {show(v)}")
    return out


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return out


def claims_of(doc: Any) -> list[tuple[str, bool, dict]]:
    found: list[tuple[str, bool, dict]] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            if "claim" in o and "ok" in o and isinstance(o["ok"], bool):
                found.append((str(o["claim"]), o["ok"], {k: v for k, v in o.items() if k not in ("claim", "ok") and not isinstance(v, (dict, list))}))
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(doc)
    return found


def main() -> int:
    sm, fz, ph, ph2 = load("n13_stage3a_summary.json"), load("n13_stage3a_design_freeze.json"), load("n13_stage3a_posthoc.json"), load("n13_stage3a_posthoc2.json")
    units, rp, pp = load("n13_stage3a_units.json"), load("n13_stage3a_replay.json"), load("n13_stage3a_python_parity.json")
    t = sm["tabulations"]
    L: list[str] = []
    add = L.append

    add("# Round 10.11, the Work Order of Note 012: the Tables Behind Fellowship Note 013")
    add("")
    add("- **Date (UTC):** `2026-12-25`")
    add("- **Author:** Gaal (independent reviewer). The summary is Fellowship Note 013 in `scratch/fellowship/`.")
    add("- **Scope and spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU, one BLAS thread, `-B -W error::RuntimeWarning`) · **`0` fresh validation sources** · no validation screen was executed")
    add("- **Reserved validation roots `1070000` and `1080000`:** unspent and untouched; neither was instantiated in any position. Fresh draws: `1069600|10696122` (builder audit, structure and labels only) and `1069700|10697005` (Stage 3a).")
    add(f"- **Repository:** `{sm['repository_head']}`, the commit the work order names. No tracked source file was changed.")
    add("- **This file is generated.** `write_note013_results.py` lays out figures that the JSON files of this directory hold. It computes nothing of its own. Where the note and this file differ, the JSON files decide.")
    add("- **Reading the tables.** `k of n = f` is a count over rows. The independent unit is the parent: rows inside a parent are correlated and are never counted as independent. Nothing here is a validation result.")
    add("")

    # ---- 1. order of events
    add("## 1. Order of events")
    add("")
    ev: list[tuple[str, str]] = []
    labels = {"frozen_utc": "frozen", "written_utc": "written", "started_utc": "its run starts", "ended_utc": "its run ends", "comparisons_written_utc": "its comparisons written"}
    for name in sorted(p.name for p in HERE.glob("*.json") if p.name != "note013_manifest.json"):
        d = load(name)
        if not isinstance(d, dict):
            continue
        for key, lab in labels.items():
            if isinstance(d.get(key), str):
                ev.append((d[key], f"`{name}`: " + ("frozen" if "freeze" in name and key == "written_utc" else lab)))
        led = d.get("ledger")
        if isinstance(led, dict) and name != "n13_stage3a_units.json":
            for key in ("started_utc", "ended_utc"):
                if isinstance(led.get(key), str):
                    ev.append((led[key], f"`{name}`: " + labels[key]))
    for i, inv in enumerate(load("n13_stage3a_ledger.json")["invocations"], 1):
        ev.append((inv["started_utc"], f"Stage 3a, invocation {i}: first unit starts ({inv['workers']} workers)"))
        ev.append((inv["ended_utc"], f"Stage 3a, invocation {i}: last unit ends ({inv['units_run_in_this_invocation']} units run)"))
    L += table(["UTC", "Event"], [[a, b] for a, b in sorted(ev)])
    add("")
    add("A file that was written again later carries its last time. The manifest writer checks each freeze against the first world or unit drawn after it.")
    add("")

    # ---- 2. every claim
    add("## 2. Every claim a script made, with its outcome")
    add("")
    add("Each script states what it expects before it reads its result. All of them are listed, the missed ones included.")
    add("")
    rows = []
    tally = {"ok": 0, "missed": 0}
    for name in CLAIM_FILES:
        for claim, ok, extra in claims_of(load(name)):
            tally["ok" if ok else "missed"] += 1
            rows.append([f"`{name}`", claim, "held" if ok else "**MISSED**"])
    L += table(["File", "Claim", "Outcome"], rows)
    add("")
    add(f"{tally['ok']} held and {tally['missed']} missed. The missed ones are discussed in sections 5 and 8 of the note.")
    add("")

    # ---- 3. Stage 3a
    add("## 3. Stage 3a")
    add("")
    add(f"Design digest `{sm['design_digest']}`. Freeze `n13_stage3a_design_freeze.json`, SHA-256 `{sm['freeze_sha256']}`, written `{fz['written_utc']}`. Row table SHA-256 `{sm['rows_sha256']}`.")
    add(f"Reading by the frozen rule: `{sm['stage_reading']}`; stop rules missed: {show(sm['stop_rules_missed']) if sm['stop_rules_missed'] else 'none'}.")
    add("")
    add("### 3.1 The 16 parents")
    add("")
    cm = sm["runtime"]["core_minutes_per_parent"]
    E = ph["E_by_parent"]
    rows = []
    for p in fz["fraction"]["parents"]:
        lv = fz["fraction"]["parent_levels"][str(p)]
        e = E[str(p)]
        rows.append([p, lv["lattice_position"].replace("chart_samples_", "").replace("_", " "), lv["fold_sign"], lv["local_rotation_sign"], lv["local_shear_sign"], "white" if lv["noise_model"] == "white" else "correlated",
                     lv["faint_corner"].replace("contrast_", "").replace("_noise_", " / ").replace("p", "."), show(e["8.64"]["cells0and2_support"]), show(e["8.64"]["cell3_veto"]), show(e["9.362"]["cells0and2_support"]),
                     show(e["9.362"]["cell3_veto"]), e["signed_by_x13c"], cm[str(p)]])
    L += table(["Parent", "Lattice", "Fold", "Rotation", "Shear", "Noise", "Faint corner (contrast / noise)", "Cells 0+2 `SUPPORT`, 8.640", "Cell 3 veto, 8.640", "Cells 0+2 `SUPPORT`, 9.362", "Cell 3 veto, 9.362",
                "Signed by `x13c`", "Core minutes"], rows)
    add("")
    add("The fractions per parent are over the three positive families. With 6 or 12 rows each they are listed to show the spread, not to be read one by one.")
    add("")
    add("### 3.2 The stop rules, as the committed scorer returns them")
    add("")
    L += bullets(sm["scorer"])
    add("")
    add("### 3.3 My predictions, written into the freeze, against the outcome")
    add("")
    rows = []
    for k, v in sm["predictions_against_outcome"].items():
        if "predicted_range" in v:
            rows.append([f"`{cell(k)}`", f"{v['predicted_range'][0]} to {v['predicted_range'][1]}", v["outcome"], "inside" if v["inside"] else "**outside**"])
        else:
            rows.append([f"`{cell(k)}`", "yes" if v["predicted"] else "no", "yes" if v["outcome"] else "no", "right" if v["predicted"] == v["outcome"] else "**wrong**"])
    L += table(["Figure or call", "Predicted", "Outcome", ""], rows)
    add("")
    add("How sure I said I was, in the freeze:")
    add("")
    L += bullets(fz["predictions"]["how_sure"])
    add("")
    add("### 3.4 Decisions and false decisions by layer")
    add("")
    rows = []
    for col, name in LAYER_NAMES.items():
        b = t["S1_by_layer"][col]
        rows.append([name, b["signed_decisions"], b["false_decisions"], len(b["parents_with_a_false_decision"]), show(b["false_by_cell"]) if b["false_by_cell"] else "", show(b["false_by_noise_model"]) if b["false_by_noise_model"] else "",
                     show(b["false_by_family"]) if b["false_by_family"] else ""])
    L += table(["Layer", "Signed", "False", "Parents with one", "False by cell", "False by noise model", "False by family"], [[r[0], r[1], r[2], r[3], cell(r[4]).replace("{", "").replace("}", "").replace("'", ""),
                                                                                                                cell(r[5]).replace("{", "").replace("}", "").replace("'", ""), cell(r[6]).replace("{", "").replace("}", "").replace("'", "")] for r in rows])
    add("")
    L += bullets({"layers": t["layers"], "false_supports_on_cell_14_by_slope_and_share": t["cell_14_oblique_false_supports_by_slope_and_share"]})
    add("")
    add("### 3.5 By cell")
    add("")
    rows = []
    for c, b in t["by_cell"].items():
        rows.append([c, b["rows"], "; ".join(f"{k}: {v}" for k, v in b["classes"].items())] + [f"{b['signed_by_layer'][col]} ({b['false_by_layer'][col]})" for col in LAYER_NAMES])
    L += table(["Cell", "Rows", "Realised class"] + [f"{n}: signed (false)" for n in LAYER_NAMES.values()], rows)
    add("")
    add("### 3.6 The yield figures beside the gate")
    add("")
    L += bullets(t["S2_beside_the_gate"])
    add("")
    add("Resampling the 16 parents (a description, not a bar):")
    add("")
    L += bullets(t["S2_bootstrap_over_parents"])
    add("")
    add("Reasons of `x13c` on cells 0 and 2 where the class is `CORRECT`:")
    add("")
    L += bullets(t["S2_reasons_of_x13c_on_cells_0_and_2_realised_correct"])
    add("")
    add("By factor level (post hoc):")
    add("")
    L += bullets(ph["D_stop_rule_fractions_split"])
    add("")
    add("Rows to spare at each floor:")
    add("")
    L += bullets(ph2["J_rows_to_spare_at_each_floor"])
    add("")
    add("### 3.7 Cell 15")
    add("")
    L += bullets(t["S2c_beside_the_gate"])
    add("")
    L += bullets(ph["C_cell_15"])
    add("")
    add("### 3.8 The tilted cells")
    add("")
    L += bullets(t["tilted_cells"])
    add("")
    add("### 3.9 The lag ratios (post hoc)")
    add("")
    L += bullets(ph2["I_lag_ratios"])
    add("")
    add("On every false decision of `x11g`, in this stage and in three frozen batteries of Note 011:")
    add("")
    L += bullets(ph2["M_lag_ratio_on_every_false_decision_of_x11g"])
    add("")
    add("The false decisions no ratio reached, and what another limit would keep. A reading of rows already seen, not a proposal:")
    add("")
    L += bullets(ph2["N_false_decisions_no_ratio_reached_and_other_limits"])
    add("")
    add("### 3.10 The decoupled pair line (descriptive)")
    add("")
    L += bullets(t["station_pair_line"])
    add("")
    add("Where the lag test removed a decision of `x11g` (post hoc):")
    add("")
    L += bullets(ph2["H_pair_line_where_the_lag_test_removed_a_decision"])
    add("")
    add("### 3.11 The one-ratio shadow, the baseline column, the routing")
    add("")
    L += bullets({"shadow_one_ratio": {k: v for k, v in t["shadow_one_ratio"].items() if k != "false_rows"}, "baseline_on_frozen_noise_against_reference_under_NX": t["baseline_on_frozen_noise_against_reference_under_NX"],
                  "psd_routing": t["psd_routing"], "exceptions_caught_inside_the_arm": ph["A_exceptions_caught_inside_the_arm"]})
    add("")
    add("### 3.12 The decisions of `x13c`, decisions near the tolerance, and what each layer gives up (post hoc)")
    add("")
    L += bullets(ph2["L_signed_decisions_of_x13c"])
    add("")
    L += bullets(ph2["G_decisions_near_the_tolerance"])
    add("")
    L += bullets(ph["F_decisions_given_up_layer_by_layer"])
    add("")
    add("### 3.13 Cost")
    add("")
    L += bullets({k: v for k, v in sm["runtime"].items() if k != "core_minutes_per_parent"})
    add("")
    L += bullets({k: v for k, v in ph2["K_cost"].items() if k != "core_minutes_per_parent"})
    add("")
    add("### 3.14 A forecast for 64 parents (not a result)")
    add("")
    L += bullets(ph2["O_forecast_for_64_parents"])
    add("")

    # ---- 4. after the stage
    add("## 4. After the stage: replays of seen worlds")
    add("")
    add("### 4.1 Cell 9 with the touching pixels taken out, and two whole units again")
    add("")
    L += bullets({"ledger": rp["ledger"], "reproducibility_whole_units": {k: v for k, v in rp["reproducibility_whole_units"].items() if k not in ("first_differences",)},
                  "reproducibility_cell_9_as_built": {k: v for k, v in rp["reproducibility_cell_9_as_built"].items() if k not in ("first_differences",)},
                  "cell_9_trimmed_against_as_built": {k: v for k, v in rp["cell_9_trimmed_against_as_built"].items() if k not in ("rows_with_a_changed_verdict",)}})
    add("")
    add("Rows on which a reason changed (no verdict changed on any row):")
    add("")
    rows = [[r["parent_idx"], r["family"], r["pitch_um"], r["subcase_label"], r["direction"], r["voxels_in_both"], "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in r["what"].items())] for r in rp["cell_9_trimmed_against_as_built"]["rows_with_a_changed_verdict"]]
    L += table(["Parent", "Family", "Pitch", "Proposal", "Direction", "Voxels in both", "Reason as built -> trimmed"], rows)
    add("")
    add("### 4.2 Three whole units in pure Python")
    add("")
    L += bullets({"units": {f"parent {u['parent_idx']}, {u['family']}, {u['pitch_um']}": {k: v for k, v in u.items() if k not in ("parent_idx", "family", "pitch_um")} for u in pp["units"]},
                  "totals": {k: v for k, v in pp["totals"].items() if k != "first_differences"}, "columns_not_compared": pp["columns_not_compared"]})
    add("")
    add("## 5. Files")
    add("")
    add("`note013_manifest.json` lists every file of this directory with its SHA-256, size and role, and the checks made when it was written.")
    add("")
    text = "\n".join(L) + "\n"
    (HERE / OUT).write_text(text, encoding="utf-8", newline="\n")
    print("written", OUT, "| lines", len(L), "| claims held", tally["ok"], "missed", tally["missed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
