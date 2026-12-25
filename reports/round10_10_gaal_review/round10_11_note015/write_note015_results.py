"""Writes `NOTE015_RESULTS.md`: the tables behind Fellowship Note 015, taken from the result files of this directory.

Nothing is computed here that a result file does not already hold, except fractions to three places from the two counts
a file gives.  This script reads JSON files and lays their figures out.  It draws no random number and builds no world.

    python -B -W error::RuntimeWarning write_note015_results.py
"""
from __future__ import annotations

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Optional, Sequence

HERE = Path(__file__).resolve().parent
OUT = "NOTE015_RESULTS.md"
STEM = "n15_stage3b"
SCOPES = (("the_48_unseen_parents_alone", "48 unseen"), ("the_64_parents_pooled", "64 pooled"), ("block_A_stage_3a", "A (Stage 3a)"), ("block_B1", "B1"), ("block_B2", "B2"), ("block_B3", "B3"))
MAIN = SCOPES[:2]
LAYERS = (("baseline_exp1010_verdict", "baseline (`FROZEN` noise, with fallback)"), ("exp1010_psdfb_verdict", "reference `exp1010_psdfb` (`NX`)"), ("x11_verdict", "`x11`"), ("x11g_verdict", "`x11g`"), ("x13c_verdict", "**`x13c`**"),
          ("x13c_oneratio_verdict", "`x13c_oneratio` (shadow)"))
PITCHES = ("8.64", "9.362")
PNAME = {"8.64": "8.640", "9.362": "9.362"}
CLAIM_FILES = ("n15_sync_gate.json", f"{STEM}_design_check.json", f"{STEM}_rules_selftest.json", f"{STEM}_selftest.json", f"{STEM}_analysis_selftest.json", f"{STEM}_pairline_selftest.json", f"{STEM}_python_replay.json", f"{STEM}_cell9_replay_selftest.json", f"{STEM}_cell9_replay.json")


def load(name: str, path: Optional[Path] = None) -> Any:
    p = path if path is not None else HERE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def r3(k: int, n: int) -> str:
    return str((Decimal(int(k)) / Decimal(int(n))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def fr(v: Any) -> str:
    """[hits, rows, fraction] as `k of n = f`, the fraction to three places from the two counts."""
    if v is None:
        return "none"
    k, n = int(v[0]), int(v[1])
    return f"{k:,} of {n:,}" + ("" if n == 0 else f" = {r3(k, n)}")


def cell(text: Any) -> str:
    return "none" if text is None else str(text).replace("|", " / ").replace("\n", " ")


def table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(cell(x) for x in r) + " |" for r in rows]
    return out + [""]


def yn(v: Any) -> str:
    return "none" if v is None else ("yes" if v else "no")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pairline", default=None)
    ap.add_argument("--cell9", default=None)
    a = ap.parse_args()
    sm = load(f"{STEM}_summary.json", Path(a.summary) if a.summary else None)
    assert sm is not None, "the summary of the stage is absent"
    fz, afz, replay, ud, led, load_now = load(f"{STEM}_design_freeze.json"), load(f"{STEM}_analysis_freeze.json"), load(f"{STEM}_python_replay.json"), load(f"{STEM}_units.json"), load(f"{STEM}_ledger.json"), load("n15_load_sample.json")
    sc, sbs, pred = sm["scopes"], sm["side_by_side"], sm["predictions_against_outcome"]
    have = [(k, lab) for k, lab in SCOPES if k in sc]
    L: list[str] = []
    add = L.append

    def figure_rows(spec: Sequence[tuple[str, str]]) -> list[list[str]]:
        return [[label] + [fr(sbs["fractions"][name].get(k)) for k, _ in have] for label, name in spec if name in sbs["fractions"]]

    head = ["Figure"] + [lab for _, lab in have]
    sr = sm["stage_reading"]
    add("# Round 10.11, Stage 3b: the Tables Behind Fellowship Note 015")
    add("")
    add("- **Date (UTC):** `2026-12-25`")
    add("- **Author:** Gaal (independent reviewer). The summary is Fellowship Note 015 in `scratch/fellowship/`.")
    add("- **Scope and spend:** `DEVELOPMENT_ONLY` · **`0.00 CU`** (local CPU, one BLAS thread, one Rayon thread, `-B -W error::RuntimeWarning`) · **`0` fresh validation sources** · no validation screen was executed")
    add("- **Reserved validation roots `1070000` and `1080000`:** unspent and untouched; neither was instantiated in any position. Fresh draw: the 48 remaining parents of Schedule B under `1069700|10697005` (approved by Note 014, Decision 29).")
    add(f"- **Repository:** `{sm.get('repository_head', fz['repository_head'])}`, the commit of Note 014. No tracked source file was changed.")
    add("- **This file is generated.** `write_note015_results.py` lays out figures that the JSON files of this directory hold. Where the note and this file differ, the JSON files decide.")
    add("- **Reading the tables.** `k of n = f` is a count over rows. The independent unit is the parent: rows inside a parent are correlated and are never counted as independent. `48 unseen` is Stage 3b alone; `64 pooled` is Schedule B whole; "
        "`A` is the block Stage 3a drew; `B1`, `B2`, `B3` are the three blocks of Stage 3b, 16 parents each, each as balanced as `A`. Nothing here is a validation result.")
    add("")
    add("## 1. The reading")
    add("")
    add(f"**Stage label (fixed by `n15_stage3b_rules.py` before the draw): `{sr['stage_reading']}`.** Ran as frozen: **{yn(sr['ran_clean'])}**. The two readings agree: {yn(sr['the_two_readings_agree'])}.")
    add("")
    L += table(["Set of rows", "Parents", "Rows", "Reading", "Stop rules missed", "Decision 34"],
               [[lab, len(sc[k]["parents"]), f"{sc[k]['rows']:,}", f"`{sc[k]['reading']['reading']}`", ", ".join(sc[k]["reading"]["stop_rules_missed"]) or "none", f"`{sc[k]['decision_34']['outcome']}`"] for k, lab in have])
    add("The label of the stage is the reading of the 64 parents pooled, with the 48 unseen parents alone beside it. The readings of the single blocks are descriptions: a block of 16 parents was not asked to meet a rule in this stage.")
    add("")
    add("### 1.1 Did the stage run as frozen")
    add("")
    L += table(["Check", "Outcome", "Detail"], [[c["claim"], "holds" if c["ok"] else "**DOES NOT HOLD**", "; ".join(f"{k}: {v}" for k, v in c.items() if k not in ("claim", "ok"))[:400]] for c in sm["ran_as_frozen"]["claims"]])
    add("### 1.2 Order of events")
    add("")
    ev: list[tuple[str, str]] = []
    for name, key, what in (("n15_sync_gate.json", "written_utc", "sync gate written"), (f"{STEM}_forecast.json", "written_utc", "forecast from the 16 seen parents written"), (f"{STEM}_rules_selftest.json", "written_utc", "rules self-test written"),
                            (f"{STEM}_design_check.json", "written_utc", "design check written"), (f"{STEM}_selftest.json", "written_utc", "driver self-test written (three seen units)"), ("n15_load_sample.json", "sampled_utc", "load sample taken"),
                            (f"{STEM}_design_freeze.json", "written_utc", "**design freeze written**"), (f"{STEM}_analysis_selftest.json", "written_utc", "analysis self-test written (Stage 3a rows only)"),
                            (f"{STEM}_analysis_freeze.json", "written_utc", "**analysis freeze written**" + ("" if afz is None else f" ({afz['the_stage_at_this_moment']['units_finished']} of 384 units finished)")),
                            (f"{STEM}_pairline_selftest.json", "written_utc", "self-test of the pair-line addendum written (Stage 3a rows only)"),
                            (f"{STEM}_pairline_freeze.json", "written_utc", "**freeze of the pair-line addendum written**" + ("" if load(f"{STEM}_pairline_freeze.json") is None else f" ({load(f'{STEM}_pairline_freeze.json')['the_stage_at_this_moment']['units_finished']} of 384 units finished)")),
                            (f"{STEM}_pairline.json", "written_utc", "result of the pair-line addendum written"),
                            (f"{STEM}_cell9_replay_selftest.json", "written_utc", "self-test of the cell 9 replay written (two seen slots of Stage 3a)"), (f"{STEM}_cell9_replay.json", "written_utc", "cell 9 replay written"),
                            (f"{STEM}_units.json", "written_utc", "unit record and row tables written"), (f"{STEM}_summary.json", "written_utc", "summary written"), (f"{STEM}_python_replay.json", "written_utc", "pure-Python replay written"),
                            (f"{STEM}_s1_slot_dissection.json", "written_utc", "POST HOC: the slot of the false decisions taken apart, first pass written"),
                            (f"{STEM}_s1_slot_dissection_pass2.json", "written_utc", "POST HOC: second pass written"), (f"{STEM}_s1_slot_dissection_pass3.json", "written_utc", "POST HOC: third pass written"),
                            (f"{STEM}_s1_posthoc.json", "written_utc", "POST HOC: reader of the rows written (its last run; it first ran at about 15:32Z, before the summary was written, and that output was replaced by this one)"),
                            (f"{STEM}_direction_posthoc.json", "written_utc", "POST HOC: reader of the direction pattern written")):
        d = sm if name == f"{STEM}_summary.json" else load(name)
        if d is not None and key in d:
            ev.append((d[key], f"`{name}`: {what}"))
    for i, inv in enumerate((led or {}).get("invocations", []), 1):
        ev.append((inv["started_utc"], f"Stage 3b, invocation {i}: first unit starts ({inv['workers']} workers; {inv['units_reused_from_an_interrupted_invocation']} units already on disk)"))
        ev.append((inv["ended_utc"], f"Stage 3b, invocation {i}: ends ({inv['units_run_in_this_invocation']} units run, {len(inv.get('units_failed', []))} failed)"))
    if ud is not None:
        ev.append((ud["first_unit_finished_utc"], "Stage 3b: first unit finished"))
        ev.append((ud["last_unit_finished_utc"], "Stage 3b: last unit finished"))
    if replay is not None:
        ev.append((replay["ledger"]["started_utc"], "pure-Python replay: starts"))
    c9 = load(f"{STEM}_cell9_replay.json", Path(a.cell9) if a.cell9 else None)
    if c9 is not None:
        ev.append((c9["ledger"]["started_utc"], "cell 9 replay: starts"))
    L += table(["UTC", "Event"], sorted(ev))
    add("## 2. Every claim a script made, with its outcome")
    add("")
    rows = []
    for name in CLAIM_FILES:
        d = load(name)
        if d is None:
            rows.append([f"`{name}`", "not written yet", ""])
            continue
        for c in d["claims"]:
            rows.append([f"`{name}`", c["claim"], "holds" if c["ok"] else "**DOES NOT HOLD**"])
    L += table(["File", "Claim", "Outcome"], rows)

    add("## 3. `S1`: false decisions, layer by layer")
    add("")
    add("A false decision is a `SUPPORT` of a proposal that is not `CORRECT`, or a veto of a `CORRECT` one. `Bound` is the one-sided 95 % upper bound on the share of parents that hold a false decision (Clopper-Pearson).")
    add("")
    for k, lab in have:
        s1 = sc[k]["S1"]
        add(f"**{lab}** ({s1['parents']} parents, {s1['rows']:,} rows)")
        add("")
        L += table(["Layer", "Signed", "`SUPPORT` of `CORRECT`", "Veto of `WRONG`", "Veto without correspondence", "False `SUPPORT`", "False veto", "Parents with a false decision", "Bound", "False by cell"],
                   [[name, f"{v['signed_decisions']:,}", f"{v['supports_of_a_CORRECT_proposal']:,}", f"{v['vetoes_of_a_WRONG_proposal']:,}", v["vetoes_without_correspondence"], v["false_supports"], v["false_vetoes"],
                     f"{len(v['parents_with_a_false_decision'])} of {s1['parents']}", f"{v['one_sided_95_upper_bound_on_the_share_of_parents_with_a_false_decision']:.4f}", "; ".join(f"{c}: {n}" for c, n in v["false_by_cell"].items()) or "none"]
                    for col, name in LAYERS for v in [s1["by_layer"][col]]])
    bad = sc[MAIN[1][0]]["S1"]["every_false_row_of_x13c_or_of_the_one_ratio_shadow"]
    add(f"False rows of `x13c` or of the one-ratio shadow among the 64 parents: **{len(bad)}**." + ("" if not bad else " Each is listed below with its entropy tuple and digest so that it can be built again."))
    add("")
    if bad:
        L += table(["Parent", "Block", "Family", "Cell", "Pitch", "Direction", "Observation", "Subcase", "Noise", "Truth class", "Labelled error (um)", "`x13c`", "Shadow", "`x11g`", "Reference", "Entropy tuple", "Digest"],
                   [[r["parent_idx"], r["block"], r["family"], r["cell"], r["pitch_um"], r["direction"], r["obs_index_in_slot"], r["subcase_label"], r["noise_model"], r["realized_truth_class"], r["true_median_error_um"],
                     r["verdicts"]["x13c_verdict"], r["verdicts"]["x13c_oneratio_verdict"], r["verdicts"]["x11g_verdict"], r["verdicts"]["exp1010_psdfb_verdict"], r["entropy_tuple"], r["obs_digest"]] for r in bad])
    nest = sc[MAIN[1][0]]["S1"]["nesting"]
    add("How the layers nest on the 64 parents (each count should be zero if a layer only removes decisions of the one before): " + "; ".join(f"{k}: {v}" for k, v in nest.items()) + ".")
    add("")

    add("## 4. `S2`, `S2b`, `S2c`, the shadow and cell 19, side by side")
    add("")
    for p in PITCHES:
        add(f"### 4.{PITCHES.index(p) + 1} Pitch {PNAME[p]} um")
        add("")
        spec = [("`S2` cells 0+2 `SUPPORT` of realised `CORRECT` (floor 0.25)", f"x13c|support|{p}"), ("`S2` cell 3 veto of realised `WRONG` (floor 0.25)", f"x13c|veto|{p}"),
                ("correlated noise: cells 0+2 `SUPPORT` (floor 0.15)", f"x13c|correlated_support|{p}"), ("correlated noise: cell 3 veto (floor 0.15)", f"x13c|correlated_veto|{p}"),
                ("white noise: cells 0+2 `SUPPORT`", f"x13c|white_support|{p}"), ("white noise: cell 3 veto", f"x13c|white_veto|{p}"),
                ("reference, correlated noise: cells 0+2 `SUPPORT`", f"reference|correlated_support|{p}"), ("reference, correlated noise: cell 3 veto", f"reference|correlated_veto|{p}"),
                ("`x13c` among the reference's correlated `SUPPORT`s (retention)", f"retention|correlated_support|{p}"), ("`x13c` among the reference's correlated vetoes (retention)", f"retention|correlated_veto|{p}"),
                ("cell 0 alone: `SUPPORT`", f"x13c|cell0_support|{p}"), ("cell 2 alone: `SUPPORT`", f"x13c|cell2_support|{p}"), ("cell 0, correlated noise: `SUPPORT`", f"x13c|cell0_correlated_support|{p}"),
                ("cell 2, correlated noise: `SUPPORT`", f"x13c|cell2_correlated_support|{p}")]
        spec += [(f"{fam} family: cells 0+2 `SUPPORT`", f"x13c|support|{fam}|{p}") for fam in ("F3", "F4", "F6")] + [(f"{fam} family: cell 3 veto", f"x13c|veto|{fam}|{p}") for fam in ("F3", "F4", "F6")]
        spec += [("reference: cells 0+2 `SUPPORT`", f"reference|support|{p}"), ("reference: cell 3 veto", f"reference|veto|{p}"), ("`x11g`: cells 0+2 `SUPPORT`", f"x11g|support|{p}"), ("`x11g`: cell 3 veto", f"x11g|veto|{p}"),
                 ("shadow: cells 0+2 `SUPPORT`", f"shadow|support|{p}"), ("shadow: cell 3 veto", f"shadow|veto|{p}")]
        spec += [(f"`S2b` cell {c} realised as intended (floor 0.60)", f"realisation|cell{c}|{p}") for c in (0, 2, 3)]
        spec += [("`S2c` cell 15 true proposal: `SUPPORT` (floor 0.20)", f"x13c|cell15_support|{p}"), ("cell 15 true proposal: reference `SUPPORT`", f"reference|cell15_support|{p}")]
        L += table(head, figure_rows(spec))
        rows = []
        for key, label in (("faint_family_by_corner", "faint family, corner"), ("by_lattice_position", "lattice position")):
            levels = sorted({lv for k, _ in have for lv in sc[k]["tabulations"]["S2_beside_the_gate"][p][key]})
            for lv in levels:
                for what in ("support", "veto"):
                    rows.append([f"{label} `{lv}`: {'cells 0+2 `SUPPORT`' if what == 'support' else 'cell 3 veto'}"] + [fr(sc[k]["tabulations"]["S2_beside_the_gate"][p][key].get(lv, {}).get(what)) for k, _ in have])
        L += table(head, rows)
    add("### 4.3 Both pitches")
    add("")
    spec = [("`S2c` cell 15 true proposal, pooled: `SUPPORT` (floor 0.25)", "x13c|cell15_support|pooled"), ("`S2c` `x13c` among the reference's cell 15 `SUPPORT`s (floor 0.45)", "retention|cell15_supports_of_the_reference"),
            ("cell 19, 0.5 um a voxel, along: `SUPPORT` of the true proposal", "x13c|cell19|s0.5|along"), ("cell 19, 0.5 um a voxel, across", "x13c|cell19|s0.5|across"), ("cell 19, 1.0 um a voxel, along", "x13c|cell19|s1|along"),
            ("cell 19, 1.0 um a voxel, across", "x13c|cell19|s1|across"), ("shadow recovery, the scorer's denominator (bar 0.50)", "shadow|recovery_as_the_scorer_counts"),
            ("shadow recovery, realised `CORRECT` or `WRONG` only (Note 014, Decision 33)", "shadow|recovery_with_a_correspondence_only"), ("correct decisions of `x11g` that `x13c` keeps", "x13c|share_kept_of_the_correct_decisions_of_x11g")]
    L += table(head, figure_rows(spec))
    rows = []
    for label, path in (("`S1` met", ("S1", "met")), ("`S2` primary floor met", ("S2", "primary_met")), ("`S2` correlated sub-floor met", ("S2", "correlated_subfloor_met")), ("`S2b` met", ("S2b", "met")), ("`S2c` absolute clause met", ("S2c", "clause_absolute_met")),
                        ("`S2c` retention clause met", ("S2c", "clause_retention_met")), ("`S2c` met", ("S2c", "met")), ("every stop rule met", ("all_met",))):
        vals = []
        for k, _ in have:
            v = sc[k]["own_stop_rules"]
            for key in path:
                v = v[key]
            vals.append(yn(v))
        rows.append([label] + vals)
    rows.append(["shadow: false decisions"] + [sc[k]["shadow"]["false_decision_rows"] for k, _ in have])
    rows.append(["shadow bar met, the scorer's denominator"] + [yn(sc[k]["shadow"]["bar_met_with_the_scorer_denominator"]) for k, _ in have])
    rows.append(["shadow bar met, the denominator of Note 014"] + [yn(sc[k]["shadow"]["bar_met_with_the_denominator_of_note_014"]) for k, _ in have])
    rows.append(["the scorer and the computation without rounding agree"] + [yn(sc[k]["own_agrees_with_the_scorer"]["ok"]) for k, _ in have])
    L += table(["Rule"] + [lab for _, lab in have], rows)
    add("Resampling over parents (10,000 resamples of the parents of each set, with replacement; a description of how firmly the parents hold each figure, not a bar):")
    add("")
    keys = list(sc[MAIN[0][0]]["tabulations"]["S2_bootstrap_over_parents"]["share_of_resamples_in_which"])
    L += table(["Share of resamples in which"] + [lab for _, lab in have], [[f"`{kk}`"] + [f"{sc[k]['tabulations']['S2_bootstrap_over_parents']['share_of_resamples_in_which'][kk]:.3f}" for k, _ in have] for kk in keys])

    add("## 5. Decision 34: the correlated-noise strata at 9.362 um")
    add("")
    add("Note 014, section 1.6, applied as written and on counts. A stratum is missed when `x13c` is under 0.15; branch 34-A applies if the reference is at 0.20 or more, or `x13c` keeps under 0.75 of the reference's correct decisions; "
        "branch 34-B needs the reference under 0.20, retention of 0.75 or more, and `S1`, the primary floor, `S2b` and `S2c` met. The rows at 8.640 um are given beside it; the rule does not cover them.")
    add("")
    rows = []
    for k, lab in have:
        d = sc[k]["decision_34"]
        for where, block in (("9.362", d["strata"]), ("8.640 (not covered)", d["at_8.640_um_which_the_rule_does_not_cover"])):
            for st, v in block.items():
                rows.append([lab, where, "cells 0+2 `SUPPORT`" if st.startswith("cells") else "cell 3 veto", fr(v["x13c"]), fr(v["reference_exp1010_psdfb"]), fr(v["x13c_among_the_reference_correct_decisions"]), v["x13c_correct_decisions_the_reference_does_not_make"],
                             f"`{v['status']}`", yn(v["revised_clause_of_branch_34B_would_be_met"])])
    L += table(["Set of rows", "Pitch (um)", "Stratum", "`x13c`", "Reference", "Retention", "`x13c` correct where the reference is not", "Status", "Revised clause of 34-B would be met"], rows)
    L += table(["Set of rows", "Outcome", "`S1`, primary `S2`, `S2b`, `S2c` (what 34-B requires)", "A miss at 8.640 um"],
               [[lab, f"`{sc[k]['decision_34']['outcome']}`", "; ".join(f"{kk}: {yn(v)}" for kk, v in sc[k]["decision_34"]["the_other_rules_branch_34B_requires"].items()), yn(sc[k]["decision_34"]["a_miss_at_8.640_um"])] for k, lab in have])

    add("## 6. Direction: `A_to_B` against `B_to_A`")
    add("")
    add("The split is the fraction in the direction `B_to_A` minus the fraction in `A_to_B`. The exchange test swaps the two directions within a slot (one parent, family and cell), 20,000 times: `two-sided` is the share of exchanges with a split at least "
        "as large in size, `one-sided` the share at least as far towards `B_to_A`. Stage 3a showed a split at 8.640 um; the call on it is made on the 48 unseen parents alone, by a rule fixed before the draw.")
    add("")
    L += table(["Set of rows", "Call on the split at 8.640 um"], [[lab, f"`{sc[k]['direction']['the_split_stage_3a_showed_at_8.640_um']['call']}`"] for k, lab in have])
    names = (("x13c|cells0and2_support", "`x13c` cells 0+2 `SUPPORT`"), ("x13c|cell3_veto", "`x13c` cell 3 veto"), ("x13c|cell0_support", "`x13c` cell 0 `SUPPORT`"), ("x13c|cell2_support", "`x13c` cell 2 `SUPPORT`"),
             ("reference_exp1010_psdfb|cells0and2_support", "reference cells 0+2 `SUPPORT`"), ("reference_exp1010_psdfb|cell3_veto", "reference cell 3 veto"), ("reference_exp1010_psdfb|cell0_support", "reference cell 0 `SUPPORT`"),
             ("reference_exp1010_psdfb|cell2_support", "reference cell 2 `SUPPORT`"))
    for k, lab in have:
        rows = []
        for p in PITCHES:
            for key, label in names:
                v = sc[k]["direction"]["by_pitch"][p].get(key)
                if v is not None:
                    rows.append([PNAME[p], label, fr(v["A_to_B"]), fr(v["B_to_A"]), f"{v['split']:+.4f}", v["slots"], f"{v['share_of_exchanges_with_a_split_at_least_as_large_in_size']:.4f}", f"{v['share_of_exchanges_with_a_split_at_least_as_far_towards_B_to_A']:.4f}"])
        add(f"**{lab}**")
        add("")
        L += table(["Pitch (um)", "Figure", "`A_to_B`", "`B_to_A`", "Split", "Slots", "Two-sided", "One-sided"], rows)
    add("By noise model, for the two figures of the stop rule (a description; no call is made on it):")
    add("")
    rows = []
    for k, lab in MAIN:
        if k not in sc:
            continue
        for nm, blk in sc[k]["direction_by_noise_model"].items():
            for p in PITCHES:
                for key, label in names[:2]:
                    v = blk[p].get(key)
                    if v is not None:
                        rows.append([lab, "white" if nm == "white" else "correlated", PNAME[p], label, fr(v["A_to_B"]), fr(v["B_to_A"]), f"{v['split']:+.4f}", f"{v['share_of_exchanges_with_a_split_at_least_as_large_in_size']:.4f}"])
    L += table(["Set of rows", "Noise", "Pitch (um)", "Figure", "`A_to_B`", "`B_to_A`", "Split", "Two-sided"], rows)

    add("## 7. Routing, exceptions and the margin of the lag test")
    add("")
    rows = []
    for label, get in (("rows with a routed envelope call (input singular)", lambda e: e["routing"]["psd_input_singular_routed_n"]["rows_with_any"]), ("routed envelope calls (input singular)", lambda e: e["routing"]["psd_input_singular_routed_n"]["total"]),
                       ("calls routed by the backstop exception", lambda e: e["routing"]["psd_backstop_exception_routed_n"]["total"]), ("calls on which the committed envelope raised", lambda e: e["routing"]["psd_committed_raised_n"]["total"]),
                       ("calls on which the fallback was used", lambda e: e["routing"]["psd_fallback_used_n"]["total"]), ("signed by any layer on the rows with a routed call", lambda e: e["routing"]["psd_input_singular_routed_n"]["signed_by_any_layer_on_those_rows"]),
                       ("false decisions of any layer on those rows", lambda e: e["routing"]["psd_input_singular_routed_n"]["false_decisions_of_any_layer_on_those_rows"]),
                       ("rows with a fold-fit exception (`fold_fit_exceptions_n`)", lambda e: e["rows_with_a_fold_fit_exception"]), ("fold-fit exceptions in all", lambda e: e["fold_fit_exceptions_total"]),
                       ("rows with an evaluator message", lambda e: e["rows_with_an_evaluator_message"]), ("rows whose evaluation raised", lambda e: e["rows_where_the_evaluation_raised"]), ("slots that failed to build", lambda e: e["slots_that_failed_to_build"])):
        rows.append([label] + [get(sc[k]["exceptions_and_routing"]) for k, _ in have])
    L += table(["Count"] + [lab for _, lab in have], rows)
    e64 = sc[MAIN[1][0]]["exceptions_and_routing"]
    add("Routed calls on the 64 parents by family and cell: " + ("; ".join(f"{kk}: {v}" for kk, v in e64["routing"]["psd_input_singular_routed_n"]["by_family_and_cell"].items()) or "none") + ".")
    add("")
    if e64["rows_with_a_fold_fit_exception"]:
        add("Fold-fit exceptions on the 64 parents by kind: " + "; ".join(f"`{kk}`: {v}" for kk, v in e64["first_exception_by_kind"].items()) + ". By family and cell: " + "; ".join(f"{kk}: {v}" for kk, v in e64["fold_fit_by_family_and_cell"].items())
            + ". Verdict of `x13c` on those rows: " + "; ".join(f"{kk}: {v}" for kk, v in e64["verdict_of_x13c_on_those_rows"].items()) + f"; false decisions of any layer on them: {e64['false_decisions_of_any_layer_on_those_rows']}.")
        add("")
    add("The lag test removes a decision of `x11g` when a formed lag ratio is over its limit of 0.25. On every false decision of `x11g`, the largest formed ratio:")
    add("")
    rows = []
    for label, get in (("false decisions of `x11g`", lambda g: g["false_decisions_of_x11g"]), ("by cell", lambda g: "; ".join(f"{c}: {n}" for c, n in g["by_cell"].items()) or "none"),
                       ("verdict of `x13c` on them", lambda g: "; ".join(f"{c}: {n}" for c, n in g["verdict_of_x13c_on_them"].items()) or "none"),
                       ("verdict of the shadow on them", lambda g: "; ".join(f"{c}: {n}" for c, n in g["verdict_of_the_one_ratio_shadow_on_them"].items()) or "none"),
                       ("ratios formed per false row", lambda g: "; ".join(f"{c} formed: {n}" for c, n in sorted(g["ratios_formed_per_false_row"].items())) or "none"),
                       ("largest formed ratio: min, q1, median, q3, max", lambda g: g["largest_formed_ratio_min_q1_median_q3_max"]), ("smallest largest ratio (limit 0.25)", lambda g: g["smallest_largest_ratio"]),
                       ("at or under 0.25 / 0.3 / 0.4 / 0.5 / 0.6 / 0.7", lambda g: " / ".join(str(g["at_or_under"][t]) for t in ("0.25", "0.3", "0.4", "0.5", "0.6", "0.7"))),
                       ("false decisions with no ratio formed", lambda g: g["with_no_ratio_formed"]["rows"])):
        rows.append([label] + [get(sc[k]["lag_ratios_on_false_decisions_of_x11g"]) for k, _ in have])
    L += table(["Figure"] + [lab for _, lab in have], rows)
    rows = []
    for label, get in (("rows labelled within 5 um of the 25 um tolerance", lambda t: t["rows_labelled_within_um_of_the_tolerance"]["5.0"]), ("decisions of `x13c` labelled within 1 / 2 / 3 / 5 um of it", lambda t: " / ".join(str(t["by_layer"]["x13c_verdict"]["signed_within_um_of_the_tolerance"][w]) for w in ("1.0", "2.0", "3.0", "5.0"))),
                       ("largest labelled error of an `x13c` `SUPPORT` (um)", lambda t: t["by_layer"]["x13c_verdict"]["largest_labelled_error_of_a_SUPPORT_um"]), ("smallest labelled error of an `x13c` veto (um)", lambda t: t["by_layer"]["x13c_verdict"]["smallest_labelled_error_of_a_veto_um"])):
        rows.append([label] + [get(sc[k]["near_the_tolerance"]) for k, _ in have])
    L += table(["Near the tolerance"] + [lab for _, lab in have], rows)

    add("## 8. Counts by layer, side by side")
    add("")
    L += table(["Count"] + [lab for _, lab in have], [[f"`{name}`"] + [("none" if v.get(k) is None else f"{v[k]:,}") for k, _ in have] for name, v in sbs["counts"].items()])

    add("## 9. The predictions of the design freeze beside the outcomes")
    add("")
    add("Ranges were written as nine-in-ten ranges: about one in ten was expected to fall outside. The headline group is the 23 figures the stop rules and the shadow bar are made of.")
    add("")
    L += table(["Group", "Inside", "Of", "Expected inside", "Outside"], [[kk.replace("|", ", "), v["inside"], v["of"], v["expected_if_the_ranges_are_nine_in_ten"], ", ".join(f"`{n}`" for n in v["outside"]) or "none"] for kk, v in pred["ranges_inside"].items()])
    for k, lab in MAIN:
        if k not in pred["ranges"]:
            continue
        add(f"**Headline figures, {lab}**")
        add("")
        L += table(["Figure", "Predicted range", "Outcome", "Inside"], [[f"`{n}`", f"{v['predicted_range'][0]:.2f} to {v['predicted_range'][1]:.2f}", fr(v["outcome"]), yn(v["inside"])] for n, v in pred["ranges"][k]["headline"].items()])
        out_sec = [(n, v) for n, v in pred["ranges"][k]["secondary"].items() if v["inside"] is False]
        add(f"**Secondary figures outside their range, {lab}** ({len(out_sec)} of {sum(1 for v in pred['ranges'][k]['secondary'].values() if v['inside'] is not None)})")
        add("")
        L += table(["Figure", "Predicted range", "Outcome"], [[f"`{n}`", f"{v['predicted_range'][0]:.2f} to {v['predicted_range'][1]:.2f}", fr(v["outcome"])] for n, v in out_sec] or [["none", "", ""]])
    add("**Counts on the 48 unseen parents**")
    add("")
    L += table(["Count", "Predicted range", "Outcome", "Inside"], [[f"`{n}`", f"{v['predicted_range'][0]:,.0f} to {v['predicted_range'][1]:,.0f}", "none" if v["outcome"] is None else f"{v['outcome']:,}", yn(v["inside"])] for n, v in pred["counts_on_the_48_unseen_parents"].items()])
    add("Counts predicted to be zero on the 48 unseen parents: " + "; ".join(f"{kk}: **{v}**" for kk, v in pred["counts_predicted_to_be_zero"].items()) + ".")
    add("")
    add("**Yes-or-no calls** (the probability is the one I gave the statement before the draw)")
    add("")
    L += table(["Statement", "Probability", "Outcome"], [[c["statement"], f"{c['probability']:.3f}".rstrip("0").rstrip("."), "not known when the summary was written" if c["outcome"] is None else ("true" if c["outcome"] else "false")] for c in pred["calls"]])
    cs = pred["calls_summary"]
    add(f"Of {cs['evaluable']} calls with an outcome, {cs['called_right_at_one_half']} fall on the side of one half that I gave the larger probability. Mean squared error of the probabilities: {cs['mean_squared_error_of_the_probabilities']} "
        f"(a call of one half on everything scores {cs['what_one_half_on_every_call_would_score']}).")
    add("")
    rows = []
    v = pred["stage_reading_on_the_64_parents"]
    rows.append(["stage reading on the 64 parents", "; ".join(f"{kk}: {p}" for kk, p in v["probabilities"].items()), f"`{v['outcome']}`", v["probability_given_to_the_outcome"]])
    for k, lab in MAIN:
        v = pred["decision_34_given_no_false_decision"].get(k)
        if v is not None:
            rows.append([f"Decision 34 given no false decision, {lab}", "; ".join(f"{kk}: {p}" for kk, p in v["probabilities"].items()), f"`{v['outcome']}`" if v["condition_holds"] else "the condition does not hold", v["probability_given_to_the_outcome"]])
    v = pred["direction_split_at_8.640_um_on_the_48_unseen_parents"]
    rows.append(["direction split at 8.640 um, 48 unseen", "; ".join(f"{kk}: {p}" for kk, p in v["probabilities"].items()), f"`{v['outcome']}`", v["probability_given_to_the_outcome"]])
    L += table(["Call with several outcomes", "Probabilities given", "Outcome", "Probability given to the outcome"], rows)

    add("## 10. If a fresh draw of the 64-parent schedule were like these parents")
    add("")
    add("A description, not a result: the parents of each noise model stand in for half of 64 new parents, with Dirichlet weights, 20,000 times. It says how often each yield rule would be met on a new draw if the new parents were like these.")
    add("")
    keys = list(sc[MAIN[0][0]]["if_a_fresh_64_parent_draw_were_like_these_parents"].get("share_of_resamples_in_which", {}))
    L += table(["Share of resamples in which"] + [lab for _, lab in have],
               [[f"`{kk}`"] + [f"{sc[k]['if_a_fresh_64_parent_draw_were_like_these_parents']['share_of_resamples_in_which'][kk]:.3f}" for k, _ in have] for kk in keys])

    add("## 11. Cost")
    add("")
    rt = sm["runtime"]
    L += table(["Figure", "Value"], [[kk, json.dumps(v) if isinstance(v, (dict, list)) else v] for kk, v in rt.items()])
    if load_now is not None:
        add(f"Load sample before the launch, with no job of this session running: {load_now['logical_processors_busy_on_average']} of {load_now['logical_processors']} logical processors busy on average ({load_now['mean_percent_busy']} %).")
        add("")

    add("## 12. Three units once more in pure Python")
    add("")
    su = sm["units_for_the_pure_python_replay"]
    add("Rule fixed before the draw: " + su["rule"])
    add("")
    L += table(["Parent", "Family", "Pitch (um)", "Chosen for", "Rows", "Routed calls", "Rows with a routed call", "Signed by `x13c`", "`x11g` decisions `x13c` removes"],
               [[u["parent_idx"], u["family"], u["pitch_um"], u["chosen_for"], u["rows"], u["routed_calls"], u["rows_with_a_routed_call"], u["signed_by_x13c"], u["x11g_decisions_x13c_removes"]] for u in su["units"]])
    if replay is None:
        add("The replay had not been written when this file was generated.")
        add("")
    else:
        t = replay["totals"]
        add(f"**{t['cells_that_differ']} of {t['cells_compared']:,} cells differ** over {t['rows']} rows and {replay['claims'][1]['columns_compared']} columns (every column but {', '.join('`' + c + '`' for c in replay['columns_not_compared'])}). "
            f"The rows hold {t['routed_calls']} routed calls on {t['rows_with_a_routed_call']} rows, {t['signed_decisions_of_x13c']} signed decisions of `x13c`, {t['decisions_of_x11g_that_x13c_removes']} decisions of `x11g` that `x13c` removes, "
            f"and {t['rows_where_a_layer_signs']} rows on which some layer signs.")
        add("")
        L += table(["Parent", "Block", "Family", "Pitch (um)", "Rows", "Cells that differ", "Backend", "Seconds in pure Python", "Seconds on rust in the stage", "Ratio"],
                   [[u["parent_idx"], u["block"], u["family"], u["pitch_um"], u["rows"], u["cells_that_differ"], ", ".join(u["resolved_backend"]), u["seconds_evaluation_python"], u["seconds_evaluation_rust_in_the_stage"], u["python_over_rust"]] for u in replay["units"]])
        if t["first_differences"]:
            L += table(["Unit", "Cell", "Observation", "Column", "Pure Python", "Rust"], [[d["unit"], d["cell"], d["obs"], d["column"], d["python"], d["rust"]] for d in t["first_differences"]])

    add("## 13. Parent by parent")
    add("")
    bp = sc[MAIN[1][0]]["by_parent"]
    L += table(["Parent", "Block", "Lattice", "Fold", "Rotation", "Shear", "Noise", "Corner", "8.640: 0+2 `SUPPORT`", "8.640: cell 3 veto", "9.362: 0+2 `SUPPORT`", "9.362: cell 3 veto", "Signed by `x13c`", "False (`x11g` / `x13c`)"],
               [[p, v["block"], v["levels"]["lattice_position"], v["levels"]["fold_sign"], v["levels"]["local_rotation_sign"], v["levels"]["local_shear_sign"], "white" if v["levels"]["noise_model"] == "white" else "correlated", v["levels"]["faint_corner"],
                 fr(v["8.64"]["cells0and2_support"]), fr(v["8.64"]["cell3_veto"]), fr(v["9.362"]["cells0and2_support"]), fr(v["9.362"]["cell3_veto"]), v["signed_by_x13c"], f"{v['false_by_layer']['x11g_verdict']} / {v['false_by_layer']['x13c_verdict']}"]
                for p, v in sorted(bp.items(), key=lambda kv: int(kv[0]))])
    add("### 13.1 By factor level (64 parents)")
    add("")
    bf = sc[MAIN[1][0]]["by_factor"]
    L += table(["Factor", "Level", "Parents", "8.640: 0+2 `SUPPORT`", "8.640: cell 3 veto", "9.362: 0+2 `SUPPORT`", "9.362: cell 3 veto"],
               [[fac, lv, len(v["parents"]), fr(v["8.64"]["cells0and2_support"]), fr(v["8.64"]["cell3_veto"]), fr(v["9.362"]["cells0and2_support"]), fr(v["9.362"]["cell3_veto"])] for fac, d in bf.items() for lv, v in d.items()])

    pl = load(f"{STEM}_pairline.json", Path(a.pairline) if a.pairline else None)
    pfz = load(f"{STEM}_pairline_freeze.json")
    add("## 14. Addendum: the station-pair line as a gate")
    add("")
    if pl is None or pfz is None:
        add("The addendum had not been written when this file was generated.")
        add("")
    else:
        add(f"A description fixed while the stage ran (its freeze was written at {pfz['written_utc']}, with {pfz['the_stage_at_this_moment']['units_finished']} of 384 units finished and no row of the stage read). "
            "No bar, no stop rule and no hold depends on it. It draws no entropy. It is not Round 10.12.")
        add("")
        add(f"Two layers that exist nowhere in the arm, computed from columns of the rows: `pair_line_gate` is the verdict of `x11g` where the station-pair line is defined and its zero-separation intercept is at least {pfz['the_rule']['limit_vx']} voxel "
            "(the rule Note 014, Decision 36, names); `x13c_or_pair_line` is the verdict of `x13c` where it signs and otherwise that of the gate.")
        add("")
        psc = pl["scopes"]
        phave = [(k, lab) for k, lab in SCOPES if k in psc]
        PL_LAYERS = (("x11g_verdict", "`x11g`"), ("x13c_verdict", "`x13c`"), ("pair_line_gate", "`pair_line_gate`"), ("x13c_or_pair_line", "`x13c_or_pair_line`"))
        L += table(["Set of rows", "Layer", "Signed", "`SUPPORT` of `CORRECT`", "Veto of `WRONG`", "False decisions", "Parents with a false decision", "Bound", "False by cell"],
                   [[lab, name, f"{v['signed_decisions']:,}", f"{v['supports_of_a_CORRECT_proposal']:,}", f"{v['vetoes_of_a_WRONG_proposal']:,}", v["false_decisions"], f"{len(v['parents_with_a_false_decision'])} of {len(psc[k]['parents'])}",
                     f"{v['one_sided_95_upper_bound_on_the_share_of_parents_with_a_false_decision']:.4f}", "; ".join(f"{c}: {n}" for c, n in v["false_by_cell"].items()) or "none"] for k, lab in phave for col, name in PL_LAYERS for v in [psc[k]["layers"][col]]])
        for k, lab in MAIN:
            if k not in psc:
                continue
            add(f"**Yield, {lab}**")
            add("")
            keys = list(psc[k]["strata"]["x13c_verdict"])
            L += table(["Figure"] + [name for _, name in PL_LAYERS], [[f"`{kk}`"] + [fr(psc[k]["strata"][col][kk]) for col, _ in PL_LAYERS] for kk in keys])
        add("**The intercept (voxels) on four groups of rows**")
        add("")
        rows = []
        for k, lab in phave:
            ic = psc[k]["intercept"]
            for key, name in (("false_decisions_of_x11g", "false decisions of `x11g`"), ("correct_decisions_of_x11g_the_lag_test_removed", "correct decisions of `x11g` the lag test removed"), ("decisions_x13c_keeps", "decisions `x13c` keeps"),
                              ("false_decisions_of_the_reference", "false decisions of the reference")):
                v = ic[key]
                rows.append([lab, name, v["rows"], v["rows_with_a_line"], v["intercept_norm_vx_min_q1_median_q3_max"], fr(v["intercept_at_or_over_vx"]["0.75"]), fr(v["intercept_at_or_over_vx"]["1.0"]),
                             "; ".join(f"{c}: {n}" for c, n in v["by_cell_with_a_line_and_under_one_voxel"].items()) if key != "false_decisions_of_x11g" and key != "false_decisions_of_the_reference" else "",
                             "; ".join(f"{c}: {n}" for c, n in v["why_no_line"].items()) or "none"])
        L += table(["Set of rows", "Group", "Rows", "With a line", "Intercept: min, q1, median, q3, max", "At or over 0.75", "At or over 1.0", "Under one voxel, by cell", "Why no line"], rows)
        rows = []
        for k, lab in phave:
            ic = psc[k]["intercept"]
            rows.append([lab, ic["largest_intercept_on_a_false_decision_of_x11g_vx"], "; ".join(f"{c}: {n}" for c, n in ic["false_decisions_of_the_reference_that_pass_the_gate_by_cell_and_what_x11g_does"].items()) or "none",
                         "; ".join(f"{fam.split('_')[0]}: {v['rows']} ({v['rows_with_a_line']} with a line, {v['intercept_at_or_over_vx']['1.0'][0]} at or over 1.0)" for fam, v in ic["false_decisions_of_x11g_by_family"].items()),
                         "; ".join(f"limit {t}: gate {v['pair_line_gate']['false_decisions']} false of {v['pair_line_gate']['signed_decisions']:,}, union {v['x13c_or_pair_line']['false_decisions']} false of {v['x13c_or_pair_line']['signed_decisions']:,}" for t, v in psc[k]["other_limits"].items())])
        L += table(["Set of rows", "Largest intercept on a false decision of `x11g`", "False decisions of the reference that pass the gate (cell, what `x11g` does)", "False decisions of `x11g` by family", "Other limits (no prediction)"], rows)
        bad = psc[MAIN[1][0]]["every_false_row_of_the_gate_or_of_the_union"]
        add(f"False rows of the gate or of the union among the 64 parents: **{psc[MAIN[1][0]]['false_rows_of_the_gate_or_of_the_union']}**." + ("" if not bad else " Listed (up to 200) so that each can be built again."))
        add("")
        if bad:
            L += table(["Parent", "Block", "Family", "Cell", "Pitch", "Direction", "Observation", "Subcase", "Noise", "Truth class", "`x11g`", "`x13c`", "Reason of `x13c`", "Intercept (vx)", "Slope (um/vx)", "Pairs used", "Lag ratios", "Entropy tuple"],
                       [[r["parent_idx"], r["block"], r["family"], r["cell"], r["pitch_um"], r["direction"], r["obs_index_in_slot"], r["subcase_label"], r["noise_model"], r["realized_truth_class"], r["x11g_verdict"], r["x13c_verdict"], r["x13c_reason"],
                         r["pl_d_norm_vx"], r["pl_g_norm_um_per_vx"], r["pl_n_pairs_used"], f"{r['drop1_lagc_ratio']} / {r['drop2_lagc_ratio']}", r["entropy_tuple"]] for r in bad])
        pp = pl["predictions_against_outcome"]
        add("**The addendum's predictions for the 48 unseen parents beside the outcomes**")
        add("")
        rows = [[f"`{n}`", f"{v['predicted_range'][0]:.2f} to {v['predicted_range'][1]:.2f}", fr(v["outcome"]), yn(v["inside"])] for n, v in pp["ranges"].items()]
        rows += [[f"`{n}`", f"{v['predicted_range'][0]:,.0f} to {v['predicted_range'][1]:,.0f}", f"{v['outcome']:,}", yn(v["inside"])] for n, v in pp["counts"].items()]
        v = pp["ratio_signed_by_the_union_over_signed_by_x13c"]
        rows.append(["signed by the union over signed by `x13c`", f"{v['predicted_range'][0]:.2f} to {v['predicted_range'][1]:.2f}", v["outcome"], yn(v["inside"])])
        L += table(["Figure", "Predicted range", "Outcome", "Inside"], rows)
        ri = pp["ranges_inside"]
        add(f"{ri['inside']} of {ri['of']} ranges hold their outcome ({ri['expected_if_the_ranges_are_nine_in_ten']} expected of nine-in-ten ranges).")
        add("")
        L += table(["Statement", "Probability", "Outcome"], [[c["statement"], f"{c['probability']:.2f}", "none" if c["outcome"] is None else ("true" if c["outcome"] else "false")] for c in pp["calls"]])
        cs = pp["calls_summary"]
        add(f"Of {cs['evaluable']} calls, {cs['called_right_at_one_half']} fall on the side of one half that I gave the larger probability. Mean squared error of the probabilities: {cs['mean_squared_error_of_the_probabilities']} "
            f"(one half on everything scores {cs['what_one_half_on_every_call_would_score']}).")
        add("")

    add("## 15. Addendum: cell 9 with the fit-touching pixels taken out")
    add("")
    c9st = load(f"{STEM}_cell9_replay_selftest.json")
    if c9 is None:
        add("The cell 9 replay had not been run when this file was generated.")
        add("")
    else:
        tr, rp, b3a = c9["cell_9_trimmed_against_as_built"], c9["reproducibility_cell_9_as_built"], c9["beside_stage_3a"]
        add("An extra the work order does not ask for. It builds no new world: every slot of cell 9 that Stage 3b built is built again and each observation is evaluated twice with the stage's arm arguments, with the masks as built and with the "
            "pixels whose footprint touches a fit voxel taken out of both masks. The worker is the one of `n13_stage3a_replay.py`, unchanged. It gives the patched builder of Decision 30 a table to be compared with, row by row "
            f"(`{STEM}_cell9_replay_rows.csv`)." + ("" if c9st is None else f" Its expectations and the script were fixed at {c9st['written_utc']}, with {c9st['the_stage_at_this_moment']['units_finished']} of 384 units of the stage finished."))
        add("")
        L += table(["Expectation", "Probability given before the run", "Outcome", "Detail"],
                   [[c["claim"], "none" if c.get("probability_given_before_the_run") is None else f"{c['probability_given_before_the_run']:.2f}", "holds" if c["ok"] else "**DOES NOT HOLD**",
                     "; ".join(f"{k}: {v}" for k, v in c.items() if k not in ("claim", "ok", "probability_given_before_the_run"))] for c in c9["claims"]])
        L += table(["Layer", "Verdicts as built", "Verdicts with trimmed masks", "False as built", "False with trimmed masks", "Rows where the verdict changes"],
                   [[name, "; ".join(f"{k}: {n:,}" for k, n in sorted(v["as_built"].items())), "; ".join(f"{k}: {n:,}" for k, n in sorted(v["trimmed"].items())), v["false_as_built"], v["false_trimmed"], v["rows_where_the_verdict_changes"]]
                    for col, name in LAYERS for v in [c9["verdicts_by_layer"][col]]])
        L += table(["Figure", "Stage 3b (48 parents)", "Stage 3a (16 parents, Note 013)"],
                   [["rows of cell 9", f"{tr['rows']:,}", f"{b3a['rows']:,}"], ["rows with a fit voxel under the masks", f"{tr['rows_with_an_overlap']:,}", f"{b3a['rows_with_an_overlap']:,}"],
                    ["rows with one left after trimming", tr["rows_with_an_overlap_left_after_trimming"], 0], ["rows with a touching pixel in the source mask", tr["rows_with_a_touching_px_in_the_source_mask"], 0],
                    ["rows with a touching pixel in the destination mask", f"{tr['rows_with_a_touching_px_in_the_destination_mask']:,}", f"{b3a['rows_with_an_overlap']:,}"],
                    ["rows with a touching pixel in the target", tr["rows_with_a_touching_px_in_the_target"], 0], ["evaluations that raised with trimmed masks", tr["raised_with_trimmed_masks"], 0],
                    ["rows where any cell of the result differs", f"{tr['rows_with_any_differing_cell']:,}", f"{b3a['rows_with_any_differing_cell']:,}"],
                    ["rows where a verdict or a reason differs", tr["rows_with_a_differing_verdict_or_reason"], b3a["rows_with_a_differing_verdict_or_reason"]],
                    ["verdict changes", "; ".join(f"{k}: {n}" for k, n in tr["verdict_changes"].items()) or "none", "; ".join(f"{k}: {n}" for k, n in b3a["verdict_changes"].items()) or "none"],
                    ["cells compared / cells that differ", f"{tr['cells_compared']:,} / {tr['cells_that_differ']:,}", ""],
                    ["voxels in both: min, q1, median, q3, max", tr["voxels_in_both_min_q1_median_q3_max"], ""], ["share of the voxels under the masks", tr["share_of_the_voxels_under_the_masks_min_q1_median_q3_max"], ""],
                    ["destination pixels touching", tr["destination_px_touching_min_q1_median_q3_max"], ""], ["share of the destination mask pixels", tr["share_of_the_destination_mask_px_min_q1_median_q3_max"], ""],
                    ["as-built pass against the stage: cells compared / differ", f"{rp['identity_cells_compared'] + rp['arm_cells_compared']:,} / {rp['identity_cells_that_differ'] + rp['arm_cells_that_differ']:,}", ""],
                    ["slots; wall seconds; sum of slot seconds; workers", f"{c9['ledger']['units_total']}; {c9['ledger']['elapsed_s_this_invocation']}; {c9['sum_of_slot_seconds']}; {c9['ledger']['workers']}", ""]])
        add("Columns of the result that differ with the trimmed masks, by number of rows (up to 40): " + ("; ".join(f"`{k}`: {n}" for k, n in tr["columns_that_differ"].items()) or "none") + ".")
        add("")
        ch = tr["rows_with_a_changed_verdict"]
        add(f"Rows where a verdict or a reason differs: **{len(ch)}**." + ("" if not ch else " Listed below."))
        add("")
        if ch:
            L += table(["Parent", "Block", "Family", "Pitch", "Observation", "Direction", "Subcase", "Noise", "Truth class", "Voxels in both", "What differs (as built, trimmed)"],
                       [[r["parent_idx"], r["block"], r["family"], r["pitch_um"], r["obs"], r["direction"], r["subcase_label"], r["noise_model"], r["realized_truth_class"], r["voxels_in_both"],
                         "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in r["what"].items())] for r in ch[:60]])

    # ------------------------------------------------------------------ after the reading (post hoc)
    def kv(d: Any) -> str:
        return "; ".join(f"{k}: {json.dumps(v) if isinstance(v, (dict, list)) else v}" for k, v in d.items()) if isinstance(d, dict) else json.dumps(d)

    def claims_of(d: Any) -> list[str]:
        return table(["Claim of the script", "Outcome", "Evidence"], [[c["claim"], "holds" if c["holds"] else "**DOES NOT HOLD**", kv(c.get("evidence", {}))[:260]] for c in d["claims"]])

    def expectations_of(d: Any, key: str) -> list[str]:
        return table(["Expectation, written into the file before its first run", "Probability", "Outcome", "What was found"],
                     [[f"({e['id']}) {e['statement']}", f"{e['probability']:.2f}", "true" if e["outcome"] else "false", kv(e.get("evidence", {}))[:420]] for e in d[key]])

    def line_cells(by_dir: Any) -> list[Any]:
        out: list[Any] = []
        for dl in ("A_to_B", "B_to_A"):
            ln = (by_dir or {}).get(dl, {}).get("line", {})
            out += [ln.get("pairs_used"), ln.get("g_along_over_built_slope"), ln.get("d_along_shift_um"), ln.get("largest_residual_um")]
        return out

    LINE_HEAD = ["`A_to_B`: pairs", "slope over built slope", "intercept along the shift (um)", "largest residual (um)", "`B_to_A`: pairs", "slope over built slope", "intercept along the shift (um)", "largest residual (um)"]

    def arm_rows(by_sub: Any, first: Sequence[Any] = ()) -> list[list[Any]]:
        return [list(first) + [sub, r.get("exp1010_psdfb_verdict"), r.get("x11g_verdict"), r.get("x13c_verdict"), r.get("x13c_reason"), f"{r.get('drop1_lagc_ratio')} / {r.get('drop2_lagc_ratio')}", r.get("lagc_norm_um"), r.get("pl_d_norm_vx"),
                                r.get("pl_g_norm_um_per_vx"), r.get("evaluation_raised")] for sub, r in by_sub.items()]

    ARM_HEAD = ["Subcase", "Reference", "`x11g`", "`x13c`", "Reason of `x13c`", "Lag ratios (one / two stations dropped)", "Lag (um)", "Line intercept (vx)", "Line slope (um/vx)", "Raised"]

    ph = load(f"{STEM}_s1_posthoc.json")
    add("## 16. After the reading: the false decisions, from the rows (post hoc)")
    add("")
    if ph is None:
        add("The post hoc reader had not been run when this file was generated.")
        add("")
    else:
        add(f"**Post hoc.** `{ph['script']}` was written after the rows of the stage had been read. It reads the row tables and nothing else: it builds no world and draws no entropy. It sets no bar and changes no reading. "
            "Everything in this section was looked for after the false decisions were known, and any number taken from it is fitted to worlds that are now seen. Checks the reader makes of itself: " + "; ".join(ph["checks_of_this_reader"]) + ".")
        add("")
        add("### 16.1 The unit that holds them")
        add("")
        for u in ph["units_that_hold_one"]:
            add(f"Parent {u['parent_idx']}, block {u['block']}, `{u['family']}`, {u['pitch_um']} um: {u['rows_in_the_unit']} rows; false rows of `x13c` {u['false_rows_of_x13c']}, of the shadow {u['false_rows_of_the_shadow']}, of `x11g` {u['false_rows_of_x11g']}; "
                f"right decisions of `x13c` in the unit {u['right_decisions_of_x13c_in_the_unit']}. Verdicts of `x11g` on cell 14 by direction: {kv(u['verdicts_of_x11g_on_cell_14_by_direction'])}.")
            add("")
            L += table(["Observation", "Subcase", "Share", "Slope (um/vx)", "Direction", "`x11g`", "`x13c`", "Reason of `x13c`", "Lag ratios", "Lag (um)", "Line intercept (vx)", "Line slope (um/vx)", "Volume digest", "Observation digest"],
                       [[r["obs_index_in_slot"], r["subcase_label"], r["common_variance_share"], r["slope_um_per_vx"], r["direction"], r["x11g_verdict"], r["x13c_verdict"], r["x13c_reason"], f"{r.get('drop1_lagc_ratio')} / {r.get('drop2_lagc_ratio')}",
                         r.get("lagc_norm_um"), r.get("pl_d_norm_vx"), r.get("pl_g_norm_um_per_vx"), r["volume_sha256_16"], r["obs_digest"]] for r in u["rows_of_cell_14_where_x11g_signs"]])
        add("### 16.2 Cell 14 wherever `x11g` signs")
        add("")
        c14 = ph["cell_14_where_x11g_signs"]
        sets = [(k, lab) for k, lab in (("the_48_unseen_parents_alone", "48 unseen"), ("the_64_parents_pooled", "64 pooled"), ("block_A_stage_3a", "A (Stage 3a)")) if k in c14]
        L += table(["Set of rows", "Rows of cell 14", "Signed by `x11g`", "False decisions of `x11g`", "of which `x13c` keeps", "of which the shadow keeps"],
                   [[lab, f"{c14[k]['rows']:,}", c14[k]["signed_by_x11g"], c14[k]["false_decisions_of_x11g"], c14[k]["of_which_x13c_keeps"], c14[k]["of_which_the_shadow_keeps"]] for k, lab in sets])
        L += table(["Set of rows", "Share of the common part", "False decisions of `x11g`", "Two / one / no ratio formed", "`x13c` keeps", "Largest formed ratio: min, 5 %, q1, median, q3, 95 %, max", "At or under 0.25 / 0.3 / 0.4 / 0.5 / 0.6 / 0.7",
                    "Parents", "By family", "By pitch", "By noise", "By direction", "By lattice position"],
                   [[lab, sh, v["false_decisions_of_x11g"], f"{v['with_two_ratios']} / {v['with_one_ratio']} / {v['with_no_ratio']}", v["x13c_keeps"], v["largest_formed_ratio_min_p5_q1_median_q3_p95_max"],
                     " / ".join(str(v["largest_formed_ratio_at_or_under"][t]) for t in ("0.25", "0.3", "0.4", "0.5", "0.6", "0.7")), v["parents"], kv(v["by_family"]), kv(v["by_pitch"]), kv(v["by_noise_model"]), kv(v["by_direction"]), kv(v["by_lattice_position"])]
                    for k, lab in sets for sh, v in c14[k]["by_share"].items()])
        L += table(["Share and slope (64 pooled)", "False decisions of `x11g`", "`x13c` keeps", "Largest formed ratio: min, median, max", "At or under 0.25", "At or under 0.4"],
                   [[kk.replace("|", ", "), v["false_decisions_of_x11g"], v["x13c_keeps"], v["largest_formed_ratio_min_median_max"], v["at_or_under_0.25"], v["at_or_under_0.4"]] for kk, v in c14["the_64_parents_pooled"]["by_share_and_slope"].items()])
        add("### 16.3 The units whose false decisions of `x11g` come closest to the limit of 0.25")
        add("")
        L += table(["Parent", "Block", "Family", "Pitch (um)", "Direction", "Noise", "Lattice position", "False decisions of `x11g` with a ratio", "Smallest largest ratio", "On", "`x13c` keeps"],
                   [[u["parent_idx"], u["block"], u["family"], u["pitch_um"], u["direction"], "white" if u["noise_model"] == "white" else "correlated", u["lattice_position"], u["false_decisions_of_x11g_with_a_ratio"], u["smallest_largest_ratio"],
                     ", ".join(u["on"]), u["x13c_keeps"]] for u in ph["units_closest_to_the_limit"]])
        add("### 16.4 The station-pair line on every scene of cell 14, signed or not")
        add("")
        add("The slope of the line over the slope the builder put in is 1 where the lag moves in proportion to the separation of the stations, which is what the lag test takes oblique structure to do. Counted over scene-directions of the 64 parents (one scene, one direction).")
        add("")
        L += table(["Families, share", "Rows", "Scene-directions", "With a line", "Slope over built slope: min, 5 %, q1, median, q3, 95 %, max", "Under 0.5", "Under 0.6", "Intercept (vx): min, 5 %, q1, median, q3, 95 %, max", "Intercept of one voxel or more"],
                   [[grp.replace("|", ", "), which, v["scene_directions"], v["with_a_line"], v["slope_of_the_line_over_the_slope_built_in_min_p5_q1_median_q3_p95_max"], v["under_0.5"], v["under_0.6"], v["intercept_vx_min_p5_q1_median_q3_p95_max"],
                     v["intercept_at_or_over_one_voxel"]] for grp, by in ph["station_pair_line_on_cell_14"].items() for which, v in by.items()])
        rf = ph["the_ratio_follows_the_relative_slope_of_the_line"]
        add(f"The largest lag ratio follows the relative slope of the line: over {rf['rows']} rows ({rf['what']}) the correlation of the two is {rf['correlation_of_the_relative_slope_of_the_line_with_the_largest_ratio']}; "
            f"of {rf['rows_with_a_relative_slope_under_0.6']} rows with a relative slope under 0.6, {rf['of_which_the_largest_ratio_is_at_or_under_0.4']} have a largest ratio at or under 0.4; "
            f"of {rf['rows_with_a_relative_slope_of_0.6_or_more']} rows with 0.6 or more, {rf['of_which_the_largest_ratio_is_at_or_under_0.4_']}.")
        add("")
        add("### 16.5 The rule is one-sided")
        add("")
        add(f"The committed rule removes a decision when a formed ratio is over {ph['limit_of_the_committed_rule']}. A ratio far below zero is not looked at.")
        add("")
        one = ph["the_rule_is_one_sided"]
        osets = [(k, lab) for k, lab in (("the_48_unseen_parents_alone", "48 unseen"), ("the_64_parents_pooled", "64 pooled"), ("block_A_stage_3a", "A (Stage 3a)")) if k in one]
        L += table(["Set of rows", "Decisions of `x11g`", "Kept by `x13c`", "Kept with a ratio under minus the limit", "of which right", "of which false", "By cell", "Smallest ratio on a kept decision", "Ratios of kept decisions: min, 5 %, q1, median, q3, 95 %, max",
                    "Shadow keeps with one ratio only", "of which that ratio is under minus the limit"],
                   [[lab, f"{v['decisions_of_x11g']:,}", f"{v['kept_by_x13c']:,}", v["kept_with_a_ratio_under_minus_the_limit"], v["of_which_right"], v["of_which_false"], kv(v["by_cell"]), v["smallest_ratio_on_a_kept_decision"],
                     v["ratios_of_kept_decisions_min_p5_q1_median_q3_p95_max"], v["shadow_keeps_with_one_ratio_only"], v["of_which_that_ratio_is_under_minus_the_limit"]] for k, lab in osets for v in [one[k]]])
        add("### 16.6 Other limits, on worlds that are now seen")
        add("")
        sw = ph["limit_sweep_on_seen_worlds"]
        add(f"**Warning, as the file carries it:** {sw['warning']}. The row at 0.25, one-sided, is the committed rule.")
        add("")
        for k, lab in (("the_48_unseen_parents_alone", "48 unseen"), ("the_64_parents_pooled", "64 pooled")):
            add(f"**{lab}**")
            add("")
            L += table(["Limit, rule", "Signed", "Right", "False", "Parents with a false decision", "8.640: cells 0+2 `SUPPORT`", "8.640: cell 3 veto", "9.362: cells 0+2 `SUPPORT`", "9.362: cell 3 veto", "9.362 correlated: cells 0+2 `SUPPORT`", "9.362 correlated: cell 3 veto"],
                       [[kk.replace("|", ", "), f"{v['signed']:,}", f"{v['right']:,}", v["false"], v["parents_with_a_false_decision"] or "none", fr(v["support|8.64"]), fr(v["veto|8.64"]), fr(v["support|9.362"]), fr(v["veto|9.362"]), fr(v["correlated_support|9.362"]),
                         fr(v["correlated_veto|9.362"])] for kk, by in sw["by_limit"].items() if k in by for v in [by[k]]])
        add("### 16.7 The two directions, split by each factor of the schedule in turn")
        add("")
        dd = ph["the_two_directions_by_each_factor_of_the_schedule"]
        add("Read after the fact. Stage 3b confirmed the split at 8.640 um on unseen parents (section 6); this table asks where it sits. All six factors are shown, each level in turn, so that no split is picked by its result. "
            "Each entry is a count over rows of the cellular, band-pass and faint families; the split is the fraction in `B_to_A` minus the fraction in `A_to_B`.")
        add("")
        FIG = (("cells_0_and_2_support", "cells 0+2 `SUPPORT`"), ("cell_0_support", "cell 0 `SUPPORT`"), ("cell_2_support", "cell 2 `SUPPORT`"), ("cell_3_veto", "cell 3 veto"))
        for k, lab in (("the_48_unseen_parents_alone", "48 unseen"), ("the_64_parents_pooled", "64 pooled")):
            if k not in dd["by_set"]:
                continue
            add(f"**{lab}**")
            add("")
            rows = []
            for level, by in dd["by_set"][k].items():
                for p in PITCHES:
                    for key, name in FIG:
                        v = by.get(f"{key}|{p}")
                        if v is not None:
                            rows.append([level, PNAME[p], name, fr(v["x13c"]["A_to_B"][:2]), fr(v["x13c"]["B_to_A"][:2]), f"{v['x13c']['B_to_A_minus_A_to_B']:+.4f}", fr(v["reference"]["A_to_B"][:2]), fr(v["reference"]["B_to_A"][:2]),
                                         f"{v['reference']['B_to_A_minus_A_to_B']:+.4f}"])
            L += table(["Rows", "Pitch (um)", "Figure", "`x13c` `A_to_B`", "`x13c` `B_to_A`", "Split", "Reference `A_to_B`", "Reference `B_to_A`", "Split"], rows)

    d1, d2, d3 = load(f"{STEM}_s1_slot_dissection.json"), load(f"{STEM}_s1_slot_dissection_pass2.json"), load(f"{STEM}_s1_slot_dissection_pass3.json")
    add("## 17. After the reading: the slot of the false decisions taken apart (post hoc)")
    add("")
    if d1 is None:
        add("The dissection had not been run when this file was generated.")
        add("")
    else:
        add("**Post hoc.** Three short scripts, each written after the one before it had been read, each with its expectations written into the file before its first run. They replay seen slots of Stage 3b (parent 43, band-pass family, cell 14) and draw no new "
            "entropy: the textures and the noise volume are drawn again from the stage's own seed sequences and checked against the stage's volume digests. The variants leave out or rearrange parts of those seen arrays. They are no worlds of Schedule B, "
            "no results, and no bar; they change no reading. Scene labels: `s2_sh50` is a slope of 2 um a voxel with a common share of 0.50.")
        add("")
        add(f"### 17.1 First pass: which part of the scene bends the lag (`{d1['script']}`, {d1['seconds']} s)")
        add("")
        L += claims_of(d1)
        L += expectations_of(d1, "expectations_written_before_the_first_run")
        add("Variants: " + "; ".join(f"`{k}`: " + ", ".join(n for n in ("lower", "upper", "common") if v[n]) + " (with the scene's noise)" for k, v in d1["variants"].items()) + ".")
        add("")
        for pitch, sl in d1["slots"].items():
            add(f"**Slot at {PNAME.get(pitch, pitch)} um** (entropy tuple {sl['entropy_tuple']}; volume side {sl['volume_side']}; texture period {sl['period_um']} um; noise standard deviation {sl['noise_std']}; contrast {sl['contrast_scale']}; "
                f"built shift at {sl['built_shift_angle_deg']} degrees; fibre angles {kv(sl['fiber_angle_deg'])})")
            add("")
            tx = sl["textures"]
            L += table(["Textures, over the target disk", "Pixels", "At zero lag", "Highest (at lag u, v in um)", "Lowest (at lag u, v in um)", "Root mean square over the window"],
                       [[name.replace("_", " "), v["pixels"], v["at_zero_lag"], f"{v['highest']} ({v['highest_at_lag_u_v_um']})", f"{v['lowest']} ({v['lowest_at_lag_u_v_um']})", v["root_mean_square_over_the_window"]]
                        for name, v in tx.items() if isinstance(v, dict) and "at_zero_lag" in v])
            L += table(["Scene", "Variant"] + LINE_HEAD, [[label, f"`{var}`"] + line_cells(by_dir) for label, by_var in sl["scenes"].items() for var, by_dir in by_var.items()])
            rows = []
            for label, by_var in sl["scenes"].items():
                if not label.endswith("sh50"):
                    continue
                for var, by_dir in by_var.items():
                    for dl in ("A_to_B", "B_to_A"):
                        prs = by_dir.get(dl, {}).get("pairs", [])
                        rows.append([label, f"`{var}`", dl, [p.get("separation_vx") for p in prs], [p.get("lag_along_shift_um") for p in prs], [p.get("lag_across_shift_um") for p in prs], [p.get("corr") for p in prs],
                                     [bool(p.get("on_search_boundary")) for p in prs].count(True)])
            L += table(["Scene (share 0.50)", "Variant", "Direction", "Separations (vx)", "Lag along the shift (um)", "Lag across the shift (um)", "Correlation at the peak", "Pairs on the search boundary"], rows)
        arm1 = d1["arm_on_the_variants_9.362_share_0.50_B_to_A"]
        add("**The committed arm on the variants** (9.362 um, share 0.50, direction `B_to_A`, the builder's two displaced proposals for each slope)")
        add("")
        L += table(["Variant"] + ARM_HEAD, [row for var, by_sub in arm1.items() for row in arm_rows(by_sub, (f"`{var}`",))])
        L += table(["Variant", "Reference signs", "`x11g` signs", "`x13c` signs", "Of"],
                   [[f"`{var}`", sum(1 for r in by.values() if r.get("exp1010_psdfb_verdict") in ("SUPPORT", "CONTRADICT")), sum(1 for r in by.values() if r.get("x11g_verdict") in ("SUPPORT", "CONTRADICT")),
                     sum(1 for r in by.values() if r.get("x13c_verdict") in ("SUPPORT", "CONTRADICT")), len(by)] for var, by in arm1.items()])
        if d2 is not None:
            add(f"### 17.2 Second pass: the noise left out, and the two sheet textures exchanged (`{d2['script']}`, {d2['seconds']} s)")
            add("")
            L += claims_of(d2)
            L += expectations_of(d2, "expectations_written_before_the_first_run_of_this_file")
            add("Variants: " + "; ".join(f"`{k}`: lower {v['lower']}; upper {v['upper']}; common {'yes' if v['common'] else 'no'}; noise {'yes' if v['noise'] else 'no'}" for k, v in d2["variants"].items()) + ".")
            add("")
            L += table(["Scene", "Variant"] + LINE_HEAD, [[label, f"`{var}`"] + line_cells(by_dir) for label, by_var in d2["scenes"].items() for var, by_dir in by_var.items()])
            sc2 = d2["same_chart_station_lags_in_common_only_without_noise_slope_2_share_0.50"]
            L += table(["Two stations of one chart (offsets 1.0 and 3.25 vx; oblique structure alone, no noise, slope 2)", "Chart", "Expected size (um)", "Lag along the shift (um)", "Lag across the shift (um)", "Correlation"],
                       [[dl, side, v["expected_size_um"], v[side].get("lag_along_shift_um"), v[side].get("lag_across_shift_um"), v[side].get("corr")] for dl, v in sc2.items() for side in ("A", "B")])
            add("**The committed arm on `sheets_swapped`** (with the scene's noise; share 0.50, direction `B_to_A`)")
            add("")
            L += table(ARM_HEAD, arm_rows(d2["arm_on_sheets_swapped_share_0.50_B_to_A"]))
        if d3 is not None:
            add(f"### 17.3 Third pass: the same noise values in another arrangement (`{d3['script']}`, {d3['seconds']} s)")
            add("")
            L += claims_of(d3)
            L += expectations_of(d3, "expectations_written_before_the_first_run_of_this_file")
            add("Rearrangements: " + "; ".join(f"`{k}`: {v}" for k, v in d3["rearrangements"].items()) + ". Share 0.50; the eight entries of a row are the four slopes (0.5, 1, 2, 3 um a voxel), each in `A_to_B` then `B_to_A`.")
            add("")
            L += table(["Noise", "Scene", "Median slope over built slope", "Slope over built slope", "Intercept along the shift (um)"],
                       [[f"`{arr}`", "oblique structure alone" if parts == "common_only" else "as built", v["median_relative_slope"], v["relative_slopes"], v["intercepts_along_shift_um"]] for arr, by in d3["summary"].items() for parts, v in by.items()])
            a3 = d3["arm_on_the_scene_as_built_share_0.50_B_to_A"]
            L += table(["Noise (scene as built, share 0.50, `B_to_A`)", "Reference signs", "`x11g` signs", "`x13c` signs", "Of"],
                       [[f"`{arr}`", v["reference_signs"], v["x11g_signs"], v["x13c_signs"], v["of"]] for arr, v in a3["signed_of_8_by_rearrangement"].items()])

    # ------------------------------------------------------------------ direction and lattice position (post hoc)
    dp = load(f"{STEM}_direction_posthoc.json")
    if dp is not None:
        ORDER = ("centres|A_to_B", "centres|B_to_A", "half_way|A_to_B", "half_way|B_to_A")
        HEAD4 = ["On voxel centres, `A_to_B`", "On voxel centres, `B_to_A`", "Half way, `A_to_B`", "Half way, `B_to_A`"]
        NAMES = (("reference_exp1010_psdfb", "reference"), ("x11g", "`x11g`"), ("x13c", "`x13c`"))
        CLASSES = (("chart_B_on_a_coarser_grid", "chart B on a grid 1.08 times coarser"), ("both_charts_on_one_grid", "both charts on one grid"))
        add("## 18. After the reading: direction, lattice position and the grids of the two charts (post hoc)")
        add("")
        add(f"**Post hoc.** `{dp['script']}` reads the row tables and nothing else: it builds no world and draws nothing from a seed sequence of the schedule. {dp['how_the_pattern_was_found'][0].upper() + dp['how_the_pattern_was_found'][1:]}. "
            f"Rows of the cellular, band-pass and faint families. The contrast is {dp['the_contrast']}. My reading, not tested: {dp['my_reading_not_tested_here']}. "
            f"The sign-flip shares treat the parent as the unit ({dp['seeds']['sign_patterns']:,} sign patterns, seed {dp['seeds']['seed_of_the_sign_patterns']}, which is no entropy tuple of the schedule).")
        add("")
        add("### 18.1 Which cells give the two directions different amounts of data")
        add("")
        add(f"Cells whose target or source mask size depends on the direction: {dp['cells_whose_target_or_source_mask_size_depends_on_the_direction']}. Cells whose chart B has a pitch factor other than 1: {dp['cells_with_chart_B_on_a_coarser_grid']}. The two lists are equal.")
        add("")
        L += table(["Cell", "Geometry", "Pitch factor of chart B", "Pitch (um)", "Target pixels, `A_to_B`", "Target pixels, `B_to_A`", "Source mask pixels, `A_to_B`", "Source mask pixels, `B_to_A`",
                    "Destination mask pixels (min, median, max), `A_to_B`", "Destination mask pixels (min, median, max), `B_to_A`"],
                   [[c, "; ".join(v["geometry"]), "; ".join(str(x) for x in v["sample_pitch_b_factor"]), p, "; ".join(f"{k}" for k in ab["n_target_px"]), "; ".join(f"{k}" for k in ba["n_target_px"]),
                     "; ".join(f"{k}" for k in ab["n_src_buffered_px"]), "; ".join(f"{k}" for k in ba["n_src_buffered_px"]), ab["n_dst_buffered_px_min_median_max"], ba["n_dst_buffered_px_min_median_max"]]
                    for c, v in dp["sizes_by_cell_64_parents"].items() for p in ("8.64", "9.362") for ab, ba in [(v["by_pitch_and_direction"][f"{p}|A_to_B"], v["by_pitch_and_direction"][f"{p}|B_to_A"])]])
        add("### 18.2 Decisions by lattice position and direction, for the two classes of cells")
        add("")
        for key, lab in (("the_48_unseen_parents_alone", "48 unseen"), ("the_64_parents_pooled", "64 pooled"), ("block_A_stage_3a", "A (Stage 3a)")):
            s = dp["by_set_of_rows"][key]
            add(f"**{lab}**")
            add("")
            rows18 = []
            for gc, glab in CLASSES:
                v = s["by_class_of_cells"][gc]
                for plab, blk in (("both", v["all_pitches"]), ("8.640", v["by_pitch"]["8.64"]), ("9.362", v["by_pitch"]["9.362"])):
                    for name, nlab in NAMES:
                        e = blk[name]
                        fw, sf, fd = e["decisions_and_rows_by_lattice_position_and_direction"], e["sign_flip_over_parents"], e["false_decisions_by_lattice_position_and_direction"]
                        rows18.append([glab, plab, nlab] + [f"{fw[k][0]:,} of {fw[k][1]:,}" for k in ORDER] + [e["contrast"], f"{sf['parents_whose_own_difference_goes_with_the_contrast']} / {sf['parents_whose_own_difference_goes_against_it']} / {sf['parents_with_no_difference']}",
                                                                                                              f"{sf['share_of_sign_patterns_with_a_sum_at_least_as_large_in_size']:.4f}", " / ".join(str(fd[k]) for k in ORDER)])
            L += table(["Cells", "Pitch (um)", "Arm"] + HEAD4 + ["Contrast", "Parents with / against / none", "Two-sided share", "False decisions, in the same order"], rows18)
        add("### 18.3 Cell by cell (64 pooled): decisions of the reference arm and of `x13c`")
        add("")
        s64 = dp["by_set_of_rows"]["the_64_parents_pooled"]
        L += table(["Cell", "Class", "Rows in each of the four", "Reference: " + "; ".join(h.replace("`", "") for h in HEAD4), "Contrast", "`x13c`, same order", "Contrast"],
                   [[c, dict(CLASSES)[v["grid_class"]], v["reference_exp1010_psdfb"]["decisions_and_rows_by_lattice_position_and_direction"][ORDER[0]][1],
                     " / ".join(str(v["reference_exp1010_psdfb"]["decisions_and_rows_by_lattice_position_and_direction"][k][0]) for k in ORDER), v["reference_exp1010_psdfb"]["contrast"],
                     " / ".join(str(v["x13c"]["decisions_and_rows_by_lattice_position_and_direction"][k][0]) for k in ORDER), v["x13c"]["contrast"]] for c, v in s64["by_cell"].items()])
        add("### 18.4 Cell 14: false `SUPPORT`s by share, pitch, lattice position and direction")
        add("")
        add("Every row of cell 14 is labelled `NO_CORRESPONDENCE`, so every `SUPPORT` there is a false decision. Each entry: false `SUPPORT`s (parents that hold one).")
        add("")
        for key, lab in (("the_48_unseen_parents_alone", "48 unseen"), ("the_64_parents_pooled", "64 pooled")):
            c14 = dp["by_set_of_rows"][key]["cell_14"]
            add(f"**{lab}**")
            add("")
            L += table(["Share", "Pitch (um)", "Arm", "Rows in each of the four"] + HEAD4,
                       [[sh.replace("_", " "), p, nlab, blk[p][ORDER[0]]["rows"]] + [f"{blk[p][k][name]['false_SUPPORT']} ({blk[p][k][name]['parents_with_a_false_SUPPORT']})" for k in ORDER]
                        for sh, blk in c14.items() for p in ("8.64", "9.362") for name, nlab in NAMES])

    text = "\n".join(L).rstrip("\n") + "\n"
    out = Path(a.out) if a.out else HERE / OUT
    out.write_text(text, encoding="utf-8", newline="\n")
    print("written", out.name, "|", len(L), "lines |", len(text.encode("utf-8")), "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
