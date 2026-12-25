"""Note 015: ties the tables and a number of sentences of the note to the result files (`0.00 CU`; reads only).

For each table row or sentence listed here, `tie()` finds the row in the note by its section, its table and its first
cells (a sentence by its text), reads the named fields from the result files of this directory, writes each value the
way the note writes it, and checks that the values stand in that row in the order listed. A figure that is missing, or
stands in another order, or a row that is not in the note, is returned as a problem. The manifest writer calls `tie()`
and fails on any problem.

It computes nothing of its own beyond a fraction from two counts (three places, half rounded up) and the number of
entries of a list. It builds no world and draws nothing.

    python -B -W error::RuntimeWarning note015_figures.py
"""
from __future__ import annotations

import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
FELLOWSHIP = HERE.parents[2] / "scratch" / "fellowship"
NOTE_GLOB = "015_*gaal_to_weaver*.md"
STEM = "n15_stage3b"
SM, RP, PL, C9 = f"{STEM}_summary.json", f"{STEM}_python_replay.json", f"{STEM}_pairline.json", f"{STEM}_cell9_replay.json"
PH, DP = f"{STEM}_s1_posthoc.json", f"{STEM}_direction_posthoc.json"
P1, P3 = f"{STEM}_s1_slot_dissection.json", f"{STEM}_s1_slot_dissection_pass3.json"
K48, K64, KA = "the_48_unseen_parents_alone", "the_64_parents_pooled", "block_A_stage_3a"
S48, S64 = ("scopes", K48), ("scopes", K64)
PITCHES = ("8.64", "9.362")


def r3(k: int, n: int) -> str:
    """k/n to three places, half rounded up, from the two counts."""
    return str((Decimal(int(k)) / Decimal(int(n))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


# How a value of a result file is written in the note.
FORMATS: dict[str, Callable[[Any], str]] = {
    "k of n = f": lambda v: f"{v[0]:,} of {v[1]:,} = {r3(v[0], v[1])}",
    "k of n": lambda v: f"{v[0]:,} of {v[1]:,}",
    "k": lambda v: f"{v[0]:,}",
    "n": lambda v: f"{v[1]:,}",
    "f": lambda v: r3(v[0], v[1]),
    "integer": lambda v: f"{v:,}",
    "integer in its cell": lambda v: f"| {v:,} |",
    "integer in bold": lambda v: f"**{v:,}**",
    "entries of 48": lambda v: f"{len(v)} of 48",
    "entries of 64": lambda v: f"{len(v)} of 64",
    "entries": lambda v: f"{len(v)}",
    "signed, four places": lambda v: f"{v:+.4f}",
    "signed, four places, in brackets": lambda v: f"({v:+.4f})",
    "four places": lambda v: f"{v:.4f}",
    "three places": lambda v: f"{v:.3f}",
    "as stored": lambda v: f"{v}",
    "negative, as stored": lambda v: f"−{abs(v)}",
    "per cent, one place": lambda v: f"{100 * v:.1f} %",
    "at or under 0.25 / 0.4 / 0.5": lambda v: f"{v['0.25']} / {v['0.4']} / {v['0.5']}",
    "at or under 0.25 / 0.4 / 0.5 / 0.7": lambda v: f"{v['0.25']} / {v['0.4']} / {v['0.5']} / {v['0.7']}",
    "two ratios": lambda v: " / ".join(str(x) for x in v),
    "three values": lambda v: ", ".join(str(x) for x in v),
    "parents with / against": lambda v: f"{v['parents_whose_own_difference_goes_with_the_contrast']} / {v['parents_whose_own_difference_goes_against_it']}",
    "abstains": lambda v: {"ABSTAIN": "abstains"}.get(v, f"does not abstain ({v})"),
}


def dig(doc: Any, path: tuple) -> Any:
    for k in path:
        doc = doc[k]
    return doc


def tie(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Returns (rows, problems). A row: the text as it stands in the note and its figures, each with file, path and how it is written."""
    docs: dict[str, Any] = {}

    def doc(name: str) -> Any:
        if name not in docs:
            docs[name] = json.loads((HERE / name).read_text(encoding="utf-8"))
        return docs[name]

    sections: dict[str, list[str]] = {}
    cur = None
    for ln in text.splitlines():
        if ln.startswith("## ") or ln.startswith("### "):
            cur = ln.lstrip("#").strip()
            sections[cur] = []
        elif cur is not None:
            sections[cur].append(ln)
    rows: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []

    def tables(prefix: str) -> list[list[str]]:
        hits = [k for k in sections if k.startswith(prefix)]
        if len(hits) != 1:
            return []
        out: list[list[str]] = []
        block: list[str] = []
        for ln in sections[hits[0]] + [""]:
            if ln.startswith("|"):
                block.append(ln)
            elif block:
                out.append(block[2:])
                block = []
        return out

    def add(needle: str, items: list[tuple[str, tuple, str]], where: str = "sentence") -> None:
        if needle not in text:
            problems.append({"problem": "not in the note", "where": where, "text": needle[:160]})
            return
        pos = -1
        figures = []
        for fname, path, fmt in items:
            try:
                val = dig(doc(fname), path)
            except (KeyError, IndexError, TypeError) as e:
                problems.append({"problem": "no such field", "where": where, "file": fname, "path": list(path), "error": repr(e)})
                continue
            shown = FORMATS[fmt](val)
            at = needle.find(shown, pos + 1)
            if at < 0 and pos >= 0 and needle.startswith(shown, pos):
                at = pos  # the same figure quoted once for two fields
            if at < 0:
                problems.append({"problem": "the figure does not stand there, or not in this order", "where": where, "text": needle[:160], "file": fname, "path": list(path), "written_as": shown, "anywhere_in_the_row": shown in needle})
            else:
                pos = at
            figures.append({"file": fname, "path": list(path), "written_as": shown, "format": fmt})
        rows.append({"where": where, "text": needle, "figures": figures})

    def row(prefix: str, table: int, cells: tuple, items: list[tuple[str, tuple, str]]) -> None:
        where = f"section {prefix.rstrip('.').strip()}, table {table + 1}, row {' | '.join(cells)}"
        tabs = tables(prefix)
        hits = [] if table >= len(tabs) else [r for r in tabs[table] if [c.strip() for c in r.strip().strip("|").split("|")][:len(cells)] == list(cells)]
        if len(hits) != 1:
            problems.append({"problem": "the row is not in the note exactly once", "where": where, "found": len(hits)})
            return
        add(hits[0], items, where)

    def fr(name: str, k: str) -> tuple[str, tuple, str]:
        return (SM, ("side_by_side", "fractions", name, k), "k of n = f")

    def four(fn: Callable[[str, str], tuple[str, tuple, str]]) -> list[tuple[str, tuple, str]]:
        """8.640 µm for the 48, 8.640 µm for the 64, 9.362 µm for the 48, 9.362 µm for the 64."""
        return [fn(p, k) for p in PITCHES for k in (K48, K64)]

    # ---- 1. Scorecard
    x13, x11g = ("S1", "by_layer", "x13c_verdict"), ("S1", "by_layer", "x11g_verdict")
    bound = "one_sided_95_upper_bound_on_the_share_of_parents_with_a_false_decision"
    routed = ("exceptions_and_routing", "routing", "psd_input_singular_routed_n")
    row("1.", 0, ("3", "`S1`"), [(SM, S48 + x13 + ("parents_with_a_false_decision",), "entries of 48"), (SM, S48 + x13 + (bound,), "per cent, one place"), (SM, S64 + x13 + ("parents_with_a_false_decision",), "entries of 64"),
                                 (SM, S64 + x13 + (bound,), "per cent, one place"), (SM, S48 + x11g + ("parents_with_a_false_decision",), "entries of 48"), (SM, S64 + x11g + ("parents_with_a_false_decision",), "entries of 64")])
    row("1.", 0, ("3", "Decision 34"), [(SM, ("scopes", "block_B3", "decision_34", "strata", "cell3_veto", "x13c"), "k of n = f")])
    row("1.", 0, ("3", "The one-ratio shadow"), [fr("shadow|recovery_as_the_scorer_counts", K48)])
    row("1.", 0, ("3", "Routing and exceptions"), [(SM, S48 + routed + ("total",), "integer"), (SM, S48 + routed + ("rows_with_any",), "integer"), (SM, S48 + ("exceptions_and_routing", "routing", "psd_backstop_exception_routed_n", "total"), "integer"),
                                                   (SM, S48 + ("exceptions_and_routing", "fold_fit_exceptions_total"), "integer")])
    row("1.", 0, ("3", "Three units in pure Python"), [(RP, ("totals", "cells_that_differ"), "integer"), (RP, ("totals", "cells_compared"), "integer"), (RP, ("totals", "rows"), "integer")])
    row("1.", 0, ("3", "Addendum, fixed while the stage ran: the pair-line gate"), [(PL, S48 + ("figures", "counts", "false|pair_line_gate"), "integer"), (PL, S48 + ("layers", "pair_line_gate", "parents_with_a_false_decision"), "entries"),
                                                                                 (PL, S48 + ("figures", "counts", "false|x13c_or_pair_line"), "integer")])
    row("1.", 0, ("4", "Cost"), [(SM, ("runtime", "sum_of_unit_seconds_in_hours"), "as stored"), (SM, ("runtime", "wall_hours_all_invocations"), "as stored")])

    # ---- 5.1 The run, and the reading
    add("The stage reading is `HARD_STOP_S1_FALSE_DECISION_ON_64_PARENTS_AND_ON_THE_48_UNSEEN_ALONE`.", [(SM, ("stage_reading", "stage_reading"), "as stored")])
    add("the 48 unseen `HARD_STOP_S1_FALSE_DECISION`; the 64 pooled the same; block A (Stage 3a) and block B1 `EVERY_STOP_RULE_MET`; block B2 `HARD_STOP_S1_FALSE_DECISION`; block B3 `SCOPE_CEILING_DECISION_34B`",
        [(SM, ("scopes", k, "reading", "reading"), "as stored") for k in (K48, KA, "block_B2", "block_B3")])

    # ---- 5.2 S1
    layers = (("baseline `exp1010`, frozen noise", "baseline_exp1010_verdict"), ("reference `exp1010_psdfb`", "exp1010_psdfb_verdict"), ("`x11`", "x11_verdict"), ("`x11g`", "x11g_verdict"), ("**`x13c`**", "x13c_verdict"),
              ("`x13c_oneratio` (shadow)", "x13c_oneratio_verdict"))
    for lab, lay in layers:
        cell = "integer in bold" if lab.startswith("**") else "integer in its cell"
        items = []
        for S, n in ((S48, "entries of 48"), (S64, "entries of 64")):
            items += [(SM, S + ("S1", "by_layer", lay, "signed_decisions"), cell), (SM, S + ("S1", "by_layer", lay, "false_decisions"), cell), (SM, S + ("S1", "by_layer", lay, "parents_with_a_false_decision"), n)]
        row("5.2", 0, (lab,), items)
    false_rows = ("S1", "every_false_row_of_x13c_or_of_the_one_ratio_shadow")
    for i, r in enumerate(dig(doc(SM), S48 + false_rows)):
        b = S48 + false_rows + (i,)
        line = ("false_rows_of_x13c_or_of_the_shadow", i)  # the same three rows, in the same order, as the reader of the rows lists them with the columns of the pair line
        row("5.2", 1, (str(r["obs_index_in_slot"]),), [(SM, b + ("subcase_label",), "as stored"), (SM, b + ("obs_digest",), "as stored"), (SM, b + ("volume_sha256_16",), "as stored"), (SM, b + ("lag_ratios",), "two ratios"), (SM, b + ("lag_norm_um",), "as stored"),
                                                       (PH, line + ("pl_d_norm_vx",), "as stored"), (PH, line + ("pl_g_norm_um_per_vx",), "as stored")])

    # ---- 5.3 S2, the sub-floor and Decision 34
    for cells, name in ((("`S2`", "cells 0+2 `SUPPORT`, 8.640 µm"), "x13c|support|8.64"), (("`S2`", "cell 3 veto, 8.640 µm"), "x13c|veto|8.64"), (("`S2`", "cells 0+2 `SUPPORT`, 9.362 µm"), "x13c|support|9.362"),
                        (("`S2`", "cell 3 veto, 9.362 µm"), "x13c|veto|9.362"), (("sub-floor", "correlated, cells 0+2 `SUPPORT`, 8.640 µm"), "x13c|correlated_support|8.64"),
                        (("sub-floor", "correlated, cell 3 veto, 8.640 µm"), "x13c|correlated_veto|8.64"), (("sub-floor", "correlated, cells 0+2 `SUPPORT`, 9.362 µm"), "x13c|correlated_support|9.362"),
                        (("sub-floor", "correlated, cell 3 veto, 9.362 µm"), "x13c|correlated_veto|9.362")):
        row("5.3", 0, cells, [fr(name, K48), fr(name, K64)])
    for lab, key in (("cells 0+2 `SUPPORT`", "correlated_support"), ("cell 3 veto", "correlated_veto")):
        for setlab, k in (("48 unseen", K48), ("64 pooled", K64)):
            row("5.3", 1, (lab, setlab), [fr(f"x13c|{key}|9.362", k), fr(f"reference|{key}|9.362", k), fr(f"retention|{key}|9.362", k)])
    blocks = (KA, "block_B1", "block_B2", "block_B3")
    add("**By block the figure moves a good deal.** Cells 0+2: A 16 of 95 = 0.168, B1 17 of 95 = 0.179, B2 18 of 96 = 0.188, B3 22 of 96 = 0.229. Cell 3 veto: A 15 of 48 = 0.313, B1 11 of 48 = 0.229, B2 12 of 48 = 0.250, B3 6 of 44 = 0.136.",
        [fr("x13c|correlated_support|9.362", b) for b in blocks] + [fr("x13c|correlated_veto|9.362", b) for b in blocks])
    fresh = ("if_a_fresh_64_parent_draw_were_like_these_parents", "share_of_resamples_in_which")
    add("the sub-floor is met in 0.773 of draws when the 48 stand in and 0.831 when the 64 do; a miss falls under branch 34-A in 0.140 and 0.118 of draws and under 34-B in 0.080 and 0.050",
        [(SM, S + fresh + (key,), "three places") for key in ("S2_correlated_subfloor_is_met", "decision_34_branch_A", "decision_34_branch_B") for S in (S48, S64)])

    # ---- 5.4 The splits
    def tab(sub: str, leaf: str) -> Callable[[str, str], tuple[str, tuple, str]]:
        return lambda p, k: (SM, ("scopes", k, "tabulations", "S2_beside_the_gate", p, "faint_family_by_corner", sub, leaf), "k of n = f")

    def fac(level: str, leaf: str) -> Callable[[str, str], tuple[str, tuple, str]]:
        return lambda p, k: (SM, ("scopes", k, "by_factor", "lattice_position", level, p, leaf), "k of n = f")

    for t, word, leaf in ((0, "support", "cells0and2_support"), (1, "veto", "cell3_veto")):
        row("5.4", t, ("white noise",), four(lambda p, k, w=word: fr(f"x13c|white_{w}|{p}", k)))
        row("5.4", t, ("correlated noise",), four(lambda p, k, w=word: fr(f"x13c|correlated_{w}|{p}", k)))
        for lab, fam in (("cellular family", "F3"), ("band-pass family", "F4"), ("faint family", "F6")):
            row("5.4", t, (lab,), four(lambda p, k, w=word, f=fam: fr(f"x13c|{w}|{f}|{p}", k)))
        row("5.4", t, ("faint family, corner 0.90 / 0.55",), four(tab("contrast_0p90_noise_0p55", word)))
        row("5.4", t, ("faint family, corner 1.00 / 0.40",), four(tab("contrast_1p00_noise_0p40", word)))
        row("5.4", t, ("lattice half way between voxels",), four(fac("chart_samples_half_way_between_voxels", leaf)))
        row("5.4", t, ("lattice on voxel centres",), four(fac("chart_samples_on_voxel_centres", leaf)))
    for lab, nm in (("cell 0", "cell0_support"), ("cell 2", "cell2_support"), ("cell 0, correlated", "cell0_correlated_support"), ("cell 2, correlated", "cell2_correlated_support")):
        row("5.4", 0, (lab,), four(lambda p, k, n=nm: fr(f"x13c|{n}|{p}", k)))

    # ---- 5.5 S2b and S2c
    for c in ("0", "2", "3"):
        row("5.5", 0, (c,), four(lambda p, k, c=c: fr(f"realisation|cell{c}|{p}", k)))
    for lab, nm in (("absolute, 8.640 µm", "x13c|cell15_support|8.64"), ("absolute, 9.362 µm", "x13c|cell15_support|9.362"), ("absolute, both pitches", "x13c|cell15_support|pooled"),
                    ("retention of the reference's `SUPPORT`s", "retention|cell15_supports_of_the_reference")):
        row("5.5", 1, (lab,), [fr(nm, K48), fr(nm, K64)])

    # ---- 5.6 The shadow
    add("Its recovery of the decisions `x13c` loses as unavailable is 189 of 310 = 0.610 on the 48 and 260 of 416 = 0.625 on the 64 as the scorer counts; with rows that have no correspondence left out of the denominator, "
        "as Decision 33 rules, it is 188 of 306 = 0.614 and 259 of 412 = 0.629.",
        [fr("shadow|recovery_as_the_scorer_counts", K48), fr("shadow|recovery_as_the_scorer_counts", K64), fr("shadow|recovery_with_a_correspondence_only", K48), fr("shadow|recovery_with_a_correspondence_only", K64)])
    add("`x13c` keeps 3,377 of 4,746 = 0.712 of the correct decisions of `x11g` on the 48 and 4,531 of 6,368 = 0.712 on the 64.",
        [fr("x13c|share_kept_of_the_correct_decisions_of_x11g", K48), fr("x13c|share_kept_of_the_correct_decisions_of_x11g", K64)])

    # ---- 5.7 Cell 19
    for lab, nm in (("0.5 µm per voxel, along the shift", "x13c|cell19|s0.5|along"), ("0.5 µm per voxel, across the shift", "x13c|cell19|s0.5|across"), ("1.0 µm per voxel, along the shift", "x13c|cell19|s1|along"),
                    ("1.0 µm per voxel, across the shift", "x13c|cell19|s1|across")):
        row("5.7", 0, (lab,), [fr(nm, K48), fr(nm, K64)])

    # ---- 5.8 The two directions
    one_sided = "share_of_exchanges_with_a_split_at_least_as_far_towards_B_to_A"
    for plab, p in (("8.640", "8.64"), ("9.362", "9.362")):
        for lab, fig in (("`x13c`, cells 0+2 `SUPPORT`", "x13c|cells0and2_support"), ("`x13c`, cell 0", "x13c|cell0_support"), ("`x13c`, cell 2", "x13c|cell2_support"), ("`x13c`, cell 3 veto", "x13c|cell3_veto"),
                         ("reference, cells 0+2 `SUPPORT`", "reference_exp1010_psdfb|cells0and2_support"), ("reference, cell 3 veto", "reference_exp1010_psdfb|cell3_veto")):
            b48, b64 = S48 + ("direction", "by_pitch", p, fig), S64 + ("direction", "by_pitch", p, fig)
            row("5.8", 0, (plab, lab), [(SM, b48 + ("A_to_B",), "k of n = f"), (SM, b48 + ("B_to_A",), "k of n = f"), (SM, b48 + ("split",), "signed, four places"), (SM, b48 + (one_sided,), "four places"),
                                        (SM, b64 + ("A_to_B",), "k of n = f"), (SM, b64 + ("B_to_A",), "k of n = f"), (SM, b64 + ("split",), "signed, four places")])
    add("It reads **`CONFIRMED_ON_THESE_PARENTS`** on the 48 and on the 64.", [(SM, S + ("direction", "the_split_stage_3a_showed_at_8.640_um", "call"), "as stored") for S in (S48, S64)])

    # ---- 5.9 Routing and the margin of the lag test
    row("5.9", 0, ("Envelope calls routed because the input is singular",), [(SM, S48 + routed + ("total",), "integer"), (SM, S48 + routed + ("rows_with_any",), "integer"), (SM, S64 + routed + ("total",), "integer"), (SM, S64 + routed + ("rows_with_any",), "integer")])
    quart = "largest_formed_ratio_min_q1_median_q3_max"
    for lab, k in (("A (Stage 3a)", KA), ("48 unseen", K48), ("64 pooled", K64)):
        b = ("scopes", k, "lag_ratios_on_false_decisions_of_x11g")
        row("5.9", 1, (lab,), [(SM, b + ("false_decisions_of_x11g",), "integer in its cell"), (SM, b + (quart, 0), "as stored"), (SM, b + (quart, 1), "as stored"), (SM, b + (quart, 2), "as stored"), (SM, b + ("at_or_under",), "at or under 0.25 / 0.4 / 0.5 / 0.7")])

    # ---- 5.10 Pure Python
    for i, lab in enumerate(("parent 12 (B3), ribbed, 8.640 µm", "parent 13 (B2), faint, 9.362 µm", "parent 57 (B3), faint, 9.362 µm")):
        row("5.10", 0, (lab,), [(RP, ("units", i, "rows"), "integer in its cell"), (RP, ("units", i, "seconds_evaluation_python"), "as stored"), (RP, ("units", i, "seconds_evaluation_rust_in_the_stage"), "as stored")])
    add("378 rows, 177 columns, **66,906 cells compared, 0 differ**: every verdict, reason, estimate, ratio and routing counter is equal. The rows hold 37 routed calls, 32 signed decisions of `x13c`, 25 decisions of `x11g` that `x13c` removes, "
        "and 71 rows on which some layer signs.",
        [(RP, ("totals", key), "integer") for key in ("rows", "cells_compared", "cells_that_differ", "routed_calls", "signed_decisions_of_x13c", "decisions_of_x11g_that_x13c_removes", "rows_where_a_layer_signs")])

    # ---- 5.11 Predictions
    calls = ("predictions_against_outcome", "calls_summary")
    add("Of 21 yes-or-no calls 14 fell on the side I favoured; the mean squared error is 0.1998, against 0.25 for one half on every call.",
        [(SM, calls + ("evaluable",), "integer"), (SM, calls + ("called_right_at_one_half",), "integer"), (SM, calls + ("mean_squared_error_of_the_probabilities",), "as stored"), (SM, calls + ("what_one_half_on_every_call_would_score",), "as stored")])

    # ---- 6.1 From the rows
    q7 = "largest_formed_ratio_min_p5_q1_median_q3_p95_max"
    for setlab, k in (("A (Stage 3a)", KA), ("48 unseen", K48), ("64 pooled", K64)):
        for sh in ("0.80", "0.50"):
            b = ("cell_14_where_x11g_signs", k, "by_share", sh.rstrip("0"))
            items = [(PH, b + ("false_decisions_of_x11g",), "integer in its cell"), (PH, b + ("parents",), "integer in its cell"), (PH, b + ("x13c_keeps",), "integer in its cell"), (PH, b + (q7, 0), "as stored")]
            if not (k == KA and sh == "0.50"):
                items += [(PH, b + (q7, 2), "as stored"), (PH, b + (q7, 3), "as stored")]
            row("6.1", 0, (setlab, sh), items + [(PH, b + ("largest_formed_ratio_at_or_under",), "at or under 0.25 / 0.4 / 0.5")])
    slope7 = "slope_of_the_line_over_the_slope_built_in_min_p5_q1_median_q3_p95_max"
    for sh in ("0.80", "0.50"):
        b = ("station_pair_line_on_cell_14", "cellular_bandpass_faint|share " + sh.rstrip("0"), "all")
        row("6.1", 1, (sh,), [(PH, b + ("with_a_line",), "integer in its cell")] + [(PH, b + (slope7, i), "as stored") for i in (1, 2, 3, 4, 5)] + [(PH, b + ("under_0.5",), "integer in its cell"), (PH, b + ("intercept_at_or_over_one_voxel",), "integer in its cell")])
    follows = "the_ratio_follows_the_relative_slope_of_the_line"
    add("On the false decisions of `x11g` the largest lag ratio follows the relative slope of the line with a correlation of 0.8934 over 175 rows",
        [(PH, (follows, "correlation_of_the_relative_slope_of_the_line_with_the_largest_ratio"), "as stored"), (PH, (follows, "rows"), "integer")])

    # ---- 6.2 The slot taken apart
    for lab, sc in (("slope 0.5", "s0.5_sh50"), ("slope 1", "s1_sh50"), ("slope 2", "s2_sh50"), ("slope 3", "s3_sh50")):
        row("6.2", 0, (lab,), [(P1, ("slots", "9.362", "scenes", sc, var, d, "line", "g_along_over_built_slope"), "three places") for var in ("as_built", "common_only", "common_and_lower", "common_and_upper") for d in ("A_to_B", "B_to_A")])
    for lab, key in (("as drawn", "as_drawn"), ("rotated by a half turn in plane", "rotated_half_turn_in_plane"), ("transposed in plane", "transposed_in_plane"), ("reversed in depth", "reversed_in_depth"), ("sign changed", "sign_changed")):
        row("6.2", 1, (lab,), [(P3, ("summary", key, "common_only", "median_relative_slope"), "as stored"), (P3, ("summary", key, "as_built", "median_relative_slope"), "as stored")])

    # ---- 6.4 Other limits
    sweep = ("limit_sweep_on_seen_worlds", "by_limit")
    for lab, key in (("0.10", "limit 0.1"), ("0.125", "limit 0.125"), ("0.15", "limit 0.15"), ("0.25 (committed)", "limit 0.25"), ("0.40", "limit 0.4")):
        b = sweep + (key + "|one-sided, as committed", K64)
        row("6.4", 0, (lab,), [(PH, b + ("signed",), "integer in its cell"), (PH, b + ("false",), "integer in its cell")]
            + [(PH, b + (nm,), "f") for nm in ("support|8.64", "veto|8.64", "support|9.362", "veto|9.362", "correlated_support|9.362", "correlated_veto|9.362")])
    one = ("the_rule_is_one_sided", K64)
    add("Of the 4,535 decisions `x13c` keeps on the 64, 143 hold a ratio under −0.25, the smallest −4.10579, and all 143 are right. A two-sided rule at 0.25 would sign 4,392 decisions and keep the same three false ones.",
        [(PH, one + ("kept_by_x13c",), "integer"), (PH, one + ("kept_with_a_ratio_under_minus_the_limit",), "integer"), (PH, one + ("smallest_ratio_on_a_kept_decision",), "negative, as stored"), (PH, one + ("of_which_right",), "integer"),
         (PH, sweep + ("limit 0.25|two-sided", K64, "signed"), "integer")])

    # ---- 6.5 Where the direction split sits
    two = ("the_two_directions_by_each_factor_of_the_schedule", "by_set", K64)
    diff = "B_to_A_minus_A_to_B"
    for latlab, lev in (("half way between voxels, 64 pooled", "lattice_position = chart_samples_half_way_between_voxels"), ("on voxel centres, 64 pooled", "lattice_position = chart_samples_on_voxel_centres")):
        for plab, p in (("8.640", "8.64"), ("9.362", "9.362")):
            b = two + (lev,)
            row("6.5", 0, (latlab, plab), [(PH, b + (f"cell_2_support|{p}", "x13c", diff), "signed, four places"), (PH, b + (f"cell_2_support|{p}", "reference", diff), "signed, four places, in brackets"),
                                           (PH, b + (f"cell_3_veto|{p}", "x13c", diff), "signed, four places"), (PH, b + (f"cell_3_veto|{p}", "reference", diff), "signed, four places, in brackets"),
                                           (PH, b + (f"cell_0_support|{p}", "x13c", diff), "signed, four places")])
    classes = ("by_set_of_rows", K64, "by_class_of_cells")
    order = ("centres|A_to_B", "centres|B_to_A", "half_way|A_to_B", "half_way|B_to_A")
    counts = "decisions_and_rows_by_lattice_position_and_direction"
    for cl, clkey, arms in (("chart B on the coarser grid", "chart_B_on_a_coarser_grid", (("reference", "reference_exp1010_psdfb"), ("`x11g`", "x11g"), ("`x13c`", "x13c"))), ("both charts on one grid", "both_charts_on_one_grid", (("reference", "reference_exp1010_psdfb"),))):
        for arm, akey in arms:
            b = classes + (clkey, "all_pitches", akey)
            row("6.5", 1, (cl, arm), [(DP, b + (counts, o), "k of n") for o in order] + [(DP, b + ("sign_flip_over_parents",), "parents with / against")])
    coarse = classes + ("chart_B_on_a_coarser_grid", "all_pitches")
    add("False `SUPPORT`s of the reference on cell 14, in the same order and the same three families: **253, 139, 79 and 280** on the 64; of `x11g`: 56, 27, 14 and 78; of `x13c`: 0, 0, 0 and 3.",
        [(DP, coarse + (a, "false_decisions_by_lattice_position_and_direction", o), "integer") for a in ("reference_exp1010_psdfb", "x11g", "x13c") for o in order])
    worst = ("by_set_of_rows", K64, "cell_14", "both_shares", "9.362", "half_way|B_to_A")
    add("at 9.362 µm, half way between voxels, `B_to_A`, the reference makes 170 false `SUPPORT`s in 24 parents and `x11g` 61 in 14.",
        [(DP, worst + ("reference_exp1010_psdfb", "false_SUPPORT"), "integer"), (DP, worst + ("reference_exp1010_psdfb", "parents_with_a_false_SUPPORT"), "integer"), (DP, worst + ("x11g", "false_SUPPORT"), "integer"), (DP, worst + ("x11g", "parents_with_a_false_SUPPORT"), "integer")])
    ref48 = ("by_set_of_rows", K48, "by_class_of_cells", "chart_B_on_a_coarser_grid", "all_pitches", "reference_exp1010_psdfb")
    add("On the 48 alone the reference reads 1,283, 941, 568 and 1,370 of 6,192, with 47 parents going with the pattern and 1 against.",
        [(DP, ref48 + (counts, o), "k") for o in order] + [(DP, ref48 + (counts, order[3]), "n"), (DP, ref48 + ("sign_flip_over_parents", "parents_whose_own_difference_goes_with_the_contrast"), "integer"),
                                                          (DP, ref48 + ("sign_flip_over_parents", "parents_whose_own_difference_goes_against_it"), "integer")])

    # ---- 7.1 The pair-line gate
    for lab, key in (("pair-line gate", "pair_line_gate"), ("union of the gate and `x13c`", "x13c_or_pair_line"), ("`x13c`, for comparison", "x13c_verdict")):
        items = []
        for S in (S48, S64):
            items += [(PL, S + ("layers", key, "signed_decisions"), "integer in its cell"), (PL, S + ("layers", key, "false_decisions"), "integer in its cell"), (PL, S + ("layers", key, "parents_with_a_false_decision"), "entries")]
        row("7.1", 0, (lab,), items)
    add("it keeps 4,649 of 4,746 = 0.980 of the correct decisions of `x11g` on the 48, and on the tilted real shift of cell 19 at 1.0 µm per voxel along the shift it signs 317 of 768 = 0.413 where `x13c` signs 0.012",
        [(PL, S48 + ("figures", "fractions", "correct_decisions_of_x11g|kept_by_the_gate"), "k of n = f"), (PL, S48 + ("figures", "fractions", "pair_line_gate|cell19|s1|along"), "k of n = f"), (SM, ("side_by_side", "fractions", "x13c|cell19|s1|along", K48), "f")])
    add("At a limit of 1.5 voxels the gate still makes 2.", [(PL, S48 + ("other_limits", "1.5", "pair_line_gate", "false_decisions"), "integer")])
    add("two in parent 4 (block B1, band-pass, cell 14, 8.640 µm, `B_to_A`, white noise, observations 40 and 41, intercept 1.1014 voxels; `x13c` abstains there)",
        [(PL, S48 + ("every_false_row_of_the_gate_or_of_the_union", 0, "pl_d_norm_vx"), "as stored"), (PL, S48 + ("every_false_row_of_the_gate_or_of_the_union", 0, "x13c_verdict"), "abstains"),
         (PL, S48 + ("every_false_row_of_the_gate_or_of_the_union", 1, "x13c_verdict"), "abstains")])

    # ---- 7.2 Cell 9
    row("7.2", 0, ("a (0.97): as built, the replay reproduces the stage's cell 9 rows",), [(C9, ("claims", 0, "rows"), "integer"), (C9, ("claims", 0, "cells_compared"), "integer"), (C9, ("claims", 0, "cells_that_differ"), "integer")])
    row("7.2", 0, ("b (0.95): fit voxels lie under the masks in every row, and none after trimming",), [(C9, ("cell_9_trimmed_against_as_built", "rows_with_an_overlap"), "integer"), (C9, ("cell_9_trimmed_against_as_built", "rows"), "integer")])
    add("With the pixels taken out, 16 rows change a reason and none changes a verdict.", [(C9, ("cell_9_trimmed_against_as_built", "rows_with_a_differing_verdict_or_reason"), "integer")])

    # ---- 8. Cost
    row("8.", 0, ("Sum of unit seconds",), [(SM, ("runtime", "sum_of_unit_seconds_in_hours"), "as stored")])
    row("8.", 0, ("Wall time on seven workers",), [(SM, ("runtime", "wall_hours_all_invocations"), "as stored")])
    row("8.", 0, ("Minutes per parent: least, median, most",), [(SM, ("runtime", "minutes_per_parent_min_median_max"), "three values")])
    row("8.", 0, ("Seconds per unit, mean",), [(SM, ("runtime", "unit_seconds_mean"), "as stored"), (SM, ("runtime", "unit_seconds_mean_at_stage_3a"), "as stored")])
    return rows, problems


def main() -> int:
    note = sorted(FELLOWSHIP.glob(NOTE_GLOB))
    if len(note) != 1:
        print("Note 015 not found once:", [n.name for n in note])
        return 1
    rows, problems = tie(note[0].read_text(encoding="utf-8"))
    print(f"rows and sentences tied to a file: {len(rows)} | figures: {sum(len(r['figures']) for r in rows)} | problems: {len(problems)}")
    for p in problems:
        print("  ", json.dumps(p, ensure_ascii=False)[:400])
    return 0 if rows and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
