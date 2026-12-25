"""Note 015, after Stage 3b was read: where the difference between the two directions sits (`0.00 CU`).

WRITTEN AFTER THE STAGE WAS READ.  POST HOC.  Nothing here was fixed before the draw, nothing here is a bar, and
nothing here changes the reading of the stage.  This script reads the row tables of Stage 3a and Stage 3b.  It builds
no world and draws nothing from a seed sequence of the schedule.

Why it exists.  The frozen analysis confirmed, on the 48 unseen parents, the difference between `A_to_B` and `B_to_A`
at 8.640 um that Stage 3a had shown.  `n15_stage3b_s1_posthoc.py` then split it by each factor of the schedule and
found it in cells 2 and 3, changing sign with the lattice position.  This file asks two further questions of the
rows:

  1. Which cells give the two directions different amounts of data?  For every cell: the pitch factor of chart B, the
     geometry, and by pitch and direction the size of the target and of the two buffered masks.
  2. Does the number of decisions follow direction and lattice position together, in which cells, and in which arms?
     For every cell and for the two classes of cells (both charts on one grid; chart B on a grid 1.08 times coarser):
     decisions of the reference arm, of `x11g` and of `x13c` by lattice position and direction.  Cell 14 (oblique
     shared structure, no correspondence, where a `SUPPORT` is a false decision) is laid out by share as well.

How the pattern was found, so that nobody reads more into it than is there: I saw it in a scratch tabulation of the
rows before this file was written.  The contrast and the test below were therefore chosen after the pattern was seen,
and the shares the test gives are a description, not a test of a hypothesis fixed in advance.  Every cell and both
classes are shown, so that nothing is picked by its result.

The contrast.  For one set of rows, with `n(l, d)` the number of decisions on lattice position `l` in direction `d`:

    contrast = [n(centres, A_to_B) + n(half way, B_to_A)] - [n(centres, B_to_A) + n(half way, A_to_B)]

It is positive when decisions gather where the source chart is interpolated less than the destination chart, on the
reading that chart A sits exactly on voxel centres or exactly half way between them while chart B, on its coarser
grid, runs through every position.  That reading is mine and is not tested here.

The sign-flip share.  The lattice position belongs to the parent, so parents are the unit: for each parent,
`D = decisions in B_to_A - decisions in A_to_B` over the rows in question, taken with the sign `+1` for a parent half
way between voxels and `-1` for a parent on voxel centres.  The contrast is the sum of the signed `D`.  Under "the two
directions are exchangeable within a parent" every `D` is as likely as `-D`: 20,000 random sign patterns give the
share of sums at least as large in size (two-sided) and at least as large towards the contrast (one-sided).  The
generator of the sign patterns has a fixed seed of its own; it is no entropy tuple of the schedule.

    python -B -W error::RuntimeWarning n15_stage3b_direction_posthoc.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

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

STEM = "n15_stage3b_direction_posthoc"
LAYERS = {"reference_exp1010_psdfb": "exp1010_psdfb_verdict", "x11g": "x11g_verdict", "x13c": "x13c_verdict"}
POSITIVE = ("F3_voronoi_cellular", "F4_bandpass_warped", "F6_low_snr_faint")
HALF, CENTRES = "chart_samples_half_way_between_voxels", "chart_samples_on_voxel_centres"
SHORT = {HALF: "half_way", CENTRES: "centres"}
DIRECTIONS = ("A_to_B", "B_to_A")
PITCHES = (8.64, 9.362)
FLIPS = 20000
FLIP_SEED = (20261225, 15, 5)  # for the sign patterns of the test only; no entropy tuple of the schedule
SIZE_COLUMNS = ("n_target_px", "n_src_buffered_px", "n_dst_buffered_px")


def decided(v: Any) -> bool:
    return v in S.DECIDED


def false_decision(v: Any, truth: str) -> bool:
    return (v == "SUPPORT" and truth != "CORRECT") or (v == "CONTRADICT" and truth == "CORRECT")


def grid_class(r: dict) -> str:
    return "both_charts_on_one_grid" if abs(float(r["sample_pitch_b_factor"]) - 1.0) < 1e-12 else "chart_B_on_a_coarser_grid"


def four_way(rows: Sequence[dict], col: str, what=decided) -> dict[str, list[int]]:
    """[count, rows] for each lattice position and direction."""
    out: dict[str, list[int]] = {f"{SHORT[lat]}|{d}": [0, 0] for lat in (CENTRES, HALF) for d in DIRECTIONS}
    for r in rows:
        k = f"{SHORT[r['lattice_position']]}|{r['direction']}"
        out[k][1] += 1
        out[k][0] += int(what(r[col]) if what is decided else what(r[col], r["realized_truth_class"]))
    return out


def contrast_of(fw: dict[str, list[int]]) -> int:
    return (fw["centres|A_to_B"][0] + fw["half_way|B_to_A"][0]) - (fw["centres|B_to_A"][0] + fw["half_way|A_to_B"][0])


def sign_flip(rows: Sequence[dict], col: str, rng: np.random.Generator) -> dict[str, Any]:
    per_parent: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    lattice: dict[int, str] = {}
    for r in rows:
        p = int(r["parent_idx"])
        lattice[p] = r["lattice_position"]
        if decided(r[col]):
            per_parent[p][DIRECTIONS.index(r["direction"])] += 1
    parents = sorted(lattice)
    signed = np.asarray([(1 if lattice[p] == HALF else -1) * (per_parent[p][1] - per_parent[p][0]) for p in parents], dtype=np.int64)
    t = int(signed.sum())
    eps = rng.choice(np.asarray([-1, 1], dtype=np.int64), size=(FLIPS, len(parents)))
    sums = eps @ signed
    with_the_contrast = int(np.sum(signed > 0))
    return {"parents": len(parents), "contrast_as_a_sum_over_parents": t, "parents_whose_own_difference_goes_with_the_contrast": with_the_contrast,
            "parents_whose_own_difference_goes_against_it": int(np.sum(signed < 0)), "parents_with_no_difference": int(np.sum(signed == 0)),
            "sign_patterns": FLIPS, "share_of_sign_patterns_with_a_sum_at_least_as_large_in_size": round(float(np.mean(np.abs(sums) >= abs(t))), 4),
            "share_of_sign_patterns_with_a_sum_at_least_as_large_towards_the_contrast": round(float(np.mean(sums >= t)), 4)}


def layer_block(rows: Sequence[dict], rng: np.random.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, col in LAYERS.items():
        fw = four_way(rows, col)
        out[name] = {"decisions_and_rows_by_lattice_position_and_direction": fw, "contrast": contrast_of(fw),
                     "false_decisions_by_lattice_position_and_direction": {k: v[0] for k, v in four_way(rows, col, false_decision).items()},
                     "sign_flip_over_parents": sign_flip(rows, col, rng) if rows else None}
    return out


def sizes(rows: Sequence[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cell in sorted({int(r["cell"]) for r in rows}):
        sel = [r for r in rows if int(r["cell"]) == cell]
        by: dict[str, Any] = {}
        for pitch in PITCHES:
            for d in DIRECTIONS:
                s2 = [r for r in sel if float(r["pitch_um"]) == pitch and r["direction"] == d]
                dst = np.asarray([float(r["n_dst_buffered_px"]) for r in s2 if r["n_dst_buffered_px"] is not None], dtype=np.float64)
                by[f"{pitch}|{d}"] = {"rows": len(s2), "n_target_px": dict(sorted(Counter(int(r["n_target_px"]) for r in s2 if r["n_target_px"] is not None).items())),
                                      "n_src_buffered_px": dict(sorted(Counter(int(r["n_src_buffered_px"]) for r in s2 if r["n_src_buffered_px"] is not None).items())),
                                      "n_dst_buffered_px_min_median_max": None if dst.size == 0 else [int(dst.min()), float(np.median(dst)), int(dst.max())]}
        depends = any(by[f"{p}|A_to_B"]["n_target_px"] != by[f"{p}|B_to_A"]["n_target_px"] or by[f"{p}|A_to_B"]["n_src_buffered_px"] != by[f"{p}|B_to_A"]["n_src_buffered_px"] for p in PITCHES)
        out[f"cell{cell:02d}"] = {"geometry": sorted({str(r["geometry"]) for r in sel}), "sample_pitch_b_factor": sorted({float(r["sample_pitch_b_factor"]) for r in sel}),
                                  "target_or_source_mask_size_depends_on_the_direction": bool(depends), "by_pitch_and_direction": by}
    return out


def main() -> int:
    import gaal_probe_common as G

    G.assert_governed_runtime()
    ud = json.loads((HERE / f"{B.STEM}_units.json").read_text(encoding="utf-8"))
    assert all(S.file_sha(B.rows_path(lab)) == ud["rows_sha256"][lab] for lab in B.BLOCKS)
    rows3b = B.read_rows()
    rows3a = S.read_table(N13 / "n13_stage3a_rows.csv", N13 / "n13_stage3a_rows_schema.json")
    assert len(rows3b) == 47040 and len(rows3a) == 15680 and len({r["parent_idx"] for r in rows3b + rows3a}) == 64
    pos = lambda rows: [r for r in rows if r["family"] in POSITIVE]  # noqa: E731
    scopes = {"the_48_unseen_parents_alone": pos(rows3b), "the_64_parents_pooled": pos(rows3b + rows3a), "block_A_stage_3a": pos(rows3a)}
    assert all(r["lattice_position"] in (HALF, CENTRES) and r["direction"] in DIRECTIONS for r in scopes["the_64_parents_pooled"])

    all_rows = scopes["the_64_parents_pooled"]
    size_table = sizes(all_rows)
    depend = sorted(int(k[4:]) for k, v in size_table.items() if v["target_or_source_mask_size_depends_on_the_direction"])
    unequal = sorted(int(k[4:]) for k, v in size_table.items() if v["sample_pitch_b_factor"] != [1.0])

    by_scope: dict[str, Any] = {}
    for scope, rows in scopes.items():
        rng = np.random.default_rng(list(FLIP_SEED) + [list(scopes).index(scope)])
        classes: dict[str, Any] = {}
        for gc in ("chart_B_on_a_coarser_grid", "both_charts_on_one_grid"):
            sel = [r for r in rows if grid_class(r) == gc]
            classes[gc] = {"cells": sorted({int(r["cell"]) for r in sel}), "rows": len(sel), "all_pitches": layer_block(sel, rng),
                           "by_pitch": {str(p): layer_block([r for r in sel if float(r["pitch_um"]) == p], rng) for p in PITCHES}}
        cells: dict[str, Any] = {}
        for cell in sorted({int(r["cell"]) for r in rows}):
            sel = [r for r in rows if int(r["cell"]) == cell]
            cells[f"cell{cell:02d}"] = {"grid_class": grid_class(sel[0]), "rows": len(sel),
                                        **{name: {"decisions_and_rows_by_lattice_position_and_direction": four_way(sel, col), "contrast": contrast_of(four_way(sel, col))} for name, col in LAYERS.items()}}
        c14 = [r for r in rows if int(r["cell"]) == 14]
        assert all(r["realized_truth_class"] == "NO_CORRESPONDENCE" for r in c14)
        cell14: dict[str, Any] = {}
        for label, pick in (("share_0.50", lambda r: abs(float(r["common_variance_share"]) - 0.5) < 1e-9), ("share_0.80", lambda r: abs(float(r["common_variance_share"]) - 0.8) < 1e-9), ("both_shares", lambda r: True)):
            sel = [r for r in c14 if pick(r)]
            block: dict[str, Any] = {"rows": len(sel)}
            for p in PITCHES:
                s2 = [r for r in sel if float(r["pitch_um"]) == p]
                entry: dict[str, Any] = {}
                for lat in (CENTRES, HALF):
                    for d in DIRECTIONS:
                        s3 = [r for r in s2 if r["lattice_position"] == lat and r["direction"] == d]
                        entry[f"{SHORT[lat]}|{d}"] = {"rows": len(s3), **{name: {"false_SUPPORT": sum(1 for r in s3 if r[col] == "SUPPORT"), "CONTRADICT_without_correspondence": sum(1 for r in s3 if r[col] == "CONTRADICT"),
                                                                                    "parents_with_a_false_SUPPORT": len({r["parent_idx"] for r in s3 if r[col] == "SUPPORT"})} for name, col in LAYERS.items()}}
                block[str(p)] = entry
            cell14[label] = block
        by_scope[scope] = {"rows_of_the_three_positive_families": len(rows), "by_class_of_cells": classes, "by_cell": cells, "cell_14": cell14}

    doc = {"what": "Note 015, after Stage 3b was read: where the difference between the two directions sits. POST HOC: written after the stage was read and after the pattern had been seen in a scratch tabulation; "
                   "no bar; changes no reading; builds no world; draws nothing from a seed sequence of the schedule.",
           "written_utc": S.utc(), "script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "rows_sha256": ud["rows_sha256"], "stage_3a_rows_sha256": S.file_sha(N13 / "n13_stage3a_rows.csv"),
           "seeds": {"new_entropy": False, "worlds_built": 0, "seed_of_the_sign_patterns": list(FLIP_SEED), "sign_patterns": FLIPS},
           "families": list(POSITIVE), "layers": LAYERS,
           "the_contrast": "[decisions(centres, A_to_B) + decisions(half way, B_to_A)] - [decisions(centres, B_to_A) + decisions(half way, A_to_B)]",
           "my_reading_not_tested_here": "chart A sits exactly on voxel centres or exactly half way between them; chart B, on a grid 1.08 times coarser, runs through every position; "
                                         "the contrast is positive when decisions gather where the source chart is interpolated less than the destination chart",
           "how_the_pattern_was_found": "seen in a scratch tabulation of the rows before this file was written; the contrast and the test were chosen afterwards, so the shares are a description",
           "checks_of_this_reader": ["the row tables are the ones the unit record names", "62,720 rows on 64 parents", "every cell 14 row is labelled NO_CORRESPONDENCE",
                                     "the cells whose target or source mask size depends on the direction are the cells whose chart B has a pitch factor other than 1"],
           "sizes_by_cell_64_parents": size_table, "cells_whose_target_or_source_mask_size_depends_on_the_direction": depend, "cells_with_chart_B_on_a_coarser_grid": unequal,
           "by_set_of_rows": by_scope}
    assert depend == unequal, (depend, unequal)
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")
    for scope in ("the_48_unseen_parents_alone", "the_64_parents_pooled"):
        for gc, v in by_scope[scope]["by_class_of_cells"].items():
            for name in LAYERS:
                a = v["all_pitches"][name]
                print(scope, "|", gc, "|", name, "|", json.dumps(a["decisions_and_rows_by_lattice_position_and_direction"]), "| contrast", a["contrast"], "|",
                      json.dumps({k: a["sign_flip_over_parents"][k] for k in ("parents_whose_own_difference_goes_with_the_contrast", "parents_whose_own_difference_goes_against_it",
                                                                               "share_of_sign_patterns_with_a_sum_at_least_as_large_in_size")}))
    print("sizes depend on the direction in cells", depend, "| chart B on a coarser grid in cells", unequal)
    print(f"written {STEM}.json | sha256 {S.file_sha(HERE / f'{STEM}.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
