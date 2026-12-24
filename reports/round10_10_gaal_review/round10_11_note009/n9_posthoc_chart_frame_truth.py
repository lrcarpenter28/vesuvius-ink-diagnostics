"""POST HOC, ON ROWS ALREADY SEEN: what the evaluator's chart sees of a labelled shift, and what the gate then does (`0.00 CU`).

The first-round review (`GAAL_ROUND10_10_REVIEW.md`, section 4.7) reported a label bias in the synthetic charts: the committed
chart builder lays a chart out with `linspace(-half, half, round(2 * half / pitch) + 1)`, and the conversion from chart
coordinates to sample index uses the nominal pitch.  At the chart centre the displacement the evaluator can see is therefore the
labelled one minus a fixed vector.  The review DERIVED it as `c * (1, 1)` with `c = half * (spacing / pitch - 1)`:

    flat worlds     (half 480 um)   c = +0.48 um at 8.640 um,  -2.13 um at 9.362 um
    lattice worlds  (half 680 um)   c = +1.76 um at 8.640 um,  +1.26 um at 9.362 um   (never measured before this script)

Note 008 gates on the fitted displacement (`1.00` voxel).  The fitted displacement lives in the chart's frame.  So on synthetic
worlds a labelled shift of 9 or 12 um is, to the gate, a displacement that depends on the direction of the shift.  This script
measures that on the row tables of the Note 009 batteries.  It evaluates nothing.  The only random numbers it touches are the
shift directions of worlds that were already drawn: it re-derives each from the entropy tuple the row recorded (the `geometry`
role's first draw, exactly as the frozen builders take it), and it refuses a tuple that holds a reserved root.

Two frames are used for "what the chart sees":

  derived    the labelled shift minus `c * (1, 1)`, the review's formula;
  measured   the labelled shift minus the offset MEASURED on these rows.  For one scene and proposal the fitted displacement
             of direction `A_to_B` plus that of `B_to_A`, halved, cancels a real shift exactly and keeps everything that does
             not turn with the direction.  The median of that half-sum over a stratum (pitch, and on lattice worlds also
             lattice position and geometry) is the measured offset.  It holds the chart offset and anything else that is
             direction-independent, so it is a description of the evaluator's own frame and not a derivation.

For each battery the script reports the measured offset beside the derived one, the fitted displacement over the shift in each
frame, and the gate re-read in each frame: of the correct decisions it removed, how many had a displacement under one voxel
(the scope Note 008 gives the gate) and how many had one voxel or more (a cost).

No bar.  Nothing here was pre-registered.

    python -B -W error::RuntimeWarning n9_posthoc_chart_frame_truth.py
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402

C, G = A.C, A.G
DEC = ("SUPPORT", "CONTRADICT")
STEM = "n9_posthoc_chart_frame_truth"
HALF_UM = {"flat": 480.0, "lattice": 680.0}
BATTERIES = (
    ("C_span_guard_confirmation", "n9_span_guard_confirmation_rows.csv", "flat"),
    ("E_span_guard_v2_confirmation", "n9_span_guard_v2_confirmation_rows.csv", "flat"),
    ("A_lifting_bar", "n9_lifting_bar_rows.csv", "lattice"),
)
BINS_VX = ((0.0, 0.8), (0.8, 1.0), (1.0, 1.25), (1.25, 1.5), (1.5, 2.0), (2.0, 99.0))
MIN_PAIRS = 8  # a stratum's measured offset is used only if at least this many direction pairs carry it
FRAMES = ("derived", "measured")


def chart_offset_um(pitch: float, half: float) -> float:
    """`gaal_flat_battery_lib.grid_centre_offset_um`, with the half-extent as an argument."""
    n_side = int(round(2.0 * half / pitch)) + 1
    return half * ((2.0 * half / (n_side - 1)) / pitch - 1.0)


def _f(r: dict[str, Any], k: str) -> Optional[float]:
    v = r.get(k)
    if v is None or v in ("", "None"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _q(vals: Iterable[Optional[float]], nd: int = 3) -> Optional[dict[str, Any]]:
    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    if v.size == 0:
        return None
    qs = np.quantile(v, [0.0, 0.05, 0.5, 0.95, 1.0])
    return {"n": int(v.size), **{k: round(float(x), nd) for k, x in zip(("min", "q05", "median", "q95", "max"), qs)}}


_DIR: dict[str, np.ndarray] = {}


def direction_uv(entropy_tuple: str) -> np.ndarray:
    """The world's shift direction `(u, v)`, re-derived from the recorded tuple as the frozen builders draw it."""
    if entropy_tuple not in _DIR:
        root, ns, source, cell = (int(x) for x in entropy_tuple.split("-"))
        assert not ({root, ns, source, cell} & set(A.RESERVED_ROOTS)), "reserved root in a recorded tuple"
        rng = C.spawn_dev_rngs(ns, source_id=source, cell_id=cell, root=root)
        assert "-".join(str(x) for x in rng["entropy_tuple"]) == entropy_tuple
        ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
        _DIR[entropy_tuple] = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)  # (u, v) = (dv[1], dv[0]) with dv = (sin, cos)
    return _DIR[entropy_tuple]


def _scene_key(r: dict[str, Any], kind: str) -> tuple:
    if kind == "flat":
        return (r["world"], r["family"], r["material"], r["offset_label"], r["noise_mode"])
    return (r["world"], r["family"], r["lattice_phase"], r["geometry"], r["fold_z_amp_um"], r["noise_model"], r["material"], r["proposal_label"], r["noise_mode"])


def _stratum(r: dict[str, Any], kind: str) -> str:
    if kind == "flat":
        return f"pitch {float(r['pitch_um']):g}"
    fold = _f(r, "fold_z_amp_um") or 0.0
    return f"pitch {float(r['pitch_um']):g}, {r['lattice_phase']}, {r['geometry']}" + (f" fold {fold:g} um" if fold else "")


def _correct(r: dict[str, Any], col: str) -> bool:
    return r[col] in DEC and not A.is_false_decision(str(r[col]), str(r["truth_class"]))


def one_battery(rows: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    half = HALF_UM[kind]
    ks = [r for r in rows if _f(r, "true_shift_um") is not None and r["truth_class"] in ("CORRECT", "WRONG") and "mixture" not in r["material"]]
    out: dict[str, Any] = {"kind": kind, "half_extent_um": half, "known_shift_rows": len(ks), "minimum_pairs_for_a_measured_offset": MIN_PAIRS}
    for r in ks:
        pitch, t = float(r["pitch_um"]), float(r["true_shift_um"])
        sgn = -1.0 if r["direction"] == "B_to_A" else 1.0
        r["_tv"] = sgn * t * direction_uv(r["entropy_tuple"])
        r["_st"] = _stratum(r, kind)
        fu, fv = _f(r, "d_inv_med_u_um"), _f(r, "d_inv_med_v_um")
        r["_fit"] = None if fu is None or fv is None else -np.array([fu, fv])  # forward displacement from the inverse-map median
        r["_vx"] = {}
    strata = sorted({r["_st"] for r in ks})
    out["derived_offset_per_axis_um"] = {f"{p:g}": round(chart_offset_um(p, half), 4) for p in sorted({float(r["pitch_um"]) for r in ks})}

    # 1. the offset, measured: half the sum of the inverse-map fit over the two directions of one scene and proposal
    pairs: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in ks:
        if r["_fit"] is not None and r["exp1010_verdict"] in DEC:
            pairs[_scene_key(r, kind)][r["direction"]] = r
    hs: dict[str, list[np.ndarray]] = defaultdict(list)
    for d in pairs.values():
        if len(d) == 2:
            hs[d["A_to_B"]["_st"]].append(-0.5 * (d["A_to_B"]["_fit"] + d["B_to_A"]["_fit"]))  # equals c * (1, 1) if the offset is the derived one
    measured: dict[str, Optional[np.ndarray]] = {}
    out["measured_offset_um__half_sum_of_the_two_directions"] = {}
    for st in strata:
        v = np.asarray(hs.get(st, []), dtype=np.float64).reshape(-1, 2)
        measured[st] = np.median(v, axis=0) if len(v) >= MIN_PAIRS else None
        out["measured_offset_um__half_sum_of_the_two_directions"][st] = {
            "pairs": int(len(v)), "u": _q(v[:, 0]) if len(v) else None, "v": _q(v[:, 1]) if len(v) else None,
            "used_as_the_measured_offset_um": None if measured[st] is None else [round(float(x), 3) for x in measured[st]]}

    for r in ks:
        c = chart_offset_um(float(r["pitch_um"]), half)
        r["_tc"] = {"derived": r["_tv"] - c * np.ones(2), "measured": None if measured[r["_st"]] is None else r["_tv"] - measured[r["_st"]]}
        r["_vx"] = {k: (None if v is None else float(np.linalg.norm(v)) / float(r["pitch_um"])) for k, v in r["_tc"].items()}

    # 2. the fit against the labelled shift and against the shift in each frame (rows the frozen evaluator decided)
    acc: dict[str, Any] = {}
    for st in strata:
        for t in sorted({float(r["true_shift_um"]) for r in ks}):
            sel = [r for r in ks if r["_st"] == st and float(r["true_shift_um"]) == t and r["_fit"] is not None and r["exp1010_verdict"] in DEC]
            if not sel:
                continue
            e: dict[str, Any] = {"rows": len(sel), "fit_over_labelled_shift": _q([float(np.linalg.norm(r["_fit"])) / t for r in sel]),
                                 "fit_minus_labelled_vector_um": _q([float(np.linalg.norm(r["_fit"] - r["_tv"])) for r in sel], 2)}
            for fr in FRAMES:
                s2 = [r for r in sel if r["_tc"][fr] is not None]
                e[fr] = None if not s2 else {
                    "shift_in_this_frame_um": _q([float(np.linalg.norm(r["_tc"][fr])) for r in s2], 2),
                    "fit_over_shift": _q([float(np.linalg.norm(r["_fit"]) / np.linalg.norm(r["_tc"][fr])) for r in s2]),
                    "fit_minus_vector_um": _q([float(np.linalg.norm(r["_fit"] - r["_tc"][fr])) for r in s2], 2)}
            acc[f"{st}, {t:g} um"] = e
    out["fit_accuracy_on_rows_exp1010_decided"] = acc

    # 3. the gate, re-read in each frame
    def gate_block(sel: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
        before = [r for r in sel if _correct(r, "x11_verdict")]
        if not before:
            return None
        removed = [r for r in before if not _correct(r, "x11g_verdict")]
        blk: dict[str, Any] = {"correct_decisions_of_x11": len(before), "removed_by_the_gate": len(removed), "removed_rows_gate_statistic_vx": _q([_f(r, "d_gate_vx") for r in removed])}
        for fr in FRAMES:
            b2 = [r for r in before if r["_vx"][fr] is not None]
            if not b2:
                blk[fr] = None
                continue
            rm = [r for r in b2 if not _correct(r, "x11g_verdict")]
            by_bin = {}
            for lo, hi in BINS_VX:
                b = [r for r in b2 if lo <= r["_vx"][fr] < hi]
                if b:
                    by_bin[f"{lo:g} to {hi:g} vx" if hi < 99 else f"{lo:g} vx and over"] = [len(b), sum(1 for r in b if not _correct(r, "x11g_verdict"))]
            blk[fr] = {
                "correct_decisions_with_this_frame": len(b2), "removed": len(rm),
                "removed_with_shift_under_1vx": sum(1 for r in rm if r["_vx"][fr] < 1.0), "removed_with_shift_of_1vx_or_more": sum(1 for r in rm if r["_vx"][fr] >= 1.0),
                "kept_with_shift_under_1vx": sum(1 for r in b2 if _correct(r, "x11g_verdict") and r["_vx"][fr] < 1.0),
                "removed_rows_shift_vx": _q([r["_vx"][fr] for r in rm]), "correct_before|removed__by_shift_in_this_frame": by_bin}
        return blk

    gate: dict[str, Any] = {}
    for mode in sorted({r["noise_mode"] for r in ks}):
        msel = [r for r in ks if r["noise_mode"] == mode]
        gate[mode] = {"all": gate_block(msel), "by_pitch": {}, "by_pitch_and_labelled_shift": {}, "by_stratum": {}}
        for p in sorted({float(r["pitch_um"]) for r in msel}):
            psel = [r for r in msel if float(r["pitch_um"]) == p]
            gate[mode]["by_pitch"][f"{p:g}"] = gate_block(psel)
            for t in sorted({float(r["true_shift_um"]) for r in psel}):
                blk = gate_block([r for r in psel if float(r["true_shift_um"]) == t])
                if blk is not None:
                    blk["labelled_shift_vx"] = round(t / p, 3)
                    gate[mode]["by_pitch_and_labelled_shift"][f"{p:g}, {t:g} um"] = blk
        if kind != "flat":
            for st in strata:
                gate[mode]["by_stratum"][st] = gate_block([r for r in msel if r["_st"] == st])
    out["gate_in_each_frame"] = gate
    return out


def lag_against_label(rows: list[dict[str, str]]) -> dict[str, Any]:
    """The image lag of the second design on real shifts (replay of Run C): which frame it reads, and whether it carries the offset."""
    ks = [r for r in rows if r["material"].startswith("known_shift") and r["peak_available"] == "True" and r["x11g_verdict"] in DEC]
    out: dict[str, Any] = {"rows": len(ks), "by_pitch_and_shift": {}, "half_sum_of_the_two_directions_um": {}}
    for pitch in sorted({r["pitch_um"] for r in ks}, key=float):
        for t in sorted({float(r["true_shift_um"]) for r in ks}):
            sel = [r for r in ks if r["pitch_um"] == pitch and float(r["true_shift_um"]) == t]
            if sel:
                out["by_pitch_and_shift"][f"pitch {float(pitch):g}, {t:g} um"] = {
                    "rows": len(sel), "lag_over_labelled_shift": _q([math.hypot(_f(r, "peak_u_um"), _f(r, "peak_v_um")) / t for r in sel]),
                    "fit_over_labelled_shift": _q([math.hypot(_f(r, "fit_u_um"), _f(r, "fit_v_um")) / t for r in sel])}
        pairs: dict[tuple, dict[str, dict[str, str]]] = defaultdict(dict)
        for r in ks:
            if r["pitch_um"] == pitch and r["offset_label"] == "res_0":
                pairs[(r["world"], r["family"], r["material"])][r["direction"]] = r
        both = [d for d in pairs.values() if len(d) == 2]
        hs = lambda k: [0.5 * (_f(d["A_to_B"], k) + _f(d["B_to_A"], k)) for d in both]  # noqa: E731
        out["half_sum_of_the_two_directions_um"][f"pitch {float(pitch):g}"] = {
            "pairs": len(both), "lag_u": _q(hs("peak_u_um"), 2), "lag_v": _q(hs("peak_v_um"), 2), "fit_inverse_map_u": _q(hs("fit_u_um"), 2), "fit_inverse_map_v": _q(hs("fit_v_um"), 2)}
    return out


def _print_gate(label: str, blk: Optional[dict[str, Any]]) -> None:
    if blk is None:
        return
    line = f"  gate, {label}: correct decisions of x11 {blk['correct_decisions_of_x11']} | removed {blk['removed_by_the_gate']}"
    for fr in FRAMES:
        b = blk.get(fr)
        if b:
            line += f" | {fr} frame: under 1 vx {b['removed_with_shift_under_1vx']}, 1 vx or more {b['removed_with_shift_of_1vx_or_more']}, kept under 1 vx {b['kept_with_shift_under_1vx']}"
    print(line)


def main() -> int:
    runtime = G.assert_governed_runtime()
    csv.field_size_limit(2**31 - 1)
    doc: dict[str, Any] = {
        "what": "POST HOC, no bar: the labelled shift against the shift the evaluator's chart sees, and the 1.00-voxel gate re-read in that frame. Rows already seen; nothing evaluated; shift directions re-derived from recorded entropy tuples.",
        "source_of_the_offset": "GAAL_ROUND10_10_REVIEW.md section 4.7 (first round); gaal_flat_battery_lib.grid_centre_offset_um",
        "runtime": runtime, "module_sha256": A.module_digests({Path(__file__).name: HERE}), "batteries": {},
    }
    for bid, name, kind in BATTERIES:
        p = HERE / name
        if not p.exists():
            print(f"{bid}: {name} not present, skipped")
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            rows: list[dict[str, Any]] = list(csv.DictReader(fh))
        res = one_battery(rows, kind)
        res["rows_csv"], res["rows_csv_sha256"] = name, G.sha256_file(p)
        doc["batteries"][bid] = res
        print(f"\n=== {bid} ({kind} worlds, {len(rows)} rows, {res['known_shift_rows']} on a known shift)")
        print("derived offset per axis, um:", res["derived_offset_per_axis_um"])
        for st, v in res["measured_offset_um__half_sum_of_the_two_directions"].items():
            print(f"  measured, {st}: pairs {v['pairs']} | median (u, v) {v['used_as_the_measured_offset_um']} | u {v['u']} | v {v['v']}")
        for k, v in res["fit_accuracy_on_rows_exp1010_decided"].items():
            line = f"  {k}: rows {v['rows']} | fit / labelled {v['fit_over_labelled_shift']}"
            for fr in FRAMES:
                if v[fr]:
                    line += f"\n       {fr} frame: shift um {v[fr]['shift_in_this_frame_um']} | fit / shift {v[fr]['fit_over_shift']} | |fit - shift vector| um {v[fr]['fit_minus_vector_um']}"
            print(line)
        for mode, g in res["gate_in_each_frame"].items():
            _print_gate(f"{mode}, all", g["all"])
            for k, blk in g["by_pitch"].items():
                _print_gate(f"{mode}, pitch {k}", blk)
            for k, blk in g["by_pitch_and_labelled_shift"].items():
                _print_gate(f"{mode}, pitch {k} (label {blk['labelled_shift_vx']} vx)", blk)
            for k, blk in g["by_stratum"].items():
                _print_gate(f"{mode}, {k}", blk)
    rp = HERE / "n9_v2_design_rigid_peak_replay_rows.csv"
    if rp.exists():
        with open(rp, newline="", encoding="utf-8") as fh:
            lag = lag_against_label(list(csv.DictReader(fh)))
        lag["rows_csv"], lag["rows_csv_sha256"] = rp.name, G.sha256_file(rp)
        doc["image_lag_on_real_shifts__replay_of_run_C"] = lag
        print(f"\n=== image lag on real shifts, replay of Run C ({lag['rows']} rows that x11g decided)")
        for k, v in lag["by_pitch_and_shift"].items():
            print(f"  {k}: rows {v['rows']} | lag / labelled {v['lag_over_labelled_shift']} | fit / labelled {v['fit_over_labelled_shift']}")
        for k, v in lag["half_sum_of_the_two_directions_um"].items():
            print(f"  half-sum, {k}: pairs {v['pairs']} | lag u {v['lag_u']} v {v['lag_v']} | fit (inverse map) u {v['fit_inverse_map_u']} v {v['fit_inverse_map_v']}")
    print(f"\n{STEM}.json sha256", G.write_json(HERE / f"{STEM}.json", doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
