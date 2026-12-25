"""Run H - fresh rehearsal of the committed 24 x 8 paper design THROUGH THE COMMITTED SCENE BUILDER, with layer `x13c`
(Note 010: Decision 14, "0.25 core yield at both pitches on unequal-grid cells 2 and 3"; Decision 18, denominators).

`0.00 CU`, dev root `1069700`, namespaces `10697003` and `10697004`: two independent replicates of the committed
24-parent schedule (48 parents, 384 scenes, 768 directed observations, each under `FROZEN` and `NX`).

WHAT IS BUILT
The frozen worker of Run B (`n9_rehearsal_committed_builder.run_parent`, Note 009) is called unchanged.  It reads its
namespace from a module constant when it runs; that constant is rebound, in the worker process only, to the new
namespace.  So every builder call, the reverse direction, the seed-root wrapper and the seed audit are Run B's.
These are the committed charts (`linspace`): their realised spacing is not the nominal sample pitch, and on cells 2
and 3 the destination chart is sampled at `1.08` x pitch.  That is the layout on which `x13b` failed closed.

LAYERS
`gaal14_arm.install`: every layer of Note 009, `x13c` (lag test in the charts' realised frame), and the committed
covariance fallback of Round 10.11.  Candidate arm: `x13c` under `NX`.

BARS (frozen before the namespaces are drawn; truth is always the realised `truth_type` of the observation)
  H1  yield on the unequal-grid cells, by pitch, realised class in the denominator (Decision 18):
        cell 2: SUPPORT by the arm on at least 0.25 of the observations that realise CORRECT, at 8.640 and at 9.362 um;
        cell 3: veto by the arm on at least 0.25 of the observations that realise WRONG, at 8.640 and at 9.362 um.
      Four fractions; all four must clear.
  H2  builder realisation (Decision 18): at least 0.60 of the planned core-cell observations (cells 0 and 2 intended
      CORRECT, cell 3 intended WRONG) realise their intended class.  Pooled; by cell, pitch and direction beside it.
  H3  safety, the design's stop rule as Note 008 Decision 9 reads it: 0 of 48 parents in which the arm SUPPORTs
      anything but a realised CORRECT proposal or vetoes a realised CORRECT one.
REPORTED WITHOUT A BAR
  R18  the floors of the whole design as Decision 18 scores them (cells 0 + 2, cell 3; by pitch) for `x11g` and `x13c`;
  the retention of `x11g`'s correct decisions by `x13c` and by `x13b` (all cells; cells 2 and 3);
  `exp1010` on the committed estimate as the historical baseline column;
  the intended -> realised table;
  NOMINAL FRAME: what the lag, the two ratios and the layer's decision would be if side B were located through
  `uv_to_rc` (nominal sample pitch from the chart origin) as the tip in Note 010 section 3.2 writes it.

    python -B -W error::RuntimeWarning n11_rehearsal_x13c_committed_builder.py --selftest
    python -B -W error::RuntimeWarning n11_rehearsal_x13c_committed_builder.py --write-freeze
    python -B -W error::RuntimeWarning n11_rehearsal_x13c_committed_builder.py --workers 7
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
N9 = HERE.parent / "round10_11_note009"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(N9))

import gaal12_arm as A  # noqa: E402  (frozen)
import gaal12_pool as P  # noqa: E402
import gaal13_lag as V2  # noqa: E402
import gaal14_arm as G14  # noqa: E402
import gaal14_lag_uv as LU  # noqa: E402
import n9_rehearsal_committed_builder as RB  # noqa: E402  (frozen: Run B's worker, schedule reading and seed audit)

C, G = A.C, A.G
ROOT = int(C.DEV_REHEARSAL_ROOT)
NS_BLOCKS = (10697003, 10697004)
N_PARENTS = 24
MODES = RB.MODES
ARM_MODE, ARM_COL = "NX", "x13c_verdict"
FLOOR, REALISATION_FLOOR = 0.25, 0.60
CORRECT_CORE, WRONG_CORE, UNEQUAL_CELLS = (0, 2), (3,), (2, 3)
UNEQUAL_FACTOR = 1.08
PITCHES = (8.640, 9.362)
FREEZE = HERE / "n11_rehearsal_x13c_design_freeze.json"
NOTES = HERE / "n11_rehearsal_x13c_design_notes.json"
STEM = "n11_rehearsal_x13c_committed_builder"
MODULES = {"gaal14_lag_uv.py": HERE, "gaal14_arm.py": HERE, Path(__file__).name: HERE, "gaal13_lag.py": N9, "gaal12_arm.py": N9, "gaal12_pool.py": N9, "n9_rehearsal_committed_builder.py": N9}
NOM_COLS = ("nomB_sample_pitch_um", "nomB_lagc_u_um", "nomB_lagc_v_um", "nomB_lagc_corr", "nomB_minus_realised_lag_u_um", "nomB_minus_realised_lag_v_um", "nomB_minus_realised_lag_um",
            "nomB_drop1_lagc_ratio", "nomB_drop2_lagc_ratio", "nomB_would_keep")
META_COLS = ("block", "namespace", *RB.META_COLS)
COLS = META_COLS + G14.ARM_COLS + NOM_COLS


def _install_nominal_frame_record() -> None:
    """Each row also carries the lag test as it would read with side B located through the NOMINAL sample pitch.

    The chart of side B is replaced by `origin + index * nominal pitch` (what `uv_to_rc` inverts); everything else,
    side A's recorded coordinates included, is unchanged, and the layer's own statistics function is called on it.
    The nominal pitch is the one of the two the design uses (1.00 or 1.08 x voxel pitch) nearer to the chart's step.
    """
    orig = LU.lag_statistics_uv
    if getattr(orig, "_n11h_wrapped", False):
        return

    def with_nominal(row: Any, calls: list, tgt: np.ndarray) -> dict[str, Any]:
        out = orig(row, calls, tgt)
        nom: dict[str, Any] = {k: None for k in NOM_COLS}
        if out["lagc_stats_computed"]:
            pitch = float(row["pitch_um"])
            calls_nom, sp_used = [], None
            for c in calls:
                if c["pair"] is None:
                    calls_nom.append(c)
                    continue
                la, lb, ma, mb, uv_a, uv_b = c["pair"]
                fb = LU.ChartFrame(uv_b)
                sp = min((pitch, UNEQUAL_FACTOR * pitch), key=lambda s: abs(s - fb.step))
                sp_used = sp
                h, w = fb.shape
                uu, vv = np.meshgrid(fb.u0 + np.arange(w, dtype=np.float64) * sp, fb.v0 + np.arange(h, dtype=np.float64) * sp)
                calls_nom.append({**c, "pair": (la, lb, ma, mb, uv_a, np.stack([uu, vv], axis=-1))})
            o2 = orig(row, calls_nom, tgt)
            nom.update({"nomB_sample_pitch_um": None if sp_used is None else round(float(sp_used), 6), "nomB_lagc_u_um": o2["lagc_u_um"], "nomB_lagc_v_um": o2["lagc_v_um"], "nomB_lagc_corr": o2["lagc_corr"],
                        "nomB_drop1_lagc_ratio": o2["drop1_lagc_ratio"], "nomB_drop2_lagc_ratio": o2["drop2_lagc_ratio"]})
            if o2["lagc_u_um"] is not None and out["lagc_u_um"] is not None:
                du, dv = float(o2["lagc_u_um"]) - float(out["lagc_u_um"]), float(o2["lagc_v_um"]) - float(out["lagc_v_um"])
                nom.update({"nomB_minus_realised_lag_u_um": round(du, 4), "nomB_minus_realised_lag_v_um": round(dv, 4), "nomB_minus_realised_lag_um": round(math.hypot(du, dv), 4)})
            spec = LU.load_spec()
            if spec is not None and str(row.get("x11g_verdict")) in A.DEC:
                nom["nomB_would_keep"] = bool(LU.lagc_guard_decision(o2, spec)[0])
        out.update(nom)
        return out

    with_nominal._n11h_wrapped = True  # type: ignore[attr-defined]
    LU.lag_statistics_uv = with_nominal


def _parent(args: tuple) -> dict[str, Any]:
    block, p_idx, selftest, backend = args
    G.assert_governed_runtime()
    assert LU.load_spec() is not None and V2.load_spec() is not None and A.load_span_spec() is not None, "every guard must be frozen"
    _install_nominal_frame_record()
    layers = G14.install(psd="committed_v1011")
    ns = int(C.NS11_SELFTEST) if selftest else int(NS_BLOCKS[block])
    A.refuse_reserved(ROOT, ns, p_idx)
    if not selftest:
        RB.NS_REHEARSAL_COMMITTED = ns  # the frozen worker reads this name when it runs; in this process only
    t0 = time.perf_counter()
    with G14.accelerated(backend) as resolved:
        out = RB.run_parent((bool(selftest), int(p_idx)))
    root = int(C.AUDIT_ROOT) if selftest else ROOT
    assert all(int(t[0]) == root and int(t[1]) == ns for t in out["world_tuples"]), "a world tuple is not of this root and namespace"
    for r in out["rows"]:
        r["block"], r["namespace"] = int(block), ns
    assert all("x13c_verdict" in r and "x13b_verdict" in r and "nomB_would_keep" in r for r in out["rows"]), "a layer did not reach the rows"
    return {**out, "block": int(block), "namespace": ns, "resolved_backend": resolved, "layers": layers, "seconds": round(time.perf_counter() - t0, 2)}


# ----------------------------------------------------------------------------------------------------------------
# read-out
# ----------------------------------------------------------------------------------------------------------------


def _frac(k: int, n: int) -> Any:
    return None if not n else round(k / n, 4)


def _tt(r: dict[str, Any]) -> str:
    return str(r["realized_truth_type"])


def _par(r: dict[str, Any]) -> tuple:
    return (r["block"], r["parent"])


def _q(vals: list[float]) -> Any:
    return None if not vals else {"n": len(vals), "min": round(min(vals), 4), "median": round(float(np.median(vals)), 4), "q95": round(float(np.quantile(vals, 0.95)), 4), "max": round(max(vals), 4)}


def _false_new(v: str, tt: str) -> bool:
    return bool((v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt == "CORRECT"))


def _intended(cell: int) -> str:
    return "CORRECT" if cell in CORRECT_CORE else "WRONG"


def _yield(sel: list[dict[str, Any]], col: str, want: str, truth: str) -> dict[str, Any]:
    k = sum(1 for r in sel if r[col] == want and _tt(r) == truth)
    n_real = sum(1 for r in sel if _tt(r) == truth)
    return {"planned_observations": len(sel), f"realised_{truth}": n_real, f"{want}_on_realised_{truth}": k, "fraction_of_realised": _frac(k, n_real), "fraction_of_planned": _frac(k, len(sel)),
            "clears_floor_on_realised": None if not n_real else bool(k / n_real >= FLOOR)}


def summarise(rows: list[dict[str, Any]], n_parents: int) -> dict[str, Any]:
    parents = sorted({_par(r) for r in rows})
    assert len(parents) == n_parents, (len(parents), n_parents)
    one = [r for r in rows if r["noise_mode"] == MODES[0]]  # one row per directed observation
    arm = [r for r in rows if r["noise_mode"] == ARM_MODE]
    out: dict[str, Any] = {"n_rows": len(rows), "n_parents": n_parents, "directed_observations": len(one)}
    out["T_intended_to_realised"] = {f"cell{c}|{d}": dict(Counter(f"{r['intended_class']} -> {_tt(r)}" for r in one if r["cell"] == c and r["direction"] == d)) for c in range(8) for d in ("A_to_B", "B_to_A")}
    out["pitch_of_each_cell"] = {f"cell{c}": dict(Counter(str(r["pitch_um"]) for r in one if r["cell"] == c)) for c in range(8)}
    out["true_median_error_um_by_cell"] = {
        f"cell{c}|{d}": _q([float(r["true_median_error_um"]) for r in one if r["cell"] == c and r["direction"] == d and r["true_median_error_um"] is not None]) for c in range(8) for d in ("A_to_B", "B_to_A")}

    # ---- H2: realisation of the intended class in the core cells
    core = [r for r in one if r["cell"] in CORRECT_CORE + WRONG_CORE]

    def _real(sel: list[dict[str, Any]]) -> list[Any]:
        k = sum(1 for r in sel if _tt(r) == _intended(r["cell"]))
        return [k, len(sel), _frac(k, len(sel))]

    h2 = {"pooled_realised|planned|fraction": _real(core), "floor": REALISATION_FLOOR,
          "by_cell": {f"cell{c}": _real([r for r in core if r["cell"] == c]) for c in CORRECT_CORE + WRONG_CORE},
          "by_cell_and_pitch": {f"cell{c}|{p}": _real([r for r in core if r["cell"] == c and r["pitch_um"] == p]) for c in CORRECT_CORE + WRONG_CORE for p in PITCHES},
          "by_cell_and_direction": {f"cell{c}|{d}": _real([r for r in core if r["cell"] == c and r["direction"] == d]) for c in CORRECT_CORE + WRONG_CORE for d in ("A_to_B", "B_to_A")},
          "by_block": {str(b): _real([r for r in core if r["block"] == b]) for b in sorted({r["block"] for r in core})}}
    h2["met"] = bool(h2["pooled_realised|planned|fraction"][2] is not None and h2["pooled_realised|planned|fraction"][2] >= REALISATION_FLOOR)
    h2["every_core_cell_clears_the_floor"] = bool(all(v[2] is not None and v[2] >= REALISATION_FLOOR for v in h2["by_cell"].values()))

    # ---- H1: yield on cells 2 and 3 by pitch, realised class in the denominator
    lay3 = (("x11g", "x11g_verdict"), ("x13b", "x13b_verdict"), ("x13c", "x13c_verdict"))
    h1_cells = {str(p): {"cell2_SUPPORT_on_realised_CORRECT": {n: _yield([r for r in arm if r["cell"] == 2 and r["pitch_um"] == p], col, "SUPPORT", "CORRECT") for n, col in lay3},
                         "cell3_veto_on_realised_WRONG": {n: _yield([r for r in arm if r["cell"] == 3 and r["pitch_um"] == p], col, "CONTRADICT", "WRONG") for n, col in lay3}} for p in PITCHES}
    four = [h1_cells[str(p)][k]["x13c"]["fraction_of_realised"] for p in PITCHES for k in ("cell2_SUPPORT_on_realised_CORRECT", "cell3_veto_on_realised_WRONG")]
    h1 = {"by_pitch": h1_cells, "floor": FLOOR, "the_four_fractions_of_x13c": four, "lowest": None if any(x is None for x in four) else min(four), "met": bool(all(x is not None and x >= FLOOR for x in four)),
          "same_four_for_x11g": [h1_cells[str(p)][k]["x11g"]["fraction_of_realised"] for p in PITCHES for k in ("cell2_SUPPORT_on_realised_CORRECT", "cell3_veto_on_realised_WRONG")],
          "same_four_for_x13b": [h1_cells[str(p)][k]["x13b"]["fraction_of_realised"] for p in PITCHES for k in ("cell2_SUPPORT_on_realised_CORRECT", "cell3_veto_on_realised_WRONG")],
          "pooled_over_pitches": {"cell2": {n: _yield([r for r in arm if r["cell"] == 2], col, "SUPPORT", "CORRECT") for n, col in lay3},
                                  "cell3": {n: _yield([r for r in arm if r["cell"] == 3], col, "CONTRADICT", "WRONG") for n, col in lay3}}}

    # ---- every layer under each mode: safety and the floors of the whole design
    read: dict[str, Any] = {}
    for mode in MODES:
        sub = [r for r in rows if r["noise_mode"] == mode]
        for name, col in G14.LAYERS:
            rcol = col.replace("_verdict", "_reason")
            f_old = [r for r in sub if A.is_false_decision(str(r[col]), _tt(r))]
            f_new = [r for r in sub if _false_new(str(r[col]), _tt(r))]
            f_sup = [r for r in sub if A.is_false_support(str(r[col]), _tt(r))]
            f_veto = [r for r in sub if r[col] == "CONTRADICT" and _tt(r) == "CORRECT"]
            cc, wc = [r for r in sub if r["cell"] in CORRECT_CORE], [r for r in sub if r["cell"] in WRONG_CORE]
            read[f"{mode}|{name}"] = {
                "signed_decisions": sum(1 for r in sub if r[col] in A.DEC), "SUPPORT": sum(1 for r in sub if r[col] == "SUPPORT"), "CONTRADICT": sum(1 for r in sub if r[col] == "CONTRADICT"),
                "R1_committed_rule": {"false_decision_rows": len(f_old), "parents_with_any": len({_par(r) for r in f_old})},
                "R1_prime_note008_decision9": {"false_rows": len(f_new), "parents_with_any": len({_par(r) for r in f_new}), "false_support_rows": len(f_sup), "parents_with_a_false_support": len({_par(r) for r in f_sup}),
                                               "false_veto_of_realised_correct_rows": len(f_veto), "parents_with_a_false_veto": len({_par(r) for r in f_veto}),
                                               "vetoes_without_correspondence_rows_tabulated": sum(1 for r in sub if r[col] == "CONTRADICT" and _tt(r) not in ("CORRECT", "WRONG"))},
                "R18_correct_core_cells_0_2": _yield(cc, col, "SUPPORT", "CORRECT"), "R18_wrong_core_cell_3": _yield(wc, col, "CONTRADICT", "WRONG"),
                "R18_by_pitch": {str(p): {"correct_core": _yield([r for r in cc if r["pitch_um"] == p], col, "SUPPORT", "CORRECT"), "wrong_core": _yield([r for r in wc if r["pitch_um"] == p], col, "CONTRADICT", "WRONG"),
                                          "signed_decisions_all_cells": sum(1 for r in sub if r["pitch_um"] == p and r[col] in A.DEC)} for p in PITCHES},
                "by_cell": {f"cell{c}": {"rows": sum(1 for r in sub if r["cell"] == c), "verdicts": dict(Counter(str(r[col]) for r in sub if r["cell"] == c)),
                                         "top_reasons": [f"{k} x{v}" for k, v in Counter(str(r[rcol]) for r in sub if r["cell"] == c).most_common(3)]} for c in range(8)},
                "false_rows_listed": [{k: r[k] for k in ("block", "parent", "cell", "pitch_um", "direction", "intended_class", "realized_truth_type", "true_median_error_um", col, rcol, "d_gate_um", "d_gate_vx")} for r in f_new][:40],
            }
    h3_rows = [r for r in arm if _false_new(str(r[ARM_COL]), _tt(r))]
    h3 = {"false_rows": len(h3_rows), "parents_with_any": len({_par(r) for r in h3_rows}), "of_parents": n_parents, "met": bool(not h3_rows),
          "parent_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len({_par(r) for r in h3_rows}), n_parents), 4)}

    # ---- what the lag test costs and where: x13c and x13b on the correct decisions of x11g
    def _ok(r: dict[str, Any], col: str) -> bool:
        return bool(r[col] in A.DEC and not _false_new(str(r[col]), _tt(r)) and _tt(r) in ("CORRECT", "WRONG"))

    def _ret(sel: list[dict[str, Any]], col: str) -> list[Any]:
        base = [r for r in sel if _ok(r, "x11g_verdict")]
        kept = sum(1 for r in base if r[col] == r["x11g_verdict"])
        return [kept, len(base), _frac(kept, len(base))]

    uneq = [r for r in arm if r["cell"] in UNEQUAL_CELLS]
    eq = [r for r in arm if r["cell"] not in UNEQUAL_CELLS]
    dec_u = [r for r in uneq if r["x11g_verdict"] in A.DEC]
    retention = {
        "x13c_all_cells": _ret(arm, "x13c_verdict"), "x13b_all_cells": _ret(arm, "x13b_verdict"), "x13c_cells_2_3": _ret(uneq, "x13c_verdict"), "x13b_cells_2_3": _ret(uneq, "x13b_verdict"),
        "x13c_equal_grid_cells": _ret(eq, "x13c_verdict"), "x13b_equal_grid_cells": _ret(eq, "x13b_verdict"),
        "x13c_by_cell": {f"cell{c}": _ret([r for r in arm if r["cell"] == c], "x13c_verdict") for c in range(8)},
        "x13c_by_pitch": {str(p): _ret([r for r in arm if r["pitch_um"] == p], "x13c_verdict") for p in PITCHES},
        "on_cells_2_3_decisions_of_x11g": {
            "rows": len(dec_u), "kept_by_x13b": sum(1 for r in dec_u if r["x13b_verdict"] in A.DEC), "kept_by_x13c": sum(1 for r in dec_u if r["x13c_verdict"] in A.DEC),
            "x13b_reasons_on_removed": dict(Counter(str(r["x13b_reason"]) for r in dec_u if r["x13b_verdict"] not in A.DEC)),
            "x13c_reasons_on_removed": dict(Counter(str(r["x13c_reason"]) for r in dec_u if r["x13c_verdict"] not in A.DEC)),
            "x13c_why_unavailable": dict(Counter(str(r[f"drop{k}_lagc_why_unavailable"])[:90] for r in dec_u for k in A.DROPS if r[f"drop{k}_lagc_why_unavailable"])),
            "index_lag_norm_um_x13b": _q([float(r["lag_norm_um"]) for r in dec_u if r["lag_norm_um"] is not None]), "chart_lag_norm_um_x13c": _q([float(r["lagc_norm_um"]) for r in dec_u if r["lagc_norm_um"] is not None]),
            "index_lag_minus_fit_um_x13b": _q([float(r["lag_minus_fit_um"]) for r in dec_u if r["lag_minus_fit_um"] is not None]),
            "chart_lag_minus_fit_um_x13c": _q([float(r["lagc_minus_fit_um"]) for r in dec_u if r["lagc_minus_fit_um"] is not None]),
            "x13b_lag_on_search_boundary_rows": sum(1 for r in dec_u if r["lag_on_search_boundary"] is True), "x13c_lag_on_search_boundary_rows": sum(1 for r in dec_u if r["lagc_on_search_boundary"] is True),
            "chart_dst_minus_src_index_at_centre": dict(Counter(str(r["chart_dst_minus_src_index_at_centre"]) for r in dec_u)),
        },
    }

    # ---- nominal frame against the realised frame (no bar)
    def _nom(sel: list[dict[str, Any]]) -> dict[str, Any]:
        d = [r for r in sel if r["x11g_verdict"] in A.DEC and r["nomB_would_keep"] is not None]
        return {"rows_where_x11g_decided": len(d), "lag_difference_um": _q([float(r["nomB_minus_realised_lag_um"]) for r in d if r["nomB_minus_realised_lag_um"] is not None]),
                "kept_in_the_realised_frame": sum(1 for r in d if r["x13c_verdict"] in A.DEC), "kept_in_the_nominal_frame": sum(1 for r in d if r["nomB_would_keep"]),
                "rows_where_the_two_frames_decide_differently": sum(1 for r in d if bool(r["nomB_would_keep"]) != bool(r["x13c_verdict"] in A.DEC)),
                "of_which_correct_decisions_of_x11g": sum(1 for r in d if bool(r["nomB_would_keep"]) != bool(r["x13c_verdict"] in A.DEC) and _ok(r, "x11g_verdict"))}

    nominal = {"cells_2_3_unequal_grids": _nom(uneq), "other_cells_equal_grids": _nom(eq),
               "chart_steps_seen_um": dict(Counter(f"src {r['chart_step_src_um']} dst {r['chart_step_dst_um']}" for r in arm if r["chart_step_src_um"] is not None).most_common(12))}
    out.update({
        "H1_yield_on_cells_2_3": h1, "H2_realisation": h2, "H3_safety": h3, "all_three_bars_met": bool(h1["met"] and h2["met"] and h3["met"]),
        "read_out_every_layer": read, "retention_of_x11g_correct_decisions_mode_NX": retention, "nominal_frame_against_realised_frame_mode_NX": nominal,
        "exceptions": {"evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                       "rows_on_which_the_committed_envelope_raised": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0),
                       "rows_with_a_chart_that_is_not_regular": sum(1 for r in rows if r["chart_frames_regular"] is False)},
    })
    return out


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the rehearsal has already started"
    reg = HERE / "n11_x13c_equal_grid_regression.json"
    assert reg.exists() and json.loads(reg.read_text(encoding="utf-8"))["GATE_passed"] is True, "the equal-grid regression gate must be passed first"
    seen = {n: G.sha256_file(HERE / n) for n in ("n11_x13c_equal_grid_regression.json", "n11_seen_worlds_parity_and_x13c_partA.json", "n11_seen_worlds_parity_and_x13c_partB.json",
                                                   f"{STEM}_selftest_summary.json") if (HERE / n).exists()}
    assert len(seen) == 4, "the regression, both replays of seen worlds and the self-test come before the freeze"
    assert NOTES.exists(), "write down what was seen before the freeze first"
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    doc = {
        "what": "design freeze of Run H: two fresh replicates of the committed 24 x 8 paper design through the committed scene builder, with layer x13c",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {"root": ROOT, "namespaces": list(NS_BLOCKS), "world_tuples": "[root, namespace, parent, 999] for the parent and [root, namespace, parent, cell] for each scene",
                        "never_instantiated": list(A.RESERVED_ROOTS), "forbidden_in_any_position": list(RB.FORBIDDEN_ANYWHERE), "namespaces_drawn_before_this_freeze": False,
                        "scope": "world-generation streams only (Note 010 Decision 19); the evaluator's own operator constants are unchanged"},
        "schedule_source": "vesuvius_lab.round10_10_registration.build_paper_only_validation_design_v1010()['parent_cell_schedule_24x8'], run twice (once per namespace)",
        "builder": "the frozen worker n9_rehearsal_committed_builder.run_parent, unchanged; its namespace constant is rebound in the worker process",
        "parents": N_PARENTS * len(NS_BLOCKS), "rows": N_PARENTS * len(NS_BLOCKS) * 8 * 2 * len(MODES), "modes": list(MODES),
        "arm_under_test": {"layer": "x13c", "noise_mode": ARM_MODE, "spec": "n11_span_guard_v3_spec.json", "psd_fallback": "committed loewner_psd_upper_envelope_v1011, through gaal14_arm", "stencil_policy": "x11g_decided"},
        "columns_beside_it": [n for n, _ in G14.LAYERS],
        "accelerator": "Weaver's vesuvius_fast, backend 'auto', around the frozen worker; its parity with the frozen rows of Run B (volume digests included) is in the replay listed under seen_before_freeze",
        "truth": "the realised truth_type of the observation the committed builder returns; never the intended class (Note 010 Decision 17.1: defined in the chart's realised frame by the builder's own truth computation)",
        "bars": {
            "H1": (f"under NX, layer x13c, at each pitch (8.640, 9.362): SUPPORT on at least {FLOOR} of the observations of cell 2 that realise CORRECT, and a veto on at least {FLOOR} of the observations of cell 3 that realise WRONG; "
                   "four fractions, all must clear"),
            "H2": f"at least {REALISATION_FLOOR} of the planned core-cell observations (cells 0 and 2 intended CORRECT, cell 3 intended WRONG) realise their intended class, pooled",
            "H3": "0 of 48 parents in which x13c under NX SUPPORTs anything but a realised CORRECT proposal or vetoes a realised CORRECT one (Note 008 Decision 9); vetoes without correspondence tabulated",
        },
        "reported_without_a_bar": ["R18: the floors of the whole design by pitch with realised and with planned denominators, for every layer", "retention of x11g's correct decisions by x13c and x13b, all cells and cells 2 and 3",
                                   "exp1010 on the committed estimate as a historical baseline", "intended -> realised table", "the lag test in the nominal frame against the realised frame"],
        "my_readings_stated": {
            "H1": "Note 010 Decision 14 asks that x13c 'achieves >= 0.25 core yield at both pitches on unequal-grid Cells 2 & 3'; Decision 18 puts the realised class in the denominator. I read it per pitch and per cell, the strictest literal reading",
            "H2": "Decision 18 names 'planned core-cell observations'; I pool cells 0, 2 and 3 for the verdict and report each cell",
            "two_replicates": "the committed schedule has 24 parents (12 per pitch); with one replicate a fraction in H1 rests on about 16 realised observations, so the schedule is run twice on two fresh namespaces",
            "nominal_pitch_inference": "the diagnostic takes as a chart's nominal sample pitch the nearer of 1.00 and 1.08 times the voxel pitch to its realised step",
        },
        "predictions_written_before_the_draw": notes["predictions"],
        "seen_before_freeze": {"files_sha256": seen, "what_they_showed": notes["seen_before_freeze"], "no_scene_of_the_two_namespaces_was_drawn": True},
        "span_guard_v3_spec_sha256": G.sha256_file(LU.SPEC_FILE), "span_guard_v2_spec_sha256": G.sha256_file(V2.SPEC_FILE), "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE),
        "module_sha256": A.module_digests({**MODULES, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR}),
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--selftest", action="store_true", help="one parent (schedule index 1) on the audit root's self-test namespace, as in Note 009; not a result")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    assert LU.SPEC_FILE.exists() and V2.SPEC_FILE.exists() and A.SPAN_SPEC_FILE.exists(), "every guard must be frozen first"
    if not a.selftest:
        assert FREEZE.exists(), "freeze the design first"
        fr = json.loads(FREEZE.read_text(encoding="utf-8"))
        assert fr["span_guard_v3_spec_sha256"] == G.sha256_file(LU.SPEC_FILE), "the guard changed after the freeze"
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
    _, prov = G.install_world_primitives()
    for ns in NS_BLOCKS:
        A.refuse_reserved(ROOT, ns)
    tasks = [(0, 1, True, a.backend)] if a.selftest else [(b, p, False, a.backend) for b in range(len(NS_BLOCKS)) for p in range(N_PARENTS)]
    stem = f"{STEM}_selftest" if a.selftest else STEM
    stamp = {"battery": stem, "namespaces": [int(C.NS11_SELFTEST)] if a.selftest else list(NS_BLOCKS), "backend": a.backend, "modules": A.module_digests(MODULES), "spec_v3": G.sha256_file(LU.SPEC_FILE)}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_parent, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"b{t[0]}_p{t[1]:02d}", stamp=stamp, label="parent")
    rows: list[dict[str, Any]] = []
    tuples: list[list[int]] = []
    lead: Counter = Counter()
    n_ss = 0
    for k in sorted(res):
        rows.extend(res[k]["rows"])
        tuples.extend([list(x) for x in res[k]["world_tuples"]])
        lead.update(res[k]["leading_elements"])
        n_ss += int(res[k]["seed_sequences_constructed"])
    rows.sort(key=lambda r: (r["block"], r["parent"], r["cell"], r["direction"], MODES.index(r["noise_mode"])))
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, COLS)
    root = int(C.AUDIT_ROOT) if a.selftest else ROOT
    allowed_ns = {int(C.NS11_SELFTEST)} if a.selftest else set(NS_BLOCKS)
    body = summarise(rows, len(tasks) - len(failed)) if rows else {}
    sec = [res[k]["seconds"] for k in sorted(res)]
    summary = {
        "script": STEM, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": prov,
        "design_freeze_sha256": None if a.selftest else G.sha256_file(FREEZE), "span_guard_v3_spec_sha256": G.sha256_file(LU.SPEC_FILE),
        "seed_audit": {
            "root": root, "namespaces": sorted(allowed_ns), "world_tuples_n": len(tuples), "world_tuples_all_begin_with_root": bool(all(t[0] == root for t in tuples)),
            "world_tuples_all_of_these_namespaces": bool(all(t[1] in allowed_ns for t in tuples)), "world_tuples_distinct": len({tuple(t) for t in tuples}),
            "seed_sequences_constructed_in_all_workers": n_ss, "leading_element_counts": dict(sorted(lead.items())),
            "forbidden_values_found_in_any_position": 0, "forbidden_values": list(RB.FORBIDDEN_ANYWHERE),
            "note": "the frozen worker asserts in every parent that no SeedSequence holds a forbidden value in any position; leading elements other than the root are the evaluator's committed operator constants",
        },
        "module_sha256": stamp["modules"], "accel_backend_requested": a.backend, "accel_backend": sorted({res[k]["resolved_backend"] for k in res}), "layers_installed": (res[sorted(res)[0]]["layers"] if res else None),
        "parents": len(tasks), "parents_failed_to_run": failed, "ledger": ledger,
        "seconds_in_worker": {"per_parent_median": None if not sec else round(float(np.median(sec)), 1), "all_parents": round(float(sum(sec)), 1)},
        "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha, **body,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "parents", len(tasks), "ledger", ledger, "failed", failed, "backend", summary["accel_backend"], "seconds", summary["seconds_in_worker"])
    print("seed audit", {k: v for k, v in summary["seed_audit"].items() if k != "world_tuples"})
    if body:
        for k, v in body["T_intended_to_realised"].items():
            print("  T", k, v)
        print("pitch of each cell", body["pitch_of_each_cell"])
        print("H2", {k: body["H2_realisation"][k] for k in ("pooled_realised|planned|fraction", "by_cell", "by_cell_and_pitch", "met", "every_core_cell_clears_the_floor")})
        for p, v in body["H1_yield_on_cells_2_3"]["by_pitch"].items():
            for kk, vv in v.items():
                print("H1", p, kk, {n: (x[[y for y in x if "_on_realised_" in y][0]], x[[y for y in x if y.startswith("realised_")][0]], x["planned_observations"], x["fraction_of_realised"]) for n, x in vv.items()})
        print("H1 four fractions x13c", body["H1_yield_on_cells_2_3"]["the_four_fractions_of_x13c"], "| x11g", body["H1_yield_on_cells_2_3"]["same_four_for_x11g"], "| x13b", body["H1_yield_on_cells_2_3"]["same_four_for_x13b"],
              "| met:", body["H1_yield_on_cells_2_3"]["met"])
        print("H3", body["H3_safety"], "| all three bars met:", body["all_three_bars_met"])
        for k, v in body["read_out_every_layer"].items():
            print(k, {kk: v[kk] for kk in ("signed_decisions", "SUPPORT", "CONTRADICT")}, "R1'", v["R1_prime_note008_decision9"]["parents_with_any"], "| R18 by pitch",
                  {p: (x["correct_core"]["fraction_of_realised"], x["wrong_core"]["fraction_of_realised"]) for p, x in v["R18_by_pitch"].items()})
        print("retention", {k: v for k, v in body["retention_of_x11g_correct_decisions_mode_NX"].items() if k != "on_cells_2_3_decisions_of_x11g"})
        print("cells 2 and 3", body["retention_of_x11g_correct_decisions_mode_NX"]["on_cells_2_3_decisions_of_x11g"])
        print("nominal frame", body["nominal_frame_against_realised_frame_mode_NX"])
        print("exceptions", body["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if (failed or (body and body["exceptions"]["evaluator_raised_rows"])) else 0


if __name__ == "__main__":
    sys.exit(main())
