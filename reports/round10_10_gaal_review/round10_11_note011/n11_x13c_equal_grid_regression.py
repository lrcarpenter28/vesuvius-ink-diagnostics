"""Note 011, Task 1, gate 1 - the equal-grid regression of layer `x13c` (Note 010, Decision 14, item 1).

`0.00 CU`, CPU only, NO NEW ENTROPY: the worlds are Run E's (Note 009, namespace `10696117`), already drawn and
reported.  The gate has to be passed before any fresh namespace is drawn for the third design.

WHAT IS RUN
The frozen battery's own worker (`n9_span_guard_v2_confirmation._unit`), with the new layer installed underneath the
frozen lag layer, so that every row carries both `x13b` (array indices, frozen) and `x13c` (chart coordinates, new),
computed from the same three image pairs.

WHAT IS COMPARED, ROW BY ROW
  R0  the 139 frozen columns against the frozen row table of Run E, as strings after the same CSV writer.  This is also
      the check of the accelerator on every row of that battery, when the run uses it.
  R1  verdicts: `x13c_verdict` against `x13b_verdict` on every row, and the reason (the two layers name their two
      abstentions differently; the names are mapped).  Gate: 0 rows differ.
  R2  lags, unrounded, from the frozen `RigidPeak` and the new `RigidPeakUV` on the same pairs, at the frozen stencil
      and both reduced ones.  `x13b` writes steps times the voxel pitch; `x13c` writes um of the realised chart frame.
      The comparison is made in `x13b`'s unit (the new layer returns its result in that unit too).  Gate: largest
      difference at most `1e-3 um` (Note 010 allows `1e-3 um` or exact).
  R3  the two ratio columns, the edge-of-window flags, the pixel counts and the reasons for an unformed ratio.
  R4  no gate, a measurement: what the lag would be if side B were located with `uv_to_rc` (the nominal pitch), as the
      tip in Note 010 section 3.2 writes it, against the realised frame this layer uses.

    python -B -W error::RuntimeWarning n11_x13c_equal_grid_regression.py --units 48 --workers 7 --backend auto
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
N9 = HERE.parent / "round10_11_note009"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(N9))

import gaal12_arm as A  # noqa: E402  (frozen, Note 009)
import gaal12_pool as P  # noqa: E402
import gaal13_lag as V2  # noqa: E402  (frozen: layer x13b)
import gaal14_lag_uv as LU  # noqa: E402  (new: layer x13c)
import n9_span_guard_v2_confirmation as RE  # noqa: E402  (frozen: Run E)

G = A.G
STEM = "n11_x13c_equal_grid_regression"
FROZEN_ROWS = N9 / "n9_span_guard_v2_confirmation_rows.csv"
KEY = ("world", "family", "material", "offset_label", "direction")
REG_COLS = ("reg_stencils_compared", "reg_max_abs_lag_diff_um_x13b_unit", "reg_max_abs_corr_diff", "reg_all_flags_equal", "reg_literal_uv_to_rc_minus_realised_u_um",
            "reg_literal_uv_to_rc_minus_realised_v_um", "reg_seconds_x13b_peaks", "reg_seconds_x13c_peaks")
COLS = RE.COLS + LU.LAGC_COLS + REG_COLS
GATE_LAG_UM = 1e-3
REASON_MAP = {LU.REASON_LAGC_INCONSISTENT: V2.REASON_LAG_INCONSISTENT, LU.REASON_LAGC_UNAVAILABLE: V2.REASON_LAG_UNAVAILABLE}
MODULES = {"gaal14_lag_uv.py": HERE, Path(__file__).name: HERE, "gaal13_lag.py": N9, "gaal12_arm.py": N9, "gaal12_worlds.py": N9, "n9_span_guard_v2_confirmation.py": N9, "n9_span_guard_confirmation.py": N9}


def _install_pairwise_record() -> None:
    """Wrap the new layer's statistics function so that each row also carries the unrounded comparison of the two peaks."""
    orig = LU.lag_statistics_uv
    if getattr(orig, "_n11_wrapped", False):
        return

    def both(row: Any, calls: list, tgt: np.ndarray) -> dict[str, Any]:
        out = orig(row, calls, tgt)
        reg: dict[str, Any] = {k: None for k in REG_COLS}
        if out["lagc_stats_computed"]:
            pitch = float(row["pitch_um"])
            n3 = int(row.get("n_outer_stations") or 0)
            reduced = {int(c["k_extra"]): c for c in calls if c["k_extra"] is not None}
            direct = [c for c in calls if c["k_extra"] is None]
            dl, dc, flags, n_cmp, t_b, t_c = [], [], True, 0, 0.0, 0.0
            lit: Any = None
            for k, c in (("k0", direct[0]), ("k1", reduced.get(n3 - 2)), ("k2", reduced.get(n3 - 3))):
                if c is None or c["pair"] is None:
                    continue
                la, lb, ma, mb, uv_a, uv_b = c["pair"]
                t0 = time.perf_counter()
                pb = V2.RigidPeak(la, lb, ma, mb, tgt, pitch).best()
                t1 = time.perf_counter()
                pc = LU.RigidPeakUV(la, lb, ma, mb, tgt, uv_a, uv_b, pitch).best()
                t2 = time.perf_counter()
                t_b, t_c = t_b + (t1 - t0), t_c + (t2 - t1)
                n_cmp += 1
                if bool(pb.get("available")) != bool(pc.get("available")):
                    flags = False
                    continue
                if not pb.get("available"):
                    continue
                dl.append(max(abs(pc["lag_u_x13b_unit"] - pb["lag_u_um"]), abs(pc["lag_v_x13b_unit"] - pb["lag_v_um"])))
                dc.append(abs(pc["corr"] - pb["corr"]))
                sec_b, sec_c = pb["highest_corr_three_or_more_voxels_away"], pc["highest_corr_three_or_more_steps_away"]
                flags = flags and pb["pixels"] == pc["pixels"] and pb["on_search_boundary"] == pc["on_search_boundary"] and (abs(sec_b - sec_c) <= 1e-9 or (np.isnan(sec_b) and np.isnan(sec_c)))
                if k == "k0":  # side B located with the NOMINAL pitch from B's origin, as `uv_to_rc` does (these charts are sampled at the voxel pitch)
                    fb = LU.ChartFrame(uv_b)
                    h, w = fb.shape
                    uu, vv = np.meshgrid(fb.u0 + np.arange(w, dtype=np.float64) * pitch, fb.v0 + np.arange(h, dtype=np.float64) * pitch)
                    pn = LU.RigidPeakUV(la, lb, ma, mb, tgt, uv_a, np.stack([uu, vv], axis=-1), pitch).best()
                    if pn.get("available"):
                        lit = (pn["lag_u_um"] - pc["lag_u_um"], pn["lag_v_um"] - pc["lag_v_um"])
            reg.update({"reg_stencils_compared": n_cmp, "reg_max_abs_lag_diff_um_x13b_unit": (max(dl) if dl else None), "reg_max_abs_corr_diff": (max(dc) if dc else None), "reg_all_flags_equal": bool(flags),
                        "reg_literal_uv_to_rc_minus_realised_u_um": None if lit is None else round(lit[0], 4), "reg_literal_uv_to_rc_minus_realised_v_um": None if lit is None else round(lit[1], 4),
                        "reg_seconds_x13b_peaks": round(t_b, 4), "reg_seconds_x13c_peaks": round(t_c, 4)})
        out.update(reg)
        return out

    both._n11_wrapped = True  # type: ignore[attr-defined]
    LU.lag_statistics_uv = both
    LU.LAGC_COLS = tuple(LU.LAGC_COLS)  # unchanged; the extra keys ride along in the row and are written by this script's column list


def _unit(args: tuple) -> dict[str, Any]:
    backend, ns, world, family = args
    G.assert_governed_runtime()
    LU.KEEP_RAW = False
    _install_pairwise_record()
    LU.install()  # first: the frozen lag layer is then installed on top of it by the frozen worker
    t0 = time.perf_counter()
    if backend == "python":
        resolved, rows = "python", RE._unit((ns, world, family, False))
    else:
        from vesuvius_lab.round10_registration_accel import enable_round10_fast_hotpaths

        with enable_round10_fast_hotpaths(backend=backend) as resolved:
            rows = RE._unit((ns, world, family, False))
    assert all("x13c_verdict" in r and "x13b_verdict" in r for r in rows), "a lag layer did not reach the rows"
    return {"rows": rows, "resolved_backend": str(resolved), "seconds": round(time.perf_counter() - t0, 2)}


def _read(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _q(vals: list[float]) -> Any:
    return None if not vals else {"n": len(vals), "median": float(np.median(vals)), "q95": float(np.quantile(vals, 0.95)), "max": float(np.max(vals))}


def main() -> int:
    runtime = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=int, default=48)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--tag", default="", help="suffix of the output names (a preview on a few units must not be mistaken for the gate)")
    a = ap.parse_args()
    import gaal11_flat_lib as F

    ns = int(RE.NS_GUARD_V2_CONFIRM)
    A.refuse_reserved(ns)
    spec = LU.load_spec()
    units = [(w, fam) for w in range(RE.N_WORLDS) for fam in F.L.FAMILIES][: a.units]
    stem = STEM + (f"_{a.tag}" if a.tag else "")
    stamp = {"script": STEM, "backend": a.backend, "ns": ns, "modules": A.module_digests(MODULES), "spec_v3": G.sha256_file(LU.SPEC_FILE) if LU.SPEC_FILE.exists() else None,
             "spec_v2": G.sha256_file(V2.SPEC_FILE), "frozen_rows": G.sha256_file(FROZEN_ROWS)}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_unit, [(a.backend, ns, w, fam) for w, fam in units], workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[2]:04d}_{t[3][:2]}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]["rows"]]
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in RE.COLS[:14]))
    sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, COLS)

    # R0: the frozen columns against the frozen table
    frozen = {tuple(r[k] for k in KEY): r for r in _read(FROZEN_ROWS)}
    mine = {tuple(r[k] for k in KEY): r for r in _read(HERE / f"{stem}_rows.csv")}
    assert len(mine) == len(rows), "the row key is not unique"
    missing = [list(k) for k in mine if k not in frozen]
    mism = [{"row": list(k), "column": c, "frozen": frozen[k][c], "here": r[c]} for k, r in mine.items() if k in frozen for c in RE.COLS if r[c] != frozen[k][c]]
    r0 = {"columns_compared_per_row": len(RE.COLS), "rows_compared": len(mine) - len(missing), "rows_not_found_in_the_frozen_table": len(missing), "cells_compared": (len(mine) - len(missing)) * len(RE.COLS),
          "cells_that_differ": len(mism), "differences_by_column": dict(Counter(m["column"] for m in mism).most_common()), "first_differences": mism[:30]}

    # R1: verdicts and reasons
    def _reason(r: dict[str, Any]) -> str:
        return REASON_MAP.get(str(r["x13c_reason"]), str(r["x13c_reason"]))

    v_diff = [r for r in rows if str(r["x13c_verdict"]) != str(r["x13b_verdict"])]
    rs_diff = [r for r in rows if _reason(r) != str(r["x13b_reason"])]
    judged = [r for r in rows if r["x11g_verdict"] in A.DEC]
    r1 = {"spec_v3_present": spec is not None, "rows": len(rows), "rows_judged_by_the_lag_test_decisions_of_x11g": len(judged), "rows_whose_verdict_differs": len(v_diff), "rows_whose_reason_differs_after_mapping_the_names": len(rs_diff),
          "x13b_verdicts": dict(Counter(str(r["x13b_verdict"]) for r in rows)), "x13c_verdicts": dict(Counter(str(r["x13c_verdict"]) for r in rows)),
          "verdict_differences_listed": [{k: r[k] for k in (*KEY, "x11g_verdict", "x13b_verdict", "x13b_reason", "x13c_verdict", "x13c_reason", "lag_detail", "lagc_detail")} for r in v_diff][:40]}

    # R2: unrounded lags
    lagged = [r for r in rows if r["lagc_stats_computed"]]
    assert all(bool(r["lag_stats_computed"]) == bool(r["lagc_stats_computed"]) for r in rows), "the two layers computed their statistics on different rows"
    d_lag = [float(r["reg_max_abs_lag_diff_um_x13b_unit"]) for r in lagged if r["reg_max_abs_lag_diff_um_x13b_unit"] is not None]
    d_cor = [float(r["reg_max_abs_corr_diff"]) for r in lagged if r["reg_max_abs_corr_diff"] is not None]
    r2 = {"rows_with_lag_statistics": len(lagged), "stencil_pairs_compared": int(sum(int(r["reg_stencils_compared"] or 0) for r in lagged)), "rows_with_a_lag_on_both_sides": len(d_lag),
          "abs_lag_difference_um_in_the_unit_of_x13b": _q(d_lag), "abs_correlation_difference": _q(d_cor), "gate_um": GATE_LAG_UM, "gate_met": bool(d_lag and max(d_lag) <= GATE_LAG_UM),
          "rows_above_1e-6_um": sum(1 for x in d_lag if x > 1e-6), "rows_above_1e-9_um": sum(1 for x in d_lag if x > 1e-9), "rows_exactly_equal": sum(1 for x in d_lag if x == 0.0)}

    # R3: ratios, flags, reasons for an unformed ratio; and the unit
    def _num(x: Any) -> Any:
        return None if x is None else float(x)

    ratio_diffs, along_diffs, why_diff, bnd_diff, none_mismatch = [], [], 0, 0, 0
    for r in lagged:
        for d in A.DROPS:
            xb, xc = _num(r[f"drop{d}_lag_ratio"]), _num(r[f"drop{d}_lagc_ratio"])
            if (xb is None) != (xc is None):
                none_mismatch += 1
            elif xb is not None:
                ratio_diffs.append(abs(xb - xc))
            ab, ac = _num(r[f"drop{d}_lag_along_rel"]), _num(r[f"drop{d}_lagc_along_rel"])
            if ab is not None and ac is not None:
                along_diffs.append(abs(ab - ac))
            why_diff += int(str(r[f"drop{d}_lag_why_unavailable"]) != str(r[f"drop{d}_lagc_why_unavailable"]))
            bnd_diff += int(r[f"drop{d}_lag_on_search_boundary"] != r[f"drop{d}_lagc_on_search_boundary"])
        bnd_diff += int(r["lag_on_search_boundary"] != r["lagc_on_search_boundary"])
    kappa = {}
    for p in sorted({float(r["pitch_um"]) for r in lagged}):
        steps = sorted({float(r["chart_step_src_um"]) for r in lagged if float(r["pitch_um"]) == p and r["chart_step_src_um"] is not None})
        kappa[str(p)] = {"chart_step_um": steps, "step_over_pitch": [round(s / p, 6) for s in steps], "nominal_minus_realised_at_the_chart_centre_um_per_axis": [round(F.L.HALF_EXTENT_UM * (1.0 - s / p), 4) for s in steps]}
    unit_rows = [r for r in lagged if r["lag_norm_um"] is not None and r["lagc_norm_um"] is not None and float(r["lag_norm_um"]) > 0]
    r3 = {"ratio_columns_compared": len(ratio_diffs), "abs_ratio_difference_as_written_5_decimals": _q(ratio_diffs), "ratios_formed_by_one_layer_only": none_mismatch,
          "abs_along_rel_difference_as_written": _q(along_diffs), "reasons_for_an_unformed_ratio_that_differ": why_diff, "edge_of_window_flags_that_differ": bnd_diff,
          "rows_whose_unrounded_flags_or_pixel_counts_differ": sum(1 for r in lagged if r["reg_all_flags_equal"] is False),
          "unit": {"what": "x13b writes steps times the voxel pitch, x13c writes um of the realised chart frame; the written lag columns therefore differ by the factor step / pitch", "by_pitch": kappa,
                   "largest_abs_difference_of_the_written_lag_norm_um": (max(abs(float(r["lagc_norm_um"]) - float(r["lag_norm_um"])) for r in unit_rows) if unit_rows else None),
                   "largest_abs_difference_after_dividing_by_step_over_pitch_um": (max(abs(float(r["lagc_norm_um"]) / (float(r["chart_step_src_um"]) / float(r["pitch_um"])) - float(r["lag_norm_um"])) for r in unit_rows) if unit_rows else None)},
          "chart_frames_regular_on_all_rows": bool(all(r["chart_frames_regular"] for r in lagged if r["chart_frames_regular"] is not None)),
          "chart_index_offset_between_the_two_arrays_at_the_centre": sorted({float(r["chart_dst_minus_src_index_at_centre"]) for r in lagged if r["chart_dst_minus_src_index_at_centre"] is not None})}

    # R4: the nominal-pitch conversion (no gate)
    r4: dict[str, Any] = {"what": "lag at the frozen stencil with side B located by the nominal pitch from its origin (uv_to_rc) minus the lag in the realised frame, um; a constant per pitch means a constant offset in every lag"}
    for p in sorted({float(r["pitch_um"]) for r in lagged}):
        du = [float(r["reg_literal_uv_to_rc_minus_realised_u_um"]) for r in lagged if float(r["pitch_um"]) == p and r["reg_literal_uv_to_rc_minus_realised_u_um"] is not None]
        dv = [float(r["reg_literal_uv_to_rc_minus_realised_v_um"]) for r in lagged if float(r["pitch_um"]) == p and r["reg_literal_uv_to_rc_minus_realised_v_um"] is not None]
        r4[str(p)] = {"rows": len(du), "u_min_median_max": None if not du else [round(min(du), 4), round(float(np.median(du)), 4), round(max(du), 4)],
                      "v_min_median_max": None if not dv else [round(min(dv), 4), round(float(np.median(dv)), 4), round(max(dv), 4)]}
    t_b, t_c = sum(float(r["reg_seconds_x13b_peaks"] or 0) for r in lagged), sum(float(r["reg_seconds_x13c_peaks"] or 0) for r in lagged)
    gate = bool(spec is not None and not v_diff and not rs_diff and r2["gate_met"] and not failed and len(res) == len(units))
    doc = {
        "what": "equal-grid regression of layer x13c against the frozen layer x13b on Run E's worlds (Note 010, Decision 14, item 1); no new entropy",
        "is_a_preview_on_a_subset_not_the_gate": bool(a.units < 48 or a.tag), "runtime": runtime, "namespace_already_drawn": ns, "fresh_entropy_drawn": False,
        "units": len(units), "units_failed": failed, "ledger": ledger, "backend_requested": a.backend, "resolved_backend": sorted({res[k]["resolved_backend"] for k in res}),
        "seconds_per_unit_in_worker": {k: res[k]["seconds"] for k in sorted(res)}, "rows": len(rows), "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": sha,
        "module_sha256": stamp["modules"], "span_guard_v3_spec_sha256": stamp["spec_v3"], "span_guard_v2_spec_sha256": stamp["spec_v2"], "frozen_rows_csv_sha256": stamp["frozen_rows"],
        "R0_frozen_columns_against_the_frozen_table": r0, "R1_verdicts": r1, "R2_unrounded_lags": r2, "R3_ratios_flags_and_unit": r3, "R4_nominal_pitch_conversion_no_gate": r4,
        "peak_cost_seconds_all_rows": {"x13b_full_image_shifts": round(t_b, 1), "x13c_at_the_voters": round(t_c, 1), "ratio": None if t_c <= 0 else round(t_b / t_c, 2)},
        "GATE_passed": gate, "gate_definition": "all 48 units ran; 0 rows whose x13c verdict or (mapped) reason differs from x13b's; largest unrounded lag difference at most 1e-3 um in the unit of x13b",
    }
    print("rows", len(rows), "units", len(units), "failed", failed, "ledger", ledger)
    print("R0", {k: v for k, v in r0.items() if k != "first_differences"})
    for m in mism[:10]:
        print("   R0 DIFF", m)
    print("R1", {k: v for k, v in r1.items() if k != "verdict_differences_listed"})
    for r in r1["verdict_differences_listed"][:10]:
        print("   R1 DIFF", r)
    print("R2", r2)
    print("R3", r3)
    print("R4", r4)
    print("peak cost", doc["peak_cost_seconds_all_rows"])
    print("GATE passed:", gate, "| preview:", doc["is_a_preview_on_a_subset_not_the_gate"])
    print(f"{stem}.json sha256", G.write_json(HERE / f"{stem}.json", doc))
    if not failed:
        P.remove_parts(parts)
    return 0 if (gate or doc["is_a_preview_on_a_subset_not_the_gate"]) else 1


if __name__ == "__main__":
    sys.exit(main())
