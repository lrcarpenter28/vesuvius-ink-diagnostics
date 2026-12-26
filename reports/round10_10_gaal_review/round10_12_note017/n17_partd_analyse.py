"""Note 017, step 3: reading the Part D tables.  Builds nothing, draws nothing.  0.00 CU.

Both halves of the parents; the second is read with the cut-points that `n17_partd_select.py` took from the first.  It writes what
the freeze says is reported, marks every prediction held or failed, and applies the rules of the freeze to reach my conclusion
-> n17_partd_analysis.json.  The selection code is in `n17_partd_select.py`, which the freeze fixes by digest; this script is not
fixed, so that a slip in a table can be mended without touching how the cuts were chosen.  The predictions are judged as the
freeze words them; `PREDICTION_NUMBERS` below repeats the numbers of the freeze and the freeze script checks that they agree.

Run (from this folder):
  python -B -W error::RuntimeWarning n17_partd_select.py
  python -B -W error::RuntimeWarning n17_partd.py tables --half H2
  python -B -W error::RuntimeWarning n17_partd_analyse.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import n17_partd_derive as D  # noqa: E402
import n17_partd_select as SEL  # noqa: E402
from n17_partd_select import K0, K1, K2, K3, K4, K5, K6, count, is_on_oblique50, op_name, passed, summary_of, yields_of  # noqa: E402

STEM = SEL.STEM
ANALYSIS = HERE / f"{STEM}_analysis.json"
PCTS = (5, 25, 50, 75, 95, 99)
SHARES = (0.35, 0.50, 0.65, 0.80)
MAIN_STATS = ("x_usable", "x_corr00", "x_corr_mean", "x_lag00_um", "pl25_d0_um", "pl25_d0_vx", "pl25_g_um_per_vx", "pl25_asym_um_per_vx", "pl25_rms_um", "zs25", "d5_d0_vx", "d5_g_um_per_vx", "zs5",
              "w_drift_um_per_vx", "w_inconsistency_um_per_vx", "dilution", "drift_excess_um_per_vx", "w_coherence_375", "wa_corr_375", "wb_corr_375", "dx_corr_44", "dx_corr_max", "dx_e_um", "dx_h_um_per_vx",
              "hx_spread_00_um", "hx_spread_22_um", "hx_spread_44_um", "st_dint", "st_dslope", "st_sv", "st_free_p", "st_free_d0_vx", "st_free_g_um_per_vx", "sd_dint", "sd_dslope", "sd_sv",
              "r1", "r2", "r_max", "r_min", "arm_line_d_vx", "arm_line_g_um_per_vx", "arm_lagc_um")

# The numbers of the predictions, as the freeze states them.  [low, high] is a closed interval.
PREDICTION_NUMBERS: dict[str, Any] = {
    "P1": {"median_intercept_within_um": 1.0, "median_slope_below_um_per_vx": 0.25, "share_at_or_above_one_voxel_at_least": 0.95},
    "P2": {"median_slope_over_built_slope": [0.90, 1.10], "share_with_intercept_at_or_above_half_a_voxel_at_most": 0.02},
    "P3": {"share_plane25_intercept_at_or_above_one_voxel": [0.005, 0.10], "share_arm_line_intercept_at_or_above_one_voxel": [0.01, 0.15]},
    "P4": {"median_asymmetry_below_um_per_vx": 0.35, "C7_yield_at_least_C5_yield_minus": 0.02, "C8_and_C10_yields_within": 0.15, "level": 0.99},
    "P5": {"K1_median_dilution_by_share": {"0.35": [0.28, 0.60], "0.50": [0.45, 0.72], "0.65": [0.58, 0.86], "0.80": [0.74, 0.95]}, "K5_median_dilution": [0.90, 1.10], "K4_along_share_0p50_median_dilution": [0.90, 1.20]},
    "P6": {"K1_median_excess_over_built_by_share": {"0.35": [0.50, 1.60], "0.50": [0.50, 1.15], "0.65": [0.50, 1.15], "0.80": [0.50, 1.15]}, "real_shift_median_below": 0.20, "real_shift_p90_below": 0.45},
    "P7": {"K4_along_median_intercept_um_by_share": {"0.35": [10.5, 15.5], "0.50": [5.0, 11.0], "0.65": [2.0, 6.5], "0.80": [0.8, 4.0]}, "slope_over_built_slope_at_share_0p50": [0.40, 0.70]},
    "P8": {"K1_p99_stack_evidence_by_share": {"0.80": [0.0010, 0.0050], "0.65": [0.0020, 0.0080], "0.50": [0.0030, 0.0100], "0.35": [0.0100, 0.0500]}, "K2_median_above": 0.06, "K5_median_above_everywhere": 0.05,
           "K3_median": [0.015, 0.045], "K4_share_0p50_median": [0.004, 0.025]},
    "P9": {"K1_volume_share_at_most": 0.01, "best_yield_on_K4_share_0p50": {"all_shares": [0.25, 0.70], "shares_0p50_to_0p80": [0.40, 0.85]}},
    "P10": {"K2_yield_at_least": 0.85, "K5_yield_at_least": 0.85, "K1_volumes_at_shares_0p50_and_more_passing_in_H2_at_most": 8},
    "P11": {"a_K1_median": [0.75, 1.25], "b_K2_median_abs_below": 0.10, "b_K2_share_below_minus_0p25_under": 0.03, "c_K5_along_slope_1": [0.25, 0.45], "c_K5_across_slope_1": [0.10, 0.30],
            "d_K5_opposing": {"0.5": [-0.60, -0.20], "1": [-2.0, -0.7]}, "e_K4_along_share_0p50": [0.35, 0.65], "e_K4_opposing_share_within_0p25_of_zero_under": 0.25,
            "f_K1_smaller_ratio_below_minus_0p25_under": {"0.65_0.80": 0.05, "0.35_0.50": 0.15}},
    "P12": {"intercept_share_spread_below": 0.05, "median_corr_spread_below": 0.05, "gates_share_factor_above": 1.5},
    "P13": {"K1_K4_along_slope_3_median_corr_above": 0.50, "K1_K4_along_slope_3_median_drift_within_of_3": 0.6, "K5_slope_3_median_shift_um": [14.0, 21.0], "K2_median_corr_below": 0.30},
    "P14": {"medians_within": 0.12},
    "P15": {"K0_share_at_or_above_one_voxel_at_least": 0.60, "K0_median_stack_evidence_above": 0.03, "K6_share_0p80_below_half_a_voxel_at_least": 0.95, "K6_share_0p80_p99_stack_evidence_below": 0.005},
    "P16": {"marker": 0.01, "ratio_at_least": 4.0, "share_of_the_top_rows_at_share_0p35_at_least": 0.70, "level": 0.99},
    "P17": {"R1_met_in_neither_family": True},
}


def r3(x: Any) -> Any:
    return None if x is None else round(float(x), 3)


def r4(x: Any) -> Any:
    return None if x is None else round(float(x), 4)


def r5(x: Any) -> Any:
    return None if x is None else round(float(x), 5)


def vals(rows: Sequence[dict[str, Any]], stat: str) -> np.ndarray:
    v = [r["_d"].get(stat) for r in rows]
    return np.array([float(x) for x in v if x is not None and not isinstance(x, bool) and np.isfinite(float(x))], dtype=np.float64)


def dist(rows: Sequence[dict[str, Any]], stat: str) -> dict[str, Any]:
    v = vals(rows, stat)
    out: dict[str, Any] = {"rows": len(rows), "available": int(v.size)}
    if v.size:
        out["percentiles_[5,25,50,75,95,99]"] = [r4(np.percentile(v, p)) for p in PCTS]
        out["min"], out["max"] = r4(v.min()), r4(v.max())
    return out


def median(rows: Sequence[dict[str, Any]], stat: str) -> Optional[float]:
    v = vals(rows, stat)
    return None if v.size == 0 else float(np.median(v))


def pct(rows: Sequence[dict[str, Any]], stat: str, p: float) -> Optional[float]:
    v = vals(rows, stat)
    return None if v.size == 0 else float(np.percentile(v, p))


def share_where(rows: Sequence[dict[str, Any]], f: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    n = len(rows)
    k = sum(1 for r in rows if f(r))
    return {"k": k, "n": n, "share": D.frac(k, n)}


def at_share(r: dict[str, Any], sh: float) -> bool:
    return abs(r["share"] - sh) < 1e-9


def gates_ok(r: dict[str, Any]) -> bool:
    """Every gate of the reference before the null passed, and the gate of one voxel is met."""
    return bool(r["_d"]["arm_all_gates_before_the_null_passed"] and r["_d"]["arm_gate_at_least_one_voxel"] is True)


def breakdown(op: dict[str, Any], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    fl = [passed(op, r) for r in rows]

    def by(f: Callable[[dict[str, Any]], bool], key: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        groups: dict[Any, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            if f(r):
                groups[key(r)].append(i)
        return {str(g): count([rows[i] for i in idx], [fl[i] for i in idx]) for g, idx in sorted(groups.items(), key=lambda t: str(t[0]))}

    k1 = lambda r: r["kind"] == K1  # noqa: E731
    return {
        "K1_all": by(k1, lambda r: "all").get("all"),
        "K1_by_share": by(k1, lambda r: f"{r['share']:.2f}"),
        "K1_by_share_and_slope": by(k1, lambda r: f"{r['share']:.2f}|{r['_slope']:g}"),
        "K1_by_slope": by(k1, lambda r: f"{r['_slope']:g}"),
        "K1_by_oblique_direction": by(k1, lambda r: r["_odir"]),
        "K1_by_lattice_position": by(k1, lambda r: r["lattice_position"]),
        "K1_by_noise_model": by(k1, lambda r: r["noise_model"]),
        "K1_by_direction": by(k1, lambda r: r["direction"]),
        "K1_by_lattice_and_direction": by(k1, lambda r: f"{r['lattice_position']}|{r['direction']}"),
        "K1_by_family": by(k1, lambda r: r["family"]),
        "K1_by_pitch": by(k1, lambda r: f"{r['pitch_um']:g}"),
        "K1_by_faint_corner": by(k1, lambda r: r["faint_corner"]),
        "K0": by(lambda r: r["kind"] == K0, lambda r: "all").get("all"),
        "K6_by_share": by(lambda r: r["kind"] == K6, lambda r: f"{r['share']:.2f}"),
        "K2_by_shift": by(lambda r: r["kind"] == K2, lambda r: f"{r['true_shift_um']:g}"),
        "K3": by(lambda r: r["kind"] == K3, lambda r: "all").get("all"),
        "K4_by_share": by(lambda r: r["kind"] == K4 and r["_odir"] in ("along", "across"), lambda r: f"{r['share']:.2f}"),
        "K4_by_share_slope_direction": by(lambda r: r["kind"] == K4, lambda r: f"{r['share']:.2f}|{r['_slope']:g}|{r['_odir']}"),
        "K4_by_direction_at_share_0p50": by(lambda r: r["kind"] == K4 and at_share(r, 0.5), lambda r: r["_odir"]),
        "K5_by_slope_and_direction": by(lambda r: r["kind"] == K5, lambda r: f"{r['_slope']:g}|{r['_odir']}"),
        "K5_all": by(lambda r: r["kind"] == K5, lambda r: "all").get("all"),
        "real_shift_by_family": by(lambda r: r["kind"] in (K2, K3, K5), lambda r: r["family"]),
        "real_shift_by_lattice_and_direction": by(lambda r: r["kind"] in (K2, K3, K5), lambda r: f"{r['lattice_position']}|{r['direction']}"),
        "real_shift_by_noise_model": by(lambda r: r["kind"] in (K2, K3, K5), lambda r: r["noise_model"]),
        "where_every_gate_before_the_null_passed_and_the_gate_of_one_voxel_is_met": {
            "K1_by_share": by(lambda r: r["kind"] == K1 and gates_ok(r), lambda r: f"{r['share']:.2f}"),
            "K1_all": by(lambda r: r["kind"] == K1 and gates_ok(r), lambda r: "all").get("all"),
            "real_shift_by_kind": by(lambda r: r["kind"] in D.REAL_SHIFT_KINDS and gates_ok(r), lambda r: r["kind"]),
        },
    }


def group_key(r: dict[str, Any]) -> str:
    k = r["kind"]
    if k in (K0, K3):
        return k
    if k == K6:
        return f"{k}|share {r['share']:.2f}"
    if k == K2:
        return f"{k}|{r['true_shift_um']:g} um"
    if k == K5:
        return f"{k}|slope {r['_slope']:g}|{r['_odir']}"
    return f"{k}|share {r['share']:.2f}|slope {r['_slope']:g}|{r['_odir']}"


def lag_matrices(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Median over scene-directions of the cross-sheet lag at each of the 25 pairs, along the built shift and along the built drift (um)."""
    out: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[group_key(r)].append(r)
    for g, sub in sorted(groups.items()):
        ent: dict[str, Any] = {"scene_directions": len(sub)}
        for name, eu, ev in (("along_the_built_shift", "expected_shift_u_um", "expected_shift_v_um"), ("along_the_built_drift", "expected_drift_u_um_per_vx", "expected_drift_v_um_per_vx")):
            proj = []
            for r in sub:
                e = np.array([float(r[eu]), float(r[ev])])
                n = float(np.hypot(*e))
                if n <= 0.0:
                    continue
                L = D.lags(r, "x")
                ok = np.isfinite(L).all(axis=1) & ~D.edges(r, "x")
                proj.append(np.where(ok, np.where(np.isfinite(L), L, 0.0) @ (e / n), np.nan))
            if proj:
                P = np.array(proj)
                med = [float(np.median(c[np.isfinite(c)])) if np.isfinite(c).any() else None for c in P.T]
                ent[f"median_lag_{name}_um_[d_A major, d_B minor]"] = [[r3(med[5 * i + j]) for j in range(5)] for i in range(5)]
        ent["median_sep_00_vx"] = r4(float(np.median([float(r["sep_00_vx"]) for r in sub])))
        C = np.array([D.arr(r["x_corr"]) for r in sub])
        medc = [float(np.median(c[np.isfinite(c)])) if np.isfinite(c).any() else None for c in C.T]
        ent["median_corr_at_the_peak_[d_A major, d_B minor]"] = [[r3(medc[5 * i + j]) for j in range(5)] for i in range(5)]
        out[g] = ent
    return out


def ratio_table(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[group_key(r)].append(r)
        groups[r["kind"] + "|all"].append(r)
        if r["kind"] in (K1, K4):
            groups[f"{r['kind']}|share {r['share']:.2f}|all slopes"].append(r)
    for g, sub in sorted(groups.items()):
        r1 = vals(sub, "r1")
        both = [r for r in sub if r["_d"]["ratios_formed"] == 2]
        rmin, rmax = vals(both, "r_min"), vals(both, "r_max")
        ent: dict[str, Any] = {"scene_directions": len(sub), "anchor_stage_reached": sum(1 for r in sub if r["_d"]["arm_anchor_stage"]), "first_ratio_formed": int(r1.size), "both_ratios_formed": len(both),
                               "every_gate_before_the_null_passed": sum(1 for r in sub if r["_d"]["arm_all_gates_before_the_null_passed"])}
        if r1.size:
            ent["first_ratio_percentiles_[5,25,50,75,95]"] = [r3(np.percentile(r1, p)) for p in (5, 25, 50, 75, 95)]
            for label, mask in (("first_ratio_below_-0p25", r1 < -0.25), ("first_ratio_below_-1", r1 < -1.0), ("first_ratio_below_0p25", r1 < 0.25), ("first_ratio_within_0p25", np.abs(r1) < 0.25)):
                ent[label] = {"k": int(mask.sum()), "n": int(r1.size), "share": D.frac(int(mask.sum()), int(r1.size))}
        if len(both):
            for label, mask in (("smaller_ratio_below_-0p25", rmin < -0.25), ("both_below_0p25_(the committed rule)", rmax < 0.25), ("both_within_0p25_(two-sided)", (rmax < 0.25) & (rmin > -0.25))):
                ent[label] = {"k": int(mask.sum()), "n": len(both), "share": D.frac(int(mask.sum()), len(both))}
        out[g] = ent
    return out


def conclusion(table: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The rules R1 to R3 of the freeze, for each family, on the second half with the cuts of the first."""
    out: dict[str, Any] = {}
    for fam, shares in (("all_shares", ("0.35", "0.50", "0.65", "0.80")), ("shares_0p50_to_0p80", ("0.50", "0.65", "0.80"))):
        r1, r2 = [], []
        top = 3 if fam == "all_shares" else 2
        for t in table:
            if not SEL.in_family(t, fam):
                continue
            s, by_share = t["H2"], t["H2_breakdown"]["K1_by_share"]
            k1 = s["K1_" + fam]
            yp, yo, yt = yields_of(s)
            if k1["k_vol"] <= top and all(by_share[sh]["k_vol"] <= 2 for sh in shares if sh in by_share) and yp >= 0.80 and yo >= 0.50 and yt >= 0.50:
                r1.append(t["name"])
            if k1["upper95_vol"] is not None and k1["upper95_vol"] <= 0.01 and yp >= 0.80 and yt >= 0.50:
                r2.append(t["name"])
        out[fam] = {"rule_that_applies": "R1_a_clean_rule" if r1 else ("R2_a_usable_frontier" if r2 else "R3_neither"), "operating_points_meeting_R1": r1, "operating_points_meeting_R2": r2}
    return out


def predictions(rows: Sequence[dict[str, Any]], h2: Sequence[dict[str, Any]], ops: Sequence[dict[str, Any]], concl: dict[str, Any]) -> list[dict[str, Any]]:
    """Each prediction of the freeze, with the numbers it is judged on.  `rows` is both halves; `h2` the second half; `ops` the operating points with the cuts of the first half."""
    N = PREDICTION_NUMBERS
    out: list[dict[str, Any]] = []

    def sel(f: Callable[[dict[str, Any]], bool], src: Optional[Sequence[dict[str, Any]]] = None) -> list[dict[str, Any]]:
        return [r for r in (rows if src is None else src) if f(r)]

    def inside(x: Optional[float], iv: Sequence[float]) -> bool:
        return x is not None and iv[0] <= x <= iv[1]

    def add(pid: str, parts: dict[str, bool], numbers: dict[str, Any]) -> None:
        out.append({"id": pid, "held": bool(all(parts.values())), "parts": {k: bool(v) for k, v in parts.items()}, "numbers": numbers})

    def op(cand: str, level: Any, pop: str = "all_shares") -> Optional[dict[str, Any]]:
        return next((o for o in ops if o["candidate"] == cand and o["level"] == level and o["cut_population"] == pop), None)

    def share_pass(o: Optional[dict[str, Any]], sub: Sequence[dict[str, Any]]) -> Optional[float]:
        return None if (o is None or not sub) else sum(1 for r in sub if passed(o, r)) / len(sub)

    # P1: a real shift alone, read by the 25 pairs
    n = N["P1"]
    parts, nums = {}, {}
    for sh in (15.0, 18.0):
        m = median(sel(lambda r, sh=sh: r["kind"] == K2 and abs(r["true_shift_um"] - sh) < 1e-9), "pl25_d0_um")
        nums[f"median_pl25_d0_um_at_{sh:g}"] = r3(m)
        parts[f"median within {n['median_intercept_within_um']} um of {sh:g}"] = m is not None and abs(m - sh) <= n["median_intercept_within_um"]
    k2 = sel(lambda r: r["kind"] == K2)
    mg = median(k2, "pl25_g_um_per_vx")
    s1 = share_where(k2, lambda r: D.passes(r["_d"]["pl25_d0_vx"], "above", 1.0))
    nums.update({"median_pl25_g": r3(mg), "share_with_pl25_d0_vx_at_least_1": s1})
    parts["median slope below the bound"] = mg is not None and mg < n["median_slope_below_um_per_vx"]
    parts["share at or above one voxel"] = s1["n"] > 0 and s1["k"] >= n["share_at_or_above_one_voxel_at_least"] * s1["n"]
    add("P1", parts, nums)

    # P2: oblique structure alone at a share of 0.80
    n = N["P2"]
    sub = sel(lambda r: r["kind"] == K1 and at_share(r, 0.8) and r["_slope"] in (2.0, 3.0))
    ratio = np.array([r["_d"]["pl25_g_um_per_vx"] / r["_slope"] for r in sub if r["_d"]["pl25_g_um_per_vx"] is not None])
    mr = float(np.median(ratio)) if ratio.size else None
    s2 = share_where(sub, lambda r: D.passes(r["_d"]["pl25_d0_vx"], "above", 0.5))
    add("P2", {"median slope over built slope in the interval": inside(mr, n["median_slope_over_built_slope"]), "share with intercept at or above half a voxel": s2["n"] > 0 and s2["k"] <= n["share_with_intercept_at_or_above_half_a_voxel_at_most"] * s2["n"]},
        {"median_pl25_g_over_built_slope": r3(mr), "share_with_pl25_d0_vx_at_least_0p5": s2})

    # P3: oblique structure alone at a share of 0.50; lag intercepts at one voxel
    n = N["P3"]
    sub = sel(lambda r: r["kind"] == K1 and at_share(r, 0.5))
    a = share_where(sub, lambda r: D.passes(r["_d"]["pl25_d0_vx"], "above", 1.0))
    b = share_where(sub, lambda r: D.passes(r["_d"]["arm_line_d_vx"], "above", 1.0))
    c = share_where(sub, lambda r: D.passes(r["_d"]["d5_d0_vx"], "above", 1.0))
    iv_a, iv_b = n["share_plane25_intercept_at_or_above_one_voxel"], n["share_arm_line_intercept_at_or_above_one_voxel"]
    add("P3", {"25-pair share in the interval": a["n"] > 0 and iv_a[0] * a["n"] <= a["k"] <= iv_a[1] * a["n"], "arm line share in the interval": b["n"] > 0 and iv_b[0] * b["n"] <= b["k"] <= iv_b[1] * b["n"],
               "5-pair share not larger than 25-pair share": c["k"] <= a["k"]},
        {"pl25_d0_vx_at_least_1": a, "arm_line_d_vx_at_least_1": b, "d5_d0_vx_at_least_1": c})

    # P4: the asymmetric pairs
    n = N["P4"]
    parts, nums = {}, {}
    for name, f in (("K2", lambda r: r["kind"] == K2), ("K5", lambda r: r["kind"] == K5), ("K1 share 0.80", lambda r: r["kind"] == K1 and at_share(r, 0.8))):
        m = median(sel(f), "pl25_asym_um_per_vx")
        nums[f"median_pl25_asym_{name}"] = r3(m)
        parts[f"median asymmetry below the bound for {name}"] = m is not None and m < n["median_asymmetry_below_um_per_vx"]
    k4h2 = sel(is_on_oblique50, h2)
    y5, y7 = share_pass(op("C5_plane25_intercept_at_least", n["level"]), k4h2), share_pass(op("C7_diag5_intercept_at_least", n["level"]), k4h2)
    y8, y10 = share_pass(op("C8_stack25_intercept_evidence_at_least", n["level"]), k4h2), share_pass(op("C10_stack5_intercept_evidence_at_least", n["level"]), k4h2)
    nums.update({"H2_yield_on_K4_share_0p50_at_level_0p99": {"C5_25_pairs_plane": r3(y5), "C7_5_diagonal_pairs_line": r3(y7), "C8_25_pairs_stack": r3(y8), "C10_5_diagonal_pairs_stack": r3(y10)}})
    parts["the 5 diagonal pairs lose nothing against the 25-pair plane"] = y5 is not None and y7 is not None and y7 >= y5 - n["C7_yield_at_least_C5_yield_minus"]
    parts["the 25-pair stack and the 5-pair stack close"] = y8 is not None and y10 is not None and abs(y8 - y10) < n["C8_and_C10_yields_within"]
    add("P4", parts, nums)

    # P5: dilution
    n = N["P5"]
    parts, nums = {}, {}
    meds = []
    for sh in SHARES:
        m = median(sel(lambda r, sh=sh: r["kind"] == K1 and at_share(r, sh) and r["_slope"] >= 1.0), "dilution")
        meds.append(m)
        nums[f"median_dilution_K1_share_{sh:.2f}"] = r3(m)
        parts[f"K1 share {sh:.2f} in the interval"] = inside(m, n["K1_median_dilution_by_share"][f"{sh:.2f}"])
    parts["K1 median rises with the share"] = all(x is not None for x in meds) and all(meds[i] < meds[i + 1] for i in range(3))
    for sl in (1.0, 2.0, 3.0):
        m = median(sel(lambda r, sl=sl: r["kind"] == K5 and r["_slope"] == sl), "dilution")
        nums[f"median_dilution_K5_slope_{sl:g}"] = r3(m)
        parts[f"K5 slope {sl:g} in the interval"] = inside(m, n["K5_median_dilution"])
    m = median(sel(lambda r: r["kind"] == K4 and at_share(r, 0.5) and r["_odir"] == "along" and r["_slope"] >= 1.0), "dilution")
    nums["median_dilution_K4_along_share_0.50"] = r3(m)
    parts["K4 along at share 0.50 in the interval"] = inside(m, n["K4_along_share_0p50_median_dilution"])
    add("P5", parts, nums)

    # P6: the drift beyond what the sides show
    n = N["P6"]
    parts, nums = {}, {}
    for sh in SHARES:
        iv = n["K1_median_excess_over_built_by_share"][f"{sh:.2f}"]
        for sl in (2.0, 3.0):
            m = median(sel(lambda r, sh=sh, sl=sl: r["kind"] == K1 and at_share(r, sh) and r["_slope"] == sl), "drift_excess_um_per_vx")
            want = (1.0 - sh) * sl
            nums[f"median_excess_K1_share_{sh:.2f}_slope_{sl:g}_[measured,built]"] = [r3(m), r3(want)]
            parts[f"K1 share {sh:.2f} slope {sl:g} in the interval of built"] = m is not None and iv[0] * want <= m <= iv[1] * want
    sub = sel(lambda r: r["kind"] in (K2, K3, K5))
    m, p90 = median(sub, "drift_excess_um_per_vx"), pct(sub, "drift_excess_um_per_vx", 90)
    nums.update({"median_excess_K2_K3_K5": r3(m), "p90_excess_K2_K3_K5": r3(p90)})
    parts["K2, K3, K5 median below the bound"] = m is not None and m < n["real_shift_median_below"]
    parts["K2, K3, K5 90th percentile below the bound"] = p90 is not None and p90 < n["real_shift_p90_below"]
    add("P6", parts, nums)

    # P7: a real shift on oblique shared structure
    n = N["P7"]
    parts, nums = {}, {}
    ratios, inter = [], []
    for sh in SHARES:
        m = median(sel(lambda r, sh=sh: r["kind"] == K4 and at_share(r, sh) and r["_odir"] == "along"), "pl25_d0_um")
        inter.append(m)
        nums[f"median_pl25_d0_um_K4_along_share_{sh:.2f}_[measured,weighted mean (1-share)*18]"] = [r3(m), r3((1.0 - sh) * 18.0)]
        parts[f"intercept at share {sh:.2f} in the interval"] = inside(m, n["K4_along_median_intercept_um_by_share"][f"{sh:.2f}"])
        sub = sel(lambda r, sh=sh: r["kind"] == K4 and at_share(r, sh) and r["_odir"] == "along" and r["_slope"] in (2.0, 3.0))
        v = np.array([r["_d"]["pl25_g_um_per_vx"] / r["_slope"] for r in sub if r["_d"]["pl25_g_um_per_vx"] is not None])
        ratios.append(float(np.median(v)) if v.size else None)
        nums[f"median_pl25_g_over_slope_K4_along_share_{sh:.2f}_slopes_2_3"] = r3(ratios[-1])
    parts["intercept falls as the share rises"] = all(x is not None for x in inter) and all(inter[i] > inter[i + 1] for i in range(3))
    parts["slope over built slope at share 0.50 in the interval"] = inside(ratios[1], n["slope_over_built_slope_at_share_0p50"])
    parts["slope over built slope rises with the share"] = all(x is not None for x in ratios) and all(ratios[i] < ratios[i + 1] for i in range(3))
    add("P7", parts, nums)

    # P8: the stack
    n = N["P8"]
    parts, nums = {}, {}
    for sh in (0.80, 0.65, 0.50, 0.35):
        iv = n["K1_p99_stack_evidence_by_share"][f"{sh:.2f}"]
        p99 = pct(sel(lambda r, sh=sh: r["kind"] == K1 and at_share(r, sh)), "st_dint", 99)
        nums[f"p99_st_dint_K1_share_{sh:.2f}"] = r5(p99)
        parts[f"K1 share {sh:.2f}: 99th percentile in the interval"] = inside(p99, iv)
    m2 = median(sel(lambda r: r["kind"] == K2), "st_dint")
    nums["median_st_dint_K2"] = r4(m2)
    parts["K2 median above the bound"] = m2 is not None and m2 > n["K2_median_above"]
    worst = None
    for g in sorted({(r["_slope"], r["_odir"]) for r in rows if r["kind"] == K5}):
        m = median(sel(lambda r, g=g: r["kind"] == K5 and (r["_slope"], r["_odir"]) == g), "st_dint")
        nums[f"median_st_dint_K5_slope_{g[0]:g}_{g[1]}"] = r4(m)
        worst = m if (worst is None or (m is not None and m < worst)) else worst
    parts["K5 median above the bound at every slope and direction"] = worst is not None and worst > n["K5_median_above_everywhere"]
    m3 = median(sel(lambda r: r["kind"] == K3), "st_dint")
    m4 = median(sel(is_on_oblique50), "st_dint")
    nums.update({"median_st_dint_K3": r4(m3), "median_st_dint_K4_share_0.50": r4(m4)})
    parts["K3 median in the interval"] = inside(m3, n["K3_median"])
    parts["K4 share 0.50 median in the interval"] = inside(m4, n["K4_share_0p50_median"])
    add("P8", parts, nums)

    # P9: real shifts on shared oblique structure, at 1 % of the K1 volumes of the family
    n = N["P9"]
    parts, nums = {}, {}
    k4_h2 = [r for r in h2 if is_on_oblique50(r)]
    for fam, f in SEL.FAMILIES:
        k1_h2 = [r for r in h2 if r["kind"] == K1 and f(r)]
        cands = []
        for o in ops:
            if not SEL.in_family(o, fam):
                continue
            c = count(k1_h2, [passed(o, r) for r in k1_h2])
            if c["n_vol"] and c["k_vol"] <= n["K1_volume_share_at_most"] * c["n_vol"]:
                cands.append((share_pass(o, k4_h2) or 0.0, op_name(o), c["k_vol"]))
        cands.sort(reverse=True)
        best = cands[0][0] if cands else None
        parts[f"{fam}: the highest yield on K4 at share 0.50 in the interval"] = inside(best, n["best_yield_on_K4_share_0p50"][fam])
        nums[fam] = {"operating_points_with_at_most_1_percent_of_the_family_s_K1_volumes_in_H2": len(cands), "highest_yields_[yield,operating point,K1 volumes passing]": [[r3(a), b, c] for a, b, c in cands[:8]]}
    add("P9", parts, nums)

    # P10: plain and tilted real shifts against oblique structure alone, at the largest value oblique structure alone reached in H1
    n = N["P10"]
    k1b = [r for r in h2 if r["kind"] == K1 and r["share"] >= 0.5 - 1e-9]
    k1a = [r for r in h2 if r["kind"] == K1]
    ob, oa = op("C8_stack25_intercept_evidence_at_least", 1.0, "shares_0p50_to_0p80"), op("C8_stack25_intercept_evidence_at_least", 1.0, "all_shares")
    y2b, y5b = share_pass(ob, [r for r in h2 if r["kind"] == K2]), share_pass(ob, [r for r in h2 if r["kind"] == K5])
    cb = None if ob is None else count(k1b, [passed(ob, r) for r in k1b])
    add("P10", {"K2 yield at least the bound": y2b is not None and y2b >= n["K2_yield_at_least"], "K5 yield at least the bound": y5b is not None and y5b >= n["K5_yield_at_least"],
                "K1 volumes of H2 at shares of 0.50 and more passing": cb is not None and cb["k_vol"] <= n["K1_volumes_at_shares_0p50_and_more_passing_in_H2_at_most"]},
        {"cut_on_shares_0p50_to_0p80": None if ob is None else ob["cuts"], "H2_yield_K2": r3(y2b), "H2_yield_K5": r3(y5b), "H2_K1_shares_0p50_to_0p80": cb,
         "for comparison, the cut on all shares": None if oa is None else {"cut": oa["cuts"], "H2_yield_K2": r3(share_pass(oa, [r for r in h2 if r["kind"] == K2])), "H2_yield_K5": r3(share_pass(oa, [r for r in h2 if r["kind"] == K5])),
                                                                         "H2_K1_all": count(k1a, [passed(oa, r) for r in k1a])}})

    # P11: the arm's ratios
    n = N["P11"]
    parts, nums = {}, {}

    def med_r1(f: Callable[[dict[str, Any]], bool]) -> tuple[Optional[float], int]:
        v = vals(sel(f), "r1")
        return (None if v.size == 0 else float(np.median(v))), int(v.size)

    m, k = med_r1(lambda r: r["kind"] == K1 and r["share"] >= 0.5 - 1e-9)
    nums["a_median_r1_K1_shares_0.50_to_0.80_[median,n]"] = [r3(m), k]
    parts["a: K1 median in the interval"] = inside(m, n["a_K1_median"])
    v = vals(sel(lambda r: r["kind"] == K2), "r1")
    ma = None if v.size == 0 else float(np.median(np.abs(v)))
    neg = None if v.size == 0 else float(np.mean(v < -0.25))
    nums["b_K2_[median |r1|, share below -0.25, n]"] = [r3(ma), r3(neg), int(v.size)]
    parts["b: K2 median |r1| and the share below -0.25"] = ma is not None and ma < n["b_K2_median_abs_below"] and neg < n["b_K2_share_below_minus_0p25_under"]
    m, k = med_r1(lambda r: r["kind"] == K5 and r["_odir"] == "along" and r["_slope"] == 1.0)
    nums["c_median_r1_K5_along_slope_1_[median,n]"] = [r3(m), k]
    parts["c: K5 along slope 1 in the interval"] = inside(m, n["c_K5_along_slope_1"])
    m, k = med_r1(lambda r: r["kind"] == K5 and r["_odir"] == "across" and r["_slope"] == 1.0)
    nums["c_median_r1_K5_across_slope_1_[median,n]"] = [r3(m), k]
    parts["c: K5 across slope 1 in the interval"] = inside(m, n["c_K5_across_slope_1"])
    for sl in (0.5, 1.0):
        m, k = med_r1(lambda r, sl=sl: r["kind"] == K5 and r["_odir"] == "along_opposing" and r["_slope"] == sl)
        nums[f"d_median_r1_K5_opposing_slope_{sl:g}_[median,n]"] = [r3(m), k]
        parts[f"d: K5 opposing slope {sl:g} in the interval"] = inside(m, n["d_K5_opposing"][f"{sl:g}"])
    m, k = med_r1(lambda r: r["kind"] == K4 and r["_odir"] == "along" and at_share(r, 0.5))
    nums["e_median_r1_K4_along_share_0.50_[median,n]"] = [r3(m), k]
    parts["e: K4 along at share 0.50 in the interval"] = inside(m, n["e_K4_along_share_0p50"])
    v = vals(sel(lambda r: r["kind"] == K4 and r["_odir"] == "along_opposing"), "r1")
    near = int((np.abs(v) < 0.25).sum())
    nums["e_K4_opposing_first_ratio_within_0.25_of_zero"] = {"k": near, "n": int(v.size), "share": D.frac(near, int(v.size))}
    parts["e: K4 opposing, share of first ratios within 0.25 of zero"] = v.size > 0 and near < n["e_K4_opposing_share_within_0p25_of_zero_under"] * v.size
    for shs, key in (((0.65, 0.80), "0.65_0.80"), ((0.35, 0.50), "0.35_0.50")):
        both = sel(lambda r, shs=shs: r["kind"] == K1 and any(at_share(r, s) for s in shs) and r["_d"]["ratios_formed"] == 2)
        kk = sum(1 for r in both if r["_d"]["r_min"] < -0.25)
        nums[f"f_K1_shares_{key}_smaller_ratio_below_-0.25"] = {"k": kk, "n": len(both), "share": D.frac(kk, len(both))}
        parts[f"f: K1 shares {key}"] = len(both) > 0 and kk < n["f_K1_smaller_ratio_below_minus_0p25_under"][key] * len(both)
    add("P11", parts, nums)

    # P12: lattice position and direction
    n = N["P12"]
    k2 = sel(lambda r: r["kind"] == K2)
    combos = sorted({(r["lattice_position"], r["direction"]) for r in k2})
    sh1, xc, gates = [], [], []
    for cmb in combos:
        sub = [r for r in k2 if (r["lattice_position"], r["direction"]) == cmb]
        sh1.append(sum(1 for r in sub if D.passes(r["_d"]["pl25_d0_vx"], "above", 1.0)) / len(sub))
        xc.append(median(sub, "x_corr00"))
        gates.append(sum(1 for r in sub if r["_d"]["arm_all_gates_before_the_null_passed"]) / len(sub))
    ok_xc = bool(xc) and all(x is not None for x in xc)
    add("P12", {"intercept share spread": bool(sh1) and max(sh1) - min(sh1) < n["intercept_share_spread_below"], "median x_corr00 spread": ok_xc and max(xc) - min(xc) < n["median_corr_spread_below"],
                "gates share differs by more than the factor": bool(gates) and ((min(gates) > 0 and max(gates) / min(gates) > n["gates_share_factor_above"]) or (min(gates) == 0 and max(gates) > 0))},
        {"combinations": [list(c) for c in combos], "share_pl25_d0_vx_at_least_1": [r3(v) for v in sh1], "median_x_corr00": [r3(v) for v in xc], "share_every_gate_before_the_null_passed": [r3(v) for v in gates]})

    # P13: fields differenced inside a side
    n = N["P13"]
    sub = sel(lambda r: r["kind"] in (K1, K4) and r["_slope"] == 3.0 and r["share"] >= 0.5 - 1e-9 and r["_odir"] == "along")
    mc, mh = median(sub, "dx_corr_44"), median(sub, "dx_h_um_per_vx")
    me = median(sel(lambda r: r["kind"] == K5 and r["_slope"] == 3.0 and r["_odir"] in ("along", "across")), "dx_e_um")
    m2 = median(sel(lambda r: r["kind"] == K2), "dx_corr_44")
    add("P13", {"K1, K4 along slope 3: median dx_corr_44 above the bound": mc is not None and mc > n["K1_K4_along_slope_3_median_corr_above"],
                "K1, K4 along slope 3: median dx_h near 3": mh is not None and abs(mh - 3.0) <= n["K1_K4_along_slope_3_median_drift_within_of_3"],
                "K5 slope 3 along and across: median dx_e in the interval": inside(me, n["K5_slope_3_median_shift_um"]), "K2: median dx_corr_44 below the bound": m2 is not None and m2 < n["K2_median_corr_below"]},
        {"median_dx_corr_44_K1_K4_along_slope_3": r3(mc), "median_dx_h_K1_K4_along_slope_3": r3(mh), "median_dx_e_K5_slope_3": r3(me), "median_dx_corr_44_K2": r3(m2)})

    # P14: coherence inside a side
    a, b = median(sel(lambda r: r["kind"] == K1), "w_coherence_375"), median(sel(lambda r: r["kind"] == K2), "w_coherence_375")
    add("P14", {"medians close": a is not None and b is not None and abs(a - b) < N["P14"]["medians_within"]}, {"median_w_coherence_375_K1": r3(a), "median_w_coherence_375_K2": r3(b)})

    # P15: unrelated sheets and static shared structure
    n = N["P15"]
    k0 = [r for r in sel(lambda r: r["kind"] == K0) if r["_d"]["pl25_d0_vx"] is not None]
    a = share_where(k0, lambda r: r["_d"]["pl25_d0_vx"] >= 1.0)
    m0 = median(sel(lambda r: r["kind"] == K0), "st_dint")
    k6 = sel(lambda r: r["kind"] == K6 and at_share(r, 0.8))
    b = share_where(k6, lambda r: r["_d"]["pl25_d0_vx"] is not None and r["_d"]["pl25_d0_vx"] < 0.5)
    p99 = pct(k6, "st_dint", 99)
    add("P15", {"K0: share at or above one voxel where the plane forms": a["n"] > 0 and a["k"] >= n["K0_share_at_or_above_one_voxel_at_least"] * a["n"], "K0: median st_dint above the bound": m0 is not None and m0 > n["K0_median_stack_evidence_above"],
                "K6 at share 0.80: share below half a voxel": b["n"] > 0 and b["k"] >= n["K6_share_0p80_below_half_a_voxel_at_least"] * b["n"], "K6 at share 0.80: 99th percentile of st_dint below the bound": p99 is not None and p99 < n["K6_share_0p80_p99_stack_evidence_below"]},
        {"K0_pl25_d0_vx_at_least_1_where_formed": a, "median_st_dint_K0": r4(m0), "K6_share_0p80_pl25_d0_vx_below_0p5": b, "p99_st_dint_K6_share_0p80": r5(p99)})

    # P16: at a share of 0.35 oblique structure alone falls back towards unrelated sheets
    n = N["P16"]
    t35 = share_where(sel(lambda r: r["kind"] == K1 and at_share(r, 0.35)), lambda r: D.passes(r["_d"]["st_dint"], "above", n["marker"]))
    t50 = share_where(sel(lambda r: r["kind"] == K1 and at_share(r, 0.50)), lambda r: D.passes(r["_d"]["st_dint"], "above", n["marker"]))
    o = op("C8_stack25_intercept_evidence_at_least", n["level"])
    top = [] if o is None else [r for r in sel(lambda r: r["kind"] == K1, h2) if passed(o, r)]
    n35 = sum(1 for r in top if at_share(r, 0.35))
    add("P16", {"the share of K1 rows at 0.35 with st_dint at or above the marker is at least the ratio times that at 0.50": t35["k"] > 0 and t35["k"] * t50["n"] >= n["ratio_at_least"] * t50["k"] * t35["n"],
                "of the K1 rows of H2 passing C8 at level 0.99, the share at 0.35": len(top) > 0 and n35 >= n["share_of_the_top_rows_at_share_0p35_at_least"] * len(top)},
        {"st_dint_at_or_above_the_marker_at_share_0p35": t35, "st_dint_at_or_above_the_marker_at_share_0p50": t50, "K1_rows_of_H2_passing_C8_at_0p99": len(top), "of_them_at_share_0p35": n35})

    # P17: the conclusion
    add("P17", {"R1 is met in neither family": all(v["rule_that_applies"] != "R1_a_clean_rule" for v in concl.values())}, {fam: v["rule_that_applies"] for fam, v in concl.items()})
    return out


def analyse_from(h1: Sequence[dict[str, Any]], h2: Sequence[dict[str, Any]], selected_ops: Sequence[dict[str, Any]], primaries: dict[str, Any]) -> dict[str, Any]:
    """Everything the freeze says is reported, from the rows of the two halves and the operating points of the selection."""
    rows = list(h1) + list(h2)
    ops = [{"candidate": t["candidate"], "level": t["level"], "cut_population": t["cut_population"], "cuts": t["cuts"]} for t in selected_ops]
    table = []
    for o, t in zip(ops, selected_ops):
        s1, s2 = summary_of(o, h1), summary_of(o, h2)
        assert s1 == t["H1"], "the first half does not reproduce the selection"
        table.append({**o, "name": op_name(o), "H1": s1, "H2": s2, "H2_breakdown": breakdown(o, h2), "H1_breakdown_K1_by_share": breakdown(o, h1)["K1_by_share"]})
    prim = {}
    for fam, ent in primaries.items():
        t = next((x for x in table if x["name"] == ent["primary"] and SEL.in_family(x, fam)), None)
        prim[fam] = None if t is None else {"name": t["name"], "cuts": t["cuts"], "rule_used": ent["rule_used"], "H1": t["H1"], "H2": t["H2"], "H2_breakdown": t["H2_breakdown"]}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[group_key(r)].append(r)
        groups[r["kind"] + "|all"].append(r)
        if r["kind"] in (K1, K4):
            groups[f"{r['kind']}|share {r['share']:.2f}|all slopes and directions"].append(r)
    distributions = {g: {st: dist(sub, st) for st in MAIN_STATS} for g, sub in sorted(groups.items())}
    k1_rows = [r for r in rows if r["kind"] == K1]
    by_combo = {}
    for cmb in sorted({(r["lattice_position"], r["direction"], r["noise_model"]) for r in rows}):
        sub = [r for r in rows if (r["lattice_position"], r["direction"], r["noise_model"]) == cmb]
        by_combo["|".join(cmb)] = {kind: {"scene_directions": len(ss), "anchor_stage": sum(1 for r in ss if r["_d"]["arm_anchor_stage"]), "every_gate_before_the_null_passed": sum(1 for r in ss if r["_d"]["arm_all_gates_before_the_null_passed"]),
                                          "median_x_corr00": r3(median(ss, "x_corr00")), "median_pl25_d0_vx": r3(median(ss, "pl25_d0_vx")), "median_st_dint": r4(median(ss, "st_dint"))}
                                   for kind in (K1, K2, K4, K5) for ss in [[r for r in sub if r["kind"] == kind]]}
    concl = conclusion(table)
    preds = predictions(rows, h2, ops, concl)
    return {"rows": {"H1": len(h1), "H2": len(h2), "volumes": len({(r["half"],) + r["_vol"] for r in rows}), "by_kind": {k: sum(1 for r in rows if r["kind"] == k) for k in (K0, K1, K2, K3, K4, K5, K6)}},
            "primary_operating_points": prim,
            "conclusion_by_the_rules_of_the_freeze": concl,
            "predictions": preds, "predictions_[id,held]": [[p["id"], p["held"]] for p in preds],
            "operating_points": table,
            "distributions_[kind|share|slope|direction][statistic]": distributions,
            "lag_matrices_5x5": lag_matrices(rows),
            "ratios": ratio_table(rows),
            "by_lattice_position_direction_and_noise_model": by_combo,
            "K1_rows_where_every_gate_before_the_null_passed": {"all": sum(1 for r in k1_rows if r["_d"]["arm_all_gates_before_the_null_passed"]), "and_gate_of_one_voxel_met": sum(1 for r in k1_rows if gates_ok(r)),
                                                               "by_share_[gates passed, and one voxel]": {f"{sh:.2f}": [sum(1 for r in k1_rows if at_share(r, sh) and r["_d"]["arm_all_gates_before_the_null_passed"]),
                                                                                                                      sum(1 for r in k1_rows if at_share(r, sh) and gates_ok(r))] for sh in SHARES}}}


def main() -> None:
    sel = json.loads(SEL.SELECTED.read_text(encoding="utf-8"))
    if sel["derive_sha256"] != SEL.sha(HERE / "n17_partd_derive.py") or sel["freeze_sha256"] != SEL.sha(SEL.FREEZE) or sel["select_script_sha256"] != SEL.sha(HERE / "n17_partd_select.py"):
        raise SystemExit("the derive module, the selection script or the freeze differs from what the selection names")
    fz = json.loads(SEL.FREEZE.read_text(encoding="utf-8"))
    if fz["prediction_numbers"] != json.loads(json.dumps(PREDICTION_NUMBERS)):
        raise SystemExit("the numbers of the predictions in this script differ from those of the freeze")
    led1 = json.loads((HERE / f"{STEM}_run_ledger_H1.json").read_text(encoding="utf-8"))
    led2 = json.loads((HERE / f"{STEM}_run_ledger_H2.json").read_text(encoding="utf-8"))
    assert led1["clean"] and led2["clean"], "a run ledger is not clean"
    assert led2["selected_sha256_when_gathered"] == SEL.sha(SEL.SELECTED), "the second half was not gathered under this selection"
    h1, h2 = SEL.load("H1"), SEL.load("H2")
    assert len(h1) == 16512 and len(h2) == 16512
    body = analyse_from(h1, h2, sel["operating_points"], sel["primaries"])
    out = {"what": "Note 017, step 3: the reading of Round 10.12 Part D. Worlds of 1069600|10696123, statistics only; the second half of the parents is read with the cut-points of the first. 0.00 CU.",
           "freeze_sha256": SEL.sha(SEL.FREEZE), "selected_sha256": SEL.sha(SEL.SELECTED), "derive_sha256": SEL.sha(HERE / "n17_partd_derive.py"), "select_script_sha256": SEL.sha(HERE / "n17_partd_select.py"),
           "analyse_script_sha256": SEL.sha(Path(__file__)), "run_ledgers": {"H1": led1, "H2": led2}, **body, "written_utc": SEL.utc()}
    SEL.write_json(ANALYSIS, out)
    print("predictions:", out["predictions_[id,held]"])
    print("conclusion:", json.dumps(out["conclusion_by_the_rules_of_the_freeze"])[:1500])
    for fam, p in out["primary_operating_points"].items():
        if p is None:
            print(fam, ": no primary operating point")
            continue
        print(fam, "primary", p["name"], "cuts", p["cuts"])
        for h in ("H1", "H2"):
            s = p[h]
            k = s["K1_" + fam]
            print(f"  {h}: K1 {k['k_vol']}/{k['n_vol']} volumes (upper {k['upper95_vol']}), at share 0.35 {s['K1_share_0p35']['k_vol']}/{s['K1_share_0p35']['n_vol']}, plain {s['plain_K2_K3']['share_sd']}, "
                  f"on oblique {s['on_oblique_K4_share_0p50']['share_sd']}, mild tilt {s['mild_tilt_K5_slopes_0p5_1']['share_sd']}")


if __name__ == "__main__":
    main()
