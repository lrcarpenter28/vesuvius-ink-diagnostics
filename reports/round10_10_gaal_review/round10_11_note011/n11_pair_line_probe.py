"""Run P - exploratory probe: the station-pair lag line `lag(sep) = d + g * sep` on curved, unequally sampled charts
(Note 010, Decision 15 and section 4 Task 2).  NOT A GUARD, NO BAR, DECOUPLED FROM `x13c`.

`0.00 CU`, audit root `1069600`, fresh namespace `10696120`.  Predictions with numbers are frozen in
`n11_pair_line_probe_design_freeze.json` before any world of the namespace is drawn.  The line is a column beside
the verdict of layer `x13c`; it changes no verdict and no rule is built from it here.

WORLDS: 12 worlds x `F3`/`F4` = 24 units; scenes from `gaal14_scenes` (24 planes, voxel noise 0.40, charts at exact
pitch), the three geometries of Run F (`separated_dz2p50` at 1.08, `pinch_fold14` at 1.00, `tilted_partial_overlap`
at 1.08), white and correlated noise, both directions.

MATERIALS (real shift `t` = 18 um along the unit's direction where there is one)
    known_shift_18um                 the reference: displaced sheets, nothing drifts.                  d = t, g = 0
    oblique_common80_var_s{1,2,3}    a texture shared by both sheets (0.80 of the variance) that drifts
                                     s um per voxel of depth, over unrelated sheets.                   d = 0, g = s
    tilted_shift18_along_s{2,3}      displaced sheets seen along a tilted normal: EVERY texture drifts
    tilted_shift18_across_s{2,3}     s um per voxel, along the shift or across it.                     d = t, g = s
    shift18_beside_static50_var      displaced sheets (half of the variance) beside a static shared
    shift18_beside_static35_var      texture (0.50 or 0.35 of the variance); nothing drifts.           g = 0, d: two values

THE READING (`gaal14_pairline`): four station pairs, 1.0 to 3.25 voxels out from each tracked surface, each station
image sampled on its own chart; lag of best match in chart coordinates; a least-squares line through the lag
vectors.  Read twice: stations moved along the surface normals (`pl_*`, the reading a real scan allows) and along the
depth axis of the synthetic volume (`plz_*`, a reference).  One reading per scene and direction, copied to its rows.

THE EVALUATOR, BESIDE IT: every layer of `gaal14_arm` under `NX` on one or two proposals per scene and direction:
the real shift and a proposal 34 um short of it (shift materials), or what the frozen stencil would extrapolate
(oblique material: 7.55 voxels x slope).

TRUTH CLASSES.  Oblique material: no correspondence.  Elsewhere the class is that of the proposal against the real
shift of the sheets (CORRECT below 25 um, WRONG above).  Between the two tracked surfaces a tilted match is displaced
by `t` plus (separation x slope), at most 7.8 um more: the real-shift proposal stays CORRECT and the short one WRONG
under either reading, with at least 9 um to spare.

    python -B -W error::RuntimeWarning n11_pair_line_probe.py --selftest
    python -B -W error::RuntimeWarning n11_pair_line_probe.py --write-freeze
    python -B -W error::RuntimeWarning n11_pair_line_probe.py --workers 7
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
import gaal14_pairline as PL  # noqa: E402
import gaal14_scenes as S  # noqa: E402

C, G = A.C, A.G
LL = S.LL
NS_PAIRLINE = 10696120
SELFTEST_UNITS = ((1100, "F4_bandpass_warped"), (1103, "F3_voronoi_cellular"))
N_WORLDS = 12
FAMILIES = LL.FAMILIES
GEOMS = (("separated_dz2p50", 1.08), ("pinch_fold14", 1.00), ("tilted_partial_overlap", 1.08))
NOISES = LL.NOISE_MODELS
T_UM = float(LL.TRUE_SHIFT_UM)
OBLIQUE_SLOPES = (1.0, 2.0, 3.0)
OBLIQUE_SHARE = (0.8, 0.2)
TILT_SLOPES = (2.0, 3.0)
TILT_DIRECTIONS = ("along", "across")
STATIC_SHARES = ((0.5, 0.5), (0.35, 0.65))  # (static shared texture, displaced sheets): shares of the variance
WRONG_RESIDUAL_UM = 34.0
SPAN_APPARENT_VX = 7.55
MODE = "NX"
TOL_UM = 25.0
D_ERR_UM, D_ERR_TILT_UM, SHARE_LIMIT = 3.0, 5.0, 0.4  # counting rules of the predictions (the first and the third are Note 009's)
FREEZE = HERE / "n11_pair_line_probe_design_freeze.json"
NOTES = HERE / "n11_pair_line_probe_design_notes.json"
STEM = "n11_pair_line_probe"
MODULES = {"gaal14_pairline.py": HERE, "gaal14_lag_uv.py": HERE, "gaal14_arm.py": HERE, "gaal14_scenes.py": HERE, Path(__file__).name: HERE, "gaal13_lag.py": N9, "gaal12_arm.py": N9, "gaal12_pool.py": N9}
ERR_COLS = ("pl_d_error_um", "pl_g_error_um_per_vx", "plz_d_error_um", "plz_g_error_um_per_vx")
P_COLS = (
    "battery", "world", "family", "lattice_phase", "geometry", "fold_z_amp_um", "sample_pitch_b_factor", "noise_model", "material", "material_class", "true_shift_um", "tilt_direction",
    "slope_um_per_vx", "static_variance_share", "direction", "proposal_label", "proposal_along_um", "designed_residual_um", "truth_class",
    "target_px_with_separation_below_1vx_frac", "n_target_px", "chart_n_src", "chart_n_dst", "entropy_tuple", "surrogate_seed", "volume_sha256_16",
    "shift_true_u_um", "shift_true_v_um", "d_true_u_um", "d_true_v_um", "g_true_u_um_per_vx", "g_true_v_um_per_vx", *PL.PL_COLS, *ERR_COLS,
)
COLS = P_COLS + G14.ARM_COLS
KEY = ("world", "family", "geometry", "noise_model", "material", "direction", "proposal_label")
SCENE = ("world", "family", "geometry", "noise_model", "material", "direction")
NC = "NO_CORRESPONDENCE"
CLASSES = ("TRUE_SHIFT", "OBLIQUE_COMMON", "TILTED_TRUE_SHIFT", "SHIFT_BESIDE_STATIC")


def phase_of(world: int) -> str:
    return S.PHASES[(int(world) // 2) % 2]


def materials(f: dict[str, Any], phase: str, fold: float, noise: str, selftest: bool, *, noiseless: bool = False) -> list[dict[str, Any]]:
    """Every material of one (fold, noise): the volume in the A_to_B orientation, what the builder put in (`d`, `g` in chart coordinates, A_to_B), and the proposals."""
    ff = {**f, "noise": {noise: np.zeros_like(f["noise"][noise])}} if noiseless else f
    a, u, c, b = f["a"], f["u"], f["c"], f["b_shift"]
    dv_rc, dv_uv = S.unit_direction_rc(f), np.asarray(f["dv_uv"], dtype=np.float64)
    perp_rc = S.perpendicular_rc(dv_rc)
    perp_uv = np.array([perp_rc[1], perp_rc[0]], dtype=np.float64)
    zero = np.zeros(2)
    shift_props = [("residual_0um", T_UM, 0.0, "CORRECT"), (f"residual_{int(WRONG_RESIDUAL_UM)}um", T_UM - WRONG_RESIDUAL_UM, WRONG_RESIDUAL_UM, "WRONG")]
    out: list[dict[str, Any]] = [{"material": "known_shift_18um", "material_class": "TRUE_SHIFT", "vol": S.build_volume(ff, phase, fold, noise, lower=a, upper=b), "true_shift_um": T_UM, "tilt_direction": "none",
                                  "slope_um_per_vx": 0.0, "static_variance_share": None, "d_true": T_UM * dv_uv, "g_true": zero, "proposals": shift_props}]
    for s in ((2.0,) if selftest else OBLIQUE_SLOPES):
        out.append({"material": f"oblique_common80_var_s{s:g}", "material_class": "OBLIQUE_COMMON",
                    "vol": S.build_volume(ff, phase, fold, noise, lower=a, upper=u, common=c, mix_c=math.sqrt(OBLIQUE_SHARE[0]), mix_s=math.sqrt(OBLIQUE_SHARE[1]), c_slope=s),
                    "true_shift_um": None, "tilt_direction": "none", "slope_um_per_vx": float(s), "static_variance_share": None, "d_true": zero, "g_true": s * dv_uv,
                    "proposals": [("off_span_apparent", SPAN_APPARENT_VX * s, None, NC)]})
    for name, t_rc, t_uv in (("along", dv_rc, dv_uv), ("across", perp_rc, perp_uv)):
        for s in ((2.0,) if selftest else TILT_SLOPES):
            out.append({"material": f"tilted_shift18_{name}_s{s:g}", "material_class": "TILTED_TRUE_SHIFT", "vol": S.build_volume(ff, phase, fold, noise, lower=a, upper=b, tilt_slope=s, tilt_rc=t_rc),
                        "true_shift_um": T_UM, "tilt_direction": name, "slope_um_per_vx": float(s), "static_variance_share": None, "d_true": T_UM * dv_uv, "g_true": s * t_uv, "proposals": shift_props})
    for share, rest in (STATIC_SHARES[:1] if selftest else STATIC_SHARES):
        out.append({"material": f"shift18_beside_static{int(round(100 * share))}_var", "material_class": "SHIFT_BESIDE_STATIC",
                    "vol": S.build_volume(ff, phase, fold, noise, lower=a, upper=b, common=c, mix_c=math.sqrt(share), mix_s=math.sqrt(rest)),
                    "true_shift_um": T_UM, "tilt_direction": "none", "slope_um_per_vx": 0.0, "static_variance_share": float(share), "d_true": None, "g_true": zero, "proposals": shift_props})
    return out


def eval_unit(cv: Any, f: dict[str, Any], selftest: bool, n_null: int, battery: str) -> list[dict[str, Any]]:
    from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels

    pitch, sd, dv_uv, phase = f["pitch"], f["surrogate_seed"], f["dv_uv"], phase_of(f["world"])
    spec12 = A.load_span_spec()
    rows: list[dict[str, Any]] = []
    for noise in (NOISES[:1] if selftest else NOISES):
        for fold in sorted({S.GEOMETRIES[g][1] for g, _ in GEOMS}):
            mats = materials(f, phase, fold, noise, selftest)
            for geometry, factor in GEOMS:
                if S.GEOMETRIES[geometry][1] != fold:
                    continue
                for mat in mats:
                    sha = S.volume_digest(mat["vol"])
                    for d_lbl in ("A_to_B", "B_to_A"):
                        pair = S.build_pair(cv, mat["vol"], pitch, geometry, d_lbl, factor_b=factor)
                        sign = -1.0 if pair["rev"] else 1.0
                        d_true = None if mat["d_true"] is None else sign * mat["d_true"]
                        g_true = sign * mat["g_true"]
                        line = PL.both_lines(cv, pair)
                        line.update(PL.error_against(line, "pl", d_true, g_true))
                        line.update(PL.error_against(line, "plz", d_true, g_true))
                        for p_lbl, along, res, tt in mat["proposals"]:
                            p_uv = sign * float(along) * dv_uv
                            prop = cv.ProposalFit(d_lbl, np.eye(2), np.asarray(p_uv, dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                            _, ma, mb = trace_buffered_target_evaluation_voxels(pair["sa"], pair["sb"], pair["tgt"], prop)
                            arm = A.run_arm(pair["vs"], pair["sa0"], pair["sb0"], pair["tgt"], prop, mode=MODE, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb,
                                            n_null=n_null, stencil_policy="x11g_decided", span_spec=spec12)
                            rows.append({
                                "battery": battery, "world": f["world"], "family": f["family"], "lattice_phase": phase, "geometry": geometry, "fold_z_amp_um": S.GEOMETRIES[geometry][1],
                                "sample_pitch_b_factor": factor, "noise_model": noise, "material": mat["material"], "material_class": mat["material_class"], "true_shift_um": mat["true_shift_um"],
                                "tilt_direction": mat["tilt_direction"], "slope_um_per_vx": mat["slope_um_per_vx"], "static_variance_share": mat["static_variance_share"], "direction": d_lbl,
                                "proposal_label": p_lbl, "proposal_along_um": round(float(along), 4), "designed_residual_um": res, "truth_class": tt,
                                "target_px_with_separation_below_1vx_frac": pair["target_px_with_separation_below_1vx_frac"], "n_target_px": pair["n_target_px"],
                                "chart_n_src": pair["chart_n_src"], "chart_n_dst": pair["chart_n_dst"], "entropy_tuple": "-".join(str(x) for x in f["entropy_tuple"]), "surrogate_seed": sd,
                                "volume_sha256_16": sha,
                                "shift_true_u_um": None if mat["true_shift_um"] is None else round(float(sign * T_UM * dv_uv[0]), 4),
                                "shift_true_v_um": None if mat["true_shift_um"] is None else round(float(sign * T_UM * dv_uv[1]), 4),
                                "d_true_u_um": None if d_true is None else round(float(d_true[0]), 4), "d_true_v_um": None if d_true is None else round(float(d_true[1]), 4),
                                "g_true_u_um_per_vx": round(float(g_true[0]), 4), "g_true_v_um_per_vx": round(float(g_true[1]), 4), **line, **arm,
                            })
    return rows


def _unit(args: tuple) -> dict[str, Any]:
    ns, world, family, selftest, backend = args
    G.assert_governed_runtime()
    A.refuse_reserved(ns, world)
    import vesuvius_lab.round10_10_registration as R10

    cv, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True)), "the real verifier is required"
    assert LU.load_spec() is not None and V2.load_spec() is not None and A.load_span_spec() is not None, "every guard must be frozen"
    layers = G14.install(psd="committed_v1011")
    f = LL.unit_fields(cv, ns, world, family)  # drawn with the committed code, outside the accelerated block
    t1 = time.perf_counter()
    with G14.accelerated(backend) as resolved:
        rows = eval_unit(cv, f, selftest, R10.FROZEN_N_NULL_10_10, "P_pair_line_probe")
    return {"rows": rows, "resolved_backend": resolved, "layers": layers, "seconds_rows": round(time.perf_counter() - t1, 2)}


# ----------------------------------------------------------------------------------------------------------------
# read-out (no bar)
# ----------------------------------------------------------------------------------------------------------------


def _uk(r: dict[str, Any]) -> tuple:
    return (r["world"], r["family"])


def _frac(k: int, n: int) -> Any:
    return None if not n else round(k / n, 4)


def _q(vals: list[Any]) -> Any:
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    return None if not v else {"n": len(v), "min": round(min(v), 3), "q05": round(float(np.quantile(v, 0.05)), 3), "median": round(float(np.median(v)), 3), "q95": round(float(np.quantile(v, 0.95)), 3), "max": round(max(v), 3)}


def _false_new(v: str, tt: str) -> bool:
    return bool((v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt == "CORRECT"))


def scenes_of(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per scene and direction (the line does not depend on the proposal)."""
    seen: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        seen.setdefault(tuple(r[k] for k in SCENE), r)
    return list(seen.values())


def line_block(sc: list[dict[str, Any]], pre: str) -> dict[str, Any]:
    df = [r for r in sc if r[f"{pre}_d_norm_um"] is not None]
    return {
        "scene_directions": len(sc), "units": len({_uk(r) for r in sc}), "line_defined": len(df), "why_undefined": dict(Counter(str(r[f"{pre}_why_undefined"]) for r in sc if r[f"{pre}_d_norm_um"] is None)),
        "pairs_used": dict(Counter(int(r[f"{pre}_n_pairs_used"]) for r in sc)),
        "d_norm_um": _q([r[f"{pre}_d_norm_um"] for r in df]), "d_norm_vx": _q([r[f"{pre}_d_norm_vx"] for r in df]), "d_error_um": _q([r[f"{pre}_d_error_um"] for r in df]),
        "g_norm_um_per_vx": _q([r[f"{pre}_g_norm_um_per_vx"] for r in df]), "g_error_um_per_vx": _q([r[f"{pre}_g_error_um_per_vx"] for r in df]),
        "trend_share": _q([r[f"{pre}_trend_share"] for r in df]), "largest_residual_um": _q([r[f"{pre}_largest_residual_um"] for r in df]),
        "d_below_one_voxel": sum(1 for r in df if float(r[f"{pre}_d_norm_vx"]) < 1.0), "d_one_voxel_or_more": sum(1 for r in df if float(r[f"{pre}_d_norm_vx"]) >= 1.0),
        "d_within_3um_of_what_the_builder_put_in": sum(1 for r in df if r[f"{pre}_d_error_um"] is not None and float(r[f"{pre}_d_error_um"]) <= D_ERR_UM),
        "d_within_5um_of_what_the_builder_put_in": sum(1 for r in df if r[f"{pre}_d_error_um"] is not None and float(r[f"{pre}_d_error_um"]) <= D_ERR_TILT_UM),
        "trend_share_above_0p4": sum(1 for r in df if r[f"{pre}_trend_share"] is not None and float(r[f"{pre}_trend_share"]) > SHARE_LIMIT),
    }


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    units = sorted({_uk(r) for r in rows})
    assert len(units) == n_units, (len(units), n_units)
    sc = scenes_of(rows)
    out: dict[str, Any] = {"n_rows": len(rows), "n_independent_units": n_units, "scene_directions": len(sc)}
    mats = sorted({r["material"] for r in sc})
    lines: dict[str, Any] = {}
    for pre, name in (("pl", "stations_along_the_normals"), ("plz", "stations_along_the_depth_axis")):
        lines[name] = {
            "by_material_class": {c: line_block([r for r in sc if r["material_class"] == c], pre) for c in CLASSES},
            "by_material": {m: line_block([r for r in sc if r["material"] == m], pre) for m in mats},
            "by_material_and_geometry": {f"{m}|{g}": line_block([r for r in sc if r["material"] == m and r["geometry"] == g], pre) for m in mats for g, _ in GEOMS},
            "by_material_class_and_noise": {f"{c}|{nz}": line_block([r for r in sc if r["material_class"] == c and r["noise_model"] == nz], pre) for c in CLASSES for nz in NOISES},
            "by_material_class_and_direction": {f"{c}|{d}": line_block([r for r in sc if r["material_class"] == c and r["direction"] == d], pre) for c in CLASSES for d in ("A_to_B", "B_to_A")},
            "by_material_class_and_pitch": {f"{c}|{p}": line_block([r for r in sc if r["material_class"] == c and r["pitch_um"] == p], pre) for c in CLASSES for p in (8.64, 9.362)},
        }
    out["the_line"] = lines

    # ---- the predictions, counted on the reading along the normals
    def _cnt(sel: list[dict[str, Any]], fn: Any) -> list[int]:
        return [sum(1 for r in sel if fn(r)), len(sel)]

    def _d_ok(r: dict[str, Any], lim: float) -> bool:
        return r["pl_d_error_um"] is not None and float(r["pl_d_error_um"]) <= lim

    def _defined(r: dict[str, Any]) -> bool:
        return r["pl_d_norm_vx"] is not None

    ts = [r for r in sc if r["material_class"] == "TRUE_SHIFT"]
    ob = [r for r in sc if r["material_class"] == "OBLIQUE_COMMON"]
    ti = [r for r in sc if r["material_class"] == "TILTED_TRUE_SHIFT"]
    st50 = [r for r in sc if r["material"] == "shift18_beside_static50_var"]
    st35 = [r for r in sc if r["material"] == "shift18_beside_static35_var"]
    out["prediction_counts_stations_along_the_normals"] = {
        "Q1_true_shift_d_within_3um": _cnt(ts, lambda r: _d_ok(r, D_ERR_UM)),
        "Q2a_oblique_d_below_one_voxel": _cnt(ob, lambda r: _defined(r) and float(r["pl_d_norm_vx"]) < 1.0),
        "Q2b_oblique_trend_share_above_0p4": _cnt(ob, lambda r: r["pl_trend_share"] is not None and float(r["pl_trend_share"]) > SHARE_LIMIT),
        "Q3a_tilted_d_within_5um": _cnt(ti, lambda r: _d_ok(r, D_ERR_TILT_UM)),
        "Q3b_tilted_d_one_voxel_or_more": _cnt(ti, lambda r: _defined(r) and float(r["pl_d_norm_vx"]) >= 1.0),
        "Q4_static50_d_within_3um_of_the_shift": _cnt(st50, lambda r: _defined(r) and math.hypot(float(r["pl_d_u_um"]) - _t_uv(r)[0], float(r["pl_d_v_um"]) - _t_uv(r)[1]) <= D_ERR_UM),
        "Q4_static50_d_below_one_voxel": _cnt(st50, lambda r: _defined(r) and float(r["pl_d_norm_vx"]) < 1.0),
        "Q5_static35_d_within_3um_of_the_shift": _cnt(st35, lambda r: _defined(r) and math.hypot(float(r["pl_d_u_um"]) - _t_uv(r)[0], float(r["pl_d_v_um"]) - _t_uv(r)[1]) <= D_ERR_UM),
        "static50_d_along_the_shift_um": _q([float(r["pl_d_u_um"]) * _t_uv(r)[0] / T_UM + float(r["pl_d_v_um"]) * _t_uv(r)[1] / T_UM for r in st50 if _defined(r)]),
        "static35_d_along_the_shift_um": _q([float(r["pl_d_u_um"]) * _t_uv(r)[0] / T_UM + float(r["pl_d_v_um"]) * _t_uv(r)[1] / T_UM for r in st35 if _defined(r)]),
        "the_same_counts_stations_along_the_depth_axis": {
            "Q1": _cnt(ts, lambda r: r["plz_d_error_um"] is not None and float(r["plz_d_error_um"]) <= D_ERR_UM),
            "Q2a": _cnt(ob, lambda r: r["plz_d_norm_vx"] is not None and float(r["plz_d_norm_vx"]) < 1.0),
            "Q3a": _cnt(ti, lambda r: r["plz_d_error_um"] is not None and float(r["plz_d_error_um"]) <= D_ERR_TILT_UM)},
    }

    # ---- the evaluator beside the line
    layers = (("x11g", "x11g_verdict"), ("x13b", "x13b_verdict"), ("x13c", "x13c_verdict"))
    ev: dict[str, Any] = {}
    for c in CLASSES:
        sub = [r for r in rows if r["material_class"] == c]
        ent: dict[str, Any] = {"rows": len(sub)}
        for name, col in layers:
            fs = [r for r in sub if _false_new(str(r[col]), str(r["truth_class"]))]
            ent[name] = {"signed_decisions": sum(1 for r in sub if r[col] in A.DEC), "SUPPORT_of_a_CORRECT_proposal": sum(1 for r in sub if r[col] == "SUPPORT" and r["truth_class"] == "CORRECT"),
                         "veto_of_a_WRONG_proposal": sum(1 for r in sub if r[col] == "CONTRADICT" and r["truth_class"] == "WRONG"),
                         "false_SUPPORT_rows": sum(1 for r in fs if r[col] == "SUPPORT"), "false_veto_of_a_CORRECT_proposal_rows": sum(1 for r in fs if r[col] == "CONTRADICT"),
                         "units_with_a_false_decision": len({_uk(r) for r in fs}), "vetoes_without_correspondence_tabulated": sum(1 for r in sub if r[col] == "CONTRADICT" and r["truth_class"] == NC)}
        dec = [r for r in sub if r["x11g_verdict"] in A.DEC]
        ent["x13c_on_the_decisions_of_x11g"] = {
            "rows": len(dec), "kept": sum(1 for r in dec if r["x13c_verdict"] in A.DEC), "reasons_on_removed": dict(Counter(str(r["x13c_reason"]) for r in dec if r["x13c_verdict"] not in A.DEC)),
            "larger_chart_lag_ratio": _q([max(float(r["drop1_lagc_ratio"]), float(r["drop2_lagc_ratio"])) for r in dec if r["drop1_lagc_ratio"] is not None and r["drop2_lagc_ratio"] is not None])}
        # the line beside the lag test, on the rows where x11g decided: a cross-table, no rule
        defined = [r for r in dec if r["pl_d_norm_vx"] is not None]
        ent["line_beside_x13c_on_the_decisions_of_x11g"] = {
            "rows_with_a_line": len(defined),
            "x13c_keeps|d_one_voxel_or_more": sum(1 for r in defined if r["x13c_verdict"] in A.DEC and float(r["pl_d_norm_vx"]) >= 1.0),
            "x13c_keeps|d_below_one_voxel": sum(1 for r in defined if r["x13c_verdict"] in A.DEC and float(r["pl_d_norm_vx"]) < 1.0),
            "x13c_removes|d_one_voxel_or_more": sum(1 for r in defined if r["x13c_verdict"] not in A.DEC and float(r["pl_d_norm_vx"]) >= 1.0),
            "x13c_removes|d_below_one_voxel": sum(1 for r in defined if r["x13c_verdict"] not in A.DEC and float(r["pl_d_norm_vx"]) < 1.0),
            "d_minus_fitted_displacement_um": _q([math.hypot(float(r["pl_d_u_um"]) + float(r["d_inv_med_u_um"]), float(r["pl_d_v_um"]) + float(r["d_inv_med_v_um"])) for r in defined
                                                  if r["d_inv_med_u_um"] is not None and r["d_inv_med_v_um"] is not None]),
            "chart_lag_minus_fitted_displacement_um": _q([r["lagc_minus_fit_um"] for r in defined]),
        }
        ev[c] = ent
    out["the_evaluator_beside_the_line_mode_NX"] = ev
    out["tilted_rows_by_slope_and_direction"] = {
        f"{d}|s{s:g}": {name: {"signed_decisions": sum(1 for r in rows if r["material_class"] == "TILTED_TRUE_SHIFT" and r["tilt_direction"] == d and float(r["slope_um_per_vx"]) == s and r[col] in A.DEC),
                               "false_decisions": sum(1 for r in rows if r["material_class"] == "TILTED_TRUE_SHIFT" and r["tilt_direction"] == d and float(r["slope_um_per_vx"]) == s
                                                      and _false_new(str(r[col]), str(r["truth_class"])))} for name, col in layers}
        for d in TILT_DIRECTIONS for s in TILT_SLOPES}
    out["exceptions"] = {"evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                         "rows_on_which_the_committed_envelope_raised": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0)}
    return out


def _t_uv(r: dict[str, Any]) -> tuple[float, float]:
    """The real shift of the sheets in chart coordinates for this row's direction (the builder's label along the unit's direction)."""
    return float(r["shift_true_u_um"]), float(r["shift_true_v_um"])


def selftest_reading() -> dict[str, Any]:
    """The reading on NOISELESS volumes of one self-test unit: what the line returns against what the builder put in."""
    cv, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True))
    world, family = SELFTEST_UNITS[0]
    f = LL.unit_fields(cv, int(C.NS11_SELFTEST), world, family)
    out: dict[str, Any] = {"unit": f"world {world} {family[:2]}", "pitch_um": f["pitch"]}
    for geometry, factor in GEOMS:
        fold = S.GEOMETRIES[geometry][1]
        for mat in materials(f, phase_of(world), fold, "white", True, noiseless=True):
            for d_lbl in ("A_to_B", "B_to_A"):
                pair = S.build_pair(cv, mat["vol"], f["pitch"], geometry, d_lbl, factor_b=factor)
                sign = -1.0 if pair["rev"] else 1.0
                d_true = None if mat["d_true"] is None else sign * mat["d_true"]
                line = PL.both_lines(cv, pair)
                line.update(PL.error_against(line, "pl", d_true, sign * mat["g_true"]))
                line.update(PL.error_against(line, "plz", d_true, sign * mat["g_true"]))
                out[f"{geometry}|{mat['material']}|{d_lbl}"] = {k: line[k] for k in ("pl_n_pairs_used", "pl_sep_vx", "pl_d_norm_um", "pl_d_error_um", "pl_g_norm_um_per_vx", "pl_g_error_um_per_vx", "pl_largest_residual_um",
                                                                                      "plz_d_norm_um", "plz_d_error_um", "plz_g_error_um_per_vx", "pl_corr", "pl_why_undefined")}
    return out


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the probe has already started"
    st = HERE / f"{STEM}_selftest_summary.json"
    assert st.exists() and NOTES.exists(), "the self-test and the notes on what was seen come before the freeze"
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    n_mat = 1 + len(OBLIQUE_SLOPES) + len(TILT_DIRECTIONS) * len(TILT_SLOPES) + len(STATIC_SHARES)
    per_unit = 2 * len(NOISES) * len(GEOMS) * (2 + len(OBLIQUE_SLOPES) + 2 * len(TILT_DIRECTIONS) * len(TILT_SLOPES) + 2 * len(STATIC_SHARES))
    sd = 2 * len(NOISES) * len(GEOMS)
    doc = {
        "what": "design freeze of Run P: an exploratory probe of the station-pair lag line on curved, unequally sampled charts. No bar, no guard, decoupled from layer x13c",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {**C.seed_policy(NS_PAIRLINE, note="source id = world id, cell id = family index; namespace 10696120 is defined in this script"), "namespace_drawn_before_this_freeze": False,
                        "never_instantiated": list(A.RESERVED_ROOTS)},
        "worlds": N_WORLDS, "families": list(FAMILIES), "units": N_WORLDS * len(FAMILIES), "materials": n_mat, "scene_directions_per_unit": sd * n_mat, "rows_per_unit": per_unit, "rows": per_unit * N_WORLDS * len(FAMILIES),
        "geometries_and_destination_sampling": [list(g) for g in GEOMS], "noise_models": list(NOISES), "noise_mode": MODE, "real_shift_um": T_UM,
        "oblique": {"slopes_um_per_vx": list(OBLIQUE_SLOPES), "variance_share": OBLIQUE_SHARE[0], "proposal": f"{SPAN_APPARENT_VX} voxels x slope along the drift"},
        "tilted": {"slopes_um_per_vx": list(TILT_SLOPES), "directions": list(TILT_DIRECTIONS), "proposals": "the real shift (CORRECT) and 34 um short of it (WRONG)"},
        "shift_beside_static": {"static_variance_shares": [s for s, _ in STATIC_SHARES], "proposals": "the real shift (CORRECT) and 34 um short of it (WRONG)"},
        "the_reading": {"module": "gaal14_pairline.py", "station_distances_vx": list(PL.DELTAS_VX), "pairs_needed": PL.MIN_PAIRS, "peak_finder": "gaal14_lag_uv.RigidPeakUV, unchanged",
                        "two_readings": "pl_ = stations along the surface normals (counted in the predictions); plz_ = stations along the depth axis of the synthetic volume (reference)"},
        "counting_rules": {"unit_of_count": "scene and direction (world, family, geometry, noise, material, direction); the units behind a count are given beside it",
                           "d_within": f"{D_ERR_UM} um of what the builder put in (tilted material: {D_ERR_TILT_UM} um)", "trend_share_limit": SHARE_LIMIT, "one_voxel": "the pitch of the unit",
                           "an_undefined_line": "counts as not meeting the condition"},
        "there_is_no_bar": "Note 010 Decision 15 asks for an exploratory shadow column. The predictions below are mine; if they fail, the lead is weaker on curved charts than on flat ones",
        "predictions_written_before_the_draw": notes["predictions"],
        "seen_before_freeze": {"selftest_summary_sha256": G.sha256_file(st), "what_it_showed": notes["seen_before_freeze"], "no_world_of_the_namespace_was_drawn": True},
        "truth_classes": "oblique: no correspondence. Elsewhere: the proposal against the real shift of the sheets, 25 um tolerance; on tilted material the displacement between the tracked surfaces is larger by at most 7.8 um and leaves both classes at least 9 um from the tolerance",
        "span_guard_v3_spec_sha256": G.sha256_file(LU.SPEC_FILE),
        "module_sha256": A.module_digests({**MODULES, "gaal11_lattice_lib.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR}),
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=N_WORLDS)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--selftest", action="store_true", help="the reading on noiseless volumes, and two units of the self-test namespace (a corner of the design); not a result")
    ap.add_argument("--tag", default="", help="self-test only: suffix of the output names, for a second run of the same rows on another backend")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    assert LU.SPEC_FILE.exists() and V2.SPEC_FILE.exists() and A.SPAN_SPEC_FILE.exists(), "every guard must be frozen first"
    assert a.selftest or not a.tag, "a tag is for a second self-test run only"
    if not a.selftest:
        assert FREEZE.exists(), "freeze the design first"
        fr = json.loads(FREEZE.read_text(encoding="utf-8"))
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
        assert a.worlds == N_WORLDS, "the frozen design has 12 worlds"
    _, prov = G.install_world_primitives()
    ns = int(C.NS11_SELFTEST) if a.selftest else NS_PAIRLINE
    A.refuse_reserved(ns)
    noiseless = selftest_reading() if (a.selftest and not a.tag) else None
    tasks = [(ns, w, fam, True, a.backend) for w, fam in SELFTEST_UNITS] if a.selftest else [(ns, w, fam, False, a.backend) for w in range(a.worlds) for fam in FAMILIES]
    stem = (f"{STEM}_selftest_{a.tag}" if a.tag else f"{STEM}_selftest") if a.selftest else STEM
    stamp = {"battery": stem, "namespace": ns, "backend": a.backend, "modules": A.module_digests(MODULES), "spec_v3": G.sha256_file(LU.SPEC_FILE)}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_unit, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[1]:04d}_{t[2][:2]}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]["rows"]]
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in KEY))
    assert len({tuple(str(r.get(k)) for k in KEY) for r in rows}) == len(rows), "the row key is not unique"
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, COLS)
    body = summarise(rows, len(tasks) - len(failed)) if rows else {}
    sec = [res[k]["seconds_rows"] for k in sorted(res)]
    summary = {
        "script": STEM, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": prov,
        "design_freeze_sha256": None if a.selftest else G.sha256_file(FREEZE), "span_guard_v3_spec_sha256": G.sha256_file(LU.SPEC_FILE),
        "seed_policy": C.seed_policy(ns, note="source id = world id (1100 and 1103 in the self-test), cell id = family index"), "module_sha256": stamp["modules"],
        "accel_backend_requested": a.backend, "accel_backend": sorted({res[k]["resolved_backend"] for k in res}), "layers_installed": (res[sorted(res)[0]]["layers"] if res else None),
        "self_test_runs_a_corner_of_the_design_only": bool(a.selftest), "selftest_reading_on_noiseless_volumes": noiseless,
        "worlds": len({t[1] for t in tasks}), "units": len(tasks), "units_failed_to_run": failed, "ledger": ledger,
        "seconds_in_worker": {"per_unit_median": None if not sec else round(float(np.median(sec)), 1), "all_units": round(float(sum(sec)), 1), "per_row": None if not rows else round(float(sum(sec)) / len(rows), 3)},
        "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha, **body,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "units", len(tasks), "ledger", ledger, "failed", failed, "backend", summary["accel_backend"], "seconds", summary["seconds_in_worker"])
    if noiseless:
        for k, v in noiseless.items():
            print("noiseless", k, v)
    if body:
        for name, blk in body["the_line"].items():
            for c, v in blk["by_material"].items():
                print(name, c, {k: v[k] for k in ("scene_directions", "line_defined", "d_norm_um", "d_error_um", "g_error_um_per_vx", "trend_share", "d_below_one_voxel", "d_within_3um_of_what_the_builder_put_in")})
        print("prediction counts", body["prediction_counts_stations_along_the_normals"])
        for c, v in body["the_evaluator_beside_the_line_mode_NX"].items():
            print("evaluator", c, {k: v[k] for k in ("rows", "x11g", "x13b", "x13c")})
            print("    x13c on x11g's decisions", v["x13c_on_the_decisions_of_x11g"])
            print("    line beside x13c", v["line_beside_x13c_on_the_decisions_of_x11g"])
        print("tilted", body["tilted_rows_by_slope_and_direction"])
        print("exceptions", body["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if (failed or (body and body["exceptions"]["evaluator_raised_rows"])) else 0


if __name__ == "__main__":
    sys.exit(main())
