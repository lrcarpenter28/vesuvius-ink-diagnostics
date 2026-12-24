"""Probe T - a REAL match seen along a tilted normal.  A probe with predictions: not a guard design, and no bar of Note 008.

`0.00 CU`, audit root `1069600`, fresh namespace `10696118`.

WHY
Note 008 section 2.1 calls oblique structure physically real because the estimated normal is tilted against the sheet
by 6 to 15 degrees, a sideways drift of about 1 to 2.5 um per voxel of depth.  Run C and Run E apply that drift to a
texture the two sheets SHARE and leave the real shifts free of it.  A tilted normal does not choose: every texture
along the ray drifts with depth, the two sides of a real match included.  No battery of Notes 006 to 009 has that case.

WHAT I EXPECT (first-order reasoning; written before the self-test and before any world of this namespace was drawn)
The frozen evaluator registers two demixed images that stand a span `L` of about 9.7 voxels apart along the normal.
A drift of `s` per voxel should therefore add `s * L` to the displacement it measures: a real shift `t` would read as
`t + s * L` along the tilt.  At 2 um per voxel that is about 19 um, against a tolerance of 25 um.  Then
  - a proposal 34 um beyond the real shift in the direction of the tilt would look like a 15 um miss and could be SUPPORTED;
  - at 3 um per voxel the correct proposal would look like a 29 um miss and could be VETOED;
  - both span tests would read a displacement that moves with the stencil and abstain, so the guarded arms should be
    safe there, at the price of the decisions on real matches.
The numbered predictions are in the freeze file.  The self-test then ran two units of the self-test namespace at one
slope.  What it showed is copied into the freeze file from its summary, and the predictions were not changed after it
(their unit counts were rescaled in proportion when the probe was enlarged from 16 to 24 units).

THE WORLDS are the flat worlds of Run C and Run E (the frozen recipe; the self-test asserts that the reference volume
without tilt is the frozen builder's known-shift control, bit for bit).  One real shift of 18 um, transition width
0.55 voxel.  The whole noiseless volume is sheared: plane `k` is moved sideways by `(k - mid) * s / pitch` pixels along
the tilt direction, the way the frozen builder drifts its shared texture.  The voxel noise is not sheared.

    tilt direction   along the real shift, against it, across it (a quarter turn)
    slope            0.5, 1, 2 and 3 um per voxel (3.3, 6.6, 13 and 19 degrees at 8.640 um; Note 008 cites 6 to 15)
    proposals        the real shift (CORRECT), 34 um short of it and 34 um beyond it (both WRONG)
    reference        the same world with no tilt

TRUTH.  The label is the real shift `t`.  Between the two tracked surfaces, which stand 0.85 voxel apart, the sheared
material is displaced by `t` plus `0.85 * s` along the tilt (at most 2.6 um), and the synthetic chart carries its own
label offset (at most 3.0 um; first-round review, section 4.7).  The builder asserts for every case that every one of
these readings puts the proposal on the same side of 25 um with at least 3 um to spare.  No row's class depends on
which reading is taken.

LAYERS: the frozen arm and both arms of the second design, as in Run E (`exp1010`, `x11`, `x11g`, `x12`, `x13`,
`x13b`), committed noise estimate.

READINGS (frozen in `n9_tilted_probe_design_freeze.json` before any world of the namespace is drawn)
  T0      every false signed decision is counted by unit, per layer: a SUPPORT of a wrong proposal, a veto of the correct one;
  P1-P5   predictions with numbers.
There is no bar.  Note 008 sets none for this material, and a pass mark of mine for a case nobody has agreed on would
mean nothing.

    python -B -W error::RuntimeWarning n9_tilted_normal_probe.py --selftest
    python -B -W error::RuntimeWarning n9_tilted_normal_probe.py --write-freeze
    python -B -W error::RuntimeWarning n9_tilted_normal_probe.py --workers 3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gaal12_arm as A  # noqa: E402
import gaal12_pool as P  # noqa: E402
import gaal12_worlds as W  # noqa: E402
import gaal13_lag as V2  # noqa: E402
import n9_span_guard_confirmation as RC  # noqa: E402  (frozen: used by the self-test to check this builder against the frozen one)

C, G = A.C, A.G
NS_TILT = 10696118
N_WORLDS = 12
P12_MIN_UNITS, P3_MAX_UNITS = 18, 4  # predictions P1, P2 (at least) and P3 (at most), of 24 units; written as 12 and 3 of 16 and rescaled in proportion
SHIFT_UM, WIDTH_VX = 18.0, 0.55
SLOPES = (0.5, 1.0, 2.0, 3.0)  # um per voxel of depth
BAND_SLOPES = (1.0, 2.0)  # the two slopes inside the 6 to 15 degrees that Note 008 section 2.1 cites
DIRECTIONS = ("along", "against", "across")
RESIDUALS_UM = (0.0, 34.0, -34.0)  # the proposal is the real shift minus this, along the shift: exact, 34 um short, 34 um beyond
TRUTH_MARGIN_UM = 3.0
SPAN_APPARENT_VX = RC.SPAN_APPARENT_VX  # 9.67: the median span of the frozen stencil on worlds seen before Run C
FIRST_SELFTEST_ROWS_SHA256 = "b080b74ae93d514044032e3fec782b91d9749a7603014a1b8be6dd429e561d70"  # the self-test as first run, before the freeze text was extended; the freeze asserts the repeat gives the same rows
FREEZE = HERE / "n9_tilted_probe_design_freeze.json"
STEM = "n9_tilted_normal_probe"
MODULES = {"gaal12_arm.py": HERE, "gaal12_worlds.py": HERE, "gaal12_pool.py": HERE, "gaal13_lag.py": HERE, "n9_span_guard_confirmation.py": HERE, "n9_tilted_normal_probe.py": HERE}
TILT_COLS = ("tilt_direction", "tilt_slope_um_per_vx", "tilt_u", "tilt_v", "shift_dir_u", "shift_dir_v")
COLS = W.FLAT_COLS + TILT_COLS + A.ARM_COLS + V2.LAG_COLS
LAYERS = V2.LAYERS13


def tilted_world_n9(ns: int, world: int, family: str, *, source_id: int, slopes: tuple = SLOPES, directions: tuple = DIRECTIONS, keep_noiseless: bool = False) -> dict[str, Any]:
    """A flat world of the frozen recipe with one real shift, seen without tilt and with the whole material sheared.

    The texture, the noise and the angle are the first draws of their own streams, as in the frozen builder; the
    textures that builder draws afterwards (the second sheet, the shared structure) are not needed and not drawn.
    """
    import gaal11_flat_lib as F
    from scipy import ndimage as ndi

    L = F.L
    A.refuse_reserved(ns, world, source_id)
    pitch = L.PITCHES[world % 2]
    rng = C.spawn_dev_rngs(ns, source_id=source_id, cell_id=L.FAMILIES.index(family))
    a = L._texture(rng["texture"], family, pitch)
    e = rng["noise_1"].normal(0.0, 0.45, size=(L.NZ, L.N_XY, L.N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)  # (row, col)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)  # (u, v)
    tilt = {"along": (dv, dv_uv), "against": (-dv, -dv_uv), "across": (np.array([dv[1], -dv[0]]), np.array([-dv_uv[1], dv_uv[0]]))}  # (row, col), (u, v)
    pw = (1.0 / (1.0 + np.exp(-(np.arange(L.NZ) - L.MID) / float(WIDTH_VX))))[:, None, None]
    ts = ndi.shift(a, (SHIFT_UM / pitch) * dv, order=3, mode="reflect")
    base = (1.0 - pw) * a + pw * ts  # the noiseless reference volume
    zc = np.arange(L.NZ, dtype=np.float64) - L.MID
    c_off = L.grid_centre_offset_um(pitch)
    tol = float(L.SYNTH_TRUTH_TOL_UM)

    def _cases(vol: np.ndarray, direction: str, s: float) -> list[dict[str, Any]]:
        t_uv = np.zeros(2) if direction == "none" else tilt[direction][1]
        out = []
        for res in RESIDUALS_UM:
            p = np.asarray((SHIFT_UM - res) * dv_uv, dtype=np.float64)
            surf = SHIFT_UM * dv_uv + L.DZ * s * t_uv  # displacement of the sheared material between the two tracked surfaces
            readings = {"label": float(np.linalg.norm(SHIFT_UM * dv_uv - p)), "surface_to_surface": float(np.linalg.norm(surf - p)),
                        "chart_frame_A_to_B": float(np.linalg.norm(surf - p - c_off * np.ones(2))), "chart_frame_B_to_A": float(np.linalg.norm(surf - p + c_off * np.ones(2)))}
            assert len({x < tol for x in readings.values()}) == 1 and all(abs(x - tol) >= TRUTH_MARGIN_UM for x in readings.values()), ("the class of this row would depend on the reading of the truth", readings)
            out.append({"material": f"tilt_{direction}_s{s:g}_shift{SHIFT_UM:g}_w{WIDTH_VX:g}", "material_class": "SHIFTED", "vol": vol, "offset_label": f"res_{res:g}", "prop_uv_ab": p,
                        "true_shift_ab_um": float(SHIFT_UM), "shear_um_per_vx": float(s), "surface_apparent_shift_um": float(L.DZ * s), "tilt_direction": direction, "tilt_uv": t_uv,
                        "truth_error_um_by_reading": {k: round(v, 4) for k, v in readings.items()}})
        return out

    cases = _cases((1.0 - pw) * a + pw * ts + e, "none", 0.0)  # the frozen builder's expression for its known-shift control
    noiseless: dict[str, np.ndarray] = {}
    for direction in directions:
        for s in slopes:
            sheared = np.stack([ndi.shift(base[k], (zc[k] * s / pitch) * tilt[direction][0], order=3, mode="reflect") for k in range(L.NZ)], axis=0)
            cases.extend(_cases(sheared + e, direction, float(s)))
            if keep_noiseless:
                noiseless[f"{direction}|{s:g}"] = sheared
    w = {"source": "tilted_normal_probe", "block": "N9T", "stratum": "plain", "world": int(world), "family": family, "pitch": float(pitch), "dv_uv": dv_uv,
         "entropy_tuple": rng["entropy_tuple"], "surrogate_seed": int(rng["surrogate_seed_int"]), "cases": cases}
    if keep_noiseless:
        w["_check"] = {"a": a, "ts": ts, "base": base, "sheared": noiseless, "dv": dv, "tilt_rc": {k: v[0] for k, v in tilt.items()}, "zc": zc}
    return w


def _unit(args: tuple) -> list[dict[str, Any]]:
    ns, world, family, selftest = args
    G.assert_governed_runtime()
    import gaal11_flat_lib as F

    assert not bool(F.PROV.get("is_standin", True)), "the real verifier is required"
    V2.install()
    kw = dict(slopes=(2.0,), directions=("along", "across")) if selftest else {}  # the self-test runs a corner of the design
    w = tilted_world_n9(ns, world, family, source_id=world, **kw)
    info = {cs["material"]: (cs["tilt_direction"], cs["shear_um_per_vx"], cs["tilt_uv"]) for cs in w["cases"]}
    rows = W.eval_flat_world(w, F.L.FROZEN_N_NULL_10_10, stencil_policy="exp1010_decided", span_spec=A.load_span_spec(), battery="T_tilted_normal_probe")
    assert all("x13_verdict" in r for r in rows), "the lag layer did not reach the rows"
    for r in rows:
        d, s, t_uv = info[r["material"]]
        r.update({"tilt_direction": d, "tilt_slope_um_per_vx": float(s), "tilt_u": round(float(t_uv[0]), 6), "tilt_v": round(float(t_uv[1]), 6),
                  "shift_dir_u": round(float(w["dv_uv"][0]), 6), "shift_dir_v": round(float(w["dv_uv"][1]), 6)})
    return rows


def _estimate_shift_px(ref: np.ndarray, moved: np.ndarray, guess: np.ndarray, half: float = 0.6, step: float = 0.05) -> tuple[float, tuple[float, float], bool]:
    """Where `moved` sits against `ref`, in pixels (row, col): a brute-force search with bilinear sampling on the interior.

    It shares no interpolation code with the builder (which uses a cubic `ndimage.shift`).  The search is centred on
    the intended value; a wrong sign or size would leave the maximum on the edge of the search with a low correlation.
    Returns `(correlation, (row, col), maximum_on_the_edge)`.
    """
    from scipy import ndimage as ndi

    n, m = ref.shape[0], 16
    rr, cc = np.mgrid[m:n - m, m:n - m].astype(np.float64)
    tgt = moved[m:n - m, m:n - m] - moved[m:n - m, m:n - m].mean()
    grid_r = np.arange(guess[0] - half, guess[0] + half + 1e-9, step)
    grid_c = np.arange(guess[1] - half, guess[1] + half + 1e-9, step)
    best = (-2.0, (float("nan"), float("nan")), True)
    for i, dr in enumerate(grid_r):
        for j, dc in enumerate(grid_c):
            smp = ndi.map_coordinates(ref, [rr - dr, cc - dc], order=1, mode="reflect")
            smp = smp - smp.mean()
            c = float((smp * tgt).sum() / math.sqrt(float((smp * smp).sum()) * float((tgt * tgt).sum())))
            if c > best[0]:
                best = (c, (float(dr), float(dc)), bool(i in (0, len(grid_r) - 1) or j in (0, len(grid_c) - 1)))
    return best


def _selftest_builder() -> dict[str, Any]:
    """This builder against the frozen one (the reference volume must be identical), and the shear against its intended size and sense."""
    import gaal11_flat_lib as F

    L = F.L
    out: dict[str, Any] = {}
    for world, fam in ((1100, L.FAMILIES[0]), (1101, L.FAMILIES[1])):
        ns = int(C.NS11_SELFTEST)
        ref = RC.oblique_world_n9(ns, world, fam, source_id=world, slopes80=(), slopes50=(), shifts=(SHIFT_UM,), widths=(), mixture=())
        mine = tilted_world_n9(ns, world, fam, source_id=world, slopes=(2.0,), keep_noiseless=True)
        chk: dict[str, Any] = {"entropy_tuple_equal": list(ref["entropy_tuple"]) == list(mine["entropy_tuple"]), "shift_direction_equal": bool(np.array_equal(ref["dv_uv"], mine["dv_uv"])),
                               "surrogate_seed_equal": ref["surrogate_seed"] == mine["surrogate_seed"]}
        v_ref = next(cs["vol"] for cs in ref["cases"] if cs["material"] == f"known_shift_valid{SHIFT_UM:g}_w{WIDTH_VX:g}")
        v_me = next(cs["vol"] for cs in mine["cases"] if cs["tilt_direction"] == "none")
        chk["reference_volume_identical_to_the_frozen_control"] = bool(np.array_equal(v_ref, v_me))
        for lbl in ("res_0", "res_34"):
            p_ref = next(cs["prop_uv_ab"] for cs in ref["cases"] if cs["offset_label"] == lbl and cs["material"].startswith("known_shift_valid"))
            p_me = next(cs["prop_uv_ab"] for cs in mine["cases"] if cs["offset_label"] == lbl and cs["tilt_direction"] == "none")
            chk[f"proposal_{lbl}_equal"] = bool(np.array_equal(p_ref, p_me))
        ck = mine["_check"]
        pitch = mine["pitch"]
        c_sh, est_sh, edge_sh = _estimate_shift_px(ck["a"], ck["ts"], (SHIFT_UM / pitch) * ck["dv"])
        chk["real_shift_px_intended|estimated|corr"] = [[round(float(x), 3) for x in (SHIFT_UM / pitch) * ck["dv"]], [round(x, 3) for x in est_sh], round(c_sh, 4)]
        ok = bool(not edge_sh and c_sh >= 0.95 and float(np.hypot(*(np.array(est_sh) - (SHIFT_UM / pitch) * ck["dv"]))) <= 0.1)
        for direction in DIRECTIONS:
            for k in (0, L.NZ - 1):
                want = (ck["zc"][k] * 2.0 / pitch) * ck["tilt_rc"][direction]
                c_k, est_k, edge_k = _estimate_shift_px(ck["base"][k], ck["sheared"][f"{direction}|2"][k], want)
                chk[f"shear_{direction}_plane{k}_px_intended|estimated|corr"] = [[round(float(x), 3) for x in want], [round(x, 3) for x in est_k], round(c_k, 4)]
                ok = ok and bool(not edge_k and c_k >= 0.95 and float(np.hypot(*(np.array(est_k) - want))) <= 0.1)
        chk["shear_has_the_intended_size_and_sense"] = ok
        # the sense that matters: with the tilt along the real shift, the far plane on side B is moved the same way as sheet B's texture
        chk["along_adds_to_the_real_shift"] = bool(float(np.dot((ck["zc"][L.NZ - 1] * 2.0 / pitch) * ck["tilt_rc"]["along"], ck["dv"])) > 0)
        out[f"world {world} {fam[:2]}"] = chk
        assert all(bool(v) for k, v in chk.items() if isinstance(v, bool)), chk
    return out


def _uk(r: dict[str, Any]) -> tuple:
    return (r["world"], r["family"])


def _frac(k: int, n: int) -> Any:
    return None if not n else round(k / n, 4)


def _q(vals: list[float]) -> Any:
    return None if not vals else [round(float(np.quantile(vals, p)), 3) for p in (0.0, 0.05, 0.5, 0.95, 1.0)]


def _is_fs(r: dict[str, Any], col: str) -> bool:
    return bool(r[col] == "SUPPORT" and r["truth_class"] != "CORRECT")


def _is_fv(r: dict[str, Any], col: str) -> bool:
    return bool(r[col] == "CONTRADICT" and r["truth_class"] != "WRONG")


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    assert len({_uk(r) for r in rows}) == n_units
    assert all(r["truth_class"] in ("CORRECT", "WRONG") for r in rows), "a row on the 25 um boundary"
    ref = [r for r in rows if r["tilt_direction"] == "none"]
    tilted = [r for r in rows if r["tilt_direction"] != "none"]
    band = [r for r in tilted if float(r["tilt_slope_um_per_vx"]) in BAND_SLOPES]
    listed = ("world", "family", "pitch_um", "material", "offset_label", "direction", "truth_class", "exp1010_verdict", "x11g_verdict", "x12_verdict", "x13_verdict", "x13b_verdict", "d_gate_um",
              "d_gate_vx", "error_estimate_um", "drop1_span_ratio", "drop2_span_ratio", "drop1_lag_ratio", "drop2_lag_ratio", "lag_corr")

    def _false(sel: list[dict[str, Any]], col: str) -> dict[str, Any]:
        fs, fv = [r for r in sel if _is_fs(r, col)], [r for r in sel if _is_fv(r, col)]
        u = sorted({_uk(r) for r in fs + fv})
        return {"rows": len(sel), "decisions": sum(1 for r in sel if r[col] in A.DEC), "false_support_rows": len(fs), "false_veto_rows": len(fv), "units_with_a_false_support": len({_uk(r) for r in fs}),
                "units_with_a_false_veto": len({_uk(r) for r in fv}), "units_with_a_false_decision": len(u), "units_listed": [f"world {w} {f[:2]}" for w, f in u],
                "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u), n_units), 4)}

    t0 = {"tilted_rows_all_slopes": {name: _false(tilted, col) for name, col in LAYERS}, "tilted_rows_at_1_and_2_um_per_voxel": {name: _false(band, col) for name, col in LAYERS},
          "reference_rows_no_tilt": {name: _false(ref, col) for name, col in LAYERS}}
    for name, col in LAYERS[3:]:  # the three guarded layers: every false decision is listed
        t0["tilted_rows_all_slopes"][name]["false_decisions_listed"] = [{k: r[k] for k in listed} for r in tilted if _is_fs(r, col) or _is_fv(r, col)][:80]

    cells = [("none", 0.0)] + [(d, float(s)) for d in DIRECTIONS for s in SLOPES if any(r["tilt_direction"] == d and float(r["tilt_slope_um_per_vx"]) == float(s) for r in rows)]
    labels = [f"res_{x:g}" for x in RESIDUALS_UM]
    assert {r["offset_label"] for r in rows} == set(labels)

    def _sel(d: str, s: float) -> list[dict[str, Any]]:
        return [r for r in rows if r["tilt_direction"] == d and float(r["tilt_slope_um_per_vx"]) == s]

    # verdicts per cell, layer and proposal: [SUPPORT, ABSTAIN, CONTRADICT, anything else]
    by_cell: dict[str, Any] = {}
    for d, s in cells:
        sel = _sel(d, s)
        blk: dict[str, Any] = {"rows": len(sel)}
        for name, col in LAYERS:
            blk[name] = {lbl: [sum(1 for r in sel if r["offset_label"] == lbl and r[col] == v) for v in ("SUPPORT", "ABSTAIN", "CONTRADICT")]
                         + [sum(1 for r in sel if r["offset_label"] == lbl and r[col] not in ("SUPPORT", "ABSTAIN", "CONTRADICT"))] for lbl in labels}
            blk[name]["false_support_rows|units"] = [sum(1 for r in sel if _is_fs(r, col)), len({_uk(r) for r in sel if _is_fs(r, col)})]
            blk[name]["false_veto_rows|units"] = [sum(1 for r in sel if _is_fv(r, col)), len({_uk(r) for r in sel if _is_fv(r, col)})]
        dec = [r for r in sel if r["x11g_verdict"] in A.DEC]
        blk["x11_decisions_removed_by_the_gate"] = sum(1 for r in sel if r["x11_verdict"] in A.DEC and r["x11g_verdict"] not in A.DEC)
        blk["x11g_decisions|kept_by_x12|x13|x13b"] = [len(dec)] + [sum(1 for r in dec if r[c] in A.DEC) for c in ("x12_verdict", "x13_verdict", "x13b_verdict")]
        blk["why_x12_abstained"] = dict(Counter(str(r["x12_reason"]) for r in dec if r["x12_verdict"] not in A.DEC))
        blk["why_x13b_abstained"] = dict(Counter(str(r["x13b_reason"]) for r in dec if r["x13b_verdict"] not in A.DEC))
        e_dec = [r for r in sel if r["exp1010_psdfb_verdict"] in A.DEC]
        for key in ("span_ratio", "lag_ratio"):
            pairs = [(r[f"drop1_{key}"], r[f"drop2_{key}"]) for r in e_dec]
            blk[f"larger_{key}_on_exp1010_decided_rows_min_q05_median_q95_max"] = _q([max(float(x), float(y)) for x, y in pairs if x is not None and y is not None])
            blk[f"smaller_{key}_on_exp1010_decided_rows_min_q05_median_q95_max"] = _q([min(float(x), float(y)) for x, y in pairs if x is not None and y is not None])
        blk["fitted_total_displacement_vx_min_q05_median_q95_max"] = _q([float(r["d_gate_vx"]) for r in sel if r["d_gate_vx"] is not None])
        by_cell[f"{d}|{s:g}"] = blk

    # yield on the correct proposal, per layer: decided-and-correct fraction of the rows whose proposal is the real shift
    yld: dict[str, Any] = {}
    for d, s in cells:
        sel = [r for r in _sel(d, s) if r["truth_class"] == "CORRECT"]
        yld[f"{d}|{s:g}"] = {"rows": len(sel), **{name: [sum(1 for r in sel if r[col] == "SUPPORT"), _frac(sum(1 for r in sel if r[col] == "SUPPORT"), len(sel))] for name, col in LAYERS}}
    ref_yield = {name: yld["none|0"][name][0] for name, _ in LAYERS}
    yld_rel = {cell: {name: _frac(v[name][0], ref_yield[name]) for name, _ in LAYERS} for cell, v in yld.items() if cell != "none|0"}

    # the model: how far the measured displacement moves along the tilt, per um per voxel of slope (an effective span, in voxels)
    twin = {(_uk(r), r["direction"], r["offset_label"]): r for r in ref}
    span: dict[str, Any] = {}
    for d, s in cells[1:]:
        fit_al, fit_ac, lag_al, lag_ac = [], [], [], []
        for r in _sel(d, s):
            q = twin[(_uk(r), r["direction"], r["offset_label"])]
            sgn = -1.0 if r["direction"] == "B_to_A" else 1.0
            tu, tw = float(r["tilt_u"]), float(r["tilt_v"])
            if r["d_inv_med_u_um"] is not None and q["d_inv_med_u_um"] is not None:  # the arm's statistic is on the inverse map: the forward fit is its negative
                du, dw = -(float(r["d_inv_med_u_um"]) - float(q["d_inv_med_u_um"])), -(float(r["d_inv_med_v_um"]) - float(q["d_inv_med_v_um"]))
                fit_al.append(sgn * (du * tu + dw * tw) / s)
                fit_ac.append(sgn * (-du * tw + dw * tu) / s)
            if r["lag_u_um"] is not None and q["lag_u_um"] is not None:
                du, dw = float(r["lag_u_um"]) - float(q["lag_u_um"]), float(r["lag_v_um"]) - float(q["lag_v_um"])
                lag_al.append(sgn * (du * tu + dw * tw) / s)
                lag_ac.append(sgn * (-du * tw + dw * tu) / s)
        span[f"{d}|{s:g}"] = {"pairs_with_a_fit": len(fit_al), "fit_moves_along_the_tilt_vx_min_q05_median_q95_max": _q(fit_al), "fit_moves_across_the_tilt_vx": _q(fit_ac),
                              "pairs_with_a_lag": len(lag_al), "lag_moves_along_the_tilt_vx_min_q05_median_q95_max": _q(lag_al), "lag_moves_across_the_tilt_vx": _q(lag_ac)}
    all_fit = [v["fit_moves_along_the_tilt_vx_min_q05_median_q95_max"][2] for v in span.values() if v["fit_moves_along_the_tilt_vx_min_q05_median_q95_max"]]

    def _units_false(sel: list[dict[str, Any]], col: str) -> int:
        return len({_uk(r) for r in sel if _is_fs(r, col) or _is_fv(r, col)})

    steep = [r for r in tilted if float(r["tilt_slope_um_per_vx"]) >= 2.0]
    beyond = [r for r in steep if (r["tilt_direction"] == "along" and r["offset_label"] == "res_-34") or (r["tilt_direction"] == "against" and r["offset_label"] == "res_34")]
    pred = {
        "P1_exp1010_units_with_a_false_decision_at_2_or_3_um_per_voxel": [_units_false(steep, "exp1010_verdict"), n_units],
        "P1_met_at_least_one": bool(_units_false(steep, "exp1010_verdict") >= 1),
        "P1_met_as_written": bool(_units_false(steep, "exp1010_verdict") >= P12_MIN_UNITS),
        "P1_false_supports_of_the_proposal_34um_beyond_in_the_tilt_direction_rows|of": [sum(1 for r in beyond if r["exp1010_verdict"] == "SUPPORT"), len(beyond)],
        "P2_x11g_units_with_a_false_decision_on_tilted_rows": [_units_false(tilted, "x11g_verdict"), n_units],
        "P2_met_at_least_one": bool(_units_false(tilted, "x11g_verdict") >= 1),
        "P2_met_as_written": bool(_units_false(tilted, "x11g_verdict") >= P12_MIN_UNITS),
        "P3_units_with_a_false_decision_on_tilted_rows": {name: [_units_false(tilted, col), n_units] for name, col in LAYERS[3:]},
        "P3_met_as_written": {name: bool(_units_false(tilted, col) <= P3_MAX_UNITS) for name, col in LAYERS[3:]},
        "P4_yield_on_the_correct_proposal_relative_to_no_tilt": yld_rel,
        "P5_median_effective_span_vx_over_cells": None if not all_fit else [round(min(all_fit), 2), round(float(np.median(all_fit)), 2), round(max(all_fit), 2)],
        "P5_met_between_8p5_and_11": None if not all_fit else bool(8.5 <= float(np.median(all_fit)) <= 11.0),
    }
    return {
        "n_rows": len(rows), "n_independent_units": n_units, "reference_rows": len(ref), "tilted_rows": len(tilted),
        "T0_false_decisions_by_layer": t0, "predictions_read_on_the_rows": pred, "verdicts_by_cell__support_abstain_contradict_other": by_cell,
        "yield_on_the_correct_proposal__rows_supported|fraction": yld, "effective_span_from_the_change_against_the_untilted_twin": span,
        "exceptions": {"evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                       "psd_fallback_rows": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0)},
    }


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the probe has already started"
    assert A.SPAN_SPEC_FILE.exists() and V2.SPEC_FILE.exists(), "both guards must be frozen first"
    per_unit = 2 * len(RESIDUALS_UM) * (1 + len(DIRECTIONS) * len(SLOPES))
    lift = round(SPAN_APPARENT_VX, 2)
    n_u = 2 * N_WORLDS
    # what the self-test showed: read from its summary, which must have been made by exactly the modules frozen here
    st_p = HERE / f"{STEM}_selftest_summary.json"
    assert st_p.exists(), "run the self-test first"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    assert st["is_selftest_not_the_frozen_run"] and st["units_failed_to_run"] == [] and st["module_sha256"] == A.module_digests(MODULES), "the self-test was not run on the modules being frozen"
    assert all(bool(v) for chk in st["builder_check"].values() for v in chk.values() if isinstance(v, bool)), "a builder check failed"
    assert st["rows_csv_sha256"] == FIRST_SELFTEST_ROWS_SHA256, "the self-test rows differ from the first self-test's"
    st_t0 = st["T0_false_decisions_by_layer"]["tilted_rows_all_slopes"]
    st_cells = st["verdicts_by_cell__support_abstain_contradict_other"]
    st_yield = st["yield_on_the_correct_proposal__rows_supported|fraction"]
    selftest_seen = {
        "what": ("two units of the self-test namespace 10696105, slope 2 only, tilt along and across the shift. It was run after the predictions below were written and before this freeze. "
                 "A code-path check on two units, not evidence; it is copied here because I had seen it when I froze the design."),
        "rows_csv_sha256": st["rows_csv_sha256"], "rows": st["n_rows"], "units": st["n_independent_units"],
        "builder_checks": "passed: the reference volume is the frozen builder's control bit for bit, and the shear has the intended size and sense in both units",
        "units_with_a_false_decision_on_tilted_rows_by_layer": {name: [st_t0[name]["units_with_a_false_decision"], st["n_independent_units"]] for name, _ in LAYERS},
        "false_support_rows_on_tilted_rows_by_layer": {name: st_t0[name]["false_support_rows"] for name, _ in LAYERS},
        "supports_of_the_correct_proposal|rows_by_cell": {cell: {name: [v[name][0], v["rows"]] for name, _ in LAYERS} for cell, v in st_yield.items()},
        "larger_span_ratio_by_cell_min_q05_median_q95_max": {cell: v["larger_span_ratio_on_exp1010_decided_rows_min_q05_median_q95_max"] for cell, v in st_cells.items()},
        "larger_lag_ratio_by_cell_min_q05_median_q95_max": {cell: v["larger_lag_ratio_on_exp1010_decided_rows_min_q05_median_q95_max"] for cell, v in st_cells.items()},
        "median_effective_span_vx_min_median_max_over_cells": st["predictions_read_on_the_rows"]["P5_median_effective_span_vx_over_cells"],
        "predictions_changed_after_it": ("no. The texts of P1 to P5 are as written before the self-test, except that the unit counts in P1 to P3 were rescaled in proportion "
                                         "(12 of 16 to 18 of 24, 3 of 16 to 4 of 24) when the probe was enlarged from 16 to 24 units before this freeze. "
                                         "The self-test was run a second time after that edit, which touched the docstring, three constants and this function; it gave the same row file."),
        "what_it_adds_to_what_i_knew": ("it showed the mechanism of P1 once (a false SUPPORT by exp1010 and x11g of the proposal 34 um beyond the shift, tilt along the shift, in one of two units) and the guarded layers "
                                        "abstaining there; and a lag ratio under tilt that is lower than the fit ratio, nearer to the limit of 0.25 than I had assumed. I do not know what that does at 1 um per voxel."),
    }
    doc = {
        "what": "design freeze of Probe T: a real match seen along a tilted normal (the whole material sheared, not only a shared texture)",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "a probe with predictions. It is not a guard design, it changes no layer, and no bar of Note 008 applies to it.",
        "seed_policy": {**C.seed_policy(NS_TILT, note="source id = world id, cell id = family index; namespace 10696118 is defined in this script"), "namespace_drawn_before_this_freeze": False,
                        "never_instantiated": list(A.RESERVED_ROOTS)},
        "worlds": N_WORLDS, "families": ["F3_voronoi_cellular", "F4_bandpass_warped"], "units": 2 * N_WORLDS, "rows_per_unit": per_unit, "rows": per_unit * 2 * N_WORLDS,
        "real_shift_um": SHIFT_UM, "transition_width_vx": WIDTH_VX, "tilt_slopes_um_per_vx": list(SLOPES), "tilt_directions": list(DIRECTIONS),
        "tilt_angle_deg_by_slope": {f"{s:g}": {str(p): round(math.degrees(math.atan(s / p)), 2) for p in (8.64, 9.362)} for s in SLOPES},
        "proposals": "the real shift (CORRECT), 34 um short of it along the shift (res_34, WRONG) and 34 um beyond it (res_-34, WRONG)",
        "how_the_tilt_is_built": ("the noiseless reference volume is sheared plane by plane, (k - mid) * slope / pitch pixels along the tilt direction, with the same cubic shift the frozen builder "
                                  "uses for its drifting shared texture; the voxel noise is added afterwards and is not sheared; the reference volume without tilt is the frozen builder's control"),
        "truth": ("the label is the real shift. Between the two tracked surfaces the sheared material is displaced by the shift plus 0.85 voxel times the slope along the tilt (at most 2.6 um), "
                  "and the chart has a label offset of at most 3.0 um. The builder asserts for every case that the label, the surface-to-surface reading and both chart-frame readings "
                  f"put the proposal on the same side of 25 um by at least {TRUTH_MARGIN_UM:g} um."),
        "layers": [n for n, _ in LAYERS], "noise_estimate": "committed (FROZEN); the frozen evaluator is called directly", "stencil_policy": "exp1010_decided",
        "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE), "span_guard_v2_spec_sha256": G.sha256_file(V2.SPEC_FILE),
        "readings": {
            "T0_mine": "every false signed decision (a SUPPORT of a wrong proposal, a veto of the correct one) is counted by unit, per layer, on the tilted rows; the guarded layers' false decisions are listed",
            "no_bar": "Note 008 sets no bar for this material and I set none. The counts are for a decision by Weaver and Landon on whether this becomes a design cell, and on what counts as the right answer there.",
        },
        "the_reasoning_being_tested": (f"the frozen stencil extrapolates over a span of about {lift} voxels (median on worlds seen before Run C). If every texture drifts by s per voxel, the displacement the "
                                       f"evaluator measures should be the real shift plus about {lift} * s along the tilt: 4.8, 9.7, 19 and 29 um at the four slopes."),
        "predictions_written_before_the_draw": {
            "P1": (f"exp1010 makes false decisions on real matches at 2 and 3 um per voxel, in most units (I expect {P12_MIN_UNITS} or more of {n_u}). The clearest case: the proposal 34 um beyond the shift in the "
                   "direction of the tilt is SUPPORTED (it reads as a 15 um miss at 2 um per voxel and a 5 um miss at 3). At 3 um per voxel the correct proposal is vetoed in part of the rows (it reads as a 29 um miss)."),
            "P2": f"x11g (gate and held-out anchor, no span test) still makes them: the measured displacement is far above one voxel when the tilt runs along the shift. I expect {P12_MIN_UNITS} or more of {n_u} units.",
            "P3": (f"with a span test (x12, x13, x13b) few survive: 0 to {P3_MAX_UNITS} units of {n_u}. Where I expect a survivor, if any: slope 1 along the shift (the wrong proposal reads as a 24 um miss, at the tolerance, "
                   "and the span ratio should be near 0.35, not far above the limit of 0.25), or a tilt against the shift, where the measured displacement shrinks and the one-sided tests do not look for that."),
            "P4": ("the price. Correct SUPPORTs of the true proposal, as a fraction of the same layer's count without tilt, for the guarded layers: tilt along the shift, below 0.2 from 1 um per voxel up; "
                   "across the shift, about a half at 1 and below 0.2 from 2 up; against the shift, above 0.7 at 0.5 and near zero from 1 up (the one-voxel gate at 1 and 2, the span test or a false veto at 3). "
                   "At 0.5 um per voxel along and across I expect most decisions kept (above 0.6)."),
            "P5": "the measured displacement moves along the tilt by 8.5 to 11 voxels times the slope (median over cells), and not across it.",
            "what_would_surprise_me": ("no false decision by exp1010 at 2 and 3 um per voxel (the reasoning above would then be wrong and I would say so); or guarded layers that keep their yield at 1 and 2 um per voxel "
                                       "(the span tests would then be cheaper under tilt than I think)."),
        },
        "what_the_probe_can_and_cannot_show": [
            f"it is one recipe: a rigid shear of flat sheets with a logistic profile, one real shift of 18 um, {n_u} units; it is not a model of a curved sheet or of a normal that varies across the chart",
            "a guarded arm that abstains here is safe by the committed rule; whether an abstention on a real match under tilt is the right answer or a lost decision is a choice the probe cannot make",
            f"0 of {n_u} units bounds a unit rate at {100.0 * G.clopper_pearson_upper(0, n_u):.1f} percent (one-sided 95 percent), no better",
            "it tunes nothing: no limit, layer or rule is changed after it, and Run E's carry-forward rule is not touched by it",
        ],
        "module_sha256": A.module_digests({**MODULES, "gaal11_flat_lib.py": A.DEV_DIR, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR,
                                           "gaal_flat_battery_lib.py": A.REVIEW_DIR}),
        "what_the_selftest_showed_before_this_freeze": selftest_seen,
        "seen_before_freeze": ("every row of Run C (10696115), the rehearsal (10697002) and the ribbed probe (10696116); progress lines only of the lifting battery (10696114) and of Run E (10696117), "
                               "no row and no result of either (the lifting battery's own two self-test units were seen earlier); this probe's self-test worlds (10696105), summarised above; "
                               "no world of namespace 10696118"),
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--selftest", action="store_true", help="builder checks, then two units of the self-test namespace; checks the code path, not a result")
    ap.add_argument("--write-freeze", action="store_true")
    a = ap.parse_args()
    if a.write_freeze:
        write_freeze()
        return 0
    import gaal11_flat_lib as F

    builder_check = _selftest_builder() if a.selftest else None
    if not a.selftest:
        assert FREEZE.exists(), "freeze the design first"
        fr = json.loads(FREEZE.read_text(encoding="utf-8"))
        assert fr["span_guard_spec_sha256"] == G.sha256_file(A.SPAN_SPEC_FILE) and fr["span_guard_v2_spec_sha256"] == G.sha256_file(V2.SPEC_FILE), "a guard changed after the freeze"
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
    ns = int(C.NS11_SELFTEST) if a.selftest else NS_TILT
    fams = F.L.FAMILIES
    tasks = [(ns, 1100 + w, fams[w % 2], True) for w in range(2)] if a.selftest else [(ns, w, fam, False) for w in range(N_WORLDS) for fam in fams]
    stem = f"{STEM}_selftest" if a.selftest else STEM
    stamp = {"battery": stem, "namespace": ns, "modules": A.module_digests(MODULES), "spec": G.sha256_file(A.SPAN_SPEC_FILE), "spec_v2": G.sha256_file(V2.SPEC_FILE)}
    parts = HERE / f"{stem}_parts"
    res, failed, ledger = P.run_units(_unit, tasks, workers=a.workers, parts_dir=parts, key_fn=lambda t: f"w{t[1]:04d}_{t[2][:2]}", stamp=stamp)
    rows = [r for k in sorted(res) for r in res[k]]
    rows.sort(key=lambda r: tuple(str(r.get(k)) for k in W.FLAT_COLS))
    csv_sha = A.write_rows_csv(HERE / f"{stem}_rows.csv", rows, COLS)
    n_ok = len(tasks) - len(failed)
    body = summarise(rows, n_ok) if rows else {}
    summary = {
        "script": STEM, "is_selftest_not_the_frozen_run": bool(a.selftest), "runtime": rt, "world_primitives": F.PROV, "builder_check": builder_check,
        "design_freeze_sha256": None if a.selftest else G.sha256_file(FREEZE), "span_guard_spec_sha256": stamp["spec"], "span_guard_v2_spec_sha256": stamp["spec_v2"],
        "seed_policy": C.seed_policy(ns, note="source id = world id (1100 + index in the self-test), cell id = family index"),
        "module_sha256": stamp["modules"], "units": len(tasks), "units_failed_to_run": failed, "ledger": ledger, "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha,
        **body,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "units", len(tasks), "ledger", ledger, "failed", failed)
    if builder_check:
        for k, v in builder_check.items():
            print("builder", k, v)
    if body:
        for scope, blk in body["T0_false_decisions_by_layer"].items():
            for name, v in blk.items():
                print("T0", scope, name, {k: v[k] for k in ("decisions", "false_support_rows", "false_veto_rows", "units_with_a_false_decision", "unit_rate_upper95_clopper_pearson")})
        for name in ("x12", "x13", "x13b"):
            for r in body["T0_false_decisions_by_layer"]["tilted_rows_all_slopes"][name]["false_decisions_listed"]:
                print("    false decision of", name, r)
        for k, v in body["predictions_read_on_the_rows"].items():
            if k != "P4_yield_on_the_correct_proposal_relative_to_no_tilt":
                print("pred", k, v)
        for cell, v in body["predictions_read_on_the_rows"]["P4_yield_on_the_correct_proposal_relative_to_no_tilt"].items():
            print("  yield relative to no tilt", cell, v)
        for cell, v in body["yield_on_the_correct_proposal__rows_supported|fraction"].items():
            print("  yield", cell, v)
        for cell, v in body["verdicts_by_cell__support_abstain_contradict_other"].items():
            print("  cell", cell, {n: {k: x for k, x in v[n].items() if k.startswith("res_")} for n in ("exp1010", "x11g", "x12", "x13b")})
            print("       gate removed", v["x11_decisions_removed_by_the_gate"], "| x11g decisions, kept by x12, x13, x13b", v["x11g_decisions|kept_by_x12|x13|x13b"],
                  "| larger span ratio", v["larger_span_ratio_on_exp1010_decided_rows_min_q05_median_q95_max"], "| larger lag ratio", v["larger_lag_ratio_on_exp1010_decided_rows_min_q05_median_q95_max"],
                  "| total displacement vx", v["fitted_total_displacement_vx_min_q05_median_q95_max"])
        for cell, v in body["effective_span_from_the_change_against_the_untilted_twin"].items():
            print("  span", cell, v)
        print("exceptions", body["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if (failed or (body and body["exceptions"]["evaluator_raised_rows"])) else 0


if __name__ == "__main__":
    sys.exit(main())
