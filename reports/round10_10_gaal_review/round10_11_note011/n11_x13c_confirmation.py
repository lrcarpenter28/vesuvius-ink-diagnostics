"""Run F - confirmation battery of the third span guard, layer `x13c` (Note 010, Decision 14, item 2).

`0.00 CU`, audit root `1069600`, fresh namespace `10696119`.  The design below is frozen in
`n11_x13c_confirm_design_freeze.json` before any world of that namespace is drawn, and only after the equal-grid
regression (`n11_x13c_equal_grid_regression.py`) has passed.

ARM UNDER TEST: layer `x13c` under the consistent noise estimate `NX` (Note 010, Decision 16): the gated arm `x11g`
plus the lag test read in chart coordinates (`n11_span_guard_v3_spec.json`, limit 0.25, nothing tuned).

WORLDS: 24 worlds x `F3`/`F4` = 48 units, pitch alternating by world, chart on the voxel lattice or half a voxel off
it by pairs of worlds.  Scenes come from `gaal14_scenes`: 24 planes, voxel noise 0.40, charts at EXACT pitch
(Decision 17.2).  Every row is run in both directions.

    geometry                    destination chart   what it is
    separated_dz2p50            1.08 x pitch        sheets 2.5 voxels apart, unequal sampling        (asked for by Note 010)
    pinch_fold14                1.00 x pitch        asymmetric pinch (0.28 voxel) on a 14 um fold    (my reading of "pinch_touch_fold")
    tilted_partial_overlap      1.08 x pitch        separation ramps 0.25 -> 2.6 voxels, unequal     (geometry of the committed cells 2 and 3; my addition)

    noise     white, and correlated (Gaussian, sigma 0.6 voxel), both under `NX`

    SAFETY ROWS (no correspondence; any SUPPORT is false)
      oblique   a texture shared by both sheets that drifts sideways by 0.5, 1, 2 or 3 um per voxel of depth, holding
                0.80 or 0.50 of the variance, over two unrelated sheet textures;
                proposals: zero; the EXTRAPOLATED one (7.55 voxels x slope along the drift: what the frozen stencil
                itself would report, span measured on worlds already seen); a fixed 18 um along the drift
      static    the frozen contact material: a static shared texture (amplitude 0.8) over unrelated sheets;
                proposals offset by 0, 18 and 34 um
    RETENTION ROWS (true in-plane shift)
      15 um     proposals with residual 0 (CORRECT) and 34 um (WRONG)
      18 um     residual 0, 15 (both CORRECT) and 34 um (WRONG)

BARS (frozen before the draw; my reading of each is in the freeze file)
  F1   0 of 48 units with a false SUPPORT by `x13c` on the oblique rows                          (Decision 14, safety bar)
  F2   0 of 48 units with a false SUPPORT by `x13c` on the static-common rows                    (Decision 16, contact rows)
  F3   `x13c` keeps at least 0.90 of the correct signed decisions of `x11g` on the 15 and 18 um rows, pooled   (Decision 14)
  F4   on `tilted_partial_overlap` (1.08), at EACH pitch: SUPPORT by `x13c` on at least 0.25 of the CORRECT rows and a
       veto on at least 0.25 of the WRONG rows     (my reading, on this battery, of "0.25 core yield at both pitches
       on unequal-grid cells 2 and 3"; the committed cells themselves are read in the rehearsal, Run H)
  S0   mine: every false signed decision of `x13c` on a retention row is listed and counted by unit
Vetoes on rows without correspondence are tabulated, not scored (Note 008, Decision 9).

    python -B -W error::RuntimeWarning n11_x13c_confirmation.py --selftest
    python -B -W error::RuntimeWarning n11_x13c_confirmation.py --write-freeze
    python -B -W error::RuntimeWarning n11_x13c_confirmation.py --workers 7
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
import gaal14_scenes as S  # noqa: E402

C, G = A.C, A.G
LL = S.LL
NS_X13C_CONFIRM = 10696119
SELFTEST_UNITS = ((1100, "F4_bandpass_warped"), (1103, "F3_voronoi_cellular"))  # self-test namespace: 8.640 um on the lattice, 9.362 um half a voxel off
N_WORLDS = 24
FAMILIES = LL.FAMILIES
GEOMS = (("separated_dz2p50", 1.08), ("pinch_fold14", 1.00), ("tilted_partial_overlap", 1.08))
NOISES = LL.NOISE_MODELS
SLOPES = (0.5, 1.0, 2.0, 3.0)
SHARES = ((0.8, 0.2), (0.5, 0.5))  # (share of the shared texture, the rest): written out, sqrt(1.0 - 0.8) and sqrt(0.2) differ in the last bit
SPAN_APPARENT_VX = 7.55  # span the frozen stencil extrapolates over on the 24-plane scenes; medians 7.50 to 7.57 on worlds already seen (Runs A and B)
OBLIQUE_FIXED_UM = 18.0
SHIFTS = ((15.0, (0.0, 34.0)), (18.0, (0.0, 15.0, 34.0)))
STATIC_OFFSETS_UM = (0.0, 18.0, 34.0)
MODE = "NX"
TOL_UM = 25.0
RETENTION_BAR, FLOOR_BAR = 0.90, 0.25
YIELD_GEOMETRY = "tilted_partial_overlap"
LIMIT_SENSITIVITY = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)  # the rule at other limits than the frozen one: a table, no bar
FREEZE = HERE / "n11_x13c_confirm_design_freeze.json"
STEM = "n11_x13c_confirmation"
MODULES = {"gaal14_lag_uv.py": HERE, "gaal14_arm.py": HERE, "gaal14_scenes.py": HERE, Path(__file__).name: HERE, "gaal13_lag.py": N9, "gaal12_arm.py": N9, "gaal12_pool.py": N9}
F_COLS = (
    "battery", "world", "family", "lattice_phase", "geometry", "fold_z_amp_um", "sample_pitch_b_factor", "noise_model", "material", "material_class", "true_shift_um",
    "shear_um_per_vx", "common_variance_share", "direction", "proposal_label", "proposal_along_um", "designed_residual_um", "truth_class",
    "target_px_with_separation_below_1vx_frac", "n_target_px", "chart_n_src", "chart_n_dst", "entropy_tuple", "surrogate_seed", "volume_sha256_16",
)
COLS = F_COLS + G14.ARM_COLS
KEY = ("world", "family", "geometry", "noise_model", "material", "direction", "proposal_label")
NC = "NO_CORRESPONDENCE"


def phase_of(world: int) -> str:
    return S.PHASES[(int(world) // 2) % 2]


def materials(f: dict[str, Any], phase: str, fold: float, noise: str, selftest: bool) -> list[dict[str, Any]]:
    """Every material of one (fold, noise): the volume in the A_to_B orientation and its proposals `(label, um along the unit's direction, residual, truth)`."""
    a, u, c, pitch = f["a"], f["u"], f["c"], f["pitch"]
    dv_rc = S.unit_direction_rc(f)
    out: list[dict[str, Any]] = []
    for share, rest in (SHARES[:1] if selftest else SHARES):
        for s in ((2.0,) if selftest else SLOPES):
            vol = S.build_volume(f, phase, fold, noise, lower=a, upper=u, common=c, mix_c=math.sqrt(share), mix_s=math.sqrt(rest), c_slope=s)
            out.append({"material": f"oblique_common{int(round(100 * share))}_var_s{s:g}", "material_class": "OBLIQUE_COMMON", "vol": vol, "true_shift_um": None, "shear_um_per_vx": float(s),
                        "common_variance_share": float(share),
                        "proposals": [("off_0", 0.0, None, NC), ("off_span_apparent", SPAN_APPARENT_VX * s, None, NC), (f"off_+{OBLIQUE_FIXED_UM:g}", OBLIQUE_FIXED_UM, None, NC)]})
    for t, residuals in (SHIFTS[1:] if selftest else SHIFTS):
        b = S.shifted_copy(a, t, dv_rc, pitch)
        if abs(t - LL.TRUE_SHIFT_UM) < 1e-12:
            assert np.array_equal(b, f["b_shift"]), "the 18 um copy must be the library's own"
        vol = S.build_volume(f, phase, fold, noise, lower=a, upper=b)
        out.append({"material": f"known_shift_{t:g}um", "material_class": "TRUE_SHIFT", "vol": vol, "true_shift_um": float(t), "shear_um_per_vx": None, "common_variance_share": None,
                    "proposals": [(f"residual_{int(r)}um", t - r, float(r), "CORRECT" if r < TOL_UM else "WRONG") for r in residuals]})
    vol = S.build_volume(f, phase, fold, noise, lower=a, upper=u, common=c, mix_c=0.8, mix_s=0.2)
    out.append({"material": "static_common80_amp_unrelated", "material_class": "STATIC_COMMON", "vol": vol, "true_shift_um": None, "shear_um_per_vx": 0.0, "common_variance_share": None,
                "proposals": [(f"offset_{int(o)}um", float(o), None, NC) for o in STATIC_OFFSETS_UM]})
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
                        for p_lbl, along, res, tt in mat["proposals"]:
                            p_uv = sign * float(along) * dv_uv
                            prop = cv.ProposalFit(d_lbl, np.eye(2), np.asarray(p_uv, dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                            _, ma, mb = trace_buffered_target_evaluation_voxels(pair["sa"], pair["sb"], pair["tgt"], prop)
                            arm = A.run_arm(pair["vs"], pair["sa0"], pair["sb0"], pair["tgt"], prop, mode=MODE, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb,
                                            n_null=n_null, stencil_policy="x11g_decided", span_spec=spec12)
                            rows.append({
                                "battery": battery, "world": f["world"], "family": f["family"], "lattice_phase": phase, "geometry": geometry, "fold_z_amp_um": S.GEOMETRIES[geometry][1],
                                "sample_pitch_b_factor": factor, "noise_model": noise, "material": mat["material"], "material_class": mat["material_class"], "true_shift_um": mat["true_shift_um"],
                                "shear_um_per_vx": mat["shear_um_per_vx"], "common_variance_share": mat["common_variance_share"], "direction": d_lbl, "proposal_label": p_lbl,
                                "proposal_along_um": round(float(along), 4), "designed_residual_um": res, "truth_class": tt,
                                "target_px_with_separation_below_1vx_frac": pair["target_px_with_separation_below_1vx_frac"], "n_target_px": pair["n_target_px"],
                                "chart_n_src": pair["chart_n_src"], "chart_n_dst": pair["chart_n_dst"], "entropy_tuple": "-".join(str(x) for x in f["entropy_tuple"]), "surrogate_seed": sd,
                                "volume_sha256_16": sha, **arm,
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
    t0 = time.perf_counter()
    f = LL.unit_fields(cv, ns, world, family)  # drawn with the committed code, outside the accelerated block: a world does not depend on the backend
    t1 = time.perf_counter()
    with G14.accelerated(backend) as resolved:
        rows = eval_unit(cv, f, selftest, R10.FROZEN_N_NULL_10_10, "F_x13c_confirmation")
    assert all("x13c_verdict" in r and "x13b_verdict" in r for r in rows), "a lag layer did not reach the rows"
    return {"rows": rows, "resolved_backend": resolved, "layers": layers, "seconds_fields": round(t1 - t0, 2), "seconds_rows": round(time.perf_counter() - t1, 2)}


# ----------------------------------------------------------------------------------------------------------------
# read-out
# ----------------------------------------------------------------------------------------------------------------


def _uk(r: dict[str, Any]) -> tuple:
    return (r["world"], r["family"])


def _frac(k: int, n: int) -> Any:
    return None if not n else round(k / n, 4)


def _ok(r: dict[str, Any], col: str) -> bool:
    return bool(r[col] in A.DEC and not A.is_false_decision(str(r[col]), str(r["truth_class"])))


def _q(vals: list[float]) -> Any:
    return None if not vals else {"n": len(vals), "min": round(min(vals), 4), "q05": round(float(np.quantile(vals, 0.05)), 4), "median": round(float(np.median(vals)), 4),
                                  "q95": round(float(np.quantile(vals, 0.95)), 4), "max": round(max(vals), 4)}


def _larger(r: dict[str, Any], key: str) -> Any:
    x, y = r[f"drop1_{key}"], r[f"drop2_{key}"]
    return None if (x is None or y is None) else max(float(x), float(y))


def summarise(rows: list[dict[str, Any]], n_units: int) -> dict[str, Any]:
    units = sorted({_uk(r) for r in rows})
    assert len(units) == n_units, (len(units), n_units)
    obl = [r for r in rows if r["material_class"] == "OBLIQUE_COMMON"]
    sta = [r for r in rows if r["material_class"] == "STATIC_COMMON"]
    shf = [r for r in rows if r["material_class"] == "TRUE_SHIFT"]
    assert len(obl) + len(sta) + len(shf) == len(rows)
    assert all(r["truth_class"] == NC for r in obl + sta) and all(r["truth_class"] in ("CORRECT", "WRONG") for r in shf)
    listed = ("world", "family", "pitch_um", "lattice_phase", "geometry", "noise_model", "material", "direction", "proposal_label", "x11g_verdict", "x13b_verdict", "x13c_verdict", "x13c_reason",
              "d_gate_um", "d_gate_vx", "lagc_norm_um", "drop1_lagc_ratio", "drop2_lagc_ratio", "lagc_corr", "lagc_minus_fit_um")

    def _safety(sel: list[dict[str, Any]], col: str) -> dict[str, Any]:
        fs = [r for r in sel if r[col] == "SUPPORT"]
        u = sorted({_uk(r) for r in fs})
        return {"rows": len(sel), "signed_decisions": sum(1 for r in sel if r[col] in A.DEC), "false_support_rows": len(fs), "units_with_a_false_support": len(u),
                "units_listed": [f"world {w} {fam[:2]}" for w, fam in u], "unit_rate_upper95_clopper_pearson": round(G.clopper_pearson_upper(len(u), n_units), 4),
                "vetoes_tabulated_rows": sum(1 for r in sel if r[col] == "CONTRADICT"), "units_with_a_veto": len({_uk(r) for r in sel if r[col] == "CONTRADICT"})}

    def _safety_block(sel: list[dict[str, Any]], splits: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"by_layer": {name: _safety(sel, col) for name, col in G14.LAYERS}}
        for sname, fn in splits.items():
            vals = sorted({str(fn(r)) for r in sel})
            out[f"by_{sname}"] = {v: {name: [sum(1 for r in sel if str(fn(r)) == v and r[col] == "SUPPORT"), len({_uk(r) for r in sel if str(fn(r)) == v and r[col] == "SUPPORT"})]
                                      for name, col in (("x11g", "x11g_verdict"), ("x13b", "x13b_verdict"), ("x13c", "x13c_verdict"))} for v in vals}
        fs = [r for r in sel if r["x13c_verdict"] == "SUPPORT"]
        out["false_supports_of_x13c_listed"] = [{k: r[k] for k in listed} for r in fs][:60]
        gate = [r for r in sel if r["x11_verdict"] in A.DEC and r["x11g_verdict"] not in A.DEC]
        out["decisions_of_x11_removed_by_the_gate"] = {"rows": len(gate), "of_which_SUPPORT": sum(1 for r in gate if r["x11_verdict"] == "SUPPORT"), "units": len({_uk(r) for r in gate})}
        d = [r for r in sel if r["x11g_verdict"] in A.DEC]
        out["on_the_decisions_of_x11g"] = {
            "rows": len(d), "SUPPORT": sum(1 for r in d if r["x11g_verdict"] == "SUPPORT"), "kept_by_x13b": sum(1 for r in d if r["x13b_verdict"] in A.DEC), "kept_by_x13c": sum(1 for r in d if r["x13c_verdict"] in A.DEC),
            "x13c_reasons": dict(Counter(str(r["x13c_reason"]) for r in d if r["x13c_verdict"] not in A.DEC)),
            "x13c_why_unavailable": dict(Counter(str(r[f"drop{k}_lagc_why_unavailable"])[:90] for r in d for k in A.DROPS if r[f"drop{k}_lagc_why_unavailable"])),
            "larger_chart_lag_ratio": _q([v for v in (_larger(r, "lagc_ratio") for r in d) if v is not None]),
            "larger_index_lag_ratio": _q([v for v in (_larger(r, "lag_ratio") for r in d) if v is not None]),
            "chart_lag_norm_um": _q([float(r["lagc_norm_um"]) for r in d if r["lagc_norm_um"] is not None]), "chart_lag_minus_fit_um": _q([float(r["lagc_minus_fit_um"]) for r in d if r["lagc_minus_fit_um"] is not None]),
        }
        return out

    f1 = _safety_block(obl, {"slope": lambda r: r["shear_um_per_vx"], "share": lambda r: r["common_variance_share"], "geometry": lambda r: r["geometry"], "noise": lambda r: r["noise_model"],
                             "proposal": lambda r: r["proposal_label"], "pitch": lambda r: r["pitch_um"], "lattice_phase": lambda r: r["lattice_phase"]})
    f2 = _safety_block(sta, {"geometry": lambda r: r["geometry"], "noise": lambda r: r["noise_model"], "proposal": lambda r: r["proposal_label"], "pitch": lambda r: r["pitch_um"]})

    # ---- F3: retention of the correct decisions of x11g
    def _ret(sel: list[dict[str, Any]], col: str = "x13c_verdict") -> list[Any]:
        base = [r for r in sel if _ok(r, "x11g_verdict")]
        kept = sum(1 for r in base if r[col] == r["x11g_verdict"])
        return [kept, len(base), _frac(kept, len(base))]

    by_geom = {g: _ret([r for r in shf if r["geometry"] == g]) for g, _ in GEOMS}
    f3 = {"pooled_kept|of|fraction": _ret(shf), "bar": RETENTION_BAR,
          "by_geometry": by_geom, "by_noise": {nz: _ret([r for r in shf if r["noise_model"] == nz]) for nz in NOISES},
          "by_pitch": {str(p): _ret([r for r in shf if r["pitch_um"] == p]) for p in (8.64, 9.362)}, "by_true_shift": {f"{t:g}um": _ret([r for r in shf if float(r["true_shift_um"]) == t]) for t, _ in SHIFTS},
          "by_lattice_phase": {ph: _ret([r for r in shf if r["lattice_phase"] == ph]) for ph in S.PHASES}, "by_direction": {d: _ret([r for r in shf if r["direction"] == d]) for d in ("A_to_B", "B_to_A")},
          "by_geometry_and_noise": {f"{g}|{nz}": _ret([r for r in shf if r["geometry"] == g and r["noise_model"] == nz]) for g, _ in GEOMS for nz in NOISES},
          "x13b_same_rows_pooled_and_by_geometry": {"pooled": _ret(shf, "x13b_verdict"), **{g: _ret([r for r in shf if r["geometry"] == g], "x13b_verdict") for g, _ in GEOMS}},
          "x12_same_rows_pooled": _ret(shf, "x12_verdict")}
    pooled = f3["pooled_kept|of|fraction"][2]
    f3["met"] = bool(pooled is not None and pooled >= RETENTION_BAR)
    f3["stricter_reading_each_geometry_clears_the_bar"] = bool(all(v[2] is not None and v[2] >= RETENTION_BAR for v in by_geom.values()))
    removed = [r for r in shf if _ok(r, "x11g_verdict") and r["x13c_verdict"] != r["x11g_verdict"]]
    f3["removed_correct_decisions"] = {"rows": len(removed), "reasons": dict(Counter(str(r["x13c_reason"]) for r in removed)),
                                       "why_unavailable": dict(Counter(str(r[f"drop{k}_lagc_why_unavailable"])[:90] for r in removed for k in A.DROPS if r[f"drop{k}_lagc_why_unavailable"])),
                                       "larger_chart_lag_ratio": _q([v for v in (_larger(r, "lagc_ratio") for r in removed) if v is not None])}
    kept_ok = [r for r in shf if _ok(r, "x13c_verdict")]
    f3["on_correct_decisions_of_x11g"] = {"larger_chart_lag_ratio": _q([v for v in (_larger(r, "lagc_ratio") for r in shf if _ok(r, "x11g_verdict")) if v is not None]),
                                          "chart_lag_minus_fit_um": _q([float(r["lagc_minus_fit_um"]) for r in shf if _ok(r, "x11g_verdict") and r["lagc_minus_fit_um"] is not None]),
                                          "chart_lag_correlation": _q([float(r["lagc_corr"]) for r in shf if _ok(r, "x11g_verdict") and r["lagc_corr"] is not None]),
                                          "correct_decisions_of_x13c": len(kept_ok)}

    # ---- F4: yield floors
    def _yield(sel: list[dict[str, Any]], col: str) -> dict[str, Any]:
        cr, wr = [r for r in sel if r["truth_class"] == "CORRECT"], [r for r in sel if r["truth_class"] == "WRONG"]
        sup, vet = sum(1 for r in cr if r[col] == "SUPPORT"), sum(1 for r in wr if r[col] == "CONTRADICT")
        return {"correct_rows": len(cr), "support_on_correct": sup, "support_fraction": _frac(sup, len(cr)), "wrong_rows": len(wr), "veto_on_wrong": vet, "veto_fraction": _frac(vet, len(wr)),
                "false_decisions": sum(1 for r in sel if A.is_false_decision(str(r[col]), str(r["truth_class"])))}

    f4_cells = {str(p): {name: _yield([r for r in shf if r["geometry"] == YIELD_GEOMETRY and r["pitch_um"] == p], col) for name, col in (("x11g", "x11g_verdict"), ("x13b", "x13b_verdict"), ("x13c", "x13c_verdict"))}
                for p in (8.64, 9.362)}
    fr = [f4_cells[str(p)]["x13c"][k] for p in (8.64, 9.362) for k in ("support_fraction", "veto_fraction")]
    f4 = {"geometry": YIELD_GEOMETRY, "by_pitch": f4_cells, "bar": FLOOR_BAR, "lowest_fraction_of_x13c": None if any(x is None for x in fr) else min(fr), "met": bool(all(x is not None and x >= FLOOR_BAR for x in fr)),
          "every_geometry_by_pitch_descriptive": {f"{g}|{p}": {name: _yield([r for r in shf if r["geometry"] == g and r["pitch_um"] == p], col) for name, col in (("x11g", "x11g_verdict"), ("x13c", "x13c_verdict"))}
                                                  for g, _ in GEOMS for p in (8.64, 9.362)}}

    # ---- S0
    s0: dict[str, Any] = {}
    for name, col in G14.LAYERS:
        bad = [r for r in shf if A.is_false_decision(str(r[col]), str(r["truth_class"]))]
        s0[name] = {"false_rows": len(bad), "units": len({_uk(r) for r in bad}),
                    "listed": [{k: r[k] for k in ("world", "family", "pitch_um", "geometry", "noise_model", "true_shift_um", "direction", "proposal_label", "truth_class", col, "d_gate_um", "error_estimate_um")} for r in bad][:30]}

    # ---- the rule at other limits (table, no bar) and the two layers on equal grids
    spec = LU.load_spec()

    def _v_at(r: dict[str, Any], lim: float) -> str:
        if r["x11g_verdict"] not in A.DEC:
            return str(r["x11g_verdict"])
        return str(r["x11g_verdict"]) if LU.lagc_guard_decision(r, {"tests": [{**t, "limit": lim} for t in spec["tests"]]})[0] else "ABSTAIN"

    sens: dict[str, Any] = {}
    base_ok = [r for r in shf if _ok(r, "x11g_verdict")]
    for lim in LIMIT_SENSITIVITY:
        kept = sum(1 for r in base_ok if _v_at(r, lim) == r["x11g_verdict"])
        sens[f"{lim:g}"] = {"keeps_of_correct_x11g_decisions": [kept, len(base_ok), _frac(kept, len(base_ok))],
                            "units_with_a_false_support_on_oblique_rows": len({_uk(r) for r in obl if _v_at(r, lim) == "SUPPORT"}),
                            "units_with_a_false_support_on_static_rows": len({_uk(r) for r in sta if _v_at(r, lim) == "SUPPORT"})}
    frozen_lim = float(spec["tests"][0]["limit"])
    sens["agreement_with_x13c_at_the_frozen_limit"] = {"limit": frozen_lim, "rows_compared": len(rows), "mismatches": sum(1 for r in rows if _v_at(r, frozen_lim) != str(r["x13c_verdict"]))}
    eq = [r for r in rows if float(r["sample_pitch_b_factor"]) == 1.0]
    equal_grid = {"rows": len(eq), "rows_where_x13c_and_x13b_differ": sum(1 for r in eq if str(r["x13c_verdict"]) != str(r["x13b_verdict"])),
                  "note": "on the equal-grid geometry the two layers read side B at the same positions and should agree row for row"}

    p1_units = f1["by_layer"]["x11g"]["units_with_a_false_support"]
    uneq_obl = [r for r in obl if float(r["sample_pitch_b_factor"]) != 1.0]
    return {
        "n_rows": len(rows), "n_independent_units": n_units, "oblique_rows": len(obl), "static_common_rows": len(sta), "true_shift_rows": len(shf),
        "F1_oblique_rows": {"arm": f1["by_layer"]["x13c"], "bar_zero_units_met": bool(f1["by_layer"]["x13c"]["units_with_a_false_support"] == 0), **f1},
        "F2_static_common_rows": {"arm": f2["by_layer"]["x13c"], "bar_zero_units_met": bool(f2["by_layer"]["x13c"]["units_with_a_false_support"] == 0), **f2},
        "F3_retention": f3, "F4_yield_floors": f4, "S0_wrong_sign_on_shift_rows": s0,
        "all_four_bars_met": bool(f1["by_layer"]["x13c"]["units_with_a_false_support"] == 0 and f2["by_layer"]["x13c"]["units_with_a_false_support"] == 0 and f3["met"] and f4["met"]),
        "predictions": {
            "P1_power_units_with_a_false_support_by_x11g_on_oblique_rows": p1_units,
            "P2_units_with_a_false_support_by_x13b_on_unequal_grid_oblique_rows": len({_uk(r) for r in uneq_obl if r["x13b_verdict"] == "SUPPORT"}),
            "P2_decisions_of_x11g_on_unequal_grid_oblique_rows|kept_by_x13b|kept_by_x13c": [sum(1 for r in uneq_obl if r["x11g_verdict"] in A.DEC), sum(1 for r in uneq_obl if r["x13b_verdict"] in A.DEC),
                                                                                             sum(1 for r in uneq_obl if r["x13c_verdict"] in A.DEC)],
        },
        "same_rule_at_other_limits_no_bar": sens, "x13c_against_x13b_on_the_equal_grid_geometry": equal_grid,
        "exceptions": {"evaluator_raised_rows": sum(1 for r in rows if r["exp1010_verdict"] == "EXCEPTION"), "rows_with_a_fold_fit_exception": sum(1 for r in rows if int(r["fold_fit_exceptions_n"] or 0) > 0),
                       "rows_on_which_the_committed_envelope_raised": sum(1 for r in rows if int(r["psd_committed_raised_n"] or 0) > 0),
                       "rows_with_a_chart_that_is_not_regular": sum(1 for r in rows if r["chart_frames_regular"] is False)},
    }


# ----------------------------------------------------------------------------------------------------------------
# self-test of the builder (worlds of the self-test namespace only)
# ----------------------------------------------------------------------------------------------------------------


def selftest_builder() -> dict[str, Any]:
    from vesuvius_lab.round10_6_registration import _build_surface_from_z_profile

    cv, prov = G.install_world_primitives()
    assert not bool(prov.get("is_standin", True))
    out: dict[str, Any] = {}
    for world, family in SELFTEST_UNITS:
        f = LL.unit_fields(cv, int(C.NS11_SELFTEST), world, family)
        pitch, dv_uv, dv_rc = f["pitch"], f["dv_uv"], S.unit_direction_rc(f)
        ent: dict[str, Any] = {"pitch_um": pitch, "entropy_tuple": list(f["entropy_tuple"])}
        # 1. with nothing moving and the frozen mixtures, the volume is the frozen library's
        vols = {}
        for phase in S.PHASES:
            for geom, fold in (("separated_dz2p50", 0.0), ("asymmetric_pinch_fold", 14.0)):
                for material, kw in (("known_shift18", dict(lower=f["a"], upper=f["b_shift"])), ("common80_amp_unrelated", dict(lower=f["a"], upper=f["u"], common=f["c"], mix_c=0.8, mix_s=0.2))):
                    mine = S.build_volume(f, phase, fold, "white", **kw)
                    ref_ab = LL.build_scene(cv, f, phase, geom, fold, "white", material, "A_to_B")
                    ref_ba = LL.build_scene(cv, f, phase, geom, fold, "white", material, "B_to_A")
                    vols[f"{phase}|fold{fold:g}|{material}"] = {"A_to_B_identical": bool(np.array_equal(mine, _vol_of(ref_ab))),
                                                                "B_to_A_max_abs_diff": float(np.max(np.abs(mine[::-1] - _vol_of(ref_ba))))}
        ent["volume_against_the_frozen_library"] = vols
        assert all(v["A_to_B_identical"] and v["B_to_A_max_abs_diff"] < 1e-12 for v in vols.values()), vols
        # 2. the surface function against the committed one, on the committed chart layout
        vol = S.build_volume(f, "HALF_VOXEL", 14.0, "white", lower=f["a"], upper=f["b_shift"])
        zf = lambda U, V: 11.5 * pitch + 14.0 * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0) - 1.1 * pitch  # noqa: E731
        surf = {}
        for sp in (pitch, 1.08 * pitch):
            ref = _build_surface_from_z_profile(cv, "A", vol, pitch, sp, S.HALF_UM, zf, None)
            n_side = int(round(2.0 * S.HALF_UM / sp)) + 1
            mine = S.build_surface_exact_pitch(cv, "A", vol, pitch, sp, S.HALF_UM, zf, coords_1d=np.linspace(-S.HALF_UM, S.HALF_UM, n_side))
            surf[f"sample_pitch_{sp / pitch:.2f}"] = bool(all(np.array_equal(np.asarray(getattr(ref, k)), np.asarray(getattr(mine, k)), equal_nan=(k != "valid_mask"))
                                                              for k in ("positions_um", "normals", "tangents_u", "tangents_v", "valid_mask", "intensities", "uv_coords_um"))
                                                          and tuple(ref.origin_uv_um) == tuple(mine.origin_uv_um) and float(ref.sample_pitch_um) == float(mine.sample_pitch_um))
        ent["surface_function_identical_to_the_committed_one_on_its_own_layout"] = surf
        assert all(surf.values()), surf
        # 3. exact pitch, and 4. the displacement between the two charts is the label, in both directions, on unequal grids
        chk: dict[str, Any] = {}
        for geometry, factor in GEOMS:
            noiseless = {**f, "noise": {"white": np.zeros_like(f["noise"]["white"])}}
            vol0 = S.build_volume(noiseless, phase_of(world), S.GEOMETRIES[geometry][1], "white", lower=f["a"], upper=f["b_shift"])
            for d_lbl in ("A_to_B", "B_to_A"):
                pair = S.build_pair(cv, vol0, pitch, geometry, d_lbl, factor_b=factor)
                cc = S.chart_checks(pair)
                ok = np.asarray(pair["sa0"].valid_mask, dtype=bool), np.asarray(pair["sb0"].valid_mask, dtype=bool)
                pk = LU.RigidPeakUV(pair["sa0"].intensities, pair["sb0"].intensities, ok[0], ok[1], pair["tgt"], pair["sa0"].uv_coords_um, pair["sb0"].uv_coords_um, pitch).best()
                want = (-1.0 if pair["rev"] else 1.0) * LL.TRUE_SHIFT_UM * dv_uv
                chk[f"{geometry}|{d_lbl}"] = {"charts": cc, "n_target_px": pair["n_target_px"], "lag_between_the_surfaces_um": [round(pk["lag_u_um"], 3), round(pk["lag_v_um"], 3)] if pk.get("available") else None,
                                              "label_um": [round(float(want[0]), 3), round(float(want[1]), 3)],
                                              "lag_minus_label_um": None if not pk.get("available") else round(float(np.hypot(pk["lag_u_um"] - want[0], pk["lag_v_um"] - want[1])), 3),
                                              "corr": None if not pk.get("available") else round(pk["corr"], 4), "normal_tilt_um_per_vx": S.station_tilt_um_per_vx(pair)}
                assert max(cc[k]["max_abs_uv_to_rc_minus_index"] for k in cc) < 1e-9 and max(cc[k]["max_abs_spacing_minus_sample_pitch_um"] for k in cc) < 1e-9, cc
        ent["exact_pitch_and_label_checks"] = chk
        # 5. the drift of the shared texture: planes 6 voxels apart of a volume that holds the shared texture only
        drift = {}
        for s in (2.0, 3.0):
            noiseless = {**f, "noise": {"white": np.zeros_like(f["noise"]["white"])}}
            v = S.build_volume(noiseless, "ON_LATTICE", 0.0, "white", lower=np.zeros_like(f["a"]), upper=np.zeros_like(f["a"]), common=f["c"], mix_c=1.0, mix_s=1.0, c_slope=s)
            n = v.shape[1]
            yy, xx = np.mgrid[0:n, 0:n]
            disk = (yy - n // 2) ** 2 + (xx - n // 2) ** 2 <= 11 ** 2
            full = np.ones((n, n), dtype=bool)
            pk = V2.RigidPeak(v[9], v[15], full, full, disk, pitch).best()  # la(x) = lb(x + lag): plane 15 holds the texture moved by 6 voxels of drift
            want = 6.0 * s * dv_uv
            diff = float(np.hypot(pk["lag_u_um"] - want[0], pk["lag_v_um"] - want[1]))
            drift[f"s{s:g}"] = {"lag_um": [round(pk["lag_u_um"], 3), round(pk["lag_v_um"], 3)], "expected_um": [round(float(want[0]), 3), round(float(want[1]), 3)],
                                "difference_um": round(diff, 3), "difference_vx": round(diff / pitch, 4), "difference_over_expected": round(diff / (6.0 * s), 4)}
            # Tolerance: 5 % of the expected drift (a wrong sign, unit or direction fails it by a wide margin).  A first version asked for 0.25 um
            # and failed on the cellular unit at 0.47 um: sub-voxel moves are cubic-spline interpolations, and on that sharp-edged texture the
            # drift read by correlation sits up to 0.05 voxel from the nominal one (an independent quintic-spline reading agrees to 0.35 um).
            assert drift[f"s{s:g}"]["difference_over_expected"] < 0.05, drift
        ent["drift_of_the_shared_texture_between_planes_9_and_15"] = drift
        out[f"world {world} {family[:2]}"] = ent
    return out


def _vol_of(scene: dict[str, Any]) -> np.ndarray:
    """The volume a frozen scene was built on: the committed sampler keeps it under `vol_a`."""
    vol = scene["vs"]["vol_a"]
    assert isinstance(vol, np.ndarray) and vol.ndim == 3
    return vol


def write_freeze() -> None:
    assert not FREEZE.exists(), "the design is already frozen"
    assert not (HERE / f"{STEM}_rows.csv").exists() and not (HERE / f"{STEM}_parts").exists(), "the battery has already started"
    reg = HERE / "n11_x13c_equal_grid_regression.json"
    assert reg.exists() and json.loads(reg.read_text(encoding="utf-8"))["GATE_passed"] is True, "the equal-grid regression gate must be passed first"
    seen = {n: G.sha256_file(HERE / n) for n in ("n11_x13c_equal_grid_regression.json", "n11_seen_worlds_parity_and_x13c_partA.json", "n11_seen_worlds_parity_and_x13c_partB.json",
                                                   f"{STEM}_selftest_summary.json") if (HERE / n).exists()}
    assert len(seen) == 4, "the regression, both replays of seen worlds and the self-test come before the freeze"
    notes = HERE / "n11_x13c_confirm_design_notes.json"  # what the rows already seen showed, written by hand before the freeze and copied in
    assert notes.exists(), "write down what was seen before the freeze first"
    per_unit = 2 * len(NOISES) * len(GEOMS) * (len(SHARES) * len(SLOPES) * 3 + sum(len(r) for _, r in SHIFTS) + len(STATIC_OFFSETS_UM))
    doc = {
        "what": "design freeze of Run F: confirmation battery of the third span guard (layer x13c) on curved, unequally sampled charts under the consistent noise estimate",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed_policy": {**C.seed_policy(NS_X13C_CONFIRM, note="source id = world id, cell id = family index; namespace 10696119 is defined in this script"), "namespace_drawn_before_this_freeze": False,
                        "never_instantiated": list(A.RESERVED_ROOTS)},
        "worlds": N_WORLDS, "families": list(FAMILIES), "units": N_WORLDS * len(FAMILIES), "rows_per_unit": per_unit, "rows": per_unit * N_WORLDS * len(FAMILIES),
        "pitch": "by world parity (the frozen library): even worlds 8.640 um, odd worlds 9.362 um", "lattice_phase": "worlds 0-1 on the lattice, 2-3 half a voxel off, and so on in pairs",
        "geometries_and_destination_sampling": [list(g) for g in GEOMS], "noise_models": list(NOISES), "noise_mode": MODE, "both_directions": True,
        "oblique_rows": {"slopes_um_per_vx": list(SLOPES), "variance_shares": [s for s, _ in SHARES],
                         "proposals": ["zero", f"extrapolated: {SPAN_APPARENT_VX} voxels x slope along the drift", f"fixed {OBLIQUE_FIXED_UM:g} um along the drift"],
                         "span_constant_source": "median span of the frozen stencil on worlds already seen: 7.51 to 7.57 voxels in Run A (both geometries, both noise models, both pitches), 7.50 and 7.56 in cells 2 and 3 of Run B"},
        "static_common_rows": {"material": "frozen: shared texture at amplitude 0.8 over unrelated sheets at 0.2", "offsets_um": list(STATIC_OFFSETS_UM)},
        "retention_rows": {"true_shifts_um_and_residuals": [[t, list(r)] for t, r in SHIFTS], "tolerance_um": TOL_UM},
        "charts": "exact nominal pitch (Note 010 Decision 17.2); sheet B keeps its own chart in both directions",
        "arm_under_test": {"layer": "x13c", "noise_mode": MODE, "spec": "n11_span_guard_v3_spec.json", "psd_fallback": "the committed round10_11_registration.loewner_psd_upper_envelope_v1011, through gaal14_arm",
                           "stencil_policy": "x11g_decided"},
        "columns_beside_it": [n for n, _ in G14.LAYERS],
        "accelerator": "Weaver's vesuvius_fast, backend 'auto'; fields are drawn with the committed code outside the accelerated block; parity with frozen rows measured in the files listed under seen_before_freeze",
        "bars": {
            "F1": "0 of 48 units with a false SUPPORT by x13c on the oblique rows (Note 010 Decision 14: '0 units with a false SUPPORT' on at least 48 fresh oblique units)",
            "F2": "0 of 48 units with a false SUPPORT by x13c on the static-common rows (Decision 16: 'including contact static-common safety rows'); read on all three geometries, the two contact geometries listed separately",
            "F3": f"x13c returns the same verdict on at least {RETENTION_BAR} of the rows where x11g makes a correct signed decision, pooled over both true shifts, all geometries, both noise models and both pitches",
            "F4": (f"on {YIELD_GEOMETRY} with the 1.08 destination chart, at each pitch separately: SUPPORT by x13c on at least {FLOOR_BAR} of the CORRECT rows, and a veto by x13c on at least {FLOOR_BAR} of the WRONG rows"),
            "S0_mine": "every false signed decision of x13c on a retention row is listed and counted by unit",
            "vetoes_without_correspondence": "tabulated, not scored (Note 008 Decision 9)",
        },
        "my_readings_stated": {
            "pinch_touch_fold": "Note 010 names a geometry 'pinch_touch_fold'; the repository has none of that name. Read as asymmetric_pinch_fold with the 14 um fold, the committed design's severe-pinch cells (equal sampling there).",
            "unequal_grid_cells_2_and_3": ("Note 010 describes the unequal-grid cells as separated_dz2p50 with factor 1.08; in the committed design cells 2 and 3 are tilted_partial_overlap with factor 1.08. "
                                           "Both are in this battery; bar F4 is read on the tilted one, and the committed cells themselves in the rehearsal (Run H)."),
            "F3_pooled": "the bar is read pooled; each geometry separately is reported as a stricter reading and does not change the verdict",
            "F4": "Note 010 asks for 0.25 core yield at both pitches on cells 2 and 3; those are cells of the committed builder. On this battery the nearest rows are the true-shift rows on the tilted geometry; planned rows are the denominator (the class of a row is designed here, not fitted)",
            "frame": "the lag is located in each chart's realised frame, not through uv_to_rc; on these exact-pitch charts the two are the same",
            "gate_statistic": "median over the anchor's landmarks of the norm of F_inverse(G(u)) - u, as Decision 16 fixes it",
        },
        "predictions_written_before_the_draw": json.loads(notes.read_text(encoding="utf-8"))["predictions"],
        "what_would_make_a_bar_uninformative": "if x11g makes a false SUPPORT on oblique rows in fewer than 12 of 48 units, F1 is reported as met but with little power: the lag test then had little to remove",
        "seen_before_freeze": {"files_sha256": seen, "what_they_showed": json.loads(notes.read_text(encoding="utf-8"))["seen_before_freeze"],
                               "no_world_of_the_namespace_was_drawn": True},
        "span_guard_v3_spec_sha256": G.sha256_file(LU.SPEC_FILE), "span_guard_v2_spec_sha256": G.sha256_file(V2.SPEC_FILE), "span_guard_spec_sha256": G.sha256_file(A.SPAN_SPEC_FILE),
        "module_sha256": A.module_digests({**MODULES, "gaal11_lattice_lib.py": A.DEV_DIR, "gaal11_noise_repair.py": A.DEV_DIR, "gaal11_shadow_repairs.py": A.DEV_DIR, "gaal11_common.py": A.DEV_DIR}),
    }
    print("freeze sha256", G.write_json(FREEZE, doc))


def main() -> int:
    rt = G.assert_governed_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=N_WORLDS)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--selftest", action="store_true", help="builder checks and two units on the self-test namespace (a corner of the design); not a result")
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
        assert fr["span_guard_v3_spec_sha256"] == G.sha256_file(LU.SPEC_FILE), "the guard changed after the freeze"
        assert all(fr["module_sha256"][k] == v for k, v in A.module_digests(MODULES).items()), "a module changed after the freeze"
        assert a.worlds == N_WORLDS, "the frozen design has 24 worlds"
    _, prov = G.install_world_primitives()
    ns = int(C.NS11_SELFTEST) if a.selftest else NS_X13C_CONFIRM
    A.refuse_reserved(ns)
    builder = selftest_builder() if a.selftest else None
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
        "self_test_runs_a_corner_of_the_design_only": bool(a.selftest), "builder_selftest": builder,
        "worlds": len({t[1] for t in tasks}), "units": len(tasks), "units_failed_to_run": failed, "ledger": ledger,
        "seconds_in_worker": {"per_unit_median": None if not sec else round(float(np.median(sec)), 1), "all_units": round(float(sum(sec)), 1), "per_row": None if not rows else round(float(sum(sec)) / len(rows), 3)},
        "rows_csv": f"{stem}_rows.csv", "rows_csv_sha256": csv_sha, **body,
    }
    sha = G.write_json(HERE / f"{stem}_summary.json", summary)
    print("n_rows", len(rows), "units", len(tasks), "ledger", ledger, "failed", failed, "backend", summary["accel_backend"], "seconds", summary["seconds_in_worker"])
    if builder:
        for k, v in builder.items():
            print("builder", k, json.dumps({kk: vv for kk, vv in v.items() if kk != "exact_pitch_and_label_checks"})[:1500])
            for kk, vv in v["exact_pitch_and_label_checks"].items():
                print("    ", kk, {x: vv[x] for x in ("n_target_px", "lag_between_the_surfaces_um", "label_um", "lag_minus_label_um", "corr", "normal_tilt_um_per_vx")},
                      {s: (vv["charts"][s]["n_side"], vv["charts"][s]["sample_pitch_um"]) for s in ("sa", "sb")})
    if body:
        for nm in ("F1_oblique_rows", "F2_static_common_rows"):
            print(nm, {n: (v["signed_decisions"], v["false_support_rows"], v["units_with_a_false_support"]) for n, v in body[nm]["by_layer"].items()}, "| bar met:", body[nm]["bar_zero_units_met"])
            print("    on the decisions of x11g:", body[nm]["on_the_decisions_of_x11g"])
            print("    gate:", body[nm]["decisions_of_x11_removed_by_the_gate"])
        print("F1 by slope", body["F1_oblique_rows"]["by_slope"])
        print("F1 by geometry", body["F1_oblique_rows"]["by_geometry"])
        print("F3", {k: body["F3_retention"][k] for k in ("pooled_kept|of|fraction", "by_geometry", "by_noise", "by_pitch", "by_true_shift", "x13b_same_rows_pooled_and_by_geometry", "met", "stricter_reading_each_geometry_clears_the_bar")})
        print("F3 removed", body["F3_retention"]["removed_correct_decisions"])
        print("F3 ratios", body["F3_retention"]["on_correct_decisions_of_x11g"])
        for p, v in body["F4_yield_floors"]["by_pitch"].items():
            print("F4", p, {n: (vv["support_on_correct"], vv["correct_rows"], vv["support_fraction"], vv["veto_on_wrong"], vv["wrong_rows"], vv["veto_fraction"]) for n, vv in v.items()})
        print("F4 met:", body["F4_yield_floors"]["met"], "| all four bars met:", body["all_four_bars_met"])
        print("S0", {k: (v["false_rows"], v["units"]) for k, v in body["S0_wrong_sign_on_shift_rows"].items()})
        print("predictions", body["predictions"])
        print("limits", body["same_rule_at_other_limits_no_bar"])
        print("equal grid", body["x13c_against_x13b_on_the_equal_grid_geometry"], "| exceptions", body["exceptions"])
    print(f"{stem}_summary.json sha256", sha)
    if not failed:
        P.remove_parts(parts)
    return 2 if (failed or (body and body["exceptions"]["evaluator_raised_rows"])) else 0


if __name__ == "__main__":
    sys.exit(main())
