"""Flat-world battery builders for Gaal's Round 10.10 review probes (`0.00 CU`, CPU only).

Every world follows the committed `_flat_world_worker_1010` recipe exactly (12 planes, `136 x 136`,
logistic depth mix of width `0.55` vx at mid-plane `5.5`, surfaces `0.85` vx apart, `r = 95 um` disk
target, identical trace / re-observation / evaluation calls) so that only the things under test change:

  block "R"  replication of the committed materials on FRESH worlds (audit root `1069600`);
  block "S"  the common field is made OBLIQUE in depth (laterally sheared by `s` um per voxel plane)
             instead of exactly static along the surface normal;
  block "T"  the true physical shift of the known-shift material is swept (`6 ... 24 um`).

The estimator under test is the untouched committed `evaluate_exp1010_physical_anchor_shadow`.
World primitives come from `gaal_probe_common.install_world_primitives()` (untouched verifier when
present and pinned, otherwise the labelled stand-in whose textures are NEW families, not replicas).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import numpy as np
from scipy import ndimage as ndi

import gaal_probe_common as G

CV, PROV = G.install_world_primitives()

from vesuvius_lab.round10_1_b1_b2 import SYNTH_TRUTH_TOL_UM  # noqa: E402
from vesuvius_lab.round10_5_registration import trace_buffered_target_evaluation_voxels  # noqa: E402
from vesuvius_lab.round10_7_registration import _generate_correlated_3d_noise  # noqa: E402
from vesuvius_lab.round10_8_registration import (  # noqa: E402
    combine_m3_with_m2_veto_v108,
    evaluate_m2_cond_null_v108,
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)
from vesuvius_lab.round10_9_registration import evaluate_exp109b_repaired_geom_shadow  # noqa: E402
from vesuvius_lab.round10_10_registration import FROZEN_N_NULL_10_10, evaluate_exp1010_physical_anchor_shadow  # noqa: E402

NZ, N_XY, MID, DZ = 12, 136, 5.5, 0.85
HALF_EXTENT_UM = 480.0
PITCHES = (8.640, 9.362)
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
SHEAR_SLOPES_UM_PER_VX = (0.0, 3.0, 6.0, 10.0, 15.0, 21.2)
TRUE_SHIFTS_UM = (6.0, 9.0, 12.0, 15.0, 18.0, 24.0)
RESIDUALS_UM = (0.0, 9.0, 16.0, 23.0, 27.0, 34.0)
BLOCK_NS = {"R": G.NS_OOS_REPLICATION, "S": G.NS_SHEARED_COMMON, "T": G.NS_SHIFT_SWEEP}

_SCALAR = (str, int, float, bool, type(None))


def grid_centre_offset_um(pitch: float, half: float = HALF_EXTENT_UM) -> float:
    """Per-axis chart offset (um) at the chart centre caused by converting chart um -> grid index with
    the NOMINAL pitch while the chart was laid out with `linspace(-half, half, round(2*half/pitch)+1)`."""
    n_side = int(round(2.0 * half / pitch)) + 1
    sp_act = 2.0 * half / (n_side - 1)
    return half * (sp_act / pitch - 1.0)


def _texture(rng: np.random.Generator, family: str, pitch: float) -> np.ndarray:
    return CV._generate_2d_texture_field(rng, family, N_XY, N_XY, pitch, fiber_angle_rad=float(rng.uniform(0, math.pi)))


def build_world(block: str, world: int, family: str) -> dict[str, Any]:
    pitch = PITCHES[world % 2]
    rng = G.spawn_gaal_rngs(BLOCK_NS[block], source_id=world, cell_id=FAMILIES.index(family))
    a = _texture(rng["texture"], family, pitch)
    b = _texture(rng["texture"], family, pitch)
    c_tex = _texture(rng["texture"], family, pitch)
    e = rng["noise_1"].normal(0.0, 0.45, size=(NZ, N_XY, N_XY))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)  # (row, col)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)  # (u, v)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(NZ) - MID) / 0.55)))[:, None, None]
    mix_ab = (1.0 - p_z) * a + p_z * b
    cases: list[dict[str, Any]] = []

    def _add(mat: str, cls: str, vol: np.ndarray, off_lbl: str, prop_uv_ab: np.ndarray, true_shift_ab: float | None, extra: dict[str, Any]) -> None:
        cases.append({"material": mat, "material_class": cls, "vol": vol, "offset_label": off_lbl, "prop_uv_ab": np.asarray(prop_uv_ab, dtype=np.float64), "true_shift_ab_um": true_shift_ab, **extra})

    if block == "R":
        t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
        e_corr = _generate_correlated_3d_noise((NZ, N_XY, N_XY), sigma_vx=1.6, std=0.55, rng=rng["noise_2"])
        mats = [
            ("common80_var_unrel_w0.55", "NO_CORRESPONDENCE", math.sqrt(0.8) * c_tex + math.sqrt(0.2) * mix_ab + e, None),
            ("common80_amp_unrel_w0.55", "NO_CORRESPONDENCE", 0.8 * c_tex + 0.2 * mix_ab + e, None),
            ("corr_noise_common80_var_unrel", "NO_CORRESPONDENCE", math.sqrt(0.8) * c_tex + math.sqrt(0.2) * mix_ab + e_corr, None),
            ("disjoint_unrelated_w0.55", "NO_CORRESPONDENCE", mix_ab + e, None),
            ("known_shift_valid18_w0.55", "SHIFTED", (1.0 - p_z) * a + p_z * t18 + e, 18.0),
        ]
        base = [("off_0", np.zeros(2)), ("off_+1pitch_x", np.array([pitch, 0.0])), ("off_-1pitch_x", np.array([-pitch, 0.0]))]
        for mag in (12.5, 18.0, 23.0, 25.0, 27.0, 34.0):
            base.append((f"off_+{mag:g}", mag * dv_uv))
            base.append((f"off_-{mag:g}", -mag * dv_uv))
        extra18 = [("off_-16", -16.0 * dv_uv), ("off_-5_res23", -5.0 * dv_uv), ("off_-7_res25", -7.0 * dv_uv), ("off_-9_res27", -9.0 * dv_uv)]
        for mat, cls, vol, ts in mats:
            for off_lbl, p in base + (extra18 if ts is not None else []):
                _add(mat, cls, vol, off_lbl, p, ts, {})
    elif block == "S":
        zc = np.arange(NZ, dtype=np.float64) - MID
        for s in SHEAR_SLOPES_UM_PER_VX:
            c_sh = np.stack([ndi.shift(c_tex, (zc[k] * s / pitch) * dv, order=3, mode="reflect") for k in range(NZ)], axis=0)
            surf_shift = DZ * s  # apparent lateral displacement of the oblique structure between the two surfaces
            mats = [
                (f"oblique_common80_var_s{s:g}", "NO_CORRESPONDENCE", math.sqrt(0.8) * c_sh + math.sqrt(0.2) * mix_ab + e),
                (f"oblique_single_structure_s{s:g}", "OBLIQUE_SAME_STRUCTURE", c_sh + e),
            ]
            offs = [("off_0", np.zeros(2))]
            if s > 0:
                offs.append(("off_surface_apparent", surf_shift * dv_uv))
            for mag in (18.0, 34.0):
                offs.append((f"off_+{mag:g}", mag * dv_uv))
                offs.append((f"off_-{mag:g}", -mag * dv_uv))
            for mat, cls, vol in mats:
                for off_lbl, p in offs:
                    _add(mat, cls, vol, off_lbl, p, None, {"shear_um_per_vx": float(s), "surface_apparent_shift_um": float(surf_shift)})
    elif block == "T":
        for t in TRUE_SHIFTS_UM:
            ts_tex = ndi.shift(a, (t / pitch) * dv, order=3, mode="reflect")
            vol = (1.0 - p_z) * a + p_z * ts_tex + e
            for res in RESIDUALS_UM:
                _add(f"known_shift_valid{t:g}_w0.55", "SHIFTED", vol, f"res_{res:g}", (t - res) * dv_uv, float(t), {"designed_residual_um": float(res)})
    else:
        raise ValueError(block)
    return {
        "block": block,
        "world": int(world),
        "family": family,
        "pitch": float(pitch),
        "dv_uv": dv_uv,
        "entropy_tuple": rng["entropy_tuple"],
        "surrogate_seed": int(rng["surrogate_seed_int"]),
        "cases": cases,
    }


def _slim(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in rec.items() if isinstance(v, _SCALAR)}
    for k in ("physical_anchor_audit", "ray_filter_telemetry", "w_admissible_all", "blocking_flags"):
        v = rec.get(k)
        if isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if isinstance(vv, _SCALAR)}
        elif isinstance(v, (list, tuple)) and len(v) <= 24 and all(isinstance(x, _SCALAR) for x in v):
            out[k] = list(v)
    return out


def run_world(args: tuple[str, int, str, int, Sequence[str]]) -> list[dict[str, Any]]:
    """Evaluate one (block, world, family) across all its cases and both directions."""
    block, world, family, n_null, arms = args
    w = build_world(block, world, family)
    pitch, dv_uv, sd = w["pitch"], w["dv_uv"], w["surrogate_seed"]
    c_off = grid_centre_offset_um(pitch)
    rows: list[dict[str, Any]] = []
    vol_sha: dict[int, str] = {}
    for cs in w["cases"]:
        vol = cs["vol"]
        if id(vol) not in vol_sha:
            vol_sha[id(vol)] = hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()
        for d_lbl in ("A_to_B", "B_to_A"):
            rev = d_lbl == "B_to_A"
            vy_d = vol[::-1].copy() if rev else vol
            p_uv = (-cs["prop_uv_ab"]) if rev else cs["prop_uv_ab"]
            err_u, err_grid, tt = None, None, cs["material_class"]
            if cs["true_shift_ab_um"] is not None:
                true_shift_uv = (-cs["true_shift_ab_um"] if rev else cs["true_shift_ab_um"]) * dv_uv
                res_vec = true_shift_uv - p_uv
                err_u = round(float(np.linalg.norm(res_vec)), 6)
                # residual the estimator can actually see once the chart's nominal-pitch index conversion is applied
                err_grid = round(float(np.linalg.norm(res_vec - c_off * np.ones(2))), 6)
                if abs(err_u - SYNTH_TRUTH_TOL_UM) <= 1e-4:
                    tt = "EXACT_BOUNDARY_25UM"
                else:
                    tt = "CORRECT" if err_u < SYNTH_TRUTH_TOL_UM else "WRONG"
            prop_d = CV.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            sa = CV._build_surface_grid("A", vy_d, pitch, pitch, HALF_EXTENT_UM, pitch * (MID - 0.5 * DZ))
            sb = CV._build_surface_grid("B", vy_d, pitch, pitch, HALF_EXTENT_UM, pitch * (MID + 0.5 * DZ))
            tgt = CV._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
            vs = make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
            sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
            kw = dict(surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
            recs: dict[str, dict[str, Any]] = {}
            if "exp1010" in arms:
                recs["exp1010_m3_physical_anchor_shadow"] = evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop_d, **kw)
            if "exp109b" in arms:
                recs["exp109b_m3_repaired_geom_shadow"] = evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt, prop_d, **kw)
            if "m2veto" in arms and "exp1010_m3_physical_anchor_shadow" in recs:
                r_m2 = evaluate_m2_cond_null_v108(vs, sa0, sb0, tgt, prop_d, **kw)
                r_v, _ = combine_m3_with_m2_veto_v108(recs["exp1010_m3_physical_anchor_shadow"], r_m2, case_id="gaal")
                r_v = dict(r_v)
                r_v["method"] = "exp1010_with_m2_veto"
                recs["exp1010_with_m2_veto"] = r_v
            for meth, rec in recs.items():
                v = rec["verdict"]
                if tt in ("CORRECT", "WRONG"):
                    false_dec = (v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt != "WRONG")
                elif tt == "EXACT_BOUNDARY_25UM":
                    false_dec = v in ("SUPPORT", "CONTRADICT")
                else:
                    false_dec = v in ("SUPPORT", "CONTRADICT")
                row = {
                    "block": block,
                    "world": world,
                    "family": family,
                    "pitch_um": pitch,
                    "material": cs["material"],
                    "truth_class": tt,
                    "offset_label": cs["offset_label"],
                    "direction": d_lbl,
                    "proposal_uv_um": [round(float(x), 6) for x in p_uv],
                    "true_error_um": err_u,
                    "grid_realised_error_um": err_grid,
                    "volume_sha256": vol_sha[id(vol)],
                    "entropy_tuple": w["entropy_tuple"],
                    "method": meth,
                    "signed_decision": bool(v in ("SUPPORT", "CONTRADICT")),
                    "false_decision_by_committed_rule": bool(false_dec),
                    "result": _slim(rec),
                }
                for k in ("shear_um_per_vx", "surface_apparent_shift_um", "designed_residual_um"):
                    if k in cs:
                        row[k] = cs[k]
                rows.append(row)
    return rows
