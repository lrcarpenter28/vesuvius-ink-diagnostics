"""Note 015, after Stage 3b was read: the slot that holds the false decisions of `x13c`, taken apart (`0.00 CU`).

POST HOC.  Written after the stage was read.  It changes no reading: `S1` is missed and that stands.

NO NEW ENTROPY.  Two seen slots of Stage 3b are built again: parent 43, band-pass family, cell 14 (oblique shared
structure), at 9.362 um (scene tuple [1069700, 10697005, 43, 1141]: the slot of the three false decisions) and at
8.640 um (scene tuple [1069700, 10697005, 43, 1140]: the same parent and family at the other pitch, where `x11g`
signs nothing on this cell).  The same seed sequences give the same textures and the same noise; the checks below
hold the rebuilt volumes against the digests the stage recorded, and the arm run here against the stage's rows.

What is new is a subtraction, not a draw.  The builder puts a scene of cell 14 together from three textures (one
below the interface, one above it, one common to both that moves sideways with depth) and one noise volume.  Here
the same four arrays are put together again with a part left out:

    as_built            lower + upper + common     the scene of the stage (its digest is checked)
    common_only         common                     the oblique structure alone, at the amplitude it has in the scene
    common_and_lower    lower + common
    common_and_upper    upper + common
    sheets_only         lower + upper              no shared structure at all

each with the scene's own noise volume.  These are no worlds of Schedule B and no results.  They are a dissection
of one world, to see which part bends the lag.

Measured on each: (1) the four outer station pairs of the committed pair line: separation, lag along and across
the built shift direction, correlation at the peak, and the line through them; (2) for the scenes of share 0.50 at
9.362 um in the direction of the false decisions, the committed arm on the builder's own two displaced proposals
(the layers' verdicts and the two lag ratios); (3) between the textures themselves, the correlation over the target
disk as a function of lag.

The expectations below were written before the first run of this file.  They are my beliefs about a mechanism,
written down so that the outcome can be held against them; they are no bar.

    python -B -W error::RuntimeWarning n15_stage3b_s1_slot_dissection.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = HERE.parents[2]
N13 = REVIEW / "round10_11_note013"
for _p in (REPO / "src", REVIEW, REVIEW / "round10_11_note009", N13, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n13_stage3a as S  # noqa: E402  (the frozen driver of Stage 3a; the file is not changed)
import n15_stage3b as B  # noqa: E402
from n13_stage3a_replay import same  # noqa: E402

STEM = "n15_stage3b_s1_slot_dissection"
PARENT, FAMILY, CELL = 43, "F4_bandpass_warped", 14
SCENE_CODE = {9.362: 1141, 8.64: 1140}
VARIANTS = ("as_built", "common_only", "common_and_lower", "common_and_upper", "sheets_only")
USES = {"as_built": (1, 1, 1), "common_only": (0, 0, 1), "common_and_lower": (1, 0, 1), "common_and_upper": (0, 1, 1), "sheets_only": (1, 1, 0)}  # lower, upper, common
VARIANTS_BY_PITCH = {9.362: VARIANTS, 8.64: ("as_built", "common_only")}
DELTAS = (1.0, 1.75, 2.5, 3.25)
ARM_DIRECTION = "B_to_A"
ARM_SHARE = 0.5
FALSE_OBS = (29, 40, 41)          # the three false decisions of x13c
CHECK_OBS = (29, 40, 41, 46, 47, 5, 28)   # run again by the arm here and held against the stage's rows
NOT_COMPARED = ("seconds_build_slot", "seconds_evaluation", "resolved_backend")
PROFILE_UM = tuple(float(x) for x in np.arange(0.0, 60.1, 5.0))

EXPECTATIONS = [
    {"id": "a", "probability": 0.80, "statement": "common_only, 9.362 um, share 0.50: the slope of the line along the built shift is between 0.85 and 1.15 of the built slope in at least 7 of the 8 scene-directions"},
    {"id": "b", "probability": 0.70, "statement": "common_only, 9.362 um, share 0.50, direction B_to_A: x13c signs none of the eight displaced proposals (two for each of the four slopes)"},
    {"id": "c", "probability": 0.55, "statement": "9.362 um, share 0.50, slope 2, direction B_to_A: with one sheet texture left out (common_and_lower or common_and_upper) the relative slope of the line is still under 0.75 in at least one of the two"},
    {"id": "d", "probability": 0.50, "statement": "sheets_only, 9.362 um, at the amplitude of share 0.50: in both directions at least three of the four station pairs give an interior lag with a correlation of 0.25 or more at the peak"},
    {"id": "e", "probability": 0.60, "statement": "common_only, 8.640 um, share 0.50: the slope of the line along the built shift is between 0.85 and 1.15 of the built slope in at least 7 of the 8 scene-directions"},
]


def assert_seen_slot(root: int, ns: int, parent: int, family: str, cell: int, pitch: float) -> None:
    if set((int(root), int(ns), int(parent))) & set(S.RESERVED):
        raise RuntimeError("a reserved validation root is never instantiated on dev")
    if not ((int(root), int(ns)) == (S.ROOT, S.NS_STAGE3A) and int(parent) == PARENT and family == FAMILY and int(cell) == CELL and any(abs(float(pitch) - p) < 1e-9 for p in SCENE_CODE)):
        raise RuntimeError("only the two seen cell 14 slots of parent 43, band-pass family, are built here")
    for p in [HERE / f"{B.STEM}_units.json", B.schema_path()] + [B.rows_path(lab) for lab in B.BLOCKS]:
        if not p.exists():
            raise RuntimeError("this dissection runs only after Stage 3b is complete; " + p.name + " is absent")


def norm(v: Any) -> Any:
    """A value the arm returns, as it is after the row table is written and read."""
    return json.loads(json.dumps(v, default=S._default))


def vol_sha(vol: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()[:16]


def textures(v2b: Any, cv: Any, prow: dict, pitch: float) -> dict[str, Any]:
    """The builder's own draws for this slot, in the builder's order (round10_11_v2_builder.materialize_v2_cell_observations)."""
    assert_seen_slot(S.ROOT, S.NS_STAGE3A, PARENT, FAMILY, CELL, pitch)
    pitch_idx = v2b.PITCHES_UM_V2.index(pitch)
    fam_idx = v2b.FAMILY_INDEX_V2[FAMILY]
    n_vol = int(v2b.VOLUME_SIDE_V2[pitch][str(prow["lattice_position"])])
    src = v2b.spawn_v2_world_rngs(S.ROOT, S.NS_STAGE3A, PARENT, 9000 + fam_idx)
    sc = v2b.spawn_v2_world_rngs(S.ROOT, S.NS_STAGE3A, PARENT, 1000 * fam_idx + 10 * CELL + pitch_idx)
    assert list(sc["entropy_tuple"]) == [S.ROOT, S.NS_STAGE3A, PARENT, SCENE_CODE[pitch]]
    contrast, noise_std, period = v2b._family_contrast_noise_period(FAMILY, str(prow["faint_corner"]))
    g = src["geometry"]
    g.uniform(-18.0, 18.0, size=2)                                # bg_trans
    g.uniform(-math.radians(3.0), math.radians(3.0))              # bg_rot_rad
    g.uniform(2.0, 5.0)                                           # bg_warp_amp_um
    jump_ang = float(g.uniform(0.0, 2.0 * math.pi))
    dv_uv = np.array([math.cos(jump_ang), math.sin(jump_ang)], dtype=np.float64)
    dv_rc = np.array([dv_uv[1], dv_uv[0]], dtype=np.float64)
    fib_a = float(sc["texture"].uniform(0.0, math.pi))
    fib_u = float(sc["texture"].uniform(0.0, math.pi))
    fib_c = float(sc["common"].uniform(0.0, math.pi))
    kw = dict(period_um=period, contrast_scale=contrast, texture_backend=S.TEXTURE_BACKEND)
    tex_a = v2b._generate_texture_2d(cv, sc["texture"], FAMILY, n_vol, n_vol, pitch, fiber_angle_rad=fib_a, **kw)
    tex_u = v2b._generate_texture_2d(cv, sc["texture"], FAMILY, n_vol, n_vol, pitch, fiber_angle_rad=fib_u, **kw)
    tex_c = v2b._generate_texture_2d(cv, sc["common"], FAMILY, n_vol, n_vol, pitch, fiber_angle_rad=fib_c, **kw)
    noise = v2b._generate_noise_volume(sc["noise_1"], (v2b.NZ_V2, n_vol, n_vol), str(prow["noise_model"]), noise_std)
    return {"n_vol": n_vol, "dv_uv": dv_uv, "dv_rc": dv_rc, "jump_angle_deg": math.degrees(jump_ang), "fib_a_deg": math.degrees(fib_a), "fib_u_deg": math.degrees(fib_u), "fib_c_deg": math.degrees(fib_c),
            "tex_a": tex_a, "tex_u": tex_u, "tex_c": tex_c, "noise": noise, "period_um": period, "contrast": contrast, "noise_std": noise_std, "surrogate_seed": int(sc["surrogate_seed_int"])}


def depth_vol(v2b: Any, t: dict, pitch: float, *, lower: np.ndarray, upper: np.ndarray, common: np.ndarray, mix_c: float, mix_s: float, c_slope: float) -> np.ndarray:
    """The builder's `_build_depth_vol` for cell 14 (no tilt, flat interface), expression for expression."""
    n_vol = t["n_vol"]
    vz = np.arange(v2b.NZ_V2, dtype=np.float64) * pitch
    z_mid_2d = np.full((n_vol, n_vol), v2b.MID_PLANE_V2 * pitch, dtype=np.float64)
    t_rc = np.zeros(2, dtype=np.float64)
    sig_d = np.empty((v2b.NZ_V2, n_vol, n_vol), dtype=np.float64)
    for iz in range(v2b.NZ_V2):
        zc = float(iz) - v2b.MID_PLANE_V2
        tilt = zc * float(0.0) * t_rc
        lo = v2b._plane_shift(lower, tilt, pitch)
        hi = v2b._plane_shift(upper, tilt, pitch)
        cc = v2b._plane_shift(common, tilt + zc * float(c_slope) * t["dv_rc"], pitch)
        lo = float(mix_c) * cc + float(mix_s) * lo
        hi = float(mix_c) * cc + float(mix_s) * hi
        az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (v2b.TRANS_W_VX_V2 * pitch), -40.0, 40.0)))
        sig_d[iz] = (1.0 - az) * lo + az * hi
    return sig_d + t["noise"]


def variant_vol(v2b: Any, t: dict, pitch: float, variant: str, share: float, slope: float) -> np.ndarray:
    use_l, use_u, use_c = USES[variant]
    zero = np.zeros_like(t["tex_a"])
    sh_s = {0.8: 0.2, 0.5: 0.5}[share]
    return depth_vol(v2b, t, pitch, lower=t["tex_a"] if use_l else zero, upper=t["tex_u"] if use_u else zero, common=t["tex_c"] if use_c else zero, mix_c=math.sqrt(share), mix_s=math.sqrt(sh_s), c_slope=slope)


def station_pairs(CA: Any, cv: Any, pd: dict, pitch: float, dv_dir: np.ndarray, profile: bool) -> dict[str, Any]:
    """The four outer station pairs of `compute_station_pair_line_shadow` (mode along_normal), pair by pair, and the line through them."""
    vs, s_src, s_dst = pd["vs"], pd["sa0"], pd["sb0"]
    tgt = np.asarray(pd["tgt"], dtype=bool)
    tgt_b = cv._make_target_mask(s_dst.uv_coords_um, "disk", 95.0)
    perp = np.array([-dv_dir[1], dv_dir[0]], dtype=np.float64)

    def station(side: str, surf: Any, off_vx: float):
        pos = np.asarray(surf.positions_um, dtype=np.float64)
        vm = np.asarray(surf.valid_mask, dtype=bool)
        moved = pos + float(off_vx) * pitch * np.asarray(surf.normals, dtype=np.float64)
        vals, ok, _, _ = vs["sample_fn"](side, moved, vm)
        return np.where(ok, vals, 0.0), np.asarray(ok, dtype=bool), moved[..., 2]

    pairs = []
    raw: list[tuple[float, float, float, bool]] = []
    for dlt in DELTAS:
        ia, oka, za = station("A", s_src, -float(dlt))
        ib, okb, zb = station("B", s_dst, +float(dlt))
        ma, mb = tgt & oka, tgt_b & okb
        sep = (float(zb[mb].mean()) - float(za[ma].mean())) / pitch if (ma.any() and mb.any()) else float("nan")
        rp = CA.RigidPeakUV(ia, ib, oka, okb, tgt, s_src.uv_coords_um, s_dst.uv_coords_um, pitch)
        pk = rp.best()
        rec: dict[str, Any] = {"offset_vx": float(dlt), "separation_vx": round(sep, 4), "available": bool(pk.get("available"))}
        if pk.get("available"):
            lag = np.array([float(pk["lag_u_um"]), float(pk["lag_v_um"])])
            rec.update({"lag_u_um": round(float(lag[0]), 4), "lag_v_um": round(float(lag[1]), 4), "lag_along_shift_um": round(float(lag @ dv_dir), 4), "lag_across_shift_um": round(float(lag @ perp), 4),
                        "corr": round(float(pk["corr"]), 4), "on_search_boundary": bool(pk["on_search_boundary"]), "highest_corr_three_or_more_steps_away": round(float(pk["highest_corr_three_or_more_steps_away"]), 4)})
            if profile:
                kappa = float(pk["kappa"])
                rec["corr_along_shift_by_lag_um"] = [round(rp.corr(float(x * dv_dir[0] / kappa), float(x * dv_dir[1] / kappa))[0], 4) for x in PROFILE_UM]
            raw.append((sep, float(pk["lag_u_um"]), float(pk["lag_v_um"]), bool(np.isfinite(sep) and not pk["on_search_boundary"])))
        else:
            rec["why"] = str(pk.get("why"))
            raw.append((sep, float("nan"), float("nan"), False))
        pairs.append(rec)
    usable = [r for r in raw if r[3]]
    line: dict[str, Any] = {"pairs_used": len(usable)}
    if len(usable) >= 3:
        sep_arr = np.asarray([r[0] for r in usable], dtype=np.float64)
        Y = np.asarray([(r[1], r[2]) for r in usable], dtype=np.float64)
        X = np.stack([np.ones_like(sep_arr), sep_arr], axis=1)
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        d, g = coef[0], coef[1]
        resid = Y - X @ coef
        line.update({"d_u_um": round(float(d[0]), 4), "d_v_um": round(float(d[1]), 4), "g_u_um_per_vx": round(float(g[0]), 4), "g_v_um_per_vx": round(float(g[1]), 4),
                     "d_norm_vx": round(float(np.hypot(*d)) / pitch, 4), "g_norm_um_per_vx": round(float(np.hypot(*g)), 4), "d_along_shift_um": round(float(d @ dv_dir), 4), "d_across_shift_um": round(float(d @ perp), 4),
                     "g_along_shift_um_per_vx": round(float(g @ dv_dir), 4), "g_across_shift_um_per_vx": round(float(g @ perp), 4), "largest_residual_um": round(float(np.abs(np.hypot(resid[:, 0], resid[:, 1])).max()), 4)})
    return {"pairs": pairs, "line": line}


def texture_correlation(t1: np.ndarray, t2: np.ndarray, pitch: float, n_vol: int, max_lag: int = 8) -> dict[str, Any]:
    """Correlation of two textures over the central disk of 95 um as a function of an integer lag of the second (volume pixels)."""
    c = np.arange(n_vol, dtype=np.float64) * pitch - 0.5 * (n_vol - 1) * pitch
    X, Y = np.meshgrid(c, c)
    ii, jj = np.nonzero(np.hypot(X, Y) <= 95.0)
    a = t1[ii, jj] - t1[ii, jj].mean()
    grid = np.empty((2 * max_lag + 1, 2 * max_lag + 1), dtype=np.float64)
    for dr in range(-max_lag, max_lag + 1):
        for dc in range(-max_lag, max_lag + 1):
            b = t2[ii + dr, jj + dc]
            b = b - b.mean()
            grid[dr + max_lag, dc + max_lag] = float((a * b).sum() / math.sqrt(float((a * a).sum()) * float((b * b).sum())))
    k_hi = np.unravel_index(int(np.argmax(grid)), grid.shape)
    k_lo = np.unravel_index(int(np.argmin(grid)), grid.shape)
    return {"pixels": int(ii.size), "at_zero_lag": round(float(grid[max_lag, max_lag]), 4), "highest": round(float(grid.max()), 4), "highest_at_lag_u_v_um": [round((k_hi[1] - max_lag) * pitch, 3), round((k_hi[0] - max_lag) * pitch, 3)],
            "lowest": round(float(grid.min()), 4), "lowest_at_lag_u_v_um": [round((k_lo[1] - max_lag) * pitch, 3), round((k_lo[0] - max_lag) * pitch, 3)], "root_mean_square_over_the_window": round(float(np.sqrt((grid ** 2).mean())), 4),
            "window_vx": max_lag}


def autocorrelation_profiles(tex: np.ndarray, pitch: float, n_vol: int, dv_rc: np.ndarray) -> dict[str, Any]:
    from scipy import ndimage as ndi

    c = np.arange(n_vol, dtype=np.float64) * pitch - 0.5 * (n_vol - 1) * pitch
    X, Y = np.meshgrid(c, c)
    ii, jj = np.nonzero(np.hypot(X, Y) <= 95.0)
    a = tex[ii, jj] - tex[ii, jj].mean()
    perp_rc = np.array([-dv_rc[1], dv_rc[0]], dtype=np.float64)
    out = {}
    for name, d_rc in (("along_the_shift", dv_rc), ("across_the_shift", perp_rc)):
        prof = []
        for x in PROFILE_UM:
            b = ndi.map_coordinates(tex, [ii + (x / pitch) * d_rc[0], jj + (x / pitch) * d_rc[1]], order=1, mode="nearest")
            b = b - b.mean()
            prof.append(round(float((a * b).sum() / math.sqrt(float((a * a).sum()) * float((b * b).sum()))), 4))
        out[name] = prof
    return out


ARM_KEYS = ("baseline_exp1010_verdict", "exp1010_psdfb_verdict", "exp1010_psdfb_reason", "x11_verdict", "x11g_verdict", "x11g_reason", "x13c_verdict", "x13c_reason", "x13c_oneratio_verdict", "lagc_u_um", "lagc_v_um", "lagc_norm_um", "lagc_corr",
            "lagc_second_corr", "drop1_lagc_u_um", "drop1_lagc_v_um", "drop1_lagc_along_rel", "drop1_span_pred", "drop1_lagc_ratio", "drop1_lagc_why_unavailable", "drop2_lagc_u_um", "drop2_lagc_v_um", "drop2_lagc_along_rel", "drop2_span_pred",
            "drop2_lagc_ratio", "drop2_lagc_why_unavailable", "w_hat", "d_gate_vx", "error_estimate_um", "corr_at_proposal", "corr_peak", "pl_d_norm_vx", "pl_g_norm_um_per_vx", "pl_n_pairs_used")


def main() -> int:
    import gaal_probe_common as G
    from vesuvius_lab import round10_5_registration as r10_5
    from vesuvius_lab import round10_11_candidate_arm as CA
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    t_start = time.perf_counter()
    ud = json.loads((HERE / f"{B.STEM}_units.json").read_text(encoding="utf-8"))
    assert all(S.file_sha(B.rows_path(lab)) == ud["rows_sha256"][lab] for lab in B.BLOCKS)
    fz = json.loads(B.freeze_path().read_text(encoding="utf-8"))
    assert S.module_digests() == fz["module_sha256"], "the modules are not the ones the design freeze pins"
    stage = {(r["pitch_um"], r["obs_index_in_slot"]): r for r in B.read_rows() if r["parent_idx"] == PARENT and r["family"] == FAMILY and r["cell"] == CELL}
    assert len(stage) == 96
    prow = v2b.build_validation_schedule_v2_schedule_b()[PARENT]
    assert int(prow["parent_idx"]) == PARENT
    cv = r10_5.load_coscientist_verifier_readonly()
    c_meta = v2b.CELL_BY_ID_V2[CELL]
    geom, spb = str(c_meta["geometry"]), float(c_meta["spb"])
    fold_z_um = 14.0 * float(c_meta["fold"]) * float(prow["fold_sign"])
    assert fold_z_um == 0.0

    claims: list[dict[str, Any]] = []
    slots: dict[str, Any] = {}
    arm_block: dict[str, Any] = {}
    for pitch in (9.362, 8.64):
        assert_seen_slot(S.ROOT, S.NS_STAGE3A, PARENT, FAMILY, CELL, pitch)
        # ---- the slot as the committed builder builds it
        obs = v2b.materialize_v2_cell_observations(prow, FAMILY, CELL, float(pitch), root_ns=S.ROOT, experiment_ns=S.NS_STAGE3A, texture_backend=S.TEXTURE_BACKEND)
        assert len(obs) == 48
        ident_bad = [j for j, o in enumerate(obs) if not (str(o.volume_sha256_16) == stage[(pitch, j)]["volume_sha256_16"] and S._obs_digest(o) == stage[(pitch, j)]["obs_digest"] and str(o.subcase_label) == stage[(pitch, j)]["subcase_label"]
                                                          and str(o.direction) == stage[(pitch, j)]["direction"] and [int(x) for x in o.entropy_tuple] == stage[(pitch, j)]["entropy_tuple"])]
        claims.append({"claim": f"{pitch} um: the slot built again by the committed builder has, observation for observation, the volume digest, the observation digest, the subcase, the direction and the entropy tuple of the stage's rows", "holds": not ident_bad,
                       "evidence": {"observations": len(obs), "that_differ": ident_bad}})
        # ---- the textures, drawn again in the builder's order, and the scenes put together again
        t = textures(v2b, cv, prow, pitch)
        sha_bad = []
        for sh_c, _sh_s in v2b.OBLIQUE_SHARES_V2:
            for slp in v2b.OBLIQUE_SLOPES_V2:
                label = f"s{slp:g}_sh{int(round(100 * sh_c))}"
                want = {r["volume_sha256_16"] for (p, _j), r in stage.items() if p == pitch and r["subcase_label"].rsplit("_off_", 1)[0] == label}
                got = vol_sha(variant_vol(v2b, t, pitch, "as_built", sh_c, slp))
                if want != {got}:
                    sha_bad.append([label, got, sorted(want)])
        a2b_18 = next(r for (p, _j), r in stage.items() if p == pitch and r["direction"] == "A_to_B" and r["subcase_label"].endswith("_off_18"))
        dv_ok = bool(np.allclose(18.0 * t["dv_uv"], [a2b_18["prop_trans_u_um"], a2b_18["prop_trans_v_um"]], atol=1e-9))
        seed_ok = t["surrogate_seed"] == a2b_18["surrogate_seed"]
        claims.append({"claim": f"{pitch} um: the three textures and the noise volume drawn again here, put together by a copy of the builder's depth-volume expression, give for each of the eight scenes the volume digest the stage recorded; "
                                "the shift direction and the surrogate seed are the stage's", "holds": (not sha_bad) and dv_ok and seed_ok, "evidence": {"scenes_that_differ": sha_bad, "shift_direction_equal": dv_ok, "surrogate_seed_equal": seed_ok}})

        # ---- the dissection: the pair line on each variant
        scenes: dict[str, Any] = {}
        line_bad = []
        pairs_cache: dict[tuple, Any] = {}
        for sh_c, _sh_s in v2b.OBLIQUE_SHARES_V2:
            for slp in v2b.OBLIQUE_SLOPES_V2:
                label = f"s{slp:g}_sh{int(round(100 * sh_c))}"
                for variant in VARIANTS_BY_PITCH[pitch]:
                    if variant == "sheets_only" and slp != v2b.OBLIQUE_SLOPES_V2[0]:
                        continue  # no common texture: the slope changes nothing in this variant
                    vol = variant_vol(v2b, t, pitch, variant, sh_c, slp)
                    pr = v2b._make_pair_both_dirs(cv, vol, pitch, geom, fold_z_um, spb)
                    if abs(sh_c - ARM_SHARE) < 1e-9 and abs(pitch - 9.362) < 1e-9:
                        pairs_cache[(variant, slp)] = pr
                    for d_lbl in ("A_to_B", "B_to_A"):
                        pd = pr[d_lbl]
                        dv_dir = (-1.0 if pd["rev"] else 1.0) * t["dv_uv"]
                        sp = station_pairs(CA, cv, pd, pitch, dv_dir, profile=(abs(sh_c - 0.5) < 1e-9 and slp in (0.5, 2.0) and d_lbl == ARM_DIRECTION and abs(pitch - 9.362) < 1e-9))
                        ln = sp["line"]
                        ln["g_along_over_built_slope"] = None if "g_along_shift_um_per_vx" not in ln else round(ln["g_along_shift_um_per_vx"] / slp, 4)
                        scenes.setdefault(label, {}).setdefault(variant, {})[d_lbl] = sp
                        if variant == "as_built":
                            row = next(r for (p, _j), r in stage.items() if p == pitch and r["direction"] == d_lbl and r["subcase_label"] == label + "_off_0")
                            committed = CA.compute_station_pair_line_shadow(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], mode="along_normal")
                            for k_row, k_c, k_mine in (("pl_d_u_um", "d_u_um", "d_u_um"), ("pl_d_v_um", "d_v_um", "d_v_um"), ("pl_g_u_um_per_vx", "g_u_um_per_vx", "g_u_um_per_vx"), ("pl_g_v_um_per_vx", "g_v_um_per_vx", "g_v_um_per_vx"),
                                                       ("pl_d_norm_vx", "d_norm_vx", "d_norm_vx"), ("pl_largest_residual_um", "largest_residual_um", "largest_residual_um"), ("pl_n_pairs_used", "n_pairs_used", "pairs_used")):
                                if not (same(row[k_row], committed[k_c]) and same(committed[k_c], ln.get(k_mine))):
                                    line_bad.append([label, d_lbl, k_row, row[k_row], committed[k_c], ln.get(k_mine)])
        claims.append({"claim": f"{pitch} um: on the scenes as built, the committed pair line called here and the pair-by-pair copy in this file both give the values in the stage's rows (intercept, slope, residual, pairs used), in both directions of all eight scenes",
                       "holds": not line_bad, "evidence": {"values_that_differ": line_bad[:20], "how_many": len(line_bad)}})

        tex_block = {"lower_against_upper": texture_correlation(t["tex_a"], t["tex_u"], pitch, t["n_vol"]), "common_against_lower": texture_correlation(t["tex_c"], t["tex_a"], pitch, t["n_vol"]),
                     "common_against_upper": texture_correlation(t["tex_c"], t["tex_u"], pitch, t["n_vol"]), "common_against_itself": texture_correlation(t["tex_c"], t["tex_c"], pitch, t["n_vol"]),
                     "autocorrelation_by_lag_um": {"lags_um": list(PROFILE_UM), "common": autocorrelation_profiles(t["tex_c"], pitch, t["n_vol"], t["dv_rc"]), "lower": autocorrelation_profiles(t["tex_a"], pitch, t["n_vol"], t["dv_rc"]),
                                                   "upper": autocorrelation_profiles(t["tex_u"], pitch, t["n_vol"], t["dv_rc"])},
                     "standard_deviation_of_the_central_21_by_21_pixels": {k: round(float(np.std(t[k][t[k].shape[0] // 2 - 10: t[k].shape[0] // 2 + 11, t[k].shape[1] // 2 - 10: t[k].shape[1] // 2 + 11])), 4) for k in ("tex_a", "tex_u", "tex_c")}}
        slots[str(pitch)] = {"entropy_tuple": [S.ROOT, S.NS_STAGE3A, PARENT, SCENE_CODE[pitch]], "volume_side": t["n_vol"], "period_um": t["period_um"], "noise_std": t["noise_std"], "contrast_scale": t["contrast"],
                             "built_shift_direction_uv_A_to_B": [round(float(x), 6) for x in t["dv_uv"]], "built_shift_angle_deg": round(t["jump_angle_deg"], 3),
                             "fiber_angle_deg": {"lower": round(t["fib_a_deg"], 3), "upper": round(t["fib_u_deg"], 3), "common": round(t["fib_c_deg"], 3)}, "textures": tex_block, "scenes": scenes}

        # ---- the arm: the stage's rows first, then the variants (9.362 um only)
        if abs(pitch - 9.362) < 1e-9:
            arm_bad = []
            with accel.enable_round10_fast_hotpaths(backend=S.BACKEND) as resolved:
                assert str(resolved) == S.MUST_RESOLVE_TO
                for j in CHECK_OBS:
                    o = obs[j]
                    res = CA.evaluate_round10_11_candidate_x13c(o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal, surrogate_seed=int(o.surrogate_seed), src_buffered_mask=o.buffered_src_mask,
                                                              dst_buffered_mask=o.buffered_dst_mask, **S.ARM)
                    row = stage[(pitch, j)]
                    for k, v in res.items():
                        kk = k if (k in row and k not in ("pitch_um",)) else None
                        if kk is not None and kk not in NOT_COMPARED and not same(norm(v), row[kk]):
                            arm_bad.append([j, k, norm(v), row[kk]])
            claims.append({"claim": "9.362 um: the arm run here on seven observations of the slot as built (the three false decisions, the two further false decisions of x11g at slope 3, and two others) gives the stage's rows in every column the arm returns",
                           "holds": not arm_bad, "evidence": {"observations": list(CHECK_OBS), "cells_that_differ": arm_bad[:20], "how_many": len(arm_bad)}})
            for variant in VARIANTS:
                for slp in v2b.OBLIQUE_SLOPES_V2:
                    if variant == "sheets_only" and slp != v2b.OBLIQUE_SLOPES_V2[0]:
                        pr = pairs_cache[(variant, v2b.OBLIQUE_SLOPES_V2[0])]
                    else:
                        pr = pairs_cache[(variant, slp)]
                    pd = pr[ARM_DIRECTION]
                    sgn = -1.0 if pd["rev"] else 1.0
                    built = []
                    for tag, uv_ab in (("off_extrap", (v2b.SPAN_APPARENT_VX_V2 * slp) * t["dv_uv"]), ("off_18", 18.0 * t["dv_uv"])):
                        prop = cv.ProposalFit(ARM_DIRECTION, np.eye(2, dtype=np.float64), sgn * np.asarray(uv_ab, dtype=np.float64), float("nan"), 0.0, 8, np.empty(0, dtype=np.int64))
                        _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(pd["sa"], pd["sb"], pd["tgt"], prop)
                        built.append((tag, prop, ma, mb))
                    with accel.enable_round10_fast_hotpaths(backend=S.BACKEND) as resolved:
                        for tag, prop, ma, mb in built:
                            try:
                                res = CA.evaluate_round10_11_candidate_x13c(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], prop, surrogate_seed=int(t["surrogate_seed"]), src_buffered_mask=ma, dst_buffered_mask=mb, **S.ARM)
                                raised = None
                            except Exception as exc:  # noqa: BLE001  (recorded; never hidden)
                                res, raised = {}, f"{type(exc).__name__}: {str(exc)[:300]}"
                            rec = {k: norm(res.get(k)) for k in ARM_KEYS}
                            rec["evaluation_raised"] = raised
                            rec["proposal_uv_um"] = [round(float(x), 4) for x in np.asarray(prop.trans_um, dtype=np.float64)]
                            arm_block.setdefault(variant, {})[f"s{slp:g}_sh50_{tag}"] = rec
            # the as-built variant through this file's own proposals and masks must be the stage's rows too
            own_bad = []
            for (p, j), row in stage.items():
                if p == pitch and row["direction"] == ARM_DIRECTION and row["common_variance_share"] == ARM_SHARE and not row["subcase_label"].endswith("_off_0"):
                    rec = arm_block["as_built"][row["subcase_label"]]
                    for k in ARM_KEYS:
                        if not same(rec[k], row[k]):
                            own_bad.append([j, row["subcase_label"], k, rec[k], row[k]])
            claims.append({"claim": "9.362 um: the scene as built, put together in this file and given this file's own copy of the builder's proposals and masks, gives the stage's rows for the eight displaced proposals of share 0.50 in the direction B_to_A "
                                    "(every verdict, the lag columns and both ratios): the path the variants take is the stage's path", "holds": not own_bad, "evidence": {"cells_that_differ": own_bad[:20], "how_many": len(own_bad)}})
        del obs

    # ---- the expectations against the outcome
    def rel(pitch: float, variant: str, label: str, d_lbl: str) -> Optional[float]:
        return slots[str(pitch)]["scenes"][label][variant][d_lbl]["line"].get("g_along_over_built_slope")

    def count_inside(pitch: float) -> list[Any]:
        v = [rel(pitch, "common_only", f"s{s:g}_sh50", d) for s in (0.5, 1.0, 2.0, 3.0) for d in ("A_to_B", "B_to_A")]
        return [sum(1 for x in v if x is not None and 0.85 <= x <= 1.15), len(v), v]

    a_in = count_inside(9.362)
    e_in = count_inside(8.64)
    b_signed = [k for k, r in arm_block["common_only"].items() if r["x13c_verdict"] in S.DECIDED]
    c_vals = {v: rel(9.362, v, "s2_sh50", "B_to_A") for v in ("common_and_lower", "common_and_upper")}
    d_counts = {d: sum(1 for p in slots["9.362"]["scenes"]["s0.5_sh50"]["sheets_only"][d]["pairs"] if p["available"] and not p["on_search_boundary"] and p["corr"] >= 0.25) for d in ("A_to_B", "B_to_A")}
    outcomes = {"a": [a_in[0] >= 7, {"inside": a_in[0], "of": a_in[1], "relative_slopes": a_in[2]}], "b": [len(b_signed) == 0, {"proposals_x13c_signs": b_signed}], "c": [any(x is not None and x < 0.75 for x in c_vals.values()), c_vals],
                "d": [all(n >= 3 for n in d_counts.values()), d_counts], "e": [e_in[0] >= 7, {"inside": e_in[0], "of": e_in[1], "relative_slopes": e_in[2]}]}
    expectations = [{**e, "outcome": bool(outcomes[e["id"]][0]), "evidence": outcomes[e["id"]][1]} for e in EXPECTATIONS]

    doc = {"what": "Note 015, after Stage 3b was read: the slot that holds the false decisions of x13c, taken apart. POST HOC; a replay of two seen slots (parent 43, band-pass family, cell 14, both pitches); the variants leave out parts of the "
                   "seen textures; no world of the schedule, no result, no bar.",
           "written_utc": S.utc(), "script": f"{STEM}.py", "script_sha256": S.file_sha(HERE / f"{STEM}.py"), "module_sha256": S.module_digests(), "rows_sha256": ud["rows_sha256"],
           "seeds": {"new_entropy": False, "root": S.ROOT, "namespace": S.NS_STAGE3A, "scene_tuples": [[S.ROOT, S.NS_STAGE3A, PARENT, c] for c in SCENE_CODE.values()], "parent_block_tuple": [S.ROOT, S.NS_STAGE3A, PARENT, 9000 + v2b.FAMILY_INDEX_V2[FAMILY]],
                     "reserved_roots_instantiated": False}, "backend": S.BACKEND, "arm": S.ARM, "compute_units": 0.0, "seconds": round(time.perf_counter() - t_start, 1),
           "variants": {v: {"lower": bool(USES[v][0]), "upper": bool(USES[v][1]), "common": bool(USES[v][2])} for v in VARIANTS}, "station_offsets_vx": list(DELTAS),
           "claims": claims, "all_claims_hold": all(c["holds"] for c in claims), "expectations_written_before_the_first_run": expectations, "slots": slots, "arm_on_the_variants_9.362_share_0.50_B_to_A": arm_block}
    (HERE / f"{STEM}.json").write_text(json.dumps(doc, indent=1, default=S._default) + "\n", encoding="utf-8", newline="\n")

    for c in claims:
        print(("ok   " if c["holds"] else "FAIL ") + c["claim"][:230], "|", json.dumps(c["evidence"], default=S._default)[:260])
    for pitch in ("9.362", "8.64"):
        s = slots[pitch]
        print(f"-- {pitch} um | shift angle {s['built_shift_angle_deg']} deg | fiber angles {s['fiber_angle_deg']}")
        for k in ("lower_against_upper", "common_against_lower", "common_against_upper"):
            tb = s["textures"][k]
            print(f"   {k:22s} zero lag {tb['at_zero_lag']:+.3f} | highest {tb['highest']:+.3f} at {tb['highest_at_lag_u_v_um']} | lowest {tb['lowest']:+.3f} at {tb['lowest_at_lag_u_v_um']} | rms {tb['root_mean_square_over_the_window']:.3f}")
        for label in sorted(s["scenes"], key=lambda x: (x.split("_sh")[1], float(x.split("_")[0][1:]))):
            for variant, by_dir in s["scenes"][label].items():
                bits = []
                for d_lbl in ("A_to_B", "B_to_A"):
                    ln = by_dir[d_lbl]["line"]
                    bits.append(f"{d_lbl}: n {ln['pairs_used']} g/s {ln.get('g_along_over_built_slope')} d_along {ln.get('d_along_shift_um')} um corr {[p.get('corr') for p in by_dir[d_lbl]['pairs']]}")
                print(f"   {label:10s} {variant:17s} " + " | ".join(bits))
    print("-- the arm on the variants (9.362 um, share 0.50, B_to_A)")
    for variant, d in arm_block.items():
        for k, r in d.items():
            print(f"   {variant:17s} {k:22s} ref {r['exp1010_psdfb_verdict']} x11g {r['x11g_verdict']} x13c {r['x13c_verdict']} | ratios {r['drop1_lagc_ratio']} / {r['drop2_lagc_ratio']} | lag {r['lagc_norm_um']} um | line d {r['pl_d_norm_vx']} vx g {r['pl_g_norm_um_per_vx']} | {r['evaluation_raised'] or ''}")
    for e in expectations:
        print(f"expectation {e['id']} (p {e['probability']}): {e['outcome']} | {json.dumps(e['evidence'], default=S._default)[:200]}")
    print("written", f"{STEM}.json", "| sha256", S.file_sha(HERE / f"{STEM}.json"), "| seconds", round(time.perf_counter() - t_start, 1))
    return 0 if all(c["holds"] for c in claims) else 1


if __name__ == "__main__":
    raise SystemExit(main())
