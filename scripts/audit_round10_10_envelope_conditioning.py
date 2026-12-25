"""Audit Round 10.10's 1,840 committed `exp1010` rows for `loewner_psd_upper_envelope` conditioning (`0.00 CU`).

Verifies whether routing `loewner_psd_upper_envelope_v1011` directly to the whitening-free PSD upper
bound whenever `min_eig(A_sym) < 1e-6 * max_eig(A_sym)` (or `max_eig(A_sym) <= eps`, or non-finite)
triggers on any of the 1,840 committed Round 10.10 `exp1010_m3_physical_anchor_shadow` rows, and if
any row triggers, checks at full `n_null=99` whether any verdict, reason, or CI changes compared to
the committed table `reports/round10_10_registration/round10_10_proposal_crossed_rows.csv`.

Zero new entropy is drawn (pure replay of Round 10.10's 8 flat worlds + 4 curved parents).
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Tuple

import numpy as np
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vesuvius_lab import round10_6_registration as r10_6
from vesuvius_lab import round10_10_registration as r10_10
from vesuvius_lab import round10_11_registration as r10_11
from vesuvius_lab.round10_registration_accel import enable_round10_fast_hotpaths

SINGULAR_REL_EIG_THR = 1e-6
R10_10_CSV = REPO_ROOT / "reports/round10_10_registration/round10_10_proposal_crossed_rows.csv"
OUT_PATH = REPO_ROOT / "reports/round10_11_psd_and_wheel_audit/round10_10_envelope_1e6_audit.json"


def _matrix_eig_stats(M: np.ndarray) -> Tuple[bool, float, float, float]:
    M_sym = 0.5 * (np.asarray(M, dtype=np.float64) + np.asarray(M, dtype=np.float64).T)
    if not np.all(np.isfinite(M_sym)):
        return False, float("nan"), float("nan"), float("nan")
    ev = np.linalg.eigvalsh(M_sym)
    min_ev = float(ev[0])
    max_ev = float(ev[-1])
    ratio = (min_ev / max_ev) if max_ev > 0.0 else float("-inf")
    return True, min_ev, max_ev, ratio


def _is_ill_conditioned_first_matrix(A: np.ndarray, eps: float, rel_thr: float = SINGULAR_REL_EIG_THR) -> Tuple[bool, dict[str, Any]]:
    fin_a, min_a, max_a, rat_a = _matrix_eig_stats(A)
    trig = bool((not fin_a) or (max_a <= float(eps)) or (min_a < float(rel_thr) * max_a))
    return trig, {
        "finite_A": fin_a,
        "min_eig_A": min_a,
        "max_eig_A": max_a,
        "ratio_A": rat_a,
        "clipped_A": bool((not fin_a) or (min_a < float(eps))),
        "triggered_1e6": trig,
        "triggered_1e8": bool((not fin_a) or (max_a <= float(eps)) or (min_a < 1e-8 * max_a)),
        "triggered_1e9": bool((not fin_a) or (max_a <= float(eps)) or (min_a < 1e-9 * max_a)),
    }


def _eval_with_tap(vs: Any, sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, *, sd: int, ma: Any, mb: Any, n_null: int = 2) -> Tuple[dict[str, Any], list[dict[str, Any]]]:
    orig_env = r10_6.loewner_psd_upper_envelope
    calls: list[dict[str, Any]] = []

    def _tapped(A: np.ndarray, B: np.ndarray, *, eps: float = 1e-12, n_random_probes: int = 32):
        trig, info_a = _is_ill_conditioned_first_matrix(A, eps)
        fin_b, min_b, max_b, rat_b = _matrix_eig_stats(B)
        calls.append({
            "call_idx": len(calls),
            "eps": float(eps),
            **info_a,
            "finite_B": fin_b,
            "min_eig_B": min_b,
            "max_eig_B": max_b,
            "ratio_B": rat_b,
            "clipped_B": bool((not fin_b) or (min_b < float(eps))),
        })
        return orig_env(A, B, eps=eps, n_random_probes=n_random_probes)

    r10_6.loewner_psd_upper_envelope = _tapped
    try:
        res = r10_10.evaluate_exp1010_physical_anchor_shadow(
            vs, sa0, sb0, tgt, prop, surrogate_seed=int(sd), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=int(n_null)
        )
    finally:
        r10_6.loewner_psd_upper_envelope = orig_env
    return res, calls


def _eval_full_compare_strict_vs_1e6(vs: Any, sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, *, sd: int, ma: Any, mb: Any) -> dict[str, Any]:
    """Compare strict whitened vs 1e-6 input-routed at full `n_null=99` in pure Python."""
    orig_env = r10_6.loewner_psd_upper_envelope

    def _routed_1e6(A: np.ndarray, B: np.ndarray, *, eps: float = 1e-12, n_random_probes: int = 32):
        trig, _ = _is_ill_conditioned_first_matrix(A, eps, SINGULAR_REL_EIG_THR)
        if trig:
            M, aud, ok = r10_11.whitening_free_psd_upper_bound(A, B, eps=eps, n_random_probes=n_random_probes)
            if not ok:
                raise r10_11.CovarianceEnvelopeNonPSDError(str(aud))
            return M, aud
        return orig_env(A, B, eps=eps, n_random_probes=n_random_probes)

    r_strict = r10_10.evaluate_exp1010_physical_anchor_shadow(
        vs, sa0, sb0, tgt, prop, surrogate_seed=int(sd), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=r10_10.FROZEN_N_NULL_10_10
    )
    r10_6.loewner_psd_upper_envelope = _routed_1e6
    try:
        r_1e6 = r10_10.evaluate_exp1010_physical_anchor_shadow(
            vs, sa0, sb0, tgt, prop, surrogate_seed=int(sd), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=r10_10.FROZEN_N_NULL_10_10
        )
    finally:
        r10_6.loewner_psd_upper_envelope = orig_env

    return {
        "strict_verdict": r_strict["verdict"],
        "strict_reason": r_strict["reason"],
        "strict_ci": [r_strict["error_ci_low_um"], r_strict["error_ci_high_um"]],
        "strict_nr_ci": [r_strict["nonrigid_orig_ci_low_um"], r_strict["nonrigid_orig_ci_high_um"]],
        "routed_1e6_verdict": r_1e6["verdict"],
        "routed_1e6_reason": r_1e6["reason"],
        "routed_1e6_ci": [r_1e6["error_ci_low_um"], r_1e6["error_ci_high_um"]],
        "routed_1e6_nr_ci": [r_1e6["nonrigid_orig_ci_low_um"], r_1e6["nonrigid_orig_ci_high_um"]],
        "verdict_changed": bool(r_strict["verdict"] != r_1e6["verdict"]),
        "reason_changed": bool(r_strict["reason"] != r_1e6["reason"]),
    }


def _flat_worker(j: int) -> dict[str, Any]:
    os.environ["RAYON_NUM_THREADS"] = "1"
    cv = r10_10.load_coscientist_verifier_readonly()
    pitch = (8.640, 9.362)[j % 2]
    nz, n_xy, mid, dz = 12, 136, 5.5, 0.85
    rng = r10_10.spawn_role_rngs_10_6(r10_10.EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
    a = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    b = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    c_tex = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    e = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
    e_corr = r10_10._generate_correlated_3d_noise((nz, n_xy, n_xy), sigma_vx=1.6, std=0.55, rng=rng["noise_2"])
    yy_p, xx_p = np.meshgrid(np.arange(n_xy) * pitch, np.arange(n_xy) * pitch, indexing="ij")
    per28 = np.sin(2.0 * math.pi * xx_p / 28.0) + np.sin(2.0 * math.pi * yy_p / 28.0)
    per28 = per28 / max(float(np.std(per28)), 1e-6)

    mix_ab = (1.0 - p_z) * a + p_z * b
    mix_v18 = (1.0 - p_z) * a + p_z * t18
    materials = [
        ("common80_var_unrel_w0.55", "NO_CORRESPONDENCE", math.sqrt(0.8) * c_tex + math.sqrt(0.2) * mix_ab + e),
        ("common80_amp_unrel_w0.55", "NO_CORRESPONDENCE", 0.8 * c_tex + 0.2 * mix_ab + e),
        ("corr_noise_common80_var_unrel", "NO_CORRESPONDENCE", math.sqrt(0.8) * c_tex + math.sqrt(0.2) * mix_ab + e_corr),
        ("correlated_3d_noise_only", "PURE_NOISE_NULL", e_corr),
        ("periodic_2d_lambda28", "AMBIGUOUS_UNIDENTIFIABLE", np.broadcast_to(per28, (nz, n_xy, n_xy)) + e),
        ("disjoint_unrelated_w0.55", "NO_CORRESPONDENCE", mix_ab + e),
        ("known_shift_valid18_w0.55", "SHIFTED_18", mix_v18 + e),
    ]
    base_offsets = [
        ("off_0", 0.0, np.zeros(2, dtype=np.float64)),
        ("off_+1pitch_x", pitch, np.array([pitch, 0.0], dtype=np.float64)),
        ("off_-1pitch_x", -pitch, np.array([-pitch, 0.0], dtype=np.float64)),
    ]
    for mag in (12.5, 18.0, 23.0, 25.0, 27.0, 34.0):
        base_offsets.append((f"off_+{mag:g}", mag, mag * dv_uv))
        base_offsets.append((f"off_-{mag:g}", -mag, -mag * dv_uv))
    valid18_extra = [
        ("off_-16_ada_wrong34", -16.0, -16.0 * dv_uv),
        ("off_-5_res23", -5.0, -5.0 * dv_uv),
        ("off_-7_res25_exact", -7.0, -7.0 * dv_uv),
        ("off_-9_res27", -9.0, -9.0 * dv_uv),
    ]
    sd = int(rng["surrogate_seed_int"])
    n_rows = 0
    n_calls = 0
    min_ratio_a = float("inf")
    min_ratio_b = float("inf")
    min_eig_a_over_eps = float("inf")
    triggered_rows: list[dict[str, Any]] = []
    worst_calls: list[dict[str, Any]] = []

    with enable_round10_fast_hotpaths(backend="rust"):
        for mat_name, mat_cls, vol in materials:
            off_list = base_offsets + (valid18_extra if mat_cls == "SHIFTED_18" else [])
            for off_lbl, _off_signed, prop_uv_ab in off_list:
                for d_lbl in ("A_to_B", "B_to_A"):
                    n_rows += 1
                    rev = (d_lbl == "B_to_A")
                    vy_d = vol[::-1].copy() if rev else vol
                    p_uv = (-prop_uv_ab) if rev else prop_uv_ab
                    prop_d = cv.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                    sa = cv._build_surface_grid("A", vy_d, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                    sb = cv._build_surface_grid("B", vy_d, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                    tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                    _, ma, mb = r10_10.trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
                    vs = r10_10.make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
                    sa0, sb0, _ = r10_10.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                    cid = f"R1010_w{j:02d}_{mat_name}_{off_lbl}_{d_lbl}"
                    _res, calls = _eval_with_tap(vs, sa0, sb0, tgt, prop_d, sd=sd, ma=ma, mb=mb, n_null=2)
                    n_calls += len(calls)
                    row_trig = [c for c in calls if c["triggered_1e6"]]
                    for c in calls:
                        if c["ratio_A"] < min_ratio_a:
                            min_ratio_a = c["ratio_A"]
                        if c["ratio_B"] < min_ratio_b:
                            min_ratio_b = c["ratio_B"]
                        if c["min_eig_A"] / c["eps"] < min_eig_a_over_eps:
                            min_eig_a_over_eps = c["min_eig_A"] / c["eps"]
                        if c["ratio_A"] < 1e-4:
                            worst_calls.append({"case_id": cid, **c})
                    if row_trig:
                        # Re-evaluate in pure Python at full n_null=99
                        cmp_rec = _eval_full_compare_strict_vs_1e6(vs, sa0, sb0, tgt, prop_d, sd=sd, ma=ma, mb=mb)
                        triggered_rows.append({
                            "case_id": cid,
                            "block": "F1010_flat_proposal_crossed",
                            "material": mat_name,
                            "offset_label": off_lbl,
                            "direction": d_lbl,
                            "n_calls_total": len(calls),
                            "n_calls_triggered_1e6": len(row_trig),
                            "n_calls_triggered_1e8": sum(1 for c in calls if c["triggered_1e8"]),
                            "n_calls_triggered_1e9": sum(1 for c in calls if c["triggered_1e9"]),
                            "n_calls_clipped_A": sum(1 for c in calls if c["clipped_A"]),
                            "min_ratio_A_on_row": min(c["ratio_A"] for c in calls),
                            "full_n99_compare": cmp_rec,
                        })
    return {
        "worker": f"flat_w{j:02d}",
        "n_rows": n_rows,
        "n_calls": n_calls,
        "min_ratio_A": min_ratio_a,
        "min_ratio_B": min_ratio_b,
        "min_eig_A_over_eps": min_eig_a_over_eps,
        "triggered_rows": triggered_rows,
        "worst_calls_lt_1e4": worst_calls,
    }


def _curved_worker(p_idx: int) -> dict[str, Any]:
    os.environ["RAYON_NUM_THREADS"] = "1"
    cv = r10_10.load_coscientist_verifier_readonly()
    fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[p_idx % 2]
    parent_c = r10_10.materialize_continuous_parent_source(experiment_ns=r10_10.EXP_NS_10_9_CONTINUOUS_PARENTS, source_idx=p_idx, texture_family=fam)

    n_rows = 0
    n_calls = 0
    min_ratio_a = float("inf")
    min_ratio_b = float("inf")
    min_eig_a_over_eps = float("inf")
    triggered_rows: list[dict[str, Any]] = []
    worst_calls: list[dict[str, Any]] = []

    def _run_scene(block: str, sc: Any, mat_lbl: str, off_lbl: str, vol_override=None, prop_shift_uv=None) -> None:
        nonlocal n_rows, n_calls, min_ratio_a, min_ratio_b, min_eig_a_over_eps
        vol_c = (sc.sig_vol + sc.noise_vol_1) if vol_override is None else vol_override
        if vol_override is None:
            obs_ab = r10_10.observe_immutable_scene(sc, "common_noise_volume")
        else:
            sc_ov = dataclasses.replace(sc, sig_vol=vol_c, noise_vol_1=np.zeros_like(vol_c))
            obs_ab = r10_10.observe_immutable_scene(sc_ov, "common_noise_volume")
        obs_ba = r10_10._reverse_scene_same_acquisition(sc, vol_c, float(sc.pitch_um))
        vs_c = r10_10.make_unified_dense_ray_sampler(vol_c, vol_c, pitch_um=float(sc.pitch_um))
        for d_lbl, obs_d in (("A_to_B", obs_ab), ("B_to_A", obs_ba)):
            n_rows += 1
            prop_d = obs_d["proposal"]
            tgt = obs_d["target_mask"]
            ma_b, mb_b = obs_d["buffered_src_mask"], obs_d["buffered_dst_mask"]
            if prop_shift_uv is not None:
                sh_v = (-prop_shift_uv) if d_lbl == "B_to_A" else prop_shift_uv
                prop_d = dataclasses.replace(prop_d, trans_um=np.asarray(prop_d.trans_um, dtype=np.float64) + sh_v)
                _, ma_b, mb_b = r10_10.trace_buffered_target_evaluation_voxels(obs_d["surface_src"], obs_d["surface_dst"], tgt, prop_d)
            sa0, sb0, _ = r10_10.reobserve_surfaces_with_unified_ray_d0(vs_c, obs_d["surface_src"], obs_d["surface_dst"])
            cid = f"{sc.scene_id}_{off_lbl}_{d_lbl}"
            _res, calls = _eval_with_tap(vs_c, sa0, sb0, tgt, prop_d, sd=int(sc.surrogate_seed), ma=ma_b, mb=mb_b, n_null=2)
            n_calls += len(calls)
            row_trig = [c for c in calls if c["triggered_1e6"]]
            for c in calls:
                if c["ratio_A"] < min_ratio_a:
                    min_ratio_a = c["ratio_A"]
                if c["ratio_B"] < min_ratio_b:
                    min_ratio_b = c["ratio_B"]
                if c["min_eig_A"] / c["eps"] < min_eig_a_over_eps:
                    min_eig_a_over_eps = c["min_eig_A"] / c["eps"]
                if c["ratio_A"] < 1e-4:
                    worst_calls.append({"case_id": cid, **c})
            if row_trig:
                cmp_rec = _eval_full_compare_strict_vs_1e6(vs_c, sa0, sb0, tgt, prop_d, sd=int(sc.surrogate_seed), ma=ma_b, mb=mb_b)
                triggered_rows.append({
                    "case_id": cid,
                    "block": block,
                    "material": mat_lbl,
                    "offset_label": off_lbl,
                    "direction": d_lbl,
                    "n_calls_total": len(calls),
                    "n_calls_triggered_1e6": len(row_trig),
                    "n_calls_triggered_1e8": sum(1 for c in calls if c["triggered_1e8"]),
                    "n_calls_triggered_1e9": sum(1 for c in calls if c["triggered_1e9"]),
                    "n_calls_clipped_A": sum(1 for c in calls if c["clipped_A"]),
                    "min_ratio_A_on_row": min(c["ratio_A"] for c in calls),
                    "full_n99_compare": cmp_rec,
                })

    with enable_round10_fast_hotpaths(backend="rust"):
        orig_cells = [
            (0, 8.640, "separated_dz2p50", 0.0, "CORRECT", 18.0, False, 1.00, "blockC_separated_CORRECT"),
            (1, 9.362, "separated_dz2p50", 0.0, "NO_CORRESPONDENCE", 0.0, True, 1.00, "blockC_separated_UNREL"),
            (2, 8.640, "tilted_partial_overlap", 0.0, "CORRECT", 18.0, False, 1.08, "blockC_tilted_spb108_CORRECT"),
            (3, 9.362, "asymmetric_pinch_fold", 14.0, "WRONG", 34.0, False, 1.00, "blockC_pinch14_WRONG"),
        ]
        for cid_i, pitch, og, fz, intend, jmp, is_u, spb, mlbl in orig_cells:
            ta_g, tu_g = r10_10._resample_continuous_parent_to_pitch(parent_c, pitch)
            sc = r10_10.materialize_immutable_3d_scene(
                scene_id=f"{parent_c.parent_source_id}_c{cid_i:02d}_{og}_{intend}",
                experiment_ns=r10_10.EXP_NS_10_9_CONTINUOUS_PARENTS, source_id=p_idx, cell_id=cid_i,
                parent_source_id=parent_c.parent_source_id, regime=f"cparent_{og}", intended_variant=intend,
                texture_family=parent_c.texture_family, overlap_geom=og, pitch_um=pitch, direction="A_to_B",
                target_shape="disk", target_radius_um=95.0, jump_um=jmp, is_unrelated=is_u, is_pure_noise=False,
                noise_std=0.40, bg_rot_rad=parent_c.bg_rot_rad, bg_warp_amp_um=parent_c.bg_warp_amp_um,
                local_rot_rad=math.radians(7.0 if p_idx % 2 == 0 else -7.0), local_shear=(0.05 if p_idx % 2 == 0 else -0.05),
                sample_pitch_b_factor=spb, fold_z_amp_um=(fz if p_idx % 2 == 0 else -fz),
                fold_lat_amp_um=0.0, gap_frac=0.0, pre_sampled_textures=(ta_g, tu_g),
                fixed_bg_params={"bg_trans": parent_c.bg_trans, "jump_dir": parent_c.jump_dir, "shape_ang": parent_c.shape_ang},
            )
            _run_scene("C1010_curved_blockC", sc, mlbl, "native_surr_prop")

        gentle_cells = [
            (10, 9.362, 3.5, "CORRECT", 18.0, "gentle_pinch3p5_CORRECT"),
            (11, 9.362, 3.5, "WRONG", 34.0, "gentle_pinch3p5_WRONG"),
            (12, 9.362, 7.0, "CORRECT", 18.0, "gentle_pinch7p0_CORRECT"),
            (13, 9.362, 7.0, "WRONG", 34.0, "gentle_pinch7p0_WRONG"),
        ]
        for cid_i, pitch, fz, intend, jmp, mlbl in gentle_cells:
            ta_g, tu_g = r10_10._resample_continuous_parent_to_pitch(parent_c, pitch)
            sc = r10_10.materialize_immutable_3d_scene(
                scene_id=f"{parent_c.parent_source_id}_g{cid_i:02d}_pinch{fz:g}_{intend}",
                experiment_ns=r10_10.EXP_NS_10_10_CURVED_GENTLE, source_id=p_idx, cell_id=cid_i,
                parent_source_id=parent_c.parent_source_id, regime="cparent_asymmetric_pinch_fold", intended_variant=intend,
                texture_family=parent_c.texture_family, overlap_geom="asymmetric_pinch_fold", pitch_um=pitch, direction="A_to_B",
                target_shape="disk", target_radius_um=95.0, jump_um=jmp, is_unrelated=False, is_pure_noise=False,
                noise_std=0.40, bg_rot_rad=parent_c.bg_rot_rad, bg_warp_amp_um=parent_c.bg_warp_amp_um,
                local_rot_rad=math.radians(7.0 if p_idx % 2 == 0 else -7.0), local_shear=(0.05 if p_idx % 2 == 0 else -0.05),
                sample_pitch_b_factor=1.00, fold_z_amp_um=(fz if p_idx % 2 == 0 else -fz),
                fold_lat_amp_um=0.0, gap_frac=0.0, pre_sampled_textures=(ta_g, tu_g),
                fixed_bg_params={"bg_trans": parent_c.bg_trans, "jump_dir": parent_c.jump_dir, "shape_ang": parent_c.shape_ang},
            )
            _run_scene("C1010_gentler_pinch_series", sc, mlbl, "native_surr_prop")

        pitch_cc = 8.640 if p_idx % 2 == 0 else 9.362
        ta_g, tu_g = r10_10._resample_continuous_parent_to_pitch(parent_c, pitch_cc)
        sc_u = r10_10.materialize_immutable_3d_scene(
            scene_id=f"{parent_c.parent_source_id}_curved_common80_var",
            experiment_ns=r10_10.EXP_NS_10_10_CURVED_GENTLE, source_id=p_idx, cell_id=20,
            parent_source_id=parent_c.parent_source_id, regime="cparent_tilted_partial_overlap", intended_variant="NO_CORRESPONDENCE",
            texture_family=parent_c.texture_family, overlap_geom="tilted_partial_overlap", pitch_um=pitch_cc, direction="A_to_B",
            target_shape="disk", target_radius_um=95.0, jump_um=0.0, is_unrelated=True, is_pure_noise=False,
            noise_std=0.40, bg_rot_rad=parent_c.bg_rot_rad, bg_warp_amp_um=parent_c.bg_warp_amp_um,
            local_rot_rad=math.radians(7.0 if p_idx % 2 == 0 else -7.0), local_shear=(0.05 if p_idx % 2 == 0 else -0.05),
            sample_pitch_b_factor=1.08, fold_z_amp_um=0.0, fold_lat_amp_um=0.0, gap_frac=0.0,
            pre_sampled_textures=(ta_g, tu_g),
            fixed_bg_params={"bg_trans": parent_c.bg_trans, "jump_dir": parent_c.jump_dir, "shape_ang": parent_c.shape_ang},
        )
        rng_cc = r10_10.spawn_role_rngs_10_10(r10_10.EXP_NS_10_10_CURVED_GENTLE, source_id=p_idx, cell_id=20)
        nz_c, ny_c, nx_c = sc_u.sig_vol.shape
        c_2d = cv._generate_2d_texture_field(rng_cc["common"], fam, ny_c, nx_c, pitch_cc, fiber_angle_rad=float(rng_cc["common"].uniform(0, math.pi)))
        vol_cc = math.sqrt(0.8) * np.broadcast_to(c_2d[None, :, :], (nz_c, ny_c, nx_c)) + math.sqrt(0.2) * sc_u.sig_vol + sc_u.noise_vol_1
        for off_c in (0.0, 12.5, 18.0, 34.0):
            sh_uv = np.array([off_c, 0.0], dtype=np.float64)
            _run_scene("C1010_curved_common80_proposal_stress", sc_u, "curved_tilted_spb108_common80_var", f"shift_+{off_c:g}x", vol_override=vol_cc, prop_shift_uv=sh_uv)

    return {
        "worker": f"curved_p{p_idx:02d}",
        "n_rows": n_rows,
        "n_calls": n_calls,
        "min_ratio_A": min_ratio_a,
        "min_ratio_B": min_ratio_b,
        "min_eig_A_over_eps": min_eig_a_over_eps,
        "triggered_rows": triggered_rows,
        "worst_calls_lt_1e4": worst_calls,
    }


def main() -> int:
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_flat_worker, j) for j in range(8)] + [pool.submit(_curved_worker, p) for p in range(4)]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda x: x["worker"])

    # Cross-check committed Round 10.10 CSV row count & triggered rows
    csv_rows: dict[str, dict[str, str]] = {}
    if R10_10_CSV.exists():
        with R10_10_CSV.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["method"] == "exp1010_m3_physical_anchor_shadow":
                    csv_rows[r["case_id"]] = r

    n_rows_tot = sum(r["n_rows"] for r in results)
    n_calls_tot = sum(r["n_calls"] for r in results)
    trig_rows = [tr for r in results for tr in r["triggered_rows"]]
    worst_calls = sorted([wc for r in results for wc in r["worst_calls_lt_1e4"]], key=lambda c: c["ratio_A"])
    for tr in trig_rows:
        cr = csv_rows.get(tr["case_id"])
        if cr is not None:
            tr["committed_csv_verdict"] = cr["verdict"]
            tr["committed_csv_reason"] = cr["reason"]
            tr["matches_committed_csv_verdict"] = bool(tr["full_n99_compare"]["routed_1e6_verdict"] == cr["verdict"])

    n_verdict_flips = sum(1 for tr in trig_rows if tr["full_n99_compare"]["verdict_changed"])
    n_reason_flips = sum(1 for tr in trig_rows if tr["full_n99_compare"]["reason_changed"])
    n_calls_trig_1e6 = sum(tr["n_calls_triggered_1e6"] for tr in trig_rows)
    n_calls_trig_1e8 = sum(tr["n_calls_triggered_1e8"] for tr in trig_rows)
    n_calls_trig_1e9 = sum(tr["n_calls_triggered_1e9"] for tr in trig_rows)
    n_calls_clipped_a = sum(tr["n_calls_clipped_A"] for tr in trig_rows)

    report = {
        "schema_version": "round10_11_envelope_conditioning_audit_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fresh_entropy_drawn": False,
        "reserved_roots_touched": False,
        "singular_rel_eig_thr": SINGULAR_REL_EIG_THR,
        "committed_csv_exp1010_rows": len(csv_rows),
        "audited_exp1010_rows": n_rows_tot,
        "total_envelope_calls": n_calls_tot,
        "min_eig_A_over_max_eig_A_global": min(r["min_ratio_A"] for r in results),
        "min_eig_B_over_max_eig_B_global": min(r["min_ratio_B"] for r in results),
        "min_eig_A_over_eps_global": min(r["min_eig_A_over_eps"] for r in results),
        "rows_triggered_at_1e6": len(trig_rows),
        "calls_triggered_at_1e6": n_calls_trig_1e6,
        "calls_triggered_at_1e8": n_calls_trig_1e8,
        "calls_triggered_at_1e9": n_calls_trig_1e9,
        "calls_with_min_eig_A_below_eps": n_calls_clipped_a,
        "verdict_flips_at_1e6": n_verdict_flips,
        "reason_flips_at_1e6": n_reason_flips,
        "triggered_rows_detail": trig_rows,
        "smallest_20_ratio_A_calls": worst_calls[:20],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("triggered_rows_detail", "smallest_20_ratio_A_calls")}, indent=2))
    if trig_rows:
        print("TRIGGERED_ROWS:", json.dumps(trig_rows, indent=2))
    print(f"WROTE {OUT_PATH} ({hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
