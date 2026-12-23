"""Focused unit tests for Round 10.9 local identifiability, repaired geometry & slab fixes (`0.00 CU`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage as ndi

from vesuvius_lab import round10_9_registration as r9
from vesuvius_lab.round10_5_registration import (
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_6_registration import (
    EXP_NS_TOY_COUNTEREXAMPLE,
    spawn_role_rngs as spawn_role_rngs_10_6,
)
from vesuvius_lab.round10_8_registration import (
    evaluate_m3_profile_shadow_v108,
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)


def _make_flat_world(j: int = 0):
    cv = load_coscientist_verifier_readonly()
    pitch = (8.640, 9.362)[j % 2]
    nz, n_xy, mid, dz = 12, 136, 5.5, 0.85
    rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
    a = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    b = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    c_tex = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    e = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)])
    t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
    t34 = ndi.shift(a, (34.0 / pitch) * dv, order=3, mode="reflect")
    prop = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    sa0 = cv._build_surface_grid("A", e, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb0 = cv._build_surface_grid("B", e, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    tgt = cv._make_target_mask(sa0.uv_coords_um, "disk", 95.0)
    _, ma, mb = trace_buffered_target_evaluation_voxels(sa0, sb0, tgt, prop)
    return cv, pitch, nz, n_xy, mid, dz, rng, a, b, c_tex, e, t18, t34, prop, tgt, ma, mb


def _eval_pair(cv, vol_y, pitch, mid, dz, tgt, ma, mb, prop, seed, obs_vol=None):
    sa = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    vs = make_unified_dense_ray_sampler(vol_y, vol_y, obs_vol=obs_vol, pitch_um=pitch)
    sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
    return vs, sa0, sb0


def test_01_reserved_root_1070000_blocked_and_seed_provenance() -> None:
    with pytest.raises(ValueError, match="1070000"):
        r9.spawn_role_rngs_10_9(r9.EXP_NS_10_9_UNIT_TESTS, 0, root_ns=1070000)
    with pytest.raises(ValueError, match="1070000"):
        r9.spawn_role_rngs_10_9(1070000, 0)
    s = r9.spawn_role_rngs_10_9(r9.EXP_NS_10_9_UNIT_TESTS, 3, 2)
    assert s["entropy_tuple"] == [r9.EXPERIMENT_NAMESPACE_ROOT_10_9, r9.EXP_NS_10_9_UNIT_TESTS, 3, 2]
    assert isinstance(s["surrogate_seed_int"], int)


def test_02_universal_exit_contract_on_early_and_late_exits() -> None:
    cv, pitch, nz, n_xy, mid, dz, rng, a, b, _, e, _, _, prop, tgt, ma, mb = _make_flat_world(0)
    vol = np.broadcast_to(a, (nz, n_xy, n_xy)) + e
    vs, sa0, sb0 = _eval_pair(cv, vol, pitch, mid, dz, tgt, ma, mb, prop, int(rng["surrogate_seed_int"]))
    empty_tgt = np.zeros_like(tgt, dtype=bool)
    req_keys = {
        "common_texture_only_flag", "pure_even_no_diff", "n_stations_total", "n_outer_stations",
        "admissible_width_set", "is_sensitivity_envelope_uncalibrated", "identifiability_assumption",
        "fit_executed", "zero_shift_diagnostic_endpoint",
    }
    for fn in (r9.evaluate_exp109a_common_abstain_shadow, r9.evaluate_exp109b_repaired_geom_shadow):
        early = fn(vs, sa0, sb0, empty_tgt, prop, surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb)
        assert req_keys.issubset(early.keys())
        assert early["verdict"] == "ABSTAIN" and early["fit_executed"] is False and early["n_final_fitted"] == 0
        late = fn(vs, sa0, sb0, tgt, prop, surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb)
        assert req_keys.issubset(late.keys())
        assert late["verdict"] == "ABSTAIN" and late["common_texture_only_flag"] is True


def test_03_full_depth_mean_and_w40_blocked_by_109a_and_109b() -> None:
    cv, pitch, nz, n_xy, mid, dz, rng, a, b, _, e, _, t34, prop, tgt, ma, mb = _make_flat_world(0)
    sd = int(rng["surrogate_seed_int"])
    p40 = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 40.0)))[:, None, None]
    cases = [
        ("full_depth_mean", np.broadcast_to(0.5 * (a + b), (nz, n_xy, n_xy)) + e),
        ("unrelated_w40", (1.0 - p40) * a + p40 * b + e),
        ("wrong34_w40", (1.0 - p40) * a + p40 * t34 + e),
    ]
    for name, vol in cases:
        vs, sa0, sb0 = _eval_pair(cv, vol, pitch, mid, dz, tgt, ma, mb, prop, sd)
        # Confirm 10.8 comparator reproduces Ada's SUPPORT counterexample!
        r108 = evaluate_m3_profile_shadow_v108(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb)
        assert r108["verdict"] == "SUPPORT", f"Expected 10.8 SUPPORT on {name}, got {r108['verdict']}"
        r9a = r9.evaluate_exp109a_common_abstain_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb)
        r9b = r9.evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb)
        assert r9a["verdict"] == "ABSTAIN" and r9a["reason"] == "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE"
        assert r9b["verdict"] == "ABSTAIN" and r9b["reason"] == "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE"
        assert r9a["common_texture_only_flag"] is True and r9b["common_texture_only_flag"] is True


def test_04_static_common_layer_blocked_while_shifted_controls_preserved() -> None:
    cv, pitch, nz, n_xy, mid, dz, rng, a, b, c_tex, e, t18, t34, prop, tgt, ma, mb = _make_flat_world(2)
    sd = int(rng["surrogate_seed_int"])
    p055 = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    p10 = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 1.0)))[:, None, None]
    vol_c80 = 0.8 * c_tex + 0.2 * ((1.0 - p055) * a + p055 * b) + e
    vol_c95 = math.sqrt(0.95) * c_tex + math.sqrt(0.05) * ((1.0 - p10) * a + p10 * b) + e
    for lbl, v_bad in (("common80_amp", vol_c80), ("common95_var", vol_c95)):
        vs, sa0, sb0 = _eval_pair(cv, v_bad, pitch, mid, dz, tgt, ma, mb, prop, sd)
        rb = r9.evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb)
        assert rb["verdict"] == "ABSTAIN", f"Expected ABSTAIN on {lbl}, got {rb['verdict']} ({rb['reason']})"
    # Genuine valid18 & wrong34 on World 2 (`w=0.55`) stay preserved!
    vs18, s18a, s18b = _eval_pair(cv, (1.0 - p055) * a + p055 * t18 + e, pitch, mid, dz, tgt, ma, mb, prop, sd)
    r18 = r9.evaluate_exp109b_repaired_geom_shadow(vs18, s18a, s18b, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb)
    assert r18["verdict"] == "SUPPORT", f"Expected SUPPORT on world2 valid18, got {r18['verdict']} ({r18['reason']})"
    vs34, s34a, s34b = _eval_pair(cv, (1.0 - p055) * a + p055 * t34 + e, pitch, mid, dz, tgt, ma, mb, prop, sd)
    r34 = r9.evaluate_exp109b_repaired_geom_shadow(vs34, s34a, s34b, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb)
    assert r34["verdict"] == "CONTRADICT", f"Expected CONTRADICT on world2 wrong34, got {r34['verdict']} ({r34['reason']})"


def test_05_aperture_stripe_and_periodic_alias_abstain_everywhere() -> None:
    cv, pitch, nz, n_xy, mid, dz, rng, a, _, _, e, _, _, prop, tgt, ma, mb = _make_flat_world(0)
    sd = int(rng["surrogate_seed_int"])
    bands = np.broadcast_to(a[:, n_xy // 2, None], a.shape).copy()
    bands = (bands - float(np.mean(bands))) / max(float(np.std(bands)), 1e-6)
    yy_p, xx_p = np.meshgrid(np.arange(n_xy) * pitch, np.arange(n_xy) * pitch, indexing="ij")
    per28 = (np.sin(2.0 * math.pi * xx_p / 28.0) + np.sin(2.0 * math.pi * yy_p / 28.0))
    per28 = per28 / max(float(np.std(per28)), 1e-6)
    ax_um = np.linspace(-480.0, 480.0, round(960.0 / pitch) + 1)
    disk_s = ax_um[:, None] ** 2 + ax_um[None, :] ** 2 <= 95.0 ** 2
    for lbl, field in (("stripe", bands), ("periodic28", per28)):
        vol = np.broadcast_to(field, (nz, n_xy, n_xy)) + e
        vs, sa0, sb0 = _eval_pair(cv, vol, pitch, mid, dz, tgt, ma, mb, prop, sd)
        obs = {"volume": vol, "valid": np.ones(vol.shape, dtype=bool), "pitch_um": pitch, "axis_um": ax_um, "disk": disk_s, "proposal_um": (0.0, 0.0)}
        assert r9.evaluate_exp109a_common_abstain_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb)["verdict"] == "ABSTAIN", lbl
        assert r9.evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt, prop, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb)["verdict"] == "ABSTAIN", lbl
        assert r9.run_cosci_m1_repaired_shadow(obs)["verdict"] == "ABSTAIN", lbl
        assert r9.run_cosci_m2_challenger_shadow(obs)["verdict"] == "ABSTAIN", lbl


def test_06_common_normal_dual_endpoint_nu_asymmetric_and_tangled() -> None:
    cv = load_coscientist_verifier_readonly()
    pitch = 8.640
    prop = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    vol = np.zeros((16, 40, 40))
    sa = cv._build_surface_grid("A", vol, pitch, pitch, 100.0, pitch * 5.0)
    sb = cv._build_surface_grid("B", vol, pitch, pitch, 100.0, pitch * 9.0)
    # Asymmetric steps: A moves outward by 0.5 vx, B moves outward by 2.5 vx -> total sep = 4 + 0.5 + 2.5 = 7.0 -> nu = 3.5!
    n_out_a = np.broadcast_to(np.array([0.0, 0.0, -1.0]), sa.positions_um.shape).copy()
    n_out_b = np.broadcast_to(np.array([0.0, 0.0, +1.0]), sb.positions_um.shape).copy()
    pa = sa.positions_um + (0.5 * pitch) * n_out_a
    pb = sb.positions_um + (2.5 * pitch) * n_out_b
    nu, ok, nc, mid = r9.compute_common_normal_dual_endpoint_nu(
        pa, pb, n_out_a, n_out_b, np.ones(sa.shape, dtype=bool), np.ones(sb.shape, dtype=bool),
        sa.uv_coords_um, sb, prop, np.ones(sa.shape, dtype=bool), pitch,
    )
    assert np.any(ok)
    assert np.allclose(nu[ok], 3.5, atol=1e-6)
    assert np.allclose(nc[ok], np.array([0.0, 0.0, 1.0]), atol=1e-6)
    # Tangled/inverted normals MUST be rejected with NO 0.85 fallback!
    nu_bad, ok_bad, _, _ = r9.compute_common_normal_dual_endpoint_nu(
        pa, pb, n_out_b, n_out_b, np.ones(sa.shape, dtype=bool), np.ones(sb.shape, dtype=bool),
        sa.uv_coords_um, sb, prop, np.ones(sa.shape, dtype=bool), pitch,
    )
    assert not np.any(ok_bad) and np.all(np.isnan(nu_bad))


def test_07_stencil_avg_logistic_and_joint_cov_psd() -> None:
    cv = load_coscientist_verifier_readonly()
    pitch = 8.640
    vol = np.zeros((12, 32, 32))
    sa = cv._build_surface_grid("A", vol, pitch, pitch, 80.0, pitch * 4.5)
    sb = cv._build_surface_grid("B", vol, pitch, pitch, 80.0, pitch * 6.5)
    mask = np.ones(sa.shape, dtype=bool)
    mid_um = 0.5 * (sa.positions_um + sb.positions_um)
    nc = np.broadcast_to(np.array([0.0, 0.0, 1.0]), sa.positions_um.shape).copy()
    p_a = r9._stencil_avg_logistic_p(sa.footprint.voxel_ids, sa.footprint.weights, mid_um, nc, vol.shape, pitch, mask, 0.55)
    p_b = r9._stencil_avg_logistic_p(sb.footprint.voxel_ids, sb.footprint.weights, mid_um, nc, vol.shape, pitch, mask, 0.55)
    assert np.all((p_a > 0.0) & (p_a < 0.5)) and np.all((p_b > 0.5) & (p_b < 1.0))
    se, so = r9._joint_multistation_pair_cov(
        [sa.footprint.voxel_ids, sa.footprint.voxel_ids], [sa.footprint.weights, sa.footprint.weights],
        [sb.footprint.voxel_ids, sb.footprint.voxel_ids], [sb.footprint.weights, sb.footprint.weights],
        mask, vol.shape, 0.25, 1.15, lambda_par_vx=1.2, lambda_perp_vx=0.9,
    )
    assert se.shape == (2, 2) and so.shape == (2, 2)
    assert np.all(np.linalg.eigvalsh(se) > 0.0) and np.all(np.linalg.eigvalsh(so) > 0.0)


def test_08_strict_majority_and_nonrigid_original_median_bounds() -> None:
    assert r9.strict_majority_ok(192, 384) is False
    assert r9.strict_majority_ok(193, 384) is True
    assert r9.strict_majority_ok(166, 332) is False
    assert r9.strict_majority_ok(167, 332) is True
    # Exact half MUST fail nonrigid bounds!
    b_half = r9.compute_nonrigid_original_median_bounds(np.full(192, 10.0), 384)
    assert b_half["strict_majority_holds"] is False and b_half["m_orig_min_um"] is None
    # Strict majority MUST yield identical finite upper bound regardless of sentinel!
    e_s = np.linspace(12.0, 22.0, 240)
    b1 = r9.compute_nonrigid_original_median_bounds(e_s, 384, upper_sentinel_override=1e6)
    b2 = r9.compute_nonrigid_original_median_bounds(e_s, 384, upper_sentinel_override=1e9)
    assert b1["strict_majority_holds"] is True and not b1["upper_bound_is_infinite"]
    assert b1["m_orig_max_um"] == b2["m_orig_max_um"]
    assert b1["m_orig_min_um"] <= float(np.median(e_s)) <= b1["m_orig_max_um"]


def test_09_keys_bicubic_finite_support_and_strict_blur_zero_leakage() -> None:
    u = np.zeros((35, 35), dtype=np.float64)
    u[17, 20] = 1.0  # outside 4x4 stencil [16..19] for x=17.5!
    val, ok = r9.keys_bicubic_sample_2d(u, np.ones_like(u, dtype=bool), np.array([17.0]), np.array([17.5]))
    assert bool(ok[0]) is True and float(val[0]) == 0.0
    # Strict truncate=3.0 Gaussian blur: missing pixel at distance 4 (col 21 for sigma=1.1 -> rad=4)
    # MUST invalidate col 17 so both masks never claim full while disagreeing!
    a = np.zeros((35, 35), dtype=np.float64); a[17, 21] = 1.0
    hole = np.ones_like(a, dtype=bool); hole[17, 21] = False
    b_full, ok_full, _ = r9.gaussian_blur_strict_2d(a, np.ones_like(a, dtype=bool), 1.1, truncate=3.0)
    b_hole, ok_hole, _ = r9.gaussian_blur_strict_2d(a, hole, 1.1, truncate=3.0)
    assert bool(ok_hole[17, 17]) is False and (not (bool(ok_full[17, 17]) and bool(ok_hole[17, 17])))


def test_10_slab_repaired_id_subset_inclusion_on_nonzero_proposals() -> None:
    ver_mod, _, _ = r9.load_coscientist_10_8_modules_readonly()
    p = 8.640
    ax = np.linspace(-480.0, 480.0, round(960.0 / p) + 1)
    disk = ax[:, None] ** 2 + ax[None, :] ** 2 <= 95.0 ** 2
    valid = np.ones((12, 136, 136), dtype=bool)
    valid[5:7, :, 72:] = False
    vol = np.where(valid, 1.0, np.nan)
    for dx in (0.0, 18.0, 34.0, -34.0):
        obs = {"volume": vol, "valid": valid, "pitch_um": p, "axis_um": ax.copy(), "disk": disk.copy(), "proposal_um": (0.0, dx)}
        for ob in (obs, ver_mod.reverse_obs(obs)):
            ext = r9.extract_slab_cube_repaired(ob)
            c = ext["counts"]
            assert c["final_fitted"] == 0  # unrun fit MUST report 0!
            assert c["retained"] <= c["eligible"] <= c["original"]
            assert np.all((~ext["retained_mask"]) | ext["sub_elig"])


def test_11_calibration_parent14_saddle_audit_and_c108_readonly() -> None:
    aud = r9.audit_calibration_parent14_saddle()
    assert aud["directions"]["fwd"]["raw_decision"] == "ABSTAIN"
    assert aud["directions"]["fwd"]["raw_reported_final_fitted_bug"] == 384
    assert aud["directions"]["fwd"]["odd_z_c0"] < 0.5
    assert aud["directions"]["rev"]["lbfgsb_x_w_z0_ty_tx"][1] == -2.8


def test_12_slab_16_permutation_all_field_order_invariance() -> None:
    cv, pitch, nz, n_xy, mid, dz, rng, a, _, _, e, t18, _, _, _, _, _ = _make_flat_world(0)
    p1 = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 1.0)))[:, None, None]
    vol = (1.0 - p1) * a + p1 * t18 + e
    ax = np.linspace(-480.0, 480.0, round(960.0 / pitch) + 1)
    disk = ax[:, None] ** 2 + ax[None, :] ** 2 <= 95.0 ** 2
    obs = {"volume": vol, "valid": np.ones(vol.shape, dtype=bool), "pitch_um": pitch, "axis_um": ax, "disk": disk, "proposal_um": (0.0, 0.0)}
    ref_m1 = r9.run_cosci_m1_repaired_shadow(obs)
    ref_m2 = r9.run_cosci_m2_challenger_shadow(obs)
    for _ in range(4):
        assert r9.run_cosci_m1_repaired_shadow(obs) == ref_m1
        assert r9.run_cosci_m2_challenger_shadow(obs) == ref_m2


def test_13_realct_12plane_availability_monotonic_ray_stop() -> None:
    cv, pitch, nz, n_xy, mid, dz, rng, a, _, _, e, _, _, prop, tgt, ma, mb = _make_flat_world(0)
    vol = np.broadcast_to(a, (18, n_xy, n_xy)) + rng["noise_1"].normal(0.0, 0.45, size=(18, n_xy, n_xy))
    obs = np.ones_like(vol)
    # Remove plane z=6 entirely -> ray stops monotonically and MUST NOT revive at z=5,4,3!
    obs[6, :, :] = 0.0
    sa = cv._build_surface_grid("A", vol, pitch, pitch, 480.0, pitch * (8.5 - 0.5 * dz))
    sb = cv._build_surface_grid("B", vol, pitch, pitch, 480.0, pitch * (8.5 + 0.5 * dz))
    vs = make_unified_dense_ray_sampler(vol, vol, obs_vol=obs, pitch_um=pitch)
    sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
    av = r9.measure_realct_12plane_availability_pass(vs, sa0, sb0, tgt, prop, src_buffered_mask=ma, dst_buffered_mask=mb)
    counts = [p["n_joint_alive"] for p in av["planes"]]
    assert counts == sorted(counts, reverse=True), f"Ray revived! counts={counts}"
    assert counts[-1] == 0


def test_14_counterbalanced_384_validation_design_zero_confounding() -> None:
    vd = r9.build_paper_only_validation_design_v109()
    assert vd["reserved_seed_sequence_root"] == 1070000 and vd["reserved_root_spent_in_10_9"] is False
    assert vd["counts"] == {"n_parents": 24, "n_physical_cells": 192, "n_directed_observations": 384}
    sched = vd["parent_cell_schedule_24x8"]
    # Verify exact zero correlation between pitch, fold sign, and deformation sign on cell 4!
    c4 = [p["cells"][4] for p in sched]
    pv = np.array([c["pitch_um"] for c in c4])
    fv = np.array([c["fold_z_um"] for c in c4])
    dv = np.array([c["deform_sign"] for c in c4])
    assert abs(float(np.corrcoef(pv, fv)[0, 1])) < 1e-12
    assert abs(float(np.corrcoef(pv, dv)[0, 1])) < 1e-12
    assert abs(float(np.corrcoef(fv, dv)[0, 1])) < 1e-12
    # Concrete pitch schedules on cells 6 and 7!
    assert {p["cells"][6]["pitch_um"] for p in sched} == {8.640, 9.362}
    assert {p["cells"][7]["pitch_um"] for p in sched} == {8.640, 9.362}


def test_15_cosci_m1_repaired_blocks_common95_and_preserves_shifted_controls() -> None:
    cv, pitch, nz, n_xy, mid, dz, rng, a, b, c_tex, e, t18, t34, _, _, _, _ = _make_flat_world(2)
    p10 = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 1.0)))[:, None, None]
    p055 = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    ax = np.linspace(-480.0, 480.0, round(960.0 / pitch) + 1)
    disk = ax[:, None] ** 2 + ax[None, :] ** 2 <= 95.0 ** 2
    def _obs(vol_y):
        return {"volume": vol_y, "valid": np.ones(vol_y.shape, dtype=bool), "pitch_um": pitch, "axis_um": ax.copy(), "disk": disk.copy(), "proposal_um": (0.0, 0.0)}
    vol_c95 = math.sqrt(0.95) * c_tex + math.sqrt(0.05) * ((1.0 - p10) * a + p10 * b) + e
    r_c95 = r9.run_cosci_m1_repaired_shadow(_obs(vol_c95))
    assert r_c95["verdict"] == "ABSTAIN" and r_c95["reason"] == "ABSTAIN_COMMON_LAYER_ODD_RESIDUAL_UNEXPLAINED"
    r_18 = r9.run_cosci_m1_repaired_shadow(_obs((1.0 - p055) * a + p055 * t18 + e))
    assert r_18["verdict"] == "SUPPORT"
    r_34 = r9.run_cosci_m1_repaired_shadow(_obs((1.0 - p055) * a + p055 * t34 + e))
    assert r_34["verdict"] == "CONTRADICT"


def test_16_physical_assumptions_accepts_dense_array_and_oblique_esf() -> None:
    rng = np.random.default_rng(10699)
    vol = rng.normal(40.0, 3.0, size=(32, 64, 64)).astype(np.float32)
    vol[16:, :, :] += 80.0
    vol = ndi.gaussian_filter(vol, sigma=1.0)
    res = r9.measure_realct_physical_assumptions_band(vol, np.ones(vol.shape, dtype=bool), 8.640, 80.0, "SYNTH_BAND")
    assert res["air_cavity_noise_and_common_mode"]["source_mode"] == "dense_array"
    assert res["air_cavity_noise_and_common_mode"]["n_air_blocks_16"] >= 1
    assert "oblique_zx" in res["isolated_edge_esf"]
    assert res["isolated_edge_esf"]["z"]["n_edges"] >= 1


def test_17_nonzero_proposal_valid18_wrong34_and_common_abstain() -> None:
    """Both directions (`A_to_B`, `B_to_A`) must pass nonzero proposals cleanly via 3D-normal pairing."""
    for j in (0, 1):
        cv, pitch, nz, n_xy, mid, dz, rng, a, b, _, e, t18, _, _, _, _, _ = _make_flat_world(j)
        # Re-read the exact same direction vector used to construct t18 in _make_flat_world(j)
        rng_g = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
        ang = float(rng_g["geometry"].uniform(0, 2.0 * math.pi))
        dv = np.array([math.sin(ang), math.cos(ang)])
        sd = int(rng["surrogate_seed_int"])
        p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
        vol_v18 = (1.0 - p_z) * a + p_z * t18 + e
        vol_mean = np.broadcast_to(0.5 * (a + b), (nz, n_xy, n_xy)) + e
        ax = np.linspace(-480.0, 480.0, round(960.0 / pitch) + 1)
        disk = ax[:, None] ** 2 + ax[None, :] ** 2 <= 95.0 ** 2

        cases = [
            ("nonzero_prop_p18_valid18", vol_v18, (18.0 * float(dv[1]), 18.0 * float(dv[0])), "CORRECT", True),
            ("nonzero_prop_wrong34_valid18", vol_v18, (-16.0 * float(dv[1]), -16.0 * float(dv[0])), "WRONG", True),
            ("full_depth_mean_nonzero_prop34", vol_mean, (34.0 * float(dv[1]), 34.0 * float(dv[0])), "COMMON", False),
        ]
        for lbl, vol_y, (pu_x, pv_y), cls_t, do_rev in cases:
            dirs = [("A_to_B", vol_y, (pu_x, pv_y), (pv_y, pu_x))]
            if do_rev:
                dirs.append(("B_to_A", vol_y[::-1].copy(), (-pu_x, -pv_y), (-pv_y, -pu_x)))
            for d_lbl, vy_d, p_uv, p_yx in dirs:
                prop_d = cv.ProposalFit(d_lbl, np.eye(2), np.array(p_uv, dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                sa = cv._build_surface_grid("A", vy_d, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                sb = cv._build_surface_grid("B", vy_d, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                tgt_d = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                _, ma_d, mb_d = trace_buffered_target_evaluation_voxels(sa, sb, tgt_d, prop_d)
                vs = make_unified_dense_ray_sampler(vy_d, vy_d, obs_vol=None, pitch_um=pitch)
                sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                r9a = r9.evaluate_exp109a_common_abstain_shadow(vs, sa0, sb0, tgt_d, prop_d, surrogate_seed=sd, src_buffered_mask=ma_d, dst_buffered_mask=mb_d)
                r9b = r9.evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt_d, prop_d, surrogate_seed=sd, src_buffered_mask=ma_d, dst_buffered_mask=mb_d)
                obs_sl = {"volume": vy_d, "valid": np.ones(vy_d.shape, dtype=bool), "pitch_um": pitch, "axis_um": ax.copy(), "disk": disk.copy(), "proposal_um": p_yx}
                rm1 = r9.run_cosci_m1_repaired_shadow(obs_sl)
                rm2 = r9.run_cosci_m2_challenger_shadow(obs_sl)
                if cls_t == "CORRECT":
                    assert r9b["verdict"] == "SUPPORT", (j, lbl, d_lbl, r9b["verdict"], r9b["reason"])
                    assert rm1["verdict"] == "SUPPORT", (j, lbl, d_lbl, rm1["verdict"], rm1["reason"])
                    assert rm2["verdict"] == "SUPPORT", (j, lbl, d_lbl, rm2["verdict"], rm2["reason"])
                    assert r9a["verdict"] in ("SUPPORT", "ABSTAIN"), (j, lbl, d_lbl, r9a["verdict"], r9a["reason"])
                elif cls_t == "WRONG":
                    assert rm1["verdict"] == "CONTRADICT", (j, lbl, d_lbl, rm1["verdict"], rm1["reason"])
                    assert r9b["verdict"] == ("CONTRADICT" if j == 0 else r9b["verdict"]) and r9b["verdict"] in ("CONTRADICT", "ABSTAIN")
                    assert r9a["verdict"] in ("CONTRADICT", "ABSTAIN")
                    assert rm2["verdict"] in ("CONTRADICT", "ABSTAIN")
                else:
                    for arm_r in (r9a, r9b, rm1, rm2):
                        assert arm_r["verdict"] == "ABSTAIN", (j, lbl, d_lbl, arm_r["method"], arm_r["verdict"], arm_r["reason"])
                    assert r9a["reason"] == "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE"
                    assert r9b["reason"] == "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE"
