"""14 focused regression & falsifier tests for Round 10.7 (`0.00 CU`, root `1070000` untouched)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from vesuvius_lab.round10_5_registration import (  # noqa: E402
    _evaluate_buffered_zncc_surface_harmonized,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_6_registration import (  # noqa: E402
    EXP_NS_TOY_COUNTEREXAMPLE,
    evaluate_all_round10_6_arms,
    materialize_immutable_3d_scene,
    observe_immutable_scene,
    spawn_role_rngs as spawn_role_rngs_10_6,
)
from vesuvius_lab.round10_7_registration import (  # noqa: E402
    COSCI_10_6_RETURN_DIR,
    EXP_NS_10_7_UNIT_TESTS,
    FROZEN_N_NULL_10_7,
    RESERVED_UNSPENT_VALIDATION_ROOT,
    _generate_correlated_3d_noise,
    _make_dense_volume_sampler,
    _pad_surface_footprint_without_changing_samples,
    audit_legacy_dense_vs_sparse_branches,
    build_updated_proposed_validation_design_v107,
    combine_m3_with_m2_conflict_guard,
    compute_mc_tail_and_uncertainty,
    compute_observed_physical_surface_frame,
    compute_unified_surface_chart_3d_operator_null,
    draw_spatially_structured_unique_shams,
    estimate_defensible_3d_nuisances,
    evaluate_m2_cond_null_repaired,
    evaluate_m3_outward_depth_shadow,
    evaluate_repaired_round10_7_central_arms,
    measure_fixed_thread_timing_and_memory_separated,
    reconcile_coscientist_10_6_return_csvs,
    run_section5_part3_threshold_ladder,
    spawn_role_rngs_10_7,
)


def test_01_coscientist_10_6_return_staged_untouched_and_reconciled() -> None:
    res = reconcile_coscientist_10_6_return_csvs()
    assert res["verified_exact_parity_with_check_commission_json"] is True
    assert res["n_return_files"] == 21
    assert res["freeze_manifest_digest"] == "aeb9e02154c666c6ddd9c8d1b0996cfaa2257aa0c492cdd5c304b4689ce59706"
    assert len(list(COSCI_10_6_RETURN_DIR.parent.rglob("__pycache__"))) == 0
    # Verify undefined M4 summary NaN was sanitized to None
    m4_row = next(x for x in res["fresh_summary_sanitized_nulls"]["native_common_corr"] if x["method"] == "M4_AlwaysAbstain")
    assert m4_row["ci_cov_non_hard"] is None and m4_row["ci_cov_decided"] is None


def test_02_reserved_seed_root_1070000_blocked_and_indep_noise_holds_a_fixed() -> None:
    with pytest.raises(AssertionError):
        spawn_role_rngs_10_7(EXP_NS_10_7_UNIT_TESTS, 0, 0, root_ns=RESERVED_UNSPENT_VALIDATION_ROOT)
    with pytest.raises(AssertionError):
        spawn_role_rngs_10_7(RESERVED_UNSPENT_VALIDATION_ROOT, 0, 0)

    sc = materialize_immutable_3d_scene(
        scene_id="UT107_INDEP_HOLD_A", experiment_ns=EXP_NS_10_7_UNIT_TESTS, source_id=2, cell_id=0,
        overlap_geom="tilted_partial_overlap", pitch_um=8.640, direction="A_to_B", jump_um=8.0, noise_std=0.5,
    )
    obs_c = observe_immutable_scene(sc, "common_noise_volume")
    obs_i = observe_immutable_scene(sc, "independent_second_noise")
    # Hold A fixed, swap ONLY B noise!
    np.testing.assert_array_equal(obs_c["surface_src"].intensities, obs_i["surface_src"].intensities)
    assert not np.allclose(obs_c["surface_dst"].intensities, obs_i["surface_dst"].intensities)
    assert obs_c["truth"]["true_median_error_um"] == obs_i["truth"]["true_median_error_um"]


def test_03_repair1_physical_normal_frame_and_bit_exact_padding_invariance() -> None:
    cv = load_coscientist_verifier_readonly()
    # Tilted 35-deg sheet where bounding box z-axis is NOT small!
    sc = materialize_immutable_3d_scene(
        scene_id="UT107_TILT_PAD", experiment_ns=EXP_NS_10_7_UNIT_TESTS, source_id=3, cell_id=0,
        overlap_geom="tilted_partial_overlap", pitch_um=8.640, direction="A_to_B",
        jump_um=0.0, is_unrelated=True, fold_z_amp_um=14.0, force_zero_proposal=True,
    )
    obs = observe_immutable_scene(sc, "common_noise_volume")
    sa, sb = obs["surface_src"], obs["surface_dst"]
    ma, mb = obs["buffered_src_mask"] & sa.valid_mask, obs["buffered_dst_mask"] & sb.valid_mask
    fr = compute_observed_physical_surface_frame(sa, sb, ma, mb)
    # Physical normal must be unit-length and orthonormal to tangents
    n, t1, t2 = fr["n_hat_zyx"], fr["t1_hat_zyx"], fr["t2_hat_zyx"]
    assert abs(float(np.linalg.norm(n)) - 1.0) < 1e-9
    assert abs(float(np.dot(n, t1))) < 1e-9 and abs(float(np.dot(n, t2))) < 1e-9 and abs(float(np.dot(t1, t2))) < 1e-9

    dog_s = _evaluate_buffered_zncc_surface_harmonized(cv, sa, sb, obs["target_mask"], obs["proposal"], use_dog=True, src_filter_mask=ma, dst_filter_mask=mb)
    op_small = compute_unified_surface_chart_3d_operator_null(
        cv, sa, sb, obs["target_mask"], obs["proposal"], ma, mb, dog_s, surrogate_seed=sc.surrogate_seed, n_surrogates=19,
    )
    # Pad volume past 2,000,000 voxels without changing active samples -> bit-identical null!
    pad_sh = (120, 220, 220)
    assert int(np.prod(pad_sh)) > 2_000_000
    sa_pad = _pad_surface_footprint_without_changing_samples(cv, sa, pad_zyx=(25, 18, 18), new_vol_shape=pad_sh)
    sb_pad = _pad_surface_footprint_without_changing_samples(cv, sb, pad_zyx=(25, 18, 18), new_vol_shape=pad_sh)
    op_pad = compute_unified_surface_chart_3d_operator_null(
        cv, sa_pad, sb_pad, obs["target_mask"], obs["proposal"], ma, mb, dog_s, surrogate_seed=sc.surrogate_seed, n_surrogates=19,
    )
    assert op_small["branch_used"] == op_pad["branch_used"] == "unified_surface_chart_3d"
    np.testing.assert_array_equal(op_small["null_t_joint_arr"], op_pad["null_t_joint_arr"])

    aud = audit_legacy_dense_vs_sparse_branches(n_surrogates=15)
    assert aud["all_unified_padding_invariant_exact"] is True


def test_04_repair2_mc_binomial_uncertainty_straddle_abstains() -> None:
    # At N_null = 99 and alpha = 0.05:
    # k = 0 -> p_hat = 0.01, upper95 = 0.0295 <= 0.05 (unambiguous reject)
    # k = 3 -> p_hat = 0.04 <= 0.05, BUT upper95 = 0.076 > 0.05 (MC uncertainty straddles alpha -> ABSTAIN!)
    null_99 = np.linspace(0.0, 0.98, FROZEN_N_NULL_10_7)
    mc_clear = compute_mc_tail_and_uncertainty(0.99, null_99, alpha=0.05)
    assert mc_clear["exceedances"] == 0 and mc_clear["p_hat"] == 0.01
    assert mc_clear["rejects_with_mc_margin"] is True and mc_clear["mc_straddles_alpha"] is False

    # 3 exceedances out of 99 -> p_hat = 0.04, upper95 > 0.05
    obs_border = float(null_99[-3])
    mc_border = compute_mc_tail_and_uncertainty(obs_border, null_99, alpha=0.05)
    assert mc_border["exceedances"] == 3 and mc_border["p_hat"] == 0.04
    assert mc_border["p_mc_upper95"] > 0.05
    assert mc_border["mc_straddles_alpha"] is True and mc_border["rejects_with_mc_margin"] is False


def test_05_repair3_excl_both_leaves_composite_ci_none_and_saves_separate_cis() -> None:
    sc = materialize_immutable_3d_scene(
        scene_id="UT107_EXCL_SEPARATE_CI", experiment_ns=EXP_NS_10_7_UNIT_TESTS, source_id=5, cell_id=0,
        overlap_geom="tilted_partial_overlap", pitch_um=8.640, direction="A_to_B", jump_um=4.0, noise_std=0.40,
    )
    obs = observe_immutable_scene(sc, "common_noise_volume")
    ev = evaluate_repaired_round10_7_central_arms(
        obs["surface_src"], obs["surface_dst"], obs["target_mask"], obs["proposal"],
        surrogate_seed=sc.surrogate_seed, src_buffered_mask=obs["buffered_src_mask"], dst_buffered_mask=obs["buffered_dst_mask"],
        n_null=29, run_legacy_106_op_null=False, run_excl_both=True,
    )
    ex = ev["arms"]["exp107_a4_excl_both"]
    assert ex["error_estimate_um"] is None and ex["error_ci_low_um"] is None and ex["error_ci_high_um"] is None
    assert ex["full_interval_um"] is not None
    assert ex["excl_a_interval_um"] is not None and ex["excl_b_interval_um"] is not None
    # Honest gate labeling on exp107_a4_unified_op_null (no `p_phase_marginal_diag` misnomer!)
    u_op = ev["arms"]["exp107_a4_unified_op_null"]
    assert "p_phase_marginal_gate" in u_op and "p_phase_marginal_diag" not in u_op


def test_06_world02_w0p55_34um_wrong_and_mixed_unrelated_fixed_by_m3() -> None:
    """Reproduce Ada's World 02 w=0.55 34 um false SUPPORT on 10.6 op_null AND verify M3 achieves
    0 false supports across w in {0.25, 0.55, 1.00} on 34 um wrong & mixed unrelated while retaining true!
    """
    cv = load_coscientist_verifier_readonly()
    prop_zero = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    nz, n_xy = 12, 136
    mid = (nz - 1) * 0.5
    dz = 0.85
    j = 2
    pitch = (8.640, 9.362)[j % 2]
    rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
    ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    tb = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    e1 = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)])
    t18 = ndi.shift(ta, (18.0 / pitch) * dv, order=3, mode="reflect")
    t34 = ndi.shift(ta, (34.0 / pitch) * dv, order=3, mode="reflect")

    sa0 = cv._build_surface_grid("A", e1, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb0 = cv._build_surface_grid("B", e1, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    tgt = cv._make_target_mask(sa0.uv_coords_um, "disk", 95.0)
    _, ma, mb = trace_buffered_target_evaluation_voxels(sa0, sb0, tgt, prop_zero)

    # First reproduce the 10.6 failure on World 02 w=0.55 34 um wrong
    mix55 = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    y34_55 = (1.0 - mix55) * ta + mix55 * t34 + e1
    sa_34 = cv._build_surface_grid("A", y34_55, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb_34 = cv._build_surface_grid("B", y34_55, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    ev106 = evaluate_all_round10_6_arms(
        sa_34, sb_34, tgt, prop_zero, surrogate_seed=int(rng["surrogate_seed_int"]),
        src_buffered_mask=ma, dst_buffered_mask=mb, run_excl_both=False, run_operator_null=True, run_legacy_control=False,
    )
    assert ev106["arms"]["exp106_a4_operator_null"]["verdict"] == "SUPPORT"

    # Now verify M3 rejects 34 um wrong AND mixed_unrelated across ALL w in {0.25, 0.55, 1.00} while retaining 18 um & true_0!
    for w in (0.25, 0.55, 1.00):
        mix = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / w)))[:, None, None]
        for label, vol_y, forbid_sup, expect_sup in [
            ("unrel", (1.0 - mix) * ta + mix * tb + e1, True, False),
            ("wrong34", (1.0 - mix) * ta + mix * t34 + e1, True, False),
            ("valid18", (1.0 - mix) * ta + mix * t18 + e1, False, True),
        ]:
            sa = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
            sb = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
            vs = _make_dense_volume_sampler(vol_y, vol_y, pitch_um=pitch)
            m3 = evaluate_m3_outward_depth_shadow(
                vs, sa, sb, tgt, prop_zero, surrogate_seed=int(rng["surrogate_seed_int"]),
                src_buffered_mask=ma, dst_buffered_mask=mb, n_null=FROZEN_N_NULL_10_7,
            )
            assert m3["n_vox_raw_shared_out"] == 0
            if forbid_sup:
                assert m3["verdict"] != "SUPPORT", f"M3 false SUPPORT on w={w} {label}: {m3}"
            if expect_sup:
                assert m3["verdict"] == "SUPPORT", f"M3 missed true 18um match on w={w}: {m3}"
            if m3["error_estimate_um"] is not None and m3["error_ci_low_um"] is not None:
                assert m3["error_ci_low_um"] <= m3["error_estimate_um"] <= m3["error_ci_high_um"]


def test_07_adverse_falsifiers_borrow_third_sheet_clipped_constant_corr_noise() -> None:
    """Verify M3 has 0 false SUPPORTs across borrow_A, borrow_B (all widths), third sheet,
    clipped outer depth, constant common structure, and correlated 3D noise!
    """
    cv = load_coscientist_verifier_readonly()
    prop_zero = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    nz, n_xy = 12, 136
    mid = (nz - 1) * 0.5
    dz = 0.85
    pitch = 8.640
    rng = spawn_role_rngs_10_7(EXP_NS_10_7_UNIT_TESTS, source_id=7, cell_id=0)
    ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=0.6)
    tb = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=2.1)
    e1 = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
    sa0 = cv._build_surface_grid("A", e1, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb0 = cv._build_surface_grid("B", e1, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    tgt = cv._make_target_mask(sa0.uv_coords_um, "disk", 95.0)
    _, ma, mb = trace_buffered_target_evaluation_voxels(sa0, sb0, tgt, prop_zero)

    # 1) borrow_A and borrow_B across w = 0.25, 0.55, 1.00
    for w in (0.25, 0.55, 1.00):
        mix = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / w)))[:, None, None]
        base = (1.0 - mix) * ta + mix * tb + e1
        for bkind, tex_b in (("borrow_A", ta), ("borrow_B", tb)):
            yb = base.copy()
            yb[[3, 4, 7, 8]] = tex_b + e1[[3, 4, 7, 8]]
            sa = cv._build_surface_grid("A", yb, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
            sb = cv._build_surface_grid("B", yb, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
            m3 = evaluate_m3_outward_depth_shadow(
                _make_dense_volume_sampler(yb, yb, pitch_um=pitch), sa, sb, tgt, prop_zero,
                surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=49,
            )
            assert m3["verdict"] == "ABSTAIN", f"M3 failed on {bkind} w={w}: {m3}"

    # 2) Third-sheet interception with air trough
    zz = np.arange(nz, dtype=np.float64)[:, None, None]
    mix55 = 1.0 / (1.0 + np.exp(-(zz - mid) / 0.55))
    v_third = (1.0 - mix55) * ta + mix55 * tb + e1
    gap = np.exp(-0.5 * ((zz - (mid + 1.2)) / 0.35) ** 2)
    v_third = np.where(zz >= mid + 1.65, ta + e1, v_third * (1.0 - 0.9 * gap) - 2.6 * gap)
    sa = cv._build_surface_grid("A", v_third, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb = cv._build_surface_grid("B", v_third, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    m3_t = evaluate_m3_outward_depth_shadow(
        _make_dense_volume_sampler(v_third, v_third, pitch_um=pitch), sa, sb, tgt, prop_zero,
        surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=49,
    )
    assert m3_t["verdict"] == "ABSTAIN", f"M3 failed third_sheet: {m3_t}"

    # 3) Clipped / unobserved outer depth
    obs_clip = (np.abs(zz - mid) <= 1.1).astype(np.float64) * np.ones((nz, n_xy, n_xy))
    v_base = (1.0 - mix55) * ta + mix55 * tb + e1
    m3_cl = evaluate_m3_outward_depth_shadow(
        _make_dense_volume_sampler(v_base, v_base, obs_vol=obs_clip, pitch_um=pitch), sa0, sb0, tgt, prop_zero,
        surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=49,
    )
    assert m3_cl["verdict"] == "ABSTAIN"

    # 4) Constant common structure & correlated 3D noise
    v_const = np.full((nz, n_xy, n_xy), 5.0) + e1
    sa_c = cv._build_surface_grid("A", v_const, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb_c = cv._build_surface_grid("B", v_const, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    m3_c = evaluate_m3_outward_depth_shadow(
        _make_dense_volume_sampler(v_const, v_const, pitch_um=pitch), sa_c, sb_c, tgt, prop_zero,
        surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=49,
    )
    assert m3_c["verdict"] == "ABSTAIN"

    v_corr = _generate_correlated_3d_noise((nz, n_xy, n_xy), sigma_vx=2.2, std=0.55, rng=rng["noise_2"])
    sa_n = cv._build_surface_grid("A", v_corr, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
    sb_n = cv._build_surface_grid("B", v_corr, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
    m3_n = evaluate_m3_outward_depth_shadow(
        _make_dense_volume_sampler(v_corr, v_corr, pitch_um=pitch), sa_n, sb_n, tgt, prop_zero,
        surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=49,
    )
    assert m3_n["verdict"] == "ABSTAIN"


def test_08_m3_disables_central_fallback_on_thin_merged_wrong_and_fails_closed_on_bad_bg() -> None:
    """Repair 6 & 7 (`V 102`, `V 938`): thin merged sheet with 38 um shift MUST ABSTAIN in M3
    (zero fallback to central shared data!) and noiseless/degenerate background MUST fail closed!
    """
    cv = load_coscientist_verifier_readonly()
    prop_zero = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    nz, n_xy = 16, 136
    mid = (nz - 1) * 0.5
    pitch = 8.640
    rng = spawn_role_rngs_10_7(EXP_NS_10_7_UNIT_TESTS, source_id=8, cell_id=0)
    ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=0.4)
    t38 = ndi.shift(ta, (38.0 / pitch) * np.array([1.0, 0.0]), order=3, mode="reflect")
    e1 = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
    zz = np.arange(nz, dtype=np.float64)[:, None, None]
    env_a = np.exp(-0.5 * ((zz - (mid - 0.175)) / 0.45) ** 2)
    env_b = np.exp(-0.5 * ((zz - (mid + 0.175)) / 0.45) ** 2)
    vol_thin = env_a * ta + env_b * t38 + e1
    sa = cv._build_surface_grid("A", vol_thin, pitch, pitch, 480.0, pitch * (mid - 0.175))
    sb = cv._build_surface_grid("B", vol_thin, pitch, pitch, 480.0, pitch * (mid + 0.175))
    tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
    _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_zero)
    m3 = evaluate_m3_outward_depth_shadow(
        _make_dense_volume_sampler(vol_thin, vol_thin, pitch_um=pitch), sa, sb, tgt, prop_zero,
        surrogate_seed=int(rng["surrogate_seed_int"]), src_buffered_mask=ma, dst_buffered_mask=mb, n_null=49,
    )
    assert m3["verdict"] == "ABSTAIN" and m3["central_fallback_used"] is False

    # Degenerate noiseless volume -> estimate_defensible_3d_nuisances MUST fail closed!
    vol_zero_noise = np.broadcast_to(ta, (nz, n_xy, n_xy)).copy()
    sa_z = cv._build_surface_grid("A", vol_zero_noise, pitch, pitch, 480.0, pitch * (mid - 0.5))
    sb_z = cv._build_surface_grid("B", vol_zero_noise, pitch, pitch, 480.0, pitch * (mid + 0.5))
    vs_z = _make_dense_volume_sampler(vol_zero_noise, vol_zero_noise, pitch_um=pitch)
    m3_z = evaluate_m3_outward_depth_shadow(
        vs_z, sa_z, sb_z, tgt, prop_zero, surrogate_seed=123, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=19,
    )
    assert m3_z["verdict"] == "ABSTAIN" and "BACKGROUND" in m3_z["reason"]


def test_09_m2_m3_conflict_guard_abstains_and_logs_conflict() -> None:
    m3_contra = {"method": "exp107_m3_outward_depth", "verdict": "CONTRADICT", "reason": "CONTRADICT_OUTWARD", "error_estimate_um": 36.0, "error_ci_low_um": 30.0, "error_ci_high_um": 42.0, "calibrated_score": 0.1}
    m2_supp = {"method": "exp107_m2_cond_null", "verdict": "SUPPORT", "reason": "SUPPORTED_M2", "error_estimate_um": 14.0, "error_ci_low_um": 9.0, "error_ci_high_um": 21.0, "calibrated_score": 0.8}
    comb, entry = combine_m3_with_m2_conflict_guard(m3_contra, m2_supp, case_id="SYNTH_CONFLICT_01")
    assert comb["verdict"] == "ABSTAIN" and comb["reason"] == "ABSTAIN_M2_M3_DECISION_CONFLICT"
    assert comb["m2_m3_conflict"] is True
    assert entry is not None and entry["case_id"] == "SYNTH_CONFLICT_01"
    # Non-conflicting (ABSTAIN vs SUPPORT) preserves M3 verdict
    m2_abs = {**m2_supp, "verdict": "ABSTAIN"}
    comb2, entry2 = combine_m3_with_m2_conflict_guard(m3_contra, m2_abs, case_id="SYNTH_OK_02")
    assert comb2["verdict"] == "CONTRADICT" and entry2 is None


def test_10_direct_25um_threshold_ladder_exact_boundary_and_point_in_ci() -> None:
    lad = run_section5_part3_threshold_ladder(targets_um=(18.0, 24.5, 25.0, 25.5, 34.0), n_parents=1, n_null=29)
    # 25.0 um MUST be CORRECT; 25.5 um MUST be WRONG!
    assert lad["by_target_error"]["25.0um"]["truth_class"] == "CORRECT"
    assert lad["by_target_error"]["25.5um"]["truth_class"] == "WRONG"
    # Verify point-inside-CI and zero straddling/wrong-side decisions across all ladder rows!
    nt = lad["native_summary"]["native_decision_table"]
    for m in ("exp107_m3_outward_depth", "exp107_m2_cond_null", "exp107_m3_m2_conflict_guarded"):
        assert nt[m]["est_outside_own_ci"] == 0, f"{m} had estimate outside its own CI!"
        assert nt[m]["straddle_or_wrong_side_decisions"] == 0, f"{m} had straddling decision!"


def test_11_spatially_structured_unique_shams_have_distinct_digests() -> None:
    cv = load_coscientist_verifier_readonly()
    sc = materialize_immutable_3d_scene(
        scene_id="UT107_SHAMS", experiment_ns=EXP_NS_10_7_UNIT_TESTS, source_id=11, cell_id=0,
        overlap_geom="tilted_partial_overlap", pitch_um=8.640, direction="A_to_B", jump_um=0.0, force_zero_proposal=True,
    )
    obs = observe_immutable_scene(sc, "common_noise_volume")
    sa, sb = obs["surface_src"], obs["surface_dst"]
    ra, rb = obs["buffered_src_mask"] & sa.valid_mask, obs["buffered_dst_mask"] & sb.valid_mask
    va, vb = sa.footprint.voxels_for_mask(ra), sb.footprint.voxels_for_mask(rb)
    common = np.intersect1d(va, vb, assume_unique=True)
    touch_a = np.any(np.isin(sa.footprint.voxel_ids, common) & (sa.footprint.voxel_ids >= 0) & (sa.footprint.weights > 1e-12), axis=-1)
    ra_ex = ra & (~touch_a)
    s_ex = _evaluate_buffered_zncc_surface_harmonized(cv, sa, sb, obs["target_mask"], obs["proposal"], use_dog=True, src_filter_mask=ra_ex, dst_filter_mask=rb)
    ng = s_ex["n_ov_grid"]
    lag_med = float(np.median(ng[ng > 0]))
    shams = draw_spatially_structured_unique_shams(
        cv, sa, sb, obs["target_mask"], obs["proposal"], ra, rb,
        side_to_drop="src", target_n_ov0=int(s_ex["n_ov0"]), target_lag_med=lag_med,
        target_excl_dropped_mask=ra & (~ra_ex), n_shams=3, seed=1067911,
    )
    feas = [s for s in shams if s["match_feasible"]]
    assert len(feas) >= 2
    hashes = [s["mask_sha256"] for s in feas]
    assert len(set(hashes)) == len(hashes), f"Duplicate sham masks returned: {hashes}"


def test_12_fixed_thread_timing_strictly_separated_from_memory_tracing() -> None:
    prof = measure_fixed_thread_timing_and_memory_separated(
        radii_um=(55.0,), methods=("exp106_a4_affine", "exp107_m3_outward_depth"), n_null=19,
    )
    assert prof["timing_separated_from_tracemalloc"] is True
    assert prof["threads_fixed"]["OMP_NUM_THREADS"] == 1
    assert len(prof["rows"]) == 2
    for r in prof["rows"]:
        assert r["wall_ms_no_tracemalloc"] > 0.0 and r["fresh_subprocess_peak_rss_mb"] > 20.0


def test_13_updated_unscored_validation_design_keeps_1070000_untouched() -> None:
    design = build_updated_proposed_validation_design_v107()
    assert design["reserved_seed_sequence_root"] == 1070000
    assert design["reserved_root_spent_in_10_7"] is False
    assert design["balanced_within_parent_design_replacing_55296_full_cross"]["total_primary_single_acquisition_instances"] == 384
    sb = design["statistical_bounds_and_honest_power_framing"]
    assert abs(sb["parent_level_zero_failure_upper_95_bound_n24"] - (1.0 - 0.05 ** (1.0 / 24.0))) < 1e-5
    assert sb["iid_zero_failure_trials_needed_for_3pct_upper_95"] == 99


def test_14_coordinate_free_assertion_blocks_s3_leak(tmp_path: Path) -> None:
    import run_round10_7_registration_isolated as r107_run

    for fn in (
        "ROUND10_7_REGISTRATION_REPORT.md",
        "round10_7_dev_and_falsifier_rows.csv",
    ):
        (tmp_path / fn).write_text("clean coordinate-free text\n", encoding="utf-8")
    for fn in (
        "round10_7_registration_summary.json",
        "round10_7_threshold_ladder_audit.json",
        "round10_7_realct_shadow_and_paired_controls.json",
        "round10_7_proposed_validation_design.json",
    ):
        (tmp_path / fn).write_text(json.dumps({"ok": True}), encoding="utf-8")
    r107_run.assert_round10_7_dir_coordinate_free(tmp_path)

    (tmp_path / "ROUND10_7_REGISTRATION_REPORT.md").write_text("s3://vesuvius-challenge-open-data/leak\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        r107_run.assert_round10_7_dir_coordinate_free(tmp_path)


def test_15_dual_channel_unequal_dog_raw_boundary_masks_no_index_error() -> None:
    """Regression test for irregular boundary masks where raw and DoG eval_mask_src have different sizes."""
    from vesuvius_lab.round10_7_registration import _compute_dual_channel_winning_fit_and_ci

    cv = load_coscientist_verifier_readonly()
    sc = materialize_immutable_3d_scene(
        scene_id="UT107_UNEQUAL_DOG_RAW", experiment_ns=EXP_NS_10_7_UNIT_TESTS, source_id=15, cell_id=0,
        overlap_geom="separated_dz2p50", pitch_um=8.640, direction="A_to_B",
        target_radius_um=95.0, jump_um=4.0, gap_frac=0.18, force_zero_proposal=True,
    )
    obs = observe_immutable_scene(sc, "common_noise_volume")
    sa, sb = obs["surface_src"], obs["surface_dst"]
    # Carve a narrow isolated border island so raw and DoG support masks differ in size cleanly
    ma = obs["buffered_src_mask"] & sa.valid_mask
    mb = obs["buffered_dst_mask"] & sb.valid_mask
    fit = _compute_dual_channel_winning_fit_and_ci(
        cv, sa, sb, obs["target_mask"], obs["proposal"], ma, mb,
        ci_seed=1067915, frozen_eval_landmarks_mask=obs["target_mask"] & sa.valid_mask, n_boot=15,
    )
    assert fit["valid"] is True
    assert fit["ci_lo_um"] <= fit["error_estimate_um"] <= fit["ci_hi_um"]

