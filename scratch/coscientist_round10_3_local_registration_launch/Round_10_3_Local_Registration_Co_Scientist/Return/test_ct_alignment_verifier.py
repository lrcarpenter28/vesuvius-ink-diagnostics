"""
Unit test suite for CT-only target alignment verification framework.
Validates leakage prevention, Newton forward-truth inversion, shared-voxel detection,
no-correspondence integrity, verdict/refinement separation, and deterministic seeding.
"""

import math
import numpy as np
import pytest

from ct_alignment_verifier import (
    DisplacementField,
    FrozenVerifierConfig,
    TOLERANCE_UM,
    VERDICT_ABSTAIN,
    VERDICT_CONTRADICT,
    VERDICT_SUPPORT,
    REASON_ABSTAIN_PERIODIC_AMBIG,
    REASON_ABSTAIN_SHARED_VOXEL,
    REASON_ABSTAIN_WEAK_SNR,
    build_audit_record,
    generate_paired_cases_from_source,
    run_all_methods_on_case,
    trace_filter_support_unmasked_leak_check,
)


def test_forward_truth_newton_inversion_smooth_warp():
    """Solving y - d(y) = x achieves <1e-6 um residual and beats naive x + d(x)."""
    df = DisplacementField(
        bg_trans_um=np.array([12.4, -9.7]),
        bg_rot_rad=math.radians(8.0),
        bg_scale=(1.04, 0.97),
        bg_shear=0.03,
        warp_amp_um=14.0,
        tgt_jump_um=np.array([28.0, -10.0]),
        tgt_core_radius_um=100.0,
        tgt_outer_radius_um=190.0,
    )
    rng = np.random.default_rng(7)
    x_pts = rng.uniform(-90.0, 90.0, size=(200, 2))
    y_sol, res, det_J, inv_ok = df.invert_forward(x_pts)

    assert np.all(inv_ok), "Smooth invertible warp should invert everywhere"
    assert np.max(res) < 1e-6, f"Expected <1e-6 um residual, got {np.max(res)}"
    assert np.min(det_J) > 0.5

    # Compare against naive first-order approximation y_naive = x + d(x)
    y_naive = x_pts + df.eval_d(x_pts)
    naive_res = np.linalg.norm(df.eval_F(y_naive) - x_pts, axis=-1)
    assert np.median(naive_res) > 1.0, "Naive x + d(x) should have >1 um systematic error under rotation+warp"


def test_forward_truth_fold_singularity_lost_support():
    """Non-invertible fold (det J_F <= 0) must be flagged as lost support."""
    # Strong negative lateral buckling inside fold_width=25 um drives d(d_u)/du > 1 -> det(I - J_d) < 0
    df = DisplacementField(
        bg_trans_um=np.zeros(2),
        fold_amp_um=60.0,
        fold_width_um=25.0,
        tgt_core_radius_um=120.0,
        tgt_outer_radius_um=200.0,
    )
    grid_u = np.linspace(-30.0, 30.0, 25)
    grid_v = np.linspace(-30.0, 30.0, 25)
    U, V = np.meshgrid(grid_u, grid_v)
    pts = np.stack([U.ravel(), V.ravel()], axis=-1)
    J = df.eval_jacobian_F(pts)
    dets = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    assert np.min(dets) < 0.0, "Test fold must actually produce negative Jacobian determinant"

    _, _, _, inv_ok = df.invert_forward(pts, min_det=0.05)
    assert not np.all(inv_ok), "Fold singularity points must be flagged non-invertible (lost support)"


def test_voxel_disjointness_and_unmasked_dog_leak_detection():
    """Fitting and target voxel sets must be disjoint; naive unmasked DoG leaks voxels."""
    cases = generate_paired_cases_from_source(
        seed=101, source_group="UNIT_0", pair_id="UNIT_0_p0", split="dev",
        texture_family="F1_aniso_fbm", scenario="clean_paired",
        direction="A_to_B", pitch_um=8.640, correct_jump_um=0.0, wrong_jump_um=28.0,
    )
    for c in cases:
        assert c.v_fit_target_intersection == 0, "V_fit and V_target must be strictly disjoint"
        assert len(c.proposal.v_fit_ids) > 500
        assert len(c.v_target_ids) > 100
        # Verify naive unmasked DoG at sigma=75 um WOULD leak surrounding pixels into target!
        naive_support = trace_filter_support_unmasked_leak_check(
            c.target_mask, c.surface_src.valid_mask, c.surface_src.sample_pitch_um
        )
        v_naive = c.surface_src.footprint.voxels_for_mask(naive_support)
        leaked = np.intersect1d(v_naive, c.proposal.v_fit_ids)
        assert len(leaked) > 0, "Unmasked DoG must be detected as leaking fitting voxels into target"


def test_identical_surrounding_proposal_and_reserved_ring_failure():
    """
    Paired CORRECT, WRONG, and NO_CORRESPONDENCE cases have bit-for-bit identical
    surrounding-fitted frozen proposals; patch-only and reserved non-target ring
    cannot distinguish them!
    """
    cases = generate_paired_cases_from_source(
        seed=202, source_group="UNIT_1", pair_id="UNIT_1_p0", split="dev",
        texture_family="F2_gabor_lattice", scenario="clean_paired",
        direction="A_to_B", pitch_um=9.362, correct_jump_um=0.0, wrong_jump_um=36.0,
        include_unrelated=True, noise_std=0.35,
    )
    assert len(cases) == 3
    c_corr, c_wrong, c_unrel = cases
    assert c_corr.truth.case_type == "CORRECT"
    assert c_wrong.truth.case_type == "WRONG"
    assert c_unrel.truth.case_type == "NO_CORRESPONDENCE"

    # Identical frozen proposals across all three paired cases
    np.testing.assert_array_equal(c_corr.proposal.trans_um, c_wrong.proposal.trans_um)
    np.testing.assert_array_equal(c_corr.proposal.affine_A, c_unrel.proposal.affine_A)
    assert c_corr.proposal.surrounding_zncc == c_wrong.proposal.surrounding_zncc

    cfg = FrozenVerifierConfig()
    d_corr = run_all_methods_on_case(c_corr, cfg, n_surrogates=64, surrogate_seed=1)
    d_wrong = run_all_methods_on_case(c_wrong, cfg, n_surrogates=64, surrogate_seed=1)
    d_unrel = run_all_methods_on_case(c_unrel, cfg, n_surrogates=64, surrogate_seed=1)

    # Patch-only and reserved non-target ring accept ALL THREE (cannot validate target!)
    for m in ("ctrl_patch_only", "ctrl_reserved_ring"):
        assert d_corr[m].verdict == VERDICT_SUPPORT
        assert d_wrong[m].verdict == VERDICT_SUPPORT
        assert d_unrel[m].verdict == VERDICT_SUPPORT


def test_no_correspondence_never_assigned_fictitious_displacement():
    """No-correspondence cases must have NaN true physical error and NaN jump."""
    cases = generate_paired_cases_from_source(
        seed=303, source_group="UNIT_2", pair_id="UNIT_2_p0", split="dev",
        texture_family="F1_aniso_fbm", scenario="unrelated",
        direction="B_to_A", pitch_um=8.640, include_unrelated=True,
    )
    c_unrel = [c for c in cases if c.truth.case_type == "NO_CORRESPONDENCE"][0]
    assert np.isnan(c_unrel.truth.true_median_error_um)
    assert np.isnan(c_unrel.truth.true_p95_error_um)
    assert np.isnan(c_unrel.truth.true_target_jump_um)
    cfg = FrozenVerifierConfig()
    decs = run_all_methods_on_case(c_unrel, cfg, n_surrogates=64, surrogate_seed=2)
    rec = build_audit_record(c_unrel, decs["alt4_joint_calibrated"])
    assert rec["truth_type"] == "NO_CORRESPONDENCE"
    assert np.isnan(rec["true_median_error_um"])


def test_shared_voxel_contamination_detected_and_abstained():
    """Overlapping 3D target trilinear voxels must trigger ABSTAIN_SHARED_VOXEL_CONTAMINATION."""
    # Separated sheets (delta_z = 2.5 voxels) -> zero shared voxels
    cases_sep = generate_paired_cases_from_source(
        seed=404, source_group="UNIT_3", pair_id="UNIT_3_sep", split="dev",
        texture_family="F1_aniso_fbm", scenario="clean_paired",
        direction="A_to_B", pitch_um=8.640, delta_z_voxels=2.5, include_unrelated=False,
    )
    assert cases_sep[0].shared_voxel_count_at_proposal == 0
    assert cases_sep[0].shared_voxel_rho_at_proposal == 0.0

    # Overlapping sheets (delta_z = 0.25 voxels) -> substantial shared voxels in same 3D volume!
    cases_ov = generate_paired_cases_from_source(
        seed=404, source_group="UNIT_3", pair_id="UNIT_3_ov", split="dev",
        texture_family="F1_aniso_fbm", scenario="shared_voxels",
        direction="A_to_B", pitch_um=8.640, delta_z_voxels=0.25,
        noise_std=1.5, contrast_scale=0.05, include_unrelated=False,
    )
    c_ov = cases_ov[0]
    assert c_ov.shared_voxel_count_at_proposal > 50
    assert c_ov.shared_voxel_rho_at_proposal > 0.30

    cfg = FrozenVerifierConfig()
    decs = run_all_methods_on_case(c_ov, cfg, n_surrogates=64, surrogate_seed=3)
    for m in ("alt1_stat_control", "alt2_constrained_deform", "alt3_ambiguity_absent", "alt4_joint_calibrated"):
        assert decs[m].verdict == VERDICT_ABSTAIN
        assert decs[m].reason == REASON_ABSTAIN_SHARED_VOXEL


def test_refined_displacement_decoupled_from_frozen_verdict():
    """On a 40 um displaced target, alternatives CONTRADICT frozen proposal while reporting refined shift."""
    cases = generate_paired_cases_from_source(
        seed=505, source_group="UNIT_4", pair_id="UNIT_4_p0", split="dev",
        texture_family="F1_aniso_fbm", scenario="clean_paired",
        direction="A_to_B", pitch_um=8.640, correct_jump_um=0.0, wrong_jump_um=40.0,
        noise_std=0.25, include_unrelated=False,
    )
    c_corr, c_wrong = cases
    cfg = FrozenVerifierConfig()
    d_corr = run_all_methods_on_case(c_corr, cfg, n_surrogates=64, surrogate_seed=4)
    d_wrong = run_all_methods_on_case(c_wrong, cfg, n_surrogates=64, surrogate_seed=4)

    for m in ("alt2_constrained_deform", "alt3_ambiguity_absent", "alt4_joint_calibrated"):
        assert d_corr[m].verdict == VERDICT_SUPPORT, f"{m} should support clean 0 um case"
        assert d_wrong[m].verdict == VERDICT_CONTRADICT, f"{m} should contradict 40 um jump"
        ref_mag = math.hypot(d_wrong[m].refined_shift_u_um, d_wrong[m].refined_shift_v_um)
        assert 28.0 <= ref_mag <= 52.0, f"{m} refined shift {ref_mag:.1f} um should track ~40 um jump"


def test_weak_noise_and_periodic_fibers_abstain():
    """Pure-noise/very-weak target abstains for weak SNR; periodic ribs abstain for ambiguity."""
    cfg = FrozenVerifierConfig()
    # Weak texture (near-zero contrast)
    cases_weak = generate_paired_cases_from_source(
        seed=606, source_group="UNIT_5", pair_id="UNIT_5_weak", split="test",
        texture_family="F6_low_snr_faint", scenario="weak_texture",
        direction="A_to_B", pitch_um=8.640, contrast_scale=0.10, noise_std=1.2,
        include_unrelated=False,
    )
    d_weak = run_all_methods_on_case(cases_weak[0], cfg, n_surrogates=64, surrogate_seed=5)
    assert d_weak["alt3_ambiguity_absent"].verdict == VERDICT_ABSTAIN
    assert d_weak["alt4_joint_calibrated"].verdict == VERDICT_ABSTAIN

    # Strictly periodic ribbed fibers (period 52 um)
    cases_per = generate_paired_cases_from_source(
        seed=707, source_group="UNIT_6", pair_id="UNIT_6_per", split="test",
        texture_family="F5_periodic_ribbed", scenario="repeated_fibers",
        direction="A_to_B", pitch_um=8.640, period_um=52.0, noise_std=0.25,
        correct_jump_um=0.0, wrong_jump_um=52.0, include_unrelated=False,
    )
    d_per_wrong = run_all_methods_on_case(cases_per[1], cfg, n_surrogates=64, surrogate_seed=6)
    # Periodic 52 um shift must NOT be accepted as SUPPORT by ambiguity-aware methods!
    assert d_per_wrong["alt3_ambiguity_absent"].verdict != VERDICT_SUPPORT
    assert d_per_wrong["alt4_joint_calibrated"].verdict != VERDICT_SUPPORT


def test_seeded_generator_determinism():
    """Repeated generation with the same seed is bit-for-bit deterministic."""
    c1 = generate_paired_cases_from_source(
        seed=999, source_group="DET_0", pair_id="DET_0_p0", split="dev",
        texture_family="F1_aniso_fbm", scenario="clean_paired",
        direction="B_to_A", pitch_um=9.362, include_unrelated=True,
    )
    c2 = generate_paired_cases_from_source(
        seed=999, source_group="DET_0", pair_id="DET_0_p0", split="dev",
        texture_family="F1_aniso_fbm", scenario="clean_paired",
        direction="B_to_A", pitch_um=9.362, include_unrelated=True,
    )
    for a, b in zip(c1, c2):
        np.testing.assert_array_equal(a.surface_src.intensities, b.surface_src.intensities)
        np.testing.assert_array_equal(a.surface_dst.intensities, b.surface_dst.intensities)
        np.testing.assert_array_equal(a.proposal.trans_um, b.proposal.trans_um)
        assert a.truth.case_type == b.truth.case_type


def test_curved_fold_slab_isolates_unrelated_sheets():
    """Curved 3D folds (fold_z_amp_um=26 um) must keep sheet A in slab A and sheet B in slab B."""
    cases = generate_paired_cases_from_source(
        seed=808, source_group="UNIT_FOLD", pair_id="UNIT_FOLD_p0", split="test",
        texture_family="F3_voronoi_cellular", scenario="folds",
        direction="A_to_B", pitch_um=8.640, target_radius_um=95.0,
        fold_z_amp_um=26.0, fold_lat_amp_um=14.0, correct_jump_um=0.0, wrong_jump_um=34.0,
        include_unrelated=True,
    )
    c_unrel = [c for c in cases if c.truth.case_type == "NO_CORRESPONDENCE"][0]
    cfg = FrozenVerifierConfig()
    decs = run_all_methods_on_case(c_unrel, cfg, n_surrogates=64, surrogate_seed=8)
    assert decs["ctrl_quad_peak_dog"].corr_at_proposal < 0.35, (
        f"Unrelated folded target leaked sheet B texture into sheet A (r0={decs['ctrl_quad_peak_dog'].corr_at_proposal:.3f})"
    )
    assert decs["alt4_joint_calibrated"].verdict != VERDICT_SUPPORT


def test_unbiased_pure_noise_r_ceiling_across_pitches():
    """Footprint-aware SNR estimator must yield low r_ceiling on pure noise at both 8.640 and 9.362 um."""
    cfg = FrozenVerifierConfig()
    for pitch in (8.640, 9.362):
        cases = generate_paired_cases_from_source(
            seed=812 + int(pitch * 10), source_group="UNIT_NOISE", pair_id=f"UNIT_NOISE_{pitch:.3f}",
            split="test", texture_family="F6_low_snr_faint", scenario="pure_noise_snr",
            direction="A_to_B", pitch_um=pitch, target_radius_um=95.0,
            contrast_scale=0.0, noise_std=1.0, delta_z_voxels=2.5, include_unrelated=False,
        )
        decs = run_all_methods_on_case(cases[0], cfg, n_surrogates=64, surrogate_seed=9)
        r_ceil = decs["alt4_joint_calibrated"].r_ceiling
        assert r_ceil < 0.35, f"Pure noise r_ceiling={r_ceil:.3f} at pitch={pitch} should not be inflated"
        assert decs["alt4_joint_calibrated"].verdict == VERDICT_ABSTAIN


def test_surrogate_count_power_guard():
    """Passing too few surrogates to ever attain alpha must raise ValueError, while n=64 succeeds."""
    cases = generate_paired_cases_from_source(
        seed=815, source_group="UNIT_SURR", pair_id="UNIT_SURR_p0", split="dev",
        texture_family="F1_aniso_fbm", scenario="clean_paired",
        direction="A_to_B", pitch_um=8.640, noise_std=0.25, include_unrelated=False,
    )
    cfg = FrozenVerifierConfig()
    with pytest.raises(ValueError):
        run_all_methods_on_case(cases[0], cfg, n_surrogates=32, surrogate_seed=1)
    decs = run_all_methods_on_case(cases[0], cfg, n_surrogates=64, surrogate_seed=1)
    assert decs["alt4_joint_calibrated"].verdict == VERDICT_SUPPORT

