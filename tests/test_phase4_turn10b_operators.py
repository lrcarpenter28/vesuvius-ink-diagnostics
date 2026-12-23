"""Falsifiable pytest suite for Round 10B (T10-A Continuity & Acquisition + T10-C Substrate & Morphology).

Verifies:
  1. `round10.v1` typed schema invariants, explicit null reasons, and masked unsupported pixels.
  2. T10-A1 triage separation across 11 stress fixtures (all-zero, NaN, constant blank, genuine air,
     partial padding, internal void, sparse intact tissue, low-contrast compressed, 68° tilt,
     all-probes < 0.01 informative band with resampling, and clean laminar sheet) at 8.640 & 9.362 µm.
  3. T10-A2 budget-matched corridor placement, unused-budget transparency, radial-exit vs coverage-hole
     separation, and perfect-coverage diagnosis of cavity, fold, and track switch.
  4. T10-A3 analytical arc & single-Jacobian area exactness (<0.1% error), ±8 stack vs lamina tissue
     separation, sliding-window sensitivity, and fold-back / jump / uncovered-tissue tracking.
  5. T10-A4 modulo-192 XY & modulo-208 axial phase assertions, common-site comparison, and seam
     discontinuity counterexample where global Pearson r > 0.90 masks localized boundary flips.
  6. T10-A5 full-ledger local-second accounting, zero-yield acquisition failures, strictly undefined
     yield per actual cloud CU on local runs, shadow-only skips, and cluster-aware Clopper-Pearson
     one-sided 95% upper risk bound (showing 0/389 clustered trials cannot establish <= 1% safety).
  7. T10-C1 CT-only substrate classification (zero fold recall in legacy vs high recall in M1/M2,
     masked derivative stencils eliminating missing-boundary false alarms, observable_cavity
     preservation under low tissue support, two-pitch invariance, and strict prediction firewall).
  8. T10-C2 morphology descriptors across 8 classes (including tiny real marks and thick/truncated
     strokes) at matched recall & matched review time, plus graceful degradation without C1 features.
  9. Experimental hygiene: physical-event grouping, scale-0 XY embargo >= max(256, patch)+halo,
     historical 85%-overlap pair exclusion, unknown-stays-unknown, and seed-42 determinism.
"""

from __future__ import annotations

import inspect
import math
import numpy as np
import pytest

from vesuvius_lab import turn10b_operators as op


# -----------------------------------------------------------------------------
# 0. Shared Interface `round10.v1`
# -----------------------------------------------------------------------------

def test_round10_v1_tiny_example_valid_and_strict():
    bundle = op.make_tiny_round10_v1_example()
    assert bundle["schema_version"] == "round10.v1"
    assert len(bundle["points"]) == 2
    assert len(bundle["components"]) == 1

    # Valid point has unit normal, positive weights summing to 1, and null frozen_pred_stack with reason
    p0 = bundle["points"][0]
    assert p0["mask_acquired"] is True
    assert p0["frozen_pred_stack"] is None
    assert "frozen_pred_stack" in p0["null_reasons"]
    assert math.isclose(sum(p0["interpolation_weights"]), 1.0, abs_tol=1e-6)

    # Unsupported point stays masked and NEVER imputes missing CT as 0.0
    p1 = bundle["points"][1]
    assert p1["mask_acquired"] is False
    assert p1["mask_valid_interp"] is False
    assert all(v is None for v in p1["ct_stack"])
    assert "ct_stack" in p1["null_reasons"]

    # Component separates acquisition_disposition from review_disposition & flags undefined local cloud CU
    c0 = bundle["components"][0]
    assert c0["acquisition_disposition"] == "acquired_valid"
    assert c0["review_disposition"] is None
    assert c0["costs"]["actual_cloud_cu"] == 0.0
    assert c0["costs"]["yield_mm_per_actual_cloud_cu"] is None
    assert "yield_mm_per_actual_cloud_cu" in c0["null_reasons"]


def test_round10_v1_validator_rejects_unexplained_nulls_and_bad_weights():
    bad_pt = op.Round10PointRecord(
        schema_version="round10.v1",
        block_id="b1",
        track_id="t1",
        sample_id="s1",
        voxel_pitch_um=op.PITCH_A_UM,
        position_zyx_vox=(10.0, 20.0, 30.0),
        tangent_u_zyx=None,
        tangent_v_zyx=None,
        normal_zyx=(0.0, 2.0, 0.0),  # Not unit length!
        sign_convention="right_handed_zyx_outward_positive",
        transform_version="native_zyx_affine_v1",
        mid_surface_correction_vox=None,
        signed_depth_offsets_vox=(-1.0, 0.0, 1.0),
        ct_stack=(100.0, None, 100.0),
        frozen_pred_stack=None,
        mask_acquired=True,
        mask_valid_sheet=True,
        mask_valid_interp=True,
        mask_tissue=True,
        area_mm2=None,
        source_sample_ids=("v1", "v2"),
        interpolation_weights=(0.0, 1.0),  # Zero weight forbidden!
        null_reasons={},  # Missing all required null reasons!
    )
    errs = op.validate_round10_v1_point(bad_pt)
    assert any("unit length" in e for e in errs)
    assert any("strictly positive" in e for e in errs)
    assert any("ct_stack" in e for e in errs)
    assert any("tangent_u_zyx" in e for e in errs)


def test_architectural_firewall_t10a_and_c1_prediction_free():
    """Verify T10-A and T10-C1 function signatures and fixtures accept zero prediction volumes."""
    for fn in (
        op.a1_m1_structure_tensor_triage,
        op.a1_m2_spectral_bayesian_triage,
        op.a2_m1_contiguous_two_row,
        op.a2_m2_minimax_gap_adaptive,
        op.c1_m1_masked_weingarten_turnback,
        op.c1_m2_multiscale_hessian_conflict_aware,
    ):
        sig = inspect.signature(fn)
        assert "pred" not in str(sig).lower()
        assert "ink" not in str(sig).lower()
    # SubstrateTileFixture has no prediction attribute
    assert not hasattr(op.SubstrateTileFixture, "frozen_pred_stack")
    assert not hasattr(op.ProbeVolumeFixture, "frozen_pred_stack")


# -----------------------------------------------------------------------------
# 1. T10-A1 · Input Validity, Triage & Separability
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("pitch_um", op.SUPPORTED_PITCHES_UM)
def test_t10a1_separates_corrupt_empty_sparse_compressed_tilted_and_weak_probes(pitch_um: float):
    ref, fixtures = op.build_t10a1_fixtures(seed=op.DEFAULT_SEED, pitch_um=pitch_um)
    by_name = {f.name: f for f in fixtures}

    # Legacy raw reproduces the all-zero = 1.0 bug!
    raw_zero = op.a1_legacy_raw_triage(by_name["corrupt_all_zero"], ref)
    assert raw_zero.legacy_probe_max_score == 1.0
    assert raw_zero.action == "ACQUIRE_NORMAL"

    for fn in (op.a1_m1_structure_tensor_triage, op.a1_m2_spectral_bayesian_triage):
        # Confirmed invalid inputs MUST be rejected before full inference
        for inv_name in ("corrupt_all_zero", "corrupt_nan_slab", "blank_constant_chunk"):
            dec = fn(by_name[inv_name], ref)
            assert dec.action == "REJECT_CONFIRMED_INVALID", f"{fn.__name__} failed on {inv_name}"
            assert dec.predicted_state == "INVALID_MISSING_OR_CORRUPT"

        # Genuine empty air is NOT corrupt: shadow warning only, never hard-rejected as corrupt
        dec_air = fn(by_name["genuine_empty_air"], ref)
        assert dec_air.action == "SHADOW_WARNING_RETAIN"
        assert dec_air.predicted_state == "GENUINE_EMPTY_SPACE"

        # Sparse intact tissue MUST be retained (never discarded)
        dec_sparse = fn(by_name["sparse_intact_tissue"], ref)
        assert dec_sparse.action == "ACQUIRE_NORMAL"
        assert dec_sparse.predicted_state == "SPARSE_INTACT_TISSUE"

        # Low-contrast compressed sheets flagged for low separability & retained in shadow
        dec_comp = fn(by_name["low_contrast_compressed_sheets"], ref)
        assert dec_comp.action != "REJECT_CONFIRMED_INVALID"
        assert dec_comp.predicted_state == "LOW_CONTRAST_COMPRESSED"
        assert dec_comp.separability_score is not None and dec_comp.separability_score < 0.50

        # Highly tilted 68-degree sheet recovered cleanly (rotation-invariant)
        dec_tilt = fn(by_name["highly_tilted_sheets_68deg"], ref)
        assert dec_tilt.action == "ACQUIRE_NORMAL"
        assert dec_tilt.p_recoverable is not None and dec_tilt.p_recoverable >= 0.55

        # Partial padding masked cleanly with accurate support fraction < 0.85
        dec_pad = fn(by_name["partial_padding_boundary"], ref)
        assert dec_pad.action == "ACQUIRE_NORMAL"
        assert dec_pad.support_fraction < 0.85

        # Informative band with all legacy probe scores < 0.01 triggers targeted resampling & shadow warning
        dec_weak = fn(by_name["informative_band_all_probes_lt_001"], ref)
        assert dec_weak.legacy_probe_max_score < 0.01
        assert dec_weak.resampled is True
        assert dec_weak.action == "SHADOW_WARNING_RETAIN"
        assert dec_weak.p_recoverable is not None and dec_weak.p_recoverable >= 0.55


# -----------------------------------------------------------------------------
# 2. T10-A2 · Corridor Design & Defect Taxonomy
# -----------------------------------------------------------------------------

def test_t10a2_corridor_budget_matching_dropouts_and_perfect_coverage_defects():
    # Clean guide: cap-14 drops >=25 cells and creates dropouts; minimax adaptive at budget 36 beats cap-14 & 2-row
    g_clean = op.make_synthetic_corridor_band(seed=op.DEFAULT_SEED, pitch_um=op.PITCH_A_UM, defect_type="none")
    r_cap14 = op.a2_legacy_cap14(g_clean, budget_xy=36)
    r_uncap = op.a2_uncapped_reference(g_clean)
    r_2row = op.a2_m1_contiguous_two_row(g_clean, budget_xy=36, spend_dedup_savings=True)
    r_2row_no = op.a2_m1_contiguous_two_row(g_clean, budget_xy=36, spend_dedup_savings=False)
    r_adapt = op.a2_m2_minimax_gap_adaptive(g_clean, budget_xy=36, moving_aperture=True)

    assert r_cap14["dropped_cells_vs_uncapped"] >= 25
    assert r_cap14["dropout_runs"] >= 2
    assert r_uncap["dropout_runs"] == 0
    assert r_2row_no["unused_xy_budget"] >= 0
    assert r_adapt["realized_xy_cells"] == 36
    assert r_adapt["unused_xy_budget"] == 0
    assert r_adapt["dropout_runs"] == 0
    assert r_adapt["longest_usable_run_mm"] > r_cap14["longest_usable_run_mm"]
    assert r_adapt["min_margin_vox"] >= r_2row["min_margin_vox"]

    # Radial exit vs coverage hole separation
    g_exit = op.make_synthetic_corridor_band(seed=op.DEFAULT_SEED, pitch_um=op.PITCH_A_UM, defect_type="radial_exit")
    r_exit_fixed = op.a2_m2_minimax_gap_adaptive(g_exit, budget_xy=36, moving_aperture=False)
    r_exit_move = op.a2_m2_minimax_gap_adaptive(g_exit, budget_xy=36, moving_aperture=True)
    assert r_exit_fixed["radial_exit_pts"] > 0
    assert r_exit_move["radial_exit_pts"] == 0
    assert r_exit_move["longest_usable_run_mm"] > r_exit_fixed["longest_usable_run_mm"]

    # Perfect cube coverage STILL leaves cavity, fold, or track switch diagnosed separately!
    for defect in ("cavity", "fold", "track_switch"):
        g_def = op.make_synthetic_corridor_band(seed=op.DEFAULT_SEED, pitch_um=op.PITCH_A_UM, defect_type=defect)
        r_def = op.a2_uncapped_reference(g_def)
        assert r_def["perfect_cube_coverage"] is True
        assert r_def["coverage_hole_pts"] == 0
        assert r_def["radial_exit_pts"] == 0
        assert r_def["perfect_coverage_defect"] == f"{defect}_under_perfect_coverage"
        assert r_def["longest_usable_run_mm"] < r_def["total_arc_mm"]


# -----------------------------------------------------------------------------
# 3. T10-A3 · Continuity Metrology
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("pitch_um", op.SUPPORTED_PITCHES_UM)
def test_t10a3_exact_arc_single_jacobian_and_defect_sensitivity(pitch_um: float):
    surfs = op.make_synthetic_continuity_surfaces(seed=op.DEFAULT_SEED, pitch_um=pitch_um)
    cyl = surfs["analytical_cylinder"]
    m1_cyl = op.a3_m1_arc_jacobian_window(cyl)
    # Exact analytical recovery of cylinder arc (18 mm) and single-Jacobian area (54 mm^2)
    assert m1_cyl["analytical_arc_rel_err"] is not None and m1_cyl["analytical_arc_rel_err"] < 1e-3
    assert m1_cyl["analytical_area_rel_err"] is not None and m1_cyl["analytical_area_rel_err"] < 1e-3
    assert m1_cyl["n_sample_intervals"] == cyl.pos_zyx_vox.shape[2] - 1

    # Recovered track with cavity + fold-back + radial jump + uncovered tissue
    rec = surfs["recovered_track_multi_defect"]
    base_rec = op.a3_base_pointwise_run(rec)
    m1_rec = op.a3_m1_arc_jacobian_window(rec)
    m2_rec = op.a3_m2_geodesic_topology_continuity(rec)

    assert m1_rec["fold_back_intervals"] >= 1
    assert m1_rec["jump_events"] >= 1
    assert m1_rec["uncovered_tissue_mm"] > 0.5
    # Stack ±8 validity differs from center lamina tissue because cavity has valid CT air stack!
    assert m1_rec["valid_stack_pm8_frac"] > m1_rec["valid_tissue_center_frac"]
    # Baseline overstates longest run because it ignores folds & track-switch jumps
    assert base_rec["longest_stable_run_mm"] > m1_rec["longest_stable_run_mm"]
    # Larger sliding window (10 mm) is monotonically <= smaller window (1.5 mm)
    assert m1_rec["window_sensitivity"]["10.0mm"]["longest_stable_run_mm"] <= m1_rec["window_sensitivity"]["1.5mm"]["longest_stable_run_mm"]
    assert m2_rec["fold_back_cuts"] >= 1 and m2_rec["jump_cuts"] >= 1


# -----------------------------------------------------------------------------
# 4. T10-A4 · Lattice Phase Stability & Seam Audit
# -----------------------------------------------------------------------------

def test_t10a4_phase_modulo_192_and_correlation_trap_counterexample():
    # Assert phase verification catches wrong offsets
    with pytest.raises(AssertionError):
        op.assert_lattice_phase((1024, 384 + 50, 576 + 96), (1024, 384, 576), (96, 96), 0)

    runs, boxes = op.build_t10a4_phase_factorial(seed=op.DEFAULT_SEED, pitch_um=op.PITCH_A_UM, inject_seam_artifact=True)
    common = np.logical_and.reduce([r.valid_mask for r in runs.values()])

    # Counterexample: global Pearson r is high (>0.90) YET localized cube-edge seam causes high edge disp & flips!
    base_xy = op.a4_base_correlation_only(runs["orig_fixed"], runs["half_xy_fixed"])
    m1_fixed = op.a4_m1_phase_asserted_seam_audit(runs["orig_fixed"], runs["half_xy_fixed"], common, boxes)
    m1_exp = op.a4_m1_phase_asserted_seam_audit(runs["orig_expanded"], runs["half_xy_expanded"], common, boxes)
    m2_fixed = op.a4_m2_boundary_stratified_bootstrap(runs["orig_fixed"], runs["half_xy_fixed"], common, boxes, seed=op.DEFAULT_SEED)

    assert base_xy["pearson_r"] > 0.90
    assert base_xy["naive_seam_free_claim"] is True  # Correlation-only is fooled!
    assert m1_fixed["seam_discontinuity_detected"] is True
    assert m1_fixed["edge_disp_p95_um"] > m1_fixed["interior_disp_p95_um"] + 5.0
    assert m1_fixed["edge_crossing_flip_rate"] > m1_fixed["interior_crossing_flip_rate"]
    # Expanded support reduces boundary seam displacement compared to fixed support
    assert m1_exp["edge_disp_p95_um"] < m1_fixed["edge_disp_p95_um"]
    assert m2_fixed["statistically_elevated_seam"] is True


# -----------------------------------------------------------------------------
# 5. T10-A5 · Cost Accounting & Shadow Skip Risk Bound
# -----------------------------------------------------------------------------

def test_t10a5_cost_accounting_undefined_local_cu_and_clustered_skip_bound():
    # Exact analytical sample size check: k=0 requires >=299 independent units for U95 <= 1%
    assert op.min_independent_units_for_target(0.01, 0.05, k=0) == 299
    assert op.clopper_pearson_upper_95(0, 299) <= 0.01
    assert op.clopper_pearson_upper_95(0, 298) > 0.01

    ledger = op.AcquisitionLedger(
        run_label="test_clustered_389",
        is_local_run=True,
        n_cubes_succeeded=252,
        n_cubes_failed=36,
        n_probes=64,
        n_retries=14,
        n_shadow_skipped_candidates=42,
        stable_run_mm_per_band=[30.0] * 7 + [0.0],
        unique_stable_cm2_per_band=[1.75] * 7 + [0.0],
        probe_s=18.0,
        inference_s=140.0,
        failure_s=20.0,
        retry_s=12.0,
        io_s=30.0,
        sync_s=8.0,
        shadow_eval_s=4.0,
        io_gb=48.0,
        n_usable_trials_total=389,
        n_independent_clusters=12,
        k_usable_shadow_discarded=0,
        actual_cloud_cu=0.0,
    )
    base = op.a5_base_naive_cost_and_bound(ledger)
    m1 = op.a5_m1_full_ledger_cluster_cp(ledger)
    m2 = op.a5_m2_full_ledger_kish_bayesian(ledger)

    # Naive overestimates throughput and FALSELY claims <=1% skip safety on 0/389 clustered cubes!
    assert base["mm_per_local_s"] > m1["mm_per_local_s"]
    assert base["naive_claims_safe_le_1pct"] is True

    # Full ledger yields strictly undefined actual cloud CU on local runs & blocks active skip!
    assert m1["mm_per_actual_cloud_cu"] is None
    assert m1["unique_cm2_per_actual_cloud_cu"] is None
    assert m1["actual_cloud_cu_null_reason"] is not None
    assert m1["skip_safety_established"] is False
    assert m1["active_skip_authorized"] is False
    assert m1["u95_cluster_cp"] > 0.20
    assert m2["skip_safety_established"] is False


# -----------------------------------------------------------------------------
# 6. T10-C1 · CT-Only Substrate Classification
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("pitch_um", op.SUPPORTED_PITCHES_UM)
def test_t10c1_masked_substrate_fold_recall_cavity_preservation_and_boundary_safety(pitch_um: float):
    fixtures = op.build_t10c1_substrate_fixtures(seed=op.DEFAULT_SEED, pitch_um=pitch_um, n_per_class=12)
    r_base = op.evaluate_c1_benchmark(fixtures, op.c1_base_legacy_void_deriv, "C1_Base")
    r_m1 = op.evaluate_c1_benchmark(fixtures, op.c1_m1_masked_weingarten_turnback, "C1_M1")
    r_m2 = op.evaluate_c1_benchmark(fixtures, op.c1_m2_multiscale_hessian_conflict_aware, "C1_M2")

    # Legacy baseline has 0% recall on clean interior folds and triggers 100% false alarms on missing-data boundaries
    assert r_base["fold_recall_clean_boundary"] == 0.0
    assert r_base["intact_missing_boundary_fp_rate"] > 0.50

    # M1 and M2 achieve strong fold recall, preserve observable_cavity flag, and zero missing-boundary FP!
    for res in (r_m1, r_m2):
        assert res["fold_recall"] is not None and res["fold_recall"] >= 0.85
        assert res["fold_recall_clean_boundary"] >= 0.85
        assert res["observable_cavity_flag_recall"] >= 0.90
        assert res["intact_missing_boundary_fp_rate"] == 0.0
        assert res["overall_accuracy"] > r_base["overall_accuracy"] + 0.30


# -----------------------------------------------------------------------------
# 7. T10-C2 · Stroke Geometry & Morphology Descriptors
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("pitch_um", op.SUPPORTED_PITCHES_UM)
def test_t10c2_morphology_beats_pointwise_p99_and_degrades_gracefully_without_c1(pitch_um: float):
    fixtures = op.build_t10c2_morphology_fixtures(seed=op.DEFAULT_SEED, pitch_um=pitch_um, n_per_type=15)
    r_base = op.evaluate_c2_matched_recall_and_budget(fixtures, "C2_Base_PointwiseP99", use_c1_features=True)
    r_m1 = op.evaluate_c2_matched_recall_and_budget(fixtures, "C2_M1_SkeletonPersistence", use_c1_features=True)
    r_m2 = op.evaluate_c2_matched_recall_and_budget(fixtures, "C2_M2_BarcodeRibbon", use_c1_features=True)
    r_m2_noc1 = op.evaluate_c2_matched_recall_and_budget(fixtures, "C2_M2_BarcodeRibbon", use_c1_features=False)

    # Both M1 and M2 sharply reduce review minutes to reach 90% recall vs pointwise p99
    assert r_m1["review_minutes_for_target_recall"] < r_base["review_minutes_for_target_recall"]
    assert r_m2["review_minutes_for_target_recall"] < r_base["review_minutes_for_target_recall"]
    # High precision at 90% recall and preserved recall on tiny_real_mark and thick_truncated_stroke
    assert r_m2["precision_at_target_recall"] > r_base["precision_at_target_recall"] + 0.25
    assert r_m2["subtype_recall_at_matched_budget"]["tiny_real_mark"] >= 0.80
    assert r_m2["subtype_recall_at_matched_budget"]["thick_truncated_stroke"] >= 0.80
    # Graceful operation when optional C1 features are missing (B/D compatibility!)
    assert r_m2_noc1["precision_at_target_recall"] > r_base["precision_at_target_recall"] + 0.15


# -----------------------------------------------------------------------------
# 8. Partitioning, Embargo & Seed-42 Determinism
# -----------------------------------------------------------------------------

def test_partition_embargo_and_historical_exclusion_verifier():
    good_blocks = [
        op.PartitionBlock("train_01", "grp_t1", "excluded_training", op.PITCH_A_UM, (0, 256, 0, 256), 32, "verified_pos"),
        op.PartitionBlock("legacy_purported_pos_ct", "grp_hist", "development", op.PITCH_A_UM, (1000, 1256, 1000, 1256), 16, "unknown", is_historical_exposed=True),
        op.PartitionBlock("cal_01", "grp_c1", "calibration", op.PITCH_A_UM, (2000, 2256, 2000, 2256), 16, "verified_pos"),
        op.PartitionBlock("acc_01", "grp_a1", "acceptance", op.PITCH_A_UM, (3000, 3256, 3000, 3256), 16, "verified_pos"),
        op.PartitionBlock("acc_02", "grp_a2", "acceptance", op.PITCH_A_UM, (3500, 3756, 3000, 3256), 16, "small_trunc_pos"),
        op.PartitionBlock("acc_03", "grp_a3", "acceptance", op.PITCH_A_UM, (4000, 4256, 3000, 3256), 16, "parallel_stroke_pos"),
        op.PartitionBlock("acc_04", "grp_a4", "acceptance", op.PITCH_A_UM, (4500, 4756, 3000, 3256), 16, "verified_ink_free_artifact"),
        op.PartitionBlock("acc_05", "grp_a5", "acceptance", op.PITCH_A_UM, (5000, 5256, 3000, 3256), 16, "unknown"),
    ]
    ok = op.verify_partition_and_embargo(good_blocks, largest_xy_patch_vox=256)
    assert ok["valid"] is True
    assert ok["unknown_count_preserved"] == 2

    # Inject leakage: excluded legacy pair in calibration + embargo violation + split physical group
    bad_blocks = list(good_blocks) + [
        op.PartitionBlock("legacy_purported_neg_ct", "grp_bad1", "calibration", op.PITCH_A_UM, (6000, 6256, 6000, 6256), 16, "unknown"),
        op.PartitionBlock("too_close_to_train", "grp_bad2", "acceptance", op.PITCH_A_UM, (350, 606, 350, 606), 32, "verified_pos"),
        op.PartitionBlock("acc_01_shifted_crop", "grp_a1", "calibration", op.PITCH_A_UM, (7000, 7256, 7000, 7256), 16, "verified_pos"),
    ]
    bad = op.verify_partition_and_embargo(bad_blocks, largest_xy_patch_vox=256)
    assert bad["valid"] is False
    assert any("excluded_historical_pair_leaked" in v for v in bad["violations"])
    assert any("embargo_violation" in v for v in bad["violations"])
    assert any("physical_group_split_across_partitions" in v for v in bad["violations"])


def test_seed42_full_tournament_determinism():
    r1 = op.run_full_tournament(seed=op.DEFAULT_SEED)
    r2 = op.run_full_tournament(seed=op.DEFAULT_SEED)
    # Deterministic scientific metrics must match bit-for-bit (excluding wall-clock timings)
    for key in ("round10_v1_example", "T10_A1", "T10_A2", "T10_A3", "T10_A4", "T10_A5", "T10_C1", "T10_C2"):
        assert r1[key] == r2[key], f"Non-deterministic output in {key}"
    assert r1["streaming_benchmark"]["within_10gb_budget"] is True
    assert r1["streaming_benchmark"]["yield_per_actual_cloud_cu"] is None
