"""Round 10.1 Regression Tests — Common-Grid Validity, B1 Controls, B2 2×2, Ownership, A3, A4 & Windows RSS."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab import turn10b_operators as op10b  # noqa: E402
from vesuvius_lab.round10_1_b1_b2 import (  # noqa: E402
    compute_mask_normalized_dog_2d,
    evaluate_b2_score_surface_both_peak_rules,
    run_b1_synthetic_controls,
    run_b2_synthetic_ground_truth_benchmark,
)
from vesuvius_lab.round10_1_companion_hygiene import (  # noqa: E402
    build_phase_partition_origins,
    reference_unoptimized_joint_exclusivity,
    stitch_indexed_subset_sparse_volume,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    compute_component_joint_exclusivity,
    project_neighbor_to_target_physical_grid,
)


def _mk_plane(
    tid: str,
    idx: int,
    *,
    shape: tuple[int, int] = (20, 20),
    offset_zyx: tuple[float, float, float] = (24.0, 24.0, 24.0),
    step_u: float = 1.0,
    step_v: float = 1.0,
    valid2d: np.ndarray | None = None,
    pred_val: float = 0.75,
    pitch_um: float = 8.64,
) -> op10a.TrackSurface:
    h, w = shape
    u, v = np.indices(shape, dtype=np.float64)
    n = np.zeros((*shape, 3), dtype=np.float64)
    n[..., 1] = 1.0
    pos = np.stack([
        offset_zyx[0] + (u - h / 2.0) * step_u,
        offset_zyx[1] + np.zeros_like(u),
        offset_zyx[2] + (v - w / 2.0) * step_v,
    ], axis=-1)
    valid = np.ones(shape, dtype=bool) if valid2d is None else np.asarray(valid2d, dtype=bool)
    mask = np.broadcast_to(valid[..., None], (*shape, 17)).copy()
    return op10a.TrackSurface(
        track_id=tid,
        track_order_index=idx,
        pitch_um=pitch_um,
        pos_zyx=np.where(valid[..., None], pos, np.nan),
        mid_correction_vx=np.zeros(shape, dtype=np.float64),
        unit_normal_zyx=n,
        normal_valid_mask=valid,
        ct_stack=np.full(mask.shape, 100.0, dtype=np.float32),
        pred_stack=np.full(mask.shape, pred_val, dtype=np.float32),
        depth_offsets_vx=np.arange(-8.0, 9.0),
        mask_acquired=mask,
        mask_valid_sheet=mask,
        mask_valid_interp=mask,
        mask_tissue=mask,
    )


def test_common_grid_rejects_isolated_and_collinear_neighbors_preserves_subpixel() -> None:
    target = _mk_plane("a", 0, offset_zyx=(24.0, 24.0, 24.0))

    # 1. Single isolated neighbor vertex -> 0 metric projections; 399 only in diagnostic field
    single = np.zeros((20, 20), dtype=bool)
    single[10, 10] = True
    nb_single = _mk_plane("b_single", 1, offset_zyx=(24.1, 28.0, 24.0), valid2d=single)
    p_single = project_neighbor_to_target_physical_grid(target, nb_single)
    assert int(p_single["proj_valid_mask"].sum()) == 0
    assert int(p_single["nearest_only_diag_mask"].sum()) >= 399
    assert p_single["diagnostics"]["n_metric_kept"] == 0
    assert p_single["diagnostics"]["n_nearest_only_diagnostic"] >= 399

    # 2. Collinear 1D neighbor strip -> 0 metric projections
    collin = np.zeros((20, 20), dtype=bool)
    collin[10, :] = True
    nb_col = _mk_plane("b_col", 1, offset_zyx=(24.1, 28.0, 24.0), valid2d=collin)
    p_col = project_neighbor_to_target_physical_grid(target, nb_col)
    assert int(p_col["proj_valid_mask"].sum()) == 0
    assert p_col["diagnostics"]["n_metric_kept"] == 0

    # 3. Legacy flag replays historical nearest fallback explicitly
    p_leg = project_neighbor_to_target_physical_grid(target, nb_single, allow_nearest_fallback_in_fit=True)
    assert int(p_leg["proj_valid_mask"].sum()) >= 399

    # 4. Known subpixel unequal-grid recovery preserved exactly
    uu_a, vv_a = np.meshgrid(np.arange(16, dtype=np.float64), np.arange(16, dtype=np.float64), indexing="ij")
    uu_b, vv_b = np.meshgrid(np.arange(26, dtype=np.float64), np.arange(24, dtype=np.float64), indexing="ij")
    sa = _mk_plane("sa", 0, shape=(16, 16), offset_zyx=(28.0, 24.0, 28.0))
    sb = _mk_plane("sb", 1, shape=(26, 24), offset_zyx=(29.5, 28.0, 29.25))
    # Explicit exact positions matching Gate 2 test geometry
    sa.pos_zyx[:] = np.stack([20.0 + uu_a, 24.0 + np.zeros_like(uu_a), 20.0 + vv_a], axis=-1)
    sb.pos_zyx[:] = np.stack([16.5 + uu_b, 28.0 + np.zeros_like(uu_b), 17.25 + vv_b], axis=-1)
    p_sub = project_neighbor_to_target_physical_grid(sa, sb)
    assert bool(p_sub["proj_valid_mask"][8, 8]) is True
    assert p_sub["ub0_map"][8, 8] == pytest.approx(11.5, abs=1e-6)
    assert p_sub["vb0_map"][8, 8] == pytest.approx(10.75, abs=1e-6)


def test_b1_controls_separate_step2_vertex_reuse_from_continuous_area_ratio() -> None:
    regs = run_b1_synthetic_controls(pitch_um=8.640)
    assert regs["equal_step_1"]["discrete_nearest"]["multiplicity"]["collision_ratio"] == pytest.approx(0.0, abs=1e-6)
    assert regs["unequal_step_2"]["discrete_nearest"]["multiplicity"]["collision_ratio"] == pytest.approx(0.5, abs=1e-4)
    assert regs["unequal_step_2"]["discrete_nearest"]["b1_many_to_one_flag"] is True
    # Continuous metric & triangle report exact target/source area ratio ~0.5 (target step 1 vs neighbor step 2)
    assert regs["unequal_step_2"]["local_metric"]["area_ratio_target_over_source"]["median"] == pytest.approx(0.5, abs=1e-3)
    assert regs["unequal_step_2"]["continuous_triangle"]["area_ratio_target_over_source"]["median"] == pytest.approx(0.5, abs=1e-3)
    assert regs["unequal_step_2"]["local_metric"]["fb_error_median_um"] == pytest.approx(0.0, abs=1e-4)
    assert regs["unequal_step_2"]["continuous_triangle"]["fb_error_median_um"] == pytest.approx(0.0, abs=1e-4)


def test_b2_dog_cupping_invariance_parity_and_synthetic_safety_states() -> None:
    # 1. Mask-normalized DoG invariance to additive linear cupping gradient
    rng = np.random.default_rng(7)
    h, w = 96, 96
    base = 120.0 + rng.normal(0.0, 5.0, (h, w))
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    mask = np.ones((h, w), dtype=bool)
    mask[40:48, 40:48] = False
    d0, m0 = compute_mask_normalized_dog_2d(base, mask, 8.640)
    d1, m1 = compute_mask_normalized_dog_2d(base + 50.0 * yy - 35.0 * xx, mask, 8.640)
    assert np.array_equal(m0, m1)
    assert float(np.median(np.abs(d0[m0] - d1[m1]))) < 1.5

    # 2. Legacy_3px rule inside shared-score-surface evaluator matches op10a.b2_ct_bidirectional_true_inverse verbatim
    ia = np.where(mask, base, 0.0)
    ref = op10a.b2_ct_bidirectional_true_inverse(ia, mask, ia, mask, 8.640)
    both = evaluate_b2_score_surface_both_peak_rules(ia, mask, ia, mask, 8.640)
    assert both["legacy_3px"]["status"] == ref["status"]
    assert both["legacy_3px"]["peak_zncc"] == ref["peak_zncc"]
    assert both["legacy_3px"]["peak_margin"] == ref["peak_margin"]

    # 3. Synthetic 96-pair benchmark: zero false accepts on hard negatives & periodic fibers for DoG+Lobe
    synth = run_b2_synthetic_ground_truth_benchmark(pitch_um=8.640, seed=42)
    for arm_name in ("Raw_CT+Distinct_Outside_Lobe", "MaskNorm_DoG+Distinct_Outside_Lobe"):
        st = synth["arms"][arm_name]
        assert st["n_false_accepts_periodic"] == 0
        assert st["n_false_accepts_hard_neg"] == 0


def test_ownership_two_explicit_sides_and_vectorized_parity() -> None:
    sa = _mk_plane("a", 1, offset_zyx=(24.0, 30.0, 24.0), pred_val=0.75)
    sp = _mk_plane("p", 2, offset_zyx=(24.0, 34.0, 24.0), pred_val=0.25)
    sm = _mk_plane("m", 0, offset_zyx=(24.0, 26.0, 24.0), pred_val=0.25)
    comp = np.zeros((20, 20), dtype=bool)
    comp[5:15, 5:15] = True
    vshape = (64, 64, 64)

    # Empty neighbors without free boundary declaration -> MUST NOT be eligible!
    j_empty = compute_component_joint_exclusivity(sa, comp, vshape, {})
    assert j_empty["ownership_eligible"] is False
    assert j_empty["joint_exclusive_p95"] is None
    assert j_empty["ownership_category"] == "incomplete_side_evidence"

    # Verified + unknown/unindexed -> ineligible, one-sided diagnostic separated!
    j_one = compute_component_joint_exclusivity(
        sa, comp, vshape, {"plus_side": sp},
        side_outcomes={"plus_side": "verified_registered", "minus_side": "unresolved_or_unindexed"},
    )
    assert j_one["ownership_eligible"] is False
    assert j_one["joint_exclusive_p95"] is None
    assert j_one["one_sided_diagnostic_side"] == "plus_side"
    assert j_one["one_sided_diagnostic_exclusive_p95"] == pytest.approx(0.75, abs=1e-6)

    # Verified + failed -> ineligible
    j_fail = compute_component_joint_exclusivity(
        sa, comp, vshape, {"plus_side": sp},
        side_outcomes={"plus_side": "verified_registered", "minus_side": "failed_registration"},
    )
    assert j_fail["ownership_eligible"] is False
    assert j_fail["exclusivity_missing_reason"] == "unidentifiable_neighbor_ct_registration"

    # Verified + insufficient support -> ineligible
    j_ins = compute_component_joint_exclusivity(
        sa, comp, vshape, {"plus_side": sp},
        side_outcomes={"plus_side": "verified_registered", "minus_side": "insufficient_support"},
    )
    assert j_ins["ownership_eligible"] is False
    assert j_ins["exclusivity_missing_reason"] == "insufficient_neighbor_side_support"

    # Verified + demonstrated_free_boundary -> separate category (never conflated with two-sided contact!)
    j_fb = compute_component_joint_exclusivity(
        sa, comp, vshape, {"plus_side": sp},
        side_outcomes={"plus_side": "verified_registered", "minus_side": "demonstrated_free_boundary"},
    )
    assert j_fb["ownership_eligible"] is False
    assert j_fb["two_sided_contact_verified"] is False
    assert j_fb["ownership_category"] == "demonstrated_free_boundary_separate"
    assert j_fb["free_boundary_exclusive_p95"] == pytest.approx(0.75, abs=1e-6)

    # Two verified sides -> eligible & bit-identical parity against unoptimized reference loop!
    j_opt = compute_component_joint_exclusivity(
        sa, comp, vshape, {"plus_side": sp, "minus_side": sm},
        side_outcomes={"plus_side": "verified_registered", "minus_side": "verified_registered"},
    )
    j_ref = reference_unoptimized_joint_exclusivity(sa, comp, vshape, {"plus_side": sp, "minus_side": sm})
    assert j_opt["ownership_eligible"] is True
    assert j_opt["two_sided_contact_verified"] is True
    assert j_opt["joint_exclusive_pixel_count"] == j_ref["joint_exclusive_pixel_count"]
    assert j_opt["joint_exclusive_p95"] == j_ref["joint_exclusive_p95"]
    assert j_opt["joint_exclusive_mean"] == j_ref["joint_exclusive_mean"]
    assert np.array_equal(j_opt["joint_two_side_exclusive_mask"], j_ref["joint_two_side_exclusive_mask"])


def test_a3_zero_placeholder_immunity_and_independent_mask_guard() -> None:
    V, U = 10, 40
    pos = np.zeros((3, V, U), dtype=np.float64)
    nrm = np.zeros((3, V, U), dtype=np.float64)
    for j in range(U):
        pos[2, :, j] = j * 10.0
    pos[1, :, :] = np.arange(V)[:, None] * 10.0
    nrm[0, :, :] = 1.0
    acq = np.ones((V, U), dtype=bool)
    # Create an interior gap & zero-fill its geometry (simulating v2 archive zero-fill!)
    acq[:, 15:20] = False
    acq[:5, 20:22] = False
    pos[:, ~acq] = 0.0
    nrm[:, ~acq] = 0.0

    grid = op10b.SurfaceContinuityGrid(
        name="gap_test",
        pos_zyx_vox=pos,
        normal_zyx=nrm,
        valid_stack_pm8=acq.copy(),
        valid_tissue_center=acq.copy(),
        acquired_mask=acq,
        native_ct_tissue_mask=acq.copy(),
        voxel_pitch_um=9.362,
        native_ct_tissue_independent=False,
    )
    r_fix = op10b.a3_m1_arc_jacobian_window(grid, respect_geometry_validity=True)
    assert r_fix["fold_back_intervals"] == 0
    assert r_fix["jump_events"] == 0
    assert r_fix["no_valid_pair_intervals"] >= 4
    assert r_fix["uncovered_tissue_mm"] is None
    assert r_fix["uncovered_tissue_status"] == "unavailable_no_independent_native_mask"
    # Raw unmasked mode reproduces the false fold explosion
    r_raw = op10b.a3_m1_arc_jacobian_window(grid, respect_geometry_validity=False)
    assert r_raw["fold_back_intervals"] > 0


def test_a4_indexed_subset_stitching_preserves_original_shard_indices(tmp_path: Path) -> None:
    exact = [(0, 0, 0), (0, 192, 0)]
    shifted = [(0, 0, 0), (0, 96, 32), (0, 192, 192)]
    part = build_phase_partition_origins(exact, shifted, stride=192)
    assert [i for i, _ in part["same_phase_gapfill_indexed"]] == [0, 2]
    assert [i for i, _ in part["phase_shifted_indexed"]] == [1]

    # Write distinct constant values into v_000, v_001, v_002
    for idx, val in ((0, 0.1), (1, 0.7), (2, 0.3)):
        np.save(tmp_path / f"v_{idx:03d}_champ3d.npy", np.full((256, 256, 256), val, dtype=np.float32))
    vol = stitch_indexed_subset_sparse_volume(part["phase_shifted_indexed"], tmp_path, "champ3d.npy")
    # Sample center of origin (0, 96, 32) -> MUST be 0.7 (from v_001), NOT 0.1 (from v_000)!
    got = vol.sample_points_trilinear(np.array([[128.0, 96.0 + 128.0, 32.0 + 128.0]]), fill_value=0.0)
    assert float(got[0]) == pytest.approx(0.7, abs=1e-3)


def test_windows_peak_rss_helper_succeeds_without_handle_error() -> None:
    rss_kb, ok = op10b._collect_process_peak_rss_kb()
    assert ok is True
    assert rss_kb > 0
    bench = op10b.run_streaming_resource_benchmark(seed=42)
    assert bench["rss_collection_succeeded"] is True
    assert bench["process_max_rss_mb"] is not None and bench["process_max_rss_mb"] > 0.0
