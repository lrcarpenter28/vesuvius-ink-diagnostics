"""Parity, integration & audit-guard tests for `vesuvius_fast` (PyO3 + maturin) and Round 10A/10B."""

from __future__ import annotations

import dataclasses
import numpy as np
import pytest

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab import turn10b_operators as op10b
from vesuvius_lab.round10_foundation import (
    _pack_trilinear_corners,
    compute_positive_weight_trilinear_overlap,
    compute_triangulated_sheet_area_and_arc,
    profile_round10_operator,
    register_ct_all_integer_lags_with_reverse_map,
    verify_rust_vs_python_parity,
)
from vesuvius_lab.round10_integration import (
    b1_physical_bidirectional_3d_culled,
    b3_max_contributor_attribution_dual,
    bridge_10b_to_10a_component_handoff,
    classify_substrate_c1_physical_tile,
    plan_corridor_a2_m2_causal,
)
from vesuvius_lab.rust_accel import has_vesuvius_fast, vesuvius_fast_status


def test_vesuvius_fast_installed_and_abi3_metadata() -> None:
    assert has_vesuvius_fast() is True
    st = vesuvius_fast_status()
    assert st["available"] is True
    assert st["metadata"]["abi3_min_python"] == "3.12"
    assert int(st["metadata"]["rayon_num_threads"]) >= 1


def test_profiler_actually_forwards_backend_keyword() -> None:
    seen: list[str] = []

    def _dummy_op(x: int, *, backend: str = "python") -> dict[str, int | str]:
        seen.append(backend)
        return {"val": x, "backend_used": backend}

    out_py, m_py = profile_round10_operator("dummy", _dummy_op, 1, backend="python")
    out_rs, m_rs = profile_round10_operator("dummy", _dummy_op, 1, backend="rust")
    assert out_py["backend_used"] == "python" and m_py.backend == "python"
    assert out_rs["backend_used"] == "rust" and m_rs.backend == "rust"
    assert seen == ["python", "rust"]


def test_pack_trilinear_corners_exact_bit_parity_including_boundaries_and_nans() -> None:
    rng = np.random.default_rng(1234)
    pts = rng.uniform(0.0, 500.0, size=(2048, 3))
    special = np.array(
        [
            [10.0, 20.0, 30.0],
            [10.5, 20.0, 30.0],
            [10.0, 20.25, 30.75],
            [10.0 + 5e-10, 20.0, 30.0],
            [10.0 + 2e-9, 20.0, 30.0],
            [np.nan, 20.0, 30.0],
            [10.0, np.inf, 30.0],
        ],
        dtype=np.float64,
    )
    all_pts = np.concatenate([pts, special], axis=0)
    for pos_only in (True, False):
        py_ids = _pack_trilinear_corners(all_pts, positive_weight_only=pos_only, backend="python")
        rs_ids = _pack_trilinear_corners(all_pts, positive_weight_only=pos_only, backend="rust")
        assert np.array_equal(py_ids, rs_ids)


def test_trilinear_overlap_parity_on_random_tilted_and_empty_surfaces() -> None:
    rng = np.random.default_rng(77)
    hz, ws = 48, 64
    zz, ss = np.meshgrid(np.linspace(10.0, 60.0, hz), np.linspace(20.0, 90.0, ws), indexing="ij")
    pts_a = np.stack([zz, 50.0 + 0.15 * zz + 0.08 * ss, ss], axis=-1)
    nrm_a = np.zeros_like(pts_a)
    nrm_a[..., 1] = 1.0
    nrm_a /= np.linalg.norm(nrm_a, axis=-1, keepdims=True)
    delta_a = rng.uniform(-0.75, 0.75, size=(hz, ws))

    pts_b = pts_a.copy()
    pts_b[..., 1] += 4.2 + 0.5 * np.sin(0.1 * ss)
    pts_b[:4, :4, :] = np.round(pts_b[:4, :4, :])
    nrm_b = nrm_a.copy()
    delta_b = rng.uniform(-0.75, 0.75, size=(hz, ws))

    jm = np.ones((hz, ws), dtype=bool)
    jm[:5, -6:] = False

    py_out = compute_positive_weight_trilinear_overlap(
        pts_a[:, :-4, :], nrm_a[:, :-4, :], delta_a[:, :-4],
        pts_b[:, :-4, :], nrm_b[:, :-4, :], delta_b[:, :-4],
        joint_mask=jm[:, :-4],
        voxel_um=8.64,
        backend="python",
    )
    rs_out = compute_positive_weight_trilinear_overlap(
        pts_a[:, :-4, :], nrm_a[:, :-4, :], delta_a[:, :-4],
        pts_b[:, :-4, :], nrm_b[:, :-4, :], delta_b[:, :-4],
        joint_mask=jm[:, :-4],
        voxel_um=8.64,
        backend="rust",
    )
    rep = verify_rust_vs_python_parity(py_out, rs_out, rtol=1e-9, atol=1e-9)
    assert rep["passed"] is True
    assert py_out["n_positive_voxels_a"] == rs_out["n_positive_voxels_a"]
    assert py_out["n_potential_8corner_voxels_a"] == rs_out["n_potential_8corner_voxels_a"]

    jm_empty = np.zeros((hz, ws), dtype=bool)
    py_emp = compute_positive_weight_trilinear_overlap(
        pts_a, nrm_a, delta_a, pts_b, nrm_b, delta_b, joint_mask=jm_empty, backend="python"
    )
    rs_emp = compute_positive_weight_trilinear_overlap(
        pts_a, nrm_a, delta_a, pts_b, nrm_b, delta_b, joint_mask=jm_empty, backend="rust"
    )
    assert verify_rust_vs_python_parity(py_emp, rs_emp)["passed"] is True


def test_ct_registration_parity_identified_periodic_cycle_mismatch_and_missing() -> None:
    rng = np.random.default_rng(99)
    h, w = 80, 96
    base = rng.normal(100.0, 18.0, size=(h, w))
    mask = np.ones((h, w), dtype=bool)
    mask[:3, :] = False

    shifted_b = np.roll(np.roll(base, 2, axis=0), -4, axis=1) + rng.normal(0.0, 0.5, size=(h, w))
    shifted_a_on_b = np.roll(np.roll(base, -2, axis=0), 4, axis=1) + rng.normal(0.0, 0.5, size=(h, w))
    py_id = register_ct_all_integer_lags_with_reverse_map(
        base, mask, shifted_b, mask,
        ct_b_native=base, mask_b_native=mask, ct_a_on_b=shifted_a_on_b, mask_a_on_b=mask,
        max_lag_px=6, backend="python",
    )
    rs_id = register_ct_all_integer_lags_with_reverse_map(
        base, mask, shifted_b, mask,
        ct_b_native=base, mask_b_native=mask, ct_a_on_b=shifted_a_on_b, mask_a_on_b=mask,
        max_lag_px=6, backend="rust",
    )
    assert py_id["status"] == "IDENTIFIED"
    assert verify_rust_vs_python_parity(py_id, rs_id, rtol=1e-6, atol=1e-6)["passed"] is True

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    wave = np.sin(2.0 * np.pi * xx / 6.0) + 0.01 * np.cos(2.0 * np.pi * yy / 6.0)
    py_per = register_ct_all_integer_lags_with_reverse_map(
        wave, mask, wave, mask,
        ct_b_native=wave, mask_b_native=mask, ct_a_on_b=wave, mask_a_on_b=mask,
        max_lag_px=6, backend="python",
    )
    rs_per = register_ct_all_integer_lags_with_reverse_map(
        wave, mask, wave, mask,
        ct_b_native=wave, mask_b_native=mask, ct_a_on_b=wave, mask_a_on_b=mask,
        max_lag_px=6, backend="rust",
    )
    assert py_per["identifiable"] is False
    assert verify_rust_vs_python_parity(py_per, rs_per, rtol=1e-6, atol=1e-6)["passed"] is True

    bad_rev = np.roll(np.roll(base, 3, axis=0), -3, axis=1)
    py_bad = register_ct_all_integer_lags_with_reverse_map(
        base, mask, shifted_b, mask,
        ct_b_native=base, mask_b_native=mask, ct_a_on_b=bad_rev, mask_a_on_b=mask,
        max_lag_px=6, backend="python",
    )
    rs_bad = register_ct_all_integer_lags_with_reverse_map(
        base, mask, shifted_b, mask,
        ct_b_native=base, mask_b_native=mask, ct_a_on_b=bad_rev, mask_a_on_b=mask,
        max_lag_px=6, backend="rust",
    )
    assert "REVERSE_CYCLE_INCONSISTENT" in str(py_bad["abstention_reason"])
    assert verify_rust_vs_python_parity(py_bad, rs_bad, rtol=1e-6, atol=1e-6)["passed"] is True

    py_miss = register_ct_all_integer_lags_with_reverse_map(base, mask, None, None, backend="python")
    rs_miss = register_ct_all_integer_lags_with_reverse_map(base, mask, None, None, backend="rust")
    assert verify_rust_vs_python_parity(py_miss, rs_miss)["passed"] is True


def test_triangulated_sheet_area_parity_on_tilted_masked_surface() -> None:
    t1 = np.array([np.cos(np.radians(22.0)), np.sin(np.radians(22.0)), 0.0])
    t2 = np.array([0.0, np.sin(np.radians(31.0)), np.cos(np.radians(31.0))])
    uu = np.linspace(0.0, 90.0, 61)
    vv = np.linspace(0.0, 120.0, 81)
    ug, vg = np.meshgrid(uu, vv, indexing="ij")
    pts = ug[..., None] * t1[None, None, :] + vg[..., None] * t2[None, None, :]
    vm = np.ones((61, 81), dtype=bool)
    vm[10:15, 20:30] = False
    vm[55:, :] = False

    py_out = compute_triangulated_sheet_area_and_arc(pts, voxel_um=9.362, valid_mask=vm, backend="python")
    rs_out = compute_triangulated_sheet_area_and_arc(pts, voxel_um=9.362, valid_mask=vm, backend="rust")
    auto_out = compute_triangulated_sheet_area_and_arc(pts, voxel_um=9.362, valid_mask=vm, backend="auto")
    assert verify_rust_vs_python_parity(py_out, rs_out, rtol=1e-9, atol=1e-9)["passed"] is True
    assert verify_rust_vs_python_parity(py_out, auto_out, rtol=1e-9, atol=1e-9)["passed"] is True


@pytest.mark.parametrize("pitch_um", [8.640, 9.362])
def test_b3_max_contributor_rust_vs_python_parity_both_pitches_and_edge_cases(pitch_um: float) -> None:
    fx = op10a.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=pitch_um, seed=42)
    vol_shape = fx["vol_shape_zyx"]
    dec_keys = ("method", "insufficient_stack_support", "abstain_no_exclusive_evidence", "p3d_immutable_verified")

    # 1) Shared touching contact across ±2 vx, ±3 vx, and matched ±26.0 um
    oc = fx["overlooked_contact"]
    for kw in ({"window_half_vx": 2.0}, {"window_half_vx": 3.0}, {"window_half_vx": None, "window_half_um": 26.0}):
        py_res = b3_max_contributor_attribution_dual(
            oc["target"], oc["prev"], oc["mask"], vol_shape, backend="python", **kw
        )
        rs_res = b3_max_contributor_attribution_dual(
            oc["target"], oc["prev"], oc["mask"], vol_shape, backend="rust", **kw
        )
        assert verify_rust_vs_python_parity(py_res, rs_res, decision_keys=dec_keys, rtol=1e-6, atol=1e-6)["passed"] is True

    # 2) Single-face contact with non-unit crop blend weights + nonzero shift
    sf = fx["single_face_contact"]
    h, w = sf["target"].shape_uv
    cb = np.linspace(0.25, 1.0, h * w, dtype=np.float64).reshape(h, w)
    cb[0, :] = 0.0  # test zero blend weight exclusion
    py_sf = b3_max_contributor_attribution_dual(
        sf["target"], sf["plus"], sf["mask"], vol_shape, shift_uv_px=(1.0, -1.0),
        window_half_vx=3.0, crop_blend_weights_a=cb, crop_blend_weights_b=cb, backend="python",
    )
    rs_sf = b3_max_contributor_attribution_dual(
        sf["target"], sf["plus"], sf["mask"], vol_shape, shift_uv_px=(1.0, -1.0),
        window_half_vx=3.0, crop_blend_weights_a=cb, crop_blend_weights_b=cb, backend="rust",
    )
    assert verify_rust_vs_python_parity(py_sf, rs_sf, decision_keys=dec_keys, rtol=1e-6, atol=1e-6)["passed"] is True

    # 3) Parallel independent strokes + exact tie stress case
    ps = fx["parallel_strokes"]
    surf_tie = dataclasses.replace(ps["surf_a"], pred_stack=ps["surf_a"].pred_stack.copy())
    # Force exact ties between depth offsets 0 and +1 inside mask
    mid_k = int(np.argmin(np.abs(surf_tie.depth_offsets_vx)))
    surf_tie.pred_stack[:, :, mid_k + 1] = surf_tie.pred_stack[:, :, mid_k]
    py_tie = b3_max_contributor_attribution_dual(surf_tie, ps["surf_b"], ps["mask"], vol_shape, backend="python")
    rs_tie = b3_max_contributor_attribution_dual(surf_tie, ps["surf_b"], ps["mask"], vol_shape, backend="rust")
    assert py_tie["tie_counts"]["a"] == rs_tie["tie_counts"]["a"] and py_tie["tie_counts"]["a"] > 0
    assert verify_rust_vs_python_parity(py_tie, rs_tie, decision_keys=dec_keys, rtol=1e-6, atol=1e-6)["passed"] is True

    # 4) Insufficient ±8 vx stack support -> abstention parity
    py_ins = b3_max_contributor_attribution_dual(sf["insuff_target"], sf["plus"], sf["mask"], vol_shape, backend="python")
    rs_ins = b3_max_contributor_attribution_dual(sf["insuff_target"], sf["plus"], sf["mask"], vol_shape, backend="rust")
    assert py_ins["insufficient_stack_support"] is True and rs_ins["insufficient_stack_support"] is True
    assert verify_rust_vs_python_parity(py_ins, rs_ins, decision_keys=dec_keys, rtol=1e-6, atol=1e-6)["passed"] is True


def test_b1_culled_matches_full_b1_exactly() -> None:
    fx = op10a.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=8.640, seed=42)
    oc = fx["overlooked_contact"]
    full = op10a.b1_physical_bidirectional_3d(oc["target"], oc["all_surfaces"], oc["mask"], ct_volume_zyx=oc["ct_vol"])
    culled = b1_physical_bidirectional_3d_culled(oc["target"], oc["all_surfaces"], oc["mask"], ct_volume_zyx=oc["ct_vol"])
    assert culled["neighbor_track_ids"] == full["neighbor_track_ids"]
    assert culled["neighbor_side_reasons"] == full["neighbor_side_reasons"]
    assert culled["geometry_flags"] == full["geometry_flags"]
    assert verify_rust_vs_python_parity(full["side_metrics"], culled["side_metrics"], rtol=1e-6, atol=1e-6)["passed"] is True


def test_a2_m2_causal_blocks_oracle_and_clamps_jumps() -> None:
    guide = op10b.make_synthetic_corridor_band(seed=42, pitch_um=8.640, defect_type="radial_exit")
    # 1) Pre-acquisition causal mode must NEVER use guide.true_sheet_xy_vox
    res_pre = plan_corridor_a2_m2_causal(guide, budget_xy=36, observed_sheet_xy_vox=None)
    assert res_pre["oracle_true_sheet_used"] is False
    assert res_pre["causal_mode"] == "GUIDE_ONLY_PRE_ACQUISITION"
    assert res_pre["radial_exit_pts"] > 0  # confirms no oracle peek at excursion!

    # 2) Causal observed path with injected track-switch spike must clamp the spike
    obs_spike = guide.guide_xy_vox.copy()
    obs_spike[150:] += np.array([95.0, 0.0])  # sudden 95-vx track-switch jump
    res_clamped = plan_corridor_a2_m2_causal(guide, budget_xy=36, observed_sheet_xy_vox=obs_spike, max_step_jump_vox=12.0)
    assert res_clamped["oracle_true_sheet_used"] is False
    assert res_clamped["jump_clamped_steps"] >= 1


def test_c1_physical_tile_step_invariance_and_10b_to_10a_bridge() -> None:
    # Two tiles with identical physical fold curvature (2.0 mm span vs 3.0 mm span at same pixel_step_mm)
    fixtures = op10b.build_t10c1_substrate_fixtures(seed=42, pitch_um=8.640, n_per_class=2, grid_hw=(48, 48))
    fold_tile = next(t for t in fixtures if t.ground_truth_class == "fold" and not t.has_missing_boundary)
    full_step = 3.0 / 48.0
    res_full = classify_substrate_c1_physical_tile(fold_tile, pixel_step_mm=full_step, method="M2")
    assert res_full["predicted_class"] == "fold"
    assert res_full["ct_only_verified"] is True

    # Crop central 32x32 (2.0 mm span) keeping exact pixel_step_mm -> physical curvature stays fold (not inflated by 3.0/32!)
    sub = op10b.SubstrateTileFixture(
        tile_id="fold_crop_2mm",
        ground_truth_class="fold",
        has_observable_cavity=fold_tile.has_observable_cavity,
        voxel_pitch_um=fold_tile.voxel_pitch_um,
        ct_stack=fold_tile.ct_stack[:, 8:40, 8:40],
        normal_zyx=fold_tile.normal_zyx[:, 8:40, 8:40],
        tangent_u_zyx=fold_tile.tangent_u_zyx[:, 8:40, 8:40],
        mask_acquired=fold_tile.mask_acquired[8:40, 8:40],
        mask_valid_interp=fold_tile.mask_valid_interp[8:40, 8:40],
        mask_tissue=fold_tile.mask_tissue[8:40, 8:40],
        inter_sheet_spacing_um=fold_tile.inter_sheet_spacing_um[8:40, 8:40],
        has_missing_boundary=False,
    )
    res_crop = classify_substrate_c1_physical_tile(sub, pixel_step_mm=full_step, method="M2")
    assert res_crop["predicted_class"] == "fold"
    assert abs(res_crop["tile_physical_span_mm"] - 2.0) < 1e-3

    # Verify 10B -> 10A bridge works both with C2=None and with C1+C2 populated
    h_no_c2 = bridge_10b_to_10a_component_handoff(res_full, None)
    assert h_no_c2["optional_c_ct_substrate"]["fold_crest"] is True
    assert h_no_c2["optional_c_pred_shape"] is None

    c2_fix = op10b.build_t10c2_morphology_fixtures(seed=42, pitch_um=8.640, n_per_type=1)[0]
    c2_out = op10b.c2_score_component(c2_fix, operator="C2-M2", use_c1_features=True)
    h_both = bridge_10b_to_10a_component_handoff(res_full, c2_out)
    assert h_both["optional_c_pred_shape"]["prediction_dependent"] is True

    # Pass bridged C features cleanly into 10A B4-2 non-veto router
    fx = op10a.build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=8.640, seed=42)
    sf = fx["single_face_contact"]
    b1_r = op10a.b1_physical_bidirectional_3d(sf["target"], sf["all_surfaces"], sf["mask"], ct_volume_zyx=sf["ct_vol"])
    b3_r = b3_max_contributor_attribution_dual(sf["target"], sf["plus"], sf["mask"], fx["vol_shape_zyx"], backend="rust")
    cues = op10a.extract_b4_challenge_features(sf["target"], sf["mask"])
    b4_no_c = op10a.b4_multicue_nonveto_disposition(b1_r, {"plus_side": None, "minus_side": None}, {"plus_side": b3_r, "minus_side": None}, cues)
    b4_with_c = op10a.b4_multicue_nonveto_disposition(
        b1_r, {"plus_side": None, "minus_side": None}, {"plus_side": b3_r, "minus_side": None}, cues, **h_both
    )
    assert b4_no_c["hard_veto_applied"] is False and b4_with_c["hard_veto_applied"] is False
    assert b4_no_c["c_features_used"] is False and b4_with_c["c_features_used"] is True
