"""Unit tests for `vesuvius_lab.round10_foundation` covering Ada's Round-10 Sign-Off & Rust Parity Gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vesuvius_lab.round10_foundation import (
    RATTLE_DEPENDENCY_POLICY,
    ROUND10_SCHEMA_VERSION,
    RUST_PRIORITY_CANDIDATES,
    STAGE_A_V2_NU_OFFSETS,
    assess_slice_input_validity,
    compute_positive_weight_trilinear_overlap,
    compute_triangulated_sheet_area_and_arc,
    make_synthetic_round10_v1_bundle,
    profile_round10_operator,
    register_ct_all_integer_lags_with_reverse_map,
    render_stage_a_v2_panel,
    select_verified_control_windows,
    validate_round10_v1_bundle,
    verify_rust_vs_python_parity,
)


def test_round10_v1_bundle_validation_and_zero_fill_guard() -> None:
    bundle = make_synthetic_round10_v1_bundle(seed=42)
    assert bundle.schema_version == ROUND10_SCHEMA_VERSION
    assert validate_round10_v1_bundle(bundle) == []
    # Confirm B/D compatibility with optional C morphology_features=None
    assert bundle.components[0].morphology_features is None

    # Inject a forbidden zero-fill on unsupported pixels -> validator must catch it!
    bad = make_synthetic_round10_v1_bundle(seed=42)
    bad.point_grids[0].ct_stack[~bad.point_grids[0].valid_interp_mask] = 0.0
    errs = validate_round10_v1_bundle(bad)
    assert any("unsupported pixels" in e for e in errs)

    # Null neighbor without reason -> validator must catch it!
    bad2 = make_synthetic_round10_v1_bundle(seed=42)
    bad2.components[0].neighbor_unknown_reasons["outer"] = ""
    errs2 = validate_round10_v1_bundle(bad2)
    assert any("missing non-empty reason" in e for e in errs2)


def test_control_selector_all_ineligible_w058_regression_returns_no_eligible() -> None:
    """Reproduces the exact w058 bug (`L 2292`): every valid window contains ink -> MUST return NO_ELIGIBLE_CONTROL."""
    ev = np.ones((200, 200), dtype=bool)
    ink = np.zeros((200, 200), dtype=bool)
    ink[::20, ::20] = True  # sparse ink guaranteeing every 64x64 window has >= 9 ink pixels!
    res = select_verified_control_windows(ev, ink, role="negative", side_px=64, central_side_px=32, min_eval_frac=0.95)
    assert res.status == "NO_ELIGIBLE_CONTROL"
    assert res.selected is None
    assert res.n_eligible == 0


def test_control_selector_unknown_never_negative_edges_ties_embargo_and_valid() -> None:
    # 1a) Unknown pixels overlapping EVERY window's central 16x16 box MUST return NO_ELIGIBLE_CONTROL
    ev_all_hit = np.ones((100, 100), dtype=bool)
    ev_all_hit[20:80, 20:80] = False  # 20 px border < (8 + 16 = 24 px) needed for central box
    ink = np.zeros((100, 100), dtype=bool)
    res_blocked = select_verified_control_windows(
        ev_all_hit, ink, role="negative", side_px=32, central_side_px=16, min_eval_frac=0.50
    )
    assert res_blocked.status == "NO_ELIGIBLE_CONTROL" and res_blocked.selected is None

    # 1b) With a 32 px evaluated border, selector MUST stay away from unknown central pixels (100% central eval verified!)
    ev = np.ones((100, 100), dtype=bool)
    ev[32:80, 32:80] = False
    res_unk = select_verified_control_windows(ev, ink, role="negative", side_px=32, central_side_px=16, min_eval_frac=0.50)
    assert res_unk.status == "OK" and res_unk.selected is not None
    assert res_unk.selected.central_eval_count == 16 * 16
    assert res_unk.selected.ink_count == 0

    # 2) Valid disjoint positive & zero-ink negative with >= 256 px embargo + deterministic tie-breaking + edge crop
    ev2 = np.ones((400, 700), dtype=bool)
    ink2 = np.zeros((400, 700), dtype=bool)
    ink2[20:90, 20:90] = True  # positive cluster near top-left edge

    pos = select_verified_control_windows(
        ev2, ink2, role="positive", side_px=64, central_side_px=32, min_eval_frac=0.95, min_central_ink_frac=0.50
    )
    assert pos.status == "OK" and pos.selected is not None
    assert pos.selected.ink_count > 0
    assert len(pos.selected.verification_sha256) == 64

    pos_box = (pos.selected.r0, pos.selected.c0, pos.selected.r0 + 64, pos.selected.c0 + 64)
    # Tight embargo = 600 px on 700-wide grid leaves 0 eligible negative windows (overlap/embargo enforcement!)
    neg_blocked = select_verified_control_windows(
        ev2, ink2, role="negative", side_px=64, central_side_px=32, excluded_boxes_r0c0r1c1=[pos_box], embargo_px=600, largest_patch_xy=600
    )
    assert neg_blocked.status == "NO_ELIGIBLE_CONTROL"

    # Standard 256 px embargo yields exact zero-ink disjoint negative with deterministic smallest (r0, c0) tie-break
    neg_ok = select_verified_control_windows(
        ev2, ink2, role="negative", side_px=64, central_side_px=32, excluded_boxes_r0c0r1c1=[pos_box], embargo_px=256, largest_patch_xy=256
    )
    assert neg_ok.status == "OK" and neg_ok.selected is not None
    assert neg_ok.selected.ink_count == 0
    assert neg_ok.selected.central_ink_count == 0
    gap_r = max(neg_ok.selected.r0 - pos_box[2], pos_box[0] - (neg_ok.selected.r0 + 64))
    gap_c = max(neg_ok.selected.c0 - pos_box[3], pos_box[1] - (neg_ok.selected.c0 + 64))
    assert max(gap_r, gap_c) >= 256


def test_triangulated_sheet_area_pitch_invariance_on_tilted_plane() -> None:
    """Ada §2 L43 unit-plane test at two distinct grid pitches (1.0 vx vs 2.5 vx) with 3D tilt."""
    voxel_um = 10.0  # 0.01 mm/vx
    # Tilted rectangle of physical width 100 vx along s (tilted 30 deg in y) and height 80 vx along z (tilted 20 deg in y)
    # Plane: p(u, v) = [u * cos(20), u * sin(20) + v * sin(30), v * cos(30)], u in [0, 80], v in [0, 100]
    t1 = np.array([np.cos(np.radians(20.0)), np.sin(np.radians(20.0)), 0.0])
    t2 = np.array([0.0, np.sin(np.radians(30.0)), np.cos(np.radians(30.0))])
    expected_area_mm2 = float(np.linalg.norm(np.cross(80.0 * t1, 100.0 * t2))) * (voxel_um / 1000.0) ** 2
    expected_arc_mm = 100.0 * (voxel_um / 1000.0)

    areas = []
    arcs = []
    for nu, nv in ((81, 101), (33, 41)):  # step 1.0 vx vs step 2.5 vx
        uu = np.linspace(0.0, 80.0, nu)
        vv = np.linspace(0.0, 100.0, nv)
        ug, vg = np.meshgrid(uu, vv, indexing="ij")
        pts = ug[..., None] * t1[None, None, :] + vg[..., None] * t2[None, None, :]
        out = compute_triangulated_sheet_area_and_arc(pts, voxel_um=voxel_um)
        assert out["n_z_intervals"] == nu - 1
        assert out["n_s_intervals"] == nv - 1
        areas.append(out["triangulated_track_area_mm2"])
        arcs.append(out["median_arc_length_mm"])

    for a, arc in zip(areas, arcs):
        assert abs(a - expected_area_mm2) < 1e-4
        assert abs(arc - expected_arc_mm) < 1e-4
    assert abs(areas[0] - areas[1]) < 1e-5


def test_conservative_empty_slice_and_weak_probe_guard() -> None:
    empty = np.zeros((64, 64), dtype=np.uint8)
    r_empty = assess_slice_input_validity(empty, probe_micro_scores=[0.0] * 8)
    assert r_empty["status"] == "EMPTY_ZERO_INPUT"
    assert r_empty["valid_for_planning"] is False
    assert r_empty["intactness_score"] is None
    assert r_empty["authorize_active_skip"] is False

    # Valid tissue with weak probe stays a shadow warning (never active skip!)
    valid = np.full((64, 64), 85, dtype=np.uint8)
    r_weak = assess_slice_input_validity(valid, probe_micro_scores=[0.005, 0.004])
    assert r_weak["status"] == "WEAK_PROBE_SHADOW_WARNING"
    assert r_weak["valid_for_planning"] is True
    assert r_weak["authorize_active_skip"] is False


def test_ct_registration_identity_even_shift_periodic_noise_missing_and_positive_overlap() -> None:
    rng = np.random.default_rng(42)
    h, w = 64, 64
    base = rng.normal(100.0, 20.0, size=(h, w)).astype(np.float32)
    msk = np.ones((h, w), dtype=bool)

    # 1) Identity -> lag (0, 0) must be included and win!
    r_id = register_ct_all_integer_lags_with_reverse_map(
        base, msk, base, msk, ct_b_native=base, mask_b_native=msk, ct_a_on_b=base, mask_a_on_b=msk, max_lag_px=6
    )
    assert r_id["identifiable"] is True
    assert r_id["lag_ab_px"] == [0, 0]
    assert r_id["cycle_err_px"] == 0.0

    # 2) Known EVEN shift (+4, -2) -> must recover exact (+4, -2) and (-4, +2)!
    shifted_b = np.roll(np.roll(base, 4, axis=0), -2, axis=1)
    # Build true reverse projection (a shifted into b's frame)
    a_on_b = np.roll(np.roll(base, 4, axis=0), -2, axis=1)
    b_on_a = np.roll(np.roll(shifted_b, -4, axis=0), 2, axis=1)
    # Wait: base(y, x) matches shifted_b(y+4, x-2) => shift a->b is (+4, -2), shift b->a is (-4, +2)
    r_ev = register_ct_all_integer_lags_with_reverse_map(
        base, msk, shifted_b, msk, ct_b_native=shifted_b, mask_b_native=msk, ct_a_on_b=base, mask_a_on_b=msk, max_lag_px=6
    )
    assert r_ev["identifiable"] is True
    assert r_ev["lag_ab_px"] == [4, -2]
    assert r_ev["lag_ba_px"] == [-4, 2]
    assert r_ev["cycle_err_px"] == 0.0
    _ = (a_on_b, b_on_a)

    # 3) Periodic fibers (period 4 px) -> ambiguous competing peak must abstain!
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    fibers = np.sin(2.0 * np.pi * xx / 4.0).astype(np.float32)
    r_per = register_ct_all_integer_lags_with_reverse_map(
        fibers, msk, fibers, msk, ct_b_native=fibers, mask_b_native=msk, ct_a_on_b=fibers, mask_a_on_b=msk, max_lag_px=6
    )
    assert r_per["identifiable"] is False
    assert "PERIODIC_OR_AMBIGUOUS_CT_PEAK" in str(r_per["abstention_reason"])

    # 4) Unrelated noise -> weak correlation must abstain!
    noise_b = rng.normal(100.0, 20.0, size=(h, w)).astype(np.float32)
    r_noise = register_ct_all_integer_lags_with_reverse_map(
        base, msk, noise_b, msk, ct_b_native=noise_b, mask_b_native=msk, ct_a_on_b=base, mask_a_on_b=msk, max_lag_px=6
    )
    assert r_noise["identifiable"] is False

    # 5) Missing neighbor -> UNRESOLVED_MISSING_SIDE
    r_miss = register_ct_all_integer_lags_with_reverse_map(base, msk, None, None)
    assert r_miss["status"] == "UNRESOLVED_MISSING_SIDE"
    assert r_miss["identifiable"] is False

    # 6) Shared-source positive-weight trilinear overlap vs 8-corner stencil on exact integer points
    zz, ss = np.meshgrid(np.arange(10, dtype=np.float32), np.arange(10, dtype=np.float32), indexing="ij")
    pts_a = np.stack([zz, np.full_like(zz, 20.0), ss], axis=-1)
    pts_b = np.stack([zz, np.full_like(zz, 22.0), ss], axis=-1)  # exact integer coords -> only 1 of 8 corners has w > 0!
    nrm = np.zeros_like(pts_a)
    nrm[..., 1] = 1.0
    dm = np.zeros((10, 10), dtype=np.float32)
    ov = compute_positive_weight_trilinear_overlap(pts_a, nrm, dm, pts_b, nrm, dm, nu_offsets=(-1.0, 0.0, 1.0), voxel_um=10.0)
    assert ov["status"] == "OK"
    assert ov["euclidean_sep_um_p50"] == 20.0
    assert ov["signed_normal_sep_um_p50"] == 20.0
    assert ov["n_positive_voxels_a"] < ov["n_potential_8corner_voxels_a"]  # zero-weight corners excluded!
    assert ov["positive_weight_dir_a_frac"] > 0.0


def test_rust_parity_gate_and_zero_cu_profiler() -> None:
    assert RATTLE_DEPENDENCY_POLICY == "MONITOR_ONLY_NO_DEPENDENCY"
    assert RUST_PRIORITY_CANDIDATES[0]["operator"] == "T10-B_trilinear_source_voxel_sharing"
    assert RUST_PRIORITY_CANDIDATES[0]["priority"] == "Highest"

    zz, ss = np.meshgrid(np.arange(12, dtype=np.float32), np.arange(12, dtype=np.float32), indexing="ij")
    pts_a = np.stack([zz, np.full_like(zz, 10.0), ss], axis=-1)
    pts_b = np.stack([zz, np.full_like(zz, 12.5), ss], axis=-1)
    nrm = np.zeros_like(pts_a)
    nrm[..., 1] = 1.0
    dm = np.zeros((12, 12), dtype=np.float32)

    py_res, prof = profile_round10_operator(
        "T10-B_trilinear_source_voxel_sharing",
        compute_positive_weight_trilinear_overlap,
        pts_a, nrm, dm, pts_b, nrm, dm,
        backend="python",
        n_items=144,
    )
    assert prof.backend == "python" and prof.wall_ms > 0.0 and prof.items_per_sec > 0.0

    # Identical Rust output within float tolerance -> PASS
    rs_ok = dict(py_res)
    rs_ok["euclidean_sep_um_p50"] = float(py_res["euclidean_sep_um_p50"]) + 1e-7
    chk = verify_rust_vs_python_parity(py_res, rs_ok)
    assert chk["passed"] is True

    # Divergent scientific abstention / status -> MUST FAIL CLOSED!
    rs_bad = dict(py_res)
    rs_bad["status"] = "INSUFFICIENT_JOINT_SUPPORT"
    with pytest.raises(AssertionError):
        verify_rust_vs_python_parity(py_res, rs_bad)


def test_stage_a_v2_renderer_hides_scan_pitch_clues(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    sq = rng.uniform(40.0, 160.0, size=(64, 64)).astype(np.float32)
    sq[:8, :8] = np.nan  # explicit invalid pixels
    sec = rng.uniform(40.0, 160.0, size=(65, 64)).astype(np.float32)
    tan_stack = {nu: sq.copy() for nu in STAGE_A_V2_NU_OFFSETS}
    out_png = tmp_path / "SITE_V2_TEST.png"
    meta = render_stage_a_v2_panel(
        site_id="SITE_V2_01",
        voxel_um=8.64,
        ct_lo=40.0,
        ct_hi=155.0,
        ortho_yx=sq,
        ortho_zx=sq,
        ortho_zy=sq,
        sec_s_nu=sec,
        sec_z_nu=sec,
        tan_stack=tan_stack,
        out_png=out_png,
    )
    assert out_png.is_file() and out_png.stat().st_size > 10_000
    # Strictly zero um/vx scan-pitch leaks in rendered panel titles!
    for t in meta["rendered_titles"]:
        assert "um)" not in t and "8.64" not in t and "9.36" not in t and "Orig CHAMP" not in t
