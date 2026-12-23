"""Round 10.2 Regression Tests — Two-Direction B2, Pre-Split 0-Shared, Local Warp,
Partial-Copy Decoys, Vectorized B1 Common Bins, Full-Midplane Halo, and Symmetric D."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius_lab import turn10a_operators as op10a  # noqa: E402
from vesuvius_lab.round10_2_companion import (  # noqa: E402
    audit_d_per_band_and_pooled,
    build_physical_3d_sheet_halo,
    canonical_event_membership,
    compute_union_footprint_explicit_region,
    verify_d_shuffle_invariance,
    wire_bidirectional_symmetric_links,
)
from vesuvius_lab.round10_2_registration import (  # noqa: E402
    _common_bin_collision_ratio,
    _warp_exact_translation_rotation,
    compare_b1_mechanisms_common_bins,
    evaluate_presplit_zero_shared_footprint_transfer,
    evaluate_two_direction_b2_and_component_cycle,
    run_b2_synthetic_spatial_landmark_and_partial_copy_benchmark,
)
from vesuvius_lab.round10_integration import (  # noqa: E402
    compose_registered_neighbor_coords_uv,
    project_neighbor_to_target_physical_grid,
)


def _mk_textured_plane(tid: str, idx: int, shape: tuple[int, int], pos: np.ndarray, ct2: np.ndarray, *, valid2d: np.ndarray | None = None, pitch_um: float = 8.64, d_slices: int = 1) -> op10a.TrackSurface:
    h, w = shape
    nrm = np.zeros((h, w, 3), dtype=np.float64)
    nrm[..., 1] = 1.0
    val = np.ones(shape, dtype=bool) if valid2d is None else valid2d.copy()
    m3 = np.broadcast_to(val[:, :, None], (h, w, d_slices)).copy()
    ct3 = np.broadcast_to(ct2[:, :, None].astype(np.float32), (h, w, d_slices)).copy()
    pr3 = np.full((h, w, d_slices), 0.5, dtype=np.float32)
    depths = np.array([0.0]) if d_slices == 1 else np.arange(-8.0, 9.0)
    return op10a.TrackSurface(
        track_id=tid, track_order_index=idx, pitch_um=pitch_um,
        pos_zyx=np.where(val[..., None], pos, np.nan),
        mid_correction_vx=np.zeros(shape, dtype=np.float64),
        unit_normal_zyx=nrm, normal_valid_mask=val,
        ct_stack=ct3, pred_stack=pr3, depth_offsets_vx=depths,
        mask_acquired=m3, mask_valid_sheet=m3, mask_valid_interp=m3, mask_tissue=m3,
    )


def test_two_direction_b2_abstains_when_native_reverse_fails() -> None:
    rng = np.random.default_rng(7)
    h, w = 128, 128
    base = 120.0 + ndi.gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=1.4) * 35.0
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    pos_a = np.stack([20.0 + uu, 24.0 + np.zeros_like(uu), 20.0 + vv], axis=-1)
    pos_b = np.stack([20.0 + uu, 28.0 + np.zeros_like(uu), 20.0 + vv], axis=-1)
    # Force native B to have mostly blank flat CT except where projected A overlaps? Better: make B have pure periodic sine outside A's valid crop!
    sa = _mk_textured_plane("a", 0, (h, w), pos_a, base)
    sb = _mk_textured_plane("b", 1, (h, w), pos_b, base)
    proj_ab = project_neighbor_to_target_physical_grid(sa, sb)
    # Corrupt ONLY proj_ba's CT into periodic stripes so forward passes while native reverse fails!
    proj_ba = project_neighbor_to_target_physical_grid(sb, sa)
    proj_ba["ct_b_on_a"] = 120.0 + 30.0 * np.sin(2.0 * math.pi * uu / 10.0)
    cm = np.zeros((h, w), dtype=bool)
    cm[48:80, 48:80] = True

    res = evaluate_two_direction_b2_and_component_cycle(sa, sb, proj_ab, proj_ba, cm)
    arm = res["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]
    assert arm["forward_identifiable"] is True
    assert arm["reverse_identifiable"] is False
    assert arm["two_direction_identifiable"] is False
    assert arm["discordant_forward_pass_reverse_fail"] is True
    assert arm["two_direction_applied_shift_ab_uv_px"] is None
    assert arm["applied_two_direction_roundtrip_component"] is None


def test_presplit_zero_shared_footprint_verifier() -> None:
    rng = np.random.default_rng(13)
    h, w = 140, 140
    base = 120.0 + ndi.gaussian_filter(rng.normal(0.0, 1.0, (h, w)), sigma=1.6) * 40.0
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    pos_a = np.stack([16.0 + uu, 24.0 + np.zeros_like(uu), 16.0 + vv], axis=-1)
    pos_b = np.stack([16.0 + uu, 28.0 + np.zeros_like(uu), 16.0 + vv], axis=-1)
    sa = _mk_textured_plane("a", 0, (h, w), pos_a, base)
    sb = _mk_textured_plane("b", 1, (h, w), pos_b, base)
    pab = project_neighbor_to_target_physical_grid(sa, sb)
    pba = project_neighbor_to_target_physical_grid(sb, sa)
    cm = np.zeros((h, w), dtype=bool)
    cm[50:90, 50:90] = True
    ps = evaluate_presplit_zero_shared_footprint_transfer(sa, sb, pab, pba, cm, use_dog=True, vol_shape_local=(200, 64, 200))
    assert ps["status"] == "evaluated_presplit_zero_shared"
    assert ps["shared_source_voxel_count_a"] == 0
    assert ps["shared_source_voxel_count_b"] == 0
    assert ps["realized_min_3d_separation_a_um"] > 100.0
    assert ps["realized_min_3d_separation_b_um"] > 100.0
    assert ps["reserved_zncc"] is not None and ps["reserved_zncc"] > 0.7


def test_rotated_landmark_accuracy_and_partial_copy_decoy_guard() -> None:
    # Verify exact analytical warp sign matches image lookup
    yy, xx = np.meshgrid(np.arange(64, dtype=np.float64), np.arange(64, dtype=np.float64), indexing="ij")
    img = np.exp(-((yy - 30.0) ** 2 + (xx - 28.0) ** 2) / 18.0)
    ib, gt_fn = _warp_exact_translation_rotation(img, 3.2, -2.5, 2.5)
    gdu, gdv = gt_fn(np.array([30.0]), np.array([28.0]))
    pk_u, pk_v = np.unravel_index(int(np.argmax(ib)), ib.shape)
    assert math.hypot((30.0 + gdu[0]) - pk_u, (28.0 + gdv[0]) - pk_v) < 0.75

    up = run_b2_synthetic_spatial_landmark_and_partial_copy_benchmark(pitch_um=8.640, seed=42)
    assert up["family3_exact_rotated_landmarks"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["accepted"] == 12
    assert up["family3_exact_rotated_landmarks"]["MaskNorm_DoG+Distinct_Outside_Lobe"]["target_wrong"] == 0
    pc_dog = up["family9_partial_copy_decoy_control"]["arms"]["MaskNorm_DoG+Distinct_Outside_Lobe"]
    assert pc_dog["flagged_by_consistency_guard"] == 12


def test_b1_common_bins_no_bankers_rounding_and_signed_reversal() -> None:
    # 0.5-step shift must have 0.0 collision under floor-anchored physical bins!
    uu, vv = np.meshgrid(np.arange(12, dtype=np.float64), np.arange(12, dtype=np.float64), indexing="ij")
    assert _common_bin_collision_ratio(uu + 0.5, vv + 0.5, np.ones((12, 12), dtype=bool)) == 0.0

    # Fold-over reversal produces orientation_reversals > 0
    uu2, vv2 = np.meshgrid(np.arange(20, dtype=np.float64), np.arange(20, dtype=np.float64), indexing="ij")
    pos_a = np.stack([20.0 + uu2, 24.0 + np.zeros_like(uu2), 20.0 + vv2], axis=-1)
    # Mirror u on B while keeping unit_normal +Y -> Jacobian flips sign!
    pos_b = np.stack([39.0 - uu2, 28.0 + np.zeros_like(uu2), 20.0 + vv2], axis=-1)
    ct = np.full((20, 20), 100.0)
    sa = _mk_textured_plane("a", 0, (20, 20), pos_a, ct)
    sb = _mk_textured_plane("b", 1, (20, 20), pos_b, ct)
    pab = project_neighbor_to_target_physical_grid(sa, sb)
    pba = project_neighbor_to_target_physical_grid(sb, sa)
    cm = np.zeros((20, 20), dtype=bool)
    cm[4:16, 4:16] = True
    cmp = compare_b1_mechanisms_common_bins(sa, sb, pab, pba, cm)
    assert cmp["local_metric"]["signed_distortion"]["orientation_reversals"] > 0


def test_full_midplane_halo_coverage_and_symmetric_d_shuffle_invariance() -> None:
    # Full midplane preserves shifted support where 1-px dilation clips corners
    uu, vv = np.meshgrid(np.arange(32, dtype=np.float64), np.arange(32, dtype=np.float64), indexing="ij")
    pos_a = np.stack([20.0 + uu, 24.0 + np.zeros_like(uu), 20.0 + vv], axis=-1)
    pos_b = np.stack([20.0 + uu, 28.0 + np.zeros_like(uu), 20.0 + vv], axis=-1)
    ct = np.full((32, 32), 100.0)
    cm = np.zeros((32, 32), dtype=bool)
    cm[12:20, 12:20] = True
    sa_full = _mk_textured_plane("a", 0, (32, 32), pos_a, ct, d_slices=17)
    sa_d1 = _mk_textured_plane("a", 0, (32, 32), pos_a, ct, valid2d=ndi.binary_dilation(cm, iterations=1), d_slices=17)
    sb = _mk_textured_plane("b", 1, (32, 32), pos_b, ct, d_slices=17)
    pf = project_neighbor_to_target_physical_grid(sa_full, sb)
    pd = project_neighbor_to_target_physical_grid(sa_d1, sb)
    _, _, ok_f = compose_registered_neighbor_coords_uv(pf["ub0_map"], pf["vb0_map"], pf["proj_valid_mask"], (1.5, 1.5), sb.shape_uv)
    _, _, ok_d = compose_registered_neighbor_coords_uv(pd["ub0_map"], pd["vb0_map"], pd["proj_valid_mask"], (1.5, 1.5), sb.shape_uv)
    assert int(np.sum(ok_f & cm)) == int(np.sum(cm))
    assert int(np.sum(ok_d & cm)) < int(np.sum(cm))

    h35 = build_physical_3d_sheet_halo(sa_full, cm, radius_um=35.0)
    u35 = compute_union_footprint_explicit_region(sa_full, sb, cm, h35, (64, 64, 64), label="p35")
    assert u35["requested_exterior_px"] == u35["supported_exterior_px"] > 0

    # Symmetric D links + 10-perm shuffle invariance + order-invariant set-of-sets equality
    c1 = op10a.CandidateComponent("c1", "b1", "B04", "t1", 8.64, (10, 10, 10), 0.1, 0.9, 0.8, "ambiguous_contact", {"plus_side": "t2", "minus_side": None})
    c2 = op10a.CandidateComponent("c2", "b1", "B04", "t2", 8.64, (12, 10, 10), 0.1, 0.85, None, "ambiguous_contact", {"plus_side": None, "minus_side": None})
    # Only c1 has pointer to c2 (asymmetric n_ids!) -> symmetric wiring MUST still detect c1<->c2!
    lut = {
        "c1": {"voxel_um": 8.64, "n_ids": {"plus_side": "t2", "minus_side": None}, "b3_by_side": {"plus_side": {"max_contributor_overlap": {"symmetric": 0.4}, "abstain_no_exclusive_evidence": False}}},
        "c2": {"voxel_um": 8.64, "n_ids": {"plus_side": None, "minus_side": None}, "b3_by_side": {"plus_side": None, "minus_side": None}},
    }
    wire_bidirectional_symmetric_links([c1, c2], lut)
    assert c1.pairwise_links["c2"]["mc_overlap_sym"] == 0.4
    assert c2.pairwise_links["c1"]["mc_overlap_sym"] == 0.4
    assert verify_d_shuffle_invariance([c1, c2], n_perms=10, base_seed=42)["invariant"] is True
    assert canonical_event_membership([{"member_ids": ["c2", "c1"]}]) == canonical_event_membership([{"member_ids": ["c1", "c2"]}])
    da = audit_d_per_band_and_pooled([c1, c2], [c1, c2], budgets=(240.0,))
    assert "B04" in da["per_band_primary"]
