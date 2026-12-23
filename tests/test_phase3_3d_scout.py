"""Deterministic offline unit tests for Phase-3 3D Ink Prize scouting, anti-bleed, and provenance audit."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage as ndi
import torch

from vesuvius_lab.phase2_operators import SteerableSO2Stem3D
from vesuvius_lab.phase3_3d_scout import (
    SparseRibbonVolume,
    estimate_slice_umbilicus_and_candidates,
    fuse_calibrated_readers_2d,
    plan_compliant_3d_crop_grid,
    plan_compliant_curved_ribbon_grid,
    splat_multisheet_voronoi_3d,
    stitch_3d_crops_hann,
)
from vesuvius_lab.prize_3d_compliance import audit_checkpoint_and_manifest_provenance

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_audit_module():
    script_path = REPO_ROOT / "scripts" / "audit_phase3_training_catalog.py"
    spec = importlib.util.spec_from_file_location("audit_phase3_training_catalog", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_splat_multisheet_voronoi_identity_and_pressed_seam_suppression() -> None:
    """Verify exact single-sheet peak retention and >75x pressed-seam neighbor bleed suppression."""
    side = 48
    yy, xx = np.mgrid[12:36, 12:36].astype(np.float32)
    h, w = yy.shape
    mask = np.ones((h, w), dtype=bool)
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    nrm[..., 0] = 1.0  # normal along +z

    # Single isolated sheet at z = 20 with uniform ink probability 0.88 across d in [-2..+2].
    pts0 = np.stack([np.full((h, w), 20.0, dtype=np.float32), yy, xx], axis=-1)
    offsets = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    slab0 = np.zeros((len(offsets), h, w), dtype=np.float32)
    slab0[1:6] = 0.88  # d in {-2, -1, 0, +1, +2}

    single_vol = splat_multisheet_voronoi_3d(
        [pts0],
        [nrm],
        [mask],
        [slab0],
        cube_side=side,
        depth_offsets=offsets,
        voronoi_gamma=1.25,
    )
    assert abs(float(single_vol[20, 24, 24]) - 0.88) < 1e-6

    # Pressed neighbor sheet only 3 voxels away (z = 23) carrying zero ink (p = 0.0).
    # Sheet 0 extrudes p = 0.90 across d in [-2, +3] so its d=+3 tail lands squarely on z = 23.
    slab0_pressed = np.zeros((len(offsets), h, w), dtype=np.float32)
    slab0_pressed[1:7] = 0.90  # d in {-2..+3}
    pts1 = np.stack([np.full((h, w), 23.0, dtype=np.float32), yy, xx], axis=-1)
    slab1_blank = np.zeros((len(offsets), h, w), dtype=np.float32)

    voronoi_vol = splat_multisheet_voronoi_3d(
        [pts0, pts1],
        [nrm, nrm],
        [mask, mask],
        [slab0_pressed, slab1_blank],
        cube_side=side,
        depth_offsets=offsets,
        voronoi_gamma=1.25,
    )
    # Naive unweighted average at z=23 (equal weight 1.0 for sheet 0 d=+3 and sheet 1 d=0) would be 0.45.
    unweighted_bleed = 0.45
    voronoi_bleed_on_neighbor = float(voronoi_vol[23, 24, 24])
    voronoi_core_on_ink_sheet = float(voronoi_vol[20, 24, 24])

    assert voronoi_bleed_on_neighbor < 0.01
    assert unweighted_bleed / max(voronoi_bleed_on_neighbor, 1e-9) > 75.0
    assert voronoi_core_on_ink_sheet > 0.89


def test_fuse_calibrated_readers_suppresses_blank_fp_and_keeps_strokes() -> None:
    """Verify monotonic blank-papyrus FP attenuation and 100% pass-through on confident strokes."""
    primary = np.array(
        [
            [0.80, 0.60],
            [0.90, 0.50],
        ],
        dtype=np.float32,
    )
    suppressor = np.array(
        [
            [0.01, 0.05],  # <= blank_floor (0.05) -> attenuated by (1 - alpha_suppress)
            [0.35, 0.175],  # >= full_pass_prob (0.30) -> 1.0x; midpoint -> 0.5 ramp
        ],
        dtype=np.float32,
    )
    fused = fuse_calibrated_readers_2d(
        primary,
        suppressor,
        alpha_suppress=0.40,
        blank_floor=0.05,
        full_pass_prob=0.30,
    )

    assert np.isclose(fused[0, 0], 0.80 * 0.60, atol=1e-6)
    assert np.isclose(fused[0, 1], 0.60 * 0.60, atol=1e-6)
    assert np.isclose(fused[1, 0], 0.90 * 1.00, atol=1e-6)
    assert np.isclose(fused[1, 1], 0.50 * 0.80, atol=1e-6)


def test_plan_compliant_3d_crop_grid_and_hann_stitching() -> None:
    """Verify reserved-Z & 2.5 mm compliance enforcement plus partition-of-unity Hann stitching."""
    # Reject ROI entering non-reserved training zone (PHerc1447 reserved_z_start == 16198).
    with pytest.raises(ValueError, match="non-reserved training zone"):
        plan_compliant_3d_crop_grid(
            "PHerc1447",
            ((16000, 16448), (2000, 2448), (2000, 2448)),
            crop_side=256,
            stride=192,
        )

    # Reject crop side exceeding 2.5 mm (288 * 9.362 um = 2696.256 um > 2500 um).
    with pytest.raises(ValueError, match="2.5 mm"):
        plan_compliant_3d_crop_grid(
            "PHerc0125",
            ((15000, 15512), (2000, 2512), (2000, 2512)),
            crop_side=288,
            stride=192,
        )

    grid_1447 = plan_compliant_3d_crop_grid(
        "PHerc1447",
        ((16200, 16648), (2000, 2448), (2000, 2448)),
        crop_side=256,
        stride=192,
    )
    assert grid_1447["n_crops"] == 8
    assert grid_1447["compliance"]["compliant"] is True
    assert grid_1447["crop_extent_um"] <= 2500.0
    assert all(z >= grid_1447["reserved_z_start"] for z, _, _ in grid_1447["crop_origins_zyx"])

    grid_0125 = plan_compliant_3d_crop_grid(
        "PHerc0125",
        ((14000, 14448), (2000, 2448), (2000, 2448)),
        crop_side=256,
        stride=192,
    )
    assert grid_0125["n_crops"] == 8
    assert grid_0125["compliance"]["compliant"] is True
    assert grid_0125["crop_extent_um"] <= 2500.0

    # Verify Hann^3 stitching reproduces a constant 0.73 volume across 8 overlapping cubes to < 1e-6.
    roi_origin = (100, 200, 300)
    roi_shape = (56, 56, 56)  # 2x2x2 overlapping 32^3 cubes at stride 24
    origins = [
        (100 + dz, 200 + dy, 300 + dx)
        for dz in (0, 24)
        for dy in (0, 24)
        for dx in (0, 24)
    ]
    cubes = [np.full((32, 32, 32), 0.73, dtype=np.float32) for _ in origins]
    stitched = stitch_3d_crops_hann(origins, cubes, roi_origin, roi_shape, edge_floor=0.05)
    assert stitched.shape == roi_shape
    assert float(np.max(np.abs(stitched - 0.73))) < 1e-6


def test_estimate_slice_umbilicus_and_candidates_avoids_outer_case() -> None:
    """Verify Hough umbilicus recovery and case-free interior winding candidate selection."""
    h, w = 256, 256
    true_y, true_x = 124.0, 132.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(yy - true_y, xx - true_x)

    # Concentric alternating papyrus (u8 ~ 145) & internal air valleys (u8 ~ 25) inside r in [10, 72],
    # plus a bright outer plastic scan-case ring (u8 = 245) at r in [76, 82].
    img = np.zeros((h, w), dtype=np.float32)
    interior = r <= 75.0
    img[interior] = 25.0
    papyrus_ring = (r >= 10.0) & (r <= 72.0)
    img[papyrus_ring] = 85.0 + 60.0 * np.sin(2.0 * np.pi * r[papyrus_ring] / 6.0)
    outer_case = (r >= 76.0) & (r <= 82.0)
    img[outer_case] = 245.0
    slice_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)

    res = estimate_slice_umbilicus_and_candidates(
        slice_u8,
        scale_factor=16,
        voxel_um_s0=9.362,
        crop_side_s0=256,
        top_k=4,
        case_border_margin_s0=320,
    )
    est_y, est_x = res["umbilicus_coarse_yx"]
    err = float(np.hypot(est_y - true_y, est_x - true_x))
    assert err <= 3.5, f"Umbilicus error {err:.2f} px exceeded 3.5 px ({est_y}, {est_x})"
    assert len(res["candidates"]) >= 1
    for cand in res["candidates"]:
        assert cand["sat_frac"] < 0.05
        # Candidate center must lie strictly inside the concentric papyrus zone (radius < 72).
        cy = cand["y0_coarse"] + 8.0
        cx = cand["x0_coarse"] + 8.0
        assert float(np.hypot(cy - true_y, cx - true_x)) < 68.0
        assert "laminar_coherence" in cand
        assert "radial_alignment" in cand
        assert "radius_frac" in cand


def test_laminar_winding_selector_prefers_smooth_wraps_over_crumpled_folds() -> None:
    """Verify laminar_mode=True prefers smooth concentric mid-radius wraps over higher-contrast crumpled folds."""
    h, w = 256, 256
    true_y, true_x = 128.0, 128.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy = yy - true_y
    dx = xx - true_x
    r = np.hypot(dy, dx)

    img = np.zeros((h, w), dtype=np.float32)
    interior = r <= 75.0
    img[interior] = 25.0

    # Right half (dx >= 0): smooth concentric mid-radius papyrus wraps (moderate amplitude 52).
    smooth_ring = (r >= 10.0) & (r <= 72.0) & (dx >= 0.0)
    img[smooth_ring] = 88.0 + 52.0 * np.sin(2.0 * np.pi * r[smooth_ring] / 6.5)

    # Left half (dx < 0): higher-contrast crumpled/folded intersecting pattern (amplitude 78, non-laminar!).
    crumpled_ring = (r >= 10.0) & (r <= 72.0) & (dx < 0.0)
    crumpled_pat = 0.5 * (
        np.sin(2.0 * np.pi * yy / 4.5 + 1.4 * np.cos(2.0 * np.pi * xx / 8.0))
        + np.cos(2.0 * np.pi * xx / 4.5 - 1.4 * np.sin(2.0 * np.pi * yy / 8.0))
    )
    img[crumpled_ring] = 88.0 + 78.0 * crumpled_pat[crumpled_ring]

    # Outer plastic case ring.
    img[(r >= 76.0) & (r <= 80.0)] = 245.0
    slice_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)

    res_lam = estimate_slice_umbilicus_and_candidates(
        slice_u8,
        scale_factor=16,
        voxel_um_s0=9.362,
        crop_side_s0=256,
        top_k=4,
        case_border_margin_s0=256,
        laminar_mode=True,
    )
    assert len(res_lam["candidates"]) >= 1
    top = res_lam["candidates"][0]
    top_cx = top["x0_coarse"] + 8.0
    assert top_cx > true_x, f"Expected laminar selector to pick smooth right half (cx>{true_x}), got cx={top_cx}"
    assert top["laminar_coherence"] > 0.70, f"Low laminar_coherence={top['laminar_coherence']}"
    assert top["radial_alignment"] > 0.85, f"Low radial_alignment={top['radial_alignment']}"
    assert 0.25 <= top["radius_frac"] <= 0.85, f"Out-of-mid-radius radius_frac={top['radius_frac']}"


def test_audit_phase3_training_catalog_and_base_atlas_block() -> None:
    """Verify offline ink_9um catalog deduplication, 0814 quarantine, and base atlas-mini-h block."""
    mod = _load_audit_module()
    report = mod.build_phase3_training_catalog(fetch_remote=False)

    summary = report["summary"]
    assert summary["total_catalog_segments"] == 29
    assert summary["deduped_primary_train_count"] == 23
    assert summary["paired_multi_energy_twin_count"] == 5
    assert summary["quarantined_heldout_count"] == 1
    assert summary["allowed_provenance_violations"] == 0
    assert summary["all_compliant"] is True

    quarantined_ids = [s["segment_id"] for s in report["quarantined_heldout_segments"]]
    assert quarantined_ids == ["pherc0814-46527"]

    # Confirm pherc0139-w028 (aligned21) is linked to native9/w044 on the exact same physical segment.
    twins = {t["segment_id"]: t["primary_native_twin"] for t in report["paired_multi_energy_train_twins"]}
    assert twins.get("pherc0139-w028") == "native9/w044"

    # Verify checkpoint provenance blocklist directly: allowed passes, base Qualzz20/atlas-mini-h fails.
    findings = audit_checkpoint_and_manifest_provenance(
        ["AlexSychovUN/atlas-mini-h-allowed", "Qualzz20/atlas-mini-h"],
        [],
    )
    by_label = {f.label: f for f in findings}
    assert by_label["AlexSychovUN/atlas-mini-h-allowed"].compliant is True
    assert by_label["AlexSychovUN/atlas-mini-h-allowed"].code == "CHECKPOINT_CLEAN"
    assert by_label["Qualzz20/atlas-mini-h"].compliant is False
    assert by_label["Qualzz20/atlas-mini-h"].code == "CONTAMINATED_CHECKPOINT"


def test_curved_ribbon_planner_compliance_and_compression() -> None:
    """Verify curved annular ribbon planner compliance, alt-volume Z floor, ordering, and compression."""
    # Reject crop side > 2.5 mm (288 * 9.362 um > 2500 um).
    with pytest.raises(ValueError, match="2.5 mm"):
        plan_compliant_curved_ribbon_grid(
            "PHerc0125",
            z_center_s0=15500,
            umbilicus_yx_s0=(4100.0, 4100.0),
            anchor_yx_s0=(4100.0, 6100.0),
            crop_side=288,
            stride=192,
        )

    # PHerc0125 has stricter alt-volume floor 13984 (> primary 13893): planner must enforce >= 13984.
    rib_0125 = plan_compliant_curved_ribbon_grid(
        "PHerc0125",
        z_center_s0=13950,
        umbilicus_yx_s0=(4200.0, 4200.0),
        anchor_yx_s0=(4200.0, 6400.0),
        arc_length_mm=38.0,
        radial_half_band_mm=1.8,
        n_z_steps=3,
        crop_side=256,
        stride=192,
    )
    assert rib_0125["compliance"]["compliant"] is True
    assert rib_0125["safe_reserved_z_start"] == 13984
    assert all(oz >= 13984 for oz, _, _ in rib_0125["crop_origins_zyx"])
    assert rib_0125["crop_extent_um"] <= 2500.0
    assert rib_0125["n_z_steps"] == 3
    assert rib_0125["n_crops"] == rib_0125["n_xy_cells"] * 3
    assert rib_0125["arc_length_mm_actual"] >= 35.0
    assert rib_0125["lattice_compression_ratio"] > 1.5

    # Verify First-Letters-proven PHerc0211 planning, integer stride alignment, and monotonic azimuth ordering.
    uy, ux = 3974.0, 3974.0
    ay, ax = 2200.0, 5600.0
    rib_0211 = plan_compliant_curved_ribbon_grid(
        "PHerc0211",
        z_center_s0=15800,
        umbilicus_yx_s0=(uy, ux),
        anchor_yx_s0=(ay, ax),
        arc_length_mm=38.0,
        radial_half_band_mm=1.8,
        n_z_steps=3,
        crop_side=256,
        stride=192,
    )
    assert rib_0211["compliance"]["compliant"] is True
    assert all(oz >= rib_0211["safe_reserved_z_start"] for oz, _, _ in rib_0211["crop_origins_zyx"])
    xy = rib_0211["xy_origins_yx"]
    assert len(xy) >= 12
    # All XY cells share exact stride=192 lattice phase.
    y_phases = {oy % 192 for oy, _ in xy}
    x_phases = {ox % 192 for _, ox in xy}
    assert len(y_phases) == 1 and len(x_phases) == 1
    # Monotonic signed azimuth ordering around theta_mid.
    theta_mid = float(rib_0211["theta_mid_rad"])
    dths = [
        ((np.arctan2((oy + 128.0) - uy, (ox + 128.0) - ux) - theta_mid + np.pi) % (2.0 * np.pi)) - np.pi
        for oy, ox in xy
    ]
    assert all(dths[i] <= dths[i + 1] + 1e-9 for i in range(len(dths) - 1))


def test_sparse_ribbon_volume_exact_hann_parity_and_cylindrical_unwrap() -> None:
    """Verify brick-sparse Hann^3 exact parity, trilinear sampling accuracy, and read-only cylindrical unwrap."""
    rng = np.random.default_rng(2026)
    roi_origin = (100, 200, 300)
    roi_shape = (56, 80, 80)  # 2 x 3 x 3 overlapping 32^3 crops at stride 24
    origins = [
        (100 + dz, 200 + dy, 300 + dx)
        for dz in (0, 24)
        for dy in (0, 24, 48)
        for dx in (0, 24, 48)
    ]
    # Build smooth + localized crop signals in [0, 1].
    cubes = [rng.uniform(0.05, 0.95, size=(32, 32, 32)).astype(np.float32) for _ in origins]

    dense = stitch_3d_crops_hann(origins, cubes, roi_origin, roi_shape, edge_floor=0.05)

    sparse = SparseRibbonVolume(brick_size=16, edge_floor=0.05, store_dtype=np.float32)
    for org, cube in zip(origins, cubes):
        sparse.add_crop(org, cube)
    sparse.finalize(free_accumulators=True)

    extracted = sparse.extract_subvolume(roi_origin, roi_shape)
    assert extracted.shape == dense.shape
    assert float(np.max(np.abs(extracted - dense))) < 1e-6

    # Verify trilinear point sampling matches scipy.ndimage.map_coordinates across brick boundaries.
    pts_local = np.stack(
        [
            rng.uniform(0.5, roi_shape[0] - 1.5, size=512),
            rng.uniform(0.5, roi_shape[1] - 1.5, size=512),
            rng.uniform(0.5, roi_shape[2] - 1.5, size=512),
        ],
        axis=-1,
    )
    pts_global = pts_local + np.array(roi_origin, dtype=np.float64)[None, :]
    ref_vals = ndi.map_coordinates(dense, pts_local.T, order=1, mode="constant", cval=0.0).astype(np.float32)
    got_vals = sparse.sample_points_trilinear(pts_global, fill_value=0.0)
    assert float(np.max(np.abs(got_vals - ref_vals))) < 1e-5

    # Verify read-only cylindrical unwrap recovers an ink stripe on cylindrical shell r = 42.0.
    umb_yx = (200.0, 200.0)
    r_shell = 42.0
    shell_vol = SparseRibbonVolume(brick_size=16, edge_floor=0.05, store_dtype=np.float32)
    # Place 2 overlapping 32x64x64 crops covering theta in [-0.35, +0.35], z in [10, 42].
    for cy_o in (168, 200):
        cz_o, cx_o = 10, 212
        zz, yy, xx = np.mgrid[cz_o : cz_o + 32, cy_o : cy_o + 40, cx_o : cx_o + 48].astype(np.float32)
        rr = np.hypot(yy - umb_yx[0], xx - umb_yx[1])
        # Horizontal ink band at z in [22, 28] sitting strictly on cylindrical shell |r - r_shell| <= 1.2.
        band = (np.abs(rr - r_shell) <= 1.2) & (zz >= 22.0) & (zz <= 28.0)
        cube = np.where(band, 0.88, 0.02).astype(np.float32)
        shell_vol.add_crop((cz_o, cy_o, cx_o), cube)
    shell_vol.finalize(free_accumulators=True)
    snap_before = shell_vol.extract_subvolume((10, 168, 212), (32, 72, 48)).copy()

    unwrap = shell_vol.unwrap_cylindrical_shell(
        umbilicus_yx=umb_yx,
        r_vx=r_shell,
        theta_range_rad=(-0.30, 0.30),
        z_range_vx=(14.0, 38.0),
        step_vx=1.0,
        band_half_width_vx=2,
    )
    img_max = unwrap["image_max"]
    z_coords = unwrap["z_coords_vx"]
    on_band = (z_coords >= 23.0) & (z_coords <= 27.0)
    off_band = (z_coords <= 18.0) | (z_coords >= 32.0)
    assert float(np.mean(img_max[on_band, :])) > 0.80
    assert float(np.mean(img_max[off_band, :])) < 0.05
    # Verify strictly read-only (0 bytes mutated).
    snap_after = shell_vol.extract_subvolume((10, 168, 212), (32, 72, 48))
    assert np.array_equal(snap_before, snap_after)


def test_steerable_so2_auto_micro_batch_scaling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SteerableSO2Stem3D auto-scales eval micro-batch by VRAM, honors overrides, and keeps fp32 parity."""
    stem = SteerableSO2Stem3D(in_channels=1, out_channels=8, kernel_xy=5, kernel_z=3, num_orientations=8)
    assert stem.fused_eval_micro_batch is None
    assert "fused_eval_micro_batch" not in stem.state_dict()
    assert stem._resolve_fused_micro_batch(torch.device("cpu"), 32) == 4

    class _FakeProps:
        def __init__(self, gib: float) -> None:
            self.total_memory = int(gib * (1024 ** 3))

    cuda_dev = torch.device("cuda", 0)
    for gib, expected in ((96.0, 16), (80.0, 16), (40.0, 8), (24.0, 4), (10.0, 4)):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d, g=gib: _FakeProps(g))
        assert stem._resolve_fused_micro_batch(cuda_dev, 32) == expected

    # Explicit integer override must win over VRAM auto-scaling (clamped cleanly to batch_b).
    stem.fused_eval_micro_batch = 6
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: _FakeProps(96.0))
    assert stem._resolve_fused_micro_batch(cuda_dev, 32) == 6
    assert stem._resolve_fused_micro_batch(cuda_dev, 3) == 3

    # Exact fp32 eval parity check with auto-resolved micro-batch.
    stem.fused_eval_micro_batch = None
    stem.eval()
    x = torch.randn(5, 1, 7, 16, 16, dtype=torch.float32)
    with torch.no_grad():
        stem.use_fused_eval = False
        y_ref = stem(x)
        stem.use_fused_eval = True
        y_fused = stem(x)
    assert float((y_fused - y_ref).abs().max().item()) < 2e-5

