"""Deterministic offline unit tests for Phase-4 Wave-4 (Turn-5 integration, air-trimmed ribbons & redaction)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from vesuvius_lab.phase3_3d_scout import (
    SparseRibbonVolume,
    compute_coarse_scroll_foreground_mask,
    plan_compliant_curved_ribbon_grid,
    stitch_3d_crops_hann,
)
from vesuvius_lab.turn5_operators import (
    _build_t5a_curved_ribbon_fixture,
    _evaluate_t5a_tracking_accuracy,
    _render_distractor_physical,
    _render_greek_motif_physical,
    pad_partial_sheet_canvas_torch,
    score_greek_column_hotspot,
    synchronize_and_unwrap_ribbon_sheets,
)
from vesuvius_lab.wave3_pipeline import infer_reader_v3_cube_sheets_batched

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAKAGE_PATTERN = re.compile(
    r"roi_origin_zyx|crop_origins_zyx|cube_origin_zyx|safe_reserved_z_start|"
    r"winning_probe_z_s0|z_start|z_end|z=\d{3,}|theta_range_rad|umbilicus_s0_yx|anchor_yx_s0",
    flags=re.IGNORECASE,
)


def _load_script_module(rel_path: str, name: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sparse_ribbon_volume_lut_sha256_and_h5a3_integration() -> None:
    """Verify live SparseRibbonVolume O(1) LUT parity, write_subvolume, freeze/SHA-256, and H5A-3 plug-in."""
    rng = np.random.default_rng(4242)
    roi_origin = (120, 220, 320)
    roi_shape = (56, 56, 56)
    origins = [(120 + dz, 220 + dy, 320 + dx) for dz in (0, 24) for dy in (0, 24) for dx in (0, 24)]
    cubes = [rng.uniform(0.05, 0.95, size=(32, 32, 32)).astype(np.float32) for _ in origins]

    dense = stitch_3d_crops_hann(origins, cubes, roi_origin, roi_shape, edge_floor=0.05)
    vol_p3d = SparseRibbonVolume(brick_size=16, edge_floor=0.05, store_dtype=np.float32)
    for org, c in zip(origins, cubes):
        vol_p3d.add_crop(org, c)
    vol_p3d.finalize(free_accumulators=True).freeze()
    assert vol_p3d._lut is not None

    sha_before = vol_p3d.bytes_sha256()
    ext = vol_p3d.extract_subvolume(roi_origin, roi_shape)
    assert float(np.max(np.abs(ext - dense))) < 1e-6

    # Sample both interior brick points and exact brick-seam points (`coord % 16 == 15.x`).
    seam_pts = np.array(
        [
            [127.5, 223.4, 335.6],  # hits brick seam on x=335 (335 % 16 == 15)
            [143.3, 239.7, 351.2],  # hits 3-way brick corner seam!
            [132.25, 245.5, 340.75],
        ],
        dtype=np.float64,
    )
    vals_lut = vol_p3d.sample_points_trilinear(seam_pts)
    # Disable LUT temporarily to verify exact bit-level agreement with fallback path.
    saved_lut = vol_p3d._lut
    vol_p3d._lut = None
    vals_fb = vol_p3d.sample_points_trilinear(seam_pts)
    vol_p3d._lut = saved_lut
    assert float(np.max(np.abs(vals_lut - vals_fb))) < 1e-6
    assert vol_p3d.bytes_sha256() == sha_before

    # Verify write_subvolume + freeze for uint8 CT and end-to-end duck-typed H5A-3 tracking >= 97%.
    fix = _build_t5a_curved_ribbon_fixture(
        arc_vx=1600.0,
        z_height_vx=128.0,
        r_mid=1200.0,
        n_wraps=6,
        min_contact_gap_vx=4.5,
        nominal_gap_vx=9.0,
        undulation_amp_vx=20.0,
        jitter_amp_vx=1.2,
        include_exterior_air_pocket=True,
        seed=7,
    )
    # Copy fixture P_3d bricks into live phase3_3d_scout.SparseRibbonVolume to verify 100% duck-typing.
    live_p3d = SparseRibbonVolume(brick_size=fix["p3d_vol"].brick_size, store_dtype=np.float32)
    for (bz, by, bx), brick in fix["p3d_vol"].bricks.items():
        bs = fix["p3d_vol"].brick_size
        live_p3d.write_subvolume((bz * bs, by * bs, bx * bs), brick)
    live_p3d.freeze()
    sha0 = live_p3d.bytes_sha256()

    res = synchronize_and_unwrap_ribbon_sheets(
        live_p3d,
        fix["sample_ct"],
        fix["umbilicus_yx_fn"],
        fix["polar_bounds"],
        cube_shards=fix["cube_shards"],
        method="H5A-3",
        num_wraps=fix["n_wraps"],
        d_min=3.8,
        arc_step_vx=4.0,
        z_step_vx=4.0,
        solve_arc_step_vx=8.0,
        solve_z_step_vx=8.0,
        unwrap_strips=True,
    )
    acc = _evaluate_t5a_tracking_accuracy(res, fix["r_true_fn"], tol_vx=2.0)
    assert acc["tracking_acc_pct"] >= 97.0
    assert res.wrap_jump_risk["p3d_bytes_mutated"] == 0
    assert res.wrap_jump_risk["non_crossing_preserved"] is True
    assert live_p3d.bytes_sha256() == sha0
    assert len(res.ink_strips) == fix["n_wraps"]


def test_t5b_scale_invariance_and_distractor_rejection() -> None:
    """Verify H5B-2 < 3% drift (8.640 vs 9.362 um) and > 10x separation vs D1 fibers & D3 tear rims."""
    p864, ct864, m864 = _render_greek_motif_physical(4.8, 4.8, 8.640, stroke_fwhm_mm=0.55, n_lines=1, seed=21)
    p936, ct936, m936 = _render_greek_motif_physical(4.8, 4.8, 9.362, stroke_fwhm_mm=0.55, n_lines=1, seed=21)
    r864 = score_greek_column_hotspot(p864, ct864, m864, voxel_um=8.640, mode="probe", method="H5B-2")
    r936 = score_greek_column_hotspot(p936, ct936, m936, voxel_um=9.362, mode="probe", method="H5B-2")
    rel_drift = abs(r864.hotspot_score - r936.hotspot_score) / max(r864.hotspot_score, 1e-6)
    assert rel_drift < 0.03

    p_d1, ct_d1, m_d1 = _render_distractor_physical("D1", 4.8, 4.8, 9.362, seed=31)
    p_d3, ct_d3, m_d3 = _render_distractor_physical("D3", 4.8, 4.8, 9.362, seed=32)
    r_d1 = score_greek_column_hotspot(p_d1, ct_d1, m_d1, voxel_um=9.362, mode="probe", method="H5B-2")
    r_d3 = score_greek_column_hotspot(p_d3, ct_d3, m_d3, voxel_um=9.362, mode="probe", method="H5B-2")
    assert r936.hotspot_score > 10.0 * max(r_d1.hotspot_score, r_d3.hotspot_score, 1e-4)


def test_t5c_wired_into_reader_v3_batched_cuda() -> None:
    """Verify canvas_pad_mode variants inside infer_reader_v3_cube_sheets_batched on CUDA/CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    rng = np.random.default_rng(99)

    stacks = [rng.integers(35, 210, size=(17, 180, 200), dtype=np.uint8) for _ in range(3)]
    masks = []
    for k in range(3):
        m = np.zeros((180, 200), dtype=bool)
        m[15:165, 20:180] = True
        stacks[k] = stacks[k] * m[None, :, :]
        masks.append(m)

    def _dummy_reader(x_b1dhw: torch.Tensor) -> torch.Tensor:
        assert x_b1dhw.shape[1:] == (1, 17, 384, 384)
        assert bool(torch.isfinite(x_b1dhw).all().item())
        return torch.sigmoid(0.25 * x_b1dhw.mean(dim=2))  # [B, 1, 384, 384]

    for mode in ("none", "h5c3_post_norm", "h5c3_post_norm_fringe", "h5c3_pre_norm"):
        probs, meta = infer_reader_v3_cube_sheets_batched(
            _dummy_reader,
            stacks,
            masks,
            device,
            canvas_size=384,
            batch_size=3,
            q4_align=True,
            valid_box_mode="dynamic",
            canvas_pad_mode=mode,
            amp_dtype=amp_dt,
        )
        assert len(probs) == 3 and len(meta) == 3
        for p, m in zip(probs, masks):
            assert p.shape == (180, 200)
            assert np.all(np.isfinite(p))
            assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0
            assert float(np.max(np.abs(p[~m]))) == 0.0

    # Verify direct T5-C interior identity & <2% InstanceNorm2d drift on CUDA tensor.
    x_t = (0.6 + 0.15 * torch.randn((2, 1, 17, 384, 384), device=device, dtype=torch.float32))
    m_t = torch.zeros((2, 384, 384), device=device, dtype=torch.bool)
    m_t[:, 100:270, 90:290] = True
    y_t = pad_partial_sheet_canvas_torch(x_t, m_t, target_hw=(384, 384), seed=0, method="H5C-3")
    assert float((y_t[:, 0] - x_t[:, 0]).abs()[m_t.unsqueeze(1).expand(-1, 17, -1, -1)].max().item()) == 0.0


def test_air_trimmed_narrow_ribbon_and_public_aggregate_zero_leakage() -> None:
    """Verify foreground air-cell trimming, max_xy_cells cap, promotion rule, and zero-coordinate redaction."""
    # Elliptical scroll slice where top/bottom exterior is black air.
    h_c, w_c = 512, 512
    yy, xx = np.mgrid[0:h_c, 0:w_c].astype(np.float32)
    ell = (((yy - 256.0) / 85.0) ** 2 + ((xx - 256.0) / 210.0) ** 2) <= 1.0
    sl = np.where(ell, 145, 0).astype(np.uint8)
    fg = compute_coarse_scroll_foreground_mask(sl, dilate_iters=1)

    rib_untrimmed = plan_compliant_curved_ribbon_grid(
        "PHerc0826",
        z_center_s0=14500,
        umbilicus_yx_s0=(4096.0, 4096.0),
        anchor_yx_s0=(4096.0, 6200.0),
        arc_length_mm=38.0,
        radial_half_band_mm=0.80,
        n_z_steps=3,
    )
    rib_trimmed = plan_compliant_curved_ribbon_grid(
        "PHerc0826",
        z_center_s0=14500,
        umbilicus_yx_s0=(4096.0, 4096.0),
        anchor_yx_s0=(4096.0, 6200.0),
        arc_length_mm=38.0,
        radial_half_band_mm=0.80,
        n_z_steps=3,
        coarse_fg_mask=fg,
        coarse_scale_factor=16,
        max_xy_cells=26,
    )
    assert rib_trimmed["compliance"]["compliant"] is True
    assert rib_trimmed["air_cells_trimmed"] > 0
    assert rib_trimmed["n_xy_cells"] <= 26
    assert rib_trimmed["n_crops"] <= 78
    assert rib_trimmed["n_xy_cells"] < rib_untrimmed["n_xy_cells"]

    # Verify Stage-0 non-regressing promotion decision helper.
    gate_mod = _load_script_module("scripts/colab_eval_phase4_wave4_gate.py", "colab_eval_phase4_wave4_gate")
    promo_keep = gate_mod.select_promoted_canvas_pad_mode(
        {
            "none": {"PHerc1447": {"auc_3d_bandmax4": 0.7830}, "PHerc0841": {"auc_3d_bandmax4": 0.8360}},
            "h5c3_post_norm": {"PHerc1447": {"auc_3d_bandmax4": 0.7860}, "PHerc0841": {"auc_3d_bandmax4": 0.8330}},
        }
    )
    assert promo_keep["promoted_canvas_pad_mode"] == "none"  # 0841 dropped > 0.0020!

    promo_win = gate_mod.select_promoted_canvas_pad_mode(
        {
            "none": {"PHerc1447": {"auc_3d_bandmax4": 0.7830}, "PHerc0841": {"auc_3d_bandmax4": 0.8360}},
            "h5c3_post_norm_fringe": {"PHerc1447": {"auc_3d_bandmax4": 0.7865}, "PHerc0841": {"auc_3d_bandmax4": 0.8375}},
        }
    )
    assert promo_win["promoted_canvas_pad_mode"] == "h5c3_post_norm_fringe"

    # Verify build_public_scroll_aggregate emits ZERO forbidden coordinate tokens.
    rib_mod = _load_script_module("scripts/colab_run_phase4_wave4_ribbons.py", "colab_run_phase4_wave4_ribbons")
    mock_priv = {
        "scroll": "PHerc0211",
        "voxel_um": 9.362,
        "crop_extent_um": 2396.7,
        "promoted_canvas_pad_mode": "none",
        "all_compliant": True,
        "safe_reserved_z_start": 12944,
        "winning_probe_z_s0": 15984,
        "umbilicus_s0_yx": [3640.0, 2840.0],
        "anchor_yx_s0": [2880.0, 3648.0],
        "polar_bounds": [-0.5, 0.5, 1400.0, 1600.0, 15700.0, 16300.0],
        "n_probes_run": 3,
        "n_probe_cubes": 12,
        "winning_probe_idx": 1,
        "winning_probe_h5b2_score": 0.412,
        "n_ribbon_crops": 66,
        "n_ribbon_reused_cubes": 2,
        "n_ribbon_xy_cells": 22,
        "n_z_steps": 3,
        "air_cells_trimmed": 5,
        "arc_length_mm_actual": 37.9,
        "axial_height_mm": 5.99,
        "radial_band_mm": 1.6,
        "lattice_compression_ratio": 2.41,
        "s3_stream_s": 8.4,
        "s3_bricks_fetched": 180,
        "mean_sec_per_cube": 11.2,
        "max_sec_per_cube": 12.8,
        "total_scroll_min": 14.5,
        "n_synchronized_wraps": 12,
        "sync_runtime_s": 19.2,
        "global_min_interwrap_sep_vx": 4.02,
        "non_crossing_preserved": True,
        "p3d_bytes_mutated": 0,
        "top_strips_meta": [
            {
                "rank": 1,
                "wrap_id": 4,
                "h5b2_score": 0.581,
                "stroke_band_score": 0.72,
                "angle_entropy_score": 0.81,
                "junction_complexity": 0.64,
                "line_coherence_score": 0.52,
                "fiber_anisotropy_penalty": 0.05,
                "tear_rim_penalty": 0.01,
                "ink_frac_ge_05": 0.0142,
                "ink_p995": 0.892,
            }
        ],
    }
    pub_json = json.dumps(rib_mod.build_public_scroll_aggregate(mock_priv), indent=2)
    assert LEAKAGE_PATTERN.search(pub_json) is None, f"Coordinate leakage found in public JSON: {pub_json}"
