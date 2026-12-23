"""Phase 4 Wave-5 local & Colab unit test suite (pore-filtered H5B-2, elliptical 2D H5A-3, partial H5C-3)."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from colab_eval_phase4_wave5_gate import select_promoted_canvas_pad_mode_wave5
from colab_run_phase4_wave5_ribbons import sanitize_wave5_public_scroll_metrics
from vesuvius_lab.phase3_3d_scout import (
    SparseRibbonVolume,
    fit_elliptical_radial_guide,
    plan_compliant_curved_ribbon_grid,
)
from vesuvius_lab.turn5_operators import (
    _render_distractor_physical,
    _render_greek_motif_physical,
    score_greek_column_hotspot,
    synchronize_and_unwrap_ribbon_sheets,
)
from vesuvius_lab.wave3_pipeline import infer_reader_v3_cube_sheets_batched


def test_wave5_pore_filtered_h5b2_recovers_porous_ct_and_still_rejects_d3() -> None:
    """Pore-filtered `_compute_tear_rim_mask_and_penalty` must ignore fine 0.06 mm papyrus pores
    while preserving strong macro `D3` tear-rim veto (> 0.55 penalty).
    """
    voxel_um = 9.362
    prob, ct, mask = _render_greek_motif_physical(
        height_mm=5.5, width_mm=22.0, voxel_um=voxel_um, stroke_fwhm_mm=0.46, n_lines=1, seed=7
    )
    # Inject realistic dense 0.06 mm (~6 px) charred papyrus inter-fiber pores across CT (`ct_n < 0.25`)
    rng = np.random.default_rng(123)
    ct_porous = ct.copy()
    h, w = ct_porous.shape
    pore_y = rng.integers(2, h - 2, size=2500)
    pore_x = rng.integers(2, w - 2, size=2500)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            ct_porous[pore_y + dy, pore_x + dx] = 18.0

    hs_porous = score_greek_column_hotspot(prob, ct_porous, mask, voxel_um=voxel_um, mode="ribbon", method="H5B-2")
    assert hs_porous.tear_rim_penalty < 0.08, f"Expected <0.08 rim penalty on porous CT, got {hs_porous.tear_rim_penalty}"
    assert hs_porous.hotspot_score > 0.35, f"Expected >0.35 Greek H5B-2 on porous CT, got {hs_porous.hotspot_score}"
    assert len(hs_porous.top_boxes) >= 1

    # Macro D3 cutout rim (> 1.6 mm^2 void) must still trigger strong tear-rim veto
    p_d3, ct_d3, m_d3 = _render_distractor_physical("D3", height_mm=5.5, width_mm=22.0, voxel_um=voxel_um, seed=11)
    hs_d3 = score_greek_column_hotspot(p_d3, ct_d3, m_d3, voxel_um=voxel_um, mode="ribbon", method="H5B-2")
    assert hs_d3.tear_rim_penalty > 0.55, f"Expected >0.55 D3 macro tear penalty, got {hs_d3.tear_rim_penalty}"
    assert hs_d3.hotspot_score < 0.08, f"Expected <0.08 D3 score, got {hs_d3.hotspot_score}"


def test_wave5_elliptical_radial_guide_and_2d_axial_tilt_h5a3_tracking() -> None:
    """On a 1.45:1 oval scroll (+-240 vx radial swing + 0.15 vx/vx axial tilt), `fit_elliptical_radial_guide`
    + guide-relative `H5A-3` eliminates corridor clamping and tracks all tilted wraps with < 2.0 vx MAE.
    """
    # 1. Build synthetic coarse Level-4 CT slice of a 1.45:1 oval scroll centered at (2200, 2200) s0
    sf = 16
    hc, wc = 280, 280
    uy, ux = 2200.0, 2200.0
    yy_s0, xx_s0 = np.meshgrid(np.arange(hc) * sf, np.arange(wc) * sf, indexing="ij")
    ang = np.arctan2(yy_s0 - uy, xx_s0 - ux)
    r_outer_true = 1350.0 + 250.0 * np.cos(2.0 * ang) + 75.0 * np.sin(ang)
    rr = np.hypot(yy_s0 - uy, xx_s0 - ux)
    coarse_u8 = np.where(rr <= r_outer_true, 160, 8).astype(np.uint8)

    # Anchor at theta = 0, homothetic factor = 0.65 -> r_guide_true(theta) = 0.65 * r_outer_true(theta)
    anchor_r = 0.65 * (1350.0 + 250.0)
    anchor_yx = (uy, ux + anchor_r)
    guide = fit_elliptical_radial_guide(
        coarse_u8, umbilicus_yx_s0=(uy, ux), anchor_yx_s0=anchor_yx, coarse_scale_factor=sf, n_harmonics=4
    )
    assert guide["eccentricity_ratio"] > 1.30
    assert guide["r_swing_vx"] > 300.0
    r_guide_fn = guide["eval_fn"]

    # Verify planned elliptical curved ribbon grid stays prize-compliant (<= 2.5 mm)
    grid = plan_compliant_curved_ribbon_grid(
        "PHerc0125",
        z_center_s0=10200,
        umbilicus_yx_s0=(uy, ux),
        anchor_yx_s0=anchor_yx,
        arc_length_mm=38.0,
        radial_half_band_mm=0.35,
        n_z_steps=3,
        crop_side=256,
        stride=192,
        max_xy_cells=30,
        r_guide_fn=r_guide_fn,
    )
    assert grid["compliance"]["compliant"] is True
    assert grid["n_crops"] <= 90
    assert grid["arc_length_mm_actual"] >= 32.0

    # 2. Verify guide-relative 2D H5A-3 tracks 6 wraps across a +-220 vx oval swing + 0.15 axial tilt `dr/dz`
    n_wraps = 6
    gap_vx = 10.0
    base_offs = (np.arange(n_wraps, dtype=np.float64) - 0.5 * (n_wraps - 1)) * gap_vx
    z_min, z_max = 0.0, 256.0
    z_mid = 128.0
    th_min, th_max = -0.85, 0.85
    tilt_dz = 0.15  # 38.4 vx radial shift across 256 vx of Z!

    def r_true_fn(th: np.ndarray, zv: np.ndarray) -> np.ndarray:
        rg = r_guide_fn(th)
        out = np.empty((n_wraps,) + np.broadcast(th, zv).shape, dtype=np.float64)
        for m in range(n_wraps):
            out[m] = rg + base_offs[m] + tilt_dz * (zv - z_mid)
        return out

    def sample_ct(pts_zyx: np.ndarray) -> np.ndarray:
        zf, yf, xf = pts_zyx[..., 0], pts_zyx[..., 1], pts_zyx[..., 2]
        r = np.hypot(yf - uy, xf - ux)
        th = np.arctan2(yf - uy, xf - ux)
        rt = r_true_fn(th, zf)
        ct = np.full(r.shape, 28.0, dtype=np.float64)
        for m in range(n_wraps):
            ct = np.maximum(ct, 28.0 + 150.0 * np.exp(-0.5 * ((r - rt[m]) / 1.4) ** 2))
        return np.clip(ct, 0.0, 255.0).astype(np.float32)

    p3d_vol = SparseRibbonVolume(brick_size=128, store_dtype=np.float32)
    p3d_vol.add_crop((0, int(uy) - 128, int(ux + anchor_r) - 128), np.full((128, 128, 128), 0.25, dtype=np.float32))
    p3d_vol.finalize().freeze()

    # Build synthetic cube shards carrying true 3D surface normals (dr/dtheta and dr/dz = 0.15)
    zs = np.linspace(8.0, 248.0, 16)
    ths = np.linspace(th_min, th_max, 40)
    zz, tt = np.meshgrid(zs, ths, indexing="ij")
    rt_s = r_true_fn(tt, zz)
    dr_dth = (r_true_fn(tt + 1e-4, zz) - r_true_fn(tt - 1e-4, zz)) / 2e-4
    pts_k, nrm_k, msk_k = [], [], []
    for m in range(n_wraps):
        st, ct_a = np.sin(tt), np.cos(tt)
        pts_m = np.stack([zz, uy + rt_s[m] * st, ux + rt_s[m] * ct_a], axis=-1).astype(np.float32)
        nt_over_nr = -dr_dth[m] / np.maximum(rt_s[m], 1.0)
        ny = st + nt_over_nr * ct_a
        nx = ct_a - nt_over_nr * st
        nz_c = np.full_like(ny, -tilt_dz)
        nrm = np.stack([nz_c, ny, nx], axis=-1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
        pts_k.append(pts_m)
        nrm_k.append(nrm.astype(np.float32))
        msk_k.append(np.ones(zz.shape, dtype=bool))
    shards = [{"origin_zyx": (0.0, 0.0, 0.0), "pts_k": pts_k, "nrm_k": nrm_k, "msk_k": msk_k}]

    # Guide-relative H5A-3
    res_ellip = synchronize_and_unwrap_ribbon_sheets(
        p3d_vol,
        sample_ct,
        lambda _z: (uy, ux),
        (th_min, th_max, -85.0, 85.0, z_min, z_max),
        cube_shards=shards,
        method="H5A-3",
        num_wraps=n_wraps,
        d_min=3.8,
        solve_arc_step_vx=16.0,
        solve_z_step_vx=16.0,
        arc_step_vx=4.0,
        z_step_vx=4.0,
        coords_are_global=True,
        unwrap_strips=False,
        r_guide_fn=r_guide_fn,
    )
    assert res_ellip.wrap_jump_risk["p3d_bytes_mutated"] == 0
    assert res_ellip.wrap_jump_risk["non_crossing_preserved"] is True
    assert res_ellip.wrap_jump_risk["corridor_clamp_frac"] < 0.01

    zz_q, tt_q = np.meshgrid(res_ellip.z_grid, res_ellip.theta_grid, indexing="ij")
    rt_q = r_true_fn(tt_q, zz_q)
    mae_vx = float(np.mean(np.abs(res_ellip.r_surfaces - rt_q)))
    assert mae_vx < 2.0, f"Expected <2.0 vx tracking MAE on eccentric tilted oval, got {mae_vx:.3f} vx"

    # Compare clamping against fixed-circle corridor around anchor_r
    res_circ = synchronize_and_unwrap_ribbon_sheets(
        p3d_vol,
        sample_ct,
        lambda _z: (uy, ux),
        (th_min, th_max, anchor_r - 85.0, anchor_r + 85.0, z_min, z_max),
        cube_shards=shards,
        method="H5A-3",
        num_wraps=n_wraps,
        d_min=3.8,
        solve_arc_step_vx=16.0,
        solve_z_step_vx=16.0,
        arc_step_vx=4.0,
        z_step_vx=4.0,
        coords_are_global=True,
        unwrap_strips=False,
        r_guide_fn=None,
    )
    assert res_circ.wrap_jump_risk["corridor_clamp_frac"] > 0.10
    zz_c, tt_c = np.meshgrid(res_circ.z_grid, res_circ.theta_grid, indexing="ij")
    mae_circ = float(np.mean(np.abs(res_circ.r_surfaces - r_true_fn(tt_c, zz_c))))
    assert mae_circ > 5.0 * max(mae_vx, 0.25), f"Expected elliptical MAE ({mae_vx:.2f}) << circular MAE ({mae_circ:.2f})"


def test_wave5_partial_gated_h5c3_bit_exact_on_full_and_active_on_partial() -> None:
    """`h5c3_post_norm_partial75` must be bit-exact vs `none` on full sheets (valid_frac=0.92)
    while matching `h5c3_post_norm` (< 1e-6) on partial shards (valid_frac=0.35) in the same GPU batch.
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(99)

    # Sheet 0: full sheet (valid_frac ~ 0.92); Sheet 1: partial shard (valid_frac ~ 0.35)
    s0 = rng.integers(50, 200, size=(17, 192, 192), dtype=np.uint8)
    m0 = np.ones((192, 192), dtype=bool)
    m0[:8, :] = False
    m0[-8:, :] = False  # ~0.917 valid_frac

    s1 = rng.integers(50, 200, size=(17, 192, 192), dtype=np.uint8)
    m1 = np.zeros((192, 192), dtype=bool)
    m1[20:132, 20:135] = True  # ~0.349 valid_frac
    s1[:, ~m1] = 0

    def _dummy_model(x: torch.Tensor) -> torch.Tensor:
        # Sensitive to boundary pixels via 3x3 average pooling across the full 384x384 canvas
        mid = x[:, :, x.shape[2] // 2]  # [B, 1, H, W]
        return torch.nn.functional.avg_pool2d(mid, kernel_size=15, stride=1, padding=7)

    out_none, _ = infer_reader_v3_cube_sheets_batched(
        _dummy_model, [s0, s1], [m0, m1], dev, q4_align=False, valid_box_mode="dynamic", canvas_pad_mode="none"
    )
    out_full_pad, _ = infer_reader_v3_cube_sheets_batched(
        _dummy_model, [s0, s1], [m0, m1], dev, q4_align=False, valid_box_mode="dynamic", canvas_pad_mode="h5c3_post_norm"
    )
    out_p75, _ = infer_reader_v3_cube_sheets_batched(
        _dummy_model,
        [s0, s1],
        [m0, m1],
        dev,
        q4_align=False,
        valid_box_mode="dynamic",
        canvas_pad_mode="h5c3_post_norm_partial75",
    )

    # Full sheet 0: exact parity with `none` (0.0 diff) and distinct from unconditional `h5c3_post_norm`
    assert float(np.max(np.abs(out_p75[0] - out_none[0]))) == 0.0
    assert float(np.max(np.abs(out_full_pad[0] - out_none[0]))) > 1e-4
    # Partial shard 1: matches `h5c3_post_norm` (< 1e-6) and differs from `none`
    assert float(np.max(np.abs(out_p75[1] - out_full_pad[1]))) < 1e-6
    assert float(np.max(np.abs(out_p75[1] - out_none[1]))) > 1e-4


def test_wave5_promotion_veto_and_public_sanitizer_zero_leakage() -> None:
    """Verify strict -0.15 pp Wave-5 promotion veto & zero coordinate leakage in public sanitizer."""
    mock_modes = {
        "none": {"PHerc1447": {"auc_3d_bandmax4": 0.7829}, "PHerc0841": {"auc_3d_bandmax4": 0.8361}},
        "h5c3_post_norm": {"PHerc1447": {"auc_3d_bandmax4": 0.7912}, "PHerc0841": {"auc_3d_bandmax4": 0.8336}},
        "h5c3_post_norm_partial75": {"PHerc1447": {"auc_3d_bandmax4": 0.7895}, "PHerc0841": {"auc_3d_bandmax4": 0.8358}},
        "h5c3_post_norm_partial60": {"PHerc1447": {"auc_3d_bandmax4": 0.7860}, "PHerc0841": {"auc_3d_bandmax4": 0.8361}},
    }
    promo = select_promoted_canvas_pad_mode_wave5(mock_modes)
    assert promo["promoted_canvas_pad_mode"] == "h5c3_post_norm_partial75"

    fake_private = {
        "scroll": "PHerc0125",
        "voxel_um": 9.362,
        "crop_extent_um": 2396.7,
        "promoted_canvas_pad_mode": "h5c3_post_norm_partial75",
        "all_compliant": True,
        "safe_reserved_z_start": 9432,
        "winning_probe_z_s0": 10200,
        "seed_probe_h5b2_score": 0.4073,
        "umbilicus_s0_yx": [2100.5, 2200.5],
        "anchor_yx_s0": [2800.1, 2900.2],
        "polar_bounds": [-1.2, 1.2, -105.0, 105.0, 9900.0, 10500.0],
        "fourier_coeffs": [1100.0, 20.0, -30.0],
        "eccentricity_ratio": 1.38,
        "r_swing_vx": 340.5,
        "n_ribbon_crops": 90,
        "n_ribbon_xy_cells": 30,
        "n_z_steps": 3,
        "air_cells_trimmed": 0,
        "arc_length_mm_actual": 37.9,
        "axial_height_mm": 5.99,
        "radial_band_mm": 0.7,
        "lattice_compression_ratio": 4.2,
        "s3_stream_s": 34.0,
        "s3_bricks_fetched": 920,
        "mean_sec_per_cube": 11.4,
        "max_sec_per_cube": 15.0,
        "total_scroll_min": 20.5,
        "n_synchronized_wraps": 20,
        "sync_runtime_s": 75.0,
        "global_min_interwrap_sep_vx": 3.8,
        "corridor_clamp_frac": 0.012,
        "mean_axial_tilt_span_vx": 18.4,
        "non_crossing_preserved": True,
        "p3d_bytes_mutated": 0,
        "top_strips_meta": [
            {
                "rank": 1,
                "wrap_id": 3,
                "h5b2_score": 0.245,
                "stroke_band_score": 0.35,
                "angle_entropy_score": 0.96,
                "junction_complexity": 0.42,
                "line_coherence_score": 0.81,
                "fiber_anisotropy_penalty": 0.0,
                "tear_rim_penalty": 0.02,
                "top_tangency_score": 0.94,
                "ink_frac_ge_05": 0.015,
                "ink_p995": 0.78,
            }
        ],
    }
    pub = sanitize_wave5_public_scroll_metrics(fake_private)
    blob = json.dumps(pub)
    leak_pat = re.compile(
        r"roi_origin_zyx|crop_origins_zyx|cube_origin_zyx|safe_reserved_z_start|"
        r"winning_probe_z_s0|z_start|z_end|z=\d{3,}|theta_range_rad|umbilicus_s0_yx|anchor_yx_s0|fourier_coeffs"
    )
    assert leak_pat.search(blob) is None
    assert "9432" not in blob and "10200" not in blob and "2100.5" not in blob
