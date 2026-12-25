"""Unit and RTX 3080 CUDA smoke tests for `fiber3d_oblique_probe`."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import ndimage as ndi

from vesuvius_lab.fiber3d_oblique_probe import (
    DEFAULT_STATIONS_VX,
    array_sha256,
    compute_3d_structure_tensor_features,
    compute_5x5_lag_and_subspace_metrics_torch,
    find_adjacent_sheet_pairs,
    sample_sheet_envelope_torch,
    sanitize_coordinate_free,
)


def test_sample_sheet_envelope_matches_scipy_trilinear() -> None:
    rng = np.random.default_rng(10696199)
    vol_np = rng.standard_normal((32, 32, 32), dtype=np.float32)
    h_before = array_sha256(vol_np)

    pts_np = rng.uniform(5.0, 26.0, size=(12, 14, 3)).astype(np.float32)
    nrm_np = rng.standard_normal((12, 14, 3)).astype(np.float32)
    nrm_np /= np.linalg.norm(nrm_np, axis=-1, keepdims=True)

    got = sample_sheet_envelope_torch(
        torch.from_numpy(vol_np),
        torch.from_numpy(pts_np),
        torch.from_numpy(nrm_np),
        stations_vx=DEFAULT_STATIONS_VX,
        outward_sign=1.0,
    ).numpy()

    ref = np.empty_like(got)
    for i, d in enumerate(DEFAULT_STATIONS_VX):
        c = pts_np + float(d) * nrm_np
        ref[i] = ndi.map_coordinates(vol_np, [c[..., 0], c[..., 1], c[..., 2]], order=1, mode="nearest")

    max_diff = float(np.max(np.abs(got - ref)))
    assert max_diff < 1e-5, f"Trilinear parity mismatch: max_abs_diff={max_diff}"
    assert array_sha256(vol_np) == h_before


def test_structure_tensor_tilted_fibrous_sheet_analytical() -> None:
    # Build a tilted fibrous sheet with known unit normal n_true
    sz = 64
    zz, yy, xx = np.mgrid[0:sz, 0:sz, 0:sz].astype(np.float32) - (sz - 1) / 2.0
    n_true = np.array([0.8, 0.36, -0.48], dtype=np.float32)
    n_true /= np.linalg.norm(n_true)
    # In-plane fiber tangent orthogonal to n_true
    u_cross = np.cross(n_true, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    u_cross /= np.linalg.norm(u_cross)
    t_true = np.cross(n_true, u_cross)

    dist_n = zz * n_true[0] + yy * n_true[1] + xx * n_true[2]
    coord_u = zz * u_cross[0] + yy * u_cross[1] + xx * u_cross[2]
    # Strong sheet profile modulated gently by parallel fibers running along t_true
    vol_np = np.exp(-0.5 * (dist_n / 2.0) ** 2) * (1.0 + 0.2 * np.sin(2.0 * math.pi * coord_u / 8.0))
    vol_np = vol_np.astype(np.float32)
    h_before = array_sha256(vol_np)

    feats = compute_3d_structure_tensor_features(torch.from_numpy(vol_np), z_chunk=32)
    assert array_sha256(vol_np) == h_before

    core = np.abs(dist_n) < 2.0
    n_est = feats["normal_vec"].numpy()[core]
    dots = np.clip(np.abs(n_est @ n_true), 0.0, 1.0)
    ang_err_deg = float(np.median(np.degrees(np.arccos(dots))))
    plan_med = float(np.median(feats["planarity"].numpy()[core]))
    coh_med = float(np.median(feats["coherence_3d"].numpy()[core]))

    assert ang_err_deg < 1.5, f"Normal angle error too high: {ang_err_deg:.3f} deg"
    assert plan_med > 0.6, f"Expected planarity > 0.6, got {plan_med:.3f}"
    assert coh_med > 0.85, f"Expected coherence_3d > 0.85, got {coh_med:.3f}"
    # Verify fiber tangent is nearly orthogonal to sheet normal
    t_est = feats["fiber_vec"].numpy()[core]
    f_dot_t = float(np.median(np.abs(t_est @ t_true)))
    assert f_dot_t > 0.85, f"Fiber tangent alignment too low: {f_dot_t:.3f}"


def test_5x5_residual_projection_separates_oblique_h0_from_shift_h1() -> None:
    rng = np.random.default_rng(10696199)
    h, w = 96, 96
    n_st = len(DEFAULT_STATIONS_VX)
    voxel_um = 9.0
    mask = np.ones((h, w), dtype=bool)

    def _smooth_2d(sigma: float) -> np.ndarray:
        a = ndi.gaussian_filter(rng.standard_normal((h + 32, w + 32)), sigma=sigma)
        return ((a - a.mean()) / max(a.std(), 1e-6)).astype(np.float32)

    # H0: Unrelated T_A, T_B + strong oblique shared mode C(x - z*g) at slope 2.0 um/vx
    t_a0 = _smooth_2d(2.0)[16:-16, 16:-16]
    t_b0 = _smooth_2d(2.0)[16:-16, 16:-16]
    c_pad = _smooth_2d(2.2)
    g_px = 2.0 / voxel_um
    st_a_h0 = np.empty((n_st, h, w), dtype=np.float32)
    st_b_h0 = np.empty((n_st, h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 16.0
    for i, d in enumerate(DEFAULT_STATIONS_VX):
        ca = ndi.map_coordinates(c_pad, [yy, xx + float(d) * g_px], order=1, mode="nearest")
        cb = ndi.map_coordinates(c_pad, [yy, xx - float(d) * g_px], order=1, mode="nearest")
        st_a_h0[i] = 0.55 * t_a0 * (0.25 if i > 0 else 1.0) + 0.80 * ca + 0.15 * rng.standard_normal((h, w)).astype(np.float32)
        st_b_h0[i] = 0.55 * t_b0 * (0.25 if i > 0 else 1.0) + 0.80 * cb + 0.15 * rng.standard_normal((h, w)).astype(np.float32)

    m_h0 = compute_5x5_lag_and_subspace_metrics_torch(
        torch.from_numpy(st_a_h0), torch.from_numpy(st_b_h0), torch.from_numpy(mask), voxel_um
    )

    # H1: True 18 um (2 px) sheet-localized correspondence (decays into air by d >= 1.75 vx)
    t_shared = _smooth_2d(2.0)
    st_a_h1 = np.empty((n_st, h, w), dtype=np.float32)
    st_b_h1 = np.empty((n_st, h, w), dtype=np.float32)
    for i, d in enumerate(DEFAULT_STATIONS_VX):
        atten = math.exp(-0.5 * (float(d) / 0.55) ** 2)
        st_a_h1[i] = atten * t_shared[16:-16, 16:-16] + 0.20 * rng.standard_normal((h, w)).astype(np.float32)
        st_b_h1[i] = atten * t_shared[16:-16, 14:-18] + 0.20 * rng.standard_normal((h, w)).astype(np.float32)

    m_h1 = compute_5x5_lag_and_subspace_metrics_torch(
        torch.from_numpy(st_a_h1), torch.from_numpy(st_b_h1), torch.from_numpy(mask), voxel_um
    )

    assert m_h0["valid"] and m_h1["valid"]
    # Far-outward residual projection (d >= 1.75 vx, avoiding 0.75 vx partial-volume sheet bleed)
    # collapses oblique H0 cross-sheet ZNCC while preserving true sheet-localized H1!
    assert m_h0["zncc_after_residual_proj"] < 0.35, f"H0 leaked after all-outward proj: {m_h0['zncc_after_residual_proj']}"
    assert m_h0["zncc_after_far_proj"] < 0.35, f"H0 leaked after far proj: {m_h0['zncc_after_far_proj']}"
    assert m_h1["zncc_after_far_proj"] > 0.85, f"H1 far proj dropped too much: {m_h1['zncc_after_far_proj']}"
    assert m_h1["residual_retention_far"] > m_h0["residual_retention_far"] + 0.50
    assert m_h0["r2_within_a_far"] > 0.50
    assert m_h1["r2_within_a_far"] < 0.15
    assert abs(m_h1["lag_norm_um_00"] - 18.0) < 1.5


def test_find_adjacent_sheet_pairs_outward_signs() -> None:
    pts = np.zeros((3, 64, 64, 3), dtype=np.float32)
    nrm = np.zeros((3, 64, 64, 3), dtype=np.float32)
    msk = np.ones((3, 64, 64), dtype=bool)
    # Three parallel sheets at z = 10, 14, 18 with normals pointing +z
    for k, zval in enumerate((10.0, 14.0, 18.0)):
        pts[k, ..., 0] = zval
        nrm[k, ..., 0] = 1.0
    pairs = find_adjacent_sheet_pairs(pts, nrm, msk, voxel_um=8.64, min_overlap_px=100)
    assert len(pairs) == 2
    assert {(p["k_a"], p["k_b"]) for p in pairs} == {(0, 1), (1, 2)}
    for p in pairs:
        assert p["outward_sign_a"] == -1.0
        assert p["outward_sign_b"] == 1.0


def test_cuda_smoke_128_vram_under_3gb() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vol = torch.randn((128, 128, 128), device="cuda", dtype=torch.float32)
    feats = compute_3d_structure_tensor_features(vol, z_chunk=64)
    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    assert peak_gb < 3.0, f"Peak VRAM {peak_gb:.2f} GB exceeded 3 GB limit"
    for k, t in feats.items():
        assert torch.isfinite(t).all(), f"Non-finite values in {k}"


def test_sanitize_coordinate_free_blocks_leaky_keys() -> None:
    clean = {"scroll": "PHerc1447", "median_gap_um": 34.6, "metrics": {"zncc_00": 0.21}}
    assert sanitize_coordinate_free(clean) == clean
    for bad in ("origin", "z_start", "y_start", "x_start", "umbilicus"):
        with pytest.raises(ValueError):
            sanitize_coordinate_free({"nested": {bad: [1, 2, 3]}})
    with pytest.raises(ValueError):
        sanitize_coordinate_free({"note": "s3://vesuvius-challenge-open-data/x"})
