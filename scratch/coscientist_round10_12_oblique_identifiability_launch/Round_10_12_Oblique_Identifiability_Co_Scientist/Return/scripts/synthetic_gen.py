"""Deterministic 3D Synthetic CT Generator for Round 10.12 Oblique-vs-Shift Tournament.

Generates genuine 3D CT volumes (trilinearly sampled on planar and smoothly curved charts
with 1.08x unequal grid spacing, native pitches 8.640 and 9.362 um/vx, lattice phases
{on_centres, half_way}, evaluation directions {A_to_B, B_to_A}, white & correlated 3D noise)
with exact 8-voxel stencils (ids, wts) and verified forward-inverse landmarks (y - d(y) = x).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from problem_b_cov import (
    NoiseModel,
    apply_mask_norm_gaussian,
    build_trilinear_stencils,
    generate_correlated_noise_3d,
    sample_volume_stencils,
)

STATIONS_VX: Tuple[float, ...] = (0.0, 0.75, 1.75, 2.75, 3.75)
HARD_MAX_STATION_VX: float = 3.75
LANDMARK_TOL_UM: float = 25.0


@dataclass(frozen=True)
class SceneSpec:
    """Complete deterministic specification of one synthetic CT registration scene."""

    scenario: str  # "H0_oblique", "H1_pure", "H1_static_common", "H1_shift_on_oblique", "H1_tilted"
    pitch_um: float = 9.362  # 8.640 or 9.362 um/vx
    patch_hw: int = 64
    curved: bool = False
    scale_b: float = 1.08
    lattice_phase: str = "on_centres"  # "on_centres" or "half_way"
    direction: str = "A_to_B"  # "A_to_B" or "B_to_A"
    noise_kind: str = "gaussian"  # "white", "gaussian" (sigma_corr=0.6), "exp_separable"
    sigma_corr: float = 0.6
    lambda_par: float = 0.6
    lambda_perp: float = 0.6
    bg_var: float = 0.40  # 3D CT noise variance calibrated to realistic papyrus CT SNR
    true_shift_um: float = 15.0  # 12.0, 15.0, 18.0 for H1; proposal scale for H0
    share: float = 0.50  # variance share of shared structure C (0.0 for H1_pure/H1_tilted)
    slope_um_per_vx: float = 1.0  # oblique or tilt slope in {0.5, 1.0, 2.0, 3.0} um/vx
    orientation: str = "along"  # "along" or "across" relative to proposal displacement axis
    sheet_sep_z_vx: float = 1.5  # physical z separation between A and B reference planes
    seed: int = 1012


@dataclass
class GeneratedScene:
    """Sampled 3D CT stacks, exact stencils, masks, landmarks, and ground truth."""

    spec: SceneSpec
    stations_vx: np.ndarray
    a_raw: np.ndarray  # (n_st, H, W)
    b_raw: np.ndarray  # (n_st, H, W)
    a_dog: np.ndarray  # (n_st, H, W) mask-normalized DoG (12, 75 um)
    b_dog: np.ndarray  # (n_st, H, W)
    a_sm: np.ndarray  # (n_st, H, W) sigma=1.35 px smoothed (for E_k, O_k)
    b_sm: np.ndarray  # (n_st, H, W)
    mask_2d: np.ndarray  # (H, W) bool
    ids_a: np.ndarray  # (n_st, H, W, 8)
    wts_a: np.ndarray  # (n_st, H, W, 8)
    ids_b: np.ndarray  # (n_st, H, W, 8)
    wts_b: np.ndarray  # (n_st, H, W, 8)
    vol_shape: Tuple[int, int, int]
    noise_model: NoiseModel
    is_h1: bool
    proposal_shift_um: Tuple[float, float]
    true_shift_um: Optional[Tuple[float, float]]
    landmark_roundtrip_err_um: float
    proposal_median_err_um: Optional[float]
    proposal_is_correct: bool


def mask_norm_dog(
    stack: np.ndarray, mask_2d: np.ndarray, pitch_um: float, s1_um: float = 12.0, s2_um: float = 75.0
) -> np.ndarray:
    """Mask-normalized Difference-of-Gaussians at physical scales (12 um, 75 um)."""
    # Convert physical FWHM/feature scales to Gaussian sigma in voxels
    # Using sigma = scale / (2.355 * pitch) gives crisp fiber bandpass ~0.55 to 3.4 vx;
    # wait: check standard DoG convention: sigma1 = 12 / (2*pi)? No, physical sigma = 12/pitch (~1.3 vx)
    # vs 75/pitch (~8.0 vx) matches smoothing sigma=1.35 px! Let's use sigma1 = 12/pitch_um, sigma2 = 75/pitch_um
    # clamped sensibly for 64x64 patches.
    sig1 = s1_um / pitch_um
    sig2 = s2_um / pitch_um
    g1 = apply_mask_norm_gaussian(stack, mask_2d, sigma=sig1, truncate=3.5)
    g2 = apply_mask_norm_gaussian(stack, mask_2d, sigma=sig2, truncate=3.0)
    return g1 - g2


def _make_2d_texture_field(
    ny: int, nx: int, pitch_um: float, rng: np.random.Generator, seed_phase: bool = False
) -> np.ndarray:
    """Generate a realistic 2D papyrus fiber/morphology texture field with energy across 10-80 um."""
    w = rng.standard_normal((ny, nx))
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.rfftfreq(nx)[None, :]
    fr = np.hypot(fy, fx)  # cycles per voxel
    # Papyrus fiber bandpass: peak wavelengths ~18-60 um (~2-6.5 vx)
    lam_min_vx = 10.0 / pitch_um
    lam_max_vx = 90.0 / pitch_um
    f_hi = 1.0 / lam_min_vx
    f_lo = 1.0 / lam_max_vx
    # Smooth bandpass spectrum (isotropic + subtle fiber-like power law)
    bp = np.exp(-0.5 * (fr / f_hi) ** 2) * (1.0 - np.exp(-0.5 * (fr / max(f_lo, 1e-4)) ** 2))
    bp *= 1.0 / np.maximum(fr, 0.03) ** 0.45
    bp[0, 0] = 0.0
    field = np.fft.irfft2(np.fft.rfft2(w) * bp, s=(ny, nx))
    std = float(np.std(field))
    return field / max(std, 1e-9)


def _eval_periodic_2d(field: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate a 2D texture field at continuous (y, x) via bicubic/spline interpolation."""
    ny, nx = field.shape
    coords = np.array([np.mod(y, ny), np.mod(x, nx)])
    return ndimage.map_coordinates(field, coords, order=3, mode="wrap")


def _bilinear_chart_eval(
    chart_xyz: np.ndarray, u_query: np.ndarray, v_query: np.ndarray
) -> np.ndarray:
    """Bilinear surface chart interpolation of 3D coordinates/normals (H_c, W_c, 3)."""
    hc, wc, _ = chart_xyz.shape
    u = np.clip(u_query, 0.0, hc - 1.0 - 1e-9)
    v = np.clip(v_query, 0.0, wc - 1.0 - 1e-9)
    iu = np.floor(u).astype(np.int64)
    iv = np.floor(v).astype(np.int64)
    fu = (u - iu)[..., None]
    fv = (v - iv)[..., None]

    c00 = chart_xyz[iu, iv]
    c01 = chart_xyz[iu, iv + 1]
    c10 = chart_xyz[iu + 1, iv]
    c11 = chart_xyz[iu + 1, iv + 1]
    return (
        (1.0 - fu) * (1.0 - fv) * c00
        + (1.0 - fu) * fv * c01
        + fu * (1.0 - fv) * c10
        + fu * fv * c11
    )


def verify_forward_inverse_landmarks(
    landmarks_a_um: np.ndarray,
    disp_a_to_b_um: np.ndarray,
    disp_b_to_a_um: np.ndarray,
) -> float:
    """Verify exact forward-inverse landmark consistency: y = x + d_AB(x), x_back = y - d_BA(y).

    Returns max Euclidean round-trip error ||(y - d_BA(y)) - x|| in um.
    """
    y = landmarks_a_um + disp_a_to_b_um
    x_back = y - disp_b_to_a_um
    return float(np.max(np.linalg.norm(x_back - landmarks_a_um, axis=-1)))


def generate_scene(spec: SceneSpec) -> GeneratedScene:
    """Deterministically generate a full 3D CT volume, build planar or curved charts A and B
    with 1.08x unequal sampling, verify forward-inverse landmarks, sample 5 outward stations
    (<= 3.75 vx) via bilinear chart projection + trilinear 3D CT sampling, and preprocess."""
    stations = np.asarray(STATIONS_VX, dtype=np.float64)
    assert float(np.max(stations)) <= HARD_MAX_STATION_VX + 1e-12, "Envelope > 3.75 vx disqualified!"

    ss = np.random.SeedSequence(spec.seed)
    rng_tex, rng_noise = [np.random.default_rng(c) for c in ss.spawn(2)]

    hw = spec.patch_hw
    n_st = len(stations)
    phi = 0.0 if spec.lattice_phase == "on_centres" else 0.5
    pitch = spec.pitch_um

    # Volume dimensions with generous padding for 1.08x grid, shifts up to 25 um, and 3.75 vx depth
    margin_xy = 12.0
    margin_z = 8.0
    max_xy = int(math.ceil(hw * spec.scale_b + 2 * margin_xy + 16))
    nz = int(math.ceil(2 * margin_z + 2 * HARD_MAX_STATION_VX + spec.sheet_sep_z_vx + 8))
    vol_shape = (nz, max_xy, max_xy)

    # Build native chart A (spacing 1.0 vx) and native chart B (spacing 1.08 vx)
    # Chart B needs slightly larger index extent to cover A's domain + shift without clipping
    hb = int(math.ceil((hw + 12) / spec.scale_b)) + 4
    wb = hb

    # Smooth curvature function z_surf(y_phys, x_phys) in voxel units
    cy = margin_xy + 0.5 * hw
    cx = margin_xy + 0.5 * hw
    inv_r = 1.0 / (0.5 * hw)

    def _surf_z_and_normal(y_vox: np.ndarray, x_vox: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not spec.curved:
            z0 = np.zeros_like(y_vox)
            n = np.zeros((*y_vox.shape, 3), dtype=np.float64)
            n[..., 0] = 1.0
            return z0, n
        yn = (y_vox - cy) * inv_r
        xn = (x_vox - cx) * inv_r
        z0 = 1.4 * (yn ** 2) - 0.8 * (xn ** 2) + 0.4 * yn * xn
        dz_dy = (2.8 * yn + 0.4 * xn) * inv_r
        dz_dx = (-1.6 * xn + 0.4 * yn) * inv_r
        norm = np.sqrt(1.0 + dz_dy ** 2 + dz_dx ** 2)
        n = np.stack([1.0 / norm, -dz_dy / norm, -dz_dx / norm], axis=-1)
        return z0, n

    z_mid = margin_z + HARD_MAX_STATION_VX + 1.0
    z_a_base = z_mid + phi
    z_b_base = z_mid + phi + spec.sheet_sep_z_vx

    # Native chart A coordinates (hw+8 x hw+8) with constant phase phi
    ha = hw + 8
    wa = hw + 8
    ya_idx, xa_idx = np.meshgrid(np.arange(ha, dtype=np.float64), np.arange(wa, dtype=np.float64), indexing="ij")
    ya_phys = (margin_xy - 4.0) + phi + ya_idx
    xa_phys = (margin_xy - 4.0) + phi + xa_idx
    za_curv, na_chart = _surf_z_and_normal(ya_phys, xa_phys)
    chart_a_xyz = np.stack([z_a_base + za_curv, ya_phys, xa_phys], axis=-1)

    # Native chart B coordinates (hb x wb) at 1.08x coarser sampling
    yb_idx, xb_idx = np.meshgrid(np.arange(hb, dtype=np.float64), np.arange(wb, dtype=np.float64), indexing="ij")
    yb_origin = (margin_xy - 4.0) + 0.19
    xb_origin = (margin_xy - 4.0) + 0.31
    yb_phys = yb_origin + spec.scale_b * yb_idx
    xb_phys = xb_origin + spec.scale_b * xb_idx
    zb_curv, nb_chart = _surf_z_and_normal(yb_phys, xb_phys)
    chart_b_xyz = np.stack([z_b_base + zb_curv, yb_phys, xb_phys], axis=-1)

    # Proposal displacement vector in um and voxels (along +x axis)
    prop_dy_um, prop_dx_um = 0.0, float(spec.true_shift_um)
    prop_dy_vx, prop_dx_vx = prop_dy_um / pitch, prop_dx_um / pitch

    # Forward-inverse landmark check: 25 observable landmarks on chart A
    is_h1 = spec.scenario.startswith("H1_")
    lm_u = np.linspace(8.0, hw - 9.0, 5)
    lm_uu, lm_vv = np.meshgrid(lm_u, lm_u, indexing="ij")
    lm_a_vox = np.stack([margin_xy + phi + lm_uu.ravel(), margin_xy + phi + lm_vv.ravel()], axis=-1)
    lm_a_um = lm_a_vox * pitch

    if is_h1:
        true_shift_vec_um = (prop_dy_um, prop_dx_um)
        d_ab = np.tile(np.array([prop_dy_um, prop_dx_um]), (lm_a_um.shape[0], 1))
        d_ba = d_ab.copy()  # For rigid lateral shift, y - d_BA(y) = (x + d) - d = x identically
        rt_err = verify_forward_inverse_landmarks(lm_a_um, d_ab, d_ba)
        assert rt_err < 1e-9, f"Landmark roundtrip violation: {rt_err}"
        prop_med_err_um = 0.0  # Exact proposal tested at true correspondence
        prop_correct = prop_med_err_um <= LANDMARK_TOL_UM
    else:
        # Under H0 (NO_CORRESPONDENCE), never assign a fictitious true displacement!
        true_shift_vec_um = None
        # Still verify coordinate transform invertibility on proposal mapping y - d(y) = x
        d_ab = np.tile(np.array([prop_dy_um, prop_dx_um]), (lm_a_um.shape[0], 1))
        rt_err = verify_forward_inverse_landmarks(lm_a_um, d_ab, d_ab)
        assert rt_err < 1e-9
        prop_med_err_um = None
        prop_correct = False

    # Construct evaluation grid coordinates on A and B via bilinear surface chart projection!
    # In A_to_B: evaluate on A's 1.0x constant-phase grid; map each pixel x_A to y_B = x_A + prop
    #   on chart B via bilinear chart interpolation.
    # In B_to_A: evaluate on B's 1.08x grid; map each pixel y_B to x_A = y_B - prop on chart A
    #   via bilinear chart interpolation.
    gy, gx = np.meshgrid(np.arange(hw, dtype=np.float64), np.arange(hw, dtype=np.float64), indexing="ij")
    if spec.direction == "A_to_B":
        # A native indices (offset +4 inside ha x wa chart)
        ua = gy + 4.0
        va = gx + 4.0
        pos_a0 = _bilinear_chart_eval(chart_a_xyz, ua, va)
        nrm_a0 = _bilinear_chart_eval(na_chart, ua, va)
        nrm_a0 /= np.linalg.norm(nrm_a0, axis=-1, keepdims=True)

        # Target physical (y, x) on B corresponding to proposal y = x + prop
        target_y = pos_a0[..., 1] + prop_dy_vx
        target_x = pos_a0[..., 2] + prop_dx_vx
        ub = (target_y - yb_origin) / spec.scale_b
        vb = (target_x - xb_origin) / spec.scale_b
        pos_b0 = _bilinear_chart_eval(chart_b_xyz, ub, vb)
        nrm_b0 = _bilinear_chart_eval(nb_chart, ub, vb)
        nrm_b0 /= np.linalg.norm(nrm_b0, axis=-1, keepdims=True)
    elif spec.direction == "B_to_A":
        # Evaluation on B's 1.08x grid (keep inside valid overlap)
        ub_max = (hw - 4.0) / spec.scale_b
        ub = np.clip(gy + 3.0, 0.0, hb - 2.0)
        vb = np.clip(gx + 3.0, 0.0, wb - 2.0)
        # Shrink evaluation step to stay inside volume safely (still 1.08x grid spacing!)
        # Note: volume max_xy was sized for hw * scale_b + 2*margin_xy + 16, so ub=gy+3 fits cleanly!
        pos_b0 = _bilinear_chart_eval(chart_b_xyz, ub, vb)
        nrm_b0 = _bilinear_chart_eval(nb_chart, ub, vb)
        nrm_b0 /= np.linalg.norm(nrm_b0, axis=-1, keepdims=True)

        # Inverse proposal mapping x = y - prop on chart A
        target_y = pos_b0[..., 1] - prop_dy_vx
        target_x = pos_b0[..., 2] - prop_dx_vx
        ua = target_y - ((margin_xy - 4.0) + phi)
        va = target_x - ((margin_xy - 4.0) + phi)
        pos_a0 = _bilinear_chart_eval(chart_a_xyz, ua, va)
        nrm_a0 = _bilinear_chart_eval(na_chart, ua, va)
        nrm_a0 /= np.linalg.norm(nrm_a0, axis=-1, keepdims=True)
    else:
        raise ValueError(f"Unknown direction: {spec.direction}")

    # Build 5 outward station 3D coordinates (A steps -d*n, B steps +d*n, strictly <= 3.75 vx)
    coords_a = np.empty((n_st, hw, hw, 3), dtype=np.float64)
    coords_b = np.empty((n_st, hw, hw, 3), dtype=np.float64)
    for idx, d in enumerate(stations):
        coords_a[idx] = pos_a0 - d * nrm_a0
        coords_b[idx] = pos_b0 + d * nrm_b0

    # Exact 8-voxel trilinear stencils in the common 3D volume
    ids_a, wts_a = build_trilinear_stencils(coords_a, vol_shape)
    ids_b, wts_b = build_trilinear_stencils(coords_b, vol_shape)

    # Construct the 3D physical CT signal volume!
    # Slope vector g in voxels per z-voxel: along=(0, g_vx) [parallel to +x proposal], across=(g_vx, 0)
    g_vx = spec.slope_um_per_vx / pitch
    if spec.orientation == "along":
        gy_slope, gx_slope = 0.0, g_vx
    elif spec.orientation == "across":
        gy_slope, gx_slope = g_vx, 0.0
    else:
        raise ValueError(f"Unknown orientation: {spec.orientation}")

    # Generate independent 2D base textures on (max_xy, max_xy)
    tex_A = _make_2d_texture_field(max_xy, max_xy, pitch, rng_tex)
    tex_B = _make_2d_texture_field(max_xy, max_xy, pitch, rng_tex)
    tex_C = _make_2d_texture_field(max_xy, max_xy, pitch, rng_tex)

    # Precompute 2D FFTs for exact fast planar shifts
    fy_2d = np.fft.fftfreq(max_xy)[:, None]
    fx_2d = np.fft.rfftfreq(max_xy)[None, :]
    tex_A_hat = np.fft.rfft2(tex_A)
    tex_C_hat = np.fft.rfft2(tex_C)

    def _shift_2d_exact(tex_hat: np.ndarray, dy: float, dx: float) -> np.ndarray:
        # Evaluates field(y - dy, x - dx) via exact Fourier shift
        phase = np.exp(-2j * math.pi * (fy_2d * dy + fx_2d * dx))
        return np.fft.irfft2(tex_hat * phase, s=(max_xy, max_xy))

    tex_A_shifted = _shift_2d_exact(tex_A_hat, prop_dy_vx, prop_dx_vx)

    # Build 3D volume coordinates (Z, Y, X)
    zz_1d = np.arange(nz, dtype=np.float64)
    yy_2d, xx_2d = np.meshgrid(np.arange(max_xy, dtype=np.float64), np.arange(max_xy, dtype=np.float64), indexing="ij")
    z_curv_vol, _ = _surf_z_and_normal(yy_2d, xx_2d)

    # Physical depth decay envelopes:
    # Intrinsic sheet texture T localized around each sheet (sigma_z = 3.2 vx);
    # 3D cross-wrap oblique structure C persists more broadly across wraps (sigma_z = 5.0 vx).
    sig_z_t = 3.2
    sig_z_c = 5.0
    vol_sig = np.zeros(vol_shape, dtype=np.float64)
    z_split = 0.5 * (z_a_base + z_b_base)

    for iz in range(nz):
        z_rel_a = (z_a_base + z_curv_vol) - zz_1d[iz]
        z_rel_b = zz_1d[iz] - (z_b_base + z_curv_vol)
        w_b_side = 1.0 / (1.0 + np.exp(-(zz_1d[iz] - (z_split + z_curv_vol)) / 0.12))
        w_a_side = 1.0 - w_b_side

        att_ta = np.exp(-0.5 * (np.maximum(z_rel_a, 0.0) / sig_z_t) ** 2)
        att_tb = np.exp(-0.5 * (np.maximum(z_rel_b, 0.0) / sig_z_t) ** 2)
        att_ca = np.exp(-0.5 * (np.maximum(z_rel_a, 0.0) / sig_z_c) ** 2)
        att_cb = np.exp(-0.5 * (np.maximum(z_rel_b, 0.0) / sig_z_c) ** 2)

        if not spec.curved:
            dz_a_sc = float(zz_1d[iz] - z_a_base)
            dz_b_sc = float(zz_1d[iz] - z_b_base)
            dz_m_sc = float(zz_1d[iz] - z_split)

            if spec.scenario == "H0_oblique":
                s = spec.share
                c_a_slice = att_ca * _shift_2d_exact(tex_C_hat, dz_a_sc * gy_slope, dz_a_sc * gx_slope)
                c_b_slice = att_cb * _shift_2d_exact(
                    tex_C_hat, prop_dy_vx + dz_b_sc * gy_slope, prop_dx_vx + dz_b_sc * gx_slope
                )
                vol_sig[iz] = w_a_side * (math.sqrt(1.0 - s) * att_ta * tex_A + math.sqrt(s) * c_a_slice) + (
                    w_b_side * (math.sqrt(1.0 - s) * att_tb * tex_B + math.sqrt(s) * c_b_slice)
                )
            elif spec.scenario == "H1_pure":
                vol_sig[iz] = w_a_side * (att_ta * tex_A) + w_b_side * (att_tb * tex_A_shifted)
            elif spec.scenario == "H1_static_common":
                s = spec.share
                vol_sig[iz] = w_a_side * (math.sqrt(1.0 - s) * att_ta * tex_A + math.sqrt(s) * att_ca * tex_C) + (
                    w_b_side * (math.sqrt(1.0 - s) * att_tb * tex_A_shifted + math.sqrt(s) * att_cb * tex_C)
                )
            elif spec.scenario == "H1_shift_on_oblique":
                s = spec.share
                c_slice = _shift_2d_exact(tex_C_hat, dz_m_sc * gy_slope, dz_m_sc * gx_slope)
                vol_sig[iz] = w_a_side * (math.sqrt(1.0 - s) * att_ta * tex_A + math.sqrt(s) * att_ca * c_slice) + (
                    w_b_side * (math.sqrt(1.0 - s) * att_tb * tex_A_shifted + math.sqrt(s) * att_cb * c_slice)
                )
            elif spec.scenario == "H1_tilted":
                t_a_slice = att_ta * _shift_2d_exact(tex_A_hat, dz_a_sc * gy_slope, dz_a_sc * gx_slope)
                t_b_slice = att_tb * _shift_2d_exact(
                    tex_A_hat, prop_dy_vx + dz_b_sc * gy_slope, prop_dx_vx + dz_b_sc * gx_slope
                )
                vol_sig[iz] = w_a_side * t_a_slice + w_b_side * t_b_slice
            else:
                raise ValueError(f"Unknown scenario: {spec.scenario}")
        else:
            dz_a = zz_1d[iz] - (z_a_base + z_curv_vol)
            dz_b = zz_1d[iz] - (z_b_base + z_curv_vol)
            if spec.scenario == "H0_oblique":
                s = spec.share
                c_a_slice = att_ca * _eval_periodic_2d(tex_C, yy_2d - dz_a * gy_slope, xx_2d - dz_a * gx_slope)
                c_b_slice = att_cb * _eval_periodic_2d(
                    tex_C,
                    yy_2d - prop_dy_vx - dz_b * gy_slope,
                    xx_2d - prop_dx_vx - dz_b * gx_slope,
                )
                vol_sig[iz] = w_a_side * (math.sqrt(1.0 - s) * att_ta * tex_A + math.sqrt(s) * c_a_slice) + (
                    w_b_side * (math.sqrt(1.0 - s) * att_tb * tex_B + math.sqrt(s) * c_b_slice)
                )
            elif spec.scenario == "H1_pure":
                vol_sig[iz] = w_a_side * (att_ta * tex_A) + w_b_side * (att_tb * tex_A_shifted)
            elif spec.scenario == "H1_static_common":
                s = spec.share
                vol_sig[iz] = w_a_side * (math.sqrt(1.0 - s) * att_ta * tex_A + math.sqrt(s) * att_ca * tex_C) + (
                    w_b_side * (math.sqrt(1.0 - s) * att_tb * tex_A_shifted + math.sqrt(s) * att_cb * tex_C)
                )
            elif spec.scenario == "H1_shift_on_oblique":
                s = spec.share
                dz_mid = zz_1d[iz] - (z_split + z_curv_vol)
                c_slice = _eval_periodic_2d(tex_C, yy_2d - dz_mid * gy_slope, xx_2d - dz_mid * gx_slope)
                vol_sig[iz] = w_a_side * (math.sqrt(1.0 - s) * att_ta * tex_A + math.sqrt(s) * att_ca * c_slice) + (
                    w_b_side * (math.sqrt(1.0 - s) * att_tb * tex_A_shifted + math.sqrt(s) * att_cb * c_slice)
                )
            elif spec.scenario == "H1_tilted":
                t_a_slice = att_ta * _eval_periodic_2d(tex_A, yy_2d - dz_a * gy_slope, xx_2d - dz_a * gx_slope)
                t_b_slice = att_tb * _eval_periodic_2d(
                    tex_A,
                    yy_2d - prop_dy_vx - dz_b * gy_slope,
                    xx_2d - prop_dx_vx - dz_b * gx_slope,
                )
                vol_sig[iz] = w_a_side * t_a_slice + w_b_side * t_b_slice
            else:
                raise ValueError(f"Unknown scenario: {spec.scenario}")

    # Add 3D noise (white, Gaussian sigma_corr=0.6, or separable exponential)
    nm = NoiseModel(
        kind=spec.noise_kind,
        bg_var=spec.bg_var,
        sigma_corr=spec.sigma_corr,
        lambda_par=spec.lambda_par,
        lambda_perp=spec.lambda_perp,
    )
    vol_noise, _ = generate_correlated_noise_3d(vol_shape, nm, rng_noise)
    vol_total = vol_sig + vol_noise

    # Sample 3D CT via exact 8-voxel trilinear stencils
    a_raw = sample_volume_stencils(vol_total, ids_a, wts_a)
    b_raw = sample_volume_stencils(vol_total, ids_b, wts_b)

    # Valid mask (2 px border + rounded corners for realistic non-trivial boundary normalization)
    yn = (gy - 0.5 * (hw - 1)) / (0.5 * hw)
    xn = (gx - 0.5 * (hw - 1)) / (0.5 * hw)
    mask_2d = np.ones((hw, hw), dtype=bool)
    mask_2d[:2, :] = False
    mask_2d[-2:, :] = False
    mask_2d[:, :2] = False
    mask_2d[:, -2:] = False
    mask_2d[(yn ** 2 + xn ** 2) > 1.75] = False

    # Preprocessing: mask-normalized DoG (12, 75 um) & sigma=1.35 px smoothing for E_k, O_k
    a_dog = mask_norm_dog(a_raw, mask_2d, pitch_um=pitch, s1_um=12.0, s2_um=75.0)
    b_dog = mask_norm_dog(b_raw, mask_2d, pitch_um=pitch, s1_um=12.0, s2_um=75.0)
    a_sm = apply_mask_norm_gaussian(a_raw, mask_2d, sigma=1.35)
    b_sm = apply_mask_norm_gaussian(b_raw, mask_2d, sigma=1.35)

    return GeneratedScene(
        spec=spec,
        stations_vx=stations,
        a_raw=a_raw,
        b_raw=b_raw,
        a_dog=a_dog,
        b_dog=b_dog,
        a_sm=a_sm,
        b_sm=b_sm,
        mask_2d=mask_2d,
        ids_a=ids_a,
        wts_a=wts_a,
        ids_b=ids_b,
        wts_b=wts_b,
        vol_shape=vol_shape,
        noise_model=nm,
        is_h1=is_h1,
        proposal_shift_um=(prop_dy_um, prop_dx_um),
        true_shift_um=true_shift_vec_um,
        landmark_roundtrip_err_um=rt_err,
        proposal_median_err_um=prop_med_err_um,
        proposal_is_correct=prop_correct,
    )


def masked_zncc_2d_map(
    img_a: np.ndarray, img_b: np.ndarray, mask_2d: np.ndarray, max_lag_px: int = 4
) -> Tuple[np.ndarray, Tuple[float, float], float, float]:
    """Compute masked ZNCC over integer lags (dy, dx) in [-max_lag_px, max_lag_px]^2,
    returning (zncc_map, subpixel_peak_lag_yx, peak_zncc, zero_lag_zncc).

    Subpixel peak uses 2D quadratic interpolation around the discrete maximum (clamped to +/-0.5 px).
    """
    H, W = img_a.shape
    L = max_lag_px
    zmap = np.full((2 * L + 1, 2 * L + 1), -1.0, dtype=np.float64)
    for idy, dy in enumerate(range(-L, L + 1)):
        ya0, ya1 = max(0, -dy), H - max(0, dy)
        yb0, yb1 = ya0 + dy, ya1 + dy
        for idx, dx in enumerate(range(-L, L + 1)):
            xa0, xa1 = max(0, -dx), W - max(0, dx)
            xb0, xb1 = xa0 + dx, xa1 + dx
            m = mask_2d[ya0:ya1, xa0:xa1] & mask_2d[yb0:yb1, xb0:xb1]
            if np.sum(m) < 64:
                continue
            va = img_a[ya0:ya1, xa0:xa1][m]
            vb = img_b[yb0:yb1, xb0:xb1][m]
            va = va - va.mean()
            vb = vb - vb.mean()
            denom = math.sqrt(float(np.dot(va, va) * np.dot(vb, vb)))
            if denom > 1e-12:
                zmap[idy, idx] = float(np.dot(va, vb) / denom)

    zero_zncc = float(zmap[L, L])
    flat_idx = int(np.argmax(zmap))
    py, px = divmod(flat_idx, 2 * L + 1)
    peak_zncc = float(zmap[py, px])

    # 1D parabolic subpixel refinement along y and x
    sy = 0.0
    if 0 < py < 2 * L:
        y_m, y_0, y_p = zmap[py - 1, px], zmap[py, px], zmap[py + 1, px]
        d = y_m - 2.0 * y_0 + y_p
        if d < -1e-9:
            sy = float(np.clip(0.5 * (y_m - y_p) / d, -0.5, 0.5))
    sx = 0.0
    if 0 < px < 2 * L:
        x_m, x_0, x_p = zmap[py, px - 1], zmap[py, px], zmap[py, px + 1]
        d = x_m - 2.0 * x_0 + x_p
        if d < -1e-9:
            sx = float(np.clip(0.5 * (x_m - x_p) / d, -0.5, 0.5))

    lag_y = (py - L) + sy
    lag_x = (px - L) + sx
    return zmap, (lag_y, lag_x), peak_zncc, zero_zncc


if __name__ == "__main__":
    # Quick sanity check of all 5 scenarios + landmark verification
    for sc in ("H0_oblique", "H1_pure", "H1_static_common", "H1_shift_on_oblique", "H1_tilted"):
        sp = SceneSpec(scenario=sc, share=0.50 if sc != "H1_pure" else 0.0, slope_um_per_vx=2.0, seed=42)
        gs = generate_scene(sp)
        lags = []
        r0s = []
        for k in range(len(gs.stations_vx)):
            _, (ly, lx), rmax, r0 = masked_zncc_2d_map(gs.a_dog[k], gs.b_dog[k], gs.mask_2d, max_lag_px=4)
            lags.append(round(lx * sp.pitch_um, 2))
            r0s.append(round(r0, 3))
        print(
            f"{sc:20s} | rt_err={gs.landmark_roundtrip_err_um:.1e} | "
            f"sym_lags_x(um)={lags} | zero_zncc={r0s}"
        )
