"""Core observation model, synthetic scene generator, exact footprint tracing,
and masked rigid/constrained-affine search engine for single-CT correspondence verification.

All inference-facing routines are strictly non-oracle: they accept only the single
local CT volume, pitch, curved grid coordinates, masks, known interpolation weights,
observable landmarks, and frozen proposal.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage, optimize, sparse

TOLERANCE_UM = 25.0
MIN_JOINT_CENTERS = 64
DOG_SIGMA1_UM = 12.0
DOG_SIGMA2_UM = 75.0
PITCHES_UM = (8.640, 9.362)


# ---------------------------------------------------------------------------
# 1. Exact Trilinear Interpolation Weights & Hash Verification
# ---------------------------------------------------------------------------

def build_trilinear_weights(
    coords_zyx: np.ndarray,
    mask: np.ndarray,
    vol_shape: Tuple[int, int, int],
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """Build exact sparse trilinear interpolation weight matrix W (N_grid x N_vox).

    Parameters
    ----------
    coords_zyx : (H, W, 3) float64
        Continuous voxel coordinates (z, y, x) for each grid sample.
    mask : (H, W) bool
        Validity mask. Missing samples (mask == False) produce all-zero rows
        and stay strictly missing (never zero-imputed).
    vol_shape : (Nz, Ny, Nx)
        Shape of the 3D CT volume.

    Returns
    -------
    W : csr_matrix of shape (H*W, Nz*Ny*Nx)
    eff_mask : (H, W) bool
        Input mask intersected with strict in-bounds stencil support.
    """
    nz, ny, nx = vol_shape
    h, w, _ = coords_zyx.shape
    n_grid = h * w
    n_vox = nz * ny * nx

    pts = coords_zyx.reshape(-1, 3)
    valid = mask.reshape(-1).astype(bool).copy()
    valid &= np.all(np.isfinite(pts), axis=1)
    valid &= (pts[:, 0] >= 0.0) & (pts[:, 0] <= nz - 1.0)
    valid &= (pts[:, 1] >= 0.0) & (pts[:, 1] <= ny - 1.0)
    valid &= (pts[:, 2] >= 0.0) & (pts[:, 2] <= nx - 1.0)

    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return sparse.csr_matrix((n_grid, n_vox), dtype=np.float64), valid.reshape(h, w)

    p = pts[idx]
    z0 = np.floor(p[:, 0]).astype(np.int64)
    y0 = np.floor(p[:, 1]).astype(np.int64)
    x0 = np.floor(p[:, 2]).astype(np.int64)

    # Clamp upper boundary points (exact integer nz-1) cleanly
    z0 = np.minimum(z0, nz - 2)
    y0 = np.minimum(y0, ny - 2)
    x0 = np.minimum(x0, nx - 2)

    dz = p[:, 0] - z0
    dy = p[:, 1] - y0
    dx = p[:, 2] - x0

    rows = []
    cols = []
    vals = []
    stride_z = ny * nx
    stride_y = nx

    for oz in (0, 1):
        wz = dz if oz else (1.0 - dz)
        zz = z0 + oz
        for oy in (0, 1):
            wy = dy if oy else (1.0 - dy)
            yy = y0 + oy
            for ox in (0, 1):
                wx = dx if ox else (1.0 - dx)
                xx = x0 + ox
                wt = wz * wy * wx
                nz_sel = wt > 1e-15
                if np.any(nz_sel):
                    rows.append(idx[nz_sel])
                    cols.append(zz[nz_sel] * stride_z + yy[nz_sel] * stride_y + xx[nz_sel])
                    vals.append(wt[nz_sel])

    W = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_grid, n_vox),
        dtype=np.float64,
    )
    W.sum_duplicates()
    return W, valid.reshape(h, w)


def sample_volume_with_weights(
    V: np.ndarray,
    W: sparse.csr_matrix,
    mask: np.ndarray,
) -> np.ndarray:
    """Apply known interpolation weights W to volume V, strictly preserving NaN on missing pixels."""
    flat = W.dot(V.ravel())
    out = flat.reshape(mask.shape)
    out = np.where(mask, out, np.nan)
    return out


def compute_geometry_hash(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    landmarks_rc: np.ndarray,
    proposal_params: np.ndarray,
    pitch_um: float,
) -> str:
    """Deterministic SHA-256 hash of geometry, masks, landmarks, frozen proposal, and pitch."""
    h = hashlib.sha256()
    for arr in (
        np.ascontiguousarray(coords_a, dtype=np.float64),
        np.ascontiguousarray(coords_b, dtype=np.float64),
        np.ascontiguousarray(mask_a, dtype=np.uint8),
        np.ascontiguousarray(mask_b, dtype=np.uint8),
        np.ascontiguousarray(landmarks_rc, dtype=np.float64),
        np.ascontiguousarray(proposal_params, dtype=np.float64),
        np.array([pitch_um], dtype=np.float64),
    ):
        h.update(arr.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 2. Masked Filtering, Exact Footprint Tracing & Effective Rank
# ---------------------------------------------------------------------------

def masked_gaussian_2d(img: np.ndarray, mask: np.ndarray, sigma_px: float) -> np.ndarray:
    """Normalized Gaussian convolution strictly respecting missing pixels (no zero imputation)."""
    m = mask.astype(bool) & np.isfinite(img)
    if not np.any(m):
        return np.full_like(img, np.nan, dtype=np.float64)
    if sigma_px <= 1e-9:
        return np.where(m, img, np.nan)
    vals = np.where(m, img, 0.0)
    mf = m.astype(np.float64)
    num = ndimage.gaussian_filter(vals, sigma=sigma_px, mode="constant", cval=0.0, truncate=3.5)
    den = ndimage.gaussian_filter(mf, sigma=sigma_px, mode="constant", cval=0.0, truncate=3.5)
    out = np.full_like(img, np.nan, dtype=np.float64)
    good = m & (den > 1e-8)
    out[good] = num[good] / den[good]
    return out


def masked_dog_2d(
    img: np.ndarray,
    mask: np.ndarray,
    pitch_um: float,
    sigma1_um: float = DOG_SIGMA1_UM,
    sigma2_um: float = DOG_SIGMA2_UM,
) -> np.ndarray:
    """Masked Difference of Gaussians at (12, 75) um. Missing data stays NaN."""
    s1 = sigma1_um / pitch_um
    s2 = sigma2_um / pitch_um
    g1 = masked_gaussian_2d(img, mask, s1)
    g2 = masked_gaussian_2d(img, mask, s2)
    out = g1 - g2
    out = np.where(mask & np.isfinite(g1) & np.isfinite(g2), out, np.nan)
    return out


def _gaussian_1d_matrix(n: int, sigma: float, truncate: float = 3.5) -> np.ndarray:
    """1D Gaussian convolution matrix (mode='constant', cval=0.0) matching scipy.ndimage."""
    if sigma <= 1e-9:
        return np.eye(n, dtype=np.float64)
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        j0 = max(0, i - radius)
        j1 = min(n, i + radius + 1)
        k0 = j0 - (i - radius)
        k1 = k0 + (j1 - j0)
        M[i, j0:j1] = k[k0:k1]
    return M


def build_masked_dog_operator(
    mask: np.ndarray,
    pitch_um: float,
    sigma1_um: float = DOG_SIGMA1_UM,
    sigma2_um: float = DOG_SIGMA2_UM,
) -> np.ndarray:
    """Build exact signed linear operator F (N_grid x N_grid) for masked DoG.

    For any masked vector y (with 0 on missing entries), (F @ y).reshape(H, W)
    matches masked_dog_2d(y, mask) to machine precision on valid pixels and is 0 on missing pixels.
    """
    h, w = mask.shape
    m_flat = mask.reshape(-1).astype(np.float64)
    n = h * w
    if m_flat.sum() == 0:
        return np.zeros((n, n), dtype=np.float64)

    def _norm_gauss_op(sigma_px: float) -> np.ndarray:
        gh = _gaussian_1d_matrix(h, sigma_px, truncate=3.5)
        gw = _gaussian_1d_matrix(w, sigma_px, truncate=3.5)
        G = np.kron(gh, gw)  # (h*w, h*w)
        Gm = G * m_flat[None, :]
        den = Gm.sum(axis=1)
        inv_den = np.where((m_flat > 0.5) & (den > 1e-8), 1.0 / np.maximum(den, 1e-12), 0.0)
        return Gm * inv_den[:, None]

    F = _norm_gauss_op(sigma1_um / pitch_um) - _norm_gauss_op(sigma2_um / pitch_um)
    F[m_flat < 0.5, :] = 0.0
    return F


def trace_footprint_and_rank(
    W_a: sparse.csr_matrix,
    W_b: sparse.csr_matrix,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    pitch_um: float,
    Z_a_dog: Optional[np.ndarray] = None,
    Z_b_dog: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Trace exact raw and full DoG-filtered voxel footprints, shared-voxel coupling,
    and effective spatial rank on surviving joint support.
    """
    n_grid = mask_a.size
    va = np.asarray(W_a.sum(axis=0)).ravel() > 1e-12
    vb = np.asarray(W_b.sum(axis=0)).ravel() > 1e-12
    v_shared = va & vb

    # Raw shared-voxel pixel fractions
    pix_shares_a = np.asarray(W_a[:, v_shared].sum(axis=1)).ravel() > 1e-12 if np.any(v_shared) else np.zeros(n_grid, dtype=bool)
    pix_shares_b = np.asarray(W_b[:, v_shared].sum(axis=1)).ravel() > 1e-12 if np.any(v_shared) else np.zeros(n_grid, dtype=bool)
    ma_flat = mask_a.reshape(-1)
    mb_flat = mask_b.reshape(-1)
    joint_flat = ma_flat & mb_flat

    # Exact raw Gram overlap at zero lag (under white voxel noise)
    G_raw_ab = (W_a @ W_b.T).toarray()
    G_raw_aa = np.asarray(W_a.multiply(W_a).sum(axis=1)).ravel()
    G_raw_bb = np.asarray(W_b.multiply(W_b).sum(axis=1)).ravel()
    diag_raw = np.diag(G_raw_ab)
    denom_raw = np.sqrt(np.maximum(G_raw_aa * G_raw_bb, 1e-15))
    raw_white_corr = float(np.mean(diag_raw[joint_flat] / denom_raw[joint_flat])) if np.any(joint_flat) else 0.0

    # Exact full signed DoG footprint Gram matrix: L_A L_B^T = F_A (W_A W_B^T) F_B^T
    F_a = build_masked_dog_operator(mask_a, pitch_um)
    F_b = build_masked_dog_operator(mask_b, pitch_um)
    G_aa_raw = (W_a @ W_a.T).toarray()
    G_bb_raw = (W_b @ W_b.T).toarray()

    K_aa = F_a @ G_aa_raw @ F_a.T
    K_bb = F_b @ G_bb_raw @ F_b.T
    K_ab = F_a @ G_raw_ab @ F_b.T

    # Participation-ratio effective rank of the filtered operator covariance on joint mask
    idx_j = np.flatnonzero(joint_flat)
    if idx_j.size >= 4:
        Kaa_j = K_aa[np.ix_(idx_j, idx_j)]
        Kbb_j = K_bb[np.ix_(idx_j, idx_j)]
        tr_a = float(np.trace(Kaa_j))
        tr_a2 = float(np.sum(Kaa_j * Kaa_j))
        eff_rank_a = (tr_a * tr_a / tr_a2) if tr_a2 > 1e-15 else 0.0

        tr_b = float(np.trace(Kbb_j))
        tr_b2 = float(np.sum(Kbb_j * Kbb_j))
        eff_rank_b = (tr_b * tr_b / tr_b2) if tr_b2 > 1e-15 else 0.0

        # Exact predicted white-noise ZNCC at lag 0 through the full signed DoG filter
        # Using centered projections on the joint mask
        H_c = np.eye(idx_j.size) - np.ones((idx_j.size, idx_j.size)) / idx_j.size
        c_ab = float(np.trace(H_c @ K_ab[np.ix_(idx_j, idx_j)]))
        c_aa = float(np.trace(H_c @ Kaa_j))
        c_bb = float(np.trace(H_c @ Kbb_j))
        dog_white_corr = c_ab / math.sqrt(max(c_aa * c_bb, 1e-15))
    else:
        eff_rank_a = 0.0
        eff_rank_b = 0.0
        dog_white_corr = 0.0

    # Empirical effective rank from observed DoG fields (accounts for texture autocorrelation)
    emp_rank = min(eff_rank_a, eff_rank_b)
    if Z_a_dog is not None and Z_b_dog is not None and idx_j.size >= 16:
        emp_rank_obs = estimate_empirical_effective_rank(Z_a_dog, Z_b_dog, mask_a & mask_b)
        emp_rank = min(emp_rank, emp_rank_obs)

    # Full DoG voxel footprint count (all voxels reachable via nonzero F_a W_a)
    L_a_nonzero = (np.abs(F_a) @ (W_a != 0).astype(np.float64)) > 1e-10
    L_b_nonzero = (np.abs(F_b) @ (W_b != 0).astype(np.float64)) > 1e-10
    va_dog = np.asarray(L_a_nonzero.sum(axis=0)).ravel() > 0
    vb_dog = np.asarray(L_b_nonzero.sum(axis=0)).ravel() > 0

    return {
        "n_joint_zero_lag": int(joint_flat.sum()),
        "n_vox_raw_a": int(va.sum()),
        "n_vox_raw_b": int(vb.sum()),
        "n_vox_raw_shared": int(v_shared.sum()),
        "n_vox_dog_a": int(va_dog.sum()),
        "n_vox_dog_b": int(vb_dog.sum()),
        "n_vox_dog_shared": int((va_dog & vb_dog).sum()),
        "frac_pix_shared_a": float(pix_shares_a[ma_flat].mean()) if np.any(ma_flat) else 0.0,
        "frac_pix_shared_b": float(pix_shares_b[mb_flat].mean()) if np.any(mb_flat) else 0.0,
        "raw_white_corr_zero_lag": float(raw_white_corr),
        "dog_white_corr_zero_lag": float(dog_white_corr),
        "operator_eff_rank": float(min(eff_rank_a, eff_rank_b)),
        "empirical_eff_rank": float(emp_rank),
    }


def estimate_empirical_effective_rank(
    Z_a: np.ndarray,
    Z_b: np.ndarray,
    joint_mask: np.ndarray,
    max_lag: int = 8,
) -> float:
    """Clifford-Richardson / Bartlett spatial effective sample size on masked 2D grids.

    Estimates N_eff = N / (1 + sum_{lag != 0} rho_a(lag) * rho_b(lag)), bounded to [1, N].
    """
    m = joint_mask & np.isfinite(Z_a) & np.isfinite(Z_b)
    n = int(m.sum())
    if n < 16:
        return float(max(1, n))
    a = np.where(m, Z_a - np.mean(Z_a[m]), 0.0)
    b = np.where(m, Z_b - np.mean(Z_b[m]), 0.0)
    va = float(np.sum(a * a))
    vb = float(np.sum(b * b))
    if va <= 1e-15 or vb <= 1e-15:
        return 1.0

    h, w = m.shape
    sum_prod = 0.0
    for dr in range(-max_lag, max_lag + 1):
        for dc in range(-max_lag, max_lag + 1):
            if dr == 0 and dc == 0:
                continue
            r0a, r1a = max(0, dr), min(h, h + dr)
            c0a, c1a = max(0, dc), min(w, w + dc)
            r0b, r1b = max(0, -dr), min(h, h - dr)
            c0b, c1b = max(0, -dc), min(w, w - dc)
            mm = m[r0a:r1a, c0a:c1a] & m[r0b:r1b, c0b:c1b]
            cnt = int(mm.sum())
            if cnt < 16:
                continue
            # Taper by overlap fraction (Bartlett/Clifford)
            ra = float(np.sum(a[r0a:r1a, c0a:c1a] * a[r0b:r1b, c0b:c1b])) / va
            rb = float(np.sum(b[r0a:r1a, c0a:c1a] * b[r0b:r1b, c0b:c1b])) / vb
            w_taper = max(0.0, 1.0 - math.hypot(dr, dc) / (max_lag + 1.0))
            sum_prod += w_taper * (cnt / n) * ra * rb

    denom = max(1.0, 1.0 + sum_prod)
    return float(np.clip(n / denom, 1.0, float(n)))


# ---------------------------------------------------------------------------
# 3. Missing-Data-Safe Warping, Masked ZNCC & Rigid / Constrained Affine Search
# ---------------------------------------------------------------------------

def apply_affine_params_to_points(
    rc_pts: np.ndarray,
    center_rc: Tuple[float, float],
    params: np.ndarray,
) -> np.ndarray:
    """Apply 6-parameter transform [tr, tc, theta_rad, log_sx, log_sy, shear] around center_rc.

    Maps coordinates in grid A frame to coordinates in grid B frame.
    """
    tr, tc, theta, lsx, lsy, shear = params
    cy, cx = center_rc
    dy = rc_pts[..., 0] - cy
    dx = rc_pts[..., 1] - cx

    sx = math.exp(lsx)
    sy = math.exp(lsy)
    # Apply scale + shear, then rotation, then translation
    x1 = sx * dx + shear * dy
    y1 = sy * dy
    ct = math.cos(theta)
    st = math.sin(theta)
    x2 = ct * x1 - st * y1
    y2 = st * x1 + ct * y1

    out = np.empty_like(rc_pts, dtype=np.float64)
    out[..., 0] = cy + y2 + tr
    out[..., 1] = cx + x2 + tc
    return out


def median_landmark_error_um(
    params: np.ndarray,
    landmarks_rc: np.ndarray,
    center_rc: Tuple[float, float],
    pitch_um: float,
    proposal_params: Optional[np.ndarray] = None,
) -> float:
    """Median Euclidean displacement error (in um) on fixed observable landmarks vs frozen proposal."""
    p_cand = apply_affine_params_to_points(landmarks_rc, center_rc, params)
    if proposal_params is None:
        p_prop = landmarks_rc
    else:
        p_prop = apply_affine_params_to_points(landmarks_rc, center_rc, proposal_params)
    dists_px = np.linalg.norm(p_cand - p_prop, axis=-1)
    return float(np.median(dists_px) * pitch_um)


def warp_masked_bilinear(
    img: np.ndarray,
    mask: np.ndarray,
    rr: np.ndarray,
    cc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strict bilinear warp: output is valid ONLY where all 4 surrounding grid corners are valid.

    Missing data stays strictly missing (NaN), never zero-imputed or bled across mask boundaries.
    """
    h, w = img.shape
    m = mask & np.isfinite(img)
    r0 = np.floor(rr).astype(np.int64)
    c0 = np.floor(cc).astype(np.int64)
    dr = rr - r0
    dc = cc - c0

    # Exact integer boundary handling
    r1 = np.where((r0 == h - 1) & (dr == 0.0), h - 1, r0 + 1)
    c1 = np.where((c0 == w - 1) & (dc == 0.0), w - 1, c0 + 1)

    inb = (r0 >= 0) & (r1 < h) & (c0 >= 0) & (c1 < w)
    r0c = np.clip(r0, 0, h - 1)
    r1c = np.clip(r1, 0, h - 1)
    c0c = np.clip(c0, 0, w - 1)
    c1c = np.clip(c1, 0, w - 1)

    valid = (
        inb
        & m[r0c, c0c]
        & m[r0c, c1c]
        & m[r1c, c0c]
        & m[r1c, c1c]
    )

    safe_img = np.where(m, img, 0.0)
    w00 = (1.0 - dr) * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w10 = dr * (1.0 - dc)
    w11 = dr * dc

    val = (
        w00 * safe_img[r0c, c0c]
        + w01 * safe_img[r0c, c1c]
        + w10 * safe_img[r1c, c0c]
        + w11 * safe_img[r1c, c1c]
    )
    out = np.where(valid, val, np.nan)
    return out, valid


def masked_zncc(
    Za: np.ndarray,
    Zb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    min_centers: int = MIN_JOINT_CENTERS,
) -> Tuple[float, int]:
    """Masked zero-mean normalized cross-correlation on identical surviving mask S = mask_a & mask_b."""
    S = mask_a & mask_b & np.isfinite(Za) & np.isfinite(Zb)
    n = int(S.sum())
    if n < min_centers:
        return np.nan, n
    a = Za[S]
    b = Zb[S]
    a = a - a.mean()
    b = b - b.mean()
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    if na <= 1e-18 or nb <= 1e-18:
        return np.nan, n
    return float(np.dot(a, b) / math.sqrt(na * nb)), n


def evaluate_transform_zncc(
    Za: np.ndarray,
    Zb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    params: np.ndarray,
    grid_rc: np.ndarray,
    center_rc: Tuple[float, float],
    min_centers: int = MIN_JOINT_CENTERS,
) -> Tuple[float, int]:
    """Evaluate original filtered values (Za, Zb) on identical surviving masks under transform params."""
    warped_rc = apply_affine_params_to_points(grid_rc, center_rc, params)
    Zb_w, mb_w = warp_masked_bilinear(Zb, mask_b, warped_rc[..., 0], warped_rc[..., 1])
    return masked_zncc(Za, Zb_w, mask_a, mb_w, min_centers=min_centers)


def quadratic_peak_2d(score_grid: np.ndarray, r_idx: int, c_idx: int) -> Tuple[float, float]:
    """Sub-pixel 2D quadratic peak interpolation on a 3x3 valid stencil around (r_idx, c_idx)."""
    nr, nc = score_grid.shape
    if r_idx <= 0 or r_idx >= nr - 1 or c_idx <= 0 or c_idx >= nc - 1:
        return 0.0, 0.0
    patch = score_grid[r_idx - 1 : r_idx + 2, c_idx - 1 : c_idx + 2]
    if not np.all(np.isfinite(patch)):
        return 0.0, 0.0
    # Fit q(dr, dc) = c0 + gr*dr + gc*dc + 0.5*hrr*dr^2 + hrc*dr*dc + 0.5*hcc*dc^2
    # Finite-difference formulas on {-1, 0, +1}^2
    gr = 0.5 * (patch[2, 1] - patch[0, 1])
    gc = 0.5 * (patch[1, 2] - patch[1, 0])
    hrr = patch[2, 1] - 2.0 * patch[1, 1] + patch[0, 1]
    hcc = patch[1, 2] - 2.0 * patch[1, 1] + patch[1, 0]
    hrc = 0.25 * (patch[2, 2] - patch[2, 0] - patch[0, 2] + patch[0, 0])

    # Require strict local maximum (negative definite Hessian)
    det = hrr * hcc - hrc * hrc
    if hrr >= -1e-12 or det <= 1e-12:
        return 0.0, 0.0
    dr = -(hcc * gr - hrc * gc) / det
    dc = -(-hrc * gr + hrr * gc) / det
    dr = float(np.clip(dr, -0.5, 0.5))
    dc = float(np.clip(dc, -0.5, 0.5))
    return dr, dc


def mean_paired_3d_distance(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    params: np.ndarray,
    grid_rc: np.ndarray,
    center_rc: Tuple[float, float],
) -> float:
    """Compute median 3D Euclidean distance (in voxels) between paired samples under transform params."""
    warped_rc = apply_affine_params_to_points(grid_rc, center_rc, params)
    # Bilinearly interpolate each 3D coordinate channel strictly on valid corners
    valid = mask_a.copy()
    cb_w = np.empty_like(coords_a)
    for k in range(3):
        ch, v = warp_masked_bilinear(coords_b[..., k], mask_b, warped_rc[..., 0], warped_rc[..., 1])
        cb_w[..., k] = ch
        valid &= v
    if valid.sum() < MIN_JOINT_CENTERS:
        return 0.0
    dists = np.linalg.norm(coords_a[valid] - cb_w[valid], axis=-1)
    return float(np.median(dists))


@dataclass
class SearchResult:
    near_score: float
    near_params: np.ndarray
    near_err_um: float
    near_n_surv: int
    near_model: str
    disp_score: float
    disp_params: np.ndarray
    disp_err_um: float
    disp_n_surv: int
    disp_model: str
    disp_3d_sep_vox: float
    best_score: float
    best_params: np.ndarray
    best_err_um: float
    best_n_surv: int
    best_model: str
    support_min: int
    support_max: int


def run_rigid_and_affine_search(
    Za: np.ndarray,
    Zb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    landmarks_rc: np.ndarray,
    pitch_um: float,
    coords_a: Optional[np.ndarray] = None,
    coords_b: Optional[np.ndarray] = None,
    max_shift_px: int = 7,
    min_centers: int = MIN_JOINT_CENTERS,
    tolerance_um: float = TOLERANCE_UM,
    disp_min_3d_sep_vox: float = 0.0,
    do_affine: bool = True,
) -> SearchResult:
    """Full search around frozen proposal T0=Id:
      1. Discrete 2D translation scan (tracking support |S(T)| at every lag)
      2. 2D quadratic sub-pixel peak refinement
      3. Rigid search (translation + rotation) around top candidates
      4. Constrained affine search (bounded scale, shear, rotation, shift)
    Tracks best proposal-consistent (<= tolerance_um) and best displaced (> tolerance_um)
    separately, comparing original filtered values on identical surviving masks.
    """
    h, w = Za.shape
    center_rc = ((h - 1) / 2.0, (w - 1) / 2.0)
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    grid_rc = np.stack([rr, cc], axis=-1)

    shifts = np.arange(-max_shift_px, max_shift_px + 1, dtype=np.int64)
    ns = shifts.size
    score_grid = np.full((ns, ns), np.nan, dtype=np.float64)
    supp_grid = np.zeros((ns, ns), dtype=np.int64)

    ma = mask_a & np.isfinite(Za)
    mb = mask_b & np.isfinite(Zb)

    # 1. Fast exact integer-shift scan (identical surviving masks at every lag)
    for ir, dr in enumerate(shifts):
        r0a, r1a = max(0, -dr), min(h, h - dr)
        r0b, r1b = max(0, dr), min(h, h + dr)
        if r1a <= r0a:
            continue
        for ic, dc in enumerate(shifts):
            c0a, c1a = max(0, -dc), min(w, w - dc)
            c0b, c1b = max(0, dc), min(w, w + dc)
            if c1a <= c0a:
                continue
            S = ma[r0a:r1a, c0a:c1a] & mb[r0b:r1b, c0b:c1b]
            cnt = int(S.sum())
            supp_grid[ir, ic] = cnt
            if cnt < min_centers:
                continue
            a = Za[r0a:r1a, c0a:c1a][S]
            b = Zb[r0b:r1b, c0b:c1b][S]
            a = a - a.mean()
            b = b - b.mean()
            na = float(np.dot(a, a))
            nb = float(np.dot(b, b))
            if na > 1e-18 and nb > 1e-18:
                score_grid[ir, ic] = float(np.dot(a, b) / math.sqrt(na * nb))

    valid_supp = supp_grid[supp_grid >= min_centers]
    support_min = int(valid_supp.min()) if valid_supp.size > 0 else 0
    support_max = int(valid_supp.max()) if valid_supp.size > 0 else 0

    def _empty_result() -> SearchResult:
        z6 = np.zeros(6, dtype=np.float64)
        return SearchResult(
            near_score=np.nan, near_params=z6.copy(), near_err_um=np.nan, near_n_surv=0, near_model="none",
            disp_score=np.nan, disp_params=z6.copy(), disp_err_um=np.nan, disp_n_surv=0, disp_model="none",
            disp_3d_sep_vox=0.0,
            best_score=np.nan, best_params=z6.copy(), best_err_um=np.nan, best_n_surv=0, best_model="none",
            support_min=support_min, support_max=support_max,
        )

    if not np.any(np.isfinite(score_grid)):
        return _empty_result()

    # Classify discrete grid cells into near vs displaced
    shift_dist_um = np.hypot(shifts[:, None], shifts[None, :]) * pitch_um
    near_mask_grid = (shift_dist_um <= tolerance_um) & np.isfinite(score_grid)
    disp_mask_grid = (shift_dist_um > tolerance_um) & np.isfinite(score_grid)

    candidates: List[Tuple[np.ndarray, str]] = []
    # Always include exact zero shift
    candidates.append((np.zeros(6, dtype=np.float64), "init_zero"))

    # Top discrete peaks in near zone + quadratic refinement
    if np.any(near_mask_grid):
        masked_near = np.where(near_mask_grid, score_grid, -np.inf)
        flat_top = np.argsort(masked_near.ravel())[::-1][:2]
        for fi in flat_top:
            if not np.isfinite(masked_near.ravel()[fi]):
                break
            ir, ic = divmod(int(fi), ns)
            dr_q, dc_q = quadratic_peak_2d(score_grid, ir, ic)
            candidates.append((np.array([shifts[ir] + dr_q, shifts[ic] + dc_q, 0.0, 0.0, 0.0, 0.0]), "quad"))

    # Top discrete peaks in displaced zone + quadratic refinement
    if np.any(disp_mask_grid):
        masked_disp = np.where(disp_mask_grid, score_grid, -np.inf)
        flat_top = np.argsort(masked_disp.ravel())[::-1][:2]
        for fi in flat_top:
            if not np.isfinite(masked_disp.ravel()[fi]):
                break
            ir, ic = divmod(int(fi), ns)
            dr_q, dc_q = quadratic_peak_2d(score_grid, ir, ic)
            candidates.append((np.array([shifts[ir] + dr_q, shifts[ic] + dc_q, 0.0, 0.0, 0.0, 0.0]), "quad"))

    # 3. Rigid rotation sweep around top seeds + continuous refinement
    rot_angles = np.deg2rad(np.array([-10.0, -6.0, -3.0, 0.0, 3.0, 6.0, 10.0]))
    rigid_seeds: List[Tuple[float, np.ndarray]] = []
    for base_p, _ in candidates[:4]:
        best_th_s = -np.inf
        best_th_p = base_p.copy()
        for th in rot_angles:
            p = base_p.copy()
            p[2] = th
            sc, n_s = evaluate_transform_zncc(Za, Zb, ma, mb, p, grid_rc, center_rc, min_centers)
            if np.isfinite(sc) and sc > best_th_s:
                best_th_s = sc
                best_th_p = p
        if np.isfinite(best_th_s):
            rigid_seeds.append((best_th_s, best_th_p))

    # Also test pure rotation around 0 (catches near-tolerance or displaced pure rotation!)
    for th in np.deg2rad(np.array([-12.0, -8.0, -4.0, 4.0, 8.0, 12.0])):
        p = np.array([0.0, 0.0, th, 0.0, 0.0, 0.0])
        sc, _ = evaluate_transform_zncc(Za, Zb, ma, mb, p, grid_rc, center_rc, min_centers)
        if np.isfinite(sc):
            rigid_seeds.append((sc, p))

    # Deduplicate and keep top 2 near seeds + top 2 displaced seeds for continuous refinement
    evaluated: List[Tuple[float, np.ndarray, float, int, str]] = []

    def _record(p: np.ndarray, model_name: str) -> Tuple[float, float, int]:
        sc, n_s = evaluate_transform_zncc(Za, Zb, ma, mb, p, grid_rc, center_rc, min_centers)
        if not np.isfinite(sc):
            return -np.inf, np.nan, n_s
        err = median_landmark_error_um(p, landmarks_rc, center_rc, pitch_um)
        evaluated.append((sc, p.copy(), err, n_s, model_name))
        return sc, err, n_s

    for p, mname in candidates:
        _record(p, mname)
    for _, p in rigid_seeds:
        _record(p, "rigid_grid")

    # Select best near and best displaced seed for bounded continuous rigid + affine refinement
    near_evals = [e for e in evaluated if e[2] <= tolerance_um]
    disp_evals = [e for e in evaluated if e[2] > tolerance_um]

    refine_starts: List[Tuple[np.ndarray, str]] = []
    if near_evals:
        best_n = max(near_evals, key=lambda x: x[0])
        refine_starts.append((best_n[1], "near"))
    if disp_evals:
        best_d = max(disp_evals, key=lambda x: x[0])
        refine_starts.append((best_d[1], "disp"))

    max_shift_f = float(max_shift_px)
    max_rot = math.radians(12.5)
    max_lscale = math.log(1.08)
    max_shear = 0.10

    for seed_p, zone in refine_starts:
        # 3b. Bounded rigid refinement (tr, tc, theta)
        def _obj_rigid(x3: np.ndarray) -> float:
            if abs(x3[0]) > max_shift_f or abs(x3[1]) > max_shift_f or abs(x3[2]) > max_rot:
                return 2.0
            p = np.array([x3[0], x3[1], x3[2], 0.0, 0.0, 0.0])
            sc, _ = evaluate_transform_zncc(Za, Zb, ma, mb, p, grid_rc, center_rc, min_centers)
            return -sc if np.isfinite(sc) else 2.0

        res_r = optimize.minimize(
            _obj_rigid,
            seed_p[:3],
            method="Nelder-Mead",
            options={"maxiter": 35, "xatol": 0.08, "fatol": 2e-3},
        )
        p_rigid = np.array([
            np.clip(res_r.x[0], -max_shift_f, max_shift_f),
            np.clip(res_r.x[1], -max_shift_f, max_shift_f),
            np.clip(res_r.x[2], -max_rot, max_rot),
            0.0, 0.0, 0.0,
        ])
        _record(p_rigid, "rigid")

        # 4. Constrained affine refinement around rigid optimum
        if do_affine:
            def _obj_affine(x6: np.ndarray) -> float:
                if (
                    abs(x6[0]) > max_shift_f
                    or abs(x6[1]) > max_shift_f
                    or abs(x6[2]) > max_rot
                    or abs(x6[3]) > max_lscale
                    or abs(x6[4]) > max_lscale
                    or abs(x6[5]) > max_shear
                ):
                    return 2.0
                sc, _ = evaluate_transform_zncc(Za, Zb, ma, mb, x6, grid_rc, center_rc, min_centers)
                return -sc if np.isfinite(sc) else 2.0

            # Quick coordinate probe on shear (+/-) before Nelder-Mead so shear symmetry is unbiased
            best_aff_init = p_rigid.copy()
            best_aff_sc, _, _ = _record(p_rigid, "rigid")
            for sh in (-0.06, 0.06):
                pt = p_rigid.copy()
                pt[5] = sh
                sct, _, _ = _record(pt, "affine_probe")
                if sct > best_aff_sc:
                    best_aff_sc = sct
                    best_aff_init = pt

            res_a = optimize.minimize(
                _obj_affine,
                best_aff_init,
                method="Nelder-Mead",
                options={"maxiter": 45, "xatol": 0.08, "fatol": 2e-3},
            )
            p_aff = np.array([
                np.clip(res_a.x[0], -max_shift_f, max_shift_f),
                np.clip(res_a.x[1], -max_shift_f, max_shift_f),
                np.clip(res_a.x[2], -max_rot, max_rot),
                np.clip(res_a.x[3], -max_lscale, max_lscale),
                np.clip(res_a.x[4], -max_lscale, max_lscale),
                np.clip(res_a.x[5], -max_shear, max_shear),
            ])
            _record(p_aff, "affine")

    if not evaluated:
        return _empty_result()

    # Summarize best near and best displaced (respecting 3D separation guard on displaced if given)
    near_all = [e for e in evaluated if e[2] <= tolerance_um]
    disp_all = [e for e in evaluated if e[2] > tolerance_um]

    if near_all:
        bn = max(near_all, key=lambda x: x[0])
        near_score, near_params, near_err, near_n, near_model = bn
    else:
        near_score, near_params, near_err, near_n, near_model = np.nan, np.zeros(6), np.nan, 0, "none"

    # For displaced candidates, check 3D separation if coords provided
    disp_score, disp_params, disp_err, disp_n, disp_model, disp_sep = (
        np.nan, np.zeros(6), np.nan, 0, "none", 0.0
    )
    if disp_all:
        disp_sorted = sorted(disp_all, key=lambda x: x[0], reverse=True)
        for cand in disp_sorted:
            if coords_a is not None and coords_b is not None and disp_min_3d_sep_vox > 0.0:
                sep3d = mean_paired_3d_distance(coords_a, coords_b, ma, mb, cand[1], grid_rc, center_rc)
                if sep3d < disp_min_3d_sep_vox:
                    continue
            else:
                sep3d = (
                    mean_paired_3d_distance(coords_a, coords_b, ma, mb, cand[1], grid_rc, center_rc)
                    if (coords_a is not None and coords_b is not None)
                    else float("inf")
                )
            disp_score, disp_params, disp_err, disp_n, disp_model = cand
            disp_sep = sep3d
            break

    # Global best across valid candidates
    if np.isfinite(near_score) and (not np.isfinite(disp_score) or near_score >= disp_score):
        best_score, best_params, best_err, best_n, best_model = (
            near_score, near_params, near_err, near_n, near_model
        )
    elif np.isfinite(disp_score):
        best_score, best_params, best_err, best_n, best_model = (
            disp_score, disp_params, disp_err, disp_n, disp_model
        )
    else:
        return _empty_result()

    return SearchResult(
        near_score=float(near_score),
        near_params=near_params,
        near_err_um=float(near_err),
        near_n_surv=int(near_n),
        near_model=near_model,
        disp_score=float(disp_score),
        disp_params=disp_params,
        disp_err_um=float(disp_err),
        disp_n_surv=int(disp_n),
        disp_model=disp_model,
        disp_3d_sep_vox=float(disp_sep),
        best_score=float(best_score),
        best_params=best_params,
        best_err_um=float(best_err),
        best_n_surv=int(best_n),
        best_model=best_model,
        support_min=support_min,
        support_max=support_max,
    )


def bootstrap_displacement_ci_um(
    Za: np.ndarray,
    Zb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    best_params: np.ndarray,
    landmarks_rc: np.ndarray,
    pitch_um: float,
    rng: np.random.Generator,
    n_boot: int = 30,
    min_centers: int = MIN_JOINT_CENTERS,
) -> Tuple[float, float]:
    """Spatial 2x2 block-bootstrap 95% confidence interval for median landmark displacement error (um).

    Evaluates local perturbation grid around best_params on resampled spatial blocks
    without refitting full global search, giving fast, uncertainty-aware intervals.
    """
    if not np.all(np.isfinite(best_params)):
        return np.nan, np.nan
    h, w = Za.shape
    center_rc = ((h - 1) / 2.0, (w - 1) / 2.0)
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    grid_rc = np.stack([rr, cc], axis=-1)

    ma = mask_a & np.isfinite(Za)
    mb = mask_b & np.isfinite(Zb)

    # Build local candidate perturbation cloud around best_params (shifts + small rot/shear)
    pert_list = [best_params.copy()]
    for dr in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for dc in (-1.0, -0.5, 0.0, 0.5, 1.0):
            if dr == 0.0 and dc == 0.0:
                continue
            p = best_params.copy()
            p[0] += dr
            p[1] += dc
            pert_list.append(p)
    for dth in (-0.04, 0.04):
        p = best_params.copy()
        p[2] += dth
        pert_list.append(p)
    for dsh in (-0.03, 0.03):
        p = best_params.copy()
        p[5] += dsh
        pert_list.append(p)

    # Precompute warped B and surviving masks for each local perturbation
    warped_bs = []
    valid_ms = []
    errs = []
    for p in pert_list:
        wrc = apply_affine_params_to_points(grid_rc, center_rc, p)
        zbw, mbw = warp_masked_bilinear(Zb, mb, wrc[..., 0], wrc[..., 1])
        S = ma & mbw
        if int(S.sum()) < min_centers:
            continue
        warped_bs.append(np.where(S, zbw, 0.0))
        valid_ms.append(S)
        errs.append(median_landmark_error_um(p, landmarks_rc, center_rc, pitch_um))

    if len(warped_bs) < 3:
        e0 = median_landmark_error_um(best_params, landmarks_rc, center_rc, pitch_um)
        return max(0.0, e0 - pitch_um), e0 + pitch_um

    # Partition grid into 4x4 spatial blocks for block bootstrap
    bs = 4
    br = np.arange(h) // bs
    bc = np.arange(w) // bs
    nb_r = int(br.max()) + 1
    nb_c = int(bc.max()) + 1
    block_id = br[:, None] * nb_c + bc[None, :]
    n_blocks = nb_r * nb_c

    Za_safe = np.where(ma, Za, 0.0)
    boot_errs = []
    for _ in range(n_boot):
        # Dirichlet/multinomial block weights (Poisson(1) / multinomial resampling of spatial blocks)
        bw = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks)).astype(np.float64)
        W_pix = bw[block_id]
        best_sc = -np.inf
        best_e = errs[0]
        for zbw, S, e_val in zip(warped_bs, valid_ms, errs):
            wt = W_pix[S]
            sw = wt.sum()
            if sw < min_centers * 0.5:
                continue
            a = Za_safe[S]
            b = zbw[S]
            ma_w = np.dot(wt, a) / sw
            mb_w = np.dot(wt, b) / sw
            ac = a - ma_w
            bc_v = b - mb_w
            va = np.dot(wt, ac * ac)
            vb = np.dot(wt, bc_v * bc_v)
            if va <= 1e-18 or vb <= 1e-18:
                continue
            sc = float(np.dot(wt, ac * bc_v) / math.sqrt(va * vb))
            if sc > best_sc:
                best_sc = sc
                best_e = e_val
        boot_errs.append(best_e)

    # Add sub-pixel discretization half-width (0.5*pitch) to avoid degenerate zero-width intervals
    lo = float(np.percentile(boot_errs, 2.5))
    hi = float(np.percentile(boot_errs, 97.5))
    pad = 0.5 * pitch_um
    return max(0.0, lo - pad), hi + pad


# ---------------------------------------------------------------------------
# 4. Masked Phase-Randomized Surrogate Generator (Preserving Spectrum & Mask)
# ---------------------------------------------------------------------------

def masked_phase_surrogate(
    img: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a 2D phase-randomized Gaussian surrogate preserving the empirical
    power spectrum of img on valid pixels while keeping missing pixels strictly NaN.
    """
    m = mask & np.isfinite(img)
    if not np.any(m):
        return np.full_like(img, np.nan, dtype=np.float64)
    h, w = img.shape
    vals = img[m]
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd <= 1e-15:
        return np.where(m, mu, np.nan)

    # Zero-mean centered on valid mask, smooth taper zero outside (strictly for FFT power estimate)
    centered = np.where(m, img - mu, 0.0)
    F = np.fft.rfft2(centered)
    amp = np.abs(F)
    # Random conjugate-symmetric phases via FFT of white Gaussian noise
    wn = rng.standard_normal((h, w))
    Fw = np.fft.rfft2(wn)
    phase = Fw / np.maximum(np.abs(Fw), 1e-15)
    surr = np.fft.irfft2(amp * phase, s=(h, w))

    # Rescale strictly on valid pixels to match observed mean and variance on m
    s_vals = surr[m]
    s_sd = float(s_vals.std())
    if s_sd > 1e-15:
        surr = (surr - float(s_vals.mean())) * (sd / s_sd) + mu
    else:
        surr = np.full((h, w), mu, dtype=np.float64)
    return np.where(m, surr, np.nan)


# ---------------------------------------------------------------------------
# 5. Synthetic Texture Source Families (Strict Calibration vs Fresh Split)
# ---------------------------------------------------------------------------

def _normalize_field(x: np.ndarray) -> np.ndarray:
    x = x - np.mean(x)
    s = np.std(x)
    return x / s if s > 1e-12 else x


def generate_latent_texture(
    shape: Tuple[int, int],
    family: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate 2D latent texture from strictly disjoint calibration vs fresh families."""
    h, w = shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")

    if family == "cal_fibrous_grf":
        # Anisotropic bandpass Gaussian random field
        theta = rng.uniform(0, np.pi)
        wn = rng.standard_normal((h, w))
        Fy = np.fft.fftfreq(h)[:, None]
        Fx = np.fft.fftfreq(w)[None, :]
        Fr = Fy * math.cos(theta) + Fx * math.sin(theta)
        Fc = -Fy * math.sin(theta) + Fx * math.cos(theta)
        env = np.exp(-0.5 * ((Fr / 0.22) ** 2 + (Fc / 0.08) ** 2)) * (1.0 - np.exp(-0.5 * ((Fr**2 + Fc**2) / 0.03**2)))
        tex = np.fft.ifft2(np.fft.fft2(wn) * env).real
        return _normalize_field(tex)

    elif family == "cal_multiscale_lognorm":
        w1 = ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=1.2)
        w2 = ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=3.5)
        tex = 0.65 * w1 + 0.55 * np.tanh(1.5 * w2)
        return _normalize_field(tex)

    elif family == "cal_harmonic_speckle":
        tex = 0.35 * ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=1.0)
        for _ in range(14):
            ang = rng.uniform(0, np.pi)
            freq = rng.uniform(4.0, 14.0)
            ph = rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(0.3, 1.0)
            tex += amp * np.cos(freq * (xx * math.cos(ang) + yy * math.sin(ang)) + ph)
        return _normalize_field(tex)

    # --- FRESH HELD-OUT FAMILIES (never seen in calibration) ---
    elif family == "fresh_gabor_fibers":
        tex = np.zeros((h, w), dtype=np.float64)
        base_ang = rng.uniform(0, np.pi)
        for _ in range(45):
            cy = rng.uniform(-1.0, 1.0)
            cx = rng.uniform(-1.0, 1.0)
            ang = base_ang + rng.normal(0.0, 0.28)
            dy = yy - cy
            dx = xx - cx
            u = dx * math.cos(ang) + dy * math.sin(ang)
            v = -dx * math.sin(ang) + dy * math.cos(ang)
            su = rng.uniform(0.18, 0.45)
            sv = rng.uniform(0.04, 0.10)
            freq = rng.uniform(12.0, 28.0)
            ph = rng.uniform(0, 2 * np.pi)
            amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.2)
            tex += amp * np.exp(-0.5 * ((u / su) ** 2 + (v / sv) ** 2)) * np.cos(freq * v + ph)
        tex += 0.25 * ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=1.1)
        return _normalize_field(tex)

    elif family == "fresh_voronoi_cracks":
        n_pts = 32
        py = rng.uniform(0, h, size=n_pts)
        px = rng.uniform(0, w, size=n_pts)
        gy, gx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        d2 = (gy[..., None] - py[None, None, :]) ** 2 + (gx[..., None] - px[None, None, :]) ** 2
        d_sorted = np.sort(np.sqrt(d2), axis=-1)
        edge = np.exp(-((d_sorted[..., 1] - d_sorted[..., 0]) / 1.4) ** 2)
        cell_vals = rng.standard_normal(n_pts)
        nearest = np.argmin(d2, axis=-1)
        tex = 0.65 * edge + 0.50 * ndimage.gaussian_filter(cell_vals[nearest], sigma=1.5)
        tex += 0.25 * ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=1.0)
        return _normalize_field(tex)

    elif family == "fresh_warped_fbm":
        # Domain-warped multifractal Brownian texture
        dy = 3.5 * ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=5.0)
        dx = 3.5 * ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=5.0)
        base = (
            0.55 * ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=1.1)
            + 0.45 * ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=2.4)
            + 0.35 * ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=5.2)
        )
        gy, gx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        warped = ndimage.map_coordinates(base, [gy + dy, gx + dx], order=1, mode="reflect")
        return _normalize_field(warped)

    elif family == "fresh_oriented_cells":
        # Elongated blobs + cross-hatched fine structure
        ang1 = rng.uniform(0, np.pi)
        ang2 = ang1 + rng.uniform(0.7, 1.4)
        tex = np.zeros((h, w), dtype=np.float64)
        for _ in range(55):
            cy = rng.uniform(-1.0, 1.0)
            cx = rng.uniform(-1.0, 1.0)
            ang = ang1 if rng.random() < 0.7 else ang2
            dy = yy - cy
            dx = xx - cx
            u = dx * math.cos(ang) + dy * math.sin(ang)
            v = -dx * math.sin(ang) + dy * math.cos(ang)
            amp = rng.normal(0.0, 1.0)
            tex += amp * np.exp(-0.5 * ((u / 0.14) ** 2 + (v / 0.05) ** 2))
        tex = ndimage.gaussian_filter(tex, sigma=0.7)
        return _normalize_field(tex)

    else:
        raise ValueError(f"Unknown texture family: {family}")


# ---------------------------------------------------------------------------
# 6. Counterexample & Paired 3D Synthetic CT Scene Builder
# ---------------------------------------------------------------------------

@dataclass
class ObservedInstance:
    """Strictly observable inputs passed to inference verifiers (NO oracle fields)."""
    volume: np.ndarray               # (Nz, Ny, Nx) float64
    pitch_um: float
    coords_a: np.ndarray             # (H, W, 3) float64 (z, y, x)
    coords_b: np.ndarray             # (H, W, 3) float64 (z, y, x)
    mask_a: np.ndarray               # (H, W) bool
    mask_b: np.ndarray               # (H, W) bool
    W_a: sparse.csr_matrix           # (H*W, Nz*Ny*Nx)
    W_b: sparse.csr_matrix           # (H*W, Nz*Ny*Nx)
    landmarks_rc: np.ndarray         # (K, 2) float64
    proposal_params: np.ndarray      # (6,) frozen proposal (zeros = identity frame)
    geom_hash: str                   # SHA-256 hash of geometry/masks/landmarks/proposal


@dataclass
class GroundTruthMeta:
    """Ground truth metadata kept strictly outside inference for evaluation only."""
    source_id: str
    split: str                       # 'cal' or 'fresh'
    family: str
    regime: str
    case: str                        # 'true', 'wrong', 'unrelated', 'noise_only'
    noise_mode: str                  # 'common_corr' or 'indep_ctrl'
    mix_mode: str                    # 'mixed' or 'unmixed'
    pitch_um: float
    phase: float
    true_params: Optional[np.ndarray]
    true_err_um: Optional[float]     # None for unrelated & noise_only
    has_usable_unique_support: bool
    rot_sign: int
    shear_sign: int
    geom_hash: str
    # Simulation-only control: independent second volume for B when noise_mode == 'indep_ctrl'
    volume_b_ctrl: Optional[np.ndarray] = None


def generate_correlated_noise_3d(
    vol_shape: Tuple[int, int, int],
    corr_len_vox: float,
    noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """3D spatially correlated Gaussian reconstruction noise normalized to noise_std."""
    raw = rng.standard_normal(vol_shape)
    if corr_len_vox > 0.15:
        # 3D Gaussian correlation kernel -> autocorrelation length ~ sqrt(2)*sigma
        sigma = corr_len_vox / math.sqrt(2.0)
        filt = ndimage.gaussian_filter(raw, sigma=sigma, mode="wrap")
    else:
        filt = raw
    s = float(np.std(filt))
    return filt * (noise_std / s) if s > 1e-12 else filt


def generate_counterexample_instance(
    seed: int,
    with_noise: bool = True,
    pitch_um: float = 8.640,
    grid_hw: Tuple[int, int] = (32, 32),
    slab_mode: bool = True,
    case: str = "unrelated",
) -> Tuple[ObservedInstance, GroundTruthMeta]:
    """Reproduce the prompt's exact flat synthetic counterexample:
    Two independent latent textures mixed across depth by a logistic transition
    of width parameter 0.25 voxel and sampled by trilinear interpolation at
    +/- 0.125 voxel from a half-index interface (z0 = k + 0.5).
    """
    rng = np.random.default_rng(seed)
    h, w = grid_hw
    nz, ny, nx = 14, h + 10, w + 10
    z0 = 6.5  # exact half-index interface
    pad_y, pad_x = 5, 5

    # Generate independent latent textures on the full (ny, nx) plane
    XA = generate_latent_texture((ny, nx), "cal_fibrous_grf", rng)
    if case == "unrelated":
        XB = generate_latent_texture((ny, nx), "cal_fibrous_grf", rng)
        true_params = None
        true_err = None
    elif case == "true":
        XB = XA.copy()
        true_params = np.zeros(6)
        true_err = 0.0
    else:
        raise ValueError(case)

    zz = np.arange(nz, dtype=np.float64)[:, None, None]
    w_log = 1.0 / (1.0 + np.exp(-(zz - z0) / 0.25))  # logistic transition, width=0.25 vox
    if slab_mode:
        V_clean = (1.0 - w_log) * XA[None, :, :] + w_log * XB[None, :, :]
    else:
        # Thin finite-thickness envelope confined near interface (no outward depth texture!)
        env = np.exp(-0.5 * ((zz - z0) / 0.55) ** 2)
        V_clean = env * ((1.0 - w_log) * XA[None, :, :] + w_log * XB[None, :, :])

    if with_noise:
        # Independent noise draw per sheet (as in prompt's counterexample: "even with independent noise")
        V_a_vol = V_clean + rng.normal(0.0, 0.35, size=(nz, ny, nx))
        V_b_vol = V_clean + rng.normal(0.0, 0.35, size=(nz, ny, nx))
        V_obs = V_a_vol  # single volume for non-oracle interface when common
    else:
        V_obs = V_clean.copy()
        V_a_vol = V_clean.copy()
        V_b_vol = V_clean.copy()

    gy, gx = np.meshgrid(np.arange(h, dtype=np.float64) + pad_y, np.arange(w, dtype=np.float64) + pad_x, indexing="ij")
    coords_a = np.stack([np.full((h, w), z0 - 0.125), gy, gx], axis=-1)
    coords_b = np.stack([np.full((h, w), z0 + 0.125), gy, gx], axis=-1)
    mask_a = np.ones((h, w), dtype=bool)
    mask_b = np.ones((h, w), dtype=bool)
    W_a, mask_a = build_trilinear_weights(coords_a, mask_a, (nz, ny, nx))
    W_b, mask_b = build_trilinear_weights(coords_b, mask_b, (nz, ny, nx))

    # Fixed landmarks (5x5 interior lattice)
    lr = np.linspace(4, h - 5, 5)
    lc = np.linspace(4, w - 5, 5)
    lrr, lcc = np.meshgrid(lr, lc, indexing="ij")
    landmarks = np.stack([lrr.ravel(), lcc.ravel()], axis=-1)
    prop = np.zeros(6, dtype=np.float64)
    ghash = compute_geometry_hash(coords_a, coords_b, mask_a, mask_b, landmarks, prop, pitch_um)

    obs = ObservedInstance(
        volume=V_obs, pitch_um=pitch_um, coords_a=coords_a, coords_b=coords_b,
        mask_a=mask_a, mask_b=mask_b, W_a=W_a, W_b=W_b, landmarks_rc=landmarks,
        proposal_params=prop, geom_hash=ghash,
    )
    meta = GroundTruthMeta(
        source_id=f"cex_{seed}", split="counterexample", family="cal_fibrous_grf",
        regime="ZeroUnique_ThickSlab" if slab_mode else "ZeroUnique_Thin",
        case=case, noise_mode="indep_ctrl" if with_noise else "noiseless",
        mix_mode="mixed", pitch_um=pitch_um, phase=0.5, true_params=true_params,
        true_err_um=true_err, has_usable_unique_support=False, rot_sign=0, shear_sign=0,
        geom_hash=ghash, volume_b_ctrl=V_b_vol if with_noise else None,
    )
    return obs, meta


def _warp_texture_2d(tex: np.ndarray, params: np.ndarray, pad_y: int, pad_x: int, h: int, w: int) -> np.ndarray:
    """Warp a 2D latent texture on the (ny, nx) plane according to params around grid center."""
    ny, nx = tex.shape
    cy = pad_y + (h - 1) / 2.0
    cx = pad_x + (w - 1) / 2.0
    gy, gx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    pts = np.stack([gy, gx], axis=-1)
    # To make B(T(u)) = A(u), we set XB(v) = XA(T^{-1}(v)).
    # Invert affine around center:
    tr, tc, theta, lsx, lsy, shear = params
    sx = math.exp(lsx)
    sy = math.exp(lsy)
    ct, st = math.cos(theta), math.sin(theta)
    R = np.array([[ct, -st], [st, ct]])  # acts on (x, y)
    S = np.array([[sx, shear], [0.0, sy]])
    A = R @ S
    A_inv = np.linalg.inv(A)
    dy = gy - cy - tr
    dx = gx - cx - tc
    src_x = cx + A_inv[0, 0] * dx + A_inv[0, 1] * dy
    src_y = cy + A_inv[1, 0] * dx + A_inv[1, 1] * dy
    return ndimage.map_coordinates(tex, [src_y, src_x], order=3, mode="reflect")


@dataclass
class FrozenSourceSpec:
    source_id: str
    split: str
    family: str
    regime: str
    pitch_um: float
    phase: float
    direction_deg: float
    rot_sign: int
    shear_sign: int
    grid_hw: Tuple[int, int]
    vol_shape: Tuple[int, int, int]
    coords_a: np.ndarray
    coords_b: np.ndarray
    mask_a: np.ndarray
    mask_b: np.ndarray
    W_a: sparse.csr_matrix
    W_b: sparse.csr_matrix
    landmarks_rc: np.ndarray
    proposal_params: np.ndarray
    geom_hash: str
    has_usable_unique_support: bool
    # Frozen latent scene arrays
    X_a: np.ndarray
    X_unrel: np.ndarray
    params_true: np.ndarray
    err_true_um: float
    params_wrong: np.ndarray
    err_wrong_um: float
    # Frozen depth-profile metadata
    z_mid_map: np.ndarray
    sep_map: np.ndarray
    slab_mode: bool
    sheet_sigma_vox: float
    psf_sigma_vox: float
    noise_corr_vox: float
    noise_std: float
    # Frozen noise realizations (common vs independent control)
    noise_common: np.ndarray
    noise_indep_a: np.ndarray
    noise_indep_b: np.ndarray


def build_frozen_source(
    source_id: str,
    split: str,
    family: str,
    regime: str,
    pitch_um: float,
    phase: float,
    rot_sign: int,
    shear_sign: int,
    seed: int,
    grid_hw: Tuple[int, int] = (32, 32),
) -> FrozenSourceSpec:
    """Freeze ONE latent scene, geometry, masks, landmarks, proposal, transforms,
    and noise draws per independent source. All paired cases share the exact hash-checked
    geometry, masks, landmarks, and frozen proposal.
    """
    rng = np.random.default_rng(seed)
    h, w = grid_hw
    nz, ny, nx = 22, h + 12, w + 12
    pad_y, pad_x = 6, 6

    gy_rel, gx_rel = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    gy = np.arange(h, dtype=np.float64)[:, None] + pad_y + np.zeros((1, w))
    gx = np.arange(w, dtype=np.float64)[None, :] + pad_x + np.zeros((h, 1))

    # Varied curved mid-surface + fractional voxel phase + orientation direction
    direction_deg = float(rng.uniform(0.0, 180.0))
    ang = math.radians(direction_deg)
    u_dir = gx_rel * math.cos(ang) + gy_rel * math.sin(ang)
    v_dir = -gx_rel * math.sin(ang) + gy_rel * math.cos(ang)

    z_base = 10.0 + phase  # fractional voxel phase in [0, 1)
    # Mild smooth 3D curvature (keeps grids genuinely curved in 3D!)
    if regime in ("ZeroUnique_Thin", "ZeroUnique_ThickSlab"):
        # Slight curvature or flat-ish so fractional phase is stressed cleanly
        z_curve = 0.20 * (u_dir ** 2 - 0.5 * v_dir ** 2) + 0.15 * u_dir
    else:
        z_curve = 0.85 * (u_dir ** 2) - 0.55 * (v_dir ** 2) + 0.45 * u_dir

    # Separation profile d(u, v) in voxels and validity masks
    mask_a = np.ones((h, w), dtype=bool)
    mask_b = np.ones((h, w), dtype=bool)
    slab_mode = False
    sheet_sigma = 0.65
    psf_sigma = float(rng.uniform(0.70, 0.95))
    noise_corr = float(rng.uniform(1.8, 2.6))
    noise_std = 0.38

    if regime == "ZeroUnique_Thin":
        sep_val = float(rng.uniform(0.25, 0.50))
        sep_map = np.full((h, w), sep_val)
        sheet_sigma = 0.48
        has_unique = False
    elif regime == "ZeroUnique_ThickSlab":
        sep_val = float(rng.uniform(0.25, 0.45))
        sep_map = np.full((h, w), sep_val)
        slab_mode = True
        sheet_sigma = 0.25  # logistic width
        has_unique = False
    elif regime == "NearAdjacent_Coupled":
        # Zero shared raw voxels (1.25-1.65 vox apart), yet PSF/noise bridges across!
        sep_val = float(rng.uniform(1.25, 1.65))
        sep_map = sep_val + 0.15 * np.sin(1.5 * u_dir)
        sheet_sigma = 0.65
        has_unique = False  # coupled within PSF+noise radius
    elif regime == "PartialOverlap_Curved":
        # Touching on one side (d ~ 0.35 vox), separating smoothly to 3.6 vox on the other
        sep_map = 0.30 + 3.40 * (1.0 / (1.0 + np.exp(-3.8 * (u_dir - 0.05))))
        sheet_sigma = 0.65
        has_unique = True
    elif regime == "Folds_And_Gaps":
        # Curved sheets with a localized fold/pinch + missing-data holes/gaps
        pinch = np.exp(-((u_dir - 0.15) ** 2) / 0.12)
        sep_map = 3.50 - 3.15 * pinch
        # Add realistic missing-data gaps (circular tear + strip gap)
        hole1 = ((gy_rel + 0.35) ** 2 + (gx_rel - 0.30) ** 2) < 0.09
        hole2 = ((gy_rel - 0.40) ** 2 + (gx_rel + 0.35) ** 2) < 0.07
        strip = (np.abs(v_dir + 0.55) < 0.10) & (u_dir < 0.0)
        mask_a[hole1 | strip] = False
        mask_b[hole2 | strip] = False
        sheet_sigma = 0.65
        has_unique = True
    elif regime == "WellSeparated_Usable":
        sep_map = float(rng.uniform(3.2, 4.2)) + 0.35 * np.cos(1.6 * v_dir)
        # Small realistic boundary/gap hole so missing-data path is always exercised
        hole = ((gy_rel - 0.50) ** 2 + (gx_rel - 0.45) ** 2) < 0.06
        mask_a[hole] = False
        mask_b[hole] = False
        sheet_sigma = 0.65
        has_unique = True
    else:
        raise ValueError(f"Unknown regime: {regime}")

    z_mid = z_base + z_curve
    z_a = z_mid - 0.5 * sep_map
    z_b = z_mid + 0.5 * sep_map

    coords_a = np.stack([z_a, gy, gx], axis=-1)
    coords_b = np.stack([z_b, gy, gx], axis=-1)
    W_a, mask_a = build_trilinear_weights(coords_a, mask_a, (nz, ny, nx))
    W_b, mask_b = build_trilinear_weights(coords_b, mask_b, (nz, ny, nx))

    # Fixed observable landmarks inside valid joint mask (M_A & M_B)
    joint_m = mask_a & mask_b
    cand_r = np.linspace(3, h - 4, 6)
    cand_c = np.linspace(3, w - 4, 6)
    lrr, lcc = np.meshgrid(cand_r, cand_c, indexing="ij")
    lm_all = np.stack([lrr.ravel(), lcc.ravel()], axis=-1)
    lm_keep = [
        pt for pt in lm_all
        if joint_m[int(round(pt[0])), int(round(pt[1]))]
    ]
    landmarks_rc = np.array(lm_keep, dtype=np.float64)
    center_rc = ((h - 1) / 2.0, (w - 1) / 2.0)

    # Construct near-tolerance TRUE and WRONG transforms with explicit rot_sign and shear_sign
    # True: median landmark error in [0, 17] um (<= 25 um)
    if rng.random() < 0.4:
        params_true = np.zeros(6, dtype=np.float64)
    else:
        tr_t = float(rng.uniform(-1.1, 1.1))
        tc_t = float(rng.uniform(-1.1, 1.1))
        th_t = rot_sign * math.radians(float(rng.uniform(1.5, 4.0)))
        sh_t = shear_sign * float(rng.uniform(0.015, 0.04))
        params_true = np.array([tr_t, tc_t, th_t, 0.0, 0.0, sh_t], dtype=np.float64)
        # Ensure strictly <= 18 um (comfortably within 25 um tolerance)
        e_t = median_landmark_error_um(params_true, landmarks_rc, center_rc, pitch_um)
        if e_t > 18.0:
            params_true *= (16.0 / e_t)
    err_true_um = median_landmark_error_um(params_true, landmarks_rc, center_rc, pitch_um)

    # Wrong: median landmark error in [32, 48] um (> 25 um, near tolerance with both signs of rot/shear!)
    target_wrong_um = float(rng.uniform(33.0, 48.0))
    ang_shift = rng.uniform(0, 2 * np.pi)
    base_shift_px = (target_wrong_um * 0.85) / pitch_um
    tr_w = base_shift_px * math.sin(ang_shift)
    tc_w = base_shift_px * math.cos(ang_shift)
    th_w = rot_sign * math.radians(float(rng.uniform(3.5, 8.5)))
    sh_w = shear_sign * float(rng.uniform(0.025, 0.065))
    params_wrong = np.array([tr_w, tc_w, th_w, 0.0, 0.0, sh_w], dtype=np.float64)
    # Fine-tune shift magnitude so median landmark error hits target_wrong_um cleanly
    for _ in range(8):
        cur_e = median_landmark_error_um(params_wrong, landmarks_rc, center_rc, pitch_um)
        if abs(cur_e - target_wrong_um) < 0.5:
            break
        scale = target_wrong_um / max(cur_e, 1e-6)
        params_wrong[0] *= scale
        params_wrong[1] *= scale
    err_wrong_um = median_landmark_error_um(params_wrong, landmarks_rc, center_rc, pitch_um)
    assert err_true_um <= TOLERANCE_UM - 4.0, f"true err {err_true_um}"
    assert err_wrong_um >= TOLERANCE_UM + 6.0, f"wrong err {err_wrong_um}"

    proposal_params = np.zeros(6, dtype=np.float64)
    geom_hash = compute_geometry_hash(
        coords_a, coords_b, mask_a, mask_b, landmarks_rc, proposal_params, pitch_um
    )

    # Freeze latent textures & noise realizations
    X_a = generate_latent_texture((ny, nx), family, rng)
    X_unrel = generate_latent_texture((ny, nx), family, rng)

    noise_common = generate_correlated_noise_3d((nz, ny, nx), noise_corr, noise_std, rng)
    noise_indep_a = generate_correlated_noise_3d((nz, ny, nx), noise_corr, noise_std, rng)
    noise_indep_b = generate_correlated_noise_3d((nz, ny, nx), noise_corr, noise_std, rng)

    return FrozenSourceSpec(
        source_id=source_id, split=split, family=family, regime=regime,
        pitch_um=pitch_um, phase=phase, direction_deg=direction_deg,
        rot_sign=rot_sign, shear_sign=shear_sign, grid_hw=grid_hw,
        vol_shape=(nz, ny, nx), coords_a=coords_a, coords_b=coords_b,
        mask_a=mask_a, mask_b=mask_b, W_a=W_a, W_b=W_b,
        landmarks_rc=landmarks_rc, proposal_params=proposal_params,
        geom_hash=geom_hash, has_usable_unique_support=has_unique,
        X_a=X_a, X_unrel=X_unrel, params_true=params_true, err_true_um=err_true_um,
        params_wrong=params_wrong, err_wrong_um=err_wrong_um,
        z_mid_map=z_mid, sep_map=sep_map, slab_mode=slab_mode,
        sheet_sigma_vox=sheet_sigma, psf_sigma_vox=psf_sigma,
        noise_corr_vox=noise_corr, noise_std=noise_std,
        noise_common=noise_common, noise_indep_a=noise_indep_a, noise_indep_b=noise_indep_b,
    )


def materialize_instance(
    spec: FrozenSourceSpec,
    case: str,
    noise_mode: str,
    mix_mode: str,
) -> Tuple[ObservedInstance, GroundTruthMeta]:
    """Materialize one paired (case, noise_mode, mix_mode) instance from a FrozenSourceSpec.
    Guarantees bit-exact geometry, masks, landmarks, and frozen proposal via hash-check.
    """
    nz, ny, nx = spec.vol_shape
    h, w = spec.grid_hw
    pad_y = (ny - h) // 2
    pad_x = (nx - w) // 2

    # Expand z_mid and sep_map to full (ny, nx) by edge-padding
    z_mid_full = np.pad(spec.z_mid_map, ((pad_y, ny - h - pad_y), (pad_x, nx - w - pad_x)), mode="edge")
    sep_full = np.pad(spec.sep_map, ((pad_y, ny - h - pad_y), (pad_x, nx - w - pad_x)), mode="edge")
    z_a_full = z_mid_full - 0.5 * sep_full
    z_b_full = z_mid_full + 0.5 * sep_full

    if case == "true":
        XA = spec.X_a
        XB = _warp_texture_2d(spec.X_a, spec.params_true, pad_y, pad_x, h, w)
        true_params = spec.params_true.copy()
        true_err = spec.err_true_um
    elif case == "wrong":
        XA = spec.X_a
        XB = _warp_texture_2d(spec.X_a, spec.params_wrong, pad_y, pad_x, h, w)
        true_params = spec.params_wrong.copy()
        true_err = spec.err_wrong_um
    elif case == "unrelated":
        XA = spec.X_a
        XB = spec.X_unrel
        true_params = None
        true_err = None
    elif case == "noise_only":
        XA = np.zeros((ny, nx), dtype=np.float64)
        XB = np.zeros((ny, nx), dtype=np.float64)
        true_params = None
        true_err = None
    else:
        raise ValueError(f"Unknown case: {case}")

    zz = np.arange(nz, dtype=np.float64)[:, None, None]

    if case == "noise_only":
        V_clean = np.zeros((nz, ny, nx), dtype=np.float64)
    elif spec.slab_mode:
        if mix_mode == "mixed":
            w_log = 1.0 / (1.0 + np.exp(-(zz - z_mid_full[None, :, :]) / spec.sheet_sigma_vox))
            # Soft outer slab boundaries so background noise voxels exist at z=0..2, nz-3..nz-1
            outer_env = 1.0 / (1.0 + np.exp((np.abs(zz - z_mid_full[None, :, :]) - 5.0) / 0.5))
            V_clean = outer_env * ((1.0 - w_log) * XA[None, :, :] + w_log * XB[None, :, :])
            V_clean = ndimage.gaussian_filter(V_clean, sigma=(0.45, 0.35, 0.35))
        else:
            # Unmixed sharp interface (zero optical cross-talk; shared interpolation voxels still couple!)
            side_b = (zz >= z_mid_full[None, :, :]).astype(np.float64)
            outer_env = (np.abs(zz - z_mid_full[None, :, :]) <= 5.0).astype(np.float64)
            V_clean = outer_env * ((1.0 - side_b) * XA[None, :, :] + side_b * XB[None, :, :])
    else:
        # Finite-thickness sheets embedded at z_a_full, z_b_full
        env_a = np.exp(-0.5 * ((zz - z_a_full[None, :, :]) / spec.sheet_sigma_vox) ** 2)
        env_b = np.exp(-0.5 * ((zz - z_b_full[None, :, :]) / spec.sheet_sigma_vox) ** 2)
        if mix_mode == "mixed":
            V_raw = env_a * XA[None, :, :] + env_b * XB[None, :, :]
            V_clean = ndimage.gaussian_filter(V_raw, sigma=(spec.psf_sigma_vox, 0.45, 0.45))
            # Normalize clean sheet amplitude so SNR is comparable across mix modes
            sheet_amp = float(np.std(V_clean[np.abs(zz - z_mid_full[None, :, :]) < 2.5]))
            if sheet_amp > 1e-6:
                V_clean = V_clean / sheet_amp
        else:
            # Strictly unmixed: each voxel receives only its closer sheet without 3D PSF cross-talk
            closer_a = np.abs(zz - z_a_full[None, :, :]) <= np.abs(zz - z_b_full[None, :, :])
            V_clean = np.where(closer_a, env_a * XA[None, :, :], env_b * XB[None, :, :])
            sheet_amp = float(np.std(V_clean[np.abs(zz - z_mid_full[None, :, :]) < 2.5]))
            if sheet_amp > 1e-6:
                V_clean = V_clean / sheet_amp

    if noise_mode == "common_corr":
        V_obs = V_clean + spec.noise_common
        V_b_ctrl = None
    elif noise_mode == "indep_ctrl":
        # Simulation control only: A and B observe independent noise draws
        V_obs = V_clean + spec.noise_indep_a
        V_b_ctrl = V_clean + spec.noise_indep_b
    else:
        raise ValueError(f"Unknown noise_mode: {noise_mode}")

    # Hash check: assert bit-identical geometry, masks, landmarks, proposal
    check_hash = compute_geometry_hash(
        spec.coords_a, spec.coords_b, spec.mask_a, spec.mask_b,
        spec.landmarks_rc, spec.proposal_params, spec.pitch_um,
    )
    assert check_hash == spec.geom_hash, "Geometry/mask/proposal hash mismatch!"

    obs = ObservedInstance(
        volume=V_obs, pitch_um=spec.pitch_um, coords_a=spec.coords_a, coords_b=spec.coords_b,
        mask_a=spec.mask_a, mask_b=spec.mask_b, W_a=spec.W_a, W_b=spec.W_b,
        landmarks_rc=spec.landmarks_rc, proposal_params=spec.proposal_params,
        geom_hash=check_hash,
    )
    meta = GroundTruthMeta(
        source_id=spec.source_id, split=spec.split, family=spec.family, regime=spec.regime,
        case=case, noise_mode=noise_mode, mix_mode=mix_mode, pitch_um=spec.pitch_um,
        phase=spec.phase, true_params=true_params, true_err_um=true_err,
        has_usable_unique_support=spec.has_usable_unique_support,
        rot_sign=spec.rot_sign, shear_sign=spec.shear_sign, geom_hash=check_hash,
        volume_b_ctrl=V_b_ctrl,
    )
    return obs, meta
