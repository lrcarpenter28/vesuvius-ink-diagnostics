"""Round 10.12 Track 1 — Deployable Arbitrary-Tap Sparse Covariance, Live Signed-Sibling
Propagation, Independent-Support Stencil-Aware Raw Noise Estimator & Stage-6 Profile Logger.

Pure-Python reference implementation fulfilling Ada's Note 021 §1 and Note 022 Decision 51.
Zero mutations to pinned `round10_5..11` modules and zero Rust port until Python parity and
development calibration pass.

Key components:
1. `build_mask_normalized_gaussian_smoother_csr(mask_2d, sigma=1.35)` — exact finite Gaussian
   mask-normalized 2D smoother (`radius = int(4 * sigma + 0.5)`) matching `full_cov.py`.
2. `compute_exact_smoothed_pair_cov_v1012(...)` — coalesced arbitrary-tap (`8/32` or general `K`)
   exact marginal covariance `(C, Sigma_E, Sigma_O)` with cross-side terms, zero subsampling,
   and `1e-6` PSD condition checks on `C`, `Sigma_E`, and `Sigma_O`.
3. `compute_exact_demixed_anchor_noise_vars_v1012(...)` — exact signed demixed + bilinearly
   resampled linear operator propagation (`M_obs = 0.5 * S @ (L_B∘G - L_A)`,
   `M_res = 0.5 * S @ (L_B∘G - L_A∘F^{-1}∘G)`) for `LIVE` Siblings 1 (`round10_10:389`) and
   2 (`round10_11_candidate_arm:312`), returning both uncentered and mean-centered variances.
4. `estimate_raw_3d_noise_stencil_aware_v1012(...)` — strictly independent-support (zero raw
   `d2` voxel overlap with scored target), zero-generator-label raw 3D noise estimator forwarding
   candidate kernels (`white`, `gaussian`, `exp_separable`) through the exact known `d2` stencils
   to eliminate `half_way` interpolation bias and separate Gaussian vs exponential correlation.
5. `evaluate_stage6_profile_v1012(...)` — full Stage-6 `chi2_w` loss-curve logger, admissible
   width-set diagnostics, boundary flags, and PSD-guarded GOF exits across `5/4/3`-station paths.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

from vesuvius_lab import round10_8_registration as r10_8
from vesuvius_lab import round10_10_registration as r10_10

PSD_COND_RATIO_DEFAULT: float = 1e-6
ABSTAIN_COV_ILL_CONDITIONED: str = "ABSTAIN_COVARIANCE_ILL_CONDITIONED"
ABSTAIN_NOISE_INSUFFICIENT_SUPPORT: str = "ABSTAIN_NOISE_INSUFFICIENT_INDEPENDENT_SUPPORT"
ABSTAIN_NOISE_UNIDENTIFIED_MISMATCH: str = "ABSTAIN_NOISE_UNIDENTIFIED_MODEL_MISMATCH"
ABSTAIN_NOISE_NONPOSITIVE_VAR: str = "ABSTAIN_NOISE_NONPOSITIVE_VARIANCE"

_SIGMA_CORR_GRID: np.ndarray = np.round(np.linspace(0.25, 1.80, 32), 6)
_LAMBDA_EXP_GRID: np.ndarray = np.round(np.linspace(0.25, 2.20, 40), 6)


@dataclasses.dataclass(frozen=True)
class NoiseModelV1012:
    """Stationary raw 3D noise covariance model."""

    kind: str  # "white" | "gaussian" | "exp_separable" | "autocov_1d"
    bg_var: float
    sigma_corr: float = 0.0
    lambda_par: float = 0.0
    lambda_perp: float = 0.0
    autocov_1d: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None


def wrapped_gaussian_1d_autocov(n: int, sigma_vx: float = 0.6) -> np.ndarray:
    """Exact periodic 1D autocorrelation of unit-variance wrapped Gaussian white-noise filtering."""
    imp = np.zeros(int(n), dtype=np.float64)
    imp[0] = 1.0
    kern = ndi.gaussian_filter1d(imp, float(sigma_vx), mode="wrap")
    ac = np.fft.ifft(np.abs(np.fft.fft(kern)) ** 2).real
    return ac / max(float(ac[0]), 1e-300)


def make_v2_wrapped_gaussian_noise_model(
    vol_shape: Tuple[int, int, int],
    bg_var: float,
    sigma_vx: float = 0.6,
) -> NoiseModelV1012:
    """Construct the exact `known_law_diagnostic` V2 wrapped-Gaussian noise model."""
    ac = tuple(wrapped_gaussian_1d_autocov(int(n), sigma_vx=float(sigma_vx)) for n in vol_shape)
    return NoiseModelV1012(kind="autocov_1d", bg_var=float(bg_var), sigma_corr=float(sigma_vx), autocov_1d=ac)


def build_mask_normalized_gaussian_smoother_csr(
    mask_2d: np.ndarray,
    sigma: float = 1.35,
) -> csr_matrix:
    """Build exact mask-normalized finite 2D Gaussian smoother `S` (`(N_valid, N_valid)` CSR).

    Uses the same `radius = int(4 * sigma + 0.5)` Chebyshev cutoff as `scipy.ndimage.gaussian_filter`
    and Ada's `full_cov.py` reference.
    """
    m = np.asarray(mask_2d, dtype=bool)
    pts = np.argwhere(m)
    n_pts = pts.shape[0]
    if n_pts == 0:
        return csr_matrix((0, 0), dtype=np.float64)
    if float(sigma) <= 0.0:
        return diags(np.ones(n_pts, dtype=np.float64), format="csr")
    radius = int(4.0 * float(sigma) + 0.5)
    pairs = cKDTree(pts).query_pairs(radius, p=np.inf, output_type="ndarray")
    if pairs.shape[0] > 0:
        p, q = pairs[:, 0], pairs[:, 1]
        d2 = np.sum((pts[p] - pts[q]) ** 2, axis=1).astype(np.float64)
        wts = np.exp(-d2 / (2.0 * float(sigma) * float(sigma)))
        w_mat = csr_matrix((wts, (p, q)), shape=(n_pts, n_pts), dtype=np.float64)
        w_mat = w_mat + w_mat.T
    else:
        w_mat = csr_matrix((n_pts, n_pts), dtype=np.float64)
    w_mat.setdiag(1.0)
    row_sums = np.asarray(w_mat.sum(axis=1), dtype=np.float64).ravel()
    return (diags(1.0 / np.maximum(row_sums, 1e-300)) @ w_mat).tocsr()


def _eval_noise_kernel_pairs(
    row_ids: np.ndarray,
    col_ids: np.ndarray,
    vol_shape: Tuple[int, int, int],
    noise_model: NoiseModelV1012,
) -> np.ndarray:
    z, y, x = np.unravel_index(row_ids, vol_shape)
    u, v, w = np.unravel_index(col_ids, vol_shape)
    kind = noise_model.kind
    if kind == "autocov_1d":
        if noise_model.autocov_1d is None:
            raise ValueError("autocov_1d must be provided when kind == 'autocov_1d'")
        kz, ky, kx = noise_model.autocov_1d
        return kz[z - u] * ky[y - v] * kx[x - w]
    if kind == "exp_separable":
        lp = max(float(noise_model.lambda_par), 1e-9)
        lz = max(float(noise_model.lambda_perp), 1e-9)
        return np.exp(-np.abs(z - u) / lz - np.hypot(y - v, x - w) / lp)
    if kind == "gaussian":
        sc = max(float(noise_model.sigma_corr), 1e-9)
        d2 = (z - u) ** 2 + (y - v) ** 2 + (x - w) ** 2
        return np.exp(-d2 / (2.0 * sc * sc))
    raise ValueError(f"Unsupported noise kernel kind: {kind!r}")


def _check_psd_ratio(mat: np.ndarray) -> float:
    sym = 0.5 * (mat + mat.T)
    eigs = np.linalg.eigvalsh(sym)
    emax = float(eigs[-1])
    if not np.isfinite(emax) or emax <= 0.0:
        return -1.0
    return float(eigs[0] / emax)


def _build_1d_kernel_matrix(
    coords: np.ndarray,
    kind: str,
    noise_model: NoiseModelV1012,
    axis: int,
) -> np.ndarray:
    diff = coords[:, None] - coords[None, :]
    if kind == "gaussian":
        sc = max(float(noise_model.sigma_corr), 1e-9)
        return np.exp(-(diff * diff) / (2.0 * sc * sc))
    if kind == "autocov_1d":
        if noise_model.autocov_1d is None:
            raise ValueError("autocov_1d must be provided when kind == 'autocov_1d'")
        ac = np.asarray(noise_model.autocov_1d[axis], dtype=np.float64)
        return ac[diff]
    if kind == "exp_separable" and axis == 0:
        lz = max(float(noise_model.lambda_perp), 1e-9)
        return np.exp(-np.abs(diff) / lz)
    raise ValueError(f"Unsupported separable axis {axis} for kind={kind!r}")


def _active_bbox_for_ops(ops: Sequence[csr_matrix], vol_shape: Tuple[int, int, int]) -> Optional[Tuple[int, int, int, int, int, int]]:
    col_parts = [op.indices for op in ops if op.nnz > 0]
    if not col_parts:
        return None
    cols = np.unique(np.concatenate(col_parts))
    z, y, x = np.unravel_index(cols, vol_shape)
    return int(z.min()), int(z.max()) + 1, int(y.min()), int(y.max()) + 1, int(x.min()), int(x.max()) + 1


def _apply_separable_kernel_batch(
    u: np.ndarray,
    kz: np.ndarray,
    ky: np.ndarray,
    kx: np.ndarray,
) -> np.ndarray:
    # u has shape (..., bz, by, bx); contract along x, y, z cleanly via einsum/tensordot.
    t = np.matmul(u, kx.T)
    t = np.einsum("ij,...jk->...ik", ky, t, optimize=True)
    return np.einsum("ij,...jkl->...ikl", kz, t, optimize=True)


def _contract_ops_gram_separable(
    ops: Sequence[csr_matrix],
    vol_shape: Tuple[int, int, int],
    noise_model: NoiseModelV1012,
    *,
    batch_px: int = 32,
    max_box_vox: int = 60_000,
) -> Optional[np.ndarray]:
    """Compute exact Gram matrix `G[i, j] = sum_p <ops[i][p], K ops[j][p]>` via separable 3D tensor contraction.

    Returns `None` if kernel is non-separable (`exp_separable`) or active bounding box exceeds `max_box_vox`.
    """
    kind = noise_model.kind
    if kind not in ("gaussian", "autocov_1d"):
        return None
    bbox = _active_bbox_for_ops(ops, vol_shape)
    if bbox is None:
        return np.zeros((len(ops), len(ops)), dtype=np.float64)
    z0, z1, y0, y1, x0, x1 = bbox
    bz, by, bx = z1 - z0, y1 - y0, x1 - x0
    n_box = bz * by * bx
    if n_box > max_box_vox:
        return None
    n_tot = len(ops)
    n_px = ops[0].shape[0]
    kz = _build_1d_kernel_matrix(np.arange(z0, z1, dtype=np.int64), kind, noise_model, 0)
    ky = _build_1d_kernel_matrix(np.arange(y0, y1, dtype=np.int64), kind, noise_model, 1)
    kx = _build_1d_kernel_matrix(np.arange(x0, x1, dtype=np.int64), kind, noise_model, 2)

    _, ny, nx = vol_shape
    ny_nx = ny * nx
    g_mat = np.zeros((n_tot, n_tot), dtype=np.float64)

    # Pre-split CSR indices/data into tight bbox local flat coords once per operator.
    op_rowptr = [op.indptr for op in ops]
    op_data = [op.data for op in ops]
    op_loc = []
    for op in ops:
        cols = op.indices
        cz = cols // ny_nx
        rem = cols - cz * ny_nx
        cy = rem // nx
        cx = rem - cy * nx
        op_loc.append(((cz - z0) * (by * bx) + (cy - y0) * bx + (cx - x0)).astype(np.int64))

    # Adaptive batch size so `U` stays under ~16 MB per call.
    b_eff = max(1, min(int(batch_px), int(2_000_000 // max(n_tot * n_box, 1))))
    u_buf = np.empty((n_tot, b_eff, n_box), dtype=np.float64)
    for s0 in range(0, n_px, b_eff):
        s1 = min(s0 + b_eff, n_px)
        nb = s1 - s0
        u_view = u_buf[:, :nb, :]
        u_view.fill(0.0)
        for k in range(n_tot):
            rp = op_rowptr[k]
            loc = op_loc[k]
            dat = op_data[k]
            p0, p1 = int(rp[s0]), int(rp[s1])
            if p1 > p0:
                rows_rel = np.repeat(np.arange(nb, dtype=np.int64), np.diff(rp[s0 : s1 + 1]))
                u_view[k, rows_rel, loc[p0:p1]] += dat[p0:p1]
        v_view = _apply_separable_kernel_batch(u_view.reshape(n_tot * nb, bz, by, bx), kz, ky, kx).reshape(n_tot, nb * n_box)
        u_flat = u_view.reshape(n_tot, nb * n_box)
        g_mat += u_flat @ v_view.T
    return 0.5 * (g_mat + g_mat.T)


def _contract_operator_cov_entry(
    a_csr: csr_matrix,
    b_csr: csr_matrix,
    vol_shape: Tuple[int, int, int],
    noise_model: NoiseModelV1012,
    *,
    chunk_size: int = 250_000,
) -> float:
    if noise_model.kind == "white":
        return float(a_csr.multiply(b_csr).sum())
    if noise_model.kind in ("gaussian", "autocov_1d"):
        gm = _contract_ops_gram_separable((a_csr, b_csr), vol_shape, noise_model)
        if gm is not None:
            return float(gm[0, 1])
    ab = (a_csr.T.tocsr() @ b_csr).tocoo()
    if ab.nnz == 0:
        return 0.0
    if ab.nnz <= chunk_size:
        kval = _eval_noise_kernel_pairs(ab.row, ab.col, vol_shape, noise_model)
        return float(np.dot(ab.data, kval))
    tot = 0.0
    for s0 in range(0, ab.nnz, chunk_size):
        s1 = min(s0 + chunk_size, ab.nnz)
        kval = _eval_noise_kernel_pairs(ab.row[s0:s1], ab.col[s0:s1], vol_shape, noise_model)
        tot += float(np.dot(ab.data[s0:s1], kval))
    return tot


def _build_station_raw_csr(
    ids_2d: np.ndarray,
    wts_2d: np.ndarray,
    mask_2d: np.ndarray,
    n_vox: int,
    *,
    check_row_sum: bool = True,
) -> csr_matrix:
    """Coalesce arbitrary K-tap trilinear/composed stencil weights into `(N_valid, n_vox)` CSR."""
    m = np.asarray(mask_2d, dtype=bool)
    i = np.asarray(ids_2d, dtype=np.int64)[m]
    w = np.asarray(wts_2d, dtype=np.float64)[m]
    if not (np.all(np.isfinite(w)) and float(np.min(w)) > -1e-12):
        raise ValueError("Invalid non-finite or negative stencil weight")
    if bool(np.any((w > 0.0) & ((i < 0) | (i >= n_vox)))):
        raise ValueError("Positive stencil weight references out-of-bounds voxel ID")
    if check_row_sum and i.shape[0] > 0:
        if float(np.max(np.abs(w.sum(axis=-1) - 1.0))) >= 2e-6:
            raise ValueError("Stencil weights do not sum to 1.0 within 2e-6")
    y_idx, t_idx = np.nonzero(w > 0.0)
    return csr_matrix((w[y_idx, t_idx], (y_idx, i[y_idx, t_idx])), shape=(i.shape[0], n_vox), dtype=np.float64)


def compute_exact_smoothed_pair_cov_v1012(
    ids_a_list: Sequence[np.ndarray],
    wts_a_list: Sequence[np.ndarray],
    ids_b_list: Sequence[np.ndarray],
    wts_b_list: Sequence[np.ndarray],
    vol_shape: Tuple[int, int, int],
    mask_2d: np.ndarray,
    noise_model: NoiseModelV1012,
    *,
    sigma_sm: float = 1.35,
    psd_cond_ratio: float = PSD_COND_RATIO_DEFAULT,
) -> dict[str, Any]:
    """Exact marginal covariance for arbitrary-tap (`8/32`/general) smoothed dual-side stations.

    Matches Ada's `full_cov.py` reference (`< 1e-15` abs error), retains all cross-side terms,
    uses zero subsampling, and checks PSD conditioning on `C`, `Sigma_E`, and `Sigma_O`.
    """
    m = np.asarray(mask_2d, dtype=bool)
    n_st = len(ids_a_list)
    if n_st != len(wts_a_list) or n_st != len(ids_b_list) or n_st != len(wts_b_list) or n_st == 0:
        raise ValueError("Mismatched or empty station lists")
    n_px = int(np.count_nonzero(m))
    if n_px == 0:
        raise ValueError("Empty mask_2d")
    shape = tuple(int(v) for v in vol_shape)
    n_vox = int(shape[0] * shape[1] * shape[2])

    s_mat = build_mask_normalized_gaussian_smoother_csr(m, sigma=float(sigma_sm))
    ops: list[csr_matrix] = []
    for ids_k, wts_k in (*zip(ids_a_list, wts_a_list), *zip(ids_b_list, wts_b_list)):
        p_k = _build_station_raw_csr(ids_k, wts_k, m, n_vox, check_row_sum=True)
        ops.append((s_mat @ p_k).tocsr())

    n_tot = len(ops)
    scale = float(noise_model.bg_var) / float(n_px)
    gram = _contract_ops_gram_separable(ops, shape, noise_model) if noise_model.kind in ("gaussian", "autocov_1d") else None
    if gram is not None:
        c_mat = scale * gram
    else:
        c_mat = np.zeros((n_tot, n_tot), dtype=np.float64)
        for i in range(n_tot):
            ai = ops[i]
            for j in range(i + 1):
                val = scale * _contract_operator_cov_entry(ai, ops[j], shape, noise_model)
                c_mat[i, j] = c_mat[j, i] = val

    same = c_mat[:n_st, :n_st] + c_mat[n_st:, n_st:]
    cross = c_mat[:n_st, n_st:] + c_mat[n_st:, :n_st]
    sig_e = 0.25 * (same + cross)
    sig_o = 0.25 * (same - cross)

    r_c = _check_psd_ratio(c_mat)
    r_e = _check_psd_ratio(sig_e)
    r_o = _check_psd_ratio(sig_o)
    min_ratio = min(r_c, r_e, r_o)
    psd_ok = bool(min_ratio >= float(psd_cond_ratio))
    return {
        "cov_full": c_mat,
        "sig_e": sig_e,
        "sig_o": sig_o,
        "psd_ok": psd_ok,
        "min_eig_ratio": min_ratio,
        "eig_ratios": {"full": r_c, "even": r_e, "odd": r_o},
        "abstain_reason": None if psd_ok else ABSTAIN_COV_ILL_CONDITIONED,
        "n_stations": n_st,
        "n_valid_pixels": n_px,
    }


def build_bilinear_resampling_csr(
    rr: np.ndarray,
    cc: np.ndarray,
    ok_mask: np.ndarray,
    src_shape: Tuple[int, int],
    eval_mask: np.ndarray,
) -> csr_matrix:
    """Build exact 4-corner bilinear resampling matrix from flattened `src_shape` to `eval_mask`."""
    h, w = int(src_shape[0]), int(src_shape[1])
    em = np.asarray(eval_mask, dtype=bool)
    ok = np.asarray(ok_mask, dtype=bool)
    if em.shape != ok.shape:
        raise ValueError("eval_mask and ok_mask must have identical shapes")
    use = ok[em]
    n_out = int(np.count_nonzero(em))
    n_in = h * w
    if n_out == 0 or not np.any(use):
        return csr_matrix((n_out, n_in), dtype=np.float64)

    r = np.asarray(rr, dtype=np.float64)[em][use]
    c = np.asarray(cc, dtype=np.float64)[em][use]
    rows_out = np.flatnonzero(use)
    r0 = np.clip(np.floor(r).astype(np.int64), 0, max(h - 2, 0))
    c0 = np.clip(np.floor(c).astype(np.int64), 0, max(w - 2, 0))
    dr = r - r0
    dc = c - c0
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)

    corners = (
        (r0, c0, (1.0 - dr) * (1.0 - dc)),
        (r0, c1, (1.0 - dr) * dc),
        (r1, c0, dr * (1.0 - dc)),
        (r1, c1, dr * dc),
    )
    ri_parts, ci_parts, vi_parts = [], [], []
    for cr, cc_i, cw in corners:
        pos = cw > 0.0
        if np.any(pos):
            ri_parts.append(rows_out[pos])
            ci_parts.append((cr[pos] * w + cc_i[pos]).astype(np.int64))
            vi_parts.append(cw[pos])
    if not ri_parts:
        return csr_matrix((n_out, n_in), dtype=np.float64)
    return csr_matrix(
        (np.concatenate(vi_parts), (np.concatenate(ri_parts), np.concatenate(ci_parts))),
        shape=(n_out, n_in),
        dtype=np.float64,
    )


def _assemble_demixed_2d_to_vox_csr(
    coeffs: Sequence[float],
    ids_list: Sequence[np.ndarray],
    wts_list: Sequence[np.ndarray],
    valid_mask_2d: np.ndarray,
    n_vox: int,
) -> csr_matrix:
    """Build exact signed linear combination `sum_m c_m * station_m` from flattened 2D chart to raw voxels."""
    m = np.asarray(valid_mask_2d, dtype=bool)
    h, w = m.shape
    n_flat = h * w
    ys, xs = np.nonzero(m)
    flat_rows = (ys * w + xs).astype(np.int64)
    out = csr_matrix((n_flat, n_vox), dtype=np.float64)
    for cm, ids_k, wts_k in zip(coeffs, ids_list, wts_list):
        cf = float(cm)
        if abs(cf) == 0.0:
            continue
        ii = np.asarray(ids_k, dtype=np.int64)[ys, xs]
        ww = np.asarray(wts_k, dtype=np.float64)[ys, xs]
        keep = (ii >= 0) & (ww != 0.0)
        py, pt = np.nonzero(keep)
        if py.size == 0:
            continue
        out = out + csr_matrix(
            (cf * ww[py, pt], (flat_rows[py], ii[py, pt])),
            shape=(n_flat, n_vox),
            dtype=np.float64,
        )
    return out.tocsr()


def _exact_operator_variance(
    m_op: csr_matrix,
    vol_shape: Tuple[int, int, int],
    noise_model: NoiseModelV1012,
) -> Tuple[float, float]:
    """Return `(var_uncentered, var_centered)` for `v = M x` with `x ~ (0, bg_var * K)`.

    Uses `E[mean(v^2)] = (bg_var / N) * tr(M K M^T)` and exact mean-subtraction correction
    `E[(mean(v))^2] = (bg_var / N^2) * (1^T M) K (M^T 1)`.
    """
    n_px = m_op.shape[0]
    if n_px == 0:
        return 0.0, 0.0
    bg = float(noise_model.bg_var)
    if noise_model.kind == "white":
        tr_term = float(m_op.multiply(m_op).sum())
        col_sum = np.asarray(m_op.sum(axis=0), dtype=np.float64).ravel()
        mean_term = float(np.dot(col_sum, col_sum))
    elif noise_model.kind in ("gaussian", "autocov_1d"):
        gm = _contract_ops_gram_separable((m_op,), vol_shape, noise_model)
        if gm is not None:
            tr_term = float(gm[0, 0])
            cs_csr = csr_matrix(m_op.sum(axis=0))
            gm_mean = _contract_ops_gram_separable((cs_csr,), vol_shape, noise_model)
            mean_term = float(gm_mean[0, 0]) if gm_mean is not None else 0.0
        else:
            mm = (m_op.T.tocsr() @ m_op).tocoo()
            if mm.nnz == 0:
                return 0.0, 0.0
            tr_term = float(np.dot(mm.data, _eval_noise_kernel_pairs(mm.row, mm.col, vol_shape, noise_model)))
            cs = csr_matrix(m_op.sum(axis=0))
            cmc = (cs.T.tocsr() @ cs).tocoo()
            mean_term = 0.0 if cmc.nnz == 0 else float(np.dot(cmc.data, _eval_noise_kernel_pairs(cmc.row, cmc.col, vol_shape, noise_model)))
    else:
        mm = (m_op.T.tocsr() @ m_op).tocoo()
        if mm.nnz == 0:
            return 0.0, 0.0
        kval = _eval_noise_kernel_pairs(mm.row, mm.col, vol_shape, noise_model)
        tr_term = float(np.dot(mm.data, kval))
        # Exact mean-vector quadratic form using the sparse column sums
        cs = csr_matrix(m_op.sum(axis=0))
        cmc = (cs.T.tocsr() @ cs).tocoo()
        if cmc.nnz == 0:
            mean_term = 0.0
        else:
            mk = _eval_noise_kernel_pairs(cmc.row, cmc.col, vol_shape, noise_model)
            mean_term = float(np.dot(cmc.data, mk))
    v_unc = bg * tr_term / float(n_px)
    v_cen = max(v_unc - bg * mean_term / float(n_px * n_px), 0.0)
    return float(v_unc), float(v_cen)


def compute_exact_demixed_anchor_noise_vars_v1012(
    c_hat: Sequence[float],
    ids_a_outer: Sequence[np.ndarray],
    wts_a_outer: Sequence[np.ndarray],
    ids_b_outer: Sequence[np.ndarray],
    wts_b_outer: Sequence[np.ndarray],
    ma_use: np.ndarray,
    mb_use: np.ndarray,
    rr_b_perp: np.ndarray,
    cc_b_perp: np.ndarray,
    ok_b_perp: np.ndarray,
    rr_a_finv: np.ndarray,
    cc_a_finv: np.ndarray,
    ok_a_finv: np.ndarray,
    m_both: np.ndarray,
    vol_shape: Tuple[int, int, int],
    noise_model: NoiseModelV1012,
    *,
    sigma_sm: float = 1.35,
) -> dict[str, Any]:
    """Exact raw-voxel noise propagation for `LIVE` Siblings 1 (`round10_10:389`) & 2 (`round10_11:312`).

    Propagates the actual signed demixed + bilinearly resampled + mask-smoothed operators:
      - `M_obs = 0.5 * S @ (B_G @ L_B - I_m @ L_A)` -> `(v_n_obs_uncentered, v_n_obs_centered)`
      - `M_res = 0.5 * S @ (B_G @ L_B - B_FinvG @ L_A)` -> `(v_n_res_uncentered, v_n_res_centered)`
    where `L_A`, `L_B` are signed multi-station combinations with `c_hat`.
    """
    shape = tuple(int(v) for v in vol_shape)
    n_vox = int(shape[0] * shape[1] * shape[2])
    mb = np.asarray(m_both, dtype=bool)
    n_px = int(np.count_nonzero(mb))
    if n_px == 0:
        raise ValueError("Empty m_both mask")
    ha, wa = mb.shape
    l_a_flat = _assemble_demixed_2d_to_vox_csr(c_hat, ids_a_outer, wts_a_outer, ma_use, n_vox)
    l_b_flat = _assemble_demixed_2d_to_vox_csr(c_hat, ids_b_outer, wts_b_outer, mb_use, n_vox)

    ys_m, xs_m = np.nonzero(mb)
    sel_a = csr_matrix(
        (np.ones(n_px, dtype=np.float64), (np.arange(n_px, dtype=np.int64), ys_m * wa + xs_m)),
        shape=(n_px, ha * wa),
        dtype=np.float64,
    )
    b_g = build_bilinear_resampling_csr(rr_b_perp, cc_b_perp, ok_b_perp, mb_use.shape, mb)
    b_finv = build_bilinear_resampling_csr(rr_a_finv, cc_a_finv, ok_a_finv, ma_use.shape, mb)
    s_mat = build_mask_normalized_gaussian_smoother_csr(mb, sigma=float(sigma_sm))

    l_a_on_m = (sel_a @ l_a_flat).tocsr()
    l_b_g = (b_g @ l_b_flat).tocsr()
    l_a_finv_g = (b_finv @ l_a_flat).tocsr()

    m_obs = (0.5 * s_mat @ (l_b_g - l_a_on_m)).tocsr()
    m_res = (0.5 * s_mat @ (l_b_g - l_a_finv_g)).tocsr()

    v_obs_unc, v_obs_cen = _exact_operator_variance(m_obs, shape, noise_model)
    v_res_unc, v_res_cen = _exact_operator_variance(m_res, shape, noise_model)
    return {
        "v_n_obs_uncentered": v_obs_unc,
        "v_n_obs_centered": v_obs_cen,
        "v_n_res_uncentered": v_res_unc,
        "v_n_res_centered": v_res_cen,
        "n_valid_pixels": n_px,
        "nnz_obs_per_px": float(m_obs.nnz) / float(n_px),
        "nnz_res_per_px": float(m_res.nnz) / float(n_px),
    }


def _d2_pair_kernel_histograms(
    ids_s0: np.ndarray,
    wts_s0: np.ndarray,
    ids_s1: np.ndarray,
    wts_s1: np.ndarray,
    ids_s2: np.ndarray,
    wts_s2: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    vol_shape: Tuple[int, int, int],
    *,
    max_pairs: int = 1200,
) -> dict[str, Any]:
    """Precompute exact coalesced `(dz, dl)` pairwise weight sums for `d2 = (v0 - 2*v1 + v2)/sqrt(6)`."""
    if ys.size > max_pairs:
        step = max(1, ys.size // max_pairs)
        ys, xs = ys[::step], xs[::step]
    _nz, ny, nx = (int(v) for v in vol_shape)
    inv_s6 = 1.0 / math.sqrt(6.0)

    def _gather(yr: np.ndarray, xr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ii = np.concatenate([ids_s0[yr, xr], ids_s1[yr, xr], ids_s2[yr, xr]], axis=-1).astype(np.int64)
        ww = np.concatenate(
            [wts_s0[yr, xr], -2.0 * wts_s1[yr, xr], wts_s2[yr, xr]], axis=-1
        ).astype(np.float64) * inv_s6
        ww = np.where(ii >= 0, ww, 0.0)
        idx = np.where(ii >= 0, ii, 0)
        return ww, idx // (ny * nx), (idx // nx) % ny, idx % nx

    def _hist_for_shift(dy: int, dx: int, self_only: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        wp, zp, yp, xp = _gather(ys, xs)
        if self_only:
            wq, zq, yq, xq = wp, zp, yp, xp
        else:
            wq, zq, yq, xq = _gather(ys + dy, xs + dx)
        dz = np.abs(zp[:, :, None] - zq[:, None, :])
        dy_m = yp[:, :, None] - yq[:, None, :]
        dx_m = xp[:, :, None] - xq[:, None, :]
        dl2 = dy_m * dy_m + dx_m * dx_m
        d2_tot = dz * dz + dl2
        # Integer-encoded keys: (d2_tot) for isotropic Gaussian, (dz, dl2) for exp_separable
        w_pq = (wp[:, :, None] * wq[:, None, :]).ravel()
        d2_f = d2_tot.ravel()
        nz_m = w_pq != 0.0
        w_pq = w_pq[nz_m]
        d2_f = d2_f[nz_m]
        dz_f = dz.ravel()[nz_m]
        dl2_f = dl2.ravel()[nz_m]
        max_d2 = int(d2_f.max()) if d2_f.size else 0
        h_iso = np.bincount(d2_f, weights=w_pq, minlength=max_d2 + 1) / float(ys.size)
        # Compact unique (dz, dl2) aggregation for exp_separable evaluation
        max_dl2 = int(dl2_f.max()) + 1 if dl2_f.size else 1
        key = dz_f * max_dl2 + dl2_f
        uk, inv = np.unique(key, return_inverse=True)
        uw = np.bincount(inv, weights=w_pq) / float(ys.size)
        udz = (uk // max_dl2).astype(np.float64)
        udl = np.sqrt((uk % max_dl2).astype(np.float64))
        return h_iso, udz, udl, uw

    # Expect caller passes interior pairs valid for `(0, 0)`, `(0, 1)`, `(1, 0)`, `(0, 2)`, `(2, 0)`.
    h0 = _hist_for_shift(0, 0, self_only=True)
    h1x = _hist_for_shift(0, 1, self_only=False)
    h2x = _hist_for_shift(0, 2, self_only=False)
    return {"h0": h0, "h1": h1x, "h2": h2x, "n_pairs": int(ys.size)}


def _eval_hist_iso_gauss(h_iso: np.ndarray, sigma_corr: float) -> float:
    d2 = np.arange(h_iso.size, dtype=np.float64)
    if sigma_corr <= 0.0:
        return float(h_iso[0])
    return float(np.dot(h_iso, np.exp(-d2 / (2.0 * sigma_corr * sigma_corr))))


def _eval_hist_exp_sep(udz: np.ndarray, udl: np.ndarray, uw: np.ndarray, lam: float) -> float:
    if lam <= 0.0:
        return float(np.sum(uw[(udz == 0.0) & (udl == 0.0)]))
    return float(np.dot(uw, np.exp(-(udz + udl) / lam)))


def estimate_raw_3d_noise_stencil_aware_v1012(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    ids0: np.ndarray,
    wts0: np.ndarray,
    ids1: np.ndarray,
    wts1: np.ndarray,
    ids2: np.ndarray,
    wts2: np.ndarray,
    independent_mask_2d: np.ndarray,
    scored_target_raw_ids: np.ndarray,
    vol_shape: Tuple[int, int, int],
    *,
    min_independent_px: int = 64,
    white_z_thr: float = 2.5,
    max_gof_mismatch: float = 0.28,
) -> dict[str, Any]:
    """Deployable independent-support, stencil-aware raw 3D noise estimator (zero generator labels!).

    Strictly removes any pixel in `independent_mask_2d` whose `d2` raw voxel IDs overlap
    `scored_target_raw_ids`. Forward-models candidate raw 3D noise kernels (`white`, `gaussian`,
    `exp_separable`) through the EXACT known `d2` trilinear stencils to match `(r_lat1, r_lat2)`
    and invert `bg_var_hat = var_d2_obs / var_factor_d2(stencils, K_hat)`.
    """
    m_in = np.asarray(independent_mask_2d, dtype=bool)
    f0 = np.asarray(v0, dtype=np.float64)
    f1 = np.asarray(v1, dtype=np.float64)
    f2 = np.asarray(v2, dtype=np.float64)
    m_fin = m_in & np.isfinite(f0) & np.isfinite(f1) & np.isfinite(f2)
    ys_all, xs_all = np.nonzero(m_fin)
    if ys_all.size < min_independent_px:
        return {"identifiable": False, "reason": ABSTAIN_NOISE_INSUFFICIENT_SUPPORT, "n_independent_px": int(ys_all.size)}

    # Enforce strict raw voxel-ID disjointness against scored target patch!
    if scored_target_raw_ids.size > 0:
        i_cat = np.concatenate([ids0[ys_all, xs_all], ids1[ys_all, xs_all], ids2[ys_all, xs_all]], axis=-1)
        bad = np.isin(i_cat, scored_target_raw_ids).any(axis=-1)
        keep_m = np.zeros_like(m_fin)
        keep_m[ys_all[~bad], xs_all[~bad]] = True
    else:
        keep_m = m_fin

    n_indep = int(np.count_nonzero(keep_m))
    if n_indep < min_independent_px:
        return {"identifiable": False, "reason": ABSTAIN_NOISE_INSUFFICIENT_SUPPORT, "n_independent_px": n_indep}

    d2 = (f0 - 2.0 * f1 + f2) / math.sqrt(6.0)
    vals = d2[keep_m]
    mu = float(np.mean(vals))
    var_d2 = float(np.var(vals))
    if not np.isfinite(var_d2) or var_d2 <= 1e-12:
        return {"identifiable": False, "reason": ABSTAIN_NOISE_NONPOSITIVE_VAR, "n_independent_px": n_indep}
    dc = d2 - mu

    # Empirical lag-1 and lag-2 correlations computed SEPARATELY along X and Y axes
    # (prevents anisotropic papyrus fibers/stripes from cancelling out when pooled!).
    def _lag_corr_axis(step: int, axis: str) -> Tuple[float, int]:
        if axis == "x":
            m_ax = keep_m[:, :-step] & keep_m[:, step:]
            if not np.any(m_ax):
                return float("nan"), 0
            a, b = dc[:, :-step][m_ax], dc[:, step:][m_ax]
        else:
            m_ax = keep_m[:-step, :] & keep_m[step:, :]
            if not np.any(m_ax):
                return float("nan"), 0
            a, b = dc[:-step, :][m_ax], dc[step:, :][m_ax]
        cnt = int(a.size)
        den_a = float(np.sum(a * a))
        den_b = float(np.sum(b * b))
        if cnt < 32 or den_a <= 1e-18 or den_b <= 1e-18:
            return float("nan"), cnt
        return float(np.sum(a * b) / math.sqrt(den_a * den_b)), cnt

    r1x, n1x = _lag_corr_axis(1, "x")
    r1y, n1y = _lag_corr_axis(1, "y")
    r2x, n2x = _lag_corr_axis(2, "x")
    r2y, n2y = _lag_corr_axis(2, "y")
    if not all(np.isfinite(v) for v in (r1x, r1y, r2x, r2y)) or min(n1x, n1y, n2x, n2y) < 32:
        return {"identifiable": False, "reason": ABSTAIN_NOISE_INSUFFICIENT_SUPPORT, "n_independent_px": n_indep}

    aniso_r1 = abs(r1x - r1y)
    aniso_r2 = abs(r2x - r2y)
    if max(aniso_r1, aniso_r2) > float(max_gof_mismatch):
        return {
            "identifiable": False,
            "reason": ABSTAIN_NOISE_UNIDENTIFIED_MISMATCH,
            "r1x": round(r1x, 4),
            "r1y": round(r1y, 4),
            "r2x": round(r2x, 4),
            "r2y": round(r2y, 4),
            "n_independent_px": n_indep,
        }

    r1_obs = 0.5 * (r1x + r1y)
    r2_obs = 0.5 * (r2x + r2y)
    n1 = n1x + n1y

    # Build exact stencil histograms on valid lag-2 horizontal interior pairs.
    m_p2 = keep_m[:, :-2] & keep_m[:, 1:-1] & keep_m[:, 2:]
    py, px = np.nonzero(m_p2)
    if py.size < 32:
        return {"identifiable": False, "reason": ABSTAIN_NOISE_INSUFFICIENT_SUPPORT, "n_independent_px": n_indep}
    hh = _d2_pair_kernel_histograms(ids0, wts0, ids1, wts1, ids2, wts2, py, px, vol_shape)
    h0_iso, h0_dz, h0_dl, h0_w = hh["h0"]
    h1_iso, h1_dz, h1_dl, h1_w = hh["h1"]
    h2_iso, h2_dz, h2_dl, h2_w = hh["h2"]

    # White-noise prediction through the EXACT known trilinear d2 stencil (fixes half_way bias!)
    s0_w = _eval_hist_iso_gauss(h0_iso, 0.0)
    r1_w = _eval_hist_iso_gauss(h1_iso, 0.0) / max(s0_w, 1e-12)
    r2_w = _eval_hist_iso_gauss(h2_iso, 0.0) / max(s0_w, 1e-12)
    # Approximate SE of pooled lag-1 correlation under white null (effective independent pairs ~ n1 / 2)
    se_r1 = 1.0 / math.sqrt(max(0.5 * float(n1), 16.0))
    if r1_obs < r1_w - float(white_z_thr) * se_r1:
        return {
            "identifiable": False,
            "reason": ABSTAIN_NOISE_UNIDENTIFIED_MISMATCH,
            "r1_obs": round(r1_obs, 4),
            "r2_obs": round(r2_obs, 4),
            "r1_white": round(r1_w, 4),
            "n_independent_px": n_indep,
        }
    if r1_obs <= r1_w + float(white_z_thr) * se_r1 and abs(r2_obs - r2_w) <= float(max_gof_mismatch):
        bg_hat = var_d2 / max(s0_w, 1e-12)
        return {
            "identifiable": True,
            "reason": None,
            "noise_model": NoiseModelV1012(kind="white", bg_var=float(bg_hat)),
            "bg_var_hat": float(bg_hat),
            "r1_obs": round(r1_obs, 4),
            "r2_obs": round(r2_obs, 4),
            "r1_pred": round(r1_w, 4),
            "r2_pred": round(r2_w, 4),
            "fit_err": round(float(math.hypot(r1_obs - r1_w, r2_obs - r2_w)), 4),
            "var_factor_d2": round(float(s0_w), 4),
            "n_independent_px": n_indep,
        }

    # Jointly fit isotropic Gaussian vs separable exponential against `(r1_obs, r2_obs)`
    best_g = (float("inf"), 0.0, 0.0, 0.0, 1.0)
    for sc in _SIGMA_CORR_GRID:
        s0 = _eval_hist_iso_gauss(h0_iso, float(sc))
        if s0 <= 1e-12:
            continue
        p1 = _eval_hist_iso_gauss(h1_iso, float(sc)) / s0
        p2 = _eval_hist_iso_gauss(h2_iso, float(sc)) / s0
        err = math.hypot(r1_obs - p1, r2_obs - p2)
        if err < best_g[0]:
            best_g = (err, float(sc), p1, p2, s0)

    best_e = (float("inf"), 0.0, 0.0, 0.0, 1.0)
    for lm in _LAMBDA_EXP_GRID:
        s0 = _eval_hist_exp_sep(h0_dz, h0_dl, h0_w, float(lm))
        if s0 <= 1e-12:
            continue
        p1 = _eval_hist_exp_sep(h1_dz, h1_dl, h1_w, float(lm)) / s0
        p2 = _eval_hist_exp_sep(h2_dz, h2_dl, h2_w, float(lm)) / s0
        err = math.hypot(r1_obs - p1, r2_obs - p2)
        if err < best_e[0]:
            best_e = (err, float(lm), p1, p2, s0)

    err_g, sc_g, p1_g, p2_g, s0_g = best_g
    err_e, lm_e, p1_e, p2_e, s0_e = best_e
    if min(err_g, err_e) > float(max_gof_mismatch):
        return {
            "identifiable": False,
            "reason": ABSTAIN_NOISE_UNIDENTIFIED_MISMATCH,
            "r1_obs": round(r1_obs, 4),
            "r2_obs": round(r2_obs, 4),
            "best_gauss_err": round(err_g, 4),
            "best_exp_err": round(err_e, 4),
            "n_independent_px": n_indep,
        }

    if err_g <= err_e:
        bg_hat = var_d2 / max(s0_g, 1e-12)
        nm = NoiseModelV1012(kind="gaussian", bg_var=float(bg_hat), sigma_corr=sc_g)
        chosen_err, p1_c, p2_c, vf_c = err_g, p1_g, p2_g, s0_g
    else:
        bg_hat = var_d2 / max(s0_e, 1e-12)
        nm = NoiseModelV1012(kind="exp_separable", bg_var=float(bg_hat), lambda_par=lm_e, lambda_perp=lm_e)
        chosen_err, p1_c, p2_c, vf_c = err_e, p1_e, p2_e, s0_e

    return {
        "identifiable": True,
        "reason": None,
        "noise_model": nm,
        "bg_var_hat": float(bg_hat),
        "r1_obs": round(r1_obs, 4),
        "r2_obs": round(r2_obs, 4),
        "r1_pred": round(p1_c, 4),
        "r2_pred": round(p2_c, 4),
        "fit_err": round(chosen_err, 4),
        "var_factor_d2": round(float(vf_c), 4),
        "n_independent_px": n_indep,
    }


def evaluate_stage6_profile_v1012(
    Es_mat: np.ndarray,
    Os_mat: np.ndarray,
    ids_a_list: Sequence[np.ndarray],
    wts_a_list: Sequence[np.ndarray],
    yb_ids_list: Sequence[np.ndarray],
    yb_wts_list: Sequence[np.ndarray],
    mid0_um: np.ndarray,
    n_common_0: np.ndarray,
    vol_shape: Tuple[int, int, int],
    pitch_um: float,
    common_m: np.ndarray,
    origin_local: np.ndarray,
    sig_e: np.ndarray,
    sig_o: np.ndarray,
    *,
    sig_sm: float = 1.35,
    w_grid: Optional[np.ndarray] = None,
    gof_max: float = 2.5,
    adm_rss_z_mult: float = 2.0,
    odd_sig_z_thr: float = 1.35,
    odd_collapse_ratio: float = 0.55,
    even_persist_z_thr: float = 2.5,
    psd_cond_ratio: float = PSD_COND_RATIO_DEFAULT,
    precomputed_G_by_w: Optional[Sequence[np.ndarray]] = None,
) -> dict[str, Any]:
    """Full Stage-6 profile GOF & admissible-width loss-curve evaluator (`5/4/3`-station safe)."""
    wg = np.asarray(r10_8.PROFILE_W_GRID_10_8 if w_grid is None else w_grid, dtype=np.float64)
    n_st = Es_mat.shape[0]
    n_common = int(np.count_nonzero(common_m))
    re = _check_psd_ratio(sig_e)
    ro = _check_psd_ratio(sig_o)
    if min(re, ro) < float(psd_cond_ratio):
        return {
            "psd_ok": False,
            "abstain_reason": ABSTAIN_COV_ILL_CONDITIONED,
            "eig_ratios": {"even": re, "odd": ro},
            "n_stations": n_st,
        }

    se_inv = np.linalg.inv(sig_e)
    so_inv = np.linalg.inv(sig_o)
    ones_s = np.ones(n_st, dtype=np.float64)
    dof_fac = max(float(n_st - 1), 1.0)
    z_even = np.array([float(np.var(Es_mat[k])) / max(float(sig_e[k, k]), 1e-12) for k in range(n_st)])
    z_odd = np.array([float(np.var(Os_mat[k])) / max(float(sig_o[k, k]), 1e-12) for k in range(n_st)])

    e_mean = (ones_s @ se_inv @ Es_mat) / max(float(ones_s @ se_inv @ ones_s), 1e-12)
    e_res = Es_mat - e_mean[None, :]
    gof_even_joint = float(np.mean(np.sum(e_res * (se_inv @ e_res), axis=0))) / dof_fac
    gof_even_diag = float(np.mean(np.sum((e_res ** 2) / np.maximum(np.diag(sig_e)[:, None], 1e-12), axis=0))) / dof_fac

    chi2_w = np.empty(wg.size, dtype=np.float64)
    for wi, w_val in enumerate(wg):
        if precomputed_G_by_w is not None:
            g_w = precomputed_G_by_w[wi]
        else:
            wf = float(w_val)
            pa_rows = [
                r10_10._stencil_avg_logistic_p(
                    ids_a_list[k], wts_a_list[k], mid0_um, n_common_0, vol_shape, pitch_um, common_m, wf, origin_local
                )
                for k in range(n_st)
            ]
            pb_rows = [
                r10_10._stencil_avg_logistic_p(
                    yb_ids_list[k], yb_wts_list[k], mid0_um, n_common_0, vol_shape, pitch_um, common_m, wf, origin_local
                )
                for k in range(n_st)
            ]
            g_w = np.stack(pb_rows, axis=0) - np.stack(pa_rows, axis=0)
        sg = so_inv @ g_w
        d_hat = np.sum(sg * Os_mat, axis=0) / np.maximum(np.sum(g_w * sg, axis=0), 1e-12)
        res_o = Os_mat - g_w * d_hat[None, :]
        chi2_w[wi] = float(np.mean(np.sum(res_o * (so_inv @ res_o), axis=0))) / dof_fac

    best_i = int(np.argmin(chi2_w))
    w_hat = float(wg[best_i])
    gof_odd_joint = float(chi2_w[best_i])
    n_eff_prof = max(float(n_common) / (2.0 * math.pi * float(sig_sm) * float(sig_sm)), 4.0)
    tol_chi2 = float(adm_rss_z_mult) * math.sqrt(2.0 / max(n_eff_prof * max(n_st - 1, 1), 4.0))
    adm_idx = np.where(chi2_w <= chi2_w[best_i] + tol_chi2)[0]
    w_lo = float(wg[int(adm_idx.min())])
    w_hi = float(wg[int(adm_idx.max())])
    w_adm = sorted({float(wg[int(i)]) for i in adm_idx})

    nonmono_collapse = bool(
        (z_odd[0] > odd_sig_z_thr)
        and (n_st >= 2)
        and (z_odd[1] < odd_collapse_ratio * z_odd[0])
        and (z_even[1] > even_persist_z_thr)
    )
    even_nonconst = bool(gof_even_joint > gof_max)
    odd_mismatch = bool((n_st >= 3) and (gof_odd_joint > gof_max))
    pure_even = bool(float(np.max(z_odd)) <= odd_sig_z_thr)

    if pure_even:
        exit_flag = "PURE_EVEN"
    elif nonmono_collapse:
        exit_flag = "NONMONOTONE_ODD_COLLAPSE"
    elif even_nonconst:
        exit_flag = "EVEN_NONCONSTANT"
    elif odd_mismatch:
        exit_flag = "ODD_MODEL_MISMATCH"
    else:
        exit_flag = "PASS"

    return {
        "psd_ok": True,
        "abstain_reason": None,
        "n_stations": n_st,
        "n_common_pixels": n_common,
        "eig_ratios": {"even": re, "odd": ro},
        "gof_even_joint": gof_even_joint,
        "gof_even_diag": gof_even_diag,
        "gof_odd_joint": gof_odd_joint,
        "z_even": z_even.tolist(),
        "z_odd": z_odd.tolist(),
        "w_grid": wg.tolist(),
        "chi2_w": chi2_w.tolist(),
        "tol_chi2": float(tol_chi2),
        "w_hat": w_hat,
        "w_lo": w_lo,
        "w_hi": w_hi,
        "w_admissible_all": w_adm,
        "hits_lo_boundary": bool(int(adm_idx.min()) == 0),
        "hits_hi_boundary": bool(int(adm_idx.max()) == wg.size - 1),
        "exit_flag": exit_flag,
    }
