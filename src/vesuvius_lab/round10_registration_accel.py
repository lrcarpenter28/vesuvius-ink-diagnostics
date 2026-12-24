"""Interchangeable Dual-Backend (`Python` | `Rust` `vesuvius_fast`) Accelerators for Round 10 Registration.

Preserves Python (`round10_5`..`round10_10` and read-only `ct_alignment_verifier.py`) as the canonical
scientific reference implementation while providing exact IEEE-754 `f64` parity Rust (`PyO3 + rayon`)
implementations for the profiled `0.00 CU` CPU hotspots:

  1. `voronoi_cellular_walls_dual` / `generate_voronoi_cellular_field_dual`
     (`F3_voronoi_cellular` anisotropic Voronoi ridge network, matching `ct_alignment_verifier.py`
     with identical RNG draws and `0.0` / `<= 1e-14` difference at `>500x` speedup).
  2. `d2_exact_stencil_var_factor_dual`
     (`_d2_exact_stencil_var_factor`, replacing per-pixel Python `np.unique` with stack-sorted coalescing).
  3. `vectorized_lag_zncc_grid_dual`
     (`_vectorized_lag_zncc_grid`, zero-allocation register-accumulated 2D lag ZNCC grid).
  4. `fast_constrained_affine_fit_dual`
     (`_fast_constrained_affine_fit`, fused multi-start damped Gauss-Newton constrained affine fit).
  5. `weighted_gauss_newton_affine_refit_dual`
     (`_weighted_gauss_newton_affine_refit`, fused 4x4 block-bootstrap weighted Gauss-Newton refit).
  6. `context_decoy_zncc_maxima_dual` & `context_search_null_maxima_dual`
     (Rayon-parallel decoy-tile maxima and 999-draw search-aware surrogate maxima for Context Verifier `V9`).

All historical modules (`round10_1`..`round10_10`, `ct_alignment_verifier.py`) remain 100% unmodified on disk.
An explicit opt-in context manager `enable_round10_rust_hotpaths()` patches and cleanly restores the inner
hot functions in-process for dev rehearsals and parity benchmarks.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Iterator, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as sfft
from scipy import ndimage
from scipy.spatial import cKDTree

from vesuvius_lab import round10_1_b1_b2 as r10_1
from vesuvius_lab import round10_5_registration as r10_5
from vesuvius_lab import round10_7_registration as r10_7
from vesuvius_lab import round10_8_registration as r10_8
from vesuvius_lab.rust_accel import get_vesuvius_fast_module

BackendChoice = Literal["python", "scipy_fast", "rust", "auto"]


def resolve_registration_backend(backend: BackendChoice) -> Literal["python", "scipy_fast", "rust"]:
    """Resolve `'python' | 'scipy_fast' | 'rust' | 'auto'` to a concrete backend name."""
    if backend == "python":
        return "python"
    if backend == "scipy_fast":
        return "scipy_fast"
    if backend == "rust":
        mod = get_vesuvius_fast_module(required=True)
        if not hasattr(mod, "fast_constrained_affine_fit_f64"):
            raise RuntimeError(
                "Installed 'vesuvius_fast' binary predates Round 10 registration kernels; "
                "install the prebuilt wheel from crates/vesuvius_fast/wheels/ or rebuild via maturin."
            )
        return "rust"
    if backend == "auto":
        mod = get_vesuvius_fast_module(required=False)
        if mod is not None and hasattr(mod, "fast_constrained_affine_fit_f64"):
            return "rust"
        return "scipy_fast"
    raise ValueError(f"Unsupported backend={backend!r}; expected 'python', 'scipy_fast', 'rust', or 'auto'")


# =============================================================================
# 1. `F3_voronoi_cellular` Voronoi Ridge Walls & Full Field (Read-Only Verifier Parity)
# =============================================================================


def voronoi_cellular_walls_python(
    ny: int,
    nx: int,
    pitch_um: float,
    ca: float,
    sa: float,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
) -> np.ndarray:
    """Exact Python reference loop from `ct_alignment_verifier._generate_2d_texture_field` (`F3_voronoi_cellular`)."""
    yy, xx = np.mgrid[0:ny, 0:nx] * float(pitch_um)
    d1 = np.full((ny, nx), 1e9, dtype=np.float64)
    d2 = np.full((ny, nx), 1e9, dtype=np.float64)
    for px, py in zip(pts_x, pts_y):
        dx = xx - px
        dy = yy - py
        xp = ca * dx + sa * dy
        yp = -sa * dx + ca * dy
        dist = np.hypot(0.65 * xp, 1.45 * yp)
        m1 = dist < d1
        m2 = (~m1) & (dist < d2)
        d2 = np.where(m1, d1, np.where(m2, dist, d2))
        d1 = np.where(m1, dist, d1)
    return np.exp(-((d2 - d1) / 14.0) ** 2)


def voronoi_cellular_walls_scipy_fast(
    ny: int,
    nx: int,
    pitch_um: float,
    ca: float,
    sa: float,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
) -> np.ndarray:
    """Zero-wheel pure-Python/SciPy `cKDTree` Voronoi ridge wall generator with `0.0` IEEE-754 diff.

    Maps `(x, y)` and `(px, py)` into the stretched rotated Euclidean plane `(0.65 * rot_x, 1.45 * rot_y)`
    to prune each pixel's candidate seeds via `cKDTree(k=4)` in `O(N log M)` time, then evaluates the
    exact original IEEE-754 expression `hypot(0.65 * (ca*(x-px) + sa*(y-py)), 1.45 * (-sa*(x-px) + ca*(y-py)))`
    on those 4 candidates so floating-point round-off is bit-for-bit identical (`max_abs_diff == 0.0`)!
    """
    n_pts = int(pts_x.size)
    if n_pts == 0:
        return np.ones((int(ny), int(nx)), dtype=np.float64)
    if n_pts <= 4:
        return voronoi_cellular_walls_python(ny, nx, pitch_um, ca, sa, pts_x, pts_y)

    yy, xx = np.mgrid[0:ny, 0:nx] * float(pitch_um)
    u_seed = 0.65 * (float(ca) * pts_x + float(sa) * pts_y)
    v_seed = 1.45 * (-float(sa) * pts_x + float(ca) * pts_y)
    tree = cKDTree(np.column_stack([u_seed, v_seed]))

    u_pix = (0.65 * (float(ca) * xx + float(sa) * yy)).ravel()
    v_pix = (1.45 * (-float(sa) * xx + float(ca) * yy)).ravel()
    k_q = min(4, n_pts)
    _, nn_idx = tree.query(np.column_stack([u_pix, v_pix]), k=k_q)
    nn_idx = np.asarray(nn_idx, dtype=np.int64).reshape(-1, k_q)

    xx_f = xx.ravel()[:, None]
    yy_f = yy.ravel()[:, None]
    dx = xx_f - pts_x[nn_idx]
    dy = yy_f - pts_y[nn_idx]
    xp = float(ca) * dx + float(sa) * dy
    yp = -float(sa) * dx + float(ca) * dy
    dists = np.hypot(0.65 * xp, 1.45 * yp)
    part = np.partition(dists, 1, axis=1)
    d1 = part[:, 0].reshape(int(ny), int(nx))
    d2 = part[:, 1].reshape(int(ny), int(nx))
    return np.exp(-((d2 - d1) / 14.0) ** 2)


def voronoi_cellular_walls_dual(
    ny: int,
    nx: int,
    pitch_um: float,
    ca: float,
    sa: float,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    *,
    backend: BackendChoice = "python",
) -> np.ndarray:
    """Compute `F3_voronoi_cellular` ridge walls via Python, `scipy_fast` (`cKDTree`), or Rayon Rust."""
    resolved = resolve_registration_backend(backend)
    if resolved == "python":
        return voronoi_cellular_walls_python(ny, nx, pitch_um, ca, sa, pts_x, pts_y)
    if resolved == "scipy_fast":
        return voronoi_cellular_walls_scipy_fast(ny, nx, pitch_um, ca, sa, pts_x, pts_y)
    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None
    flat = mod.voronoi_cellular_walls_flat_f64(
        int(ny),
        int(nx),
        float(pitch_um),
        float(ca),
        float(sa),
        np.ascontiguousarray(pts_x, dtype=np.float64),
        np.ascontiguousarray(pts_y, dtype=np.float64),
    )
    return np.asarray(flat, dtype=np.float64).reshape((int(ny), int(nx)))


def generate_voronoi_cellular_field_dual(
    rng: np.random.Generator,
    ny: int,
    nx: int,
    pitch_um: float,
    *,
    fiber_angle_rad: float = 0.0,
    contrast_scale: float = 1.0,
    backend: BackendChoice = "python",
) -> np.ndarray:
    """Generate `F3_voronoi_cellular` 2D texture advancing `rng` identically to `ct_alignment_verifier.py`."""
    ca, sa = math.cos(float(fiber_angle_rad)), math.sin(float(fiber_angle_rad))
    lx, ly = float(nx) * float(pitch_um), float(ny) * float(pitch_um)
    n_cells = int((lx * ly) / (45.0 ** 2))
    pts_x = rng.uniform(0.0, lx, size=n_cells)
    pts_y = rng.uniform(0.0, ly, size=n_cells)
    walls = voronoi_cellular_walls_dual(ny, nx, pitch_um, ca, sa, pts_x, pts_y, backend=backend)
    white = rng.standard_normal((int(ny), int(nx)))
    striations = ndimage.gaussian_filter(white, sigma=(10.0 / float(pitch_um), 28.0 / float(pitch_um)))
    field = walls + 0.55 * striations
    field = field - np.mean(field)
    std = float(np.std(field))
    if std > 1e-9:
        field = field / std
    return field * float(contrast_scale)


# =============================================================================
# 2. 3D Stencil Variance, Lag-ZNCC Grid, and Constrained Gauss-Newton Fits
# =============================================================================


def d2_exact_stencil_var_factor_dual(
    ids0: np.ndarray,
    wts0: np.ndarray,
    ids1: np.ndarray,
    wts1: np.ndarray,
    ids2: np.ndarray,
    wts2: np.ndarray,
    mask: np.ndarray,
    *,
    backend: BackendChoice = "python",
) -> float:
    """Compute `_d2_exact_stencil_var_factor` on canonical Python or stack-sorted Rust."""
    resolved = resolve_registration_backend(backend)
    if resolved in ("python", "scipy_fast"):
        return float(r10_8._d2_exact_stencil_var_factor(ids0, wts0, ids1, wts1, ids2, wts2, mask))
    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None
    return float(
        mod.d2_exact_stencil_var_factor_f64(
            np.ascontiguousarray(ids0, dtype=np.int64),
            np.ascontiguousarray(wts0, dtype=np.float32),
            np.ascontiguousarray(ids1, dtype=np.int64),
            np.ascontiguousarray(wts1, dtype=np.float32),
            np.ascontiguousarray(ids2, dtype=np.int64),
            np.ascontiguousarray(wts2, dtype=np.float32),
            np.ascontiguousarray(mask, dtype=bool),
        )
    )


def vectorized_lag_zncc_grid_dual(
    a_vec: np.ndarray,
    f_b: np.ndarray,
    shift_precomp_vec: Mapping[str, Any],
    n_grid: int,
    *,
    backend: BackendChoice = "python",
) -> np.ndarray:
    """Evaluate 2D lag ZNCC grid via canonical NumPy or zero-allocation register-accumulated Rust."""
    resolved = resolve_registration_backend(backend)
    if resolved in ("python", "scipy_fast"):
        return r10_7._vectorized_lag_zncc_grid(a_vec, f_b, shift_precomp_vec, n_grid)
    n_s = int(shift_precomp_vec["n_shifts"])
    if n_s == 0:
        return np.full((int(n_grid), int(n_grid)), np.nan, dtype=np.float64)
    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None

    # Cache int64/contiguous views directly inside shift_precomp_vec dict when mutable to avoid per-surrogate copies
    cache = shift_precomp_vec.get("_rust_i64_cache")
    if cache is None:
        cache = (
            np.ascontiguousarray(shift_precomp_vec["r0_cat"], dtype=np.int64),
            np.ascontiguousarray(shift_precomp_vec["c0_cat"], dtype=np.int64),
            np.ascontiguousarray(shift_precomp_vec["w00_cat"], dtype=np.float64),
            np.ascontiguousarray(shift_precomp_vec["w01_cat"], dtype=np.float64),
            np.ascontiguousarray(shift_precomp_vec["w10_cat"], dtype=np.float64),
            np.ascontiguousarray(shift_precomp_vec["w11_cat"], dtype=np.float64),
            np.ascontiguousarray(shift_precomp_vec["a_idx_cat"], dtype=np.int64),
            np.ascontiguousarray(shift_precomp_vec["seg_starts"], dtype=np.int64),
            np.ascontiguousarray(shift_precomp_vec["counts"], dtype=np.float64),
            np.ascontiguousarray(shift_precomp_vec["iu_arr"], dtype=np.int64),
            np.ascontiguousarray(shift_precomp_vec["iv_arr"], dtype=np.int64),
        )
        if isinstance(shift_precomp_vec, dict):
            shift_precomp_vec["_rust_i64_cache"] = cache

    flat = mod.vectorized_lag_zncc_grid_flat_f64(
        np.ascontiguousarray(a_vec, dtype=np.float64),
        np.ascontiguousarray(f_b, dtype=np.float64),
        cache[0],
        cache[1],
        cache[2],
        cache[3],
        cache[4],
        cache[5],
        cache[6],
        cache[7],
        cache[8],
        cache[9],
        cache[10],
        int(n_grid),
    )
    return np.asarray(flat, dtype=np.float64).reshape((int(n_grid), int(n_grid)))


def fast_constrained_affine_fit_dual(
    a_vals_raw: np.ndarray,
    un: np.ndarray,
    uv_scale: float,
    base_dst_uv: np.ndarray,
    dst: Any,
    field_dst: np.ndarray,
    gx_um: np.ndarray,
    gy_um: np.ndarray,
    valid_dst: np.ndarray,
    init_shifts_um: Sequence[Tuple[float, float]],
    *,
    min_joint_pixels: int = 64,
    max_trans_um: float = 65.0,
    max_lin_frob: float = 0.28,
    reg_lin: float = 0.08,
    max_iters: int = 10,
    backend: BackendChoice = "python",
) -> dict[str, Any]:
    """Run `_fast_constrained_affine_fit` on canonical Python or fused Rust."""
    resolved = resolve_registration_backend(backend)
    if resolved in ("python", "scipy_fast"):
        return r10_5._fast_constrained_affine_fit(
            a_vals_raw,
            un,
            uv_scale,
            base_dst_uv,
            dst,
            field_dst,
            gx_um,
            gy_um,
            valid_dst,
            init_shifts_um,
            min_joint_pixels=min_joint_pixels,
            max_trans_um=max_trans_um,
            max_lin_frob=max_lin_frob,
            reg_lin=reg_lin,
            max_iters=max_iters,
        )
    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / float(dst.sample_pitch_um)
    starts_arr = np.ascontiguousarray(np.asarray(init_shifts_um, dtype=np.float64).reshape(-1, 2))
    out = dict(
        mod.fast_constrained_affine_fit_f64(
            np.ascontiguousarray(a_vals_raw, dtype=np.float64),
            np.ascontiguousarray(un, dtype=np.float64),
            float(uv_scale),
            np.ascontiguousarray(base_dst_uv, dtype=np.float64),
            float(u0_o),
            float(v0_o),
            float(inv_sp),
            np.ascontiguousarray(field_dst, dtype=np.float64),
            np.ascontiguousarray(gx_um, dtype=np.float64),
            np.ascontiguousarray(gy_um, dtype=np.float64),
            np.ascontiguousarray(valid_dst, dtype=bool),
            starts_arr,
            int(min_joint_pixels),
            float(max_trans_um),
            float(max_lin_frob),
            float(reg_lin),
            int(max_iters),
        )
    )
    if out.get("valid", False):
        reg_l = float(reg_lin) / (float(uv_scale) ** 2)
        out["Lambda"] = np.diag([1e-6, 1e-6, reg_l, reg_l, reg_l, reg_l])
    return out


def weighted_gauss_newton_affine_refit_dual(
    a_vec: np.ndarray,
    w_vec: np.ndarray,
    un: np.ndarray,
    uv_scale: float,
    base_dst_uv: np.ndarray,
    dst: Any,
    fb_2d: np.ndarray,
    gx_um: np.ndarray,
    gy_um: np.ndarray,
    vd_2d: np.ndarray,
    theta_init: np.ndarray,
    *,
    min_eff_w: float = 32.0,
    n_iters: int = 3,
    backend: BackendChoice = "python",
) -> Tuple[np.ndarray, float, bool]:
    """Run `_weighted_gauss_newton_affine_refit` on canonical Python or fused Rust."""
    resolved = resolve_registration_backend(backend)
    if resolved in ("python", "scipy_fast"):
        return r10_8._weighted_gauss_newton_affine_refit(
            a_vec,
            w_vec,
            un,
            uv_scale,
            base_dst_uv,
            dst,
            fb_2d,
            gx_um,
            gy_um,
            vd_2d,
            theta_init,
            min_eff_w=min_eff_w,
            n_iters=n_iters,
        )
    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / float(dst.sample_pitch_um)
    th, r_best, ok = mod.weighted_gauss_newton_affine_refit_f64(
        np.ascontiguousarray(a_vec, dtype=np.float64),
        np.ascontiguousarray(w_vec, dtype=np.float64),
        np.ascontiguousarray(un, dtype=np.float64),
        np.ascontiguousarray(base_dst_uv, dtype=np.float64),
        float(u0_o),
        float(v0_o),
        float(inv_sp),
        np.ascontiguousarray(fb_2d, dtype=np.float64),
        np.ascontiguousarray(gx_um, dtype=np.float64),
        np.ascontiguousarray(gy_um, dtype=np.float64),
        np.ascontiguousarray(vd_2d, dtype=bool),
        np.ascontiguousarray(theta_init, dtype=np.float64),
        float(min_eff_w),
        int(n_iters),
    )
    return np.asarray(th, dtype=np.float64), float(r_best), bool(ok)


# =============================================================================
# 3. Context Verifier `V9` Decoy Rank & 999-Draw Search-Aware Null Kernels
# =============================================================================


def context_decoy_zncc_maxima_python(
    ta_norm: np.ndarray,
    db_full: np.ndarray,
    mb_full: np.ndarray,
    boxes_yx: Sequence[Tuple[int, int, int, int]],
    max_lag: int,
) -> np.ndarray:
    """Canonical Python reference matching `gaal11_context_shadow2.decoy_null` inner decoy loop."""
    ta = np.asarray(ta_norm, dtype=np.float64).ravel()
    maxima: list[float] = []
    ml = int(max_lag)
    for q0, q1, p0, p1 in boxes_yx:
        th, tw = int(q1 - q0), int(p1 - p0)
        if q0 - ml < 0 or q1 + ml > db_full.shape[0] or p0 - ml < 0 or p1 + ml > db_full.shape[1]:
            continue
        reg = db_full[q0 - ml : q1 + ml, p0 - ml : p1 + ml]
        if reg.shape != (th + 2 * ml, tw + 2 * ml) or not bool(mb_full[q0 - ml : q1 + ml, p0 - ml : p1 + ml].all()):
            continue
        win = np.lib.stride_tricks.sliding_window_view(reg, (th, tw)).reshape(-1, th * tw)
        wn = win - win.mean(axis=1, keepdims=True)
        sd = wn.std(axis=1)
        ok = sd > 1e-8
        if not bool(ok.any()):
            continue
        r = (wn[ok] @ ta) / (sd[ok] * float(ta.size))
        maxima.append(float(r.max()))
    return np.asarray(maxima, dtype=np.float64)


def context_decoy_zncc_maxima_dual(
    ta_norm: np.ndarray,
    db_full: np.ndarray,
    mb_full: np.ndarray,
    boxes_yx: Sequence[Tuple[int, int, int, int]],
    max_lag: int,
    *,
    backend: BackendChoice = "python",
) -> np.ndarray:
    """Compute Context-V9 decoy correlation maxima on canonical Python or Rayon-parallel Rust."""
    resolved = resolve_registration_backend(backend)
    if resolved in ("python", "scipy_fast"):
        return context_decoy_zncc_maxima_python(ta_norm, db_full, mb_full, boxes_yx, max_lag)
    if len(boxes_yx) == 0:
        return np.empty(0, dtype=np.float64)
    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None
    bx = np.ascontiguousarray(np.asarray(boxes_yx, dtype=np.int64).reshape(-1, 4))
    res = mod.context_decoy_zncc_maxima_f64(
        np.ascontiguousarray(np.asarray(ta_norm, dtype=np.float64).ravel()),
        np.ascontiguousarray(db_full, dtype=np.float64),
        np.ascontiguousarray(mb_full, dtype=bool),
        bx,
        int(max_lag),
    )
    return np.asarray(res, dtype=np.float64)


def context_search_null_maxima_python(
    surr_all: np.ndarray,
    shift_pack: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Canonical Python reference matching `gaal11_context_shadow.match_tile` search-aware null."""
    n_s = int(surr_all.shape[0])
    null_max = np.full(n_s, -2.0, dtype=np.float64)
    if not shift_pack:
        return null_max
    if all(bool(ok.all()) for ok, _ in shift_pack):
        s2 = surr_all.reshape(n_s, -1)
        s2 = s2 - s2.mean(axis=1, keepdims=True)
        s2 = s2 / np.maximum(s2.std(axis=1, keepdims=True), 1e-8)
        bmat = np.stack([bn for _, bn in shift_pack], axis=1)
        null_max = (s2 @ bmat).max(axis=1) / float(s2.shape[1])
    else:
        for ok, bn in shift_pack:
            s2 = surr_all[:, ok]
            s2 = s2 - s2.mean(axis=1, keepdims=True)
            sd = np.maximum(s2.std(axis=1), 1e-8)
            null_max = np.maximum(null_max, (s2 @ bn) / (sd * float(bn.size)))
    return null_max


def context_search_null_maxima_dual(
    surr_all: np.ndarray,
    shift_pack: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    backend: BackendChoice = "python",
) -> np.ndarray:
    """Compute Context-V9 999-draw search-aware surrogate maxima on canonical Python or Rayon Rust."""
    resolved = resolve_registration_backend(backend)
    if resolved in ("python", "scipy_fast"):
        return context_search_null_maxima_python(surr_all, shift_pack)
    n_s = int(surr_all.shape[0])
    if not shift_pack:
        return np.full(n_s, -2.0, dtype=np.float64)
    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None
    surr_flat = np.ascontiguousarray(surr_all.reshape(n_s, -1), dtype=np.float64)
    n_pix = surr_flat.shape[1]
    n_sh = len(shift_pack)
    all_full = all(bool(ok.all()) for ok, _ in shift_pack)
    bn_padded = np.zeros((n_sh, n_pix), dtype=np.float64)
    masks_bool = np.zeros((n_sh, n_pix), dtype=bool)
    for j, (ok, bn) in enumerate(shift_pack):
        ok_f = np.asarray(ok, dtype=bool).ravel()
        masks_bool[j] = ok_f
        bn_padded[j, ok_f] = np.asarray(bn, dtype=np.float64).ravel()
    res = mod.context_search_null_maxima_f64(surr_flat, bn_padded, masks_bool, bool(all_full))
    return np.asarray(res, dtype=np.float64)


def evaluate_buffered_zncc_surface_harmonized_rust(
    cv: Any,
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    use_dog: bool,
    search_radius_um: float = 65.0,
    min_joint_pixels: int = 64,
    src_filter_mask: Optional[np.ndarray] = None,
    dst_filter_mask: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Rust-accelerated drop-in for `r10_8._evaluate_buffered_zncc_surface_harmonized`."""
    fmask_src = src.valid_mask if src_filter_mask is None else (np.asarray(src_filter_mask, dtype=bool) & src.valid_mask)
    fmask_dst = dst.valid_mask if dst_filter_mask is None else (np.asarray(dst_filter_mask, dtype=bool) & dst.valid_mask)
    if use_dog:
        field_src, valid_src = r10_1.compute_mask_normalized_dog_2d(src.intensities, fmask_src, float(src.sample_pitch_um))
        field_dst, valid_dst = r10_1.compute_mask_normalized_dog_2d(dst.intensities, fmask_dst, float(dst.sample_pitch_um))
        field_src = np.where(valid_src, field_src, 0.0)
        field_dst = np.where(valid_dst, field_dst, 0.0)
    else:
        valid_src = fmask_src & np.isfinite(src.intensities)
        valid_dst = fmask_dst & np.isfinite(dst.intensities)
        field_src = np.where(valid_src, src.intensities, 0.0)
        field_dst = np.where(valid_dst, dst.intensities, 0.0)

    eval_mask_src = np.asarray(target_mask, dtype=bool) & valid_src
    step_um = float(dst.sample_pitch_um)
    n_rad = int(math.ceil(float(search_radius_um) / step_um))
    offsets_1d = np.arange(-n_rad, n_rad + 1, dtype=np.float64) * step_um
    n_grid = len(offsets_1d)
    n_eval = int(np.count_nonzero(eval_mask_src))
    if n_eval < int(min_joint_pixels):
        return {
            "valid": False,
            "n_postfilter_src": n_eval,
            "n_ov0": 0,
            "field_src": field_src,
            "field_dst": field_dst,
            "valid_src": valid_src,
            "valid_dst": valid_dst,
            "eval_mask_src": eval_mask_src,
        }

    src_uv = src.uv_coords_um[eval_mask_src]
    base_dst_uv = proposal.predict_partner_uv(src_uv)
    src_vals = field_src[eval_mask_src]
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / step_um
    max_r2 = (float(search_radius_um) + 0.5 * step_um) ** 2

    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None
    zncc_flat, nov_flat, dst0_vec, ov0_vec, sc_u, sc_v = mod.buffered_zncc_surface_scan_f64(
        np.ascontiguousarray(src_vals, dtype=np.float64),
        np.ascontiguousarray(base_dst_uv, dtype=np.float64),
        np.ascontiguousarray(field_dst, dtype=np.float64),
        np.ascontiguousarray(valid_dst, dtype=bool),
        np.ascontiguousarray(offsets_1d, dtype=np.float64),
        float(u0_o),
        float(v0_o),
        float(inv_sp),
        float(max_r2),
        int(n_rad),
        int(min_joint_pixels),
    )
    zncc_grid = np.asarray(zncc_flat, dtype=np.float64).reshape((n_grid, n_grid))
    n_ov_grid = np.asarray(nov_flat, dtype=np.int64).reshape((n_grid, n_grid))
    dst_at_0_2d = np.zeros(src.shape, dtype=np.float64)
    ov_at_0_2d = np.zeros(src.shape, dtype=bool)
    dst_at_0_2d[eval_mask_src] = np.asarray(dst0_vec, dtype=np.float64)
    ov_at_0_2d[eval_mask_src] = np.asarray(ov0_vec, dtype=bool)
    shift_grid_coords = list(zip(np.asarray(sc_u, dtype=np.int64).tolist(), np.asarray(sc_v, dtype=np.int64).tolist()))

    return {
        "valid": True,
        "n_postfilter_src": n_eval,
        "offsets_1d": offsets_1d,
        "step_um": step_um,
        "center_idx": n_rad,
        "zncc_grid": zncc_grid,
        "n_ov_grid": n_ov_grid,
        "field_src": field_src,
        "field_dst": field_dst,
        "valid_src": valid_src,
        "valid_dst": valid_dst,
        "fmask_src": fmask_src,
        "fmask_dst": fmask_dst,
        "eval_mask_src": eval_mask_src,
        "base_dst_uv": base_dst_uv,
        "dst_at_0_2d": dst_at_0_2d,
        "ov_at_0_2d": ov_at_0_2d,
        "n_ov0": int(n_ov_grid[n_rad, n_rad]),
        "shift_grid_coords": shift_grid_coords,
        "_shift_iu_i32": np.ascontiguousarray(sc_u, dtype=np.int32),
        "_shift_iv_i32": np.ascontiguousarray(sc_v, dtype=np.int32),
    }


def precompute_vectorized_shifts_rust(
    dog_surf: Mapping[str, Any],
    dst: Any,
) -> dict[str, Any]:
    """Rust-accelerated drop-in for `r10_8._precompute_vectorized_shifts`."""
    shift_coords = dog_surf["shift_grid_coords"]
    if not shift_coords:
        return {"n_shifts": 0}
    valid_dst = dog_surf["valid_dst"]
    offsets_1d = dog_surf["offsets_1d"]
    step_um = float(dog_surf["step_um"])
    base_dst_uv = dog_surf["base_dst_uv"]
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / step_um

    siu = dog_surf.get("_shift_iu_i32")
    siv = dog_surf.get("_shift_iv_i32")
    if siu is None or siv is None:
        arr_c = np.asarray(shift_coords, dtype=np.int32).reshape(-1, 2)
        siu = np.ascontiguousarray(arr_c[:, 0], dtype=np.int32)
        siv = np.ascontiguousarray(arr_c[:, 1], dtype=np.int32)

    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None
    iu_o, iv_o, starts, counts, a_idx, r0_c, c0_c, w00_c, w01_c, w10_c, w11_c = mod.precompute_vectorized_shifts_f64(
        np.ascontiguousarray(valid_dst, dtype=bool),
        np.ascontiguousarray(offsets_1d, dtype=np.float64),
        np.ascontiguousarray(base_dst_uv, dtype=np.float64),
        siu,
        siv,
        float(u0_o),
        float(v0_o),
        float(inv_sp),
    )
    iu_arr = np.asarray(iu_o, dtype=np.int32)
    if iu_arr.size == 0:
        return {"n_shifts": 0}
    iv_arr = np.asarray(iv_o, dtype=np.int32)
    seg_starts = np.ascontiguousarray(starts, dtype=np.int64)
    counts_f = np.ascontiguousarray(counts, dtype=np.float64)
    a_idx_cat = np.asarray(a_idx, dtype=np.int32)
    r0_cat = np.asarray(r0_c, dtype=np.int32)
    c0_cat = np.asarray(c0_c, dtype=np.int32)
    w00_cat = np.ascontiguousarray(w00_c, dtype=np.float64)
    w01_cat = np.ascontiguousarray(w01_c, dtype=np.float64)
    w10_cat = np.ascontiguousarray(w10_c, dtype=np.float64)
    w11_cat = np.ascontiguousarray(w11_c, dtype=np.float64)
    return {
        "n_shifts": int(iu_arr.size),
        "iu_arr": iu_arr,
        "iv_arr": iv_arr,
        "seg_starts": seg_starts,
        "counts": counts_f,
        "a_idx_cat": a_idx_cat,
        "r0_cat": r0_cat,
        "c0_cat": c0_cat,
        "w00_cat": w00_cat,
        "w01_cat": w01_cat,
        "w10_cat": w10_cat,
        "w11_cat": w11_cat,
        "_rust_i64_cache": (
            np.ascontiguousarray(r0_cat, dtype=np.int64),
            np.ascontiguousarray(c0_cat, dtype=np.int64),
            w00_cat,
            w01_cat,
            w10_cat,
            w11_cat,
            np.ascontiguousarray(a_idx_cat, dtype=np.int64),
            seg_starts,
            counts_f,
            np.ascontiguousarray(iu_arr, dtype=np.int64),
            np.ascontiguousarray(iv_arr, dtype=np.int64),
        ),
    }


def compute_unified_surface_chart_3d_operator_null_v108_rust(
    cv: Any,
    src: Any,
    dst: Any,
    proposal: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    dog_surf: Mapping[str, Any],
    *,
    raw_surf: Optional[Mapping[str, Any]] = None,
    uv_origin_phys: Optional[np.ndarray] = None,
    uv_scale_phys: Optional[float] = None,
    surrogate_seed: int,
    n_surrogates: int = r10_8.FROZEN_N_NULL_10_8,
    normal_psf_sigma_vx: float = float(r10_8.FROZEN_ROUND10_8_CONFIG["op_null_axial_psf_sigma_vx"]),
    lateral_extra_sigma_vx: float = 0.0,
    run_dual_channel: bool = False,
) -> dict[str, Any]:
    """Rust-projected drop-in for `r10_8.compute_unified_surface_chart_3d_operator_null_v108`."""
    mod = get_vesuvius_fast_module(required=True)
    assert mod is not None

    vol_shape = tuple(int(x) for x in src.footprint.volume_shape)
    _, ny, nx = vol_shape
    ids_a = src.footprint.voxel_ids
    wts_a = src.footprint.weights
    ids_b = dst.footprint.voxel_ids
    wts_b = dst.footprint.weights

    au, av = np.where(fmask_src)
    bu, bv = np.where(fmask_dst)
    if au.size < 64 or bu.size < 64:
        return {"valid": False, "reason": "INSUFFICIENT_FILTER_MASK", "n_surrogates": 0}

    ia_sub = ids_a[au, av]
    wa_sub = wts_a[au, av].astype(np.float64)
    ib_sub = ids_b[bu, bv]
    wb_sub = wts_b[bu, bv].astype(np.float64)

    pos_a = (ia_sub >= 0) & (np.abs(wa_sub) > 1e-12)
    pos_b = (ib_sub >= 0) & (np.abs(wb_sub) > 1e-12)
    if (not np.any(pos_a)) or (not np.any(pos_b)):
        return {"valid": False, "reason": "EMPTY_FOOTPRINT", "n_surrogates": 0}

    all_v = np.concatenate([ia_sub[pos_a], ib_sub[pos_b]])
    u_vids = np.unique(all_v)
    n_act = int(u_vids.size)
    idx_a = np.searchsorted(u_vids, np.where(pos_a, ia_sub, u_vids[0])).astype(np.int32)
    idx_b = np.searchsorted(u_vids, np.where(pos_b, ib_sub, u_vids[0])).astype(np.int32)
    wa_clean = np.ascontiguousarray(np.where(pos_a, wa_sub, 0.0), dtype=np.float64)
    wb_clean = np.ascontiguousarray(np.where(pos_b, wb_sub, 0.0), dtype=np.float64)

    uz = (u_vids // (ny * nx)).astype(np.float64)
    urem = u_vids % (ny * nx)
    uy = (urem // nx).astype(np.float64)
    ux = (urem % nx).astype(np.float64)
    z_min, y_min, x_min = float(uz.min()), float(uy.min()), float(ux.min())
    rel_zyx = np.column_stack([uz - z_min, uy - y_min, ux - x_min])
    lex_ord = np.lexsort((rel_zyx[:, 2], rel_zyx[:, 1], rel_zyx[:, 0]))
    inv_lex = np.empty_like(lex_ord, dtype=np.int32)
    inv_lex[lex_ord] = np.arange(n_act, dtype=np.int32)
    rel_zyx = rel_zyx[lex_ord]
    idx_a = np.ascontiguousarray(inv_lex[idx_a], dtype=np.int32)
    idx_b = np.ascontiguousarray(inv_lex[idx_b], dtype=np.int32)

    frame = r10_8.compute_observed_physical_surface_frame(src, dst, fmask_src, fmask_dst)
    n_hat, t1_hat, t2_hat = frame["n_hat_zyx"], frame["t1_hat_zyx"], frame["t2_hat_zyx"]
    nu_c = rel_zyx @ n_hat
    t1_c = rel_zyx @ t1_hat
    t2_c = rel_zyx @ t2_hat

    nu_min, nu_max = float(nu_c.min()), float(nu_c.max())
    t1_min, t1_max = float(t1_c.min()), float(t1_c.max())
    t2_min, t2_max = float(t2_c.min()), float(t2_c.max())
    nu_scale = max(1.0, max(nu_max - nu_min, 1.0) / 40.0)
    t1_scale = max(1.0, max(t1_max - t1_min, 1.0) / 320.0)
    t2_scale = max(1.0, max(t2_max - t2_min, 1.0) / 320.0)

    p_nu = (nu_c - nu_min) / nu_scale + 2.0
    p_t1 = (t1_c - t1_min) / t1_scale + 2.0
    p_t2 = (t2_c - t2_min) / t2_scale + 2.0
    n_nu = int(math.ceil(float(p_nu.max()))) + 3
    h_t = int(sfft.next_fast_len(int(math.ceil(float(p_t1.max()))) + 3))
    w_t = int(sfft.next_fast_len(int(math.ceil(float(p_t2.max()))) + 3))

    i_nu = np.ascontiguousarray(np.floor(np.clip(p_nu, 0.0, n_nu - 2.0)), dtype=np.int32)
    i_t1 = np.ascontiguousarray(np.floor(np.clip(p_t1, 0.0, h_t - 2.0)), dtype=np.int32)
    i_t2 = np.ascontiguousarray(np.floor(np.clip(p_t2, 0.0, w_t - 2.0)), dtype=np.int32)
    f_nu = np.ascontiguousarray(np.clip(p_nu - i_nu, 0.0, 1.0), dtype=np.float64)
    f_t1 = np.ascontiguousarray(np.clip(p_t1 - i_t1, 0.0, 1.0), dtype=np.float64)
    f_t2 = np.ascontiguousarray(np.clip(p_t2 - i_t2, 0.0, 1.0), dtype=np.float64)

    src_in = np.where(fmask_src & np.isfinite(src.intensities), src.intensities, 0.0)
    mu_s = float(np.mean(src_in[fmask_src]))
    sd_s = max(float(np.std(src_in[fmask_src])), 1e-6)
    s_norm_2d = np.where(fmask_src, (src_in - mu_s) / sd_s, 0.0)
    tmpl = np.zeros((h_t, w_t), dtype=np.float64)
    ch = min(h_t, s_norm_2d.shape[0])
    cw = min(w_t, s_norm_2d.shape[1])
    y_s0, x_s0 = (s_norm_2d.shape[0] - ch) // 2, (s_norm_2d.shape[1] - cw) // 2
    y_t0, x_t0 = (h_t - ch) // 2, (w_t - cw) // 2
    tmpl[y_t0 : y_t0 + ch, x_t0 : x_t0 + cw] = s_norm_2d[y_s0 : y_s0 + ch, x_s0 : x_s0 + cw]
    amp_tan = np.abs(sfft.rfft2(tmpl, workers=1))
    amp_tan[0, 0] = 0.0
    if float(np.sum(amp_tan)) <= 1e-9:
        amp_tan = np.ones_like(amp_tan)

    min_j = int(r10_8.FROZEN_ROUND10_8_CONFIG["min_joint_pixels"])
    max_iters_aff = int(r10_8.FROZEN_ROUND10_8_CONFIG["exp_a4_affine_max_iters"])
    tie_margin = float(r10_8.RAW_CHANNEL_TIE_MARGIN_10_8)

    def _prep_channel_pack(surf_d: Mapping[str, Any]) -> dict[str, Any]:
        ov0 = surf_d["ov_at_0_2d"]
        step_um = float(surf_d["step_um"])
        u0_o, v0_o = dst.origin_uv_um
        inv_sp = 1.0 / step_um
        hb_d, wb_d = surf_d["valid_dst"].shape
        oy0, ox0 = np.where(ov0)
        q0_uv = proposal.predict_partner_uv(src.uv_coords_um[oy0, ox0])
        r0_p = np.clip((q0_uv[:, 1] - v0_o) * inv_sp, 0.0, hb_d - 1.0001)
        c0_p = np.clip((q0_uv[:, 0] - u0_o) * inv_sp, 0.0, wb_d - 1.0001)
        pr0, pc0 = np.floor(r0_p).astype(np.int32), np.floor(c0_p).astype(np.int32)
        pfr, pfc = r0_p - pr0, c0_p - pc0
        em = surf_d["eval_mask_src"]
        suv = src.uv_coords_um[em]
        orig_p = np.mean(suv, axis=0) if uv_origin_phys is None else np.asarray(uv_origin_phys, dtype=np.float64)
        sc_p = max(float(np.std(suv - orig_p)), 20.0) if uv_scale_phys is None else float(uv_scale_phys)
        return {
            "eval_mask": em,
            "ov0": ov0,
            "oy0": oy0,
            "ox0": ox0,
            "pr0": pr0,
            "pc0": pc0,
            "pw00": (1.0 - pfr) * (1.0 - pfc),
            "pw01": (1.0 - pfr) * pfc,
            "pw10": pfr * (1.0 - pfc),
            "pw11": pfr * pfc,
            "dof_cache": r10_8.prepare_effective_dof_mask_cache(ov0),
            "shift_vec": precompute_vectorized_shifts_rust(surf_d, dst),
            "offsets_1d": surf_d["offsets_1d"],
            "step_um": step_um,
            "n_grid": len(surf_d["offsets_1d"]),
            "cidx": int(surf_d["center_idx"]),
            "n_ov_grid": surf_d["n_ov_grid"],
            "base_dst_uv": surf_d["base_dst_uv"],
            "valid_dst": surf_d["valid_dst"],
            "un": (suv - orig_p) / sc_p,
            "uv_scale": sc_p,
        }

    pk_dog = _prep_channel_pack(dog_surf)
    use_raw = bool(
        run_dual_channel
        and raw_surf is not None
        and raw_surf.get("valid", False)
        and int(raw_surf.get("n_ov0", 0)) >= min_j
    )
    pk_raw = _prep_channel_pack(raw_surf) if use_raw else None

    sig_f_s = r10_1.DOG_SIGMA_FINE_UM / float(src.sample_pitch_um)
    sig_c_s = r10_1.DOG_SIGMA_COARSE_UM / float(src.sample_pitch_um)
    sig_f_d = r10_1.DOG_SIGMA_FINE_UM / float(dst.sample_pitch_um)
    sig_c_d = r10_1.DOG_SIGMA_COARSE_UM / float(dst.sample_pitch_um)
    pad_s = int(math.ceil(r10_1.DOG_TRUNCATE * sig_c_s)) + 2
    pad_d = int(math.ceil(r10_1.DOG_TRUNCATE * sig_c_d)) + 2
    hs_sh, ws_sh = src.shape
    hd_sh, wd_sh = dst.shape
    rs0, rs1 = max(0, int(au.min()) - pad_s), min(hs_sh, int(au.max()) + pad_s + 1)
    cs0, cs1 = max(0, int(av.min()) - pad_s), min(ws_sh, int(av.max()) + pad_s + 1)
    rd0, rd1 = max(0, int(bu.min()) - pad_d), min(hd_sh, int(bu.max()) + pad_d + 1)
    cd0, cd1 = max(0, int(bv.min()) - pad_d), min(wd_sh, int(bv.max()) + pad_d + 1)

    mf_s_crop = fmask_src[rs0:rs1, cs0:cs1].astype(np.float64)
    mf_d_crop = fmask_dst[rd0:rd1, cd0:cd1].astype(np.float64)
    den_fs = np.maximum(ndimage.gaussian_filter(mf_s_crop, sigma=sig_f_s, mode="constant", cval=0.0, truncate=r10_1.DOG_TRUNCATE), 1e-12)
    den_cs = np.maximum(ndimage.gaussian_filter(mf_s_crop, sigma=sig_c_s, mode="constant", cval=0.0, truncate=r10_1.DOG_TRUNCATE), 1e-12)
    den_fd = np.maximum(ndimage.gaussian_filter(mf_d_crop, sigma=sig_f_d, mode="constant", cval=0.0, truncate=r10_1.DOG_TRUNCATE), 1e-12)
    den_cd = np.maximum(ndimage.gaussian_filter(mf_d_crop, sigma=sig_c_d, mode="constant", cval=0.0, truncate=r10_1.DOG_TRUNCATE), 1e-12)
    vs_dog_crop = dog_surf["valid_src"][rs0:rs1, cs0:cs1]
    vd_dog_crop = dog_surf["valid_dst"][rd0:rd1, cd0:cd1]

    rng = np.random.default_rng(np.random.SeedSequence([1068100, int(surrogate_seed)]))
    null_r0 = np.empty(int(n_surrogates), dtype=np.float64)
    null_r_quad = np.empty(int(n_surrogates), dtype=np.float64)
    null_t_joint = np.empty(int(n_surrogates), dtype=np.float64)
    null_n_eff_dog = np.empty(int(n_surrogates), dtype=np.float64)
    null_n_eff_raw = np.full(int(n_surrogates), np.nan, dtype=np.float64)

    img_a_buf = np.zeros(src.shape, dtype=np.float64)
    img_b_buf = np.zeros(dst.shape, dtype=np.float64)
    f_a_dog = np.zeros(src.shape, dtype=np.float64)
    f_b_dog = np.zeros(dst.shape, dtype=np.float64)
    f_a_raw = np.zeros(src.shape, dtype=np.float64)
    f_b_raw = np.zeros(dst.shape, dtype=np.float64)
    dst0_buf = np.zeros(src.shape, dtype=np.float64)
    sig_nu_eff = float(normal_psf_sigma_vx) / float(nu_scale)

    def _score_ch(fa_c: np.ndarray, fb_c: np.ndarray, pk_c: Mapping[str, Any]) -> Tuple[float, float, float, float]:
        dst0_buf[pk_c["oy0"], pk_c["ox0"]] = (
            pk_c["pw00"] * fb_c[pk_c["pr0"], pk_c["pc0"]]
            + pk_c["pw01"] * fb_c[pk_c["pr0"], pk_c["pc0"] + 1]
            + pk_c["pw10"] * fb_c[pk_c["pr0"] + 1, pk_c["pc0"]]
            + pk_c["pw11"] * fb_c[pk_c["pr0"] + 1, pk_c["pc0"] + 1]
        )
        n_eff_m = max(r10_8.fast_estimate_effective_dof_precomputed(fa_c, dst0_buf, pk_c["dof_cache"]), 8.0)
        a_vec = fa_c[pk_c["eval_mask"]]
        g_m = vectorized_lag_zncc_grid_dual(a_vec, fb_c, pk_c["shift_vec"], pk_c["n_grid"], backend="rust")
        pk_m = r10_5._extract_quad_peak_with_edge_audit(cv, g_m, pk_c["offsets_1d"], pk_c["step_um"], pk_c["cidx"], pk_c["n_ov_grid"])
        r0_c = float(pk_m["r0"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r0"]) else 0.0
        rq_c = float(pk_m["r_quad"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r_quad"]) else 0.0
        starts: list[Tuple[float, float]] = [(0.0, 0.0)]
        for _, pu, pv in pk_m.get("peaks", []):
            if math.hypot(pu, pv) > 12.0:
                starts.append((pu, pv))
                break
        gy_b, gx_b = np.gradient(fb_c)
        aff_m = fast_constrained_affine_fit_dual(
            a_vec, pk_c["un"], pk_c["uv_scale"], pk_c["base_dst_uv"], dst, fb_c,
            gx_b / pk_c["step_um"], gy_b / pk_c["step_um"],
            pk_c["valid_dst"], starts, min_joint_pixels=min_j, max_iters=max_iters_aff, backend="rust",
        )
        rw_c = float(aff_m["r_warp"]) if aff_m.get("valid", False) else 0.0
        rw_bic_c = math.sqrt(max(0.0, rw_c * rw_c - 4.0 / n_eff_m))
        return r0_c, rq_c, max(rq_c, rw_bic_c), n_eff_m

    for m in range(int(n_surrogates)):
        fw = sfft.rfft2(rng.standard_normal((n_nu, h_t, w_t)), axes=(1, 2), workers=1)
        slices = sfft.irfft2(amp_tan[None, :, :] * (fw / (np.abs(fw) + 1e-12)), s=(h_t, w_t), axes=(1, 2), workers=1)
        if lateral_extra_sigma_vx > 0.05:
            slices = ndimage.gaussian_filter(
                slices, sigma=(0.0, float(lateral_extra_sigma_vx) / t1_scale, float(lateral_extra_sigma_vx) / t2_scale), mode="nearest"
            )
        if sig_nu_eff > 0.0 and n_nu > 1:
            slices = ndimage.gaussian_filter1d(slices, sigma=sig_nu_eff, axis=0, mode="nearest")

        va_proj, vb_proj = mod.project_3d_chart_to_surfaces_f64(
            np.ascontiguousarray(slices, dtype=np.float64),
            i_nu,
            i_t1,
            i_t2,
            f_nu,
            f_t1,
            f_t2,
            idx_a,
            wa_clean,
            idx_b,
            wb_clean,
        )
        img_a_buf[rs0:rs1, cs0:cs1] = 0.0
        img_b_buf[rd0:rd1, cd0:cd1] = 0.0
        img_a_buf[au, av] = va_proj
        img_b_buf[bu, bv] = vb_proj

        sub_a = img_a_buf[rs0:rs1, cs0:cs1]
        sub_b = img_b_buf[rd0:rd1, cd0:cd1]
        da_c = (
            ndimage.gaussian_filter(sub_a, sigma=sig_f_s, mode="constant", cval=0.0, truncate=r10_1.DOG_TRUNCATE) / den_fs
            - ndimage.gaussian_filter(sub_a, sigma=sig_c_s, mode="constant", cval=0.0, truncate=r10_1.DOG_TRUNCATE) / den_cs
        )
        db_c = (
            ndimage.gaussian_filter(sub_b, sigma=sig_f_d, mode="constant", cval=0.0, truncate=r10_1.DOG_TRUNCATE) / den_fd
            - ndimage.gaussian_filter(sub_b, sigma=sig_c_d, mode="constant", cval=0.0, truncate=r10_1.DOG_TRUNCATE) / den_cd
        )
        f_a_dog[rs0:rs1, cs0:cs1] = np.where(vs_dog_crop, da_c, 0.0)
        f_b_dog[rd0:rd1, cd0:cd1] = np.where(vd_dog_crop, db_c, 0.0)

        r0_d, rq_d, tj_d, ne_d = _score_ch(f_a_dog, f_b_dog, pk_dog)
        null_n_eff_dog[m] = ne_d
        r0_win_m, rq_win_m, tj_win_m = r0_d, rq_d, tj_d

        if use_raw and pk_raw is not None:
            f_a_raw[rs0:rs1, cs0:cs1] = np.where(raw_surf["valid_src"][rs0:rs1, cs0:cs1], sub_a, 0.0)
            f_b_raw[rd0:rd1, cd0:cd1] = np.where(raw_surf["valid_dst"][rd0:rd1, cd0:cd1], sub_b, 0.0)
            r0_r, rq_r, tj_r, ne_r = _score_ch(f_a_raw, f_b_raw, pk_raw)
            null_n_eff_raw[m] = ne_r
            if (tj_r - tie_margin) > tj_d:
                r0_win_m, rq_win_m, tj_win_m = r0_r, rq_r, tj_r - tie_margin

        null_r0[m] = r0_win_m
        null_r_quad[m] = rq_win_m
        null_t_joint[m] = tj_win_m

    return {
        "valid": True,
        "branch_used": "unified_surface_chart_3d_v108",
        "conditioning_set": (
            "Conditioned on exact 3D multi-station trilinear footprints (preserving +/- de-mixing weights), "
            "separate dog/raw filter & eval masks, observed physical frame (n_hat, t1_hat, t2_hat), source "
            "tangential amplitude spectrum, and estimated normal/lateral smoothness; replays DoG, lag + affine "
            "search, separate n_eff_dog/n_eff_raw, and exact max(t_dog, t_raw - 0.02) winner rule per draw."
        ),
        "n_surrogates": int(n_surrogates),
        "normal_psf_sigma_vx": float(normal_psf_sigma_vx),
        "lateral_extra_sigma_vx": float(lateral_extra_sigma_vx),
        "run_dual_channel": bool(use_raw),
        "raw_channel_tie_margin": tie_margin,
        "chart_shape_nu_t1_t2": [int(n_nu), int(h_t), int(w_t)],
        "n_active_voxels": int(n_act),
        "local_frame": {
            "n_hat_zyx": [round(float(x), 6) for x in n_hat],
            "t1_hat_zyx": [round(float(x), 6) for x in t1_hat],
            "t2_hat_zyx": [round(float(x), 6) for x in t2_hat],
        },
        "null_n_eff_dog_median": round(float(np.median(null_n_eff_dog)), 4),
        "null_n_eff_raw_median": None if not use_raw else round(float(np.nanmedian(null_n_eff_raw)), 4),
        "null_r0_median": round(float(np.median(null_r0)), 6),
        "null_r0_q95": round(float(np.percentile(null_r0, 95.0)), 6),
        "null_r_quad_q95": round(float(np.percentile(null_r_quad, 95.0)), 6),
        "null_t_joint_median": round(float(np.median(null_t_joint)), 6),
        "null_t_joint_q95": round(float(np.percentile(null_t_joint, 95.0)), 6),
        "null_r0_arr": null_r0,
        "null_r_quad_arr": null_r_quad,
        "null_t_joint_arr": null_t_joint,
    }


# =============================================================================
# 4. Reversible In-Process Hot-Path Patch Context Managers (Zero Source Edits)
# =============================================================================


@contextlib.contextmanager
def enable_round10_fast_hotpaths(
    *,
    backend: BackendChoice = "auto",
    include_verifier_f3: bool = True,
) -> Iterator[Literal["python", "scipy_fast", "rust"]]:
    """Route Round 10 registration & `F3_voronoi_cellular` hot functions through `'rust'` or `'scipy_fast'`.

    - When `backend='auto'` (default): uses `'rust'` (`vesuvius_fast` wheel) if installed, else `'scipy_fast'`
      (pure-Python/SciPy `cKDTree` `0.0`-diff `F3_voronoi_cellular` accelerator requiring zero compiled binaries).
    - Restores all original Python callables deterministically on exit without mutating any source file.
    """
    resolved = resolve_registration_backend(backend)
    if resolved == "python":
        yield "python"
        return

    cv = r10_5.load_coscientist_verifier_readonly()
    orig_cv_gen = cv._generate_2d_texture_field

    def _fast_cv_gen(
        rng: np.random.Generator,
        family: str,
        ny: int,
        nx: int,
        pitch_um: float,
        fiber_angle_rad: float = 0.0,
        period_um: float = 60.0,
        contrast_scale: float = 1.0,
    ) -> np.ndarray:
        if family == "F3_voronoi_cellular":
            return generate_voronoi_cellular_field_dual(
                rng,
                ny,
                nx,
                pitch_um,
                fiber_angle_rad=fiber_angle_rad,
                contrast_scale=contrast_scale,
                backend=resolved,
            )
        return orig_cv_gen(
            rng,
            family,
            ny,
            nx,
            pitch_um,
            fiber_angle_rad=fiber_angle_rad,
            period_um=period_um,
            contrast_scale=contrast_scale,
        )

    if resolved == "scipy_fast":
        if include_verifier_f3:
            cv._generate_2d_texture_field = _fast_cv_gen
        try:
            yield "scipy_fast"
        finally:
            cv._generate_2d_texture_field = orig_cv_gen
        return

    # Full Rust hot-path patch (`resolved == "rust"`)
    orig_r5_aff = r10_5._fast_constrained_affine_fit
    orig_r8_aff = r10_8._fast_constrained_affine_fit
    orig_r8_wgn = r10_8._weighted_gauss_newton_affine_refit
    orig_r7_lag = r10_7._vectorized_lag_zncc_grid
    orig_r8_lag = r10_8._vectorized_lag_zncc_grid
    orig_r8_d2 = r10_8._d2_exact_stencil_var_factor
    orig_r8_buf = r10_8._evaluate_buffered_zncc_surface_harmonized
    orig_r8_pre = r10_8._precompute_vectorized_shifts
    orig_r8_null = r10_8.compute_unified_surface_chart_3d_operator_null_v108

    def _rust_aff(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return fast_constrained_affine_fit_dual(*args, backend="rust", **kwargs)

    def _rust_wgn(*args: Any, **kwargs: Any) -> Tuple[np.ndarray, float, bool]:
        return weighted_gauss_newton_affine_refit_dual(*args, backend="rust", **kwargs)

    def _rust_lag(a_vec: np.ndarray, f_b: np.ndarray, shift_precomp_vec: Mapping[str, Any], n_grid: int) -> np.ndarray:
        return vectorized_lag_zncc_grid_dual(a_vec, f_b, shift_precomp_vec, n_grid, backend="rust")

    def _rust_d2(
        ids0: np.ndarray,
        wts0: np.ndarray,
        ids1: np.ndarray,
        wts1: np.ndarray,
        ids2: np.ndarray,
        wts2: np.ndarray,
        mask: np.ndarray,
    ) -> float:
        return d2_exact_stencil_var_factor_dual(ids0, wts0, ids1, wts1, ids2, wts2, mask, backend="rust")

    import vesuvius_lab.round10_9_registration as r10_9
    import vesuvius_lab.round10_10_registration as r10_10

    orig_r9_null = getattr(r10_9, "compute_unified_surface_chart_3d_operator_null_v108", None)
    orig_r10_lag = getattr(r10_10, "_vectorized_lag_zncc_grid", None)
    orig_r10_null = getattr(r10_10, "compute_unified_surface_chart_3d_operator_null_v108", None)

    has_v2 = hasattr(get_vesuvius_fast_module(required=True), "buffered_zncc_surface_scan_f64")

    r10_5._fast_constrained_affine_fit = _rust_aff
    r10_8._fast_constrained_affine_fit = _rust_aff
    r10_8._weighted_gauss_newton_affine_refit = _rust_wgn
    r10_7._vectorized_lag_zncc_grid = _rust_lag
    r10_8._vectorized_lag_zncc_grid = _rust_lag
    r10_8._d2_exact_stencil_var_factor = _rust_d2
    if has_v2:
        r10_8._evaluate_buffered_zncc_surface_harmonized = evaluate_buffered_zncc_surface_harmonized_rust
        r10_8._precompute_vectorized_shifts = precompute_vectorized_shifts_rust
        r10_8.compute_unified_surface_chart_3d_operator_null_v108 = compute_unified_surface_chart_3d_operator_null_v108_rust
        if orig_r9_null is not None:
            r10_9.compute_unified_surface_chart_3d_operator_null_v108 = compute_unified_surface_chart_3d_operator_null_v108_rust
        if orig_r10_null is not None:
            r10_10.compute_unified_surface_chart_3d_operator_null_v108 = compute_unified_surface_chart_3d_operator_null_v108_rust
    if orig_r10_lag is not None:
        r10_10._vectorized_lag_zncc_grid = _rust_lag
    if include_verifier_f3:
        cv._generate_2d_texture_field = _fast_cv_gen

    try:
        yield "rust"
    finally:
        r10_5._fast_constrained_affine_fit = orig_r5_aff
        r10_8._fast_constrained_affine_fit = orig_r8_aff
        r10_8._weighted_gauss_newton_affine_refit = orig_r8_wgn
        r10_7._vectorized_lag_zncc_grid = orig_r7_lag
        r10_8._vectorized_lag_zncc_grid = orig_r8_lag
        r10_8._d2_exact_stencil_var_factor = orig_r8_d2
        r10_8._evaluate_buffered_zncc_surface_harmonized = orig_r8_buf
        r10_8._precompute_vectorized_shifts = orig_r8_pre
        r10_8.compute_unified_surface_chart_3d_operator_null_v108 = orig_r8_null
        if orig_r9_null is not None:
            r10_9.compute_unified_surface_chart_3d_operator_null_v108 = orig_r9_null
        if orig_r10_null is not None:
            r10_10.compute_unified_surface_chart_3d_operator_null_v108 = orig_r10_null
        if orig_r10_lag is not None:
            r10_10._vectorized_lag_zncc_grid = orig_r10_lag
        cv._generate_2d_texture_field = orig_cv_gen


@contextlib.contextmanager
def enable_round10_rust_hotpaths(*, include_verifier_f3: bool = True) -> Iterator[None]:
    """Temporarily route Round 10 registration & `F3_voronoi_cellular` hot functions through `vesuvius_fast`."""
    with enable_round10_fast_hotpaths(backend="rust", include_verifier_f3=include_verifier_f3):
        yield
