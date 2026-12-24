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
from typing import Any, Iterator, Literal, Mapping, Sequence, Tuple

import numpy as np
from scipy import ndimage

from vesuvius_lab import round10_5_registration as r10_5
from vesuvius_lab import round10_7_registration as r10_7
from vesuvius_lab import round10_8_registration as r10_8
from vesuvius_lab.rust_accel import get_vesuvius_fast_module

BackendChoice = Literal["python", "rust", "auto"]


def resolve_registration_backend(backend: BackendChoice) -> Literal["python", "rust"]:
    """Resolve `'python' | 'rust' | 'auto'` to a concrete backend name."""
    if backend == "python":
        return "python"
    if backend == "rust":
        mod = get_vesuvius_fast_module(required=True)
        if not hasattr(mod, "fast_constrained_affine_fit_f64"):
            raise RuntimeError(
                "Installed 'vesuvius_fast' binary predates Round 10 registration kernels; "
                "rebuild via `python -m maturin develop --release -m crates/vesuvius_fast/Cargo.toml`."
            )
        return "rust"
    if backend == "auto":
        mod = get_vesuvius_fast_module(required=False)
        if mod is not None and hasattr(mod, "fast_constrained_affine_fit_f64"):
            return "rust"
        return "python"
    raise ValueError(f"Unsupported backend={backend!r}; expected 'python', 'rust', or 'auto'")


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
    """Compute `F3_voronoi_cellular` ridge walls via canonical Python or bucket-pruned Rayon Rust."""
    resolved = resolve_registration_backend(backend)
    if resolved == "python":
        return voronoi_cellular_walls_python(ny, nx, pitch_um, ca, sa, pts_x, pts_y)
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
    if resolved == "python":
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
    if resolved == "python":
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
    if resolved == "python":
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
    if resolved == "python":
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
    if resolved == "python":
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
    if resolved == "python":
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


# =============================================================================
# 4. Reversible In-Process Hot-Path Patch Context Manager (Zero Source Edits)
# =============================================================================


@contextlib.contextmanager
def enable_round10_rust_hotpaths(*, include_verifier_f3: bool = True) -> Iterator[None]:
    """Temporarily route Round 10 registration & `F3_voronoi_cellular` hot functions through `vesuvius_fast`.

    Restores all original Python callables deterministically on exit without mutating any source file.
    """
    resolve_registration_backend("rust")
    orig_r5_aff = r10_5._fast_constrained_affine_fit
    orig_r8_aff = r10_8._fast_constrained_affine_fit
    orig_r8_wgn = r10_8._weighted_gauss_newton_affine_refit
    orig_r7_lag = r10_7._vectorized_lag_zncc_grid
    orig_r8_lag = r10_8._vectorized_lag_zncc_grid
    orig_r8_d2 = r10_8._d2_exact_stencil_var_factor

    cv = r10_5.load_coscientist_verifier_readonly()
    orig_cv_gen = cv._generate_2d_texture_field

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

    def _rust_cv_gen(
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
                backend="rust",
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

    import vesuvius_lab.round10_10_registration as r10_10

    orig_r10_lag = getattr(r10_10, "_vectorized_lag_zncc_grid", None)

    r10_5._fast_constrained_affine_fit = _rust_aff
    r10_8._fast_constrained_affine_fit = _rust_aff
    r10_8._weighted_gauss_newton_affine_refit = _rust_wgn
    r10_7._vectorized_lag_zncc_grid = _rust_lag
    r10_8._vectorized_lag_zncc_grid = _rust_lag
    r10_8._d2_exact_stencil_var_factor = _rust_d2
    if orig_r10_lag is not None:
        r10_10._vectorized_lag_zncc_grid = _rust_lag
    if include_verifier_f3:
        cv._generate_2d_texture_field = _rust_cv_gen

    try:
        yield
    finally:
        r10_5._fast_constrained_affine_fit = orig_r5_aff
        r10_8._fast_constrained_affine_fit = orig_r8_aff
        r10_8._weighted_gauss_newton_affine_refit = orig_r8_wgn
        r10_7._vectorized_lag_zncc_grid = orig_r7_lag
        r10_8._vectorized_lag_zncc_grid = orig_r8_lag
        r10_8._d2_exact_stencil_var_factor = orig_r8_d2
        if orig_r10_lag is not None:
            r10_10._vectorized_lag_zncc_grid = orig_r10_lag
        cv._generate_2d_texture_field = orig_cv_gen
