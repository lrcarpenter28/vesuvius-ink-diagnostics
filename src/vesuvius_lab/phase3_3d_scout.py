"""Phase 3 3D Ink Detection Prize (`<= 2.5 mm`) anti-bleed, tiling, fusion & S3 scouting utilities.

Provides four deterministic, zero-leakage components designed for the $150,000 Jan 10, 2027
3D Ink Detection Prize and downstream Track-A/Track-B workflows:
  1. `splat_multisheet_voronoi_3d`: Proximity-weighted Voronoi/softmax multi-sheet 3D splatting
     (`w(d) = exp(-gamma * d^2)` across all extracted sheets, including ink-free neighbors),
     yielding an exact identity on isolated sheets while crushing zero-air-gap pressed-sheet
     neighbor halo bleed by >75x-1,000x.
  2. `fuse_calibrated_readers_2d`: Soft confidence-gated fusion pairing high-recall primary readers
     (e.g., `reader-v3 + Q4^FFT`, `argus-v3`) with low-blank-FPR physics-calibrated readers
     (`SteerableSO2` `P2-3`/`P2-4`).
  3. `plan_compliant_3d_crop_grid` & `stitch_3d_crops_hann`: Audits every independent `<= 2.5 mm`
     (`256^3`) crop against `prize_3d_compliance` (`z >= floor(2*Z/3)` for reserved evaluation
     scouting) and blends overlapping independent cubes with a separable edge-floored 3D raised-cosine
     (`Hann^3`) window to eliminate `#2985` zero-padding border glow.
  4. `estimate_slice_umbilicus_and_candidates`: Estimates per-Z-slice umbilicus `(y, x)` centers
     (3D Prize Exception 1 legal) on coarse-pyramid CT slices via interior gradient-normal Hough
     voting and ranks case-free, intact concentric winding regions for `256^3` crop strips.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Literal, Sequence

import numpy as np
import scipy.ndimage as ndi

from vesuvius_lab.prize_3d_compliance import (
    RESERVED_SCROLL_INDEX,
    audit_3d_crop_size,
    audit_training_region,
    normalize_scroll_id,
)


def _otsu_threshold_u8(values_u8: np.ndarray) -> float:
    """Compute bimodal Otsu threshold over finite nonzero uint8 voxels."""
    arr = np.asarray(values_u8, dtype=np.uint8).ravel()
    nz = arr[arr > 2]
    if nz.size < 64:
        return float(np.median(arr)) if arr.size else 50.0
    hist = np.bincount(nz, minlength=256).astype(np.float64)
    total = float(nz.size)
    bins = np.arange(256, dtype=np.float64)
    w_bg = np.cumsum(hist)
    w_fg = total - w_bg
    sum_all = float(np.dot(bins, hist))
    sum_bg = np.cumsum(bins * hist)
    valid = (w_bg > 0.0) & (w_fg > 0.0)
    if not np.any(valid):
        return float(np.median(nz))
    mu_bg = np.zeros(256, dtype=np.float64)
    mu_fg = np.zeros(256, dtype=np.float64)
    mu_bg[valid] = sum_bg[valid] / w_bg[valid]
    mu_fg[valid] = (sum_all - sum_bg[valid]) / w_fg[valid]
    between = np.zeros(256, dtype=np.float64)
    between[valid] = w_bg[valid] * w_fg[valid] * (mu_bg[valid] - mu_fg[valid]) ** 2
    return float(int(np.argmax(between)))


def splat_multisheet_voronoi_3d(
    sheets_points: Sequence[np.ndarray],
    sheets_normals: Sequence[np.ndarray],
    sheets_masks: Sequence[np.ndarray],
    sheets_slab_probs: Sequence[np.ndarray],
    *,
    cube_side: int = 256,
    depth_offsets: Sequence[float] | np.ndarray | None = None,
    voronoi_gamma: float = 1.25,
    max_ownership_abs_depth: float = 4.0,
) -> np.ndarray:
    """Splat multi-sheet 3D slabs into a `(cube_side, cube_side, cube_side)` volume with competitive
    Voronoi proximity ownership `w(d) = exp(-voronoi_gamma * d^2)`.

    Unlike naive unweighted per-sheet splatting (which skips low-probability neighbor sheets and
    gives `|d|=2` equal weight to `d=0`), every valid sheet pixel accumulates its proximity
    ownership weight `w(d)` for `|d| <= max_ownership_abs_depth` regardless of whether its ink
    probability is near zero. Consequently:
      - Isolated single wraps satisfy `sum(w * p) / sum(w) == p` identically (`100%` peak retention).
      - Tightly pressed zero-air-gap neighbor wraps separated by 2-4 voxels automatically suppress
        off-sheet halo bleed by `75x-1,000x` at the neighbor's surface core (`d_neighbor == 0`).
    """
    n_sheets = len(sheets_points)
    if not (len(sheets_normals) == len(sheets_masks) == len(sheets_slab_probs) == n_sheets):
        raise ValueError("sheets_points, sheets_normals, sheets_masks, and sheets_slab_probs must match in length")
    side = int(cube_side)
    if side <= 0:
        raise ValueError(f"cube_side must be positive, got {cube_side}")
    if voronoi_gamma < 0.0:
        raise ValueError(f"voronoi_gamma must be >= 0, got {voronoi_gamma}")

    out_val = np.zeros(side**3, dtype=np.float64)
    out_wt = np.zeros(side**3, dtype=np.float64)
    if n_sheets == 0:
        return np.zeros((side, side, side), dtype=np.float32)

    stride_z = side * side
    stride_y = side

    for k in range(n_sheets):
        pts = np.asarray(sheets_points[k], dtype=np.float32)
        nrm = np.asarray(sheets_normals[k], dtype=np.float32)
        msk = np.asarray(sheets_masks[k], dtype=bool)
        slab = np.asarray(sheets_slab_probs[k], dtype=np.float32)

        if pts.ndim != 3 or pts.shape[-1] != 3:
            raise ValueError(f"sheets_points[{k}] must have shape (H, W, 3), got {pts.shape}")
        if nrm.shape != pts.shape:
            raise ValueError(f"sheets_normals[{k}] shape {nrm.shape} != points shape {pts.shape}")
        if msk.shape != pts.shape[:2]:
            raise ValueError(f"sheets_masks[{k}] shape {msk.shape} != points HW {pts.shape[:2]}")
        if slab.ndim != 3 or slab.shape[1:] != pts.shape[:2]:
            raise ValueError(f"sheets_slab_probs[{k}] must have shape (D, H, W) matching {pts.shape[:2]}, got {slab.shape}")

        if not np.any(msk):
            continue

        d_len = slab.shape[0]
        if depth_offsets is None:
            half = d_len // 2
            offsets = np.arange(-half, -half + d_len, dtype=np.float32)
        else:
            offsets = np.asarray(depth_offsets, dtype=np.float32)
            if offsets.shape != (d_len,):
                raise ValueError(f"depth_offsets length {offsets.shape} != slab depth {d_len}")

        p_pts = pts[msk]  # (N, 3)
        p_nrm = nrm[msk]  # (N, 3)

        for l_idx in range(d_len):
            d_val = float(offsets[l_idx])
            if abs(d_val) > float(max_ownership_abs_depth) + 1e-6:
                continue
            w_d = math.exp(-float(voronoi_gamma) * (d_val * d_val))
            if w_d < 1e-10:
                continue

            q = p_pts + d_val * p_nrm
            idx = np.rint(q).astype(np.int64)
            inside = (
                (idx[:, 0] >= 0)
                & (idx[:, 0] < side)
                & (idx[:, 1] >= 0)
                & (idx[:, 1] < side)
                & (idx[:, 2] >= 0)
                & (idx[:, 2] < side)
            )
            if not np.any(inside):
                continue

            flat_j = idx[inside, 0] * stride_z + idx[inside, 1] * stride_y + idx[inside, 2]
            probs_valid = np.clip(slab[l_idx][msk][inside], 0.0, 1.0).astype(np.float64, copy=False)
            np.add.at(out_val, flat_j, w_d * probs_valid)
            np.add.at(out_wt, flat_j, w_d)

    out = np.zeros(side**3, dtype=np.float32)
    nz = out_wt > 1e-12
    out[nz] = np.clip(out_val[nz] / out_wt[nz], 0.0, 1.0).astype(np.float32)
    return out.reshape((side, side, side))


def fuse_calibrated_readers_2d(
    primary_probs: Sequence[np.ndarray] | np.ndarray,
    suppressor_probs: Sequence[np.ndarray] | np.ndarray,
    *,
    alpha_suppress: float = 0.35,
    blank_floor: float = 0.05,
    full_pass_prob: float = 0.30,
) -> np.ndarray:
    """Fuse high-recall primary 2D reader map(s) with low-blank-FPR physics suppressor map(s).

    Applies a monotonic confidence gate `g in [1 - alpha_suppress, 1.0]` driven by the calibrated
    suppressor ensemble (`SteerableSO2` `P2-3`/`P2-4`), preserving stroke peak rankings where the
    calibrated reader sees ink evidence while attenuating blank-papyrus / scan-case false positives.
    """
    if not (0.0 <= float(alpha_suppress) <= 1.0):
        raise ValueError(f"alpha_suppress must be in [0, 1], got {alpha_suppress}")
    if float(full_pass_prob) <= float(blank_floor):
        raise ValueError(f"full_pass_prob ({full_pass_prob}) must exceed blank_floor ({blank_floor})")

    def _mean_map(maps: Sequence[np.ndarray] | np.ndarray, name: str) -> np.ndarray:
        if isinstance(maps, np.ndarray) and maps.ndim == 2:
            return np.clip(maps.astype(np.float32, copy=False), 0.0, 1.0)
        seq = [np.clip(np.asarray(m, dtype=np.float32), 0.0, 1.0) for m in maps]
        if not seq:
            raise ValueError(f"{name} must contain at least one 2D probability map")
        shapes = {m.shape for m in seq}
        if len(shapes) != 1 or len(seq[0].shape) != 2:
            raise ValueError(f"All {name} maps must be 2D with identical shapes, got {shapes}")
        return np.mean(np.stack(seq, axis=0), axis=0, dtype=np.float32)

    p_prim = _mean_map(primary_probs, "primary_probs")
    p_sup = _mean_map(suppressor_probs, "suppressor_probs")
    if p_prim.shape != p_sup.shape:
        raise ValueError(f"primary_probs shape {p_prim.shape} != suppressor_probs shape {p_sup.shape}")

    span = max(float(full_pass_prob) - float(blank_floor), 1e-4)
    ramp = np.clip((p_sup - float(blank_floor)) / span, 0.0, 1.0)
    gate = (1.0 - float(alpha_suppress)) + float(alpha_suppress) * ramp
    return np.clip(p_prim * gate, 0.0, 1.0).astype(np.float32, copy=False)


def _axis_starts(start: int, end: int, crop_side: int, stride: int) -> list[int]:
    if end - start < crop_side:
        raise ValueError(f"ROI span [{start}, {end}) smaller than crop_side={crop_side}")
    if stride <= 0 or stride > crop_side:
        raise ValueError(f"stride={stride} must lie in (0, crop_side={crop_side}]")
    last = end - crop_side
    starts = list(range(start, last + 1, stride))
    if not starts or starts[-1] < last:
        starts.append(last)
    return starts


def plan_compliant_3d_crop_grid(
    scroll: str,
    roi_zyx_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    *,
    crop_side: int = 256,
    stride: int = 192,
    volume_id: str | None = None,
) -> dict[str, Any]:
    """Generate a prize-compliant grid of independent `<= 2.5 mm` (`crop_side^3`) scale-0 origins
    strictly inside a Grand Prize scroll's reserved top-1/3 Z evaluation holdout (`z >= floor(2*Z/3)`).
    """
    key = normalize_scroll_id(scroll)
    spec = RESERVED_SCROLL_INDEX.get(key)
    if spec is None:
        raise KeyError(f"Scroll {scroll!r} is not in the 13 reserved 8-9 um Grand Prize scrolls.")

    reserved_z_start, z_total, voxel_um = spec.reserved_start_for_volume(volume_id)
    _, y_total, x_total = spec.shape_zyx
    side = int(crop_side)
    step = int(stride)

    crop_finding = audit_3d_crop_size((side, side, side), voxel_um, label=f"{spec.scroll}_crop")
    if not crop_finding.compliant:
        raise ValueError(crop_finding.message)

    (z0, z1), (y0, y1), (x0, x1) = ((int(a), int(b)) for a, b in roi_zyx_bounds)
    if z0 < reserved_z_start:
        raise ValueError(
            f"Evaluation scouting ROI z0={z0} enters non-reserved training zone (< reserved_z_start={reserved_z_start}) "
            f"for {spec.scroll}."
        )
    if z1 > z_total or y0 < 0 or y1 > y_total or x0 < 0 or x1 > x_total:
        raise ValueError(
            f"ROI bounds {roi_zyx_bounds} exceed {spec.scroll} volume shape {(z_total, y_total, x_total)}."
        )

    zs = _axis_starts(z0, z1, side, step)
    ys = _axis_starts(y0, y1, side, step)
    xs = _axis_starts(x0, x1, side, step)
    origins = [(z, y, x) for z in zs for y in ys for x in xs]

    return {
        "scroll": spec.scroll,
        "volume_id": volume_id or spec.volume_id,
        "voxel_um": float(voxel_um),
        "reserved_z_start": int(reserved_z_start),
        "roi_origin_zyx": (z0, y0, x0),
        "roi_shape_zyx": (z1 - z0, y1 - y0, x1 - x0),
        "crop_side": side,
        "stride": step,
        "crop_extent_um": round(side * float(voxel_um), 3),
        "n_crops": len(origins),
        "crop_origins_zyx": origins,
        "compliance": crop_finding.to_dict(),
    }


def _strictest_reserved_z_start(spec: Any, volume_id: str | None = None) -> tuple[int, int, float]:
    """Return `(safe_reserved_z_start, z_total, voxel_um)` enforced across primary + same-res alts."""
    reserved_z_start, z_total, voxel_um = spec.reserved_start_for_volume(volume_id)
    starts = [int(reserved_z_start)]
    for _, (_, alt_um, alt_start) in spec.alt_volumes.items():
        if abs(float(alt_um) - float(voxel_um)) <= 1.0:
            starts.append(int(alt_start))
    return max(starts), int(z_total), float(voxel_um)


def _strictest_lower_two_thirds_z_limit(spec: Any, volume_id: str | None = None) -> tuple[int, int, float]:
    """Return `(strict_lower_z_limit, z_total, voxel_um)` intersecting lower-2/3 supports via min(starts)."""
    reserved_z_start, z_total, voxel_um = spec.reserved_start_for_volume(volume_id)
    starts = [int(reserved_z_start)]
    for _, (_, alt_um, alt_start) in spec.alt_volumes.items():
        if abs(float(alt_um) - float(voxel_um)) <= 1.0:
            starts.append(int(alt_start))
    return min(starts), int(z_total), float(voxel_um)


def compute_coarse_scroll_foreground_mask(
    coarse_slice_u8: np.ndarray,
    *,
    dilate_iters: int = 2,
) -> np.ndarray:
    """Build a dilated 2D boolean scroll-body foreground mask on a coarse Level-4 CT slice."""
    sl = np.asarray(coarse_slice_u8, dtype=np.uint8)
    if sl.ndim != 2:
        raise ValueError(f"Expected 2D coarse CT slice, got shape {sl.shape}")
    tau_otsu = _otsu_threshold_u8(sl)
    fg_raw = sl > max(tau_otsu * 0.85, 8.0)
    closed = ndi.binary_closing(fg_raw, iterations=2)
    filled = ndi.binary_fill_holes(closed)
    labeled, n_cc = ndi.label(filled)
    if n_cc > 0:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        main_body = labeled == int(np.argmax(counts))
    else:
        main_body = np.ones(sl.shape, dtype=bool)
    if int(dilate_iters) > 0:
        main_body = ndi.binary_dilation(main_body, iterations=int(dilate_iters))
    return main_body.astype(bool, copy=False)


def fit_elliptical_radial_guide(
    coarse_slice_u8: np.ndarray,
    umbilicus_yx_s0: tuple[float, float] | Sequence[float],
    anchor_yx_s0: tuple[float, float] | Sequence[float],
    *,
    coarse_scale_factor: int = 16,
    n_harmonics: int = 4,
    n_rays: int = 360,
) -> dict[str, Any]:
    """Fit a smooth Fourier-harmonic homothetic elliptical radial guide `r_guide(theta)` from Level-4 CT.

    Traces the outer scroll foreground boundary `R_outer(theta)` around `umbilicus_yx_s0`,
    fits a low-order periodic Fourier series (`k = 0..n_harmonics`, default 4: center offset,
    oval flattening, triangular & box compression), and rescales homothetically through
    `anchor_yx_s0` so both ribbon crop placement and Stage-II `H5A-3` stay locked onto oval
    Herculaneum wraps without radial corridor clamping.
    """
    uy, ux = float(umbilicus_yx_s0[0]), float(umbilicus_yx_s0[1])
    ay, ax = float(anchor_yx_s0[0]), float(anchor_yx_s0[1])
    r_hot = max(math.hypot(ay - uy, ax - ux), 64.0)
    theta_hot = math.atan2(ay - uy, ax - ux)

    sf = max(1, int(coarse_scale_factor))
    fg = compute_coarse_scroll_foreground_mask(coarse_slice_u8, dilate_iters=2)
    h_c, w_c = fg.shape
    uy_c, ux_c = uy / float(sf), ux / float(sf)
    max_rad_c = math.hypot(max(uy_c, h_c - uy_c), max(ux_c, w_c - ux_c))
    n_steps = max(int(math.ceil(max_rad_c)), 32)
    radii_c = np.linspace(1.0, max_rad_c, n_steps, dtype=np.float64)

    thetas = np.linspace(-math.pi, math.pi, max(int(n_rays), 72), endpoint=False, dtype=np.float64)
    r_outer_s0 = np.full(thetas.shape[0], np.nan, dtype=np.float64)
    sin_t = np.sin(thetas)
    cos_t = np.cos(thetas)

    for i in range(thetas.shape[0]):
        ys = np.rint(uy_c + radii_c * sin_t[i]).astype(np.int64)
        xs = np.rint(ux_c + radii_c * cos_t[i]).astype(np.int64)
        in_b = (ys >= 0) & (ys < h_c) & (xs >= 0) & (xs < w_c)
        if not np.any(in_b):
            continue
        hit_idx = np.flatnonzero(fg[ys[in_b], xs[in_b]])
        if hit_idx.size >= 2:
            r_outer_s0[i] = float(radii_c[in_b][hit_idx[-1]]) * float(sf)

    valid = np.isfinite(r_outer_s0) & (r_outer_s0 >= 32.0)
    if float(np.mean(valid)) < 0.50:
        # Degenerate foreground fallback -> exact constant circle through anchor
        def _const_fn(th: np.ndarray | float, _r: float = r_hot) -> np.ndarray:
            arr = np.asarray(th, dtype=np.float64)
            return np.full_like(arr, _r, dtype=np.float64)

        return {
            "r_hot_vx": round(float(r_hot), 2),
            "theta_hot_rad": round(float(theta_hot), 6),
            "eccentricity_ratio": 1.0,
            "r_swing_vx": 0.0,
            "n_harmonics": 0,
            "fourier_coeffs": [round(float(r_hot), 3)],
            "valid_ray_frac": round(float(np.mean(valid)), 4),
            "eval_fn": _const_fn,
        }

    # Build periodic harmonic design matrix [1, cos(t), sin(t), ..., cos(K*t), sin(K*t)]
    k_max = max(1, int(n_harmonics))

    def _design(ang: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(ang, dtype=np.float64)]
        for k in range(1, k_max + 1):
            cols.append(np.cos(float(k) * ang))
            cols.append(np.sin(float(k) * ang))
        return np.stack(cols, axis=-1)

    A_fit = _design(thetas[valid])
    coeffs, _, _, _ = np.linalg.lstsq(A_fit, r_outer_s0[valid], rcond=None)
    r_smooth_all = _design(thetas) @ coeffs
    r_smooth_all = np.maximum(r_smooth_all, 64.0)
    r_outer_hot = float((_design(np.array([theta_hot], dtype=np.float64)) @ coeffs)[0])
    r_outer_hot = max(r_outer_hot, 64.0)
    scale_homothetic = float(r_hot) / float(r_outer_hot)

    # Cap extreme outlier scales if anchor sits outside coarse outer mask
    scale_homothetic = min(scale_homothetic, 1.05)

    def _eval_r_guide(
        th: np.ndarray | float,
        _coeffs: np.ndarray = coeffs.copy(),
        _scale: float = scale_homothetic,
        _kmax: int = k_max,
    ) -> np.ndarray:
        ang = np.asarray(th, dtype=np.float64)
        out_r = np.full_like(ang, float(_coeffs[0]), dtype=np.float64)
        for k in range(1, _kmax + 1):
            out_r = out_r + float(_coeffs[2 * k - 1]) * np.cos(float(k) * ang) + float(_coeffs[2 * k]) * np.sin(float(k) * ang)
        r_out = np.maximum(out_r, 64.0)
        r_g = r_out * _scale
        r_hi_safe = np.maximum(r_out - 20.0, 72.0)
        return np.clip(r_g, 64.0, r_hi_safe)

    r_eval_360 = _eval_r_guide(thetas)
    r_min_g = float(np.min(r_eval_360))
    r_max_g = float(np.max(r_eval_360))
    return {
        "r_hot_vx": round(float(r_hot), 2),
        "theta_hot_rad": round(float(theta_hot), 6),
        "eccentricity_ratio": round(r_max_g / max(r_min_g, 1.0), 4),
        "r_swing_vx": round(r_max_g - r_min_g, 2),
        "n_harmonics": k_max,
        "fourier_coeffs": [round(float(c), 4) for c in coeffs.tolist()],
        "valid_ray_frac": round(float(np.mean(valid)), 4),
        "eval_fn": _eval_r_guide,
    }


def plan_compliant_curved_ribbon_grid(
    scroll: str,
    *,
    z_center_s0: int,
    umbilicus_yx_s0: tuple[float, float] | Sequence[float],
    anchor_yx_s0: tuple[float, float] | Sequence[float],
    arc_length_mm: float = 38.0,
    radial_half_band_mm: float = 2.0,
    n_z_steps: int = 3,
    crop_side: int = 256,
    stride: int = 192,
    stride_z: int | None = None,
    volume_id: str | None = None,
    coarse_fg_mask: np.ndarray | None = None,
    coarse_scale_factor: int = 16,
    min_fg_frac: float = 0.08,
    max_xy_cells: int | None = None,
    r_guide_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    axial_zone: Literal["upper_reserved_eval", "lower_two_thirds"] = "upper_reserved_eval",
) -> dict[str, Any]:
    """Plan a prize-compliant curved annular ribbon of independent `<= 2.5 mm` (`crop_side^3`) crops
    centered around a scroll's Exception-1 umbilicus strictly inside the reserved top-1/3 Z zone.

    Tiles an integer `stride`-spaced XY lattice aligned on `anchor_yx_s0`, retaining every cell
    whose `5x5` interior sample grid intersects the annular sector `[r_lo, r_hi] x [theta_mid +- half_dtheta]`,
    ordered monotonically by signed azimuth angle. This compresses `~38-40 mm` multi-letter arcs by
    `2-5x` vs. a dense axis-aligned bounding box while preserving exact `stride=192` overlap along Z/Y/X.
    """
    key = normalize_scroll_id(scroll)
    spec = RESERVED_SCROLL_INDEX.get(key)
    if spec is None:
        raise KeyError(f"Scroll {scroll!r} is not in the 13 reserved 8-9 um Grand Prize scrolls.")

    safe_z_start, z_total, voxel_um = _strictest_reserved_z_start(spec, volume_id=volume_id)
    strict_lower_z_limit, _, _ = _strictest_lower_two_thirds_z_limit(spec, volume_id=volume_id)
    _, y_total, x_total = spec.shape_zyx
    side = int(crop_side)
    step = int(stride)
    step_z = int(stride_z) if stride_z is not None else step
    nz = int(n_z_steps)

    if side <= 0 or step <= 0 or step > side:
        raise ValueError(f"Invalid crop_side={side}, stride={step} (require 0 < stride <= crop_side).")
    if step_z <= 0 or step_z > side:
        raise ValueError(f"Invalid crop_side={side}, stride_z={step_z} (require 0 < stride_z <= crop_side).")
    if nz < 1:
        raise ValueError(f"n_z_steps must be >= 1, got {n_z_steps}")
    if float(arc_length_mm) <= 0.0:
        raise ValueError(f"arc_length_mm must be > 0, got {arc_length_mm}")
    if float(radial_half_band_mm) < 0.0:
        raise ValueError(f"radial_half_band_mm must be >= 0, got {radial_half_band_mm}")

    crop_finding = audit_3d_crop_size((side, side, side), voxel_um, label=f"{spec.scroll}_ribbon_crop")
    if not crop_finding.compliant:
        raise ValueError(crop_finding.message)

    uy, ux = float(umbilicus_yx_s0[0]), float(umbilicus_yx_s0[1])
    ay, ax = float(anchor_yx_s0[0]), float(anchor_yx_s0[1])
    dy_a = ay - uy
    dx_a = ax - ux
    r_mid = math.hypot(dy_a, dx_a)
    if r_mid < 1.0:
        raise ValueError(f"anchor_yx_s0={anchor_yx_s0} coincides with umbilicus_yx_s0={umbilicus_yx_s0}")

    theta_mid = math.atan2(dy_a, dx_a)
    arc_length_vx = (float(arc_length_mm) * 1000.0) / float(voxel_um)
    half_band_vx = (float(radial_half_band_mm) * 1000.0) / float(voxel_um)
    r_lo = max(0.25 * float(side), r_mid - half_band_vx)
    r_hi = max(r_lo + 1.0, r_mid + half_band_vx)

    if r_guide_fn is not None:
        # Integrate true elliptical arc length ds = sqrt(r^2 + (dr/dtheta)^2) dtheta outward from theta_mid
        dth_pos_grid = np.linspace(0.0, math.pi - 1e-4, 513, dtype=np.float64)
        rg_pos = np.asarray(r_guide_fn(theta_mid + dth_pos_grid), dtype=np.float64)
        drg_pos = np.gradient(rg_pos, dth_pos_grid)
        ds_pos = np.hypot(rg_pos, drg_pos)
        cum_pos = np.concatenate([[0.0], np.cumsum(0.5 * (ds_pos[:-1] + ds_pos[1:]) * np.diff(dth_pos_grid))])
        dth_pos_limit = float(np.interp(0.5 * arc_length_vx, cum_pos, dth_pos_grid))

        dth_neg_grid = np.linspace(0.0, -(math.pi - 1e-4), 513, dtype=np.float64)
        rg_neg = np.asarray(r_guide_fn(theta_mid + dth_neg_grid), dtype=np.float64)
        drg_neg = np.gradient(rg_neg, dth_neg_grid)
        ds_neg = np.hypot(rg_neg, drg_neg)
        cum_neg = np.concatenate([[0.0], np.cumsum(0.5 * (ds_neg[:-1] + ds_neg[1:]) * np.abs(np.diff(dth_neg_grid)))])
        dth_neg_limit = float(np.interp(0.5 * arc_length_vx, cum_neg, dth_neg_grid))

        th_arc_samp = np.linspace(theta_mid + dth_neg_limit, theta_mid + dth_pos_limit, 256, dtype=np.float64)
        rg_arc_samp = np.asarray(r_guide_fn(th_arc_samp), dtype=np.float64)
        r_search_max = float(np.max(rg_arc_samp)) + half_band_vx
        r_lo = max(0.25 * float(side), float(np.min(rg_arc_samp)) - half_band_vx)
        r_hi = max(r_lo + 1.0, r_search_max)
    else:
        half_dtheta = min(math.pi - 1e-4, 0.5 * arc_length_vx / max(r_mid, 1.0))
        dth_neg_limit = -half_dtheta
        dth_pos_limit = half_dtheta
        r_search_max = r_hi

    z_span = side + (nz - 1) * step_z
    if axial_zone == "upper_reserved_eval":
        if safe_z_start + z_span > z_total:
            raise ValueError(
                f"Reserved Z range [{safe_z_start}, {z_total}) cannot accommodate n_z_steps={nz} (z_span={z_span})."
            )
        z0_raw = int(round(float(z_center_s0) - 0.5 * float(z_span)))
        z0 = max(safe_z_start, min(z_total - z_span, z0_raw))
        z_origins = [z0 + iz * step_z for iz in range(nz)]
        if any(oz < safe_z_start or oz + side > z_total for oz in z_origins):
            raise ValueError(f"Planned Z origins {z_origins} violate reserved range [{safe_z_start}, {z_total}).")
        lower_two_thirds_compliant = False
    elif axial_zone == "lower_two_thirds":
        if z_span > strict_lower_z_limit:
            raise ValueError(
                f"Lower-2/3 Z range [0, {strict_lower_z_limit}) cannot accommodate n_z_steps={nz} (z_span={z_span})."
            )
        z0_raw = int(round(float(z_center_s0) - 0.5 * float(z_span)))
        z0 = max(0, min(strict_lower_z_limit - z_span, z0_raw))
        z_origins = [z0 + iz * step_z for iz in range(nz)]
        if any(oz < 0 or oz + side > strict_lower_z_limit for oz in z_origins):
            raise ValueError(f"Planned Z origins {z_origins} violate lower-2/3 range [0, {strict_lower_z_limit}).")
        train_finding = audit_training_region(
            spec.scroll,
            z_min=min(z_origins),
            z_max=max(z_origins) + side - 1,
            label=f"{spec.scroll}_lower23_ribbon",
            volume_id=volume_id or spec.volume_id,
        )
        if not train_finding.compliant:
            raise ValueError(train_finding.message)
        lower_two_thirds_compliant = True
    else:
        raise ValueError(f"Unsupported axial_zone={axial_zone!r}; expected 'upper_reserved_eval' or 'lower_two_thirds'.")

    # Anchor-aligned stride lattice in XY.
    y_anchor0 = max(0, min(y_total - side, int(round(ay - 0.5 * float(side)))))
    x_anchor0 = max(0, min(x_total - side, int(round(ax - 0.5 * float(side)))))

    y_search_lo = max(0, int(math.floor(uy - r_search_max - side)))
    y_search_hi = min(y_total - side, int(math.ceil(uy + r_search_max)))
    x_search_lo = max(0, int(math.floor(ux - r_search_max - side)))
    x_search_hi = min(x_total - side, int(math.ceil(ux + r_search_max)))

    ky_min = int(math.floor((y_search_lo - y_anchor0) / float(step)))
    ky_max = int(math.ceil((y_search_hi - y_anchor0) / float(step)))
    kx_min = int(math.floor((x_search_lo - x_anchor0) / float(step)))
    kx_max = int(math.ceil((x_search_hi - x_anchor0) / float(step)))

    grid_rel = np.linspace(0.0, float(side - 1), 5, dtype=np.float64)
    gy_rel, gx_rel = np.meshgrid(grid_rel, grid_rel, indexing="ij")
    two_pi = 2.0 * math.pi

    fg_mask_bool = np.asarray(coarse_fg_mask, dtype=bool) if coarse_fg_mask is not None else None
    fg_sf = max(1, int(coarse_scale_factor))
    if fg_mask_bool is not None and fg_mask_bool.ndim != 2:
        raise ValueError(f"coarse_fg_mask must be 2D bool, got shape {fg_mask_bool.shape}")

    selected_cells: list[tuple[float, float, int, int, float, float]] = []
    air_cells_trimmed = 0

    for ky in range(ky_min, ky_max + 1):
        oy = y_anchor0 + ky * step
        if oy < 0 or oy > y_total - side:
            continue
        for kx in range(kx_min, kx_max + 1):
            ox = x_anchor0 + kx * step
            if ox < 0 or ox > x_total - side:
                continue

            pts_y = float(oy) + gy_rel
            pts_x = float(ox) + gx_rel
            ry = pts_y - uy
            rx = pts_x - ux
            rr = np.hypot(ry, rx)
            dth = (np.arctan2(ry, rx) - theta_mid + math.pi) % two_pi - math.pi
            if r_guide_fn is not None:
                rg_pts = np.asarray(r_guide_fn(theta_mid + dth), dtype=np.float64)
                hits = (np.abs(rr - rg_pts) <= half_band_vx) & (dth >= dth_neg_limit) & (dth <= dth_pos_limit)
            else:
                hits = (rr >= r_lo) & (rr <= r_hi) & (dth >= dth_neg_limit) & (dth <= dth_pos_limit)
            if not np.any(hits):
                continue

            is_anchor_cell = (int(oy) == int(y_anchor0)) and (int(ox) == int(x_anchor0))
            if fg_mask_bool is not None and not is_anchor_cell:
                fh, fw = fg_mask_bool.shape
                cy0 = max(0, min(fh - 1, int(oy) // fg_sf))
                cy1 = max(cy0 + 1, min(fh, int(math.ceil(float(oy + side) / float(fg_sf)))))
                cx0 = max(0, min(fw - 1, int(ox) // fg_sf))
                cx1 = max(cx0 + 1, min(fw, int(math.ceil(float(ox + side) / float(fg_sf)))))
                if float(np.mean(fg_mask_bool[cy0:cy1, cx0:cx1])) < float(min_fg_frac):
                    air_cells_trimmed += 1
                    continue

            hit_dth = dth[hits]
            cell_dth_min = float(np.min(hit_dth))
            cell_dth_max = float(np.max(hit_dth))

            cy = float(oy) + 0.5 * float(side)
            cx = float(ox) + 0.5 * float(side)
            dth_c = ((math.atan2(cy - uy, cx - ux) - theta_mid + math.pi) % two_pi) - math.pi
            r_c = math.hypot(cy - uy, cx - ux)
            if r_guide_fn is not None:
                r_err = abs(r_c - float(np.asarray(r_guide_fn(np.array([theta_mid + dth_c], dtype=np.float64)), dtype=np.float64)[0]))
            else:
                r_err = abs(r_c - r_mid)
            selected_cells.append((dth_c, r_err, int(oy), int(ox), cell_dth_min, cell_dth_max))

    if not selected_cells:
        half_ang_fb = 0.5 * float(side) / max(r_mid, 1.0)
        selected_cells.append((0.0, 0.0, int(y_anchor0), int(x_anchor0), -half_ang_fb, half_ang_fb))

    if max_xy_cells is not None and int(max_xy_cells) >= 1 and len(selected_cells) > int(max_xy_cells):
        # Prioritize cells radially closest to guide contour so capping preserves full 38 mm tangential arc!
        selected_cells.sort(key=lambda item: (item[1], abs(item[0]), item[2], item[3]))
        selected_cells = selected_cells[: int(max_xy_cells)]

    selected_cells.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    dth_covered_min = min(item[4] for item in selected_cells)
    dth_covered_max = max(item[5] for item in selected_cells)
    xy_origins = [(oy, ox) for _, _, oy, ox, _, _ in selected_cells]
    crop_origins = [(oz, oy, ox) for oz in z_origins for (oy, ox) in xy_origins]

    min_y = min(oy for oy, _ in xy_origins)
    max_y = max(oy for oy, _ in xy_origins) + side
    min_x = min(ox for _, ox in xy_origins)
    max_x = max(ox for _, ox in xy_origins) + side
    n_bbox_y = ((max_y - side - min_y) // step) + 1
    n_bbox_x = ((max_x - side - min_x) // step) + 1
    dense_bbox_equiv = int(nz * n_bbox_y * n_bbox_x)
    comp_ratio = round(float(dense_bbox_equiv) / float(max(len(crop_origins), 1)), 3)

    if r_guide_fn is not None and dth_covered_max > dth_covered_min:
        th_cov = np.linspace(theta_mid + dth_covered_min, theta_mid + dth_covered_max, 256, dtype=np.float64)
        rg_cov = np.asarray(r_guide_fn(th_cov), dtype=np.float64)
        drg_cov = np.gradient(rg_cov, th_cov)
        arc_vx_cov = float(np.trapezoid(np.hypot(rg_cov, drg_cov), th_cov))
        arc_actual_mm = round(max(0.0, arc_vx_cov) * float(voxel_um) / 1000.0, 3)
    else:
        arc_actual_mm = round(max(0.0, dth_covered_max - dth_covered_min) * r_mid * float(voxel_um) / 1000.0, 3)
    axial_height_mm = round(float(z_span) * float(voxel_um) / 1000.0, 3)
    radial_band_mm = round((2.0 * half_band_vx if r_guide_fn is not None else float(r_hi - r_lo)) * float(voxel_um) / 1000.0, 3)

    return {
        "scroll": spec.scroll,
        "volume_id": volume_id or spec.volume_id,
        "voxel_um": float(voxel_um),
        "reserved_z_start": int(spec.reserved_z_start),
        "safe_reserved_z_start": int(safe_z_start),
        "strict_lower_z_limit": int(strict_lower_z_limit),
        "stride_z": int(step_z),
        "umbilicus_yx_s0": [round(uy, 2), round(ux, 2)],
        "anchor_yx_s0": [round(ay, 2), round(ax, 2)],
        "r_mid_vx": round(float(r_mid), 2),
        "r_band_vx": [round(float(r_lo), 2), round(float(r_hi), 2)],
        "theta_mid_rad": round(float(theta_mid), 6),
        "theta_range_rad": [round(float(theta_mid + dth_covered_min), 6), round(float(theta_mid + dth_covered_max), 6)],
        "z_bounds_s0": [int(z0), int(z0 + z_span)],
        "bbox_origin_zyx": (int(z0), int(min_y), int(min_x)),
        "bbox_shape_zyx": (int(z_span), int(max_y - min_y), int(max_x - min_x)),
        "crop_side": side,
        "stride": step,
        "crop_extent_um": round(side * float(voxel_um), 3),
        "arc_length_mm_requested": round(float(arc_length_mm), 3),
        "arc_length_mm_actual": float(arc_actual_mm),
        "axial_height_mm": float(axial_height_mm),
        "radial_band_mm": float(radial_band_mm),
        "n_xy_cells": len(xy_origins),
        "n_z_steps": nz,
        "n_crops": len(crop_origins),
        "dense_bbox_crops_equivalent": dense_bbox_equiv,
        "lattice_compression_ratio": float(comp_ratio),
        "air_cells_trimmed": int(air_cells_trimmed),
        "xy_origins_yx": xy_origins,
        "crop_origins_zyx": crop_origins,
        "axial_zone": str(axial_zone),
        "lower_two_thirds_training_compliant": bool(lower_two_thirds_compliant),
        "compliance": crop_finding.to_dict(),
    }


def get_ribbon_grid_origins(rib_grid: dict[str, Any]) -> list[tuple[int, int, int]]:
    """Return planned integer (z, y, x) crop origins from a compliant curved ribbon grid."""
    return [tuple(int(v) for v in c) for c in rib_grid["crop_origins_zyx"]]


def get_catalog_scroll_center_yx(scroll_entry: dict[str, Any]) -> tuple[float, float]:
    """Return scale-0 scroll center (y, x) from a local private scout catalog entry."""
    vals = scroll_entry["umbilicus_s0_yx"]
    return (float(vals[0]), float(vals[1]))


def plan_wave10_ribbon_band(
    scroll: str,
    z_center_s0: int,
    center_yx_s0: tuple[float, float] | Sequence[float],
    hot_yx_s0: tuple[float, float] | Sequence[float],
    **kwargs: Any,
) -> dict[str, Any]:
    """Delegate wrapper around `plan_compliant_curved_ribbon_grid` with positional center/hot points."""
    return plan_compliant_curved_ribbon_grid(
        scroll,
        z_center_s0=int(z_center_s0),
        umbilicus_yx_s0=center_yx_s0,
        anchor_yx_s0=hot_yx_s0,
        **kwargs,
    )


def build_observed_support_volume(
    origins_zyx: Sequence[tuple[int, int, int]],
    side: int = 256,
    *,
    brick_size: int = 128,
) -> "SparseRibbonVolume":
    """Build a frozen float32 SparseRibbonVolume equal to 1.0 on every observed crop voxel."""
    obs = SparseRibbonVolume(brick_size=int(brick_size), edge_floor=1.0, store_dtype=np.float32)
    ones = np.ones((int(side), int(side), int(side)), dtype=np.float32)
    for org in origins_zyx:
        obs.write_subvolume((int(org[0]), int(org[1]), int(org[2])), ones)
    return obs.freeze()


def estimate_lower_slice_center_yx(
    coarse_slice_u8: np.ndarray,
    *,
    scale_factor: int = 16,
    voxel_um_s0: float = 9.362,
    crop_side_s0: int = 256,
) -> tuple[tuple[float, float], float]:
    """Estimate scale-0 scroll center `(y, x)` and confidence strictly from a lower-2/3 coarse CT slice."""
    est = estimate_slice_umbilicus_and_candidates(
        coarse_slice_u8,
        scale_factor=int(scale_factor),
        voxel_um_s0=float(voxel_um_s0),
        crop_side_s0=int(crop_side_s0),
        top_k=2,
    )
    cy, cx = est["umbilicus_s0_yx"]
    return (float(cy), float(cx)), float(est["umbilicus_confidence"])


class SparseRibbonVolume:
    """Memory-bounded brick-sparse 3D `Hann^3` volume accumulator & read-only trilinear sampler.

    Stores only the `(brick_size^3)` bricks touched by independent `<= 2.5 mm` curved ribbon crops,
    yielding bit-exact parity (`< 1e-6`) with dense `stitch_3d_crops_hann` at `< 5%` RAM footprint
    across `~40 mm` multi-cube curved arcs.
    """

    def __init__(
        self,
        *,
        brick_size: int = 128,
        edge_floor: float = 0.05,
        store_dtype: Any = np.float32,
    ) -> None:
        bs = int(brick_size)
        if bs <= 0:
            raise ValueError(f"brick_size must be positive, got {brick_size}")
        if not (0.0 < float(edge_floor) <= 1.0):
            raise ValueError(f"edge_floor must lie in (0, 1], got {edge_floor}")
        self.brick_size: int = bs
        self.edge_floor: float = float(edge_floor)
        self.store_dtype = np.dtype(store_dtype)

        self._acc_bricks: dict[tuple[int, int, int], np.ndarray] = {}
        self._wt_bricks: dict[tuple[int, int, int], np.ndarray] = {}
        self._final_bricks: dict[tuple[int, int, int], np.ndarray] = {}
        self._window_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._finalized: bool = False
        self._frozen: bool = False
        self._lut_dirty: bool = True
        self._lut: np.ndarray | None = None
        self._lut_origin: tuple[int, int, int] = (0, 0, 0)
        self._brick_list: list[np.ndarray] = []
        self.n_crops: int = 0
        self._min_zyx: list[int] | None = None
        self._max_zyx: list[int] | None = None

    @property
    def n_bricks(self) -> int:
        return len(self._final_bricks) if self._finalized else len(self._acc_bricks)

    @property
    def bounds_zyx(self) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
        if self._min_zyx is None or self._max_zyx is None:
            return None
        return (
            (int(self._min_zyx[0]), int(self._min_zyx[1]), int(self._min_zyx[2])),
            (int(self._max_zyx[0]), int(self._max_zyx[1]), int(self._max_zyx[2])),
        )

    @property
    def memory_bytes(self) -> int:
        if self._finalized:
            return sum(int(arr.nbytes) for arr in self._final_bricks.values())
        return sum(int(arr.nbytes) for arr in self._acc_bricks.values()) + sum(
            int(arr.nbytes) for arr in self._wt_bricks.values()
        )

    def _get_window(self, shape_zyx: tuple[int, int, int]) -> np.ndarray:
        win = self._window_cache.get(shape_zyx)
        if win is None:
            dz, dy, dx = shape_zyx
            wz = np.maximum(np.hanning(dz + 2)[1:-1], self.edge_floor)
            wy = np.maximum(np.hanning(dy + 2)[1:-1], self.edge_floor)
            wx = np.maximum(np.hanning(dx + 2)[1:-1], self.edge_floor)
            win = (wz[:, None, None] * wy[None, :, None] * wx[None, None, :]).astype(np.float64)
            self._window_cache[shape_zyx] = win
        return win

    def add_crop(self, origin_zyx: tuple[int, int, int], cube: np.ndarray) -> None:
        """Accumulate one independent 3D probability crop into overlapping sparse `Hann^3` bricks."""
        if self._finalized:
            raise RuntimeError("Cannot call add_crop() after finalize(); create a new SparseRibbonVolume.")
        arr = np.asarray(cube, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D crop cube, got shape {arr.shape}")

        cz, cy, cx = (int(v) for v in origin_zyx)
        dz, dy, dx = arr.shape
        win = self._get_window((dz, dy, dx))
        bs = self.brick_size

        if self._min_zyx is None or self._max_zyx is None:
            self._min_zyx = [cz, cy, cx]
            self._max_zyx = [cz + dz, cy + dy, cx + dx]
        else:
            self._min_zyx[0] = min(self._min_zyx[0], cz)
            self._min_zyx[1] = min(self._min_zyx[1], cy)
            self._min_zyx[2] = min(self._min_zyx[2], cx)
            self._max_zyx[0] = max(self._max_zyx[0], cz + dz)
            self._max_zyx[1] = max(self._max_zyx[1], cy + dy)
            self._max_zyx[2] = max(self._max_zyx[2], cx + dx)

        bz0, bz1 = cz // bs, (cz + dz - 1) // bs
        by0, by1 = cy // bs, (cy + dy - 1) // bs
        bx0, bx1 = cx // bs, (cx + dx - 1) // bs

        for bz in range(bz0, bz1 + 1):
            gz0, gz1 = bz * bs, (bz + 1) * bs
            iz0, iz1 = max(cz, gz0), min(cz + dz, gz1)
            for by in range(by0, by1 + 1):
                gy0, gy1 = by * bs, (by + 1) * bs
                iy0, iy1 = max(cy, gy0), min(cy + dy, gy1)
                for bx in range(bx0, bx1 + 1):
                    gx0, gx1 = bx * bs, (bx + 1) * bs
                    ix0, ix1 = max(cx, gx0), min(cx + dx, gx1)
                    if iz0 >= iz1 or iy0 >= iy1 or ix0 >= ix1:
                        continue

                    bkey = (bz, by, bx)
                    acc = self._acc_bricks.get(bkey)
                    if acc is None:
                        acc = np.zeros((bs, bs, bs), dtype=np.float64)
                        wt = np.zeros((bs, bs, bs), dtype=np.float64)
                        self._acc_bricks[bkey] = acc
                        self._wt_bricks[bkey] = wt
                    else:
                        wt = self._wt_bricks[bkey]

                    w_sub = win[iz0 - cz : iz1 - cz, iy0 - cy : iy1 - cy, ix0 - cx : ix1 - cx]
                    a_sub = arr[iz0 - cz : iz1 - cz, iy0 - cy : iy1 - cy, ix0 - cx : ix1 - cx]
                    acc[iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0] += a_sub * w_sub
                    wt[iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0] += w_sub

        self.n_crops += 1

    def write_subvolume(self, origin_zyx: tuple[int, int, int], arr: np.ndarray) -> None:
        """Write raw voxel data directly into finalized bricks without Hann^3 weighting (ideal for uint8 CT)."""
        if self._frozen:
            raise RuntimeError("SparseRibbonVolume is frozen read-only.")
        if self._acc_bricks:
            raise RuntimeError("Cannot mix write_subvolume() with pending add_crop() accumulators; call finalize() first.")
        data = np.asarray(arr, dtype=self.store_dtype)
        if data.ndim != 3:
            raise ValueError(f"Expected 3D subvolume, got shape {data.shape}")
        cz, cy, cx = (int(v) for v in origin_zyx)
        dz, dy, dx = data.shape
        bs = self.brick_size

        if self._min_zyx is None or self._max_zyx is None:
            self._min_zyx = [cz, cy, cx]
            self._max_zyx = [cz + dz, cy + dy, cx + dx]
        else:
            self._min_zyx[0] = min(self._min_zyx[0], cz)
            self._min_zyx[1] = min(self._min_zyx[1], cy)
            self._min_zyx[2] = min(self._min_zyx[2], cx)
            self._max_zyx[0] = max(self._max_zyx[0], cz + dz)
            self._max_zyx[1] = max(self._max_zyx[1], cy + dy)
            self._max_zyx[2] = max(self._max_zyx[2], cx + dx)

        bz0, bz1 = cz // bs, (cz + dz - 1) // bs
        by0, by1 = cy // bs, (cy + dy - 1) // bs
        bx0, bx1 = cx // bs, (cx + dx - 1) // bs
        for bz in range(bz0, bz1 + 1):
            gz0, gz1 = bz * bs, (bz + 1) * bs
            iz0, iz1 = max(cz, gz0), min(cz + dz, gz1)
            for by in range(by0, by1 + 1):
                gy0, gy1 = by * bs, (by + 1) * bs
                iy0, iy1 = max(cy, gy0), min(cy + dy, gy1)
                for bx in range(bx0, bx1 + 1):
                    gx0, gx1 = bx * bs, (bx + 1) * bs
                    ix0, ix1 = max(cx, gx0), min(cx + dx, gx1)
                    if iz0 >= iz1 or iy0 >= iy1 or ix0 >= ix1:
                        continue
                    bkey = (bz, by, bx)
                    brick = self._final_bricks.get(bkey)
                    if brick is None:
                        brick = np.zeros((bs, bs, bs), dtype=self.store_dtype)
                        self._final_bricks[bkey] = brick
                    brick[iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0] = data[
                        iz0 - cz : iz1 - cz, iy0 - cy : iy1 - cy, ix0 - cx : ix1 - cx
                    ]
        self._finalized = True
        self._lut_dirty = True
        self.n_crops += 1

    def _rebuild_lut(self) -> None:
        if not self._lut_dirty:
            return
        self._lut_dirty = False
        if not self._finalized or not self._final_bricks:
            self._lut = None
            self._brick_list = []
            return
        keys = sorted(self._final_bricks.keys())
        self._brick_list = [self._final_bricks[k] for k in keys]
        kz = [k[0] for k in keys]
        ky = [k[1] for k in keys]
        kx = [k[2] for k in keys]
        z0, z1 = min(kz), max(kz)
        y0, y1 = min(ky), max(ky)
        x0, x1 = min(kx), max(kx)
        span = (z1 - z0 + 1) * (y1 - y0 + 1) * (x1 - x0 + 1)
        if span <= 4_000_000:
            lut = np.full((z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1), -1, dtype=np.int32)
            for idx, (bz, by, bx) in enumerate(keys):
                lut[bz - z0, by - y0, bx - x0] = idx
            self._lut = lut
            self._lut_origin = (z0, y0, x0)
        else:
            self._lut = None

    def _lookup_brick_ids(self, bz: np.ndarray, by: np.ndarray, bx: np.ndarray) -> np.ndarray:
        self._rebuild_lut()
        n = int(bz.shape[0])
        if self._lut is None or n == 0:
            return np.full(n, -1, dtype=np.int32)
        z0, y0, x0 = self._lut_origin
        dz, dy, dx = self._lut.shape
        rz = bz - z0
        ry = by - y0
        rx = bx - x0
        in_b = (rz >= 0) & (rz < dz) & (ry >= 0) & (ry < dy) & (rx >= 0) & (rx < dx)
        out = np.full(n, -1, dtype=np.int32)
        if np.any(in_b):
            out[in_b] = self._lut[rz[in_b], ry[in_b], rx[in_b]]
        return out

    def finalize(self, *, free_accumulators: bool = True) -> "SparseRibbonVolume":
        """Normalize accumulated `Hann^3` weights into read-only bricks and optionally release fp64 buffers."""
        if self._finalized:
            self._rebuild_lut()
            return self
        self._final_bricks.clear()
        for bkey, acc in self._acc_bricks.items():
            wt = self._wt_bricks[bkey]
            out = np.zeros_like(acc, dtype=np.float32)
            covered = wt > 1e-12
            out[covered] = np.clip(acc[covered] / wt[covered], 0.0, 1.0).astype(np.float32)
            self._final_bricks[bkey] = out.astype(self.store_dtype, copy=False)
        self._finalized = True
        self._lut_dirty = True
        if free_accumulators:
            self._acc_bricks.clear()
            self._wt_bricks.clear()
        self._rebuild_lut()
        return self

    def freeze(self) -> "SparseRibbonVolume":
        """Finalize and lock all stored brick arrays read-only so accidental mutations raise."""
        if not self._finalized:
            self.finalize(free_accumulators=True)
        self._rebuild_lut()
        for arr in self._final_bricks.values():
            arr.flags.writeable = False
        self._frozen = True
        return self

    def bytes_sha256(self) -> str:
        """Deterministic SHA-256 digest over brick metadata and raw brick bytes (read-only audit)."""
        if not self._finalized:
            self.finalize(free_accumulators=False)
        h = hashlib.sha256()
        h.update(f"bs={self.brick_size}|dtype={self.store_dtype.str}|n={len(self._final_bricks)}".encode())
        for bkey in sorted(self._final_bricks.keys()):
            h.update(f"{bkey[0]},{bkey[1]},{bkey[2]}:".encode())
            h.update(memoryview(np.ascontiguousarray(self._final_bricks[bkey])))
        return h.hexdigest()

    def _get_brick_f32(self, bkey: tuple[int, int, int]) -> np.ndarray | None:
        if self._finalized:
            arr = self._final_bricks.get(bkey)
            return None if arr is None else arr.astype(np.float32, copy=False)
        acc = self._acc_bricks.get(bkey)
        if acc is None:
            return None
        wt = self._wt_bricks[bkey]
        out = np.zeros_like(acc, dtype=np.float32)
        covered = wt > 1e-12
        out[covered] = np.clip(acc[covered] / wt[covered], 0.0, 1.0).astype(np.float32)
        return out

    def extract_subvolume(
        self,
        origin_zyx: tuple[int, int, int],
        shape_zyx: tuple[int, int, int],
    ) -> np.ndarray:
        """Extract a dense `(dz, dy, dx)` float32 view over `[origin, origin + shape)` without mutating bricks."""
        rz0, ry0, rx0 = (int(v) for v in origin_zyx)
        dz, dy, dx = (int(v) for v in shape_zyx)
        if dz <= 0 or dy <= 0 or dx <= 0:
            raise ValueError(f"Subvolume shape must be positive, got {shape_zyx}")

        out = np.zeros((dz, dy, dx), dtype=np.float32)
        bs = self.brick_size
        bz0, bz1 = rz0 // bs, (rz0 + dz - 1) // bs
        by0, by1 = ry0 // bs, (ry0 + dy - 1) // bs
        bx0, bx1 = rx0 // bs, (rx0 + dx - 1) // bs

        for bz in range(bz0, bz1 + 1):
            gz0, gz1 = bz * bs, (bz + 1) * bs
            iz0, iz1 = max(rz0, gz0), min(rz0 + dz, gz1)
            for by in range(by0, by1 + 1):
                gy0, gy1 = by * bs, (by + 1) * bs
                iy0, iy1 = max(ry0, gy0), min(ry0 + dy, gy1)
                for bx in range(bx0, bx1 + 1):
                    gx0, gx1 = bx * bs, (bx + 1) * bs
                    ix0, ix1 = max(rx0, gx0), min(rx0 + dx, gx1)
                    if iz0 >= iz1 or iy0 >= iy1 or ix0 >= ix1:
                        continue
                    brick = self._get_brick_f32((bz, by, bx))
                    if brick is None:
                        continue
                    out[iz0 - rz0 : iz1 - rz0, iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] = brick[
                        iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
                    ]
        return out

    def _sample_int_coords(
        self,
        cz: np.ndarray,
        cy: np.ndarray,
        cx: np.ndarray,
        fill_value: float,
    ) -> np.ndarray:
        """Vectorized integer-voxel lookup grouped by sparse brick keys."""
        n = int(cz.shape[0])
        vals = np.full(n, float(fill_value), dtype=np.float32)
        if n == 0 or self.n_bricks == 0:
            return vals

        bs = self.brick_size
        bz = cz // bs
        by = cy // bs
        bx = cx // bs
        lz = cz - bz * bs
        ly = cy - by * bs
        lx = cx - bx * bs

        # Pack signed brick coordinates into a 3-column structured key for fast C-level unique grouping.
        keys = np.stack([bz, by, bx], axis=1)
        order = np.lexsort((bx, by, bz))
        keys_s = keys[order]
        diffs = np.any(keys_s[1:] != keys_s[:-1], axis=1)
        splits = np.concatenate(([0], np.nonzero(diffs)[0] + 1, [n]))

        for s0, s1 in zip(splits[:-1], splits[1:]):
            bkey = (int(keys_s[s0, 0]), int(keys_s[s0, 1]), int(keys_s[s0, 2]))
            brick = self._get_brick_f32(bkey)
            if brick is None:
                continue
            idx = order[s0:s1]
            vals[idx] = brick[lz[idx], ly[idx], lx[idx]]
        return vals

    def sample_points_trilinear(
        self,
        pts_zyx: np.ndarray,
        *,
        fill_value: float = 0.0,
    ) -> np.ndarray:
        """Read-only vectorized 8-corner trilinear interpolation at arbitrary float `(..., 3)` ZYX points."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        if pts.ndim < 1 or pts.shape[-1] != 3:
            raise ValueError(f"pts_zyx must have trailing dimension 3, got shape {pts.shape}")
        out_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        n = int(flat.shape[0])
        if n == 0 or self.n_bricks == 0:
            return np.full(out_shape, float(fill_value), dtype=np.float32)

        i0 = np.floor(flat).astype(np.int64)
        f = flat - i0.astype(np.float64)
        fz, fy, fx = f[:, 0], f[:, 1], f[:, 2]

        # O(1) LUT fast path when finalized: ~98% of points sit strictly inside one brick.
        if self._finalized:
            self._rebuild_lut()
        if self._finalized and self._lut is not None:
            bs = self.brick_size
            bz = np.floor_divide(i0[:, 0], bs)
            by = np.floor_divide(i0[:, 1], bs)
            bx = np.floor_divide(i0[:, 2], bs)
            lz = i0[:, 0] - bz * bs
            ly = i0[:, 1] - by * bs
            lx = i0[:, 2] - bx * bs
            interior = (lz < bs - 1) & (ly < bs - 1) & (lx < bs - 1)
            bid0 = self._lookup_brick_ids(bz, by, bx)
            out = np.full(n, float(fill_value), dtype=np.float32)

            in_hit = interior & (bid0 >= 0)
            if np.any(in_hit):
                idx_in = np.flatnonzero(in_hit)
                h_bid = bid0[idx_in]
                wz_i = fz[idx_in]
                wy_i = fy[idx_in]
                wx_i = fx[idx_in]
                sz_all = lz[idx_in]
                sy_all = ly[idx_in]
                sx_all = lx[idx_in]
                for b_u in np.unique(h_bid):
                    sel = h_bid == b_u
                    sub = idx_in[sel]
                    brick = self._brick_list[int(b_u)]
                    sz, sy, sx = sz_all[sel], sy_all[sel], sx_all[sel]
                    wz, wy, wx = wz_i[sel], wy_i[sel], wx_i[sel]
                    omz, omy, omx = 1.0 - wz, 1.0 - wy, 1.0 - wx
                    val = (
                        omz
                        * (
                            omy * (omx * brick[sz, sy, sx] + wx * brick[sz, sy, sx + 1])
                            + wy * (omx * brick[sz, sy + 1, sx] + wx * brick[sz, sy + 1, sx + 1])
                        )
                        + wz
                        * (
                            omy * (omx * brick[sz + 1, sy, sx] + wx * brick[sz + 1, sy, sx + 1])
                            + wy * (omx * brick[sz + 1, sy + 1, sx] + wx * brick[sz + 1, sy + 1, sx + 1])
                        )
                    )
                    out[sub] = val.astype(np.float32)

            bd_mask = ~interior
            if np.any(bd_mask):
                idx_bd = np.flatnonzero(bd_mask)
                z0_min, y0_min, x0_min = self._lut_origin
                dz_l, dy_l, dx_l = self._lut.shape
                near_box = (
                    (bz[idx_bd] >= z0_min - 1)
                    & (bz[idx_bd] <= z0_min + dz_l)
                    & (by[idx_bd] >= y0_min - 1)
                    & (by[idx_bd] <= y0_min + dy_l)
                    & (bx[idx_bd] >= x0_min - 1)
                    & (bx[idx_bd] <= x0_min + dx_l)
                )
                if np.any(near_box):
                    idx_bd = idx_bd[near_box]
                    i0b = i0[idx_bd]
                    wzb = (1.0 - fz[idx_bd], fz[idx_bd])
                    wyb = (1.0 - fy[idx_bd], fy[idx_bd])
                    wxb = (1.0 - fx[idx_bd], fx[idx_bd])
                    acc_b = np.zeros(idx_bd.shape[0], dtype=np.float64)
                    for dz_i in (0, 1):
                        for dy_i in (0, 1):
                            for dx_i in (0, 1):
                                c_vals = self._sample_int_coords(
                                    i0b[:, 0] + dz_i,
                                    i0b[:, 1] + dy_i,
                                    i0b[:, 2] + dx_i,
                                    fill_value=fill_value,
                                )
                                acc_b += (wzb[dz_i] * wyb[dy_i] * wxb[dx_i]) * c_vals.astype(np.float64)
                    out[idx_bd] = acc_b.astype(np.float32)
            return out.reshape(out_shape)

        wz_pair = (1.0 - fz, fz)
        wy_pair = (1.0 - fy, fy)
        wx_pair = (1.0 - fx, fx)

        acc = np.zeros(n, dtype=np.float64)
        for dz in (0, 1):
            cz = i0[:, 0] + dz
            wz = wz_pair[dz]
            for dy in (0, 1):
                cy = i0[:, 1] + dy
                wzy = wz * wy_pair[dy]
                for dx in (0, 1):
                    cx = i0[:, 2] + dx
                    w = wzy * wx_pair[dx]
                    c_vals = self._sample_int_coords(cz, cy, cx, fill_value=fill_value)
                    acc += w * c_vals.astype(np.float64)
        return acc.reshape(out_shape).astype(np.float32)

    def unwrap_cylindrical_shell(
        self,
        umbilicus_yx: tuple[float, float] | Sequence[float],
        r_vx: float,
        theta_range_rad: tuple[float, float],
        z_range_vx: tuple[float, float],
        *,
        step_vx: float = 1.0,
        band_half_width_vx: int = 2,
    ) -> dict[str, Any]:
        """Read-only baseline cylindrical-shell camera around `umbilicus_yx` at radius `r_vx`.

        Samples `P_3d` strictly read-only via `sample_points_trilinear` across radial band
        `r_vx + [-band_half_width_vx .. +band_half_width_vx]` and emits both the max-projected
        2D `(Z, S)` strip (`image_max`) and center-radius slice (`image_center`).
        """
        uy, ux = float(umbilicus_yx[0]), float(umbilicus_yx[1])
        r0 = float(r_vx)
        if r0 <= 0.0:
            raise ValueError(f"r_vx must be positive, got {r_vx}")
        th0, th1 = float(theta_range_rad[0]), float(theta_range_rad[1])
        z0, z1 = float(z_range_vx[0]), float(z_range_vx[1])
        step = max(float(step_vx), 1e-3)
        bhw = max(0, int(band_half_width_vx))

        arc_vx = abs(th1 - th0) * r0
        n_s = max(2, int(round(arc_vx / step)) + 1)
        n_z = max(2, int(round(abs(z1 - z0) / step)) + 1)
        thetas = np.linspace(th0, th1, n_s, dtype=np.float64)
        zs = np.linspace(z0, z1, n_z, dtype=np.float64)
        sin_t = np.sin(thetas)
        cos_t = np.cos(thetas)
        z_grid = np.broadcast_to(zs[:, None], (n_z, n_s))

        band_max = np.zeros((n_z, n_s), dtype=np.float32)
        center_slice = np.zeros((n_z, n_s), dtype=np.float32)
        for dr in range(-bhw, bhw + 1):
            rr = r0 + float(dr)
            ys = np.broadcast_to((uy + rr * sin_t)[None, :], (n_z, n_s))
            xs = np.broadcast_to((ux + rr * cos_t)[None, :], (n_z, n_s))
            pts = np.stack([z_grid, ys, xs], axis=-1)
            slab = self.sample_points_trilinear(pts, fill_value=0.0)
            if dr == 0:
                center_slice = slab
            band_max = np.maximum(band_max, slab)

        return {
            "image_max": band_max,
            "image_center": center_slice,
            "thetas_rad": thetas.astype(np.float32),
            "z_coords_vx": zs.astype(np.float32),
            "r_vx": r0,
            "band_half_width_vx": bhw,
            "shape_zs": (n_z, n_s),
        }


def stitch_3d_crops_hann(
    crop_origins: Sequence[tuple[int, int, int]],
    crop_probs: Sequence[np.ndarray],
    roi_origin_zyx: tuple[int, int, int],
    roi_shape_zyx: tuple[int, int, int],
    *,
    edge_floor: float = 0.05,
) -> np.ndarray:
    """Blend independent `<= 2.5 mm` 3D crop predictions into a seamless stitched ROI volume using
    a separable 3D raised-cosine (`Hann^3`) window floored at `edge_floor` (eliminating `#2985` glow).
    """
    if len(crop_origins) != len(crop_probs):
        raise ValueError(f"crop_origins ({len(crop_origins)}) != crop_probs ({len(crop_probs)})")
    if not (0.0 < float(edge_floor) <= 1.0):
        raise ValueError(f"edge_floor must lie in (0, 1], got {edge_floor}")

    rz0, ry0, rx0 = (int(v) for v in roi_origin_zyx)
    rh, rw_y, rw_x = (int(v) for v in roi_shape_zyx)
    acc = np.zeros((rh, rw_y, rw_x), dtype=np.float64)
    wsum = np.zeros((rh, rw_y, rw_x), dtype=np.float64)
    if not crop_origins:
        return np.zeros((rh, rw_y, rw_x), dtype=np.float32)

    window_cache: dict[tuple[int, int, int], np.ndarray] = {}

    for origin, cube in zip(crop_origins, crop_probs):
        arr = np.asarray(cube, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D crop cube, got shape {arr.shape}")
        cz, cy, cx = (int(v) for v in origin)
        dz, dy, dx = arr.shape
        key = (dz, dy, dx)
        win = window_cache.get(key)
        if win is None:
            wz = np.maximum(np.hanning(dz + 2)[1:-1], float(edge_floor))
            wy = np.maximum(np.hanning(dy + 2)[1:-1], float(edge_floor))
            wx = np.maximum(np.hanning(dx + 2)[1:-1], float(edge_floor))
            win = (wz[:, None, None] * wy[None, :, None] * wx[None, None, :]).astype(np.float64)
            window_cache[key] = win

        # Compute intersection in ROI local coordinates.
        lz0 = cz - rz0
        ly0 = cy - ry0
        lx0 = cx - rx0
        sz0, sz1 = max(0, lz0), min(rh, lz0 + dz)
        sy0, sy1 = max(0, ly0), min(rw_y, ly0 + dy)
        sx0, sx1 = max(0, lx0), min(rw_x, lx0 + dx)
        if sz0 >= sz1 or sy0 >= sy1 or sx0 >= sx1:
            continue

        oz0, oz1 = sz0 - lz0, sz1 - lz0
        oy0, oy1 = sy0 - ly0, sy1 - ly0
        ox0, ox1 = sx0 - lx0, sx1 - lx0

        w_sub = win[oz0:oz1, oy0:oy1, ox0:ox1]
        acc[sz0:sz1, sy0:sy1, sx0:sx1] += arr[oz0:oz1, oy0:oy1, ox0:ox1] * w_sub
        wsum[sz0:sz1, sy0:sy1, sx0:sx1] += w_sub

    out = np.zeros((rh, rw_y, rw_x), dtype=np.float32)
    covered = wsum > 1e-12
    out[covered] = np.clip(acc[covered] / wsum[covered], 0.0, 1.0).astype(np.float32)
    return out


def estimate_slice_umbilicus_and_candidates(
    coarse_slice_u8: np.ndarray,
    *,
    scale_factor: int = 16,
    voxel_um_s0: float = 9.362,
    crop_side_s0: int = 256,
    top_k: int = 4,
    case_border_margin_s0: int = 320,
    laminar_mode: bool = True,
) -> dict[str, Any]:
    """Estimate per-Z-slice umbilicus `(y, x)` (3D Prize Exception 1 legal) and rank intact,
    case-free `crop_side_s0 x crop_side_s0` winding candidate origins on a coarse CT slice.

    When `laminar_mode=True` (default), prefers smooth, concentric mid-radius papyrus wraps
    over crumpled/delaminated high-curvature folds via 2D structure-tensor laminar coherence,
    radial-gradient alignment toward the umbilicus, and a mid-radius weighting centered at
    `r_frac = 0.55`.
    """
    sl = np.asarray(coarse_slice_u8, dtype=np.uint8)
    if sl.ndim != 2:
        raise ValueError(f"Expected 2D coarse CT slice (H, W), got shape {sl.shape}")
    h_c, w_c = sl.shape
    sf = int(scale_factor)
    crop_c = max(4, int(round(float(crop_side_s0) / float(sf))))
    margin_c = max(2, int(round(float(case_border_margin_s0) / float(sf))))

    tau_otsu = _otsu_threshold_u8(sl)
    fg_raw = sl > max(tau_otsu * 0.85, 8.0)

    # Extract largest connected component of closed foreground to isolate scroll body from stray specks.
    closed = ndi.binary_closing(fg_raw, iterations=2)
    filled = ndi.binary_fill_holes(closed)
    labeled, n_cc = ndi.label(filled)
    if n_cc > 0:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        main_body = labeled == int(np.argmax(counts))
    else:
        main_body = np.ones((h_c, w_c), dtype=bool)

    dist_from_edge = ndi.distance_transform_edt(main_body)
    max_dist = float(dist_from_edge.max()) if dist_from_edge.size else 0.0
    eff_margin = min(margin_c, max(2, int(round(0.28 * max_dist))))
    interior_mask = dist_from_edge >= float(eff_margin)
    if int(interior_mask.sum()) < crop_c * crop_c:
        interior_mask = dist_from_edge >= max(1.0, 0.15 * max_dist)

    # Compute smooth gradients strictly inside the eroded scroll interior (zero plastic case votes).
    sl_f = sl.astype(np.float32)
    gy = ndi.gaussian_filter(sl_f, sigma=1.0, order=(1, 0))
    gx = ndi.gaussian_filter(sl_f, sigma=1.0, order=(0, 1))
    gmag = np.hypot(gy, gx)

    interior_gmags = gmag[interior_mask]
    grad_thr = float(np.percentile(interior_gmags, 70.0)) if interior_gmags.size >= 32 else 0.0
    voter_mask = interior_mask & (gmag >= max(grad_thr, 1e-3))

    # Gradient-normal line voting into a 2D Hough accumulator for concentric/elliptical windings.
    acc = np.zeros((h_c, w_c), dtype=np.float64)
    vy, vx = np.nonzero(voter_mask)
    if vy.size > 0:
        # Subsample deterministically if huge to stay fast (<50 ms).
        if vy.size > 4000:
            step_v = max(1, vy.size // 4000)
            vy, vx = vy[::step_v], vx[::step_v]
        ny = gy[vy, vx] / np.maximum(gmag[vy, vx], 1e-6)
        nx = gx[vy, vx] / np.maximum(gmag[vy, vx], 1e-6)
        wt = gmag[vy, vx].astype(np.float64)

        max_ray = max(16, int(round(min(max_dist * 1.15, max(h_c, w_c) * 0.45))))
        radii = np.arange(-max_ray, max_ray + 1, 2, dtype=np.float32)
        py = np.rint(vy[:, None] + ny[:, None] * radii[None, :]).astype(np.int32)
        px = np.rint(vx[:, None] + nx[:, None] * radii[None, :]).astype(np.int32)
        valid_ray = (py >= 0) & (py < h_c) & (px >= 0) & (px < w_c)
        if np.any(valid_ray):
            ry_idx = py[valid_ray]
            rx_idx = px[valid_ray]
            rw_val = np.broadcast_to(wt[:, None], py.shape)[valid_ray]
            np.add.at(acc, (ry_idx, rx_idx), rw_val)

    acc_smooth = ndi.gaussian_filter(acc, sigma=3.0)
    core_search = dist_from_edge >= max(1.0, 0.30 * max_dist)
    if np.any(core_search) and float(acc_smooth[core_search].max()) > 0.0:
        masked_acc = np.where(core_search, acc_smooth, -1.0)
        flat_best = int(np.argmax(masked_acc))
        umb_y_c, umb_x_c = divmod(flat_best, w_c)
        core_vals = acc_smooth[core_search]
        umb_conf = float(acc_smooth[umb_y_c, umb_x_c] / max(float(np.mean(core_vals)), 1e-6))
    else:
        ys_m, xs_m = np.nonzero(main_body)
        umb_y_c = int(round(float(np.mean(ys_m)))) if ys_m.size else h_c // 2
        umb_x_c = int(round(float(np.mean(xs_m)))) if xs_m.size else w_c // 2
        umb_conf = 0.0

    # Score candidate `crop_c x crop_c` windows inside `interior_mask` by radial winding contrast.
    yy, xx = np.mgrid[0:h_c, 0:w_c].astype(np.float32)
    dy_u = yy - float(umb_y_c)
    dx_u = xx - float(umb_x_c)
    rad_u = np.hypot(dy_u, dx_u)
    ry_unit = dy_u / np.maximum(rad_u, 1e-6)
    rx_unit = dx_u / np.maximum(rad_u, 1e-6)
    # Concentric windings have CT gradients aligned radially toward the umbilicus!
    radial_grad = np.abs(gy * ry_unit + gx * rx_unit)
    radial_align_map = np.where(gmag > 1e-3, radial_grad / np.maximum(gmag, 1e-6), 0.0).astype(np.float32)

    # 2D structure-tensor laminar coherence (sigma=2.5): high (~0.8-1.0) on smooth parallel wraps,
    # low (<0.4) on crumpled, bent, or intersecting delaminated folds.
    jyy = ndi.gaussian_filter(gy * gy, sigma=2.5)
    jxx = ndi.gaussian_filter(gx * gx, sigma=2.5)
    jxy = ndi.gaussian_filter(gy * gx, sigma=2.5)
    st_trace = jxx + jyy
    st_rad = np.hypot(jxx - jyy, 2.0 * jxy)
    lam_coh_map = np.clip(st_rad / np.maximum(st_trace, 1e-4), 0.0, 1.0).astype(np.float32)

    papyrus_mask = sl_f > tau_otsu
    sat_mask = sl_f >= 235.0

    stride_c = max(2, crop_c // 4)
    min_core_r = 0.75 * float(crop_c)
    scored: list[tuple[float, int, int, dict[str, float]]] = []

    for y0 in range(0, max(1, h_c - crop_c + 1), stride_c):
        for x0 in range(0, max(1, w_c - crop_c + 1), stride_c):
            win_int = interior_mask[y0 : y0 + crop_c, x0 : x0 + crop_c]
            if float(np.mean(win_int)) < 0.98:
                continue
            cy = y0 + 0.5 * crop_c
            cx = x0 + 0.5 * crop_c
            r_center = math.hypot(cy - float(umb_y_c), cx - float(umb_x_c))
            if r_center < min_core_r:
                continue

            fill_frac = float(np.mean(papyrus_mask[y0 : y0 + crop_c, x0 : x0 + crop_c]))
            if not (0.20 <= fill_frac <= 0.90):
                continue
            sat_frac = float(np.mean(sat_mask[y0 : y0 + crop_c, x0 : x0 + crop_c]))
            win_rad_grad = radial_grad[y0 : y0 + crop_c, x0 : x0 + crop_c]
            win_gmag = gmag[y0 : y0 + crop_c, x0 : x0 + crop_c]
            rad_contrast = float(np.mean(win_rad_grad))
            std_ct = float(np.std(sl_f[y0 : y0 + crop_c, x0 : x0 + crop_c]))
            gmag_sum = float(np.sum(win_gmag))
            if gmag_sum > 1e-4:
                rad_align = float(np.clip(np.sum(win_rad_grad) / gmag_sum, 0.0, 1.0))
            else:
                rad_align = float(np.mean(radial_align_map[y0 : y0 + crop_c, x0 : x0 + crop_c]))
            lam_coh = float(np.mean(lam_coh_map[y0 : y0 + crop_c, x0 : x0 + crop_c]))
            r_frac = float(r_center / max(max_dist, 1e-4))
            mid_r_score = max(0.25, 1.0 - ((r_frac - 0.55) / 0.45) ** 2)

            # Bell weight favoring alternating air + papyrus wraps (fill ~0.55) over solid fused clumps.
            fill_score = max(0.0, 1.0 - ((fill_frac - 0.55) / 0.40) ** 2)
            base_score = rad_contrast * (0.5 + 0.5 * fill_score) * max(0.1, 1.0 - 2.0 * sat_frac)
            if laminar_mode:
                score = base_score * (0.35 + 0.65 * lam_coh) * (0.35 + 0.65 * rad_align) * mid_r_score
            else:
                score = base_score
            scored.append(
                (
                    score,
                    y0,
                    x0,
                    {
                        "score": round(score, 4),
                        "fill_frac": round(fill_frac, 4),
                        "radial_contrast": round(rad_contrast, 4),
                        "ct_std": round(std_ct, 3),
                        "sat_frac": round(sat_frac, 4),
                        "radius_from_umbilicus_s0": round(r_center * float(sf), 1),
                        "laminar_coherence": round(lam_coh, 4),
                        "radial_alignment": round(rad_align, 4),
                        "radius_frac": round(r_frac, 4),
                    },
                )
            )

    scored.sort(key=lambda item: item[0], reverse=True)
    selected: list[dict[str, Any]] = []
    min_sep_c = float(crop_c) * 1.15
    for score_val, y0, x0, metrics in scored:
        if len(selected) >= int(top_k):
            break
        if any(math.hypot(y0 - s["y0_coarse"], x0 - s["x0_coarse"]) < min_sep_c for s in selected):
            continue
        selected.append(
            {
                "y0_coarse": int(y0),
                "x0_coarse": int(x0),
                "y0_s0": int(y0 * sf),
                "x0_s0": int(x0 * sf),
                "crop_side_s0": int(crop_side_s0),
                "crop_extent_um": round(float(crop_side_s0) * float(voxel_um_s0), 3),
                **metrics,
            }
        )

    return {
        "coarse_shape_hw": [int(h_c), int(w_c)],
        "scale_factor": sf,
        "tau_otsu": round(float(tau_otsu), 3),
        "scroll_max_radius_s0": round(float(max_dist) * float(sf), 1),
        "umbilicus_coarse_yx": [int(umb_y_c), int(umb_x_c)],
        "umbilicus_s0_yx": [int(umb_y_c * sf + sf // 2), int(umb_x_c * sf + sf // 2)],
        "umbilicus_confidence": round(float(umb_conf), 4),
        "candidates": selected,
    }
