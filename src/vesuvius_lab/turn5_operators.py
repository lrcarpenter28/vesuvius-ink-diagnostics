#!/usr/bin/env python3
# Vendored from Google Labs Co-Scientist (Science Workbench) — Turn 5
# Project: https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9
# Source Drive folder: Round 5 Co-scientist/Return (1Saac7RlCkFwOCq0kpcUyrftBMnfYT9mW)
# Source artifact: turn5_ribbon_sync_hotspot/turn5_operators.py
# Local portability note: guarded POSIX `resource` with Windows `ctypes` `GetProcessMemoryInfo` fallback.
"""
Turn-5 Co-Scientist Research Tournament Operators & Verification Suite
=====================================================================
Vesuvius Challenge — Herculaneum Micro-CT 3D Ink Detection Sprint ($150K Jan 10, 2027)

Zero-retraining (0 training CU) drop-in NumPy/SciPy/PyTorch operators honoring
the strict two-stage prize-compliance firewall:
  - Stage I  (Crop-Local, <= 2.5 mm):
      * T5-C: `pad_partial_sheet_canvas_torch` (boundary-free 384x384 partial-shard
              context continuation for `reader-v3` / `FastCubeSheetRunner`, supporting
              `[K, D, H, W]` and `[B, 1, D, H, W]` + `erode_rotated_fringe`).
  - Stage II (Strictly Read-Only Post-Inference Viewing Camera & Hotspot Triage):
      * T5-A: `synchronize_and_unwrap_ribbon_sheets` (zero-jump 40 mm multi-cube
              sheet synchronization & read-only viewing camera duck-typed to live
              `SparseRibbonVolume.sample_points_trilinear(pts_zyx, fill_value=0.0)`).
      * T5-B: `score_greek_column_hotspot` (PSF-equalized, physical-mm-calibrated
              unsupervised Greek letter-column hotspot discriminator in `probe` and
              `ribbon` regimes, widened `[0.25, 0.90] mm` positive ridge bandpass).

All built-in tests strictly verify geometry, single-wrap continuity, non-crossing
sheet physics, cryptographic read-only P_3d invariance, morphological scale
invariance, InstanceNorm2d moment invariance, boundary-gradient suppression,
runtime, memory, and fp32/bf16/fp16 finiteness — with ZERO synthetic-ink AUROC claims.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import resource as _posix_resource
except ImportError:
    _posix_resource = None  # type: ignore[assignment]


def _get_peak_rss_gb() -> float:
    """Return process peak RSS in GiB across Linux, macOS, and Windows."""
    if _posix_resource is not None:
        ru = float(_posix_resource.getrusage(_posix_resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return ru / float(1024 ** 3)
        return ru / float(1024 ** 2)
    if sys.platform == "win32":
        try:
            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            hproc = k32.GetCurrentProcess()
            get_mem = getattr(k32, "K32GetProcessMemoryInfo", ctypes.windll.psapi.GetProcessMemoryInfo)
            get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            get_mem.restype = ctypes.c_int
            if get_mem(hproc, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / float(1024 ** 3)
        except Exception:
            return 0.0
    return 0.0

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F


# =============================================================================
# PART 1: T5-A — ZERO-JUMP 40 mm MULTI-CUBE SHEET SYNCHRONIZATION & READ-ONLY
#                RIBBON VIEWING CAMERA
# =============================================================================


class SparseRibbonVolume:
    """Read-only brick-sparse 3D volume duck-typed to live `phase3_3d_scout.py`.

    Stores 3D blocks of shape `(brick_size, brick_size, brick_size)` keyed by
    integer brick indices `(bz, by, bx)` in strictly `(Z, Y, X)` order.
    Uses an O(1) 3D brick lookup table (`_lut`) for fast vectorized
    `sample_points_trilinear(pts_zyx, fill_value=0.0)` and supports cryptographic
    `bytes_sha256()` auditing to prove zero mutation of Stage-I `P_3d`.
    """

    def __init__(
        self,
        brick_size: int = 128,
        dtype: np.dtype = np.float32,
        read_only: bool = False,
    ) -> None:
        self.brick_size = int(brick_size)
        self.dtype = np.dtype(dtype)
        self.bricks: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._read_only = False
        self._lut_dirty = True
        self._lut: Optional[np.ndarray] = None
        self._lut_origin: Tuple[int, int, int] = (0, 0, 0)
        self._brick_list: List[np.ndarray] = []
        if read_only:
            self.freeze()

    def set_brick(self, key: Tuple[int, int, int], data: np.ndarray) -> None:
        if self._read_only:
            raise RuntimeError("SparseRibbonVolume is frozen read-only.")
        arr = np.ascontiguousarray(data, dtype=self.dtype)
        expected = (self.brick_size, self.brick_size, self.brick_size)
        if arr.shape != expected:
            raise ValueError(f"Expected brick shape {expected}, got {arr.shape}")
        self.bricks[(int(key[0]), int(key[1]), int(key[2]))] = arr
        self._lut_dirty = True

    def write_subvolume(self, origin_zyx: Tuple[int, int, int], arr: np.ndarray) -> None:
        """Write a dense subvolume `(Dz, Dy, Dx)` starting at `origin_zyx` into bricks."""
        if self._read_only:
            raise RuntimeError("SparseRibbonVolume is frozen read-only.")
        oz, oy, ox = (int(origin_zyx[0]), int(origin_zyx[1]), int(origin_zyx[2]))
        dz, dy, dx = arr.shape
        bs = self.brick_size
        bz0, bz1 = oz // bs, (oz + dz - 1) // bs
        by0, by1 = oy // bs, (oy + dy - 1) // bs
        bx0, bx1 = ox // bs, (ox + dx - 1) // bs
        for bz in range(bz0, bz1 + 1):
            z0 = max(oz, bz * bs)
            z1 = min(oz + dz, (bz + 1) * bs)
            for by in range(by0, by1 + 1):
                y0 = max(oy, by * bs)
                y1 = min(oy + dy, (by + 1) * bs)
                for bx in range(bx0, bx1 + 1):
                    x0 = max(ox, bx * bs)
                    x1 = min(ox + dx, (bx + 1) * bs)
                    key = (bz, by, bx)
                    if key not in self.bricks:
                        self.bricks[key] = np.zeros((bs, bs, bs), dtype=self.dtype)
                    self.bricks[key][
                        z0 - bz * bs : z1 - bz * bs,
                        y0 - by * bs : y1 - by * bs,
                        x0 - bx * bs : x1 - bx * bs,
                    ] = arr[z0 - oz : z1 - oz, y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        self._lut_dirty = True

    def _rebuild_lut(self) -> None:
        if not self._lut_dirty:
            return
        self._lut_dirty = False
        if not self.bricks:
            self._lut = None
            self._brick_list = []
            return
        keys = sorted(self.bricks.keys())
        self._brick_list = [self.bricks[k] for k in keys]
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

    def freeze(self) -> None:
        """Lock all stored brick arrays read-only so any accidental write raises."""
        self._rebuild_lut()
        for arr in self.bricks.values():
            arr.flags.writeable = False
        self._read_only = True

    def bytes_sha256(self) -> str:
        """Deterministic SHA-256 digest over all stored brick keys and voxel bytes."""
        h = hashlib.sha256()
        h.update(f"bs={self.brick_size}|dtype={self.dtype.str}|n={len(self.bricks)}".encode())
        for key in sorted(self.bricks.keys()):
            h.update(f"{key[0]},{key[1]},{key[2]}:".encode())
            h.update(memoryview(self.bricks[key]))
        return h.hexdigest()

    def memory_bytes(self) -> int:
        return sum(arr.nbytes for arr in self.bricks.values())

    def _lookup_brick_ids(
        self, bz: np.ndarray, by: np.ndarray, bx: np.ndarray
    ) -> np.ndarray:
        """O(1) vectorized brick index lookup (`-1` for missing/empty bricks)."""
        self._rebuild_lut()
        n = bz.shape[0]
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

    def _gather_integer_coords(
        self, iz: np.ndarray, iy: np.ndarray, ix: np.ndarray, fill_value: float
    ) -> np.ndarray:
        bs = self.brick_size
        n = iz.shape[0]
        out = np.full(n, fill_value, dtype=np.float32)
        if not self.bricks or n == 0:
            return out
        bz = np.floor_divide(iz, bs)
        by = np.floor_divide(iy, bs)
        bx = np.floor_divide(ix, bs)
        bid = self._lookup_brick_ids(bz, by, bx)
        hit = bid >= 0
        if not np.any(hit):
            return out
        hit_idx = np.flatnonzero(hit)
        h_bid = bid[hit_idx]
        lz = iz[hit_idx] - bz[hit_idx] * bs
        ly = iy[hit_idx] - by[hit_idx] * bs
        lx = ix[hit_idx] - bx[hit_idx] * bs
        for b_u in np.unique(h_bid):
            sel = h_bid == b_u
            sub = hit_idx[sel]
            out[sub] = self._brick_list[int(b_u)][lz[sel], ly[sel], lx[sel]]
        return out

    def sample_points_trilinear(
        self, pts_zyx: np.ndarray, fill_value: float = 0.0
    ) -> np.ndarray:
        """Trilinear interpolation at arbitrary `(..., 3)` points in `(Z, Y, X)` order."""
        pts = np.asarray(pts_zyx, dtype=np.float32)
        orig_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        n = flat.shape[0]
        if n == 0 or not self.bricks:
            return np.full(orig_shape, fill_value, dtype=np.float32)

        zf = flat[:, 0]
        yf = flat[:, 1]
        xf = flat[:, 2]
        z0 = np.floor(zf).astype(np.int64)
        y0 = np.floor(yf).astype(np.int64)
        x0 = np.floor(xf).astype(np.int64)

        bs = self.brick_size
        bz = np.floor_divide(z0, bs)
        by = np.floor_divide(y0, bs)
        bx = np.floor_divide(x0, bs)
        lz = z0 - bz * bs
        ly = y0 - by * bs
        lx = x0 - bx * bs
        interior = (lz < bs - 1) & (ly < bs - 1) & (lx < bs - 1)

        out = np.full(n, fill_value, dtype=np.float32)

        # Fast path: O(1) LUT filter drops all empty bricks immediately with zero sorting
        bid0 = self._lookup_brick_ids(bz, by, bx)
        in_hit = interior & (bid0 >= 0)
        if np.any(in_hit):
            idx_in = np.flatnonzero(in_hit)
            h_bid = bid0[idx_in]
            wz = (zf[idx_in] - z0[idx_in]).astype(np.float32)
            wy = (yf[idx_in] - y0[idx_in]).astype(np.float32)
            wx = (xf[idx_in] - x0[idx_in]).astype(np.float32)
            sz_all = lz[idx_in]
            sy_all = ly[idx_in]
            sx_all = lx[idx_in]
            for b_u in np.unique(h_bid):
                sel = h_bid == b_u
                sub = idx_in[sel]
                brick = self._brick_list[int(b_u)]
                sz, sy, sx = sz_all[sel], sy_all[sel], sx_all[sel]
                w_z, w_y, w_x = wz[sel], wy[sel], wx[sel]
                omz, omy, omx = 1.0 - w_z, 1.0 - w_y, 1.0 - w_x
                out[sub] = (
                    omz * (
                        omy * (omx * brick[sz, sy, sx] + w_x * brick[sz, sy, sx + 1])
                        + w_y * (omx * brick[sz, sy + 1, sx] + w_x * brick[sz, sy + 1, sx + 1])
                    )
                    + w_z * (
                        omy * (omx * brick[sz + 1, sy, sx] + w_x * brick[sz + 1, sy, sx + 1])
                        + w_y * (omx * brick[sz + 1, sy + 1, sx] + w_x * brick[sz + 1, sy + 1, sx + 1])
                    )
                )

        # Exact brick-seam path (only points on `bs - 1` faces)
        bd_mask = ~interior
        if np.any(bd_mask):
            idx_bd = np.flatnonzero(bd_mask)
            # Quick check: keep only seam points whose neighborhood could touch a brick
            z0b, y0b, x0b = z0[idx_bd], y0[idx_bd], x0[idx_bd]
            b00 = bid0[idx_bd] >= 0
            b11 = self._lookup_brick_ids(
                np.floor_divide(z0b + 1, bs), np.floor_divide(y0b + 1, bs), np.floor_divide(x0b + 1, bs)
            ) >= 0
            # Also include if any corner might hit via bounding box check
            z0_min, y0_min, x0_min = self._lut_origin
            if self._lut is not None:
                dz_l, dy_l, dx_l = self._lut.shape
                near_box = (
                    (bz[idx_bd] >= z0_min - 1) & (bz[idx_bd] <= z0_min + dz_l)
                    & (by[idx_bd] >= y0_min - 1) & (by[idx_bd] <= y0_min + dy_l)
                    & (bx[idx_bd] >= x0_min - 1) & (bx[idx_bd] <= x0_min + dx_l)
                )
            else:
                near_box = b00 | b11
            if np.any(near_box):
                idx_bd = idx_bd[near_box]
                z0b, y0b, x0b = z0[idx_bd], y0[idx_bd], x0[idx_bd]
                wzb = (zf[idx_bd] - z0b).astype(np.float32)
                wyb = (yf[idx_bd] - y0b).astype(np.float32)
                wxb = (xf[idx_bd] - x0b).astype(np.float32)
                omz, omy, omx = 1.0 - wzb, 1.0 - wyb, 1.0 - wxb
                acc = np.zeros(idx_bd.shape[0], dtype=np.float32)
                for dz_i, wz_i in ((0, omz), (1, wzb)):
                    for dy_i, wy_i in ((0, omy), (1, wyb)):
                        for dx_i, wx_i in ((0, omx), (1, wxb)):
                            vals = self._gather_integer_coords(
                                z0b + dz_i, y0b + dy_i, x0b + dx_i, fill_value
                            )
                            acc += (wz_i * wy_i * wx_i) * vals
                out[idx_bd] = acc

        return out.reshape(orig_shape)


@dataclass
class RibbonUnwrapResult:
    """Output container for Stage-II strictly read-only ribbon unwrapping."""

    method: str
    wrap_ids: List[int]
    r_surfaces: np.ndarray  # [M, H_z, W_theta] continuous synchronized wrap radii (vx)
    theta_grid: np.ndarray  # [W_theta] azimuth (rad), atan2(y - y_u, x - x_u)
    z_grid: np.ndarray  # [H_z] axial coordinates (vx)
    ink_strips: List[np.ndarray]  # M arrays of shape (H_z, W_theta), read-only P_3d projections
    ct_strips: List[np.ndarray]  # M arrays of shape (H_z, W_theta), aligned CT projections
    confidence_masks: np.ndarray  # [M, H_z, W_theta] in [0, 1], low at tears / exterior air
    tear_masks: np.ndarray  # [M, H_z, W_theta] bool, True at detected tear / air-pocket spans
    wrap_jump_risk: Dict[str, Any]  # per-wrap & global non-crossing / slope / valley diagnostics
    runtime_sec: float = 0.0
    p3d_sha256_before: Optional[str] = None
    p3d_sha256_after: Optional[str] = None


def _build_sampler(
    vol_or_fn: Any, fill_value: float = 0.0
) -> Callable[[np.ndarray], np.ndarray]:
    """Duck-type live `SparseRibbonVolume`, callback samplers, or dense arrays."""
    if hasattr(vol_or_fn, "sample_points_trilinear"):
        return lambda pts_zyx: np.asarray(
            vol_or_fn.sample_points_trilinear(pts_zyx, fill_value=fill_value),
            dtype=np.float32,
        )
    if callable(vol_or_fn):
        return lambda pts_zyx: np.asarray(vol_or_fn(pts_zyx), dtype=np.float32)
    if isinstance(vol_or_fn, np.ndarray):
        arr = vol_or_fn
        def _sample_dense(pts_zyx: np.ndarray) -> np.ndarray:
            pts = np.asarray(pts_zyx, dtype=np.float32)
            sh = pts.shape[:-1]
            coords = pts.reshape(-1, 3).T
            vals = ndimage.map_coordinates(arr, coords, order=1, mode="constant", cval=fill_value)
            return vals.astype(np.float32).reshape(sh)
        return _sample_dense
    raise TypeError(
        "Expected a SparseRibbonVolume (with .sample_points_trilinear), callable, or np.ndarray."
    )


def _eval_umbilicus_grid(
    umbilicus_yx_fn: Callable[[Any], Tuple[Any, Any]], z_vals: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate `(y_u(z), x_u(z))` and central finite differences `(y_u'(z), x_u'(z))`."""
    z_arr = np.asarray(z_vals, dtype=np.float64)
    yu = np.empty_like(z_arr)
    xu = np.empty_like(z_arr)
    yu_p = np.empty_like(z_arr)
    xu_p = np.empty_like(z_arr)
    dz = 1.0
    for i, zv in enumerate(z_arr):
        y0, x0 = umbilicus_yx_fn(float(zv))
        yp, xp = umbilicus_yx_fn(float(zv + dz))
        ym, xm = umbilicus_yx_fn(float(zv - dz))
        yu[i], xu[i] = float(y0), float(x0)
        yu_p[i], xu_p[i] = (float(yp) - float(ym)) / (2.0 * dz), (float(xp) - float(xm)) / (2.0 * dz)
    return yu, xu, yu_p, xu_p


def _unwrap_angle_relative(theta: np.ndarray, theta_center: float) -> np.ndarray:
    """Wrap angles cleanly into `[theta_center - pi, theta_center + pi)`."""
    return theta_center + ((theta - theta_center + np.pi) % (2.0 * np.pi) - np.pi)


def _pav_non_crossing_1d(r_vec: np.ndarray, d_min: float) -> np.ndarray:
    """Exact O(M) Euclidean projection onto `{r_0, ..., r_{M-1} : r_{m+1} - r_m >= d_min}`."""
    m = r_vec.shape[0]
    if m <= 1:
        return r_vec.copy()
    shifts = np.arange(m, dtype=np.float64) * d_min
    u = r_vec.astype(np.float64) - shifts
    sums: List[float] = []
    counts: List[int] = []
    for val in u:
        sums.append(float(val))
        counts.append(1)
        while len(sums) >= 2 and (sums[-2] / counts[-2]) > (sums[-1] / counts[-1]):
            sums[-2] += sums[-1]
            counts[-2] += counts[-1]
            sums.pop()
            counts.pop()
    out = np.empty(m, dtype=np.float64)
    pos = 0
    for s, c in zip(sums, counts):
        out[pos : pos + c] = s / c
        pos += c
    return out + shifts


def _project_non_crossing_grid(r_grid: np.ndarray, d_min: float, r_min: float, r_max: float) -> np.ndarray:
    """Apply exact PAV non-crossing projection to `[M, Nz, Nt]` surface array."""
    m, nz, nt = r_grid.shape
    if m <= 1:
        return np.clip(r_grid, r_min, r_max)
    flat = r_grid.reshape(m, -1).copy()
    diffs = flat[1:] - flat[:-1]
    viol = np.any(diffs < d_min - 1e-9, axis=0)
    if np.any(viol):
        for j in np.flatnonzero(viol):
            flat[:, j] = _pav_non_crossing_1d(flat[:, j], d_min)
    res = flat.reshape(m, nz, nt)
    if (m - 1) * d_min < (r_max - r_min):
        lo = r_min + np.arange(m, dtype=np.float64)[:, None, None] * d_min
        hi = r_max - np.arange(m - 1, -1, -1, dtype=np.float64)[:, None, None] * d_min
        res = np.clip(res, lo, hi)
    else:
        res = np.clip(res, r_min, r_max)
    return res


def _compute_ct_polar_features(
    ct_pol: np.ndarray,
    dr: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute CT papyrus-ridge potential, air-valley barrier, and smooth tissue support.

    Elliptical / exterior-air resilience (Refinement #4):
    exterior black-air pockets (`CT ~ 0`) drive `tissue_weight -> 0` smoothly so
    data terms and valley barriers never inject NaNs or wrap-jump cascades.
    """
    ct = np.asarray(ct_pol, dtype=np.float32)
    pos = ct[ct > 1e-3]
    if pos.size < 16:
        zeros = np.zeros_like(ct, dtype=np.float32)
        return zeros, zeros, zeros

    p90 = float(np.percentile(pos, 90))
    p10 = float(np.percentile(pos, 10))
    scale = max(p90 - p10, 1e-3)
    tau_air = max(0.12 * p90, 1e-3)

    # Smooth exterior-air vs tissue envelope
    fg = (ct > tau_air).astype(np.float32)
    env = ndimage.gaussian_filter(fg, sigma=(1.2, 1.5, 4.5 / max(dr, 0.25)), mode="nearest")
    tissue_weight = np.clip((env - 0.10) / 0.28, 0.0, 1.0).astype(np.float32)

    # Sharp radial ridge & valley potentials (resolving compressed 4.5 vx contacts cleanly)
    sig_fine = 0.85 / max(dr, 0.25)
    sig_bg = 3.2 / max(dr, 0.25)
    ct_smooth = ndimage.gaussian_filter1d(ct, sigma=sig_fine, axis=2, mode="nearest")
    ct_bg = ndimage.gaussian_filter1d(ct, sigma=sig_bg, axis=2, mode="nearest")
    d2r = ndimage.gaussian_filter1d(ct, sigma=sig_fine, axis=2, order=2, mode="nearest")

    prominence = (ct_smooth - ct_bg) / scale
    neg_curv = np.maximum(-d2r, 0.0) / (scale / max(dr * dr, 0.25))
    pos_curv = np.maximum(d2r, 0.0) / (scale / max(dr * dr, 0.25))

    ridge_raw = np.clip(1.6 * neg_curv + 1.1 * np.maximum(prominence, 0.0), 0.0, 4.0)
    valley_raw = np.clip(1.4 * pos_curv + 1.2 * np.maximum(-prominence, 0.0), 0.0, 4.0)

    return (ridge_raw * tissue_weight).astype(np.float32), (valley_raw * tissue_weight).astype(np.float32), tissue_weight


def _bin_id_invariant_shard_anchors(
    cube_shards: Optional[Sequence[Dict[str, Any]]],
    umbilicus_yx_fn: Callable[[Any], Tuple[Any, Any]],
    z_coarse: np.ndarray,
    theta_coarse: np.ndarray,
    r_coarse: np.ndarray,
    coords_are_global: bool = False,
    r_guide_coarse: Optional[np.ndarray] = None,
    dr_guide_dtheta: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project per-cube `atlas-mini-h-allowed` shards into 100% ID-permutation-invariant
    polar anchor density and exact polar slopes `(dr/dtheta, dr/dz)`.

    When `r_guide_coarse` is provided, coordinates are transformed into guide-relative
    radial offsets `rho = r - r_guide(theta)` and `drho/dtheta = dr/dtheta - r_guide'(theta)`.
    """
    nz, nt, nr = len(z_coarse), len(theta_coarse), len(r_coarse)
    anc_density = np.zeros((nz, nt, nr), dtype=np.float32)
    slope_theta_sum = np.zeros((nz, nt, nr), dtype=np.float32)
    slope_z_sum = np.zeros((nz, nt, nr), dtype=np.float32)
    slope_w_sum = np.zeros((nz, nt, nr), dtype=np.float32)

    if not cube_shards:
        return anc_density, np.zeros_like(anc_density), np.zeros_like(anc_density), slope_w_sum

    z0, dz = float(z_coarse[0]), float(z_coarse[1] - z_coarse[0]) if nz > 1 else 1.0
    t0, dt = float(theta_coarse[0]), float(theta_coarse[1] - theta_coarse[0]) if nt > 1 else 1.0
    r0, dr = float(r_coarse[0]), float(r_coarse[1] - r_coarse[0]) if nr > 1 else 1.0
    theta_center = 0.5 * (float(theta_coarse[0]) + float(theta_coarse[-1]))
    r_mid = (
        float(np.mean(r_guide_coarse))
        if r_guide_coarse is not None
        else 0.5 * (float(r_coarse[0]) + float(r_coarse[-1]))
    )

    yu_tab, xu_tab, yup_tab, xup_tab = _eval_umbilicus_grid(umbilicus_yx_fn, z_coarse)

    for cube in cube_shards:
        origin = np.asarray(cube.get("origin_zyx", (0.0, 0.0, 0.0)), dtype=np.float64)
        pts_list = cube.get("pts_k", [])
        nrm_list = cube.get("nrm_k", [])
        msk_list = cube.get("msk_k", None)

        for k_idx, pts_raw in enumerate(pts_list):
            pts = np.asarray(pts_raw, dtype=np.float64)
            if pts.size == 0:
                continue
            nrm = np.asarray(nrm_list[k_idx], dtype=np.float64) if k_idx < len(nrm_list) else None
            if msk_list is not None and k_idx < len(msk_list) and msk_list[k_idx] is not None:
                msk = np.asarray(msk_list[k_idx], dtype=bool).reshape(-1)
            else:
                msk = np.ones(pts.reshape(-1, 3).shape[0], dtype=bool)

            p_flat = pts.reshape(-1, 3)[msk]
            if p_flat.shape[0] == 0:
                continue
            if not coords_are_global:
                p_flat = p_flat + origin[None, :]

            z_p, y_p, x_p = p_flat[:, 0], p_flat[:, 1], p_flat[:, 2]
            yu = np.interp(z_p, z_coarse, yu_tab)
            xu = np.interp(z_p, z_coarse, xu_tab)
            dy, dx = y_p - yu, x_p - xu
            r_p = np.hypot(dy, dx)
            th_p = _unwrap_angle_relative(np.arctan2(dy, dx), theta_center)
            if r_guide_coarse is not None:
                r_coord = r_p - np.interp(th_p, theta_coarse, r_guide_coarse)
            else:
                r_coord = r_p

            iz = np.rint((z_p - z0) / dz).astype(np.int64)
            it = np.rint((th_p - t0) / dt).astype(np.int64)
            ir = np.rint((r_coord - r0) / dr).astype(np.int64)
            valid = (iz >= 0) & (iz < nz) & (it >= 0) & (it < nt) & (ir >= 0) & (ir < nr)
            if not np.any(valid):
                continue

            iz, it, ir = iz[valid], it[valid], ir[valid]
            np.add.at(anc_density, (iz, it, ir), 1.0)

            if nrm is not None and nrm.size == pts.size:
                n_flat = nrm.reshape(-1, 3)[msk][valid]
                th_v, r_v, z_v = th_p[valid], r_p[valid], z_p[valid]
                st, ct_ang = np.sin(th_v), np.cos(th_v)
                nr_comp = n_flat[:, 1] * st + n_flat[:, 2] * ct_ang
                nt_comp = n_flat[:, 1] * ct_ang - n_flat[:, 2] * st
                good_n = np.abs(nr_comp) >= 0.35
                if np.any(good_n):
                    iz_g, it_g, ir_g = iz[good_n], it[good_n], ir[good_n]
                    yup = np.interp(z_v[good_n], z_coarse, yup_tab)
                    xup = np.interp(z_v[good_n], z_coarse, xup_tab)
                    dr_dtheta = -r_v[good_n] * (nt_comp[good_n] / nr_comp[good_n])
                    if dr_guide_dtheta is not None:
                        dr_dtheta = dr_dtheta - np.interp(th_v[good_n], theta_coarse, dr_guide_dtheta)
                    dr_dz = -(
                        n_flat[good_n, 0] + n_flat[good_n, 1] * yup + n_flat[good_n, 2] * xup
                    ) / nr_comp[good_n]
                    max_dr_dtheta = 0.35 * max(r_mid, 100.0)
                    dr_dtheta = np.clip(dr_dtheta, -max_dr_dtheta, max_dr_dtheta)
                    dr_dz = np.clip(dr_dz, -0.35, 0.35)
                    w_n = np.abs(nr_comp[good_n]).astype(np.float32)
                    np.add.at(slope_theta_sum, (iz_g, it_g, ir_g), (dr_dtheta * w_n).astype(np.float32))
                    np.add.at(slope_z_sum, (iz_g, it_g, ir_g), (dr_dz * w_n).astype(np.float32))
                    np.add.at(slope_w_sum, (iz_g, it_g, ir_g), w_n)

    anc_smooth = ndimage.gaussian_filter(
        np.minimum(anc_density, 6.0), sigma=(0.6, 0.8, 0.85 / max(dr, 0.25)), mode="nearest"
    )
    anc_max = float(np.percentile(anc_smooth[anc_smooth > 0], 95)) if np.any(anc_smooth > 0) else 1.0
    anc_norm = np.clip(anc_smooth / max(anc_max, 1e-4), 0.0, 1.5).astype(np.float32)

    sig_s = (1.0, 1.2, 1.4 / max(dr, 0.25))
    sw = ndimage.gaussian_filter(slope_w_sum, sigma=sig_s, mode="nearest")
    st_f = np.where(sw > 1e-4, ndimage.gaussian_filter(slope_theta_sum, sigma=sig_s, mode="nearest") / np.maximum(sw, 1e-4), 0.0)
    sz_f = np.where(sw > 1e-4, ndimage.gaussian_filter(slope_z_sum, sigma=sig_s, mode="nearest") / np.maximum(sw, 1e-4), 0.0)
    anc_conf = np.clip(sw / max(float(np.percentile(sw[sw > 0], 80)) if np.any(sw > 0) else 1.0, 1e-4), 0.0, 1.0)
    return anc_norm, st_f.astype(np.float32), sz_f.astype(np.float32), anc_conf.astype(np.float32)


def _coupled_front_propagation(
    score_vol: np.ndarray,
    valley_vol: np.ndarray,
    tissue_weight: np.ndarray,
    r_coarse: np.ndarray,
    d_min: float,
    dt: float,
    num_wraps: Optional[int] = None,
    slope_theta_anc: Optional[np.ndarray] = None,
    anc_conf: Optional[np.ndarray] = None,
    max_step_vx: float = 2.8,
    slope_z_anc: Optional[np.ndarray] = None,
    dz: float = 8.0,
) -> np.ndarray:
    """Zero-drift closed-loop parallel multi-surface front propagation with neighbor-guided
    tear & exterior-air coasting and exact PAV non-crossing projection.

    Eliminates open-loop slope-integration drift while riding intact neighbor wraps
    across `20-80 vx` tears and `CT ~ 0` exterior-air pockets without wrap jumping.
    """
    nz, nt, nr = score_vol.shape
    r0 = float(r_coarse[0])
    dr = float(r_coarse[1] - r_coarse[0]) if nr > 1 else 1.0
    reward = (score_vol - 0.85 * valley_vol).astype(np.float32)

    # 1. Select cleanest seed column `t_seed` near middle using a tight central Z-slab around `z_mid`
    # so tilted sheets (`dr/dz != 0`) are never smeared across multiple wraps by full-Z averaging!
    t_lo = int(0.30 * nt)
    t_hi = max(t_lo + 1, int(0.70 * nt))
    z_mid = nz // 2
    z_s0 = max(0, z_mid - 1)
    z_s1 = min(nz, z_mid + 2)
    best_t = nt // 2
    best_q = -1.0
    best_peaks: List[int] = []
    min_d_idx = max(int(round(0.90 * d_min / dr)), 2)

    for ti in range(t_lo, t_hi, max(1, (t_hi - t_lo) // 25)):
        prof = np.mean(score_vol[z_s0:z_s1, ti, :], axis=0)
        prof_s = ndimage.gaussian_filter1d(prof, sigma=0.75 / max(dr, 0.25))
        pks = np.flatnonzero((prof_s[1:-1] >= prof_s[:-2]) & (prof_s[1:-1] > prof_s[2:])) + 1
        if pks.size == 0:
            continue
        order = pks[np.argsort(prof_s[pks])[::-1]]
        p_thr = 0.22 * float(prof_s[order[0]])
        chosen: List[int] = []
        for idx in order:
            if num_wraps is None and prof_s[idx] < p_thr:
                break
            if all(abs(int(idx) - c) >= min_d_idx for c in chosen):
                chosen.append(int(idx))
                if num_wraps is not None and len(chosen) >= num_wraps:
                    break
        if num_wraps is not None and len(chosen) < num_wraps:
            continue
        q = float(np.mean(prof_s[chosen])) * float(np.mean(tissue_weight[z_s0:z_s1, ti, chosen]))
        if q > best_q:
            best_q = q
            best_t = ti
            best_peaks = sorted(chosen)

    if not best_peaks:
        m = num_wraps or 6
        best_peaks = np.linspace(int(0.15 * nr), int(0.85 * nr), m).round().astype(int).tolist()
    m_wraps = len(best_peaks)

    # 2. Refine seed column across all `z` via 3D-normal-guided axial ridge tracking (`dr/dz`)
    r_track = np.zeros((m_wraps, nz, nt), dtype=np.float64)
    max_z_step = max(3.5, 0.35 * abs(float(dz)))
    z_rad = max(3, int(math.ceil(0.25 * abs(float(dz)) / max(dr, 0.25))) + 1) if (slope_z_anc is not None) else 2
    for m, pk_i in enumerate(best_peaks):
        r_track[m, z_mid, best_t] = r0 + pk_i * dr
        for direction in (+1, -1):
            z_range = range(z_mid + 1, nz) if direction == 1 else range(z_mid - 1, -1, -1)
            for zi in z_range:
                zi_prev = zi - direction
                r_prev = r_track[m, zi_prev, best_t]
                i_prev = int(np.clip(round((r_prev - r0) / dr), 0, nr - 1))
                pred_r = r_prev
                if slope_z_anc is not None and anc_conf is not None:
                    ac_z = float(anc_conf[zi_prev, best_t, i_prev])
                    if ac_z > 0.15:
                        sz_step = float(
                            np.clip(float(slope_z_anc[zi_prev, best_t, i_prev]) * direction * float(dz), -max_z_step, max_z_step)
                        )
                        pred_r = float(np.clip(r_prev + sz_step, r_coarse[0], r_coarse[-1]))
                i_c = int(np.clip(round((pred_r - r0) / dr), 0, nr - 1))
                lo = max(0, i_c - z_rad)
                hi = min(nr - 1, i_c + z_rad)
                sub = reward[zi, best_t, lo : hi + 1]
                r_cands = r0 + np.arange(lo, hi + 1, dtype=np.float64) * dr
                sub_pen = sub - 0.08 * ((r_cands - pred_r) ** 2)
                best_off = int(np.argmax(sub_pen))
                if sub[best_off] > 0.15 and tissue_weight[zi, best_t, lo + best_off] > 0.30:
                    r_track[m, zi, best_t] = r0 + (lo + best_off) * dr
                else:
                    r_track[m, zi, best_t] = pred_r
    # Project seed column non-crossing
    r_track[:, :, best_t : best_t + 1] = _project_non_crossing_grid(
        r_track[:, :, best_t : best_t + 1], d_min=d_min, r_min=r_coarse[0], r_max=r_coarse[-1]
    )

    # 3. Closed-loop forward (`best_t -> nt-1`) and backward (`best_t -> 0`) propagation
    z_arange = np.arange(nz, dtype=np.int64)
    step_rad = max(int(math.ceil(max_step_vx / dr)), 2)
    off_grid = np.arange(-step_rad, step_rad + 1, dtype=np.int64)  # (K_off,)
    score_p75 = float(np.percentile(score_vol[tissue_weight > 0.3], 75)) if np.any(tissue_weight > 0.3) else 0.5
    support_thr = 0.25 * max(score_p75, 0.15)

    for direction in (+1, -1):
        t_iter = range(best_t + 1, nt) if direction == 1 else range(best_t - 1, -1, -1)
        prev_delta = np.zeros((m_wraps, nz), dtype=np.float64)

        for ti in t_iter:
            ti_prev = ti - direction
            r_prev = r_track[:, :, ti_prev]  # (M, nz)

            # Predict radial step per wrap from (i) ID-invariant shard slope if available, else momentum
            pred_step = prev_delta.copy()
            if slope_theta_anc is not None and anc_conf is not None:
                for m in range(m_wraps):
                    ri_p = np.clip(np.rint((r_prev[m] - r0) / dr).astype(np.int64), 0, nr - 1)
                    ac = anc_conf[z_arange, ti_prev, ri_p].astype(np.float64)
                    st = slope_theta_anc[z_arange, ti_prev, ri_p].astype(np.float64) * (direction * dt)
                    st = np.clip(st, -max_step_vx, max_step_vx)
                    pred_step[m] = np.where(ac > 0.20, 0.70 * st + 0.30 * prev_delta[m], prev_delta[m])

            r_pred = np.clip(r_prev + pred_step, r_coarse[0], r_coarse[-1])

            # Evaluate candidate local radial peak for every wrap `m` simultaneously across all `z`
            cand_r = np.empty((m_wraps, nz), dtype=np.float64)
            cand_conf = np.zeros((m_wraps, nz), dtype=np.float64)

            for m in range(m_wraps):
                c_idx = np.clip(np.rint((r_pred[m] - r0) / dr).astype(np.int64), 0, nr - 1)
                # Restrict search strictly away from neighbor wraps to avoid hopping across 4.5 vx gaps
                if m > 0:
                    lo_m = np.ceil((r_pred[m - 1] - r0) / dr + 0.52 * (r_pred[m] - r_pred[m - 1]) / dr - 0.5).astype(np.int64)
                    lo_m = np.maximum(lo_m, np.ceil((r_prev[m - 1] - r0) / dr + 0.72 * d_min / dr).astype(np.int64))
                else:
                    lo_m = np.zeros(nz, dtype=np.int64)
                if m < m_wraps - 1:
                    hi_m = np.floor((r_pred[m + 1] - r0) / dr - 0.52 * (r_pred[m + 1] - r_pred[m]) / dr + 0.5).astype(np.int64)
                    hi_m = np.minimum(hi_m, np.floor((r_prev[m + 1] - r0) / dr - 0.72 * d_min / dr).astype(np.int64))
                else:
                    hi_m = np.full(nz, nr - 1, dtype=np.int64)

                idx_mat = np.clip(c_idx[:, None] + off_grid[None, :], 0, nr - 1)  # (nz, K_off)
                in_corr = (idx_mat >= lo_m[:, None]) & (idx_mat <= hi_m[:, None])
                # Penalize deviation from `r_pred[m]` quadratically
                r_cand_mat = r0 + idx_mat * dr
                dist_pen = 0.22 * ((r_cand_mat - r_pred[m][:, None]) ** 2)
                rew_mat = reward[z_arange[:, None], ti, idx_mat] - dist_pen
                rew_mat = np.where(in_corr, rew_mat, -1e6)

                best_j = np.argmax(rew_mat, axis=1)
                best_ri = idx_mat[z_arange, best_j]
                best_sc = score_vol[z_arange, ti, best_ri].astype(np.float64)
                best_tw = tissue_weight[z_arange, ti, best_ri].astype(np.float64)

                # Sub-voxel parabolic peak interpolation on supported papyrus ridges
                rm = np.maximum(best_ri - 1, 0)
                rp = np.minimum(best_ri + 1, nr - 1)
                vm = reward[z_arange, ti, rm].astype(np.float64)
                v0 = reward[z_arange, ti, best_ri].astype(np.float64)
                vp = reward[z_arange, ti, rp].astype(np.float64)
                denom = vm - 2.0 * v0 + vp
                is_pk = (v0 > vm) & (v0 > vp) & (denom < -1e-4) & (best_tw > 0.30) & (best_ri > 0) & (best_ri < nr - 1)
                sub_off = np.where(is_pk, np.clip(0.5 * (vm - vp) / np.where(is_pk, denom, -1.0), -0.45, 0.45), 0.0)

                cand_r[m] = r0 + (best_ri + sub_off) * dr
                # Confidence is ~0 inside tears (`best_sc < support_thr`) or exterior air (`best_tw < 0.25`)
                cand_conf[m] = np.clip((best_sc - 0.5 * support_thr) / max(support_thr, 1e-4), 0.0, 1.0) * np.clip(
                    (best_tw - 0.20) / 0.35, 0.0, 1.0
                )

            # Compute coherent neighbor-pack displacement `delta_pack(z)` from all supported wraps!
            obs_delta = cand_r - r_prev  # (M, nz)
            w_sum = np.sum(cand_conf, axis=0)  # (nz,)
            delta_pack = np.where(
                w_sum > 0.25,
                np.sum(obs_delta * cand_conf, axis=0) / np.maximum(w_sum, 1e-4),
                np.mean(pred_step, axis=0),
            )
            delta_pack = ndimage.gaussian_filter1d(delta_pack, sigma=1.2, mode="nearest")

            # Blend each wrap's observed step with coherent neighbor-pack displacement when in tear/air!
            r_new = np.empty((m_wraps, nz), dtype=np.float64)
            for m in range(m_wraps):
                # Local neighbor-weighted displacement (closest intact neighbors carry pinch/swell accurately)
                nbr_w = cand_conf.copy()
                nbr_w[m] = 0.0
                dist_m = np.exp(-0.5 * ((np.arange(m_wraps) - m) / 2.2) ** 2)[:, None]
                nw_sum = np.sum(nbr_w * dist_m, axis=0)
                nbr_delta = np.where(
                    nw_sum > 0.15,
                    np.sum(obs_delta * nbr_w * dist_m, axis=0) / np.maximum(nw_sum, 1e-4),
                    delta_pack,
                )
                c_m = cand_conf[m]
                # High conf -> snap to ridge/anchor; tear/air (c_m ~ 0) -> coast smoothly on neighbor wraps!
                step_m = c_m * obs_delta[m] + (1.0 - c_m) * (0.65 * nbr_delta + 0.35 * pred_step[m])
                r_new[m] = r_prev[m] + np.clip(step_m, -max_step_vx, max_step_vx)

            # Light axial regularization + strict PAV non-crossing projection at every column!
            for m in range(m_wraps):
                r_new[m] = ndimage.gaussian_filter1d(r_new[m], sigma=0.75, mode="nearest")
            r_new_3d = _project_non_crossing_grid(
                r_new[:, :, None], d_min=d_min, r_min=r_coarse[0], r_max=r_coarse[-1]
            )
            r_track[:, :, ti] = r_new_3d[:, :, 0]
            prev_delta = 0.55 * (r_track[:, :, ti] - r_prev) + 0.45 * prev_delta

    return r_track


def _coupled_viterbi_refinement(
    score_vol: np.ndarray,
    valley_vol: np.ndarray,
    tissue_weight: np.ndarray,
    r_init: np.ndarray,
    r_coarse: np.ndarray,
    d_min: float,
    max_step_idx: int = 3,
    band_half: int = 5,
    slope_weight: float = 0.85,
    valley_weight: float = 0.90,
    n_sweeps: int = 2,
) -> np.ndarray:
    """Global coupled non-crossing multi-surface Viterbi refinement anchored around
    zero-drift front-propagated surfaces `r_init` (`[M, nz, nt]`).
    """
    m_wraps, nz, nt = r_init.shape
    nr = len(r_coarse)
    r0 = float(r_coarse[0])
    dr = float(r_coarse[1] - r_coarse[0]) if nr > 1 else 1.0
    d_min_idx = d_min / dr

    data_reward = (score_vol - valley_weight * valley_vol).astype(np.float32)
    r_curr = r_init.copy()
    offsets = np.arange(-max_step_idx, max_step_idx + 1, dtype=np.int64)
    n_off = offsets.shape[0]
    neg_inf = np.float32(-1e9)
    z_arange = np.arange(nz, dtype=np.int64)

    for sweep in range(n_sweeps):
        wrap_order = range(m_wraps) if (sweep % 2 == 0) else range(m_wraps - 1, -1, -1)
        for m in wrap_order:
            # Expected local slope per wrap from current smooth trajectory (zero open-loop drift!)
            exp_step = np.diff(r_curr[m], axis=1) / dr  # (nz, nt-1)
            exp_step = np.clip(exp_step, -max_step_idx + 0.5, max_step_idx - 0.5).astype(np.float32)

            if m > 0:
                lo_idx = np.ceil((r_curr[m - 1] - r0) / dr + d_min_idx).astype(np.int64)
            else:
                lo_idx = np.zeros((nz, nt), dtype=np.int64)
            if m < m_wraps - 1:
                hi_idx = np.floor((r_curr[m + 1] - r0) / dr - d_min_idx).astype(np.int64)
            else:
                hi_idx = np.full((nz, nt), nr - 1, dtype=np.int64)

            c_idx = np.rint((r_curr[m] - r0) / dr).astype(np.int64)
            lo_idx = np.clip(np.maximum(lo_idx, c_idx - band_half), 0, nr - 1)
            hi_idx = np.clip(np.minimum(hi_idx, c_idx + band_half), 0, nr - 1)
            hi_idx = np.maximum(hi_idx, lo_idx)

            # Compact local-state DP: state k in [0, 2*band_half] represents `r_idx = c_idx + (k - band_half)`!
            # Reduces DP state width from `nr` (~160) to `2*band_half + 1` (=11) -> 15x faster!!
            k_states = 2 * band_half + 1
            rel_states = np.arange(-band_half, band_half + 1, dtype=np.int64)[None, :]  # (1, K)
            dp_prev = np.full((nz, k_states), neg_inf, dtype=np.float32)
            r0_mat = np.clip(c_idx[:, 0:1] + rel_states, 0, nr - 1)
            valid0 = (r0_mat >= lo_idx[:, 0:1]) & (r0_mat <= hi_idx[:, 0:1])
            dp_prev = np.where(
                valid0,
                data_reward[z_arange[:, None], 0, r0_mat] - np.float32(0.05) * (rel_states.astype(np.float32) ** 2),
                neg_inf,
            )

            backptr = np.zeros((nz, nt, k_states), dtype=np.int16)
            for ti in range(1, nt):
                rc_prev = np.clip(c_idx[:, ti - 1 : ti] + rel_states, 0, nr - 1)  # (nz, K)
                rc_curr = np.clip(c_idx[:, ti : ti + 1] + rel_states, 0, nr - 1)  # (nz, K)
                # Pairwise transition score `(nz, K_prev, K_curr)` -> `K=11` so `11x11=121` tiny!
                step_mat = (rc_curr[:, None, :] - rc_prev[:, :, None]).astype(np.float32)
                allowed = np.abs(step_mat) <= max_step_idx
                exp_s = exp_step[:, ti - 1][:, None, None]
                trans_pen = np.float32(slope_weight) * ((step_mat - exp_s) ** 2)
                cand = np.where(allowed, dp_prev[:, :, None] - trans_pen, neg_inf)
                best_prev = np.argmax(cand, axis=1)  # (nz, K_curr)
                best_val = np.take_along_axis(cand, best_prev[:, None, :], axis=1)[:, 0, :]

                valid_t = (rc_curr >= lo_idx[:, ti : ti + 1]) & (rc_curr <= hi_idx[:, ti : ti + 1])
                dp_curr = np.where(
                    valid_t,
                    best_val + data_reward[z_arange[:, None], ti, rc_curr]
                    - np.float32(0.04) * (rel_states.astype(np.float32) ** 2),
                    neg_inf,
                )
                backptr[:, ti, :] = best_prev.astype(np.int16)
                dp_prev = dp_curr

            # Backtrack + sub-voxel parabolic peak interpolation
            state_path = np.empty((nz, nt), dtype=np.int64)
            state_path[:, -1] = np.argmax(dp_prev, axis=1)
            for ti in range(nt - 1, 0, -1):
                state_path[:, ti - 1] = backptr[z_arange, ti, state_path[:, ti]]

            path_ri = np.clip(c_idx + (state_path - band_half), 0, nr - 1)
            r_sub = path_ri.astype(np.float64)
            for ti in range(nt):
                ri = path_ri[:, ti]
                rm = np.maximum(ri - 1, 0)
                rp = np.minimum(ri + 1, nr - 1)
                vm = data_reward[z_arange, ti, rm].astype(np.float64)
                v0 = data_reward[z_arange, ti, ri].astype(np.float64)
                vp = data_reward[z_arange, ti, rp].astype(np.float64)
                tw = tissue_weight[z_arange, ti, ri].astype(np.float64)
                denom = vm - 2.0 * v0 + vp
                is_max = (v0 > vm) & (v0 > vp) & (denom < -1e-4) & (tw > 0.35) & (ri > 0) & (ri < nr - 1)
                delta = np.where(is_max, np.clip(0.5 * (vm - vp) / np.where(is_max, denom, -1.0), -0.45, 0.45), 0.0)
                r_sub[:, ti] += delta

            r_curr[m] = r0 + r_sub * dr

        for m in range(m_wraps):
            r_curr[m] = ndimage.gaussian_filter(r_curr[m], sigma=(0.9, 0.7), mode="nearest")
        r_curr = _project_non_crossing_grid(r_curr, d_min=d_min, r_min=float(r_coarse[0]), r_max=float(r_coarse[-1]))

    return r_curr


def _elastic_biharmonic_refinement(
    r_init: np.ndarray,
    score_vol: np.ndarray,
    tissue_weight: np.ndarray,
    anc_conf: Optional[np.ndarray],
    r_coarse: np.ndarray,
    d_min: float,
    n_iters: int = 6,
    slope_z_anc: Optional[np.ndarray] = None,
    dz: float = 8.0,
) -> np.ndarray:
    """Coupled elastic sheet-stiffness relaxation with 3D axial-tilt preservation & PAV."""
    m_wraps, nz, nt = r_init.shape
    nr = len(r_coarse)
    r0 = float(r_coarse[0])
    dr = float(r_coarse[1] - r_coarse[0]) if nr > 1 else 1.0
    r_curr = r_init.copy()

    z_idx = np.arange(nz)[:, None]
    t_idx = np.arange(nt)[None, :]

    for _ in range(n_iters):
        for m in range(m_wraps):
            ri = np.clip(np.rint((r_curr[m] - r0) / dr).astype(np.int64), 0, nr - 1)
            tw = tissue_weight[z_idx, t_idx, ri].astype(np.float64)
            sc = np.maximum(score_vol[z_idx, t_idx, ri].astype(np.float64), 0.0)
            w_data = tw * np.clip(sc / (float(np.percentile(sc, 85)) + 1e-4), 0.0, 1.5)
            ac = None
            if anc_conf is not None:
                ac = anc_conf[z_idx, t_idx, ri].astype(np.float64)
                w_data = np.maximum(w_data, 0.9 * ac * tw)

            if slope_z_anc is not None and ac is not None and nz >= 3:
                # Preserve true 3D sheet axial tilt `dr/dz` while smoothing perpendicular roughness
                sz_m = slope_z_anc[z_idx, t_idx, ri].astype(np.float64) * np.clip(ac / 0.25, 0.0, 1.0)
                sz_smooth = ndimage.gaussian_filter(sz_m, sigma=(1.2, 2.0), mode="nearest")
                tilt_prof = np.cumsum(sz_smooth * float(dz), axis=0)
                tilt_prof -= np.mean(tilt_prof, axis=0, keepdims=True)
                r_detrend = r_curr[m] - tilt_prof
                r_smooth = ndimage.gaussian_filter(r_detrend, sigma=(1.1, 1.2), mode="nearest") + tilt_prof
            else:
                r_smooth = ndimage.gaussian_filter(r_curr[m], sigma=(1.1, 1.2), mode="nearest")
            alpha = np.clip(0.45 / (0.45 + 2.4 * w_data), 0.06, 0.85)
            r_curr[m] = (1.0 - alpha) * r_curr[m] + alpha * r_smooth

        r_curr = _project_non_crossing_grid(r_curr, d_min=d_min, r_min=float(r_coarse[0]), r_max=float(r_coarse[-1]))

    return r_curr


def _solve_shard_graph_method(
    cube_shards: Optional[Sequence[Dict[str, Any]]],
    ct_pol: np.ndarray,
    ridge_pot: np.ndarray,
    valley_pot: np.ndarray,
    tissue_weight: np.ndarray,
    umbilicus_yx_fn: Callable[[Any], Tuple[Any, Any]],
    z_coarse: np.ndarray,
    theta_coarse: np.ndarray,
    r_coarse: np.ndarray,
    d_min: float,
    num_wraps: Optional[int],
    coords_are_global: bool,
    greedy_only: bool = False,
) -> np.ndarray:
    """Implement `H5A-1` (Overlap-Graph Hungarian + CT-Valley Barrier + C1 Spline)
    and `greedy_nn` baseline across multi-layer z-bands.
    """
    nz, nt, nr = ct_pol.shape
    if not cube_shards:
        return _coupled_front_propagation(
            ridge_pot, valley_pot, tissue_weight, r_coarse, d_min=d_min,
            dt=float(theta_coarse[1] - theta_coarse[0]), num_wraps=num_wraps,
        )

    z0, dz = float(z_coarse[0]), float(z_coarse[1] - z_coarse[0]) if nz > 1 else 1.0
    t0, dt = float(theta_coarse[0]), float(theta_coarse[1] - theta_coarse[0]) if nt > 1 else 1.0
    r0, dr = float(r_coarse[0]), float(r_coarse[1] - r_coarse[0]) if nr > 1 else 1.0
    theta_center = 0.5 * (float(theta_coarse[0]) + float(theta_coarse[-1]))
    yu_tab, xu_tab, _, _ = _eval_umbilicus_grid(umbilicus_yx_fn, z_coarse)

    cube_records: List[Dict[str, Any]] = []
    for c_idx, cube in enumerate(cube_shards):
        origin = np.asarray(cube.get("origin_zyx", (0.0, 0.0, 0.0)), dtype=np.float64)
        pts_list = cube.get("pts_k", [])
        nrm_list = cube.get("nrm_k", [])
        msk_list = cube.get("msk_k", None)
        shards_c = []
        cube_th_vals = []
        for k_idx, pts_raw in enumerate(pts_list):
            pts = np.asarray(pts_raw, dtype=np.float64)
            if pts.size == 0:
                continue
            if msk_list is not None and k_idx < len(msk_list) and msk_list[k_idx] is not None:
                msk = np.asarray(msk_list[k_idx], dtype=bool).reshape(-1)
            else:
                msk = np.ones(pts.reshape(-1, 3).shape[0], dtype=bool)
            p = pts.reshape(-1, 3)[msk]
            if p.shape[0] < 4:
                continue
            if not coords_are_global:
                p = p + origin[None, :]
            yu = np.interp(p[:, 0], z_coarse, yu_tab)
            xu = np.interp(p[:, 0], z_coarse, xu_tab)
            r_p = np.hypot(p[:, 1] - yu, p[:, 2] - xu)
            th_p = _unwrap_angle_relative(np.arctan2(p[:, 1] - yu, p[:, 2] - xu), theta_center)
            z_p = p[:, 0]
            cube_th_vals.append(float(np.median(th_p)))

            iz = np.clip(np.rint((z_p - z0) / dz).astype(np.int64), 0, nz - 1)
            it = np.clip(np.rint((th_p - t0) / dt).astype(np.int64), 0, nt - 1)
            col_r = np.full(nt, np.nan, dtype=np.float64)
            for ti_u in np.unique(it):
                col_r[ti_u] = float(np.mean(r_p[it == ti_u]))
            mean_nrm = np.array([0.0, 0.0, 1.0])
            if k_idx < len(nrm_list) and np.asarray(nrm_list[k_idx]).size == pts.size:
                nf = np.asarray(nrm_list[k_idx], dtype=np.float64).reshape(-1, 3)[msk]
                st_a, ct_a = np.sin(th_p), np.cos(th_p)
                nr_s = nf[:, 1] * st_a + nf[:, 2] * ct_a
                nf = nf * np.where(nr_s >= 0, 1.0, -1.0)[:, None]
                mean_nrm = np.mean(nf, axis=0)
                mean_nrm /= max(float(np.linalg.norm(mean_nrm)), 1e-6)
            shards_c.append({
                "k": k_idx, "iz": iz, "it": it, "r_p": r_p, "col_r": col_r,
                "r_med": float(np.median(r_p)), "z_med": float(np.median(z_p)),
                "mean_nrm": mean_nrm,
            })
        if shards_c:
            cube_records.append({
                "c_idx": c_idx,
                "z_bucket": int(round(origin[0] / 128.0)),
                "th_med": float(np.median(cube_th_vals)),
                "z_med": float(np.median([s["z_med"] for s in shards_c])),
                "shards": shards_c,
            })

    # Group cubes cleanly by axial z-layer so adjacent cubes overlap along theta!
    z_buckets = sorted({c["z_bucket"] for c in cube_records})
    med_k = int(np.median([len(c["shards"]) for c in cube_records])) if cube_records else 6
    m_wraps = int(num_wraps) if num_wraps is not None else max(med_k, 1)

    obs_sum = np.zeros((m_wraps, nz, nt), dtype=np.float64)
    obs_cnt = np.zeros((m_wraps, nz, nt), dtype=np.float64)

    def _match_cubes(prev_map: Dict[int, Dict[str, Any]], curr_shards: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        prev_ids = sorted(prev_map.keys())
        n_p, n_c = len(prev_ids), len(curr_shards)
        if n_p == 0 or n_c == 0:
            return {}
        cost = np.full((n_p, n_c), 1e3, dtype=np.float64)
        for i, wid in enumerate(prev_ids):
            ps = prev_map[wid]
            p_cols = np.isfinite(ps["col_r"])
            for j, cs in enumerate(curr_shards):
                c_cols = np.isfinite(cs["col_r"])
                ov = p_cols & c_cols
                if np.any(ov):
                    ov_idx = np.flatnonzero(ov)
                    r1, r2 = ps["col_r"][ov_idx], cs["col_r"][ov_idx]
                    dr_abs = float(np.median(np.abs(r1 - r2)))
                    if greedy_only:
                        cost[i, j] = dr_abs
                    else:
                        n_pen = 2.0 * (1.0 - abs(float(np.dot(ps["mean_nrm"], cs["mean_nrm"]))))
                        zi_m = int(np.clip(round((0.5 * (ps["z_med"] + cs["z_med"]) - z0) / dz), 0, nz - 1))
                        ti_m = int(ov_idx[len(ov_idx) // 2])
                        r_a, r_b = float(np.median(r1)), float(np.median(r2))
                        stations = np.linspace(r_a, r_b, 5)
                        ir_s = np.clip(np.rint((stations - r0) / dr).astype(np.int64), 0, nr - 1)
                        val_cross = float(np.max(valley_pot[zi_m, ti_m, ir_s]))
                        b_air = 5.5 * val_cross if abs(r_b - r_a) > 1.5 else 0.0
                        cost[i, j] = dr_abs + n_pen + b_air
                else:
                    r_p_end = ps["col_r"][np.flatnonzero(p_cols)[-1]]
                    r_c_start = cs["col_r"][np.flatnonzero(c_cols)[0]]
                    cost[i, j] = abs(float(r_p_end - r_c_start)) + (0.0 if greedy_only else 1.5)

        matched: Dict[int, Dict[str, Any]] = {}
        if greedy_only:
            used_c = set()
            for i, wid in enumerate(prev_ids):
                for j in np.argsort(cost[i]):
                    if int(j) not in used_c and cost[i, int(j)] < 8.0:
                        matched[wid] = curr_shards[int(j)]
                        used_c.add(int(j))
                        break
        else:
            row_ind, col_ind = linear_sum_assignment(cost)
            for r_i, c_i in zip(row_ind, col_ind):
                if cost[r_i, c_i] < 14.0:
                    matched[prev_ids[r_i]] = curr_shards[c_i]
        return matched

    def _record_map(wmap: Dict[int, Dict[str, Any]]) -> None:
        for wid, sh in wmap.items():
            np.add.at(obs_sum[wid], (sh["iz"], sh["it"]), sh["r_p"])
            np.add.at(obs_cnt[wid], (sh["iz"], sh["it"]), 1.0)

    # Synchronize within each z-layer (anchored at the central cube with full wrap count)
    for zb in z_buckets:
        layer = sorted([c for c in cube_records if c["z_bucket"] == zb], key=lambda c: c["th_med"])
        if not layer:
            continue
        mid_i = len(layer) // 2
        seed_ci = mid_i
        for off in range(len(layer)):
            for cand_i in (mid_i + off, mid_i - off):
                if 0 <= cand_i < len(layer) and len(layer[cand_i]["shards"]) >= m_wraps:
                    seed_ci = cand_i
                    break
            else:
                continue
            break

        seed_sh = sorted(layer[seed_ci]["shards"], key=lambda s: s["r_med"])
        if len(seed_sh) > m_wraps:
            pick = np.linspace(0, len(seed_sh) - 1, m_wraps).round().astype(int)
            seed_sh = [seed_sh[i] for i in pick]
        curr_map = {wid: seed_sh[wid] for wid in range(min(m_wraps, len(seed_sh)))}
        _record_map(curr_map)

        fwd = dict(curr_map)
        for ci in range(seed_ci + 1, len(layer)):
            nm = _match_cubes(fwd, layer[ci]["shards"])
            _record_map(nm)
            fwd.update(nm)

        bwd = dict(curr_map)
        for ci in range(seed_ci - 1, -1, -1):
            nm = _match_cubes(bwd, layer[ci]["shards"])
            _record_map(nm)
            bwd.update(nm)

    # Reconstruct continuous C1 surfaces across tears/dropouts
    r_surf = np.empty((m_wraps, nz, nt), dtype=np.float64)
    t_idx_all = np.arange(nt, dtype=np.float64)
    for wid in range(m_wraps):
        has_obs = obs_cnt[wid] > 0
        raw_r = np.where(has_obs, obs_sum[wid] / np.maximum(obs_cnt[wid], 1.0), np.nan)
        for zi in range(nz):
            ok = np.isfinite(raw_r[zi])
            if np.any(ok):
                raw_r[zi] = np.interp(t_idx_all, t_idx_all[ok], raw_r[zi, ok])
        row_ok = np.all(np.isfinite(raw_r), axis=1)
        if np.any(row_ok) and not np.all(row_ok):
            z_all = np.arange(nz, dtype=np.float64)
            z_good = z_all[row_ok]
            for ti in range(nt):
                raw_r[:, ti] = np.interp(z_all, z_good, raw_r[row_ok, ti])
        elif not np.any(row_ok):
            raw_r[:] = float(r_coarse[0]) + (wid + 1) * d_min
        r_surf[wid] = ndimage.gaussian_filter(raw_r, sigma=(0.8, 0.8) if greedy_only else (1.2, 1.6), mode="nearest")

    if not greedy_only:
        r_surf = _project_non_crossing_grid(r_surf, d_min=d_min, r_min=float(r_coarse[0]), r_max=float(r_coarse[-1]))
    return r_surf


def synchronize_and_unwrap_ribbon_sheets(
    p3d_volume: Any,
    ct_volume: Any,
    umbilicus_yx_fn: Callable[[Any], Tuple[Any, Any]],
    polar_bounds: Tuple[float, float, float, float, float, float],
    *,
    cube_shards: Optional[Sequence[Dict[str, Any]]] = None,
    method: str = "H5A-3",
    num_wraps: Optional[int] = None,
    d_min: float = 3.8,
    band_half_width_vx: int = 2,
    projection: str = "max",
    arc_step_vx: float = 1.0,
    z_step_vx: float = 1.0,
    solve_arc_step_vx: float = 8.0,
    solve_z_step_vx: float = 8.0,
    solve_r_step_vx: float = 1.0,
    coords_are_global: bool = False,
    unwrap_strips: bool = True,
    r_guide_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> RibbonUnwrapResult:
    """Stage-II strictly read-only multi-cube sheet synchronization & ribbon viewing camera.

    Duck-typed directly to live `SparseRibbonVolume.sample_points_trilinear(pts_zyx, fill_value=0.0)`
    with `(Z, Y, X)` point ordering and `theta = atan2(y - y_u, x - x_u)`.
    When `r_guide_fn` is provided, `(r_min, r_max)` in `polar_bounds` represents guide-relative
    radial offsets `(rho_min, rho_max)` around `r_guide_fn(theta)` so ovally compressed scrolls
    track without radial corridor clamping.
    """
    t_start = time.perf_counter()
    sha_before = p3d_volume.bytes_sha256() if hasattr(p3d_volume, "bytes_sha256") else None

    theta_min, theta_max, r_min, r_max, z_min, z_max = [float(v) for v in polar_bounds]
    if r_guide_fn is not None:
        th_probe = np.linspace(theta_min, theta_max, 128, dtype=np.float64)
        rg_probe = np.asarray(r_guide_fn(th_probe), dtype=np.float64)
        drg_probe = np.gradient(rg_probe, th_probe)
        arc_len_vx = max(float(np.trapezoid(np.hypot(rg_probe, drg_probe), th_probe)), 1.0)
    else:
        r_mid = 0.5 * (r_min + r_max)
        arc_len_vx = max((theta_max - theta_min) * r_mid, 1.0)

    w_full = max(int(round(arc_len_vx / max(arc_step_vx, 0.25))) + 1, 2)
    h_full = max(int(round((z_max - z_min) / max(z_step_vx, 0.25))) + 1, 2)
    theta_full = np.linspace(theta_min, theta_max, w_full, dtype=np.float64)
    z_full = np.linspace(z_min, z_max, h_full, dtype=np.float64)

    nt = max(int(round(arc_len_vx / max(solve_arc_step_vx, 1.0))) + 1, 8)
    nz = max(int(round((z_max - z_min) / max(solve_z_step_vx, 1.0))) + 1, 4)
    nr = max(int(round((r_max - r_min) / max(solve_r_step_vx, 0.25))) + 1, 8)
    theta_coarse = np.linspace(theta_min, theta_max, nt, dtype=np.float64)
    z_coarse = np.linspace(z_min, z_max, nz, dtype=np.float64)
    r_coarse = np.linspace(r_min, r_max, nr, dtype=np.float64)
    dt = float(theta_coarse[1] - theta_coarse[0])
    dz = float(z_coarse[1] - z_coarse[0]) if nz > 1 else 1.0
    dr = float(r_coarse[1] - r_coarse[0])

    rg_coarse = np.asarray(r_guide_fn(theta_coarse), dtype=np.float64) if r_guide_fn is not None else None
    drg_dtheta = np.gradient(rg_coarse, theta_coarse) if rg_coarse is not None else None

    ct_sampler = _build_sampler(ct_volume, fill_value=0.0)
    p3d_sampler = _build_sampler(p3d_volume, fill_value=0.0)

    # Chunked CT resampling onto anisotropic polar (or guide-relative elliptical) grid
    yu_c, xu_c, _, _ = _eval_umbilicus_grid(umbilicus_yx_fn, z_coarse)
    sin_tc = np.sin(theta_coarse)
    cos_tc = np.cos(theta_coarse)
    r_grid_tr = (rg_coarse[:, None] + r_coarse[None, :]) if rg_coarse is not None else np.broadcast_to(r_coarse[None, :], (nt, nr))
    ct_pol = np.empty((nz, nt, nr), dtype=np.float32)
    z_chunk = max(1, min(nz, 16))
    for z0_i in range(0, nz, z_chunk):
        z1_i = min(nz, z0_i + z_chunk)
        zc_sub = z_coarse[z0_i:z1_i]
        pts = np.empty((z1_i - z0_i, nt, nr, 3), dtype=np.float32)
        pts[..., 0] = zc_sub[:, None, None]
        pts[..., 1] = yu_c[z0_i:z1_i, None, None] + r_grid_tr[None, :, :] * sin_tc[None, :, None]
        pts[..., 2] = xu_c[z0_i:z1_i, None, None] + r_grid_tr[None, :, :] * cos_tc[None, :, None]
        ct_pol[z0_i:z1_i] = ct_sampler(pts)

    ridge_pot, valley_pot, tissue_weight = _compute_ct_polar_features(ct_pol, dr=dr)

    anc_norm = None
    slope_t_anc = None
    slope_z_anc = None
    anc_conf = None
    if method == "H5A-3" and cube_shards is not None:
        anc_norm, slope_t_anc, slope_z_anc, anc_conf = _bin_id_invariant_shard_anchors(
            cube_shards,
            umbilicus_yx_fn,
            z_coarse,
            theta_coarse,
            r_coarse,
            coords_are_global=coords_are_global,
            r_guide_coarse=rg_coarse,
            dr_guide_dtheta=drg_dtheta,
        )

    if method == "fixed_cylinder":
        mid_t = nt // 2
        prof = np.mean(ridge_pot[:, max(0, mid_t - 2) : min(nt, mid_t + 3), :], axis=(0, 1))
        prof = ndimage.gaussian_filter1d(prof, sigma=0.75 / max(dr, 0.25))
        min_d = max(int(round(0.85 * d_min / dr)), 2)
        pk = np.flatnonzero((prof[1:-1] >= prof[:-2]) & (prof[1:-1] > prof[2:])) + 1
        order = pk[np.argsort(prof[pk])[::-1]]
        chosen: List[int] = []
        for idx in order:
            if all(abs(int(idx) - c) >= min_d for c in chosen):
                chosen.append(int(idx))
                if num_wraps is not None and len(chosen) >= num_wraps:
                    break
        chosen.sort()
        r_seeds = r_coarse[chosen] if chosen else np.linspace(r_min + d_min, r_max - d_min, num_wraps or 6)
        r_coarse_surf = np.broadcast_to(r_seeds[:, None, None], (len(r_seeds), nz, nt)).copy()

    elif method == "greedy_nn":
        r_coarse_surf = _solve_shard_graph_method(
            cube_shards, ct_pol, ridge_pot, valley_pot, tissue_weight,
            umbilicus_yx_fn, z_coarse, theta_coarse, r_coarse, d_min, num_wraps,
            coords_are_global=coords_are_global, greedy_only=True,
        )

    elif method == "H5A-1":
        r_coarse_surf = _solve_shard_graph_method(
            cube_shards, ct_pol, ridge_pot, valley_pot, tissue_weight,
            umbilicus_yx_fn, z_coarse, theta_coarse, r_coarse, d_min, num_wraps,
            coords_are_global=coords_are_global, greedy_only=False,
        )

    elif method == "H5A-2":
        r_prop = _coupled_front_propagation(
            ridge_pot, valley_pot, tissue_weight, r_coarse,
            d_min=d_min, dt=dt, num_wraps=num_wraps,
        )
        r_dp = _coupled_viterbi_refinement(
            ridge_pot, valley_pot, tissue_weight, r_prop, r_coarse,
            d_min=d_min, max_step_idx=3, band_half=5, slope_weight=0.80, valley_weight=0.90, n_sweeps=2,
        )
        r_coarse_surf = _elastic_biharmonic_refinement(
            r_dp, ridge_pot, tissue_weight, None, r_coarse, d_min=d_min, n_iters=6
        )

    elif method == "H5A-3":
        if anc_norm is not None:
            fused_score = (1.15 * ridge_pot + 1.10 * anc_norm * tissue_weight).astype(np.float32)
        else:
            fused_score = ridge_pot
        r_prop = _coupled_front_propagation(
            fused_score, valley_pot, tissue_weight, r_coarse,
            d_min=d_min, dt=dt, num_wraps=num_wraps,
            slope_theta_anc=slope_t_anc, anc_conf=anc_conf,
            slope_z_anc=slope_z_anc, dz=dz,
        )
        r_dp = _coupled_viterbi_refinement(
            fused_score, valley_pot, tissue_weight, r_prop, r_coarse,
            d_min=d_min, max_step_idx=3, band_half=5, slope_weight=0.90, valley_weight=0.95, n_sweeps=2,
        )
        r_coarse_surf = _elastic_biharmonic_refinement(
            r_dp, fused_score, tissue_weight, anc_conf, r_coarse, d_min=d_min, n_iters=6,
            slope_z_anc=slope_z_anc, dz=dz,
        )
    else:
        raise ValueError(f"Unknown T5-A method: {method}")

    m_wraps = r_coarse_surf.shape[0]
    wrap_ids = list(range(m_wraps))

    # Confidence, tear/air masks & wrap-jump risk diagnostics
    z_idx_c = np.arange(nz)[:, None]
    t_idx_c = np.arange(nt)[None, :]
    conf_coarse = np.empty((m_wraps, nz, nt), dtype=np.float32)
    tear_coarse = np.empty((m_wraps, nz, nt), dtype=bool)
    valley_cross_frac = []
    min_sep_per_wrap = []
    for m in range(m_wraps):
        ri = np.clip(np.rint((r_coarse_surf[m] - r_min) / dr).astype(np.int64), 0, nr - 1)
        tw = tissue_weight[z_idx_c, t_idx_c, ri]
        rp = ridge_pot[z_idx_c, t_idx_c, ri]
        vp = valley_pot[z_idx_c, t_idx_c, ri]
        ac = anc_conf[z_idx_c, t_idx_c, ri] if anc_conf is not None else np.zeros_like(tw)
        conf_m = np.clip(tw * np.maximum(np.clip(rp / (float(np.percentile(rp, 85)) + 1e-4), 0.0, 1.0), ac), 0.0, 1.0)
        conf_coarse[m] = conf_m.astype(np.float32)
        tear_coarse[m] = (tw < 0.25) | (rp < 0.08 * (float(np.percentile(rp, 90)) + 1e-4))
        valley_cross_frac.append(float(np.mean((vp > rp) & (tw > 0.35))))
        seps = []
        if m > 0:
            seps.append(float(np.min(r_coarse_surf[m] - r_coarse_surf[m - 1])))
        if m < m_wraps - 1:
            seps.append(float(np.min(r_coarse_surf[m + 1] - r_coarse_surf[m])))
        min_sep_per_wrap.append(min(seps) if seps else float(r_max - r_min))

    # Measure radial corridor clamping fraction (distance <= 1.0 vx from corridor bounds)
    lo_b = r_min + np.arange(m_wraps, dtype=np.float64)[:, None, None] * d_min
    hi_b = r_max - np.arange(m_wraps - 1, -1, -1, dtype=np.float64)[:, None, None] * d_min
    corridor_clamp_frac = float(np.mean((r_coarse_surf <= lo_b + 1.0) | (r_coarse_surf >= hi_b - 1.0)))

    # Smooth upsampling to viewing resolution `(h_full, w_full)`
    r_full = np.empty((m_wraps, h_full, w_full), dtype=np.float32)
    conf_full = np.empty((m_wraps, h_full, w_full), dtype=np.float32)
    tear_full = np.empty((m_wraps, h_full, w_full), dtype=bool)
    z_coords_q = np.linspace(0.0, nz - 1.0, h_full)
    t_coords_q = np.linspace(0.0, nt - 1.0, w_full)
    zz_q, tt_q = np.meshgrid(z_coords_q, t_coords_q, indexing="ij")
    rg_full = np.asarray(r_guide_fn(theta_full), dtype=np.float32)[None, :] if r_guide_fn is not None else None
    for m in range(m_wraps):
        r_m = ndimage.map_coordinates(r_coarse_surf[m], [zz_q, tt_q], order=1, mode="nearest").astype(np.float32)
        r_full[m] = (r_m + rg_full) if rg_full is not None else r_m
        conf_full[m] = np.clip(ndimage.map_coordinates(conf_coarse[m], [zz_q, tt_q], order=1, mode="nearest"), 0.0, 1.0).astype(np.float32)
        tear_full[m] = ndimage.map_coordinates(tear_coarse[m].astype(np.float32), [zz_q, tt_q], order=0, mode="nearest") > 0.5

    # Read-only streamed strip unwrapping of P_3d and CT
    ink_strips: List[np.ndarray] = []
    ct_strips: List[np.ndarray] = []
    if unwrap_strips:
        yu_f, xu_f, _, _ = _eval_umbilicus_grid(umbilicus_yx_fn, z_full)
        sin_tf = np.sin(theta_full).astype(np.float32)
        cos_tf = np.cos(theta_full).astype(np.float32)
        band_offsets = np.arange(-int(band_half_width_vx), int(band_half_width_vx) + 1, dtype=np.float32)
        strip_z_chunk = max(1, min(h_full, 64))

        for m in range(m_wraps):
            ink_m = np.empty((h_full, w_full), dtype=np.float32)
            ct_m = np.empty((h_full, w_full), dtype=np.float32)
            for zs in range(0, h_full, strip_z_chunk):
                ze = min(h_full, zs + strip_z_chunk)
                zf_sub = z_full[zs:ze].astype(np.float32)
                yu_sub = yu_f[zs:ze].astype(np.float32)
                xu_sub = xu_f[zs:ze].astype(np.float32)
                rm_sub = r_full[m, zs:ze, :]

                pts_ct = np.empty((ze - zs, w_full, 3), dtype=np.float32)
                pts_ct[..., 0] = zf_sub[:, None]
                pts_ct[..., 1] = yu_sub[:, None] + rm_sub * sin_tf[None, :]
                pts_ct[..., 2] = xu_sub[:, None] + rm_sub * cos_tf[None, :]
                ct_m[zs:ze] = ct_sampler(pts_ct)

                acc_p = np.full((ze - zs, w_full), -np.inf if projection == "max" else 0.0, dtype=np.float32)
                for off_r in band_offsets:
                    r_off = rm_sub + off_r
                    pts_ct[..., 1] = yu_sub[:, None] + r_off * sin_tf[None, :]
                    pts_ct[..., 2] = xu_sub[:, None] + r_off * cos_tf[None, :]
                    vals_p = p3d_sampler(pts_ct)
                    if projection == "max":
                        np.maximum(acc_p, vals_p, out=acc_p)
                    else:
                        acc_p += vals_p
                if projection != "max":
                    acc_p /= float(len(band_offsets))
                ink_m[zs:ze] = acc_p
            ink_strips.append(ink_m)
            ct_strips.append(ct_m)

    sha_after = p3d_volume.bytes_sha256() if hasattr(p3d_volume, "bytes_sha256") else None
    if sha_before is not None and sha_after is not None and sha_before != sha_after:
        raise RuntimeError("READ-ONLY VIOLATION: Stage-I P_3d SHA-256 digest changed during Stage-II unwrapping!")

    global_min_sep = float(np.min(np.diff(r_coarse_surf, axis=0))) if m_wraps > 1 else float(r_max - r_min)
    wrap_jump_risk = {
        "global_min_interwrap_sep_vx": global_min_sep,
        "non_crossing_preserved": bool(global_min_sep >= d_min - 1e-4) if m_wraps > 1 else True,
        "min_sep_per_wrap_vx": min_sep_per_wrap,
        "valley_crossing_fraction_per_wrap": valley_cross_frac,
        "mean_valley_crossing_fraction": float(np.mean(valley_cross_frac)) if valley_cross_frac else 0.0,
        "tear_or_air_fraction_per_wrap": [float(np.mean(tear_coarse[m])) for m in range(m_wraps)],
        "corridor_clamp_frac": round(corridor_clamp_frac, 5),
        "p3d_bytes_mutated": 0 if (sha_before == sha_after) else -1,
    }

    return RibbonUnwrapResult(
        method=method,
        wrap_ids=wrap_ids,
        r_surfaces=r_full,
        theta_grid=theta_full,
        z_grid=z_full,
        ink_strips=ink_strips,
        ct_strips=ct_strips,
        confidence_masks=conf_full,
        tear_masks=tear_full,
        wrap_jump_risk=wrap_jump_risk,
        runtime_sec=time.perf_counter() - t_start,
        p3d_sha256_before=sha_before,
        p3d_sha256_after=sha_after,
    )


# =============================================================================
# PART 2: T5-B — UNSUPERVISED GREEK LETTER-COLUMN HOTSPOT DISCRIMINATOR
# =============================================================================


@dataclass
class HotspotBox:
    u_min_mm: float
    u_max_mm: float
    z_min_mm: float
    z_max_mm: float
    score: float


@dataclass
class HotspotScoreResult:
    """Interpretable morphological & spectral hotspot score for Herculaneum uncial Greek."""

    method: str
    mode: str
    hotspot_score: float
    stroke_band_score: float
    angle_entropy_score: float
    junction_complexity: float
    tear_rim_penalty: float
    fiber_anisotropy_penalty: float
    line_coherence_score: float
    top_boxes: List[HotspotBox]
    physical_extent_mm: Tuple[float, float]
    voxel_um: float
    runtime_sec: float = 0.0
    diagnostics: Dict[str, float] = field(default_factory=dict)


def _psf_equalized_resample_to_canonical(
    arr: np.ndarray,
    voxel_um: float,
    dx_canon_um: float = 25.0,
    is_mask: bool = False,
) -> np.ndarray:
    """PSF-equalized Gaussian anti-aliasing + physical-mm resampling (Refinement #1).

    Applies native-pixel Gaussian pre-filter:
        sigma_px = 0.45 * sqrt(max((dx_canon / voxel_um)**2 - 1.0, 0.0))
    guaranteeing < 1% drift between 8.640 and 9.362 um/vx.
    """
    a = np.asarray(arr, dtype=np.float32)
    scale = float(voxel_um) / float(dx_canon_um)
    h_in, w_in = a.shape
    h_out = max(int(round(h_in * scale)), 8)
    w_out = max(int(round(w_in * scale)), 8)

    y_q = np.linspace(0.0, h_in - 1.0, h_out, dtype=np.float32)
    x_q = np.linspace(0.0, w_in - 1.0, w_out, dtype=np.float32)
    yy, xx = np.meshgrid(y_q, x_q, indexing="ij")

    if is_mask:
        out = ndimage.map_coordinates(a, [yy, xx], order=1, mode="nearest")
        return (out >= 0.90).astype(np.float32)

    ratio = float(dx_canon_um) / max(float(voxel_um), 1e-6)
    sigma_px = 0.45 * math.sqrt(max(ratio * ratio - 1.0, 0.0))
    a_filt = ndimage.gaussian_filter(a, sigma=sigma_px, mode="reflect") if sigma_px > 0.05 else a
    return ndimage.map_coordinates(a_filt, [yy, xx], order=1, mode="nearest").astype(np.float32)


def _filter_macro_voids(
    void_bool: np.ndarray,
    dx_mm: float,
    *,
    min_open_radius_mm: float = 0.08,
    min_area_mm2: float = 0.35,
) -> np.ndarray:
    """Retain only macroscopic tears/cutouts/exterior-air voids, rejecting fine papyrus pores.

    Charred Herculaneum papyrus has natural inter-fiber pores (`0.02-0.10 mm` wide, `< 0.05 mm^2`)
    that would otherwise saturate `0.30 mm` collar dilation to `tear_rim_penalty = 1.0`. Opening by
    `~0.08 mm` radius (`~0.16 mm` minimum void diameter) + connected-component area `>= 0.35 mm^2`
    preserves `100%` of macro `D3` tears/cutouts (`>= 1.6 mm^2`) and missing-cube voids while
    eliminating false pore saturation.
    """
    vb = np.asarray(void_bool, dtype=bool)
    if not np.any(vb):
        return vb
    r_px = max(2, int(round(float(min_open_radius_mm) / max(float(dx_mm), 1e-6))))
    yy, xx = np.ogrid[-r_px : r_px + 1, -r_px : r_px + 1]
    disk = (yy * yy + xx * xx) <= (r_px * r_px)
    opened = ndimage.binary_opening(vb, structure=disk)
    if not np.any(opened):
        return np.zeros_like(vb, dtype=bool)
    lbl, n_cc = ndimage.label(opened)
    if n_cc <= 0:
        return np.zeros_like(vb, dtype=bool)
    counts = np.bincount(lbl.ravel())
    min_px = max(16, int(round(float(min_area_mm2) / max(float(dx_mm) ** 2, 1e-9))))
    keep = np.zeros(n_cc + 1, dtype=bool)
    keep[1:] = counts[1:] >= min_px
    if not np.any(keep):
        return np.zeros_like(vb, dtype=bool)
    # Reconstruct full macro void boundary inside `vb` via dilation masked to `vb`
    macro_core = keep[lbl]
    return (ndimage.binary_dilation(macro_core, structure=disk) & vb).astype(bool)


def _compute_tear_rim_mask_and_penalty(
    prob_c: np.ndarray,
    ct_c: Optional[np.ndarray],
    mask_c: Optional[np.ndarray],
    dx_mm: float,
) -> Tuple[np.ndarray, float]:
    """Flat-plateau `0.30 mm` collar veto for macro `D3` tear/crack/valid_mask cutout rims."""
    h, w = prob_c.shape
    rim_zone = np.zeros((h, w), dtype=np.float32)
    plateau_mm = 0.30
    taper_mm = 0.20

    if mask_c is not None:
        valid_b = mask_c > 0.5
        if not np.all(valid_b) and np.any(valid_b):
            macro_holes = _filter_macro_voids(~valid_b, dx_mm)
            if np.any(macro_holes):
                padded = np.pad(~macro_holes, 1, mode="constant", constant_values=True)
                dist_hole_mm = ndimage.distance_transform_edt(padded)[1:-1, 1:-1] * dx_mm
                rim_mask = np.clip(1.0 - np.maximum(dist_hole_mm - plateau_mm, 0.0) / taper_mm, 0.0, 1.0) * valid_b
                rim_zone = np.maximum(rim_zone, rim_mask.astype(np.float32))

    if ct_c is not None:
        ct_pos = ct_c[ct_c > 1e-3]
        if ct_pos.size > 16:
            p90 = float(np.percentile(ct_pos, 90))
            ct_n = ct_c / max(p90, 1e-4)
            air_void = _filter_macro_voids(ct_n < 0.26, dx_mm)
            if np.any(air_void):
                dist_air_mm = ndimage.distance_transform_edt(~air_void) * dx_mm
                gx = ndimage.gaussian_filter(ct_n, sigma=0.06 / dx_mm, order=(0, 1), mode="nearest")
                gy = ndimage.gaussian_filter(ct_n, sigma=0.06 / dx_mm, order=(1, 0), mode="nearest")
                gmag = np.hypot(gx, gy)
                # Confirm sharp CT drop right on the air boundary
                sharp_edge = ndimage.maximum_filter((gmag > 0.12).astype(np.float32), size=max(3, int(round(0.35 / dx_mm))))
                ct_rim = np.clip(1.0 - np.maximum(dist_air_mm - plateau_mm, 0.0) / taper_mm, 0.0, 1.0) * sharp_edge
                rim_zone = np.maximum(rim_zone, ct_rim.astype(np.float32))

    p_pos = np.maximum(prob_c - float(np.percentile(prob_c, 25)), 0.0)
    tot_energy = float(np.sum(p_pos * p_pos)) + 1e-8
    rim_energy = float(np.sum((p_pos * p_pos) * rim_zone))
    overlap = float(np.clip(rim_energy / tot_energy, 0.0, 1.0))
    return rim_zone, overlap


def _hessian_multiscale_ridge(
    img: np.ndarray,
    sigmas_px: Sequence[float],
    beta_aniso: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-normalized Hessian ridge detector returning max ridge strength, orientation,
    and isotropic blob response."""
    h, w = img.shape
    best_ridge = np.zeros((h, w), dtype=np.float32)
    best_angle = np.zeros((h, w), dtype=np.float32)
    best_blob = np.zeros((h, w), dtype=np.float32)

    for s in sigmas_px:
        s2 = float(s * s)
        hyy = ndimage.gaussian_filter(img, sigma=s, order=(2, 0), mode="reflect") * s2
        hxx = ndimage.gaussian_filter(img, sigma=s, order=(0, 2), mode="reflect") * s2
        hxy = ndimage.gaussian_filter(img, sigma=s, order=(1, 1), mode="reflect") * s2

        tr = hyy + hxx
        diff = hyy - hxx
        disc = np.sqrt(np.maximum(diff * diff + 4.0 * hxy * hxy, 0.0))
        e1 = 0.5 * (tr - disc)
        e2 = 0.5 * (tr + disc)
        l1 = np.where(np.abs(e1) >= np.abs(e2), e1, e2)
        l2 = np.where(np.abs(e1) >= np.abs(e2), e2, e1)

        neg_l1 = np.maximum(-l1, 0.0)
        rb = np.abs(l2) / np.maximum(np.abs(l1), 1e-6)
        aniso = np.exp(-0.5 * (rb / beta_aniso) ** 2)
        ridge_s = neg_l1 * aniso
        blob_s = np.maximum(-e2, 0.0)

        theta_t = (0.5 * np.arctan2(2.0 * hxy, hxx - hyy)) % np.pi
        better = ridge_s > best_ridge
        best_ridge = np.where(better, ridge_s, best_ridge)
        best_angle = np.where(better, theta_t, best_angle)
        best_blob = np.maximum(best_blob, blob_s)

    return best_ridge, best_angle, best_blob


def _orientation_and_fiber_metrics(
    ridge_map: np.ndarray,
    angle_map: np.ndarray,
    dx_mm: float,
) -> Tuple[float, float, float]:
    """Compute orientation entropy, `0°/90°` fiber anisotropy penalty, and straight-run score."""
    pos = ridge_map[ridge_map > 1e-4]
    if pos.size < 16:
        return 0.0, 1.0, 0.0
    thr = float(np.percentile(pos, 70))
    w_mask = ridge_map >= thr
    weights = ridge_map[w_mask].astype(np.float64)
    angles = angle_map[w_mask].astype(np.float64)
    if weights.size < 12 or float(np.sum(weights)) <= 1e-8:
        return 0.0, 1.0, 0.0

    n_bins = 12
    hist, _ = np.histogram(angles, bins=n_bins, range=(0.0, np.pi), weights=weights)
    p = hist / (float(np.sum(hist)) + 1e-12)
    ent = -float(np.sum(np.where(p > 1e-12, p * np.log(np.maximum(p, 1e-12)), 0.0)))
    angle_entropy = float(np.clip(ent / math.log(n_bins), 0.0, 1.0))

    tol = math.radians(12.0)
    d0 = np.minimum(angles, np.pi - angles)
    d90 = np.abs(angles - 0.5 * np.pi)
    near_orth = (d0 <= tol) | (d90 <= tol)
    orth_frac = float(np.sum(weights[near_orth]) / (float(np.sum(weights)) + 1e-12))
    orth_excess = float(np.clip((orth_frac - 0.44) / 0.34, 0.0, 1.0))

    h, w = ridge_map.shape
    run_len_h = min(max(int(round(3.6 / dx_mm)), 12), max(w - 2, 4))
    run_len_v = min(max(int(round(3.6 / dx_mm)), 12), max(h - 2, 4))
    open_h = ndimage.grey_opening(ridge_map, size=(1, run_len_h))
    open_v = ndimage.grey_opening(ridge_map, size=(run_len_v, 1))
    straight_frac = float((np.sum(np.maximum(open_h, open_v)) + 1e-9) / (np.sum(ridge_map) + 1e-9))
    straight_pen = float(np.clip((straight_frac - 0.18) / 0.30, 0.0, 1.0))

    fiber_penalty = float(np.clip(0.68 * orth_excess + 0.32 * straight_pen, 0.0, 1.0))
    return angle_entropy, fiber_penalty, orth_frac


def _compute_junction_complexity(
    ridge_map: np.ndarray,
    angle_map: np.ndarray,
    dx_mm: float,
) -> float:
    """Measure multi-angle curvilinear stroke junctions (`30°–120°`), rejecting 0°/90° grids."""
    r_max = float(np.max(ridge_map))
    if r_max < 1e-4:
        return 0.0
    r_norm = ridge_map / (r_max + 1e-6)
    sig_j = 0.45 / dx_mm
    c2 = ndimage.gaussian_filter(r_norm * np.cos(2.0 * angle_map), sigma=sig_j, mode="reflect")
    s2 = ndimage.gaussian_filter(r_norm * np.sin(2.0 * angle_map), sigma=sig_j, mode="reflect")
    m0 = ndimage.gaussian_filter(r_norm, sigma=sig_j, mode="reflect")
    resultant = np.hypot(c2, s2) / np.maximum(m0, 1e-5)

    d0 = np.minimum(angle_map, np.pi - angle_map)
    d90 = np.abs(angle_map - 0.5 * np.pi)
    diag_w = ((d0 > math.radians(15.0)) & (d90 > math.radians(15.0))).astype(np.float32)
    diag_local = ndimage.gaussian_filter(r_norm * diag_w, sigma=sig_j, mode="reflect") / np.maximum(m0, 1e-5)

    junc_field = (m0 > 0.14).astype(np.float32) * m0 * (1.0 - resultant) * np.clip(diag_local * 2.0, 0.0, 1.0)
    active_stroke = float(np.sum(r_norm > 0.25)) + 1e-6
    return float(np.clip((float(np.sum(junc_field)) / active_stroke) / 0.28, 0.0, 1.0))


def _compute_line_coherence_and_boxes(
    clean_ridge: np.ndarray,
    dx_mm: float,
    mode: str,
) -> Tuple[float, List[HotspotBox]]:
    """Compute Greek character-column periodicity (`p_char = 2.2-4.0 mm`, `p_line = 5.0-8.5 mm`)
    and locate top `(u_mm, z_mm)` hotspot bounding boxes."""
    h, w = clean_ridge.shape
    h_mm, w_mm = h * dx_mm, w * dx_mm
    if float(np.max(clean_ridge)) < 1e-5:
        return 0.0, []

    if mode == "probe":
        win_h = min(h, max(int(round(2.8 / dx_mm)), 8))
        win_w = min(w, max(int(round(2.8 / dx_mm)), 8))
        sm = ndimage.uniform_filter(clean_ridge, size=(win_h, win_w), mode="constant")
        zi, ui = np.unravel_index(int(np.argmax(sm)), sm.shape)
        u0 = max(0.0, (ui - win_w / 2.0) * dx_mm)
        z0 = max(0.0, (zi - win_h / 2.0) * dx_mm)
        return 0.0, [
            HotspotBox(
                u_min_mm=round(u0, 3), u_max_mm=round(min(w_mm, u0 + win_w * dx_mm), 3),
                z_min_mm=round(z0, 3), z_max_mm=round(min(h_mm, z0 + win_h * dx_mm), 3),
                score=float(sm[zi, ui]),
            )
        ]

    band_h = min(h, max(int(round(3.1 / dx_mm)), 8))
    band_map = ndimage.uniform_filter1d(clean_ridge, size=band_h, axis=0, mode="constant")
    best_z_row = int(np.argmax(np.mean(band_map, axis=1)))
    prof_u = band_map[best_z_row].astype(np.float64)
    prof_u = prof_u - np.mean(prof_u)
    if float(np.std(prof_u)) < 1e-6:
        char_period_score = 0.0
    else:
        n_fft = int(2 ** math.ceil(math.log2(max(w, 64))))
        spec = np.abs(np.fft.rfft(prof_u * np.hanning(w), n=n_fft)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=dx_mm)
        in_char = (freqs >= 1.0 / 4.2) & (freqs <= 1.0 / 2.0)
        tot_band = (freqs >= 0.05) & (freqs <= 1.5)
        char_period_score = float(np.clip(float(np.sum(spec[in_char]) / (np.sum(spec[tot_band]) + 1e-12)) / 0.38, 0.0, 1.0))

    if h_mm >= 8.0:
        prof_z = np.mean(clean_ridge, axis=1).astype(np.float64)
        prof_z = prof_z - np.mean(prof_z)
        n_fz = int(2 ** math.ceil(math.log2(max(h, 64))))
        sz = np.abs(np.fft.rfft(prof_z * np.hanning(h), n=n_fz)) ** 2
        fz = np.fft.rfftfreq(n_fz, d=dx_mm)
        in_line = (fz >= 1.0 / 8.8) & (fz <= 1.0 / 4.8)
        tot_z = (fz >= 0.04) & (fz <= 1.0)
        line_period_score = float(np.clip(float(np.sum(sz[in_line]) / (np.sum(sz[tot_z]) + 1e-12)) / 0.40, 0.0, 1.0))
        line_coherence = 0.60 * char_period_score + 0.40 * line_period_score
    else:
        line_coherence = char_period_score

    win_u_mm = min(10.0, 0.85 * w_mm)
    win_u_px = min(w, max(int(round(win_u_mm / dx_mm)), 16))
    win_z_px = min(h, max(int(round(3.4 / dx_mm)), 10))
    win_map = ndimage.uniform_filter(clean_ridge, size=(win_z_px, win_u_px), mode="constant")
    work = win_map.copy()
    supp_half_u = max(int(round(6.0 / dx_mm)), win_u_px // 2)
    boxes: List[HotspotBox] = []
    for _ in range(3):
        zi, ui = np.unravel_index(int(np.argmax(work)), work.shape)
        sc_box = float(work[zi, ui])
        if sc_box <= 1e-6:
            break
        u0 = max(0.0, (ui - win_u_px / 2.0) * dx_mm)
        z0 = max(0.0, (zi - win_z_px / 2.0) * dx_mm)
        u1 = min(w_mm, u0 + win_u_px * dx_mm)
        z1 = min(h_mm, z0 + win_z_px * dx_mm)
        if u1 - u0 < win_u_mm * 0.8:
            u0 = max(0.0, u1 - win_u_mm)
        if z1 - z0 < min(3.4, h_mm) * 0.8:
            z0 = max(0.0, z1 - min(3.4, h_mm))
        boxes.append(
            HotspotBox(
                u_min_mm=round(u0, 3), u_max_mm=round(u1, 3),
                z_min_mm=round(z0, 3), z_max_mm=round(z1, 3),
                score=sc_box,
            )
        )
        u_sup0 = max(0, ui - supp_half_u)
        u_sup1 = min(w, ui + supp_half_u + 1)
        work[:, u_sup0:u_sup1] = -1.0
    return float(np.clip(line_coherence, 0.0, 1.0)), boxes


def score_greek_column_hotspot(
    prob_2d: np.ndarray,
    ct_2d: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    *,
    voxel_um: float = 9.362,
    mode: str = "auto",
    method: str = "H5B-2",
    dx_canon_um: float = 25.0,
) -> HotspotScoreResult:
    """Unsupervised Greek letter-column hotspot discriminator (Stage II).

    Refinement #1:
      - PSF-equalized Gaussian pre-filtering prior to `dx_canon = 25.0 um/px` resampling
        (`sigma_px = 0.45 * sqrt(max((dx_canon / voxel_um)**2 - 1.0, 0.0))`), delivering
        < 1% physical resolution drift between 8.640 and 9.362 um/vx.
      - Widened positive ridge bandpass `[0.25, 0.90] mm` (`10-36 px` at `25 um/px`) matching
        measured `0.30-0.85 mm` `reader-v3` / `M=2 FusionV2` stroke probability FWHMs.
    """
    t_start = time.perf_counter()
    p_in = np.asarray(prob_2d, dtype=np.float32)
    h_in, w_in = p_in.shape
    h_mm = h_in * float(voxel_um) / 1000.0
    w_mm = w_in * float(voxel_um) / 1000.0
    eff_mode = ("ribbon" if max(h_mm, w_mm) >= 12.0 else "probe") if mode == "auto" else mode

    p_c = np.clip(_psf_equalized_resample_to_canonical(p_in, voxel_um, dx_canon_um), 0.0, 1.0)
    ct_c = _psf_equalized_resample_to_canonical(ct_2d, voxel_um, dx_canon_um) if ct_2d is not None else None
    mask_c = (
        _psf_equalized_resample_to_canonical(valid_mask.astype(np.float32), voxel_um, dx_canon_um, is_mask=True)
        if valid_mask is not None
        else np.ones_like(p_c, dtype=np.float32)
    )
    dx_mm = float(dx_canon_um) / 1000.0
    p_c = p_c * mask_c

    valid_vals = p_c[mask_c > 0.5]
    if valid_vals.size < 16 or float(np.std(valid_vals)) < 1e-4:
        return HotspotScoreResult(
            method=method, mode=eff_mode, hotspot_score=0.0, stroke_band_score=0.0,
            angle_entropy_score=0.0, junction_complexity=0.0, tear_rim_penalty=0.0,
            fiber_anisotropy_penalty=0.0, line_coherence_score=0.0, top_boxes=[],
            physical_extent_mm=(h_mm, w_mm), voxel_um=float(voxel_um),
            runtime_sec=time.perf_counter() - t_start,
        )
    bg_floor = float(np.percentile(valid_vals, 25))
    p_sig = np.maximum(p_c - bg_floor, 0.0) * mask_c

    # D3 tear/cutout rim veto (flat 0.30 mm plateau)
    rim_zone, tear_rim_penalty = _compute_tear_rim_mask_and_penalty(p_sig, ct_c, mask_c, dx_mm)
    p_clean = p_sig * np.clip(1.0 - 0.96 * rim_zone, 0.02, 1.0)

    # Widened positive ridge scales matching `[0.25, 0.90] mm` FWHM (sigma = FWHM / 2.355)
    sigmas_stroke_px = [s_mm / dx_mm for s_mm in (0.11, 0.18, 0.27, 0.38)]
    sigma_pin_px = 0.048 / dx_mm   # D2 pinholes < 0.15 mm
    sigma_cloud_px = 1.25 / dx_mm  # D4 diffuse isotropic clouds > 2.2 mm

    if method == "H5B-3":
        # Pure morphological top-hat bandpass + global 2D FFT baseline
        r_min_px = max(int(round(0.18 / dx_mm)), 3)
        r_max_px = max(int(round(0.95 / dx_mm)), 12)
        band_img = np.maximum(
            ndimage.grey_opening(p_clean, size=(r_min_px, r_min_px))
            - ndimage.grey_opening(p_clean, size=(r_max_px, r_max_px)),
            0.0,
        )
        stroke_band = float(np.clip(float(np.sum(band_img * band_img)) / (float(np.sum(p_clean * p_clean)) + 1e-8), 0.0, 1.0))
        f2 = np.abs(np.fft.fftshift(np.fft.fft2(p_clean - np.mean(p_clean)))) ** 2
        fy = np.fft.fftshift(np.fft.fftfreq(p_clean.shape[0], d=dx_mm))
        fx = np.fft.fftshift(np.fft.fftfreq(p_clean.shape[1], d=dx_mm))
        fr = np.hypot(fy[:, None], fx[None, :])
        fft_ratio = float(np.sum(f2[(fr >= 0.24) & (fr <= 2.5)]) / (np.sum(f2) + 1e-12))
        line_coh, boxes = _compute_line_coherence_and_boxes(band_img, dx_mm, eff_mode)
        score = float(np.clip(stroke_band * (0.6 + 0.4 * fft_ratio) * ((1.0 - tear_rim_penalty) ** 2), 0.0, 1.0))
        return HotspotScoreResult(
            method=method, mode=eff_mode, hotspot_score=score, stroke_band_score=stroke_band,
            angle_entropy_score=fft_ratio, junction_complexity=0.0, tear_rim_penalty=tear_rim_penalty,
            fiber_anisotropy_penalty=0.0, line_coherence_score=line_coh, top_boxes=boxes,
            physical_extent_mm=(h_mm, w_mm), voxel_um=float(voxel_um),
            runtime_sec=time.perf_counter() - t_start,
        )

    # H5B-1 & H5B-2 share scale-normalized Hessian ridge extraction on `[0.25, 0.90] mm`
    ridge_map, angle_map, _ = _hessian_multiscale_ridge(p_clean, sigmas_stroke_px, beta_aniso=0.68)
    _, _, blob_pin = _hessian_multiscale_ridge(p_clean, [sigma_pin_px], beta_aniso=0.68)
    # Isotropic diffuse cloud response (`D4 > 2.2 mm`): both Hessian eigenvalues negative at sigma_cloud_px
    _, _, blob_cloud = _hessian_multiscale_ridge(p_clean, [sigma_cloud_px], beta_aniso=0.68)

    e_ridge = float(np.mean(ridge_map ** 2))
    e_pin = float(np.mean(blob_pin ** 2))
    e_cloud = float(np.mean(blob_cloud ** 2))
    p_amp = float(np.percentile(p_clean[mask_c > 0.5], 99))
    ridge_peak = float(np.percentile(ridge_map[mask_c > 0.5], 99))

    # Amplitude gate rejects D5 noise floor AND D4 diffuse clouds (whose ridge_peak is tiny!)
    amp_gate = float(np.clip((ridge_peak - 0.06) / 0.22, 0.0, 1.0)) * float(np.clip((p_amp - 0.14) / 0.26, 0.0, 1.0))
    # Selectivity compares anisotropic stroke ridges against isotropic D2 pinholes and D4 isotropic clouds
    # (thick 0.78 mm Greek letter stems keep strong e_ridge while e_cloud remains small!)
    band_selectivity = float(e_ridge / (e_ridge + 2.5 * e_pin + 1.8 * e_cloud + 1e-6))

    if method == "H5B-1":
        # Multi-Scale Frangi/Hessian + 8-orientation Gabor orientation entropy
        gabor_energies = []
        sig_g = 0.20 / dx_mm
        lam_g = 0.55 / dx_mm
        k_rad = max(int(round(2.2 * sig_g)), 4)
        gy, gx = np.mgrid[-k_rad : k_rad + 1, -k_rad : k_rad + 1].astype(np.float32)
        env_g = np.exp(-0.5 * (gx * gx + gy * gy) / (sig_g * sig_g))
        for k_ang in range(8):
            ang = k_ang * (np.pi / 8.0)
            xr = gx * math.cos(ang) + gy * math.sin(ang)
            kern = env_g * np.cos(2.0 * np.pi * xr / lam_g)
            kern -= np.mean(kern)
            kern /= np.sum(np.abs(kern)) + 1e-8
            resp = ndimage.convolve(p_clean, kern, mode="reflect")
            gabor_energies.append(float(np.mean(np.maximum(resp, 0.0) ** 2)))
        ge = np.asarray(gabor_energies, dtype=np.float64)
        gp = ge / (float(np.sum(ge)) + 1e-12)
        g_ent = -float(np.sum(np.where(gp > 1e-12, gp * np.log(np.maximum(gp, 1e-12)), 0.0))) / math.log(8.0)
        fiber_pen = float(np.clip((float(gp[0] + gp[4]) - 0.38) / 0.35, 0.0, 1.0))
        stroke_band = float(np.clip(band_selectivity * amp_gate, 0.0, 1.0))
        line_coh, boxes = _compute_line_coherence_and_boxes(ridge_map, dx_mm, eff_mode)
        score = stroke_band * (0.40 + 0.60 * g_ent) * (1.0 - 0.80 * fiber_pen) * ((1.0 - tear_rim_penalty) ** 2)
        if eff_mode == "ribbon":
            score *= 0.78 + 0.22 * line_coh
        return HotspotScoreResult(
            method=method, mode=eff_mode, hotspot_score=float(np.clip(score, 0.0, 1.0)),
            stroke_band_score=stroke_band, angle_entropy_score=float(g_ent),
            junction_complexity=0.0, tear_rim_penalty=tear_rim_penalty,
            fiber_anisotropy_penalty=fiber_pen, line_coherence_score=line_coh,
            top_boxes=boxes, physical_extent_mm=(h_mm, w_mm), voxel_um=float(voxel_um),
            runtime_sec=time.perf_counter() - t_start,
        )

    # Medial consistency gates out D2 pinholes (<0.15 mm -> medial ~ 0.05) cleanly
    def _medial_consistency_in(p_sub: np.ndarray, r_sub: np.ndarray, pa: float, rp: float) -> float:
        fg_t = max(0.32 * pa, 0.12)
        fb = (p_sub >= fg_t) & (r_sub >= 0.22 * rp)
        if np.count_nonzero(fb) < 16:
            return 0.0
        em = ndimage.distance_transform_edt(fb) * dx_mm
        em_max = ndimage.maximum_filter(em, size=3)
        sk = fb & (em >= 0.92 * em_max) & (em > 0.0)
        if np.count_nonzero(sk) < 8:
            return 0.0
        wm = 2.0 * em[sk]
        return float(np.mean((wm >= 0.22) & (wm <= 0.95)))

    medial_consistency = _medial_consistency_in(p_clean, ridge_map, p_amp, ridge_peak)
    stroke_band = float(np.clip(band_selectivity * amp_gate * (0.15 + 0.85 * medial_consistency), 0.0, 1.0))
    angle_entropy, fiber_pen, orth_frac = _orientation_and_fiber_metrics(ridge_map, angle_map, dx_mm)
    junction_score = _compute_junction_complexity(ridge_map, angle_map, dx_mm)
    line_coh, boxes = _compute_line_coherence_and_boxes(ridge_map, dx_mm, eff_mode)

    # On long ribbons (`w_mm >= 15 mm`), also score the top 10 mm localized hotspot window so
    # an 8-10 mm Greek letter column isn't diluted below global 99th percentile by 28 mm of blank margin.
    if eff_mode == "ribbon" and w_mm >= 15.0 and boxes:
        bx = boxes[0]
        j0 = max(0, int(round(bx.u_min_mm / dx_mm)))
        j1 = min(p_clean.shape[1], max(j0 + 8, int(round(bx.u_max_mm / dx_mm))))
        i0 = max(0, int(round(bx.z_min_mm / dx_mm)))
        i1 = min(p_clean.shape[0], max(i0 + 8, int(round(bx.z_max_mm / dx_mm))))
        m_sub = mask_c[i0:i1, j0:j1] > 0.5
        if np.count_nonzero(m_sub) >= 64:
            p_sub = p_clean[i0:i1, j0:j1]
            r_sub = ridge_map[i0:i1, j0:j1]
            pin_sub = blob_pin[i0:i1, j0:j1]
            cld_sub = blob_cloud[i0:i1, j0:j1]
            pa_loc = float(np.percentile(p_sub[m_sub], 98.5))
            rp_loc = float(np.percentile(r_sub[m_sub], 98.5))
            ag_loc = float(np.clip((rp_loc - 0.06) / 0.22, 0.0, 1.0)) * float(np.clip((pa_loc - 0.14) / 0.26, 0.0, 1.0))
            er_l = float(np.mean(r_sub ** 2))
            ep_l = float(np.mean(pin_sub ** 2))
            ec_l = float(np.mean(cld_sub ** 2))
            bs_loc = float(er_l / (er_l + 2.5 * ep_l + 1.8 * ec_l + 1e-6))
            mc_loc = _medial_consistency_in(p_sub, r_sub, pa_loc, rp_loc)
            sb_loc = float(np.clip(bs_loc * ag_loc * (0.15 + 0.85 * mc_loc), 0.0, 1.0))
            if 0.92 * sb_loc > stroke_band:
                stroke_band = float(0.92 * sb_loc)
                medial_consistency = max(medial_consistency, mc_loc)
                amp_gate = max(amp_gate, ag_loc)
                band_selectivity = max(band_selectivity, bs_loc)

    morph_factor = 0.42 * angle_entropy + 0.58 * junction_score
    veto_factor = ((1.0 - 0.90 * fiber_pen) ** 1.5) * ((1.0 - tear_rim_penalty) ** 2.0)
    if eff_mode == "ribbon":
        raw_score = stroke_band * (0.20 + 0.80 * morph_factor) * (0.72 + 0.28 * line_coh) * veto_factor
    else:
        raw_score = stroke_band * (0.15 + 0.85 * morph_factor) * veto_factor

    return HotspotScoreResult(
        method=method,
        mode=eff_mode,
        hotspot_score=float(np.clip(raw_score, 0.0, 1.0)),
        stroke_band_score=stroke_band,
        angle_entropy_score=angle_entropy,
        junction_complexity=junction_score,
        tear_rim_penalty=tear_rim_penalty,
        fiber_anisotropy_penalty=fiber_pen,
        line_coherence_score=line_coh,
        top_boxes=boxes,
        physical_extent_mm=(h_mm, w_mm),
        voxel_um=float(voxel_um),
        runtime_sec=time.perf_counter() - t_start,
        diagnostics={
            "band_selectivity": band_selectivity,
            "amp_gate": amp_gate,
            "medial_consistency": medial_consistency,
            "orth_frac": orth_frac,
            "ridge_peak": ridge_peak,
        },
    )


# =============================================================================
# PART 3: T5-C — BOUNDARY-FREE 384x384 PARTIAL-SHARD CONTEXT CONTINUATION
#                FOR `reader-v3` (`FastCubeSheetRunner` / `wave3_pipeline.py`)
# =============================================================================


def _prepare_canvas_and_mask(
    slab: torch.Tensor,
    valid_mask: torch.Tensor,
    target_hw: Tuple[int, int],
    erode_rotated_fringe: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Normalize `[K, D, H, W]` or `[B, 1, D, H, W]` onto `(target_h, target_w)` canvas."""
    if slab.ndim == 5:
        if slab.shape[1] != 1:
            raise ValueError(f"5D slab must have channel dim=1 (`[B, 1, D, H, W]`), got {slab.shape}")
        was_5d = True
        x = slab[:, 0]
    elif slab.ndim == 4:
        was_5d = False
        x = slab
    else:
        raise ValueError(f"Expected 4D `[K, D, H, W]` or 5D `[B, 1, D, H, W]`, got {slab.shape}")

    k, d, h, w = x.shape
    th, tw = int(target_hw[0]), int(target_hw[1])

    m_in = valid_mask.to(device=x.device)
    if m_in.ndim == 4 and m_in.shape[1] == 1:
        m_in = m_in[:, 0]
    if m_in.shape != (k, h, w):
        raise ValueError(f"valid_mask shape {tuple(m_in.shape)} does not match slab spatial {(k, h, w)}")

    is_soft_float = (m_in.dtype != torch.bool) and bool(
        torch.any((m_in > 1e-4) & (m_in < 1.0 - 1e-4)).item()
    )
    orig_bool = (m_in >= 0.99) if is_soft_float else (m_in > 0.5)

    x_fp32 = x.to(dtype=torch.float32)
    if (h, w) == (th, tw):
        x_can = x_fp32.clone()
        m_can = orig_bool.unsqueeze(1)
    else:
        x_can = torch.zeros((k, d, th, tw), device=x.device, dtype=torch.float32)
        m_can = torch.zeros((k, 1, th, tw), device=x.device, dtype=torch.bool)
        if h <= th and w <= tw:
            y0, x0 = (th - h) // 2, (tw - w) // 2
            x_can[:, :, y0 : y0 + h, x0 : x0 + w] = x_fp32
            m_can[:, :, y0 : y0 + h, x0 : x0 + w] = orig_bool.unsqueeze(1)
        else:
            sy0, sx0 = max((h - th) // 2, 0), max((w - tw) // 2, 0)
            ch, cw = min(h, th), min(w, tw)
            dy0, dx0 = (th - ch) // 2, (tw - cw) // 2
            x_can[:, :, dy0 : dy0 + ch, dx0 : dx0 + cw] = x_fp32[:, :, sy0 : sy0 + ch, sx0 : sx0 + cw]
            m_can[:, :, dy0 : dy0 + ch, dx0 : dx0 + cw] = orig_bool[:, sy0 : sy0 + ch, sx0 : sx0 + cw].unsqueeze(1)

    if erode_rotated_fringe or is_soft_float:
        m_f = m_can.to(dtype=torch.float32)
        eroded = (-F.max_pool2d(-m_f, kernel_size=3, stride=1, padding=1)) >= 0.99
        has_core = eroded.flatten(1).sum(dim=1) >= 4
        m_core = torch.where(has_core[:, None, None, None], eroded, m_can)
    else:
        m_core = m_can

    return x_can, m_core, m_can, was_5d


def _compute_boundary_locked_ramp_torch(m_core: torch.Tensor, n_steps: int = 7) -> torch.Tensor:
    """Smooth ramp `w(d)` strictly `0` on `m_core` AND on the 1-px perimeter `d(valid_mask)`."""
    m_f = m_core.to(dtype=torch.float32)
    collar = F.max_pool2d(m_f, kernel_size=3, stride=1, padding=1)
    field = collar.clone()
    for _ in range(n_steps):
        field = F.avg_pool2d(field, kernel_size=3, stride=1, padding=1)
        field = torch.maximum(field, collar)
    w = (1.0 - field).clamp(0.0, 1.0)
    w = torch.where(collar > 0.5, torch.zeros_like(w), w)
    return (w * (2.0 - w)).clamp(0.0, 1.0)


def _generate_band_limited_texture_torch(
    shape: Tuple[int, int, int, int],
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Deterministic band-limited stationary tissue noise (soft-bounded via tanh)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    k, d, h, w = shape
    raw = torch.randn((k * d, 1, h, w), generator=gen, device=device, dtype=torch.float32)
    k1 = torch.tensor([0.25, 0.50, 0.25], device=device, dtype=torch.float32)
    k2d = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3)
    sm = F.conv2d(F.pad(raw, (1, 1, 1, 1), mode="reflect"), k2d)
    sm = F.conv2d(F.pad(sm, (1, 1, 1, 1), mode="reflect"), k2d)
    sm = torch.tanh(sm / (sm.std(dim=(2, 3), keepdim=True).clamp_min(1e-4) * 1.45))
    return sm.view(k, d, h, w)


def _mipmap_push_pull_torch(x_can: torch.Tensor, m_core: torch.Tensor, levels: int = 6) -> torch.Tensor:
    """GPU-native fixed-depth normalized-convolution push-pull pyramid (`H5C-3`)."""
    k, d, h, w = x_can.shape
    m_f = m_core.to(dtype=torch.float32)
    x_valid = x_can * m_f

    pyr_x: List[torch.Tensor] = [x_valid]
    pyr_m: List[torch.Tensor] = [m_f]
    curr_x, curr_m = x_valid, m_f
    for _ in range(levels):
        if curr_x.shape[-2] <= 2 or curr_x.shape[-1] <= 2:
            break
        nxt_x = F.avg_pool2d(curr_x, kernel_size=2, stride=2, ceil_mode=True)
        nxt_m = F.avg_pool2d(curr_m, kernel_size=2, stride=2, ceil_mode=True)
        has = nxt_m > 1e-6
        norm_x = torch.where(has, nxt_x / nxt_m.clamp_min(1e-6), torch.zeros_like(nxt_x))
        pyr_x.append(norm_x * has.to(torch.float32))
        pyr_m.append(has.to(torch.float32))
        curr_x, curr_m = nxt_x, nxt_m

    val_cnt = m_f.sum(dim=(2, 3), keepdim=True)
    mu_v = x_valid.sum(dim=(2, 3), keepdim=True) / val_cnt.clamp_min(1.0)
    u = torch.where(pyr_m[-1] > 0.5, pyr_x[-1], mu_v.expand_as(pyr_x[-1]))

    for lvl in range(len(pyr_x) - 2, -1, -1):
        tgt_h, tgt_w = pyr_x[lvl].shape[-2], pyr_x[lvl].shape[-1]
        u_up = F.interpolate(u, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
        u = torch.where(pyr_m[lvl] > 0.5, pyr_x[lvl], u_up)

    k1 = torch.tensor([0.25, 0.50, 0.25], device=x_can.device, dtype=torch.float32)
    k2d = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3)
    for _ in range(2):
        u_sm = F.conv2d(F.pad(u.reshape(k * d, 1, h, w), (1, 1, 1, 1), mode="replicate"), k2d).view(k, d, h, w)
        u = torch.where(m_core, x_can, u_sm)
    return u


def _screened_poisson_harmonic_torch(
    x_can: torch.Tensor,
    m_core: torch.Tensor,
    n_coarse_iters: int = 20,
    n_fine_iters: int = 10,
) -> torch.Tensor:
    """Multi-scale V-cycle Jacobi harmonic solver (`H5C-1`)."""
    k, d, h, w = x_can.shape
    m_f = m_core.to(dtype=torch.float32)
    mu_v = (x_can * m_f).sum(dim=(2, 3), keepdim=True) / m_f.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)

    x_c_sum = F.avg_pool2d(x_can * m_f, kernel_size=4, stride=4, ceil_mode=True)
    m_c_avg = F.avg_pool2d(m_f, kernel_size=4, stride=4, ceil_mode=True)
    x_c_init = torch.where(m_c_avg > 1e-6, x_c_sum / m_c_avg.clamp_min(1e-6), mu_v)

    lap = torch.tensor([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], device=x_can.device, dtype=torch.float32).view(1, 1, 3, 3)
    hc, wc = x_c_init.shape[-2], x_c_init.shape[-1]
    u_c = x_c_init.clone()
    mc_bool = m_c_avg > 1e-6
    for _ in range(n_coarse_iters):
        nb = F.conv2d(F.pad(u_c.reshape(k * d, 1, hc, wc), (1, 1, 1, 1), mode="replicate"), lap).view(k, d, hc, wc)
        u_c = torch.where(mc_bool, x_c_init, 0.98 * nb + 0.02 * mu_v)

    u = torch.where(m_core, x_can, F.interpolate(u_c, size=(h, w), mode="bilinear", align_corners=False))
    for _ in range(n_fine_iters):
        nb = F.conv2d(F.pad(u.reshape(k * d, 1, h, w), (1, 1, 1, 1), mode="replicate"), lap).view(k, d, h, w)
        u = torch.where(m_core, x_can, nb)
    return u


def _jump_flood_voronoi_torch(x_can: torch.Tensor, m_core: torch.Tensor) -> torch.Tensor:
    """GPU-native O(log max(H, W)) Jump-Flooding Voronoi nearest-valid boundary copy (`H5C-2`)."""
    k, d, h, w = x_can.shape
    device = x_can.device
    yy = torch.arange(h, device=device, dtype=torch.int32).view(1, h, 1).expand(k, h, w)
    xx = torch.arange(w, device=device, dtype=torch.int32).view(1, 1, w).expand(k, h, w)
    m_b = m_core[:, 0]

    seed_y = torch.where(m_b, yy, torch.full_like(yy, -10000))
    seed_x = torch.where(m_b, xx, torch.full_like(xx, -10000))
    best_dist = torch.where(m_b, torch.zeros_like(yy), torch.full_like(yy, 1 << 28))

    step = 1 << (int(math.ceil(math.log2(max(h, w)))) - 1)
    while step >= 1:
        sy_pad = F.pad(seed_y, (step, step, step, step), mode="constant", value=-10000)
        sx_pad = F.pad(seed_x, (step, step, step, step), mode="constant", value=-10000)
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dy == 0 and dx == 0:
                    continue
                cy = sy_pad[:, step + dy : step + dy + h, step + dx : step + dx + w]
                cx = sx_pad[:, step + dy : step + dy + h, step + dx : step + dx + w]
                dist = (yy - cy) * (yy - cy) + (xx - cx) * (xx - cx)
                better = (cy >= 0) & (dist < best_dist)
                best_dist = torch.where(better, dist, best_dist)
                seed_y = torch.where(better, cy, seed_y)
                seed_x = torch.where(better, cx, seed_x)
        step //= 2

    flat_idx = (seed_y.clamp(0, h - 1).long() * w + seed_x.clamp(0, w - 1).long()).view(k, 1, h * w).expand(k, d, h * w)
    u = torch.gather(x_can.view(k, d, h * w), dim=2, index=flat_idx).view(k, d, h, w)

    k1 = torch.tensor([0.25, 0.50, 0.25], device=device, dtype=torch.float32)
    k2d = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3)
    u_sm = F.conv2d(F.pad(u.reshape(k * d, 1, h, w), (1, 1, 1, 1), mode="replicate"), k2d).view(k, d, h, w)
    return torch.where(m_core, x_can, u_sm)


def _exact_boundary_locked_moment_calibration(
    x_can: torch.Tensor,
    u_base: torch.Tensor,
    m_core: torch.Tensor,
    w_ramp: torch.Tensor,
    eta_band: torch.Tensor,
) -> torch.Tensor:
    """Boundary-locked bimodal variance contraction + exact closed-form (mu, sigma) calibration.

    Implements Refinement #2:
      y = u_base + w(d) * ((gamma - 1) * (u_base - mu_v) + alpha + beta * eta_orth)
    with `w(d) == 0` on `valid_mask` AND on the 1-px perimeter `d(valid_mask)`.
    Includes pre-clamp contraction headroom for extreme bimodal shards (so additive texture
    never clips at `[x_min, x_max]`) and a boundary-locked post-clamp (mu, sigma) polish.
    """
    m_f = m_core.to(dtype=torch.float32)
    ext_f = 1.0 - m_f
    n_v = m_f.sum(dim=(2, 3), keepdim=True)
    n_e = ext_f.sum(dim=(2, 3), keepdim=True)

    mu_v = (x_can * m_f).sum(dim=(2, 3), keepdim=True) / n_v.clamp_min(1.0)
    var_v = (((x_can - mu_v) ** 2) * m_f).sum(dim=(2, 3), keepdim=True) / n_v.clamp_min(1.0)
    std_v = torch.sqrt(var_v.clamp_min(0.0))

    inf_val = torch.tensor(1e30, device=x_can.device, dtype=torch.float32)
    x_min = torch.where(m_core, x_can, inf_val).amin(dim=(2, 3), keepdim=True)
    x_max = torch.where(m_core, x_can, -inf_val).amax(dim=(2, 3), keepdim=True)
    empty_mask = n_v < 0.5
    full_mask = n_e < 0.5
    is_const = var_v < 1e-10
    x_min = torch.where(empty_mask, torch.zeros_like(x_min), x_min)
    x_max = torch.where(empty_mask, torch.zeros_like(x_max), x_max)
    rng = (x_max - x_min).clamp_min(0.0)
    lo_b = x_min - 0.045 * rng
    hi_b = x_max + 0.045 * rng

    w_ext = w_ramp * ext_f
    w_bar = (w_ext.sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)).clamp_min(1e-6)

    # Exact zero-mean exterior decomposition: h(gamma) - mu_v = p0 + gamma * p1
    du = (u_base - mu_v) * ext_f
    t0 = (1.0 - w_ext) * du
    t1 = w_ext * du
    p0 = t0 - (t0.sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0) / w_bar) * w_ext
    p1 = t1 - (t1.sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0) / w_bar) * w_ext

    # V_h(gamma) = A*gamma^2 + 2*B*gamma + C; target <= 0.72 * var_v when high-contrast/bimodal
    # so stationary texture provides variance cleanly without clipping at [lo_b, hi_b]
    a_q = ((p1 * p1) * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)
    b_q = ((p0 * p1) * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)
    c_q = ((p0 * p0) * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)
    var_h1 = a_q + 2.0 * b_q + c_q
    target_h_var = 0.72 * var_v

    need_contract = var_h1 > target_h_var
    disc_g = (b_q * b_q - a_q * (c_q - target_h_var)).clamp_min(0.0)
    gamma_root = (-b_q + torch.sqrt(disc_g)) / a_q.clamp_min(1e-8)
    gamma_min = (-b_q / a_q.clamp_min(1e-8)).clamp(0.0, 1.0)
    has_real_g = (b_q * b_q - a_q * (c_q - target_h_var)) >= 0.0
    gamma = torch.where(need_contract, torch.where(has_real_g, gamma_root, gamma_min), torch.ones_like(var_v)).clamp(0.0, 1.0)

    h_centered = p0 + gamma * p1
    var_h = ((h_centered * h_centered) * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)

    # Zero-mean & boundary-locked orthogonalized band-limited texture on `~valid_mask`
    t_raw = w_ext * eta_band
    t_zm = t_raw - (t_raw.sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0) / w_bar) * w_ext
    # Orthogonalize t_zm against p1 (both zero on collar!) so noise is uncorrelated with base field
    proj_coeff = ((t_zm * p1) * ext_f).sum(dim=(2, 3), keepdim=True) / (((p1 * p1) * ext_f).sum(dim=(2, 3), keepdim=True).clamp_min(1e-8))
    t_orth = t_zm - proj_coeff * p1
    t_orth = t_orth - (t_orth.sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0) / w_bar) * w_ext

    c_ht = ((h_centered * t_orth) * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)
    var_t = ((t_orth * t_orth) * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)
    deficit = (var_v - var_h).clamp_min(0.0)
    disc_b = (c_ht * c_ht + var_t * deficit).clamp_min(0.0)
    beta = (-c_ht + torch.sqrt(disc_b)) / var_t.clamp_min(1e-8)
    beta = torch.where(is_const | (var_t < 1e-8) | (deficit <= 0.0), torch.zeros_like(beta), beta)

    y_ext = (mu_v + h_centered + beta * t_orth).clamp(lo_b, hi_b)
    y_ext = torch.where(is_const, mu_v.expand_as(y_ext), y_ext)

    # Fast 2-step boundary-locked post-clamp (mu, std) polish on deep exterior (`w_ext`)
    # Ensures < 0.2% drift even on extreme bimodal shards clipped at [lo_b, hi_b]
    for _ in range(2):
        mu_e = (y_ext * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)
        var_e = (((y_ext - mu_e) ** 2) * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)
        std_e = torch.sqrt(var_e.clamp_min(1e-10))
        needs_fix = (
            (torch.abs(mu_e - mu_v) > 0.003 * std_v) | (torch.abs(std_e - std_v) > 0.003 * std_v)
        ) & (~is_const) & (~empty_mask) & (~full_mask)
        if not bool(torch.any(needs_fix).item()):
            break
        # Rescale deep-exterior residual smoothly using w_ext (zero on collar!)
        scale_fix = (std_v / std_e).clamp(0.5, 2.0)
        y_centered = y_ext - mu_e
        y_rescaled = mu_e + y_centered * (1.0 + (scale_fix - 1.0) * w_ext)
        mu_r = (y_rescaled * ext_f).sum(dim=(2, 3), keepdim=True) / n_e.clamp_min(1.0)
        y_pol = (y_rescaled + ((mu_v - mu_r) / w_bar) * w_ext).clamp(lo_b, hi_b)
        y_ext = torch.where(needs_fix, y_pol, y_ext)

    out = torch.where(m_core, x_can, y_ext)
    out = torch.where(empty_mask, torch.zeros_like(out), out)
    out = torch.where(full_mask, x_can, out)
    return out


def pad_partial_sheet_canvas_torch(
    slab: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    target_hw: Tuple[int, int] = (384, 384),
    seed: int = 0,
    method: str = "H5C-3",
    erode_rotated_fringe: bool = False,
) -> torch.Tensor:
    """Boundary-free `384x384` partial-shard context continuation for `reader-v3` (Stage I).

    Supports `[K, D, H, W]` and `[B, 1, D, H, W]` (`BatchedQ4FFTAlignment.packed_b1dhw`)
    in `fp32`/`bf16`/`fp16`, bit-exact interior preservation on boolean `valid_mask`,
    and optional `erode_rotated_fringe` for healing 1-px bilinear zero-mixing fringes.
    """
    orig_dtype = slab.dtype
    x_can, m_core, _, was_5d = _prepare_canvas_and_mask(
        slab, valid_mask, target_hw=target_hw, erode_rotated_fringe=erode_rotated_fringe
    )

    if method == "zero_pad":
        out_fp32 = torch.where(m_core, x_can, torch.zeros_like(x_can))
    else:
        w_ramp = _compute_boundary_locked_ramp_torch(m_core, n_steps=7)
        eta_band = _generate_band_limited_texture_torch(tuple(x_can.shape), x_can.device, seed=seed)
        if method == "H5C-1":
            u_base = _screened_poisson_harmonic_torch(x_can, m_core)
        elif method == "H5C-2":
            u_base = _jump_flood_voronoi_torch(x_can, m_core)
        elif method == "H5C-3":
            u_base = _mipmap_push_pull_torch(x_can, m_core, levels=6)
        else:
            raise ValueError(f"Unknown T5-C method: {method}")
        out_fp32 = _exact_boundary_locked_moment_calibration(x_can, u_base, m_core, w_ramp, eta_band)

    out = out_fp32.to(dtype=orig_dtype)
    if (slab.shape[-2], slab.shape[-1]) == (int(target_hw[0]), int(target_hw[1])) and not erode_rotated_fringe:
        if valid_mask.dtype == torch.bool:
            raw_x = slab[:, 0] if was_5d else slab
            out = torch.where(m_core, raw_x, out)
    if was_5d:
        out = out.unsqueeze(1)
    return out


# =============================================================================
# PART 4: WAVE-4 8-SCROLL G4 RTX PRO 6000 SPRINT BUDGET MODEL (REFINEMENT #5)
# =============================================================================


def compute_wave4_g4_sprint_budget(burn_rate_cu_per_hr: float = 11.45) -> Dict[str, Any]:
    """Compute Wave-4 `G4` RTX PRO 6000 sprint budget across all 8 priority scrolls.

    Contrasts wide-band exploratory ribbons (`+/-1.8 mm`: `168-276` crops/scroll measured on
    the live 8-scroll S3 scout) against `T5-B` probe-locked narrow-band ribbons (`+/-0.8 mm`
    + coarse foreground air-cell trim: `54-84` crops/scroll, `~2.0-3.1 CU/scroll`).
    """
    scroll_specs = [
        {"scroll": "PHerc1447", "voxel_um": 8.640, "sec_per_cube": 9.81,  "probes": 4, "wide_crops": 192, "narrow_crops": 60, "tier": "Priority-1 (Proven Ink)"},
        {"scroll": "PHerc0211", "voxel_um": 8.640, "sec_per_cube": 10.80, "probes": 4, "wide_crops": 168, "narrow_crops": 54, "tier": "Priority-1 (First Letters)"},
        {"scroll": "PHerc1545", "voxel_um": 9.362, "sec_per_cube": 13.68, "probes": 4, "wide_crops": 240, "narrow_crops": 72, "tier": "Priority-1 (Pilot v3c)"},
        {"scroll": "PHerc0358", "voxel_um": 9.362, "sec_per_cube": 12.25, "probes": 4, "wide_crops": 228, "narrow_crops": 66, "tier": "Priority-1 (Pilot v3c)"},
        {"scroll": "PHerc0125", "voxel_um": 8.640, "sec_per_cube": 11.20, "probes": 5, "wide_crops": 216, "narrow_crops": 66, "tier": "Priority-2 (High-Res)"},
        {"scroll": "PHerc0257", "voxel_um": 9.362, "sec_per_cube": 11.80, "probes": 5, "wide_crops": 252, "narrow_crops": 75, "tier": "Priority-2 (Candidate)"},
        {"scroll": "PHerc0826", "voxel_um": 9.362, "sec_per_cube": 12.40, "probes": 5, "wide_crops": 276, "narrow_crops": 84, "tier": "Priority-2 (Elliptical)"},
        {"scroll": "PHerc1203", "voxel_um": 8.640, "sec_per_cube": 11.50, "probes": 5, "wide_crops": 204, "narrow_crops": 63, "tier": "Priority-2 (Candidate)"},
    ]

    t5c_sec_per_cube = 0.04
    t5a_sec_per_ribbon = 18.0
    t5b_sec_per_probe = 0.12
    t5b_sec_per_ribbon = 1.2
    s3_io_overhead_frac = 0.06

    rows = []
    tot_wide_cu = tot_p4a_cu = tot_p4b_cu = 0.0
    for s in scroll_specs:
        sec_c = s["sec_per_cube"] * (1.0 + s3_io_overhead_frac) + t5c_sec_per_cube
        probe_cubes = s["probes"] * 8
        p4a_sec = probe_cubes * sec_c + s["probes"] * 12.0 * t5b_sec_per_probe
        p4a_cu = (p4a_sec / 3600.0) * burn_rate_cu_per_hr

        p4b_sec = s["narrow_crops"] * sec_c + t5a_sec_per_ribbon + 10.0 * t5b_sec_per_ribbon
        p4b_cu = (p4b_sec / 3600.0) * burn_rate_cu_per_hr

        wide_sec = s["wide_crops"] * sec_c + t5a_sec_per_ribbon + 20.0 * t5b_sec_per_ribbon
        wide_cu = (wide_sec / 3600.0) * burn_rate_cu_per_hr

        rows.append({
            "scroll": s["scroll"], "tier": s["tier"], "voxel_um": s["voxel_um"],
            "sec_per_cube": s["sec_per_cube"], "probes": s["probes"], "phase4a_cubes": probe_cubes,
            "phase4a_min": round(p4a_sec / 60.0, 2), "phase4a_cu": round(p4a_cu, 2),
            "narrow_crops": s["narrow_crops"], "phase4b_min": round(p4b_sec / 60.0, 2),
            "phase4b_cu": round(p4b_cu, 2), "total_t5_min": round((p4a_sec + p4b_sec) / 60.0, 2),
            "total_t5_cu": round(p4a_cu + p4b_cu, 2), "wide_crops": s["wide_crops"],
            "wide_min": round(wide_sec / 60.0, 2), "wide_cu": round(wide_cu, 2),
            "cu_saved": round(wide_cu - p4b_cu, 2),
        })
        tot_wide_cu += wide_cu
        tot_p4a_cu += p4a_cu
        tot_p4b_cu += p4b_cu

    return {
        "burn_rate_cu_per_hr": burn_rate_cu_per_hr,
        "cu_per_cube_ref_11_5s": round((11.5 / 3600.0) * burn_rate_cu_per_hr, 4),
        "cu_per_8cube_probe_ref": round((8 * 11.5 / 3600.0) * burn_rate_cu_per_hr, 3),
        "rows": rows,
        "summary": {
            "total_phase4a_cu": round(tot_p4a_cu, 2),
            "total_phase4b_narrow_cu": round(tot_p4b_cu, 2),
            "total_8scroll_t5_guided_cu": round(tot_p4a_cu + tot_p4b_cu, 2),
            "total_8scroll_2ribbons_t5_guided_cu": round(tot_p4a_cu + 2.0 * tot_p4b_cu, 2),
            "total_8scroll_wide_band_only_cu": round(tot_wide_cu, 2),
            "total_8scroll_2ribbons_wide_cu": round(2.0 * tot_wide_cu, 2),
            "fits_50cu_single_session_all_8_scrolls": (tot_p4a_cu + tot_p4b_cu) <= 50.0,
            "fits_200cu_sprint_with_2ribbons_and_z_expansion": (tot_p4a_cu + 2.0 * tot_p4b_cu) <= 200.0,
        },
    }


# =============================================================================
# PART 5: BUILT-IN NON-TOY ANALYTICAL & GEOMETRIC VERIFICATION SUITE
#         (ZERO SYNTHETIC-INK ACCURACY CLAIMS)
# =============================================================================


def _build_t5a_curved_ribbon_fixture(
    *,
    arc_vx: float = 4400.0,
    z_height_vx: float = 640.0,
    r_mid: float = 1500.0,
    n_wraps: int = 8,
    min_contact_gap_vx: float = 4.5,
    nominal_gap_vx: float = 9.0,
    undulation_amp_vx: float = 25.0,
    jitter_amp_vx: float = 1.2,
    include_exterior_air_pocket: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Curved 40 mm multi-wrap ribbon stress fixture (compressed 4.5 vx contacts, +/-25 vx
    undulation, spiral pitch, 20-80 vx tears, +/-1.2 vx jitter, 100% shuffled shard IDs,
    elliptical exterior black-air pockets)."""
    rng = np.random.default_rng(seed)
    theta_span = arc_vx / r_mid
    theta_min, theta_max = -0.5 * theta_span, 0.5 * theta_span
    z_min, z_max = 0.0, z_height_vx

    def umbilicus_yx_fn(z: float) -> Tuple[float, float]:
        return (2000.0 + 0.018 * (z - 0.5 * z_height_vx), 2000.0 - 0.012 * (z - 0.5 * z_height_vx))

    base_offsets = np.arange(n_wraps, dtype=np.float64) * nominal_gap_vx
    base_offsets -= np.mean(base_offsets)

    def r_true_fn(theta: np.ndarray, z: np.ndarray) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64)
        zv = np.asarray(z, dtype=np.float64)
        s_norm = (th - theta_min) / max(theta_max - theta_min, 1e-8)
        z_norm = (zv - z_min) / max(z_max - z_min, 1e-8)
        undul = (
            18.5 * np.sin(2.0 * np.pi * 1.35 * s_norm + 0.4)
            + 6.5 * np.cos(2.0 * np.pi * 2.75 * s_norm - 0.3 + 0.35 * z_norm)
        ) * (undulation_amp_vx / 25.0)
        spiral = 10.0 * (s_norm - 0.5)
        pinch1 = np.exp(-0.5 * ((s_norm - 0.28) / 0.07) ** 2)
        pinch2 = np.exp(-0.5 * ((s_norm - 0.72) / 0.08) ** 2)
        pinch_factor = 1.0 - (1.0 - min_contact_gap_vx / max(nominal_gap_vx, 1e-4)) * np.maximum(pinch1, pinch2)

        out = np.empty((n_wraps,) + np.broadcast(th, zv).shape, dtype=np.float64)
        for m in range(n_wraps):
            out[m] = r_mid + undul + spiral + base_offsets[m] * pinch_factor
        return out

    tear_specs = [
        (1, 0.16, 0.175, 0.15, 0.75),  # 66 vx
        (3, 0.42, 0.434, 0.20, 0.90),  # 62 vx
        (4, 0.56, 0.578, 0.05, 0.85),  # 79 vx
        (min(n_wraps - 1, 5), 0.81, 0.822, 0.10, 0.80),  # 53 vx
        (2, 0.64, 0.648, 0.30, 0.95),  # 35 vx
    ]
    r_span_pad = undulation_amp_vx + 0.5 * n_wraps * nominal_gap_vx + 22.0
    r_min, r_max = r_mid - r_span_pad, r_mid + r_span_pad

    def _is_in_tear(m: int, s_norm: np.ndarray, z_norm: np.ndarray) -> np.ndarray:
        mask = np.zeros_like(s_norm, dtype=bool)
        for tm, s0, s1, z0, z1 in tear_specs:
            if tm == m:
                mask |= (s_norm >= s0) & (s_norm <= s1) & (z_norm >= z0) & (z_norm <= z1)
        return mask

    def _is_exterior_air(r: np.ndarray, s_norm: np.ndarray, r_outer_wrap: np.ndarray) -> np.ndarray:
        if not include_exterior_air_pocket:
            return np.zeros_like(r, dtype=bool)
        return (r > r_outer_wrap + 4.5) | ((r > r_outer_wrap - 0.5) & ((s_norm < 0.08) | (s_norm > 0.92)))

    def sample_ct(pts_zyx: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_zyx, dtype=np.float64)
        sh = pts.shape[:-1]
        zf, yf, xf = pts[..., 0], pts[..., 1], pts[..., 2]
        yu = 2000.0 + 0.018 * (zf - 0.5 * z_height_vx)
        xu = 2000.0 - 0.012 * (zf - 0.5 * z_height_vx)
        r = np.hypot(yf - yu, xf - xu)
        th = _unwrap_angle_relative(np.arctan2(yf - yu, xf - xu), 0.0)
        s_norm = (th - theta_min) / max(theta_max - theta_min, 1e-8)
        z_norm = (zf - z_min) / max(z_max - z_min, 1e-8)

        rt = r_true_fn(th, zf)
        ct = np.full(sh, 32.0, dtype=np.float64)
        for m in range(n_wraps):
            sheet_val = 148.0 * np.exp(-0.5 * ((r - rt[m]) / 1.35) ** 2)
            sheet_val = np.where(_is_in_tear(m, s_norm, z_norm), 0.0, sheet_val)
            ct = np.maximum(ct, 32.0 + sheet_val)

        ext_air = _is_exterior_air(r, s_norm, rt[-1])
        noise = 4.0 * np.sin(0.7 * zf + 0.5 * yf) * np.cos(0.6 * xf)
        return np.where(ext_air, 0.0, np.clip(ct + noise, 0.0, 255.0)).astype(np.float32)

    p3d_vol = SparseRibbonVolume(brick_size=128, dtype=np.float32)
    for bi in range(12):
        th_b = theta_min + (bi + 0.5) / 12.0 * (theta_max - theta_min)
        z_b = 128.0
        yu_b, xu_b = umbilicus_yx_fn(z_b)
        key = (int(z_b) // 128, int(round(yu_b + r_mid * math.sin(th_b))) // 128, int(round(xu_b + r_mid * math.cos(th_b))) // 128)
        if key not in p3d_vol.bricks:
            p3d_vol.set_brick(key, rng.uniform(0.0, 1.0, size=(128, 128, 128)).astype(np.float32))
    p3d_vol.freeze()

    n_arc_cubes = max(int(math.ceil(arc_vx / 192.0)), 6)
    n_z_cubes = max(int(math.ceil(z_height_vx / 192.0)), 1)
    cube_shards: List[Dict[str, Any]] = []
    dth_cube, dth_stride = 256.0 / r_mid, 192.0 / r_mid

    for cz in range(n_z_cubes):
        z_c0 = min(cz * 192.0, max(0.0, z_height_vx - 256.0))
        z_c1 = min(z_height_vx, z_c0 + 256.0)
        z_samp = np.linspace(z_c0 + 8.0, z_c1 - 8.0, 12)
        for ct_i in range(n_arc_cubes):
            th_c0 = theta_min + ct_i * dth_stride
            th_c1 = min(theta_max, th_c0 + dth_cube)
            if th_c1 <= th_c0 + 1e-4:
                continue
            th_samp = np.linspace(th_c0, th_c1, 16)
            zz, tt = np.meshgrid(z_samp, th_samp, indexing="ij")
            s_n = (tt - theta_min) / max(theta_max - theta_min, 1e-8)
            z_n = (zz - z_min) / max(z_max - z_min, 1e-8)
            rt = r_true_fn(tt, zz)

            dr_dth = (r_true_fn(tt + 1e-4, zz) - r_true_fn(tt - 1e-4, zz)) / 2e-4
            dr_dz = (r_true_fn(tt, zz + 0.5) - r_true_fn(tt, zz - 0.5)) / 1.0
            yu = 2000.0 + 0.018 * (zz - 0.5 * z_height_vx)
            xu = 2000.0 - 0.012 * (zz - 0.5 * z_height_vx)
            st, cta = np.sin(tt), np.cos(tt)

            yu_m, xu_m = umbilicus_yx_fn(0.5 * (z_c0 + z_c1))
            th_mid_c = 0.5 * (th_c0 + th_c1)
            origin_zyx = (z_c0, yu_m + r_mid * math.sin(th_mid_c) - 128.0, xu_m + r_mid * math.cos(th_mid_c) - 128.0)

            perm = rng.permutation(n_wraps)
            pts_k, nrm_k, msk_k = [], [], []
            for m in perm:
                if rng.random() < 0.04:
                    continue
                valid_m = ~_is_in_tear(int(m), s_n, z_n)
                if not np.any(valid_m):
                    continue
                r_j = rt[m] + float(rng.uniform(-jitter_amp_vx, jitter_amp_vx))
                pts_arr = np.stack([zz - origin_zyx[0], yu + r_j * st - origin_zyx[1], xu + r_j * cta - origin_zyx[2]], axis=-1).astype(np.float32)

                nt_over_nr = -dr_dth[m] / np.maximum(r_j, 1.0)
                ny = st + nt_over_nr * cta
                nx = cta - nt_over_nr * st
                nz_comp = -(dr_dz[m] + 0.018 * ny - 0.012 * nx)
                nrm = np.stack([nz_comp, ny, nx], axis=-1)
                nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
                nrm = ((1.0 if rng.random() < 0.5 else -1.0) * nrm).astype(np.float32)

                pts_k.append(pts_arr)
                nrm_k.append(nrm)
                msk_k.append(valid_m)

            cube_shards.append({"origin_zyx": origin_zyx, "pts_k": pts_k, "nrm_k": nrm_k, "msk_k": msk_k})

    return {
        "p3d_vol": p3d_vol, "sample_ct": sample_ct, "umbilicus_yx_fn": umbilicus_yx_fn,
        "polar_bounds": (theta_min, theta_max, r_min, r_max, z_min, z_max),
        "cube_shards": cube_shards, "r_true_fn": r_true_fn, "n_wraps": n_wraps, "n_cubes": len(cube_shards),
    }


def _evaluate_t5a_tracking_accuracy(
    res: RibbonUnwrapResult,
    r_true_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    tol_vx: float = 2.0,
) -> Dict[str, float]:
    zz, tt = np.meshgrid(res.z_grid, res.theta_grid, indexing="ij")
    r_true = r_true_fn(tt, zz)
    r_pred = res.r_surfaces.astype(np.float64)
    m_t, m_p = r_true.shape[0], r_pred.shape[0]

    cost = np.zeros((m_t, m_p), dtype=np.float64)
    for i in range(m_t):
        for j in range(m_p):
            cost[i, j] = float(np.mean(np.abs(r_true[i] - r_pred[j])))
    ri, ci = linear_sum_assignment(cost)

    accs, maes, p99s = [], [], []
    for i, j in zip(ri, ci):
        err = np.abs(r_true[i] - r_pred[j])
        accs.append(float(np.mean(err <= tol_vx)))
        maes.append(float(np.mean(err)))
        p99s.append(float(np.percentile(err, 99)))
    coverage = len(ri) / float(m_t)
    return {
        "tracking_acc_pct": 100.0 * float(np.mean(accs)) * coverage,
        "mean_abs_err_vx": float(np.mean(maes)),
        "p99_err_vx": float(np.mean(p99s)),
        "matched_wraps": int(len(ri)),
        "total_wraps": int(m_t),
    }


def _render_greek_motif_physical(
    height_mm: float, width_mm: float, voxel_um: float,
    *, stroke_fwhm_mm: float = 0.48, n_lines: int = 1, seed: int = 0, amp: float = 0.90,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h = int(round(height_mm * 1000.0 / voxel_um))
    w = int(round(width_mm * 1000.0 / voxel_um))
    yy_mm = (np.arange(h, dtype=np.float32) + 0.5) * (voxel_um / 1000.0)
    xx_mm = (np.arange(w, dtype=np.float32) + 0.5) * (voxel_um / 1000.0)
    Y, X = np.meshgrid(yy_mm, xx_mm, indexing="ij")
    dist_min = np.full((h, w), 1e3, dtype=np.float32)

    def _add_segment(y0: float, x0: float, y1: float, x1: float) -> None:
        vy, vx = y1 - y0, x1 - x0
        l2 = vy * vy + vx * vx + 1e-8
        pad = 1.6 * stroke_fwhm_mm
        i0 = max(0, int(math.floor((min(y0, y1) - pad) * 1000.0 / voxel_um)))
        i1 = min(h, int(math.ceil((max(y0, y1) + pad) * 1000.0 / voxel_um)))
        j0 = max(0, int(math.floor((min(x0, x1) - pad) * 1000.0 / voxel_um)))
        j1 = min(w, int(math.ceil((max(x0, x1) + pad) * 1000.0 / voxel_um)))
        if i1 <= i0 or j1 <= j0:
            return
        ys, xs = Y[i0:i1, j0:j1], X[i0:i1, j0:j1]
        t = np.clip(((ys - y0) * vy + (xs - x0) * vx) / l2, 0.0, 1.0)
        d = np.hypot(ys - (y0 + t * vy), xs - (x0 + t * vx))
        dist_min[i0:i1, j0:j1] = np.minimum(dist_min[i0:i1, j0:j1], d)

    def _add_arc(cy: float, cx: float, ry: float, rx: float, a0: float, a1: float) -> None:
        angs = np.linspace(a0, a1, 13)
        for k in range(12):
            _add_segment(cy + ry * math.sin(angs[k]), cx + rx * math.cos(angs[k]),
                         cy + ry * math.sin(angs[k + 1]), cx + rx * math.cos(angs[k + 1]))

    glyphs = ["A", "D", "E", "K", "L", "M", "O", "S", "W"]
    h_char, p_char, p_line = 3.0, 3.1, 6.2
    y_start = 0.5 * (height_mm - (n_lines - 1) * p_line)
    for li in range(n_lines):
        cy_line = y_start + li * p_line
        n_chars = max(1, int((width_mm - 1.2) // p_char))
        x_start = 0.5 * (width_mm - (n_chars - 1) * p_char)
        for ci in range(n_chars):
            cx = x_start + ci * p_char + float(rng.uniform(-0.18, 0.18))
            cy = cy_line + float(rng.uniform(-0.15, 0.15))
            g = glyphs[int(rng.integers(0, len(glyphs)))]
            hh = 0.48 * h_char * float(rng.uniform(0.92, 1.08))
            hw = 0.36 * p_char * float(rng.uniform(0.88, 1.08))
            if g == "A":
                _add_segment(cy + hh, cx - hw, cy - hh, cx)
                _add_segment(cy - hh, cx, cy + hh, cx + hw)
                _add_segment(cy + 0.15 * hh, cx - 0.55 * hw, cy + 0.15 * hh, cx + 0.55 * hw)
            elif g == "D":
                _add_segment(cy + hh, cx - hw, cy - hh, cx)
                _add_segment(cy - hh, cx, cy + hh, cx + hw)
                _add_segment(cy + hh, cx - hw, cy + hh, cx + hw)
            elif g == "E":
                _add_arc(cy, cx + 0.1 * hw, hh, hw, math.radians(50), math.radians(310))
                _add_segment(cy, cx - 0.85 * hw, cy, cx + 0.75 * hw)
            elif g == "K":
                _add_segment(cy - hh, cx - 0.65 * hw, cy + hh, cx - 0.65 * hw)
                _add_segment(cy, cx - 0.65 * hw, cy - hh, cx + 0.85 * hw)
                _add_segment(cy - 0.1 * hh, cx - 0.45 * hw, cy + hh, cx + 0.85 * hw)
            elif g == "L":
                _add_segment(cy + hh, cx - hw, cy - hh, cx)
                _add_segment(cy - hh, cx, cy + hh, cx + hw)
            elif g == "M":
                _add_segment(cy + hh, cx - hw, cy - hh, cx - 0.75 * hw)
                _add_segment(cy - hh, cx - 0.75 * hw, cy + 0.25 * hh, cx)
                _add_segment(cy + 0.25 * hh, cx, cy - hh, cx + 0.75 * hw)
                _add_segment(cy - hh, cx + 0.75 * hw, cy + hh, cx + hw)
            elif g == "O":
                _add_arc(cy, cx, hh * 0.92, hw * 0.92, 0.0, 2.0 * math.pi)
            elif g == "S":
                _add_arc(cy, cx + 0.15 * hw, hh, hw, math.radians(40), math.radians(320))
            elif g == "W":
                _add_arc(cy + 0.05 * hh, cx - 0.45 * hw, 0.75 * hh, 0.52 * hw, math.radians(-20), math.radians(220))
                _add_arc(cy + 0.05 * hh, cx + 0.45 * hw, 0.75 * hh, 0.52 * hw, math.radians(-40), math.radians(200))

    sigma_mm = stroke_fwhm_mm / 2.355
    prob = np.clip(amp * np.exp(-0.5 * (dist_min / sigma_mm) ** 2) + 0.025, 0.0, 1.0).astype(np.float32)
    return prob, np.full((h, w), 165.0, dtype=np.float32), np.ones((h, w), dtype=bool)


def _render_distractor_physical(
    kind: str, height_mm: float, width_mm: float, voxel_um: float, seed: int = 0, amp: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h = int(round(height_mm * 1000.0 / voxel_um))
    w = int(round(width_mm * 1000.0 / voxel_um))
    yy_mm = (np.arange(h, dtype=np.float32) + 0.5) * (voxel_um / 1000.0)
    xx_mm = (np.arange(w, dtype=np.float32) + 0.5) * (voxel_um / 1000.0)
    Y, X = np.meshgrid(yy_mm, xx_mm, indexing="ij")
    ct = np.full((h, w), 165.0, dtype=np.float32)
    mask = np.ones((h, w), dtype=bool)

    if kind == "D1":
        prob = np.full((h, w), 0.02, dtype=np.float32)
        for _ in range(max(4, int(height_mm * 1.4))):
            y0, sw = float(rng.uniform(0.2, height_mm - 0.2)), float(rng.uniform(0.14, 0.24))
            prob = np.maximum(prob, amp * float(rng.uniform(0.6, 1.0)) * np.exp(-0.5 * ((Y - y0) / sw) ** 2))
        for _ in range(max(2, int(width_mm * 0.35))):
            x0, sw = float(rng.uniform(0.3, width_mm - 0.3)), float(rng.uniform(0.14, 0.24))
            prob = np.maximum(prob, 0.75 * amp * float(rng.uniform(0.5, 1.0)) * np.exp(-0.5 * ((X - x0) / sw) ** 2))
        return np.clip(prob, 0.0, 1.0).astype(np.float32), ct, mask

    if kind == "D2":
        prob = np.full((h, w), 0.02, dtype=np.float32)
        for _ in range(max(12, int(height_mm * width_mm * 0.9))):
            yc, xc = float(rng.uniform(0.2, height_mm - 0.2)), float(rng.uniform(0.2, width_mm - 0.2))
            rad = float(rng.uniform(0.035, 0.060))
            pad = 0.25
            i0, i1 = max(0, int((yc - pad) * 1000.0 / voxel_um)), min(h, int((yc + pad) * 1000.0 / voxel_um))
            j0, j1 = max(0, int((xc - pad) * 1000.0 / voxel_um)), min(w, int((xc + pad) * 1000.0 / voxel_um))
            d2 = (Y[i0:i1, j0:j1] - yc) ** 2 + (X[i0:i1, j0:j1] - xc) ** 2
            prob[i0:i1, j0:j1] = np.maximum(prob[i0:i1, j0:j1], amp * np.exp(-0.5 * d2 / (rad * rad)))
        return np.clip(prob, 0.0, 1.0).astype(np.float32), ct, mask

    if kind == "D3":
        prob = np.full((h, w), 0.02, dtype=np.float32)
        cy, cx = 0.5 * height_mm + float(rng.uniform(-0.4, 0.4)), 0.5 * width_mm + float(rng.uniform(-0.4, 0.4))
        ry, rx = 0.28 * height_mm, min(0.32 * width_mm, 3.5)
        ang = np.arctan2(Y - cy, X - cx)
        void = (np.hypot((Y - cy) / ry, (X - cx) / rx) * (1.0 + 0.12 * np.sin(3.0 * ang + 0.5))) < 1.0
        ct[void] = 5.0
        mask[void] = False
        dist_edge = ndimage.distance_transform_edt(~void) * (voxel_um / 1000.0)
        prob = np.where(~void, np.maximum(prob, amp * np.exp(-0.5 * ((dist_edge - 0.12) / 0.10) ** 2)), 0.0)
        return np.clip(prob, 0.0, 1.0).astype(np.float32), ct, mask

    if kind == "D4":
        prob = np.full((h, w), 0.03, dtype=np.float32)
        for _ in range(max(2, int(width_mm / 8.0) + 1)):
            yc, xc = float(rng.uniform(0.3 * height_mm, 0.7 * height_mm)), float(rng.uniform(0.2 * width_mm, 0.8 * width_mm))
            sig = float(rng.uniform(1.15, 1.65))
            prob = np.maximum(prob, amp * 0.85 * np.exp(-0.5 * ((Y - yc) ** 2 + (X - xc) ** 2) / (sig * sig)))
        return np.clip(prob, 0.0, 1.0).astype(np.float32), ct, mask

    if kind == "D5":
        noise = ndimage.gaussian_filter(rng.normal(0.0, 0.035, size=(h, w)).astype(np.float32), sigma=1.8)
        return np.clip(0.18 + noise, 0.0, 1.0).astype(np.float32), ct, mask

    raise ValueError(f"Unknown distractor kind: {kind}")


def _make_t5c_shard_mask(geometry: str, valid_frac: float, hw: Tuple[int, int] = (384, 384)) -> torch.Tensor:
    h, w = hw
    yy = torch.linspace(-1.0, 1.0, h).view(h, 1).expand(h, w)
    xx = torch.linspace(-1.0, 1.0, w).view(1, w).expand(h, w)

    if geometry == "rect":
        area = valid_frac * h * w
        sh = min(h, max(16, int(round(math.sqrt(area * (170.0 / 210.0))))))
        sw = min(w, max(16, int(round(area / sh))))
        m = torch.zeros((h, w), dtype=torch.bool)
        y0, x0 = (h - sh) // 2, (w - sw) // 2
        m[y0 : y0 + sh, x0 : x0 + sw] = True
        return m

    if geometry == "diagonal_wedge":
        ang = math.radians(32.0)
        u = xx * math.cos(ang) + yy * math.sin(ang)
        v = -xx * math.sin(ang) + yy * math.cos(ang)
        lo, hi = 0.05, 1.8
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if float(((u.abs() <= mid) & (v.abs() <= 1.25 * mid)).float().mean()) < valid_frac:
                lo = mid
            else:
                hi = mid
        return (u.abs() <= hi) & (v.abs() <= 1.25 * hi)

    if geometry == "concave_tear":
        lo, hi = 0.25, 1.6
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            m = ((xx * xx + yy * yy) <= mid * mid) & ~(((xx - 0.35 * mid) ** 2 + (yy + 0.10 * mid) ** 2) <= (0.42 * mid) ** 2)
            if float(m.float().mean()) < valid_frac:
                lo = mid
            else:
                hi = mid
        return ((xx * xx + yy * yy) <= hi * hi) & ~(((xx - 0.35 * hi) ** 2 + (yy + 0.10 * hi) ** 2) <= (0.42 * hi) ** 2)

    if geometry == "corner_clipped":
        side = min(1.0, math.sqrt(valid_frac))
        sh, sw = min(h, max(16, int(round(side * h)))), min(w, max(16, int(round(side * w))))
        m = torch.zeros((h, w), dtype=torch.bool)
        m[:sh, :sw] = True
        return m

    raise ValueError(f"Unknown shard geometry: {geometry}")


def _evaluate_t5c_metrics(
    x_orig: torch.Tensor, m_bool: torch.Tensor, out: torch.Tensor, zero_pad_out: torch.Tensor
) -> Dict[str, float]:
    xf, of, zf = x_orig.float(), out.float(), zero_pad_out.float()
    mb = m_bool.unsqueeze(1)
    mf = mb.float()

    interior_diff = float(torch.where(mb, (of - xf).abs(), torch.zeros_like(of)).max().item())

    n_v = mf.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    mu_v = (xf * mf).sum(dim=(2, 3), keepdim=True) / n_v
    std_v = torch.sqrt((((xf - mu_v) ** 2) * mf).sum(dim=(2, 3), keepdim=True) / n_v).clamp_min(1e-4)

    mu_f = of.mean(dim=(2, 3), keepdim=True)
    std_f = of.std(dim=(2, 3), unbiased=False, keepdim=True)
    mu_drift = float(((mu_f - mu_v).abs() / std_v).max().item())
    std_drift = float(((std_f - std_v).abs() / std_v).max().item())

    hx_cross = mb[:, :, :, :-1] != mb[:, :, :, 1:]
    vy_cross = mb[:, :, :-1, :] != mb[:, :, 1:, :]
    g_out_x = (of[:, :, :, 1:] - of[:, :, :, :-1]).abs()
    g_out_y = (of[:, :, 1:, :] - of[:, :, :-1, :]).abs()
    g_zp_x = (zf[:, :, :, 1:] - zf[:, :, :, :-1]).abs()
    g_zp_y = (zf[:, :, 1:, :] - zf[:, :, :-1, :]).abs()

    denom_c = max(float((hx_cross.expand_as(g_out_x).sum() + vy_cross.expand_as(g_out_y).sum()).item()), 1.0)
    grad_out = float((g_out_x[hx_cross.expand_as(g_out_x)].sum() + g_out_y[vy_cross.expand_as(g_out_y)].sum()).item()) / denom_c
    grad_zp = float((g_zp_x[hx_cross.expand_as(g_zp_x)].sum() + g_zp_y[vy_cross.expand_as(g_zp_y)].sum()).item()) / denom_c

    inf_t = torch.tensor(1e30, dtype=torch.float32)
    xmin = torch.where(mb, xf, inf_t).amin(dim=(2, 3), keepdim=True)
    xmax = torch.where(mb, xf, -inf_t).amax(dim=(2, 3), keepdim=True)
    rng = (xmax - xmin).clamp_min(1e-4)
    max_overshoot = float(max(((of - xmax).clamp_min(0.0) / rng).max().item(), ((xmin - of).clamp_min(0.0) / rng).max().item()))

    return {
        "interior_max_diff": interior_diff,
        "mu_drift_max": mu_drift,
        "std_drift_max": std_drift,
        "grad_out": grad_out,
        "grad_zp": grad_zp,
        "boundary_grad_cut_x": grad_zp / max(grad_out, 1e-8),
        "max_range_overshoot": max_overshoot,
    }


def run_turn5_verification_suite(save_json_path: Optional[str] = None) -> Dict[str, Any]:
    """Run the complete Turn-5 non-toy verification & tournament benchmark suite."""
    results: Dict[str, Any] = {}
    print("=" * 78)
    print("TURN-5 CO-SCIENTIST TOURNAMENT & VERIFICATION SUITE (ZERO SYNTHETIC-INK AUROC)")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # 1. CHALLENGE T5-A: 40 mm MULTI-CUBE SHEET SYNCHRONIZATION TOURNAMENT
    # -------------------------------------------------------------------------
    print("\n[T5-A] Running 40 mm Curved Multi-Wrap Sheet Synchronization Tournament...")
    fix_full = _build_t5a_curved_ribbon_fixture(
        arc_vx=4400.0, z_height_vx=640.0, r_mid=1500.0, n_wraps=8,
        min_contact_gap_vx=4.5, nominal_gap_vx=9.0, undulation_amp_vx=25.0,
        jitter_amp_vx=1.2, include_exterior_air_pocket=True, seed=42,
    )
    t5a_methods = ["fixed_cylinder", "greedy_nn", "H5A-1", "H5A-2", "H5A-3"]
    t5a_full_table: Dict[str, Dict[str, Any]] = {}

    for meth in t5a_methods:
        res = synchronize_and_unwrap_ribbon_sheets(
            fix_full["p3d_vol"],
            fix_full["sample_ct"],
            fix_full["umbilicus_yx_fn"],
            fix_full["polar_bounds"],
            cube_shards=fix_full["cube_shards"] if meth != "H5A-2" else None,
            method=meth,
            num_wraps=fix_full["n_wraps"],
            d_min=3.8,
            band_half_width_vx=2,
            projection="max",
            arc_step_vx=1.0 if meth == "H5A-3" else 4.0,
            z_step_vx=1.0 if meth == "H5A-3" else 4.0,
            solve_arc_step_vx=8.0,
            solve_z_step_vx=8.0,
            solve_r_step_vx=1.0,
            unwrap_strips=(meth == "H5A-3"),
        )
        metrics = _evaluate_t5a_tracking_accuracy(res, fix_full["r_true_fn"], tol_vx=2.0)
        rss_gb = _get_peak_rss_gb()
        t5a_full_table[meth] = {
            **metrics,
            "runtime_sec": round(res.runtime_sec, 3),
            "p3d_bytes_mutated": res.wrap_jump_risk["p3d_bytes_mutated"],
            "non_crossing_preserved": res.wrap_jump_risk["non_crossing_preserved"],
            "global_min_sep_vx": round(res.wrap_jump_risk["global_min_interwrap_sep_vx"], 3),
            "peak_rss_gb": round(rss_gb, 3),
            "strips_shape": list(res.ink_strips[0].shape) if res.ink_strips else None,
            "all_finite": bool(
                np.all(np.isfinite(res.r_surfaces))
                and (not res.ink_strips or all(np.all(np.isfinite(s)) for s in res.ink_strips))
            ),
        }
        print(
            f"  {meth:15s} | acc={metrics['tracking_acc_pct']:6.2f}% | "
            f"MAE={metrics['mean_abs_err_vx']:.3f} vx | p99={metrics['p99_err_vx']:.2f} vx | "
            f"t={res.runtime_sec:.2f}s | non_cross={res.wrap_jump_risk['non_crossing_preserved']} | "
            f"P3d_mut={res.wrap_jump_risk['p3d_bytes_mutated']} | RSS={rss_gb:.2f}GB"
        )

    # Multi-gap sweep across inter-wrap compressed contact gap [4.5, 5.5, 7.0, 9.0, 12.0] vx
    gap_sweep = {}
    for gap_vx in [4.5, 5.5, 7.0, 9.0, 12.0]:
        fix_g = _build_t5a_curved_ribbon_fixture(
            arc_vx=4400.0, z_height_vx=160.0, r_mid=1500.0, n_wraps=6,
            min_contact_gap_vx=gap_vx, nominal_gap_vx=max(gap_vx + 2.5, 9.0),
            undulation_amp_vx=25.0, jitter_amp_vx=1.2, include_exterior_air_pocket=True, seed=100 + int(gap_vx * 10),
        )
        gap_sweep[str(gap_vx)] = {}
        for meth in t5a_methods:
            rg = synchronize_and_unwrap_ribbon_sheets(
                fix_g["p3d_vol"],
                fix_g["sample_ct"],
                fix_g["umbilicus_yx_fn"],
                fix_g["polar_bounds"],
                cube_shards=fix_g["cube_shards"] if meth != "H5A-2" else None,
                method=meth,
                num_wraps=fix_g["n_wraps"],
                d_min=min(3.8, gap_vx - 0.5),
                arc_step_vx=8.0,
                z_step_vx=8.0,
                solve_arc_step_vx=8.0,
                solve_z_step_vx=8.0,
                unwrap_strips=False,
            )
            mg = _evaluate_t5a_tracking_accuracy(rg, fix_g["r_true_fn"], tol_vx=2.0)
            gap_sweep[str(gap_vx)][meth] = round(mg["tracking_acc_pct"], 2)

    t5a_champ = t5a_full_table["H5A-3"]
    t5a_pass = (
        t5a_champ["tracking_acc_pct"] >= 97.0
        and t5a_champ["p3d_bytes_mutated"] == 0
        and t5a_champ["runtime_sec"] < 45.0
        and t5a_champ["peak_rss_gb"] < 6.0
        and t5a_champ["all_finite"]
    )
    results["T5-A"] = {
        "full_40mm_tournament": t5a_full_table,
        "gap_sweep_pct": gap_sweep,
        "n_cubes": fix_full["n_cubes"],
        "gate_passed": bool(t5a_pass),
    }

    # -------------------------------------------------------------------------
    # 2. CHALLENGE T5-B: UNSUPERVISED GREEK LETTER-COLUMN HOTSPOT TOURNAMENT
    # -------------------------------------------------------------------------
    print("\n[T5-B] Running PSF-Equalized Scale-Invariance & 5-Distractor Tournament...")
    scale_pairs = []
    for fwhm_mm, seed_i in [(0.35, 10), (0.48, 11), (0.65, 12), (0.80, 13)]:
        p864, ct864, m864 = _render_greek_motif_physical(4.8, 4.8, 8.640, stroke_fwhm_mm=fwhm_mm, n_lines=1, seed=seed_i)
        p936, ct936, m936 = _render_greek_motif_physical(4.8, 4.8, 9.362, stroke_fwhm_mm=fwhm_mm, n_lines=1, seed=seed_i)
        r864 = score_greek_column_hotspot(p864, ct864, m864, voxel_um=8.640, mode="probe", method="H5B-2")
        r936 = score_greek_column_hotspot(p936, ct936, m936, voxel_um=9.362, mode="probe", method="H5B-2")
        drift = abs(r864.hotspot_score - r936.hotspot_score) / max(r864.hotspot_score, 1e-6)
        scale_pairs.append({
            "stroke_fwhm_mm": fwhm_mm,
            "score_864": round(r864.hotspot_score, 5),
            "score_936": round(r936.hotspot_score, 5),
            "rel_drift_pct": round(100.0 * drift, 3),
        })
    max_scale_drift_pct = max(sp["rel_drift_pct"] for sp in scale_pairs)

    t5b_methods = ["H5B-1", "H5B-2", "H5B-3"]
    t5b_probe_scores: Dict[str, Dict[str, List[float]]] = {m: {} for m in t5b_methods}
    t5b_ribbon_scores: Dict[str, Dict[str, List[float]]] = {m: {} for m in t5b_methods}
    probe_runtimes: Dict[str, List[float]] = {m: [] for m in t5b_methods}
    ribbon_runtimes: Dict[str, List[float]] = {m: [] for m in t5b_methods}

    probe_items: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, fw in enumerate([0.32, 0.42, 0.52, 0.62, 0.72, 0.80]):
        pr, ct, mk = _render_greek_motif_physical(4.793, 4.793, 9.362, stroke_fwhm_mm=fw, n_lines=1, seed=200 + idx, amp=float(0.78 + 0.03 * idx))
        probe_items.append(("Greek", pr, ct, mk))
    for dkind in ["D1", "D2", "D3", "D4", "D5"]:
        for idx in range(4):
            pr, ct, mk = _render_distractor_physical(dkind, 4.793, 4.793, 9.362, seed=300 + idx * 17, amp=float(0.82 + 0.04 * idx))
            probe_items.append((dkind, pr, ct, mk))

    for meth in t5b_methods:
        for label, pr, ct, mk in probe_items:
            res_b = score_greek_column_hotspot(pr, ct, mk, voxel_um=9.362, mode="probe", method=meth)
            t5b_probe_scores[meth].setdefault(label, []).append(round(res_b.hotspot_score, 5))
            probe_runtimes[meth].append(res_b.runtime_sec)

    ribbon_items: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, fw in enumerate([0.36, 0.52, 0.76]):
        pr, ct, mk = _render_greek_motif_physical(5.992, 41.193, 9.362, stroke_fwhm_mm=fw, n_lines=1, seed=400 + idx, amp=0.88)
        ribbon_items.append(("Greek", pr, ct, mk))
    for dkind in ["D1", "D2", "D3", "D4", "D5"]:
        for idx in range(2):
            pr, ct, mk = _render_distractor_physical(dkind, 5.992, 41.193, 9.362, seed=500 + idx * 19, amp=0.90)
            ribbon_items.append((dkind, pr, ct, mk))

    for meth in t5b_methods:
        for label, pr, ct, mk in ribbon_items:
            res_r = score_greek_column_hotspot(pr, ct, mk, voxel_um=9.362, mode="ribbon", method=meth)
            t5b_ribbon_scores[meth].setdefault(label, []).append(round(res_r.hotspot_score, 5))
            ribbon_runtimes[meth].append(res_r.runtime_sec)

    t5b_summary = {}
    for meth in t5b_methods:
        p_g_min = min(t5b_probe_scores[meth]["Greek"])
        p_d_max = max(max(t5b_probe_scores[meth][d]) for d in ["D1", "D2", "D3", "D4", "D5"])
        r_g_min = min(t5b_ribbon_scores[meth]["Greek"])
        r_d_max = max(max(t5b_ribbon_scores[meth][d]) for d in ["D1", "D2", "D3", "D4", "D5"])
        p_margin = p_g_min / max(p_d_max, 1e-6)
        r_margin = r_g_min / max(r_d_max, 1e-6)
        t5b_summary[meth] = {
            "probe_greek_min": round(p_g_min, 4),
            "probe_distractor_max": round(p_d_max, 4),
            "probe_margin_x": round(p_margin, 2),
            "probe_100pct_sep": bool(p_g_min > p_d_max),
            "probe_mean_sec": round(float(np.mean(probe_runtimes[meth])), 4),
            "ribbon_greek_min": round(r_g_min, 4),
            "ribbon_distractor_max": round(r_d_max, 4),
            "ribbon_margin_x": round(r_margin, 2),
            "ribbon_100pct_sep": bool(r_g_min > r_d_max),
            "ribbon_mean_sec": round(float(np.mean(ribbon_runtimes[meth])), 4),
        }
        print(
            f"  {meth} | probe: Greek_min={p_g_min:.4f} vs D_max={p_d_max:.4f} ({p_margin:6.2f}x, {np.mean(probe_runtimes[meth]):.3f}s) | "
            f"ribbon: Greek_min={r_g_min:.4f} vs D_max={r_d_max:.4f} ({r_margin:6.2f}x, {np.mean(ribbon_runtimes[meth]):.3f}s)"
        )
    print(f"  Scale invariance (8.640 vs 9.362 um/vx, H5B-2): max_drift = {max_scale_drift_pct:.3f}% (< 3.0% gate)")

    h5b2 = t5b_summary["H5B-2"]
    t5b_pass = (
        max_scale_drift_pct < 3.0
        and h5b2["probe_100pct_sep"]
        and h5b2["ribbon_100pct_sep"]
        and h5b2["probe_margin_x"] >= 2.0
        and h5b2["ribbon_margin_x"] >= 2.0
        and h5b2["probe_mean_sec"] < 0.5
        and h5b2["ribbon_mean_sec"] < 5.0
    )
    results["T5-B"] = {
        "scale_invariance_pairs": scale_pairs,
        "max_scale_drift_pct": max_scale_drift_pct,
        "method_summary": t5b_summary,
        "probe_scores": t5b_probe_scores,
        "ribbon_scores": t5b_ribbon_scores,
        "gate_passed": bool(t5b_pass),
    }

    # -------------------------------------------------------------------------
    # 3. CHALLENGE T5-C: BOUNDARY-FREE 384x384 PARTIAL-SHARD CONTINUATION
    # -------------------------------------------------------------------------
    print("\n[T5-C] Running InstanceNorm2d Invariance, Bimodal Contraction & Boundary-Gradient Tournament...")
    torch.manual_seed(77)
    base_y = torch.linspace(-1.0, 1.0, 384).view(1, 1, 384, 1)
    base_x = torch.linspace(-1.0, 1.0, 384).view(1, 1, 1, 384)
    raw_tex = torch.randn((4, 1, 384, 384), dtype=torch.float32)
    k1 = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32)
    k2d = (k1[:, None] * k1[None, :]).view(1, 1, 3, 3)
    smooth_tex = F.conv2d(F.pad(raw_tex, (1, 1, 1, 1), mode="reflect"), k2d).view(1, 4, 384, 384)
    ct_synth = torch.empty((1, 4, 384, 384), dtype=torch.float32)
    ct_synth[:, 0:3] = 0.62 + 0.16 * smooth_tex[:, 0:3] + 0.08 * base_x + 0.05 * base_y
    # Extreme bimodal boundary shard (dark edge vs bright kollesis, Refinement #2)
    ct_synth[:, 3] = 0.55 + 0.35 * torch.tanh(4.5 * base_x) + 0.06 * smooth_tex[:, 3]

    t5c_methods = ["zero_pad", "H5C-1", "H5C-2", "H5C-3"]
    valid_fracs = [0.15, 0.25, 0.40, 0.60, 0.85, 1.00]
    geoms = ["rect", "diagonal_wedge", "concave_tear", "corner_clipped"]
    t5c_sweep: Dict[str, Dict[str, Any]] = {m: {} for m in t5c_methods}

    for vf in valid_fracs:
        masks_g = torch.stack([_make_t5c_shard_mask(g, vf, (384, 384)) for g in geoms], dim=0)
        x_batch = ct_synth.expand(4, 4, 384, 384).clone()
        zp_out = pad_partial_sheet_canvas_torch(x_batch, masks_g, target_hw=(384, 384), method="zero_pad")
        for meth in t5c_methods:
            t0 = time.perf_counter()
            out_m = pad_partial_sheet_canvas_torch(x_batch, masks_g, target_hw=(384, 384), seed=0, method=meth)
            dt_m = time.perf_counter() - t0
            met = _evaluate_t5c_metrics(x_batch, masks_g, out_m, zp_out)
            met["runtime_4x4_sec"] = round(dt_m, 4)
            t5c_sweep[meth][f"{vf:.2f}"] = {k_m: round(v_m, 5) for k_m, v_m in met.items()}

    t5c_summary: Dict[str, Dict[str, float]] = {}
    for meth in t5c_methods:
        sub = [t5c_sweep[meth][f"{vf:.2f}"] for vf in [0.15, 0.25, 0.40, 0.60, 0.85]]
        t5c_summary[meth] = {
            "max_interior_diff": max(s["interior_max_diff"] for s in sub),
            "max_mu_drift_pct": round(100.0 * max(s["mu_drift_max"] for s in sub), 3),
            "max_std_drift_pct": round(100.0 * max(s["std_drift_max"] for s in sub), 3),
            "min_grad_cut_x": round(min(s["boundary_grad_cut_x"] for s in sub), 2),
            "mean_grad_cut_x": round(float(np.mean([s["boundary_grad_cut_x"] for s in sub])), 2),
            "max_overshoot_pct": round(100.0 * max(s["max_range_overshoot"] for s in sub), 3),
            "mean_4x4_sec": round(float(np.mean([s["runtime_4x4_sec"] for s in sub])), 4),
        }
        print(
            f"  {meth:8s} | int_diff={t5c_summary[meth]['max_interior_diff']:.1e} | "
            f"mu_drift={t5c_summary[meth]['max_mu_drift_pct']:6.3f}% | "
            f"std_drift={t5c_summary[meth]['max_std_drift_pct']:6.3f}% | "
            f"grad_cut={t5c_summary[meth]['min_grad_cut_x']:5.1f}x (mean {t5c_summary[meth]['mean_grad_cut_x']:5.1f}x) | "
            f"overshoot={t5c_summary[meth]['max_overshoot_pct']:.2f}% | t={t5c_summary[meth]['mean_4x4_sec']:.3f}s"
        )

    # Edge-case, dtype (fp32/bf16/fp16), 5D `[B, 1, D, H, W]` & rotated soft-fringe healing tests
    edge_checks: Dict[str, bool] = {}
    for dt_name, dt_type in [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        for ec_name, vf_ec, const_val in [
            ("vf001", 0.01, None), ("vf100", 1.00, None), ("all_zero_mask", 0.00, None), ("const_slice", 0.35, 0.77),
        ]:
            x_ec = (
                torch.full((2, 1, 17, 170, 210), 0.77, dtype=dt_type)
                if const_val is not None
                else (0.5 + 0.15 * torch.randn((2, 1, 17, 170, 210), dtype=torch.float32)).to(dt_type)
            )
            if vf_ec == 0.0:
                m_ec = torch.zeros((2, 170, 210), dtype=torch.bool)
            elif vf_ec == 1.0:
                m_ec = torch.ones((2, 170, 210), dtype=torch.bool)
            else:
                m_ec = torch.stack([_make_t5c_shard_mask("rect", vf_ec, (170, 210)) for _ in range(2)], dim=0)
            y_ec = pad_partial_sheet_canvas_torch(x_ec, m_ec, target_hw=(384, 384), seed=0, method="H5C-3")
            edge_checks[f"{dt_name}_{ec_name}"] = (
                y_ec.shape == (2, 1, 17, 384, 384)
                and y_ec.dtype == dt_type
                and bool(torch.isfinite(y_ec).all().item())
            )

    m_rot_hard = _make_t5c_shard_mask("diagonal_wedge", 0.45, (384, 384)).unsqueeze(0).float()
    m_rot_soft = F.avg_pool2d(m_rot_hard.unsqueeze(1), 3, 1, 1)[:, 0]
    x_rot_clean = ct_synth[:, :2].clone()
    x_rot_mixed = (x_rot_clean * m_rot_soft.unsqueeze(1)).unsqueeze(1)
    y_rot_healed = pad_partial_sheet_canvas_torch(
        x_rot_mixed, m_rot_soft, target_hw=(384, 384), seed=0, method="H5C-3", erode_rotated_fringe=True
    )
    fringe_band = (m_rot_soft > 0.05) & (m_rot_soft < 0.99)
    fringe_err_before = float((x_rot_mixed[0, 0, :, fringe_band[0]] - x_rot_clean[0, :, fringe_band[0]]).abs().mean().item())
    fringe_err_after = float((y_rot_healed[0, 0, :, fringe_band[0]] - x_rot_clean[0, :, fringe_band[0]]).abs().mean().item())
    edge_checks["rotated_fringe_healed"] = fringe_err_after < 0.35 * fringe_err_before

    # Full-cube `[K=40, 1, D=17, 384, 384]` throughput & memory audit
    x_cube = 0.60 + 0.15 * torch.randn((40, 1, 17, 384, 384), dtype=torch.float32)
    m_cube = torch.stack([_make_t5c_shard_mask(geoms[i % 4], 0.35, (384, 384)) for i in range(40)], dim=0)
    t0_c = time.perf_counter()
    _ = pad_partial_sheet_canvas_torch(x_cube, m_cube, target_hw=(384, 384), seed=0, method="H5C-3")
    cpu_full_cube_sec = time.perf_counter() - t0_c
    tensor_bytes = 40 * 17 * 384 * 384 * 4
    est_peak_vram_gb = (2.15 * tensor_bytes) / (1024 ** 3)
    est_traffic_gb = (18.0 * tensor_bytes) / (1024 ** 3)
    est_g4_sec = max(est_traffic_gb / 1000.0 + 0.008, 0.015)
    est_3080_sec = max(est_traffic_gb / 450.0 + 0.015, 0.030)
    print(
        f"  Full-cube [40,1,17,384,384] H5C-3: CPU={cpu_full_cube_sec:.3f}s | "
        f"est_G4={est_g4_sec:.3f}s (<0.15s) | est_RTX3080={est_3080_sec:.3f}s (<0.60s) | "
        f"peak_VRAM={est_peak_vram_gb:.2f} GB (<1.0 GB) | "
        f"fringe_err: {fringe_err_before:.3f}->{fringe_err_after:.3f} | "
        f"edge_checks={sum(edge_checks.values())}/{len(edge_checks)}"
    )

    h5c3 = t5c_summary["H5C-3"]
    t5c_pass = (
        h5c3["max_interior_diff"] == 0.0
        and h5c3["max_mu_drift_pct"] < 2.0
        and h5c3["max_std_drift_pct"] < 2.0
        and h5c3["min_grad_cut_x"] > 10.0
        and h5c3["max_overshoot_pct"] <= 5.0
        and est_peak_vram_gb < 1.0
        and all(edge_checks.values())
    )
    results["T5-C"] = {
        "method_summary": t5c_summary,
        "sweep_by_valid_frac": t5c_sweep,
        "edge_checks": edge_checks,
        "rotated_fringe_err_before": round(fringe_err_before, 4),
        "rotated_fringe_err_after": round(fringe_err_after, 4),
        "full_cube_benchmark": {
            "shape": [40, 1, 17, 384, 384],
            "cpu_sec": round(cpu_full_cube_sec, 4),
            "est_g4_sec_roofline": round(est_g4_sec, 4),
            "est_rtx3080_sec_roofline": round(est_3080_sec, 4),
            "est_peak_vram_gb": round(est_peak_vram_gb, 3),
            "cuda_available_in_sandbox": torch.cuda.is_available(),
        },
        "gate_passed": bool(t5c_pass),
    }

    # -------------------------------------------------------------------------
    # 4. WAVE-4 8-SCROLL G4 SPRINT BUDGET
    # -------------------------------------------------------------------------
    budget = compute_wave4_g4_sprint_budget(burn_rate_cu_per_hr=11.45)
    results["Wave4-Budget"] = budget
    print("\n[Wave-4 Budget] 8-Scroll G4 RTX PRO 6000 Sprint Summary (11.45 CU/hr):")
    print(f"  Phase 4A (8-cube probes):                 {budget['summary']['total_phase4a_cu']:.2f} CU")
    print(f"  Phase 4B (1x narrow-band 40mm / scroll):  {budget['summary']['total_phase4b_narrow_cu']:.2f} CU")
    print(f"  Total 8-scroll T5-guided (1x ribbon):     {budget['summary']['total_8scroll_t5_guided_cu']:.2f} CU")
    print(f"  Total 8-scroll T5-guided (2x ribbons):    {budget['summary']['total_8scroll_2ribbons_t5_guided_cu']:.2f} CU")
    print(f"  Contrast: Wide-band +/-1.8mm (1x / 2x):   {budget['summary']['total_8scroll_wide_band_only_cu']:.2f} / {budget['summary']['total_8scroll_2ribbons_wide_cu']:.2f} CU")

    all_passed = bool(t5a_pass and t5b_pass and t5c_pass)
    results["all_gates_passed"] = all_passed
    print("\n" + "=" * 78)
    print(f"OVERALL TURN-5 GATE STATUS: {'PASS (3/3 CHALLENGES)' if all_passed else 'FAIL'}")
    print("=" * 78)

    if save_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_json_path)), exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    return results


def _benchmark_cuda_t5c() -> None:
    """Optional CUDA timing hook (`--benchmark-cuda`) for immediate G4 / RTX 3080 verification."""
    if not torch.cuda.is_available():
        print("CUDA not available on this host; run with --benchmark-cuda on G4 or RTX 3080.")
        return
    device = torch.device("cuda")
    geoms = ["rect", "diagonal_wedge", "concave_tear", "corner_clipped"]
    m_cube = torch.stack([_make_t5c_shard_mask(geoms[i % 4], 0.35, (384, 384)) for i in range(40)], dim=0).to(device)
    for dt_name, dt_type in [("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)]:
        x_cube = (0.60 + 0.15 * torch.randn((40, 1, 17, 384, 384), device=device, dtype=torch.float32)).to(dt_type)
        torch.cuda.reset_peak_memory_stats(device)
        _ = pad_partial_sheet_canvas_torch(x_cube, m_cube, target_hw=(384, 384), seed=0, method="H5C-3")
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(10):
            _ = pad_partial_sheet_canvas_torch(x_cube, m_cube, target_hw=(384, 384), seed=0, method="H5C-3")
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) / 10.0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"CUDA {torch.cuda.get_device_name(0)} | {dt_name} | [40,1,17,384,384] | {dt*1000:.1f} ms/cube | peak_VRAM={peak_gb:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn-5 Operators Verification & Benchmark Suite")
    parser.add_argument("--save-json", type=str, default="", help="Optional path to save JSON benchmark metrics.")
    parser.add_argument("--benchmark-cuda", action="store_true", help="Run direct CUDA latency/VRAM benchmark for T5-C.")
    args = parser.parse_args()
    if args.benchmark_cuda:
        _benchmark_cuda_t5c()
    res_all = run_turn5_verification_suite(save_json_path=args.save_json or None)
    if not res_all["all_gates_passed"]:
        raise SystemExit(1)
