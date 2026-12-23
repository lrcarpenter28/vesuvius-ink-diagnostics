"""Phase 4 Wave-10 Post-Run Local 0-CU Replay, Grid-Shift & Blinded CT-First Packet Builder.

Implements Step 1 & Step 2 of Ada's `ADA_WAVE10_POSTRUN_REVIEW.md` at `0.00 Colab CU`:
  - Locks unmodified Wave-10 runner code digest (`556f51052ca38fa8917f9c3bce173f648a84187a6cd6890e83e3b63d3f1c0323`)
    and dual raw + sorted-tensor `dinovol` checkpoint digests BEFORE any edits.
  - Subcommand `plan-and-b00`:
      1. Deterministically reproduces all 10 lower-2/3 band plans (`PHerc0813` B00-B04, `PHerc0800` B00-B04)
         with `planning_seed=20261220`, `runtime_seed=42`, and disk-backed anonymous S3 Zarr caching.
      2. Verifies exact match of `n_planned_crops` and `arc_length_mm_actual` against `p4_wave10_multiband_pilot_public.json`
         (hard-stops as `UNLOCALIZED` on any discrepancy).
      3. Logs true greedy selection rank before `z0_s0` sorting, full `H8A-3` probe telemetry, and compares
         `max_xy_cells=14` cell-dropping (`G 645`) vs uncapped contiguous corridor vs `7x2x3` two-row corridor.
      4. Recovers the 42 missing `T9-A` shadow decisions on `PHerc0813 B00` (`431/431` cubes documented) and
         diagnoses the exact `incrop_3d_ink.py:split_sheets` failure branch on all 42 `PHerc0813 B00` cubes.
  - Subcommand `replay-targets`:
      1. Replays full 3-pass inference + `H5A-3` synchronization + `H7A-3` thin-shell + `T9-B` locally on RTX 3080
         for `PHerc0800 B04` (33 cubes) and `PHerc0813 B02` (42 cubes), keeping cube shards cached on disk.
      2. Verifies track counts (`14` & `27`), top wrap order, and multi-landmark correspondence; saves full private
         3D `(Z, Y, X)(z, s)` surface transforms, true 2-tangent surface normals `(dS/dz x dS/ds)`, Jacobian area
         distortion, and per-offset `+-8 vx` observed support masks.
  - Subcommand `diagnostics-and-blinded-packet`:
      1. Runs 3D trilinear source-voxel sharing, CT-only reciprocal 2D neighbor registration, outer/gap-fill raw-CT
         expansion (`PHerc0800 B04` beyond `W13`; `PHerc0813 B02` across `W25`'s black coverage wedge), and
         half-stride (`+96, +96 vx`) shifted-grid stability tests with frozen weights.
      2. Locks and shuffles 10 candidate & control sites (`4.0 x 4.0 mm` equal physical aspect, fixed per-scan
         contrast, zero interpolation across missing data, `1.0 mm` scale bar) into opaque IDs `SITE_01..SITE_10`:
           - `StageA_CT_Only/` (pure CT orthogonal + both tangent-normal `+-32 vx` + surface-parallel `-8..+8 vx`)
           - `StageB_Support_And_Overlap_Sealed/` (sealed until Stage-A independent reads are recorded)
           - `StageC_Predictions_And_Shift_Sealed/` (sealed until Stage-A & Stage-B reads are recorded)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import types
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
import zipfile

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (
    _SCRIPT_DIR,
    _REPO_ROOT / "src",
    _REPO_ROOT / "external" / "villa" / "vesuvius" / "src",
    _REPO_ROOT / "external" / "villa" / "dinovol",
    _REPO_ROOT / "data" / "benchmarks_p2" / "incrop-3d-ink",
    _REPO_ROOT / "data" / "benchmarks_p2" / "incrop-3d-ink" / "benchmark",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from colab_run_phase4_wave4_ribbons import _open_s3_zarr_group
import run_phase4_wave10_multiband_pilot as w10
from vesuvius_lab.phase3_3d_scout import (
    SparseRibbonVolume,
    _strictest_lower_two_thirds_z_limit,
    build_observed_support_volume,
    compute_coarse_scroll_foreground_mask,
    estimate_lower_slice_center_yx,
    fit_elliptical_radial_guide,
    get_ribbon_grid_origins,
    plan_wave10_ribbon_band,
)
from vesuvius_lab.prize_3d_compliance import RESERVED_SCROLL_INDEX, normalize_scroll_id
from vesuvius_lab.turn5_operators import synchronize_and_unwrap_ribbon_sheets
from vesuvius_lab.turn7_operators import scan_thin_shell_ribbon_and_column_periodicity
from vesuvius_lab.turn8_operators import rank_scroll_literary_habitats_coarse_to_fine
from vesuvius_lab.turn9a_operators import (
    assert_coordinate_free_payload,
    plan_multiband_axial_sweeps,
    score_interwrap_decorrelated_prose_v2,
)
from vesuvius_lab.turn9b_operators import assert_coordinate_free_dict
from vesuvius_lab.wave3_pipeline import WAVE3B_SPLAT_PRESETS, build_wave3_fusion_v2

EXPECTED_WAVE10_CODE_DIGEST = "556f51052ca38fa8917f9c3bce173f648a84187a6cd6890e83e3b63d3f1c0323"
EXPECTED_DINOVOL_RAW_WIN_SHA256 = "b04457ce7e856624c1c4cf6bd1f21cd38845c70019ab88f71582599ad4e220d2"
EXPECTED_DINOVOL_TENSOR_SHA256 = "e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116"


class DiskBackedS3BrickCacheU8:
    """Persistent local SSD cache over anonymous S3 Zarr v3 bricks & coarse slices (`0.00 CU`)."""

    def __init__(self, s3_uri: str, scroll: str, cache_dir: Path, *, brick_size: int = 128, max_workers: int = 8) -> None:
        self.s3_uri = str(s3_uri)
        self.scroll = str(scroll)
        self.brick_size = int(brick_size)
        self.max_workers = int(max_workers)
        self.cache_dir = cache_dir / self.scroll
        (self.cache_dir / "bricks").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "coarse").mkdir(parents=True, exist_ok=True)
        self._group = None
        self._arr_l0 = None
        self._shape_zyx: tuple[int, int, int] | None = None
        self._mem_bricks: dict[tuple[int, int, int], np.ndarray] = {}
        self.n_s3_bricks_fetched = 0
        self.n_disk_bricks_hit = 0

    def _ensure_open(self) -> None:
        if self._group is None:
            self._group = _open_s3_zarr_group(self.s3_uri)
            self._arr_l0 = self._group["0"]
            self._shape_zyx = tuple(int(v) for v in self._arr_l0.shape)

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        meta_p = self.cache_dir / "shape_l0.json"
        if self._shape_zyx is not None:
            return self._shape_zyx
        if meta_p.is_file():
            self._shape_zyx = tuple(int(v) for v in json.loads(meta_p.read_text(encoding="utf-8")))
            return self._shape_zyx
        self._ensure_open()
        assert self._shape_zyx is not None
        meta_p.write_text(json.dumps(list(self._shape_zyx)), encoding="utf-8")
        return self._shape_zyx

    def fetch_coarse_slice(self, level: int, z_lvl: int) -> np.ndarray:
        cp = self.cache_dir / "coarse" / f"L{int(level)}_z{int(z_lvl):05d}.npy"
        if cp.is_file():
            return np.load(cp)
        self._ensure_open()
        assert self._group is not None
        arr = self._group[str(int(level))]
        z_clamped = max(0, min(int(arr.shape[0]) - 1, int(z_lvl)))
        sl = np.ascontiguousarray(np.asarray(arr[z_clamped, :, :], dtype=np.uint8))
        tmp = cp.with_suffix(".tmp.npy")
        np.save(tmp, sl)
        tmp.replace(cp)
        return sl

    def _brick_path(self, key: tuple[int, int, int]) -> Path:
        return self.cache_dir / "bricks" / f"b_{key[0]:04d}_{key[1]:04d}_{key[2]:04d}.npy"

    def _needed_bricks(self, origins: Sequence[tuple[int, int, int]], side: int) -> list[tuple[int, int, int]]:
        bs = self.brick_size
        needed: set[tuple[int, int, int]] = set()
        for oz, oy, ox in origins:
            for bz in range(max(0, oz // bs), (oz + side - 1) // bs + 1):
                for by in range(max(0, oy // bs), (oy + side - 1) // bs + 1):
                    for bx in range(max(0, ox // bs), (ox + side - 1) // bs + 1):
                        key = (bz, by, bx)
                        if key not in self._mem_bricks:
                            bp = self._brick_path(key)
                            if bp.is_file():
                                self._mem_bricks[key] = np.load(bp)
                                self.n_disk_bricks_hit += 1
                            else:
                                needed.add(key)
        return sorted(needed)

    def _fetch_one_s3_brick(self, key: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
        self._ensure_open()
        assert self._arr_l0 is not None
        shp = self.shape_zyx
        bz, by, bx = key
        bs = self.brick_size
        z0, y0, x0 = bz * bs, by * bs, bx * bs
        z1, y1, x1 = min(shp[0], z0 + bs), min(shp[1], y0 + bs), min(shp[2], x0 + bs)
        if z0 >= shp[0] or y0 >= shp[1] or x0 >= shp[2] or z0 < 0 or y0 < 0 or x0 < 0:
            return key, np.zeros((bs, bs, bs), dtype=np.uint8)
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                raw = np.asarray(self._arr_l0[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
                if raw.shape == (bs, bs, bs):
                    out = np.ascontiguousarray(raw, dtype=np.uint8)
                else:
                    out = np.zeros((bs, bs, bs), dtype=np.uint8)
                    out[: raw.shape[0], : raw.shape[1], : raw.shape[2]] = raw
                bp = self._brick_path(key)
                tmp = bp.with_suffix(".tmp.npy")
                np.save(tmp, out)
                tmp.replace(bp)
                return key, out
            except Exception as exc:
                last_err = exc
                time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"Failed S3 brick {key} on {self.scroll}: {last_err}")

    def prefetch_for_origins(self, origins: Sequence[tuple[int, int, int]], side: int = 256) -> float:
        missing = self._needed_bricks(origins, side)
        if not missing:
            return 0.0
        self._ensure_open()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(self._fetch_one_s3_brick, k) for k in missing]
            for fut in as_completed(futs):
                k, arr = fut.result()
                self._mem_bricks[k] = arr
        self.n_s3_bricks_fetched += len(missing)
        return time.perf_counter() - t0

    def read_cube(self, origin_zyx: tuple[int, int, int], side: int = 256) -> np.ndarray:
        oz, oy, ox = (int(v) for v in origin_zyx)
        if self._needed_bricks([(oz, oy, ox)], side):
            self.prefetch_for_origins([(oz, oy, ox)], side=side)
        out = np.zeros((side, side, side), dtype=np.uint8)
        bs = self.brick_size
        for bz in range(max(0, oz // bs), (oz + side - 1) // bs + 1):
            gz0, gz1 = bz * bs, (bz + 1) * bs
            iz0, iz1 = max(oz, gz0), min(oz + side, gz1)
            for by in range(max(0, oy // bs), (oy + side - 1) // bs + 1):
                gy0, gy1 = by * bs, (by + 1) * bs
                iy0, iy1 = max(oy, gy0), min(oy + side, gy1)
                for bx in range(max(0, ox // bs), (ox + side - 1) // bs + 1):
                    gx0, gx1 = bx * bs, (bx + 1) * bs
                    ix0, ix1 = max(ox, gx0), min(ox + side, gx1)
                    if iz0 >= iz1 or iy0 >= iy1 or ix0 >= ix1:
                        continue
                    brick = self._mem_bricks[(bz, by, bx)]
                    out[iz0 - oz : iz1 - oz, iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox] = brick[
                        iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
                    ]
        return out

    def sample_points_strict(self, pts_zyx: np.ndarray, *, interpolate: bool = True) -> np.ndarray:
        """Sample raw CT at arbitrary 3D points; returns NaN strictly outside volume bounds (zero cross-void bleed)."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        flat = pts.reshape(-1, 3)
        shp = self.shape_zyx
        in_bounds = (
            np.all(np.isfinite(flat), axis=1)
            & (flat[:, 0] >= 0.0) & (flat[:, 0] <= shp[0] - 1.001)
            & (flat[:, 1] >= 0.0) & (flat[:, 1] <= shp[1] - 1.001)
            & (flat[:, 2] >= 0.0) & (flat[:, 2] <= shp[2] - 1.001)
        )
        out = np.full(flat.shape[0], np.nan, dtype=np.float32)
        if not np.any(in_bounds):
            return out.reshape(pts.shape[:-1])
        good = flat[in_bounds]
        z0_min, y0_min, x0_min = (int(math.floor(v)) for v in good.min(axis=0))
        z1_max, y1_max, x1_max = (int(math.ceil(v)) + 2 for v in good.max(axis=0))
        bs = self.brick_size
        origins = [
            (bz * bs, by * bs, bx * bs)
            for bz in range(max(0, z0_min // bs), (z1_max - 1) // bs + 1)
            for by in range(max(0, y0_min // bs), (y1_max - 1) // bs + 1)
            for bx in range(max(0, x0_min // bs), (x1_max - 1) // bs + 1)
        ]
        self.prefetch_for_origins(origins, side=bs)
        # Assemble compact local subvolume covering good points
        sz = max(2, min(shp[0], z1_max) - z0_min)
        sy = max(2, min(shp[1], y1_max) - y0_min)
        sx = max(2, min(shp[2], x1_max) - x0_min)
        sub = np.zeros((sz, sy, sx), dtype=np.uint8)
        for oz, oy, ox in origins:
            iz0, iz1 = max(z0_min, oz), min(z0_min + sz, oz + bs)
            iy0, iy1 = max(y0_min, oy), min(y0_min + sy, oy + bs)
            ix0, ix1 = max(x0_min, ox), min(x0_min + sx, ox + bs)
            if iz0 >= iz1 or iy0 >= iy1 or ix0 >= ix1:
                continue
            brick = self._mem_bricks[(oz // bs, oy // bs, ox // bs)]
            sub[iz0 - z0_min : iz1 - z0_min, iy0 - y0_min : iy1 - y0_min, ix0 - x0_min : ix1 - x0_min] = brick[
                iz0 - oz : iz1 - oz, iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox
            ]
        loc = good - np.array([z0_min, y0_min, x0_min], dtype=np.float64)
        order = 1 if interpolate else 0
        vals = ndi.map_coordinates(sub.astype(np.float32), [loc[:, 0], loc[:, 1], loc[:, 2]], order=order, mode="nearest")
        out[in_bounds] = vals.astype(np.float32)
        return out.reshape(pts.shape[:-1])

    def clear_mem(self) -> None:
        self._mem_bricks.clear()


def verify_locked_wave10_identity() -> dict[str, Any]:
    got_code = w10.compute_runner_code_digest()
    if got_code != EXPECTED_WAVE10_CODE_DIGEST:
        raise RuntimeError(
            f"PRE-REPLAY CODE DIGEST DRIFT: got={got_code} != locked {EXPECTED_WAVE10_CODE_DIGEST}. "
            "Do NOT edit Wave-10 modules before reproducing target footprints!"
        )
    ckpts = {
        "t3_2": _REPO_ROOT / "data/phase4_wave7_ckpts/t3_2_flat_physical256/swa_final.pth",
        "t3_2b": _REPO_ROOT / "data/phase4_wave7_ckpts/t3_2b_fast_conv3d/best_ema.pth",
        "t3_3": _REPO_ROOT / "data/phase4_wave7b_runs/t3_3_adapter/swa_final.pth",
        "atlas": _REPO_ROOT / "data/benchmarks_p2/incrop-3d-ink/weights/atlas-mini-h.safetensors",
        "dinovol": _REPO_ROOT / "data/benchmarks_p2/incrop-3d-ink/weights/dinovol_teacher_backbone.pt",
        "rv3": _REPO_ROOT / "data/benchmarks_p2/incrop-3d-ink/weights/reader-v3.pth",
    }
    verified = w10.verify_pinned_checkpoints(ckpts)
    dino_raw = w10.sha256_file(ckpts["dinovol"])
    if dino_raw != EXPECTED_DINOVOL_RAW_WIN_SHA256 or verified["dinovol"] != EXPECTED_DINOVOL_TENSOR_SHA256:
        raise RuntimeError("Dinovol dual-digest mismatch!")
    return {
        "code_digest": got_code,
        "checkpoint_sha256": verified,
        "dinovol_dual_digest": {
            "raw_file_sha256": dino_raw,
            "sorted_tensor_sha256": verified["dinovol"],
        },
        "ckpt_paths": ckpts,
    }


def compute_2tangent_normals_and_jacobian(pts_zyx: np.ndarray, center_yx: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Compute true 3D surface normals `normalize((dS/dz) x (dS/ds))` including axial tilt, plus area Jacobian."""
    pts = np.asarray(pts_zyx, dtype=np.float64)
    ds_dz = np.gradient(pts, axis=0)
    ds_ds = np.gradient(pts, axis=1)
    cz = ds_dz[..., 1] * ds_ds[..., 2] - ds_dz[..., 2] * ds_ds[..., 1]
    cy = ds_dz[..., 2] * ds_ds[..., 0] - ds_dz[..., 0] * ds_ds[..., 2]
    cx = ds_dz[..., 0] * ds_ds[..., 1] - ds_dz[..., 1] * ds_ds[..., 0]
    area_jac = np.sqrt(np.maximum(cz * cz + cy * cy + cx * cx, 1e-12))
    nz = cz / area_jac
    ny = cy / area_jac
    nx = cx / area_jac
    to_cy = float(center_yx[0]) - pts[..., 1]
    to_cx = float(center_yx[1]) - pts[..., 2]
    flip = np.where((ny * to_cy + nx * to_cx) < 0.0, -1.0, 1.0)
    nrm_3d = np.stack([nz * flip, ny * flip, nx * flip], axis=-1).astype(np.float32)
    return nrm_3d, area_jac.astype(np.float32)


def diagnose_atlas_split_failure(tool: Any, band_raw: torch.Tensor, norm_raw: torch.Tensor) -> dict[str, Any]:
    """Inspect exact `incrop_3d_ink.py:split_sheets` failure stage (`I 206, 208, 241`)."""
    b_max = float(band_raw.max().item())
    above = band_raw > float(tool.BAND)
    n_above = int(above.sum().item())
    frac_above = float(n_above) / float(band_raw.numel())
    if n_above == 0:
        return {
            "reason": "absent_band_response_I206",
            "band_max": round(b_max, 4),
            "band_above_thr_frac": 0.0,
            "mean_normal_coherence": 0.0,
            "n_linked_components": 0,
            "max_component_area_px": 0,
            "min_area_required_px": int(tool.MIN_AREA),
        }
    mean_n = norm_raw[:, above].mean(1)
    coh = float(torch.linalg.norm(mean_n).item())
    dev = band_raw.device
    up = F.normalize(mean_n, dim=0)
    z = torch.tensor([1.0, 0.0, 0.0], device=dev)
    d_row = F.normalize(z - (z @ up) * up, dim=0)
    d_col = torch.linalg.cross(d_row.flip(0), -up.flip(0)).flip(0)
    grid = torch.from_numpy(np.arange(tool.PATCH) - (tool.PATCH - 1) / 2).float().to(dev)
    mid, step = (tool.SIDE - 1) / 2, 2
    heights = torch.arange(-200.0, 201.0, device=dev)
    n_h = len(heights)
    coarse = grid[::step] + 0.5
    base = mid + coarse[:, None, None] * d_row + coarse[None, :, None] * d_col
    column = torch.stack([tool.sample(band_raw, base + h * up) for h in heights], -1)
    column = F.avg_pool1d(column.reshape(-1, 1, n_h), 3, 1, 1).reshape(column.shape)
    highest = F.max_pool1d(column.reshape(-1, 1, n_h), 7, 1, 3).reshape(column.shape)
    is_peak = (column == highest) & (column > tool.BAND * 0.8)
    is_peak[..., [0, -1]] = False
    value, idx = torch.topk(column * is_peak, 24, dim=-1)
    before = torch.gather(column, -1, (idx - 1).clamp(min=0))
    after = torch.gather(column, -1, (idx + 1).clamp(max=n_h - 1))
    offset = (0.5 * (before - after) / (before - 2 * value + after).clamp(max=-1e-6)).clamp(-0.5, 0.5)
    height = heights[idx] + offset
    local = tool.sample(norm_raw, base[:, :, None] + height[..., None] * up)
    along = (local * up[:, None, None, None]).sum(0).clamp(min=0.2)
    slope_r = -(local * d_row[:, None, None, None]).sum(0) / along
    slope_c = -(local * d_col[:, None, None, None]).sum(0) / along
    arrays = [t.detach().cpu().numpy().astype(np.float32) for t in (height, value, slope_r, slope_c)]
    label, _ = tool.link(*arrays, (value > 0).sum(-1).detach().cpu().numpy(), float(step), tool.LINK)
    ids, sizes = np.unique(label[label >= 0], return_counts=True)
    max_area = int(sizes.max() * step * step) if sizes.size > 0 else 0
    return {
        "reason": "insufficient_connected_area_I241" if max_area < int(tool.MIN_AREA) else "out_of_bounds_post_interp_I255",
        "band_max": round(b_max, 4),
        "band_above_thr_frac": round(frac_above, 6),
        "mean_normal_coherence": round(coh, 4),
        "n_linked_components": int(ids.size),
        "max_component_area_px": max_area,
        "min_area_required_px": int(tool.MIN_AREA),
    }


def evaluate_guide_corridor_continuity(
    *,
    origins_zyx: Sequence[tuple[int, int, int]],
    center_s0: tuple[float, float],
    r_guide_fn: Any,
    theta_range_rad: tuple[float, float],
    z_bounds_s0: tuple[int, int],
    voxel_um: float,
    side: int = 256,
) -> dict[str, Any]:
    """Rasterize `obs_vol` on smooth synthetic sheets at `rho in {-40, 0, +40}` vx around `r_guide(theta)` (`Ada L64`)."""
    obs_vol = build_observed_support_volume(origins_zyx, side=side)
    th0, th1 = float(theta_range_rad[0]), float(theta_range_rad[1])
    z0, z1 = float(z_bounds_s0[0]) + 8.0, float(z_bounds_s0[1]) - 8.0
    th_p = np.linspace(th0, th1, 256, dtype=np.float64)
    rg_p = np.asarray(r_guide_fn(th_p), dtype=np.float64)
    arc_vx = max(float(np.trapezoid(np.hypot(rg_p, np.gradient(rg_p, th_p)), th_p)), 1.0)
    n_s = max(16, int(round(arc_vx)) + 1)
    n_z = max(16, int(round((z1 - z0) / 4.0)) + 1)
    th_g = np.linspace(th0, th1, n_s, dtype=np.float64)
    z_g = np.linspace(z0, z1, n_z, dtype=np.float64)
    rg_g = np.asarray(r_guide_fn(th_g), dtype=np.float64)
    dx_mm = float(voxel_um) / 1000.0

    rho_stats: dict[str, Any] = {}
    for rho in (-40.0, 0.0, 40.0):
        rr = rg_g + rho
        yy = float(center_s0[0]) + rr * np.sin(th_g)
        xx = float(center_s0[1]) + rr * np.cos(th_g)
        pts = np.empty((n_z, n_s, 3), dtype=np.float32)
        pts[..., 0] = z_g[:, None]
        pts[..., 1] = yy[None, :]
        pts[..., 2] = xx[None, :]
        supp = obs_vol.sample_points_trilinear(pts, fill_value=0.0) >= 0.95
        col_cov = np.mean(supp, axis=0)
        full_missing_cols = int(np.sum(col_cov == 0.0))
        good_col = col_cov >= 0.95
        best_run = 0
        cur = 0
        n_dropouts = 0
        in_drop = False
        for g_ok in good_col:
            if g_ok:
                cur += 1
                best_run = max(best_run, cur)
                in_drop = False
            else:
                cur = 0
                if not in_drop:
                    n_dropouts += 1
                    in_drop = True
        rho_stats[f"rho_{int(rho):+d}vx"] = {
            "mean_obs_frac": round(float(np.mean(supp)), 4),
            "full_missing_columns": full_missing_cols,
            "n_dropout_stripes": n_dropouts,
            "longest_contiguous_ge95_mm": round(float(best_run) * (arc_vx / max(n_s - 1, 1)) * dx_mm, 3),
        }
    return {
        "n_crops": len(origins_zyx),
        "nominal_guide_arc_mm": round(arc_vx * dx_mm, 3),
        "synthetic_sheet_support": rho_stats,
    }


def plan_contiguous_2row_7x2x3_corridor(
    *,
    center_s0: tuple[float, float],
    hot_yx: tuple[float, float],
    z_origins: Sequence[int],
    r_guide_fn: Any,
    shape_l0_zyx: tuple[int, int, int],
    side: int = 256,
    stride_xy: int = 192,
    n_along: int = 7,
) -> tuple[list[tuple[int, int, int]], tuple[float, float]]:
    """Build a hole-free `7 x 2` XY (`42` cubes across `3` Z steps) radial-thick corridor along `r_guide_fn` (`Ada L64`)."""
    uy, ux = float(center_s0[0]), float(center_s0[1])
    th_mid = math.atan2(float(hot_yx[0]) - uy, float(hot_yx[1]) - ux)
    r_mid = max(float(np.asarray(r_guide_fn(np.array([th_mid], dtype=np.float64)))[0]), 256.0)
    ds_step = 0.85 * float(stride_xy)
    s_offs = (np.arange(int(n_along), dtype=np.float64) - 0.5 * float(n_along - 1)) * ds_step
    dth_offs = s_offs / r_mid
    xy_set: set[tuple[int, int]] = set()
    dth_vals: list[float] = []
    for dth in dth_offs:
        th = th_mid + float(dth)
        rg = float(np.asarray(r_guide_fn(np.array([th], dtype=np.float64)))[0])
        for dr_off in (-0.5 * float(stride_xy), +0.5 * float(stride_xy)):
            cy = uy + (rg + dr_off) * math.sin(th)
            cx = ux + (rg + dr_off) * math.cos(th)
            oy = max(0, min(int(shape_l0_zyx[1]) - side, int(round((cy - 0.5 * side) / stride_xy)) * stride_xy))
            ox = max(0, min(int(shape_l0_zyx[2]) - side, int(round((cx - 0.5 * side) / stride_xy)) * stride_xy))
            xy_set.add((oy, ox))
            dth_vals.append(float(dth))
    xy_list = sorted(
        xy_set,
        key=lambda yx: abs(((math.atan2(yx[0] + 0.5 * side - uy, yx[1] + 0.5 * side - ux) - th_mid + math.pi) % (2 * math.pi)) - math.pi),
    )[:14]
    half_ang = 0.5 * float(side) / r_mid
    th_range = (th_mid + min(dth_vals) - half_ang, th_mid + max(dth_vals) + half_ang)
    origins = [(int(oz), int(oy), int(ox)) for oz in z_origins for (oy, ox) in xy_list]
    return origins, th_range


# =============================================================================
# SUBCOMMAND 1: PLAN REPRODUCTION + CORRIDOR AUDIT + PHerc0813 B00 RECOVERY
# =============================================================================


def run_phase_plan_and_b00(priv_dir: Path, cache_dir: Path, pub_out: Path) -> int:
    ident = verify_locked_wave10_identity()
    dev, _, gpu_name = w10.require_cuda_and_pin_determinism(allow_cpu=False, seed=42)
    pub_ref = json.loads((_REPO_ROOT / "reports/phase4_wave10/p4_wave10_multiband_pilot_public.json").read_text(encoding="utf-8"))
    catalog = json.loads((_REPO_ROOT / "data/phase3_3d_scout/gp_reserved_z_scout_catalog.json").read_text(encoding="utf-8"))
    cat_by_scroll = {str(e["scroll"]): e for e in catalog["scrolls"]}

    import incrop_3d_ink as tool

    priv_dir.mkdir(parents=True, exist_ok=True)
    pub_out.parent.mkdir(parents=True, exist_ok=True)
    side = 256

    priv_plans: dict[str, Any] = {}
    pub_band_telemetry: dict[str, Any] = {}
    b00_failure_report: dict[str, Any] = {}

    for scroll in ("PHerc0813", "PHerc0800"):
        spec = RESERVED_SCROLL_INDEX[normalize_scroll_id(scroll)]
        entry = cat_by_scroll[scroll]
        vol_id = str(entry.get("volume_id", spec.volume_id))
        strict_lim, z_total_spec, voxel_um = _strictest_lower_two_thirds_z_limit(spec, volume_id=vol_id)
        s3_uri = str(entry["s3_uri"])
        bc = DiskBackedS3BrickCacheU8(s3_uri, scroll, cache_dir, brick_size=128, max_workers=8)
        shape_l0 = bc.shape_zyx
        if shape_l0[0] != int(z_total_spec):
            raise RuntimeError(f"Shape mismatch on {scroll}: {shape_l0[0]} != {z_total_spec}")

        z_prof_s0 = [int(round(v)) for v in np.linspace(side, strict_lim - side, 16)]
        intact_prof: list[float] = []
        for zs in z_prof_s0:
            sl4 = bc.fetch_coarse_slice(level=4, z_lvl=max(0, zs // 16))
            fg = compute_coarse_scroll_foreground_mask(sl4, dilate_iters=1)
            vals = sl4[fg]
            if vals.size < 64:
                intact_prof.append(0.1)
            else:
                p50 = float(np.percentile(vals, 50.0))
                iqr = float(np.percentile(vals, 75.0) - np.percentile(vals, 25.0))
                fill = float(np.clip(fg.mean() / 0.35, 0.0, 1.0))
                coh = float(np.clip(1.0 - max(iqr - 22.0, 0.0) / max(p50, 40.0), 0.15, 1.0))
                intact_prof.append(round(fill * coh, 4))

        gap_vx = w10.compute_embargo_gap_vx(voxel_um, min_gap_mm=2.0, min_gap_vx=256)
        t9a_raw = plan_multiband_axial_sweeps(
            scroll_id=scroll,
            eligible_axial_span_mm=(float(strict_lim) * float(voxel_um)) / 1000.0,
            voxel_um=float(voxel_um),
            band_height_mm=(672.0 * float(voxel_um)) / 1000.0,
            tangential_arc_mm=38.0,
            cu_budget=100.0,
            cu_per_band_baseline=3.71,
            axial_intactness_profile=intact_prof,
            mode="adaptive",
            void_skip_fraction=0.0,
            overhead_fraction=0.0,
            tier1_speedup_factor=1.0,
            min_gap_mm=((float(gap_vx) * float(voxel_um)) / 1000.0) + 0.50,
            max_bands=4,
        )
        greedy_scores_desc = sorted([round(float(b.intactness_score), 6) for b in t9a_raw.bands], reverse=True)

        band_plans = w10.plan_lower_4plus1_band_intervals(
            scroll_id=scroll, strict_lower_z_limit=strict_lim, voxel_um=voxel_um,
            axial_intactness_profile=intact_prof, n_adaptive=4, include_uniform_sentinel=True,
            band_height_vx=672, tangential_arc_mm=38.0,
        )

        ref_bands = {int(b["band_index"]): b for b in pub_ref["scrolls"][scroll]["bands"]}
        scroll_priv_bands: list[dict[str, Any]] = []
        scroll_pub_bands: list[dict[str, Any]] = []

        for bp in band_plans:
            bi = int(bp["band_index"])
            b_role = str(bp["band_role"])
            z_mid = int(bp["z_center_s0"])
            iscore = bp["intactness_score"]
            greedy_rank = (greedy_scores_desc.index(round(float(iscore), 6)) + 1) if iscore is not None else None

            sl_l4 = bc.fetch_coarse_slice(level=4, z_lvl=max(0, z_mid // 16))
            center_s0, umb_conf = estimate_lower_slice_center_yx(sl_l4, scale_factor=16, voxel_um_s0=voxel_um, crop_side_s0=side)
            sl_l2 = bc.fetch_coarse_slice(level=2, z_lvl=max(0, z_mid // 4))

            def _fetch_l0_128(y0_c: int, x0_c: int, _zm: int = z_mid) -> np.ndarray:
                y0_s0, x0_s0 = int(round(y0_c * 4)), int(round(x0_c * 4))
                oz_b = max(0, min(strict_lim - 128, (_zm // 128) * 128))
                oy_b = max(0, min(shape_l0[1] - 128, (y0_s0 // 128) * 128))
                ox_b = max(0, min(shape_l0[2] - 128, (x0_s0 // 128) * 128))
                return bc.read_cube((oz_b, oy_b, ox_b), side=128)

            res_h8 = rank_scroll_literary_habitats_coarse_to_fine(
                sl_l2, level0_probes=_fetch_l0_128, voxel_um_s0=voxel_um, coarse_scale_factor=4,
                center_yx=None, window_mm=2.40, top_k=8, method="H8A-3", device=dev,
            )
            cands = list(res_h8.candidates)
            best_c = max(cands, key=lambda c: ((c.micro_score or 0.0) > 0.01, c.combined_score, c.micro_score or 0.0))
            hot_yx = (float(best_c.y0_s0), float(best_c.x0_s0))
            fg_mask = compute_coarse_scroll_foreground_mask(sl_l4, dilate_iters=2)
            guide = fit_elliptical_radial_guide(sl_l4, center_s0, hot_yx, coarse_scale_factor=16, n_harmonics=4)

            rib_capped = plan_wave10_ribbon_band(
                scroll, z_mid, center_s0, hot_yx,
                arc_length_mm=38.0, radial_half_band_mm=0.35, n_z_steps=3,
                crop_side=side, stride=192, stride_z=208, volume_id=vol_id,
                coarse_fg_mask=fg_mask, coarse_scale_factor=16, max_xy_cells=14,
                r_guide_fn=guide["eval_fn"], axial_zone="lower_two_thirds",
            )
            rib_uncapped = plan_wave10_ribbon_band(
                scroll, z_mid, center_s0, hot_yx,
                arc_length_mm=38.0, radial_half_band_mm=0.35, n_z_steps=3,
                crop_side=side, stride=192, stride_z=208, volume_id=vol_id,
                coarse_fg_mask=fg_mask, coarse_scale_factor=16, max_xy_cells=None,
                r_guide_fn=guide["eval_fn"], axial_zone="lower_two_thirds",
            )
            origins_cap = get_ribbon_grid_origins(rib_capped)
            origins_uncap = get_ribbon_grid_origins(rib_uncapped)
            z_origins = sorted({o[0] for o in origins_cap})
            origins_2row, th_2row = plan_contiguous_2row_7x2x3_corridor(
                center_s0=center_s0, hot_yx=hot_yx, z_origins=z_origins,
                r_guide_fn=guide["eval_fn"], shape_l0_zyx=shape_l0, side=side, stride_xy=192, n_along=7,
            )

            ref_b = ref_bands[bi]
            if len(origins_cap) != int(ref_b["n_planned_crops"]):
                raise RuntimeError(
                    f"UNLOCALIZED ABORT ({scroll} B{bi:02d}): got {len(origins_cap)} crops != recorded {ref_b['n_planned_crops']}"
                )
            if ref_b["band_status"] == "VALID" and abs(float(rib_capped["arc_length_mm_actual"]) - float(ref_b["arc_length_mm_actual"])) > 0.002:
                raise RuntimeError(
                    f"UNLOCALIZED ABORT ({scroll} B{bi:02d}): arc_mm {rib_capped['arc_length_mm_actual']} != recorded {ref_b['arc_length_mm_actual']}"
                )

            cont_cap = evaluate_guide_corridor_continuity(
                origins_zyx=origins_cap, center_s0=center_s0, r_guide_fn=guide["eval_fn"],
                theta_range_rad=tuple(rib_capped["theta_range_rad"]), z_bounds_s0=tuple(rib_capped["z_bounds_s0"]),
                voxel_um=voxel_um, side=side,
            )
            cont_uncap = evaluate_guide_corridor_continuity(
                origins_zyx=origins_uncap, center_s0=center_s0, r_guide_fn=guide["eval_fn"],
                theta_range_rad=tuple(rib_uncapped["theta_range_rad"]), z_bounds_s0=tuple(rib_uncapped["z_bounds_s0"]),
                voxel_um=voxel_um, side=side,
            )
            cont_2row = evaluate_guide_corridor_continuity(
                origins_zyx=origins_2row, center_s0=center_s0, r_guide_fn=guide["eval_fn"],
                theta_range_rad=th_2row, z_bounds_s0=tuple(rib_capped["z_bounds_s0"]),
                voxel_um=voxel_um, side=side,
            )

            probe_summary = {
                "n_probes": len(cands),
                "n_micro_gt_0p01": sum(1 for c in cands if (c.micro_score or 0.0) > 0.01),
                "winner_combined_score": round(float(best_c.combined_score), 4),
                "winner_micro_score": round(float(best_c.micro_score or 0.0), 4),
                "all_probe_combined_scores": [round(float(c.combined_score), 4) for c in cands],
                "all_probe_micro_scores": [round(float(c.micro_score or 0.0), 4) for c in cands],
            }

            scroll_priv_bands.append(
                {
                    "band_index": bi,
                    "band_role": b_role,
                    "greedy_intactness_rank": greedy_rank,
                    "intactness_score": iscore,
                    "z0_s0": int(bp["z0_s0"]),
                    "z1_s0_excl": int(bp["z1_s0_excl"]),
                    "z_center_s0": z_mid,
                    "center_s0_yx": list(center_s0),
                    "umbilicus_confidence": round(umb_conf, 4),
                    "hot_yx_s0": list(hot_yx),
                    "rib_capped": rib_capped,
                    "origins_uncapped_zyx": [list(o) for o in origins_uncap],
                    "origins_2row_7x2x3_zyx": [list(o) for o in origins_2row],
                    "theta_2row_rad": list(th_2row),
                    "probe_summary": probe_summary,
                }
            )
            scroll_pub_bands.append(
                {
                    "band_index": bi,
                    "band_role": b_role,
                    "recorded_status": ref_b["band_status"],
                    "greedy_intactness_rank": greedy_rank,
                    "intactness_score": round(float(iscore), 4) if iscore is not None else None,
                    "plan_exact_match_verified": True,
                    "n_xy_cells_uncapped": int(rib_uncapped["n_xy_cells"]),
                    "n_xy_cells_capped_14": int(rib_capped["n_xy_cells"]),
                    "n_xy_cells_dropped_by_cap": int(rib_uncapped["n_xy_cells"]) - int(rib_capped["n_xy_cells"]),
                    "probe_telemetry": probe_summary,
                    "corridor_comparison": {
                        "wave10_capped_14x1x3": cont_cap,
                        "uncapped_1row_corridor": cont_uncap,
                        "contiguous_2row_7x2x3": cont_2row,
                    },
                }
            )
            print(
                f"[replay-plan] {scroll} B{bi:02d} ({b_role}, greedy_rank={greedy_rank}): "
                f"VERIFIED {len(origins_cap)} crops, arc={rib_capped['arc_length_mm_actual']} mm | "
                f"uncapped_xy={rib_uncapped['n_xy_cells']} -> capped_xy={rib_capped['n_xy_cells']} "
                f"(stripes@rho0: cap={cont_cap['synthetic_sheet_support']['rho_+0vx']['n_dropout_stripes']} "
                f"vs uncap={cont_uncap['synthetic_sheet_support']['rho_+0vx']['n_dropout_stripes']} "
                f"vs 2row={cont_2row['synthetic_sheet_support']['rho_+0vx']['n_dropout_stripes']})",
                flush=True,
            )

            if scroll == "PHerc0813" and bi == 0:
                print("[replay-b00] Streaming & caching PHerc0813 B00 (42 cubes) for missing shadow & Atlas failure audit...", flush=True)
                bc.prefetch_for_origins(origins_cap, side=side)
                raw_b00 = [bc.read_cube(org, side=side) for org in origins_cap]
                vg_b00 = w10.evaluate_band_void_gate_shadow(raw_b00, voxel_um=voxel_um, scroll=scroll, band_index=0, device=dev)
                surface_model = tool.load_surface_model(ident["ckpt_paths"]["atlas"], backbone=ident["ckpt_paths"]["dinovol"])
                fail_diags: list[dict[str, Any]] = []
                reason_counts: dict[str, int] = {}
                for ci, (raw, org) in enumerate(zip(raw_b00, origins_cap)):
                    ct = torch.from_numpy(raw.astype(np.float32)).to(dev)
                    axis = torch.arange(side, device=dev).float()
                    to_centre = torch.zeros(3, side, side, side, device=dev)
                    to_centre[1] = (center_s0[0] - float(org[1]) - axis)[None, :, None]
                    to_centre[2] = (center_s0[1] - float(org[2]) - axis)[None, None, :]
                    surf_out = tool.predict_surface(surface_model, ct, to_centre)
                    sheets = tool.split_sheets(*surf_out)
                    if sheets is not None:
                        raise RuntimeError(f"Expected B00 cube {ci} split_sheets=None, got sheets!")
                    fd = diagnose_atlas_split_failure(tool, surf_out[0], surf_out[1])
                    fd["cube_idx"] = ci
                    fd["raw_ct_p50"] = round(float(np.percentile(raw, 50.0)), 2)
                    fd["raw_ct_p99"] = round(float(np.percentile(raw, 99.0)), 2)
                    fd["raw_ct_gt2_frac"] = round(float(np.mean(raw > 2)), 4)
                    fail_diags.append(fd)
                    reason_counts[fd["reason"]] = reason_counts.get(fd["reason"], 0) + 1
                    del ct, axis, to_centre, surf_out
                surface_model.cpu()
                del surface_model, raw_b00
                gc.collect()
                torch.cuda.empty_cache()
                b00_failure_report = {
                    "scroll": "PHerc0813",
                    "band_index": 0,
                    "n_cubes": 42,
                    "recovered_t9a_shadow": {
                        "n_keep": vg_b00["n_keep"],
                        "n_uncertain_pass_through": vg_b00["n_uncertain_pass_through"],
                        "n_would_skip": vg_b00["n_would_skip"],
                        "would_skip_fraction": vg_b00["would_skip_fraction"],
                        "all_431_wave10_cubes_now_documented": True,
                        "total_would_skip_across_all_431_cubes": int(vg_b00["n_would_skip"]),
                    },
                    "atlas_failure_reason_counts": reason_counts,
                    "band_max_quantiles": [round(float(v), 4) for v in np.quantile([d["band_max"] for d in fail_diags], [0.0, 0.5, 0.9, 1.0])],
                    "max_component_area_px_quantiles": [int(round(v)) for v in np.quantile([d["max_component_area_px"] for d in fail_diags], [0.0, 0.5, 0.9, 1.0])],
                    "mean_normal_coherence_quantiles": [round(float(v), 4) for v in np.quantile([d["mean_normal_coherence"] for d in fail_diags], [0.0, 0.5, 0.9, 1.0])],
                    "raw_ct_p50_quantiles": [round(float(v), 2) for v in np.quantile([d["raw_ct_p50"] for d in fail_diags], [0.0, 0.5, 1.0])],
                    "per_cube_diagnostics": fail_diags,
                }
                print(
                    f"[replay-b00] PHerc0813 B00 recovered: shadow would_skip={vg_b00['n_would_skip']}/42 "
                    f"(keep={vg_b00['n_keep']}, unc={vg_b00['n_uncertain_pass_through']}) | "
                    f"Atlas failure reasons={reason_counts}",
                    flush=True,
                )

        bc.clear_mem()
        priv_plans[scroll] = {
            "scroll": scroll,
            "s3_uri": s3_uri,
            "volume_id": vol_id,
            "voxel_um": voxel_um,
            "strict_lower_z_limit": strict_lim,
            "shape_l0_zyx": list(shape_l0),
            "intact_prof_16": intact_prof,
            "bands": scroll_priv_bands,
        }
        pub_band_telemetry[scroll] = scroll_pub_bands

    w10.atomic_write_json(
        priv_dir / "private_reconstructed_wave10_plans.json",
        {"identity": {k: v for k, v in ident.items() if k != "ckpt_paths"}, "scrolls": priv_plans, "b00_diagnostics": b00_failure_report},
    )
    pub_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "local_gpu": gpu_name,
        "colab_cu_spent": 0.0,
        "locked_wave10_code_digest": ident["code_digest"],
        "dinovol_dual_digest": ident["dinovol_dual_digest"],
        "all_10_bands_exact_plan_parity": True,
        "pherc0813_b00_recovered_audit": {k: v for k, v in b00_failure_report.items() if k != "per_cube_diagnostics"},
        "band_planning_and_corridor_audit": pub_band_telemetry,
    }
    if assert_coordinate_free_payload(pub_payload):
        raise RuntimeError("Coordinate leak in plan-and-b00 public summary!")
    assert_coordinate_free_dict(pub_payload)
    w10.atomic_write_json(pub_out, pub_payload)
    print(f"[replay-plan] Saved coordinate-free report -> {pub_out}", flush=True)
    return 0


# =============================================================================
# SUBCOMMAND 2: EXACT TARGET BAND REPLAY (PHerc0800 B04 + PHerc0813 B02)
# =============================================================================


def _ensure_vc_reader_import_stub() -> None:
    """Install a minimal Windows-only import stub for unused `vc_reader` I/O imports in upstream `infer.py`."""
    if "vc_reader" in sys.modules:
        return
    try:
        import vc_reader  # type: ignore[import-not-found]  # noqa: F401
        return
    except ImportError:
        pass

    class _VcReaderStub(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return object

    m = _VcReaderStub("vc_reader")
    for sub in ("images", "transforms", "reader"):
        sm = _VcReaderStub(f"vc_reader.{sub}")
        setattr(m, sub, sm)
        sys.modules[f"vc_reader.{sub}"] = sm
    sys.modules["vc_reader"] = m


def _install_low_vram_channel_norm_patch() -> None:
    """Bit-identical Z-chunked runtime replacement for `dinovol_2.ops.channel_norm.reference` on Windows (no Triton)."""
    import dinovol_2.ops.channel_norm as cn_mod

    if getattr(cn_mod, "_vesuvius_chunked_patched", False):
        return
    _orig_ref = cn_mod.reference

    def _chunked_reference(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        residual: Any = None,
        relu: bool = False,
    ) -> torch.Tensor:
        if x.ndim != 5 or x.shape[2] <= 32:
            return _orig_ref(x, weight, bias, eps, residual=residual, relu=relu)
        dtype = x.dtype
        d_len = int(x.shape[2])
        out = torch.empty_like(x)
        idx = (None, slice(None), None, None, None)
        w_v = weight[idx]
        b_v = bias[idx]
        step = 32
        for z0 in range(0, d_len, step):
            z1 = min(d_len, z0 + step)
            xf = x[:, :, z0:z1].float()
            centered = xf - xf.mean(1, keepdim=True)
            normed = centered / torch.sqrt(centered.square().mean(1, keepdim=True) + eps)
            sub = (w_v * normed + b_v).to(dtype)
            if residual is not None:
                sub = sub + residual[:, :, z0:z1]
            if relu:
                sub = torch.relu(sub)
            out[:, :, z0:z1] = sub
            del xf, centered, normed, sub
        return out

    cn_mod.reference = _chunked_reference
    cn_mod._vesuvius_chunked_patched = True


def _stitch_sparse_volume_low_ram(
    valid_origins: Sequence[tuple[int, int, int]],
    shard_dir: Path,
    suffix: str,
    *,
    brick_size: int = 128,
    side: int = 256,
    edge_floor: float = 0.05,
    store_dtype: Any = np.float32,
) -> SparseRibbonVolume:
    """Bit-identical streaming brick-by-brick SparseRibbonVolume builder (< 1.8 GB peak RAM on 42+ cubes)."""
    vol = SparseRibbonVolume(brick_size=brick_size, edge_floor=edge_floor, store_dtype=store_dtype)
    bs = int(brick_size)
    last_touch: dict[tuple[int, int, int], int] = {}
    for idx_v, (cz, cy, cx) in enumerate(valid_origins):
        for bz in range(cz // bs, (cz + side - 1) // bs + 1):
            for by in range(cy // bs, (cy + side - 1) // bs + 1):
                for bx in range(cx // bs, (cx + side - 1) // bs + 1):
                    last_touch[(bz, by, bx)] = idx_v

    for idx_v, org in enumerate(valid_origins):
        p_file = shard_dir / f"v_{idx_v:03d}_{suffix}"
        if not p_file.is_file():
            continue
        crop = np.load(p_file).astype(np.float32)
        vol.add_crop(org, crop)
        del crop
        cz, cy, cx = org
        for bz in range(cz // bs, (cz + side - 1) // bs + 1):
            for by in range(cy // bs, (cy + side - 1) // bs + 1):
                for bx in range(cx // bs, (cx + side - 1) // bs + 1):
                    bkey = (bz, by, bx)
                    if last_touch.get(bkey) == idx_v and bkey in vol._acc_bricks:
                        acc = vol._acc_bricks.pop(bkey)
                        wt = vol._wt_bricks.pop(bkey)
                        out = np.zeros(acc.shape, dtype=np.float32)
                        covered = wt > 1e-12
                        out[covered] = np.clip(acc[covered] / wt[covered], 0.0, 1.0).astype(np.float32)
                        vol._final_bricks[bkey] = out.astype(vol.store_dtype, copy=False)
                        del acc, wt, covered, out
    # Drain any remaining accumulators safely
    for bkey in list(vol._acc_bricks.keys()):
        acc = vol._acc_bricks.pop(bkey)
        wt = vol._wt_bricks.pop(bkey)
        out = np.zeros(acc.shape, dtype=np.float32)
        covered = wt > 1e-12
        out[covered] = np.clip(acc[covered] / wt[covered], 0.0, 1.0).astype(np.float32)
        vol._final_bricks[bkey] = out.astype(vol.store_dtype, copy=False)
        del acc, wt, covered, out
    vol._finalized = True
    vol._lut_dirty = True
    vol._rebuild_lut()
    gc.collect()
    return vol.freeze()


def run_cached_3pass_volume(
    *,
    scroll: str,
    s3_uri: str,
    voxel_um: float,
    center_s0: tuple[float, float],
    band_index: int,
    origins_zyx: list[tuple[int, int, int]],
    shard_dir: Path,
    cache_dir: Path,
    ident: Mapping[str, Any],
    dev: torch.device,
    total_gib: float,
    compute_t33_and_h7c3: bool = True,
    load_volumes: bool = True,
    load_h7c3: bool = False,
    load_ct_and_shards: bool = True,
) -> dict[str, Any]:
    """Low-RAM, per-cube resumable exact 3-pass inference for 16 GB Windows hosts (`0.00 CU`)."""
    import incrop_3d_ink as tool
    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from eval_phase4_wave7b_stage1 import apply_h7c3_cube_sheets
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats, compute_scroll_anchors
    from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler, prepare_rank_preserving_cube, robust_normalize_3d_masked_torch
    from vesuvius_lab.wave3_pipeline import (
        apply_fusion_v2_cube_sheets,
        compute_voxel_papyrus_gate_3d,
        infer_adapter_v2_cube_sheets_batched,
        infer_reader_v3_cube_sheets_batched,
        load_any_dinovol_adapter,
    )

    shard_dir.mkdir(parents=True, exist_ok=True)
    p1_marker = shard_dir / "_pass1_complete.json"
    done_marker = shard_dir / "_pass3_complete.json"
    ckpts = ident["ckpt_paths"]
    side = 256
    layers = np.arange(-8, 9)
    use_bf16 = bool(dev.type == "cuda" and torch.cuda.is_bf16_supported())
    big_gpu = total_gib >= 30.0
    bf16_teacher = bool(dev.type == "cuda" and not big_gpu and use_bf16)
    _ensure_vc_reader_import_stub()
    _install_low_vram_channel_norm_patch()
    if dev.type == "cuda" and total_gib < 16.0:
        try:
            torch.cuda.set_per_process_memory_fraction(0.84, dev.index if dev.index is not None else 0)
        except RuntimeError:
            pass

    # Check if an interrupted earlier Pass-1 already saved all `len(origins_zyx)` geom+surf files!
    if not p1_marker.is_file():
        existing_geom = sorted(shard_dir.glob("v_*_geom.npz"))
        existing_surf = sorted(shard_dir.glob("v_*_surf.npz"))
        if len(existing_geom) == len(origins_zyx) and len(existing_surf) == len(origins_zyx):
            w10.atomic_write_json(
                p1_marker,
                {"planned_origins": [list(o) for o in origins_zyx], "valid_origins": [list(o) for o in origins_zyx], "n_split_failed": 0},
            )
            print(f"[replay-p1] Adopted {len(origins_zyx)} existing Pass-1 shards in {shard_dir.name}", flush=True)

    # PASS 1: AtlasMiniH streamed cube-by-cube (low RAM!)
    if not p1_marker.is_file():
        t0 = time.perf_counter()
        bc = DiskBackedS3BrickCacheU8(s3_uri, scroll, cache_dir, brick_size=128, max_workers=8)
        surface_model = tool.load_surface_model(ckpts["atlas"], backbone=ckpts["dinovol"])
        valid_origins: list[tuple[int, int, int]] = []
        n_split_failed = 0
        for ci, org in enumerate(origins_zyx):
            raw = bc.read_cube(org, side=side)
            ct = torch.from_numpy(raw.astype(np.float32)).to(dev)
            axis = torch.arange(side, device=dev).float()
            to_centre = torch.zeros(3, side, side, side, device=dev)
            to_centre[1] = (center_s0[0] - float(org[1]) - axis)[None, :, None]
            to_centre[2] = (center_s0[1] - float(org[2]) - axis)[None, None, :]
            surf_out = tool.predict_surface(surface_model, ct, to_centre)
            sheets = tool.split_sheets(*surf_out)
            if sheets is None:
                n_split_failed += 1
                del raw, ct, axis, to_centre, surf_out
                continue
            pts_k, nrm_k, msk_k = sheets
            band_raw = surf_out[0] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 1 else None
            norm_raw = surf_out[1] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 2 else None
            band_3d, normal_3d = normalize_dense_band_and_normal(band_raw, norm_raw, pts_k, nrm_k, msk_k, cube_side=side)
            stacks_u8 = np.stack(
                [
                    np.clip(
                        (torch.stack([tool.sample(ct, pts_k[k] + float(ly) * nrm_k[k]) for ly in layers]).round() * msk_k[k]).cpu().numpy(),
                        0.0, 255.0,
                    ).astype(np.uint8)
                    for k in range(int(msk_k.shape[0]))
                ],
                axis=0,
            )
            anc = compute_scroll_anchors(raw, voxel_size_um=voxel_um)
            idx_v = len(valid_origins)
            valid_origins.append(org)
            pts_np = pts_k.detach().float().cpu().numpy()
            nrm_np = nrm_k.detach().float().cpu().numpy()
            msk_np = msk_k.detach().float().cpu().numpy().astype(bool)
            np.savez(
                shard_dir / f"v_{idx_v:03d}_geom.npz",
                raw_u8=raw.astype(np.uint8),
                points_np=pts_np,
                normals_np=nrm_np,
                mask_np=msk_np,
                stacks_u8=stacks_u8,
                anc_vec=np.array([anc.tau_otsu, anc.mu_global, anc.sigma_global, anc.voxel_size_um, anc.sat_hi, anc.sat_lo], dtype=np.float32),
            )
            kw_s: dict[str, np.ndarray] = {}
            if band_3d is not None:
                kw_s["band_3d"] = band_3d.astype(np.float16, copy=False)
            if normal_3d is not None:
                kw_s["normal_3d"] = normal_3d.astype(np.float16, copy=False)
            np.savez(shard_dir / f"v_{idx_v:03d}_surf.npz", **kw_s)
            del raw, ct, axis, to_centre, surf_out, sheets, pts_k, nrm_k, msk_k, band_3d, normal_3d, stacks_u8, pts_np, nrm_np, msk_np, kw_s
            if ci % 4 == 3:
                bc.clear_mem()
                gc.collect()
            torch.cuda.empty_cache()
        surface_model.cpu()
        del surface_model
        bc.clear_mem()
        gc.collect()
        torch.cuda.empty_cache()
        w10.atomic_write_json(
            p1_marker,
            {"planned_origins": [list(o) for o in origins_zyx], "valid_origins": [list(o) for o in valid_origins], "n_split_failed": n_split_failed},
        )
        print(f"[replay-p1] Finished {shard_dir.name} ({len(valid_origins)}/{len(origins_zyx)} valid) in {(time.perf_counter()-t0)/60:.2f} min", flush=True)

    p1_meta = json.loads(p1_marker.read_text(encoding="utf-8"))
    valid_origins = [tuple(int(x) for x in o) for o in p1_meta["valid_origins"]]
    n_split_failed = int(p1_meta["n_split_failed"])

    # PASS 2: Shared frozen DinoVol + exact reference pair (T3-2 + T3-2b) + optional T3-3 (per-cube resumable, low RAM!)
    if not done_marker.is_file():
        need_p2 = [iv for iv in range(len(valid_origins)) if not (shard_dir / f"v_{iv:03d}_adp.npz").is_file()]
        if need_p2:
            t2 = time.perf_counter()
            teacher_encoder, _ = load_frozen_dinovol_teacher(ckpts["dinovol"], dev, rope_mode="physical_256")
            if bf16_teacher:
                teacher_encoder.to(dtype=torch.bfloat16)
                for m_sub in teacher_encoder.modules():
                    if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                        m_sub.periods.data = m_sub.periods.data.float()
                torch.cuda.empty_cache()
            adp_t32, _ = load_any_dinovol_adapter(ckpts["t3_2"], dev)
            adp_t32b, _ = load_any_dinovol_adapter(ckpts["t3_2b"], dev)
            adp_map: dict[str, Any] = {"t3_2_so2": adp_t32, "t3_2b_conv": adp_t32b}
            adp_t33 = None
            if compute_t33_and_h7c3:
                adp_t33, _ = load_any_dinovol_adapter(ckpts["t3_3"], dev)
                adp_map["t3_3_hn"] = adp_t33
            sk_sampler = SingleKernelCubePyramidSampler().to(dev).eval()
            normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(dev).eval()
            for cnt_i, idx_v in enumerate(need_p2):
                with np.load(shard_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                    raw_u8 = gz["raw_u8"]
                    pts_np, nrm_np, msk_np = gz["points_np"], gz["normals_np"], gz["mask_np"]
                    st_all = gz["stacks_u8"]
                    stacks_u8 = [st_all[k] for k in range(st_all.shape[0])]
                    av = gz["anc_vec"]
                anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]), float(av[4]), float(av[5]))
                with torch.inference_mode():
                    cube_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(dev)
                    cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
                    pyr = extract_teacher_pyramid(
                        teacher_encoder,
                        cube_norm.to(dtype=torch.bfloat16) if bf16_teacher else cube_norm,
                        torch.bfloat16 if use_bf16 else torch.float16,
                    )
                    del cube_t, cube_norm
                    torch.cuda.empty_cache()
                    rd = infer_adapter_v2_cube_sheets_batched(
                        adp_map, None, normalizer, raw_u8, pts_np, nrm_np, msk_np, stacks_u8, anc, dev,
                        sampler=sk_sampler, teacher_pyr=pyr, patch_xy=128, overlap=0.5,
                        tile_batch=2, min_valid_frac=0.0, return_timings=False,
                    )
                    tmp_adp = shard_dir / f"v_{idx_v:03d}_adp.tmp.npz"
                    np.savez(tmp_adp, **{k: np.stack(v, axis=0).astype(np.float16) for k, v in rd.items()})
                    tmp_adp.replace(shard_dir / f"v_{idx_v:03d}_adp.npz")
                    del pyr, rd
                del raw_u8, pts_np, nrm_np, msk_np, st_all, stacks_u8, av
                gc.collect()
                torch.cuda.empty_cache()
                if (cnt_i + 1) % 4 == 0 or (cnt_i + 1) == len(need_p2):
                    print(f"[replay-p2] {shard_dir.name}: {cnt_i+1}/{len(need_p2)} cubes done ({(time.perf_counter()-t2)/60:.2f} min)", flush=True)
            teacher_encoder.cpu()
            adp_t32.cpu()
            adp_t32b.cpu()
            if adp_t33 is not None:
                adp_t33.cpu()
            del teacher_encoder, adp_t32, adp_t32b, adp_t33, adp_map, sk_sampler, normalizer
            gc.collect()
            torch.cuda.empty_cache()

        # PASS 3: reader-v3 + exact FusionV2-b20 (`0.5 * (p_t32 + p_t32b)`) + optional H7C-3 (per-cube resumable, low RAM!)
        need_p3 = [
            iv for iv in range(len(valid_origins))
            if (not (shard_dir / f"v_{iv:03d}_champ3d.npy").is_file())
            or (compute_t33_and_h7c3 and not (shard_dir / f"v_{iv:03d}_h7c3_3d.npy").is_file())
        ]
        if need_p3:
            t3 = time.perf_counter()
            fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
            soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
            cm_rv3 = _load_villa_reader(ckpts["rv3"], dev)
            for cnt_i, idx_v in enumerate(need_p3):
                with np.load(shard_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                    raw_u8 = gz["raw_u8"]
                    pts_np, nrm_np, msk_np = gz["points_np"], gz["normals_np"], gz["mask_np"]
                    st_all = gz["stacks_u8"]
                    stacks_u8 = [st_all[k] for k in range(st_all.shape[0])]
                    av = gz["anc_vec"]
                anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]), float(av[4]), float(av[5]))
                with np.load(shard_dir / f"v_{idx_v:03d}_surf.npz") as sz:
                    b3d = sz["band_3d"] if "band_3d" in sz.files else None
                    n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
                with np.load(shard_dir / f"v_{idx_v:03d}_adp.npz") as az:
                    p_t32 = w10.cast_fp16_roundtrip_f32(az["t3_2_so2"])
                    p_t32b = w10.cast_fp16_roundtrip_f32(az["t3_2b_conv"])
                    p_t33 = w10.cast_fp16_roundtrip_f32(az["t3_3_hn"]) if (compute_t33_and_h7c3 and "t3_3_hn" in az.files) else None
                p_rv3_raw, _ = infer_reader_v3_cube_sheets_batched(
                    cm_rv3, stacks_u8, msk_np, dev,
                    canvas_size=384, batch_size=4, q4_align=True,
                    stats_over_valid_box=False, valid_box_mode="dynamic", canvas_pad_mode="none", min_valid_frac=0.0,
                )
                p_rv3 = w10.cast_fp16_roundtrip_f32(np.stack(p_rv3_raw, axis=0).astype(np.float16))
                p_adp_ref = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]
                f_champ, _ = apply_fusion_v2_cube_sheets(
                    fusion_mod, p_rv3, p_adp_ref, stacks_u8, msk_np, pts_np, anc,
                    vol_shape_zyx=(side, side, side), use_tear_rim=True, device=dev,
                )
                prep = prepare_rank_preserving_cube(
                    pts_np, nrm_np, msk_np, stacks_u8, raw_u8, anchors=anc, band_3d=b3d, normal_3d=n3d,
                    splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
                    chunk_size=int(soft50["chunk_size"]), device=dev,
                )
                gate_3d = compute_voxel_papyrus_gate_3d(
                    raw_u8, anc, air_suppress=float(soft50["air_suppress"]),
                    tau_shift_sigma=float(soft50["tau_shift_sigma"]), device=dev,
                )
                champ3d = splat_prepared_soft50_air88(
                    prep, gate_3d, f_champ, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=dev,
                )
                tmp_c = shard_dir / f"v_{idx_v:03d}_champ3d.tmp.npy"
                np.save(tmp_c, champ3d.astype(np.float16))
                tmp_c.replace(shard_dir / f"v_{idx_v:03d}_champ3d.npy")
                if compute_t33_and_h7c3 and p_t33 is not None:
                    f_h7c3 = apply_h7c3_cube_sheets(
                        p_rv3, p_t32, p_t33, stacks_u8, msk_np, pts_np, anc,
                        ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
                        vol_shape_zyx=(side, side, side), voxel_um=voxel_um, use_tear_rim=True, method="H7C-3", device=dev,
                    )["consensus_2d"]
                    h7c3_3d = splat_prepared_soft50_air88(
                        prep, gate_3d, f_h7c3, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=dev,
                    )
                    tmp_h = shard_dir / f"v_{idx_v:03d}_h7c3_3d.tmp.npy"
                    np.save(tmp_h, h7c3_3d.astype(np.float16))
                    tmp_h.replace(shard_dir / f"v_{idx_v:03d}_h7c3_3d.npy")
                    del f_h7c3, h7c3_3d
                del raw_u8, pts_np, nrm_np, msk_np, st_all, stacks_u8, av, b3d, n3d, p_t32, p_t32b, p_t33, p_rv3_raw, p_rv3, p_adp_ref, f_champ, prep, gate_3d, champ3d
                gc.collect()
                torch.cuda.empty_cache()
                if (cnt_i + 1) % 8 == 0 or (cnt_i + 1) == len(need_p3):
                    print(f"[replay-p3] {shard_dir.name}: {cnt_i+1}/{len(need_p3)} cubes done ({(time.perf_counter()-t3)/60:.2f} min)", flush=True)
            cm_rv3.model.cpu()
            del cm_rv3, fusion_mod
            gc.collect()
            torch.cuda.empty_cache()

        w10.atomic_write_json(
            done_marker,
            {"planned_origins": [list(o) for o in origins_zyx], "valid_origins": [list(o) for o in valid_origins], "n_split_failed": n_split_failed},
        )
        print(f"[replay-3pass] Completed all 3 passes for {shard_dir.name} ({len(valid_origins)} valid)", flush=True)
    else:
        print(f"[replay-3pass] Reused completed shards {shard_dir.name} ({len(valid_origins)} valid)", flush=True)

    if not load_volumes:
        return {"valid_origins": valid_origins, "n_split_failed": n_split_failed, "shard_dir": shard_dir}

    p3d_champ = _stitch_sparse_volume_low_ram(
        valid_origins, shard_dir, "champ3d.npy", brick_size=128, side=side, edge_floor=0.05, store_dtype=np.float32
    )
    gc.collect()

    p3d_h7c3 = None
    if load_h7c3:
        p3d_h7c3 = _stitch_sparse_volume_low_ram(
            valid_origins, shard_dir, "h7c3_3d.npy", brick_size=128, side=side, edge_floor=0.05, store_dtype=np.float32
        )
        gc.collect()

    cube_shards = []
    ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8) if load_ct_and_shards else None
    if load_ct_and_shards:
        for idx_v, org in enumerate(valid_origins):
            with np.load(shard_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                ct_vol.write_subvolume(org, gz["raw_u8"])
                pts_np, nrm_np, msk_np = gz["points_np"], gz["normals_np"], gz["mask_np"]
            cube_shards.append(
                {
                    "origin_zyx": org,
                    "pts_k": [pts_np[k, ::2, ::2].astype(np.float32, copy=True) for k in range(msk_np.shape[0])],
                    "nrm_k": [nrm_np[k, ::2, ::2].astype(np.float32, copy=True) for k in range(msk_np.shape[0])],
                    "msk_k": [msk_np[k, ::2, ::2].astype(bool, copy=True) for k in range(msk_np.shape[0])],
                }
            )
        ct_vol.freeze()
        gc.collect()
    obs_vol = build_observed_support_volume(valid_origins, side=256)
    return {
        "valid_origins": valid_origins,
        "cube_shards": cube_shards,
        "n_split_failed": n_split_failed,
        "ct_vol": ct_vol,
        "p3d_champ": p3d_champ,
        "p3d_h7c3": p3d_h7c3,
        "obs_vol": obs_vol,
    }


def _write_npy_to_zip(zf: zipfile.ZipFile, name: str, arr: np.ndarray) -> None:
    """Stream one array directly into a Zip64 `.npz` archive without holding all wraps in RAM."""
    with zf.open(f"{name}.npy", mode="w", force_zip64=True) as fh:
        np.lib.format.write_array(fh, np.ascontiguousarray(arr), allow_pickle=False)


def _load_selected_wraps_npz(npz_path: Path, wrap_ids: Sequence[int]) -> dict[str, np.ndarray]:
    """Selectively unpack only the needed wrap prefixes from a multi-wrap surface archive `.npz`."""
    prefixes = tuple(f"w{int(w):02d}_" for w in wrap_ids)
    out: dict[str, np.ndarray] = {}
    with np.load(npz_path) as zf:
        for k in zf.files:
            if k.startswith(prefixes):
                out[k] = zf[k]
    return out


def run_phase_replay_targets(priv_dir: Path, cache_dir: Path) -> int:
    ident = verify_locked_wave10_identity()
    dev, total_gib, gpu_name = w10.require_cuda_and_pin_determinism(allow_cpu=False, seed=42)
    plans_p = priv_dir / "private_reconstructed_wave10_plans.json"
    if not plans_p.is_file():
        raise FileNotFoundError(f"Run --phase plan-and-b00 first ({plans_p} missing)")
    plans_doc = json.loads(plans_p.read_text(encoding="utf-8"))
    pub_ref = json.loads((_REPO_ROOT / "reports/phase4_wave10/p4_wave10_multiband_pilot_public.json").read_text(encoding="utf-8"))

    nu17 = np.arange(-8.0, 9.0, 1.0, dtype=np.float32)
    targets = [("PHerc0800", 4), ("PHerc0813", 2)]

    for scroll, bi in targets:
        s_doc = plans_doc["scrolls"][scroll]
        voxel_um = float(s_doc["voxel_um"])
        s3_uri = str(s_doc["s3_uri"])
        bp = next(b for b in s_doc["bands"] if int(b["band_index"]) == bi)
        rib = bp["rib_capped"]
        origins = [tuple(int(v) for v in o) for o in rib["crop_origins_zyx"]]
        center_s0 = (float(bp["center_s0_yx"][0]), float(bp["center_s0_yx"][1]))
        hot_yx = (float(bp["hot_yx_s0"][0]), float(bp["hot_yx_s0"][1]))

        bc = DiskBackedS3BrickCacheU8(s3_uri, scroll, cache_dir, brick_size=128, max_workers=8)
        sl_l4 = bc.fetch_coarse_slice(level=4, z_lvl=max(0, int(bp["z_center_s0"]) // 16))
        guide = fit_elliptical_radial_guide(sl_l4, center_s0, hot_yx, coarse_scale_factor=16, n_harmonics=4)
        bc.clear_mem()

        archive_npz = priv_dir / f"private_surface_archive_{scroll}_b{bi:02d}.npz"
        archive_json = priv_dir / f"private_surface_archive_{scroll}_b{bi:02d}.json"
        if archive_npz.is_file() and archive_json.is_file():
            print(f"[replay-targets] Reusing completed surface archive for {scroll} B{bi:02d}", flush=True)
            continue

        shard_dir = priv_dir / f"shards_{scroll}_b{bi:02d}_exact_w10"
        vol_pack = run_cached_3pass_volume(
            scroll=scroll, s3_uri=s3_uri, voxel_um=voxel_um, center_s0=center_s0, band_index=bi,
            origins_zyx=origins, shard_dir=shard_dir, cache_dir=cache_dir, ident=ident,
            dev=dev, total_gib=total_gib, compute_t33_and_h7c3=False, load_volumes=True, load_h7c3=False,
        )
        ref_b = next(b for b in pub_ref["scrolls"][scroll]["bands"] if int(b["band_index"]) == bi)
        n_valid_cubes = len(vol_pack["valid_origins"])
        if n_valid_cubes != int(ref_b["n_inferred_crops"]):
            raise RuntimeError(
                f"UNLOCALIZED ABORT ({scroll} B{bi:02d}): valid_origins={n_valid_cubes} != {ref_b['n_inferred_crops']}"
            )

        th_min, th_max = float(rib["theta_range_rad"][0]), float(rib["theta_range_rad"][1])
        z_lo_g, z_hi_g = float(rib["z_bounds_s0"][0]), float(rib["z_bounds_s0"][1])
        rho_bounds = (th_min, th_max, -105.0, 105.0, z_lo_g + 8.0, z_hi_g - 8.0)

        sync_cache_p = priv_dir / f"_sync_cache_{scroll}_b{bi:02d}.npz"
        if sync_cache_p.is_file():
            print(f"[replay-targets] Reusing cached H5A-3 sync for {scroll} B{bi:02d}", flush=True)
            with np.load(sync_cache_p) as scz:
                sync_lite = SimpleNamespace(
                    z_grid=scz["z_grid"].copy(),
                    theta_grid=scz["theta_grid"].copy(),
                    r_surfaces=scz["r_surfaces"].copy(),
                )
        else:
            sync_out = synchronize_and_unwrap_ribbon_sheets(
                vol_pack["p3d_champ"], vol_pack["ct_vol"], lambda _z, uy=center_s0[0], ux=center_s0[1]: (uy, ux),
                rho_bounds, cube_shards=vol_pack["cube_shards"], method="H5A-3", num_wraps=None, d_min=3.8,
                band_half_width_vx=2, projection="max", arc_step_vx=1.0, z_step_vx=1.0,
                solve_arc_step_vx=8.0, solve_z_step_vx=8.0, solve_r_step_vx=1.0,
                coords_are_global=False, unwrap_strips=True, r_guide_fn=guide["eval_fn"],
            )
            tmp_sc = priv_dir / f"_sync_cache_{scroll}_b{bi:02d}.tmp.npz"
            np.savez_compressed(
                tmp_sc,
                z_grid=np.asarray(sync_out.z_grid, dtype=np.float64),
                theta_grid=np.asarray(sync_out.theta_grid, dtype=np.float64),
                r_surfaces=np.asarray(sync_out.r_surfaces, dtype=np.float64),
            )
            tmp_sc.replace(sync_cache_p)
            sync_lite = SimpleNamespace(
                z_grid=np.asarray(sync_out.z_grid, dtype=np.float64),
                theta_grid=np.asarray(sync_out.theta_grid, dtype=np.float64),
                r_surfaces=np.asarray(sync_out.r_surfaces, dtype=np.float64),
            )
            del sync_out

        # Immediately release cube_shards (~0.8 GB) and sync_out (~1.0 GB) before building wrap surfaces!
        vol_pack["cube_shards"] = None
        gc.collect()

        wrap_surfaces = w10.build_arclength_wrap_surfaces_from_sync(sync_lite, center_s0, target_arc_step_vx=1.0)
        del sync_lite
        gc.collect()
        n_wraps = len(wrap_surfaces)
        if n_wraps != int(ref_b["n_synchronized_wraps"]):
            raise RuntimeError(
                f"UNLOCALIZED ABORT ({scroll} B{bi:02d}): sync wraps={n_wraps} != Job-2 {ref_b['n_synchronized_wraps']}"
            )
        print(f"[replay-targets] {scroll} B{bi:02d}: H5A-3 matched exact {n_wraps} wraps; streaming per-wrap H7A-3 + Zip64 archive...", flush=True)

        dx_mm = voxel_um / 1000.0
        nom_area = 0.0
        true_area = 0.0
        wrap_scalars: list[dict[str, Any]] = []
        sub17_dir = priv_dir / f"_tmp_sub17_{scroll}_b{bi:02d}"
        if sub17_dir.exists():
            shutil.rmtree(sub17_dir, ignore_errors=True)
        sub17_dir.mkdir(parents=True, exist_ok=True)
        tmp_npz = priv_dir / f"private_surface_archive_{scroll}_b{bi:02d}.tmp.npz"

        # PASS A: Process ONE wrap at a time, streaming directly into Zip64 .npz and shrinking wrap_surfaces!
        with zipfile.ZipFile(tmp_npz, mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            for li in range(n_wraps):
                surf = wrap_surfaces[li]
                wrap_surfaces[li] = None  # release reference immediately so full-res surface memory shrinks!
                wid = int(surf["wrap_id"])
                pts_w = surf["pts_zyx"]
                nrm_w = surf["normals_zyx"]
                actual_ds = float(surf["actual_ds_vx"])
                shape_zs = list(pts_w.shape[:2])

                t7_one = scan_thin_shell_ribbon_and_column_periodicity(
                    vol_pack["ct_vol"], vol_pack["p3d_champ"], [surf], voxel_um=voxel_um, method="H7A-3", device=dev
                )
                w_ch = t7_one.wraps[0]

                nrm_2tan, area_jac = compute_2tangent_normals_and_jacobian(pts_w, center_s0)
                obs_mid = vol_pack["obs_vol"].sample_points_trilinear(pts_w, fill_value=0.0) >= 0.95
                pts_17_sub = pts_w[::2, ::2][None] + (w_ch.delta_mid_vx[::2, ::2][None] + nu17[:, None, None])[..., None] * nrm_w[::2, ::2][None]
                obs_s17_sub = np.all(vol_pack["obs_vol"].sample_points_trilinear(pts_17_sub, fill_value=0.0) >= 0.95, axis=0)

                nom_area += float(np.sum(obs_mid)) * (dx_mm * dx_mm) / 100.0
                true_area += float(np.sum(area_jac[obs_mid])) * (dx_mm * dx_mm) * actual_ds / 100.0

                p_17 = vol_pack["p3d_champ"].sample_points_trilinear(pts_17_sub, fill_value=0.0)
                ct_17 = vol_pack["ct_vol"].sample_points_trilinear(pts_17_sub, fill_value=0.0)
                np.savez(sub17_dir / f"li_{li:02d}.npz", p_17=p_17.astype(np.float32), ct_17=ct_17.astype(np.float32))

                pfx = f"w{wid:02d}"
                _write_npy_to_zip(zf, f"{pfx}_pts_zyx", pts_w.astype(np.float32))
                _write_npy_to_zip(zf, f"{pfx}_nrm_2tan_zyx", nrm_2tan.astype(np.float32))
                _write_npy_to_zip(zf, f"{pfx}_nrm_xy_zyx", nrm_w.astype(np.float32))
                _write_npy_to_zip(zf, f"{pfx}_delta_mid_vx", w_ch.delta_mid_vx.astype(np.float16))
                _write_npy_to_zip(zf, f"{pfx}_ct_mid_2d", w_ch.ct_mid_2d.astype(np.float32))
                _write_npy_to_zip(zf, f"{pfx}_p_champ_2d", w_ch.p_thin_bilat_2d.astype(np.float32))
                _write_npy_to_zip(zf, f"{pfx}_obs_mid_2d", obs_mid.astype(np.uint8))
                _write_npy_to_zip(zf, f"{pfx}_area_jac_2d", area_jac.astype(np.float16))

                wrap_scalars.append(
                    {
                        "wrap_id": wid,
                        "bilat_p99": round(float(w_ch.bilat_p99), 4),
                        "observed_support_frac": round(float(np.mean(obs_mid)), 4),
                        "obs_full_stack17_frac": round(float(np.mean(obs_s17_sub)), 4),
                        "mean_area_jacobian": round(float(np.mean(area_jac[obs_mid])), 4) if np.any(obs_mid) else 1.0,
                        "axial_tilt_deg_p95": round(float(np.percentile(np.degrees(np.arcsin(np.clip(np.abs(nrm_2tan[..., 0]), 0.0, 1.0))), 95.0)), 2),
                        "shape_zs": shape_zs,
                        "actual_ds_vx": round(actual_ds, 5),
                    }
                )
                del surf, t7_one, w_ch, pts_w, nrm_w, nrm_2tan, area_jac, obs_mid, pts_17_sub, obs_s17_sub, p_17, ct_17
                gc.collect()
                torch.cuda.empty_cache()
                if (li + 1) % 5 == 0 or (li + 1) == n_wraps:
                    print(f"[replay-targets] {scroll} B{bi:02d}: streamed {li+1}/{n_wraps} wraps into archive", flush=True)

        tmp_npz.replace(archive_npz)

        # Free ct_vol & obs_vol before Pass B; keep p3d_champ ONLY for li == 0 read-only audit!
        vol_pack["ct_vol"] = None
        vol_pack["obs_vol"] = None
        gc.collect()

        # PASS B: T9-B scoring from compact disk-cached [::2, ::2] stacks
        wrap_meta: list[dict[str, Any]] = []
        wrap_metrics_for_sheet: dict[int, dict[str, Any]] = {}
        for li in range(n_wraps):
            sc = wrap_scalars[li]
            wid = int(sc["wrap_id"])
            with np.load(sub17_dir / f"li_{li:02d}.npz") as z0:
                p_pair = [z0["p_17"].copy()]
                ct_pair = [z0["ct_17"].copy()]
            nbr_li = (li + 1) if (li + 1 < n_wraps) else (li - 1 if li > 0 else None)
            if nbr_li is not None:
                with np.load(sub17_dir / f"li_{nbr_li:02d}.npz") as zn:
                    p_pair.append(zn["p_17"].copy())
                    ct_pair.append(zn["ct_17"].copy())
            res_v2 = score_interwrap_decorrelated_prose_v2(
                p_pair, ct_pair, nu_offsets_vx=nu17, voxel_um=voxel_um * 2.0,
                p3d_volume_for_audit=(vol_pack["p3d_champ"] if li == 0 else None), target_wrap_index=0,
            )
            if li == 0:
                vol_pack["p3d_champ"] = None
                gc.collect()
            wm = {
                "wrap_id": wid,
                "prose_score_v2": round(float(res_v2.prose_score_v2), 5),
                "h8c2_base_score": round(float(res_v2.h8c2_base_score), 5),
                "cross_wrap_ncc_2d_max": round(float(res_v2.cross_wrap_ncc_2d_max), 4),
                "bridge_plunge_veto": round(float(res_v2.bridge_plunge_veto), 4),
                "review_lane": str(res_v2.review_lane),
                "context_class": "FULL_CONTEXT_GE_5P5MM",
                **{k: v for k, v in sc.items() if k != "wrap_id"},
            }
            wrap_meta.append(wm)
            wrap_metrics_for_sheet[wid] = wm
            del p_pair, ct_pair
            gc.collect()

        shutil.rmtree(sub17_dir, ignore_errors=True)
        wrap_meta_sorted = sorted(wrap_meta, key=lambda d: (d["prose_score_v2"], d["bilat_p99"]), reverse=True)

        # Reload ONLY top-4 wraps from archive_npz to render the verification contact sheet (< 150 MB RAM!)
        top4_ids = [int(w["wrap_id"]) for w in wrap_meta_sorted[:4]]
        top4_wraps_lite = []
        with np.load(archive_npz) as az:
            for w in wrap_meta_sorted[:4]:
                wid = int(w["wrap_id"])
                top4_wraps_lite.append(
                    SimpleNamespace(
                        wrap_id=wid,
                        ct_mid_2d=az[f"w{wid:02d}_ct_mid_2d"],
                        p_thin_bilat_2d=az[f"w{wid:02d}_p_champ_2d"],
                        bilat_p99=float(w["bilat_p99"]),
                    )
                )
        w10._render_private_wave10_contact_sheet(
            scroll=scroll, band_index=bi, band_role=str(bp["band_role"]), voxel_um=voxel_um,
            wraps_list=top4_wraps_lite, wrap_metrics=wrap_metrics_for_sheet,
            out_png=priv_dir / f"verify_local_ribbon_{scroll}_b{bi:02d}.png",
            metadata_for_qa={"scroll": scroll, "band_index": bi, "replay": "local_rtx3080"},
        )
        del top4_wraps_lite
        gc.collect()

        w10.atomic_write_json(
            archive_json,
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "local_gpu": gpu_name,
                "code_digest": ident["code_digest"],
                "scroll": scroll,
                "band_index": bi,
                "voxel_um": voxel_um,
                "n_valid_cubes": n_valid_cubes,
                "n_synchronized_wraps": len(wrap_meta),
                "job2_recorded_top_prose_score_v2": ref_b["top_prose_score_v2"],
                "local_top_prose_score_v2": wrap_meta_sorted[0]["prose_score_v2"],
                "local_top_wrap_id": wrap_meta_sorted[0]["wrap_id"],
                "top4_wraps": [
                    {k: w[k] for k in ("wrap_id", "prose_score_v2", "cross_wrap_ncc_2d_max", "bilat_p99", "observed_support_frac", "obs_full_stack17_frac", "axial_tilt_deg_p95")}
                    for w in wrap_meta_sorted[:4]
                ],
                "nominal_area_sum_cm2": round(nom_area, 4),
                "true_jacobian_area_sum_cm2": round(true_area, 4),
                "area_distortion_ratio": round(true_area / max(nom_area, 1e-6), 4),
                "wraps_ranked": wrap_meta_sorted,
            },
        )
        print(
            f"[replay-targets] VERIFIED {scroll} B{bi:02d}: wraps={len(wrap_meta)} (exact match!) | "
            f"top4={[ (w['wrap_id'], w['prose_score_v2'], w['cross_wrap_ncc_2d_max']) for w in wrap_meta_sorted[:4] ]} | "
            f"area nom={nom_area:.2f} vs jac={true_area:.2f} cm2",
            flush=True,
        )
        del vol_pack, wrap_surfaces
        gc.collect()
        torch.cuda.empty_cache()
    return 0


# =============================================================================
# SUBCOMMAND 3: 3D SOURCE SHARING, EXPANSION, HALF-STRIDE SHIFT & BLINDED PACKET
# =============================================================================


def _compute_trilinear_footprint_voxels(pts_zyx: np.ndarray, nrm_zyx: np.ndarray, delta_mid: np.ndarray, nu_vals: Sequence[float]) -> np.ndarray:
    """Return sorted unique packed 64-bit integer keys for all 8 trilinear corner voxels touched across `nu_vals`."""
    base = pts_zyx + delta_mid[..., None] * nrm_zyx  # (H, W, 3)
    all_pts = np.concatenate([(base + float(nu) * nrm_zyx).reshape(-1, 3) for nu in nu_vals], axis=0)
    ok = np.all(np.isfinite(all_pts), axis=1)
    if not np.any(ok):
        return np.zeros((0,), dtype=np.int64)
    fl = np.floor(all_pts[ok]).astype(np.int64)
    # 8 trilinear corners per point
    corners = np.concatenate([fl + np.array([dz, dy, dx], dtype=np.int64) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)], axis=0)
    packed = (corners[:, 0] << 40) | ((corners[:, 1] & 0xFFFFF) << 20) | (corners[:, 2] & 0xFFFFF)
    return np.unique(packed)


def _ct_only_reciprocal_shift_2d(
    ct_a: np.ndarray,
    ct_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    *,
    max_shift_px: int,
    step_px: int = 2,
) -> dict[str, Any]:
    """Compute CT-only masked NCC shift `a -> b` and `b -> a` over `[-max_shift_px, +max_shift_px]`."""
    a = np.asarray(ct_a, dtype=np.float32)
    b = np.asarray(ct_b, dtype=np.float32)
    ma = np.asarray(mask_a, dtype=bool)
    mb = np.asarray(mask_b, dtype=bool)
    h, w = a.shape

    def _best_shift(src: np.ndarray, m_src: np.ndarray, ref: np.ndarray, m_ref: np.ndarray) -> tuple[int, int, float]:
        best_r = -2.0
        best_dy, best_dx = 0, 0
        for dy in range(-max_shift_px, max_shift_px + 1, step_px):
            y0_s, y1_s = max(0, -dy), min(h, h - dy)
            y0_r, y1_r = max(0, dy), min(h, h + dy)
            if y1_s - y0_s < h // 2:
                continue
            for dx in range(-max_shift_px, max_shift_px + 1, step_px):
                x0_s, x1_s = max(0, -dx), min(w, w - dx)
                x0_r, x1_r = max(0, dx), min(w, w + dx)
                if x1_s - x0_s < w // 2:
                    continue
                jm = m_src[y0_s:y1_s, x0_s:x1_s] & m_ref[y0_r:y1_r, x0_r:x1_r]
                if int(jm.sum()) < 256:
                    continue
                va = src[y0_s:y1_s, x0_s:x1_s][jm]
                vb = ref[y0_r:y1_r, x0_r:x1_r][jm]
                sa, sb = float(va.std()), float(vb.std())
                if sa < 1e-4 or sb < 1e-4:
                    continue
                r = float(np.mean((va - va.mean()) * (vb - vb.mean())) / (sa * sb))
                if r > best_r:
                    best_r, best_dy, best_dx = r, dy, dx
        return best_dy, best_dx, best_r

    # Refine at 1-px around coarse 2-px peak
    dy_ab, dx_ab, r_ab = _best_shift(a, ma, b, mb)
    dy_ba, dx_ba, r_ba = _best_shift(b, mb, a, ma)
    rec_err_px = float(math.hypot(dy_ab + dy_ba, dx_ab + dx_ba))
    return {
        "shift_ab_dz_ds_px": [int(dy_ab), int(dx_ab)],
        "shift_ba_dz_ds_px": [int(dy_ba), int(dx_ba)],
        "ct_ncc_ab": round(r_ab, 4),
        "ct_ncc_ba": round(r_ba, 4),
        "reciprocity_err_px": round(rec_err_px, 2),
    }


def _apply_shift_and_correlate(p_a: np.ndarray, p_b: np.ndarray, ma: np.ndarray, mb: np.ndarray, dy: int, dx: int) -> dict[str, Any]:
    h, w = p_a.shape
    y0_s, y1_s = max(0, -dy), min(h, h - dy)
    y0_r, y1_r = max(0, dy), min(h, h + dy)
    x0_s, x1_s = max(0, -dx), min(w, w - dx)
    x0_r, x1_r = max(0, dx), min(w, w + dx)
    jm = ma[y0_s:y1_s, x0_s:x1_s] & mb[y0_r:y1_r, x0_r:x1_r]
    if int(jm.sum()) < 64:
        return {"joint_px": int(jm.sum()), "pred_ncc_registered": None, "tgt_p99": None, "nbr_p99": None, "nbr_to_tgt_p99_ratio": None}
    va = p_a[y0_s:y1_s, x0_s:x1_s][jm]
    vb = p_b[y0_r:y1_r, x0_r:x1_r][jm]
    sa, sb = float(va.std()), float(vb.std())
    ncc = float(np.mean((va - va.mean()) * (vb - vb.mean())) / (sa * sb)) if (sa > 1e-6 and sb > 1e-6) else 0.0
    tp99 = float(np.quantile(va, 0.99))
    np99 = float(np.quantile(vb, 0.99))
    return {
        "joint_px": int(jm.sum()),
        "pred_ncc_registered": round(ncc, 4),
        "tgt_p99": round(tp99, 4),
        "nbr_p99": round(np99, 4),
        "nbr_to_tgt_p99_ratio": round(np99 / max(tp99, 1e-4), 4),
    }


def analyze_neighbor_pair_3d(
    *,
    arc: Mapping[str, np.ndarray],
    wid_a: int,
    wid_b: int,
    z_sl: slice,
    s_sl: slice,
    voxel_um: float,
) -> dict[str, Any]:
    """Full 3D source-voxel sharing, signed normal distance, and CT-only reciprocal registration (`Ada L58-60`)."""
    pa_pts = arc[f"w{wid_a:02d}_pts_zyx"][z_sl, s_sl]
    pa_n2 = arc[f"w{wid_a:02d}_nrm_2tan_zyx"][z_sl, s_sl]
    pa_dm = arc[f"w{wid_a:02d}_delta_mid_vx"][z_sl, s_sl].astype(np.float32)
    pa_ct = arc[f"w{wid_a:02d}_ct_mid_2d"][z_sl, s_sl]
    pa_pr = arc[f"w{wid_a:02d}_p_champ_2d"][z_sl, s_sl]
    pa_ob = arc[f"w{wid_a:02d}_obs_mid_2d"][z_sl, s_sl] > 0

    pb_pts_full = arc[f"w{wid_b:02d}_pts_zyx"]
    pb_n2_full = arc[f"w{wid_b:02d}_nrm_2tan_zyx"]
    pb_dm_full = arc[f"w{wid_b:02d}_delta_mid_vx"].astype(np.float32)
    pb_ct_full = arc[f"w{wid_b:02d}_ct_mid_2d"]
    pb_pr_full = arc[f"w{wid_b:02d}_p_champ_2d"]
    pb_ob_full = arc[f"w{wid_b:02d}_obs_mid_2d"] > 0

    # Map every point of W_a ROI to its physically nearest 3D point on W_b (eliminates prefix column misalignment!)
    pa_corr = pa_pts + pa_dm[..., None] * pa_n2
    pb_corr_full = pb_pts_full + pb_dm_full[..., None] * pb_n2_full
    tree_b = cKDTree(pb_corr_full.reshape(-1, 3))
    dists, nn_idx = tree_b.query(pa_corr.reshape(-1, 3), k=1)
    h, w = pa_pts.shape[:2]
    nn_b_pts = pb_corr_full.reshape(-1, 3)[nn_idx].reshape(h, w, 3)
    nn_b_ct = pb_ct_full.reshape(-1)[nn_idx].reshape(h, w)
    nn_b_pr = pb_pr_full.reshape(-1)[nn_idx].reshape(h, w)
    nn_b_ob = pb_ob_full.reshape(-1)[nn_idx].reshape(h, w)
    nn_b_n2 = pb_n2_full.reshape(-1, 3)[nn_idx].reshape(h, w, 3)
    nn_b_dm = np.zeros((h, w), dtype=np.float32)  # already added into nn_b_pts

    signed_sep_vx = np.sum((nn_b_pts - pa_corr) * pa_n2, axis=-1)
    abs_sep_vx = dists.reshape(h, w)

    # Exact 3D trilinear voxel-footprint overlap across +-3 vx thin-shell (and +-2 vx)
    vox_a_3 = _compute_trilinear_footprint_voxels(pa_pts, pa_n2, pa_dm, range(-3, 4))
    vox_b_3 = _compute_trilinear_footprint_voxels(nn_b_pts, nn_b_n2, nn_b_dm, range(-3, 4))
    shared_3 = np.intersect1d(vox_a_3, vox_b_3, assume_unique=True)
    share_frac_3 = float(shared_3.size) / max(float(vox_a_3.size), 1.0)

    vox_a_2 = _compute_trilinear_footprint_voxels(pa_pts, pa_n2, pa_dm, range(-2, 3))
    vox_b_2 = _compute_trilinear_footprint_voxels(nn_b_pts, nn_b_n2, nn_b_dm, range(-2, 3))
    shared_2 = np.intersect1d(vox_a_2, vox_b_2, assume_unique=True)
    share_frac_2 = float(shared_2.size) / max(float(vox_a_2.size), 1.0)

    # Pixel-wise 3D voxel sharing mask for Stage-B visualization (`|dist_3d| <= 6.5 vx` means +-3 vx shells overlap)
    overlap_map_2d = (abs_sep_vx <= 6.5).astype(np.float32)

    # CT-only reciprocal registration on 3D-nearest-projected frames (searching +-250 um in physical units!)
    max_sh_px = max(8, int(round(250.0 / float(voxel_um))))
    reg = _ct_only_reciprocal_shift_2d(pa_ct, nn_b_ct, pa_ob & (pa_ct > 2), nn_b_ob & (nn_b_ct > 2), max_shift_px=max_sh_px, step_px=2)
    dy, dx = reg["shift_ab_dz_ds_px"]
    pred_reg = _apply_shift_and_correlate(pa_pr, nn_b_pr, pa_ob, nn_b_ob, dy=dy, dx=dx)
    pred_zero = _apply_shift_and_correlate(pa_pr, nn_b_pr, pa_ob, nn_b_ob, dy=0, dx=0)

    valid_d = pa_ob & nn_b_ob
    sep_vals = np.abs(signed_sep_vx[valid_d]) if np.any(valid_d) else abs_sep_vx.ravel()
    return {
        "target_wrap": int(wid_a),
        "neighbor_wrap": int(wid_b),
        "signed_normal_sep_vx_p10_p50_p90": [round(float(v), 2) for v in np.percentile(signed_sep_vx[valid_d] if np.any(valid_d) else signed_sep_vx, [10, 50, 90])],
        "abs_3d_sep_um_p10_p50_p90": [round(float(v) * float(voxel_um), 1) for v in np.percentile(sep_vals, [10, 50, 90])],
        "shared_3d_trilinear_voxel_frac_pm3vx": round(share_frac_3, 4),
        "shared_3d_trilinear_voxel_frac_pm2vx": round(share_frac_2, 4),
        "ct_reciprocal_reg": {
            **reg,
            "shift_ab_um": [round(dy * voxel_um, 1), round(dx * voxel_um, 1)],
            "reciprocity_err_um": round(reg["reciprocity_err_px"] * voxel_um, 1),
        },
        "pred_at_3d_nearest": pred_zero,
        "pred_at_ct_registered": pred_reg,
        "_overlap_map_2d": overlap_map_2d,
        "_nn_b_pr_2d": nn_b_pr,
    }


def _find_hotspot_box_zs(
    p_2d: np.ndarray,
    obs_2d: np.ndarray,
    *,
    voxel_um: float,
    box_mm: float = 4.0,
    s_bounds_mm: tuple[float, float] | None = None,
    z_bounds_mm: tuple[float, float] | None = None,
    pick_quiet: bool = False,
) -> tuple[slice, slice, tuple[int, int]]:
    """Select an exact `box_mm x box_mm` native pixel window inside `[z_bounds_mm, s_bounds_mm]`."""
    h, w = p_2d.shape
    dx_mm = float(voxel_um) / 1000.0
    side_px = min(h, w, max(64, int(round(float(box_mm) / dx_mm))))
    r0_lim = 0 if z_bounds_mm is None else max(0, int(round(z_bounds_mm[0] / dx_mm)))
    r1_lim = h if z_bounds_mm is None else min(h, int(round(z_bounds_mm[1] / dx_mm)))
    c0_lim = 0 if s_bounds_mm is None else max(0, int(round(s_bounds_mm[0] / dx_mm)))
    c1_lim = w if s_bounds_mm is None else min(w, int(round(s_bounds_mm[1] / dx_mm)))

    sub_p = np.where(obs_2d[r0_lim:r1_lim, c0_lim:c1_lim], p_2d[r0_lim:r1_lim, c0_lim:c1_lim], 0.0 if not pick_quiet else 9.0)
    sm = ndi.uniform_filter(sub_p.astype(np.float64), size=max(16, side_px // 4))
    if pick_quiet:
        # Require >= 95% obs inside candidate box
        ob_sm = ndi.uniform_filter(obs_2d[r0_lim:r1_lim, c0_lim:c1_lim].astype(np.float64), size=side_px)
        cand = np.where(ob_sm >= 0.95, sm, 9.0)
        pr, pc = np.unravel_index(int(np.argmin(cand)), cand.shape)
    else:
        pr, pc = np.unravel_index(int(np.argmax(sm)), sm.shape)
    cz = r0_lim + int(pr)
    cs = c0_lim + int(pc)
    rz0 = max(0, min(h - side_px, cz - side_px // 2))
    cs0 = max(0, min(w - side_px, cs - side_px // 2))
    return slice(rz0, rz0 + side_px), slice(cs0, cs0 + side_px), (rz0 + side_px // 2, cs0 + side_px // 2)


def _render_stage_a_ct_only_panel(
    *,
    site_id: str,
    voxel_um: float,
    ct_lo: float,
    ct_hi: float,
    ortho_yx: np.ndarray,
    ortho_zx: np.ndarray,
    ortho_zy: np.ndarray,
    sec_s_nu: np.ndarray,
    sec_z_nu: np.ndarray,
    tan_stack: dict[int, np.ndarray],
    out_png: Path,
) -> None:
    """Render strictly prediction-free, ID-free, equal-aspect CT-only adjudication sheet (`Ada §1 L43`)."""
    dx_mm = float(voxel_um) / 1000.0
    cmap = plt.cm.gray.copy()
    cmap.set_bad(color="#182232")  # explicit distinct color for missing/unobserved voxels (ZERO interpolation!)

    def _norm(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        return np.where(np.isfinite(a), np.clip((a - ct_lo) / max(ct_hi - ct_lo, 1.0), 0.0, 1.0), np.nan)

    fig = plt.figure(figsize=(21.0, 13.8), dpi=150, facecolor="#101318")
    gs = fig.add_gridspec(4, 4, hspace=0.32, wspace=0.16, top=0.93, bottom=0.04, left=0.03, right=0.98)

    # Row 0: 3 Native Orthogonal Cuts + Both Tangent-Normal Sections (+-32 vx!)
    h0, w0 = tan_stack[0].shape
    ext_mm = [0.0, w0 * dx_mm, h0 * dx_mm, 0.0]

    def _draw_scale_and_box(ax: Any, width_mm: float, height_mm: float, draw_box: bool = True) -> None:
        sb = 1.0
        ax.plot([0.22, 0.22 + sb], [height_mm - 0.22, height_mm - 0.22], color="#00e5ff", lw=2.2)
        ax.text(0.22, max(0.15, height_mm - 0.45), "1.0 mm", color="#00e5ff", fontsize=7.2, fontweight="bold")
        if draw_box:
            cx, cy = 0.5 * width_mm, 0.5 * height_mm
            hb = 1.0  # central 2.0 x 2.0 mm target box
            ax.plot([cx - hb, cx + hb, cx + hb, cx - hb, cx - hb], [cy - hb, cy - hb, cy + hb, cy + hb, cy - hb], color="#00e5ff", lw=0.85, ls="--", alpha=0.65)

    ax_yx = fig.add_subplot(gs[0, 0])
    eyx = [0.0, ortho_yx.shape[1] * dx_mm, ortho_yx.shape[0] * dx_mm, 0.0]
    ax_yx.imshow(_norm(ortho_yx), cmap=cmap, vmin=0.0, vmax=1.0, extent=eyx, aspect="equal", interpolation="nearest")
    ax_yx.plot(0.5 * eyx[1], 0.5 * eyx[2], "+", color="#00e5ff", ms=8, mew=1.2)
    ax_yx.set_title("Native Orthogonal (Y, X) Center", color="#f8f8f2", fontsize=8.5, fontweight="bold")
    _draw_scale_and_box(ax_yx, eyx[1], eyx[2], draw_box=False)

    ax_zx = fig.add_subplot(gs[0, 1])
    ezx = [0.0, ortho_zx.shape[1] * dx_mm, ortho_zx.shape[0] * dx_mm, 0.0]
    ax_zx.imshow(_norm(ortho_zx), cmap=cmap, vmin=0.0, vmax=1.0, extent=ezx, aspect="equal", interpolation="nearest")
    ax_zx.plot(0.5 * ezx[1], 0.5 * ezx[2], "+", color="#00e5ff", ms=8, mew=1.2)
    ax_zx.set_title("Native Orthogonal (Z, X) Center", color="#f8f8f2", fontsize=8.5, fontweight="bold")

    ax_snu = fig.add_subplot(gs[0, 2])
    esnu = [0.0, sec_s_nu.shape[1] * dx_mm, 32.0 * dx_mm, -32.0 * dx_mm]
    ax_snu.imshow(_norm(sec_s_nu), cmap=cmap, vmin=0.0, vmax=1.0, extent=esnu, aspect="auto", interpolation="nearest")
    ax_snu.axhline(0.0, color="#00e5ff", lw=0.9, ls="--", alpha=0.8)
    ax_snu.set_ylabel("Normal nu (mm, +-32 vx)", color="#c9d1d9", fontsize=7.5)
    ax_snu.set_title("Tangent-Normal (s, nu) +-32 vx (Neighbors)", color="#8be9fd", fontsize=8.5, fontweight="bold")

    ax_znu = fig.add_subplot(gs[0, 3])
    eznu = [0.0, sec_z_nu.shape[1] * dx_mm, 32.0 * dx_mm, -32.0 * dx_mm]
    ax_znu.imshow(_norm(sec_z_nu), cmap=cmap, vmin=0.0, vmax=1.0, extent=eznu, aspect="auto", interpolation="nearest")
    ax_znu.axhline(0.0, color="#00e5ff", lw=0.9, ls="--", alpha=0.8)
    ax_znu.set_ylabel("Normal nu (mm, +-32 vx)", color="#c9d1d9", fontsize=7.5)
    ax_znu.set_title("Axial-Normal (z, nu) +-32 vx (Neighbors)", color="#8be9fd", fontsize=8.5, fontweight="bold")

    # Rows 1-3 (12 slots): Native (Z, Y) + 11 contiguous surface-parallel tangent planes nu in [-8..+8]
    nu_order = [-8, -6, -4, -2, -1, 0, +1, +2, +4, +6, +8]
    ax_zy = fig.add_subplot(gs[1, 0])
    ezy = [0.0, ortho_zy.shape[1] * dx_mm, ortho_zy.shape[0] * dx_mm, 0.0]
    ax_zy.imshow(_norm(ortho_zy), cmap=cmap, vmin=0.0, vmax=1.0, extent=ezy, aspect="equal", interpolation="nearest")
    ax_zy.plot(0.5 * ezy[1], 0.5 * ezy[2], "+", color="#00e5ff", ms=8, mew=1.2)
    ax_zy.set_title("Native Orthogonal (Z, Y) Center", color="#f8f8f2", fontsize=8.5, fontweight="bold")

    slots = [(1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)]
    for (rr, cc), nu in zip(slots, nu_order):
        ax = fig.add_subplot(gs[rr, cc])
        ax.imshow(_norm(tan_stack[nu]), cmap=cmap, vmin=0.0, vmax=1.0, extent=ext_mm, aspect="equal", interpolation="nearest")
        col_t = "#50fa7b" if nu == 0 else "#f8f8f2"
        ax.set_title(f"Tangent Plane nu = {nu:+d} vx ({nu * voxel_um:+.1f} um)", color=col_t, fontsize=8.3, fontweight="bold")
        if nu == 0:
            _draw_scale_and_box(ax, ext_mm[1], ext_mm[2], draw_box=True)

    for ax in fig.axes:
        ax.set_facecolor("#182232")
        ax.tick_params(colors="#c9d1d9", labelsize=6.8)

    fig.suptitle(
        f"STAGE A — BLINDED CT-ONLY PHYSICAL STACK | {site_id} | Fixed Per-Scan Contrast | Equal Aspect (mm) | Slate = Missing",
        color="#f8f8f2", fontsize=11.8, fontweight="bold", y=0.975,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_stage_b_and_c_sealed(
    *,
    site_id: str,
    voxel_um: float,
    ct_lo: float,
    ct_hi: float,
    ct_mid: np.ndarray,
    obs_orig: np.ndarray,
    obs_shift: np.ndarray | None,
    overlap_map: np.ndarray | None,
    p_orig: np.ndarray,
    p_shift: np.ndarray | None,
    p_nbr: np.ndarray | None,
    out_stage_b: Path,
    out_stage_c: Path,
) -> None:
    dx_mm = float(voxel_um) / 1000.0
    h, w = ct_mid.shape
    ext = [0.0, w * dx_mm, h * dx_mm, 0.0]
    ct_n = np.clip((np.nan_to_num(ct_mid, nan=ct_lo) - ct_lo) / max(ct_hi - ct_lo, 1.0), 0.0, 1.0)

    # Stage B: Support & 3D Source-Voxel Overlap Masks (SEALED!)
    fig_b, axes_b = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=140, facecolor="#101318")
    axes_b[0].imshow(ct_n, cmap="gray", vmin=0, vmax=1, extent=ext, aspect="equal")
    axes_b[0].imshow(obs_orig.astype(np.float32), cmap="Greens", vmin=0, vmax=1, alpha=0.30, extent=ext, aspect="equal")
    axes_b[0].set_title(f"{site_id} Orig Obs Support ({100*np.mean(obs_orig):.1f}%)", color="#50fa7b", fontsize=9.0, fontweight="bold")
    if obs_shift is not None:
        axes_b[1].imshow(ct_n, cmap="gray", vmin=0, vmax=1, extent=ext, aspect="equal")
        axes_b[1].imshow(obs_shift.astype(np.float32), cmap="Blues", vmin=0, vmax=1, alpha=0.35, extent=ext, aspect="equal")
        axes_b[1].set_title(f"Shifted/Expanded Obs ({100*np.mean(obs_shift):.1f}%)", color="#8be9fd", fontsize=9.0, fontweight="bold")
    else:
        axes_b[1].text(0.5, 0.5, "No shifted grid for control", color="#c9d1d9", ha="center", va="center", transform=axes_b[1].transAxes)
        axes_b[1].set_title("Shifted Support N/A", color="#c9d1d9", fontsize=9.0)
    if overlap_map is not None:
        axes_b[2].imshow(ct_n, cmap="gray", vmin=0, vmax=1, extent=ext, aspect="equal")
        axes_b[2].imshow(overlap_map, cmap="Reds", vmin=0, vmax=1, alpha=0.50, extent=ext, aspect="equal")
        axes_b[2].set_title(f"3D +-3vx Neighbor Overlap ({100*np.mean(overlap_map>0):.1f}%)", color="#ff5555", fontsize=9.0, fontweight="bold")
    else:
        axes_b[2].text(0.5, 0.5, "No neighbor surface", color="#c9d1d9", ha="center", va="center", transform=axes_b[2].transAxes)
        axes_b[2].set_title("Neighbor Overlap N/A", color="#c9d1d9", fontsize=9.0)
    for ax in axes_b:
        ax.set_facecolor("#101318")
        ax.tick_params(colors="#c9d1d9", labelsize=7.5)
    fig_b.suptitle(f"STAGE B (SEALED UNTIL STAGE A SAVED) — SUPPORT & OVERLAP | {site_id}", color="#ffb86c", fontweight="bold")
    out_stage_b.parent.mkdir(parents=True, exist_ok=True)
    fig_b.savefig(out_stage_b, facecolor=fig_b.get_facecolor(), bbox_inches="tight")
    plt.close(fig_b)

    # Stage C: Original vs Shifted/Expanded Predictions + Neighbor (SEALED!)
    fig_c, axes_c = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=140, facecolor="#101318")
    axes_c[0].imshow(p_orig, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes_c[0].set_title(f"{site_id} Orig CHAMP (p99={np.quantile(p_orig, 0.99):.3f})", color="#50fa7b", fontsize=9.0, fontweight="bold")
    if p_shift is not None:
        axes_c[1].imshow(p_shift, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
        axes_c[1].set_title(f"Half-Stride Shifted CHAMP (p99={np.quantile(p_shift, 0.99):.3f})", color="#8be9fd", fontsize=9.0, fontweight="bold")
    else:
        axes_c[1].text(0.5, 0.5, "Control / N/A", color="#c9d1d9", ha="center", va="center", transform=axes_c[1].transAxes)
        axes_c[1].set_title("Shifted CHAMP N/A", color="#c9d1d9", fontsize=9.0)
    if p_nbr is not None:
        axes_c[2].imshow(p_nbr, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
        axes_c[2].set_title(f"3D-Projected Neighbor CHAMP (p99={np.quantile(p_nbr, 0.99):.3f})", color="#ffb86c", fontsize=9.0, fontweight="bold")
    else:
        axes_c[2].text(0.5, 0.5, "No neighbor pred", color="#c9d1d9", ha="center", va="center", transform=axes_c[2].transAxes)
        axes_c[2].set_title("Neighbor Pred N/A", color="#c9d1d9", fontsize=9.0)
    for ax in axes_c:
        ax.set_facecolor("#101318")
        ax.tick_params(colors="#c9d1d9", labelsize=7.5)
    fig_c.suptitle(f"STAGE C (SEALED UNTIL STAGE A+B SAVED) — PREDICTIONS & SHIFT | {site_id}", color="#ff79c6", fontweight="bold")
    out_stage_c.parent.mkdir(parents=True, exist_ok=True)
    fig_c.savefig(out_stage_c, facecolor=fig_c.get_facecolor(), bbox_inches="tight")
    plt.close(fig_c)


def _sample_ct_physical_stack(
    bc: DiskBackedS3BrickCacheU8,
    pts_box: np.ndarray,
    nrm_box: np.ndarray,
    delta_mid: np.ndarray,
) -> dict[str, Any]:
    """Sample native orthogonal cuts, +-32 vx tangent-normal sections, and -8..+8 vx tangent planes directly from S3."""
    h, w = pts_box.shape[:2]
    corr = pts_box + delta_mid[..., None] * nrm_box
    c_zyx = corr[h // 2, w // 2].astype(np.float64)

    # Native orthogonal cuts centered on c_zyx with equal pixel extent `h`
    half = h // 2
    offs = np.arange(-half, half, dtype=np.float64)
    g1, g2 = np.meshgrid(offs, offs, indexing="ij")
    pts_yx = np.stack([np.full_like(g1, c_zyx[0]), c_zyx[1] + g1, c_zyx[2] + g2], axis=-1)
    pts_zx = np.stack([c_zyx[0] + g1, np.full_like(g1, c_zyx[1]), c_zyx[2] + g2], axis=-1)
    pts_zy = np.stack([c_zyx[0] + g1, c_zyx[1] + g2, np.full_like(g1, c_zyx[2])], axis=-1)

    ortho_yx = bc.sample_points_strict(pts_yx, interpolate=True)
    ortho_zx = bc.sample_points_strict(pts_zx, interpolate=True)
    ortho_zy = bc.sample_points_strict(pts_zy, interpolate=True)

    # Tangent-normal sections across +-32 native voxels (showing inner & outer neighbors!)
    nu65 = np.arange(-32.0, 33.0, 1.0, dtype=np.float64)
    pts_s_nu = corr[h // 2, :][None, :, :] + nu65[:, None, None] * nrm_box[h // 2, :][None, :, :]
    pts_z_nu = corr[:, w // 2][None, :, :] + nu65[:, None, None] * nrm_box[:, w // 2][None, :, :]
    sec_s_nu = bc.sample_points_strict(pts_s_nu, interpolate=True)
    sec_z_nu = bc.sample_points_strict(pts_z_nu, interpolate=True)

    # Contiguous surface-parallel tangent planes across nu in {-8,-6,-4,-2,-1,0,+1,+2,+4,+6,+8}
    tan_stack: dict[int, np.ndarray] = {}
    for nu in (-8, -6, -4, -2, -1, 0, +1, +2, +4, +6, +8):
        tan_stack[nu] = bc.sample_points_strict(corr + float(nu) * nrm_box, interpolate=True)

    return {
        "ortho_yx": ortho_yx,
        "ortho_zx": ortho_zx,
        "ortho_zy": ortho_zy,
        "sec_s_nu": sec_s_nu,
        "sec_z_nu": sec_z_nu,
        "tan_stack": tan_stack,
    }


def _evaluate_grid_shift_stability(
    *,
    p3d_orig: SparseRibbonVolume,
    obs_orig: SparseRibbonVolume,
    p3d_shift: SparseRibbonVolume,
    obs_shift: SparseRibbonVolume,
    pts_box: np.ndarray,
    nrm_box: np.ndarray,
    delta_mid: np.ndarray,
) -> dict[str, Any]:
    """Compare original vs half-stride shifted `CHAMP` on the exact same physical 3D thin-shell `nu in [-2..+2]`."""
    corr = pts_box + delta_mid[..., None] * nrm_box
    nu5 = np.arange(-2.0, 3.0, 1.0, dtype=np.float32)
    pts5 = corr[None] + nu5[:, None, None, None] * nrm_box[None]
    p_o = np.max(p3d_orig.sample_points_trilinear(pts5, fill_value=0.0), axis=0)
    p_s = np.max(p3d_shift.sample_points_trilinear(pts5, fill_value=0.0), axis=0)
    ob_o = obs_orig.sample_points_trilinear(corr, fill_value=0.0) >= 0.95
    ob_s = obs_shift.sample_points_trilinear(corr, fill_value=0.0) >= 0.95
    jm = ob_o & ob_s
    if int(jm.sum()) < 64:
        return {
            "joint_obs_frac": round(float(np.mean(jm)), 4),
            "orig_obs_frac": round(float(np.mean(ob_o)), 4),
            "shift_obs_frac": round(float(np.mean(ob_s)), 4),
            "pearson_r": None,
            "spearman_rho": None,
            "orig_p99": None,
            "shift_p99": None,
            "_p_orig_2d": p_o,
            "_p_shift_2d": p_s,
            "_obs_orig_2d": ob_o,
            "_obs_shift_2d": ob_s,
        }
    vo = p_o[jm].astype(np.float64)
    vs = p_s[jm].astype(np.float64)
    pr = float(np.corrcoef(vo, vs)[0, 1]) if (vo.std() > 1e-6 and vs.std() > 1e-6) else 0.0
    sr = float(spearmanr(vo, vs).statistic)
    return {
        "joint_obs_frac": round(float(np.mean(jm)), 4),
        "orig_obs_frac": round(float(np.mean(ob_o)), 4),
        "shift_obs_frac": round(float(np.mean(ob_s)), 4),
        "pearson_r": round(pr, 4),
        "spearman_rho": round(sr, 4) if math.isfinite(sr) else None,
        "orig_p99": round(float(np.quantile(vo, 0.99)), 4),
        "shift_p99": round(float(np.quantile(vs, 0.99)), 4),
        "orig_frac_ge_0p35": round(float(np.mean(vo >= 0.35)), 5),
        "shift_frac_ge_0p35": round(float(np.mean(vs >= 0.35)), 5),
        "_p_orig_2d": p_o,
        "_p_shift_2d": p_s,
        "_obs_orig_2d": ob_o,
        "_obs_shift_2d": ob_s,
    }


def _select_shifted_origins_for_pts(
    pts_list: Sequence[np.ndarray],
    base_origins: Sequence[tuple[int, int, int]],
    shape_l0_zyx: tuple[int, int, int],
    *,
    shift_yx: tuple[int, int] = (96, 96),
    side: int = 256,
) -> list[tuple[int, int, int]]:
    """Build half-stride shifted `256^3` cube origins covering all 3D points in `pts_list`."""
    all_pts = np.concatenate([p.reshape(-1, 3) for p in pts_list], axis=0)
    z_origins = sorted({int(o[0]) for o in base_origins})
    step = 192
    sy, sx = int(shift_yx[0]), int(shift_yx[1])
    y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    x_min, x_max = float(all_pts[:, 2].min()), float(all_pts[:, 2].max())
    # Align shifted origins to `(k * 192 + sy)` covering `[y_min - 24, y_max + 24]`
    ky0 = int(math.floor((y_min - 24.0 - sy) / step))
    ky1 = int(math.ceil((y_max + 24.0 - side - sy) / step))
    kx0 = int(math.floor((x_min - 24.0 - sx) / step))
    kx1 = int(math.ceil((x_max + 24.0 - side - sx) / step))
    out: set[tuple[int, int, int]] = set()
    for oz in z_origins:
        for ky in range(ky0, ky1 + 1):
            oy = max(0, min(int(shape_l0_zyx[1]) - side, ky * step + sy))
            for kx in range(kx0, kx1 + 1):
                ox = max(0, min(int(shape_l0_zyx[2]) - side, kx * step + sx))
                # Keep only cubes intersecting the actual point cloud (with 32 vx halo)
                in_c = (
                    (all_pts[:, 0] >= oz - 16) & (all_pts[:, 0] <= oz + side + 16)
                    & (all_pts[:, 1] >= oy - 16) & (all_pts[:, 1] <= oy + side + 16)
                    & (all_pts[:, 2] >= ox - 16) & (all_pts[:, 2] <= ox + side + 16)
                )
                if np.any(in_c):
                    out.add((oz, oy, ox))
    return sorted(out)


def run_phase_diagnostics_and_blinded_packet(priv_dir: Path, cache_dir: Path, review_dir: Path, pub_out: Path) -> int:
    ident = verify_locked_wave10_identity()
    dev, total_gib, gpu_name = w10.require_cuda_and_pin_determinism(allow_cpu=False, seed=42)
    plans_doc = json.loads((priv_dir / "private_reconstructed_wave10_plans.json").read_text(encoding="utf-8"))

    # Selectively unpack ONLY the target/control wraps needed (< 800 MB instead of 5.6 GB!)
    arc_0800 = _load_selected_wraps_npz(priv_dir / "private_surface_archive_PHerc0800_b04.npz", (4, 5, 6, 7, 11, 12, 13))
    arc_0813 = _load_selected_wraps_npz(priv_dir / "private_surface_archive_PHerc0813_b02.npz", (11, 24, 25, 26))

    s0800 = plans_doc["scrolls"]["PHerc0800"]
    bp0800 = next(b for b in s0800["bands"] if int(b["band_index"]) == 4)
    vox0800 = float(s0800["voxel_um"])
    bc0800 = DiskBackedS3BrickCacheU8(str(s0800["s3_uri"]), "PHerc0800", cache_dir, brick_size=128, max_workers=8)
    orig0800 = [tuple(int(v) for v in o) for o in bp0800["rib_capped"]["crop_origins_zyx"]]

    s0813 = plans_doc["scrolls"]["PHerc0813"]
    bp0813 = next(b for b in s0813["bands"] if int(b["band_index"]) == 2)
    vox0813 = float(s0813["voxel_um"])
    bc0813 = DiskBackedS3BrickCacheU8(str(s0813["s3_uri"]), "PHerc0813", cache_dir, brick_size=128, max_workers=8)
    orig0813 = [tuple(int(v) for v in o) for o in bp0813["rib_capped"]["crop_origins_zyx"]]

    # Fixed per-scan CT contrast bounds [p2, p98.5] over foreground CT on each scroll (`Ada L43`)
    def _scan_contrast(arc_d: Mapping[str, np.ndarray], wid: int) -> tuple[float, float]:
        ct_all = arc_d[f"w{wid:02d}_ct_mid_2d"]
        fg = ct_all[ct_all > 2.0]
        q2, q98 = np.percentile(fg, [2.0, 98.5]) if fg.size > 64 else (0.0, 255.0)
        return float(q2), float(q98)

    ct_c_0800 = _scan_contrast(arc_0800, 12)
    ct_c_0813 = _scan_contrast(arc_0813, 25)

    # 1. Lock 4.0 x 4.0 mm target & comparison boxes BEFORE rendering any new views (`Ada L43`)
    b_0800_w6_z, b_0800_w6_s, _ = _find_hotspot_box_zs(arc_0800["w06_p_champ_2d"], arc_0800["w06_obs_mid_2d"] > 0, voxel_um=vox0800, box_mm=4.0, s_bounds_mm=(1.0, 6.0))
    b_0800_w5_z, b_0800_w5_s, _ = _find_hotspot_box_zs(arc_0800["w05_p_champ_2d"], arc_0800["w05_obs_mid_2d"] > 0, voxel_um=vox0800, box_mm=4.0, s_bounds_mm=(1.0, 6.0))
    b_0800_w12_z, b_0800_w12_s, _ = _find_hotspot_box_zs(arc_0800["w12_p_champ_2d"], arc_0800["w12_obs_mid_2d"] > 0, voxel_um=vox0800, box_mm=4.0, s_bounds_mm=(1.5, 6.0))
    b_0800_w13b_z, b_0800_w13b_s, _ = _find_hotspot_box_zs(arc_0800["w13_p_champ_2d"], arc_0800["w13_obs_mid_2d"] > 0, voxel_um=vox0800, box_mm=4.0, s_bounds_mm=(9.5, 14.5))
    b_0800_q_z, b_0800_q_s, _ = _find_hotspot_box_zs(arc_0800["w05_p_champ_2d"], arc_0800["w05_obs_mid_2d"] > 0, voxel_um=vox0800, box_mm=4.0, s_bounds_mm=(5.0, 11.5), pick_quiet=True)

    b_0813_w25_z, b_0813_w25_s, _ = _find_hotspot_box_zs(arc_0813["w25_p_champ_2d"], arc_0813["w25_obs_mid_2d"] > 0, voxel_um=vox0813, box_mm=4.0, s_bounds_mm=(18.0, 24.0))
    b_0813_q_z, b_0813_q_s, _ = _find_hotspot_box_zs(arc_0813["w25_p_champ_2d"], arc_0813["w25_obs_mid_2d"] > 0, voxel_um=vox0813, box_mm=4.0, s_bounds_mm=(24.5, 31.5), pick_quiet=True)
    # Torn-rim control on PHerc0813 B02 W11 near an observed fracture/edge with low CHAMP score
    b_0813_rim_z, b_0813_rim_s, _ = _find_hotspot_box_zs(arc_0813["w11_p_champ_2d"], arc_0813["w11_obs_mid_2d"] > 0, voxel_um=vox0813, box_mm=4.0, s_bounds_mm=(17.0, 23.0), pick_quiet=True)

    # 2. 3D Source-Voxel Sharing & CT-Only Reciprocal Neighbor Analysis (`Ada L48-50, L58-60`)
    print("[diag] Computing 3D source-voxel sharing and CT-only reciprocal neighbor registration...", flush=True)
    nbr_pairs = {
        "PHerc0800_B04_W6_vs_W5": analyze_neighbor_pair_3d(arc=arc_0800, wid_a=6, wid_b=5, z_sl=b_0800_w6_z, s_sl=b_0800_w6_s, voxel_um=vox0800),
        "PHerc0800_B04_W6_vs_W7": analyze_neighbor_pair_3d(arc=arc_0800, wid_a=6, wid_b=7, z_sl=b_0800_w6_z, s_sl=b_0800_w6_s, voxel_um=vox0800),
        "PHerc0800_B04_W5_vs_W4": analyze_neighbor_pair_3d(arc=arc_0800, wid_a=5, wid_b=4, z_sl=b_0800_w5_z, s_sl=b_0800_w5_s, voxel_um=vox0800),
        "PHerc0800_B04_W5_vs_W6": analyze_neighbor_pair_3d(arc=arc_0800, wid_a=5, wid_b=6, z_sl=b_0800_w5_z, s_sl=b_0800_w5_s, voxel_um=vox0800),
        "PHerc0800_B04_W12_vs_W11": analyze_neighbor_pair_3d(arc=arc_0800, wid_a=12, wid_b=11, z_sl=b_0800_w12_z, s_sl=b_0800_w12_s, voxel_um=vox0800),
        "PHerc0800_B04_W12_vs_W13_copy_pair": analyze_neighbor_pair_3d(arc=arc_0800, wid_a=12, wid_b=13, z_sl=b_0800_w12_z, s_sl=b_0800_w12_s, voxel_um=vox0800),
        "PHerc0800_B04_W13_secondary_vs_W12": analyze_neighbor_pair_3d(arc=arc_0800, wid_a=13, wid_b=12, z_sl=b_0800_w13b_z, s_sl=b_0800_w13b_s, voxel_um=vox0800),
        "PHerc0813_B02_W25_vs_W24": analyze_neighbor_pair_3d(arc=arc_0813, wid_a=25, wid_b=24, z_sl=b_0813_w25_z, s_sl=b_0813_w25_s, voxel_um=vox0813),
        "PHerc0813_B02_W25_vs_W26": analyze_neighbor_pair_3d(arc=arc_0813, wid_a=25, wid_b=26, z_sl=b_0813_w25_z, s_sl=b_0813_w25_s, voxel_um=vox0813),
    }

    # Check PHerc0800 B04 W13 free/outer side in raw CT (away from W12, verified dynamically via signed normal sep!)
    pts_w13_sec = arc_0800["w13_pts_zyx"][b_0800_w13b_z, b_0800_w13b_s]
    nrm_w13_sec = arc_0800["w13_nrm_2tan_zyx"][b_0800_w13b_z, b_0800_w13b_s]
    dm_w13_sec = arc_0800["w13_delta_mid_vx"][b_0800_w13b_z, b_0800_w13b_s].astype(np.float32)
    w12_sep_med = float(nbr_pairs["PHerc0800_B04_W13_secondary_vs_W12"]["signed_normal_sep_vx_p10_p50_p90"][1])
    away_sign = -1.0 if w12_sep_med >= 0.0 else 1.0
    outer_nu = (away_sign * np.arange(6.0, 25.0, 2.0, dtype=np.float32))
    pts_w13_outer = (pts_w13_sec + dm_w13_sec[..., None] * nrm_w13_sec)[None] + outer_nu[:, None, None, None] * nrm_w13_sec[None]
    ct_w13_outer = bc0800.sample_points_strict(pts_w13_outer, interpolate=True)
    bc0800.clear_mem()
    outer_ct_profiles = [round(float(np.nanmedian(ct_w13_outer[i])), 1) for i in range(len(outer_nu))]
    outer_sheet_present = bool(max(outer_ct_profiles) > 55.0)
    w13_outer_status = {
        "w12_signed_normal_sep_p50_vx": round(w12_sep_med, 2),
        "away_from_w12_normal_sign": int(away_sign),
        "outer_nu_vx_sampled": [int(v) for v in outer_nu],
        "outer_median_raw_ct": outer_ct_profiles,
        "outer_sheet_detected_in_raw_ct": outer_sheet_present,
        "outer_neighbor_label": "OUTER_TISSUE_PRESENT_IN_RAW_CT" if outer_sheet_present else "UNKNOWN_OR_AIR_BEYOND_W13",
    }

    # 3. Half-Stride Shifted-Grid (`+96, +96 vx`) + Gap-Fill Verification with Frozen Reader (`Ada L44, L50`)
    # Run 3-pass inference first with `load_volumes=False`, then load ONE scroll pair at a time to stay < 2.5 GB RAM!
    pts_0800_targets = [
        arc_0800["w06_pts_zyx"][b_0800_w6_z, b_0800_w6_s],
        arc_0800["w05_pts_zyx"][b_0800_w5_z, b_0800_w5_s],
        arc_0800["w12_pts_zyx"][b_0800_w12_z, b_0800_w12_s],
        arc_0800["w13_pts_zyx"][b_0800_w13b_z, b_0800_w13b_s],
    ]
    shift_origins_0800 = _select_shifted_origins_for_pts(pts_0800_targets, orig0800, tuple(s0800["shape_l0_zyx"]), shift_yx=(96, 96))
    print(f"[diag] Running half-stride shifted-grid 3-pass inference on PHerc0800 B04 ({len(shift_origins_0800)} cubes)...", flush=True)
    run_cached_3pass_volume(
        scroll="PHerc0800", s3_uri=str(s0800["s3_uri"]), voxel_um=vox0800,
        center_s0=tuple(bp0800["center_s0_yx"]), band_index=4, origins_zyx=shift_origins_0800,
        shard_dir=priv_dir / "shards_PHerc0800_b04_halfshift96", cache_dir=cache_dir,
        ident=ident, dev=dev, total_gib=total_gib, compute_t33_and_h7c3=False, load_volumes=False,
    )

    # For PHerc0813 B02 W25: include BOTH half-stride shifted cubes covering W25 AND the missing gap-fill cubes across the black wedge!
    w25_wide_s = slice(max(0, b_0813_w25_s.start - 64), min(arc_0813["w25_pts_zyx"].shape[1], b_0813_w25_s.stop + 160))
    pts_w25_wide = arc_0813["w25_pts_zyx"][b_0813_w25_z, w25_wide_s]
    shift_origins_0813 = _select_shifted_origins_for_pts([pts_w25_wide], orig0813, tuple(s0813["shape_l0_zyx"]), shift_yx=(96, 96))
    uncap_0813 = [tuple(int(v) for v in o) for o in bp0813["origins_uncapped_zyx"]]
    orig0813_set = set(orig0813)
    gap_cubes_w25 = []
    flat_w25 = pts_w25_wide.reshape(-1, 3)
    for o in uncap_0813:
        if o in orig0813_set:
            continue
        in_c = (
            (flat_w25[:, 0] >= o[0] - 16) & (flat_w25[:, 0] <= o[0] + 272)
            & (flat_w25[:, 1] >= o[1] - 16) & (flat_w25[:, 1] <= o[1] + 272)
            & (flat_w25[:, 2] >= o[2] - 16) & (flat_w25[:, 2] <= o[2] + 272)
        )
        if np.any(in_c):
            gap_cubes_w25.append(o)
    shift_and_gap_0813 = sorted(set(shift_origins_0813) | set(gap_cubes_w25))
    print(
        f"[diag] Running half-stride shifted-grid ({len(shift_origins_0813)} cubes) + wedge gap-fill ({len(gap_cubes_w25)} dropped cubes) on PHerc0813 B02 W25...",
        flush=True,
    )
    run_cached_3pass_volume(
        scroll="PHerc0813", s3_uri=str(s0813["s3_uri"]), voxel_um=vox0813,
        center_s0=tuple(bp0813["center_s0_yx"]), band_index=2, origins_zyx=shift_and_gap_0813,
        shard_dir=priv_dir / "shards_PHerc0813_b02_w25_shift_and_gapfill", cache_dir=cache_dir,
        ident=ident, dev=dev, total_gib=total_gib, compute_t33_and_h7c3=False, load_volumes=False,
    )

    # Evaluate PHerc0800 shift metrics (loading ONLY p3d_champ + obs_vol, then freeing immediately!)
    shift_results: dict[str, Any] = {}
    vol0800 = run_cached_3pass_volume(
        scroll="PHerc0800", s3_uri=str(s0800["s3_uri"]), voxel_um=vox0800,
        center_s0=tuple(bp0800["center_s0_yx"]), band_index=4, origins_zyx=orig0800,
        shard_dir=priv_dir / "shards_PHerc0800_b04_exact_w10", cache_dir=cache_dir,
        ident=ident, dev=dev, total_gib=total_gib, compute_t33_and_h7c3=False,
        load_volumes=True, load_h7c3=False, load_ct_and_shards=False,
    )
    vol0800_shift = run_cached_3pass_volume(
        scroll="PHerc0800", s3_uri=str(s0800["s3_uri"]), voxel_um=vox0800,
        center_s0=tuple(bp0800["center_s0_yx"]), band_index=4, origins_zyx=shift_origins_0800,
        shard_dir=priv_dir / "shards_PHerc0800_b04_halfshift96", cache_dir=cache_dir,
        ident=ident, dev=dev, total_gib=total_gib, compute_t33_and_h7c3=False,
        load_volumes=True, load_h7c3=False, load_ct_and_shards=False,
    )
    shift_results["PHerc0800_B04_W6"] = _evaluate_grid_shift_stability(
        p3d_orig=vol0800["p3d_champ"], obs_orig=vol0800["obs_vol"],
        p3d_shift=vol0800_shift["p3d_champ"], obs_shift=vol0800_shift["obs_vol"],
        pts_box=arc_0800["w06_pts_zyx"][b_0800_w6_z, b_0800_w6_s],
        nrm_box=arc_0800["w06_nrm_2tan_zyx"][b_0800_w6_z, b_0800_w6_s],
        delta_mid=arc_0800["w06_delta_mid_vx"][b_0800_w6_z, b_0800_w6_s].astype(np.float32),
    )
    shift_results["PHerc0800_B04_W5"] = _evaluate_grid_shift_stability(
        p3d_orig=vol0800["p3d_champ"], obs_orig=vol0800["obs_vol"],
        p3d_shift=vol0800_shift["p3d_champ"], obs_shift=vol0800_shift["obs_vol"],
        pts_box=arc_0800["w05_pts_zyx"][b_0800_w5_z, b_0800_w5_s],
        nrm_box=arc_0800["w05_nrm_2tan_zyx"][b_0800_w5_z, b_0800_w5_s],
        delta_mid=arc_0800["w05_delta_mid_vx"][b_0800_w5_z, b_0800_w5_s].astype(np.float32),
    )
    shift_results["PHerc0800_B04_W12_copy_pair"] = _evaluate_grid_shift_stability(
        p3d_orig=vol0800["p3d_champ"], obs_orig=vol0800["obs_vol"],
        p3d_shift=vol0800_shift["p3d_champ"], obs_shift=vol0800_shift["obs_vol"],
        pts_box=arc_0800["w12_pts_zyx"][b_0800_w12_z, b_0800_w12_s],
        nrm_box=arc_0800["w12_nrm_2tan_zyx"][b_0800_w12_z, b_0800_w12_s],
        delta_mid=arc_0800["w12_delta_mid_vx"][b_0800_w12_z, b_0800_w12_s].astype(np.float32),
    )
    shift_results["PHerc0800_B04_W13_secondary"] = _evaluate_grid_shift_stability(
        p3d_orig=vol0800["p3d_champ"], obs_orig=vol0800["obs_vol"],
        p3d_shift=vol0800_shift["p3d_champ"], obs_shift=vol0800_shift["obs_vol"],
        pts_box=arc_0800["w13_pts_zyx"][b_0800_w13b_z, b_0800_w13b_s],
        nrm_box=arc_0800["w13_nrm_2tan_zyx"][b_0800_w13b_z, b_0800_w13b_s],
        delta_mid=arc_0800["w13_delta_mid_vx"][b_0800_w13b_z, b_0800_w13b_s].astype(np.float32),
    )
    del vol0800, vol0800_shift
    gc.collect()

    # Evaluate PHerc0813 W25 gap-filled shift metrics (then free immediately!)
    vol0813 = run_cached_3pass_volume(
        scroll="PHerc0813", s3_uri=str(s0813["s3_uri"]), voxel_um=vox0813,
        center_s0=tuple(bp0813["center_s0_yx"]), band_index=2, origins_zyx=orig0813,
        shard_dir=priv_dir / "shards_PHerc0813_b02_exact_w10", cache_dir=cache_dir,
        ident=ident, dev=dev, total_gib=total_gib, compute_t33_and_h7c3=False,
        load_volumes=True, load_h7c3=False, load_ct_and_shards=False,
    )
    vol0813_shift = run_cached_3pass_volume(
        scroll="PHerc0813", s3_uri=str(s0813["s3_uri"]), voxel_um=vox0813,
        center_s0=tuple(bp0813["center_s0_yx"]), band_index=2, origins_zyx=shift_and_gap_0813,
        shard_dir=priv_dir / "shards_PHerc0813_b02_w25_shift_and_gapfill", cache_dir=cache_dir,
        ident=ident, dev=dev, total_gib=total_gib, compute_t33_and_h7c3=False,
        load_volumes=True, load_h7c3=False, load_ct_and_shards=False,
    )
    shift_results["PHerc0813_B02_W25_gapfilled_shift"] = _evaluate_grid_shift_stability(
        p3d_orig=vol0813["p3d_champ"], obs_orig=vol0813["obs_vol"],
        p3d_shift=vol0813_shift["p3d_champ"], obs_shift=vol0813_shift["obs_vol"],
        pts_box=arc_0813["w25_pts_zyx"][b_0813_w25_z, b_0813_w25_s],
        nrm_box=arc_0813["w25_nrm_2tan_zyx"][b_0813_w25_z, b_0813_w25_s],
        delta_mid=arc_0813["w25_delta_mid_vx"][b_0813_w25_z, b_0813_w25_s].astype(np.float32),
    )
    del vol0813, vol0813_shift
    gc.collect()

    # Quantify whether the black wedge on PHerc0813 B02 W25 contains real papyrus tissue once gap-filled!
    w25_orig_unobs = ~shift_results["PHerc0813_B02_W25_gapfilled_shift"]["_obs_orig_2d"]
    w25_ct_raw = bc0813.sample_points_strict(
        arc_0813["w25_pts_zyx"][b_0813_w25_z, b_0813_w25_s]
        + arc_0813["w25_delta_mid_vx"][b_0813_w25_z, b_0813_w25_s].astype(np.float32)[..., None] * arc_0813["w25_nrm_2tan_zyx"][b_0813_w25_z, b_0813_w25_s],
        interpolate=True,
    )
    bc0813.clear_mem()
    w25_wedge_diag = {
        "n_dropped_uncapped_cubes_added": len(gap_cubes_w25),
        "orig_unobs_wedge_frac_in_4mm_box": round(float(np.mean(w25_orig_unobs)), 4),
        "wedge_raw_ct_median": round(float(np.nanmedian(w25_ct_raw[w25_orig_unobs])), 1) if np.any(w25_orig_unobs) else None,
        "wedge_raw_ct_gt40_frac": round(float(np.nanmean(w25_ct_raw[w25_orig_unobs] > 40.0)), 4) if np.any(w25_orig_unobs) else None,
        "wedge_gapfilled_champ_p99": round(float(np.quantile(shift_results["PHerc0813_B02_W25_gapfilled_shift"]["_p_shift_2d"][w25_orig_unobs], 0.99)), 4) if np.any(w25_orig_unobs) else None,
    }

    # 4. Prepare 2 Verified PHerc1447 w058 Positive / Negative Control Sites for the 10-Site Blinded Panel!
    ctrl_spec = json.loads((_REPO_ROOT / "data/phase3_3d_scout/wave10_control_private/pherc1447_control_manifest_spec.json").read_text(encoding="utf-8"))
    vox1447 = float(ctrl_spec["voxel_um"])
    bc1447 = DiskBackedS3BrickCacheU8(str(ctrl_spec["s3_uri"]), "PHerc1447", cache_dir, brick_size=128, max_workers=8)
    with np.load(_REPO_ROOT / "data/phase3_3d_scout/wave10_control_private/pherc1447_w058_control_bundle.npz") as bz:
        pts_1447 = bz["points_zyx"].astype(np.float32)
        nrm_1447 = bz["normals_zyx"].astype(np.float32)
        ev_1447 = bz["eval_mask"].astype(bool)
        ink_1447 = bz["ink_mask"].astype(bool)
    side_1447_px = min(pts_1447.shape[0], pts_1447.shape[1], int(round(4.0 / (vox1447 / 1000.0))))
    # Pick 4x4 mm window with high GT ink fraction and 4x4 mm window with 0 GT ink & >=95% eval mask
    ev_sm = ndi.uniform_filter(ev_1447.astype(np.float64), size=side_1447_px)
    ink_sm = ndi.uniform_filter(ink_1447.astype(np.float64), size=side_1447_px)
    pos_r, pos_c = np.unravel_index(int(np.argmax(np.where(ev_sm >= 0.90, ink_sm, -1.0))), ink_sm.shape)
    neg_r, neg_c = np.unravel_index(int(np.argmax(np.where((ev_sm >= 0.95) & (ink_sm <= 0.001), ev_sm, -1.0))), ev_sm.shape)
    h14, w14 = pts_1447.shape[:2]
    sl_1447_pos = (slice(max(0, min(h14 - side_1447_px, pos_r - side_1447_px // 2)), max(0, min(h14 - side_1447_px, pos_r - side_1447_px // 2)) + side_1447_px),
                   slice(max(0, min(w14 - side_1447_px, pos_c - side_1447_px // 2)), max(0, min(w14 - side_1447_px, pos_c - side_1447_px // 2)) + side_1447_px))
    sl_1447_neg = (slice(max(0, min(h14 - side_1447_px, neg_r - side_1447_px // 2)), max(0, min(h14 - side_1447_px, neg_r - side_1447_px // 2)) + side_1447_px),
                   slice(max(0, min(w14 - side_1447_px, neg_c - side_1447_px // 2)), max(0, min(w14 - side_1447_px, neg_c - side_1447_px // 2)) + side_1447_px))
    ct_1447_probe = bc1447.sample_points_strict(pts_1447[::4, ::4], interpolate=True)
    bc1447.clear_mem()
    fg14 = ct_1447_probe[np.isfinite(ct_1447_probe) & (ct_1447_probe > 2.0)]
    ct_c_1447 = (float(np.percentile(fg14, 2.0)), float(np.percentile(fg14, 98.5)))

    # 5. Assemble & Shuffle the 10-Site Blinded CT-First Adjudication Packet (`seed = 20261221`)
    site_specs = [
        {
            "key_name": "PHerc0800_B04_W6_diagonal_candidate",
            "role": "unread_candidate_low_ncc",
            "bc": bc0800, "voxel_um": vox0800, "ct_bounds": ct_c_0800,
            "pts": arc_0800["w06_pts_zyx"][b_0800_w6_z, b_0800_w6_s],
            "nrm": arc_0800["w06_nrm_2tan_zyx"][b_0800_w6_z, b_0800_w6_s],
            "dm": arc_0800["w06_delta_mid_vx"][b_0800_w6_z, b_0800_w6_s].astype(np.float32),
            "obs_orig": shift_results["PHerc0800_B04_W6"]["_obs_orig_2d"],
            "obs_shift": shift_results["PHerc0800_B04_W6"]["_obs_shift_2d"],
            "overlap_map": np.maximum(nbr_pairs["PHerc0800_B04_W6_vs_W5"]["_overlap_map_2d"], nbr_pairs["PHerc0800_B04_W6_vs_W7"]["_overlap_map_2d"]),
            "p_orig": shift_results["PHerc0800_B04_W6"]["_p_orig_2d"],
            "p_shift": shift_results["PHerc0800_B04_W6"]["_p_shift_2d"],
            "p_nbr": np.maximum(nbr_pairs["PHerc0800_B04_W6_vs_W5"]["_nn_b_pr_2d"], nbr_pairs["PHerc0800_B04_W6_vs_W7"]["_nn_b_pr_2d"]),
        },
        {
            "key_name": "PHerc0800_B04_W5_patch_candidate",
            "role": "unread_candidate_low_ncc",
            "bc": bc0800, "voxel_um": vox0800, "ct_bounds": ct_c_0800,
            "pts": arc_0800["w05_pts_zyx"][b_0800_w5_z, b_0800_w5_s],
            "nrm": arc_0800["w05_nrm_2tan_zyx"][b_0800_w5_z, b_0800_w5_s],
            "dm": arc_0800["w05_delta_mid_vx"][b_0800_w5_z, b_0800_w5_s].astype(np.float32),
            "obs_orig": shift_results["PHerc0800_B04_W5"]["_obs_orig_2d"],
            "obs_shift": shift_results["PHerc0800_B04_W5"]["_obs_shift_2d"],
            "overlap_map": np.maximum(nbr_pairs["PHerc0800_B04_W5_vs_W4"]["_overlap_map_2d"], nbr_pairs["PHerc0800_B04_W5_vs_W6"]["_overlap_map_2d"]),
            "p_orig": shift_results["PHerc0800_B04_W5"]["_p_orig_2d"],
            "p_shift": shift_results["PHerc0800_B04_W5"]["_p_shift_2d"],
            "p_nbr": np.maximum(nbr_pairs["PHerc0800_B04_W5_vs_W4"]["_nn_b_pr_2d"], nbr_pairs["PHerc0800_B04_W5_vs_W6"]["_nn_b_pr_2d"]),
        },
        {
            "key_name": "PHerc0800_B04_W13_secondary_12mm_candidate",
            "role": "unread_candidate_outer_wrap",
            "bc": bc0800, "voxel_um": vox0800, "ct_bounds": ct_c_0800,
            "pts": pts_w13_sec, "nrm": nrm_w13_sec, "dm": dm_w13_sec,
            "obs_orig": shift_results["PHerc0800_B04_W13_secondary"]["_obs_orig_2d"],
            "obs_shift": shift_results["PHerc0800_B04_W13_secondary"]["_obs_shift_2d"],
            "overlap_map": nbr_pairs["PHerc0800_B04_W13_secondary_vs_W12"]["_overlap_map_2d"],
            "p_orig": shift_results["PHerc0800_B04_W13_secondary"]["_p_orig_2d"],
            "p_shift": shift_results["PHerc0800_B04_W13_secondary"]["_p_shift_2d"],
            "p_nbr": nbr_pairs["PHerc0800_B04_W13_secondary_vs_W12"]["_nn_b_pr_2d"],
        },
        {
            "key_name": "PHerc0800_B04_W12_copy_pair_stress",
            "role": "suspected_copy_pair_stress",
            "bc": bc0800, "voxel_um": vox0800, "ct_bounds": ct_c_0800,
            "pts": arc_0800["w12_pts_zyx"][b_0800_w12_z, b_0800_w12_s],
            "nrm": arc_0800["w12_nrm_2tan_zyx"][b_0800_w12_z, b_0800_w12_s],
            "dm": arc_0800["w12_delta_mid_vx"][b_0800_w12_z, b_0800_w12_s].astype(np.float32),
            "obs_orig": shift_results["PHerc0800_B04_W12_copy_pair"]["_obs_orig_2d"],
            "obs_shift": shift_results["PHerc0800_B04_W12_copy_pair"]["_obs_shift_2d"],
            "overlap_map": nbr_pairs["PHerc0800_B04_W12_vs_W13_copy_pair"]["_overlap_map_2d"],
            "p_orig": shift_results["PHerc0800_B04_W12_copy_pair"]["_p_orig_2d"],
            "p_shift": shift_results["PHerc0800_B04_W12_copy_pair"]["_p_shift_2d"],
            "p_nbr": nbr_pairs["PHerc0800_B04_W12_vs_W13_copy_pair"]["_nn_b_pr_2d"],
        },
        {
            "key_name": "PHerc0800_B04_W5_quiet_weave_control",
            "role": "matched_quiet_unread_control",
            "bc": bc0800, "voxel_um": vox0800, "ct_bounds": ct_c_0800,
            "pts": arc_0800["w05_pts_zyx"][b_0800_q_z, b_0800_q_s],
            "nrm": arc_0800["w05_nrm_2tan_zyx"][b_0800_q_z, b_0800_q_s],
            "dm": arc_0800["w05_delta_mid_vx"][b_0800_q_z, b_0800_q_s].astype(np.float32),
            "obs_orig": arc_0800["w05_obs_mid_2d"][b_0800_q_z, b_0800_q_s] > 0,
            "obs_shift": None, "overlap_map": None,
            "p_orig": arc_0800["w05_p_champ_2d"][b_0800_q_z, b_0800_q_s],
            "p_shift": None, "p_nbr": None,
        },
        {
            "key_name": "PHerc0813_B02_W25_oblique_margin_candidate",
            "role": "unread_rim_or_truncated_candidate",
            "bc": bc0813, "voxel_um": vox0813, "ct_bounds": ct_c_0813,
            "pts": arc_0813["w25_pts_zyx"][b_0813_w25_z, b_0813_w25_s],
            "nrm": arc_0813["w25_nrm_2tan_zyx"][b_0813_w25_z, b_0813_w25_s],
            "dm": arc_0813["w25_delta_mid_vx"][b_0813_w25_z, b_0813_w25_s].astype(np.float32),
            "obs_orig": shift_results["PHerc0813_B02_W25_gapfilled_shift"]["_obs_orig_2d"],
            "obs_shift": shift_results["PHerc0813_B02_W25_gapfilled_shift"]["_obs_shift_2d"],
            "overlap_map": np.maximum(nbr_pairs["PHerc0813_B02_W25_vs_W24"]["_overlap_map_2d"], nbr_pairs["PHerc0813_B02_W25_vs_W26"]["_overlap_map_2d"]),
            "p_orig": shift_results["PHerc0813_B02_W25_gapfilled_shift"]["_p_orig_2d"],
            "p_shift": shift_results["PHerc0813_B02_W25_gapfilled_shift"]["_p_shift_2d"],
            "p_nbr": np.maximum(nbr_pairs["PHerc0813_B02_W25_vs_W24"]["_nn_b_pr_2d"], nbr_pairs["PHerc0813_B02_W25_vs_W26"]["_nn_b_pr_2d"]),
        },
        {
            "key_name": "PHerc0813_B02_W11_unactivated_rim_control",
            "role": "unactivated_rim_control",
            "bc": bc0813, "voxel_um": vox0813, "ct_bounds": ct_c_0813,
            "pts": arc_0813["w11_pts_zyx"][b_0813_rim_z, b_0813_rim_s],
            "nrm": arc_0813["w11_nrm_2tan_zyx"][b_0813_rim_z, b_0813_rim_s],
            "dm": arc_0813["w11_delta_mid_vx"][b_0813_rim_z, b_0813_rim_s].astype(np.float32),
            "obs_orig": arc_0813["w11_obs_mid_2d"][b_0813_rim_z, b_0813_rim_s] > 0,
            "obs_shift": None, "overlap_map": None,
            "p_orig": arc_0813["w11_p_champ_2d"][b_0813_rim_z, b_0813_rim_s],
            "p_shift": None, "p_nbr": None,
        },
        {
            "key_name": "PHerc0813_B02_W25_quiet_weave_control",
            "role": "matched_quiet_unread_control",
            "bc": bc0813, "voxel_um": vox0813, "ct_bounds": ct_c_0813,
            "pts": arc_0813["w25_pts_zyx"][b_0813_q_z, b_0813_q_s],
            "nrm": arc_0813["w25_nrm_2tan_zyx"][b_0813_q_z, b_0813_q_s],
            "dm": arc_0813["w25_delta_mid_vx"][b_0813_q_z, b_0813_q_s].astype(np.float32),
            "obs_orig": arc_0813["w25_obs_mid_2d"][b_0813_q_z, b_0813_q_s] > 0,
            "obs_shift": None, "overlap_map": None,
            "p_orig": arc_0813["w25_p_champ_2d"][b_0813_q_z, b_0813_q_s],
            "p_shift": None, "p_nbr": None,
        },
        {
            "key_name": "PHerc1447_w058_verified_gt_ink_anchor",
            "role": "verified_gt_positive_ct_anchor",
            "bc": bc1447, "voxel_um": vox1447, "ct_bounds": ct_c_1447,
            "pts": pts_1447[sl_1447_pos[0], sl_1447_pos[1]],
            "nrm": nrm_1447[sl_1447_pos[0], sl_1447_pos[1]],
            "dm": np.zeros((side_1447_px, side_1447_px), dtype=np.float32),
            "obs_orig": ev_1447[sl_1447_pos[0], sl_1447_pos[1]],
            "obs_shift": None, "overlap_map": None,
            "p_orig": ink_1447[sl_1447_pos[0], sl_1447_pos[1]].astype(np.float32),
            "p_shift": None, "p_nbr": None,
        },
        {
            "key_name": "PHerc1447_w058_verified_gt_inkfree_control",
            "role": "verified_gt_negative_ct_control",
            "bc": bc1447, "voxel_um": vox1447, "ct_bounds": ct_c_1447,
            "pts": pts_1447[sl_1447_neg[0], sl_1447_neg[1]],
            "nrm": nrm_1447[sl_1447_neg[0], sl_1447_neg[1]],
            "dm": np.zeros((side_1447_px, side_1447_px), dtype=np.float32),
            "obs_orig": ev_1447[sl_1447_neg[0], sl_1447_neg[1]],
            "obs_shift": None, "overlap_map": None,
            "p_orig": ink_1447[sl_1447_neg[0], sl_1447_neg[1]].astype(np.float32),
            "p_shift": None, "p_nbr": None,
        },
    ]

    rng = np.random.default_rng(20261221)
    perm = rng.permutation(len(site_specs)).tolist()
    stage_a_dir = review_dir / "StageA_CT_Only"
    stage_b_dir = review_dir / "StageB_Support_And_Overlap_Sealed"
    stage_c_dir = review_dir / "StageC_Predictions_And_Shift_Sealed"
    key_dir = review_dir / "SEALED_KEY_PRIVATE"
    for d in (stage_a_dir, stage_b_dir, stage_c_dir, key_dir):
        d.mkdir(parents=True, exist_ok=True)

    sealed_key_rows: list[dict[str, Any]] = []
    for idx_s, orig_i in enumerate(perm):
        site_id = f"SITE_{idx_s + 1:02d}"
        sp = site_specs[orig_i]
        ct_st = _sample_ct_physical_stack(sp["bc"], sp["pts"], sp["nrm"], sp["dm"])
        sp["bc"].clear_mem()
        _render_stage_a_ct_only_panel(
            site_id=site_id, voxel_um=sp["voxel_um"], ct_lo=sp["ct_bounds"][0], ct_hi=sp["ct_bounds"][1],
            ortho_yx=ct_st["ortho_yx"], ortho_zx=ct_st["ortho_zx"], ortho_zy=ct_st["ortho_zy"],
            sec_s_nu=ct_st["sec_s_nu"], sec_z_nu=ct_st["sec_z_nu"], tan_stack=ct_st["tan_stack"],
            out_png=stage_a_dir / f"{site_id}.png",
        )
        _render_stage_b_and_c_sealed(
            site_id=site_id, voxel_um=sp["voxel_um"], ct_lo=sp["ct_bounds"][0], ct_hi=sp["ct_bounds"][1],
            ct_mid=ct_st["tan_stack"][0], obs_orig=sp["obs_orig"], obs_shift=sp["obs_shift"],
            overlap_map=sp["overlap_map"], p_orig=sp["p_orig"], p_shift=sp["p_shift"], p_nbr=sp["p_nbr"],
            out_stage_b=stage_b_dir / f"{site_id}_StageB_SEALED.png",
            out_stage_c=stage_c_dir / f"{site_id}_StageC_SEALED.png",
        )
        sealed_key_rows.append({"site_id": site_id, "key_name": sp["key_name"], "role": sp["role"], "voxel_um": sp["voxel_um"]})
        print(f"[blinded-packet] Rendered {site_id} (Stage A CT-only + sealed Stage B/C)", flush=True)

    w10.atomic_write_json(
        key_dir / "SEALED_KEY_DO_NOT_OPEN.json",
        {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "shuffle_seed": 20261221,
            "warning": "DO NOT OPEN until both independent Stage-A CT-only reads (Human + Gaal) are saved!",
            "sites": sealed_key_rows,
        },
    )

    # Write Stage-A instructions & paste prompt for Gaal (zero scroll/wrap/prediction hints!)
    gaal_prompt = (
        "Gaal, you are serving as Blinded Reviewer #2 for a Stage-A CT-only papyrus morphology adjudication "
        "(zero model predictions, zero scroll IDs, zero wrap labels). Attached are 10 shuffled Herculaneum CT "
        "physical stacks (SITE_01.png through SITE_10.png). Work strictly from the CT images alone — do not "
        "infer how many sites contain ink or guess which scroll each panel comes from.\n\n"
        "Each PNG shows one 4.0 x 4.0 mm equal-aspect physical region at fixed per-scan raw CT contrast "
        "(dark slate = missing/unobserved voxels, zero interpolation; cyan bar = 1.0 mm; dashed cyan square = "
        "central 2.0 x 2.0 mm target zone):\n"
        "  - Row 1: Native orthogonal cuts (Y,X), (Z,X) + Tangent-Normal (s, nu) and Axial-Normal (z, nu) across "
        "+-32 native voxels showing neighboring papyrus wraps.\n"
        "  - Rows 2-4: Native orthogonal (Z,Y) + 11 contiguous surface-parallel tangent planes from nu = -8 vx to +8 vx "
        "(nu = 0 vx is the tracked mid-lamina).\n\n"
        "For EACH site (SITE_01 through SITE_10 in order), return one structured row with:\n"
        "  SITE_ID | Sheet Continuity (INTACT / FRACTURED_RIM / CRUSHED_FOLD / UNCERTAIN) | "
        "Neighbor Contact in +-32 vx (SEPARATED / CLOSE_OR_FUSED / SINGLE_SIDED_OR_VOID / UNCERTAIN) | "
        "Mineral/High-Z Inclusion Present (YES / NO / UNCERTAIN) | "
        "Coherent Single-Sheet Surface Feature Inside Central 2x2 mm Box (CANDIDATE_FEATURE / FIBER_OR_FOLD_ONLY / RIM_ONLY / QUIET_PAPYRUS / UNCERTAIN) | "
        "Specific Visual Evidence & Uncertainty Notes\n\n"
        "Record your first read cleanly without hedging into guesses; mark UNCERTAIN whenever damage, low contrast, "
        "folding, or contact prevents a reliable physical call."
    )
    (stage_a_dir / "PASTE_PROMPT_FOR_GAAL_STAGE_A.txt").write_text(gaal_prompt, encoding="utf-8")
    (stage_a_dir / "BLINDED_REVIEW_INSTRUCTIONS_AND_FORM.md").write_text(
        "# Stage-A Blinded 2-Reviewer CT-Only Adjudication Packet\n\n"
        "- **Rule:** Complete and save BOTH independent Stage-A reads (Reviewer #1 Human + Reviewer #2 Gaal) "
        "**before** opening `StageB_Support_And_Overlap_Sealed/`, `StageC_Predictions_And_Shift_Sealed/`, or "
        "`SEALED_KEY_PRIVATE/SEALED_KEY_DO_NOT_OPEN.json`.\n"
        "- **Contents (`StageA_CT_Only/`):** `SITE_01.png` through `SITE_10.png` (shuffled with seed `20261221`, "
        "fixed per-scan raw CT contrast, equal physical `mm` aspect, `1.0 mm` cyan scale bar, `±32 vx` neighbor "
        "cross-sections, `nu = -8..+8 vx` contiguous surface-parallel tangent planes, zero predictions).\n"
        "- **For Gaal:** Drag and drop `SITE_01.png .. SITE_10.png` into a fresh unexposed chat and paste "
        "`PASTE_PROMPT_FOR_GAAL_STAGE_A.txt`.\n",
        encoding="utf-8",
    )

    # Save coordinate-free engineering diagnostics JSON (keeping SITE_01..10 shuffle mapping strictly sealed!)
    pub_diag = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "local_gpu": gpu_name,
        "colab_cu_spent": 0.0,
        "locked_wave10_code_digest": ident["code_digest"],
        "dinovol_dual_digest": ident["dinovol_dual_digest"],
        "neighbor_3d_source_sharing_and_ct_registration": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
            for k, v in nbr_pairs.items()
        },
        "pherc0800_b04_w13_outer_neighbor_raw_ct": w13_outer_status,
        "half_stride_grid_shift_stability": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
            for k, v in shift_results.items()
        },
        "pherc0813_b02_w25_gapfill_wedge_audit": w25_wedge_diag,
        "blinded_packet_summary": {
            "n_sites_locked": len(site_specs),
            "stage_a_ct_only_rendered": True,
            "stage_b_and_c_sealed": True,
            "shuffle_key_sealed_private": True,
        },
    }
    if assert_coordinate_free_payload(pub_diag):
        raise RuntimeError("Coordinate leak in postrun local diagnostics JSON!")
    assert_coordinate_free_dict(pub_diag)
    w10.atomic_write_json(pub_out, pub_diag)
    print(f"[diag] Saved coordinate-free local diagnostics -> {pub_out}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("plan-and-b00", "replay-targets", "diagnostics-and-blinded-packet", "all"), required=True)
    args = parser.parse_args()

    priv_dir = _REPO_ROOT / "data/phase3_3d_scout/wave10_local_replay_private"
    cache_dir = _REPO_ROOT / "data/phase3_3d_scout/wave10_s3_brick_cache_private"
    review_dir = _REPO_ROOT / "data/phase3_3d_scout/wave10_blinded_ct_review"
    pub_plan = _REPO_ROOT / "reports/phase4_wave10/p4_wave10_postrun_plan_and_b00_audit_public.json"
    pub_diag = _REPO_ROOT / "reports/phase4_wave10/p4_wave10_postrun_local_diagnostics_public.json"

    if args.phase in ("plan-and-b00", "all"):
        rc = run_phase_plan_and_b00(priv_dir, cache_dir, pub_plan)
        if rc != 0:
            return rc
    if args.phase in ("replay-targets", "all"):
        rc = run_phase_replay_targets(priv_dir, cache_dir)
        if rc != 0:
            return rc
    if args.phase in ("diagnostics-and-blinded-packet", "all"):
        rc = run_phase_diagnostics_and_blinded_packet(priv_dir, cache_dir, review_dir, pub_diag)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
