"""Phase 4 Wave 4 — Full 8-Scroll Multi-Probe Hotspot Triage & 38 mm Curved Ribbon Unwrap Sprint.

Executes our strict Two-Stage 3D Ink Detection Prize architecture across all 8 priority scrolls
(`PHerc1447, PHerc0211, PHerc1545, PHerc0358, PHerc0125, PHerc0257, PHerc0826, PHerc1203`):
  - Stage I (Strictly Independent `<= 2.5 mm` / `256^3` Crop-Local Inference, Exception-1 Umbilicus):
      * Phase 4A: 3 distinct reserved-Z `2x2x1` (`4`-cube `448x448x256`) probes/scroll scored
        unsupervised by Turn-5 `H5B-2` (`score_greek_column_hotspot(..., mode="probe")`) to lock
        onto the highest-scoring ink-candidate wrap `(z_win, y_hot, x_hot)`.
      * Phase 4B: Probe-locked narrow-band (`38.0 mm` arc, `+-0.80 mm` radial half-band, `3Z`,
        Level-4 foreground-trimmed, `<= 26 xy x 3 z = <= 78` independent `256^3` crops/scroll,
        reusing cached Phase-4A cubes), stitched via `Hann^3` into read-only `SparseRibbonVolume`.
      * Zero dense multi-GB bounding-box allocation: streams only unique touched `128^3` Level-0
        Zarr chunks from anonymous S3 via `S3BrickCacheU8` (`ThreadPoolExecutor`).
  - Stage II (Strictly Read-Only Viewing Camera & Unsupervised Column Ranking):
      * Turn-5 `T5-A` (`synchronize_and_unwrap_ribbon_sheets`, `method="H5A-3"`, `num_wraps=None`,
        `d_min=3.8`) verifying cryptographic `p3d_bytes_mutated == 0` and `non_crossing_preserved`.
      * Turn-5 `T5-B` (`score_greek_column_hotspot`, `mode="ribbon"`, `method="H5B-2"`) ranking all
        synchronized `~38 mm x 6 mm` strips and localizing top `10`-letter `HotspotBox` windows.

PRIVATE DISCOVERY RULE:
  - Per-scroll renders (`private_ribbon_<SCROLL>.png`), top strips (`_top_strips.npz`), and full
    coordinate metadata (`_summary.json`) write strictly to `--private-out-dir` and private HF
    (`phase4_private_ribbons/wave4`, asserted `private=True`).
  - `--public-out-json` (`p4_wave4_public_aggregate.json`) contains STRICTLY coordinate-free
    aggregate statistics (`ZERO` raw `[z, y, x]`, `umbilicus`, `anchor`, or `polar_bounds`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence
import warnings

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import zarr

_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    Path("/content/p4/src"),
    Path("/content/p4/scripts"),
    Path("/content/p3/src"),
    Path("/content/p3/scripts"),
    _SCRIPT_DIR.parent / "src",
    _SCRIPT_DIR,
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, compute_scroll_anchors
from vesuvius_lab.phase3_3d_scout import (
    SparseRibbonVolume,
    compute_coarse_scroll_foreground_mask,
    plan_compliant_curved_ribbon_grid,
)
from vesuvius_lab.prize_3d_compliance import RESERVED_SCROLL_INDEX, audit_3d_crop_size, normalize_scroll_id
from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler
from vesuvius_lab.turn5_operators import (
    score_greek_column_hotspot,
    synchronize_and_unwrap_ribbon_sheets,
)
from vesuvius_lab.wave3_pipeline import (
    WAVE3B_SPLAT_PRESETS,
    apply_fusion_v2_cube_sheets,
    build_wave3_fusion_v2,
    has_fast_eval_stem,
    infer_adapter_v2_cube_sheets_batched,
    infer_reader_v3_cube_sheets_batched,
    load_any_dinovol_adapter,
    splat_cube_rank_preserving,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))
DEFAULT_WAVE4_SCROLLS: tuple[str, ...] = (
    "PHerc1447",
    "PHerc0211",
    "PHerc1545",
    "PHerc0358",
    "PHerc0125",
    "PHerc0257",
    "PHerc0826",
    "PHerc1203",
)


def _open_s3_zarr_group(s3_uri: str) -> zarr.Group:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*metadata\\.json.*")
        store = zarr.storage.FsspecStore.from_url(
            s3_uri,
            read_only=True,
            storage_options={"anon": True},
        )
        try:
            return zarr.open_group(store=store, mode="r")
        except Exception:
            return zarr.open_group(store=store, mode="r", zarr_format=2)


class S3BrickCacheU8:
    """Chunk-aligned `128^3` `uint8` Level-0 S3 brick cache (streams each unique chunk at most once)."""

    def __init__(self, s3_uri: str, *, brick_size: int = 128, max_workers: int = 8) -> None:
        self.s3_uri = str(s3_uri)
        self.brick_size = int(brick_size)
        self.max_workers = int(max_workers)
        self._group = _open_s3_zarr_group(self.s3_uri)
        self._arr_l0 = self._group["0"]
        self.shape_zyx = tuple(int(v) for v in self._arr_l0.shape)
        self._bricks: dict[tuple[int, int, int], np.ndarray] = {}
        self.total_stream_s: float = 0.0
        self.n_bricks_fetched: int = 0

    def fetch_coarse_slice(self, level: int, z_lvl: int) -> np.ndarray:
        arr = self._group[str(int(level))]
        z_clamped = max(0, min(int(arr.shape[0]) - 1, int(z_lvl)))
        return np.asarray(arr[z_clamped, :, :], dtype=np.uint8)

    def _needed_bricks(self, origins: Sequence[tuple[int, int, int]], side: int) -> list[tuple[int, int, int]]:
        bs = self.brick_size
        needed: set[tuple[int, int, int]] = set()
        for oz, oy, ox in origins:
            for bz in range(oz // bs, (oz + side - 1) // bs + 1):
                for by in range(oy // bs, (oy + side - 1) // bs + 1):
                    for bx in range(ox // bs, (ox + side - 1) // bs + 1):
                        key = (bz, by, bx)
                        if key not in self._bricks:
                            needed.add(key)
        return sorted(needed)

    def _fetch_one_brick(self, key: tuple[int, int, int]) -> tuple[tuple[int, int, int], np.ndarray]:
        bz, by, bx = key
        bs = self.brick_size
        z0, y0, x0 = bz * bs, by * bs, bx * bs
        z1 = min(self.shape_zyx[0], z0 + bs)
        y1 = min(self.shape_zyx[1], y0 + bs)
        x1 = min(self.shape_zyx[2], x0 + bs)
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                raw = np.asarray(self._arr_l0[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
                if raw.shape == (bs, bs, bs):
                    return key, np.ascontiguousarray(raw, dtype=np.uint8)
                padded = np.zeros((bs, bs, bs), dtype=np.uint8)
                padded[: raw.shape[0], : raw.shape[1], : raw.shape[2]] = raw
                return key, padded
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed to stream S3 brick {key} from {self.s3_uri}: {last_err}")

    def prefetch_for_origins(self, origins: Sequence[tuple[int, int, int]], side: int = 256) -> float:
        missing = self._needed_bricks(origins, side)
        if not missing:
            return 0.0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(self._fetch_one_brick, key) for key in missing]
            for fut in as_completed(futs):
                key, arr = fut.result()
                self._bricks[key] = arr
        dt = time.perf_counter() - t0
        self.total_stream_s += dt
        self.n_bricks_fetched += len(missing)
        return dt

    def read_cube(self, origin_zyx: tuple[int, int, int], side: int = 256) -> np.ndarray:
        oz, oy, ox = (int(v) for v in origin_zyx)
        if self._needed_bricks([(oz, oy, ox)], side):
            self.prefetch_for_origins([(oz, oy, ox)], side=side)
        out = np.zeros((side, side, side), dtype=np.uint8)
        bs = self.brick_size
        for bz in range(oz // bs, (oz + side - 1) // bs + 1):
            gz0, gz1 = bz * bs, (bz + 1) * bs
            iz0, iz1 = max(oz, gz0), min(oz + side, gz1)
            for by in range(oy // bs, (oy + side - 1) // bs + 1):
                gy0, gy1 = by * bs, (by + 1) * bs
                iy0, iy1 = max(oy, gy0), min(oy + side, gy1)
                for bx in range(ox // bs, (ox + side - 1) // bs + 1):
                    gx0, gx1 = bx * bs, (bx + 1) * bs
                    ix0, ix1 = max(ox, gx0), min(ox + side, gx1)
                    if iz0 >= iz1 or iy0 >= iy1 or ix0 >= ix1:
                        continue
                    brick = self._bricks[(bz, by, bx)]
                    out[iz0 - oz : iz1 - oz, iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox] = brick[
                        iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
                    ]
        return out

    def clear(self) -> None:
        self._bricks.clear()


def build_public_scroll_aggregate(private_summary: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly coordinate-free public-safe aggregate metrics for reports/ & chat."""
    top_strips = private_summary.get("top_strips_meta", [])
    top_public = [
        {
            "rank": int(s["rank"]),
            "wrap_id": int(s["wrap_id"]),
            "h5b2_score": round(float(s["h5b2_score"]), 5),
            "stroke_band_score": round(float(s["stroke_band_score"]), 4),
            "angle_entropy_score": round(float(s["angle_entropy_score"]), 4),
            "junction_complexity": round(float(s["junction_complexity"]), 4),
            "line_coherence_score": round(float(s["line_coherence_score"]), 4),
            "fiber_anisotropy_penalty": round(float(s["fiber_anisotropy_penalty"]), 4),
            "tear_rim_penalty": round(float(s["tear_rim_penalty"]), 4),
            "ink_frac_ge_05": round(float(s["ink_frac_ge_05"]), 6),
            "ink_p995": round(float(s["ink_p995"]), 4),
        }
        for s in top_strips[:4]
    ]
    top1 = top_public[0] if top_public else {}
    top3_mean = round(float(np.mean([s["h5b2_score"] for s in top_public[:3]])), 5) if top_public else 0.0
    return {
        "scroll": str(private_summary["scroll"]),
        "voxel_um": round(float(private_summary["voxel_um"]), 3),
        "crop_extent_um": round(float(private_summary["crop_extent_um"]), 1),
        "promoted_canvas_pad_mode": str(private_summary["promoted_canvas_pad_mode"]),
        "all_compliant": bool(private_summary["all_compliant"]),
        "n_probes_run": int(private_summary["n_probes_run"]),
        "n_probe_cubes": int(private_summary["n_probe_cubes"]),
        "winning_probe_idx": int(private_summary["winning_probe_idx"]),
        "winning_probe_h5b2_score": round(float(private_summary["winning_probe_h5b2_score"]), 5),
        "n_ribbon_crops": int(private_summary["n_ribbon_crops"]),
        "n_ribbon_reused_cubes": int(private_summary["n_ribbon_reused_cubes"]),
        "n_ribbon_xy_cells": int(private_summary["n_ribbon_xy_cells"]),
        "n_z_steps": int(private_summary["n_z_steps"]),
        "air_cells_trimmed": int(private_summary["air_cells_trimmed"]),
        "arc_length_mm_actual": round(float(private_summary["arc_length_mm_actual"]), 2),
        "axial_height_mm": round(float(private_summary["axial_height_mm"]), 2),
        "radial_band_mm": round(float(private_summary["radial_band_mm"]), 2),
        "lattice_compression_ratio": round(float(private_summary["lattice_compression_ratio"]), 3),
        "s3_stream_s": round(float(private_summary["s3_stream_s"]), 2),
        "s3_bricks_fetched": int(private_summary["s3_bricks_fetched"]),
        "mean_sec_per_cube": round(float(private_summary["mean_sec_per_cube"]), 2),
        "max_sec_per_cube": round(float(private_summary["max_sec_per_cube"]), 2),
        "total_scroll_min": round(float(private_summary["total_scroll_min"]), 2),
        "n_synchronized_wraps": int(private_summary["n_synchronized_wraps"]),
        "sync_runtime_s": round(float(private_summary["sync_runtime_s"]), 2),
        "global_min_interwrap_sep_vx": round(float(private_summary["global_min_interwrap_sep_vx"]), 3),
        "non_crossing_preserved": bool(private_summary["non_crossing_preserved"]),
        "p3d_bytes_mutated": int(private_summary["p3d_bytes_mutated"]),
        "top1_ribbon_h5b2_score": float(top1.get("h5b2_score", 0.0)),
        "top3_mean_ribbon_h5b2_score": float(top3_mean),
        "top4_strips_public_stats": top_public,
    }


def _render_private_ribbon_figure(
    *,
    scroll: str,
    voxel_um: float,
    sync_out: Any,
    ranked_strips: Sequence[dict[str, Any]],
    summary_meta: dict[str, Any],
    out_png: Path,
) -> None:
    """Render private high-resolution 40 mm synchronized multi-wrap inspection contact sheet."""
    top_k = ranked_strips[:4]
    n_show = max(1, len(top_k))
    fig_h = 3.4 + 3.2 * n_show
    fig = plt.figure(figsize=(18.0, fig_h), dpi=160)
    fig.patch.set_facecolor("#111317")
    gs = fig.add_gridspec(1 + n_show * 2, 1, height_ratios=[1.5] + [0.95, 1.05] * n_show, hspace=0.34)

    # Row 0: Polar non-crossing wrap trajectories r_m(theta) at mid-Z
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#181b22")
    theta_deg = np.degrees(sync_out.theta_grid - float(np.mean(sync_out.theta_grid)))
    z_mid_idx = sync_out.r_surfaces.shape[1] // 2
    top_ids = {int(s["wrap_id"]): int(s["rank"]) for s in top_k}
    rank_colors = {1: "#ff79c6", 2: "#50fa7b", 3: "#00e5ff", 4: "#f1fa8c"}
    for m in range(sync_out.r_surfaces.shape[0]):
        r_curve = sync_out.r_surfaces[m, z_mid_idx, :]
        if m in top_ids:
            rk = top_ids[m]
            ax0.plot(
                theta_deg,
                r_curve,
                color=rank_colors[rk],
                linewidth=1.9,
                label=f"Rank #{rk} wrap {m} (H5B-2={top_k[rk - 1]['h5b2_score']:.3f})",
            )
        else:
            ax0.plot(theta_deg, r_curve, color="#6272a4", linewidth=0.7, alpha=0.55)
    ax0.set_xlabel("Relative Azimuth Along Ribbon (deg)", color="#f8f8f2", fontsize=8.5)
    ax0.set_ylabel("Radius r(theta) (vx)", color="#f8f8f2", fontsize=8.5)
    ax0.tick_params(colors="#f8f8f2", labelsize=8.0)
    ax0.grid(color="#44475a", alpha=0.35, linewidth=0.5)
    ax0.legend(loc="upper right", fontsize=7.8, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2", ncol=2)
    ax0.set_title(
        f"{scroll} ({voxel_um:.3f} um) — H5A-3 Synchronized Non-Crossing Wraps (M={sync_out.r_surfaces.shape[0]}, "
        f"min_sep={summary_meta['global_min_interwrap_sep_vx']:.2f} vx, "
        f"arc={summary_meta['arc_length_mm_actual']:.1f} mm, crops={summary_meta['n_ribbon_crops']}, "
        f"P3d_mut={summary_meta['p3d_bytes_mutated']}B)",
        color="#f8f8f2",
        fontsize=9.8,
    )

    # Rows 1..N: Top-4 ranked 38 mm strips (CT + Ink with 5 mm scale bar & HotspotBox)
    for idx, item in enumerate(top_k):
        m_id = int(item["wrap_id"])
        ct_strip = sync_out.ct_strips[m_id]
        ink_strip = sync_out.ink_strips[m_id]
        h_s, w_s = ink_strip.shape
        ds = max(1, w_s // 2200)
        ct_disp = ct_strip[:, ::ds]
        ink_disp = ink_strip[:, ::ds]
        h_mm = h_s * voxel_um / 1000.0
        w_mm = w_s * voxel_um / 1000.0

        ax_ct = fig.add_subplot(gs[1 + 2 * idx, 0])
        ax_ct.set_facecolor("#111317")
        pos_ct = ct_disp[ct_disp > 2.0]
        if pos_ct.size >= 32:
            p1, p99 = np.percentile(pos_ct, [2.0, 99.0])
        else:
            p1, p99 = 0.0, 255.0
        if p99 <= p1:
            p1, p99 = 0.0, 255.0
        ax_ct.imshow(
            ct_disp,
            cmap="gray",
            vmin=float(p1),
            vmax=float(p99),
            extent=[0.0, w_mm, h_mm, 0.0],
            aspect="auto",
        )
        ax_ct.set_title(
            f"Rank #{item['rank']} | Wrap {m_id} CT Strip ({w_mm:.1f} x {h_mm:.1f} mm) | "
            f"H5B-2={item['h5b2_score']:.4f} (stroke={item['stroke_band_score']:.2f}, "
            f"ent={item['angle_entropy_score']:.2f}, junc={item['junction_complexity']:.2f}, "
            f"line={item['line_coherence_score']:.2f}, fibPen={item['fiber_anisotropy_penalty']:.2f})",
            color=rank_colors.get(int(item["rank"]), "#f8f8f2"),
            fontsize=8.6,
            pad=3,
        )
        ax_ct.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax_ct.tick_params(colors="#f8f8f2", labelsize=7.2)

        ax_ink = fig.add_subplot(gs[2 + 2 * idx, 0])
        ax_ink.set_facecolor("#111317")
        ax_ink.imshow(
            ink_disp,
            cmap="inferno",
            vmin=0.0,
            vmax=1.0,
            extent=[0.0, w_mm, h_mm, 0.0],
            aspect="auto",
        )
        # 5 mm cyan scale bar
        bar_mm = min(5.0, 0.25 * w_mm)
        ax_ink.plot([1.0, 1.0 + bar_mm], [h_mm - 0.5, h_mm - 0.5], color="#00e5ff", linewidth=2.6)
        ax_ink.text(1.0, max(0.3, h_mm - 0.9), f"{bar_mm:.0f} mm", color="#00e5ff", fontsize=7.8, fontweight="bold")
        for box in item.get("top_boxes", [])[:1]:
            rect = mpatches.Rectangle(
                (float(box["u_min_mm"]), float(box["z_min_mm"])),
                max(0.5, float(box["u_max_mm"]) - float(box["u_min_mm"])),
                max(0.5, float(box["z_max_mm"]) - float(box["z_min_mm"])),
                linewidth=1.4,
                linestyle="--",
                edgecolor="#50fa7b",
                facecolor="none",
            )
            ax_ink.add_patch(rect)
        ax_ink.set_xlabel("Tangential Arc Along Synchronized Wrap (mm)", color="#f8f8f2", fontsize=7.5)
        ax_ink.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax_ink.tick_params(colors="#f8f8f2", labelsize=7.2)

    fig.suptitle(
        f"PRIVATE — RESERVED TOP-1/3 Z 38mm CURVED RIBBON — DO NOT PUBLISH | {scroll} (H5A-3 + H5B-2)",
        color="#ff79c6",
        fontsize=12.5,
        fontweight="bold",
        y=0.994,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.96, bottom=0.03)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _infer_single_cube(
    origin: tuple[int, int, int],
    raw_cube: np.ndarray,
    *,
    voxel_um: float,
    centre_yx: Sequence[float],
    surface_model: Any,
    tool: Any,
    cm_rv3: Any,
    adapter: torch.nn.Module,
    teacher_encoder: torch.nn.Module,
    sk_sampler: SingleKernelCubePyramidSampler,
    normalizer: PhysicsRadiometricNormalizer,
    fusion_mod: torch.nn.Module,
    canvas_pad_mode: str,
    adp_tile_batch: int,
    rv3_batch: int = 16,
    device: torch.device,
) -> dict[str, Any]:
    """Run strictly crop-local Stage-I M=2 inference on one `<= 2.5 mm` (`256^3`) cube."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    side = int(raw_cube.shape[0])
    oz, oy, ox = origin
    anchors = compute_scroll_anchors(raw_cube, voxel_size_um=voxel_um)

    ct_t = torch.from_numpy(raw_cube.astype(np.float32)).to(device)
    axis = torch.arange(side, device=device).float()
    to_centre = torch.zeros(3, side, side, side, device=device)
    to_centre[1] = (float(centre_yx[0]) - float(oy) - axis)[None, :, None]
    to_centre[2] = (float(centre_yx[1]) - float(ox) - axis)[None, None, :]

    surf_out = tool.predict_surface(surface_model, ct_t, to_centre)
    sheets = tool.split_sheets(*surf_out)
    if sheets is None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        return {
            "cube_prob_3d": np.zeros((side, side, side), dtype=np.float32),
            "shard_sub": {"origin_zyx": origin, "pts_k": [], "nrm_k": [], "msk_k": []},
            "sheets_for_probe": [],
            "n_sheets": 0,
            "sec": time.perf_counter() - t0,
        }

    pts_k, nrm_k, msk_k = sheets
    band_raw = surf_out[0] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 1 else None
    norm_raw = surf_out[1] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 2 else None
    band_3d, normal_3d = normalize_dense_band_and_normal(band_raw, norm_raw, pts_k, nrm_k, msk_k, cube_side=side)

    count = int(msk_k.shape[0])
    pts_np = pts_k.detach().float().cpu().numpy()
    nrm_np = nrm_k.detach().float().cpu().numpy()
    msk_np = msk_k.detach().cpu().numpy().astype(bool)

    layers = np.arange(-8, 9)
    stacks_u8_list: list[np.ndarray] = []
    for k in range(count):
        stack_t = torch.stack([tool.sample(ct_t, pts_k[k] + float(ly_off) * nrm_k[k]) for ly_off in layers]).round() * msk_k[k]
        stacks_u8_list.append(np.clip(stack_t.cpu().numpy(), 0.0, 255.0).astype(np.uint8))

    p_rv3_list, _ = infer_reader_v3_cube_sheets_batched(
        cm_rv3,
        stacks_u8_list,
        msk_np,
        device,
        canvas_size=384,
        batch_size=int(rv3_batch),
        q4_align=True,
        stats_over_valid_box=False,
        valid_box_mode="dynamic",
        canvas_pad_mode=canvas_pad_mode,
        min_valid_frac=0.0,
    )
    p_adp_list = infer_adapter_v2_cube_sheets_batched(
        adapter,
        teacher_encoder,
        normalizer,
        raw_cube,
        pts_np,
        nrm_np,
        msk_np,
        stacks_u8_list,
        anchors,
        device,
        sampler=sk_sampler,
        extract_teacher_fn=extract_teacher_pyramid,
        patch_xy=128,
        overlap=0.5,
        tile_batch=adp_tile_batch,
        min_valid_frac=0.0,
        return_timings=False,
    )
    fused_2d_list, _ = apply_fusion_v2_cube_sheets(
        fusion_mod,
        p_rv3_list,
        p_adp_list,
        stacks_u8_list,
        msk_np,
        pts_np,
        anchors,
        vol_shape_zyx=(side, side, side),
        use_tear_rim=True,
        device=device,
    )

    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    cube_prob_3d, _ = splat_cube_rank_preserving(
        pts_np,
        nrm_np,
        msk_np,
        fused_2d_list,
        stacks_u8_list,
        raw_cube,
        anchors,
        band_3d=band_3d,
        normal_3d=normal_3d,
        splat_offsets=soft50["splat_offsets"],
        normal_step=float(soft50["normal_step"]),
        rescale_ls05=False,
        alpha_t4=float(soft50["alpha_t4"]),
        air_suppress=float(soft50["air_suppress"]),
        tau_shift_sigma=float(soft50["tau_shift_sigma"]),
        chunk_size=int(soft50["chunk_size"]),
        device=device,
    )

    # Compact `[::2, ::2]` per-cube shard cloud for Stage-II H5A-3 anchor binning (4x lower RAM).
    shard_sub = {
        "origin_zyx": origin,
        "pts_k": [pts_np[k, ::2, ::2].astype(np.float32, copy=True) for k in range(count)],
        "nrm_k": [nrm_np[k, ::2, ::2].astype(np.float32, copy=True) for k in range(count)],
        "msk_k": [msk_np[k, ::2, ::2].astype(bool, copy=True) for k in range(count)],
    }
    sheets_for_probe: list[dict[str, Any]] = []
    for k in range(count):
        m_k = msk_np[k]
        if float(m_k.mean()) < 0.15:
            continue
        mid_ct = stacks_u8_list[k][stacks_u8_list[k].shape[0] // 2].astype(np.float32)
        valid_pts = pts_np[k][m_k]
        med_y = float(oy) + float(np.median(valid_pts[:, 1]))
        med_x = float(ox) + float(np.median(valid_pts[:, 2]))
        sheets_for_probe.append(
            {
                "sheet_idx": k,
                "prob_fused": fused_2d_list[k],
                "mid_ct": mid_ct,
                "valid_mask": m_k,
                "anchor_yx_s0": (med_y, med_x),
            }
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "cube_prob_3d": cube_prob_3d,
        "shard_sub": shard_sub,
        "sheets_for_probe": sheets_for_probe,
        "n_sheets": count,
        "sec": time.perf_counter() - t0,
    }


def _upload_scroll_to_private_hf(
    *,
    repo_id: str,
    private_dir: Path,
    public_json: Path,
    scroll: str,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if info.private is not True:
        raise RuntimeError(f"REFUSING UPLOAD: target HF repo {repo_id!r} must be private=True!")

    for suffix in (".png", "_top_strips.npz", "_summary.json"):
        local_f = private_dir / f"private_ribbon_{scroll}{suffix}"
        if local_f.is_file():
            api.upload_file(
                path_or_fileobj=str(local_f),
                path_in_repo=f"phase4_private_ribbons/wave4/{local_f.name}",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Private Wave-4 38mm curved ribbon artifact ({scroll}: {local_f.name})",
            )
    if public_json.is_file():
        api.upload_file(
            path_or_fileobj=str(public_json),
            path_in_repo="phase4_wave4/p4_wave4_public_aggregate.json",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Wave-4 coordinate-free public aggregate update ({scroll})",
        )
    print(f"[w4-ribbon] Synced {scroll} artifacts -> private {repo_id}", flush=True)


def run_wave4_for_scroll(
    scroll_entry: dict[str, Any],
    *,
    surface_model: Any,
    tool: Any,
    cm_rv3: Any,
    adapter: torch.nn.Module,
    teacher_encoder: torch.nn.Module,
    sk_sampler: SingleKernelCubePyramidSampler,
    normalizer: PhysicsRadiometricNormalizer,
    fusion_mod: torch.nn.Module,
    canvas_pad_mode: str,
    device: torch.device,
    private_out_dir: Path,
    arc_length_mm: float = 38.0,
    radial_half_band_mm: float = 0.35,
    n_z_steps: int = 3,
    max_xy_cells: int = 30,
) -> dict[str, Any]:
    t_scroll = time.perf_counter()
    scroll = str(scroll_entry["scroll"])
    spec = RESERVED_SCROLL_INDEX[normalize_scroll_id(scroll)]
    voxel_um = float(scroll_entry.get("voxel_um", spec.voxel_um))
    safe_z = max(int(spec.reserved_z_start), int(scroll_entry.get("safe_reserved_z_start", spec.reserved_z_start)))
    side = 256
    finding = audit_3d_crop_size((side, side, side), voxel_um, label=f"{scroll}_w4_crop")
    if not finding.compliant:
        raise ValueError(finding.message)

    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    adp_tile_batch = (
        (16 if (0.0 < total_gib < 18.0) else (24 if (0.0 < total_gib < 30.0) else 32))
        if has_fast_eval_stem(adapter)
        else 8
    )
    rv3_batch = 8 if (0.0 < total_gib < 18.0) else 16

    brick_cache = S3BrickCacheU8(str(scroll_entry["s3_uri"]), brick_size=128, max_workers=8)
    cube_cache_mem: dict[tuple[int, int, int], tuple[np.ndarray, dict[str, Any]]] = {}
    cube_times: list[float] = []

    # ------------------------------------------------------------------
    # Phase 4A: 3 Distinct Reserved-Z 2x2x1 (4-Cube) Hotspot Triage Probes
    # ------------------------------------------------------------------
    triage_probes = list(scroll_entry.get("triage_probes", []))
    if not triage_probes:
        # Fallback to single 2x2x1 slice of planned_roi_grid if catalog lacks triage_probes.
        g_fb = scroll_entry["planned_roi_grid"]
        rz0, ry0, rx0 = (int(v) for v in g_fb["roi_origin_zyx"])
        triage_probes = [
            {
                "probe_idx": 0,
                "z_center_s0": int(scroll_entry["winning_probe_z_s0"]),
                "umbilicus_s0_yx": list(scroll_entry["umbilicus_s0_yx"]),
                "anchor_yx_s0": [ry0 + 224, rx0 + 224],
                "grid": {
                    "crop_origins_zyx": [c for c in g_fb["crop_origins_zyx"] if int(c[0]) == rz0],
                },
            }
        ]

    probe_results: list[dict[str, Any]] = []
    best_probe_hit: dict[str, Any] | None = None
    n_probe_cubes = 0

    all_probe_origins = [
        tuple(int(v) for v in c)
        for tp in triage_probes
        for c in tp["grid"]["crop_origins_zyx"]
    ]
    brick_cache.prefetch_for_origins(all_probe_origins, side=side)

    for tp in triage_probes:
        p_idx = int(tp["probe_idx"])
        umb_yx = tuple(float(v) for v in tp["umbilicus_s0_yx"])
        p_origins = [tuple(int(v) for v in c) for c in tp["grid"]["crop_origins_zyx"]]
        best_p_score = -1.0
        best_p_anchor = tuple(float(v) for v in tp["anchor_yx_s0"])
        best_p_z = int(tp["z_center_s0"])

        for org in p_origins:
            if org[0] < safe_z:
                raise AssertionError(f"Probe crop {org} violates safe_reserved_z_start={safe_z} for {scroll}")
            raw_cube = brick_cache.read_cube(org, side=side)
            res = _infer_single_cube(
                org,
                raw_cube,
                voxel_um=voxel_um,
                centre_yx=umb_yx,
                surface_model=surface_model,
                tool=tool,
                cm_rv3=cm_rv3,
                adapter=adapter,
                teacher_encoder=teacher_encoder,
                sk_sampler=sk_sampler,
                normalizer=normalizer,
                fusion_mod=fusion_mod,
                canvas_pad_mode=canvas_pad_mode,
                adp_tile_batch=adp_tile_batch,
                rv3_batch=rv3_batch,
                device=device,
            )
            cube_cache_mem[org] = (res["cube_prob_3d"], res["shard_sub"])
            cube_times.append(float(res["sec"]))
            n_probe_cubes += 1

            for sh in res["sheets_for_probe"]:
                hs = score_greek_column_hotspot(
                    sh["prob_fused"],
                    sh["mid_ct"],
                    sh["valid_mask"],
                    voxel_um=voxel_um,
                    mode="probe",
                    method="H5B-2",
                )
                sc_h = float(hs.hotspot_score)
                if sc_h > best_p_score:
                    best_p_score = sc_h
                    best_p_anchor = sh["anchor_yx_s0"]
                    best_p_z = int(org[0]) + side // 2

        p_rec = {
            "probe_idx": p_idx,
            "n_cubes": len(p_origins),
            "best_h5b2_score": round(max(best_p_score, 0.0), 5),
            "z_win_s0": int(best_p_z),
            "umbilicus_s0_yx": [round(umb_yx[0], 2), round(umb_yx[1], 2)],
            "anchor_yx_hot_s0": [round(best_p_anchor[0], 2), round(best_p_anchor[1], 2)],
        }
        probe_results.append(p_rec)
        print(
            f"[w4-ribbon] {scroll} Phase-4A probe {p_idx + 1}/{len(triage_probes)} | "
            f"H5B-2={p_rec['best_h5b2_score']:.4f} | mean={np.mean(cube_times):.2f}s/c",
            flush=True,
        )
        if best_probe_hit is None or p_rec["best_h5b2_score"] > best_probe_hit["best_h5b2_score"]:
            best_probe_hit = p_rec

    assert best_probe_hit is not None
    z_win = int(best_probe_hit["z_win_s0"])
    umb_yx_win = tuple(float(v) for v in best_probe_hit["umbilicus_s0_yx"])
    anchor_hot = tuple(float(v) for v in best_probe_hit["anchor_yx_hot_s0"])

    # ------------------------------------------------------------------
    # Phase 4B: Probe-Locked Narrow-Band 38 mm Curved Ribbon (Air-Trimmed)
    # ------------------------------------------------------------------
    sl_l4 = brick_cache.fetch_coarse_slice(level=4, z_lvl=z_win // 16)
    fg_mask = compute_coarse_scroll_foreground_mask(sl_l4, dilate_iters=2)
    rib_grid = plan_compliant_curved_ribbon_grid(
        scroll,
        z_center_s0=z_win,
        umbilicus_yx_s0=umb_yx_win,
        anchor_yx_s0=anchor_hot,
        arc_length_mm=float(arc_length_mm),
        radial_half_band_mm=float(radial_half_band_mm),
        n_z_steps=int(n_z_steps),
        crop_side=side,
        stride=192,
        volume_id=str(scroll_entry.get("volume_id", spec.volume_id)),
        coarse_fg_mask=fg_mask,
        coarse_scale_factor=16,
        max_xy_cells=int(max_xy_cells),
    )
    if not bool(rib_grid["compliance"]["compliant"]):
        raise AssertionError(f"Ribbon grid failed compliance for {scroll}")
    rib_origins = [tuple(int(v) for v in c) for c in rib_grid["crop_origins_zyx"]]
    for oz, _, _ in rib_origins:
        if oz < safe_z:
            raise AssertionError(f"Ribbon crop z={oz} violates safe_reserved_z_start={safe_z} for {scroll}")

    brick_cache.prefetch_for_origins(rib_origins, side=side)
    print(
        f"[w4-ribbon] {scroll} Phase-4B ribbon planned: {len(rib_origins)} crops "
        f"({rib_grid['n_xy_cells']}xy x {rib_grid['n_z_steps']}z, trim={rib_grid['air_cells_trimmed']}, "
        f"arc={rib_grid['arc_length_mm_actual']:.1f}mm, S3={brick_cache.total_stream_s:.1f}s)",
        flush=True,
    )

    p3d_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
    ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
    cube_shards: list[dict[str, Any]] = []
    n_reused = 0

    for idx_c, org in enumerate(rib_origins):
        raw_cube = brick_cache.read_cube(org, side=side)
        ct_vol.write_subvolume(org, raw_cube)
        if org in cube_cache_mem:
            cube_prob_3d, shard_sub = cube_cache_mem[org]
            n_reused += 1
        else:
            res = _infer_single_cube(
                org,
                raw_cube,
                voxel_um=voxel_um,
                centre_yx=umb_yx_win,
                surface_model=surface_model,
                tool=tool,
                cm_rv3=cm_rv3,
                adapter=adapter,
                teacher_encoder=teacher_encoder,
                sk_sampler=sk_sampler,
                normalizer=normalizer,
                fusion_mod=fusion_mod,
                canvas_pad_mode=canvas_pad_mode,
                adp_tile_batch=adp_tile_batch,
                rv3_batch=rv3_batch,
                device=device,
            )
            cube_prob_3d = res["cube_prob_3d"]
            shard_sub = res["shard_sub"]
            cube_times.append(float(res["sec"]))

        p3d_vol.add_crop(org, cube_prob_3d)
        cube_shards.append(shard_sub)
        if (idx_c + 1) % 15 == 0 or (idx_c + 1) == len(rib_origins):
            print(
                f"[w4-ribbon] {scroll} cube {idx_c + 1}/{len(rib_origins)} "
                f"(reused={n_reused}) | mean={np.mean(cube_times):.2f}s/c",
                flush=True,
            )

    # Free raw caches before Stage-II unwrapping to keep peak RAM < 3 GB.
    cube_cache_mem.clear()
    s3_stream_s = float(brick_cache.total_stream_s)
    s3_bricks_fetched = int(brick_cache.n_bricks_fetched)
    brick_cache.clear()
    p3d_vol.finalize(free_accumulators=True).freeze()
    ct_vol.freeze()

    # ------------------------------------------------------------------
    # Stage II: Strictly Read-Only H5A-3 Sheet Sync & H5B-2 Ribbon Ranking
    # ------------------------------------------------------------------
    th_min, th_max = (float(v) for v in rib_grid["theta_range_rad"])
    r_mid_v = float(rib_grid["r_mid_vx"])
    r_band_half = max(75.0, 0.5 * (float(rib_grid["r_band_vx"][1]) - float(rib_grid["r_band_vx"][0])))
    r_lo = max(64.0, r_mid_v - min(r_band_half, 95.0))
    r_hi = r_mid_v + min(r_band_half, 95.0)
    z_lo, z_hi = (float(v) for v in rib_grid["z_bounds_s0"])
    # Exact polar_bounds order matching turn5_operators.py:1163:
    # (theta_min, theta_max, r_min, r_max, z_min, z_max)
    polar_bounds = (th_min, th_max, r_lo, r_hi, z_lo + 8.0, z_hi - 8.0)

    sync_out = synchronize_and_unwrap_ribbon_sheets(
        p3d_vol,
        ct_vol,
        lambda _z, uy=umb_yx_win[0], ux=umb_yx_win[1]: (uy, ux),
        polar_bounds,
        cube_shards=cube_shards,
        method="H5A-3",
        num_wraps=None,
        d_min=3.8,
        band_half_width_vx=2,
        projection="max",
        arc_step_vx=1.0,
        z_step_vx=1.0,
        solve_arc_step_vx=8.0,
        solve_z_step_vx=8.0,
        solve_r_step_vx=1.0,
        coords_are_global=False,
        unwrap_strips=True,
    )
    p3d_mut = int(sync_out.wrap_jump_risk["p3d_bytes_mutated"])
    non_cross = bool(sync_out.wrap_jump_risk["non_crossing_preserved"])
    if p3d_mut != 0:
        raise RuntimeError(f"READ-ONLY VIOLATION on {scroll}: p3d_bytes_mutated={p3d_mut}")
    if not non_cross:
        raise RuntimeError(f"NON-CROSSING VIOLATION on {scroll}: {sync_out.wrap_jump_risk}")

    ranked_strips: list[dict[str, Any]] = []
    for m_id in range(len(sync_out.ink_strips)):
        ink_s = sync_out.ink_strips[m_id]
        ct_s = sync_out.ct_strips[m_id]
        valid_s = ~sync_out.tear_masks[m_id]
        if int(valid_s.sum()) < 256:
            valid_s = np.ones_like(ink_s, dtype=bool)
        hs = score_greek_column_hotspot(
            ink_s,
            ct_s,
            valid_s,
            voxel_um=voxel_um,
            mode="ribbon",
            method="H5B-2",
        )
        ranked_strips.append(
            {
                "wrap_id": int(m_id),
                "h5b2_score": round(float(hs.hotspot_score), 5),
                "stroke_band_score": round(float(hs.stroke_band_score), 4),
                "angle_entropy_score": round(float(hs.angle_entropy_score), 4),
                "junction_complexity": round(float(hs.junction_complexity), 4),
                "line_coherence_score": round(float(hs.line_coherence_score), 4),
                "fiber_anisotropy_penalty": round(float(hs.fiber_anisotropy_penalty), 4),
                "tear_rim_penalty": round(float(hs.tear_rim_penalty), 4),
                "ink_frac_ge_05": round(float(np.mean(ink_s >= 0.5)), 6),
                "ink_p995": round(float(np.percentile(ink_s, 99.5)), 4),
                "top_boxes": [
                    {
                        "u_min_mm": float(b.u_min_mm),
                        "u_max_mm": float(b.u_max_mm),
                        "z_min_mm": float(b.z_min_mm),
                        "z_max_mm": float(b.z_max_mm),
                        "score": round(float(b.score), 5),
                    }
                    for b in hs.top_boxes
                ],
            }
        )

    ranked_strips.sort(key=lambda d: (float(d["h5b2_score"]), float(d["ink_frac_ge_05"])), reverse=True)
    for rk, item in enumerate(ranked_strips, start=1):
        item["rank"] = rk

    private_summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "private_discovery_only": True,
        "scroll": scroll,
        "voxel_um": voxel_um,
        "crop_extent_um": round(side * voxel_um, 3),
        "promoted_canvas_pad_mode": canvas_pad_mode,
        "all_compliant": True,
        "safe_reserved_z_start": safe_z,
        "n_probes_run": len(probe_results),
        "n_probe_cubes": int(n_probe_cubes),
        "winning_probe_idx": int(best_probe_hit["probe_idx"]),
        "winning_probe_h5b2_score": float(best_probe_hit["best_h5b2_score"]),
        "winning_probe_z_s0": int(z_win),
        "umbilicus_s0_yx": [round(umb_yx_win[0], 2), round(umb_yx_win[1], 2)],
        "anchor_yx_s0": [round(anchor_hot[0], 2), round(anchor_hot[1], 2)],
        "polar_bounds": [round(float(v), 4) for v in polar_bounds],
        "probe_results": probe_results,
        "n_ribbon_crops": len(rib_origins),
        "n_ribbon_reused_cubes": int(n_reused),
        "n_ribbon_xy_cells": int(rib_grid["n_xy_cells"]),
        "n_z_steps": int(rib_grid["n_z_steps"]),
        "air_cells_trimmed": int(rib_grid["air_cells_trimmed"]),
        "arc_length_mm_actual": float(rib_grid["arc_length_mm_actual"]),
        "axial_height_mm": float(rib_grid["axial_height_mm"]),
        "radial_band_mm": float(rib_grid["radial_band_mm"]),
        "lattice_compression_ratio": float(rib_grid["lattice_compression_ratio"]),
        "s3_stream_s": round(s3_stream_s, 2),
        "s3_bricks_fetched": int(s3_bricks_fetched),
        "mean_sec_per_cube": round(float(np.mean(cube_times)), 2) if cube_times else 0.0,
        "max_sec_per_cube": round(float(np.max(cube_times)), 2) if cube_times else 0.0,
        "total_scroll_min": round((time.perf_counter() - t_scroll) / 60.0, 2),
        "n_synchronized_wraps": int(len(sync_out.ink_strips)),
        "sync_runtime_s": round(float(sync_out.runtime_sec), 2),
        "global_min_interwrap_sep_vx": round(float(sync_out.wrap_jump_risk["global_min_interwrap_sep_vx"]), 3),
        "non_crossing_preserved": non_cross,
        "p3d_bytes_mutated": p3d_mut,
        "top_strips_meta": ranked_strips[:8],
    }

    private_out_dir.mkdir(parents=True, exist_ok=True)
    out_png = private_out_dir / f"private_ribbon_{scroll}.png"
    _render_private_ribbon_figure(
        scroll=scroll,
        voxel_um=voxel_um,
        sync_out=sync_out,
        ranked_strips=ranked_strips,
        summary_meta=private_summary,
        out_png=out_png,
    )

    top5_ids = [int(s["wrap_id"]) for s in ranked_strips[:5]]
    if top5_ids:
        np.savez_compressed(
            private_out_dir / f"private_ribbon_{scroll}_top_strips.npz",
            wrap_ids=np.array(top5_ids, dtype=np.int32),
            ink_strips=np.stack([sync_out.ink_strips[m].astype(np.float16) for m in top5_ids], axis=0),
            ct_strips=np.stack([sync_out.ct_strips[m].astype(np.float16) for m in top5_ids], axis=0),
            confidence_masks=np.stack([sync_out.confidence_masks[m].astype(np.float16) for m in top5_ids], axis=0),
            theta_grid=sync_out.theta_grid.astype(np.float32),
            z_grid=sync_out.z_grid.astype(np.float32),
            voxel_um=np.array([voxel_um], dtype=np.float32),
        )

    out_sum = private_out_dir / f"private_ribbon_{scroll}_summary.json"
    out_sum.write_text(json.dumps(private_summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[w4-ribbon] {scroll} DONE in {private_summary['total_scroll_min']:.1f}m | "
        f"wraps={private_summary['n_synchronized_wraps']} (sep={private_summary['global_min_interwrap_sep_vx']:.2f}vx) | "
        f"top1_H5B2={ranked_strips[0]['h5b2_score'] if ranked_strips else 0.0:.4f} | "
        f"P3d_mut={p3d_mut}B -> {out_png}",
        flush=True,
    )

    del p3d_vol, ct_vol, cube_shards, sync_out
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return private_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--gate-summary", type=Path, default=None)
    parser.add_argument("--scrolls", nargs="+", default=list(DEFAULT_WAVE4_SCROLLS))
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--adapter-ckpt", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--private-out-dir", type=Path, required=True)
    parser.add_argument("--public-out-json", type=Path, required=True)
    parser.add_argument("--arc-length-mm", type=float, default=38.0)
    parser.add_argument("--radial-half-band-mm", type=float, default=0.35)
    parser.add_argument("--n-z-steps", type=int, default=3)
    parser.add_argument("--max-xy-cells", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--on-scroll-done-upload-hf", type=str, default="")
    args = parser.parse_args(argv)

    from colab_eval_phase2 import _load_villa_reader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    args.public_out_json.parent.mkdir(parents=True, exist_ok=True)

    canvas_pad_mode = "none"
    if args.gate_summary is not None and args.gate_summary.is_file():
        gate_data = json.loads(args.gate_summary.read_text(encoding="utf-8"))
        canvas_pad_mode = str(gate_data.get("promotion", {}).get("promoted_canvas_pad_mode", "none"))
    print(f"[w4-ribbon] Using promoted Stage-I canvas_pad_mode={canvas_pad_mode!r}", flush=True)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    by_scroll = {str(e["scroll"]): e for e in catalog.get("scrolls", [])}

    repo_dir = BENCH_ROOT / "incrop-3d-ink"
    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import incrop_3d_ink as tool

    surface_model = tool.load_surface_model(
        repo_dir / "weights" / "atlas-mini-h.safetensors",
        backbone=args.backbone_ckpt,
    )
    cm_rv3 = _load_villa_reader(args.reader_v3, device)
    teacher_encoder, _ = load_frozen_dinovol_teacher(args.backbone_ckpt, device, rope_mode="physical_256")
    adapter, _ = load_any_dinovol_adapter(args.adapter_ckpt, device)
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)

    public_agg: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "promoted_canvas_pad_mode": canvas_pad_mode,
        "scrolls": {},
    }
    if args.resume and args.public_out_json.is_file():
        try:
            prev = json.loads(args.public_out_json.read_text(encoding="utf-8"))
            public_agg["scrolls"].update(prev.get("scrolls", {}))
        except Exception:
            pass

    for sc_name in args.scrolls:
        if sc_name not in by_scroll:
            print(f"[w4-ribbon] WARNING: {sc_name} missing from catalog; skipping.", flush=True)
            continue
        existing_sum = args.private_out_dir / f"private_ribbon_{sc_name}_summary.json"
        if args.resume and existing_sum.is_file():
            print(f"[w4-ribbon] --resume: skipping already completed {sc_name}", flush=True)
            prev_priv = json.loads(existing_sum.read_text(encoding="utf-8"))
            public_agg["scrolls"][sc_name] = build_public_scroll_aggregate(prev_priv)
            args.public_out_json.write_text(json.dumps(public_agg, indent=2) + "\n", encoding="utf-8")
            continue

        priv_sum = run_wave4_for_scroll(
            by_scroll[sc_name],
            surface_model=surface_model,
            tool=tool,
            cm_rv3=cm_rv3,
            adapter=adapter,
            teacher_encoder=teacher_encoder,
            sk_sampler=sk_sampler,
            normalizer=normalizer,
            fusion_mod=fusion_mod,
            canvas_pad_mode=canvas_pad_mode,
            device=device,
            private_out_dir=args.private_out_dir,
            arc_length_mm=float(args.arc_length_mm),
            radial_half_band_mm=float(args.radial_half_band_mm),
            n_z_steps=int(args.n_z_steps),
            max_xy_cells=int(args.max_xy_cells),
        )
        public_agg["generated_utc"] = datetime.now(timezone.utc).isoformat()
        public_agg["scrolls"][sc_name] = build_public_scroll_aggregate(priv_sum)
        args.public_out_json.write_text(json.dumps(public_agg, indent=2) + "\n", encoding="utf-8")

        if args.on_scroll_done_upload_hf:
            _upload_scroll_to_private_hf(
                repo_id=str(args.on_scroll_done_upload_hf),
                private_dir=args.private_out_dir,
                public_json=args.public_out_json,
                scroll=sc_name,
            )

    print(f"[w4-ribbon] ALL {len(public_agg['scrolls'])} SCROLLS COMPLETE -> {args.public_out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
