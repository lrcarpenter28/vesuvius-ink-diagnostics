"""Phase 4 Wave 5 — Top-5 Priority Scroll Elliptical Contour + 2D `r_m(z, θ)` `38 mm` Curved Ribbon Sprint.

Upgrades Wave-4 fixed-circle narrow-band ribbons to:
  1. Direct seeding from private Wave-4 winning Phase-4A probe anchors (`0` redundant probe cubes!),
  2. Coarse Level-4 Fourier-harmonic homothetic elliptical radial contour guide `r_guide(theta)`
     (`fit_elliptical_radial_guide`), keeping all `<= 90` independent `256^3` (`<= 2.5 mm`) crops
     centered on ovally compressed Herculaneum wraps across the full `38 mm` arc,
  3. Guide-relative Stage-II strictly read-only `H5A-3` 2D multi-wrap synchronization
     (`r_guide_fn` + 3D `atlas-mini-h-allowed` axial-tilt `slope_z_anc`), eliminating circular
     corridor clamping (`corridor_clamp_frac -> ~0`) and reducing oblique cross-sheet slicing,
  4. Wave-5 pore-filtered `H5B-2` (`_filter_macro_voids` + 10 mm localized hotspot window) with
     `valid_s = (ct_s > 2.0)` and integrated `4x` zoomed `10 mm x 4.5 mm` hotspot panels directly
     on each scroll's private contact sheet.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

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

from colab_run_phase4_wave4_ribbons import S3BrickCacheU8, _infer_single_cube
from colab_train_phase3_wave2 import load_frozen_dinovol_teacher
from rescore_wave4_ribbons_local import compute_ct_tangency_score
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer
from vesuvius_lab.phase3_3d_scout import (
    SparseRibbonVolume,
    compute_coarse_scroll_foreground_mask,
    fit_elliptical_radial_guide,
    plan_compliant_curved_ribbon_grid,
)
from vesuvius_lab.prize_3d_compliance import RESERVED_SCROLL_INDEX, audit_3d_crop_size, normalize_scroll_id
from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler
from vesuvius_lab.turn5_operators import score_greek_column_hotspot, synchronize_and_unwrap_ribbon_sheets
from vesuvius_lab.wave3_pipeline import build_wave3_fusion_v2, has_fast_eval_stem, load_any_dinovol_adapter

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))
DEFAULT_WAVE5_SCROLLS: tuple[str, ...] = (
    "PHerc0125",
    "PHerc1447",
    "PHerc1545",
    "PHerc1203",
    "PHerc0826",
)


def sanitize_wave5_public_scroll_metrics(private_summary: dict[str, Any]) -> dict[str, Any]:
    """Strip ALL raw unread coordinates (Z/Y/X/umbilicus/anchor/polar_bounds/theta/fourier_coeffs)."""
    top_strips = private_summary.get("top_strips_meta", [])[:4]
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
            "top_tangency_score": round(float(s.get("top_tangency_score", 0.0)), 4),
            "ink_frac_ge_05": round(float(s["ink_frac_ge_05"]), 6),
            "ink_p995": round(float(s["ink_p995"]), 4),
        }
        for s in top_strips
    ]
    top1 = top_public[0] if top_public else {}
    top3_mean = round(float(np.mean([s["h5b2_score"] for s in top_public[:3]])), 5) if top_public else 0.0
    return {
        "scroll": str(private_summary["scroll"]),
        "voxel_um": round(float(private_summary["voxel_um"]), 3),
        "crop_extent_um": round(float(private_summary["crop_extent_um"]), 1),
        "promoted_canvas_pad_mode": str(private_summary["promoted_canvas_pad_mode"]),
        "all_compliant": bool(private_summary["all_compliant"]),
        "seed_probe_h5b2_score": round(float(private_summary["seed_probe_h5b2_score"]), 5),
        "eccentricity_ratio": round(float(private_summary["eccentricity_ratio"]), 4),
        "r_swing_vx": round(float(private_summary["r_swing_vx"]), 2),
        "n_ribbon_crops": int(private_summary["n_ribbon_crops"]),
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
        "corridor_clamp_frac": round(float(private_summary["corridor_clamp_frac"]), 5),
        "mean_axial_tilt_span_vx": round(float(private_summary["mean_axial_tilt_span_vx"]), 2),
        "non_crossing_preserved": bool(private_summary["non_crossing_preserved"]),
        "p3d_bytes_mutated": int(private_summary["p3d_bytes_mutated"]),
        "top1_ribbon_h5b2_score": float(top1.get("h5b2_score", 0.0)),
        "top3_mean_ribbon_h5b2_score": float(top3_mean),
        "top1_tear_rim_penalty": float(top1.get("tear_rim_penalty", 0.0)),
        "top1_tangency_score": float(top1.get("top_tangency_score", 0.0)),
        "top1_ink_p995": float(top1.get("ink_p995", 0.0)),
        "top1_ink_frac_ge_05": float(top1.get("ink_frac_ge_05", 0.0)),
        "top1_junction_complexity": float(top1.get("junction_complexity", 0.0)),
        "top4_strips_public_stats": top_public,
    }


def _render_wave5_private_ribbon_figure(
    *,
    scroll: str,
    voxel_um: float,
    sync_out: Any,
    r_guide_curve: np.ndarray,
    ranked_strips: Sequence[dict[str, Any]],
    summary_meta: dict[str, Any],
    out_png: Path,
) -> None:
    """Render Wave-5 private contact sheet: elliptical trajectories + top-4 strips + 3x 4x zoomed hotspots."""
    top_k = list(ranked_strips[:4])
    n_show = max(1, len(top_k))
    fig_h = 3.6 + 3.1 * n_show + 4.4
    fig = plt.figure(figsize=(18.5, fig_h), dpi=160)
    fig.patch.set_facecolor("#111317")
    gs = fig.add_gridspec(
        1 + n_show * 2 + 1,
        3,
        height_ratios=[1.65] + [0.92, 1.02] * n_show + [1.95],
        hspace=0.38,
        wspace=0.14,
    )

    # Row 0: Elliptical guide contour + 2D non-crossing r_m(z, theta) envelope
    ax0 = fig.add_subplot(gs[0, :])
    ax0.set_facecolor("#181b22")
    theta_deg = np.degrees(sync_out.theta_grid - float(np.mean(sync_out.theta_grid)))
    z_mid_idx = sync_out.r_surfaces.shape[1] // 2
    top_ids = {int(s["wrap_id"]): int(s["rank"]) for s in top_k}
    rank_colors = {1: "#ff79c6", 2: "#50fa7b", 3: "#00e5ff", 4: "#f1fa8c"}

    ax0.plot(
        theta_deg,
        r_guide_curve,
        color="#ffffff",
        linestyle="--",
        linewidth=1.5,
        alpha=0.82,
        label=f"Elliptical r_guide(θ) (swing={summary_meta['r_swing_vx']:.0f}vx, ecc={summary_meta['eccentricity_ratio']:.2f})",
    )
    for m in range(sync_out.r_surfaces.shape[0]):
        r_mid_c = sync_out.r_surfaces[m, z_mid_idx, :]
        if m in top_ids:
            rk = top_ids[m]
            r_min_z = np.min(sync_out.r_surfaces[m], axis=0)
            r_max_z = np.max(sync_out.r_surfaces[m], axis=0)
            ax0.fill_between(theta_deg, r_min_z, r_max_z, color=rank_colors[rk], alpha=0.16)
            ax0.plot(
                theta_deg,
                r_mid_c,
                color=rank_colors[rk],
                linewidth=1.9,
                label=f"Rank #{rk} W{m} (H5B-2={top_k[rk - 1]['h5b2_score']:.3f}, tang={top_k[rk - 1]['top_tangency_score']:.2f})",
            )
        else:
            ax0.plot(theta_deg, r_mid_c, color="#6272a4", linewidth=0.65, alpha=0.45)

    ax0.set_xlabel("Relative Azimuth Along Elliptical Ribbon (deg)", color="#f8f8f2", fontsize=8.5)
    ax0.set_ylabel("Radius r(z, θ) (vx)", color="#f8f8f2", fontsize=8.5)
    ax0.tick_params(colors="#f8f8f2", labelsize=8.0)
    ax0.grid(color="#44475a", alpha=0.35, linewidth=0.5)
    ax0.legend(loc="upper right", fontsize=7.6, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2", ncol=2)
    ax0.set_title(
        f"{scroll} ({voxel_um:.3f} um) — Wave-5 Elliptical + 2D r(z,θ) H5A-3 Wraps (M={sync_out.r_surfaces.shape[0]}, "
        f"min_sep={summary_meta['global_min_interwrap_sep_vx']:.2f} vx, clamp={summary_meta['corridor_clamp_frac']*100:.1f}%, "
        f"zTiltSpan={summary_meta['mean_axial_tilt_span_vx']:.1f} vx, arc={summary_meta['arc_length_mm_actual']:.1f} mm, P3d_mut=0B)",
        color="#f8f8f2",
        fontsize=9.6,
    )

    # Rows 1..2*N: Top-4 full 38 mm CT & Ink strips
    zoom_pool: list[dict[str, Any]] = []
    dx_strip_mm = voxel_um / 1000.0
    for idx, item in enumerate(top_k):
        m_id = int(item["wrap_id"])
        ct_strip = sync_out.ct_strips[m_id]
        ink_strip = sync_out.ink_strips[m_id]
        h_s, w_s = ink_strip.shape
        ds = max(1, w_s // 2200)
        ct_disp = ct_strip[:, ::ds]
        ink_disp = ink_strip[:, ::ds]
        h_mm = h_s * dx_strip_mm
        w_mm = w_s * dx_strip_mm

        ax_ct = fig.add_subplot(gs[1 + 2 * idx, :])
        ax_ct.set_facecolor("#111317")
        pos_ct = ct_disp[ct_disp > 2.0]
        p1, p99 = (np.percentile(pos_ct, [2.0, 99.0]) if pos_ct.size >= 32 else (0.0, 255.0))
        if p99 <= p1:
            p1, p99 = 0.0, 255.0
        ax_ct.imshow(ct_disp, cmap="gray", vmin=float(p1), vmax=float(p99), extent=[0.0, w_mm, h_mm, 0.0], aspect="auto")
        ax_ct.set_title(
            f"Rank #{item['rank']} | Wrap {m_id} CT ({w_mm:.1f}×{h_mm:.1f} mm) | H5B-2={item['h5b2_score']:.4f} "
            f"(stroke={item['stroke_band_score']:.2f}, junc={item['junction_complexity']:.2f}, "
            f"line={item['line_coherence_score']:.2f}, rimPen={item['tear_rim_penalty']:.2f}, tang={item['top_tangency_score']:.2f})",
            color=rank_colors.get(int(item["rank"]), "#f8f8f2"),
            fontsize=8.6,
            pad=3,
        )
        ax_ct.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax_ct.tick_params(colors="#f8f8f2", labelsize=7.2)

        ax_ink = fig.add_subplot(gs[2 + 2 * idx, :])
        ax_ink.set_facecolor("#111317")
        ax_ink.imshow(ink_disp, cmap="inferno", vmin=0.0, vmax=1.0, extent=[0.0, w_mm, h_mm, 0.0], aspect="auto")
        bar_mm = min(5.0, 0.25 * w_mm)
        ax_ink.plot([1.0, 1.0 + bar_mm], [h_mm - 0.5, h_mm - 0.5], color="#00e5ff", linewidth=2.6)
        ax_ink.text(1.0, max(0.3, h_mm - 0.9), f"{bar_mm:.0f} mm", color="#00e5ff", fontsize=7.8, fontweight="bold")

        for b_i, box in enumerate(item.get("top_boxes", [])[:2]):
            rect = mpatches.Rectangle(
                (float(box["u_min_mm"]), float(box["z_min_mm"])),
                max(0.5, float(box["u_max_mm"]) - float(box["u_min_mm"])),
                max(0.5, float(box["z_max_mm"]) - float(box["z_min_mm"])),
                linewidth=1.5 if b_i == 0 else 1.0,
                linestyle="--",
                edgecolor="#50fa7b" if b_i == 0 else "#8be9fd",
                facecolor="none",
            )
            ax_ink.add_patch(rect)
            win_w_px = min(w_s, int(round(10.0 / dx_strip_mm)))
            win_h_px = min(h_s, int(round(4.5 / dx_strip_mm)))
            u_mid_px = int(round(0.5 * (float(box["u_min_mm"]) + float(box["u_max_mm"])) / dx_strip_mm))
            z_mid_px = int(round(0.5 * (float(box["z_min_mm"]) + float(box["z_max_mm"])) / dx_strip_mm))
            x0 = max(0, min(w_s - win_w_px, u_mid_px - win_w_px // 2))
            y0 = max(0, min(h_s - win_h_px, z_mid_px - win_h_px // 2))
            ct_c = ct_strip[y0 : y0 + win_h_px, x0 : x0 + win_w_px]
            ink_c = ink_strip[y0 : y0 + win_h_px, x0 : x0 + win_w_px]
            zoom_pool.append(
                {
                    "wrap_id": m_id,
                    "rank": int(item["rank"]),
                    "h5b2": float(item["h5b2_score"]),
                    "u0_mm": float(box["u_min_mm"]),
                    "tang": compute_ct_tangency_score(ct_c),
                    "p995": float(np.percentile(ink_c, 99.5)),
                    "ct_c": ct_c,
                    "ink_c": ink_c,
                }
            )
        ax_ink.set_xlabel("Tangential Arc Along Elliptical Synchronized Wrap (mm)", color="#f8f8f2", fontsize=7.5)
        ax_ink.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax_ink.tick_params(colors="#f8f8f2", labelsize=7.2)

    # Bottom row: 3 distinct 4x zoomed 10 mm x 4.5 mm hotspot overlays (CT + Ink)
    zoom_pool.sort(key=lambda d: (d["h5b2"] * (0.5 + 0.5 * d["tang"]), d["p995"]), reverse=True)
    chosen_z: list[dict[str, Any]] = []
    for cand in zoom_pool:
        if any(abs(cand["u0_mm"] - prev["u0_mm"]) < 4.5 and abs(cand["wrap_id"] - prev["wrap_id"]) <= 1 for prev in chosen_z):
            continue
        chosen_z.append(cand)
        if len(chosen_z) >= 3:
            break

    for zi, zc in enumerate(chosen_z[:3]):
        ax_z = fig.add_subplot(gs[-1, zi])
        ax_z.set_facecolor("#111317")
        ct_c, ink_c = zc["ct_c"], zc["ink_c"]
        hz, wz = ct_c.shape
        ext_z = [0.0, wz * dx_strip_mm, hz * dx_strip_mm, 0.0]
        pos_c = ct_c[ct_c > 2.0]
        q2, q98 = (np.percentile(pos_c, [2.0, 98.5]) if pos_c.size >= 32 else (0.0, 255.0))
        if q98 <= q2:
            q2, q98 = 0.0, 255.0
        ct_n = np.clip((ct_c - float(q2)) / max(float(q98 - q2), 1e-4), 0.0, 1.0)
        ax_z.imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext_z, aspect="equal")
        alpha_z = np.clip((ink_c - 0.18) / 0.62, 0.0, 0.88)
        ax_z.imshow(ink_c, cmap="inferno", vmin=0.12, vmax=0.95, alpha=alpha_z, extent=ext_z, aspect="equal")
        b_z = min(2.0, 0.35 * wz * dx_strip_mm)
        ax_z.plot([0.4, 0.4 + b_z], [hz * dx_strip_mm - 0.35, hz * dx_strip_mm - 0.35], color="#00e5ff", lw=2.4)
        ax_z.text(0.4, max(0.25, hz * dx_strip_mm - 0.65), f"{b_z:.0f} mm", color="#00e5ff", fontsize=7.6, fontweight="bold")
        ax_z.set_title(
            f"4x Zoom #{zi + 1} | W{zc['wrap_id']} (H5B-2={zc['h5b2']:.3f}, tang={zc['tang']:.2f}, p995={zc['p995']:.2f})",
            color="#50fa7b",
            fontsize=8.6,
            fontweight="bold",
        )
        ax_z.set_xlabel("Local 10 mm Window (mm)", color="#f8f8f2", fontsize=7.5)
        ax_z.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax_z.tick_params(colors="#c9d1d9", labelsize=7.2)

    fig.suptitle(
        f"PRIVATE — WAVE-5 ELLIPTICAL 2D r(z,θ) 38mm RIBBON + 4x ZOOMS — DO NOT PUBLISH | {scroll}",
        color="#ff79c6",
        fontsize=12.4,
        fontweight="bold",
        y=0.994,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.962, bottom=0.028)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _upload_wave5_scroll_to_private_hf(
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
        local_f = private_dir / f"private_wave5_ribbon_{scroll}{suffix}"
        if local_f.is_file():
            api.upload_file(
                path_or_fileobj=str(local_f),
                path_in_repo=f"phase4_private_ribbons/wave5/{local_f.name}",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Private Wave-5 elliptical 38mm ribbon ({scroll}: {local_f.name})",
            )
    if public_json.is_file():
        api.upload_file(
            path_or_fileobj=str(public_json),
            path_in_repo="phase4_wave5/p4_wave5_public_aggregate.json",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Wave-5 coordinate-free public aggregate update ({scroll})",
        )
    print(f"[w5-ribbon] Synced {scroll} artifacts -> private {repo_id}", flush=True)


def run_wave5_for_scroll(
    scroll_entry: dict[str, Any],
    seed_entry: dict[str, Any],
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
    finding = audit_3d_crop_size((side, side, side), voxel_um, label=f"{scroll}_w5_crop")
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

    z_win = max(safe_z + side, int(seed_entry["winning_probe_z_s0"]))
    umb_yx_win = tuple(float(v) for v in seed_entry["umbilicus_s0_yx"])
    anchor_hot = tuple(float(v) for v in seed_entry["anchor_yx_s0"])
    seed_h5b2 = float(seed_entry.get("winning_probe_h5b2_score", 0.0))

    brick_cache = S3BrickCacheU8(str(scroll_entry["s3_uri"]), brick_size=128, max_workers=8)
    sl_l4 = brick_cache.fetch_coarse_slice(level=4, z_lvl=z_win // 16)
    fg_mask = compute_coarse_scroll_foreground_mask(sl_l4, dilate_iters=2)
    guide = fit_elliptical_radial_guide(
        sl_l4,
        umbilicus_yx_s0=umb_yx_win,
        anchor_yx_s0=anchor_hot,
        coarse_scale_factor=16,
        n_harmonics=4,
    )
    r_guide_fn = guide["eval_fn"]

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
        r_guide_fn=r_guide_fn,
    )
    if not bool(rib_grid["compliance"]["compliant"]):
        raise AssertionError(f"Wave-5 ribbon grid failed compliance for {scroll}")
    rib_origins = [tuple(int(v) for v in c) for c in rib_grid["crop_origins_zyx"]]
    for oz, _, _ in rib_origins:
        if oz < safe_z:
            raise AssertionError(f"Ribbon crop z={oz} violates safe_reserved_z_start={safe_z} for {scroll}")

    brick_cache.prefetch_for_origins(rib_origins, side=side)
    print(
        f"[w5-ribbon] {scroll} elliptical ribbon planned: {len(rib_origins)} crops "
        f"({rib_grid['n_xy_cells']}xy x {rib_grid['n_z_steps']}z, trim={rib_grid['air_cells_trimmed']}, "
        f"arc={rib_grid['arc_length_mm_actual']:.1f}mm, ecc={guide['eccentricity_ratio']:.2f}, "
        f"swing={guide['r_swing_vx']:.0f}vx, S3={brick_cache.total_stream_s:.1f}s)",
        flush=True,
    )

    p3d_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
    ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
    cube_shards: list[dict[str, Any]] = []
    cube_times: list[float] = []

    for idx_c, org in enumerate(rib_origins):
        raw_cube = brick_cache.read_cube(org, side=side)
        ct_vol.write_subvolume(org, raw_cube)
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
        p3d_vol.add_crop(org, res["cube_prob_3d"])
        cube_shards.append(res["shard_sub"])
        cube_times.append(float(res["sec"]))
        if (idx_c + 1) % 15 == 0 or (idx_c + 1) == len(rib_origins):
            print(
                f"[w5-ribbon] {scroll} cube {idx_c + 1}/{len(rib_origins)} | mean={np.mean(cube_times):.2f}s/c",
                flush=True,
            )

    s3_stream_s = float(brick_cache.total_stream_s)
    s3_bricks_fetched = int(brick_cache.n_bricks_fetched)
    brick_cache.clear()
    p3d_vol.finalize(free_accumulators=True).freeze()
    ct_vol.freeze()

    # Stage II: Guide-Relative Elliptical + 2D Axial-Tilt H5A-3 & Pore-Filtered H5B-2
    th_min, th_max = (float(v) for v in rib_grid["theta_range_rad"])
    z_lo, z_hi = (float(v) for v in rib_grid["z_bounds_s0"])
    rho_bounds = (th_min, th_max, -105.0, 105.0, z_lo + 8.0, z_hi - 8.0)

    sync_out = synchronize_and_unwrap_ribbon_sheets(
        p3d_vol,
        ct_vol,
        lambda _z, uy=umb_yx_win[0], ux=umb_yx_win[1]: (uy, ux),
        rho_bounds,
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
        r_guide_fn=r_guide_fn,
    )
    p3d_mut = int(sync_out.wrap_jump_risk["p3d_bytes_mutated"])
    non_cross = bool(sync_out.wrap_jump_risk["non_crossing_preserved"])
    if p3d_mut != 0:
        raise RuntimeError(f"READ-ONLY VIOLATION on {scroll}: p3d_bytes_mutated={p3d_mut}")
    if not non_cross:
        raise RuntimeError(f"NON-CROSSING VIOLATION on {scroll}: {sync_out.wrap_jump_risk}")

    dx_strip_mm = voxel_um / 1000.0
    ranked_strips: list[dict[str, Any]] = []
    for m_id in range(len(sync_out.ink_strips)):
        ink_s = sync_out.ink_strips[m_id]
        ct_s = sync_out.ct_strips[m_id]
        valid_s = ct_s > 2.0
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
        # Measure tangency in top box
        h_s, w_s = ink_s.shape
        top_tang = 0.0
        if hs.top_boxes:
            bx = hs.top_boxes[0]
            win_w_px = min(w_s, int(round(10.0 / dx_strip_mm)))
            win_h_px = min(h_s, int(round(4.5 / dx_strip_mm)))
            u_m = int(round(0.5 * (bx.u_min_mm + bx.u_max_mm) / dx_strip_mm))
            z_m = int(round(0.5 * (bx.z_min_mm + bx.z_max_mm) / dx_strip_mm))
            x0 = max(0, min(w_s - win_w_px, u_m - win_w_px // 2))
            y0 = max(0, min(h_s - win_h_px, z_m - win_h_px // 2))
            top_tang = compute_ct_tangency_score(ct_s[y0 : y0 + win_h_px, x0 : x0 + win_w_px])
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
                "top_tangency_score": round(float(top_tang), 4),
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

    ranked_strips.sort(key=lambda d: (float(d["h5b2_score"]), float(d["ink_p995"])), reverse=True)
    for rk, item in enumerate(ranked_strips, start=1):
        item["rank"] = rk

    mean_z_span = float(np.mean(np.max(sync_out.r_surfaces, axis=1) - np.min(sync_out.r_surfaces, axis=1)))
    private_summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "private_discovery_only": True,
        "scroll": scroll,
        "voxel_um": voxel_um,
        "crop_extent_um": round(side * voxel_um, 3),
        "promoted_canvas_pad_mode": canvas_pad_mode,
        "all_compliant": True,
        "safe_reserved_z_start": safe_z,
        "seed_probe_h5b2_score": seed_h5b2,
        "winning_probe_z_s0": int(z_win),
        "umbilicus_s0_yx": [round(umb_yx_win[0], 2), round(umb_yx_win[1], 2)],
        "anchor_yx_s0": [round(anchor_hot[0], 2), round(anchor_hot[1], 2)],
        "eccentricity_ratio": float(guide["eccentricity_ratio"]),
        "r_swing_vx": float(guide["r_swing_vx"]),
        "fourier_coeffs": guide["fourier_coeffs"],
        "polar_bounds": [round(float(v), 4) for v in rho_bounds],
        "n_ribbon_crops": len(rib_origins),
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
        "corridor_clamp_frac": float(sync_out.wrap_jump_risk.get("corridor_clamp_frac", 0.0)),
        "mean_axial_tilt_span_vx": round(mean_z_span, 2),
        "non_crossing_preserved": non_cross,
        "p3d_bytes_mutated": p3d_mut,
        "top_strips_meta": ranked_strips[:8],
    }

    private_out_dir.mkdir(parents=True, exist_ok=True)
    r_guide_curve = np.asarray(r_guide_fn(sync_out.theta_grid), dtype=np.float32)
    out_png = private_out_dir / f"private_wave5_ribbon_{scroll}.png"
    _render_wave5_private_ribbon_figure(
        scroll=scroll,
        voxel_um=voxel_um,
        sync_out=sync_out,
        r_guide_curve=r_guide_curve,
        ranked_strips=ranked_strips,
        summary_meta=private_summary,
        out_png=out_png,
    )

    top5_ids = [int(s["wrap_id"]) for s in ranked_strips[:5]]
    if top5_ids:
        np.savez_compressed(
            private_out_dir / f"private_wave5_ribbon_{scroll}_top_strips.npz",
            wrap_ids=np.array(top5_ids, dtype=np.int32),
            ink_strips=np.stack([sync_out.ink_strips[m].astype(np.float16) for m in top5_ids], axis=0),
            ct_strips=np.stack([sync_out.ct_strips[m].astype(np.float16) for m in top5_ids], axis=0),
            confidence_masks=np.stack([sync_out.confidence_masks[m].astype(np.float16) for m in top5_ids], axis=0),
            theta_grid=sync_out.theta_grid.astype(np.float32),
            z_grid=sync_out.z_grid.astype(np.float32),
            r_guide_curve=r_guide_curve.astype(np.float32),
            voxel_um=np.array([voxel_um], dtype=np.float32),
        )
    (private_out_dir / f"private_wave5_ribbon_{scroll}_summary.json").write_text(
        json.dumps(private_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[w5-ribbon] {scroll} DONE ({private_summary['total_scroll_min']:.1f}m) | "
        f"wraps={private_summary['n_synchronized_wraps']} | clamp={private_summary['corridor_clamp_frac']*100:.1f}% | "
        f"top1 H5B-2={ranked_strips[0]['h5b2_score']:.4f} | rimPen={ranked_strips[0]['tear_rim_penalty']:.3f} | "
        f"p995={ranked_strips[0]['ink_p995']:.3f}",
        flush=True,
    )
    return private_summary


def main(argv: list[str] | None = None) -> int:
    from colab_eval_phase2 import _load_villa_reader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--seeds-json", type=Path, required=True)
    parser.add_argument("--gate-summary", type=Path, required=True)
    parser.add_argument("--scrolls", nargs="+", default=list(DEFAULT_WAVE5_SCROLLS))
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--adapter-ckpt", type=Path, required=True)
    parser.add_argument("--private-out-dir", type=Path, required=True)
    parser.add_argument("--public-out-json", type=Path, required=True)
    parser.add_argument("--arc-length-mm", type=float, default=38.0)
    parser.add_argument("--radial-half-band-mm", type=float, default=0.35)
    parser.add_argument("--n-z-steps", type=int, default=3)
    parser.add_argument("--max-xy-cells", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--on-scroll-done-upload-hf", type=str, default="")
    args = parser.parse_args(argv)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    by_scroll = {str(s["scroll"]): s for s in catalog.get("scrolls", [])}
    seeds = json.loads(args.seeds_json.read_text(encoding="utf-8"))["scrolls"]
    gate = json.loads(args.gate_summary.read_text(encoding="utf-8"))
    promoted_pad = str(gate.get("promotion", {}).get("promoted_canvas_pad_mode", "none"))
    print(f"[w5-ribbon] Promoted canvas_pad_mode from Stage 0: {promoted_pad!r}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        "promoted_canvas_pad_mode": promoted_pad,
        "scrolls": {},
    }
    if args.resume and args.public_out_json.is_file():
        try:
            public_agg = json.loads(args.public_out_json.read_text(encoding="utf-8"))
        except Exception:
            pass

    for scroll in args.scrolls:
        if scroll not in by_scroll or scroll not in seeds:
            raise KeyError(f"Scroll {scroll!r} missing from catalog or Wave-5 seeds.")
        priv_sum_path = args.private_out_dir / f"private_wave5_ribbon_{scroll}_summary.json"
        if args.resume and priv_sum_path.is_file() and scroll in public_agg.get("scrolls", {}):
            print(f"[w5-ribbon] Resume: {scroll} already complete; skipping.", flush=True)
            continue

        priv_sum = run_wave5_for_scroll(
            by_scroll[scroll],
            seeds[scroll],
            surface_model=surface_model,
            tool=tool,
            cm_rv3=cm_rv3,
            adapter=adapter,
            teacher_encoder=teacher_encoder,
            sk_sampler=sk_sampler,
            normalizer=normalizer,
            fusion_mod=fusion_mod,
            canvas_pad_mode=promoted_pad,
            device=device,
            private_out_dir=args.private_out_dir,
            arc_length_mm=float(args.arc_length_mm),
            radial_half_band_mm=float(args.radial_half_band_mm),
            n_z_steps=int(args.n_z_steps),
            max_xy_cells=int(args.max_xy_cells),
        )
        public_agg["scrolls"][scroll] = sanitize_wave5_public_scroll_metrics(priv_sum)
        public_agg["generated_utc"] = datetime.now(timezone.utc).isoformat()
        args.public_out_json.parent.mkdir(parents=True, exist_ok=True)
        args.public_out_json.write_text(json.dumps(public_agg, indent=2) + "\n", encoding="utf-8")

        if args.on_scroll_done_upload_hf:
            _upload_wave5_scroll_to_private_hf(
                repo_id=str(args.on_scroll_done_upload_hf),
                private_dir=args.private_out_dir,
                public_json=args.public_out_json,
                scroll=scroll,
            )

    print(f"[w5-ribbon] ALL {len(args.scrolls)} SCROLLS COMPLETE -> {args.public_out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
