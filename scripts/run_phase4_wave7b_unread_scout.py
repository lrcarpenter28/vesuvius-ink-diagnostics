"""Phase 4 Wave 7B Stage 4 — Wide-Area `T7-C (H7A-3)` Bilateral Thin-Shell Unread Grand Prize Sweeps & 1.0 vx Zooms.

Streams anonymous S3 OME-Zarr (`s3://vesuvius-challenge-open-data/`, `anon=True`) across top unread
Grand Prize 8-9 um scrolls (`PHerc0125`, `PHerc1545`, `PHerc0358`, plus `PHerc1447` on Colab),
enforcing every 3D Ink Detection Prize compliance and zero-coordinate confidentiality guardrail:
  - Every Stage-I crop strictly `256^3 <= 2.50 mm` (`audit_3d_crop_size`) inside the official
    reserved upper-Z evaluation zone (`oz >= safe_reserved_z_start`), zero segmentation input
    beyond Exception-1 umbilicus.
  - Compares `FusionV2-3R` (Wave-6/7A control) head-to-head against the promoted Wave-7B
    neural champion (`T3-3` + `H7C-3`/`H7D-2`, plus `H7D-3` segmentation-free DirectVoxel3D
    cross-check on zoomed candidate windows).
  - Stages float16 crops on temporary SSD and freezes/samples/SHA-256-verifies/deletes ONE
    `SparseRibbonVolume` at a time (`< 2.5 GB` host RAM on Windows RTX 3080).
  - Stage II (100% read-only): CT-only `H5A-3` `synchronize_and_unwrap_ribbon_sheets` + Turn-7
    `T7-C` (`scan_thin_shell_ribbon_and_column_periodicity(..., method="H7A-3")`) + real-scroll
    `H7B-4` multi-lamina normal-stack physics verification (`p3d_bytes_mutated == 0 B` verified!).
  - Saves private multi-wrap contact sheets & 8-panel `1.0 vx` zoomed candidate plates strictly
    to gitignored `data/phase3_3d_scout/wave7b_ribbons/` -> private HF (`phase4_private_ribbons/wave7b/`),
    and writes strictly coordinate-free `reports/phase4_wave7b/p4_wave7b_unread_scout_public.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _build_wrap_surfaces_from_sync(
    sync_out: Any,
    umbilicus_yx: tuple[float, float],
) -> list[dict[str, Any]]:
    """Convert `synchronize_and_unwrap_ribbon_sheets` output into `(Hz, Ws, 3)` `pts_zyx` & inward `normals_zyx`."""
    z_grid = np.asarray(sync_out.z_grid, dtype=np.float32)  # (Hz,)
    th_grid = np.asarray(sync_out.theta_grid, dtype=np.float32)  # (Ws,)
    r_surfs = np.asarray(sync_out.r_surfaces, dtype=np.float32)  # (M, Hz, Ws)
    uy, ux = float(umbilicus_yx[0]), float(umbilicus_yx[1])

    cos_t = np.cos(th_grid)[None, :]  # (1, Ws)
    sin_t = np.sin(th_grid)[None, :]  # (1, Ws)
    zz_2d = np.broadcast_to(z_grid[:, None], (z_grid.size, th_grid.size))

    wrap_surfaces: list[dict[str, Any]] = []
    for m_id in range(r_surfs.shape[0]):
        r_m = r_surfs[m_id]
        yy_2d = uy + r_m * sin_t
        xx_2d = ux + r_m * cos_t
        pts = np.stack([zz_2d, yy_2d, xx_2d], axis=-1).astype(np.float32)
        # Inward radial unit normal (pointing toward scroll umbilicus)
        nrm = np.zeros_like(pts, dtype=np.float32)
        nrm[..., 1] = -sin_t
        nrm[..., 2] = -cos_t
        wrap_surfaces.append({"wrap_id": int(m_id), "pts_zyx": pts, "normals_zyx": nrm})
    return wrap_surfaces


def _render_private_contact_sheet(
    *,
    scroll: str,
    promoted_name: str,
    voxel_um: float,
    t7c_ctrl: Any,
    t7c_champ: Any,
    h7b4_scores_champ: dict[int, dict[str, float]],
    out_png: Path,
) -> None:
    """Render private multi-wrap bilateral contact sheet comparing Control vs Wave-7B Champion."""
    # Rank wraps by H7B-4 + bilateral strength on champion
    w_recs = list(t7c_champ.wraps)
    w_ctrl_by_id = {w.wrap_id: w for w in t7c_ctrl.wraps}
    w_recs.sort(
        key=lambda w: (
            float(h7b4_scores_champ.get(w.wrap_id, {}).get("h7b4_score", 0.0)),
            float(w.column_scout_score),
            float(w.bilat_p99),
        ),
        reverse=True,
    )
    top_w = w_recs[:4]
    n_show = max(1, len(top_w))
    dx_mm = float(voxel_um) / 1000.0

    fig = plt.figure(figsize=(18.0, 2.5 + 3.4 * n_show), dpi=150)
    fig.patch.set_facecolor("#111317")
    gs = fig.add_gridspec(n_show * 2, 2, width_ratios=[4.2, 1.0], hspace=0.42, wspace=0.12)

    for idx, w in enumerate(top_w):
        wc = w_ctrl_by_id[w.wrap_id]
        ct_2d = w.ct_mid_2d
        p_ch = w.p_thin_bilat_2d
        p_ct = wc.p_thin_bilat_2d
        hz, ws = ct_2d.shape
        ext = [0.0, ws * dx_mm, hz * dx_mm, 0.0]
        h7m = h7b4_scores_champ.get(w.wrap_id, {})

        # Row 2*idx: CT + Control bilateral overlay
        ax0 = fig.add_subplot(gs[2 * idx, 0])
        ax0.set_facecolor("#111317")
        pos_ct = ct_2d[ct_2d > 2.0]
        q2, q98 = np.percentile(pos_ct, [2.0, 98.5]) if pos_ct.size >= 32 else (0.0, 255.0)
        ct_n = np.clip((ct_2d - float(q2)) / max(float(q98 - q2), 1e-4), 0.0, 1.0)
        ax0.imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="auto")
        ax0.imshow(p_ct, cmap="inferno", vmin=0.10, vmax=0.95, alpha=np.clip((p_ct - 0.15) / 0.65, 0.0, 0.85), extent=ext, aspect="auto")
        ax0.set_title(
            f"Wrap W{w.wrap_id} | Control FusionV2-3R Bilateral | p99={wc.bilat_p99:.3f} | "
            f"f>=0.5={wc.bilat_frac_ge_05:.4f} | T7C={wc.column_scout_score:.4f} | pitch={wc.dominant_line_pitch_mm:.2f}mm",
            color="#8be9fd",
            fontsize=8.6,
            fontweight="bold",
        )
        ax0.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax0.tick_params(colors="#c9d1d9", labelsize=7.2)

        # Row 2*idx + 1: CT + Wave-7B Champion bilateral overlay
        ax1 = fig.add_subplot(gs[2 * idx + 1, 0])
        ax1.set_facecolor("#111317")
        ax1.imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="auto")
        ax1.imshow(p_ch, cmap="inferno", vmin=0.10, vmax=0.95, alpha=np.clip((p_ch - 0.15) / 0.65, 0.0, 0.85), extent=ext, aspect="auto")
        ax1.set_title(
            f"Wrap W{w.wrap_id} | Champion ({promoted_name}) Bilateral | H7B-4={h7m.get('h7b4_score', 0.0):.4f} "
            f"(blis={h7m.get('blis', 0.0):.3f}, fold={h7m.get('fold', 0.0):.3f}) | p99={w.bilat_p99:.3f} | "
            f"f>=0.5={w.bilat_frac_ge_05:.4f} | T7C={w.column_scout_score:.4f} | linePer={w.line_periodicity_score:.3f}",
            color="#50fa7b",
            fontsize=8.6,
            fontweight="bold",
        )
        ax1.set_xlabel("Tangential Arc Along Synchronized Wrap (mm)", color="#f8f8f2", fontsize=7.5)
        ax1.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax1.tick_params(colors="#c9d1d9", labelsize=7.2)

        # Right panel spanning both rows: Axial Z ink-energy profile (line periodicity check)
        axp = fig.add_subplot(gs[2 * idx : 2 * idx + 2, 1])
        axp.set_facecolor("#191d24")
        z_ax = np.linspace(0.0, hz * dx_mm, w.axial_profile_norm.size)
        axp.plot(w.axial_profile_norm, z_ax, color="#50fa7b", lw=1.4, label="Champ")
        if wc.axial_profile_norm.size == w.axial_profile_norm.size:
            axp.plot(wc.axial_profile_norm, z_ax, color="#8be9fd", lw=1.0, alpha=0.75, ls="--", label="Ctrl")
        axp.invert_yaxis()
        axp.set_title(f"W{w.wrap_id} Axial Z Profile\n(pitch={w.dominant_line_pitch_mm:.2f}mm)", color="#f8f8f2", fontsize=8.0)
        axp.set_xlabel("Norm. Energy", color="#c9d1d9", fontsize=7.2)
        axp.tick_params(colors="#c9d1d9", labelsize=7.0)
        axp.legend(loc="lower right", fontsize=6.8, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2")

    fig.suptitle(
        f"PRIVATE — WAVE-7B T7-C (H7A-3) BILATERAL THIN-SHELL RIBBON — DO NOT PUBLISH | {scroll} ({promoted_name})",
        color="#ff79c6",
        fontsize=12.0,
        fontweight="bold",
        y=0.992,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _render_private_zoom_8panel(
    *,
    scroll: str,
    wrap_id: int,
    promoted_name: str,
    voxel_um: float,
    ct_mid_2d: np.ndarray,
    p_ctrl_bilat: np.ndarray,
    p_champ_bilat: np.ndarray,
    p_h7d3_bilat: np.ndarray | None,
    ct_stack_17: np.ndarray,
    p_stack_17: np.ndarray,
    metrics: dict[str, Any],
    out_png: Path,
) -> None:
    """Render 8-panel 1.0 vx isometric zoomed diagnostic plate for brutal visual QA."""
    dx_mm = float(voxel_um) / 1000.0
    hz, ws = ct_mid_2d.shape
    ext = [0.0, ws * dx_mm, hz * dx_mm, 0.0]

    pos_ct = ct_mid_2d[ct_mid_2d > 2.0]
    q2, q98 = np.percentile(pos_ct, [2.0, 98.5]) if pos_ct.size >= 32 else (0.0, 255.0)
    ct_n = np.clip((ct_mid_2d - float(q2)) / max(float(q98 - q2), 1e-4), 0.0, 1.0)

    fig, axes = plt.subplots(2, 4, figsize=(20.0, 9.2), dpi=160)
    fig.patch.set_facecolor("#111317")
    for ax in axes.ravel():
        ax.set_facecolor("#111317")
        ax.tick_params(colors="#c9d1d9", labelsize=7.5)

    # Panel 1: Raw CT mid-lamina
    axes[0, 0].imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    axes[0, 0].set_title(f"1. CT Mid-Lamina (1.0 vx) | {scroll} W{wrap_id}", color="#f8f8f2", fontsize=9.0, fontweight="bold")

    # Panel 2: Control FusionV2-3R bilateral
    axes[0, 1].imshow(p_ctrl_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 1].set_title(
        f"2. Control FusionV2-3R Bilat (p99={metrics['ctrl_p99']:.3f}, f>=0.5={metrics['ctrl_frac05']:.4f})",
        color="#8be9fd", fontsize=8.5, fontweight="bold",
    )

    # Panel 3: Champion bilateral
    axes[0, 2].imshow(p_champ_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 2].set_title(
        f"3. Champion {promoted_name} Bilat (p99={metrics['champ_p99']:.3f}, f>=0.5={metrics['champ_frac05']:.4f})",
        color="#50fa7b", fontsize=8.5, fontweight="bold",
    )

    # Panel 4: H7D-3 DirectVoxel3D (segmentation-free cross-check)
    if p_h7d3_bilat is not None:
        axes[0, 3].imshow(p_h7d3_bilat, cmap="magma", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
        axes[0, 3].set_title(
            f"4. H7D-3 DirectVoxel3D Seg-Free (p99={metrics.get('h7d3_p99', 0.0):.3f})",
            color="#bd93f9", fontsize=8.5, fontweight="bold",
        )
    else:
        axes[0, 3].imshow(np.abs(p_champ_bilat - p_ctrl_bilat), cmap="viridis", vmin=0.0, vmax=0.5, extent=ext, aspect="equal")
        axes[0, 3].set_title("4. |Champion - Control| Diff Map", color="#bd93f9", fontsize=8.5, fontweight="bold")

    # Panel 5: Champion overlaid on CT with 2 mm scalebar
    axes[1, 0].imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    axes[1, 0].imshow(p_champ_bilat, cmap="inferno", vmin=0.10, vmax=0.95, alpha=np.clip((p_champ_bilat - 0.14) / 0.65, 0.0, 0.88), extent=ext, aspect="equal")
    sb = min(2.0, 0.35 * ws * dx_mm)
    axes[1, 0].plot([0.35, 0.35 + sb], [hz * dx_mm - 0.30, hz * dx_mm - 0.30], color="#00e5ff", lw=2.6)
    axes[1, 0].text(0.35, max(0.2, hz * dx_mm - 0.55), f"{sb:.0f} mm", color="#00e5ff", fontsize=8.0, fontweight="bold")
    axes[1, 0].set_title("5. Champion Overlay on CT (1.0 vx)", color="#50fa7b", fontsize=9.0, fontweight="bold")

    # Panel 6: Normal CT cross-section through peak row ([-8, +8] vx)
    pk_r = int(np.argmax(np.mean(p_champ_bilat, axis=1)))
    ct_xs = ct_stack_17[:, pk_r, :]
    axes[1, 1].imshow(ct_xs, cmap="gray", aspect="auto", extent=[0.0, ws * dx_mm, 8.0, -8.0])
    axes[1, 1].axhline(0.0, color="#00e5ff", lw=0.9, ls="--")
    axes[1, 1].set_title("6. CT Normal Cross-Section (nu in [-8,+8] vx)", color="#f8f8f2", fontsize=8.5, fontweight="bold")
    axes[1, 1].set_ylabel("Normal nu (vx)", color="#c9d1d9", fontsize=7.5)

    # Panel 7: Normal P_3d cross-section through peak row
    p_xs = p_stack_17[:, pk_r, :]
    axes[1, 2].imshow(p_xs, cmap="inferno", vmin=0.0, vmax=0.95, aspect="auto", extent=[0.0, ws * dx_mm, 8.0, -8.0])
    axes[1, 2].axhline(0.0, color="#50fa7b", lw=0.9, ls="--")
    axes[1, 2].set_title("7. Champion P_3d Normal Stack (nu in [-8,+8] vx)", color="#50fa7b", fontsize=8.5, fontweight="bold")
    axes[1, 2].set_ylabel("Normal nu (vx)", color="#c9d1d9", fontsize=7.5)

    # Panel 8: Quantitative Gate Summary vs Wave-7A 14-Window Thresholds
    axes[1, 3].axis("off")
    lines = [
        f"SCROLL: {scroll} | Wrap W{wrap_id}",
        f"Champion: {promoted_name}",
        "------------------------------------------",
        f"H7B-4 (Champ):  {metrics['h7b4_champ']:.5f} (base={metrics['h7b4_champ_base']:.4f})",
        f"  Blister pen:  {metrics['h7b4_champ_blis']:.4f}  (GT < 0.08)",
        f"  Fold pen:     {metrics['h7b4_champ_fold']:.4f}  (GT < 0.08)",
        f"  Unimodality:  {metrics['h7b4_champ_uni']:.4f}",
        f"  Normal FWHM:  {metrics['h7b4_champ_fwhm_vx']:.2f} vx",
        f"H7B-4 (Ctrl):   {metrics['h7b4_ctrl']:.5f}",
        "------------------------------------------",
        f"Champ p99:      {metrics['champ_p99']:.4f}  (W7A GT thr=0.583)",
        f"Champ f>=0.5:   {metrics['champ_frac05']:.5f} (W7A GT thr=0.0139)",
        f"H7A-3 LinePer:  {metrics['line_periodicity']:.4f} (pitch={metrics['pitch_mm']:.2f} mm)",
        f"H7A-3 InterWrap:{metrics['inter_wrap_continuity']:.4f}",
        f"p3d_mutated:    {metrics['p3d_bytes_mutated']} B (SHA-256 OK)",
        f"All crops <=2.5mm: True",
    ]
    axes[1, 3].text(
        0.04, 0.96, "\n".join(lines),
        va="top", ha="left", family="monospace", fontsize=8.2, color="#f8f8f2",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#191d24", edgecolor="#44475a"),
    )

    fig.suptitle(
        f"PRIVATE — WAVE-7B 1.0 vx ISOMETRIC CANDIDATE ZOOM — DO NOT PUBLISH | {scroll} W{wrap_id}",
        color="#ff79c6",
        fontsize=12.0,
        fontweight="bold",
        y=0.992,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def sanitize_public_scroll_record(priv: dict[str, Any]) -> dict[str, Any]:
    """Strictly strip ALL raw coordinates / umbilicus / anchors / polar bounds / crop origins."""
    return {
        "scroll": str(priv["scroll"]),
        "voxel_um": round(float(priv["voxel_um"]), 3),
        "crop_extent_um": round(float(priv["crop_extent_um"]), 1),
        "all_crops_compliant_le_2p5mm": bool(priv["all_crops_compliant_le_2p5mm"]),
        "promoted_champion_name": str(priv["promoted_champion_name"]),
        "n_ribbon_crops": int(priv["n_ribbon_crops"]),
        "arc_length_mm_actual": round(float(priv["arc_length_mm_actual"]), 2),
        "axial_height_mm": round(float(priv["axial_height_mm"]), 2),
        "eccentricity_ratio": round(float(priv["eccentricity_ratio"]), 4),
        "n_synchronized_wraps": int(priv["n_synchronized_wraps"]),
        "non_crossing_preserved": bool(priv["non_crossing_preserved"]),
        "p3d_bytes_mutated_ctrl": int(priv["p3d_bytes_mutated_ctrl"]),
        "p3d_bytes_mutated_champ": int(priv["p3d_bytes_mutated_champ"]),
        "ct_tracking_uses_ink_input": False,
        "mean_stage1_sec_per_cube": round(float(priv["mean_stage1_sec_per_cube"]), 2),
        "t7c_ctrl_column_scout_score": round(float(priv["t7c_ctrl_column_scout_score"]), 5),
        "t7c_ctrl_inter_wrap_continuity": round(float(priv["t7c_ctrl_inter_wrap_continuity"]), 4),
        "t7c_ctrl_max_bilat_p99": round(float(priv["t7c_ctrl_max_bilat_p99"]), 4),
        "t7c_ctrl_max_bilat_frac05": round(float(priv["t7c_ctrl_max_bilat_frac05"]), 6),
        "t7c_champ_column_scout_score": round(float(priv["t7c_champ_column_scout_score"]), 5),
        "t7c_champ_inter_wrap_continuity": round(float(priv["t7c_champ_inter_wrap_continuity"]), 4),
        "t7c_champ_max_bilat_p99": round(float(priv["t7c_champ_max_bilat_p99"]), 4),
        "t7c_champ_max_bilat_frac05": round(float(priv["t7c_champ_max_bilat_frac05"]), 6),
        "t7c_mean_proj_sec_per_wrap": round(float(priv["t7c_mean_proj_sec_per_wrap"]), 4),
        "top_zoom_metrics": priv["top_zoom_metrics"],
        "total_scroll_min": round(float(priv["total_scroll_min"]), 2),
    }


def load_private_seed_for_scroll(repo_root: Path, scroll: str) -> dict[str, Any]:
    """Load private Wave-5 or Wave-4 seed anchor for `scroll` (never written into public reports)."""
    cands = [
        repo_root / "data" / "phase3_3d_scout" / "wave5_ribbons" / f"private_wave5_ribbon_{scroll}_summary.json",
        repo_root / "data" / "phase3_3d_scout" / "wave4_ribbons" / f"private_ribbon_{scroll}_summary.json",
    ]
    for p in cands:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Missing private Wave-4/5 seed summary for {scroll}: tried {[str(c) for c in cands]}")


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "src"))
    sys.path.insert(0, str(repo_root / "scripts"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    from train_phase4_wave7b_neural import (
        _calibrate_ls_zero_pedestal_np,
        _compute_ct_ray_and_geom_2d,
        install_full_local_zarr_shims,
    )

    install_full_local_zarr_shims(repo_root)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", type=Path, default=Path(os.environ.get("P2_BENCH_ROOT", str(repo_root / "data" / "benchmarks_p2"))))
    parser.add_argument("--ckpt-root", type=Path, default=repo_root / "data" / "phase4_wave7_ckpts")
    parser.add_argument("--wave7b-runs", type=Path, default=repo_root / "data" / "phase4_wave7b_runs")
    parser.add_argument("--neural-summary", type=Path, default=repo_root / "reports" / "phase4_wave7b" / "p4_wave7b_neural_tournament_summary.json")
    parser.add_argument("--private-out-dir", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave7b_ribbons")
    parser.add_argument("--public-out-json", type=Path, default=repo_root / "reports" / "phase4_wave7b" / "p4_wave7b_unread_scout_public.json")
    parser.add_argument("--scrolls", type=str, default="", help="Comma-separated scrolls (empty => auto by VRAM)")
    parser.add_argument("--arc-mm", type=float, default=0.0, help="Ribbon arc length mm (0 => 38 on >=30GB else 22)")
    parser.add_argument("--n-z-steps", type=int, default=0, help="Axial Z crop layers (0 => 3 on >=30GB else 2)")
    parser.add_argument("--upload-hf-repo", type=str, default="bedraggler/vesuvius-p1-ink-ablation")
    parser.add_argument("--resume", action="store_true", help="Reuse completed per-scroll private summaries/plates")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    big_gpu = total_gib >= 30.0
    scroll_list = (
        [s.strip() for s in args.scrolls.split(",") if s.strip()]
        if args.scrolls.strip()
        else (["PHerc0125", "PHerc1545", "PHerc0358", "PHerc1447"] if big_gpu else ["PHerc0125", "PHerc1545", "PHerc0358"])
    )
    arc_mm = float(args.arc_mm) if float(args.arc_mm) > 0.0 else (38.0 if big_gpu else 22.0)
    n_z_steps = int(args.n_z_steps) if int(args.n_z_steps) > 0 else (3 if big_gpu else 2)
    max_xy_cells = 30 if big_gpu else 16

    # Read promoted neural variant from Step 3
    promoted_var = "h7c3_t33_3reader"
    if args.neural_summary.is_file():
        ns_doc = json.loads(args.neural_summary.read_text(encoding="utf-8"))
        promoted_var = str(ns_doc.get("promotion_decision", {}).get("promoted_variant", promoted_var))
    print(
        f"[w7b-scout] Device={gpu_name} ({total_gib:.1f} GiB) | scrolls={scroll_list} | "
        f"arc={arc_mm}mm x {n_z_steps}z | promoted={promoted_var}",
        flush=True,
    )

    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from eval_phase4_wave7b_stage1 import apply_h7c3_cube_sheets
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, compute_scroll_anchors
    from vesuvius_lab.hotspot_zoom_harness import track_bilateral_ct_epidermis_and_midplane
    from vesuvius_lab.phase3_3d_scout import (
        SparseRibbonVolume,
        compute_coarse_scroll_foreground_mask,
        fit_elliptical_radial_guide,
        plan_compliant_curved_ribbon_grid,
    )
    from vesuvius_lab.prize_3d_compliance import RESERVED_SCROLL_INDEX, audit_3d_crop_size, normalize_scroll_id
    from vesuvius_lab.turn4_operators import (
        SingleKernelCubePyramidSampler,
        prepare_rank_preserving_cube,
        robust_normalize_3d_masked_torch,
    )
    from vesuvius_lab.turn5_operators import synchronize_and_unwrap_ribbon_sheets
    from vesuvius_lab.turn6_operators import sample_deblurred_p3d_epidermis
    from vesuvius_lab.turn7_operators import (
        DirectVoxelInkStudent3D,
        NormalRayNonGenerativeCalibrator1D,
        scan_thin_shell_ribbon_and_column_periodicity,
        score_multilamina_normal_stack_ink,
    )
    from vesuvius_lab.wave3_pipeline import (
        WAVE3B_SPLAT_PRESETS,
        apply_fusion_v2_cube_sheets,
        build_wave3_fusion_v2,
        compute_voxel_papyrus_gate_3d,
        infer_adapter_v2_cube_sheets_batched,
        infer_reader_v3_cube_sheets_batched,
        load_any_dinovol_adapter,
    )

    repo_dir = args.bench_root / "incrop-3d-ink"
    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import incrop_3d_ink as tool

    weights_dir = repo_dir / "weights"
    atlas_ckpt = weights_dir / "atlas-mini-h.safetensors"
    backbone_ckpt = weights_dir / "dinovol_teacher_backbone.pt"
    rv3_ckpt = weights_dir / "reader-v3.pth"
    t32_ckpt = args.ckpt_root / "t3_2_flat_physical256" / "swa_final.pth"
    t32b_ckpt = args.ckpt_root / "t3_2b_fast_conv3d" / "best_ema.pth"
    t33_ckpt = args.wave7b_runs / "t3_3_adapter" / "swa_final.pth"
    h7d3_ckpt = args.wave7b_runs / "h7d3_direct_voxel3d" / "swa_final.pth"
    h7d2_a_ckpt = args.wave7b_runs / "h7d2_calibrator1d" / "h7d2_foldA.pth"
    h7d2_b_ckpt = args.wave7b_runs / "h7d2_calibrator1d" / "h7d2_foldB.pth"

    catalog = json.loads((repo_root / "data" / "phase3_3d_scout" / "gp_reserved_z_scout_catalog.json").read_text(encoding="utf-8"))
    cat_by_scroll = {str(e["scroll"]): e for e in catalog["scrolls"]}

    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    bf16_teacher = bool(device.type == "cuda" and not big_gpu and use_bf16)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    layers = np.arange(-8, 9)
    side = 256

    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    args.public_out_json.parent.mkdir(parents=True, exist_ok=True)

    public_scrolls: dict[str, Any] = {}

    for scroll in scroll_list:
        priv_sum_p = args.private_out_dir / f"private_wave7b_summary_{scroll}.json"
        priv_rib_p = args.private_out_dir / f"private_wave7b_ribbon_{scroll}.png"
        priv_zm_p = args.private_out_dir / f"private_wave7b_zoom_{scroll}.png"
        if args.resume and priv_sum_p.is_file() and priv_rib_p.is_file() and priv_zm_p.is_file():
            priv_rec = json.loads(priv_sum_p.read_text(encoding="utf-8"))
            public_scrolls[scroll] = sanitize_public_scroll_record(priv_rec)
            print(f"[w7b-scout] {scroll}: reusing completed summary & plates (--resume)", flush=True)
            continue
        t_scroll = time.perf_counter()
        scroll_entry = cat_by_scroll[scroll]
        seed_entry = load_private_seed_for_scroll(repo_root, scroll)
        spec = RESERVED_SCROLL_INDEX[normalize_scroll_id(scroll)]
        voxel_um = float(scroll_entry.get("voxel_um", spec.voxel_um))
        safe_z = max(int(spec.reserved_z_start), int(scroll_entry.get("safe_reserved_z_start", spec.reserved_z_start)))

        finding = audit_3d_crop_size((side, side, side), voxel_um, label=f"{scroll}_w7b_crop")
        if not finding.compliant:
            raise RuntimeError(f"3D crop size compliance violation on {scroll}: {finding.message}")

        z_win = max(safe_z + side, int(seed_entry["winning_probe_z_s0"]))
        umb_yx_win = tuple(float(v) for v in seed_entry["umbilicus_s0_yx"])
        anchor_hot = tuple(float(v) for v in seed_entry["anchor_yx_s0"])

        brick_cache = S3BrickCacheU8(str(scroll_entry["s3_uri"]), brick_size=128, max_workers=8)
        sl_l4 = brick_cache.fetch_coarse_slice(level=4, z_lvl=z_win // 16)
        fg_mask = compute_coarse_scroll_foreground_mask(sl_l4, dilate_iters=2)
        guide = fit_elliptical_radial_guide(
            sl_l4, umbilicus_yx_s0=umb_yx_win, anchor_yx_s0=anchor_hot, coarse_scale_factor=16, n_harmonics=4,
        )
        r_guide_fn = guide["eval_fn"]

        rib_grid = plan_compliant_curved_ribbon_grid(
            scroll,
            z_center_s0=z_win,
            umbilicus_yx_s0=umb_yx_win,
            anchor_yx_s0=anchor_hot,
            arc_length_mm=arc_mm,
            radial_half_band_mm=0.35,
            n_z_steps=n_z_steps,
            crop_side=side,
            stride=192,
            volume_id=str(scroll_entry.get("volume_id", spec.volume_id)),
            coarse_fg_mask=fg_mask,
            coarse_scale_factor=16,
            max_xy_cells=max_xy_cells,
            r_guide_fn=r_guide_fn,
        )
        if not bool(rib_grid["compliance"]["compliant"]):
            raise AssertionError(f"Wave-7B ribbon grid failed compliance for {scroll}")
        rib_origins = [tuple(int(v) for v in c) for c in rib_grid["crop_origins_zyx"]]
        for oz, _, _ in rib_origins:
            if oz < safe_z:
                raise AssertionError(f"Crop oz={oz} < safe_reserved_z_start={safe_z} on {scroll}")

        brick_cache.prefetch_for_origins(rib_origins, side=side)
        print(
            f"[w7b-scout] {scroll}: {len(rib_origins)} compliant 256^3 crops "
            f"(arc={rib_grid['arc_length_mm_actual']:.1f}mm, ecc={guide['eccentricity_ratio']:.2f}, S3={brick_cache.total_stream_s:.1f}s)",
            flush=True,
        )

        # Stage per-cube float16 outputs on temporary SSD so host RAM stays < 2.5 GB on 15.8 GB Windows!
        tmp_scroll_dir = args.private_out_dir / f"_tmp_{scroll}"
        if tmp_scroll_dir.exists():
            shutil.rmtree(tmp_scroll_dir, ignore_errors=True)
        tmp_scroll_dir.mkdir(parents=True, exist_ok=True)

        # Pass 1: AtlasMiniH sheet extraction
        surface_model = tool.load_surface_model(atlas_ckpt, backbone=backbone_ckpt)
        cube_shards: list[dict[str, Any]] = []
        valid_origins: list[tuple[int, int, int]] = []
        t_s1_start = time.perf_counter()

        for ci, org in enumerate(rib_origins):
            raw = brick_cache.read_cube(org, side=side)
            ct = torch.from_numpy(raw.astype(np.float32)).to(device)
            axis = torch.arange(side, device=device).float()
            to_centre = torch.zeros(3, side, side, side, device=device)
            to_centre[1] = (float(umb_yx_win[0]) - float(org[1]) - axis)[None, :, None]
            to_centre[2] = (float(umb_yx_win[1]) - float(org[2]) - axis)[None, None, :]

            surf_out = tool.predict_surface(surface_model, ct, to_centre)
            sheets = tool.split_sheets(*surf_out)
            if sheets is None:
                del ct, axis, to_centre, surf_out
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
            # Compact `[::2, ::2]` per-cube shard cloud matching H5A-3 `synchronize_and_unwrap_ribbon_sheets`
            pts_np = pts_k.detach().float().cpu().numpy()
            nrm_np = nrm_k.detach().float().cpu().numpy()
            msk_np = msk_k.detach().float().cpu().numpy().astype(bool)
            cube_shards.append(
                {
                    "origin_zyx": org,
                    "pts_k": [pts_np[k, ::2, ::2].astype(np.float32, copy=True) for k in range(msk_np.shape[0])],
                    "nrm_k": [nrm_np[k, ::2, ::2].astype(np.float32, copy=True) for k in range(msk_np.shape[0])],
                    "msk_k": [msk_np[k, ::2, ::2].astype(bool, copy=True) for k in range(msk_np.shape[0])],
                }
            )
            np.savez(
                tmp_scroll_dir / f"c_{idx_v:03d}_geom.npz",
                raw_u8=raw.astype(np.uint8),
                points_np=pts_np,
                normals_np=nrm_np,
                mask_np=msk_np,
                stacks_u8=stacks_u8,
                anc_vec=np.array([anc.tau_otsu, anc.mu_global, anc.sigma_global, anc.voxel_size_um], dtype=np.float32),
            )
            kw_s: dict[str, np.ndarray] = {}
            if band_3d is not None:
                kw_s["band_3d"] = band_3d.astype(np.float16, copy=False)
            if normal_3d is not None:
                kw_s["normal_3d"] = normal_3d.astype(np.float16, copy=False)
            np.savez(tmp_scroll_dir / f"c_{idx_v:03d}_surf.npz", **kw_s)
            del ct, axis, to_centre, surf_out, sheets, pts_k, nrm_k, msk_k, band_3d, normal_3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        brick_cache.clear()
        surface_model.cpu()
        del surface_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [w7b-scout] {scroll} Pass 1 AtlasMiniH done: {len(valid_origins)} valid cubes", flush=True)

        # Pass 2: Shared Frozen DinoVol + T3-2 + T3-2b + T3-3 + H7D-3
        teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
        if bf16_teacher:
            teacher_encoder.to(dtype=torch.bfloat16)
            for m_sub in teacher_encoder.modules():
                if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                    m_sub.periods.data = m_sub.periods.data.float()
            torch.cuda.empty_cache()
        adp_t32, _ = load_any_dinovol_adapter(t32_ckpt, device)
        adp_t32b, _ = load_any_dinovol_adapter(t32b_ckpt, device)
        adp_map: dict[str, torch.nn.Module] = {"t3_2_so2": adp_t32, "t3_2b_fast": adp_t32b}
        if t33_ckpt.is_file():
            adp_t33, _ = load_any_dinovol_adapter(t33_ckpt, device)
            adp_map["t3_3_hn"] = adp_t33
        mod_h7d3 = None
        if h7d3_ckpt.is_file():
            d3_ck = torch.load(h7d3_ckpt, map_location="cpu", weights_only=False)
            mod_h7d3 = DirectVoxelInkStudent3D.from_compassrope_pyramid(in_channels=1).to(device).eval()
            mod_h7d3.load_state_dict(d3_ck["model_state_dict"], strict=True)

        sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
        normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
        from vesuvius_lab.coscientist_operators import ScrollAnchorStats

        for idx_v in range(len(valid_origins)):
            with np.load(tmp_scroll_dir / f"c_{idx_v:03d}_geom.npz") as gz:
                raw_u8 = gz["raw_u8"]
                pts_np = gz["points_np"]
                nrm_np = gz["normals_np"]
                msk_np = gz["mask_np"]
                stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
                av = gz["anc_vec"]
            anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]))
            with torch.inference_mode():
                cube_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(device)
                cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
                pyr = extract_teacher_pyramid(
                    teacher_encoder,
                    cube_norm.to(dtype=torch.bfloat16) if bf16_teacher else cube_norm,
                    torch.bfloat16 if bf16_teacher else (torch.bfloat16 if use_bf16 else torch.float16),
                )
                rd = infer_adapter_v2_cube_sheets_batched(
                    adp_map, None, normalizer, raw_u8, pts_np, nrm_np, msk_np, stacks_u8, anc, device,
                    sampler=sk_sampler, teacher_pyr=pyr, patch_xy=128, overlap=0.5,
                    tile_batch=4 if not big_gpu else 12, min_valid_frac=0.0, return_timings=False,
                )
                kw_p = {k: np.stack(v, axis=0).astype(np.float16) for k, v in rd.items()}
                np.savez(tmp_scroll_dir / f"c_{idx_v:03d}_adp.npz", **kw_p)
                if mod_h7d3 is not None:
                    if big_gpu:
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16 if use_bf16 else torch.float16):
                            lg3 = mod_h7d3.forward_from_pyramid(cube_norm, pyr)
                    else:
                        lg3 = mod_h7d3.forward_chunked_256(
                            cube_norm, pyr, chunk_size=128, overlap=32,
                            amp_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                        )
                    p3_d = torch.sigmoid(lg3.float())[0, 0].cpu().numpy().astype(np.float16)
                    np.save(tmp_scroll_dir / f"c_{idx_v:03d}_h7d3.npy", p3_d)
                    del lg3, p3_d
                del cube_t, cube_norm, pyr
            if device.type == "cuda":
                torch.cuda.empty_cache()

        teacher_encoder.cpu()
        for m_a in adp_map.values():
            m_a.cpu()
        if mod_h7d3 is not None:
            mod_h7d3.cpu()
        del teacher_encoder, adp_map, mod_h7d3, sk_sampler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [w7b-scout] {scroll} Pass 2 Shared DinoVol + Adapters + H7D-3 done", flush=True)

        # Pass 3: reader-v3 + Fusion + Splatting -> SSD float16 volumes (control & champion)
        cm_rv3 = _load_villa_reader(rv3_ckpt, device)
        h7d2_models = None
        if promoted_var == "h7d2_t33_calibrator1d" and h7d2_a_ckpt.is_file() and h7d2_b_ckpt.is_file():
            ma = NormalRayNonGenerativeCalibrator1D(n_readers=3, ray_depth=17, hidden_dim=32).to(device).eval()
            mb = NormalRayNonGenerativeCalibrator1D(n_readers=3, ray_depth=17, hidden_dim=32).to(device).eval()
            ma.load_state_dict(torch.load(h7d2_a_ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
            mb.load_state_dict(torch.load(h7d2_b_ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
            h7d2_models = (ma, mb)

        for idx_v in range(len(valid_origins)):
            with np.load(tmp_scroll_dir / f"c_{idx_v:03d}_geom.npz") as gz:
                raw_u8 = gz["raw_u8"]
                pts_np = gz["points_np"]
                nrm_np = gz["normals_np"]
                msk_np = gz["mask_np"]
                stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
                av = gz["anc_vec"]
            anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]))
            with np.load(tmp_scroll_dir / f"c_{idx_v:03d}_surf.npz") as sz:
                b3d = sz["band_3d"] if "band_3d" in sz.files else None
                n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
            with np.load(tmp_scroll_dir / f"c_{idx_v:03d}_adp.npz") as az:
                p_t32 = [az["t3_2_so2"][k].astype(np.float32) for k in range(az["t3_2_so2"].shape[0])]
                p_t32b = [az["t3_2b_fast"][k].astype(np.float32) for k in range(az["t3_2b_fast"].shape[0])]
                p_t33 = [az["t3_3_hn"][k].astype(np.float32) for k in range(az["t3_3_hn"].shape[0])] if "t3_3_hn" in az.files else p_t32b

            p_rv3, _ = infer_reader_v3_cube_sheets_batched(
                cm_rv3, stacks_u8, msk_np, device,
                canvas_size=384, batch_size=6 if not big_gpu else 16,
                q4_align=True, stats_over_valid_box=False, valid_box_mode="dynamic",
                canvas_pad_mode="none", min_valid_frac=0.0,
            )

            # Control: FusionV2-3R (stock rv3 + T3-2 + T3-2b)
            p_adp_stock = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]
            f_ctrl, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_adp_stock, stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(side, side, side), use_tear_rim=True, device=device,
            )

            # Champion sheet fusion
            if promoted_var == "h7c3_stock_3reader":
                f_champ = apply_h7c3_cube_sheets(
                    p_rv3, p_t32, p_t32b, stacks_u8, msk_np, pts_np, anc,
                    ls_floors=((0.25, 0.50), (0.125, 0.75), (0.125, 0.75)),
                    vol_shape_zyx=(side, side, side), voxel_um=voxel_um, use_tear_rim=True, method="H7C-3", device=device,
                )["consensus_2d"]
            elif promoted_var == "fusion_v2_t33_3reader":
                p_t33_ls25 = [0.125 + 0.75 * _calibrate_ls_zero_pedestal_np(x, 0.025, 0.925) for x in p_t33]
                p_adp_33 = [0.5 * (a + b) for a, b in zip(p_t32, p_t33_ls25)]
                f_champ, _ = apply_fusion_v2_cube_sheets(
                    fusion_mod, p_rv3, p_adp_33, stacks_u8, msk_np, pts_np, anc,
                    vol_shape_zyx=(side, side, side), use_tear_rim=True, device=device,
                )
            elif promoted_var == "h7d2_t33_calibrator1d" and h7d2_models is not None:
                ma, mb = h7d2_models
                f_champ = []
                with torch.inference_mode():
                    for k in range(len(p_rv3)):
                        msk = np.asarray(msk_np[k], dtype=bool)
                        rp_cal = np.stack([
                            _calibrate_ls_zero_pedestal_np(p_rv3[k], 0.25, 0.50),
                            _calibrate_ls_zero_pedestal_np(p_t32[k], 0.125, 0.75),
                            _calibrate_ls_zero_pedestal_np(p_t33[k], 0.025, 0.925),
                        ], axis=0)
                        ct_r, gm = _compute_ct_ray_and_geom_2d(stacks_u8[k], pts_np[k], anc, voxel_um)
                        rp_t = torch.from_numpy(rp_cal).unsqueeze(0).to(device)
                        ct_t = torch.from_numpy(ct_r).unsqueeze(0).to(device)
                        gm_t = torch.from_numpy(gm).unsqueeze(0).to(device)
                        p_k = 0.5 * (torch.sigmoid(ma(rp_t, ct_t, gm_t)) + torch.sigmoid(mb(rp_t, ct_t, gm_t)))[0, 0].cpu().numpy()
                        f_champ.append(np.where(msk, p_k, 0.0).astype(np.float32))
            else:
                # Default / h7c3_t33_3reader (or fallback if promoted_var == fusion_v2_b20_3reader -> still evaluate H7C-3(T3-3) head-to-head!)
                f_champ = apply_h7c3_cube_sheets(
                    p_rv3, p_t32, p_t33, stacks_u8, msk_np, pts_np, anc,
                    ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
                    vol_shape_zyx=(side, side, side), voxel_um=voxel_um, use_tear_rim=True, method="H7C-3", device=device,
                )["consensus_2d"]

            prep = prepare_rank_preserving_cube(
                pts_np, nrm_np, msk_np, stacks_u8, raw_u8,
                anchors=anc, band_3d=b3d, normal_3d=n3d,
                splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
                chunk_size=int(soft50["chunk_size"]), device=device,
            )
            gate_3d = compute_voxel_papyrus_gate_3d(
                raw_u8, anc, air_suppress=float(soft50["air_suppress"]),
                tau_shift_sigma=float(soft50["tau_shift_sigma"]), device=device,
            )
            v_ctrl = splat_prepared_soft50_air88(
                prep, gate_3d, f_ctrl, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device,
            ).astype(np.float16)
            v_champ = splat_prepared_soft50_air88(
                prep, gate_3d, f_champ, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device,
            ).astype(np.float16)
            np.save(tmp_scroll_dir / f"c_{idx_v:03d}_ctrl3d.npy", v_ctrl)
            np.save(tmp_scroll_dir / f"c_{idx_v:03d}_champ3d.npy", v_champ)
            del prep, gate_3d, v_ctrl, v_champ, b3d, n3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        cm_rv3.model.cpu()
        del cm_rv3
        if h7d2_models is not None:
            h7d2_models[0].cpu(); h7d2_models[1].cpu()
            del h7d2_models
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        mean_s1_spc = (time.perf_counter() - t_s1_start) / max(len(valid_origins), 1)
        print(f"  [w7b-scout] {scroll} Stage-I complete ({mean_s1_spc:.2f} s/cube)", flush=True)

        # Stage II (100% Read-Only): Assemble CT volume ONCE, then ONE P_3d SparseRibbonVolume at a time (< 2.5 GB RAM!)
        ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
        for idx_v, org in enumerate(valid_origins):
            with np.load(tmp_scroll_dir / f"c_{idx_v:03d}_geom.npz") as gz:
                ct_vol.write_subvolume(org, gz["raw_u8"])
        ct_vol.freeze()

        th_min, th_max = (float(v) for v in rib_grid["theta_range_rad"])
        z_lo, z_hi = (float(v) for v in rib_grid["z_bounds_s0"])
        rho_bounds = (th_min, th_max, -105.0, 105.0, z_lo + 8.0, z_hi - 8.0)

        # Volume 1: Control FusionV2-3R
        p3d_ctrl = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            p3d_ctrl.add_crop(org, np.load(tmp_scroll_dir / f"c_{idx_v:03d}_ctrl3d.npy").astype(np.float32))
        p3d_ctrl.finalize(free_accumulators=True).freeze()

        sync_out = synchronize_and_unwrap_ribbon_sheets(
            p3d_ctrl, ct_vol,
            lambda _z, uy=umb_yx_win[0], ux=umb_yx_win[1]: (uy, ux),
            rho_bounds, cube_shards=cube_shards, method="H5A-3",
            num_wraps=None, d_min=3.8, band_half_width_vx=2, projection="max",
            arc_step_vx=1.0, z_step_vx=1.0, solve_arc_step_vx=8.0, solve_z_step_vx=8.0,
            solve_r_step_vx=1.0, coords_are_global=False, unwrap_strips=True, r_guide_fn=r_guide_fn,
        )
        p3d_mut_ctrl = int(sync_out.wrap_jump_risk["p3d_bytes_mutated"])
        non_cross = bool(sync_out.wrap_jump_risk["non_crossing_preserved"])
        if p3d_mut_ctrl != 0:
            raise RuntimeError(f"READ-ONLY VIOLATION (ctrl H5A-3) on {scroll}: {p3d_mut_ctrl}")

        wrap_surfaces = _build_wrap_surfaces_from_sync(sync_out, umb_yx_win)
        t7c_ctrl = scan_thin_shell_ribbon_and_column_periodicity(
            ct_vol, p3d_ctrl, wrap_surfaces, voxel_um=voxel_um, method="H7A-3", device=device,
        )
        if t7c_ctrl.p3d_bytes_mutated != 0 or not t7c_ctrl.p3d_sha256_preserved:
            raise RuntimeError(f"READ-ONLY VIOLATION (ctrl T7-C) on {scroll}!")

        # Keep ctrl zoom extraction ready later -> store top wrap slices after picking best wrap from champ
        # First sample 17-slice ctrl stack on all wraps? Too much RAM; instead run champ NEXT, pick winner wrap, then do exact zoom!
        del p3d_ctrl
        gc.collect()

        # Volume 2: Wave-7B Champion
        p3d_champ = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            p3d_champ.add_crop(org, np.load(tmp_scroll_dir / f"c_{idx_v:03d}_champ3d.npy").astype(np.float32))
        p3d_champ.finalize(free_accumulators=True).freeze()

        t7c_champ = scan_thin_shell_ribbon_and_column_periodicity(
            ct_vol, p3d_champ, wrap_surfaces, voxel_um=voxel_um, method="H7A-3", device=device,
        )
        if t7c_champ.p3d_bytes_mutated != 0 or not t7c_champ.p3d_sha256_preserved:
            raise RuntimeError(f"READ-ONLY VIOLATION (champ T7-C) on {scroll}!")

        # Score real-scroll H7B-4 on each wrap's peak ROI window (17-slice normal stack)
        dx_mm = voxel_um / 1000.0
        nu17 = np.arange(-8.0, 9.0, 1.0, dtype=np.float32)
        h7b4_by_wrap: dict[int, dict[str, Any]] = {}
        best_wrap_id = 0
        best_wrap_key = (-1.0, -1.0)
        best_roi_slice = (0, 128, 0, 128)

        for w in t7c_champ.wraps:
            surf = wrap_surfaces[w.wrap_id]
            pts_w, nrm_w = surf["pts_zyx"], surf["normals_zyx"]
            hz, ws = pts_w.shape[:2]
            win_w = min(ws, max(256, int(round(10.0 / dx_mm))))
            win_h = min(hz, max(256, int(round(5.0 / dx_mm))))
            # Center zoom ROI on peak activity of champion bilateral map
            col_e = np.mean(w.p_thin_bilat_2d, axis=0)
            from scipy import ndimage as ndi
            c_pk = int(np.argmax(ndi.uniform_filter1d(col_e, size=min(ws, win_w))))
            x0 = max(0, min(ws - win_w, c_pk - win_w // 2))
            x1 = min(ws, x0 + win_w)
            y0 = max(0, (hz - win_h) // 2)
            y1 = min(hz, y0 + win_h)

            pts_sub = pts_w[y0:y1, x0:x1]
            nrm_sub = nrm_w[y0:y1, x0:x1]
            d_mid_sub = w.delta_mid_vx[y0:y1, x0:x1]
            d_in_rel = w.delta_inner_vx[y0:y1, x0:x1] - d_mid_sub
            d_out_rel = w.delta_outer_vx[y0:y1, x0:x1] - d_mid_sub
            pts_17 = pts_sub[None] + (d_mid_sub[None] + nu17[:, None, None])[..., None] * nrm_sub[None]
            ct_17 = ct_vol.sample_points_trilinear(pts_17, fill_value=0.0)
            p_17 = p3d_champ.sample_points_trilinear(pts_17, fill_value=0.0)
            valid_sub = ct_17[8] > 2.0
            res_b4 = score_multilamina_normal_stack_ink(
                p_17, ct_17, nu_offsets_vx=nu17, delta_nu_inner_vx=d_in_rel, delta_nu_outer_vx=d_out_rel,
                valid_mask=valid_sub, voxel_um=voxel_um, splat_fwhm_um=68.0, method="H7B-4",
            )
            h7b4_by_wrap[w.wrap_id] = {
                "h7b4_score": round(float(res_b4.h5b4_score), 5),
                "base": round(float(res_b4.base_h5b2_score), 5),
                "blis": round(float(res_b4.blister_dome_penalty), 4),
                "fold": round(float(res_b4.fold_halo_penalty), 4),
                "uni": round(float(res_b4.normal_unimodality_score), 4),
                "fwhm_vx": round(float(res_b4.normal_fwhm_vx), 2),
                "roi_y0y1x0x1": (y0, y1, x0, x1),
            }
            key_w = (float(res_b4.h5b4_score), float(w.bilat_p99))
            if key_w > best_wrap_key:
                best_wrap_key = key_w
                best_wrap_id = w.wrap_id
                best_roi_slice = (y0, y1, x0, x1)

        # Render private multi-wrap contact sheet
        champ_label = promoted_var if promoted_var != "fusion_v2_b20_3reader" else "h7c3_t33_3reader"
        contact_png = args.private_out_dir / f"private_wave7b_ribbon_{scroll}.png"
        _render_private_contact_sheet(
            scroll=scroll, promoted_name=champ_label, voxel_um=voxel_um,
            t7c_ctrl=t7c_ctrl, t7c_champ=t7c_champ, h7b4_scores_champ=h7b4_by_wrap, out_png=contact_png,
        )

        # Full 1.0 vx zoomed candidate plate on best wrap ROI (re-sampling Control + Champion + H7D-3 cleanly!)
        y0, y1, x0, x1 = best_roi_slice
        w_best = t7c_champ.wraps[best_wrap_id]
        wc_best = t7c_ctrl.wraps[best_wrap_id]
        surf_b = wrap_surfaces[best_wrap_id]
        pts_sub = surf_b["pts_zyx"][y0:y1, x0:x1]
        nrm_sub = surf_b["normals_zyx"][y0:y1, x0:x1]
        d_mid_sub = w_best.delta_mid_vx[y0:y1, x0:x1]
        d_in_rel = w_best.delta_inner_vx[y0:y1, x0:x1] - d_mid_sub
        d_out_rel = w_best.delta_outer_vx[y0:y1, x0:x1] - d_mid_sub
        pts_17 = pts_sub[None] + (d_mid_sub[None] + nu17[:, None, None])[..., None] * nrm_sub[None]
        ct_17_z = ct_vol.sample_points_trilinear(pts_17, fill_value=0.0)
        p_champ_17_z = p3d_champ.sample_points_trilinear(pts_17, fill_value=0.0)
        valid_z = ct_17_z[8] > 2.0

        del p3d_champ
        gc.collect()

        # Re-load ctrl volume just for exact zoom H7B-4 parity
        p3d_ctrl2 = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            p3d_ctrl2.add_crop(org, np.load(tmp_scroll_dir / f"c_{idx_v:03d}_ctrl3d.npy").astype(np.float32))
        p3d_ctrl2.finalize(free_accumulators=True).freeze()
        p_ctrl_17_z = p3d_ctrl2.sample_points_trilinear(pts_17, fill_value=0.0)
        res_b4_ctrl = score_multilamina_normal_stack_ink(
            p_ctrl_17_z, ct_17_z, nu_offsets_vx=nu17, delta_nu_inner_vx=d_in_rel, delta_nu_outer_vx=d_out_rel,
            valid_mask=valid_z, voxel_um=voxel_um, splat_fwhm_um=68.0, method="H7B-4",
        )
        del p3d_ctrl2
        gc.collect()

        # Optional H7D-3 DirectVoxel3D bilateral overlay on the exact same zoomed surface
        p_h7d3_bilat_z = None
        h7d3_p99 = 0.0
        if (tmp_scroll_dir / "c_000_h7d3.npy").is_file():
            p3d_d3 = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
            for idx_v, org in enumerate(valid_origins):
                p3d_d3.add_crop(org, np.load(tmp_scroll_dir / f"c_{idx_v:03d}_h7d3.npy").astype(np.float32))
            p3d_d3.finalize(free_accumulators=True).freeze()
            d_tri = np.stack([w_best.delta_inner_vx[y0:y1, x0:x1], d_mid_sub, w_best.delta_outer_vx[y0:y1, x0:x1]], axis=0)
            pts_tri = pts_sub[None] + d_tri[..., None] * nrm_sub[None]
            p_h7d3_bilat_z = np.max(p3d_d3.sample_points_trilinear(pts_tri, fill_value=0.0), axis=0).astype(np.float32)
            h7d3_p99 = float(np.percentile(p_h7d3_bilat_z[valid_z], 99.0)) if np.any(valid_z) else 0.0
            del p3d_d3
            gc.collect()

        p_ctrl_z = wc_best.p_thin_bilat_2d[y0:y1, x0:x1]
        p_champ_z = w_best.p_thin_bilat_2d[y0:y1, x0:x1]
        ct_mid_z = w_best.ct_mid_2d[y0:y1, x0:x1]
        b4_best = h7b4_by_wrap[best_wrap_id]
        zoom_metrics = {
            "wrap_id": int(best_wrap_id),
            "h7b4_champ": float(b4_best["h7b4_score"]),
            "h7b4_champ_base": float(b4_best["base"]),
            "h7b4_champ_blis": float(b4_best["blis"]),
            "h7b4_champ_fold": float(b4_best["fold"]),
            "h7b4_champ_uni": float(b4_best["uni"]),
            "h7b4_champ_fwhm_vx": float(b4_best["fwhm_vx"]),
            "h7b4_ctrl": round(float(res_b4_ctrl.h5b4_score), 5),
            "ctrl_p99": round(float(np.percentile(p_ctrl_z[valid_z], 99.0)) if np.any(valid_z) else 0.0, 4),
            "ctrl_frac05": round(float(np.mean(p_ctrl_z[valid_z] >= 0.5)) if np.any(valid_z) else 0.0, 6),
            "champ_p99": round(float(np.percentile(p_champ_z[valid_z], 99.0)) if np.any(valid_z) else 0.0, 4),
            "champ_frac05": round(float(np.mean(p_champ_z[valid_z] >= 0.5)) if np.any(valid_z) else 0.0, 6),
            "h7d3_p99": round(h7d3_p99, 4),
            "line_periodicity": round(float(w_best.line_periodicity_score), 4),
            "pitch_mm": round(float(w_best.dominant_line_pitch_mm), 3),
            "inter_wrap_continuity": round(float(t7c_champ.inter_wrap_continuity), 4),
            "p3d_bytes_mutated": int(t7c_champ.p3d_bytes_mutated),
        }

        zoom_png = args.private_out_dir / f"private_wave7b_zoom_{scroll}.png"
        _render_private_zoom_8panel(
            scroll=scroll, wrap_id=best_wrap_id, promoted_name=champ_label, voxel_um=voxel_um,
            ct_mid_2d=ct_mid_z, p_ctrl_bilat=p_ctrl_z, p_champ_bilat=p_champ_z, p_h7d3_bilat=p_h7d3_bilat_z,
            ct_stack_17=ct_17_z, p_stack_17=p_champ_17_z, metrics=zoom_metrics, out_png=zoom_png,
        )

        # Clean up temporary per-cube SSD staging directory for this scroll
        del ct_vol, sync_out, wrap_surfaces
        shutil.rmtree(tmp_scroll_dir, ignore_errors=True)
        gc.collect()

        priv_rec = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "private_discovery_only": True,
            "scroll": scroll,
            "voxel_um": voxel_um,
            "crop_extent_um": round(side * voxel_um, 3),
            "all_crops_compliant_le_2p5mm": True,
            "promoted_champion_name": champ_label,
            "n_ribbon_crops": len(valid_origins),
            "arc_length_mm_actual": float(rib_grid["arc_length_mm_actual"]),
            "axial_height_mm": float(rib_grid["axial_height_mm"]),
            "eccentricity_ratio": float(guide["eccentricity_ratio"]),
            "n_synchronized_wraps": len(t7c_champ.wraps),
            "non_crossing_preserved": non_cross,
            "p3d_bytes_mutated_ctrl": int(p3d_mut_ctrl + t7c_ctrl.p3d_bytes_mutated),
            "p3d_bytes_mutated_champ": int(t7c_champ.p3d_bytes_mutated),
            "mean_stage1_sec_per_cube": mean_s1_spc,
            "t7c_ctrl_column_scout_score": float(t7c_ctrl.column_scout_score),
            "t7c_ctrl_inter_wrap_continuity": float(t7c_ctrl.inter_wrap_continuity),
            "t7c_ctrl_max_bilat_p99": max((w.bilat_p99 for w in t7c_ctrl.wraps), default=0.0),
            "t7c_ctrl_max_bilat_frac05": max((w.bilat_frac_ge_05 for w in t7c_ctrl.wraps), default=0.0),
            "t7c_champ_column_scout_score": float(t7c_champ.column_scout_score),
            "t7c_champ_inter_wrap_continuity": float(t7c_champ.inter_wrap_continuity),
            "t7c_champ_max_bilat_p99": max((w.bilat_p99 for w in t7c_champ.wraps), default=0.0),
            "t7c_champ_max_bilat_frac05": max((w.bilat_frac_ge_05 for w in t7c_champ.wraps), default=0.0),
            "t7c_mean_proj_sec_per_wrap": float(t7c_champ.mean_projection_sec_per_wrap),
            "top_zoom_metrics": zoom_metrics,
            "total_scroll_min": (time.perf_counter() - t_scroll) / 60.0,
        }
        (args.private_out_dir / f"private_wave7b_summary_{scroll}.json").write_text(
            json.dumps(priv_rec, indent=2) + "\n", encoding="utf-8",
        )
        public_scrolls[scroll] = sanitize_public_scroll_record(priv_rec)
        print(
            f"[w7b-scout] {scroll} COMPLETE in {priv_rec['total_scroll_min']:.2f} min | "
            f"Zoom W{best_wrap_id}: H7B-4 champ={zoom_metrics['h7b4_champ']:.5f} vs ctrl={zoom_metrics['h7b4_ctrl']:.5f} | "
            f"p99={zoom_metrics['champ_p99']:.3f} | f>=0.5={zoom_metrics['champ_frac05']:.5f} | p3d_mut=0 B",
            flush=True,
        )

    pub_doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "gpu_name": gpu_name,
        "promoted_champion_name": promoted_var,
        "arc_mm_target": arc_mm,
        "n_z_steps": n_z_steps,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "scrolls": public_scrolls,
    }
    args.public_out_json.write_text(json.dumps(pub_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[w7b-scout] Public coordinate-free report -> {args.public_out_json}", flush=True)

    # Upload private plates & public aggregate strictly to private HF repo
    if args.upload_hf_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ.get("HF_TOKEN"))
            info = api.repo_info(repo_id=str(args.upload_hf_repo), repo_type="model")
            assert info.private is True, f"REFUSING UPLOAD: {args.upload_hf_repo} is NOT private!"
            api.upload_folder(
                repo_id=str(args.upload_hf_repo),
                repo_type="model",
                folder_path=str(args.private_out_dir),
                path_in_repo="phase4_private_ribbons/wave7b",
                ignore_patterns=["_tmp_*", "_tmp_*/**"],
                commit_message="Phase 4 Wave 7B private T7-C bilateral ribbons & 1.0 vx candidate zooms",
            )
            api.upload_file(
                path_or_fileobj=str(args.public_out_json),
                path_in_repo="phase4_wave7b/p4_wave7b_unread_scout_public.json",
                repo_id=str(args.upload_hf_repo),
                repo_type="model",
                commit_message="Phase 4 Wave 7B coordinate-free unread scout summary",
            )
            print(f"[w7b-scout] Uploaded private plates + public JSON -> private {args.upload_hf_repo}", flush=True)
        except Exception as exc:
            print(f"[w7b-scout] WARNING: HF upload skipped/failed ({exc})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
