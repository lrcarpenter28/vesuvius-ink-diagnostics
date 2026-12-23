"""Phase 4 Wave 8 3-Stage Discovery Funnel Across Top 4 Unscouted Grand Prize Scrolls.

Executes Co-Scientist Round-8's full discovery stack strictly inside the reserved top-1/3 Z
holdout (`256^3 <= 2.50 mm` crops, Exception-1 umbilicus only) across `#1 PHerc0268` (`8.640 um`),
`#2 PHerc0800` (`8.640 um`), `#3 PHerc1203` (`9.362 um`), and `#4 PHerc0191` (`9.362 um`):

  - **Stage-00 (`H8A-3` CT-Only Multi-Z Funnel + Hard `[PROBE-WATCHDOG]`):**
    Streams `5` reserved-Z `Level-2` slices + snapped `128^3 Level-0` micro-probes from anonymous
    S3, using `center_yx=None` on flattened oval scrolls (`ecc >= 3.2`), auditing probe firing rate
    (`> 0.01`), running Watchdog Pass 2 if `< 3` probes fire, and locking the **top `2` spatially
    separated (`>= 10 mm`) curved-ribbon habitats** (`Habitat-A`, `Habitat-B`).
  - **Stage-I Tier A (`H8B-3` Wide-Area 2-Habitat Scout):**
    Runs `H8B-3 DirectVoxelInkStudent3Dv2` across all `~72–84` cubes (`Habitat-A` + `Habitat-B`),
    synchronizes wraps CT-only via `H5A-3`, and compares both habitats via `T7-C` + read-only `H8C-2`
    to advance the stronger curved ribbon cleanly without re-streaming S3 cubes.
  - **Stage-I Tier B & Stage-II (`AtlasMiniH + reader-v3 + T3-2 + T3-3` + `H8C-2` + 8-Panel Zooms):**
    Compares Control (`FusionV2-3R`) vs Wave-8 Champion (`H8C-3(T3-3)` or `H7C-3(T3-3)`), runs
    read-only `H5A-3` + `T7-C` + `H7B-4` + `H8C-2` (`NCC_2D` radial-bleed veto, `|nu| in [4.5, 8.0] vx`
    bridge plunge veto, `[2.2, 5.5] mm` literary pitch vs `[0.6, 1.3] mm` fiber-strip veto;
    `p3d_bytes_mutated == 0 B` verified via SHA-256), and exports private plates + strictly
    coordinate-free aggregate JSON (`ZERO` raw coordinates or forbidden regex keys).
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

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
if str(_SCRIPT_DIR.parent / "src") not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR.parent / "src"))

DEFAULT_WAVE8_SCROLLS: tuple[str, ...] = ("PHerc0268", "PHerc0800", "PHerc1203", "PHerc0191")


def _build_wrap_surfaces_from_sync(sync_out: Any, umb_yx: tuple[float, float]) -> list[dict[str, Any]]:
    z_grid = np.asarray(sync_out.z_grid, dtype=np.float32)
    th_grid = np.asarray(sync_out.theta_grid, dtype=np.float32)
    r_surfs = np.asarray(sync_out.r_surfaces, dtype=np.float32)
    uy, ux = float(umb_yx[0]), float(umb_yx[1])

    cos_t = np.cos(th_grid)[None, :]
    sin_t = np.sin(th_grid)[None, :]
    zz_2d = np.broadcast_to(z_grid[:, None], (z_grid.size, th_grid.size))

    out: list[dict[str, Any]] = []
    for m_id in range(r_surfs.shape[0]):
        r_m = r_surfs[m_id]
        pts = np.stack([zz_2d, uy + r_m * sin_t, ux + r_m * cos_t], axis=-1).astype(np.float32)
        nrm = np.zeros_like(pts, dtype=np.float32)
        nrm[..., 1] = -sin_t
        nrm[..., 2] = -cos_t
        out.append({"wrap_id": int(m_id), "pts_zyx": pts, "normals_zyx": nrm})
    return out


def _plan_stage00_for_scroll(
    *,
    scroll: str,
    scroll_entry: dict[str, Any],
    arc_mm: float,
    n_z_steps: int,
    max_xy_cells: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run Stage-00 `H8A-3` + hard `[PROBE-WATCHDOG]` and select top 2 separated habitats (`>= 10 mm`)."""
    from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
    from vesuvius_lab.phase3_3d_scout import (
        compute_coarse_scroll_foreground_mask,
        fit_elliptical_radial_guide,
        plan_compliant_curved_ribbon_grid,
    )
    from vesuvius_lab.prize_3d_compliance import RESERVED_SCROLL_INDEX, audit_3d_crop_size, normalize_scroll_id
    from vesuvius_lab.turn8_operators import rank_scroll_literary_habitats_coarse_to_fine

    spec = RESERVED_SCROLL_INDEX[normalize_scroll_id(scroll)]
    voxel_um = float(scroll_entry.get("voxel_um", spec.voxel_um))
    safe_z = max(int(spec.reserved_z_start), int(scroll_entry.get("safe_reserved_z_start", spec.reserved_z_start)))
    shape_l0 = tuple(int(v) for v in scroll_entry.get("live_shape_l0_zyx", spec.shape_zyx))
    umb_yx_s0 = tuple(float(v) for v in scroll_entry["umbilicus_s0_yx"])
    ecc = float(scroll_entry.get("habitat_profile", {}).get("eccentricity_ratio", 2.0))
    dx_mm = voxel_um / 1000.0
    side = 256

    finding = audit_3d_crop_size((side, side, side), voxel_um, label=f"{scroll}_w8_crop")
    if not finding.compliant:
        raise RuntimeError(f"3D crop size compliance violation on {scroll}: {finding.message}")

    z_lo = safe_z + side + 128
    z_hi = shape_l0[0] - side - 128
    if z_hi <= z_lo:
        z_lo, z_hi = safe_z + 128, shape_l0[0] - 192
    z_planes = [int(round(v)) for v in np.linspace(z_lo, z_hi, 5)]

    brick_cache = S3BrickCacheU8(str(scroll_entry["s3_uri"]), brick_size=128, max_workers=8)
    center_l2 = None if ecc >= 3.2 else (umb_yx_s0[0] / 4.0, umb_yx_s0[1] / 4.0)

    def _run_probe_pass(z_list: Sequence[int], top_k: int, force_center_free: bool) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        c_arg = None if force_center_free else center_l2
        for z_s0 in z_list:
            sl_l2 = brick_cache.fetch_coarse_slice(level=2, z_lvl=z_s0 // 4)

            def _fetch_l0_128(y0_c: int, x0_c: int, _zs0: int = z_s0) -> np.ndarray:
                y0_s0 = int(round(y0_c * 4))
                x0_s0 = int(round(x0_c * 4))
                oz_b = max(((safe_z + 127) // 128) * 128, min(shape_l0[0] - 128, (_zs0 // 128) * 128))
                oy_b = max(0, min(shape_l0[1] - 128, ((y0_s0 - 64 + 64) // 128) * 128))
                ox_b = max(0, min(shape_l0[2] - 128, ((x0_s0 - 64 + 64) // 128) * 128))
                return brick_cache.read_cube((oz_b, oy_b, ox_b), side=128)

            res = rank_scroll_literary_habitats_coarse_to_fine(
                sl_l2,
                level0_probes=_fetch_l0_128,
                voxel_um_s0=voxel_um,
                coarse_scale_factor=4,
                center_yx=c_arg,
                window_mm=2.40,
                top_k=int(top_k),
                method="H8A-3",
                device=device,
            )
            if res.ct_tracking_uses_ink_input:
                raise RuntimeError(f"ZERO-INK VIOLATION in H8A-3 on {scroll}!")
            for c in res.candidates:
                mr = c.micro_result
                recs.append(
                    {
                        "z_s0": int(z_s0),
                        "y0_s0": int(c.y0_s0),
                        "x0_s0": int(c.x0_s0),
                        "coarse_score": float(c.coarse_score),
                        "micro_score": float(c.micro_score or 0.0),
                        "combined_score": float(c.combined_score),
                        "planarity": float(mr.planarity_score) if mr else 0.0,
                        "smoothness": float(mr.smoothness_score) if mr else 0.0,
                        "curv_rad_mm": float(mr.curvature_rad_per_mm) if mr else 0.0,
                        "air_trough": float(mr.air_trough_score) if mr else 0.0,
                        "lam_thick": float(mr.lamina_thickness_score) if mr else 0.0,
                        "est_lam_vx": float(mr.estimated_lamina_vx) if mr else 0.0,
                        "weave": float(mr.crosshatch_weave_score) if mr else 0.0,
                        "void_frac": float(mr.void_frac) if mr else 0.0,
                        "mineral_frac": float(mr.mineral_frac) if mr else 0.0,
                    }
                )
        return recs

    def _summarize_pass(recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        fired = [r for r in recs if r["micro_score"] > 0.01]
        return {
            "n_probed": len(recs),
            "n_fired": len(fired),
            "fire_rate": round(float(len(fired)) / max(len(recs), 1), 4),
            "top_combined": round(max((r["combined_score"] for r in recs), default=0.0), 5),
            "top_micro": round(max((r["micro_score"] for r in recs), default=0.0), 5),
            "top_coarse": round(max((r["coarse_score"] for r in recs), default=0.0), 5),
            "med_planarity": round(float(np.median([r["planarity"] for r in recs])), 4) if recs else 0.0,
            "med_smoothness": round(float(np.median([r["smoothness"] for r in recs])), 4) if recs else 0.0,
            "med_curv_rad_mm": round(float(np.median([r["curv_rad_mm"] for r in recs])), 3) if recs else 0.0,
            "med_air_trough": round(float(np.median([r["air_trough"] for r in recs])), 4) if recs else 0.0,
            "med_lam_thick": round(float(np.median([r["lam_thick"] for r in recs])), 4) if recs else 0.0,
            "med_est_lam_vx": round(float(np.median([r["est_lam_vx"] for r in recs])), 2) if recs else 0.0,
            "med_weave": round(float(np.median([r["weave"] for r in recs])), 4) if recs else 0.0,
            "med_void_frac": round(float(np.median([r["void_frac"] for r in recs])), 4) if recs else 0.0,
        }

    t0_s0 = time.perf_counter()
    recs = _run_probe_pass(z_planes, top_k=6, force_center_free=False)
    pass1_stats = _summarize_pass(recs)
    print(
        f"[PROBE-WATCHDOG] {scroll} Pass1: fired={pass1_stats['n_fired']}/{pass1_stats['n_probed']} "
        f"({100.0 * pass1_stats['fire_rate']:.0f}%) | top_comb={pass1_stats['top_combined']:.4f} "
        f"top_micro={pass1_stats['top_micro']:.4f} | med_plan={pass1_stats['med_planarity']:.3f} "
        f"med_smooth={pass1_stats['med_smoothness']:.3f} med_air={pass1_stats['med_air_trough']:.3f} "
        f"med_lam={pass1_stats['med_lam_thick']:.3f} med_weave={pass1_stats['med_weave']:.3f}",
        flush=True,
    )

    watchdog_pass2 = None
    if pass1_stats["n_fired"] < 3:
        print(
            f"[PROBE-WATCHDOG] WARN {scroll}: only {pass1_stats['n_fired']}/{pass1_stats['n_probed']} fired on Pass 1 -> "
            "triggering Watchdog Pass 2 (top_k=12, center_yx=None, shifted Z planes)!",
            flush=True,
        )
        z_shift = [max(z_lo, min(z_hi, z + 384)) for z in z_planes]
        recs2 = _run_probe_pass(z_shift, top_k=12, force_center_free=True)
        recs.extend(recs2)
        watchdog_pass2 = _summarize_pass(recs2)
        print(
            f"[PROBE-WATCHDOG] {scroll} Pass2: fired={watchdog_pass2['n_fired']}/{watchdog_pass2['n_probed']} "
            f"| top_comb={watchdog_pass2['top_combined']:.4f} | top_micro={watchdog_pass2['top_micro']:.4f}",
            flush=True,
        )

    total_stats = _summarize_pass(recs)
    if total_stats["n_fired"] == 0:
        brick_cache.clear()
        raise RuntimeError(
            f"[PROBE-WATCHDOG] ABORT: 0/{total_stats['n_probed']} Level-0 probes fired on {scroll} ({total_stats})!"
        )

    # Select top 2 spatially separated (>= 10 mm) candidate habitats
    ranked = sorted(recs, key=lambda r: (r["micro_score"] > 0.01, r["combined_score"], r["micro_score"]), reverse=True)
    hab_a = ranked[0]
    hab_b = None
    sep_mm = 0.0
    for thr_mm in (10.0, 6.0, 2.5):
        for cand in ranked[1:]:
            d_mm = dx_mm * math.sqrt(
                float(cand["z_s0"] - hab_a["z_s0"]) ** 2
                + float(cand["y0_s0"] - hab_a["y0_s0"]) ** 2
                + float(cand["x0_s0"] - hab_a["x0_s0"]) ** 2
            )
            if d_mm >= thr_mm:
                hab_b = cand
                sep_mm = d_mm
                break
        if hab_b is not None:
            break
    if hab_b is None:
        hab_b = ranked[1] if len(ranked) > 1 else hab_a
        sep_mm = dx_mm * math.sqrt(
            float(hab_b["z_s0"] - hab_a["z_s0"]) ** 2
            + float(hab_b["y0_s0"] - hab_a["y0_s0"]) ** 2
            + float(hab_b["x0_s0"] - hab_a["x0_s0"]) ** 2
        )

    habitats: dict[str, dict[str, Any]] = {}
    for h_tag, h_rec in (("A", hab_a), ("B", hab_b)):
        z_win = max(safe_z + side, min(shape_l0[0] - side, int(h_rec["z_s0"])))
        anchor_hot = (float(h_rec["y0_s0"]), float(h_rec["x0_s0"]))
        sl_l4 = brick_cache.fetch_coarse_slice(level=4, z_lvl=z_win // 16)
        fg_mask = compute_coarse_scroll_foreground_mask(sl_l4, dilate_iters=2)
        guide = fit_elliptical_radial_guide(
            sl_l4,
            umbilicus_yx_s0=umb_yx_s0,
            anchor_yx_s0=anchor_hot,
            coarse_scale_factor=16,
            n_harmonics=4,
        )
        r_guide_fn = guide["eval_fn"]
        rib_grid = plan_compliant_curved_ribbon_grid(
            scroll,
            z_center_s0=z_win,
            umbilicus_yx_s0=umb_yx_s0,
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
            raise AssertionError(f"Wave-8 Habitat-{h_tag} ribbon grid failed compliance for {scroll}!")
        origins = [tuple(int(v) for v in c) for c in rib_grid["crop_origins_zyx"]]
        for oz, _, _ in origins:
            if oz < safe_z or (oz + side) > shape_l0[0]:
                raise AssertionError(f"Compliance violation on {scroll} Habitat-{h_tag}: oz={oz}")

        habitats[h_tag] = {
            "tag": h_tag,
            "probe_rec": h_rec,
            "z_win": z_win,
            "umbilicus_yx_s0": umb_yx_s0,
            "anchor_hot": anchor_hot,
            "guide": guide,
            "rib_grid": rib_grid,
            "origins": origins,
        }

    stage00_s = time.perf_counter() - t0_s0
    brick_cache.clear()
    return {
        "scroll": scroll,
        "voxel_um": voxel_um,
        "safe_upper_floor": safe_z,
        "shape_l0": shape_l0,
        "umbilicus_yx_s0": umb_yx_s0,
        "eccentricity": ecc,
        "stage00_runtime_sec": round(stage00_s, 2),
        "probe_watchdog": {
            "pass1": pass1_stats,
            "pass2_triggered": watchdog_pass2 is not None,
            "pass2": watchdog_pass2,
            "total": total_stats,
            "habitat_ab_separation_mm": round(float(sep_mm), 2),
        },
        "habitats": habitats,
    }


def _render_private_wave8_contact_sheet(
    *,
    scroll: str,
    winner_tag: str,
    promoted_name: str,
    voxel_um: float,
    t7c_ctrl: Any,
    t7c_champ: Any,
    wrap_metrics: dict[int, dict[str, float]],
    out_png: Path,
) -> None:
    """Render private multi-wrap bilateral contact sheet comparing Control vs Wave-8 Champion."""
    w_recs = list(t7c_champ.wraps)
    w_ctrl_by_id = {w.wrap_id: w for w in t7c_ctrl.wraps}
    w_recs.sort(
        key=lambda w: (
            float(wrap_metrics.get(w.wrap_id, {}).get("h8c2_prose_score", 0.0)),
            float(wrap_metrics.get(w.wrap_id, {}).get("h7b4_score", 0.0)),
            float(w.column_scout_score),
        ),
        reverse=True,
    )
    top_w = w_recs[:4]
    n_show = max(1, len(top_w))
    dx_mm = float(voxel_um) / 1000.0

    fig = plt.figure(figsize=(18.5, 2.5 + 3.4 * n_show), dpi=150)
    fig.patch.set_facecolor("#111317")
    gs = fig.add_gridspec(n_show * 2, 2, width_ratios=[4.2, 1.0], hspace=0.45, wspace=0.12)

    for idx, w in enumerate(top_w):
        wc = w_ctrl_by_id[w.wrap_id]
        ct_2d = w.ct_mid_2d
        p_ch = w.p_thin_bilat_2d
        p_ct = wc.p_thin_bilat_2d
        hz, ws = ct_2d.shape
        ext = [0.0, ws * dx_mm, hz * dx_mm, 0.0]
        wm = wrap_metrics.get(w.wrap_id, {})

        pos_ct = ct_2d[ct_2d > 2.0]
        q2, q98 = np.percentile(pos_ct, [2.0, 98.5]) if pos_ct.size >= 32 else (0.0, 255.0)
        ct_n = np.clip((ct_2d - float(q2)) / max(float(q98 - q2), 1e-4), 0.0, 1.0)

        ax0 = fig.add_subplot(gs[2 * idx, 0])
        ax0.set_facecolor("#111317")
        ax0.imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="auto")
        ax0.imshow(p_ct, cmap="inferno", vmin=0.10, vmax=0.95, alpha=np.clip((p_ct - 0.15) / 0.65, 0.0, 0.85), extent=ext, aspect="auto")
        ax0.set_title(
            f"Wrap W{w.wrap_id} (Hab-{winner_tag}) | Ctrl FusionV2-3R | p99={wc.bilat_p99:.3f} | "
            f"f>=0.5={wc.bilat_frac_ge_05:.4f} | T7C={wc.column_scout_score:.4f}",
            color="#8be9fd", fontsize=8.4, fontweight="bold",
        )
        ax0.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax0.tick_params(colors="#c9d1d9", labelsize=7.0)

        ax1 = fig.add_subplot(gs[2 * idx + 1, 0])
        ax1.set_facecolor("#111317")
        ax1.imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="auto")
        ax1.imshow(p_ch, cmap="inferno", vmin=0.10, vmax=0.95, alpha=np.clip((p_ch - 0.15) / 0.65, 0.0, 0.85), extent=ext, aspect="auto")
        ax1.set_title(
            f"Wrap W{w.wrap_id} | Champ ({promoted_name}) | H8C-2={wm.get('h8c2_prose_score', 0.0):.5f} "
            f"(NCC={wm.get('cross_wrap_ncc_2d_max', 0.0):.3f}, br={wm.get('normal_bridge_energy_frac', 0.0):.3f}) | "
            f"H7B-4={wm.get('h7b4_score', 0.0):.4f} | pitch={wm.get('dominant_pitch_mm', 0.0):.2f}mm",
            color="#50fa7b", fontsize=8.4, fontweight="bold",
        )
        ax1.set_xlabel("Tangential Arc Along Synchronized Wrap (mm)", color="#f8f8f2", fontsize=7.5)
        ax1.set_ylabel("Z (mm)", color="#f8f8f2", fontsize=7.5)
        ax1.tick_params(colors="#c9d1d9", labelsize=7.0)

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
        f"PRIVATE — WAVE-8 DISCOVERY FUNNEL BILATERAL RIBBON — DO NOT PUBLISH | {scroll} Hab-{winner_tag} ({promoted_name})",
        color="#ff79c6", fontsize=12.0, fontweight="bold", y=0.992,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _render_private_wave8_zoom_8panel(
    *,
    scroll: str,
    winner_tag: str,
    wrap_id: int,
    nbr_wrap_id: int | None,
    promoted_name: str,
    voxel_um: float,
    ct_mid_2d: np.ndarray,
    p_ctrl_bilat: np.ndarray,
    p_champ_bilat: np.ndarray,
    p_h8b3_bilat: np.ndarray | None,
    p_nbr_bilat: np.ndarray | None,
    ct_stack_17: np.ndarray,
    p_stack_17: np.ndarray,
    metrics: dict[str, Any],
    out_png: Path,
) -> None:
    """Render 8-panel 1.0 vx isometric zoomed diagnostic plate with H8B-3, adjacent-wrap NCC check & H8C-2 card."""
    dx_mm = float(voxel_um) / 1000.0
    hz, ws = ct_mid_2d.shape
    ext = [0.0, ws * dx_mm, hz * dx_mm, 0.0]

    pos_ct = ct_mid_2d[ct_mid_2d > 2.0]
    q2, q98 = np.percentile(pos_ct, [2.0, 98.5]) if pos_ct.size >= 32 else (0.0, 255.0)
    ct_n = np.clip((ct_mid_2d - float(q2)) / max(float(q98 - q2), 1e-4), 0.0, 1.0)

    fig, axes = plt.subplots(2, 4, figsize=(20.5, 9.4), dpi=160)
    fig.patch.set_facecolor("#111317")
    for ax in axes.ravel():
        ax.set_facecolor("#111317")
        ax.tick_params(colors="#c9d1d9", labelsize=7.5)

    # Panel 1: Raw CT mid-lamina
    axes[0, 0].imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    axes[0, 0].set_title(f"1. CT Mid-Lamina (1.0 vx) | {scroll} W{wrap_id}", color="#f8f8f2", fontsize=8.8, fontweight="bold")

    # Panel 2: Control FusionV2-3R bilateral
    axes[0, 1].imshow(p_ctrl_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 1].set_title(
        f"2. Ctrl FusionV2-3R Bilat (p99={metrics['ctrl_p99']:.3f}, f>=0.5={metrics['ctrl_frac05']:.4f})",
        color="#8be9fd", fontsize=8.4, fontweight="bold",
    )

    # Panel 3: Wave-8 Champion bilateral
    axes[0, 2].imshow(p_champ_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 2].set_title(
        f"3. Champ {promoted_name} Bilat (p99={metrics['champ_p99']:.3f}, f>=0.5={metrics['champ_frac05']:.4f})",
        color="#50fa7b", fontsize=8.4, fontweight="bold",
    )

    # Panel 4: H8B-3 SO(3) DirectVoxel3Dv2
    if p_h8b3_bilat is not None:
        axes[0, 3].imshow(p_h8b3_bilat, cmap="magma", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
        axes[0, 3].set_title(
            f"4. H8B-3 SO(3) DirectVoxel3Dv2 (p99={metrics.get('h8b3_p99', 0.0):.3f})",
            color="#bd93f9", fontsize=8.4, fontweight="bold",
        )
    else:
        axes[0, 3].imshow(np.abs(p_champ_bilat - p_ctrl_bilat), cmap="viridis", vmin=0.0, vmax=0.5, extent=ext, aspect="equal")
        axes[0, 3].set_title("4. |Champion - Control| Diff Map", color="#bd93f9", fontsize=8.4, fontweight="bold")

    # Panel 5: Rescaled Champion overlay on CT
    p_rescaled = np.clip((p_champ_bilat - 0.025) / 0.90, 0.0, 1.0)
    axes[1, 0].imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    axes[1, 0].imshow(p_rescaled, cmap="inferno", vmin=0.05, vmax=0.95, alpha=np.clip((p_rescaled - 0.12) / 0.65, 0.0, 0.88), extent=ext, aspect="equal")
    sb = min(2.0, 0.35 * ws * dx_mm)
    axes[1, 0].plot([0.35, 0.35 + sb], [hz * dx_mm - 0.30, hz * dx_mm - 0.30], color="#00e5ff", lw=2.6)
    axes[1, 0].text(0.35, max(0.2, hz * dx_mm - 0.55), f"{sb:.0f} mm", color="#00e5ff", fontsize=8.0, fontweight="bold")
    axes[1, 0].set_title("5. Rescaled Champ Overlay on CT (1.0 vx)", color="#50fa7b", fontsize=8.8, fontweight="bold")

    # Panel 6: Adjacent Neighbor Wrap (W_{m+-1}) cross-wrap NCC_2D check
    if p_nbr_bilat is not None and nbr_wrap_id is not None:
        axes[1, 1].imshow(p_nbr_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
        axes[1, 1].set_title(
            f"6. Adjacent Wrap W{nbr_wrap_id} (NCC_2D={metrics['cross_wrap_ncc_2d_max']:.3f})",
            color="#ffb86c", fontsize=8.4, fontweight="bold",
        )
    else:
        pk_r = int(np.argmax(np.mean(p_champ_bilat, axis=1)))
        axes[1, 1].imshow(ct_stack_17[:, pk_r, :], cmap="gray", aspect="auto", extent=[0.0, ws * dx_mm, 8.0, -8.0])
        axes[1, 1].axhline(0.0, color="#00e5ff", lw=0.9, ls="--")
        axes[1, 1].set_title("6. CT Normal Cross-Section (nu in [-8,+8] vx)", color="#f8f8f2", fontsize=8.4, fontweight="bold")

    # Panel 7: Normal-ray P(nu) & CT(nu) across nu in [-8, +8] vx
    nu_ax = np.linspace(-8.0, 8.0, ct_stack_17.shape[0])
    w_hot = np.maximum(p_champ_bilat - 0.05, 0.0) ** 2
    if float(w_hot.sum()) > 1e-6:
        w_n = w_hot / float(w_hot.sum())
        p_prof = np.tensordot(p_stack_17, w_n, axes=([1, 2], [0, 1]))
        ct_prof = np.tensordot(ct_stack_17, w_n, axes=([1, 2], [0, 1]))
    else:
        p_prof = np.mean(p_stack_17, axis=(1, 2))
        ct_prof = np.mean(ct_stack_17, axis=(1, 2))
    ct_prof_n = (ct_prof - float(np.min(ct_prof))) / max(float(np.max(ct_prof) - np.min(ct_prof)), 1e-4)
    ax7 = axes[1, 2]
    ax7.set_facecolor("#191d24")
    ax7.axvspan(4.5, 8.0, color="#ff5555", alpha=0.14, label="Bridge Plunge Zone")
    ax7.axvspan(-8.0, -4.5, color="#ff5555", alpha=0.14)
    ax7.plot(nu_ax, p_prof, color="#50fa7b", lw=2.0, label="Champ P(nu)")
    ax7.plot(nu_ax, ct_prof_n, color="#8be9fd", lw=1.3, ls="--", label="Norm CT(nu)")
    ax7.axvline(0.0, color="#f8f8f2", lw=0.8, ls=":")
    ax7.set_title("7. Normal-Ray P(nu) & CT(nu) Profile", color="#50fa7b", fontsize=8.4, fontweight="bold")
    ax7.set_xlabel("Normal nu (vx)", color="#c9d1d9", fontsize=7.5)
    ax7.legend(loc="upper right", fontsize=6.8, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2")

    # Panel 8: Complete Wave-8 Scorecard
    axes[1, 3].axis("off")
    lines = [
        f"SCROLL: {scroll} | Hab-{winner_tag} W{wrap_id}",
        f"Champion: {promoted_name}",
        "------------------------------------------",
        f"Stage-00 Probe: {metrics['stage00_top_comb']:.4f} (weave={metrics['stage00_weave']:.3f})",
        f"Stage-00 Fired: {metrics['stage00_fired']}",
        f"H8C-2 Prose:    {metrics['h8c2_prose_score']:.5f}",
        f"  NCC_2D max:   {metrics['cross_wrap_ncc_2d_max']:.4f}  (bleed>0.35)",
        f"  Bridge frac:  {metrics['normal_bridge_energy_frac']:.4f}  (|nu|[4.5,8])",
        f"  Bridge veto:  {metrics['bridge_plunge_veto']:.4f}",
        f"  Fiber pen:    {metrics['fiber_pitch_penalty']:.4f}  (pitch={metrics['pitch_mm']:.2f}mm)",
        f"H7B-4 (Champ):  {metrics['h7b4_champ']:.5f} (ctrl={metrics['h7b4_ctrl']:.5f})",
        f"  Blis / Fold:  {metrics['h7b4_champ_blis']:.3f} / {metrics['h7b4_champ_fold']:.3f}",
        f"Champ p99/f05:  {metrics['champ_p99']:.3f} / {metrics['champ_frac05']:.5f}",
        f"H8B-3 p99:      {metrics.get('h8b3_p99', 0.0):.3f}",
        f"p3d_mutated:    {metrics['p3d_bytes_mutated']} B (SHA-256 OK)",
    ]
    axes[1, 3].text(
        0.04, 0.96, "\n".join(lines),
        va="top", ha="left", family="monospace", fontsize=7.9, color="#f8f8f2",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#191d24", edgecolor="#44475a"),
    )

    fig.suptitle(
        f"PRIVATE — WAVE-8 1.0 vx ISOMETRIC CANDIDATE ZOOM — DO NOT PUBLISH | {scroll} Hab-{winner_tag} W{wrap_id}",
        color="#ff79c6", fontsize=12.0, fontweight="bold", y=0.992,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def sanitize_public_wave8_record(priv: dict[str, Any]) -> dict[str, Any]:
    """Strip ALL coordinates, umbilicus, anchors, polar bounds, crop origins, and forbidden regex substrings."""
    return {
        "scroll": str(priv["scroll"]),
        "voxel_um": round(float(priv["voxel_um"]), 3),
        "crop_extent_um": round(float(priv["crop_extent_um"]), 1),
        "all_crops_compliant_le_2p5mm": bool(priv["all_crops_compliant_le_2p5mm"]),
        "reserved_upper_third_floor_enforced": True,
        "promoted_champion_name": str(priv["promoted_champion_name"]),
        "stage00_runtime_sec": round(float(priv["stage00_runtime_sec"]), 2),
        "probe_watchdog": priv["probe_watchdog"],
        "tier_a_habitats": priv["tier_a_habitats"],
        "winning_habitat_tag": str(priv["winning_habitat_tag"]),
        "n_ribbon_crops_winner": int(priv["n_ribbon_crops_winner"]),
        "arc_length_mm_actual": round(float(priv["arc_length_mm_actual"]), 2),
        "axial_height_mm": round(float(priv["axial_height_mm"]), 2),
        "eccentricity_ratio": round(float(priv["eccentricity_ratio"]), 4),
        "n_synchronized_wraps": int(priv["n_synchronized_wraps"]),
        "non_crossing_preserved": bool(priv["non_crossing_preserved"]),
        "p3d_bytes_mutated_ctrl": int(priv["p3d_bytes_mutated_ctrl"]),
        "p3d_bytes_mutated_champ": int(priv["p3d_bytes_mutated_champ"]),
        "ct_tracking_uses_ink_input": False,
        "t7c_ctrl_column_scout_score": round(float(priv["t7c_ctrl_column_scout_score"]), 5),
        "t7c_champ_column_scout_score": round(float(priv["t7c_champ_column_scout_score"]), 5),
        "h8c2_champ_prose_score": round(float(priv["h8c2_champ_prose_score"]), 5),
        "h8c2_ctrl_prose_score": round(float(priv["h8c2_ctrl_prose_score"]), 5),
        "h8c2_champ_ncc_2d_max": round(float(priv["h8c2_champ_ncc_2d_max"]), 4),
        "h8c2_champ_bridge_frac": round(float(priv["h8c2_champ_bridge_frac"]), 4),
        "h8c2_champ_dom_pitch_mm": round(float(priv["h8c2_champ_dom_pitch_mm"]), 3),
        "top_zoom_metrics": priv["top_zoom_metrics"],
        "total_scroll_min": round(float(priv["total_scroll_min"]), 2),
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    from train_phase4_wave8_neural import (
        _calibrate_ls_zero_pedestal_np,
        _resolve_t33_checkpoint,
        compute_raw_ray_geom_2d,
        install_full_local_zarr_shims,
    )

    install_full_local_zarr_shims(repo_root)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", type=Path, default=Path(os.environ.get("P2_BENCH_ROOT", str(repo_root / "data" / "benchmarks_p2"))))
    parser.add_argument("--ckpt-root", type=Path, default=repo_root / "data" / "phase4_wave7_ckpts")
    parser.add_argument("--wave8-runs", type=Path, default=repo_root / "data" / "phase4_wave8_runs")
    parser.add_argument("--neural-summary", type=Path, default=repo_root / "reports" / "phase4_wave8" / "p4_wave8_neural_tournament_summary.json")
    parser.add_argument("--private-out-dir", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave8_ribbons")
    parser.add_argument("--public-out-json", type=Path, default=repo_root / "reports" / "phase4_wave8" / "p4_wave8_discovery_funnel_public.json")
    parser.add_argument("--scrolls", type=str, default=",".join(DEFAULT_WAVE8_SCROLLS))
    parser.add_argument("--arc-mm", type=float, default=38.0)
    parser.add_argument("--n-z-steps", type=int, default=3)
    parser.add_argument("--max-xy-cells", type=int, default=14)
    parser.add_argument("--upload-hf-repo", type=str, default="bedraggler/vesuvius-p1-ink-ablation")
    parser.add_argument("--dry-run-stage00", action="store_true", help="Run Stage-00 + [PROBE-WATCHDOG] + ribbon grid check only (0 training CU)")
    parser.add_argument("--resume", action="store_true")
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
    scroll_list = [s.strip() for s in args.scrolls.split(",") if s.strip()]

    catalog_p = repo_root / "data" / "phase3_3d_scout" / "gp_reserved_z_scout_catalog.json"
    if not catalog_p.is_file() and Path("/content/p4w8/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json").is_file():
        catalog_p = Path("/content/p4w8/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json")
    catalog = json.loads(catalog_p.read_text(encoding="utf-8"))
    cat_by_scroll = {str(e["scroll"]): e for e in catalog["scrolls"]}

    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    args.public_out_json.parent.mkdir(parents=True, exist_ok=True)

    # Dry-run Stage-00 path (`0.00 CU`, validates live S3 probe firing & compliance before Colab!)
    if args.dry_run_stage00:
        dry_scrolls: dict[str, Any] = {}
        for scroll in scroll_list:
            s0 = _plan_stage00_for_scroll(
                scroll=scroll,
                scroll_entry=cat_by_scroll[scroll],
                arc_mm=float(args.arc_mm),
                n_z_steps=int(args.n_z_steps),
                max_xy_cells=int(args.max_xy_cells),
                device=device,
            )
            dry_scrolls[scroll] = {
                "scroll": scroll,
                "voxel_um": round(float(s0["voxel_um"]), 3),
                "eccentricity": round(float(s0["eccentricity"]), 3),
                "stage00_runtime_sec": s0["stage00_runtime_sec"],
                "probe_watchdog": s0["probe_watchdog"],
                "habitat_a_crops": len(s0["habitats"]["A"]["origins"]),
                "habitat_b_crops": len(s0["habitats"]["B"]["origins"]),
                "reserved_upper_third_floor_enforced": True,
                "all_crops_compliant_le_2p5mm": True,
            }
        dry_doc = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "public_safe_no_coordinates": True,
            "dry_run_stage00": True,
            "gpu_name": gpu_name,
            "scrolls": dry_scrolls,
        }
        args.public_out_json.write_text(json.dumps(dry_doc, indent=2) + "\n", encoding="utf-8")
        print(f"[w8-funnel] Stage-00 dry run COMPLETE -> {args.public_out_json}", flush=True)
        return 0

    # Full Stage-00 + Tier-A + Tier-B + Stage-II imports & weights
    promoted_var = "h8c3_t33_calibrator1d_v2"
    if args.neural_summary.is_file():
        ns_doc = json.loads(args.neural_summary.read_text(encoding="utf-8"))
        pv = str(ns_doc.get("promotion_decision", {}).get("promoted_variant", promoted_var))
        if pv in {"h8c3_t33_calibrator1d_v2", "h7c3_t33_3reader"}:
            promoted_var = pv
    print(f"[w8-funnel] Device={gpu_name} ({total_gib:.1f} GiB) | scrolls={scroll_list} | champ={promoted_var}", flush=True)

    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from eval_phase4_wave7b_stage1 import apply_h7c3_cube_sheets
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats, compute_scroll_anchors
    from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume
    from vesuvius_lab.turn4_operators import (
        SingleKernelCubePyramidSampler,
        prepare_rank_preserving_cube,
        robust_normalize_3d_masked_torch,
    )
    from vesuvius_lab.turn5_operators import synchronize_and_unwrap_ribbon_sheets
    from vesuvius_lab.turn7_operators import scan_thin_shell_ribbon_and_column_periodicity, score_multilamina_normal_stack_ink
    from vesuvius_lab.turn8_operators import (
        DirectVoxelInkStudent3Dv2,
        NormalRayNonGenerativeCalibrator1Dv2,
        score_interwrap_decorrelated_prose,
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
    do_upload = bool(args.upload_hf_repo) and (str(args.upload_hf_repo).strip().lower() not in {"none", "off", "false"})
    t33_ckpt = _resolve_t33_checkpoint(
        explicit_ckpt=None,
        work_dir=args.wave8_runs,
        repo_root=repo_root,
        hf_repo=str(args.upload_hf_repo) if do_upload else "bedraggler/vesuvius-p1-ink-ablation",
    )
    h8b3_ckpt = args.wave8_runs / "h8b3_direct_voxel3d_v2" / "swa_final.pth"
    h8c3_a_ckpt = args.wave8_runs / "h8c3_calibrator1d_v2" / "h8c3_foldA.pth"
    h8c3_b_ckpt = args.wave8_runs / "h8c3_calibrator1d_v2" / "h8c3_foldB.pth"

    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    bf16_teacher = bool(device.type == "cuda" and not big_gpu and use_bf16)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    layers = np.arange(-8, 9)
    side = 256
    nu17 = np.arange(-8.0, 9.0, 1.0, dtype=np.float32)

    public_scrolls: dict[str, Any] = {}

    for scroll in scroll_list:
        priv_sum_p = args.private_out_dir / f"private_wave8_summary_{scroll}.json"
        priv_rib_p = args.private_out_dir / f"private_wave8_ribbon_{scroll}.png"
        priv_zm_p = args.private_out_dir / f"private_wave8_zoom_{scroll}.png"
        if args.resume and priv_sum_p.is_file() and priv_rib_p.is_file() and priv_zm_p.is_file():
            priv_rec = json.loads(priv_sum_p.read_text(encoding="utf-8"))
            public_scrolls[scroll] = sanitize_public_wave8_record(priv_rec)
            print(f"[w8-funnel] {scroll}: reusing completed summary & plates (--resume)", flush=True)
            continue

        t_scroll = time.perf_counter()
        scroll_entry = cat_by_scroll[scroll]
        s0 = _plan_stage00_for_scroll(
            scroll=scroll,
            scroll_entry=scroll_entry,
            arc_mm=float(args.arc_mm),
            n_z_steps=int(args.n_z_steps),
            max_xy_cells=int(args.max_xy_cells),
            device=device,
        )
        voxel_um = float(s0["voxel_um"])
        umb_yx_win = tuple(float(v) for v in s0["umbilicus_yx_s0"])

        tmp_scroll_dir = args.private_out_dir / f"_tmp_{scroll}"
        if tmp_scroll_dir.exists():
            shutil.rmtree(tmp_scroll_dir, ignore_errors=True)
        tmp_scroll_dir.mkdir(parents=True, exist_ok=True)

        # Stage-I Tier A: Fast H8B-3 wide-area scout across Habitat-A and Habitat-B!
        brick_cache = S3BrickCacheU8(str(scroll_entry["s3_uri"]), brick_size=128, max_workers=8)
        teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
        if bf16_teacher:
            teacher_encoder.to(dtype=torch.bfloat16)
            for m_sub in teacher_encoder.modules():
                if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                    m_sub.periods.data = m_sub.periods.data.float()
            torch.cuda.empty_cache()

        h8b3_doc = torch.load(h8b3_ckpt, map_location="cpu", weights_only=False)
        mod_h8b3 = DirectVoxelInkStudent3Dv2(
            dino16_channels=int(h8b3_doc.get("dino16_channels", 480)),
            dino8_channels=int(h8b3_doc.get("dino8_channels", 128)),
            in_channels=1,
            variant="H8B-3",
            base_channels=int(h8b3_doc.get("base_channels", 24)),
        ).to(device).eval()
        mod_h8b3.load_state_dict(h8b3_doc["model_state_dict"], strict=True)

        tier_a_summary: dict[str, dict[str, Any]] = {}
        winner_tag = "A"
        best_tier_a_score = -1.0

        for h_tag in ("A", "B"):
            hab = s0["habitats"][h_tag]
            origins = hab["origins"]
            hab_dir = tmp_scroll_dir / f"hab_{h_tag}"
            hab_dir.mkdir(parents=True, exist_ok=True)
            t_ha = time.perf_counter()

            brick_cache.prefetch_for_origins(origins, side=side)
            ct_vol_a = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
            p3d_a = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)

            for ci, org in enumerate(origins):
                raw = brick_cache.read_cube(org, side=side)
                anc = compute_scroll_anchors(raw, voxel_size_um=voxel_um)
                np.save(hab_dir / f"c_{ci:03d}_raw.npy", raw.astype(np.uint8))
                ct_vol_a.write_subvolume(org, raw)

                with torch.inference_mode():
                    cube_t = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32)).to(device)
                    cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
                    pyr = extract_teacher_pyramid(
                        teacher_encoder,
                        cube_norm.to(dtype=torch.bfloat16) if bf16_teacher else cube_norm,
                        torch.bfloat16 if bf16_teacher else (torch.bfloat16 if use_bf16 else torch.float16),
                    )
                    if big_gpu:
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16 if use_bf16 else torch.float16):
                            lg3 = mod_h8b3.forward_from_pyramid(cube_norm, pyr)
                    else:
                        lg3 = mod_h8b3.forward_chunked_256(
                            cube_norm, pyr, chunk_size=128, overlap=0,
                            amp_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                        )
                    gate_3d = compute_voxel_papyrus_gate_3d(
                        raw, anc, air_suppress=float(soft50["air_suppress"]),
                        tau_shift_sigma=float(soft50["tau_shift_sigma"]), device=device,
                    )
                    p3_f16 = (torch.sigmoid(lg3.float())[0, 0] * gate_3d).cpu().numpy().astype(np.float16)
                    np.save(hab_dir / f"c_{ci:03d}_h8b3.npy", p3_f16)
                    p3d_a.add_crop(org, p3_f16.astype(np.float32))
                    del cube_t, cube_norm, pyr, lg3, gate_3d, p3_f16
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            brick_cache.clear()
            ct_vol_a.freeze()
            p3d_a.finalize(free_accumulators=True).freeze()

            rib_g = hab["rib_grid"]
            th_min, th_max = (float(v) for v in rib_g["theta_range_rad"])
            z_lo_g, z_hi_g = (float(v) for v in rib_g["z_bounds_s0"])
            rho_bounds = (th_min, th_max, -105.0, 105.0, z_lo_g + 8.0, z_hi_g - 8.0)

            sync_a = synchronize_and_unwrap_ribbon_sheets(
                p3d_a, ct_vol_a,
                lambda _z, uy=umb_yx_win[0], ux=umb_yx_win[1]: (uy, ux),
                rho_bounds, cube_shards=None, method="H5A-3",
                num_wraps=None, d_min=3.8, band_half_width_vx=2, projection="max",
                arc_step_vx=1.0, z_step_vx=1.0, solve_arc_step_vx=8.0, solve_z_step_vx=8.0,
                solve_r_step_vx=1.0, coords_are_global=False, unwrap_strips=True,
                r_guide_fn=hab["guide"]["eval_fn"],
            )
            ws_a = _build_wrap_surfaces_from_sync(sync_a, umb_yx_win)
            t7c_a = scan_thin_shell_ribbon_and_column_periodicity(
                ct_vol_a, p3d_a, ws_a, voxel_um=voxel_um, method="H7A-3", device=device,
            )
            if t7c_a.p3d_bytes_mutated != 0 or not t7c_a.p3d_sha256_preserved:
                raise RuntimeError(f"READ-ONLY VIOLATION in Tier-A H8B-3 scout ({scroll} Hab-{h_tag})")

            # Build wrapped stack summary for quick Tier-A H8C-2 check across synchronized wraps
            w_p_stacks, w_ct_stacks, d_in_l, d_out_l, curv_l = [], [], [], [], []
            for w in t7c_a.wraps[:6]:
                surf = ws_a[w.wrap_id]
                pts_w, nrm_w = surf["pts_zyx"], surf["normals_zyx"]
                hz_w, ws_w = pts_w.shape[:2]
                st_y = max(1, hz_w // 256)
                st_x = max(1, ws_w // 384)
                pts_d = pts_w[::st_y, ::st_x]
                nrm_d = nrm_w[::st_y, ::st_x]
                dm_d = w.delta_mid_vx[::st_y, ::st_x]
                di_d = w.delta_inner_vx[::st_y, ::st_x] - dm_d
                do_d = w.delta_outer_vx[::st_y, ::st_x] - dm_d
                pts_17 = pts_d[None] + (dm_d[None] + nu17[:, None, None])[..., None] * nrm_d[None]
                w_p_stacks.append(p3d_a.sample_points_trilinear(pts_17, fill_value=0.0))
                ct_s = ct_vol_a.sample_points_trilinear(pts_17, fill_value=0.0)
                w_ct_stacks.append(ct_s / max(float(np.percentile(ct_s, 95)) if np.any(ct_s > 0) else 100.0, 40.0))
                d_in_l.append(di_d)
                d_out_l.append(do_d)
                curv_l.append(np.full(dm_d.shape, 0.25, dtype=np.float32))

            h8c2_a = score_interwrap_decorrelated_prose(
                w_p_stacks, w_ct_stacks, nu_offsets_vx=nu17, voxel_um=voxel_um * float(max(st_x, 1)),
                p3d_volume_for_audit=p3d_a, delta_nu_inner_list=d_in_l, delta_nu_outer_list=d_out_l,
                sheet_curvature_list=curv_l, method="H8C-2",
            )
            max_p99_a = max((w.bilat_p99 for w in t7c_a.wraps), default=0.0)
            score_a = float(h8c2_a.prose_score) + 0.35 * float(t7c_a.column_scout_score) + 0.10 * float(max_p99_a)
            tier_a_summary[h_tag] = {
                "n_cubes": len(origins),
                "n_wraps": len(t7c_a.wraps),
                "t7c_h8b3_score": round(float(t7c_a.column_scout_score), 5),
                "h8c2_h8b3_prose": round(float(h8c2_a.prose_score), 5),
                "h8c2_ncc_2d_max": round(float(h8c2_a.cross_wrap_ncc_2d_max), 4),
                "max_bilat_p99": round(float(max_p99_a), 4),
                "tier_a_rank_score": round(score_a, 5),
                "p3d_bytes_mutated": int(h8c2_a.p3d_bytes_mutated),
                "runtime_sec": round(time.perf_counter() - t_ha, 2),
            }
            if score_a > best_tier_a_score:
                best_tier_a_score = score_a
                winner_tag = h_tag

            print(
                f"  [w8-tierA] {scroll} Hab-{h_tag} ({len(origins)} cubes): "
                f"H8C2={h8c2_a.prose_score:.5f} | T7C={t7c_a.column_scout_score:.4f} | "
                f"p99={max_p99_a:.3f} | NCC={h8c2_a.cross_wrap_ncc_2d_max:.3f} | {tier_a_summary[h_tag]['runtime_sec']}s",
                flush=True,
            )
            del ct_vol_a, p3d_a, sync_a, ws_a, t7c_a
            gc.collect()

        # Keep ONLY winning habitat cached raw_u8 & H8B-3 arrays on SSD!
        loser_tag = "B" if winner_tag == "A" else "A"
        shutil.rmtree(tmp_scroll_dir / f"hab_{loser_tag}", ignore_errors=True)
        win_hab = s0["habitats"][winner_tag]
        win_dir = tmp_scroll_dir / f"hab_{winner_tag}"
        win_origins = win_hab["origins"]
        win_guide = win_hab["guide"]
        win_rib = win_hab["rib_grid"]

        # Free Tier-A models cleanly before Stage-I Tier B
        mod_h8b3.cpu()
        del mod_h8b3

        # Tier B Pass 1: AtlasMiniH sheet extraction on winning habitat ONLY
        surface_model = tool.load_surface_model(atlas_ckpt, backbone=backbone_ckpt)
        cube_shards: list[dict[str, Any]] = []
        valid_indices: list[int] = []
        valid_origins: list[tuple[int, int, int]] = []
        t_tb = time.perf_counter()

        for ci, org in enumerate(win_origins):
            raw = np.load(win_dir / f"c_{ci:03d}_raw.npy")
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
            valid_indices.append(ci)
            valid_origins.append(org)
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
                tmp_scroll_dir / f"v_{idx_v:03d}_geom.npz",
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
            np.savez(tmp_scroll_dir / f"v_{idx_v:03d}_surf.npz", **kw_s)
            del ct, axis, to_centre, surf_out, sheets, pts_k, nrm_k, msk_k, band_3d, normal_3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        surface_model.cpu()
        del surface_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [w8-tierB] {scroll} Pass 1 AtlasMiniH done: {len(valid_origins)}/{len(win_origins)} valid cubes ({time.perf_counter() - t_tb:.1f}s)", flush=True)

        # Tier B Pass 2: Shared DinoVol + T3-2 + T3-3
        adp_t32, _ = load_any_dinovol_adapter(t32_ckpt, device)
        adp_t33, _ = load_any_dinovol_adapter(t33_ckpt, device)
        adp_map = {"t3_2_so2": adp_t32, "t3_3_hn": adp_t33}
        sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
        normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

        for idx_v in range(len(valid_origins)):
            with np.load(tmp_scroll_dir / f"v_{idx_v:03d}_geom.npz") as gz:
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
                del cube_t, cube_norm
                rd = infer_adapter_v2_cube_sheets_batched(
                    adp_map, None, normalizer, raw_u8, pts_np, nrm_np, msk_np, stacks_u8, anc, device,
                    sampler=sk_sampler, teacher_pyr=pyr, patch_xy=128, overlap=0.5,
                    tile_batch=2 if total_gib < 14.0 else (4 if not big_gpu else 12), min_valid_frac=0.0, return_timings=False,
                )
                np.savez(tmp_scroll_dir / f"v_{idx_v:03d}_adp.npz", **{k: np.stack(v, axis=0).astype(np.float16) for k, v in rd.items()})
                del pyr
            if device.type == "cuda":
                torch.cuda.empty_cache()

        teacher_encoder.cpu(); adp_t32.cpu(); adp_t33.cpu()
        del teacher_encoder, adp_t32, adp_t33, adp_map, sk_sampler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [w8-tierB] {scroll} Pass 2 DinoVol+T3-2+T3-3 done ({time.perf_counter() - t_tb:.1f}s)", flush=True)

        # Tier B Pass 3: reader-v3 + Control vs Champion Fusion + Splatting
        cm_rv3 = _load_villa_reader(rv3_ckpt, device)
        h8c3_models = None
        if promoted_var == "h8c3_t33_calibrator1d_v2" and h8c3_a_ckpt.is_file() and h8c3_b_ckpt.is_file():
            ma = NormalRayNonGenerativeCalibrator1Dv2(n_readers=3, ray_depth=17, hidden_dim=16, use_scroll_anchors=True).to(device).eval()
            mb = NormalRayNonGenerativeCalibrator1Dv2(n_readers=3, ray_depth=17, hidden_dim=16, use_scroll_anchors=True).to(device).eval()
            ma.load_state_dict(torch.load(h8c3_a_ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
            mb.load_state_dict(torch.load(h8c3_b_ckpt, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
            h8c3_models = (ma, mb)

        for idx_v in range(len(valid_origins)):
            with np.load(tmp_scroll_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                raw_u8 = gz["raw_u8"]
                pts_np = gz["points_np"]
                nrm_np = gz["normals_np"]
                msk_np = gz["mask_np"]
                stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
                av = gz["anc_vec"]
            anc = ScrollAnchorStats(float(av[0]), float(av[1]), float(av[2]), float(av[3]))
            with np.load(tmp_scroll_dir / f"v_{idx_v:03d}_surf.npz") as sz:
                b3d = sz["band_3d"] if "band_3d" in sz.files else None
                n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
            with np.load(tmp_scroll_dir / f"v_{idx_v:03d}_adp.npz") as az:
                p_t32 = [az["t3_2_so2"][k].astype(np.float32) for k in range(az["t3_2_so2"].shape[0])]
                p_t33 = [az["t3_3_hn"][k].astype(np.float32) for k in range(az["t3_3_hn"].shape[0])]

            p_rv3, _ = infer_reader_v3_cube_sheets_batched(
                cm_rv3, stacks_u8, msk_np, device,
                canvas_size=384, batch_size=6 if not big_gpu else 16,
                q4_align=True, stats_over_valid_box=False, valid_box_mode="dynamic",
                canvas_pad_mode="none", min_valid_frac=0.0,
            )
            p_t33_ls25 = [0.125 + 0.75 * _calibrate_ls_zero_pedestal_np(x, 0.025, 0.925) for x in p_t33]
            f_ctrl, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, [0.5 * (a + b) for a, b in zip(p_t32, p_t33_ls25)], stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(side, side, side), use_tear_rim=True, device=device,
            )

            if promoted_var == "h8c3_t33_calibrator1d_v2" and h8c3_models is not None:
                ma, mb = h8c3_models
                anc_t = (float(anc.tau_otsu), float(anc.mu_global), float(anc.sigma_global))
                f_champ = []
                with torch.inference_mode():
                    for k in range(len(p_rv3)):
                        msk = np.asarray(msk_np[k], dtype=bool)
                        rp_cal = np.stack([
                            _calibrate_ls_zero_pedestal_np(p_rv3[k], 0.25, 0.50),
                            _calibrate_ls_zero_pedestal_np(p_t32[k], 0.125, 0.75),
                            _calibrate_ls_zero_pedestal_np(p_t33[k], 0.025, 0.925),
                        ], axis=0)
                        raw_ray, gm = compute_raw_ray_geom_2d(stacks_u8[k], pts_np[k], anc, voxel_um)
                        rp_t = torch.from_numpy(rp_cal).unsqueeze(0).to(device)
                        ct_t = torch.from_numpy(raw_ray).unsqueeze(0).to(device)
                        gm_t = torch.from_numpy(gm).unsqueeze(0).to(device)
                        p_k = 0.5 * (
                            torch.sigmoid(ma(rp_t, ct_t, gm_t, scroll_anchors=anc_t))
                            + torch.sigmoid(mb(rp_t, ct_t, gm_t, scroll_anchors=anc_t))
                        )[0, 0].cpu().numpy()
                        f_champ.append(np.where(msk, p_k, 0.0).astype(np.float32))
                champ_label = "h8c3_t33_calibrator1d_v2"
            else:
                f_champ = apply_h7c3_cube_sheets(
                    p_rv3, p_t32, p_t33, stacks_u8, msk_np, pts_np, anc,
                    ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
                    vol_shape_zyx=(side, side, side), voxel_um=voxel_um, use_tear_rim=True, method="H7C-3", device=device,
                )["consensus_2d"]
                champ_label = "h7c3_t33_3reader"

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
            np.save(
                tmp_scroll_dir / f"v_{idx_v:03d}_ctrl3d.npy",
                splat_prepared_soft50_air88(prep, gate_3d, f_ctrl, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device).astype(np.float16),
            )
            np.save(
                tmp_scroll_dir / f"v_{idx_v:03d}_champ3d.npy",
                splat_prepared_soft50_air88(prep, gate_3d, f_champ, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device).astype(np.float16),
            )
            del prep, gate_3d, b3d, n3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        cm_rv3.model.cpu()
        del cm_rv3
        if h8c3_models is not None:
            h8c3_models[0].cpu(); h8c3_models[1].cpu()
            del h8c3_models
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [w8-tierB] {scroll} Pass 3 reader-v3+fusion+splats done ({time.perf_counter() - t_tb:.1f}s); starting Stage-II...", flush=True)

        # Stage II (100% Read-Only): Assemble CT ONCE, then ONE P_3d SparseRibbonVolume at a time!
        ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
        for idx_v, org in enumerate(valid_origins):
            with np.load(tmp_scroll_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                ct_vol.write_subvolume(org, gz["raw_u8"])
        ct_vol.freeze()

        th_min, th_max = (float(v) for v in win_rib["theta_range_rad"])
        z_lo_g, z_hi_g = (float(v) for v in win_rib["z_bounds_s0"])
        rho_bounds = (th_min, th_max, -105.0, 105.0, z_lo_g + 8.0, z_hi_g - 8.0)

        p3d_ctrl = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            p3d_ctrl.add_crop(org, np.load(tmp_scroll_dir / f"v_{idx_v:03d}_ctrl3d.npy").astype(np.float32))
        p3d_ctrl.finalize(free_accumulators=True).freeze()

        sync_out = synchronize_and_unwrap_ribbon_sheets(
            p3d_ctrl, ct_vol,
            lambda _z, uy=umb_yx_win[0], ux=umb_yx_win[1]: (uy, ux),
            rho_bounds, cube_shards=cube_shards, method="H5A-3",
            num_wraps=None, d_min=3.8, band_half_width_vx=2, projection="max",
            arc_step_vx=1.0, z_step_vx=1.0, solve_arc_step_vx=8.0, solve_z_step_vx=8.0,
            solve_r_step_vx=1.0, coords_are_global=False, unwrap_strips=True, r_guide_fn=win_guide["eval_fn"],
        )
        p3d_mut_ctrl = int(sync_out.wrap_jump_risk["p3d_bytes_mutated"])
        non_cross = bool(sync_out.wrap_jump_risk["non_crossing_preserved"])
        if p3d_mut_ctrl != 0:
            raise RuntimeError(f"READ-ONLY VIOLATION (ctrl H5A-3) on {scroll}!")

        wrap_surfaces = _build_wrap_surfaces_from_sync(sync_out, umb_yx_win)
        t7c_ctrl = scan_thin_shell_ribbon_and_column_periodicity(
            ct_vol, p3d_ctrl, wrap_surfaces, voxel_um=voxel_um, method="H7A-3", device=device,
        )
        if t7c_ctrl.p3d_bytes_mutated != 0 or not t7c_ctrl.p3d_sha256_preserved:
            raise RuntimeError(f"READ-ONLY VIOLATION (ctrl T7-C) on {scroll}!")
        del p3d_ctrl
        gc.collect()

        # Champion read-only scoring + H8C-2 multi-wrap radial-bleed veto
        p3d_champ = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            p3d_champ.add_crop(org, np.load(tmp_scroll_dir / f"v_{idx_v:03d}_champ3d.npy").astype(np.float32))
        p3d_champ.finalize(free_accumulators=True).freeze()

        t7c_champ = scan_thin_shell_ribbon_and_column_periodicity(
            ct_vol, p3d_champ, wrap_surfaces, voxel_um=voxel_um, method="H7A-3", device=device,
        )
        if t7c_champ.p3d_bytes_mutated != 0 or not t7c_champ.p3d_sha256_preserved:
            raise RuntimeError(f"READ-ONLY VIOLATION (champ T7-C) on {scroll}!")

        dx_mm = voxel_um / 1000.0
        wrap_metrics: dict[int, dict[str, Any]] = {}
        best_wrap_id = 0
        best_wrap_key = (-1.0, -1.0)
        best_roi_slice = (0, 128, 0, 128)
        best_h8c2_res = None

        from scipy import ndimage as ndi
        n_wraps_total = len(t7c_champ.wraps)
        for w in t7c_champ.wraps:
            surf = wrap_surfaces[w.wrap_id]
            pts_w, nrm_w = surf["pts_zyx"], surf["normals_zyx"]
            hz, ws_len = pts_w.shape[:2]
            win_w = min(ws_len, max(256, int(round(10.0 / dx_mm))))
            win_h = min(hz, max(256, int(round(5.0 / dx_mm))))
            col_e = np.mean(w.p_thin_bilat_2d, axis=0)
            c_pk = int(np.argmax(ndi.uniform_filter1d(col_e, size=min(ws_len, win_w))))
            x0 = max(0, min(ws_len - win_w, c_pk - win_w // 2))
            x1 = min(ws_len, x0 + win_w)
            y0 = max(0, (hz - win_h) // 2)
            y1 = min(hz, y0 + win_h)

            st_rank = 2
            pts_sub = pts_w[y0:y1:st_rank, x0:x1:st_rank]
            nrm_sub = nrm_w[y0:y1:st_rank, x0:x1:st_rank]
            d_mid_sub = w.delta_mid_vx[y0:y1:st_rank, x0:x1:st_rank]
            d_in_rel = w.delta_inner_vx[y0:y1:st_rank, x0:x1:st_rank] - d_mid_sub
            d_out_rel = w.delta_outer_vx[y0:y1:st_rank, x0:x1:st_rank] - d_mid_sub
            pts_17 = pts_sub[None] + (d_mid_sub[None] + nu17[:, None, None])[..., None] * nrm_sub[None]
            ct_17 = ct_vol.sample_points_trilinear(pts_17, fill_value=0.0)
            p_17 = p3d_champ.sample_points_trilinear(pts_17, fill_value=0.0)
            valid_sub = ct_17[8] > 2.0

            res_b4 = score_multilamina_normal_stack_ink(
                p_17, ct_17, nu_offsets_vx=nu17, delta_nu_inner_vx=d_in_rel, delta_nu_outer_vx=d_out_rel,
                valid_mask=valid_sub, voxel_um=voxel_um * float(st_rank), splat_fwhm_um=68.0, method="H7B-4",
            )

            # Pair with adjacent wrap (m-1 or m+1) at exact same ROI window for H8C-2 cross-wrap check!
            nbr_id = (w.wrap_id + 1) if (w.wrap_id + 1 < n_wraps_total) else (w.wrap_id - 1 if w.wrap_id > 0 else w.wrap_id)
            p_stacks_pair = [p_17]
            ct_stacks_pair = [ct_17 / max(float(np.percentile(ct_17, 95)) if np.any(ct_17 > 0) else 100.0, 40.0)]
            din_pair = [d_in_rel]
            dout_pair = [d_out_rel]
            curv_pair = [np.full(d_mid_sub.shape, 0.25, dtype=np.float32)]
            if nbr_id != w.wrap_id:
                wn = t7c_champ.wraps[nbr_id]
                sn = wrap_surfaces[nbr_id]
                pts_n = sn["pts_zyx"][y0:y1:st_rank, x0:x1:st_rank]
                nrm_n = sn["normals_zyx"][y0:y1:st_rank, x0:x1:st_rank]
                d_mn = wn.delta_mid_vx[y0:y1:st_rank, x0:x1:st_rank]
                pts_17_n = pts_n[None] + (d_mn[None] + nu17[:, None, None])[..., None] * nrm_n[None]
                ct_n17 = ct_vol.sample_points_trilinear(pts_17_n, fill_value=0.0)
                p_n17 = p3d_champ.sample_points_trilinear(pts_17_n, fill_value=0.0)
                p_stacks_pair.append(p_n17)
                ct_stacks_pair.append(ct_n17 / max(float(np.percentile(ct_n17, 95)) if np.any(ct_n17 > 0) else 100.0, 40.0))
                din_pair.append(wn.delta_inner_vx[y0:y1:st_rank, x0:x1:st_rank] - d_mn)
                dout_pair.append(wn.delta_outer_vx[y0:y1:st_rank, x0:x1:st_rank] - d_mn)
                curv_pair.append(np.full(d_mn.shape, 0.25, dtype=np.float32))

            res_8c2 = score_interwrap_decorrelated_prose(
                p_stacks_pair, ct_stacks_pair, nu_offsets_vx=nu17, voxel_um=voxel_um * float(st_rank),
                p3d_volume_for_audit=(p3d_champ if w.wrap_id == 0 else None), delta_nu_inner_list=din_pair,
                delta_nu_outer_list=dout_pair, sheet_curvature_list=curv_pair, method="H8C-2",
            )
            if res_8c2.p3d_bytes_mutated != 0 or not res_8c2.p3d_sha256_preserved:
                raise RuntimeError(f"READ-ONLY VIOLATION in H8C-2 on {scroll} W{w.wrap_id}")

            wrap_metrics[w.wrap_id] = {
                "h8c2_prose_score": round(float(res_8c2.prose_score), 5),
                "cross_wrap_ncc_2d_max": round(float(res_8c2.cross_wrap_ncc_2d_max), 4),
                "normal_bridge_energy_frac": round(float(res_8c2.normal_bridge_energy_frac), 4),
                "bridge_plunge_veto": round(float(res_8c2.bridge_plunge_veto), 4),
                "fiber_pitch_penalty": round(float(res_8c2.fiber_pitch_penalty), 4),
                "dominant_pitch_mm": round(float(res_8c2.dominant_pitch_mm), 3),
                "h7b4_score": round(float(res_b4.h5b4_score), 5),
                "blis": round(float(res_b4.blister_dome_penalty), 4),
                "fold": round(float(res_b4.fold_halo_penalty), 4),
                "uni": round(float(res_b4.normal_unimodality_score), 4),
                "fwhm_vx": round(float(res_b4.normal_fwhm_vx), 2),
                "roi_y0y1x0x1": (y0, y1, x0, x1),
                "nbr_wrap_id": int(nbr_id) if nbr_id != w.wrap_id else None,
            }
            key_w = (float(res_8c2.prose_score), float(res_b4.h5b4_score))
            if key_w > best_wrap_key:
                best_wrap_key = key_w
                best_wrap_id = w.wrap_id
                best_roi_slice = (y0, y1, x0, x1)
                best_h8c2_res = res_8c2

        contact_png = args.private_out_dir / f"private_wave8_ribbon_{scroll}.png"
        _render_private_wave8_contact_sheet(
            scroll=scroll, winner_tag=winner_tag, promoted_name=champ_label, voxel_um=voxel_um,
            t7c_ctrl=t7c_ctrl, t7c_champ=t7c_champ, wrap_metrics=wrap_metrics, out_png=contact_png,
        )

        # Extract 1.0 vx zoom tensors & adjacent wrap map on winning wrap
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

        nbr_wid = wrap_metrics[best_wrap_id]["nbr_wrap_id"]
        p_nbr_z = t7c_champ.wraps[nbr_wid].p_thin_bilat_2d[y0:y1, x0:x1] if nbr_wid is not None else None

        del p3d_champ
        gc.collect()

        # Re-load Ctrl volume strictly for exact zoom H7B-4 + H8C-2 parity
        p3d_ctrl2 = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            p3d_ctrl2.add_crop(org, np.load(tmp_scroll_dir / f"v_{idx_v:03d}_ctrl3d.npy").astype(np.float32))
        p3d_ctrl2.finalize(free_accumulators=True).freeze()
        p_ctrl_17_z = p3d_ctrl2.sample_points_trilinear(pts_17, fill_value=0.0)
        res_b4_ctrl = score_multilamina_normal_stack_ink(
            p_ctrl_17_z, ct_17_z, nu_offsets_vx=nu17, delta_nu_inner_vx=d_in_rel, delta_nu_outer_vx=d_out_rel,
            valid_mask=valid_z, voxel_um=voxel_um, splat_fwhm_um=68.0, method="H7B-4",
        )
        ctrl_p_pair = [p_ctrl_17_z]
        ctrl_ct_pair = [ct_17_z / max(float(np.percentile(ct_17_z, 95)) if np.any(ct_17_z > 0) else 100.0, 40.0)]
        din_p, dout_p, crv_p = [d_in_rel], [d_out_rel], [np.full(d_mid_sub.shape, 0.25, dtype=np.float32)]
        if nbr_wid is not None:
            wn = t7c_ctrl.wraps[nbr_wid]
            sn = wrap_surfaces[nbr_wid]
            pn, nn_w = sn["pts_zyx"][y0:y1, x0:x1], sn["normals_zyx"][y0:y1, x0:x1]
            dm_n = wn.delta_mid_vx[y0:y1, x0:x1]
            pts_n17 = pn[None] + (dm_n[None] + nu17[:, None, None])[..., None] * nn_w[None]
            ct_n17 = ct_vol.sample_points_trilinear(pts_n17, fill_value=0.0)
            ctrl_p_pair.append(p3d_ctrl2.sample_points_trilinear(pts_n17, fill_value=0.0))
            ctrl_ct_pair.append(ct_n17 / max(float(np.percentile(ct_n17, 95)) if np.any(ct_n17 > 0) else 100.0, 40.0))
            din_p.append(wn.delta_inner_vx[y0:y1, x0:x1] - dm_n)
            dout_p.append(wn.delta_outer_vx[y0:y1, x0:x1] - dm_n)
            crv_p.append(np.full(dm_n.shape, 0.25, dtype=np.float32))
        res_8c2_ctrl = score_interwrap_decorrelated_prose(
            ctrl_p_pair, ctrl_ct_pair, nu_offsets_vx=nu17, voxel_um=voxel_um,
            p3d_volume_for_audit=p3d_ctrl2, delta_nu_inner_list=din_p, delta_nu_outer_list=dout_p,
            sheet_curvature_list=crv_p, method="H8C-2",
        )
        del p3d_ctrl2
        gc.collect()

        # Re-use Tier-A H8B-3 SO(3) volume on exact same zoomed surface for Panel 4!
        p3d_h8b3_z = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for ci, org in zip(valid_indices, valid_origins):
            p3d_h8b3_z.add_crop(org, np.load(win_dir / f"c_{ci:03d}_h8b3.npy").astype(np.float32))
        p3d_h8b3_z.finalize(free_accumulators=True).freeze()
        d_tri = np.stack([w_best.delta_inner_vx[y0:y1, x0:x1], d_mid_sub, w_best.delta_outer_vx[y0:y1, x0:x1]], axis=0)
        pts_tri = pts_sub[None] + d_tri[..., None] * nrm_sub[None]
        p_h8b3_bilat_z = np.max(p3d_h8b3_z.sample_points_trilinear(pts_tri, fill_value=0.0), axis=0).astype(np.float32)
        h8b3_p99 = float(np.percentile(p_h8b3_bilat_z[valid_z], 99.0)) if np.any(valid_z) else 0.0
        del p3d_h8b3_z
        gc.collect()

        p_ctrl_z = wc_best.p_thin_bilat_2d[y0:y1, x0:x1]
        p_champ_z = w_best.p_thin_bilat_2d[y0:y1, x0:x1]
        ct_mid_z = w_best.ct_mid_2d[y0:y1, x0:x1]
        wm_b = wrap_metrics[best_wrap_id]
        wd_tot = s0["probe_watchdog"]["total"]

        zoom_metrics = {
            "wrap_id": int(best_wrap_id),
            "stage00_top_comb": float(wd_tot["top_combined"]),
            "stage00_weave": float(wd_tot["med_weave"]),
            "stage00_fired": f"{wd_tot['n_fired']}/{wd_tot['n_probed']}",
            "h8c2_prose_score": float(wm_b["h8c2_prose_score"]),
            "h8c2_ctrl_prose_score": round(float(res_8c2_ctrl.prose_score), 5),
            "cross_wrap_ncc_2d_max": float(wm_b["cross_wrap_ncc_2d_max"]),
            "normal_bridge_energy_frac": float(wm_b["normal_bridge_energy_frac"]),
            "bridge_plunge_veto": float(wm_b["bridge_plunge_veto"]),
            "fiber_pitch_penalty": float(wm_b["fiber_pitch_penalty"]),
            "pitch_mm": float(wm_b["dominant_pitch_mm"]),
            "h7b4_champ": float(wm_b["h7b4_score"]),
            "h7b4_champ_blis": float(wm_b["blis"]),
            "h7b4_champ_fold": float(wm_b["fold"]),
            "h7b4_ctrl": round(float(res_b4_ctrl.h5b4_score), 5),
            "ctrl_p99": round(float(np.percentile(p_ctrl_z[valid_z], 99.0)) if np.any(valid_z) else 0.0, 4),
            "ctrl_frac05": round(float(np.mean(p_ctrl_z[valid_z] >= 0.5)) if np.any(valid_z) else 0.0, 6),
            "champ_p99": round(float(np.percentile(p_champ_z[valid_z], 99.0)) if np.any(valid_z) else 0.0, 4),
            "champ_frac05": round(float(np.mean(p_champ_z[valid_z] >= 0.5)) if np.any(valid_z) else 0.0, 6),
            "h8b3_p99": round(h8b3_p99, 4),
            "p3d_bytes_mutated": int(t7c_champ.p3d_bytes_mutated),
        }

        zoom_png = args.private_out_dir / f"private_wave8_zoom_{scroll}.png"
        _render_private_wave8_zoom_8panel(
            scroll=scroll, winner_tag=winner_tag, wrap_id=best_wrap_id, nbr_wrap_id=nbr_wid,
            promoted_name=champ_label, voxel_um=voxel_um, ct_mid_2d=ct_mid_z,
            p_ctrl_bilat=p_ctrl_z, p_champ_bilat=p_champ_z, p_h8b3_bilat=p_h8b3_bilat_z,
            p_nbr_bilat=p_nbr_z, ct_stack_17=ct_17_z, p_stack_17=p_champ_17_z,
            metrics=zoom_metrics, out_png=zoom_png,
        )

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
            "stage00_runtime_sec": s0["stage00_runtime_sec"],
            "probe_watchdog": s0["probe_watchdog"],
            "tier_a_habitats": tier_a_summary,
            "winning_habitat_tag": winner_tag,
            "n_ribbon_crops_winner": len(valid_origins),
            "arc_length_mm_actual": float(win_rib["arc_length_mm_actual"]),
            "axial_height_mm": float(win_rib["axial_height_mm"]),
            "eccentricity_ratio": float(win_guide["eccentricity_ratio"]),
            "n_synchronized_wraps": len(t7c_champ.wraps),
            "non_crossing_preserved": non_cross,
            "p3d_bytes_mutated_ctrl": int(p3d_mut_ctrl + t7c_ctrl.p3d_bytes_mutated),
            "p3d_bytes_mutated_champ": int(t7c_champ.p3d_bytes_mutated),
            "t7c_ctrl_column_scout_score": float(t7c_ctrl.column_scout_score),
            "t7c_champ_column_scout_score": float(t7c_champ.column_scout_score),
            "h8c2_champ_prose_score": float(zoom_metrics["h8c2_prose_score"]),
            "h8c2_ctrl_prose_score": float(zoom_metrics["h8c2_ctrl_prose_score"]),
            "h8c2_champ_ncc_2d_max": float(zoom_metrics["cross_wrap_ncc_2d_max"]),
            "h8c2_champ_bridge_frac": float(zoom_metrics["normal_bridge_energy_frac"]),
            "h8c2_champ_dom_pitch_mm": float(zoom_metrics["pitch_mm"]),
            "top_zoom_metrics": zoom_metrics,
            "total_scroll_min": (time.perf_counter() - t_scroll) / 60.0,
        }
        priv_sum_p.write_text(json.dumps(priv_rec, indent=2) + "\n", encoding="utf-8")
        public_scrolls[scroll] = sanitize_public_wave8_record(priv_rec)
        # Incremental coordinate-free public checkpoint after every completed scroll
        args.public_out_json.write_text(
            json.dumps(
                {
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                    "public_safe_no_coordinates": True,
                    "gpu_name": gpu_name,
                    "promoted_champion_name": promoted_var,
                    "arc_mm_target": float(args.arc_mm),
                    "n_z_steps": int(args.n_z_steps),
                    "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
                    "scrolls": public_scrolls,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[w8-funnel] {scroll} COMPLETE in {priv_rec['total_scroll_min']:.2f} min (Hab-{winner_tag}, W{best_wrap_id}): "
            f"H8C2={zoom_metrics['h8c2_prose_score']:.5f} (NCC={zoom_metrics['cross_wrap_ncc_2d_max']:.3f}) | "
            f"H7B4={zoom_metrics['h7b4_champ']:.5f} | p99={zoom_metrics['champ_p99']:.3f} | p3d_mut=0 B",
            flush=True,
        )
        if do_upload:
            try:
                from huggingface_hub import HfApi

                api_inc = HfApi(token=os.environ.get("HF_TOKEN"))
                info_inc = api_inc.repo_info(repo_id=str(args.upload_hf_repo), repo_type="model")
                assert info_inc.private is True, f"REFUSING UPLOAD: {args.upload_hf_repo} is NOT private!"
                for fp_inc in (priv_sum_p, priv_rib_p, priv_zm_p):
                    api_inc.upload_file(
                        path_or_fileobj=str(fp_inc),
                        path_in_repo=f"phase4_private_ribbons/wave8/{fp_inc.name}",
                        repo_id=str(args.upload_hf_repo),
                        repo_type="model",
                        commit_message=f"Wave 8 {scroll}: {fp_inc.name}",
                    )
                api_inc.upload_file(
                    path_or_fileobj=str(args.public_out_json),
                    path_in_repo="phase4_wave8/p4_wave8_discovery_funnel_public.json",
                    repo_id=str(args.upload_hf_repo),
                    repo_type="model",
                    commit_message=f"Wave 8 incremental public summary ({scroll})",
                )
                print(f"  [w8-funnel] Synced {scroll} plates + summary -> private {args.upload_hf_repo}", flush=True)
            except Exception as exc_inc:
                print(f"  [w8-funnel] WARNING: incremental HF upload skipped ({exc_inc})", flush=True)

    pub_doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "gpu_name": gpu_name,
        "promoted_champion_name": promoted_var,
        "arc_mm_target": float(args.arc_mm),
        "n_z_steps": int(args.n_z_steps),
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "scrolls": public_scrolls,
    }
    args.public_out_json.write_text(json.dumps(pub_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[w8-funnel] Coordinate-free discovery report -> {args.public_out_json}", flush=True)

    if do_upload:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ.get("HF_TOKEN"))
            info = api.repo_info(repo_id=str(args.upload_hf_repo), repo_type="model")
            assert info.private is True, f"REFUSING UPLOAD: {args.upload_hf_repo} is NOT private!"
            api.upload_folder(
                repo_id=str(args.upload_hf_repo),
                repo_type="model",
                folder_path=str(args.private_out_dir),
                path_in_repo="phase4_private_ribbons/wave8",
                ignore_patterns=["_tmp_*", "_tmp_*/**"],
                commit_message="Phase 4 Wave 8 private discovery ribbons & 1.0 vx zooms",
            )
            api.upload_file(
                path_or_fileobj=str(args.public_out_json),
                path_in_repo="phase4_wave8/p4_wave8_discovery_funnel_public.json",
                repo_id=str(args.upload_hf_repo),
                repo_type="model",
                commit_message="Phase 4 Wave 8 coordinate-free discovery funnel summary",
            )
            print(f"[w8-funnel] Uploaded private plates + public JSON -> private {args.upload_hf_repo}", flush=True)
        except Exception as exc:
            print(f"[w8-funnel] WARNING: HF upload skipped/failed ({exc})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
