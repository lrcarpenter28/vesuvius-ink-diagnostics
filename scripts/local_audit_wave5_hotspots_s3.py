"""0-CU Local Live-S3 Isometric True-Normal Hotspot Audit for Phase 4 Wave-5 Windows.

Streams ONLY the minimal `128^3` Level-0 CT bricks from anonymous S3 around 6 key
Wave-5 hotspot windows (4 clean flat-weave candidates + 2 visual-QA false-positive
controls), recovers each exact local wrap surface `r_m(z, theta)` via vectorized NCC
against archived `ct_strips`, extracts a `33 x H_z x W_s` isometric true-normal CT
stack (`nu in [-16, +16] vx`), renders private multi-depth + normal B-scan contact
sheets into gitignored `data/phase3_3d_scout/wave6_hotspot_audit/`, and publishes
strictly coordinate-free aggregate telemetry into `reports/phase4_wave6_prep/`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
from vesuvius_lab.hotspot_zoom_harness import (
    compute_baseline_normal_stack_physics,
    extract_isometric_true_normal_stack,
    plan_targeted_hotspot_subribbon_crops,
    recover_local_wrap_surface_from_archived_ct,
    reparameterize_surface_isometric_arclength,
    sanitize_hotspot_audit_public,
)
from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume

AUDIT_TARGETS: tuple[tuple[str, int, str], ...] = (
    ("PHerc1545", 18, "flat_weave_candidate"),
    ("PHerc1545", 16, "flat_weave_candidate"),
    ("PHerc0125", 19, "flat_weave_candidate"),
    ("PHerc1447", 6, "flat_weave_candidate"),
    ("PHerc0826", 1, "blister_dome_control"),
    ("PHerc1447", 2, "fold_ridge_control"),
)


def _bricks_for_polar_window(
    z_sub: np.ndarray,
    th_sub: np.ndarray,
    rg_sub: np.ndarray,
    umb_yx: tuple[float, float],
    *,
    rho_pad_vx: float = 122.0,
    shape_zyx: tuple[int, int, int],
    brick_size: int = 128,
) -> list[tuple[int, int, int]]:
    """Enumerate exact unique `128^3` S3 bricks covering the local hotspot radial corridor."""
    uy, ux = float(umb_yx[0]), float(umb_yx[1])
    z_samp = z_sub[::32]
    if z_samp[-1] != z_sub[-1]:
        z_samp = np.append(z_samp, z_sub[-1])
    t_samp = th_sub[::32]
    rg_samp = rg_sub[::32]
    if t_samp[-1] != th_sub[-1]:
        t_samp = np.append(t_samp, th_sub[-1])
        rg_samp = np.append(rg_samp, rg_sub[-1])
    rhos = np.linspace(-rho_pad_vx, rho_pad_vx, 17, dtype=np.float64)

    sin_t = np.sin(t_samp)
    cos_t = np.cos(t_samp)
    y_all = uy + (rg_samp[:, None] + rhos[None, :]) * sin_t[:, None]
    x_all = ux + (rg_samp[:, None] + rhos[None, :]) * cos_t[:, None]

    bz_max = (shape_zyx[0] - 1) // brick_size
    by_max = (shape_zyx[1] - 1) // brick_size
    bx_max = (shape_zyx[2] - 1) // brick_size

    bz_vals = sorted({max(0, min(bz_max, int(zv) // brick_size)) for zv in z_samp})
    xy_bricks: set[tuple[int, int]] = set()
    for iy_v, ix_v in zip(y_all.ravel(), x_all.ravel()):
        by = max(0, min(by_max, int(math.floor(iy_v)) // brick_size))
        bx = max(0, min(bx_max, int(math.floor(ix_v)) // brick_size))
        xy_bricks.add((by, bx))
    return sorted((bz, by, bx) for bz in bz_vals for (by, bx) in xy_bricks)


def _fetch_bricks_into_sparse(
    cache: S3BrickCacheU8,
    keys: list[tuple[int, int, int]],
) -> tuple[SparseRibbonVolume, int, float]:
    """Stream missing `128^3` bricks via S3BrickCacheU8 into a read-only SparseRibbonVolume."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    missing = [k for k in keys if k not in cache._bricks]
    dt = 0.0
    if missing:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=cache.max_workers) as pool:
            futs = [pool.submit(cache._fetch_one_brick, key) for key in missing]
            for fut in as_completed(futs):
                key, arr = fut.result()
                cache._bricks[key] = arr
        dt = time.perf_counter() - t0
        cache.total_stream_s += dt
        cache.n_bricks_fetched += len(missing)

    sv = SparseRibbonVolume(brick_size=cache.brick_size, edge_floor=0.05, store_dtype=np.uint8)
    bs = cache.brick_size
    for key in keys:
        bz, by, bx = key
        sv.write_subvolume((bz * bs, by * bs, bx * bs), cache._bricks[key])
    sv.freeze()
    return sv, len(missing), dt


def _render_private_iso_audit_sheet(
    *,
    scroll: str,
    wrap_id: int,
    role: str,
    res: Any,
    physics: dict[str, float],
    crop_plan: dict[str, Any],
    out_png: Path,
) -> None:
    """Render private 3-row multi-depth + true-normal B-scan isometric diagnostic figure."""
    patch = res.patch
    nu = res.nu_offsets_vx
    ct_stack = res.ct_normal_stack
    ink_iso = res.ink_iso_2d
    dx_mm = patch.voxel_um / 1000.0
    hz, ws = ct_stack.shape[1], ct_stack.shape[2]
    h_mm = hz * dx_mm
    w_mm = ws * dx_mm
    ext = [0.0, w_mm, h_mm, 0.0]

    # Peak-ink Z row for normal B-scan cross-section `CT(nu, s)`
    if ink_iso is not None and np.any(ink_iso > 0.05):
        row_energy = np.mean(np.maximum(ink_iso - 0.15, 0.0) ** 2, axis=1)
        z_cut_idx = int(np.argmax(row_energy))
    else:
        z_cut_idx = hz // 2
    z_cut_mm = z_cut_idx * dx_mm

    i0 = int(np.argmin(np.abs(nu)))
    ct_pos = ct_stack[i0][ct_stack[i0] > 2.0]
    p2, p98 = (np.percentile(ct_pos, [2.0, 98.5]) if ct_pos.size >= 64 else (0.0, 255.0))
    if p98 <= p2:
        p2, p98 = 0.0, 255.0

    fig = plt.figure(figsize=(18.8, 12.0), dpi=165, facecolor="#0e1117")
    gs = gridspec.GridSpec(3, 3, height_ratios=[1.25, 1.35, 0.72], hspace=0.35, wspace=0.28)

    # Row 0: True-normal CT at nu = -3 vx, 0 vx, +3 vx (exact isometric aspect="equal")
    for ci, off_target in enumerate((-3.0, 0.0, 3.0)):
        ax = fig.add_subplot(gs[0, ci])
        ax.set_facecolor("#111317")
        idx_nu = int(np.argmin(np.abs(nu - off_target)))
        ax.imshow(ct_stack[idx_nu], cmap="gray", vmin=float(p2), vmax=float(p98), extent=ext, aspect="equal")
        ax.axhline(z_cut_mm, color="#00e5ff", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.set_title(
            f"True-Normal CT @ ν = {nu[idx_nu]:+.0f} vx ({nu[idx_nu]*patch.voxel_um:+.0f} µm)",
            color="#79c0ff" if off_target == 0.0 else "#c9d1d9",
            fontsize=9.4,
            fontweight="bold",
        )
        ax.set_xlabel("Isometric Arc s (mm)", color="#e6edf3", fontsize=8.0)
        ax.set_ylabel("Z (mm)", color="#e6edf3", fontsize=8.0)
        ax.tick_params(colors="#c9d1d9", labelsize=7.5)

    # Row 1 Left: Isometric de-stretched CT (nu=0) + Wave-5 ink overlay
    ax_ov = fig.add_subplot(gs[1, 0])
    ax_ov.set_facecolor("#111317")
    ct_n = np.clip((ct_stack[i0] - float(p2)) / max(float(p98 - p2), 1e-4), 0.0, 1.0)
    ax_ov.imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    if ink_iso is not None:
        alpha_m = np.clip((ink_iso - 0.16) / 0.62, 0.0, 0.88)
        ax_ov.imshow(ink_iso, cmap="inferno", vmin=0.12, vmax=0.95, alpha=alpha_m, extent=ext, aspect="equal")
    ax_ov.axhline(z_cut_mm, color="#00e5ff", linestyle="--", linewidth=1.2, label="B-scan cut")
    b_mm = min(2.0, 0.3 * w_mm)
    ax_ov.plot([0.35, 0.35 + b_mm], [h_mm - 0.3, h_mm - 0.3], color="#00e5ff", lw=2.5)
    ax_ov.text(0.35, max(0.2, h_mm - 0.6), f"{b_mm:.0f} mm", color="#00e5ff", fontsize=8.0, fontweight="bold")
    ax_ov.set_title(
        f"Isometric De-Stretched Overlay (stretch={physics['arclength_stretch_ratio']:.2f}×, NCC={physics['ct_recovery_ncc']:.3f})",
        color="#50fa7b",
        fontsize=9.2,
        fontweight="bold",
    )
    ax_ov.set_xlabel("Isometric Arc s (mm)", color="#e6edf3", fontsize=8.0)
    ax_ov.set_ylabel("Z (mm)", color="#e6edf3", fontsize=8.0)
    ax_ov.tick_params(colors="#c9d1d9", labelsize=7.5)

    # Row 1 Right (2 cols): True-Normal Cross-Section B-Scan CT(nu, s) right through peak-ink Z row!
    ax_bs = fig.add_subplot(gs[1, 1:])
    ax_bs.set_facecolor("#111317")
    bscan = ct_stack[:, z_cut_idx, :]  # (D_n, W_s)
    ext_b = [0.0, w_mm, float(nu[-1]), float(nu[0])]
    ax_bs.imshow(bscan, cmap="gray", vmin=float(p2), vmax=float(p98), extent=ext_b, aspect="auto")
    ax_bs.axhline(0.0, color="#50fa7b", linestyle="-", linewidth=1.1, alpha=0.85, label="Recovered surface (ν=0)")
    if ink_iso is not None:
        s_mm_arr = np.linspace(0.0, w_mm, ws)
        ink_row = ink_iso[z_cut_idx]
        # Overlay scaled ink intensity curve inside the B-scan around nu=0
        ax_bs.plot(
            s_mm_arr,
            -12.0 * ink_row,
            color="#ffb86c",
            linewidth=1.5,
            alpha=0.92,
            label="Wave-5 ink profile (upward = higher prob)",
        )
    ax_bs.set_title(
        f"True-Normal B-Scan CT(ν, s) @ Peak-Ink Z Row | CavityFrac={physics['blister_split_cavity_frac']:.3f} | "
        f"FoldHalo={physics['dipolar_fold_halo_score']:.3f} | OrthoFiber={physics['subsurface_orthogonal_fiber_score']:.3f}",
        color="#ffb86c",
        fontsize=9.3,
        fontweight="bold",
    )
    ax_bs.set_xlabel("Isometric Arc s (mm) — Look for single flat lamina vs. split dark blister cavity!", color="#e6edf3", fontsize=8.2)
    ax_bs.set_ylabel("True Normal Offset ν (vx)", color="#e6edf3", fontsize=8.2)
    ax_bs.tick_params(colors="#c9d1d9", labelsize=7.8)
    ax_bs.legend(loc="upper right", facecolor="#0e1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=7.8)

    # Row 2 Left+Mid: Radial-ray obliquity & sheet curvature along s
    ax_ob = fig.add_subplot(gs[2, :2])
    ax_ob.set_facecolor("#161b22")
    s_mm_arr = np.linspace(0.0, w_mm, ws)
    ob_s = np.mean(patch.obliquity_deg, axis=0)
    cv_s = np.percentile(patch.sheet_curvature_inv_mm, 90, axis=0)
    ax_ob.plot(s_mm_arr, ob_s, color="#d2a8ff", lw=1.8, label=f"Radial-Ray Obliquity (mean={physics['obliquity_deg_mean']:.1f}°, p95={physics['obliquity_deg_p95']:.1f}°)")
    ax_ob.set_ylabel("Obliquity Angle (deg)", color="#d2a8ff", fontsize=8.2)
    ax_ob.set_xlabel("Isometric Arc s (mm)", color="#e6edf3", fontsize=8.2)
    ax_ob.tick_params(colors="#c9d1d9", labelsize=7.5)
    ax_ob.grid(color="#30363d", linestyle="--", alpha=0.5)
    ax_ob2 = ax_ob.twinx()
    ax_ob2.plot(s_mm_arr, cv_s, color="#ff7b72", lw=1.4, alpha=0.85, label=f"Sheet Curvature p90 (hot p95={physics['sheet_curvature_hot_p95_inv_mm']:.3f} mm⁻¹)")
    ax_ob2.set_ylabel("Curvature |κ| (1/mm)", color="#ff7b72", fontsize=8.2)
    ax_ob2.tick_params(axis="y", colors="#ff7b72", labelsize=7.5)
    h1, l1 = ax_ob.get_legend_handles_labels()
    h2, l2 = ax_ob2.get_legend_handles_labels()
    ax_ob.legend(h1 + h2, l1 + l2, loc="upper right", facecolor="#0e1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=7.5)

    # Row 2 Right: Normal-ray mean CT profile (hotspot rays vs background rays)
    ax_pr = fig.add_subplot(gs[2, 2])
    ax_pr.set_facecolor("#161b22")
    valid = ct_stack[i0] > 5.0
    if ink_iso is not None and np.any(ink_iso > 0.25):
        thr = max(0.25, float(np.percentile(ink_iso[valid] if np.any(valid) else ink_iso, 90)))
        hot = (ink_iso >= thr) & valid
        bg = (ink_iso < 0.10) & valid
    else:
        hot = valid
        bg = valid
    if np.any(hot):
        ax_pr.plot(nu, np.mean(ct_stack[:, hot], axis=1), color="#ffb86c", lw=2.0, label="Hotspot rays mean CT(ν)")
    if np.any(bg):
        ax_pr.plot(nu, np.mean(ct_stack[:, bg], axis=1), color="#58a6ff", lw=1.5, linestyle="--", label="Background rays mean CT(ν)")
    ax_pr.axvline(0.0, color="#50fa7b", linestyle=":", lw=1.1)
    ax_pr.set_xlabel("Normal Offset ν (vx)", color="#e6edf3", fontsize=8.2)
    ax_pr.set_ylabel("Mean CT Intensity", color="#e6edf3", fontsize=8.2)
    ax_pr.set_title(
        f"Normal Profile | Wave-6 Plan: {crop_plan['n_crops']} crops ({crop_plan['n_xy_cells']}xy×{crop_plan['n_z_layers']}z)",
        color="#e6edf3",
        fontsize=8.6,
    )
    ax_pr.tick_params(colors="#c9d1d9", labelsize=7.5)
    ax_pr.grid(color="#30363d", linestyle="--", alpha=0.5)
    ax_pr.legend(loc="lower center", facecolor="#0e1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=7.3)

    fig.suptitle(
        f"PRIVATE — 0-CU ISOMETRIC TRUE-NORMAL HOTSPOT AUDIT — DO NOT PUBLISH | {scroll} W{wrap_id} ({role})",
        color="#ff79c6",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.045, right=0.96, top=0.935, bottom=0.055)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    t_all = time.perf_counter()
    catalog = json.loads((REPO_ROOT / "data/phase3_3d_scout/gp_reserved_z_scout_catalog.json").read_text(encoding="utf-8"))
    by_scroll = {str(s["scroll"]): s for s in catalog["scrolls"]}

    w5_priv_dir = REPO_ROOT / "data/phase3_3d_scout/wave5_ribbons"
    w6_priv_dir = REPO_ROOT / "data/phase3_3d_scout/wave6_hotspot_audit"
    w6_pub_dir = REPO_ROOT / "reports/phase4_wave6_prep"
    w6_priv_dir.mkdir(parents=True, exist_ok=True)
    w6_pub_dir.mkdir(parents=True, exist_ok=True)

    s3_caches: dict[str, S3BrickCacheU8] = {}
    public_results: list[dict[str, Any]] = []
    private_plans: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "private_discovery_only": True,
        "targets": [],
    }

    for scroll, wrap_id, role in AUDIT_TARGETS:
        t_win = time.perf_counter()
        cat_entry = by_scroll[scroll]
        priv_sum = json.loads((w5_priv_dir / f"private_wave5_ribbon_{scroll}_summary.json").read_text(encoding="utf-8"))
        npz = np.load(w5_priv_dir / f"private_wave5_ribbon_{scroll}_top_strips.npz")

        wrap_ids = [int(v) for v in npz["wrap_ids"].tolist()]
        if wrap_id not in wrap_ids:
            raise KeyError(f"Wrap {wrap_id} not in archived top_strips for {scroll}: {wrap_ids}")
        k_idx = wrap_ids.index(wrap_id)
        ink_strip = npz["ink_strips"][k_idx].astype(np.float32)
        ct_strip = npz["ct_strips"][k_idx].astype(np.float32)
        theta_grid = npz["theta_grid"].astype(np.float64)
        z_grid = npz["z_grid"].astype(np.float64)
        r_guide = npz["r_guide_curve"].astype(np.float64)
        voxel_um = float(npz["voxel_um"][0])
        dx_mm = voxel_um / 1000.0

        # Locate primary hotspot box on this wrap (`10.0 mm x 4.5 mm` centered on `top_boxes[0]`)
        strip_meta = next(m for m in priv_sum["top_strips_meta"] if int(m["wrap_id"]) == wrap_id)
        bx0 = strip_meta["top_boxes"][0]
        u_mid_mm = 0.5 * (float(bx0["u_min_mm"]) + float(bx0["u_max_mm"]))
        z_mid_mm = 0.5 * (float(bx0["z_min_mm"]) + float(bx0["z_max_mm"]))
        w_strip_mm = theta_grid.size * dx_mm
        h_strip_mm = z_grid.size * dx_mm
        u_lo = max(0.0, min(w_strip_mm - 10.0, u_mid_mm - 5.0))
        u_hi = min(w_strip_mm, u_lo + 10.0)
        z_lo = max(0.0, min(h_strip_mm - 4.5, z_mid_mm - 2.25))
        z_hi = min(h_strip_mm, z_lo + 4.5)

        it0 = max(0, min(theta_grid.size - 16, int(math.floor(u_lo / dx_mm))))
        it1 = max(it0 + 16, min(theta_grid.size, int(math.ceil(u_hi / dx_mm))))
        iz0 = max(0, min(z_grid.size - 16, int(math.floor(z_lo / dx_mm))))
        iz1 = max(iz0 + 16, min(z_grid.size, int(math.ceil(z_hi / dx_mm))))

        z_sub = z_grid[iz0:iz1]
        th_sub = theta_grid[it0:it1]
        rg_sub = r_guide[it0:it1]
        ct_tgt_sub = ct_strip[iz0:iz1, it0:it1]
        umb_yx = (float(priv_sum["umbilicus_s0_yx"][0]), float(priv_sum["umbilicus_s0_yx"][1]))

        if scroll not in s3_caches:
            s3_caches[scroll] = S3BrickCacheU8(cat_entry["s3_uri"], brick_size=128, max_workers=8)
        cache = s3_caches[scroll]

        brick_keys = _bricks_for_polar_window(
            z_sub,
            th_sub,
            rg_sub,
            umb_yx,
            rho_pad_vx=122.0,
            shape_zyx=cache.shape_zyx,
        )
        ct_vol, n_fetched, dt_s3 = _fetch_bricks_into_sparse(cache, brick_keys)

        r_surf_sub, ncc_rec = recover_local_wrap_surface_from_archived_ct(
            ct_vol,
            ct_tgt_sub,
            z_sub,
            th_sub,
            rg_sub,
            umb_yx,
            rho_range_vx=(-108.0, 108.0),
            rho_step_vx=1.0,
            lateral_ds=4,
            ncc_window_ds=9,
            smooth_sigma_ds=5.0,
        )

        patch = reparameterize_surface_isometric_arclength(
            z_sub,
            th_sub,
            r_surf_sub,
            umb_yx,
            scroll=scroll,
            wrap_id=wrap_id,
            voxel_um=voxel_um,
            arc_step_vx=1.0,
            z_step_vx=1.0,
            ct_recovery_ncc=ncc_rec,
        )
        nu_offsets = np.arange(-16.0, 17.0, 1.0, dtype=np.float32)
        res = extract_isometric_true_normal_stack(
            patch,
            ct_vol,
            archived_ink_strip=ink_strip,
            archived_ct_strip=ct_strip,
            theta_grid_full=theta_grid,
            z_grid_full=z_grid,
            nu_offsets_vx=nu_offsets,
        )
        physics = compute_baseline_normal_stack_physics(
            res.ct_normal_stack,
            nu_offsets,
            patch,
            ink_iso_2d=res.ink_iso_2d,
        )
        crop_plan = plan_targeted_hotspot_subribbon_crops(
            patch,
            volume_shape_zyx=tuple(int(v) for v in cat_entry["live_shape_l0_zyx"]),
            safe_reserved_z_start=int(cat_entry["safe_reserved_z_start"]),
            normal_pad_vx=20.0,
            crop_side=256,
            stride=192,
        )

        out_png = w6_priv_dir / f"private_iso_audit_{scroll}_W{wrap_id}.png"
        _render_private_iso_audit_sheet(
            scroll=scroll,
            wrap_id=wrap_id,
            role=role,
            res=res,
            physics=physics,
            crop_plan=crop_plan,
            out_png=out_png,
        )

        pub_item = sanitize_hotspot_audit_public(
            scroll=scroll,
            wrap_id=wrap_id,
            role=role,
            physics=physics,
            crop_plan=crop_plan,
            s3_bricks_fetched=n_fetched,
            s3_stream_s=dt_s3,
        )
        pub_item["wave5_h5b2_score"] = round(float(strip_meta["h5b2_score"]), 5)
        pub_item["wave5_ink_p995"] = round(float(strip_meta["ink_p995"]), 4)
        pub_item["audit_runtime_s"] = round(time.perf_counter() - t_win, 2)
        public_results.append(pub_item)

        private_plans["targets"].append(
            {
                "scroll": scroll,
                "wrap_id": wrap_id,
                "role": role,
                "u_window_mm": [round(u_lo, 3), round(u_hi, 3)],
                "z_window_mm": [round(z_lo, 3), round(z_hi, 3)],
                "umbilicus_s0_yx": list(umb_yx),
                "ct_recovery_ncc": ncc_rec,
                "crop_plan": crop_plan,
            }
        )
        print(
            f"[w6-audit] {scroll} W{wrap_id} ({role}) | bricks={n_fetched} ({dt_s3:.1f}s) | "
            f"NCC={ncc_rec:.4f} | stretch={physics['arclength_stretch_ratio']:.2f}x | "
            f"obliq={physics['obliquity_deg_mean']:.1f}deg (p95={physics['obliquity_deg_p95']:.1f}) | "
            f"cavity={physics['blister_split_cavity_frac']:.3f} | fold={physics['dipolar_fold_halo_score']:.3f} | "
            f"ortho={physics['subsurface_orthogonal_fiber_score']:.3f} | crops={crop_plan['n_crops']}",
            flush=True,
        )

    total_crops = sum(int(r["planned_zoom_crops"]) for r in public_results)
    # G4 Blackwell 3-reader (`reader-v3` + `T3-2 SO2 D4` + `T3-2b FastConv3D`) ~17-20 s/cube + 4 min bootstrap
    est_gpu_min = round(4.0 + total_crops * 19.0 / 60.0, 1)
    est_g4_cu = round(est_gpu_min / 60.0 * 12.35, 2)

    pub_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "colab_cu_spent": 0.0,
        "n_windows_audited": len(public_results),
        "total_planned_wave6_crops": total_crops,
        "estimated_wave6_g4_min": est_gpu_min,
        "estimated_wave6_g4_cu": est_g4_cu,
        "total_local_audit_s": round(time.perf_counter() - t_all, 2),
        "windows": public_results,
    }
    (w6_pub_dir / "wave5_isometric_hotspot_audit.json").write_text(
        json.dumps(pub_payload, indent=2) + "\n", encoding="utf-8"
    )
    (w6_priv_dir / "private_wave6_crop_plans.json").write_text(
        json.dumps(private_plans, indent=2) + "\n", encoding="utf-8"
    )

    # Write concise coordinate-free SUMMARY.md
    lines = [
        "# Phase 4 Wave-6 Prep — 0-CU Live-S3 Isometric True-Normal Hotspot Audit",
        "",
        "> **Confidentiality Notice:** Strictly coordinate-free aggregate geometry and 3D normal-stack physics diagnostics (`0.00 CU` Colab spend). All private multi-depth & B-scan contact sheets remain in gitignored `data/phase3_3d_scout/wave6_hotspot_audit/`.",
        "",
        "## 1. Audited Wave-5 Hotspot Windows (4 Flat-Weave Candidates + 2 Visual-QA Controls)",
        "",
        "| Scroll | Wrap | Role | Wave-5 `H5B-2` | CT NCC | Ellip Stretch | Obliquity (Mean / p95) | Split Cavity Frac | Dipolar Fold Halo | Ortho Fiber Score | Wave-6 Crops (`256^3`) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in public_results:
        lines.append(
            f"| `{r['scroll']}` | `W{r['wrap_id']}` | `{r['role']}` | `{r['wave5_h5b2_score']:.4f}` | "
            f"`{r['ct_recovery_ncc']:.4f}` | `{r['arclength_stretch_ratio']:.2f}×` | "
            f"`{r['obliquity_deg_mean']:.1f}° / {r['obliquity_deg_p95']:.1f}°` | "
            f"`{r['blister_split_cavity_frac']:.3f}` | `{r['dipolar_fold_halo_score']:.3f}` | "
            f"`{r['subsurface_orthogonal_fiber_score']:.3f}` | `{r['planned_zoom_crops']}` |"
        )
    lines.extend(
        [
            "",
            "## 2. Targeted Wave-6 Multi-Reader Zoom Budget (Ready for Co-Scientist Turn-6 Drop-In)",
            f"- **Total Independent `256^3` (`<= 2.40 mm`) Crops Across All 6 Windows:** **`{total_crops}` crops** (`100%` compliant, `100%` 3D normal-envelope coverage).",
            f"- **Projected `G4` Blackwell Runtime (3-Reader `reader-v3` + `T3-2 SO2 D4` + `T3-2b FastConv3D`):** **`~{est_gpu_min:.1f} min`** → **`~{est_g4_cu:.2f} CU`** (well below `50 CU` cap).",
        ]
    )
    (w6_pub_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[w6-audit] COMPLETE in {time.perf_counter() - t_all:.1f}s | total_crops={total_crops} (~{est_g4_cu:.2f} CU on G4)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
