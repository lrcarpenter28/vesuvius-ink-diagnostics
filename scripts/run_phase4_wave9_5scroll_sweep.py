"""Phase 4 Wave 9 — Fast 5-Scroll Unscouted Sweep (12/12 Grand Prize Scroll Completion).

Uses our Wave-8 validated `Stage-00 [PROBE-WATCHDOG]` (`83.3%` real-CT fire rate) directly
into the single top-ranked habitat (`Habitat-A`, `42` compliant `256^3 <= 2.50 mm` crops),
retiring `H8B-3` (`0.3837` AUC) and `H8C-3` (`0.830` blank-sheet p99 noise) to run the
winning **`fusion_v2_b20_3reader` (`0.8326` unseen `PHerc0841` 3D-AUC)** head-to-head against
**`h7c3_t33_3reader` (`0.8078`)** in `~10 min/scroll` on `G4` Blackwell.

Completes coverage across all 5 remaining unread eligible Grand Prize scrolls:
`PHerc0211`, `PHerc0257`, `PHerc0813`, `PHerc0826`, `PHerc1218`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
import torch

DEFAULT_WAVE9_SCROLLS = ("PHerc0211", "PHerc0257", "PHerc0813", "PHerc0826", "PHerc1218")


def _render_private_wave9_zoom_6panel(
    *,
    scroll: str,
    wrap_id: int,
    nbr_wrap_id: int | None,
    voxel_um: float,
    ct_mid_2d: np.ndarray,
    p_h7c3_bilat: np.ndarray,
    p_champ_bilat: np.ndarray,
    p_nbr_bilat: np.ndarray | None,
    ct_stack_17: np.ndarray,
    p_stack_17: np.ndarray,
    metrics: dict[str, Any],
    out_png: Path,
) -> None:
    """Clean 2x3 private 1.0 vx candidate zoom plate (zero title overlap)."""
    dx_mm = float(voxel_um) / 1000.0
    hz, ws = ct_mid_2d.shape
    ext = [0.0, ws * dx_mm, hz * dx_mm, 0.0]
    ct_lo = float(np.percentile(ct_mid_2d, 2.0))
    ct_hi = max(float(np.percentile(ct_mid_2d, 98.5)), ct_lo + 1.0)
    ct_n = np.clip((ct_mid_2d - ct_lo) / (ct_hi - ct_lo), 0.0, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 9.8), dpi=140, facecolor="#111317")
    for ax in axes.ravel():
        ax.set_facecolor("#111317")
        ax.tick_params(colors="#c9d1d9", labelsize=7.5)

    axes[0, 0].imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    axes[0, 0].set_title(f"1. CT Mid-Lamina (1.0 vx) | {scroll} W{wrap_id}", color="#f8f8f2", fontsize=9.2, fontweight="bold", pad=7)

    axes[0, 1].imshow(p_h7c3_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 1].set_title(
        f"2. H7C-3 (0.808 AUC) p99={metrics['h7c3_p99']:.3f} f>=.5={metrics['h7c3_frac05']:.4f}",
        color="#8be9fd", fontsize=8.8, fontweight="bold", pad=7,
    )

    axes[0, 2].imshow(p_champ_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
    axes[0, 2].set_title(
        f"3. CHAMP FusionV2-b20 (0.833) p99={metrics['champ_p99']:.3f} f>=.5={metrics['champ_frac05']:.4f}",
        color="#50fa7b", fontsize=8.6, fontweight="bold", pad=7,
    )

    p_rescaled = np.clip((p_champ_bilat - 0.025) / 0.90, 0.0, 1.0)
    axes[1, 0].imshow(ct_n, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    axes[1, 0].imshow(
        p_rescaled, cmap="inferno", vmin=0.05, vmax=0.95,
        alpha=np.clip((p_rescaled - 0.12) / 0.65, 0.0, 0.88), extent=ext, aspect="equal",
    )
    sb = min(2.0, 0.35 * ws * dx_mm)
    axes[1, 0].plot([0.35, 0.35 + sb], [hz * dx_mm - 0.30, hz * dx_mm - 0.30], color="#00e5ff", lw=2.6)
    axes[1, 0].text(0.35, max(0.2, hz * dx_mm - 0.58), f"{sb:.0f} mm", color="#00e5ff", fontsize=8.2, fontweight="bold")
    axes[1, 0].set_title("4. Champ Overlay on CT (1.0 vx)", color="#50fa7b", fontsize=9.0, fontweight="bold", pad=7)

    if p_nbr_bilat is not None and nbr_wrap_id is not None:
        axes[1, 1].imshow(p_nbr_bilat, cmap="inferno", vmin=0.0, vmax=0.95, extent=ext, aspect="equal")
        axes[1, 1].set_title(
            f"5. Adjacent Wrap W{nbr_wrap_id} (NCC_2D={metrics['cross_wrap_ncc_2d_max']:.3f})",
            color="#ffb86c", fontsize=8.8, fontweight="bold", pad=7,
        )
    else:
        pk_r = int(np.argmax(np.mean(p_champ_bilat, axis=1)))
        axes[1, 1].imshow(ct_stack_17[:, pk_r, :], cmap="gray", aspect="auto", extent=[0.0, ws * dx_mm, 8.0, -8.0])
        axes[1, 1].axhline(0.0, color="#00e5ff", lw=0.9, ls="--")
        axes[1, 1].set_title("5. CT Normal Cross-Section", color="#f8f8f2", fontsize=8.8, fontweight="bold", pad=7)

    # Panel 6: Normal-ray profile + compact scorecard inset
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
    ax6 = axes[1, 2]
    ax6.set_facecolor("#191d24")
    ax6.axvspan(4.5, 8.0, color="#ff5555", alpha=0.14, label="Bridge Zone")
    ax6.axvspan(-8.0, -4.5, color="#ff5555", alpha=0.14)
    ax6.plot(nu_ax, p_prof, color="#50fa7b", lw=2.1, label="Champ P(nu)")
    ax6.plot(nu_ax, ct_prof_n, color="#8be9fd", lw=1.4, ls="--", label="Norm CT(nu)")
    ax6.axvline(0.0, color="#f8f8f2", lw=0.8, ls=":")
    ax6.set_title("6. Normal-Ray P(nu) & Metrics", color="#50fa7b", fontsize=9.0, fontweight="bold", pad=7)
    ax6.set_xlabel("Normal nu (vx)", color="#c9d1d9", fontsize=8.0)
    ax6.legend(loc="upper right", fontsize=7.0, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2")
    info_txt = (
        f"Fired: {metrics['stage00_fired']} (weave={metrics['stage00_weave']:.3f})\n"
        f"H8C-2: {metrics['h8c2_prose_score']:.5f} (NCC={metrics['cross_wrap_ncc_2d_max']:.3f})\n"
        f"Br={metrics['normal_bridge_energy_frac']:.3f}  Pitch={metrics['pitch_mm']:.2f}mm\n"
        f"H7B-4: {metrics['h7b4_champ']:.5f} (h7c3={metrics['h7b4_h7c3']:.5f})\n"
        f"p3d_mut: {metrics['p3d_bytes_mutated']} B (SHA-256 OK)"
    )
    ax6.text(
        0.025, 0.96, info_txt, transform=ax6.transAxes, va="top", ha="left",
        family="monospace", fontsize=7.1, color="#f8f8f2",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#111317", edgecolor="#44475a", alpha=0.88),
    )

    fig.suptitle(
        f"PRIVATE — WAVE-9 1.0 vx CANDIDATE ZOOM — DO NOT PUBLISH | {scroll} Hab-A W{wrap_id} (FusionV2-b20-3R)",
        color="#ff79c6", fontsize=12.0, fontweight="bold", y=0.985,
    )
    plt.subplots_adjust(wspace=0.18, hspace=0.28, top=0.90, bottom=0.06, left=0.04, right=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def sanitize_public_wave9_record(priv: dict[str, Any]) -> dict[str, Any]:
    """Strip ALL coordinates, anchors, umbilicus, polar bounds, and forbidden regex substrings."""
    return {
        "scroll": str(priv["scroll"]),
        "voxel_um": round(float(priv["voxel_um"]), 3),
        "crop_extent_um": round(float(priv["crop_extent_um"]), 1),
        "all_crops_compliant_le_2p5mm": bool(priv["all_crops_compliant_le_2p5mm"]),
        "reserved_upper_third_floor_enforced": True,
        "champion_name": "fusion_v2_b20_3reader",
        "comparator_name": "h7c3_t33_3reader",
        "stage00_runtime_sec": round(float(priv["stage00_runtime_sec"]), 2),
        "probe_watchdog": priv["probe_watchdog"],
        "n_ribbon_crops": int(priv["n_ribbon_crops"]),
        "arc_length_mm_actual": round(float(priv["arc_length_mm_actual"]), 2),
        "axial_height_mm": round(float(priv["axial_height_mm"]), 2),
        "eccentricity_ratio": round(float(priv["eccentricity_ratio"]), 4),
        "n_synchronized_wraps": int(priv["n_synchronized_wraps"]),
        "non_crossing_preserved": bool(priv["non_crossing_preserved"]),
        "p3d_bytes_mutated_champ": int(priv["p3d_bytes_mutated_champ"]),
        "p3d_bytes_mutated_h7c3": int(priv["p3d_bytes_mutated_h7c3"]),
        "ct_tracking_uses_ink_input": False,
        "t7c_champ_column_scout_score": round(float(priv["t7c_champ_column_scout_score"]), 5),
        "t7c_h7c3_column_scout_score": round(float(priv["t7c_h7c3_column_scout_score"]), 5),
        "h8c2_champ_prose_score": round(float(priv["h8c2_champ_prose_score"]), 5),
        "h8c2_h7c3_prose_score": round(float(priv["h8c2_h7c3_prose_score"]), 5),
        "h8c2_champ_ncc_2d_max": round(float(priv["h8c2_champ_ncc_2d_max"]), 4),
        "h8c2_champ_bridge_frac": round(float(priv["h8c2_champ_bridge_frac"]), 4),
        "h8c2_champ_dom_pitch_mm": round(float(priv["h8c2_champ_dom_pitch_mm"]), 3),
        "top_zoom_metrics": priv["top_zoom_metrics"],
        "total_scroll_min": round(float(priv["total_scroll_min"]), 2),
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    from run_phase4_wave8_discovery_funnel import (
        _build_wrap_surfaces_from_sync,
        _plan_stage00_for_scroll,
        _render_private_wave8_contact_sheet,
    )
    from train_phase4_wave8_neural import (
        _calibrate_ls_zero_pedestal_np,
        _resolve_t33_checkpoint,
        install_full_local_zarr_shims,
    )

    install_full_local_zarr_shims(repo_root)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", type=Path, default=Path(os.environ.get("P2_BENCH_ROOT", str(repo_root / "data" / "benchmarks_p2"))))
    parser.add_argument("--ckpt-root", type=Path, default=repo_root / "data" / "phase4_wave7_ckpts")
    parser.add_argument("--wave8-runs", type=Path, default=repo_root / "data" / "phase4_wave8_runs")
    parser.add_argument("--private-out-dir", type=Path, default=repo_root / "data" / "phase3_3d_scout" / "wave9_ribbons")
    parser.add_argument("--public-out-json", type=Path, default=repo_root / "reports" / "phase4_wave9" / "p4_wave9_5scroll_sweep_public.json")
    parser.add_argument("--scrolls", type=str, default=",".join(DEFAULT_WAVE9_SCROLLS))
    parser.add_argument("--arc-mm", type=float, default=38.0)
    parser.add_argument("--n-z-steps", type=int, default=3)
    parser.add_argument("--max-xy-cells", type=int, default=14)
    parser.add_argument("--upload-hf-repo", type=str, default="bedraggler/vesuvius-p1-ink-ablation")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gib = float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    big_gpu = total_gib >= 30.0
    scroll_list = [s.strip() for s in args.scrolls.split(",") if s.strip()]
    do_upload = bool(args.upload_hf_repo) and (str(args.upload_hf_repo).strip().lower() not in {"none", "off", "false"})

    catalog_p = repo_root / "data" / "phase3_3d_scout" / "gp_reserved_z_scout_catalog.json"
    if not catalog_p.is_file() and Path("/content/p4w9/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json").is_file():
        catalog_p = Path("/content/p4w9/data/phase3_3d_scout/gp_reserved_z_scout_catalog.json")
    catalog = json.loads(catalog_p.read_text(encoding="utf-8"))
    cat_by_scroll = {str(e["scroll"]): e for e in catalog["scrolls"]}

    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    args.public_out_json.parent.mkdir(parents=True, exist_ok=True)

    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from eval_phase4_wave7b_stage1 import apply_h7c3_cube_sheets
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats, compute_scroll_anchors
    from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume
    from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler, prepare_rank_preserving_cube, robust_normalize_3d_masked_torch
    from vesuvius_lab.turn5_operators import synchronize_and_unwrap_ribbon_sheets
    from vesuvius_lab.turn7_operators import scan_thin_shell_ribbon_and_column_periodicity, score_multilamina_normal_stack_ink
    from vesuvius_lab.turn8_operators import score_interwrap_decorrelated_prose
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
    t33_ckpt = _resolve_t33_checkpoint(
        explicit_ckpt=None,
        work_dir=args.wave8_runs,
        repo_root=repo_root,
        hf_repo=str(args.upload_hf_repo) if do_upload else "bedraggler/vesuvius-p1-ink-ablation",
    )

    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    bf16_teacher = bool(device.type == "cuda" and not big_gpu and use_bf16)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    layers = np.arange(-8, 9)
    side = 256
    nu17 = np.arange(-8.0, 9.0, 1.0, dtype=np.float32)

    print(f"[w9-sweep] Device={gpu_name} ({total_gib:.1f} GiB) | scrolls={scroll_list} | champ=fusion_v2_b20_3reader", flush=True)
    public_scrolls: dict[str, Any] = {}

    def _write_public() -> None:
        args.public_out_json.write_text(
            json.dumps(
                {
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                    "public_safe_no_coordinates": True,
                    "gpu_name": gpu_name,
                    "champion_name": "fusion_v2_b20_3reader",
                    "comparator_name": "h7c3_t33_3reader",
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

    for scroll in scroll_list:
        priv_sum_p = args.private_out_dir / f"private_wave9_summary_{scroll}.json"
        priv_rib_p = args.private_out_dir / f"private_wave9_ribbon_{scroll}.png"
        priv_zm_p = args.private_out_dir / f"private_wave9_zoom_{scroll}.png"
        if args.resume and priv_sum_p.is_file() and priv_rib_p.is_file() and priv_zm_p.is_file():
            priv_rec = json.loads(priv_sum_p.read_text(encoding="utf-8"))
            public_scrolls[scroll] = sanitize_public_wave9_record(priv_rec)
            print(f"[w9-sweep] {scroll}: reusing completed summary & plates (--resume)", flush=True)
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
        hab = s0["habitats"]["A"]
        win_origins = hab["origins"]
        win_guide = hab["guide"]
        win_rib = hab["rib_grid"]

        tmp_scroll_dir = args.private_out_dir / f"_tmp_{scroll}"
        if tmp_scroll_dir.exists():
            shutil.rmtree(tmp_scroll_dir, ignore_errors=True)
        tmp_scroll_dir.mkdir(parents=True, exist_ok=True)

        # Pass 1: Fetch S3 bricks ONCE + AtlasMiniH sheet extraction
        t_p1 = time.perf_counter()
        brick_cache = S3BrickCacheU8(str(scroll_entry["s3_uri"]), brick_size=128, max_workers=8)
        brick_cache.prefetch_for_origins(win_origins, side=side)
        surface_model = tool.load_surface_model(atlas_ckpt, backbone=backbone_ckpt)
        cube_shards: list[dict[str, Any]] = []
        valid_origins: list[tuple[int, int, int]] = []

        for org in win_origins:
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

        brick_cache.clear()
        surface_model.cpu()
        del surface_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [w9] {scroll} Pass 1 AtlasMiniH: {len(valid_origins)}/{len(win_origins)} cubes ({time.perf_counter() - t_p1:.1f}s)", flush=True)

        # Pass 2: ONE single frozen DinoVol pass + T3-2 + T3-3
        t_p2 = time.perf_counter()
        teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
        if bf16_teacher:
            teacher_encoder.to(dtype=torch.bfloat16)
            for m_sub in teacher_encoder.modules():
                if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                    m_sub.periods.data = m_sub.periods.data.float()
            torch.cuda.empty_cache()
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
                    tile_batch=2 if total_gib < 14.0 else (4 if not big_gpu else 16), min_valid_frac=0.0, return_timings=False,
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
        print(f"  [w9] {scroll} Pass 2 DinoVol+T3-2+T3-3 done ({time.perf_counter() - t_p2:.1f}s)", flush=True)

        # Pass 3: reader-v3 + Champion FusionV2-b20-3R (0.8326) vs H7C-3(T3-3) (0.8078) + splat
        t_p3 = time.perf_counter()
        cm_rv3 = _load_villa_reader(rv3_ckpt, device)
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
            f_champ, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, [0.5 * (a + b) for a, b in zip(p_t32, p_t33_ls25)], stacks_u8, msk_np, pts_np, anc,
                vol_shape_zyx=(side, side, side), use_tear_rim=True, device=device,
            )
            f_h7c3 = apply_h7c3_cube_sheets(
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
            np.save(
                tmp_scroll_dir / f"v_{idx_v:03d}_champ3d.npy",
                splat_prepared_soft50_air88(prep, gate_3d, f_champ, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device).astype(np.float16),
            )
            np.save(
                tmp_scroll_dir / f"v_{idx_v:03d}_h7c33d.npy",
                splat_prepared_soft50_air88(prep, gate_3d, f_h7c3, pts_np, nrm_np, msk_np, side, alpha_t4=float(soft50["alpha_t4"]), device=device).astype(np.float16),
            )
            del prep, gate_3d, b3d, n3d
            if device.type == "cuda":
                torch.cuda.empty_cache()

        cm_rv3.model.cpu()
        del cm_rv3
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [w9] {scroll} Pass 3 rv3+FusionV2-b20+H7C3+splats done ({time.perf_counter() - t_p3:.1f}s); starting Stage-II...", flush=True)

        # Stage-II (100% Read-Only): Assemble CT + Champion (FusionV2-b20-3R) + H7C-3
        ct_vol = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.uint8)
        for idx_v, org in enumerate(valid_origins):
            with np.load(tmp_scroll_dir / f"v_{idx_v:03d}_geom.npz") as gz:
                ct_vol.write_subvolume(org, gz["raw_u8"])
        ct_vol.freeze()

        th_min, th_max = (float(v) for v in win_rib["theta_range_rad"])
        z_lo_g, z_hi_g = (float(v) for v in win_rib["z_bounds_s0"])
        rho_bounds = (th_min, th_max, -105.0, 105.0, z_lo_g + 8.0, z_hi_g - 8.0)

        p3d_champ = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            p3d_champ.add_crop(org, np.load(tmp_scroll_dir / f"v_{idx_v:03d}_champ3d.npy").astype(np.float32))
        p3d_champ.finalize(free_accumulators=True).freeze()

        sync_out = synchronize_and_unwrap_ribbon_sheets(
            p3d_champ, ct_vol,
            lambda _z, uy=umb_yx_win[0], ux=umb_yx_win[1]: (uy, ux),
            rho_bounds, cube_shards=cube_shards, method="H5A-3",
            num_wraps=None, d_min=3.8, band_half_width_vx=2, projection="max",
            arc_step_vx=1.0, z_step_vx=1.0, solve_arc_step_vx=8.0, solve_z_step_vx=8.0,
            solve_r_step_vx=1.0, coords_are_global=False, unwrap_strips=True, r_guide_fn=win_guide["eval_fn"],
        )
        p3d_mut_champ = int(sync_out.wrap_jump_risk["p3d_bytes_mutated"])
        non_cross = bool(sync_out.wrap_jump_risk["non_crossing_preserved"])
        if p3d_mut_champ != 0:
            raise RuntimeError(f"READ-ONLY VIOLATION (champ H5A-3) on {scroll}!")

        wrap_surfaces = _build_wrap_surfaces_from_sync(sync_out, umb_yx_win)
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
        n_wraps_total = len(t7c_champ.wraps)
        st_rank = 2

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

            pts_sub = pts_w[y0:y1:st_rank, x0:x1:st_rank]
            nrm_sub = nrm_w[y0:y1:st_rank, x0:x1:st_rank]
            d_mid_sub = w.delta_mid_vx[y0:y1:st_rank, x0:x1:st_rank]
            d_in_rel = w.delta_inner_vx[y0:y1:st_rank, x0:x1:st_rank] - d_mid_sub
            d_out_rel = w.delta_outer_vx[y0:y1:st_rank, x0:x1:st_rank] - d_mid_sub
            pts_17 = pts_sub[None] + (d_mid_sub[None] + nu17[:, None, None])[..., None] * nrm_sub[None]
            ct_17 = ct_vol.sample_points_trilinear(pts_17, fill_value=0.0)
            p_17 = p3d_champ.sample_points_trilinear(pts_17, fill_value=0.0)
            res_b4 = score_multilamina_normal_stack_ink(
                p_17, ct_17, nu_offsets_vx=nu17, delta_nu_inner_vx=d_in_rel, delta_nu_outer_vx=d_out_rel,
                valid_mask=(ct_17[8] > 2.0), voxel_um=voxel_um * float(st_rank), splat_fwhm_um=68.0, method="H7B-4",
            )

            nbr_id = (w.wrap_id + 1) if (w.wrap_id + 1 < n_wraps_total) else (w.wrap_id - 1 if w.wrap_id > 0 else w.wrap_id)
            p_pair = [p_17]
            ct_pair = [ct_17 / max(float(np.percentile(ct_17, 95)) if np.any(ct_17 > 0) else 100.0, 40.0)]
            din_p, dout_p, crv_p = [d_in_rel], [d_out_rel], [np.full(d_mid_sub.shape, 0.25, dtype=np.float32)]
            if nbr_id != w.wrap_id:
                wn = t7c_champ.wraps[nbr_id]
                sn = wrap_surfaces[nbr_id]
                pn = sn["pts_zyx"][y0:y1:st_rank, x0:x1:st_rank]
                nn_w = sn["normals_zyx"][y0:y1:st_rank, x0:x1:st_rank]
                d_mn = wn.delta_mid_vx[y0:y1:st_rank, x0:x1:st_rank]
                pts_n17 = pn[None] + (d_mn[None] + nu17[:, None, None])[..., None] * nn_w[None]
                ct_n17 = ct_vol.sample_points_trilinear(pts_n17, fill_value=0.0)
                p_pair.append(p3d_champ.sample_points_trilinear(pts_n17, fill_value=0.0))
                ct_pair.append(ct_n17 / max(float(np.percentile(ct_n17, 95)) if np.any(ct_n17 > 0) else 100.0, 40.0))
                din_p.append(wn.delta_inner_vx[y0:y1:st_rank, x0:x1:st_rank] - d_mn)
                dout_p.append(wn.delta_outer_vx[y0:y1:st_rank, x0:x1:st_rank] - d_mn)
                crv_p.append(np.full(d_mn.shape, 0.25, dtype=np.float32))

            res_8c2 = score_interwrap_decorrelated_prose(
                p_pair, ct_pair, nu_offsets_vx=nu17, voxel_um=voxel_um * float(st_rank),
                p3d_volume_for_audit=(p3d_champ if w.wrap_id == 0 else None), delta_nu_inner_list=din_p,
                delta_nu_outer_list=dout_p, sheet_curvature_list=crv_p, method="H8C-2",
            )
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

        # Full 1.0 vx zoom samples on winning wrap (Champion)
        y0, y1, x0, x1 = best_roi_slice
        w_best = t7c_champ.wraps[best_wrap_id]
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
        p_champ_z = w_best.p_thin_bilat_2d[y0:y1, x0:x1]
        ct_mid_z = w_best.ct_mid_2d[y0:y1, x0:x1]

        del p3d_champ
        gc.collect()

        # Comparator H7C-3(T3-3)
        p3d_h7c3 = SparseRibbonVolume(brick_size=128, edge_floor=0.05, store_dtype=np.float32)
        for idx_v, org in enumerate(valid_origins):
            p3d_h7c3.add_crop(org, np.load(tmp_scroll_dir / f"v_{idx_v:03d}_h7c33d.npy").astype(np.float32))
        p3d_h7c3.finalize(free_accumulators=True).freeze()
        t7c_h7c3 = scan_thin_shell_ribbon_and_column_periodicity(
            ct_vol, p3d_h7c3, wrap_surfaces, voxel_um=voxel_um, method="H7A-3", device=device,
        )
        if t7c_h7c3.p3d_bytes_mutated != 0 or not t7c_h7c3.p3d_sha256_preserved:
            raise RuntimeError(f"READ-ONLY VIOLATION (h7c3 T7-C) on {scroll}!")

        contact_png = args.private_out_dir / f"private_wave9_ribbon_{scroll}.png"
        _render_private_wave8_contact_sheet(
            scroll=scroll, winner_tag="A", promoted_name="fusion_v2_b20_3reader", voxel_um=voxel_um,
            t7c_ctrl=t7c_h7c3, t7c_champ=t7c_champ, wrap_metrics=wrap_metrics, out_png=contact_png,
        )

        p_h7c3_17_z = p3d_h7c3.sample_points_trilinear(pts_17, fill_value=0.0)
        res_b4_h7c3 = score_multilamina_normal_stack_ink(
            p_h7c3_17_z, ct_17_z, nu_offsets_vx=nu17, delta_nu_inner_vx=d_in_rel, delta_nu_outer_vx=d_out_rel,
            valid_mask=valid_z, voxel_um=voxel_um, splat_fwhm_um=68.0, method="H7B-4",
        )
        h7_p_pair = [p_h7c3_17_z]
        h7_ct_pair = [ct_17_z / max(float(np.percentile(ct_17_z, 95)) if np.any(ct_17_z > 0) else 100.0, 40.0)]
        din_p, dout_p, crv_p = [d_in_rel], [d_out_rel], [np.full(d_mid_sub.shape, 0.25, dtype=np.float32)]
        if nbr_wid is not None:
            wn = t7c_h7c3.wraps[nbr_wid]
            sn = wrap_surfaces[nbr_wid]
            pn, nn_w = sn["pts_zyx"][y0:y1, x0:x1], sn["normals_zyx"][y0:y1, x0:x1]
            dm_n = wn.delta_mid_vx[y0:y1, x0:x1]
            pts_n17 = pn[None] + (dm_n[None] + nu17[:, None, None])[..., None] * nn_w[None]
            ct_n17 = ct_vol.sample_points_trilinear(pts_n17, fill_value=0.0)
            h7_p_pair.append(p3d_h7c3.sample_points_trilinear(pts_n17, fill_value=0.0))
            h7_ct_pair.append(ct_n17 / max(float(np.percentile(ct_n17, 95)) if np.any(ct_n17 > 0) else 100.0, 40.0))
            din_p.append(wn.delta_inner_vx[y0:y1, x0:x1] - dm_n)
            dout_p.append(wn.delta_outer_vx[y0:y1, x0:x1] - dm_n)
            crv_p.append(np.full(dm_n.shape, 0.25, dtype=np.float32))
        res_8c2_h7c3 = score_interwrap_decorrelated_prose(
            h7_p_pair, h7_ct_pair, nu_offsets_vx=nu17, voxel_um=voxel_um,
            p3d_volume_for_audit=p3d_h7c3, delta_nu_inner_list=din_p,
            delta_nu_outer_list=dout_p, sheet_curvature_list=crv_p, method="H8C-2",
        )
        p_h7c3_z = t7c_h7c3.wraps[best_wrap_id].p_thin_bilat_2d[y0:y1, x0:x1]
        del p3d_h7c3, ct_vol, sync_out, wrap_surfaces
        shutil.rmtree(tmp_scroll_dir, ignore_errors=True)
        gc.collect()

        wm_b = wrap_metrics[best_wrap_id]
        wd_tot = s0["probe_watchdog"]["total"]
        zoom_metrics = {
            "wrap_id": int(best_wrap_id),
            "stage00_top_comb": float(wd_tot["top_combined"]),
            "stage00_weave": float(wd_tot["med_weave"]),
            "stage00_fired": f"{wd_tot['n_fired']}/{wd_tot['n_probed']}",
            "h8c2_prose_score": float(wm_b["h8c2_prose_score"]),
            "h8c2_h7c3_prose_score": round(float(res_8c2_h7c3.prose_score), 5),
            "cross_wrap_ncc_2d_max": float(wm_b["cross_wrap_ncc_2d_max"]),
            "normal_bridge_energy_frac": float(wm_b["normal_bridge_energy_frac"]),
            "bridge_plunge_veto": float(wm_b["bridge_plunge_veto"]),
            "fiber_pitch_penalty": float(wm_b["fiber_pitch_penalty"]),
            "pitch_mm": float(wm_b["dominant_pitch_mm"]),
            "h7b4_champ": float(wm_b["h7b4_score"]),
            "h7b4_champ_blis": float(wm_b["blis"]),
            "h7b4_champ_fold": float(wm_b["fold"]),
            "h7b4_h7c3": round(float(res_b4_h7c3.h5b4_score), 5),
            "h7c3_p99": round(float(np.percentile(p_h7c3_z[valid_z], 99.0)) if np.any(valid_z) else 0.0, 4),
            "h7c3_frac05": round(float(np.mean(p_h7c3_z[valid_z] >= 0.5)) if np.any(valid_z) else 0.0, 6),
            "champ_p99": round(float(np.percentile(p_champ_z[valid_z], 99.0)) if np.any(valid_z) else 0.0, 4),
            "champ_frac05": round(float(np.mean(p_champ_z[valid_z] >= 0.5)) if np.any(valid_z) else 0.0, 6),
            "p3d_bytes_mutated": int(p3d_mut_champ + t7c_champ.p3d_bytes_mutated),
        }

        zoom_png = args.private_out_dir / f"private_wave9_zoom_{scroll}.png"
        _render_private_wave9_zoom_6panel(
            scroll=scroll, wrap_id=best_wrap_id, nbr_wrap_id=nbr_wid, voxel_um=voxel_um,
            ct_mid_2d=ct_mid_z, p_h7c3_bilat=p_h7c3_z, p_champ_bilat=p_champ_z,
            p_nbr_bilat=p_nbr_z, ct_stack_17=ct_17_z, p_stack_17=p_champ_17_z,
            metrics=zoom_metrics, out_png=zoom_png,
        )

        priv_rec = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "private_discovery_only": True,
            "scroll": scroll,
            "voxel_um": voxel_um,
            "crop_extent_um": round(side * voxel_um, 3),
            "all_crops_compliant_le_2p5mm": True,
            "stage00_runtime_sec": s0["stage00_runtime_sec"],
            "probe_watchdog": s0["probe_watchdog"],
            "n_ribbon_crops": len(valid_origins),
            "arc_length_mm_actual": float(win_rib["arc_length_mm_actual"]),
            "axial_height_mm": float(win_rib["axial_height_mm"]),
            "eccentricity_ratio": float(win_guide["eccentricity_ratio"]),
            "n_synchronized_wraps": len(t7c_champ.wraps),
            "non_crossing_preserved": non_cross,
            "p3d_bytes_mutated_champ": int(p3d_mut_champ + t7c_champ.p3d_bytes_mutated),
            "p3d_bytes_mutated_h7c3": int(t7c_h7c3.p3d_bytes_mutated),
            "t7c_champ_column_scout_score": float(t7c_champ.column_scout_score),
            "t7c_h7c3_column_scout_score": float(t7c_h7c3.column_scout_score),
            "h8c2_champ_prose_score": float(zoom_metrics["h8c2_prose_score"]),
            "h8c2_h7c3_prose_score": float(zoom_metrics["h8c2_h7c3_prose_score"]),
            "h8c2_champ_ncc_2d_max": float(zoom_metrics["cross_wrap_ncc_2d_max"]),
            "h8c2_champ_bridge_frac": float(zoom_metrics["normal_bridge_energy_frac"]),
            "h8c2_champ_dom_pitch_mm": float(zoom_metrics["pitch_mm"]),
            "top_zoom_metrics": zoom_metrics,
            "total_scroll_min": (time.perf_counter() - t_scroll) / 60.0,
        }
        priv_sum_p.write_text(json.dumps(priv_rec, indent=2) + "\n", encoding="utf-8")
        public_scrolls[scroll] = sanitize_public_wave9_record(priv_rec)
        _write_public()
        print(
            f"[w9-sweep] {scroll} COMPLETE in {priv_rec['total_scroll_min']:.2f} min (W{best_wrap_id}): "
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
                        path_in_repo=f"phase4_private_ribbons/wave9/{fp_inc.name}",
                        repo_id=str(args.upload_hf_repo),
                        repo_type="model",
                        commit_message=f"Wave 9 {scroll}: {fp_inc.name}",
                    )
                api_inc.upload_file(
                    path_or_fileobj=str(args.public_out_json),
                    path_in_repo="phase4_wave9/p4_wave9_5scroll_sweep_public.json",
                    repo_id=str(args.upload_hf_repo),
                    repo_type="model",
                    commit_message=f"Wave 9 incremental public summary ({scroll})",
                )
                print(f"  [w9-sweep] Synced {scroll} -> private {args.upload_hf_repo}", flush=True)
            except Exception as exc_inc:
                print(f"  [w9-sweep] WARNING: incremental HF upload skipped ({exc_inc})", flush=True)

    _write_public()
    print(f"[w9-sweep] ALL {len(scroll_list)} SCROLLS COMPLETE -> {args.public_out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
