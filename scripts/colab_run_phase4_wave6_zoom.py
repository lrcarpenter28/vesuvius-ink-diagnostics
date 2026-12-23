"""Phase 4 Wave 6 Stage 1 — Targeted 6-Window Multi-Reader (`T6-C`) & CT-Only Micro-Surface (`T6-A`/`T6-B`) Zoom.

Executes our strict Two-Stage 3D Ink Detection Prize architecture on 6 highest-priority
Wave-5 hotspot windows (`PHerc1545 W18`, `PHerc1545 W16`, `PHerc0125 W19`, `PHerc1447 W6`,
`PHerc0826 W1`, `PHerc1447 W2`; `76` independent `256^3 <= 2.50 mm` reserved-Z crops total):
  - Stage I (Strictly Crop-Local `<= 2.5 mm` 3-Family Inference):
      * `atlas-mini-h` surface/sheet extraction (Exception-1 umbilicus only),
      * `reader-v3` (`384x384`, `canvas_pad_mode="none"`, `valid_box_mode="dynamic"`),
      * Shared-teacher `CompassRoPE` adapters (`T3-2` fused SO(2) + `T3-2b` FastConv3DStem),
      * Turn-6 `T6-C` (`H6C-3`, `reader-v3`-lead `[0.46, 0.27, 0.27]`) epistemic consensus +
        epistemic disagreement + 3-reader `FusionV2` (`b20`),
      * Single-pass `prepare_rank_preserving_cube` (`t4_soft50_air88`) splatting all 5 `[0, 1]`
        channels into frozen SHA-256-verified `SparseRibbonVolume`s (`add_crop`), plus `uint8`
        CT into `ct_vol` (`write_subvolume`).
  - Stage II (Strictly Read-Only Isometric Viewing & 3D Physics Discrimination):
      * Local wrap recovery (`recover_local_wrap_surface_from_archived_ct`, `lateral_ds=4`) +
        `1.0 vx` uniform Euclidean arc-length frame (`reparameterize_surface_isometric_arclength`),
      * `49`-layer `0.5 vx` normal stacks (`nu in [-12, +12] vx`) with cryptographic
        `p3d_bytes_mutated == 0` audit across all 5 `P_3d` volumes,
      * Strictly CT-only bilateral epidermis & mid-lamina tracking (`track_bilateral_ct_epidermis_and_midplane`,
        `H6A-3`, ZERO ink arguments!),
      * Read-only epidermis-locked sampling (`sample_deblurred_p3d_epidermis`, `half_shell_vx=0.5`,
        `17`-slice aligned stack `[-8, +8] vx`) on all 5 `P_3d` channels and `CT`,
      * Turn-6 `T6-B` (`score_normal_stack_ink_physics`, `H6B-3`) separating true single-surface
        carbon ink from delamination blisters (`D6`), fold/phase halos (`D7`), and `D1-D5`,
      * 8-panel private diagnostic plate + compact `.npz` uploaded strictly to private HF
        (`phase4_private_ribbons/wave6/`), and strictly coordinate-free public summary JSON.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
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

from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
from colab_eval_phase4_wave6_gate import H6C3_RV3LEAD_WEIGHTS, splat_prepared_soft50_air88
from colab_run_phase4_wave4_ribbons import S3BrickCacheU8
from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, compute_scroll_anchors
from vesuvius_lab.hotspot_zoom_harness import (
    apply_t6c_consensus_cube_sheets,
    compute_baseline_normal_stack_physics,
    recover_local_wrap_surface_from_archived_ct,
    reparameterize_surface_isometric_arclength,
    track_bilateral_ct_epidermis_and_midplane,
)
from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume
from vesuvius_lab.prize_3d_compliance import RESERVED_SCROLL_INDEX, audit_3d_crop_size, normalize_scroll_id
from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler, prepare_rank_preserving_cube
from vesuvius_lab.turn5_operators import score_greek_column_hotspot
from vesuvius_lab.turn6_operators import sample_deblurred_p3d_epidermis, score_normal_stack_ink_physics
from vesuvius_lab.wave3_pipeline import (
    WAVE3B_SPLAT_PRESETS,
    apply_fusion_v2_cube_sheets,
    build_wave3_fusion_v2,
    compute_voxel_papyrus_gate_3d,
    infer_adapter_v2_cube_sheets_batched,
    infer_reader_v3_cube_sheets_batched,
    load_any_dinovol_adapter,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))


def pack_wave6_private_targets(
    *,
    crop_plans_json: Path,
    wave5_ribbons_dir: Path,
    out_json: Path,
    out_npz: Path,
) -> dict[str, Any]:
    """Slice ONLY the 6 hotspot sub-windows from archived Wave-5 strips into a compact private bundle."""
    plans_doc = json.loads(crop_plans_json.read_text(encoding="utf-8"))
    targets_in = plans_doc["targets"]

    npz_arrays: dict[str, np.ndarray] = {}
    targets_out: list[dict[str, Any]] = []

    for item in targets_in:
        scroll = str(item["scroll"])
        wrap_id = int(item["wrap_id"])
        tid = f"{scroll}_W{wrap_id}"
        w5_npz = wave5_ribbons_dir / f"private_wave5_ribbon_{scroll}_top_strips.npz"
        w5_sum = wave5_ribbons_dir / f"private_wave5_ribbon_{scroll}_summary.json"
        if not w5_npz.is_file() or not w5_sum.is_file():
            raise FileNotFoundError(f"Missing Wave-5 archive for {scroll}: {w5_npz} / {w5_sum}")

        z_arch = np.load(w5_npz)
        s_arch = json.loads(w5_sum.read_text(encoding="utf-8"))
        wrap_ids = [int(v) for v in z_arch["wrap_ids"]]
        if wrap_id not in wrap_ids:
            raise ValueError(f"{tid} not found in archived wrap_ids={wrap_ids}")
        k_idx = wrap_ids.index(wrap_id)

        voxel_um = float(z_arch["voxel_um"][0])
        dx_mm = voxel_um / 1000.0
        ct_full = np.asarray(z_arch["ct_strips"][k_idx], dtype=np.float32)
        ink_full = np.asarray(z_arch["ink_strips"][k_idx], dtype=np.float32)
        z_full = np.asarray(z_arch["z_grid"], dtype=np.float32)
        th_full = np.asarray(z_arch["theta_grid"], dtype=np.float64)
        rg_full = np.asarray(z_arch["r_guide_curve"], dtype=np.float32)
        nz_all, nt_all = ct_full.shape

        u_win = [float(v) for v in item["u_window_mm"]]
        z_win = [float(v) for v in item["z_window_mm"]]
        it0 = max(0, min(nt_all - 4, int(math.floor(u_win[0] / dx_mm))))
        it1 = max(it0 + 4, min(nt_all, int(math.ceil(u_win[1] / dx_mm))))
        iz0 = max(0, min(nz_all - 4, int(math.floor(z_win[0] / dx_mm))))
        iz1 = max(iz0 + 4, min(nz_all, int(math.ceil(z_win[1] / dx_mm))))

        npz_arrays[f"{tid}__ct_sub"] = ct_full[iz0:iz1, it0:it1].astype(np.float16)
        npz_arrays[f"{tid}__ink_sub"] = ink_full[iz0:iz1, it0:it1].astype(np.float16)
        npz_arrays[f"{tid}__z_sub"] = z_full[iz0:iz1].astype(np.float32)
        npz_arrays[f"{tid}__theta_sub"] = th_full[it0:it1].astype(np.float64)
        npz_arrays[f"{tid}__r_guide_sub"] = rg_full[it0:it1].astype(np.float32)

        targets_out.append(
            {
                "target_id": tid,
                "scroll": scroll,
                "wrap_id": wrap_id,
                "role": str(item["role"]),
                "voxel_um": round(voxel_um, 6),
                "safe_reserved_z_start": int(s_arch["safe_reserved_z_start"]),
                "umbilicus_s0_yx": [float(v) for v in item["umbilicus_s0_yx"]],
                "u_window_mm": u_win,
                "z_window_mm": z_win,
                "sub_shape_zt": [int(iz1 - iz0), int(it1 - it0)],
                "audit_ct_recovery_ncc": float(item.get("ct_recovery_ncc", 0.0)),
                "crop_plan": item["crop_plan"],
            }
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **npz_arrays)
    meta_doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "private_discovery_only": True,
        "n_targets": len(targets_out),
        "total_crop_slots": int(sum(int(t["crop_plan"]["n_crops"]) for t in targets_out)),
        "targets": targets_out,
    }
    out_json.write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"[w6-pack] Packed {len(targets_out)} targets ({meta_doc['total_crop_slots']} crops) -> "
        f"{out_json.name} ({out_json.stat().st_size} B) & {out_npz.name} ({out_npz.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )
    return meta_doc


def sanitize_wave6_public_window_metrics(private_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Strip ALL raw unread coordinates (Z/Y/X/umbilicus/crop_origins/window bounds/theta)."""
    keep_keys = (
        "target_id",
        "scroll",
        "wrap_id",
        "role",
        "voxel_um",
        "crop_extent_um",
        "all_compliant",
        "n_crops",
        "mean_sec_per_cube",
        "max_sec_per_cube",
        "total_window_min",
        "p3d_bytes_mutated",
        "all_p3d_sha256_preserved",
        "ct_recovery_ncc",
        "patch_height_mm",
        "patch_width_iso_mm",
        "arclength_stretch_ratio",
        "obliquity_deg_mean",
        "obliquity_deg_p95",
        "sheet_curvature_p95_inv_mm",
        "blister_split_cavity_frac",
        "dipolar_fold_halo_score",
        "subsurface_orthogonal_fiber_score",
        "t6a_bilateral_runtime_s",
        "t6a_mean_lamina_thickness_vx",
        "t6a_p95_lamina_thickness_vx",
        "t6a_delta_mid_std_vx",
        "t6a_mean_epidermis_confidence",
        "h5b2_wave5_iso",
        "h5b2_fusion3_thin",
        "h5b2_h6c3_thin",
        "h5b3_h6c3",
        "h5b3_fusion3",
        "reader_stats_at_midplane",
        "epistemic_stats",
    )
    return {k: private_summary[k] for k in keep_keys if k in private_summary}


@torch.inference_mode()
def _infer_single_cube_wave6(
    origin: tuple[int, int, int],
    raw_cube: np.ndarray,
    *,
    voxel_um: float,
    centre_yx: Sequence[float],
    surface_model: Any,
    tool: Any,
    cm_rv3: Any,
    adp_t32: torch.nn.Module,
    adp_t32b: torch.nn.Module,
    teacher_encoder: torch.nn.Module,
    sk_sampler: SingleKernelCubePyramidSampler,
    normalizer: PhysicsRadiometricNormalizer,
    fusion_mod: torch.nn.Module,
    canvas_pad_mode: str,
    adp_tile_batch: int,
    rv3_batch: int,
    device: torch.device,
) -> dict[str, Any]:
    """Strictly crop-local Stage-I 3-family inference + single-pass 5-channel `t4_soft50_air88` splat."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    side = int(raw_cube.shape[0])
    _, oy, ox = origin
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
        zeros = np.zeros((side, side, side), dtype=np.float32)
        return {
            "vols": {k: zeros for k in ("h6c3", "disagree", "fusion3", "rv3", "adapters")},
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
    msk_np = msk_k.detach().float().cpu().numpy().astype(bool)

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
        canvas_pad_mode=str(canvas_pad_mode),
        min_valid_frac=0.0,
    )
    adp_dict = infer_adapter_v2_cube_sheets_batched(
        {"t3_2_so2": adp_t32, "t3_2b_fast": adp_t32b},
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
        tile_batch=int(adp_tile_batch),
        min_valid_frac=0.0,
        return_timings=False,
    )
    p_t32_list = adp_dict["t3_2_so2"]
    p_t32b_list = adp_dict["t3_2b_fast"]
    p_adp_raw_mean = [0.5 * (a + b) for a, b in zip(p_t32_list, p_t32b_list)]

    t6c_out = apply_t6c_consensus_cube_sheets(
        p_rv3_list,
        p_t32_list,
        p_t32b_list,
        stacks_u8_list,
        msk_np,
        pts_np,
        anchors,
        family_weights=H6C3_RV3LEAD_WEIGHTS,
        vol_shape_zyx=(side, side, side),
        voxel_um=float(voxel_um),
        use_tear_rim=True,
        method="H6C-3",
        device=device,
    )
    p_fus3_list, _ = apply_fusion_v2_cube_sheets(
        fusion_mod,
        p_rv3_list,
        p_adp_raw_mean,
        stacks_u8_list,
        msk_np,
        pts_np,
        anchors,
        vol_shape_zyx=(side, side, side),
        use_tear_rim=True,
        device=device,
    )

    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    prep = prepare_rank_preserving_cube(
        pts_np,
        nrm_np,
        msk_np,
        stacks_u8_list,
        raw_cube,
        anchors=anchors,
        band_3d=band_3d,
        normal_3d=normal_3d,
        splat_offsets=soft50["splat_offsets"],
        normal_step=float(soft50["normal_step"]),
        chunk_size=int(soft50["chunk_size"]),
        device=device,
    )
    gate_3d = compute_voxel_papyrus_gate_3d(
        raw_cube,
        anchors,
        air_suppress=float(soft50["air_suppress"]),
        tau_shift_sigma=float(soft50["tau_shift_sigma"]),
        device=device,
    )

    channels_2d = {
        "h6c3": t6c_out["consensus_2d"],
        "disagree": t6c_out["disagreement_2d"],
        "fusion3": p_fus3_list,
        "rv3": t6c_out["rv3_cal_2d"],
        "adapters": t6c_out["adapters_mean_2d"],
    }
    vols_3d = {
        name: splat_prepared_soft50_air88(
            prep,
            gate_3d,
            plist,
            pts_np,
            nrm_np,
            msk_np,
            side,
            alpha_t4=float(soft50["alpha_t4"]),
            device=device,
        )
        for name, plist in channels_2d.items()
    }
    del prep, gate_3d

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "vols": vols_3d,
        "n_sheets": count,
        "sec": time.perf_counter() - t0,
    }


def _render_wave6_eight_panel_plate(
    *,
    target_id: str,
    scroll: str,
    wrap_id: int,
    role: str,
    voxel_um: float,
    ct_mid_2d: np.ndarray,
    ink_w5_iso: np.ndarray,
    rv3_thin: np.ndarray,
    adapters_thin: np.ndarray,
    fusion3_thin: np.ndarray,
    h6c3_thin: np.ndarray,
    disagree_thin: np.ndarray,
    veto_mask_2d: np.ndarray,
    ct_bscan: np.ndarray,
    h6c3_bscan: np.ndarray,
    nu_dense: np.ndarray,
    delta_in_row: np.ndarray,
    delta_mid_row: np.ndarray,
    delta_out_row: np.ndarray,
    meta: Mapping[str, Any],
    out_png: Path,
) -> None:
    """Render 8-panel private diagnostic plate (`4 rows x 2 cols`, `2 mm` cyan scale bars)."""
    hz, ws = ct_mid_2d.shape
    dx_mm = float(voxel_um) / 1000.0
    h_mm = hz * dx_mm
    w_mm = ws * dx_mm
    ext = [0.0, w_mm, h_mm, 0.0]
    bar_mm = min(2.0, 0.30 * w_mm)

    pos_ct = ct_mid_2d[ct_mid_2d > 2.0]
    c_lo, c_hi = (np.percentile(pos_ct, [2.0, 99.0]) if pos_ct.size >= 32 else (0.0, 255.0))
    if c_hi <= c_lo:
        c_lo, c_hi = 0.0, 255.0

    fig, axes = plt.subplots(4, 2, figsize=(19.0, 17.5), dpi=160)
    fig.patch.set_facecolor("#111317")

    def _add_bar(ax: Any) -> None:
        ax.plot([0.35, 0.35 + bar_mm], [h_mm - 0.32, h_mm - 0.32], color="#00e5ff", lw=2.4)
        ax.text(0.35, max(0.22, h_mm - 0.60), f"{bar_mm:.0f} mm", color="#00e5ff", fontsize=7.6, fontweight="bold")

    def _style(ax: Any, title: str, color: str = "#f8f8f2", xlabel: str = "Isometric Arc s (mm)", ylabel: str = "Z (mm)") -> None:
        ax.set_facecolor("#111317")
        ax.set_title(title, color=color, fontsize=8.8, fontweight="bold", pad=4)
        ax.set_xlabel(xlabel, color="#c9d1d9", fontsize=7.4)
        ax.set_ylabel(ylabel, color="#c9d1d9", fontsize=7.4)
        ax.tick_params(colors="#c9d1d9", labelsize=7.2)

    h5b3_c = meta["h5b3_h6c3"]
    h5b3_f = meta["h5b3_fusion3"]
    rstats = meta["reader_stats_at_midplane"]
    estats = meta["epistemic_stats"]

    # Panel 1: Isometric CT at CT-only mid-lamina delta_nu_mid
    ax = axes[0, 0]
    ax.imshow(ct_mid_2d, cmap="gray", vmin=float(c_lo), vmax=float(c_hi), extent=ext, aspect="equal")
    _add_bar(ax)
    _style(
        ax,
        f"1. Isometric Mid-Lamina CT (T6-A H6A-3 CT-only) | NCC={meta['ct_recovery_ncc']:.3f} | "
        f"thick={meta['t6a_mean_lamina_thickness_vx']:.2f}vx | weave={h5b3_c['subsurface_fiber_weave_score']:.2f}",
        "#8be9fd",
    )

    # Panel 2: Wave-5 Archived 2-Reader Strip (Isometricized)
    ax = axes[0, 1]
    ax.imshow(ink_w5_iso, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    _style(
        ax,
        f"2. Wave-5 Archived 2-Reader Baseline (Isometricized) | H5B-2={meta['h5b2_wave5_iso']:.4f} | "
        f"stretch={meta['arclength_stretch_ratio']:.2f}x | obliq={meta['obliquity_deg_mean']:.1f}deg",
        "#f1fa8c",
    )

    # Panel 3: Calibrated reader-v3 at delta_nu_mid
    ax = axes[1, 0]
    ax.imshow(rv3_thin, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    _style(
        ax,
        f"3. Calibrated reader-v3 (LS0.50 inv, delta_mid) | p99={rstats['rv3_p99']:.3f} | "
        f"frac>=0.5={rstats['rv3_frac_ge_05']*100:.2f}%",
        "#ffb86c",
    )

    # Panel 4: Calibrated CompassRoPE Adapters Mean (T3-2 + T3-2b) at delta_nu_mid
    ax = axes[1, 1]
    ax.imshow(adapters_thin, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    _style(
        ax,
        f"4. Calibrated CompassRoPE Adapters (T3-2 + T3-2b mean) | p99={rstats['adapters_p99']:.3f} | "
        f"frac>=0.5={rstats['adapters_frac_ge_05']*100:.2f}%",
        "#bd93f9",
    )

    # Panel 5: 3-Reader FusionV2 at delta_nu_mid
    ax = axes[2, 0]
    ax.imshow(fusion3_thin, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    _style(
        ax,
        f"5. 3-Reader FusionV2 (b20) at delta_mid | H5B-2={meta['h5b2_fusion3_thin']:.4f} | "
        f"H5B-3={h5b3_f['h5b3_score']:.4f} | p99={rstats['fusion3_p99']:.3f}",
        "#50fa7b",
    )

    # Panel 6: Turn-6 T6-C Epistemic Consensus at delta_nu_mid
    ax = axes[2, 1]
    ax.imshow(h6c3_thin, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    _style(
        ax,
        f"6. Turn-6 T6-C Epistemic Consensus [0.46,0.27,0.27] | H5B-3={h5b3_c['h5b3_score']:.4f} "
        f"(stat={h5b3_c['lateral_stationarity_score']:.2f}, uni={h5b3_c['normal_unimodality_score']:.2f}, "
        f"fwhm={h5b3_c['normal_fwhm_vx']:.1f}vx)",
        "#ff79c6",
    )

    # Panel 7: Epistemic Disagreement + H5B-3 Artifact Veto Overlay
    ax = axes[3, 0]
    ax.imshow(disagree_thin, cmap="magma", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    veto_resize = veto_mask_2d
    if veto_resize.shape != ct_mid_2d.shape:
        zy = np.linspace(0.0, veto_resize.shape[0] - 1.0, hz)
        zx = np.linspace(0.0, veto_resize.shape[1] - 1.0, ws)
        zz, xx = np.meshgrid(zy, zx, indexing="ij")
        veto_resize = ndimage.map_coordinates(veto_resize.astype(np.float32), [zz, xx], order=1, mode="nearest")
    if float(np.max(veto_resize)) > 0.25:
        ax.contour(
            np.linspace(0.0, w_mm, ws),
            np.linspace(0.0, h_mm, hz),
            veto_resize,
            levels=[0.40],
            colors=["#00e5ff"],
            linewidths=1.0,
        )
    _add_bar(ax)
    _style(
        ax,
        f"7. Epistemic Disagreement + H5B-3 Veto Contour (cyan) | meanDis={estats['mean_disagreement']:.3f} | "
        f"blisterPen={h5b3_c['blister_dome_penalty']:.2f} | foldPen={h5b3_c['fold_halo_penalty']:.2f} | "
        f"vetoFrac={estats['artifact_veto_frac']*100:.1f}%",
        "#ff5555",
    )

    # Panel 8: Central Normal B-Scan (nu, s) + Bilateral CT Epidermis Curves
    ax = axes[3, 1]
    s_mm = np.linspace(0.0, w_mm, ws)
    nu_min, nu_max = float(nu_dense[0]), float(nu_dense[-1])
    b_pos = ct_bscan[ct_bscan > 2.0]
    b_lo, b_hi = (np.percentile(b_pos, [2.0, 99.0]) if b_pos.size >= 32 else (0.0, 255.0))
    if b_hi <= b_lo:
        b_lo, b_hi = 0.0, 255.0
    ax.imshow(
        ct_bscan,
        cmap="gray",
        vmin=float(b_lo),
        vmax=float(b_hi),
        extent=[0.0, w_mm, nu_max, nu_min],
        aspect="auto",
    )
    alpha_b = np.clip((h6c3_bscan - 0.12) / 0.65, 0.0, 0.85)
    ax.imshow(
        h6c3_bscan,
        cmap="inferno",
        vmin=0.08,
        vmax=0.95,
        alpha=alpha_b,
        extent=[0.0, w_mm, nu_max, nu_min],
        aspect="auto",
    )
    ax.plot(s_mm, delta_in_row, color="#00e5ff", lw=1.2, alpha=0.85, label="delta_inner (-n)")
    ax.plot(s_mm, delta_mid_row, color="#50fa7b", lw=1.6, alpha=0.95, label="delta_mid (sample)")
    ax.plot(s_mm, delta_out_row, color="#ff79c6", lw=1.2, alpha=0.85, label="delta_outer (+n)")
    ax.axhline(0.0, color="#ffffff", ls=":", lw=0.8, alpha=0.5)
    ax.legend(loc="upper right", fontsize=7.0, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2", ncol=3)
    _style(
        ax,
        f"8. Central Normal B-Scan (CT + T6-C Ink) | curvP95={meta['sheet_curvature_p95_inv_mm']:.2f}/mm | "
        f"splitCav={meta['blister_split_cavity_frac']*100:.1f}% | foldHalo={meta['dipolar_fold_halo_score']:.2f}",
        "#50fa7b",
        xlabel="Isometric Arc s (mm)",
        ylabel="Normal Offset nu (vx)",
    )

    fig.suptitle(
        f"PRIVATE — PHASE 4 WAVE-6 MULTI-READER (T6-C) + MICRO-SURFACE (T6-A/T6-B) ZOOM — DO NOT PUBLISH | "
        f"{target_id} ({role}, {voxel_um:.3f} um, {meta['n_crops']} crops, P3d_mut={meta['p3d_bytes_mutated']}B)",
        color="#ff79c6",
        fontsize=11.8,
        fontweight="bold",
        y=0.992,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.955, bottom=0.035, hspace=0.30, wspace=0.12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _upload_wave6_window_to_private_hf(
    *,
    repo_id: str,
    private_dir: Path,
    public_json: Path,
    target_id: str,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if info.private is not True:
        raise RuntimeError(f"REFUSING UPLOAD: target HF repo {repo_id!r} must be private=True!")

    for suffix in (".png", "_arrays.npz", "_summary.json"):
        local_f = private_dir / f"private_wave6_zoom_{target_id}{suffix}"
        if local_f.is_file():
            api.upload_file(
                path_or_fileobj=str(local_f),
                path_in_repo=f"phase4_private_ribbons/wave6/{local_f.name}",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Phase 4 Wave 6 private zoom artifact: {local_f.name}",
            )
    if public_json.is_file():
        api.upload_file(
            path_or_fileobj=str(public_json),
            path_in_repo=f"phase4_wave6/{public_json.name}",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Phase 4 Wave 6 coordinate-free public aggregate ({target_id})",
        )
    print(f"[w6-zoom] Synced private {target_id} artifacts + public aggregate -> private {repo_id}", flush=True)


def run_wave6_zoom_all(args: argparse.Namespace) -> dict[str, Any]:
    from colab_eval_phase2 import _load_villa_reader

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    by_scroll = {str(s["scroll"]): s for s in catalog.get("scrolls", [])}
    targets_doc = json.loads(args.targets_json.read_text(encoding="utf-8"))
    targets_npz = np.load(args.targets_npz)

    canvas_pad_mode = str(args.canvas_pad_mode)
    if args.gate_summary is not None and args.gate_summary.is_file():
        gate_doc = json.loads(args.gate_summary.read_text(encoding="utf-8"))
        promoted_consensus = str(gate_doc.get("promotion", {}).get("promoted_consensus_mode", "h6c3_epistemic_rv3lead"))
    else:
        promoted_consensus = "h6c3_epistemic_rv3lead"
    print(f"[w6-zoom] Stage-0 promoted consensus={promoted_consensus!r}, canvas_pad_mode={canvas_pad_mode!r}", flush=True)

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
    adp_t32, _ = load_any_dinovol_adapter(args.t3_2_ckpt, device)
    adp_t32b, _ = load_any_dinovol_adapter(args.t3_2b_ckpt, device)
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)

    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    adp_tile_batch = 8 if (0.0 < total_gib < 30.0) else 12
    rv3_batch = 8 if (0.0 < total_gib < 18.0) else 16

    public_agg: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "canvas_pad_mode": canvas_pad_mode,
        "stage0_promoted_consensus_mode": promoted_consensus,
        "windows": {},
    }
    if args.resume and args.public_out_json.is_file():
        try:
            public_agg = json.loads(args.public_out_json.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Group targets by scroll so overlapping S3 bricks are streamed once per scroll
    by_scroll_targets: dict[str, list[dict[str, Any]]] = {}
    for t in targets_doc["targets"]:
        by_scroll_targets.setdefault(str(t["scroll"]), []).append(t)

    nu_dense = np.linspace(-12.0, 12.0, 49, dtype=np.float32)
    rel_17 = np.linspace(-8.0, 8.0, 17, dtype=np.float32)

    for scroll, win_list in by_scroll_targets.items():
        if scroll not in by_scroll:
            raise KeyError(f"Scroll {scroll} not found in catalog {args.catalog}")
        scroll_entry = by_scroll[scroll]
        s3_uri = str(scroll_entry["s3_uri"])
        brick_cache: S3BrickCacheU8 | None = None

        for target in win_list:
            tid = str(target["target_id"])
            wrap_id = int(target["wrap_id"])
            role = str(target["role"])
            voxel_um = float(target["voxel_um"])
            umb_yx = [float(v) for v in target["umbilicus_s0_yx"]]
            safe_z = int(target["safe_reserved_z_start"])
            crop_plan = target["crop_plan"]
            crop_side = int(crop_plan["crop_side"])
            origins = [tuple(int(v) for v in c) for c in crop_plan["crop_origins_zyx"]]

            out_png = args.private_out_dir / f"private_wave6_zoom_{tid}.png"
            out_npz = args.private_out_dir / f"private_wave6_zoom_{tid}_arrays.npz"
            out_sum = args.private_out_dir / f"private_wave6_zoom_{tid}_summary.json"
            if args.resume and out_png.is_file() and out_sum.is_file():
                print(f"[w6-zoom] RESUME: skipping already-completed {tid}", flush=True)
                prev = json.loads(out_sum.read_text(encoding="utf-8"))
                public_agg.setdefault("windows", {})[tid] = sanitize_wave6_public_window_metrics(prev)
                args.public_out_json.parent.mkdir(parents=True, exist_ok=True)
                args.public_out_json.write_text(json.dumps(public_agg, indent=2) + "\n", encoding="utf-8")
                continue

            # Hard compliance verification BEFORE streaming or running inference
            spec = RESERVED_SCROLL_INDEX.get(normalize_scroll_id(scroll))
            crop_audit = audit_3d_crop_size((crop_side, crop_side, crop_side), voxel_um, label=f"w6_{tid}")
            if not crop_audit.compliant:
                raise RuntimeError(f"Compliance failure on {tid}: {crop_audit.message}")
            min_safe = max(safe_z, int(spec.reserved_z_start)) if spec is not None else safe_z
            for oz, _, _ in origins:
                if oz < min_safe:
                    raise RuntimeError(f"Reserved-Z violation on {tid}: oz={oz} < {min_safe}")

            t_win = time.perf_counter()
            if brick_cache is None:
                brick_cache = S3BrickCacheU8(s3_uri, brick_size=128, max_workers=8)
            dt_s3 = brick_cache.prefetch_for_origins(origins, side=crop_side)
            print(
                f"[w6-zoom] {tid} ({role}): prefetched S3 bricks in {dt_s3:.1f}s "
                f"(scroll_bricks={brick_cache.n_bricks_fetched}) for {len(origins)} crops",
                flush=True,
            )

            # Stage I: Independent crop-local 3-family inference into SparseRibbonVolumes
            ct_vol = SparseRibbonVolume(brick_size=128, store_dtype=np.uint8)
            p3d_vols: dict[str, SparseRibbonVolume] = {
                name: SparseRibbonVolume(brick_size=128, store_dtype=np.float16)
                for name in ("h6c3", "disagree", "fusion3", "rv3", "adapters")
            }
            cube_times: list[float] = []
            for idx_c, org in enumerate(origins):
                raw_cube = brick_cache.read_cube(org, side=crop_side)
                ct_vol.write_subvolume(org, raw_cube)
                res = _infer_single_cube_wave6(
                    org,
                    raw_cube,
                    voxel_um=voxel_um,
                    centre_yx=umb_yx,
                    surface_model=surface_model,
                    tool=tool,
                    cm_rv3=cm_rv3,
                    adp_t32=adp_t32,
                    adp_t32b=adp_t32b,
                    teacher_encoder=teacher_encoder,
                    sk_sampler=sk_sampler,
                    normalizer=normalizer,
                    fusion_mod=fusion_mod,
                    canvas_pad_mode=canvas_pad_mode,
                    adp_tile_batch=adp_tile_batch,
                    rv3_batch=rv3_batch,
                    device=device,
                )
                cube_times.append(float(res["sec"]))
                for name, vol_arr in res["vols"].items():
                    p3d_vols[name].add_crop(org, vol_arr)
                if (idx_c + 1) % 4 == 0 or (idx_c + 1) == len(origins):
                    print(
                        f"  [w6-zoom] {tid}: crop {idx_c + 1}/{len(origins)} "
                        f"(mean={float(np.mean(cube_times)):.2f}s/c, sheets={res['n_sheets']})",
                        flush=True,
                    )

            ct_vol.freeze()
            sha_before: dict[str, str] = {}
            for name, v in p3d_vols.items():
                v.freeze()
                sha_before[name] = v.bytes_sha256()

            # Stage II: Strictly read-only isometric recovery + bilateral CT-only T6-A + 3D T6-B
            ct_sub = np.asarray(targets_npz[f"{tid}__ct_sub"], dtype=np.float32)
            ink_sub = np.asarray(targets_npz[f"{tid}__ink_sub"], dtype=np.float32)
            z_sub = np.asarray(targets_npz[f"{tid}__z_sub"], dtype=np.float32)
            th_sub = np.asarray(targets_npz[f"{tid}__theta_sub"], dtype=np.float64)
            rg_sub = np.asarray(targets_npz[f"{tid}__r_guide_sub"], dtype=np.float32)

            r_surf_zt, ct_ncc = recover_local_wrap_surface_from_archived_ct(
                ct_vol,
                ct_sub,
                z_sub,
                th_sub,
                rg_sub,
                umb_yx,
                lateral_ds=4,
            )
            patch = reparameterize_surface_isometric_arclength(
                z_sub,
                th_sub,
                r_surf_zt,
                umb_yx,
                scroll=scroll,
                wrap_id=wrap_id,
                voxel_um=voxel_um,
                u_window_mm=None,
                z_window_mm=None,
                arc_step_vx=1.0,
                z_step_vx=1.0,
                ct_recovery_ncc=ct_ncc,
            )

            # Resample archived Wave-5 strip onto the exact isometric (z, s) grid
            zi_q = np.interp(patch.z_grid_s0.astype(np.float64), z_sub.astype(np.float64), np.arange(z_sub.size, dtype=np.float64))
            ti_q = np.interp(patch.theta_of_s.astype(np.float64), th_sub, np.arange(th_sub.size, dtype=np.float64))
            zz_q, tt_q = np.meshgrid(zi_q, ti_q, indexing="ij")
            ink_w5_iso = np.clip(ndimage.map_coordinates(ink_sub, [zz_q, tt_q], order=1, mode="nearest"), 0.0, 1.0).astype(np.float32)

            # Read-only 49-layer 0.5 vx normal stacks along true 3D surface normals
            d_n = int(nu_dense.size)
            hz, ws = patch.pts_zyx.shape[:2]
            ct_stack_49 = np.empty((d_n, hz, ws), dtype=np.float32)
            p_stacks_49: dict[str, np.ndarray] = {name: np.empty((d_n, hz, ws), dtype=np.float32) for name in p3d_vols}
            for i_nu, off in enumerate(nu_dense):
                pts_nu = patch.pts_zyx + float(off) * patch.normals_zyx
                ct_stack_49[i_nu] = ct_vol.sample_points_trilinear(pts_nu, fill_value=0.0)
                for name, v in p3d_vols.items():
                    p_stacks_49[name][i_nu] = v.sample_points_trilinear(pts_nu, fill_value=0.0)

            sha_after = {name: v.bytes_sha256() for name, v in p3d_vols.items()}
            all_sha_ok = all(sha_after[k] == sha_before[k] for k in sha_before)
            p3d_mut = 0 if all_sha_ok else -1
            if not all_sha_ok:
                raise RuntimeError(f"CRITICAL: Stage-II read-only SHA-256 mismatch on {tid}!")

            # Strictly CT-only bilateral epidermis & mid-lamina tracker (ZERO ink args!)
            bilat = track_bilateral_ct_epidermis_and_midplane(
                ct_stack_49,
                nu_offsets_vx=nu_dense,
                voxel_um=voxel_um,
                d_max_vx=3.5,
                d_neighbor_min_vx=3.5,
                method="H6A-3",
            )
            delta_mid = bilat["delta_nu_mid"]
            delta_in = bilat["delta_nu_inner"]
            delta_out = bilat["delta_nu_outer"]

            # Sample all 5 P_3d channels + CT onto identical aligned 17-slice [-8, +8] vx frame at delta_mid
            ct_mid_2d, ct_aligned_17 = sample_deblurred_p3d_epidermis(
                ct_stack_49, delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            h6c3_thin, h6c3_aligned_17 = sample_deblurred_p3d_epidermis(
                p_stacks_49["h6c3"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            fus3_thin, fus3_aligned_17 = sample_deblurred_p3d_epidermis(
                p_stacks_49["fusion3"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            dis_thin, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["disagree"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            rv3_thin, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["rv3"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            adp_thin, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["adapters"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )

            # Turn-6 T6-B (`H5B-3`) 3D normal-stack physics discrimination
            r_h5b3_h6c3 = score_normal_stack_ink_physics(
                h6c3_aligned_17,
                ct_aligned_17,
                nu_offsets_vx=rel_17,
                sheet_curvature_inv_mm=patch.sheet_curvature_inv_mm,
                voxel_um=voxel_um,
                method="H6B-3",
            )
            r_h5b3_fus3 = score_normal_stack_ink_physics(
                fus3_aligned_17,
                ct_aligned_17,
                nu_offsets_vx=rel_17,
                sheet_curvature_inv_mm=patch.sheet_curvature_inv_mm,
                voxel_um=voxel_um,
                method="H6B-3",
            )

            # Baseline 3D CT physics + apples-to-apples H5B-2 comparison
            base_phys = compute_baseline_normal_stack_physics(ct_stack_49, nu_dense, patch, ink_iso_2d=h6c3_thin)
            valid_2d = ct_mid_2d > 2.0
            if int(valid_2d.sum()) < 256:
                valid_2d = np.ones_like(ct_mid_2d, dtype=bool)
            h5b2_w5 = float(score_greek_column_hotspot(ink_w5_iso, ct_mid_2d, valid_2d, voxel_um=voxel_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_fus3 = float(score_greek_column_hotspot(fus3_thin, ct_mid_2d, valid_2d, voxel_um=voxel_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_h6c3 = float(score_greek_column_hotspot(h6c3_thin, ct_mid_2d, valid_2d, voxel_um=voxel_um, mode="probe", method="H5B-2").hotspot_score)

            def _h5b3_dict(r: Any) -> dict[str, float]:
                return {
                    "h5b3_score": round(float(r.h5b3_score), 5),
                    "base_h5b2_score": round(float(r.base_h5b2_score), 5),
                    "lateral_stationarity_score": round(float(r.lateral_stationarity_score), 4),
                    "normal_unimodality_score": round(float(r.normal_unimodality_score), 4),
                    "blister_dome_penalty": round(float(r.blister_dome_penalty), 4),
                    "fold_halo_penalty": round(float(r.fold_halo_penalty), 4),
                    "subsurface_fiber_weave_score": round(float(r.subsurface_fiber_weave_score), 4),
                    "normal_fwhm_vx": round(float(r.normal_fwhm_vx), 3),
                    "runtime_sec": round(float(r.runtime_sec), 3),
                }

            rv3_pos = rv3_thin >= 0.35
            adp_pos = adp_thin >= 0.35
            both_pos = rv3_pos & adp_pos
            either_pos = rv3_pos | adp_pos
            reader_iou = float(both_pos.sum()) / max(float(either_pos.sum()), 1.0)
            # Pearson correlation between rv3 and adapters on valid tissue
            v_rv3 = rv3_thin[valid_2d].astype(np.float64)
            v_adp = adp_thin[valid_2d].astype(np.float64)
            if v_rv3.size >= 64 and float(np.std(v_rv3)) > 1e-6 and float(np.std(v_adp)) > 1e-6:
                r_corr = float(np.corrcoef(v_rv3, v_adp)[0, 1])
            else:
                r_corr = 0.0

            veto_frac = float(np.mean(r_h5b3_h6c3.artifact_veto_mask > 0.40))
            private_summary: dict[str, Any] = {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "private_discovery_only": True,
                "target_id": tid,
                "scroll": scroll,
                "wrap_id": wrap_id,
                "role": role,
                "voxel_um": round(voxel_um, 3),
                "crop_extent_um": round(crop_side * voxel_um, 1),
                "all_compliant": True,
                "safe_reserved_z_start": min_safe,
                "umbilicus_s0_yx": [round(umb_yx[0], 2), round(umb_yx[1], 2)],
                "u_window_mm": target["u_window_mm"],
                "z_window_mm": target["z_window_mm"],
                "n_crops": len(origins),
                "crop_origins_zyx": [list(o) for o in origins],
                "mean_sec_per_cube": round(float(np.mean(cube_times)), 2) if cube_times else 0.0,
                "max_sec_per_cube": round(float(np.max(cube_times)), 2) if cube_times else 0.0,
                "total_window_min": round((time.perf_counter() - t_win) / 60.0, 2),
                "p3d_bytes_mutated": p3d_mut,
                "all_p3d_sha256_preserved": all_sha_ok,
                "ct_recovery_ncc": round(float(ct_ncc), 5),
                "patch_height_mm": base_phys["patch_height_mm"],
                "patch_width_iso_mm": base_phys["patch_width_iso_mm"],
                "arclength_stretch_ratio": base_phys["arclength_stretch_ratio"],
                "obliquity_deg_mean": base_phys["obliquity_deg_mean"],
                "obliquity_deg_p95": base_phys["obliquity_deg_p95"],
                "sheet_curvature_p95_inv_mm": base_phys["sheet_curvature_p95_inv_mm"],
                "blister_split_cavity_frac": base_phys["blister_split_cavity_frac"],
                "dipolar_fold_halo_score": base_phys["dipolar_fold_halo_score"],
                "subsurface_orthogonal_fiber_score": base_phys["subsurface_orthogonal_fiber_score"],
                "t6a_bilateral_runtime_s": bilat["runtime_sec"],
                "t6a_mean_lamina_thickness_vx": bilat["diagnostics"]["mean_thickness_vx"],
                "t6a_p95_lamina_thickness_vx": bilat["diagnostics"]["p95_thickness_vx"],
                "t6a_delta_mid_std_vx": bilat["diagnostics"]["delta_mid_std_vx"],
                "t6a_mean_epidermis_confidence": bilat["diagnostics"]["mean_epidermis_confidence"],
                "h5b2_wave5_iso": round(h5b2_w5, 5),
                "h5b2_fusion3_thin": round(h5b2_fus3, 5),
                "h5b2_h6c3_thin": round(h5b2_h6c3, 5),
                "h5b3_h6c3": _h5b3_dict(r_h5b3_h6c3),
                "h5b3_fusion3": _h5b3_dict(r_h5b3_fus3),
                "reader_stats_at_midplane": {
                    "rv3_p99": round(float(np.percentile(rv3_thin, 99.0)), 4),
                    "rv3_frac_ge_05": round(float(np.mean(rv3_thin >= 0.5)), 6),
                    "adapters_p99": round(float(np.percentile(adp_thin, 99.0)), 4),
                    "adapters_frac_ge_05": round(float(np.mean(adp_thin >= 0.5)), 6),
                    "fusion3_p99": round(float(np.percentile(fus3_thin, 99.0)), 4),
                    "fusion3_frac_ge_05": round(float(np.mean(fus3_thin >= 0.5)), 6),
                    "h6c3_p99": round(float(np.percentile(h6c3_thin, 99.0)), 4),
                    "h6c3_p995": round(float(np.percentile(h6c3_thin, 99.5)), 4),
                    "h6c3_frac_ge_05": round(float(np.mean(h6c3_thin >= 0.5)), 6),
                    "h6c3_frac_ge_025": round(float(np.mean(h6c3_thin >= 0.25)), 6),
                },
                "epistemic_stats": {
                    "mean_disagreement": round(float(np.mean(dis_thin[valid_2d])), 4),
                    "p95_disagreement": round(float(np.percentile(dis_thin[valid_2d], 95.0)), 4),
                    "rv3_vs_adapters_corr": round(r_corr, 4),
                    "rv3_vs_adapters_iou_035": round(reader_iou, 4),
                    "artifact_veto_frac": round(veto_frac, 4),
                },
            }

            z_mid = hz // 2
            _render_wave6_eight_panel_plate(
                target_id=tid,
                scroll=scroll,
                wrap_id=wrap_id,
                role=role,
                voxel_um=voxel_um,
                ct_mid_2d=ct_mid_2d,
                ink_w5_iso=ink_w5_iso,
                rv3_thin=rv3_thin,
                adapters_thin=adp_thin,
                fusion3_thin=fus3_thin,
                h6c3_thin=h6c3_thin,
                disagree_thin=dis_thin,
                veto_mask_2d=r_h5b3_h6c3.artifact_veto_mask,
                ct_bscan=ct_stack_49[:, z_mid, :],
                h6c3_bscan=p_stacks_49["h6c3"][:, z_mid, :],
                nu_dense=nu_dense,
                delta_in_row=delta_in[z_mid],
                delta_mid_row=delta_mid[z_mid],
                delta_out_row=delta_out[z_mid],
                meta=private_summary,
                out_png=out_png,
            )

            args.private_out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_npz,
                ct_mid_2d=ct_mid_2d.astype(np.float16),
                ink_w5_iso=ink_w5_iso.astype(np.float16),
                rv3_thin=rv3_thin.astype(np.float16),
                adapters_thin=adp_thin.astype(np.float16),
                fusion3_thin=fus3_thin.astype(np.float16),
                h6c3_thin=h6c3_thin.astype(np.float16),
                disagree_thin=dis_thin.astype(np.float16),
                artifact_veto_mask=r_h5b3_h6c3.artifact_veto_mask.astype(np.float16),
                delta_nu_inner=delta_in.astype(np.float16),
                delta_nu_mid=delta_mid.astype(np.float16),
                delta_nu_outer=delta_out.astype(np.float16),
                ct_bscan_mid=ct_stack_49[:, z_mid, :].astype(np.float16),
                h6c3_bscan_mid=p_stacks_49["h6c3"][:, z_mid, :].astype(np.float16),
                nu_dense=nu_dense.astype(np.float32),
                voxel_um=np.array([voxel_um], dtype=np.float32),
            )
            out_sum.write_text(json.dumps(private_summary, indent=2) + "\n", encoding="utf-8")

            public_agg.setdefault("windows", {})[tid] = sanitize_wave6_public_window_metrics(private_summary)
            public_agg["generated_utc"] = datetime.now(timezone.utc).isoformat()
            args.public_out_json.parent.mkdir(parents=True, exist_ok=True)
            args.public_out_json.write_text(json.dumps(public_agg, indent=2) + "\n", encoding="utf-8")

            print(
                f"[w6-zoom] DONE {tid} ({role}) in {private_summary['total_window_min']:.2f}m | "
                f"NCC={ct_ncc:.3f} | H5B-2: w5={h5b2_w5:.4f} -> fus3={h5b2_fus3:.4f} -> h6c3={h5b2_h6c3:.4f} | "
                f"H5B-3: h6c3={r_h5b3_h6c3.h5b3_score:.4f} (blisPen={r_h5b3_h6c3.blister_dome_penalty:.2f}, "
                f"foldPen={r_h5b3_h6c3.fold_halo_penalty:.2f}, veto={veto_frac*100:.1f}%) | "
                f"corr(rv3,adp)={r_corr:.3f}",
                flush=True,
            )

            if args.on_window_done_upload_hf:
                _upload_wave6_window_to_private_hf(
                    repo_id=str(args.on_window_done_upload_hf),
                    private_dir=args.private_out_dir,
                    public_json=args.public_out_json,
                    target_id=tid,
                )

            del ct_vol, p3d_vols, ct_stack_49, p_stacks_49
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if brick_cache is not None:
            brick_cache.clear()
            del brick_cache
            gc.collect()

    print(f"[w6-zoom] ALL {len(public_agg.get('windows', {}))} WINDOWS COMPLETE -> {args.public_out_json}", flush=True)
    return public_agg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-targets-only", action="store_true")
    parser.add_argument("--crop-plans-json", type=Path, default=Path("data/phase3_3d_scout/wave6_hotspot_audit/private_wave6_crop_plans.json"))
    parser.add_argument("--wave5-ribbons-dir", type=Path, default=Path("data/phase3_3d_scout/wave5_ribbons"))
    parser.add_argument("--targets-json", type=Path, default=Path("data/phase3_3d_scout/wave6_zooms/wave6_private_targets.json"))
    parser.add_argument("--targets-npz", type=Path, default=Path("data/phase3_3d_scout/wave6_zooms/wave6_private_targets.npz"))
    parser.add_argument("--catalog", type=Path, default=None)
    parser.add_argument("--gate-summary", type=Path, default=None)
    parser.add_argument("--reader-v3", type=Path, default=None)
    parser.add_argument("--backbone-ckpt", type=Path, default=None)
    parser.add_argument("--t3-2-ckpt", type=Path, default=None)
    parser.add_argument("--t3-2b-ckpt", type=Path, default=None)
    parser.add_argument("--canvas-pad-mode", type=str, default="none")
    parser.add_argument("--private-out-dir", type=Path, default=None)
    parser.add_argument("--public-out-json", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--on-window-done-upload-hf", type=str, default="")
    args = parser.parse_args(argv)

    if args.pack_targets_only:
        pack_wave6_private_targets(
            crop_plans_json=args.crop_plans_json,
            wave5_ribbons_dir=args.wave5_ribbons_dir,
            out_json=args.targets_json,
            out_npz=args.targets_npz,
        )
        return 0

    for req in ("catalog", "reader_v3", "backbone_ckpt", "t3_2_ckpt", "t3_2b_ckpt", "private_out_dir", "public_out_json"):
        if getattr(args, req) is None:
            parser.error(f"--{req.replace('_', '-')} is required unless --pack-targets-only is set")
    run_wave6_zoom_all(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
