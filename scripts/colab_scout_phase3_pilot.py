"""Private 2-Scroll Reserved-Z 3D Ink Prize Scouting Pilot (`<= 2.5 mm` / `256^3` Independent Crops).

Runs strictly independent crop-local 3D ink inference inside the reserved top-1/3 Z evaluation holdout
(`z >= safe_reserved_z_start`) of selected Grand Prize scrolls (default: `PHerc0358`, `PHerc1447`)
using only prize-legal components:
  - Per-slice coarse umbilicus `(y, x)` orientation vector (`3D Ink Prize Exception 1`),
  - `AlexSychovUN/atlas-mini-h-allowed` (`12,868` non-reserved cubes, ZERO global mesh),
  - `reader-v3 (+ Q4^FFT)` + calibrated `SteerableSO2` (`P2-3` + `P2-4`) via `CalibratedMultiReaderFusion`,
  - Turn-3 `splat_sheets_pressed_seam_3d` joint multi-sheet competitive 3D attribution, and
  - `stitch_3d_crops_hann` seamless `448^3` (8-cube, stride 192) ROI assembly.

PRIVATE DISCOVERY RULE: All outputs write strictly to ephemeral Colab `/content/private_scout_w1/` ->
private HF `bedraggler/vesuvius-p1-ink-ablation/phase3_private_scout/` -> local gitignored
`data/phase3_3d_scout/wave1_pilot/`. Never commit candidate unread scroll renders into public reports.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
import matplotlib.pyplot as plt
import numpy as np
import torch
import zarr

_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    Path("/content/p3/src"),
    Path("/content/p3/scripts"),
    _SCRIPT_DIR.parent / "src",
    _SCRIPT_DIR,
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from vesuvius_lab.coscientist_operators import compute_scroll_anchors
from vesuvius_lab.crop3d_adapter import splat_sheets_pressed_seam_3d
from vesuvius_lab.phase2_metrics import evaluate_unsupervised_3d_localization
from vesuvius_lab.phase3_3d_scout import stitch_3d_crops_hann
from vesuvius_lab.prize_3d_compliance import RESERVED_SCROLL_INDEX, audit_3d_crop_size, normalize_scroll_id

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))


def validate_pilot_roi_compliance(scroll_entry: dict[str, Any]) -> dict[str, Any]:
    """Verify every crop in `scroll_entry` strictly obeys `<= 2.5 mm` and `z >= safe_reserved_z_start`."""
    scroll = str(scroll_entry["scroll"])
    key = normalize_scroll_id(scroll)
    spec = RESERVED_SCROLL_INDEX.get(key)
    if spec is None:
        raise ValueError(f"Scroll {scroll!r} is not in the 13 reserved Grand Prize scrolls.")

    grid = scroll_entry["planned_roi_grid"]
    side = int(grid["crop_side"])
    voxel_um = float(scroll_entry.get("voxel_um", spec.voxel_um))
    finding = audit_3d_crop_size((side, side, side), voxel_um, label=f"{scroll}_pilot_crop")
    if not finding.compliant:
        raise ValueError(f"Non-compliant 3D crop size for {scroll}: {finding.message}")

    safe_z = max(
        int(spec.reserved_z_start),
        int(scroll_entry.get("safe_reserved_z_start", spec.reserved_z_start)),
    )
    rz0 = int(grid["roi_origin_zyx"][0])
    if rz0 < safe_z:
        raise ValueError(f"ROI origin z0={rz0} enters non-reserved zone (< safe_reserved_z_start={safe_z}) for {scroll}")

    origins = [tuple(int(v) for v in c) for c in grid["crop_origins_zyx"]]
    for oz, oy, ox in origins:
        if oz < safe_z:
            raise ValueError(f"Crop origin z={oz} enters non-reserved zone (< {safe_z}) for {scroll}")
        if oz + side > spec.shape_zyx[0] or oy < 0 or oy + side > spec.shape_zyx[1] or ox < 0 or ox + side > spec.shape_zyx[2]:
            raise ValueError(f"Crop origin {(oz, oy, ox)} + {side} exceeds {scroll} shape {spec.shape_zyx}")

    return {
        "scroll": spec.scroll,
        "safe_reserved_z_start": safe_z,
        "crop_side": side,
        "voxel_um": voxel_um,
        "crop_extent_um": round(side * voxel_um, 3),
        "n_crops": len(origins),
        "compliant": True,
    }


def score_sheet_candidate(
    prob_fused: np.ndarray,
    valid_mask: np.ndarray,
    coherence: float,
) -> dict[str, float]:
    """Score a flattened 2D sheet surface by coherent stroke-like ink contrast over valid papyrus support."""
    m = np.asarray(valid_mask, dtype=bool)
    valid_frac = float(np.mean(m)) if m.size else 0.0
    if valid_frac < 0.18 or int(m.sum()) < 256:
        return {"score": -1.0, "valid_frac": round(valid_frac, 4), "p995": 0.0, "p50": 0.0, "frac_ge_05": 0.0}
    vals = np.asarray(prob_fused, dtype=np.float32)[m]
    p50 = float(np.percentile(vals, 50.0))
    p995 = float(np.percentile(vals, 99.5))
    contrast = max(0.0, p995 - p50)
    coh_w = 0.5 + 0.5 * float(np.clip(coherence, 0.0, 1.0))
    score = contrast * math.sqrt(valid_frac) * coh_w
    return {
        "score": round(score, 5),
        "valid_frac": round(valid_frac, 4),
        "p995": round(p995, 4),
        "p50": round(p50, 4),
        "frac_ge_05": round(float(np.mean(vals >= 0.5)), 5),
    }


def render_private_pilot_figure(
    scroll: str,
    voxel_um: float,
    roi_origin_zyx: tuple[int, int, int],
    safe_reserved_z_start: int,
    roi_ct_u8: np.ndarray,
    stitched_prob_3d: np.ndarray,
    top_sheets: Sequence[dict[str, Any]],
    summary_stats: dict[str, Any],
    out_png: Path,
) -> None:
    """Render a private multi-panel 3D MIP + top-3 flattened 2D sheet letter-hunting inspection figure."""
    n_sheets_show = min(3, len(top_sheets))
    n_rows = 1 + max(1, n_sheets_show)
    fig, axes = plt.subplots(n_rows, 3, figsize=(14.5, 4.5 * n_rows), dpi=160)
    axes = np.atleast_2d(axes)
    fig.patch.set_facecolor("#111317")

    rz, ry, rx = roi_ct_u8.shape
    mid_z = rz // 2
    mid_y = ry // 2
    bar_1mm = max(8, int(round(1000.0 / max(voxel_um, 1.0))))

    # Row 0: Stitched 448^3 overview (Central XY CT | XY Z-MIP of 3D Ink | XZ Cross-Section MIP)
    xy_ct = roi_ct_u8[mid_z]
    p1, p99 = np.percentile(xy_ct, [1.0, 99.5])
    if p99 <= p1:
        p1, p99 = 0.0, 255.0
    axes[0, 0].imshow(xy_ct, cmap="gray", vmin=float(p1), vmax=float(p99))
    bar_len = min(bar_1mm, rx // 3)
    axes[0, 0].plot([16, 16 + bar_len], [ry - 18, ry - 18], color="#00e5ff", linewidth=3.0)
    axes[0, 0].text(16, ry - 28, "1 mm", color="#00e5ff", fontsize=8.5, fontweight="bold")
    axes[0, 0].set_title(
        f"{scroll} Stitched {rz}x{ry}x{rx} CT (z={roi_origin_zyx[0] + mid_z} >= {safe_reserved_z_start})",
        color="#f8f8f2",
        fontsize=9.5,
    )

    # Central 64-slice Z-slab MIP shows crisp local wraps without cluttering across 448 slices.
    z_lo, z_hi = max(0, mid_z - 32), min(rz, mid_z + 32)
    xy_mip = stitched_prob_3d[z_lo:z_hi].max(axis=0)
    axes[0, 1].imshow(xy_mip, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[0, 1].set_title(
        f"3D Ink Z-Slab MIP (z=[{z_lo}:{z_hi}]) | max={float(stitched_prob_3d.max()):.3f} | "
        f"p>=0.5: {summary_stats.get('vox_frac_ge_05', 0.0) * 100:.3f}%",
        color="#f8f8f2",
        fontsize=9.0,
    )

    xz_mip = stitched_prob_3d[:, max(0, mid_y - 16) : min(ry, mid_y + 16), :].max(axis=1)
    axes[0, 2].imshow(xz_mip, cmap="inferno", vmin=0.0, vmax=1.0, aspect="auto")
    axes[0, 2].set_title(
        f"3D Anti-Bleed X-Z Cross-Section MIP | H_sheet={summary_stats.get('hessian_sheet_energy')} | "
        f"air_spill={summary_stats.get('hessian_air_spill')}",
        color="#f8f8f2",
        fontsize=9.0,
    )

    # Rows 1..3: Top-3 highest-signal extracted 2D flattened sheets for human letterform inspection.
    for s_idx in range(max(1, n_sheets_show)):
        row_i = 1 + s_idx
        if s_idx >= len(top_sheets):
            for c_i in range(3):
                axes[row_i, c_i].set_facecolor("#181b22")
                axes[row_i, c_i].text(
                    0.5, 0.5, "No qualifying sheet extracted", color="#bd93f9", ha="center", va="center", transform=axes[row_i, c_i].transAxes
                )
            continue
        sh = top_sheets[s_idx]
        ct_2d = sh["mid_ct_u8"]
        p_rv3 = sh["prob_rv3_rescaled"]
        p_fus = sh["prob_fused"]
        m_2d = sh["valid_mask"]
        sh_h, sh_w = ct_2d.shape

        axes[row_i, 0].imshow(ct_2d, cmap="gray", vmin=0, vmax=255)
        b_s = min(bar_1mm, max(8, sh_w // 3))
        axes[row_i, 0].plot([10, 10 + b_s], [sh_h - 12, sh_h - 12], color="#00e5ff", linewidth=2.5)
        axes[row_i, 0].set_title(
            f"Top-{s_idx + 1} Sheet CT (cube {sh['cube_idx']}, k={sh['sheet_idx']})\n"
            f"Q4={sh['fiber_angle_deg']:+.1f} deg, coh={sh['coherence']:.2f}, valid={sh['valid_frac']:.2f}",
            color="#f8f8f2",
            fontsize=8.5,
        )

        axes[row_i, 1].imshow(np.where(m_2d, p_rv3, 0.0), cmap="inferno", vmin=0.0, vmax=1.0)
        axes[row_i, 1].set_title(
            f"reader_v3_q4fft (rescaled LS0.5)\np99.5={float(np.percentile(p_rv3[m_2d], 99.5)):.3f}",
            color="#f8f8f2",
            fontsize=8.5,
        )

        axes[row_i, 2].imshow(np.where(m_2d, p_fus, 0.0), cmap="inferno", vmin=0.0, vmax=1.0)
        axes[row_i, 2].set_title(
            f"Turn-3 Calibrated Fusion ({sh['fusion_name']})\n"
            f"score={sh['score']:.3f} | p99.5={sh['p995']:.3f} | p50={sh['p50']:.3f}",
            color="#f8f8f2",
            fontsize=8.5,
        )

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#44475a")

    fig.suptitle(
        f"PRIVATE — RESERVED TOP-1/3 Z PILOT — DO NOT PUBLISH | {scroll} ({voxel_um:.3f} um, 8x 256^3 Independent Crops)",
        color="#ff79c6",
        fontsize=12.0,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.968))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _open_s3_zarr_l0(s3_uri: str):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*metadata\\.json.*")
        store = zarr.storage.FsspecStore.from_url(
            s3_uri,
            read_only=True,
            storage_options={"anon": True},
        )
        try:
            root = zarr.open_group(store=store, mode="r")
        except Exception:
            root = zarr.open_group(store=store, mode="r", zarr_format=2)
        return root["0"]


def resolve_splat_preset(splat_mode: str) -> dict[str, Any]:
    """Resolve Wave-1 or Wave-2 named splat mode into exact `splat_sheets_pressed_seam_3d` kwargs."""
    try:
        from colab_eval_phase3_wave2 import SPLAT_PRESETS

        if splat_mode in SPLAT_PRESETS:
            return dict(SPLAT_PRESETS[splat_mode])
    except Exception:
        pass
    if splat_mode == "pressed_seam_dense":
        return {"kind": "pressed_seam", "use_dense": True}
    if splat_mode == "std":
        return {"kind": "std"}
    return {"kind": "pressed_seam", "use_dense": False}


def run_pilot_for_scroll(
    scroll_entry: dict[str, Any],
    *,
    surface_model,
    tool,
    cm_rv3,
    cm_v3,
    cm_v4,
    fusion_mod,
    fusion_name: str,
    rescale_primary_ls05: bool,
    splat_mode: str,
    device: torch.device,
    out_dir: Path,
    adapter=None,
    teacher_encoder=None,
    sampler=None,
    normalizer=None,
    fusion_m3_mod=None,
) -> dict[str, Any]:
    from colab_eval_phase2 import infer_flat_stack
    from colab_eval_phase3_wave1 import apply_fusion_2d, normalize_dense_band_and_normal, rescale_ls05_prob

    splat_cfg = resolve_splat_preset(splat_mode)
    use_adapter = (
        adapter is not None
        and teacher_encoder is not None
        and sampler is not None
        and normalizer is not None
        and (fusion_name.startswith("t3_4_") or fusion_name in ("t3_3_cyl144_swa", "t3_2_flat_swa"))
    )
    if use_adapter or splat_cfg.get("kind") == "std":
        from colab_eval_phase3_wave2 import _splat_std_cube, apply_m3_fusion_2d, infer_adapter_cube_sheets

    comp = validate_pilot_roi_compliance(scroll_entry)
    scroll = comp["scroll"]
    voxel_um = comp["voxel_um"]
    side = comp["crop_side"]
    grid = scroll_entry["planned_roi_grid"]
    rz0, ry0, rx0 = (int(v) for v in grid["roi_origin_zyx"])
    rdz, rdy, rdx = (int(v) for v in grid["roi_shape_zyx"])
    origins = [tuple(int(v) for v in c) for c in grid["crop_origins_zyx"]]
    centre_yx = scroll_entry["umbilicus_s0_yx"]  # Legal per-slice Exception 1 umbilicus!

    t_dl = time.time()
    arr_l0 = _open_s3_zarr_l0(scroll_entry["s3_uri"])
    roi_ct_u8 = np.asarray(arr_l0[rz0 : rz0 + rdz, ry0 : ry0 + rdy, rx0 : rx0 + rdx], dtype=np.uint8)
    dl_s = round(time.time() - t_dl, 2)
    print(f"[p3-pilot] Streamed {scroll} ROI {roi_ct_u8.shape} from S3 in {dl_s}s", flush=True)

    layers = np.arange(-8, 9)
    crop_probs: list[np.ndarray] = []
    sheet_candidates: list[dict[str, Any]] = []
    total_sheets = 0
    cube_times: list[float] = []

    for c_idx, (oz, oy, ox) in enumerate(origins):
        t_c = time.time()
        lz, ly, lx = oz - rz0, oy - ry0, ox - rx0
        raw_cube = np.ascontiguousarray(roi_ct_u8[lz : lz + side, ly : ly + side, lx : lx + side], dtype=np.uint8)
        anchors = compute_scroll_anchors(raw_cube, voxel_size_um=voxel_um)

        ct_t = torch.from_numpy(raw_cube.astype(np.float32)).to(device)
        axis = torch.arange(side, device=device).float()
        to_centre = torch.zeros(3, side, side, side, device=device)
        to_centre[1] = (float(centre_yx[0]) - float(oy) - axis)[None, :, None]
        to_centre[2] = (float(centre_yx[1]) - float(ox) - axis)[None, None, :]

        surf_out = tool.predict_surface(surface_model, ct_t, to_centre)
        sheets = tool.split_sheets(*surf_out)
        if sheets is None:
            crop_probs.append(np.zeros((side, side, side), dtype=np.float32))
            cube_times.append(time.time() - t_c)
            continue

        pts_k, nrm_k, msk_k = sheets
        band_raw = surf_out[0] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 1 else None
        norm_raw = surf_out[1] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 2 else None
        band_3d, normal_3d = normalize_dense_band_and_normal(band_raw, norm_raw, pts_k, nrm_k, msk_k, cube_side=side)

        count = int(msk_k.shape[0])
        total_sheets += count
        pts_np = pts_k.detach().float().cpu().numpy()
        nrm_np = nrm_k.detach().float().cpu().numpy()
        msk_np = msk_k.detach().cpu().numpy().astype(bool)

        stacks_u8_list: list[np.ndarray] = []
        stacks_f32: list[np.ndarray] = []
        for k in range(count):
            stack_t = torch.stack([tool.sample(ct_t, pts_k[k] + float(ly_off) * nrm_k[k]) for ly_off in layers]).round() * msk_k[k]
            stack_u8 = np.clip(stack_t.cpu().numpy(), 0.0, 255.0).astype(np.uint8)
            stacks_u8_list.append(stack_u8)
            stacks_f32.append(stack_u8.astype(np.float32))

        adp_probs_2d: list[np.ndarray] | None = None
        if use_adapter:
            adp_probs_2d = infer_adapter_cube_sheets(
                adapter,
                teacher_encoder,
                sampler,
                normalizer,
                raw_cube,
                pts_np,
                nrm_np,
                msk_np,
                stacks_u8_list,
                anchors,
                device,
                patch_xy=128,
                overlap=0.5,
                tile_batch=8,
            )

        fused_2d_list: list[np.ndarray] = []
        for k in range(count):
            stack_u8 = stacks_u8_list[k]
            p_rv3, meta_q4 = infer_flat_stack(
                cm_rv3, stack_u8, device, patch_xy=128, overlap=0.5, batch_size=24, reverse_z=False, q4_align=True, anchors=anchors
            )
            p_ver: np.ndarray | None = None
            if cm_v3 is not None and cm_v4 is not None and (fusion_mod is not None or fusion_m3_mod is not None):
                p_v3, _ = infer_flat_stack(
                    cm_v3, stack_u8, device, patch_xy=128, overlap=0.5, batch_size=24, reverse_z=False, q4_align=False, anchors=anchors
                )
                p_v4, _ = infer_flat_stack(
                    cm_v4, stack_u8, device, patch_xy=128, overlap=0.5, batch_size=24, reverse_z=False, q4_align=False, anchors=anchors
                )
                p_ver = 0.5 * (p_v3 + p_v4)

            if fusion_name == "t3_4_prim_fusion" and adp_probs_2d is not None and fusion_m3_mod is not None and p_ver is not None:
                p_use = apply_m3_fusion_2d(
                    fusion_m3_mod,
                    p_rv3,
                    adp_probs_2d[k],
                    p_ver,
                    stack_u8,
                    anchors,
                    coherence_val=float(meta_q4["coherence"]),
                    device=device,
                )
            elif fusion_name == "t3_4_ver_fusion" and adp_probs_2d is not None and fusion_mod is not None and p_ver is not None:
                p_use = apply_fusion_2d(
                    fusion_mod,
                    p_rv3,
                    0.5 * (p_ver + adp_probs_2d[k]),
                    stack_u8,
                    anchors,
                    coherence_val=float(meta_q4["coherence"]),
                    rescale_primary_ls05=True,
                    device=device,
                )
            elif fusion_name in ("t3_3_cyl144_swa", "t3_2_flat_swa") and adp_probs_2d is not None:
                p_use = adp_probs_2d[k]
            elif fusion_mod is not None and p_ver is not None:
                p_use = apply_fusion_2d(
                    fusion_mod,
                    p_rv3,
                    p_ver,
                    stack_u8,
                    anchors,
                    coherence_val=float(meta_q4["coherence"]),
                    rescale_primary_ls05=rescale_primary_ls05,
                    device=device,
                )
            else:
                p_use = rescale_ls05_prob(p_rv3)

            fused_2d_list.append(p_use)
            cand_m = score_sheet_candidate(p_use, msk_np[k], float(meta_q4["coherence"]))
            if cand_m["score"] > 0.0:
                sheet_candidates.append(
                    {
                        "cube_idx": c_idx,
                        "cube_origin_zyx": list((oz, oy, ox)),
                        "sheet_idx": k,
                        "fusion_name": fusion_name,
                        "fiber_angle_deg": float(meta_q4["fiber_angle_deg"]),
                        "coherence": float(meta_q4["coherence"]),
                        "mid_ct_u8": stack_u8[stack_u8.shape[0] // 2].copy(),
                        "prob_rv3_rescaled": rescale_ls05_prob(p_rv3).copy(),
                        "prob_fused": p_use.copy(),
                        "valid_mask": msk_np[k].copy(),
                        **cand_m,
                    }
                )

        if splat_cfg.get("kind") == "std":
            cube_prob_3d = _splat_std_cube(fused_2d_list, pts_np, nrm_np, msk_np, side)
        else:
            use_dense = bool(splat_cfg.get("use_dense", False))
            extra_kw = {
                k: v
                for k, v in splat_cfg.items()
                if k
                in (
                    "splat_offsets",
                    "tau_recto_comp",
                    "tau_verso_comp",
                    "s_null_anchor",
                    "core_pap_offset_sig",
                    "core_pap_floor",
                    "sigma_recto_decay",
                    "sigma_verso_decay",
                    "support_range",
                    "voxel_air_suppress",
                )
            }
            cube_prob_3d = splat_sheets_pressed_seam_3d(
                pts_np,
                nrm_np,
                msk_np,
                fused_2d_list,
                stacks_f32,
                raw_cube,
                anchors=anchors,
                band_3d=band_3d if use_dense else None,
                normal_3d=normal_3d if use_dense else None,
                layers=layers.astype(np.float32),
                use_fiber_jump=True,
                return_diagnostics=False,
                backend="auto",
                device=device,
                **extra_kw,
            )
        crop_probs.append(cube_prob_3d)
        dt_c = time.time() - t_c
        cube_times.append(dt_c)
        print(
            f"[p3-pilot] {scroll} cube {c_idx + 1}/{len(origins)} origin={(oz, oy, ox)} "
            f"sheets={count} max_p3d={float(cube_prob_3d.max()):.3f} ({dt_c:.1f}s)",
            flush=True,
        )

    stitched_prob_3d = stitch_3d_crops_hann(
        origins,
        crop_probs,
        roi_origin_zyx=(rz0, ry0, rx0),
        roi_shape_zyx=(rdz, rdy, rdx),
        edge_floor=0.05,
    )
    u_rep = evaluate_unsupervised_3d_localization(
        stitched_prob_3d[::4, ::4, ::4],
        roi_ct_u8[::4, ::4, ::4].astype(np.float32),
        voxel_size_um=voxel_um * 4.0,
        hessian_sigma_vx=1.0,
    )

    sheet_candidates.sort(key=lambda item: item["score"], reverse=True)
    top_3 = sheet_candidates[:3]
    summary_stats = {
        "scroll": scroll,
        "compliance": comp,
        "roi_origin_zyx": [rz0, ry0, rx0],
        "roi_shape_zyx": [rdz, rdy, rdx],
        "umbilicus_s0_yx": list(centre_yx),
        "fusion_name": fusion_name,
        "splat_mode": splat_mode,
        "s3_download_s": dl_s,
        "mean_sec_per_cube": round(float(np.mean(cube_times)), 2) if cube_times else 0.0,
        "total_extracted_sheets": int(total_sheets),
        "qualifying_sheets": len(sheet_candidates),
        "stitched_max_prob": round(float(stitched_prob_3d.max()), 4),
        "stitched_p999_prob": round(float(np.percentile(stitched_prob_3d, 99.9)), 4),
        "vox_frac_ge_035": round(float(np.mean(stitched_prob_3d >= 0.35)), 6),
        "vox_frac_ge_05": round(float(np.mean(stitched_prob_3d >= 0.50)), 6),
        "vox_frac_ge_065": round(float(np.mean(stitched_prob_3d >= 0.65)), 6),
        "hessian_sheet_energy": round(float(u_rep.sheet_energy_concentration), 4),
        "hessian_air_spill": round(float(u_rep.air_gap_spill_ratio), 4),
        "top_sheets_meta": [
            {
                "rank": i + 1,
                "cube_idx": s["cube_idx"],
                "cube_origin_zyx": s["cube_origin_zyx"],
                "sheet_idx": s["sheet_idx"],
                "score": s["score"],
                "p995": s["p995"],
                "p50": s["p50"],
                "frac_ge_05": s["frac_ge_05"],
                "valid_frac": s["valid_frac"],
                "fiber_angle_deg": s["fiber_angle_deg"],
                "coherence": s["coherence"],
            }
            for i, s in enumerate(top_3)
        ],
    }

    out_png = out_dir / f"private_pilot_{scroll}.png"
    render_private_pilot_figure(
        scroll,
        voxel_um,
        (rz0, ry0, rx0),
        comp["safe_reserved_z_start"],
        roi_ct_u8,
        stitched_prob_3d,
        top_3,
        summary_stats,
        out_png,
    )
    summary_stats["preview_png"] = out_png.name
    return summary_stats


def main(argv: list[str] | None = None) -> int:
    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import build_fusion_module

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="Path to gp_reserved_z_scout_catalog.json")
    parser.add_argument("--eval-summary", type=Path, default=None, help="Optional p3_wave1_eval_summary.json")
    parser.add_argument("--cal-json", type=Path, required=True, help="Path to calibration_params.json")
    parser.add_argument("--scrolls", nargs="+", default=["PHerc0358", "PHerc1447"])
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--verifier-3", type=Path, required=True)
    parser.add_argument("--verifier-4", type=Path, required=True)
    parser.add_argument("--adapter-ckpt", type=Path, default=None, help="Optional DinoVolTeacherGuidedAdapter ckpt")
    parser.add_argument("--t3-2-ckpt", type=Path, default=None, help="Optional T3-2 flat adapter ckpt")
    parser.add_argument("--t3-3-ckpt", type=Path, default=None, help="Optional T3-3 cyl144 adapter ckpt")
    parser.add_argument("--backbone-ckpt", type=Path, default=None, help="Optional dinovol_teacher_backbone.pt")
    parser.add_argument("--splat-preset", type=str, default=None, help="Optional override splat preset name")
    parser.add_argument("--fusion-override", type=str, default=None, help="Optional override fusion mode")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/private_scout_w1"))
    args = parser.parse_args(argv)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    by_scroll = {normalize_scroll_id(s["scroll"]): s for s in catalog["scrolls"]}
    cal_info = json.loads(args.cal_json.read_text(encoding="utf-8"))

    # Auto-select winning (fusion, splat, adapter) from eval summary if provided.
    fusion_name = "t3_1_cal_fusion"
    splat_mode = "pressed_seam_dense"
    rec_adapter = "t3_3_cyl144_swa"
    if args.eval_summary is not None and args.eval_summary.is_file():
        ev = json.loads(args.eval_summary.read_text(encoding="utf-8"))
        pg = ev.get("promotion_gates", {})
        fusion_name = str(pg.get("recommended_pilot_fusion", fusion_name))
        splat_mode = str(pg.get("recommended_pilot_splat", splat_mode))
        rec_adapter = str(pg.get("recommended_adapter", rec_adapter))
    if args.fusion_override:
        fusion_name = str(args.fusion_override)
    if args.splat_preset:
        splat_mode = str(args.splat_preset)

    is_rescaled = fusion_name in ("t3_1_rescaled_fusion", "t3_4_ver_fusion", "t3_4_prim_fusion")
    rescale_ls05 = fusion_name in ("t3_1_cal_fusion", "t3_1_rescaled_fusion", "t3_4_ver_fusion", "t3_4_prim_fusion")
    t_rv3 = 1.0 if is_rescaled else float(cal_info.get("reader_v3", {}).get("temperature", 1.0))
    b_rv3 = 0.0 if is_rescaled else float(cal_info.get("reader_v3", {}).get("bias", 0.0))
    t_ver = 1.0 if is_rescaled else float(cal_info.get("verifier_ens34", {}).get("temperature", 1.0))
    b_ver = 0.0 if is_rescaled else float(cal_info.get("verifier_ens34", {}).get("bias", 0.0))
    fusion_mod = build_fusion_module(t_rv3, b_rv3, t_ver, b_ver) if (fusion_name.startswith("t3_1_") or fusion_name == "t3_4_ver_fusion") else None
    fusion_m3_mod = None
    if fusion_name == "t3_4_prim_fusion":
        from colab_eval_phase3_wave2 import build_m3_fusion_module

        fusion_m3_mod = build_m3_fusion_module(rv3_weight=0.65, adapter_weight=0.35)

    repo_dir = BENCH_ROOT / "incrop-3d-ink"
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    import incrop_3d_ink as tool

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_path = args.backbone_ckpt or (repo_dir / "weights" / "dinovol_teacher_backbone.pt")
    surface_model = tool.load_surface_model(
        repo_dir / "weights" / "atlas-mini-h.safetensors",
        backbone=backbone_path,
    )
    cm_rv3 = _load_villa_reader(args.reader_v3, device)
    need_ver = fusion_mod is not None or fusion_m3_mod is not None
    cm_v3 = _load_villa_reader(args.verifier_3, device) if need_ver else None
    cm_v4 = _load_villa_reader(args.verifier_4, device) if need_ver else None

    chosen_adp_ckpt = args.adapter_ckpt
    if chosen_adp_ckpt is None:
        if rec_adapter == "t3_2_flat_swa" and args.t3_2_ckpt is not None and args.t3_2_ckpt.is_file():
            chosen_adp_ckpt = args.t3_2_ckpt
        elif args.t3_3_ckpt is not None and args.t3_3_ckpt.is_file():
            chosen_adp_ckpt = args.t3_3_ckpt
        elif args.t3_2_ckpt is not None and args.t3_2_ckpt.is_file():
            chosen_adp_ckpt = args.t3_2_ckpt

    adapter_mod, teacher_enc, sampler_mod, norm_mod = None, None, None, None
    need_adp = fusion_name.startswith("t3_4_") or fusion_name in ("t3_3_cyl144_swa", "t3_2_flat_swa")
    if need_adp and chosen_adp_ckpt is not None and chosen_adp_ckpt.is_file():
        from colab_eval_phase3_wave2 import load_wave2_adapter
        from colab_train_phase3_wave2 import load_frozen_dinovol_teacher
        from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer
        from vesuvius_lab.turn3_operators import CompassRoPEParitySampler

        adapter_mod, _ = load_wave2_adapter(chosen_adp_ckpt, device)
        teacher_enc, _ = load_frozen_dinovol_teacher(backbone_path, device, rope_mode="physical_256")
        sampler_mod = CompassRoPEParitySampler().to(device).eval()
        norm_mod = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
        print(f"[p3-pilot] Loaded Wave-2 adapter {chosen_adp_ckpt.name} + frozen physical_256 teacher.", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pilot_results: list[dict[str, Any]] = []
    for raw_scroll in args.scrolls:
        key = normalize_scroll_id(raw_scroll)
        if key not in by_scroll:
            raise KeyError(f"Scroll {raw_scroll!r} not found in {args.catalog}")
        res = run_pilot_for_scroll(
            by_scroll[key],
            surface_model=surface_model,
            tool=tool,
            cm_rv3=cm_rv3,
            cm_v3=cm_v3,
            cm_v4=cm_v4,
            fusion_mod=fusion_mod,
            fusion_name=fusion_name,
            rescale_primary_ls05=rescale_ls05,
            splat_mode=splat_mode,
            device=device,
            out_dir=args.out_dir,
            adapter=adapter_mod,
            teacher_encoder=teacher_enc,
            sampler=sampler_mod,
            normalizer=norm_mod,
            fusion_m3_mod=fusion_m3_mod,
        )
        pilot_results.append(res)

    out_summary = args.out_dir / "private_pilot_summary.json"
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "private_notice": "PRIVATE reserved top-1/3 Z 3D Ink Prize pilot; do not publish prior to official announcement.",
        "selected_fusion": fusion_name,
        "selected_splat_mode": splat_mode,
        "scrolls": pilot_results,
    }
    out_summary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[p3-pilot] Saved private pilot summary -> {out_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
