"""Phase 3 Wave 3 Private 3-Scroll Reserved-Z Pilot v3 (`M=2` Fast-Path `FusionV2 + TearRim + H4A-4`).

Runs strictly independent crop-local 3D ink inference inside the reserved top-1/3 Z evaluation holdout
(`z >= safe_reserved_z_start`, `<= 2.5 mm` / `256^3` crops) of `PHerc0358`, `PHerc1447`, `PHerc1545`
using Turn-4's sub-15 s/cube prize-legal `M=2` stack:
  - Per-slice coarse umbilicus `(y, x)` orientation vector (`3D Ink Prize Exception 1`),
  - `AlexSychovUN/atlas-mini-h-allowed` (surface extraction only; ZERO global mesh),
  - GPU-batched native `384x384` `reader-v3` (`Q4^FFT` + `tifxyz_robust`),
  - Cube-once `256^3` pure-SSL `dinovol_teacher_backbone.pt` + `SingleKernelCubePyramidSampler` +
    `DinoVolTeacherGuidedAdapterV2` (`W3-1`),
  - `CalibratedMultiReaderFusionV2` (`M=2`) + `compute_tear_rim_suppression` (interior Paganin rim veto),
  - `H4A-4` Two-Level Tilt-Invariant Rank-Preserving 3D Splat (`prepare_rank_preserving_cube`), and
  - `stitch_3d_crops_hann` seamless `448^3` (8-cube, stride 192) ROI assembly.

PRIVATE DISCOVERY RULE: Outputs write strictly to `/content/private_scout_w3/` -> private HF
`bedraggler/vesuvius-p1-ink-ablation/phase3_private_scout/wave3_pilot/` -> gitignored local
`data/phase3_3d_scout/wave3_pilot/`. Never commit candidate unread scroll renders or raw coordinates
into public reports!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    Path("/content/p3/src"),
    Path("/content/p3/scripts"),
    _SCRIPT_DIR.parent / "src",
    _SCRIPT_DIR,
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from colab_eval_phase3_wave1 import normalize_dense_band_and_normal, rescale_ls05_prob
from colab_scout_phase3_pilot import (
    _open_s3_zarr_l0,
    render_private_pilot_figure,
    score_sheet_candidate,
    validate_pilot_roi_compliance,
)
from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, compute_scroll_anchors
from vesuvius_lab.phase2_metrics import evaluate_unsupervised_3d_localization
from vesuvius_lab.phase3_3d_scout import stitch_3d_crops_hann
from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler
from vesuvius_lab.wave3_pipeline import (
    WAVE3_SPLAT_PRESETS,
    WAVE3B_SPLAT_PRESETS,
    apply_fusion_v2_cube_sheets,
    build_wave3_fusion_v2,
    has_fast_eval_stem,
    infer_adapter_v2_cube_sheets_batched,
    infer_reader_v3_cube_sheets_batched,
    is_fast_conv_adapter,
    load_any_dinovol_adapter,
    splat_cube_rank_preserving,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))


def resolve_wave3_pilot_config(eval_summary_path: Path | None) -> dict[str, Any]:
    """Select winning Wave-3 / Wave-3B `M=2` FusionV2 + `H4A-4` settings from eval summary JSON."""
    default_cfg = {
        "fusion_key": "fusion_v2_b0",
        "splat_key": "t4_default",
        "stats_over_valid_box": False,
        "valid_box_mode": "false",
        "collab_blend_weight": 0.0,
        "use_tear_rim": True,
        "alpha_t4": 1.0,
        "air_suppress": 0.0,
        "tau_shift_sigma": -0.10,
    }
    if eval_summary_path is None or not eval_summary_path.is_file():
        return default_cfg
    data = json.loads(eval_summary_path.read_text(encoding="utf-8"))
    best = data.get("hard_gates_summary", {}).get("best_config", {})
    out = dict(default_cfg)
    for k in out:
        if k in best:
            out[k] = best[k]
    if "valid_box_mode" not in best:
        out["valid_box_mode"] = "true" if bool(out["stats_over_valid_box"]) else "false"
    all_presets = {**WAVE3_SPLAT_PRESETS, **WAVE3B_SPLAT_PRESETS}
    if out["splat_key"] not in all_presets or out["splat_key"] == "std":
        out["splat_key"] = "t4_default"
    p_meta = all_presets[out["splat_key"]]
    if "alpha_t4" not in best:
        out["alpha_t4"] = float(p_meta.get("alpha_t4", 1.0))
    if "air_suppress" not in best:
        out["air_suppress"] = float(p_meta.get("air_suppress", 0.0))
    if "tau_shift_sigma" not in best:
        out["tau_shift_sigma"] = float(p_meta.get("tau_shift_sigma", -0.10))
    return out


def run_wave3_pilot_for_scroll(
    scroll_entry: dict[str, Any],
    *,
    surface_model: Any,
    tool: Any,
    cm_rv3: Any,
    adapter: torch.nn.Module,
    teacher_encoder: torch.nn.Module,
    sk_sampler: SingleKernelCubePyramidSampler,
    normalizer: PhysicsRadiometricNormalizer,
    pilot_cfg: dict[str, Any],
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    comp = validate_pilot_roi_compliance(scroll_entry)
    scroll = comp["scroll"]
    voxel_um = comp["voxel_um"]
    side = comp["crop_side"]
    grid = scroll_entry["planned_roi_grid"]
    rz0, ry0, rx0 = (int(v) for v in grid["roi_origin_zyx"])
    rdz, rdy, rdx = (int(v) for v in grid["roi_shape_zyx"])
    origins = [tuple(int(v) for v in c) for c in grid["crop_origins_zyx"]]
    centre_yx = scroll_entry["umbilicus_s0_yx"]  # Legal Exception 1 per-slice umbilicus.

    t_dl = time.perf_counter()
    arr_l0 = _open_s3_zarr_l0(scroll_entry["s3_uri"])
    roi_ct_u8 = np.asarray(arr_l0[rz0 : rz0 + rdz, ry0 : ry0 + rdy, rx0 : rx0 + rdx], dtype=np.uint8)
    dl_s = round(time.perf_counter() - t_dl, 2)
    print(f"[p3w3-pilot] Streamed {scroll} ROI {roi_ct_u8.shape} from S3 in {dl_s}s", flush=True)

    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=float(pilot_cfg["collab_blend_weight"]))
    all_presets = {**WAVE3_SPLAT_PRESETS, **WAVE3B_SPLAT_PRESETS}
    splat_cfg = all_presets[str(pilot_cfg["splat_key"])]
    vb_mode = str(pilot_cfg.get("valid_box_mode", "true" if bool(pilot_cfg.get("stats_over_valid_box", False)) else "false"))
    use_vb = vb_mode == "true"
    use_tear = bool(pilot_cfg["use_tear_rim"])
    low_vram = device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 30 * (1024**3)
    adp_tile_batch = (24 if low_vram else 32) if has_fast_eval_stem(adapter) else (6 if low_vram else 12)
    fusion_label = f"{pilot_cfg['fusion_key']}_{pilot_cfg['splat_key']}"

    layers = np.arange(-8, 9)
    crop_probs: list[np.ndarray] = []
    sheet_candidates: list[dict[str, Any]] = []
    total_sheets = 0
    cube_times: list[float] = []
    tear_means_all: list[float] = []

    for c_idx, (oz, oy, ox) in enumerate(origins):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_c = time.perf_counter()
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
            cube_times.append(time.perf_counter() - t_c)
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
        for k in range(count):
            stack_t = torch.stack([tool.sample(ct_t, pts_k[k] + float(ly_off) * nrm_k[k]) for ly_off in layers]).round() * msk_k[k]
            stacks_u8_list.append(np.clip(stack_t.cpu().numpy(), 0.0, 255.0).astype(np.uint8))

        # Fast-path M=2 inference: GPU-batched native 384x384 reader-v3 + single-kernel cube-once AdapterV2.
        p_rv3_list, rv3_meta = infer_reader_v3_cube_sheets_batched(
            cm_rv3,
            stacks_u8_list,
            msk_np,
            device,
            canvas_size=384,
            batch_size=16,
            q4_align=True,
            stats_over_valid_box=use_vb,
            valid_box_mode=vb_mode,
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
        fused_2d_list, tear_means = apply_fusion_v2_cube_sheets(
            fusion_mod,
            p_rv3_list,
            p_adp_list,
            stacks_u8_list,
            msk_np,
            pts_np,
            anchors,
            vol_shape_zyx=(side, side, side),
            use_tear_rim=use_tear,
            device=device,
        )
        tear_means_all.extend(tear_means)

        for k in range(count):
            meta_k = rv3_meta[k]
            cand_m = score_sheet_candidate(fused_2d_list[k], msk_np[k], float(meta_k.get("coherence", 0.0)))
            if cand_m["score"] > 0.0:
                sheet_candidates.append(
                    {
                        "cube_idx": c_idx,
                        "cube_origin_zyx": [oz, oy, ox],
                        "sheet_idx": k,
                        "fusion_name": fusion_label,
                        "fiber_angle_deg": float(meta_k.get("fiber_angle_deg", 0.0)),
                        "coherence": float(meta_k.get("coherence", 0.0)),
                        "mid_ct_u8": stacks_u8_list[k][stacks_u8_list[k].shape[0] // 2].copy(),
                        "prob_rv3_rescaled": rescale_ls05_prob(p_rv3_list[k]).copy(),
                        "prob_fused": fused_2d_list[k].copy(),
                        "valid_mask": msk_np[k].copy(),
                        **cand_m,
                    }
                )

        cube_prob_3d, splat_t = splat_cube_rank_preserving(
            pts_np,
            nrm_np,
            msk_np,
            fused_2d_list,
            stacks_u8_list,
            raw_cube,
            anchors,
            band_3d=band_3d,
            normal_3d=normal_3d,
            splat_offsets=splat_cfg["splat_offsets"],
            normal_step=float(splat_cfg["normal_step"]),
            rescale_ls05=False,
            alpha_t4=float(pilot_cfg.get("alpha_t4", splat_cfg.get("alpha_t4", 1.0))),
            air_suppress=float(pilot_cfg.get("air_suppress", splat_cfg.get("air_suppress", 0.0))),
            tau_shift_sigma=float(pilot_cfg.get("tau_shift_sigma", splat_cfg.get("tau_shift_sigma", -0.10))),
            chunk_size=int(splat_cfg["chunk_size"]),
            device=device,
        )
        crop_probs.append(cube_prob_3d)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_c = time.perf_counter() - t_c
        cube_times.append(dt_c)
        print(
            f"[p3w3-pilot] {scroll} cube {c_idx + 1}/{len(origins)} sheets={count} "
            f"max_p3d={float(cube_prob_3d.max()):.3f} splat={splat_t['total_s']:.2f}s total={dt_c:.2f}s",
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
    sheet_candidates.sort(key=lambda x: float(x["score"]), reverse=True)
    top_sheets = sheet_candidates[:5]

    summary_stats = {
        "scroll": scroll,
        "voxel_um": voxel_um,
        "crop_side": side,
        "crop_extent_um": comp["crop_extent_um"],
        "n_crops": len(origins),
        "safe_reserved_z_start": comp["safe_reserved_z_start"],
        "roi_origin_zyx": [rz0, ry0, rx0],
        "roi_shape_zyx": [rdz, rdy, rdx],
        "s3_stream_s": dl_s,
        "mean_sec_per_cube": round(float(np.mean(cube_times)), 2) if cube_times else 0.0,
        "max_sec_per_cube": round(float(np.max(cube_times)), 2) if cube_times else 0.0,
        "total_sheets_extracted": total_sheets,
        "qualifying_sheets": len(sheet_candidates),
        "mean_tear_rim_risk": round(float(np.mean(tear_means_all)), 5) if tear_means_all else 0.0,
        "hessian_sheet_energy": round(float(u_rep.sheet_energy_concentration), 4),
        "hessian_air_spill": round(float(u_rep.air_gap_spill_ratio), 4),
        "vox_frac_ge_05": round(float(np.mean(stitched_prob_3d >= 0.5)), 6),
        "max_stitched_prob": round(float(stitched_prob_3d.max()), 4),
        "pilot_cfg": pilot_cfg,
        "top_sheets_meta": [
            {
                "cube_idx": s["cube_idx"],
                "cube_origin_zyx": s["cube_origin_zyx"],
                "sheet_idx": s["sheet_idx"],
                "score": s["score"],
                "p995": s["p995"],
                "p50": s["p50"],
                "valid_frac": s["valid_frac"],
                "coherence": round(s["coherence"], 4),
                "fiber_angle_deg": round(s["fiber_angle_deg"], 2),
            }
            for s in top_sheets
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
        top_sheets,
        summary_stats,
        out_png,
    )
    print(
        f"[p3w3-pilot] {scroll} DONE | mean={summary_stats['mean_sec_per_cube']:.2f}s/c | "
        f"H_sheet={summary_stats['hessian_sheet_energy']} | air_spill={summary_stats['hessian_air_spill']} | "
        f"p>=0.5={summary_stats['vox_frac_ge_05'] * 100:.3f}% -> {out_png}",
        flush=True,
    )
    return summary_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--eval-summary", type=Path, default=None)
    parser.add_argument("--scrolls", nargs="+", default=["PHerc0358", "PHerc1447", "PHerc1545"])
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--adapter-ckpt", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    from colab_eval_phase2 import _load_villa_reader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pilot_cfg = resolve_wave3_pilot_config(args.eval_summary)
    print(f"[p3w3-pilot] Resolved Wave-3 M=2 pilot config: {pilot_cfg}", flush=True)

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
    adapter, adp_meta = load_any_dinovol_adapter(args.adapter_ckpt, device)
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

    results: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "private_discovery_only": True,
        "pilot_cfg": pilot_cfg,
        "adapter_ckpt": str(args.adapter_ckpt.name),
        "adapter_arch": adp_meta.get("arch"),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "scrolls": {},
    }

    for sc_name in args.scrolls:
        if sc_name not in by_scroll:
            print(f"[p3w3-pilot] WARNING: {sc_name} missing from catalog; skipping.", flush=True)
            continue
        results["scrolls"][sc_name] = run_wave3_pilot_for_scroll(
            by_scroll[sc_name],
            surface_model=surface_model,
            tool=tool,
            cm_rv3=cm_rv3,
            adapter=adapter,
            teacher_encoder=teacher_encoder,
            sk_sampler=sk_sampler,
            normalizer=normalizer,
            pilot_cfg=pilot_cfg,
            device=device,
            out_dir=args.out_dir,
        )

    out_json = args.out_dir / "private_pilot_summary.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[p3w3-pilot] ALL SCROLLS COMPLETE -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
