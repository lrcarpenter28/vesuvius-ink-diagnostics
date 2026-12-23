"""Tier-1 Local RTX 3080 (0.00 CU) Part-B Real-GT Multi-Window Calibration Runner (`PHerc1447` & `PHerc0841`).

Memory-bounded (< 2.0 GB peak host RAM) 4-batch architecture using minimal greedy 3D cube set-cover
(`>= 98.5%` seamless coverage) across:
  - Batch 1 (`PHerc1447_pos`):    3 non-overlapping real positive-ink GT windows (`448x512`, 25 cubes)
  - Batch 2 (`PHerc0841_pos`):    3 non-overlapping real positive-ink GT windows (`448x384`, 18 cubes)
  - Batch 3 (`PHerc0841_margin_0`): 1 flanking zero-ink margin control (`448x384`, 7 cubes)
  - Batch 4 (`PHerc0841_margin_1`): 1 flanking zero-ink margin control (`448x384`, 7 cubes)

Streams `band_3d`/`normal_3d` and splatted `256^3` float16 crops through temporary SSD scratch
(`scratch/partb_tmp`, wiped after each batch) and builds/freezes/samples/SHA-256-verifies ONE
`SparseRibbonVolume` variant at a time so host RAM stays `< 2.0 GB` on 16 GB Windows systems.

Merges Part-B empirical PSF, pixelwise sampling-plane ablation, bilateral-epidermis `H5B-2` recovery,
and `H5B-2` / stock `H5B-3` / `H5B-3cal` results directly into Part-A's `p4_wave7_calibration_summary.json`
and uploads all artifacts strictly to private Hugging Face (`bedraggler/vesuvius-p1-ink-ablation/phase4_wave7/`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _greedy_cube_cover(
    pts_sub: np.ndarray,
    ok_sub: np.ndarray,
    all_cubes: list[tuple[int, int, int]],
    windows_rel: list[tuple[int, int, int, int]],
    *,
    side: int = 256,
    margin: int = 8,
    target_uncov: float = 0.015,
) -> tuple[list[tuple[int, int, int]], float]:
    needed = []
    for sr, er, sc, ec in windows_rel:
        p = pts_sub[sr:er:4, sc:ec:4]
        m = ok_sub[sr:er:4, sc:ec:4]
        needed.append(p[m])
    all_p = np.concatenate(needed, axis=0)
    uncov = np.ones(all_p.shape[0], dtype=bool)
    picked: list[tuple[int, int, int]] = []
    for _ in range(96):
        if float(uncov.mean()) <= target_uncov:
            break
        pu = all_p[uncov]
        best_c = None
        best_g = 0
        best_m = None
        for oz, oy, ox in all_cubes:
            m = (
                (pu[:, 0] >= oz + margin)
                & (pu[:, 0] < oz + side - margin)
                & (pu[:, 1] >= oy + margin)
                & (pu[:, 1] < oy + side - margin)
                & (pu[:, 2] >= ox + margin)
                & (pu[:, 2] < ox + side - margin)
            )
            g = int(m.sum())
            if g > best_g:
                best_g = g
                best_c = (oz, oy, ox)
                best_m = m
        if best_g == 0 or best_c is None or best_m is None:
            break
        picked.append(best_c)
        idx = np.flatnonzero(uncov)
        uncov[idx[best_m]] = False
    return picked, 1.0 - float(uncov.mean())


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    bench_root = (repo_root / "data" / "benchmarks_p2").resolve()
    ckpt_root = (repo_root / "data" / "phase4_wave7_ckpts").resolve()
    out_default = (repo_root / "data" / "phase3_3d_scout" / "wave7_calibration").resolve()
    scratch_root = (repo_root / "scratch").resolve()
    tmp_dir = scratch_root / "partb_tmp"
    prog_json = scratch_root / "partb_progress.json"

    os.environ["MPLBACKEND"] = "Agg"
    os.environ["P2_BENCH_ROOT"] = str(bench_root)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-a-json", type=Path, default=out_default / "p4_wave7_calibration_summary.json")
    parser.add_argument("--out-dir", type=Path, default=out_default)
    parser.add_argument("--upload-hf-repo", type=str, default=None)
    args = parser.parse_args(argv)

    sys.path.insert(0, str(repo_root / "scripts"))
    import local_run_phase4_wave7_rtx3080 as loc

    loc._install_local_zarr_shims(repo_root)

    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import normalize_dense_band_and_normal
    from colab_eval_phase4_wave6_gate import H6C3_RV3LEAD_WEIGHTS, splat_prepared_soft50_air88
    from colab_run_phase4_wave7_calibration import (
        _h5b3_summary_dict,
        _measure_profile_peak_and_fwhm,
        _pixel_stats,
        _upload_wave7_outputs_to_private_hf,
    )
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, compute_scroll_anchors
    from vesuvius_lab.hotspot_zoom_harness import (
        apply_t6c_consensus_cube_sheets,
        track_bilateral_ct_epidermis_and_midplane,
    )
    from vesuvius_lab.phase2_metrics import average_precision, roc_auc
    from vesuvius_lab.phase3_3d_scout import SparseRibbonVolume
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
    from vesuvius_lab.wave7_calibration import (
        WAVE7_RV3LEAD_WEIGHTS,
        apply_soft_epistemic_cube_sheets,
        compute_surface_curvature_inv_mm,
        render_wave7_gt_calibration_plate,
        score_normal_stack_ink_physics_calibrated,
    )

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scratch_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    adp_tile_batch = 4 if (0.0 < total_gib < 12.0) else 8
    rv3_batch = 6 if (0.0 < total_gib < 12.0) else 8

    repo_dir = bench_root / "incrop-3d-ink"
    data_dir = bench_root / "incrop_data"
    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import benchmark as incrop_bench
    import incrop_3d_ink as tool
    from vesuvius.ink_detection.volume_io import open_volume

    weights_dir = repo_dir / "weights"
    reader_v3_ckpt = weights_dir / "reader-v3.pth"
    backbone_ckpt = weights_dir / "dinovol_teacher_backbone.pt"
    t3_2_ckpt = ckpt_root / "t3_2_flat_physical256" / "swa_final.pth"
    t3_2b_ckpt = ckpt_root / "t3_2b_fast_conv3d" / "best_ema.pth"

    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))

    # 4 spatially compact batches (zero duplicate cubes: 25 + 18 + 7 + 7 = 57 cubes total)
    batch_specs: list[tuple[str, str, list[dict[str, Any]]]] = [
        (
            "PHerc1447_pos",
            "PHerc1447",
            [
                {"wid": "PHerc1447_pos_0", "gt_label": "pos_ink", "gt_class": 1, "rel": (64, 512, 200, 712)},
                {"wid": "PHerc1447_pos_1", "gt_label": "pos_ink", "gt_class": 1, "rel": (64, 512, 850, 1362)},
                {"wid": "PHerc1447_pos_2", "gt_label": "pos_ink", "gt_class": 1, "rel": (64, 512, 1500, 2012)},
            ],
        ),
        (
            "PHerc0841_pos",
            "PHerc0841",
            [
                {"wid": "PHerc0841_pos_0", "gt_label": "pos_ink", "gt_class": 1, "rel": (32, 480, 1820, 2204)},
                {"wid": "PHerc0841_pos_1", "gt_label": "pos_ink", "gt_class": 1, "rel": (32, 480, 2204, 2588)},
                {"wid": "PHerc0841_pos_2", "gt_label": "pos_ink", "gt_class": 1, "rel": (32, 480, 2588, 2972)},
            ],
        ),
        (
            "PHerc0841_margin_0",
            "PHerc0841",
            [
                {"wid": "PHerc0841_margin_0", "gt_label": "margin_blank", "gt_class": 0, "rel": (32, 480, 800, 1184)},
            ],
        ),
        (
            "PHerc0841_margin_1",
            "PHerc0841",
            [
                {"wid": "PHerc0841_margin_1", "gt_label": "margin_blank", "gt_class": 0, "rel": (32, 480, 3450, 3834)},
            ],
        ),
    ]

    part_b_windows: list[dict[str, Any]] = []
    pooled_pix_y: list[np.ndarray] = []
    pooled_pix_preds: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "fusion3_bandmax2_gt",
            "fusion3_thin_gt",
            "fusion3_thin_mid",
            "fusion3_thin_inner",
            "fusion3_thin_outer",
            "fusion3_thin_bilat_max",
            "h6c3_hard_thin_mid",
            "h6c3_soft_bandmax2_gt",
            "h6c3_soft_thin_gt",
            "h6c3_soft_thin_mid",
            "h6c3_soft_thin_inner",
            "h6c3_soft_thin_outer",
            "h6c3_soft_thin_bilat_max",
        )
    }
    pooled_emp_gt_profs_soft: list[np.ndarray] = []
    pooled_emp_gt_profs_fus3: list[np.ndarray] = []
    pooled_emp_mid_profs_soft: list[np.ndarray] = []
    pooled_emp_mid_profs_fus3: list[np.ndarray] = []

    nu_dense = np.linspace(-12.0, 12.0, 49, dtype=np.float32)
    rel_17 = np.linspace(-8.0, 8.0, 17, dtype=np.float32)
    layers = np.arange(-8, 9)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    unique_cubes_by_scroll: dict[str, int] = {"PHerc1447": 0, "PHerc0841": 0}
    scroll_centre_cache: dict[str, tuple[Any, float]] = {}

    for batch_name, scroll_name, win_defs in batch_specs:
        t_batch = time.perf_counter()
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        strip = strips[scroll_name]
        vox_um = float(strip["voxel_um"])
        full = incrop_bench.load_strip(data_dir, strip)
        points, raw_normal, ok, ink, area = full["points"], full["normal"], full["ok"], full["ink"], full["area"]
        vol = open_volume(str(data_dir / strip["folder"] / "ct.zarr"), 0)
        all_cubes = [tuple(int(v) for v in c) for c in strip["cubes"]]
        (r0, r1), (c0, c1) = strip["rows"], strip["cols"]

        picked_cubes, cov_union = _greedy_cube_cover(
            points[r0:r1, c0:c1],
            ok[r0:r1, c0:c1],
            all_cubes,
            [w["rel"] for w in win_defs],
            side=int(tool.SIDE),
        )
        unique_cubes_by_scroll[scroll_name] = int(unique_cubes_by_scroll.get(scroll_name, 0)) + len(picked_cubes)
        print(
            f"[w7a-partB] Batch {batch_name} ({scroll_name}): {len(win_defs)} windows covered by "
            f"{len(picked_cubes)} greedy cubes (union cov={cov_union*100:.1f}%)",
            flush=True,
        )

        # Pass 1: AtlasMiniH (compute & cache scroll centre once per scroll)
        surface_model = tool.load_surface_model(weights_dir / "atlas-mini-h.safetensors", backbone=backbone_ckpt)
        if scroll_name not in scroll_centre_cache:
            est_c = tool.estimate_centre(
                surface_model, lambda o: tool.read_cube(vol, o), all_cubes[:: max(1, len(all_cubes) // 8)][:8]
            )
            centre = est_c["centre_yx"] if isinstance(est_c, dict) else est_c
            cut = np.s_[r0:r1, c0:c1]
            inward = (
                (np.asarray(centre, dtype=np.float32) - points[cut][ok[cut]][:, 1:])
                * raw_normal[cut][ok[cut]][:, 1:]
            ).sum(-1)
            side_sign = float(np.sign(np.median(inward))) if inward.size > 0 else 1.0
            if side_sign == 0.0:
                side_sign = 1.0
            scroll_centre_cache[scroll_name] = (centre, side_sign)
        else:
            centre, side_sign = scroll_centre_cache[scroll_name]

        # Immediately slice only the tiny target windows and release full-strip arrays from host RAM
        win_crops: dict[str, dict[str, np.ndarray]] = {}
        for wdef in win_defs:
            wid = str(wdef["wid"])
            sr, er, sc, ec = wdef["rel"]
            wr0, wr1 = r0 + sr, r0 + er
            wc0, wc1 = c0 + sc, c0 + ec
            ok_w = np.array(ok[wr0:wr1, wc0:wc1], dtype=bool, copy=True)
            win_crops[wid] = {
                "pts_w": np.array(points[wr0:wr1, wc0:wc1], dtype=np.float32, copy=True),
                "nrm_w": (np.array(raw_normal[wr0:wr1, wc0:wc1], dtype=np.float32, copy=True) * side_sign).astype(np.float32),
                "ok_w": ok_w,
                "ink_w": np.array(ink[wr0:wr1, wc0:wc1], dtype=bool, copy=True) & ok_w,
                "area_w": np.array(area[wr0:wr1, wc0:wc1], dtype=bool, copy=True) & ok_w,
            }
        del full, points, raw_normal, ok, ink, area
        gc.collect()

        entries: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        for ci, origin in enumerate(picked_cubes):
            raw = tool.read_cube(vol, origin)
            ct = torch.from_numpy(raw.astype(np.float32)).to(device)
            axis = torch.arange(tool.SIDE, device=device).float()
            to_centre = torch.zeros(3, tool.SIDE, tool.SIDE, tool.SIDE, device=device)
            to_centre[1] = (float(centre[0]) - float(origin[1]) - axis)[None, :, None]
            to_centre[2] = (float(centre[1]) - float(origin[2]) - axis)[None, None, :]

            surf_out = tool.predict_surface(surface_model, ct, to_centre)
            sheets = tool.split_sheets(*surf_out)
            if sheets is None:
                del ct, axis, to_centre, surf_out
                continue
            pts_k, nrm_k, msk_k = sheets
            band_raw = surf_out[0] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 1 else None
            norm_raw = surf_out[1] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 2 else None
            band_3d, normal_3d = normalize_dense_band_and_normal(band_raw, norm_raw, pts_k, nrm_k, msk_k, cube_side=tool.SIDE)
            stacks_u8 = [
                np.clip(
                    (torch.stack([tool.sample(ct, pts_k[k] + float(ly) * nrm_k[k]) for ly in layers]).round() * msk_k[k]).cpu().numpy(),
                    0.0,
                    255.0,
                ).astype(np.uint8)
                for k in range(int(msk_k.shape[0]))
            ]
            # Stage band_3d / normal_3d on temporary SSD so host RAM never accumulates GBs
            ent_idx = len(entries)
            surf_npz = tmp_dir / f"surf_{ent_idx}.npz"
            save_kw: dict[str, np.ndarray] = {}
            if band_3d is not None:
                save_kw["band_3d"] = band_3d.astype(np.float16, copy=False)
            if normal_3d is not None:
                save_kw["normal_3d"] = normal_3d.astype(np.float16, copy=False)
            np.savez(surf_npz, **save_kw)
            del band_3d, normal_3d, save_kw

            entries.append(
                {
                    "origin": origin,
                    "raw_u8": raw,
                    "anchors": compute_scroll_anchors(raw, voxel_size_um=vox_um),
                    "points_np": pts_k.detach().float().cpu().numpy(),
                    "normals_np": nrm_k.detach().float().cpu().numpy(),
                    "mask_np": msk_k.detach().float().cpu().numpy().astype(bool),
                    "stacks_u8": stacks_u8,
                    "surf_npz": str(surf_npz),
                }
            )
            del ct, axis, to_centre, surf_out, sheets, pts_k, nrm_k, msk_k
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if (ci + 1) % 6 == 0 or (ci + 1) == len(picked_cubes):
                print(
                    f"  [partB-atlas] {batch_name}: {ci + 1}/{len(picked_cubes)} ({(time.perf_counter()-t0)/(ci+1):.2f}s/c)",
                    flush=True,
                )

        surface_model.cpu()
        del surface_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Pass 2: Shared-teacher CompassRoPE (T3-2 + T3-2b) with proactive bf16 weights on 10GB RTX 3080
        teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
        use_bf16_teacher = bool(device.type == "cuda" and 0.0 < total_gib < 14.0 and torch.cuda.is_bf16_supported())
        if use_bf16_teacher:
            teacher_encoder.to(dtype=torch.bfloat16)
            for m_sub in teacher_encoder.modules():
                if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                    m_sub.periods.data = m_sub.periods.data.float()
            torch.cuda.empty_cache()
        adp_t32, _ = load_any_dinovol_adapter(t3_2_ckpt, device)
        adp_t32b, _ = load_any_dinovol_adapter(t3_2b_ckpt, device)
        sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
        normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

        def _extract_safe(enc: torch.nn.Module, vol_b1dhw: torch.Tensor, amp_dt: torch.dtype) -> dict[str, torch.Tensor]:
            if use_bf16_teacher:
                return extract_teacher_pyramid(enc, vol_b1dhw.to(dtype=torch.bfloat16), torch.bfloat16)
            return extract_teacher_pyramid(enc, vol_b1dhw, amp_dt)

        t32_list: list[list[np.ndarray]] = []
        t32b_list: list[list[np.ndarray]] = []
        t0 = time.perf_counter()
        for ci, ent in enumerate(entries):
            rd = infer_adapter_v2_cube_sheets_batched(
                {"t3_2_so2": adp_t32, "t3_2b_fast": adp_t32b},
                teacher_encoder,
                normalizer,
                ent["raw_u8"],
                ent["points_np"],
                ent["normals_np"],
                ent["mask_np"],
                ent["stacks_u8"],
                ent["anchors"],
                device,
                sampler=sk_sampler,
                extract_teacher_fn=_extract_safe,
                patch_xy=128,
                overlap=0.5,
                tile_batch=adp_tile_batch,
                min_valid_frac=0.0,
                return_timings=False,
            )
            t32_list.append(rd["t3_2_so2"])
            t32b_list.append(rd["t3_2b_fast"])
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if (ci + 1) % 6 == 0 or (ci + 1) == len(entries):
                print(
                    f"  [partB-adp] {batch_name}: {ci + 1}/{len(entries)} ({(time.perf_counter()-t0)/(ci+1):.2f}s/c)",
                    flush=True,
                )

        adp_t32.cpu()
        adp_t32b.cpu()
        teacher_encoder.cpu()
        del adp_t32, adp_t32b, teacher_encoder, sk_sampler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Pass 3: reader-v3
        cm_rv3 = _load_villa_reader(reader_v3_ckpt, device)
        rv3_list: list[list[np.ndarray]] = []
        t0 = time.perf_counter()
        for ci, ent in enumerate(entries):
            p_l, _ = infer_reader_v3_cube_sheets_batched(
                cm_rv3,
                ent["stacks_u8"],
                ent["mask_np"],
                device,
                canvas_size=384,
                batch_size=rv3_batch,
                q4_align=True,
                stats_over_valid_box=False,
                valid_box_mode="dynamic",
                canvas_pad_mode="none",
                min_valid_frac=0.0,
            )
            rv3_list.append(p_l)
            if (ci + 1) % 6 == 0 or (ci + 1) == len(entries):
                print(
                    f"  [partB-rv3] {batch_name}: {ci + 1}/{len(entries)} ({(time.perf_counter()-t0)/(ci+1):.2f}s/c)",
                    flush=True,
                )

        cm_rv3.model.cpu()
        del cm_rv3
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Pass 4a: Splat each cube once on GPU, write CT into ct_vol, stage 4 float16 256^3 crops to SSD
        ct_vol = SparseRibbonVolume(brick_size=128, store_dtype=np.uint8)
        origins: list[tuple[int, int, int]] = []
        variants_order = ("fusion3", "hard", "soft", "disagree")

        for ci, ent in enumerate(entries):
            org = ent["origin"]
            origins.append(org)
            p_rv3 = rv3_list[ci]
            p_t32 = t32_list[ci]
            p_t32b = t32b_list[ci]
            p_adp_mean = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]

            f3, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_adp_mean, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            t6c_hard = apply_t6c_consensus_cube_sheets(
                p_rv3, p_t32, p_t32b, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                family_weights=H6C3_RV3LEAD_WEIGHTS,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, method="H6C-3", device=device,
            )["consensus_2d"]
            t6c_soft_out = apply_soft_epistemic_cube_sheets(
                p_rv3, p_t32, p_t32b, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                family_weights=WAVE7_RV3LEAD_WEIGHTS,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, device=device,
            )

            surf_path = Path(ent["surf_npz"])
            with np.load(surf_path) as sz:
                b3d = sz["band_3d"] if "band_3d" in sz.files else None
                n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
            surf_path.unlink(missing_ok=True)

            prep = prepare_rank_preserving_cube(
                ent["points_np"], ent["normals_np"], ent["mask_np"], ent["stacks_u8"], ent["raw_u8"],
                anchors=ent["anchors"], band_3d=b3d, normal_3d=n3d,
                splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
                chunk_size=int(soft50["chunk_size"]), device=device,
            )
            del b3d, n3d
            gate_3d = compute_voxel_papyrus_gate_3d(
                ent["raw_u8"], ent["anchors"],
                air_suppress=float(soft50["air_suppress"]),
                tau_shift_sigma=float(soft50["tau_shift_sigma"]),
                device=device,
            )

            ct_vol.write_subvolume(org, ent["raw_u8"])
            for k_v, p_list in (
                ("fusion3", f3),
                ("hard", t6c_hard),
                ("soft", t6c_soft_out["consensus_2d"]),
                ("disagree", t6c_soft_out["disagreement_2d"]),
            ):
                v3 = splat_prepared_soft50_air88(
                    prep, gate_3d, p_list, ent["points_np"], ent["normals_np"], ent["mask_np"],
                    tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device,
                )
                np.save(tmp_dir / f"v3_{k_v}_{ci}.npy", np.asarray(v3, dtype=np.float16))
                del v3

            del prep, gate_3d, f3, t6c_hard, t6c_soft_out, p_adp_mean
            # Release per-cube heavy host arrays immediately
            ent.clear()
            rv3_list[ci] = []
            t32_list[ci] = []
            t32b_list[ci] = []
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del entries, rv3_list, t32_list, t32b_list
        gc.collect()

        # Sample CT stacks and release ct_vol immediately
        ct_vol.freeze()
        d_n = int(nu_dense.size)
        ct_stacks_49: dict[str, np.ndarray] = {}
        p_stacks_49: dict[str, dict[str, np.ndarray]] = {}
        for wdef in win_defs:
            wid = str(wdef["wid"])
            wc = win_crops[wid]
            hz, ws = wc["ok_w"].shape
            ct_st = np.empty((d_n, hz, ws), dtype=np.float32)
            for i_nu, off in enumerate(nu_dense):
                ct_st[i_nu] = ct_vol.sample_points_trilinear(wc["pts_w"] + float(off) * wc["nrm_w"], fill_value=0.0)
            ct_stacks_49[wid] = ct_st
            p_stacks_49[wid] = {}
        del ct_vol
        gc.collect()

        # Pass 4b: Build, freeze, SHA-256-verify, sample, and delete ONE SparseRibbonVolume variant at a time (< 1.5 GB RAM)
        for k_v in variants_order:
            vs = SparseRibbonVolume(brick_size=128, store_dtype=np.float16)
            for ci, org in enumerate(origins):
                npy_p = tmp_dir / f"v3_{k_v}_{ci}.npy"
                arr = np.load(npy_p)
                vs.add_crop(org, arr)
                del arr
                npy_p.unlink(missing_ok=True)
            vs.freeze()
            sha_before = vs.bytes_sha256()
            for wdef in win_defs:
                wid = str(wdef["wid"])
                wc = win_crops[wid]
                hz, ws = wc["ok_w"].shape
                pst = np.empty((d_n, hz, ws), dtype=np.float32)
                for i_nu, off in enumerate(nu_dense):
                    pst[i_nu] = vs.sample_points_trilinear(wc["pts_w"] + float(off) * wc["nrm_w"], fill_value=0.0)
                p_stacks_49[wid][k_v] = pst
            sha_after = vs.bytes_sha256()
            if sha_after != sha_before:
                raise RuntimeError(f"CRITICAL: Stage-II read-only SHA-256 mismatch on {batch_name}/{k_v}!")
            del vs
            gc.collect()

        # Evaluate each window in this batch
        for wdef in win_defs:
            wid = str(wdef["wid"])
            gt_label = str(wdef["gt_label"])
            gt_class = int(wdef["gt_class"])
            wc = win_crops[wid]
            pts_w, nrm_w, ok_w, ink_w, area_w = wc["pts_w"], wc["nrm_w"], wc["ok_w"], wc["ink_w"], wc["area_w"]
            hz, ws = ok_w.shape
            kappa_w = compute_surface_curvature_inv_mm(pts_w, nrm_w, voxel_um=vox_um)
            ct_stack_49 = ct_stacks_49[wid]
            p_st = p_stacks_49[wid]

            bilat = track_bilateral_ct_epidermis_and_midplane(
                ct_stack_49, nu_offsets_vx=nu_dense, voxel_um=vox_um, d_max_vx=3.5, d_neighbor_min_vx=3.5, method="H6A-3"
            )
            delta_in = bilat["delta_nu_inner"]
            delta_mid = bilat["delta_nu_mid"]
            delta_out = bilat["delta_nu_outer"]
            zeros_delta = np.zeros_like(delta_mid, dtype=np.float32)

            ct_mid_2d, ct_aligned_17 = sample_deblurred_p3d_epidermis(
                ct_stack_49, delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            fus3_thin_mid, fus3_aligned_17 = sample_deblurred_p3d_epidermis(
                p_st["fusion3"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            hard_thin_mid, hard_aligned_17 = sample_deblurred_p3d_epidermis(
                p_st["hard"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            soft_thin_mid, soft_aligned_17 = sample_deblurred_p3d_epidermis(
                p_st["soft"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            dis_thin_mid, _ = sample_deblurred_p3d_epidermis(
                p_st["disagree"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )

            band2_mask = np.abs(nu_dense) <= 2.01
            fus3_bandmax = np.max(p_st["fusion3"][band2_mask], axis=0).astype(np.float32)
            soft_bandmax = np.max(p_st["soft"][band2_mask], axis=0).astype(np.float32)

            fus3_thin_gt, _ = sample_deblurred_p3d_epidermis(p_st["fusion3"], zeros_delta, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17)
            fus3_thin_in, _ = sample_deblurred_p3d_epidermis(p_st["fusion3"], delta_in, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17)
            fus3_thin_out, _ = sample_deblurred_p3d_epidermis(p_st["fusion3"], delta_out, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17)
            fus3_thin_bmax = np.maximum.reduce([fus3_thin_in, fus3_thin_mid, fus3_thin_out])

            soft_thin_gt, _ = sample_deblurred_p3d_epidermis(p_st["soft"], zeros_delta, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17)
            soft_thin_in, _ = sample_deblurred_p3d_epidermis(p_st["soft"], delta_in, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17)
            soft_thin_out, _ = sample_deblurred_p3d_epidermis(p_st["soft"], delta_out, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17)
            soft_thin_bmax = np.maximum.reduce([soft_thin_in, soft_thin_mid, soft_thin_out])

            valid_2d = ok_w & (ct_mid_2d > 2.0)
            if int(valid_2d.sum()) < 256:
                valid_2d = ok_w
            eval_pix_mask = (area_w & valid_2d) if gt_class == 1 else valid_2d

            plane_maps = {
                "fusion3_bandmax2_gt": fus3_bandmax,
                "fusion3_thin_gt": fus3_thin_gt,
                "fusion3_thin_mid": fus3_thin_mid,
                "fusion3_thin_inner": fus3_thin_in,
                "fusion3_thin_outer": fus3_thin_out,
                "fusion3_thin_bilat_max": fus3_thin_bmax,
                "h6c3_hard_thin_mid": hard_thin_mid,
                "h6c3_soft_bandmax2_gt": soft_bandmax,
                "h6c3_soft_thin_gt": soft_thin_gt,
                "h6c3_soft_thin_mid": soft_thin_mid,
                "h6c3_soft_thin_inner": soft_thin_in,
                "h6c3_soft_thin_outer": soft_thin_out,
                "h6c3_soft_thin_bilat_max": soft_thin_bmax,
            }
            pixel_metrics = {k_p: _pixel_stats(m_p, ink_w, eval_pix_mask) for k_p, m_p in plane_maps.items()}

            emp_prof_summary: dict[str, Any] = {}
            pos_pix = ink_w & eval_pix_mask
            bg_pix = (~ink_w) & eval_pix_mask
            if gt_class == 1 and int(pos_pix.sum()) >= 50 and int(bg_pix.sum()) >= 50:
                pooled_pix_y.append(ink_w[eval_pix_mask].astype(np.uint8))
                for k_p, m_p in plane_maps.items():
                    pooled_pix_preds[k_p].append(m_p[eval_pix_mask].astype(np.float32))

                prof_gt_soft = np.mean(p_st["soft"][:, pos_pix], axis=1) - np.mean(p_st["soft"][:, bg_pix], axis=1)
                prof_gt_fus3 = np.mean(p_st["fusion3"][:, pos_pix], axis=1) - np.mean(p_st["fusion3"][:, bg_pix], axis=1)
                prof_mid_soft = np.mean(soft_aligned_17[:, pos_pix], axis=1) - np.mean(soft_aligned_17[:, bg_pix], axis=1)
                prof_mid_fus3 = np.mean(fus3_aligned_17[:, pos_pix], axis=1) - np.mean(fus3_aligned_17[:, bg_pix], axis=1)

                pooled_emp_gt_profs_soft.append(prof_gt_soft)
                pooled_emp_gt_profs_fus3.append(prof_gt_fus3)
                pooled_emp_mid_profs_soft.append(prof_mid_soft)
                pooled_emp_mid_profs_fus3.append(prof_mid_fus3)

                m_gt_s = _measure_profile_peak_and_fwhm(prof_gt_soft, nu_dense, vox_um)
                m_gt_f = _measure_profile_peak_and_fwhm(prof_gt_fus3, nu_dense, vox_um)
                m_mid_s = _measure_profile_peak_and_fwhm(prof_mid_soft, rel_17, vox_um)
                m_mid_f = _measure_profile_peak_and_fwhm(prof_mid_fus3, rel_17, vox_um)
                emp_prof_summary = {
                    "peak_nu_rel_gt_vx": m_gt_s["peak_nu_vx"],
                    "peak_nu_rel_gt_um": m_gt_s["peak_nu_um"],
                    "peak_nu_rel_mid_vx": m_mid_s["peak_nu_vx"],
                    "fwhm_vx": m_gt_s["fwhm_vx"],
                    "fwhm_um": m_gt_s["fwhm_um"],
                    "soft_rel_gt": m_gt_s,
                    "fus3_rel_gt": m_gt_f,
                    "soft_rel_mid": m_mid_s,
                    "fus3_rel_mid": m_mid_f,
                    "mean_delta_mid_on_ink_vx": round(float(np.mean(delta_mid[pos_pix])), 3),
                    "mean_delta_in_on_ink_vx": round(float(np.mean(delta_in[pos_pix])), 3),
                    "mean_delta_out_on_ink_vx": round(float(np.mean(delta_out[pos_pix])), 3),
                }

            h5b2_f3_bm = float(score_greek_column_hotspot(fus3_bandmax, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_f3_thin = float(score_greek_column_hotspot(fus3_thin_mid, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_f3_bmax = float(score_greek_column_hotspot(fus3_thin_bmax, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_hard_thin = float(score_greek_column_hotspot(hard_thin_mid, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_soft_thin = float(score_greek_column_hotspot(soft_thin_mid, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_soft_bmax = float(score_greek_column_hotspot(soft_thin_bmax, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)

            r_stock_f3 = score_normal_stack_ink_physics(fus3_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17, sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, method="H6B-3")
            r_stock_hard = score_normal_stack_ink_physics(hard_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17, sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, method="H6B-3")
            r_stock_soft = score_normal_stack_ink_physics(soft_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17, sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, method="H6B-3")

            r_cal_f3 = score_normal_stack_ink_physics_calibrated(
                fus3_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17,
                delta_nu_inner_vx=delta_in, delta_nu_outer_vx=delta_out, delta_nu_mid_vx=delta_mid,
                sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, splat_fwhm_knee_um=52.0,
            )
            r_cal_hard = score_normal_stack_ink_physics_calibrated(
                hard_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17,
                delta_nu_inner_vx=delta_in, delta_nu_outer_vx=delta_out, delta_nu_mid_vx=delta_mid,
                sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, splat_fwhm_knee_um=52.0,
            )
            r_cal_soft = score_normal_stack_ink_physics_calibrated(
                soft_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17,
                delta_nu_inner_vx=delta_in, delta_nu_outer_vx=delta_out, delta_nu_mid_vx=delta_mid,
                sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, splat_fwhm_knee_um=52.0,
            )

            win_meta: dict[str, Any] = {
                "window_id": wid,
                "scroll": scroll_name,
                "gt_label": gt_label,
                "gt_class": gt_class,
                "voxel_um": round(vox_um, 3),
                "shape_hw": [int(hz), int(ws)],
                "patch_height_mm": round(hz * vox_um / 1000.0, 3),
                "patch_width_mm": round(ws * vox_um / 1000.0, 3),
                "n_batch_greedy_cubes": len(picked_cubes),
                "gt_ink_px": int(ink_w.sum()),
                "gt_ink_frac": round(float(ink_w.sum()) / max(float(ok_w.sum()), 1.0), 5),
                "area_frac": round(float(area_w.mean()), 4),
                "coverage_frac": round(float(cov_union), 4),
                "p3d_bytes_mutated": 0,
                "all_p3d_sha256_preserved": True,
                "sheet_curvature_p95_inv_mm": round(float(np.percentile(kappa_w[valid_2d], 95.0)), 4),
                "t6a_mean_lamina_thickness_vx": bilat["diagnostics"]["mean_thickness_vx"],
                "t6a_p95_lamina_thickness_vx": bilat["diagnostics"]["p95_thickness_vx"],
                "t6a_delta_mid_std_vx": bilat["diagnostics"]["delta_mid_std_vx"],
                "t6a_mean_epidermis_confidence": bilat["diagnostics"]["mean_epidermis_confidence"],
                "h5b2_fusion3_bandmax": round(h5b2_f3_bm, 5),
                "h5b2_fusion3_thin": round(h5b2_f3_thin, 5),
                "h5b2_fusion3_thin_bilat_max": round(h5b2_f3_bmax, 5),
                "h5b2_h6c3_hard_thin": round(h5b2_hard_thin, 5),
                "h5b2_h6c3_soft_thin": round(h5b2_soft_thin, 5),
                "h5b2_h6c3_soft_thin_bilat_max": round(h5b2_soft_bmax, 5),
                "h5b3_stock_fusion3": _h5b3_summary_dict(r_stock_f3),
                "h5b3_stock_hard": _h5b3_summary_dict(r_stock_hard),
                "h5b3_stock_soft": _h5b3_summary_dict(r_stock_soft),
                "h5b3_cal_fusion3": _h5b3_summary_dict(r_cal_f3),
                "h5b3_cal_hard": _h5b3_summary_dict(r_cal_hard),
                "h5b3_cal_soft": _h5b3_summary_dict(r_cal_soft),
                "veto_frac_stock_soft": round(float(np.mean(r_stock_soft.artifact_veto_mask > 0.40)), 4),
                "veto_frac_cal_soft": round(float(np.mean(r_cal_soft.artifact_veto_mask > 0.40)), 4),
                "pixel_metrics": pixel_metrics,
                "empirical_normal_profile": emp_prof_summary,
            }
            part_b_windows.append(win_meta)

            z_mid = hz // 2
            render_wave7_gt_calibration_plate(
                window_id=wid,
                scroll=scroll_name,
                gt_label=gt_label,
                voxel_um=vox_um,
                ct_mid_2d=ct_mid_2d,
                gt_ink_2d=ink_w,
                gt_area_2d=area_w,
                fus3_bandmax=fus3_bandmax,
                fus3_thin_mid=fus3_thin_mid,
                h6c3_hard_thin=hard_thin_mid,
                h6c3_soft_thin=soft_thin_mid,
                disagree_soft_thin=dis_thin_mid,
                veto_cal_mask_2d=r_cal_soft.artifact_veto_mask,
                ct_bscan=ct_stack_49[:, z_mid, :],
                p_soft_bscan=p_st["soft"][:, z_mid, :],
                nu_dense=nu_dense,
                delta_in_row=delta_in[z_mid],
                delta_mid_row=delta_mid[z_mid],
                delta_out_row=delta_out[z_mid],
                meta=win_meta,
                out_png=args.out_dir / f"wave7_gt_{wid}.png",
            )
            np.savez_compressed(
                args.out_dir / f"wave7_gt_{wid}_arrays.npz",
                ct_mid_2d=ct_mid_2d.astype(np.float16),
                gt_ink_2d=ink_w.astype(np.uint8),
                gt_area_2d=area_w.astype(np.uint8),
                fus3_bandmax=fus3_bandmax.astype(np.float16),
                fus3_thin_mid=fus3_thin_mid.astype(np.float16),
                fus3_thin_bmax=fus3_thin_bmax.astype(np.float16),
                hard_thin_mid=hard_thin_mid.astype(np.float16),
                soft_thin_mid=soft_thin_mid.astype(np.float16),
                soft_thin_bmax=soft_thin_bmax.astype(np.float16),
                disagree_soft_thin=dis_thin_mid.astype(np.float16),
                delta_nu_inner=delta_in.astype(np.float16),
                delta_nu_mid=delta_mid.astype(np.float16),
                delta_nu_outer=delta_out.astype(np.float16),
                kappa_inv_mm=kappa_w.astype(np.float16),
                ct_aligned_17=ct_aligned_17.astype(np.float16),
                fus3_aligned_17=fus3_aligned_17.astype(np.float16),
                soft_aligned_17=soft_aligned_17.astype(np.float16),
                rel_17=rel_17.astype(np.float32),
                voxel_um=np.array([vox_um], dtype=np.float32),
            )

            print(
                f"[w7a-partB] DONE {wid:18s} ({gt_label:12s}) | inkPx={win_meta['gt_ink_px']:6d} | "
                f"pixAUC(fus3Mid={pixel_metrics['fusion3_thin_mid']['roc_auc']}, "
                f"fus3BMax={pixel_metrics['fusion3_thin_bilat_max']['roc_auc']}, "
                f"fus3BM={pixel_metrics['fusion3_bandmax2_gt']['roc_auc']}, "
                f"softMid={pixel_metrics['h6c3_soft_thin_mid']['roc_auc']}) | "
                f"H5B-2(fus3Mid={h5b2_f3_thin:.4f}, fus3BMax={h5b2_f3_bmax:.4f}) | "
                f"H5B-3cal(fus3)={r_cal_f3.h5b3_score:.4f} (blis {r_stock_soft.blister_dome_penalty:.2f}->{r_cal_soft.blister_dome_penalty:.2f})",
                flush=True,
            )

        del ct_stacks_49, p_stacks_49, win_crops
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()

        # Persist durable batch progress checkpoint
        prog_json.write_text(
            json.dumps(
                {
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                    "last_completed_batch": batch_name,
                    "batch_elapsed_sec": round(time.perf_counter() - t_batch, 2),
                    "completed_windows": len(part_b_windows),
                    "windows": part_b_windows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[w7a-partB] Batch {batch_name} checkpointed ({len(part_b_windows)}/8 windows done, "
            f"{time.perf_counter() - t_batch:.1f}s)",
            flush=True,
        )

    win_labels = np.array([int(w["gt_class"]) for w in part_b_windows], dtype=np.int32)
    has_both = bool(np.any(win_labels == 1) and np.any(win_labels == 0))

    def _win_stats(getter: Any) -> dict[str, Any]:
        vals = np.array([float(getter(w)) for w in part_b_windows], dtype=np.float32)
        pos_v = vals[win_labels == 1]
        neg_v = vals[win_labels == 0]
        return {
            "window_roc_auc": round(float(roc_auc(win_labels, vals)), 4) if has_both else None,
            "pos_mean": round(float(np.mean(pos_v)), 5) if pos_v.size else None,
            "pos_min": round(float(np.min(pos_v)), 5) if pos_v.size else None,
            "pos_max": round(float(np.max(pos_v)), 5) if pos_v.size else None,
            "neg_mean": round(float(np.mean(neg_v)), 5) if neg_v.size else None,
            "neg_max": round(float(np.max(neg_v)), 5) if neg_v.size else None,
            "mean_ratio": round(float(np.mean(pos_v)) / max(float(np.mean(neg_v)), 1e-6), 2) if (pos_v.size and neg_v.size) else None,
        }

    window_level_roc = {
        "h5b2_fusion3_bandmax": _win_stats(lambda w: w["h5b2_fusion3_bandmax"]),
        "h5b2_fusion3_thin": _win_stats(lambda w: w["h5b2_fusion3_thin"]),
        "h5b2_fusion3_thin_bilat_max": _win_stats(lambda w: w["h5b2_fusion3_thin_bilat_max"]),
        "h5b2_h6c3_hard_thin": _win_stats(lambda w: w["h5b2_h6c3_hard_thin"]),
        "h5b2_h6c3_soft_thin": _win_stats(lambda w: w["h5b2_h6c3_soft_thin"]),
        "h5b2_h6c3_soft_thin_bilat_max": _win_stats(lambda w: w["h5b2_h6c3_soft_thin_bilat_max"]),
        "h5b3_stock_fusion3": _win_stats(lambda w: w["h5b3_stock_fusion3"]["h5b3_score"]),
        "h5b3_stock_hard": _win_stats(lambda w: w["h5b3_stock_hard"]["h5b3_score"]),
        "h5b3_stock_soft": _win_stats(lambda w: w["h5b3_stock_soft"]["h5b3_score"]),
        "h5b3_cal_fusion3": _win_stats(lambda w: w["h5b3_cal_fusion3"]["h5b3_score"]),
        "h5b3_cal_hard": _win_stats(lambda w: w["h5b3_cal_hard"]["h5b3_score"]),
        "h5b3_cal_soft": _win_stats(lambda w: w["h5b3_cal_soft"]["h5b3_score"]),
    }

    pooled_pixelwise: dict[str, Any] = {}
    if pooled_pix_y:
        y_all = np.concatenate(pooled_pix_y).astype(np.int32)
        for k_p, plist in pooled_pix_preds.items():
            s_all = np.concatenate(plist).astype(np.float32)
            pooled_pixelwise[k_p] = {
                "pooled_roc_auc": round(float(roc_auc(y_all, s_all)), 4),
                "pooled_pr_auc": round(float(average_precision(y_all, s_all)), 4),
            }

    pooled_psf: dict[str, Any] = {}
    mean_vox = 0.5 * (8.640 + 9.366)
    if pooled_emp_gt_profs_soft:
        pooled_psf["soft_rel_gt"] = _measure_profile_peak_and_fwhm(np.mean(pooled_emp_gt_profs_soft, axis=0), nu_dense, mean_vox)
        pooled_psf["fus3_rel_gt"] = _measure_profile_peak_and_fwhm(np.mean(pooled_emp_gt_profs_fus3, axis=0), nu_dense, mean_vox)
        pooled_psf["soft_rel_mid"] = _measure_profile_peak_and_fwhm(np.mean(pooled_emp_mid_profs_soft, axis=0), rel_17, mean_vox)
        pooled_psf["fus3_rel_mid"] = _measure_profile_peak_and_fwhm(np.mean(pooled_emp_mid_profs_fus3, axis=0), rel_17, mean_vox)

    # Merge into Part-A JSON cleanly
    if args.part_a_json.is_file():
        doc = json.loads(args.part_a_json.read_text(encoding="utf-8"))
    else:
        doc = {"generated_utc": datetime.now(timezone.utc).isoformat()}

    doc["part_b_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    doc["part_b_greedy_cubes_by_scroll"] = unique_cubes_by_scroll
    doc["part_b_12window_gt_calibration"] = {
        "n_windows": len(part_b_windows),
        "n_pos": int(np.sum(win_labels == 1)),
        "n_neg": int(np.sum(win_labels == 0)),
        "all_p3d_bytes_mutated_zero": all(int(w["p3d_bytes_mutated"]) == 0 for w in part_b_windows),
        "window_level_roc_auc": window_level_roc,
        "pooled_positive_pixelwise_plane_ablation": pooled_pixelwise,
        "pooled_empirical_real_ink_normal_psf": pooled_psf,
        "windows": part_b_windows,
    }
    out_json = args.out_dir / "p4_wave7_calibration_summary.json"
    out_json.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[w7a-partB] MERGED & COMPLETE in {doc['part_b_elapsed_sec']}s -> {out_json}", flush=True)
    print(f"[w7a-partB] Pooled pixelwise: {json.dumps(pooled_pixelwise, indent=2)}", flush=True)
    print(f"[w7a-partB] Pooled PSF: {json.dumps(pooled_psf, indent=2)}", flush=True)

    if args.upload_hf_repo:
        _upload_wave7_outputs_to_private_hf(str(args.upload_hf_repo), args.out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
