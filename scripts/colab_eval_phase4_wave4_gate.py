"""Phase 4 Wave 4 Stage 0 — Real-Scroll Empirical Promotion Gate for Turn-5 `T5-C` & `T5-B`.

Evaluates Co-Scientist Turn-5's `T5-C` (`pad_partial_sheet_canvas_torch` / `H5C-3`) and `T5-B`
(`score_greek_column_hotspot` / `H5B-2`) on real unseen Herculaneum micro-CT (`32` independent
`256^3` Track-A cubes: `16 PHerc1447 + 16 PHerc0841`) BEFORE touching any unread reserved-Z scroll:

  1. `T5-C` 4-Way A/B/C/D Gate (`valid_box_mode="dynamic"`):
       - `none` (Wave-3C champion baseline: zero-padded 384x384 canvas),
       - `h5c3_post_norm` (`H5C-3` on normalized canvas, `erode_rotated_fringe=False`),
       - `h5c3_post_norm_fringe` (`H5C-3` on normalized canvas, `erode_rotated_fringe=True`),
       - `h5c3_pre_norm` (`H5C-3` on raw rotated canvas prior to `tifxyz_robust`).
     Promotes the winning `H5C-3` mode ONLY if non-regressing on `fusion_v2_b20 x t4_soft50_air88`
     (`mean_auc >= base_mean_auc - 0.0005` and neither scroll drops by `> 0.0020`).
  2. `T5-B` (`H5B-2`) Real-Scroll Validation:
     Projects ground-truth 3D ink/area masks onto extracted cube sheets (`valid_frac >= 0.20`),
     scoring positive real-ink sheets (`gt_ink_px >= 250`) vs. real zero-ink papyrus sheets
     (`gt_ink_px == 0`) with `score_greek_column_hotspot(..., mode="probe", method="H5B-2")`,
     reporting real-CT ROC-AUC and positive-vs-blank separation.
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
from colab_eval_phase3_wave2 import (
    precompute_antibleed_ct_cache,
    precompute_unsup_ct_cache,
    score_antibleed_extended_from_cache,
    score_unsup_from_cache,
)
from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, compute_scroll_anchors
from vesuvius_lab.phase2_metrics import roc_auc
from vesuvius_lab.turn4_operators import SingleKernelCubePyramidSampler
from vesuvius_lab.turn5_operators import score_greek_column_hotspot
from vesuvius_lab.wave3_pipeline import (
    WAVE3B_SPLAT_PRESETS,
    apply_fusion_v2_cube_sheets,
    build_wave3_fusion_v2,
    has_fast_eval_stem,
    infer_adapter_v2_cube_sheets_batched,
    infer_reader_v3_cube_sheets_batched,
    load_any_dinovol_adapter,
    splat_cube_rank_preserving,
    splat_std_cube_torch,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))
T5C_MODES: tuple[str, ...] = (
    "none",
    "h5c3_post_norm",
    "h5c3_post_norm_fringe",
    "h5c3_pre_norm",
)


def select_promoted_canvas_pad_mode(
    fusion_soft50_by_mode: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Apply strict non-regressing promotion rule to select the best Stage-I `canvas_pad_mode`."""
    base = fusion_soft50_by_mode["none"]
    base_1447 = float(base["PHerc1447"]["auc_3d_bandmax4"])
    base_0841 = float(base["PHerc0841"]["auc_3d_bandmax4"])
    base_mean = 0.5 * (base_1447 + base_0841)

    best_mode = "none"
    best_mean = base_mean
    deltas: dict[str, dict[str, float]] = {}

    for mode, per_scroll in fusion_soft50_by_mode.items():
        a1447 = float(per_scroll["PHerc1447"]["auc_3d_bandmax4"])
        a0841 = float(per_scroll["PHerc0841"]["auc_3d_bandmax4"])
        m_auc = 0.5 * (a1447 + a0841)
        deltas[mode] = {
            "auc_1447": round(a1447, 4),
            "auc_0841": round(a0841, 4),
            "mean_auc": round(m_auc, 4),
            "delta_1447": round(a1447 - base_1447, 4),
            "delta_0841": round(a0841 - base_0841, 4),
            "delta_mean": round(m_auc - base_mean, 4),
        }
        if mode == "none":
            continue
        non_regressing = (
            (m_auc >= base_mean - 0.0005)
            and (a1447 >= base_1447 - 0.0020)
            and (a0841 >= base_0841 - 0.0020)
        )
        if non_regressing and m_auc > best_mean + 1e-6:
            best_mean = m_auc
            best_mode = mode

    return {
        "promoted_canvas_pad_mode": best_mode,
        "baseline_mean_auc": round(base_mean, 4),
        "promoted_mean_auc": round(best_mean, 4),
        "promoted_delta_mean": round(best_mean - base_mean, 4),
        "per_mode_deltas": deltas,
    }


def _build_cube_gt_masks(
    points: np.ndarray,
    normal: np.ndarray,
    ok: np.ndarray,
    ink: np.ndarray,
    area: np.ndarray,
    origin: tuple[int, int, int],
    side: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize ground-truth surface ink and valid-area masks inside a single `side^3` cube."""
    oz, oy, ox = origin
    in_cube = (
        ok
        & area
        & (points[..., 0] >= oz)
        & (points[..., 0] < oz + side)
        & (points[..., 1] >= oy)
        & (points[..., 1] < oy + side)
        & (points[..., 2] >= ox)
        & (points[..., 2] < ox + side)
    )
    gt_ink_3d = np.zeros((side, side, side), dtype=bool)
    gt_area_3d = np.zeros((side, side, side), dtype=bool)
    if not np.any(in_cube):
        return gt_ink_3d, gt_area_3d

    p_loc = points[in_cube] - np.array([oz, oy, ox], dtype=np.float32)
    n_loc = normal[in_cube]
    y_loc = ink[in_cube]

    for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
        q = np.clip(np.rint(p_loc + off * n_loc).astype(np.int64), 0, side - 1)
        gt_area_3d[q[:, 0], q[:, 1], q[:, 2]] = True
        if np.any(y_loc):
            qi = q[y_loc]
            gt_ink_3d[qi[:, 0], qi[:, 1], qi[:, 2]] = True
    return gt_ink_3d, gt_area_3d


def run_stage0_gate(
    *,
    reader_v3_ckpt: Path,
    backbone_ckpt: Path,
    t3_2_ckpt: Path,
    max_cubes_per_scroll: int = 16,
    out_json: Path,
) -> dict[str, Any]:
    from colab_eval_phase2 import _load_villa_reader

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo_dir = BENCH_ROOT / "incrop-3d-ink"
    data_dir = BENCH_ROOT / "incrop_data"
    if not (repo_dir / "incrop_3d_ink.py").is_file() or not data_dir.exists():
        raise FileNotFoundError(f"incrop-3d-ink benchmark not staged under {BENCH_ROOT}")

    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import benchmark as incrop_bench
    import incrop_3d_ink as tool
    from vesuvius.ink_detection.volume_io import open_volume

    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))
    surface_model = tool.load_surface_model(
        repo_dir / "weights" / "atlas-mini-h.safetensors",
        backbone=backbone_ckpt,
    )

    cube_cache: dict[str, list[dict[str, Any]]] = {}
    strip_gt: dict[str, Any] = {}
    atlas_times: dict[str, float] = {}
    layers = np.arange(-8, 9)

    for scroll_name in ("PHerc1447", "PHerc0841"):
        strip = strips[scroll_name]
        full = incrop_bench.load_strip(data_dir, strip)
        points, raw_normal, ok, ink, area = full["points"], full["normal"], full["ok"], full["ink"], full["area"]
        vol = open_volume(str(data_dir / strip["folder"] / "ct.zarr"), 0)
        all_cubes = [tuple(int(v) for v in c) for c in strip["cubes"]]
        if len(all_cubes) > max_cubes_per_scroll:
            idxs = np.linspace(0, len(all_cubes) - 1, num=max_cubes_per_scroll, dtype=int)
            sel_cubes = [all_cubes[int(i)] for i in idxs]
        else:
            sel_cubes = all_cubes

        est_c = tool.estimate_centre(surface_model, lambda o: tool.read_cube(vol, o), sel_cubes[: min(8, len(sel_cubes))])
        centre = est_c["centre_yx"] if isinstance(est_c, dict) else est_c
        (r0, r1), (c0, c1) = strip["rows"], strip["cols"]
        cut = np.s_[r0:r1, c0:c1]
        ok_cut = ok[cut]
        pts_cut = points[cut][ok_cut]
        nrm_cut = raw_normal[cut][ok_cut]
        inward = ((np.asarray(centre, dtype=np.float32) - pts_cut[:, 1:]) * nrm_cut[:, 1:]).sum(-1)
        side_sign = float(np.sign(np.median(inward))) if inward.size > 0 else 1.0
        if side_sign == 0.0:
            side_sign = 1.0
        normal = (raw_normal * side_sign).astype(np.float32)
        strip_gt[scroll_name] = (points, normal, ok, ink, area, strip)

        entries: list[dict[str, Any]] = []
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for origin in sel_cubes:
            raw = tool.read_cube(vol, origin)
            ct = torch.from_numpy(raw.astype(np.float32)).to(device)
            axis = torch.arange(tool.SIDE, device=device).float()
            to_centre = torch.zeros(3, tool.SIDE, tool.SIDE, tool.SIDE, device=device)
            to_centre[1] = (float(centre[0]) - float(origin[1]) - axis)[None, :, None]
            to_centre[2] = (float(centre[1]) - float(origin[2]) - axis)[None, None, :]

            surf_out = tool.predict_surface(surface_model, ct, to_centre)
            sheets = tool.split_sheets(*surf_out)
            if sheets is None:
                continue
            pts_k, nrm_k, msk_k = sheets
            band_raw = surf_out[0] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 1 else None
            norm_raw = surf_out[1] if isinstance(surf_out, (tuple, list)) and len(surf_out) >= 2 else None
            band_3d, normal_3d = normalize_dense_band_and_normal(band_raw, norm_raw, pts_k, nrm_k, msk_k, cube_side=tool.SIDE)

            count = int(msk_k.shape[0])
            stacks_u8: list[np.ndarray] = []
            for k in range(count):
                stack = torch.stack([tool.sample(ct, pts_k[k] + float(ly) * nrm_k[k]) for ly in layers]).round() * msk_k[k]
                stacks_u8.append(np.clip(stack.cpu().numpy(), 0.0, 255.0).astype(np.uint8))

            entries.append(
                {
                    "origin": origin,
                    "raw_u8": raw,
                    "anchors": compute_scroll_anchors(raw, voxel_size_um=float(strip["voxel_um"])),
                    "points_np": pts_k.detach().float().cpu().numpy(),
                    "normals_np": nrm_k.detach().float().cpu().numpy(),
                    "mask_np": msk_k.detach().float().cpu().numpy().astype(bool),
                    "stacks_u8": stacks_u8,
                    "band_3d": band_3d,
                    "normal_3d": normal_3d,
                }
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        atlas_times[scroll_name] = time.perf_counter() - t0
        cube_cache[scroll_name] = entries
        print(
            f"[w4-gate] Extracted {len(entries)} cubes for {scroll_name} "
            f"(atlas+split={atlas_times[scroll_name] / max(len(entries), 1):.2f}s/c)",
            flush=True,
        )

    del surface_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Precompute CT-only unsupervised + GT bandmax4 + anti-bleed ray caches ONCE.
    score_cache: dict[str, list[dict[str, Any]]] = {}
    for scroll_name, entries in cube_cache.items():
        points, normal, ok, ink, area, _strip = strip_gt[scroll_name]
        s_list: list[dict[str, Any]] = []
        for ent in entries:
            oz, oy, ox = ent["origin"]
            unsup_c = precompute_unsup_ct_cache(ent["raw_u8"][::4, ::4, ::4])
            in_cube = (
                ok
                & area
                & (points[..., 0] >= oz + 8)
                & (points[..., 0] < oz + tool.SIDE - 8)
                & (points[..., 1] >= oy + 8)
                & (points[..., 1] < oy + tool.SIDE - 8)
                & (points[..., 2] >= ox + 8)
                & (points[..., 2] < ox + tool.SIDE - 8)
            )
            q_band9, y_loc_u8, ab_c = None, None, None
            if int(in_cube.sum()) >= 200:
                p_loc = points[in_cube] - np.array([oz, oy, ox], dtype=np.float32)
                n_loc = normal[in_cube]
                y_loc = ink[in_cube]
                y_loc_u8 = y_loc.astype(np.uint8)
                q_band9 = np.stack(
                    [np.clip(np.rint(p_loc + float(off) * n_loc).astype(np.int64), 0, tool.SIDE - 1) for off in range(-4, 5)],
                    axis=1,
                )
                if int(y_loc.sum()) >= 50 and int((~y_loc).sum()) >= 50:
                    rs, cs = np.nonzero(in_cube)
                    r0, r1 = int(rs.min()), int(rs.max()) + 1
                    c0, c1 = int(cs.min()), int(cs.max()) + 1
                    step_g = max(1, max(r1 - r0, c1 - c0) // 160)
                    sub_pts = points[r0:r1:step_g, c0:c1:step_g] - np.array([oz, oy, ox], dtype=np.float32)
                    sub_in = in_cube[r0:r1:step_g, c0:c1:step_g]
                    sub_ink = sub_in & ink[r0:r1:step_g, c0:c1:step_g]
                    sub_bg = sub_in & (~ink[r0:r1:step_g, c0:c1:step_g])
                    if sub_pts.shape[0] >= 4 and sub_pts.shape[1] >= 4 and int(sub_ink.sum()) >= 20 and int(sub_bg.sum()) >= 20:
                        ab_c = precompute_antibleed_ct_cache(
                            ent["raw_u8"].astype(np.float32),
                            sub_pts[..., 2],
                            sub_pts[..., 1],
                            sub_pts[..., 0],
                            sub_ink,
                            sub_bg,
                            max_offset_vx=12,
                            thin_slab_half_width_vx=2,
                        )
            s_list.append({"unsup": unsup_c, "q_band9": q_band9, "y_loc_u8": y_loc_u8, "ab": ab_c})
        score_cache[scroll_name] = s_list

    def _score_3d(label_key: str, scroll_name: str, entries: list[dict[str, Any]], pred_3d_list: list[np.ndarray], sec_per_cube: float) -> dict[str, Any]:
        gt_scores, gt_labels = [], []
        unsup_sheet_e, unsup_air_spill = [], []
        ab_recto, ab_nbr, ab_air, ab_adap_air = [], [], [], []
        for sc, pred_3d in zip(score_cache[scroll_name], pred_3d_list):
            se, u_air = score_unsup_from_cache(pred_3d[::4, ::4, ::4], sc["unsup"])
            unsup_sheet_e.append(se)
            unsup_air_spill.append(u_air)
            q_band9 = sc["q_band9"]
            if q_band9 is None:
                continue
            vals = pred_3d[q_band9[..., 0], q_band9[..., 1], q_band9[..., 2]]
            gt_scores.append(vals.max(axis=1))
            gt_labels.append(sc["y_loc_u8"])
            if sc["ab"] is not None:
                r_auc, nbr_b, air_s, adap_a, _cov, _dstd = score_antibleed_extended_from_cache(pred_3d, sc["ab"])
                if r_auc is not None:
                    ab_recto.append(float(r_auc))
                if nbr_b is not None:
                    ab_nbr.append(float(nbr_b))
                if air_s is not None:
                    ab_air.append(float(air_s))
                if adap_a is not None:
                    ab_adap_air.append(float(adap_a))

        auc_3d = float(roc_auc(np.concatenate(gt_labels).astype(np.int32), np.concatenate(gt_scores))) if gt_scores else 0.5
        out = {
            "cubes_evaluated": len(entries),
            "auc_3d_bandmax4": round(auc_3d, 4),
            "sec_per_cube": round(float(sec_per_cube), 2),
            "elai_recto_auc": round(float(np.mean(ab_recto)), 4) if ab_recto else None,
            "elai_nbr_bleed": round(float(np.mean(ab_nbr)), 4) if ab_nbr else None,
            "elai_air_spill": round(float(np.mean(ab_air)), 4) if ab_air else None,
            "elai_adaptive_air_spill": round(float(np.mean(ab_adap_air)), 4) if ab_adap_air else None,
            "hessian_sheet_energy": round(float(np.mean(unsup_sheet_e)), 4) if unsup_sheet_e else None,
            "hessian_air_spill": round(float(np.mean(unsup_air_spill)), 4) if unsup_air_spill else None,
        }
        print(
            f"[w4-gate] {label_key:44s} | {scroll_name:9s} | 3D-AUC={auc_3d:.4f} | "
            f"nbr={out['elai_nbr_bleed']} | adapAir={out['elai_adaptive_air_spill']} | "
            f"H={out['hessian_sheet_energy']} | {sec_per_cube:.2f}s/c",
            flush=True,
        )
        return out

    # Step 1: Run cube-once Fused T3-2 ONCE across all 32 cubes.
    teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
    adapter, _ = load_any_dinovol_adapter(t3_2_ckpt, device)
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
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

    adp_probs: dict[str, list[list[np.ndarray]]] = {}
    adp_s_per_cube: dict[str, float] = {}
    for scroll_name, entries in cube_cache.items():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_list: list[list[np.ndarray]] = []
        for ent in entries:
            p_adp = infer_adapter_v2_cube_sheets_batched(
                adapter,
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
                extract_teacher_fn=extract_teacher_pyramid,
                patch_xy=128,
                overlap=0.5,
                tile_batch=adp_tile_batch,
                min_valid_frac=0.0,
                return_timings=False,
            )
            s_list.append(p_adp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        adp_probs[scroll_name] = s_list
        adp_s_per_cube[scroll_name] = (time.perf_counter() - t0) / max(len(entries), 1)
        print(f"[w4-gate] Fused T3-2 on {scroll_name}: {adp_s_per_cube[scroll_name]:.2f} s/cube", flush=True)

    del adapter, teacher_encoder, sk_sampler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 2: Run batched 384x384 reader-v3 across the 4 T5-C canvas_pad_mode variants.
    cm_rv3 = _load_villa_reader(reader_v3_ckpt, device)
    rv3_probs: dict[str, dict[str, list[list[np.ndarray]]]] = {}
    rv3_s_per_cube: dict[str, dict[str, float]] = {}
    for pad_mode in T5C_MODES:
        rv3_probs[pad_mode] = {}
        rv3_s_per_cube[pad_mode] = {}
        for scroll_name, entries in cube_cache.items():
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            p_all: list[list[np.ndarray]] = []
            for ent in entries:
                p_list, _ = infer_reader_v3_cube_sheets_batched(
                    cm_rv3,
                    ent["stacks_u8"],
                    ent["mask_np"],
                    device,
                    canvas_size=384,
                    batch_size=rv3_batch,
                    q4_align=True,
                    stats_over_valid_box=False,
                    valid_box_mode="dynamic",
                    canvas_pad_mode=pad_mode,
                    min_valid_frac=0.0,
                )
                p_all.append(p_list)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / max(len(entries), 1)
            rv3_probs[pad_mode][scroll_name] = p_all
            rv3_s_per_cube[pad_mode][scroll_name] = dt
            print(f"[w4-gate] reader_v3[{pad_mode}] on {scroll_name}: {dt:.2f} s/cube", flush=True)

    del cm_rv3
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 3: Fuse (`fusion_v2_b20`) + splat (`std` and `t4_soft50_air88`) for all 4 modes.
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    soft50_cfg = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]

    rv3_standalone_std: dict[str, dict[str, Any]] = {m: {} for m in T5C_MODES}
    fusion_std: dict[str, dict[str, Any]] = {m: {} for m in T5C_MODES}
    fusion_soft50: dict[str, dict[str, Any]] = {m: {} for m in T5C_MODES}
    fused_2d_cache: dict[str, dict[str, list[list[np.ndarray]]]] = {m: {} for m in T5C_MODES}

    for pad_mode in T5C_MODES:
        for scroll_name, entries in cube_cache.items():
            atlas_spc = atlas_times[scroll_name] / max(len(entries), 1)
            rv3_spc = rv3_s_per_cube[pad_mode][scroll_name]
            adp_spc = adp_s_per_cube[scroll_name]

            rv3_std_vols: list[np.ndarray] = []
            fus_std_vols: list[np.ndarray] = []
            fus_soft_vols: list[np.ndarray] = []
            fus_2d_scroll: list[list[np.ndarray]] = []
            splat_soft_times: list[float] = []

            for c_i, ent in enumerate(entries):
                p_rv3 = rv3_probs[pad_mode][scroll_name][c_i]
                p_adp = adp_probs[scroll_name][c_i]
                p_fus, _ = apply_fusion_v2_cube_sheets(
                    fusion_mod,
                    p_rv3,
                    p_adp,
                    ent["stacks_u8"],
                    ent["mask_np"],
                    ent["points_np"],
                    ent["anchors"],
                    vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                    use_tear_rim=True,
                    device=device,
                )
                fus_2d_scroll.append(p_fus)

                rv3_std_vols.append(
                    splat_std_cube_torch(
                        p_rv3,
                        ent["points_np"],
                        ent["normals_np"],
                        ent["mask_np"],
                        tool.SIDE,
                        rescale_ls05=True,
                        device=device,
                        return_numpy=True,
                    )
                )
                fus_std_vols.append(
                    splat_std_cube_torch(
                        p_fus,
                        ent["points_np"],
                        ent["normals_np"],
                        ent["mask_np"],
                        tool.SIDE,
                        rescale_ls05=False,
                        device=device,
                        return_numpy=True,
                    )
                )
                soft_vol, sp_t = splat_cube_rank_preserving(
                    ent["points_np"],
                    ent["normals_np"],
                    ent["mask_np"],
                    p_fus,
                    ent["stacks_u8"],
                    ent["raw_u8"],
                    ent["anchors"],
                    band_3d=ent["band_3d"],
                    normal_3d=ent["normal_3d"],
                    splat_offsets=soft50_cfg["splat_offsets"],
                    normal_step=float(soft50_cfg["normal_step"]),
                    rescale_ls05=False,
                    alpha_t4=float(soft50_cfg["alpha_t4"]),
                    air_suppress=float(soft50_cfg["air_suppress"]),
                    tau_shift_sigma=float(soft50_cfg["tau_shift_sigma"]),
                    chunk_size=int(soft50_cfg["chunk_size"]),
                    device=device,
                )
                fus_soft_vols.append(soft_vol)
                splat_soft_times.append(float(sp_t["total_s"]))

            fused_2d_cache[pad_mode][scroll_name] = fus_2d_scroll
            rv3_standalone_std[pad_mode][scroll_name] = _score_3d(
                f"rv3[{pad_mode}]__std",
                scroll_name,
                entries,
                rv3_std_vols,
                atlas_spc + rv3_spc + 0.02,
            )
            fusion_std[pad_mode][scroll_name] = _score_3d(
                f"fus_b20[{pad_mode}]__std",
                scroll_name,
                entries,
                fus_std_vols,
                atlas_spc + rv3_spc + adp_spc + 0.05,
            )
            fusion_soft50[pad_mode][scroll_name] = _score_3d(
                f"fus_b20[{pad_mode}]__t4_soft50_air88",
                scroll_name,
                entries,
                fus_soft_vols,
                atlas_spc + rv3_spc + adp_spc + float(np.mean(splat_soft_times)),
            )

    promotion = select_promoted_canvas_pad_mode(fusion_soft50)
    promoted_mode = str(promotion["promoted_canvas_pad_mode"])
    print(f"[w4-gate] PROMOTION DECISION: {promotion}", flush=True)

    # Step 4: Real-scroll T5-B (`H5B-2`) validation on promoted FusionV2 sheet predictions.
    t5b_scores: list[float] = []
    t5b_labels: list[int] = []
    t5b_per_scroll: dict[str, dict[str, Any]] = {}
    for scroll_name, entries in cube_cache.items():
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        vox_um = float(strip["voxel_um"])
        pos_s: list[float] = []
        neg_s: list[float] = []
        for c_i, ent in enumerate(entries):
            gt_ink_3d, gt_area_3d = _build_cube_gt_masks(points, normal, ok, ink, area, ent["origin"], tool.SIDE)
            p_fus_list = fused_2d_cache[promoted_mode][scroll_name][c_i]
            for k in range(len(p_fus_list)):
                msk = ent["mask_np"][k]
                if float(msk.mean()) < 0.20:
                    continue
                q_pts = np.clip(np.rint(ent["points_np"][k][msk]).astype(np.int64), 0, tool.SIDE - 1)
                n_gt_ink = int(gt_ink_3d[q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]].sum())
                n_gt_area = int(gt_area_3d[q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]].sum())
                if n_gt_ink >= 250:
                    lbl = 1
                elif n_gt_ink == 0 and (n_gt_area >= 400 or int(msk.sum()) >= 4000):
                    lbl = 0
                else:
                    continue
                mid_ct = ent["stacks_u8"][k][ent["stacks_u8"][k].shape[0] // 2].astype(np.float32)
                hs = score_greek_column_hotspot(
                    p_fus_list[k],
                    mid_ct,
                    msk,
                    voxel_um=vox_um,
                    mode="probe",
                    method="H5B-2",
                )
                sc_val = float(hs.hotspot_score)
                t5b_scores.append(sc_val)
                t5b_labels.append(lbl)
                if lbl == 1:
                    pos_s.append(sc_val)
                else:
                    neg_s.append(sc_val)
        sc_auc = (
            float(roc_auc(np.array([1] * len(pos_s) + [0] * len(neg_s), dtype=np.int32), np.array(pos_s + neg_s, dtype=np.float32)))
            if pos_s and neg_s
            else None
        )
        t5b_per_scroll[scroll_name] = {
            "n_pos_sheets": len(pos_s),
            "n_neg_sheets": len(neg_s),
            "auroc": round(sc_auc, 4) if sc_auc is not None else None,
            "pos_median": round(float(np.median(pos_s)), 5) if pos_s else None,
            "neg_median": round(float(np.median(neg_s)), 5) if neg_s else None,
            "pos_mean": round(float(np.mean(pos_s)), 5) if pos_s else None,
            "neg_mean": round(float(np.mean(neg_s)), 5) if neg_s else None,
            "mean_ratio": round(float(np.mean(pos_s)) / max(float(np.mean(neg_s)), 1e-6), 2) if (pos_s and neg_s) else None,
        }
        print(f"[w4-gate] T5-B real-CT {scroll_name}: {t5b_per_scroll[scroll_name]}", flush=True)

    overall_t5b_auc = (
        round(float(roc_auc(np.array(t5b_labels, dtype=np.int32), np.array(t5b_scores, dtype=np.float32))), 4)
        if (any(l == 1 for l in t5b_labels) and any(l == 0 for l in t5b_labels))
        else None
    )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "max_cubes_per_scroll": int(max_cubes_per_scroll),
        "t5c_modes_tested": list(T5C_MODES),
        "reader_v3_standalone_std": rv3_standalone_std,
        "fusion_v2_b20_std": fusion_std,
        "fusion_v2_b20_t4_soft50_air88": fusion_soft50,
        "promotion": promotion,
        "t5b_real_scroll_validation": {
            "evaluated_on_pad_mode": promoted_mode,
            "overall_auroc": overall_t5b_auc,
            "n_total_sheets": len(t5b_labels),
            "per_scroll": t5b_per_scroll,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[w4-gate] Stage 0 COMPLETE in {summary['elapsed_sec']}s -> {out_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--t3-2-ckpt", type=Path, required=True)
    parser.add_argument("--max-cubes", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    run_stage0_gate(
        reader_v3_ckpt=args.reader_v3,
        backbone_ckpt=args.backbone_ckpt,
        t3_2_ckpt=args.t3_2_ckpt,
        max_cubes_per_scroll=int(args.max_cubes),
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
