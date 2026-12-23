"""Phase 4 Wave 6 Stage 0 — Real-Scroll 32-Cube 3-Reader `T6-C` Epistemic Consensus Gate.

Evaluates true 3-family Stage-I ink inference across `32` independent `256^3` Track-A cubes
(`16 PHerc1447 + 16 PHerc0841`) with shared-teacher `CompassRoPE` evaluation (`T3-2` fused SO(2)
+ `T3-2b` FastConv3DStem computed in a single teacher pass) and single-pass `prepare_rank_preserving_cube`
(`t4_soft50_air88`) splatting across four variants:
  - `fusion_v2_b20_2reader` (Wave-3C/5 baseline: `reader-v3` + `T3-2`),
  - `fusion_v2_b20_3reader` (`reader-v3` + equal mean of `T3-2` and `T3-2b`),
  - `h6c3_epistemic_equal` (Turn-6 `T6-C` `H6C-3`, equal `[1/3, 1/3, 1/3]` weights),
  - `h6c3_epistemic_rv3lead` (Turn-6 `T6-C` `H6C-3`, `reader-v3`-lead `[0.46, 0.27, 0.27]` weights).

Also benchmarks real-scroll `H5B-2` positive-vs-blank sheet AUROC and blank-floor suppression
on each variant, and verifies total 3-reader per-cube runtime stays strictly `<= 15.0 s/cube`.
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
from colab_eval_phase4_wave4_gate import _build_cube_gt_masks
from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, compute_scroll_anchors
from vesuvius_lab.hotspot_zoom_harness import apply_t6c_consensus_cube_sheets
from vesuvius_lab.phase2_metrics import roc_auc
from vesuvius_lab.turn4_operators import (
    SingleKernelCubePyramidSampler,
    apply_prepared_rank_preserving_cube,
    prepare_rank_preserving_cube,
)
from vesuvius_lab.turn5_operators import score_greek_column_hotspot
from vesuvius_lab.wave3_pipeline import (
    WAVE3B_SPLAT_PRESETS,
    apply_fusion_v2_cube_sheets,
    build_wave3_fusion_v2,
    compute_voxel_papyrus_gate_3d,
    infer_adapter_v2_cube_sheets_batched,
    infer_reader_v3_cube_sheets_batched,
    load_any_dinovol_adapter,
    splat_std_cube_torch,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))

WAVE6_VARIANTS: tuple[str, ...] = (
    "fusion_v2_b20_2reader",
    "fusion_v2_b20_3reader",
    "h6c3_epistemic_equal",
    "h6c3_epistemic_rv3lead",
)

H6C3_RV3LEAD_WEIGHTS: dict[str, float] = {
    "reader_v3": 0.46,
    "t3_2_so2": 0.27,
    "t3_2b_fast": 0.27,
}


@torch.inference_mode()
def splat_prepared_soft50_air88(
    prep: Any,
    gate_3d: torch.Tensor,
    probs_2d: Sequence[np.ndarray],
    pts_np: np.ndarray,
    nrm_np: np.ndarray,
    msk_np: np.ndarray,
    side: int,
    *,
    alpha_t4: float = 0.50,
    device: torch.device,
) -> np.ndarray:
    """Apply `t4_soft50_air88` to one 2D probability channel reusing a prepared cube geometry + air gate."""
    vol_t = apply_prepared_rank_preserving_cube(
        prep,
        probs_2d,
        rescale_ls05=False,
        return_numpy=False,
    )
    if float(alpha_t4) < 1.0:
        std_t = splat_std_cube_torch(
            probs_2d,
            pts_np,
            nrm_np,
            msk_np,
            side,
            rescale_ls05=False,
            device=device,
            return_numpy=False,
        )
        vol_t = float(alpha_t4) * vol_t + (1.0 - float(alpha_t4)) * std_t
    vol_t = (vol_t * gate_3d).clamp(0.0, 1.0)
    return vol_t.detach().cpu().numpy().astype(np.float32, copy=False)


def select_promoted_wave6_consensus(
    metrics_by_variant: dict[str, dict[str, dict[str, Any]]],
    t5b_by_variant: dict[str, dict[str, Any]],
    *,
    max_3d_auc_drop: float = 0.0030,
) -> dict[str, Any]:
    """Select promoted 3-reader consensus variant using 3D-AUC + real-scroll H5B-2 sheet AUROC."""
    base = metrics_by_variant["fusion_v2_b20_2reader"]
    base_1447 = float(base["PHerc1447"]["auc_3d_bandmax4"])
    base_0841 = float(base["PHerc0841"]["auc_3d_bandmax4"])
    base_mean = 0.5 * (base_1447 + base_0841)
    base_h5b2 = float(t5b_by_variant["fusion_v2_b20_2reader"].get("overall_auroc") or 0.5)

    best_variant = "fusion_v2_b20_2reader"
    best_comp = 0.5 * base_mean + 0.5 * base_h5b2
    per_variant: dict[str, dict[str, Any]] = {}

    for var in WAVE6_VARIANTS:
        m = metrics_by_variant[var]
        a1447 = float(m["PHerc1447"]["auc_3d_bandmax4"])
        a0841 = float(m["PHerc0841"]["auc_3d_bandmax4"])
        m_auc = 0.5 * (a1447 + a0841)
        s_h5b2 = float(t5b_by_variant[var].get("overall_auroc") or 0.5)
        comp = 0.5 * m_auc + 0.5 * s_h5b2
        spc = 0.5 * (float(m["PHerc1447"]["sec_per_cube"]) + float(m["PHerc0841"]["sec_per_cube"]))
        non_regressing = (m_auc >= base_mean - float(max_3d_auc_drop)) and (spc <= 15.0)
        per_variant[var] = {
            "auc_1447": round(a1447, 4),
            "auc_0841": round(a0841, 4),
            "mean_3d_auc": round(m_auc, 4),
            "delta_3d_auc": round(m_auc - base_mean, 4),
            "sheet_h5b2_auroc": round(s_h5b2, 4),
            "delta_sheet_h5b2_auroc": round(s_h5b2 - base_h5b2, 4),
            "composite_score": round(comp, 4),
            "mean_sec_per_cube": round(spc, 2),
            "non_regressing": bool(non_regressing),
        }
        if var == "fusion_v2_b20_2reader":
            continue
        if non_regressing and comp > best_comp + 1e-6:
            best_comp = comp
            best_variant = var

    return {
        "promoted_consensus_mode": best_variant,
        "max_3d_auc_drop_veto": float(max_3d_auc_drop),
        "baseline_mean_3d_auc": round(base_mean, 4),
        "baseline_sheet_h5b2_auroc": round(base_h5b2, 4),
        "promoted_composite": round(best_comp, 4),
        "per_variant": per_variant,
    }


def run_wave6_stage0_gate(
    *,
    reader_v3_ckpt: Path,
    backbone_ckpt: Path,
    t3_2_ckpt: Path,
    t3_2b_ckpt: Path,
    canvas_pad_mode: str = "none",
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
            f"[w6-gate] Extracted {len(entries)} cubes for {scroll_name} "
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
            f"[w6-gate] {label_key:32s} | {scroll_name:9s} | 3D-AUC={auc_3d:.4f} | "
            f"nbr={out['elai_nbr_bleed']} | adapAir={out['elai_adaptive_air_spill']} | "
            f"H={out['hessian_sheet_energy']} | {sec_per_cube:.2f}s/c",
            flush=True,
        )
        return out

    # Step 1: Run shared-teacher CompassRoPE adapters (`T3-2` + `T3-2b`) ONCE across all 32 cubes.
    teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
    adp_t32, _ = load_any_dinovol_adapter(t3_2_ckpt, device)
    adp_t32b, _ = load_any_dinovol_adapter(t3_2b_ckpt, device)
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()
    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    adp_tile_batch = 8 if (0.0 < total_gib < 30.0) else 12
    rv3_batch = 8 if (0.0 < total_gib < 18.0) else 16

    t32_probs: dict[str, list[list[np.ndarray]]] = {}
    t32b_probs: dict[str, list[list[np.ndarray]]] = {}
    adp_shared_s_per_cube: dict[str, float] = {}
    for scroll_name, entries in cube_cache.items():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_t32: list[list[np.ndarray]] = []
        s_t32b: list[list[np.ndarray]] = []
        for ent in entries:
            res_dict = infer_adapter_v2_cube_sheets_batched(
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
                extract_teacher_fn=extract_teacher_pyramid,
                patch_xy=128,
                overlap=0.5,
                tile_batch=adp_tile_batch,
                min_valid_frac=0.0,
                return_timings=False,
            )
            s_t32.append(res_dict["t3_2_so2"])
            s_t32b.append(res_dict["t3_2b_fast"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t32_probs[scroll_name] = s_t32
        t32b_probs[scroll_name] = s_t32b
        adp_shared_s_per_cube[scroll_name] = (time.perf_counter() - t0) / max(len(entries), 1)
        print(
            f"[w6-gate] Shared-teacher (T3-2 + T3-2b) on {scroll_name}: {adp_shared_s_per_cube[scroll_name]:.2f} s/cube",
            flush=True,
        )

    del adp_t32, adp_t32b, teacher_encoder, sk_sampler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 2: Run batched 384x384 reader-v3 once per cube under `canvas_pad_mode`.
    cm_rv3 = _load_villa_reader(reader_v3_ckpt, device)
    rv3_probs: dict[str, list[list[np.ndarray]]] = {}
    rv3_s_per_cube: dict[str, float] = {}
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
                canvas_pad_mode=str(canvas_pad_mode),
                min_valid_frac=0.0,
            )
            p_all.append(p_list)
        if device.type == "cuda":
            torch.cuda.synchronize()
        rv3_probs[scroll_name] = p_all
        rv3_s_per_cube[scroll_name] = (time.perf_counter() - t0) / max(len(entries), 1)
        print(f"[w6-gate] reader_v3[{canvas_pad_mode}] on {scroll_name}: {rv3_s_per_cube[scroll_name]:.2f} s/cube", flush=True)

    del cm_rv3
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 3: Fuse & splat all 4 variants using ONE prepared `t4_soft50_air88` geometry per cube.
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]

    metrics_by_variant: dict[str, dict[str, dict[str, Any]]] = {v: {} for v in WAVE6_VARIANTS}
    sheets_2d_by_variant: dict[str, dict[str, list[list[np.ndarray]]]] = {v: {} for v in WAVE6_VARIANTS}
    t6c_overhead_s: dict[str, float] = {}

    for scroll_name, entries in cube_cache.items():
        vox_um = float(strip_gt[scroll_name][5]["voxel_um"])
        atlas_spc = atlas_times[scroll_name] / max(len(entries), 1)
        rv3_spc = rv3_s_per_cube[scroll_name]
        adp_spc = adp_shared_s_per_cube[scroll_name]

        vols_by_v: dict[str, list[np.ndarray]] = {v: [] for v in WAVE6_VARIANTS}
        sheets_by_v: dict[str, list[list[np.ndarray]]] = {v: [] for v in WAVE6_VARIANTS}
        prep_times: list[float] = []
        apply_times: dict[str, list[float]] = {v: [] for v in WAVE6_VARIANTS}
        t6c_times: list[float] = []

        for c_i, ent in enumerate(entries):
            p_rv3 = rv3_probs[scroll_name][c_i]
            p_t32 = t32_probs[scroll_name][c_i]
            p_t32b = t32b_probs[scroll_name][c_i]
            p_adp_mean = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]

            f2, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_t32, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )
            f3, _ = apply_fusion_v2_cube_sheets(
                fusion_mod, p_rv3, p_adp_mean, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_c0 = time.perf_counter()
            t6c_eq = apply_t6c_consensus_cube_sheets(
                p_rv3, p_t32, p_t32b, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                family_weights=[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, method="H6C-3", device=device,
            )["consensus_2d"]
            t6c_lead = apply_t6c_consensus_cube_sheets(
                p_rv3, p_t32, p_t32b, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                family_weights=H6C3_RV3LEAD_WEIGHTS,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, method="H6C-3", device=device,
            )["consensus_2d"]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t6c_times.append(0.5 * (time.perf_counter() - t_c0))

            v_sheets = {
                "fusion_v2_b20_2reader": f2,
                "fusion_v2_b20_3reader": f3,
                "h6c3_epistemic_equal": t6c_eq,
                "h6c3_epistemic_rv3lead": t6c_lead,
            }

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_p0 = time.perf_counter()
            prep = prepare_rank_preserving_cube(
                ent["points_np"], ent["normals_np"], ent["mask_np"], ent["stacks_u8"], ent["raw_u8"],
                anchors=ent["anchors"], band_3d=ent["band_3d"], normal_3d=ent["normal_3d"],
                splat_offsets=soft50["splat_offsets"], normal_step=float(soft50["normal_step"]),
                chunk_size=int(soft50["chunk_size"]), device=device,
            )
            gate_3d = compute_voxel_papyrus_gate_3d(
                ent["raw_u8"], ent["anchors"],
                air_suppress=float(soft50["air_suppress"]),
                tau_shift_sigma=float(soft50["tau_shift_sigma"]),
                device=device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            prep_times.append(time.perf_counter() - t_p0)

            for v_name, p_list in v_sheets.items():
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_a0 = time.perf_counter()
                vol_3d = splat_prepared_soft50_air88(
                    prep, gate_3d, p_list, ent["points_np"], ent["normals_np"], ent["mask_np"],
                    tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                apply_times[v_name].append(time.perf_counter() - t_a0)
                vols_by_v[v_name].append(vol_3d)
                sheets_by_v[v_name].append(p_list)

            del prep, gate_3d

        mean_prep = float(np.mean(prep_times)) if prep_times else 0.0
        mean_t6c = float(np.mean(t6c_times)) if t6c_times else 0.0
        t6c_overhead_s[scroll_name] = round(mean_t6c, 4)

        for v_name in WAVE6_VARIANTS:
            sheets_2d_by_variant[v_name][scroll_name] = sheets_by_v[v_name]
            extra_c = mean_t6c if v_name.startswith("h6c3_") else 0.03
            spc = atlas_spc + rv3_spc + adp_spc + mean_prep + float(np.mean(apply_times[v_name])) + extra_c
            metrics_by_variant[v_name][scroll_name] = _score_3d(
                v_name, scroll_name, entries, vols_by_v[v_name], spc
            )

    # Step 4: Real-scroll H5B-2 positive-vs-blank sheet AUROC across all 4 variants.
    t5b_by_variant: dict[str, dict[str, Any]] = {}
    for v_name in WAVE6_VARIANTS:
        all_scores: list[float] = []
        all_labels: list[int] = []
        per_scroll: dict[str, dict[str, Any]] = {}
        for scroll_name, entries in cube_cache.items():
            points, normal, ok, ink, area, strip = strip_gt[scroll_name]
            vox_um = float(strip["voxel_um"])
            pos_s: list[float] = []
            neg_s: list[float] = []
            neg_p99: list[float] = []
            for c_i, ent in enumerate(entries):
                gt_ink_3d, gt_area_3d = _build_cube_gt_masks(points, normal, ok, ink, area, ent["origin"], tool.SIDE)
                p_list = sheets_2d_by_variant[v_name][scroll_name][c_i]
                for k in range(len(p_list)):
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
                        p_list[k], mid_ct, msk, voxel_um=vox_um, mode="probe", method="H5B-2"
                    )
                    sc_val = float(hs.hotspot_score)
                    all_scores.append(sc_val)
                    all_labels.append(lbl)
                    if lbl == 1:
                        pos_s.append(sc_val)
                    else:
                        neg_s.append(sc_val)
                        neg_p99.append(float(np.percentile(p_list[k][msk], 99.0)))
            sc_auc = (
                float(roc_auc(np.array([1] * len(pos_s) + [0] * len(neg_s), dtype=np.int32), np.array(pos_s + neg_s, dtype=np.float32)))
                if pos_s and neg_s
                else None
            )
            per_scroll[scroll_name] = {
                "n_pos_sheets": len(pos_s),
                "n_neg_sheets": len(neg_s),
                "auroc": round(sc_auc, 4) if sc_auc is not None else None,
                "pos_mean": round(float(np.mean(pos_s)), 5) if pos_s else None,
                "neg_mean": round(float(np.mean(neg_s)), 5) if neg_s else None,
                "mean_ratio": round(float(np.mean(pos_s)) / max(float(np.mean(neg_s)), 1e-6), 2) if (pos_s and neg_s) else None,
                "neg_sheet_p99_mean": round(float(np.mean(neg_p99)), 4) if neg_p99 else None,
            }
        ov_auc = (
            round(float(roc_auc(np.array(all_labels, dtype=np.int32), np.array(all_scores, dtype=np.float32))), 4)
            if (any(l == 1 for l in all_labels) and any(l == 0 for l in all_labels))
            else None
        )
        t5b_by_variant[v_name] = {
            "overall_auroc": ov_auc,
            "n_total_sheets": len(all_labels),
            "per_scroll": per_scroll,
        }
        print(f"[w6-gate] H5B-2 real-CT {v_name:24s}: overall_auroc={ov_auc} | {per_scroll}", flush=True)

    promotion = select_promoted_wave6_consensus(metrics_by_variant, t5b_by_variant)
    print(f"[w6-gate] PROMOTION DECISION: {promotion}", flush=True)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "max_cubes_per_scroll": int(max_cubes_per_scroll),
        "canvas_pad_mode": str(canvas_pad_mode),
        "shared_teacher_adp_sec_per_cube": {k: round(v, 3) for k, v in adp_shared_s_per_cube.items()},
        "reader_v3_sec_per_cube": {k: round(v, 3) for k, v in rv3_s_per_cube.items()},
        "t6c_consensus_sec_per_cube": t6c_overhead_s,
        "variants_t4_soft50_air88": metrics_by_variant,
        "h5b2_real_scroll_validation": t5b_by_variant,
        "promotion": promotion,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[w6-gate] Stage 0 COMPLETE in {summary['elapsed_sec']}s -> {out_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--t3-2-ckpt", type=Path, required=True)
    parser.add_argument("--t3-2b-ckpt", type=Path, required=True)
    parser.add_argument("--canvas-pad-mode", type=str, default="none")
    parser.add_argument("--max-cubes", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    run_wave6_stage0_gate(
        reader_v3_ckpt=args.reader_v3,
        backbone_ckpt=args.backbone_ckpt,
        t3_2_ckpt=args.t3_2_ckpt,
        t3_2b_ckpt=args.t3_2b_ckpt,
        canvas_pad_mode=str(args.canvas_pad_mode),
        max_cubes_per_scroll=int(args.max_cubes),
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
