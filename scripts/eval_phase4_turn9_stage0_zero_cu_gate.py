"""Phase 4 Turn-9 Stage-0 Zero-CU Real-CT Verification Gate (Local RTX 3080 / 32 Cached Cubes).

Resolves the four `NOT RUN` real-CT Stage-0 gates from Co-Scientist Commissions 9A & 9B at 0.00 CU
using locally cached `PHerc1447` (16 cubes, 8.640 um) and locked `PHerc0841` (16 cubes, 9.362 um):

  - Gate A (T9-A Void-Skip Safety): `gate_cube_for_ink_inference` across all 32 real-CT 256^3 cubes
    (target: 0.0% false skips on inked cubes, < 5 ms GPU latency).
  - Gate B (T9-C H9C-1 & T9-E H9E-2 Paired Fusion): Reconstructs exact `fusion_v2_b20_3reader` and
    `h7c3_t33_3reader` (running frozen DinoVol + `t3_3_adapter/swa_final.pth`) and tests zero-tuned
    `soft_and_poe` (`weight_a=0.70, disagreement_beta=0.30`) in both 2D-sheet and 3D-voxel space with
    full Wave-8 scorecard + shrinkage-proof matched-recall FPR (`50%, 70%, 85%` recall).
  - Gate C (T9-B Real-Scroll 3D Normal-Sampled Prose V2): Fixes Wave-8's constant-2D broadcast by
    sampling actual 3D splatted `vol_f3` along 17 normal offsets `pts + nu * nrm` on real `PHerc1447`
    GT-inked vs blank-sheet multi-wrap pairs (`p3d_bytes_mutated == 0 B`, SHA-256 verified).
  - Gate D (T9-F Real-CT Dipole-Fringe & Cross-Energy Audit + T9-A 6-Scroll Multi-Band Plans):
    Synchronized GPU timing, `0 B` SHA-256 read-only verification, real GT-ink mass retention check,
    `8.640 -> 9.362 um` radiometric transfer on `PHerc1447`, and coordinate-free adaptive multi-band
    Wave-10 plans for the 6 priority First-Letters-eligible scrolls.

Strictly enforces zero coordinate leakage (`assert_coordinate_free_payload` + `assert_coordinate_free_dict`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates
import torch


def _resolve_cached_npz(raw_path_str: str, stage0_cache: Path, scroll_name: str) -> Path:
    p_local = stage0_cache / scroll_name / Path(raw_path_str).name
    if p_local.is_file():
        return p_local
    p_orig = Path(raw_path_str)
    if p_orig.is_file():
        return p_orig
    raise FileNotFoundError(f"Cached NPZ not found at {p_local} or {p_orig}")


def _sample_vol3d_normal_stack(
    vol_3d: np.ndarray,
    pts_hw3: np.ndarray,
    nrm_hw3: np.ndarray,
    nu_offsets: np.ndarray,
) -> np.ndarray:
    """Sample 3D volume (Z, Y, X) along physical normal offsets -> (N_nu, H, W) float32."""
    h, w, _ = pts_hw3.shape
    out = np.zeros((len(nu_offsets), h, w), dtype=np.float32)
    for idx, nu in enumerate(nu_offsets):
        coords = pts_hw3 + float(nu) * nrm_hw3
        # Keep strictly inside volume bounds; out-of-bounds maps to 0.0
        sampled = map_coordinates(
            vol_3d,
            [coords[..., 0].ravel(), coords[..., 1].ravel(), coords[..., 2].ravel()],
            order=1,
            mode="constant",
            cval=0.0,
        )
        out[idx] = sampled.reshape(h, w).astype(np.float32)
    return out


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turn-9 Stage-0 Zero-CU 32-Cube Real-CT Verification Gate")
    parser.add_argument("--out-json", type=str, default="reports/phase4_coscientist_turn9/p4_turn9_stage0_real_ct_gate.json")
    parser.add_argument("--t9f-cubes-per-scroll", type=int, default=4)
    parser.add_argument("--cache-t33-only", action="store_true", help="Only compute and cache per-cube T3-3 predictions to disk")
    parser.add_argument("--scroll", type=str, default="", help="Scroll filter for --cache-t33-only (PHerc1447 or PHerc0841)")
    parser.add_argument("--start-cube", type=int, default=0)
    parser.add_argument("--end-cube", type=int, default=16)
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    repo_root = Path(__file__).resolve().parent.parent
    for p in (
        repo_root / "src",
        repo_root / "scripts",
        repo_root / "external" / "villa" / "vesuvius" / "src",
        repo_root / "external" / "villa" / "dinovol",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    bench_root = repo_root / "data" / "benchmarks_p2"
    repo_dir = bench_root / "incrop-3d-ink"
    data_dir = bench_root / "incrop_data"
    stage0_cache = repo_root / "data" / "phase3_3d_scout" / "wave7b_stage0_cache"
    t33_ckpt = repo_root / "data" / "phase4_wave7b_runs" / "t3_3_adapter" / "swa_final.pth"
    backbone_ckpt = repo_dir / "weights" / "dinovol_teacher_backbone.pt"
    habitat_json = repo_root / "reports" / "phase4_wave7b" / "p4_13scroll_habitat_profile_public.json"

    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import benchmark as incrop_bench
    import incrop_3d_ink as tool
    from colab_eval_phase3_wave2 import (
        precompute_antibleed_ct_cache,
        precompute_unsup_ct_cache,
        score_antibleed_extended_from_cache,
        score_unsup_from_cache,
    )
    from colab_eval_phase4_wave4_gate import _build_cube_gt_masks
    from colab_eval_phase4_wave6_gate import splat_prepared_soft50_air88
    from colab_train_phase3_wave2 import extract_teacher_pyramid, load_frozen_dinovol_teacher
    from eval_phase4_wave7b_stage1 import apply_h7c3_cube_sheets
    from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats
    from vesuvius_lab.phase2_metrics import average_precision, roc_auc
    from vesuvius_lab.turn4_operators import (
        SingleKernelCubePyramidSampler,
        prepare_rank_preserving_cube,
        robust_normalize_3d_masked_torch,
    )
    from vesuvius_lab.turn5_operators import score_greek_column_hotspot
    from vesuvius_lab.turn9a_operators import (
        assert_coordinate_free_payload,
        fuse_frozen_rank_logodds,
        gate_cube_for_ink_inference,
        plan_multiband_axial_sweeps,
        score_interwrap_decorrelated_prose_v2,
    )
    from vesuvius_lab.turn9b_operators import (
        assert_coordinate_free_dict,
        compute_phase_dipole_fringe_map_3d,
        evaluate_matched_recall_metrics,
        fuse_canonical_3d_logits,
        normalize_scroll_energy_psf_3d,
    )
    from vesuvius_lab.wave3_pipeline import (
        WAVE3B_SPLAT_PRESETS,
        apply_fusion_v2_cube_sheets,
        build_wave3_fusion_v2,
        compute_voxel_papyrus_gate_3d,
        infer_adapter_v2_cube_sheets_batched,
        load_any_dinovol_adapter,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[turn9-stage0] Device={gpu_name} ({total_gib:.2f} GiB) | 0.00 CU local gate", flush=True)

    m_doc = json.loads((stage0_cache / "stage0_cache_manifest.json").read_text(encoding="utf-8"))
    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))
    strip_gt: dict[str, Any] = {}
    for scroll_name in ("PHerc1447", "PHerc0841"):
        strip = strips[scroll_name]
        full = incrop_bench.load_strip(data_dir, strip)
        side_sign = float(m_doc["side_sign"][scroll_name])
        strip_gt[scroll_name] = (
            full["points"],
            (full["normal"] * side_sign).astype(np.float32),
            full["ok"],
            full["ink"],
            full["area"],
            strip,
        )

    # -----------------------------------------------------------------------
    # Mode 1: --cache-t33-only (pristine CUDA context per slice; resumable!)
    # -----------------------------------------------------------------------
    if args.cache_t33_only:
        scrolls_to_run = (args.scroll,) if args.scroll else ("PHerc1447", "PHerc0841")
        todo: list[tuple[str, int, dict[str, Any], Path]] = []
        for sc in scrolls_to_run:
            ents = m_doc["entries"][sc]
            for ci in range(max(0, args.start_cube), min(len(ents), args.end_cube)):
                t33_p = stage0_cache / sc / f"cube_{ci:02d}_t33.npz"
                if not t33_p.is_file():
                    todo.append((sc, ci, ents[ci], t33_p))
        if not todo:
            print(f"[cache-t33] All requested cubes already cached for {scrolls_to_run} [{args.start_cube}:{args.end_cube}].", flush=True)
            return 0

        print(f"[cache-t33] Computing {len(todo)} cubes for {scrolls_to_run} [{args.start_cube}:{args.end_cube}]...", flush=True)
        teacher_encoder, _ = load_frozen_dinovol_teacher(backbone_ckpt, device, rope_mode="physical_256")
        use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
        bf16_teacher = bool(device.type == "cuda" and 0.0 < total_gib < 14.0 and use_bf16)
        if bf16_teacher:
            teacher_encoder.to(dtype=torch.bfloat16)
            for m_sub in teacher_encoder.modules():
                if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                    m_sub.periods.data = m_sub.periods.data.float()
            torch.cuda.empty_cache()

        adp_t33, _ = load_any_dinovol_adapter(t33_ckpt, torch.device("cpu"))
        sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
        normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

        for sc, ci, ent, t33_p in todo:
            geom_p = _resolve_cached_npz(ent["geom_npz"], stage0_cache, sc)
            with np.load(geom_p) as gz:
                raw_u8 = gz["raw_u8"]
                pts_np = gz["points_np"]
                nrm_np = gz["normals_np"]
                msk_np = gz["mask_np"]
                stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
            anc = ScrollAnchorStats(**ent["anchors"])

            with torch.inference_mode():
                t0_c = time.perf_counter()
                cube_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(device)
                cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
                pyr = extract_teacher_pyramid(
                    teacher_encoder,
                    cube_norm.to(dtype=torch.bfloat16) if bf16_teacher else cube_norm,
                    torch.bfloat16 if bf16_teacher else (torch.bfloat16 if use_bf16 else torch.float16),
                )
                del cube_t, cube_norm
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                adp_t33.to(device)
                p_t33_list = infer_adapter_v2_cube_sheets_batched(
                    adp_t33,
                    None,
                    normalizer,
                    raw_u8,
                    pts_np,
                    nrm_np,
                    msk_np,
                    stacks_u8,
                    anc,
                    device,
                    sampler=sk_sampler,
                    teacher_pyr=pyr,
                    patch_xy=128,
                    overlap=0.5,
                    tile_batch=2 if total_gib < 14.0 else 24,
                    min_valid_frac=0.0,
                    return_timings=False,
                )
                _sync(device)
                dt_c = time.perf_counter() - t0_c
                adp_t33.cpu()
                del pyr
            t33_arr = np.stack([np.asarray(a, dtype=np.float16) for a in p_t33_list], axis=0)
            np.savez_compressed(t33_p, p_t33=t33_arr)
            del p_t33_list, t33_arr, raw_u8, pts_np, nrm_np, msk_np, stacks_u8
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [cache-t33] {sc} cube_{ci:02d} -> {t33_p.name} ({dt_c:.2f}s)", flush=True)
        return 0

    # -----------------------------------------------------------------------
    # Mode 2: Full 32-Cube Stage-0 Evaluation (loads cached T3-3, NO DinoVol!)
    # -----------------------------------------------------------------------
    t33_preds: dict[str, list[list[np.ndarray]]] = {"PHerc1447": [], "PHerc0841": []}
    gate_a_records: dict[str, list[dict[str, Any]]] = {"PHerc1447": [], "PHerc0841": []}

    for scroll_name in ("PHerc1447", "PHerc0841"):
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        vox_um = float(strip["voxel_um"])
        ents = m_doc["entries"][scroll_name]
        for ci, ent in enumerate(ents):
            oz, oy, ox = (int(v) for v in ent["origin"])
            t33_p = stage0_cache / scroll_name / f"cube_{ci:02d}_t33.npz"
            if not t33_p.is_file():
                raise FileNotFoundError(f"Missing cached T3-3 file {t33_p}; run --cache-t33-only first!")
            with np.load(t33_p) as tz:
                t33_preds[scroll_name].append([tz["p_t33"][k].astype(np.float32) for k in range(tz["p_t33"].shape[0])])

            geom_p = _resolve_cached_npz(ent["geom_npz"], stage0_cache, scroll_name)
            with np.load(geom_p) as gz:
                raw_u8 = gz["raw_u8"]
            gt_ink_3d, _ = _build_cube_gt_masks(points, normal, ok, ink, area, (oz, oy, ox), tool.SIDE)
            n_ink_vox = int(gt_ink_3d.sum())

            # Gate A: T9-A CT-only void-skip gate on uncontended 10 GiB RTX 3080
            _sync(device)
            t0_g = time.perf_counter()
            g_res = gate_cube_for_ink_inference(
                raw_u8,
                voxel_um=vox_um,
                audit_sample_prob=0.10,
                audit_seed=42,
                cube_key=f"{scroll_name}_c{ci:02d}",
                device=device,
            )
            _sync(device)
            g_ms = (time.perf_counter() - t0_g) * 1000.0
            gate_a_records[scroll_name].append(
                {
                    "cube_idx": int(ci),
                    "has_gt_ink": bool(n_ink_vox > 0),
                    "gt_ink_voxels": int(n_ink_vox),
                    "decision": str(g_res.decision),
                    "should_infer": bool(g_res.should_infer),
                    "selected_for_audit": bool(g_res.selected_for_audit),
                    "skip_reason": str(g_res.skip_reason),
                    "intact_parenchyma_frac": round(float(g_res.intact_parenchyma_frac), 4),
                    "macro_void_frac": round(float(g_res.macro_void_frac), 4),
                    "sheet_continuity_score": round(float(g_res.sheet_continuity_score), 4),
                    "laminar_planarity_score": round(float(g_res.laminar_planarity_score), 4),
                    "gpu_ms": round(float(g_ms), 3),
                    "ct_tracking_uses_ink_input": bool(g_res.ct_tracking_uses_ink_input),
                }
            )
        n_skips = sum(1 for r in gate_a_records[scroll_name] if r["decision"] == "SKIP")
        print(
            f"[gate-A] {scroll_name}: 16 cubes | SKIP={n_skips}/16 | "
            f"gate_med={np.median([r['gpu_ms'] for r in gate_a_records[scroll_name]]):.2f} ms",
            flush=True,
        )

    # Summarize Gate A
    gate_a_summary: dict[str, Any] = {}
    total_inked = 0
    total_false_skips = 0
    for scroll_name in ("PHerc1447", "PHerc0841"):
        recs = gate_a_records[scroll_name]
        inked = [r for r in recs if r["has_gt_ink"]]
        f_skips = [r for r in inked if r["decision"] == "SKIP"]
        total_inked += len(inked)
        total_false_skips += len(f_skips)
        gate_a_summary[scroll_name] = {
            "n_cubes": len(recs),
            "n_inked_cubes": len(inked),
            "n_keep": int(sum(r["decision"] == "KEEP" for r in recs)),
            "n_uncertain_pass_through": int(sum(r["decision"] == "UNCERTAIN_PASS_THROUGH" for r in recs)),
            "n_skip": int(sum(r["decision"] == "SKIP" for r in recs)),
            "inked_false_skips": len(f_skips),
            "inked_false_skip_rate": round(len(f_skips) / max(len(inked), 1), 6),
            "parenchyma_frac_min_med_max": [
                round(float(min(r["intact_parenchyma_frac"] for r in recs)), 4),
                round(float(np.median([r["intact_parenchyma_frac"] for r in recs])), 4),
                round(float(max(r["intact_parenchyma_frac"] for r in recs)), 4),
            ],
            "gpu_latency_ms_median": round(float(np.median([r["gpu_ms"] for r in recs])), 3),
            "gpu_latency_ms_p95": round(float(np.percentile([r["gpu_ms"] for r in recs], 95.0)), 3),
            "all_ct_only_verified": bool(all(not r["ct_tracking_uses_ink_input"] for r in recs)),
        }
    gate_a_summary["overall_inked_false_skips"] = int(total_false_skips)
    gate_a_summary["overall_inked_cubes"] = int(total_inked)
    gate_a_summary["gate_passed_zero_false_skip"] = bool(total_false_skips == 0)

    # -----------------------------------------------------------------------
    # 2. Gate B (Paired Fusion), Gate C (3D Normal-Sampled T9-B), Gate D (T9-F Real CT)
    # -----------------------------------------------------------------------
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    sheet_variants = (
        "fusion_v2_b20_3reader",
        "h7c3_t33_3reader",
        "h9c1_soft_and_poe_2d_sheet",
    )
    all_variants = sheet_variants + ("h9e2_soft_and_poe_3d",)

    metrics_eval: dict[str, dict[str, Any]] = {v: {} for v in all_variants}
    matched_recall_eval: dict[str, dict[str, Any]] = {v: {} for v in all_variants}
    sheet_h5b2_eval: dict[str, dict[str, Any]] = {v: {"all_scores": [], "all_labels": [], "per_scroll": {}} for v in sheet_variants}
    gate_c_checks: list[dict[str, Any]] = []
    gate_d_t9f_records: dict[str, list[dict[str, Any]]] = {"PHerc1447": [], "PHerc0841": []}
    gate_d_norm_records: list[dict[str, Any]] = []

    nu_offsets = np.linspace(-8.0, 8.0, 17, dtype=np.float32)

    for scroll_name in ("PHerc1447", "PHerc0841"):
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        vox_um = float(strip["voxel_um"])
        ents = m_doc["entries"][scroll_name]

        acc_y: dict[str, list[np.ndarray]] = {v: [] for v in all_variants}
        acc_p: dict[str, list[np.ndarray]] = {v: [] for v in all_variants}
        ab_recto: dict[str, list[float]] = {v: [] for v in all_variants}
        ab_nbr: dict[str, list[float]] = {v: [] for v in all_variants}
        ab_air: dict[str, list[float]] = {v: [] for v in all_variants}
        ab_adap: dict[str, list[float]] = {v: [] for v in all_variants}
        un_se: dict[str, list[float]] = {v: [] for v in all_variants}
        sh_pos: dict[str, list[float]] = {v: [] for v in sheet_variants}
        sh_neg: dict[str, list[float]] = {v: [] for v in sheet_variants}
        sh_p99: dict[str, list[float]] = {v: [] for v in sheet_variants}

        for ci, ent in enumerate(ents):
            oz, oy, ox = (int(v) for v in ent["origin"])
            anc = ScrollAnchorStats(**ent["anchors"])
            with np.load(_resolve_cached_npz(ent["geom_npz"], stage0_cache, scroll_name)) as gz:
                raw_u8 = gz["raw_u8"]
                pts_np = gz["points_np"]
                nrm_np = gz["normals_np"]
                msk_np = gz["mask_np"]
                stacks_u8 = [gz["stacks_u8"][k] for k in range(gz["stacks_u8"].shape[0])]
            with np.load(_resolve_cached_npz(ent["surf_npz"], stage0_cache, scroll_name)) as sz:
                b3d = sz["band_3d"] if "band_3d" in sz.files else None
                n3d = sz["normal_3d"] if "normal_3d" in sz.files else None
            with np.load(_resolve_cached_npz(ent["preds_npz"], stage0_cache, scroll_name)) as pz:
                p_rv3 = [pz["p_rv3"][k].astype(np.float32) for k in range(pz["p_rv3"].shape[0])]
                p_t32 = [pz["p_t32"][k].astype(np.float32) for k in range(pz["p_t32"].shape[0])]
                p_t32b = [pz["p_t32b"][k].astype(np.float32) for k in range(pz["p_t32b"].shape[0])]
            p_t33 = t33_preds[scroll_name][ci]

            unsup_c = precompute_unsup_ct_cache(raw_u8[::4, ::4, ::4])
            gt_ink_3d, gt_area_3d = _build_cube_gt_masks(points, normal, ok, ink, area, (oz, oy, ox), tool.SIDE)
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
                    r0_c, r1_c = int(rs.min()), int(rs.max()) + 1
                    c0_c, c1_c = int(cs.min()), int(cs.max()) + 1
                    step_g = max(1, max(r1_c - r0_c, c1_c - c0_c) // 160)
                    sub_pts = points[r0_c:r1_c:step_g, c0_c:c1_c:step_g] - np.array([oz, oy, ox], dtype=np.float32)
                    sub_in = in_cube[r0_c:r1_c:step_g, c0_c:c1_c:step_g]
                    sub_ink = sub_in & ink[r0_c:r1_c:step_g, c0_c:c1_c:step_g]
                    sub_bg = sub_in & (~ink[r0_c:r1_c:step_g, c0_c:c1_c:step_g])
                    if sub_pts.shape[0] >= 4 and sub_pts.shape[1] >= 4 and int(sub_ink.sum()) >= 20 and int(sub_bg.sum()) >= 20:
                        ab_c = precompute_antibleed_ct_cache(
                            raw_u8.astype(np.float32),
                            sub_pts[..., 2],
                            sub_pts[..., 1],
                            sub_pts[..., 0],
                            sub_ink,
                            sub_bg,
                            max_offset_vx=12,
                            thin_slab_half_width_vx=2,
                        )

            p_adp_stock = [0.5 * (a + b) for a, b in zip(p_t32, p_t32b)]
            f3_stock, _ = apply_fusion_v2_cube_sheets(
                fusion_mod,
                p_rv3,
                p_adp_stock,
                stacks_u8,
                msk_np,
                pts_np,
                anc,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                use_tear_rim=True,
                device=device,
            )
            h7c3_t33 = apply_h7c3_cube_sheets(
                p_rv3,
                p_t32,
                p_t33,
                stacks_u8,
                msk_np,
                pts_np,
                anc,
                ls_floors=((0.25, 0.50), (0.125, 0.75), (0.025, 0.925)),
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um,
                use_tear_rim=True,
                method="H7C-3",
                device=device,
            )["consensus_2d"]
            poe_2d_sheets = [
                fuse_frozen_rank_logodds(a, b, weight_a=0.70, disagreement_beta=0.30, mode="soft_and_poe").fused_scores.reshape(a.shape).astype(np.float32)
                for a, b in zip(f3_stock, h7c3_t33)
            ]

            prep = prepare_rank_preserving_cube(
                pts_np,
                nrm_np,
                msk_np,
                stacks_u8,
                raw_u8,
                anchors=anc,
                band_3d=b3d,
                normal_3d=n3d,
                splat_offsets=soft50["splat_offsets"],
                normal_step=float(soft50["normal_step"]),
                chunk_size=int(soft50["chunk_size"]),
                device=device,
            )
            gate_3d = compute_voxel_papyrus_gate_3d(
                raw_u8,
                anc,
                air_suppress=float(soft50["air_suppress"]),
                tau_shift_sigma=float(soft50["tau_shift_sigma"]),
                device=device,
            )

            def _record_vol(v_name: str, vol_3d: np.ndarray) -> None:
                se, _ = score_unsup_from_cache(vol_3d[::4, ::4, ::4], unsup_c)
                un_se[v_name].append(float(se))
                if q_band9 is not None and y_loc_u8 is not None:
                    p_band = vol_3d[q_band9[:, :, 0], q_band9[:, :, 1], q_band9[:, :, 2]].max(axis=1)
                    acc_y[v_name].append(y_loc_u8)
                    acc_p[v_name].append(p_band.astype(np.float32))
                if ab_c is not None:
                    r_auc, nbr_b, air_s, adap_a, _cov, _dstd = score_antibleed_extended_from_cache(vol_3d, ab_c)
                    if r_auc is not None:
                        ab_recto[v_name].append(float(r_auc))
                    if nbr_b is not None:
                        ab_nbr[v_name].append(float(nbr_b))
                    if air_s is not None:
                        ab_air[v_name].append(float(air_s))
                    if adap_a is not None:
                        ab_adap[v_name].append(float(adap_a))

            vol_f3 = splat_prepared_soft50_air88(prep, gate_3d, f3_stock, pts_np, nrm_np, msk_np, tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device)
            vol_h7c3 = splat_prepared_soft50_air88(prep, gate_3d, h7c3_t33, pts_np, nrm_np, msk_np, tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device)
            vol_poe2d = splat_prepared_soft50_air88(prep, gate_3d, poe_2d_sheets, pts_np, nrm_np, msk_np, tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device)

            # H9E-2 3D voxel soft_and_poe (strictly zero-tuned, fixed w_a=0.70, beta=0.30)
            with torch.inference_mode():
                t_a = torch.from_numpy(vol_f3).to(device)
                t_b = torch.from_numpy(vol_h7c3).to(device)
                f_res = fuse_canonical_3d_logits(
                    t_a,
                    t_b,
                    method="soft_and_poe",
                    weight_a=0.70,
                    disagreement_beta=0.30,
                    input_is_logits=False,
                    return_logits=False,
                    verify_readonly=False,
                )
                vol_poe3d = f_res.fused.detach().float().cpu().numpy()
                del t_a, t_b, f_res

            _record_vol("fusion_v2_b20_3reader", vol_f3)
            _record_vol("h7c3_t33_3reader", vol_h7c3)
            _record_vol("h9c1_soft_and_poe_2d_sheet", vol_poe2d)
            _record_vol("h9e2_soft_and_poe_3d", vol_poe3d)

            # Sheet-level H5B-2 & neg_sheet_p99 + collect positive/negative wrap indices for Gate C
            pos_ks: list[int] = []
            neg_ks: list[int] = []
            for v_name, p_list in (
                ("fusion_v2_b20_3reader", f3_stock),
                ("h7c3_t33_3reader", h7c3_t33),
                ("h9c1_soft_and_poe_2d_sheet", poe_2d_sheets),
            ):
                for k in range(len(p_list)):
                    msk = msk_np[k]
                    if float(msk.mean()) < 0.20:
                        continue
                    q_pts = np.clip(np.rint(pts_np[k][msk]).astype(np.int64), 0, tool.SIDE - 1)
                    n_gt_ink = int(gt_ink_3d[q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]].sum())
                    n_gt_area = int(gt_area_3d[q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]].sum())
                    if n_gt_ink >= 250:
                        lbl = 1
                        if v_name == "fusion_v2_b20_3reader":
                            pos_ks.append(k)
                    elif n_gt_ink == 0 and (n_gt_area >= 400 or int(msk.sum()) >= 4000):
                        lbl = 0
                        if v_name == "fusion_v2_b20_3reader":
                            neg_ks.append(k)
                    else:
                        continue
                    mid_ct = stacks_u8[k][stacks_u8[k].shape[0] // 2].astype(np.float32)
                    sc_val = float(score_greek_column_hotspot(p_list[k], mid_ct, msk, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
                    sheet_h5b2_eval[v_name]["all_scores"].append(sc_val)
                    sheet_h5b2_eval[v_name]["all_labels"].append(lbl)
                    if lbl == 1:
                        sh_pos[v_name].append(sc_val)
                    else:
                        sh_neg[v_name].append(sc_val)
                        sh_p99[v_name].append(float(np.percentile(p_list[k][msk], 99.0)))

            # Gate C: Real-scroll 3D normal-sampled T9-B on PHerc1447 (fixing Wave-8's constant-2D broadcast!)
            if scroll_name == "PHerc1447" and len(gate_c_checks) < 6 and len(pos_ks) >= 1 and len(neg_ks) >= 2:
                # Build GT-inked wrap stack + nearest blank neighbor wrap vs blank-only pair
                k_pos = pos_ks[0]
                k_neg0, k_neg1 = neg_ks[0], neg_ks[1]
                p_pos_17 = _sample_vol3d_normal_stack(vol_f3, pts_np[k_pos], nrm_np[k_pos], nu_offsets)
                p_neg0_17 = _sample_vol3d_normal_stack(vol_f3, pts_np[k_neg0], nrm_np[k_neg0], nu_offsets)
                p_neg1_17 = _sample_vol3d_normal_stack(vol_f3, pts_np[k_neg1], nrm_np[k_neg1], nu_offsets)
                ct_pos_17 = stacks_u8[k_pos].astype(np.float32)
                ct_neg0_17 = stacks_u8[k_neg0].astype(np.float32)
                ct_neg1_17 = stacks_u8[k_neg1].astype(np.float32)

                r_pos = score_interwrap_decorrelated_prose_v2(
                    [p_pos_17, p_neg0_17],
                    [ct_pos_17, ct_neg0_17],
                    nu_offsets_vx=nu_offsets,
                    voxel_um=vox_um,
                    p3d_volume_for_audit=vol_f3,
                )
                r_neg = score_interwrap_decorrelated_prose_v2(
                    [p_neg0_17, p_neg1_17],
                    [ct_neg0_17, ct_neg1_17],
                    nu_offsets_vx=nu_offsets,
                    voxel_um=vox_um,
                    p3d_volume_for_audit=vol_f3,
                )
                assert r_pos.p3d_bytes_mutated == 0 and r_pos.p3d_sha256_preserved
                assert r_neg.p3d_bytes_mutated == 0 and r_neg.p3d_sha256_preserved
                gate_c_checks.append(
                    {
                        "scroll": scroll_name,
                        "cube_idx": int(ci),
                        "pos_wrap_prose_v2": round(float(r_pos.prose_score_v2), 5),
                        "pos_wrap_h8c2_base": round(float(r_pos.h8c2_base_score), 5),
                        "pos_wrap_bridge_veto": round(float(r_pos.bridge_plunge_veto), 4),
                        "pos_wrap_ncc_2d": round(float(r_pos.cross_wrap_ncc_2d_max), 4),
                        "pos_wrap_route": str(r_pos.review_lane),
                        "neg_wrap_prose_v2": round(float(r_neg.prose_score_v2), 5),
                        "neg_wrap_h8c2_base": round(float(r_neg.h8c2_base_score), 5),
                        "neg_wrap_route": str(r_neg.review_lane),
                        "p3d_bytes_mutated": 0,
                    }
                )

            # Gate D: T9-F Real-CT Dipole-Fringe & Cross-Energy Audit on first K cubes per scroll
            if ci < int(args.t9f_cubes_per_scroll):
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                # Try native 256^3 first; fallback cleanly to centered 128^3 if 10 GiB VRAM OOMs
                used_side = tool.SIDE
                ct_sub = raw_u8
                vol_sub = vol_f3
                gt_sub = gt_ink_3d
                t9f_res = None
                try:
                    ct_t = torch.from_numpy(np.ascontiguousarray(ct_sub, dtype=np.float32)).to(device)
                    vol_t = torch.from_numpy(np.ascontiguousarray(vol_sub, dtype=np.float32)).to(device)
                    _sync(device)
                    t0_f = time.perf_counter()
                    t9f_res = compute_phase_dipole_fringe_map_3d(
                        ct_t, voxel_um=vox_um, p3d_cube=vol_t, return_derived_map=False, verify_readonly=True
                    )
                    _sync(device)
                    t9f_ms = (time.perf_counter() - t0_f) * 1000.0
                except torch.OutOfMemoryError:
                    del ct_t, vol_t
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    used_side = 128
                    ct_sub = raw_u8[64:192, 64:192, 64:192]
                    vol_sub = vol_f3[64:192, 64:192, 64:192]
                    gt_sub = gt_ink_3d[64:192, 64:192, 64:192]
                    ct_t = torch.from_numpy(np.ascontiguousarray(ct_sub, dtype=np.float32)).to(device)
                    vol_t = torch.from_numpy(np.ascontiguousarray(vol_sub, dtype=np.float32)).to(device)
                    _sync(device)
                    t0_f = time.perf_counter()
                    t9f_res = compute_phase_dipole_fringe_map_3d(
                        ct_t, voxel_um=vox_um, p3d_cube=vol_t, return_derived_map=False, verify_readonly=True
                    )
                    _sync(device)
                    t9f_ms = (time.perf_counter() - t0_f) * 1000.0

                assert t9f_res.ct_bytes_mutated == 0 and t9f_res.p3d_bytes_mutated == 0
                assert t9f_res.derived_p3d is None
                peak_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024**3) if device.type == "cuda" else 0.0
                comb = torch.maximum(t9f_res.p_fringe, t9f_res.p_inclusion)
                w_clean = (1.0 - 0.65 * comb).detach().cpu().numpy()
                ink_m = gt_sub > 0
                if int(ink_m.sum()) > 0:
                    # Probability-mass-weighted ink retention on real GT-inked voxels
                    p_ink = vol_sub[ink_m]
                    denom = float(p_ink.sum())
                    ink_ret = float((p_ink * w_clean[ink_m]).sum() / denom) if denom > 1e-6 else float(w_clean[ink_m].mean())
                    p_fr_ink = float(t9f_res.p_fringe.detach().cpu().numpy()[ink_m].mean())
                    p_inc_ink = float(t9f_res.p_inclusion.detach().cpu().numpy()[ink_m].mean())
                else:
                    ink_ret, p_fr_ink, p_inc_ink = None, None, None
                gate_d_t9f_records[scroll_name].append(
                    {
                        "cube_idx": int(ci),
                        "cube_side": int(used_side),
                        "gpu_ms": round(float(t9f_ms), 2),
                        "peak_vram_gib": round(peak_gib, 3),
                        "ct_bytes_mutated": 0,
                        "p3d_bytes_mutated": 0,
                        "p_fringe_p99": round(float(torch.quantile(t9f_res.p_fringe.reshape(-1)[::8], 0.99).item()), 4),
                        "p_inclusion_p99": round(float(torch.quantile(t9f_res.p_inclusion.reshape(-1)[::8], 0.99).item()), 4),
                        "gt_ink_voxels": int(ink_m.sum()),
                        "gt_ink_mass_retention_alpha065": round(ink_ret, 4) if ink_ret is not None else None,
                        "gt_ink_mean_p_fringe": round(p_fr_ink, 4) if p_fr_ink is not None else None,
                        "gt_ink_mean_p_inclusion": round(p_inc_ink, 4) if p_inc_ink is not None else None,
                    }
                )

                if scroll_name == "PHerc1447":
                    _sync(device)
                    t0_n = time.perf_counter()
                    n_res = normalize_scroll_energy_psf_3d(
                        ct_t, src_voxel_um=8.640, target_voxel_um=9.362, verify_readonly=True
                    )
                    _sync(device)
                    n_ms = (time.perf_counter() - t0_n) * 1000.0
                    assert n_res.ct_bytes_mutated == 0 and n_res.prize_legal
                    gate_d_norm_records.append(
                        {
                            "cube_idx": int(ci),
                            "cube_side": int(used_side),
                            "gpu_ms": round(float(n_ms), 2),
                            "gain_applied": round(float(n_res.gain_applied), 4),
                            "psf_sigma_vx_applied": round(float(n_res.psf_sigma_vx_applied), 4),
                            "src_body_p50": round(float(n_res.anchor_stats["src_body_p50"]), 2),
                            "dst_body_p50": round(float(n_res.anchor_stats["dst_body_p50"]), 2),
                            "noise_mad_ratio": round(float(n_res.anchor_stats["noise_mad_ratio"]), 4),
                            "ct_bytes_mutated": 0,
                        }
                    )
                    del n_res
                del ct_t, vol_t, t9f_res, comb
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del vol_f3, vol_h7c3, vol_poe2d, vol_poe3d, prep, gate_3d

        # Aggregate Gate B scroll metrics
        for v_name in all_variants:
            y_all = np.concatenate(acc_y[v_name], axis=0)
            p_all = np.concatenate(acc_p[v_name], axis=0)
            auc3d = float(roc_auc(y_all, p_all))
            ap3d = float(average_precision(y_all, p_all))
            metrics_eval[v_name][scroll_name] = {
                "cubes_evaluated": len(ents),
                "auc_3d_bandmax4": round(auc3d, 4),
                "ap_3d_bandmax4": round(ap3d, 4),
                "elai_recto_auc": round(float(np.mean(ab_recto[v_name])), 4) if ab_recto[v_name] else None,
                "elai_nbr_bleed": round(float(np.mean(ab_nbr[v_name])), 4) if ab_nbr[v_name] else None,
                "elai_air_spill": round(float(np.mean(ab_air[v_name])), 4) if ab_air[v_name] else None,
                "elai_adaptive_air_spill": round(float(np.mean(ab_adap[v_name])), 4) if ab_adap[v_name] else None,
                "hessian_sheet_energy": round(float(np.mean(un_se[v_name])), 4),
            }
            # Shrinkage-proof matched-recall metrics (9B evaluate_matched_recall_metrics)
            mr = evaluate_matched_recall_metrics(
                torch.from_numpy(p_all.astype(np.float32)),
                torch.from_numpy(y_all.astype(np.float32)),
                target_recalls=(0.50, 0.70, 0.85),
            )
            matched_recall_eval[v_name][scroll_name] = {
                "roc_auc": round(float(mr["roc_auc"]), 5),
                "ap": round(float(mr["ap"]), 5),
                "raw_neg_p99": round(float(mr["raw_neg_p99"]), 5),
                "fpr_at_recall_50": round(float(mr["matched_recall"]["r50"]["fpr"]), 5),
                "fpr_at_recall_70": round(float(mr["matched_recall"]["r70"]["fpr"]), 5),
                "fpr_at_recall_85": round(float(mr["matched_recall"]["r85"]["fpr"]), 5),
                "precision_at_recall_85": round(float(mr["matched_recall"]["r85"]["precision"]), 5),
            }

        for v_name in sheet_variants:
            sc_y = np.asarray([1] * len(sh_pos[v_name]) + [0] * len(sh_neg[v_name]), dtype=np.uint8)
            sc_p = np.asarray(sh_pos[v_name] + sh_neg[v_name], dtype=np.float32)
            sheet_h5b2_eval[v_name]["per_scroll"][scroll_name] = {
                "n_pos_sheets": len(sh_pos[v_name]),
                "n_neg_sheets": len(sh_neg[v_name]),
                "auroc": round(float(roc_auc(sc_y, sc_p)), 4),
                "pos_mean": round(float(np.mean(sh_pos[v_name])), 5),
                "neg_mean": round(float(np.mean(sh_neg[v_name])), 5),
                "neg_sheet_p99_mean": round(float(np.mean(sh_p99[v_name])), 4),
            }

    for v_name in sheet_variants:
        sc_y = np.asarray(sheet_h5b2_eval[v_name]["all_labels"], dtype=np.uint8)
        sc_p = np.asarray(sheet_h5b2_eval[v_name]["all_scores"], dtype=np.float32)
        sheet_h5b2_eval[v_name]["overall_auroc"] = round(float(roc_auc(sc_y, sc_p)), 4)
        sheet_h5b2_eval[v_name]["n_total_sheets"] = int(len(sc_y))
        del sheet_h5b2_eval[v_name]["all_scores"]
        del sheet_h5b2_eval[v_name]["all_labels"]

    # -----------------------------------------------------------------------
    # 3. Gate D-2: T9-A Multi-Band Plans for Top-6 First-Letters-Eligible Scrolls
    # -----------------------------------------------------------------------
    hab_doc = json.loads(habitat_json.read_text(encoding="utf-8"))
    hab_by_scroll = {row["scroll"]: row for row in hab_doc.get("scrolls", [])}
    priority_scrolls = ("PHerc0813", "PHerc0800", "PHerc0191", "PHerc1203", "PHerc0268", "PHerc1545")
    t9a_plans_out: dict[str, Any] = {}
    for sc in priority_scrolls:
        row = hab_by_scroll[sc]
        vox = float(row["voxel_um"])
        span_mm = float(row["reserved_axial_span_mm"])
        plan = plan_multiband_axial_sweeps(
            scroll_id=sc,
            eligible_axial_span_mm=span_mm,
            voxel_um=vox,
            cu_budget=14.84,
            mode="adaptive",
            void_skip_fraction=0.30,
            overhead_fraction=0.12,
            tier1_speedup_factor=1.40,
        )
        assert plan.reserved_upper_third_compliant and plan.non_overlapping and (not plan.ct_tracking_uses_ink_input)
        t9a_plans_out[sc] = asdict(plan)

    # Promotion / hold decision for Gate B (H9C-1 / H9E-2 vs frozen fusion_v2_b20_3reader)
    base_0841 = metrics_eval["fusion_v2_b20_3reader"]["PHerc0841"]
    base_1447 = metrics_eval["fusion_v2_b20_3reader"]["PHerc1447"]
    base_mr_0841 = matched_recall_eval["fusion_v2_b20_3reader"]["PHerc0841"]
    promotion_checks = {}
    for cand in ("h9c1_soft_and_poe_2d_sheet", "h9e2_soft_and_poe_3d"):
        c_0841 = metrics_eval[cand]["PHerc0841"]
        c_1447 = metrics_eval[cand]["PHerc1447"]
        c_mr_0841 = matched_recall_eval[cand]["PHerc0841"]
        passes = bool(
            c_0841["auc_3d_bandmax4"] >= 0.835
            and c_0841["ap_3d_bandmax4"] >= 0.720
            and c_1447["auc_3d_bandmax4"] >= base_1447["auc_3d_bandmax4"] - 0.002
            and c_mr_0841["fpr_at_recall_85"] <= base_mr_0841["fpr_at_recall_85"]
        )
        promotion_checks[cand] = {
            "delta_0841_auc": round(c_0841["auc_3d_bandmax4"] - base_0841["auc_3d_bandmax4"], 4),
            "delta_0841_ap": round(c_0841["ap_3d_bandmax4"] - base_0841["ap_3d_bandmax4"], 4),
            "delta_1447_auc": round(c_1447["auc_3d_bandmax4"] - base_1447["auc_3d_bandmax4"], 4),
            "delta_0841_fpr_at_r85": round(c_mr_0841["fpr_at_recall_85"] - base_mr_0841["fpr_at_recall_85"], 5),
            "passes_turn9_promotion_gate": passes,
        }

    out_doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "colab_cu": 0.0,
        "gpu_name": gpu_name,
        "gpu_vram_gib": round(total_gib, 2),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "baseline_reproduction_check": {
            "expected_1447_auc": 0.7819,
            "measured_1447_auc": base_1447["auc_3d_bandmax4"],
            "expected_0841_auc": 0.8326,
            "measured_0841_auc": base_0841["auc_3d_bandmax4"],
            "within_0p002_tolerance": bool(
                abs(base_1447["auc_3d_bandmax4"] - 0.7819) <= 0.002
                and abs(base_0841["auc_3d_bandmax4"] - 0.8326) <= 0.002
            ),
        },
        "gate_a_t9a_void_skip_32cubes": gate_a_summary,
        "gate_a_per_cube": gate_a_records,
        "gate_b_paired_fusion_32cubes": metrics_eval,
        "gate_b_matched_recall_32cubes": matched_recall_eval,
        "gate_b_sheet_h5b2": sheet_h5b2_eval,
        "gate_b_promotion_decision": {
            "recommended_default": (
                next((k for k, v in promotion_checks.items() if v["passes_turn9_promotion_gate"]), "fusion_v2_b20_3reader")
            ),
            "candidates": promotion_checks,
        },
        "gate_c_t9b_real_3d_normal_sampled_checks": gate_c_checks,
        "gate_d_t9f_real_ct_dipole_audit": gate_d_t9f_records,
        "gate_d_t9f_cross_energy_norm_1447": gate_d_norm_records,
        "gate_d_t9a_6scroll_multiband_plans": t9a_plans_out,
    }

    viols = assert_coordinate_free_payload(out_doc)
    if viols:
        raise RuntimeError(f"Coordinate firewall violation in Stage-0 output: {viols}")
    assert_coordinate_free_dict(out_doc)

    out_path = repo_root / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("\n=== STAGE-0 ZERO-CU 32-CUBE REAL-CT GATE SUMMARY ===", flush=True)
    print(f"  Baseline repro: 1447={base_1447['auc_3d_bandmax4']:.4f} (exp 0.7819), 0841={base_0841['auc_3d_bandmax4']:.4f} (exp 0.8326)", flush=True)
    print(f"  Gate A (T9-A Void-Skip): inked_false_skips={total_false_skips}/{total_inked} | passed={gate_a_summary['gate_passed_zero_false_skip']}", flush=True)
    for v_name in all_variants:
        m4 = metrics_eval[v_name]["PHerc1447"]
        m8 = metrics_eval[v_name]["PHerc0841"]
        mr8 = matched_recall_eval[v_name]["PHerc0841"]
        p99 = sheet_h5b2_eval[v_name]["per_scroll"]["PHerc0841"]["neg_sheet_p99_mean"] if v_name in sheet_h5b2_eval else None
        print(
            f"  Gate B {v_name:28s}: 1447={m4['auc_3d_bandmax4']:.4f}/{m4['ap_3d_bandmax4']:.4f} | "
            f"0841={m8['auc_3d_bandmax4']:.4f}/{m8['ap_3d_bandmax4']:.4f} | "
            f"0841_FPR@R85={mr8['fpr_at_recall_85']:.5f} | neg_p99={p99}",
            flush=True,
        )
    print(f"  Gate B recommended_default: {out_doc['gate_b_promotion_decision']['recommended_default']}", flush=True)
    print(f"  Gate C (T9-B 3D normal-sampled): n={len(gate_c_checks)} checks, 0 B mutated", flush=True)
    print(f"  Wrote {out_path} ({out_path.stat().st_size:,} B) in {out_doc['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
