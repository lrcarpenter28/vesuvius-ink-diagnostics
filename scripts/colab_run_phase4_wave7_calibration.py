"""Phase 4 Wave 7A — Real-Scroll GT Ink Calibration (`PHerc1447` & `PHerc0841`):
Soft-Floor `T6-C` (`H6C-3soft`) Gate + Multi-Wrap `H5B-3cal` & Real-Ink Normal PSF Measurement.

Executes in one deduplicated Stage-I GPU pass (`<= 44` unique `256^3` cubes across `PHerc1447`
and `PHerc0841`, `~12-16 min` on G4 Blackwell / A100):
  - Part A (Exact 32-Cube Stage-I Gate matching Wave-6 Stage 0):
      Compares `fusion_v2_b20_2reader`, `fusion_v2_b20_3reader`, `h6c3_hard_rv3lead`, and
      `h6c3_softfloor_rv3lead` on 3D-AUC (`bandmax4`), anti-bleed, Hessian sheet energy,
      real-scroll `H5B-2` positive-vs-blank sheet AUROC, blank `p99`, and `s/cube <= 15.0`.
  - Part B (12 Real-GT Windows: 6 Positive Ink + 6 Zero-Ink Blank across `PHerc1447` & `PHerc0841`):
      * Freezes `SparseRibbonVolume`s with cryptographic `p3d_bytes_mutated == 0` audit,
      * Runs strictly CT-only `track_bilateral_ct_epidermis_and_midplane` (`H6A-3`),
      * Measures empirical real-ink normal peak offset (`rel_GT`, `rel_mid`) & real `P_3d` FWHM,
      * Benchmarks pixelwise ROC-AUC & PR-AUC (`+-2 vx` band-max vs `0.5 vx` thin-shell at
        `GT`, `delta_nu_mid`, `delta_nu_inner`, `delta_nu_outer`, and bilateral `max`),
      * Scores window-level `H5B-2`, stock `H5B-3`, and multi-wrap calibrated `H5B-3cal`,
      * Renders 8-panel GT calibration plates + compact `.npz` arrays uploaded strictly to
        private Hugging Face (`phase4_wave7/`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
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
from colab_eval_phase4_wave6_gate import H6C3_RV3LEAD_WEIGHTS, splat_prepared_soft50_air88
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
    select_covered_gt_calibration_windows,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))

WAVE7A_VARIANTS: tuple[str, ...] = (
    "fusion_v2_b20_2reader",
    "fusion_v2_b20_3reader",
    "h6c3_hard_rv3lead",
    "h6c3_softfloor_rv3lead",
)


def _measure_profile_peak_and_fwhm(prof: np.ndarray, nu_vx: np.ndarray, voxel_um: float) -> dict[str, float]:
    """Compute sub-grid peak offset (vx & um) and FWHM (vx & um) for a 1D normal profile."""
    arr = np.asarray(prof, dtype=np.float64)
    nu = np.asarray(nu_vx, dtype=np.float64)
    dnu = float(abs(nu[1] - nu[0])) if nu.size > 1 else 0.5
    base = float(np.percentile(arr, 10.0))
    rel = np.maximum(arr - base, 0.0)
    pk_i = int(np.argmax(rel))
    pk_v = float(rel[pk_i])
    pk_nu = float(nu[pk_i])
    if pk_v <= 1e-6:
        return {"peak_nu_vx": 0.0, "peak_nu_um": 0.0, "fwhm_vx": 0.0, "fwhm_um": 0.0, "peak_contrast": 0.0}

    half = 0.5 * pk_v
    left = float(nu[0])
    for k in range(pk_i, 0, -1):
        if rel[k - 1] <= half <= rel[k]:
            t = (half - rel[k - 1]) / max(float(rel[k] - rel[k - 1]), 1e-9)
            left = float(nu[k - 1] + t * (nu[k] - nu[k - 1]))
            break
    right = float(nu[-1])
    for k in range(pk_i, nu.size - 1):
        if rel[k] >= half >= rel[k + 1]:
            t = (rel[k] - half) / max(float(rel[k] - rel[k + 1]), 1e-9)
            right = float(nu[k] + t * (nu[k + 1] - nu[k]))
            break
    fwhm_vx = max(right - left, dnu)
    return {
        "peak_nu_vx": round(pk_nu, 3),
        "peak_nu_um": round(pk_nu * float(voxel_um), 2),
        "fwhm_vx": round(fwhm_vx, 3),
        "fwhm_um": round(fwhm_vx * float(voxel_um), 2),
        "peak_contrast": round(pk_v, 4),
    }


def _pixel_stats(prob_2d: np.ndarray, gt_ink: np.ndarray, eval_mask: np.ndarray) -> dict[str, Any]:
    """Compute pixelwise ROC-AUC, PR-AUC (when ink present), mean, p99, and active fractions."""
    m = np.asarray(eval_mask, dtype=bool)
    p = np.asarray(prob_2d, dtype=np.float32)
    y = np.asarray(gt_ink, dtype=bool)
    vals = p[m] if np.any(m) else p.ravel()
    y_m = y[m] if np.any(m) else y.ravel()
    out: dict[str, Any] = {
        "mean": round(float(np.mean(vals)), 5),
        "p99": round(float(np.percentile(vals, 99.0)), 4),
        "frac_ge_05": round(float(np.mean(vals >= 0.50)), 6),
        "frac_ge_025": round(float(np.mean(vals >= 0.25)), 6),
        "roc_auc": None,
        "pr_auc": None,
    }
    n_pos = int(y_m.sum())
    n_neg = int((~y_m).sum())
    if n_pos >= 25 and n_neg >= 25:
        out["roc_auc"] = round(float(roc_auc(y_m.astype(np.int32), vals)), 4)
        out["pr_auc"] = round(float(average_precision(y_m.astype(np.int32), vals)), 4)
    return out


def _h5b3_summary_dict(r: Any) -> dict[str, float]:
    return {
        "h5b3_score": round(float(r.h5b3_score), 5),
        "base_h5b2_score": round(float(r.base_h5b2_score), 5),
        "lateral_stationarity_score": round(float(r.lateral_stationarity_score), 4),
        "normal_unimodality_score": round(float(r.normal_unimodality_score), 4),
        "blister_dome_penalty": round(float(r.blister_dome_penalty), 4),
        "fold_halo_penalty": round(float(r.fold_halo_penalty), 4),
        "subsurface_fiber_weave_score": round(float(r.subsurface_fiber_weave_score), 4),
        "normal_fwhm_vx": round(float(r.normal_fwhm_vx), 3),
        "peak_nu_um": round(float(r.diagnostics.get("peak_nu_um", 0.0)), 2),
        "cavity_hot": round(float(r.diagnostics.get("cavity_hot", 0.0)), 4),
        "runtime_sec": round(float(r.runtime_sec), 3),
    }


def _select_gt_windows_adaptive(
    points: np.ndarray,
    ok: np.ndarray,
    ink: np.ndarray,
    area: np.ndarray,
    all_cubes: Sequence[tuple[int, int, int]],
    stage0_cubes: Sequence[tuple[int, int, int]],
    *,
    rows_slice: tuple[int, int],
    cols_slice: tuple[int, int],
    side: int,
    n_pos: int,
    n_neg: int,
    max_extra_cubes: int,
) -> dict[str, Any]:
    """Select `n_pos + n_neg` covered GT windows, relaxing size/coverage cleanly only if needed."""
    attempts = [
        (448, 576, 0.95, max_extra_cubes),
        (384, 512, 0.95, max_extra_cubes + 2),
        (320, 448, 0.90, max_extra_cubes + 4),
    ]
    best_res: dict[str, Any] | None = None
    for wh, ww, min_cov, max_ex in attempts:
        res = select_covered_gt_calibration_windows(
            points,
            ok,
            ink,
            area,
            all_cubes,
            rows_slice=rows_slice,
            cols_slice=cols_slice,
            preferred_cubes=stage0_cubes,
            side=side,
            win_h=wh,
            win_w=ww,
            n_pos=n_pos,
            n_neg=n_neg,
            min_pos_ink_px=250,
            min_coverage_frac=min_cov,
            max_extra_cubes=max_ex,
        )
        res["selected_win_hw"] = [wh, ww]
        res["selected_min_cov"] = min_cov
        if best_res is None or (res["n_pos_selected"] + res["n_neg_selected"]) > (
            best_res["n_pos_selected"] + best_res["n_neg_selected"]
        ):
            best_res = res
        if res["n_pos_selected"] >= n_pos and res["n_neg_selected"] >= n_neg:
            return res
    assert best_res is not None
    return best_res


def _upload_wave7_outputs_to_private_hf(repo_id: str, out_dir: Path) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    upload_files = sorted(
        list(out_dir.glob("p4_wave7_calibration_summary.json"))
        + list(out_dir.glob("p4_wave7_colab_pytest.txt"))
        + list(out_dir.glob("wave7_gt_*.png"))
        + list(out_dir.glob("wave7_gt_*_arrays.npz"))
    )
    for fp in upload_files:
        path_in_repo = f"phase4_wave7/{fp.name}"
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Phase 4 Wave-7A GT calibration artifact: {fp.name}",
        )
    print(f"[w7a] Uploaded {len(upload_files)} artifacts -> private {repo_id}/phase4_wave7/", flush=True)


def run_wave7a_calibration(
    *,
    reader_v3_ckpt: Path,
    backbone_ckpt: Path,
    t3_2_ckpt: Path,
    t3_2b_ckpt: Path,
    canvas_pad_mode: str = "none",
    max_stage0_cubes: int = 16,
    n_pos_per_scroll: int = 3,
    n_neg_per_scroll: int = 3,
    max_extra_cubes_per_scroll: int = 6,
    out_dir: Path,
    upload_hf_repo: str | None = None,
) -> dict[str, Any]:
    from colab_eval_phase2 import _load_villa_reader

    t_all = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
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

    scrolls = ("PHerc1447", "PHerc0841")
    cube_cache: dict[str, list[dict[str, Any]]] = {}
    stage0_cube_set: dict[str, set[tuple[int, int, int]]] = {}
    gt_plans: dict[str, dict[str, Any]] = {}
    strip_gt: dict[str, Any] = {}
    atlas_times: dict[str, float] = {}
    layers = np.arange(-8, 9)

    # -------------------------------------------------------------------------
    # STEP 1: Plan deduplicated Stage-0 + GT-Window cubes & run `atlas-mini-h` ONCE
    # -------------------------------------------------------------------------
    for scroll_name in scrolls:
        strip = strips[scroll_name]
        full = incrop_bench.load_strip(data_dir, strip)
        points, raw_normal, ok, ink, area = full["points"], full["normal"], full["ok"], full["ink"], full["area"]
        vol = open_volume(str(data_dir / strip["folder"] / "ct.zarr"), 0)
        all_cubes = [tuple(int(v) for v in c) for c in strip["cubes"]]
        if len(all_cubes) > max_stage0_cubes:
            idxs = np.linspace(0, len(all_cubes) - 1, num=max_stage0_cubes, dtype=int)
            stage0_cubes = [all_cubes[int(i)] for i in idxs]
        else:
            stage0_cubes = list(all_cubes)
        stage0_cube_set[scroll_name] = set(stage0_cubes)

        (r0, r1), (c0, c1) = strip["rows"], strip["cols"]
        plan = _select_gt_windows_adaptive(
            points,
            ok,
            ink,
            area,
            all_cubes,
            stage0_cubes,
            rows_slice=(int(r0), int(r1)),
            cols_slice=(int(c0), int(c1)),
            side=int(tool.SIDE),
            n_pos=int(n_pos_per_scroll),
            n_neg=int(n_neg_per_scroll),
            max_extra_cubes=int(max_extra_cubes_per_scroll),
        )
        gt_plans[scroll_name] = plan

        # Deduplicated cube union for this scroll (preserving stage0 order first)
        unique_cubes: list[tuple[int, int, int]] = list(stage0_cubes)
        seen = set(stage0_cubes)
        for c in plan["required_cubes"]:
            ct = (int(c[0]), int(c[1]), int(c[2]))
            if ct not in seen:
                unique_cubes.append(ct)
                seen.add(ct)

        print(
            f"[w7a] {scroll_name}: stage0={len(stage0_cubes)}, gt_windows={plan['n_pos_selected']}pos+{plan['n_neg_selected']}neg "
            f"(hw={plan['selected_win_hw']}), extra_cubes={len(unique_cubes) - len(stage0_cubes)}, total_unique={len(unique_cubes)}",
            flush=True,
        )

        est_c = tool.estimate_centre(surface_model, lambda o: tool.read_cube(vol, o), stage0_cubes[: min(8, len(stage0_cubes))])
        centre = est_c["centre_yx"] if isinstance(est_c, dict) else est_c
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
        for origin in unique_cubes:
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
                    "is_stage0": origin in stage0_cube_set[scroll_name],
                    "raw_u8": raw,
                    "anchors": compute_scroll_anchors(raw, voxel_size_um=float(strip["voxel_um"])),
                    "points_np": pts_k.detach().float().cpu().numpy(),
                    "normals_np": nrm_k.detach().float().cpu().numpy(),
                    "mask_np": msk_k.detach().float().cpu().numpy().astype(bool),
                    "stacks_u8": stacks_u8,
                    "band_3d": None if band_3d is None else band_3d.astype(np.float16, copy=False),
                    "normal_3d": None if normal_3d is None else normal_3d.astype(np.float16, copy=False),
                }
            )
            del ct, axis, to_centre, surf_out, sheets, pts_k, nrm_k, msk_k
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if device.type == "cuda":
            torch.cuda.synchronize()
        atlas_times[scroll_name] = time.perf_counter() - t0
        cube_cache[scroll_name] = entries
        print(
            f"[w7a] Extracted {len(entries)} unique cubes for {scroll_name} "
            f"(atlas+split={atlas_times[scroll_name] / max(len(entries), 1):.2f}s/c)",
            flush=True,
        )

    surface_model.cpu()
    del surface_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print(f"[w7a] Step 1 freed GPU: alloc={torch.cuda.memory_allocated(device)/1e9:.2f}GB", flush=True)

    # Precompute Stage-0 3D scoring caches (strictly on the exact 16 Stage-0 cubes per scroll!)
    score_cache: dict[str, list[dict[str, Any]]] = {}
    for scroll_name, entries in cube_cache.items():
        points, normal, ok, ink, area, _strip = strip_gt[scroll_name]
        s_list: list[dict[str, Any]] = []
        for ent in entries:
            if not ent["is_stage0"]:
                s_list.append({})
                continue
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
                    r0_i, r1_i = int(rs.min()), int(rs.max()) + 1
                    c0_i, c1_i = int(cs.min()), int(cs.max()) + 1
                    step_g = max(1, max(r1_i - r0_i, c1_i - c0_i) // 160)
                    sub_pts = points[r0_i:r1_i:step_g, c0_i:c1_i:step_g] - np.array([oz, oy, ox], dtype=np.float32)
                    sub_in = in_cube[r0_i:r1_i:step_g, c0_i:c1_i:step_g]
                    sub_ink = sub_in & ink[r0_i:r1_i:step_g, c0_i:c1_i:step_g]
                    sub_bg = sub_in & (~ink[r0_i:r1_i:step_g, c0_i:c1_i:step_g])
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

    # -------------------------------------------------------------------------
    # STEP 2: Shared-Teacher `CompassRoPE` (`T3-2` + `T3-2b`) ONCE across unique cubes
    # -------------------------------------------------------------------------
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
    adp_tile_batch = 4 if (0.0 < total_gib < 12.0) else (8 if (0.0 < total_gib < 30.0) else 12)
    rv3_batch = 6 if (0.0 < total_gib < 12.0) else (8 if (0.0 < total_gib < 18.0) else 16)
    use_bf16_teacher = bool(device.type == "cuda" and 0.0 < total_gib < 14.0 and torch.cuda.is_bf16_supported())
    if use_bf16_teacher:
        teacher_encoder.to(dtype=torch.bfloat16)
        for m_sub in teacher_encoder.modules():
            if hasattr(m_sub, "periods") and isinstance(m_sub.periods, torch.Tensor):
                m_sub.periods.data = m_sub.periods.data.float()
        torch.cuda.empty_cache()

    def _extract_teacher_safe(enc: torch.nn.Module, vol_b1dhw: torch.Tensor, amp_dt: torch.dtype) -> dict[str, torch.Tensor]:
        if use_bf16_teacher:
            return extract_teacher_pyramid(enc, vol_b1dhw.to(dtype=torch.bfloat16), torch.bfloat16)
        return extract_teacher_pyramid(enc, vol_b1dhw, amp_dt)

    t32_probs: dict[str, list[list[np.ndarray]]] = {}
    t32b_probs: dict[str, list[list[np.ndarray]]] = {}
    adp_shared_s_per_cube: dict[str, float] = {}
    for scroll_name, entries in cube_cache.items():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_t32: list[list[np.ndarray]] = []
        s_t32b: list[list[np.ndarray]] = []
        for c_idx, ent in enumerate(entries):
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
                extract_teacher_fn=_extract_teacher_safe,
                patch_xy=128,
                overlap=0.5,
                tile_batch=adp_tile_batch,
                min_valid_frac=0.0,
                return_timings=False,
            )
            s_t32.append(res_dict["t3_2_so2"])
            s_t32b.append(res_dict["t3_2b_fast"])
            if device.type == "cuda" and 0.0 < total_gib < 14.0:
                torch.cuda.empty_cache()
            if (c_idx + 1) % 4 == 0 or (c_idx + 1) == len(entries):
                print(
                    f"  [w7a-step2] {scroll_name}: {c_idx + 1}/{len(entries)} cubes "
                    f"({(time.perf_counter() - t0) / (c_idx + 1):.2f}s/c)",
                    flush=True,
                )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t32_probs[scroll_name] = s_t32
        t32b_probs[scroll_name] = s_t32b
        adp_shared_s_per_cube[scroll_name] = (time.perf_counter() - t0) / max(len(entries), 1)
        print(f"[w7a] Shared-teacher (T3-2 + T3-2b) on {scroll_name}: {adp_shared_s_per_cube[scroll_name]:.2f} s/c", flush=True)

    adp_t32.cpu()
    adp_t32b.cpu()
    teacher_encoder.cpu()
    del adp_t32, adp_t32b, teacher_encoder, sk_sampler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STEP 3: Batched `reader-v3` (`canvas_pad_mode="none"`) ONCE across unique cubes
    # -------------------------------------------------------------------------
    cm_rv3 = _load_villa_reader(reader_v3_ckpt, device)
    rv3_probs: dict[str, list[list[np.ndarray]]] = {}
    rv3_s_per_cube: dict[str, float] = {}
    for scroll_name, entries in cube_cache.items():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p_all: list[list[np.ndarray]] = []
        for c_idx, ent in enumerate(entries):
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
            if (c_idx + 1) % 4 == 0 or (c_idx + 1) == len(entries):
                print(
                    f"  [w7a-step3] {scroll_name}: {c_idx + 1}/{len(entries)} cubes "
                    f"({(time.perf_counter() - t0) / (c_idx + 1):.2f}s/c)",
                    flush=True,
                )
        if device.type == "cuda":
            torch.cuda.synchronize()
        rv3_probs[scroll_name] = p_all
        rv3_s_per_cube[scroll_name] = (time.perf_counter() - t0) / max(len(entries), 1)
        print(f"[w7a] reader_v3[{canvas_pad_mode}] on {scroll_name}: {rv3_s_per_cube[scroll_name]:.2f} s/c", flush=True)

    cm_rv3.model.cpu()
    del cm_rv3
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STEP 4: Fuse, Splat (`t4_soft50_air88`), Score Part A (32-cube Gate) & Part B (12 GT Windows)
    # -------------------------------------------------------------------------
    fusion_mod = build_wave3_fusion_v2(collab_blend_weight=0.20)
    soft50 = WAVE3B_SPLAT_PRESETS["t4_soft50_air88"]

    part_a_metrics: dict[str, dict[str, dict[str, Any]]] = {v: {} for v in WAVE7A_VARIANTS}
    part_a_h5b2_sheets: dict[str, dict[str, list[list[np.ndarray]]]] = {v: {} for v in WAVE7A_VARIANTS}
    t6c_soft_overhead_s: dict[str, float] = {}

    part_b_windows: list[dict[str, Any]] = []
    # Pooled pixelwise accumulators across all 6 real positive-ink windows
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

    for scroll_name in scrolls:
        entries = cube_cache[scroll_name]
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        vox_um = float(strip["voxel_um"])
        atlas_spc = atlas_times[scroll_name] / max(len(entries), 1)
        rv3_spc = rv3_s_per_cube[scroll_name]
        adp_spc = adp_shared_s_per_cube[scroll_name]

        # SparseRibbonVolumes for Part B (fed from deduplicated Stage-I cube predictions!)
        ct_vol = SparseRibbonVolume(brick_size=128, store_dtype=np.uint8)
        p3d_vols: dict[str, SparseRibbonVolume] = {
            k: SparseRibbonVolume(brick_size=128, store_dtype=np.float16)
            for k in ("fusion3", "hard", "soft", "disagree")
        }

        stage0_vols: dict[str, list[np.ndarray]] = {v: [] for v in WAVE7A_VARIANTS}
        stage0_sheets: dict[str, list[list[np.ndarray]]] = {v: [] for v in WAVE7A_VARIANTS}
        stage0_entries_idx: list[int] = []

        prep_times: list[float] = []
        apply_times: dict[str, list[float]] = {v: [] for v in WAVE7A_VARIANTS}
        soft_times: list[float] = []

        for c_i, ent in enumerate(entries):
            org = ent["origin"]
            is_s0 = bool(ent["is_stage0"])
            p_rv3 = rv3_probs[scroll_name][c_i]
            p_t32 = t32_probs[scroll_name][c_i]
            p_t32b = t32b_probs[scroll_name][c_i]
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

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_s0 = time.perf_counter()
            t6c_soft_out = apply_soft_epistemic_cube_sheets(
                p_rv3, p_t32, p_t32b, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                family_weights=WAVE7_RV3LEAD_WEIGHTS,
                vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                voxel_um=vox_um, use_tear_rim=True, device=device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            soft_times.append(time.perf_counter() - t_s0)
            t6c_soft = t6c_soft_out["consensus_2d"]
            t6c_dis = t6c_soft_out["disagreement_2d"]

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

            # Splat the 3 shared channels + disagreement once and deposit into SparseRibbonVolumes
            splatted: dict[str, np.ndarray] = {}
            for key_v, p_list in (
                ("fusion_v2_b20_3reader", f3),
                ("h6c3_hard_rv3lead", t6c_hard),
                ("h6c3_softfloor_rv3lead", t6c_soft),
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_a0 = time.perf_counter()
                vol_3d = splat_prepared_soft50_air88(
                    prep, gate_3d, p_list, ent["points_np"], ent["normals_np"], ent["mask_np"],
                    tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                apply_times[key_v].append(time.perf_counter() - t_a0)
                splatted[key_v] = vol_3d

            dis_vol_3d = splat_prepared_soft50_air88(
                prep, gate_3d, t6c_dis, ent["points_np"], ent["normals_np"], ent["mask_np"],
                tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device,
            )

            ct_vol.write_subvolume(org, ent["raw_u8"])
            p3d_vols["fusion3"].add_crop(org, splatted["fusion_v2_b20_3reader"])
            p3d_vols["hard"].add_crop(org, splatted["h6c3_hard_rv3lead"])
            p3d_vols["soft"].add_crop(org, splatted["h6c3_softfloor_rv3lead"])
            p3d_vols["disagree"].add_crop(org, dis_vol_3d)

            if is_s0:
                stage0_entries_idx.append(c_i)
                f2, _ = apply_fusion_v2_cube_sheets(
                    fusion_mod, p_rv3, p_t32, ent["stacks_u8"], ent["mask_np"], ent["points_np"], ent["anchors"],
                    vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE), use_tear_rim=True, device=device,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_a0 = time.perf_counter()
                vol_f2 = splat_prepared_soft50_air88(
                    prep, gate_3d, f2, ent["points_np"], ent["normals_np"], ent["mask_np"],
                    tool.SIDE, alpha_t4=float(soft50["alpha_t4"]), device=device,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                apply_times["fusion_v2_b20_2reader"].append(time.perf_counter() - t_a0)

                stage0_vols["fusion_v2_b20_2reader"].append(vol_f2)
                stage0_sheets["fusion_v2_b20_2reader"].append(f2)
                stage0_vols["fusion_v2_b20_3reader"].append(splatted["fusion_v2_b20_3reader"])
                stage0_sheets["fusion_v2_b20_3reader"].append(f3)
                stage0_vols["h6c3_hard_rv3lead"].append(splatted["h6c3_hard_rv3lead"])
                stage0_sheets["h6c3_hard_rv3lead"].append(t6c_hard)
                stage0_vols["h6c3_softfloor_rv3lead"].append(splatted["h6c3_softfloor_rv3lead"])
                stage0_sheets["h6c3_softfloor_rv3lead"].append(t6c_soft)

            del prep, gate_3d, splatted, dis_vol_3d
            ent["band_3d"] = None
            ent["normal_3d"] = None
            if device.type == "cuda" and 0.0 < total_gib < 14.0:
                torch.cuda.empty_cache()
            if (c_i + 1) % 4 == 0 or (c_i + 1) == len(entries):
                print(f"  [w7a-step4] {scroll_name}: splatted {c_i + 1}/{len(entries)} cubes", flush=True)

        mean_prep = float(np.mean(prep_times)) if prep_times else 0.0
        mean_soft = float(np.mean(soft_times)) if soft_times else 0.0
        t6c_soft_overhead_s[scroll_name] = round(mean_soft, 4)

        # Score Part A on exact Stage-0 cubes for this scroll
        s0_scores_cache = [score_cache[scroll_name][i] for i in stage0_entries_idx]
        for v_name in WAVE7A_VARIANTS:
            part_a_h5b2_sheets[v_name][scroll_name] = stage0_sheets[v_name]
            extra_c = mean_soft if v_name.startswith("h6c3_") else 0.03
            spc = atlas_spc + rv3_spc + adp_spc + mean_prep + float(np.mean(apply_times[v_name])) + extra_c

            gt_scores, gt_labels = [], []
            unsup_se, unsup_air = [], []
            ab_recto, ab_nbr, ab_air, ab_adap = [], [], [], []
            for sc, pred_3d in zip(s0_scores_cache, stage0_vols[v_name]):
                se, ua = score_unsup_from_cache(pred_3d[::4, ::4, ::4], sc["unsup"])
                unsup_se.append(se)
                unsup_air.append(ua)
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
                        ab_adap.append(float(adap_a))

            auc_3d = float(roc_auc(np.concatenate(gt_labels).astype(np.int32), np.concatenate(gt_scores))) if gt_scores else 0.5
            m_out = {
                "cubes_evaluated": len(stage0_entries_idx),
                "auc_3d_bandmax4": round(auc_3d, 4),
                "sec_per_cube": round(float(spc), 2),
                "elai_recto_auc": round(float(np.mean(ab_recto)), 4) if ab_recto else None,
                "elai_nbr_bleed": round(float(np.mean(ab_nbr)), 4) if ab_nbr else None,
                "elai_air_spill": round(float(np.mean(ab_air)), 4) if ab_air else None,
                "elai_adaptive_air_spill": round(float(np.mean(ab_adap)), 4) if ab_adap else None,
                "hessian_sheet_energy": round(float(np.mean(unsup_se)), 4) if unsup_se else None,
                "hessian_air_spill": round(float(np.mean(unsup_air)), 4) if unsup_air else None,
            }
            part_a_metrics[v_name][scroll_name] = m_out
            print(
                f"[w7a-partA] {v_name:24s} | {scroll_name:9s} | 3D-AUC={auc_3d:.4f} | "
                f"nbr={m_out['elai_nbr_bleed']} | adapAir={m_out['elai_adaptive_air_spill']} | "
                f"H={m_out['hessian_sheet_energy']} | {spc:.2f}s/c",
                flush=True,
            )

        # Free Part A 3D lists before Part B read-only SparseRibbonVolume sampling
        del stage0_vols
        gc.collect()

        # Freeze SparseRibbonVolumes & snapshot SHA-256 hashes (hard read-only Stage-II contract!)
        ct_vol.freeze()
        sha_before: dict[str, str] = {}
        for k_v, vol_s in p3d_vols.items():
            vol_s.freeze()
            sha_before[k_v] = vol_s.bytes_sha256()

        # Part B: Evaluate each selected real-GT window on frozen read-only volumes
        pos_idx_c = 0
        neg_idx_c = 0
        for w_rec in gt_plans[scroll_name]["windows"]:
            gt_label = str(w_rec["label"])
            if gt_label == "pos_ink":
                wid = f"{scroll_name}_pos_{pos_idx_c}"
                pos_idx_c += 1
            else:
                wid = f"{scroll_name}_neg_{neg_idx_c}"
                neg_idx_c += 1

            wr0, wr1 = int(w_rec["rows"][0]), int(w_rec["rows"][1])
            wc0, wc1 = int(w_rec["cols"][0]), int(w_rec["cols"][1])
            pts_w = np.asarray(points[wr0:wr1, wc0:wc1], dtype=np.float32)
            nrm_w = np.asarray(normal[wr0:wr1, wc0:wc1], dtype=np.float32)
            ok_w = np.asarray(ok[wr0:wr1, wc0:wc1], dtype=bool)
            ink_w = np.asarray(ink[wr0:wr1, wc0:wc1], dtype=bool) & ok_w
            area_w = np.asarray(area[wr0:wr1, wc0:wc1], dtype=bool) & ok_w
            hz, ws = ok_w.shape

            kappa_w = compute_surface_curvature_inv_mm(pts_w, nrm_w, voxel_um=vox_um)

            # Read-only 49-layer 0.5 vx normal stack sampling
            d_n = int(nu_dense.size)
            ct_stack_49 = np.empty((d_n, hz, ws), dtype=np.float32)
            p_stacks_49: dict[str, np.ndarray] = {k_v: np.empty((d_n, hz, ws), dtype=np.float32) for k_v in p3d_vols}
            for i_nu, off in enumerate(nu_dense):
                pts_nu = pts_w + float(off) * nrm_w
                ct_stack_49[i_nu] = ct_vol.sample_points_trilinear(pts_nu, fill_value=0.0)
                for k_v, vol_s in p3d_vols.items():
                    p_stacks_49[k_v][i_nu] = vol_s.sample_points_trilinear(pts_nu, fill_value=0.0)

            sha_after = {k_v: vol_s.bytes_sha256() for k_v, vol_s in p3d_vols.items()}
            all_sha_ok = all(sha_after[k_v] == sha_before[k_v] for k_v in sha_before)
            if not all_sha_ok:
                raise RuntimeError(f"CRITICAL: Stage-II read-only SHA-256 mismatch on {wid}!")

            # Strictly CT-only bilateral epidermis & mid-lamina tracker (ZERO ink args!)
            bilat = track_bilateral_ct_epidermis_and_midplane(
                ct_stack_49,
                nu_offsets_vx=nu_dense,
                voxel_um=vox_um,
                d_max_vx=3.5,
                d_neighbor_min_vx=3.5,
                method="H6A-3",
            )
            delta_in = bilat["delta_nu_inner"]
            delta_mid = bilat["delta_nu_mid"]
            delta_out = bilat["delta_nu_outer"]
            zeros_delta = np.zeros_like(delta_mid, dtype=np.float32)

            # Sample aligned 17-slice [-8, +8] vx stacks & 0.5 vx thin-shells at delta_mid
            ct_mid_2d, ct_aligned_17 = sample_deblurred_p3d_epidermis(
                ct_stack_49, delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            fus3_thin_mid, fus3_aligned_17 = sample_deblurred_p3d_epidermis(
                p_stacks_49["fusion3"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            hard_thin_mid, hard_aligned_17 = sample_deblurred_p3d_epidermis(
                p_stacks_49["hard"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            soft_thin_mid, soft_aligned_17 = sample_deblurred_p3d_epidermis(
                p_stacks_49["soft"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            dis_thin_mid, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["disagree"], delta_mid, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )

            # Sampling-plane comparison: +-2 vx band-max @ GT, 0.5 vx thin @ GT / inner / outer / bilat_max
            band2_mask = np.abs(nu_dense) <= 2.01
            fus3_bandmax = np.max(p_stacks_49["fusion3"][band2_mask], axis=0).astype(np.float32)
            soft_bandmax = np.max(p_stacks_49["soft"][band2_mask], axis=0).astype(np.float32)

            fus3_thin_gt, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["fusion3"], zeros_delta, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            fus3_thin_in, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["fusion3"], delta_in, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            fus3_thin_out, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["fusion3"], delta_out, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            fus3_thin_bmax = np.maximum.reduce([fus3_thin_in, fus3_thin_mid, fus3_thin_out])

            soft_thin_gt, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["soft"], zeros_delta, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            soft_thin_in, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["soft"], delta_in, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            soft_thin_out, _ = sample_deblurred_p3d_epidermis(
                p_stacks_49["soft"], delta_out, nu_offsets_vx=nu_dense, half_shell_vx=0.5, rel_offsets_vx=rel_17
            )
            soft_thin_bmax = np.maximum.reduce([soft_thin_in, soft_thin_mid, soft_thin_out])

            valid_2d = ok_w & (ct_mid_2d > 2.0)
            if int(valid_2d.sum()) < 256:
                valid_2d = ok_w
            eval_pix_mask = area_w & valid_2d

            # Pixelwise metrics for all planes & fusion modes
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

            # Empirical normal profile on real GT ink pixels (relative to GT nu=0 AND relative to delta_mid)
            emp_prof_summary: dict[str, Any] = {}
            pos_pix = ink_w & eval_pix_mask
            bg_pix = (~ink_w) & eval_pix_mask
            if int(pos_pix.sum()) >= 50 and int(bg_pix.sum()) >= 50:
                pooled_pix_y.append(ink_w[eval_pix_mask].astype(np.uint8))
                for k_p, m_p in plane_maps.items():
                    pooled_pix_preds[k_p].append(m_p[eval_pix_mask].astype(np.float32))

                prof_gt_soft = np.mean(p_stacks_49["soft"][:, pos_pix], axis=1) - np.mean(p_stacks_49["soft"][:, bg_pix], axis=1)
                prof_gt_fus3 = np.mean(p_stacks_49["fusion3"][:, pos_pix], axis=1) - np.mean(p_stacks_49["fusion3"][:, bg_pix], axis=1)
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
                }

            # Window-level H5B-2, Stock H5B-3, and Calibrated H5B-3cal
            h5b2_f3_bm = float(score_greek_column_hotspot(fus3_bandmax, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_f3_thin = float(score_greek_column_hotspot(fus3_thin_mid, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_hard_thin = float(score_greek_column_hotspot(hard_thin_mid, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)
            h5b2_soft_thin = float(score_greek_column_hotspot(soft_thin_mid, ct_mid_2d, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2").hotspot_score)

            r_stock_f3 = score_normal_stack_ink_physics(
                fus3_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17, sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, method="H6B-3"
            )
            r_stock_hard = score_normal_stack_ink_physics(
                hard_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17, sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, method="H6B-3"
            )
            r_stock_soft = score_normal_stack_ink_physics(
                soft_aligned_17, ct_aligned_17, nu_offsets_vx=rel_17, sheet_curvature_inv_mm=kappa_w, valid_mask=valid_2d, voxel_um=vox_um, method="H6B-3"
            )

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
                "gt_class": int(w_rec["gt_class"]),
                "voxel_um": round(vox_um, 3),
                "shape_hw": [int(hz), int(ws)],
                "patch_height_mm": round(hz * vox_um / 1000.0, 3),
                "patch_width_mm": round(ws * vox_um / 1000.0, 3),
                "n_intersecting_cubes": len(w_rec["cubes"]),
                "gt_ink_px": int(ink_w.sum()),
                "gt_ink_frac": round(float(ink_w.sum()) / max(float(ok_w.sum()), 1.0), 5),
                "area_frac": round(float(area_w.mean()), 4),
                "coverage_frac": float(w_rec["coverage_frac"]),
                "p3d_bytes_mutated": 0,
                "all_p3d_sha256_preserved": True,
                "sheet_curvature_p95_inv_mm": round(float(np.percentile(kappa_w[valid_2d], 95.0)), 4),
                "t6a_mean_lamina_thickness_vx": bilat["diagnostics"]["mean_thickness_vx"],
                "t6a_p95_lamina_thickness_vx": bilat["diagnostics"]["p95_thickness_vx"],
                "t6a_delta_mid_std_vx": bilat["diagnostics"]["delta_mid_std_vx"],
                "t6a_mean_epidermis_confidence": bilat["diagnostics"]["mean_epidermis_confidence"],
                "h5b2_fusion3_bandmax": round(h5b2_f3_bm, 5),
                "h5b2_fusion3_thin": round(h5b2_f3_thin, 5),
                "h5b2_h6c3_hard_thin": round(h5b2_hard_thin, 5),
                "h5b2_h6c3_soft_thin": round(h5b2_soft_thin, 5),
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

            # Render 8-panel GT plate + save compact calibration arrays
            z_mid = hz // 2
            out_png = out_dir / f"wave7_gt_{wid}.png"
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
                p_soft_bscan=p_stacks_49["soft"][:, z_mid, :],
                nu_dense=nu_dense,
                delta_in_row=delta_in[z_mid],
                delta_mid_row=delta_mid[z_mid],
                delta_out_row=delta_out[z_mid],
                meta=win_meta,
                out_png=out_png,
            )
            np.savez_compressed(
                out_dir / f"wave7_gt_{wid}_arrays.npz",
                ct_mid_2d=ct_mid_2d.astype(np.float16),
                gt_ink_2d=ink_w.astype(np.uint8),
                gt_area_2d=area_w.astype(np.uint8),
                fus3_bandmax=fus3_bandmax.astype(np.float16),
                fus3_thin_mid=fus3_thin_mid.astype(np.float16),
                hard_thin_mid=hard_thin_mid.astype(np.float16),
                soft_thin_mid=soft_thin_mid.astype(np.float16),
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
                f"[w7a-partB] {wid:16s} ({gt_label:9s}) | inkPx={win_meta['gt_ink_px']:5d} | "
                f"pixAUC(softMid)={pixel_metrics['h6c3_soft_thin_mid']['roc_auc']} "
                f"(fus3Mid={pixel_metrics['fusion3_thin_mid']['roc_auc']}, fus3BM={pixel_metrics['fusion3_bandmax2_gt']['roc_auc']}) | "
                f"H5B-3(soft): stock={r_stock_soft.h5b3_score:.4f} -> cal={r_cal_soft.h5b3_score:.4f} "
                f"(blis {r_stock_soft.blister_dome_penalty:.2f}->{r_cal_soft.blister_dome_penalty:.2f}, "
                f"fold {r_stock_soft.fold_halo_penalty:.2f}->{r_cal_soft.fold_halo_penalty:.2f})",
                flush=True,
            )

        del ct_vol, p3d_vols
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STEP 5: Part A Real-Scroll H5B-2 Sheet Validation (exact Wave-6 Stage 0 protocol)
    # -------------------------------------------------------------------------
    part_a_h5b2: dict[str, dict[str, Any]] = {}
    for v_name in WAVE7A_VARIANTS:
        all_scores: list[float] = []
        all_labels: list[int] = []
        per_scroll: dict[str, dict[str, Any]] = {}
        for scroll_name in scrolls:
            entries = [e for e in cube_cache[scroll_name] if e["is_stage0"]]
            points, normal, ok, ink, area, strip = strip_gt[scroll_name]
            vox_um = float(strip["voxel_um"])
            pos_s: list[float] = []
            neg_s: list[float] = []
            neg_p99: list[float] = []
            for c_i, ent in enumerate(entries):
                gt_ink_3d, gt_area_3d = _build_cube_gt_masks(points, normal, ok, ink, area, ent["origin"], tool.SIDE)
                p_list = part_a_h5b2_sheets[v_name][scroll_name][c_i]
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
                    hs = score_greek_column_hotspot(p_list[k], mid_ct, msk, voxel_um=vox_um, mode="probe", method="H5B-2")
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
        part_a_h5b2[v_name] = {"overall_auroc": ov_auc, "n_total_sheets": len(all_labels), "per_scroll": per_scroll}
        print(f"[w7a-partA] H5B-2 sheets {v_name:24s}: overall_auroc={ov_auc}", flush=True)

    # -------------------------------------------------------------------------
    # STEP 6: Part B Aggregate Metrics (Window ROC-AUC, Pooled Pixelwise & Empirical PSF)
    # -------------------------------------------------------------------------
    win_labels = np.array([int(w["gt_class"]) for w in part_b_windows], dtype=np.int32)
    has_both_classes = bool(np.any(win_labels == 1) and np.any(win_labels == 0))

    def _win_scorer_stats(name: str, getter: Any) -> dict[str, Any]:
        vals = np.array([float(getter(w)) for w in part_b_windows], dtype=np.float32)
        pos_v = vals[win_labels == 1]
        neg_v = vals[win_labels == 0]
        return {
            "window_roc_auc": round(float(roc_auc(win_labels, vals)), 4) if has_both_classes else None,
            "pos_mean": round(float(np.mean(pos_v)), 5) if pos_v.size else None,
            "pos_min": round(float(np.min(pos_v)), 5) if pos_v.size else None,
            "pos_max": round(float(np.max(pos_v)), 5) if pos_v.size else None,
            "neg_mean": round(float(np.mean(neg_v)), 5) if neg_v.size else None,
            "neg_max": round(float(np.max(neg_v)), 5) if neg_v.size else None,
            "mean_ratio": round(float(np.mean(pos_v)) / max(float(np.mean(neg_v)), 1e-6), 2) if (pos_v.size and neg_v.size) else None,
        }

    window_level_roc = {
        "h5b2_fusion3_bandmax": _win_scorer_stats("h5b2_fusion3_bandmax", lambda w: w["h5b2_fusion3_bandmax"]),
        "h5b2_fusion3_thin": _win_scorer_stats("h5b2_fusion3_thin", lambda w: w["h5b2_fusion3_thin"]),
        "h5b2_h6c3_hard_thin": _win_scorer_stats("h5b2_h6c3_hard_thin", lambda w: w["h5b2_h6c3_hard_thin"]),
        "h5b2_h6c3_soft_thin": _win_scorer_stats("h5b2_h6c3_soft_thin", lambda w: w["h5b2_h6c3_soft_thin"]),
        "h5b3_stock_fusion3": _win_scorer_stats("h5b3_stock_fusion3", lambda w: w["h5b3_stock_fusion3"]["h5b3_score"]),
        "h5b3_stock_hard": _win_scorer_stats("h5b3_stock_hard", lambda w: w["h5b3_stock_hard"]["h5b3_score"]),
        "h5b3_stock_soft": _win_scorer_stats("h5b3_stock_soft", lambda w: w["h5b3_stock_soft"]["h5b3_score"]),
        "h5b3_cal_fusion3": _win_scorer_stats("h5b3_cal_fusion3", lambda w: w["h5b3_cal_fusion3"]["h5b3_score"]),
        "h5b3_cal_hard": _win_scorer_stats("h5b3_cal_hard", lambda w: w["h5b3_cal_hard"]["h5b3_score"]),
        "h5b3_cal_soft": _win_scorer_stats("h5b3_cal_soft", lambda w: w["h5b3_cal_soft"]["h5b3_score"]),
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
    mean_vox = float(np.mean([float(strip_gt[s][5]["voxel_um"]) for s in scrolls]))
    if pooled_emp_gt_profs_soft:
        pooled_psf["soft_rel_gt"] = _measure_profile_peak_and_fwhm(np.mean(pooled_emp_gt_profs_soft, axis=0), nu_dense, mean_vox)
        pooled_psf["fus3_rel_gt"] = _measure_profile_peak_and_fwhm(np.mean(pooled_emp_gt_profs_fus3, axis=0), nu_dense, mean_vox)
        pooled_psf["soft_rel_mid"] = _measure_profile_peak_and_fwhm(np.mean(pooled_emp_mid_profs_soft, axis=0), rel_17, mean_vox)
        pooled_psf["fus3_rel_mid"] = _measure_profile_peak_and_fwhm(np.mean(pooled_emp_mid_profs_fus3, axis=0), rel_17, mean_vox)

    # Coordinate-free summary JSON
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "canvas_pad_mode": str(canvas_pad_mode),
        "unique_cubes_processed": {s: len(cube_cache[s]) for s in scrolls},
        "stage0_cubes_per_scroll": {s: len([e for e in cube_cache[s] if e["is_stage0"]]) for s in scrolls},
        "t6c_soft_overhead_sec_per_cube": t6c_soft_overhead_s,
        "part_a_32cube_gate": {
            "variants_t4_soft50_air88": part_a_metrics,
            "h5b2_real_scroll_validation": part_a_h5b2,
        },
        "part_b_12window_gt_calibration": {
            "n_windows": len(part_b_windows),
            "n_pos": int(np.sum(win_labels == 1)),
            "n_neg": int(np.sum(win_labels == 0)),
            "all_p3d_bytes_mutated_zero": all(int(w["p3d_bytes_mutated"]) == 0 for w in part_b_windows),
            "window_level_roc_auc": window_level_roc,
            "pooled_positive_pixelwise_plane_ablation": pooled_pixelwise,
            "pooled_empirical_real_ink_normal_psf": pooled_psf,
            "windows": part_b_windows,
        },
    }
    out_json = out_dir / "p4_wave7_calibration_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[w7a] COMPLETE in {summary['elapsed_sec']}s -> {out_json}", flush=True)
    print(f"[w7a] Window-level ROC-AUC summary: {json.dumps(window_level_roc, indent=2)}", flush=True)
    print(f"[w7a] Pooled empirical PSF: {json.dumps(pooled_psf, indent=2)}", flush=True)

    if upload_hf_repo:
        _upload_wave7_outputs_to_private_hf(str(upload_hf_repo), out_dir)

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--t3-2-ckpt", type=Path, required=True)
    parser.add_argument("--t3-2b-ckpt", type=Path, required=True)
    parser.add_argument("--canvas-pad-mode", type=str, default="none")
    parser.add_argument("--max-stage0-cubes", type=int, default=16)
    parser.add_argument("--n-pos-per-scroll", type=int, default=3)
    parser.add_argument("--n-neg-per-scroll", type=int, default=3)
    parser.add_argument("--max-extra-cubes-per-scroll", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--upload-hf-repo", type=str, default=None)
    args = parser.parse_args(argv)
    run_wave7a_calibration(
        reader_v3_ckpt=args.reader_v3,
        backbone_ckpt=args.backbone_ckpt,
        t3_2_ckpt=args.t3_2_ckpt,
        t3_2b_ckpt=args.t3_2b_ckpt,
        canvas_pad_mode=str(args.canvas_pad_mode),
        max_stage0_cubes=int(args.max_stage0_cubes),
        n_pos_per_scroll=int(args.n_pos_per_scroll),
        n_neg_per_scroll=int(args.n_neg_per_scroll),
        max_extra_cubes_per_scroll=int(args.max_extra_cubes_per_scroll),
        out_dir=args.out_dir,
        upload_hf_repo=args.upload_hf_repo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
