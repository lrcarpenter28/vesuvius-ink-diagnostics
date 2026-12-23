"""Unified Phase-2 Evaluator (Stage 2A Zero-Retrain Leaderboard + Stage 2B Wave 1 `P2-0..P2-2`).

Evaluates arbitrary `ScrollPrize/villa` ink checkpoints (both C=1 legacy `reader-v3` and C=2/3
Co-Scientist `EB-Dual` / `EB-Phys3` + `AntiBleedSurfaceLockLSEPool`) across:
  - Suite 1: Held-out `PHerc. 0841` (`0841_w00`, `0841_agA`, `0841_agB`) — ROC-AUC (mask & centreline),
    clDice_cv, Dice_cv, F0.5_cv, FA@80, `@OBCD` FOR/REV spread check, paired 512-px bootstrap 95% CI,
    and optional zero-retrain `Q4^FFT` `FiberAxisCanonicalizer` comparison.
  - Suite 2: Held-out `PHerc. 1447` (`1447_w058`, `1447_w060`) — zero-shot mask/centreline AUC & clDice.
  - Suite 4: `Elai`-style 3D Anti-Bleed & Unsupervised 3D Sheet Localization on real `PHerc0841` /
    `PHerc1447` 256^3 CT cubes (`recto_AUC`, `adjacent_bleed_ratio`, `air_gap_spill_ratio`,
    3D Hessian `sheet_energy_concentration`).
  - Suite 5: Track-A `incrop-3d-ink` (`atlas-mini-h-allowed`, 256^3 cubes, NO global mesh) on
    non-overlapping `PHerc1447` & `PHerc0841` cubes with proper `(D, H, W)` multi-channel handling!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

for cand in (Path("/content/p2/src"), Path(__file__).resolve().parent.parent / "src"):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from vesuvius_lab.coscientist_operators import ScrollAnchorStats, compute_scroll_anchors
from vesuvius_lab.crop3d_adapter import (
    align_slab_to_fiber_axis,
    backproject_slab_recto_3d,
    estimate_tangent_fiber_angle,
    unrotate_prediction_map,
)
from vesuvius_lab.phase2_metrics import (
    build_centerline_truth,
    evaluate_3d_antibleed,
    evaluate_unsupervised_3d_localization,
    roc_auc,
    score_heldout_2d_map,
    select_orientation_by_spread,
    skeletonize_2d,
    tile_bootstrap_auc_diff,
)


def _eval_surface(
    prob: np.ndarray,
    pos: np.ndarray,
    neg: np.ndarray,
    *,
    gt_skel: np.ndarray | None = None,
) -> dict[str, Any]:
    m = score_heldout_2d_map(prob, pos, neg, gt_skel=gt_skel)
    cl_pos, cl_blank = build_centerline_truth(pos, pos | neg, gt_skel=gt_skel)
    cl_ev = cl_pos | cl_blank
    auc_cl = roc_auc(cl_pos[cl_ev].astype(np.int32), prob[cl_ev]) if np.any(cl_pos) else float("nan")
    return {
        "roc_auc_mask": m["roc_auc"],
        "roc_auc_centreline": round(float(auc_cl), 5) if np.isfinite(auc_cl) else None,
        "pr_auc": m["pr_auc"],
        "fa_at_80": m["fa_at_80_recall"],
        "dice_cv": m["dice_cv"],
        "f05_cv": m["f05_cv"],
        "cldice_cv": m["cldice_cv"],
        "n_ink_pixels": m["n_ink_pixels"],
        "n_blank_pixels": m["n_blank_pixels"],
    }

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))
ANCHORED_MODES = frozenset(
    {"scroll_anchored", "eb_dual", "eb_phys3", "vm_eb_nc", "vm_eb_plane", "eb_pmln"}
)


def _load_villa_reader(ckpt_path: Path, device: torch.device):
    from vesuvius.ink_detection import config as C
    from vesuvius.ink_detection.inference.infer import configure_single_model

    # Tolerate external checkpoints (e.g., reader-v3/v4) with unknown stored loss terms at eval.
    if not getattr(C.InkConfig, "_p2_tolerant", False):
        orig = C.InkConfig.from_mapping.__func__

        def _tolerant(cls, mapping, *a, **k):
            try:
                return orig(cls, mapping, *a, **k)
            except ValueError as exc:
                if "loss term" not in str(exc):
                    raise
                return orig(cls, {kk: v for kk, v in mapping.items() if kk != "loss"}, *a, **k)

        C.InkConfig.from_mapping = classmethod(_tolerant)
        C.InkConfig._p2_tolerant = True

    cm = configure_single_model(Path(ckpt_path), amp_dtype="auto")
    cm.model.to(device).eval()
    return cm


def _center_window_17(stack_dhw: np.ndarray, depth: int = 17, reverse: bool = False) -> np.ndarray:
    src = stack_dhw[::-1].copy() if reverse else stack_dhw
    d = src.shape[0]
    if d >= depth:
        start = (d - depth) // 2
        return src[start : start + depth]
    pad_pre = (depth - d) // 2
    pad_post = depth - d - pad_pre
    return np.pad(src, ((pad_pre, pad_post), (0, 0), (0, 0)), mode="edge")


@torch.inference_mode()
def infer_flat_stack(
    cm,
    stack_dhw_u8: np.ndarray,
    device: torch.device,
    *,
    patch_xy: int = 128,
    overlap: float = 0.5,
    batch_size: int = 16,
    reverse_z: bool = False,
    q4_align: bool = False,
    anchors: ScrollAnchorStats | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run sliding-window Hann-blended flat inference on a `(D, H, W)` uint8 surface stack."""
    from vesuvius.ink_detection.inference.infer import logits_to_probabilities, normalize_flat_patch

    model_depth = getattr(cm.model, "input_depth", None)
    if model_depth is None:
        ps = getattr(cm, "patch_size", None)
        model_depth = ps[0] if (isinstance(ps, (tuple, list)) and len(ps) == 3) else 17
    req_depth = int(model_depth)
    sub = _center_window_17(stack_dhw_u8, depth=req_depth, reverse=reverse_z)
    meta: dict[str, Any] = {"q4_align": bool(q4_align), "fiber_angle_deg": 0.0, "coherence": 0.0}

    if anchors is None and cm.preprocessing in ANCHORED_MODES:
        anchors = compute_scroll_anchors(stack_dhw_u8, voxel_size_um=9.0)

    if q4_align:
        est = estimate_tangent_fiber_angle(
            sub,
            method="q4_fft",
            tau_otsu=None if anchors is None else anchors.tau_otsu,
            sigma_global=None if anchors is None else anchors.sigma_global,
        )
        meta["fiber_angle_deg"] = float(est["fiber_angle_deg"])
        meta["coherence"] = float(est["coherence"])
        if abs(meta["fiber_angle_deg"]) >= 2.0 and meta["coherence"] >= 0.12:
            sub_rot, rot_meta = align_slab_to_fiber_axis(
                sub,
                meta["fiber_angle_deg"],
                fill_value=float(anchors.tau_otsu * 0.6) if anchors is not None else None,
            )
            sub_use = np.clip(sub_rot, 0.0, 255.0).astype(np.float32, copy=False)
        else:
            rot_meta = None
            sub_use = sub.astype(np.float32, copy=False)
    else:
        rot_meta = None
        sub_use = sub.astype(np.float32, copy=False)

    d_len, h, w = sub_use.shape
    # Match model's expected XY crop size if configured (ConfiguredModel.patch_size may be int or tuple).
    crop_hw = getattr(cm, "patch_size", None)
    if isinstance(crop_hw, (int, np.integer)):
        p_xy = int(crop_hw)
    elif isinstance(crop_hw, (tuple, list)) and len(crop_hw) >= 2:
        p_xy = int(crop_hw[-1])
    else:
        p_xy = int(patch_xy)
    p_xy = max(64, min(p_xy, 384))
    stride = max(32, int(round(p_xy * (1.0 - overlap))))

    ys = list(range(0, max(1, h - p_xy + 1), stride))
    if ys[-1] + p_xy < h:
        ys.append(max(0, h - p_xy))
    xs = list(range(0, max(1, w - p_xy + 1), stride))
    if xs[-1] + p_xy < w:
        xs.append(max(0, w - p_xy))

    hann1d = np.hanning(p_xy + 2)[1:-1].astype(np.float32)
    win = np.outer(hann1d, hann1d).clip(min=1e-3)
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)

    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch_size):
        chunk_coords = coords[i : i + batch_size]
        tensors = []
        valid_hw_list = []
        for y0, x0 in chunk_coords:
            y1, x1 = min(h, y0 + p_xy), min(w, x0 + p_xy)
            vh, vw = y1 - y0, x1 - x0
            patch = np.zeros((d_len, p_xy, p_xy), dtype=np.float32)
            patch[:, :vh, :vw] = sub_use[:, y0:y1, x0:x1]
            if cm.preprocessing in ANCHORED_MODES:
                norm = normalize_flat_patch(patch, cm.preprocessing, anchors=anchors)
            else:
                norm = normalize_flat_patch(patch, cm.preprocessing)
            t = torch.from_numpy(np.ascontiguousarray(norm))
            if t.ndim == 3:
                t = t.unsqueeze(0)
            tensors.append(t)
            valid_hw_list.append((y0, x0, vh, vw))

        batch_t = torch.stack(tensors, dim=0).to(device=device, dtype=torch.float32)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=cm.amp_dtype or torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = cm.model(batch_t)
        probs = logits_to_probabilities(logits, image_hw=(p_xy, p_xy)).float().cpu().numpy()
        for b_idx, (y0, x0, vh, vw) in enumerate(valid_hw_list):
            p2d = probs[b_idx, 0, :vh, :vw]
            w2d = win[:vh, :vw]
            acc[y0 : y0 + vh, x0 : x0 + vw] += p2d * w2d
            wsum[y0 : y0 + vh, x0 : x0 + vw] += w2d

    prob_map = acc / np.maximum(wsum, 1e-6)
    if rot_meta is not None:
        prob_map = unrotate_prediction_map(prob_map, rot_meta)
    return np.clip(prob_map, 0.0, 1.0).astype(np.float32), meta


def _eval_flat_benchmarks(
    models: dict[str, Path],
    device: torch.device,
    *,
    test_q4_models: set[str],
    ensembles: dict[str, list[str]],
    eval_units: list[tuple[str, Path]],
    ref_model_key: str,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    results: dict[str, Any] = {}
    pred_cache: dict[str, dict[str, np.ndarray]] = {}

    # Preload benchmark stacks + labels + precomputed GT skeletons once across all models.
    loaded_units: dict[str, dict[str, Any]] = {}
    for uname, udir in eval_units:
        stack = np.load(udir / "stack_u8.npy")
        lbl = np.load(udir / "labels.npz")
        pos_b = lbl["pos"].astype(bool)
        neg_b = lbl["neg"].astype(bool)
        # Per YoussefMoNader/ink-8um-pherc1447-surfaces README.md, 1447 layers 00..23 are read reversed (23->0).
        canon_dir = "REV" if uname.startswith("1447_") else "FOR"
        loaded_units[uname] = {
            "stack": stack,
            "pos": pos_b,
            "neg": neg_b,
            "gt_skel": skeletonize_2d(pos_b),
            "canonical_dir": canon_dir,
            "anchors": compute_scroll_anchors(stack, voxel_size_um=float(lbl["voxel_um"])),
        }

    for mkey, ckpt in models.items():
        if not ckpt.is_file():
            print(f"[p2-eval] Skipping missing checkpoint {mkey}: {ckpt}", flush=True)
            continue
        cm = _load_villa_reader(ckpt, device)
        variants = [(mkey, False)]
        if mkey in test_q4_models:
            variants.append((f"{mkey}_q4fft", True))

        for vkey, use_q4 in variants:
            results[vkey] = {"checkpoint": str(ckpt), "q4_align": use_q4, "units": {}}
            pred_cache[vkey] = {}
            for uname, udata in loaded_units.items():
                t0 = time.time()
                p_for, m_for = infer_flat_stack(
                    cm, udata["stack"], device, reverse_z=False, q4_align=use_q4, anchors=udata["anchors"]
                )
                p_rev, _ = infer_flat_stack(
                    cm, udata["stack"], device, reverse_z=True, q4_align=use_q4, anchors=udata["anchors"]
                )
                sup = udata["pos"] | udata["neg"]
                y_ev = udata["pos"][sup].astype(np.int32)
                auc_for = round(float(roc_auc(y_ev, p_for[sup])), 5)
                auc_rev = round(float(roc_auc(y_ev, p_rev[sup])), 5)
                chosen_spread, _, sp_info = select_orientation_by_spread(p_for, p_rev, sup)
                canon_dir = udata["canonical_dir"]
                p_canon = p_for if canon_dir == "FOR" else p_rev
                pred_cache[vkey][uname] = p_canon

                m_sel_eval = _eval_surface(p_canon, udata["pos"], udata["neg"], gt_skel=udata["gt_skel"])
                m_sel_eval["canonical_direction"] = canon_dir
                m_sel_eval["spread_selected_direction"] = chosen_spread
                m_sel_eval["spread_for"] = sp_info["spread_for"]
                m_sel_eval["spread_rev"] = sp_info["spread_rev"]
                m_sel_eval["auc_for"] = auc_for
                m_sel_eval["auc_rev"] = auc_rev
                m_sel_eval["auc_spread_selected"] = auc_for if chosen_spread == "FOR" else auc_rev
                m_sel_eval["spread_picked_canonical"] = bool(chosen_spread == canon_dir)
                m_sel_eval["spread_picked_higher_auc"] = bool(
                    (chosen_spread == "FOR" and auc_for >= auc_rev)
                    or (chosen_spread == "REV" and auc_rev >= auc_for)
                )
                m_sel_eval["fiber_angle_deg"] = m_for["fiber_angle_deg"]
                m_sel_eval["coherence"] = m_for["coherence"]
                m_sel_eval["elapsed_s"] = round(time.time() - t0, 1)
                results[vkey]["units"][uname] = m_sel_eval
                cl_str = f"{m_sel_eval['roc_auc_centreline']:.4f}" if m_sel_eval["roc_auc_centreline"] is not None else "n/a"
                print(
                    f"[p2-eval] {vkey:22s} | {uname:10s} | canon={canon_dir} (sp={chosen_spread}) | "
                    f"AUC={m_sel_eval['roc_auc_mask']:.4f} [FOR={auc_for:.4f} REV={auc_rev:.4f}] (cl={cl_str}) | "
                    f"clDice={m_sel_eval['cldice_cv']:.4f} | FA@80={m_sel_eval['fa_at_80']:.4f} | {m_sel_eval['elapsed_s']}s",
                    flush=True,
                )

            # Aggregate means across 0841 and 1447 groups.
            u = results[vkey]["units"]
            g0841 = [u[k] for k in ("0841_w00", "0841_agA", "0841_agB") if k in u]
            g1447 = [u[k] for k in ("1447_w058", "1447_w060") if k in u]
            if g0841:
                results[vkey]["mean_0841_auc"] = round(float(np.mean([x["roc_auc_mask"] for x in g0841])), 4)
                results[vkey]["mean_0841_cldice"] = round(float(np.mean([x["cldice_cv"] for x in g0841])), 4)
            if g1447:
                results[vkey]["mean_1447_auc"] = round(float(np.mean([x["roc_auc_mask"] for x in g1447])), 4)
                results[vkey]["mean_1447_cldice"] = round(float(np.mean([x["cldice_cv"] for x in g1447])), 4)

        del cm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Add 50/50 Wave-3 Run4+Run5 ensemble if both present, plus any explicit --ensemble specs.
    ens_specs: dict[str, list[str]] = dict(ensembles)
    if "run4_eb_dual" in pred_cache and "run5_eb_phys3" in pred_cache and "run4_plus_run5_50_50" not in ens_specs:
        ens_specs["run4_plus_run5_50_50"] = ["run4_eb_dual", "run5_eb_phys3"]

    for ekey, members in ens_specs.items():
        if not members or any(m not in pred_cache for m in members):
            continue
        results[ekey] = {"checkpoint": f"ensemble({', '.join(members)})", "members": list(members), "units": {}}
        pred_cache[ekey] = {}
        for uname, udata in loaded_units.items():
            p_ens = np.mean([pred_cache[m][uname] for m in members], axis=0).astype(np.float32)
            pred_cache[ekey][uname] = p_ens
            m_ens = _eval_surface(p_ens, udata["pos"], udata["neg"], gt_skel=udata["gt_skel"])
            results[ekey]["units"][uname] = m_ens
            cl_str = f"{m_ens['roc_auc_centreline']:.4f}" if m_ens["roc_auc_centreline"] is not None else "n/a"
            print(
                f"[p2-eval] {ekey:22s} | {uname:10s} | ENSEMBLE | "
                f"AUC={m_ens['roc_auc_mask']:.4f} (cl={cl_str}) | "
                f"clDice={m_ens['cldice_cv']:.4f} | FA@80={m_ens['fa_at_80']:.4f}",
                flush=True,
            )
        u = results[ekey]["units"]
        g0841 = [u[k] for k in ("0841_w00", "0841_agA", "0841_agB") if k in u]
        g1447 = [u[k] for k in ("1447_w058", "1447_w060") if k in u]
        if g0841:
            results[ekey]["mean_0841_auc"] = round(float(np.mean([x["roc_auc_mask"] for x in g0841])), 4)
            results[ekey]["mean_0841_cldice"] = round(float(np.mean([x["cldice_cv"] for x in g0841])), 4)
        if g1447:
            results[ekey]["mean_1447_auc"] = round(float(np.mean([x["roc_auc_mask"] for x in g1447])), 4)
            results[ekey]["mean_1447_cldice"] = round(float(np.mean([x["cldice_cv"] for x in g1447])), 4)

    # Paired 512-px tile bootstrap 95% CI vs reference model on 0841_w00 and 1447_w058.
    if ref_model_key in pred_cache:
        for vkey in results:
            if vkey == ref_model_key:
                continue
            ci_map: dict[str, Any] = {}
            for uname in ("0841_w00", "1447_w058"):
                if uname in pred_cache[vkey] and uname in pred_cache[ref_model_key]:
                    udata = loaded_units[uname]
                    ci_map[uname] = tile_bootstrap_auc_diff(
                        pred_cache[vkey][uname],
                        pred_cache[ref_model_key][uname],
                        udata["pos"],
                        udata["neg"],
                        tile=512,
                        samples=400,
                        seed=42,
                    )
            results[vkey][f"paired_bootstrap_vs_{ref_model_key}"] = ci_map

    return results, pred_cache


def _eval_track_a_3d_crops(
    models: dict[str, Path],
    device: torch.device,
    *,
    ensembles: dict[str, list[str]],
    band_hessian_models: set[str],
    max_cubes_per_scroll: int = 24,
) -> dict[str, Any]:
    """Run Track-A 256^3 crop evaluation (atlas-mini-h-allowed + reader + decoupled 3D backprojection)
    AND Elai 3D anti-bleed / Hessian localization metrics on non-overlapping PHerc1447 & PHerc0841 cubes.
    """
    repo_dir = BENCH_ROOT / "incrop-3d-ink"
    data_dir = BENCH_ROOT / "incrop_data"
    if not (repo_dir / "incrop_3d_ink.py").is_file() or not data_dir.exists():
        return {"skipped": "incrop-3d-ink data not staged"}

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    if str(repo_dir / "benchmark") not in sys.path:
        sys.path.insert(0, str(repo_dir / "benchmark"))

    import incrop_3d_ink as tool
    import benchmark as incrop_bench
    from vesuvius.ink_detection.volume_io import open_volume

    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))
    surface_model = tool.load_surface_model(
        repo_dir / "weights" / "atlas-mini-h.safetensors",
        backbone=repo_dir / "weights" / "dinovol_teacher_backbone.pt",
    )

    # Pre-extract local surfaces once per cube so all readers share identical atlas-mini-h-allowed sheets!
    cube_cache: dict[str, list[dict[str, Any]]] = {}
    strip_gt: dict[str, Any] = {}
    for scroll_name in ("PHerc1447", "PHerc0841"):
        strip = strips[scroll_name]
        full = incrop_bench.load_strip(data_dir, strip)
        points = full["points"]
        raw_normal = full["normal"]
        ok = full["ok"]
        ink = full["ink"]
        area = full["area"]
        vol = open_volume(str(data_dir / strip["folder"] / "ct.zarr"), 0)
        all_cubes = [tuple(int(v) for v in c) for c in strip["cubes"]]
        if len(all_cubes) > max_cubes_per_scroll:
            idxs = np.linspace(0, len(all_cubes) - 1, num=max_cubes_per_scroll, dtype=int)
            sel_cubes = [all_cubes[int(i)] for i in idxs]
        else:
            sel_cubes = all_cubes
        est_c = tool.estimate_centre(
            surface_model,
            lambda o: tool.read_cube(vol, o),
            sel_cubes[: min(8, len(sel_cubes))],
        )
        centre = est_c["centre_yx"] if isinstance(est_c, dict) else est_c
        (r0, r1), (c0, c1) = strip["rows"], strip["cols"]
        cut = np.s_[r0:r1, c0:c1]
        ok_cut = ok[cut]
        pts_cut = points[cut][ok_cut]
        nrm_cut = raw_normal[cut][ok_cut]
        inward = ((np.asarray(centre, dtype=np.float32) - pts_cut[:, 1:]) * nrm_cut[:, 1:]).sum(-1)
        side = float(np.sign(np.median(inward))) if inward.size > 0 else 1.0
        if side == 0.0:
            side = 1.0
        normal = (raw_normal * side).astype(np.float32)
        strip_gt[scroll_name] = (points, normal, ok, ink, area, strip)
        entries = []
        for origin in sel_cubes:
            raw = tool.read_cube(vol, origin)
            ct = torch.from_numpy(raw.astype(np.float32)).to(device)
            axis = torch.arange(tool.SIDE, device=device).float()
            to_centre = torch.zeros(3, tool.SIDE, tool.SIDE, tool.SIDE, device=device)
            to_centre[1] = (float(centre[0]) - float(origin[1]) - axis)[None, :, None]
            to_centre[2] = (float(centre[1]) - float(origin[2]) - axis)[None, None, :]
            sheets = tool.split_sheets(*tool.predict_surface(surface_model, ct, to_centre))
            if sheets is None:
                continue
            pts_k, nrm_k, msk_k = sheets
            entries.append(
                {
                    "origin": origin,
                    "raw_u8": raw,
                    "anchors": compute_scroll_anchors(raw, voxel_size_um=float(strip["voxel_um"])),
                    "points_cpu": pts_k.cpu(),
                    "normals_cpu": nrm_k.cpu(),
                    "mask_cpu": msk_k.cpu(),
                }
            )
        cube_cache[scroll_name] = entries
        print(f"[p2-eval-3d] Pre-extracted atlas-mini-h-allowed sheets on {len(entries)} cubes for {scroll_name}", flush=True)

    del surface_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    layers = np.arange(-8, 9)  # 17 layers: -8..+8, d<0 outer/recto

    def _infer_cube_sheets_2d(cm, ent: dict[str, Any]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        ct = torch.from_numpy(ent["raw_u8"].astype(np.float32)).to(device)
        pts = ent["points_cpu"].to(device)
        nrm = ent["normals_cpu"].to(device)
        msk = ent["mask_cpu"].to(device)
        count = int(msk.shape[0])
        probs_2d: list[np.ndarray] = []
        stacks_np: list[np.ndarray] = []
        for k in range(count):
            stack = torch.stack([tool.sample(ct, pts[k] + float(ly) * nrm[k]) for ly in layers]).round() * msk[k]
            stack_np = stack.cpu().numpy().astype(np.float32)
            prob_2d, _ = infer_flat_stack(
                cm,
                np.clip(stack_np, 0.0, 255.0).astype(np.uint8),
                device,
                patch_xy=128,
                overlap=0.5,
                batch_size=8,
                reverse_z=False,
                q4_align=False,
                anchors=ent["anchors"],
            )
            probs_2d.append(prob_2d.astype(np.float32, copy=False))
            stacks_np.append(stack_np)
        return probs_2d, stacks_np

    def _splat_sheets_to_3d(
        probs_2d: list[np.ndarray],
        stacks_np: list[np.ndarray] | None,
        ent: dict[str, Any],
        backproj_mode: str,
    ) -> np.ndarray:
        pts = ent["points_cpu"].to(device)
        nrm = ent["normals_cpu"].to(device)
        msk = ent["mask_cpu"].to(device)
        out_3d_val = torch.zeros(tool.SIDE**3, device=device)
        out_3d_wt = torch.zeros(tool.SIDE**3, device=device)
        stride_vec = torch.tensor([tool.SIDE * tool.SIDE, tool.SIDE, 1], device=device)
        anchors = ent["anchors"]
        ct = None
        if stacks_np is None and backproj_mode != "std":
            ct = torch.from_numpy(ent["raw_u8"].astype(np.float32)).to(device)

        for k, prob_2d in enumerate(probs_2d):
            m_np = ent["mask_cpu"][k].numpy().astype(bool)
            p_pts = pts[k][msk[k]]
            p_nrm = nrm[k][msk[k]]
            if backproj_mode in {"geodesic_full", "band_hessian"}:
                if stacks_np is not None:
                    s_np = stacks_np[k]
                else:
                    assert ct is not None
                    s_np = (
                        torch.stack([tool.sample(ct, pts[k] + float(ly) * nrm[k]) for ly in layers]).round() * msk[k]
                    ).cpu().numpy().astype(np.float32)
                p3d_slab, _ = backproject_slab_recto_3d(
                    prob_2d,
                    s_np,
                    tau_otsu=anchors.tau_otsu,
                    sigma_global=anchors.sigma_global,
                    recto_side="neg",
                    mode=backproj_mode,
                )
                for l_idx, depth in enumerate(layers):
                    v_slice = torch.from_numpy(p3d_slab[l_idx][m_np]).to(device=device, dtype=torch.float32)
                    if float(v_slice.max().item()) < 1e-4:
                        continue
                    q = p_pts + float(depth) * p_nrm
                    i = q.round().long()
                    inside = ((i >= 0) & (i < tool.SIDE)).all(-1)
                    j = (i[inside] * stride_vec).sum(-1)
                    out_3d_val.index_add_(0, j, v_slice[inside])
                    out_3d_wt.index_add_(0, j, torch.ones_like(v_slice[inside]))
            else:
                v_flat = torch.from_numpy(prob_2d[m_np]).to(device=device, dtype=torch.float32)
                for depth in (-1, 0, 1, 2):
                    q = p_pts + float(depth) * p_nrm
                    i = q.round().long()
                    inside = ((i >= 0) & (i < tool.SIDE)).all(-1)
                    j = (i[inside] * stride_vec).sum(-1)
                    out_3d_val.index_add_(0, j, v_flat[inside])
                    out_3d_wt.index_add_(0, j, torch.ones_like(v_flat[inside]))

        return (out_3d_val / out_3d_wt.clamp(min=1e-6)).view(tool.SIDE, tool.SIDE, tool.SIDE).cpu().numpy()

    def _score_scroll_3d(
        label_key: str,
        scroll_name: str,
        entries: list[dict[str, Any]],
        pred_3d_list: list[np.ndarray],
        elapsed_s: float,
    ) -> dict[str, Any]:
        points, normal, ok, ink, area, strip = strip_gt[scroll_name]
        gt_scores: list[np.ndarray] = []
        gt_labels: list[np.ndarray] = []
        unsup_sheet_e: list[float] = []
        unsup_air_spill: list[float] = []
        antibleed_recto: list[float] = []
        antibleed_nbr: list[float] = []
        antibleed_air: list[float] = []

        for ent, pred_3d in zip(entries, pred_3d_list):
            oz, oy, ox = ent["origin"]
            u_rep = evaluate_unsupervised_3d_localization(
                pred_3d[::4, ::4, ::4],
                ent["raw_u8"][::4, ::4, ::4].astype(np.float32),
                voxel_size_um=float(strip["voxel_um"]) * 4.0,
                hessian_sigma_vx=1.0,
            )
            unsup_sheet_e.append(u_rep.sheet_energy_concentration)
            unsup_air_spill.append(u_rep.air_gap_spill_ratio)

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
            if int(in_cube.sum()) < 200:
                continue
            p_loc = points[in_cube] - np.array([oz, oy, ox], dtype=np.float32)
            n_loc = normal[in_cube]
            y_loc = ink[in_cube]
            vals = np.zeros((p_loc.shape[0], 9), dtype=np.float32)
            for o_idx, off in enumerate(range(-4, 5)):
                q = np.rint(p_loc + float(off) * n_loc).astype(np.int64)
                q = np.clip(q, 0, tool.SIDE - 1)
                vals[:, o_idx] = pred_3d[q[:, 0], q[:, 1], q[:, 2]]
            gt_scores.append(vals.max(axis=1))
            gt_labels.append(y_loc.astype(np.uint8))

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
                    ab, _ = evaluate_3d_antibleed(
                        pred_3d,
                        ent["raw_u8"].astype(np.float32),
                        sub_pts[..., 2],
                        sub_pts[..., 1],
                        sub_pts[..., 0],
                        sub_ink,
                        sub_bg,
                        voxel_size_um=float(strip["voxel_um"]),
                        max_offset_vx=12,
                        thin_slab_half_width_vx=2,
                    )
                    if ab.recto_slab_auc is not None:
                        antibleed_recto.append(float(ab.recto_slab_auc))
                    if ab.bleed_leakage_index is not None:
                        antibleed_nbr.append(float(ab.bleed_leakage_index))
                    if ab.air_gap_spill_ratio is not None:
                        antibleed_air.append(float(ab.air_gap_spill_ratio))

        if gt_scores:
            s_all = np.concatenate(gt_scores)
            y_all = np.concatenate(gt_labels)
            pos_n = int((y_all == 1).sum())
            neg_n = int((y_all == 0).sum())
            if pos_n > 0 and neg_n > 0:
                order = np.argsort(s_all, kind="mergesort")
                ranks = np.empty_like(order, dtype=np.float64)
                ranks[order] = np.arange(1, s_all.size + 1, dtype=np.float64)
                auc_3d = float((ranks[y_all == 1].sum() - pos_n * (pos_n + 1) / 2.0) / (pos_n * neg_n))
            else:
                auc_3d = 0.5
        else:
            auc_3d = 0.5

        sec_per_cube = elapsed_s / max(len(entries), 1)
        out = {
            "cubes_evaluated": len(entries),
            "auc_3d_bandmax4": round(auc_3d, 4),
            "sec_per_cube": round(sec_per_cube, 2),
            "elai_recto_auc": round(float(np.mean(antibleed_recto)), 4) if antibleed_recto else None,
            "elai_nbr_bleed": round(float(np.mean(antibleed_nbr)), 4) if antibleed_nbr else None,
            "elai_air_spill": round(float(np.mean(antibleed_air)), 4) if antibleed_air else None,
            "hessian_sheet_energy": round(float(np.mean(unsup_sheet_e)), 4) if unsup_sheet_e else None,
            "hessian_air_spill": round(float(np.mean(unsup_air_spill)), 4) if unsup_air_spill else None,
        }
        print(
            f"[p2-eval-3d] {label_key:28s} | {scroll_name:9s} | 3D-AUC={auc_3d:.4f} | "
            f"recto={out['elai_recto_auc']} | nbr_bleed={out['elai_nbr_bleed']} | "
            f"air_spill={out['elai_air_spill']} | H_sheet={out['hessian_sheet_energy']} | "
            f"{sec_per_cube:.2f}s/cube",
            flush=True,
        )
        return out

    # Cache lightweight fp16 2D sheet probabilities only for members needed by --ensemble.
    ens_member_needed: set[str] = {m for members in ensembles.values() for m in members}
    sheet_prob_cache: dict[str, dict[str, list[list[np.ndarray]]]] = {}

    track_a_out: dict[str, Any] = {}
    for mkey, ckpt in models.items():
        if not ckpt.is_file():
            continue
        cm = _load_villa_reader(ckpt, device)
        legacy_geo = ("p2_run1" in mkey) or ("p2_run2" in mkey) or ("geodesic" in mkey)
        base_mode = "geodesic_full" if legacy_geo else "std"
        want_bh = mkey in band_hessian_models

        track_a_out[mkey] = {"backproj_mode": base_mode, "use_geodesic_backproj": legacy_geo, "scrolls": {}}
        if want_bh:
            track_a_out[f"{mkey}_band_hessian"] = {
                "backproj_mode": "band_hessian",
                "use_geodesic_backproj": True,
                "scrolls": {},
            }

        for scroll_name, entries in cube_cache.items():
            t0 = time.time()
            preds_base: list[np.ndarray] = []
            preds_bh: list[np.ndarray] = []
            cached_scroll_sheets: list[list[np.ndarray]] = []
            for ent in entries:
                probs_2d, stacks_np = _infer_cube_sheets_2d(cm, ent)
                if mkey in ens_member_needed:
                    cached_scroll_sheets.append([p.astype(np.float16) for p in probs_2d])
                preds_base.append(_splat_sheets_to_3d(probs_2d, stacks_np, ent, base_mode))
                if want_bh:
                    preds_bh.append(_splat_sheets_to_3d(probs_2d, stacks_np, ent, "band_hessian"))
            elapsed_base = time.time() - t0
            if mkey in ens_member_needed:
                sheet_prob_cache.setdefault(mkey, {})[scroll_name] = cached_scroll_sheets
            track_a_out[mkey]["scrolls"][scroll_name] = _score_scroll_3d(
                mkey, scroll_name, entries, preds_base, elapsed_base
            )
            if want_bh:
                track_a_out[f"{mkey}_band_hessian"]["scrolls"][scroll_name] = _score_scroll_3d(
                    f"{mkey}_band_hessian", scroll_name, entries, preds_bh, elapsed_base
                )

        del cm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Evaluate requested 3D Track-A ensembles directly from cached sheet prob_2d maps (zero extra NN passes!).
    for ekey, members in ensembles.items():
        if not members or any(m not in sheet_prob_cache for m in members):
            continue
        want_bh = ekey in band_hessian_models
        track_a_out[ekey] = {
            "backproj_mode": "std",
            "use_geodesic_backproj": False,
            "members": list(members),
            "scrolls": {},
        }
        if want_bh:
            track_a_out[f"{ekey}_band_hessian"] = {
                "backproj_mode": "band_hessian",
                "use_geodesic_backproj": True,
                "members": list(members),
                "scrolls": {},
            }
        for scroll_name, entries in cube_cache.items():
            t0 = time.time()
            preds_std: list[np.ndarray] = []
            preds_bh: list[np.ndarray] = []
            for c_idx, ent in enumerate(entries):
                n_sheets = len(sheet_prob_cache[members[0]][scroll_name][c_idx])
                avg_probs = [
                    np.mean(
                        [sheet_prob_cache[m][scroll_name][c_idx][s_idx].astype(np.float32) for m in members],
                        axis=0,
                    ).astype(np.float32)
                    for s_idx in range(n_sheets)
                ]
                preds_std.append(_splat_sheets_to_3d(avg_probs, None, ent, "std"))
                if want_bh:
                    preds_bh.append(_splat_sheets_to_3d(avg_probs, None, ent, "band_hessian"))
            elapsed_ens = time.time() - t0
            track_a_out[ekey]["scrolls"][scroll_name] = _score_scroll_3d(
                ekey, scroll_name, entries, preds_std, elapsed_ens
            )
            if want_bh:
                track_a_out[f"{ekey}_band_hessian"]["scrolls"][scroll_name] = _score_scroll_3d(
                    f"{ekey}_band_hessian", scroll_name, entries, preds_bh, elapsed_ens
                )

    return track_a_out


def _render_visual_panel(
    pred_cache: dict[str, dict[str, np.ndarray]],
    out_png: Path,
    eval_units: list[tuple[str, Path]],
) -> None:
    show_units = [u for u in eval_units if u[0] in ("0841_w00", "1447_w058")]
    candidate_order = (
        "reader_v3",
        "run4_plus_run5_50_50",
        "p2_run0_control",
        "p2_run1_antibleed",
        "p2_run2_cldice_psf",
        "p2_run3_so2_phys3",
        "p2_run4_so2_ebdual",
        "p2_ens_34_swa",
        "p2_ens_34_best",
    )
    show_models = [k for k in candidate_order if k in pred_cache]
    if not show_units or not show_models:
        return
    n_rows = len(show_units)
    n_cols = 2 + len(show_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 3.8 * n_rows), dpi=140)
    if n_rows == 1:
        axes = axes[None, :]
    for r, (uname, udir) in enumerate(show_units):
        stack = np.load(udir / "stack_u8.npy")
        lbl = np.load(udir / "labels.npz")
        mid = stack[stack.shape[0] // 2]
        # Crop a 512x512 ink-rich window for crystal-clear stroke visibility.
        pos = lbl["pos"].astype(bool)
        h, w = pos.shape
        best_y, best_x, best_sum = 0, 0, -1
        for y in range(0, max(1, h - 512 + 1), 256):
            for x in range(0, max(1, w - 512 + 1), 256):
                s = int(pos[y : y + 512, x : x + 512].sum())
                if s > best_sum:
                    best_sum, best_y, best_x = s, y, x
        sl = (slice(best_y, best_y + 512), slice(best_x, best_x + 512))
        axes[r, 0].imshow(mid[sl], cmap="gray")
        axes[r, 0].set_title(f"{uname} CT")
        axes[r, 1].imshow(pos[sl], cmap="magma", vmin=0, vmax=1)
        axes[r, 1].set_title(f"{uname} Human GT")
        for c_idx, mkey in enumerate(show_models):
            p = pred_cache[mkey][uname][sl]
            axes[r, 2 + c_idx].imshow(p, cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r, 2 + c_idx].set_title(mkey)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="name=/path/to/ckpt.pth")
    parser.add_argument("--ensemble", action="append", default=[], help="ens_name=modelA,modelB (repeatable)")
    parser.add_argument("--q4-models", default="", help="Comma-separated model names to also test with Q4^FFT alignment")
    parser.add_argument(
        "--band-hessian-models",
        default="",
        help="Comma-separated model/ensemble names to also evaluate with band_hessian 3D backprojection",
    )
    parser.add_argument("--ref-model", default="reader_v3", help="Reference model key for paired 512-px bootstrap")
    parser.add_argument("--skip-3d", action="store_true", help="Skip Track-A 256^3 incrop-3d-ink benchmark")
    parser.add_argument("--max-cubes", type=int, default=24, help="Max 256^3 cubes per scroll for Track-A benchmark")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, default=None)
    args = parser.parse_args()

    models: dict[str, Path] = {}
    for spec in args.model:
        name, path_str = spec.split("=", 1)
        models[name.strip()] = Path(path_str.strip())

    ensembles: dict[str, list[str]] = {}
    for spec in args.ensemble:
        ename, members_str = spec.split("=", 1)
        members = [m.strip() for m in members_str.split(",") if m.strip()]
        if members:
            ensembles[ename.strip()] = members

    q4_set = {x.strip() for x in args.q4_models.split(",") if x.strip()}
    bh_set = {x.strip() for x in args.band_hessian_models.split(",") if x.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_units = []
    for u in ("0841_w00", "0841_agA", "0841_agB"):
        d = BENCH_ROOT / "0841" / u
        if (d / "stack_u8.npy").is_file():
            eval_units.append((u, d))
    for seg in ("w058", "w060"):
        d = BENCH_ROOT / "1447" / seg
        if (d / "stack_u8.npy").is_file():
            eval_units.append((f"1447_{seg}", d))

    flat_res, pred_cache = _eval_flat_benchmarks(
        models,
        device,
        test_q4_models=q4_set,
        ensembles=ensembles,
        eval_units=eval_units,
        ref_model_key=args.ref_model,
    )
    track_a_res = (
        {}
        if args.skip_3d
        else _eval_track_a_3d_crops(
            models,
            device,
            ensembles=ensembles,
            band_hessian_models=bh_set,
            max_cubes_per_scroll=int(args.max_cubes),
        )
    )

    payload = {
        "device": str(device),
        "flat_benchmarks": flat_res,
        "track_a_3d_crops": track_a_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.out_png is not None:
        _render_visual_panel(pred_cache, args.out_png, eval_units)
    print(f"[p2-eval] Saved unified Phase-2 evaluation -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
