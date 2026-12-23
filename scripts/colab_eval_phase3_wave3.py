"""Phase 3 Wave 3 Unified Real-Scroll Evaluator (`W3-0` Zero-Train Gate & `W3-1` Full Benchmark Suite).

Evaluates Co-Scientist Turn-4's winning operators on real Herculaneum micro-CT:
  - `--stage w3_0` (Fast Zero-Train Gate):
      1. `H4A-4` rank-preserving splat (`t4_default` `-3..+3, step=0.5` vs `t4_compact` `-2..+2, step=0.5` vs `std`)
         on 32 real `256^3` cubes (`16 PHerc1447 + 16 PHerc0841`) with LS0.5 pre-rescaling.
      2. Batched `384x384` `reader-v3` `tifxyz_robust` A/B (`stats_over_valid_box=False` vs `True` on
         exact centered/rotated valid mask).
      3. `CalibratedMultiReaderFusionV2` (`M=2`: `reader-v3` + cached Wave-2 `T3-2`) + `compute_tear_rim_suppression`
         on `intra_blank_hardneg`, unseen `PHerc. 0814`, and 32 real cubes.
      4. Live A100 end-to-end latency breakdown (`<= 15.0 s/cube` gate) with `min_valid_frac=0.0` vs `0.04`.
  - `--stage w3_1` (Full Benchmark Suite after training `W3-1` `DinoVolTeacherGuidedAdapterV2`):
      1. `CAL_FIT_SEGMENTS` calibration + `intra_blank_hardneg` FPR@0.5 + unseen `PHerc. 0814`.
      2. Full 5-surface Track-B flat zero-shot (`0841_w00/agA/agB`, `1447_w058/w060`) single-checkpoint
         evaluation via `reflect_pad_flat_stack_centered(target_depth_ctx=48)` + 4-way D4 TTA + paired 512-px
         block bootstrap 95% CIs vs `reader_v3_q4fft` and vs Wave-2 `t3_2_flat_swa`.
      3. Full 32-cube Track-A evaluation (`std`, `t4_default`, `t4_compact`) for `reader_v3`, `t3_2_flat_swa`,
         `w3_1_adapter_v2_swa`, and `FusionV2` (`blend=0.0`, `blend=0.20`, `notear`) + explicit 8-gate scorecard.
      4. Side-by-side 5-column visual comparison figure `p3_wave3_visuals.png` with 1 mm scale bars.
"""

from __future__ import annotations

import argparse
import json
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
import torch
import torch.nn as nn

_SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (
    Path("/content/p3/src"),
    Path("/content/p3/scripts"),
    _SCRIPT_DIR.parent / "src",
    _SCRIPT_DIR,
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from colab_eval_phase3_wave1 import (
    CAL_FIT_SEGMENTS,
    P1C_DATA_ROOT,
    P1C_EVAL_MASKS_DIR,
    UNSEEN_EVAL_SEGMENT,
    normalize_dense_band_and_normal,
    rescale_ls05_prob,
)
from colab_eval_phase3_wave2 import (
    _splat_std_cube,
    infer_adapter_flat_stack,
    precompute_antibleed_ct_cache,
    precompute_unsup_ct_cache,
    score_antibleed_extended_from_cache,
    score_antibleed_from_cache,
    score_unsup_from_cache,
)
from colab_train_phase3_wave2 import (
    _center_to_24,
    extract_teacher_pyramid,
    load_frozen_dinovol_teacher,
)
from vesuvius_lab.coscientist_operators import (
    PhysicsRadiometricNormalizer,
    ScrollAnchorStats,
    compute_scroll_anchors,
)
from vesuvius_lab.crop3d_adapter import CalibratedMultiReaderFusion
from vesuvius_lab.phase2_metrics import roc_auc, skeletonize_2d, tile_bootstrap_auc_diff
from vesuvius_lab.turn3_operators import CompassRoPEParitySampler
from vesuvius_lab.turn4_operators import (
    SingleKernelCubePyramidSampler,
    apply_prepared_rank_preserving_cube,
    prepare_rank_preserving_cube,
    robust_normalize_3d_masked_torch,
)
from vesuvius_lab.wave3_pipeline import (
    WAVE3_SPLAT_PRESETS,
    WAVE3B_SPLAT_PRESETS,
    apply_fusion_v2_2d,
    apply_fusion_v2_cube_sheets,
    build_wave3_fusion_v2,
    compute_voxel_papyrus_gate_3d,
    has_fast_eval_stem,
    infer_adapter_v2_cube_sheets_batched,
    infer_adapter_v2_flat_stack,
    infer_reader_v3_cube_sheets_batched,
    is_fast_conv_adapter,
    load_any_dinovol_adapter,
    splat_std_cube_torch,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))


def _infer_p1c_adapter_roi_v2(
    adapter: nn.Module,
    arch_kind: str,
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    zarr_path: Path,
    roi_mask_local: np.ndarray,
    *,
    volume_scale: int,
    roi_yxyx: tuple[int, int, int, int],
    device: torch.device,
) -> np.ndarray:
    from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

    vol = open_volume(zarr_path, int(volume_scale))
    z_dim = int(vol.shape[0])
    ry0, rx0, ry1, rx1 = (int(v) for v in roi_yxyx)
    loc_h, loc_w = ry1 - ry0, rx1 - rx0
    ys, xs = np.nonzero(np.asarray(roi_mask_local) > 0)
    if ys.size == 0:
        return np.zeros((loc_h, loc_w), dtype=np.float32)

    margin = 192
    y_min = max(0, int(ys.min()) - margin)
    y_max = min(loc_h, int(ys.max()) + margin + 1)
    x_min = max(0, int(xs.min()) - margin)
    x_max = min(loc_w, int(xs.max()) + margin + 1)
    z_mid = z_dim // 2
    half_d = 24 if arch_kind == "v2" else 12
    sub_3d, _ = read_bbox_with_padding(
        vol,
        (z_mid - half_d, ry0 + y_min, rx0 + x_min, z_mid + half_d, ry0 + y_max, rx0 + x_max),
        fill_value=0,
    )
    sub_u8 = np.asarray(sub_3d, dtype=np.uint8)
    anchors = compute_scroll_anchors(sub_u8, voxel_size_um=8.64)

    if arch_kind == "v2":
        p_crop = infer_adapter_v2_flat_stack(
            adapter,
            encoder,
            extract_teacher_pyramid,
            normalizer,
            sub_u8,
            anchors,
            device,
            sampler=sampler,
            target_depth_ctx=48,
            reverse_z=False,
            patch_xy=128,
            overlap=0.5,
            batch_size=8,
        )
    else:
        sub24 = _center_to_24(sub_u8, min(12, sub_u8.shape[0] // 2))
        p_crop = infer_adapter_flat_stack(
            adapter,
            encoder,
            sampler,
            normalizer,
            sub24,
            anchors,
            device,
            mode="flat_physical256",
            reverse_z=False,
            patch_xy=128,
            overlap=0.5,
            batch_size=16,
        )

    prob_full = np.zeros((loc_h, loc_w), dtype=np.float32)
    prob_full[y_min:y_max, x_min:x_max] = p_crop
    return prob_full


def _eval_calibration_and_0814_w3(
    reader_v3_ckpt: Path,
    adapters: dict[str, tuple[nn.Module, str]],
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    device: torch.device,
    *,
    primary_adp_key: str,
) -> dict[str, Any]:
    """Run `CAL_FIT_SEGMENTS` calibration + `intra_blank_hardneg` + unseen `PHerc. 0814` for `M=2` `FusionV2`."""
    from colab_eval_p1c import compute_binary_metrics, compute_macroscopic_void_mask
    from colab_eval_phase2 import _load_villa_reader
    from colab_eval_phase3_wave1 import _infer_p1c_roi_stack

    segs = [*CAL_FIT_SEGMENTS, UNSEEN_EVAL_SEGMENT]
    seg_meta: dict[str, dict[str, Any]] = {}
    for scroll, seg in segs:
        npz_path = P1C_EVAL_MASKS_DIR / f"{scroll}__{seg}.npz"
        zarr_path = P1C_DATA_ROOT / scroll / seg / f"{seg}.zarr"
        if not npz_path.is_file() or not zarr_path.exists():
            continue
        npz = np.load(npz_path)
        seg_meta[f"{scroll}/{seg}"] = {
            "zarr_path": zarr_path,
            "val": npz["val"] > 0,
            "hardneg": npz["hardneg"] > 0,
            "ink": npz["ink"] > 0,
            "target_scale": int(npz["target_scale"]),
            "roi_yxyx": tuple(int(v) for v in npz["roi_yxyx"]),
        }

    probs_by_model: dict[str, dict[str, np.ndarray]] = {}
    slab_cache: dict[str, dict[str, Any]] = {}

    cm = _load_villa_reader(reader_v3_ckpt, device)
    probs_by_model["reader_v3"] = {}
    for skey, info in seg_meta.items():
        roi_mask = info["val"] | info["hardneg"]
        prob_full, sub_u8, anchors, bbox = _infer_p1c_roi_stack(
            cm,
            info["zarr_path"],
            roi_mask,
            volume_scale=info["target_scale"],
            roi_yxyx=info["roi_yxyx"],
            device=device,
            q4_align=False,
        )
        probs_by_model["reader_v3"][skey] = prob_full
        slab_cache[skey] = {"sub_u8": sub_u8, "anchors": anchors, "bbox": bbox}
    del cm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for akey, (adp, arch_kind) in adapters.items():
        probs_by_model[akey] = {}
        for skey, info in seg_meta.items():
            roi_mask = info["val"] | info["hardneg"]
            probs_by_model[akey][skey] = _infer_p1c_adapter_roi_v2(
                adp,
                arch_kind,
                encoder,
                sampler,
                normalizer,
                info["zarr_path"],
                roi_mask,
                volume_scale=info["target_scale"],
                roi_yxyx=info["roi_yxyx"],
                device=device,
            )

    # Fit prior-safe calibration params strictly on CAL_FIT_SEGMENTS.
    rng = np.random.default_rng(42)
    cal_segments_used: list[str] = []
    cal_samples: dict[str, list[np.ndarray]] = {"reader_v3": [], "y": []}
    for akey in adapters:
        cal_samples[akey] = []

    for scroll, seg in CAL_FIT_SEGMENTS:
        skey = f"{scroll}/{seg}"
        if skey not in seg_meta or skey not in probs_by_model["reader_v3"]:
            continue
        info = seg_meta[skey]
        mask = info["val"] | info["hardneg"]
        y_vec = (info["ink"][mask] & info["val"][mask]).astype(np.uint8)
        if y_vec.size > 150_000:
            idx = rng.choice(y_vec.size, size=150_000, replace=False)
        else:
            idx = np.arange(y_vec.size)
        cal_samples["reader_v3"].append(probs_by_model["reader_v3"][skey][mask][idx])
        cal_samples["y"].append(y_vec[idx])
        for akey in adapters:
            cal_samples[akey].append(probs_by_model[akey][skey][mask][idx])
        cal_segments_used.append(skey)

    y_all = np.concatenate(cal_samples["y"])
    t_rv3_r, b_rv3_r = CalibratedMultiReaderFusion.fit_temperature_bias(
        rescale_ls05_prob(np.concatenate(cal_samples["reader_v3"])), y_all, steps=200
    )
    adp_cal: dict[str, dict[str, float]] = {}
    for akey in adapters:
        ta, ba = CalibratedMultiReaderFusion.fit_temperature_bias(np.concatenate(cal_samples[akey]), y_all, steps=200)
        adp_cal[akey] = {
            "temperature": round(float(np.clip(ta, 0.65, 1.50)), 5),
            "bias": round(float(np.clip(ba, -0.50, 1.50)), 5),
        }

    fus_b0 = build_wave3_fusion_v2(collab_blend_weight=0.0)
    fus_b20 = build_wave3_fusion_v2(collab_blend_weight=0.20)

    def _derive_maps(skey: str) -> dict[str, np.ndarray]:
        y_min, x_min, y_max, x_max = slab_cache[skey]["bbox"]
        sub_u8 = slab_cache[skey]["sub_u8"]
        anchors = slab_cache[skey]["anchors"]
        p_rv3 = probs_by_model["reader_v3"][skey][y_min:y_max, x_min:x_max]
        out_m: dict[str, np.ndarray] = {
            "reader_v3": p_rv3,
            "reader_v3_rescaled": rescale_ls05_prob(p_rv3),
        }
        for akey in adapters:
            out_m[akey] = probs_by_model[akey][skey][y_min:y_max, x_min:x_max]

        p_adp = out_m[primary_adp_key]
        out_m["fusion_v2_b0"], _ = apply_fusion_v2_2d(
            fus_b0, p_rv3, p_adp, sub_u8, anchors, use_tear_rim=True, device=device
        )
        out_m["fusion_v2_b20"], _ = apply_fusion_v2_2d(
            fus_b20, p_rv3, p_adp, sub_u8, anchors, use_tear_rim=True, device=device
        )
        out_m["fusion_v2_notear"], _ = apply_fusion_v2_2d(
            fus_b0, p_rv3, p_adp, sub_u8, anchors, use_tear_rim=False, device=device
        )
        return out_m

    intra_vals: dict[str, list[np.ndarray]] = {}
    for skey in cal_segments_used:
        info = seg_meta[skey]
        y_min, x_min, y_max, x_max = slab_cache[skey]["bbox"]
        hn_m = info["hardneg"][y_min:y_max, x_min:x_max]
        if not np.any(hn_m):
            continue
        maps = _derive_maps(skey)
        for label, pm in maps.items():
            intra_vals.setdefault(label, []).append(pm[hn_m])

    intra_blank_hardneg: dict[str, dict[str, float]] = {}
    for label, chunks in intra_vals.items():
        arr = np.concatenate(chunks)
        intra_blank_hardneg[label] = {
            "pixels": int(arr.size),
            "fpr_05": round(float(np.mean(arr >= 0.5)), 6),
            "mean_prob": round(float(np.mean(arr)), 5),
        }
        print(
            f"[p3w3-hn]   {label:24s} | intra_blank_hardneg FPR@0.5={intra_blank_hardneg[label]['fpr_05']:.6f} "
            f"(mean={intra_blank_hardneg[label]['mean_prob']:.5f})",
            flush=True,
        )

    unseen_metrics: dict[str, Any] = {}
    u_key = f"{UNSEEN_EVAL_SEGMENT[0]}/{UNSEEN_EVAL_SEGMENT[1]}"
    if u_key in seg_meta and u_key in slab_cache:
        info = seg_meta[u_key]
        y_min, x_min, y_max, x_max = slab_cache[u_key]["bbox"]
        sub_u8 = slab_cache[u_key]["sub_u8"]
        anchors = slab_cache[u_key]["anchors"]
        val_m = info["val"][y_min:y_max, x_min:x_max]
        ink_m = info["ink"][y_min:y_max, x_min:x_max]
        void_m = compute_macroscopic_void_mask(sub_u8, float(anchors.tau_otsu), patch_xy=128)
        maps_u = _derive_maps(u_key)
        for label, pm in maps_u.items():
            m_val = compute_binary_metrics(pm[val_m], ink_m[val_m])
            void_ev = val_m & void_m
            m_void = compute_binary_metrics(pm[void_ev], ink_m[void_ev]) if int(void_ev.sum()) > 100 else {}
            unseen_metrics[label] = {
                "val_auroc": m_val.get("auroc"),
                "val_auprc": m_val.get("auprc"),
                "val_fpr_05": m_val.get("fpr_at_0p5"),
                "macro_void_auroc": m_void.get("auroc"),
                "macro_void_fpr_05": m_void.get("fpr_at_0p5"),
                "intra_blank_hardneg_fpr_05": intra_blank_hardneg.get(label, {}).get("fpr_05"),
            }
            print(
                f"[p3w3-0814] {label:24s} | AUROC={unseen_metrics[label]['val_auroc']} | "
                f"AUPRC={unseen_metrics[label]['val_auprc']} | VoidFPR={unseen_metrics[label]['macro_void_fpr_05']} | "
                f"IntraBlankFPR={unseen_metrics[label]['intra_blank_hardneg_fpr_05']}",
                flush=True,
            )

    return {
        "fitted": True,
        "calibration_segments": cal_segments_used,
        "calibration_pixels": int(y_all.size),
        "primary_adapter_key": primary_adp_key,
        "reader_v3": {
            "temperature": round(float(np.clip(t_rv3_r, 0.65, 1.50)), 5),
            "bias": round(float(np.clip(b_rv3_r, 0.0, 2.50)), 5),
        },
        "adapters_cal": adp_cal,
        "intra_blank_hardneg": intra_blank_hardneg,
        "unseen_0814": unseen_metrics,
    }


def _eval_flat_wave3(
    reader_v3_ckpt: Path,
    adapters: dict[str, tuple[nn.Module, str]],
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    device: torch.device,
    eval_units: list[tuple[str, Path]],
    *,
    primary_adp_key: str,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
    """Full 5-surface Track-B flat zero-shot benchmark (`PHerc. 0841` & `PHerc. 1447`)."""
    from colab_eval_phase2 import _center_window_17, _eval_surface, _load_villa_reader, infer_flat_stack

    loaded_units: dict[str, dict[str, Any]] = {}
    for uname, udir in eval_units:
        stack = np.load(udir / "stack_u8.npy")
        lbl = np.load(udir / "labels.npz")
        pos_b = lbl["pos"].astype(bool)
        neg_b = lbl["neg"].astype(bool)
        loaded_units[uname] = {
            "stack": stack,
            "pos": pos_b,
            "neg": neg_b,
            "gt_skel": skeletonize_2d(pos_b),
            "canonical_dir": "REV" if uname.startswith("1447_") else "FOR",
            "voxel_um": float(lbl["voxel_um"]),
            "anchors": compute_scroll_anchors(stack, voxel_size_um=float(lbl["voxel_um"])),
        }

    pred_cache: dict[str, dict[str, np.ndarray]] = {}
    results: dict[str, Any] = {}

    def _record(vkey: str, extra: dict[str, Any] | None = None) -> None:
        results[vkey] = {"units": {}, **(extra or {})}
        for uname, udata in loaded_units.items():
            m = _eval_surface(pred_cache[vkey][uname], udata["pos"], udata["neg"], gt_skel=udata["gt_skel"])
            results[vkey]["units"][uname] = m
            cl_str = f"{m['roc_auc_centreline']:.4f}" if m["roc_auc_centreline"] is not None else "n/a"
            print(
                f"[p3w3-flat] {vkey:26s} | {uname:10s} | AUC={m['roc_auc_mask']:.4f} (cl={cl_str}) | "
                f"clDice={m['cldice_cv']:.4f} | FA@80={m['fa_at_80']:.4f}",
                flush=True,
            )
        u = results[vkey]["units"]
        g0841 = [u[k] for k in ("0841_w00", "0841_agA", "0841_agB") if k in u]
        g1447 = [u[k] for k in ("1447_w058", "1447_w060") if k in u]
        if g0841:
            results[vkey]["mean_0841_auc"] = round(float(np.mean([x["roc_auc_mask"] for x in g0841])), 4)
            results[vkey]["mean_0841_cldice"] = round(float(np.mean([x["cldice_cv"] for x in g0841])), 4)
        if g1447:
            results[vkey]["mean_1447_auc"] = round(float(np.mean([x["roc_auc_mask"] for x in g1447])), 4)
            results[vkey]["mean_1447_cldice"] = round(float(np.mean([x["cldice_cv"] for x in g1447])), 4)

    # 1. reader_v3_q4fft anchor
    cm = _load_villa_reader(reader_v3_ckpt, device)
    pred_cache["reader_v3_q4fft"] = {}
    for uname, udata in loaded_units.items():
        rev = udata["canonical_dir"] == "REV"
        p_map, _ = infer_flat_stack(cm, udata["stack"], device, reverse_z=rev, q4_align=True, anchors=udata["anchors"])
        pred_cache["reader_v3_q4fft"][uname] = p_map
    _record("reader_v3_q4fft", {"q4_align": True})
    del cm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Adapters (Wave-2 T3-2 baseline + Wave-3 AdapterV2 single & 4-way D4 TTA)
    for akey, (adp, arch_kind) in adapters.items():
        pred_cache[akey] = {}
        for uname, udata in loaded_units.items():
            rev = udata["canonical_dir"] == "REV"
            if arch_kind == "v2":
                pred_cache[akey][uname] = infer_adapter_v2_flat_stack(
                    adp,
                    encoder,
                    extract_teacher_pyramid,
                    normalizer,
                    udata["stack"],
                    udata["anchors"],
                    device,
                    sampler=sampler,
                    target_depth_ctx=48,
                    reverse_z=rev,
                    patch_xy=128,
                    overlap=0.5,
                    batch_size=8,
                    d4_tta=False,
                )
            else:
                pred_cache[akey][uname] = infer_adapter_flat_stack(
                    adp,
                    encoder,
                    sampler,
                    normalizer,
                    udata["stack"],
                    udata["anchors"],
                    device,
                    mode="flat_physical256",
                    reverse_z=rev,
                    patch_xy=128,
                    overlap=0.5,
                    batch_size=16,
                    d4_tta=False,
                )
        _record(akey, {"arch_kind": arch_kind, "d4_tta": False})

    # 4-way D4 TTA on primary Wave-3 adapter
    adp_p, arch_p = adapters[primary_adp_key]
    tta_key = f"{primary_adp_key}_tta"
    pred_cache[tta_key] = {}
    for uname, udata in loaded_units.items():
        rev = udata["canonical_dir"] == "REV"
        if arch_p == "v2":
            pred_cache[tta_key][uname] = infer_adapter_v2_flat_stack(
                adp_p,
                encoder,
                extract_teacher_pyramid,
                normalizer,
                udata["stack"],
                udata["anchors"],
                device,
                sampler=sampler,
                target_depth_ctx=48,
                reverse_z=rev,
                patch_xy=128,
                overlap=0.5,
                batch_size=8,
                d4_tta=True,
            )
        else:
            pred_cache[tta_key][uname] = infer_adapter_flat_stack(
                adp_p,
                encoder,
                sampler,
                normalizer,
                udata["stack"],
                udata["anchors"],
                device,
                mode="flat_physical256",
                reverse_z=rev,
                patch_xy=128,
                overlap=0.5,
                batch_size=16,
                d4_tta=True,
            )
    _record(tta_key, {"arch_kind": arch_p, "d4_tta": True})

    # 3. Unified M=2 FusionV2 variants (blend=0.0, blend=0.20, TTA collaborator)
    fus_b0 = build_wave3_fusion_v2(collab_blend_weight=0.0)
    fus_b20 = build_wave3_fusion_v2(collab_blend_weight=0.20)
    for fkey in ("w3_fusion_v2_b0", "w3_fusion_v2_b20", "w3_fusion_v2_b0_tta"):
        pred_cache[fkey] = {}

    for uname, udata in loaded_units.items():
        rev = udata["canonical_dir"] == "REV"
        slab17 = _center_window_17(udata["stack"], depth=17, reverse=rev)
        p_rv3 = pred_cache["reader_v3_q4fft"][uname]
        p_adp = pred_cache[primary_adp_key][uname]
        p_tta = pred_cache[tta_key][uname]
        pred_cache["w3_fusion_v2_b0"][uname], _ = apply_fusion_v2_2d(
            fus_b0, p_rv3, p_adp, slab17, udata["anchors"], use_tear_rim=True, device=device
        )
        pred_cache["w3_fusion_v2_b20"][uname], _ = apply_fusion_v2_2d(
            fus_b20, p_rv3, p_adp, slab17, udata["anchors"], use_tear_rim=True, device=device
        )
        pred_cache["w3_fusion_v2_b0_tta"][uname], _ = apply_fusion_v2_2d(
            fus_b0, p_rv3, p_tta, slab17, udata["anchors"], use_tear_rim=True, device=device
        )

    _record("w3_fusion_v2_b0", {"fusion": "FusionV2_M2_b0_tear"})
    _record("w3_fusion_v2_b20", {"fusion": "FusionV2_M2_b20_tear"})
    _record("w3_fusion_v2_b0_tta", {"fusion": "FusionV2_M2_b0_tta_tear"})

    # 4. Paired 512-px bootstrap 95% CIs vs reader_v3_q4fft and vs t3_2_flat_swa
    for vkey in results:
        if vkey != "reader_v3_q4fft":
            ci_map: dict[str, Any] = {}
            for uname in ("0841_w00", "1447_w058"):
                if uname in loaded_units:
                    ud = loaded_units[uname]
                    ci_map[uname] = tile_bootstrap_auc_diff(
                        pred_cache[vkey][uname], pred_cache["reader_v3_q4fft"][uname], ud["pos"], ud["neg"], tile=512, samples=400, seed=42
                    )
            results[vkey]["paired_bootstrap_vs_reader_v3_q4fft"] = ci_map

    if "t3_2_flat_swa" in pred_cache and primary_adp_key in pred_cache and primary_adp_key != "t3_2_flat_swa":
        ci_adp: dict[str, Any] = {}
        for uname in ("0841_w00", "1447_w058"):
            if uname in loaded_units:
                ud = loaded_units[uname]
                ci_adp[uname] = tile_bootstrap_auc_diff(
                    pred_cache[primary_adp_key][uname], pred_cache["t3_2_flat_swa"][uname], ud["pos"], ud["neg"], tile=512, samples=400, seed=42
                )
        results[primary_adp_key]["paired_bootstrap_vs_t3_2_flat_swa"] = ci_adp

    return results, pred_cache, loaded_units


def _render_wave3_visuals(
    loaded_units: dict[str, dict[str, Any]],
    pred_cache: dict[str, dict[str, np.ndarray]],
    primary_adp_key: str,
    out_png: Path,
) -> None:
    """Render side-by-side 5-column visual figure (`0841_w00` & `1447_w058`) with 1 mm scale bars."""
    units_show = [u for u in ("0841_w00", "1447_w058") if u in loaded_units]
    if not units_show:
        return
    tag = (
        "Wave 3C"
        if primary_adp_key == "t3_2_flat_swa"
        else ("Wave 3B" if primary_adp_key == "t3_2b_fast_swa" else "Wave 3")
    )
    if primary_adp_key == "t3_2_flat_swa":
        col3_key = "t3_2b_best_ema" if "t3_2b_best_ema" in pred_cache else (
            "t3_2b_fast_swa" if "t3_2b_fast_swa" in pred_cache else "t3_2_flat_swa_tta"
        )
        col3_title = (
            "T3-2b FastConv3D (best_ema step 1600)"
            if col3_key == "t3_2b_best_ema"
            else ("T3-2b FastConv3D (SWA)" if col3_key == "t3_2b_fast_swa" else "Fused T3-2 SO(2) (D4 TTA)")
        )
        col4_title = "Fused T3-2 SO(2) (flat_physical256)"
    else:
        col3_key = "t3_2_flat_swa"
        col3_title = "Wave-2 T3-2 (flat_physical256)"
        col4_title = f"{tag} {primary_adp_key}"
    cols = [
        ("Raw CT (Center)", None),
        ("reader_v3_q4fft (LS0.5 Rescaled)", "reader_v3_q4fft"),
        (col3_title, col3_key),
        (col4_title, primary_adp_key),
        (f"{tag} M=2 FusionV2 (tear-rim)", "w3_fusion_v2_b0"),
    ]
    fig, axes = plt.subplots(len(units_show), len(cols), figsize=(21.0, 4.4 * len(units_show)), dpi=150)
    axes = np.atleast_2d(axes)
    fig.patch.set_facecolor("#111317")

    for r_idx, uname in enumerate(units_show):
        ud = loaded_units[uname]
        stack = ud["stack"]
        pos = ud["pos"]
        h, w = pos.shape
        # Pick the densest 512x512 ink crop for crisp letterform comparison.
        crop = min(512, h, w)
        best_sum, by, bx = -1, 0, 0
        for y0 in range(0, max(1, h - crop + 1), 128):
            for x0 in range(0, max(1, w - crop + 1), 128):
                s = int(pos[y0 : y0 + crop, x0 : x0 + crop].sum())
                if s > best_sum:
                    best_sum, by, bx = s, y0, x0

        mid_ct = stack[stack.shape[0] // 2, by : by + crop, bx : bx + crop]
        bar_1mm = max(8, int(round(1000.0 / max(float(ud["voxel_um"]), 1.0))))
        for c_idx, (title, pkey) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            if pkey is None:
                p1, p99 = np.percentile(mid_ct, [1.0, 99.5])
                ax.imshow(mid_ct, cmap="gray", vmin=float(p1), vmax=float(max(p99, p1 + 1.0)))
                ax.plot([16, 16 + min(bar_1mm, crop // 3)], [crop - 18, crop - 18], color="#00e5ff", linewidth=3.0)
                ax.text(16, crop - 28, "1 mm", color="#00e5ff", fontsize=8.5, fontweight="bold")
            elif pkey in pred_cache and uname in pred_cache[pkey]:
                pm = pred_cache[pkey][uname][by : by + crop, bx : bx + crop]
                if pkey == "reader_v3_q4fft":
                    pm = rescale_ls05_prob(pm)
                ax.imshow(np.clip(pm, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
            else:
                ax.set_facecolor("#181b22")
                ax.text(0.5, 0.5, "N/A", color="#bd93f9", ha="center", va="center", transform=ax.transAxes)
            if r_idx == 0:
                ax.set_title(title, color="#f8f8f2", fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(uname, color="#8be9fd", fontsize=10.0, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#44475a")

    fig.suptitle(
        "Phase 3 Wave 3 — Unseen Scroll Zero-Shot Ink Comparison (Rescaled LS=0.5 | Single-Checkpoint AdapterV2 | M=2 FusionV2)",
        color="#f8f8f2",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def _eval_track_a_wave3(
    reader_v3_ckpt: Path,
    adapters: dict[str, tuple[nn.Module, str]],
    encoder: nn.Module,
    normalizer: PhysicsRadiometricNormalizer,
    device: torch.device,
    *,
    stage: str,
    primary_adp_key: str,
    max_cubes_per_scroll: int = 16,
    force_valid_box: bool | None = None,
) -> dict[str, Any]:
    """Run Turn-4 Track-A 32-cube evaluation with live A100 end-to-end timing and `H4A-4` splat audit."""
    from colab_eval_phase2 import _load_villa_reader

    repo_dir = BENCH_ROOT / "incrop-3d-ink"
    data_dir = BENCH_ROOT / "incrop_data"
    if not (repo_dir / "incrop_3d_ink.py").is_file() or not data_dir.exists():
        return {"skipped": "incrop-3d-ink data not staged"}

    for p in (repo_dir, repo_dir / "benchmark"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import benchmark as incrop_bench
    import incrop_3d_ink as tool
    from vesuvius.ink_detection.volume_io import open_volume

    strips = json.loads((repo_dir / "benchmark" / "strips.json").read_text(encoding="utf-8"))
    surface_model = tool.load_surface_model(
        repo_dir / "weights" / "atlas-mini-h.safetensors",
        backbone=repo_dir / "weights" / "dinovol_teacher_backbone.pt",
    )

    cube_cache: dict[str, list[dict[str, Any]]] = {}
    strip_gt: dict[str, Any] = {}
    atlas_times: dict[str, float] = {}
    sheet_counts: dict[str, list[int]] = {}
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
        counts_s: list[int] = []
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_surf_0 = time.perf_counter()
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
            counts_s.append(count)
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
                    "mask_np": msk_k.detach().cpu().numpy().astype(bool),
                    "stacks_u8": stacks_u8,
                    "band_3d": band_3d,
                    "normal_3d": normal_3d,
                }
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        atlas_times[scroll_name] = time.perf_counter() - t_surf_0
        cube_cache[scroll_name] = entries
        sheet_counts[scroll_name] = counts_s
        print(
            f"[p3w3-3d] Extracted {len(entries)} cubes for {scroll_name} "
            f"(mean K={np.mean(counts_s):.1f}, atlas+split={atlas_times[scroll_name] / max(len(entries), 1):.2f}s/c)",
            flush=True,
        )

    del surface_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Precompute CT-only unsupervised + GT bandmax4 + anti-bleed ray caches ONCE per cube.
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

    def _score_scroll_3d(label_key: str, scroll_name: str, entries: list[dict[str, Any]], pred_3d_list: list[np.ndarray], sec_per_cube: float) -> dict[str, Any]:
        gt_scores, gt_labels = [], []
        unsup_sheet_e, unsup_air_spill = [], []
        ab_recto, ab_nbr, ab_air = [], [], []
        ab_adap_air, ab_air_cov, ab_dgap_std = [], [], []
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
                r_auc, nbr_b, air_s, adap_a, air_c, dgap_s = score_antibleed_extended_from_cache(pred_3d, sc["ab"])
                if r_auc is not None:
                    ab_recto.append(float(r_auc))
                if nbr_b is not None:
                    ab_nbr.append(float(nbr_b))
                if air_s is not None:
                    ab_air.append(float(air_s))
                if adap_a is not None:
                    ab_adap_air.append(float(adap_a))
                if air_c is not None:
                    ab_air_cov.append(float(air_c))
                if dgap_s is not None:
                    ab_dgap_std.append(float(dgap_s))

        auc_3d = float(roc_auc(np.concatenate(gt_labels).astype(np.int32), np.concatenate(gt_scores))) if gt_scores else 0.5
        out = {
            "cubes_evaluated": len(entries),
            "auc_3d_bandmax4": round(auc_3d, 4),
            "sec_per_cube": round(float(sec_per_cube), 2),
            "elai_recto_auc": round(float(np.mean(ab_recto)), 4) if ab_recto else None,
            "elai_nbr_bleed": round(float(np.mean(ab_nbr)), 4) if ab_nbr else None,
            "elai_air_spill": round(float(np.mean(ab_air)), 4) if ab_air else None,
            "elai_adaptive_air_spill": round(float(np.mean(ab_adap_air)), 4) if ab_adap_air else None,
            "elai_air_ray_coverage": round(float(np.mean(ab_air_cov)), 4) if ab_air_cov else None,
            "elai_local_dgap_std_vx": round(float(np.mean(ab_dgap_std)), 4) if ab_dgap_std else None,
            "hessian_sheet_energy": round(float(np.mean(unsup_sheet_e)), 4) if unsup_sheet_e else None,
            "hessian_air_spill": round(float(np.mean(unsup_air_spill)), 4) if unsup_air_spill else None,
        }
        print(
            f"[p3w3-3d] {label_key:42s} | {scroll_name:9s} | 3D-AUC={auc_3d:.4f} | "
            f"recto={out['elai_recto_auc']} | nbr={out['elai_nbr_bleed']} | "
            f"air={out['elai_air_spill']} | adapAir={out['elai_adaptive_air_spill']} | "
            f"H={out['hessian_sheet_energy']} | {sec_per_cube:.2f}s/c",
            flush=True,
        )
        return out

    # Step 1: GPU-batched native 384x384 reader-v3 inference (+ valid_box A/B/C & pruning timing audit).
    cm_rv3 = _load_villa_reader(reader_v3_ckpt, device)
    sheet_probs: dict[str, dict[str, list[list[np.ndarray]]]] = {}
    stage_timings: dict[str, dict[str, float]] = {s: {} for s in cube_cache}

    if stage == "w3_c":
        vb_specs: tuple[tuple[str, str], ...] = (("dynamic", "reader_v3_vbDynamic"),)
    elif stage == "w3_b":
        vb_specs = (
            ("false", "reader_v3_vbFalse"),
            ("true", "reader_v3_vbTrue"),
            ("dynamic", "reader_v3_vbDynamic"),
        )
    elif stage == "w3_0" or force_valid_box is None:
        vb_specs = (("false", "reader_v3_vbFalse"), ("true", "reader_v3_vbTrue"))
    else:
        vb_specs = (("true", "reader_v3_vbTrue"),) if bool(force_valid_box) else (("false", "reader_v3_vbFalse"),)

    for vb_mode, rkey in vb_specs:
        sheet_probs[rkey] = {}
        for scroll_name, entries in cube_cache.items():
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            s_list = []
            for ent in entries:
                p_list, _ = infer_reader_v3_cube_sheets_batched(
                    cm_rv3,
                    ent["stacks_u8"],
                    ent["mask_np"],
                    device,
                    canvas_size=384,
                    batch_size=16,
                    q4_align=True,
                    stats_over_valid_box=(vb_mode == "true"),
                    valid_box_mode=vb_mode,
                    min_valid_frac=0.0,
                )
                s_list.append(p_list)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            sheet_probs[rkey][scroll_name] = s_list
            stage_timings[scroll_name][f"{rkey}_s_per_cube"] = round(dt / max(len(entries), 1), 3)
            print(f"[p3w3-3d] Batched 384x384 {rkey} on {scroll_name}: {dt / max(len(entries), 1):.2f} s/cube", flush=True)

    # Quick 4-cube tiny-shard pruning timing check (min_valid_frac=0.04) on W3-0.
    if stage == "w3_0":
        for scroll_name, entries in cube_cache.items():
            sub_e = entries[: min(4, len(entries))]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ent in sub_e:
                infer_reader_v3_cube_sheets_batched(
                    cm_rv3,
                    ent["stacks_u8"],
                    ent["mask_np"],
                    device,
                    canvas_size=384,
                    batch_size=16,
                    q4_align=True,
                    stats_over_valid_box=False,
                    min_valid_frac=0.04,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            stage_timings[scroll_name]["rv3_pruned04_s_per_cube"] = round((time.perf_counter() - t0) / max(len(sub_e), 1), 3)

    del cm_rv3
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Decide winning reader-v3 valid_box mode via quick GPU std 3D-AUC comparison when multiple modes were evaluated.
    if len(vb_specs) > 1:
        vb_aucs: dict[str, dict[str, float]] = {m: {} for m, _ in vb_specs}
        for vb_mode, rk in vb_specs:
            for scroll_name, entries in cube_cache.items():
                p3d_l = [
                    splat_std_cube_torch(
                        sheet_probs[rk][scroll_name][i],
                        ent["points_np"],
                        ent["normals_np"],
                        ent["mask_np"],
                        tool.SIDE,
                        rescale_ls05=True,
                        device=device,
                        return_numpy=True,
                    )
                    for i, ent in enumerate(entries)
                ]
                gt_s, gt_y = [], []
                for sc, p3d in zip(score_cache[scroll_name], p3d_l):
                    if sc["q_band9"] is not None:
                        qb = sc["q_band9"]
                        gt_s.append(p3d[qb[..., 0], qb[..., 1], qb[..., 2]].max(axis=1))
                        gt_y.append(sc["y_loc_u8"])
                vb_aucs[vb_mode][scroll_name] = float(roc_auc(np.concatenate(gt_y).astype(np.int32), np.concatenate(gt_s)))

        tol_reg = 0.0025 if stage == "w3_b" else 0.0020
        mode_prio = {"dynamic": 2, "true": 1, "false": 0}
        eligible: list[tuple[float, int, str, str]] = []
        ref_f = vb_aucs.get("false", {})
        for vb_mode, rk in vb_specs:
            mean_m = float(np.mean(list(vb_aucs[vb_mode].values())))
            no_reg = all(vb_aucs[vb_mode][s] >= ref_f[s] - tol_reg for s in ref_f) if (vb_mode != "false" and ref_f) else True
            if no_reg:
                eligible.append((mean_m, mode_prio.get(vb_mode, 0), vb_mode, rk))
        eligible.sort(reverse=True)
        best_valid_box_mode = eligible[0][2]
        win_rv3_key = eligible[0][3]
        best_valid_box = best_valid_box_mode == "true"
        print(
            f"[p3w3-vb] tifxyz_robust valid_box audit (rescaled std 3D-AUC): "
            f"{ {m: {s: round(v, 4) for s, v in d.items()} for m, d in vb_aucs.items()} } -> "
            f"selected valid_box_mode={best_valid_box_mode!r} ({win_rv3_key})",
            flush=True,
        )
    else:
        best_valid_box_mode, win_rv3_key = vb_specs[0]
        best_valid_box = best_valid_box_mode == "true"

    # Step 2: Cube-once 256^3 pure-SSL teacher + independent per-adapter SingleKernel mega-batched timing.
    sk_sampler = SingleKernelCubePyramidSampler().to(device).eval()
    adp_only = {k: v[0] for k, v in adapters.items()}
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.bfloat16)
    for akey in adp_only:
        sheet_probs[akey] = {}

    fused_so2_audit: dict[str, Any] = {}
    if stage == "w3_c" and "t3_2_flat_swa" in adp_only:
        t32_mod = adp_only["t3_2_flat_swa"]
        stem_t32 = getattr(t32_mod, "stem_3d", None)
        if stem_t32 is not None and hasattr(stem_t32, "use_fused_eval"):
            low_vram_a = device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 30 * (1024**3)
            for scroll_name, entries in cube_cache.items():
                if not entries:
                    continue
                ent0 = entries[0]
                cube_t = torch.from_numpy(np.ascontiguousarray(ent0["raw_u8"], dtype=np.float32)).to(device)
                cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
                pyr0 = extract_teacher_pyramid(encoder, cube_norm, amp_dtype)
                try:
                    stem_t32.use_fused_eval = False
                    p_unfus, ti_unfus = infer_adapter_v2_cube_sheets_batched(
                        t32_mod,
                        None,
                        normalizer,
                        ent0["raw_u8"],
                        ent0["points_np"],
                        ent0["normals_np"],
                        ent0["mask_np"],
                        ent0["stacks_u8"],
                        ent0["anchors"],
                        device,
                        sampler=sk_sampler,
                        teacher_pyr=pyr0,
                        patch_xy=128,
                        overlap=0.5,
                        tile_batch=(6 if low_vram_a else 12),
                        min_valid_frac=0.0,
                        amp_dtype=amp_dtype,
                        return_timings=True,
                    )
                    stem_t32.use_fused_eval = True
                    p_fus, ti_fus = infer_adapter_v2_cube_sheets_batched(
                        t32_mod,
                        None,
                        normalizer,
                        ent0["raw_u8"],
                        ent0["points_np"],
                        ent0["normals_np"],
                        ent0["mask_np"],
                        ent0["stacks_u8"],
                        ent0["anchors"],
                        device,
                        sampler=sk_sampler,
                        teacher_pyr=pyr0,
                        patch_xy=128,
                        overlap=0.5,
                        tile_batch=(24 if low_vram_a else 32),
                        min_valid_frac=0.0,
                        amp_dtype=amp_dtype,
                        return_timings=True,
                    )
                finally:
                    stem_t32.use_fused_eval = True
                diffs = [
                    np.abs(a - b)[m]
                    for a, b, m in zip(p_unfus, p_fus, ent0["mask_np"])
                    if np.any(m)
                ]
                all_d = np.concatenate(diffs) if diffs else np.zeros(1, dtype=np.float32)
                un_s = float(ti_unfus["adapter_s"])
                fu_s = float(ti_fus["adapter_s"])
                fused_so2_audit[scroll_name] = {
                    "unfused_s": round(un_s, 3),
                    "fused_s": round(fu_s, 3),
                    "speedup_x": round(un_s / max(fu_s, 1e-6), 2),
                    "max_abs_prob_diff": round(float(all_d.max()), 5),
                    "mean_abs_prob_diff": round(float(all_d.mean()), 6),
                    "n_sheets": len(ent0["stacks_u8"]),
                    "n_tiles": int(ti_fus["n_tiles"]),
                }
                print(
                    f"[p3w3c-audit] Fused SteerableSO2 vs Unfused on {scroll_name} cube 0: "
                    f"{un_s:.2f}s -> {fu_s:.2f}s ({un_s / max(fu_s, 1e-6):.2f}x) | "
                    f"mean|dp|={float(all_d.mean()):.6f} | max|dp|={float(all_d.max()):.5f}",
                    flush=True,
                )
                del cube_t, cube_norm, pyr0
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for scroll_name, entries in cube_cache.items():
        per_adp: dict[str, list[list[np.ndarray]]] = {k: [] for k in adp_only}
        t_teacher_tot = 0.0
        t_adp_by_key: dict[str, float] = {k: 0.0 for k in adp_only}
        for ent in entries:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_t0 = time.perf_counter()
            cube_t = torch.from_numpy(np.ascontiguousarray(ent["raw_u8"], dtype=np.float32)).to(device)
            cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
            pyr = extract_teacher_pyramid(encoder, cube_norm, amp_dtype)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_teacher_tot += time.perf_counter() - t_t0

            low_vram = device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 30 * (1024**3)
            for akey, adp_mod in adp_only.items():
                if has_fast_eval_stem(adp_mod):
                    tb_eff = 24 if low_vram else 32
                else:
                    tb_eff = 6 if low_vram else 12
                p_list, t_info = infer_adapter_v2_cube_sheets_batched(
                    adp_mod,
                    None,
                    normalizer,
                    ent["raw_u8"],
                    ent["points_np"],
                    ent["normals_np"],
                    ent["mask_np"],
                    ent["stacks_u8"],
                    ent["anchors"],
                    device,
                    sampler=sk_sampler,
                    teacher_pyr=pyr,
                    patch_xy=128,
                    overlap=0.5,
                    tile_batch=tb_eff,
                    min_valid_frac=0.0,
                    amp_dtype=amp_dtype,
                    return_timings=True,
                )
                t_adp_by_key[akey] += float(t_info["adapter_s"])
                per_adp[akey].append(p_list)
            del cube_t, cube_norm, pyr

        n_c = max(len(entries), 1)
        for akey in adp_only:
            sheet_probs[akey][scroll_name] = per_adp[akey]
            stage_timings[scroll_name][f"adapter_{akey}_s_per_cube"] = round(t_adp_by_key[akey] / n_c, 3)
        stage_timings[scroll_name]["atlas_split_s_per_cube"] = round(atlas_times[scroll_name] / n_c, 3)
        stage_timings[scroll_name]["teacher_cube_once_s_per_cube"] = round(t_teacher_tot / n_c, 3)
        stage_timings[scroll_name]["adapter_megabatch_s_per_cube"] = stage_timings[scroll_name][
            f"adapter_{primary_adp_key}_s_per_cube"
        ]
        per_str = ", ".join(f"{k}={t_adp_by_key[k] / n_c:.2f}s/c" for k in adp_only)
        print(
            f"[p3w3-3d] Cube-once SSL ({t_teacher_tot / n_c:.2f}s/c) + Independent Adapters ({per_str}) on {scroll_name}",
            flush=True,
        )

    # Step 3: M=2 CalibratedMultiReaderFusionV2 (+ compute_tear_rim_suppression) on winning reader-v3 + primary adapter.
    fus_specs: list[tuple[str, str, float, bool]] = [
        ("fusion_v2_b0", primary_adp_key, 0.0, True),
        ("fusion_v2_b20", primary_adp_key, 0.20, True),
        ("fusion_v2_notear", primary_adp_key, 0.0, False),
    ]
    if stage == "w3_b" and "t3_2_flat_swa" in adp_only and primary_adp_key != "t3_2_flat_swa":
        fus_specs.append(("fusion_v2_t32ref_b20", "t3_2_flat_swa", 0.20, True))
    if stage == "w3_c" and "t3_2b_best_ema" in adp_only and primary_adp_key != "t3_2b_best_ema":
        fus_specs.append(("fusion_v2_t32b_ema_b20", "t3_2b_best_ema", 0.20, True))
    for fkey, _, _, _ in fus_specs:
        sheet_probs[fkey] = {}

    for scroll_name, entries in cube_cache.items():
        for fkey, adp_src_key, b_w, use_tr in fus_specs:
            fmod = build_wave3_fusion_v2(collab_blend_weight=b_w)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            c_list = []
            for c_idx, ent in enumerate(entries):
                p_f, _ = apply_fusion_v2_cube_sheets(
                    fmod,
                    sheet_probs[win_rv3_key][scroll_name][c_idx],
                    sheet_probs[adp_src_key][scroll_name][c_idx],
                    ent["stacks_u8"],
                    ent["mask_np"],
                    ent["points_np"],
                    ent["anchors"],
                    vol_shape_zyx=(tool.SIDE, tool.SIDE, tool.SIDE),
                    use_tear_rim=use_tr,
                    device=device,
                )
                c_list.append(p_f)
            if device.type == "cuda":
                torch.cuda.synchronize()
            sheet_probs[fkey][scroll_name] = c_list
            if fkey == "fusion_v2_b0":
                stage_timings[scroll_name]["fusion_tear_s_per_cube"] = round((time.perf_counter() - t0) / max(len(entries), 1), 3)

    # Step 4: Splat evaluation reusing prepared rank-preserving cubes + GPU std splat + 3D CT-air gate.
    active_presets = WAVE3B_SPLAT_PRESETS if stage in ("w3_b", "w3_c") else WAVE3_SPLAT_PRESETS
    candidate_reader_order = (
        "reader_v3_vbFalse",
        "reader_v3_vbTrue",
        "reader_v3_vbDynamic",
        "t3_2_flat_swa",
        "w3_1_adapter_v2_swa",
        "t3_2b_best_ema",
        "t3_2b_fast_swa",
        "fusion_v2_b0",
        "fusion_v2_b20",
        "fusion_v2_notear",
        "fusion_v2_t32ref_b20",
        "fusion_v2_t32b_ema_b20",
    )
    eval_readers = [k for k in candidate_reader_order if k in sheet_probs]
    track_a_out: dict[str, Any] = {
        "best_valid_box": best_valid_box,
        "best_valid_box_mode": best_valid_box_mode,
        "winning_reader_v3_key": win_rv3_key,
        "primary_adapter_key": primary_adp_key,
        "mean_sheets_per_cube": {s: round(float(np.mean(v)), 2) for s, v in sheet_counts.items()},
        "stage_timings": stage_timings,
        "fused_so2_real_ct_audit": fused_so2_audit,
        "results": {},
    }

    def _compute_total_sec(rkey: str, scroll_name: str, splat_s: float) -> float:
        st = stage_timings[scroll_name]
        base = st["atlas_split_s_per_cube"] + splat_s
        if rkey.startswith("reader_v3_"):
            return base + st.get(f"{rkey}_s_per_cube", 0.0)
        if rkey in adp_only:
            return base + st["teacher_cube_once_s_per_cube"] + st.get(f"adapter_{rkey}_s_per_cube", st["adapter_megabatch_s_per_cube"])
        if rkey == "fusion_v2_t32ref_b20":
            adp_s = st.get("adapter_t3_2_flat_swa_s_per_cube", st["adapter_megabatch_s_per_cube"])
        elif rkey == "fusion_v2_t32b_ema_b20":
            adp_s = st.get("adapter_t3_2b_best_ema_s_per_cube", st["adapter_megabatch_s_per_cube"])
        else:
            adp_s = st["adapter_megabatch_s_per_cube"]
        return (
            base
            + st["teacher_cube_once_s_per_cube"]
            + st.get(f"{win_rv3_key}_s_per_cube", 0.0)
            + adp_s
            + st.get("fusion_tear_s_per_cube", 0.0)
        )

    for rkey in eval_readers:
        for pname in active_presets:
            track_a_out["results"][f"{rkey}__{pname}"] = {"reader": rkey, "splat_mode": pname, "scrolls": {}}

    if stage in ("w3_b", "w3_c"):
        # Fast GPU path: compute std (raw + rescaled), H4A-4 prep/apply, and all soft-floor air-gated blends once per cube!
        non_std_presets = [p for p in active_presets if p != "std"]
        for scroll_name, entries in cube_cache.items():
            p3d_by_rp: dict[tuple[str, str], list[np.ndarray]] = {
                (r, p): [] for r in eval_readers for p in active_presets
            }
            prep_t_tot = 0.0
            gate_t_tot = 0.0
            std_t_by_r: dict[str, float] = {r: 0.0 for r in eval_readers}
            apply_t_by_r: dict[str, float] = {r: 0.0 for r in eval_readers}

            for c_idx, ent in enumerate(entries):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tp0 = time.perf_counter()
                prep = prepare_rank_preserving_cube(
                    ent["points_np"],
                    ent["normals_np"],
                    ent["mask_np"],
                    ent["stacks_u8"],
                    ent["raw_u8"],
                    anchors=ent["anchors"],
                    band_3d=ent["band_3d"],
                    normal_3d=ent["normal_3d"],
                    splat_offsets=(-3, 3),
                    normal_step=0.5,
                    chunk_size=4,
                    device=device,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                prep_t_tot += time.perf_counter() - tp0

                tg0 = time.perf_counter()
                unique_gates: dict[tuple[float, float], torch.Tensor] = {}
                for pname in non_std_presets:
                    pcfg = active_presets[pname]
                    gkey = (float(pcfg.get("air_suppress", 0.0)), float(pcfg.get("tau_shift_sigma", -0.10)))
                    if gkey[0] > 0.0 and gkey not in unique_gates:
                        unique_gates[gkey] = compute_voxel_papyrus_gate_3d(
                            ent["raw_u8"],
                            ent["anchors"],
                            air_suppress=gkey[0],
                            tau_shift_sigma=gkey[1],
                            device=device,
                        )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                gate_t_tot += (time.perf_counter() - tg0) / max(len(unique_gates), 1)

                for rkey in eval_readers:
                    probs_r = sheet_probs[rkey][scroll_name][c_idx]
                    is_rv3 = rkey.startswith("reader_v3_")

                    ts0 = time.perf_counter()
                    std_raw_t = splat_std_cube_torch(
                        probs_r,
                        ent["points_np"],
                        ent["normals_np"],
                        ent["mask_np"],
                        tool.SIDE,
                        rescale_ls05=False,
                        device=device,
                        return_numpy=False,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    std_t_by_r[rkey] += time.perf_counter() - ts0
                    p3d_by_rp[(rkey, "std")].append(std_raw_t.detach().cpu().numpy().astype(np.float32, copy=False))

                    if is_rv3:
                        std_blend_t = splat_std_cube_torch(
                            probs_r,
                            ent["points_np"],
                            ent["normals_np"],
                            ent["mask_np"],
                            tool.SIDE,
                            rescale_ls05=True,
                            device=device,
                            return_numpy=False,
                        )
                    else:
                        std_blend_t = std_raw_t

                    ta0 = time.perf_counter()
                    t4_t = apply_prepared_rank_preserving_cube(
                        prep,
                        probs_r,
                        rescale_ls05=is_rv3,
                        return_numpy=False,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    apply_t_by_r[rkey] += time.perf_counter() - ta0

                    for pname in non_std_presets:
                        pcfg = active_presets[pname]
                        alpha = float(pcfg.get("alpha_t4", 1.0))
                        s_air = float(pcfg.get("air_suppress", 0.0))
                        t_shift = float(pcfg.get("tau_shift_sigma", -0.10))
                        vol_t = t4_t if alpha >= 1.0 else (alpha * t4_t + (1.0 - alpha) * std_blend_t)
                        if s_air > 0.0:
                            vol_t = vol_t * unique_gates[(s_air, t_shift)]
                        p3d_by_rp[(rkey, pname)].append(
                            vol_t.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32, copy=False)
                        )
                    del std_raw_t, std_blend_t, t4_t
                del prep, unique_gates

            n_c = max(len(entries), 1)
            stage_timings[scroll_name]["t4_default_prep_s_per_cube"] = round(prep_t_tot / n_c, 3)
            stage_timings[scroll_name]["std_gpu_s_per_cube"] = round(std_t_by_r[eval_readers[0]] / n_c, 3)
            for rkey in eval_readers:
                std_s = std_t_by_r[rkey] / n_c
                track_a_out["results"][f"{rkey}__std"]["scrolls"][scroll_name] = _score_scroll_3d(
                    f"{rkey}__std", scroll_name, entries, p3d_by_rp[(rkey, "std")], _compute_total_sec(rkey, scroll_name, std_s)
                )
                for pname in non_std_presets:
                    pcfg = active_presets[pname]
                    alpha = float(pcfg.get("alpha_t4", 1.0))
                    s_air = float(pcfg.get("air_suppress", 0.0))
                    splat_s = (
                        (prep_t_tot + apply_t_by_r[rkey]) / n_c
                        + (std_s if alpha < 1.0 else 0.0)
                        + (gate_t_tot / n_c if s_air > 0.0 else 0.0)
                    )
                    track_a_out["results"][f"{rkey}__{pname}"]["scrolls"][scroll_name] = _score_scroll_3d(
                        f"{rkey}__{pname}",
                        scroll_name,
                        entries,
                        p3d_by_rp[(rkey, pname)],
                        _compute_total_sec(rkey, scroll_name, splat_s),
                    )
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        # 4A. Reference `std` splat (Wave-3 W3-0 / W3-1 exact path).
        for rkey in eval_readers:
            for scroll_name, entries in cube_cache.items():
                t0 = time.perf_counter()
                p3d_list = [
                    _splat_std_cube(
                        sheet_probs[rkey][scroll_name][i],
                        ent["points_np"],
                        ent["normals_np"],
                        ent["mask_np"],
                        tool.SIDE,
                    )
                    for i, ent in enumerate(entries)
                ]
                splat_s = (time.perf_counter() - t0) / max(len(entries), 1)
                sec_c = _compute_total_sec(rkey, scroll_name, splat_s)
                track_a_out["results"][f"{rkey}__std"]["scrolls"][scroll_name] = _score_scroll_3d(
                    f"{rkey}__std", scroll_name, entries, p3d_list, sec_c
                )

        # 4B. Turn-4 `H4A-4` rank-preserving splat (`t4_default` & `t4_compact`) — prepared ONCE per cube, applied to all readers!
        for pname in ("t4_default", "t4_compact"):
            pcfg = WAVE3_SPLAT_PRESETS[pname]
            for scroll_name, entries in cube_cache.items():
                p3d_by_reader: dict[str, list[np.ndarray]] = {r: [] for r in eval_readers}
                prep_t_tot = 0.0
                apply_t_by_reader: dict[str, float] = {r: 0.0 for r in eval_readers}

                for c_idx, ent in enumerate(entries):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    tp0 = time.perf_counter()
                    prep = prepare_rank_preserving_cube(
                        ent["points_np"],
                        ent["normals_np"],
                        ent["mask_np"],
                        ent["stacks_u8"],
                        ent["raw_u8"],
                        anchors=ent["anchors"],
                        band_3d=ent["band_3d"],
                        normal_3d=ent["normal_3d"],
                        splat_offsets=pcfg["splat_offsets"],
                        normal_step=float(pcfg["normal_step"]),
                        chunk_size=int(pcfg["chunk_size"]),
                        device=device,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    prep_t_tot += time.perf_counter() - tp0

                    for rkey in eval_readers:
                        ta0 = time.perf_counter()
                        vol = apply_prepared_rank_preserving_cube(
                            prep,
                            sheet_probs[rkey][scroll_name][c_idx],
                            rescale_ls05=rkey.startswith("reader_v3_"),
                            return_numpy=True,
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        apply_t_by_reader[rkey] += time.perf_counter() - ta0
                        p3d_by_reader[rkey].append(vol)
                    del prep

                n_c = max(len(entries), 1)
                stage_timings[scroll_name][f"{pname}_prep_s_per_cube"] = round(prep_t_tot / n_c, 3)
                for rkey in eval_readers:
                    splat_s = (prep_t_tot + apply_t_by_reader[rkey]) / n_c
                    sec_c = _compute_total_sec(rkey, scroll_name, splat_s)
                    track_a_out["results"][f"{rkey}__{pname}"]["scrolls"][scroll_name] = _score_scroll_3d(
                        f"{rkey}__{pname}", scroll_name, entries, p3d_by_reader[rkey], sec_c
                    )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # Compute delta_3d_auc_vs_std for every non-std splat preset.
    for rkey in eval_readers:
        std_sc = track_a_out["results"][f"{rkey}__std"]["scrolls"]
        for pname in active_presets:
            if pname == "std":
                continue
            rec = track_a_out["results"][f"{rkey}__{pname}"]["scrolls"]
            for sname, sdict in rec.items():
                if sname in std_sc:
                    sdict["delta_3d_auc_vs_std"] = round(
                        float(sdict["auc_3d_bandmax4"]) - float(std_sc[sname]["auc_3d_bandmax4"]), 4
                    )

    # Compute end-to-end M=2 latency summary for fusion_v2_b0 + t4_default.
    for scroll_name in cube_cache:
        st = stage_timings[scroll_name]
        st["end_to_end_m2_t4_default_s_per_cube"] = round(
            track_a_out["results"]["fusion_v2_b0__t4_default"]["scrolls"][scroll_name]["sec_per_cube"], 2
        )

    return track_a_out


def evaluate_wave3_hard_gates(
    track_a: dict[str, Any],
    cal_0814: dict[str, Any],
    flat_res: dict[str, Any] | None = None,
    *,
    primary_adp_key: str = "w3_1_adapter_v2_swa",
) -> dict[str, Any]:
    """Evaluate all 8 Turn-4 hard promotion gates and select the winning Track-A configuration for Pilot v3."""
    res = track_a.get("results", {})
    splat_order = (
        "t4_default",
        "t4_air88",
        "t4_soft75_air88",
        "t4_soft50_air88",
        "t4_soft25_air90",
        "t4_compact",
    )
    candidates = [
        (rkey, pname)
        for rkey in ("fusion_v2_b0", "fusion_v2_b20", "fusion_v2_notear")
        for pname in splat_order
        if f"{rkey}__{pname}" in res
    ]
    intra_hn = cal_0814.get("intra_blank_hardneg", {})

    scored: list[tuple[int, float, str, str, dict[str, Any]]] = []
    for rkey, pname in candidates:
        sc = res[f"{rkey}__{pname}"]["scrolls"]
        s1447 = sc.get("PHerc1447", {})
        s0841 = sc.get("PHerc0841", {})
        if not s1447 or not s0841:
            continue
        hn_fpr = intra_hn.get(rkey, {}).get("fpr_05")
        gates = {
            "g1_1447_3d_auc_ge_0775": float(s1447["auc_3d_bandmax4"]) >= 0.775,
            "g2_0841_3d_auc_ge_0850": float(s0841["auc_3d_bandmax4"]) >= 0.850,
            "g3_delta_vs_std_ge_neg0003": (
                float(s1447.get("delta_3d_auc_vs_std", -1.0)) >= -0.003
                and float(s0841.get("delta_3d_auc_vs_std", -1.0)) >= -0.003
            ),
            "g4_elai_nbr_bleed_le_014": (
                s1447.get("elai_nbr_bleed") is not None and float(s1447["elai_nbr_bleed"]) <= 0.14
            ),
            "g5_elai_air_spill_le_018": (
                s1447.get("elai_air_spill") is not None and float(s1447["elai_air_spill"]) <= 0.18
            ),
            "g6_h_sheet_ge_092": (
                s1447.get("hessian_sheet_energy") is not None
                and s0841.get("hessian_sheet_energy") is not None
                and float(s1447["hessian_sheet_energy"]) >= 0.92
                and float(s0841["hessian_sheet_energy"]) >= 0.92
            ),
            "g7_intra_blank_fpr_le_0005": (hn_fpr is not None and float(hn_fpr) <= 0.005),
            "g8_latency_le_15s": (
                float(s1447["sec_per_cube"]) <= 15.0 and float(s0841["sec_per_cube"]) <= 15.0
            ),
        }
        n_pass = sum(int(v) for v in gates.values())
        mean_auc = 0.5 * (float(s1447["auc_3d_bandmax4"]) + float(s0841["auc_3d_bandmax4"]))
        adap_a = s1447.get("elai_adaptive_air_spill")
        h_air_14 = s1447.get("hessian_air_spill")
        h_air_08 = s0841.get("hessian_air_spill")
        ext_diag = {
            "g5b_adaptive_ct_air_spill_le_018": (
                adap_a is not None
                and float(adap_a) <= 0.18
                and h_air_14 is not None
                and float(h_air_14) <= 0.08
                and h_air_08 is not None
                and float(h_air_08) <= 0.08
            ),
            "elai_adaptive_air_spill_1447": adap_a,
            "hessian_air_spill_1447": h_air_14,
            "hessian_air_spill_0841": h_air_08,
        }
        scored.append((n_pass, mean_auc, rkey, pname, gates, ext_diag))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_n, best_auc, best_rkey, best_pname, best_gates, best_ext = (
        scored[0] if scored else (0, 0.0, "fusion_v2_b0", "t4_default", {}, {})
    )
    preset_meta = WAVE3B_SPLAT_PRESETS.get(best_pname, WAVE3_SPLAT_PRESETS.get(best_pname, {}))
    best_vb_mode = str(
        track_a.get("best_valid_box_mode", "true" if track_a.get("best_valid_box", False) else "false")
    )

    adp_flat_gate: dict[str, Any] = {}
    if flat_res and primary_adp_key in flat_res:
        f_adp = flat_res[primary_adp_key]
        m0841 = float(f_adp.get("mean_0841_auc", 0.0))
        m1447 = float(f_adp.get("mean_1447_auc", 0.0))
        cube_adp = res.get(f"{primary_adp_key}__std", {}).get("scrolls", {})
        c0841 = float(cube_adp.get("PHerc0841", {}).get("auc_3d_bandmax4", 0.0))
        c1447 = float(cube_adp.get("PHerc1447", {}).get("auc_3d_bandmax4", 0.0))
        gap_0841 = abs(m0841 - c0841)
        gap_1447 = abs(m1447 - c1447)
        adp_flat_gate = {
            "flat_0841_auc": m0841,
            "flat_1447_auc": m1447,
            "cube_0841_auc": c0841,
            "cube_1447_auc": c1447,
            "flat_vs_cube_gap_0841": round(gap_0841, 4),
            "flat_vs_cube_gap_1447": round(gap_1447, 4),
            "passes_flat_0841_ge_077": m0841 >= 0.77,
            "passes_flat_1447_ge_073": m1447 >= 0.73,
            "passes_cube_gap_le_0015": max(gap_0841, gap_1447) <= 0.015,
        }

    return {
        "best_config": {
            "fusion_key": best_rkey,
            "splat_key": best_pname,
            "stats_over_valid_box": (best_vb_mode == "true"),
            "valid_box_mode": best_vb_mode,
            "collab_blend_weight": 0.20 if best_rkey == "fusion_v2_b20" else 0.0,
            "use_tear_rim": best_rkey != "fusion_v2_notear",
            "alpha_t4": float(preset_meta.get("alpha_t4", 1.0)),
            "air_suppress": float(preset_meta.get("air_suppress", 0.0)),
            "tau_shift_sigma": float(preset_meta.get("tau_shift_sigma", -0.10)),
        },
        "gates_passed": int(best_n),
        "gates_total": 8,
        "all_8_track_a_gates_passed": (best_n == 8),
        "mean_3d_auc": round(best_auc, 4),
        "best_gates": best_gates,
        "best_extended_diagnostics": best_ext,
        "adapter_standalone_gates": adp_flat_gate,
        "all_candidates_summary": [
            {
                "fusion": rk,
                "splat": pn,
                "gates_passed": n_p,
                "mean_3d_auc": round(ma, 4),
                "gates": g,
                "extended_diagnostics": ed,
            }
            for n_p, ma, rk, pn, g, ed in scored
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("w3_0", "w3_1", "w3_b", "w3_c"), required=True)
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--t3-2-ckpt", type=Path, default=None, help="Cached Wave-2 T3-2 checkpoint")
    parser.add_argument("--w3-1-ckpt", type=Path, default=None, help="Trained Wave-3 AdapterV2 checkpoint")
    parser.add_argument("--t3-2b-ckpt", type=Path, default=None, help="Trained Wave-3B fast Conv3d AdapterV2 SWA checkpoint")
    parser.add_argument("--t3-2b-best-ckpt", type=Path, default=None, help="Trained Wave-3B fast Conv3d AdapterV2 best_ema checkpoint")
    parser.add_argument("--w3-0-json", type=Path, default=None, help="Optional W3-0 summary JSON to inherit best_valid_box")
    parser.add_argument("--max-cubes", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-cal-json", type=Path, default=None)
    parser.add_argument("--out-png", type=Path, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, teacher_meta = load_frozen_dinovol_teacher(args.backbone_ckpt, device, rope_mode="physical_256")
    sampler = CompassRoPEParitySampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

    adapters: dict[str, tuple[nn.Module, str]] = {}
    adapter_meta: dict[str, Any] = {}
    if args.t3_2_ckpt is not None and args.t3_2_ckpt.is_file():
        m, meta = load_any_dinovol_adapter(args.t3_2_ckpt, device)
        adapters["t3_2_flat_swa"] = (m, "v1")
        adapter_meta["t3_2_flat_swa"] = meta
    if args.w3_1_ckpt is not None and args.w3_1_ckpt.is_file():
        m, meta = load_any_dinovol_adapter(args.w3_1_ckpt, device)
        adapters["w3_1_adapter_v2_swa"] = (m, "v2")
        adapter_meta["w3_1_adapter_v2_swa"] = meta
    if args.t3_2b_best_ckpt is not None and args.t3_2b_best_ckpt.is_file():
        m, meta = load_any_dinovol_adapter(args.t3_2b_best_ckpt, device)
        adapters["t3_2b_best_ema"] = (m, "v2")
        adapter_meta["t3_2b_best_ema"] = meta
    if args.t3_2b_ckpt is not None and args.t3_2b_ckpt.is_file():
        m, meta = load_any_dinovol_adapter(args.t3_2b_ckpt, device)
        adapters["t3_2b_fast_swa"] = (m, "v2")
        adapter_meta["t3_2b_fast_swa"] = meta

    if not adapters:
        raise FileNotFoundError("At least one adapter checkpoint (--t3-2-ckpt, --w3-1-ckpt, --t3-2b-best-ckpt, or --t3-2b-ckpt) is required.")

    if args.stage == "w3_c" and "t3_2_flat_swa" in adapters:
        primary_adp_key = "t3_2_flat_swa"
    elif "t3_2b_fast_swa" in adapters:
        primary_adp_key = "t3_2b_fast_swa"
    elif "t3_2b_best_ema" in adapters:
        primary_adp_key = "t3_2b_best_ema"
    elif "w3_1_adapter_v2_swa" in adapters:
        primary_adp_key = "w3_1_adapter_v2_swa"
    else:
        primary_adp_key = "t3_2_flat_swa"
    force_valid_box: bool | None = None
    if args.stage == "w3_1" and args.w3_0_json is not None and args.w3_0_json.is_file():
        w3_0_prev = json.loads(args.w3_0_json.read_text(encoding="utf-8"))
        force_valid_box = bool(w3_0_prev.get("track_a_32cubes", {}).get("best_valid_box", False))
        print(f"[p3w3-eval] Inherited best_valid_box={force_valid_box} from {args.w3_0_json}", flush=True)

    print(
        f"[p3w3-eval] Stage={args.stage} | device={device} | primary_adapter={primary_adp_key} | "
        f"adapters={list(adapters)}",
        flush=True,
    )

    # 1. Calibration + intra_blank_hardneg + unseen PHerc. 0814
    cal_0814 = _eval_calibration_and_0814_w3(
        args.reader_v3,
        adapters,
        encoder,
        sampler,
        normalizer,
        device,
        primary_adp_key=primary_adp_key,
    )
    if args.out_cal_json is not None:
        args.out_cal_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_cal_json.write_text(json.dumps(cal_0814, indent=2) + "\n", encoding="utf-8")

    # 2. Full 5-surface flat zero-shot benchmark (Stage W3-1 / W3-B / W3-C)
    flat_res: dict[str, Any] | None = None
    if args.stage in ("w3_1", "w3_b", "w3_c"):
        eval_units: list[tuple[str, Path]] = []
        unit_candidates = (
            ("0841_w00", (BENCH_ROOT / "0841" / "0841_w00", BENCH_ROOT / "flat_eval" / "0841_w00")),
            ("0841_agA", (BENCH_ROOT / "0841" / "0841_agA", BENCH_ROOT / "flat_eval" / "0841_agA")),
            ("0841_agB", (BENCH_ROOT / "0841" / "0841_agB", BENCH_ROOT / "flat_eval" / "0841_agB")),
            ("1447_w058", (BENCH_ROOT / "1447" / "1447_w058", BENCH_ROOT / "1447" / "w058", BENCH_ROOT / "flat_eval" / "1447_w058")),
            ("1447_w060", (BENCH_ROOT / "1447" / "1447_w060", BENCH_ROOT / "1447" / "w060", BENCH_ROOT / "flat_eval" / "1447_w060")),
        )
        for uname, cands in unit_candidates:
            for udir in cands:
                if (udir / "stack_u8.npy").is_file() and (udir / "labels.npz").is_file():
                    eval_units.append((uname, udir))
                    break
        print(f"[p3w3-flat] Discovered {len(eval_units)}/5 flat benchmark units: {[u for u, _ in eval_units]}", flush=True)
        if (BENCH_ROOT / "0841").is_dir() and (BENCH_ROOT / "1447").is_dir() and len(eval_units) < 5:
            raise RuntimeError(f"Expected 5 staged flat benchmark units under {BENCH_ROOT}, found only {[u for u, _ in eval_units]}")
        if eval_units:
            flat_res, pred_cache, loaded_units = _eval_flat_wave3(
                args.reader_v3,
                adapters,
                encoder,
                sampler,
                normalizer,
                device,
                eval_units,
                primary_adp_key=primary_adp_key,
            )
            if args.out_png is not None:
                _render_wave3_visuals(loaded_units, pred_cache, primary_adp_key, args.out_png)
                print(f"[p3w3-eval] Saved side-by-side comparison figure -> {args.out_png}", flush=True)

    # 3. 32-cube Track-A evaluation (`H4A-4`, batched `reader-v3`, single-kernel `AdapterV2`, `FusionV2`)
    track_a = _eval_track_a_wave3(
        args.reader_v3,
        adapters,
        encoder,
        normalizer,
        device,
        stage=args.stage,
        primary_adp_key=primary_adp_key,
        max_cubes_per_scroll=int(args.max_cubes),
        force_valid_box=force_valid_box,
    )

    hard_gates = evaluate_wave3_hard_gates(
        track_a,
        cal_0814,
        flat_res=flat_res,
        primary_adp_key=primary_adp_key,
    )

    summary = {
        "stage": args.stage,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "teacher_meta": teacher_meta,
        "primary_adapter_key": primary_adp_key,
        "adapter_meta": adapter_meta,
        "calibration_and_0814": cal_0814,
        "flat_5surface": flat_res,
        "track_a_32cubes": track_a,
        "hard_gates_summary": hard_gates,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[p3w3-eval] Stage {args.stage} DONE in {summary['total_elapsed_s']}s | "
        f"gates_passed={hard_gates['gates_passed']}/{hard_gates['gates_total']} | "
        f"best={hard_gates['best_config']} | mean_3D_AUC={hard_gates['mean_3d_auc']:.4f} -> {args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
