"""Phase 3 Wave 2 Unified Evaluator (`T3-0b` Splat Gate Lock + `T3-2`/`T3-3` DinoVol Adapters + `T3-4` Fusion).

Benchmarks Co-Scientist Turn-3's full Wave 2 hypotheses strictly on real Herculaneum micro-CT:
  1. `T3-0b` 6-Preset GPU Splat Sweep on 32 Real `256^3` Track-A Cubes (`PHerc1447` & `PHerc0841`):
     - `std`, `pressed_seam_v1`, `pressed_seam_v2_air`, `pressed_seam_v2_pap`,
       `pressed_seam_v2_balanced`, `pressed_seam_v2_balanced_dense`.
     - Verifies all hard Turn-3 Track-A gates simultaneously (`elai_nbr_bleed <= 0.15`,
       `elai_air_spill <= 0.20`, `H_sheet >= 0.88`, `delta_3D_AUC >= -0.005` vs `std`, `<= 15 s/cube`).
  2. `T3-2` (`flat_physical256`) vs `T3-3` (`cyl144_physical256`) `DinoVolTeacherGuidedAdapter`:
     - Flat zero-shot (`PHerc. 0814`, `PHerc. 0841` 3 units, `PHerc. 1447` 2 units, plus 4-way XY TTA)
       using regime-matched teacher inputs (`(24,128,128)` for `T3-2`; flat-embedded `144^3` for `T3-3`).
     - Real `256^3` Track-A cubes with **cube-once `256^3` frozen teacher feature reuse** (`0` extra
       ViT forward passes per sheet!).
  3. `T3-4` Multi-Reader Fusion:
     - `t3_1_rescaled_fusion` (Wave 1 baseline: `reader_v3_q4fft` + `SteerableSO2 P2-ens34`)
     - `t3_4_ver_fusion` (`reader_v3_q4fft` + combined `[P2-ens34 + T3-3]` verifier)
     - `t3_4_prim_fusion` (`M=3`: primaries `[reader_v3_q4fft (0.65), T3-3 (0.35)]` + `P2-ens34` verifier).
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
from scipy import ndimage as ndi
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
    apply_fusion_2d,
    build_fusion_module,
    normalize_dense_band_and_normal,
    rescale_ls05_prob,
)
from colab_train_phase3_wave2 import (
    _center_to_24,
    _make_flat_surface_grid,
    build_wave2_adapter,
    extract_teacher_pyramid,
    load_frozen_dinovol_teacher,
)
from vesuvius_lab.coscientist_operators import (
    PhysicsRadiometricNormalizer,
    ScrollAnchorStats,
    compute_scroll_anchors,
)
from vesuvius_lab.crop3d_adapter import CalibratedMultiReaderFusion, estimate_tangent_fiber_angle
from vesuvius_lab.phase2_metrics import (
    compute_adaptive_local_air_geometry,
    compute_surface_normals,
    detect_sheet_geometry,
    evaluate_3d_antibleed,
    evaluate_unsupervised_3d_localization,
    roc_auc,
    sample_normal_slab,
    score_adaptive_air_spill,
    skeletonize_2d,
    tile_bootstrap_auc_diff,
)
from vesuvius_lab.turn3_operators import (
    CompassRoPEParitySampler,
    DinoVolTeacherGuidedAdapter,
    ReaderCalibrationParams,
    apply_prepared_pressed_seam_cube,
    backproject_slabs_batch_torch,
    embed_flat_slab_into_isotropic_cube,
    prepare_pressed_seam_cube,
    robust_normalize_3d_torch,
)

BENCH_ROOT = Path(os.environ.get("P2_BENCH_ROOT", "/content/benchmarks_p2"))

SPLAT_PRESETS: dict[str, dict[str, Any]] = {
    "std": {"kind": "std"},
    "pressed_seam_v1": {
        "kind": "pressed_seam",
        "use_dense": False,
        "splat_offsets": (-3, 3),
        "tau_recto_comp": 0.65,
        "tau_verso_comp": 1.05,
        "s_null_anchor": -3.0,
        "core_pap_offset_sig": 0.25,
        "core_pap_floor": 0.0,
        "sigma_recto_decay": 0.85,
        "sigma_verso_decay": 1.10,
        "support_range": (-3.0, 4.0),
        "voxel_air_suppress": 0.0,
    },
    "pressed_seam_v2_air": {
        "kind": "pressed_seam",
        "use_dense": False,
        "splat_offsets": (-3, 3),
        "tau_recto_comp": 0.65,
        "tau_verso_comp": 1.05,
        "s_null_anchor": -3.0,
        "core_pap_offset_sig": 0.25,
        "core_pap_floor": 0.0,
        "sigma_recto_decay": 0.85,
        "sigma_verso_decay": 1.10,
        "support_range": (-3.0, 4.0),
        "voxel_air_suppress": 0.75,
    },
    "pressed_seam_v2_pap": {
        "kind": "pressed_seam",
        "use_dense": False,
        "splat_offsets": (-3, 4),
        "tau_recto_comp": 0.95,
        "tau_verso_comp": 1.45,
        "s_null_anchor": -4.5,
        "core_pap_offset_sig": -0.35,
        "core_pap_floor": 0.20,
        "sigma_recto_decay": 1.10,
        "sigma_verso_decay": 1.60,
        "support_range": (-3.0, 5.0),
        "voxel_air_suppress": 0.0,
    },
    "pressed_seam_v2_balanced": {
        "kind": "pressed_seam",
        "use_dense": False,
        "splat_offsets": (-3, 4),
        "tau_recto_comp": 0.95,
        "tau_verso_comp": 1.45,
        "s_null_anchor": -4.5,
        "core_pap_offset_sig": -0.35,
        "core_pap_floor": 0.20,
        "sigma_recto_decay": 1.10,
        "sigma_verso_decay": 1.60,
        "support_range": (-3.0, 5.0),
        "voxel_air_suppress": 0.75,
    },
    "pressed_seam_v2_balanced_dense": {
        "kind": "pressed_seam",
        "use_dense": True,
        "splat_offsets": (-3, 4),
        "tau_recto_comp": 0.95,
        "tau_verso_comp": 1.45,
        "s_null_anchor": -4.5,
        "core_pap_offset_sig": -0.35,
        "core_pap_floor": 0.20,
        "sigma_recto_decay": 1.10,
        "sigma_verso_decay": 1.60,
        "support_range": (-3.0, 5.0),
        "voxel_air_suppress": 0.75,
    },
}


def load_wave2_adapter(ckpt_path: Path, device: torch.device) -> tuple[DinoVolTeacherGuidedAdapter, dict[str, Any]]:
    """Load a saved Wave-2 `DinoVolTeacherGuidedAdapter` checkpoint cleanly onto `device`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bc = int(ckpt.get("base_channels", 48))
    in_ch = int(ckpt.get("in_channels", 3))
    model = build_wave2_adapter(base_channels=bc, in_channels=in_ch, dropout_p=0.15)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return model, meta


def build_m3_fusion_module(
    *,
    rv3_weight: float = 0.65,
    adapter_weight: float = 0.35,
    rv3_temp: float = 1.0,
    rv3_bias: float = 0.0,
    adapter_temp: float = 1.0,
    adapter_bias: float = 0.0,
    ver_temp: float = 1.0,
    ver_bias: float = 0.0,
) -> CalibratedMultiReaderFusion:
    """Build M=3 `CalibratedMultiReaderFusion` pairing `reader_v3_q4` + `t3_adapter` gated by `SteerableSO2`."""
    return CalibratedMultiReaderFusion(
        primary_specs=[
            ReaderCalibrationParams("reader_v3_q4", "primary", float(rv3_temp), float(rv3_bias), float(rv3_weight)),
            ReaderCalibrationParams("t3_adapter", "primary", float(adapter_temp), float(adapter_bias), float(adapter_weight)),
        ],
        verifier_spec=ReaderCalibrationParams("steerable_p2_ens34", "verifier", float(ver_temp), float(ver_bias), 1.0),
    )


@torch.inference_mode()
def apply_m3_fusion_2d(
    fusion_mod: CalibratedMultiReaderFusion,
    p_rv3_hw: np.ndarray,
    p_adapter_hw: np.ndarray,
    p_ver_hw: np.ndarray,
    ct_slab_dhw: np.ndarray | None,
    anchors: ScrollAnchorStats | tuple[float, float] | None,
    *,
    coherence_val: float | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    """Apply M=3 multi-primary fusion (LS=0.5 un-compressed `reader_v3` + direct `[0,1]` adapter + verifier)."""
    dev = device if device is not None else torch.device("cpu")
    fusion_mod = fusion_mod.to(dev).eval()
    p1 = rescale_ls05_prob(p_rv3_hw)
    p2 = np.clip(np.asarray(p_adapter_hw, dtype=np.float32), 1e-5, 1.0 - 1e-5)
    pv = np.clip(np.asarray(p_ver_hw, dtype=np.float32), 1e-5, 1.0 - 1e-5)

    t_ct = (
        torch.from_numpy(np.ascontiguousarray(ct_slab_dhw, dtype=np.float32)).to(device=dev, dtype=torch.float32)
        if ct_slab_dhw is not None
        else None
    )
    t_coh = torch.tensor([float(coherence_val)], device=dev, dtype=torch.float32) if coherence_val is not None else None
    out = fusion_mod(
        {
            "reader_v3_q4": torch.from_numpy(np.ascontiguousarray(p1)).to(device=dev, dtype=torch.float32),
            "t3_adapter": torch.from_numpy(np.ascontiguousarray(p2)).to(device=dev, dtype=torch.float32),
        },
        verifier_prob=torch.from_numpy(np.ascontiguousarray(pv)).to(device=dev, dtype=torch.float32),
        ct_slab=t_ct,
        anchors=anchors,
        weave_coherence=t_coh,
        return_outputs=False,
    )
    return np.clip(out[0, 0].detach().float().cpu().numpy(), 0.0, 1.0).astype(np.float32, copy=False)


def _tile_starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] + patch < length:
        starts.append(length - patch)
    return starts


@torch.inference_mode()
def infer_adapter_flat_stack(
    adapter: DinoVolTeacherGuidedAdapter,
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    stack_dhw_u8: np.ndarray,
    anchors: ScrollAnchorStats,
    device: torch.device,
    *,
    mode: str = "flat_physical256",
    reverse_z: bool = False,
    patch_xy: int = 128,
    overlap: float = 0.5,
    batch_size: int | None = None,
    d4_tta: bool = False,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Hann-blended tiled flat inference matching each adapter's exact teacher training regime."""
    eff_bs = int(batch_size) if batch_size is not None else (16 if mode == "flat_physical256" else 4)
    if amp_dtype is None:
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.bfloat16)

    src = stack_dhw_u8[::-1].copy() if reverse_z else stack_dhw_u8
    mid_z = src.shape[0] // 2
    sub24 = _center_to_24(src, mid_z)  # (24, H, W) uint8 with d=0 at index 12

    def _run_once(vol24: np.ndarray) -> np.ndarray:
        _, h, w = vol24.shape
        use_cyl144 = mode == "cyl144_physical256"
        margin = 16 if use_cyl144 else 0
        ctx_hw = patch_xy + 2 * margin

        # Edge-pad in XY so small crops and cyl144 16px halos always stay valid.
        pad_b = max(0, patch_xy - h) + margin
        pad_r = max(0, patch_xy - w) + margin
        vol_pad = np.pad(vol24, ((0, 0), (margin, pad_b), (margin, pad_r)), mode="edge")
        h_eff = max(h, patch_xy)
        w_eff = max(w, patch_xy)

        stride = max(32, int(round(patch_xy * (1.0 - overlap))))
        ys = _tile_starts(h_eff, patch_xy, stride)
        xs = _tile_starts(w_eff, patch_xy, stride)
        coords = [(y, x) for y in ys for x in xs]

        hann1d = np.hanning(patch_xy + 2)[1:-1].astype(np.float32)
        win = np.outer(hann1d, hann1d).clip(min=1e-3)
        acc = np.zeros((h_eff, w_eff), dtype=np.float32)
        wsum = np.zeros((h_eff, w_eff), dtype=np.float32)

        pts1, nrm1 = _make_flat_surface_grid(patch_xy, z_center=12.0, device=device)
        air_fill = max(0.0, float(anchors.tau_otsu) * 0.5)

        for i0 in range(0, len(coords), eff_bs):
            chunk = coords[i0 : i0 + eff_bs]
            bc = len(chunk)
            tiles_np = np.stack([vol_pad[:, y : y + ctx_hw, x : x + ctx_hw] for y, x in chunk], axis=0)
            tiles_t = torch.from_numpy(np.ascontiguousarray(tiles_np, dtype=np.float32)).to(device)

            if use_cyl144:
                cubes, pts_l, nrm_l = [], [], []
                for b_i in range(bc):
                    cube, pts_hw3, nrm_hw3 = embed_flat_slab_into_isotropic_cube(
                        tiles_t[b_i, 2:23],
                        cube_size=144,
                        curvature_inv_vox=0.0,
                        tilt_deg=(0.0, 0.0),
                        fill_value=air_fill,
                    )
                    cubes.append(robust_normalize_3d_torch(cube))
                    pts_l.append(pts_hw3)
                    nrm_l.append(nrm_hw3)
                t_in = torch.stack(cubes, dim=0).unsqueeze(1)
                pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
                samp = sampler(pyr, torch.stack(pts_l, dim=0), torch.stack(nrm_l, dim=0), cube_shape_zyx=(144, 144, 144))
            else:
                t_in = robust_normalize_3d_torch(tiles_t).unsqueeze(1)
                pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
                samp = sampler(
                    pyr,
                    pts1.expand(bc, -1, -1, -1),
                    nrm1.expand(bc, -1, -1, -1),
                    cube_shape_zyx=(24, patch_xy, patch_xy),
                )

            ct17 = tiles_t[:, 4:21, margin : margin + patch_xy, margin : margin + patch_xy]
            x_phys = normalizer(
                ct17,
                tau_otsu=float(anchors.tau_otsu),
                mu_global=float(anchors.mu_global),
                sigma_global=float(anchors.sigma_global),
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = adapter(x_phys, samp)
            probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()

            for (y, x), p_tile in zip(chunk, probs):
                acc[y : y + patch_xy, x : x + patch_xy] += p_tile * win
                wsum[y : y + patch_xy, x : x + patch_xy] += win

        return np.clip(acc / np.maximum(wsum, 1e-6), 0.0, 1.0)[:h, :w].astype(np.float32, copy=False)

    if not d4_tta:
        return _run_once(sub24)

    # 4-way in-plane rotational TTA (0/90/180/270 deg XY only; NEVER Z-flip!).
    accum = np.zeros(sub24.shape[1:], dtype=np.float32)
    for k_rot in range(4):
        rot_vol = np.ascontiguousarray(np.rot90(sub24, k=k_rot, axes=(1, 2))) if k_rot else sub24
        p_rot = _run_once(rot_vol)
        p_back = np.rot90(p_rot, k=-k_rot, axes=(0, 1)) if k_rot else p_rot
        accum += p_back
    return (accum * 0.25).astype(np.float32, copy=False)


@torch.inference_mode()
def infer_adapter_cube_sheets(
    adapters: nn.Module | Mapping[str, nn.Module],
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    raw_cube_u8: np.ndarray,
    pts_k: Sequence[np.ndarray] | np.ndarray,
    nrm_k: Sequence[np.ndarray] | np.ndarray,
    msk_k: Sequence[np.ndarray] | np.ndarray,
    stacks_u8: Sequence[np.ndarray],
    anchors: ScrollAnchorStats,
    device: torch.device,
    *,
    patch_xy: int = 128,
    overlap: float = 0.5,
    tile_batch: int = 8,
    amp_dtype: torch.dtype | None = None,
) -> list[np.ndarray] | dict[str, list[np.ndarray]]:
    """Cube-once `256^3` frozen teacher inference across all `K` extracted sheets (`0` extra ViT passes per sheet!)."""
    single_mode = isinstance(adapters, nn.Module)
    adp_map: dict[str, nn.Module] = {"_single": adapters} if single_mode else dict(adapters)
    k_sheets = len(stacks_u8)
    if k_sheets == 0:
        return [] if single_mode else {name: [] for name in adp_map}

    if amp_dtype is None:
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.bfloat16)

    cube_shape = tuple(int(s) for s in raw_cube_u8.shape)
    cube_t = torch.from_numpy(np.ascontiguousarray(raw_cube_u8, dtype=np.float32)).to(device)
    t_in = robust_normalize_3d_torch(cube_t).unsqueeze(0).unsqueeze(0)  # [1, 1, Z, Y, X]
    teacher_pyr = extract_teacher_pyramid(encoder, t_in, amp_dtype)
    del cube_t, t_in

    stride = max(32, int(round(patch_xy * (1.0 - overlap))))
    hann1d = np.hanning(patch_xy + 2)[1:-1].astype(np.float32)
    win = np.outer(hann1d, hann1d).clip(min=1e-3)

    out_by_name: dict[str, list[np.ndarray]] = {name: [] for name in adp_map}

    for k in range(k_sheets):
        msk = np.asarray(msk_k[k], dtype=bool)
        pts = np.asarray(pts_k[k], dtype=np.float32)
        nrm = np.asarray(nrm_k[k], dtype=np.float32)
        stk = np.asarray(stacks_u8[k], dtype=np.uint8)
        _, h_s, w_s = stk.shape

        if not np.any(msk):
            zeros = np.zeros((h_s, w_s), dtype=np.float32)
            for name in adp_map:
                out_by_name[name].append(zeros.copy())
            continue

        pad_h = max(0, patch_xy - h_s)
        pad_w = max(0, patch_xy - w_s)
        if pad_h > 0 or pad_w > 0:
            pts_p = np.pad(pts, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            nrm_p = np.pad(nrm, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            stk_p = np.pad(stk, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        else:
            pts_p, nrm_p, stk_p = pts, nrm, stk

        h_eff, w_eff = stk_p.shape[1], stk_p.shape[2]
        ys = _tile_starts(h_eff, patch_xy, stride)
        xs = _tile_starts(w_eff, patch_xy, stride)
        coords = [(y, x) for y in ys for x in xs]

        accs = {name: np.zeros((h_eff, w_eff), dtype=np.float32) for name in adp_map}
        wsum = np.zeros((h_eff, w_eff), dtype=np.float32)

        for i0 in range(0, len(coords), tile_batch):
            chunk = coords[i0 : i0 + tile_batch]
            samp_lists: dict[str, list[torch.Tensor]] = {"s1_3d": [], "s2_2d": [], "s4_2d": [], "s8_2d": []}
            ct_tiles = []
            for y, x in chunk:
                p_t = torch.from_numpy(np.ascontiguousarray(pts_p[y : y + patch_xy, x : x + patch_xy])).to(device)
                n_t = torch.from_numpy(np.ascontiguousarray(nrm_p[y : y + patch_xy, x : x + patch_xy])).to(device)
                s_one = sampler(teacher_pyr, p_t, n_t, cube_shape_zyx=cube_shape)
                for sk_k in samp_lists:
                    samp_lists[sk_k].append(s_one[sk_k])
                ct_tiles.append(stk_p[:, y : y + patch_xy, x : x + patch_xy])

            samp_b = {sk_k: torch.cat(v, dim=0) for sk_k, v in samp_lists.items()}
            ct_b = torch.from_numpy(np.ascontiguousarray(np.stack(ct_tiles, axis=0), dtype=np.float32)).to(device)
            x_phys = normalizer(
                ct_b,
                tau_otsu=float(anchors.tau_otsu),
                mu_global=float(anchors.mu_global),
                sigma_global=float(anchors.sigma_global),
            )

            for name, adp in adp_map.items():
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = adp(x_phys, samp_b)
                probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
                for (y, x), p_tile in zip(chunk, probs):
                    accs[name][y : y + patch_xy, x : x + patch_xy] += p_tile * win

            for y, x in chunk:
                wsum[y : y + patch_xy, x : x + patch_xy] += win

        denom = np.maximum(wsum, 1e-6)
        for name in adp_map:
            p_full = np.clip(accs[name] / denom, 0.0, 1.0)[:h_s, :w_s]
            p_full = np.where(msk, p_full, 0.0).astype(np.float32, copy=False)
            out_by_name[name].append(p_full)

    del teacher_pyr
    return out_by_name["_single"] if single_mode else out_by_name


def precompute_unsup_ct_cache(ct_ds: np.ndarray) -> dict[str, np.ndarray]:
    """Precompute CT-only papyrus/air masks matching `evaluate_unsupervised_3d_localization` once per cube."""
    ct = np.asarray(ct_ds, dtype=np.float32)
    p15, p85 = np.percentile(ct, [15.0, 85.0])
    tau = 0.5 * (float(p15) + float(p85))
    papyrus = ct >= tau
    return {"papyrus": papyrus, "air": ~papyrus}


def score_unsup_from_cache(pred_ds: np.ndarray, cache: Mapping[str, np.ndarray]) -> tuple[float, float]:
    """Exact match to `evaluate_unsupervised_3d_localization`'s `(sheet_energy_concentration, air_gap_spill_ratio)`."""
    pred = np.asarray(pred_ds, dtype=np.float32)
    papyrus = cache["papyrus"]
    air = cache["air"]
    bg_floor = float(np.percentile(pred, 10))
    excess = np.maximum(0.0, pred - bg_floor)
    tot_excess = float(excess.sum())
    sheet_energy = float(excess[papyrus].sum() / max(tot_excess, 1e-8))
    mean_exc_pap = float(excess[papyrus].mean()) if np.any(papyrus) else 0.0
    mean_exc_air = float(excess[air].mean()) if np.any(air) else 0.0
    air_spill = float(mean_exc_air / max(mean_exc_pap, 1e-6))
    return round(sheet_energy, 4), round(air_spill, 4)


def precompute_antibleed_ct_cache(
    ct_vol_zyx: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    ink_mask: np.ndarray,
    bg_mask: np.ndarray,
    *,
    max_offset_vx: int = 12,
    thin_slab_half_width_vx: int = 2,
    smooth_normal_sigma: float = 1.5,
) -> dict[str, Any]:
    """Precompute CT normals, normal-slab geometry, and ray coordinates matching `evaluate_3d_antibleed` once per cube."""
    ct_vol = np.asarray(ct_vol_zyx, dtype=np.float32)
    ink_m = np.asarray(ink_mask, dtype=bool)
    bg_m = np.asarray(bg_mask, dtype=bool)
    offsets = list(range(-int(max_offset_vx), int(max_offset_vx) + 1))
    nx, ny, nz = compute_surface_normals(sx, sy, sz, smooth_sigma=smooth_normal_sigma)
    ct_slab, valid_slab = sample_normal_slab(ct_vol, sx, sy, sz, nx, ny, nz, offsets)
    geom = detect_sheet_geometry(ct_slab, valid_slab, ink_m | bg_m, offsets)

    d_recto = geom.d_recto
    nbr_centers = [
        d
        for d in (geom.d_nbr_neg, geom.d_nbr_pos)
        if d is not None
        and abs(d) + thin_slab_half_width_vx <= max_offset_vx
        and abs(d - d_recto) > 2 * thin_slab_half_width_vx
    ]
    recto_k = [k for k, d in enumerate(offsets) if abs(d - d_recto) <= thin_slab_half_width_vx]
    recto_valid = np.all(valid_slab[..., recto_k], axis=-1)
    m_ink = ink_m & recto_valid
    m_bg = bg_m & recto_valid
    m_eval = m_ink | m_bg
    y_true = m_ink[m_eval].astype(np.int32)

    side_specs: list[tuple[list[int], np.ndarray, np.ndarray]] = []
    for center_d in (geom.d_nbr_neg, geom.d_nbr_pos):
        if center_d is None or center_d not in nbr_centers:
            continue
        ks = [k for k, d in enumerate(offsets) if abs(d - center_d) <= thin_slab_half_width_vx]
        ok_s = np.all(valid_slab[..., ks], axis=-1)
        mi, mb = ink_m & ok_s, bg_m & ok_s
        me = mi | mb
        if np.any(mi) and np.any(mb):
            side_specs.append((ks, me, mi[me].astype(np.int32)))

    supported = valid_slab & m_eval[..., None]
    gap_centers = [d for d in (geom.d_gap_neg, geom.d_gap_pos) if d is not None]
    gap_ks = [k for k, d in enumerate(offsets) if any(abs(d - g) <= 1 for g in gap_centers)] if gap_centers else []
    gap_mask = (m_ink & np.all(valid_slab[..., gap_ks], axis=-1)) if (gap_ks and np.any(m_ink)) else None

    offs_arr = np.asarray(offsets, dtype=np.float32).reshape(1, 1, -1)
    qz = np.asarray(sz, dtype=np.float32)[..., None] + offs_arr * nz[..., None]
    qy = np.asarray(sy, dtype=np.float32)[..., None] + offs_arr * ny[..., None]
    qx = np.asarray(sx, dtype=np.float32)[..., None] + offs_arr * nx[..., None]
    coords_3hwk = np.stack([qz, qy, qx], axis=0)

    adaptive_geom = compute_adaptive_local_air_geometry(
        ct_slab, valid_slab, ink_m | bg_m, offsets, d_recto=d_recto
    )

    return {
        "coords_3hwk": coords_3hwk,
        "recto_k": recto_k,
        "m_ink": m_ink,
        "m_eval": m_eval,
        "y_true": y_true,
        "side_specs": side_specs,
        "supported": supported,
        "gap_ks": gap_ks,
        "gap_mask": gap_mask,
        "adaptive_geom": adaptive_geom,
    }


def score_antibleed_extended_from_cache(
    pred_vol_zyx: np.ndarray,
    cache: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """Return `(recto_auc, leak_idx, scalar_air_spill, adaptive_air_spill, air_cov_frac, local_dgap_std_vx)`."""
    pred_vol = np.asarray(pred_vol_zyx, dtype=np.float32)
    pred_slab = ndi.map_coordinates(pred_vol, cache["coords_3hwk"], order=1, mode="nearest").astype(np.float32, copy=False)

    recto_map = pred_slab[..., cache["recto_k"]].max(axis=-1)
    m_eval = cache["m_eval"]
    m_ink = cache["m_ink"]
    r_auc = float(roc_auc(cache["y_true"], recto_map[m_eval]))

    side_aucs: list[float] = []
    for ks, me, y_s in cache["side_specs"]:
        v = float(roc_auc(y_s, pred_slab[..., ks].max(axis=-1)[me]))
        if np.isfinite(v):
            side_aucs.append(v)
    worst_nbr = max(side_aucs, default=None)
    leak_idx: float | None = None
    if worst_nbr is not None and np.isfinite(r_auc) and r_auc > 0.5:
        leak_idx = max(0.0, worst_nbr - 0.5) / max(r_auc - 0.5, 1e-4)

    supported = cache["supported"]
    bg_floor = float(np.percentile(pred_slab[supported], 10)) if np.any(supported) else 0.0
    exc_recto = float(np.maximum(0.0, recto_map[m_ink] - bg_floor).mean()) if np.any(m_ink) else 0.0
    air_spill: float | None = None
    gap_mask = cache["gap_mask"]
    if gap_mask is not None and np.any(gap_mask):
        gap_exc = float(np.maximum(0.0, pred_slab[..., cache["gap_ks"]].mean(axis=-1)[gap_mask] - bg_floor).mean())
        air_spill = float(gap_exc / max(exc_recto, 1e-6))

    adap_air: float | None = None
    air_cov: float | None = None
    dgap_std: float | None = None
    if "adaptive_geom" in cache:
        adap_air, air_cov, dgap_std = score_adaptive_air_spill(
            pred_slab, cache["adaptive_geom"], m_ink, bg_floor, exc_recto
        )

    r_out = round(r_auc, 4) if np.isfinite(r_auc) else None
    l_out = round(leak_idx, 4) if (leak_idx is not None and np.isfinite(leak_idx)) else None
    a_out = round(air_spill, 4) if (air_spill is not None and np.isfinite(air_spill)) else None
    aa_out = round(adap_air, 4) if (adap_air is not None and np.isfinite(adap_air)) else None
    cov_out = round(air_cov, 4) if (air_cov is not None and np.isfinite(air_cov)) else None
    std_out = round(dgap_std, 4) if (dgap_std is not None and np.isfinite(dgap_std)) else None
    return r_out, l_out, a_out, aa_out, cov_out, std_out


def score_antibleed_from_cache(
    pred_vol_zyx: np.ndarray,
    cache: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None]:
    """Exact match to `evaluate_3d_antibleed`'s `(recto_slab_auc, bleed_leakage_index, air_gap_spill_ratio)`."""
    r_out, l_out, a_out, _, _, _ = score_antibleed_extended_from_cache(pred_vol_zyx, cache)
    return r_out, l_out, a_out


def evaluate_wave2_promotion_gates(
    track_a_res: dict[str, Any],
    *,
    flat_res: dict[str, Any] | None = None,
    unseen_0814: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit all T3-0b splat presets & T3-2/T3-3/T3-4 readers against Turn-3 hard Track-A promotion gates."""
    gates: dict[str, Any] = {}

    def _get(key: str, scroll: str, metric: str) -> float | None:
        val = track_a_res.get(key, {}).get("scrolls", {}).get(scroll, {}).get(metric)
        return None if val is None else float(val)

    base_reader = "reader_v3_q4fft" if "reader_v3_q4fft_std" in track_a_res else "t3_1_rescaled_fusion"
    ref_1447 = _get(f"{base_reader}_std", "PHerc1447", "auc_3d_bandmax4")
    ref_0841 = _get(f"{base_reader}_std", "PHerc0841", "auc_3d_bandmax4")

    splat_ranked: list[tuple[str, float, bool]] = []
    for preset_name in SPLAT_PRESETS:
        if preset_name == "std":
            continue
        # Audit preset against BOTH reader_v3_q4fft (baseline) and primary fusion if available!
        for rkey in (base_reader, "t3_1_rescaled_fusion", "t3_4_prim_fusion", "t3_4_ver_fusion"):
            k = f"{rkey}_{preset_name}"
            if k not in track_a_res:
                continue
            r_std_1447 = _get(f"{rkey}_std", "PHerc1447", "auc_3d_bandmax4") or ref_1447
            r_std_0841 = _get(f"{rkey}_std", "PHerc0841", "auc_3d_bandmax4") or ref_0841
            nbr = _get(k, "PHerc1447", "elai_nbr_bleed")
            air = _get(k, "PHerc1447", "elai_air_spill")
            hs = _get(k, "PHerc1447", "hessian_sheet_energy")
            a1447 = _get(k, "PHerc1447", "auc_3d_bandmax4")
            a0841 = _get(k, "PHerc0841", "auc_3d_bandmax4")
            sec1447 = _get(k, "PHerc1447", "sec_per_cube")
            d1447 = None if (a1447 is None or r_std_1447 is None) else round(a1447 - r_std_1447, 4)
            d0841 = None if (a0841 is None or r_std_0841 is None) else round(a0841 - r_std_0841, 4)
            passed = (
                (nbr is not None and nbr <= 0.15)
                and (air is not None and air <= 0.20)
                and (hs is not None and hs >= 0.88)
                and (d1447 is not None and d1447 >= -0.005)
                and (d0841 is not None and d0841 >= -0.005)
                and (sec1447 is None or sec1447 <= 15.0)
            )
            gates[f"T3_0b_{k}"] = {
                "passed": passed,
                "pherc1447_nbr_bleed": nbr,
                "pherc1447_air_spill": air,
                "pherc1447_h_sheet": hs,
                "pherc1447_auc_3d": a1447,
                "pherc0841_auc_3d": a0841,
                "delta_auc_1447_vs_std": d1447,
                "delta_auc_0841_vs_std": d0841,
                "sec_per_cube": sec1447,
            }
            if rkey == base_reader and nbr is not None and air is not None and a1447 is not None and a0841 is not None:
                mean_d = 0.5 * ((d1447 or 0.0) + (d0841 or 0.0))
                score = (10.0 if passed else 0.0) + 4.0 * mean_d - 1.5 * max(0.0, nbr - 0.15) - 1.5 * max(0.0, air - 0.20) - 0.25 * nbr
                splat_ranked.append((preset_name, score, passed))

    if splat_ranked:
        splat_ranked.sort(key=lambda item: item[1], reverse=True)
        recommended_splat = splat_ranked[0][0]
        any_splat_passed = any(item[2] for item in splat_ranked)
    else:
        recommended_splat = "pressed_seam_v2_balanced"
        any_splat_passed = False

    # Select winning reader/fusion under the winning splat preset.
    reader_candidates: list[tuple[str, float]] = []
    for rkey in ("t3_4_prim_fusion", "t3_4_ver_fusion", "t3_1_rescaled_fusion", "t3_3_cyl144_swa", "t3_2_flat_swa", base_reader):
        tk = f"{rkey}_{recommended_splat}"
        a1447 = _get(tk, "PHerc1447", "auc_3d_bandmax4")
        a0841 = _get(tk, "PHerc0841", "auc_3d_bandmax4")
        nbr = _get(tk, "PHerc1447", "elai_nbr_bleed")
        air = _get(tk, "PHerc1447", "elai_air_spill")
        hs = _get(tk, "PHerc1447", "hessian_sheet_energy")
        if a1447 is None or a0841 is None:
            continue
        mean_3d = 0.5 * (a1447 + a0841)
        blank_fpr = unseen_0814.get(rkey, {}).get("intra_blank_hardneg_fpr_05") if unseen_0814 else None
        gates[f"T3_4_{tk}"] = {
            "pherc1447_auc_3d": a1447,
            "pherc0841_auc_3d": a0841,
            "mean_3d_auc": round(mean_3d, 4),
            "pherc1447_nbr_bleed": nbr,
            "pherc1447_air_spill": air,
            "pherc1447_h_sheet": hs,
            "intra_blank_hardneg_fpr_05": blank_fpr,
            "passes_3d_bleed_and_spill": (
                (nbr is not None and nbr <= 0.15)
                and (air is not None and air <= 0.20)
                and (hs is not None and hs >= 0.88)
            ),
        }
        # Slight tie-break (+0.002) for multi-reader fusion over single reader if 3D-AUC is effectively tied.
        bonus = 0.002 if ("fusion" in rkey) else 0.0
        reader_candidates.append((rkey, mean_3d + bonus))

    reader_candidates.sort(key=lambda item: item[1], reverse=True)
    recommended_fusion = reader_candidates[0][0] if reader_candidates else "t3_4_prim_fusion"

    # Compare H3B1-C (T3-3 cyl144) vs H3B1-B (T3-2 flat) on Track-A 3D-AUC without directional handicap.
    t33_1447 = _get(f"t3_3_cyl144_swa_{recommended_splat}", "PHerc1447", "auc_3d_bandmax4")
    t33_0841 = _get(f"t3_3_cyl144_swa_{recommended_splat}", "PHerc0841", "auc_3d_bandmax4")
    t32_1447 = _get(f"t3_2_flat_swa_{recommended_splat}", "PHerc1447", "auc_3d_bandmax4")
    t32_0841 = _get(f"t3_2_flat_swa_{recommended_splat}", "PHerc0841", "auc_3d_bandmax4")
    if t32_1447 is not None and t32_0841 is not None:
        recommended_adapter = "t3_2_flat_swa"
        if t33_1447 is not None and t33_0841 is not None and (0.5 * (t33_1447 + t33_0841) > 0.5 * (t32_1447 + t32_0841)):
            recommended_adapter = "t3_3_cyl144_swa"
    else:
        recommended_adapter = "t3_3_cyl144_swa"

    return {
        "gates": gates,
        "any_t3_0b_preset_passed_all_gates": any_splat_passed,
        "recommended_pilot_splat": recommended_splat,
        "recommended_pilot_fusion": recommended_fusion,
        "recommended_adapter": recommended_adapter,
        "baseline_reader": base_reader,
    }


def _infer_p1c_adapter_roi(
    adapter: DinoVolTeacherGuidedAdapter,
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    zarr_path: Path,
    roi_mask_local: np.ndarray,
    *,
    mode: str,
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
    sub_3d, _ = read_bbox_with_padding(
        vol,
        (z_mid - 12, ry0 + y_min, rx0 + x_min, z_mid + 12, ry0 + y_max, rx0 + x_max),
        fill_value=0,
    )
    sub_u8 = _center_to_24(np.asarray(sub_3d, dtype=np.uint8), min(12, sub_3d.shape[0] // 2))
    anchors = compute_scroll_anchors(sub_u8, voxel_size_um=8.64)
    p_crop = infer_adapter_flat_stack(
        adapter,
        encoder,
        sampler,
        normalizer,
        sub_u8,
        anchors,
        device,
        mode=mode,
        reverse_z=False,
        patch_xy=128,
        overlap=0.5,
        batch_size=None,
    )
    prob_full = np.zeros((loc_h, loc_w), dtype=np.float32)
    prob_full[y_min:y_max, x_min:x_max] = p_crop
    return prob_full


def _eval_calibration_and_0814(
    villa_models: dict[str, Path],
    adapters: dict[str, tuple[DinoVolTeacherGuidedAdapter, str]],
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    device: torch.device,
) -> dict[str, Any]:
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

    for mkey in ("reader_v3", "p2_run3_final2400", "p2_run4_final2400"):
        if mkey not in villa_models or not villa_models[mkey].is_file():
            continue
        cm = _load_villa_reader(villa_models[mkey], device)
        probs_by_model[mkey] = {}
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
            probs_by_model[mkey][skey] = prob_full
            if skey not in slab_cache:
                slab_cache[skey] = {"sub_u8": sub_u8, "anchors": anchors, "bbox": bbox}
        del cm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for akey, (adp, amode) in adapters.items():
        probs_by_model[akey] = {}
        for skey, info in seg_meta.items():
            roi_mask = info["val"] | info["hardneg"]
            probs_by_model[akey][skey] = _infer_p1c_adapter_roi(
                adp,
                encoder,
                sampler,
                normalizer,
                info["zarr_path"],
                roi_mask,
                mode=amode,
                volume_scale=info["target_scale"],
                roi_yxyx=info["roi_yxyx"],
                device=device,
            )

    # Dynamically select primary adapter by highest ROC-AUC across prize-legal CAL_FIT_SEGMENTS val pixels (tie-break: t3_2_flat_swa).
    primary_adp_key: str | None = None
    if adapters:
        adp_scores: list[tuple[float, int, str]] = []
        for akey in adapters:
            ys_c, ps_c = [], []
            for scroll, seg in CAL_FIT_SEGMENTS:
                skey = f"{scroll}/{seg}"
                if skey not in seg_meta or skey not in probs_by_model.get(akey, {}):
                    continue
                vm = seg_meta[skey]["val"]
                im = seg_meta[skey]["ink"][vm]
                if int(im.sum()) > 0 and int((~im).sum()) > 0:
                    ys_c.append(im.astype(np.int32))
                    ps_c.append(probs_by_model[akey][skey][vm])
            sc_auc = float(roc_auc(np.concatenate(ys_c), np.concatenate(ps_c))) if ys_c else 0.5
            tie_pref = 1 if akey == "t3_2_flat_swa" else 0
            adp_scores.append((sc_auc, tie_pref, akey))
        adp_scores.sort(reverse=True)
        primary_adp_key = adp_scores[0][2]
        print(f"[p3w2-cal] Selected primary adapter on CAL_FIT_SEGMENTS: {primary_adp_key} ({[(k, round(s, 4)) for s, _, k in adp_scores]})", flush=True)
    fus_t31 = build_fusion_module(1.0, 0.0, 1.0, 0.0)
    fus_m3 = build_m3_fusion_module(rv3_weight=0.65, adapter_weight=0.35)

    # Fit prior-safe calibration parameters strictly on CAL_FIT_SEGMENTS (recorded for reference).
    rng = np.random.default_rng(42)
    cal_segments_used: list[str] = []
    cal_samples: dict[str, list[np.ndarray]] = {"reader_v3": [], "verifier_ens34": [], "t3_adapter": [], "y": []}
    for scroll, seg in CAL_FIT_SEGMENTS:
        skey = f"{scroll}/{seg}"
        if skey not in seg_meta or skey not in probs_by_model.get("reader_v3", {}):
            continue
        info = seg_meta[skey]
        mask = info["val"] | info["hardneg"]
        y_vec = (info["ink"][mask] & info["val"][mask]).astype(np.uint8)
        p_rv3 = probs_by_model["reader_v3"][skey][mask]
        p_ver = 0.5 * (probs_by_model["p2_run3_final2400"][skey][mask] + probs_by_model["p2_run4_final2400"][skey][mask])
        p_adp = probs_by_model[primary_adp_key][skey][mask] if primary_adp_key else p_ver
        if y_vec.size > 150_000:
            idx = rng.choice(y_vec.size, size=150_000, replace=False)
            p_rv3, p_ver, p_adp, y_vec = p_rv3[idx], p_ver[idx], p_adp[idx], y_vec[idx]
        cal_samples["reader_v3"].append(p_rv3)
        cal_samples["verifier_ens34"].append(p_ver)
        cal_samples["t3_adapter"].append(p_adp)
        cal_samples["y"].append(y_vec)
        cal_segments_used.append(skey)

    y_all = np.concatenate(cal_samples["y"])
    t_rv3_r, b_rv3_r = CalibratedMultiReaderFusion.fit_temperature_bias(rescale_ls05_prob(np.concatenate(cal_samples["reader_v3"])), y_all, steps=200)
    t_ver_r, b_ver_r = CalibratedMultiReaderFusion.fit_temperature_bias(np.concatenate(cal_samples["verifier_ens34"]), y_all, steps=200)
    t_adp_r, b_adp_r = CalibratedMultiReaderFusion.fit_temperature_bias(np.concatenate(cal_samples["t3_adapter"]), y_all, steps=200)

    def _derive_maps(skey: str) -> dict[str, np.ndarray]:
        y_min, x_min, y_max, x_max = slab_cache[skey]["bbox"]
        sub_u8 = slab_cache[skey]["sub_u8"]
        anchors = slab_cache[skey]["anchors"]
        p_rv3 = probs_by_model["reader_v3"][skey][y_min:y_max, x_min:x_max]
        p_ver = 0.5 * (
            probs_by_model["p2_run3_final2400"][skey][y_min:y_max, x_min:x_max]
            + probs_by_model["p2_run4_final2400"][skey][y_min:y_max, x_min:x_max]
        )
        coh = float(estimate_tangent_fiber_angle(sub_u8, method="q4_fft", tau_otsu=anchors.tau_otsu, sigma_global=anchors.sigma_global)["coherence"])
        out_m: dict[str, np.ndarray] = {
            "reader_v3": p_rv3,
            "reader_v3_rescaled": rescale_ls05_prob(p_rv3),
            "p2_ens_34_final2400": p_ver,
            "t3_1_rescaled_fusion": apply_fusion_2d(fus_t31, p_rv3, p_ver, sub_u8, anchors, coherence_val=coh, rescale_primary_ls05=True, device=device),
        }
        for akey in adapters:
            out_m[akey] = probs_by_model[akey][skey][y_min:y_max, x_min:x_max]
        if primary_adp_key and primary_adp_key in out_m:
            p_adp = out_m[primary_adp_key]
            p_ver_comb = 0.5 * (p_ver + p_adp)
            out_m["t3_4_ver_fusion"] = apply_fusion_2d(fus_t31, p_rv3, p_ver_comb, sub_u8, anchors, coherence_val=coh, rescale_primary_ls05=True, device=device)
            out_m["t3_4_prim_fusion"] = apply_m3_fusion_2d(fus_m3, p_rv3, p_adp, p_ver, sub_u8, anchors, coherence_val=coh, device=device)
        return out_m

    # Measure intra_blank_hardneg FPR@0.5 across CAL_FIT_SEGMENTS.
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
        print(f"[p3w2-hn]   {label:24s} | intra_blank_hardneg FPR@0.5={intra_blank_hardneg[label]['fpr_05']:.6f}", flush=True)

    # Evaluate unseen PHerc. 0814.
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
                f"[p3w2-0814] {label:24s} | AUROC={unseen_metrics[label]['val_auroc']} | "
                f"AUPRC={unseen_metrics[label]['val_auprc']} | VoidFPR={unseen_metrics[label]['macro_void_fpr_05']} | "
                f"IntraBlankFPR={unseen_metrics[label]['intra_blank_hardneg_fpr_05']}",
                flush=True,
            )

    return {
        "fitted": True,
        "calibration_segments": cal_segments_used,
        "calibration_pixels": int(y_all.size),
        "primary_adapter_key": primary_adp_key,
        "reader_v3": {"temperature": round(float(np.clip(t_rv3_r, 0.65, 1.50)), 5), "bias": round(float(np.clip(b_rv3_r, 0.0, 2.50)), 5)},
        "verifier_ens34": {"temperature": round(float(np.clip(t_ver_r, 0.75, 1.25)), 5), "bias": round(float(np.clip(b_ver_r, -0.35, 0.50)), 5)},
        "t3_adapter": {"temperature": round(float(np.clip(t_adp_r, 0.65, 1.50)), 5), "bias": round(float(np.clip(b_adp_r, -0.50, 1.50)), 5)},
        "intra_blank_hardneg": intra_blank_hardneg,
        "unseen_0814": unseen_metrics,
    }


def _eval_flat_wave2(
    villa_models: dict[str, Path],
    adapters: dict[str, tuple[DinoVolTeacherGuidedAdapter, str]],
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    device: torch.device,
    eval_units: list[tuple[str, Path]],
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]], str | None]:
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
            "anchors": compute_scroll_anchors(stack, voxel_size_um=float(lbl["voxel_um"])),
        }

    pred_cache: dict[str, dict[str, np.ndarray]] = {}
    coh_cache: dict[str, float] = {}
    results: dict[str, Any] = {}

    def _record(vkey: str, extra: dict[str, Any] | None = None) -> None:
        results[vkey] = {"units": {}, **(extra or {})}
        for uname, udata in loaded_units.items():
            m = _eval_surface(pred_cache[vkey][uname], udata["pos"], udata["neg"], gt_skel=udata["gt_skel"])
            results[vkey]["units"][uname] = m
            cl_str = f"{m['roc_auc_centreline']:.4f}" if m["roc_auc_centreline"] is not None else "n/a"
            print(
                f"[p3w2-flat] {vkey:24s} | {uname:10s} | AUC={m['roc_auc_mask']:.4f} (cl={cl_str}) | "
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

    # 1. Villa baseline models.
    loaded_mkey: str | None = None
    cm = None
    for vkey, mkey, use_q4 in (
        ("reader_v3", "reader_v3", False),
        ("reader_v3_q4fft", "reader_v3", True),
        ("p2_run3_final2400", "p2_run3_final2400", False),
        ("p2_run4_final2400", "p2_run4_final2400", False),
    ):
        if mkey not in villa_models or not villa_models[mkey].is_file():
            continue
        if loaded_mkey != mkey:
            if cm is not None:
                del cm
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            cm = _load_villa_reader(villa_models[mkey], device)
            loaded_mkey = mkey
        pred_cache[vkey] = {}
        for uname, udata in loaded_units.items():
            rev = udata["canonical_dir"] == "REV"
            p_map, meta = infer_flat_stack(cm, udata["stack"], device, reverse_z=rev, q4_align=use_q4, anchors=udata["anchors"])
            pred_cache[vkey][uname] = p_map
            if use_q4:
                coh_cache[uname] = float(meta["coherence"])
        _record(vkey, {"q4_align": use_q4})

    if cm is not None:
        del cm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "p2_run3_final2400" in pred_cache and "p2_run4_final2400" in pred_cache:
        pred_cache["p2_ens_34_final2400"] = {
            u: (0.5 * (pred_cache["p2_run3_final2400"][u] + pred_cache["p2_run4_final2400"][u])).astype(np.float32)
            for u in loaded_units
        }
        _record("p2_ens_34_final2400")

    # 2. Wave 2 DinoVol Teacher-Guided Adapters (`T3-2`, `T3-3`, plus fast 4-way XY TTA on winning adapter).
    for akey, (adp, amode) in adapters.items():
        pred_cache[akey] = {}
        for uname, udata in loaded_units.items():
            rev = udata["canonical_dir"] == "REV"
            pred_cache[akey][uname] = infer_adapter_flat_stack(
                adp,
                encoder,
                sampler,
                normalizer,
                udata["stack"],
                udata["anchors"],
                device,
                mode=amode,
                reverse_z=rev,
                patch_xy=128,
                overlap=0.5,
                batch_size=None,
                d4_tta=False,
            )
        _record(akey, {"adapter_mode": amode, "d4_tta": False})

    # Dynamically pick winning adapter by mean zero-shot AUC across 0841 + 1447 (tie-break: t3_2_flat_swa).
    prim_adp: str | None = None
    if adapters:
        ranked_adps: list[tuple[float, int, str]] = []
        for akey in adapters:
            m0841 = float(results.get(akey, {}).get("mean_0841_auc", 0.5))
            m1447 = float(results.get(akey, {}).get("mean_1447_auc", 0.5))
            ranked_adps.append((0.5 * (m0841 + m1447), 1 if akey == "t3_2_flat_swa" else 0, akey))
        ranked_adps.sort(reverse=True)
        prim_adp = ranked_adps[0][2]
        print(f"[p3w2-flat] Selected winning adapter for TTA & T3-4 fusion: {prim_adp} ({[(k, round(s, 4)) for s, _, k in ranked_adps]})", flush=True)

        adp_win, mode_win = adapters[prim_adp]
        tta_key = f"{prim_adp}_tta"
        pred_cache[tta_key] = {}
        for uname, udata in loaded_units.items():
            rev = udata["canonical_dir"] == "REV"
            pred_cache[tta_key][uname] = infer_adapter_flat_stack(
                adp_win,
                encoder,
                sampler,
                normalizer,
                udata["stack"],
                udata["anchors"],
                device,
                mode=mode_win,
                reverse_z=rev,
                patch_xy=128,
                overlap=0.5,
                batch_size=None,
                d4_tta=True,
            )
        _record(tta_key, {"adapter_mode": mode_win, "d4_tta": True})

    # 3. Wave 1 & Wave 2 Fusions (`T3-1`, `T3-4 ver`, `T3-4 prim M=3`).
    if "reader_v3_q4fft" in pred_cache and "p2_ens_34_final2400" in pred_cache:
        fus_t31 = build_fusion_module(1.0, 0.0, 1.0, 0.0)
        fus_m3 = build_m3_fusion_module(rv3_weight=0.65, adapter_weight=0.35)
        pred_cache["t3_1_rescaled_fusion"] = {}
        if prim_adp is not None:
            pred_cache["t3_4_ver_fusion"] = {}
            pred_cache["t3_4_prim_fusion"] = {}

        for uname, udata in loaded_units.items():
            rev = udata["canonical_dir"] == "REV"
            slab17 = _center_window_17(udata["stack"], depth=17, reverse=rev)
            coh = coh_cache.get(uname)
            p_rv3 = pred_cache["reader_v3_q4fft"][uname]
            p_ver = pred_cache["p2_ens_34_final2400"][uname]
            pred_cache["t3_1_rescaled_fusion"][uname] = apply_fusion_2d(
                fus_t31, p_rv3, p_ver, slab17, udata["anchors"], coherence_val=coh, rescale_primary_ls05=True, device=device
            )
            if prim_adp is not None:
                p_adp = pred_cache[prim_adp][uname]
                pred_cache["t3_4_ver_fusion"][uname] = apply_fusion_2d(
                    fus_t31,
                    p_rv3,
                    0.5 * (p_ver + p_adp),
                    slab17,
                    udata["anchors"],
                    coherence_val=coh,
                    rescale_primary_ls05=True,
                    device=device,
                )
                pred_cache["t3_4_prim_fusion"][uname] = apply_m3_fusion_2d(
                    fus_m3, p_rv3, p_adp, p_ver, slab17, udata["anchors"], coherence_val=coh, device=device
                )

        _record("t3_1_rescaled_fusion", {"fusion": "T3-1_LS05Rescaled"})
        if prim_adp is not None:
            _record("t3_4_ver_fusion", {"fusion": f"T3-4_ver_comb({prim_adp})"})
            _record("t3_4_prim_fusion", {"fusion": f"T3-4_M3_prim({prim_adp})"})

    # 4. Paired 512-px bootstrap 95% CIs vs reader_v3_q4fft + H3B1-C vs H3B1-B.
    ref_key = "reader_v3_q4fft" if "reader_v3_q4fft" in pred_cache else "reader_v3"
    for vkey in results:
        if vkey == ref_key:
            continue
        ci_map: dict[str, Any] = {}
        for uname in ("0841_w00", "1447_w058"):
            if uname in pred_cache[vkey] and uname in pred_cache[ref_key]:
                ud = loaded_units[uname]
                ci_map[uname] = tile_bootstrap_auc_diff(
                    pred_cache[vkey][uname], pred_cache[ref_key][uname], ud["pos"], ud["neg"], tile=512, samples=400, seed=42
                )
        results[vkey][f"paired_bootstrap_vs_{ref_key}"] = ci_map

    if "t3_3_cyl144_swa" in pred_cache and "t3_2_flat_swa" in pred_cache:
        h3b1_ci: dict[str, Any] = {}
        for uname in ("0841_w00", "1447_w058"):
            if uname in loaded_units:
                ud = loaded_units[uname]
                h3b1_ci[uname] = tile_bootstrap_auc_diff(
                    pred_cache["t3_3_cyl144_swa"][uname],
                    pred_cache["t3_2_flat_swa"][uname],
                    ud["pos"],
                    ud["neg"],
                    tile=512,
                    samples=400,
                    seed=42,
                )
        results["t3_3_cyl144_swa"]["paired_bootstrap_vs_t3_2_flat_swa"] = h3b1_ci

    return results, pred_cache, prim_adp


def _splat_std_cube(
    probs_2d: Sequence[np.ndarray],
    pts_np: np.ndarray,
    nrm_np: np.ndarray,
    msk_np: np.ndarray,
    side: int,
) -> np.ndarray:
    out_val = np.zeros(side**3, dtype=np.float64)
    out_wt = np.zeros(side**3, dtype=np.float64)
    for k, prob_2d in enumerate(probs_2d):
        m_k = msk_np[k]
        if not np.any(m_k):
            continue
        p_pts = pts_np[k][m_k]
        p_nrm = nrm_np[k][m_k]
        v_flat = prob_2d[m_k]
        for depth in (-1, 0, 1, 2):
            q = np.rint(p_pts + float(depth) * p_nrm).astype(np.int64)
            inside = (q[:, 0] >= 0) & (q[:, 0] < side) & (q[:, 1] >= 0) & (q[:, 1] < side) & (q[:, 2] >= 0) & (q[:, 2] < side)
            j = q[inside, 0] * (side * side) + q[inside, 1] * side + q[inside, 2]
            np.add.at(out_val, j, v_flat[inside])
            np.add.at(out_wt, j, 1.0)
    out = np.zeros(side**3, dtype=np.float32)
    nz = out_wt > 1e-6
    out[nz] = np.clip(out_val[nz] / out_wt[nz], 0.0, 1.0).astype(np.float32)
    return out.reshape((side, side, side))


def _eval_track_a_wave2(
    villa_models: dict[str, Path],
    adapters: dict[str, tuple[DinoVolTeacherGuidedAdapter, str]],
    encoder: nn.Module,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    device: torch.device,
    *,
    max_cubes_per_scroll: int = 16,
    primary_adp_key: str | None = None,
) -> dict[str, Any]:
    """Run 6-preset `T3-0b` GPU splat sweep + cube-once `256^3` `T3-2`/`T3-3`/`T3-4` on 32 Track-A cubes."""
    from colab_eval_phase2 import _load_villa_reader, infer_flat_stack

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
    dense_field_audit: dict[str, Any] = {}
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
        n_band_ok, n_norm_ok = 0, 0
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
            n_band_ok += int(band_3d is not None)
            n_norm_ok += int(normal_3d is not None)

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
                    "mask_np": msk_k.detach().cpu().numpy().astype(bool),
                    "stacks_u8": stacks_u8,
                    "band_3d": band_3d,
                    "normal_3d": normal_3d,
                }
            )
        cube_cache[scroll_name] = entries
        dense_field_audit[scroll_name] = {"cubes": len(entries), "band_3d_verified": n_band_ok, "normal_3d_verified": n_norm_ok}
        print(f"[p3w2-3d] Extracted {len(entries)} cubes for {scroll_name} (band={n_band_ok}, norm={n_norm_ok})", flush=True)

    del surface_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Precompute CT-only unsupervised masks, bandmax4 voxel coords, and anti-bleed ray geometry ONCE per cube.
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
            q_band9 = None
            y_loc_u8 = None
            ab_c = None
            if int(in_cube.sum()) >= 200:
                p_loc = points[in_cube] - np.array([oz, oy, ox], dtype=np.float32)
                n_loc = normal[in_cube]
                y_loc = ink[in_cube]
                y_loc_u8 = y_loc.astype(np.uint8)
                q_band9 = np.stack(
                    [np.clip(np.rint(p_loc + float(off) * n_loc).astype(np.int64), 0, tool.SIDE - 1) for off in range(-4, 5)],
                    axis=1,
                )  # [N_gt, 9, 3]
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

    def _score_scroll_3d(label_key: str, scroll_name: str, entries: list[dict[str, Any]], pred_3d_list: list[np.ndarray], elapsed_s: float) -> dict[str, Any]:
        gt_scores, gt_labels = [], []
        unsup_sheet_e, unsup_air_spill = [], []
        ab_recto, ab_nbr, ab_air = [], [], []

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
                r_auc, nbr_b, air_s = score_antibleed_from_cache(pred_3d, sc["ab"])
                if r_auc is not None:
                    ab_recto.append(float(r_auc))
                if nbr_b is not None:
                    ab_nbr.append(float(nbr_b))
                if air_s is not None:
                    ab_air.append(float(air_s))

        auc_3d = float(roc_auc(np.concatenate(gt_labels).astype(np.int32), np.concatenate(gt_scores))) if gt_scores else 0.5
        sec_per_cube = elapsed_s / max(len(entries), 1)
        out = {
            "cubes_evaluated": len(entries),
            "auc_3d_bandmax4": round(auc_3d, 4),
            "sec_per_cube": round(sec_per_cube, 2),
            "elai_recto_auc": round(float(np.mean(ab_recto)), 4) if ab_recto else None,
            "elai_nbr_bleed": round(float(np.mean(ab_nbr)), 4) if ab_nbr else None,
            "elai_air_spill": round(float(np.mean(ab_air)), 4) if ab_air else None,
            "hessian_sheet_energy": round(float(np.mean(unsup_sheet_e)), 4) if unsup_sheet_e else None,
            "hessian_air_spill": round(float(np.mean(unsup_air_spill)), 4) if unsup_air_spill else None,
        }
        print(
            f"[p3w2-3d] {label_key:46s} | {scroll_name:9s} | 3D-AUC={auc_3d:.4f} | "
            f"recto={out['elai_recto_auc']} | nbr={out['elai_nbr_bleed']} | "
            f"air={out['elai_air_spill']} | H={out['hessian_sheet_energy']} | {sec_per_cube:.2f}s/c",
            flush=True,
        )
        return out

    # Step 1: Infer 2D sheet probabilities across all 32 cubes for Villa baselines + cube-once 256^3 DinoVol adapters.
    sheet_probs: dict[str, dict[str, list[list[np.ndarray]]]] = {}
    sheet_coh: dict[str, list[list[float]]] = {}
    infer_elapsed: dict[str, dict[str, float]] = {}

    for vkey, mkey, use_q4 in (
        ("reader_v3_q4fft", "reader_v3", True),
        ("p2_run3_final2400", "p2_run3_final2400", False),
        ("p2_run4_final2400", "p2_run4_final2400", False),
    ):
        if mkey not in villa_models or not villa_models[mkey].is_file():
            continue
        cm = _load_villa_reader(villa_models[mkey], device)
        sheet_probs[vkey] = {}
        infer_elapsed[vkey] = {}
        for scroll_name, entries in cube_cache.items():
            t0 = time.time()
            s_list, c_list = [], []
            for ent in entries:
                cp, cc = [], []
                for stack_u8 in ent["stacks_u8"]:
                    p2d, meta = infer_flat_stack(
                        cm, stack_u8, device, patch_xy=128, overlap=0.5, batch_size=24, reverse_z=False, q4_align=use_q4, anchors=ent["anchors"]
                    )
                    cp.append(p2d.astype(np.float32, copy=False))
                    if use_q4:
                        cc.append(float(meta["coherence"]))
                s_list.append(cp)
                if use_q4:
                    c_list.append(cc)
            infer_elapsed[vkey][scroll_name] = time.time() - t0
            sheet_probs[vkey][scroll_name] = s_list
            if use_q4:
                sheet_coh[scroll_name] = c_list
        del cm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Cube-once 256^3 teacher pyramid shared across T3-2 and T3-3!
    if adapters:
        adp_only = {k: v[0] for k, v in adapters.items()}
        for akey in adp_only:
            sheet_probs[akey] = {}
            infer_elapsed[akey] = {}
        for scroll_name, entries in cube_cache.items():
            t0 = time.time()
            per_adp_scroll: dict[str, list[list[np.ndarray]]] = {k: [] for k in adp_only}
            for ent in entries:
                res_cube = infer_adapter_cube_sheets(
                    adp_only,
                    encoder,
                    sampler,
                    normalizer,
                    ent["raw_u8"],
                    ent["points_np"],
                    ent["normals_np"],
                    ent["mask_np"],
                    ent["stacks_u8"],
                    ent["anchors"],
                    device,
                    patch_xy=128,
                    overlap=0.5,
                    tile_batch=8,
                )
                assert isinstance(res_cube, dict)
                for akey in adp_only:
                    per_adp_scroll[akey].append(res_cube[akey])
            dt_adp = time.time() - t0
            for akey in adp_only:
                sheet_probs[akey][scroll_name] = per_adp_scroll[akey]
                infer_elapsed[akey][scroll_name] = dt_adp / max(1, len(adp_only))
            print(f"[p3w2-3d] Cube-once 256^3 adapter inference ({list(adp_only)}) on {scroll_name} in {dt_adp:.1f}s", flush=True)

    # Step 2: Build fused 2D sheet probabilities (T3-1, T3-4 ver, T3-4 prim M=3) using winning adapter.
    prim_adp = (
        primary_adp_key
        if (primary_adp_key is not None and primary_adp_key in sheet_probs)
        else ("t3_2_flat_swa" if "t3_2_flat_swa" in sheet_probs else next(iter(adapters), None))
    )
    print(f"[p3w2-3d] Selected primary adapter for Track-A T3-4 fusion: {prim_adp}", flush=True)
    if "reader_v3_q4fft" in sheet_probs and "p2_run3_final2400" in sheet_probs and "p2_run4_final2400" in sheet_probs:
        fus_t31 = build_fusion_module(1.0, 0.0, 1.0, 0.0)
        fus_m3 = build_m3_fusion_module(rv3_weight=0.65, adapter_weight=0.35)
        fkeys = ["t3_1_rescaled_fusion"] + (["t3_4_ver_fusion", "t3_4_prim_fusion"] if prim_adp else [])
        for fk in fkeys:
            sheet_probs[fk] = {}
            infer_elapsed[fk] = {}

        for scroll_name, entries in cube_cache.items():
            t0 = time.time()
            c_t31, c_ver, c_prim = [], [], []
            for c_idx, ent in enumerate(entries):
                p_rv3_l = sheet_probs["reader_v3_q4fft"][scroll_name][c_idx]
                p_v3_l = sheet_probs["p2_run3_final2400"][scroll_name][c_idx]
                p_v4_l = sheet_probs["p2_run4_final2400"][scroll_name][c_idx]
                p_adp_l = sheet_probs[prim_adp][scroll_name][c_idx] if prim_adp else None
                coh_l = sheet_coh.get(scroll_name, [[] for _ in entries])[c_idx]
                s_t31, s_ver, s_prim = [], [], []
                for s_idx, stack_u8 in enumerate(ent["stacks_u8"]):
                    p_ver = 0.5 * (p_v3_l[s_idx] + p_v4_l[s_idx])
                    coh_v = coh_l[s_idx] if s_idx < len(coh_l) else None
                    s_t31.append(apply_fusion_2d(fus_t31, p_rv3_l[s_idx], p_ver, stack_u8, ent["anchors"], coherence_val=coh_v, rescale_primary_ls05=True, device=device))
                    if p_adp_l is not None:
                        p_adp = p_adp_l[s_idx]
                        s_ver.append(apply_fusion_2d(fus_t31, p_rv3_l[s_idx], 0.5 * (p_ver + p_adp), stack_u8, ent["anchors"], coherence_val=coh_v, rescale_primary_ls05=True, device=device))
                        s_prim.append(apply_m3_fusion_2d(fus_m3, p_rv3_l[s_idx], p_adp, p_ver, stack_u8, ent["anchors"], coherence_val=coh_v, device=device))
                c_t31.append(s_t31)
                if p_adp_l is not None:
                    c_ver.append(s_ver)
                    c_prim.append(s_prim)
            dt_f = time.time() - t0
            base_t = infer_elapsed["reader_v3_q4fft"][scroll_name] + infer_elapsed["p2_run3_final2400"][scroll_name] + infer_elapsed["p2_run4_final2400"][scroll_name]
            sheet_probs["t3_1_rescaled_fusion"][scroll_name] = c_t31
            infer_elapsed["t3_1_rescaled_fusion"][scroll_name] = base_t + dt_f / max(1, len(fkeys))
            if prim_adp:
                sheet_probs["t3_4_ver_fusion"][scroll_name] = c_ver
                sheet_probs["t3_4_prim_fusion"][scroll_name] = c_prim
                adp_t = infer_elapsed[prim_adp][scroll_name]
                infer_elapsed["t3_4_ver_fusion"][scroll_name] = base_t + adp_t + dt_f / len(fkeys)
                infer_elapsed["t3_4_prim_fusion"][scroll_name] = base_t + adp_t + dt_f / len(fkeys)

    # Step 3: Full 6-preset T3-0b GPU splat sweep across all 6 evaluated readers.
    eval_readers = [
        r
        for r in ("reader_v3_q4fft", "t3_2_flat_swa", "t3_3_cyl144_swa", "t3_1_rescaled_fusion", "t3_4_ver_fusion", "t3_4_prim_fusion")
        if r in sheet_probs
    ]
    track_a_out: dict[str, Any] = {"dense_field_audit": dense_field_audit}
    for rkey in eval_readers:
        for pname in SPLAT_PRESETS:
            track_a_out[f"{rkey}_{pname}"] = {"reader": rkey, "splat_mode": pname, "scrolls": {}}

    # 3A. `std` baseline.
    for rkey in eval_readers:
        for scroll_name, entries in cube_cache.items():
            t0 = time.time()
            preds_std = [
                _splat_std_cube(sheet_probs[rkey][scroll_name][c_idx], ent["points_np"], ent["normals_np"], ent["mask_np"], int(tool.SIDE))
                for c_idx, ent in enumerate(entries)
            ]
            splat_s = time.time() - t0
            res_s = _score_scroll_3d(f"{rkey}_std", scroll_name, entries, preds_std, infer_elapsed[rkey][scroll_name] + splat_s)
            res_s["splat_sec_per_cube"] = round(splat_s / max(len(entries), 1), 3)
            track_a_out[f"{rkey}_std"]["scrolls"][scroll_name] = res_s

    # 3B. GPU-batched 5 pressed-seam presets sharing unique slab profiles per cube.
    ps_presets = [p for p in SPLAT_PRESETS if p != "std"]

    def _profile_sig(cfg: dict[str, Any]) -> tuple[Any, ...]:
        return (
            float(cfg["core_pap_offset_sig"]),
            float(cfg["core_pap_floor"]),
            float(cfg["sigma_recto_decay"]),
            float(cfg["sigma_verso_decay"]),
            tuple(float(v) for v in cfg["support_range"]),
        )

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for scroll_name, entries in cube_cache.items():
        preds_map: dict[tuple[str, str], list[np.ndarray]] = {(r, p): [] for r in eval_readers for p in ps_presets}
        apply_s_map: dict[tuple[str, str], float] = {(r, p): 0.0 for r in eval_readers for p in ps_presets}
        prep_s_map: dict[str, float] = {p: 0.0 for p in ps_presets}

        for c_idx, ent in enumerate(entries):
            stacks_f32 = [s.astype(np.float32) for s in ent["stacks_u8"]]
            prof_cache: dict[tuple[Any, ...], tuple[Any, float]] = {}

            for pname in ps_presets:
                cfg = SPLAT_PRESETS[pname]
                psig = _profile_sig(cfg)
                if psig not in prof_cache:
                    _sync()
                    t_p = time.time()
                    profs = backproject_slabs_batch_torch(
                        stacks_f32,
                        anchors=ent["anchors"],
                        recto_side="neg",
                        layers=layers.astype(np.float32),
                        sigma_recto_decay=float(cfg["sigma_recto_decay"]),
                        sigma_verso_decay=float(cfg["sigma_verso_decay"]),
                        use_fiber_jump=True,
                        core_pap_offset_sig=float(cfg["core_pap_offset_sig"]),
                        core_pap_floor=float(cfg["core_pap_floor"]),
                        support_range=tuple(cfg["support_range"]),
                        device=device,
                    )
                    _sync()
                    prof_cache[psig] = (profs, time.time() - t_p)

                profs, dt_prof = prof_cache[psig]
                _sync()
                t_prep = time.time()
                prep = prepare_pressed_seam_cube(
                    ent["points_np"],
                    ent["normals_np"],
                    ent["mask_np"],
                    stacks_f32,
                    ent["raw_u8"],
                    anchors=ent["anchors"],
                    band_3d=ent["band_3d"] if cfg["use_dense"] else None,
                    normal_3d=ent["normal_3d"] if cfg["use_dense"] else None,
                    layers=layers.astype(np.float32),
                    splat_offsets=tuple(cfg["splat_offsets"]),
                    tau_recto_comp=float(cfg["tau_recto_comp"]),
                    tau_verso_comp=float(cfg["tau_verso_comp"]),
                    s_null_anchor=float(cfg["s_null_anchor"]),
                    use_fiber_jump=True,
                    core_pap_offset_sig=float(cfg["core_pap_offset_sig"]),
                    core_pap_floor=float(cfg["core_pap_floor"]),
                    sigma_recto_decay=float(cfg["sigma_recto_decay"]),
                    sigma_verso_decay=float(cfg["sigma_verso_decay"]),
                    support_range=tuple(cfg["support_range"]),
                    voxel_air_suppress=float(cfg["voxel_air_suppress"]),
                    device=device,
                    precomputed_profiles=profs,
                )
                _sync()
                prep_s_map[pname] += dt_prof + (time.time() - t_prep)

                for rkey in eval_readers:
                    r_probs = sheet_probs[rkey][scroll_name][c_idx]
                    t_a = time.time()
                    v3d = apply_prepared_pressed_seam_cube(prep, r_probs)
                    _sync()
                    apply_s_map[(rkey, pname)] += time.time() - t_a
                    preds_map[(rkey, pname)].append(v3d)
                del prep

            prof_cache.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for rkey in eval_readers:
            for pname in ps_presets:
                out_key = f"{rkey}_{pname}"
                splat_s = prep_s_map[pname] + apply_s_map[(rkey, pname)]
                res_s = _score_scroll_3d(out_key, scroll_name, entries, preds_map[(rkey, pname)], infer_elapsed[rkey][scroll_name] + splat_s)
                res_s["splat_sec_per_cube"] = round(splat_s / max(len(entries), 1), 3)
                track_a_out[out_key]["scrolls"][scroll_name] = res_s

    return track_a_out


def _render_wave2_visuals(
    pred_cache: dict[str, dict[str, np.ndarray]],
    track_a_res: dict[str, Any],
    eval_units: list[tuple[str, Path]],
    out_png: Path,
) -> None:
    show_units = [u for u in eval_units if u[0] in ("0841_w00", "1447_w058")]
    show_models = [
        k
        for k in ("reader_v3_q4fft", "t3_2_flat_swa", "t3_3_cyl144_swa", "t3_1_rescaled_fusion", "t3_4_ver_fusion", "t3_4_prim_fusion")
        if k in pred_cache
    ]
    if not show_units or not show_models:
        return

    n_rows = len(show_units) + 1
    n_cols = 2 + len(show_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.6 * n_rows), dpi=140)

    for r, (uname, udir) in enumerate(show_units):
        stack = np.load(udir / "stack_u8.npy")
        lbl = np.load(udir / "labels.npz")
        mid = stack[stack.shape[0] // 2]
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
        axes[r, 0].set_title(f"{uname} CT", fontsize=8.5)
        axes[r, 1].imshow(pos[sl], cmap="magma", vmin=0, vmax=1)
        axes[r, 1].set_title(f"{uname} GT", fontsize=8.5)
        for c_idx, mkey in enumerate(show_models):
            p = pred_cache[mkey][uname][sl]
            if mkey == "reader_v3_q4fft":
                p = rescale_ls05_prob(p)
            axes[r, 2 + c_idx].imshow(p, cmap="inferno", vmin=0.0, vmax=1.0)
            axes[r, 2 + c_idx].set_title(mkey.replace("_final2400", ""), fontsize=8.0)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])

    for c_idx in range(n_cols):
        axes[-1, c_idx].axis("off")

    bar_ax = fig.add_subplot(n_rows, 1, n_rows)
    base_r = "reader_v3_q4fft" if "reader_v3_q4fft_std" in track_a_res else "t3_1_rescaled_fusion"
    bar_keys = [
        f"{base_r}_{p}" for p in SPLAT_PRESETS if f"{base_r}_{p}" in track_a_res and "PHerc1447" in track_a_res[f"{base_r}_{p}"].get("scrolls", {})
    ]
    if bar_keys:
        xs = np.arange(len(bar_keys))
        nbrs = [float(track_a_res[k]["scrolls"]["PHerc1447"].get("elai_nbr_bleed") or 0.0) for k in bar_keys]
        airs = [float(track_a_res[k]["scrolls"]["PHerc1447"].get("elai_air_spill") or 0.0) for k in bar_keys]
        auc1447 = [float(track_a_res[k]["scrolls"]["PHerc1447"].get("auc_3d_bandmax4") or 0.0) for k in bar_keys]
        auc0841 = [float(track_a_res[k]["scrolls"].get("PHerc0841", {}).get("auc_3d_bandmax4") or 0.0) for k in bar_keys]
        w_b = 0.20
        bar_ax.bar(xs - 1.5 * w_b, nbrs, width=w_b, label="1447 nbr_bleed (<=0.15)", color="#ff5555")
        bar_ax.bar(xs - 0.5 * w_b, airs, width=w_b, label="1447 air_spill (<=0.20)", color="#ffb86c")
        bar_ax.bar(xs + 0.5 * w_b, auc1447, width=w_b, label="1447 3D-AUC", color="#50fa7b")
        bar_ax.bar(xs + 1.5 * w_b, auc0841, width=w_b, label="0841 3D-AUC", color="#8be9fd")
        bar_ax.axhline(0.15, color="#ff5555", linestyle="--", linewidth=1.0, alpha=0.7)
        bar_ax.axhline(0.20, color="#ffb86c", linestyle=":", linewidth=1.0, alpha=0.7)
        bar_ax.set_xticks(xs)
        bar_ax.set_xticklabels([k.replace(f"{base_r}_", "") for k in bar_keys], fontsize=8)
        bar_ax.set_ylim(0.0, 1.0)
        bar_ax.legend(loc="upper right", ncol=2, fontsize=7.5)
        bar_ax.set_title(f"Phase 3 Wave 2 — T3-0b 6-Preset Splat Ablation on {base_r} (Real 256^3 Cubes)", fontsize=9.5)
        bar_ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 3 Wave 2 — T3-0b Splat Gate Lock, DinoVol Adapters (T3-2/T3-3) & T3-4 Multi-Reader Fusion", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader-v3", type=Path, required=True)
    parser.add_argument("--verifier-3", type=Path, required=True)
    parser.add_argument("--verifier-4", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--t3-2-ckpt", type=Path, default=None, help="Path to T3-2 flat_physical256 swa_final.pth")
    parser.add_argument("--t3-3-ckpt", type=Path, default=None, help="Path to T3-3 cyl144_physical256 swa_final.pth")
    parser.add_argument("--max-cubes", type=int, default=16)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-cal-json", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args(argv)

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    villa_models = {
        "reader_v3": args.reader_v3,
        "p2_run3_final2400": args.verifier_3,
        "p2_run4_final2400": args.verifier_4,
    }

    encoder, teacher_meta = load_frozen_dinovol_teacher(args.backbone_ckpt, device, rope_mode="physical_256")
    sampler = CompassRoPEParitySampler().to(device).eval()
    normalizer = PhysicsRadiometricNormalizer(mode="eb_phys3").to(device).eval()

    adapters: dict[str, tuple[DinoVolTeacherGuidedAdapter, str]] = {}
    if args.t3_2_ckpt is not None and args.t3_2_ckpt.is_file():
        m2, meta2 = load_wave2_adapter(args.t3_2_ckpt, device)
        adapters["t3_2_flat_swa"] = (m2, str(meta2.get("mode", "flat_physical256")))
    if args.t3_3_ckpt is not None and args.t3_3_ckpt.is_file():
        m3, meta3 = load_wave2_adapter(args.t3_3_ckpt, device)
        adapters["t3_3_cyl144_swa"] = (m3, str(meta3.get("mode", "cyl144_physical256")))

    cal_info = _eval_calibration_and_0814(villa_models, adapters, encoder, sampler, normalizer, device)
    args.out_cal_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_cal_json.write_text(json.dumps(cal_info, indent=2) + "\n", encoding="utf-8")

    eval_units: list[tuple[str, Path]] = []
    for u in ("0841_w00", "0841_agA", "0841_agB"):
        d = BENCH_ROOT / "0841" / u
        if (d / "stack_u8.npy").is_file():
            eval_units.append((u, d))
    for seg in ("w058", "w060"):
        d = BENCH_ROOT / "1447" / seg
        if (d / "stack_u8.npy").is_file():
            eval_units.append((f"1447_{seg}", d))

    flat_res, pred_cache, winning_adp = _eval_flat_wave2(villa_models, adapters, encoder, sampler, normalizer, device, eval_units)
    track_a_res = _eval_track_a_wave2(
        villa_models,
        adapters,
        encoder,
        sampler,
        normalizer,
        device,
        max_cubes_per_scroll=int(args.max_cubes),
        primary_adp_key=winning_adp,
    )
    gate_report = evaluate_wave2_promotion_gates(
        track_a_res, flat_res=flat_res, unseen_0814=cal_info.get("unseen_0814")
    )

    payload = {
        "device": str(device),
        "teacher_meta": teacher_meta,
        "total_elapsed_s": round(time.time() - t0, 1),
        "calibration": cal_info,
        "flat_benchmarks": flat_res,
        "track_a_3d_crops": track_a_res,
        "promotion_gates": gate_report,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _render_wave2_visuals(pred_cache, track_a_res, eval_units, args.out_png)
    print(
        f"[p3w2-eval] Complete in {payload['total_elapsed_s']}s | "
        f"any_T3_0b_passed={gate_report['any_t3_0b_preset_passed_all_gates']} | "
        f"recommended_splat={gate_report['recommended_pilot_splat']} | "
        f"recommended_fusion={gate_report['recommended_pilot_fusion']} | "
        f"recommended_adapter={gate_report['recommended_adapter']} -> {args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
