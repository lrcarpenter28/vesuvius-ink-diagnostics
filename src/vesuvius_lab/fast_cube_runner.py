"""Cross-sheet GPU mega-batching & GPU-native Q4^FFT rotation for sub-15 s/cube Track-A inference.

Eliminates two verified Phase 3 Wave 2 Colab A100 bottlenecks without altering predictions:
  1. Per-sheet `B=1` `384x384` (and tiny-tile `128x128`) Python loops across `K = 22..46` extracted
     sheets per `256^3` cube -> replaced by unified cross-sheet tile mega-batching (`batch_size=24..64`).
  2. Per-sheet CPU `scipy.ndimage.rotate` forward/inverse `Q4^FFT` rotation (`2*K` CPU calls/cube) ->
     replaced by GPU `float32` `F.grid_sample(..., align_corners=True)` matching `scipy.ndimage.rotate`
     interior pixels to `< 1e-6` MAE.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats
from vesuvius_lab.crop3d_adapter import (
    align_slab_to_fiber_axis,
    estimate_tangent_fiber_angle,
    unrotate_prediction_map,
)
from vesuvius_lab.turn3_operators import (
    CompassRoPEParitySampler,
    DinoVolTeacherGuidedAdapter,
)


def _tile_starts(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] + patch < length:
        starts.append(length - patch)
    return starts


def _hann_window_2d(patch_xy: int) -> np.ndarray:
    hann1d = np.hanning(int(patch_xy) + 2)[1:-1].astype(np.float32)
    return np.outer(hann1d, hann1d).clip(min=1e-3).astype(np.float32, copy=False)


@torch.inference_mode()
def align_slab_to_fiber_axis_torch(
    ct_slab_dhw: np.ndarray | torch.Tensor,
    angle_deg: float,
    *,
    fill_value: float | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """GPU/CPU PyTorch CCW rotation of `(D, H, W)` matching `crop3d_adapter.align_slab_to_fiber_axis`.

    Uses `align_corners=True` index coordinates so interior bilinear interpolation matches
    `scipy.ndimage.rotate(..., axes=(2, 1), reshape=True, order=1)` to `< 1e-6` MAE.
    """
    dev = (
        torch.device(device)
        if device is not None
        else (ct_slab_dhw.device if isinstance(ct_slab_dhw, torch.Tensor) else torch.device("cpu"))
    )
    if isinstance(ct_slab_dhw, torch.Tensor):
        slab_t = ct_slab_dhw.to(device=dev, dtype=torch.float32)
    else:
        slab_t = torch.from_numpy(np.ascontiguousarray(ct_slab_dhw, dtype=np.float32)).to(dev)

    if slab_t.ndim != 3:
        raise ValueError(f"Expected 3D slab (D, H, W), got shape {tuple(slab_t.shape)}")
    d_len, h, w = (int(v) for v in slab_t.shape)
    if fill_value is None:
        cval = float(torch.quantile(slab_t.reshape(-1), 0.10).item()) if slab_t.numel() <= 2_000_000 else float(
            np.percentile(slab_t.detach().cpu().numpy(), 10.0)
        )
    else:
        cval = float(fill_value)

    ang = float(angle_deg)
    if abs(ang) < 1e-3:
        return slab_t.clone(), {
            "angle_deg": 0.0,
            "orig_hw": (h, w),
            "rot_hw": (h, w),
            "fill_value": cval,
        }

    rad = math.radians(ang)
    c, s = math.cos(rad), math.sin(rad)
    hr = max(1, int(round(abs(h * c) + abs(w * s))))
    wr = max(1, int(round(abs(w * c) + abs(h * s))))

    yo = torch.arange(hr, device=dev, dtype=torch.float32) - 0.5 * (hr - 1.0)
    xo = torch.arange(wr, device=dev, dtype=torch.float32) - 0.5 * (wr - 1.0)
    gy, gx = torch.meshgrid(yo, xo, indexing="ij")

    xi = c * gx - s * gy + 0.5 * (w - 1.0)
    yi = s * gx + c * gy + 0.5 * (h - 1.0)
    in_bounds = (xi >= 0.0) & (xi <= float(w - 1)) & (yi >= 0.0) & (yi <= float(h - 1))

    nx = (2.0 * xi / max(float(w - 1), 1.0)) - 1.0
    ny = (2.0 * yi / max(float(h - 1), 1.0)) - 1.0
    grid = torch.stack([nx, ny], dim=-1).unsqueeze(0)  # [1, hr, wr, 2]

    shifted = (slab_t - cval).unsqueeze(0)  # [1, D, H, W]
    sampled = F.grid_sample(shifted, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    rot = torch.where(in_bounds.unsqueeze(0), sampled + cval, torch.full_like(sampled, cval))
    return rot, {
        "angle_deg": ang,
        "orig_hw": (h, w),
        "rot_hw": (hr, wr),
        "fill_value": cval,
    }


@torch.inference_mode()
def unrotate_prediction_map_torch(
    pred_rot_hw: np.ndarray | torch.Tensor,
    meta: Mapping[str, Any],
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Invert `align_slab_to_fiber_axis_torch` directly onto `(orig_h, orig_w)` in one `grid_sample`."""
    dev = (
        torch.device(device)
        if device is not None
        else (pred_rot_hw.device if isinstance(pred_rot_hw, torch.Tensor) else torch.device("cpu"))
    )
    if isinstance(pred_rot_hw, torch.Tensor):
        pred_t = pred_rot_hw.to(device=dev, dtype=torch.float32)
    else:
        pred_t = torch.from_numpy(np.ascontiguousarray(pred_rot_hw, dtype=np.float32)).to(dev)

    if pred_t.ndim != 2:
        raise ValueError(f"Expected 2D prediction map (H, W), got shape {tuple(pred_t.shape)}")
    orig_h, orig_w = int(meta["orig_hw"][0]), int(meta["orig_hw"][1])
    ang = float(meta["angle_deg"])
    hr, wr = int(pred_t.shape[0]), int(pred_t.shape[1])

    if abs(ang) < 1e-3 and (hr, wr) == (orig_h, orig_w):
        return pred_t.clone()

    rad = math.radians(ang)
    c, s = math.cos(rad), math.sin(rad)

    # Exact inverse of forward map (x_in = c*xo - s*yo, y_in = s*xo + c*yo):
    # xo = c*x_in + s*y_in, yo = -s*x_in + c*y_in
    yi = torch.arange(orig_h, device=dev, dtype=torch.float32) - 0.5 * (orig_h - 1.0)
    xi = torch.arange(orig_w, device=dev, dtype=torch.float32) - 0.5 * (orig_w - 1.0)
    gy, gx = torch.meshgrid(yi, xi, indexing="ij")

    xo = c * gx + s * gy + 0.5 * (wr - 1.0)
    yo = -s * gx + c * gy + 0.5 * (hr - 1.0)
    in_bounds = (xo >= 0.0) & (xo <= float(wr - 1)) & (yo >= 0.0) & (yo <= float(hr - 1))

    nx = (2.0 * xo / max(float(wr - 1), 1.0)) - 1.0
    ny = (2.0 * yo / max(float(hr - 1), 1.0)) - 1.0
    grid = torch.stack([nx, ny], dim=-1).unsqueeze(0)

    out = F.grid_sample(
        pred_t.unsqueeze(0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0, 0]
    return torch.where(in_bounds, out, torch.zeros_like(out))


def make_villa_model_fn(
    cm: Any,
    *,
    logits_to_probs_fn: Callable[..., torch.Tensor] | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap a Villa `ConfiguredModel` into a callable `batch_bcdhw -> probs_b1hw`."""
    if logits_to_probs_fn is None:
        from vesuvius.ink_detection.inference.infer import logits_to_probabilities as _ltp

        logits_to_probs_fn = _ltp

    def _fn(batch_t: torch.Tensor) -> torch.Tensor:
        logits = cm.model(batch_t)
        h_p, w_p = int(batch_t.shape[-2]), int(batch_t.shape[-1])
        return logits_to_probs_fn(logits, image_hw=(h_p, w_p))

    return _fn


@torch.inference_mode()
def infer_flat_stacks_batched(
    model_fn: Callable[[torch.Tensor], torch.Tensor],
    stacks_u8: Sequence[np.ndarray],
    masks_bool: Sequence[np.ndarray] | None,
    device: torch.device | str,
    *,
    patch_xy: int = 384,
    overlap: float = 0.5,
    batch_size: int = 24,
    preprocess_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    q4_align: bool = False,
    anchors: ScrollAnchorStats | None = None,
    rotation_backend: str = "torch",
    min_rot_deg: float = 0.001,
    min_valid_frac: float = 0.0,
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Cross-sheet GPU mega-batched inference across all `K` extracted sheets in a 3D cube.

    Packs every `(sheet_k, y0, x0)` tile across all qualifying sheets into saturated `batch_size`
    GPU chunks instead of running `K` separate `B=1` passes per cube.
    """
    dev = torch.device(device)
    p_xy = max(64, min(int(patch_xy), 384))
    stride = max(32, int(round(p_xy * (1.0 - float(overlap)))))
    win = _hann_window_2d(p_xy)
    use_amp = (dev.type == "cuda") and (amp_dtype is not None)

    n_sheets = len(stacks_u8)
    out_probs: list[np.ndarray | None] = [None] * n_sheets
    out_meta: list[dict[str, Any]] = [{} for _ in range(n_sheets)]

    sheet_states: list[dict[str, Any]] = []
    tile_jobs: list[tuple[int, int, int, int, int]] = []  # (state_idx, y0, x0, vh, vw)

    for k, raw_stack in enumerate(stacks_u8):
        arr = np.asarray(raw_stack, dtype=np.float32)
        d_len, h0, w0 = arr.shape
        msk = np.asarray(masks_bool[k], dtype=bool) if masks_bool is not None else None
        valid_frac = float(msk.mean()) if msk is not None else 1.0
        if (msk is not None and not np.any(msk)) or valid_frac < float(min_valid_frac):
            out_probs[k] = np.zeros((h0, w0), dtype=np.float32)
            out_meta[k] = {
                "fiber_angle_deg": 0.0,
                "coherence": 0.0,
                "skipped": True,
                "valid_frac": round(valid_frac, 4),
            }
            continue

        rot_meta: dict[str, Any] | None = None
        meta_k: dict[str, Any] = {
            "fiber_angle_deg": 0.0,
            "coherence": 0.0,
            "skipped": False,
            "valid_frac": round(valid_frac, 4),
        }
        sub_np = arr
        if q4_align and min(h0, w0) >= 16:
            ang_info = estimate_tangent_fiber_angle(
                arr,
                valid_mask_hw=msk,
                method="q4_fft",
                tau_otsu=(float(anchors.tau_otsu) if anchors is not None else None),
                sigma_global=(float(anchors.sigma_global) if anchors is not None else None),
            )
            ang = float(ang_info["fiber_angle_deg"])
            meta_k["fiber_angle_deg"] = ang
            meta_k["coherence"] = float(ang_info["coherence"])
            if abs(ang) >= float(min_rot_deg):
                if rotation_backend == "torch":
                    rot_t, rot_meta = align_slab_to_fiber_axis_torch(arr, ang, device=dev)
                    sub_np = rot_t.detach().cpu().numpy()
                elif rotation_backend == "scipy":
                    sub_np, rot_meta = align_slab_to_fiber_axis(arr, ang)
                else:
                    raise ValueError(f"Unsupported rotation_backend={rotation_backend!r}")

        _, h_r, w_r = sub_np.shape
        ys = _tile_starts(h_r, p_xy, stride)
        xs = _tile_starts(w_r, p_xy, stride)

        s_idx = len(sheet_states)
        sheet_states.append(
            {
                "k": k,
                "sub_np": sub_np,
                "rot_meta": rot_meta,
                "acc": np.zeros((h_r, w_r), dtype=np.float32),
                "wsum": np.zeros((h_r, w_r), dtype=np.float32),
                "msk": msk,
                "h0": h0,
                "w0": w0,
            }
        )
        out_meta[k] = meta_k

        for y0 in ys:
            for x0 in xs:
                vh = min(h_r - y0, p_xy)
                vw = min(w_r - x0, p_xy)
                tile_jobs.append((s_idx, y0, x0, vh, vw))

    # Execute saturated cross-sheet GPU mega-batches.
    bs = max(1, int(batch_size))
    for i0 in range(0, len(tile_jobs), bs):
        chunk = tile_jobs[i0 : i0 + bs]
        tensors: list[torch.Tensor] = []
        for s_idx, y0, x0, vh, vw in chunk:
            sub_np = sheet_states[s_idx]["sub_np"]
            d_len = sub_np.shape[0]
            patch = np.zeros((d_len, p_xy, p_xy), dtype=np.float32)
            patch[:, :vh, :vw] = sub_np[:, y0 : y0 + vh, x0 : x0 + vw]
            norm = preprocess_fn(patch) if preprocess_fn is not None else (patch / 255.0)
            t = torch.from_numpy(np.ascontiguousarray(norm, dtype=np.float32))
            if t.ndim == 3:
                t = t.unsqueeze(0)
            tensors.append(t)

        batch_t = torch.stack(tensors, dim=0).to(device=dev, dtype=torch.float32, non_blocking=(dev.type == "cuda"))
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype or torch.float16, enabled=use_amp):
            probs_t = model_fn(batch_t)
        probs_np = probs_t.detach().float().cpu().numpy()
        if probs_np.ndim == 4:
            probs_np = probs_np[:, 0]

        for b_idx, (s_idx, y0, x0, vh, vw) in enumerate(chunk):
            st = sheet_states[s_idx]
            w2d = win[:vh, :vw]
            st["acc"][y0 : y0 + vh, x0 : x0 + vw] += probs_np[b_idx, :vh, :vw] * w2d
            st["wsum"][y0 : y0 + vh, x0 : x0 + vw] += w2d

    # Finalize Hann blending + inverse rotation per sheet.
    for st in sheet_states:
        k = st["k"]
        prob_map = st["acc"] / np.maximum(st["wsum"], 1e-6)
        if st["rot_meta"] is not None:
            if rotation_backend == "torch":
                prob_map = unrotate_prediction_map_torch(prob_map, st["rot_meta"], device=dev).detach().cpu().numpy()
            else:
                prob_map = unrotate_prediction_map(prob_map, st["rot_meta"])
        prob_map = np.clip(prob_map, 0.0, 1.0).astype(np.float32, copy=False)
        if st["msk"] is not None:
            prob_map = np.where(st["msk"], prob_map, 0.0).astype(np.float32, copy=False)
        out_probs[k] = prob_map

    final_probs = [
        p if p is not None else np.zeros(stacks_u8[k].shape[1:], dtype=np.float32)
        for k, p in enumerate(out_probs)
    ]
    return final_probs, out_meta


@torch.inference_mode()
def sample_cube_pyramid_batched(
    sampler: CompassRoPEParitySampler,
    teacher_pyr: Mapping[str, torch.Tensor],
    pts_bhw3: torch.Tensor,
    nrm_bhw3: torch.Tensor,
    cube_shape_zyx: tuple[int, int, int],
) -> dict[str, torch.Tensor]:
    """Zero-copy single-kernel batched sampling of a `B=1` 3D teacher pyramid across `B_tiles` tiles.

    Mathematically identical to calling `sampler(teacher_pyr, pts_bhw3[i], nrm_bhw3[i])` in a loop
    and concatenating along dim 0, while avoiding both `B_tiles` Python/CUDA launches and any
    `B_tiles`-fold copy of the `256^3` pyramid.
    """
    bs = int(pts_bhw3.shape[0])
    z_dim, y_dim, x_dim = (float(v) for v in cube_shape_zyx)

    def _sample_one(feat_3d: torch.Tensor, d_offsets: torch.Tensor, stride: int) -> torch.Tensor:
        pts = pts_bhw3[:, ::stride, ::stride, :].to(torch.float32)  # [bs, h_o, w_o, 3]
        nrm = nrm_bhw3[:, ::stride, ::stride, :].to(torch.float32)
        h_o, w_o = int(pts.shape[1]), int(pts.shape[2])
        d_off = int(d_offsets.numel())
        d_vec = d_offsets.to(device=pts.device, dtype=torch.float32).view(1, d_off, 1, 1, 1)
        coords = pts.unsqueeze(1) + d_vec * nrm.unsqueeze(1)  # [bs, d_off, h_o, w_o, 3]
        gz = 2.0 * (coords[..., 0] + 0.5) / z_dim - 1.0
        gy = 2.0 * (coords[..., 1] + 0.5) / y_dim - 1.0
        gx = 2.0 * (coords[..., 2] + 0.5) / x_dim - 1.0
        # Flatten (bs, d_off) into depth dim of a single B=1 5D grid_sample call -> zero copy!
        grid = torch.stack([gx, gy, gz], dim=-1).reshape(1, bs * d_off, h_o, w_o, 3).to(dtype=feat_3d.dtype)
        feat_1 = feat_3d[:1] if int(feat_3d.shape[0]) == 1 else feat_3d
        if int(feat_1.shape[0]) == 1:
            sampled = F.grid_sample(feat_1, grid, mode="bilinear", padding_mode="border", align_corners=False)
            c_dim = int(sampled.shape[1])
            return sampled.view(c_dim, bs, d_off, h_o, w_o).permute(1, 0, 2, 3, 4).contiguous()
        grid_b = grid.view(bs, d_off, h_o, w_o, 3)
        return F.grid_sample(feat_1, grid_b, mode="bilinear", padding_mode="border", align_corners=False)

    out: dict[str, torch.Tensor] = {}
    if "skip1" in teacher_pyr:
        s1 = _sample_one(teacher_pyr["skip1"], sampler.layers_d1, 1)
        if "refine1" in teacher_pyr:
            r1 = _sample_one(teacher_pyr["refine1"], sampler.layers_d1, 1)
            s1 = torch.cat([s1, r1], dim=1)
        out["s1_3d"] = s1
    if "skip2" in teacher_pyr:
        s2 = _sample_one(teacher_pyr["skip2"], sampler.layers_d2, 2)
        out["s2_2d"] = s2.flatten(1, 2)
    if "skip4" in teacher_pyr:
        s4 = _sample_one(teacher_pyr["skip4"], sampler.layers_d4, 4)
        out["s4_2d"] = s4.flatten(1, 2)
    if "tokens" in teacher_pyr:
        s8 = _sample_one(teacher_pyr["tokens"], sampler.layers_d8, 8)
        out["s8_2d"] = s8.flatten(1, 2)
    return out


@torch.inference_mode()
def infer_adapter_cube_sheets_batched(
    adapter_or_map: DinoVolTeacherGuidedAdapter | Mapping[str, DinoVolTeacherGuidedAdapter],
    encoder: nn.Module | None,
    sampler: CompassRoPEParitySampler,
    normalizer: PhysicsRadiometricNormalizer,
    raw_u8: np.ndarray,
    points_np: np.ndarray,
    normals_np: np.ndarray,
    mask_np: np.ndarray,
    stacks_u8: Sequence[np.ndarray],
    anchors: ScrollAnchorStats,
    device: torch.device | str,
    *,
    teacher_pyr: Mapping[str, torch.Tensor] | None = None,
    extract_teacher_fn: Callable[[nn.Module, torch.Tensor, torch.device, torch.dtype], dict[str, torch.Tensor]] | None = None,
    patch_xy: int = 128,
    overlap: float = 0.5,
    tile_batch: int = 32,
    min_valid_frac: float = 0.0,
    amp_dtype: torch.dtype | None = None,
) -> list[np.ndarray] | dict[str, list[np.ndarray]]:
    """Cross-sheet GPU mega-batched cube-once `256^3` `DinoVolTeacherGuidedAdapter` inference.

    Shares one `256^3` frozen teacher pyramid across all `K` sheets (and across multiple adapters)
    and packs all `(sheet_k, y, x)` `128x128` tiles into saturated `tile_batch` GPU chunks.
    """
    dev = torch.device(device)
    if amp_dtype is None:
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else torch.bfloat16)
    use_amp = (dev.type == "cuda") and (amp_dtype in (torch.float16, torch.bfloat16))

    single_mode = isinstance(adapter_or_map, nn.Module)
    adp_map: dict[str, DinoVolTeacherGuidedAdapter] = (
        {"_single": adapter_or_map} if single_mode else dict(adapter_or_map)
    )

    if teacher_pyr is None:
        if encoder is None or extract_teacher_fn is None:
            raise ValueError("Provide either precomputed `teacher_pyr` or both `encoder` and `extract_teacher_fn`.")
        cube_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(dev)
        pyr = extract_teacher_fn(encoder, cube_t, dev, amp_dtype)
    else:
        pyr = teacher_pyr

    cube_shape = tuple(int(v) for v in raw_u8.shape)
    p_xy = int(patch_xy)
    stride = max(32, int(round(p_xy * (1.0 - float(overlap)))))
    win = _hann_window_2d(p_xy)

    n_sheets = len(stacks_u8)
    out_by_name: dict[str, list[np.ndarray | None]] = {name: [None] * n_sheets for name in adp_map}
    sheet_states: list[dict[str, Any]] = []
    tile_jobs: list[tuple[int, int, int]] = []  # (state_idx, y, x)

    for k in range(n_sheets):
        pts = np.asarray(points_np[k], dtype=np.float32)
        nrm = np.asarray(normals_np[k], dtype=np.float32)
        msk = np.asarray(mask_np[k], dtype=bool)
        stk = np.asarray(stacks_u8[k], dtype=np.float32)
        h_s, w_s = int(stk.shape[1]), int(stk.shape[2])
        if (not np.any(msk)) or float(msk.mean()) < float(min_valid_frac):
            zeros = np.zeros((h_s, w_s), dtype=np.float32)
            for name in adp_map:
                out_by_name[name][k] = zeros.copy()
            continue

        pad_h = max(0, p_xy - h_s)
        pad_w = max(0, p_xy - w_s)
        if pad_h > 0 or pad_w > 0:
            pts_p = np.pad(pts, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            nrm_p = np.pad(nrm, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            stk_p = np.pad(stk, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        else:
            pts_p, nrm_p, stk_p = pts, nrm, stk

        h_eff, w_eff = int(stk_p.shape[1]), int(stk_p.shape[2])
        ys = _tile_starts(h_eff, p_xy, stride)
        xs = _tile_starts(w_eff, p_xy, stride)

        s_idx = len(sheet_states)
        sheet_states.append(
            {
                "k": k,
                "pts_p": pts_p,
                "nrm_p": nrm_p,
                "stk_p": stk_p,
                "msk": msk,
                "h_s": h_s,
                "w_s": w_s,
                "accs": {name: np.zeros((h_eff, w_eff), dtype=np.float32) for name in adp_map},
                "wsum": np.zeros((h_eff, w_eff), dtype=np.float32),
            }
        )
        for y in ys:
            for x in xs:
                tile_jobs.append((s_idx, y, x))

    # Execute saturated cross-sheet tile mega-batches across all K sheets.
    tb = max(1, int(tile_batch))
    for i0 in range(0, len(tile_jobs), tb):
        chunk = tile_jobs[i0 : i0 + tb]
        pts_batch_np = np.stack([sheet_states[s]["pts_p"][y : y + p_xy, x : x + p_xy] for s, y, x in chunk], axis=0)
        nrm_batch_np = np.stack([sheet_states[s]["nrm_p"][y : y + p_xy, x : x + p_xy] for s, y, x in chunk], axis=0)
        ct_batch_np = np.stack([sheet_states[s]["stk_p"][:, y : y + p_xy, x : x + p_xy] for s, y, x in chunk], axis=0)

        p_t = torch.from_numpy(np.ascontiguousarray(pts_batch_np, dtype=np.float32)).to(dev)
        n_t = torch.from_numpy(np.ascontiguousarray(nrm_batch_np, dtype=np.float32)).to(dev)
        # Zero-copy single-kernel batched sampling of the B=1 256^3 teacher pyramid across tile_batch!
        samp_b = sample_cube_pyramid_batched(sampler, pyr, p_t, n_t, cube_shape_zyx=cube_shape)
        ct_b = torch.from_numpy(np.ascontiguousarray(ct_batch_np, dtype=np.float32)).to(dev)
        x_phys = normalizer(
            ct_b,
            tau_otsu=float(anchors.tau_otsu),
            mu_global=float(anchors.mu_global),
            sigma_global=float(anchors.sigma_global),
        )

        for name, adp in adp_map.items():
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                logits = adp(x_phys, samp_b)
            probs = torch.sigmoid(logits.float())[:, 0].detach().cpu().numpy()
            for (s_idx, y, x), p_tile in zip(chunk, probs):
                sheet_states[s_idx]["accs"][name][y : y + p_xy, x : x + p_xy] += p_tile * win

        for s_idx, y, x in chunk:
            sheet_states[s_idx]["wsum"][y : y + p_xy, x : x + p_xy] += win

    for st in sheet_states:
        k = st["k"]
        h_s, w_s = st["h_s"], st["w_s"]
        msk = st["msk"]
        denom = np.maximum(st["wsum"], 1e-6)
        for name in adp_map:
            p_full = np.clip(st["accs"][name] / denom, 0.0, 1.0)[:h_s, :w_s]
            p_full = np.where(msk, p_full, 0.0).astype(np.float32, copy=False)
            out_by_name[name][k] = p_full

    final_by_name = {
        name: [
            p if p is not None else np.zeros(stacks_u8[k].shape[1:], dtype=np.float32)
            for k, p in enumerate(plist)
        ]
        for name, plist in out_by_name.items()
    }
    return final_by_name["_single"] if single_mode else final_by_name
