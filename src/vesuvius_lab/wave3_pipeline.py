"""Phase 3 Wave 3 Shared GPU Pipeline: Turn-4 Operators Integrated for Real-Scroll Track-A & Track-B.

Provides unified, zero-leakage GPU inference, multi-wrap student sampling, mask-aligned
`tifxyz_robust` normalization, single-kernel cube-once `DinoVolTeacherGuidedAdapterV2`,
single-checkpoint Track-B flat parity, and `CalibratedMultiReaderFusionV2` + tear-rim veto.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vesuvius_lab.coscientist_operators import PhysicsRadiometricNormalizer, ScrollAnchorStats
from vesuvius_lab.fast_cube_runner import (
    _hann_window_2d,
    _tile_starts,
    infer_flat_stacks_batched,
    make_villa_model_fn,
)
from vesuvius_lab.phase2_operators import SteerableSO2Stem3D
from vesuvius_lab.turn3_operators import CompassRoPEParitySampler, DinoVolTeacherGuidedAdapter
from vesuvius_lab.turn4_operators import (
    CalibratedMultiReaderFusionV2,
    DinoVolTeacherGuidedAdapterV2,
    ReaderSpecV2,
    SingleKernelCubePyramidSampler,
    apply_prepared_rank_preserving_cube,
    batch_q4fft_align_torch,
    batch_q4fft_unrotate_torch,
    compute_tear_rim_suppression,
    prepare_rank_preserving_cube,
    rescale_ls05_probs,
    robust_normalize_3d_masked_torch,
    tifxyz_robust_normalize_batch_torch,
)


class FastConv3DStem(nn.Module):
    """Lightweight Z-asymmetric 2-layer residual `Conv3d` stem with pure `InstanceNorm3d`.

    Eliminates `SteerableSO2Stem3D`'s 8-orientation `fp32` rotation bank (~9-12 s/cube on A100)
    while retaining a `(5, 7, 7)` 3D receptive field and strict recto/verso Z-asymmetry.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 48) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.conv1 = nn.Conv3d(self.in_channels, self.out_channels, kernel_size=(3, 5, 5), padding=(1, 2, 2), bias=False)
        self.norm1 = nn.InstanceNorm3d(self.out_channels, affine=True)
        self.conv2 = nn.Conv3d(self.out_channels, self.out_channels, kernel_size=(3, 3, 3), padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(self.out_channels, affine=True)
        self.skip = nn.Conv3d(self.in_channels, self.out_channels, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        return self.act(self.norm2(self.conv2(h)) + self.skip(x))


def is_fast_conv_adapter(model: nn.Module) -> bool:
    """Return True when `model` does NOT use the 8-orientation `SteerableSO2Stem3D`."""
    return not isinstance(getattr(model, "stem_3d", None), SteerableSO2Stem3D)


def has_fast_eval_stem(model: nn.Module) -> bool:
    """Return True when `model` supports saturated `tile_batch=32` eval (< 3.5 GB peak VRAM)."""
    stem = getattr(model, "stem_3d", None)
    if not isinstance(stem, SteerableSO2Stem3D):
        return True
    return bool(getattr(stem, "use_fused_eval", False))


def build_wave3_adapter_v2(
    *,
    base_channels: int = 48,
    in_channels: int = 3,
    dropout_p: float = 0.12,
    teacher_scale_drop_p: float = 0.10,
    use_refine1: bool = False,
    stem_type: str = "steerable_so2",
) -> DinoVolTeacherGuidedAdapterV2:
    """Build pure-SSL `DinoVolTeacherGuidedAdapterV2` with selectable 3D stem (`steerable_so2`, `fast_conv3d`, `native_conv3d`)."""
    st = str(stem_type).strip().lower()
    if st == "steerable_so2":
        stem: nn.Module | None = SteerableSO2Stem3D(
            in_channels=int(in_channels),
            out_channels=int(base_channels),
            norm_type="instance",
            use_checkpoint=False,
        )
    elif st == "fast_conv3d":
        stem = FastConv3DStem(in_channels=int(in_channels), out_channels=int(base_channels))
    elif st == "native_conv3d":
        stem = None
    else:
        raise ValueError(f"Unsupported stem_type={stem_type!r}; expected 'steerable_so2', 'fast_conv3d', or 'native_conv3d'.")

    return DinoVolTeacherGuidedAdapterV2(
        in_channels=int(in_channels),
        base_channels=int(base_channels),
        use_refine1=bool(use_refine1),
        dropout_p=float(dropout_p),
        teacher_scale_drop_p=float(teacher_scale_drop_p),
        stem_module=stem,
    )


def _infer_stem_type_from_ckpt(ckpt: Mapping[str, Any]) -> str:
    explicit = str(ckpt.get("stem_type", "")).strip().lower()
    if explicit in ("steerable_so2", "fast_conv3d", "native_conv3d"):
        return explicit
    sd = ckpt.get("model_state_dict", {})
    if isinstance(sd, Mapping):
        if "stem_3d.coeffs" in sd:
            return "steerable_so2"
        if "stem_3d.conv2.weight" in sd:
            return "fast_conv3d"
        if "stem_3d.0.weight" in sd:
            return "native_conv3d"
    return "steerable_so2"


def load_any_dinovol_adapter(
    ckpt_path: Any,
    device: torch.device | str,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load Wave-2 `DinoVolTeacherGuidedAdapter` or Wave-3/3B `DinoVolTeacherGuidedAdapterV2` (auto-detecting stem)."""
    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(ckpt.get("arch", "DinoVolTeacherGuidedAdapter"))
    bc = int(ckpt.get("base_channels", 48))
    in_ch = int(ckpt.get("in_channels", 3))
    drop = float(ckpt.get("dropout_p", 0.12 if arch == "DinoVolTeacherGuidedAdapterV2" else 0.15))
    stem_type = _infer_stem_type_from_ckpt(ckpt)

    if arch == "HardNegativeDinoVolAdapterT33":
        from vesuvius_lab.turn7_operators import HardNegativeDinoVolAdapterT33

        model = HardNegativeDinoVolAdapterT33(
            dino_channels=int(ckpt.get("dino_channels", 384)),
            ct_depth=int(ckpt.get("ct_depth", 17)),
            base_channels=int(ckpt.get("base_channels", 64)),
            in_channels=int(ckpt.get("in_channels", 3)),
            s8_channels=int(ckpt.get("s8_channels", 480)),
            teacher_scale_drop_p=float(ckpt.get("teacher_scale_drop_p", 0.10)),
        )
    elif arch == "DinoVolTeacherGuidedAdapterV2":
        model: nn.Module = build_wave3_adapter_v2(
            base_channels=bc,
            in_channels=in_ch,
            dropout_p=drop,
            teacher_scale_drop_p=float(ckpt.get("teacher_scale_drop_p", 0.10)),
            use_refine1=bool(ckpt.get("use_refine1", False)),
            stem_type=stem_type,
        )
    else:
        stem = SteerableSO2Stem3D(
            in_channels=in_ch,
            out_channels=bc,
            norm_type="instance",
            use_checkpoint=False,
        )
        model = DinoVolTeacherGuidedAdapter(
            in_channels=in_ch,
            base_channels=bc,
            use_refine1=bool(ckpt.get("use_refine1", False)),
            dropout_p=drop,
            stem_module=stem,
        )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(dev).eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    meta.setdefault("stem_type", stem_type)
    return model, meta


@torch.no_grad()
def sample_raw_student_slab_17(
    ct_vol_dhw: torch.Tensor,
    pts_hw3: torch.Tensor,
    nrm_hw3: torch.Tensor,
    *,
    depth: int = 17,
) -> torch.Tensor:
    """Sample a `depth`-slice raw `[0, 255]` CT normal slab from `ct_vol_dhw` along `(pts_hw3, nrm_hw3)`.

    Crucial contract: `MultiWrapPackedSample.target_eb_phys3` is sampled from `ct_norm_dhw`,
    whereas `PhysicsRadiometricNormalizer('eb_phys3')` expects raw `[0, 255]` CT values matching
    `(tau_otsu, mu_global, sigma_global)`. Always sample the student slab from `ct_vol_dhw`!
    """
    vol = ct_vol_dhw.to(torch.float32)
    d_out, h_out, w_out = (float(v) for v in vol.shape)
    dev = vol.device
    pts = pts_hw3.to(device=dev, dtype=torch.float32)
    nrm = nrm_hw3.to(device=dev, dtype=torch.float32)

    d_off = torch.arange(int(depth), device=dev, dtype=torch.float32) - 0.5 * float(int(depth) - 1)
    c_slab = pts.unsqueeze(0) + d_off.view(int(depth), 1, 1, 1) * nrm.unsqueeze(0)
    gz = 2.0 * (c_slab[..., 0] + 0.5) / d_out - 1.0
    gy = 2.0 * (c_slab[..., 1] + 0.5) / h_out - 1.0
    gx = 2.0 * (c_slab[..., 2] + 0.5) / w_out - 1.0
    grid = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)
    slab = F.grid_sample(
        vol.unsqueeze(0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )[0, 0]
    return slab.clamp(0.0, 255.0)


def reflect_pad_flat_stack_centered(
    stack_dhw: np.ndarray | torch.Tensor,
    *,
    target_depth_ctx: int = 48,
    mid_z: int | None = None,
) -> tuple[np.ndarray, int]:
    """Build a `(target_depth_ctx, H, W)` zero-void reflect-padded volume with `d=0` at `target_depth_ctx // 2`.

    Guarantees exact `0.00 vx` alignment between the student `ct17 = ctx[c-8 : c+9]` slice window
    and the teacher's flat surface coordinate `pts_z = float(c)` (`c = target_depth_ctx // 2`),
    while injecting `0%` synthetic black air padding!
    """
    arr = np.asarray(stack_dhw, dtype=np.float32)
    d_in, _, _ = arr.shape
    d_ctx = max(8, int(round(int(target_depth_ctx) / 8.0)) * 8)
    c_out = d_ctx // 2

    if mid_z is None:
        # Guard against sparse outer slices being all zeros (identical to Wave-2 `_center_to_24`).
        nz = np.flatnonzero(arr.reshape(d_in, -1).max(axis=1) > 5.0)
        if nz.size >= 17 and (nz[0] > 0 or nz[-1] < d_in - 1):
            arr = arr[int(nz[0]) : int(nz[-1]) + 1]
            d_in = int(arr.shape[0])
        mid_z = d_in // 2

    if d_in >= d_ctx:
        z0 = max(0, min(d_in - d_ctx, int(mid_z) - c_out))
        out = np.ascontiguousarray(arr[z0 : z0 + d_ctx], dtype=np.float32)
        return out, int(mid_z) - z0

    # Iteratively reflect-pad so pad <= cur_d - 1 always holds even for thin stacks.
    cur = arr
    cur_mid = int(mid_z)
    while cur_mid < c_out or (cur.shape[0] - cur_mid) < (d_ctx - c_out):
        cur_d = int(cur.shape[0])
        need_lo = max(0, c_out - cur_mid)
        need_hi = max(0, (d_ctx - c_out) - (cur_d - cur_mid))
        step_lo = min(need_lo, max(1, cur_d - 1)) if need_lo > 0 else 0
        step_hi = min(need_hi, max(1, cur_d - 1)) if need_hi > 0 else 0
        mode = "reflect" if cur_d > 1 else "edge"
        cur = np.pad(cur, ((step_lo, step_hi), (0, 0), (0, 0)), mode=mode)
        cur_mid += step_lo

    z0 = cur_mid - c_out
    out = np.ascontiguousarray(cur[z0 : z0 + d_ctx], dtype=np.float32)
    return out, c_out


@torch.no_grad()
def tifxyz_robust_normalize_masked_batch_torch(
    x_b1dhw: torch.Tensor,
    valid_mask_b1hw: torch.Tensor | None = None,
    *,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
    stats_over_valid_box: bool = False,
    valid_box_mode: str | None = None,
    zero_mad_fallback_std: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact GPU-batched `tifxyz_robust` with centered/rotated mask & dynamic shard-shrinkage support.

    `valid_box_mode` overrides `stats_over_valid_box` when supplied:
      - `"false"`: full-canvas robust normalization (with `zero_mad_fallback_std`).
      - `"true"`: stats computed strictly over valid mask pixels on the centered/rotated `384x384` canvas.
      - `"dynamic"`: smoothly blends `(p_lo, p_hi, med, scale)` from full-canvas (`n_valid <= 8,192` px)
        to pure valid-mask (`n_valid >= 28,672` px), capturing `PHerc1447`'s `+0.93 pp` boost on full
        sheets while protecting tiny corner shards on tightly wrapped `PHerc0841` cubes from border-edge MAD skew.
    """
    mode = (
        str(valid_box_mode).strip().lower()
        if valid_box_mode is not None
        else ("true" if stats_over_valid_box else "false")
    )
    if mode not in ("false", "true", "dynamic"):
        raise ValueError(f"Unsupported valid_box_mode={valid_box_mode!r}; expected 'false', 'true', or 'dynamic'.")

    if mode == "false" or (valid_mask_b1hw is None):
        return tifxyz_robust_normalize_batch_torch(
            x_b1dhw,
            valid_hw=None,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
            stats_over_valid_box=False,
            zero_mad_fallback_std=zero_mad_fallback_std,
            eps=eps,
        )

    orig_ndim = x_b1dhw.ndim
    x = x_b1dhw.to(torch.float32)
    if orig_ndim == 4:
        x = x.unsqueeze(1)
    B, C, D, H, W = x.shape
    msk = valid_mask_b1hw.to(device=x.device, dtype=torch.bool)
    if msk.ndim == 3:
        msk = msk.unsqueeze(1)

    q_lo = float(lower_pct) / 100.0
    q_hi = float(upper_pct) / 100.0
    out_list: list[torch.Tensor] = []

    def _stats_1d(vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_lo = torch.quantile(vec, q_lo)
        p_hi = torch.quantile(vec, q_hi)
        clipped = vec.clamp(p_lo, p_hi)
        med = torch.quantile(clipped, 0.5)
        mad = torch.quantile((clipped - med).abs(), 0.5)
        scale = 1.4826 * mad
        if zero_mad_fallback_std and float(scale.item()) <= float(eps):
            scale = clipped.std(unbiased=False).clamp_min(float(eps))
        else:
            scale = scale.clamp_min(float(eps))
        return p_lo, p_hi, med, scale

    for b in range(B):
        m2d = msk[b, 0]
        n_valid = int(m2d.sum().item())
        if mode == "true":
            box = x[b].reshape(-1) if n_valid < 16 else x[b, :, :, m2d].reshape(-1)
            p_lo, p_hi, med, scale = _stats_1d(box)
        else:
            # Dynamic shrinkage between full-canvas and valid-mask stats based on valid pixel count.
            w_vb = min(1.0, max(0.0, (float(n_valid) - 8192.0) / (28672.0 - 8192.0)))
            if w_vb <= 0.0 or n_valid < 16:
                p_lo, p_hi, med, scale = _stats_1d(x[b].reshape(-1))
            elif w_vb >= 1.0:
                p_lo, p_hi, med, scale = _stats_1d(x[b, :, :, m2d].reshape(-1))
            else:
                p_lo_f, p_hi_f, med_f, scale_f = _stats_1d(x[b].reshape(-1))
                p_lo_v, p_hi_v, med_v, scale_v = _stats_1d(x[b, :, :, m2d].reshape(-1))
                p_lo = w_vb * p_lo_v + (1.0 - w_vb) * p_lo_f
                p_hi = w_vb * p_hi_v + (1.0 - w_vb) * p_hi_f
                med = w_vb * med_v + (1.0 - w_vb) * med_f
                scale = (w_vb * scale_v + (1.0 - w_vb) * scale_f).clamp_min(float(eps))

        out_b = (x[b].clamp(p_lo, p_hi) - med) / scale
        out_list.append(out_b)

    out = torch.stack(out_list, dim=0)
    return out.squeeze(1) if orig_ndim == 4 else out


@torch.inference_mode()
def infer_reader_v3_cube_sheets_batched(
    model_or_cm: Any,
    stacks_u8: Sequence[np.ndarray],
    masks_bool: Sequence[np.ndarray] | None,
    device: torch.device | str,
    *,
    canvas_size: int = 384,
    batch_size: int = 16,
    q4_align: bool = True,
    zero_thresh_deg: float = 2.5,
    min_coherence: float = 0.12,
    stats_over_valid_box: bool = False,
    valid_box_mode: str | None = None,
    canvas_pad_mode: str = "none",
    min_valid_frac: float = 0.0,
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Turn-4 Challenge 4B-2 GPU-batched native `384x384` `reader-v3` inference across all `K` cube sheets.

    Exploits `256 * sqrt(2) = 362 <= 384` so virtually every `256^3` sheet runs in 1 single
    `384x384` tile packed into GPU batches `[B=16, 1, 17, 384, 384]` with GPU `Q4^FFT` rotation
    and GPU `tifxyz_robust` normalization. Any rare oversized sheet (`rotated > 384`) falls back
    seamlessly to sliding-window `infer_flat_stacks_batched` so zero pixels are ever clipped.
    """
    dev = torch.device(device)
    if callable(model_or_cm) and not hasattr(model_or_cm, "model"):
        model_fn = model_or_cm
        eff_amp = amp_dtype
    else:
        model_fn = make_villa_model_fn(model_or_cm)
        eff_amp = amp_dtype if amp_dtype is not None else (getattr(model_or_cm, "amp_dtype", None) or torch.float16)
    use_amp = (dev.type == "cuda") and (eff_amp in (torch.float16, torch.bfloat16))

    S = int(canvas_size)
    n_sheets = len(stacks_u8)
    out_probs: list[np.ndarray | None] = [None] * n_sheets
    out_meta: list[dict[str, Any]] = [{} for _ in range(n_sheets)]

    fast_indices: list[int] = []
    fast_slabs: list[torch.Tensor] = []
    fast_masks: list[torch.Tensor] = []
    fast_angles: list[float] = []
    fallback_indices: list[int] = []

    for k, raw_stack in enumerate(stacks_u8):
        arr = np.asarray(raw_stack, dtype=np.float32)
        _, h0, w0 = arr.shape
        msk = np.asarray(masks_bool[k], dtype=bool) if masks_bool is not None else np.ones((h0, w0), dtype=bool)
        valid_frac = float(msk.mean()) if msk.size > 0 else 0.0
        if (not np.any(msk)) or valid_frac < float(min_valid_frac):
            out_probs[k] = np.zeros((h0, w0), dtype=np.float32)
            out_meta[k] = {
                "fiber_angle_deg": 0.0,
                "coherence": 0.0,
                "skipped": True,
                "valid_frac": round(valid_frac, 4),
                "fast_1tile": False,
            }
            continue

        slab_t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)
        if q4_align and min(h0, w0) >= 16:
            from vesuvius_lab.turn4_operators import estimate_q4fft_angle_torch

            th, coh = estimate_q4fft_angle_torch(
                slab_t,
                zero_thresh_deg=float(zero_thresh_deg),
                min_coherence=float(min_coherence),
            )
        else:
            th, coh = 0.0, 0.0

        rad = math.radians(th)
        rot_h = int(math.ceil(abs(h0 * math.cos(rad)) + abs(w0 * math.sin(rad))))
        rot_w = int(math.ceil(abs(w0 * math.cos(rad)) + abs(h0 * math.sin(rad))))
        out_meta[k] = {
            "fiber_angle_deg": float(th),
            "coherence": float(coh),
            "skipped": False,
            "valid_frac": round(valid_frac, 4),
            "fast_1tile": (rot_h <= S and rot_w <= S),
        }

        if rot_h <= S and rot_w <= S:
            fast_indices.append(k)
            fast_slabs.append(slab_t)
            fast_masks.append(torch.from_numpy(np.ascontiguousarray(msk, dtype=np.float32)).to(dev).unsqueeze(0))
            fast_angles.append(float(th))
        else:
            fallback_indices.append(k)

    # 1. Saturated 1-tile-per-sheet GPU batch path.
    bs = max(1, int(batch_size))
    for i0 in range(0, len(fast_indices), bs):
        sub_idx = fast_indices[i0 : i0 + bs]
        sub_slabs = fast_slabs[i0 : i0 + bs]
        sub_masks = fast_masks[i0 : i0 + bs]
        sub_ang = fast_angles[i0 : i0 + bs]

        aln = batch_q4fft_align_torch(
            sub_slabs,
            canvas_size=S,
            angles_deg=sub_ang,
            device=dev,
        )
        eff_vb_mode = (
            str(valid_box_mode).strip().lower()
            if valid_box_mode is not None
            else ("true" if stats_over_valid_box else "false")
        )
        pad_mode = str(canvas_pad_mode).strip().lower()
        valid_pad_modes = (
            "none",
            "h5c3_post_norm",
            "h5c3_post_norm_fringe",
            "h5c3_pre_norm",
            "h5c3_post_norm_partial75",
            "h5c3_post_norm_partial60",
        )
        if pad_mode not in valid_pad_modes:
            raise ValueError(f"Unsupported canvas_pad_mode={canvas_pad_mode!r}")

        valid_mask_b1hw: torch.Tensor | None = None
        soft_mask_bhw: torch.Tensor | None = None
        if eff_vb_mode != "false" or pad_mode != "none":
            msk_aln = batch_q4fft_align_torch(
                sub_masks,
                canvas_size=S,
                angles_deg=sub_ang,
                device=dev,
            )
            soft_mask_bhw = msk_aln.packed_b1dhw[:, 0, 0]  # [B, S, S] float32 in [0, 1]
            valid_mask_b1hw = msk_aln.packed_b1dhw[:, :, 0] > 0.5  # [B, 1, S, S]

        packed_in = aln.packed_b1dhw
        if pad_mode == "h5c3_pre_norm":
            from vesuvius_lab.turn5_operators import pad_partial_sheet_canvas_torch

            assert soft_mask_bhw is not None
            packed_in = pad_partial_sheet_canvas_torch(
                packed_in,
                soft_mask_bhw,
                target_hw=(S, S),
                seed=0,
                method="H5C-3",
                erode_rotated_fringe=True,
            )

        norm_b = tifxyz_robust_normalize_masked_batch_torch(
            packed_in,
            valid_mask_b1hw=valid_mask_b1hw,
            stats_over_valid_box=(eff_vb_mode == "true"),
            valid_box_mode=eff_vb_mode,
            zero_mad_fallback_std=True,
        )
        if pad_mode in ("h5c3_post_norm", "h5c3_post_norm_fringe", "h5c3_post_norm_partial75", "h5c3_post_norm_partial60"):
            from vesuvius_lab.turn5_operators import pad_partial_sheet_canvas_torch

            assert valid_mask_b1hw is not None and soft_mask_bhw is not None
            if pad_mode == "h5c3_post_norm_fringe":
                norm_b = pad_partial_sheet_canvas_torch(
                    norm_b,
                    soft_mask_bhw,
                    target_hw=(S, S),
                    seed=0,
                    method="H5C-3",
                    erode_rotated_fringe=True,
                )
            elif pad_mode in ("h5c3_post_norm_partial75", "h5c3_post_norm_partial60"):
                thresh = 0.75 if pad_mode == "h5c3_post_norm_partial75" else 0.60
                idx_partial = [
                    bi for bi, m_t in enumerate(sub_masks) if float(m_t.mean().item()) < thresh
                ]
                if idx_partial:
                    idx_t = torch.tensor(idx_partial, dtype=torch.long, device=norm_b.device)
                    padded_sub = pad_partial_sheet_canvas_torch(
                        norm_b.index_select(0, idx_t),
                        valid_mask_b1hw.index_select(0, idx_t)[:, 0],
                        target_hw=(S, S),
                        seed=0,
                        method="H5C-3",
                        erode_rotated_fringe=False,
                    )
                    norm_b = norm_b.clone()
                    norm_b[idx_t] = padded_sub
            else:
                norm_b = pad_partial_sheet_canvas_torch(
                    norm_b,
                    valid_mask_b1hw[:, 0],
                    target_hw=(S, S),
                    seed=0,
                    method="H5C-3",
                    erode_rotated_fringe=False,
                )
        with torch.amp.autocast(device_type=dev.type, dtype=eff_amp or torch.float16, enabled=use_amp):
            probs_b = model_fn(norm_b)
        if probs_b.ndim == 3:
            probs_b = probs_b.unsqueeze(1)
        unrot_list = batch_q4fft_unrotate_torch(probs_b.float(), aln)

        for k_sheet, p_t in zip(sub_idx, unrot_list):
            p_np = np.clip(p_t.detach().float().cpu().numpy(), 0.0, 1.0).astype(np.float32, copy=False)
            if masks_bool is not None:
                p_np = np.where(np.asarray(masks_bool[k_sheet], dtype=bool), p_np, 0.0).astype(np.float32, copy=False)
            out_probs[k_sheet] = p_np

    # 2. Seamless sliding-window fallback for any rare sheet > 384 px.
    if fallback_indices:
        fb_stacks = [stacks_u8[k] for k in fallback_indices]
        fb_masks = [masks_bool[k] for k in fallback_indices] if masks_bool is not None else None

        def _prep_robust(patch_dhw: np.ndarray) -> np.ndarray:
            pt = torch.from_numpy(np.ascontiguousarray(patch_dhw, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(dev)
            return tifxyz_robust_normalize_batch_torch(
                pt, stats_over_valid_box=False, zero_mad_fallback_std=True
            )[0, 0].cpu().numpy()

        fb_probs, _ = infer_flat_stacks_batched(
            model_fn,
            fb_stacks,
            fb_masks,
            dev,
            patch_xy=S,
            overlap=0.5,
            batch_size=max(1, min(bs, 8)),
            preprocess_fn=_prep_robust,
            q4_align=bool(q4_align),
            rotation_backend="torch",
            min_rot_deg=float(zero_thresh_deg),
            min_valid_frac=float(min_valid_frac),
            amp_dtype=eff_amp,
        )
        for k_sheet, p_np in zip(fallback_indices, fb_probs):
            out_probs[k_sheet] = p_np

    final_probs = [
        p if p is not None else np.zeros(stacks_u8[k].shape[1:], dtype=np.float32)
        for k, p in enumerate(out_probs)
    ]
    return final_probs, out_meta


@torch.inference_mode()
def infer_adapter_v2_cube_sheets_batched(
    adapter_or_map: nn.Module | Mapping[str, nn.Module],
    encoder: nn.Module | None,
    normalizer: PhysicsRadiometricNormalizer,
    raw_u8: np.ndarray,
    points_np: np.ndarray,
    normals_np: np.ndarray,
    mask_np: np.ndarray,
    stacks_u8: Sequence[np.ndarray],
    anchors: ScrollAnchorStats,
    device: torch.device | str,
    *,
    sampler: SingleKernelCubePyramidSampler | None = None,
    teacher_pyr: Mapping[str, torch.Tensor] | None = None,
    extract_teacher_fn: Callable[[nn.Module, torch.Tensor, torch.dtype], dict[str, torch.Tensor]] | None = None,
    patch_xy: int = 128,
    overlap: float = 0.5,
    tile_batch: int | None = None,
    min_valid_frac: float = 0.0,
    amp_dtype: torch.dtype | None = None,
    return_timings: bool = False,
) -> Any:
    """Turn-4 cube-once `256^3` pure-SSL teacher + `SingleKernelCubePyramidSampler` mega-batched inference."""
    dev = torch.device(device)
    if amp_dtype is None:
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else torch.bfloat16)
    use_amp = (dev.type == "cuda") and (amp_dtype in (torch.float16, torch.bfloat16))
    sk_sampler = sampler if sampler is not None else SingleKernelCubePyramidSampler().to(dev).eval()

    single_mode = isinstance(adapter_or_map, nn.Module)
    adp_map: dict[str, nn.Module] = {"_single": adapter_or_map} if single_mode else dict(adapter_or_map)

    t0_teacher = time.perf_counter()
    if teacher_pyr is None:
        if encoder is None or extract_teacher_fn is None:
            raise ValueError("Provide either `teacher_pyr` or both `encoder` and `extract_teacher_fn`.")
        cube_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(dev)
        cube_norm = robust_normalize_3d_masked_torch(cube_t, auto_detect_constant_pad=False).unsqueeze(0).unsqueeze(0)
        pyr = extract_teacher_fn(encoder, cube_norm, amp_dtype)
    else:
        pyr = teacher_pyr
    if dev.type == "cuda":
        torch.cuda.synchronize()
    teacher_s = time.perf_counter() - t0_teacher

    t0_adp = time.perf_counter()
    cube_shape = tuple(int(v) for v in raw_u8.shape)
    p_xy = int(patch_xy)
    stride = max(32, int(round(p_xy * (1.0 - float(overlap)))))
    win = _hann_window_2d(p_xy)

    n_sheets = len(stacks_u8)
    out_by_name: dict[str, list[np.ndarray | None]] = {name: [None] * n_sheets for name in adp_map}
    sheet_states: list[dict[str, Any]] = []
    tile_jobs: list[tuple[int, int, int]] = []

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

    if tile_batch is None:
        all_fast = all(has_fast_eval_stem(m) for m in adp_map.values())
        low_vram = dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory < 30 * (1024**3)
        if all_fast:
            tb = 24 if low_vram else 32
        else:
            tb = 6 if low_vram else 12
    else:
        tb = max(1, int(tile_batch))
    for i0 in range(0, len(tile_jobs), tb):
        chunk = tile_jobs[i0 : i0 + tb]
        pts_batch_np = np.stack([sheet_states[s]["pts_p"][y : y + p_xy, x : x + p_xy] for s, y, x in chunk], axis=0)
        nrm_batch_np = np.stack([sheet_states[s]["nrm_p"][y : y + p_xy, x : x + p_xy] for s, y, x in chunk], axis=0)
        ct_batch_np = np.stack([sheet_states[s]["stk_p"][:, y : y + p_xy, x : x + p_xy] for s, y, x in chunk], axis=0)

        p_t = torch.from_numpy(np.ascontiguousarray(pts_batch_np, dtype=np.float32)).to(dev)
        n_t = torch.from_numpy(np.ascontiguousarray(nrm_batch_np, dtype=np.float32)).to(dev)
        samp_b = sk_sampler(pyr, p_t, n_t, cube_shape_zyx=cube_shape)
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
        del samp_b, ct_b, x_phys, p_t, n_t

    if teacher_pyr is None:
        del pyr

    for st in sheet_states:
        k = st["k"]
        h_s, w_s = st["h_s"], st["w_s"]
        msk = st["msk"]
        denom = np.maximum(st["wsum"], 1e-6)
        for name in adp_map:
            p_full = np.clip(st["accs"][name] / denom, 0.0, 1.0)[:h_s, :w_s]
            p_full = np.where(msk, p_full, 0.0).astype(np.float32, copy=False)
            out_by_name[name][k] = p_full

    if dev.type == "cuda":
        torch.cuda.synchronize()
    adapter_s = time.perf_counter() - t0_adp

    final_by_name = {
        name: [
            p if p is not None else np.zeros(stacks_u8[k].shape[1:], dtype=np.float32)
            for k, p in enumerate(plist)
        ]
        for name, plist in out_by_name.items()
    }
    res = final_by_name["_single"] if single_mode else final_by_name
    if return_timings:
        return res, {"teacher_s": teacher_s, "adapter_s": adapter_s, "n_tiles": len(tile_jobs)}
    return res


@torch.inference_mode()
def infer_adapter_v2_flat_stack(
    adapter: nn.Module,
    encoder: nn.Module,
    extract_teacher_fn: Callable[[nn.Module, torch.Tensor, torch.dtype], dict[str, torch.Tensor]],
    normalizer: PhysicsRadiometricNormalizer,
    stack_dhw_u8: np.ndarray,
    anchors: ScrollAnchorStats,
    device: torch.device | str,
    *,
    sampler: CompassRoPEParitySampler | None = None,
    target_depth_ctx: int = 48,
    reverse_z: bool = False,
    patch_xy: int = 128,
    overlap: float = 0.5,
    batch_size: int = 8,
    d4_tta: bool = False,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Single-checkpoint Track-B flat `2048x2048` evaluation with zero synthetic air-fill shift.

    Uses `reflect_pad_flat_stack_centered(..., target_depth_ctx=48)` (or real 48-layer context when
    `D_in >= 48`), `robust_normalize_3d_masked_torch(..., auto_detect_constant_pad=False)` per tile,
    exact `physical_256` RoPE (`(6, 16, 16)` tokens), and exact `0.00 vx` alignment between `pts_z = c_out`
    and `ct17 = ctx[c_out-8 : c_out+9]`.
    """
    dev = torch.device(device)
    if amp_dtype is None:
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else torch.bfloat16)
    use_amp = (dev.type == "cuda") and (amp_dtype in (torch.float16, torch.bfloat16))
    c_sampler = sampler if sampler is not None else CompassRoPEParitySampler().to(dev).eval()

    src = stack_dhw_u8[::-1].copy() if reverse_z else stack_dhw_u8
    vol_ctx, c_out = reflect_pad_flat_stack_centered(src, target_depth_ctx=int(target_depth_ctx))
    d_ctx = int(vol_ctx.shape[0])

    def _run_once(vol_d: np.ndarray) -> np.ndarray:
        _, h, w = vol_d.shape
        p_xy = int(patch_xy)
        pad_b = max(0, p_xy - h)
        pad_r = max(0, p_xy - w)
        vol_pad = np.pad(vol_d, ((0, 0), (0, pad_b), (0, pad_r)), mode="edge") if (pad_b or pad_r) else vol_d
        h_eff, w_eff = int(vol_pad.shape[1]), int(vol_pad.shape[2])

        stride = max(32, int(round(p_xy * (1.0 - float(overlap)))))
        ys = _tile_starts(h_eff, p_xy, stride)
        xs = _tile_starts(w_eff, p_xy, stride)
        coords = [(y, x) for y in ys for x in xs]

        win = _hann_window_2d(p_xy)
        acc = np.zeros((h_eff, w_eff), dtype=np.float32)
        wsum = np.zeros((h_eff, w_eff), dtype=np.float32)

        yy, xx = torch.meshgrid(
            torch.arange(p_xy, device=dev, dtype=torch.float32),
            torch.arange(p_xy, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        pts1 = torch.stack([torch.full_like(yy, float(c_out)), yy, xx], dim=-1).unsqueeze(0)
        nrm1 = torch.zeros_like(pts1)
        nrm1[..., 0] = 1.0

        bs = max(1, int(batch_size))
        for i0 in range(0, len(coords), bs):
            chunk = coords[i0 : i0 + bs]
            bc = len(chunk)
            tiles_np = np.stack([vol_pad[:, y : y + p_xy, x : x + p_xy] for y, x in chunk], axis=0)
            tiles_t = torch.from_numpy(np.ascontiguousarray(tiles_np, dtype=np.float32)).to(dev)
            t_in = robust_normalize_3d_masked_torch(tiles_t, auto_detect_constant_pad=False).unsqueeze(1)
            pyr = extract_teacher_fn(encoder, t_in, amp_dtype)
            samp = c_sampler(
                pyr,
                pts1.expand(bc, -1, -1, -1),
                nrm1.expand(bc, -1, -1, -1),
                cube_shape_zyx=(d_ctx, p_xy, p_xy),
            )
            ct17 = tiles_t[:, c_out - 8 : c_out + 9]
            x_phys = normalizer(
                ct17,
                tau_otsu=float(anchors.tau_otsu),
                mu_global=float(anchors.mu_global),
                sigma_global=float(anchors.sigma_global),
            )
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                logits = adapter(x_phys, samp)
            probs = torch.sigmoid(logits.float())[:, 0].detach().cpu().numpy()
            for (y, x), p_tile in zip(chunk, probs):
                acc[y : y + p_xy, x : x + p_xy] += p_tile * win
                wsum[y : y + p_xy, x : x + p_xy] += win

        return np.clip(acc / np.maximum(wsum, 1e-6), 0.0, 1.0)[:h, :w].astype(np.float32, copy=False)

    if not d4_tta:
        return _run_once(vol_ctx)

    # 4-way XY rotational/mirror D4 TTA (strictly XY only — NEVER Z-flip!).
    preds = []
    for k_rot, flip_x in ((0, False), (1, False), (2, False), (0, True)):
        v = np.rot90(vol_ctx, k=k_rot, axes=(1, 2))
        if flip_x:
            v = v[:, :, ::-1]
        p = _run_once(np.ascontiguousarray(v))
        if flip_x:
            p = p[:, ::-1]
        if k_rot:
            p = np.rot90(p, k=(4 - k_rot) % 4, axes=(0, 1))
        preds.append(p)
    return np.mean(preds, axis=0).astype(np.float32, copy=False)


def build_wave3_fusion_v2(
    *,
    rv3_temp: float = 1.0,
    rv3_bias: float = 0.0,
    adp_temp: float = 1.0,
    adp_bias: float = 0.0,
    collab_blend_weight: float = 0.0,
) -> CalibratedMultiReaderFusionV2:
    """Build unified `M = 2` unconditionally monotonic `CalibratedMultiReaderFusionV2`."""
    return CalibratedMultiReaderFusionV2(
        primary_specs=[
            ReaderSpecV2(
                name="reader_v3_q4",
                role="primary",
                temperature=float(rv3_temp),
                bias=float(rv3_bias),
                weight=1.0,
                is_ls05=True,
            )
        ],
        collaborator_spec=ReaderSpecV2(
            name="dinovol_adapter_v2",
            role="collaborator",
            temperature=float(adp_temp),
            bias=float(adp_bias),
            weight=1.0,
            is_ls05=False,
        ),
        collab_blend_weight=float(collab_blend_weight),
    )


@torch.inference_mode()
def apply_fusion_v2_2d(
    fusion_mod: CalibratedMultiReaderFusionV2,
    p_rv3_hw: np.ndarray,
    p_collab_hw: np.ndarray | None,
    ct_slab_dhw: np.ndarray | None,
    anchors: ScrollAnchorStats | tuple[float, float] | None,
    *,
    valid_mask_hw: np.ndarray | None = None,
    pts_hw3: np.ndarray | None = None,
    vol_shape_zyx: tuple[int, int, int] = (256, 256, 256),
    use_tear_rim: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, float]:
    """Apply `CalibratedMultiReaderFusionV2` (+ optional `compute_tear_rim_suppression`) to one 2D sheet."""
    dev = torch.device(device)
    fusion_mod = fusion_mod.to(dev).eval()
    p1 = torch.from_numpy(np.ascontiguousarray(p_rv3_hw, dtype=np.float32)).to(dev)
    p2 = (
        torch.from_numpy(np.ascontiguousarray(p_collab_hw, dtype=np.float32)).to(dev)
        if p_collab_hw is not None
        else None
    )
    t_ct = (
        torch.from_numpy(np.ascontiguousarray(ct_slab_dhw, dtype=np.float32)).to(dev)
        if ct_slab_dhw is not None
        else None
    )
    tear_risk: torch.Tensor | None = None
    tear_mean = 0.0
    if use_tear_rim and t_ct is not None:
        msk_use = (
            valid_mask_hw
            if valid_mask_hw is not None
            else np.ones(p_rv3_hw.shape[:2], dtype=bool)
        )
        tear_risk = compute_tear_rim_suppression(
            t_ct,
            msk_use,
            anchors=anchors,
            pts_hw3=pts_hw3,
            vol_shape_zyx=vol_shape_zyx,
        )
        tear_mean = float(tear_risk.mean().item())

    out = fusion_mod(
        {"reader_v3_q4": p1},
        collaborator_prob=p2,
        ct_slab=t_ct,
        anchors=anchors,
        tear_rim_risk=tear_risk,
        return_outputs=False,
    )
    prob = np.clip(out[0, 0].detach().float().cpu().numpy(), 0.0, 1.0).astype(np.float32, copy=False)
    if valid_mask_hw is not None:
        prob = np.where(np.asarray(valid_mask_hw, dtype=bool), prob, 0.0).astype(np.float32, copy=False)
    return prob, tear_mean


@torch.inference_mode()
def apply_fusion_v2_cube_sheets(
    fusion_mod: CalibratedMultiReaderFusionV2,
    p_rv3_list: Sequence[np.ndarray],
    p_collab_list: Sequence[np.ndarray] | None,
    stacks_u8: Sequence[np.ndarray],
    mask_np: np.ndarray,
    points_np: np.ndarray,
    anchors: ScrollAnchorStats,
    *,
    vol_shape_zyx: tuple[int, int, int] = (256, 256, 256),
    use_tear_rim: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[list[np.ndarray], list[float]]:
    """Apply `CalibratedMultiReaderFusionV2` + interior tear-rim suppression across all `K` cube sheets."""
    out_probs: list[np.ndarray] = []
    tear_means: list[float] = []
    for k in range(len(stacks_u8)):
        msk = np.asarray(mask_np[k], dtype=bool)
        if not np.any(msk):
            out_probs.append(np.zeros(p_rv3_list[k].shape[:2], dtype=np.float32))
            tear_means.append(0.0)
            continue
        p_c = p_collab_list[k] if p_collab_list is not None else None
        p_f, tm = apply_fusion_v2_2d(
            fusion_mod,
            p_rv3_list[k],
            p_c,
            stacks_u8[k],
            anchors,
            valid_mask_hw=msk,
            pts_hw3=points_np[k],
            vol_shape_zyx=vol_shape_zyx,
            use_tear_rim=use_tear_rim,
            device=device,
        )
        out_probs.append(p_f)
        tear_means.append(tm)
    return out_probs, tear_means


WAVE3_SPLAT_PRESETS: dict[str, dict[str, Any]] = {
    "std": {"kind": "std"},
    "t4_default": {
        "kind": "rank_preserving",
        "splat_offsets": (-3, 3),
        "normal_step": 0.5,
        "chunk_size": 4,
        "alpha_t4": 1.0,
        "air_suppress": 0.0,
        "tau_shift_sigma": -0.10,
    },
    "t4_compact": {
        "kind": "rank_preserving",
        "splat_offsets": (-2, 2),
        "normal_step": 0.5,
        "chunk_size": 4,
        "alpha_t4": 1.0,
        "air_suppress": 0.0,
        "tau_shift_sigma": -0.10,
    },
}

WAVE3B_SPLAT_PRESETS: dict[str, dict[str, Any]] = {
    "std": {"kind": "std"},
    "t4_default": {
        "kind": "rank_preserving",
        "splat_offsets": (-3, 3),
        "normal_step": 0.5,
        "chunk_size": 4,
        "alpha_t4": 1.0,
        "air_suppress": 0.0,
        "tau_shift_sigma": -0.10,
    },
    "t4_air88": {
        "kind": "rank_preserving",
        "splat_offsets": (-3, 3),
        "normal_step": 0.5,
        "chunk_size": 4,
        "alpha_t4": 1.0,
        "air_suppress": 0.88,
        "tau_shift_sigma": -0.10,
    },
    "t4_soft75_air88": {
        "kind": "rank_preserving",
        "splat_offsets": (-3, 3),
        "normal_step": 0.5,
        "chunk_size": 4,
        "alpha_t4": 0.75,
        "air_suppress": 0.88,
        "tau_shift_sigma": -0.10,
    },
    "t4_soft50_air88": {
        "kind": "rank_preserving",
        "splat_offsets": (-3, 3),
        "normal_step": 0.5,
        "chunk_size": 4,
        "alpha_t4": 0.50,
        "air_suppress": 0.88,
        "tau_shift_sigma": -0.10,
    },
    "t4_soft25_air90": {
        "kind": "rank_preserving",
        "splat_offsets": (-3, 3),
        "normal_step": 0.5,
        "chunk_size": 4,
        "alpha_t4": 0.25,
        "air_suppress": 0.90,
        "tau_shift_sigma": -0.05,
    },
}


@torch.inference_mode()
def splat_std_cube_torch(
    probs_2d: Sequence[np.ndarray | torch.Tensor],
    pts_np: np.ndarray | torch.Tensor,
    nrm_np: np.ndarray | torch.Tensor,
    msk_np: np.ndarray | torch.Tensor,
    side: int,
    *,
    rescale_ls05: bool = False,
    device: torch.device | str = "cuda",
    return_numpy: bool = False,
) -> torch.Tensor | np.ndarray:
    """GPU-fast exact equivalent of `_splat_std_cube` (`depths = (-1, 0, +1, +2)`, `~15 ms/cube`)."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    s = int(side)
    n_vox = s * s * s
    out_val = torch.zeros((n_vox,), dtype=torch.float32, device=dev)
    out_wt = torch.zeros((n_vox,), dtype=torch.float32, device=dev)
    depths = (-1.0, 0.0, 1.0, 2.0)

    for k, prob_2d in enumerate(probs_2d):
        m_k = torch.as_tensor(msk_np[k], device=dev, dtype=torch.bool)
        if not bool(m_k.any().item()):
            continue
        p_pts = torch.as_tensor(pts_np[k], device=dev, dtype=torch.float32)[m_k]
        p_nrm = torch.as_tensor(nrm_np[k], device=dev, dtype=torch.float32)[m_k]
        p_val = torch.as_tensor(prob_2d, device=dev, dtype=torch.float32)
        if rescale_ls05:
            p_val = rescale_ls05_probs(p_val)
        v_flat = p_val[m_k].clamp(0.0, 1.0)
        ones = torch.ones_like(v_flat)

        for depth in depths:
            q = torch.round(p_pts + depth * p_nrm).to(torch.int64)
            inside = (
                (q[:, 0] >= 0)
                & (q[:, 0] < s)
                & (q[:, 1] >= 0)
                & (q[:, 1] < s)
                & (q[:, 2] >= 0)
                & (q[:, 2] < s)
            )
            if not bool(inside.any().item()):
                continue
            qi = q[inside]
            j = qi[:, 0] * (s * s) + qi[:, 1] * s + qi[:, 2]
            out_val.index_add_(0, j, v_flat[inside])
            out_wt.index_add_(0, j, ones[inside])

    nz = out_wt > 1e-6
    vol_flat = torch.zeros((n_vox,), dtype=torch.float32, device=dev)
    vol_flat[nz] = (out_val[nz] / out_wt[nz]).clamp(0.0, 1.0)
    vol_3d = vol_flat.view(s, s, s)
    if return_numpy:
        return vol_3d.detach().cpu().numpy().astype(np.float32, copy=False)
    return vol_3d


@torch.inference_mode()
def compute_voxel_papyrus_gate_3d(
    raw_u8: np.ndarray | torch.Tensor,
    anchors: ScrollAnchorStats,
    *,
    air_suppress: float = 0.88,
    tau_shift_sigma: float = -0.10,
    temp_sigma: float = 0.20,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Compute smooth 3D voxel-level papyrus gate `1 - air_suppress * sigmoid((tau_g - I) / temp)` in `[0, 1]`."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    raw_t = torch.as_tensor(raw_u8, device=dev, dtype=torch.float32)
    s_air = float(air_suppress)
    if s_air <= 0.0:
        return torch.ones_like(raw_t, dtype=torch.float32)
    sig_g = max(float(anchors.sigma_global), 2.0)
    tau_g = float(anchors.tau_otsu) + float(tau_shift_sigma) * sig_g
    temp = max(float(temp_sigma) * sig_g, 1.5)
    vox_air = torch.sigmoid((tau_g - raw_t) / temp)
    return (1.0 - s_air * vox_air).clamp(0.0, 1.0)


@torch.inference_mode()
def splat_cube_rank_preserving(
    pts_np: np.ndarray,
    nrm_np: np.ndarray,
    msk_np: np.ndarray,
    probs_2d: Sequence[np.ndarray],
    stacks_u8: Sequence[np.ndarray],
    raw_u8: np.ndarray,
    anchors: ScrollAnchorStats,
    *,
    band_3d: np.ndarray | None = None,
    normal_3d: np.ndarray | None = None,
    splat_offsets: tuple[int, int] = (-3, 3),
    normal_step: float = 0.5,
    rescale_ls05: bool = False,
    alpha_t4: float = 1.0,
    air_suppress: float = 0.0,
    tau_shift_sigma: float = -0.10,
    chunk_size: int = 4,
    device: torch.device | str = "cuda",
) -> tuple[np.ndarray, dict[str, float]]:
    """One-shot `H4A-4` rank-preserving splat (+ optional soft-floor `std` blend & 3D CT-air gate)."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    t0 = time.perf_counter()
    prep = prepare_rank_preserving_cube(
        pts_np,
        nrm_np,
        msk_np,
        stacks_u8,
        raw_u8,
        anchors=anchors,
        band_3d=band_3d,
        normal_3d=normal_3d,
        splat_offsets=splat_offsets,
        normal_step=float(normal_step),
        chunk_size=int(chunk_size),
        device=dev,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_prep = time.perf_counter() - t0
    t1 = time.perf_counter()
    vol_t = apply_prepared_rank_preserving_cube(
        prep,
        probs_2d,
        rescale_ls05=bool(rescale_ls05),
        return_numpy=False,
    )
    alpha = float(alpha_t4)
    if alpha < 1.0:
        side = int(raw_u8.shape[0])
        std_t = splat_std_cube_torch(
            probs_2d,
            pts_np,
            nrm_np,
            msk_np,
            side,
            rescale_ls05=bool(rescale_ls05),
            device=dev,
            return_numpy=False,
        )
        vol_t = alpha * vol_t + (1.0 - alpha) * std_t
    if float(air_suppress) > 0.0:
        gate_3d = compute_voxel_papyrus_gate_3d(
            raw_u8,
            anchors,
            air_suppress=float(air_suppress),
            tau_shift_sigma=float(tau_shift_sigma),
            device=dev,
        )
        vol_t = vol_t * gate_3d
    pred_3d = vol_t.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32, copy=False)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_apply = time.perf_counter() - t1
    return pred_3d, {
        "prep_s": t_prep,
        "apply_s": t_apply,
        "total_s": t_prep + t_apply,
        "active_voxels": int(prep.active_voxels),
        "cache_mb": round(prep.cache_bytes / 1e6, 2),
        "peak_est_mb": round(prep.peak_working_bytes_est / 1e6, 2),
    }


__all__ = [
    "FastConv3DStem",
    "WAVE3_SPLAT_PRESETS",
    "WAVE3B_SPLAT_PRESETS",
    "apply_fusion_v2_2d",
    "apply_fusion_v2_cube_sheets",
    "build_wave3_adapter_v2",
    "build_wave3_fusion_v2",
    "compute_voxel_papyrus_gate_3d",
    "infer_adapter_v2_cube_sheets_batched",
    "infer_adapter_v2_flat_stack",
    "infer_reader_v3_cube_sheets_batched",
    "is_fast_conv_adapter",
    "load_any_dinovol_adapter",
    "reflect_pad_flat_stack_centered",
    "sample_raw_student_slab_17",
    "splat_cube_rank_preserving",
    "splat_std_cube_torch",
    "tifxyz_robust_normalize_masked_batch_torch",
]
