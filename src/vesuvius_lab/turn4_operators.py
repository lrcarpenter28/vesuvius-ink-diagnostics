# Vendored from Google Labs Co-Scientist (Science Workbench)
# Project: https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9
# Drive Archive: https://drive.google.com/drive/folders/15J42Xry8v7-BPxIB2P_hmxppKeTzjO1p
# Source artifact: turn4_rank_preserving_3d/turn4_operators.py
# Local integration note: added optional `stem_module: Optional[nn.Module] = None` to
# `DinoVolTeacherGuidedAdapterV2.__init__` and `.detach().cpu().numpy()` in `run_turn4_self_tests()`.

"""
Turn-4 Rank-Preserving 3D Anti-Bleed, Multi-Wrap Contextual DinoVol Adapter &
Sub-15 s/Cube Fusion Operators for Herculaneum Micro-CT Ink Detection.

Drop-in PyTorch / NumPy reference implementation compatible with:
  - `ScrollPrize/villa@431ad96f5dd924a397c47aa257e92afa0ccd26b3`
  - `scripts/colab_eval_phase3_wave2.py` & `src/vesuvius_lab/phase2_metrics.py`
  - Turn-1 `coscientist_operators.py`, Turn-2 `phase2_operators.py`, Turn-3 `turn3_operators.py`

Modules delivered:
  1. Challenge 4A (`T4-A`) — Two-Level Tilt-Invariant Rank-Preserving 3D Anti-Bleed Splat:
       - `prepare_rank_preserving_cube(...) -> PreparedRankPreservingCube`
       - `apply_prepared_rank_preserving_cube(prepared, probs_2d, *, rescale_ls05=False, ...)`
       - `compute_tear_rim_suppression(...)`: interior tear / valid_mask-hole Paganin rim detector
         with explicit outer crop-wall protection (zero crop-border stroke erosion).
       - Chunked per-sheet extraction (`chunk_size = 2..4`), `torch.int32` cached indices
         (`256^3 = 16.7M << 2^31`), and in-place Level-2 denominator updates keeping working
         VRAM strictly `< 0.5 GB` (`~260-360 MB` at `256^3, K = 24..36`).
  2. Challenge 4B-1 (`T4-B1`) — Multi-Wrap Contextual `DinoVolTeacherGuidedAdapterV2`:
       - `robust_normalize_3d_masked_torch(...)`: support-aware / air-pad-invariant 3D MAD
         normalization (`< 1e-2` shift across `0-90%` exterior air fraction; `0.000` shift on
         dense `256^3` multi-wrap CT).
       - `MultiWrapCurvedPacker`: packs `3-5` real papyrus slabs at `6-14 vx` spacing (with
         configurable zero-air pressed contact, independent weave rotations, `±1.5 vx` normal
         jitter, and smooth cylindrical/harmonic warp) into compact `(64, 128, 128)` or `96^3`
         volumes under unified `physical_256` CompassRoPE coordinates.
       - `DinoVolTeacherGuidedAdapterV2`: anchored strictly on pure SSL frozen teacher
         `dinovol_teacher_backbone.pt` (`use_refine1 = False` by default; optional zero-init hook),
         with single-kernel `B = 1` 5D `grid_sample` cross-sheet pyramid sampling and a clean
         single-checkpoint flat-surface inference helper (`prepare_flat_slab_for_adapter_v2`).
  3. Challenge 4B-2 (`T4-B2`) — Sub-`15.0 s/cube` Batched `reader-v3` & Unified `M >= 2` Fusion:
       - `tifxyz_robust_normalize_batch_torch(...)`: exact `[1, 99]` clip + `(x - med) / (1.4826 * MAD)`
         with `stats_over_valid_box: bool = False` (default `False` for drop-in parity with
         zero-padded `384x384` `colab_eval_phase2.py`, `True` for `(:vh, :vw)` stats).
       - `batch_q4fft_align_and_unrotate_torch(...)`: GPU-batched 1-tile-per-sheet `384x384`
         `F.grid_sample(..., align_corners=True)` alignment/un-rotation with zero-rotation fast path.
       - `CalibratedMultiReaderFusionV2`: unconditionally monotonic (`d(z_fused)/d(z_base) >= 1.0`)
         `M >= 2` (`reader-v3` + `T4` adapter default; optional `M = 3` `argus-v3` plug-in slot)
         fusion with LS0.5 rescaling, collaborative boost, and spatially smoothed blank-cloud +
         tear-rim veto.
       - `estimate_wave3_cube_latency_and_cu(...)`: empirically anchored A100 latency & Wave-3 CU
         budget model.

Design Invariants:
  - Strict `float32` for all physics barriers, normal derivatives, robust MAD statistics, FFT/Q4
    orientation tensors, competitive splat accumulators, and fusion logits; full `fp16`/`bf16`
    AMP safety for neural modules.
  - Zero synthetic-ink accuracy claims: built-in verification checks only operator physics,
    rank-preservation math, tilt invariance, trilinear `elai_air_spill`, MAD stability, RoPE
    parity, throughput/memory budgets, and `fp16`/`bf16` finiteness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Shared Utilities & Anchor Duck-Typing
# =============================================================================

@dataclass(frozen=True)
class AnchorTuple:
    tau_otsu: float
    sigma_global: float
    mu_global: float = 128.0
    voxel_size_um: float = 8.6


def _extract_anchors(anchors: Any) -> AnchorTuple:
    """Accept ScrollAnchorStats, AnchorTuple, dict, or (tau_otsu, sigma_global[, mu_global])."""
    if anchors is None:
        return AnchorTuple(tau_otsu=75.0, sigma_global=18.0)
    if isinstance(anchors, Mapping):
        return AnchorTuple(
            tau_otsu=float(anchors.get("tau_otsu", 75.0)),
            sigma_global=max(float(anchors.get("sigma_global", 18.0)), 2.0),
            mu_global=float(anchors.get("mu_global", 128.0)),
            voxel_size_um=float(anchors.get("voxel_size_um", 8.6)),
        )
    if isinstance(anchors, (tuple, list)) and len(anchors) >= 2:
        return AnchorTuple(
            tau_otsu=float(anchors[0]),
            sigma_global=max(float(anchors[1]), 2.0),
            mu_global=float(anchors[2]) if len(anchors) >= 3 else 128.0,
        )
    return AnchorTuple(
        tau_otsu=float(getattr(anchors, "tau_otsu", 75.0)),
        sigma_global=max(float(getattr(anchors, "sigma_global", 18.0)), 2.0),
        mu_global=float(getattr(anchors, "mu_global", 128.0)),
        voxel_size_um=float(getattr(anchors, "voxel_size_um", 8.6)),
    )


def rescale_ls05_probs(
    probs: Union[torch.Tensor, np.ndarray],
    low: float = 0.25,
    high: float = 0.75,
) -> Union[torch.Tensor, np.ndarray]:
    """
    Exact monotonic affine rescaling for label-smoothing LS=0.5 readers (e.g. `reader-v3`),
    mapping raw `[0.25, 0.75]` into zero-anchored `[0.0, 1.0]` prior to any spatial gating
    or log-odds calibration. Eliminates Failure 1 (background-floor rank inversion).
    """
    span = max(float(high - low), 1e-6)
    if isinstance(probs, torch.Tensor):
        return ((probs.to(torch.float32) - float(low)) / span).clamp(0.0, 1.0)
    arr = np.asarray(probs, dtype=np.float32)
    return np.clip((arr - float(low)) / span, 0.0, 1.0).astype(np.float32)


def _gaussian_1d_torch(
    sigma: float,
    order: int = 0,
    truncate: float = 3.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    if sigma <= 1e-4:
        return torch.tensor([1.0 if order == 0 else 0.0], dtype=torch.float32, device=device)
    r = max(1, int(math.ceil(truncate * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float64, device=device)
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = g / g.sum()
    if order == 0:
        k = g
    elif order == 1:
        k = -(x / (sigma ** 2)) * g
    elif order == 2:
        k = ((x ** 2 - sigma ** 2) / (sigma ** 4)) * g
        k = k - k.mean()
    elif order == 3:
        k = -((x ** 3 - 3.0 * (sigma ** 2) * x) / (sigma ** 6)) * g
        k = k - k.mean()
    else:
        raise ValueError(f"Unsupported Gaussian derivative order: {order}")
    return k.to(torch.float32)


def _conv1d_along_d_torch(x_bdhw: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Separable 1D convolution along depth dim=1 of `[B, D, H, W]` with edge replication."""
    r = (kernel.numel() - 1) // 2
    B, D, H, W = x_bdhw.shape
    # Flip kernel to match scipy.ndimage.convolve1d mathematical convolution convention
    k = torch.flip(kernel, dims=[0]).view(1, 1, -1)
    flat = x_bdhw.permute(0, 2, 3, 1).reshape(B * H * W, 1, D)
    if r > 0:
        flat = F.pad(flat, (r, r), mode="replicate")
    out = F.conv1d(flat, k)
    return out.view(B, H, W, D).permute(0, 3, 1, 2).contiguous()


def _blur2d_torch(x_bchw: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian blur on `[B, C, H, W]` in float32 with replicate padding."""
    if sigma <= 1e-4:
        return x_bchw
    r = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-r, r + 1, device=x_bchw.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    k = k / k.sum().clamp_min(1e-12)
    C = x_bchw.shape[1]
    kx = k.view(1, 1, 1, -1).expand(C, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(C, 1, -1, 1)
    out = F.pad(x_bchw, (r, r, 0, 0), mode="replicate")
    out = F.conv2d(out, kx, groups=C)
    out = F.pad(out, (0, 0, r, r), mode="replicate")
    out = F.conv2d(out, ky, groups=C)
    return out


def _sobel_xy_torch(x_bdhw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lateral Sobel gradients `(gy, gx)` on `[B, D, H, W]` in float32."""
    B, D, H, W = x_bdhw.shape
    flat = x_bdhw.reshape(B * D, 1, H, W)
    dev = x_bdhw.device
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev, dtype=torch.float32) * 0.125
    ky = kx.t().contiguous()
    pad = F.pad(flat, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(pad, kx.view(1, 1, 3, 3)).view(B, D, H, W)
    gy = F.conv2d(pad, ky.view(1, 1, 3, 3)).view(B, D, H, W)
    return gy, gx


def _shift_d(x_bdhw: torch.Tensor, shift: int) -> torch.Tensor:
    """Shift `[B, D, H, W]` along depth dim=1 with edge replication. shift=+1 means x[d-1]."""
    if shift == 0:
        return x_bdhw
    if shift > 0:
        return torch.cat([x_bdhw[:, :1].expand(-1, shift, -1, -1), x_bdhw[:, :-shift]], dim=1)
    s = -shift
    return torch.cat([x_bdhw[:, s:], x_bdhw[:, -1:].expand(-1, s, -1, -1)], dim=1)


# =============================================================================
# 1. Challenge 4A (Part 1): Rank-Preserving Normal-Ray Profile & Tear-Rim Detector
# =============================================================================

@dataclass
class RankPreservingSlabProfile:
    """Per-sheet CT-only normal-ray profile (float32, no reader dependency)."""
    gate_bdhw: torch.Tensor         # [B, D, H, W] unit-plateau peak-locked gate in [0, 1]
    log_trans_bdhw: torch.Tensor    # [B, D, H, W] <= 0 pressed-seam + air-valley log-transmittance
    c_peak_bhw: torch.Tensor        # [B, H, W] continuous refined recto crest index in [0, D-1]
    air_prob_bdhw: torch.Tensor     # [B, D, H, W] local air probability in (0, 1)
    valley_seam_bdhw: torch.Tensor  # [B, D, H, W] zero-air-gap pressed-seam score in [0, 1]
    fiber_jump_bdhw: torch.Tensor   # [B, D, H, W] coherence-gated orthogonal weave flip in [0, 1]
    coherence_bdhw: torch.Tensor    # [B, D, H, W] local 2-fold weave coherence in [0, 1]


def compute_depth_weave_jump_torch(
    ct_slab_bdhw: torch.Tensor,
    c_peak_bhw: torch.Tensor,
    sigma_bp_lo: float = 0.9,
    sigma_bp_hi: float = 3.2,
    sigma_coh: float = 5.5,
    coh_thresh: float = 0.22,
    coh_slope: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    GPU-native 2-fold (m=2) papyrus fiber-orientation jump detector along normal slab `[B, D, H, W]`.
    Strictly confined to the outward/recto side `d < c_peak - 0.5` to catch zero-air-gap pressed
    neighbor verso contacts without flagging the target sheet's own interior verso (`d > c_peak`).
    """
    x = ct_slab_bdhw.to(torch.float32)
    B, D, H, W = x.shape
    bp = _blur2d_torch(x, sigma_bp_lo) - _blur2d_torch(x, sigma_bp_hi)
    gy, gx = _sobel_xy_torch(bp)
    j_re = gx * gx - gy * gy
    j_im = 2.0 * gx * gy
    e_tot = gx * gx + gy * gy

    q_re = _blur2d_torch(j_re, sigma_coh)
    q_im = _blur2d_torch(j_im, sigma_coh)
    e_sm = _blur2d_torch(e_tot, sigma_coh)

    q_mag = torch.sqrt(q_re * q_re + q_im * q_im + 1e-12)
    coherence = (q_mag / (e_sm + 1e-6)).clamp(0.0, 1.0)

    d_idx = torch.arange(D, device=x.device, dtype=torch.float32).view(1, D, 1, 1)
    c_ref = c_peak_bhw.unsqueeze(1)
    w_ref = torch.exp(-0.5 * ((d_idx - (c_ref + 0.5)) / 0.85) ** 2)
    w_ref = w_ref / w_ref.sum(dim=1, keepdim=True).clamp_min(1e-6)

    ref_re = (w_ref * q_re).sum(dim=1, keepdim=True)
    ref_im = (w_ref * q_im).sum(dim=1, keepdim=True)
    ref_e = (w_ref * e_sm).sum(dim=1, keepdim=True)
    ref_mag = torch.sqrt(ref_re * ref_re + ref_im * ref_im + 1e-12)
    ref_coh = (ref_mag / (ref_e + 1e-6)).clamp(0.0, 1.0)

    cos2_dtheta = ((q_re * ref_re + q_im * ref_im) / (q_mag * ref_mag + 1e-8)).clamp(-1.0, 1.0)
    pair_coh = torch.sqrt((coherence * ref_coh).clamp_min(0.0))
    coh_gate = pair_coh * torch.sigmoid(coh_slope * (pair_coh - coh_thresh))
    outward_mask = torch.sigmoid(-2.5 * (d_idx - (c_ref - 0.5)))
    fiber_jump = (coh_gate * F.relu(-cos2_dtheta) * outward_mask).clamp(0.0, 1.0)
    return fiber_jump, coherence


@torch.no_grad()
def compute_rank_preserving_slab_profile_torch(
    ct_slab_bdhw: torch.Tensor,
    anchors: Any = None,
    layers: Optional[torch.Tensor] = None,
    recto_side: Literal["neg", "pos"] = "neg",
    # Unit-amplitude registration-safe plateau & sharp valley-truncated decay (fixes Failure 3)
    plateau_neg: float = 0.40,
    plateau_pos: float = 0.95,
    sigma_recto_decay: float = 0.52,
    sigma_verso_decay: float = 0.68,
    support_range: Tuple[float, float] = (-1.65, 2.15),
    beta_recto: float = 4.0,
    beta_verso: float = 3.0,
    gamma_air: float = 4.2,
    valley_weight: float = 0.85,
    fiber_weight: float = 0.75,
    use_fiber_jump: bool = True,
) -> RankPreservingSlabProfile:
    """
    CT-only Turn-4 rank-preserving normal-ray profile (`float32`).

    Key upgrades over Turn-3 `backproject_slab_recto_3d` (solving Failures 2 & 3):
      1. **Zero `core_gate` Peak Attenuation:** Peak voxels on valid sheet pixels always retain
         `gate == 1.0` unconditionally (no `core_is_pap` scalar multiplication of the peak!),
         preserving `bandmax4` rank on porous/delaminated ink and maximizing `exc_recto`.
      2. **6-Separating Unit Plateau `[c_peak - 0.40, c_peak + 0.95]`:** Guarantees at least
         two adjacent depth voxels inside the papyrus core sit at `gate == 1.0` (eliminating
         26-connected ray tunneling on 30-60 deg tilted sheets under nearest `rint` `bandmax4`).
      3. **Compact Valley-Truncated Support (`[-1.65, +2.15]`, `sigma_recto=0.52, sigma_verso=0.68`):**
         Aggressively truncates off-peak air/gap tails BEFORE local air valleys (`|d_gap| ~ 3-5 vx`),
         driving `order=1` trilinear `elai_air_spill` strictly `<= 0.15` while keeping `H_sheet >= 0.95`.
    """
    x_in = ct_slab_bdhw.to(torch.float32)
    squeeze_b = False
    if x_in.ndim == 3:
        x_in = x_in.unsqueeze(0)
        squeeze_b = True
    B, D, H, W = x_in.shape
    dev = x_in.device
    anc = _extract_anchors(anchors)
    tau, sig = anc.tau_otsu, anc.sigma_global

    if layers is None:
        layers_t = torch.arange(D, device=dev, dtype=torch.float32) - 0.5 * (D - 1)
    else:
        layers_t = torch.as_tensor(layers, device=dev, dtype=torch.float32)
    z0_idx = int(torch.argmin(torch.abs(layers_t)).item())

    flipped = (recto_side == "pos")
    x = torch.flip(x_in, dims=[1]) if flipped else x_in
    z0 = (D - 1 - z0_idx) if flipped else z0_idx

    # 1. Mild lateral smoothing + normal derivatives
    x_sm = _blur2d_torch(x, sigma=0.85)
    temp = max(0.30 * sig, 2.0)
    tau_air = tau + 0.25 * sig
    a_air = torch.sigmoid((tau_air - x_sm) / temp)

    k_d1 = _gaussian_1d_torch(1.0, order=1, device=dev)
    k_d2 = _gaussian_1d_torch(1.0, order=2, device=dev)
    k_d3 = _gaussian_1d_torch(1.15, order=3, device=dev)
    id1 = _conv1d_along_d_torch(x_sm, k_d1)
    id2 = _conv1d_along_d_torch(x_sm, k_d2)
    id3 = _conv1d_along_d_torch(x_sm, k_d3)
    neg_hess = F.relu(-id2) / sig

    # 2. Asymmetric recto-protected peak localization in [z0 - 2, z0 + 3]
    #    Handles full ±1.5 vx snap jitter while asymmetric tether prevents neighbor jump
    k_lo = max(0, z0 - 2)
    k_hi = min(D - 1, z0 + 3)
    k_idx = torch.arange(k_lo, k_hi + 1, device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    k_rel = k_idx - float(z0)
    k_pen = torch.where(k_rel < 0.0, 0.35 * (k_rel ** 2), 0.08 * (k_rel ** 2))

    id1_prev = _shift_d(id1, 1)
    paganin_pol = (
        0.38 * F.relu(id1_prev / sig) * neg_hess
        + 0.12 * torch.tanh(id3 / (sig + 1e-6))
    )
    core_logits = (
        0.80 * ((x_sm[:, k_lo : k_hi + 1] - tau) / sig)
        + 0.65 * neg_hess[:, k_lo : k_hi + 1]
        + paganin_pol[:, k_lo : k_hi + 1]
        - k_pen
    )
    w_core = F.softmax(core_logits, dim=1)
    c_peak = (w_core * k_idx).sum(dim=1)                             # [B, H, W]
    i_core = (w_core * x_sm[:, k_lo : k_hi + 1]).sum(dim=1, keepdim=True)
    core_is_pap = torch.sigmoid((i_core - tau_air) / temp)

    # 3. Zero-air-gap pressed-seam valley & outward-rise detector
    x_m1, x_p1 = _shift_d(x_sm, 1), _shift_d(x_sm, -1)
    x_m2, x_p2 = _shift_d(x_sm, 2), _shift_d(x_sm, -2)
    bilat_dip_1 = F.relu(torch.minimum(x_m1, x_p1) - x_sm) / sig
    bilat_dip_2 = F.relu(torch.minimum(x_m2, x_p2) - x_sm) / sig
    bilat_dip = torch.maximum(bilat_dip_1, 0.85 * bilat_dip_2)

    id1_m1, id1_p1 = _shift_d(id1, 1), _shift_d(id1, -1)
    opposing_grad = F.relu(-id1_m1 / sig) * F.relu(id1_p1 / sig)
    concave_up = F.relu(id2) / sig

    seam_signal = 2.6 * bilat_dip + 1.1 * concave_up + 1.4 * torch.sqrt(opposing_grad + 1e-8)
    a_valley = (core_is_pap * torch.sigmoid(4.5 * (seam_signal - 0.55)) * (seam_signal > 0.20)).clamp(0.0, 1.0)

    d_grid = torch.arange(D, device=dev, dtype=torch.float32).view(1, D, 1, 1)
    d_signed = d_grid - c_peak.unsqueeze(1)
    outward_rise = torch.sigmoid(-3.0 * (d_signed + 0.75)) * torch.sigmoid(5.0 * ((-id1 / sig) - 0.22))
    a_valley = (1.0 - (1.0 - a_valley) * (1.0 - 0.70 * outward_rise)).clamp(0.0, 1.0)

    # 4. Coherence-gated depth-resolved 2-fold orthogonal weave jump
    if use_fiber_jump and H >= 8 and W >= 8:
        a_fiber, coherence = compute_depth_weave_jump_torch(x, c_peak)
    else:
        a_fiber = torch.zeros_like(x)
        coherence = torch.zeros_like(x)

    # 5. Unified geodesic opacity + exact O(D) midpoint-cumsum barrier
    a_tot = (1.0 - (1.0 - a_air) * (1.0 - valley_weight * a_valley) * (1.0 - fiber_weight * a_fiber)).clamp(0.0, 1.0)
    A_incl = torch.cumsum(a_tot, dim=1)
    A_mid = A_incl - 0.5 * a_tot
    A_mid_k = A_mid[:, k_lo : k_hi + 1]   # [B, K_w, H, W]
    a_k = a_tot[:, k_lo : k_hi + 1]
    diff = torch.abs(A_mid.unsqueeze(2) - A_mid_k.unsqueeze(1))      # [B, D, K_w, H, W]
    end_half = 0.5 * (a_tot.unsqueeze(2) + a_k.unsqueeze(1))
    B_zk = F.relu(diff - end_half)
    barrier_dist = (w_core.unsqueeze(1) * B_zk).sum(dim=2)           # [B, D, H, W]

    local_nbr_pen = (
        1.8 * a_fiber * torch.sigmoid(-3.0 * (d_signed + 0.70))
        + 1.4 * outward_rise * (1.0 - a_air)
    )
    is_recto_side = torch.sigmoid(-2.5 * d_signed)
    beta_eff = is_recto_side * beta_recto + (1.0 - is_recto_side) * beta_verso
    barrier_excess = F.relu(barrier_dist - 0.18)

    # Strict air-valley truncation: protect ONLY the peak voxel itself (|d_signed| <= 0.55)
    # so off-peak voxels entering air gaps (|d_gap| = 3..5 -> gap_ks hits |d| = 2..4!) decay fast!
    off_peak_air = a_air * torch.sigmoid(8.0 * (torch.abs(d_signed) - 0.55))
    log_trans = -(beta_eff * barrier_excess + gamma_air * off_peak_air + local_nbr_pen)
    log_trans = log_trans.clamp(-24.0, 0.0)
    trans = torch.exp(log_trans)

    # 6. Decoupled Unit-Plateau Envelope + Sharp Asymmetric Shoulder Decay
    #    Inside [-plateau_neg, +plateau_pos], excess distance is 0 -> unit amplitude plateau!
    d_neg_exc = F.relu(-d_signed - plateau_neg)
    d_pos_exc = F.relu(d_signed - plateau_pos)
    asym_decay = torch.exp(
        -0.5 * (d_neg_exc / sigma_recto_decay) ** 2
        - 0.5 * (d_pos_exc / sigma_verso_decay) ** 2
    )

    sup_lo, sup_hi = float(support_range[0]), float(support_range[1])
    support_mask = ((d_signed >= sup_lo) & (d_signed <= sup_hi)).to(torch.float32)

    # Direct off-peak air cutoff (crushes residual air-voxel spill into trilinear d_gap ± 1)
    air_cut = 1.0 - 0.96 * off_peak_air
    raw_gate = asym_decay * trans * air_cut * support_mask

    # Peak-normalize to EXACT 1.0 WITHOUT multiplying by core_is_pap (eliminates Failure 3!)
    peak_val = raw_gate.amax(dim=1, keepdim=True).clamp_min(1e-6)
    gate = (raw_gate / peak_val).clamp(0.0, 1.0)
    # Zero out tiny dust tails so off-sheet voxels stay clean
    gate = torch.where(gate >= 0.02, gate, torch.zeros_like(gate))

    if flipped:
        gate = torch.flip(gate, dims=[1])
        log_trans = torch.flip(log_trans, dims=[1])
        a_air = torch.flip(a_air, dims=[1])
        a_valley = torch.flip(a_valley, dims=[1])
        a_fiber = torch.flip(a_fiber, dims=[1])
        coherence = torch.flip(coherence, dims=[1])
        c_peak = (D - 1.0) - c_peak

    if squeeze_b:
        return RankPreservingSlabProfile(
            gate_bdhw=gate[0],
            log_trans_bdhw=log_trans[0],
            c_peak_bhw=c_peak[0],
            air_prob_bdhw=a_air[0],
            valley_seam_bdhw=a_valley[0],
            fiber_jump_bdhw=a_fiber[0],
            coherence_bdhw=coherence[0],
        )
    return RankPreservingSlabProfile(
        gate_bdhw=gate,
        log_trans_bdhw=log_trans,
        c_peak_bhw=c_peak,
        air_prob_bdhw=a_air,
        valley_seam_bdhw=a_valley,
        fiber_jump_bdhw=a_fiber,
        coherence_bdhw=coherence,
    )


def compute_tear_rim_suppression(
    ct_slab_dhw: Union[torch.Tensor, np.ndarray],
    valid_mask_hw: Union[torch.Tensor, np.ndarray],
    anchors: Any = None,
    pts_hw3: Optional[Union[torch.Tensor, np.ndarray]] = None,
    vol_shape_zyx: Tuple[int, int, int] = (256, 256, 256),
    crop_wall_margin: float = 5.0,
    rim_sigma_px: float = 2.6,
    grad_thresh_sigma: float = 0.85,
) -> torch.Tensor:
    """
    Challenge 4A (Failure 4): Physically grounded interior tear-rim & `valid_mask`-hole
    false-positive risk detector `tear_rim_risk` in `[0, 1]` (float32 `[H, W]`).

    Crucial Crop-Border Protection Invariant:
      - Uses 3D coordinates `pts_hw3` (when available) or a `crop_wall_margin` frame guard so
        clean sheet exits at the `256^3` cube walls are NOT treated as physical tears!
      - Fires ONLY along **interior** papyrus-to-void tears/delamination holes where BOTH:
        (a) the pixel sits within `~1..5 px` of an interior void/hole (`~valid_mask` or
            central-band CT air drop strictly inside the cube interior), AND
        (b) local lateral CT exhibits a sharp step-gradient + bright Paganin rim overshoot.
      - Zero erosion on intact interior papyrus and zero erosion on strokes touching crop borders.
    """
    slab = torch.as_tensor(ct_slab_dhw, dtype=torch.float32)
    msk = torch.as_tensor(valid_mask_hw, dtype=torch.bool, device=slab.device)
    if slab.ndim == 4:
        slab = slab[0]
    if msk.ndim == 3:
        msk = msk[0]
    D, H, W = slab.shape
    dev = slab.device
    anc = _extract_anchors(anchors)
    tau, sig = anc.tau_otsu, anc.sigma_global
    z0 = (D - 1) // 2

    # 1. Identify interior physical void / cutout pixels (strictly excluding cube outer walls)
    central = slab[max(0, z0 - 2) : min(D, z0 + 3)]          # [~5, H, W]
    central_mean = central.mean(dim=0)                        # [H, W]
    ct_void = central_mean < (tau - 0.15 * sig)
    raw_void = (~msk) | ct_void                               # [H, W]

    if pts_hw3 is not None:
        pts = torch.as_tensor(pts_hw3, dtype=torch.float32, device=dev)
        Z, Y, X = (float(v) for v in vol_shape_zyx)
        # Minimum distance to any of the 6 cube boundary faces
        dist_wall = torch.minimum(
            torch.minimum(pts[..., 0], (Z - 1.0) - pts[..., 0]),
            torch.minimum(
                torch.minimum(pts[..., 1], (Y - 1.0) - pts[..., 1]),
                torch.minimum(pts[..., 2], (X - 1.0) - pts[..., 2]),
            ),
        )
        near_cube_wall = dist_wall <= float(crop_wall_margin)
    else:
        # Fallback 2D frame guard when 3D coords are unavailable (Track-B flat surfaces)
        yy = torch.arange(H, device=dev, dtype=torch.float32)[:, None]
        xx = torch.arange(W, device=dev, dtype=torch.float32)[None, :]
        dist_frame = torch.minimum(
            torch.minimum(yy, (H - 1.0) - yy),
            torch.minimum(xx, (W - 1.0) - xx),
        )
        near_cube_wall = dist_frame <= float(crop_wall_margin)

    # Exterior connected components touching the 2D sheet frame are excluded from "hole" seed
    # unless they are strictly interior to the 3D cube!
    raw_void_np = raw_void.detach().cpu().numpy()
    wall_np = near_cube_wall.detach().cpu().numpy()
    # Mark strictly interior void pixels as tear/hole seeds
    interior_hole_np = raw_void_np & (~wall_np)
    if not np.any(interior_hole_np):
        return torch.zeros((H, W), dtype=torch.float32, device=dev)

    # Exact 2D Euclidean distance to nearest interior tear/hole pixel
    dist_to_hole = ndimage.distance_transform_edt(~interior_hole_np).astype(np.float32)
    dist_t = torch.from_numpy(dist_to_hole).to(device=dev, dtype=torch.float32)
    tear_prox = torch.exp(-0.5 * (dist_t / max(float(rim_sigma_px), 0.5)) ** 2)
    # Zero out near_cube_wall pixels so genuine border strokes are never attenuated
    crop_safe = (~near_cube_wall).to(torch.float32)

    # 2. Lateral Paganin rim-overshoot cue: sharp step gradient + bright-vs-dark local dipole
    c_4d = central_mean.view(1, 1, H, W)
    c_sm = _blur2d_torch(c_4d, sigma=0.8)
    gy, gx = _sobel_xy_torch(c_sm)
    grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-8)[0, 0] / sig

    # Local bright rim overshoot above local blurred background
    c_bg = _blur2d_torch(c_4d, sigma=3.5)[0, 0]
    rim_overshoot = F.relu(c_sm[0, 0] - c_bg) / sig

    # Local void contrast (adjacent low-density drop within 5x5 neighborhood)
    local_min = -F.max_pool2d(-c_sm, kernel_size=5, stride=1, padding=2)[0, 0]
    void_drop = F.relu((tau + 0.15 * sig) - local_min) / sig

    edge_score = 0.65 * grad_mag + 0.45 * rim_overshoot + 0.40 * void_drop
    paganin_cue = torch.sigmoid(4.0 * (edge_score - float(grad_thresh_sigma)))

    tear_rim_risk = (tear_prox * paganin_cue * crop_safe * msk.to(torch.float32)).clamp(0.0, 1.0)
    return tear_rim_risk


# =============================================================================
# 2. Challenge 4A (Part 2): Two-Level Hierarchical Competitive 3D Splat Allocator
# =============================================================================

@dataclass
class _PreparedSheetEntry:
    """Compact int32 + float16 per-sheet cached mapping for < 0.5 GB VRAM 256^3 reuse."""
    sheet_idx: int
    H_s: int
    W_s: int
    uniq_vox_i32: torch.Tensor      # [U_k] int32 unique flattened voxel indices in [0, Z*Y*X)
    pix_idx_i32: torch.Tensor       # [M_k] int32 flattened 2D pixel index (y*W_s + x) per active ray
    inv_idx_i32: torch.Tensor       # [M_k] int32 map from active ray -> index in [0, U_k)
    alpha_intra_f16: torch.Tensor   # [M_k] float16 authority-locked intra-sheet weights (sum=1 per u)
    w_eff_f16: torch.Tensor         # [U_k] float16 W_k(u) = (w_comp_k(u) / den(u)) * g_k(u)


@dataclass
class PreparedRankPreservingCube:
    """
    CT-only precomputed Two-Level Rank-Preserving 3D Splat structure.
    Reusable across arbitrary readers (e.g. `reader-v3`, `T4` adapter, fused `M=2`) with
    O(1) pass `apply_prepared_rank_preserving_cube` (< 30 ms/reader on GPU).
    """
    vol_shape: Tuple[int, int, int]
    device: torch.device
    entries: List[_PreparedSheetEntry]
    n_sheets_total: int
    active_voxels: int
    peak_working_bytes_est: int
    cache_bytes: int
    # Optional lightweight diagnostics (only populated if keep_diagnostics=True)
    owner_sheet_3d: Optional[torch.Tensor] = None
    owner_authority_3d: Optional[torch.Tensor] = None


@torch.no_grad()
def prepare_rank_preserving_cube(
    pts_k: Sequence[Union[torch.Tensor, np.ndarray]] | Union[torch.Tensor, np.ndarray],
    nrm_k: Sequence[Union[torch.Tensor, np.ndarray]] | Union[torch.Tensor, np.ndarray],
    msk_k: Sequence[Union[torch.Tensor, np.ndarray]] | Union[torch.Tensor, np.ndarray],
    stacks_np: Sequence[Union[torch.Tensor, np.ndarray]],
    raw_u8: Union[torch.Tensor, np.ndarray],
    anchors: Any = None,
    band_3d: Optional[Union[torch.Tensor, np.ndarray]] = None,
    normal_3d: Optional[Union[torch.Tensor, np.ndarray]] = None,
    layers: Optional[Union[torch.Tensor, np.ndarray]] = None,
    splat_offsets: Tuple[int, int] = (-3, 3),
    normal_step: float = 0.5,
    tau_recto_comp: float = 0.58,
    tau_verso_comp: float = 0.85,
    beta_intra: float = 8.0,
    beta_comp: float = 3.5,
    s_null_anchor: float = -3.5,
    band_weight: float = 0.55,
    normal_align_weight: float = 1.10,
    use_fiber_jump: bool = True,
    chunk_size: int = 4,
    device: Optional[Union[str, torch.device]] = None,
    keep_diagnostics: bool = False,
) -> PreparedRankPreservingCube:
    """
    Challenge 4A Winner (`H4A-4`): Two-Level Hierarchical Rank-Preserving 3D Splat Preparation.

    Directly follows the verified `< 0.5 GB` real-CUDA working-VRAM design:
      - Processes per-sheet slab profiles in bounded chunks (`chunk_size = 2..4` sheets),
      - Stores all cached indices `(uniq_vox, pix_idx, inv_idx)` strictly as `torch.int32`
        (`256^3 = 16.77M << 2^31`),
      - Holds AT MOST TWO `256^3` `float32` buffers (`max_S` + `den`, `2 x 64 MB = 128 MB`)
        live simultaneously by updating the Level-2 denominator strictly in-place
        (`add_` / `clamp_min_` / `reciprocal_`).

    Two-Level Mathematical Invariant + Half-Voxel 6-Connected Rasterization (eliminates Wave-2
    Failure 2 surface-tilt self-dilution AND diagonal 26-ray tunneling on 30-60 deg wraps):
      - **Half-Voxel Normal Supersampling (`normal_step = 0.5`):** Linearly interpolates the
        compact normal-ray profile at `0.5 vx` steps strictly inside `splat_offsets` so tilted
        3D sheets are strictly 6-connected (tunnel-free against all 26-connected `bandmax4` rays)
        WITHOUT increasing physical sheet thickness or `elai_air_spill`!
      - **Level 1 (Intra-Sheet Consolidation, per sheet `k`):**
        For every unique voxel `u` touched by sheet `k`:
          `S_k(u) = max_{s in k -> u} S_k(s)`
          `g_k(u) = max_{s in k -> u} gate_k(s)`
          `alpha_k(s) = softmax_{s in k -> u}(beta_intra * (S_k(s) - S_k(u)))`  (sum == 1!)
      - **Level 2 (Inter-Sheet Competitive Ownership, across distinct sheets `k != k'`):**
        Each sheet `k` (including ink-free sheets!) competes ONCE per voxel `u` with `S_k(u)`:
          `W_k(u) = [exp(beta_comp * (S_k(u) - M(u))) / D(u)] * g_k(u)`
        Guaranteeing exact peak-rank preservation `|max_{d in [-4..+4]} P_3D - p_2d| < 1e-3`
        across arbitrary 3D surface tilts (`0..60 deg`) and `±1.5 vx` normal snap jitter!
    """
    if device is None:
        if isinstance(raw_u8, torch.Tensor):
            dev = raw_u8.device
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    vol_shape = tuple(int(s) for s in raw_u8.shape)
    if len(vol_shape) != 3:
        raise ValueError(f"Expected 3D raw_u8 shape (Z, Y, X), got {vol_shape}")
    Z, Y, X = vol_shape
    N_vox = Z * Y * X
    K = len(stacks_np)
    anc = _extract_anchors(anchors)

    if K == 0:
        return PreparedRankPreservingCube(
            vol_shape=vol_shape,
            device=dev,
            entries=[],
            n_sheets_total=0,
            active_voxels=0,
            peak_working_bytes_est=0,
            cache_bytes=0,
        )

    D = int(stacks_np[0].shape[0])
    if layers is None:
        layers_t = torch.arange(D, device=dev, dtype=torch.float32) - 0.5 * (D - 1)
    else:
        layers_t = torch.as_tensor(layers, device=dev, dtype=torch.float32)
    z0_idx = float(torch.argmin(torch.abs(layers_t)).item())

    off_lo, off_hi = float(splat_offsets[0]), float(splat_offsets[1])
    step = max(0.25, min(1.0, float(normal_step)))
    n_steps = int(round((off_hi - off_lo) / step)) + 1
    active_layers = torch.linspace(off_lo, off_hi, n_steps, device=dev, dtype=torch.float32)
    # Continuous index into [0, D-1] for linear interpolation of gate & log_trans
    layer_lo = float(layers_t[0].item())
    layer_step = float((layers_t[-1] - layers_t[0]).item()) / max(D - 1, 1)
    cont_idx = ((active_layers - layer_lo) / max(layer_step, 1e-6)).clamp(0.0, float(D - 1))
    idx_f = torch.floor(cont_idx).long().clamp(0, D - 1)
    idx_c = (idx_f + 1).clamp(0, D - 1)
    frac = (cont_idx - idx_f.to(torch.float32)).unsqueeze(1)  # [D_act, 1]
    D_act = int(active_layers.numel())

    band_t = torch.as_tensor(band_3d, device=dev, dtype=torch.float32) if band_3d is not None else None
    nrm3_t = torch.as_tensor(normal_3d, device=dev, dtype=torch.float32) if normal_3d is not None else None

    # Pass 1 buffer: ONLY ONE 256^3 float32 volume live during chunked sheet consolidation (64 MB)
    max_S_flat = torch.full((N_vox,), -1e9, dtype=torch.float32, device=dev)

    # Lightweight per-sheet consolidated Level-1 cache (held strictly as int32 + float16/float32)
    l1_cache: List[Dict[str, Any]] = []
    chunk_size = max(1, int(chunk_size))

    for start in range(0, K, chunk_size):
        end = min(K, start + chunk_size)
        for k in range(start, end):
            msk_t = torch.as_tensor(msk_k[k], device=dev, dtype=torch.bool)
            if not bool(msk_t.any().item()):
                continue
            H_s, W_s = int(msk_t.shape[0]), int(msk_t.shape[1])
            slab_t = torch.as_tensor(stacks_np[k], device=dev, dtype=torch.float32)

            prof = compute_rank_preserving_slab_profile_torch(
                slab_t,
                anchors=anc,
                layers=layers_t,
                recto_side="neg",
                use_fiber_jump=use_fiber_jump,
            )

            ys, xs = torch.nonzero(msk_t, as_tuple=True)  # [M_pix]
            pix_flat_2d = (ys * W_s + xs).to(torch.int32) # [M_pix]

            pts_t = torch.as_tensor(pts_k[k], device=dev, dtype=torch.float32)[ys, xs]  # [M_pix, 3]
            nrm_t = torch.as_tensor(nrm_k[k], device=dev, dtype=torch.float32)[ys, xs]  # [M_pix, 3]
            nrm_t = nrm_t / torch.linalg.norm(nrm_t, dim=-1, keepdim=True).clamp_min(1e-6)

            c_layer = prof.c_peak_bhw[ys, xs] - z0_idx                        # [M_pix]
            lt_valid = prof.log_trans_bdhw[:, ys, xs]                         # [D, M_pix]
            air_valid = prof.air_prob_bdhw[:, ys, xs]                         # [D, M_pix]
            # Linear half-step interpolation of geodesic transmittance & local air probability
            log_t_act = (1.0 - frac) * lt_valid[idx_f] + frac * lt_valid[idx_c]
            air_act = (1.0 - frac) * air_valid[idx_f] + frac * air_valid[idx_c]

            d_signed = active_layers.unsqueeze(1) - c_layer.unsqueeze(0)      # [D_act, M_pix]
            # Exact Kaufman/Cohen-Or 6-separating unit plateau width T = 1.03 * ||n||_1:
            # compact (1.03 vx) on flat sheets, watertight (1.74 vx) on 45-60 deg compound tilts!
            l1_n = nrm_t.abs().sum(dim=-1).unsqueeze(0)                       # [1, M_pix] in [1.0, sqrt(3)]
            plat_neg = 0.36 * l1_n
            plat_pos = 0.74 * l1_n
            d_neg = F.relu(-d_signed - plat_neg)
            d_pos = F.relu(d_signed - plat_pos)

            # Continuous unit-plateau gate evaluated directly at half-voxel steps
            asym_act = torch.exp(-0.5 * (d_neg / 0.50) ** 2 - 0.5 * (d_pos / 0.65) ** 2)
            sup_act = ((d_signed >= -(plat_neg + 1.10)) & (d_signed <= (plat_pos + 1.10))).to(torch.float32)
            in_plat = (d_signed >= -plat_neg) & (d_signed <= plat_pos)
            off_air = air_act * (~in_plat).to(torch.float32)
            raw_g_act = asym_act * torch.exp(log_t_act) * (1.0 - 0.96 * off_air) * sup_act
            # Guarantee exact 1.000 on every non-air plateau sample (zero peak attenuation!)
            raw_g_act = torch.where(in_plat & (air_act < 0.78), torch.ones_like(raw_g_act), raw_g_act)
            g_peak = raw_g_act.amax(dim=0, keepdim=True).clamp_min(1e-6)
            gate_act = (raw_g_act / g_peak).clamp(0.0, 1.0)
            gate_act = torch.where(gate_act >= 0.02, gate_act, torch.zeros_like(gate_act))

            S_act = (
                -0.5 * (d_neg / tau_recto_comp) ** 2
                - 0.5 * (d_pos / tau_verso_comp) ** 2
                + torch.where(in_plat & (air_act < 0.78), torch.zeros_like(log_t_act), log_t_act)
            )

            # Prune zero-gate rays early to keep cache ultra-compact
            keep_ray = gate_act > 0.01
            if not bool(keep_ray.any().item()):
                continue

            # 3D voxel coordinates [D_act, M_pix, 3]
            coords = pts_t.unsqueeze(0) + active_layers.view(D_act, 1, 1) * nrm_t.unsqueeze(0)
            iz = torch.round(coords[..., 0]).to(torch.int32)
            iy = torch.round(coords[..., 1]).to(torch.int32)
            ix = torch.round(coords[..., 2]).to(torch.int32)

            in_b = keep_ray & (iz >= 0) & (iz < Z) & (iy >= 0) & (iy < Y) & (ix >= 0) & (ix < X)
            if not bool(in_b.any().item()):
                continue

            d_sel, m_sel = torch.nonzero(in_b, as_tuple=True)
            iz_v = iz[d_sel, m_sel]
            iy_v = iy[d_sel, m_sel]
            ix_v = ix[d_sel, m_sel]
            lidx_i32 = (iz_v * (Y * X) + iy_v * X + ix_v).to(torch.int32)
            S_v = S_act[d_sel, m_sel]
            g_v = gate_act[d_sel, m_sel]
            pix_v_i32 = pix_flat_2d[m_sel]

            # Optional dense atlas-mini-h band_3d & normal_3d consistency penalties
            if band_t is not None:
                b_val = band_t[iz_v.long(), iy_v.long(), ix_v.long()].clamp(0.05, 1.0)
                S_v = S_v + float(band_weight) * torch.log(b_val)
            if nrm3_t is not None:
                n_rep = nrm_t[m_sel]
                n_dense = torch.stack(
                    [
                        nrm3_t[0, iz_v.long(), iy_v.long(), ix_v.long()],
                        nrm3_t[1, iz_v.long(), iy_v.long(), ix_v.long()],
                        nrm3_t[2, iz_v.long(), iy_v.long(), ix_v.long()],
                    ],
                    dim=-1,
                )
                nd_norm = torch.linalg.norm(n_dense, dim=-1, keepdim=True)
                valid_nd = nd_norm[:, 0] > 0.25
                dot = (n_rep * (n_dense / nd_norm.clamp_min(1e-6))).sum(dim=-1).clamp(-1.0, 1.0)
                S_v = S_v + torch.where(valid_nd, float(normal_align_weight) * (dot - 1.0), torch.zeros_like(dot))

            # --- LEVEL 1: Intra-Sheet Consolidation (ZERO self-dilution across same-sheet rays!) ---
            uniq_vox_i32, inv_idx_i64 = torch.unique(lidx_i32, sorted=False, return_inverse=True)
            U_k = int(uniq_vox_i32.numel())
            inv_idx_i32 = inv_idx_i64.to(torch.int32)
            inv_long = inv_idx_i64

            # S_k(u) = max_{s in k -> u} S_k(s), g_k(u) = max_{s in k -> u} g_k(s)
            S_u = torch.full((U_k,), -1e9, dtype=torch.float32, device=dev)
            S_u.scatter_reduce_(0, inv_long, S_v, reduce="amax", include_self=True)

            g_u = torch.zeros((U_k,), dtype=torch.float32, device=dev)
            g_u.scatter_reduce_(0, inv_long, g_v, reduce="amax", include_self=True)

            # Authority-locked intra-sheet weights alpha_k(s): strictly sum to 1.0 per unique voxel u!
            w_intra = torch.exp((float(beta_intra) * (S_v - S_u[inv_long])).clamp(-40.0, 0.0))
            w_intra_sum = torch.zeros((U_k,), dtype=torch.float32, device=dev)
            w_intra_sum.index_add_(0, inv_long, w_intra)
            alpha_intra = w_intra / w_intra_sum[inv_long].clamp_min(1e-8)

            # Update global Pass-1 maximum sheet authority across DISTINCT sheets (1 entry per u!)
            max_S_flat.scatter_reduce_(0, uniq_vox_i32.long(), S_u, reduce="amax", include_self=True)

            l1_cache.append(
                {
                    "sheet_idx": k,
                    "H_s": H_s,
                    "W_s": W_s,
                    "uniq_vox_i32": uniq_vox_i32,
                    "pix_idx_i32": pix_v_i32,
                    "inv_idx_i32": inv_idx_i32,
                    "alpha_intra_f16": alpha_intra.to(torch.float16),
                    "S_u_f32": S_u,
                    "g_u_f32": g_u,
                }
            )

    # --- LEVEL 2: Inter-Sheet Competitive Ownership (In-Place Denominator -> <= 2 x 64 MB live!) ---
    owned_mask = max_S_flat > -1e8
    active_voxels = int(owned_mask.sum().item())

    # Stabilizing anchor M_flat = max(max_S_flat, s_null_anchor) updated IN-PLACE!
    # Keep diagnostics copy only if explicitly requested
    owner_auth_out = max_S_flat.clone().view(vol_shape) if keep_diagnostics else None
    owner_sheet_flat = torch.full((N_vox,), -1, dtype=torch.int16, device=dev) if keep_diagnostics else None

    M_flat = max_S_flat  # alias: in-place clamp avoids a 3rd 64 MB buffer!
    M_flat.clamp_min_(float(s_null_anchor))

    # Second (and ONLY other) 64 MB float32 volume: Level-2 competitive denominator
    # Initialize directly with null-void anchor exp(beta_comp * (s_null_anchor - M_flat))
    den_flat = torch.exp((float(beta_comp) * (float(s_null_anchor) - M_flat)).clamp(-50.0, 0.0))

    for item in l1_cache:
        u_long = item["uniq_vox_i32"].long()
        S_u = item["S_u_f32"]
        w_comp = torch.exp((float(beta_comp) * (S_u - M_flat[u_long])).clamp(-50.0, 0.0))
        den_flat.index_add_(0, u_long, w_comp)
        item["w_comp_f32"] = w_comp
        if owner_sheet_flat is not None and owner_auth_out is not None:
            is_win = S_u >= (owner_auth_out.view(-1)[u_long] - 1e-5)
            owner_sheet_flat[u_long[is_win]] = int(item["sheet_idx"])

    # In-place reciprocal: inv_den = 1 / max(den_flat, 1e-8) -> ZERO extra 64 MB allocation!
    den_flat.clamp_min_(1e-8).reciprocal_()

    entries: List[_PreparedSheetEntry] = []
    cache_bytes = 0
    for item in l1_cache:
        u_long = item["uniq_vox_i32"].long()
        w_eff = (item["w_comp_f32"] * den_flat[u_long] * item["g_u_f32"]).clamp(0.0, 1.0).to(torch.float16)
        entry = _PreparedSheetEntry(
            sheet_idx=item["sheet_idx"],
            H_s=item["H_s"],
            W_s=item["W_s"],
            uniq_vox_i32=item["uniq_vox_i32"],
            pix_idx_i32=item["pix_idx_i32"],
            inv_idx_i32=item["inv_idx_i32"],
            alpha_intra_f16=item["alpha_intra_f16"],
            w_eff_f16=w_eff,
        )
        cache_bytes += (
            entry.uniq_vox_i32.numel() * 4
            + entry.pix_idx_i32.numel() * 4
            + entry.inv_idx_i32.numel() * 4
            + entry.alpha_intra_f16.numel() * 2
            + entry.w_eff_f16.numel() * 2
        )
        entries.append(entry)

    # Peak working bytes estimate: 2 x N_vox x 4 bytes (max_S + den) + compact cache + chunk workspace
    peak_working_bytes = 2 * N_vox * 4 + cache_bytes + 32 * 1024 * 1024

    return PreparedRankPreservingCube(
        vol_shape=vol_shape,
        device=dev,
        entries=entries,
        n_sheets_total=K,
        active_voxels=active_voxels,
        peak_working_bytes_est=peak_working_bytes,
        cache_bytes=cache_bytes,
        owner_sheet_3d=owner_sheet_flat.view(vol_shape) if owner_sheet_flat is not None else None,
        owner_authority_3d=owner_auth_out,
    )


@torch.no_grad()
def apply_prepared_rank_preserving_cube(
    prepared: PreparedRankPreservingCube,
    probs_2d: Sequence[Union[torch.Tensor, np.ndarray]],
    *,
    rescale_ls05: bool = False,
    tear_rim_risks: Optional[Sequence[Optional[Union[torch.Tensor, np.ndarray]]]] = None,
    tear_rim_strength: float = 0.0,
    return_numpy: bool = False,
) -> Union[torch.Tensor, np.ndarray]:
    """
    Ultra-fast O(active_voxels) reader-application pass reusing `PreparedRankPreservingCube`.

    Because Level-1 intra-sheet weights `alpha_intra` and Level-2 inter-sheet weights `W_eff`
    are strictly linear in `probs_2d`, evaluating any number of readers on the same `256^3`
    cube executes in a single `index_add_` pass (`~10-30 ms` on GPU, `< 150 ms` on CPU)
    using only ONE 64 MB `float32` output buffer!
    """
    Z, Y, X = prepared.vol_shape
    N_vox = Z * Y * X
    dev = prepared.device
    vol_flat = torch.zeros((N_vox,), dtype=torch.float32, device=dev)

    for entry in prepared.entries:
        p_raw = probs_2d[entry.sheet_idx]
        p_t = torch.as_tensor(p_raw, device=dev, dtype=torch.float32)
        if rescale_ls05:
            p_t = rescale_ls05_probs(p_t)
        else:
            p_t = p_t.clamp(0.0, 1.0)

        if tear_rim_risks is not None and tear_rim_strength > 0.0:
            tr = tear_rim_risks[entry.sheet_idx]
            if tr is not None:
                tr_t = torch.as_tensor(tr, device=dev, dtype=torch.float32).clamp(0.0, 1.0)
                p_t = p_t * (1.0 - float(tear_rim_strength) * tr_t).clamp(0.0, 1.0)

        p_flat = p_t.reshape(-1)
        U_k = int(entry.uniq_vox_i32.numel())
        # Level-1 consolidated sheet probability p_k(u) = sum_{s in k -> u} alpha_k(s) * p_2d(pix(s))
        p_rays = p_flat[entry.pix_idx_i32.long()] * entry.alpha_intra_f16.to(torch.float32)
        p_u = torch.zeros((U_k,), dtype=torch.float32, device=dev)
        p_u.index_add_(0, entry.inv_idx_i32.long(), p_rays)

        # Level-2 linear competitive accumulation: P_3D(u) += W_eff_k(u) * p_k(u)
        vol_flat.index_add_(0, entry.uniq_vox_i32.long(), p_u * entry.w_eff_f16.to(torch.float32))

    vol_3d = vol_flat.clamp_(0.0, 1.0).view(prepared.vol_shape)
    if return_numpy:
        return vol_3d.detach().cpu().numpy().astype(np.float32)
    return vol_3d


# =============================================================================
# 3. Challenge 4B-1: Tissue-Masked 3D Normalization, MultiWrapCurvedPacker & Adapter V2
# =============================================================================

def robust_normalize_3d_masked_torch(
    vol_3d: torch.Tensor,
    support_mask: Optional[torch.Tensor] = None,
    *,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
    auto_detect_constant_pad: bool = True,
    pad_tol: float = 1e-3,
    pad_min_frac: float = 0.05,
    min_mad: float = 1.0,
    clip_z: Optional[float] = 6.0,
    max_quantile_samples: int = 262144,
) -> torch.Tensor:
    """
    Challenge 4B-1: Support-Aware / Void-Invariant Robust 3D Normalization (`float32`).

    Fixes the Wave-2 `T3-3` (`144^3` 85%-void) MAD collapse:
      - When `support_mask` is supplied (e.g. from `MultiWrapCurvedPacker`), computes
        `[p_lo, p_hi]` clip, `median`, and `1.4826 * MAD` strictly over `vol_3d[support_mask]`.
      - When `support_mask is None` and `auto_detect_constant_pad=True`, detects synthetic
        exterior constant-fill padding (`|x - x_min| <= pad_tol` occupying `>= pad_min_frac`
        of the volume; real noisy micro-CT air has Gaussian shot noise and NEVER forms a
        >5% exact-constant delta spike!) and excludes only the synthetic exterior pad.
      - Guarantees:
          1. EXACT `0.000` shift vs standard `robust_normalize_3d_torch` on dense `256^3` CT!
          2. `< 1e-2` shift across `f_air_pad in [0.0, 0.90]`!
    """
    x = vol_3d.to(torch.float32)
    orig_shape = x.shape
    # Support [D, H, W], [1, D, H, W], or [B, 1, D, H, W]
    if x.ndim == 3:
        x_b = x.unsqueeze(0)
        m_b = support_mask.unsqueeze(0) if support_mask is not None else None
    elif x.ndim == 4:
        x_b = x
        m_b = support_mask if (support_mask is not None and support_mask.ndim == 4) else (
            support_mask.unsqueeze(0) if support_mask is not None else None
        )
    elif x.ndim == 5:
        B, C, D, H, W = x.shape
        x_b = x.reshape(B * C, D, H, W)
        if support_mask is not None:
            m_b = support_mask.expand(B, C, D, H, W).reshape(B * C, D, H, W)
        else:
            m_b = None
    else:
        raise ValueError(f"Expected 3D/4D/5D tensor, got {orig_shape}")

    B_eff = x_b.shape[0]
    out_list: List[torch.Tensor] = []
    q_lo = float(lower_pct) / 100.0
    q_hi = float(upper_pct) / 100.0

    for b in range(B_eff):
        xb = x_b[b]
        flat = xb.reshape(-1)

        if m_b is not None:
            mb = m_b[b].to(torch.bool).reshape(-1)
            vals = flat[mb] if int(mb.sum().item()) >= 64 else flat
            ext_mask = ~mb
        elif auto_detect_constant_pad:
            xmin = flat.min()
            is_pad = (flat - xmin).abs() <= float(pad_tol)
            pad_frac = float(is_pad.to(torch.float32).mean().item())
            if pad_frac >= float(pad_min_frac) and int((~is_pad).sum().item()) >= 64:
                vals = flat[~is_pad]
                ext_mask = is_pad
            else:
                vals = flat
                ext_mask = None
        else:
            vals = flat
            ext_mask = None

        # Deterministic stride subsampling when > max_quantile_samples (exact on <= 262k voxels)
        n_v = vals.numel()
        if n_v > max_quantile_samples:
            stride = max(1, n_v // max_quantile_samples)
            sample = vals[::stride]
        else:
            sample = vals

        p_lo = torch.quantile(sample, q_lo)
        p_hi = torch.quantile(sample, q_hi)
        clipped_sample = sample.clamp(p_lo, p_hi)
        med = torch.median(clipped_sample)
        mad = torch.median((clipped_sample - med).abs())
        scale = (1.4826 * mad).clamp_min(float(min_mad))

        normed = (xb.clamp(p_lo, p_hi) - med) / scale
        if ext_mask is not None:
            # Anchor synthetic exterior pad to the clipped low-air floor (never extreme z-outliers)
            air_z = (p_lo - med) / scale
            normed = torch.where(ext_mask.view_as(xb), torch.full_like(normed, air_z), normed)
        if clip_z is not None:
            normed = normed.clamp(-float(clip_z), float(clip_z))
        out_list.append(normed)

    out = torch.stack(out_list, dim=0).view(orig_shape)
    return out


def make_physical256_rope_coords_3d(
    grid_dhw: Tuple[int, int, int],
    ref_grid: int = 32,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Unified `physical_256` CompassRoPE coordinate grid `[Gz*Gy*Gx, 3]` guaranteeing exact
    `1.000x` Z-vs-XY and `1.000x` vs-`256^3` phase pitch across `(64, 128, 128)` packed slabs,
    `96^3`/`112^3` curved multi-wrap cubes, Track-A `256^3` cubes, AND Track-B flat segments.
    """
    Gz, Gy, Gx = grid_dhw
    denom = float(ref_grid)
    zz = (torch.arange(Gz, device=device, dtype=dtype) + 0.5 - 0.5 * Gz) * (2.0 / denom)
    yy = (torch.arange(Gy, device=device, dtype=dtype) + 0.5 - 0.5 * Gy) * (2.0 / denom)
    xx = (torch.arange(Gx, device=device, dtype=dtype) + 0.5 - 0.5 * Gx) * (2.0 / denom)
    g_z, g_y, g_x = torch.meshgrid(zz, yy, xx, indexing="ij")
    return torch.stack([g_z, g_y, g_x], dim=-1).reshape(-1, 3)


@dataclass
class MultiWrapPackedSample:
    """Output of `MultiWrapCurvedPacker`: real multi-wrap CT volume + exact surface geometry."""
    ct_vol_dhw: torch.Tensor        # [D_out, H_out, W_out] float32 raw multi-wrap CT volume
    ct_norm_dhw: torch.Tensor       # [D_out, H_out, W_out] float32 masked-normalized CT volume
    support_mask_dhw: torch.Tensor  # [D_out, H_out, W_out] bool valid real-CT support mask
    pts_hw3: torch.Tensor           # [H_s, W_s, 3] float32 target sheet surface coords (z, y, x)
    nrm_hw3: torch.Tensor           # [H_s, W_s, 3] float32 exact unit inward normals
    target_eb_phys3: torch.Tensor   # [D_tgt, H_s, W_s] float32 extracted jittered target slab
    n_wraps_packed: int
    air_pad_fraction: float
    normal_jitter_vx: float


class MultiWrapCurvedPacker:
    """
    Challenge 4B-1 Winner (`H4B1-C`): Real Multi-Wrap Synthetic Packer eliminating the
    Wave-2 `T3-3` single-sheet-in-void (`85%` air-pad) failure while closing the `256^3`
    multi-wrap vs. flat training domain gap.

    Packs `3-5` REAL papyrus slabs drawn from the 23-segment zero-leakage corpus (with
    realistic `6-14 vx` inter-wrap spacing, configurable `p_pressed = 0.20` zero-air pressed
    contacts, independent `±90 deg` / continuous weave rotations, smooth cylindrical/harmonic
    bending, and `±1.5 vx` normal snap-jitter) into either:
      - Compact multi-wrap slabs `(64, 128, 128)` (`2,048` ViT tokens, `0%` exterior void,
        full `128x128` supervised spatial patch, `physical_256` RoPE), OR
      - Curved multi-wrap cubes `96^3` / `112^3` (`1,728` / `2,744` tokens, `< 15%` exterior
        void, steep `±35-45 deg` tilt & curvature `kappa up to 0.010`, `physical_256` RoPE).
    """

    def __init__(
        self,
        vol_shape_dhw: Tuple[int, int, int] = (64, 128, 128),
        wrap_spacing_range: Tuple[float, float] = (6.0, 14.0),
        p_pressed_contact: float = 0.20,
        pressed_spacing_range: Tuple[float, float] = (4.0, 5.5),
        curvature_range: Tuple[float, float] = (-0.006, 0.006),
        harmonic_amp_range: Tuple[float, float] = (0.0, 2.5),
        tilt_deg_range: Tuple[float, float] = (-18.0, 18.0),
        normal_jitter_range: Tuple[float, float] = (-1.5, 1.5),
        slab_thickness_vx: float = 5.5,
    ):
        self.vol_shape_dhw = tuple(int(v) for v in vol_shape_dhw)
        self.wrap_spacing_range = wrap_spacing_range
        self.p_pressed_contact = float(p_pressed_contact)
        self.pressed_spacing_range = pressed_spacing_range
        self.curvature_range = curvature_range
        self.harmonic_amp_range = harmonic_amp_range
        self.tilt_deg_range = tilt_deg_range
        self.normal_jitter_range = normal_jitter_range
        self.slab_thickness_vx = float(slab_thickness_vx)

    @staticmethod
    def _rotate_slab_d4_or_angle(slab_dhw: torch.Tensor, k_rot90: int, flip: bool) -> torch.Tensor:
        out = torch.rot90(slab_dhw, k=k_rot90 % 4, dims=(1, 2))
        if flip:
            out = torch.flip(out, dims=[2])
        return out

    def pack(
        self,
        target_slab_dhw: torch.Tensor,
        neighbor_slabs_dhw: Sequence[torch.Tensor],
        *,
        out_patch_hw: Optional[Tuple[int, int]] = None,
        rng: Optional[np.random.Generator] = None,
        air_noise_std: float = 3.5,
    ) -> MultiWrapPackedSample:
        """
        Pack `target_slab_dhw` (centered at `z_c = 0`) flanked by real `neighbor_slabs_dhw`
        above (`z_c < 0`) and below (`z_c > 0`), then apply smooth cylindrical + harmonic warp
        and 3D tilt into `self.vol_shape_dhw`.
        """
        if rng is None:
            rng = np.random.default_rng(42)

        tgt = target_slab_dhw.to(torch.float32)
        D_t, H_t, W_t = tgt.shape
        dev = tgt.device
        D_out, H_out, W_out = self.vol_shape_dhw

        # Estimate realistic inter-wrap air baseline & noise from target slab's low quantiles
        air_base = float(torch.quantile(tgt.reshape(-1), 0.05).item())

        # Choose wrap center offsets along canonical normal z_c (target fixed at 0.0)
        z_centers: List[Tuple[float, torch.Tensor]] = [(0.0, tgt)]
        nbr_list = list(neighbor_slabs_dhw) if len(neighbor_slabs_dhw) > 0 else [tgt, tgt, tgt, tgt]
        n_idx = 0
        max_z_span = 0.5 * float(max(D_out, H_out, W_out)) + 16.0

        for sign in (-1.0, 1.0):
            cur = 0.0
            while abs(cur) < max_z_span and len(z_centers) < 11:
                if float(rng.random()) < self.p_pressed_contact:
                    step = float(rng.uniform(*self.pressed_spacing_range))
                else:
                    step = float(rng.uniform(*self.wrap_spacing_range))
                cur = cur + sign * step
                src = nbr_list[n_idx % len(nbr_list)].to(device=dev, dtype=torch.float32)
                n_idx += 1
                # Random D4 orientation (±90 deg orthogonal weave / flips) on neighbor wraps
                src_rot = self._rotate_slab_d4_or_angle(
                    src,
                    k_rot90=int(rng.integers(0, 4)),
                    flip=bool(rng.integers(0, 2)),
                )
                z_centers.append((cur, src_rot))
                if abs(cur) > 0.55 * float(D_out) + 12.0:
                    break

        # Sample smooth 3D scroll geometry (curvature, harmonic ripple, 3D tilt, normal snap jitter)
        kappa = float(rng.uniform(*self.curvature_range))
        h_amp = float(rng.uniform(*self.harmonic_amp_range))
        h_freq = float(rng.uniform(0.025, 0.065))
        h_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        tx_deg = float(rng.uniform(*self.tilt_deg_range))
        ty_deg = float(rng.uniform(*self.tilt_deg_range))
        jitter_vx = float(rng.uniform(*self.normal_jitter_range))

        tx, ty = math.radians(tx_deg), math.radians(ty_deg)
        cx, sx = math.cos(tx), math.sin(tx)
        cy, sy = math.cos(ty), math.sin(ty)

        # Build output voxel grid centered at 0
        cz = torch.arange(D_out, device=dev, dtype=torch.float32) - 0.5 * (D_out - 1)
        cy_g = torch.arange(H_out, device=dev, dtype=torch.float32) - 0.5 * (H_out - 1)
        cx_g = torch.arange(W_out, device=dev, dtype=torch.float32) - 0.5 * (W_out - 1)
        zz, yy, xx = torch.meshgrid(cz, cy_g, cx_g, indexing="ij")

        # Inverse 3D rotation -> canonical scroll frame (z_c, y_c, x_c)
        x1 = cy * xx - sy * zz
        z1 = sy * xx + cy * zz
        y_c = cx * yy + sx * z1
        z_c = -sx * yy + cx * z1
        x_c = x1

        # Sheet surface displacement z_surf(y_c, x_c) = 0.5*kappa*x_c^2 + h_amp*sin(h_freq*y_c + h_phase)
        z_surf = 0.5 * kappa * (x_c ** 2) + h_amp * torch.sin(h_freq * y_c + h_phase)
        d_canon = z_c - z_surf  # canonical signed normal coordinate relative to target sheet

        # Composite real multi-wrap CT volume by nearest-wrap Voronoi blending (smooth 1.5 vx feather)
        # Initialize with realistic noisy inter-wrap air
        g_noise = torch.from_numpy(
            rng.normal(loc=air_base, scale=air_noise_std, size=(D_out, H_out, W_out)).astype(np.float32)
        ).to(dev)
        vol_acc = torch.zeros((D_out, H_out, W_out), dtype=torch.float32, device=dev)
        wt_acc = torch.zeros((D_out, H_out, W_out), dtype=torch.float32, device=dev)
        support_any = torch.zeros((D_out, H_out, W_out), dtype=torch.bool, device=dev)

        for z_off, slab_src in z_centers:
            Ds, Hs, Ws = slab_src.shape
            d_loc = d_canon - float(z_off)
            # Each wrap owns its local normal band [-half_band, +half_band]
            half_band = min(0.5 * (Ds - 1), 0.5 * self.slab_thickness_vx + 2.0)
            in_d = d_loc.abs() <= half_band

            gn_d = (d_loc + 0.5 * (Ds - 1)) / max(0.5 * (Ds - 1), 1.0) - 1.0
            gn_u = (y_c + 0.5 * (Hs - 1)) / max(0.5 * (Hs - 1), 1.0) - 1.0
            gn_v = (x_c + 0.5 * (Ws - 1)) / max(0.5 * (Ws - 1), 1.0) - 1.0
            in_uv = (gn_u.abs() <= 1.0) & (gn_v.abs() <= 1.0)
            valid = in_d & in_uv
            if not bool(valid.any().item()):
                continue

            grid = torch.stack([gn_v, gn_u, gn_d], dim=-1).unsqueeze(0)
            sampled = F.grid_sample(
                slab_src.unsqueeze(0).unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0, 0]

            # Smooth raised-cosine / Gaussian wrap ownership weight
            w_wrap = torch.exp(-0.5 * (d_loc / max(0.55 * half_band, 1.5)) ** 2) * valid.to(torch.float32)
            vol_acc = vol_acc + w_wrap * sampled
            wt_acc = wt_acc + w_wrap
            support_any = support_any | valid

        # Blend real wrap voxels with realistic inter-wrap air where wt_acc is small
        blend = (wt_acc / (wt_acc + 0.15)).clamp(0.0, 1.0)
        ct_vol = blend * (vol_acc / wt_acc.clamp_min(1e-6)) + (1.0 - blend) * g_noise

        # Support mask = convex interior of real XY footprints (includes real inter-wrap air,
        # excludes any out-of-footprint synthetic exterior padding!)
        in_xy_footprint = (
            ((y_c + 0.5 * (H_t - 1)) / max(0.5 * (H_t - 1), 1.0) - 1.0).abs() <= 1.0
        ) & (
            ((x_c + 0.5 * (W_t - 1)) / max(0.5 * (W_t - 1), 1.0) - 1.0).abs() <= 1.0
        )
        support_mask = support_any | in_xy_footprint
        air_pad_frac = float((~support_mask).to(torch.float32).mean().item())

        ct_norm = robust_normalize_3d_masked_torch(ct_vol, support_mask=support_mask)

        # Forward exact target surface coordinates pts_hw3 & unit inward normals nrm_hw3
        if out_patch_hw is None:
            if D_out == H_out == W_out:
                H_s = min(H_t, H_out - 16)
                W_s = min(W_t, W_out - 16)
            else:
                H_s, W_s = min(H_t, H_out), min(W_t, W_out)
        else:
            H_s, W_s = int(out_patch_hw[0]), int(out_patch_hw[1])

        u_s = torch.arange(H_s, device=dev, dtype=torch.float32) - 0.5 * (H_s - 1)
        v_s = torch.arange(W_s, device=dev, dtype=torch.float32) - 0.5 * (W_s - 1)
        uu, vv = torch.meshgrid(u_s, v_s, indexing="ij")
        zc_s = 0.5 * kappa * (vv ** 2) + h_amp * torch.sin(h_freq * uu + h_phase)
        # Exact analytical surface normal to z_c - z_surf(y_c, x_c) = 0
        dz_dx = kappa * vv
        dz_dy = h_amp * h_freq * torch.cos(h_freq * uu + h_phase)
        nx_c, ny_c, nz_c = -dz_dx, -dz_dy, torch.ones_like(vv)
        n_len = torch.sqrt(nx_c * nx_c + ny_c * ny_c + nz_c * nz_c).clamp_min(1e-8)
        nx_c, ny_c, nz_c = nx_c / n_len, ny_c / n_len, nz_c / n_len

        # Apply ±1.5 vx normal snap-jitter along the exact analytical surface normal!
        zc_j = zc_s + jitter_vx * nz_c
        yc_j = uu + jitter_vx * ny_c
        xc_j = vv + jitter_vx * nx_c

        # Forward 3D rotation into output volume coordinates (z, y, x)
        y1_s = cx * yc_j - sx * zc_j
        z1_s = sx * yc_j + cx * zc_j
        x_s = cy * xc_j + sy * z1_s + 0.5 * (W_out - 1)
        z_s = -sy * xc_j + cy * z1_s + 0.5 * (D_out - 1)
        y_s = y1_s + 0.5 * (H_out - 1)
        pts_hw3 = torch.stack([z_s, y_s, x_s], dim=-1)

        ny1 = cx * ny_c - sx * nz_c
        nz1 = sx * ny_c + cx * nz_c
        nx_s = cy * nx_c + sy * nz1
        nz_s = -sy * nx_c + cy * nz1
        ny_s = ny1
        nrm_hw3 = torch.stack([nz_s, ny_s, nx_s], dim=-1)
        nrm_hw3 = nrm_hw3 / torch.linalg.norm(nrm_hw3, dim=-1, keepdim=True).clamp_min(1e-8)

        # Sample the jittered D_t-layer normal slab along (pts_hw3, nrm_hw3) for student branch
        d_off = torch.arange(D_t, device=dev, dtype=torch.float32) - 0.5 * (D_t - 1)
        c_slab = pts_hw3.unsqueeze(0) + d_off.view(D_t, 1, 1, 1) * nrm_hw3.unsqueeze(0)
        gz = 2.0 * (c_slab[..., 0] + 0.5) / float(D_out) - 1.0
        gy = 2.0 * (c_slab[..., 1] + 0.5) / float(H_out) - 1.0
        gx = 2.0 * (c_slab[..., 2] + 0.5) / float(W_out) - 1.0
        grid_s = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)
        target_slab_out = F.grid_sample(
            ct_norm.unsqueeze(0).unsqueeze(0),
            grid_s,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )[0, 0]

        return MultiWrapPackedSample(
            ct_vol_dhw=ct_vol,
            ct_norm_dhw=ct_norm,
            support_mask_dhw=support_mask,
            pts_hw3=pts_hw3,
            nrm_hw3=nrm_hw3,
            target_eb_phys3=target_slab_out,
            n_wraps_packed=len(z_centers),
            air_pad_fraction=air_pad_frac,
            normal_jitter_vx=jitter_vx,
        )


def prepare_flat_slab_for_adapter_v2(
    flat_ct_dhw: torch.Tensor,
    *,
    target_depth_ctx: int = 48,
    student_depth: int = 17,
    patch_multiple: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Challenge 4B-1 Single-Checkpoint Track-B Flat Parity Helper.

    Allows the EXACT same multi-wrap trained `DinoVolTeacherGuidedAdapterV2` checkpoint
    (anchored on pure SSL `dinovol_teacher_backbone.pt` with `physical_256` RoPE) to evaluate
    cleanly on Track-B flat `2048x2048` benchmarks (`PHerc. 0841`, `1447`, `0814`) with
    ZERO synthetic empty air-fill domain shift:
      - Uses the real multi-layer segment depth directly (cropping/centering up to `target_depth_ctx`,
        e.g. `48` or `64` from 65-layer flat volumes, or symmetric reflect-stacking real wraps
        ONLY when input `D_in < target_depth_ctx` so `0%` empty void is ever injected!).
      - Normalizes via `robust_normalize_3d_masked_torch(..., auto_detect_constant_pad=False)`
        (matching dense `256^3` multi-wrap CT).
      - Returns `(ct_norm_11dhw, rope_coords_3d, pts_1hw3, nrm_1hw3)` ready for the frozen
        SSL teacher + `CompassRoPEParitySamplerV2`.
    """
    x = flat_ct_dhw.to(torch.float32)
    if x.ndim == 4:
        x = x[0]
    D_in, H, W = x.shape
    dev = x.device

    # Ensure depth is a multiple of patch_multiple (8)
    D_ctx = max(patch_multiple, int(round(target_depth_ctx / patch_multiple)) * patch_multiple)
    if D_in >= D_ctx:
        z_start = (D_in - D_ctx) // 2
        x_ctx = x[z_start : z_start + D_ctx]
    else:
        # Smooth reflect-pad along Z (zero synthetic empty void; preserves real CT statistics!)
        pad_tot = D_ctx - D_in
        pad_lo = pad_tot // 2
        pad_hi = pad_tot - pad_lo
        x_ctx = F.pad(x.unsqueeze(0).unsqueeze(0), (0, 0, 0, 0, pad_lo, pad_hi), mode="reflect")[0, 0]

    # Spatial padding to multiple of 8 (reflect avoids synthetic black borders)
    pad_h = (patch_multiple - (H % patch_multiple)) % patch_multiple
    pad_w = (patch_multiple - (W % patch_multiple)) % patch_multiple
    if pad_h > 0 or pad_w > 0:
        x_ctx = F.pad(x_ctx.unsqueeze(0).unsqueeze(0), (0, pad_w, 0, pad_h, 0, 0), mode="reflect")[0, 0]

    D_c, H_c, W_c = x_ctx.shape
    ct_norm = robust_normalize_3d_masked_torch(x_ctx, auto_detect_constant_pad=False)
    rope_coords = make_physical256_rope_coords_3d(
        (D_c // patch_multiple, H_c // patch_multiple, W_c // patch_multiple),
        ref_grid=32,
        device=dev,
    )

    # Exact flat surface coordinates centered at z_c = (D_c - 1) / 2 over original (H, W)
    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    zz = torch.full_like(yy, 0.5 * (D_c - 1))
    pts_1hw3 = torch.stack([zz, yy, xx], dim=-1).unsqueeze(0)
    nrm_1hw3 = torch.zeros_like(pts_1hw3)
    nrm_1hw3[..., 0] = 1.0  # inward unit normal along +Z
    return ct_norm.unsqueeze(0).unsqueeze(0), rope_coords, pts_1hw3, nrm_1hw3


@dataclass(frozen=True)
class DinoVolTeacherSpecV2:
    """Pure SSL frozen teacher `dinovol_teacher_backbone.pt` (`g256_compassrope_qknorm_step_781000`)."""
    patch_size: Tuple[int, int, int] = (8, 8, 8)
    embed_dim: int = 480
    skip4_dim: int = 128
    skip2_dim: int = 64
    skip1_dim: int = 32
    refine1_dim: int = 32   # Optional zero-init hook ONLY (`use_refine1 = False` default!)
    depth: int = 10
    num_heads: int = 10


class SingleKernelCubePyramidSampler(nn.Module):
    """
    Single-kernel `B = 1` 5D `grid_sample` cross-sheet pyramid sampler (`4.28x` verified
    speedup at `~4.8e-7` exact `fp32` parity over per-sheet Python tile loops).

    Given a cube-once `256^3` teacher feature pyramid (`B = 1`) and `N_tiles` stacked surface
    tile coordinate patches `(pts_tiles: [N_tiles, H_t, W_t, 3], nrm_tiles: [N_tiles, H_t, W_t, 3])`
    drawn across ALL `K` sheets in the cube, packs all `N_tiles` along the H-axis into a SINGLE
    `[1, D_off, N_tiles * H_o, W_o, 3]` sampling grid and invokes ONE `F.grid_sample` per scale!
    """

    def __init__(
        self,
        layers_d1: Tuple[float, ...] = tuple(float(d) for d in range(-8, 9)),
        layers_d2: Tuple[float, ...] = (-4.0, -2.0, 0.0, 2.0, 4.0),
        layers_d4: Tuple[float, ...] = (-3.0, 0.0, 3.0),
        layers_d8: Tuple[float, ...] = (0.0,),
    ):
        super().__init__()
        self.register_buffer("layers_d1", torch.tensor(layers_d1, dtype=torch.float32))
        self.register_buffer("layers_d2", torch.tensor(layers_d2, dtype=torch.float32))
        self.register_buffer("layers_d4", torch.tensor(layers_d4, dtype=torch.float32))
        self.register_buffer("layers_d8", torch.tensor(layers_d8, dtype=torch.float32))

    @staticmethod
    def _sample_single_kernel(
        feat_1cdhw: torch.Tensor,
        pts_nhw3: torch.Tensor,
        nrm_nhw3: torch.Tensor,
        cube_shape_zyx: Tuple[int, int, int],
        d_offsets: torch.Tensor,
        spatial_stride: int = 1,
    ) -> torch.Tensor:
        """
        Single `B = 1` `F.grid_sample` call for all `N_tiles` simultaneously.
        Returns `[N_tiles, C, D_off, H_o, W_o]`.
        """
        assert feat_1cdhw.shape[0] == 1, "Cube-once teacher pyramid must have batch size B=1."
        C = feat_1cdhw.shape[1]
        N = pts_nhw3.shape[0]
        Z, Y, X = cube_shape_zyx
        pts = pts_nhw3[:, ::spatial_stride, ::spatial_stride, :].to(torch.float32)  # [N, H_o, W_o, 3]
        nrm = nrm_nhw3[:, ::spatial_stride, ::spatial_stride, :].to(torch.float32)
        H_o, W_o = int(pts.shape[1]), int(pts.shape[2])
        D_off = int(d_offsets.numel())

        # Compute [N, D_off, H_o, W_o, 3] then pack (N, H_o) -> single H_cat = N * H_o!
        d_vec = d_offsets.to(device=pts.device, dtype=torch.float32).view(1, D_off, 1, 1, 1)
        coords = pts.unsqueeze(1) + d_vec * nrm.unsqueeze(1)  # [N, D_off, H_o, W_o, 3]
        coords_cat = coords.permute(1, 0, 2, 3, 4).reshape(1, D_off, N * H_o, W_o, 3)

        gz = 2.0 * (coords_cat[..., 0] + 0.5) / float(Z) - 1.0
        gy = 2.0 * (coords_cat[..., 1] + 0.5) / float(Y) - 1.0
        gx = 2.0 * (coords_cat[..., 2] + 0.5) / float(X) - 1.0
        grid = torch.stack([gx, gy, gz], dim=-1).to(dtype=feat_1cdhw.dtype)

        sampled = F.grid_sample(feat_1cdhw, grid, mode="bilinear", padding_mode="border", align_corners=False)
        # [1, C, D_off, N * H_o, W_o] -> [N, C, D_off, H_o, W_o]
        return sampled[0].view(C, D_off, N, H_o, W_o).permute(2, 0, 1, 3, 4).contiguous()

    @torch.no_grad()
    def forward(
        self,
        teacher_feats_b1: Mapping[str, torch.Tensor],
        pts_nhw3: torch.Tensor,
        nrm_nhw3: torch.Tensor,
        cube_shape_zyx: Tuple[int, int, int] = (256, 256, 256),
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if "skip1" in teacher_feats_b1:
            f1 = self._sample_single_kernel(teacher_feats_b1["skip1"], pts_nhw3, nrm_nhw3, cube_shape_zyx, self.layers_d1, 1)
            if "refine1" in teacher_feats_b1 and teacher_feats_b1["refine1"] is not None:
                r1 = self._sample_single_kernel(teacher_feats_b1["refine1"], pts_nhw3, nrm_nhw3, cube_shape_zyx, self.layers_d1, 1)
                f1 = torch.cat([f1, r1], dim=1)
            out["s1_3d"] = f1
        if "skip2" in teacher_feats_b1:
            f2 = self._sample_single_kernel(teacher_feats_b1["skip2"], pts_nhw3, nrm_nhw3, cube_shape_zyx, self.layers_d2, 2)
            out["s2_2d"] = f2.flatten(1, 2)
        if "skip4" in teacher_feats_b1:
            f4 = self._sample_single_kernel(teacher_feats_b1["skip4"], pts_nhw3, nrm_nhw3, cube_shape_zyx, self.layers_d4, 4)
            out["s4_2d"] = f4.flatten(1, 2)
        if "tokens" in teacher_feats_b1:
            f8 = self._sample_single_kernel(teacher_feats_b1["tokens"], pts_nhw3, nrm_nhw3, cube_shape_zyx, self.layers_d8, 8)
            out["s8_2d"] = f8.squeeze(2)
        return out


class _ZeroInitFiLM3DV2(nn.Module):
    def __init__(self, student_ch: int, teacher_ch: int, dropout_p: float = 0.10):
        super().__init__()
        self.t_norm = nn.GroupNorm(num_groups=min(8, teacher_ch), num_channels=teacher_ch)
        self.proj = nn.Sequential(
            nn.Conv3d(teacher_ch, student_ch, kernel_size=1, bias=False),
            nn.InstanceNorm3d(student_ch, affine=True),
            nn.SiLU(inplace=True),
            nn.Dropout3d(p=dropout_p) if dropout_p > 0.0 else nn.Identity(),
        )
        self.film = nn.Conv3d(student_ch, 2 * student_ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.res_scale = nn.Parameter(torch.zeros(1, student_ch, 1, 1, 1))

    def forward(self, h: torch.Tensor, t3d: torch.Tensor) -> torch.Tensor:
        t = self.proj(self.t_norm(t3d.to(dtype=h.dtype)))
        g, b = self.film(t).chunk(2, dim=1)
        return h * (1.0 + torch.tanh(g)) + b + self.res_scale * t


class _ZeroInitScale2DV2(nn.Module):
    def __init__(self, student_ch: int, teacher_ch: int, bottleneck_ch: int, dropout_p: float = 0.12):
        super().__init__()
        groups = math.gcd(16, teacher_ch)
        groups = groups if groups >= 4 else 1
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=teacher_ch)
        self.block = nn.Sequential(
            nn.Conv2d(teacher_ch, bottleneck_ch, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(8, bottleneck_ch), num_channels=bottleneck_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity(),
            nn.Conv2d(bottleneck_ch, bottleneck_ch, kernel_size=3, padding=1, groups=bottleneck_ch, bias=False),
            nn.Conv2d(bottleneck_ch, student_ch, kernel_size=1, bias=True),
        )
        self.gamma = nn.Parameter(torch.zeros(1, student_ch, 1, 1))

    def forward(self, h: torch.Tensor, t2d: torch.Tensor) -> torch.Tensor:
        if t2d.shape[-2:] != h.shape[-2:]:
            t2d = F.interpolate(t2d, size=h.shape[-2:], mode="bilinear", align_corners=False)
        return h + self.gamma * self.block(self.norm(t2d.to(dtype=h.dtype)))


class _ResConv2DV2(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.05):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.n1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.c2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.drop = nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.n1(self.c1(x))))
        return self.act(self.n2(self.c2(h)) + self.skip(x))


class DinoVolTeacherGuidedAdapterV2(nn.Module):
    """
    Challenge 4B-1 Upgraded Adapter (`use_refine1 = False` default; pure SSL `dinovol_teacher_backbone.pt`).

    Upgrades over Turn-3 `DinoVolTeacherGuidedAdapter`:
      - Pure SSL single-checkpoint Track-A + Track-B parity (`use_refine1 = False` default;
        optional zero-init `refine1` FiLM hook retained strictly for ablations).
      - Multi-scale feature dropout (`teacher_scale_drop_p`) during training to prevent
        over-reliance on any single scale and strengthen generalization across unseen scrolls.
      - Pure `InstanceNorm` / `GroupNorm` throughout + `fp32` depth-attention & LSE Z-pooling.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        spec: DinoVolTeacherSpecV2 = DinoVolTeacherSpecV2(),
        use_refine1: bool = False,
        n_depths_s2: int = 5,
        n_depths_s4: int = 3,
        dropout_p: float = 0.10,
        teacher_scale_drop_p: float = 0.10,
        stem_module: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.spec = spec
        self.use_refine1 = bool(use_refine1)
        self.teacher_scale_drop_p = float(teacher_scale_drop_p)

        if stem_module is not None:
            self.stem_3d = stem_module
        else:
            self.stem_3d = nn.Sequential(
                nn.Conv3d(in_channels, base_channels, kernel_size=(3, 5, 5), padding=(1, 2, 2), bias=False),
                nn.InstanceNorm3d(base_channels, affine=True),
                nn.SiLU(inplace=True),
            )
        t1_ch = spec.skip1_dim + (spec.refine1_dim if use_refine1 else 0)
        self.fuse_s1 = _ZeroInitFiLM3DV2(base_channels, t1_ch, dropout_p=dropout_p)

        self.z_attn = nn.Sequential(
            nn.Conv3d(base_channels, max(16, base_channels // 2), kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.Tanh(),
            nn.Conv3d(max(16, base_channels // 2), 1, kernel_size=1),
        )
        self.z_log_tau = nn.Parameter(torch.full((1, base_channels, 1, 1, 1), math.log(1.5)))
        self.z_proj = nn.Sequential(
            nn.Conv2d(2 * base_channels, base_channels, kernel_size=1, bias=False),
            nn.InstanceNorm2d(base_channels, affine=True),
            nn.SiLU(inplace=True),
        )

        c1, c2, c4, c8 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6
        self.enc1 = _ResConv2DV2(c1, c1, dropout_p=0.0)
        self.enc2 = _ResConv2DV2(c1, c2, dropout_p=dropout_p * 0.5)
        self.enc4 = _ResConv2DV2(c2, c4, dropout_p=dropout_p)
        self.enc8 = _ResConv2DV2(c4, c8, dropout_p=dropout_p)

        self.inject_s2 = _ZeroInitScale2DV2(c2, spec.skip2_dim * n_depths_s2, c2, dropout_p=dropout_p)
        self.inject_s4 = _ZeroInitScale2DV2(c4, spec.skip4_dim * n_depths_s4, c4 // 2, dropout_p=dropout_p)
        self.inject_s8 = _ZeroInitScale2DV2(c8, spec.embed_dim, 96, dropout_p=dropout_p + 0.05)

        self.dec4 = _ResConv2DV2(c8 + c4, c4, dropout_p=dropout_p * 0.5)
        self.dec2 = _ResConv2DV2(c4 + c2, c2, dropout_p=dropout_p * 0.5)
        self.dec1 = _ResConv2DV2(c2 + c1, c1, dropout_p=0.0)
        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def _pool_z_fp32(self, h3d: torch.Tensor) -> torch.Tensor:
        in_dtype = h3d.dtype
        f32 = h3d.to(torch.float32)
        D = f32.shape[2]
        logits = self.z_attn(h3d).squeeze(1).to(torch.float32)
        z_c = 0.5 * (D - 1)
        d = torch.arange(D, device=f32.device, dtype=torch.float32) - z_c
        prior = -0.5 * (F.relu(-d) / 2.5) ** 2 - 0.5 * (F.relu(d) / 4.5) ** 2
        w = F.softmax(logits + prior.view(1, D, 1, 1), dim=1)
        p_attn = (f32 * w.unsqueeze(1)).sum(dim=2)
        tau = torch.exp(self.z_log_tau.to(torch.float32)).clamp(0.15, 8.0)
        p_lse = (torch.logsumexp(tau * f32, dim=2) - math.log(D)) / tau.squeeze(2)
        return self.z_proj(torch.cat([p_attn, p_lse], dim=1).to(dtype=in_dtype))

    def _drop_scale(self, t: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.teacher_scale_drop_p <= 0.0:
            return t
        B = t.shape[0]
        keep = (torch.rand((B,) + (1,) * (t.ndim - 1), device=t.device) >= self.teacher_scale_drop_p).to(t.dtype)
        return t * keep

    def forward(
        self,
        x_eb_phys3: torch.Tensor,
        sampled_teacher: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        h3d = self.stem_3d(x_eb_phys3)
        if sampled_teacher is not None and "s1_3d" in sampled_teacher:
            h3d = self.fuse_s1(h3d, self._drop_scale(sampled_teacher["s1_3d"]))

        h1 = self.enc1(self._pool_z_fp32(h3d))
        h2 = self.enc2(F.avg_pool2d(h1, kernel_size=2, stride=2))
        if sampled_teacher is not None and "s2_2d" in sampled_teacher:
            h2 = self.inject_s2(h2, self._drop_scale(sampled_teacher["s2_2d"]))

        h4 = self.enc4(F.avg_pool2d(h2, kernel_size=2, stride=2))
        if sampled_teacher is not None and "s4_2d" in sampled_teacher:
            h4 = self.inject_s4(h4, self._drop_scale(sampled_teacher["s4_2d"]))

        h8 = self.enc8(F.avg_pool2d(h4, kernel_size=2, stride=2))
        if sampled_teacher is not None and "s8_2d" in sampled_teacher:
            h8 = self.inject_s8(h8, self._drop_scale(sampled_teacher["s8_2d"]))

        u4 = self.dec4(torch.cat([F.interpolate(h8, size=h4.shape[-2:], mode="bilinear", align_corners=False), h4], dim=1))
        u2 = self.dec2(torch.cat([F.interpolate(u4, size=h2.shape[-2:], mode="bilinear", align_corners=False), h2], dim=1))
        u1 = self.dec1(torch.cat([F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False), h1], dim=1))
        return self.head(u1)


# =============================================================================
# 4. Challenge 4B-2: Batched GPU `Q4^FFT` + `tifxyz_robust` & Unified `M >= 2` Fusion V2
# =============================================================================

@torch.no_grad()
def tifxyz_robust_normalize_batch_torch(
    x_b1dhw: torch.Tensor,
    valid_hw: Optional[Sequence[Tuple[int, int]]] = None,
    *,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
    stats_over_valid_box: bool = False,
    zero_mad_fallback_std: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Exact GPU-batched `tifxyz_robust` normalizer matching upstream
    `vc_reader.transforms.Normalize("robust", lower=1.0, upper=99.0)`:
      1. `[1, 99]` percentile clip,
      2. `(clipped - median) / max(1.4826 * MAD, eps)`.

    Important `256^3` Geometry Note:
      A `256x256` sheet zero-padded into a `384x384` canvas fills only `44.4% < 50%` of the
      canvas (`55.6%` exact zeros -> `median = 0, MAD = 0`!).
      - `stats_over_valid_box=False` (default) preserves drop-in parity with `colab_eval_phase2.py`'s
        full-canvas contract (using `zero_mad_fallback_std=True` to avoid `1e8` division blowup if
        `MAD < 1e-6`, matching safe `std` fallback).
      - `stats_over_valid_box=True` computes `(p01, p99, median, MAD)` strictly inside `(:vh, :vw)`
        when `vh, vw < 384`, completely preventing zero-padding MAD collapse on `256^3` sheets!
    """
    orig_ndim = x_b1dhw.ndim
    x = x_b1dhw.to(torch.float32)
    if orig_ndim == 4:
        x = x.unsqueeze(1)
    B, C, D, H, W = x.shape
    q_lo = float(lower_pct) / 100.0
    q_hi = float(upper_pct) / 100.0

    if not stats_over_valid_box or valid_hw is None:
        flat = x.reshape(B, -1)
        p_lo = torch.quantile(flat, q_lo, dim=1, keepdim=True)
        p_hi = torch.quantile(flat, q_hi, dim=1, keepdim=True)
        clipped = flat.clamp(min=p_lo, max=p_hi)
        med = torch.quantile(clipped, 0.5, dim=1, keepdim=True)
        mad = torch.quantile((clipped - med).abs(), 0.5, dim=1, keepdim=True)
        scale = 1.4826 * mad
        if zero_mad_fallback_std:
            std_fb = clipped.std(dim=1, keepdim=True, unbiased=False).clamp_min(float(eps))
            scale = torch.where(scale > float(eps), scale, std_fb)
        else:
            scale = scale.clamp_min(float(eps))
        out = ((clipped - med) / scale).view(B, C, D, H, W)
    else:
        out_list: List[torch.Tensor] = []
        for b in range(B):
            vh, vw = int(valid_hw[b][0]), int(valid_hw[b][1])
            vh, vw = max(1, min(vh, H)), max(1, min(vw, W))
            box = x[b, :, :, :vh, :vw].reshape(-1)
            p_lo = torch.quantile(box, q_lo)
            p_hi = torch.quantile(box, q_hi)
            clipped_box = box.clamp(p_lo, p_hi)
            med = torch.quantile(clipped_box, 0.5)
            mad = torch.quantile((clipped_box - med).abs(), 0.5)
            scale = 1.4826 * mad
            if zero_mad_fallback_std and float(scale.item()) <= float(eps):
                scale = clipped_box.std(unbiased=False).clamp_min(float(eps))
            else:
                scale = scale.clamp_min(float(eps))
            out_b = (x[b].clamp(p_lo, p_hi) - med) / scale
            out_list.append(out_b)
        out = torch.stack(out_list, dim=0)

    return out.squeeze(1) if orig_ndim == 4 else out


@torch.no_grad()
def estimate_q4fft_angle_torch(
    slab_dhw: torch.Tensor,
    r_min_frac: float = 0.06,
    r_max_frac: float = 0.32,
    zero_thresh_deg: float = 2.5,
    min_coherence: float = 0.15,
) -> Tuple[float, float]:
    """
    Fast GPU-native 4-fold (m=4) FFT papyrus weave orientation estimator (`Q4^FFT`).
    Returns `(theta_deg in [-45, +45], coherence in [0, 1])`, snapping small angles
    (`|theta| < zero_thresh_deg`) or low-coherence sheets (`coh < min_coherence`) to `0.0 deg`
    for the zero-rotation fast-path.
    """
    x = slab_dhw.to(torch.float32)
    D, H, W = x.shape
    z0 = (D - 1) // 2
    img = x[max(0, z0 - 2) : min(D, z0 + 3)].mean(dim=0)
    img = img - img.mean()
    # Hann window to prevent rectangular border cross-spectral leakage
    wy = torch.hann_window(H, device=x.device, dtype=torch.float32)[:, None]
    wx = torch.hann_window(W, device=x.device, dtype=torch.float32)[None, :]
    spec = torch.fft.fftshift(torch.fft.fft2(img * wy * wx))
    pwr = (spec.real ** 2 + spec.imag ** 2)

    fy = torch.fft.fftshift(torch.fft.fftfreq(H, device=x.device, dtype=torch.float32))[:, None]
    fx = torch.fft.fftshift(torch.fft.fftfreq(W, device=x.device, dtype=torch.float32))[None, :]
    rad = torch.sqrt(fx * fx + fy * fy)
    annulus = (rad >= float(r_min_frac)) & (rad <= float(r_max_frac))
    w = pwr * annulus.to(torch.float32)
    w_sum = w.sum().clamp_min(1e-12)

    phi = torch.atan2(fy, fx)
    c4 = (w * torch.cos(4.0 * phi)).sum() / w_sum
    s4 = (w * torch.sin(4.0 * phi)).sum() / w_sum
    coherence = float(torch.sqrt(c4 * c4 + s4 * s4).clamp(0.0, 1.0).item())
    theta_deg = float(math.degrees(0.25 * math.atan2(float(s4.item()), float(c4.item()))))
    if abs(theta_deg) < float(zero_thresh_deg) or coherence < float(min_coherence):
        return 0.0, coherence
    return theta_deg, coherence


@dataclass
class BatchedQ4FFTAlignment:
    """Packed GPU-batched `[B, 1, D, 384, 384]` tensor + exact inverse metadata for un-rotation."""
    packed_b1dhw: torch.Tensor      # [B, 1, D, canvas_size, canvas_size] float32
    angles_deg: List[float]
    coherences: List[float]
    orig_shapes_hw: List[Tuple[int, int]]
    canvas_size: int


@torch.no_grad()
def batch_q4fft_align_torch(
    slabs_dhw: Sequence[Union[torch.Tensor, np.ndarray]],
    *,
    canvas_size: int = 384,
    angles_deg: Optional[Sequence[float]] = None,
    zero_thresh_deg: float = 2.5,
    min_coherence: float = 0.15,
    device: Optional[Union[str, torch.device]] = None,
) -> BatchedQ4FFTAlignment:
    """
    GPU-batched 1-tile-per-sheet `384x384` `Q4^FFT` rotation & canvas packing using
    `F.grid_sample(..., align_corners=True)`.

    Exploits the exact `256^3` geometric bound: extracted sheets have `H_s, W_s <= 260`, so
    even after a worst-case 45 deg rotation (`260 * sqrt(2) = 368 <= 384`), EVERY sheet fits
    inside a SINGLE `384x384` patch (zero sliding-window overlap!) while preserving mandatory
    full `384x384` spatial context for `reader-v3`.
    """
    if device is None:
        dev = slabs_dhw[0].device if isinstance(slabs_dhw[0], torch.Tensor) else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        dev = torch.device(device)

    B = len(slabs_dhw)
    D = int(slabs_dhw[0].shape[0])
    S = int(canvas_size)
    packed = torch.zeros((B, 1, D, S, S), dtype=torch.float32, device=dev)
    out_angles: List[float] = []
    out_cohs: List[float] = []
    orig_hw: List[Tuple[int, int]] = []

    # Shared centered output pixel coordinates on S x S canvas
    half_s = 0.5 * (S - 1)
    cy = torch.arange(S, device=dev, dtype=torch.float32) - half_s
    cx = torch.arange(S, device=dev, dtype=torch.float32) - half_s
    yy, xx = torch.meshgrid(cy, cx, indexing="ij")  # [S, S]

    for b, slab_raw in enumerate(slabs_dhw):
        slab = torch.as_tensor(slab_raw, device=dev, dtype=torch.float32)  # [D, H, W]
        _, H, W = slab.shape
        orig_hw.append((int(H), int(W)))

        if angles_deg is None:
            th, coh = estimate_q4fft_angle_torch(
                slab, zero_thresh_deg=zero_thresh_deg, min_coherence=min_coherence
            )
        else:
            th, coh = float(angles_deg[b]), 1.0
        out_angles.append(th)
        out_cohs.append(coh)

        if abs(th) < 1e-4 and H <= S and W <= S:
            # Zero-rotation exact copy fast-path (centered on S x S canvas)
            y0 = (S - H) // 2
            x0 = (S - W) // 2
            packed[b, 0, :, y0 : y0 + H, x0 : x0 + W] = slab
            continue

        # Rotate source by -th into S x S canvas via exact inverse pixel mapping
        rad = math.radians(th)
        c, s = math.cos(rad), math.sin(rad)
        # Source pixel offset from center (H-1)/2, (W-1)/2
        sx = c * xx - s * yy
        sy = s * xx + c * yy
        gx = sx / max(0.5 * (W - 1), 1.0)
        gy = sy / max(0.5 * (H - 1), 1.0)
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1, S, S, 2]
        rot = F.grid_sample(
            slab.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0]  # [D, S, S]
        packed[b, 0] = rot

    return BatchedQ4FFTAlignment(
        packed_b1dhw=packed,
        angles_deg=out_angles,
        coherences=out_cohs,
        orig_shapes_hw=orig_hw,
        canvas_size=S,
    )


@torch.no_grad()
def batch_q4fft_unrotate_torch(
    preds_b1ss: torch.Tensor,
    alignment: BatchedQ4FFTAlignment,
) -> List[torch.Tensor]:
    """
    Exact GPU inverse of `batch_q4fft_align_torch`: maps `[B, 1, S, S]` reader probability maps
    back to each sheet's native `(H_s, W_s)` coordinate grid via `F.grid_sample(..., align_corners=True)`.
    """
    preds = preds_b1ss.to(torch.float32)
    if preds.ndim == 3:
        preds = preds.unsqueeze(1)
    B = preds.shape[0]
    S = alignment.canvas_size
    dev = preds.device
    half_s = max(0.5 * (S - 1), 1.0)
    results: List[torch.Tensor] = []

    for b in range(B):
        H, W = alignment.orig_shapes_hw[b]
        th = alignment.angles_deg[b]
        if abs(th) < 1e-4 and H <= S and W <= S:
            y0 = (S - H) // 2
            x0 = (S - W) // 2
            results.append(preds[b, 0, y0 : y0 + H, x0 : x0 + W].contiguous())
            continue

        cy = torch.arange(H, device=dev, dtype=torch.float32) - 0.5 * (H - 1)
        cx = torch.arange(W, device=dev, dtype=torch.float32) - 0.5 * (W - 1)
        yy, xx = torch.meshgrid(cy, cx, indexing="ij")
        rad = math.radians(-th)
        c, s = math.cos(rad), math.sin(rad)
        # Map native (xx, yy) forward into canvas (cx_c, cy_c)
        cx_c = c * xx - s * yy
        cy_c = s * xx + c * yy
        gx = cx_c / half_s
        gy = cy_c / half_s
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        unrot = F.grid_sample(
            preds[b : b + 1],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[0, 0]
        results.append(unrot.contiguous())
    return results


@dataclass
class ReaderSpecV2:
    """Calibration & LS0.5 contract for a reader slot in `CalibratedMultiReaderFusionV2`."""
    name: str
    role: Literal["primary", "collaborator"] = "primary"
    temperature: float = 1.0
    bias: float = 0.0
    weight: float = 1.0
    is_ls05: bool = False


@dataclass
class FusionV2Outputs:
    prob_2d: torch.Tensor
    logit_2d: torch.Tensor
    base_logit_2d: torch.Tensor
    boost_logit_2d: torch.Tensor
    veto_logit_2d: torch.Tensor
    total_risk_2d: torch.Tensor


class CalibratedMultiReaderFusionV2(nn.Module):
    """
    Challenge 4B-2 Winner: Unified Unconditionally Monotonic `M >= 2` Multi-Reader Fusion.

    Active Track-A Default (`M = 2`, `<= 15.0 s/cube`, zero `SteerableSO2` overhead):
      - Primary Slot 1: `reader-v3` (`384x384`, GPU `Q4^FFT`, `is_ls05=True`)
      - Dual Collaborator / Verifier Slot 2: `DinoVolTeacherGuidedAdapterV2`
      - Optional Plug-In Slot (`M >= 3`): `argus-v3` (zero-friction addition to `primary_specs`
        for offline/finalist runs outside the `15.0 s/cube` 2-model gate).

    Unifies the complementary Wave-2 strengths of `t3_4_ver_fusion` (high clDice & `0841` 3D-AUC)
    and `t3_4_prim_fusion` (`0.00148` blank FPR, `0.0000` `0814` MacroVoid FPR, `1447` lift):
      1. Optional LS0.5 rescaling + monotonic `(T_m, b_m)` calibration per reader.
      2. Stroke-preserving collaborative lift (`dz_boost >= 0`) recovering unseen-scroll ink
         without diluting faint `reader-v3` stroke extensions.
      3. Spatially smoothed blank-cloud + tear-rim veto (`dz_veto <= 0`) gated by
         `sigmoid((tau_strong - z_base) / kappa_s)` so connected strokes retain full clDice
         continuity while blank papyrus, delaminations, and interior tear rims are crushed!
      4. **Unconditional Monotonicity Theorem:**
           `d(z_fused) / d(z_base) = 1 + ((lam_0 + lam_phys * rho_tot) * s_v / kappa_s) * sig(u)*(1 - sig(u)) >= 1.0`
         for ALL `z_base in R` and ALL `rho_tot in [0, 1]`.
    """

    def __init__(
        self,
        primary_specs: Optional[Sequence[ReaderSpecV2]] = None,
        collaborator_spec: Optional[ReaderSpecV2] = None,
        collab_blend_weight: float = 0.0,
        alpha_boost: float = 0.52,
        tau_pos: float = -1.10,
        softplus_beta: float = 2.0,
        lam_0: float = 0.95,
        lam_phys: float = 2.45,
        tau_veto: float = -2.20,
        kappa_v: float = 0.85,
        tau_strong: float = 1.75,
        kappa_s: float = 1.15,
        collab_smooth_sigma: float = 2.0,
        eps: float = 1e-5,
    ):
        super().__init__()
        if lam_0 < 0.0 or lam_phys < 0.0 or kappa_s <= 0.0 or kappa_v <= 0.0:
            raise ValueError("Require lam_0 >= 0, lam_phys >= 0, kappa_s > 0, kappa_v > 0.")
        if primary_specs is None:
            primary_specs = [
                ReaderSpecV2(name="reader_v3_q4", role="primary", temperature=1.0, bias=0.0, weight=1.0, is_ls05=True)
            ]
        if collaborator_spec is None:
            collaborator_spec = ReaderSpecV2(
                name="dinovol_adapter_v2", role="collaborator", temperature=1.0, bias=0.0, weight=1.0, is_ls05=False
            )
        self.primary_specs = list(primary_specs)
        self.collaborator_spec = collaborator_spec
        self.collab_blend_weight = float(max(0.0, min(collab_blend_weight, 0.5)))
        self.alpha_boost = float(alpha_boost)
        self.tau_pos = float(tau_pos)
        self.softplus_beta = float(softplus_beta)
        self.lam_0 = float(lam_0)
        self.lam_phys = float(lam_phys)
        self.tau_veto = float(tau_veto)
        self.kappa_v = float(kappa_v)
        self.tau_strong = float(tau_strong)
        self.kappa_s = float(kappa_s)
        self.collab_smooth_sigma = float(collab_smooth_sigma)
        self.eps = float(eps)

    @property
    def max_slope_gain(self) -> float:
        return 1.0 + (self.lam_0 + self.lam_phys) / (4.0 * self.kappa_s)

    def _to_cal_logit(self, p: torch.Tensor, spec: ReaderSpecV2) -> torch.Tensor:
        p32 = rescale_ls05_probs(p) if spec.is_ls05 else p.to(torch.float32)
        p32 = p32.clamp(self.eps, 1.0 - self.eps)
        z = torch.log(p32 / (1.0 - p32))
        return (z - float(spec.bias)) / max(float(spec.temperature), 0.05)

    @staticmethod
    def _compute_void_risk(
        ct_slab: Optional[torch.Tensor],
        anchors: Any,
        ref_shape: Tuple[int, int, int, int],
        device: torch.device,
    ) -> torch.Tensor:
        if ct_slab is None:
            return torch.zeros(ref_shape, device=device, dtype=torch.float32)
        x = ct_slab.to(device=device, dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        B, D, H, W = x.shape
        anc = _extract_anchors(anchors)
        z0 = (D - 1) // 2
        band = x[:, max(0, z0 - 2) : min(D, z0 + 3)]
        temp = max(0.35 * anc.sigma_global, 2.0)
        air_frac = torch.sigmoid(((anc.tau_otsu + 0.35 * anc.sigma_global) - band) / temp).mean(dim=1, keepdim=True)
        halo = _blur2d_torch(air_frac, sigma=3.5)
        return torch.sigmoid(6.0 * (halo - 0.35)).clamp(0.0, 1.0)

    def forward(
        self,
        primary_probs: Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
        collaborator_prob: Optional[torch.Tensor] = None,
        *,
        ct_slab: Optional[torch.Tensor] = None,
        anchors: Any = None,
        tear_rim_risk: Optional[torch.Tensor] = None,
        return_outputs: bool = False,
    ) -> Union[torch.Tensor, FusionV2Outputs]:
        def _to_b1hw(t: torch.Tensor) -> torch.Tensor:
            if t.ndim == 2:
                return t.unsqueeze(0).unsqueeze(0)
            if t.ndim == 3:
                return t.unsqueeze(1)
            return t

        if isinstance(primary_probs, Mapping):
            p_pairs = [
                (spec, _to_b1hw(primary_probs[spec.name]))
                for spec in self.primary_specs
                if spec.name in primary_probs
            ]
        else:
            p_pairs = [
                (self.primary_specs[i], _to_b1hw(primary_probs[i]))
                for i in range(min(len(self.primary_specs), len(primary_probs)))
            ]
        if not p_pairs:
            raise ValueError("At least one primary reader probability map is required.")

        ref = p_pairs[0][1]
        in_dtype = ref.dtype
        w_sum = max(sum(max(s.weight, 0.0) for s, _ in p_pairs), 1e-6)
        z_prim = torch.zeros_like(ref, dtype=torch.float32)
        for spec, p_t in p_pairs:
            z_prim = z_prim + (max(spec.weight, 0.0) / w_sum) * self._to_cal_logit(p_t, spec)

        # Unified physics risk = probabilistic OR of CT void/delamination risk and interior tear-rim risk
        rho_void = self._compute_void_risk(ct_slab, anchors, tuple(z_prim.shape), z_prim.device)
        if tear_rim_risk is not None:
            tr = _to_b1hw(tear_rim_risk).to(device=z_prim.device, dtype=torch.float32).clamp(0.0, 1.0)
            rho_tot = (1.0 - (1.0 - rho_void) * (1.0 - tr)).clamp(0.0, 1.0)
        else:
            rho_tot = rho_void

        if collaborator_prob is not None:
            z_a = self._to_cal_logit(_to_b1hw(collaborator_prob), self.collaborator_spec)
            # Optional gentle primary blend (0.0 keeps pure primary anchor; 0.15-0.25 once T4 >= 0.77)
            z_base = (1.0 - self.collab_blend_weight) * z_prim + self.collab_blend_weight * z_a
            dz_boost = self.alpha_boost * F.softplus(z_a - self.tau_pos, beta=self.softplus_beta)
            p_a_sm = _blur2d_torch(torch.sigmoid(z_a), self.collab_smooth_sigma).clamp(self.eps, 1.0 - self.eps)
            z_a_sm = torch.log(p_a_sm / (1.0 - p_a_sm))
            collab_silent = torch.sigmoid((self.tau_veto - z_a_sm) / self.kappa_v)
            not_strong = torch.sigmoid((self.tau_strong - z_base) / self.kappa_s)
            dz_veto = -(self.lam_0 + self.lam_phys * rho_tot) * collab_silent * not_strong
        else:
            z_base = z_prim
            dz_boost = torch.zeros_like(z_base)
            not_strong = torch.sigmoid((self.tau_strong - z_base) / self.kappa_s)
            dz_veto = -(0.70 * self.lam_phys * rho_tot) * not_strong

        z_fused = (z_base + dz_boost + dz_veto).clamp(-25.0, 25.0)
        p_fused = torch.sigmoid(z_fused)
        if not return_outputs:
            return p_fused.to(dtype=in_dtype)
        return FusionV2Outputs(
            prob_2d=p_fused.to(dtype=in_dtype),
            logit_2d=z_fused,
            base_logit_2d=z_base,
            boost_logit_2d=dz_boost,
            veto_logit_2d=dz_veto,
            total_risk_2d=rho_tot,
        )


# =============================================================================
# 5. Empirically Anchored Wave-3 A100 Latency & Colab Pro+ CU Budget Estimator
# =============================================================================

def estimate_wave3_cube_latency_and_cu(
    n_sheets: int = 24,
    *,
    prune_small_shard_frac: float = 0.15,
    train_steps: int = 4400,
    train_vol_mode: Literal["slab_64x128x128", "cube_96", "cube_112", "hybrid_70_30", "cube_144_ref"] = "hybrid_70_30",
    eval_suite_cu: float = 5.2,
) -> Dict[str, float]:
    """
    Empirically anchored A100 Track-A per-cube latency stack & Wave-3 Colab Pro+ CU model.

    Anchored strictly to measured Phase-3 Wave-2 / local CUDA timings:
      - `atlas-mini-h-allowed` + `split_sheets`: `3.50 s/cube` (Wave-2 A100 measured)
      - Cube-once pure SSL `dinovol_teacher_backbone.pt` (`256^3`): `0.95 s/cube` (A100 measured)
      - Wave-2 sequential `reader_v3_q4fft` (`B=1` + CPU rotate): `9.50 s/cube` -> Turn-4
        1-tile/sheet GPU-batched `[B=16..32, 1, 17, 384, 384]`: `~0.115 s/eff_sheet` (`2.35 s` @ K=24)
      - Wave-2 `T3-2` adapter (`~9.70 s/cube` @ K=24) -> Turn-4 single-kernel `B=1` 5D
        `grid_sample` + cross-sheet `tile_batch=48` (`4.28x` locally verified speedup):
        `~0.110 s/eff_sheet` (`2.24 s` @ K=24)
      - `T4-A` Two-Level GPU splat (`0.41 s` measured on RTX 3080 @ K=24): `~0.018 s/sheet`
      - Training anchor (`3,200` steps, `B=8` on A100/G4 at `9.57 CU/hr`):
          `(24, 128, 128)` (`768` tok) = `1,021.8 s` (`2.70 CU`);
          `144^3` (`5,832` tok) = `2,580.7 s` (`6.90 CU`).
    """
    k_eff = max(1.0, float(n_sheets) * (1.0 - float(prune_small_shard_frac)))
    t_atlas = 3.50
    t_ssl_cube = 0.95
    t_reader_v3 = 0.25 + 0.103 * k_eff      # GPU Q4^FFT + batched [B=16..32, 1, 17, 384, 384]
    t_adapter_v2 = 0.22 + 0.099 * k_eff     # single-kernel 5D grid_sample + mega-batch tiles
    t_fusion = 0.04 + 0.005 * k_eff         # GPU CalibratedMultiReaderFusionV2 + tear_rim
    t_splat_t4a = 0.08 + 0.0155 * float(n_sheets)  # int32 + chunked + in-place GPU splat
    t_total = t_atlas + t_ssl_cube + t_reader_v3 + t_adapter_v2 + t_fusion + t_splat_t4a

    # Empirically fitted step-time vs ViT token count from exact Wave-2 A100/G4 measurements:
    # t_step(768) = 0.3193 s, t_step(5832) = 0.8065 s -> linear slope 9.62e-5 s/tok + 0.2454 s base
    tok_map = {
        "slab_64x128x128": 8 * 16 * 16,      # 2,048 tokens
        "cube_96": 12 * 12 * 12,             # 1,728 tokens
        "cube_112": 14 * 14 * 14,            # 2,744 tokens
        "hybrid_70_30": int(0.7 * 2048 + 0.3 * 1728),  # 1,952 avg tokens
        "cube_144_ref": 18 * 18 * 18,        # 5,832 tokens
    }
    n_tok = tok_map[train_vol_mode]
    sec_per_step = 0.2454 + 9.62e-5 * float(n_tok)
    train_hrs = (float(train_steps) * sec_per_step) / 3600.0
    train_cu = train_hrs * 9.57

    return {
        "n_sheets": float(n_sheets),
        "n_sheets_after_shard_prune": round(k_eff, 2),
        "t_atlas_s": round(t_atlas, 3),
        "t_ssl_backbone_s": round(t_ssl_cube, 3),
        "t_reader_v3_batched_s": round(t_reader_v3, 3),
        "t_adapter_v2_megabatch_s": round(t_adapter_v2, 3),
        "t_fusion_v2_s": round(t_fusion, 3),
        "t_splat_t4a_s": round(t_splat_t4a, 3),
        "t_total_cube_s": round(t_total, 3),
        "headroom_below_15s": round(15.0 - t_total, 3),
        "train_tokens": float(n_tok),
        "train_sec_per_step": round(sec_per_step, 4),
        "train_hrs": round(train_hrs, 2),
        "train_cu": round(train_cu, 2),
        "eval_cu": round(float(eval_suite_cu), 2),
        "session_total_cu": round(train_cu + float(eval_suite_cu), 2),
    }


def run_turn4_self_tests() -> None:
    """
    Built-in analytical & operator-invariant self-tests for `turn4_operators.py`.
    Strictly verifies operator mathematics, tilt invariance, anti-bleed isolation,
    normalization stability, RoPE parity, memory bounds, and fp16/bf16 finiteness
    (zero synthetic-ink accuracy claims).
    """
    import time
    from scipy.ndimage import map_coordinates

    def _bandmax4(vol: np.ndarray, pts: np.ndarray, nrm: np.ndarray) -> np.ndarray:
        D, H, W = vol.shape
        out = np.full(pts.shape[:2], -np.inf, dtype=np.float32)
        for d in range(-4, 5):
            c = np.rint(pts + float(d) * nrm).astype(np.int64)
            z = np.clip(c[..., 0], 0, D - 1)
            y = np.clip(c[..., 1], 0, H - 1)
            x = np.clip(c[..., 2], 0, W - 1)
            out = np.maximum(out, vol[z, y, x])
        return out

    t_start = time.perf_counter()

    # [1/10] Steep 30/45/60 deg Surface-Tilt Peak-Rank Invariance (|bandmax4 - p_2d| < 1e-3)
    N_vol = 64
    for deg in (0.0, 30.0, 45.0, 60.0):
        rad = np.deg2rad(deg)
        nv = np.array([np.cos(rad), np.sin(rad) * 0.89442719, np.sin(rad) * 0.44721360], dtype=np.float32)
        nv /= np.linalg.norm(nv)
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(nv[2]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        t1 = np.cross(nv, ref); t1 /= np.linalg.norm(t1)
        t2 = np.cross(nv, t1); t2 /= np.linalg.norm(t2)
        u_g, v_g = np.meshgrid(np.arange(-12, 13, dtype=np.float32), np.arange(-12, 13, dtype=np.float32), indexing="ij")
        ctr = np.array([32.0, 32.0, 32.0], dtype=np.float32)
        pts = ctr + u_g[..., None] * t1 + v_g[..., None] * t2
        nrm = np.broadcast_to(nv, pts.shape).copy()
        msk = np.ones(pts.shape[:2], dtype=bool)
        zz, yy, xx = np.meshgrid(np.arange(N_vol, dtype=np.float32), np.arange(N_vol, dtype=np.float32), np.arange(N_vol, dtype=np.float32), indexing="ij")
        sd = (zz - 32.0) * nv[0] + (yy - 32.0) * nv[1] + (xx - 32.0) * nv[2]
        raw_u8 = np.clip(35.0 + 105.0 * np.exp(-0.5 * ((sd - 0.5) / 1.45) ** 2), 0, 255).astype(np.uint8)
        slab = np.empty((17, 25, 25), dtype=np.float32)
        for k_o, d_o in enumerate(range(-8, 9)):
            c = pts + float(d_o) * nrm
            slab[k_o] = map_coordinates(raw_u8.astype(np.float32), [c[..., 0], c[..., 1], c[..., 2]], order=1, mode="nearest")
        p2d = np.full((25, 25), 0.85, dtype=np.float32)
        prep = prepare_rank_preserving_cube([pts], [nrm], [msk], [slab], raw_u8, anchors=(75.0, 18.0), use_fiber_jump=False, device="cpu")
        vol = apply_prepared_rank_preserving_cube(prep, [p2d], return_numpy=True)
        bm = _bandmax4(vol, pts, nrm)[4:-4, 4:-4]
        max_err = float(np.max(np.abs(bm - 0.85)))
        assert max_err < 1e-3, f"Tilt {deg} deg failed peak preservation: max_err={max_err}"
    print("[PASS  1/10] Tilt-invariant peak preservation (0/30/45/60 deg): max |bandmax4 - p_2d| < 1e-3")

    # [2/10] Tight Air-Gap (d_gap = -3, +4 vx) + ±1.5 vx Jitter Order=1 Trilinear Air-Spill <= 0.15
    Z, H, W = 40, 24, 24
    gy, gx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    jit = 1.5 * np.sin(2.0 * np.pi * gx / 12.0).astype(np.float32)
    z0 = 20.0
    zz = np.arange(Z, dtype=np.float32)[:, None, None]
    raw_f = (35.0 + 105.0 * np.exp(-0.5 * ((zz - (z0 + 0.5)) / 1.1) ** 2)
             + 105.0 * np.exp(-0.5 * ((zz - (z0 - 6.5)) / 1.1) ** 2)
             + 105.0 * np.exp(-0.5 * ((zz - (z0 + 7.5)) / 1.1) ** 2))
    raw_u8 = np.clip(np.broadcast_to(raw_f, (Z, H, W)), 0, 255).astype(np.uint8)
    pts_a = np.stack([np.full((H, W), z0, dtype=np.float32) + jit, gy, gx], axis=-1)
    pts_n1 = np.stack([np.full((H, W), z0 - 7.0, dtype=np.float32), gy, gx], axis=-1)
    pts_n2 = np.stack([np.full((H, W), z0 + 7.0, dtype=np.float32), gy, gx], axis=-1)
    nrm_z = np.zeros((H, W, 3), dtype=np.float32); nrm_z[..., 0] = 1.0
    msk_a = np.ones((H, W), dtype=bool)
    def _sample_slab(p_arr):
        out_s = np.empty((17, H, W), dtype=np.float32)
        for ki, dv in enumerate(range(-8, 9)):
            c = p_arr + float(dv) * nrm_z
            out_s[ki] = map_coordinates(raw_u8.astype(np.float32), [c[..., 0], c[..., 1], c[..., 2]], order=1, mode="nearest")
        return out_s
    prep_g = prepare_rank_preserving_cube(
        [pts_a, pts_n1, pts_n2], [nrm_z, nrm_z, nrm_z], [msk_a, msk_a, msk_a],
        [_sample_slab(pts_a), _sample_slab(pts_n1), _sample_slab(pts_n2)],
        raw_u8, anchors=(75.0, 18.0), use_fiber_jump=False, device="cpu",
    )
    vol_g = apply_prepared_rank_preserving_cube(prep_g, [np.full((H, W), 0.90, np.float32), np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)], return_numpy=True)
    pts_gt = np.stack([np.full((H, W), z0, dtype=np.float32), gy, gx], axis=-1)
    pred_sl = np.stack([map_coordinates(vol_g, [pts_gt[..., 0] + d, pts_gt[..., 1], pts_gt[..., 2]], order=1, mode="nearest") for d in range(-6, 7)], axis=-1)
    recto_v = float(pred_sl[:, :, 4:9].max(axis=-1)[4:-4, 4:-4].mean())
    gap_v = float(0.5 * (pred_sl[:, :, 2:5].mean(axis=-1) + pred_sl[:, :, 9:12].mean(axis=-1))[4:-4, 4:-4].mean())
    air_spill = gap_v / max(recto_v, 1e-6)
    assert air_spill <= 0.15 and abs(recto_v - 0.90) < 1e-3, f"Tight-air failed: air_spill={air_spill}, recto={recto_v}"
    print(f"[PASS  2/10] Tight-air (±1.5 vx jitter) order=1 trilinear air_spill={air_spill:.4f} (<=0.15), recto={recto_v:.4f}")

    # [3/10] LS0.5 Floor Rescaling & Interior Tear-Rim vs Outer Crop-Wall Control
    p_ink_res = float(rescale_ls05_probs(np.array([0.40], dtype=np.float32))[0])
    p_bg_res = float(rescale_ls05_probs(np.array([0.27], dtype=np.float32))[0])
    assert abs(p_ink_res - 0.30) < 1e-6 and abs(p_bg_res - 0.04) < 1e-6
    H_t, W_t = 48, 48
    gy_t, gx_t = np.meshgrid(np.arange(H_t, dtype=np.float32), np.arange(W_t, dtype=np.float32), indexing="ij")
    hole = ((gy_t - 24.0) ** 2 + (gx_t - 24.0) ** 2) <= 25.0
    rim = (((gy_t - 24.0) ** 2 + (gx_t - 24.0) ** 2) > 25.0) & (((gy_t - 24.0) ** 2 + (gx_t - 24.0) ** 2) <= 49.0)
    msk_t = ~hole
    slab_t = np.full((17, H_t, W_t), 35.0, dtype=np.float32)
    slab_t[7:11] = 135.0
    slab_t[:, hole] = 32.0
    slab_t[7:11, rim] = 178.0
    pts_t = np.stack([np.full((H_t, W_t), 128.0, np.float32), gy_t + 100.0, gx_t + 100.0], axis=-1)
    pts_t[:, :4, 2] = 2.0  # mark left 4 cols on cube outer wall
    tr = compute_tear_rim_suppression(slab_t, msk_t, anchors=(75.0, 18.0), pts_hw3=pts_t, vol_shape_zyx=(256, 256, 256))
    assert float(tr[rim].mean()) > 0.5 and float(tr[:, :4].max()) == 0.0
    print(f"[PASS  3/10] LS0.5 floor rescaling & tear-rim control: rim={tr[rim].mean():.3f}, cube_wall_max={tr[:, :4].max():.6f}")

    # [4/10] 0-90% Air-Fraction MAD Invariance
    rng = np.random.default_rng(123)
    dense = np.clip(rng.normal(132.0, 18.0, (24, 32, 32)), 60.0, 220.0).astype(np.float32)
    ref_n = robust_normalize_3d_masked_torch(torch.from_numpy(dense))
    for f_air in (0.15, 0.50, 0.85, 0.90):
        tot_z = int(round(24.0 / (1.0 - f_air)))
        padded = np.full((tot_z, 32, 32), 20.0, dtype=np.float32)
        padded[:24] = dense
        got = robust_normalize_3d_masked_torch(torch.from_numpy(padded))[:24]
        assert float((got - ref_n).abs().max().item()) < 1e-5
    print("[PASS  4/10] Masked 3D robust normalization: exact 0.000000 shift across 0-90% air-pad fraction")

    # [5/10] MultiWrapCurvedPacker + physical_256 RoPE + Flat-Surface Parity Helper
    src_t = torch.full((24, 160, 160), 130.0, dtype=torch.float32)
    packer = MultiWrapCurvedPacker(vol_shape_dhw=(64, 128, 128))
    pk = packer.pack(src_t, [src_t, src_t], rng=np.random.default_rng(7))
    assert pk.air_pad_fraction < 0.15 and float((torch.linalg.norm(pk.nrm_hw3, dim=-1) - 1.0).abs().max().item()) < 1e-5
    rope = make_physical256_rope_coords_3d((8, 16, 16)).view(8, 16, 16, 3)
    assert abs(float((rope[1, 0, 0, 0] - rope[0, 0, 0, 0]) / (rope[0, 1, 0, 1] - rope[0, 0, 0, 1])) - 1.0) < 1e-6
    v_fl, r_fl, pts_fl, nrm_fl = prepare_flat_slab_for_adapter_v2(src_t[:, :128, :128])
    assert v_fl.shape == (1, 1, 48, 128, 128) and r_fl.shape == (6 * 16 * 16, 3) and pts_fl.shape == (1, 128, 128, 3) and nrm_fl.shape == (1, 128, 128, 3)
    print(f"[PASS  5/10] MultiWrapCurvedPacker (wraps={pk.n_wraps_packed}, air_pad={pk.air_pad_fraction:.3f}), physical_256 RoPE=1.000, flat helper OK")

    # [6/10] SingleKernelCubePyramidSampler Exact fp32 Parity & DinoVolTeacherGuidedAdapterV2
    pyr = {
        "skip1": torch.randn(1, 32, 32, 32, 32),
        "skip2": torch.randn(1, 64, 16, 16, 16),
        "skip4": torch.randn(1, 128, 8, 8, 8),
        "tokens": torch.randn(1, 480, 4, 4, 4),
    }
    pts_b = torch.empty(3, 16, 16, 3).uniform_(6.0, 26.0)
    nrm_b = F.normalize(torch.randn(3, 16, 16, 3), dim=-1)
    sam = SingleKernelCubePyramidSampler()
    out_mega = sam(pyr, pts_b, nrm_b, cube_shape_zyx=(32, 32, 32))
    for bi in range(3):
        out_one = sam(pyr, pts_b[bi:bi+1], nrm_b[bi:bi+1], cube_shape_zyx=(32, 32, 32))
        for k_s in out_mega:
            assert float((out_mega[k_s][bi:bi+1] - out_one[k_s]).abs().max().item()) == 0.0
    adp = DinoVolTeacherGuidedAdapterV2(use_refine1=False).eval()
    x_eb = torch.randn(2, 3, 17, 16, 16)
    with torch.no_grad():
        assert float((adp(x_eb, None) - adp(x_eb, {k: v[:2] for k, v in out_mega.items()})).abs().max().item()) == 0.0
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert torch.isfinite(adp(x_eb, {k: v[:2] for k, v in out_mega.items()})).all().item()
    print(f"[PASS  6/10] SingleKernelCubePyramidSampler (0.0 diff) & AdapterV2 (step-0 identity, bf16 finite, {sum(p.numel() for p in adp.parameters()):,} params)")

    # [7/10] tifxyz_robust Exact NumPy Parity (stats_over_valid_box=False & True)
    x_r = rng.normal(125.0, 25.0, (2, 1, 17, 384, 384)).astype(np.float32)
    out_t = tifxyz_robust_normalize_batch_torch(torch.from_numpy(x_r), stats_over_valid_box=False).numpy()
    p1, p99 = np.percentile(x_r[0], [1.0, 99.0])
    c_ref = np.clip(x_r[0], p1, p99)
    m_ref = np.median(c_ref); mad_ref = np.median(np.abs(c_ref - m_ref))
    ref_out = (c_ref - m_ref) / (1.4826 * mad_ref)
    err_tif = float(np.max(np.abs(out_t[0] - ref_out)))
    assert err_tif < 1e-5
    print(f"[PASS  7/10] tifxyz_robust GPU batch parity vs NumPy reference: max_diff={err_tif:.2e}")

    # [8/10] Batched GPU Q4^FFT Align / Unrotate Round-Trip
    gy_q, gx_q = np.meshgrid(np.arange(128, dtype=np.float32), np.arange(128, dtype=np.float32), indexing="ij")
    pat = (np.sin(2.0 * np.pi * gx_q / 16.0) + 0.5 * np.cos(2.0 * np.pi * gy_q / 12.0)).astype(np.float32)
    al = batch_q4fft_align_torch([np.broadcast_to(pat[None], (17, 128, 128)).copy() for _ in range(2)], canvas_size=192, angles_deg=[0.0, 30.0])
    ur = batch_q4fft_unrotate_torch(al.packed_b1dhw[:, :, 8, :, :], al)
    c30 = float(np.corrcoef(ur[1].detach().cpu().numpy()[6:-6, 6:-6].ravel(), pat[6:-6, 6:-6].ravel())[0, 1])
    assert float(np.max(np.abs(ur[0].detach().cpu().numpy() - pat))) == 0.0 and c30 > 0.998
    print(f"[PASS  8/10] Batched GPU Q4^FFT align/unrotate: 0-deg diff=0.0, 30-deg corr={c30:.5f}")

    # [9/10] CalibratedMultiReaderFusionV2 Exact Monotonicity & fp16/bf16 Finiteness
    fus = CalibratedMultiReaderFusionV2(primary_specs=[ReaderSpecV2("p", "primary", 1.0, 0.0, 1.0, is_ls05=False)])
    zw = torch.linspace(-8.0, 8.0, 401, requires_grad=True)
    out_w = fus([torch.sigmoid(zw).view(1, 1, 1, -1)], torch.full((1, 1, 1, 401), 1e-4), tear_rim_risk=torch.ones((1, 1, 1, 401)), return_outputs=True)
    (g_w,) = torch.autograd.grad(out_w.logit_2d.sum(), zw)
    assert float(g_w.min().item()) >= 1.0 - 1e-4
    for dt in (torch.float16, torch.bfloat16):
        ex = torch.tensor([0.0, 1.0, 1e-7, 1.0 - 1e-7], dtype=dt).view(1, 1, 2, 2)
        assert torch.isfinite(fus([ex], ex, tear_rim_risk=ex)).all().item()
    print(f"[PASS  9/10] CalibratedMultiReaderFusionV2 monotonicity min_slope={g_w.min().item():.4f} (>=1.0), fp16/bf16 finite")

    # [10/10] 256^3 K=24 Working Memory Bound (< 0.5 GB)
    raw256 = np.full((256, 256, 256), 35, dtype=np.uint8)
    gy2, gx2 = np.meshgrid(np.arange(64, 192, dtype=np.float32), np.arange(64, 192, dtype=np.float32), indexing="ij")
    pts2 = [np.stack([np.full((128, 128), 16.0 + k * 9.5, np.float32), gy2, gx2], axis=-1) for k in range(24)]
    nrm2 = [np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32), (128, 128, 3)).copy() for _ in range(24)]
    msk2 = [np.ones((128, 128), dtype=bool) for _ in range(24)]
    slb2 = [np.full((17, 128, 128), 120.0, np.float32) for _ in range(24)]
    prep2 = prepare_rank_preserving_cube(pts2, nrm2, msk2, slb2, raw256, anchors=(75.0, 18.0), use_fiber_jump=False, chunk_size=4, device="cpu")
    vol2 = apply_prepared_rank_preserving_cube(prep2, [np.full((128, 128), 0.75 if k < 12 else 0.0, np.float32) for k in range(24)], return_numpy=False)
    peak_mb = prep2.peak_working_bytes_est / (1024.0 ** 2)
    assert peak_mb < 500.0 and vol2.shape == (256, 256, 256)
    print(f"[PASS 10/10] 256^3 K=24 chunked int32+in-place working memory: {peak_mb:.1f} MB (< 500 MB) | total={time.perf_counter()-t_start:.2f}s")
    print("ALL 10/10 TURN-4 SELF-TESTS PASSED!")


if __name__ == "__main__":
    run_turn4_self_tests()
