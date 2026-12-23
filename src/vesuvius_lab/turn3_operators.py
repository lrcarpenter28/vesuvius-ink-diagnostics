# Vendored from Google Labs Co-Scientist (Science Workbench)
# Project: https://labs.google.com/science/workbench/projects/d2fb30cf-542c-4a9b-87b7-5895fd3efbf9
# Drive Archive: https://drive.google.com/drive/folders/1QqVQtocaKvZDkkL_dTlfm4cfcCCADNmo
# Source artifact: turn3_3d_seam_tournament/turn3_operators.py
# Local integration note: added optional `stem_module: Optional[nn.Module] = None` to
# `DinoVolTeacherGuidedAdapter.__init__` so `SteerableSO2Stem3D(norm_type="instance")` plugs in directly.

"""
Turn-3 Physics-Grounded Operators for Herculaneum Micro-CT 3D Ink Detection
(Track A: $150K 3D Ink Detection Prize | Track B: Jan/Feb 2027 Monthly Progress & Paris 4 Title).

Drop-in NumPy / PyTorch reference implementation compatible with:
  - `ScrollPrize/villa@f182f60bd` + Patches 01..07
  - Turn-1 `coscientist_operators.py` (`ScrollAnchorStats`, `PhysicsRadiometricNormalizer`)
  - Turn-2 `phase2_operators.py` (`NormalRayAirBarrier`, `AntiBleedSurfaceLockLSEPool`,
    `FiberAxisCanonicalizer`, `SteerableSO2Stem3D`, `AMbLSClDiceLoss`)
  - `src/vesuvius_lab/crop3d_adapter.py` & `scripts/colab_eval_phase2.py` (`_splat_sheets_to_3d`)

Modules delivered:
  1. Challenge 3A (Part 1) — `backproject_slab_recto_3d`:
       Upgraded per-sheet pressed-seam normal-ray profile combining:
       (a) signed Paganin phase-fringe & asymmetric normal-derivative polarity,
       (b) zero-air-gap concave-up contact-seam valley detector,
       (c) coherence-gated depth-resolved orthogonal fiber-angle jump (Delta theta via Q2),
       (d) exact O(D) midpoint-cumsum geodesic barrier + asymmetric peak-locked decay.
  2. Challenge 3A (Part 2) — `splat_sheets_pressed_seam_3d`:
       Joint K-sheet competitive 3D voxel attribution on 256^3 crops seeing all K extracted
       sheets simultaneously (pts_k, nrm_k, msk_k, probs_2d, stacks_np, raw_u8, anchors,
       plus optional dense band_3d and normal_3d). Explicitly fixes the Wave-2 uncontested-tail
       bug by accumulating ALL valid sheets (including ink-free prob_2d == 0 sheets) into an
       O(256^3) two-pass streaming competitive softmax / Voronoi medial-plane allocator
       (< 0.5 GB working RAM, zero (K, 256, 256, 256) allocation).
  3. Challenge 3B-2 — `CalibratedMultiReaderFusion`:
       Zero-retrain / low-shot rank-calibrated multi-reader fusion for M >= 2 readers
       (staged prize-legal `reader-v3 + Q4^FFT` + calibrated `SteerableSO2 P2-3/P2-4` +
       optional `argus-v3` plug-in slot) with monotonic temperature calibration, positive
       confirmation boost, and bounded CT-physics-conditioned blank-wrap cloud veto.
  4. Challenge 3B-1 — `CompassRoPEParitySampler` & `DinoVolTeacherGuidedAdapter`:
       Exact multi-scale surface-sampling and zero-init residual adapter fusing free
       `g256_compassrope_qknorm_step_781000` (`patch_size=(8,8,8)`, `embed_dim=480`,
       `/8: 480`, `/4: 128`, `/2: 64`, `/1: 32`) features with `SteerableSO2Stem3D`
       (`InstanceNorm`) + `EB-Phys3`, with verified isotropic RoPE parity (both smooth
       96^3/128^3 cylindrical warp embedding AND physical-pitch RoPE rescaling).

Design Invariants:
  - Strictly float32 for all physics barriers, reductions, FFT/orientation tensors, and
    competitive softmax accumulators; full float16 / bfloat16 AMP safety for neural modules.
  - Strictly respects `layers = [-8..+8]` where `d < 0` steps outward toward the recto / air /
    pressed neighbor verso side and `d > 0` steps inward into the target papyrus core / verso.
  - Zero toy/synthetic ink accuracy claims: built-in verification strictly checks operator
    mathematics, pressed-seam geometry, equivariance, RoPE parity, memory, and AMP hygiene.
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
    """Accept ScrollAnchorStats, AnchorTuple, dict, or (tau_otsu, sigma_global) tuple."""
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


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _np_softmax(x: np.ndarray, axis: int = 0) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - m, -60.0, 0.0))
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


def _gaussian_1d_np(sigma: float, order: int = 0, truncate: float = 3.0) -> np.ndarray:
    if sigma <= 1e-4:
        return np.array([1.0 if order == 0 else 0.0], dtype=np.float32)
    r = max(1, int(math.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= np.sum(g)
    if order == 0:
        k = g
    elif order == 1:
        k = -(x / (sigma ** 2)) * g
    elif order == 2:
        k = ((x ** 2 - sigma ** 2) / (sigma ** 4)) * g
        k -= np.mean(k)
    elif order == 3:
        k = -((x ** 3 - 3.0 * (sigma ** 2) * x) / (sigma ** 6)) * g
        k -= np.mean(k)
    else:
        raise ValueError(f"Unsupported Gaussian derivative order: {order}")
    return k.astype(np.float32)


def _conv1d_along_d_np(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Fast 1D convolution along axis=0 of [D, H, W] with edge replication."""
    return ndimage.convolve1d(arr, kernel[::-1], axis=0, mode="nearest").astype(np.float32)


# =============================================================================
# 1. Challenge 3A (Part 1): Per-Sheet Zero-Air-Gap Pressed-Seam Normal-Ray Gate
# =============================================================================

@dataclass
class PressedSeamSlabProfile:
    """Diagnostics & outputs of per-sheet zero-air-gap pressed-seam analysis (all float32)."""
    prob_3d_dhw: np.ndarray         # [D, H, W] lifted 3D ink probability slab
    gate_dhw: np.ndarray            # [D, H, W] peak-normalized recto gate in [0, 1]
    log_trans_dhw: np.ndarray       # [D, H, W] <= 0 pressed-seam + air log-transmittance
    c_peak_hw: np.ndarray           # [H, W] continuous refined recto peak index in [0, D-1]
    air_prob_dhw: np.ndarray        # [D, H, W] open-air probability in (0, 1)
    valley_seam_dhw: np.ndarray     # [D, H, W] zero-air-gap concave-up seam score in [0, 1]
    fiber_jump_dhw: np.ndarray      # [D, H, W] coherence-gated orthogonal weave flip in [0, 1]
    coherence_dhw: np.ndarray       # [D, H, W] local 2-fold weave coherence in [0, 1]


def compute_depth_weave_jump_np(
    ct_slab_dhw: np.ndarray,
    c_peak_hw: np.ndarray,
    sigma_bp_lo: float = 0.9,
    sigma_bp_hi: float = 3.2,
    sigma_coh: float = 5.5,
    coh_thresh: float = 0.22,
    coh_slope: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute depth-resolved 2-fold papyrus fiber-orientation jump score `fiber_jump_dhw` in [0, 1]
    and local 2-fold weave coherence `coherence_dhw` in [0, 1] along normal slab [D, H, W].

    Physics:
      A single papyrus sheet transitions from recto fibers (angle theta_R near d = 0..+2) to
      orthogonal verso fibers (theta_R + 90 deg) deep inside (d = +5..+8). At a ZERO-AIR-GAP
      pressed contact where sheet k's recto touches adjacent inner wrap k+1's verso at d < 0,
      the 2-fold orientation vector Q2(d) = <(gx + i gy)^2> flips sign immediately:
          Re(Q2(d) * conj(Q2_ref)) / (|Q2(d)| |Q2_ref|) = cos(2 * Delta_theta) -> -1.0!
      Because this uses the 2-fold (m=2) harmonic rather than 4-fold (m=4), 90-deg jumps give
      maximal negative correlation (-1.0) even with ZERO air gap and ZERO CT intensity dip.
      Smooth coherence gating ensures low-texture / blurred / blank regions emit 0.0 (safe).
    """
    x = np.asarray(ct_slab_dhw, dtype=np.float32)
    D, H, W = x.shape

    # 1. Lateral DoG bandpass isolating physical fiber wavelengths (~4-20 px)
    bp = (
        ndimage.gaussian_filter(x, sigma=(0.0, sigma_bp_lo, sigma_bp_lo), mode="nearest")
        - ndimage.gaussian_filter(x, sigma=(0.0, sigma_bp_hi, sigma_bp_hi), mode="nearest")
    )

    # 2. Lateral gradients -> 2-fold complex structure tensor components
    gy = ndimage.sobel(bp, axis=1, mode="nearest") * 0.25
    gx = ndimage.sobel(bp, axis=2, mode="nearest") * 0.25
    j_re = gx * gx - gy * gy
    j_im = 2.0 * gx * gy
    e_tot = gx * gx + gy * gy

    # 3. Spatial coherence window (~50 um = 5.5 px, averaging ~3-5 fiber periods)
    q_re = ndimage.gaussian_filter(j_re, sigma=(0.0, sigma_coh, sigma_coh), mode="nearest")
    q_im = ndimage.gaussian_filter(j_im, sigma=(0.0, sigma_coh, sigma_coh), mode="nearest")
    e_sm = ndimage.gaussian_filter(e_tot, sigma=(0.0, sigma_coh, sigma_coh), mode="nearest")

    q_mag = np.sqrt(q_re * q_re + q_im * q_im + 1e-12)
    coherence = np.clip(q_mag / (e_sm + 1e-6), 0.0, 1.0).astype(np.float32)

    # 4. Reference recto fiber orientation anchored softly at [c_peak, c_peak + 1]
    d_idx = np.arange(D, dtype=np.float32)[:, None, None]
    c_ref = c_peak_hw[None, :, :]
    # Anchor slightly into the recto side of the target sheet (d - c in [0.0, 1.5])
    w_ref = np.exp(-0.5 * ((d_idx - (c_ref + 0.5)) / 0.85) ** 2)
    w_ref /= np.maximum(np.sum(w_ref, axis=0, keepdims=True), 1e-6)
    ref_re = np.sum(w_ref * q_re, axis=0, keepdims=True)
    ref_im = np.sum(w_ref * q_im, axis=0, keepdims=True)
    ref_e = np.sum(w_ref * e_sm, axis=0, keepdims=True)
    ref_mag = np.sqrt(ref_re * ref_re + ref_im * ref_im + 1e-12)
    ref_coh = np.clip(ref_mag / (ref_e + 1e-6), 0.0, 1.0)

    # 5. Cosine of 2 * Delta_theta in [-1, +1]; orthogonal 90-deg flip gives -1
    cos2_dtheta = (q_re * ref_re + q_im * ref_im) / (q_mag * ref_mag + 1e-8)
    cos2_dtheta = np.clip(cos2_dtheta, -1.0, 1.0)

    # 6. Geometric-mean coherence gate -> 0 whenever either slice lacks strong fiber texture
    pair_coh = np.sqrt(np.maximum(coherence * ref_coh, 0.0))
    coh_gate = pair_coh * _np_sigmoid(coh_slope * (pair_coh - coh_thresh))
    # Only flag orthogonal flips (cos2 < 0); strictly confined to recto/outward side (d < c)
    # because stepping deep into d > c eventually reaches the target sheet's OWN verso!
    outward_mask = _np_sigmoid(-2.5 * (d_idx - (c_ref - 0.5)))
    fiber_jump = np.clip(coh_gate * np.maximum(0.0, -cos2_dtheta) * outward_mask, 0.0, 1.0)
    return fiber_jump.astype(np.float32), coherence


def backproject_slab_recto_3d(
    prob_2d_hw: np.ndarray,
    ct_slab_dhw: np.ndarray,
    anchors: Any = None,
    mode: Literal["pressed_seam", "band_hessian", "extrude"] = "pressed_seam",
    recto_side: Literal["neg", "pos"] = "neg",
    layers: Optional[np.ndarray] = None,
    sigma_recto_decay: float = 0.85,
    sigma_verso_decay: float = 1.10,
    beta_recto: float = 3.5,
    beta_verso: float = 2.0,
    gamma_air: float = 2.6,
    valley_weight: float = 0.85,
    fiber_weight: float = 0.75,
    use_fiber_jump: bool = True,
    band_half_width: int = 2,
    core_pap_offset_sig: float = 0.25,
    core_pap_floor: float = 0.0,
    support_range: Tuple[float, float] = (-3.0, 4.0),
    return_profile: bool = False,
) -> Union[np.ndarray, PressedSeamSlabProfile]:
    """
    Drop-in upgraded `backproject_slab_recto_3d` compatible with `src/vesuvius_lab/crop3d_adapter.py`.

    Lifts a 2D recto ink probability map `(H, W)` into a 3D normal slab `(D, H, W)` (default
    `D = 17`, `layers = [-8..+8]` with `d < 0` outward toward recto/air/neighbor verso and
    `d > 0` inward into the target papyrus core/verso).

    Modes:
      - `"pressed_seam"` (Turn-3 WINNER): Combines asymmetric recto-protected peak locking,
        signed Paganin boundary polarity, zero-air-gap concave-up seam valley detection,
        coherence-gated depth-resolved orthogonal fiber-angle jump `Delta theta(d)`, exact
        O(D) midpoint-cumsum geodesic barrier, and peak-normalized asymmetric decay.
      - `"band_hessian"` (Wave-2 baseline): `|d - c| <= 2` flat band around local Hessian peak.
      - `"extrude"` (Standard baseline): flat `d in [-1..+2]` extrusion.
    """
    p2d = np.asarray(prob_2d_hw, dtype=np.float32)
    slab = np.asarray(ct_slab_dhw, dtype=np.float32)
    if slab.ndim != 3:
        raise ValueError(f"Expected ct_slab_dhw shape (D, H, W), got {slab.shape}")
    D, H, W = slab.shape
    if p2d.shape != (H, W):
        raise ValueError(f"prob_2d_hw shape {p2d.shape} does not match slab spatial {(H, W)}")

    anc = _extract_anchors(anchors)
    tau, sig = anc.tau_otsu, anc.sigma_global
    if layers is None:
        layers_arr = np.arange(D, dtype=np.float32) - 0.5 * (D - 1)
    else:
        layers_arr = np.asarray(layers, dtype=np.float32)
        assert layers_arr.shape == (D,)
    z0_idx = int(np.argmin(np.abs(layers_arr)))

    # Canonical orientation: flip internally if recto_side == "pos" so d < 0 is ALWAYS recto/air
    flipped = (recto_side == "pos")
    x = slab[::-1].copy() if flipped else slab
    z0 = (D - 1 - z0_idx) if flipped else z0_idx

    if mode == "extrude":
        d_rel = np.arange(D, dtype=np.float32)[:, None, None] - float(z0)
        gate = ((d_rel >= -1.0) & (d_rel <= 2.0)).astype(np.float32)
        gate = np.broadcast_to(gate, (D, H, W)).copy()
        if flipped:
            gate = gate[::-1].copy()
        prob_3d = p2d[None, :, :] * gate
        if not return_profile:
            return prob_3d
        return PressedSeamSlabProfile(
            prob_3d_dhw=prob_3d,
            gate_dhw=gate,
            log_trans_dhw=np.zeros((D, H, W), dtype=np.float32),
            c_peak_hw=np.full((H, W), float(z0_idx), dtype=np.float32),
            air_prob_dhw=np.zeros((D, H, W), dtype=np.float32),
            valley_seam_dhw=np.zeros((D, H, W), dtype=np.float32),
            fiber_jump_dhw=np.zeros((D, H, W), dtype=np.float32),
            coherence_dhw=np.zeros((D, H, W), dtype=np.float32),
        )

    # 1. Mild lateral smoothing to suppress shot noise while preserving normal gradients
    x_sm = ndimage.gaussian_filter(x, sigma=(0.0, 1.0, 1.0), mode="nearest").astype(np.float32)
    temp = max(0.35 * sig, 2.0)
    tau_valley = tau + 0.25 * sig
    tau_core = tau + float(core_pap_offset_sig) * sig
    sup_lo, sup_hi = float(support_range[0]), float(support_range[1])
    a_air = _np_sigmoid((tau_valley - x_sm) / temp).astype(np.float32)

    # Normal Gaussian derivatives along d (d < 0 outward/recto, d > 0 inward/verso)
    k_d1 = _gaussian_1d_np(1.0, order=1)
    k_d2 = _gaussian_1d_np(1.0, order=2)
    k_d3 = _gaussian_1d_np(1.15, order=3)
    id1 = _conv1d_along_d_np(x_sm, k_d1)      # dI/dd (> 0 entering target sheet from recto/air)
    id2 = _conv1d_along_d_np(x_sm, k_d2)      # d^2I/dd^2 (< 0 at bright sheet crest; > 0 at seam valley!)
    id3 = _conv1d_along_d_np(x_sm, k_d3)      # d^3I/dd^3 (asymmetric Paganin relief inflection)
    neg_hess = np.maximum(0.0, -id2) / sig    # positive sheet-ridge Hessian score

    if mode == "band_hessian":
        # Reproduces Wave-2 decoupled band_hessian: symmetric peak within [-2, +2], flat |d - c| <= 2
        k_lo = max(0, z0 - 2)
        k_hi = min(D - 1, z0 + 2)
        win = neg_hess[k_lo : k_hi + 1] + 0.35 * ((x_sm[k_lo : k_hi + 1] - tau) / sig)
        c_local = np.argmax(win, axis=0) + k_lo
        d_grid = np.arange(D, dtype=np.float32)[:, None, None]
        in_band = (np.abs(d_grid - c_local[None, :, :]) <= float(band_half_width)).astype(np.float32)
        # Peak-normalized recto gate (flat inside |d-c|<=2, attenuated only by a_air)
        raw_g = in_band * (1.0 - a_air)
        peak_g = np.maximum(np.max(raw_g, axis=0, keepdims=True), 1e-6)
        core_pap = (np.max(x_sm[k_lo : k_hi + 1], axis=0, keepdims=True) > tau).astype(np.float32)
        gate = np.clip((raw_g / peak_g) * core_pap, 0.0, 1.0).astype(np.float32)
        if flipped:
            gate = gate[::-1].copy()
            c_out = (D - 1) - c_local.astype(np.float32)
        else:
            c_out = c_local.astype(np.float32)
        prob_3d = p2d[None, :, :] * gate
        if not return_profile:
            return prob_3d
        return PressedSeamSlabProfile(
            prob_3d_dhw=prob_3d,
            gate_dhw=gate,
            log_trans_dhw=np.log(np.clip(1.0 - a_air, 1e-6, 1.0)).astype(np.float32),
            c_peak_hw=c_out,
            air_prob_dhw=a_air[::-1].copy() if flipped else a_air,
            valley_seam_dhw=np.zeros((D, H, W), dtype=np.float32),
            fiber_jump_dhw=np.zeros((D, H, W), dtype=np.float32),
            coherence_dhw=np.zeros((D, H, W), dtype=np.float32),
        )

    # -------------------------------------------------------------------------
    # Turn-3 `pressed_seam` Mode
    # -------------------------------------------------------------------------
    # 2. Asymmetric recto-protected peak localization c_peak in [z0 - 1, z0 + 2]
    #    Uses both sheet-crest Hessian (-d2I/dd2), intensity above tau, AND signed Paganin
    #    entry polarity (positive dI/dd on the d-1 side -> genuine recto edge, NOT neighbor verso!)
    k_lo = max(0, z0 - 1)
    k_hi = min(D - 1, z0 + 2)
    k_idx = np.arange(k_lo, k_hi + 1, dtype=np.float32)[:, None, None]
    k_rel = k_idx - float(z0)
    # Stronger quadratic tether against stepping into d < 0 (neighbor side!)
    k_pen = np.where(k_rel < 0.0, 0.75 * (k_rel ** 2), 0.18 * (k_rel ** 2))
    # Signed Paganin phase-fringe dipole score: entering sheet from recto/air has id1 > 0 at d-1
    # and concave-down crest (-id2 > 0) at d, with positive third-derivative inflection at recto face
    id1_prev = np.concatenate([id1[0:1], id1[:-1]], axis=0)
    paganin_polarity = (
        0.35 * np.maximum(0.0, id1_prev / sig) * np.maximum(0.0, neg_hess)
        + 0.12 * np.tanh(id3 / (sig + 1e-6))
    )
    core_logits = (
        0.75 * ((x_sm[k_lo : k_hi + 1] - tau) / sig)
        + 0.65 * neg_hess[k_lo : k_hi + 1]
        + paganin_polarity[k_lo : k_hi + 1]
        - k_pen
    )
    w_core = _np_softmax(core_logits, axis=0)
    c_peak = np.sum(w_core * k_idx, axis=0).astype(np.float32)               # [H, W]
    i_core = np.sum(w_core * x_sm[k_lo : k_hi + 1], axis=0, keepdims=True)  # [1, H, W]
    tau_core = tau + float(core_pap_offset_sig) * sig
    core_is_pap = _np_sigmoid((i_core - tau_core) / temp).astype(np.float32)
    core_gate = (float(core_pap_floor) + (1.0 - float(core_pap_floor)) * core_is_pap).astype(np.float32)

    # 3. Zero-Air-Gap Pressed-Seam Concave-Up Valley Detector (fires even when I >> tau_otsu!)
    #    Detects BOTH bilateral density dips (scales r=1, 2) AND positive concave-up curvature
    #    (d^2I/dd^2 > 0) flanked by opposing normal gradients (id1(d-1) < 0 and id1(d+1) > 0).
    x_m1 = np.concatenate([x_sm[0:1], x_sm[:-1]], axis=0)
    x_p1 = np.concatenate([x_sm[1:], x_sm[-1:]], axis=0)
    x_m2 = np.concatenate([x_sm[0:1], x_sm[0:1], x_sm[:-2]], axis=0)
    x_p2 = np.concatenate([x_sm[2:], x_sm[-1:], x_sm[-1:]], axis=0)
    bilat_dip_1 = np.maximum(0.0, np.minimum(x_m1, x_p1) - x_sm) / sig
    bilat_dip_2 = np.maximum(0.0, np.minimum(x_m2, x_p2) - x_sm) / sig
    bilat_dip = np.maximum(bilat_dip_1, 0.85 * bilat_dip_2)

    # Concave-up curvature + opposing-gradient dipole signature across a pressed sheet contact
    id1_m1 = np.concatenate([id1[0:1], id1[:-1]], axis=0)
    id1_p1 = np.concatenate([id1[1:], id1[-1:]], axis=0)
    opposing_grad = np.maximum(0.0, -id1_m1 / sig) * np.maximum(0.0, id1_p1 / sig)
    concave_up = np.maximum(0.0, id2) / sig

    # Combine into smooth [0, 1] pressed-seam opacity (only active when core is papyrus)
    # Calibrated so a subtle 0.30*sigma_g contact dip gives a_valley ~ 0.60, flat interior gives ~0.0
    seam_signal = 2.6 * bilat_dip + 1.1 * concave_up + 1.4 * np.sqrt(opposing_grad + 1e-8)
    # Suppress tiny noise (< 0.25) so intact sheet interiors stay completely clear
    a_valley = core_is_pap * _np_sigmoid(4.5 * (seam_signal - 0.55)) * (seam_signal > 0.20)
    a_valley = np.clip(a_valley, 0.0, 1.0).astype(np.float32)

    # Also detect a second distinct papyrus peak on the d < c side even when the valley is narrow:
    # if id1 < -0.25*sig on d < c - 0.5, intensity is RISING as we move further outward -> neighbor sheet!
    d_grid = np.arange(D, dtype=np.float32)[:, None, None]
    d_signed = d_grid - c_peak[None, :, :]  # < 0 on recto/neighbor side, > 0 into verso
    outward_rise = _np_sigmoid(-3.0 * (d_signed + 0.75)) * _np_sigmoid(5.0 * ((-id1 / sig) - 0.22))
    a_valley = np.clip(1.0 - (1.0 - a_valley) * (1.0 - 0.70 * outward_rise), 0.0, 1.0).astype(np.float32)

    # 4. Coherence-Gated Depth-Resolved Orthogonal Fiber-Angle Jump (Zero-Density-Dip Cue!)
    if use_fiber_jump and H >= 8 and W >= 8:
        a_fiber, coherence = compute_depth_weave_jump_np(x, c_peak)
    else:
        a_fiber = np.zeros((D, H, W), dtype=np.float32)
        coherence = np.zeros((D, H, W), dtype=np.float32)

    # 5. Unified Geodesic Opacity a_tot in [0, 1] + Exact O(D) Midpoint-Cumsum Barrier
    a_tot = 1.0 - (1.0 - a_air) * (1.0 - valley_weight * a_valley) * (1.0 - fiber_weight * a_fiber)
    a_tot = np.clip(a_tot, 0.0, 1.0).astype(np.float32)

    A_incl = np.cumsum(a_tot, axis=0)
    A_mid = A_incl - 0.5 * a_tot
    # Evaluate exact midpoint barrier from every anchor k in [k_lo..k_hi], averaged by w_core
    A_mid_k = A_mid[k_lo : k_hi + 1]   # [K, H, W]
    a_k = a_tot[k_lo : k_hi + 1]       # [K, H, W]
    diff = np.abs(A_mid[None, :, :, :] - A_mid_k[:, None, :, :])          # [K, D, H, W]
    end_half = 0.5 * (a_tot[None, :, :, :] + a_k[:, None, :, :])
    B_zk = np.maximum(0.0, diff - end_half)
    barrier_dist = np.sum(w_core[:, None, :, :] * B_zk, axis=0).astype(np.float32)  # [D, H, W]

    # Direct local seam/fiber attenuation ON the pressed-neighbor voxel itself (for d <= c - 1)
    # Midpoint cumsum leaves the immediate barrier voxel itself unpenalized (protecting d = -1
    # Paganin air-fringe); however, if a voxel at d <= c - 1 is ALREADY in orthogonal neighbor
    # fibers (a_fiber > 0.35) or rising into a neighbor sheet (outward_rise > 0.5), penalize it!
    local_nbr_pen = (
        1.6 * a_fiber * _np_sigmoid(-3.0 * (d_signed + 0.75))
        + 1.2 * outward_rise * (1.0 - a_air)
    )

    is_recto_side = _np_sigmoid(-2.5 * d_signed)
    beta_eff = is_recto_side * beta_recto + (1.0 - is_recto_side) * beta_verso
    barrier_excess = np.maximum(0.0, barrier_dist - 0.25)

    # Thickness-invariant air-spill suppression: preserves immediate 1-vx Paganin air relief fringe
    # touching the target sheet (barrier_dist ~ 0, |d_signed| <= 1.2), crushes deep air!
    in_deep_air = _np_sigmoid(6.0 * (barrier_dist - 0.45))
    far_from_recto = _np_sigmoid(4.0 * (np.abs(d_signed) - 1.35))
    air_spill_gate = a_air * (1.0 - core_is_pap * (1.0 - np.maximum(in_deep_air, far_from_recto)))

    log_trans = -(beta_eff * barrier_excess + gamma_air * air_spill_gate + local_nbr_pen)
    log_trans = np.clip(log_trans, -20.0, 0.0).astype(np.float32)
    trans = np.exp(log_trans)

    # 6. Asymmetric Peak-Locked Distance Decay (replaces Wave-2 flat |d - c| <= 2!)
    d_neg = np.maximum(0.0, -d_signed)
    d_pos = np.maximum(0.0, d_signed)
    asym_decay = np.exp(
        -0.5 * (d_neg / sigma_recto_decay) ** 2 - 0.5 * (d_pos / sigma_verso_decay) ** 2
    ).astype(np.float32)

    # Hard support guard outside support_range (default [-3, +4]) relative to c_peak so far wraps never leak
    sup_lo, sup_hi = float(support_range[0]), float(support_range[1])
    support_mask = ((d_signed >= sup_lo) & (d_signed <= sup_hi)).astype(np.float32)

    raw_gate = asym_decay * trans * (1.0 - 0.85 * a_air) * support_mask
    # Peak-normalize within target sheet support so max_d gate(d) == 1.0 on papyrus -> preserves bandmax4!
    peak_val = np.maximum(np.max(raw_gate, axis=0, keepdims=True), 1e-6)
    gate = np.clip((raw_gate / peak_val) * core_gate, 0.0, 1.0).astype(np.float32)

    if flipped:
        gate = gate[::-1].copy()
        log_trans = log_trans[::-1].copy()
        a_air = a_air[::-1].copy()
        a_valley = a_valley[::-1].copy()
        a_fiber = a_fiber[::-1].copy()
        coherence = coherence[::-1].copy()
        c_peak = (D - 1.0) - c_peak

    prob_3d = (p2d[None, :, :] * gate).astype(np.float32)
    if not return_profile:
        return prob_3d
    return PressedSeamSlabProfile(
        prob_3d_dhw=prob_3d,
        gate_dhw=gate,
        log_trans_dhw=log_trans,
        c_peak_hw=c_peak,
        air_prob_dhw=a_air,
        valley_seam_dhw=a_valley,
        fiber_jump_dhw=a_fiber,
        coherence_dhw=coherence,
    )


# =============================================================================
# 2. Challenge 3A (Part 2): Joint K-Sheet Competitive 3D Voxel Attribution
# =============================================================================

@dataclass
class CompetitiveSplatResult:
    """Outputs & diagnostics of joint K-sheet competitive 3D voxel splatting."""
    vol_3d: np.ndarray              # [Z, Y, X] float32 attributed 3D ink probability in [0, 1]
    owner_sheet_3d: np.ndarray      # [Z, Y, X] int16 winning sheet index (-1 for unowned/air)
    owner_authority_3d: np.ndarray  # [Z, Y, X] float32 max sheet log-authority S_max
    active_voxels: int
    n_sheets_total: int
    n_sheets_ink_free: int


def _scatter_max_3d(
    dst_flat: np.ndarray,
    idx_flat: np.ndarray,
    vals_flat: np.ndarray,
) -> None:
    """In-place vectorized max scatter into flattened 3D volume."""
    np.maximum.at(dst_flat, idx_flat, vals_flat)


def _scatter_add_3d(
    dst_flat: np.ndarray,
    idx_flat: np.ndarray,
    vals_flat: np.ndarray,
) -> None:
    """In-place vectorized sum scatter into flattened 3D volume."""
    np.add.at(dst_flat, idx_flat, vals_flat)


@torch.no_grad()
def _gaussian_blur2d_torch(x_kdhw: torch.Tensor, sigma: float, truncate: float = 4.0) -> torch.Tensor:
    """Exact PyTorch equivalent of `scipy.ndimage.gaussian_filter(x, (0, sigma, sigma), mode='nearest')`."""
    if sigma <= 1e-4:
        return x_kdhw
    k_np = _gaussian_1d_np(float(sigma), order=0, truncate=float(truncate))
    r = k_np.size // 2
    k = torch.from_numpy(k_np).to(device=x_kdhw.device, dtype=torch.float32)
    K, D, H, W = x_kdhw.shape
    y = x_kdhw.reshape(K * D, 1, H, W)
    y = F.pad(y, (r, r, 0, 0), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, 1, -1))
    y = F.pad(y, (0, 0, r, r), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, -1, 1))
    return y.reshape(K, D, H, W)


@torch.no_grad()
def _conv1d_along_d_torch(x_kdhw: torch.Tensor, kernel_np: np.ndarray) -> torch.Tensor:
    """Exact PyTorch equivalent of `scipy.ndimage.convolve1d(arr, kernel[::-1], axis=0, mode='nearest')`."""
    r = kernel_np.size // 2
    k = torch.from_numpy(np.ascontiguousarray(kernel_np, dtype=np.float32)).to(device=x_kdhw.device)
    y = x_kdhw.unsqueeze(1)  # [K, 1, D, H, W]
    if r > 0:
        y = F.pad(y, (0, 0, 0, 0, r, r), mode="replicate")
    y = F.conv3d(y, k.view(1, 1, -1, 1, 1))
    return y.squeeze(1)


@torch.no_grad()
def _sobel_xy_torch(bp_kdhw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch equivalent of 3D `scipy.ndimage.sobel(bp, axis=1|2, mode='nearest') * 0.25`."""
    K, D, H, W = bp_kdhw.shape
    # scipy.ndimage.sobel on a 3D [D, H, W] array applies [1, 2, 1] smoothing along axis=0 (D) too.
    kd = torch.tensor([1.0, 2.0, 1.0], device=bp_kdhw.device, dtype=torch.float32).view(1, 1, 3, 1, 1)
    yd = F.conv3d(F.pad(bp_kdhw.unsqueeze(1), (0, 0, 0, 0, 1, 1), mode="replicate"), kd).squeeze(1)
    y = yd.reshape(K * D, 1, H, W)
    yp = F.pad(y, (1, 1, 1, 1), mode="replicate")
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=bp_kdhw.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) * 0.25
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=bp_kdhw.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) * 0.25
    gy = F.conv2d(yp, ky).reshape(K, D, H, W)
    gx = F.conv2d(yp, kx).reshape(K, D, H, W)
    return gy, gx


@torch.no_grad()
def backproject_slabs_batch_torch(
    slabs_k_dhw: Union[Sequence[np.ndarray], np.ndarray, torch.Tensor],
    anchors: Any = None,
    *,
    recto_side: Literal["neg", "pos"] = "neg",
    layers: Optional[np.ndarray] = None,
    sigma_recto_decay: float = 0.85,
    sigma_verso_decay: float = 1.10,
    beta_recto: float = 3.5,
    beta_verso: float = 2.0,
    gamma_air: float = 2.6,
    valley_weight: float = 0.85,
    fiber_weight: float = 0.75,
    use_fiber_jump: bool = True,
    core_pap_offset_sig: float = 0.25,
    core_pap_floor: float = 0.0,
    support_range: Tuple[float, float] = (-3.0, 4.0),
    chunk_size: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU/CPU PyTorch pressed-seam normal-ray profile matching `backproject_slab_recto_3d(mode='pressed_seam')`.

    Processes `K` normal CT slabs `[K, D, H, W]` in memory-bounded chunks and returns
    `(gate_kdhw, log_trans_kdhw, c_peak_khw)` on `device` (all `float32`).
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(slabs_k_dhw, torch.Tensor):
        slabs_t = slabs_k_dhw.to(device=dev, dtype=torch.float32)
    else:
        arr_np = np.stack([np.asarray(s, dtype=np.float32) for s in slabs_k_dhw], axis=0)
        slabs_t = torch.from_numpy(np.ascontiguousarray(arr_np)).to(device=dev, dtype=torch.float32)

    K, D, H, W = slabs_t.shape
    anc = _extract_anchors(anchors)
    tau, sig = float(anc.tau_otsu), float(anc.sigma_global)
    if layers is None:
        layers_arr = np.arange(D, dtype=np.float32) - 0.5 * (D - 1)
    else:
        layers_arr = np.asarray(layers, dtype=np.float32)
    z0_idx = int(np.argmin(np.abs(layers_arr)))
    flipped = recto_side == "pos"
    z0 = (D - 1 - z0_idx) if flipped else z0_idx

    k_d1 = _gaussian_1d_np(1.0, order=1)
    k_d2 = _gaussian_1d_np(1.0, order=2)
    k_d3 = _gaussian_1d_np(1.15, order=3)
    k_lo = max(0, z0 - 1)
    k_hi = min(D - 1, z0 + 2)
    k_idx = torch.arange(k_lo, k_hi + 1, device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    k_rel = k_idx - float(z0)
    k_pen = torch.where(k_rel < 0.0, 0.75 * (k_rel ** 2), 0.18 * (k_rel ** 2))
    d_grid = torch.arange(D, device=dev, dtype=torch.float32).view(1, D, 1, 1)
    temp = max(0.35 * sig, 2.0)
    tau_valley = tau + 0.25 * sig
    tau_core = tau + float(core_pap_offset_sig) * sig
    sup_lo, sup_hi = float(support_range[0]), float(support_range[1])

    gates_out = torch.empty((K, D, H, W), device=dev, dtype=torch.float32)
    logt_out = torch.empty((K, D, H, W), device=dev, dtype=torch.float32)
    cpeak_out = torch.empty((K, H, W), device=dev, dtype=torch.float32)

    step = max(1, int(chunk_size))
    with torch.backends.cudnn.flags(allow_tf32=False):
        for i0 in range(0, K, step):
            i1 = min(K, i0 + step)
            x = torch.flip(slabs_t[i0:i1], dims=[1]) if flipped else slabs_t[i0:i1]
            x_sm = _gaussian_blur2d_torch(x, 1.0)
            a_air = torch.sigmoid(((tau_valley - x_sm) / temp).clamp(-40.0, 40.0))

            id1 = _conv1d_along_d_torch(x_sm, k_d1)
            id2 = _conv1d_along_d_torch(x_sm, k_d2)
            id3 = _conv1d_along_d_torch(x_sm, k_d3)
            neg_hess = F.relu(-id2) / sig

            id1_prev = torch.cat([id1[:, 0:1], id1[:, :-1]], dim=1)
            paganin_polarity = (
                0.35 * F.relu(id1_prev / sig) * neg_hess
                + 0.12 * torch.tanh(id3 / (sig + 1e-6))
            )
            core_logits = (
                0.75 * ((x_sm[:, k_lo : k_hi + 1] - tau) / sig)
                + 0.65 * neg_hess[:, k_lo : k_hi + 1]
                + paganin_polarity[:, k_lo : k_hi + 1]
                - k_pen
            )
            w_core = F.softmax(core_logits, dim=1)
            c_peak = (w_core * k_idx).sum(dim=1)  # [B, H, W]
            i_core = (w_core * x_sm[:, k_lo : k_hi + 1]).sum(dim=1, keepdim=True)
            core_is_pap = torch.sigmoid(((i_core - tau_core) / temp).clamp(-40.0, 40.0))
            core_gate = float(core_pap_floor) + (1.0 - float(core_pap_floor)) * core_is_pap

            x_m1 = torch.cat([x_sm[:, 0:1], x_sm[:, :-1]], dim=1)
            x_p1 = torch.cat([x_sm[:, 1:], x_sm[:, -1:]], dim=1)
            x_m2 = torch.cat([x_sm[:, 0:1], x_sm[:, 0:1], x_sm[:, :-2]], dim=1)
            x_p2 = torch.cat([x_sm[:, 2:], x_sm[:, -1:], x_sm[:, -1:]], dim=1)
            bilat_dip_1 = F.relu(torch.minimum(x_m1, x_p1) - x_sm) / sig
            bilat_dip_2 = F.relu(torch.minimum(x_m2, x_p2) - x_sm) / sig
            bilat_dip = torch.maximum(bilat_dip_1, 0.85 * bilat_dip_2)

            id1_m1 = torch.cat([id1[:, 0:1], id1[:, :-1]], dim=1)
            id1_p1 = torch.cat([id1[:, 1:], id1[:, -1:]], dim=1)
            opposing_grad = F.relu(-id1_m1 / sig) * F.relu(id1_p1 / sig)
            concave_up = F.relu(id2) / sig

            seam_signal = 2.6 * bilat_dip + 1.1 * concave_up + 1.4 * torch.sqrt(opposing_grad + 1e-8)
            a_valley = (
                core_is_pap
                * torch.sigmoid((4.5 * (seam_signal - 0.55)).clamp(-40.0, 40.0))
                * (seam_signal > 0.20).to(torch.float32)
            ).clamp(0.0, 1.0)

            d_signed = d_grid - c_peak.unsqueeze(1)
            outward_rise = torch.sigmoid((-3.0 * (d_signed + 0.75)).clamp(-40.0, 40.0)) * torch.sigmoid(
                (5.0 * ((-id1 / sig) - 0.22)).clamp(-40.0, 40.0)
            )
            a_valley = (1.0 - (1.0 - a_valley) * (1.0 - 0.70 * outward_rise)).clamp(0.0, 1.0)

            if use_fiber_jump and H >= 8 and W >= 8:
                bp = _gaussian_blur2d_torch(x, 0.9) - _gaussian_blur2d_torch(x, 3.2)
                gy, gx = _sobel_xy_torch(bp)
                j_re = gx * gx - gy * gy
                j_im = 2.0 * gx * gy
                e_tot = gx * gx + gy * gy
                q_re = _gaussian_blur2d_torch(j_re, 5.5)
                q_im = _gaussian_blur2d_torch(j_im, 5.5)
                e_sm = _gaussian_blur2d_torch(e_tot, 5.5)
                q_mag = torch.sqrt(q_re * q_re + q_im * q_im + 1e-12)
                coherence = (q_mag / (e_sm + 1e-6)).clamp(0.0, 1.0)

                w_ref = torch.exp(-0.5 * ((d_grid - (c_peak.unsqueeze(1) + 0.5)) / 0.85) ** 2)
                w_ref = w_ref / w_ref.sum(dim=1, keepdim=True).clamp_min(1e-6)
                ref_re = (w_ref * q_re).sum(dim=1, keepdim=True)
                ref_im = (w_ref * q_im).sum(dim=1, keepdim=True)
                ref_e = (w_ref * e_sm).sum(dim=1, keepdim=True)
                ref_mag = torch.sqrt(ref_re * ref_re + ref_im * ref_im + 1e-12)
                ref_coh = (ref_mag / (ref_e + 1e-6)).clamp(0.0, 1.0)

                cos2_dtheta = ((q_re * ref_re + q_im * ref_im) / (q_mag * ref_mag + 1e-8)).clamp(-1.0, 1.0)
                pair_coh = torch.sqrt((coherence * ref_coh).clamp_min(0.0))
                coh_gate = pair_coh * torch.sigmoid((10.0 * (pair_coh - 0.22)).clamp(-40.0, 40.0))
                outward_mask = torch.sigmoid((-2.5 * (d_grid - (c_peak.unsqueeze(1) - 0.5))).clamp(-40.0, 40.0))
                a_fiber = (coh_gate * F.relu(-cos2_dtheta) * outward_mask).clamp(0.0, 1.0)
            else:
                a_fiber = torch.zeros_like(a_air)

            a_tot = (1.0 - (1.0 - a_air) * (1.0 - valley_weight * a_valley) * (1.0 - fiber_weight * a_fiber)).clamp(0.0, 1.0)
            A_incl = torch.cumsum(a_tot, dim=1)
            A_mid = A_incl - 0.5 * a_tot
            A_mid_k = A_mid[:, k_lo : k_hi + 1]  # [B, K_win, H, W]
            a_k = a_tot[:, k_lo : k_hi + 1]
            diff = torch.abs(A_mid.unsqueeze(1) - A_mid_k.unsqueeze(2))  # [B, K_win, D, H, W]
            end_half = 0.5 * (a_tot.unsqueeze(1) + a_k.unsqueeze(2))
            B_zk = F.relu(diff - end_half)
            barrier_dist = (w_core.unsqueeze(2) * B_zk).sum(dim=1)  # [B, D, H, W]

            local_nbr_pen = (
                1.6 * a_fiber * torch.sigmoid((-3.0 * (d_signed + 0.75)).clamp(-40.0, 40.0))
                + 1.2 * outward_rise * (1.0 - a_air)
            )
            is_recto_side = torch.sigmoid((-2.5 * d_signed).clamp(-40.0, 40.0))
            beta_eff = is_recto_side * beta_recto + (1.0 - is_recto_side) * beta_verso
            barrier_excess = F.relu(barrier_dist - 0.25)

            in_deep_air = torch.sigmoid((6.0 * (barrier_dist - 0.45)).clamp(-40.0, 40.0))
            far_from_recto = torch.sigmoid((4.0 * (d_signed.abs() - 1.35)).clamp(-40.0, 40.0))
            air_spill_gate = a_air * (1.0 - core_is_pap * (1.0 - torch.maximum(in_deep_air, far_from_recto)))

            log_trans = (-(beta_eff * barrier_excess + gamma_air * air_spill_gate + local_nbr_pen)).clamp(-20.0, 0.0)
            trans = torch.exp(log_trans)

            d_neg = F.relu(-d_signed)
            d_pos = F.relu(d_signed)
            asym_decay = torch.exp(-0.5 * (d_neg / sigma_recto_decay) ** 2 - 0.5 * (d_pos / sigma_verso_decay) ** 2)
            support_mask = ((d_signed >= sup_lo) & (d_signed <= sup_hi)).to(torch.float32)

            raw_gate = asym_decay * trans * (1.0 - 0.85 * a_air) * support_mask
            peak_val = raw_gate.amax(dim=1, keepdim=True).clamp_min(1e-6)
            gate = ((raw_gate / peak_val) * core_gate).clamp(0.0, 1.0)

            if flipped:
                gate = torch.flip(gate, dims=[1])
                log_trans = torch.flip(log_trans, dims=[1])
                c_peak = (D - 1.0) - c_peak

            gates_out[i0:i1] = gate
            logt_out[i0:i1] = log_trans
            cpeak_out[i0:i1] = c_peak

    return gates_out, logt_out, cpeak_out


@dataclass
class PreparedPressedSeamCube:
    """Precomputed CT-only competitive splatting weights for one 3D cube (reusable across readers)."""
    vol_shape: Tuple[int, int, int]
    device: torch.device
    sheet_entries: List[Dict[str, Any]]
    inv_den_flat: torch.Tensor
    deep_air_mult: Optional[torch.Tensor]


@torch.no_grad()
def prepare_pressed_seam_cube(
    pts_k: Sequence[np.ndarray] | np.ndarray,
    nrm_k: Sequence[np.ndarray] | np.ndarray,
    msk_k: Sequence[np.ndarray] | np.ndarray,
    stacks_np: Sequence[np.ndarray],
    raw_u8: np.ndarray,
    anchors: Any = None,
    *,
    band_3d: Optional[np.ndarray] = None,
    normal_3d: Optional[np.ndarray] = None,
    layers: Optional[np.ndarray] = None,
    splat_offsets: Tuple[int, int] = (-3, 3),
    tau_recto_comp: float = 0.65,
    tau_verso_comp: float = 1.05,
    beta_comp: float = 3.0,
    s_null_anchor: float = -3.0,
    band_weight: float = 0.65,
    normal_align_weight: float = 1.25,
    use_fiber_jump: bool = True,
    suppress_deep_air: bool = True,
    core_pap_offset_sig: float = 0.25,
    core_pap_floor: float = 0.0,
    sigma_recto_decay: float = 0.85,
    sigma_verso_decay: float = 1.10,
    support_range: Tuple[float, float] = (-3.0, 4.0),
    voxel_air_suppress: float = 0.0,
    device: Optional[Union[str, torch.device]] = None,
    precomputed_profiles: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> PreparedPressedSeamCube:
    """Precompute CT-only pressed-seam profiles and 2-pass competitive ownership weights on GPU/CPU."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vol_shape = tuple(int(s) for s in raw_u8.shape)
    Z, Y, X = vol_shape
    N_vox = Z * Y * X
    K = len(stacks_np)
    anc = _extract_anchors(anchors)

    if K == 0:
        return PreparedPressedSeamCube(
            vol_shape=vol_shape,
            device=dev,
            sheet_entries=[],
            inv_den_flat=torch.zeros(N_vox, device=dev, dtype=torch.float32),
            deep_air_mult=None,
        )

    D = int(stacks_np[0].shape[0])
    if layers is None:
        layers_arr = np.arange(D, dtype=np.float32) - 0.5 * (D - 1)
    else:
        layers_arr = np.asarray(layers, dtype=np.float32)
    z0_idx = float(np.argmin(np.abs(layers_arr)))
    off_lo, off_hi = int(splat_offsets[0]), int(splat_offsets[1])
    active_d_indices = np.where((layers_arr >= off_lo) & (layers_arr <= off_hi))[0]
    active_d_t = torch.from_numpy(active_d_indices).to(device=dev, dtype=torch.long)
    active_layers_t = torch.from_numpy(layers_arr[active_d_indices]).to(device=dev, dtype=torch.float32)

    if precomputed_profiles is not None:
        gates_all, logt_all, cpeak_all = (t.to(dev) for t in precomputed_profiles)
    else:
        gates_all, logt_all, cpeak_all = backproject_slabs_batch_torch(
            stacks_np,
            anchors=anc,
            recto_side="neg",
            layers=layers_arr,
            sigma_recto_decay=sigma_recto_decay,
            sigma_verso_decay=sigma_verso_decay,
            use_fiber_jump=use_fiber_jump,
            core_pap_offset_sig=core_pap_offset_sig,
            core_pap_floor=core_pap_floor,
            support_range=support_range,
            device=dev,
        )

    band_t = (
        torch.from_numpy(np.ascontiguousarray(band_3d, dtype=np.float32)).to(dev).clamp(0.0, 1.0)
        if band_3d is not None
        else None
    )
    norm_t = (
        torch.from_numpy(np.ascontiguousarray(normal_3d, dtype=np.float32)).to(dev)
        if normal_3d is not None
        else None
    )

    max_S_flat = torch.full((N_vox,), -1e9, device=dev, dtype=torch.float32)
    raw_entries: List[Dict[str, Any]] = []
    stride_z = Y * X

    for k in range(K):
        msk_np = np.asarray(msk_k[k], dtype=bool)
        if not np.any(msk_np):
            continue
        ys_np, xs_np = np.nonzero(msk_np)
        ys_t = torch.from_numpy(ys_np).to(device=dev, dtype=torch.long)
        xs_t = torch.from_numpy(xs_np).to(device=dev, dtype=torch.long)

        pts_t = torch.from_numpy(np.ascontiguousarray(pts_k[k], dtype=np.float32)).to(dev)
        nrm_t = torch.from_numpy(np.ascontiguousarray(nrm_k[k], dtype=np.float32)).to(dev)
        nrm_t = nrm_t / torch.linalg.norm(nrm_t, dim=-1, keepdim=True).clamp_min(1e-6)

        p_valid = pts_t[ys_t, xs_t]  # [M_k, 3]
        n_valid = nrm_t[ys_t, xs_t]  # [M_k, 3]
        c_layer = cpeak_all[k, ys_t, xs_t] - z0_idx  # [M_k]

        gate_act = gates_all[k].index_select(0, active_d_t)[:, ys_t, xs_t]  # [D_act, M_k]
        log_t_act = logt_all[k].index_select(0, active_d_t)[:, ys_t, xs_t]  # [D_act, M_k]

        d_signed = active_layers_t[:, None] - c_layer[None, :]
        d_neg = F.relu(-d_signed)
        d_pos = F.relu(d_signed)
        S_act = -0.5 * (d_neg / tau_recto_comp) ** 2 - 0.5 * (d_pos / tau_verso_comp) ** 2 + log_t_act

        coords = p_valid.unsqueeze(0) + active_layers_t[:, None, None] * n_valid.unsqueeze(0)  # [D_act, M_k, 3]
        D_act, M_k = gate_act.shape
        iz = torch.round(coords[..., 0]).to(torch.long).reshape(-1)
        iy = torch.round(coords[..., 1]).to(torch.long).reshape(-1)
        ix = torch.round(coords[..., 2]).to(torch.long).reshape(-1)
        in_b = (iz >= 0) & (iz < Z) & (iy >= 0) & (iy < Y) & (ix >= 0) & (ix < X)
        if not bool(in_b.any()):
            continue

        iz, iy, ix = iz[in_b], iy[in_b], ix[in_b]
        S_flat = S_act.reshape(-1)[in_b]
        gate_flat = gate_act.reshape(-1)[in_b]
        lin_idx = iz * stride_z + iy * X + ix

        if band_t is not None:
            b_val = band_t[iz, iy, ix].clamp_min(0.05)
            S_flat = S_flat + band_weight * torch.log(b_val)
        if norm_t is not None:
            n_rep = n_valid.unsqueeze(0).expand(D_act, M_k, 3).reshape(-1, 3)[in_b]
            n_dense = torch.stack([norm_t[0, iz, iy, ix], norm_t[1, iz, iy, ix], norm_t[2, iz, iy, ix]], dim=-1)
            n_dense_len = torch.linalg.norm(n_dense, dim=-1, keepdim=True)
            valid_nd = n_dense_len[:, 0] > 0.25
            dot = (n_rep * (n_dense / n_dense_len.clamp_min(1e-6))).sum(dim=-1).clamp(-1.0, 1.0)
            S_flat = S_flat + torch.where(valid_nd, normal_align_weight * (dot - 1.0), torch.zeros_like(dot))

        max_S_flat.scatter_reduce_(0, lin_idx, S_flat, reduce="amax", include_self=True)
        # Keep the 1D sample -> valid-pixel index map so apply_prepared_pressed_seam_cube is O(N_samples).
        pix_idx = torch.arange(M_k, device=dev, dtype=torch.long).unsqueeze(0).expand(D_act, M_k).reshape(-1)[in_b]
        raw_entries.append(
            {
                "k": k,
                "ys_t": ys_t,
                "xs_t": xs_t,
                "pix_idx": pix_idx,
                "lin_idx": lin_idx,
                "S": S_flat,
                "gate": gate_flat,
            }
        )

    del gates_all, logt_all, cpeak_all, band_t, norm_t

    M_flat = torch.clamp(max_S_flat, min=float(s_null_anchor))
    den_flat = torch.zeros(N_vox, device=dev, dtype=torch.float32)
    final_entries: List[Dict[str, Any]] = []

    for e in raw_entries:
        lidx = e["lin_idx"]
        w_comp = torch.exp((beta_comp * (e["S"] - M_flat[lidx])).clamp(-50.0, 0.0))
        den_flat.index_add_(0, lidx, w_comp)
        final_entries.append(
            {
                "k": e["k"],
                "ys_t": e["ys_t"],
                "xs_t": e["xs_t"],
                "pix_idx": e["pix_idx"],
                "lin_idx": lidx,
                "eff_w": w_comp * e["gate"],
            }
        )
    del raw_entries

    den_null = torch.exp((beta_comp * (float(s_null_anchor) - M_flat)).clamp(-50.0, 0.0))
    owned = max_S_flat > -1e8
    inv_den_flat = torch.where(owned, 1.0 / (den_flat + den_null).clamp_min(1e-8), torch.zeros_like(den_flat))
    del M_flat, den_flat, den_null, owned

    deep_air_mult: Optional[torch.Tensor] = None
    if suppress_deep_air or float(voxel_air_suppress) > 0.0:
        raw_t = torch.from_numpy(np.ascontiguousarray(raw_u8, dtype=np.float32)).to(dev).reshape(-1)
        mult: Optional[torch.Tensor] = None
        if suppress_deep_air:
            deep_air = torch.sigmoid(
                (((anc.tau_otsu - 0.15 * anc.sigma_global) - raw_t) / max(0.30 * anc.sigma_global, 2.0)).clamp(-40.0, 40.0)
            )
            off_peak = torch.sigmoid((4.0 * (-0.5 - max_S_flat)).clamp(-40.0, 40.0))
            mult = 1.0 - 0.90 * deep_air * off_peak
            del deep_air, off_peak
        if float(voxel_air_suppress) > 0.0:
            vox_air = torch.sigmoid(((anc.tau_otsu - raw_t) / max(0.20 * anc.sigma_global, 1.5)).clamp(-40.0, 40.0))
            vox_mult = 1.0 - float(voxel_air_suppress) * vox_air
            mult = vox_mult if mult is None else mult.mul_(vox_mult)
            del vox_air, vox_mult
        del raw_t
        if mult is not None:
            deep_air_mult = mult.clamp_(0.0, 1.0)

    return PreparedPressedSeamCube(
        vol_shape=vol_shape,
        device=dev,
        sheet_entries=final_entries,
        inv_den_flat=inv_den_flat,
        deep_air_mult=deep_air_mult,
    )


@torch.no_grad()
def apply_prepared_pressed_seam_cube(
    prepared: PreparedPressedSeamCube,
    probs_2d: Sequence[np.ndarray],
) -> np.ndarray:
    """Apply precomputed competitive pressed-seam weights to any reader's 2D sheet probabilities (`< 5 ms/cube`)."""
    Z, Y, X = prepared.vol_shape
    N_vox = Z * Y * X
    if not prepared.sheet_entries:
        return np.zeros(prepared.vol_shape, dtype=np.float32)

    dev = prepared.device
    num_flat = torch.zeros(N_vox, device=dev, dtype=torch.float32)
    for e in prepared.sheet_entries:
        p2d_t = torch.from_numpy(np.ascontiguousarray(probs_2d[e["k"]], dtype=np.float32)).to(dev)
        p_valid = p2d_t[e["ys_t"], e["xs_t"]].index_select(0, e["pix_idx"])
        num_flat.index_add_(0, e["lin_idx"], e["eff_w"] * p_valid)

    vol_flat = (num_flat * prepared.inv_den_flat).clamp(0.0, 1.0)
    if prepared.deep_air_mult is not None:
        vol_flat = (vol_flat * prepared.deep_air_mult).clamp(0.0, 1.0)
    return vol_flat.reshape(prepared.vol_shape).cpu().numpy().astype(np.float32, copy=False)


def splat_sheets_pressed_seam_3d(
    pts_k: Sequence[np.ndarray] | np.ndarray,
    nrm_k: Sequence[np.ndarray] | np.ndarray,
    msk_k: Sequence[np.ndarray] | np.ndarray,
    probs_2d: Sequence[np.ndarray],
    stacks_np: Sequence[np.ndarray],
    raw_u8: np.ndarray,
    anchors: Any = None,
    band_3d: Optional[np.ndarray] = None,
    normal_3d: Optional[np.ndarray] = None,
    layers: Optional[np.ndarray] = None,
    splat_offsets: Tuple[int, int] = (-3, 3),
    tau_recto_comp: float = 0.65,
    tau_verso_comp: float = 1.05,
    beta_comp: float = 3.0,
    s_null_anchor: float = -3.0,
    band_weight: float = 0.65,
    normal_align_weight: float = 1.25,
    splat_mode: Literal["nearest", "trilinear"] = "nearest",
    use_fiber_jump: bool = True,
    suppress_deep_air: bool = True,
    core_pap_offset_sig: float = 0.25,
    core_pap_floor: float = 0.0,
    sigma_recto_decay: float = 0.85,
    sigma_verso_decay: float = 1.10,
    support_range: Tuple[float, float] = (-3.0, 4.0),
    voxel_air_suppress: float = 0.0,
    return_diagnostics: bool = False,
    backend: Literal["auto", "torch", "numpy"] = "auto",
    device: Optional[Union[str, torch.device]] = None,
) -> Union[np.ndarray, CompetitiveSplatResult]:
    """
    Joint Multi-Sheet Competitive 3D Voxel Attribution for 256^3 Track-A Crops
    (drop-in replacement for `_splat_sheets_to_3d` in `scripts/colab_eval_phase2.py`).

    Fixes all three Wave-2 pressed-seam failure modes simultaneously:
      1. **Mandatory Ink-Free Sheet Participation:** NEVER skips sheets with `probs_2d[k] == 0`.
         Every valid sheet deposits its geometric & physics surface ownership energy `S_k(x)`,
         eliminating uncontested tail normalization onto pressed blank neighbor sheets!
      2. **Asymmetric Voronoi / Competitive Softmax Attribution:** With `tau_recto_comp (0.65)
         < tau_verso_comp (1.15)` and sharpness `beta_comp = 3.0`, the medial competition plane
         between pressed sheets k and k' sits tight to sheet k's recto surface:
           - At sheet k's recto peak (`d_k = 0`): `w_k / sum w -> ~1.000` (preserves `bandmax4`!).
           - At pressed neighbor k's surface (`d_k' = 0`, `d_k = -2..-3`, even with ZERO air gap
             and ZERO intensity dip!): `w_k / (w_k + w_k') < 1e-4` (crushes `elai_nbr_bleed`!).
      3. **O(256^3) Streaming Two-Pass Memory Architecture:** Uses only 3 float32 volumes
         (`max_S`, `num`, `den` -> ~192 MB at 256^3; ZERO `(K, 256, 256, 256)` allocation).
         Plus a null-void denominator anchor `s_null_anchor` so unextracted neighbors and deep
         air tails decay cleanly to 0 even if `atlas-mini-h-allowed` missed a sheet.

    Args:
        pts_k: (K, H_s, W_s, 3) or list of K (H_s, W_s, 3) float32 voxel coords (z, y, x).
        nrm_k: (K, H_s, W_s, 3) or list of K (H_s, W_s, 3) float32 inward unit normals.
        msk_k: (K, H_s, W_s) or list of K (H_s, W_s) bool valid surface support masks.
        probs_2d: list of K (H_s, W_s) float32 2D recto ink probabilities in [0, 1].
        stacks_np: list of K (D, H_s, W_s) float32 normal CT slabs (`d in [-8..+8]`).
        raw_u8: (Z, Y, X) uint8 or float32 3D CT crop (e.g. 256^3).
        anchors: ScrollAnchorStats / dict / (tau_otsu, sigma_global).
        band_3d: optional (Z, Y, X) float32 dense surface-band probabilities from atlas-mini-h.
        normal_3d: optional (3, Z, Y, X) float32 dense inward unit normals from atlas-mini-h.
    """
    vol_shape = tuple(int(s) for s in raw_u8.shape)
    if len(vol_shape) != 3:
        raise ValueError(f"Expected 3D raw_u8 crop, got shape {vol_shape}")
    Z, Y, X = vol_shape
    N_vox = Z * Y * X
    K = len(probs_2d)
    anc = _extract_anchors(anchors)

    if K == 0:
        zeros = np.zeros(vol_shape, dtype=np.float32)
        if not return_diagnostics:
            return zeros
        return CompetitiveSplatResult(
            vol_3d=zeros,
            owner_sheet_3d=np.full(vol_shape, -1, dtype=np.int16),
            owner_authority_3d=np.full(vol_shape, -1e9, dtype=np.float32),
            active_voxels=0,
            n_sheets_total=0,
            n_sheets_ink_free=0,
        )

    use_torch_fast = (
        splat_mode == "nearest"
        and not return_diagnostics
        and (backend == "torch" or (backend == "auto" and torch.cuda.is_available()))
    )
    if use_torch_fast:
        prep = prepare_pressed_seam_cube(
            pts_k,
            nrm_k,
            msk_k,
            stacks_np,
            raw_u8,
            anchors=anc,
            band_3d=band_3d,
            normal_3d=normal_3d,
            layers=layers,
            splat_offsets=splat_offsets,
            tau_recto_comp=tau_recto_comp,
            tau_verso_comp=tau_verso_comp,
            beta_comp=beta_comp,
            s_null_anchor=s_null_anchor,
            band_weight=band_weight,
            normal_align_weight=normal_align_weight,
            use_fiber_jump=use_fiber_jump,
            suppress_deep_air=suppress_deep_air,
            core_pap_offset_sig=core_pap_offset_sig,
            core_pap_floor=core_pap_floor,
            sigma_recto_decay=sigma_recto_decay,
            sigma_verso_decay=sigma_verso_decay,
            support_range=support_range,
            voxel_air_suppress=voxel_air_suppress,
            device=device,
        )
        return apply_prepared_pressed_seam_cube(prep, probs_2d)

    # Precompute per-sheet pressed-seam profiles (fast 2D/1D ops on each sheet's slab)
    D = stacks_np[0].shape[0]
    if layers is None:
        layers_arr = np.arange(D, dtype=np.float32) - 0.5 * (D - 1)
    else:
        layers_arr = np.asarray(layers, dtype=np.float32)

    off_lo, off_hi = int(splat_offsets[0]), int(splat_offsets[1])
    active_d_indices = np.where((layers_arr >= off_lo) & (layers_arr <= off_hi))[0]
    active_layers = layers_arr[active_d_indices]  # [D_act]

    # Allocate compact O(Z*Y*X) streaming buffers (~192 MB total at 256^3)
    max_S_flat = np.full(N_vox, -1e9, dtype=np.float32)
    owner_flat = np.full(N_vox, -1, dtype=np.int16) if return_diagnostics else None

    # Cache lightweight per-sheet pressed-seam geometry between Pass 1 and Pass 2
    sheet_cache: List[Dict[str, Any]] = []
    n_ink_free = 0

    def _compute_sheet_samples(k: int) -> Optional[Dict[str, Any]]:
        msk = np.asarray(msk_k[k], dtype=bool)
        if not np.any(msk):
            return None
        pts = np.asarray(pts_k[k], dtype=np.float32)
        nrm = np.asarray(nrm_k[k], dtype=np.float32)
        # Normalize normals safely to unit length
        n_norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = nrm / np.maximum(n_norm, 1e-6)

        p2d = np.asarray(probs_2d[k], dtype=np.float32)
        slab = np.asarray(stacks_np[k], dtype=np.float32)

        prof = backproject_slab_recto_3d(
            p2d,
            slab,
            anchors=anc,
            mode="pressed_seam",
            recto_side="neg",
            layers=layers_arr,
            sigma_recto_decay=sigma_recto_decay,
            sigma_verso_decay=sigma_verso_decay,
            use_fiber_jump=use_fiber_jump,
            core_pap_offset_sig=core_pap_offset_sig,
            core_pap_floor=core_pap_floor,
            support_range=support_range,
            return_profile=True,
        )

        # Restrict to active splat offsets [off_lo..off_hi] and valid surface mask
        ys, xs = np.nonzero(msk)  # [M_k]
        p_valid = pts[ys, xs]     # [M_k, 3]
        n_valid = nrm[ys, xs]     # [M_k, 3]
        c_valid = prof.c_peak_hw[ys, xs]  # [M_k] index in [0, D-1]
        # Convert c_peak index to signed layer offset relative to d=0
        z0_idx = float(np.argmin(np.abs(layers_arr)))
        c_layer = c_valid - z0_idx  # [M_k]

        # Extract active slices: shape [D_act, M_k]
        gate_act = prof.gate_dhw[active_d_indices][:, ys, xs]
        log_t_act = prof.log_trans_dhw[active_d_indices][:, ys, xs]
        val_act = (p2d[ys, xs][None, :] * gate_act).astype(np.float32)

        # Signed distance relative to refined recto peak c_layer: [D_act, M_k]
        d_signed = active_layers[:, None] - c_layer[None, :]
        d_neg = np.maximum(0.0, -d_signed)
        d_pos = np.maximum(0.0, d_signed)

        # Sheet ownership log-authority S_k(d, m): peaks at 0.0 on sheet k's recto peak!
        S_act = (
            -0.5 * (d_neg / tau_recto_comp) ** 2
            - 0.5 * (d_pos / tau_verso_comp) ** 2
            + log_t_act
        ).astype(np.float32)

        # 3D voxel coordinates [D_act, M_k, 3]
        coords = p_valid[None, :, :] + active_layers[:, None, None] * n_valid[None, :, :]
        cz = coords[..., 0].ravel()
        cy = coords[..., 1].ravel()
        cx = coords[..., 2].ravel()
        S_flat = S_act.ravel()
        val_flat = val_act.ravel()

        # Filter strictly inside cube bounds
        if splat_mode == "nearest":
            iz = np.rint(cz).astype(np.int32)
            iy = np.rint(cy).astype(np.int32)
            ix = np.rint(cx).astype(np.int32)
            in_b = (iz >= 0) & (iz < Z) & (iy >= 0) & (iy < Y) & (ix >= 0) & (ix < X)
            iz, iy, ix = iz[in_b], iy[in_b], ix[in_b]
            S_flat = S_flat[in_b]
            val_flat = val_flat[in_b]
            lin_idx = (iz * (Y * X) + iy * X + ix).astype(np.int64)

            # Optional dense atlas-mini-h band_3d & normal_3d consistency penalties
            if band_3d is not None:
                b_val = np.clip(band_3d[iz, iy, ix], 0.0, 1.0)
                # Penalize voxels sitting in low-band inter-sheet gaps without capping true surface
                S_flat = S_flat + band_weight * np.log(np.maximum(b_val, 0.05))
            if normal_3d is not None:
                n_rep = np.broadcast_to(n_valid[None, :, :], coords.shape).reshape(-1, 3)[in_b]
                n_dense = np.stack(
                    [normal_3d[0, iz, iy, ix], normal_3d[1, iz, iy, ix], normal_3d[2, iz, iy, ix]],
                    axis=-1,
                )
                n_dense_norm = np.linalg.norm(n_dense, axis=-1, keepdims=True)
                valid_nd = (n_dense_norm[:, 0] > 0.25)
                dot = np.sum(n_rep * (n_dense / np.maximum(n_dense_norm, 1e-6)), axis=-1)
                dot = np.clip(dot, -1.0, 1.0)
                S_flat = S_flat + np.where(valid_nd, normal_align_weight * (dot - 1.0), 0.0)

            return {
                "k": k,
                "mode": "nearest",
                "lin_idx": lin_idx,
                "S": S_flat.astype(np.float32),
                "val": val_flat.astype(np.float32),
            }

        # Trilinear splatting across 8 enclosing corners
        in_b = (cz >= 0.0) & (cz <= Z - 1.0001) & (cy >= 0.0) & (cy <= Y - 1.0001) & (cx >= 0.0) & (cx <= X - 1.0001)
        cz, cy, cx = cz[in_b], cy[in_b], cx[in_b]
        S_flat = S_flat[in_b]
        val_flat = val_flat[in_b]
        z0i = np.floor(cz).astype(np.int32)
        y0i = np.floor(cy).astype(np.int32)
        x0i = np.floor(cx).astype(np.int32)
        fz = (cz - z0i).astype(np.float32)
        fy = (cy - y0i).astype(np.float32)
        fx = (cx - x0i).astype(np.float32)

        if band_3d is not None:
            zn = np.clip(np.rint(cz).astype(np.int32), 0, Z - 1)
            yn = np.clip(np.rint(cy).astype(np.int32), 0, Y - 1)
            xn = np.clip(np.rint(cx).astype(np.int32), 0, X - 1)
            b_val = np.clip(band_3d[zn, yn, xn], 0.0, 1.0)
            S_flat = S_flat + band_weight * np.log(np.maximum(b_val, 0.05))
        if normal_3d is not None:
            zn = np.clip(np.rint(cz).astype(np.int32), 0, Z - 1)
            yn = np.clip(np.rint(cy).astype(np.int32), 0, Y - 1)
            xn = np.clip(np.rint(cx).astype(np.int32), 0, X - 1)
            n_rep = np.broadcast_to(n_valid[None, :, :], coords.shape).reshape(-1, 3)[in_b]
            n_dense = np.stack(
                [normal_3d[0, zn, yn, xn], normal_3d[1, zn, yn, xn], normal_3d[2, zn, yn, xn]],
                axis=-1,
            )
            n_dense_norm = np.linalg.norm(n_dense, axis=-1, keepdims=True)
            valid_nd = (n_dense_norm[:, 0] > 0.25)
            dot = np.clip(np.sum(n_rep * (n_dense / np.maximum(n_dense_norm, 1e-6)), axis=-1), -1.0, 1.0)
            S_flat = S_flat + np.where(valid_nd, normal_align_weight * (dot - 1.0), 0.0)

        return {
            "k": k,
            "mode": "trilinear",
            "z0": z0i,
            "y0": y0i,
            "x0": x0i,
            "fz": fz,
            "fy": fy,
            "fx": fx,
            "S": S_flat.astype(np.float32),
            "val": val_flat.astype(np.float32),
        }

    # --- PASS 1: Compute per-voxel maximum sheet log-authority across ALL K sheets ---
    for k in range(K):
        p_arr = np.asarray(probs_2d[k], dtype=np.float32)
        if float(np.max(p_arr)) < 1e-4:
            n_ink_free += 1
        entry = _compute_sheet_samples(k)
        if entry is None:
            continue
        sheet_cache.append(entry)
        if entry["mode"] == "nearest":
            _scatter_max_3d(max_S_flat, entry["lin_idx"], entry["S"])
        else:
            z0i, y0i, x0i = entry["z0"], entry["y0"], entry["x0"]
            fz, fy, fx = entry["fz"], entry["fy"], entry["fx"]
            S_e = entry["S"]
            for dz in (0, 1):
                wz = fz if dz else (1.0 - fz)
                for dy in (0, 1):
                    wy = fy if dy else (1.0 - fy)
                    for dx in (0, 1):
                        wx = fx if dx else (1.0 - fx)
                        wt = wz * wy * wx
                        active = wt > 1e-3
                        if np.any(active):
                            lidx = ((z0i[active] + dz) * (Y * X) + (y0i[active] + dy) * X + (x0i[active] + dx)).astype(np.int64)
                            # Slightly weight sub-voxel authority by log(wt) to prevent faint corner bleed
                            _scatter_max_3d(max_S_flat, lidx, S_e[active] + 0.25 * np.log(wt[active]))

    # --- PASS 2: Competitive Softmax Attribution with Null-Void Anchor ---
    # M(x) = max(max_S(x), s_null_anchor) stabilizes exp() and anchors unowned/far-tail voxels
    M_flat = np.maximum(max_S_flat, float(s_null_anchor))
    num_flat = np.zeros(N_vox, dtype=np.float32)
    den_flat = np.zeros(N_vox, dtype=np.float32)

    for entry in sheet_cache:
        k = entry["k"]
        if entry["mode"] == "nearest":
            lidx = entry["lin_idx"]
            S_e = entry["S"]
            v_e = entry["val"]
            w_comp = np.exp(np.clip(beta_comp * (S_e - M_flat[lidx]), -50.0, 0.0)).astype(np.float32)
            _scatter_add_3d(num_flat, lidx, w_comp * v_e)
            _scatter_add_3d(den_flat, lidx, w_comp)
            if owner_flat is not None:
                is_win = S_e >= (max_S_flat[lidx] - 1e-5)
                owner_flat[lidx[is_win]] = k
        else:
            z0i, y0i, x0i = entry["z0"], entry["y0"], entry["x0"]
            fz, fy, fx = entry["fz"], entry["fy"], entry["fx"]
            S_e = entry["S"]
            v_e = entry["val"]
            for dz in (0, 1):
                wz = fz if dz else (1.0 - fz)
                for dy in (0, 1):
                    wy = fy if dy else (1.0 - fy)
                    for dx in (0, 1):
                        wx = fx if dx else (1.0 - fx)
                        wt = wz * wy * wx
                        active = wt > 1e-3
                        if np.any(active):
                            lidx = ((z0i[active] + dz) * (Y * X) + (y0i[active] + dy) * X + (x0i[active] + dx)).astype(np.int64)
                            s_eff = S_e[active] + 0.25 * np.log(wt[active])
                            w_comp = wt[active] * np.exp(np.clip(beta_comp * (s_eff - M_flat[lidx]), -50.0, 0.0))
                            w_comp = w_comp.astype(np.float32)
                            _scatter_add_3d(num_flat, lidx, w_comp * v_e[active])
                            _scatter_add_3d(den_flat, lidx, w_comp)
                            if owner_flat is not None:
                                is_win = s_eff >= (max_S_flat[lidx] - 1e-5)
                                owner_flat[lidx[is_win]] = k

    # Null-void denominator anchor: drains isolated far-tail voxels (max_S << s_null_anchor)
    # while contributing ~exp(beta_comp * s_null_anchor) ~ 1e-4 at true on-surface peaks!
    den_null = np.exp(np.clip(beta_comp * (float(s_null_anchor) - M_flat), -50.0, 0.0)).astype(np.float32)
    owned = max_S_flat > -1e8
    vol_flat = np.zeros(N_vox, dtype=np.float32)
    vol_flat[owned] = num_flat[owned] / np.maximum(den_flat[owned] + den_null[owned], 1e-8)
    vol_3d = np.clip(vol_flat.reshape(vol_shape), 0.0, 1.0)

    # Optional crisp deep-air guard preserving immediate surface relief (only crushes deep air
    # where raw CT < tau_otsu - 0.15*sigma_g AND sheet authority is off-peak) plus direct
    # sub-Otsu voxel air suppression when `voxel_air_suppress > 0`.
    if suppress_deep_air or float(voxel_air_suppress) > 0.0:
        raw_f = np.asarray(raw_u8, dtype=np.float32)
        if suppress_deep_air:
            deep_air = _np_sigmoid(((anc.tau_otsu - 0.15 * anc.sigma_global) - raw_f) / max(0.30 * anc.sigma_global, 2.0))
            off_peak = _np_sigmoid(4.0 * (-0.5 - max_S_flat.reshape(vol_shape)))
            vol_3d = vol_3d * (1.0 - 0.90 * deep_air * off_peak)
        if float(voxel_air_suppress) > 0.0:
            vox_air = _np_sigmoid((anc.tau_otsu - raw_f) / max(0.20 * anc.sigma_global, 1.5))
            vol_3d = vol_3d * (1.0 - float(voxel_air_suppress) * vox_air)
        vol_3d = np.clip(vol_3d, 0.0, 1.0).astype(np.float32)

    if not return_diagnostics:
        return vol_3d
    return CompetitiveSplatResult(
        vol_3d=vol_3d,
        owner_sheet_3d=owner_flat.reshape(vol_shape),
        owner_authority_3d=max_S_flat.reshape(vol_shape),
        active_voxels=int(np.sum(owned)),
        n_sheets_total=K,
        n_sheets_ink_free=n_ink_free,
    )


# =============================================================================
# 3. Challenge 3B-2: Rank-Calibrated Asymmetric Multi-Reader Fusion (M >= 2)
# =============================================================================

@dataclass
class ReaderCalibrationParams:
    """Monotonic temperature + bias calibrator fit strictly on prize-legal non-reserved Z."""
    name: str
    role: Literal["primary", "verifier"] = "primary"
    temperature: float = 1.0
    bias: float = 0.0
    weight: float = 1.0


@dataclass
class FusionOutputs:
    prob_2d: torch.Tensor              # [B, 1, H, W] calibrated fused probability in (0, 1)
    logit_2d: torch.Tensor             # [B, 1, H, W] fused log-odds
    base_logit_2d: torch.Tensor        # [B, 1, H, W] calibrated primary tier logit
    boost_logit_2d: torch.Tensor       # [B, 1, H, W] >= 0 positive verifier confirmation
    veto_logit_2d: torch.Tensor        # [B, 1, H, W] <= 0 bounded blank-cloud veto
    physics_risk_2d: torch.Tensor      # [B, 1, H, W] in [0, 1] blank/void/delamination risk


class CalibratedMultiReaderFusion(nn.Module):
    """
    Challenge 3B-2 Primary Immediate Engine (0-2 CU, Jan 10 Track-A Legal).

    Fuses M >= 2 prize-legal readers:
      - Primary high-recall tier P: e.g. `reader-v3 (+ Q4^FFT)` and optional plug-in `argus-v3`
        (and seamlessly absorbs `P3-1` once teacher-guided AUC >= 0.83).
      - Precision / void-immune verifier tier V: e.g. `SteerableSO2 (InstanceNorm) + EB-Phys3`
        `P2-3`/`P2-4` (`0.0046%` Blank-Papyrus FPR@0.5, `-99.8%` vs baseline).

    Exact Mathematical Formulation:
        z_m      = (logit(clip(p_m, eps, 1-eps)) - b_m) / T_m
        z_base   = sum_{m in P} w_m * z_m                                (normalized sum w_m = 1)
        dz_boost = alpha_boost * softplus_beta(z_v - tau_pos)            (>= 0, high-precision lift)
        dz_veto  = -(lam_0 + lam_phys * rho_risk)
                   * sigmoid((tau_veto - z_v_smooth) / kappa_v)
                   * sigmoid((tau_strong - z_base) / kappa_s)            (<= 0, bounded cloud veto)
        z_fused  = z_base + dz_boost + dz_veto

    Unconditional Monotonicity Theorem:
      Because `dz_veto = -L * s_v * sigmoid((tau_strong - z_base) / kappa_s)` is strictly
      increasing in `z_base` (moving from `-L*s_v` toward `0` as `z_base` rises), its derivative
      satisfies:
          d(z_fused) / d(z_base) = 1 + (L * s_v / kappa_s) * sigma(u) * (1 - sigma(u)) >= 1.0
      for ALL `L = lam_0 + lam_phys * rho_risk >= 0` and ALL `kappa_s > 0`!
      This guarantees ZERO rank inversions on homogeneous papyrus while strictly amplifying
      the log-odds margin between real strokes and blank/void false-positive clouds!
    """

    def __init__(
        self,
        primary_specs: Optional[Sequence[ReaderCalibrationParams]] = None,
        verifier_spec: Optional[ReaderCalibrationParams] = None,
        alpha_boost: float = 0.45,
        tau_pos: float = -1.25,
        softplus_beta: float = 2.0,
        lam_0: float = 0.55,
        lam_phys: float = 2.45,
        tau_veto: float = -3.0,
        kappa_v: float = 0.85,
        tau_strong: float = 1.60,
        kappa_s: float = 1.10,
        verifier_smooth_sigma: float = 2.0,
        eps: float = 1e-5,
    ):
        super().__init__()
        if lam_0 < 0.0 or lam_phys < 0.0 or kappa_s <= 0.0 or kappa_v <= 0.0:
            raise ValueError("Require lam_0 >= 0, lam_phys >= 0, kappa_s > 0, kappa_v > 0.")

        if primary_specs is None:
            primary_specs = [ReaderCalibrationParams(name="reader_v3_q4", role="primary", temperature=1.0, bias=0.0, weight=1.0)]
        if verifier_spec is None:
            verifier_spec = ReaderCalibrationParams(name="steerable_p2_3", role="verifier", temperature=1.0, bias=0.0, weight=1.0)

        self.primary_specs = list(primary_specs)
        self.verifier_spec = verifier_spec
        self.alpha_boost = float(alpha_boost)
        self.tau_pos = float(tau_pos)
        self.softplus_beta = float(softplus_beta)
        self.lam_0 = float(lam_0)
        self.lam_phys = float(lam_phys)
        self.tau_veto = float(tau_veto)
        self.kappa_v = float(kappa_v)
        self.tau_strong = float(tau_strong)
        self.kappa_s = float(kappa_s)
        self.verifier_smooth_sigma = float(verifier_smooth_sigma)
        self.eps = float(eps)

    @property
    def max_slope_gain(self) -> float:
        """Maximum positive slope gain d(z_fused)/d(z_base) = 1 + (lam_0 + lam_phys)/(4*kappa_s)."""
        return 1.0 + (self.lam_0 + self.lam_phys) / (4.0 * self.kappa_s)

    def _prob_to_cal_logit(self, p: torch.Tensor, spec: ReaderCalibrationParams) -> torch.Tensor:
        p32 = p.to(torch.float32).clamp(self.eps, 1.0 - self.eps)
        z = torch.log(p32 / (1.0 - p32))
        return (z - float(spec.bias)) / max(float(spec.temperature), 0.05)

    @staticmethod
    def _blur2d_torch(x: torch.Tensor, sigma: float) -> torch.Tensor:
        if sigma <= 1e-4:
            return x
        r = max(1, int(math.ceil(3.0 * sigma)))
        coords = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
        k = torch.exp(-0.5 * (coords / sigma) ** 2)
        k = k / k.sum().clamp_min(1e-12)
        C = x.shape[1]
        kx = k.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        ky = k.view(1, 1, -1, 1).expand(C, 1, -1, 1)
        out = F.pad(x, (r, r, 0, 0), mode="replicate")
        out = F.conv2d(out, kx, groups=C)
        out = F.pad(out, (0, 0, r, r), mode="replicate")
        out = F.conv2d(out, ky, groups=C)
        return out

    @staticmethod
    def compute_physics_risk(
        ct_slab: Optional[torch.Tensor] = None,
        anchors: Any = None,
        weave_coherence: Optional[torch.Tensor] = None,
        normal_spread: Optional[torch.Tensor] = None,
        ref_shape: Optional[Tuple[int, int, int, int]] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Compute local blank/delaminated/crack-edge false-positive cloud risk rho_risk in [0, 1].
        Combines:
          1. Local air/void fraction in central papyrus band (high near cracks & delaminations),
          2. Low fiber weave coherence (1 - c_weave) if supplied,
          3. Elevated surface-normal spread (delaminated/crumpled sheet folds) if supplied.
        """
        if ct_slab is None:
            assert ref_shape is not None
            return torch.zeros(ref_shape, device=device, dtype=torch.float32)

        x = ct_slab.to(torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)  # [1, D, H, W]
        B, D, H, W = x.shape
        anc = _extract_anchors(anchors)
        z0 = (D - 1) // 2
        band = x[:, max(0, z0 - 2) : min(D, z0 + 3), :, :]  # [B, ~5, H, W]
        temp = max(0.35 * anc.sigma_global, 2.0)
        air_vox = torch.sigmoid(((anc.tau_otsu + 0.35 * anc.sigma_global) - band) / temp)
        air_frac_2d = air_vox.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        # Smooth laterally to capture crack-edge halo where reader-v3 clouds form
        air_halo = CalibratedMultiReaderFusion._blur2d_torch(air_frac_2d, sigma=3.5)
        risk = torch.sigmoid(6.0 * (air_halo - 0.35))

        if weave_coherence is not None:
            coh = weave_coherence.to(device=x.device, dtype=torch.float32)
            while coh.ndim < 4:
                coh = coh.unsqueeze(-1)
            coh = coh.expand(B, 1, H, W)
            low_coh = torch.sigmoid(8.0 * (0.20 - coh))
            risk = 1.0 - (1.0 - risk) * (1.0 - 0.65 * low_coh)

        if normal_spread is not None:
            ns = normal_spread.to(device=x.device, dtype=torch.float32)
            while ns.ndim < 4:
                ns = ns.unsqueeze(1)
            if ns.shape[-2:] != (H, W):
                ns = F.interpolate(ns, size=(H, W), mode="bilinear", align_corners=False)
            high_spread = torch.sigmoid(5.0 * (ns - 0.35))
            risk = 1.0 - (1.0 - risk) * (1.0 - 0.55 * high_spread)

        return risk.clamp(0.0, 1.0)

    def forward(
        self,
        primary_probs: Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
        verifier_prob: Optional[torch.Tensor] = None,
        ct_slab: Optional[torch.Tensor] = None,
        anchors: Any = None,
        weave_coherence: Optional[torch.Tensor] = None,
        normal_spread: Optional[torch.Tensor] = None,
        return_outputs: bool = False,
    ) -> Union[torch.Tensor, FusionOutputs]:
        """
        Args:
            primary_probs: list/sequence matching `self.primary_specs` OR dict keyed by spec.name,
                each tensor of shape [B, 1, H, W] (or [H, W] / [B, H, W]) in [0, 1].
            verifier_prob: optional calibrated low-FPR verifier prob (`P2-3`/`P2-4`) in [0, 1].
            ct_slab: optional [B, D, H, W] raw CT normal slab for void/delamination risk context.
        """
        def _to_b1hw(t: torch.Tensor) -> torch.Tensor:
            if t.ndim == 2:
                return t.unsqueeze(0).unsqueeze(0)
            if t.ndim == 3:
                return t.unsqueeze(1)
            return t

        # 1. Calibrated Primary Tier (M_p >= 1: reader-v3 alone, or reader-v3 + argus-v3, etc.)
        if isinstance(primary_probs, Mapping):
            p_pairs = [(self.primary_specs[i], _to_b1hw(primary_probs[self.primary_specs[i].name]))
                       for i in range(len(self.primary_specs)) if self.primary_specs[i].name in primary_probs]
        else:
            p_pairs = [(self.primary_specs[i], _to_b1hw(primary_probs[i]))
                       for i in range(min(len(self.primary_specs), len(primary_probs)))]
        if not p_pairs:
            raise ValueError("At least one primary reader probability map is required.")

        ref_t = p_pairs[0][1]
        in_dtype = ref_t.dtype
        w_sum = sum(max(spec.weight, 0.0) for spec, _ in p_pairs)
        w_sum = max(w_sum, 1e-6)

        z_base = torch.zeros_like(ref_t, dtype=torch.float32)
        for spec, p_t in p_pairs:
            z_base = z_base + (max(spec.weight, 0.0) / w_sum) * self._prob_to_cal_logit(p_t, spec)

        # 2. Physics blank/void/delamination risk
        rho_risk = self.compute_physics_risk(
            ct_slab=ct_slab,
            anchors=anchors,
            weave_coherence=weave_coherence,
            normal_spread=normal_spread,
            ref_shape=tuple(z_base.shape),
            device=z_base.device,
        )

        # 3. Asymmetric Verifier Confirmation Boost + Bounded Blank-Cloud Veto
        if verifier_prob is not None:
            v_t = _to_b1hw(verifier_prob)
            z_v = self._prob_to_cal_logit(v_t, self.verifier_spec)
            # Positive confirmation boost (>= 0)
            dz_boost = self.alpha_boost * F.softplus(z_v - self.tau_pos, beta=self.softplus_beta)
            # Spatially smoothed verifier probability -> logit so edges next to verified strokes aren't clipped
            p_v_sm = self._blur2d_torch(torch.sigmoid(z_v), self.verifier_smooth_sigma).clamp(self.eps, 1.0 - self.eps)
            z_v_sm = torch.log(p_v_sm / (1.0 - p_v_sm))
            verifier_silent = torch.sigmoid((self.tau_veto - z_v_sm) / self.kappa_v)
            not_strong_stroke = torch.sigmoid((self.tau_strong - z_base) / self.kappa_s)
            dz_veto = -(self.lam_0 + self.lam_phys * rho_risk) * verifier_silent * not_strong_stroke
        else:
            dz_boost = torch.zeros_like(z_base)
            # Even without verifier, suppress deep-void edge clouds gently via physics risk alone
            not_strong_stroke = torch.sigmoid((self.tau_strong - z_base) / self.kappa_s)
            dz_veto = -(0.65 * self.lam_phys * rho_risk) * not_strong_stroke

        z_fused = (z_base + dz_boost + dz_veto).clamp(-25.0, 25.0)
        p_fused = torch.sigmoid(z_fused)

        if not return_outputs:
            return p_fused.to(dtype=in_dtype)
        return FusionOutputs(
            prob_2d=p_fused.to(dtype=in_dtype),
            logit_2d=z_fused,
            base_logit_2d=z_base,
            boost_logit_2d=dz_boost,
            veto_logit_2d=dz_veto,
            physics_risk_2d=rho_risk,
        )

    @staticmethod
    def fit_temperature_bias(
        raw_probs: np.ndarray,
        targets: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        eps: float = 1e-5,
        lr: float = 0.05,
        steps: int = 200,
    ) -> Tuple[float, float]:
        """
        Fit strictly monotonic (temperature > 0, bias) via NLL minimization on prize-legal
        non-reserved validation pixels (z < floor(2*Z/3)). Preserves exact ROC-AUC ranking!
        """
        p = np.asarray(raw_probs, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if valid_mask is not None:
            m = np.asarray(valid_mask, dtype=bool)
            p, y = p[m], y[m]
        p = np.clip(p.ravel(), eps, 1.0 - eps)
        y = y.ravel()
        z = torch.tensor(np.log(p / (1.0 - p)), dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)

        log_T = torch.zeros(1, requires_grad=True)
        bias = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([log_T, bias], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            T = torch.exp(log_T).clamp(0.2, 5.0)
            loss = F.binary_cross_entropy_with_logits((z - bias) / T, yt)
            loss.backward()
            opt.step()
        return float(torch.exp(log_T).clamp(0.2, 5.0).item()), float(bias.item())


# =============================================================================
# 4. Challenge 3B-1: CompassRoPE Parity & Frozen Multi-Scale Teacher Adapter
# =============================================================================

@dataclass(frozen=True)
class DinoVolTeacherSpec:
    """Verified exact spec of `scrollprize/g256_compassrope_qknorm_step_781000` inside `atlas-mini-h-allowed`."""
    patch_size: Tuple[int, int, int] = (8, 8, 8)
    embed_dim: int = 480              # /8 ViT tokens: (B, 480, 32, 32, 32) on 256^3
    skip4_dim: int = 128              # /4 conv stem:  (B, 128, 64, 64, 64)
    skip2_dim: int = 64               # /2 conv stem:  (B, 64, 128, 128, 128)
    skip1_dim: int = 32               # /1 conv stem:  (B, 32, 256, 256, 256)
    refine1_dim: int = 32             # optional /1 decoder.refine: (B, 32, 256, 256, 256)
    depth: int = 10
    num_heads: int = 10
    num_reg_tokens: int = 4
    rope_base: float = 100.0
    global_crop_size: int = 256
    local_crop_size: int = 96


def compute_rope_anisotropy_ratio(
    vol_shape_dhw: Tuple[int, int, int],
    patch_size: Tuple[int, int, int] = (8, 8, 8),
    normalize_coords: Literal["separate", "isotropic_max", "physical_256"] = "separate",
    ref_cube_size: int = 256,
) -> Dict[str, float]:
    """
    Exact analytical audit of CompassRoPE per-voxel phase step across Z, Y, X.

    Demonstrates why naive `normalize_coords='separate'` on `(24, 192, 192)` slabs induces
    an exact 8.0x Z-vs-XY frequency distortion (10.67x vs 256^3 cube!), whereas isotropic
    96^3/128^3 warp embedding OR `physical_256` / `isotropic_max` coordinate scaling achieves
    exact 1.000x Z-vs-XY parity.
    """
    D, H, W = vol_shape_dhw
    pz, py, px = patch_size
    gz, gy, gx = D / pz, H / py, W / px
    g_ref_256 = ref_cube_size / pz  # 32.0

    if normalize_coords == "separate":
        dz_per_vx = (2.0 / gz) / pz
        dy_per_vx = (2.0 / gy) / py
        dx_per_vx = (2.0 / gx) / px
    elif normalize_coords == "isotropic_max":
        g_max = max(gz, gy, gx)
        dz_per_vx = (2.0 / g_max) / pz
        dy_per_vx = (2.0 / g_max) / py
        dx_per_vx = (2.0 / g_max) / px
    elif normalize_coords == "physical_256":
        dz_per_vx = (2.0 / g_ref_256) / pz
        dy_per_vx = (2.0 / g_ref_256) / py
        dx_per_vx = (2.0 / g_ref_256) / px
    else:
        raise ValueError(f"Unknown normalize_coords: {normalize_coords}")

    ref_step = (2.0 / g_ref_256) / pz
    return {
        "gz": gz,
        "gy": gy,
        "gx": gx,
        "z_to_xy_ratio": dz_per_vx / max(0.5 * (dy_per_vx + dx_per_vx), 1e-12),
        "z_vs_256_ratio": dz_per_vx / ref_step,
        "xy_vs_256_ratio": (0.5 * (dy_per_vx + dx_per_vx)) / ref_step,
    }


def make_isotropic_rope_coords_3d(
    grid_dhw: Tuple[int, int, int],
    mode: Literal["isotropic_max", "physical_256"] = "isotropic_max",
    ref_grid: int = 32,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Drop-in replacement coordinate generator for `CompassRoPE` when running an ablation on
    non-cubic slabs `(D, H, W)` without 8x Z-frequency distortion.

    Returns `[Gz * Gy * Gx, 3]` coordinates `(z, y, x)` with strictly isotropic per-voxel pitch:
      - `isotropic_max`: scales all 3 axes by `max(Gz, Gy, Gx)` (matches square `[-1, 1]` on XY
        while keeping Z in `[-Gz/Gmax, +Gz/Gmax]` -> exact 1.000x Z-vs-XY parity).
      - `physical_256`: scales all 3 axes by `ref_grid = 32` (exact 1.000x match to `256^3`!).
    """
    Gz, Gy, Gx = grid_dhw
    denom = float(max(Gz, Gy, Gx)) if mode == "isotropic_max" else float(ref_grid)
    zz = (torch.arange(Gz, device=device, dtype=dtype) + 0.5 - 0.5 * Gz) * (2.0 / denom)
    yy = (torch.arange(Gy, device=device, dtype=dtype) + 0.5 - 0.5 * Gy) * (2.0 / denom)
    xx = (torch.arange(Gx, device=device, dtype=dtype) + 0.5 - 0.5 * Gx) * (2.0 / denom)
    g_z, g_y, g_x = torch.meshgrid(zz, yy, xx, indexing="ij")
    return torch.stack([g_z, g_y, g_x], dim=-1).reshape(-1, 3)


def embed_flat_slab_into_isotropic_cube(
    slab_ct_dhw: torch.Tensor,
    cube_size: int = 96,
    curvature_inv_vox: float = 0.004,
    tilt_deg: Tuple[float, float] = (12.0, -8.0),
    fill_value: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Challenge 3B-1 (H3B1-C): Geometric-only smooth cylindrical warp embedding of a REAL labeled
    flat CT slab `(D_seg, H_s, W_s)` into an isotropic `cube_size^3` volume (default `96^3`,
    matching `g256_compassrope_qknorm`'s exact `local_crops_size=(96, 96, 96)`!).

    ZERO synthetic ink: strictly maps real CT voxels along a smooth scroll cylinder of curvature
    `curvature_inv_vox` (1/R in 1/vx; real Herculaneum wraps have R ~ 80..600 vx -> 0.0017..0.012)
    and returns the exact embedded `(cube_size, cube_size, cube_size)` CT volume plus exact
    surface coordinates `pts_hw3` and inward unit normals `nrm_hw3` for round-trip feature sampling.
    """
    slab = slab_ct_dhw.to(torch.float32)
    D, H, W = slab.shape
    device = slab.device
    L = int(cube_size)
    half = 0.5 * (L - 1)
    if fill_value is None:
        fill_value = float(slab.min().item())

    # Build normalized output grid (z, y, x) centered at 0 in voxel units
    coords = torch.arange(L, device=device, dtype=torch.float32) - half
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")

    # Small 3D rotation (Rx(tilt_x) @ Ry(tilt_y)) to match arbitrary wrap orientations in 256^3 cubes
    tx = math.radians(float(tilt_deg[0]))
    ty = math.radians(float(tilt_deg[1]))
    cx, sx = math.cos(tx), math.sin(tx)
    cy, sy = math.cos(ty), math.sin(ty)
    # Inverse rotation mapping cube coords -> canonical scroll frame (z', y', x')
    x1 = cy * xx - sy * zz
    z1 = sy * xx + cy * zz
    y1 = yy
    y_c = cx * y1 + sx * z1
    z_c = -sx * y1 + cx * z1
    x_c = x1

    # Cylindrical wrap deformation: sheet surface lies at z_c = 0.5 * kappa * x_c^2
    kappa = float(curvature_inv_vox)
    d_local = z_c - 0.5 * kappa * (x_c ** 2)       # local normal offset in voxels
    u_local = y_c                                   # along scroll axis
    v_local = x_c                                   # arc-length approx (valid for |kappa*L| < 0.6)

    # Map (d_local, u_local, v_local) into slab normalized coords [-1, 1] for F.grid_sample (x, y, z order!)
    gn_d = (d_local + 0.5 * (D - 1)) / max(0.5 * (D - 1), 1.0) - 1.0
    gn_u = (u_local + 0.5 * (H - 1)) / max(0.5 * (H - 1), 1.0) - 1.0
    gn_v = (v_local + 0.5 * (W - 1)) / max(0.5 * (W - 1), 1.0) - 1.0
    grid = torch.stack([gn_v, gn_u, gn_d], dim=-1).unsqueeze(0)  # [1, L, L, L, 3]

    in_bounds = (gn_d.abs() <= 1.0) & (gn_u.abs() <= 1.0) & (gn_v.abs() <= 1.0)
    sampled = F.grid_sample(
        slab.unsqueeze(0).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0]
    cube = torch.where(in_bounds, sampled, torch.full_like(sampled, fill_value))

    # Forward surface coordinates pts_hw3 (H_out, W_out, 3) & exact analytical inward unit normals nrm_hw3
    # Keep surface patch centered inside cube with >= 10 vx margin for normal rays
    H_s = min(H, L - 16)
    W_s = min(W, L - 16)
    u_s = torch.arange(H_s, device=device, dtype=torch.float32) - 0.5 * (H_s - 1)
    v_s = torch.arange(W_s, device=device, dtype=torch.float32) - 0.5 * (W_s - 1)
    uu, vv = torch.meshgrid(u_s, v_s, indexing="ij")
    zc_s = 0.5 * kappa * (vv ** 2)
    yc_s = uu
    xc_s = vv

    # Forward rotation back to cube (z, y, x) coords
    y1_s = cx * yc_s - sx * zc_s
    z1_s = sx * yc_s + cx * zc_s
    x_s = cy * xc_s + sy * z1_s + half
    z_s = -sy * xc_s + cy * z1_s + half
    y_s = y1_s + half
    pts_hw3 = torch.stack([z_s, y_s, x_s], dim=-1)  # [H_s, W_s, 3]

    # Exact unit normal to z_c - 0.5*kappa*x_c^2 = 0 is (-kappa*x_c, 0, 1) / sqrt(1 + (kappa*x_c)^2)
    nx_c = -kappa * xc_s
    ny_c = torch.zeros_like(xc_s)
    nz_c = torch.ones_like(xc_s)
    n_len = torch.sqrt(nx_c * nx_c + nz_c * nz_c)
    nx_c, nz_c = nx_c / n_len, nz_c / n_len
    ny1 = cx * ny_c - sx * nz_c
    nz1 = sx * ny_c + cx * nz_c
    nx_s = cy * nx_c + sy * nz1
    nz_s = -sy * nx_c + cy * nz1
    ny_s = ny1
    nrm_hw3 = torch.stack([nz_s, ny_s, nx_s], dim=-1)  # [H_s, W_s, 3]
    return cube, pts_hw3, nrm_hw3


class CompassRoPEParitySampler(nn.Module):
    """
    Zero-Overhead Multi-Scale Surface Feature Sampler from Frozen `g256_compassrope_qknorm_step_781000`.

    Trilinearly samples the already-computed 3D teacher pyramid on a `256^3` (or `96^3`/`128^3`)
    cube directly along each sheet's normal frame `pts_k + d * nrm_k`:
      - `/1` (`skip1`, 32 ch, optional `refine1`, 32 ch): sampled at full `D = 17` normal depths
        at full surface resolution `(H_s, W_s)` -> fused directly into `SteerableSO2Stem3D`!
      - `/2` (`skip2`, 64 ch): sampled at `5` Nyquist-matched depths `[-4, -2, 0, +2, +4]` at `(H_s/2, W_s/2)`.
      - `/4` (`skip4`, 128 ch): sampled at `3` canonical depths `[-3, 0, +3]` (neighbor / recto / verso!)
        at `(H_s/4, W_s/4)`.
      - `/8` (`tokens`, 480 ch): sampled at `1` surface-locked depth `d = 0` at `(H_s/8, W_s/8)`
        (17x less VRAM than naive full-slab sampling with ZERO Nyquist information loss!).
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
    def _sample_scale(
        feat_3d: torch.Tensor,
        pts_hw3: torch.Tensor,
        nrm_hw3: torch.Tensor,
        cube_shape_zyx: Tuple[int, int, int],
        d_offsets: torch.Tensor,
        spatial_stride: int = 1,
    ) -> torch.Tensor:
        """
        Sample `feat_3d` [B, C, Z_s, Y_s, X_s] at `pts + d * nrm` with exact voxel-center
        normalization `align_corners=False`. Returns `[B, C, D_off, H_out, W_out]`.
        """
        B, C = feat_3d.shape[:2]
        Z, Y, X = cube_shape_zyx
        # Downsample surface query grid by spatial_stride to match teacher Nyquist scale
        pts = pts_hw3[:, ::spatial_stride, ::spatial_stride, :]  # [B, H_o, W_o, 3]
        nrm = nrm_hw3[:, ::spatial_stride, ::spatial_stride, :]  # [B, H_o, W_o, 3]
        D_off = d_offsets.numel()
        d_vec = d_offsets.to(device=pts.device, dtype=torch.float32).view(1, D_off, 1, 1, 1)
        coords = pts.to(torch.float32).unsqueeze(1) + d_vec * nrm.to(torch.float32).unsqueeze(1)  # [B, D_off, H_o, W_o, 3]

        # Exact align_corners=False normalization: voxel index i in [0, N-1] maps to (2*(i + 0.5)/N - 1)
        gz = 2.0 * (coords[..., 0] + 0.5) / float(Z) - 1.0
        gy = 2.0 * (coords[..., 1] + 0.5) / float(Y) - 1.0
        gx = 2.0 * (coords[..., 2] + 0.5) / float(X) - 1.0
        # PyTorch grid_sample 5D expects last dim in (x, y, z) order!
        grid = torch.stack([gx, gy, gz], dim=-1).to(dtype=feat_3d.dtype)
        return F.grid_sample(feat_3d, grid, mode="bilinear", padding_mode="border", align_corners=False)

    @torch.no_grad()
    def forward(
        self,
        teacher_feats: Mapping[str, torch.Tensor],
        pts_hw3: torch.Tensor,
        nrm_hw3: torch.Tensor,
        cube_shape_zyx: Tuple[int, int, int] = (256, 256, 256),
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            teacher_feats: dict with keys `"tokens"` (`/8`, 480ch), `"skip4"` (`/4`, 128ch),
                `"skip2"` (`/2`, 64ch), `"skip1"` (`/1`, 32ch), optional `"refine1"` (`/1`, 32ch).
            pts_hw3, nrm_hw3: `[B, H_s, W_s, 3]` (or `[H_s, W_s, 3]`) float32 `(z, y, x)`.
        """
        if pts_hw3.ndim == 3:
            pts_hw3 = pts_hw3.unsqueeze(0)
            nrm_hw3 = nrm_hw3.unsqueeze(0)

        out: Dict[str, torch.Tensor] = {}
        if "skip1" in teacher_feats:
            f1 = self._sample_scale(teacher_feats["skip1"], pts_hw3, nrm_hw3, cube_shape_zyx, self.layers_d1, spatial_stride=1)
            if "refine1" in teacher_feats and teacher_feats["refine1"] is not None:
                r1 = self._sample_scale(teacher_feats["refine1"], pts_hw3, nrm_hw3, cube_shape_zyx, self.layers_d1, spatial_stride=1)
                f1 = torch.cat([f1, r1], dim=1)  # [B, 64, 17, H_s, W_s]
            out["s1_3d"] = f1
        if "skip2" in teacher_feats:
            # [B, 64, 5, H/2, W/2] -> flatten depth into channels [B, 320, H/2, W/2]
            f2 = self._sample_scale(teacher_feats["skip2"], pts_hw3, nrm_hw3, cube_shape_zyx, self.layers_d2, spatial_stride=2)
            out["s2_2d"] = f2.flatten(1, 2)
        if "skip4" in teacher_feats:
            # [B, 128, 3, H/4, W/4] -> [B, 384, H/4, W/4] (encodes neighbor / recto / verso!)
            f4 = self._sample_scale(teacher_feats["skip4"], pts_hw3, nrm_hw3, cube_shape_zyx, self.layers_d4, spatial_stride=4)
            out["s4_2d"] = f4.flatten(1, 2)
        if "tokens" in teacher_feats:
            # [B, 480, 1, H/8, W/8] -> [B, 480, H/8, W/8]
            f8 = self._sample_scale(teacher_feats["tokens"], pts_hw3, nrm_hw3, cube_shape_zyx, self.layers_d8, spatial_stride=8)
            out["s8_2d"] = f8.squeeze(2)
        return out


class ZeroInitFiLM3DFusion(nn.Module):
    """
    Zero-init residual FiLM + additive fusion of fine `/1` teacher slab features into
    `SteerableSO2Stem3D` (`InstanceNorm`) 3D feature maps.
    At initialization: `gamma = 0, beta = 0, res_scale = 0` -> EXACT identity on student features!
    """

    def __init__(self, student_channels: int, teacher_channels: int, dropout_p: float = 0.10):
        super().__init__()
        self.t_norm = nn.GroupNorm(num_groups=min(8, teacher_channels), num_channels=teacher_channels)
        self.proj = nn.Sequential(
            nn.Conv3d(teacher_channels, student_channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(student_channels, affine=True),
            nn.SiLU(inplace=True),
            nn.Dropout3d(p=dropout_p) if dropout_p > 0.0 else nn.Identity(),
        )
        self.film_head = nn.Conv3d(student_channels, 2 * student_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.film_head.weight)
        nn.init.zeros_(self.film_head.bias)
        self.res_scale = nn.Parameter(torch.zeros(1, student_channels, 1, 1, 1))

    def forward(self, h_student: torch.Tensor, t_3d: torch.Tensor) -> torch.Tensor:
        t = self.proj(self.t_norm(t_3d.to(dtype=h_student.dtype)))
        gb = self.film_head(t)
        gamma, beta = gb.chunk(2, dim=1)
        gamma = torch.tanh(gamma)
        return h_student * (1.0 + gamma) + beta + self.res_scale * t


class ZeroInitScale2DInjector(nn.Module):
    """
    Zero-init multi-scale 2D semantic teacher injector (`/2`, `/4`, `/8`) for U-Net stages.
    Applies GroupNorm + bottleneck 1x1 projection + residual 3x3 depthwise-separable refinement
    multiplied by a learnable zero-initialized channel gate `gamma_s`.
    """

    def __init__(
        self,
        student_channels: int,
        teacher_channels: int,
        bottleneck_channels: Optional[int] = None,
        dropout_p: float = 0.15,
    ):
        super().__init__()
        mid = int(bottleneck_channels or min(student_channels, max(32, teacher_channels // 4)))
        groups = math.gcd(16, teacher_channels)
        groups = groups if groups >= 4 else 1
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=teacher_channels)
        self.block = nn.Sequential(
            nn.Conv2d(teacher_channels, mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(8, mid), num_channels=mid),
            nn.SiLU(inplace=True),
            nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity(),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
            nn.Conv2d(mid, student_channels, kernel_size=1, bias=True),
        )
        # Zero-init final gate so step 0 equals exact standalone student baseline
        self.gamma = nn.Parameter(torch.zeros(1, student_channels, 1, 1))

    def forward(self, h_student: torch.Tensor, t_2d: torch.Tensor) -> torch.Tensor:
        if t_2d.shape[-2:] != h_student.shape[-2:]:
            t_2d = F.interpolate(t_2d, size=h_student.shape[-2:], mode="bilinear", align_corners=False)
        delta = self.block(self.norm(t_2d.to(dtype=h_student.dtype)))
        return h_student + self.gamma * delta


class _ConvBlock2D(nn.Module):
    """InstanceNorm-stabilized 2D residual U-Net block (eliminates cross-scroll BN drift)."""

    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.05):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.drop = nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class DinoVolTeacherGuidedAdapter(nn.Module):
    """
    Challenge 3B-1 (H3B1-C): Low-CU (<= 12-15 CU), <= 16 GB VRAM Prize-Legal Teacher-Guided Reader.

    Fuses our Phase-2 verified high-frequency physics branch:
      - `EB-Phys3` (3-ch input) -> `SteerableSO2Stem3D` (`InstanceNorm3d`) -> 3D/2D `AntiBleedSurfaceLockLSEPool`
    with frozen multi-scale features from `AlexSychovUN/atlas-mini-h-allowed`'s
    `g256_compassrope_qknorm_step_781000` backbone (`tokens /8: 480`, `skip4 /4: 128`,
    `skip2 /2: 64`, `skip1 /1: 32`, optional `refine1 /1: 32`).

    Design guarantees:
      1. Zero-Init Identity Equivalence at Step 0: every teacher injection starts at 0.0,
         matching our verified `SteerableSO2 + EB-Phys3` baseline cleanly with zero gradient shock.
      2. Pure `InstanceNorm` / `GroupNorm` throughout (zero cross-scroll BatchNorm drift!).
      3. Full `fp16` / `bf16` AMP safety (all attention/softmax/LSE reductions cast to `fp32`).
      4. Lightweight parameter budget (~1.9M trainable params) -> fits comfortably in <= 16 GB
         VRAM at `B = 8..16`, `192x192`, `D = 17` and converges in 3,000-5,000 steps (<= 15 CU).
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        spec: DinoVolTeacherSpec = DinoVolTeacherSpec(),
        use_refine1: bool = False,
        n_depths_s2: int = 5,
        n_depths_s4: int = 3,
        dropout_p: float = 0.10,
        stem_module: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.spec = spec
        self.base_channels = int(base_channels)
        self.use_refine1 = bool(use_refine1)

        # Lightweight InstanceNorm 3D stem (or drop-in swap with Phase-2 SteerableSO2Stem3D(InstanceNorm))
        if stem_module is not None:
            self.stem_3d = stem_module
        else:
            self.stem_3d = nn.Sequential(
                nn.Conv3d(in_channels, base_channels, kernel_size=(3, 5, 5), padding=(1, 2, 2), bias=False),
                nn.InstanceNorm3d(base_channels, affine=True),
                nn.SiLU(inplace=True),
            )

        # Fine-scale /1 3D teacher FiLM fusion BEFORE Z-pooling
        t1_ch = spec.skip1_dim + (spec.refine1_dim if use_refine1 else 0)
        self.fuse_s1 = ZeroInitFiLM3DFusion(base_channels, t1_ch, dropout_p=dropout_p)

        # Depth-attention + LSE Z-pooler (fp32 internal reductions)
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

        # 4-stage 2D U-Net encoder/decoder aligned with /1, /2, /4, /8 teacher scales
        c1, c2, c4, c8 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6
        self.enc1 = _ConvBlock2D(c1, c1, dropout_p=0.0)
        self.enc2 = _ConvBlock2D(c1, c2, dropout_p=dropout_p * 0.5)
        self.enc4 = _ConvBlock2D(c2, c4, dropout_p=dropout_p)
        self.enc8 = _ConvBlock2D(c4, c8, dropout_p=dropout_p)

        # Zero-init multi-scale teacher injectors at /2, /4, /8
        self.inject_s2 = ZeroInitScale2DInjector(c2, spec.skip2_dim * n_depths_s2, bottleneck_channels=c2, dropout_p=dropout_p)
        self.inject_s4 = ZeroInitScale2DInjector(c4, spec.skip4_dim * n_depths_s4, bottleneck_channels=c4 // 2, dropout_p=dropout_p)
        self.inject_s8 = ZeroInitScale2DInjector(c8, spec.embed_dim, bottleneck_channels=96, dropout_p=dropout_p + 0.05)

        self.dec4 = _ConvBlock2D(c8 + c4, c4, dropout_p=dropout_p * 0.5)
        self.dec2 = _ConvBlock2D(c4 + c2, c2, dropout_p=dropout_p * 0.5)
        self.dec1 = _ConvBlock2D(c2 + c1, c1, dropout_p=0.0)
        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def _pool_z_fp32(self, h3d: torch.Tensor) -> torch.Tensor:
        in_dtype = h3d.dtype
        f32 = h3d.to(torch.float32)
        D = f32.shape[2]
        logits = self.z_attn(h3d).squeeze(1).to(torch.float32)  # [B, D, H, W]
        # Asymmetric split-Gaussian prior favoring recto/core
        z_c = 0.5 * (D - 1)
        d = torch.arange(D, device=f32.device, dtype=torch.float32) - z_c
        prior = -0.5 * (F.relu(-d) / 2.5) ** 2 - 0.5 * (F.relu(d) / 4.5) ** 2
        w = F.softmax(logits + prior.view(1, D, 1, 1), dim=1)
        p_attn = torch.sum(f32 * w.unsqueeze(1), dim=2)
        tau = torch.exp(self.z_log_tau.to(torch.float32)).clamp(0.15, 8.0)
        p_lse = (torch.logsumexp(tau * f32, dim=2) - math.log(D)) / tau.squeeze(2)
        return self.z_proj(torch.cat([p_attn, p_lse], dim=1).to(dtype=in_dtype))

    def forward(
        self,
        x_eb_phys3: torch.Tensor,
        sampled_teacher: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_eb_phys3: `[B, C_in, D, H, W]` radiometrically normalized slab (`EB-Phys3`).
            sampled_teacher: optional dict from `CompassRoPEParitySampler` with keys
                `s1_3d`, `s2_2d`, `s4_2d`, `s8_2d`. If None, runs standalone student path!
        Returns:
            logits_2d: `[B, 1, H, W]` recto ink logits.
        """
        h3d = self.stem_3d(x_eb_phys3)
        if sampled_teacher is not None and "s1_3d" in sampled_teacher:
            h3d = self.fuse_s1(h3d, sampled_teacher["s1_3d"])

        h1 = self.enc1(self._pool_z_fp32(h3d))

        h2 = self.enc2(F.avg_pool2d(h1, kernel_size=2, stride=2))
        if sampled_teacher is not None and "s2_2d" in sampled_teacher:
            h2 = self.inject_s2(h2, sampled_teacher["s2_2d"])

        h4 = self.enc4(F.avg_pool2d(h2, kernel_size=2, stride=2))
        if sampled_teacher is not None and "s4_2d" in sampled_teacher:
            h4 = self.inject_s4(h4, sampled_teacher["s4_2d"])

        h8 = self.enc8(F.avg_pool2d(h4, kernel_size=2, stride=2))
        if sampled_teacher is not None and "s8_2d" in sampled_teacher:
            h8 = self.inject_s8(h8, sampled_teacher["s8_2d"])

        u4 = F.interpolate(h8, size=h4.shape[-2:], mode="bilinear", align_corners=False)
        u4 = self.dec4(torch.cat([u4, h4], dim=1))
        u2 = F.interpolate(u4, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.dec2(torch.cat([u2, h2], dim=1))
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, h1], dim=1))
        return self.head(u1)


def estimate_adapter_vram_and_cu(
    batch_size: int = 8,
    patch_hw: int = 192,
    depth_d: int = 17,
    use_cached_teacher: bool = True,
    steps: int = 4000,
    amp_bytes: int = 2,
) -> Dict[str, float]:
    """
    Analytical + structural VRAM (GB) and Colab Pro+ Compute Unit (CU) budget estimator for
    `DinoVolTeacherGuidedAdapter` on 1x L4 (24 GB, ~2.0 CU/hr) or A100-40GB (~6.5 CU/hr).
    """
    model = DinoVolTeacherGuidedAdapter(in_channels=3, base_channels=32, use_refine1=False)
    n_params = sum(p.numel() for p in model.parameters())
    # AdamW master fp32 weights + grads + m + v = 16 bytes/param; AMP copies = 2 bytes/param
    param_opt_gb = (n_params * 18.0) / (1024.0 ** 3)

    # Activations in bf16/fp16 (stem 3D + 2D U-Net + multi-scale teacher inputs + backward cache ~2.5x)
    act_3d = batch_size * 32 * depth_d * patch_hw * patch_hw * amp_bytes * 6.0
    act_2d = batch_size * (32 * patch_hw ** 2 + 64 * (patch_hw // 2) ** 2 + 128 * (patch_hw // 4) ** 2 + 192 * (patch_hw // 8) ** 2) * amp_bytes * 8.0
    teacher_in = batch_size * (
        32 * depth_d * patch_hw ** 2
        + 320 * (patch_hw // 2) ** 2
        + 384 * (patch_hw // 4) ** 2
        + 480 * (patch_hw // 8) ** 2
    ) * amp_bytes
    act_gb = (act_3d + act_2d + teacher_in) / (1024.0 ** 3)

    # Frozen backbone VRAM only needed if running online (otherwise 0 GB during training!)
    # g256_compassrope (depth=10, dim=480, mlp_ratio=7.2 SwiGLU + conv stem) ~ 43M params (~0.09 GB bf16)
    # + 96^3 forward activations (~0.45 GB bf16 with no_grad)
    frozen_backbone_gb = 0.0 if use_cached_teacher else (0.09 + 0.45 * min(batch_size, 4))
    overhead_gb = 1.25  # CUDA context + cuDNN workspace
    peak_vram_gb = param_opt_gb + act_gb + frozen_backbone_gb + overhead_gb

    # Conservative wall-clock step throughput on 1x L4 / A100:
    # Offline-cached teacher features: ~0.18 s/step on A100, ~0.42 s/step on L4
    # Online frozen 96^3 backbone forward: ~0.55 s/step on A100, ~1.35 s/step on L4
    sec_per_step_a100 = 0.18 if use_cached_teacher else 0.55
    sec_per_step_l4 = 0.42 if use_cached_teacher else 1.35
    cache_extract_cu = 0.5 if use_cached_teacher else 0.0
    cu_a100 = cache_extract_cu + (steps * sec_per_step_a100 / 3600.0) * 6.5
    cu_l4 = cache_extract_cu + (steps * sec_per_step_l4 / 3600.0) * 2.0

    return {
        "trainable_params": float(n_params),
        "param_opt_gb": round(param_opt_gb, 3),
        "activations_gb": round(act_gb, 3),
        "frozen_backbone_gb": round(frozen_backbone_gb, 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "est_cu_l4": round(cu_l4, 2),
        "est_cu_a100": round(cu_a100, 2),
        "est_hrs_l4": round((steps * sec_per_step_l4) / 3600.0, 2),
        "est_hrs_a100": round((steps * sec_per_step_a100) / 3600.0, 2),
    }


@torch.no_grad()
def robust_normalize_3d_torch(
    vol: torch.Tensor,
    *,
    max_quantile_elems: int = 262_144,
) -> torch.Tensor:
    """Pure-PyTorch equivalent of `dinovol_2` `A.Normalize("robust")` (`[1, 99]` clip -> median/MAD).

    Matches `external/villa/dinovol/dinovol_2/dataset/cuda_pipeline.py` to `< 2e-6` when
    `numel <= max_quantile_elems`, and uses deterministic isotropic 3D stride subsampling for
    larger cubes (e.g. `256^3`) so `torch.quantile` never hits PyTorch's 16M-element limit or
    allocates a separate `vc_reader` CUDA scratch pool. Returns `float32` zeros if `MAD <= 1e-6`.
    """
    if vol.ndim not in (3, 4, 5):
        raise ValueError(f"Expected 3D/4D/5D tensor for robust_normalize_3d_torch, got shape {tuple(vol.shape)}")

    q_levels = torch.tensor([0.01, 0.99], device=vol.device, dtype=torch.float32)
    q_med = torch.tensor(0.5, device=vol.device, dtype=torch.float32)

    def _norm_single(x3d: torch.Tensor) -> torch.Tensor:
        xf = x3d.to(dtype=torch.float32)
        numel = xf.numel()
        if numel == 0:
            return torch.zeros_like(xf)
        if numel <= int(max_quantile_elems):
            sample = xf.reshape(-1)
        else:
            stride = max(2, int(math.ceil((float(numel) / float(max_quantile_elems)) ** (1.0 / 3.0))))
            sample = xf[::stride, ::stride, ::stride].reshape(-1)
            while sample.numel() > int(max_quantile_elems):
                stride += 1
                sample = xf[::stride, ::stride, ::stride].reshape(-1)
        q_lohi = torch.quantile(sample, q_levels)
        lo, hi = q_lohi[0], q_lohi[1]
        clipped = xf.clamp(lo, hi)
        s_clip = sample.clamp(lo, hi)
        med = torch.quantile(s_clip, q_med)
        mad = torch.quantile((s_clip - med).abs(), q_med)
        if not bool(torch.isfinite(mad)) or float(mad.item()) <= 1e-6:
            return torch.zeros_like(clipped)
        return (clipped - med) / (1.4826 * mad)

    if vol.ndim == 3:
        return _norm_single(vol)
    if vol.ndim == 4:
        return torch.stack([_norm_single(vol[b]) for b in range(vol.shape[0])], dim=0)
    # 5D: [B, C, D, H, W]
    out_b = []
    for b in range(vol.shape[0]):
        out_c = [_norm_single(vol[b, c]) for c in range(vol.shape[1])]
        out_b.append(torch.stack(out_c, dim=0))
    return torch.stack(out_b, dim=0)


if __name__ == "__main__":
    print("turn3_operators.py loaded successfully. Run verification script for full stress tests.")
