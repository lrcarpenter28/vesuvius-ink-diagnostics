"""Papyrological CT & surface-volume feature extractors adapted from Janko (2016).

Adapts physical and structural reading/reconstruction techniques from:
  Richard Janko (2016), "How to Read and Reconstruct a Herculaneum Papyrus",
  Ars Edendi Lecture Series IV, pp. 117-161 (especially pp. 124-126 / Fig. 3-5
  on micro-hole light-traps vs. carbon ink, pp. 128-133 / Fig. 6-8 on kollesis
  precursor cracks and columnar layout, and pp. 145-149 / Fig. 13-15 on
  sovrapposti/sottoposti, circumference decline delta >= 2*pi*t, and sezioni).

All operators are strictly:
  - Read-only on input volumes/maps (SHA-256 verified: input_bytes_mutated == 0).
  - Non-generative (zero alphabet templates, zero inpainting/hallucination).
  - Physically scaled in micrometers (invariant across 8.640 um and 9.362 um scans).
  - Coordinate-free (no raw scroll coordinates emitted).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import ndimage as ndi


def _sha256_array(arr: np.ndarray) -> str:
    """Compute a read-only SHA-256 digest of a NumPy array's raw buffer."""
    view = np.ascontiguousarray(arr)
    return hashlib.sha256(view.view(np.uint8)).hexdigest()


def _ring_mean_2d(arr: np.ndarray, r_in_px: int, r_out_px: int) -> np.ndarray:
    """Fast exact square-annulus mean excluding the inner neighborhood."""
    r_in = max(1, int(r_in_px))
    r_out = max(r_in + 2, int(r_out_px))
    s_in = 2 * r_in + 1
    s_out = 2 * r_out + 1
    a_in = float(s_in * s_in)
    a_out = float(s_out * s_out)
    mean_out = ndi.uniform_filter(arr, size=s_out, mode="reflect")
    mean_in = ndi.uniform_filter(arr, size=s_in, mode="reflect")
    return (mean_out * a_out - mean_in * a_in) / (a_out - a_in)


def _normalize_slab_robust(ct_slab: np.ndarray) -> np.ndarray:
    """Robustly map CT intensities to ~[0, 1] using air/parenchyma quantiles."""
    slab = np.asarray(ct_slab, dtype=np.float32)
    air_ref = float(np.percentile(slab, 5.0))
    fg_candidates = slab[slab > air_ref + 1e-3]
    if fg_candidates.size < 16:
        fg_ref = float(np.max(slab))
    else:
        fg_ref = float(np.percentile(fg_candidates, 85.0))
    denom = max(fg_ref - air_ref, 1e-3)
    return np.clip((slab - air_ref) / denom, 0.0, 1.5).astype(np.float32)


def _structure_tensor_2d(
    img: np.ndarray,
    sigma_deriv: float,
    sigma_int: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return dominant fiber tangent (t_z, t_u), coherence [0, 1], and angle (rad)."""
    gz = ndi.gaussian_filter(img, sigma=sigma_deriv, order=(1, 0), mode="reflect")
    gu = ndi.gaussian_filter(img, sigma=sigma_deriv, order=(0, 1), mode="reflect")
    j_zz = ndi.gaussian_filter(gz * gz, sigma=sigma_int, mode="reflect")
    j_uu = ndi.gaussian_filter(gu * gu, sigma=sigma_int, mode="reflect")
    j_zu = ndi.gaussian_filter(gz * gu, sigma=sigma_int, mode="reflect")

    trace = j_zz + j_uu
    diff = j_zz - j_uu
    rad = np.hypot(diff, 2.0 * j_zu)
    lam1 = 0.5 * (trace + rad)
    lam2 = np.maximum(0.0, 0.5 * (trace - rad))
    coherence = (lam1 - lam2) / (lam1 + lam2 + 1e-8)

    # Principal gradient angle is 0.5 * atan2(2*j_zu, j_zz - j_uu);
    # fiber tangent is perpendicular to the gradient direction.
    theta_grad = 0.5 * np.arctan2(2.0 * j_zu, diff)
    theta_tan = theta_grad + 0.5 * np.pi
    t_z = np.cos(theta_tan)
    t_u = np.sin(theta_tan)
    return t_z, t_u, coherence.astype(np.float32), theta_tan.astype(np.float32)


@dataclass(frozen=True)
class MicroHoleVsInkResult:
    """Micro-hole light-trap vs. intact-lamina ink discrimination maps (Janko pp. 124-126)."""

    micro_hole_prob: np.ndarray
    steep_fold_shadow_prob: np.ndarray
    parenchyma_support_deficit: np.ndarray
    virtual_rti_pit_score: np.ndarray
    fiber_continuity_break: np.ndarray
    sub_aperture_trap_mask: np.ndarray
    ink_retention_weight: np.ndarray
    weighted_ink_prob_2d: np.ndarray | None
    voxel_um: float
    input_bytes_mutated: int


def compute_micro_hole_vs_ink_features(
    ct_slab: np.ndarray,
    ink_prob_2d: np.ndarray | None = None,
    voxel_um: float = 9.362,
) -> MicroHoleVsInkResult:
    """Separate Janko sub-aperture micro-holes and steep folds from intact-lamina ink.

    Expects `ct_slab` of shape `(D_nu, H_z, W_u)` where axis 0 runs along the local
    sheet normal from above the recto face (index 0) into the papyrus body.
    """
    if ct_slab.ndim != 3:
        raise ValueError(f"ct_slab must be 3D (D_nu, H_z, W_u), got {ct_slab.shape}")
    if voxel_um <= 0.0:
        raise ValueError(f"voxel_um must be positive, got {voxel_um}")

    h_before = _sha256_array(ct_slab)
    ink_before = _sha256_array(ink_prob_2d) if ink_prob_2d is not None else None

    d_nu, h_z, w_u = ct_slab.shape
    norm = _normalize_slab_robust(ct_slab)

    # 1. Core parenchyma support deficit relative to intact surrounding annulus
    # Integrate positive parenchyma support along the normal ray (in um-equivalent) so tilted/folded
    # intact sheets retain full support (deficit == 0), while through-holes and pits drop sharply.
    s_core = (
        np.clip(norm - 0.20, 0.0, 1.0).sum(axis=0) * (float(voxel_um) / 65.0)
    ).astype(np.float32)

    r_in_px = max(2, int(round(110.0 / voxel_um)))
    r_out_px = max(r_in_px + 3, int(round(320.0 / voxel_um)))
    s_annulus = _ring_mean_2d(s_core, r_in_px=r_in_px, r_out_px=r_out_px)
    parenchyma_support_deficit = np.clip(
        (s_annulus - s_core) / (np.maximum(s_annulus, 0.15) + 1e-6), 0.0, 1.0
    ).astype(np.float32)

    # 2. Virtual 8-azimuth CT-RTI surface relief, inward pit depression & steep fold gradient
    # Continuous first-crossing depth along +nu (from above recto surface into sheet).
    # Clamp pure air (norm <= 0.15) to exact p_air = 1.0 so noise in air does not cause
    # geometric cumprod attenuation at deeper sheet positions.
    p_air = np.clip((0.45 - norm) / 0.30, 0.0, 1.0)
    entry_um = (np.cumprod(p_air, axis=0).sum(axis=0) * voxel_um).astype(np.float32)

    sigma_surf = max(0.75, 10.0 / voxel_um)
    h_surf = ndi.gaussian_filter(entry_um, sigma=sigma_surf, mode="reflect")
    dh_dz = ndi.gaussian_filter(entry_um, sigma=sigma_surf, order=(1, 0), mode="reflect") / voxel_um
    dh_du = ndi.gaussian_filter(entry_um, sigma=sigma_surf, order=(0, 1), mode="reflect") / voxel_um
    grad_mag = np.hypot(dh_dz, dh_du).astype(np.float32)

    # Surface normal and synthetic 8-azimuth Lambertian raking-light response (20 deg elevation)
    inv_norm = 1.0 / np.sqrt(1.0 + dh_dz * dh_dz + dh_du * dh_du)
    n_z = -dh_dz * inv_norm
    n_u = -dh_du * inv_norm
    n_v = inv_norm

    elev = math.radians(20.0)
    cos_e = math.cos(elev)
    sin_e = math.sin(elev)
    rti_views = []
    for k in range(8):
        phi = 2.0 * math.pi * k / 8.0
        lz = cos_e * math.sin(phi)
        lu = cos_e * math.cos(phi)
        lv = sin_e
        rti_views.append(np.maximum(0.0, n_z * lz + n_u * lu + n_v * lv))
    rti_azimuth_std = np.std(np.stack(rti_views, axis=0), axis=0).astype(np.float32)

    # Inward pit depth relative to surrounding surface annulus
    h_annulus = _ring_mean_2d(h_surf, r_in_px=r_in_px, r_out_px=r_out_px)
    pit_depth_um = np.maximum(0.0, entry_um - h_annulus)
    pit_term = 1.0 - np.exp(-((pit_depth_um / 26.0) ** 2))
    rti_pit_gate = np.clip(pit_depth_um / 14.0 + parenchyma_support_deficit, 0.0, 1.0)
    virtual_rti_pit_score = np.clip(
        0.70 * pit_term + 0.30 * np.clip(rti_azimuth_std / 0.22, 0.0, 1.0) * rti_pit_gate,
        0.0,
        1.0,
    ).astype(np.float32)

    # Steep fold wall: high smooth surface slope WITHOUT localized core support dropout
    steep_fold_shadow_prob = np.clip(
        (1.0 - np.exp(-((grad_mag / 0.55) ** 2))) * (1.0 - 0.75 * parenchyma_support_deficit),
        0.0,
        1.0,
    ).astype(np.float32)

    # 3. In-plane fiber-continuity break along dominant local fiber tangent
    t_z, t_u, _coh, _theta = _structure_tensor_2d(
        s_core,
        sigma_deriv=max(0.8, 12.0 / voxel_um),
        sigma_int=max(2.0, 60.0 / voxel_um),
    )
    step_px = max(2.0, 140.0 / voxel_um)
    zz, uu = np.meshgrid(
        np.arange(h_z, dtype=np.float32),
        np.arange(w_u, dtype=np.float32),
        indexing="ij",
    )
    s_plus = ndi.map_coordinates(
        s_core, [zz + step_px * t_z, uu + step_px * t_u], order=1, mode="nearest"
    )
    s_minus = ndi.map_coordinates(
        s_core, [zz - step_px * t_z, uu - step_px * t_u], order=1, mode="nearest"
    )
    flank_support = 0.5 * (s_plus + s_minus)
    fiber_continuity_break = np.clip(
        (flank_support - s_core) / (np.maximum(flank_support, 0.15) + 1e-6), 0.0, 1.0
    ).astype(np.float32)

    # 4. Sub-aperture light-trap mask (Janko p. 124: holes too small to reveal backing, ~25-450 um)
    raw_hole_cand = (parenchyma_support_deficit > 0.30) | (pit_depth_um > 22.0)
    labeled, n_comp = ndi.label(raw_hole_cand)
    sub_aperture_trap_mask = np.zeros((h_z, w_u), dtype=bool)
    if n_comp > 0:
        counts = np.bincount(labeled.ravel())
        for cid in range(1, n_comp + 1):
            d_eq_um = 2.0 * math.sqrt(float(counts[cid]) / math.pi) * voxel_um
            if 20.0 <= d_eq_um <= 450.0:
                sub_aperture_trap_mask[labeled == cid] = True

    micro_hole_prob = np.clip(
        0.45 * parenchyma_support_deficit
        + 0.30 * virtual_rti_pit_score
        + 0.25 * fiber_continuity_break,
        0.0,
        1.0,
    ).astype(np.float32)

    ink_retention_weight = np.clip(
        (1.0 - 0.88 * micro_hole_prob) * (1.0 - 0.72 * steep_fold_shadow_prob),
        0.05,
        1.0,
    ).astype(np.float32)

    weighted_ink = None
    if ink_prob_2d is not None:
        if ink_prob_2d.shape != (h_z, w_u):
            raise ValueError(
                f"ink_prob_2d shape {ink_prob_2d.shape} != slab XY {(h_z, w_u)}"
            )
        weighted_ink = (
            np.asarray(ink_prob_2d, dtype=np.float32) * ink_retention_weight
        ).astype(np.float32)

    mutated = int(_sha256_array(ct_slab) != h_before)
    if ink_prob_2d is not None:
        mutated += int(_sha256_array(ink_prob_2d) != ink_before)

    return MicroHoleVsInkResult(
        micro_hole_prob=micro_hole_prob,
        steep_fold_shadow_prob=steep_fold_shadow_prob,
        parenchyma_support_deficit=parenchyma_support_deficit,
        virtual_rti_pit_score=virtual_rti_pit_score,
        fiber_continuity_break=fiber_continuity_break,
        sub_aperture_trap_mask=sub_aperture_trap_mask,
        ink_retention_weight=ink_retention_weight,
        weighted_ink_prob_2d=weighted_ink,
        voxel_um=float(voxel_um),
        input_bytes_mutated=mutated,
    )


@dataclass(frozen=True)
class LayerJumpResult:
    """Sovrapposti (overlying) and sottoposti (underlying) layer-jump diagnostics."""

    delta_nu_um: np.ndarray
    sovrapposto_mask: np.ndarray
    sottoposto_mask: np.ndarray
    layer_jump_boundary_score: np.ndarray
    fiber_twist_sin2: np.ndarray
    same_height_circumference_ncc: float | None
    diagonal_shifted_ncc: float | None
    voxel_um: float
    input_bytes_mutated: int


def _masked_ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Compute Pearson NCC inside boolean mask."""
    if int(mask.sum()) < 16:
        return 0.0
    va = a[mask].astype(np.float64)
    vb = b[mask].astype(np.float64)
    va = va - va.mean()
    vb = vb - vb.mean()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


def detect_sovrapposti_sottoposti_layer_jumps(
    ct_slab: np.ndarray,
    voxel_um: float = 9.362,
    jump_thresh_um: float = 22.0,
    adj_wrap_2d: np.ndarray | None = None,
    max_axial_drift_um: float = 40.0,
) -> LayerJumpResult:
    """Detect overlying (sovrapposti) / underlying (sottoposti) displaced layers.

    Also verifies Janko's p. 147 same-height rule ("rolls were never wound diagonally")
    when an adjacent-circumference reference slice `adj_wrap_2d` is provided.
    """
    if ct_slab.ndim != 3:
        raise ValueError(f"ct_slab must be 3D (D_nu, H_z, W_u), got {ct_slab.shape}")

    h_before = _sha256_array(ct_slab)
    adj_before = _sha256_array(adj_wrap_2d) if adj_wrap_2d is not None else None

    d_nu, h_z, w_u = ct_slab.shape
    norm = _normalize_slab_robust(ct_slab)
    nu_um = (np.arange(d_nu, dtype=np.float32) * voxel_um)[:, None, None]
    w_mat = np.clip(norm - 0.28, 0.0, None) ** 2
    w_sum = w_mat.sum(axis=0)
    valid = w_sum > 0.08 * float(np.percentile(w_sum, 90.0) + 1e-6)

    nu_star_um = np.where(
        valid, (w_mat * nu_um).sum(axis=0) / np.maximum(w_sum, 1e-6), np.nan
    )
    nu_bg_um = float(np.nanmedian(nu_star_um)) if np.any(valid) else 0.5 * d_nu * voxel_um
    delta_raw = np.where(valid, nu_star_um - nu_bg_um, 0.0).astype(np.float32)
    delta_nu_um = ndi.gaussian_filter(
        delta_raw, sigma=max(0.75, 10.0 / voxel_um), mode="reflect"
    ).astype(np.float32)

    sovrapposto_mask = valid & (delta_nu_um <= -float(jump_thresh_um))
    sottoposto_mask = valid & (delta_nu_um >= float(jump_thresh_um))

    gz = ndi.gaussian_filter(delta_nu_um, sigma=max(0.75, 10.0 / voxel_um), order=(1, 0)) / voxel_um
    gu = ndi.gaussian_filter(delta_nu_um, sigma=max(0.75, 10.0 / voxel_um), order=(0, 1)) / voxel_um
    grad_jump = np.hypot(gz, gu)
    layer_jump_boundary_score = (1.0 - np.exp(-((grad_jump / 1.2) ** 2))).astype(np.float32)

    # Extract local peak-surface texture slice at rounded nu_star index
    peak_idx = np.clip(
        np.round(np.where(valid, nu_star_um / voxel_um, d_nu // 2)).astype(np.int64),
        0,
        d_nu - 1,
    )
    zz, uu = np.meshgrid(np.arange(h_z), np.arange(w_u), indexing="ij")
    local_surf_2d = norm[peak_idx, zz, uu]

    _tz, _tu, _coh, theta_local = _structure_tensor_2d(
        local_surf_2d,
        sigma_deriv=max(0.8, 12.0 / voxel_um),
        sigma_int=max(2.0, 45.0 / voxel_um),
    )
    bg_mask = valid & (~sovrapposto_mask) & (~sottoposto_mask)
    if int(bg_mask.sum()) >= 16:
        # Orientation is pi-periodic: compute circular mean of 2*theta
        ang2 = 2.0 * theta_local[bg_mask]
        theta_bg = 0.5 * math.atan2(float(np.mean(np.sin(ang2))), float(np.mean(np.cos(ang2))))
    else:
        theta_bg = 0.0
    fiber_twist_sin2 = (np.sin(theta_local - theta_bg) ** 2).astype(np.float32)

    same_height_ncc: float | None = None
    diag_shifted_ncc: float | None = None
    if adj_wrap_2d is not None:
        if adj_wrap_2d.shape != (h_z, w_u):
            raise ValueError(
                f"adj_wrap_2d shape {adj_wrap_2d.shape} != slab XY {(h_z, w_u)}"
            )
        adj_f = np.asarray(adj_wrap_2d, dtype=np.float32)
        candidate_masks = [
            m for m in (sottoposto_mask, sovrapposto_mask) if int(m.sum()) >= 16
        ]
        if not candidate_masks:
            candidate_masks = [valid]

        max_dz = max(1, int(round(max_axial_drift_um / voxel_um)))
        max_du = min(10, max(2, w_u // 16))
        best_same = -1.0
        best_mask = candidate_masks[0]
        for cmask in candidate_masks:
            for dz in range(-max_dz, max_dz + 1):
                for du in range(-max_du, max_du + 1, 2):
                    shifted = np.roll(np.roll(adj_f, dz, axis=0), du, axis=1)
                    c = _masked_ncc(local_surf_2d, shifted, cmask)
                    if c > best_same:
                        best_same = c
                        best_mask = cmask
        same_height_ncc = float(best_same)

        diag_dz = max(max_dz + 6, min(h_z // 3, int(round(180.0 / voxel_um))))
        diag_scores = []
        for sign in (-1, 1):
            for du in range(-max_du, max_du + 1, 2):
                shifted = np.roll(np.roll(adj_f, sign * diag_dz, axis=0), du, axis=1)
                diag_scores.append(_masked_ncc(local_surf_2d, shifted, best_mask))
        diag_shifted_ncc = float(max(diag_scores)) if diag_scores else 0.0

    mutated = int(_sha256_array(ct_slab) != h_before)
    if adj_wrap_2d is not None:
        mutated += int(_sha256_array(adj_wrap_2d) != adj_before)

    return LayerJumpResult(
        delta_nu_um=delta_nu_um,
        sovrapposto_mask=sovrapposto_mask,
        sottoposto_mask=sottoposto_mask,
        layer_jump_boundary_score=layer_jump_boundary_score,
        fiber_twist_sin2=fiber_twist_sin2,
        same_height_circumference_ncc=same_height_ncc,
        diagonal_shifted_ncc=diag_shifted_ncc,
        voxel_um=float(voxel_um),
        input_bytes_mutated=mutated,
    )


@dataclass(frozen=True)
class KollesisSignatureResult:
    """Two-clue kollesis join detector vs. isolated vertical crack (Janko pp. 131-133, Fig. 7)."""

    kollesis_confidence: float
    is_isolated_crack: bool
    detected_step_u_mm: float
    precursor_crack_offset_mm: float | None
    overlap_thickness_ratio: float
    upper_recto_fiber_bridge: float
    diagonal_glutinator_score: float
    voxel_um: float
    input_bytes_mutated: int


def detect_kollesis_paired_signature(
    ct_slab: np.ndarray,
    voxel_um: float = 9.362,
    expected_overlap_mm: tuple[float, float] = (8.0, 18.0),
) -> KollesisSignatureResult:
    """Distinguish a genuine paired kollesis join from an isolated vertical fracture.

    Checks Janko's paired physical criteria (pp. 131-132, Fig. 7):
      1. Lamina thickness step (2-sheet overlap -> 1-sheet transition).
      2. Precursor vertical crack/edge 10-15 mm before the visible kollesis step,
         bridged continuously by upper-layer horizontal recto fibers.
      3. Localized skew/diagonal fibers glued down by the glutinator near the step.
    """
    if ct_slab.ndim != 3:
        raise ValueError(f"ct_slab must be 3D (D_nu, H_z, W_u), got {ct_slab.shape}")

    h_before = _sha256_array(ct_slab)
    d_nu, h_z, w_u = ct_slab.shape
    norm = _normalize_slab_robust(ct_slab)

    px_per_mm = 1000.0 / float(voxel_um)
    # 1. Effective lamina thickness profile T(u) in um
    mat_mask = (norm > 0.35).astype(np.float32)
    t_zu = mat_mask.sum(axis=0) * float(voxel_um)
    t_u = np.median(t_zu, axis=0)
    sigma_u = max(1.0, 0.35 * px_per_mm)
    t_smooth = ndi.gaussian_filter1d(t_u, sigma=sigma_u, mode="nearest")
    dt_du = ndi.gaussian_filter1d(t_u, sigma=sigma_u, order=1, mode="nearest")

    # Exclude thin boundary margins
    margin_px = max(3, int(round(1.0 * px_per_mm)))
    if w_u <= 2 * margin_px + 4:
        margin_px = 1

    # Prefer the visible upper-sheet step (where overlying sheet terminates) when present
    half_d = max(1, d_nu // 2)
    upper_2d = np.mean(norm[:half_d], axis=0)
    lower_2d = np.mean(norm[half_d:], axis=0)
    upper_u = np.median(upper_2d, axis=0)
    lower_u = np.median(lower_2d, axis=0)

    du_upper = np.abs(ndi.gaussian_filter1d(upper_u, sigma=sigma_u, order=1, mode="nearest"))
    step_score_u = np.abs(dt_du) * (0.25 + 0.75 * (du_upper / (float(np.max(du_upper)) + 1e-6)))
    step_idx = int(np.argmax(step_score_u[margin_px : w_u - margin_px])) + margin_px
    step_sign = -1 if dt_du[step_idx] < 0 else 1  # -1 => thicker overlap on left

    # Compare thickness inside overlap window (left if step_sign < 0, else right) vs single sheet
    win_px = max(2, int(round(3.0 * px_per_mm)))
    if step_sign < 0:
        thick_seg = t_smooth[max(0, step_idx - win_px) : step_idx]
        thin_seg = t_smooth[step_idx + 1 : min(w_u, step_idx + 1 + win_px)]
    else:
        thin_seg = t_smooth[max(0, step_idx - win_px) : step_idx]
        thick_seg = t_smooth[step_idx + 1 : min(w_u, step_idx + 1 + win_px)]

    t_thick = float(np.median(thick_seg)) if thick_seg.size else float(np.median(t_smooth))
    t_thin = float(np.median(thin_seg)) if thin_seg.size else float(np.median(t_smooth))
    overlap_ratio = t_thick / max(t_thin, 1e-3)
    overlap_step_score = float(np.clip((overlap_ratio - 1.15) / 0.65, 0.0, 1.0))

    # 2. Precursor crack search 8-18 mm on the thicker (overlap) side + upper recto fiber continuity
    lower_dip = np.maximum(0.0, ndi.gaussian_filter1d(lower_u, max(2.0, 1.2 * px_per_mm)) - lower_u)
    lower_edge = np.abs(ndi.gaussian_filter1d(lower_u, max(1.0, 0.25 * px_per_mm), order=1))
    precursor_signal = lower_dip / (float(np.max(lower_dip)) + 1e-6) * 0.55 + lower_edge / (
        float(np.max(lower_edge)) + 1e-6
    ) * 0.45

    min_off_px = max(2, int(round(expected_overlap_mm[0] * px_per_mm)))
    max_off_px = max(min_off_px + 2, int(round(expected_overlap_mm[1] * px_per_mm)))
    if step_sign < 0:
        c0 = max(margin_px, step_idx - max_off_px)
        c1 = max(c0 + 1, step_idx - min_off_px)
    else:
        c0 = min(w_u - margin_px - 1, step_idx + min_off_px)
        c1 = min(w_u - margin_px, step_idx + max_off_px)

    precursor_offset_mm: float | None = None
    precursor_pair_score = 0.0
    upper_fiber_bridge = 0.0

    if c1 > c0:
        local_sig = precursor_signal[c0:c1]
        best_c = int(np.argmax(local_sig)) + c0
        peak_val = float(local_sig[best_c - c0])
        bg_med = float(np.median(precursor_signal))
        crack_prom = float(np.clip((peak_val - bg_med) / max(1.0 - bg_med, 0.15), 0.0, 1.0))

        # Check that upper sheet remains unbroken right across the precursor crack and overlap interior
        pad_u = max(1, int(round(0.4 * px_per_mm)))
        lo_u = min(best_c, step_idx) + pad_u
        hi_u = max(best_c, step_idx) - pad_u
        if hi_u <= lo_u:
            lo_u, hi_u = min(best_c, step_idx), max(best_c, step_idx)
        upper_span = upper_2d[:, lo_u : hi_u + 1]
        upper_overlap_med = float(np.median(upper_u[lo_u : hi_u + 1])) + 1e-6
        upper_min_at_crack = float(
            np.min(upper_u[max(0, best_c - 1) : min(w_u, best_c + 2)])
        )
        unbroken_ratio = float(np.clip(upper_min_at_crack / upper_overlap_med, 0.0, 1.0))

        # Horizontal fiber dominance on upper span (|dI/dz| > |dI/du| => horizontal stripes)
        if upper_span.shape[1] >= 3:
            gz_u = np.abs(ndi.gaussian_filter(upper_span, sigma=1.0, order=(1, 0)))
            gu_u = np.abs(ndi.gaussian_filter(upper_span, sigma=1.0, order=(0, 1)))
            horiz_dom = float(np.mean(gz_u) / (np.mean(gz_u) + np.mean(gu_u) + 1e-6))
        else:
            horiz_dom = 0.5
        upper_fiber_bridge = float(
            np.clip(unbroken_ratio * np.clip((horiz_dom - 0.35) / 0.40, 0.0, 1.0), 0.0, 1.0)
        )

        if crack_prom > 0.25 and overlap_step_score > 0.20:
            precursor_offset_mm = float(abs(step_idx - best_c) / px_per_mm)
            precursor_pair_score = float(
                np.clip(crack_prom * (0.35 + 0.65 * upper_fiber_bridge), 0.0, 1.0)
            )

    # 3. Diagonal glutinator fibers (20-70 deg from horizontal) near the visible kollesis step
    band_hw = max(2, int(round(2.5 * px_per_mm)))
    b0 = max(0, step_idx - band_hw)
    b1 = min(w_u, step_idx + band_hw + 1)
    surf_2d = np.mean(norm, axis=0)
    _tz, _tu, coh, theta = _structure_tensor_2d(
        surf_2d,
        sigma_deriv=max(0.8, 0.08 * px_per_mm),
        sigma_int=max(1.5, 0.25 * px_per_mm),
    )
    # Angle folded to [0, pi/2] relative to horizontal axis u (theta_tan=pi/2 is horizontal, 0 is vertical)
    ang_from_horiz = np.abs(((theta % math.pi) - 0.5 * math.pi))
    is_diag = (ang_from_horiz >= math.radians(20.0)) & (ang_from_horiz <= math.radians(70.0)) & (coh > 0.25)
    diag_near = float(np.mean(is_diag[:, b0:b1])) if b1 > b0 else 0.0
    diag_bg = float(np.mean(is_diag))
    diagonal_glutinator_score = float(np.clip((diag_near - 0.5 * diag_bg) / 0.28, 0.0, 1.0))

    # Gate kollesis confidence by true overlap thickness step so isolated cracks score low
    raw_conf = 0.45 * overlap_step_score + 0.35 * precursor_pair_score + 0.20 * diagonal_glutinator_score
    kollesis_confidence = float(np.clip(raw_conf * (0.25 + 0.75 * overlap_step_score), 0.0, 1.0))

    # Isolated through-sheet crack: sharp full-thickness dip without a 2-to-1 overlap step
    full_u = np.median(t_zu, axis=0)
    full_dip = float(np.max(np.maximum(0.0, np.median(full_u) - full_u)) / max(np.median(full_u), 1e-3))
    is_isolated_crack = bool((overlap_step_score < 0.30) and (full_dip > 0.35))

    mutated = int(_sha256_array(ct_slab) != h_before)
    return KollesisSignatureResult(
        kollesis_confidence=kollesis_confidence,
        is_isolated_crack=is_isolated_crack,
        detected_step_u_mm=float(step_idx / px_per_mm),
        precursor_crack_offset_mm=precursor_offset_mm,
        overlap_thickness_ratio=float(overlap_ratio),
        upper_recto_fiber_bridge=upper_fiber_bridge,
        diagonal_glutinator_score=diagonal_glutinator_score,
        voxel_um=float(voxel_um),
        input_bytes_mutated=mutated,
    )


@dataclass(frozen=True)
class ColumnarLayoutResult:
    """Herculaneum prose line pitch, vacat intercolumnium, and paragraphos-vs-fiber metrics."""

    line_pitch_mm: float | None
    line_periodicity_snr: float
    vacat_intercolumnium_contrast: float
    paragraphos_vs_fiber_score: float
    voxel_um: float
    input_bytes_mutated: int


def compute_columnar_vacat_and_line_layout_features(
    ink_map_2d: np.ndarray,
    ct_surface_2d: np.ndarray | None = None,
    voxel_um: float = 9.362,
) -> ColumnarLayoutResult:
    """Extract literary prose layout priors (Janko pp. 124, 128-130, 148-149)."""
    if ink_map_2d.ndim != 2:
        raise ValueError(f"ink_map_2d must be 2D (H_z, W_u), got {ink_map_2d.shape}")

    h_before = _sha256_array(ink_map_2d)
    ct_before = _sha256_array(ct_surface_2d) if ct_surface_2d is not None else None

    h_z, w_u = ink_map_2d.shape
    ink = np.asarray(ink_map_2d, dtype=np.float32)
    px_per_mm = 1000.0 / float(voxel_um)

    # 1. Axial line-pitch periodicity in Herculaneum prose band [3.5, 7.5] mm
    p_z = ink.mean(axis=1)
    p_z = p_z - float(np.mean(p_z))
    win = np.hanning(h_z).astype(np.float32)
    spec = np.abs(np.fft.rfft(p_z * win)) ** 2
    freqs_per_mm = np.fft.rfftfreq(h_z, d=float(voxel_um) / 1000.0)
    # Period in [3.5, 7.5] mm => freq in [1/7.5, 1/3.5] cycles/mm
    band = (freqs_per_mm >= (1.0 / 7.5)) & (freqs_per_mm <= (1.0 / 3.5))
    valid_spec = spec[1:] if spec.size > 1 else spec
    noise_floor = float(np.median(valid_spec)) + 1e-10
    if np.any(band):
        band_idx = np.where(band)[0]
        best_k = int(band_idx[int(np.argmax(spec[band_idx]))])
        peak_p = float(spec[best_k])
        line_pitch_mm: float | None = float(1.0 / freqs_per_mm[best_k])
        line_periodicity_snr = float(peak_p / noise_floor)
    else:
        line_pitch_mm = None
        line_periodicity_snr = 0.0

    # 2. Tangential vacat intercolumnium contrast (restricting to intact papyrus when CT given)
    if ct_surface_2d is not None:
        if ct_surface_2d.shape != (h_z, w_u):
            raise ValueError(
                f"ct_surface_2d shape {ct_surface_2d.shape} != ink_map_2d {(h_z, w_u)}"
            )
        ct_f = np.asarray(ct_surface_2d, dtype=np.float32)
        intact = ct_f > float(np.percentile(ct_f, 10.0)) * 0.5
        col_valid = intact.mean(axis=0) > 0.5
    else:
        ct_f = None
        col_valid = np.ones(w_u, dtype=bool)

    p_u = ink.mean(axis=0)
    p_u_smooth = ndi.gaussian_filter1d(p_u, sigma=max(1.0, 0.8 * px_per_mm), mode="nearest")
    vals = p_u_smooth[col_valid] if int(col_valid.sum()) >= 8 else p_u_smooth
    q85 = float(np.percentile(vals, 85.0))
    q15 = float(np.percentile(vals, 15.0))
    vacat_contrast = float(np.clip((q85 - q15) / (q85 + 1e-6), 0.0, 1.0))

    # 3. Paragraphos (finite ~2-9 mm horizontal stroke) vs. full-width continuous recto fiber
    ink_thr = max(0.35, float(np.percentile(ink, 95.0)) * 0.6)
    comp_map, n_comp = ndi.label(ink >= ink_thr)
    best_para = 0.0
    if n_comp > 0:
        slices = ndi.find_objects(comp_map)
        for cid, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            z0, z1 = sl[0].start, sl[0].stop
            u0, u1 = sl[1].start, sl[1].stop
            hz_c = max(1, z1 - z0)
            wu_c = max(1, u1 - u0)
            aspect = float(wu_c) / float(hz_c)
            len_mm = float(wu_c) / px_per_mm
            width_frac = float(wu_c) / float(w_u)
            if aspect >= 3.0 and (2.0 <= len_mm <= 9.5) and width_frac < 0.55:
                # Penalize if CT shows a full-width continuous fiber ridge across the entire strip
                fiber_pen = 1.0
                if ct_f is not None:
                    row_band = ct_f[z0:z1, :]
                    inside_m = float(np.mean(row_band[:, u0:u1]))
                    outside_cols = np.ones(w_u, dtype=bool)
                    outside_cols[u0:u1] = False
                    if np.any(outside_cols):
                        outside_m = float(np.mean(row_band[:, outside_cols]))
                        bg_m = float(np.mean(ct_f))
                        if abs(outside_m - bg_m) > 0.7 * abs(inside_m - bg_m) and abs(outside_m - bg_m) > 1e-3:
                            fiber_pen = 0.25
                cand = float(np.clip((aspect - 2.0) / 8.0, 0.0, 1.0)) * fiber_pen
                if cand > best_para:
                    best_para = cand

    mutated = int(_sha256_array(ink_map_2d) != h_before)
    if ct_surface_2d is not None:
        mutated += int(_sha256_array(ct_surface_2d) != ct_before)

    return ColumnarLayoutResult(
        line_pitch_mm=line_pitch_mm,
        line_periodicity_snr=line_periodicity_snr,
        vacat_intercolumnium_contrast=vacat_contrast,
        paragraphos_vs_fiber_score=float(best_para),
        voxel_um=float(voxel_um),
        input_bytes_mutated=mutated,
    )


@dataclass(frozen=True)
class CircumferenceAuditResult:
    """Janko-Essler winding circumference decline & sezioni harmonic audit (pp. 130-131, 145-148)."""

    deltas_mm: tuple[float, ...]
    min_theoretical_decline_mm: float
    implied_thickness_mm: float
    is_monotone_valid: bool
    fold_back_violation_indices: tuple[int, ...]
    under_thickness_indices: tuple[int, ...]
    sezioni_harmonics_mm: dict[int, tuple[float, ...]]
    essler_column_phases_mm: tuple[float, ...] | None
    essler_step_shifts_mm: tuple[float, ...] | None


def audit_winding_circumference_decline(
    circumferences_mm: Sequence[float],
    sheet_thickness_mm: float = 0.15,
    column_width_mm: float | None = None,
    tolerance_frac: float = 0.25,
) -> CircumferenceAuditResult:
    """Validate inward winding circumferences against Janko's delta >= 2*pi*t bound.

    Also computes carbonization fracture sezioni harmonics (C_k / m, m=2..6) and
    Essler modular arithmetic column-edge phase offsets when `column_width_mm` is given.
    """
    c_vals = [float(c) for c in circumferences_mm]
    if len(c_vals) < 2:
        raise ValueError("circumferences_mm must contain at least 2 turns")
    if sheet_thickness_mm <= 0.0:
        raise ValueError("sheet_thickness_mm must be positive")

    deltas = [c_vals[i] - c_vals[i + 1] for i in range(len(c_vals) - 1)]
    min_theo = 2.0 * math.pi * float(sheet_thickness_mm)
    min_allowed = min_theo * (1.0 - float(tolerance_frac))

    fold_back = tuple(i for i, d in enumerate(deltas) if d < 0.0)
    under_thick = tuple(i for i, d in enumerate(deltas) if 0.0 <= d < min_allowed)
    pos_deltas = [d for d in deltas if d > 0.0]
    implied_t = (
        float(np.median(pos_deltas) / (2.0 * math.pi)) if pos_deltas else 0.0
    )

    harmonics = {
        m: tuple(round(c / float(m), 4) for c in c_vals)
        for m in (2, 3, 4, 5, 6)
    }

    phases: tuple[float, ...] | None = None
    shifts: tuple[float, ...] | None = None
    if column_width_mm is not None:
        if column_width_mm <= 0.0:
            raise ValueError("column_width_mm must be positive")
        w_col = float(column_width_mm)
        cum = 0.0
        phase_list = [0.0]
        for c in c_vals[:-1]:
            cum += c
            phase_list.append(round(cum % w_col, 4))
        phases = tuple(phase_list)
        shifts = tuple(round(c % w_col, 4) for c in c_vals)

    return CircumferenceAuditResult(
        deltas_mm=tuple(round(d, 5) for d in deltas),
        min_theoretical_decline_mm=float(min_theo),
        implied_thickness_mm=implied_t,
        is_monotone_valid=(len(fold_back) == 0 and len(under_thick) == 0),
        fold_back_violation_indices=fold_back,
        under_thickness_indices=under_thick,
        sezioni_harmonics_mm=harmonics,
        essler_column_phases_mm=phases,
        essler_step_shifts_mm=shifts,
    )
