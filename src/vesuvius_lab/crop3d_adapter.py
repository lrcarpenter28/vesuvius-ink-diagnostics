"""Prize-legal 3D crop (`<= 2.5 mm`) normal-slab adapter for Phase-2 2.5D/3D-stem ink readers.

Bridges crop-local surface extractors (e.g. `AlexSychovUN/atlas-mini-h-allowed` / `incrop-3d-ink`)
into multi-channel physics readers (`EB-Dual` / `EB-Phys3` + `AntiBleedSurfaceLockLSEPool`) by providing:
1. Out-of-cube boundary anchor padding (replacing raw zero-padding so papyrus-masked radiometry
   is never skewed by cube edges),
2. Per-column inter-sheet air-valley gating and differentiable geodesic recto backprojection
   along the surface normal (suppressing adjacent-wrap `-d` bleed & air spill without hurting
   the `d=-1` Paganin relief fringe), and
3. Bandpass 4-fold Fourier weave (`Q4^FFT`) fiber-axis canonical rotation + exact inverse un-rotation
   (eliminating 2-fold orthogonal weave cancellation and 45-degree rotation sensitivity).
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import scipy.ndimage as ndi
import torch

from vesuvius_lab.coscientist_operators import compute_scroll_anchors
from vesuvius_lab.phase2_operators import (
    FiberAxisCanonicalizer,
    NormalRayAirBarrier,
    backproject_recto_3d,
)
from vesuvius_lab.turn3_operators import (
    CalibratedMultiReaderFusion,
    PressedSeamSlabProfile,
    backproject_slab_recto_3d as _turn3_backproject_slab_recto_3d,
    splat_sheets_pressed_seam_3d,
)


def estimate_tangent_fiber_angle(
    ct_slab_dhw: np.ndarray,
    valid_mask_hw: np.ndarray | None = None,
    *,
    recto_idx: int | None = None,
    band_half_width: int = 3,
    grad_sigma: float = 1.2,
    method: str = "q4_fft",
    tau_otsu: float | None = None,
    sigma_global: float | None = None,
    lambda_min_px: float = 4.0,
    lambda_max_px: float = 20.0,
) -> dict[str, float]:
    """Estimate dominant papyrus fiber-weave orientation wrapped to `[-45, +45]` degrees.

    Default `method="q4_fft"` uses Co-Scientist's bandpass 4-fold Fourier weave tensor
    (`FiberAxisCanonicalizer`, `lambda in [4, 20] px`), which adds orthogonal recto and verso
    fibers constructively without 2-fold cancellation or spatial 4th-order cross-term sign flip.
    Falls back to 2-fold spatial structure tensor when `method="structure_tensor"` or `min(H, W) < 16`.

    Convention in image coordinates `(y down, x right)`:
    - A bright fiber ridge running along `(dx, dy) = (cos(theta), sin(theta))` returns
      `fiber_angle_deg ≈ theta` (mod 90° in `[-45, +45]`).
    - Rotating counter-clockwise by `+fiber_angle_deg` (`align_slab_to_fiber_axis`) aligns the
      fibers with the cardinal `(x, y)` pixel axes.
    """
    slab = np.asarray(ct_slab_dhw, dtype=np.float32)
    if slab.ndim != 3:
        raise ValueError(f"Expected 3D normal slab (D, H, W), got shape {slab.shape}")
    d_len, h, w = slab.shape
    c = (d_len // 2) if recto_idx is None else int(recto_idx)
    z0 = max(0, c - int(band_half_width))
    z1 = min(d_len, c + int(band_half_width) + 1)

    if str(method).strip().lower() == "q4_fft" and h >= 16 and w >= 16:
        sub = slab[z0:z1]
        if valid_mask_hw is not None:
            vm = np.asarray(valid_mask_hw, dtype=bool)
            if vm.shape == (h, w) and np.any(vm):
                fill = float(np.median(sub[:, vm]))
                sub = np.where(vm[None, :, :], sub, fill).astype(np.float32, copy=False)
        canon = FiberAxisCanonicalizer(
            lambda_min_px=float(lambda_min_px),
            lambda_max_px=float(lambda_max_px),
            coherence_thresh=0.0,
            band_half_width=max(0, sub.shape[0] // 2),
        )
        t_in = torch.from_numpy(np.ascontiguousarray(sub)).unsqueeze(0)
        theta_rad, coh = canon.estimate_weave_angle(
            t_in,
            tau_otsu=tau_otsu,
            sigma_global=sigma_global,
        )
        raw_deg = float(math.degrees(float(theta_rad.item())))
        wrapped = ((raw_deg + 45.0) % 90.0) - 45.0
        return {
            "fiber_angle_deg": round(float(wrapped), 3),
            "coherence": round(float(coh.item()), 4),
            "raw_angle_deg": round(float(raw_deg % 180.0), 3),
        }

    plane = slab[z0:z1].mean(axis=0)

    # Interior margin avoids border gradient spikes.
    gy = ndi.gaussian_filter(plane, sigma=grad_sigma, order=(1, 0))
    gx = ndi.gaussian_filter(plane, sigma=grad_sigma, order=(0, 1))

    mask = np.ones(plane.shape, dtype=bool)
    if valid_mask_hw is not None:
        mask &= np.asarray(valid_mask_hw, dtype=bool)
    margin = max(2, int(math.ceil(2.5 * grad_sigma)))
    if plane.shape[0] > 2 * margin and plane.shape[1] > 2 * margin:
        inner = np.zeros_like(mask)
        inner[margin:-margin, margin:-margin] = True
        mask &= inner

    if not np.any(mask):
        return {"fiber_angle_deg": 0.0, "coherence": 0.0, "raw_angle_deg": 0.0}

    jxx = float(np.mean(gx[mask] * gx[mask]))
    jyy = float(np.mean(gy[mask] * gy[mask]))
    jxy = float(np.mean(gx[mask] * gy[mask]))

    # Eigenvalues and eigenvectors of 2x2 symmetric structure tensor [[jxx, jxy], [jxy, jyy]].
    trace = jxx + jyy
    diff = jxx - jyy
    rad = math.hypot(diff, 2.0 * jxy)
    lam1 = 0.5 * (trace + rad)
    lam2 = 0.5 * (trace - rad)
    coherence = float((lam1 - lam2) / max(lam1 + lam2, 1e-12))

    # Dominant gradient angle (eigenvector of lam1): theta_grad = 0.5 * atan2(2*jxy, jxx - jyy).
    # Fiber tangent is perpendicular (+90 deg) to the dominant gradient normal.
    theta_grad_deg = 0.5 * math.degrees(math.atan2(2.0 * jxy, diff))
    raw_fiber_deg = theta_grad_deg + 90.0
    # Wrap to nearest cardinal axis in [-45, +45] deg.
    wrapped = ((raw_fiber_deg + 45.0) % 90.0) - 45.0
    return {
        "fiber_angle_deg": round(float(wrapped), 3),
        "coherence": round(coherence, 4),
        "raw_angle_deg": round(float(raw_fiber_deg % 180.0), 3),
    }


def align_slab_to_fiber_axis(
    ct_slab_dhw: np.ndarray,
    angle_deg: float,
    *,
    fill_value: float | None = None,
    order: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rotate every Z slice of `(D, H, W)` counter-clockwise by `+angle_deg` so tilted fibers align to axes."""
    slab = np.asarray(ct_slab_dhw, dtype=np.float32)
    if slab.ndim != 3:
        raise ValueError(f"Expected 3D normal slab (D, H, W), got shape {slab.shape}")
    d_len, h, w = slab.shape
    cval = float(np.percentile(slab, 10)) if fill_value is None else float(fill_value)

    if abs(float(angle_deg)) < 1e-3:
        return slab.copy(), {
            "angle_deg": 0.0,
            "orig_hw": (h, w),
            "rot_hw": (h, w),
            "fill_value": cval,
        }

    # Rotate along spatial axes (H, W) with axes=(2, 1) -> positive angle rotates CCW in screen coords (y down, x right).
    rotated = ndi.rotate(
        slab,
        angle=float(angle_deg),
        axes=(2, 1),
        reshape=True,
        order=order,
        mode="constant",
        cval=cval,
        prefilter=(order > 1),
    ).astype(np.float32, copy=False)
    return rotated, {
        "angle_deg": float(angle_deg),
        "orig_hw": (h, w),
        "rot_hw": (int(rotated.shape[1]), int(rotated.shape[2])),
        "fill_value": cval,
    }


def unrotate_prediction_map(
    pred_rot_hw: np.ndarray,
    meta: Mapping[str, Any],
    *,
    order: int = 1,
) -> np.ndarray:
    """Invert `align_slab_to_fiber_axis` on a 2D `(H_rot, W_rot)` prediction map back to `orig_hw`."""
    pred = np.asarray(pred_rot_hw, dtype=np.float32)
    if pred.ndim != 2:
        raise ValueError(f"Expected 2D prediction map (H, W), got shape {pred.shape}")
    orig_h, orig_w = (int(meta["orig_hw"][0]), int(meta["orig_hw"][1]))
    angle_deg = float(meta["angle_deg"])
    if abs(angle_deg) < 1e-3 and pred.shape == (orig_h, orig_w):
        return pred.copy()

    inv = ndi.rotate(
        pred,
        angle=-angle_deg,
        axes=(1, 0),
        reshape=True,
        order=order,
        mode="constant",
        cval=0.0,
        prefilter=(order > 1),
    ).astype(np.float32, copy=False)

    rh, rw = inv.shape
    y0 = max(0, (rh - orig_h) // 2)
    x0 = max(0, (rw - orig_w) // 2)
    out = np.zeros((orig_h, orig_w), dtype=np.float32)
    copy_h = min(orig_h, rh - y0)
    copy_w = min(orig_w, rw - x0)
    out[:copy_h, :copy_w] = inv[y0 : y0 + copy_h, x0 : x0 + copy_w]
    return out


def compute_normal_air_valley_gate(
    ct_slab_dhw: np.ndarray,
    *,
    valid_slab_dhw: np.ndarray | None = None,
    recto_idx: int | None = None,
    min_half_width: int = 2,
    smooth_xy_sigma: float = 4.0,
    valley_rel_height: float = 0.35,
    rise_margin: float = 0.12,
    air_anchor: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Suppress neighboring papyrus wraps beyond inter-sheet air valleys & replace out-of-cube zeros.

    Returns:
      - `gated_slab`: `(D, H, W)` float32 CT slab where out-of-cube invalid voxels and neighboring
        wraps past the first inter-sheet air valley along `+d` / `-d` are blended cleanly toward
        `air_anchor` (preserving the target recto sheet intact).
      - `gate`: `(D, H, W)` float32 in `[0, 1]` (`1.0` inside target sheet, decaying to `0.0` past
        detected inter-sheet air valleys).
    """
    slab = np.asarray(ct_slab_dhw, dtype=np.float32)
    if slab.ndim != 3:
        raise ValueError(f"Expected 3D normal slab (D, H, W), got shape {slab.shape}")
    d_len, h, w = slab.shape
    c = (d_len // 2) if recto_idx is None else int(recto_idx)
    if not (0 <= c < d_len):
        raise ValueError(f"recto_idx={c} out of bounds for D={d_len}")

    if valid_slab_dhw is not None:
        valid = np.asarray(valid_slab_dhw, dtype=bool)
        if valid.shape != slab.shape:
            raise ValueError(f"valid_slab_dhw shape {valid.shape} != slab shape {slab.shape}")
    else:
        valid = np.isfinite(slab)

    valid_vals = slab[valid]
    if valid_vals.size == 0:
        return np.zeros_like(slab), np.zeros_like(slab)

    if air_anchor is None:
        air = float(np.percentile(valid_vals, 10.0))
    else:
        air = float(air_anchor)

    # Replace out-of-cube invalid voxels with air_anchor rather than raw 0.
    filled = np.where(valid, slab, air).astype(np.float32, copy=False)

    # Smooth laterally so microscopic fiber pores don't false-trigger inter-sheet valley detection.
    if smooth_xy_sigma > 0.0:
        smoothed = ndi.gaussian_filter(filled, sigma=(0.5, float(smooth_xy_sigma), float(smooth_xy_sigma)))
    else:
        smoothed = filled.copy()

    # Estimate local recto sheet peak in [c - 1, c + 1].
    r0, r1 = max(0, c - 1), min(d_len, c + 2)
    recto_peak = smoothed[r0:r1].max(axis=0)
    contrast = np.maximum(recto_peak - air, 1e-3)
    valley_thr = air + float(valley_rel_height) * contrast
    rise_delta = float(rise_margin) * contrast

    gate = np.ones((d_len, h, w), dtype=np.float32)

    for direction in (-1, +1):
        running_min = recto_peak.copy()
        entered_valley = np.zeros((h, w), dtype=bool)
        crossed_into_neighbor = np.zeros((h, w), dtype=bool)
        step = 1
        while True:
            idx = c + direction * step
            if idx < 0 or idx >= d_len:
                break
            if step >= int(min_half_width):
                cur = smoothed[idx]
                running_min = np.minimum(running_min, cur)
                # Enter air valley once intensity drops sufficiently below local recto peak.
                entered_valley |= cur <= valley_thr
                # Once inside the air valley, if intensity starts rising again, we have reached an adjacent wrap.
                rising_after_valley = entered_valley & ((cur - running_min) >= rise_delta)
                crossed_into_neighbor |= rising_after_valley
                # Smoothly attenuate air-valley edges and hard-suppress neighboring wraps past the valley.
                gate[idx] = np.where(crossed_into_neighbor, 0.0, np.where(entered_valley, 0.35, 1.0))
            step += 1

    # Also zero gate on originally invalid out-of-cube voxels so gated_slab holds pure air_anchor there.
    gate = np.where(valid, gate, 0.0).astype(np.float32, copy=False)
    gated_slab = (air + gate * (filled - air)).astype(np.float32, copy=False)
    return gated_slab, gate


def backproject_slab_recto_3d(
    prob_2d_hw: np.ndarray,
    ct_slab_dhw: np.ndarray,
    *,
    tau_otsu: float | None = None,
    sigma_global: float | None = None,
    recto_side: str = "neg",
    power: float = 1.0,
    sigma_recto: float = 2.5,
    sigma_verso: float = 4.5,
    mode: str = "geodesic_full",
    use_fiber_jump: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Lift a 2D recto ink probability map `(H, W)` into 3D `(D, H, W)` using Co-Scientist's
    differentiable `NormalRayAirBarrier` + recto depth profile.

    Modes:
      - `"geodesic_full"`: original split-Gaussian (`sigma_recto`, `sigma_verso`) × full ray barrier.
      - `"band_hessian"`: physically band-limited recto profile (`|depth - c| <= 2`, zeroing `|d| >= 3`
        so pressed zero-air-gap neighbor wraps at `|d| >= 4` receive `0.0` bleed), modulated by soft
        air-barrier transmittance and re-normalized over `[-1, +2]` so the peak recto voxel always
        retains `100%` of `prob_2d` (preventing `PHerc0841` `bandmax4` collapse while cutting air spill).
      - `"pressed_seam"` (Turn-3): asymmetric recto-protected peak locking with Paganin polarity,
        concave-up zero-air-gap contact seam detection, coherence-gated depth-resolved 2-fold
        orthogonal fiber-angle jump `Delta theta(d)`, and peak-normalized asymmetric decay.
    """
    prob = np.asarray(prob_2d_hw, dtype=np.float32)
    slab = np.asarray(ct_slab_dhw, dtype=np.float32)
    if prob.ndim != 2 or slab.ndim != 3 or slab.shape[1:] != prob.shape:
        raise ValueError(f"Expected prob (H, W) matching slab (D, H, W), got {prob.shape} vs {slab.shape}")
    mode_norm = str(mode).strip().lower()
    if mode_norm not in {"geodesic_full", "band_hessian", "pressed_seam"}:
        raise ValueError(f"mode must be 'geodesic_full', 'band_hessian', or 'pressed_seam', got {mode!r}")

    if tau_otsu is None or sigma_global is None:
        anchors = compute_scroll_anchors(np.clip(slab, 0.0, 255.0).astype(np.uint8), voxel_size_um=8.64)
        tau = float(anchors.tau_otsu) if tau_otsu is None else float(tau_otsu)
        sig = float(anchors.sigma_global) if sigma_global is None else float(sigma_global)
    else:
        tau, sig = float(tau_otsu), float(sigma_global)

    if mode_norm == "pressed_seam":
        prof = _turn3_backproject_slab_recto_3d(
            prob,
            slab,
            anchors=(tau, sig),
            mode="pressed_seam",
            recto_side="pos" if str(recto_side).strip().lower() == "pos" else "neg",
            use_fiber_jump=bool(use_fiber_jump),
            return_profile=True,
        )
        assert isinstance(prof, PressedSeamSlabProfile)
        gate_np = np.clip(prof.gate_dhw, 0.0, 1.0).astype(np.float32, copy=False)
        if abs(float(power) - 1.0) > 1e-6:
            p3d = (prob[None, :, :] * np.power(gate_np, float(power))).astype(np.float32, copy=False)
        else:
            p3d = prof.prob_3d_dhw.astype(np.float32, copy=False)
        aux = {
            "recto_3d_gate": gate_np,
            "transmittance": np.exp(prof.log_trans_dhw).astype(np.float32, copy=False),
            "air_prob": prof.air_prob_dhw.astype(np.float32, copy=False),
            "valley_seam": prof.valley_seam_dhw.astype(np.float32, copy=False),
            "fiber_jump": prof.fiber_jump_dhw.astype(np.float32, copy=False),
            "coherence": prof.coherence_dhw.astype(np.float32, copy=False),
            "c_peak_hw": prof.c_peak_hw.astype(np.float32, copy=False),
        }
        return p3d, aux

    barrier = NormalRayAirBarrier(recto_side=recto_side, learnable_strengths=False)  # type: ignore[arg-type]
    with torch.no_grad():
        I_t = torch.from_numpy(np.ascontiguousarray(slab)).unsqueeze(0)  # [1, D, H, W]
        bout = barrier(I_t, tau_otsu=tau, sigma_global=sig)
        trans = torch.exp(bout.log_transmittance)  # [1, D, H, W]
        if mode_norm == "band_hessian":
            d_len = slab.shape[0]
            c = d_len // 2
            d_rel = torch.arange(d_len, dtype=torch.float32) - float(c)
            # Restrict support strictly to |depth - c| <= 2 so pressed wraps at |d| >= 4 receive 0.0 bleed.
            band_env = torch.where(
                d_rel.abs() <= 2.0,
                torch.exp(-0.5 * (d_rel / 1.45) ** 2),
                torch.zeros_like(d_rel),
            ).view(1, d_len, 1, 1)
            sheet_w = (
                band_env
                * torch.clamp(1.0 - 0.85 * bout.air_prob, 0.05, 1.0)
                * torch.clamp(trans, 0.10, 1.0)
            )
            c0 = max(0, c - 1)
            c1 = min(d_len, c + 3)
            w_peak = sheet_w[:, c0:c1].amax(dim=1, keepdim=True).clamp_min(1e-6)
            gate = (sheet_w / w_peak).clamp(0.0, 1.0)
        else:
            d_recto = torch.relu(-bout.signed_offset)
            d_verso = torch.relu(bout.signed_offset)
            prior = torch.exp(-0.5 * ((d_recto / float(sigma_recto)) ** 2 + (d_verso / float(sigma_verso)) ** 2))
            raw_w = prior * trans
            w_peak = raw_w.amax(dim=1, keepdim=True).clamp_min(1e-6)
            gate = (raw_w / w_peak) * (1.0 - bout.air_prob) * trans  # [1, D, H, W]
        p_t = torch.from_numpy(np.ascontiguousarray(prob)).view(1, 1, *prob.shape)
        p3d = backproject_recto_3d(p_t, gate.unsqueeze(1), power=float(power))[0, 0].cpu().numpy()

    aux = {
        "recto_3d_gate": gate[0].cpu().numpy().astype(np.float32, copy=False),
        "transmittance": trans[0].cpu().numpy().astype(np.float32, copy=False),
        "air_prob": bout.air_prob[0].cpu().numpy().astype(np.float32, copy=False),
        "barrier_dist": bout.barrier_dist[0].cpu().numpy().astype(np.float32, copy=False),
    }
    return p3d.astype(np.float32, copy=False), aux
