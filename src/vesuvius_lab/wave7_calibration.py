"""Phase 4 Wave 7A — Soft-Floor Multi-Reader Epistemic Consensus & Multi-Wrap Calibrated `H5B-3cal`.

Addresses the two exact empirical failure modes isolated in Phase 4 Wave 6 (`reports/phase4_wave6/SUMMARY.md`):
  1. `T6-C` (`H6C-3`) Hard-Floor Logit Cliff (`-4.05 pp` 3D-AUC on `PHerc1447`/`PHerc0841`):
     - Replaces hard-clamped `clamp((p - p_bg)/scale, 0, 1)` + `1e-5` (`logit = -11.51`) with a
       strictly monotone `C^infty` softplus LS inverse (`calibrate_three_readers_soft_floor`,
       bounded floor logit `>= -4.8`) and an amplitude- & disagreement-gated asymmetric LCB
       (`fuse_soft_epistemic_3reader`) that keeps `lam_tail ~ 0.10` on faint unseen ink while
       ramping to `lam_peak ~ 0.90` on single-reader rogue spikes (`p >= 0.95` vs two blank
       readers suppressed to `< 0.05`).
  2. `T6-B` (`H5B-3`) Multi-Wrap Mid-Lamina Mismatch (`blister_dome_penalty ~ 0.50–0.60`,
     `fold_halo_penalty ~ 0.40–0.55` on intact flat multi-wrap Herculaneum laminae):
     - `score_normal_stack_ink_physics_calibrated` (`H5B-3cal`) bounds internal cavity search
       strictly inside the primary lamina `[delta_nu_inner, delta_nu_outer]` (ignoring normal
       inter-wrap air gaps and `+-4.8 vx` neighbor wraps), requires true same-wall bright
       overshoot + dipolar phase fringe or sharp fold curvature `|kappa| > 0.85 mm^-1` for
       `fold_halo_penalty`, evaluates subsurface orthogonal weave inside the primary lamina
       parenchyma core, and calibrates the normal FWHM knee to `splat_fwhm_knee_um = 52.0`
       matching real `t4_soft50_air88` splatted `P_3d` profiles.
  3. Ground-Truth Real-Scroll Calibration Window Selector (`select_covered_gt_calibration_windows`)
     and 8-panel GT Calibration Plate renderer (`render_wave7_gt_calibration_plate`) for
     `PHerc1447` and `PHerc0841` (`incrop-3d-ink` real labeled strips).

All operators are strictly non-generative, `D4`-equivariant (for Stage-I consensus), and
strictly read-only with respect to `P_3d` volumes.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

from vesuvius_lab.turn6_operators import (
    EpistemicConsensusResult,
    NormalStackPhysicsResult,
    _compute_d4_ridge_tangent_coherence,
    _pore_filtered_h5b2_on_canonical,
    _psf_resample_2d,
    _psf_resample_3d_to_canonical,
)

# Default reader-v3-lead family weights matching Wave-6 Stage 0 / Stage 1
WAVE7_RV3LEAD_WEIGHTS: dict[str, float] = {
    "reader_v3": 0.46,
    "t3_2_so2": 0.27,
    "t3_2b_fast": 0.27,
}


# =============================================================================
# PART 1: SOFT-FLOOR `T6-C` CALIBRATION & AMPLITUDE-GATED EPISTEMIC CONSENSUS
# =============================================================================


def _soft_floor_ls_inverse(
    p_raw: torch.Tensor,
    *,
    p_bg: float,
    scale: float,
    p_floor: float = 0.025,
    tau_soft: float = 0.035,
    p_min: float = 0.0090,
    p_max: float = 0.9980,
    tau_hi: float = 0.12,
) -> torch.Tensor:
    """Strictly monotone C^infty label-smoothing inverse bounded in [p_min, p_max].

    Guarantees:
      - Zero hard-zero cliffs: `p_min >= 0.0085` => `logit >= -4.76 >= -4.80` everywhere.
      - Strict monotonicity (`dp_cal / dp_raw > 0` for all `p_raw in [0, 1]`), preserving
        exact per-reader pixel ranking even below `p_bg`.
      - Blank target `p_raw == p_bg` maps to `~p_floor` (`~0.026` for default params).
      - Strong ink `p_raw == p_bg + scale` maps cleanly to `~0.95-0.97`.
    """
    p_safe = torch.nan_to_num(p_raw.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    u = (p_safe - float(p_bg)) / max(float(scale), 1e-6)

    p_lo = float(max(0.0085, min(p_min, 0.75 * p_floor)))
    p_fl = float(max(p_floor, p_lo + 1e-4))
    tau = float(max(tau_soft, 1e-3))

    # Smooth monotone lower tail in (p_lo, p_fl) + smooth positive softplus ramp above u=0
    lower_tail = p_lo + (p_fl - p_lo) * torch.sigmoid(u / 0.10)
    pos_ramp = (1.0 - p_fl) * tau * F.softplus((u - tau) / tau)
    y_unclamped = lower_tail + pos_ramp

    # Smooth strictly increasing upper cap approaching p_max without hard saturation plateau
    hi = float(p_max)
    th = float(max(tau_hi, 1e-3))
    y_cap = hi - th * F.softplus((hi - y_unclamped) / th)
    return y_cap.clamp(p_lo, hi)


def calibrate_three_readers_soft_floor(
    p_rv3: Any,
    p_t32: Any,
    p_t32b: Any,
    *,
    p_floor: float = 0.025,
    tau_soft: float = 0.035,
    tear_rim_risk: Any | None = None,
    valid_mask: Any | None = None,
    device: Any = None,
) -> dict[str, torch.Tensor]:
    """Smooth C^infty LS inverse aligning `reader-v3` (LS=0.50), `T3-2` (LS=0.25), and `T3-2b` (LS=0.25).

    Eliminates Wave-6's hard-zero (`0.0 -> logit -11.51`) epistemic cliff by keeping all
    valid pixels strictly above `p_min >= 0.0085` (`logit >= -4.76 > -4.8`) while preserving
    monotone faint-ink ranking and tear-rim suppression.
    """
    dev = (
        torch.device(device)
        if device is not None
        else (p_rv3.device if isinstance(p_rv3, torch.Tensor) else torch.device("cpu"))
    )
    t_rv3 = torch.as_tensor(p_rv3, dtype=torch.float32, device=dev)
    t_t32 = torch.as_tensor(p_t32, dtype=torch.float32, device=dev)
    t_t32b = torch.as_tensor(p_t32b, dtype=torch.float32, device=dev)

    p_min = max(0.0085, 0.36 * float(p_floor))
    c_rv3 = _soft_floor_ls_inverse(t_rv3, p_bg=0.25, scale=0.50, p_floor=p_floor, tau_soft=tau_soft, p_min=p_min)
    c_t32 = _soft_floor_ls_inverse(t_t32, p_bg=0.125, scale=0.75, p_floor=p_floor, tau_soft=tau_soft, p_min=p_min)
    c_t32b = _soft_floor_ls_inverse(t_t32b, p_bg=0.125, scale=0.75, p_floor=p_floor, tau_soft=tau_soft, p_min=p_min)

    if tear_rim_risk is not None:
        tr = torch.as_tensor(tear_rim_risk, dtype=torch.float32, device=dev).clamp(0.0, 1.0)
        keep = 1.0 - tr
        # Attenuate excess above p_min so tear-rim suppression never re-creates a -11.51 logit cliff
        c_rv3 = p_min + (c_rv3 - p_min) * keep
        c_t32 = p_min + (c_t32 - p_min) * keep
        c_t32b = p_min + (c_t32b - p_min) * keep

    if valid_mask is not None:
        vm = torch.as_tensor(valid_mask, dtype=torch.bool, device=dev)
        c_rv3 = torch.where(vm, c_rv3, torch.zeros_like(c_rv3))
        c_t32 = torch.where(vm, c_t32, torch.zeros_like(c_t32))
        c_t32b = torch.where(vm, c_t32b, torch.zeros_like(c_t32b))

    return {
        "reader_v3": c_rv3,
        "t3_2_so2": c_t32,
        "t3_2b_fast": c_t32b,
    }


def fuse_soft_epistemic_3reader(
    cal_probs: Union[Mapping[str, Any], Any],
    *,
    family_weights: Optional[Union[Mapping[str, float], Sequence[float]]] = None,
    valid_mask: Optional[Any] = None,
    lam_peak: float = 0.90,
    lam_tail: float = 0.10,
    spike_center_logit: float = -0.6,
    p_logit_floor: float = 0.0085,
    voxel_um: float = 9.362,
) -> EpistemicConsensusResult:
    """Strictly non-generative, D4-equivariant Soft-Floor Asymmetric Epistemic Consensus (`H6C-3soft`).

    Mathematical design:
      - Bounded open-interval logit transform with `p_lo = max(p_logit_floor, 0.0085)` so
        every reader logit stays strictly `>= -4.76` (eliminating `-11.51` single-reader cliffs).
      - Amplitude- & disagreement-gated asymmetric LCB penalty:
            g_spike = sigmoid((L_max - spike_center_logit) / 0.55)
                      * sigmoid((sigma_epi - 1.25) / 0.45)
            lam_eff = lam_tail + (lam_peak - lam_tail) * g_spike
            lcb_logit = mu_L - lam_eff * sigma_epi
        * Faint ink / quiet background: `lam_eff ~ lam_tail = 0.10` -> smooth rank-preserving
          weighted geometric consensus across all 3 readers.
        * Single-reader rogue spike (`p=0.99` vs two `p<=0.05` readers): `L_max ~ +4.6`,
          `sigma_epi > 3.5` => `g_spike > 0.99` => `lam_eff ~ 0.90` => consensus `< 0.04`
          even if the highest-weighted reader (`w = 0.46`) is the rogue!
      - D4-equivariant doubled-angle ridge-tangent spine boost gated cleanly by `lcb_logit`.
    """
    t0 = time.perf_counter()
    is_mapping = isinstance(cal_probs, Mapping)
    names: Optional[list[str]] = None

    if is_mapping:
        names = list(cal_probs.keys())
        items = [cal_probs[k] for k in names]
        is_numpy = not isinstance(items[0], torch.Tensor)
        orig_dtype = items[0].dtype
        tensors = [torch.as_tensor(v, dtype=torch.float32) if is_numpy else v.to(dtype=torch.float32) for v in items]
        p_raw = torch.stack(tensors, dim=0)
    else:
        is_numpy = not isinstance(cal_probs, torch.Tensor)
        orig_dtype = cal_probs.dtype
        p_raw = torch.as_tensor(cal_probs, dtype=torch.float32) if is_numpy else cal_probs.to(dtype=torch.float32)

    squeezed_batch = False
    if p_raw.ndim == 3:
        p_raw = p_raw.unsqueeze(1)  # [M, 1, H, W]
        squeezed_batch = True
    elif p_raw.ndim != 4:
        raise ValueError(f"Expected cal_probs [M, B, H, W] or [M, H, W], got {tuple(p_raw.shape)}")

    m, _b, _h, _w = p_raw.shape
    device = p_raw.device

    if family_weights is None:
        w_vec = torch.full((m,), 1.0 / max(m, 1), dtype=torch.float32, device=device)
    elif isinstance(family_weights, Mapping) and names is not None:
        w_list = [float(family_weights.get(k, 1.0)) for k in names]
        w_vec = torch.tensor(w_list, dtype=torch.float32, device=device)
        w_vec = w_vec / torch.clamp(w_vec.sum(), min=1e-8)
    else:
        w_vec = torch.tensor(list(family_weights), dtype=torch.float32, device=device)
        w_vec = w_vec / torch.clamp(w_vec.sum(), min=1e-8)

    p_lo = float(max(0.0085, min(p_logit_floor, 0.05)))
    p_hi = 0.9990
    p_clean = torch.nan_to_num(p_raw, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    p_for_logit = p_clean.clamp(p_lo, p_hi)
    logits = torch.log(p_for_logit / (1.0 - p_for_logit))  # strictly >= -4.76!

    w_view = w_vec.view(m, 1, 1, 1)
    mu_l = torch.sum(w_view * logits, dim=0)
    var_fam = torch.sum(w_view * (logits - mu_l.unsqueeze(0)) ** 2, dim=0)
    sigma_epi = torch.sqrt(torch.clamp(var_fam, min=0.0) + 1e-12)
    epistemic_disagreement = torch.tanh(sigma_epi / 2.2)

    # Unanimous support fraction (soft threshold at p = 0.25 => logit -1.1)
    unanimous_support_frac = torch.sum(w_view * torch.sigmoid((logits - (-1.1)) * 3.0), dim=0)

    # Amplitude- and disagreement-gated asymmetric LCB
    l_max = torch.max(logits, dim=0).values
    g_amp = torch.sigmoid((l_max - float(spike_center_logit)) / 0.55)
    g_dis = torch.sigmoid((sigma_epi - 1.25) / 0.45)
    g_spike = g_amp * g_dis
    lam_eff = float(lam_tail) + (float(lam_peak) - float(lam_tail)) * g_spike
    lcb_logit = mu_l - lam_eff * sigma_epi

    # Strictly D4-equivariant doubled-angle ridge-tangent spine gate
    sigma_px = max(1.0, 1.35 * (9.362 / float(voxel_um)))
    tangent_agreement, _ridge_mean = _compute_d4_ridge_tangent_coherence(p_clean, w_vec, sigma_px)
    support_gate = torch.sigmoid((lcb_logit + 0.6) * 2.5)
    tan_logit_mod = 0.45 * (tangent_agreement - 0.35) * support_gate
    consensus = torch.sigmoid(lcb_logit + tan_logit_mod)

    if valid_mask is not None:
        vm = torch.as_tensor(valid_mask, dtype=torch.float32, device=device)
        if vm.ndim == 2:
            vm = vm.unsqueeze(0)
        vm = torch.nan_to_num(vm, nan=0.0).clamp(0.0, 1.0)
        consensus = consensus * vm
        epistemic_disagreement = epistemic_disagreement * vm
        tangent_agreement = tangent_agreement * vm
        unanimous_support_frac = unanimous_support_frac * vm

    consensus = torch.nan_to_num(consensus, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    epistemic_disagreement = torch.nan_to_num(epistemic_disagreement, nan=0.0).clamp(0.0, 1.0)
    tangent_agreement = torch.nan_to_num(tangent_agreement, nan=0.0).clamp(0.0, 1.0)
    unanimous_support_frac = torch.nan_to_num(unanimous_support_frac, nan=0.0).clamp(0.0, 1.0)

    if squeezed_batch:
        consensus = consensus.squeeze(0)
        epistemic_disagreement = epistemic_disagreement.squeeze(0)
        tangent_agreement = tangent_agreement.squeeze(0)
        unanimous_support_frac = unanimous_support_frac.squeeze(0)

    diag = {
        "consensus_mean": float(consensus.mean().item()),
        "consensus_p99": float(torch.quantile(consensus.reshape(-1), 0.99).item())
        if consensus.numel() < 2_000_000
        else float(consensus.max().item()),
        "mean_epistemic_disagreement": float(epistemic_disagreement.mean().item()),
        "mean_tangent_agreement": float(tangent_agreement.mean().item()),
        "mean_unanimous_support": float(unanimous_support_frac.mean().item()),
        "min_input_logit": float(logits.min().item()),
        "mean_lam_eff": float(lam_eff.mean().item()),
    }

    if is_numpy:
        out_cons = consensus.detach().cpu().numpy().astype(orig_dtype, copy=False)
        out_dis = epistemic_disagreement.detach().cpu().numpy().astype(np.float32, copy=False)
        out_tan = tangent_agreement.detach().cpu().numpy().astype(np.float32, copy=False)
        out_sup = unanimous_support_frac.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        out_cons = consensus.to(dtype=orig_dtype)
        out_dis = epistemic_disagreement.to(dtype=orig_dtype)
        out_tan = tangent_agreement.to(dtype=orig_dtype)
        out_sup = unanimous_support_frac.to(dtype=orig_dtype)

    return EpistemicConsensusResult(
        method="H6C-3soft",
        consensus_prob=out_cons,
        epistemic_disagreement=out_dis,
        tangent_agreement=out_tan,
        unanimous_support_frac=out_sup,
        runtime_sec=time.perf_counter() - t0,
        diagnostics=diag,
    )


def apply_soft_epistemic_cube_sheets(
    p_rv3_list: Sequence[np.ndarray],
    p_t32_list: Sequence[np.ndarray],
    p_t32b_list: Sequence[np.ndarray],
    stacks_u8: Sequence[np.ndarray],
    mask_np: np.ndarray,
    points_np: np.ndarray,
    anchors: Any,
    *,
    family_weights: Mapping[str, float] | Sequence[float] | None = None,
    vol_shape_zyx: tuple[int, int, int] = (256, 256, 256),
    voxel_um: float = 9.362,
    use_tear_rim: bool = True,
    p_floor: float = 0.025,
    tau_soft: float = 0.035,
    lam_peak: float = 0.90,
    lam_tail: float = 0.10,
    spike_center_logit: float = -0.6,
    device: Any = "cuda",
) -> dict[str, list[np.ndarray]]:
    """Run soft-floor calibrated 3-reader Stage-I epistemic consensus across all `K` cube sheets on GPU."""
    from vesuvius_lab.turn4_operators import compute_tear_rim_suppression

    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    n_sheets = len(stacks_u8)
    cons_out: list[np.ndarray] = [None] * n_sheets  # type: ignore[list-item]
    dis_out: list[np.ndarray] = [None] * n_sheets  # type: ignore[list-item]
    rv3_out: list[np.ndarray] = [None] * n_sheets  # type: ignore[list-item]
    adp_out: list[np.ndarray] = [None] * n_sheets  # type: ignore[list-item]

    by_shape: dict[tuple[int, int], list[int]] = {}
    for k in range(n_sheets):
        msk = np.asarray(mask_np[k], dtype=bool)
        hw = tuple(int(v) for v in p_rv3_list[k].shape[:2])
        if not np.any(msk):
            z = np.zeros(hw, dtype=np.float32)
            cons_out[k] = z
            dis_out[k] = z.copy()
            rv3_out[k] = z.copy()
            adp_out[k] = z.copy()
            continue
        by_shape.setdefault(hw, []).append(k)

    with torch.inference_mode():
        for _hw, idxs in by_shape.items():
            r_rv3 = np.stack([np.asarray(p_rv3_list[k], dtype=np.float32) for k in idxs], axis=0)
            r_t32 = np.stack([np.asarray(p_t32_list[k], dtype=np.float32) for k in idxs], axis=0)
            r_t32b = np.stack([np.asarray(p_t32b_list[k], dtype=np.float32) for k in idxs], axis=0)
            m_stk = np.stack([np.asarray(mask_np[k], dtype=bool) for k in idxs], axis=0)

            tr_stk: torch.Tensor | None = None
            if use_tear_rim:
                tr_list = []
                for k in idxs:
                    t_ct = torch.from_numpy(np.ascontiguousarray(stacks_u8[k], dtype=np.float32)).to(dev)
                    tr_k = compute_tear_rim_suppression(
                        t_ct,
                        np.asarray(mask_np[k], dtype=bool),
                        anchors=anchors,
                        pts_hw3=points_np[k],
                        vol_shape_zyx=vol_shape_zyx,
                    )
                    tr_list.append(tr_k.squeeze())
                tr_stk = torch.stack(tr_list, dim=0)

            cal = calibrate_three_readers_soft_floor(
                r_rv3,
                r_t32,
                r_t32b,
                p_floor=float(p_floor),
                tau_soft=float(tau_soft),
                tear_rim_risk=tr_stk,
                valid_mask=m_stk,
                device=dev,
            )
            vm_t = torch.as_tensor(m_stk, dtype=torch.bool, device=dev)
            fused = fuse_soft_epistemic_3reader(
                cal,
                family_weights=family_weights,
                valid_mask=vm_t,
                lam_peak=float(lam_peak),
                lam_tail=float(lam_tail),
                spike_center_logit=float(spike_center_logit),
                p_logit_floor=max(0.0085, 0.36 * float(p_floor)),
                voxel_um=float(voxel_um),
            )

            c_np = fused.consensus_prob.detach().float().cpu().numpy()
            d_np = fused.epistemic_disagreement.detach().float().cpu().numpy()
            rv3_np = cal["reader_v3"].detach().float().cpu().numpy()
            t32_np = cal["t3_2_so2"].detach().float().cpu().numpy()
            t32b_np = cal["t3_2b_fast"].detach().float().cpu().numpy()

            for bi, k in enumerate(idxs):
                msk = m_stk[bi]
                cons_out[k] = np.where(msk, np.clip(c_np[bi], 0.0, 1.0), 0.0).astype(np.float32)
                dis_out[k] = np.where(msk, np.clip(d_np[bi], 0.0, 1.0), 0.0).astype(np.float32)
                rv3_out[k] = np.where(msk, rv3_np[bi], 0.0).astype(np.float32)
                adp_out[k] = np.where(msk, 0.5 * (t32_np[bi] + t32b_np[bi]), 0.0).astype(np.float32)

    return {
        "consensus_2d": cons_out,
        "disagreement_2d": dis_out,
        "rv3_cal_2d": rv3_out,
        "adapters_mean_2d": adp_out,
    }


# =============================================================================
# PART 2: MULTI-WRAP MID-LAMINA CALIBRATED `H5B-3cal` 3D PHYSICS DISCRIMINATOR
# =============================================================================


def _infer_primary_lamina_bounds_um(
    ct_n3d: np.ndarray,
    nu_um: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer primary lamina inner/outer wall bounds (um) from CT when bilateral curves are omitted.

    Handles both:
      - Mid-lamina-centered real multi-wrap sheets (solid parenchyma around `nu = 0`,
        air gaps outside `+-18..25 um`), and
      - Outer-wall-anchored phantoms (solid parenchyma in `[-52, 0] um`, air at `> +5 um`).
    """
    _d_c, h_c, w_c = ct_n3d.shape
    mean_prof = np.mean(ct_n3d, axis=(1, 2))
    # Detect whether nu > +12 um is outer air while nu in [-45, -10] um is parenchyma
    outer_air = float(np.mean(mean_prof[nu_um >= 12.0])) if np.any(nu_um >= 12.0) else 0.0
    neg_core = float(np.mean(mean_prof[(nu_um >= -45.0) & (nu_um <= -10.0)])) if np.any((nu_um >= -45.0) & (nu_um <= -10.0)) else 0.0
    pos_core = float(np.mean(mean_prof[(nu_um >= 5.0) & (nu_um <= 22.0)])) if np.any((nu_um >= 5.0) & (nu_um <= 22.0)) else 0.0

    if outer_air < 0.32 and neg_core > pos_core + 0.18:
        # Outer-wall-anchored isolated lamina (e.g. turn6_operators D1..D7 phantoms)
        rel_in = np.full((h_c, w_c), -52.0, dtype=np.float32)
        rel_out = np.full((h_c, w_c), 2.0, dtype=np.float32)
        return rel_in, rel_out

    # Mid-lamina-centered sheet: find half-max wall crossings outward from nu = 0
    idx0 = int(np.argmin(np.abs(nu_um)))
    c_mid = ct_n3d[idx0]
    thr = 0.50 * np.maximum(c_mid, 0.35)
    rel_in = np.full((h_c, w_c), -18.0, dtype=np.float32)
    rel_out = np.full((h_c, w_c), 18.0, dtype=np.float32)

    found_in = np.zeros((h_c, w_c), dtype=bool)
    for j in range(idx0 - 1, -1, -1):
        crossed = (~found_in) & (ct_n3d[j] < thr)
        if np.any(crossed):
            rel_in = np.where(crossed, float(nu_um[j + 1]), rel_in)
            found_in |= crossed
        if nu_um[j] < -35.0:
            break

    found_out = np.zeros((h_c, w_c), dtype=bool)
    for j in range(idx0 + 1, nu_um.size):
        crossed = (~found_out) & (ct_n3d[j] < thr)
        if np.any(crossed):
            rel_out = np.where(crossed, float(nu_um[j - 1]), rel_out)
            found_out |= crossed
        if nu_um[j] > 35.0:
            break

    rel_in = ndimage.gaussian_filter(np.clip(rel_in, -45.0, -8.0), sigma=1.5, mode="reflect").astype(np.float32)
    rel_out = ndimage.gaussian_filter(np.clip(rel_out, 8.0, 45.0), sigma=1.5, mode="reflect").astype(np.float32)
    return rel_in, rel_out


def score_normal_stack_ink_physics_calibrated(
    p_aligned_stack: np.ndarray,
    ct_aligned_stack: np.ndarray,
    *,
    nu_offsets_vx: np.ndarray,
    delta_nu_inner_vx: Optional[np.ndarray] = None,
    delta_nu_outer_vx: Optional[np.ndarray] = None,
    delta_nu_mid_vx: Optional[np.ndarray] = None,
    sheet_curvature_inv_mm: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    voxel_um: float = 9.362,
    splat_fwhm_knee_um: float = 52.0,
) -> NormalStackPhysicsResult:
    """Multi-Wrap Mid-Lamina Calibrated 3D Normal-Stack Physics Discriminator (`H5B-3cal`).

    Preserves all 5 physical gates from `turn6_operators.score_normal_stack_ink_physics` while
    fixing the three real-scroll multi-wrap failure modes discovered in Phase 4 Wave 6:
      1. Bounded Intra-Lamina Cavity Search: scans for split-lamina air clefts STRICTLY inside
         `[rel_in_um + 4, rel_out_um - 4]` with upper/lower peaks restricted inside the primary
         lamina envelope `[rel_in_um - 4, rel_out_um + 4]`, so normal inter-wrap air gaps and
         `+-4.8 vx` neighbor wraps produce `< 0.05` `blister_dome_penalty` while genuine
         delamination blisters (`D6`) still trigger strong cavities (`>= 0.65`).
      2. True Same-Wall Dipolar Phase-Halo + Sharp-Fold Veto: checks bright Fresnel overshoot
         ABOVE bulk primary-lamina parenchyma + same-wall derivative sign reversal within a
         single wall (`rel_in` or `rel_out`, NEVER pairing the normal inner rising wall with
         the normal outer falling wall!), and sets fold curvature knee to `0.85 mm^-1`.
      3. Splat-PSF Calibrated Normal FWHM & Core Weave: raises `fwhm_gate` knee to
         `splat_fwhm_knee_um = 52.0` (matching real `t4_soft50_air88` splatted `P_3d`), allows
         epidermis-offset peaks `|peak_nu_um| <= 18.0 um` (`~2.0 vx` from mid-lamina), and
         measures orthogonal subsurface fiber weave inside the primary lamina parenchyma core.
    """
    t0 = time.perf_counter()
    p_in = np.asarray(p_aligned_stack, dtype=np.float32)
    ct_in = np.asarray(ct_aligned_stack, dtype=np.float32)
    if p_in.ndim != 3 or ct_in.shape != p_in.shape:
        raise ValueError(f"Expected matching 3D stacks (D, H, W), got P={p_in.shape}, CT={ct_in.shape}")
    d_in, h_in, w_in = p_in.shape
    nu_vx = np.asarray(nu_offsets_vx, dtype=np.float32)
    if nu_vx.size != d_in:
        raise ValueError(f"nu_offsets_vx length {nu_vx.size} != stack depth {d_in}")

    dx_canon_um = 25.0
    dx_mm = dx_canon_um / 1000.0
    nu_canon_um = np.linspace(-60.0, 60.0, 17, dtype=np.float32)
    dnu_um = float(nu_canon_um[1] - nu_canon_um[0])  # 7.5 um

    p_3d, nu_um = _psf_resample_3d_to_canonical(p_in, nu_vx, voxel_um, dx_canon_um, nu_canon_um)
    ct_3d, _ = _psf_resample_3d_to_canonical(ct_in, nu_vx, voxel_um, dx_canon_um, nu_canon_um)
    p_3d = np.clip(p_3d, 0.0, 1.0)
    d_c, h_c, w_c = p_3d.shape

    if valid_mask is not None:
        mask_c = _psf_resample_2d(valid_mask.astype(np.float32), voxel_um, dx_canon_um, is_mask=True)
    else:
        mask_c = np.ones((h_c, w_c), dtype=np.float32)

    if sheet_curvature_inv_mm is not None:
        kappa_c = np.abs(_psf_resample_2d(np.asarray(sheet_curvature_inv_mm, dtype=np.float32), voxel_um, dx_canon_um))
    else:
        kappa_c = None

    # Normalize CT cleanly to [0, 1.2]
    ct_lo = float(np.percentile(ct_3d, 5))
    ct_hi = float(np.percentile(ct_3d, 95))
    ct_n3d = np.clip((ct_3d - ct_lo) / max(ct_hi - ct_lo, 1e-4), 0.0, 1.2).astype(np.float32)

    # Primary lamina relative bounds (um) in the aligned stack coordinate frame
    if delta_nu_inner_vx is not None and delta_nu_outer_vx is not None:
        d_in_arr = np.asarray(delta_nu_inner_vx, dtype=np.float32)
        d_out_arr = np.asarray(delta_nu_outer_vx, dtype=np.float32)
        d_lo_v = np.minimum(d_in_arr, d_out_arr)
        d_hi_v = np.maximum(d_in_arr, d_out_arr)
        if delta_nu_mid_vx is not None:
            d_ref = np.asarray(delta_nu_mid_vx, dtype=np.float32)
        else:
            d_ref = 0.5 * (d_lo_v + d_hi_v)
        rel_in_um = _psf_resample_2d((d_lo_v - d_ref) * float(voxel_um), voxel_um, dx_canon_um)
        rel_out_um = _psf_resample_2d((d_hi_v - d_ref) * float(voxel_um), voxel_um, dx_canon_um)
        rel_in_um = np.clip(rel_in_um, -55.0, -6.0).astype(np.float32)
        rel_out_um = np.clip(rel_out_um, 6.0, 55.0).astype(np.float32)
    else:
        rel_in_um, rel_out_um = _infer_primary_lamina_bounds_um(ct_n3d, nu_um)

    lam_mid_um = 0.5 * (rel_in_um + rel_out_um)
    lam_thick_um = np.maximum(rel_out_um - rel_in_um, 12.0)

    # Center thin-shell strip at nu_um = 0
    idx0 = int(np.argmin(np.abs(nu_um)))
    p_epi = (0.20 * p_3d[max(idx0 - 1, 0)] + 0.60 * p_3d[idx0] + 0.20 * p_3d[min(idx0 + 1, d_c - 1)]) * mask_c
    ct_epi = ct_3d[idx0]

    base_h5b2, rim_zone_c, h5b2_diag = _pore_filtered_h5b2_on_canonical(p_epi, ct_epi, mask_c, dx_mm)

    # Active hotspot weight map focusing 3D physics checks on candidate activations
    near_band = np.abs(nu_um) <= 32.0
    p_near_max = np.max(p_3d[near_band], axis=0) * mask_c
    bg_p = float(np.percentile(p_near_max[mask_c > 0.5], 25)) if np.any(mask_c > 0.5) else 0.0
    p_act = np.maximum(p_near_max - bg_p, 0.0)
    p_act_peak = float(np.percentile(p_act[mask_c > 0.5], 99.5)) if np.any(mask_c > 0.5) else 0.0

    if p_act_peak < 0.05:
        veto_full = np.zeros((h_in, w_in), dtype=np.float32)
        return NormalStackPhysicsResult(
            method="H5B-3cal",
            h5b3_score=0.0,
            base_h5b2_score=base_h5b2,
            lateral_stationarity_score=1.0,
            normal_unimodality_score=0.0,
            blister_dome_penalty=0.0,
            fold_halo_penalty=0.0,
            subsurface_fiber_weave_score=0.0,
            normal_fwhm_vx=0.0,
            artifact_veto_mask=veto_full,
            voxel_um=float(voxel_um),
            runtime_sec=time.perf_counter() - t0,
            diagnostics={
                **h5b2_diag,
                "mean_lamina_thickness_um": float(np.mean(lam_thick_um)),
                "peak_nu_um": 0.0,
                "peak_nu_vx": 0.0,
                "fwhm_um": 0.0,
            },
        )

    w_hot = np.where(p_act >= 0.30 * p_act_peak, p_act * p_act, 0.0).astype(np.float32)
    w_sum = float(np.sum(w_hot)) + 1e-8

    # -------------------------------------------------------------------------
    # GATE (i): 3D Lateral-Drift Kinematics ||d(z*, s*) / dnu||
    # -------------------------------------------------------------------------
    p_sub = p_3d[near_band]
    g_nu = ndimage.gaussian_filter1d(p_sub, sigma=1.0, axis=0, order=1, mode="nearest") / dnu_um
    g_z = ndimage.gaussian_filter1d(p_sub, sigma=1.0, axis=1, order=1, mode="reflect") / dx_canon_um
    g_s = ndimage.gaussian_filter1d(p_sub, sigma=1.0, axis=2, order=1, mode="reflect") / dx_canon_um

    wt3 = (p_sub * p_sub).astype(np.float32)
    sig_lk = 120.0 / dx_canon_um
    A_zz = ndimage.gaussian_filter(np.sum(wt3 * g_z * g_z, axis=0), sigma=sig_lk, mode="reflect")
    A_ss = ndimage.gaussian_filter(np.sum(wt3 * g_s * g_s, axis=0), sigma=sig_lk, mode="reflect")
    A_zs = ndimage.gaussian_filter(np.sum(wt3 * g_z * g_s, axis=0), sigma=sig_lk, mode="reflect")
    b_z = -ndimage.gaussian_filter(np.sum(wt3 * g_z * g_nu, axis=0), sigma=sig_lk, mode="reflect")
    b_s = -ndimage.gaussian_filter(np.sum(wt3 * g_s * g_nu, axis=0), sigma=sig_lk, mode="reflect")

    tr_A = A_zz + A_ss
    reg = max(0.05 * float(np.percentile(tr_A[mask_c > 0.5], 95)), 1e-10) if np.any(mask_c > 0.5) else 1e-10
    a11 = A_zz + reg
    a22 = A_ss + reg
    det = np.maximum(a11 * a22 - A_zs * A_zs, 1e-18)
    vz = (a22 * b_z - A_zs * b_s) / det
    vs = (-A_zs * b_z + a11 * b_s) / det
    v_lat_map = np.hypot(vz, vs).astype(np.float32)

    i_neg = int(np.argmin(np.abs(nu_um + 15.0)))
    i_pos = int(np.argmin(np.abs(nu_um - 15.0)))
    p_neg = np.maximum(p_3d[i_neg] - bg_p, 0.0) * mask_c
    p_pos = np.maximum(p_3d[i_pos] - bg_p, 0.0) * mask_c
    dot_np = float(np.sum(p_neg * p_pos))
    nrm_np = math.sqrt(float(np.sum(p_neg * p_neg)) * float(np.sum(p_pos * p_pos))) + 1e-8
    sym_align = (
        float(np.clip(dot_np / nrm_np, 0.0, 1.0))
        if (float(np.max(p_neg)) > 0.08 and float(np.max(p_pos)) > 0.08)
        else 1.0
    )

    v_lat_hot = float(np.sum(w_hot * v_lat_map) / w_sum)
    v_eff = v_lat_hot + 0.85 * max(0.0, 0.82 - sym_align)
    lateral_stationarity = float(np.exp(-((v_eff / 0.30) ** 2)))
    drift_veto_c = np.clip((v_lat_map - 0.30) / 0.45, 0.0, 1.0).astype(np.float32)

    # -------------------------------------------------------------------------
    # GATE (ii): Unimodal Normal Profile Sharpness & Splat-PSF Calibrated FWHM
    # -------------------------------------------------------------------------
    prof_nu = np.tensordot(p_3d, w_hot, axes=([1, 2], [0, 1])) / w_sum
    prof_base = float(np.min(prof_nu))
    prof_rel = np.maximum(prof_nu - prof_base, 0.0)
    peak_idx = int(np.argmax(prof_rel))
    peak_val = float(prof_rel[peak_idx])
    peak_nu_um = float(nu_um[peak_idx])

    if peak_val > 1e-4:
        half_v = 0.5 * peak_val
        left_um = float(nu_um[0])
        for k in range(peak_idx, 0, -1):
            if prof_rel[k - 1] <= half_v <= prof_rel[k]:
                t_lin = (half_v - prof_rel[k - 1]) / max(float(prof_rel[k] - prof_rel[k - 1]), 1e-8)
                left_um = float(nu_um[k - 1] + t_lin * (nu_um[k] - nu_um[k - 1]))
                break
        right_um = float(nu_um[-1])
        for k in range(peak_idx, d_c - 1):
            if prof_rel[k] >= half_v >= prof_rel[k + 1]:
                t_lin = (prof_rel[k] - half_v) / max(float(prof_rel[k] - prof_rel[k + 1]), 1e-8)
                right_um = float(nu_um[k] + t_lin * (nu_um[k + 1] - nu_um[k]))
                break
        fwhm_um = max(right_um - left_um, dnu_um)
    else:
        fwhm_um = 120.0

    sec_peak_ratio = 0.0
    if peak_val > 1e-4:
        for k in range(1, d_c - 1):
            if abs(k - peak_idx) >= 2 and prof_rel[k] >= prof_rel[k - 1] and prof_rel[k] >= prof_rel[k + 1]:
                sec_peak_ratio = max(sec_peak_ratio, float(prof_rel[k] / peak_val))

    fwhm_gate = float(np.exp(-((max(fwhm_um - float(splat_fwhm_knee_um), 0.0) / 26.0) ** 2)))
    center_gate = float(np.exp(-((max(abs(peak_nu_um) - 18.0, 0.0) / 18.0) ** 2)))
    unimodal_gate = float(np.clip(1.0 - 1.25 * max(sec_peak_ratio - 0.22, 0.0), 0.05, 1.0))
    normal_unimodality = float(np.clip(fwhm_gate * center_gate * unimodal_gate, 0.0, 1.0))
    normal_fwhm_vx = float(fwhm_um / float(voxel_um))

    # -------------------------------------------------------------------------
    # GATE (iii): Intra-Lamina Bounded Delamination Cavity Detector
    # Scans strictly inside [rel_in_um + 4, rel_out_um - 4] with upper/lower
    # papyrus peaks strictly confined inside [rel_in_um - 4, rel_out_um + 4] so
    # normal inter-wrap air gaps & neighbor wraps NEVER fire false blisters!
    # -------------------------------------------------------------------------
    nu_3d = nu_um[:, None, None]  # (D_c, 1, 1)
    in_env_3d = (nu_3d >= (rel_in_um[None, :, :] - 4.0)) & (nu_3d <= (rel_out_um[None, :, :] + 4.0))
    ct_masked_env = np.where(in_env_3d, ct_n3d, -1.0)

    cleft_depth_map = np.zeros((h_c, w_c), dtype=np.float32)
    for j in range(1, d_c - 1):
        nu_j = float(nu_um[j])
        # Only test slices strictly inside the primary lamina interior (never inter-wrap air!)
        inside_j = (nu_j > (rel_in_um + 4.0)) & (nu_j < (rel_out_um - 4.0))
        if not np.any(inside_j):
            continue
        lower_pk = np.max(ct_masked_env[:j], axis=0)
        upper_pk = np.max(ct_masked_env[j + 1 :], axis=0)
        valid_both = inside_j & (lower_pk > 0.0) & (upper_pk > 0.0)
        depth_j = np.where(valid_both, np.maximum(np.minimum(upper_pk, lower_pk) - ct_n3d[j], 0.0), 0.0)
        cleft_depth_map = np.maximum(cleft_depth_map, depth_j)

    cleft_sm = ndimage.gaussian_filter(cleft_depth_map, sigma=1.5, mode="reflect")
    cavity_map = np.clip((cleft_sm - 0.24) / 0.30, 0.0, 1.0).astype(np.float32)
    cavity_hot = float(np.sum(w_hot * cavity_map) / w_sum)
    blister_map = np.clip(np.maximum(cavity_map, 0.70 * drift_veto_c), 0.0, 1.0).astype(np.float32)
    blister_dome_penalty = float(
        np.clip(
            max(cavity_hot, 0.55 * cavity_hot + 0.45 * float(np.sum(w_hot * drift_veto_c) / w_sum)),
            0.0,
            1.0,
        )
    )

    # -------------------------------------------------------------------------
    # GATE (iv): Same-Wall Dipolar Fresnel Phase-Halo & Sharp-Fold Curvature Veto
    # Never confuses a normal flat lamina's rising inner wall (+dCT/dnu at rel_in)
    # and falling outer wall (-dCT/dnu at rel_out) with a dipolar phase fringe!
    # -------------------------------------------------------------------------
    dct_dnu = ndimage.gaussian_filter1d(ct_n3d, sigma=0.85, axis=0, order=1, mode="nearest") / dnu_um
    dct_10um = dct_dnu * 10.0

    # Bulk parenchyma core inside primary lamina
    core_half = np.maximum(0.45 * lam_thick_um, 6.0)
    core_mask_3d = np.abs(nu_3d - lam_mid_um[None, :, :]) <= core_half[None, :, :]
    core_cnt = np.maximum(np.sum(core_mask_3d, axis=0), 1.0)
    bulk_paren = np.sum(np.where(core_mask_3d, ct_n3d, 0.0), axis=0) / core_cnt

    # Check outer wall and inner wall SEPARATELY for same-wall dipole + bright Fresnel overshoot
    out_wall_3d = (np.abs(nu_3d - rel_out_um[None, :, :]) <= 11.5) & (nu_3d > (lam_mid_um[None, :, :] + 1.5))
    in_wall_3d = (np.abs(nu_3d - rel_in_um[None, :, :]) <= 11.5) & (nu_3d < (lam_mid_um[None, :, :] - 1.5))
    any_wall_3d = out_wall_3d | in_wall_3d

    # Bright Fresnel overshoot strictly ABOVE bulk parenchyma on either epidermis wall
    ct_wall_max = np.max(np.where(any_wall_3d, ct_n3d, -1.0), axis=0)
    overshoot = np.maximum(ct_wall_max - bulk_paren - 0.14, 0.0)

    # Same-wall sign reversal (both strong +dCT/dnu and strong -dCT/dnu on the SAME wall!)
    pos_out = np.max(np.where(out_wall_3d, np.maximum(dct_10um, 0.0), 0.0), axis=0)
    neg_out = np.max(np.where(out_wall_3d, np.maximum(-dct_10um, 0.0), 0.0), axis=0)
    pos_in = np.max(np.where(in_wall_3d, np.maximum(dct_10um, 0.0), 0.0), axis=0)
    neg_in = np.max(np.where(in_wall_3d, np.maximum(-dct_10um, 0.0), 0.0), axis=0)
    same_wall_dipole = np.maximum(np.minimum(pos_out, neg_out), np.minimum(pos_in, neg_in))

    overshoot_map = np.clip((ndimage.gaussian_filter(overshoot, sigma=1.2, mode="reflect") - 0.06) / 0.22, 0.0, 1.0)
    dipole_map = np.clip((ndimage.gaussian_filter(same_wall_dipole, sigma=1.2, mode="reflect") - 0.11) / 0.22, 0.0, 1.0)
    # Require bright overshoot (or strong conjunction of overshoot + same-wall dipole)
    phase_halo_map = np.clip(overshoot_map * (0.45 + 0.55 * dipole_map), 0.0, 1.0).astype(np.float32)

    if kappa_c is None:
        epi_sm = ndimage.gaussian_filter(rel_out_um, sigma=2.5, mode="reflect")
        lap_mm = np.abs(ndimage.laplace(epi_sm) / (dx_canon_um * dx_canon_um)) * 1000.0
        kappa_c = lap_mm.astype(np.float32)

    # Normal scroll wrap curvature is 0.10-0.55 mm^-1; sharp fold hinges exceed 0.85 mm^-1
    curv_map = np.clip((kappa_c - 0.85) / 1.15, 0.0, 1.0).astype(np.float32)
    fold_halo_map = np.clip(
        np.maximum(0.85 * curv_map, 0.90 * phase_halo_map) + 0.35 * curv_map * phase_halo_map,
        0.0,
        1.0,
    ).astype(np.float32)
    fold_halo_penalty = float(np.clip(float(np.sum(w_hot * fold_halo_map) / w_sum), 0.0, 1.0))

    # -------------------------------------------------------------------------
    # GATE (v): Primary-Lamina Core Orthogonal Recto/Verso Fiber Weave Intactness
    # -------------------------------------------------------------------------
    ct_sub = bulk_paren.astype(np.float32)
    hp_sub = ct_sub - ndimage.gaussian_filter(ct_sub, sigma=max(1.5, 45.0 / dx_canon_um), mode="reflect")
    sig_perp_c = max(0.8, 22.0 / dx_canon_um)
    sig_along_c = max(2.2, 70.0 / dx_canon_um)
    gz_f = ndimage.gaussian_filter1d(
        ndimage.gaussian_filter1d(hp_sub, sigma=sig_along_c, axis=1, mode="reflect"),
        sigma=sig_perp_c,
        axis=0,
        order=1,
        mode="reflect",
    )
    gs_f = ndimage.gaussian_filter1d(
        ndimage.gaussian_filter1d(hp_sub, sigma=sig_along_c, axis=0, mode="reflect"),
        sigma=sig_perp_c,
        axis=1,
        order=1,
        mode="reflect",
    )
    e0 = ndimage.gaussian_filter(gz_f * gz_f, sigma=2.0, mode="reflect")
    e90 = ndimage.gaussian_filter(gs_f * gs_f, sigma=2.0, mode="reflect")
    balance = 2.0 * np.sqrt(np.maximum(e0 * e90, 0.0)) / (e0 + e90 + 1e-6)
    contrast_f = np.clip(np.sqrt(e0 + e90) / 0.045, 0.0, 1.0)
    paren_sub = np.clip((ct_sub - 0.25) / 0.40, 0.0, 1.0)
    weave_map = np.clip(balance * contrast_f * paren_sub, 0.0, 1.0).astype(np.float32)
    subsurface_fiber_weave = float(np.clip(float(np.sum(w_hot * weave_map) / w_sum), 0.0, 1.0))

    weave_gate = 0.45 + 0.55 * subsurface_fiber_weave
    h5b3_cal_score = float(
        np.clip(
            base_h5b2
            * lateral_stationarity
            * normal_unimodality
            * ((1.0 - blister_dome_penalty) ** 2.0)
            * ((1.0 - fold_halo_penalty) ** 2.0)
            * weave_gate,
            0.0,
            1.0,
        )
    )

    veto_c = np.clip(np.maximum.reduce([blister_map, fold_halo_map, drift_veto_c, rim_zone_c]), 0.0, 1.0)
    y_up = np.linspace(0.0, h_c - 1.0, h_in, dtype=np.float32)
    x_up = np.linspace(0.0, w_c - 1.0, w_in, dtype=np.float32)
    yi0 = np.floor(y_up).astype(np.int32)
    yi1 = np.minimum(yi0 + 1, h_c - 1)
    yf = (y_up - yi0)[:, None]
    xi0 = np.floor(x_up).astype(np.int32)
    xi1 = np.minimum(xi0 + 1, w_c - 1)
    xf = (x_up - xi0)[None, :]
    vy = veto_c[yi0, :] + yf * (veto_c[yi1, :] - veto_c[yi0, :])
    artifact_veto_full = np.clip(vy[:, xi0] + xf * (vy[:, xi1] - vy[:, xi0]), 0.0, 1.0).astype(np.float32)

    return NormalStackPhysicsResult(
        method="H5B-3cal",
        h5b3_score=h5b3_cal_score,
        base_h5b2_score=base_h5b2,
        lateral_stationarity_score=lateral_stationarity,
        normal_unimodality_score=normal_unimodality,
        blister_dome_penalty=blister_dome_penalty,
        fold_halo_penalty=fold_halo_penalty,
        subsurface_fiber_weave_score=subsurface_fiber_weave,
        normal_fwhm_vx=normal_fwhm_vx,
        artifact_veto_mask=artifact_veto_full,
        voxel_um=float(voxel_um),
        runtime_sec=time.perf_counter() - t0,
        diagnostics={
            **h5b2_diag,
            "v_lat_hot": v_lat_hot,
            "sym_align_15um": sym_align,
            "fwhm_um": fwhm_um,
            "peak_nu_um": peak_nu_um,
            "peak_nu_vx": float(peak_nu_um / float(voxel_um)),
            "sec_peak_ratio": sec_peak_ratio,
            "cavity_hot": cavity_hot,
            "mean_lamina_thickness_um": float(np.mean(lam_thick_um)),
            "splat_fwhm_knee_um": float(splat_fwhm_knee_um),
        },
    )


# =============================================================================
# PART 3: REAL GT CALIBRATION WINDOW SELECTOR & 8-PANEL GT PLATE RENDERER
# =============================================================================


def compute_surface_curvature_inv_mm(
    pts_zyx: np.ndarray,
    normals_zyx: np.ndarray,
    *,
    voxel_um: float = 9.362,
    smooth_sigma: float = 2.0,
) -> np.ndarray:
    """Estimate smooth local mean surface curvature |kappa| in mm^-1 from a (H, W, 3) mesh & unit normals."""
    pts = np.asarray(pts_zyx, dtype=np.float32)
    nrm = np.asarray(normals_zyx, dtype=np.float32)
    dx_mm = float(voxel_um) / 1000.0

    # Smooth normals gently to avoid finite-difference discretization noise
    n_sm = np.stack(
        [ndimage.gaussian_filter(nrm[..., c], sigma=float(smooth_sigma), mode="nearest") for c in range(3)],
        axis=-1,
    )
    n_len = np.linalg.norm(n_sm, axis=-1, keepdims=True)
    n_sm = n_sm / np.maximum(n_len, 1e-6)

    dp_dr = np.gradient(pts, axis=0)
    dp_dc = np.gradient(pts, axis=1)
    dn_dr = np.gradient(n_sm, axis=0)
    dn_dc = np.gradient(n_sm, axis=1)

    ds_r_mm = np.maximum(np.linalg.norm(dp_dr, axis=-1) * dx_mm, 1e-4)
    ds_c_mm = np.maximum(np.linalg.norm(dp_dc, axis=-1) * dx_mm, 1e-4)
    k_r = np.linalg.norm(dn_dr, axis=-1) / ds_r_mm
    k_c = np.linalg.norm(dn_dc, axis=-1) / ds_c_mm
    kappa = np.clip(0.5 * (k_r + k_c), 0.0, 20.0).astype(np.float32)
    return kappa


def select_covered_gt_calibration_windows(
    points: np.ndarray,
    ok: np.ndarray,
    ink: np.ndarray,
    area: np.ndarray,
    covered_cubes: Sequence[Sequence[int]],
    *,
    rows_slice: Tuple[int, int],
    cols_slice: Tuple[int, int],
    preferred_cubes: Optional[Sequence[Sequence[int]]] = None,
    side: int = 256,
    win_h: int = 448,
    win_w: int = 576,
    n_pos: int = 3,
    n_neg: int = 3,
    min_pos_ink_px: int = 250,
    min_coverage_frac: float = 0.95,
    max_extra_cubes: int = 8,
    interior_margin_vx: int = 8,
) -> dict[str, Any]:
    """Select non-overlapping positive-ink and zero-ink GT windows covered by `covered_cubes`.

    Uses a fast subsampled 3D cube-containment check across the `(rows_slice, cols_slice)`
    sheet grid to pick up to `n_pos` real positive-ink windows (`gt_ink_px >= min_pos_ink_px`)
    and `n_neg` confirmed zero-ink blank windows (`gt_ink_px == 0` inside `area`), greedily
    minimizing extra cubes beyond `preferred_cubes` while guaranteeing `>= min_coverage_frac`
    3D coverage and zero pairwise spatial overlap.
    """
    r0, r1 = int(rows_slice[0]), int(rows_slice[1])
    c0, c1 = int(cols_slice[0]), int(cols_slice[1])
    h_tot = max(r1 - r0, 1)
    w_tot = max(c1 - c0, 1)
    wh = min(int(win_h), h_tot)
    ww = min(int(win_w), w_tot)

    cubes = [tuple(int(v) for v in c) for c in covered_cubes]
    pref_set = {tuple(int(v) for v in c) for c in (preferred_cubes if preferred_cubes is not None else cubes)}
    if not cubes:
        return {"windows": [], "required_cubes": [], "extra_cubes": []}

    pts_sub = np.asarray(points[r0:r1, c0:c1], dtype=np.float32)
    ok_sub = np.asarray(ok[r0:r1, c0:c1], dtype=bool)
    ink_sub = np.asarray(ink[r0:r1, c0:c1], dtype=bool)
    area_sub = np.asarray(area[r0:r1, c0:c1], dtype=bool)

    # Precompute union coverage mask on 4x downsampled grid for speed
    ds = 4
    pts_ds = pts_sub[::ds, ::ds]
    ok_ds = ok_sub[::ds, ::ds]
    m_vx = int(interior_margin_vx)
    cov_by_cube_ds: list[np.ndarray] = []
    any_cov_ds = np.zeros(ok_ds.shape, dtype=bool)
    for oz, oy, ox in cubes:
        in_c = (
            ok_ds
            & (pts_ds[..., 0] >= oz + m_vx)
            & (pts_ds[..., 0] < oz + side - m_vx)
            & (pts_ds[..., 1] >= oy + m_vx)
            & (pts_ds[..., 1] < oy + side - m_vx)
            & (pts_ds[..., 2] >= ox + m_vx)
            & (pts_ds[..., 2] < ox + side - m_vx)
        )
        cov_by_cube_ds.append(in_c)
        any_cov_ds |= in_c

    step_r = max(32, wh // 4)
    step_c = max(32, ww // 4)
    r_starts = list(range(0, max(h_tot - wh, 0) + 1, step_r))
    if not r_starts or r_starts[-1] != max(h_tot - wh, 0):
        r_starts.append(max(h_tot - wh, 0))
    c_starts = list(range(0, max(w_tot - ww, 0) + 1, step_c))
    if not c_starts or c_starts[-1] != max(w_tot - ww, 0):
        c_starts.append(max(w_tot - ww, 0))

    pos_cands: list[dict[str, Any]] = []
    neg_cands: list[dict[str, Any]] = []

    for sr in r_starts:
        er = sr + wh
        dr0, dr1 = sr // ds, max(sr // ds + 1, (er + ds - 1) // ds)
        for sc in c_starts:
            ec = sc + ww
            dc0, dc1 = sc // ds, max(sc // ds + 1, (ec + ds - 1) // ds)

            w_ok = ok_sub[sr:er, sc:ec]
            ok_frac = float(w_ok.mean())
            if ok_frac < 0.85:
                continue

            w_ok_ds = ok_ds[dr0:dr1, dc0:dc1]
            n_ok_ds = int(w_ok_ds.sum())
            if n_ok_ds < 16:
                continue
            cov_frac = float((any_cov_ds[dr0:dr1, dc0:dc1] & w_ok_ds).sum()) / float(n_ok_ds)
            if cov_frac < float(min_coverage_frac):
                continue

            w_area = area_sub[sr:er, sc:ec] & w_ok
            area_frac = float(w_area.mean())
            w_ink = ink_sub[sr:er, sc:ec] & w_ok
            n_ink = int(w_ink.sum())

            # Find minimal intersecting cubes for this window
            win_cubes: list[tuple[int, int, int]] = []
            for c_idx, c_org in enumerate(cubes):
                if np.any(cov_by_cube_ds[c_idx][dr0:dr1, dc0:dc1]):
                    win_cubes.append(c_org)
            extra = [c for c in win_cubes if c not in pref_set]

            rec = {
                "rows": [r0 + sr, r0 + er],
                "cols": [c0 + sc, c0 + ec],
                "rel_rows": [sr, er],
                "rel_cols": [sc, ec],
                "ok_frac": round(ok_frac, 4),
                "area_frac": round(area_frac, 4),
                "coverage_frac": round(cov_frac, 4),
                "gt_ink_px": n_ink,
                "gt_ink_frac": round(n_ink / max(float(w_ok.sum()), 1.0), 5),
                "cubes": win_cubes,
                "n_extra_cubes": len(extra),
                "extra_cubes": extra,
            }
            if n_ink >= int(min_pos_ink_px) and area_frac >= 0.45:
                pos_cands.append(rec)
            elif n_ink == 0 and area_frac >= 0.55:
                neg_cands.append(rec)

    def _overlaps(a: dict[str, Any], b: dict[str, Any]) -> bool:
        ar0, ar1 = a["rel_rows"]
        ac0, ac1 = a["rel_cols"]
        br0, br1 = b["rel_rows"]
        bc0, bc1 = b["rel_cols"]
        return not (ar1 <= br0 or br1 <= ar0 or ac1 <= bc0 or bc1 <= ac0)

    selected: list[dict[str, Any]] = []
    used_extra: set[tuple[int, int, int]] = set()

    # Sort positives: minimize new extra cubes, then prefer rich ink density (sweet spot 1500..25000 px)
    def _pick_group(cands: list[dict[str, Any]], label: str, target_n: int, prefer_ink: bool) -> list[dict[str, Any]]:
        picked: list[dict[str, Any]] = []
        remaining = list(cands)
        for _ in range(int(target_n)):
            best = None
            best_key = None
            for cand in remaining:
                if any(_overlaps(cand, s) for s in selected):
                    continue
                new_extra = [c for c in cand["extra_cubes"] if c not in used_extra]
                if len(used_extra) + len(new_extra) > int(max_extra_cubes):
                    continue
                if prefer_ink:
                    # Prefer fewest new extra cubes, highest ink coverage (capped so single solid blob doesn't dominate)
                    key = (len(new_extra), -min(cand["gt_ink_px"], 18000), -cand["coverage_frac"], -cand["area_frac"])
                else:
                    # Prefer fewest new extra cubes, highest confirmed blank area_frac & coverage
                    key = (len(new_extra), -cand["area_frac"], -cand["coverage_frac"], -cand["ok_frac"])
                if best_key is None or key < best_key:
                    best_key = key
                    best = cand
            if best is None:
                break
            for c in best["extra_cubes"]:
                used_extra.add(c)
            out_rec = {
                **best,
                "label": label,
                "gt_class": 1 if label == "pos_ink" else 0,
                "cubes": [list(c) for c in best["cubes"]],
                "extra_cubes": [list(c) for c in best["extra_cubes"]],
            }
            picked.append(out_rec)
            selected.append(out_rec)
        return picked

    pos_sel = _pick_group(pos_cands, "pos_ink", n_pos, prefer_ink=True)
    neg_sel = _pick_group(neg_cands, "neg_blank", n_neg, prefer_ink=False)

    req_set: set[tuple[int, int, int]] = set()
    for w_rec in pos_sel + neg_sel:
        for c in w_rec["cubes"]:
            req_set.add((int(c[0]), int(c[1]), int(c[2])))

    return {
        "n_pos_selected": len(pos_sel),
        "n_neg_selected": len(neg_sel),
        "n_pos_candidates": len(pos_cands),
        "n_neg_candidates": len(neg_cands),
        "windows": pos_sel + neg_sel,
        "required_cubes": sorted(req_set),
        "extra_cubes": sorted(used_extra),
    }


def render_wave7_gt_calibration_plate(
    *,
    window_id: str,
    scroll: str,
    gt_label: str,
    voxel_um: float,
    ct_mid_2d: np.ndarray,
    gt_ink_2d: np.ndarray,
    gt_area_2d: np.ndarray,
    fus3_bandmax: np.ndarray,
    fus3_thin_mid: np.ndarray,
    h6c3_hard_thin: np.ndarray,
    h6c3_soft_thin: np.ndarray,
    disagree_soft_thin: np.ndarray,
    veto_cal_mask_2d: np.ndarray,
    ct_bscan: np.ndarray,
    p_soft_bscan: np.ndarray,
    nu_dense: np.ndarray,
    delta_in_row: np.ndarray,
    delta_mid_row: np.ndarray,
    delta_out_row: np.ndarray,
    meta: Mapping[str, Any],
    out_png: Path,
) -> None:
    """Render an 8-panel real-GT calibration diagnostic plate (4x2 dark theme + 2 mm cyan scale bars)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hz, ws = ct_mid_2d.shape
    dx_mm = float(voxel_um) / 1000.0
    h_mm = hz * dx_mm
    w_mm = ws * dx_mm
    ext = [0.0, w_mm, h_mm, 0.0]
    bar_mm = min(2.0, 0.30 * w_mm)

    pos_ct = ct_mid_2d[ct_mid_2d > 2.0]
    c_lo, c_hi = (np.percentile(pos_ct, [2.0, 99.0]) if pos_ct.size >= 32 else (0.0, 255.0))
    if c_hi <= c_lo:
        c_lo, c_hi = 0.0, 255.0

    fig, axes = plt.subplots(4, 2, figsize=(19.0, 17.5), dpi=150)
    fig.patch.set_facecolor("#111317")

    def _add_bar(ax: Any) -> None:
        ax.plot([0.25, 0.25 + bar_mm], [h_mm - 0.28, h_mm - 0.28], color="#00e5ff", lw=2.4)
        ax.text(0.25, max(0.18, h_mm - 0.54), f"{bar_mm:.1f} mm", color="#00e5ff", fontsize=7.6, fontweight="bold")

    def _style(ax: Any, title: str, color: str = "#f8f8f2", xlabel: str = "Sheet Col (mm)", ylabel: str = "Sheet Row (mm)") -> None:
        ax.set_facecolor("#111317")
        ax.set_title(title, color=color, fontsize=8.6, fontweight="bold", pad=4)
        ax.set_xlabel(xlabel, color="#c9d1d9", fontsize=7.4)
        ax.set_ylabel(ylabel, color="#c9d1d9", fontsize=7.4)
        ax.tick_params(colors="#c9d1d9", labelsize=7.2)

    has_gt_ink = bool(np.any(gt_ink_2d > 0.5))
    x_grid = np.linspace(0.0, w_mm, ws)
    y_grid = np.linspace(0.0, h_mm, hz)

    def _fmt(v: Any, nd: int = 4) -> str:
        return "n/a" if v is None else f"{float(v):.{nd}f}"

    pix = meta.get("pixel_metrics", {})
    s_stock = meta.get("h5b3_stock_soft", {})
    s_cal = meta.get("h5b3_cal_soft", {})
    f_cal = meta.get("h5b3_cal_fusion3", {})

    # Panel 1: Mid-Lamina CT + subtle GT ink contour
    ax = axes[0, 0]
    ax.imshow(ct_mid_2d, cmap="gray", vmin=float(c_lo), vmax=float(c_hi), extent=ext, aspect="equal")
    if has_gt_ink:
        ax.contour(x_grid, y_grid, gt_ink_2d.astype(np.float32), levels=[0.5], colors=["#50fa7b"], linewidths=0.75, alpha=0.80)
    _add_bar(ax)
    _style(
        ax,
        f"1. Mid-Lamina CT (T6-A H6A-3 CT-only) + GT Contour (green) | thick={meta.get('t6a_mean_lamina_thickness_vx', 0):.2f}vx | "
        f"weave={s_cal.get('subsurface_fiber_weave_score', 0):.2f}",
        "#8be9fd",
    )

    # Panel 2: Ground-Truth Ink Mask over CT
    ax = axes[0, 1]
    ax.imshow(ct_mid_2d, cmap="gray", vmin=float(c_lo), vmax=float(c_hi), extent=ext, aspect="equal", alpha=0.65)
    gt_rgba = np.zeros((hz, ws, 4), dtype=np.float32)
    gt_rgba[gt_area_2d > 0.5] = [0.15, 0.35, 0.70, 0.16]
    gt_rgba[gt_ink_2d > 0.5] = [0.31, 0.98, 0.48, 0.85]
    ax.imshow(gt_rgba, extent=ext, aspect="equal")
    _add_bar(ax)
    _style(
        ax,
        f"2. Ground-Truth Label ({gt_label}) | gt_ink_px={meta.get('gt_ink_px', 0)} | "
        f"area_frac={meta.get('area_frac', 0)*100:.1f}% | cov={meta.get('coverage_frac', 0)*100:.1f}%",
        "#50fa7b" if gt_label == "pos_ink" else "#f1fa8c",
    )

    # Panel 3: FusionV2-3R (+-2 vx band-max at GT surface)
    ax = axes[1, 0]
    ax.imshow(fus3_bandmax, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    m_fb = pix.get("fusion3_bandmax2_gt", {})
    _style(
        ax,
        f"3. FusionV2-3R (+-2vx Band-Max @ GT) | pixAUC={_fmt(m_fb.get('roc_auc'))} | "
        f"PR={_fmt(m_fb.get('pr_auc'))} | p99={_fmt(m_fb.get('p99'), 3)}",
        "#ffb86c",
    )

    # Panel 4: FusionV2-3R (0.5 vx thin-shell at delta_nu_mid)
    ax = axes[1, 1]
    ax.imshow(fus3_thin_mid, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    m_ft = pix.get("fusion3_thin_mid", {})
    _style(
        ax,
        f"4. FusionV2-3R (0.5vx Thin-Shell @ delta_mid) | pixAUC={_fmt(m_ft.get('roc_auc'))} | "
        f"H5B-2={_fmt(meta.get('h5b2_fusion3_thin'))} | H5B-3cal={_fmt(f_cal.get('h5b3_score'))}",
        "#bd93f9",
    )

    # Panel 5: Stock Hard-Floor T6-C (0.5 vx thin-shell at delta_nu_mid)
    ax = axes[2, 0]
    ax.imshow(h6c3_hard_thin, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    m_ht = pix.get("h6c3_hard_thin_mid", {})
    _style(
        ax,
        f"5. Stock Hard-Floor T6-C (0.5vx @ delta_mid) | pixAUC={_fmt(m_ht.get('roc_auc'))} | "
        f"PR={_fmt(m_ht.get('pr_auc'))} | p99={_fmt(m_ht.get('p99'), 3)}",
        "#f1fa8c",
    )

    # Panel 6: Wave-7A Soft-Floor T6-C (0.5 vx thin-shell at delta_nu_mid)
    ax = axes[2, 1]
    ax.imshow(h6c3_soft_thin, cmap="inferno", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    _add_bar(ax)
    m_st = pix.get("h6c3_soft_thin_mid", {})
    _style(
        ax,
        f"6. Soft-Floor T6-C (H6C-3soft, 0.5vx @ delta_mid) | pixAUC={_fmt(m_st.get('roc_auc'))} | "
        f"stock H5B-3={_fmt(s_stock.get('h5b3_score'))} -> H5B-3cal={_fmt(s_cal.get('h5b3_score'))}",
        "#ff79c6",
    )

    # Panel 7: Soft-Floor Epistemic Disagreement + H5B-3cal Veto Contour + GT Contour
    ax = axes[3, 0]
    ax.imshow(disagree_soft_thin, cmap="magma", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
    veto_r = veto_cal_mask_2d
    if veto_r.shape != ct_mid_2d.shape:
        zy = np.linspace(0.0, veto_r.shape[0] - 1.0, hz)
        zx = np.linspace(0.0, veto_r.shape[1] - 1.0, ws)
        zz, xx = np.meshgrid(zy, zx, indexing="ij")
        veto_r = ndimage.map_coordinates(veto_r.astype(np.float32), [zz, xx], order=1, mode="nearest")
    if float(np.max(veto_r)) > 0.25:
        ax.contour(x_grid, y_grid, veto_r, levels=[0.40], colors=["#00e5ff"], linewidths=1.0)
    if has_gt_ink:
        ax.contour(x_grid, y_grid, gt_ink_2d.astype(np.float32), levels=[0.5], colors=["#50fa7b"], linewidths=0.70, alpha=0.80)
    _add_bar(ax)
    _style(
        ax,
        f"7. Disagreement + H5B-3cal Veto (cyan) | blisPen: {s_stock.get('blister_dome_penalty', 0):.2f}->{s_cal.get('blister_dome_penalty', 0):.2f} | "
        f"foldPen: {s_stock.get('fold_halo_penalty', 0):.2f}->{s_cal.get('fold_halo_penalty', 0):.2f}",
        "#ff5555",
    )

    # Panel 8: Central Normal B-Scan (CT + Soft-Floor T6-C Overlay + Bilateral CT Curves)
    ax = axes[3, 1]
    s_mm = np.linspace(0.0, w_mm, ws)
    nu_min, nu_max = float(nu_dense[0]), float(nu_dense[-1])
    b_pos = ct_bscan[ct_bscan > 2.0]
    b_lo, b_hi = (np.percentile(b_pos, [2.0, 99.0]) if b_pos.size >= 32 else (0.0, 255.0))
    if b_hi <= b_lo:
        b_lo, b_hi = 0.0, 255.0
    ax.imshow(ct_bscan, cmap="gray", vmin=float(b_lo), vmax=float(b_hi), extent=[0.0, w_mm, nu_max, nu_min], aspect="auto")
    alpha_b = np.clip((p_soft_bscan - 0.12) / 0.65, 0.0, 0.85)
    ax.imshow(p_soft_bscan, cmap="inferno", vmin=0.08, vmax=0.95, alpha=alpha_b, extent=[0.0, w_mm, nu_max, nu_min], aspect="auto")
    ax.plot(s_mm, delta_in_row, color="#00e5ff", lw=1.2, alpha=0.85, label="delta_inner (-n)")
    ax.plot(s_mm, delta_mid_row, color="#50fa7b", lw=1.6, alpha=0.95, label="delta_mid")
    ax.plot(s_mm, delta_out_row, color="#ff79c6", lw=1.2, alpha=0.85, label="delta_outer (+n)")
    ax.axhline(0.0, color="#ffffff", ls=":", lw=0.9, alpha=0.65, label="GT nu=0")
    ax.legend(loc="upper right", fontsize=6.8, facecolor="#111317", edgecolor="#44475a", labelcolor="#f8f8f2", ncol=4)
    emp = meta.get("empirical_normal_profile", {})
    _style(
        ax,
        f"8. Central Normal B-Scan (CT + Soft T6-C) | peak_rel_GT={_fmt(emp.get('peak_nu_rel_gt_vx'), 2)}vx | "
        f"FWHM={_fmt(emp.get('fwhm_vx'), 2)}vx ({_fmt(emp.get('fwhm_um'), 1)}um)",
        "#50fa7b",
        xlabel="Sheet Col (mm)",
        ylabel="Normal Offset nu (vx)",
    )

    fig.suptitle(
        f"PHASE 4 WAVE-7A REAL-GT CALIBRATION PLATE ({scroll} | {window_id} | {gt_label}) | "
        f"{voxel_um:.3f} um | P3d_mut={meta.get('p3d_bytes_mutated', 0)}B",
        color="#8be9fd",
        fontsize=11.8,
        fontweight="bold",
        y=0.992,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.955, bottom=0.035, hspace=0.30, wspace=0.12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
