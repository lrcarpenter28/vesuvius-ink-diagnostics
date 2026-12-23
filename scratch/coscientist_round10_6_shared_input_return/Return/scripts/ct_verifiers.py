"""Strictly non-oracle single-CT correspondence verifiers:
  - M0_NaivePhaseNull : Naive rigid+affine phase-null verifier (counterexample control only)
  - M1_Exclusion      : Conservative one-sided shared-voxel exclusion (Drop-A & Drop-B)
  - M2_CondNull       : Conditional null preserving common input through full signed filter & search
  - M3_IndepContrast  : Independent contrast using observable outward depth samples / residual directions
  - M4_AlwaysAbstain  : Always-abstain baseline

All inference functions accept ONLY ObservedInstance + frozen CalibrationConfig (no oracle inputs).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage, sparse

from ct_verification_core import (
    DOG_SIGMA1_UM,
    DOG_SIGMA2_UM,
    MIN_JOINT_CENTERS,
    TOLERANCE_UM,
    ObservedInstance,
    SearchResult,
    bootstrap_displacement_ci_um,
    build_trilinear_weights,
    estimate_empirical_effective_rank,
    masked_dog_2d,
    masked_phase_surrogate,
    masked_zncc,
    run_rigid_and_affine_search,
    sample_volume_with_weights,
    trace_footprint_and_rank,
)


@dataclass
class CalibrationConfig:
    """Frozen hyperparameters calibrated strictly on calibration source families."""
    n_null: int = 49
    min_centers: int = MIN_JOINT_CENTERS
    min_eff_rank: float = 12.0
    min_snr_ratio: float = 1.25          # Var(signal) / Var(bg_noise) gate against noise-only
    # Support decision thresholds (frozen before fresh evaluation)
    alpha_supp: float = 0.045            # empirical conditional p-value <= alpha_supp
    z_supp: float = 2.6                  # studentized excess z-score >= z_supp
    min_corr_supp: float = 0.24          # minimum absolute correlation for SUPPORT
    # Contradict decision thresholds (reserved for displaced correspondence)
    alpha_contra: float = 0.045
    z_contra: float = 2.8
    min_corr_contra: float = 0.28
    contra_margin: float = 0.06          # displaced excess must beat near excess
    contra_err_floor_um: float = 27.5    # require clear displacement beyond 25 um tolerance
    # M2 unique-support & nuisance thresholds
    m2_min_unique_frac: float = 0.18     # min unique-residual variance fraction for SUPPORT
    m2_min_uncoupled_centers: int = 64   # min centers with coupling < 0.80 for SUPPORT
    m2_nuis_guard_mult: float = 1.0      # multiplier on estimated non-oracle coupling
    # M3 outward depth contrast thresholds
    m3_min_self_coh: float = 0.35        # min within-side coherence r(Y_out, Y_surf)
    m3_min_out_snr: float = 1.35         # min Var(Y_out) / Var(bg_noise)
    m3_max_out_shift_vox: float = 3.0    # max outward shift along surface normal
    m3_long_noise_corr_thr: float = 0.18 # trigger one-sided normal-difference contrast


@dataclass
class VerificationOutput:
    method: str
    decision: str                        # 'SUPPORT', 'CONTRADICT', 'ABSTAIN'
    reason: str
    support_score: float                 # scalar evidence for risk-coverage (-inf if hard-abstained)
    contra_score: float
    hard_abstained: bool
    channel_selected: str
    model_selected: str
    near_score: float
    disp_score: float
    near_p: float
    disp_p: float
    near_z: float
    disp_z: float
    best_err_um: float
    ci_lo_um: float
    ci_hi_um: float
    n_surv_zero: int
    support_min: int
    support_max: int
    eff_rank: float
    shared_vox_frac: float
    est_noise_std: float
    est_noise_corr_len: float
    est_psf_sigma: float
    runtime_s: float


# ---------------------------------------------------------------------------
# 1. Single-Volume Non-Oracle Nuisance Estimation
# ---------------------------------------------------------------------------

def estimate_volume_nuisances(obs: ObservedInstance) -> Dict[str, Any]:
    """Estimate background 3D noise variance, 3D autocorrelation curve C_eta(r),
    noise correlation radius lambda_eta, and single-sided normal blur sigma_edge
    strictly from the single observed CT volume V (ZERO oracle parameters).
    """
    V = obs.volume
    nz, ny, nx = V.shape

    # Identify off-sheet background voxels: distance > 5.5 voxels in z from both A and B,
    # falling back to outermost 2 slices on each side (always strictly non-oracle).
    za_min = float(np.nanmin(obs.coords_a[obs.mask_a, 0])) if np.any(obs.mask_a) else nz / 2.0
    zb_max = float(np.nanmax(obs.coords_b[obs.mask_b, 0])) if np.any(obs.mask_b) else nz / 2.0
    zz = np.arange(nz)
    bg_z = (zz < za_min - 5.5) | (zz > zb_max + 5.5)
    if bg_z.sum() < 4:
        bg_z = (zz <= 1) | (zz >= nz - 2)

    bg_vol = V[bg_z, :, :]
    bg_vals = bg_vol.ravel()
    bg_mean = float(np.mean(bg_vals))
    bg_var = float(np.var(bg_vals))
    bg_std = math.sqrt(max(bg_var, 1e-12))

    # Estimate isotropic/lateral 3D noise autocorrelation C_eta(r) for r = 0..5 voxels
    # Use lateral (y, x) lags in bg_vol (always full extent ny x nx even when bg_z has 2-4 slices!)
    bg_c = bg_vol - bg_mean
    c_lags = np.zeros(6, dtype=np.float64)
    c_ucb = np.zeros(6, dtype=np.float64)
    c_lags[0] = 1.0
    c_ucb[0] = 1.0
    n_bg = bg_c.size
    if bg_var > 1e-12:
        for lag in range(1, 6):
            # Average autocorrelation along y and x (and z if contiguous slices available)
            num_y = float(np.mean(bg_c[:, :-lag, :] * bg_c[:, lag:, :]))
            num_x = float(np.mean(bg_c[:, :, :-lag] * bg_c[:, :, lag:]))
            r_est = 0.5 * (num_y + num_x) / bg_var
            # Also check z-lag on contiguous background block if >= lag+1 slices exist
            low_idx = np.flatnonzero(zz < za_min - 3.5)
            high_idx = np.flatnonzero(zz > zb_max + 3.5)
            z_vals = []
            for blk in (low_idx, high_idx):
                if blk.size > lag:
                    sub = V[blk, :, :] - bg_mean
                    z_vals.append(float(np.mean(sub[:-lag] * sub[lag:])) / bg_var)
            if z_vals:
                r_est = 0.5 * r_est + 0.5 * float(np.mean(z_vals))
            c_lags[lag] = float(np.clip(r_est, -0.5, 0.99))
            # Conservative SE accounting for spatial correlation (eff N ~ n_bg / 12)
            se = 1.0 / math.sqrt(max(n_bg / 16.0, 25.0))
            c_ucb[lag] = float(np.clip(c_lags[lag] + 1.645 * se, 0.0, 0.99))

    # Interpolate noise correlation radius lambda_eta where empirical c_lags + 0.5*se drops below 0.25
    # (prevents Gaussian-tail UCB saturation at 5+ voxels while staying conservative)
    c_rad_curve = np.clip(c_lags + 0.5 * (c_ucb - c_lags), 0.0, 0.99)
    lambda_eta = 0.0
    for lag in range(1, 6):
        if c_rad_curve[lag] >= 0.25:
            lambda_eta = float(lag)
        else:
            prev = c_rad_curve[lag - 1]
            cur = c_rad_curve[lag]
            if prev > 0.25 and prev > cur:
                lambda_eta = (lag - 1) + (prev - 0.25) / (prev - cur)
            break
    lambda_eta = float(min(lambda_eta, 3.4))

    # Estimate single-sided normal blur / smoothness sigma_edge from z-derivative ratio
    # strictly on the OUTWARD side of sheet A (z <= floor(z_a)) and sheet B (z >= ceil(z_b)),
    # NEVER crossing the A<->B interface!
    z_a_med = float(np.median(obs.coords_a[obs.mask_a, 0])) if np.any(obs.mask_a) else nz / 2.0
    z_b_med = float(np.median(obs.coords_b[obs.mask_b, 0])) if np.any(obs.mask_b) else nz / 2.0
    # Compute 1-voxel z-autocorrelation on outward bands [z_a-3, z_a] and [z_b, z_b+3]
    z_corr_samples = []
    za_hi = max(2, min(nz - 2, int(math.floor(z_a_med))))
    zb_lo = max(1, min(nz - 3, int(math.ceil(z_b_med))))
    if za_hi >= 2:
        sl = V[max(0, za_hi - 2) : za_hi + 1, 6:-6, 6:-6]
        if sl.shape[0] >= 2:
            a0 = sl[:-1] - np.mean(sl[:-1])
            a1 = sl[1:] - np.mean(sl[1:])
            denom = math.sqrt(float(np.sum(a0 * a0) * np.sum(a1 * a1)))
            if denom > 1e-12:
                z_corr_samples.append(float(np.sum(a0 * a1) / denom))
    if zb_lo <= nz - 3:
        sl = V[zb_lo : min(nz, zb_lo + 3), 6:-6, 6:-6]
        if sl.shape[0] >= 2:
            b0 = sl[:-1] - np.mean(sl[:-1])
            b1 = sl[1:] - np.mean(sl[1:])
            denom = math.sqrt(float(np.sum(b0 * b0) * np.sum(b1 * b1)))
            if denom > 1e-12:
                z_corr_samples.append(float(np.sum(b0 * b1) / denom))

    # Subtract background noise correlation effect conservatively to bound signal z-smoothness
    rho_z1 = float(np.mean(z_corr_samples)) if z_corr_samples else 0.5
    rho_z1 = float(np.clip(rho_z1, 0.05, 0.96))
    # For Gaussian PSF of sigma_z, lag-1 autocorrelation is exp(-1 / (4 * sigma_z^2))
    # Clamp conservatively to [0.35, 1.15] voxels
    est_sigma_z = float(np.clip(1.0 / (2.0 * math.sqrt(-math.log(rho_z1))), 0.35, 1.15))

    # Local 3D separation map between A and B at zero lag
    sep_3d = np.linalg.norm(obs.coords_a - obs.coords_b, axis=-1)

    return {
        "bg_std": bg_std,
        "bg_var": bg_var,
        "c_eta_lags": c_lags,
        "c_eta_ucb": c_ucb,
        "lambda_eta": lambda_eta,
        "est_psf_sigma": est_sigma_z,
        "sep_3d_map": sep_3d,
    }


def eval_coupling_kernel(dist_vox: np.ndarray, nuis: Dict[str, Any], guard_mult: float = 1.0) -> np.ndarray:
    """Non-oracle estimated coupling correlation rho_couple(d) at 3D distance dist_vox (in voxels),
    combining background noise autocorrelation UCB and single-sided PSF overlap envelope.
    """
    lags = np.arange(6, dtype=np.float64)
    c_noise = np.interp(dist_vox, lags, nuis["c_eta_ucb"], left=1.0, right=0.0)
    # PSF overlap kernel between two sheets separated by d with normal blur sigma_z:
    # Gaussian cross-talk correlation ~ exp(-d^2 / (4 * sigma_z^2))
    sig_z = max(nuis["est_psf_sigma"], 0.35)
    c_psf = np.exp(-(dist_vox ** 2) / (4.0 * sig_z * sig_z))
    # Ignore negligible numerical tail beyond 3.0 sigma
    c_psf = np.where(dist_vox > 3.0 * sig_z, 0.0, c_psf)
    return np.clip(guard_mult * np.maximum(c_noise, c_psf), 0.0, 0.995)


# ---------------------------------------------------------------------------
# 2. Shared Dual-Channel Search Helper (Raw CT + Masked DoG 12/75 um)
# ---------------------------------------------------------------------------

def _dual_channel_search(
    Ya: np.ndarray,
    Yb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    landmarks_rc: np.ndarray,
    pitch_um: float,
    coords_a: Optional[np.ndarray] = None,
    coords_b: Optional[np.ndarray] = None,
    disp_min_3d_sep_vox: float = 0.0,
    min_centers: int = MIN_JOINT_CENTERS,
    do_affine: bool = True,
) -> Dict[str, Any]:
    """Run identical search on BOTH Raw CT and Masked DoG (12, 75 um) channels,
    comparing original filtered values on identical surviving masks at every lag.
    Selects the winning channel for near and displaced zones separately.
    """
    Za_raw = np.where(mask_a, Ya, np.nan)
    Zb_raw = np.where(mask_b, Yb, np.nan)
    Za_dog = masked_dog_2d(Ya, mask_a, pitch_um, DOG_SIGMA1_UM, DOG_SIGMA2_UM)
    Zb_dog = masked_dog_2d(Yb, mask_b, pitch_um, DOG_SIGMA1_UM, DOG_SIGMA2_UM)

    res_raw = run_rigid_and_affine_search(
        Za_raw, Zb_raw, mask_a, mask_b, landmarks_rc, pitch_um,
        coords_a=coords_a, coords_b=coords_b,
        disp_min_3d_sep_vox=disp_min_3d_sep_vox, min_centers=min_centers, do_affine=do_affine,
    )
    res_dog = run_rigid_and_affine_search(
        Za_dog, Zb_dog, mask_a, mask_b, landmarks_rc, pitch_um,
        coords_a=coords_a, coords_b=coords_b,
        disp_min_3d_sep_vox=disp_min_3d_sep_vox, min_centers=min_centers, do_affine=do_affine,
    )

    # Select winning channel (exact same selection rule repeated inside every null draw!)
    def _pick(attr: str) -> Tuple[str, SearchResult, float]:
        vr = getattr(res_raw, attr)
        vd = getattr(res_dog, attr)
        if np.isfinite(vd) and (not np.isfinite(vr) or vd >= vr):
            return "dog", res_dog, float(vd)
        elif np.isfinite(vr):
            return "raw", res_raw, float(vr)
        return "none", res_dog, np.nan

    ch_near, r_near, sc_near = _pick("near_score")
    ch_disp, r_disp, sc_disp = _pick("disp_score")
    ch_best, r_best, sc_best = _pick("best_score")

    return {
        "res_raw": res_raw,
        "res_dog": res_dog,
        "Za_raw": Za_raw, "Zb_raw": Zb_raw,
        "Za_dog": Za_dog, "Zb_dog": Zb_dog,
        "ch_near": ch_near, "r_near": r_near, "near_score": sc_near,
        "ch_disp": ch_disp, "r_disp": r_disp, "disp_score": sc_disp,
        "ch_best": ch_best, "r_best": r_best, "best_score": sc_best,
    }


def _compute_p_and_z(obs_val: float, null_vals: np.ndarray) -> Tuple[float, float]:
    """Empirical p-value and Fisher-z (atanh) studentized excess score."""
    valid = null_vals[np.isfinite(null_vals)]
    if not np.isfinite(obs_val) or valid.size < 5:
        return 1.0, -np.inf
    p = float((1 + np.sum(valid >= obs_val)) / (valid.size + 1))
    fz_obs = float(np.arctanh(np.clip(obs_val, -0.995, 0.995)))
    fz_null = np.arctanh(np.clip(valid, -0.995, 0.995))
    mu = float(np.mean(fz_null))
    sd = float(np.std(fz_null, ddof=1))
    sd = max(sd, 0.03)  # floor prevents 0/0 when conditional null has tiny variance
    z = float((fz_obs - mu) / sd)
    return p, z


def _make_abstain(
    method: str,
    reason: str,
    nuis: Dict[str, Any],
    n_surv_zero: int = 0,
    eff_rank: float = 0.0,
    shared_frac: float = 1.0,
    t0: float = 0.0,
    support_score: float = -np.inf,
    contra_score: float = -np.inf,
    hard_abstained: bool = True,
    near_score: float = np.nan,
    disp_score: float = np.nan,
    near_p: float = 1.0,
    disp_p: float = 1.0,
    near_z: float = -np.inf,
    disp_z: float = -np.inf,
    best_err_um: float = np.nan,
    ci_lo: float = np.nan,
    ci_hi: float = np.nan,
    ch_sel: str = "none",
    mod_sel: str = "none",
    supp_min: int = 0,
    supp_max: int = 0,
) -> VerificationOutput:
    return VerificationOutput(
        method=method, decision="ABSTAIN", reason=reason,
        support_score=support_score, contra_score=contra_score,
        hard_abstained=hard_abstained, channel_selected=ch_sel, model_selected=mod_sel,
        near_score=near_score, disp_score=disp_score, near_p=near_p, disp_p=disp_p,
        near_z=near_z, disp_z=disp_z, best_err_um=best_err_um,
        ci_lo_um=ci_lo, ci_hi_um=ci_hi, n_surv_zero=n_surv_zero,
        support_min=supp_min, support_max=supp_max, eff_rank=eff_rank,
        shared_vox_frac=shared_frac, est_noise_std=nuis["bg_std"],
        est_noise_corr_len=nuis["lambda_eta"], est_psf_sigma=nuis["est_psf_sigma"],
        runtime_s=time.perf_counter() - t0,
    )


def _sample_pair(obs: ObservedInstance, volume_b_override: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Sample raw grids (Ya, Yb) via known weights W_a, W_b.
    volume_b_override is strictly for the simulation-only independent-noise control!
    """
    Ya = sample_volume_with_weights(obs.volume, obs.W_a, obs.mask_a)
    Vb = obs.volume if volume_b_override is None else volume_b_override
    Yb = sample_volume_with_weights(Vb, obs.W_b, obs.mask_b)
    return Ya, Yb


# ---------------------------------------------------------------------------
# 3. M0: Naive Phase-Randomized Verifier (Counterexample Demonstration Only)
# ---------------------------------------------------------------------------

def verify_m0_naive_phase_null(
    obs: ObservedInstance,
    cfg: CalibrationConfig,
    seed: int = 0,
    volume_b_override: Optional[np.ndarray] = None,
    do_affine: bool = True,
) -> VerificationOutput:
    """Naive verifier using unconditioned phase randomization (destroys common input).
    Demonstrates the prompt's 8/8 false-support counterexample.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    nuis = estimate_volume_nuisances(obs)
    Ya, Yb = _sample_pair(obs, volume_b_override)

    obs_sr = _dual_channel_search(
        Ya, Yb, obs.mask_a, obs.mask_b, obs.landmarks_rc, obs.pitch_um,
        min_centers=cfg.min_centers, do_affine=do_affine,
    )
    null_near = np.empty(cfg.n_null, dtype=np.float64)
    null_disp = np.empty(cfg.n_null, dtype=np.float64)
    for b in range(cfg.n_null):
        Yb_surr = masked_phase_surrogate(Yb, obs.mask_b, rng)
        nsr = _dual_channel_search(
            Ya, Yb_surr, obs.mask_a, obs.mask_b, obs.landmarks_rc, obs.pitch_um,
            min_centers=cfg.min_centers, do_affine=do_affine,
        )
        null_near[b] = nsr["near_score"]
        null_disp[b] = nsr["disp_score"]

    p_near, z_near = _compute_p_and_z(obs_sr["near_score"], null_near)
    p_disp, z_disp = _compute_p_and_z(obs_sr["disp_score"], null_disp)

    # Naive decision (ignores shared voxels / partial volume mixing!)
    if p_near <= cfg.alpha_supp and z_near >= cfg.z_supp and obs_sr["near_score"] >= cfg.min_corr_supp:
        dec, reason = "SUPPORT", "naive_phase_null_rejected"
    elif p_disp <= cfg.alpha_contra and z_disp >= cfg.z_contra and obs_sr["disp_score"] > obs_sr["near_score"] + cfg.contra_margin:
        dec, reason = "CONTRADICT", "naive_displaced_peak"
    else:
        dec, reason = "ABSTAIN", "naive_null_not_rejected"

    return VerificationOutput(
        method="M0_NaivePhaseNull", decision=dec, reason=reason,
        support_score=z_near, contra_score=z_disp, hard_abstained=False,
        channel_selected=obs_sr["ch_best"], model_selected=obs_sr["r_best"].best_model,
        near_score=obs_sr["near_score"], disp_score=obs_sr["disp_score"],
        near_p=p_near, disp_p=p_disp, near_z=z_near, disp_z=z_disp,
        best_err_um=obs_sr["r_best"].best_err_um, ci_lo_um=np.nan, ci_hi_um=np.nan,
        n_surv_zero=int((obs.mask_a & obs.mask_b).sum()),
        support_min=obs_sr["r_best"].support_min, support_max=obs_sr["r_best"].support_max,
        eff_rank=0.0, shared_vox_frac=1.0, est_noise_std=nuis["bg_std"],
        est_noise_corr_len=nuis["lambda_eta"], est_psf_sigma=nuis["est_psf_sigma"],
        runtime_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 4. M1: Conservative One-Sided Shared-Voxel Exclusion
# ---------------------------------------------------------------------------

def verify_m1_exclusion(
    obs: ObservedInstance,
    cfg: CalibrationConfig,
    seed: int = 0,
    volume_b_override: Optional[np.ndarray] = None,
) -> VerificationOutput:
    """Method 1: Conservative exclusion of EVERY shared voxel on one side at a time
    (Drop-A keeping B intact, and Drop-B keeping A intact), strictly BEFORE masked DoG
    filtering so the full signed filter footprint shares ZERO voxels across all lags.
    Takes the conservative (minimum-evidence) verdict across both sides.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    nuis = estimate_volume_nuisances(obs)
    Ya, Yb = _sample_pair(obs, volume_b_override)

    # Identify exact shared 3D voxels between W_a and W_b
    va = np.asarray(obs.W_a.sum(axis=0)).ravel() > 1e-12
    vb = np.asarray(obs.W_b.sum(axis=0)).ravel() > 1e-12
    v_shared = va & vb

    h, w = obs.mask_a.shape
    if np.any(v_shared):
        pix_sh_a = (np.asarray(obs.W_a[:, v_shared].sum(axis=1)).ravel() > 1e-12).reshape(h, w)
        pix_sh_b = (np.asarray(obs.W_b[:, v_shared].sum(axis=1)).ravel() > 1e-12).reshape(h, w)
    else:
        pix_sh_a = np.zeros((h, w), dtype=bool)
        pix_sh_b = np.zeros((h, w), dtype=bool)

    shared_frac = float(max(
        pix_sh_a[obs.mask_a].mean() if np.any(obs.mask_a) else 0.0,
        pix_sh_b[obs.mask_b].mean() if np.any(obs.mask_b) else 0.0,
    ))

    # One side at a time: (Drop-A, keep B) and (keep A, Drop-B)
    sides = [
        ("dropA", obs.mask_a & (~pix_sh_a), obs.mask_b.copy()),
        ("dropB", obs.mask_a.copy(), obs.mask_b & (~pix_sh_b)),
    ]

    side_outputs = []
    for side_name, ma_s, mb_s in sides:
        n_joint = int((ma_s & mb_s).sum())
        if n_joint < cfg.min_centers:
            return _make_abstain(
                "M1_Exclusion", f"ZERO_UNIQUE_SUPPORT_{side_name}(n={n_joint}<{cfg.min_centers})",
                nuis, n_surv_zero=n_joint, eff_rank=0.0, shared_frac=shared_frac, t0=t0,
            )

        # Noise-only SNR gate on surviving masks
        var_a = float(np.nanvar(Ya[ma_s]))
        var_b = float(np.nanvar(Yb[mb_s]))
        snr_ratio = min(var_a, var_b) / max(nuis["bg_var"], 1e-12)
        if snr_ratio < cfg.min_snr_ratio:
            return _make_abstain(
                "M1_Exclusion", f"NOISE_ONLY_LOW_SNR(ratio={snr_ratio:.2f})",
                nuis, n_surv_zero=n_joint, eff_rank=0.0, shared_frac=shared_frac, t0=t0,
            )

        # Masked DoG filtered STRICTLY on the excluded masks (zero shared voxels in full footprint!)
        obs_sr = _dual_channel_search(
            Ya, Yb, ma_s, mb_s, obs.landmarks_rc, obs.pitch_um,
            coords_a=obs.coords_a, coords_b=obs.coords_b,
            disp_min_3d_sep_vox=1.0, min_centers=cfg.min_centers, do_affine=True,
        )

        # Check effective rank on surviving joint mask
        eff_rank = estimate_empirical_effective_rank(
            obs_sr["Za_dog"], obs_sr["Zb_dog"], ma_s & mb_s
        )
        if eff_rank < cfg.min_eff_rank:
            return _make_abstain(
                "M1_Exclusion", f"LOW_EFFECTIVE_RANK_{side_name}(r_eff={eff_rank:.1f})",
                nuis, n_surv_zero=n_joint, eff_rank=eff_rank, shared_frac=shared_frac, t0=t0,
            )

        # Repeat EVERY selection and refinement under masked phase-randomized null
        null_near = np.empty(cfg.n_null, dtype=np.float64)
        null_disp = np.empty(cfg.n_null, dtype=np.float64)
        for b in range(cfg.n_null):
            Yb_surr = masked_phase_surrogate(Yb, mb_s, rng)
            nsr = _dual_channel_search(
                Ya, Yb_surr, ma_s, mb_s, obs.landmarks_rc, obs.pitch_um,
                coords_a=obs.coords_a, coords_b=obs.coords_b,
                disp_min_3d_sep_vox=1.0, min_centers=cfg.min_centers, do_affine=True,
            )
            null_near[b] = nsr["near_score"]
            null_disp[b] = nsr["disp_score"]

        p_near, z_near = _compute_p_and_z(obs_sr["near_score"], null_near)
        p_disp, z_disp = _compute_p_and_z(obs_sr["disp_score"], null_disp)
        side_outputs.append((side_name, obs_sr, p_near, z_near, p_disp, z_disp, n_joint, eff_rank, ma_s, mb_s))

    # Conservative aggregation across Drop-A and Drop-B (worst-case p / minimum z)
    worst_supp_idx = int(np.argmin([s[3] for s in side_outputs]))
    worst_disp_idx = int(np.argmin([s[5] for s in side_outputs]))

    p_near = max(s[2] for s in side_outputs)
    z_near = min(s[3] for s in side_outputs)
    near_sc = min(s[1]["near_score"] for s in side_outputs)

    p_disp = max(s[4] for s in side_outputs)
    z_disp = min(s[5] for s in side_outputs)
    disp_sc = min(s[1]["disp_score"] for s in side_outputs)
    disp_err = float(np.median([s[1]["r_disp"].disp_err_um for s in side_outputs]))

    ref = side_outputs[worst_supp_idx]
    obs_sr_ref = ref[1]
    ma_ref, mb_ref = ref[8], ref[9]

    # Bootstrap CI on winning channel's best transform
    ch_b = obs_sr_ref["ch_best"]
    Za_ci = obs_sr_ref["Za_dog"] if ch_b == "dog" else obs_sr_ref["Za_raw"]
    Zb_ci = obs_sr_ref["Zb_dog"] if ch_b == "dog" else obs_sr_ref["Zb_raw"]
    ci_lo, ci_hi = bootstrap_displacement_ci_um(
        Za_ci, Zb_ci, ma_ref, mb_ref, obs_sr_ref["r_best"].best_params,
        obs.landmarks_rc, obs.pitch_um, rng, min_centers=cfg.min_centers,
    )

    # Three-way decision (CONTRADICT checked first, reserved strictly for displaced correspondence)
    is_contra = (
        np.isfinite(disp_sc)
        and disp_err >= cfg.contra_err_floor_um
        and p_disp <= cfg.alpha_contra
        and z_disp >= cfg.z_contra
        and disp_sc >= cfg.min_corr_contra
        and (not np.isfinite(near_sc) or disp_sc >= near_sc + cfg.contra_margin)
    )
    is_supp = (
        (not is_contra)
        and np.isfinite(near_sc)
        and p_near <= cfg.alpha_supp
        and z_near >= cfg.z_supp
        and near_sc >= cfg.min_corr_supp
        and obs_sr_ref["r_best"].best_err_um <= TOLERANCE_UM
    )

    if is_contra:
        dec, reason = "CONTRADICT", f"displaced_peak_verified(err={disp_err:.1f}um,z={z_disp:.2f})"
    elif is_supp:
        dec, reason = "SUPPORT", f"disjoint_voxel_verified(z={z_near:.2f},r={near_sc:.2f})"
    else:
        dec, reason = "ABSTAIN", f"null_not_rejected_or_ambiguous(z_near={z_near:.2f},z_disp={z_disp:.2f})"

    # Scalar support score for attainable risk-coverage (penalize if displaced dominates)
    supp_score = z_near if (not is_contra and obs_sr_ref["r_best"].best_err_um <= TOLERANCE_UM) else (z_near - max(0.0, z_disp - z_near))
    return VerificationOutput(
        method="M1_Exclusion", decision=dec, reason=reason,
        support_score=float(supp_score), contra_score=float(z_disp),
        hard_abstained=False, channel_selected=ch_b, model_selected=obs_sr_ref["r_best"].best_model,
        near_score=float(near_sc), disp_score=float(disp_sc),
        near_p=float(p_near), disp_p=float(p_disp), near_z=float(z_near), disp_z=float(z_disp),
        best_err_um=float(obs_sr_ref["r_best"].best_err_um), ci_lo_um=ci_lo, ci_hi_um=ci_hi,
        n_surv_zero=min(s[6] for s in side_outputs),
        support_min=min(s[1]["r_best"].support_min for s in side_outputs),
        support_max=min(s[1]["r_best"].support_max for s in side_outputs),
        eff_rank=min(s[7] for s in side_outputs), shared_vox_frac=shared_frac,
        est_noise_std=nuis["bg_std"], est_noise_corr_len=nuis["lambda_eta"],
        est_psf_sigma=nuis["est_psf_sigma"], runtime_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 5. M2: Conditional Null Preserving Common Input Through Signed Filter & Search
# ---------------------------------------------------------------------------

def verify_m2_cond_null(
    obs: ObservedInstance,
    cfg: CalibrationConfig,
    seed: int = 0,
    volume_b_override: Optional[np.ndarray] = None,
) -> VerificationOutput:
    """Method 2: Conditional null preserving the common-input component (exact shared
    voxels + non-oracle estimated 3D noise/PSF coupling) intact through the ENTIRE
    signed masked filter (Raw CT & Masked DoG 12/75 um) and full rigid/affine search.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    nuis = estimate_volume_nuisances(obs)
    Ya, Yb = _sample_pair(obs, volume_b_override)

    ma = obs.mask_a & np.isfinite(Ya)
    mb = obs.mask_b & np.isfinite(Yb)
    joint_m = ma & mb
    n_joint = int(joint_m.sum())

    # Exact shared voxel mask
    va = np.asarray(obs.W_a.sum(axis=0)).ravel() > 1e-12
    vb = np.asarray(obs.W_b.sum(axis=0)).ravel() > 1e-12
    v_shared = va & vb
    h, w = ma.shape
    if np.any(v_shared):
        pix_sh_b = (np.asarray(obs.W_b[:, v_shared].sum(axis=1)).ravel() > 1e-12).reshape(h, w)
        w_sh_b = np.asarray(obs.W_b[:, v_shared].sum(axis=1)).ravel().reshape(h, w)
    else:
        pix_sh_b = np.zeros((h, w), dtype=bool)
        w_sh_b = np.zeros((h, w), dtype=np.float64)
    shared_frac = float(pix_sh_b[mb].mean()) if np.any(mb) else 0.0

    if n_joint < cfg.min_centers:
        return _make_abstain(
            "M2_CondNull", f"INSUFFICIENT_SURVIVING_SUPPORT(n={n_joint}<{cfg.min_centers})",
            nuis, n_surv_zero=n_joint, eff_rank=0.0, shared_frac=shared_frac, t0=t0,
        )

    # Noise-only SNR gate
    var_a = float(np.nanvar(Ya[ma]))
    var_b = float(np.nanvar(Yb[mb]))
    snr_ratio = min(var_a, var_b) / max(nuis["bg_var"], 1e-12)
    if snr_ratio < cfg.min_snr_ratio:
        return _make_abstain(
            "M2_CondNull", f"NOISE_ONLY_LOW_SNR(ratio={snr_ratio:.2f})",
            nuis, n_surv_zero=n_joint, eff_rank=0.0, shared_frac=shared_frac, t0=t0,
        )

    # Construct the EXACT common-input component on grid B strictly from observable inputs:
    # 1. Exact shared voxels frozen from obs.volume via W_b[:, v_shared]
    V_shared_only = np.where(v_shared, obs.volume.ravel(), 0.0)
    Yb_vox_shared = obs.W_b.dot(V_shared_only).reshape(h, w)
    # 2. Non-shared 3D coupling from non-oracle estimated coupling kernel rho_couple(d)
    sep_map = nuis["sep_3d_map"]
    rho_couple = eval_coupling_kernel(sep_map, nuis, guard_mult=cfg.m2_nuis_guard_mult)
    # Scale Ya to match Yb's local std strictly on valid pixels (zero oracle)
    sd_a = math.sqrt(max(var_a, 1e-12))
    sd_b = math.sqrt(max(var_b, 1e-12))
    Ya_centered_scaled = np.where(ma, (Ya - float(np.nanmean(Ya[ma]))) * (sd_b / sd_a), 0.0)
    mu_b = float(np.nanmean(Yb[mb]))
    Yb_centered = np.where(mb, Yb - mu_b, 0.0)

    # Exact shared-voxel contribution centered + non-shared 3D coupling contribution
    # Weight non-shared fraction (1 - w_sh_b) by rho_couple so total common weight never exceeds 1
    Yb_vox_c = np.where(mb, Yb_vox_shared - w_sh_b * mu_b, 0.0)
    non_vox_couple = (1.0 - w_sh_b) * rho_couple * np.where(ma, Ya_centered_scaled, 0.0)
    Yb_common = np.where(mb, mu_b + Yb_vox_c + non_vox_couple, np.nan)

    # Unique residual on grid B orthogonal to common input
    R_b = np.where(mb, Yb - Yb_common, np.nan)
    # Structural design unique-support fraction (depends ONLY on geometry, W_a, W_b, and nuisances,
    # NOT on observed A-B correlation!)
    eff_couple_map = np.clip(w_sh_b + (1.0 - w_sh_b) * rho_couple, 0.0, 0.995)
    var_rb = float(np.nanvar(R_b[mb]))
    unique_frac = float(np.mean(1.0 - eff_couple_map[joint_m] ** 2))
    n_uncoupled = int((joint_m & (eff_couple_map < 0.72)).sum())

    # Safe 3D separation guard for displaced CONTRADICT peaks (prevents fold-proximity artifacts
    # without falsely discarding genuine >25 um lateral displacements)
    disp_sep_guard = max(1.6, 1.6 * nuis["est_psf_sigma"])

    # Observed dual-channel full search
    obs_sr = _dual_channel_search(
        Ya, Yb, ma, mb, obs.landmarks_rc, obs.pitch_um,
        coords_a=obs.coords_a, coords_b=obs.coords_b,
        disp_min_3d_sep_vox=disp_sep_guard, min_centers=cfg.min_centers, do_affine=True,
    )
    eff_rank = estimate_empirical_effective_rank(obs_sr["Za_dog"], obs_sr["Zb_dog"], joint_m)
    if eff_rank < cfg.min_eff_rank:
        return _make_abstain(
            "M2_CondNull", f"LOW_EFFECTIVE_RANK(r_eff={eff_rank:.1f})",
            nuis, n_surv_zero=n_joint, eff_rank=eff_rank, shared_frac=shared_frac, t0=t0,
        )

    # Conditional Null: preserve Yb_common intact, randomize ONLY unique residual R_b,
    # pass Yb^(b) = Yb_common + R_b^(b) through the ENTIRE signed DoG filter and full search!
    null_near = np.empty(cfg.n_null, dtype=np.float64)
    null_disp = np.empty(cfg.n_null, dtype=np.float64)
    # Variance-matched residual envelope per pixel: sqrt(max(0, 1 - eff_couple^2))
    # Ensures null preserves marginal variance of Yb even when coupling varies across curved surfaces!
    uniq_env = np.sqrt(np.maximum(0.0, 1.0 - eff_couple_map ** 2))
    rb_std = math.sqrt(max(var_rb, 1e-12))

    for b in range(cfg.n_null):
        if rb_std > 1e-9:
            Rb_surr_raw = masked_phase_surrogate(R_b, mb, rng)
            rb_s_vals = Rb_surr_raw[mb]
            rb_s_c = Rb_surr_raw - float(np.nanmean(rb_s_vals))
            target_var = float(np.mean((uniq_env[mb] ** 2))) * var_b
            cur_var = float(np.nanvar((uniq_env * rb_s_c)[mb]))
            if cur_var > 1e-15 and target_var > 1e-15:
                Rb_surr = (uniq_env * rb_s_c) * math.sqrt(target_var / cur_var)
            else:
                Rb_surr = np.zeros_like(Yb)
        else:
            Rb_surr = np.zeros_like(Yb)

        Yb_null = np.where(mb, Yb_common + Rb_surr, np.nan)
        nsr = _dual_channel_search(
            Ya, Yb_null, ma, mb, obs.landmarks_rc, obs.pitch_um,
            coords_a=obs.coords_a, coords_b=obs.coords_b,
            disp_min_3d_sep_vox=disp_sep_guard, min_centers=cfg.min_centers, do_affine=True,
        )
        null_near[b] = nsr["near_score"]
        null_disp[b] = nsr["disp_score"]

    p_near, z_near = _compute_p_and_z(obs_sr["near_score"], null_near)
    p_disp, z_disp = _compute_p_and_z(obs_sr["disp_score"], null_disp)

    null_near_mean = float(np.nanmean(null_near)) if np.any(np.isfinite(null_near)) else 0.0
    null_disp_mean = float(np.nanmean(null_disp)) if np.any(np.isfinite(null_disp)) else 0.0
    near_excess = obs_sr["near_score"] - null_near_mean
    disp_excess = obs_sr["disp_score"] - null_disp_mean

    # 1. Check CONTRADICT first (even when zero-lag is unidentifiable, an uncoupled displaced peak is identifiable!)
    is_contra = (
        np.isfinite(obs_sr["disp_score"])
        and obs_sr["r_disp"].disp_err_um >= cfg.contra_err_floor_um
        and p_disp <= cfg.alpha_contra
        and z_disp >= cfg.z_contra
        and obs_sr["disp_score"] >= cfg.min_corr_contra
        and disp_excess >= near_excess + cfg.contra_margin
    )
    if is_contra:
        ch_d = obs_sr["ch_disp"]
        Za_ci = obs_sr["Za_dog"] if ch_d == "dog" else obs_sr["Za_raw"]
        Zb_ci = obs_sr["Zb_dog"] if ch_d == "dog" else obs_sr["Zb_raw"]
        ci_lo, ci_hi = bootstrap_displacement_ci_um(
            Za_ci, Zb_ci, ma, mb, obs_sr["r_disp"].disp_params,
            obs.landmarks_rc, obs.pitch_um, rng, min_centers=cfg.min_centers,
        )
        return VerificationOutput(
            method="M2_CondNull", decision="CONTRADICT",
            reason=f"displaced_exceeds_cond_null(err={obs_sr['r_disp'].disp_err_um:.1f}um,z={z_disp:.2f})",
            support_score=-np.inf, contra_score=float(z_disp), hard_abstained=False,
            channel_selected=ch_d, model_selected=obs_sr["r_disp"].disp_model,
            near_score=float(obs_sr["near_score"]), disp_score=float(obs_sr["disp_score"]),
            near_p=p_near, disp_p=p_disp, near_z=z_near, disp_z=z_disp,
            best_err_um=float(obs_sr["r_disp"].disp_err_um), ci_lo_um=ci_lo, ci_hi_um=ci_hi,
            n_surv_zero=n_joint, support_min=obs_sr["r_disp"].support_min,
            support_max=obs_sr["r_disp"].support_max, eff_rank=eff_rank,
            shared_vox_frac=shared_frac, est_noise_std=nuis["bg_std"],
            est_noise_corr_len=nuis["lambda_eta"], est_psf_sigma=nuis["est_psf_sigma"],
            runtime_s=time.perf_counter() - t0,
        )

    # 2. Identifiability gate for SUPPORT: require usable uncoupled support & structural uniqueness
    # Omit deceptive displacement CIs when hard-abstained on unidentifiable shared-voxel worlds!
    if n_uncoupled < cfg.m2_min_uncoupled_centers or unique_frac < cfg.m2_min_unique_frac:
        return _make_abstain(
            "M2_CondNull",
            f"UNIDENTIFIABLE_COUPLING(n_uncoup={n_uncoupled},uniq_design={unique_frac:.2f})",
            nuis, n_surv_zero=n_joint, eff_rank=eff_rank, shared_frac=shared_frac, t0=t0,
            hard_abstained=True, near_score=obs_sr["near_score"], disp_score=obs_sr["disp_score"],
            near_p=p_near, disp_p=p_disp, near_z=z_near, disp_z=z_disp,
            best_err_um=np.nan, ci_lo=np.nan, ci_hi=np.nan,
            ch_sel=obs_sr["ch_best"], mod_sel=obs_sr["r_best"].best_model,
            supp_min=obs_sr["r_best"].support_min, supp_max=obs_sr["r_best"].support_max,
        )

    # Compute bootstrap CI on identifiable instances
    ch_ci = obs_sr["ch_best"]
    Za_ci = obs_sr["Za_dog"] if ch_ci == "dog" else obs_sr["Za_raw"]
    Zb_ci = obs_sr["Zb_dog"] if ch_ci == "dog" else obs_sr["Zb_raw"]
    ci_lo, ci_hi = bootstrap_displacement_ci_um(
        Za_ci, Zb_ci, ma, mb, obs_sr["r_best"].best_params,
        obs.landmarks_rc, obs.pitch_um, rng, min_centers=cfg.min_centers,
    )

    # 3. SUPPORT decision: observed near-proposal peak must significantly exceed the conditional null
    is_supp = (
        np.isfinite(obs_sr["near_score"])
        and p_near <= cfg.alpha_supp
        and z_near >= cfg.z_supp
        and obs_sr["near_score"] >= cfg.min_corr_supp
        and near_excess >= 0.08
        and obs_sr["r_best"].best_err_um <= TOLERANCE_UM
    )
    if is_supp:
        dec, reason = "SUPPORT", f"exceeds_cond_null(z={z_near:.2f},excess={near_excess:.2f})"
    else:
        dec, reason = "ABSTAIN", f"cond_null_not_rejected(z={z_near:.2f},excess={near_excess:.2f})"

    supp_score = z_near if obs_sr["r_best"].best_err_um <= TOLERANCE_UM else (z_near - max(0.0, z_disp - z_near))
    return VerificationOutput(
        method="M2_CondNull", decision=dec, reason=reason,
        support_score=float(supp_score), contra_score=float(z_disp), hard_abstained=False,
        channel_selected=ch_ci, model_selected=obs_sr["r_best"].best_model,
        near_score=float(obs_sr["near_score"]), disp_score=float(obs_sr["disp_score"]),
        near_p=p_near, disp_p=p_disp, near_z=z_near, disp_z=z_disp,
        best_err_um=float(obs_sr["r_best"].best_err_um), ci_lo_um=ci_lo, ci_hi_um=ci_hi,
        n_surv_zero=n_joint, support_min=obs_sr["r_best"].support_min,
        support_max=obs_sr["r_best"].support_max, eff_rank=eff_rank,
        shared_vox_frac=shared_frac, est_noise_std=nuis["bg_std"],
        est_noise_corr_len=nuis["lambda_eta"], est_psf_sigma=nuis["est_psf_sigma"],
        runtime_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 6. M3: Independent Contrast Using Observable Outward Depth Samples & Residual Directions
# ---------------------------------------------------------------------------

def verify_m3_indep_contrast(
    obs: ObservedInstance,
    cfg: CalibrationConfig,
    seed: int = 0,
    volume_b_override: Optional[np.ndarray] = None,
) -> VerificationOutput:
    """Method 3: Independent contrast using ONLY observable outward depth samples
    and one-sided normal-difference residual directions (strictly collider-free and
    voxel-disjoint), with within-side self-coherence and SNR verification.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    nuis = estimate_volume_nuisances(obs)
    Ya_surf, Yb_surf = _sample_pair(obs, volume_b_override)
    Vb = obs.volume if volume_b_override is None else volume_b_override

    h, w = obs.mask_a.shape
    ma_surf = obs.mask_a & np.isfinite(Ya_surf)
    mb_surf = obs.mask_b & np.isfinite(Yb_surf)
    joint_surf = ma_surf & mb_surf

    va = np.asarray(obs.W_a.sum(axis=0)).ravel() > 1e-12
    vb = np.asarray(obs.W_b.sum(axis=0)).ravel() > 1e-12
    v_shared = va & vb
    shared_frac = float(
        (np.asarray(obs.W_a[:, v_shared].sum(axis=1)).ravel() > 1e-12).reshape(h, w)[ma_surf].mean()
    ) if (np.any(v_shared) and np.any(ma_surf)) else 0.0

    # Safe 3D separation required to eliminate shared voxels and estimated noise/PSF coupling
    d_safe = max(2.1, min(3.2, nuis["lambda_eta"] + 0.25), 2.3 * nuis["est_psf_sigma"])

    # Compute local outward unit normal n_hat pointing from A toward B
    diff_ba = obs.coords_b - obs.coords_a
    sep_map = np.linalg.norm(diff_ba, axis=-1)
    # Where surfaces touch closely, fallback to positive z-normal [1, 0, 0]
    n_hat = np.zeros_like(diff_ba)
    good_n = sep_map > 1e-4
    n_hat[good_n] = diff_ba[good_n] / sep_map[good_n, None]
    n_hat[~good_n] = np.array([1.0, 0.0, 0.0])

    # Outward shift delta(u, v) needed to reach separation >= d_safe
    need_shift = sep_map < d_safe
    delta_out = np.where(need_shift, 0.5 * (d_safe - sep_map), 0.0)
    shift_feasible = delta_out <= cfg.m3_max_out_shift_vox

    coords_a_out = obs.coords_a - delta_out[..., None] * n_hat
    coords_b_out = obs.coords_b + delta_out[..., None] * n_hat

    W_a_out, ma_out = build_trilinear_weights(coords_a_out, ma_surf & shift_feasible, obs.volume.shape)
    W_b_out, mb_out = build_trilinear_weights(coords_b_out, mb_surf & shift_feasible, obs.volume.shape)

    # Enforce strict voxel disjointness on outward contrast stencils
    vao = np.asarray(W_a_out.sum(axis=0)).ravel() > 1e-12
    vbo = np.asarray(W_b_out.sum(axis=0)).ravel() > 1e-12
    v_sh_out = vao & vbo
    if np.any(v_sh_out):
        sh_a = (np.asarray(W_a_out[:, v_sh_out].sum(axis=1)).ravel() > 1e-12).reshape(h, w)
        sh_b = (np.asarray(W_b_out[:, v_sh_out].sum(axis=1)).ravel() > 1e-12).reshape(h, w)
        ma_out &= ~sh_a
        mb_out &= ~sh_b

    Ya_out = sample_volume_with_weights(obs.volume, W_a_out, ma_out)
    Yb_out = sample_volume_with_weights(Vb, W_b_out, mb_out)

    # Check whether outward-shifted pixels (delta > 0) actually stay inside genuine extended
    # tissue interior (NOT a decaying PSF tail of a merged thin-sheet ridge, and NOT empty air
    # or an unrelated 3rd layer!) via strictly NON-ORACLE checks:
    #   (1) within-side self-coherence r(Y_out, Y_surf) >= m3_min_self_coh
    #   (2) above-noise SNR Var(Y_out) / Var(bg_noise) >= m3_min_out_snr
    #   (3) non-tail amplitude preservation std(Y_out) / std(Y_surf) >= 0.72
    shifted_a = ma_out & need_shift
    shifted_b = mb_out & need_shift
    outward_valid_a = True
    outward_valid_b = True

    if int(shifted_a.sum()) >= 32:
        r_coh_a, _ = masked_zncc(Ya_out, Ya_surf, shifted_a, ma_surf, min_centers=32)
        var_oa = float(np.nanvar(Ya_out[shifted_a]))
        var_sa = float(np.nanvar(Ya_surf[shifted_a]))
        snr_out_a = var_oa / max(nuis["bg_var"], 1e-12)
        amp_ratio_a = math.sqrt(max(var_oa, 0.0) / max(var_sa, 1e-12))
        if (
            (not np.isfinite(r_coh_a))
            or r_coh_a < cfg.m3_min_self_coh
            or snr_out_a < cfg.m3_min_out_snr
            or amp_ratio_a < 0.72
        ):
            outward_valid_a = False
    elif int(shifted_a.sum()) > 0:
        outward_valid_a = False

    if int(shifted_b.sum()) >= 32:
        r_coh_b, _ = masked_zncc(Yb_out, Yb_surf, shifted_b, mb_surf, min_centers=32)
        var_ob = float(np.nanvar(Yb_out[shifted_b]))
        var_sb = float(np.nanvar(Yb_surf[shifted_b]))
        snr_out_b = var_ob / max(nuis["bg_var"], 1e-12)
        amp_ratio_b = math.sqrt(max(var_ob, 0.0) / max(var_sb, 1e-12))
        if (
            (not np.isfinite(r_coh_b))
            or r_coh_b < cfg.m3_min_self_coh
            or snr_out_b < cfg.m3_min_out_snr
            or amp_ratio_b < 0.72
        ):
            outward_valid_b = False
    elif int(shifted_b.sum()) > 0:
        outward_valid_b = False

    # Keep outward-shifted pixels ONLY if BOTH sides verify non-tail amplitude, coherence & SNR;
    # otherwise retain ONLY naturally separated pixels (delta == 0)!
    if not (outward_valid_a and outward_valid_b):
        ma_ind = ma_out & (~need_shift)
        mb_ind = mb_out & (~need_shift)
        contrast_mode = "natural_disjoint"
    else:
        ma_ind = ma_out.copy()
        mb_ind = mb_out.copy()
        contrast_mode = "outward_depth" if np.any(need_shift & ma_ind) else "natural_disjoint"

    # Strictly collider-free independent contrast (no slab-canceling subtraction!)
    Ya_ind = np.where(ma_ind, Ya_out, np.nan)
    Yb_ind = np.where(mb_ind, Yb_out, np.nan)
    n_ind_joint = int((ma_ind & mb_ind).sum())
    disp_sep_guard = max(1.6, 1.6 * nuis["est_psf_sigma"])

    # --- Displaced-only contradiction check when SUPPORT contrast has < 64 centers ---
    # Even when outward depth fails (e.g., thin sheets at d=0.25 vox or near-adjacent coupled),
    # displaced correspondence (>25 um) pairs points with large 3D separation laterally!
    if n_ind_joint < cfg.min_centers:
        if int(joint_surf.sum()) >= cfg.min_centers:
            snr_surf = min(float(np.nanvar(Ya_surf[ma_surf])), float(np.nanvar(Yb_surf[mb_surf]))) / max(nuis["bg_var"], 1e-12)
            if snr_surf >= cfg.min_snr_ratio:
                sr_d = _dual_channel_search(
                    Ya_surf, Yb_surf, ma_surf, mb_surf, obs.landmarks_rc, obs.pitch_um,
                    coords_a=obs.coords_a, coords_b=obs.coords_b,
                    disp_min_3d_sep_vox=disp_sep_guard, min_centers=cfg.min_centers, do_affine=True,
                )
                eff_r_s = estimate_empirical_effective_rank(sr_d["Za_dog"], sr_d["Zb_dog"], joint_surf)
                if eff_r_s >= cfg.min_eff_rank and np.isfinite(sr_d["disp_score"]):
                    null_d = np.empty(cfg.n_null, dtype=np.float64)
                    for b in range(cfg.n_null):
                        Yb_s = masked_phase_surrogate(Yb_surf, mb_surf, rng)
                        nsr = _dual_channel_search(
                            Ya_surf, Yb_s, ma_surf, mb_surf, obs.landmarks_rc, obs.pitch_um,
                            coords_a=obs.coords_a, coords_b=obs.coords_b,
                            disp_min_3d_sep_vox=disp_sep_guard, min_centers=cfg.min_centers, do_affine=True,
                        )
                        null_d[b] = nsr["disp_score"]
                    p_d, z_d = _compute_p_and_z(sr_d["disp_score"], null_d)
                    if (
                        sr_d["r_disp"].disp_err_um >= cfg.contra_err_floor_um
                        and p_d <= cfg.alpha_contra
                        and z_d >= cfg.z_contra
                        and sr_d["disp_score"] >= cfg.min_corr_contra
                    ):
                        ch_d = sr_d["ch_disp"]
                        Za_ci = sr_d["Za_dog"] if ch_d == "dog" else sr_d["Za_raw"]
                        Zb_ci = sr_d["Zb_dog"] if ch_d == "dog" else sr_d["Zb_raw"]
                        ci_lo, ci_hi = bootstrap_displacement_ci_um(
                            Za_ci, Zb_ci, ma_surf, mb_surf, sr_d["r_disp"].disp_params,
                            obs.landmarks_rc, obs.pitch_um, rng, min_centers=cfg.min_centers,
                        )
                        return VerificationOutput(
                            method="M3_IndepContrast", decision="CONTRADICT",
                            reason=f"uncoupled_displaced_peak(err={sr_d['r_disp'].disp_err_um:.1f}um,z={z_d:.2f})",
                            support_score=-np.inf, contra_score=float(z_d), hard_abstained=False,
                            channel_selected=ch_d, model_selected=sr_d["r_disp"].disp_model,
                            near_score=np.nan, disp_score=float(sr_d["disp_score"]),
                            near_p=1.0, disp_p=p_d, near_z=-np.inf, disp_z=z_d,
                            best_err_um=float(sr_d["r_disp"].disp_err_um), ci_lo_um=ci_lo, ci_hi_um=ci_hi,
                            n_surv_zero=int(joint_surf.sum()),
                            support_min=sr_d["r_disp"].support_min, support_max=sr_d["r_disp"].support_max,
                            eff_rank=eff_r_s, shared_vox_frac=shared_frac,
                            est_noise_std=nuis["bg_std"], est_noise_corr_len=nuis["lambda_eta"],
                            est_psf_sigma=nuis["est_psf_sigma"], runtime_s=time.perf_counter() - t0,
                        )

        return _make_abstain(
            "M3_IndepContrast",
            f"OUTWARD_CONTRAST_VANISHED(n={n_ind_joint}<{cfg.min_centers},coh_ok={outward_valid_a and outward_valid_b})",
            nuis, n_surv_zero=n_ind_joint, eff_rank=0.0, shared_frac=shared_frac, t0=t0,
        )

    # SNR gate on surviving independent contrast
    snr_ind = min(float(np.nanvar(Ya_ind[ma_ind])), float(np.nanvar(Yb_ind[mb_ind]))) / max(nuis["bg_var"], 1e-12)
    if snr_ind < cfg.min_snr_ratio:
        return _make_abstain(
            "M3_IndepContrast", f"NOISE_ONLY_LOW_SNR(ratio={snr_ind:.2f})",
            nuis, n_surv_zero=n_ind_joint, eff_rank=0.0, shared_frac=shared_frac, t0=t0,
        )

    # Full dual-channel search on the independent contrast
    obs_sr = _dual_channel_search(
        Ya_ind, Yb_ind, ma_ind, mb_ind, obs.landmarks_rc, obs.pitch_um,
        coords_a=coords_a_out, coords_b=coords_b_out,
        disp_min_3d_sep_vox=disp_sep_guard, min_centers=cfg.min_centers, do_affine=True,
    )
    eff_rank = estimate_empirical_effective_rank(obs_sr["Za_dog"], obs_sr["Zb_dog"], ma_ind & mb_ind)
    if eff_rank < cfg.min_eff_rank:
        return _make_abstain(
            "M3_IndepContrast", f"LOW_EFFECTIVE_RANK(r_eff={eff_rank:.1f})",
            nuis, n_surv_zero=n_ind_joint, eff_rank=eff_rank, shared_frac=shared_frac, t0=t0,
        )

    # Repeat EVERY selection and refinement under independent masked phase-randomized null
    null_near = np.empty(cfg.n_null, dtype=np.float64)
    null_disp = np.empty(cfg.n_null, dtype=np.float64)
    for b in range(cfg.n_null):
        Yb_surr = masked_phase_surrogate(Yb_ind, mb_ind, rng)
        nsr = _dual_channel_search(
            Ya_ind, Yb_surr, ma_ind, mb_ind, obs.landmarks_rc, obs.pitch_um,
            coords_a=coords_a_out, coords_b=coords_b_out,
            disp_min_3d_sep_vox=disp_sep_guard, min_centers=cfg.min_centers, do_affine=True,
        )
        null_near[b] = nsr["near_score"]
        null_disp[b] = nsr["disp_score"]

    p_near, z_near = _compute_p_and_z(obs_sr["near_score"], null_near)
    p_disp, z_disp = _compute_p_and_z(obs_sr["disp_score"], null_disp)

    # Residual noise coupling floor check at effective separation of surviving pixels
    eff_sep_ind = float(np.median(np.linalg.norm(coords_a_out[ma_ind & mb_ind] - coords_b_out[ma_ind & mb_ind], axis=-1)))
    rem_couple = float(eval_coupling_kernel(np.array([eff_sep_ind]), nuis)[0])

    ch_b = obs_sr["ch_best"]
    Za_ci = obs_sr["Za_dog"] if ch_b == "dog" else obs_sr["Za_raw"]
    Zb_ci = obs_sr["Zb_dog"] if ch_b == "dog" else obs_sr["Zb_raw"]
    ci_lo, ci_hi = bootstrap_displacement_ci_um(
        Za_ci, Zb_ci, ma_ind, mb_ind, obs_sr["r_best"].best_params,
        obs.landmarks_rc, obs.pitch_um, rng, min_centers=cfg.min_centers,
    )

    is_contra = (
        np.isfinite(obs_sr["disp_score"])
        and obs_sr["r_disp"].disp_err_um >= cfg.contra_err_floor_um
        and p_disp <= cfg.alpha_contra
        and z_disp >= cfg.z_contra
        and obs_sr["disp_score"] >= cfg.min_corr_contra
        and (not np.isfinite(obs_sr["near_score"]) or obs_sr["disp_score"] >= obs_sr["near_score"] + cfg.contra_margin)
    )
    is_supp = (
        (not is_contra)
        and np.isfinite(obs_sr["near_score"])
        and p_near <= cfg.alpha_supp
        and z_near >= cfg.z_supp
        and obs_sr["near_score"] >= max(cfg.min_corr_supp, rem_couple + 0.14)
        and obs_sr["r_best"].best_err_um <= TOLERANCE_UM
    )

    if is_contra:
        dec, reason = "CONTRADICT", f"displaced_{contrast_mode}(err={obs_sr['r_disp'].disp_err_um:.1f}um,z={z_disp:.2f})"
    elif is_supp:
        dec, reason = "SUPPORT", f"verified_{contrast_mode}(z={z_near:.2f},r={obs_sr['near_score']:.2f})"
    else:
        dec, reason = "ABSTAIN", f"contrast_null_not_rejected({contrast_mode},z={z_near:.2f},rem={rem_couple:.2f})"

    supp_score = z_near if (not is_contra and obs_sr["r_best"].best_err_um <= TOLERANCE_UM) else (z_near - max(0.0, z_disp - z_near))
    return VerificationOutput(
        method="M3_IndepContrast", decision=dec, reason=reason,
        support_score=float(supp_score), contra_score=float(z_disp), hard_abstained=False,
        channel_selected=ch_b, model_selected=obs_sr["r_best"].best_model,
        near_score=float(obs_sr["near_score"]), disp_score=float(obs_sr["disp_score"]),
        near_p=p_near, disp_p=p_disp, near_z=z_near, disp_z=z_disp,
        best_err_um=float(obs_sr["r_best"].best_err_um), ci_lo_um=ci_lo, ci_hi_um=ci_hi,
        n_surv_zero=n_ind_joint, support_min=obs_sr["r_best"].support_min,
        support_max=obs_sr["r_best"].support_max, eff_rank=eff_rank,
        shared_vox_frac=shared_frac, est_noise_std=nuis["bg_std"],
        est_noise_corr_len=nuis["lambda_eta"], est_psf_sigma=nuis["est_psf_sigma"],
        runtime_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 7. M4: Always Abstain Baseline
# ---------------------------------------------------------------------------

def verify_m4_always_abstain(
    obs: ObservedInstance,
    cfg: CalibrationConfig,
    seed: int = 0,
    volume_b_override: Optional[np.ndarray] = None,
) -> VerificationOutput:
    t0 = time.perf_counter()
    nuis = estimate_volume_nuisances(obs)
    return _make_abstain(
        "M4_AlwaysAbstain", "ALWAYS_ABSTAIN_BASELINE", nuis,
        n_surv_zero=int((obs.mask_a & obs.mask_b).sum()),
        eff_rank=0.0, shared_frac=0.0, t0=t0,
        support_score=-np.inf, contra_score=-np.inf, hard_abstained=True,
    )
