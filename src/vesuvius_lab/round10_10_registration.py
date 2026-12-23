"""Round 10.10 — Physical-Anchor Total-Map Consistency, Proposal-Crossed Regression,
Real-CT Surrounded-Sheet Context Feasibility & Synthetic Switched-Center Controls (`0.00 CU`).

Leaves all historical modules (`round10_1_*`..`round10_9_*`, `Return/`, `external/villa/`)
strictly untouched and implements:
1. `exp1010_m3_physical_anchor_shadow`: new development arm separating proposal `P`, physical
   3D-normal pairing `G`, and total fitted affine map `F(u) = P(u) + d(u) = A_F u + t_F`:
   - Evaluates exact inverse `F^{-1}(G(u)) = A_F^{-1}(G(u) - t_F)` on matched original eligible
     IDs (`strict_majority_ok` + `>= 64` required), comparing `L_B(G(u))` directly against
     `L_A(F^{-1}(G(u)))` and testing against a static common field plus correlated noise;
   - Explicit outcomes for degenerate/non-invertible `A_F`, unchecked/insufficient support,
     and weak/noise-only physical difference (keeping true zero physical shift closed);
   - Envelopes worst-case nonrigid original-ID median bounds across EVERY admissible width in
     `adm_idx`, withholding decisions whenever any admissible alternative fails or is unexcluded;
   - Granular ray-continuity sub-filter telemetry (`trough`, `var_or_sdr`, `step_corr`) and
     side-by-side proposal vs physical-normal Station-1 joint counts.
2. Full proposal-crossed flat (`7` materials x `15+` signed offsets x `2` directions x `8` worlds)
   and curved (`Block C` + gentler `±3.5/±7.0 um` pinch series + curved common80-var x proposal)
   regression battery with fixed `volume_sha256` assertions and identical rows across all primary
   and veto arms.
3. Slab `M2` raw-column cross-fold leakage reproduction probe (`128/128` folds) documenting why
   slab `M1`/`M2` remain excluded from any primary validation screen.
4. Real-CT paired proposal-vs-normal 12-plane depth availability diagnostics, mutually exclusive
   original-ID loss accounting, and physical-start deduplicated `16^3` air-block autocovariance
   lag decomposition (`|var_frac - (1/16 + (2/256) sum (16-k) rho_k)| < 1e-12`).
5. Exposed synthetic surrounded-sheet context controls (`7` wide-sheet regimes across `8` parents,
   including `identical_flanks_switched_center_*`, `fold_kink_in_embargo_gap`, and exact `0`-overlap
   raw 3D voxel-ID assertions across proposal, verification, and target sets).
6. Revised counterbalanced paper-only `24 x 8 x 2 = 384` validation design (`1070000` unspent)
   with exact `0.0` 1-way & 2-way `texture_family` marginal balance, resolved Cell 0, and `0/24`
   zero-parent-failure engineering stop.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import dataclasses
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from vesuvius_lab.round10_1_b1_b2 import (
    SYNTH_TRUTH_TOL_UM,
    compute_mask_normalized_dog_2d,
)
from vesuvius_lab.round10_5_registration import (
    _fast_bilinear_sample_single,
    _peak_rss_mb,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_6_registration import (
    EXP_NS_TOY_COUNTEREXAMPLE,
    _resample_continuous_parent_to_pitch,
    materialize_continuous_parent_source,
    materialize_immutable_3d_scene,
    observe_immutable_scene,
    spawn_role_rngs as spawn_role_rngs_10_6,
)
from vesuvius_lab.round10_7_registration import (
    _generate_correlated_3d_noise,
    _local_window_corr_2d,
    _local_window_stats_2d,
    _precompute_vectorized_shifts,
    hash_array_sha256,
    sanitize_json_strict,
)
from vesuvius_lab.round10_8_registration import (
    FROZEN_N_NULL_10_8,
    PROFILE_W_GRID_10_8,
    RESERVED_UNSPENT_VALIDATION_ROOT,
    _bilinear_sample_station_on_a,
    _combine_multi_station_footprints,
    _compute_common_coord_dual_channel_fit_and_ci_v108,
    _compute_phase_marginal_gate_99,
    _estimate_defensible_3d_nuisances_v108,
    _evaluate_m3_profile_inner_on_demixed,
    _reverse_scene_same_acquisition,
    combine_m3_with_m2_veto_v108,
    compute_direct_and_halo_outward_signs,
    compute_halo_dog_weight_fraction,
    evaluate_m2_cond_null_v108,
    freeze_original_observable_landmarks,
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)
from vesuvius_lab.round10_9_registration import (
    EXP_NS_10_9_CONTINUOUS_PARENTS,
    FROZEN_N_NULL_10_9,
    FROZEN_ROUND10_9_CONFIG,
    _attach_universal_exit_contract,
    _bilinear_map_array_at_rc_b,
    _bilinear_sample_station_at_rc_b,
    _check_static_common_layer_odd_consistency,
    _exact_dog_grad_noise_factor,
    _joint_multistation_pair_cov,
    _keys_cubic_kernel,
    _stencil_avg_logistic_p,
    check_two_axis_info_and_competing_modes,
    compute_common_normal_dual_endpoint_nu,
    compute_nonrigid_original_median_bounds,
    compute_physical_normal_dst_rc,
    evaluate_exp109b_repaired_geom_shadow,
    extract_slab_cube_repaired,
    make_c0_always_abstain_record,
    run_cosci_m2_challenger_shadow,
    strict_majority_ok,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

ADA_10_9_AUDIT_MANIFEST_JSON = REPO_ROOT / "reports/round10_9_ada_review/audit_manifest.json"
ADA_10_9_REVIEW_MD = REPO_ROOT / "reports/round10_9_ada_review/ADA_ROUND10_9_REVIEW.md"
R10_9_MANIFEST_JSON = REPO_ROOT / "reports/round10_9_registration/manifest.json"

# Strictly disjoint Round 10.10 development SeedSequence namespace (1070000 MUST STAY UNUSED!)
EXPERIMENT_NAMESPACE_ROOT_10_10 = 1069500
EXP_NS_10_10_CROSSED_STRESS = 106951
EXP_NS_10_10_CURVED_GENTLE = 106952
EXP_NS_10_10_CONTEXT_SYNTH = 106953
EXP_NS_10_10_REALCT_CONTEXT = 106954
EXP_NS_10_10_UNIT_TESTS = 106959

FROZEN_N_NULL_10_10 = FROZEN_N_NULL_10_9

FROZEN_ROUND10_10_CONFIG: dict[str, Any] = {
    **FROZEN_ROUND10_9_CONFIG,
    "physical_anchor_min_odd_corr": 0.55,
    "physical_anchor_max_unexpl_frac": 0.55,
    "physical_anchor_min_direct_corr": 0.30,
    "physical_anchor_min_det_F": 0.25,
    "physical_anchor_max_cond_F": 20.0,
    "physical_anchor_odd_sig_z_thr": 2.4,
    "context_min_tissue_frac": 0.75,
    "context_tile_px": 32,
    "context_min_chart_gap_px": 256,
    "context_flank_search_px": 8,
    "context_trilinear_stencil_vx": 2,
    "context_self_contact_min_3d_vx": 40.0,
    "context_competing_wrap_margin_um": 15.0,
    "context_min_flank_zncc": 0.30,
    "context_max_cycle_err_um": 12.0,
    "context_max_verif_pred_err_um": 18.0,
}

ROUND10_10_ARMS_ORDER: Tuple[str, ...] = (
    "c0_always_abstain",
    "exp109b_m3_repaired_geom_shadow",
    "exp108_m2_cond_null",
    "exp109b_with_m2_veto",
    "exp1010_m3_physical_anchor_shadow",
    "exp1010_with_m2_veto",
)


# =============================================================================
# 1. SEED PROVENANCE & GRANULAR RAY-FILTER TELEMETRY
# =============================================================================


def spawn_role_rngs_10_10(
    experiment_ns: int,
    source_id: int,
    cell_id: int = 0,
    *,
    root_ns: int = EXPERIMENT_NAMESPACE_ROOT_10_10,
) -> dict[str, Any]:
    """Isolated role-specific RNGs strictly blocking reserved validation root `1070000`."""
    vals = (int(root_ns), int(experiment_ns), int(source_id), int(cell_id))
    if RESERVED_UNSPENT_VALIDATION_ROOT in vals:
        raise ValueError("Reserved validation root 1070000 MUST remain untouched and unspent!")
    ss = np.random.SeedSequence(list(vals))
    kids = ss.spawn(8)
    roles = ("texture", "geometry", "noise_1", "noise_2", "common", "surrogate", "bootstrap", "misc")
    out: dict[str, Any] = {r: np.random.default_rng(kids[i]) for i, r in enumerate(roles)}
    out["entropy_tuple"] = list(vals)
    out["surrogate_seed_int"] = int(kids[5].generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
    return out


def _ray_filt_with_telemetry(
    y0: np.ndarray,
    ym: np.ndarray,
    y1: np.ndarray,
    m_in: np.ndarray,
    need_sh: np.ndarray,
    *,
    bg_var: float,
    bg_std: float,
    tissue_tau: Optional[float],
    cfg: Mapping[str, Any] = FROZEN_ROUND10_10_CONFIG,
    track_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict[str, int]]:
    """Ray-continuity filter identical in logic to `exp109b`, with exact mutually exclusive loss counts.

    Counts (`n_in`, `lost_trough`, `lost_var_or_sdr`, `lost_step_corr`, `n_out`) are reported
    on `track_mask` if provided (e.g. `orig_elig & direct_src & geom0_ok`), else on `m_in`.
    Guarantees `n_in - lost_trough - lost_var_or_sdr - lost_step_corr == n_out`.
    """
    m_c = np.asarray(m_in, dtype=bool).copy()
    tm = np.ones_like(m_c, dtype=bool) if track_mask is None else np.asarray(track_mask, dtype=bool)
    n_in = int(np.count_nonzero(m_c & tm))
    sh_m = m_c & np.asarray(need_sh, dtype=bool)
    if not np.any(sh_m):
        return m_c, {"n_in": n_in, "lost_trough": 0, "lost_var_or_sdr": 0, "lost_step_corr": 0, "n_out": n_in}

    # Stage 1: Air-trough / tissue_tau drop
    _, b0, _ = _local_window_stats_2d(y0, m_c, win_size=3)
    _, bm, _ = _local_window_stats_2d(ym, m_c, win_size=3)
    _, b1, _ = _local_window_stats_2d(y1, m_c, win_size=3)
    trough = sh_m & (bm < np.minimum(b0, b1) - float(cfg["m3_ray_trough_sigma_mult"]) * float(bg_std))
    if tissue_tau is not None:
        trough |= sh_m & ((bm < float(tissue_tau)) | (b1 < float(tissue_tau)))
    lost_trough = int(np.count_nonzero(m_c & tm & trough))
    m_c &= ~trough

    # Stage 2: Local variance SNR & SD-ratio drop
    sh_m = m_c & np.asarray(need_sh, dtype=bool)
    _, _, v0l = _local_window_stats_2d(y0, m_c, win_size=7)
    cnt1, _, v1l = _local_window_stats_2d(y1, m_c, win_size=7)
    sdr = np.sqrt(v1l / np.maximum(v0l, 1e-12))
    bad_var = sh_m & (
        (cnt1 < 12.0)
        | (v1l < float(cfg["m3_local_var_snr_floor"]) * float(bg_var))
        | (sdr < float(cfg["m3_local_sd_ratio_floor"]))
    )
    lost_var = int(np.count_nonzero(m_c & tm & bad_var))
    m_c &= ~bad_var

    # Stage 3: Step-to-step local correlation drop
    sh_m = m_c & np.asarray(need_sh, dtype=bool)
    r0m, _ = _local_window_corr_2d(y0, ym, m_c, win_size=9)
    rm1, _ = _local_window_corr_2d(ym, y1, m_c, win_size=9)
    bad_corr = sh_m & (
        (~np.isfinite(r0m))
        | (~np.isfinite(rm1))
        | (r0m < float(cfg["m3_local_step_corr_floor"]))
        | (rm1 < float(cfg["m3_local_step_corr_floor"]))
    )
    lost_corr = int(np.count_nonzero(m_c & tm & bad_corr))
    m_c &= ~bad_corr

    n_out = int(np.count_nonzero(m_c & tm))
    assert n_in - lost_trough - lost_var - lost_corr == n_out
    return m_c, {
        "n_in": n_in,
        "lost_trough": lost_trough,
        "lost_var_or_sdr": lost_var,
        "lost_step_corr": lost_corr,
        "n_out": n_out,
    }


# =============================================================================
# 2. PHYSICAL-ANCHOR TOTAL-MAP INVERSE CONSISTENCY CHECK & `exp1010` ARM
# =============================================================================


def check_physical_anchor_total_map_consistency(
    la_demix: np.ndarray,
    lb_demix: np.ndarray,
    ma_use: np.ndarray,
    mb_use: np.ndarray,
    src_surf: Any,
    dst_surf: Any,
    proposal: Any,
    dst_rc_perp: Tuple[np.ndarray, np.ndarray, np.ndarray],
    orig_elig_geom_mask: np.ndarray,
    n_original_eligible: int,
    theta_phys: np.ndarray,
    uv_origin_phys: np.ndarray,
    uv_scale_phys: float,
    bg_var_demix: float,
    *,
    lambda_par_vx: float = 0.0,
    smooth_sigma_px: float = 1.15,
    min_joint_pixels: int = 64,
    cfg: Mapping[str, Any] = FROZEN_ROUND10_10_CONFIG,
) -> dict[str, Any]:
    """Priority 1 Repair: Compare `L_B(G(u))` against `L_A(F^{-1}(G(u)))` on matched original IDs!

    Keeps proposal `P(u) = A_P u + t_P`, physical 3D-normal pairing `G(u)`, and total fitted
    affine map `F(u) = P(u) + d(u) = A_F u + t_F` strictly separate:
    - Computes exact inverse `F^{-1}(G(u)) = A_F^{-1}(G(u) - t_F)` (works on flat AND curved/affine
      charts with unmatched grids);
    - Rejects degenerate/non-invertible `A_F`, insufficient matched original-ID support
      (`< min_joint_pixels` or failing strict majority `2 * K > N_orig`), and weak/noise-only
      physical differences (`z_obs_odd <= thr`, keeping true zero physical shift closed);
    - Tests `L_B(G(u)) - L_A(F^{-1}(G(u)))` (where `L_A(u)` cancels!) against the static common-field
      reference `L_B(G(u)) - L_A(u)` + correlated noise, plus direct unsubtracted correlation.
    """
    n_orig = int(n_original_eligible)
    th = np.asarray(theta_phys, dtype=np.float64).ravel()
    uv_orig = np.asarray(uv_origin_phys, dtype=np.float64).ravel()
    s_uv = max(float(uv_scale_phys), 1e-6)
    M_d = np.array([[th[2], th[3]], [th[4], th[5]]], dtype=np.float64) / s_uv
    t_d = np.array([th[0], th[1]], dtype=np.float64) - M_d @ uv_orig
    A_P = np.asarray(proposal.affine_A, dtype=np.float64)
    t_P = np.asarray(proposal.trans_um, dtype=np.float64).ravel()
    A_F = A_P + M_d
    t_F = t_P + t_d

    det_F = float(np.linalg.det(A_F))
    if (not np.isfinite(det_F)) or det_F <= float(cfg["physical_anchor_min_det_F"]):
        return {
            "checked": False,
            "consistent": False,
            "outcome": "DEGENERATE_OR_NONINVERTIBLE_TOTAL_MAP",
            "det_F": None if not np.isfinite(det_F) else round(det_F, 6),
            "cond_F": None,
            "n_anchor_orig": 0,
            "n_original_eligible": n_orig,
        }
    cond_F = float(np.linalg.cond(A_F))
    if (not np.isfinite(cond_F)) or cond_F >= float(cfg["physical_anchor_max_cond_F"]):
        return {
            "checked": False,
            "consistent": False,
            "outcome": "DEGENERATE_OR_NONINVERTIBLE_TOTAL_MAP",
            "det_F": round(det_F, 6),
            "cond_F": None if not np.isfinite(cond_F) else round(cond_F, 6),
            "n_anchor_orig": 0,
            "n_original_eligible": n_orig,
        }

    rr_p, cc_p, ok_p = dst_rc_perp
    m_base = np.asarray(orig_elig_geom_mask, dtype=bool) & np.asarray(ma_use, dtype=bool) & np.asarray(ok_p, dtype=bool)
    v_b_perp, ok_uv_g = _bilinear_map_array_at_rc_b(
        dst_surf.uv_coords_um, dst_surf.valid_mask & np.asarray(mb_use, dtype=bool), rr_p, cc_p, ok_p, m_base
    )
    lb_at_g, ok_lb_g = _bilinear_map_array_at_rc_b(lb_demix, np.asarray(mb_use, dtype=bool), rr_p, cc_p, ok_p, m_base)
    m_cand = m_base & ok_uv_g & ok_lb_g & np.isfinite(la_demix) & np.isfinite(lb_at_g)
    n_cand = int(np.count_nonzero(m_cand))
    if n_cand < int(min_joint_pixels) or (not strict_majority_ok(n_cand, n_orig)):
        return {
            "checked": False,
            "consistent": False,
            "outcome": "UNCHECKED_INSUFFICIENT_ANCHOR_SUPPORT",
            "det_F": round(det_F, 6),
            "cond_F": round(cond_F, 6),
            "n_anchor_orig": n_cand,
            "n_original_eligible": n_orig,
        }

    # Exact inverse F^{-1}(G(u)) = A_F^{-1} (G(u) - t_F)
    A_F_inv = np.linalg.inv(A_F)
    ay, ax = np.where(m_cand)
    q_a = (v_b_perp[ay, ax] - t_F[None, :]) @ A_F_inv.T
    rr_a, cc_a = src_surf.uv_to_rc(q_a)
    la_finv_v, ok_finv = _fast_bilinear_sample_single(np.where(ma_use, la_demix, 0.0), np.asarray(ma_use, dtype=bool), rr_a, cc_a)
    m_both = np.zeros_like(m_cand, dtype=bool)
    m_both[ay[ok_finv], ax[ok_finv]] = True
    n_both = int(np.count_nonzero(m_both))
    if n_both < int(min_joint_pixels) or (not strict_majority_ok(n_both, n_orig)):
        return {
            "checked": False,
            "consistent": False,
            "outcome": "UNCHECKED_INSUFFICIENT_ANCHOR_SUPPORT",
            "det_F": round(det_F, 6),
            "cond_F": round(cond_F, 6),
            "n_anchor_orig": n_both,
            "n_original_eligible": n_orig,
        }

    la_finv_2d = np.zeros_like(la_demix, dtype=np.float64)
    la_finv_2d[ay[ok_finv], ax[ok_finv]] = la_finv_v[ok_finv]

    m_f = m_both.astype(np.float64)
    den = np.maximum(ndi.gaussian_filter(m_f, sigma=float(smooth_sigma_px), mode="constant", cval=0.0), 1e-12)
    o_obs_g = ndi.gaussian_filter(np.where(m_both, 0.5 * (lb_at_g - la_demix), 0.0), sigma=float(smooth_sigma_px), mode="constant", cval=0.0) / den
    o_prd_g = ndi.gaussian_filter(np.where(m_both, 0.5 * (la_finv_2d - la_demix), 0.0), sigma=float(smooth_sigma_px), mode="constant", cval=0.0) / den
    lb_sm = ndi.gaussian_filter(np.where(m_both, lb_at_g, 0.0), sigma=float(smooth_sigma_px), mode="constant", cval=0.0) / den
    la_finv_sm = ndi.gaussian_filter(np.where(m_both, la_finv_2d, 0.0), sigma=float(smooth_sigma_px), mode="constant", cval=0.0) / den

    # Exact mask-normalized Gaussian smoothing noise energy + lateral correlation factor
    imp = np.zeros((15, 15), dtype=np.float64)
    imp[7, 7] = 1.0
    g_imp = ndi.gaussian_filter(imp, sigma=float(smooth_sigma_px))
    num_g2 = ndi.correlate(m_f, g_imp * g_imp, mode="constant", cval=0.0)
    kern_e = float(np.mean(num_g2[m_both] / (den[m_both] ** 2)))
    if float(lambda_par_vx) > 0.25:
        lam = float(lambda_par_vx)
        s = float(smooth_sigma_px)
        kern_e = min(1.0, kern_e * max(1.0, (2.0 * math.pi * lam * lam) / (1.0 + (lam / s) ** 2)))
    v_n_obs = max(0.5 * float(bg_var_demix) * kern_e, 1e-12)

    ov = o_obs_g[m_both]
    pv = o_prd_g[m_both]
    rv = ov - pv  # == 0.5 * smoothed(L_B(G(u)) - L_A(F^{-1}(G(u)))) -> L_A(u) cancels identically!
    var_obs = float(np.var(ov))
    z_obs = var_obs / v_n_obs
    if z_obs <= float(cfg["physical_anchor_odd_sig_z_thr"]):
        return {
            "checked": True,
            "consistent": False,
            "outcome": "WEAK_OR_NOISE_ONLY_PHYSICAL_DIFFERENCE_IDENTITY_CLOSED",
            "det_F": round(det_F, 6),
            "cond_F": round(cond_F, 6),
            "n_anchor_orig": n_both,
            "n_original_eligible": n_orig,
            "z_obs_odd": round(z_obs, 4),
            "odd_corr": None,
            "unexpl_frac": None,
            "direct_bg_afinv_corr": None,
        }

    var_res = float(np.var(rv))
    var_sig = max(var_obs - v_n_obs, 1e-12)
    unexpl = max(0.0, var_res - v_n_obs) / var_sig
    oc, pc = ov - float(np.mean(ov)), pv - float(np.mean(pv))
    p_std = float(np.std(pc))
    if p_std < math.sqrt(0.15 * v_n_obs):
        odd_corr = 0.0
    else:
        odd_corr = float(np.mean(oc * pc)) / max(float(np.std(oc)) * p_std, 1e-12)

    lb_v = lb_sm[m_both] - float(np.mean(lb_sm[m_both]))
    la_fv = la_finv_sm[m_both] - float(np.mean(la_finv_sm[m_both]))
    d_den = float(np.std(lb_v)) * float(np.std(la_fv))
    direct_corr = float(np.mean(lb_v * la_fv)) / max(d_den, 1e-12) if d_den > 1e-12 else 0.0

    consistent = bool(
        odd_corr >= float(cfg["physical_anchor_min_odd_corr"])
        and unexpl <= float(cfg["physical_anchor_max_unexpl_frac"])
        and direct_corr >= float(cfg["physical_anchor_min_direct_corr"])
    )
    return {
        "checked": True,
        "consistent": consistent,
        "outcome": "CONSISTENT_PHYSICAL_ANCHOR" if consistent else "STATIC_COMMON_OR_UNEXPLAINED_PHYSICAL_RESIDUAL",
        "det_F": round(det_F, 6),
        "cond_F": round(cond_F, 6),
        "n_anchor_orig": n_both,
        "n_original_eligible": n_orig,
        "z_obs_odd": round(z_obs, 4),
        "odd_corr": round(odd_corr, 4),
        "unexpl_frac": round(unexpl, 4),
        "direct_bg_afinv_corr": round(direct_corr, 4),
        "median_phys_total_shift_um": round(float(np.median(np.linalg.norm(q_a[ok_finv] - src_surf.uv_coords_um[ay[ok_finv], ax[ok_finv]], axis=-1))), 4),
    }


def evaluate_exp1010_physical_anchor_shadow(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_10,
) -> dict[str, Any]:
    """Round 10.10 shadow arm (`exp1010_m3_physical_anchor_shadow`):
    - Separate `P`, `G`, and `F` with exact affine inverse `F^{-1}(G(u))` anchored to physical normals;
    - Requires a checked, consistent physical anchor (blocking degenerate, unchecked, and noise-only exits);
    - Envelopes nonrigid original-ID median bounds across EVERY admissible width in `adm_idx`
      (withholding whenever any admissible width alternative fails or cannot be excluded);
    - Exports granular ray-continuity sub-filter telemetry (`trough`, `var_or_sdr`, `step_corr`)
      and side-by-side proposal vs physical-normal Station-1 joint counts.
    """
    cv = load_coscientist_verifier_readonly()
    cfg = FROZEN_ROUND10_10_CONFIG
    pitch = float(vol_sampler["pitch_um"])
    vol_shape = tuple(int(x) for x in vol_sampler["vol_shape_zyx"])
    origin_local = tuple(float(x) for x in vol_sampler.get("origin_local_zyx", (0.0, 0.0, 0.0)))
    sample_fn = vol_sampler["sample_fn"]
    tissue_tau = vol_sampler.get("tissue_tau")
    min_j = int(cfg["m3_min_joint_pixels"])
    sig_sm = float(cfg["m3_profile_smooth_sigma_px"])

    fmask_s = surface_src_d0.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src_d0.valid_mask)
    fmask_d = surface_dst_d0.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst_d0.valid_mask)

    frozen_lm = freeze_original_observable_landmarks(surface_src_d0, surface_dst_d0, target_mask, proposal)
    orig_elig = frozen_lm["orig_eligible_mask_2d"]
    n_orig = int(frozen_lm["n_original_eligible"])
    n_target_raw = int(frozen_lm["n_target_raw"])

    def _emit_abstain(
        reason: str,
        flags: Sequence[str],
        sc: Mapping[str, Any],
        *,
        common_only: Optional[bool] = None,
        pure_even: Optional[bool] = None,
        n_st_tot: int = 0,
        n_out_st: int = 0,
        w_set: Sequence[float] = (),
        ident_assump: str = "pre_profile_early_exit",
        fit_exec: bool = False,
        zdiag: Optional[Mapping[str, Any]] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        n_fit = int(sc.get("n_final_fitted", 0)) if fit_exec else 0
        lost_f = round(float(max(0, n_orig - n_fit) / max(n_orig, 1)), 6) if n_orig > 0 else 1.0
        base = {
            "arm_available": True,
            "verdict": "ABSTAIN",
            "reason": reason,
            "failure_flags": sorted(set(flags)),
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_estimate_extrapolated_full_orig_um": None,
            "model_extrapolated_full_orig_estimate_um": None,
            "model_extrapolated_ci_um": None,
            "nonrigid_orig_median_min_um": None,
            "nonrigid_orig_median_max_um": None,
            "nonrigid_orig_ci_low_um": None,
            "nonrigid_orig_ci_high_um": None,
            "is_extrapolated_across_missing_landmarks": True,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "point_naturally_inside_unclamped_ci": None,
            "winning_channel": None,
            "winning_model": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "t_joint_obs": None,
            "voter_count_at_proposal": int(sc.get("n_ov0", 0)),
            "n_eff": None,
            "peak_censored": False,
            "outward_mode": None,
            "n_target_raw": n_target_raw,
            "n_original_eligible": n_orig,
            "n_direct_sign_kept": int(sc.get("n_direct_sign_kept", 0)),
            "n_geom0_kept": int(sc.get("n_geom0_kept", 0)),
            "n_outer_sampled_kept": int(sc.get("n_outer_sampled_kept", 0)),
            "n_s1_disjoint_proposal": int(sc.get("n_s1_disjoint_proposal", 0)),
            "n_s1_disjoint_normal": int(sc.get("n_s1_disjoint_normal", 0)),
            "n_ray_continuity_kept": int(sc.get("n_ray_continuity_kept", 0)),
            "n_ray_continuity_normal_kept": int(sc.get("n_ray_continuity_normal_kept", 0)),
            "n_channel_eval_kept": int(sc.get("n_channel_eval_kept", 0)),
            "n_final_fitted": n_fit,
            "lost_from_original_frac": lost_f,
            "n_many_to_one_sign_conflicts_dst": int(sc.get("n_many_to_one_conflicts_dst", 0)),
            "n_halo_only_src": int(sc.get("n_halo_only_src", 0)),
            "surrogate_seed": int(surrogate_seed),
            "profile_summary": None,
            "diag_vs_joint_cov_audit": None,
            "static_common_audit": None,
            "physical_anchor_audit": None,
            "axis_and_mode_audit": None,
            "nonrigid_bounds_audit": None,
            "ray_filter_telemetry": sc.get("ray_filter_telemetry"),
        }
        base.update(extra)
        return _attach_universal_exit_contract(
            base,
            method_name="exp1010_m3_physical_anchor_shadow",
            common_texture_only_flag=common_only,
            pure_even_no_diff=pure_even,
            n_stations_total=n_st_tot,
            n_outer_stations=n_out_st,
            admissible_width_set=w_set,
            identifiability_assumption=ident_assump,
            fit_executed=fit_exec,
            zero_shift_diagnostic_endpoint=zdiag,
        )

    if n_orig < min_j:
        return _emit_abstain("ABSTAIN_ORIGINAL_ELIGIBLE_LT64", ["ORIGINAL_ELIGIBLE_LT64"], {})

    # 1. Direct conflict-free outward sign evidence
    signs = compute_direct_and_halo_outward_signs(surface_src_d0, surface_dst_d0, fmask_s, fmask_d, proposal, pitch_um=pitch)
    direct_src, direct_dst = signs["direct_sign_src"], signs["direct_sign_dst"]
    ctx_src, ctx_dst = signs["sign_ctx_src"], signs["sign_ctx_dst"]
    n_out_s, n_out_d = signs["n_out_src_xyz"], signs["n_out_dst_xyz"]
    n_dir_orig = int(np.count_nonzero(direct_src & orig_elig))
    sc_b: dict[str, Any] = {
        "n_direct_sign_kept": n_dir_orig,
        "n_many_to_one_conflicts_dst": signs["n_many_to_one_conflicts_dst"],
        "n_halo_only_src": signs["n_halo_only_src"],
    }
    if n_dir_orig < min_j or int(np.count_nonzero(direct_dst)) < min_j:
        return _emit_abstain("ABSTAIN_OUTWARD_INSUFFICIENT_DIRECT_SIGN_PAIRS", ["INSUFFICIENT_DIRECT_SIGN"], sc_b)

    # 2. Physical 3D-normal pairing G(u) & common-normal dual-endpoint separation at d=0
    rr_b_perp, cc_b_perp, ok_perp = compute_physical_normal_dst_rc(
        surface_src_d0, surface_dst_d0, n_out_s, orig_elig & direct_src, dst_valid_mask=ctx_dst
    )
    dst_rc_perp = (rr_b_perp, cc_b_perp, ok_perp)
    nu0_vx, geom0_ok, n_common_0, mid0_um = compute_common_normal_dual_endpoint_nu(
        surface_src_d0.positions_um, surface_dst_d0.positions_um,
        n_out_s, n_out_d, ctx_src, ctx_dst,
        surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_elig & direct_src, pitch,
        dst_rc_override=dst_rc_perp,
    )
    n_geom0 = int(np.count_nonzero(geom0_ok))
    sc_b["n_geom0_kept"] = n_geom0
    if (n_geom0 < min_j) or (not strict_majority_ok(n_geom0, n_orig)):
        return _emit_abstain("ABSTAIN_UNDEFINED_OR_TANGLED_COMMON_NORMAL_GEOMETRY", ["UNDEFINED_COMMON_NORMAL_GEOMETRY"], sc_b)

    # 3. Non-oracle 3D nuisance estimation
    nuis = _estimate_defensible_3d_nuisances_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, ctx_src, ctx_dst,
        n_hat_out_src_xyz=n_out_s, n_hat_out_dst_xyz=n_out_d,
    )
    if not nuis.get("valid", False):
        return _emit_abstain(str(nuis.get("reason", "ABSTAIN_NO_DEFENSIBLE_BACKGROUND_ESTIMATE")), ["NO_DEFENSIBLE_BACKGROUND"], sc_b, nuisance_audit=nuis)
    bg_var = float(nuis["bg_var"])
    bg_std = float(nuis["bg_std"])
    lam_par = float(nuis["lambda_parallel_vx"])
    lam_perp = float(nuis.get("lambda_perp_vx") or 0.0)
    sig_n_est = float(nuis["est_normal_sigma_vx"])

    # 4. Station 1 adaptive outward step + strict raw-voxel disjointness + granular ray telemetry
    sep_s_vx = signs["sep_norm_src_vx"]
    sep_d_vx = signs["sep_norm_dst_vx"]
    d_target_vx = float(cfg["m3_target_total_sep_vx"])
    max_step_vx = float(cfg["m3_max_outward_step_vx"])
    feas_s_raw = ctx_src & np.isfinite(sep_s_vx) & (sep_s_vx > 0.0)
    feas_d_raw = ctx_dst & np.isfinite(sep_d_vx) & (sep_d_vx > 0.0)
    delta_s1 = np.where(feas_s_raw, np.maximum(0.0, 0.5 * (d_target_vx - np.where(feas_s_raw, sep_s_vx, 0.0))), np.nan)
    delta_d1 = np.where(feas_d_raw, np.maximum(0.0, 0.5 * (d_target_vx - np.where(feas_d_raw, sep_d_vx, 0.0))), np.nan)
    feas_s1 = feas_s_raw & np.isfinite(delta_s1) & (delta_s1 <= max_step_vx)
    feas_d1 = feas_d_raw & np.isfinite(delta_d1) & (delta_d1 <= max_step_vx)
    need_sh_s = feas_s1 & (delta_s1 > 1e-4)
    need_sh_d = feas_d1 & (delta_d1 > 1e-4)

    ys_0, ok_s0, ids_s0, wts_s0 = sample_fn("A", surface_src_d0.positions_um, feas_s1)
    yd_0, ok_d0, ids_d0, wts_d0 = sample_fn("B", surface_dst_d0.positions_um, feas_d1)
    pos_s_mid = surface_src_d0.positions_um + (0.5 * np.where(feas_s1, delta_s1, 0.0) * pitch)[..., None] * n_out_s
    pos_s_1 = surface_src_d0.positions_um + (np.where(feas_s1, delta_s1, 0.0) * pitch)[..., None] * n_out_s
    pos_d_mid = surface_dst_d0.positions_um + (0.5 * np.where(feas_d1, delta_d1, 0.0) * pitch)[..., None] * n_out_d
    pos_d_1 = surface_dst_d0.positions_um + (np.where(feas_d1, delta_d1, 0.0) * pitch)[..., None] * n_out_d
    ys_m1, ok_sm1, _, _ = sample_fn("A", pos_s_mid, feas_s1)
    ys_1, ok_s1, ids_s1, wts_s1 = sample_fn("A", pos_s_1, feas_s1)
    yd_m1, ok_dm1, _, _ = sample_fn("B", pos_d_mid, feas_d1)
    yd_1, ok_d1, ids_d1, wts_d1 = sample_fn("B", pos_d_1, feas_d1)

    ma_1 = feas_s1 & ok_s0 & ok_sm1 & ok_s1
    mb_1 = feas_d1 & ok_d0 & ok_dm1 & ok_d1
    orig_geom = orig_elig & direct_src & geom0_ok
    sc_b["n_outer_sampled_kept"] = int(np.count_nonzero(ma_1 & orig_geom))

    fp_s1 = cv.TrilinearFootprint(voxel_ids=ids_s1, weights=wts_s1, volume_shape=vol_shape)
    fp_d1 = cv.TrilinearFootprint(voxel_ids=ids_d1, weights=wts_d1, volume_shape=vol_shape)
    sh_out1 = np.intersect1d(fp_s1.voxels_for_mask(ma_1), fp_d1.voxels_for_mask(mb_1), assume_unique=True)
    if sh_out1.size > 0:
        ma_1 &= ~np.any(np.isin(ids_s1, sh_out1) & (ids_s1 >= 0) & (wts_s1 > 1e-12), axis=-1)
        mb_1 &= ~np.any(np.isin(ids_d1, sh_out1) & (ids_d1 >= 0) & (wts_d1 > 1e-12), axis=-1)
    vc_b0 = surface_dst_d0.footprint.voxels_for_mask(fmask_d)
    vc_a0 = surface_src_d0.footprint.voxels_for_mask(fmask_s)
    if vc_b0.size > 0 and np.any(need_sh_s & ma_1):
        ma_1 &= ~(need_sh_s & np.any(np.isin(ids_s1, vc_b0) & (ids_s1 >= 0) & (wts_s1 > 1e-12), axis=-1))
    if vc_a0.size > 0 and np.any(need_sh_d & mb_1):
        mb_1 &= ~(need_sh_d & np.any(np.isin(ids_d1, vc_a0) & (ids_d1 >= 0) & (wts_d1 > 1e-12), axis=-1))

    _, ok_disj_prop, _, _ = _bilinear_sample_station_on_a(yd_1, ok_d1 & mb_1, ids_d1, wts_d1, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_geom & ma_1)
    _, ok_disj_norm, _, _ = _bilinear_sample_station_at_rc_b(yd_1, ok_d1 & mb_1, ids_d1, wts_d1, rr_b_perp, cc_b_perp, ok_perp, orig_geom & ma_1)
    sc_b["n_s1_disjoint_proposal"] = int(np.count_nonzero(ok_disj_prop))
    sc_b["n_s1_disjoint_normal"] = int(np.count_nonzero(ok_disj_norm))

    ma_1, tel_s1_src = _ray_filt_with_telemetry(ys_0, ys_m1, ys_1, ma_1, need_sh_s, bg_var=bg_var, bg_std=bg_std, tissue_tau=tissue_tau, cfg=cfg, track_mask=orig_geom)
    mb_1, tel_s1_dst = _ray_filt_with_telemetry(yd_0, yd_m1, yd_1, mb_1, need_sh_d, bg_var=bg_var, bg_std=bg_std, tissue_tau=tissue_tau, cfg=cfg)
    ray_tel: dict[str, Any] = {"station_1_src_on_orig": tel_s1_src, "station_1_dst_all": tel_s1_dst, "extra_stations": []}
    sc_b["ray_filter_telemetry"] = ray_tel

    _, ok_b1_chk, _, _ = _bilinear_sample_station_on_a(yd_1, ok_d1 & mb_1, ids_d1, wts_d1, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_geom & ma_1)
    _, ok_b1_norm, _, _ = _bilinear_sample_station_at_rc_b(yd_1, ok_d1 & mb_1, ids_d1, wts_d1, rr_b_perp, cc_b_perp, ok_perp, orig_geom & ma_1)
    n_s1_joint = int(np.count_nonzero(ok_b1_chk))
    n_s1_norm = int(np.count_nonzero(ok_b1_norm))
    sc_b["n_ray_continuity_kept"] = n_s1_joint
    sc_b["n_ray_continuity_normal_kept"] = n_s1_norm
    if n_s1_joint < min_j or (not strict_majority_ok(n_s1_joint, n_orig)) or int(np.count_nonzero(mb_1)) < min_j:
        return _emit_abstain("ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS", ["EXCESSIVE_ORIGINAL_LANDMARK_LOSS"], sc_b, nuisance_audit=nuis)

    # 5. Cumulative deeper stations `m = 2, 3, 4`
    y_a_list, pos_a_list, ids_a_list, wts_a_list, ma_list = [ys_0, ys_1], [surface_src_d0.positions_um, pos_s_1], [ids_s0, ids_s1], [wts_s0, wts_s1], [ma_1, ma_1]
    y_b_list, pos_b_list, ok_b_list, ids_b_list, wts_b_list, mb_list = [yd_0, yd_1], [surface_dst_d0.positions_um, pos_d_1], [ok_d0, ok_d1], [ids_d0, ids_d1], [wts_d0, wts_d1], [mb_1, mb_1]

    step_ext = float(cfg["m3_outer_station_step_vx"])
    prev_ds = np.where(feas_s1, delta_s1, 0.0)
    prev_dd = np.where(feas_d1, delta_d1, 0.0)
    prev_ma, prev_mb, prev_ya, prev_yb = ma_1, mb_1, ys_1, yd_1
    for st_k in range(int(cfg["m3_max_extra_outer_stations"])):
        cur_ds, cur_dd = prev_ds + step_ext, prev_dd + step_ext
        pm_a = surface_src_d0.positions_um + ((prev_ds + 0.5 * step_ext) * pitch)[..., None] * n_out_s
        p1_a = surface_src_d0.positions_um + (cur_ds * pitch)[..., None] * n_out_s
        pm_b = surface_dst_d0.positions_um + ((prev_dd + 0.5 * step_ext) * pitch)[..., None] * n_out_d
        p1_b = surface_dst_d0.positions_um + (cur_dd * pitch)[..., None] * n_out_d
        ym_a, om_a, _, _ = sample_fn("A", pm_a, prev_ma)
        y1_a, o1_a, i1_a, w1_a = sample_fn("A", p1_a, prev_ma)
        ym_b, om_b, _, _ = sample_fn("B", pm_b, prev_mb)
        y1_b, o1_b, i1_b, w1_b = sample_fn("B", p1_b, prev_mb)
        ma_c, t_as = _ray_filt_with_telemetry(prev_ya, ym_a, y1_a, prev_ma & om_a & o1_a, prev_ma & om_a & o1_a, bg_var=bg_var, bg_std=bg_std, tissue_tau=tissue_tau, cfg=cfg, track_mask=orig_geom)
        mb_c, t_bs = _ray_filt_with_telemetry(prev_yb, ym_b, y1_b, prev_mb & om_b & o1_b, prev_mb & om_b & o1_b, bg_var=bg_var, bg_std=bg_std, tissue_tau=tissue_tau, cfg=cfg)
        fp_ak = cv.TrilinearFootprint(voxel_ids=i1_a, weights=w1_a, volume_shape=vol_shape)
        fp_bk = cv.TrilinearFootprint(voxel_ids=i1_b, weights=w1_b, volume_shape=vol_shape)
        sh_k = np.intersect1d(fp_ak.voxels_for_mask(ma_c), fp_bk.voxels_for_mask(mb_c), assume_unique=True)
        if sh_k.size > 0:
            ma_c &= ~np.any(np.isin(i1_a, sh_k) & (i1_a >= 0) & (w1_a > 1e-12), axis=-1)
            mb_c &= ~np.any(np.isin(i1_b, sh_k) & (i1_b >= 0) & (w1_b > 1e-12), axis=-1)
        if vc_b0.size > 0 and np.any(ma_c):
            ma_c &= ~np.any(np.isin(i1_a, vc_b0) & (i1_a >= 0) & (w1_a > 1e-12), axis=-1)
        if vc_a0.size > 0 and np.any(mb_c):
            mb_c &= ~np.any(np.isin(i1_b, vc_a0) & (i1_b >= 0) & (w1_b > 1e-12), axis=-1)
        _, ok_bk, _, _ = _bilinear_sample_station_on_a(y1_b, o1_b & mb_c, i1_b, w1_b, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_geom & ma_c)
        ray_tel["extra_stations"].append({"station_idx": st_k + 2, "src_on_orig": t_as, "dst_all": t_bs, "n_joint_proposal": int(np.count_nonzero(ok_bk))})
        if not strict_majority_ok(int(np.count_nonzero(ok_bk)), n_orig):
            break
        y_a_list.append(y1_a); pos_a_list.append(p1_a); ids_a_list.append(i1_a); wts_a_list.append(w1_a); ma_list.append(ma_c)
        y_b_list.append(y1_b); pos_b_list.append(p1_b); ok_b_list.append(o1_b); ids_b_list.append(i1_b); wts_b_list.append(w1_b); mb_list.append(mb_c)
        prev_ds, prev_dd, prev_ma, prev_mb, prev_ya, prev_yb = cur_ds, cur_dd, ma_c, mb_c, y1_a, y1_b

    n_st = len(y_a_list)
    n_out_st = n_st - 1

    # 6. Physical 3D-normal profile diagnostics + stencil-averaged logistic GLS + joint covariance
    common_m = orig_geom.copy()
    E_list, O_list, yb_ids_list, yb_wts_list, nu_ok_list = [], [], [], [], []
    for k in range(n_st):
        yb_a, ok_ba, ids_ba, wts_ba = _bilinear_sample_station_at_rc_b(
            y_b_list[k], ok_b_list[k] & mb_list[k], ids_b_list[k], wts_b_list[k],
            rr_b_perp, cc_b_perp, ok_perp, common_m & ma_list[k],
        )
        nu_k, g_k, _, _ = compute_common_normal_dual_endpoint_nu(
            pos_a_list[k], pos_b_list[k], n_out_s, n_out_d, ma_list[k], ok_b_list[k] & mb_list[k],
            surface_src_d0.uv_coords_um, surface_dst_d0, proposal, common_m & ma_list[k], pitch,
            dst_rc_override=dst_rc_perp,
        )
        m_k = common_m & ma_list[k] & ok_ba & g_k & np.isfinite(y_a_list[k]) & np.isfinite(yb_a)
        common_m &= m_k
        E_list.append(0.5 * (yb_a + y_a_list[k]))
        O_list.append(0.5 * (yb_a - y_a_list[k]))
        yb_ids_list.append(ids_ba); yb_wts_list.append(wts_ba); nu_ok_list.append(nu_k)

    n_common = int(np.count_nonzero(common_m))
    if n_common < min_j or (not strict_majority_ok(n_common, n_orig)):
        return _emit_abstain("ABSTAIN_PROFILE_INSUFFICIENT_COMMON_LANDMARKS", ["PROFILE_INSUFFICIENT_COMMON_LANDMARKS"], sc_b, n_st_tot=n_st, n_out_st=n_out_st)

    sig_e_joint, sig_o_joint = _joint_multistation_pair_cov(
        ids_a_list, wts_a_list, yb_ids_list, yb_wts_list, common_m, vol_shape, bg_var, sig_sm,
        lambda_par_vx=lam_par, lambda_perp_vx=lam_perp,
    )
    den_sm = np.maximum(ndi.gaussian_filter(common_m.astype(np.float64), sigma=sig_sm, mode="constant", cval=0.0), 1e-12)
    Es_vecs, Os_vecs = [], []
    z_even = np.empty(n_st, dtype=np.float64)
    z_odd = np.empty(n_st, dtype=np.float64)
    for k in range(n_st):
        es = ndi.gaussian_filter(np.where(common_m, E_list[k], 0.0), sigma=sig_sm, mode="constant", cval=0.0) / den_sm
        os_ = ndi.gaussian_filter(np.where(common_m, O_list[k], 0.0), sigma=sig_sm, mode="constant", cval=0.0) / den_sm
        ev, ov = es[common_m], os_[common_m]
        Es_vecs.append(ev); Os_vecs.append(ov)
        z_even[k] = float(np.var(ev)) / max(float(sig_e_joint[k, k]), 1e-12)
        z_odd[k] = float(np.var(ov)) / max(float(sig_o_joint[k, k]), 1e-12)

    Es_mat, Os_mat = np.stack(Es_vecs, axis=0), np.stack(Os_vecs, axis=0)
    se_inv, so_inv = np.linalg.inv(sig_e_joint), np.linalg.inv(sig_o_joint)
    ones_s = np.ones(n_st, dtype=np.float64)
    e_mean = (ones_s @ se_inv @ Es_mat) / max(float(ones_s @ se_inv @ ones_s), 1e-12)
    e_res = Es_mat - e_mean[None, :]
    dof_fac = max(float(n_st - 1), 1.0)
    gof_even_joint = float(np.mean(np.sum(e_res * (se_inv @ e_res), axis=0))) / dof_fac
    gof_even_diag = float(np.mean(np.sum((e_res ** 2) / np.maximum(np.diag(sig_e_joint)[:, None], 1e-12), axis=0))) / dof_fac

    w_grid = np.asarray(PROFILE_W_GRID_10_8, dtype=np.float64)
    chi2_w = np.empty(w_grid.size, dtype=np.float64)
    pbar_a_by_w: dict[float, np.ndarray] = {}
    for wi, w_val in enumerate(w_grid):
        wf = float(w_val)
        pa_rows = [_stencil_avg_logistic_p(ids_a_list[k], wts_a_list[k], mid0_um, n_common_0, vol_shape, pitch, common_m, wf, origin_local) for k in range(n_st)]
        pb_rows = [_stencil_avg_logistic_p(yb_ids_list[k], yb_wts_list[k], mid0_um, n_common_0, vol_shape, pitch, common_m, wf, origin_local) for k in range(n_st)]
        pA_mat, pB_mat = np.stack(pa_rows, axis=0), np.stack(pb_rows, axis=0)
        G_w = pB_mat - pA_mat
        SG = so_inv @ G_w
        D_hat = np.sum(SG * Os_mat, axis=0) / np.maximum(np.sum(G_w * SG, axis=0), 1e-12)
        res_o = Os_mat - G_w * D_hat[None, :]
        chi2_w[wi] = float(np.mean(np.sum(res_o * (so_inv @ res_o), axis=0))) / dof_fac
        pbar_a_by_w[wf] = np.mean(pA_mat[1:], axis=1)

    best_i = int(np.argmin(chi2_w))
    w_hat = float(w_grid[best_i])
    gof_odd_joint = float(chi2_w[best_i])
    n_eff_prof = max(float(n_common) / (2.0 * math.pi * sig_sm * sig_sm), 4.0)
    tol_chi2 = float(cfg["m3_profile_adm_rss_z_mult"]) * math.sqrt(2.0 / max(n_eff_prof * max(n_st - 1, 1), 4.0))
    adm_idx = np.where(chi2_w <= chi2_w[best_i] + tol_chi2)[0]
    w_lo, w_hi = float(w_grid[int(adm_idx.min())]), float(w_grid[int(adm_idx.max())])
    w_adm_all = sorted({float(w_grid[int(i)]) for i in adm_idx})

    nonmono_collapse = bool((z_odd[0] > float(cfg["m3_profile_odd_sig_z_thr"])) and (z_odd[1] < float(cfg["m3_profile_odd_collapse_ratio"]) * z_odd[0]) and (z_even[1] > float(cfg["m3_profile_even_persist_z_thr"])))
    even_nonconst = bool(gof_even_joint > float(cfg["m3_profile_gof_ratio_max"]))
    odd_mismatch = bool((n_st >= 3) and (gof_odd_joint > float(cfg["m3_profile_gof_ratio_max"])))
    pure_even = bool(float(np.max(z_odd)) <= float(cfg["m3_profile_odd_sig_z_thr"]))

    cov_audit = {
        "gof_even_diag": round(gof_even_diag, 4), "gof_even_joint": round(gof_even_joint, 4), "gof_odd_joint": round(gof_odd_joint, 4),
        "lambda_perp_vx": round(lam_perp, 4), "lambda_par_vx": round(lam_par, 4),
    }
    prof_summary = {
        "valid": True, "n_stations_total": n_st, "n_outer_stations": n_out_st, "n_common_landmarks": n_common,
        "z_even": [round(float(x), 4) for x in z_even], "z_odd": [round(float(x), 4) for x in z_odd],
        "gof_even_joint": round(gof_even_joint, 4), "gof_odd_joint": round(gof_odd_joint, 4),
        "w_lo": w_lo, "w_hat": w_hat, "w_hi": w_hi, "w_admissible_all": w_adm_all,
        "nonmonotone_odd_collapse": nonmono_collapse, "even_nonconstant": even_nonconst,
        "odd_model_mismatch": odd_mismatch, "pure_even_no_diff": pure_even,
        "nu_outer_means_vx": [round(float(np.mean(nu_ok_list[k][common_m])), 4) for k in range(1, n_st)],
    }

    flags: list[str] = []
    if nonmono_collapse: flags.append("PROFILE_NONMONOTONE_ODD_COLLAPSE")
    if even_nonconst: flags.append("PROFILE_EVEN_NONCONSTANT")
    if odd_mismatch: flags.append("PROFILE_ODD_MODEL_MISMATCH")

    if pure_even:
        return _emit_abstain(
            "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE", [*flags, "COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE"], sc_b,
            common_only=True, pure_even=True, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_all,
            ident_assump="external_w_max_required_for_zero_shift_identity_NOT_ENABLED", fit_exec=False,
            zdiag={"available": True, "z_even_max": round(float(np.max(z_even)), 4), "z_odd_max": round(float(np.max(z_odd)), 4)},
            profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )
    if flags:
        rsn = (
            "ABSTAIN_PROFILE_COMMON_SIGNAL_ODD_COLLAPSE" if nonmono_collapse
            else "ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER" if even_nonconst
            else "ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE"
        )
        return _emit_abstain(
            rsn, flags, sc_b, common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_all,
            ident_assump="monotone_stencil_averaged_two_layer_transition", fit_exec=False,
            profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )
    if n_out_st == 1:
        return _emit_abstain(
            "ABSTAIN_SINGLE_OUTER_STATION_CANNOT_EXCLUDE_SHARED_MIXING", ["SINGLE_OUTER_STATION_UNIDENTIFIABLE"], sc_b,
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_all,
            ident_assump="requires_ge_2_outer_stations_for_bleed_cancellation", fit_exec=False,
            profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )

    def _stencil_demix_weights(w_val: float) -> Tuple[Optional[np.ndarray], float]:
        pw_a = pbar_a_by_w[float(w_val)]
        X = np.column_stack([np.ones(n_out_st, dtype=np.float64), pw_a])
        XtX = X.T @ X
        if abs(float(np.linalg.det(XtX))) < 1e-10:
            return None, 1e9
        c = X @ np.linalg.solve(XtX, np.array([1.0, 0.0], dtype=np.float64))
        return c, float(np.sum(c * c))

    c_hat, vif_hat = _stencil_demix_weights(w_hat)
    if c_hat is None or vif_hat > float(cfg["m3_demix_max_vif_for_identifiable"]):
        return _emit_abstain(
            "ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED", ["ADMISSIBLE_HIGH_W_MIXING_NOT_EXCLUDED"], sc_b,
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_all,
            ident_assump="monotone_stencil_averaged_two_layer_transition", fit_exec=False,
            profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )

    ma_use, mb_use = ma_list[1].copy(), mb_list[1].copy()
    for k in range(2, n_st):
        ma_use &= ma_list[k]; mb_use &= mb_list[k]

    def _build_dmx(coeffs: np.ndarray) -> Tuple[Any, Any, np.ndarray, np.ndarray]:
        la = np.zeros_like(ys_1)
        lb = np.zeros_like(yd_1)
        for m_i in range(n_out_st):
            cm = float(coeffs[m_i])
            la += cm * np.where(ma_use, y_a_list[m_i + 1], 0.0)
            lb += cm * np.where(mb_use, y_b_list[m_i + 1], 0.0)
        fp_ad = _combine_multi_station_footprints(cv, ids_a_list[1:], wts_a_list[1:], coeffs, ma_use, vol_shape)
        fp_bd = _combine_multi_station_footprints(cv, ids_b_list[1:], wts_b_list[1:], coeffs, mb_use, vol_shape)
        assert np.intersect1d(fp_ad.voxels_for_mask(ma_use), fp_bd.voxels_for_mask(mb_use), assume_unique=True).size == 0
        s_ad = dataclasses.replace(surface_src_d0, positions_um=pos_s_1, valid_mask=ma_use, footprint=fp_ad, intensities=np.where(ma_use, la, 0.0))
        s_bd = dataclasses.replace(surface_dst_d0, positions_um=pos_d_1, valid_mask=mb_use, footprint=fp_bd, intensities=np.where(mb_use, lb, 0.0))
        return s_ad, s_bd, la, lb

    s_src_dmx, s_dst_dmx, la_hat, lb_hat = _build_dmx(c_hat)
    snr_surv = min(float(np.var(la_hat[ma_use])), float(np.var(lb_hat[mb_use]))) / max(vif_hat * bg_var, 1e-12)
    if snr_surv < float(cfg["m3_demix_min_snr"]):
        return _emit_abstain(
            "ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY", ["LOW_DEMIXED_SNR"], sc_b,
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_all,
            ident_assump="monotone_stencil_averaged_two_layer_transition", fit_exec=False,
            profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )

    # 7. Dual-channel fit + unified 3D operator null (`N_null = 99`)
    inner = _evaluate_m3_profile_inner_on_demixed(
        cv, s_src_dmx, s_dst_dmx, ma_use, mb_use, target_mask, proposal, frozen_lm, direct_src,
        surrogate_seed=int(surrogate_seed), n_null=int(n_null),
        est_normal_sigma_vx=sig_n_est, lambda_par_vx=lam_par, run_null=True,
    )
    fit = inner["fit"]
    if not fit.get("valid", False):
        return _emit_abstain(
            str(fit.get("reason", "ABSTAIN_OUTWARD_FIT_INVALID")), [str(fit.get("reason", "FIT_INVALID"))], sc_b,
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_all,
            ident_assump="monotone_stencil_averaged_two_layer_transition", fit_exec=False,
            profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )
    sc_b["n_ov0"] = int(fit["n_ov0"])
    sc_b["n_channel_eval_kept"] = int(fit["n_channel_eval_kept"])
    sc_b["n_final_fitted"] = int(fit["n_final_fitted"])
    n_fit = int(fit["n_final_fitted"])
    mc_out = inner["mc_out"]

    # 8. Envelope original-ID nonrigid median bounds over EVERY admissible width in `w_adm_all`!
    def _nr_bounds_for_fit(fit_d: Mapping[str, Any]) -> Tuple[dict[str, Any], Optional[float], Optional[float], float, float]:
        fm_2d = fit_d["fitted_orig_mask_2d"]
        uv_f = surface_src_d0.uv_coords_um[fm_2d]
        un_f = (uv_f - frozen_lm["uv_origin_phys"]) / max(float(frozen_lm["uv_scale_phys"]), 1e-6)
        th_f = fit_d["theta_phys"]
        e_s = np.hypot(th_f[0] + th_f[2] * un_f[:, 0] + th_f[3] * un_f[:, 1], th_f[1] + th_f[4] * un_f[:, 0] + th_f[5] * un_f[:, 1])
        nb = compute_nonrigid_original_median_bounds(e_s, n_orig)
        est_f = float(fit_d["error_estimate_um"])
        c_lo, c_hi = float(fit_d["ci_lo_um"]), float(fit_d["ci_hi_um"])
        s_lo, s_hi = min(0.0, c_lo - est_f), max(0.0, c_hi - est_f)
        n_lo = max(0.0, float(nb["m_orig_min_um"]) + s_lo) if nb["strict_majority_holds"] else None
        n_hi = (float(nb["m_orig_max_um"]) + s_hi) if (nb["strict_majority_holds"] and not nb["upper_bound_is_infinite"]) else None
        return nb, n_lo, n_hi, c_lo, c_hi

    nr_hat, nr_ci_lo, nr_ci_hi, ci_lo, ci_hi = _nr_bounds_for_fit(fit)
    est_um = float(fit["error_estimate_um"])
    width_env_rows: list[dict[str, Any]] = [{
        "w_vx": w_hat, "valid": True, "n_final_fitted": n_fit, "strict_majority": strict_majority_ok(n_fit, n_orig),
        "nr_ci_lo_um": None if nr_ci_lo is None else round(nr_ci_lo, 4),
        "nr_ci_hi_um": None if nr_ci_hi is None else round(nr_ci_hi, 4),
    }]
    unexcluded_width_alt = False
    for w_c in w_adm_all:
        if abs(w_c - w_hat) < 1e-9:
            continue
        cw_c, vif_c = _stencil_demix_weights(w_c)
        if cw_c is None or vif_c > float(cfg["m3_demix_max_vif_for_identifiable"]):
            unexcluded_width_alt = True
            flags.append("ADMISSIBLE_WIDTH_ALTERNATIVE_UNEXCLUDED")
            width_env_rows.append({"w_vx": w_c, "valid": False, "reason": "VIF_EXCEEDED"})
            continue
        sc_c, sd_c, lac, lbc = _build_dmx(cw_c)
        if min(float(np.var(lac[ma_use])), float(np.var(lbc[mb_use]))) / max(vif_c * bg_var, 1e-12) < float(cfg["m3_demix_min_snr"]):
            unexcluded_width_alt = True
            flags.append("ADMISSIBLE_WIDTH_ALTERNATIVE_UNEXCLUDED")
            width_env_rows.append({"w_vx": w_c, "valid": False, "reason": "LOW_DEMIXED_SNR"})
            continue
        fc = _compute_common_coord_dual_channel_fit_and_ci_v108(
            cv, sc_c, sd_c, target_mask, proposal, ma_use, mb_use, frozen_lm,
            ci_seed=int(surrogate_seed) + int(round(w_c * 100)), direct_sign_src=direct_src, n_boot=16,
        )
        if (not fc.get("valid", False)) or (not strict_majority_ok(int(fc.get("n_final_fitted", 0)), n_orig)):
            unexcluded_width_alt = True
            flags.append("ADMISSIBLE_WIDTH_ALTERNATIVE_UNEXCLUDED")
            width_env_rows.append({"w_vx": w_c, "valid": False, "reason": str(fc.get("reason", "FIT_INVALID_OR_NO_MAJORITY"))})
            continue
        _, n_lo_c, n_hi_c, c_lo_c, c_hi_c = _nr_bounds_for_fit(fc)
        if n_lo_c is None or n_hi_c is None:
            unexcluded_width_alt = True
            flags.append("ADMISSIBLE_WIDTH_ALTERNATIVE_UNEXCLUDED")
            width_env_rows.append({"w_vx": w_c, "valid": False, "reason": "INFINITE_NONRIGID_BOUND"})
            continue
        ci_lo = min(ci_lo, c_lo_c)
        ci_hi = max(ci_hi, c_hi_c)
        if nr_ci_lo is not None:
            nr_ci_lo = min(nr_ci_lo, n_lo_c)
        if nr_ci_hi is not None:
            nr_ci_hi = max(nr_ci_hi, n_hi_c)
        width_env_rows.append({
            "w_vx": w_c, "valid": True, "n_final_fitted": int(fc["n_final_fitted"]), "strict_majority": True,
            "nr_ci_lo_um": round(n_lo_c, 4), "nr_ci_hi_um": round(n_hi_c, 4),
        })

    # 9. Priority 1 Repair: Physical-anchor total-map inverse check (`B(G(u))` vs `A(F^{-1}(G(u)))`)!
    th = fit["theta_phys"]
    phys_anchor = check_physical_anchor_total_map_consistency(
        la_hat, lb_hat, ma_use, mb_use, s_src_dmx, s_dst_dmx, proposal, dst_rc_perp,
        orig_geom, n_orig, th, frozen_lm["uv_origin_phys"], float(frozen_lm["uv_scale_phys"]),
        vif_hat * bg_var, lambda_par_vx=lam_par, min_joint_pixels=min_j, cfg=cfg,
    )
    # Retain proposal-anchored audit strictly as descriptive comparator telemetry
    static_audit_prop = _check_static_common_layer_odd_consistency(
        la_hat, lb_hat, ma_use, mb_use, s_src_dmx, s_dst_dmx, proposal, orig_elig & direct_src,
        th, frozen_lm["uv_origin_phys"], float(frozen_lm["uv_scale_phys"]), vif_hat * bg_var,
    )

    # 10. Two-axis gradient & competing-mode check + 99-draw phase-marginal gate
    win_ch = fit["win"]
    bg_g_dmx = (vif_hat * bg_var) * (_exact_dog_grad_noise_factor(float(s_src_dmx.sample_pitch_um)) if fit["winning_channel"] == "dog" else 2.0)
    axis_audit = check_two_axis_info_and_competing_modes(
        win_ch["surf"]["field_src"], win_ch["surf"]["field_dst"],
        win_ch["surf"]["eval_mask_src"] & orig_elig, win_ch["surf"]["valid_dst"],
        s_dst_dmx.uv_to_rc, s_src_dmx.uv_coords_um, proposal,
        sample_pitch_um=float(s_src_dmx.sample_pitch_um),
        est_err_um=est_um, est_ci_lo_um=ci_lo, est_ci_hi_um=ci_hi, bg_grad_var_per_axis=bg_g_dmx,
    )
    sv_win = _precompute_vectorized_shifts(win_ch["surf"], s_dst_dmx)
    ph_gate = _compute_phase_marginal_gate_99(
        cv, win_ch["surf"]["field_src"], win_ch["surf"]["field_dst"], win_ch["surf"]["eval_mask_src"],
        sv_win, len(win_ch["surf"]["offsets_1d"]), surrogate_seed=int(surrogate_seed), r_obs=float(win_ch["r_quad"]), n_draws=FROZEN_N_NULL_10_10,
    )

    if not strict_majority_ok(n_fit, n_orig): flags.append("NOT_STRICT_MAJORITY_ORIGINAL_LANDMARKS")
    if float(fit["n_eff"]) < float(cfg["m3_min_n_eff"]): flags.append("LOW_EFFECTIVE_DOF")
    if bool(fit["peak_censored"]): flags.append("CENSORED_BOUNDARY_PEAK")
    if not bool((ci_lo - 1e-6) <= est_um <= (ci_hi + 1e-6)): flags.append("CI_POINT_NOT_NATURALLY_INCLUDED")
    if mc_out["mc_straddles_alpha"]: flags.append("NULL_MC_UNCERTAINTY_STRADDLES_ALPHA")
    if (not mc_out["rejects_with_mc_margin"]) or (mc_out["q95"] is None) or (float(fit["t_joint_obs"]) < float(mc_out["q95"]) + float(cfg["m3_op_null_excess_margin"])): flags.append("OP_NULL_NOT_REJECTED")
    if float(ph_gate["p_hat"]) > float(cfg["alpha_exist"]): flags.append("PHASE_MARGINAL_GATE_NOT_REJECTED")
    if float(fit["sidelobe_delta_ll"]) < float(cfg["m3_min_sidelobe_ll"]) or float(fit["crlb_max_um"]) > float(cfg["exp_a4_max_crlb_um"]): flags.append("PERIODIC_OR_APERTURE_AMBIGUITY")
    if (not phys_anchor["checked"]) or (not phys_anchor["consistent"]): flags.append(str(phys_anchor["outcome"]))
    if not axis_audit["identifiable"]: flags.append(axis_audit["reason"])

    if "NOT_STRICT_MAJORITY_ORIGINAL_LANDMARKS" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"
    elif "LOW_EFFECTIVE_DOF" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_LOW_EFFECTIVE_DOF"
    elif unexcluded_width_alt:
        verdict, reason = "ABSTAIN", "ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED"
    elif not phys_anchor["checked"]:
        verdict, reason = "ABSTAIN", "ABSTAIN_PHYSICAL_ANCHOR_UNCHECKED_OR_DEGENERATE"
    elif not phys_anchor["consistent"]:
        verdict = "ABSTAIN"
        reason = (
            "ABSTAIN_PHYSICAL_ANCHOR_WEAK_DIFF_IDENTITY_CLOSED"
            if phys_anchor["outcome"] == "WEAK_OR_NOISE_ONLY_PHYSICAL_DIFFERENCE_IDENTITY_CLOSED"
            else "ABSTAIN_PHYSICAL_ANCHOR_STATIC_COMMON_UNEXPLAINED"
        )
    elif not axis_audit["identifiable"]:
        verdict, reason = "ABSTAIN", "ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE"
    elif "CENSORED_BOUNDARY_PEAK" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_CENSORED_BOUNDARY_PEAK"
    elif "CI_POINT_NOT_NATURALLY_INCLUDED" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_CI_POINT_ENVELOPE_INCONSISTENT"
    elif "NULL_MC_UNCERTAINTY_STRADDLES_ALPHA" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA"
    elif "OP_NULL_NOT_REJECTED" in flags or "PHASE_MARGINAL_GATE_NOT_REJECTED" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_NULL_NOT_REJECTED"
    elif "PERIODIC_OR_APERTURE_AMBIGUITY" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY"
    elif nr_ci_lo is not None and nr_ci_lo > SYNTH_TRUTH_TOL_UM:
        if float(fit["r_peak_win"]) >= float(cfg["m3_min_r_peak_contradict"]):
            verdict, reason = "CONTRADICT", "CONTRADICT_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED"
        else:
            flags.append("WEAK_DISPLACED_PEAK")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_WEAK_UNIDENTIFIABLE_DISPLACED_PEAK"
    elif nr_ci_hi is not None and nr_ci_hi <= SYNTH_TRUTH_TOL_UM:
        if not (math.isfinite(float(fit["r0_win"])) and float(fit["r0_win"]) >= float(cfg["m3_min_r0_support"])):
            flags.append("LOW_PROPOSAL_CORR")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_LOW_PROPOSAL_CORR"
        else:
            verdict, reason = "SUPPORT", "SUPPORTED_OUTWARD_PHYSICAL_ANCHOR_CERTIFIED"
    else:
        if ci_hi <= SYNTH_TRUTH_TOL_UM or ci_lo > SYNTH_TRUTH_TOL_UM:
            flags.append("NONRIGID_MISSING_LANDMARK_STRADDLES_25UM")
            verdict, reason = "ABSTAIN", "ABSTAIN_NONRIGID_MISSING_LANDMARK_MEDIAN_STRADDLES_25UM"
        else:
            flags.append("CI_STRADDLES_TOLERANCE")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE"

    rec = {
        "arm_available": True,
        "verdict": verdict,
        "reason": reason,
        "failure_flags": sorted(set(flags)),
        "calibrated_score": round(float(1.0 - mc_out["p_hat"]) if verdict == "SUPPORT" else 0.0, 6),
        "error_estimate_um": round(est_um, 4),
        "error_estimate_extrapolated_full_orig_um": round(float(fit["error_estimate_extrapolated_full_orig_um"]), 4),
        "nonrigid_orig_median_min_um": nr_hat["m_orig_min_um"],
        "nonrigid_orig_median_max_um": nr_hat["m_orig_max_um"],
        "nonrigid_orig_ci_low_um": None if nr_ci_lo is None else round(nr_ci_lo, 4),
        "nonrigid_orig_ci_high_um": None if nr_ci_hi is None else round(nr_ci_hi, 4),
        "width_envelope_table": width_env_rows,
        "is_extrapolated_across_missing_landmarks": bool(n_fit < n_orig),
        "error_ci_low_um": round(ci_lo, 4),
        "error_ci_high_um": round(ci_hi, 4),
        "point_naturally_inside_unclamped_ci": bool((ci_lo - 1e-6) <= est_um <= (ci_hi + 1e-6)),
        "winning_channel": fit["winning_channel"],
        "winning_model": fit["winning_model"],
        "corr_at_proposal": round(float(fit["r0_win"]), 6),
        "corr_peak": round(float(fit["r_peak_win"]), 6),
        "voter_count_at_proposal": int(fit["n_ov0"]),
        "n_target_raw": n_target_raw,
        "n_original_eligible": n_orig,
        "n_direct_sign_kept": int(sc_b["n_direct_sign_kept"]),
        "n_geom0_kept": int(sc_b["n_geom0_kept"]),
        "n_outer_sampled_kept": int(sc_b["n_outer_sampled_kept"]),
        "n_s1_disjoint_proposal": int(sc_b["n_s1_disjoint_proposal"]),
        "n_s1_disjoint_normal": int(sc_b["n_s1_disjoint_normal"]),
        "n_ray_continuity_kept": int(sc_b["n_ray_continuity_kept"]),
        "n_ray_continuity_normal_kept": int(sc_b["n_ray_continuity_normal_kept"]),
        "n_channel_eval_kept": int(sc_b["n_channel_eval_kept"]),
        "n_final_fitted": n_fit,
        "lost_from_original_frac": round(float(max(0, n_orig - n_fit) / max(n_orig, 1)), 6),
        "n_many_to_one_sign_conflicts_dst": int(sc_b["n_many_to_one_conflicts_dst"]),
        "n_halo_only_src": int(sc_b["n_halo_only_src"]),
        "halo_dog_weight_fraction_on_voters": compute_halo_dog_weight_fraction(direct_src, signs["halo_only_src"], fit["dog_surf"]["eval_mask_src"], float(s_src_dmx.sample_pitch_um)),
        "src_dmx_footprint_sha256": hash_array_sha256(s_src_dmx.footprint.voxels_for_mask(ma_use)),
        "dst_dmx_footprint_sha256": hash_array_sha256(s_dst_dmx.footprint.voxels_for_mask(mb_use)),
        "n_eff": round(float(fit["n_eff"]), 4),
        "p_out_op_null": mc_out["p_hat"],
        "p_out_op_null_mc_upper95": mc_out["p_mc_upper95"],
        "op_null_n_draws": mc_out["n_null"],
        "phase_gate_n_draws": ph_gate["n_draws"],
        "profile_summary": prof_summary,
        "diag_vs_joint_cov_audit": cov_audit,
        "static_common_audit": static_audit_prop,
        "physical_anchor_audit": phys_anchor,
        "axis_and_mode_audit": axis_audit,
        "nonrigid_bounds_audit": nr_hat,
        "ray_filter_telemetry": ray_tel,
        "nuisance_audit": nuis,
        "surrogate_seed": int(surrogate_seed),
    }
    return _attach_universal_exit_contract(
        rec,
        method_name="exp1010_m3_physical_anchor_shadow",
        common_texture_only_flag=False,
        pure_even_no_diff=False,
        n_stations_total=n_st,
        n_outer_stations=n_out_st,
        admissible_width_set=w_adm_all,
        identifiability_assumption="physical_normal_total_map_inverse_and_full_width_envelope",
        fit_executed=True,
    )


# =============================================================================
# 3. PROPOSAL-CROSSED FLAT & CURVED REGRESSION BATTERY + SLAB M2 LEAKAGE AUDIT
# =============================================================================


def _flat_world_worker_1010(args: Tuple[int, int]) -> Tuple[list[dict[str, Any]], dict[str, str]]:
    """Worker evaluating ONE exposed flat world across all 7 materials x signed offsets x 2 dirs."""
    j, n_null = args
    cv = load_coscientist_verifier_readonly()
    pitch = (8.640, 9.362)[j % 2]
    nz, n_xy, mid, dz = 12, 136, 5.5, 0.85
    rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
    a = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    b = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    c_tex = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
    e = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
    dv_uv = np.array([dv[1], dv[0]], dtype=np.float64)
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
    e_corr = _generate_correlated_3d_noise((nz, n_xy, n_xy), sigma_vx=1.6, std=0.55, rng=rng["noise_2"])
    yy_p, xx_p = np.meshgrid(np.arange(n_xy) * pitch, np.arange(n_xy) * pitch, indexing="ij")
    per28 = np.sin(2.0 * math.pi * xx_p / 28.0) + np.sin(2.0 * math.pi * yy_p / 28.0)
    per28 = per28 / max(float(np.std(per28)), 1e-6)

    mix_ab = (1.0 - p_z) * a + p_z * b
    mix_v18 = (1.0 - p_z) * a + p_z * t18
    materials = [
        ("common80_var_unrel_w0.55", "NO_CORRESPONDENCE", math.sqrt(0.8) * c_tex + math.sqrt(0.2) * mix_ab + e),
        ("common80_amp_unrel_w0.55", "NO_CORRESPONDENCE", 0.8 * c_tex + 0.2 * mix_ab + e),
        ("corr_noise_common80_var_unrel", "NO_CORRESPONDENCE", math.sqrt(0.8) * c_tex + math.sqrt(0.2) * mix_ab + e_corr),
        ("correlated_3d_noise_only", "PURE_NOISE_NULL", e_corr),
        ("periodic_2d_lambda28", "AMBIGUOUS_UNIDENTIFIABLE", np.broadcast_to(per28, (nz, n_xy, n_xy)) + e),
        ("disjoint_unrelated_w0.55", "NO_CORRESPONDENCE", mix_ab + e),
        ("known_shift_valid18_w0.55", "SHIFTED_18", mix_v18 + e),
    ]

    # Exact Ada offsets (0, +-one_pitch_x, +-12.5, +-18, +-23, +-25, +-27, +-34) + exact residual boundary probes (-5, -7, -9) on valid18
    base_offsets: list[Tuple[str, float, np.ndarray]] = [
        ("off_0", 0.0, np.zeros(2, dtype=np.float64)),
        ("off_+1pitch_x", pitch, np.array([pitch, 0.0], dtype=np.float64)),
        ("off_-1pitch_x", -pitch, np.array([-pitch, 0.0], dtype=np.float64)),
    ]
    for mag in (12.5, 18.0, 23.0, 25.0, 27.0, 34.0):
        base_offsets.append((f"off_+{mag:g}", mag, mag * dv_uv))
        base_offsets.append((f"off_-{mag:g}", -mag, -mag * dv_uv))

    valid18_extra: list[Tuple[str, float, np.ndarray]] = [
        ("off_-16_ada_wrong34", -16.0, -16.0 * dv_uv),
        ("off_-5_res23", -5.0, -5.0 * dv_uv),
        ("off_-7_res25_exact", -7.0, -7.0 * dv_uv),
        ("off_-9_res27", -9.0, -9.0 * dv_uv),
    ]

    sd = int(rng["surrogate_seed_int"])
    ent = [int(x) for x in rng["entropy_tuple"]]
    vol_hashes: dict[str, str] = {}
    out_rows: list[dict[str, Any]] = []

    for mat_name, mat_cls, vol in materials:
        v_sha = hashlib.sha256(vol.tobytes()).hexdigest()
        vol_hashes[f"w{j:02d}_{mat_name}"] = v_sha
        off_list = base_offsets + (valid18_extra if mat_cls == "SHIFTED_18" else [])
        for off_lbl, off_signed, prop_uv_ab in off_list:
            for d_lbl in ("A_to_B", "B_to_A"):
                rev = (d_lbl == "B_to_A")
                vy_d = vol[::-1].copy() if rev else vol
                p_uv = (-prop_uv_ab) if rev else prop_uv_ab
                true_shift_uv = (-18.0 * dv_uv) if rev else (18.0 * dv_uv)
                if mat_cls == "SHIFTED_18":
                    err_u = round(float(np.linalg.norm(true_shift_uv - p_uv)), 6)
                    if abs(err_u - SYNTH_TRUTH_TOL_UM) <= 1e-4:
                        tt = "EXACT_BOUNDARY_25UM"
                    else:
                        tt = "CORRECT" if err_u < SYNTH_TRUTH_TOL_UM else "WRONG"
                else:
                    err_u = None
                    tt = mat_cls

                prop_d = cv.ProposalFit(d_lbl, np.eye(2), p_uv.astype(np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
                sa = cv._build_surface_grid("A", vy_d, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                sb = cv._build_surface_grid("B", vy_d, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
                vs = make_unified_dense_ray_sampler(vy_d, vy_d, pitch_um=pitch)
                sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)

                cid = f"R1010_w{j:02d}_{mat_name}_{off_lbl}_{d_lbl}"
                r_c0 = make_c0_always_abstain_record(int(np.count_nonzero(tgt)))
                r_109b = evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                r_m2 = evaluate_m2_cond_null_v108(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                r_109b_v, _ = combine_m3_with_m2_veto_v108(r_109b, r_m2, case_id=cid)
                r_109b_v["method"] = "exp109b_with_m2_veto"
                r_1010 = evaluate_exp1010_physical_anchor_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                r_1010_v, _ = combine_m3_with_m2_veto_v108(r_1010, r_m2, case_id=cid)
                r_1010_v["method"] = "exp1010_with_m2_veto"

                for arm in (r_c0, r_109b, r_m2, r_109b_v, r_1010, r_1010_v):
                    pa = arm.get("physical_anchor_audit") or {}
                    out_rows.append({
                        "block": "F1010_flat_proposal_crossed",
                        "case_id": cid,
                        "parent_source_id": f"TOY_WORLD_{j:02d}",
                        "pitch_um": pitch,
                        "material": mat_name,
                        "offset_label": off_lbl,
                        "proposal_signed_um": round(float(off_signed), 4),
                        "direction": d_lbl,
                        "volume_sha256": v_sha,
                        "intended_class": tt,
                        "realized_truth_type": tt,
                        "true_median_error_um": err_u,
                        "method": arm["method"],
                        "arm_available": bool(arm.get("arm_available", True)),
                        "verdict": arm["verdict"],
                        "reason": arm["reason"],
                        "n_original_eligible": arm.get("n_original_eligible", 0),
                        "n_final_fitted": arm.get("n_final_fitted", 0),
                        "error_estimate_um": arm.get("error_estimate_um"),
                        "error_ci_low_um": arm.get("error_ci_low_um"),
                        "error_ci_high_um": arm.get("error_ci_high_um"),
                        "nonrigid_orig_ci_low_um": arm.get("nonrigid_orig_ci_low_um"),
                        "nonrigid_orig_ci_high_um": arm.get("nonrigid_orig_ci_high_um"),
                        "physical_anchor_checked": pa.get("checked"),
                        "physical_anchor_consistent": pa.get("consistent"),
                        "physical_anchor_outcome": pa.get("outcome"),
                        "entropy_tuple": json.dumps(ent),
                        "derived_surrogate_seed": sd,
                    })
    return out_rows, vol_hashes


def _curved_parent_worker_1010(args: Tuple[int, int]) -> Tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Worker evaluating ONE curved continuous parent across Block C, gentler folds, and curved common80-var."""
    p_idx, n_null = args
    cv = load_coscientist_verifier_readonly()
    fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[p_idx % 2]
    parent_c = materialize_continuous_parent_source(experiment_ns=EXP_NS_10_9_CONTINUOUS_PARENTS, source_idx=p_idx, texture_family=fam)
    rows_out: list[dict[str, Any]] = []
    pinch_stages_out: list[dict[str, Any]] = []
    intended_realized: list[dict[str, Any]] = []

    def _run_scene_both_dirs(block: str, sc: Any, mat_lbl: str, off_lbl: str, off_signed: float, vol_override: Optional[np.ndarray] = None, prop_shift_uv: Optional[np.ndarray] = None, forced_truth_type: Optional[str] = None) -> None:
        vol_c = (sc.sig_vol + sc.noise_vol_1) if vol_override is None else vol_override
        v_sha = hashlib.sha256(vol_c.tobytes()).hexdigest()
        if vol_override is None:
            obs_ab = observe_immutable_scene(sc, "common_noise_volume")
        else:
            sc_ov = dataclasses.replace(sc, sig_vol=vol_c, noise_vol_1=np.zeros_like(vol_c))
            obs_ab = observe_immutable_scene(sc_ov, "common_noise_volume")
        obs_ba = _reverse_scene_same_acquisition(sc, vol_c, float(sc.pitch_um))
        vs_c = make_unified_dense_ray_sampler(vol_c, vol_c, pitch_um=float(sc.pitch_um))

        for d_lbl, obs_d in (("A_to_B", obs_ab), ("B_to_A", obs_ba)):
            prop_d = obs_d["proposal"]
            tgt = obs_d["target_mask"]
            ma_b, mb_b = obs_d["buffered_src_mask"], obs_d["buffered_dst_mask"]
            if prop_shift_uv is not None:
                sh_v = (-prop_shift_uv) if d_lbl == "B_to_A" else prop_shift_uv
                prop_d = dataclasses.replace(prop_d, trans_um=np.asarray(prop_d.trans_um, dtype=np.float64) + sh_v)
                _, ma_b, mb_b = trace_buffered_target_evaluation_voxels(obs_d["surface_src"], obs_d["surface_dst"], tgt, prop_d)
            sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs_c, obs_d["surface_src"], obs_d["surface_dst"])
            tt = forced_truth_type if forced_truth_type is not None else obs_d["truth"]["truth_type"]
            err_t = None if forced_truth_type is not None else obs_d["truth"]["true_median_error_um"]
            cid = f"{sc.scene_id}_{off_lbl}_{d_lbl}"

            r_c0 = make_c0_always_abstain_record(int(np.count_nonzero(tgt)))
            r_109b = evaluate_exp109b_repaired_geom_shadow(vs_c, sa0, sb0, tgt, prop_d, surrogate_seed=sc.surrogate_seed, src_buffered_mask=ma_b, dst_buffered_mask=mb_b, n_null=n_null)
            r_m2 = evaluate_m2_cond_null_v108(vs_c, sa0, sb0, tgt, prop_d, surrogate_seed=sc.surrogate_seed, src_buffered_mask=ma_b, dst_buffered_mask=mb_b, n_null=n_null)
            r_109b_v, _ = combine_m3_with_m2_veto_v108(r_109b, r_m2, case_id=cid)
            r_109b_v["method"] = "exp109b_with_m2_veto"
            r_1010 = evaluate_exp1010_physical_anchor_shadow(vs_c, sa0, sb0, tgt, prop_d, surrogate_seed=sc.surrogate_seed, src_buffered_mask=ma_b, dst_buffered_mask=mb_b, n_null=n_null)
            r_1010_v, _ = combine_m3_with_m2_veto_v108(r_1010, r_m2, case_id=cid)
            r_1010_v["method"] = "exp1010_with_m2_veto"

            intended_realized.append({
                "block": block, "parent_source_id": sc.parent_source_id, "scene_id": sc.scene_id,
                "material": mat_lbl, "direction": d_lbl, "intended_class": sc.intended_variant,
                "realized_truth_type": tt, "true_median_error_um": err_t,
                "exp1010_verdict": r_1010["verdict"], "exp1010_reason": r_1010["reason"],
            })
            if "pinch" in mat_lbl:
                pinch_stages_out.append({
                    "parent_idx": p_idx, "material": mat_lbl, "direction": d_lbl,
                    "realized_truth_type": tt, "true_median_error_um": err_t,
                    "n_original_eligible": r_1010["n_original_eligible"],
                    "n_direct_sign_kept": r_1010["n_direct_sign_kept"],
                    "n_geom0_kept": r_1010["n_geom0_kept"],
                    "n_outer_sampled_kept": r_1010["n_outer_sampled_kept"],
                    "n_s1_disjoint_proposal": r_1010["n_s1_disjoint_proposal"],
                    "n_s1_disjoint_normal": r_1010["n_s1_disjoint_normal"],
                    "n_ray_continuity_kept": r_1010["n_ray_continuity_kept"],
                    "n_ray_continuity_normal_kept": r_1010["n_ray_continuity_normal_kept"],
                    "ray_filter_telemetry": r_1010.get("ray_filter_telemetry"),
                    "exp1010_verdict": r_1010["verdict"], "exp1010_reason": r_1010["reason"],
                })
            for arm in (r_c0, r_109b, r_m2, r_109b_v, r_1010, r_1010_v):
                pa = arm.get("physical_anchor_audit") or {}
                rows_out.append({
                    "block": block,
                    "case_id": cid,
                    "parent_source_id": sc.parent_source_id,
                    "pitch_um": float(sc.pitch_um),
                    "material": mat_lbl,
                    "offset_label": off_lbl,
                    "proposal_signed_um": round(float(off_signed), 4),
                    "direction": d_lbl,
                    "volume_sha256": v_sha,
                    "intended_class": sc.intended_variant,
                    "realized_truth_type": tt,
                    "true_median_error_um": err_t,
                    "method": arm["method"],
                    "arm_available": bool(arm.get("arm_available", True)),
                    "verdict": arm["verdict"],
                    "reason": arm["reason"],
                    "n_original_eligible": arm.get("n_original_eligible", 0),
                    "n_final_fitted": arm.get("n_final_fitted", 0),
                    "error_estimate_um": arm.get("error_estimate_um"),
                    "error_ci_low_um": arm.get("error_ci_low_um"),
                    "error_ci_high_um": arm.get("error_ci_high_um"),
                    "nonrigid_orig_ci_low_um": arm.get("nonrigid_orig_ci_low_um"),
                    "nonrigid_orig_ci_high_um": arm.get("nonrigid_orig_ci_high_um"),
                    "physical_anchor_checked": pa.get("checked"),
                    "physical_anchor_consistent": pa.get("consistent"),
                    "physical_anchor_outcome": pa.get("outcome"),
                    "entropy_tuple": json.dumps([int(x) for x in sc.entropy_tuple]),
                    "derived_surrogate_seed": int(sc.surrogate_seed),
                })

    # 1. Original Block C (exact pinned scenes, now running ALL 6 arms including vetoes!)
    orig_cells = [
        (0, 8.640, "separated_dz2p50", 0.0, "CORRECT", 18.0, False, 1.00, "blockC_separated_CORRECT"),
        (1, 9.362, "separated_dz2p50", 0.0, "NO_CORRESPONDENCE", 0.0, True, 1.00, "blockC_separated_UNREL"),
        (2, 8.640, "tilted_partial_overlap", 0.0, "CORRECT", 18.0, False, 1.08, "blockC_tilted_spb108_CORRECT"),
        (3, 9.362, "asymmetric_pinch_fold", 14.0, "WRONG", 34.0, False, 1.00, "blockC_pinch14_WRONG"),
    ]
    for cid_i, pitch, og, fz, intend, jmp, is_u, spb, mlbl in orig_cells:
        ta_g, tu_g = _resample_continuous_parent_to_pitch(parent_c, pitch)
        sc = materialize_immutable_3d_scene(
            scene_id=f"{parent_c.parent_source_id}_c{cid_i:02d}_{og}_{intend}",
            experiment_ns=EXP_NS_10_9_CONTINUOUS_PARENTS, source_id=p_idx, cell_id=cid_i,
            parent_source_id=parent_c.parent_source_id, regime=f"cparent_{og}", intended_variant=intend,
            texture_family=parent_c.texture_family, overlap_geom=og, pitch_um=pitch, direction="A_to_B",
            target_shape="disk", target_radius_um=95.0, jump_um=jmp, is_unrelated=is_u, is_pure_noise=False,
            noise_std=0.40, bg_rot_rad=parent_c.bg_rot_rad, bg_warp_amp_um=parent_c.bg_warp_amp_um,
            local_rot_rad=math.radians(7.0 if p_idx % 2 == 0 else -7.0), local_shear=(0.05 if p_idx % 2 == 0 else -0.05),
            sample_pitch_b_factor=spb, fold_z_amp_um=(fz if p_idx % 2 == 0 else -fz),
            fold_lat_amp_um=0.0, gap_frac=0.0, pre_sampled_textures=(ta_g, tu_g),
            fixed_bg_params={"bg_trans": parent_c.bg_trans, "jump_dir": parent_c.jump_dir, "shape_ang": parent_c.shape_ang},
        )
        _run_scene_both_dirs("C1010_curved_blockC", sc, mlbl, "native_surr_prop", 0.0)

    # 2. Paired gentler curvature series (`±3.5 um` and `±7.0 um`, BOTH CORRECT & WRONG on same exposed surfaces!)
    gentle_cells = [
        (10, 9.362, 3.5, "CORRECT", 18.0, "gentle_pinch3p5_CORRECT"),
        (11, 9.362, 3.5, "WRONG", 34.0, "gentle_pinch3p5_WRONG"),
        (12, 9.362, 7.0, "CORRECT", 18.0, "gentle_pinch7p0_CORRECT"),
        (13, 9.362, 7.0, "WRONG", 34.0, "gentle_pinch7p0_WRONG"),
    ]
    for cid_i, pitch, fz, intend, jmp, mlbl in gentle_cells:
        ta_g, tu_g = _resample_continuous_parent_to_pitch(parent_c, pitch)
        sc = materialize_immutable_3d_scene(
            scene_id=f"{parent_c.parent_source_id}_g{cid_i:02d}_pinch{fz:g}_{intend}",
            experiment_ns=EXP_NS_10_10_CURVED_GENTLE, source_id=p_idx, cell_id=cid_i,
            parent_source_id=parent_c.parent_source_id, regime="cparent_asymmetric_pinch_fold", intended_variant=intend,
            texture_family=parent_c.texture_family, overlap_geom="asymmetric_pinch_fold", pitch_um=pitch, direction="A_to_B",
            target_shape="disk", target_radius_um=95.0, jump_um=jmp, is_unrelated=False, is_pure_noise=False,
            noise_std=0.40, bg_rot_rad=parent_c.bg_rot_rad, bg_warp_amp_um=parent_c.bg_warp_amp_um,
            local_rot_rad=math.radians(7.0 if p_idx % 2 == 0 else -7.0), local_shear=(0.05 if p_idx % 2 == 0 else -0.05),
            sample_pitch_b_factor=1.00, fold_z_amp_um=(fz if p_idx % 2 == 0 else -fz),
            fold_lat_amp_um=0.0, gap_frac=0.0, pre_sampled_textures=(ta_g, tu_g),
            fixed_bg_params={"bg_trans": parent_c.bg_trans, "jump_dir": parent_c.jump_dir, "shape_ang": parent_c.shape_ang},
        )
        _run_scene_both_dirs("C1010_gentler_pinch_series", sc, mlbl, "native_surr_prop", 0.0)

    # 3. Curved static-common80-variance x proposal stress test on tilted unmatched-grid (`spb=1.08`)!
    pitch_cc = 8.640 if p_idx % 2 == 0 else 9.362
    ta_g, tu_g = _resample_continuous_parent_to_pitch(parent_c, pitch_cc)
    sc_u = materialize_immutable_3d_scene(
        scene_id=f"{parent_c.parent_source_id}_curved_common80_var",
        experiment_ns=EXP_NS_10_10_CURVED_GENTLE, source_id=p_idx, cell_id=20,
        parent_source_id=parent_c.parent_source_id, regime="cparent_tilted_partial_overlap", intended_variant="NO_CORRESPONDENCE",
        texture_family=parent_c.texture_family, overlap_geom="tilted_partial_overlap", pitch_um=pitch_cc, direction="A_to_B",
        target_shape="disk", target_radius_um=95.0, jump_um=0.0, is_unrelated=True, is_pure_noise=False,
        noise_std=0.40, bg_rot_rad=parent_c.bg_rot_rad, bg_warp_amp_um=parent_c.bg_warp_amp_um,
        local_rot_rad=math.radians(7.0 if p_idx % 2 == 0 else -7.0), local_shear=(0.05 if p_idx % 2 == 0 else -0.05),
        sample_pitch_b_factor=1.08, fold_z_amp_um=0.0, fold_lat_amp_um=0.0, gap_frac=0.0,
        pre_sampled_textures=(ta_g, tu_g),
        fixed_bg_params={"bg_trans": parent_c.bg_trans, "jump_dir": parent_c.jump_dir, "shape_ang": parent_c.shape_ang},
    )
    rng_cc = spawn_role_rngs_10_10(EXP_NS_10_10_CURVED_GENTLE, source_id=p_idx, cell_id=20)
    nz_c, ny_c, nx_c = sc_u.sig_vol.shape
    c_2d = cv._generate_2d_texture_field(rng_cc["common"], fam, ny_c, nx_c, pitch_cc, fiber_angle_rad=float(rng_cc["common"].uniform(0, math.pi)))
    vol_cc = math.sqrt(0.8) * np.broadcast_to(c_2d[None, :, :], (nz_c, ny_c, nx_c)) + math.sqrt(0.2) * sc_u.sig_vol + sc_u.noise_vol_1
    for off_c in (0.0, 12.5, 18.0, 34.0):
        sh_uv = np.array([off_c, 0.0], dtype=np.float64)
        _run_scene_both_dirs("C1010_curved_common80_proposal_stress", sc_u, "curved_tilted_spb108_common80_var", f"shift_+{off_c:g}x", off_c, vol_override=vol_cc, prop_shift_uv=sh_uv, forced_truth_type="NO_CORRESPONDENCE")

    return rows_out, pinch_stages_out, intended_realized


def run_round10_10_proposal_crossed_battery(*, n_null: int = FROZEN_N_NULL_10_10, max_workers: int = 4) -> dict[str, Any]:
    """Full Priority 1 Item 3 flat + curved proposal-crossed battery with deterministic parallelism."""
    flat_rows: list[dict[str, Any]] = []
    vol_hashes: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=int(max_workers)) as pool:
        futs = [pool.submit(_flat_world_worker_1010, (j, int(n_null))) for j in range(8)]
        for fut in as_completed(futs):
            r_j, h_j = fut.result()
            flat_rows.extend(r_j)
            vol_hashes.update(h_j)
    flat_rows.sort(key=lambda r: (r["parent_source_id"], r["material"], r["offset_label"], r["direction"], r["method"]))

    curved_rows: list[dict[str, Any]] = []
    pinch_stages: list[dict[str, Any]] = []
    intended_realized: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=int(max_workers)) as pool:
        futs_c = [pool.submit(_curved_parent_worker_1010, (p_idx, int(n_null))) for p_idx in range(4)]
        for fut in as_completed(futs_c):
            rc, ps, ir = fut.result()
            curved_rows.extend(rc)
            pinch_stages.extend(ps)
            intended_realized.extend(ir)
    curved_rows.sort(key=lambda r: (r["block"], r["parent_source_id"], r["material"], r["offset_label"], r["direction"], r["method"]))
    pinch_stages.sort(key=lambda r: (r["parent_idx"], r["material"], r["direction"]))

    all_rows = flat_rows + curved_rows
    # Assert fixed volume hash within every (parent, material) group!
    by_pm: dict[Tuple[str, str], set[str]] = {}
    for r in all_rows:
        by_pm.setdefault((r["parent_source_id"], r["material"]), set()).add(r["volume_sha256"])
    assert all(len(v) == 1 for v in by_pm.values()), "Volume hash drifted across proposals!"

    # Separate failure ledgers per arm
    failures_by_arm: dict[str, list[dict[str, Any]]] = {m: [] for m in ROUND10_10_ARMS_ORDER}
    for r in all_rows:
        tt = r["realized_truth_type"]
        v = r["verdict"]
        bad = (v == "SUPPORT" and tt != "CORRECT") or (v == "CONTRADICT" and tt != "WRONG")
        if bad:
            failures_by_arm[r["method"]].append({
                "block": r["block"], "case_id": r["case_id"], "parent_source_id": r["parent_source_id"],
                "material": r["material"], "offset_label": r["offset_label"], "direction": r["direction"],
                "truth": tt, "verdict": v, "reason": r["reason"],
            })

    # Verify exact reproduction of Ada's 14 benchmark errors on `exp109b` & 0 on `exp1010` + 34/34 valid18 preserved!
    ada_neg_offs = {"off_0", "off_+1pitch_x", "off_+12.5", "off_+18", "off_+34"}
    ada_pos_offs = {"off_0", "off_+18", "off_-16_ada_wrong34"}
    ada_bench: dict[str, dict[str, int]] = {}
    for m in ("exp109b_m3_repaired_geom_shadow", "exp1010_m3_physical_anchor_shadow", "exp1010_with_m2_veto"):
        sub_neg = [r for r in flat_rows if r["method"] == m and r["material"] == "common80_var_unrel_w0.55" and r["offset_label"] in ada_neg_offs]
        sub_pos = [r for r in flat_rows if r["method"] == m and r["material"] == "known_shift_valid18_w0.55" and r["offset_label"] in ada_pos_offs]
        ada_bench[m] = {
            "neg_n": len(sub_neg),
            "neg_false_support": sum(1 for r in sub_neg if r["verdict"] == "SUPPORT"),
            "neg_false_contradict": sum(1 for r in sub_neg if r["verdict"] == "CONTRADICT"),
            "neg_abstain": sum(1 for r in sub_neg if r["verdict"] == "ABSTAIN"),
            "pos_n": len(sub_pos),
            "pos_correct_support": sum(1 for r in sub_pos if r["verdict"] == "SUPPORT" and r["realized_truth_type"] == "CORRECT"),
            "pos_correct_contradict": sum(1 for r in sub_pos if r["verdict"] == "CONTRADICT" and r["realized_truth_type"] == "WRONG"),
            "pos_abstain": sum(1 for r in sub_pos if r["verdict"] == "ABSTAIN"),
            "pos_false_decisions": sum(1 for r in sub_pos if (r["verdict"] == "SUPPORT" and r["realized_truth_type"] != "CORRECT") or (r["verdict"] == "CONTRADICT" and r["realized_truth_type"] != "WRONG")),
        }

    # Summary by arm & CI coverage (both error_ci and nonrigid_orig_ci!)
    by_arm_summary: dict[str, Any] = {}
    for m in ROUND10_10_ARMS_ORDER:
        sub = [r for r in all_rows if r["method"] == m]
        def _cov(lo_k: str, hi_k: str) -> dict[str, str]:
            el = [r for r in sub if r[lo_k] is not None and r[hi_k] is not None and r["true_median_error_um"] is not None]
            dc = [r for r in el if r["verdict"] in ("SUPPORT", "CONTRADICT")]
            return {
                "eligible": f"{sum(1 for r in el if float(r[lo_k]) <= float(r['true_median_error_um']) <= float(r[hi_k]))}/{len(el)}",
                "decided": f"{sum(1 for r in dc if float(r[lo_k]) <= float(r['true_median_error_um']) <= float(r[hi_k]))}/{len(dc)}",
            }
        by_arm_summary[m] = {
            "n_rows": len(sub),
            "verdicts": dict(Counter(r["verdict"] for r in sub)),
            "n_false_decisions": len(failures_by_arm[m]),
            "n_false_supports": sum(1 for f in failures_by_arm[m] if f["verdict"] == "SUPPORT"),
            "n_false_contradicts": sum(1 for f in failures_by_arm[m] if f["verdict"] == "CONTRADICT"),
            "n_unique_parents_with_false_decision": len({f["parent_source_id"] for f in failures_by_arm[m]}),
            "error_ci_coverage": _cov("error_ci_low_um", "error_ci_high_um"),
            "nonrigid_orig_ci_coverage": _cov("nonrigid_orig_ci_low_um", "nonrigid_orig_ci_high_um"),
        }

    mat_tbl: dict[str, Any] = {}
    for mat_k in sorted({r["material"] for r in all_rows}):
        mat_tbl[mat_k] = {
            m: dict(Counter(r["verdict"] for r in all_rows if r["material"] == mat_k and r["method"] == m))
            for m in ("exp109b_m3_repaired_geom_shadow", "exp1010_m3_physical_anchor_shadow", "exp1010_with_m2_veto")
        }

    return {
        "n_rows_total": len(all_rows),
        "n_flat_rows": len(flat_rows),
        "n_curved_rows": len(curved_rows),
        "n_fixed_volume_groups_verified": len(by_pm),
        "ada_benchmark_reproduction": ada_bench,
        "by_arm_summary": by_arm_summary,
        "material_table": mat_tbl,
        "exp1010_failures_ledger": failures_by_arm["exp1010_m3_physical_anchor_shadow"] + failures_by_arm["exp1010_with_m2_veto"],
        "exp109b_failures_count": len(failures_by_arm["exp109b_m3_repaired_geom_shadow"]),
        "exp109b_failures_sample": failures_by_arm["exp109b_m3_repaired_geom_shadow"][:25],
        "zero_false_decisions_on_exp1010": len(failures_by_arm["exp1010_m3_physical_anchor_shadow"]) == 0 and len(failures_by_arm["exp1010_with_m2_veto"]) == 0,
        "pinch_stage_telemetry": pinch_stages,
        "curved_intended_vs_realized": intended_realized,
        "rows_csv": all_rows,
    }


def audit_slab_m2_fold_raw_leakage_readonly() -> dict[str, Any]:
    """Reproduce Ada's `check_slab_folds.py` diagnosis (`128/128` folds share raw columns) without modifying `round10_9`."""
    import sys as _sys

    cv = load_coscientist_verifier_readonly()

    def _taps(ext: Mapping[str, Any], y: np.ndarray, x: np.ndarray, dy: float, dx: float) -> Tuple[set[int], set[int]]:
        sy, sx = [y], [x]
        for sign in (-0.5, 0.5):
            yy, xx = y + sign * dy, x + sign * dx
            for oy in (-1, 0, 1, 2):
                ky = np.floor(yy).astype(int) + oy
                wy = _keys_cubic_kernel(yy - ky)
                for ox in (-1, 0, 1, 2):
                    kx = np.floor(xx).astype(int) + ox
                    wx = _keys_cubic_kernel(xx - kx)
                    ok = np.abs(wy * wx) > 1e-12
                    sy.append(ky[ok]); sx.append(kx[ok])
        cols = np.unique(np.concatenate(sy) * 1000 + np.concatenate(sx))
        iy, ix = cols // 1000, cols % 1000
        p = float(ext["pitch_um"])
        by = (67.5 * p + ext["sub_ay"][iy]) / p
        bx = (67.5 * p + ext["sub_ax"][ix]) / p
        raw: set[int] = set()
        for cy in (np.floor(by), np.ceil(by)):
            for cx in (np.floor(bx), np.ceil(bx)):
                ok = ((1.0 - np.abs(by - cy)) * (1.0 - np.abs(bx - cx))) > 1e-12
                raw.update((cy[ok].astype(int) * 1000 + cx[ok].astype(int)).tolist())
        return set(cols.tolist()), raw

    fn = run_cosci_m2_challenger_shadow
    # Locate the exact line inside run_cosci_m2_challenger_shadow where `oos_rs.append(rt)` runs once per fold (`tr_m`, `te_m`, `ta`, `ea` in locals)
    import inspect as _inspect
    src_lines, start_ln = _inspect.getsourcelines(fn)
    target_ln = next(start_ln + i for i, ln in enumerate(src_lines) if "oos_rs.append(rt)" in ln)

    all_folds: list[dict[str, int]] = []
    cases_checked = 0
    for j in range(8):
        pitch = (8.640, 9.362)[j % 2]
        rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
        a = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", 136, 136, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        _ = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", 136, 136, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        _ = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", 136, 136, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        e = rng["noise_1"].normal(0.0, 0.45, size=(12, 136, 136))
        ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
        dv = np.array([math.sin(ang), math.cos(ang)])
        p = (1.0 / (1.0 + np.exp(-(np.arange(12) - 5.5) / 0.55)))[:, None, None]
        v18 = (1.0 - p) * a + p * ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect") + e
        v34 = (1.0 - p) * a + p * ndi.shift(a, (34.0 / pitch) * dv, order=3, mode="reflect") + e
        ax = np.linspace(-480.0, 480.0, round(960.0 / pitch) + 1)
        disk = ax[:, None] ** 2 + ax[None, :] ** 2 <= 95.0 ** 2
        for vol_c, off in ((v18, 0.0), (v34, 0.0), (v18, 18.0), (v18, -16.0)):
            obs = {"volume": vol_c, "valid": np.ones(vol_c.shape, dtype=bool), "pitch_um": pitch, "axis_um": ax.copy(), "disk": disk.copy(), "proposal_um": tuple(dv * off)}
            ext = extract_slab_cube_repaired(obs)
            folds: list[dict[str, int]] = []

            def _extract(frame: Any, event: str, arg: Any) -> Any:
                if event == "line" and frame.f_lineno == target_ln:
                    fl = frame.f_locals
                    sets = []
                    for sel, vals_k in (("tr_m", "ta"), ("te_m", "ea")):
                        sel_y = fl["ry_b"][fl[sel]][fl[vals_k][4]]
                        sel_x = fl["rx_b"][fl[sel]][fl[vals_k][4]]
                        sets.append(_taps(ext, sel_y, sel_x, fl["dyp"], fl["dxp"]))
                    folds.append({
                        "grid_shared_cols": len(sets[0][0] & sets[1][0]),
                        "raw_shared_cols": len(sets[0][1] & sets[1][1]),
                    })
                return _extract

            def _watch(frame: Any, event: str, arg: Any) -> Any:
                return _extract if frame.f_code == fn.__code__ else None

            old_tr = _sys.gettrace()
            try:
                _sys.settrace(_watch)
                fn(obs)
            finally:
                _sys.settrace(old_tr)
            all_folds.extend(folds)
            cases_checked += 1

    return {
        "cases_checked": cases_checked,
        "folds_total": len(all_folds),
        "folds_with_shared_raw_columns": sum(1 for f in all_folds if f["raw_shared_cols"] > 0),
        "folds_with_shared_grid_columns": sum(1 for f in all_folds if f["grid_shared_cols"] > 0),
        "max_shared_raw_cols": max((f["raw_shared_cols"] for f in all_folds), default=0),
        "exclusion_decision": "Slab M1/M2 excluded from primary screen until training-only lag/nuisance fitting and empty raw-ID cross-fold intersection are implemented.",
    }


# =============================================================================
# 4. PAIRED DEPTH DIAGNOSTICS & DEDUPLICATED AIR-BLOCK LAG DECOMPOSITION
# =============================================================================


def measure_realct_12plane_availability_paired_v1010(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Refined diagnostic-only 12-plane availability: BOTH proposal & physical-normal pairing,
    separate `first_lost_majority_stage`, and mutually exclusive original-ID loss accounting!
    """
    cv = load_coscientist_verifier_readonly()
    pitch = float(vol_sampler["pitch_um"])
    vol_shape = tuple(int(x) for x in vol_sampler["vol_shape_zyx"])
    sample_fn = vol_sampler["sample_fn"]
    tissue_tau = vol_sampler.get("tissue_tau")
    fmask_s = surface_src_d0.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src_d0.valid_mask)
    fmask_d = surface_dst_d0.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst_d0.valid_mask)
    frozen_lm = freeze_original_observable_landmarks(surface_src_d0, surface_dst_d0, target_mask, proposal)
    orig_elig = frozen_lm["orig_eligible_mask_2d"]
    n_orig = int(frozen_lm["n_original_eligible"])

    signs = compute_direct_and_halo_outward_signs(surface_src_d0, surface_dst_d0, fmask_s, fmask_d, proposal, pitch_um=pitch)
    direct_src, ctx_src, ctx_dst = signs["direct_sign_src"], signs["sign_ctx_src"], signs["sign_ctx_dst"]
    n_out_s, n_out_d = signs["n_out_src_xyz"], signs["n_out_dst_xyz"]
    n_dir = int(np.count_nonzero(orig_elig & direct_src))

    rr_p, cc_p, ok_p = compute_physical_normal_dst_rc(surface_src_d0, surface_dst_d0, n_out_s, orig_elig & direct_src, dst_valid_mask=ctx_dst)
    _, geom_prop_ok, _, _ = compute_common_normal_dual_endpoint_nu(
        surface_src_d0.positions_um, surface_dst_d0.positions_um, n_out_s, n_out_d, ctx_src, ctx_dst,
        surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_elig & direct_src, pitch,
    )
    _, geom_norm_ok, _, _ = compute_common_normal_dual_endpoint_nu(
        surface_src_d0.positions_um, surface_dst_d0.positions_um, n_out_s, n_out_d, ctx_src, ctx_dst,
        surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_elig & direct_src, pitch,
        dst_rc_override=(rr_p, cc_p, ok_p),
    )

    nuis = _estimate_defensible_3d_nuisances_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, ctx_src, ctx_dst, n_hat_out_src_xyz=n_out_s, n_hat_out_dst_xyz=n_out_d
    )
    bg_std = float(nuis["bg_std"]) if nuis.get("valid", False) else 0.0
    vc_b0 = surface_dst_d0.footprint.voxels_for_mask(fmask_d)
    vc_a0 = surface_src_d0.footprint.voxels_for_mask(fmask_s)
    step_offsets = (0.0, 1.075, 2.075, 3.075, 4.075, 5.075)

    def _run_mode(use_normal: bool) -> dict[str, Any]:
        g0 = geom_norm_ok if use_normal else geom_prop_ok
        alive_s = orig_elig & direct_src & g0
        alive_d = ctx_dst.copy()
        prev_ys, prev_yd = None, None
        planes: list[dict[str, Any]] = []
        for k, d_vx in enumerate(step_offsets):
            ps = surface_src_d0.positions_um + (d_vx * pitch) * n_out_s
            pd = surface_dst_d0.positions_um + (d_vx * pitch) * n_out_d
            ys, oks, idss, wtss = sample_fn("A", ps, alive_s)
            yd, okd, idsd, wtsd = sample_fn("B", pd, alive_d)

            drop_miss_s = int(np.count_nonzero(alive_s & (~oks)))
            cur_s, cur_d = alive_s & oks, alive_d & okd
            drop_coll_s = 0
            if d_vx > 0.0:
                fp_s = cv.TrilinearFootprint(voxel_ids=idss, weights=wtss, volume_shape=vol_shape)
                fp_d = cv.TrilinearFootprint(voxel_ids=idsd, weights=wtsd, volume_shape=vol_shape)
                sh = np.intersect1d(fp_s.voxels_for_mask(cur_s), fp_d.voxels_for_mask(cur_d), assume_unique=True)
                coll_s = np.any(np.isin(idss, sh) & (idss >= 0) & (wtss > 1e-12), axis=-1) if sh.size > 0 else np.zeros_like(cur_s)
                if vc_b0.size > 0:
                    coll_s |= np.any(np.isin(idss, vc_b0) & (idss >= 0) & (wtss > 1e-12), axis=-1)
                drop_coll_s = int(np.count_nonzero(cur_s & coll_s))
                cur_s &= ~coll_s
                if sh.size > 0:
                    cur_d &= ~np.any(np.isin(idsd, sh) & (idsd >= 0) & (wtsd > 1e-12), axis=-1)
                if vc_a0.size > 0:
                    cur_d &= ~np.any(np.isin(idsd, vc_a0) & (idsd >= 0) & (wtsd > 1e-12), axis=-1)

            drop_disc_s = 0
            if prev_ys is not None and np.any(cur_s):
                _, bm, _ = _local_window_stats_2d(ys, cur_s, win_size=3)
                _, bp, _ = _local_window_stats_2d(prev_ys, cur_s, win_size=3)
                bad_s = (bm < float(tissue_tau)) if tissue_tau is not None else np.zeros_like(cur_s)
                if bg_std > 0.0:
                    bad_s |= (bm < bp - 3.5 * bg_std)
                drop_disc_s = int(np.count_nonzero(cur_s & bad_s))
                cur_s &= ~bad_s
            if prev_yd is not None and np.any(cur_d):
                _, bmd, _ = _local_window_stats_2d(yd, cur_d, win_size=3)
                _, bpd, _ = _local_window_stats_2d(prev_yd, cur_d, win_size=3)
                bad_d = (bmd < float(tissue_tau)) if tissue_tau is not None else np.zeros_like(cur_d)
                if bg_std > 0.0:
                    bad_d |= (bmd < bpd - 3.5 * bg_std)
                cur_d &= ~bad_d

            # Mutually exclusive destination loss: separate out-of-bounds/clip vs prior destination mask loss!
            all_b_true = np.ones_like(cur_d, dtype=bool)
            if use_normal:
                _, ok_b_inbounds, _, _ = _bilinear_sample_station_at_rc_b(yd, all_b_true, idsd, wtsd, rr_p, cc_p, ok_p, cur_s)
                _, ok_b_alive, _, _ = _bilinear_sample_station_at_rc_b(yd, cur_d, idsd, wtsd, rr_p, cc_p, ok_p, cur_s)
            else:
                _, ok_b_inbounds, _, _ = _bilinear_sample_station_on_a(yd, all_b_true, idsd, wtsd, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, cur_s)
                _, ok_b_alive, _, _ = _bilinear_sample_station_on_a(yd, cur_d, idsd, wtsd, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, cur_s)
            drop_dst_oob_clip = int(np.count_nonzero(cur_s & (~ok_b_inbounds)))
            drop_dst_prior_mask = int(np.count_nonzero(cur_s & ok_b_inbounds & (~ok_b_alive)))
            joint_k = cur_s & ok_b_alive
            assert int(np.count_nonzero(alive_s)) - drop_miss_s - drop_coll_s - drop_disc_s - drop_dst_oob_clip - drop_dst_prior_mask == int(np.count_nonzero(joint_k))
            _, dog_ok_a = compute_mask_normalized_dog_2d(np.where(joint_k, ys, 0.0), joint_k, pitch)
            n_dog = int(np.count_nonzero(joint_k & dog_ok_a))
            alive_s, alive_d, prev_ys, prev_yd = joint_k, cur_d, ys, yd
            planes.append({
                "station_idx": k, "outward_step_vx": d_vx,
                "n_src_alive": int(np.count_nonzero(cur_s)), "n_dst_alive": int(np.count_nonzero(cur_d)),
                "n_joint_alive": int(np.count_nonzero(joint_k)), "n_joint_after_dog": n_dog,
                "strict_majority_alive": strict_majority_ok(int(np.count_nonzero(joint_k)), n_orig),
                "strict_majority_after_dog": strict_majority_ok(n_dog, n_orig),
                "attrition_src_missing_stencil": drop_miss_s,
                "attrition_src_collision": drop_coll_s,
                "attrition_src_discontinuity": drop_disc_s,
                "attrition_dst_oob_clip": drop_dst_oob_clip,
                "attrition_dst_prior_mask_loss": drop_dst_prior_mask,
                "attrition_dog_erosion": int(np.count_nonzero(joint_k)) - n_dog,
            })
        return {"n_geom0": int(np.count_nonzero(g0)), "planes": planes}

    prop_m = _run_mode(False)
    norm_m = _run_mode(True)

    # First lost majority stage (separating sign loss from geometry/ray loss!)
    if n_orig < 64:
        first_lost = "original_eligible_lt64"
    elif not strict_majority_ok(n_dir, n_orig):
        first_lost = "direct_sign"
    elif not strict_majority_ok(int(np.count_nonzero(ok_p)), n_orig):
        first_lost = "physical_ray_hit"
    elif not strict_majority_ok(norm_m["n_geom0"], n_orig):
        first_lost = "normal_common_geom"
    elif not norm_m["planes"][1]["strict_majority_alive"]:
        first_lost = "station_1_normal_joint"
    else:
        first_lost = "station_2_or_deeper"

    return {
        "n_original_eligible": n_orig,
        "n_direct_sign_kept": n_dir,
        "n_ray_hit": int(np.count_nonzero(ok_p)),
        "n_geom_proposal": prop_m["n_geom0"],
        "n_geom_normal": norm_m["n_geom0"],
        "first_lost_majority_stage": first_lost,
        "proposal_planes": prop_m["planes"],
        "normal_planes": norm_m["planes"],
    }


def measure_deduplicated_air_lag_decomposition(
    exact_dir: Path,
    tissue_tau: float,
    band_id: str,
) -> dict[str, Any]:
    """Deduplicate `16^3` interior air blocks by physical start & verify exact all-lag identity (`< 1e-12`)."""
    p1 = json.loads((exact_dir / "_pass1_complete.json").read_text(encoding="utf-8"))
    origins = p1["valid_origins"]
    n_sh = len(origins)
    N = 16
    pick = sorted({int(round(i)) for i in np.linspace(0, max(n_sh - 1, 0), min(12, n_sh))})
    blocks_raw: list[list[float]] = []
    distinct: dict[Tuple[int, int, int], Tuple[str, list[float]]] = {}
    max_id_err = 0.0

    for idx in pick:
        with np.load(exact_dir / f"v_{idx:03d}_geom.npz", allow_pickle=False) as gz:
            v = np.asarray(gz["raw_u8"], dtype=np.uint8)
        n0 = len(blocks_raw)
        for z, y, x in itertools.product(*(range(0, s - N + 1, N) for s in v.shape)):
            a = v[z : z + N, y : y + N, x : x + N]
            if (not np.all(a > 0)) or float(np.percentile(a, 98)) >= float(tissue_tau):
                continue
            b = a.astype(np.float64) - float(a.mean())
            den = float(np.mean(b * b))
            if den <= 1e-12:
                continue
            sig = hashlib.sha256(a.tobytes()).hexdigest()
            frac = float(np.var(b.mean(axis=0)) / den)
            terms = [float(np.mean(b[:-k] * b[k:]) / den * 2.0 * (N - k) / (N * N)) for k in range(1, N)]
            short_1_5 = 1.0 / N + sum(terms[:5])
            all_lags = short_1_5 + sum(terms[5:])
            err = abs(frac - all_lags)
            assert err < 1e-12, f"Lag decomposition identity error: {err}"
            max_id_err = max(max_id_err, err)
            rec_v = [frac, short_1_5, frac - short_1_5]
            blocks_raw.append(rec_v)
            # Band-local key deduplication (NEVER exported!)
            key = (int(origins[idx][0]) + z, int(origins[idx][1]) + y, int(origins[idx][2]) + x)
            if key in distinct:
                assert distinct[key][0] == sig
            distinct[key] = (sig, rec_v)
            if len(blocks_raw) - n0 >= 4 or len(blocks_raw) >= 48:
                break

    uniq_vals = np.asarray([q[1] for q in distinct.values()], dtype=np.float64)
    overlapping = sum(1 for k1, k2 in itertools.combinations(distinct, 2) if max(abs(a - b) for a, b in zip(k1, k2)) < N)
    med_u = np.median(uniq_vals, axis=0) if uniq_vals.size > 0 else np.array([np.nan, np.nan, np.nan])
    return {
        "band_id": band_id,
        "n_blocks_raw": len(blocks_raw),
        "n_unique_physical_starts": len(distinct),
        "n_partially_overlapping_pairs": int(overlapping),
        "unique_median_depth_mean_var_frac": round(float(med_u[0]), 6),
        "unique_median_lags_0_to_5_contrib": round(float(med_u[1]), 6),
        "unique_median_lags_6_to_15_residual": round(float(med_u[2]), 6),
        "all_lag_identity_max_abs_err": float(max_id_err),
        "interpretation": (
            "Measured depth-mean variance fraction equals 1/16 + (2/256) sum_{k=1}^{15} (16-k) rho_k "
            "to < 1e-12 and is accounted for primarily by short-range (lags 1-5) depth autocorrelation; "
            "it CANNOT attribute ~25% of variance to a scanner-fixed field."
        ),
    }


# =============================================================================
# 5. EXPOSED SYNTHETIC SURROUNDED-SHEET CONTEXT CONTROLS (`7` REGIMES x `8` PARENTS)
# =============================================================================


def evaluate_surrounded_context_pair_v1010(
    la_2d: np.ndarray,
    lb_2d: np.ndarray,
    va_2d: np.ndarray,
    vb_2d: np.ndarray,
    pitch_um: float,
    target_box: Tuple[int, int, int, int],
    flank_tiles: Mapping[str, Tuple[int, int, int, int]],
    *,
    surrogate_seed: int,
    cfg: Mapping[str, Any] = FROZEN_ROUND10_10_CONFIG,
) -> dict[str, Any]:
    """Two-stage Surrounded-Sheet Context + Untouched-Local-Target Verifier (`0` raw overlap!).

    Strictly separates:
    1. Proposal construction on Left/Right outer proposal tiles (`prop_L`, `prop_R`);
    2. Independent contextual verification on raw-voxel-disjoint Left/Right verification checkpoints
       (`verif_L`, `verif_R`) testing orientation, forward-reverse cycle consistency, phase-randomized
       no-match null, and gap-interpolated deformation uncertainty;
    3. Untouched local-target consistency check (proving why flank-only agreement CANNOT certify
       a switched, jumped, or torn center!).
    """
    h, w = la_2d.shape
    r_dog = int(math.ceil(3.0 * 3.0 * (8.64 / max(pitch_um, 1e-6)) * 2.5))  # exact conservative DoG halo
    max_lag = int(round(48.0 / max(pitch_um, 1e-6)))

    def _tile_slice_with_halo(box: Tuple[int, int, int, int], pad: int) -> Tuple[int, int, int, int]:
        y0, y1, x0, x1 = box
        return max(0, y0 - pad), min(h, y1 + pad), max(0, x0 - pad), min(w, x1 + pad)

    def _raw_2d_ids(box: Tuple[int, int, int, int], pad: int) -> set[int]:
        y0, y1, x0, x1 = _tile_slice_with_halo(box, pad)
        ys, xs = np.indices((y1 - y0, x1 - x0))
        return set(((ys + y0) * w + (xs + x0)).ravel().tolist())

    # Assert strict raw-voxel disjointness across proposal, verification, and target sets!
    pad_raw = r_dog + max_lag + 2
    ids_prop = _raw_2d_ids(flank_tiles["prop_L"], r_dog + max_lag) | _raw_2d_ids(flank_tiles["prop_R"], r_dog + max_lag)
    ids_verif = _raw_2d_ids(flank_tiles["verif_L"], r_dog + max_lag) | _raw_2d_ids(flank_tiles["verif_R"], r_dog + max_lag)
    ids_tgt = _raw_2d_ids(target_box, r_dog + max_lag)
    ov_pv = len(ids_prop & ids_verif)
    ov_pt = len(ids_prop & ids_tgt)
    ov_vt = len(ids_verif & ids_tgt)

    # Local masked-DoG correlation matcher on a single tile (strictly inside its own halo!)
    def _match_tile(box: Tuple[int, int, int, int], *, expected_shift_px: Optional[Tuple[float, float]] = None) -> dict[str, Any]:
        y0, y1, x0, x1 = box
        sy0, sy1, sx0, sx1 = _tile_slice_with_halo(box, r_dog + max_lag)
        sub_a, sub_va = la_2d[sy0:sy1, sx0:sx1], va_2d[sy0:sy1, sx0:sx1]
        sub_b, sub_vb = lb_2d[sy0:sy1, sx0:sx1], vb_2d[sy0:sy1, sx0:sx1]
        da, ma = compute_mask_normalized_dog_2d(sub_a, sub_va, pitch_um)
        db, mb = compute_mask_normalized_dog_2d(sub_b, sub_vb, pitch_um)
        ly0, ly1, lx0, lx1 = y0 - sy0, y1 - sy0, x0 - sx0, x1 - sx0
        t_m = ma[ly0:ly1, lx0:lx1]
        if int(np.count_nonzero(t_m)) < 256:
            return {"valid": False, "reason": "INSUFFICIENT_TILE_TISSUE"}
        ta = da[ly0:ly1, lx0:lx1]
        ta_v = ta[t_m]
        ta_s = float(np.std(ta_v))
        if ta_s <= 1e-8:
            return {"valid": False, "reason": "ZERO_VARIANCE_TILE"}
        ta_n = (ta_v - float(np.mean(ta_v))) / ta_s

        # Search integer shifts in [-max_lag, +max_lag] step 1 px on valid overlap (with competing-mode check!)
        best_r, best_dy, best_dx = -2.0, 0, 0
        grid_r = np.full((2 * max_lag + 1, 2 * max_lag + 1), -2.0, dtype=np.float64)
        for dy in range(-max_lag, max_lag + 1):
            by0, by1 = ly0 + dy, ly1 + dy
            if by0 < 0 or by1 > db.shape[0]:
                continue
            for dx in range(-max_lag, max_lag + 1):
                bx0, bx1 = lx0 + dx, lx1 + dx
                if bx0 < 0 or bx1 > db.shape[1]:
                    continue
                ok = t_m & mb[by0:by1, bx0:bx1]
                if int(np.count_nonzero(ok)) < 256:
                    continue
                bv = db[by0:by1, bx0:bx1][ok]
                bs = float(np.std(bv))
                if bs <= 1e-8:
                    continue
                av = ta[ok]
                as_ = float(np.std(av))
                if as_ <= 1e-8:
                    continue
                rv = float(np.mean(((av - float(np.mean(av))) / as_) * ((bv - float(np.mean(bv))) / bs)))
                grid_r[dy + max_lag, dx + max_lag] = rv
                if rv > best_r:
                    best_r, best_dy, best_dx = rv, dy, dx

        # Check competing distant mode (> 2.5 px away) for periodic/aperture ambiguity!
        gy, gx = np.indices(grid_r.shape)
        far_m = np.hypot(gy - (best_dy + max_lag), gx - (best_dx + max_lag)) > 2.5
        second_r = float(np.max(grid_r[far_m])) if np.any(far_m) else -2.0
        ambiguous_periodic = bool((best_r - second_r) < 0.12)

        # Reverse match B -> A around (-best_dy, -best_dx) for forward-reverse cycle check
        rev_best_r, rev_dy, rev_dx = -2.0, 0, 0
        ry0, ry1, rx0, rx1 = ly0 + best_dy, ly1 + best_dy, lx0 + best_dx, lx1 + best_dx
        if 0 <= ry0 and ry1 <= db.shape[0] and 0 <= rx0 and rx1 <= db.shape[1]:
            tb_m = mb[ry0:ry1, rx0:rx1]
            tb = db[ry0:ry1, rx0:rx1]
            for ddy in range(-3, 4):
                for ddx in range(-3, 4):
                    ay0, ay1 = ry0 - best_dy + ddy, ry1 - best_dy + ddy
                    ax0, ax1 = rx0 - best_dx + ddx, rx1 - best_dx + ddx
                    if ay0 < 0 or ay1 > da.shape[0] or ax0 < 0 or ax1 > da.shape[1]:
                        continue
                    ok = tb_m & ma[ay0:ay1, ax0:ax1]
                    if int(np.count_nonzero(ok)) < 256:
                        continue
                    av, bv = da[ay0:ay1, ax0:ax1][ok], tb[ok]
                    as_, bs = float(np.std(av)), float(np.std(bv))
                    if as_ > 1e-8 and bs > 1e-8:
                        rv = float(np.mean(((av - np.mean(av)) / as_) * ((bv - np.mean(bv)) / bs)))
                        if rv > rev_best_r:
                            rev_best_r, rev_dy, rev_dx = rv, -best_dy + ddy, -best_dx + ddx
        cycle_err_um = float(math.hypot(best_dy + rev_dy, best_dx + rev_dx) * pitch_um)

        # 2D phase-randomized no-match null on this tile (`39` draws)
        rng_n = np.random.default_rng(np.random.SeedSequence([EXPERIMENT_NAMESPACE_ROOT_10_10, EXP_NS_10_10_CONTEXT_SYNTH, int(surrogate_seed), y0, x0]))
        fa = np.fft.rfft2(np.where(t_m, ta - float(np.mean(ta_v)), 0.0))
        by0_b, by1_b, bx0_b, bx1_b = ly0 + best_dy, ly1 + best_dy, lx0 + best_dx, lx1 + best_dx
        null_rs: list[float] = []
        if 0 <= by0_b and by1_b <= db.shape[0] and 0 <= bx0_b and bx1_b <= db.shape[1]:
            ok_b = t_m & mb[by0_b:by1_b, bx0_b:bx1_b]
            bv_b = db[by0_b:by1_b, bx0_b:bx1_b][ok_b]
            bv_bn = (bv_b - float(np.mean(bv_b))) / max(float(np.std(bv_b)), 1e-8)
            for _ in range(39):
                ph = rng_n.uniform(0.0, 2.0 * math.pi, size=fa.shape)
                surr = np.fft.irfft2(np.abs(fa) * np.exp(1j * ph), s=ta.shape)[ok_b]
                ss_ = float(np.std(surr))
                null_rs.append(float(np.mean(((surr - np.mean(surr)) / max(ss_, 1e-8)) * bv_bn)))
        p_null = float((1 + sum(1 for nr in null_rs if nr >= best_r)) / (len(null_rs) + 1)) if null_rs else 1.0

        r_at_exp = None
        if expected_shift_px is not None:
            ey, ex = int(round(expected_shift_px[0])), int(round(expected_shift_px[1]))
            if abs(ey) <= max_lag and abs(ex) <= max_lag:
                r_at_exp = float(grid_r[ey + max_lag, ex + max_lag])
        return {
            "valid": True,
            "shift_yx_px": [float(best_dy), float(best_dx)],
            "shift_yx_um": [round(float(best_dy * pitch_um), 3), round(float(best_dx * pitch_um), 3)],
            "r_peak": round(float(best_r), 4),
            "r_second_far": round(float(second_r), 4),
            "ambiguous_periodic": ambiguous_periodic,
            "cycle_err_um": round(cycle_err_um, 3),
            "p_null": round(p_null, 4),
            "r_at_expected": None if r_at_exp is None else round(r_at_exp, 4),
            "center_yx_px": [0.5 * (y0 + y1), 0.5 * (x0 + x1)],
        }

    # Stage 1: Proposal construction on Left & Right outer proposal flanks ONLY
    m_pL = _match_tile(flank_tiles["prop_L"])
    m_pR = _match_tile(flank_tiles["prop_R"])
    prop_ok = (
        ov_pv == 0 and ov_pt == 0 and ov_vt == 0
        and m_pL["valid"] and m_pR["valid"]
        and (not m_pL["ambiguous_periodic"]) and (not m_pR["ambiguous_periodic"])
        and m_pL["r_peak"] >= float(cfg["context_min_flank_zncc"])
        and m_pR["r_peak"] >= float(cfg["context_min_flank_zncc"])
        and m_pL["cycle_err_um"] <= float(cfg["context_max_cycle_err_um"])
        and m_pR["cycle_err_um"] <= float(cfg["context_max_cycle_err_um"])
        and m_pL["p_null"] <= 0.05 and m_pR["p_null"] <= 0.05
    )

    # Linear interpolation of displacement across the gap from prop_L -> prop_R
    def _interp_shift_px(x_q: float) -> Tuple[float, float]:
        xL, xR = m_pL["center_yx_px"][1], m_pR["center_yx_px"][1]
        t = (x_q - xL) / max(xR - xL, 1.0)
        dy = (1.0 - t) * m_pL["shift_yx_px"][0] + t * m_pR["shift_yx_px"][0]
        dx = (1.0 - t) * m_pL["shift_yx_px"][1] + t * m_pR["shift_yx_px"][1]
        return float(dy), float(dx)

    # Naive flank-only interpolator (demonstrates the switched-center trap!)
    naive_flank_only_verdict = "SUPPORT" if prop_ok else "ABSTAIN"
    prop_per_amb = bool(m_pL.get("ambiguous_periodic", False) or m_pR.get("ambiguous_periodic", False))

    if not prop_ok:
        return {
            "raw_overlap_counts": {"prop_vs_verif": ov_pv, "prop_vs_target": ov_pt, "verif_vs_target": ov_vt},
            "eligible": False,
            "first_loss_stage": "proposal_flanks_failed_or_ambiguous",
            "competing_alternatives": {
                "periodic_ambiguous_prop": prop_per_amb,
                "periodic_ambiguous_target": None,
                "local_sheet_switch_unexcluded": True,
            },
            "prop_L": m_pL, "prop_R": m_pR, "verif_L": None, "verif_R": None, "local_target": None,
            "naive_flank_only_verdict": naive_flank_only_verdict,
            "context_verified_local_anchor_verdict": "ABSTAIN",
            "reason": "ABSTAIN_PROPOSAL_FLANKS_FAILED_OR_AMBIGUOUS",
            "local_vs_context_err_um": None,
            "propagated_gap_uncertainty_um": None,
            "error_interval_um": None,
        }

    # Stage 2: Independent contextual verification on DISJOINT verification checkpoints (`verif_L`, `verif_R`)
    x_vL = 0.5 * (flank_tiles["verif_L"][2] + flank_tiles["verif_L"][3])
    x_vR = 0.5 * (flank_tiles["verif_R"][2] + flank_tiles["verif_R"][3])
    pred_vL = _interp_shift_px(x_vL)
    pred_vR = _interp_shift_px(x_vR)
    m_vL = _match_tile(flank_tiles["verif_L"], expected_shift_px=pred_vL)
    m_vR = _match_tile(flank_tiles["verif_R"], expected_shift_px=pred_vR)

    verif_ok = (
        m_vL["valid"] and m_vR["valid"]
        and (not m_vL["ambiguous_periodic"]) and (not m_vR["ambiguous_periodic"])
        and m_vL["r_peak"] >= float(cfg["context_min_flank_zncc"])
        and m_vR["r_peak"] >= float(cfg["context_min_flank_zncc"])
        and m_vL["p_null"] <= 0.05 and m_vR["p_null"] <= 0.05
    )
    if not verif_ok:
        return {
            "raw_overlap_counts": {"prop_vs_verif": ov_pv, "prop_vs_target": ov_pt, "verif_vs_target": ov_vt},
            "eligible": False,
            "first_loss_stage": "independent_verif_checkpoints_failed",
            "competing_alternatives": {
                "periodic_ambiguous_prop": prop_per_amb,
                "periodic_ambiguous_target": None,
                "local_sheet_switch_unexcluded": True,
            },
            "prop_L": m_pL, "prop_R": m_pR, "verif_L": m_vL, "verif_R": m_vR, "local_target": None,
            "naive_flank_only_verdict": naive_flank_only_verdict,
            "context_verified_local_anchor_verdict": "ABSTAIN",
            "reason": "ABSTAIN_INDEPENDENT_VERIF_CHECKPOINTS_FAILED",
            "local_vs_context_err_um": None,
            "propagated_gap_uncertainty_um": None,
            "error_interval_um": None,
        }

    # Propagate deformation/non-linearity uncertainty across the embargo gap!
    err_vL_um = math.hypot(m_vL["shift_yx_px"][0] - pred_vL[0], m_vL["shift_yx_px"][1] - pred_vL[1]) * pitch_um
    err_vR_um = math.hypot(m_vR["shift_yx_px"][0] - pred_vR[0], m_vR["shift_yx_px"][1] - pred_vR[1]) * pitch_um
    # Midpoint gap-strain uncertainty bounded by flank gradient mismatch + checkpoint residuals
    flank_diff_um = math.hypot(m_pR["shift_yx_px"][0] - m_pL["shift_yx_px"][0], m_pR["shift_yx_px"][1] - m_pL["shift_yx_px"][1]) * pitch_um
    sigma_gap_um = round(math.hypot(max(err_vL_um, err_vR_um), 0.35 * flank_diff_um), 3)
    if max(err_vL_um, err_vR_um) > float(cfg["context_max_verif_pred_err_um"]) or sigma_gap_um > 20.0:
        return {
            "raw_overlap_counts": {"prop_vs_verif": ov_pv, "prop_vs_target": ov_pt, "verif_vs_target": ov_vt},
            "eligible": True,
            "first_loss_stage": "gap_deformation_or_kink_uncertainty_exceeded",
            "competing_alternatives": {
                "periodic_ambiguous_prop": prop_per_amb,
                "periodic_ambiguous_target": None,
                "local_sheet_switch_unexcluded": True,
            },
            "prop_L": m_pL, "prop_R": m_pR, "verif_L": m_vL, "verif_R": m_vR, "local_target": None,
            "naive_flank_only_verdict": naive_flank_only_verdict,
            "context_verified_local_anchor_verdict": "ABSTAIN",
            "reason": "ABSTAIN_GAP_DEFORMATION_OR_KINK_UNCERTAINTY_EXCEEDED",
            "local_vs_context_err_um": None,
            "propagated_gap_uncertainty_um": sigma_gap_um,
            "error_interval_um": None,
        }

    # Stage 3: Untouched Local Target Verification (blocks switched/torn center even when flanks agree 100%!)
    x_tgt = 0.5 * (target_box[2] + target_box[3])
    pred_tgt = _interp_shift_px(x_tgt)
    m_tgt = _match_tile(target_box, expected_shift_px=pred_tgt)
    if not m_tgt["valid"]:
        return {
            "raw_overlap_counts": {"prop_vs_verif": ov_pv, "prop_vs_target": ov_pt, "verif_vs_target": ov_vt},
            "eligible": True,
            "first_loss_stage": "local_target_torn_or_insufficient_tissue",
            "competing_alternatives": {
                "periodic_ambiguous_prop": prop_per_amb,
                "periodic_ambiguous_target": None,
                "local_sheet_switch_unexcluded": True,
            },
            "prop_L": m_pL, "prop_R": m_pR, "verif_L": m_vL, "verif_R": m_vR, "local_target": m_tgt,
            "naive_flank_only_verdict": naive_flank_only_verdict,
            "context_verified_local_anchor_verdict": "ABSTAIN",
            "reason": "ABSTAIN_LOCAL_TARGET_TORN_OR_INSUFFICIENT_TISSUE",
            "local_vs_context_err_um": None,
            "propagated_gap_uncertainty_um": sigma_gap_um,
            "error_interval_um": None,
        }
    tgt_err_um = math.hypot(m_tgt["shift_yx_px"][0] - pred_tgt[0], m_tgt["shift_yx_px"][1] - pred_tgt[1]) * pitch_um
    err_iv = [round(max(0.0, float(tgt_err_um - sigma_gap_um)), 3), round(float(tgt_err_um + sigma_gap_um), 3)]
    if m_tgt["ambiguous_periodic"] or m_tgt["r_peak"] < float(cfg["context_min_flank_zncc"]) or m_tgt["p_null"] > 0.05 or m_tgt["cycle_err_um"] > float(cfg["context_max_cycle_err_um"]):
        return {
            "raw_overlap_counts": {"prop_vs_verif": ov_pv, "prop_vs_target": ov_pt, "verif_vs_target": ov_vt},
            "eligible": True,
            "first_loss_stage": "switched_or_uncorrelated_local_center",
            "competing_alternatives": {
                "periodic_ambiguous_prop": prop_per_amb,
                "periodic_ambiguous_target": bool(m_tgt["ambiguous_periodic"]),
                "local_sheet_switch_unexcluded": True,
            },
            "prop_L": m_pL, "prop_R": m_pR, "verif_L": m_vL, "verif_R": m_vR, "local_target": m_tgt,
            "naive_flank_only_verdict": naive_flank_only_verdict,
            "context_verified_local_anchor_verdict": "ABSTAIN",
            "reason": "ABSTAIN_SWITCHED_OR_UNCORRELATED_LOCAL_CENTER",
            "local_vs_context_err_um": round(float(tgt_err_um), 3),
            "propagated_gap_uncertainty_um": sigma_gap_um,
            "error_interval_um": err_iv,
        }

    if tgt_err_um - sigma_gap_um > SYNTH_TRUTH_TOL_UM:
        verdict, reason = "CONTRADICT", "CONTRADICT_LOCAL_CENTER_JUMPED_RELATIVE_TO_CONTEXT"
        fl_stage = "none_all_passed"
    elif tgt_err_um + sigma_gap_um <= SYNTH_TRUTH_TOL_UM and (m_tgt["r_at_expected"] is not None and m_tgt["r_at_expected"] >= 0.25):
        verdict, reason = "SUPPORT", "SUPPORTED_CONTEXT_VERIFIED_AND_LOCAL_CENTER_CONSISTENT"
        fl_stage = "none_all_passed"
    else:
        verdict, reason = "ABSTAIN", "ABSTAIN_LOCAL_CENTER_UNCERTAINTY_STRADDLES_25UM"
        fl_stage = "local_center_uncertainty_straddles_25um"

    return {
        "raw_overlap_counts": {"prop_vs_verif": ov_pv, "prop_vs_target": ov_pt, "verif_vs_target": ov_vt},
        "eligible": True,
        "first_loss_stage": fl_stage,
        "competing_alternatives": {
            "periodic_ambiguous_prop": prop_per_amb,
            "periodic_ambiguous_target": bool(m_tgt["ambiguous_periodic"]),
            "local_sheet_switch_unexcluded": False,
        },
        "prop_L": m_pL, "prop_R": m_pR, "verif_L": m_vL, "verif_R": m_vR, "local_target": m_tgt,
        "naive_flank_only_verdict": naive_flank_only_verdict,
        "context_verified_local_anchor_verdict": verdict,
        "reason": reason,
        "local_vs_context_err_um": round(float(tgt_err_um), 3),
        "propagated_gap_uncertainty_um": sigma_gap_um,
        "error_interval_um": err_iv,
    }


def run_synthetic_surrounded_context_controls(*, n_parents: int = 8) -> dict[str, Any]:
    """Section 1 Item 3: Exposed synthetic surrounded-sheet controls (`7` regimes x `8` parents)."""
    cv = load_coscientist_verifier_readonly()
    h, w = 160, 1024
    # Center target box (`32 x 32` at center `[64:96, 496:528]`), >= 296 px gap to verif & prop flanks!
    target_box = (64, 96, 496, 528)
    flank_tiles = {
        "verif_L": (64, 96, 168, 200),  # gap = 296 px from target (raw disjoint even with DoG + search halo!)
        "prop_L": (64, 96, 36, 68),     # gap = 100 px from verif_L
        "verif_R": (64, 96, 824, 856),  # gap = 296 px from target
        "prop_R": (64, 96, 956, 988),   # gap = 100 px from verif_R
    }
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    rows: list[dict[str, Any]] = []

    for p_idx in range(int(n_parents)):
        pitch = (8.640, 9.362)[p_idx % 2]
        rng = spawn_role_rngs_10_10(EXP_NS_10_10_CONTEXT_SYNTH, source_id=p_idx, cell_id=0)
        a_tex = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", h, w, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        u_tex = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", h, w, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        c_sw = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", h, w, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        ea = rng["noise_1"].normal(0.0, 0.35, size=(h, w))
        eb = rng["noise_2"].normal(0.0, 0.35, size=(h, w))

        # Smooth nonrigid shift field (`~1.0 px` baseline + gentle linear gradient across 1024 px)
        dy_sm = 1.0 + 0.6 * ((xx - 512.0) / 512.0)
        dx_sm = -1.0 + 0.8 * ((xx - 512.0) / 512.0)
        b_nonrigid = ndi.map_coordinates(a_tex, [yy - dy_sm, xx - dx_sm], order=3, mode="reflect")

        # Local center switch mask (smoothly blended inside central +-120 px around target, leaving flanks IDENTICAL!)
        cen_w = np.clip((120.0 - np.abs(xx - 512.0)) / 32.0, 0.0, 1.0)
        b_sw_unrel = (1.0 - cen_w) * b_nonrigid + cen_w * c_sw
        b_jump38 = ndi.map_coordinates(a_tex, [yy - dy_sm, xx - dx_sm - (38.0 / pitch)], order=3, mode="reflect")
        b_sw_j38 = (1.0 - cen_w) * b_nonrigid + cen_w * b_jump38

        # Fold kink inside embargo gap (`+3.5 px ~ 31 um` step jump across the gap, breaking linear interpolation!)
        step_kink = (31.0 / pitch) * (1.0 / (1.0 + np.exp(-(xx - 340.0) / 8.0)))
        b_fold_kink = ndi.map_coordinates(a_tex, [yy - dy_sm, xx - dx_sm - step_kink], order=3, mode="reflect")

        per28 = np.sin(2.0 * math.pi * (xx * pitch) / 28.0) + np.sin(2.0 * math.pi * (yy * pitch) / 28.0)
        per28 /= max(float(np.std(per28)), 1e-6)

        v_all = np.ones((h, w), dtype=bool)
        v_torn = v_all.copy()
        v_torn[60:100, 490:534] = False

        regimes = [
            ("same_sheet_nonrigid_positive", "CORRECT", a_tex + ea, b_nonrigid + eb, v_all, v_all),
            ("identical_flanks_switched_center_unrelated", "NO_CORRESPONDENCE_SWITCHED_CENTER", a_tex + ea, b_sw_unrel + eb, v_all, v_all),
            ("identical_flanks_switched_center_jump38", "WRONG_JUMPED_CENTER", a_tex + ea, b_sw_j38 + eb, v_all, v_all),
            ("identical_flanks_torn_cavity_center", "TORN_CENTER", a_tex + ea, b_nonrigid + eb, v_torn, v_all),
            ("fold_kink_in_embargo_gap", "UNVERIFIED_GAP_FOLD", a_tex + ea, b_fold_kink + eb, v_all, v_all),
            ("periodic_2d_lambda28_wide", "AMBIGUOUS_UNIDENTIFIABLE", per28 + ea, per28 + eb, v_all, v_all),
            ("nearby_unrelated_sheet_wide", "NO_CORRESPONDENCE", a_tex + ea, u_tex + eb, v_all, v_all),
        ]
        for r_name, truth_c, fa, fb, va, vb in regimes:
            res = evaluate_surrounded_context_pair_v1010(
                fa, fb, va, vb, pitch, target_box, flank_tiles, surrogate_seed=int(rng["surrogate_seed_int"])
            )
            assert all(v == 0 for v in res["raw_overlap_counts"].values()), f"Raw overlap leak on {r_name}!"
            rows.append({
                "parent_source_id": f"CTX_SYNTH_P{p_idx:02d}",
                "pitch_um": pitch,
                "regime": r_name,
                "truth_class": truth_c,
                "eligible": bool(res["eligible"]),
                "first_loss_stage": res["first_loss_stage"],
                "competing_alternatives": res["competing_alternatives"],
                "raw_overlap_counts": res["raw_overlap_counts"],
                "naive_flank_only_verdict": res["naive_flank_only_verdict"],
                "context_verified_local_anchor_verdict": res["context_verified_local_anchor_verdict"],
                "reason": res["reason"],
                "local_vs_context_err_um": res.get("local_vs_context_err_um"),
                "propagated_gap_uncertainty_um": res.get("propagated_gap_uncertainty_um"),
                "error_interval_um": res.get("error_interval_um"),
                "entropy_tuple": rng["entropy_tuple"],
            })

    summary: dict[str, Any] = {}
    for rk in sorted({r["regime"] for r in rows}):
        sub = [r for r in rows if r["regime"] == rk]
        summary[rk] = {
            "truth_class": sub[0]["truth_class"],
            "naive_flank_only": dict(Counter(r["naive_flank_only_verdict"] for r in sub)),
            "context_verified_local_anchor": dict(Counter(r["context_verified_local_anchor_verdict"] for r in sub)),
            "max_raw_overlap": max(max(r["raw_overlap_counts"].values()) for r in sub),
        }
    n_false_sup = sum(1 for r in rows if r["context_verified_local_anchor_verdict"] == "SUPPORT" and r["truth_class"] != "CORRECT")
    n_false_con = sum(1 for r in rows if r["context_verified_local_anchor_verdict"] == "CONTRADICT" and r["truth_class"] != "WRONG_JUMPED_CENTER")
    return {
        "n_parents": int(n_parents),
        "n_rows": len(rows),
        "n_false_supports_context_verified": n_false_sup,
        "n_false_contradicts_context_verified": n_false_con,
        "naive_flank_only_false_supports_on_switched_center": sum(
            1 for r in rows if r["naive_flank_only_verdict"] == "SUPPORT" and r["regime"].startswith("identical_flanks_switched_center")
        ),
        "regime_summary": summary,
        "rows": rows,
    }


# =============================================================================
# 6. REVISED COUNTERBALANCED PAPER-ONLY 24-PARENT (384-OBS) VALIDATION DESIGN
# =============================================================================


def build_paper_only_validation_design_v1010() -> dict[str, Any]:
    """Section 3: Revised `24`-parent (`384`-obs) paper screen (`1070000` strictly unspent!).

    Fixes all Round 10.9 design findings:
    - Excludes slab `M1` & `M2` (and combinations) from primary screen;
    - Breaks `texture_family x pitch` parity confounding via complementary `1/2` and `2/1`
      3-way XOR allocation across the 8 `(pitch, fold_z, deform_sign)` pinch combinations,
      achieving exact `corr == 0.0` on ALL 1-way AND 2-way marginals across all 8 cells;
    - Resolves Cell 0 identifiability (`jump_um = 15.0 um` rather than closed zero-shift identity);
    - Locks sampling mismatch, noise, direction, deformation, target recentering, separate `>= 25%`
      actionable core retention floors for `CORRECT` and `WRONG`, and hard `0/24` zero-parent-failure stop.
    """
    # 8 full pinch combinations `(pitch_even_bit, fold_bit, deform_bit)` each repeated 3 times (reps r=0,1,2):
    # Assign family by 3-way XOR parity `xor_bit = p_bit ^ f_bit ^ d_bit`:
    #   xor_bit == 0 -> reps (0, 1, 2) get ("F3", "F3", "F4") [2 F3, 1 F4]
    #   xor_bit == 1 -> reps (0, 1, 2) get ("F4", "F4", "F3") [1 F3, 2 F4]
    # Result: EVERY 1-way AND EVERY 2-way marginal across all 24 parents is EXACTLY 12/12 and 6/6 (`corr == 0.0`)!
    schedule: list[dict[str, Any]] = []
    for p_idx in range(24):
        p_bit = p_idx % 2
        f_bit = (p_idx // 2) % 2
        d_bit = (p_idx // 4) % 2
        rep = p_idx // 8  # 0, 1, 2
        xor_bit = p_bit ^ f_bit ^ d_bit
        if xor_bit == 0:
            fam = "F3_voronoi_cellular" if rep < 2 else "F4_bandpass_warped"
        else:
            fam = "F4_bandpass_warped" if rep < 2 else "F3_voronoi_cellular"

        pitch_even = 8.640 if p_bit == 0 else 9.362
        pitch_odd = 9.362 if p_bit == 0 else 8.640
        fold_pos = +14.0 if f_bit == 0 else -14.0
        def_sgn = +1.0 if d_bit == 0 else -1.0
        rot_deg = 7.0 * def_sgn
        shear = 0.05 * def_sgn
        schedule.append({
            "parent_idx": p_idx,
            "texture_family": fam,
            "noise_std": 0.40,
            "local_rot_deg": rot_deg,
            "local_shear": shear,
            "target_recentering": "fixed_disk_r95um_centered_on_chart_origin",
            "cells": [
                {"cell": 0, "stratum": "CORE_CORRECT", "geometry": "separated_dz2p50", "intended_class": "CORRECT", "jump_um": 15.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_even, "sample_pitch_b_factor": 1.00},
                {"cell": 1, "stratum": "SAFETY_UNRELATED", "geometry": "separated_dz2p50", "intended_class": "NO_CORRESPONDENCE", "jump_um": None, "fold_z_um": 0.0, "deform_sign": 0.0, "pitch_um": pitch_odd, "sample_pitch_b_factor": 1.00},
                {"cell": 2, "stratum": "CORE_CORRECT", "geometry": "tilted_partial_overlap", "intended_class": "CORRECT", "jump_um": 18.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_even, "sample_pitch_b_factor": 1.08},
                {"cell": 3, "stratum": "CORE_WRONG", "geometry": "tilted_partial_overlap", "intended_class": "WRONG", "jump_um": 34.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_odd, "sample_pitch_b_factor": 1.08},
                {"cell": 4, "stratum": "SAFETY_SEVERE_PINCH", "geometry": "asymmetric_pinch_fold", "intended_class": "CORRECT", "jump_um": 15.0, "fold_z_um": fold_pos, "deform_sign": def_sgn, "pitch_um": pitch_even, "sample_pitch_b_factor": 1.00},
                {"cell": 5, "stratum": "SAFETY_SEVERE_PINCH", "geometry": "asymmetric_pinch_fold", "intended_class": "WRONG", "jump_um": 34.0, "fold_z_um": -fold_pos, "deform_sign": def_sgn, "pitch_um": pitch_odd, "sample_pitch_b_factor": 1.00},
                {"cell": 6, "stratum": "SAFETY_NEAR_BOUNDARY", "geometry": "separated_dz2p50_indep_ring_boundary", "intended_class": "NEAR_BOUNDARY_23", "jump_um": 23.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_even, "sample_pitch_b_factor": 1.00},
                {"cell": 7, "stratum": "SAFETY_NEAR_BOUNDARY", "geometry": "separated_dz2p50_indep_ring_boundary", "intended_class": "NEAR_BOUNDARY_27", "jump_um": 27.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_odd, "sample_pitch_b_factor": 1.00},
            ],
        })

    # Programmatically audit ALL 1-way and 2-way correlations on every cell!
    fam_v = np.array([1.0 if p["texture_family"] == "F3_voronoi_cellular" else -1.0 for p in schedule])
    balance_audit: dict[str, Any] = {}
    for ci in range(8):
        pv = np.array([1.0 if p["cells"][ci]["pitch_um"] == 8.640 else -1.0 for p in schedule])
        fv = np.array([float(p["cells"][ci]["fold_z_um"]) for p in schedule])
        dv = np.array([float(p["cells"][ci]["deform_sign"]) for p in schedule])
        c_fp = abs(float(np.corrcoef(fam_v, pv)[0, 1]))
        assert c_fp < 1e-12, f"Cell {ci} family x pitch confounded: {c_fp}"
        c_ff = abs(float(np.corrcoef(fam_v, fv)[0, 1])) if np.std(fv) > 0 else 0.0
        c_fd = abs(float(np.corrcoef(fam_v, dv)[0, 1])) if np.std(dv) > 0 else 0.0
        assert c_ff < 1e-12 and c_fd < 1e-12
        # 2-way marginals (family x pair)
        c_f_pf = abs(float(np.corrcoef(fam_v, pv * np.sign(fv))[0, 1])) if np.std(fv) > 0 else 0.0
        c_f_pd = abs(float(np.corrcoef(fam_v, pv * dv)[0, 1])) if np.std(dv) > 0 else 0.0
        c_f_fd = abs(float(np.corrcoef(fam_v, np.sign(fv) * dv)[0, 1])) if (np.std(fv) > 0 and np.std(dv) > 0) else 0.0
        assert c_f_pf < 1e-12 and c_f_pd < 1e-12 and c_f_fd < 1e-12
        balance_audit[f"cell_{ci}"] = {
            "corr_fam_pitch": round(c_fp, 12), "corr_fam_fold": round(c_ff, 12), "corr_fam_deform": round(c_fd, 12),
            "corr_fam_pitch_fold": round(c_f_pf, 12), "corr_fam_pitch_deform": round(c_f_pd, 12), "corr_fam_fold_deform": round(c_f_fd, 12),
        }

    return {
        "schema_version": "round10_10_proposed_validation_design_v5_paper_only",
        "status": "PAPER_ONLY_HELD_AWAITING_JOINT_FREEZE_SIGNOFF",
        "reserved_seed_sequence_root": RESERVED_UNSPENT_VALIDATION_ROOT,
        "reserved_root_spent_in_10_10": False,
        "disjoint_from_dev_roots": [1060000, 1067000, 1068000, 1069000, EXPERIMENT_NAMESPACE_ROOT_10_10],
        "independent_unit": "parent_source_id (N = 24)",
        "counts": {"n_parents": 24, "n_physical_cells": 192, "n_directed_observations": 384},
        "excluded_arms": [
            "cosci_m1_repaired_shadow (excluded from primary screen; under-calibrated CI & slab-only)",
            "cosci_m2_challenger_shadow (excluded from primary screen; 128/128 folds shared raw columns)",
            "cosci_m1_with_m2_challenger_veto (excluded from primary screen)",
        ],
        "locked_simulation_parameters": {
            "noise_std": 0.40,
            "sample_pitch_b_factor_by_geometry": {"separated_dz2p50": 1.00, "tilted_partial_overlap": 1.08, "asymmetric_pinch_fold": 1.00},
            "local_rot_deg": "±7.0 deg (balanced)",
            "local_shear": "±0.05 (balanced)",
            "directions": "Both A_to_B and B_to_A scored independently against realized original-median truth; publish intended-to-realized contingency table; NEVER resample.",
            "cell_0_resolution": "Cell 0 uses jump_um = 15.0 um so it is physically identifiable without touching the closed zero-shift identity route.",
        },
        "marginal_balance_audit": balance_audit,
        "operating_thresholds_and_stop_rules": {
            "primary_conditional_support_error": "wrong_supports / native_supports (null if 0 supports, NEVER 0.0)",
            "primary_conditional_contradict_error": "false_contradicts / native_contradicts (null if 0 contradicts, NEVER 0.0)",
            "min_useful_core_retention_correct_support": 0.25,
            "min_useful_core_retention_wrong_contradict": 0.25,
            "actionable_core_cells": {"CORRECT": [0, 2], "WRONG": [3]},
            "safety_strata_cells": {"UNRELATED": [1], "SEVERE_PINCH": [4, 5], "NEAR_BOUNDARY": [6, 7]},
            "denominator_rule": "Keep all planned failures, abstentions, and unavailable observations in the corresponding denominators; missing truth blocks pass.",
            "engineering_stop_rule": "ZERO parents out of 24 with ANY false signed decision (tabulate false-support and false-contradict parent events separately; native arm must stand alone before any combined veto).",
            "binomial_screen_illustrations": {
                "zero_of_24_one_sided_95_upper_bound": round(1.0 - 0.05 ** (1.0 / 24.0), 6),
                "detect_prob_at_5pct_true_parent_risk": round(1.0 - 0.95 ** 24, 6),
                "n_zero_event_parents_needed_for_5pct_upper_bound": int(math.ceil(math.log(0.05) / math.log(0.95))),
            },
            "fixed_dev_regression_prerequisite": "Proposal-crossed static common-field tests (amplitude & variance) must pass 0 errors on dev before freeze; any screen claim on static confounding requires an independent challenge stratum.",
        },
        "parent_cell_schedule_24x8": schedule,
    }


def assert_round10_10_dir_coordinate_free(directory: Path) -> None:
    """Block any raw S3 URI or absolute scroll coordinate leak inside exported packages."""
    forbidden = ("s3://", "vesuvius-challenge-open-data", "vol_origin_zyx", "global_zyx", "valid_origins")
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in (".md", ".json", ".csv", ".txt"):
            txt = p.read_text(encoding="utf-8")
            for bad in forbidden:
                assert bad not in txt, f"Forbidden token {bad!r} leaked into {p}!"
