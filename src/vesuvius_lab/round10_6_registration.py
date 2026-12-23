"""Round 10.6 — Decoupled Immutable-Scene Causal Generator, Repaired Decision Rules,
Loewner-PSD Covariance Envelopes, Dependence-Preserving 3D Shared-Footprint Operator Null,
Continuous-Parent Source Controls, and Real-CT Matched-Support Telemetry (`0.00 CU`).

Implements all 7 items of Ada's Section 4 work order and Section 5 development-only matrix
from `reports/round10_5_ada_review/ADA_ROUND10_5_REVIEW.md` strictly in new versioned code
without modifying any historical Round 10.1–10.5 files, `external/villa/`, or `Return/`.
"""

from __future__ import annotations

from collections import Counter
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy import stats

from vesuvius_lab import turn10a_operators as op10a
from vesuvius_lab.round10_1_b1_b2 import (
    B2_MIN_HELDOUT_ZNCC,
    DOG_SIGMA_COARSE_UM,
    DOG_SIGMA_FINE_UM,
    DOG_TRUNCATE,
    SYNTH_TRUTH_TOL_UM,
    compute_mask_normalized_dog_2d,
)
from vesuvius_lab.round10_5_registration import (
    ADA_10_4_CHECK_COMMISSION_JSON,
    COSCI_10_3_RETURN_DIR,
    FROZEN_ROUND10_5_COMPARISON_CONFIG,
    _evaluate_buffered_zncc_surface_harmonized,
    _extract_quad_peak_with_edge_audit,
    _fast_bilinear_sample_single,
    _fast_constrained_affine_fit,
    _peak_rss_mb,
    _surface_trilinear_ids_and_weights,
    adapt_weaver_pair_to_verifier_inputs,
    compute_exact_signed_operator_noise_rho,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
    verify_coscientist_10_3_commission_tables,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_NAMESPACE_ROOT_10_6 = 1060000
EXP_NS_TOY_COUNTEREXAMPLE = 10601
EXP_NS_CAUSAL_FACTORIAL = 10602
EXP_NS_CONTINUOUS_PARENT_DEV = 10603
EXP_NS_REALCT_SENSITIVITY = 10604
EXP_NS_SUBPROCESS_PROFILE = 10605
EXP_NS_UNIT_TESTS = 10699

# Reserved UNSCORED future validation namespace (NOT evaluated in Round 10.6!)
PROPOSED_VALIDATION_NAMESPACE_10_7 = 1070000

FROZEN_ROUND10_6_CONFIG: dict[str, Any] = {
    **FROZEN_ROUND10_5_COMPARISON_CONFIG,
    "min_r_identifiable_for_contradict": 0.35,
    "min_proposal_corr_for_support": float(B2_MIN_HELDOUT_ZNCC),  # 0.15 enforced on A3, A4, C3b
    "max_lost_fit_coverage_frac": 0.50,
    "mc_ci_n_batches": 4,
    "mc_ci_draws_per_batch": 250,
    "op_null_n_surrogates": 39,
    "op_null_axial_psf_sigma_vx": 0.55,
    "op_null_alpha": 0.05,
    "op_null_excess_margin": 0.05,
    "realct_matched_shams_per_exclusion": 4,
    "sham_n_ov0_rel_tol": 0.08,
    "sham_n_ov0_abs_tol": 6,
    "sham_lag_med_rel_tol": 0.12,
    "sham_centroid_tol_frac": 0.35,
}

ROUND10_6_ARMS_ORDER: Tuple[str, ...] = (
    "ref106_weaver_legacy_zero_origin_dog",
    "exp106_c3b_buffered_quad",
    "exp106_a3_rigid",
    "exp106_a4_affine",
    "exp106_a3_a4_conjunction",
    "exp106_a4_excl_both",
    "exp106_a4_operator_null",
)


# =============================================================================
# 1. DETERMINISTIC ROLE-SPLIT SEEDSEQUENCE & LOEWNER PSD MATRIX ENVELOPE
# =============================================================================


def spawn_role_rngs(
    experiment_ns: int,
    source_id: int,
    cell_id: int = 0,
    *,
    root_ns: int = EXPERIMENT_NAMESPACE_ROOT_10_6,
) -> dict[str, Any]:
    """Spawn strictly independent RNG streams keyed by `(root_ns, experiment_ns, source_id, cell_id)`."""
    entropy = [int(root_ns), int(experiment_ns), int(source_id), int(cell_id)]
    ss = np.random.SeedSequence(entropy)
    roles = ("source", "geometry", "texture", "noise_1", "noise_2", "surrogate")
    children = ss.spawn(len(roles))
    out: dict[str, Any] = {
        "entropy_tuple": entropy,
        "surrogate_seed_int": int(children[5].generate_state(1, dtype=np.uint32)[0]),
    }
    for name, ch in zip(roles, children):
        out[name] = np.random.default_rng(ch)
        out[f"{name}_seed_seq"] = ch
    return out


def loewner_psd_upper_envelope(
    A: np.ndarray,
    B: np.ndarray,
    *,
    eps: float = 1e-12,
    n_random_probes: int = 32,
) -> Tuple[np.ndarray, dict[str, float]]:
    """Construct the exact tightest Loewner PSD upper bound `M_env` dominating BOTH `A` and `B`.

    Via simultaneous congruence in `A_reg`'s whitened frame:
      C = A_reg^{-1/2} B_reg A_reg^{-1/2} = Q diag(lam) Q^T
      M_env = A_reg^{1/2} Q diag(max(lam, 1.0)) Q^T A_reg^{1/2}
    Guarantees `v^T M_env v >= max(v^T A_reg v, v^T B_reg v)` for ALL vectors `v`!
    """
    A_sym = 0.5 * (np.asarray(A, dtype=np.float64) + np.asarray(A, dtype=np.float64).T)
    B_sym = 0.5 * (np.asarray(B, dtype=np.float64) + np.asarray(B, dtype=np.float64).T)
    d = A_sym.shape[0]
    ev_a, vec_a = np.linalg.eigh(A_sym)
    ev_b, vec_b = np.linalg.eigh(B_sym)
    da = np.maximum(ev_a, float(eps))
    db = np.maximum(ev_b, float(eps))
    A_reg = (vec_a * da) @ vec_a.T
    B_reg = (vec_b * db) @ vec_b.T
    A_reg = 0.5 * (A_reg + A_reg.T)
    B_reg = 0.5 * (B_reg + B_reg.T)

    A_half = (vec_a * np.sqrt(da)) @ vec_a.T
    A_inv_half = (vec_a * (1.0 / np.sqrt(da))) @ vec_a.T
    C = A_inv_half @ B_reg @ A_inv_half
    C = 0.5 * (C + C.T)
    lam, Q = np.linalg.eigh(C)
    lam_max = np.maximum(lam, 1.0)
    M_env = A_half @ ((Q * lam_max) @ Q.T) @ A_half
    M_env = 0.5 * (M_env + M_env.T)

    diff_a = 0.5 * ((M_env - A_reg) + (M_env - A_reg).T)
    diff_b = 0.5 * ((M_env - B_reg) + (M_env - B_reg).T)
    min_eig_a = float(np.min(np.linalg.eigvalsh(diff_a)))
    min_eig_b = float(np.min(np.linalg.eigvalsh(diff_b)))
    scale = max(float(np.max(da)), float(np.max(db)), 1.0)
    tol = -1e-7 * scale
    assert min_eig_a >= tol, f"Loewner envelope failed M_env >= A: min_eig={min_eig_a}, scale={scale}"
    assert min_eig_b >= tol, f"Loewner envelope failed M_env >= B: min_eig={min_eig_b}, scale={scale}"

    # Verify quadratic forms on eigenvectors + deterministic random unit probes
    rng_p = np.random.default_rng(1061978)
    probes = np.vstack([np.eye(d), vec_a.T, vec_b.T, rng_p.standard_normal((n_random_probes, d))])
    probes /= np.maximum(np.linalg.norm(probes, axis=1, keepdims=True), 1e-12)
    q_a = np.einsum("ni,ij,nj->n", probes, diff_a, probes)
    q_b = np.einsum("ni,ij,nj->n", probes, diff_b, probes)
    min_qa = float(np.min(q_a))
    min_qb = float(np.min(q_b))
    assert min_qa >= tol and min_qb >= tol, f"Quadratic probe failure: min_qa={min_qa}, min_qb={min_qb}"

    audit = {
        "min_eig_minus_A": round(min_eig_a, 12),
        "min_eig_minus_B": round(min_eig_b, 12),
        "min_quad_minus_A": round(min_qa, 12),
        "min_quad_minus_B": round(min_qb, 12),
        "trace_A": round(float(np.trace(A_reg)), 6),
        "trace_B": round(float(np.trace(B_reg)), 6),
        "trace_env": round(float(np.trace(M_env)), 6),
    }
    return M_env, audit


# =============================================================================
# 2. DIRECTION-MATCHED RESERVED RING & BIDIRECTIONAL SURROUNDING FIT (FIX M 3262)
# =============================================================================


def fit_surrounding_proposal_bidirectional_v3(
    surf_a: Any,
    surf_b: Any,
    direction: str,
    target_voxels_exclude: np.ndarray,
    *,
    search_radius_um: float = 55.0,
    surr_r_min_um: float = 430.0,
    surr_r_max_um: float = 660.0,
) -> Tuple[Any, float, float, dict[str, Any]]:
    """Bidirectional surrounding fit with direction-matched reserved ring & ring-target overlap audit."""
    cv = load_coscientist_verifier_readonly()
    if direction not in ("A_to_B", "B_to_A"):
        raise ValueError(f"Invalid direction: {direction}")

    s_src, s_dst = (surf_a, surf_b) if direction == "A_to_B" else (surf_b, surf_a)
    r_src = np.hypot(s_src.uv_coords_um[..., 0], s_src.uv_coords_um[..., 1])
    ang_src = np.arctan2(s_src.uv_coords_um[..., 1], s_src.uv_coords_um[..., 0])
    r_dst = np.hypot(s_dst.uv_coords_um[..., 0], s_dst.uv_coords_um[..., 1])
    ang_dst = np.arctan2(s_dst.uv_coords_um[..., 1], s_dst.uv_coords_um[..., 0])

    # Reserve sector on ACTUAL source/destination surfaces matching `direction`, strictly disjoint from `tgt_excl_arr`!
    tgt_excl_arr = np.asarray(target_voxels_exclude, dtype=np.int64)

    def _disjoint_mask(surf: Any, excl_arr: np.ndarray) -> np.ndarray:
        if excl_arr.size == 0:
            return surf.valid_mask.copy()
        ids = surf.footprint.voxel_ids
        wts = surf.footprint.weights
        touches = np.isin(ids, excl_arr) & (ids >= 0) & (wts > 0.0)
        return surf.valid_mask & (~np.any(touches, axis=-1))

    non_tgt_src = _disjoint_mask(s_src, tgt_excl_arr)
    non_tgt_dst = _disjoint_mask(s_dst, tgt_excl_arr)
    ring_core_src = (
        non_tgt_src
        & (r_src >= (surr_r_min_um + 45.0))
        & (r_src <= (surr_r_max_um - 20.0))
        & (np.abs(ang_src) <= math.pi / 10.0)
    )
    r_dog_src_px = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / float(s_src.sample_pitch_um)) + 0.5)
    r_dog_dst_px = int(DOG_TRUNCATE * (DOG_SIGMA_COARSE_UM / float(s_dst.sample_pitch_um)) + 0.5)
    ring_filt_src = (
        non_tgt_src & (ndi.distance_transform_cdt(~ring_core_src, metric="chessboard") <= min(r_dog_src_px, 12))
        if np.any(ring_core_src)
        else np.zeros_like(s_src.valid_mask, dtype=bool)
    )
    ring_dst_cand = (
        non_tgt_dst
        & (r_dst >= max(0.0, surr_r_min_um + 10.0))
        & (r_dst <= (surr_r_max_um + search_radius_um + 25.0))
        & (np.abs(ang_dst) <= (math.pi / 10.0 + 0.25))
    )
    ring_filt_dst = (
        non_tgt_dst & (ndi.distance_transform_cdt(~ring_dst_cand, metric="chessboard") <= min(r_dog_dst_px, 12))
        if np.any(ring_dst_cand)
        else np.zeros_like(s_dst.valid_mask, dtype=bool)
    )
    v_ring_excl = np.union1d(
        s_src.footprint.voxels_for_mask(ring_filt_src),
        s_dst.footprint.voxels_for_mask(ring_filt_dst),
    )
    full_excl = np.union1d(tgt_excl_arr, v_ring_excl)

    fit_mask_a = _disjoint_mask(surf_a, full_excl)
    fit_mask_b = _disjoint_mask(surf_b, full_excl)
    dog_a, _, _ = cv.mask_normalized_dog(surf_a.intensities, fit_mask_a, surf_a.sample_pitch_um)
    dog_b, _, _ = cv.mask_normalized_dog(surf_b.intensities, fit_mask_b, surf_b.sample_pitch_um)

    def _fit_one(
        sf_s: Any, sf_d: Any, d_s: np.ndarray, d_d: np.ndarray, m_s: np.ndarray, m_d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float, int]:
        u_s, v_s = sf_s.uv_coords_um[..., 0], sf_s.uv_coords_um[..., 1]
        r_s = np.hypot(u_s, v_s)
        ang_s = np.arctan2(v_s, u_s)
        step_c = max(float(sf_d.sample_pitch_um), 9.0)
        n_c = int(math.ceil(search_radius_um / step_c))
        offs_c = np.linspace(-n_c * step_c, n_c * step_c, 2 * n_c + 1)
        surr_ring = m_s & (r_s >= surr_r_min_um) & (r_s <= surr_r_max_um)
        pts_idx = np.argwhere(surr_ring)
        if len(pts_idx) < 40:
            return np.eye(2), np.zeros(2), 0.0, 0
        sel = pts_idx[:: max(1, len(pts_idx) // 1100)] if len(pts_idx) > 1100 else pts_idx
        sub_uv = sf_s.uv_coords_um[sel[:, 0], sel[:, 1]]
        sub_val = d_s[sel[:, 0], sel[:, 1]]
        u0_o, v0_o = sf_d.origin_uv_um
        inv_sp = 1.0 / float(sf_d.sample_pitch_um)
        best_r, best_t = -2.0, np.zeros(2, dtype=np.float64)
        for du in offs_c:
            for dv in offs_c:
                if du * du + dv * dv > (search_radius_um + step_c) ** 2:
                    continue
                bv, bok = _fast_bilinear_sample_single(
                    d_d, m_d, (sub_uv[:, 1] + dv - v0_o) * inv_sp, (sub_uv[:, 0] + du - u0_o) * inv_sp
                )
                rv, _ = cv.masked_zncc(sub_val, bv, bok, min_valid=40)
                if np.isfinite(rv) and rv > best_r:
                    best_r, best_t = float(rv), np.array([du, dv], dtype=np.float64)

        oct_c, oct_d, oct_w = [], [], []
        step_f = float(sf_d.sample_pitch_um) * 0.75
        offs_f = np.linspace(-3.0 * step_f, 3.0 * step_f, 7)
        for k in range(8):
            a0 = -math.pi + k * (math.pi / 4.0)
            omask = surr_ring & (ang_s >= a0) & (ang_s < a0 + math.pi / 4.0)
            if int(np.count_nonzero(omask)) < 40:
                continue
            ouv = sf_s.uv_coords_um[omask]
            oval = d_s[omask]
            grid_r = np.full((len(offs_f), len(offs_f)), -2.0)
            for iu, du in enumerate(offs_f):
                for iv, dv in enumerate(offs_f):
                    bv, bok = _fast_bilinear_sample_single(
                        d_d, m_d, (ouv[:, 1] + best_t[1] + dv - v0_o) * inv_sp, (ouv[:, 0] + best_t[0] + du - u0_o) * inv_sp
                    )
                    rv, _ = cv.masked_zncc(oval, bv, bok, min_valid=30)
                    if np.isfinite(rv):
                        grid_r[iu, iv] = float(rv)
            imax = np.unravel_index(int(np.argmax(grid_r)), grid_r.shape)
            rmax = float(grid_r[imax])
            if rmax < 0.08:
                continue
            du_ref, dv_ref = float(offs_f[imax[0]]), float(offs_f[imax[1]])
            if 0 < imax[0] < len(offs_f) - 1 and 0 < imax[1] < len(offs_f) - 1:
                p3 = grid_r[imax[0] - 1 : imax[0] + 2, imax[1] - 1 : imax[1] + 2]
                if np.all(p3 > -1.5):
                    du_q, dv_q = cv._quad_subpixel_offset(p3)
                    if np.isfinite(du_q) and np.isfinite(dv_q) and abs(du_q) <= 1.0 and abs(dv_q) <= 1.0:
                        du_ref += du_q * step_f
                        dv_ref += dv_q * step_f
            oct_c.append(np.mean(ouv, axis=0))
            oct_d.append(best_t + np.array([du_ref, dv_ref]))
            oct_w.append(max(rmax, 0.05))

        if len(oct_c) >= 4:
            Phi = np.column_stack([np.asarray(oct_c), np.ones(len(oct_c))])
            W_m = np.diag(np.asarray(oct_w))
            sol = np.linalg.solve(Phi.T @ W_m @ Phi + np.diag([1e-6, 1e-6, 0.0]), Phi.T @ W_m @ np.asarray(oct_d))
            A_mat, t_vec = np.eye(2) + sol[:2, :].T, sol[2, :]
        else:
            A_mat, t_vec = np.eye(2), best_t
        pred_uv = sub_uv + np.einsum("ij,nj->ni", A_mat - np.eye(2), sub_uv) + t_vec
        bv, bok = _fast_bilinear_sample_single(
            d_d, m_d, (pred_uv[:, 1] - v0_o) * inv_sp, (pred_uv[:, 0] - u0_o) * inv_sp
        )
        sr, _ = cv.masked_zncc(sub_val, bv, bok, min_valid=30)
        return A_mat, t_vec, float(0.0 if np.isnan(sr) else sr), len(oct_c)

    A_ab, t_ab, r_ab, k_ab = _fit_one(surf_a, surf_b, dog_a, dog_b, fit_mask_a, fit_mask_b)
    A_ba, t_ba, r_ba, k_ba = _fit_one(surf_b, surf_a, dog_b, dog_a, fit_mask_b, fit_mask_a)

    # Check BOTH forward-backward cycle errors (A->B->A and B->A->B)
    ra_v = np.hypot(surf_a.uv_coords_um[..., 0], surf_a.uv_coords_um[..., 1])
    rb_v = np.hypot(surf_b.uv_coords_um[..., 0], surf_b.uv_coords_um[..., 1])
    pts_a = surf_a.uv_coords_um[fit_mask_a & (ra_v >= surr_r_min_um) & (ra_v <= surr_r_max_um - 40.0)]
    pts_b = surf_b.uv_coords_um[fit_mask_b & (rb_v >= surr_r_min_um) & (rb_v <= surr_r_max_um - 40.0)]
    if len(pts_a) > 500:
        pts_a = pts_a[:: max(1, len(pts_a) // 500)]
    if len(pts_b) > 500:
        pts_b = pts_b[:: max(1, len(pts_b) // 500)]
    fb_ab = (
        float(np.median(np.linalg.norm(np.einsum("ij,nj->ni", A_ba, np.einsum("ij,nj->ni", A_ab, pts_a) + t_ab) + t_ba - pts_a, axis=-1)))
        if len(pts_a) > 0
        else float("nan")
    )
    fb_ba = (
        float(np.median(np.linalg.norm(np.einsum("ij,nj->ni", A_ab, np.einsum("ij,nj->ni", A_ba, pts_b) + t_ba) + t_ab - pts_b, axis=-1)))
        if len(pts_b) > 0
        else float("nan")
    )
    fb_dir = fb_ab if direction == "A_to_B" else fb_ba

    v_fit_all = np.union1d(
        surf_a.footprint.voxels_for_mask(fit_mask_a),
        surf_b.footprint.voxels_for_mask(fit_mask_b),
    )

    # Direction-matched reserved ring evaluation (uses A_ab/t_ab for A_to_B and A_ba/t_ba for B_to_A!)
    A_dir, t_dir = (A_ab, t_ab) if direction == "A_to_B" else (A_ba, t_ba)
    res_zncc, res_shift = float("nan"), float("nan")
    v_ring_eval = np.empty(0, dtype=np.int64)
    if int(np.count_nonzero(ring_core_src)) >= 30 and np.any(ring_filt_dst):
        rdog_s, _, _ = cv.mask_normalized_dog(s_src.intensities, ring_filt_src, s_src.sample_pitch_um)
        rdog_d, _, _ = cv.mask_normalized_dog(s_dst.intensities, ring_filt_dst, s_dst.sample_pitch_um)
        ruv = s_src.uv_coords_um[ring_core_src]
        rval = rdog_s[ring_core_src]
        base_uv = np.einsum("ij,nj->ni", A_dir, ruv) + t_dir
        offs_r = np.linspace(-30.0, 30.0, 9)
        best_rr, best_sh = -2.0, float("nan")
        for du in offs_r:
            for dv in offs_r:
                rr, cc = s_dst.uv_to_rc(base_uv + np.array([du, dv]))
                bv, bok, _ = cv.bilinear_sample_and_support(rdog_d, ring_filt_dst, rr, cc)
                rv, _ = cv.masked_zncc(rval, bv, bok, min_valid=25)
                if np.isfinite(rv) and rv > best_rr:
                    best_rr, best_sh = float(rv), math.hypot(du, dv)
        if best_rr > -1.5:
            res_zncc, res_shift = best_rr, best_sh
        v_ring_eval = np.union1d(
            s_src.footprint.voxels_for_mask(ring_filt_src),
            s_dst.footprint.voxels_for_mask(ring_filt_dst),
        )

    fit_ring_overlap = int(np.intersect1d(v_fit_all, v_ring_eval, assume_unique=True).size)
    assert fit_ring_overlap == 0, f"Reserved ring leaked {fit_ring_overlap} voxels into surrounding fit!"
    ring_tgt_overlap = int(np.intersect1d(tgt_excl_arr, v_ring_eval, assume_unique=True).size)

    if direction == "A_to_B":
        prop = cv.ProposalFit("A_to_B", A_ab, t_ab, r_ab, fb_dir, k_ab, v_fit_all)
    else:
        prop = cv.ProposalFit("B_to_A", A_ba, t_ba, r_ba, fb_dir, k_ba, v_fit_all)

    ring_audit = {
        "actual_ring_direction": direction,
        "v_fit_ring_overlap": fit_ring_overlap,
        "v_ring_target_excl_overlap": ring_tgt_overlap,
        "ring_core_src_px": int(np.count_nonzero(ring_core_src)),
        "ring_filt_src_px": int(np.count_nonzero(ring_filt_src)),
        "ring_filt_dst_px": int(np.count_nonzero(ring_filt_dst)),
        "fb_cycle_error_ab_um": None if not math.isfinite(fb_ab) else round(fb_ab, 4),
        "fb_cycle_error_ba_um": None if not math.isfinite(fb_ba) else round(fb_ba, 4),
        "context_ring_note": "Context ring validates surrounding continuity only; it cannot validate interior target correspondence.",
    }
    return prop, res_zncc, res_shift, ring_audit


# =============================================================================
# 3. CUSTOM CURVED/PARTIAL-OVERLAP SURFACE BUILDER & IMMUTABLE LATENT SCENE
# =============================================================================


def _compute_overlap_dz_profile(
    U: np.ndarray,
    V: np.ndarray,
    overlap_geom: str,
    target_radius_um: float,
) -> np.ndarray:
    """Return per-pixel sheet normal separation `dz(U, V)` in voxels for the 4 overlap geometries."""
    r = max(float(target_radius_um), 40.0)
    if overlap_geom == "flat_subvoxel_dz0p25":
        return np.full_like(U, 0.25, dtype=np.float64)
    if overlap_geom == "flat_subvoxel_dz0p85":
        return np.full_like(U, 0.85, dtype=np.float64)
    if overlap_geom == "separated_dz2p50":
        return np.full_like(U, 2.50, dtype=np.float64)
    if overlap_geom == "tilted_partial_overlap":
        # Smooth ramp across U in [-r, +r]: left side shares voxels (0.25 vx), right half separates cleanly (2.55 vx)
        t = np.clip((U + 0.55 * r) / (1.10 * r), 0.0, 1.0)
        smooth = 3.0 * t * t - 2.0 * t * t * t
        return 0.25 + 2.35 * smooth
    if overlap_geom == "asymmetric_pinch_fold":
        # Localized pinch in upper-left quadrant reaching 0.28 vx while bulk sits at 2.40 vx (asymmetric A vs B!)
        g_pinch = np.exp(-0.5 * (((U + 0.55 * r) / (0.65 * r)) ** 2 + ((V + 0.40 * r) / (0.65 * r)) ** 2))
        return 2.40 - 2.12 * g_pinch
    raise ValueError(f"Unknown overlap_geom: {overlap_geom}")


def _build_surface_from_z_profile(
    cv: Any,
    name: str,
    volume: np.ndarray,
    pitch_um: float,
    sample_pitch_um: float,
    grid_half_extent_um: float,
    z_profile_fn: Any,
    valid_mask_override: Optional[np.ndarray] = None,
) -> Any:
    """Build a Co-Scientist `SampledSurface` on an arbitrary smooth 2D height profile `z_profile_fn(U, V)`."""
    Nz, Ny, Nx = volume.shape
    vol_cx = 0.5 * (Nx - 1) * float(pitch_um)
    vol_cy = 0.5 * (Ny - 1) * float(pitch_um)
    n_side = int(round(2.0 * float(grid_half_extent_um) / float(sample_pitch_um))) + 1
    coords_1d = np.linspace(-float(grid_half_extent_um), float(grid_half_extent_um), n_side)
    U, V = np.meshgrid(coords_1d, coords_1d)
    uv_coords = np.stack([U, V], axis=-1)

    Z = np.asarray(z_profile_fn(U, V), dtype=np.float64)
    dZ_dv, dZ_du = np.gradient(Z, float(sample_pitch_um), float(sample_pitch_um))
    X = vol_cx + U
    Y = vol_cy + V
    positions = np.stack([X, Y, Z], axis=-1)

    tu = np.stack([np.ones_like(U), np.zeros_like(U), dZ_du], axis=-1)
    tu /= np.linalg.norm(tu, axis=-1, keepdims=True)
    tv_raw = np.stack([np.zeros_like(U), np.ones_like(U), dZ_dv], axis=-1)
    tv = tv_raw - np.sum(tv_raw * tu, axis=-1, keepdims=True) * tu
    tv /= np.linalg.norm(tv, axis=-1, keepdims=True)
    normals = np.cross(tu, tv)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

    base_valid = np.ones((n_side, n_side), dtype=bool)
    if valid_mask_override is not None:
        base_valid &= np.asarray(valid_mask_override, dtype=bool)
    intensities, fp, in_bounds = cv.sample_volume_trilinear(volume, positions, float(pitch_um), base_valid)
    return cv.SampledSurface(
        name=name,
        pitch_um=float(pitch_um),
        sample_pitch_um=float(sample_pitch_um),
        origin_uv_um=(float(coords_1d[0]), float(coords_1d[0])),
        positions_um=positions,
        tangents_u=tu,
        tangents_v=tv,
        normals=normals,
        valid_mask=in_bounds,
        footprint=fp,
        intensities=intensities,
        uv_coords_um=uv_coords,
    )


def _compute_observable_truth_for_proposal(
    cv: Any,
    surf_src: Any,
    surf_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    dfield: Optional[Any],
    *,
    direction: str,
    is_unrelated: bool,
    is_pure_noise: bool,
    jump_mag: float,
) -> dict[str, Any]:
    """Compute observable landmark truth & exact landmark masks for a frozen `(surf_src, surf_dst, proposal)`."""
    n_tgt = int(np.count_nonzero(target_mask))
    eval_src = np.asarray(target_mask, dtype=bool) & surf_src.valid_mask
    h, w = target_mask.shape
    truth_obs_mask = np.zeros((h, w), dtype=bool)

    if is_pure_noise:
        return {
            "truth_type": "PURE_NOISE_NULL",
            "true_median_error_um": None,
            "true_p95_error_um": None,
            "n_target_nominal": n_tgt,
            "n_truth_observable": 0,
            "n_truth_lost": n_tgt,
            "lost_truth_frac": 1.0,
            "truth_obs_mask": truth_obs_mask,
            "eligible_landmark_ids": np.empty(0, dtype=np.int64),
            "per_pixel_error_map": np.full((h, w), np.nan, dtype=np.float64),
            "jump_mag_um": None,
        }
    if is_unrelated or dfield is None:
        return {
            "truth_type": "NO_CORRESPONDENCE",
            "true_median_error_um": None,
            "true_p95_error_um": None,
            "n_target_nominal": n_tgt,
            "n_truth_observable": 0,
            "n_truth_lost": n_tgt,
            "lost_truth_frac": 1.0,
            "truth_obs_mask": truth_obs_mask,
            "eligible_landmark_ids": np.empty(0, dtype=np.int64),
            "per_pixel_error_map": np.full((h, w), np.nan, dtype=np.float64),
            "jump_mag_um": None,
        }

    ey, ex = np.where(eval_src)
    t_pts_uv = surf_src.uv_coords_um[ey, ex]
    prop_dst_uv = proposal.predict_partner_uv(t_pts_uv)
    if direction == "A_to_B":
        true_dst_uv, inv_res, det_J, invertible = dfield.invert_forward(t_pts_uv)
    else:
        true_dst_uv = dfield.eval_F(t_pts_uv)
        y_rt, inv_res, det_J, invertible = dfield.invert_forward(true_dst_uv)
        rt_err = np.linalg.norm(y_rt - t_pts_uv, axis=-1)
        inv_res = np.maximum(inv_res, rt_err)
        invertible = invertible & (rt_err < 1e-2)
    rr_t, cc_t = surf_dst.uv_to_rc(true_dst_uv)
    _, dst_valid_ok, _ = cv.bilinear_sample_and_support(surf_dst.intensities, surf_dst.valid_mask, rr_t, cc_t)
    obs_ok = invertible & dst_valid_ok
    err_map = np.full((h, w), np.nan, dtype=np.float64)
    n_obs = int(np.count_nonzero(obs_ok))
    if n_obs > 0:
        errs = np.linalg.norm(prop_dst_uv[obs_ok] - true_dst_uv[obs_ok], axis=-1)
        truth_obs_mask[ey[obs_ok], ex[obs_ok]] = True
        err_map[ey[obs_ok], ex[obs_ok]] = errs
        med_e = round(float(np.median(errs)), 6)
        p95_e = round(float(np.percentile(errs, 95.0)), 6)
        realized = "WRONG" if med_e > SYNTH_TRUTH_TOL_UM else "CORRECT"
        elig_ids = (ey[obs_ok].astype(np.int64) * w + ex[obs_ok].astype(np.int64))
    else:
        med_e, p95_e, realized = None, None, "UNOBSERVABLE_NO_LANDMARKS"
        elig_ids = np.empty(0, dtype=np.int64)

    n_lost = int(n_tgt - n_obs)
    return {
        "truth_type": realized,
        "true_median_error_um": med_e,
        "true_p95_error_um": p95_e,
        "n_target_nominal": n_tgt,
        "n_truth_observable": n_obs,
        "n_truth_lost": n_lost,
        "lost_truth_frac": round(float(n_lost / max(n_tgt, 1)), 6),
        "truth_obs_mask": truth_obs_mask,
        "eligible_landmark_ids": elig_ids,
        "per_pixel_error_map": err_map,
        "jump_mag_um": round(float(jump_mag), 4),
    }


@dataclasses.dataclass
class ImmutableLatentScene:
    """Single immutable 3D scene separating clean signal & geometry from noise realization."""

    scene_id: str
    entropy_tuple: list[int]
    surrogate_seed: int
    parent_source_id: str
    regime: str
    intended_variant: str
    texture_family: str
    overlap_geom: str
    pitch_um: float
    sample_pitch_b_um: float
    direction: str
    target_shape: str
    target_radius_um: float
    rot_sign: int
    shear_sign: int
    is_unrelated: bool
    is_pure_noise: bool
    jump_mag_um: float
    grid_half_um: float
    sig_vol: np.ndarray
    noise_vol_1: np.ndarray
    noise_vol_2: np.ndarray
    z_profile_a_fn: Any
    z_profile_b_fn: Any
    gap_mask_a: np.ndarray
    gap_mask_b: np.ndarray
    dfield: Optional[Any]
    ref_surf_src: Any
    ref_surf_dst: Any
    target_mask: np.ndarray
    buffered_src_mask: np.ndarray
    buffered_dst_mask: np.ndarray
    frozen_proposal: Any
    truth: dict[str, Any]
    ring_audit: dict[str, Any]
    v_fit_buffered_overlap: int
    v_ring_target_buffered_overlap: int
    reserved_ring_zncc: Optional[float]
    reserved_ring_shift_um: Optional[float]


def materialize_immutable_3d_scene(
    *,
    scene_id: str,
    experiment_ns: int,
    source_id: int,
    cell_id: int = 0,
    parent_source_id: Optional[str] = None,
    regime: str = "true_match",
    intended_variant: str = "CORRECT",
    texture_family: str = "F3_voronoi_cellular",
    overlap_geom: str = "tilted_partial_overlap",
    pitch_um: float = 8.640,
    direction: str = "A_to_B",
    target_shape: str = "disk",
    target_radius_um: float = 95.0,
    jump_um: float = 0.0,
    is_unrelated: bool = False,
    is_pure_noise: bool = False,
    noise_std: float = 0.55,
    contrast_scale: float = 0.90,
    bg_rot_rad: float = 0.0,
    bg_warp_amp_um: float = 0.0,
    local_rot_rad: float = 0.0,
    local_shear: float = 0.0,
    sample_pitch_b_factor: float = 1.0,
    gap_frac: float = 0.0,
    fold_z_amp_um: float = 0.0,
    fold_lat_amp_um: float = 0.0,
    period_um: float = 56.0,
    grid_half_um: float = 680.0,
    vol_extent_um: float = 1520.0,
    force_zero_proposal: bool = False,
    pre_sampled_textures: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    fixed_bg_params: Optional[Mapping[str, Any]] = None,
) -> ImmutableLatentScene:
    """Materialize ONE immutable 3D scene with strict role-split `SeedSequence` streams."""
    cv = load_coscientist_verifier_readonly()
    rngs = spawn_role_rngs(experiment_ns, source_id, cell_id)
    rng_geom = rngs["geometry"]
    rng_tex = rngs["texture"]
    rng_n1 = rngs["noise_1"]
    rng_n2 = rngs["noise_2"]

    Nx = int(math.ceil(float(vol_extent_um) / float(pitch_um)))
    Ny = Nx
    Nz = 24
    vol_cx = 0.5 * (Nx - 1) * float(pitch_um)
    vol_cy = 0.5 * (Ny - 1) * float(pitch_um)
    z_mid = 0.5 * (Nz - 1) * float(pitch_um)

    if pre_sampled_textures is not None:
        tex_A, tex_unrel = pre_sampled_textures
    else:
        fiber_angle = float(rng_tex.uniform(0.0, math.pi))
        eff_c = 0.0 if is_pure_noise else float(contrast_scale)
        tex_A = cv._generate_2d_texture_field(
            rng_tex, texture_family, Ny, Nx, pitch_um, fiber_angle_rad=fiber_angle, period_um=period_um, contrast_scale=eff_c
        )
        tex_unrel = cv._generate_2d_texture_field(
            rng_tex, texture_family, Ny, Nx, pitch_um, fiber_angle_rad=float(rng_tex.uniform(0.0, math.pi)), period_um=period_um, contrast_scale=eff_c
        )

    # ALWAYS draw both noise arrays unconditionally from isolated streams (zero coupling to geometry!)
    noise_vol_1 = rng_n1.normal(0.0, float(noise_std), size=(Nz, Ny, Nx))
    noise_vol_2 = rng_n2.normal(0.0, float(noise_std), size=(Nz, Ny, Nx))

    if fixed_bg_params is not None:
        bg_trans = np.asarray(fixed_bg_params["bg_trans"], dtype=np.float64).copy()
        jump_dir = np.asarray(fixed_bg_params["jump_dir"], dtype=np.float64).copy()
        shape_ang = float(fixed_bg_params["shape_ang"])
    else:
        bg_trans = np.zeros(2, dtype=np.float64) if force_zero_proposal else rng_geom.uniform(-18.0, 18.0, size=2)
        jump_ang = float(rng_geom.uniform(0.0, 2.0 * math.pi))
        jump_dir = np.array([math.cos(jump_ang), math.sin(jump_ang)], dtype=np.float64)
        shape_ang = float(rng_geom.uniform(0.0, math.pi))

    n_side_a = int(round(2.0 * float(grid_half_um) / float(pitch_um))) + 1
    gap_mask_a = np.ones((n_side_a, n_side_a), dtype=bool)
    if gap_frac > 0.0:
        gf = ndi.gaussian_filter(rng_geom.standard_normal((n_side_a, n_side_a)), sigma=2.2)
        gap_mask_a = gf > np.quantile(gf, gap_frac)
    sample_pitch_b = float(pitch_um) * float(sample_pitch_b_factor)
    n_side_b = int(round(2.0 * float(grid_half_um) / sample_pitch_b)) + 1
    gap_mask_b = np.ones((n_side_b, n_side_b), dtype=bool)
    if gap_frac > 0.0:
        gfb = ndi.gaussian_filter(rng_geom.standard_normal((n_side_b, n_side_b)), sigma=2.0)
        gap_mask_b = gfb > np.quantile(gfb, gap_frac * 0.65)

    vx = (np.arange(Nx) * float(pitch_um)) - vol_cx
    vy = (np.arange(Ny) * float(pitch_um)) - vol_cy
    VX, VY = np.meshgrid(vx, vy)
    V_uv = np.stack([VX, VY], axis=-1)
    r_vol = np.hypot(VX, VY)
    shape_ext = 1.65 if target_shape == "strip" else (1.45 if target_shape == "l_shape" else 1.05)
    core_r = min(float(target_radius_um) * shape_ext + 35.0, 235.0)
    outer_r = min(core_r + 35.0, 280.0)
    t_bl = np.clip((r_vol - core_r) / max(outer_r - core_r, 1.0), 0.0, 1.0)
    unrel_blend = 1.0 - (6.0 * t_bl ** 5 - 15.0 * t_bl ** 4 + 10.0 * t_bl ** 3)
    vz = np.arange(Nz) * float(pitch_um)
    z_mid_2d = (
        z_mid + float(fold_z_amp_um) * np.exp(-0.5 * (VX / 90.0) ** 2) * np.cos(VY / 220.0)
        if fold_z_amp_um != 0.0
        else np.full_like(VX, z_mid)
    )

    if is_pure_noise:
        dfield = None
        sig_vol = np.zeros((Nz, Ny, Nx), dtype=np.float64)
    else:
        if is_unrelated:
            dfield = cv.DisplacementField(
                bg_trans_um=bg_trans,
                bg_rot_rad=bg_rot_rad,
                warp_amp_um=bg_warp_amp_um,
                tgt_jump_um=np.zeros(2),
                tgt_core_radius_um=core_r,
                tgt_outer_radius_um=outer_r,
            )
        else:
            dfield = cv.DisplacementField(
                bg_trans_um=bg_trans,
                bg_rot_rad=bg_rot_rad,
                warp_amp_um=bg_warp_amp_um,
                tgt_jump_um=float(jump_um) * jump_dir,
                tgt_core_radius_um=core_r,
                tgt_outer_radius_um=outer_r,
                tgt_local_rot_rad=float(local_rot_rad),
                tgt_local_shear=float(local_shear),
                fold_amp_um=float(fold_lat_amp_um),
            )
        x_pull = dfield.eval_F(V_uv)
        tex_B = ndi.map_coordinates(
            tex_A, [(x_pull[..., 1] + vol_cy) / float(pitch_um), (x_pull[..., 0] + vol_cx) / float(pitch_um)], order=3, mode="reflect"
        )
        tex_B = ndi.gaussian_filter(tex_B, sigma=0.35)
        if is_unrelated:
            tex_B = (1.0 - unrel_blend) * tex_B + unrel_blend * tex_unrel

        sig_vol = np.zeros((Nz, Ny, Nx), dtype=np.float64)
        for iz in range(Nz):
            az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (0.25 * float(pitch_um)), -40.0, 40.0)))
            sig_vol[iz] = (1.0 - az) * tex_A + az * tex_B

    def _z_a_fn(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        dz_map = _compute_overlap_dz_profile(U, V, overlap_geom, target_radius_um)
        zm = z_mid + float(fold_z_amp_um) * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0) if fold_z_amp_um != 0.0 else z_mid
        return zm - 0.5 * dz_map * float(pitch_um)

    def _z_b_fn(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        dz_map = _compute_overlap_dz_profile(U, V, overlap_geom, target_radius_um)
        zm = z_mid + float(fold_z_amp_um) * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0) if fold_z_amp_um != 0.0 else z_mid
        return zm + 0.5 * dz_map * float(pitch_um)

    # Canonical reference observation (`common_noise_volume`) to freeze ONE proposal & masks
    vol_ref = sig_vol + noise_vol_1
    surf_A_ref = _build_surface_from_z_profile(cv, "A", vol_ref, pitch_um, pitch_um, grid_half_um, _z_a_fn, gap_mask_a)
    surf_B_ref = _build_surface_from_z_profile(cv, "B", vol_ref, pitch_um, sample_pitch_b, grid_half_um, _z_b_fn, gap_mask_b)
    s_src_ref, s_dst_ref = (surf_A_ref, surf_B_ref) if direction == "A_to_B" else (surf_B_ref, surf_A_ref)
    target_mask = cv._make_target_mask(s_src_ref.uv_coords_um, target_shape, float(target_radius_um), angle_rad=shape_ang)

    r_s = np.hypot(s_src_ref.uv_coords_um[..., 0], s_src_ref.uv_coords_um[..., 1])
    r_d = np.hypot(s_dst_ref.uv_coords_um[..., 0], s_dst_ref.uv_coords_um[..., 1])
    actual_r = float(np.max(r_s[target_mask])) if np.any(target_mask) else float(target_radius_um) * shape_ext
    r_excl_s = min(actual_r + 245.0, 415.0)
    r_excl_d = min(actual_r + 310.0, 425.0)
    exact_excl = np.union1d(
        s_src_ref.footprint.voxels_for_mask(r_s <= r_excl_s),
        s_dst_ref.footprint.voxels_for_mask(r_d <= r_excl_d),
    )

    if force_zero_proposal:
        prop = cv.ProposalFit(direction, np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64), float("nan"), 0.0, 8, np.empty(0, dtype=np.int64))
        res_z, res_s = float("nan"), float("nan")
        ring_aud = {
            "actual_ring_direction": direction,
            "v_fit_ring_overlap": 0,
            "v_ring_target_excl_overlap": 0,
            "ring_core_src_px": 0,
            "ring_filt_src_px": 0,
            "ring_filt_dst_px": 0,
            "fb_cycle_error_ab_um": 0.0,
            "fb_cycle_error_ba_um": 0.0,
            "context_ring_note": "Zero proposal override (no surrounding fit).",
        }
    else:
        prop, res_z, res_s, ring_aud = fit_surrounding_proposal_bidirectional_v3(
            surf_A_ref, surf_B_ref, direction=direction, target_voxels_exclude=exact_excl
        )

    v_buf, buf_src, buf_dst = trace_buffered_target_evaluation_voxels(
        s_src_ref, s_dst_ref, target_mask, prop, search_radius_um=65.0, include_dog_buffer=True
    )
    ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
    n_refits = 0
    while ov_buf.size > 0 and n_refits < 3 and (not force_zero_proposal):
        exact_excl = np.union1d(exact_excl, v_buf)
        prop, res_z, res_s, ring_aud = fit_surrounding_proposal_bidirectional_v3(
            surf_A_ref, surf_B_ref, direction=direction, target_voxels_exclude=exact_excl
        )
        v_buf, buf_src, buf_dst = trace_buffered_target_evaluation_voxels(
            s_src_ref, s_dst_ref, target_mask, prop, search_radius_um=65.0, include_dog_buffer=True
        )
        ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
        n_refits += 1

    if ov_buf.size > 0 and prop.v_fit_ids.size > 0:
        t_s = np.any(np.isin(s_src_ref.footprint.voxel_ids, prop.v_fit_ids) & (s_src_ref.footprint.voxel_ids >= 0) & (s_src_ref.footprint.weights > 0), axis=-1)
        t_d = np.any(np.isin(s_dst_ref.footprint.voxel_ids, prop.v_fit_ids) & (s_dst_ref.footprint.voxel_ids >= 0) & (s_dst_ref.footprint.weights > 0), axis=-1)
        buf_src = buf_src & (~t_s)
        buf_dst = buf_dst & (~t_d)
        v_buf = np.union1d(s_src_ref.footprint.voxels_for_mask(buf_src), s_dst_ref.footprint.voxels_for_mask(buf_dst))
        ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
    assert ov_buf.size == 0, f"Fit/buffered-target overlap {ov_buf.size} in {scene_id}"

    # Verify reserved ring vs actual buffered target overlap
    v_ring_buf_ov = int(ring_aud.get("v_ring_target_excl_overlap", 0))
    truth = _compute_observable_truth_for_proposal(
        cv, s_src_ref, s_dst_ref, target_mask, prop, dfield,
        direction=direction, is_unrelated=is_unrelated, is_pure_noise=is_pure_noise, jump_mag=jump_um,
    )

    rot_sgn = 1 if local_rot_rad > 1e-9 else (-1 if local_rot_rad < -1e-9 else 0)
    shr_sgn = 1 if local_shear > 1e-9 else (-1 if local_shear < -1e-9 else 0)
    return ImmutableLatentScene(
        scene_id=scene_id,
        entropy_tuple=rngs["entropy_tuple"],
        surrogate_seed=int(rngs["surrogate_seed_int"]),
        parent_source_id=parent_source_id or f"SRC_{experiment_ns}_{source_id:03d}",
        regime=regime,
        intended_variant=intended_variant,
        texture_family=texture_family,
        overlap_geom=overlap_geom,
        pitch_um=float(pitch_um),
        sample_pitch_b_um=float(sample_pitch_b),
        direction=direction,
        target_shape=target_shape,
        target_radius_um=float(target_radius_um),
        rot_sign=rot_sgn,
        shear_sign=shr_sgn,
        is_unrelated=bool(is_unrelated),
        is_pure_noise=bool(is_pure_noise),
        jump_mag_um=float(jump_um),
        grid_half_um=float(grid_half_um),
        sig_vol=sig_vol,
        noise_vol_1=noise_vol_1,
        noise_vol_2=noise_vol_2,
        z_profile_a_fn=_z_a_fn,
        z_profile_b_fn=_z_b_fn,
        gap_mask_a=gap_mask_a,
        gap_mask_b=gap_mask_b,
        dfield=dfield,
        ref_surf_src=s_src_ref,
        ref_surf_dst=s_dst_ref,
        target_mask=target_mask,
        buffered_src_mask=buf_src,
        buffered_dst_mask=buf_dst,
        frozen_proposal=prop,
        truth=truth,
        ring_audit=ring_aud,
        v_fit_buffered_overlap=int(ov_buf.size),
        v_ring_target_buffered_overlap=v_ring_buf_ov,
        reserved_ring_zncc=None if not math.isfinite(res_z) else round(float(res_z), 6),
        reserved_ring_shift_um=None if not math.isfinite(res_s) else round(float(res_s), 4),
    )


def recompute_truth_and_retrace_after_override(
    scene: ImmutableLatentScene,
    new_affine_A: np.ndarray,
    new_trans_um: np.ndarray,
) -> ImmutableLatentScene:
    """Fix M 3307: override proposal AND recompute exact buffered trace + observable landmark truth."""
    cv = load_coscientist_verifier_readonly()
    prop_new = dataclasses.replace(
        scene.frozen_proposal,
        affine_A=np.asarray(new_affine_A, dtype=np.float64).copy(),
        trans_um=np.asarray(new_trans_um, dtype=np.float64).copy(),
    )
    v_buf, buf_src, buf_dst = trace_buffered_target_evaluation_voxels(
        scene.ref_surf_src, scene.ref_surf_dst, scene.target_mask, prop_new, search_radius_um=65.0, include_dog_buffer=True
    )
    ov_buf = int(np.intersect1d(prop_new.v_fit_ids, v_buf, assume_unique=True).size)
    truth_new = _compute_observable_truth_for_proposal(
        cv, scene.ref_surf_src, scene.ref_surf_dst, scene.target_mask, prop_new, scene.dfield,
        direction=scene.direction, is_unrelated=scene.is_unrelated, is_pure_noise=scene.is_pure_noise,
        jump_mag=scene.jump_mag_um,
    )
    return dataclasses.replace(
        scene,
        frozen_proposal=prop_new,
        buffered_src_mask=buf_src,
        buffered_dst_mask=buf_dst,
        truth=truth_new,
        v_fit_buffered_overlap=ov_buf,
    )


def observe_immutable_scene(
    scene: ImmutableLatentScene,
    noise_mode: str,
) -> dict[str, Any]:
    """Sample an `ImmutableLatentScene` under `noise_mode`, asserting 100% geometry/truth/mask invariance."""
    cv = load_coscientist_verifier_readonly()
    if noise_mode == "common_noise_volume":
        vol_a = scene.sig_vol + scene.noise_vol_1
        vol_b = scene.sig_vol + scene.noise_vol_1
    elif noise_mode == "independent_second_noise":
        vol_a = scene.sig_vol + scene.noise_vol_1
        vol_b = scene.sig_vol + scene.noise_vol_2
    elif noise_mode == "shared_signal_only":
        vol_a = scene.sig_vol.copy()
        vol_b = scene.sig_vol.copy()
    else:
        raise ValueError(f"Unknown noise_mode: {noise_mode}")

    surf_a = _build_surface_from_z_profile(
        cv, "A", vol_a, scene.pitch_um, scene.pitch_um, scene.grid_half_um, scene.z_profile_a_fn, scene.gap_mask_a
    )
    surf_b = _build_surface_from_z_profile(
        cv, "B", vol_b, scene.pitch_um, scene.sample_pitch_b_um, scene.grid_half_um, scene.z_profile_b_fn, scene.gap_mask_b
    )
    s_src, s_dst = (surf_a, surf_b) if scene.direction == "A_to_B" else (surf_b, surf_a)

    # Hard invariance assertions required by Ada Section 4 Item 1!
    for s_new, s_ref in ((s_src, scene.ref_surf_src), (s_dst, scene.ref_surf_dst)):
        assert np.array_equal(s_new.positions_um, s_ref.positions_um), "positions_um drifted across noise_mode!"
        assert np.array_equal(s_new.valid_mask, s_ref.valid_mask), "valid_mask drifted across noise_mode!"
        assert np.array_equal(s_new.footprint.voxel_ids, s_ref.footprint.voxel_ids), "voxel_ids drifted!"
        assert np.array_equal(s_new.footprint.weights, s_ref.footprint.weights), "weights drifted!"

    truth_check = _compute_observable_truth_for_proposal(
        cv, s_src, s_dst, scene.target_mask, scene.frozen_proposal, scene.dfield,
        direction=scene.direction, is_unrelated=scene.is_unrelated, is_pure_noise=scene.is_pure_noise,
        jump_mag=scene.jump_mag_um,
    )
    assert truth_check["truth_type"] == scene.truth["truth_type"]
    assert truth_check["true_median_error_um"] == scene.truth["true_median_error_um"]
    assert np.array_equal(truth_check["eligible_landmark_ids"], scene.truth["eligible_landmark_ids"])

    return {
        "scene": scene,
        "noise_mode": noise_mode,
        "surface_src": s_src,
        "surface_dst": s_dst,
        "target_mask": scene.target_mask,
        "buffered_src_mask": scene.buffered_src_mask,
        "buffered_dst_mask": scene.buffered_dst_mask,
        "proposal": scene.frozen_proposal,
        "truth": scene.truth,
    }


# =============================================================================
# 4. CONTINUOUS-PARENT SOURCE GENERATOR (FIX M 3992 / 4013 / 4201)
# =============================================================================


@dataclasses.dataclass
class ContinuousParentSource:
    """One continuous physical latent sheet pair reused across resampling pitches & direction reversal."""

    parent_source_id: str
    entropy_tuple: list[int]
    texture_family: str
    master_pitch_um: float
    master_half_um: float
    master_tex_a: np.ndarray
    master_tex_unrel: np.ndarray
    bg_trans: np.ndarray
    jump_dir: np.ndarray
    shape_ang: float
    bg_rot_rad: float
    bg_warp_amp_um: float


def materialize_continuous_parent_source(
    *,
    experiment_ns: int,
    source_idx: int,
    texture_family: str = "F3_voronoi_cellular",
    master_pitch_um: float = 2.0,
    master_half_um: float = 820.0,
    contrast_scale: float = 0.90,
    period_um: float = 56.0,
    bg_rot_rad: float = 0.05,
    bg_warp_amp_um: float = 6.0,
) -> ContinuousParentSource:
    """Create ONE continuous physical sheet pair on a fine `2.0 µm` carrier grid with fixed latent partner geometry."""
    cv = load_coscientist_verifier_readonly()
    rngs = spawn_role_rngs(experiment_ns, source_idx, cell_id=999)
    n_master = int(round(2.0 * float(master_half_um) / float(master_pitch_um))) + 1
    ang_a = float(rngs["texture"].uniform(0.0, math.pi))
    ang_u = float(rngs["texture"].uniform(0.0, math.pi))
    tex_a = cv._generate_2d_texture_field(
        rngs["texture"], texture_family, n_master, n_master, float(master_pitch_um),
        fiber_angle_rad=ang_a, period_um=period_um, contrast_scale=contrast_scale,
    )
    tex_u = cv._generate_2d_texture_field(
        rngs["texture"], texture_family, n_master, n_master, float(master_pitch_um),
        fiber_angle_rad=ang_u, period_um=period_um, contrast_scale=contrast_scale,
    )
    bg_trans = rngs["source"].uniform(-16.0, 16.0, size=2)
    j_ang = float(rngs["source"].uniform(0.0, 2.0 * math.pi))
    jump_dir = np.array([math.cos(j_ang), math.sin(j_ang)], dtype=np.float64)
    shape_ang = float(rngs["source"].uniform(0.0, math.pi))
    return ContinuousParentSource(
        parent_source_id=f"CPARENT_{experiment_ns}_S{source_idx:02d}",
        entropy_tuple=rngs["entropy_tuple"],
        texture_family=texture_family,
        master_pitch_um=float(master_pitch_um),
        master_half_um=float(master_half_um),
        master_tex_a=tex_a,
        master_tex_unrel=tex_u,
        bg_trans=bg_trans,
        jump_dir=jump_dir,
        shape_ang=shape_ang,
        bg_rot_rad=float(bg_rot_rad),
        bg_warp_amp_um=float(bg_warp_amp_um),
    )


def _resample_continuous_parent_to_pitch(
    parent: ContinuousParentSource,
    pitch_um: float,
    vol_extent_um: float = 1520.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Anti-aliased resampling of continuous `2.0 µm` parent textures onto a `pitch_um` CT grid."""
    Nx = int(math.ceil(float(vol_extent_um) / float(pitch_um)))
    Ny = Nx
    vol_cx = 0.5 * (Nx - 1) * float(pitch_um)
    vol_cy = 0.5 * (Ny - 1) * float(pitch_um)
    vx = (np.arange(Nx) * float(pitch_um)) - vol_cx
    vy = (np.arange(Ny) * float(pitch_um)) - vol_cy
    VX, VY = np.meshgrid(vx, vy)
    sig_aa = max(0.35 * (float(pitch_um) / parent.master_pitch_um), 0.5)
    ta_s = ndi.gaussian_filter(parent.master_tex_a, sigma=sig_aa)
    tu_s = ndi.gaussian_filter(parent.master_tex_unrel, sigma=sig_aa)
    mc = (parent.master_tex_a.shape[0] - 1) * 0.5
    rr = (VY / parent.master_pitch_um) + mc
    cc = (VX / parent.master_pitch_um) + mc
    ta_grid = ndi.map_coordinates(ta_s, [rr, cc], order=3, mode="reflect")
    tu_grid = ndi.map_coordinates(tu_s, [rr, cc], order=3, mode="reflect")
    return ta_grid, tu_grid


def realize_scene_from_continuous_parent(
    parent: ContinuousParentSource,
    *,
    experiment_ns: int,
    source_idx: int,
    cell_id: int,
    scene_id: str,
    pitch_um: float,
    direction: str,
    overlap_geom: str,
    target_shape: str = "disk",
    target_radius_um: float = 95.0,
    intended_variant: str = "CORRECT",
    jump_um: float = 0.0,
    local_rot_rad: float = 0.0,
    local_shear: float = 0.0,
    is_unrelated: bool = False,
    noise_std: float = 0.40,
    fold_z_amp_um: float = 0.0,
    fold_lat_amp_um: float = 0.0,
    gap_frac: float = 0.0,
) -> ImmutableLatentScene:
    """Realize an `ImmutableLatentScene` by resampling ONE `ContinuousParentSource` at `pitch_um` & `direction`."""
    ta_g, tu_g = _resample_continuous_parent_to_pitch(parent, pitch_um)
    return materialize_immutable_3d_scene(
        scene_id=scene_id,
        experiment_ns=experiment_ns,
        source_id=source_idx,
        cell_id=cell_id,
        parent_source_id=parent.parent_source_id,
        regime=f"cparent_{overlap_geom}",
        intended_variant=intended_variant,
        texture_family=parent.texture_family,
        overlap_geom=overlap_geom,
        pitch_um=pitch_um,
        direction=direction,
        target_shape=target_shape,
        target_radius_um=target_radius_um,
        jump_um=jump_um,
        is_unrelated=is_unrelated,
        is_pure_noise=False,
        noise_std=noise_std,
        bg_rot_rad=parent.bg_rot_rad,
        bg_warp_amp_um=parent.bg_warp_amp_um,
        local_rot_rad=local_rot_rad,
        local_shear=local_shear,
        fold_z_amp_um=fold_z_amp_um,
        fold_lat_amp_um=fold_lat_amp_um,
        gap_frac=gap_frac,
        pre_sampled_textures=(ta_g, tu_g),
        fixed_bg_params={
            "bg_trans": parent.bg_trans,
            "jump_dir": parent.jump_dir,
            "shape_ang": parent.shape_ang,
        },
    )


# =============================================================================
# 5. REPAIRED AFFINE CI (LOEWNER PSD + FULL LANDMARKS + 4-BATCH MC STABILITY)
# =============================================================================


def _compute_repaired_affine_ci_v106(
    fit_pack: Mapping[str, Any],
    eval_mask_src: np.ndarray,
    un: np.ndarray,
    n_eff: float,
    sample_pitch_um: float,
    *,
    ci_seed: int,
    ci_post_lo: float,
    ci_post_hi: float,
    ell_max: float,
    r_warp_bic: float,
    truth_err_map: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Loewner-PSD Bartlett+Student-t CI evaluated on 100% of eval landmarks across 4 independent MC batches."""
    cfg = FROZEN_ROUND10_6_CONFIG
    bok = fit_pack["bok"]
    theta = fit_pack["theta"]
    resid = fit_pack["resid"]
    gx_s = fit_pack["gx_s"]
    gy_s = fit_pack["gy_s"]
    Lambda = fit_pack["Lambda"]
    n_ok = int(fit_pack["n_ok"])
    n_eval = int(len(un))
    ub0, ub1 = un[bok, 0], un[bok, 1]
    J = np.column_stack([gx_s, gy_s, gx_s * ub0, gx_s * ub1, gy_s * ub0, gy_s * ub1])
    scores = J * resid[:, None]

    ys_all, xs_all = np.where(eval_mask_src)
    ys, xs = ys_all[bok], xs_all[bok]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    L = min(int(cfg["exp_a4_ci_bartlett_max_lag_px"]), max(2, min(bh, bw) // 2))
    ph = 1 << int(math.ceil(math.log2(bh + L + 1)))
    pw = 1 << int(math.ceil(math.log2(bw + L + 1)))

    S_fft = []
    for k in range(6):
        grid_k = np.zeros((bh, bw), dtype=np.float64)
        grid_k[ys - y0, xs - x0] = scores[:, k]
        S_fft.append(np.fft.rfft2(grid_k, s=(ph, pw)))

    dy_idx = np.concatenate([np.arange(0, L + 1), np.arange(ph - L, ph)])
    dx_idx = np.concatenate([np.arange(0, L + 1), np.arange(pw - L, pw)])
    dy_val = np.concatenate([np.arange(0, L + 1), np.arange(-L, 0)])
    dx_val = np.concatenate([np.arange(0, L + 1), np.arange(-L, 0)])
    DY, DX = np.meshgrid(dy_val, dx_val, indexing="ij")
    R_lag = np.hypot(DY, DX)
    W_lag = np.where(R_lag <= L, np.maximum(0.0, 1.0 - R_lag / (L + 1.0)), 0.0)

    M_bart = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        for j in range(i, 6):
            cc_ij = np.fft.irfft2(S_fft[i] * np.conj(S_fft[j]), s=(ph, pw))
            val = float(np.sum(W_lag * cc_ij[np.ix_(dy_idx, dx_idx)]))
            M_bart[i, j] = val
            M_bart[j, i] = val

    eff_n = max(8.0, min(float(n_eff), float(n_ok)))
    sigma_res2 = float(np.mean(resid ** 2))
    H_raw = J.T @ J
    M_iid_eff = H_raw * (sigma_res2 * (n_ok / eff_n))

    M_bart = 0.5 * (M_bart + M_bart.T)
    ev_b, vec_b = np.linalg.eigh(M_bart)
    M_bart_psd = (vec_b * np.maximum(ev_b, 0.0)) @ vec_b.T
    # Fix M 1978: exact Loewner PSD upper envelope (guaranteed M_psd >= M_bart_psd AND M_psd >= M_iid_eff!)
    M_psd, loewner_meat_audit = loewner_psd_upper_envelope(M_bart_psd, M_iid_eff, eps=1e-12)

    df_t = max(float(eff_n) - 6.0, 4.0)
    dof_scale = float(eff_n) / df_t
    H_reg = H_raw + float(n_ok) * Lambda + 1e-3 * np.eye(6)
    try:
        H_inv = np.linalg.inv(H_reg)
        t_mult = float(stats.t.ppf(0.975, df=df_t) / 1.959963984540054)
        cov_sand = (dof_scale * (t_mult ** 2)) * (H_inv @ M_psd @ H_inv)
        cov_gn_floor = (2.0 * dof_scale * sigma_res2 * (n_ok / eff_n)) * (H_inv @ H_raw @ H_inv)
        cov_theta, loewner_cov_audit = loewner_psd_upper_envelope(cov_sand, cov_gn_floor, eps=1e-9)
        floor_v = (float(cfg["exp_a4_ci_floor_pitch_frac"]) * float(sample_pitch_um)) ** 2
        cov_theta[0, 0] += floor_v
        cov_theta[1, 1] += floor_v
    except np.linalg.LinAlgError:
        cov_theta = np.eye(6) * (50.0 ** 2)
        loewner_cov_audit = {"min_eig_minus_A": 0.0, "min_eig_minus_B": 0.0, "min_quad_minus_A": 0.0, "min_quad_minus_B": 0.0}

    eig_t = np.linalg.eigvalsh(0.5 * (cov_theta[:2, :2] + cov_theta[:2, :2].T))
    crlb_max_um = float(math.sqrt(max(float(eig_t[-1]), 1e-9)))

    # Fix M 2002 / 2018: evaluate point median & ALL Student-t draws on 100% of eval landmarks (ZERO subsampling!)
    w_norms_eval = np.hypot(fit_pack["wu"], fit_pack["wv"])
    w_norms_surv = w_norms_eval[bok]
    e_med_eval = float(np.median(w_norms_eval))
    e_med_surv = float(np.median(w_norms_surv))

    ev_p, evec_p = np.linalg.eigh(0.5 * (cov_theta + cov_theta.T))
    cov_psd = (evec_p * np.maximum(ev_p, 1e-9)) @ evec_p.T
    t_mult_norm = float(stats.t.ppf(0.975, df=df_t) / 1.959963984540054)

    # Fix M 2007: 4 independent batches of 250 Student-t draws -> check endpoint stability across tolerance!
    k_batches = int(cfg["mc_ci_n_batches"])
    b_draws = int(cfg["mc_ci_draws_per_batch"])
    ss_ci = np.random.SeedSequence([1062007, int(ci_seed)]).spawn(k_batches)
    batch_los: list[float] = []
    batch_his: list[float] = []
    all_med_draws: list[np.ndarray] = []
    u0_all = un[:, 0]
    u1_all = un[:, 1]
    ell_warp = -0.5 * float(n_eff) * math.log(max(1.0 - r_warp_bic ** 2, 0.01))
    use_rigid_env = bool(
        math.isfinite(ci_post_lo)
        and math.isfinite(ci_post_hi)
        and ell_warp <= float(ell_max) + float(cfg["exp_a4_ci_envelope_bic_lift_ll"])
    )

    for b_idx in range(k_batches):
        rng_b = np.random.default_rng(ss_ci[b_idx])
        z_d = rng_b.multivariate_normal(np.zeros(6), cov_psd, size=b_draws)
        chi_d = rng_b.chisquare(df_t, size=b_draws)
        t_sc = np.sqrt(df_t / np.maximum(chi_d, 1e-6))
        dr = theta[None, :] + (z_d / max(t_mult_norm, 1.0)) * t_sc[:, None]
        wu_d = dr[:, 0:1] + dr[:, 2:3] * u0_all[None, :] + dr[:, 3:4] * u1_all[None, :]
        wv_d = dr[:, 1:2] + dr[:, 4:5] * u0_all[None, :] + dr[:, 5:6] * u1_all[None, :]
        med_b = np.median(np.hypot(wu_d, wv_d), axis=1)
        all_med_draws.append(med_b)
        blo = float(np.percentile(med_b, 2.5))
        bhi = float(np.percentile(med_b, 97.5))
        if use_rigid_env:
            blo = min(blo, float(ci_post_lo))
            bhi = max(bhi, float(ci_post_hi))
        batch_los.append(blo)
        batch_his.append(bhi)

    pooled_draws = np.concatenate(all_med_draws, axis=0)
    ci_lo = float(np.percentile(pooled_draws, 2.5))
    ci_hi = float(np.percentile(pooled_draws, 97.5))
    if use_rigid_env:
        ci_lo = min(ci_lo, float(ci_post_lo))
        ci_hi = max(ci_hi, float(ci_post_hi))

    upper_straddles_batches = bool((min(batch_his) <= SYNTH_TRUTH_TOL_UM) and (max(batch_his) > SYNTH_TRUTH_TOL_UM))
    lower_straddles_batches = bool((min(batch_los) <= SYNTH_TRUTH_TOL_UM) and (max(batch_los) > SYNTH_TRUTH_TOL_UM))

    # Optional same-landmark comparison when simulation truth_err_map is provided
    true_med_on_eval = None
    true_med_on_surv = None
    if truth_err_map is not None:
        te_eval = truth_err_map[ys_all, xs_all]
        te_eval = te_eval[np.isfinite(te_eval)]
        te_surv = truth_err_map[ys, xs]
        te_surv = te_surv[np.isfinite(te_surv)]
        if te_eval.size > 0:
            true_med_on_eval = round(float(np.median(te_eval)), 4)
        if te_surv.size > 0:
            true_med_on_surv = round(float(np.median(te_surv)), 4)

    return {
        "e_med_um": e_med_eval,
        "e_med_on_surviving_um": e_med_surv,
        "ci_lo_um": ci_lo,
        "ci_hi_um": ci_hi,
        "crlb_max_um": crlb_max_um,
        "ell_warp": ell_warp,
        "n_eval_landmarks": n_eval,
        "n_fit_surviving_landmarks": n_ok,
        "lost_fit_coverage_frac": round(float((n_eval - n_ok) / max(n_eval, 1)), 6),
        "mc_batch_ci_lo_range_um": round(float(max(batch_los) - min(batch_los)), 4),
        "mc_batch_ci_hi_range_um": round(float(max(batch_his) - min(batch_his)), 4),
        "mc_upper_batch_straddles_tol": upper_straddles_batches,
        "mc_lower_batch_straddles_tol": lower_straddles_batches,
        "loewner_meat_audit": loewner_meat_audit,
        "loewner_cov_audit": loewner_cov_audit,
        "true_median_on_eval_um": true_med_on_eval,
        "true_median_on_surviving_um": true_med_on_surv,
    }


# =============================================================================
# 6. DEPENDENCE-PRESERVING 3D SHARED-FOOTPRINT OPERATOR NULL (ITEM 6)
# =============================================================================


def compute_3d_shared_footprint_operator_null(
    cv: Any,
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    dog_surf: Mapping[str, Any],
    *,
    surrogate_seed: int,
    n_surrogates: int = int(FROZEN_ROUND10_6_CONFIG["op_null_n_surrogates"]),
    axial_psf_sigma_vx: float = float(FROZEN_ROUND10_6_CONFIG["op_null_axial_psf_sigma_vx"]),
) -> dict[str, Any]:
    """Generate 3D single-volume null fields pushed simultaneously through `T_A` and `T_B` + signed DoG + search.

    Each surrogate volume `U^(m)` has independent 2D tangential-spectrum-matched slices along the
    dominant sheet-normal axis, blurred along that axis by a short-range CT partial-volume PSF
    (`sigma = 0.55 vx`). Both surfaces sample the SAME 3D volume `U^(m)` through their exact
    `TrilinearFootprint`, then undergo the exact same mask-normalized DoG filter and lag + affine search.
    """
    vol_shape = tuple(int(x) for x in src.footprint.volume_shape)
    nz, ny, nx = vol_shape
    ids_a = src.footprint.voxel_ids
    wts_a = src.footprint.weights
    ids_b = dst.footprint.voxel_ids
    wts_b = dst.footprint.weights

    au, av = np.where(fmask_src)
    bu, bv = np.where(fmask_dst)
    if au.size < 64 or bu.size < 64:
        return {"valid": False, "reason": "INSUFFICIENT_FILTER_MASK", "n_surrogates": 0}

    ia_sub = ids_a[au, av]
    wa_sub = wts_a[au, av].astype(np.float64)
    ib_sub = ids_b[bu, bv]
    wb_sub = wts_b[bu, bv].astype(np.float64)

    pos_a = (ia_sub >= 0) & (wa_sub > 1e-12)
    pos_b = (ib_sub >= 0) & (wb_sub > 1e-12)
    if (not np.any(pos_a)) or (not np.any(pos_b)):
        return {"valid": False, "reason": "EMPTY_FOOTPRINT", "n_surrogates": 0}

    all_v = np.concatenate([ia_sub[pos_a], ib_sub[pos_b]])
    vz = all_v // (ny * nx)
    vrem = all_v % (ny * nx)
    vy = vrem // nx
    vx = vrem % nx

    pad = 2
    z0, z1 = max(0, int(vz.min()) - pad), min(nz - 1, int(vz.max()) + pad)
    y0, y1 = max(0, int(vy.min()) - pad), min(ny - 1, int(vy.max()) + pad)
    x0, x1 = max(0, int(vx.min()) - pad), min(nx - 1, int(vx.max()) + pad)
    bz, by, bx = (z1 - z0 + 1), (y1 - y0 + 1), (x1 - x0 + 1)

    # Identify dominant sheet-normal axis from active slab geometry (smallest extent -> thin normal axis!)
    dims = (bz, by, bx)
    ax_n = int(np.argmin(dims))
    tan_axes = [ax for ax in (0, 1, 2) if ax != ax_n]
    h_t, w_t = dims[tan_axes[0]], dims[tan_axes[1]]
    use_sparse_3d = bool((bz * by * bx) > 2_000_000)

    wa_clean = np.where(pos_a, wa_sub, 0.0)
    wb_clean = np.where(pos_b, wb_sub, 0.0)

    if use_sparse_3d:
        # Memory-safe exact sparse 3x3x3 3D Gaussian-PSF single-volume null on huge curved real-CT slabs!
        u_vids = np.unique(all_v)
        n_act = int(u_vids.size)
        idx_a = np.searchsorted(u_vids, np.where(pos_a, ia_sub, u_vids[0])).astype(np.int32)
        idx_b = np.searchsorted(u_vids, np.where(pos_b, ib_sub, u_vids[0])).astype(np.int32)
        uz = u_vids // (ny * nx)
        urem = u_vids % (ny * nx)
        uy = urem // nx
        ux = urem % nx
        sig_n = max(float(axial_psf_sigma_vx), 1e-3)
        sig_t = 1.10
        offs_27: list[Tuple[int, int, int, float]] = []
        for dz_o in (-1, 0, 1):
            for dy_o in (-1, 0, 1):
                for dx_o in (-1, 0, 1):
                    d_tup = (dz_o, dy_o, dx_o)
                    dn = d_tup[ax_n]
                    dt1, dt2 = d_tup[tan_axes[0]], d_tup[tan_axes[1]]
                    gw = math.exp(-0.5 * ((dn / sig_n) ** 2 + (dt1 / sig_t) ** 2 + (dt2 / sig_t) ** 2))
                    if gw > 1e-4:
                        offs_27.append((dz_o, dy_o, dx_o, gw))
        g_norm = math.sqrt(sum(o[3] ** 2 for o in offs_27))
        gw_list = [o[3] / g_norm for o in offs_27]
        nvid_parts = [
            ((np.clip(uz + dz_o, 0, nz - 1) * ny + np.clip(uy + dy_o, 0, ny - 1)) * nx + np.clip(ux + dx_o, 0, nx - 1))
            for dz_o, dy_o, dx_o, _ in offs_27
        ]
        supp_vids = np.unique(np.concatenate(nvid_parts))
        n_supp = int(supp_vids.size)
        supp_idx_list = [np.searchsorted(supp_vids, nv).astype(np.int32) for nv in nvid_parts]
        az_l = ay_l = ax_l = bz_l = by_l = bx_l = np.empty(0, dtype=np.int32)
        amp_tan = np.empty((1, 1), dtype=np.float64)
    else:
        u_vids = np.empty(0, dtype=np.int64)
        n_act = n_supp = 0
        idx_a = idx_b = np.empty(0, dtype=np.int32)
        gw_list = []
        supp_idx_list = []

        # Pre-unpack local slab coordinates for fast vectorized gather
        def _unpack_local(ids_m: np.ndarray, pos_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            safe_id = np.where(pos_m, ids_m, 0)
            lz = (safe_id // (ny * nx)) - z0
            rem = safe_id % (ny * nx)
            ly = (rem // nx) - y0
            lx = (rem % nx) - x0
            return (
                np.where(pos_m, lz, 0).astype(np.int32),
                np.where(pos_m, ly, 0).astype(np.int32),
                np.where(pos_m, lx, 0).astype(np.int32),
            )

        az_l, ay_l, ax_l = _unpack_local(ia_sub, pos_a)
        bz_l, by_l, bx_l = _unpack_local(ib_sub, pos_b)

        # Measure empirical 2D tangential amplitude spectrum from observed source intensities (no oracle!)
        src_in = np.where(fmask_src & np.isfinite(src.intensities), src.intensities, 0.0)
        mu_s = float(np.mean(src_in[fmask_src]))
        sd_s = max(float(np.std(src_in[fmask_src])), 1e-6)
        s_norm_2d = np.where(fmask_src, (src_in - mu_s) / sd_s, 0.0)
        tmpl = np.zeros((h_t, w_t), dtype=np.float64)
        ch = min(h_t, s_norm_2d.shape[0])
        cw = min(w_t, s_norm_2d.shape[1])
        y_s0 = (s_norm_2d.shape[0] - ch) // 2
        x_s0 = (s_norm_2d.shape[1] - cw) // 2
        y_t0 = (h_t - ch) // 2
        x_t0 = (w_t - cw) // 2
        tmpl[y_t0 : y_t0 + ch, x_t0 : x_t0 + cw] = s_norm_2d[y_s0 : y_s0 + ch, x_s0 : x_s0 + cw]
        amp_tan = np.abs(np.fft.rfft2(tmpl))
        amp_tan[0, 0] = 0.0
        if float(np.sum(amp_tan)) <= 1e-9:
            amp_tan = np.ones_like(amp_tan)

    # Precompute exact shift sampling coordinates ONCE (reused across all M_op surrogates!)
    eval_mask_src = dog_surf["eval_mask_src"]
    valid_dst = dog_surf["valid_dst"]
    offsets_1d = dog_surf["offsets_1d"]
    step_um = float(dog_surf["step_um"])
    n_grid = len(offsets_1d)
    cidx = int(dog_surf["center_idx"])
    n_ov_grid = dog_surf["n_ov_grid"]
    src_uv = src.uv_coords_um[eval_mask_src]
    uv_rel = src_uv - np.mean(src_uv, axis=0)
    uv_scale = max(float(np.std(uv_rel)), 20.0)
    un = uv_rel / uv_scale
    base_dst_uv = dog_surf["base_dst_uv"]
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / step_um
    min_j = int(FROZEN_ROUND10_6_CONFIG["min_joint_pixels"])
    n_eff = float(cv.estimate_effective_dof(dog_surf["field_src"], dog_surf["dst_at_0_2d"], dog_surf["ov_at_0_2d"]))

    # Precompute shift grid bilinear indices & weights ONCE (reused identically across all M_op surrogates!)
    shift_coords = dog_surf["shift_grid_coords"]
    hb_d, wb_d = valid_dst.shape
    shift_precomp: list[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for iu, iv in shift_coords:
        du, dv = float(offsets_1d[iu]), float(offsets_1d[iv])
        cc = (base_dst_uv[:, 0] + du - u0_o) * inv_sp
        rr = (base_dst_uv[:, 1] + dv - v0_o) * inv_sp
        _, bok = _fast_bilinear_sample_single(valid_dst.astype(np.float64), valid_dst, rr, cc)
        rr_b = rr[bok]
        cc_b = cc[bok]
        r0 = np.floor(np.clip(rr_b, 0.0, hb_d - 2.0)).astype(np.int64)
        c0 = np.floor(np.clip(cc_b, 0.0, wb_d - 2.0)).astype(np.int64)
        fr = np.clip(rr_b - r0, 0.0, 1.0)
        fc = np.clip(cc_b - c0, 0.0, 1.0)
        shift_precomp.append((
            iu, iv, bok, r0, c0, r0 + 1, c0 + 1,
            (1.0 - fr) * (1.0 - fc), (1.0 - fr) * fc, fr * (1.0 - fc), fr * fc,
        ))

    # Precompute DoG normalization denominators ONCE (mask is fixed across all surrogates!)
    sig_f_s = DOG_SIGMA_FINE_UM / float(src.sample_pitch_um)
    sig_c_s = DOG_SIGMA_COARSE_UM / float(src.sample_pitch_um)
    sig_f_d = DOG_SIGMA_FINE_UM / float(dst.sample_pitch_um)
    sig_c_d = DOG_SIGMA_COARSE_UM / float(dst.sample_pitch_um)
    mf_s = fmask_src.astype(np.float64)
    mf_d = fmask_dst.astype(np.float64)
    den_fs = np.maximum(ndi.gaussian_filter(mf_s, sigma=sig_f_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_cs = np.maximum(ndi.gaussian_filter(mf_s, sigma=sig_c_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_fd = np.maximum(ndi.gaussian_filter(mf_d, sigma=sig_f_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_cd = np.maximum(ndi.gaussian_filter(mf_d, sigma=sig_c_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    valid_src_dog = dog_surf["valid_src"]

    # Check whether A and B are well-separated (>3 vx apart along ALL axes -> independent slices!)
    n_sl = dims[ax_n]
    rng = np.random.default_rng(np.random.SeedSequence([1066000, int(surrogate_seed)]))
    null_r0 = np.empty(int(n_surrogates), dtype=np.float64)
    null_r_quad = np.empty(int(n_surrogates), dtype=np.float64)
    null_t_joint = np.empty(int(n_surrogates), dtype=np.float64)

    img_a_buf = np.zeros(src.shape, dtype=np.float64)
    img_b_buf = np.zeros(dst.shape, dtype=np.float64)
    max_iters_aff = int(FROZEN_ROUND10_6_CONFIG["exp_a4_affine_max_iters"])

    for m in range(int(n_surrogates)):
        img_a_buf.fill(0.0)
        img_b_buf.fill(0.0)
        if use_sparse_3d:
            w_supp = rng.standard_normal(n_supp)
            u_act = np.zeros(n_act, dtype=np.float64)
            for gw_i, s_idx in zip(gw_list, supp_idx_list):
                u_act += gw_i * w_supp[s_idx]
            img_a_buf[au, av] = np.sum(wa_clean * u_act[idx_a], axis=-1)
            img_b_buf[bu, bv] = np.sum(wb_clean * u_act[idx_b], axis=-1)
        else:
            # 1. Generate `n_sl` independent 2D tangential-spectrum-matched slices
            fw = np.fft.rfft2(rng.standard_normal((n_sl, h_t, w_t)), axes=(1, 2))
            slices = np.fft.irfft2(amp_tan[None, :, :] * (fw / (np.abs(fw) + 1e-12)), s=(h_t, w_t), axes=(1, 2))
            if axial_psf_sigma_vx > 0.0 and n_sl > 1:
                slices = ndi.gaussian_filter1d(slices, sigma=float(axial_psf_sigma_vx), axis=0, mode="nearest")
            # Transpose back to `(bz, by, bx)`
            if ax_n == 0:
                U_m = slices
            elif ax_n == 1:
                U_m = np.transpose(slices, (1, 0, 2))
            else:
                U_m = np.transpose(slices, (1, 2, 0))

            # 2. Sample BOTH surfaces from the EXACT SAME 3D volume `U_m` via exact trilinear footprints!
            img_a_buf[au, av] = np.sum(wa_clean * U_m[az_l, ay_l, ax_l], axis=-1)
            img_b_buf[bu, bv] = np.sum(wb_clean * U_m[bz_l, by_l, bx_l], axis=-1)

        # 3. Exact same mask-normalized DoG filter on both surfaces
        f_a = (
            ndi.gaussian_filter(img_a_buf, sigma=sig_f_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_fs
            - ndi.gaussian_filter(img_a_buf, sigma=sig_c_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_cs
        )
        f_b = (
            ndi.gaussian_filter(img_b_buf, sigma=sig_f_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_fd
            - ndi.gaussian_filter(img_b_buf, sigma=sig_c_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_cd
        )
        f_a = np.where(valid_src_dog, f_a, 0.0)
        f_b = np.where(valid_dst, f_b, 0.0)

        # 4. Exact same lag ZNCC grid + quadratic peak + multi-start constrained affine search
        a_vec = f_a[eval_mask_src]
        g_m = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        for iu, iv, bok, r0, c0, r1, c1, w00, w01, w10, w11 in shift_precomp:
            vb = w00 * f_b[r0, c0] + w01 * f_b[r0, c1] + w10 * f_b[r1, c0] + w11 * f_b[r1, c1]
            va = a_vec[bok]
            ma = va - np.mean(va)
            mb = vb - np.mean(vb)
            da = float(np.dot(ma, ma))
            db = float(np.dot(mb, mb))
            if da > 1e-12 and db > 1e-12:
                g_m[iu, iv] = float(np.clip(np.dot(ma, mb) / math.sqrt(da * db), -1.0, 1.0))

        pk_m = _extract_quad_peak_with_edge_audit(cv, g_m, offsets_1d, step_um, cidx, n_ov_grid)
        r0_m = float(pk_m["r0"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r0"]) else 0.0
        rq_m = float(pk_m["r_quad"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r_quad"]) else 0.0
        starts: list[Tuple[float, float]] = [(0.0, 0.0)]
        for _, pu, pv in pk_m.get("peaks", []):
            if math.hypot(pu, pv) > 12.0:
                starts.append((pu, pv))
                break
        gy_b, gx_b = np.gradient(f_b)
        aff_m = _fast_constrained_affine_fit(
            a_vec, un, uv_scale, base_dst_uv, dst, f_b, gx_b / step_um, gy_b / step_um,
            valid_dst, starts, min_joint_pixels=min_j, max_iters=max_iters_aff,
        )
        rw_m = float(aff_m["r_warp"]) if aff_m.get("valid", False) else 0.0
        rw_bic_m = math.sqrt(max(0.0, rw_m * rw_m - 4.0 / max(n_eff, 8.0)))
        null_r0[m] = r0_m
        null_r_quad[m] = rq_m
        null_t_joint[m] = max(rq_m, rw_bic_m)

    return {
        "valid": True,
        "n_surrogates": int(n_surrogates),
        "axial_psf_sigma_vx": float(axial_psf_sigma_vx),
        "local_slab_shape_zyx": [int(bz), int(by), int(bx)],
        "dominant_normal_axis": int(ax_n),
        "null_r0_median": round(float(np.median(null_r0)), 6),
        "null_r0_q95": round(float(np.percentile(null_r0, 95.0)), 6),
        "null_r_quad_q95": round(float(np.percentile(null_r_quad, 95.0)), 6),
        "null_t_joint_median": round(float(np.median(null_t_joint)), 6),
        "null_t_joint_q95": round(float(np.percentile(null_t_joint, 95.0)), 6),
        "null_r_quad_arr": null_r_quad,
        "null_t_joint_arr": null_t_joint,
    }


# =============================================================================
# 7. MASK-ONLY EXACT TELEMETRY, TRUE LEGACY CONTROL & UNIFIED 7-ARM EVALUATOR
# =============================================================================


def evaluate_surface_with_fixed_filtered_fields(
    cv: Any,
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    field_src_orig: np.ndarray,
    field_dst_orig: np.ndarray,
    valid_src_restricted: np.ndarray,
    valid_dst_restricted: np.ndarray,
    *,
    refiltered_surf_for_assert: Optional[Mapping[str, Any]] = None,
    search_radius_um: float = 65.0,
    min_joint_pixels: int = 64,
) -> dict[str, Any]:
    """Fix M 3692: retain original full-data DoG filter values on exact restricted voting masks at every lag."""
    vs = np.asarray(valid_src_restricted, dtype=bool)
    vd = np.asarray(valid_dst_restricted, dtype=bool)
    s_tmp = dataclasses.replace(src, intensities=np.where(vs, field_src_orig, 0.0), valid_mask=vs)
    d_tmp = dataclasses.replace(dst, intensities=np.where(vd, field_dst_orig, 0.0), valid_mask=vd)
    mo = _evaluate_buffered_zncc_surface_harmonized(
        cv, s_tmp, d_tmp, target_mask, proposal,
        use_dog=False, search_radius_um=search_radius_um, min_joint_pixels=min_joint_pixels,
        src_filter_mask=vs, dst_filter_mask=vd,
    )
    if refiltered_surf_for_assert is not None and refiltered_surf_for_assert.get("valid", False) and mo.get("valid", False):
        assert np.array_equal(mo["n_ov_grid"], refiltered_surf_for_assert["n_ov_grid"]), "mask_only n_ov_grid mismatch!"
        assert np.array_equal(mo["ov_at_0_2d"], refiltered_surf_for_assert["ov_at_0_2d"]), "mask_only ov_at_0_2d mismatch!"
        assert np.array_equal(mo["eval_mask_src"], refiltered_surf_for_assert["eval_mask_src"]), "mask_only eval_mask_src mismatch!"
    return mo


def _evaluate_true_legacy_zero_origin_dog_3d(
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    *,
    geom_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Fix M 2840/2841: genuine zero-origin `±8 px` legacy Weaver control (`T 1308` `mb_warp >= 0.99`), NOT an alias!"""
    pitch = float(src.sample_pitch_um)
    da, va = compute_mask_normalized_dog_2d(src.intensities, fmask_src, pitch)
    db, vb = compute_mask_normalized_dog_2d(dst.intensities, fmask_dst, float(dst.sample_pitch_um))
    eval_src = np.asarray(target_mask, dtype=bool) & va
    n_post = int(np.count_nonzero(eval_src))
    if n_post < 64:
        return {
            "method": "ref106_weaver_legacy_zero_origin_dog",
            "verdict": "ABSTAIN",
            "reason": "ABSTAIN_LEGACY_LT64_POSTFILTER",
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "peak_shift_um": None,
            "voter_count_at_proposal": 0,
            "peak_censored": False,
            "geometry_footprint_metrics": dict(geom_metrics),
        }

    # Evaluate legacy `T 1308` `mb_warp >= 0.99` ZNCC at the proposal AND across zero-origin `±8 px` integer lags!
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / float(dst.sample_pitch_um)
    src_uv = src.uv_coords_um[eval_src]
    a_vals = da[eval_src]
    prop_uv = proposal.predict_partner_uv(src_uv)
    # Approximate mean linear shift in pixels around zero origin
    mean_shift_uv = np.mean(prop_uv - src_uv, axis=0)
    db_clean = np.where(vb & np.isfinite(db), db, 0.0)
    vb_f = (vb & np.isfinite(db)).astype(np.float64)

    def _legacy_zncc_at_uv(q_uv: np.ndarray) -> Tuple[Optional[float], int]:
        rr = (q_uv[:, 1] - v0_o) * inv_sp
        cc = (q_uv[:, 0] - u0_o) * inv_sp
        hb, wb = db_clean.shape
        in_b = (rr >= 0.0) & (rr <= hb - 1.0) & (cc >= 0.0) & (cc <= wb - 1.0)
        b_w = ndi.map_coordinates(db_clean, [rr, cc], order=1, mode="constant", cval=0.0)
        m_w = ndi.map_coordinates(vb_f, [rr, cc], order=1, mode="constant", cval=0.0)
        ok = in_b & (m_w >= 0.99)
        n_ok = int(np.count_nonzero(ok))
        if n_ok < 64:
            return None, n_ok
        aa = a_vals[ok]
        bb = b_w[ok]
        sa, sb = float(np.std(aa)), float(np.std(bb))
        if sa < 1e-9 or sb < 1e-9:
            return None, n_ok
        r = float(np.clip(np.mean(((aa - np.mean(aa)) / sa) * ((bb - np.mean(bb)) / sb)), -1.0, 1.0))
        return r, n_ok

    r0, n0 = _legacy_zncc_at_uv(prop_uv)
    # Zero-origin ±8 px lag search (true legacy behavior: NOT centered on proposal!)
    lags_px = np.arange(-8, 9, dtype=np.float64)
    grid = np.full((17, 17), np.nan, dtype=np.float64)
    for iu, du_px in enumerate(lags_px):
        for iv, dv_px in enumerate(lags_px):
            q_uv = src_uv + np.array([du_px * float(dst.sample_pitch_um), dv_px * float(dst.sample_pitch_um)])
            rv, _ = _legacy_zncc_at_uv(q_uv)
            if rv is not None:
                grid[iu, iv] = rv
    if not np.any(np.isfinite(grid)) or r0 is None:
        return {
            "method": "ref106_weaver_legacy_zero_origin_dog",
            "verdict": "ABSTAIN",
            "reason": "ABSTAIN_LEGACY_NO_VALID_GRID",
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "corr_at_proposal": None if r0 is None else round(r0, 6),
            "corr_peak": None,
            "peak_shift_um": None,
            "voter_count_at_proposal": int(n0),
            "peak_censored": False,
            "geometry_footprint_metrics": dict(geom_metrics),
        }
    iu_p, iv_p = np.unravel_index(int(np.nanargmax(grid)), grid.shape)
    r_pk = float(grid[iu_p, iv_p])
    pk_uv = np.array([lags_px[iu_p] * float(dst.sample_pitch_um), lags_px[iv_p] * float(dst.sample_pitch_um)])
    gap_um = float(np.linalg.norm(pk_uv - mean_shift_uv))
    cens = bool(iu_p in (0, 16) or iv_p in (0, 16))
    if r_pk < B2_MIN_HELDOUT_ZNCC:
        v, rsn = "ABSTAIN", "ABSTAIN_LEGACY_WEAK_PEAK"
    elif gap_um <= SYNTH_TRUTH_TOL_UM and r0 >= B2_MIN_HELDOUT_ZNCC and (not cens):
        v, rsn = "SUPPORT", "LEGACY_ZERO_ORIGIN_AGREEMENT"
    elif cens:
        v, rsn = "ABSTAIN", "ABSTAIN_LEGACY_BOUNDARY_CENSORED"
    else:
        v, rsn = "CONTRADICT", "LEGACY_ZERO_ORIGIN_CONTRADICTION"
    sc = float(np.clip(r0, 0.0, 1.0) * math.exp(-max(0.0, gap_um - 0.5 * SYNTH_TRUTH_TOL_UM) / SYNTH_TRUTH_TOL_UM))
    return {
        "method": "ref106_weaver_legacy_zero_origin_dog",
        "verdict": v,
        "reason": rsn,
        "calibrated_score": round(sc, 6),
        "error_estimate_um": round(gap_um, 4),
        "error_ci_low_um": None,
        "error_ci_high_um": None,
        "corr_at_proposal": round(r0, 6),
        "corr_peak": round(r_pk, 6),
        "peak_shift_um": round(gap_um, 4),
        "voter_count_at_proposal": int(n0),
        "peak_censored": cens,
        "geometry_footprint_metrics": dict(geom_metrics),
    }


def _evaluate_core_arms_v106_on_surface(
    cv: Any,
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    dog_surf: Mapping[str, Any],
    *,
    surrogate_seed: int,
    geom_metrics: Mapping[str, Any],
    op_null_pack: Optional[Mapping[str, Any]] = None,
    truth_err_map: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Evaluate repaired `c3b`, `a3`, `a4`, symmetric `a3_a4_conjunction`, and `a4_operator_null` on one surface."""
    cfg = FROZEN_ROUND10_6_CONFIG
    min_j = int(cfg["min_joint_pixels"])
    alpha = float(cfg["alpha_exist"])
    n_surr = int(cfg["n_phase_surrogates"])
    min_r_contra = float(cfg["min_r_identifiable_for_contradict"])
    min_r0_sup = float(cfg["min_proposal_corr_for_support"])

    def _abstain(method: str, reason: str, n_ov0: int = 0, **extra: Any) -> dict[str, Any]:
        rec = {
            "method": method,
            "verdict": "ABSTAIN",
            "reason": reason,
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "peak_shift_um": None,
            "voter_count_at_proposal": int(n_ov0),
            "n_eff": None,
            "p_phase_marginal_diag": None,
            "p_shared_op_null": None,
            "op_null_t_joint_q95": None,
            "peak_censored": False,
            "surrogate_seed": int(surrogate_seed),
            "geometry_footprint_metrics": dict(geom_metrics),
        }
        rec.update(extra)
        return rec

    pk_dog = (
        _extract_quad_peak_with_edge_audit(
            cv, dog_surf["zncc_grid"], dog_surf["offsets_1d"], dog_surf["step_um"], dog_surf["center_idx"], dog_surf["n_ov_grid"]
        )
        if dog_surf.get("valid", False)
        else {"missing": True}
    )
    n_ov0 = int(dog_surf.get("n_ov0", 0))
    if (not dog_surf.get("valid", False)) or pk_dog.get("missing", True) or n_ov0 < min_j:
        return {
            "exp106_c3b_buffered_quad": _abstain("exp106_c3b_buffered_quad", "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", n_ov0=n_ov0),
            "exp106_a3_rigid": _abstain("exp106_a3_rigid", "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", n_ov0=n_ov0),
            "exp106_a4_affine": _abstain("exp106_a4_affine", "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", n_ov0=n_ov0),
            "exp106_a3_a4_conjunction": _abstain("exp106_a3_a4_conjunction", "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", n_ov0=n_ov0, a3_interval_um=None, a4_interval_um=None),
            "exp106_a4_operator_null": _abstain("exp106_a4_operator_null", "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", n_ov0=n_ov0),
        }

    eval_mask_src = dog_surf["eval_mask_src"]
    field_src = dog_surf["field_src"]
    field_dst = dog_surf["field_dst"]
    valid_dst = dog_surf["valid_dst"]
    ov0 = dog_surf["ov_at_0_2d"]
    offsets_1d = dog_surf["offsets_1d"]
    step_um = float(dog_surf["step_um"])
    n_grid = len(offsets_1d)
    grid = dog_surf["zncc_grid"]
    n_ov_grid = dog_surf["n_ov_grid"]
    cidx = int(dog_surf["center_idx"])
    peak_cens = bool(pk_dog["peak_censored"])
    r0 = float(pk_dog["r0"])
    r_quad_obs = float(pk_dog["r_quad"])
    sh_quad = float(pk_dog["shift_quad"])

    # --- 1. Repaired exp106_c3b_buffered_quad (censoring BEFORE contradict, finite r0 >= 0.15 floor) ---
    if peak_cens:
        vc3, rsnc3 = "ABSTAIN", "ABSTAIN_CENSORED_BOUNDARY_PEAK"
    elif r_quad_obs < min_r0_sup:
        vc3, rsnc3 = "ABSTAIN", "ABSTAIN_WEAK_PEAK"
    elif sh_quad <= SYNTH_TRUTH_TOL_UM and math.isfinite(r0) and r0 >= min_r0_sup:
        vc3, rsnc3 = "SUPPORT", "SUPPORTED_IN_TOLERANCE"
    elif sh_quad <= SYNTH_TRUTH_TOL_UM:
        vc3, rsnc3 = "ABSTAIN", "ABSTAIN_LOW_OR_NONFINITE_PROPOSAL_CORR"
    elif r_quad_obs >= min_r_contra:
        vc3, rsnc3 = "CONTRADICT", "CONTRADICT_DISPLACED_CORRESPONDENCE"
    else:
        vc3, rsnc3 = "ABSTAIN", "ABSTAIN_WEAK_DISPLACED_PEAK"
    sc_c3b = float(np.clip(r0 if math.isfinite(r0) else 0.0, 0.0, 1.0) * math.exp(-max(0.0, sh_quad - 0.5 * SYNTH_TRUTH_TOL_UM) / SYNTH_TRUTH_TOL_UM))
    if vc3 != "SUPPORT":
        sc_c3b *= 0.25
    exp_c3b = {
        "method": "exp106_c3b_buffered_quad",
        "verdict": vc3,
        "reason": rsnc3,
        "calibrated_score": round(sc_c3b, 6),
        "error_estimate_um": round(sh_quad, 4),
        "error_ci_low_um": None,
        "error_ci_high_um": None,
        "corr_at_proposal": round(r0, 6) if math.isfinite(r0) else None,
        "corr_peak": round(r_quad_obs, 6),
        "peak_shift_um": round(sh_quad, 4),
        "voter_count_at_proposal": int(n_ov0),
        "n_eff": None,
        "p_phase_marginal_diag": None,
        "p_shared_op_null": None,
        "op_null_t_joint_q95": None,
        "peak_censored": peak_cens,
        "surrogate_seed": int(surrogate_seed),
        "geometry_footprint_metrics": dict(geom_metrics),
    }

    # --- 2. Marginal phase-randomization surrogates (explicitly labeled DIAGNOSTIC!) ---
    n_eff = float(cv.estimate_effective_dof(field_src, dog_surf["dst_at_0_2d"], ov0))
    shift_vecs = dog_surf["shift_vecs"]
    shift_masks = dog_surf["shift_masks"]
    shift_coords = dog_surf["shift_grid_coords"]
    if not shift_vecs:
        return {
            "exp106_c3b_buffered_quad": exp_c3b,
            "exp106_a3_rigid": _abstain("exp106_a3_rigid", "ABSTAIN_MISSING_SHIFT_GRID", n_ov0=n_ov0),
            "exp106_a4_affine": _abstain("exp106_a4_affine", "ABSTAIN_MISSING_SHIFT_GRID", n_ov0=n_ov0),
            "exp106_a3_a4_conjunction": _abstain("exp106_a3_a4_conjunction", "ABSTAIN_MISSING_SHIFT_GRID", n_ov0=n_ov0, a3_interval_um=None, a4_interval_um=None),
            "exp106_a4_operator_null": _abstain("exp106_a4_operator_null", "ABSTAIN_MISSING_SHIFT_GRID", n_ov0=n_ov0),
        }

    ys, xs = np.where(eval_mask_src)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    m_crop = eval_mask_src[y0:y1, x0:x1]
    a_crop = np.where(m_crop, field_src[y0:y1, x0:x1], 0.0)
    a_zero = np.where(m_crop, a_crop - float(a_crop[m_crop].mean()), 0.0)
    hc, wc = a_zero.shape
    amp = np.abs(np.fft.rfft2(a_zero))
    rng_ph = np.random.default_rng(int(surrogate_seed))

    phase_rows = np.empty((n_surr, int(ys.size)), dtype=np.float64)
    for m in range(n_surr):
        fw = np.fft.rfft2(rng_ph.standard_normal((hc, wc)))
        s_img = np.fft.irfft2(amp * (fw / (np.abs(fw) + 1e-12)), s=(hc, wc))
        phase_rows[m] = s_img[m_crop]

    B_mat = np.asarray(shift_vecs, dtype=np.float64)
    M_mat = np.asarray(shift_masks, dtype=np.float64)
    n_s = np.sum(M_mat, axis=1, keepdims=True)
    sum_a = phase_rows @ M_mat.T
    mean_a = sum_a / np.maximum(n_s.T, 1.0)
    var_a = np.maximum((phase_rows ** 2) @ M_mat.T - n_s.T * (mean_a ** 2), 1e-12)
    R_phase = np.clip((phase_rows @ B_mat.T) / np.sqrt(var_a), -1.0, 1.0)

    src_uv = src.uv_coords_um[eval_mask_src]
    uv_rel = src_uv - np.mean(src_uv, axis=0)
    uv_scale = max(float(np.std(uv_rel)), 20.0)
    un = uv_rel / uv_scale
    base_dst_uv = dog_surf["base_dst_uv"]
    gy_px, gx_px = np.gradient(field_dst)
    gx_um = gx_px / step_um
    gy_um = gy_px / step_um
    coord_iu = np.array([c[0] for c in shift_coords], dtype=np.int64)
    coord_iv = np.array([c[1] for c in shift_coords], dtype=np.int64)

    def _null_grid_and_starts(r_vec: np.ndarray) -> Tuple[float, list[Tuple[float, float]]]:
        g_m = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
        g_m[coord_iu, coord_iv] = r_vec
        pk_m = _extract_quad_peak_with_edge_audit(cv, g_m, offsets_1d, step_um, cidx, n_ov_grid)
        rq_m = float(pk_m["r_quad"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r_quad"]) else 0.0
        starts: list[Tuple[float, float]] = [(0.0, 0.0)]
        for _, pu, pv in pk_m.get("peaks", []):
            if math.hypot(pu, pv) > 12.0:
                starts.append((pu, pv))
                break
        return rq_m, starts

    obs_starts: list[Tuple[float, float]] = [(0.0, 0.0)]
    for _, pu, pv in pk_dog.get("peaks", []):
        if math.hypot(pu, pv) > 12.0:
            obs_starts.append((pu, pv))
            break
    aff_obs = _fast_constrained_affine_fit(
        field_src[eval_mask_src], un, uv_scale, base_dst_uv, dst, field_dst, gx_um, gy_um, valid_dst, obs_starts,
        min_joint_pixels=min_j, max_iters=int(cfg["exp_a4_affine_max_iters"]),
    )
    rw_obs = float(aff_obs["r_warp"]) if aff_obs.get("valid", False) else 0.0
    r_warp_bic_obs = math.sqrt(max(0.0, rw_obs * rw_obs - 4.0 / max(n_eff, 8.0)))
    t_joint_obs = max(r_quad_obs, r_warp_bic_obs)

    null_r_quad = np.empty(n_surr, dtype=np.float64)
    null_t_joint = np.empty(n_surr, dtype=np.float64)
    for m in range(n_surr):
        rq_m, st_m = _null_grid_and_starts(R_phase[m])
        null_r_quad[m] = rq_m
        aff_m = _fast_constrained_affine_fit(
            phase_rows[m], un, uv_scale, base_dst_uv, dst, field_dst, gx_um, gy_um, valid_dst, st_m,
            min_joint_pixels=min_j, max_iters=int(cfg["exp_a4_affine_max_iters"]),
        )
        rw_m = float(aff_m["r_warp"]) if aff_m.get("valid", False) else 0.0
        rw_bic_m = math.sqrt(max(0.0, rw_m * rw_m - 4.0 / max(n_eff, 8.0)))
        null_t_joint[m] = max(rq_m, rw_bic_m)

    p_phase_a3 = float((1 + int(np.count_nonzero(null_r_quad >= r_quad_obs))) / (n_surr + 1))
    p_phase_a4 = float((1 + int(np.count_nonzero(null_t_joint >= t_joint_obs))) / (n_surr + 1))

    # --- 3. Rigid profile-likelihood posterior (exp106_a3_rigid — censoring BEFORE contradict!) ---
    UU, VV = np.meshgrid(offsets_1d, offsets_1d, indexing="ij")
    dist_grid = np.hypot(UU, VV)
    r_pos = np.where(np.isfinite(grid), np.clip(grid, 0.0, 0.995), 0.0)
    ell = np.where(np.isfinite(grid), -0.5 * n_eff * np.log(1.0 - r_pos ** 2), -1e9)
    ell_max = float(np.max(ell))
    post_u = np.where(np.isfinite(grid), np.exp(np.clip(ell - ell_max, -60.0, 0.0)), 0.0)
    post = post_u / max(float(np.sum(post_u)), 1e-12)
    p_in_post = float(np.sum(post[(dist_grid <= SYNTH_TRUTH_TOL_UM) & np.isfinite(grid)]))

    post_flat = post[np.isfinite(grid)]
    dist_flat = dist_grid[np.isfinite(grid)]
    order = np.argsort(dist_flat)
    cdf_d = np.cumsum(post_flat[order])
    e_post_mean = float(np.sum(post_flat * dist_flat))
    half_bin = 0.55 * step_um
    ci_lo_post = max(0.0, float(dist_flat[order][min(len(order) - 1, int(np.searchsorted(cdf_d, 0.025)))]) - half_bin)
    ci_hi_post = float(dist_flat[order][min(len(order) - 1, int(np.searchsorted(cdf_d, 0.975)))]) + half_bin

    primary_u, primary_v = float(pk_dog["du_int"]), float(pk_dog["dv_int"])
    out_basin = (np.hypot(UU - primary_u, VV - primary_v) > max(SYNTH_TRUTH_TOL_UM, 2.5 * step_um)) & np.isfinite(grid)
    ell_second = float(np.max(ell[out_basin])) if np.any(out_basin) else (ell_max - 10.0)
    sidelobe_dll_a3 = float(ell_max - ell_second) if np.any(out_basin) else 10.0

    if isinstance(pk_dog["H_r"], np.ndarray) and r_quad_obs > 0.05:
        scale_ll = n_eff * max(r_quad_obs, 0.05) / max(1.0 - r_quad_obs * r_quad_obs, 0.05)
        info_m = -scale_ll * pk_dog["H_r"]
        lam_min = float(np.linalg.eigvalsh(0.5 * (info_m + info_m.T))[0])
        crlb_a3 = float(1.0 / math.sqrt(lam_min)) if lam_min > 1e-6 else 999.0
    else:
        crlb_a3 = 999.0

    # Strict censoring-first & identifiable-correspondence decision order (Fix M 2394!)
    if n_eff < float(cfg["min_n_eff"]):
        v3, rsn3 = "ABSTAIN", "ABSTAIN_LOW_EFFECTIVE_DOF"
    elif peak_cens:
        v3, rsn3 = "ABSTAIN", "ABSTAIN_CENSORED_BOUNDARY_PEAK"
    elif p_phase_a3 > alpha:
        v3, rsn3 = "ABSTAIN", "ABSTAIN_INSUFFICIENT_EVIDENCE_UNRESOLVED"
    elif sidelobe_dll_a3 < float(cfg["exp_a3_min_sidelobe_ll"]) or crlb_a3 > float(cfg["exp_a3_max_crlb_um"]):
        v3, rsn3 = "ABSTAIN", "ABSTAIN_PERIODIC_OR_APERTURE_AMBIGUITY"
    elif ci_lo_post > SYNTH_TRUTH_TOL_UM and p_in_post < float(cfg["exp_a3_contradict_max_p_in"]) and r_quad_obs >= min_r_contra:
        v3, rsn3 = "CONTRADICT", "CONTRADICT_DISPLACED_CORRESPONDENCE"
    elif ci_lo_post > SYNTH_TRUTH_TOL_UM:
        v3, rsn3 = "ABSTAIN", "ABSTAIN_WEAK_UNIDENTIFIABLE_DISPLACED_PEAK"
    elif ci_hi_post <= SYNTH_TRUTH_TOL_UM and p_in_post >= float(cfg["exp_a3_min_p_in"]):
        if math.isfinite(r0) and r0 >= min_r0_sup:
            v3, rsn3 = "SUPPORT", "SUPPORTED_IN_TOLERANCE"
        else:
            v3, rsn3 = "ABSTAIN", "ABSTAIN_LOW_OR_NONFINITE_PROPOSAL_CORR"
    else:
        v3, rsn3 = "ABSTAIN", "ABSTAIN_CI_STRADDLES_TOLERANCE"

    a3_score = float(
        (1.0 - p_phase_a3) * p_in_post * (1.0 - math.exp(-max(0.0, sidelobe_dll_a3) / 2.0))
        * (1.0 if crlb_a3 <= float(cfg["exp_a3_max_crlb_um"]) else 0.35)
        * (1.0 if n_eff >= float(cfg["min_n_eff"]) else 0.2)
    )
    exp_a3 = {
        "method": "exp106_a3_rigid",
        "verdict": v3,
        "reason": rsn3,
        "calibrated_score": round(float(np.clip(a3_score, 0.0, 1.0)), 6),
        "error_estimate_um": round(e_post_mean, 4),
        "error_ci_low_um": round(ci_lo_post, 4),
        "error_ci_high_um": round(ci_hi_post, 4),
        "corr_at_proposal": round(r0, 6) if math.isfinite(r0) else None,
        "corr_peak": round(r_quad_obs, 6),
        "peak_shift_um": round(sh_quad, 4),
        "voter_count_at_proposal": int(n_ov0),
        "n_eff": round(n_eff, 4),
        "p_phase_marginal_diag": round(p_phase_a3, 6),
        "p_shared_op_null": None,
        "op_null_t_joint_q95": None,
        "posterior_p_in": round(p_in_post, 6),
        "sidelobe_delta_ll": round(sidelobe_dll_a3, 4),
        "crlb_max_um": round(crlb_a3, 4),
        "peak_censored": peak_cens,
        "surrogate_seed": int(surrogate_seed),
        "geometry_footprint_metrics": dict(geom_metrics),
    }

    # --- 4. Repaired exp106_a4_affine (censoring BEFORE contradict, explicit r0>=0.15, Loewner PSD CI, 4-batch MC!) ---
    if not aff_obs.get("valid", False):
        exp_a4 = _abstain("exp106_a4_affine", "ABSTAIN_AFFINE_FIT_INVALID", n_ov0=n_ov0)
        exp_op = _abstain("exp106_a4_operator_null", "ABSTAIN_AFFINE_FIT_INVALID", n_ov0=n_ov0)
    else:
        ci_pack = _compute_repaired_affine_ci_v106(
            aff_obs, eval_mask_src, un, n_eff, step_um,
            ci_seed=int(surrogate_seed), ci_post_lo=ci_lo_post, ci_post_hi=ci_hi_post,
            ell_max=ell_max, r_warp_bic=r_warp_bic_obs, truth_err_map=truth_err_map,
        )
        e4 = float(ci_pack["e_med_um"])
        lo4 = float(ci_pack["ci_lo_um"])
        hi4 = float(ci_pack["ci_hi_um"])
        crlb4 = float(ci_pack["crlb_max_um"])
        lost_fit = float(ci_pack["lost_fit_coverage_frac"])
        ell_best = max(ell_max, float(ci_pack["ell_warp"]))
        sidelobe_dll_a4 = float(ell_best - ell_second) if np.any(out_basin) else 10.0
        ambig4 = (sidelobe_dll_a4 < float(cfg["exp_a4_min_sidelobe_ll"])) or (crlb4 > float(cfg["exp_a4_max_crlb_um"]))
        if aff_obs["lin_frob"] < 0.04 and p_in_post < float(cfg["exp_a4_min_p_in_rigid"]) and e4 <= SYNTH_TRUTH_TOL_UM:
            ambig4 = True

        def _decide_a4(
            *,
            method_name: str,
            use_op_null: bool,
        ) -> dict[str, Any]:
            p_op = None
            q95_op = None
            op_blocked = False
            if use_op_null:
                if op_null_pack is None or (not op_null_pack.get("valid", False)):
                    op_blocked = True
                else:
                    arr = op_null_pack["null_t_joint_arr"]
                    p_op = float((1 + int(np.count_nonzero(arr >= t_joint_obs))) / (len(arr) + 1))
                    q95_op = float(op_null_pack["null_t_joint_q95"])
                    if p_op > float(cfg["op_null_alpha"]) or (t_joint_obs < q95_op + float(cfg["op_null_excess_margin"])):
                        op_blocked = True

            if n_eff < float(cfg["min_n_eff"]):
                v4, rsn4 = "ABSTAIN", "ABSTAIN_LOW_EFFECTIVE_DOF"
            elif lost_fit > float(cfg["max_lost_fit_coverage_frac"]):
                v4, rsn4 = "ABSTAIN", "ABSTAIN_EXCESSIVE_FIT_LANDMARK_LOSS"
            elif peak_cens:
                v4, rsn4 = "ABSTAIN", "ABSTAIN_CENSORED_BOUNDARY_PEAK"
            elif use_op_null and op_blocked:
                v4, rsn4 = "ABSTAIN", "ABSTAIN_SHARED_FOOTPRINT_MIXING_INDISTINGUISHABLE"
            elif p_phase_a4 > alpha or max(rw_obs, r_quad_obs) < float(cfg["exp_a4_min_r_warp"]):
                v4, rsn4 = "ABSTAIN", "ABSTAIN_INSUFFICIENT_EVIDENCE_UNRESOLVED"
            elif ambig4:
                v4, rsn4 = "ABSTAIN", "ABSTAIN_PERIODIC_OR_APERTURE_AMBIGUITY"
            elif lo4 > SYNTH_TRUTH_TOL_UM:
                if ci_pack["mc_lower_batch_straddles_tol"]:
                    v4, rsn4 = "ABSTAIN", "ABSTAIN_MC_BATCH_THRESHOLD_UNSTABLE"
                elif max(rw_obs, r_quad_obs) >= min_r_contra:
                    v4, rsn4 = "CONTRADICT", "CONTRADICT_DISPLACED_CORRESPONDENCE"
                else:
                    v4, rsn4 = "ABSTAIN", "ABSTAIN_WEAK_UNIDENTIFIABLE_DISPLACED_PEAK"
            elif hi4 <= SYNTH_TRUTH_TOL_UM:
                if not (math.isfinite(r0) and r0 >= min_r0_sup):
                    v4, rsn4 = "ABSTAIN", "ABSTAIN_LOW_OR_NONFINITE_PROPOSAL_CORR"
                elif ci_pack["mc_upper_batch_straddles_tol"]:
                    v4, rsn4 = "ABSTAIN", "ABSTAIN_MC_BATCH_THRESHOLD_UNSTABLE"
                else:
                    v4, rsn4 = "SUPPORT", "SUPPORTED_IN_TOLERANCE"
            else:
                v4, rsn4 = "ABSTAIN", "ABSTAIN_CI_STRADDLES_TOLERANCE"

            z_m4 = (SYNTH_TRUTH_TOL_UM - e4) / max(0.5 * (hi4 - lo4) / 1.96, 3.0)
            p_in_j = float(stats.norm.cdf(z_m4))
            if aff_obs["lin_frob"] < 0.04:
                p_in_j = min(p_in_j, 0.5 * (p_in_j + p_in_post))
            p_eff = p_op if (use_op_null and p_op is not None) else p_phase_a4
            sc4 = float(
                (1.0 - p_eff) * p_in_j * (1.0 - math.exp(-max(0.0, sidelobe_dll_a4) / 1.8))
                * (1.0 if crlb4 <= float(cfg["exp_a4_max_crlb_um"]) else 0.3)
                * (1.0 if n_eff >= float(cfg["min_n_eff"]) else 0.2)
            )
            if use_op_null and q95_op is not None:
                sc4 *= float(np.clip((t_joint_obs - q95_op) / 0.20, 0.0, 1.0)) if op_blocked else 1.0
            return {
                "method": method_name,
                "verdict": v4,
                "reason": rsn4,
                "calibrated_score": round(float(np.clip(sc4, 0.0, 1.0)), 6),
                "error_estimate_um": round(e4, 4),
                "error_estimate_on_surviving_um": round(float(ci_pack["e_med_on_surviving_um"]), 4),
                "error_ci_low_um": round(lo4, 4),
                "error_ci_high_um": round(hi4, 4),
                "corr_at_proposal": round(r0, 6) if math.isfinite(r0) else None,
                "corr_peak": round(rw_obs, 6),
                "t_joint_obs": round(t_joint_obs, 6),
                "peak_shift_um": round(e4, 4),
                "voter_count_at_proposal": int(n_ov0),
                "n_eval_landmarks": int(ci_pack["n_eval_landmarks"]),
                "n_fit_surviving_landmarks": int(ci_pack["n_fit_surviving_landmarks"]),
                "lost_fit_coverage_frac": float(ci_pack["lost_fit_coverage_frac"]),
                "true_median_on_eval_um": ci_pack["true_median_on_eval_um"],
                "true_median_on_surviving_um": ci_pack["true_median_on_surviving_um"],
                "n_eff": round(n_eff, 4),
                "p_phase_marginal_diag": round(p_phase_a4, 6),
                "p_shared_op_null": None if p_op is None else round(p_op, 6),
                "op_null_t_joint_q95": None if q95_op is None else round(q95_op, 6),
                "posterior_p_in": round(p_in_post, 6),
                "sidelobe_delta_ll": round(sidelobe_dll_a4, 4),
                "crlb_max_um": round(crlb4, 4),
                "peak_censored": peak_cens,
                "mc_batch_ci_lo_range_um": ci_pack["mc_batch_ci_lo_range_um"],
                "mc_batch_ci_hi_range_um": ci_pack["mc_batch_ci_hi_range_um"],
                "mc_upper_batch_straddles_tol": ci_pack["mc_upper_batch_straddles_tol"],
                "mc_lower_batch_straddles_tol": ci_pack["mc_lower_batch_straddles_tol"],
                "loewner_meat_min_eig_A": ci_pack["loewner_meat_audit"]["min_eig_minus_A"],
                "loewner_meat_min_eig_B": ci_pack["loewner_meat_audit"]["min_eig_minus_B"],
                "loewner_cov_min_eig_A": ci_pack["loewner_cov_audit"]["min_eig_minus_A"],
                "loewner_cov_min_eig_B": ci_pack["loewner_cov_audit"]["min_eig_minus_B"],
                "surrogate_seed": int(surrogate_seed),
                "geometry_footprint_metrics": dict(geom_metrics),
            }

        exp_a4 = _decide_a4(method_name="exp106_a4_affine", use_op_null=False)
        exp_op = _decide_a4(method_name="exp106_a4_operator_null", use_op_null=True)

    # --- 5. Symmetric Conjunction (Fix M 2519 / 2532: BOTH to SUPPORT, BOTH to CONTRADICT with lo>25, separate CIs!) ---
    a3_v, a4_v = exp_a3["verdict"], exp_a4["verdict"]
    a3_lo, a3_hi = exp_a3["error_ci_low_um"], exp_a3["error_ci_high_um"]
    a4_lo, a4_hi = exp_a4["error_ci_low_um"], exp_a4["error_ci_high_um"]
    if a3_v == "SUPPORT" and a4_v == "SUPPORT":
        vc, rsnc = "SUPPORT", "CONJUNCTION_BOTH_SUPPORT"
    elif (
        a3_v == "CONTRADICT"
        and a4_v == "CONTRADICT"
        and (a3_lo is not None and float(a3_lo) > SYNTH_TRUTH_TOL_UM)
        and (a4_lo is not None and float(a4_lo) > SYNTH_TRUTH_TOL_UM)
    ):
        vc, rsnc = "CONTRADICT", "CONJUNCTION_BOTH_CONTRADICT_ABOVE_TOL"
    else:
        vc, rsnc = "ABSTAIN", f"CONJUNCTION_ABSTAIN_A3_{a3_v}_A4_{a4_v}"

    exp_conj = {
        "method": "exp106_a3_a4_conjunction",
        "verdict": vc,
        "reason": rsnc,
        "calibrated_score": round(0.5 * (float(exp_a3["calibrated_score"]) + float(exp_a4["calibrated_score"])), 6),
        "error_estimate_um": None,
        "error_ci_low_um": None,
        "error_ci_high_um": None,
        "a3_interval_um": None if a3_lo is None else [a3_lo, a3_hi],
        "a4_interval_um": None if a4_lo is None else [a4_lo, a4_hi],
        "corr_at_proposal": exp_a3["corr_at_proposal"],
        "corr_peak": exp_a4["corr_peak"],
        "peak_shift_um": exp_a4["peak_shift_um"],
        "voter_count_at_proposal": int(n_ov0),
        "n_eff": exp_a3["n_eff"],
        "p_phase_marginal_diag": max(float(exp_a3["p_phase_marginal_diag"] or 1.0), float(exp_a4["p_phase_marginal_diag"] or 1.0)),
        "p_shared_op_null": None,
        "op_null_t_joint_q95": None,
        "peak_censored": peak_cens,
        "surrogate_seed": int(surrogate_seed),
        "geometry_footprint_metrics": dict(geom_metrics),
    }
    return {
        "exp106_c3b_buffered_quad": exp_c3b,
        "exp106_a3_rigid": exp_a3,
        "exp106_a4_affine": exp_a4,
        "exp106_a3_a4_conjunction": exp_conj,
        "exp106_a4_operator_null": exp_op,
    }


def _drop_shared_reserve_voxels(surf: Any, mask_in: np.ndarray, common_ids: np.ndarray) -> np.ndarray:
    """Drop every pixel in `mask_in` whose trilinear footprint touches any voxel in `common_ids`."""
    if common_ids.size == 0:
        return np.asarray(mask_in, dtype=bool).copy()
    ids = surf.footprint.voxel_ids
    wts = surf.footprint.weights
    touch = np.any(np.isin(ids, common_ids) & (ids >= 0) & (wts > 1e-12), axis=-1)
    return np.asarray(mask_in, dtype=bool) & (~touch)


def evaluate_all_round10_6_arms(
    surface_src: Any,
    surface_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    truth_err_map: Optional[np.ndarray] = None,
    run_excl_both: bool = True,
    run_operator_null: bool = True,
    run_legacy_control: bool = True,
    op_null_n_surrogates: int = int(FROZEN_ROUND10_6_CONFIG["op_null_n_surrogates"]),
) -> dict[str, Any]:
    """Evaluate all 7 Round 10.6 comparator arms on ONE frozen proposal with paired seeds & geometry telemetry."""
    cv = load_coscientist_verifier_readonly()
    fmask_s = surface_src.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src.valid_mask)
    fmask_d = surface_dst.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst.valid_mask)

    dog_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, surface_src, surface_dst, target_mask, proposal,
        use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
        src_filter_mask=fmask_s, dst_filter_mask=fmask_d,
    )

    # Geometric footprint metrics strictly separated from realized noise correlation!
    va_res = surface_src.footprint.voxels_for_mask(fmask_s)
    vb_res = surface_dst.footprint.voxels_for_mask(fmask_d)
    common_res_ids = np.intersect1d(va_res, vb_res, assume_unique=True)

    if dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 2:
        au0, av0 = np.where(dog_surf["ov_at_0_2d"])
        qr0, qc0 = surface_dst.uv_to_rc(proposal.predict_partner_uv(surface_src.uv_coords_um[au0, av0]))
        rho_p = compute_exact_signed_operator_noise_rho(
            surface_src.footprint.voxel_ids, surface_src.footprint.weights, fmask_s,
            surface_dst.footprint.voxel_ids, surface_dst.footprint.weights, fmask_d,
            (au0, av0), (qr0, qc0), float(surface_src.sample_pitch_um), float(surface_dst.sample_pitch_um),
            use_dog=True,
        )
    else:
        rho_p = {"rho_signed_op_exact": 0.0, "n_joint_centers": 0, "n_shared_operator_voxels": 0}

    geom_metrics = {
        "n_shared_reserve_voxels": int(common_res_ids.size),
        "n_shared_operator_voxels": int(rho_p["n_shared_operator_voxels"]),
        "white_noise_operator_second_moment_ratio": float(rho_p["rho_signed_op_exact"]),
        "geometry_note": "Deterministic white-noise operator second-moment ratio; geometric only, distinct from realized noise correlation.",
    }

    op_null_pack = (
        compute_3d_shared_footprint_operator_null(
            cv, surface_src, surface_dst, target_mask, proposal, fmask_s, fmask_d, dog_surf,
            surrogate_seed=int(surrogate_seed), n_surrogates=int(op_null_n_surrogates),
        )
        if (run_operator_null and dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 64)
        else None
    )

    core = _evaluate_core_arms_v106_on_surface(
        cv, surface_src, surface_dst, target_mask, proposal, dog_surf,
        surrogate_seed=int(surrogate_seed), geom_metrics=geom_metrics,
        op_null_pack=op_null_pack, truth_err_map=truth_err_map,
    )

    # Conservative one-sided shared-voxel exclusion arm (`exp106_a4_excl_both`, paired seed!)
    if run_excl_both:
        if common_res_ids.size == 0:
            a4_f = core["exp106_a4_affine"]
            exp_excl = {
                **a4_f,
                "method": "exp106_a4_excl_both",
                "reason": f"NO_SHARED_VOXELS_{a4_f['reason']}",
                "excl_a_voters": a4_f["voter_count_at_proposal"],
                "excl_b_voters": a4_f["voter_count_at_proposal"],
                "excl_a_verdict": a4_f["verdict"],
                "excl_b_verdict": a4_f["verdict"],
            }
        else:
            ms_a = _drop_shared_reserve_voxels(surface_src, fmask_s, common_res_ids)
            md_b = _drop_shared_reserve_voxels(surface_dst, fmask_d, common_res_ids)
            surf_ea = _evaluate_buffered_zncc_surface_harmonized(
                cv, surface_src, surface_dst, target_mask, proposal,
                use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                src_filter_mask=ms_a, dst_filter_mask=fmask_d,
            )
            surf_eb = _evaluate_buffered_zncc_surface_harmonized(
                cv, surface_src, surface_dst, target_mask, proposal,
                use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                src_filter_mask=fmask_s, dst_filter_mask=md_b,
            )
            gm_zero = {**geom_metrics, "n_shared_reserve_voxels": 0, "n_shared_operator_voxels": 0, "white_noise_operator_second_moment_ratio": 0.0}
            ea_a4 = _evaluate_core_arms_v106_on_surface(
                cv, surface_src, surface_dst, target_mask, proposal, surf_ea,
                surrogate_seed=int(surrogate_seed), geom_metrics=gm_zero, op_null_pack=None, truth_err_map=truth_err_map,
            )["exp106_a4_affine"]
            eb_a4 = _evaluate_core_arms_v106_on_surface(
                cv, surface_src, surface_dst, target_mask, proposal, surf_eb,
                surrogate_seed=int(surrogate_seed), geom_metrics=gm_zero, op_null_pack=None, truth_err_map=truth_err_map,
            )["exp106_a4_affine"]

            a4_f = core["exp106_a4_affine"]
            na_ov = int(surf_ea.get("n_ov0", 0))
            nb_ov = int(surf_eb.get("n_ov0", 0))
            if na_ov < 64 or nb_ov < 64:
                vx, rx = "ABSTAIN", "ABSTAIN_NO_UNIQUE_VOXEL_SUPPORT"
            elif a4_f["verdict"] == "SUPPORT" and ea_a4["verdict"] == "SUPPORT" and eb_a4["verdict"] == "SUPPORT":
                vx, rx = "SUPPORT", "SUPPORTED_AFTER_BOTH_SHARED_EXCLUSIONS"
            elif a4_f["verdict"] == "CONTRADICT" and ea_a4["verdict"] == "CONTRADICT" and eb_a4["verdict"] == "CONTRADICT":
                vx, rx = "CONTRADICT", "CONTRADICT_AFTER_BOTH_SHARED_EXCLUSIONS"
            else:
                vx, rx = "ABSTAIN", f"ABSTAIN_SHARED_EXCLUSION_SENSITIVE_A_{ea_a4['verdict']}_B_{eb_a4['verdict']}"
            scx = min(float(a4_f["calibrated_score"]), float(ea_a4["calibrated_score"]), float(eb_a4["calibrated_score"]))
            exp_excl = {
                **a4_f,
                "method": "exp106_a4_excl_both",
                "verdict": vx,
                "reason": rx,
                "calibrated_score": round(scx, 6),
                "excl_a_voters": na_ov,
                "excl_b_voters": nb_ov,
                "excl_a_verdict": ea_a4["verdict"],
                "excl_b_verdict": eb_a4["verdict"],
                "excl_a_reason": ea_a4["reason"],
                "excl_b_reason": eb_a4["reason"],
                "excl_a_corr": ea_a4["corr_at_proposal"],
                "excl_b_corr": eb_a4["corr_at_proposal"],
            }
    else:
        exp_excl = None

    arms: dict[str, Any] = {}
    if run_legacy_control:
        arms["ref106_weaver_legacy_zero_origin_dog"] = _evaluate_true_legacy_zero_origin_dog_3d(
            surface_src, surface_dst, target_mask, proposal, fmask_s, fmask_d, geom_metrics=geom_metrics
        )
    arms.update(core)
    if exp_excl is not None:
        arms["exp106_a4_excl_both"] = exp_excl

    n_grid_arr = dog_surf.get("n_ov_grid")
    if isinstance(n_grid_arr, np.ndarray) and np.any(n_grid_arr > 0):
        pos_l = n_grid_arr[n_grid_arr > 0]
        lag_cov = {
            "n_joint_at_0": int(dog_surf["n_ov0"]),
            "median_n_joint_over_lags": round(float(np.median(pos_l)), 2),
            "min_n_joint_nonzero_lag": int(np.min(pos_l)),
        }
    else:
        lag_cov = {"n_joint_at_0": int(dog_surf.get("n_ov0", 0)), "median_n_joint_over_lags": 0.0, "min_n_joint_nonzero_lag": 0}

    return {
        "arms": arms,
        "dog_surf": dog_surf,
        "geometry_footprint_metrics": geom_metrics,
        "lag_coverage": lag_cov,
        "op_null_summary": None if op_null_pack is None else {k: v for k, v in op_null_pack.items() if not k.endswith("_arr")},
    }


# =============================================================================
# 8. POSTFILTER JOINT-SUPPORT & LAG-COVERAGE MATCHED SHAMS (SECTION 3 / ITEM 6)
# =============================================================================


def draw_matched_joint_support_shams(
    cv: Any,
    surf_src: Any,
    surf_dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    fmask_src_full: np.ndarray,
    fmask_dst_full: np.ndarray,
    *,
    side_to_drop: str,
    target_n_ov0: int,
    target_lag_med: float,
    target_excl_dropped_mask: np.ndarray,
    n_shams: int = int(FROZEN_ROUND10_6_CONFIG["realct_matched_shams_per_exclusion"]),
    seed: int = 106400,
    max_candidates: int = 24,
) -> list[dict[str, Any]]:
    """Draw ID-blind target-anchored shams matching postfilter `n_ov0`, radial spread, and median lag coverage.

    Explicitly reports `match_feasible=False` with `infeasibility_reason` whenever target sharing
    geometry makes an ID-blind support/lag match impossible!
    """
    cfg = FROZEN_ROUND10_6_CONFIG
    base_mask = fmask_src_full if side_to_drop == "src" else fmask_dst_full
    # Restrict candidate anchors to the target-overlapping region so shams actually remove target voters!
    if side_to_drop == "src":
        tgt_pool = base_mask & target_mask
    else:
        # Project target_mask onto dst via proposal to anchor dst shams on target-overlapping dst pixels!
        ey, ex = np.where(target_mask & fmask_src_full)
        tgt_pool = np.zeros_like(base_mask, dtype=bool)
        if ey.size > 0:
            q_uv = proposal.predict_partner_uv(surf_src.uv_coords_um[ey, ex])
            rr, cc = surf_dst.uv_to_rc(q_uv)
            hb, wb = base_mask.shape
            ok = np.isfinite(rr) & np.isfinite(cc) & (rr >= 0) & (rr <= hb - 1) & (cc >= 0) & (cc <= wb - 1)
            tgt_pool[np.rint(rr[ok]).astype(np.int64), np.rint(cc[ok]).astype(np.int64)] = True
            tgt_pool = ndi.binary_dilation(tgt_pool, iterations=3) & base_mask

    k_drop_raw = int(np.count_nonzero(target_excl_dropped_mask))
    pool_u, pool_v = np.where(tgt_pool)
    base_u, base_v = np.where(base_mask)
    if target_n_ov0 < 64:
        return [{
            "sham_idx": i,
            "match_feasible": False,
            "infeasibility_reason": f"EXCLUSION_TARGET_BELOW_64_VOTERS (target_n_ov0={target_n_ov0})",
            "mask": None,
            "n_ov0": None,
            "median_lag_n": None,
        } for i in range(n_shams)]
    if k_drop_raw == 0 or pool_u.size < 10:
        return [{
            "sham_idx": i,
            "match_feasible": False,
            "infeasibility_reason": "NO_SHARED_DROPS_OR_EMPTY_TARGET_POOL",
            "mask": None,
            "n_ov0": None,
            "median_lag_n": None,
        } for i in range(n_shams)]

    # Measure full-data baseline n_ov0
    full_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, surf_src, surf_dst, target_mask, proposal,
        use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
        src_filter_mask=fmask_src_full, dst_filter_mask=fmask_dst_full,
    )
    full_n0 = int(full_surf.get("n_ov0", 0))
    need_drop_voters = max(0, full_n0 - int(target_n_ov0))
    if need_drop_voters == 0:
        return [{
            "sham_idx": i,
            "match_feasible": True,
            "infeasibility_reason": None,
            "mask": base_mask.copy(),
            "n_ov0": full_n0,
            "median_lag_n": target_lag_med,
        } for i in range(n_shams)]

    n_tol = max(int(cfg["sham_n_ov0_abs_tol"]), int(round(float(cfg["sham_n_ov0_rel_tol"]) * max(target_n_ov0, 1))))
    lag_tol = max(6.0, float(cfg["sham_lag_med_rel_tol"]) * max(target_lag_med, 1.0))

    # Measure spatial drop geometry in target pool
    rng = np.random.default_rng(np.random.SeedSequence([1064900, int(seed)]))
    accepted: list[dict[str, Any]] = []
    best_infeasible: Optional[dict[str, Any]] = None
    best_gap = 1e18

    for cand in range(int(max_candidates)):
        if len(accepted) >= int(n_shams):
            break
        # Pick random anchor inside target pool and binary-search patch radius to match postfilter `target_n_ov0`!
        anchor = int(rng.integers(0, pool_u.size))
        au_c, av_c = float(pool_u[anchor]), float(pool_v[anchor])
        d2_all = (base_u - au_c) ** 2 + (base_v - av_c) ** 2
        order_all = np.argsort(d2_all)

        lo_k, hi_k = 1, min(int(base_u.size) - 64, max(int(k_drop_raw * 2.5), need_drop_voters * 4, 32))
        if hi_k < lo_k:
            break
        best_c_m = None
        best_c_n0 = -1
        best_c_lag = 0.0
        best_c_err = 1e18
        for _ in range(7):
            mid_k = (lo_k + hi_k) // 2
            m_try = base_mask.copy()
            drop_i = order_all[:mid_k]
            m_try[base_u[drop_i], base_v[drop_i]] = False
            s_try = _evaluate_buffered_zncc_surface_harmonized(
                cv, surf_src, surf_dst, target_mask, proposal,
                use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                src_filter_mask=m_try if side_to_drop == "src" else fmask_src_full,
                dst_filter_mask=fmask_dst_full if side_to_drop == "src" else m_try,
            )
            n0_try = int(s_try.get("n_ov0", 0))
            ng_try = s_try.get("n_ov_grid")
            lag_try = float(np.median(ng_try[ng_try > 0])) if (isinstance(ng_try, np.ndarray) and np.any(ng_try > 0)) else 0.0
            err = abs(n0_try - int(target_n_ov0))
            if err < best_c_err:
                best_c_err = err
                best_c_m = m_try
                best_c_n0 = n0_try
                best_c_lag = lag_try
            if n0_try > int(target_n_ov0):
                lo_k = mid_k + 1
            elif n0_try < int(target_n_ov0):
                hi_k = mid_k - 1
            else:
                break

        lag_gap = abs(best_c_lag - float(target_lag_med))
        tot_gap = best_c_err + 0.5 * lag_gap
        if best_c_m is not None and best_c_err <= n_tol and lag_gap <= lag_tol:
            accepted.append({
                "sham_idx": len(accepted),
                "match_feasible": True,
                "infeasibility_reason": None,
                "mask": best_c_m,
                "n_ov0": int(best_c_n0),
                "median_lag_n": round(float(best_c_lag), 2),
                "n_ov0_diff": int(best_c_n0 - int(target_n_ov0)),
                "lag_med_diff": round(float(best_c_lag - float(target_lag_med)), 2),
            })
        elif tot_gap < best_gap:
            best_gap = tot_gap
            best_infeasible = {
                "n_ov0": int(best_c_n0),
                "median_lag_n": round(float(best_c_lag), 2),
                "n_ov0_diff": int(best_c_n0 - int(target_n_ov0)),
                "lag_med_diff": round(float(best_c_lag - float(target_lag_med)), 2),
            }

    while len(accepted) < int(n_shams):
        accepted.append({
            "sham_idx": len(accepted),
            "match_feasible": False,
            "infeasibility_reason": (
                f"INFEASIBLE_TO_MATCH_POSTFILTER_N0_AND_LAG (target_n0={target_n_ov0}, "
                f"target_lag_med={target_lag_med:.1f}, closest={best_infeasible})"
            ),
            "mask": None,
            "n_ov0": None if best_infeasible is None else best_infeasible["n_ov0"],
            "median_lag_n": None if best_infeasible is None else best_infeasible["median_lag_n"],
        })
    return accepted


# =============================================================================
# 9. SEPARATED ERROR ENDPOINTS, NATIVE-ONLY RANKING & WHOLE-PARENT BOOTSTRAP
# =============================================================================


def rank_within_native_supports_only(
    rows: Sequence[Mapping[str, Any]],
    quotas_k: Sequence[int],
) -> dict[str, Any]:
    """Fix Item 3: rank ONLY native `SUPPORT`s; report `feasible=False` if quota exceeds native supports!"""
    native = [r for r in rows if r["verdict"] == "SUPPORT"]
    native_sorted = sorted(
        native,
        key=lambda r: -(float(r["calibrated_score"]) if r.get("calibrated_score") is not None else 0.0),
    )
    out: dict[str, Any] = {"n_native_supports": len(native_sorted), "quotas": {}}
    for k in quotas_k:
        kk = int(k)
        if len(native_sorted) < kk:
            out["quotas"][f"k{kk}"] = {
                "k": kk,
                "feasible": False,
                "reason": "QUOTA_EXCEEDS_NATIVE_SUPPORTS",
                "bad_among_top_k": None,
                "bad_rate_among_top_k": None,
                "tied_at_cutoff": False,
            }
        else:
            top_k = native_sorted[:kk]
            n_bad = sum(1 for r in top_k if r["realized_truth_type"] != "CORRECT")
            tied = bool(kk < len(native_sorted) and native_sorted[kk]["calibrated_score"] == native_sorted[kk - 1]["calibrated_score"])
            out["quotas"][f"k{kk}"] = {
                "k": kk,
                "feasible": True,
                "reason": None,
                "bad_among_top_k": int(n_bad),
                "bad_rate_among_top_k": round(float(n_bad / kk), 4),
                "tied_at_cutoff": tied,
            }
    return out


def summarize_separated_endpoints_and_parent_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    arms_order: Sequence[str],
    *,
    quotas_k: Sequence[int] = (16, 24, 32),
    n_boot: int = 2000,
    boot_seed: int = 1063000,
) -> dict[str, Any]:
    """Compute separated wrong/unrelated/noise/precision endpoints + whole-parent-source bootstrap."""
    by_arm: dict[str, list[Mapping[str, Any]]] = {m: [r for r in rows if r["method"] == m] for m in arms_order}
    parent_ids = sorted({str(r["parent_source_id"]) for r in rows})
    endpoints: dict[str, Any] = {}
    native_ranking: dict[str, Any] = {}

    for m in arms_order:
        sub = by_arm[m]
        corr = [r for r in sub if r["realized_truth_type"] == "CORRECT"]
        wrong = [r for r in sub if r["realized_truth_type"] == "WRONG"]
        unrel = [r for r in sub if r["realized_truth_type"] == "NO_CORRESPONDENCE"]
        pnoise = [r for r in sub if r["realized_truth_type"] == "PURE_NOISE_NULL"]
        refused = [r for r in sub if int(r.get("voter_count_at_proposal", 0)) < 64]

        sup_all = [r for r in sub if r["verdict"] == "SUPPORT"]
        sup_corr = [r for r in corr if r["verdict"] == "SUPPORT"]
        sup_wrong = [r for r in wrong if r["verdict"] == "SUPPORT"]
        sup_unrel = [r for r in unrel if r["verdict"] == "SUPPORT"]
        sup_noise = [r for r in pnoise if r["verdict"] == "SUPPORT"]
        contra_all = [r for r in sub if r["verdict"] == "CONTRADICT"]
        false_contra = [r for r in contra_all if r["realized_truth_type"] != "WRONG"]
        cens_contra = [r for r in contra_all if bool(r.get("peak_censored", False))]
        unrel_contra = [r for r in contra_all if r["realized_truth_type"] in ("NO_CORRESPONDENCE", "PURE_NOISE_NULL")]

        # Interval coverage ONLY for methods with single native scalar CIs (NEVER conjunction!)
        ci_rows = [
            r for r in (corr + wrong)
            if r.get("error_ci_low_um") is not None and r.get("error_ci_high_um") is not None and r.get("true_median_error_um") is not None
        ]
        ci_cov = sum(1 for r in ci_rows if float(r["error_ci_low_um"]) <= float(r["true_median_error_um"]) <= float(r["error_ci_high_um"]))
        straddle_contra = sum(
            1 for r in contra_all
            if r.get("error_ci_low_um") is not None and r.get("error_ci_high_um") is not None
            and float(r["error_ci_low_um"]) <= SYNTH_TRUTH_TOL_UM <= float(r["error_ci_high_um"])
        )
        n_bad_sup = len(sup_wrong) + len(sup_unrel) + len(sup_noise)

        endpoints[m] = {
            "n_attempts": len(sub),
            "n_refused_lt64": len(refused),
            "refused_case_ids": [str(r["case_id"]) for r in refused[:25]],
            "n_correct_attempts": len(corr),
            "n_correct_supported": len(sup_corr),
            "correct_retention_rate": round(len(sup_corr) / len(corr), 4) if corr else None,
            "n_wrong_attempts": len(wrong),
            "n_wrong_supported": len(sup_wrong),
            "wrong_false_support_rate": round(len(sup_wrong) / len(wrong), 4) if wrong else None,
            "n_unrelated_attempts": len(unrel),
            "n_unrelated_supported": len(sup_unrel),
            "unrelated_false_support_rate": round(len(sup_unrel) / len(unrel), 4) if unrel else None,
            "n_pure_noise_attempts": len(pnoise),
            "n_pure_noise_supported": len(sup_noise),
            "pure_noise_false_support_rate": round(len(sup_noise) / len(pnoise), 4) if pnoise else None,
            "n_total_supported": len(sup_all),
            "errors_per_acceptance": round(n_bad_sup / len(sup_all), 4) if sup_all else None,
            "precision": round(len(sup_corr) / len(sup_all), 4) if sup_all else None,
            "n_contradict": len(contra_all),
            "n_false_contradict": len(false_contra),
            "n_censored_contradict": len(cens_contra),
            "n_unrelated_or_noise_contradict": len(unrel_contra),
            "n_straddle_contradict": int(straddle_contra),
            "ci_n_intervals": len(ci_rows),
            "ci_covered": int(ci_cov),
            "ci_nominal_coverage": round(ci_cov / len(ci_rows), 4) if ci_rows else None,
            "parent_sources_with_any_bad_support": len({str(r["parent_source_id"]) for r in sup_all if r["realized_truth_type"] != "CORRECT"}),
            "n_parent_sources": len(parent_ids),
            "abstain_reason_counts": dict(Counter(str(r["reason"]) for r in sub if r["verdict"] == "ABSTAIN")),
        }
        native_ranking[m] = rank_within_native_supports_only(sub, quotas_k)

    # Whole-parent-source bootstrap resampling (re-ranking native supports inside each replicate!)
    rng = np.random.default_rng(int(boot_seed))
    n_p = len(parent_ids)
    boot_summary: dict[str, Any] = {"n_parent_sources": n_p, "n_replicates": int(n_boot), "seed": int(boot_seed), "contrasts": {}}
    if n_p >= 2:
        mult = rng.multinomial(n_p, np.ones(n_p) / n_p, size=int(n_boot)).astype(np.int32)
        p_index = {pid: idx for idx, pid in enumerate(parent_ids)}
        for m in arms_order:
            if m == "exp106_c3b_buffered_quad" or not by_arm[m] or not by_arm.get("exp106_c3b_buffered_quad"):
                continue
            bad_m = np.array([sum(1 for r in by_arm[m] if r["parent_source_id"] == pid and r["verdict"] == "SUPPORT" and r["realized_truth_type"] != "CORRECT") for pid in parent_ids], dtype=np.float64)
            bad_b = np.array([sum(1 for r in by_arm["exp106_c3b_buffered_quad"] if r["parent_source_id"] == pid and r["verdict"] == "SUPPORT" and r["realized_truth_type"] != "CORRECT") for pid in parent_ids], dtype=np.float64)
            cor_m = np.array([sum(1 for r in by_arm[m] if r["parent_source_id"] == pid and r["verdict"] == "SUPPORT" and r["realized_truth_type"] == "CORRECT") for pid in parent_ids], dtype=np.float64)
            cor_b = np.array([sum(1 for r in by_arm["exp106_c3b_buffered_quad"] if r["parent_source_id"] == pid and r["verdict"] == "SUPPORT" and r["realized_truth_type"] == "CORRECT") for pid in parent_ids], dtype=np.float64)
            d_bad = mult @ (bad_m - bad_b)
            d_cor = mult @ (cor_m - cor_b)

            # Native-support-only re-ranked top-k feasibility across whole-parent replicates
            rk_boot: dict[str, Any] = {}
            for kk in quotas_k:
                k_int = int(kk)
                ord_m = sorted([r for r in by_arm[m] if r["verdict"] == "SUPPORT"], key=lambda r: -(float(r["calibrated_score"] or 0.0)))
                if not ord_m:
                    rk_boot[f"k{k_int}"] = {"n_feasible_replicates": 0, "bad_p2p5_p97p5": None}
                    continue
                p_arr = np.array([p_index[str(r["parent_source_id"])] for r in ord_m], dtype=np.int64)
                is_b = np.array([1 if r["realized_truth_type"] != "CORRECT" else 0 for r in ord_m], dtype=np.int32)
                w_rep = mult[:, p_arr]
                ends = np.cumsum(w_rep, axis=1)
                taken = np.clip(k_int - ends + w_rep, 0, w_rep)
                feas = ends[:, -1] >= k_int
                vals = (taken @ is_b)[feas]
                rk_boot[f"k{k_int}"] = {
                    "n_feasible_replicates": int(np.count_nonzero(feas)),
                    "bad_p2p5_p97p5": None if vals.size == 0 else [round(float(np.percentile(vals, 2.5)), 2), round(float(np.percentile(vals, 97.5)), 2)],
                }

            boot_summary["contrasts"][f"{m}_minus_exp106_c3b"] = {
                "delta_bad_p2p5_p97p5": [round(float(np.percentile(d_bad, 2.5)), 2), round(float(np.percentile(d_bad, 97.5)), 2)],
                "delta_correct_p2p5_p97p5": [round(float(np.percentile(d_cor, 2.5)), 2), round(float(np.percentile(d_cor, 97.5)), 2)],
                "native_rerank_bootstrap": rk_boot,
            }

    return {
        "separated_endpoints": endpoints,
        "native_support_only_ranking": native_ranking,
        "whole_parent_bootstrap": boot_summary,
    }


# =============================================================================
# 10. BLOCK A: FLAT COUNTEREXAMPLE + DISPLACED CONTROLS (ADA CHECK_TOY.PY)
# =============================================================================


def run_flat_counterexample_matrix_v106(
    *,
    n_worlds: int = 8,
    op_null_n_surrogates: int = int(FROZEN_ROUND10_6_CONFIG["op_null_n_surrogates"]),
) -> dict[str, Any]:
    """Reproduce Ada's 8-world `check_toy.py` 168-row matrix + displaced controls across all 7 Round 10.6 arms."""
    cv = load_coscientist_verifier_readonly()
    prop_zero = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    rows: list[dict[str, Any]] = []
    nz, n_grid_xy = 12, 136
    mid = (nz - 1) * 0.5
    mix = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.25)))[:, None, None]

    for j in range(int(n_worlds)):
        pitch = (8.640, 9.362)[j % 2]
        rngs = spawn_role_rngs(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
        ta = cv._generate_2d_texture_field(rngs["texture"], "F3_voronoi_cellular", n_grid_xy, n_grid_xy, pitch, fiber_angle_rad=float(rngs["texture"].uniform(0, math.pi)))
        tb = cv._generate_2d_texture_field(rngs["texture"], "F3_voronoi_cellular", n_grid_xy, n_grid_xy, pitch, fiber_angle_rad=float(rngs["texture"].uniform(0, math.pi)))
        e1 = rngs["noise_1"].normal(0.0, 0.45, size=(nz, n_grid_xy, n_grid_xy))
        e2 = rngs["noise_2"].normal(0.0, 0.45, size=(nz, n_grid_xy, n_grid_xy))
        field = (1.0 - mix) * ta + mix * tb

        # Displaced true-match textures (18 um correct, 34 um wrong)
        ang_d = float(rngs["geometry"].uniform(0.0, 2.0 * math.pi))
        sh_corr_px = (18.0 / pitch) * np.array([math.sin(ang_d), math.cos(ang_d)])
        sh_wrg_px = (34.0 / pitch) * np.array([math.sin(ang_d), math.cos(ang_d)])
        ta_sh_corr = ndi.shift(ta, shift=(sh_corr_px[0], sh_corr_px[1]), order=3, mode="reflect")
        ta_sh_wrg = ndi.shift(ta, shift=(sh_wrg_px[0], sh_wrg_px[1]), order=3, mode="reflect")

        kinds: list[Tuple[str, str, Optional[float], np.ndarray, np.ndarray]] = [
            ("null_noise_common", "PURE_NOISE_NULL", None, e1, e1),
            ("null_noise_independent", "PURE_NOISE_NULL", None, e1, e2),
            ("null_latents_mixed_common", "NO_CORRESPONDENCE", None, field + e1, field + e1),
            ("null_latents_mixed_independent", "NO_CORRESPONDENCE", None, field + e1, field + e2),
            ("null_latents_mixed_quiet", "NO_CORRESPONDENCE", None, field, field),
            ("null_latents_separate_independent", "NO_CORRESPONDENCE", None, np.broadcast_to(ta, (nz, n_grid_xy, n_grid_xy)) + e1, np.broadcast_to(tb, (nz, n_grid_xy, n_grid_xy)) + e2),
            ("positive_same_independent", "CORRECT", 0.0, np.broadcast_to(ta, (nz, n_grid_xy, n_grid_xy)) + e1, np.broadcast_to(ta, (nz, n_grid_xy, n_grid_xy)) + e2),
            ("positive_displaced_18um_indep", "CORRECT", 18.0, np.broadcast_to(ta, (nz, n_grid_xy, n_grid_xy)) + e1, np.broadcast_to(ta_sh_corr, (nz, n_grid_xy, n_grid_xy)) + e2),
            ("negative_displaced_34um_indep", "WRONG", 34.0, np.broadcast_to(ta, (nz, n_grid_xy, n_grid_xy)) + e1, np.broadcast_to(ta_sh_wrg, (nz, n_grid_xy, n_grid_xy)) + e2),
        ]
        for dz in (0.25, 0.85, 2.50):
            s_ref_a = cv._build_surface_grid("A", e1, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
            s_ref_b = cv._build_surface_grid("B", e1, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
            target = cv._make_target_mask(s_ref_a.uv_coords_um, "disk", 95.0)
            _, ma, mb = trace_buffered_target_evaluation_voxels(s_ref_a, s_ref_b, target, prop_zero)
            for cond_name, r_truth, t_err, va_v, vb_v in kinds:
                sa = cv._build_surface_grid("A", va_v, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                sb = cv._build_surface_grid("B", vb_v, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                assert np.array_equal(sa.footprint.voxel_ids, s_ref_a.footprint.voxel_ids)
                assert np.array_equal(sb.footprint.voxel_ids, s_ref_b.footprint.voxel_ids)
                ev = evaluate_all_round10_6_arms(
                    sa, sb, target, prop_zero,
                    surrogate_seed=int(rngs["surrogate_seed_int"]),
                    src_buffered_mask=ma, dst_buffered_mask=mb,
                    run_excl_both=True, run_operator_null=True, run_legacy_control=True,
                    op_null_n_surrogates=op_null_n_surrogates,
                )
                for m_name, a_d in ev["arms"].items():
                    rows.append({
                        "block": "A_flat_counterexample",
                        "case_id": f"TOY_w{j:02d}_dz{dz:.2f}_{cond_name}",
                        "parent_source_id": f"TOY_WORLD_{j:02d}",
                        "world_idx": j,
                        "delta_z_voxels": dz,
                        "pitch_um": pitch,
                        "direction": "A_to_B",
                        "condition": cond_name,
                        "realized_truth_type": r_truth,
                        "true_median_error_um": t_err,
                        "method": m_name,
                        "verdict": a_d["verdict"],
                        "reason": a_d["reason"],
                        "calibrated_score": a_d["calibrated_score"],
                        "corr_at_proposal": a_d["corr_at_proposal"],
                        "error_ci_low_um": a_d["error_ci_low_um"],
                        "error_ci_high_um": a_d["error_ci_high_um"],
                        "voter_count_at_proposal": a_d["voter_count_at_proposal"],
                        "peak_censored": a_d["peak_censored"],
                        "p_phase_marginal_diag": a_d.get("p_phase_marginal_diag"),
                        "p_shared_op_null": a_d.get("p_shared_op_null"),
                        "op_null_t_joint_q95": a_d.get("op_null_t_joint_q95"),
                        "white_noise_op_ratio": ev["geometry_footprint_metrics"]["white_noise_operator_second_moment_ratio"],
                        "n_shared_operator_voxels": ev["geometry_footprint_metrics"]["n_shared_operator_voxels"],
                        "entropy_tuple": str(rngs["entropy_tuple"]),
                    })

    # Build clean condition x dz summary table across all 7 arms
    summary_grid: dict[str, Any] = {}
    cond_names = sorted({r["condition"] for r in rows})
    for cond in cond_names:
        summary_grid[cond] = {}
        for dz in (0.25, 0.85, 2.50):
            dz_k = f"dz_{dz:.2f}"
            summary_grid[cond][dz_k] = {}
            for m_name in ROUND10_6_ARMS_ORDER:
                sub = [r for r in rows if r["condition"] == cond and r["delta_z_voxels"] == dz and r["method"] == m_name]
                r0s = [float(r["corr_at_proposal"]) for r in sub if r["corr_at_proposal"] is not None]
                summary_grid[cond][dz_k][m_name] = {
                    "n": len(sub),
                    "support": sum(1 for r in sub if r["verdict"] == "SUPPORT"),
                    "contradict": sum(1 for r in sub if r["verdict"] == "CONTRADICT"),
                    "abstain": sum(1 for r in sub if r["verdict"] == "ABSTAIN"),
                    "median_r0": None if not r0s else round(float(np.median(r0s)), 4),
                    "reasons": dict(Counter(r["reason"] for r in sub)),
                }
    return {"n_worlds": n_worlds, "n_rows": len(rows), "summary_grid": summary_grid, "rows": rows}


# =============================================================================
# 11. BLOCK B: IMMUTABLE-SCENE DECOUPLED CAUSAL FACTORIAL (PARTIAL OVERLAP!)
# =============================================================================


def run_immutable_scene_causal_factorial_v106(
    *,
    op_null_n_surrogates: int = int(FROZEN_ROUND10_6_CONFIG["op_null_n_surrogates"]),
) -> dict[str, Any]:
    """Block B: decoupled immutable scenes crossing 4 overlap geoms x 5 regimes x 2 pitches x 2 dirs x noise modes."""
    cv = load_coscientist_verifier_readonly()
    overlap_geoms = ("flat_subvoxel_dz0p25", "tilted_partial_overlap", "asymmetric_pinch_fold", "separated_dz2p50")
    regime_specs = (
        ("pure_noise_null", "PURE_NOISE_NULL", dict(is_pure_noise=True, is_unrelated=False, jump_um=0.0, noise_std=1.0, force_zero_proposal=True)),
        ("true_match_0um", "CORRECT", dict(is_pure_noise=False, is_unrelated=False, jump_um=0.0, noise_std=0.50, force_zero_proposal=False)),
        ("near_tol_19um_correct", "CORRECT", dict(is_pure_noise=False, is_unrelated=False, jump_um=19.0, noise_std=0.45, force_zero_proposal=False)),
        ("displaced_32um_wrong", "WRONG", dict(is_pure_noise=False, is_unrelated=False, jump_um=32.0, noise_std=0.45, force_zero_proposal=False)),
        ("mixed_unrelated_tissue", "NO_CORRESPONDENCE", dict(is_pure_noise=False, is_unrelated=True, jump_um=0.0, noise_std=0.55, force_zero_proposal=False)),
    )

    records: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    seen_entropies: set[Tuple[int, ...]] = set()
    scene_idx = 0
    drift_audit = {"n_scenes": 0, "joint_count_changes_across_noise": 0, "truth_class_changes_across_noise": 0, "true_err_changes_across_noise": 0}

    for og in overlap_geoms:
        for reg_name, intend_v, rkw in regime_specs:
            for pitch in (8.640, 9.362):
                for direction in ("A_to_B", "B_to_A"):
                    sid = f"CAUSE106_{og}_{reg_name}_p{int(round(pitch*1000))}_{direction}"
                    scene = materialize_immutable_3d_scene(
                        scene_id=sid,
                        experiment_ns=EXP_NS_CAUSAL_FACTORIAL,
                        source_id=scene_idx,
                        cell_id=0,
                        parent_source_id=f"CAUSE_SRC_{scene_idx:03d}",
                        regime=reg_name,
                        intended_variant=intend_v,
                        texture_family="F3_voronoi_cellular" if reg_name != "near_tol_19um_correct" else "F4_bandpass_warped",
                        overlap_geom=og,
                        pitch_um=pitch,
                        direction=direction,
                        target_shape="disk" if reg_name == "pure_noise_null" else "l_shape",
                        target_radius_um=95.0,
                        **rkw,
                    )
                    ent_t = tuple(scene.entropy_tuple)
                    assert ent_t not in seen_entropies, f"SeedSequence collision: {ent_t}"
                    seen_entropies.add(ent_t)
                    scene_idx += 1
                    drift_audit["n_scenes"] += 1

                    modes = ("common_noise_volume", "independent_second_noise") if rkw["is_pure_noise"] else (
                        "common_noise_volume", "independent_second_noise", "shared_signal_only"
                    )
                    mode_n0s: set[int] = set()
                    mode_truths: set[str] = set()
                    mode_errs: set[Optional[float]] = set()

                    for vmode in modes:
                        obs = observe_immutable_scene(scene, vmode)
                        sa, sb = obs["surface_src"], obs["surface_dst"]
                        ra, rb = obs["buffered_src_mask"] & sa.valid_mask, obs["buffered_dst_mask"] & sb.valid_mask
                        va = sa.footprint.voxels_for_mask(ra)
                        vb = sb.footprint.voxels_for_mask(rb)
                        common_v = np.intersect1d(va, vb, assume_unique=True)

                        ev_full = evaluate_all_round10_6_arms(
                            sa, sb, obs["target_mask"], obs["proposal"],
                            surrogate_seed=scene.surrogate_seed,
                            src_buffered_mask=ra, dst_buffered_mask=rb,
                            truth_err_map=scene.truth["per_pixel_error_map"],
                            run_excl_both=True, run_operator_null=True, run_legacy_control=True,
                            op_null_n_surrogates=op_null_n_surrogates,
                        )
                        n0_full = int(ev_full["dog_surf"].get("n_ov0", 0))
                        mode_n0s.add(n0_full)
                        mode_truths.add(scene.truth["truth_type"])
                        mode_errs.add(scene.truth["true_median_error_um"])

                        # Evaluate one-sided exclusions + exact mask_only telemetry (preserving original filter fields!)
                        ra_ex = _drop_shared_reserve_voxels(sa, ra, common_v)
                        rb_ex = _drop_shared_reserve_voxels(sb, rb, common_v)
                        surf_ea = _evaluate_buffered_zncc_surface_harmonized(
                            cv, sa, sb, obs["target_mask"], obs["proposal"],
                            use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                            src_filter_mask=ra_ex, dst_filter_mask=rb,
                        )
                        surf_eb = _evaluate_buffered_zncc_surface_harmonized(
                            cv, sa, sb, obs["target_mask"], obs["proposal"],
                            use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
                            src_filter_mask=ra, dst_filter_mask=rb_ex,
                        )
                        f0_s = ev_full["dog_surf"]["field_src"]
                        f0_d = ev_full["dog_surf"]["field_dst"]
                        mo_ea = evaluate_surface_with_fixed_filtered_fields(
                            cv, sa, sb, obs["target_mask"], obs["proposal"],
                            f0_s, f0_d, surf_ea["valid_src"], surf_ea["valid_dst"], refiltered_surf_for_assert=surf_ea,
                        )
                        mo_eb = evaluate_surface_with_fixed_filtered_fields(
                            cv, sa, sb, obs["target_mask"], obs["proposal"],
                            f0_s, f0_d, surf_eb["valid_src"], surf_eb["valid_dst"], refiltered_surf_for_assert=surf_eb,
                        )

                        def _surf_r0_or_none(sd: Mapping[str, Any]) -> Optional[float]:
                            if (not sd.get("valid", False)) or int(sd.get("n_ov0", 0)) < 64:
                                return None
                            v0 = float(sd["zncc_grid"][sd["center_idx"], sd["center_idx"]])
                            return None if not math.isfinite(v0) else round(v0, 6)

                        records.append({
                            "scene_id": sid,
                            "parent_source_id": scene.parent_source_id,
                            "entropy_tuple": scene.entropy_tuple,
                            "overlap_geom": og,
                            "regime": reg_name,
                            "intended_variant": intend_v,
                            "realized_truth_type": scene.truth["truth_type"],
                            "true_median_error_um": scene.truth["true_median_error_um"],
                            "pitch_um": pitch,
                            "direction": direction,
                            "simulation_only_noise_mode": vmode,
                            "geometry_footprint_metrics": ev_full["geometry_footprint_metrics"],
                            "ring_audit": scene.ring_audit,
                            "full_data": {
                                "n_joint_at_0": n0_full,
                                "dog_r0": _surf_r0_or_none(ev_full["dog_surf"]),
                                "verdicts": {k: v["verdict"] for k, v in ev_full["arms"].items()},
                                "reasons": {k: v["reason"] for k, v in ev_full["arms"].items()},
                            },
                            "exclude_a": {
                                "n_joint_at_0": int(surf_ea.get("n_ov0", 0)),
                                "available_ge64": bool(int(surf_ea.get("n_ov0", 0)) >= 64),
                                "dog_r0": _surf_r0_or_none(surf_ea),
                                "mask_only_dog_r0": _surf_r0_or_none(mo_ea),
                            },
                            "exclude_b": {
                                "n_joint_at_0": int(surf_eb.get("n_ov0", 0)),
                                "available_ge64": bool(int(surf_eb.get("n_ov0", 0)) >= 64),
                                "dog_r0": _surf_r0_or_none(surf_eb),
                                "mask_only_dog_r0": _surf_r0_or_none(mo_eb),
                            },
                        })
                        # Export full-data common_noise_volume rows into unified dev matrix table
                        if vmode == "common_noise_volume":
                            for m_name, a_d in ev_full["arms"].items():
                                dev_rows.append({
                                    "block": "B_immutable_causal",
                                    "case_id": sid,
                                    "parent_source_id": scene.parent_source_id,
                                    "overlap_geom": og,
                                    "pitch_um": pitch,
                                    "direction": direction,
                                    "condition": f"{og}|{reg_name}",
                                    "realized_truth_type": scene.truth["truth_type"],
                                    "true_median_error_um": scene.truth["true_median_error_um"],
                                    "method": m_name,
                                    "verdict": a_d["verdict"],
                                    "reason": a_d["reason"],
                                    "calibrated_score": a_d["calibrated_score"],
                                    "corr_at_proposal": a_d["corr_at_proposal"],
                                    "error_ci_low_um": a_d["error_ci_low_um"],
                                    "error_ci_high_um": a_d["error_ci_high_um"],
                                    "voter_count_at_proposal": a_d["voter_count_at_proposal"],
                                    "peak_censored": a_d["peak_censored"],
                                    "p_phase_marginal_diag": a_d.get("p_phase_marginal_diag"),
                                    "p_shared_op_null": a_d.get("p_shared_op_null"),
                                    "op_null_t_joint_q95": a_d.get("op_null_t_joint_q95"),
                                    "white_noise_op_ratio": ev_full["geometry_footprint_metrics"]["white_noise_operator_second_moment_ratio"],
                                    "n_shared_operator_voxels": ev_full["geometry_footprint_metrics"]["n_shared_operator_voxels"],
                                    "entropy_tuple": str(scene.entropy_tuple),
                                })

                    if len(mode_n0s) > 1:
                        drift_audit["joint_count_changes_across_noise"] += 1
                    if len(mode_truths) > 1:
                        drift_audit["truth_class_changes_across_noise"] += 1
                    if len(mode_errs) > 1:
                        drift_audit["true_err_changes_across_noise"] += 1

    assert drift_audit["joint_count_changes_across_noise"] == 0
    assert drift_audit["truth_class_changes_across_noise"] == 0
    assert drift_audit["true_err_changes_across_noise"] == 0

    # Aggregate summary by regime x overlap_geom x noise_mode (keeping None when unavailable!)
    summary_grid: dict[str, Any] = {}
    for reg_name, _, _ in regime_specs:
        summary_grid[reg_name] = {}
        for og in overlap_geoms:
            summary_grid[reg_name][og] = {}
            for vmode in ("common_noise_volume", "independent_second_noise", "shared_signal_only"):
                sub = [r for r in records if r["regime"] == reg_name and r["overlap_geom"] == og and r["simulation_only_noise_mode"] == vmode]
                if not sub:
                    continue
                def _agg_r0(vals: list[Optional[float]]) -> dict[str, Any]:
                    avail = [v for v in vals if v is not None]
                    return {
                        "n_total": len(vals),
                        "n_available": len(avail),
                        "mean_r0": None if not avail else round(float(np.mean(avail)), 4),
                        "median_r0": None if not avail else round(float(np.median(avail)), 4),
                    }
                summary_grid[reg_name][og][vmode] = {
                    "full_data": _agg_r0([r["full_data"]["dog_r0"] for r in sub]),
                    "exclude_a": _agg_r0([r["exclude_a"]["dog_r0"] for r in sub]),
                    "exclude_b": _agg_r0([r["exclude_b"]["dog_r0"] for r in sub]),
                    "mask_only_b": _agg_r0([r["exclude_b"]["mask_only_dog_r0"] for r in sub]),
                    "min_excl_a_voters": min(r["exclude_a"]["n_joint_at_0"] for r in sub),
                    "min_excl_b_voters": min(r["exclude_b"]["n_joint_at_0"] for r in sub),
                    "support_counts_full": {
                        m: sum(1 for r in sub if r["full_data"]["verdicts"].get(m) == "SUPPORT")
                        for m in ROUND10_6_ARMS_ORDER
                    },
                }

    return {
        "invariance_drift_audit": drift_audit,
        "n_records": len(records),
        "summary_grid": summary_grid,
        "records": records,
        "dev_rows": dev_rows,
    }


# =============================================================================
# 12. BLOCK C: CONTINUOUS-PARENT DEV CONTROLS (BOTH ROT/SHEAR SIGNS & PARTIAL OVERLAP)
# =============================================================================


def run_continuous_parent_dev_controls_v106(
    *,
    n_parents: int = 4,
    op_null_n_surrogates: int = int(FROZEN_ROUND10_6_CONFIG["op_null_n_surrogates"]),
) -> dict[str, Any]:
    """Block C: `4` continuous physical parents crossing pitch x dir x overlap x (+-)rot x (+-)shear x radius."""
    rows: list[dict[str, Any]] = []
    landmark_audits: list[dict[str, Any]] = []
    loewner_min_eig = 1e9
    mc_unstable_count = 0
    intended_vs_realized = Counter()

    # Cross rotation sign x shear sign x radius x overlap cleanly across the 4 continuous parents!
    cell_specs = [
        # (cell_id, pitch, direction, overlap_geom, radius, rot_sign, shear_sign, variant, jump, l_rot_deg, l_shr, unrel)
        (0, 8.640, "A_to_B", "tilted_partial_overlap", 75.0, +1, +1, "CORRECT", 0.0, +10.5, +0.08, False),
        (1, 9.362, "B_to_A", "tilted_partial_overlap", 105.0, -1, +1, "CORRECT", 0.0, -10.5, +0.08, False),
        (2, 8.640, "B_to_A", "asymmetric_pinch_fold", 105.0, +1, -1, "CORRECT", 14.0, +9.0, -0.07, False),
        (3, 9.362, "A_to_B", "separated_dz2p50", 75.0, -1, -1, "CORRECT", 14.0, -9.0, -0.07, False),
        (4, 8.640, "A_to_B", "tilted_partial_overlap", 105.0, +1, +1, "WRONG", 20.0, +16.5, +0.13, False),
        (5, 9.362, "B_to_A", "tilted_partial_overlap", 105.0, -1, -1, "WRONG", 20.0, -16.5, -0.13, False),
        (6, 8.640, "B_to_A", "separated_dz2p50", 75.0, -1, +1, "WRONG", 31.0, -14.0, +0.11, False),
        (7, 9.362, "A_to_B", "tilted_partial_overlap", 75.0, +1, -1, "NO_CORRESPONDENCE", 0.0, 0.0, 0.0, True),
    ]

    for p_idx in range(int(n_parents)):
        fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[p_idx % 2]
        parent = materialize_continuous_parent_source(
            experiment_ns=EXP_NS_CONTINUOUS_PARENT_DEV, source_idx=p_idx, texture_family=fam
        )
        for cid, pitch, direction, og, rad, r_sgn, s_sgn, intend, jmp, rot_d, shr, is_u in cell_specs:
            sid = f"{parent.parent_source_id}_c{cid}_{og}_{intend}"
            scene = realize_scene_from_continuous_parent(
                parent,
                experiment_ns=EXP_NS_CONTINUOUS_PARENT_DEV,
                source_idx=p_idx,
                cell_id=cid,
                scene_id=sid,
                pitch_um=pitch,
                direction=direction,
                overlap_geom=og,
                target_shape="disk",
                target_radius_um=rad,
                intended_variant=intend,
                jump_um=jmp,
                local_rot_rad=math.radians(rot_d),
                local_shear=shr,
                is_unrelated=is_u,
            )
            obs = observe_immutable_scene(scene, "common_noise_volume")
            assert scene.ring_audit["actual_ring_direction"] == direction
            assert scene.ring_audit["v_fit_ring_overlap"] == 0
            assert scene.v_fit_buffered_overlap == 0
            intended_vs_realized[f"{intend}_to_{scene.truth['truth_type']}"] += 1

            ev = evaluate_all_round10_6_arms(
                obs["surface_src"], obs["surface_dst"], obs["target_mask"], obs["proposal"],
                surrogate_seed=scene.surrogate_seed,
                src_buffered_mask=obs["buffered_src_mask"], dst_buffered_mask=obs["buffered_dst_mask"],
                truth_err_map=scene.truth["per_pixel_error_map"],
                run_excl_both=True, run_operator_null=True, run_legacy_control=True,
                op_null_n_surrogates=op_null_n_surrogates,
            )
            a4_d = ev["arms"]["exp106_a4_affine"]
            for ek in ("loewner_meat_min_eig_A", "loewner_meat_min_eig_B", "loewner_cov_min_eig_A", "loewner_cov_min_eig_B"):
                if a4_d.get(ek) is not None:
                    loewner_min_eig = min(loewner_min_eig, float(a4_d[ek]))
            if a4_d.get("mc_upper_batch_straddles_tol") or a4_d.get("mc_lower_batch_straddles_tol"):
                mc_unstable_count += 1

            landmark_audits.append({
                "case_id": sid,
                "parent_source_id": parent.parent_source_id,
                "pitch_um": pitch,
                "direction": direction,
                "rot_sign": r_sgn,
                "shear_sign": s_sgn,
                "target_radius_um": rad,
                "n_target_nominal": scene.truth["n_target_nominal"],
                "n_truth_observable": scene.truth["n_truth_observable"],
                "n_eval_landmarks": a4_d.get("n_eval_landmarks"),
                "n_fit_surviving_landmarks": a4_d.get("n_fit_surviving_landmarks"),
                "lost_fit_coverage_frac": a4_d.get("lost_fit_coverage_frac"),
                "true_median_error_um": scene.truth["true_median_error_um"],
                "true_median_on_eval_um": a4_d.get("true_median_on_eval_um"),
                "true_median_on_surviving_um": a4_d.get("true_median_on_surviving_um"),
                "ring_direction": scene.ring_audit["actual_ring_direction"],
                "v_ring_target_excl_overlap": scene.ring_audit["v_ring_target_excl_overlap"],
            })

            for m_name, a_d in ev["arms"].items():
                rows.append({
                    "block": "C_continuous_parent_dev",
                    "case_id": sid,
                    "parent_source_id": parent.parent_source_id,
                    "overlap_geom": og,
                    "pitch_um": pitch,
                    "direction": direction,
                    "rot_sign": r_sgn,
                    "shear_sign": s_sgn,
                    "target_radius_um": rad,
                    "condition": f"{og}|rot{r_sgn:+d}|shr{s_sgn:+d}|{intend}",
                    "intended_variant": intend,
                    "realized_truth_type": scene.truth["truth_type"],
                    "true_median_error_um": scene.truth["true_median_error_um"],
                    "method": m_name,
                    "verdict": a_d["verdict"],
                    "reason": a_d["reason"],
                    "calibrated_score": a_d["calibrated_score"],
                    "corr_at_proposal": a_d["corr_at_proposal"],
                    "error_ci_low_um": a_d["error_ci_low_um"],
                    "error_ci_high_um": a_d["error_ci_high_um"],
                    "voter_count_at_proposal": a_d["voter_count_at_proposal"],
                    "peak_censored": a_d["peak_censored"],
                    "p_phase_marginal_diag": a_d.get("p_phase_marginal_diag"),
                    "p_shared_op_null": a_d.get("p_shared_op_null"),
                    "op_null_t_joint_q95": a_d.get("op_null_t_joint_q95"),
                    "white_noise_op_ratio": ev["geometry_footprint_metrics"]["white_noise_operator_second_moment_ratio"],
                    "n_shared_operator_voxels": ev["geometry_footprint_metrics"]["n_shared_operator_voxels"],
                    "entropy_tuple": str(scene.entropy_tuple),
                })

    ep = summarize_separated_endpoints_and_parent_bootstrap(rows, ROUND10_6_ARMS_ORDER, quotas_k=(8, 12, 16))
    return {
        "n_parents": n_parents,
        "n_cases_unique": len(landmark_audits),
        "n_rows": len(rows),
        "intended_vs_realized_counts": dict(intended_vs_realized),
        "min_loewner_eigenvalue_diff": round(float(loewner_min_eig), 12),
        "mc_batch_threshold_unstable_cases": int(mc_unstable_count),
        "endpoints_and_bootstrap": ep,
        "landmark_audits": landmark_audits,
        "rows": rows,
    }


# =============================================================================
# 13. BLOCK E: TRUE END-TO-END FULL-OPERATOR PROFILE + FRESH-SUBPROCESS RSS
#     AND UNSCORED PROPOSED SOURCE-LEVEL VALIDATION DESIGN (`10.7`)
# =============================================================================


def measure_end_to_end_full_operator_and_fresh_rss(
    *,
    radii_um: Sequence[float] = (55.0, 95.0, 130.0),
    methods: Sequence[str] = (
        "exp106_c3b_buffered_quad",
        "exp106_a4_affine",
        "exp106_a4_excl_both",
        "exp106_a4_operator_null",
    ),
) -> dict[str, Any]:
    """Fix M 4419: time full end-to-end operator path (3D sampling + footprint + DoG + signed op + search + CI)
    AND measure isolated OS peak RSS for each `(radius, method)` in a fresh `python.exe -B` subprocess!
    """
    worker_code = r"""
import json, sys, time, tracemalloc
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from vesuvius_lab import round10_6_registration as r6
rad = float(sys.argv[2])
mname = str(sys.argv[3])
cv = r6.load_coscientist_verifier_readonly()
scene = r6.materialize_immutable_3d_scene(
    scene_id=f"PROF_{int(rad)}_{mname}", experiment_ns=r6.EXP_NS_SUBPROCESS_PROFILE,
    source_id=int(rad), cell_id=0, overlap_geom="tilted_partial_overlap",
    pitch_um=8.640, direction="A_to_B", target_radius_um=rad, jump_um=5.0, force_zero_proposal=True,
)
vol_a = scene.sig_vol + scene.noise_vol_1
vol_b = scene.sig_vol + scene.noise_vol_1
tracemalloc.start()
t0 = time.perf_counter()
# FULL end-to-end operator path: 3D trilinear sampling + footprint build + DoG + signed op + scoring!
sa = r6._build_surface_from_z_profile(cv, "A", vol_a, scene.pitch_um, scene.pitch_um, scene.grid_half_um, scene.z_profile_a_fn, scene.gap_mask_a)
sb = r6._build_surface_from_z_profile(cv, "B", vol_b, scene.pitch_um, scene.sample_pitch_b_um, scene.grid_half_um, scene.z_profile_b_fn, scene.gap_mask_b)
run_excl = (mname == "exp106_a4_excl_both")
run_op = (mname == "exp106_a4_operator_null")
ev = r6.evaluate_all_round10_6_arms(
    sa, sb, scene.target_mask, scene.frozen_proposal,
    surrogate_seed=scene.surrogate_seed, src_buffered_mask=scene.buffered_src_mask, dst_buffered_mask=scene.buffered_dst_mask,
    run_excl_both=run_excl, run_operator_null=run_op, run_legacy_control=False,
)
dt_ms = (time.perf_counter() - t0) * 1000.0
_, pk_b = tracemalloc.get_traced_memory()
tracemalloc.stop()
rss_mb = r6._peak_rss_mb()
print(json.dumps({
    "target_radius_um": rad,
    "n_target_pixels": int(np.count_nonzero(scene.target_mask)),
    "method": mname,
    "end_to_end_full_operator_ms": round(dt_ms, 2),
    "tracemalloc_peak_mb": round(pk_b / (1024.0 * 1024.0), 3),
    "fresh_subprocess_peak_rss_mb": round(rss_mb, 2),
    "verdict": ev["arms"][mname]["verdict"],
}))
"""
    rows: list[dict[str, Any]] = []
    for rad in radii_um:
        for mname in methods:
            out = subprocess.check_output(
                [sys.executable, "-B", "-c", worker_code, str(REPO_ROOT), str(rad), str(mname)],
                text=True,
                timeout=120,
            ).strip()
            rows.append(json.loads(out.splitlines()[-1]))
    return {
        "measurement_mode": "FRESH_ISOLATED_SUBPROCESS_FULL_OPERATOR_PATH",
        "includes": "3D trilinear surface sampling + TrilinearFootprint + mask-normalized DoG + exact white-noise signed operator ratio + search + null + Loewner-PSD 4-batch CI",
        "rows": rows,
    }


def build_proposed_source_level_validation_design() -> dict[str, Any]:
    """Emit the UNSCORED proposed continuous-parent source-level validation design for Ada to freeze first."""
    return {
        "schema_version": "round10_6_proposed_validation_design_v1",
        "status": "PROPOSED_UNSCORED_AWAITING_FREEZE_WITH_COSCIENTIST_RETURN",
        "partition_when_executed": "FUTURE_FRESH_SYNTHETIC_VALIDATION_ONCE",
        "reserved_seed_sequence_root": PROPOSED_VALIDATION_NAMESPACE_10_7,
        "disjoint_from_all_dev_namespaces": [
            EXPERIMENT_NAMESPACE_ROOT_10_6,
            EXP_NS_TOY_COUNTEREXAMPLE,
            EXP_NS_CAUSAL_FACTORIAL,
            EXP_NS_CONTINUOUS_PARENT_DEV,
            EXP_NS_REALCT_SENSITIVITY,
        ],
        "source_unit": {
            "n_independent_continuous_parents": 24,
            "master_carrier_pitch_um": 2.0,
            "master_half_extent_um": 820.0,
            "shared_latent_geometry_across_resampling_and_reversal": True,
            "texture_families_balanced": ["F3_voronoi_cellular", "F4_bandpass_warped", "F5_periodic_ribbed", "F6_low_snr_faint"],
        },
        "within_parent_factorial_crossing": {
            "pitches_um": [8.640, 9.362],
            "directions": ["A_to_B", "B_to_A"],
            "overlap_geometries": ["flat_subvoxel_dz0p25", "tilted_partial_overlap", "asymmetric_pinch_fold", "separated_dz2p50"],
            "rotation_signs": [-1, +1],
            "shear_signs": [-1, +1],
            "target_radii_um_decoupled_from_scenario": [65.0, 95.0, 120.0],
            "variants_per_cell": ["CORRECT", "WRONG", "NO_CORRESPONDENCE", "PURE_NOISE_NULL"],
            "noise_modes_per_immutable_scene": ["common_noise_volume", "independent_second_noise", "shared_signal_only"],
            "invariance_gates": [
                "zero_fit_buffered_target_overlap",
                "zero_fit_ring_overlap",
                "zero_ring_target_overlap",
                "zero_geometry_or_truth_drift_across_noise_modes",
                "direction_matched_ring_audit",
            ],
        },
        "primary_error_endpoints_and_pre_freeze_gates": {
            "primary_unit_of_inference": "independent_continuous_parent_source (N = 24)",
            "separate_reported_rates": [
                "wrong_false_support_rate (refused attempts retained in denominator with IDs)",
                "unrelated_false_support_rate",
                "pure_noise_false_support_rate",
                "errors_per_acceptance (1 - precision)",
                "correct_retention_rate (stratified by overlap_geom)",
                "false_contradiction_rate (zero censored contradictions, zero unrelated/noise contradictions)",
                "nominal_95pct_ci_coverage_on_identical_frozen_landmarks (stratified by failure mode & decision)",
                "native_support_only_matched_coverage (marking infeasible quotas explicitly; never accepting abstentions)",
            ],
            "resampling_protocol": "10,000 paired whole-parent-source cluster bootstrap replicates with in-replicate native-only re-ranking",
            "candidate_promotion_gates_to_freeze_before_scoring": {
                "flat_subvoxel_dz0p25_mixed_unrelated_false_support": "0% (strictly 0)",
                "pure_noise_common_volume_false_support": "0% (strictly 0)",
                "errors_per_acceptance_upper_target": "<= 0.03 (precision >= 97%)",
                "separated_dz2p50_correct_retention_min": ">= 0.80",
                "partial_overlap_correct_retention_min": ">= 0.60",
                "censored_and_straddle_contradictions": "0 (hard invariant)",
            },
            "governance_note": "If the only way to control shared-input false supports is abstaining on nearly all partial-overlap and real-CT cases, keep sheet attribution UNKNOWN rather than tuning thresholds on validation.",
        },
    }
