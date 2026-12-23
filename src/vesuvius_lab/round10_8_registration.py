"""Round 10.8 — Local Measurement Repairs & Full-Profile Common-Signal Diagnostics (`0.00 CU`).

Implements every local repair and depth-profile experiment from
`reports/round10_7_ada_review/ADA_ROUND10_7_REVIEW.md` strictly in new versioned code:
- Repair A (Section 3 "Fix first"): Frozen pre-depth observable landmark IDs, NO `M 2107` empty
  fallback, full original-denominator loss tracking across every stage (including early exits),
  strict inference/truth separation (zero `truth_err_map` inside inference), extrapolated flag,
  and independent `failure_flags`.
- Repair B (`M 2398, 2403, 2411`): Direct conflict-free partner sign evidence required for ALL
  target voters (`0` nearest-fill voters), many-to-one conflict detection, and component/fold-
  bounded filter-halo sign propagation with traced DoG halo weight fraction.
- Repair C (`M 3084, 3111, 2457, 1677`): Single declared 3D trilinear ray sampling operator
  including depth zero (`delta = 0.0`) with strict full-stencil observation (`>= 1 - 1e-10`) so
  zero-step diff is EXACTLY `0.0` on BOTH `A` and `B`.
- Repair D (`M 2017, 2095, 2138, 2178, 2218, 2249`): Common physical coordinates `(uv_origin_phys,
  uv_scale_phys)` across `dog` and `raw`, single winner functional `max(t_dog, t_raw - 0.02)`,
  actual 4x4 block-bootstrap channel selection + weighted Gauss-Newton refit, and NO forced
  point-in-CI clamping.
- Repair E (`M 1009, 1122, 1147, 2686`): Unified physical-frame 3D operator null (`N_null = 99`)
  supporting combined multi-station linear footprints (including negative de-mixing weights),
  separate `dog` & `raw` masks and `n_eff`, exact precomputed `estimate_effective_dof`, and
  separate `99`-draw phase-marginal gate.
- Blocker #1 (Section 2 & 5.2): Shadow-mode `exp108_m3_profile_shadow` adding cumulative outward
  ray termination, exact stencil-calibrated odd/even profile diagnostics (blocking `copied_mean`,
  `copy_A`, `copy_B` on 6-slice & 12-slice volumes), profile-likelihood admissible mixing set
  `W_adm`, and single-side outer-ray asymptotic bleed-cancellation (`0` central voxels, `0`
  cross-side voxels), combined as `"M3 with M2 veto"` (`exp108_m3_with_m2_veto`).
- Repair F (`M 1401, 1582, 3004, 3508, 3606, R 504`): Explicit `"UNAVAILABLE"` verdict for
  disabled arms (never `"ABSTAIN"`), explicit `phase_gate_n_draws` / `op_null_n_draws` labels,
  saved separate `full`/`excl_a`/`excl_b` CIs, and exact `M3` `mask_only` intervention.
- Repair G (Section 4 Row 6 & Section 5.1–5.5): Symmetric clipping triplets, unconfounded
  4-parent panel with exact same-scene reversal, independent-proposal near-boundary pairs,
  diagnostic-only truth ladder, fail-closed missing-condition stop gate, and paper-only
  384-observation screen leaving reserved validation root `1070000` strictly unspent.

Strict guardrails:
- ZERO edits to any historical file (`round10_1_*`..`round10_7_*`, `external/villa/`, `Return/`).
- ZERO cloud CU (`0.00 CU` local CPU only).
"""

from __future__ import annotations

from collections import Counter
import csv
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import fft as sfft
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
    _compose_projected_trilinear_footprint,
    _evaluate_buffered_zncc_surface_harmonized,
    _extract_quad_peak_with_edge_audit,
    _fast_bilinear_sample_single,
    _fast_constrained_affine_fit,
    _peak_rss_mb,
    _surface_trilinear_ids_and_weights,
    compute_exact_signed_operator_noise_rho,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_6_registration import (
    EXP_NS_TOY_COUNTEREXAMPLE,
    FROZEN_ROUND10_6_CONFIG,
    _build_surface_from_z_profile,
    _compute_observable_truth_for_proposal,
    _drop_shared_reserve_voxels,
    _evaluate_core_arms_v106_on_surface,
    compute_3d_shared_footprint_operator_null,
    evaluate_surface_with_fixed_filtered_fields,
    fit_surrounding_proposal_bidirectional_v3,
    loewner_psd_upper_envelope,
    materialize_continuous_parent_source,
    materialize_immutable_3d_scene,
    observe_immutable_scene,
    rank_within_native_supports_only,
    realize_scene_from_continuous_parent,
    recompute_truth_and_retrace_after_override,
    spawn_role_rngs as spawn_role_rngs_10_6,
)
from vesuvius_lab.round10_7_registration import (
    EXP_NS_10_7_CONTINUOUS_PARENTS,
    FROZEN_ROUND10_7_CONFIG,
    _describe_dropout_spatial_structure,
    _generate_correlated_3d_noise,
    _local_window_corr_2d,
    _local_window_stats_2d,
    _make_dense_volume_sampler,
    _make_sparse_realct_volume_sampler,
    _precompute_vectorized_shifts,
    _vectorized_lag_zncc_grid,
    adapt_weaver_pair_with_real_3d_geometry_v107,
    compute_case_artifact_hashes,
    compute_mc_tail_and_uncertainty,
    compute_observed_physical_surface_frame,
    compute_per_pixel_physical_normals,
    draw_spatially_structured_unique_shams,
    evaluate_m3_outward_depth_shadow,
    hash_array_sha256,
    hash_bytes_sha256,
    reconcile_coscientist_10_6_return_csvs,
    sanitize_json_strict,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

DEPTH_COMMISSION_DIR = REPO_ROOT / "scratch/ada_depth_profile_commission"
DEPTH_FIXTURES_PATH = DEPTH_COMMISSION_DIR / "DEPTH_PROFILE_FIXTURES.txt"
ADA_10_7_AUDIT_MANIFEST_JSON = REPO_ROOT / "reports/round10_7_ada_review/audit_manifest.json"
ADA_10_7_DEPTH_MANIFEST_JSON = REPO_ROOT / "reports/round10_7_depth_attachment/manifest.json"

# Strictly disjoint Round 10.8 development SeedSequence namespace (1070000 MUST STAY UNUSED!)
EXPERIMENT_NAMESPACE_ROOT_10_8 = 1068000
EXP_NS_10_8_CLIPPING_AND_REG = 10681
EXP_NS_10_8_SIGNAL_CHALLENGE = 10682
EXP_NS_10_8_NEAR_BOUNDARY = 10683
EXP_NS_10_8_CONTINUOUS_PARENTS = 10684
EXP_NS_10_8_REALCT_SHADOW = 10685
EXP_NS_10_8_TIMING_PROFILE = 10686
EXP_NS_10_8_TRUTH_LADDER = 10687
EXP_NS_10_8_UNIT_TESTS = 10689

RESERVED_UNSPENT_VALIDATION_ROOT = 1070000

FROZEN_N_NULL_10_8 = 99
RAW_CHANNEL_TIE_MARGIN_10_8 = 0.02
OBS_FULL_STENCIL_THR_10_8 = 1.0 - 1e-10
PROFILE_W_GRID_10_8: Tuple[float, ...] = (0.20, 0.30, 0.42, 0.55, 0.75, 1.00, 1.35, 1.80, 2.40, 3.20, 4.50, 6.00)

FROZEN_ROUND10_8_CONFIG: dict[str, Any] = {
    **FROZEN_ROUND10_7_CONFIG,
    "n_null_unified": FROZEN_N_NULL_10_8,
    "op_null_n_surrogates": FROZEN_N_NULL_10_8,
    "n_phase_surrogates": FROZEN_N_NULL_10_8,
    "phase_gate_n_draws_10_8": FROZEN_N_NULL_10_8,
    "raw_channel_tie_margin": RAW_CHANNEL_TIE_MARGIN_10_8,
    "obs_full_stencil_thr": OBS_FULL_STENCIL_THR_10_8,
    "ci_block_boot_draws_10_8": 48,
    "halo_min_normal_dot": 0.70,
    # Cumulative outward-profile & single-side asymptotic de-mixing settings (NO learned width cutoff!)
    "m3_max_extra_outer_stations": 3,  # stations m = 2, 3, 4 spaced at 1.0 vx beyond station 1
    "m3_outer_station_step_vx": 1.0,
    "m3_min_station_survival_frac": 0.50,
    "m3_profile_smooth_sigma_px": 1.35,
    "m3_profile_odd_sig_z_thr": 2.40,
    "m3_profile_odd_collapse_ratio": 0.82,
    "m3_profile_even_persist_z_thr": 3.00,
    "m3_profile_gof_ratio_max": 2.50,
    "m3_profile_adm_rss_z_mult": 2.50,
    "m3_single_outer_min_odd_even_ratio": 0.35,
    "m3_demix_min_snr": 1.35,
    "m3_demix_max_vif_for_identifiable": 12.0,
}

ROUND10_8_ARMS_ORDER: Tuple[str, ...] = (
    "exp106_a4_affine",
    "exp106_a3_a4_conjunction",
    "exp106_a4_operator_null",
    "exp107_m3_legacy_comparator",
    "exp108_a4_excl_both",
    "exp108_a4_unified_op_null",
    "exp108_m2_cond_null",
    "exp108_m3_profile_shadow",
    "exp108_m3_with_m2_veto",
    "m4_always_abstain",
)


# =============================================================================
# 1. SEED DISCIPLINE, FULL-STENCIL UNIFIED RAY SAMPLERS & DEPTH-ZERO ADAPTERS
# =============================================================================


def spawn_role_rngs_10_8(
    experiment_ns: int,
    source_id: int,
    cell_id: int = 0,
    *,
    root_ns: int = EXPERIMENT_NAMESPACE_ROOT_10_8,
) -> dict[str, Any]:
    """Spawn role-split SeedSequence streams strictly disjoint from reserved root `1070000`."""
    if int(root_ns) == RESERVED_UNSPENT_VALIDATION_ROOT or int(experiment_ns) == RESERVED_UNSPENT_VALIDATION_ROOT:
        raise AssertionError("GOVERNANCE VIOLATION: reserved validation SeedSequence root 1070000 MUST remain untouched!")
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


def make_unified_dense_ray_sampler(
    vol_a: np.ndarray,
    vol_b: Optional[np.ndarray] = None,
    *,
    obs_vol: Optional[np.ndarray] = None,
    pitch_um: float = 8.640,
    obs_full_thr: float = OBS_FULL_STENCIL_THR_10_8,
) -> dict[str, Any]:
    """Single declared 3D trilinear ray sampler with FULL-STENCIL observation (`>= 1 - 1e-10`).

    Matches `DEPTH_PROFILE_FIXTURES.txt` line 198 to the pixel (zero partial-missing interpolation!).
    """
    va = np.asarray(vol_a, dtype=np.float64)
    vb = va if vol_b is None else np.asarray(vol_b, dtype=np.float64)
    nz, ny, nx = va.shape
    ob = None if obs_vol is None else np.asarray(obs_vol, dtype=np.float64)
    thr = float(obs_full_thr)

    def _sample(side: str, pos_xyz_um: np.ndarray, base_valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vol = va if side == "A" else vb
        pos_zyx = np.asarray(pos_xyz_um, dtype=np.float64)[..., ::-1] / float(pitch_um)
        m = np.asarray(base_valid, dtype=bool) & np.all(np.isfinite(pos_zyx), axis=-1)
        pz, py, px = pos_zyx[..., 0], pos_zyx[..., 1], pos_zyx[..., 2]
        in_b = (
            m
            & (pz >= -1e-12) & (pz <= nz - 1.0 + 1e-12)
            & (py >= -1e-12) & (py <= ny - 1.0 + 1e-12)
            & (px >= -1e-12) & (px <= nx - 1.0 + 1e-12)
        )
        pos_clamped = np.where(in_b[..., None], pos_zyx, 0.0)
        pos_clamped[..., 0] = np.clip(pos_clamped[..., 0], 0.0, max(nz - 1.0, 0.0))
        pos_clamped[..., 1] = np.clip(pos_clamped[..., 1], 0.0, max(ny - 1.0, 0.0))
        pos_clamped[..., 2] = np.clip(pos_clamped[..., 2], 0.0, max(nx - 1.0, 0.0))
        ids, wts = _surface_trilinear_ids_and_weights(pos_clamped, in_b, (nz, ny, nx))
        h, w = in_b.shape
        vals = np.full((h, w), np.nan, dtype=np.float64)
        obs_ok = in_b.copy()
        if np.any(in_b):
            uz, uy = np.where(in_b)
            z_q, y_q, x_q = pos_clamped[uz, uy, 0], pos_clamped[uz, uy, 1], pos_clamped[uz, uy, 2]
            if ob is not None:
                ok_v = ndi.map_coordinates(ob, [z_q, y_q, x_q], order=1, mode="constant", cval=0.0) >= thr
                obs_ok[uz, uy] = ok_v
            # Also enforce finiteness of all active trilinear corners (handles NaN-masked volumes identically!)
            v_fin_mask = np.isfinite(vol).astype(np.float64)
            ok_fin_w = ndi.map_coordinates(v_fin_mask, [z_q, y_q, x_q], order=1, mode="constant", cval=0.0) >= thr
            vol_safe = np.where(np.isfinite(vol), vol, 0.0)
            v_q = ndi.map_coordinates(vol_safe, [z_q, y_q, x_q], order=1, mode="constant", cval=0.0)
            ok_fin = obs_ok[uz, uy] & ok_fin_w & np.isfinite(v_q)
            obs_ok[uz, uy] = ok_fin
            vals[uz[ok_fin], uy[ok_fin]] = v_q[ok_fin]
        ids = np.where(obs_ok[..., None], ids, -1)
        wts = np.where(obs_ok[..., None], wts, 0.0)
        return vals, obs_ok, ids, wts

    return {
        "kind": "dense_numpy",
        "obs_full_thr": thr,
        "vol_shape_zyx": (nz, ny, nx),
        "pitch_um": float(pitch_um),
        "vol_a": va,
        "vol_b": vb,
        "obs_vol": ob,
        "tissue_tau": None,
        "sample_fn": _sample,
    }


def make_unified_sparse_realct_ray_sampler(
    ct_vol: Any,
    obs_vol: Any,
    *,
    origin_local_zyx: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    pitch_um: float,
    tissue_tau: float,
    obs_full_thr: float = OBS_FULL_STENCIL_THR_10_8,
) -> dict[str, Any]:
    """Single declared 3D trilinear ray sampler over real-CT `SparseRibbonVolume` shards (`>= 1 - 1e-10`)."""
    org_i = np.floor(np.asarray(origin_local_zyx, dtype=np.float64)).astype(np.int64).astype(np.float64)
    nz, ny, nx = (int(vol_shape_zyx[0]), int(vol_shape_zyx[1]), int(vol_shape_zyx[2]))
    thr = float(obs_full_thr)

    def _sample(side: str, pos_xyz_um: np.ndarray, base_valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos_zyx_loc = np.asarray(pos_xyz_um, dtype=np.float64)[..., ::-1] / float(pitch_um)
        m = np.asarray(base_valid, dtype=bool) & np.all(np.isfinite(pos_zyx_loc), axis=-1)
        pz, py, px = pos_zyx_loc[..., 0], pos_zyx_loc[..., 1], pos_zyx_loc[..., 2]
        in_b = (
            m
            & (pz >= -1e-12) & (pz <= nz - 1.0 - 1e-9)
            & (py >= -1e-12) & (py <= ny - 1.0 - 1e-9)
            & (px >= -1e-12) & (px <= nx - 1.0 - 1e-9)
        )
        pos_clamped = np.where(in_b[..., None], pos_zyx_loc, 0.0)
        pos_clamped[..., 0] = np.clip(pos_clamped[..., 0], 0.0, max(nz - 1.0 - 1e-9, 0.0))
        pos_clamped[..., 1] = np.clip(pos_clamped[..., 1], 0.0, max(ny - 1.0 - 1e-9, 0.0))
        pos_clamped[..., 2] = np.clip(pos_clamped[..., 2], 0.0, max(nx - 1.0 - 1e-9, 0.0))
        ids, wts = _surface_trilinear_ids_and_weights(pos_clamped, in_b, (nz, ny, nx))
        h, w = in_b.shape
        vals = np.full((h, w), np.nan, dtype=np.float64)
        obs_ok = np.zeros((h, w), dtype=bool)
        if np.any(in_b):
            uz, uy = np.where(in_b)
            q_glob = pos_clamped[uz, uy] + org_i[None, :]
            ob_k = obs_vol.sample_points_trilinear(q_glob, fill_value=0.0) >= thr
            ct_k = ct_vol.sample_points_trilinear(q_glob, fill_value=np.nan).astype(np.float64)
            ok_fin = ob_k & np.isfinite(ct_k)
            obs_ok[uz[ok_fin], uy[ok_fin]] = True
            vals[uz[ok_fin], uy[ok_fin]] = ct_k[ok_fin]
        ids = np.where(obs_ok[..., None], ids, -1)
        wts = np.where(obs_ok[..., None], wts, 0.0)
        return vals, obs_ok, ids, wts

    return {
        "kind": "sparse_realct",
        "obs_full_thr": thr,
        "vol_shape_zyx": (nz, ny, nx),
        "origin_local_zyx": org_i,
        "pitch_um": float(pitch_um),
        "ct_vol": ct_vol,
        "obs_vol": obs_vol,
        "tissue_tau": float(tissue_tau),
        "sample_fn": _sample,
    }


def reobserve_surfaces_with_unified_ray_d0(
    vol_sampler: Mapping[str, Any],
    surface_src: Any,
    surface_dst: Any,
) -> Tuple[Any, Any, dict[str, Any]]:
    """Re-sample BOTH `surface_src` and `surface_dst` at `delta = 0.0` via `vol_sampler['sample_fn']`.

    Guarantees EXACT `0.0` zero-step diff on BOTH `A` and `B`!
    """
    cv = load_coscientist_verifier_readonly()
    vol_shape = vol_sampler["vol_shape_zyx"]
    sample_fn = vol_sampler["sample_fn"]

    def _re(side: str, s: Any) -> Tuple[Any, dict[str, Any]]:
        vals, ok, ids, wts = sample_fn(side, s.positions_um, s.valid_mask)
        fp = cv.TrilinearFootprint(voxel_ids=ids, weights=wts, volume_shape=vol_shape)
        s_new = dataclasses.replace(
            s,
            valid_mask=ok,
            footprint=fp,
            intensities=np.where(ok, vals, 0.0),
        )
        # Hard self-consistency check at zero step!
        v_chk, ok_chk, _, _ = sample_fn(side, s_new.positions_um, s_new.valid_mask)
        assert np.array_equal(ok_chk, s_new.valid_mask), f"Zero-step mask mismatch on side {side}"
        max_d = float(np.max(np.abs(v_chk[ok_chk] - s_new.intensities[ok_chk]))) if np.any(ok_chk) else 0.0
        n_gt1 = int(np.count_nonzero(np.abs(v_chk[ok_chk] - s_new.intensities[ok_chk]) > 1.0)) if np.any(ok_chk) else 0
        assert max_d == 0.0 and n_gt1 == 0, f"Zero-step intensity mismatch on side {side}: max_d={max_d}"
        return s_new, {"n": int(np.count_nonzero(ok_chk)), "max_abs_diff": max_d, "n_above_1": n_gt1}

    s_a, aud_a = _re("A", surface_src)
    s_b, aud_b = _re("B", surface_dst)
    return s_a, s_b, {"A_zero_step": aud_a, "B_zero_step": aud_b}


def adapt_weaver_pair_unified_ray_d0_v108(
    surf_a: op10a.TrackSurface,
    surf_b: op10a.TrackSurface,
    proj_ab: Mapping[str, Any],
    res_a_mask: np.ndarray,
    mba_res_mask: np.ndarray,
    comp_mask_a: np.ndarray,
    s_ab_uv_px: Sequence[float],
    vol_sampler: Mapping[str, Any],
) -> dict[str, Any]:
    """Repair C (`M 3084, 3111, 2457, 1677`): real-CT adapter using ONE declared 3D ray sampler
    at depth zero (`delta = 0.0`) AND outward depths (`delta > 0.0`) on BOTH `A` and `B`!

    Eliminates the `53,105 / 152,812` >1-CT-unit mismatch where central `B` previously took
    bilinear-of-trilinear values while outer `B` sampled CT directly at interpolated 3D positions.
    """
    cv = load_coscientist_verifier_readonly()
    pitch = float(surf_a.pitch_um)
    vol_shape = vol_sampler["vol_shape_zyx"]
    sample_fn = vol_sampler["sample_fn"]
    ha, wa = surf_a.valid_surface_2d.shape
    ga = op10a.compute_two_tangent_geometry(surf_a)
    gb = op10a.compute_two_tangent_geometry(surf_b)

    cols_um = np.arange(wa, dtype=np.float64) * pitch
    rows_um = np.arange(ha, dtype=np.float64) * pitch
    U_col, V_row = np.meshgrid(cols_um, rows_um, indexing="xy")
    uv_coords = np.stack([U_col, V_row], axis=-1)

    pos_a_xyz = np.asarray(ga["mid_pos_zyx"], dtype=np.float64)[..., ::-1] * pitch
    nrm_a_xyz = np.asarray(ga["unit_normal_zyx"], dtype=np.float64)[..., ::-1]

    ub = np.asarray(proj_ab["ub0_map"], dtype=np.float64)
    vb = np.asarray(proj_ab["vb0_map"], dtype=np.float64)
    hb, wb = surf_b.valid_surface_2d.shape
    ok_b_map = np.asarray(mba_res_mask, dtype=bool) & proj_ab["proj_valid_mask"] & np.isfinite(ub) & np.isfinite(vb)
    pos_b_nat_xyz = np.asarray(gb["mid_pos_zyx"], dtype=np.float64)[..., ::-1] * pitch
    nrm_b_nat_xyz = np.asarray(gb["unit_normal_zyx"], dtype=np.float64)[..., ::-1]
    pos_ba_xyz = np.full((ha, wa, 3), np.nan, dtype=np.float64)
    nrm_ba_xyz = np.zeros((ha, wa, 3), dtype=np.float64)
    if np.any(ok_b_map):
        au, av = np.where(ok_b_map)
        rr_q = np.clip(ub[au, av], 0.0, hb - 1.0)
        cc_q = np.clip(vb[au, av], 0.0, wb - 1.0)
        for ax_i in range(3):
            p_ch = np.where(np.isfinite(pos_b_nat_xyz[..., ax_i]), pos_b_nat_xyz[..., ax_i], 0.0)
            n_ch = np.where(np.isfinite(nrm_b_nat_xyz[..., ax_i]), nrm_b_nat_xyz[..., ax_i], 0.0)
            pos_ba_xyz[au, av, ax_i] = ndi.map_coordinates(p_ch, [rr_q, cc_q], order=1, mode="nearest")
            nrm_ba_xyz[au, av, ax_i] = ndi.map_coordinates(n_ch, [rr_q, cc_q], order=1, mode="nearest")
        nl = np.linalg.norm(nrm_ba_xyz[au, av], axis=-1, keepdims=True)
        nrm_ba_xyz[au, av] = np.where(nl > 1e-6, nrm_ba_xyz[au, av] / np.maximum(nl, 1e-12), 0.0)

    cand_a = np.asarray(res_a_mask, dtype=bool) & np.all(np.isfinite(pos_a_xyz), axis=-1)
    cand_b = ok_b_map & np.all(np.isfinite(pos_ba_xyz), axis=-1)

    # BOTH A and B sampled at delta = 0.0 through the EXACT same 3D ray sampler!
    vals_a, ok_a, ids_a, wts_a = sample_fn("A", pos_a_xyz, cand_a)
    vals_b, ok_b, ids_b, wts_b = sample_fn("B", pos_ba_xyz, cand_b)

    # Assert exact zero-step identity on BOTH sides!
    chk_a, ok_ca, _, _ = sample_fn("A", pos_a_xyz, ok_a)
    chk_b, ok_cb, _, _ = sample_fn("B", pos_ba_xyz, ok_b)
    max_da = float(np.max(np.abs(chk_a[ok_ca] - vals_a[ok_ca]))) if np.any(ok_ca) else 0.0
    max_db = float(np.max(np.abs(chk_b[ok_cb] - vals_b[ok_cb]))) if np.any(ok_cb) else 0.0
    n_gt1_a = int(np.count_nonzero(np.abs(chk_a[ok_ca] - vals_a[ok_ca]) > 1.0)) if np.any(ok_ca) else 0
    n_gt1_b = int(np.count_nonzero(np.abs(chk_b[ok_cb] - vals_b[ok_cb]) > 1.0)) if np.any(ok_cb) else 0
    assert max_da == 0.0 and max_db == 0.0 and n_gt1_a == 0 and n_gt1_b == 0, (
        f"Unified d=0 real-CT zero-step violated: A={max_da} ({n_gt1_a}), B={max_db} ({n_gt1_b})"
    )

    tu_a = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (ha, wa, 3)).copy()
    tv_a = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (ha, wa, 3)).copy()
    fp_a = cv.TrilinearFootprint(voxel_ids=ids_a, weights=wts_a, volume_shape=vol_shape)
    fp_ba = cv.TrilinearFootprint(voxel_ids=ids_b, weights=wts_b, volume_shape=vol_shape)

    s_src = cv.SampledSurface(
        name="weaver_a_unified_d0_v108",
        pitch_um=pitch,
        sample_pitch_um=pitch,
        origin_uv_um=(0.0, 0.0),
        positions_um=pos_a_xyz,
        tangents_u=tu_a,
        tangents_v=tv_a,
        normals=nrm_a_xyz,
        valid_mask=ok_a,
        footprint=fp_a,
        intensities=np.where(ok_a, vals_a, 0.0),
        uv_coords_um=uv_coords,
    )
    s_dst = cv.SampledSurface(
        name="weaver_ba_unified_d0_v108",
        pitch_um=pitch,
        sample_pitch_um=pitch,
        origin_uv_um=(0.0, 0.0),
        positions_um=pos_ba_xyz,
        tangents_u=tu_a,
        tangents_v=tv_a,
        normals=nrm_ba_xyz,
        valid_mask=ok_b,
        footprint=fp_ba,
        intensities=np.where(ok_b, vals_b, 0.0),
        uv_coords_um=uv_coords,
    )
    su_px, sv_px = float(s_ab_uv_px[0]), float(s_ab_uv_px[1])
    prop = cv.ProposalFit(
        direction="A_to_B",
        affine_A=np.eye(2, dtype=np.float64),
        trans_um=np.array([sv_px * pitch, su_px * pitch], dtype=np.float64),
        surrounding_zncc=0.5,
        fb_cycle_error_um=0.0,
        n_surr_octants_valid=8,
        v_fit_ids=np.empty(0, dtype=np.int64),
    )
    return {
        "surface_src": s_src,
        "surface_dst": s_dst,
        "target_mask": np.asarray(comp_mask_a, dtype=bool),
        "proposal": prop,
        "zero_step_audit": {
            "A_zero_step": {"n": int(np.count_nonzero(ok_ca)), "max_abs_diff": max_da, "n_above_1": n_gt1_a},
            "B_zero_step": {"n": int(np.count_nonzero(ok_cb)), "max_abs_diff": max_db, "n_above_1": n_gt1_b},
        },
    }


# =============================================================================
# 2. REPAIR A & B: FROZEN PRE-DEPTH LANDMARKS & DIRECT/HALO OUTWARD SIGNS
# =============================================================================


def freeze_original_observable_landmarks(
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
) -> dict[str, Any]:
    """Freeze stable pre-depth observable landmark IDs & common physical coordinate frame.

    Uses ONLY pre-depth central surface validity and the fixed proposal (NO depth masks, NO truth!).
    Never redefines an empty target from a post-pruning mask (deletes `M 2107` fallback!).
    """
    tm = np.asarray(target_mask, dtype=bool)
    n_target_raw = int(np.count_nonzero(tm))
    src_ok = tm & surface_src_d0.valid_mask
    elig = np.zeros_like(tm, dtype=bool)
    if np.any(src_ok):
        sy, sx = np.where(src_ok)
        q_uv = proposal.predict_partner_uv(surface_src_d0.uv_coords_um[sy, sx])
        rr, cc = surface_dst_d0.uv_to_rc(q_uv)
        hd, wd = surface_dst_d0.valid_mask.shape
        in_b = (
            np.isfinite(rr) & np.isfinite(cc)
            & (rr >= 0.0) & (rr <= hd - 1.0 - 1e-12)
            & (cc >= 0.0) & (cc <= wd - 1.0 - 1e-12)
        )
        if np.any(in_b):
            r_in = np.where(in_b, rr, 0.0)
            c_in = np.where(in_b, cc, 0.0)
            r0 = np.floor(np.clip(r_in, 0.0, max(hd - 2.0, 0.0))).astype(np.int64)
            c0 = np.floor(np.clip(c_in, 0.0, max(wd - 2.0, 0.0))).astype(np.int64)
            fr = np.clip(r_in - r0, 0.0, 1.0)
            fc = np.clip(c_in - c0, 0.0, 1.0)
            vd = surface_dst_d0.valid_mask
            w00 = ((1.0 - fr) * (1.0 - fc)) > 1e-12
            w01 = ((1.0 - fr) * fc) > 1e-12
            w10 = (fr * (1.0 - fc)) > 1e-12
            w11 = (fr * fc) > 1e-12
            dst_ok = (
                in_b
                & ((~w00) | vd[r0, c0])
                & ((~w01) | vd[r0, np.minimum(c0 + 1, wd - 1)])
                & ((~w10) | vd[np.minimum(r0 + 1, hd - 1), c0])
                & ((~w11) | vd[np.minimum(r0 + 1, hd - 1), np.minimum(c0 + 1, wd - 1)])
            )
            elig[sy[dst_ok], sx[dst_ok]] = True

    orig_ids = np.flatnonzero(elig).astype(np.int64)
    n_orig = int(orig_ids.size)
    if n_orig > 0:
        uv_orig = surface_src_d0.uv_coords_um[elig]
        uv_origin = np.mean(uv_orig, axis=0)
        uv_scale = max(float(np.std(uv_orig - uv_origin)), 20.0)
    else:
        uv_origin = np.zeros(2, dtype=np.float64)
        uv_scale = 20.0

    return {
        "n_target_raw": n_target_raw,
        "orig_eligible_mask_2d": elig,
        "orig_landmark_ids": orig_ids,
        "n_original_eligible": n_orig,
        "uv_origin_phys": uv_origin,
        "uv_scale_phys": float(uv_scale),
        "orig_landmarks_sha256": hash_array_sha256(elig.astype(np.uint8)),
    }


def compute_direct_and_halo_outward_signs(
    surface_src: Any,
    surface_dst: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    proposal: Any,
    *,
    pitch_um: float,
) -> dict[str, Any]:
    """Repair B (`M 2398, 2403, 2411`): strictly separate DIRECT partner sign evidence from
    component- and fold-bounded DoG filter-halo sign propagation, with many-to-one conflict detection.
    """
    cfg = FROZEN_ROUND10_8_CONFIG
    ns = compute_per_pixel_physical_normals(
        surface_src.positions_um, fmask_src, float(surface_src.sample_pitch_um),
        fallback_normals_xyz=getattr(surface_src, "normals", None),
    )
    nd = compute_per_pixel_physical_normals(
        surface_dst.positions_um, fmask_dst, float(surface_dst.sample_pitch_um),
        fallback_normals_xyz=getattr(surface_dst, "normals", None),
    )
    ms_clean = np.asarray(fmask_src, dtype=bool) & ns["fold_clean_mask"]
    md_clean = np.asarray(fmask_dst, dtype=bool) & nd["fold_clean_mask"]
    hs, ws = ms_clean.shape
    hd, wd = md_clean.shape

    direct_src = np.zeros((hs, ws), dtype=bool)
    direct_dst = np.zeros((hd, wd), dtype=bool)
    n_out_s = np.zeros((hs, ws, 3), dtype=np.float64)
    n_out_d = np.zeros((hd, wd, 3), dtype=np.float64)
    sep_s_vx = np.full((hs, ws), np.nan, dtype=np.float64)
    sep_d_vx = np.full((hd, wd), np.nan, dtype=np.float64)

    us, vs = np.where(ms_clean)
    n_conflicts_dst = 0
    n_conflicts_src = 0
    if us.size > 0:
        q_uv_d = proposal.predict_partner_uv(surface_src.uv_coords_um[us, vs])
        rr_d, cc_d = surface_dst.uv_to_rc(q_uv_d)
        in_d = np.isfinite(rr_d) & np.isfinite(cc_d) & (rr_d >= 0.0) & (rr_d <= hd - 1.0) & (cc_d >= 0.0) & (cc_d <= wd - 1.0)
        if np.any(in_d):
            ri_d = np.rint(np.where(in_d, rr_d, 0.0)).astype(np.int64)
            ci_d = np.rint(np.where(in_d, cc_d, 0.0)).astype(np.int64)
            pair_ok = in_d & md_clean[ri_d, ci_d]
            if np.any(pair_ok):
                u_p, v_p = us[pair_ok], vs[pair_ok]
                rd_p, cd_p = ri_d[pair_ok], ci_d[pair_ok]
                dx_ab = surface_dst.positions_um[rd_p, cd_p] - surface_src.positions_um[u_p, v_p]
                ns_p = ns["normals_xyz"][u_p, v_p]
                nd_p = nd["normals_xyz"][rd_p, cd_p]
                s_a = np.sum(dx_ab * ns_p, axis=-1)
                s_b = np.sum((-dx_ab) * nd_p, axis=-1)
                coinc_thr = float(cfg["m3_min_normal_coincidence_pitch_frac"]) * float(pitch_um)
                non_coinc = (np.abs(s_a) >= coinc_thr) & (np.abs(s_b) >= coinc_thr)
                n_out_a_p = np.where(s_a[:, None] >= 0.0, -ns_p, ns_p)
                n_out_b_p = np.where(s_b[:, None] >= 0.0, -nd_p, nd_p)
                opposing = non_coinc & (np.sum(n_out_a_p * n_out_b_p, axis=-1) <= float(cfg["m3_max_outward_normal_dot"]))

                if np.any(opposing):
                    uo, vo = u_p[opposing], v_p[opposing]
                    rdo, cdo = rd_p[opposing], cd_p[opposing]
                    na_o, nb_o = n_out_a_p[opposing], n_out_b_p[opposing]
                    sep_o = 0.5 * (np.abs(s_a[opposing]) + np.abs(s_b[opposing])) / float(pitch_um)
                    # Many-to-one sign-conflict detection on destination pixels!
                    vote_pos = np.zeros((hd, wd), dtype=np.int32)
                    vote_neg = np.zeros((hd, wd), dtype=np.int32)
                    dots_b = np.sum(nb_o * nd["normals_xyz"][rdo, cdo], axis=-1)
                    pos_f = dots_b >= 0.0
                    np.add.at(vote_pos, (rdo[pos_f], cdo[pos_f]), 1)
                    np.add.at(vote_neg, (rdo[~pos_f], cdo[~pos_f]), 1)
                    conflict_dst = (vote_pos > 0) & (vote_neg > 0)
                    n_conflicts_dst = int(np.count_nonzero(conflict_dst))
                    clean_pair = ~conflict_dst[rdo, cdo]
                    n_conflicts_src = int(np.count_nonzero(~clean_pair))

                    if np.any(clean_pair):
                        uc, vc = uo[clean_pair], vo[clean_pair]
                        rdc, cdc = rdo[clean_pair], cdo[clean_pair]
                        direct_src[uc, vc] = True
                        n_out_s[uc, vc] = na_o[clean_pair]
                        sep_s_vx[uc, vc] = sep_o[clean_pair]
                        direct_dst[rdc, cdc] = True
                        n_out_d[rdc, cdc] = nb_o[clean_pair]
                        sep_d_vx[rdc, cdc] = sep_o[clean_pair]

    # Component- and fold-bounded halo propagation (STRICTLY for filter context, NEVER target votes!)
    min_dot = float(cfg["halo_min_normal_dot"])
    struct8 = np.ones((3, 3), dtype=bool)

    def _propagate_bounded_halo(
        clean_mask: np.ndarray,
        direct_mask: np.ndarray,
        raw_normals: np.ndarray,
        n_out: np.ndarray,
        sep_vx: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        halo_only = np.zeros_like(direct_mask, dtype=bool)
        if (not np.any(direct_mask)) or (not np.any(clean_mask & (~direct_mask))):
            return halo_only, n_out, sep_vx
        lbl, n_cc = ndi.label(clean_mask, structure=struct8)
        n_out_h = n_out.copy()
        sep_h = sep_vx.copy()
        for cc_i in range(1, n_cc + 1):
            cc_m = lbl == cc_i
            seed_m = cc_m & direct_mask
            cand_m = cc_m & (~direct_mask)
            if (not np.any(seed_m)) or (not np.any(cand_m)):
                continue
            # Check internal seed consistency before propagating halo in this component
            s_vecs = n_out[seed_m]
            mean_s = np.mean(s_vecs, axis=0)
            if float(np.linalg.norm(mean_s)) < 0.35:
                continue  # Ambiguous folded component -> block ALL halo transfer!
            _, nn_idx = ndi.distance_transform_edt(~seed_m, return_indices=True)
            cy, cx = np.where(cand_m)
            ref_n = n_out[nn_idx[0][cy, cx], nn_idx[1][cy, cx]]
            cur_n = raw_normals[cy, cx]
            dots = np.sum(cur_n * ref_n, axis=-1)
            ok_h = np.abs(dots) >= min_dot
            if np.any(ok_h):
                hy, hx = cy[ok_h], cx[ok_h]
                d_ok = dots[ok_h]
                n_out_h[hy, hx] = np.where(d_ok[:, None] >= 0.0, cur_n[ok_h], -cur_n[ok_h])
                sep_h[hy, hx] = sep_vx[nn_idx[0][hy, hx], nn_idx[1][hy, hx]]
                halo_only[hy, hx] = True
        return halo_only, n_out_h, sep_h

    halo_src, n_out_s_all, sep_s_all = _propagate_bounded_halo(ms_clean, direct_src, ns["normals_xyz"], n_out_s, sep_s_vx)
    halo_dst, n_out_d_all, sep_d_all = _propagate_bounded_halo(md_clean, direct_dst, nd["normals_xyz"], n_out_d, sep_d_vx)

    return {
        "direct_sign_src": direct_src,
        "direct_sign_dst": direct_dst,
        "halo_only_src": halo_src,
        "halo_only_dst": halo_dst,
        "sign_ctx_src": direct_src | halo_src,
        "sign_ctx_dst": direct_dst | halo_dst,
        "n_out_src_xyz": n_out_s_all,
        "n_out_dst_xyz": n_out_d_all,
        "sep_norm_src_vx": sep_s_all,
        "sep_norm_dst_vx": sep_d_all,
        "n_many_to_one_conflicts_dst": n_conflicts_dst,
        "n_many_to_one_conflicts_src": n_conflicts_src,
        "n_direct_src": int(np.count_nonzero(direct_src)),
        "n_halo_only_src": int(np.count_nonzero(halo_src)),
        "n_direct_dst": int(np.count_nonzero(direct_dst)),
        "n_halo_only_dst": int(np.count_nonzero(halo_dst)),
        "src_normal_stats": ns,
        "dst_normal_stats": nd,
    }


def compute_halo_dog_weight_fraction(
    direct_src: np.ndarray,
    halo_only_src: np.ndarray,
    eval_voters_src: np.ndarray,
    sample_pitch_um: float,
) -> float:
    """Measure the fraction of DoG fine-scale kernel weight on target voters contributed by halo-only pixels."""
    if not np.any(eval_voters_src) or not np.any(halo_only_src):
        return 0.0
    sig_f = DOG_SIGMA_FINE_UM / float(sample_pitch_um)
    d_f = np.asarray(direct_src, dtype=np.float64)
    h_f = np.asarray(halo_only_src, dtype=np.float64)
    wd = ndi.gaussian_filter(d_f, sigma=sig_f, mode="constant", cval=0.0, truncate=DOG_TRUNCATE)
    wh = ndi.gaussian_filter(h_f, sigma=sig_f, mode="constant", cval=0.0, truncate=DOG_TRUNCATE)
    denom = wd[eval_voters_src] + wh[eval_voters_src]
    frac = np.where(denom > 1e-12, wh[eval_voters_src] / np.maximum(denom, 1e-12), 0.0)
    return round(float(np.mean(frac)), 6)


# =============================================================================
# 3. FAST EXACT EFFECTIVE-DOF & UNIFIED 3D OPERATOR NULL (REPAIR E)
# =============================================================================


def prepare_effective_dof_mask_cache(mask_2d: np.ndarray, max_lag_px: int = 10) -> dict[str, Any]:
    """Precompute tight bounding box & mask autocorrelation FFT ONCE for exact fast `n_eff`."""
    m_bool = np.asarray(mask_2d, dtype=bool)
    n = int(np.count_nonzero(m_bool))
    if n < 16:
        return {"trivial": True, "n": n}
    ys, xs = np.where(m_bool)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    m = m_bool[y0:y1, x0:x1]
    h, w = m.shape
    L = min(int(max_lag_px), max(2, min(h, w) // 2))
    ph = 1 << int(math.ceil(math.log2(h + L + 1)))
    pw = 1 << int(math.ceil(math.log2(w + L + 1)))
    FM = np.fft.rfft2(m.astype(np.float64), s=(ph, pw))
    ac_m = np.fft.irfft2(FM * np.conj(FM), s=(ph, pw))
    min_overlap = max(10.0, 0.15 * n)
    iy_l: list[int] = []
    ix_l: list[int] = []
    w_l: list[float] = []
    cnt_l: list[float] = []
    for dy in range(-L, L + 1):
        iy = dy % ph
        for dx in range(-L, L + 1):
            if dy == 0 and dx == 0:
                continue
            r_lag = math.hypot(dy, dx)
            if r_lag > L:
                continue
            ix = dx % pw
            cnt = float(ac_m[iy, ix])
            if cnt < min_overlap:
                continue
            iy_l.append(iy)
            ix_l.append(ix)
            cnt_l.append(cnt)
            w_l.append(max(0.0, 1.0 - r_lag / (L + 1.0)) * (cnt / n))
    return {
        "trivial": False,
        "n": n,
        "y0": y0,
        "y1": y1,
        "x0": x0,
        "x1": x1,
        "m": m,
        "ph": ph,
        "pw": pw,
        "iy": np.asarray(iy_l, dtype=np.int32),
        "ix": np.asarray(ix_l, dtype=np.int32),
        "cnt": np.asarray(cnt_l, dtype=np.float64),
        "w_fac": np.asarray(w_l, dtype=np.float64),
    }


def fast_estimate_effective_dof_precomputed(a_2d: np.ndarray, b_2d: np.ndarray, cache: Mapping[str, Any]) -> float:
    """Mathematically exact match (`< 1e-12`) to `cv.estimate_effective_dof` reusing mask FFT."""
    if cache["trivial"]:
        return float(max(1, int(cache["n"])))
    n = int(cache["n"])
    y0, y1, x0, x1 = cache["y0"], cache["y1"], cache["x0"], cache["x1"]
    m = cache["m"]
    a_sub = a_2d[y0:y1, x0:x1]
    b_sub = b_2d[y0:y1, x0:x1]
    a_m = float(np.sum(a_sub[m])) / n
    b_m = float(np.sum(b_sub[m])) / n
    a = np.where(m, a_sub - a_m, 0.0)
    b = np.where(m, b_sub - b_m, 0.0)
    va = float(np.sum(a * a))
    vb = float(np.sum(b * b))
    if va <= 1e-12 or vb <= 1e-12:
        return 1.0
    ph, pw = cache["ph"], cache["pw"]
    FA = sfft.rfft2(a, s=(ph, pw), workers=1)
    FB = sfft.rfft2(b, s=(ph, pw), workers=1)
    ac_a = sfft.irfft2(FA * np.conj(FA), s=(ph, pw), workers=1)
    ac_b = sfft.irfft2(FB * np.conj(FB), s=(ph, pw), workers=1)
    if cache["iy"].size == 0:
        return float(max(2.0, n))
    cnt = cache["cnt"]
    ra = np.clip(ac_a[cache["iy"], cache["ix"]] / (cnt * (va / n)), -1.0, 1.0)
    rb = np.clip(ac_b[cache["iy"], cache["ix"]] / (cnt * (vb / n)), -1.0, 1.0)
    vif = max(1.0, 1.0 + float(np.sum(cache["w_fac"] * ra * rb)))
    return float(max(2.0, n / vif))


def compute_unified_surface_chart_3d_operator_null_v108(
    cv: Any,
    src: Any,
    dst: Any,
    proposal: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    dog_surf: Mapping[str, Any],
    *,
    raw_surf: Optional[Mapping[str, Any]] = None,
    uv_origin_phys: Optional[np.ndarray] = None,
    uv_scale_phys: Optional[float] = None,
    surrogate_seed: int,
    n_surrogates: int = FROZEN_N_NULL_10_8,
    normal_psf_sigma_vx: float = float(FROZEN_ROUND10_8_CONFIG["op_null_axial_psf_sigma_vx"]),
    lateral_extra_sigma_vx: float = 0.0,
    run_dual_channel: bool = False,
) -> dict[str, Any]:
    """Repair E (`M 1009, 1122, 1147, 2686`): unified physical-frame 3D operator null!

    Key upgrades over Round 10.7:
    - Preserves negative linear voxel weights (`np.abs(wts) > 1e-12`) for multi-station de-mixing!
    - When `run_dual_channel=True` and `raw_surf` is valid, replays `dog` AND `raw` on their
      OWN separate masks, OWN separate `n_eff` caches, OWN precomputed lag shifts, in COMMON
      physical coordinates `(uv_origin_phys, uv_scale_phys)`, combining via the EXACT same
      `max(t_dog, t_raw - 0.02)` functional used in observed selection!
    """
    vol_shape = tuple(int(x) for x in src.footprint.volume_shape)
    _, ny, nx = vol_shape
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

    # Preserve BOTH positive and negative weights for linear de-mixing combinations!
    pos_a = (ia_sub >= 0) & (np.abs(wa_sub) > 1e-12)
    pos_b = (ib_sub >= 0) & (np.abs(wb_sub) > 1e-12)
    if (not np.any(pos_a)) or (not np.any(pos_b)):
        return {"valid": False, "reason": "EMPTY_FOOTPRINT", "n_surrogates": 0}

    all_v = np.concatenate([ia_sub[pos_a], ib_sub[pos_b]])
    u_vids = np.unique(all_v)
    n_act = int(u_vids.size)
    idx_a = np.searchsorted(u_vids, np.where(pos_a, ia_sub, u_vids[0])).astype(np.int32)
    idx_b = np.searchsorted(u_vids, np.where(pos_b, ib_sub, u_vids[0])).astype(np.int32)
    wa_clean = np.where(pos_a, wa_sub, 0.0)
    wb_clean = np.where(pos_b, wb_sub, 0.0)

    uz = (u_vids // (ny * nx)).astype(np.float64)
    urem = u_vids % (ny * nx)
    uy = (urem // nx).astype(np.float64)
    ux = (urem % nx).astype(np.float64)
    z_min, y_min, x_min = float(uz.min()), float(uy.min()), float(ux.min())
    rel_zyx = np.column_stack([uz - z_min, uy - y_min, ux - x_min])
    lex_ord = np.lexsort((rel_zyx[:, 2], rel_zyx[:, 1], rel_zyx[:, 0]))
    inv_lex = np.empty_like(lex_ord)
    inv_lex[lex_ord] = np.arange(n_act, dtype=lex_ord.dtype)
    rel_zyx = rel_zyx[lex_ord]
    idx_a = inv_lex[idx_a]
    idx_b = inv_lex[idx_b]

    frame = compute_observed_physical_surface_frame(src, dst, fmask_src, fmask_dst)
    n_hat, t1_hat, t2_hat = frame["n_hat_zyx"], frame["t1_hat_zyx"], frame["t2_hat_zyx"]
    nu_c = rel_zyx @ n_hat
    t1_c = rel_zyx @ t1_hat
    t2_c = rel_zyx @ t2_hat

    nu_min, nu_max = float(nu_c.min()), float(nu_c.max())
    t1_min, t1_max = float(t1_c.min()), float(t1_c.max())
    t2_min, t2_max = float(t2_c.min()), float(t2_c.max())
    nu_scale = max(1.0, max(nu_max - nu_min, 1.0) / 40.0)
    t1_scale = max(1.0, max(t1_max - t1_min, 1.0) / 320.0)
    t2_scale = max(1.0, max(t2_max - t2_min, 1.0) / 320.0)

    p_nu = (nu_c - nu_min) / nu_scale + 2.0
    p_t1 = (t1_c - t1_min) / t1_scale + 2.0
    p_t2 = (t2_c - t2_min) / t2_scale + 2.0
    n_nu = int(math.ceil(float(p_nu.max()))) + 3
    h_t = int(sfft.next_fast_len(int(math.ceil(float(p_t1.max()))) + 3))
    w_t = int(sfft.next_fast_len(int(math.ceil(float(p_t2.max()))) + 3))

    i_nu = np.floor(np.clip(p_nu, 0.0, n_nu - 2.0)).astype(np.int32)
    i_t1 = np.floor(np.clip(p_t1, 0.0, h_t - 2.0)).astype(np.int32)
    i_t2 = np.floor(np.clip(p_t2, 0.0, w_t - 2.0)).astype(np.int32)
    f_nu, f_t1, f_t2 = np.clip(p_nu - i_nu, 0.0, 1.0), np.clip(p_t1 - i_t1, 0.0, 1.0), np.clip(p_t2 - i_t2, 0.0, 1.0)
    chart_corners = [
        (i_nu + d0, i_t1 + d1, i_t2 + d2, w0 * w1 * w2)
        for d0, w0 in ((0, 1.0 - f_nu), (1, f_nu))
        for d1, w1 in ((0, 1.0 - f_t1), (1, f_t1))
        for d2, w2 in ((0, 1.0 - f_t2), (1, f_t2))
    ]

    src_in = np.where(fmask_src & np.isfinite(src.intensities), src.intensities, 0.0)
    mu_s = float(np.mean(src_in[fmask_src]))
    sd_s = max(float(np.std(src_in[fmask_src])), 1e-6)
    s_norm_2d = np.where(fmask_src, (src_in - mu_s) / sd_s, 0.0)
    tmpl = np.zeros((h_t, w_t), dtype=np.float64)
    ch = min(h_t, s_norm_2d.shape[0])
    cw = min(w_t, s_norm_2d.shape[1])
    y_s0, x_s0 = (s_norm_2d.shape[0] - ch) // 2, (s_norm_2d.shape[1] - cw) // 2
    y_t0, x_t0 = (h_t - ch) // 2, (w_t - cw) // 2
    tmpl[y_t0 : y_t0 + ch, x_t0 : x_t0 + cw] = s_norm_2d[y_s0 : y_s0 + ch, x_s0 : x_s0 + cw]
    amp_tan = np.abs(sfft.rfft2(tmpl, workers=1))
    amp_tan[0, 0] = 0.0
    if float(np.sum(amp_tan)) <= 1e-9:
        amp_tan = np.ones_like(amp_tan)

    min_j = int(FROZEN_ROUND10_8_CONFIG["min_joint_pixels"])
    max_iters_aff = int(FROZEN_ROUND10_8_CONFIG["exp_a4_affine_max_iters"])
    tie_margin = float(RAW_CHANNEL_TIE_MARGIN_10_8)

    def _prep_channel_pack(surf_d: Mapping[str, Any]) -> dict[str, Any]:
        ov0 = surf_d["ov_at_0_2d"]
        step_um = float(surf_d["step_um"])
        u0_o, v0_o = dst.origin_uv_um
        inv_sp = 1.0 / step_um
        hb_d, wb_d = surf_d["valid_dst"].shape
        oy0, ox0 = np.where(ov0)
        q0_uv = proposal.predict_partner_uv(src.uv_coords_um[oy0, ox0])
        r0_p = np.clip((q0_uv[:, 1] - v0_o) * inv_sp, 0.0, hb_d - 1.0001)
        c0_p = np.clip((q0_uv[:, 0] - u0_o) * inv_sp, 0.0, wb_d - 1.0001)
        pr0, pc0 = np.floor(r0_p).astype(np.int32), np.floor(c0_p).astype(np.int32)
        pfr, pfc = r0_p - pr0, c0_p - pc0
        em = surf_d["eval_mask_src"]
        suv = src.uv_coords_um[em]
        orig_p = np.mean(suv, axis=0) if uv_origin_phys is None else np.asarray(uv_origin_phys, dtype=np.float64)
        sc_p = max(float(np.std(suv - orig_p)), 20.0) if uv_scale_phys is None else float(uv_scale_phys)
        return {
            "eval_mask": em,
            "ov0": ov0,
            "oy0": oy0,
            "ox0": ox0,
            "pr0": pr0,
            "pc0": pc0,
            "pw00": (1.0 - pfr) * (1.0 - pfc),
            "pw01": (1.0 - pfr) * pfc,
            "pw10": pfr * (1.0 - pfc),
            "pw11": pfr * pfc,
            "dof_cache": prepare_effective_dof_mask_cache(ov0),
            "shift_vec": _precompute_vectorized_shifts(surf_d, dst),
            "offsets_1d": surf_d["offsets_1d"],
            "step_um": step_um,
            "n_grid": len(surf_d["offsets_1d"]),
            "cidx": int(surf_d["center_idx"]),
            "n_ov_grid": surf_d["n_ov_grid"],
            "base_dst_uv": surf_d["base_dst_uv"],
            "valid_dst": surf_d["valid_dst"],
            "un": (suv - orig_p) / sc_p,
            "uv_scale": sc_p,
        }

    pk_dog = _prep_channel_pack(dog_surf)
    use_raw = bool(
        run_dual_channel
        and raw_surf is not None
        and raw_surf.get("valid", False)
        and int(raw_surf.get("n_ov0", 0)) >= min_j
    )
    pk_raw = _prep_channel_pack(raw_surf) if use_raw else None

    sig_f_s = DOG_SIGMA_FINE_UM / float(src.sample_pitch_um)
    sig_c_s = DOG_SIGMA_COARSE_UM / float(src.sample_pitch_um)
    sig_f_d = DOG_SIGMA_FINE_UM / float(dst.sample_pitch_um)
    sig_c_d = DOG_SIGMA_COARSE_UM / float(dst.sample_pitch_um)
    pad_s = int(math.ceil(DOG_TRUNCATE * sig_c_s)) + 2
    pad_d = int(math.ceil(DOG_TRUNCATE * sig_c_d)) + 2
    hs_sh, ws_sh = src.shape
    hd_sh, wd_sh = dst.shape
    rs0, rs1 = max(0, int(au.min()) - pad_s), min(hs_sh, int(au.max()) + pad_s + 1)
    cs0, cs1 = max(0, int(av.min()) - pad_s), min(ws_sh, int(av.max()) + pad_s + 1)
    rd0, rd1 = max(0, int(bu.min()) - pad_d), min(hd_sh, int(bu.max()) + pad_d + 1)
    cd0, cd1 = max(0, int(bv.min()) - pad_d), min(wd_sh, int(bv.max()) + pad_d + 1)

    mf_s_crop = fmask_src[rs0:rs1, cs0:cs1].astype(np.float64)
    mf_d_crop = fmask_dst[rd0:rd1, cd0:cd1].astype(np.float64)
    den_fs = np.maximum(ndi.gaussian_filter(mf_s_crop, sigma=sig_f_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_cs = np.maximum(ndi.gaussian_filter(mf_s_crop, sigma=sig_c_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_fd = np.maximum(ndi.gaussian_filter(mf_d_crop, sigma=sig_f_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    den_cd = np.maximum(ndi.gaussian_filter(mf_d_crop, sigma=sig_c_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE), 1e-12)
    vs_dog_crop = dog_surf["valid_src"][rs0:rs1, cs0:cs1]
    vd_dog_crop = dog_surf["valid_dst"][rd0:rd1, cd0:cd1]

    rng = np.random.default_rng(np.random.SeedSequence([1068100, int(surrogate_seed)]))
    null_r0 = np.empty(int(n_surrogates), dtype=np.float64)
    null_r_quad = np.empty(int(n_surrogates), dtype=np.float64)
    null_t_joint = np.empty(int(n_surrogates), dtype=np.float64)
    null_n_eff_dog = np.empty(int(n_surrogates), dtype=np.float64)
    null_n_eff_raw = np.full(int(n_surrogates), np.nan, dtype=np.float64)

    img_a_buf = np.zeros(src.shape, dtype=np.float64)
    img_b_buf = np.zeros(dst.shape, dtype=np.float64)
    f_a_dog = np.zeros(src.shape, dtype=np.float64)
    f_b_dog = np.zeros(dst.shape, dtype=np.float64)
    f_a_raw = np.zeros(src.shape, dtype=np.float64)
    f_b_raw = np.zeros(dst.shape, dtype=np.float64)
    dst0_buf = np.zeros(src.shape, dtype=np.float64)
    sig_nu_eff = float(normal_psf_sigma_vx) / float(nu_scale)

    def _score_ch(fa_c: np.ndarray, fb_c: np.ndarray, pk_c: Mapping[str, Any]) -> Tuple[float, float, float, float]:
        dst0_buf[pk_c["oy0"], pk_c["ox0"]] = (
            pk_c["pw00"] * fb_c[pk_c["pr0"], pk_c["pc0"]]
            + pk_c["pw01"] * fb_c[pk_c["pr0"], pk_c["pc0"] + 1]
            + pk_c["pw10"] * fb_c[pk_c["pr0"] + 1, pk_c["pc0"]]
            + pk_c["pw11"] * fb_c[pk_c["pr0"] + 1, pk_c["pc0"] + 1]
        )
        n_eff_m = max(fast_estimate_effective_dof_precomputed(fa_c, dst0_buf, pk_c["dof_cache"]), 8.0)
        a_vec = fa_c[pk_c["eval_mask"]]
        g_m = _vectorized_lag_zncc_grid(a_vec, fb_c, pk_c["shift_vec"], pk_c["n_grid"])
        pk_m = _extract_quad_peak_with_edge_audit(cv, g_m, pk_c["offsets_1d"], pk_c["step_um"], pk_c["cidx"], pk_c["n_ov_grid"])
        r0_c = float(pk_m["r0"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r0"]) else 0.0
        rq_c = float(pk_m["r_quad"]) if (not pk_m.get("missing", True)) and np.isfinite(pk_m["r_quad"]) else 0.0
        starts: list[Tuple[float, float]] = [(0.0, 0.0)]
        for _, pu, pv in pk_m.get("peaks", []):
            if math.hypot(pu, pv) > 12.0:
                starts.append((pu, pv))
                break
        gy_b, gx_b = np.gradient(fb_c)
        aff_m = _fast_constrained_affine_fit(
            a_vec, pk_c["un"], pk_c["uv_scale"], pk_c["base_dst_uv"], dst, fb_c,
            gx_b / pk_c["step_um"], gy_b / pk_c["step_um"],
            pk_c["valid_dst"], starts, min_joint_pixels=min_j, max_iters=max_iters_aff,
        )
        rw_c = float(aff_m["r_warp"]) if aff_m.get("valid", False) else 0.0
        rw_bic_c = math.sqrt(max(0.0, rw_c * rw_c - 4.0 / n_eff_m))
        return r0_c, rq_c, max(rq_c, rw_bic_c), n_eff_m

    for m in range(int(n_surrogates)):
        fw = sfft.rfft2(rng.standard_normal((n_nu, h_t, w_t)), axes=(1, 2), workers=1)
        slices = sfft.irfft2(amp_tan[None, :, :] * (fw / (np.abs(fw) + 1e-12)), s=(h_t, w_t), axes=(1, 2), workers=1)
        if lateral_extra_sigma_vx > 0.05:
            slices = ndi.gaussian_filter(
                slices, sigma=(0.0, float(lateral_extra_sigma_vx) / t1_scale, float(lateral_extra_sigma_vx) / t2_scale), mode="nearest"
            )
        if sig_nu_eff > 0.0 and n_nu > 1:
            slices = ndi.gaussian_filter1d(slices, sigma=sig_nu_eff, axis=0, mode="nearest")

        u_act = np.zeros(n_act, dtype=np.float64)
        for c_nu, c_t1, c_t2, c_w in chart_corners:
            u_act += c_w * slices[c_nu, c_t1, c_t2]

        img_a_buf[rs0:rs1, cs0:cs1] = 0.0
        img_b_buf[rd0:rd1, cd0:cd1] = 0.0
        img_a_buf[au, av] = np.sum(wa_clean * u_act[idx_a], axis=-1)
        img_b_buf[bu, bv] = np.sum(wb_clean * u_act[idx_b], axis=-1)

        sub_a = img_a_buf[rs0:rs1, cs0:cs1]
        sub_b = img_b_buf[rd0:rd1, cd0:cd1]
        da_c = (
            ndi.gaussian_filter(sub_a, sigma=sig_f_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_fs
            - ndi.gaussian_filter(sub_a, sigma=sig_c_s, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_cs
        )
        db_c = (
            ndi.gaussian_filter(sub_b, sigma=sig_f_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_fd
            - ndi.gaussian_filter(sub_b, sigma=sig_c_d, mode="constant", cval=0.0, truncate=DOG_TRUNCATE) / den_cd
        )
        f_a_dog[rs0:rs1, cs0:cs1] = np.where(vs_dog_crop, da_c, 0.0)
        f_b_dog[rd0:rd1, cd0:cd1] = np.where(vd_dog_crop, db_c, 0.0)

        r0_d, rq_d, tj_d, ne_d = _score_ch(f_a_dog, f_b_dog, pk_dog)
        null_n_eff_dog[m] = ne_d
        r0_win_m, rq_win_m, tj_win_m = r0_d, rq_d, tj_d

        if use_raw and pk_raw is not None:
            f_a_raw[rs0:rs1, cs0:cs1] = np.where(raw_surf["valid_src"][rs0:rs1, cs0:cs1], sub_a, 0.0)
            f_b_raw[rd0:rd1, cd0:cd1] = np.where(raw_surf["valid_dst"][rd0:rd1, cd0:cd1], sub_b, 0.0)
            r0_r, rq_r, tj_r, ne_r = _score_ch(f_a_raw, f_b_raw, pk_raw)
            null_n_eff_raw[m] = ne_r
            # EXACT same winner rule as observed selection: raw wins iff t_raw - 0.02 > t_dog!
            if (tj_r - tie_margin) > tj_d:
                r0_win_m, rq_win_m, tj_win_m = r0_r, rq_r, tj_r - tie_margin

        null_r0[m] = r0_win_m
        null_r_quad[m] = rq_win_m
        null_t_joint[m] = tj_win_m

    return {
        "valid": True,
        "branch_used": "unified_surface_chart_3d_v108",
        "conditioning_set": (
            "Conditioned on exact 3D multi-station trilinear footprints (preserving +/- de-mixing weights), "
            "separate dog/raw filter & eval masks, observed physical frame (n_hat, t1_hat, t2_hat), source "
            "tangential amplitude spectrum, and estimated normal/lateral smoothness; replays DoG, lag + affine "
            "search, separate n_eff_dog/n_eff_raw, and exact max(t_dog, t_raw - 0.02) winner rule per draw."
        ),
        "n_surrogates": int(n_surrogates),
        "normal_psf_sigma_vx": float(normal_psf_sigma_vx),
        "lateral_extra_sigma_vx": float(lateral_extra_sigma_vx),
        "run_dual_channel": bool(use_raw),
        "raw_channel_tie_margin": tie_margin,
        "chart_shape_nu_t1_t2": [int(n_nu), int(h_t), int(w_t)],
        "n_active_voxels": int(n_act),
        "local_frame": {
            "n_hat_zyx": [round(float(x), 6) for x in n_hat],
            "t1_hat_zyx": [round(float(x), 6) for x in t1_hat],
            "t2_hat_zyx": [round(float(x), 6) for x in t2_hat],
        },
        "null_n_eff_dog_median": round(float(np.median(null_n_eff_dog)), 4),
        "null_n_eff_raw_median": None if not use_raw else round(float(np.nanmedian(null_n_eff_raw)), 4),
        "null_r0_median": round(float(np.median(null_r0)), 6),
        "null_r0_q95": round(float(np.percentile(null_r0, 95.0)), 6),
        "null_r_quad_q95": round(float(np.percentile(null_r_quad, 95.0)), 6),
        "null_t_joint_median": round(float(np.median(null_t_joint)), 6),
        "null_t_joint_q95": round(float(np.percentile(null_t_joint, 95.0)), 6),
        "null_r0_arr": null_r0,
        "null_r_quad_arr": null_r_quad,
        "null_t_joint_arr": null_t_joint,
    }


def _compute_phase_marginal_gate_99(
    cv: Any,
    fa: np.ndarray,
    fb: np.ndarray,
    eval_mask_src: np.ndarray,
    shift_vec: Mapping[str, Any],
    n_grid: int,
    *,
    surrogate_seed: int,
    r_obs: float,
    n_draws: int = FROZEN_N_NULL_10_8,
) -> dict[str, Any]:
    """Dedicated `99`-draw 2D phase-randomized marginal gate (separate from legacy `79`-draw!)."""
    em = np.asarray(eval_mask_src, dtype=bool)
    if not np.any(em):
        return {"p_hat": 1.0, "n_draws": 0}
    ys, xs = np.where(em)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    patch = np.where(em[y0:y1, x0:x1], fa[y0:y1, x0:x1], 0.0)
    mu = float(np.mean(fa[em]))
    patch = np.where(em[y0:y1, x0:x1], patch - mu, 0.0)
    amp = np.abs(sfft.rfft2(patch, workers=1))
    amp[0, 0] = 0.0
    rng = np.random.default_rng(np.random.SeedSequence([1068150, int(surrogate_seed)]))
    ph, pw = patch.shape
    a_buf = np.zeros_like(fa)
    k_exc = 0
    for _ in range(int(n_draws)):
        ang = rng.uniform(0.0, 2.0 * math.pi, size=amp.shape)
        syn = sfft.irfft2(amp * np.exp(1j * ang), s=(ph, pw), workers=1)
        a_buf[y0:y1, x0:x1] = np.where(em[y0:y1, x0:x1], syn, 0.0)
        g = _vectorized_lag_zncc_grid(a_buf[em], fb, shift_vec, n_grid)
        r_pk = float(np.nanmax(g)) if np.any(np.isfinite(g)) else -1.0
        if r_pk >= float(r_obs):
            k_exc += 1
    return {"p_hat": round(float((k_exc + 1) / (int(n_draws) + 1)), 6), "exceedances": int(k_exc), "n_draws": int(n_draws)}


# =============================================================================
# 4. REPAIR D: COMMON PHYSICAL COORDS, UNCLAMPED CI, & ACTUAL REFIT BOOTSTRAP
# =============================================================================


def _weighted_gauss_newton_affine_refit(
    a_vec: np.ndarray,
    w_vec: np.ndarray,
    un: np.ndarray,
    uv_scale: float,
    base_dst_uv: np.ndarray,
    dst: Any,
    fb_2d: np.ndarray,
    gx_um: np.ndarray,
    gy_um: np.ndarray,
    vd_2d: np.ndarray,
    theta_init: np.ndarray,
    *,
    min_eff_w: float = 32.0,
    n_iters: int = 3,
) -> Tuple[np.ndarray, float, bool]:
    """Fast weighted Gauss-Newton affine refit in COMMON physical coordinates inside a bootstrap draw."""
    u0_o, v0_o = dst.origin_uv_um
    inv_sp = 1.0 / float(dst.sample_pitch_um)
    Lambda = np.diag([0.0, 0.0, 0.12, 0.12, 0.12, 0.12])
    theta = theta_init.astype(np.float64).copy()
    best_r = -1e9
    best_th = theta.copy()
    ok_any = False
    for _ in range(int(n_iters)):
        wu = theta[0] + theta[2] * un[:, 0] + theta[3] * un[:, 1]
        wv = theta[1] + theta[4] * un[:, 0] + theta[5] * un[:, 1]
        cc = (base_dst_uv[:, 0] + wu - u0_o) * inv_sp
        rr = (base_dst_uv[:, 1] + wv - v0_o) * inv_sp
        bv, bok = _fast_bilinear_sample_single(fb_2d, vd_2d, rr, cc)
        wk = np.where(bok, w_vec, 0.0)
        sw = float(np.sum(wk))
        if sw < min_eff_w:
            break
        ok_m = wk > 0.0
        ao, bo, wo = a_vec[ok_m], bv[ok_m], wk[ok_m]
        ma_w = float(np.dot(wo, ao) / sw)
        mb_w = float(np.dot(wo, bo) / sw)
        ac, bc = ao - ma_w, bo - mb_w
        va = float(np.dot(wo, ac * ac))
        vb = float(np.dot(wo, bc * bc))
        if va <= 1e-12 or vb <= 1e-12:
            break
        rc = float(np.dot(wo, ac * bc) / math.sqrt(va * vb))
        if rc > best_r:
            best_r = rc
            best_th = theta.copy()
            ok_any = True
        sa_inv = math.sqrt(sw / va)
        sb_inv = math.sqrt(sw / vb)
        r_res = bc * sb_inv - ac * sa_inv
        gxs, _ = _fast_bilinear_sample_single(gx_um, vd_2d, rr[ok_m], cc[ok_m])
        gys, _ = _fast_bilinear_sample_single(gy_um, vd_2d, rr[ok_m], cc[ok_m])
        gx_s = np.where(np.isfinite(gxs), gxs, 0.0) * sb_inv
        gy_s = np.where(np.isfinite(gys), gys, 0.0) * sb_inv
        u0k, u1k = un[ok_m, 0], un[ok_m, 1]
        J = np.column_stack([gx_s, gy_s, gx_s * u0k, gx_s * u1k, gy_s * u0k, gy_s * u1k])
        JW = J * wo[:, None]
        H = JW.T @ J + sw * Lambda + 1e-3 * np.eye(6)
        g_vec = JW.T @ r_res
        try:
            step = -np.linalg.solve(H, g_vec)
        except np.linalg.LinAlgError:
            break
        max_step = max(float(np.hypot(step[0], step[1])), 1e-9)
        if max_step > 12.0:
            step *= 12.0 / max_step
        theta[:2] += step[:2]
        lin = theta[2:] + step[2:]
        lf = float(np.linalg.norm(lin))
        if lf > 0.35:
            lin *= 0.35 / lf
        theta[2:] = lin
    return best_th, best_r, ok_any


def _compute_common_coord_dual_channel_fit_and_ci_v108(
    cv: Any,
    src_eval: Any,
    dst_eval: Any,
    target_mask: np.ndarray,
    proposal: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    frozen_lm: Mapping[str, Any],
    *,
    ci_seed: int,
    direct_sign_src: Optional[np.ndarray] = None,
    fixed_dog_fields: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    fixed_raw_fields: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    n_boot: int = int(FROZEN_ROUND10_8_CONFIG["ci_block_boot_draws_10_8"]),
) -> dict[str, Any]:
    """Repair D (`M 2017, 2095, 2138, 2178, 2218, 2249`):
    - Zero truth inputs inside inference!
    - Common physical transform coords `(uv_origin_phys, uv_scale_phys)` for BOTH `dog` and `raw`.
    - Exact single winner functional: `s_dog = t_dog`, `s_raw = t_raw - 0.02`, `t_joint_obs = max(s_dog, s_raw)`.
    - Actual 4x4 block-bootstrap channel selection + weighted Gauss-Newton refit (NO clamping!).
    - Tracks exact original-denominator counts (`n_original_eligible`, `n_final_fitted`, `lost_from_original_frac`).
    - Supports `mask_only` mode seamlessly via `fixed_dog_fields` / `fixed_raw_fields`.
    """
    cfg = FROZEN_ROUND10_8_CONFIG
    min_j = int(cfg["m3_min_joint_pixels"])
    tie_margin = float(RAW_CHANNEL_TIE_MARGIN_10_8)
    max_iters_aff = int(cfg["exp_a4_affine_max_iters"])
    orig_mask = frozen_lm["orig_eligible_mask_2d"]
    n_orig = int(frozen_lm["n_original_eligible"])
    uv_origin = frozen_lm["uv_origin_phys"]
    uv_scale = float(frozen_lm["uv_scale_phys"])

    if n_orig < min_j:
        return {
            "valid": False,
            "reason": "ABSTAIN_ORIGINAL_ELIGIBLE_LT64",
            "n_ov0": 0,
            "n_original_eligible": n_orig,
            "n_channel_eval_kept": 0,
            "n_final_fitted": 0,
            "lost_from_original_frac": 1.0,
        }

    # Restrict target evaluation to frozen original eligible landmarks (& direct_sign_src when provided!)
    eff_target = np.asarray(target_mask, dtype=bool) & orig_mask
    if direct_sign_src is not None:
        eff_target = eff_target & np.asarray(direct_sign_src, dtype=bool)
        assert int(np.count_nonzero(eff_target & (~np.asarray(direct_sign_src, dtype=bool)))) == 0

    if fixed_dog_fields is not None:
        f0_da, f0_db, vd_a, vd_b = fixed_dog_fields
        dog_surf = evaluate_surface_with_fixed_filtered_fields(
            cv, src_eval, dst_eval, eff_target, proposal, f0_da, f0_db, fmask_src & vd_a, fmask_dst & vd_b
        )
    else:
        dog_surf = _evaluate_buffered_zncc_surface_harmonized(
            cv, src_eval, dst_eval, eff_target, proposal,
            use_dog=True, search_radius_um=65.0, min_joint_pixels=min_j,
            src_filter_mask=fmask_src, dst_filter_mask=fmask_dst,
        )

    if fixed_raw_fields is not None:
        f0_ra, f0_rb, vr_a, vr_b = fixed_raw_fields
        raw_surf = evaluate_surface_with_fixed_filtered_fields(
            cv, src_eval, dst_eval, eff_target, proposal, f0_ra, f0_rb, fmask_src & vr_a, fmask_dst & vr_b
        )
    else:
        raw_surf = _evaluate_buffered_zncc_surface_harmonized(
            cv, src_eval, dst_eval, eff_target, proposal,
            use_dog=False, search_radius_um=65.0, min_joint_pixels=min_j,
            src_filter_mask=fmask_src, dst_filter_mask=fmask_dst,
        )

    if (not dog_surf.get("valid", False)) or int(dog_surf.get("n_ov0", 0)) < min_j:
        return {
            "valid": False,
            "reason": "ABSTAIN_OUTWARD_INSUFFICIENT_JOINT_VOTERS",
            "n_ov0": int(dog_surf.get("n_ov0", 0)),
            "n_original_eligible": n_orig,
            "n_channel_eval_kept": int(dog_surf.get("n_ov0", 0)),
            "n_final_fitted": 0,
            "lost_from_original_frac": 1.0,
            "dog_surf": dog_surf,
            "raw_surf": raw_surf,
        }

    def _fit_channel(ch_name: str, surf_d: Mapping[str, Any]) -> dict[str, Any]:
        if (not surf_d.get("valid", False)) or int(surf_d.get("n_ov0", 0)) < min_j:
            return {"valid": False, "channel": ch_name}
        pk = _extract_quad_peak_with_edge_audit(
            cv, surf_d["zncc_grid"], surf_d["offsets_1d"], surf_d["step_um"], surf_d["center_idx"], surf_d["n_ov_grid"]
        )
        if pk.get("missing", True):
            return {"valid": False, "channel": ch_name}
        n_eff = float(cv.estimate_effective_dof(surf_d["field_src"], surf_d["dst_at_0_2d"], surf_d["ov_at_0_2d"]))
        em = surf_d["eval_mask_src"]
        if direct_sign_src is not None:
            assert int(np.count_nonzero(em & (~np.asarray(direct_sign_src, dtype=bool)))) == 0, "Non-direct voter leak!"
        # COMMON physical coordinates across BOTH dog & raw!
        un_phys = (src_eval.uv_coords_um[em] - uv_origin) / uv_scale
        step_um = float(surf_d["step_um"])
        gy_px, gx_px = np.gradient(surf_d["field_dst"])
        gx_um, gy_um = gx_px / step_um, gy_px / step_um
        starts: list[Tuple[float, float]] = [(0.0, 0.0)]
        for _, pu, pv in pk.get("peaks", []):
            if math.hypot(pu, pv) > 12.0:
                starts.append((pu, pv))
                break
        aff = _fast_constrained_affine_fit(
            surf_d["field_src"][em], un_phys, uv_scale, surf_d["base_dst_uv"], dst_eval,
            surf_d["field_dst"], gx_um, gy_um, surf_d["valid_dst"],
            starts, min_joint_pixels=min_j, max_iters=max_iters_aff,
        )
        if not aff.get("valid", False):
            return {"valid": False, "channel": ch_name}
        r_quad = float(pk["r_quad"])
        rw = float(aff["r_warp"])
        rw_bic = math.sqrt(max(0.0, rw * rw - 4.0 / max(n_eff, 8.0)))
        t_joint = max(r_quad, rw_bic)
        sel_score = t_joint if ch_name == "dog" else (t_joint - tie_margin)

        offsets_1d = surf_d["offsets_1d"]
        grid = surf_d["zncc_grid"]
        UU, VV = np.meshgrid(offsets_1d, offsets_1d, indexing="ij")
        dist_grid = np.hypot(UU, VV)
        r_pos = np.where(np.isfinite(grid), np.clip(grid, 0.0, 0.995), 0.0)
        ell = np.where(np.isfinite(grid), -0.5 * n_eff * np.log(1.0 - r_pos ** 2), -1e9)
        ell_max = float(np.max(ell))
        post_u = np.where(np.isfinite(grid), np.exp(np.clip(ell - ell_max, -60.0, 0.0)), 0.0)
        post = post_u / max(float(np.sum(post_u)), 1e-12)
        p_in_post = float(np.sum(post[(dist_grid <= SYNTH_TRUTH_TOL_UM) & np.isfinite(grid)]))
        pf = post[np.isfinite(grid)]
        df = dist_grid[np.isfinite(grid)]
        ord_d = np.argsort(df)
        cdf_d = np.cumsum(pf[ord_d])
        hb = 0.55 * step_um
        ci_lo_post = max(0.0, float(df[ord_d][min(len(ord_d) - 1, int(np.searchsorted(cdf_d, 0.025)))]) - hb)
        ci_hi_post = float(df[ord_d][min(len(ord_d) - 1, int(np.searchsorted(cdf_d, 0.975)))]) + hb
        prim_u, prim_v = float(pk["du_int"]), float(pk["dv_int"])
        out_basin = (np.hypot(UU - prim_u, VV - prim_v) > max(SYNTH_TRUTH_TOL_UM, 2.5 * step_um)) & np.isfinite(grid)
        ell_second = float(np.max(ell[out_basin])) if np.any(out_basin) else (ell_max - 10.0)

        return {
            "valid": True,
            "channel": ch_name,
            "surf": surf_d,
            "pk": pk,
            "aff": aff,
            "n_eff": n_eff,
            "r0": float(pk["r0"]),
            "r_quad": r_quad,
            "r_warp": rw,
            "r_warp_bic": rw_bic,
            "t_joint": t_joint,
            "sel_score": sel_score,
            "peak_censored": bool(pk["peak_censored"]),
            "un_phys": un_phys,
            "gx_um": gx_um,
            "gy_um": gy_um,
            "ell_max": ell_max,
            "ell_second": ell_second,
            "has_out_basin": bool(np.any(out_basin)),
            "p_in_post": p_in_post,
            "ci_lo_post": ci_lo_post,
            "ci_hi_post": ci_hi_post,
            "step_um": step_um,
        }

    ch_dog = _fit_channel("dog", dog_surf)
    ch_raw = _fit_channel("raw", raw_surf)
    if not ch_dog["valid"]:
        return {
            "valid": False,
            "reason": "ABSTAIN_OUTWARD_CHANNEL_FIT_INVALID",
            "n_ov0": int(dog_surf.get("n_ov0", 0)),
            "n_original_eligible": n_orig,
            "n_channel_eval_kept": int(dog_surf.get("n_ov0", 0)),
            "n_final_fitted": 0,
            "lost_from_original_frac": 1.0,
            "dog_surf": dog_surf,
            "raw_surf": raw_surf,
        }

    # Exact winner rule matching null replay and bootstrap!
    win = ch_raw if (ch_raw["valid"] and ch_raw["sel_score"] > ch_dog["sel_score"]) else ch_dog
    t_joint_obs = float(max(ch_dog["sel_score"], ch_raw["sel_score"] if ch_raw["valid"] else -1e9))
    theta = win["aff"]["theta"]
    bok = win["aff"]["bok"]
    em_w = win["surf"]["eval_mask_src"]
    ys_w, xs_w = np.where(em_w)
    fitted_mask_2d = np.zeros_like(orig_mask, dtype=bool)
    fitted_mask_2d[ys_w[bok], xs_w[bok]] = True
    fitted_orig_mask_2d = fitted_mask_2d & orig_mask
    n_final_fitted = int(np.count_nonzero(fitted_orig_mask_2d))
    lost_from_orig = round(float(max(0, n_orig - n_final_fitted) / max(n_orig, 1)), 6)
    is_extrapolated = bool(n_final_fitted < n_orig)

    # Point estimate on actually fitted original landmarks AND extrapolated across all original landmarks!
    lm_fit_un = (src_eval.uv_coords_um[fitted_orig_mask_2d] - uv_origin) / uv_scale
    lm_orig_un = (src_eval.uv_coords_um[orig_mask] - uv_origin) / uv_scale
    if lm_fit_un.shape[0] > 0:
        wu_f = theta[0] + theta[2] * lm_fit_un[:, 0] + theta[3] * lm_fit_un[:, 1]
        wv_f = theta[1] + theta[4] * lm_fit_un[:, 0] + theta[5] * lm_fit_un[:, 1]
        est_obs_um = float(np.median(np.hypot(wu_f, wv_f)))
    else:
        return {
            "valid": False,
            "reason": "ABSTAIN_ZERO_FITTED_ORIGINAL_LANDMARKS",
            "n_ov0": int(dog_surf.get("n_ov0", 0)),
            "n_original_eligible": n_orig,
            "n_channel_eval_kept": int(np.count_nonzero(em_w & orig_mask)),
            "n_final_fitted": 0,
            "lost_from_original_frac": 1.0,
            "dog_surf": dog_surf,
            "raw_surf": raw_surf,
        }
    wu_o = theta[0] + theta[2] * lm_orig_un[:, 0] + theta[3] * lm_orig_un[:, 1]
    wv_o = theta[1] + theta[4] * lm_orig_un[:, 0] + theta[5] * lm_orig_un[:, 1]
    est_extrap_um = float(np.median(np.hypot(wu_o, wv_o)))

    winning_model = "affine" if (win["r_warp_bic"] >= win["r_quad"] and win["aff"]["lin_frob"] >= 0.015) else "rigid_affine"

    # Loewner-PSD 4-batch Student-t CI computed with NO truth inputs (`truth_err_map=None`)!
    from vesuvius_lab.round10_6_registration import _compute_repaired_affine_ci_v106 as _ci106

    ci_pack = _ci106(
        win["aff"], em_w, win["un_phys"], win["n_eff"], win["step_um"],
        ci_seed=int(ci_seed), ci_post_lo=win["ci_lo_post"], ci_post_hi=win["ci_hi_post"],
        ell_max=win["ell_max"], r_warp_bic=win["r_warp_bic"], truth_err_map=None,
    )

    # Actual 4x4 spatial block-bootstrap channel selection + weighted Gauss-Newton affine refit!
    rng_b = np.random.default_rng(np.random.SeedSequence([1068300, int(ci_seed)]))
    ch_pool = [c for c in (ch_dog, ch_raw) if c.get("valid", False)]
    h_sh, w_sh = em_w.shape
    blk_stride = (w_sh // 4) + 2
    union_em = np.zeros((h_sh, w_sh), dtype=bool)
    for ch_c in ch_pool:
        union_em |= ch_c["surf"]["eval_mask_src"]
    uy_all, ux_all = np.where(union_em)
    uniq_blk = np.unique((uy_all // 4) * blk_stride + (ux_all // 4)) if uy_all.size > 0 else np.empty(0, dtype=np.int64)
    n_blks = int(uniq_blk.size)

    ch_boot_prep = []
    for ch_c in ch_pool:
        em_c = ch_c["surf"]["eval_mask_src"]
        yc, xc = np.where(em_c)
        bi_c = np.searchsorted(uniq_blk, (yc // 4) * blk_stride + (xc // 4))
        ch_boot_prep.append({
            "channel": ch_c["channel"],
            "a_v": ch_c["surf"]["field_src"][em_c],
            "fb": ch_c["surf"]["field_dst"],
            "vd": ch_c["surf"]["valid_dst"],
            "gx_um": ch_c["gx_um"],
            "gy_um": ch_c["gy_um"],
            "base_dst_uv": ch_c["surf"]["base_dst_uv"],
            "un_phys": ch_c["un_phys"],
            "theta0": ch_c["aff"]["theta"].copy(),
            "n_eff": max(float(ch_c["n_eff"]), 8.0),
            "bi": bi_c,
        })

    boot_ests: list[float] = []
    boot_win_counts = {"dog": 0, "raw": 0}
    if n_blks >= 2 and int(n_boot) > 0:
        for _ in range(int(n_boot)):
            bw = rng_b.multinomial(n_blks, np.full(n_blks, 1.0 / n_blks)).astype(np.float64)
            best_sc = -1e9
            best_e = None
            best_ch_name = None
            for cp in ch_boot_prep:
                wk = bw[cp["bi"]]
                th_b, rw_b, ok_b = _weighted_gauss_newton_affine_refit(
                    cp["a_v"], wk, cp["un_phys"], uv_scale, cp["base_dst_uv"], dst_eval,
                    cp["fb"], cp["gx_um"], cp["gy_um"], cp["vd"], cp["theta0"],
                    min_eff_w=max(24.0, 0.4 * min_j), n_iters=3,
                )
                if not ok_b:
                    continue
                rw_bic_b = math.sqrt(max(0.0, rw_b * rw_b - 4.0 / cp["n_eff"]))
                sc_b = rw_bic_b if cp["channel"] == "dog" else (rw_bic_b - tie_margin)
                if sc_b > best_sc:
                    best_sc = sc_b
                    best_ch_name = cp["channel"]
                    wu_b = th_b[0] + th_b[2] * lm_fit_un[:, 0] + th_b[3] * lm_fit_un[:, 1]
                    wv_b = th_b[1] + th_b[4] * lm_fit_un[:, 0] + th_b[5] * lm_fit_un[:, 1]
                    best_e = float(np.median(np.hypot(wu_b, wv_b)))
            if best_e is not None:
                boot_ests.append(best_e)
                if best_ch_name in boot_win_counts:
                    boot_win_counts[best_ch_name] += 1

    # Combine Loewner Student-t CI with ACTUAL refit bootstrap CI — NO forced point clamping!
    ci_lo = float(ci_pack["ci_lo_um"])
    ci_hi = float(ci_pack["ci_hi_um"])
    if len(boot_ests) >= 8:
        b_lo = max(0.0, float(np.percentile(boot_ests, 2.5)))
        b_hi = float(np.percentile(boot_ests, 97.5))
        ci_lo = min(ci_lo, b_lo)
        ci_hi = max(ci_hi, b_hi)
    # Record naturally whether the point estimate falls inside the unclamped interval!
    point_naturally_in_ci = bool((ci_lo - 1e-6) <= est_obs_um <= (ci_hi + 1e-6))

    ell_best = max(win["ell_max"], float(ci_pack["ell_warp"]))
    sidelobe_dll = float(ell_best - win["ell_second"]) if win["has_out_basin"] else 10.0

    return {
        "valid": True,
        "winning_channel": win["channel"],
        "winning_model": winning_model,
        "dog_surf": dog_surf,
        "raw_surf": raw_surf,
        "win": win,
        "ch_dog": ch_dog,
        "ch_raw": ch_raw,
        "theta_phys": theta.copy(),
        "error_estimate_um": est_obs_um,
        "error_estimate_extrapolated_full_orig_um": est_extrap_um,
        "is_extrapolated_across_missing_landmarks": is_extrapolated,
        "ci_lo_um": ci_lo,
        "ci_hi_um": ci_hi,
        "point_naturally_inside_unclamped_ci": point_naturally_in_ci,
        "boot_n_valid": len(boot_ests),
        "boot_win_counts": boot_win_counts,
        "crlb_max_um": float(ci_pack["crlb_max_um"]),
        "sidelobe_delta_ll": sidelobe_dll,
        "p_in_post": float(win["p_in_post"]),
        "n_eff": float(win["n_eff"]),
        "n_ov0": int(dog_surf["n_ov0"]),
        "r0_win": float(win["r0"]),
        "r0_dog": float(ch_dog["r0"]),
        "r_warp_dog": float(ch_dog["r_warp"]),
        "r_warp_raw": float(ch_raw["r_warp"]) if ch_raw.get("valid", False) else 0.0,
        "r_peak_win": float(max(win["r_warp"], win["r_quad"])),
        "t_joint_obs": t_joint_obs,
        "peak_censored": bool(win["peak_censored"]),
        "mc_upper_batch_straddles_tol": bool(ci_pack["mc_upper_batch_straddles_tol"]),
        "mc_lower_batch_straddles_tol": bool(ci_pack["mc_lower_batch_straddles_tol"]),
        "n_original_eligible": n_orig,
        "n_channel_eval_kept": int(np.count_nonzero(em_w & orig_mask)),
        "n_final_fitted": n_final_fitted,
        "lost_from_original_frac": lost_from_orig,
        "fitted_orig_mask_2d": fitted_orig_mask_2d,
    }


def evaluate_post_inference_ground_truth(
    arm_rec: Mapping[str, Any],
    truth: Optional[Mapping[str, Any]],
    orig_landmark_ids: np.ndarray,
) -> dict[str, Optional[float]]:
    """Evaluate simulation ground truth STRICTLY post-inference on frozen original landmark IDs."""
    if truth is None or truth.get("per_pixel_error_map") is None or orig_landmark_ids.size == 0:
        return {"true_median_on_orig_um": None, "true_median_on_fitted_um": None}
    te_flat = np.asarray(truth["per_pixel_error_map"], dtype=np.float64).ravel()
    t_orig = te_flat[orig_landmark_ids]
    t_orig = t_orig[np.isfinite(t_orig)]
    res_orig = None if t_orig.size == 0 else round(float(np.median(t_orig)), 4)
    fm = arm_rec.get("_fitted_orig_mask_2d")
    res_fit = None
    if isinstance(fm, np.ndarray) and np.any(fm):
        t_fit = np.asarray(truth["per_pixel_error_map"], dtype=np.float64)[fm]
        t_fit = t_fit[np.isfinite(t_fit)]
        if t_fit.size > 0:
            res_fit = round(float(np.median(t_fit)), 4)
    return {"true_median_on_orig_um": res_orig, "true_median_on_fitted_um": res_fit}


# =============================================================================
# 5. UPGRADED SHADOW M3: CUMULATIVE OUTWARD RAY, PROFILE ODD/EVEN CHECK,
#    & SINGLE-SIDE ASYMPTOTIC BLEED-CANCELLATION (`Blocker #1`)
# =============================================================================


def _single_side_demix_weights(nu_means: np.ndarray, w: float) -> Tuple[Optional[np.ndarray], float]:
    """Minimum-variance unbiased weights `c` on outer stations `m=1..M` cancelling `1/(1+exp(nu/w))` bleed."""
    M = len(nu_means)
    if M == 1:
        return np.array([1.0], dtype=np.float64), 1.0
    pw = 1.0 / (1.0 + np.exp(np.clip(nu_means / max(float(w), 1e-3), -40.0, 40.0)))
    X = np.column_stack([np.ones(M, dtype=np.float64), pw])
    XtX = X.T @ X
    if abs(float(np.linalg.det(XtX))) < 1e-10:
        return None, 1e9
    alpha = np.linalg.solve(XtX, np.array([1.0, 0.0], dtype=np.float64))
    c = X @ alpha
    vif = float(np.sum(c * c))
    return c, vif


def _combine_multi_station_footprints(
    cv: Any,
    ids_list: Sequence[np.ndarray],
    wts_list: Sequence[np.ndarray],
    coeffs: np.ndarray,
    valid_mask: np.ndarray,
    vol_shape: Tuple[int, int, int],
) -> Any:
    """Combine `M` single-side station footprints using linear weights `coeffs[m]`."""
    m_v = np.asarray(valid_mask, dtype=bool)
    id_parts = []
    wt_parts = []
    for ids_k, wts_k, c_k in zip(ids_list, wts_list, coeffs):
        ck = float(c_k)
        if abs(ck) <= 1e-12:
            continue
        id_parts.append(np.where(m_v[..., None], ids_k, -1))
        wt_parts.append(np.where(m_v[..., None], wts_k.astype(np.float64) * ck, 0.0))
    if not id_parts:
        h, w = m_v.shape
        return cv.TrilinearFootprint(
            voxel_ids=np.full((h, w, 1), -1, dtype=np.int64),
            weights=np.zeros((h, w, 1), dtype=np.float64),
            volume_shape=vol_shape,
        )
    return cv.TrilinearFootprint(
        voxel_ids=np.concatenate(id_parts, axis=-1),
        weights=np.concatenate(wt_parts, axis=-1),
        volume_shape=vol_shape,
    )


def _exact_stencil_pair_noise_var(
    ids_a: np.ndarray,
    wts_a: np.ndarray,
    ids_b: np.ndarray,
    wts_b: np.ndarray,
    mask_2d: np.ndarray,
    bg_var: float,
    smooth_sigma_px: float,
    lambda_par_vx: float = 0.0,
) -> Tuple[float, float]:
    """Compute exact analytical white/correlated noise variance for smoothed `(E_k, O_k)` at one station.

    Explicitly accounts for:
    - shared central voxel covariance `Cov(A_k, B_k)`,
    - sub-voxel trilinear weight shrinkage (`sum(w_corner^2)`), AND
    - mask-normalized Gaussian boundary variance inflation `sum(m*g^2) / (sum(m*g))^2`!
    """
    ys, xs = np.where(mask_2d)
    if ys.size == 0:
        return float(bg_var), float(bg_var)
    ia, wa = ids_a[ys, xs], wts_a[ys, xs].astype(np.float64)
    ib, wb = ids_b[ys, xs], wts_b[ys, xs].astype(np.float64)
    sa2 = np.sum(np.where(ia >= 0, wa * wa, 0.0), axis=-1)
    sb2 = np.sum(np.where(ib >= 0, wb * wb, 0.0), axis=-1)
    eq_ab = (ia[:, :, None] == ib[:, None, :]) & (ia[:, :, None] >= 0)
    cab = np.sum(np.where(eq_ab, wa[:, :, None] * wb[:, None, :], 0.0), axis=(1, 2))
    v_even_raw = float(np.mean(0.25 * (sa2 + sb2 + 2.0 * cab))) * float(bg_var)
    v_odd_raw = float(np.mean(0.25 * (sa2 + sb2 - 2.0 * cab))) * float(bg_var)

    # Exact mask-normalized 2D Gaussian smoothing kernel energy (accounts for boundary den_sm < 1!)
    imp = np.zeros((15, 15), dtype=np.float64)
    imp[7, 7] = 1.0
    g_imp = ndi.gaussian_filter(imp, sigma=float(smooth_sigma_px))
    m_f = np.asarray(mask_2d, dtype=np.float64)
    den_sm = np.maximum(ndi.gaussian_filter(m_f, sigma=float(smooth_sigma_px), mode="constant", cval=0.0), 1e-12)
    num_g2 = ndi.correlate(m_f, g_imp * g_imp, mode="constant", cval=0.0)
    kern_e = float(np.mean(num_g2[mask_2d] / (den_sm[mask_2d] ** 2)))
    if lambda_par_vx > 0.25:
        lam = float(lambda_par_vx)
        s = float(smooth_sigma_px)
        corr_mult = max(1.0, (2.0 * math.pi * lam * lam) / (1.0 + (lam / s) ** 2))
        kern_e = min(1.0, kern_e * corr_mult)
    return max(v_even_raw * kern_e, 1e-12), max(v_odd_raw * kern_e, 1e-12)


def _d2_exact_stencil_var_factor(
    ids0: np.ndarray, wts0: np.ndarray,
    ids1: np.ndarray, wts1: np.ndarray,
    ids2: np.ndarray, wts2: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Exact expected variance multiplier `E[d2^2] / sigma2_voxel` for `d2 = (v0 - 2*v1 + v2) / sqrt(6)`."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 1.0
    # Subsample deterministically if huge (>4096 px) for speed while staying exact
    if ys.size > 4096:
        step = max(1, ys.size // 4096)
        ys, xs = ys[::step], xs[::step]
    w_all = np.concatenate([wts0[ys, xs], -2.0 * wts1[ys, xs], wts2[ys, xs]], axis=-1).astype(np.float64) / math.sqrt(6.0)
    i_all = np.concatenate([ids0[ys, xs], ids1[ys, xs], ids2[ys, xs]], axis=-1)
    tot = 0.0
    # Exact per-pixel grouped sum over unique voxel IDs (handles any stencil overlap!)
    for p_i in range(i_all.shape[0]):
        ii = i_all[p_i]
        ww = w_all[p_i]
        pos = ii >= 0
        if not np.any(pos):
            continue
        u_i, inv = np.unique(ii[pos], return_inverse=True)
        sums = np.bincount(inv, weights=ww[pos])
        tot += float(np.sum(sums * sums))
    return max(tot / max(i_all.shape[0], 1), 1e-6)


def _estimate_defensible_3d_nuisances_v108(
    vol_sampler: Mapping[str, Any],
    surface_src: Any,
    surface_dst: Any,
    fmask_src: np.ndarray,
    fmask_dst: np.ndarray,
    *,
    n_hat_out_src_xyz: Optional[np.ndarray] = None,
    n_hat_out_dst_xyz: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Non-oracle fail-closed 3D noise & outward smoothness estimator with EXACT trilinear d2 calibration!

    Corrects the ~6x trilinear variance-shrinkage bias of Round 10.7's `outward_slab_normal_d2`
    by dividing `Var(d2)` by the exact voxel-stencil variance factor `mean_i sum_v c(i, v)^2`.
    """
    from vesuvius_lab.round10_7_registration import estimate_defensible_3d_nuisances as _est107

    res = _est107(
        vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst,
        n_hat_out_src_xyz=n_hat_out_src_xyz, n_hat_out_dst_xyz=n_hat_out_dst_xyz,
    )
    if (not res.get("valid", False)) or res.get("bg_source") != "outward_slab_normal_d2":
        return res

    # Recalibrate `outward_slab_normal_d2` using exact trilinear stencil weights!
    pitch = float(vol_sampler["pitch_um"])
    sample_fn = vol_sampler["sample_fn"]
    ms = np.asarray(fmask_src, dtype=bool) & surface_src.valid_mask & np.isfinite(surface_src.intensities)
    md = np.asarray(fmask_dst, dtype=bool) & surface_dst.valid_mask & np.isfinite(surface_dst.intensities)
    cal_vars: list[float] = []
    d2_lat_corrs: list[float] = []
    for side_lbl, surf_s, mask_s, n_out_xyz in (
        ("A", surface_src, ms, n_hat_out_src_xyz),
        ("B", surface_dst, md, n_hat_out_dst_xyz),
    ):
        if n_out_xyz is None:
            continue
        p_base = surf_s.positions_um
        n_u = np.asarray(n_out_xyz, dtype=np.float64)
        ok_n = mask_s & (np.linalg.norm(n_u, axis=-1) > 0.5)
        if int(np.count_nonzero(ok_n)) < 64:
            continue
        v0, o0, i0, w0 = sample_fn(side_lbl, p_base + (0.5 * pitch) * n_u, ok_n)
        v1, o1, i1, w1 = sample_fn(side_lbl, p_base + (1.5 * pitch) * n_u, ok_n)
        v2, o2, i2, w2 = sample_fn(side_lbl, p_base + (2.5 * pitch) * n_u, ok_n)
        ok3 = o0 & o1 & o2
        if int(np.count_nonzero(ok3)) < 64:
            continue
        d2 = (v0 - 2.0 * v1 + v2) / math.sqrt(6.0)
        v_raw = float(np.var(d2[ok3]))
        fac = _d2_exact_stencil_var_factor(i0, w0, i1, w1, i2, w2, ok3)
        if math.isfinite(v_raw) and fac > 1e-6:
            cal_vars.append(v_raw / fac)
        m_l1 = ok3[:, :-1] & ok3[:, 1:]
        if int(np.count_nonzero(m_l1)) >= 32 and v_raw > 1e-12:
            a0 = d2[:, :-1][m_l1] - float(np.mean(d2[:, :-1][m_l1]))
            a1 = d2[:, 1:][m_l1] - float(np.mean(d2[:, 1:][m_l1]))
            dn = math.sqrt(float(np.dot(a0, a0) * np.dot(a1, a1)))
            if dn > 1e-12:
                d2_lat_corrs.append(float(np.clip(np.dot(a0, a1) / dn, -0.5, 0.98)))

    if not cal_vars:
        return res
    bg_var_cal = float(np.median(cal_vars))
    if d2_lat_corrs:
        r_lat1 = float(np.clip(np.median(d2_lat_corrs), 0.0, 0.95))
        if r_lat1 > 0.25:
            r_lat2 = r_lat1 ** 4
            atten = max(1.0 - (4.0 / 3.0) * r_lat1 + (1.0 / 3.0) * r_lat2, 0.08)
            bg_var_cal = bg_var_cal / atten
    return {
        **res,
        "bg_source": "outward_slab_normal_d2_stencil_calibrated",
        "bg_var": bg_var_cal,
        "bg_std": float(math.sqrt(max(bg_var_cal, 1e-12))),
    }


def _bilinear_sample_station_on_a(
    vals_b: np.ndarray,
    ok_b: np.ndarray,
    ids_b: np.ndarray,
    wts_b: np.ndarray,
    src_uv_um: np.ndarray,
    dst_surf: Any,
    proposal: Any,
    eval_mask_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample destination station `B_k` at proposal-aligned `(u, v)` locations on `A`'s grid (exact stencil)."""
    h_a, w_a = eval_mask_a.shape
    h_b, w_b = ok_b.shape
    k_c = ids_b.shape[-1]
    out_v = np.full((h_a, w_a), np.nan, dtype=np.float64)
    out_ok = np.zeros((h_a, w_a), dtype=bool)
    out_ids = np.full((h_a, w_a, 4 * k_c), -1, dtype=np.int64)
    out_wts = np.zeros((h_a, w_a, 4 * k_c), dtype=np.float64)

    ay, ax = np.where(eval_mask_a)
    if ay.size == 0:
        return out_v, out_ok, out_ids, out_wts
    q_uv = proposal.predict_partner_uv(src_uv_um[ay, ax])
    rr, cc = dst_surf.uv_to_rc(q_uv)
    in_b = (
        np.isfinite(rr) & np.isfinite(cc)
        & (rr >= 0.0) & (rr <= h_b - 1.0 - 1e-12)
        & (cc >= 0.0) & (cc <= w_b - 1.0 - 1e-12)
    )
    if not np.any(in_b):
        return out_v, out_ok, out_ids, out_wts
    ri = np.where(in_b, rr, 0.0)
    ci = np.where(in_b, cc, 0.0)
    r0 = np.floor(np.clip(ri, 0.0, max(h_b - 2.0, 0.0))).astype(np.int64)
    c0 = np.floor(np.clip(ci, 0.0, max(w_b - 2.0, 0.0))).astype(np.int64)
    r1 = np.minimum(r0 + 1, h_b - 1)
    c1 = np.minimum(c0 + 1, w_b - 1)
    fr, fc = np.clip(ri - r0, 0.0, 1.0), np.clip(ci - c0, 0.0, 1.0)
    bw = [(1.0 - fr) * (1.0 - fc), (1.0 - fr) * fc, fr * (1.0 - fc), fr * fc]
    cr = [r0, r0, r1, r1]
    cc_l = [c0, c1, c0, c1]
    ok_all = in_b.copy()
    for bwk, crk, cck in zip(bw, cr, cc_l):
        ok_all &= (bwk <= 1e-12) | ok_b[crk, cck]
    if not np.any(ok_all):
        return out_v, out_ok, out_ids, out_wts

    acc_v = np.zeros(int(np.count_nonzero(ok_all)), dtype=np.float64)
    id_cat = []
    wt_cat = []
    for bwk, crk, cck in zip(bw, cr, cc_l):
        ww = bwk[ok_all]
        rr_k, cc_k = crk[ok_all], cck[ok_all]
        vv_k = np.where(ww > 1e-12, vals_b[rr_k, cc_k], 0.0)
        acc_v += ww * vv_k
        id_cat.append(np.where((ww > 1e-12)[:, None], ids_b[rr_k, cc_k], -1))
        wt_cat.append(np.where((ww > 1e-12)[:, None], wts_b[rr_k, cc_k].astype(np.float64) * ww[:, None], 0.0))

    ya_ok, xa_ok = ay[ok_all], ax[ok_all]
    out_v[ya_ok, xa_ok] = acc_v
    out_ok[ya_ok, xa_ok] = np.isfinite(acc_v)
    out_ids[ya_ok, xa_ok] = np.concatenate(id_cat, axis=-1)
    out_wts[ya_ok, xa_ok] = np.concatenate(wt_cat, axis=-1)
    return out_v, out_ok, out_ids, out_wts


def _diagnose_depth_profile_common_signal(
    cv: Any,
    y_a_list: Sequence[np.ndarray],
    ids_a_list: Sequence[np.ndarray],
    wts_a_list: Sequence[np.ndarray],
    y_b_list: Sequence[np.ndarray],
    ok_b_list: Sequence[np.ndarray],
    ids_b_list: Sequence[np.ndarray],
    wts_b_list: Sequence[np.ndarray],
    sep_norm_src_vx: np.ndarray,
    delta_s_list: Sequence[np.ndarray],
    delta_d_list: Sequence[np.ndarray],
    ma_list: Sequence[np.ndarray],
    mb_list: Sequence[np.ndarray],
    src_surf: Any,
    dst_surf: Any,
    proposal: Any,
    orig_elig_mask: np.ndarray,
    bg_var: float,
    lambda_par_vx: float,
) -> dict[str, Any]:
    """Run exact stencil-calibrated odd/even profile diagnostics & profile-likelihood mixing fit!"""
    cfg = FROZEN_ROUND10_8_CONFIG
    sig_sm = float(cfg["m3_profile_smooth_sigma_px"])
    n_st = len(y_a_list)
    common_m = np.asarray(orig_elig_mask, dtype=bool).copy()
    E_list: list[np.ndarray] = []
    O_list: list[np.ndarray] = []
    nu_pix_list: list[np.ndarray] = []
    sig2_e_list: list[float] = []
    sig2_o_list: list[float] = []
    yb_ids_list: list[np.ndarray] = []
    yb_wts_list: list[np.ndarray] = []

    for k in range(n_st):
        yb_a, ok_ba, ids_ba, wts_ba = _bilinear_sample_station_on_a(
            y_b_list[k], ok_b_list[k] & mb_list[k], ids_b_list[k], wts_b_list[k],
            src_surf.uv_coords_um, dst_surf, proposal, orig_elig_mask & ma_list[k],
        )
        m_k = orig_elig_mask & ma_list[k] & ok_ba & np.isfinite(y_a_list[k]) & np.isfinite(yb_a)
        common_m &= m_k
        E_list.append(0.5 * (yb_a + y_a_list[k]))
        O_list.append(0.5 * (yb_a - y_a_list[k]))
        yb_ids_list.append(ids_ba)
        yb_wts_list.append(wts_ba)
        # Local half-separation nu_k(u, v) = 0.5 * (sep_norm + delta_s_k + delta_d_k_approx)
        nu_pix_list.append(0.5 * np.where(np.isfinite(sep_norm_src_vx), sep_norm_src_vx, 0.85) + 0.5 * (delta_s_list[k] + delta_s_list[k]))

    n_common = int(np.count_nonzero(common_m))
    if n_common < int(cfg["m3_min_joint_pixels"]):
        return {"valid": False, "reason": "PROFILE_INSUFFICIENT_COMMON_LANDMARKS", "n_common": n_common}

    # Interior-safe normalized 2D Gaussian smoothing across `common_m`
    den_sm = np.maximum(ndi.gaussian_filter(common_m.astype(np.float64), sigma=sig_sm, mode="constant", cval=0.0), 1e-12)
    z_even = np.empty(n_st, dtype=np.float64)
    z_odd = np.empty(n_st, dtype=np.float64)
    Os_vecs = []
    Es_vecs = []
    nu_vecs = []
    for k in range(n_st):
        ek_clean = np.where(common_m, E_list[k], 0.0)
        ok_clean = np.where(common_m, O_list[k], 0.0)
        ek_sm = ndi.gaussian_filter(ek_clean, sigma=sig_sm, mode="constant", cval=0.0) / den_sm
        ok_sm = ndi.gaussian_filter(ok_clean, sigma=sig_sm, mode="constant", cval=0.0) / den_sm
        s2_e, s2_o = _exact_stencil_pair_noise_var(
            ids_a_list[k], wts_a_list[k], yb_ids_list[k], yb_wts_list[k],
            common_m, bg_var, sig_sm, lambda_par_vx=lambda_par_vx,
        )
        sig2_e_list.append(s2_e)
        sig2_o_list.append(s2_o)
        e_v = ek_sm[common_m]
        o_v = ok_sm[common_m]
        Es_vecs.append(e_v)
        Os_vecs.append(o_v)
        nu_vecs.append(nu_pix_list[k][common_m])
        z_even[k] = float(np.var(e_v)) / s2_e
        z_odd[k] = float(np.var(o_v)) / s2_o

    Es_mat = np.stack(Es_vecs, axis=0)  # (n_st, K)
    Os_mat = np.stack(Os_vecs, axis=0)
    nu_mat = np.stack(nu_vecs, axis=0)
    s2e_arr = np.asarray(sig2_e_list, dtype=np.float64)
    s2o_arr = np.asarray(sig2_o_list, dtype=np.float64)

    # Check 1: Non-monotone outward odd collapse (catches `copied_mean`, `copy_A`, `copy_B` even at M = 1!)
    nonmonotone_odd_collapse = bool(
        (z_odd[0] > float(cfg["m3_profile_odd_sig_z_thr"]))
        and (z_odd[1] < float(cfg["m3_profile_odd_collapse_ratio"]) * z_odd[0])
        and (z_even[1] > float(cfg["m3_profile_even_persist_z_thr"]))
    )

    # Check 2: Even-mode non-constancy across depth (catches `copy_A`, `copy_B`, third-layer drift!)
    wt_e = 1.0 / s2e_arr
    e_mean = (wt_e @ Es_mat) / float(np.sum(wt_e))
    chi2_e = float(np.mean(((Es_mat - e_mean[None, :]) ** 2) * wt_e[:, None]))
    dof_fac = max((n_st - 1.0) / n_st, 0.25)
    gof_even = chi2_e / dof_fac
    even_nonconstant = bool(gof_even > float(cfg["m3_profile_gof_ratio_max"]))

    # Check 3: Profile GLS over `w_grid` on smoothed odd mode `O_sm[0..M]` (NO hardcoded width cutoff!)
    w_grid = np.asarray(PROFILE_W_GRID_10_8, dtype=np.float64)
    wt_o = 1.0 / s2o_arr
    chi2_w = np.empty(w_grid.size, dtype=np.float64)
    for wi, w_val in enumerate(w_grid):
        G_w = np.tanh(nu_mat / (2.0 * float(w_val)))
        num_d = np.sum(wt_o[:, None] * G_w * Os_mat, axis=0)
        den_d = np.maximum(np.sum(wt_o[:, None] * G_w * G_w, axis=0), 1e-12)
        D_hat = num_d / den_d
        res = Os_mat - G_w * D_hat[None, :]
        chi2_w[wi] = float(np.mean((res ** 2) * wt_o[:, None]))
    best_i = int(np.argmin(chi2_w))
    w_hat = float(w_grid[best_i])
    gof_odd = float(chi2_w[best_i]) / dof_fac
    odd_model_mismatch = bool((n_st >= 3) and (gof_odd > float(cfg["m3_profile_gof_ratio_max"])))

    # Conservative profile-likelihood admissible mixing set W_adm = [w_lo, w_hat, w_hi]
    n_eff_prof = max(float(n_common) / (2.0 * math.pi * sig_sm * sig_sm), 4.0)
    tol_chi2 = float(cfg["m3_profile_adm_rss_z_mult"]) * math.sqrt(2.0 / max(n_eff_prof * max(n_st - 1, 1), 4.0))
    adm_idx = np.where(chi2_w <= chi2_w[best_i] + tol_chi2)[0]
    w_lo = float(w_grid[int(adm_idx.min())])
    w_hi = float(w_grid[int(adm_idx.max())])

    # Pure-even check: if NO station shows significant odd differential texture above noise
    pure_even_no_diff = bool(float(np.max(z_odd)) <= float(cfg["m3_profile_odd_sig_z_thr"]))

    # Mean outer station half-separations `nu_1..nu_M` for single-side bleed-cancellation weights
    nu_out_means = np.array([float(np.mean(nu_mat[k])) for k in range(1, n_st)], dtype=np.float64)

    return {
        "valid": True,
        "n_stations_total": n_st,
        "n_outer_stations": n_st - 1,
        "n_common_landmarks": n_common,
        "nu_outer_means_vx": [round(float(x), 4) for x in nu_out_means],
        "z_even": [round(float(x), 4) for x in z_even],
        "z_odd": [round(float(x), 4) for x in z_odd],
        "gof_even": round(gof_even, 4),
        "gof_odd": round(gof_odd, 4),
        "w_lo": w_lo,
        "w_hat": w_hat,
        "w_hi": w_hi,
        "nonmonotone_odd_collapse": nonmonotone_odd_collapse,
        "even_nonconstant": even_nonconstant,
        "odd_model_mismatch": odd_model_mismatch,
        "pure_even_no_diff": pure_even_no_diff,
        "nu_out_means_arr": nu_out_means,
    }


def _evaluate_m3_profile_inner_on_demixed(
    cv: Any,
    s_src_demix: Any,
    s_dst_demix: Any,
    ma_use: np.ndarray,
    mb_use: np.ndarray,
    target_mask: np.ndarray,
    proposal: Any,
    frozen_lm: Mapping[str, Any],
    direct_sign_src: np.ndarray,
    *,
    surrogate_seed: int,
    n_null: int,
    est_normal_sigma_vx: float,
    lambda_par_vx: float,
    fixed_dog_fields: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    fixed_raw_fields: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    run_null: bool = True,
) -> dict[str, Any]:
    """Run common-coordinate dual-channel fit + optional unified 3D operator null on de-mixed outer surfaces."""
    fit = _compute_common_coord_dual_channel_fit_and_ci_v108(
        cv, s_src_demix, s_dst_demix, target_mask, proposal, ma_use, mb_use, frozen_lm,
        ci_seed=int(surrogate_seed), direct_sign_src=direct_sign_src,
        fixed_dog_fields=fixed_dog_fields, fixed_raw_fields=fixed_raw_fields,
    )
    if not fit.get("valid", False):
        return {"fit": fit, "op_out": None, "mc_out": compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=0.05)}
    if not run_null:
        return {"fit": fit, "op_out": None, "mc_out": None}
    op_out = compute_unified_surface_chart_3d_operator_null_v108(
        cv, s_src_demix, s_dst_demix, proposal, ma_use, mb_use, fit["dog_surf"],
        raw_surf=fit["raw_surf"],
        uv_origin_phys=frozen_lm["uv_origin_phys"],
        uv_scale_phys=frozen_lm["uv_scale_phys"],
        surrogate_seed=int(surrogate_seed), n_surrogates=int(n_null),
        normal_psf_sigma_vx=float(est_normal_sigma_vx),
        lateral_extra_sigma_vx=float(lambda_par_vx),
        run_dual_channel=True,
    )
    mc_out = (
        compute_mc_tail_and_uncertainty(float(fit["t_joint_obs"]), op_out["null_t_joint_arr"], alpha=float(FROZEN_ROUND10_8_CONFIG["alpha_null"]))
        if op_out.get("valid", False)
        else compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=float(FROZEN_ROUND10_8_CONFIG["alpha_null"]))
    )
    return {"fit": fit, "op_out": op_out, "mc_out": mc_out}


def evaluate_m3_profile_shadow_v108(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_8,
    frozen_weights_for_mask_only: Optional[Mapping[str, Any]] = None,
    fixed_dog_fields_for_mask_only: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    fixed_raw_fields_for_mask_only: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> dict[str, Any]:
    """Upgraded Shadow-Mode `M3` Outward-Profile Verifier (`Round 10.8`).

    NO `truth_err_map` parameter (strict inference/truth separation!).
    Records full original-denominator counts, ALL independent `failure_flags`, direct-vs-halo
    sign audit, cumulative outward ray stop (no third-sheet re-entry!), stencil-calibrated
    odd/even profile diagnostics, admissible mixing envelope `[w_lo, w_hat, w_hi]`, single-side
    asymptotic bleed-cancellation (`0` central voxels, `0` cross-side voxels), and exact `mask_only`
    execution when `frozen_weights_for_mask_only` & `fixed_*_fields_for_mask_only` are provided!
    """
    cv = load_coscientist_verifier_readonly()
    cfg = FROZEN_ROUND10_8_CONFIG
    pitch = float(vol_sampler["pitch_um"])
    vol_shape = vol_sampler["vol_shape_zyx"]
    sample_fn = vol_sampler["sample_fn"]
    tissue_tau = vol_sampler.get("tissue_tau")
    min_j = int(cfg["m3_min_joint_pixels"])
    alpha = float(cfg["alpha_null"])
    is_mask_only = frozen_weights_for_mask_only is not None

    fmask_s = surface_src_d0.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src_d0.valid_mask)
    fmask_d = surface_dst_d0.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst_d0.valid_mask)

    # 1. FREEZE pre-depth observable landmark IDs ONCE (NO `M 2107` fallback, NO depth masks!)
    frozen_lm = freeze_original_observable_landmarks(surface_src_d0, surface_dst_d0, target_mask, proposal)
    orig_elig = frozen_lm["orig_eligible_mask_2d"]
    n_orig = int(frozen_lm["n_original_eligible"])
    n_target_raw = int(frozen_lm["n_target_raw"])

    def _emit_abstain(reason: str, flags: Sequence[str], stage_counts: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
        n_fit = int(stage_counts.get("n_final_fitted", 0))
        lost_f = round(float(max(0, n_orig - n_fit) / max(n_orig, 1)), 6) if n_orig > 0 else 1.0
        rec = {
            "method": "exp108_m3_profile_shadow",
            "arm_available": True,
            "verdict": "ABSTAIN",
            "reason": reason,
            "failure_flags": sorted(set(flags)),
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_estimate_extrapolated_full_orig_um": None,
            "is_extrapolated_across_missing_landmarks": True,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "point_naturally_inside_unclamped_ci": None,
            "winning_channel": None,
            "winning_model": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "t_joint_obs": None,
            "voter_count_at_proposal": int(stage_counts.get("n_ov0", 0)),
            "n_eff": None,
            "peak_censored": False,
            "outward_mode": None,
            "selected_depth_sha256": None,
            "outward_footprint_sha256": None,
            "n_vox_raw_shared_out": None,
            "n_target_raw": n_target_raw,
            "n_original_eligible": n_orig,
            "n_direct_sign_kept": int(stage_counts.get("n_direct_sign_kept", 0)),
            "n_outer_sampled_kept": int(stage_counts.get("n_outer_sampled_kept", 0)),
            "n_ray_continuity_kept": int(stage_counts.get("n_ray_continuity_kept", 0)),
            "n_channel_eval_kept": int(stage_counts.get("n_channel_eval_kept", 0)),
            "n_final_fitted": n_fit,
            "lost_from_original_frac": lost_f,
            "n_many_to_one_sign_conflicts_dst": int(stage_counts.get("n_many_to_one_conflicts_dst", 0)),
            "n_halo_only_src": int(stage_counts.get("n_halo_only_src", 0)),
            "halo_dog_weight_fraction_on_voters": None,
            "p_out_op_null": None,
            "p_out_op_null_mc_upper95": None,
            "op_null_exceedances": None,
            "op_null_n_draws": 0,
            "phase_gate_n_draws": 0,
            "op_null_t_joint_q95": None,
            "profile_summary": None,
            "surrogate_seed": int(surrogate_seed),
            "central_fallback_used": False,
            "is_mask_only": bool(is_mask_only),
        }
        rec.update(extra)
        return rec

    if n_orig < min_j:
        return _emit_abstain("ABSTAIN_ORIGINAL_ELIGIBLE_LT64", ["ORIGINAL_ELIGIBLE_LT64"], {})

    # 2. Direct partner sign evidence vs bounded filter halo (Repair B!)
    signs = compute_direct_and_halo_outward_signs(
        surface_src_d0, surface_dst_d0, fmask_s, fmask_d, proposal, pitch_um=pitch
    )
    direct_src = signs["direct_sign_src"]
    direct_dst = signs["direct_sign_dst"]
    ctx_src = signs["sign_ctx_src"]
    ctx_dst = signs["sign_ctx_dst"]
    n_out_s = signs["n_out_src_xyz"]
    n_out_d = signs["n_out_dst_xyz"]
    sep_s_vx = signs["sep_norm_src_vx"]
    sep_d_vx = signs["sep_norm_dst_vx"]
    n_direct_orig = int(np.count_nonzero(direct_src & orig_elig))
    sc_base: dict[str, Any] = {
        "n_direct_sign_kept": n_direct_orig,
        "n_many_to_one_conflicts_dst": signs["n_many_to_one_conflicts_dst"],
        "n_halo_only_src": signs["n_halo_only_src"],
    }
    if n_direct_orig < min_j or int(np.count_nonzero(direct_dst)) < min_j:
        return _emit_abstain("ABSTAIN_OUTWARD_INSUFFICIENT_DIRECT_SIGN_PAIRS", ["INSUFFICIENT_DIRECT_SIGN"], sc_base)

    # 3. Non-oracle defensible 3D background & smoothness estimation
    nuis = _estimate_defensible_3d_nuisances_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, ctx_src, ctx_dst,
        n_hat_out_src_xyz=n_out_s, n_hat_out_dst_xyz=n_out_d,
    )
    if not nuis.get("valid", False):
        return _emit_abstain(str(nuis.get("reason", "ABSTAIN_NO_DEFENSIBLE_BACKGROUND_ESTIMATE")), ["NO_DEFENSIBLE_BACKGROUND"], sc_base, nuisance_audit=nuis)
    bg_var = float(nuis["bg_var"])
    bg_std = float(nuis["bg_std"])
    lam_par = float(nuis["lambda_parallel_vx"])
    sig_n_est = float(nuis["est_normal_sigma_vx"])

    # 4. Station 1: primary disjoint outer depth (`D_target = 3.50 vx`, NO depth search!)
    d_target_vx = float(cfg["m3_target_total_sep_vx"])
    max_step_vx = float(cfg["m3_max_outward_step_vx"])
    delta_s1 = np.where(ctx_src, np.maximum(0.0, 0.5 * (d_target_vx - np.where(ctx_src, sep_s_vx, d_target_vx))), np.nan)
    delta_d1 = np.where(ctx_dst, np.maximum(0.0, 0.5 * (d_target_vx - np.where(ctx_dst, sep_d_vx, d_target_vx))), np.nan)
    feas_s1 = ctx_src & np.isfinite(delta_s1) & (delta_s1 <= max_step_vx)
    feas_d1 = ctx_dst & np.isfinite(delta_d1) & (delta_d1 <= max_step_vx)
    need_sh_s = feas_s1 & (delta_s1 > 1e-4)
    need_sh_d = feas_d1 & (delta_d1 > 1e-4)

    # Sample station 0 (d=0), midpoint (0.5*d1), and station 1 (d1) via the EXACT same ray sampler!
    ys_0, ok_s0, ids_s0, wts_s0 = sample_fn("A", surface_src_d0.positions_um, feas_s1)
    yd_0, ok_d0, ids_d0, wts_d0 = sample_fn("B", surface_dst_d0.positions_um, feas_d1)
    pos_s_mid = surface_src_d0.positions_um + (0.5 * np.where(feas_s1, delta_s1, 0.0) * pitch)[..., None] * n_out_s
    pos_s_1 = surface_src_d0.positions_um + (1.0 * np.where(feas_s1, delta_s1, 0.0) * pitch)[..., None] * n_out_s
    pos_d_mid = surface_dst_d0.positions_um + (0.5 * np.where(feas_d1, delta_d1, 0.0) * pitch)[..., None] * n_out_d
    pos_d_1 = surface_dst_d0.positions_um + (1.0 * np.where(feas_d1, delta_d1, 0.0) * pitch)[..., None] * n_out_d

    ys_m1, ok_sm1, _, _ = sample_fn("A", pos_s_mid, feas_s1)
    ys_1, ok_s1, ids_s1, wts_s1 = sample_fn("A", pos_s_1, feas_s1)
    yd_m1, ok_dm1, _, _ = sample_fn("B", pos_d_mid, feas_d1)
    yd_1, ok_d1, ids_d1, wts_d1 = sample_fn("B", pos_d_1, feas_d1)

    ma_1 = feas_s1 & ok_s0 & ok_sm1 & ok_s1
    mb_1 = feas_d1 & ok_d0 & ok_dm1 & ok_d1
    sc_base["n_outer_sampled_kept"] = int(np.count_nonzero(ma_1 & direct_src & orig_elig))

    # Strict voxel disjointness (outer A vs outer B AND shifted outer vs opposite central!)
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

    # Cumulative ray-continuity filter (prevents re-entry across air trough into third sheet!)
    def _step_ray_filter(
        y0: np.ndarray, ym: np.ndarray, y1: np.ndarray, m_in: np.ndarray, need_sh: np.ndarray
    ) -> Tuple[np.ndarray, dict[str, int]]:
        m_c = m_in.copy()
        sh_m = m_c & need_sh
        diag = {"shifted_in": int(np.count_nonzero(sh_m)), "trough_rej": 0, "void_thin_rej": 0, "coh_rej": 0}
        if not np.any(sh_m):
            return m_c, diag
        _, b0, _ = _local_window_stats_2d(y0, m_c, win_size=3)
        _, bm, _ = _local_window_stats_2d(ym, m_c, win_size=3)
        _, b1, _ = _local_window_stats_2d(y1, m_c, win_size=3)
        trough = sh_m & (bm < np.minimum(b0, b1) - float(cfg["m3_ray_trough_sigma_mult"]) * bg_std)
        if tissue_tau is not None:
            trough |= sh_m & ((bm < float(tissue_tau)) | (b1 < float(tissue_tau)))
        diag["trough_rej"] = int(np.count_nonzero(trough))
        m_c &= ~trough
        sh_m = m_c & need_sh
        _, _, v0l = _local_window_stats_2d(y0, m_c, win_size=7)
        cnt1, _, v1l = _local_window_stats_2d(y1, m_c, win_size=7)
        sdr = np.sqrt(v1l / np.maximum(v0l, 1e-12))
        void_th = sh_m & ((cnt1 < 12.0) | (v1l < float(cfg["m3_local_var_snr_floor"]) * bg_var) | (sdr < float(cfg["m3_local_sd_ratio_floor"])))
        diag["void_thin_rej"] = int(np.count_nonzero(void_th))
        m_c &= ~void_th
        sh_m = m_c & need_sh
        r0m, _ = _local_window_corr_2d(y0, ym, m_c, win_size=9)
        rm1, _ = _local_window_corr_2d(ym, y1, m_c, win_size=9)
        bad_c = sh_m & ((~np.isfinite(r0m)) | (~np.isfinite(rm1)) | (r0m < float(cfg["m3_local_step_corr_floor"])) | (rm1 < float(cfg["m3_local_step_corr_floor"])))
        diag["coh_rej"] = int(np.count_nonzero(bad_c))
        m_c &= ~bad_c
        return m_c, diag

    ma_1, rdiag_a1 = _step_ray_filter(ys_0, ys_m1, ys_1, ma_1, need_sh_s)
    mb_1, rdiag_b1 = _step_ray_filter(yd_0, yd_m1, yd_1, mb_1, need_sh_d)
    n_ray1_orig = int(np.count_nonzero(ma_1 & direct_src & orig_elig))
    sc_base["n_ray_continuity_kept"] = n_ray1_orig

    # Hard pre-depth loss check BEFORE any further modeling!
    depth_hash = hash_bytes_sha256(
        np.round(np.where(feas_s1, delta_s1, -1.0), 4).tobytes()
        + b"|"
        + np.round(np.where(feas_d1, delta_d1, -1.0), 4).tobytes()
    )
    if (1.0 - n_ray1_orig / max(n_orig, 1)) > float(cfg["m3_max_lost_fit_coverage_frac"]):
        return _emit_abstain(
            "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS",
            ["EXCESSIVE_ORIGINAL_LANDMARK_LOSS"],
            sc_base,
            selected_depth_sha256=depth_hash,
            ray_diag_a=rdiag_a1,
            ray_diag_b=rdiag_b1,
            nuisance_audit=nuis,
        )

    # Side-level shifted self-coherence (Raw AND DoG) on station 1!
    def _cert_side_s1(y0: np.ndarray, ym: np.ndarray, y1: np.ndarray, m_o: np.ndarray, need_sh: np.ndarray, sp_um: float) -> Tuple[bool, str, dict[str, Any]]:
        sh_ok = m_o & need_sh
        n_sh = int(np.count_nonzero(sh_ok))
        if n_sh == 0:
            return True, "NO_SHIFTED_PIXELS", {"n_shifted": 0}
        if n_sh < 32:
            return False, "TOO_FEW_SHIFTED_PIXELS", {"n_shifted": n_sh}
        d0, v0d = compute_mask_normalized_dog_2d(y0, m_o, sp_um)
        dm, vmd = compute_mask_normalized_dog_2d(ym, m_o, sp_um)
        d1, v1d = compute_mask_normalized_dog_2d(y1, m_o, sp_um)
        dm_ok = sh_ok & v0d & vmd & v1d
        if int(np.count_nonzero(dm_ok)) < 32:
            return False, "DOG_SHIFTED_MASK_LT32", {"n_shifted": n_sh}

        def _r(a_m: np.ndarray, b_m: np.ndarray, mk: np.ndarray) -> float:
            val = float(cv.masked_zncc(a_m, b_m, mk)[0])
            return val if math.isfinite(val) else -1.0

        rr01, rr0m, rrm1 = _r(y0, y1, sh_ok), _r(y0, ym, sh_ok), _r(ym, y1, sh_ok)
        rd01, rd0m, rdm1 = _r(d0, d1, dm_ok), _r(d0, dm, dm_ok), _r(dm, d1, dm_ok)
        v0_v, v1_v = float(np.var(y0[sh_ok])), float(np.var(y1[sh_ok]))
        snr_o = v1_v / max(bg_var, 1e-12)
        sd_rat = math.sqrt(max(v1_v, 0.0) / max(v0_v, 1e-12))
        st = {
            "n_shifted": n_sh, "r_raw_01": round(rr01, 4), "r_raw_0m": round(rr0m, 4), "r_raw_m1": round(rrm1, 4),
            "r_dog_01": round(rd01, 4), "r_dog_0m": round(rd0m, 4), "r_dog_m1": round(rdm1, 4),
            "snr_out": round(snr_o, 4), "sd_ratio": round(sd_rat, 4),
        }
        if snr_o < float(cfg["m3_min_out_snr"]) or sd_rat < float(cfg["m3_min_out_sd_ratio"]):
            return False, "OUTWARD_THIN_OR_LOW_SNR", st
        if min(rr01, rr0m, rrm1) < float(cfg["m3_min_self_coh_raw"]):
            return False, "OUTWARD_LOW_RAW_SELF_COHERENCE", st
        if min(rd01, rd0m, rdm1) < float(cfg["m3_min_self_coh_dog"]):
            return False, "OUTWARD_LOW_DOG_SELF_COHERENCE", st
        return True, "OK", st

    coh_ok_a, coh_rsn_a, coh_stat_a = _cert_side_s1(ys_0, ys_m1, ys_1, ma_1, need_sh_s, float(surface_src_d0.sample_pitch_um))
    coh_ok_b, coh_rsn_b, coh_stat_b = _cert_side_s1(yd_0, yd_m1, yd_1, mb_1, need_sh_d, float(surface_dst_d0.sample_pitch_um))
    used_shifted = bool((coh_ok_a and coh_ok_b) and (np.any(ma_1 & need_sh_s) or np.any(mb_1 & need_sh_d)))
    if coh_ok_a and coh_ok_b:
        ma_s1, mb_s1 = ma_1.copy(), mb_1.copy()
        outward_mode = "outward_profile_certified" if used_shifted else "natural_disjoint"
    else:
        ma_s1 = ma_1 & (~need_sh_s)
        mb_s1 = mb_1 & (~need_sh_d)
        outward_mode = "natural_disjoint_only"

    n_s1_orig = int(np.count_nonzero(ma_s1 & direct_src & orig_elig))
    # Symmetric joint station-1 survival check (catches dst-side clipping symmetrically with src-side clipping!)
    _, ok_b1_on_a_chk, _, _ = _bilinear_sample_station_on_a(
        yd_1, ok_d1 & mb_s1, ids_d1, wts_d1, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_elig & ma_s1 & direct_src
    )
    n_s1_joint_orig = int(np.count_nonzero(ok_b1_on_a_chk))
    if (
        n_s1_orig < min_j
        or n_s1_joint_orig < min_j
        or int(np.count_nonzero(mb_s1)) < min_j
        or (1.0 - n_s1_orig / max(n_orig, 1)) > float(cfg["m3_max_lost_fit_coverage_frac"])
        or (1.0 - n_s1_joint_orig / max(n_orig, 1)) > float(cfg["m3_max_lost_fit_coverage_frac"])
    ):
        fl = ["OUTWARD_CONTINUITY_FAILED"] if not (coh_ok_a and coh_ok_b) else []
        if (1.0 - min(n_s1_orig, n_s1_joint_orig) / max(n_orig, 1)) > float(cfg["m3_max_lost_fit_coverage_frac"]):
            fl.append("EXCESSIVE_ORIGINAL_LANDMARK_LOSS")
        return _emit_abstain(
            f"ABSTAIN_OUTWARD_CONTINUITY_FAILED_{coh_rsn_a}__{coh_rsn_b}" if fl and "OUTWARD_CONTINUITY_FAILED" in fl else "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS",
            fl or ["INSUFFICIENT_SURVIVING_SUPPORT"],
            {**sc_base, "n_ray_continuity_kept": n_s1_joint_orig},
            outward_mode=outward_mode,
            selected_depth_sha256=depth_hash,
            coh_stat_a=coh_stat_a,
            coh_stat_b=coh_stat_b,
            nuisance_audit=nuis,
        )

    # 5. Sample deeper cumulative outer stations `m = 2, 3, 4` (spaced 1.0 vx outward!)
    #    CUMULATIVE STOP: once a ray hits trough/void/low-corr at sub-step m, it stays terminated!
    y_a_list = [ys_0, ys_1]
    ids_a_list = [ids_s0, ids_s1]
    wts_a_list = [wts_s0, wts_s1]
    ma_list = [ma_s1, ma_s1]
    y_b_list = [yd_0, yd_1]
    ok_b_list = [ok_d0, ok_d1]
    ids_b_list = [ids_d0, ids_d1]
    wts_b_list = [wts_d0, wts_d1]
    mb_list = [mb_s1, mb_s1]
    ds_list = [np.zeros_like(delta_s1), np.where(feas_s1, delta_s1, 0.0)]
    dd_list = [np.zeros_like(delta_d1), np.where(feas_d1, delta_d1, 0.0)]

    step_ext = float(cfg["m3_outer_station_step_vx"])
    min_surv_frac = float(cfg["m3_min_station_survival_frac"])
    prev_ds, prev_dd = ds_list[-1], dd_list[-1]
    prev_ma, prev_mb = ma_list[-1], mb_list[-1]
    prev_ya, prev_yb = y_a_list[-1], y_b_list[-1]
    max_extra = int(frozen_weights_for_mask_only["n_outer_stations"] - 1) if is_mask_only else int(cfg["m3_max_extra_outer_stations"])

    for m_ext in range(1, max_extra + 1):
        cur_ds = prev_ds + step_ext
        cur_dd = prev_dd + step_ext
        mid_ds = prev_ds + 0.5 * step_ext
        mid_dd = prev_dd + 0.5 * step_ext
        pm_a = surface_src_d0.positions_um + (mid_ds * pitch)[..., None] * n_out_s
        p1_a = surface_src_d0.positions_um + (cur_ds * pitch)[..., None] * n_out_s
        pm_b = surface_dst_d0.positions_um + (mid_dd * pitch)[..., None] * n_out_d
        p1_b = surface_dst_d0.positions_um + (cur_dd * pitch)[..., None] * n_out_d

        ym_a, om_a, _, _ = sample_fn("A", pm_a, prev_ma)
        y1_a, o1_a, i1_a, w1_a = sample_fn("A", p1_a, prev_ma)
        ym_b, om_b, _, _ = sample_fn("B", pm_b, prev_mb)
        y1_b, o1_b, i1_b, w1_b = sample_fn("B", p1_b, prev_mb)

        ma_c = prev_ma & om_a & o1_a
        mb_c = prev_mb & om_b & o1_b
        # Cumulative stop via trough/void/SNR/step-corr!
        ma_c, _ = _step_ray_filter(prev_ya, ym_a, y1_a, ma_c, ma_c)
        mb_c, _ = _step_ray_filter(prev_yb, ym_b, y1_b, mb_c, mb_c)

        # Enforce zero raw voxel overlap vs opposite central & outer stations!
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

        # Keep station only if >= 50% of ORIGINAL eligible landmarks retain joint proposal-aligned coverage!
        _, ok_bk_on_a, _, _ = _bilinear_sample_station_on_a(
            y1_b, o1_b & mb_c, i1_b, w1_b, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_elig & ma_c & direct_src
        )
        n_ok_k = int(np.count_nonzero(ok_bk_on_a))
        if (not is_mask_only) and (n_ok_k / max(n_orig, 1)) < min_surv_frac:
            break
        if is_mask_only and n_ok_k < min_j:
            break

        y_a_list.append(y1_a)
        ids_a_list.append(i1_a)
        wts_a_list.append(w1_a)
        ma_list.append(ma_c)
        y_b_list.append(y1_b)
        ok_b_list.append(o1_b)
        ids_b_list.append(i1_b)
        wts_b_list.append(w1_b)
        mb_list.append(mb_c)
        ds_list.append(cur_ds)
        dd_list.append(cur_dd)
        prev_ds, prev_dd, prev_ma, prev_mb, prev_ya, prev_yb = cur_ds, cur_dd, ma_c, mb_c, y1_a, y1_b

    n_outer_st = len(y_a_list) - 1
    if is_mask_only and n_outer_st != int(frozen_weights_for_mask_only["n_outer_stations"]):
        return _emit_abstain("ABSTAIN_MASK_ONLY_STATION_LOSS", ["MASK_ONLY_STATION_LOSS"], sc_base, outward_mode=outward_mode)

    # Common masks across all retained outer stations `1..M`
    ma_use = ma_list[1].copy()
    mb_use = mb_list[1].copy()
    for k in range(2, len(ma_list)):
        ma_use &= ma_list[k]
        mb_use &= mb_list[k]

    # 6. Full-profile stencil-calibrated common-signal diagnostics (skipped in mask_only, using frozen weights!)
    flags: list[str] = []
    if is_mask_only:
        prof = {"valid": True, "n_outer_stations": n_outer_st, "mode": "frozen_mask_only"}
        c_hat = np.asarray(frozen_weights_for_mask_only["c_hat"], dtype=np.float64)
        vif_hat = float(np.sum(c_hat * c_hat))
        w_f_mo = frozen_weights_for_mask_only.get("w_hat")
        w_env_list = [] if w_f_mo is None else [float(w_f_mo)]
        ident_assumption = "frozen_full_data_weights_mask_only"
        pure_even = bool(frozen_weights_for_mask_only.get("pure_even_no_diff", False))
    else:
        prof = _diagnose_depth_profile_common_signal(
            cv, y_a_list, ids_a_list, wts_a_list, y_b_list, ok_b_list, ids_b_list, wts_b_list,
            sep_s_vx, ds_list, dd_list, ma_list, mb_list, surface_src_d0, surface_dst_d0,
            proposal, orig_elig & direct_src, bg_var, lam_par,
        )
        if not prof.get("valid", False):
            return _emit_abstain(
                "ABSTAIN_PROFILE_INSUFFICIENT_COMMON_LANDMARKS",
                ["PROFILE_INSUFFICIENT_COMMON_LANDMARKS"],
                sc_base,
                outward_mode=outward_mode,
                selected_depth_sha256=depth_hash,
                profile_summary=prof,
                nuisance_audit=nuis,
            )
        if prof["nonmonotone_odd_collapse"]:
            flags.append("PROFILE_NONMONOTONE_ODD_COLLAPSE")
        if prof["even_nonconstant"]:
            flags.append("PROFILE_EVEN_NONCONSTANT")
        if prof["odd_model_mismatch"]:
            flags.append("PROFILE_ODD_MODEL_MISMATCH")
        pure_even = bool(prof["pure_even_no_diff"])
        if pure_even:
            c_hat = np.full(n_outer_st, 1.0 / n_outer_st, dtype=np.float64)
            vif_hat = float(np.sum(c_hat * c_hat))
            w_env_list = []
            ident_assumption = "bounded_transition_scale_le_observed_span_or_single_coherent_texture"
        elif n_outer_st == 1:
            z_e1 = float(prof["z_even"][1])
            z_o1 = float(prof["z_odd"][1])
            if z_o1 / max(z_e1, 1.0) < float(cfg["m3_single_outer_min_odd_even_ratio"]):
                flags.append("SINGLE_OUTER_DEPTH_COMMON_SIGNAL_DOMINATED")
            c_hat = np.array([1.0], dtype=np.float64)
            vif_hat = 1.0
            w_env_list = []
            ident_assumption = "single_outer_station_sharp_transition_assumption"
        else:
            nu_out_arr = prof["nu_out_means_arr"]
            w_lo, w_hat, w_hi = float(prof["w_lo"]), float(prof["w_hat"]), float(prof["w_hi"])
            c_hat, vif_hat = _single_side_demix_weights(nu_out_arr, w_hat)
            if c_hat is None or vif_hat > float(cfg["m3_demix_max_vif_for_identifiable"]):
                flags.append("ADMISSIBLE_SHARED_MIXING_UNIDENTIFIABLE")
                c_hat = np.full(n_outer_st, 1.0 / n_outer_st, dtype=np.float64)
                vif_hat = float(np.sum(c_hat * c_hat))
                w_env_list = []
            else:
                # Check conservative upper admissible width w_hi for identifiability!
                c_hi, vif_hi = _single_side_demix_weights(nu_out_arr, w_hi)
                if c_hi is None or vif_hi > float(cfg["m3_demix_max_vif_for_identifiable"]):
                    flags.append("ADMISSIBLE_HIGH_W_MIXING_NOT_EXCLUDED")
                w_env_list = sorted({w_lo, w_hat, w_hi})
            ident_assumption = "monotone_two_layer_transition_within_observed_depth_span"

    # Build de-mixed single-side outer surfaces (STRICTLY 0 central voxels & 0 cross-side voxels!)
    def _build_demix_surfaces(coeffs: np.ndarray) -> Tuple[Any, Any, np.ndarray, np.ndarray]:
        la = np.zeros_like(ys_1)
        lb = np.zeros_like(yd_1)
        for m_i in range(n_outer_st):
            cm = float(coeffs[m_i])
            la += cm * np.where(ma_use, y_a_list[m_i + 1], 0.0)
            lb += cm * np.where(mb_use, y_b_list[m_i + 1], 0.0)
        fp_ad = _combine_multi_station_footprints(cv, ids_a_list[1:], wts_a_list[1:], coeffs, ma_use, vol_shape)
        fp_bd = _combine_multi_station_footprints(cv, ids_b_list[1:], wts_b_list[1:], coeffs, mb_use, vol_shape)
        # Hard assertion: ZERO shared raw voxels across outer A & outer B AND zero overlap with opposite central!
        va_d = fp_ad.voxels_for_mask(ma_use)
        vb_d = fp_bd.voxels_for_mask(mb_use)
        sh_d = np.intersect1d(va_d, vb_d, assume_unique=True)
        assert sh_d.size == 0, f"De-mixed outer raw overlap not zero: {sh_d.size}"
        s_ad = dataclasses.replace(surface_src_d0, positions_um=pos_s_1, valid_mask=ma_use, footprint=fp_ad, intensities=np.where(ma_use, la, 0.0))
        s_bd = dataclasses.replace(surface_dst_d0, positions_um=pos_d_1, valid_mask=mb_use, footprint=fp_bd, intensities=np.where(mb_use, lb, 0.0))
        return s_ad, s_bd, la, lb

    s_src_dmx, s_dst_dmx, la_hat, lb_hat = _build_demix_surfaces(c_hat)
    out_fp_hash = hash_bytes_sha256(
        s_src_dmx.footprint.voxels_for_mask(ma_use).tobytes() + b"|" + s_dst_dmx.footprint.voxels_for_mask(mb_use).tobytes()
    )
    prof_clean = {k: v for k, v in prof.items() if not k.endswith("_arr")}
    prof_clean["c_hat_weights"] = [round(float(x), 4) for x in c_hat]
    prof_clean["vif_hat"] = round(float(vif_hat), 4)
    prof_clean["identifiability_assumption"] = ident_assumption

    # Early profile-failure abstention (skips expensive null when common-signal pathology detected!)
    early_prof_flags = {
        "PROFILE_NONMONOTONE_ODD_COLLAPSE",
        "PROFILE_EVEN_NONCONSTANT",
        "PROFILE_ODD_MODEL_MISMATCH",
        "SINGLE_OUTER_DEPTH_COMMON_SIGNAL_DOMINATED",
        "ADMISSIBLE_SHARED_MIXING_UNIDENTIFIABLE",
        "ADMISSIBLE_HIGH_W_MIXING_NOT_EXCLUDED",
    }
    if any(fl in early_prof_flags for fl in flags):
        primary_rsn = (
            "ABSTAIN_PROFILE_COMMON_SIGNAL_ODD_COLLAPSE" if "PROFILE_NONMONOTONE_ODD_COLLAPSE" in flags
            else "ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER" if "PROFILE_EVEN_NONCONSTANT" in flags
            else "ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE" if "PROFILE_ODD_MODEL_MISMATCH" in flags
            else "ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED"
        )
        return _emit_abstain(
            primary_rsn, flags, sc_base,
            outward_mode=outward_mode,
            selected_depth_sha256=depth_hash,
            outward_footprint_sha256=out_fp_hash,
            n_vox_raw_shared_out=0,
            profile_summary=prof_clean,
            nuisance_audit=nuis,
        )

    # Check calibrated de-mixed SNR against exact amplified noise variance `vif_hat * bg_var`!
    snr_a_dmx = float(np.var(la_hat[ma_use])) / max(vif_hat * bg_var, 1e-12)
    snr_b_dmx = float(np.var(lb_hat[mb_use])) / max(vif_hat * bg_var, 1e-12)
    snr_surv = min(snr_a_dmx, snr_b_dmx)
    if snr_surv < float(cfg["m3_demix_min_snr"]):
        flags.append("LOW_DEMIXED_SNR")
        return _emit_abstain(
            "ABSTAIN_OUTWARD_LOW_SNR_OR_NOISE_ONLY", flags, sc_base,
            outward_mode=outward_mode, selected_depth_sha256=depth_hash, outward_footprint_sha256=out_fp_hash,
            n_vox_raw_shared_out=0, snr_surv=round(snr_surv, 4), profile_summary=prof_clean, nuisance_audit=nuis,
        )

    # 7. Fit dual-channel registration + unified 3D operator null (`N_null = 99`) on de-mixed outer surfaces!
    inner = _evaluate_m3_profile_inner_on_demixed(
        cv, s_src_dmx, s_dst_dmx, ma_use, mb_use, target_mask, proposal, frozen_lm, direct_src,
        surrogate_seed=int(surrogate_seed), n_null=int(n_null),
        est_normal_sigma_vx=sig_n_est, lambda_par_vx=lam_par,
        fixed_dog_fields=fixed_dog_fields_for_mask_only,
        fixed_raw_fields=fixed_raw_fields_for_mask_only,
        run_null=True,
    )
    fit = inner["fit"]
    sc_base["n_ov0"] = int(fit.get("n_ov0", 0))
    sc_base["n_channel_eval_kept"] = int(fit.get("n_channel_eval_kept", 0))
    sc_base["n_final_fitted"] = int(fit.get("n_final_fitted", 0))
    if not fit.get("valid", False):
        return _emit_abstain(
            str(fit.get("reason", "ABSTAIN_OUTWARD_FIT_INVALID")),
            [*flags, str(fit.get("reason", "FIT_INVALID"))],
            sc_base,
            outward_mode=outward_mode, selected_depth_sha256=depth_hash, outward_footprint_sha256=out_fp_hash,
            n_vox_raw_shared_out=0, profile_summary=prof_clean, nuisance_audit=nuis,
        )

    op_out = inner["op_out"]
    mc_out = inner["mc_out"]
    halo_wt_frac = compute_halo_dog_weight_fraction(
        direct_src, signs["halo_only_src"], fit["dog_surf"]["eval_mask_src"], float(surface_src_d0.sample_pitch_um)
    )

    # Propagate admissible mixing width uncertainty across `{w_lo, w_hat, w_hi}` into CI envelope!
    ci_lo = float(fit["ci_lo_um"])
    ci_hi = float(fit["ci_hi_um"])
    if (not is_mask_only) and (not pure_even) and len(w_env_list) >= 2:
        nu_out_arr = prof["nu_out_means_arr"]
        for w_cand in w_env_list:
            if abs(w_cand - float(prof["w_hat"])) < 1e-9:
                continue
            cw_c, vif_c = _single_side_demix_weights(nu_out_arr, w_cand)
            if cw_c is None or vif_c > float(cfg["m3_demix_max_vif_for_identifiable"]):
                flags.append("ADMISSIBLE_WIDTH_ENVELOPE_UNIDENTIFIABLE")
                continue
            sc_c, sd_c, lac, lbc = _build_demix_surfaces(cw_c)
            if min(float(np.var(lac[ma_use])), float(np.var(lbc[mb_use]))) / max(vif_c * bg_var, 1e-12) < float(cfg["m3_demix_min_snr"]):
                flags.append("ADMISSIBLE_WIDTH_ENVELOPE_LOW_SNR")
                continue
            fit_c = _compute_common_coord_dual_channel_fit_and_ci_v108(
                cv, sc_c, sd_c, target_mask, proposal, ma_use, mb_use, frozen_lm,
                ci_seed=int(surrogate_seed) + int(round(w_cand * 100)), direct_sign_src=direct_src, n_boot=16,
            )
            if fit_c.get("valid", False):
                ci_lo = min(ci_lo, float(fit_c["ci_lo_um"]))
                ci_hi = max(ci_hi, float(fit_c["ci_hi_um"]))

    est_um = float(fit["error_estimate_um"])
    est_extrap = float(fit["error_estimate_extrapolated_full_orig_um"])
    pt_in_ci = bool((ci_lo - 1e-6) <= est_um <= (ci_hi + 1e-6))

    # Dedicated 99-draw phase-marginal gate on the winning channel!
    win_ch = fit["win"]
    sv_win = _precompute_vectorized_shifts(win_ch["surf"], s_dst_dmx)
    ph_gate = _compute_phase_marginal_gate_99(
        cv, win_ch["surf"]["field_src"], win_ch["surf"]["field_dst"], win_ch["surf"]["eval_mask_src"],
        sv_win, len(win_ch["surf"]["offsets_1d"]),
        surrogate_seed=int(surrogate_seed), r_obs=float(win_ch["r_quad"]), n_draws=FROZEN_N_NULL_10_8,
    )

    # Ownership guard on station 1 (blocks borrowed outer layers!)
    ownership_ok = True
    attenuation_ok = True
    min_self_raw = None
    min_self_dog = None
    if used_shifted and coh_stat_a.get("n_shifted", 0) >= 32 and coh_stat_b.get("n_shifted", 0) >= 32:
        min_self_raw = min(
            coh_stat_a["r_raw_01"], coh_stat_a["r_raw_0m"], coh_stat_a["r_raw_m1"],
            coh_stat_b["r_raw_01"], coh_stat_b["r_raw_0m"], coh_stat_b["r_raw_m1"],
        )
        min_self_dog = min(
            coh_stat_a["r_dog_01"], coh_stat_a["r_dog_0m"], coh_stat_a["r_dog_m1"],
            coh_stat_b["r_dog_01"], coh_stat_b["r_dog_0m"], coh_stat_b["r_dog_m1"],
        )
        if min_self_raw < float(cfg["m3_ownership_self_vs_cross_ratio"]) * max(float(fit["r_warp_raw"]), 0.0):
            ownership_ok = False
        if float(fit["r_warp_dog"]) < float(cfg["m3_cross_vs_self_attenuation_ratio"]) * float(min_self_dog):
            attenuation_ok = False

    # Collect ALL violated gates independently into `failure_flags`!
    r0_w = float(fit["r0_win"])
    r_pk_w = float(fit["r_peak_win"])
    q95_o = mc_out["q95"]
    if float(fit["n_eff"]) < float(cfg["m3_min_n_eff"]):
        flags.append("LOW_EFFECTIVE_DOF")
    if float(fit["lost_from_original_frac"]) > float(cfg["m3_max_lost_fit_coverage_frac"]):
        flags.append("EXCESSIVE_ORIGINAL_LANDMARK_LOSS")
    if bool(fit["peak_censored"]):
        flags.append("CENSORED_BOUNDARY_PEAK")
    if not pt_in_ci:
        flags.append("CI_POINT_NOT_NATURALLY_INCLUDED")
    if not ownership_ok:
        flags.append("OWNERSHIP_SELF_VS_CROSS_MISMATCH")
    if mc_out["mc_straddles_alpha"]:
        flags.append("NULL_MC_UNCERTAINTY_STRADDLES_ALPHA")
    if (not mc_out["rejects_with_mc_margin"]) or (q95_o is None) or (float(fit["t_joint_obs"]) < float(q95_o) + float(cfg["m3_op_null_excess_margin"])):
        flags.append("OP_NULL_NOT_REJECTED")
    if float(ph_gate["p_hat"]) > float(cfg["alpha_exist"]):
        flags.append("PHASE_MARGINAL_GATE_NOT_REJECTED")
    if float(fit["sidelobe_delta_ll"]) < float(cfg["m3_min_sidelobe_ll"]) or float(fit["crlb_max_um"]) > float(cfg["exp_a4_max_crlb_um"]):
        flags.append("PERIODIC_OR_APERTURE_AMBIGUITY")
    if "ADMISSIBLE_WIDTH_ENVELOPE_UNIDENTIFIABLE" in flags or "ADMISSIBLE_WIDTH_ENVELOPE_LOW_SNR" in flags:
        pass

    # Strict whole-side decision hierarchy (NO fallback, NO straddling decisions!)
    if "LOW_EFFECTIVE_DOF" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_LOW_EFFECTIVE_DOF"
    elif "EXCESSIVE_ORIGINAL_LANDMARK_LOSS" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"
    elif "CENSORED_BOUNDARY_PEAK" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_CENSORED_BOUNDARY_PEAK"
    elif "CI_POINT_NOT_NATURALLY_INCLUDED" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_CI_POINT_ENVELOPE_INCONSISTENT"
    elif "ADMISSIBLE_WIDTH_ENVELOPE_UNIDENTIFIABLE" in flags or "ADMISSIBLE_WIDTH_ENVELOPE_LOW_SNR" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED"
    elif "OWNERSHIP_SELF_VS_CROSS_MISMATCH" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_OWNERSHIP_SELF_VS_CROSS_MISMATCH"
    elif "NULL_MC_UNCERTAINTY_STRADDLES_ALPHA" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA"
    elif "OP_NULL_NOT_REJECTED" in flags or "PHASE_MARGINAL_GATE_NOT_REJECTED" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_NULL_NOT_REJECTED"
    elif "PERIODIC_OR_APERTURE_AMBIGUITY" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_PERIODIC_OR_APERTURE_AMBIGUITY"
    elif ci_lo > SYNTH_TRUTH_TOL_UM:
        if bool(fit["mc_lower_batch_straddles_tol"]):
            flags.append("MC_BATCH_STRADDLES_TOL")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_MC_BATCH_THRESHOLD_UNSTABLE"
        elif r_pk_w >= float(cfg["m3_min_r_peak_contradict"]):
            verdict, reason = "CONTRADICT", "CONTRADICT_OUTWARD_DISPLACED_CORRESPONDENCE"
        else:
            flags.append("WEAK_DISPLACED_PEAK")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_WEAK_UNIDENTIFIABLE_DISPLACED_PEAK"
    elif ci_hi <= SYNTH_TRUTH_TOL_UM:
        if not attenuation_ok:
            flags.append("CROSS_TALK_DECAY_INCONSISTENT")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_CROSS_TALK_DECAY_INCONSISTENT"
        elif not (math.isfinite(r0_w) and r0_w >= float(cfg["m3_min_r0_support"])):
            flags.append("LOW_PROPOSAL_CORR")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_LOW_PROPOSAL_CORR"
        elif bool(fit["mc_upper_batch_straddles_tol"]):
            flags.append("MC_BATCH_STRADDLES_TOL")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_MC_BATCH_THRESHOLD_UNSTABLE"
        else:
            verdict, reason = "SUPPORT", f"SUPPORTED_OUTWARD_{outward_mode.upper()}"
    else:
        flags.append("CI_STRADDLES_TOLERANCE")
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_CI_STRADDLES_TOLERANCE"

    z_m = (SYNTH_TRUTH_TOL_UM - est_um) / max(0.5 * (ci_hi - ci_lo) / 1.96, 3.0)
    sc = float(
        (1.0 - float(mc_out["p_hat"]))
        * float(stats.norm.cdf(z_m))
        * (1.0 - math.exp(-max(0.0, float(fit["sidelobe_delta_ll"])) / 1.8))
    )
    if verdict != "SUPPORT":
        sc *= 0.25

    out = {
        "method": "exp108_m3_profile_shadow",
        "arm_available": True,
        "verdict": verdict,
        "reason": reason,
        "failure_flags": sorted(set(flags)),
        "calibrated_score": round(float(np.clip(sc, 0.0, 1.0)), 6),
        "error_estimate_um": round(est_um, 4),
        "error_estimate_extrapolated_full_orig_um": round(est_extrap, 4),
        "is_extrapolated_across_missing_landmarks": bool(fit["is_extrapolated_across_missing_landmarks"]),
        "error_ci_low_um": round(ci_lo, 4),
        "error_ci_high_um": round(ci_hi, 4),
        "point_naturally_inside_unclamped_ci": pt_in_ci,
        "winning_channel": fit["winning_channel"],
        "winning_model": fit["winning_model"],
        "corr_at_proposal": round(r0_w, 6) if math.isfinite(r0_w) else None,
        "corr_peak": round(r_pk_w, 6),
        "t_joint_obs": round(float(fit["t_joint_obs"]), 6),
        "voter_count_at_proposal": int(fit["n_ov0"]),
        "n_eff": round(float(fit["n_eff"]), 4),
        "sidelobe_delta_ll": round(float(fit["sidelobe_delta_ll"]), 4),
        "crlb_max_um": round(float(fit["crlb_max_um"]), 4),
        "peak_censored": bool(fit["peak_censored"]),
        "outward_mode": outward_mode,
        "selected_depth_sha256": depth_hash,
        "outward_footprint_sha256": out_fp_hash,
        "n_vox_raw_shared_out": 0,
        "n_target_raw": n_target_raw,
        "n_original_eligible": n_orig,
        "n_direct_sign_kept": n_direct_orig,
        "n_outer_sampled_kept": int(sc_base["n_outer_sampled_kept"]),
        "n_ray_continuity_kept": n_ray1_orig,
        "n_channel_eval_kept": int(fit["n_channel_eval_kept"]),
        "n_final_fitted": int(fit["n_final_fitted"]),
        "lost_from_original_frac": float(fit["lost_from_original_frac"]),
        "n_many_to_one_sign_conflicts_dst": signs["n_many_to_one_conflicts_dst"],
        "n_halo_only_src": signs["n_halo_only_src"],
        "halo_dog_weight_fraction_on_voters": halo_wt_frac,
        "p_out_op_null": mc_out["p_hat"],
        "p_out_op_null_mc_lower95": mc_out["p_mc_lower95"],
        "p_out_op_null_mc_upper95": mc_out["p_mc_upper95"],
        "p_phase_marginal_gate": ph_gate["p_hat"],
        "phase_gate_n_draws": ph_gate["n_draws"],
        "op_null_exceedances": mc_out["exceedances"],
        "op_null_n_draws": mc_out["n_null"],
        "op_null_t_joint_q95": mc_out["q95"],
        "op_null_excess_over_q95": mc_out["excess_over_q95"],
        "min_self_coh_raw": None if min_self_raw is None else round(float(min_self_raw), 4),
        "min_self_coh_dog": None if min_self_dog is None else round(float(min_self_dog), 4),
        "ownership_ok": bool(ownership_ok),
        "attenuation_ok": bool(attenuation_ok),
        "snr_surv": round(snr_surv, 4),
        "profile_summary": prof_clean,
        "nuisance_audit": nuis,
        "surrogate_seed": int(surrogate_seed),
        "central_fallback_used": False,
        "is_mask_only": bool(is_mask_only),
        "_fitted_orig_mask_2d": fit["fitted_orig_mask_2d"],
    }
    if not is_mask_only:
        out["_mask_only_bundle"] = {
            "frozen_weights": {
                "n_outer_stations": n_outer_st,
                "c_hat": c_hat.tolist(),
                "w_hat": None if pure_even else float(prof.get("w_hat", 0.55)),
                "pure_even_no_diff": pure_even,
            },
            "fixed_dog_fields": (
                fit["dog_surf"]["field_src"], fit["dog_surf"]["field_dst"],
                fit["dog_surf"]["valid_src"], fit["dog_surf"]["valid_dst"],
            ),
            "fixed_raw_fields": (
                fit["raw_surf"]["field_src"], fit["raw_surf"]["field_dst"],
                fit["raw_surf"]["valid_src"], fit["raw_surf"]["valid_dst"],
            ),
        }
    return out


# =============================================================================
# 6. REPAIRED M2, "M3 WITH M2 VETO", CENTRAL ARMS & `UNAVAILABLE` HELPERS
# =============================================================================


def make_unavailable_arm_record(method_name: str, reason: str, *, note: str = "") -> dict[str, Any]:
    """Repair F (`M 1401, 1582`): disabled/unexecuted arms MUST say `UNAVAILABLE`, NEVER `ABSTAIN`!"""
    return {
        "method": method_name,
        "arm_available": False,
        "verdict": "UNAVAILABLE",
        "reason": reason,
        "failure_flags": [],
        "calibrated_score": None,
        "error_estimate_um": None,
        "error_estimate_extrapolated_full_orig_um": None,
        "is_extrapolated_across_missing_landmarks": None,
        "error_ci_low_um": None,
        "error_ci_high_um": None,
        "point_naturally_inside_unclamped_ci": None,
        "winning_channel": None,
        "winning_model": None,
        "corr_at_proposal": None,
        "corr_peak": None,
        "voter_count_at_proposal": None,
        "n_eff": None,
        "peak_censored": False,
        "phase_gate_n_draws": 0,
        "op_null_n_draws": 0,
        "note": note,
    }


def evaluate_m2_cond_null_v108(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_8,
) -> dict[str, Any]:
    """Repaired `M2` conditional-null diagnostic (NO truth input, frozen original landmarks, unified null)."""
    cv = load_coscientist_verifier_readonly()
    cfg = FROZEN_ROUND10_8_CONFIG
    alpha = float(cfg["alpha_null"])
    fmask_s = surface_src_d0.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src_d0.valid_mask)
    fmask_d = surface_dst_d0.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst_d0.valid_mask)
    frozen_lm = freeze_original_observable_landmarks(surface_src_d0, surface_dst_d0, target_mask, proposal)
    n_orig = int(frozen_lm["n_original_eligible"])

    def _abstain_m2(reason: str, flags: Sequence[str], **extra: Any) -> dict[str, Any]:
        rec = {
            "method": "exp108_m2_cond_null",
            "arm_available": True,
            "verdict": "ABSTAIN",
            "reason": reason,
            "failure_flags": sorted(set(flags)),
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_estimate_extrapolated_full_orig_um": None,
            "is_extrapolated_across_missing_landmarks": True,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "point_naturally_inside_unclamped_ci": None,
            "winning_channel": None,
            "winning_model": None,
            "corr_at_proposal": None,
            "corr_peak": None,
            "voter_count_at_proposal": 0,
            "n_eff": None,
            "peak_censored": False,
            "n_target_raw": int(frozen_lm["n_target_raw"]),
            "n_original_eligible": n_orig,
            "n_final_fitted": 0,
            "lost_from_original_frac": 1.0,
            "unique_support_frac": None,
            "n_uncoupled_centers": 0,
            "p_cond_null": None,
            "p_cond_null_mc_upper95": None,
            "op_null_n_draws": 0,
            "phase_gate_n_draws": 0,
            "surrogate_seed": int(surrogate_seed),
        }
        rec.update(extra)
        return rec

    if n_orig < int(cfg["m3_min_joint_pixels"]):
        return _abstain_m2("ABSTAIN_M2_ORIGINAL_ELIGIBLE_LT64", ["ORIGINAL_ELIGIBLE_LT64"])

    frame = compute_observed_physical_surface_frame(surface_src_d0, surface_dst_d0, fmask_s, fmask_d)
    nuis = _estimate_defensible_3d_nuisances_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, fmask_s, fmask_d,
        n_hat_out_src_xyz=frame["src_normal_stats"]["normals_xyz"],
        n_hat_out_dst_xyz=frame["dst_normal_stats"]["normals_xyz"],
    )
    if not nuis.get("valid", False):
        return _abstain_m2(str(nuis.get("reason", "ABSTAIN_M2_NO_DEFENSIBLE_BACKGROUND")), ["NO_DEFENSIBLE_BACKGROUND"])

    snr_c = min(float(np.var(surface_src_d0.intensities[fmask_s])), float(np.var(surface_dst_d0.intensities[fmask_d]))) / max(float(nuis["bg_var"]), 1e-12)
    if snr_c < float(cfg["m2_min_snr_ratio"]):
        return _abstain_m2("ABSTAIN_M2_NOISE_ONLY_LOW_SNR", ["LOW_SNR"], snr_central=round(snr_c, 4))

    fit = _compute_common_coord_dual_channel_fit_and_ci_v108(
        cv, surface_src_d0, surface_dst_d0, target_mask, proposal, fmask_s, fmask_d, frozen_lm,
        ci_seed=int(surrogate_seed) + 17, direct_sign_src=None,
    )
    if not fit.get("valid", False):
        return _abstain_m2(str(fit.get("reason", "ABSTAIN_M2_FIT_INVALID")), ["FIT_INVALID"], voter_count_at_proposal=int(fit.get("n_ov0", 0)))

    va = surface_src_d0.footprint.voxels_for_mask(fmask_s)
    vb = surface_dst_d0.footprint.voxels_for_mask(fmask_d)
    v_sh = np.intersect1d(va, vb, assume_unique=True)
    oy, ox = np.where(fit["dog_surf"]["ov_at_0_2d"])
    if v_sh.size > 0:
        w_sh_pix = np.sum(
            np.where(np.isin(surface_src_d0.footprint.voxel_ids[oy, ox], v_sh), surface_src_d0.footprint.weights[oy, ox], 0.0),
            axis=-1,
        )
    else:
        w_sh_pix = np.zeros(oy.size, dtype=np.float64)
    q_uv = proposal.predict_partner_uv(surface_src_d0.uv_coords_um[oy, ox])
    rr, cc = surface_dst_d0.uv_to_rc(q_uv)
    hd, wd = surface_dst_d0.valid_mask.shape
    ri = np.clip(np.rint(rr).astype(np.int64), 0, hd - 1)
    ci = np.clip(np.rint(cc).astype(np.int64), 0, wd - 1)
    sep_vx = np.linalg.norm(surface_src_d0.positions_um[oy, ox] - surface_dst_d0.positions_um[ri, ci], axis=-1) / float(vol_sampler["pitch_um"])
    sig_n = float(nuis["est_normal_sigma_vx"])
    rho_c = np.where(sep_vx > 3.0 * sig_n, 0.0, np.exp(-(sep_vx ** 2) / (4.0 * sig_n * sig_n)))
    eff_c = np.clip(w_sh_pix + (1.0 - w_sh_pix) * rho_c, 0.0, 0.995)
    uniq_frac = float(np.mean(1.0 - eff_c ** 2)) if eff_c.size > 0 else 0.0
    n_uncoup = int(np.count_nonzero(eff_c < 0.72))

    op_m2 = compute_unified_surface_chart_3d_operator_null_v108(
        cv, surface_src_d0, surface_dst_d0, proposal, fmask_s, fmask_d, fit["dog_surf"],
        raw_surf=fit["raw_surf"], uv_origin_phys=frozen_lm["uv_origin_phys"], uv_scale_phys=frozen_lm["uv_scale_phys"],
        surrogate_seed=int(surrogate_seed) + 17, n_surrogates=int(n_null),
        normal_psf_sigma_vx=sig_n, lateral_extra_sigma_vx=float(nuis["lambda_parallel_vx"]),
        run_dual_channel=True,
    )
    mc_m2 = (
        compute_mc_tail_and_uncertainty(float(fit["t_joint_obs"]), op_m2["null_t_joint_arr"], alpha=alpha)
        if op_m2.get("valid", False)
        else compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=alpha)
    )

    est_um = float(fit["error_estimate_um"])
    ci_lo = float(fit["ci_lo_um"])
    ci_hi = float(fit["ci_hi_um"])
    r0_w = float(fit["r0_win"])
    r_pk_w = float(fit["r_peak_win"])
    q95_2 = mc_m2["q95"]
    flags: list[str] = []
    if float(fit["n_eff"]) < float(cfg["m3_min_n_eff"]):
        flags.append("LOW_EFFECTIVE_DOF")
    if float(fit["lost_from_original_frac"]) > float(cfg["m3_max_lost_fit_coverage_frac"]):
        flags.append("EXCESSIVE_ORIGINAL_LANDMARK_LOSS")
    if bool(fit["peak_censored"]):
        flags.append("CENSORED_BOUNDARY_PEAK")
    if not bool(fit["point_naturally_inside_unclamped_ci"]):
        flags.append("CI_POINT_NOT_NATURALLY_INCLUDED")
    if mc_m2["mc_straddles_alpha"]:
        flags.append("NULL_MC_UNCERTAINTY_STRADDLES_ALPHA")
    if (not mc_m2["rejects_with_mc_margin"]) or (q95_2 is None) or (float(fit["t_joint_obs"]) < float(q95_2) + float(cfg["m2_min_excess_over_null"])):
        flags.append("COND_NULL_NOT_REJECTED")
    if float(fit["sidelobe_delta_ll"]) < float(cfg["m3_min_sidelobe_ll"]) or float(fit["crlb_max_um"]) > float(cfg["exp_a4_max_crlb_um"]):
        flags.append("PERIODIC_OR_APERTURE_AMBIGUITY")

    if "LOW_EFFECTIVE_DOF" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_LOW_EFFECTIVE_DOF"
    elif "EXCESSIVE_ORIGINAL_LANDMARK_LOSS" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_EXCESSIVE_LANDMARK_LOSS"
    elif "CENSORED_BOUNDARY_PEAK" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_CENSORED_BOUNDARY_PEAK"
    elif "CI_POINT_NOT_NATURALLY_INCLUDED" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_CI_POINT_ENVELOPE_INCONSISTENT"
    elif "NULL_MC_UNCERTAINTY_STRADDLES_ALPHA" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_MC_UNCERTAINTY_STRADDLES_ALPHA"
    elif "COND_NULL_NOT_REJECTED" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_COND_NULL_NOT_REJECTED"
    elif "PERIODIC_OR_APERTURE_AMBIGUITY" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_PERIODIC_OR_APERTURE_AMBIGUITY"
    elif ci_lo > SYNTH_TRUTH_TOL_UM:
        if bool(fit["mc_lower_batch_straddles_tol"]):
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_MC_BATCH_UNSTABLE"
        elif r_pk_w >= float(cfg["m2_min_r_peak_contradict"]):
            verdict, reason = "CONTRADICT", "CONTRADICT_M2_DISPLACED_EXCEEDS_COND_NULL"
        else:
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_WEAK_DISPLACED_PEAK"
    elif ci_hi <= SYNTH_TRUTH_TOL_UM:
        if n_uncoup < int(cfg["m2_min_uncoupled_centers"]) or uniq_frac < float(cfg["m2_min_unique_frac"]):
            flags.append("UNIDENTIFIABLE_CENTRAL_COUPLING")
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_UNIDENTIFIABLE_CENTRAL_COUPLING"
        elif not (math.isfinite(r0_w) and r0_w >= float(cfg["m2_min_r0_support"])):
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_LOW_PROPOSAL_CORR"
        elif bool(fit["mc_upper_batch_straddles_tol"]):
            verdict, reason = "ABSTAIN", "ABSTAIN_M2_MC_BATCH_UNSTABLE"
        else:
            verdict, reason = "SUPPORT", "SUPPORTED_M2_EXCEEDS_COND_NULL"
    else:
        verdict, reason = "ABSTAIN", "ABSTAIN_M2_CI_STRADDLES_TOLERANCE"

    z_m = (SYNTH_TRUTH_TOL_UM - est_um) / max(0.5 * (ci_hi - ci_lo) / 1.96, 3.0)
    sc = float((1.0 - float(mc_m2["p_hat"])) * float(stats.norm.cdf(z_m)))
    if verdict != "SUPPORT":
        sc *= 0.25

    return {
        "method": "exp108_m2_cond_null",
        "arm_available": True,
        "verdict": verdict,
        "reason": reason,
        "failure_flags": sorted(set(flags)),
        "calibrated_score": round(float(np.clip(sc, 0.0, 1.0)), 6),
        "error_estimate_um": round(est_um, 4),
        "error_estimate_extrapolated_full_orig_um": round(float(fit["error_estimate_extrapolated_full_orig_um"]), 4),
        "is_extrapolated_across_missing_landmarks": bool(fit["is_extrapolated_across_missing_landmarks"]),
        "error_ci_low_um": round(ci_lo, 4),
        "error_ci_high_um": round(ci_hi, 4),
        "point_naturally_inside_unclamped_ci": bool(fit["point_naturally_inside_unclamped_ci"]),
        "winning_channel": fit["winning_channel"],
        "winning_model": fit["winning_model"],
        "corr_at_proposal": round(r0_w, 6) if math.isfinite(r0_w) else None,
        "corr_peak": round(r_pk_w, 6),
        "voter_count_at_proposal": int(fit["n_ov0"]),
        "n_eff": round(float(fit["n_eff"]), 4),
        "peak_censored": bool(fit["peak_censored"]),
        "n_target_raw": int(frozen_lm["n_target_raw"]),
        "n_original_eligible": n_orig,
        "n_final_fitted": int(fit["n_final_fitted"]),
        "lost_from_original_frac": float(fit["lost_from_original_frac"]),
        "unique_support_frac": round(uniq_frac, 4),
        "n_uncoupled_centers": int(n_uncoup),
        "p_cond_null": mc_m2["p_hat"],
        "p_cond_null_mc_lower95": mc_m2["p_mc_lower95"],
        "p_cond_null_mc_upper95": mc_m2["p_mc_upper95"],
        "op_null_exceedances": mc_m2["exceedances"],
        "op_null_n_draws": mc_m2["n_null"],
        "phase_gate_n_draws": 0,
        "op_null_t_joint_q95": mc_m2["q95"],
        "surrogate_seed": int(surrogate_seed),
        "_fitted_orig_mask_2d": fit["fitted_orig_mask_2d"],
    }


def combine_m3_with_m2_veto_v108(
    m3_rec: Mapping[str, Any],
    m2_rec: Mapping[str, Any],
    *,
    case_id: str = "",
) -> Tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Combine shadow-mode `M3` with `M2` veto ONLY (`"M3 with M2 veto"`, NOT a second positive vote!)."""
    v3 = str(m3_rec["verdict"])
    v2 = str(m2_rec["verdict"])
    conflict = (v3 in ("SUPPORT", "CONTRADICT")) and (v2 in ("SUPPORT", "CONTRADICT")) and (v3 != v2)
    conflict_entry = None
    if conflict:
        conflict_entry = {
            "case_id": case_id,
            "m2_verdict": v2,
            "m2_reason": m2_rec.get("reason"),
            "m2_estimate_um": m2_rec.get("error_estimate_um"),
            "m2_interval_um": None if m2_rec.get("error_ci_low_um") is None else [m2_rec["error_ci_low_um"], m2_rec["error_ci_high_um"]],
            "m3_verdict": v3,
            "m3_reason": m3_rec.get("reason"),
            "m3_estimate_um": m3_rec.get("error_estimate_um"),
            "m3_interval_um": None if m3_rec.get("error_ci_low_um") is None else [m3_rec["error_ci_low_um"], m3_rec["error_ci_high_um"]],
            "combined_label": "M3 with M2 veto",
            "combined_verdict": "ABSTAIN",
            "combined_reason": "ABSTAIN_M2_VETOED_M3_CONFLICT",
        }
        out = {
            **m3_rec,
            "method": "exp108_m3_with_m2_veto",
            "display_label": "M3 with M2 veto",
            "verdict": "ABSTAIN",
            "reason": "ABSTAIN_M2_VETOED_M3_CONFLICT",
            "failure_flags": sorted(set([*m3_rec.get("failure_flags", []), "M2_VETO_CONFLICT"])),
            "calibrated_score": 0.0,
            "m2_verdict": v2,
            "m3_verdict": v3,
            "m2_m3_conflict": True,
        }
    else:
        out = {
            **m3_rec,
            "method": "exp108_m3_with_m2_veto",
            "display_label": "M3 with M2 veto",
            "m2_verdict": v2,
            "m3_verdict": v3,
            "m2_m3_conflict": False,
        }
    return out, conflict_entry


def evaluate_repaired_central_arms_v108(
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_8,
    run_legacy_106_op_null: bool = True,
    run_excl_both: bool = True,
) -> dict[str, Any]:
    """Evaluate preserved 10.6 comparators + repaired 10.8 central arms (`UNAVAILABLE` when skipped!)."""
    cv = load_coscientist_verifier_readonly()
    cfg = FROZEN_ROUND10_8_CONFIG
    fmask_s = surface_src_d0.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src_d0.valid_mask)
    fmask_d = surface_dst_d0.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst_d0.valid_mask)
    frozen_lm = freeze_original_observable_landmarks(surface_src_d0, surface_dst_d0, target_mask, proposal)

    dog_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, surface_src_d0, surface_dst_d0, target_mask, proposal,
        use_dog=True, search_radius_um=65.0, min_joint_pixels=64,
        src_filter_mask=fmask_s, dst_filter_mask=fmask_d,
    )
    va_res = surface_src_d0.footprint.voxels_for_mask(fmask_s)
    vb_res = surface_dst_d0.footprint.voxels_for_mask(fmask_d)
    common_res_ids = np.intersect1d(va_res, vb_res, assume_unique=True)

    if dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 2:
        au0, av0 = np.where(dog_surf["ov_at_0_2d"])
        qr0, qc0 = surface_dst_d0.uv_to_rc(proposal.predict_partner_uv(surface_src_d0.uv_coords_um[au0, av0]))
        rho_p = compute_exact_signed_operator_noise_rho(
            surface_src_d0.footprint.voxel_ids, surface_src_d0.footprint.weights, fmask_s,
            surface_dst_d0.footprint.voxel_ids, surface_dst_d0.footprint.weights, fmask_d,
            (au0, av0), (qr0, qc0), float(surface_src_d0.sample_pitch_um), float(surface_dst_d0.sample_pitch_um),
            use_dog=True,
        )
    else:
        rho_p = {"rho_signed_op_exact": 0.0, "n_joint_centers": 0, "n_shared_operator_voxels": 0}
    geom_metrics = {
        "n_shared_reserve_voxels": int(common_res_ids.size),
        "n_shared_operator_voxels": int(rho_p["n_shared_operator_voxels"]),
        "white_noise_operator_second_moment_ratio": float(rho_p["rho_signed_op_exact"]),
    }

    # Legacy 10.6 comparators (explicitly labeled 79-draw phase gate & 39-draw op-null, or UNAVAILABLE!)
    op_106 = (
        compute_3d_shared_footprint_operator_null(
            cv, surface_src_d0, surface_dst_d0, target_mask, proposal, fmask_s, fmask_d, dog_surf,
            surrogate_seed=int(surrogate_seed), n_surrogates=int(FROZEN_ROUND10_6_CONFIG["op_null_n_surrogates"]),
        )
        if (run_legacy_106_op_null and dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 64)
        else None
    )
    core_106 = _evaluate_core_arms_v106_on_surface(
        cv, surface_src_d0, surface_dst_d0, target_mask, proposal, dog_surf,
        surrogate_seed=int(surrogate_seed), geom_metrics=geom_metrics,
        op_null_pack=op_106, truth_err_map=None,
    )
    a4_base = {**core_106["exp106_a4_affine"], "arm_available": True, "phase_gate_n_draws": int(FROZEN_ROUND10_6_CONFIG["n_phase_surrogates"]), "op_null_n_draws": 0, "failure_flags": []}
    conj_106 = {**core_106["exp106_a3_a4_conjunction"], "arm_available": True, "phase_gate_n_draws": int(FROZEN_ROUND10_6_CONFIG["n_phase_surrogates"]), "op_null_n_draws": 0, "failure_flags": []}
    if run_legacy_106_op_null:
        op_106_arm = {
            **core_106["exp106_a4_operator_null"],
            "arm_available": True,
            "phase_gate_n_draws": int(FROZEN_ROUND10_6_CONFIG["n_phase_surrogates"]),
            "op_null_n_draws": int(FROZEN_ROUND10_6_CONFIG["op_null_n_surrogates"]) if op_106 is not None else 0,
            "failure_flags": [],
        }
    else:
        op_106_arm = make_unavailable_arm_record("exp106_a4_operator_null", "UNAVAILABLE_LEGACY_COMPARATOR_DISABLED", note="Explicitly disabled; NOT an abstention.")

    # Unified 10.8 operator-null central arm (`N_null = 99` + separate 99-draw phase gate!)
    op_108 = (
        compute_unified_surface_chart_3d_operator_null_v108(
            cv, surface_src_d0, surface_dst_d0, proposal, fmask_s, fmask_d, dog_surf,
            uv_origin_phys=frozen_lm["uv_origin_phys"], uv_scale_phys=frozen_lm["uv_scale_phys"],
            surrogate_seed=int(surrogate_seed), n_surrogates=int(n_null),
            normal_psf_sigma_vx=float(cfg["op_null_axial_psf_sigma_vx"]),
            run_dual_channel=False,
        )
        if (dog_surf.get("valid", False) and int(dog_surf["n_ov0"]) >= 64)
        else None
    )
    t_obs = a4_base.get("t_joint_obs")
    if a4_base["verdict"] == "ABSTAIN" and a4_base["reason"] in (
        "ABSTAIN_INSUFFICIENT_SUPPORT_LT64", "ABSTAIN_MISSING_SHIFT_GRID", "ABSTAIN_AFFINE_FIT_INVALID",
        "ABSTAIN_LOW_EFFECTIVE_DOF", "ABSTAIN_EXCESSIVE_FIT_LANDMARK_LOSS", "ABSTAIN_CENSORED_BOUNDARY_PEAK",
    ):
        mc_op = compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=float(cfg["alpha_null"]))
        v108, rsn108, fl108 = "ABSTAIN", a4_base["reason"], [a4_base["reason"]]
    elif op_108 is None or (not op_108.get("valid", False)) or t_obs is None:
        mc_op = compute_mc_tail_and_uncertainty(float("nan"), np.empty(0), alpha=float(cfg["alpha_null"]))
        v108, rsn108, fl108 = "ABSTAIN", "ABSTAIN_UNIFIED_OP_NULL_INVALID", ["UNIFIED_OP_NULL_INVALID"]
    else:
        mc_op = compute_mc_tail_and_uncertainty(float(t_obs), op_108["null_t_joint_arr"], alpha=float(cfg["alpha_null"]))
        q95_u = mc_op["q95"]
        fl108 = []
        if mc_op["mc_straddles_alpha"]:
            fl108.append("NULL_MC_UNCERTAINTY_STRADDLES_ALPHA")
        if (not mc_op["rejects_with_mc_margin"]) or (q95_u is None) or (float(t_obs) < float(q95_u) + float(cfg["op_null_excess_margin"])):
            fl108.append("SHARED_FOOTPRINT_MIXING_INDISTINGUISHABLE")
        if "NULL_MC_UNCERTAINTY_STRADDLES_ALPHA" in fl108:
            v108, rsn108 = "ABSTAIN", "ABSTAIN_NULL_MC_UNCERTAINTY_STRADDLES_ALPHA"
        elif "SHARED_FOOTPRINT_MIXING_INDISTINGUISHABLE" in fl108:
            v108, rsn108 = "ABSTAIN", "ABSTAIN_SHARED_FOOTPRINT_MIXING_INDISTINGUISHABLE"
        else:
            v108, rsn108 = a4_base["verdict"], a4_base["reason"]

    ph99_val = None
    ph99_n = 0
    if dog_surf.get("valid", False) and int(dog_surf.get("n_ov0", 0)) >= 64 and a4_base.get("corr_peak") is not None:
        sv_d = _precompute_vectorized_shifts(dog_surf, surface_dst_d0)
        ph99 = _compute_phase_marginal_gate_99(
            cv, dog_surf["field_src"], dog_surf["field_dst"], dog_surf["eval_mask_src"],
            sv_d, len(dog_surf["offsets_1d"]), surrogate_seed=int(surrogate_seed), r_obs=float(a4_base["corr_peak"]), n_draws=FROZEN_N_NULL_10_8
        )
        ph99_val = ph99["p_hat"]
        ph99_n = ph99["n_draws"]

    exp108_op = {
        **{k: v for k, v in a4_base.items() if k not in ("p_phase_marginal_diag", "phase_gate_n_draws")},
        "method": "exp108_a4_unified_op_null",
        "arm_available": True,
        "verdict": v108,
        "reason": rsn108,
        "failure_flags": sorted(set(fl108)),
        "p_phase_marginal_gate": ph99_val,
        "phase_gate_n_draws": ph99_n,
        "p_shared_op_null": mc_op["p_hat"],
        "p_shared_op_null_mc_lower95": mc_op["p_mc_lower95"],
        "p_shared_op_null_mc_upper95": mc_op["p_mc_upper95"],
        "op_null_exceedances": mc_op["exceedances"],
        "op_null_n_draws": mc_op["n_null"],
        "op_null_t_joint_q95": mc_op["q95"],
        "op_null_excess_over_q95": mc_op["excess_over_q95"],
        "op_null_mc_straddles_alpha": mc_op["mc_straddles_alpha"],
        "op_null_branch_used": None if op_108 is None else op_108.get("branch_used"),
        "n_original_eligible": int(frozen_lm["n_original_eligible"]),
        "n_final_fitted": a4_base.get("voter_count_at_proposal", 0),
        "lost_from_original_frac": None,
    }

    # Repair F: separate saved full / excl_a / excl_b estimates & CIs; composite CI = None!
    if not run_excl_both:
        exp108_excl = make_unavailable_arm_record("exp108_a4_excl_both", "UNAVAILABLE_EXCL_BOTH_NOT_REQUESTED")
    else:
        full_iv = None if a4_base["error_ci_low_um"] is None else [a4_base["error_ci_low_um"], a4_base["error_ci_high_um"]]
        if common_res_ids.size == 0:
            exp108_excl = {
                "method": "exp108_a4_excl_both",
                "arm_available": True,
                "verdict": a4_base["verdict"],
                "reason": f"NO_SHARED_VOXELS_{a4_base['reason']}",
                "failure_flags": [],
                "calibrated_score": a4_base["calibrated_score"],
                "error_estimate_um": None,
                "error_ci_low_um": None,
                "error_ci_high_um": None,
                "full_estimate_um": a4_base["error_estimate_um"],
                "full_ci_low_um": None if full_iv is None else full_iv[0],
                "full_ci_high_um": None if full_iv is None else full_iv[1],
                "excl_a_estimate_um": a4_base["error_estimate_um"],
                "excl_a_ci_low_um": None if full_iv is None else full_iv[0],
                "excl_a_ci_high_um": None if full_iv is None else full_iv[1],
                "excl_b_estimate_um": a4_base["error_estimate_um"],
                "excl_b_ci_low_um": None if full_iv is None else full_iv[0],
                "excl_b_ci_high_um": None if full_iv is None else full_iv[1],
                "no_shared_voxels": True,
                "corr_at_proposal": a4_base["corr_at_proposal"],
                "corr_peak": a4_base["corr_peak"],
                "voter_count_at_proposal": a4_base["voter_count_at_proposal"],
                "phase_gate_n_draws": int(FROZEN_ROUND10_6_CONFIG["n_phase_surrogates"]),
                "op_null_n_draws": 0,
                "peak_censored": a4_base["peak_censored"],
                "surrogate_seed": int(surrogate_seed),
                "geometry_footprint_metrics": dict(geom_metrics),
            }
        else:
            ms_a = _drop_shared_reserve_voxels(surface_src_d0, fmask_s, common_res_ids)
            md_b = _drop_shared_reserve_voxels(surface_dst_d0, fmask_d, common_res_ids)
            surf_ea = _evaluate_buffered_zncc_surface_harmonized(
                cv, surface_src_d0, surface_dst_d0, target_mask, proposal,
                use_dog=True, search_radius_um=65.0, min_joint_pixels=64, src_filter_mask=ms_a, dst_filter_mask=fmask_d,
            )
            surf_eb = _evaluate_buffered_zncc_surface_harmonized(
                cv, surface_src_d0, surface_dst_d0, target_mask, proposal,
                use_dog=True, search_radius_um=65.0, min_joint_pixels=64, src_filter_mask=fmask_s, dst_filter_mask=md_b,
            )
            gm_zero = {**geom_metrics, "n_shared_reserve_voxels": 0, "n_shared_operator_voxels": 0, "white_noise_operator_second_moment_ratio": 0.0}
            ea_a4 = _evaluate_core_arms_v106_on_surface(
                cv, surface_src_d0, surface_dst_d0, target_mask, proposal, surf_ea,
                surrogate_seed=int(surrogate_seed), geom_metrics=gm_zero, op_null_pack=None, truth_err_map=None,
            )["exp106_a4_affine"]
            eb_a4 = _evaluate_core_arms_v106_on_surface(
                cv, surface_src_d0, surface_dst_d0, target_mask, proposal, surf_eb,
                surrogate_seed=int(surrogate_seed), geom_metrics=gm_zero, op_null_pack=None, truth_err_map=None,
            )["exp106_a4_affine"]
            na_ov, nb_ov = int(surf_ea.get("n_ov0", 0)), int(surf_eb.get("n_ov0", 0))
            if na_ov < 64 or nb_ov < 64:
                vx, rx = "ABSTAIN", "ABSTAIN_NO_UNIQUE_VOXEL_SUPPORT"
            elif a4_base["verdict"] == "SUPPORT" and ea_a4["verdict"] == "SUPPORT" and eb_a4["verdict"] == "SUPPORT":
                vx, rx = "SUPPORT", "SUPPORTED_AFTER_BOTH_SHARED_EXCLUSIONS"
            elif a4_base["verdict"] == "CONTRADICT" and ea_a4["verdict"] == "CONTRADICT" and eb_a4["verdict"] == "CONTRADICT":
                vx, rx = "CONTRADICT", "CONTRADICT_AFTER_BOTH_SHARED_EXCLUSIONS"
            else:
                vx, rx = "ABSTAIN", f"ABSTAIN_SHARED_EXCLUSION_SENSITIVE_A_{ea_a4['verdict']}_B_{eb_a4['verdict']}"
            exp108_excl = {
                "method": "exp108_a4_excl_both",
                "arm_available": True,
                "verdict": vx,
                "reason": rx,
                "failure_flags": [],
                "calibrated_score": round(min(float(a4_base["calibrated_score"]), float(ea_a4["calibrated_score"]), float(eb_a4["calibrated_score"])), 6),
                "error_estimate_um": None,
                "error_ci_low_um": None,
                "error_ci_high_um": None,
                "full_estimate_um": a4_base["error_estimate_um"],
                "full_ci_low_um": None if full_iv is None else full_iv[0],
                "full_ci_high_um": None if full_iv is None else full_iv[1],
                "excl_a_estimate_um": ea_a4["error_estimate_um"],
                "excl_a_ci_low_um": ea_a4["error_ci_low_um"],
                "excl_a_ci_high_um": ea_a4["error_ci_high_um"],
                "excl_b_estimate_um": eb_a4["error_estimate_um"],
                "excl_b_ci_low_um": eb_a4["error_ci_low_um"],
                "excl_b_ci_high_um": eb_a4["error_ci_high_um"],
                "no_shared_voxels": False,
                "corr_at_proposal": a4_base["corr_at_proposal"],
                "corr_peak": a4_base["corr_peak"],
                "voter_count_at_proposal": a4_base["voter_count_at_proposal"],
                "excl_a_voters": na_ov,
                "excl_b_voters": nb_ov,
                "phase_gate_n_draws": int(FROZEN_ROUND10_6_CONFIG["n_phase_surrogates"]),
                "op_null_n_draws": 0,
                "peak_censored": bool(a4_base["peak_censored"] or ea_a4["peak_censored"] or eb_a4["peak_censored"]),
                "surrogate_seed": int(surrogate_seed),
                "geometry_footprint_metrics": dict(geom_metrics),
            }

    m4_abstain = {
        "method": "m4_always_abstain",
        "arm_available": True,
        "verdict": "ABSTAIN",
        "reason": "ALWAYS_ABSTAIN_BASELINE",
        "failure_flags": [],
        "calibrated_score": 0.0,
        "error_estimate_um": None,
        "error_ci_low_um": None,
        "error_ci_high_um": None,
        "corr_at_proposal": None,
        "corr_peak": None,
        "voter_count_at_proposal": int(dog_surf.get("n_ov0", 0)),
        "phase_gate_n_draws": 0,
        "op_null_n_draws": 0,
        "peak_censored": False,
        "surrogate_seed": int(surrogate_seed),
        "geometry_footprint_metrics": dict(geom_metrics),
    }

    return {
        "arms": {
            "exp106_a4_affine": a4_base,
            "exp106_a3_a4_conjunction": conj_106,
            "exp106_a4_operator_null": op_106_arm,
            "exp108_a4_excl_both": exp108_excl,
            "exp108_a4_unified_op_null": exp108_op,
            "m4_always_abstain": m4_abstain,
        },
        "dog_surf": dog_surf,
        "frozen_lm": frozen_lm,
        "geometry_footprint_metrics": geom_metrics,
    }


def evaluate_all_round10_8_arms(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    case_id: str,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    truth_post_eval_only: Optional[Mapping[str, Any]] = None,
    n_null: int = FROZEN_N_NULL_10_8,
    run_legacy_106_op_null: bool = True,
    run_legacy_107_m3: bool = False,
    run_excl_both: bool = True,
) -> dict[str, Any]:
    """Run all Round 10.8 arms with STRICT inference/truth separation (`truth_post_eval_only` evaluated AFTER!)."""
    central = evaluate_repaired_central_arms_v108(
        surface_src_d0, surface_dst_d0, target_mask, proposal,
        surrogate_seed=int(surrogate_seed),
        src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
        n_null=int(n_null), run_legacy_106_op_null=run_legacy_106_op_null, run_excl_both=run_excl_both,
    )
    m3_rec = evaluate_m3_profile_shadow_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, target_mask, proposal,
        surrogate_seed=int(surrogate_seed),
        src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
        n_null=int(n_null),
    )
    m2_rec = evaluate_m2_cond_null_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, target_mask, proposal,
        surrogate_seed=int(surrogate_seed),
        src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
        n_null=int(n_null),
    )
    m3_veto, conflict_entry = combine_m3_with_m2_veto_v108(m3_rec, m2_rec, case_id=case_id)

    if run_legacy_107_m3:
        m3_leg = evaluate_m3_outward_depth_shadow(
            vol_sampler, surface_src_d0, surface_dst_d0, target_mask, proposal,
            surrogate_seed=int(surrogate_seed),
            src_buffered_mask=src_buffered_mask, dst_buffered_mask=dst_buffered_mask,
            truth_err_map=None, n_null=int(n_null),
        )
        m3_leg = {**m3_leg, "method": "exp107_m3_legacy_comparator", "arm_available": True, "phase_gate_n_draws": 0, "failure_flags": []}
    else:
        m3_leg = make_unavailable_arm_record("exp107_m3_legacy_comparator", "UNAVAILABLE_LEGACY_M3_NOT_REQUESTED")

    # Compute ground truth metrics strictly POST-INFERENCE!
    orig_ids = central["frozen_lm"]["orig_landmark_ids"]
    gt_m3 = evaluate_post_inference_ground_truth(m3_rec, truth_post_eval_only, orig_ids)
    m3_rec["true_median_on_orig_um"] = gt_m3["true_median_on_orig_um"]
    m3_rec["true_median_on_fitted_um"] = gt_m3["true_median_on_fitted_um"]
    m3_veto["true_median_on_orig_um"] = gt_m3["true_median_on_orig_um"]
    m3_veto["true_median_on_fitted_um"] = gt_m3["true_median_on_fitted_um"]

    fmask_s = surface_src_d0.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src_d0.valid_mask)
    fmask_d = surface_dst_d0.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst_d0.valid_mask)
    hashes = compute_case_artifact_hashes(
        mask_src=fmask_s, mask_dst=fmask_d,
        eval_landmarks_mask=central["frozen_lm"]["orig_eligible_mask_2d"],
        truth=truth_post_eval_only, proposal=proposal,
        footprint_src_ids=surface_src_d0.footprint.voxels_for_mask(fmask_s),
        footprint_dst_ids=surface_dst_d0.footprint.voxels_for_mask(fmask_d),
    )

    arms = dict(central["arms"])
    arms["exp107_m3_legacy_comparator"] = m3_leg
    arms["exp108_m2_cond_null"] = m2_rec
    arms["exp108_m3_profile_shadow"] = m3_rec
    arms["exp108_m3_with_m2_veto"] = m3_veto
    return {
        "arms": arms,
        "conflict_entry": conflict_entry,
        "artifact_hashes": hashes,
        "geometry_footprint_metrics": central["geometry_footprint_metrics"],
        "dog_surf": central["dog_surf"],
        "frozen_lm": central["frozen_lm"],
    }


def _pack_dev_csv_row_10_8(
    *,
    block: str,
    case_id: str,
    parent_source_id: str,
    noise_mode: str,
    overlap_geom: str,
    pitch_um: float,
    direction: str,
    condition: str,
    realized_truth_type: str,
    true_median_error_um: Optional[float],
    arm_d: Mapping[str, Any],
    hashes: Mapping[str, Optional[str]],
    entropy_tuple: Sequence[int],
    derived_surrogate_seed: int,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    row = {
        "block": block,
        "case_id": case_id,
        "parent_source_id": parent_source_id,
        "noise_mode": noise_mode,
        "overlap_geom": overlap_geom,
        "pitch_um": float(pitch_um),
        "direction": direction,
        "condition": condition,
        "realized_truth_type": realized_truth_type,
        "true_median_error_um": true_median_error_um,
        "method": arm_d["method"],
        "arm_available": bool(arm_d.get("arm_available", arm_d["verdict"] != "UNAVAILABLE")),
        "verdict": arm_d["verdict"],
        "reason": arm_d["reason"],
        "failure_flags_json": json.dumps(arm_d.get("failure_flags", [])),
        "calibrated_score": arm_d.get("calibrated_score"),
        "winning_channel": arm_d.get("winning_channel"),
        "winning_model": arm_d.get("winning_model"),
        "error_estimate_um": arm_d.get("error_estimate_um"),
        "error_estimate_extrapolated_full_orig_um": arm_d.get("error_estimate_extrapolated_full_orig_um"),
        "is_extrapolated_across_missing_landmarks": arm_d.get("is_extrapolated_across_missing_landmarks"),
        "error_ci_low_um": arm_d.get("error_ci_low_um"),
        "error_ci_high_um": arm_d.get("error_ci_high_um"),
        "point_naturally_inside_unclamped_ci": arm_d.get("point_naturally_inside_unclamped_ci"),
        "full_estimate_um": arm_d.get("full_estimate_um"),
        "full_ci_low_um": arm_d.get("full_ci_low_um"),
        "full_ci_high_um": arm_d.get("full_ci_high_um"),
        "excl_a_estimate_um": arm_d.get("excl_a_estimate_um"),
        "excl_a_ci_low_um": arm_d.get("excl_a_ci_low_um"),
        "excl_a_ci_high_um": arm_d.get("excl_a_ci_high_um"),
        "excl_b_estimate_um": arm_d.get("excl_b_estimate_um"),
        "excl_b_ci_low_um": arm_d.get("excl_b_ci_low_um"),
        "excl_b_ci_high_um": arm_d.get("excl_b_ci_high_um"),
        "corr_at_proposal": arm_d.get("corr_at_proposal"),
        "corr_peak": arm_d.get("corr_peak"),
        "voter_count_at_proposal": arm_d.get("voter_count_at_proposal"),
        "n_original_eligible": arm_d.get("n_original_eligible"),
        "n_direct_sign_kept": arm_d.get("n_direct_sign_kept"),
        "n_final_fitted": arm_d.get("n_final_fitted"),
        "lost_from_original_frac": arm_d.get("lost_from_original_frac"),
        "n_many_to_one_sign_conflicts_dst": arm_d.get("n_many_to_one_sign_conflicts_dst"),
        "halo_dog_weight_fraction_on_voters": arm_d.get("halo_dog_weight_fraction_on_voters"),
        "n_eff": arm_d.get("n_eff"),
        "peak_censored": bool(arm_d.get("peak_censored", False)),
        "phase_gate_n_draws": arm_d.get("phase_gate_n_draws", 0),
        "op_null_n_draws": arm_d.get("op_null_n_draws", 0),
        "p_null_primary": arm_d.get("p_out_op_null", arm_d.get("p_shared_op_null", arm_d.get("p_cond_null"))),
        "p_null_mc_upper95": arm_d.get("p_out_op_null_mc_upper95", arm_d.get("p_shared_op_null_mc_upper95", arm_d.get("p_cond_null_mc_upper95"))),
        "outward_mode": arm_d.get("outward_mode"),
        "selected_depth_sha256": arm_d.get("selected_depth_sha256"),
        "outward_footprint_sha256": arm_d.get("outward_footprint_sha256"),
        "mask_src_sha256": hashes.get("mask_src_sha256"),
        "mask_dst_sha256": hashes.get("mask_dst_sha256"),
        "landmarks_sha256": hashes.get("landmarks_sha256"),
        "truth_sha256": hashes.get("truth_sha256"),
        "proposal_sha256": hashes.get("proposal_sha256"),
        "footprint_sha256": hashes.get("footprint_sha256"),
        "entropy_tuple": json.dumps([int(x) for x in entropy_tuple]),
        "derived_surrogate_seed": int(derived_surrogate_seed),
    }
    if extra:
        row.update(extra)
    return row


def summarize_native_arms_v108(
    rows: Sequence[Mapping[str, Any]],
    arms_order: Sequence[str] = ROUND10_8_ARMS_ORDER,
    *,
    quotas_k: Sequence[int] = (8, 12, 16),
) -> dict[str, Any]:
    """Native-only decision table EXCLUDING `UNAVAILABLE` rows from `n_attempts` and abstention ledgers!"""
    out: dict[str, Any] = {}
    ranking: dict[str, Any] = {}
    for m in arms_order:
        all_m = [r for r in rows if r["method"] == m]
        n_unavail = sum(1 for r in all_m if r["verdict"] == "UNAVAILABLE")
        sub = [
            r for r in all_m
            if r["verdict"] != "UNAVAILABLE" and r["realized_truth_type"] != "STRUCTURALLY_UNAVAILABLE_ZERO_FIELD"
        ]
        corr = [r for r in sub if r["realized_truth_type"] == "CORRECT"]
        wrong = [r for r in sub if r["realized_truth_type"] == "WRONG"]
        unrel = [r for r in sub if r["realized_truth_type"] == "NO_CORRESPONDENCE"]
        pnoise = [r for r in sub if r["realized_truth_type"] == "PURE_NOISE_NULL"]

        sup_all = [r for r in sub if r["verdict"] == "SUPPORT"]
        sup_corr = [r for r in corr if r["verdict"] == "SUPPORT"]
        sup_wrong = [r for r in wrong if r["verdict"] == "SUPPORT"]
        sup_unrel = [r for r in unrel if r["verdict"] == "SUPPORT"]
        sup_noise = [r for r in pnoise if r["verdict"] == "SUPPORT"]
        contra_all = [r for r in sub if r["verdict"] == "CONTRADICT"]
        contra_wrong = [r for r in wrong if r["verdict"] == "CONTRADICT"]
        false_contra = [r for r in contra_all if r["realized_truth_type"] != "WRONG"]

        ci_all = [
            r for r in (corr + wrong)
            if r.get("error_ci_low_um") is not None and r.get("error_ci_high_um") is not None and r.get("true_median_error_um") is not None
        ]
        ci_dec = [r for r in ci_all if r["verdict"] in ("SUPPORT", "CONTRADICT")]
        cov_all = sum(1 for r in ci_all if float(r["error_ci_low_um"]) <= float(r["true_median_error_um"]) <= float(r["error_ci_high_um"]))
        cov_dec = sum(1 for r in ci_dec if float(r["error_ci_low_um"]) <= float(r["true_median_error_um"]) <= float(r["error_ci_high_um"]))
        est_outside_ci = sum(
            1 for r in sub
            if r.get("error_estimate_um") is not None and r.get("error_ci_low_um") is not None and r.get("error_ci_high_um") is not None
            and not (float(r["error_ci_low_um"]) - 1e-6 <= float(r["error_estimate_um"]) <= float(r["error_ci_high_um"]) + 1e-6)
        )
        n_bad_sup = len(sup_wrong) + len(sup_unrel) + len(sup_noise)
        out[m] = {
            "n_attempts": len(sub),
            "n_unavailable_excluded": int(n_unavail),
            "correct_supported": f"{len(sup_corr)}/{len(corr)}",
            "correct_retention_rate": round(len(sup_corr) / len(corr), 4) if corr else None,
            "wrong_contradicted": f"{len(contra_wrong)}/{len(wrong)}",
            "wrong_supported": len(sup_wrong),
            "unrelated_supported": len(sup_unrel),
            "noise_supported": len(sup_noise),
            "false_contradict": len(false_contra),
            "n_total_supported": len(sup_all),
            "errors_per_acceptance": round(n_bad_sup / len(sup_all), 4) if sup_all else None,
            "ci_cov_eligible": f"{cov_all}/{len(ci_all)}" if ci_all else None,
            "ci_cov_decided": f"{cov_dec}/{len(ci_dec)}" if ci_dec else None,
            "est_outside_own_ci": int(est_outside_ci),
            "abstain_reasons": dict(Counter(str(r["reason"]) for r in sub if r["verdict"] == "ABSTAIN")),
        }
        ranking[m] = rank_within_native_supports_only(sub, quotas_k) if sub else {}
    return {"native_decision_table": out, "native_support_only_ranking": ranking}


# =============================================================================
# 7. SECTION 5 PARTS 1–4: CLIPPING SYMMETRY, FULL SIGNAL CHALLENGE,
#    UNCONFOUNDED CONTINUOUS PARENTS, INDEPENDENT-PROPOSAL BOUNDARY, & SCREEN
# =============================================================================


def run_part1_clipping_and_invariance_10_8(*, n_null: int = FROZEN_N_NULL_10_8) -> dict[str, Any]:
    """Section 5.1:
    - Symmetric clipping triplets (`none`, `clip_A`, `clip_B`) in BOTH `A_to_B` and `B_to_A`
      with fixed physical masks (`x < 69`) and full-stencil counts (`170/384`, `126/332`).
    - Explicitly compares `exp107_m3_legacy_comparator` (`8/8` `clip_A` bug!) vs
      `exp108_m3_profile_shadow` (`8/8 SUPPORT` on `none`, `0/8 SUPPORT` on `clip_A` & `clip_B`!).
    """
    cv = load_coscientist_verifier_readonly()
    prop_id_ab = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    prop_id_ba = cv.ProposalFit("B_to_A", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    nz, n_xy, mid, dz = 12, 136, 5.5, 0.85

    records: list[dict[str, Any]] = []
    rows_csv: list[dict[str, Any]] = []
    for direction in ("A_to_B", "B_to_A"):
        for j in range(8):
            pitch = (8.640, 9.362)[j % 2]
            rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
            ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
            _ = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
            e1 = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
            vol_y = np.broadcast_to(ta, (nz, n_xy, n_xy)) + e1

            sa_raw = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
            sb_raw = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
            target = cv._make_target_mask(sa_raw.uv_coords_um, "disk", 95.0)
            s_src_r, s_dst_r, prop = (sa_raw, sb_raw, prop_id_ab) if direction == "A_to_B" else (sb_raw, sa_raw, prop_id_ba)
            _, ma, mb = trace_buffered_target_evaluation_voxels(s_src_r, s_dst_r, target, prop)
            n_expected = (384, 332)[j % 2]
            n_clip_expected = (170, 126)[j % 2]

            for miss_side, planes in (("none", []), ("A", [3, 4]), ("B", [7, 8])):
                ob = np.ones_like(vol_y)
                if planes:
                    ob[planes, :, :69] = 0.0
                assert np.all(ob[5:7] == 1.0)
                vs_108 = make_unified_dense_ray_sampler(vol_y, vol_y, obs_vol=ob, pitch_um=pitch)
                s_src_0, s_dst_0, z_aud = reobserve_surfaces_with_unified_ray_d0(vs_108, s_src_r, s_dst_r)
                assert z_aud["A_zero_step"]["n_above_1"] == 0 and z_aud["B_zero_step"]["n_above_1"] == 0

                res_108 = evaluate_m3_profile_shadow_v108(
                    vs_108, s_src_0, s_dst_0, target, prop,
                    surrogate_seed=int(rng["surrogate_seed_int"]),
                    src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null,
                )
                assert res_108["n_original_eligible"] == n_expected, f"Expected {n_expected}, got {res_108['n_original_eligible']}"
                if miss_side != "none":
                    src_is_clipped = (direction == "A_to_B" and miss_side == "A") or (direction == "B_to_A" and miss_side == "B")
                    if src_is_clipped:
                        assert res_108["n_outer_sampled_kept"] == n_clip_expected, (
                            f"Full-stencil count mismatch on {direction} j={j} {miss_side}: {res_108['n_outer_sampled_kept']} != {n_clip_expected}"
                        )
                    assert res_108["verdict"] == "ABSTAIN" and res_108["lost_from_original_frac"] > 0.50, (
                        f"Expected symmetric clip ABSTAIN (>50% loss) on {direction} j={j} {miss_side}, got {res_108['verdict']} loss={res_108['lost_from_original_frac']}"
                    )

                # Run legacy 10.7 comparator only in A_to_B to prove we reproduced the exact historical 8/8 clip_A bug!
                leg_v = None
                leg_lost = None
                if direction == "A_to_B":
                    vs_107 = _make_dense_volume_sampler(vol_y, vol_y, obs_vol=ob, pitch_um=pitch)
                    res_107 = evaluate_m3_outward_depth_shadow(
                        vs_107, s_src_r, s_dst_r, target, prop,
                        surrogate_seed=int(rng["surrogate_seed_int"]),
                        src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null,
                    )
                    leg_v = res_107["verdict"]
                    leg_lost = res_107["lost_support_frac"]

                records.append({
                    "world": j, "pitch_um": pitch, "direction": direction, "missing_side": miss_side,
                    "n_original_eligible": res_108["n_original_eligible"],
                    "n_outer_sampled_kept": res_108["n_outer_sampled_kept"],
                    "n_final_fitted": res_108["n_final_fitted"],
                    "lost_from_original_frac": res_108["lost_from_original_frac"],
                    "m3_108_verdict": res_108["verdict"], "m3_108_reason": res_108["reason"],
                    "m3_108_failure_flags": res_108["failure_flags"],
                    "m3_107_legacy_verdict": leg_v, "m3_107_legacy_lost_reported": leg_lost,
                    "entropy_tuple": rng["entropy_tuple"], "derived_surrogate_seed": int(rng["surrogate_seed_int"]),
                })
                hashes = compute_case_artifact_hashes(
                    mask_src=ma, mask_dst=mb, eval_landmarks_mask=target, truth=None, proposal=prop
                )
                rows_csv.append(_pack_dev_csv_row_10_8(
                    block="CLIP_symmetry_audit",
                    case_id=f"CLIP_{direction}_w{j:02d}_{miss_side}",
                    parent_source_id=f"TOY_WORLD_{j:02d}",
                    noise_mode="common_noise_volume",
                    overlap_geom="flat_dz0p85",
                    pitch_um=pitch,
                    direction=direction,
                    condition=f"clip_{direction}_{miss_side}",
                    realized_truth_type="CORRECT",
                    true_median_error_um=0.0,
                    arm_d=res_108,
                    hashes=hashes,
                    entropy_tuple=rng["entropy_tuple"],
                    derived_surrogate_seed=int(rng["surrogate_seed_int"]),
                ))

    by_dir_side = {
        f"{d}|{s}": dict(Counter(r["m3_108_verdict"] for r in records if r["direction"] == d and r["missing_side"] == s))
        for d in ("A_to_B", "B_to_A")
        for s in ("none", "A", "B")
    }
    legacy_ab = {
        s: dict(Counter(r["m3_107_legacy_verdict"] for r in records if r["direction"] == "A_to_B" and r["missing_side"] == s))
        for s in ("none", "A", "B")
    }
    return {
        "n_cases": len(records),
        "m3_108_outcomes_by_dir_and_clip": by_dir_side,
        "m3_107_legacy_ab_outcomes": legacy_ab,
        "both_directions_clip_symmetric_abstain": all(
            by_dir_side[f"{d}|{s}"].get("SUPPORT", 0) == 0 for d in ("A_to_B", "B_to_A") for s in ("A", "B")
        ),
        "uncut_identity_retained_total": sum(by_dir_side[f"{d}|none"].get("SUPPORT", 0) for d in ("A_to_B", "B_to_A")),
        "records": records,
        "rows_csv": rows_csv,
    }


def run_part2_full_signal_model_challenge_10_8(
    *,
    n_worlds: int = 8,
    n_null: int = FROZEN_N_NULL_10_8,
) -> dict[str, Any]:
    """Section 5.2: Full `DEPTH_PROFILE_FIXTURES` signal-model challenge + extended adverse battery!

    Includes `copied_mean` (`w=0.55, 1.0`), `copy_A` & `copy_B` (`w=0.25, 0.55, 1.0`), smooth
    `w in {0.25, 0.55, 1.0, 1.5, 2.0, 3.0}` (`unrelated`, `wrong34`, `valid18`), `true0` (`0.25, 0.55`),
    `third_sheet_interception`, `empty_clipped_depth`, `thin_merged_sheet_true/wrong38`,
    `constant_common_structure`, `psf_mismatch_0p35_true/1p15_unrel`, **unequal side blur**,
    `correlated_3d_noise_only/unrel`, and **asymmetric partial masks**.
    """
    cv = load_coscientist_verifier_readonly()
    prop_zero = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    nz, n_xy, mid, dz = 12, 136, 5.5, 0.85

    expected_conditions: list[str] = []
    for w in (0.25, 0.55, 1.00, 1.50, 2.00, 3.00):
        expected_conditions.extend([f"w{w:.2f}|unrelated", f"w{w:.2f}|wrong34", f"w{w:.2f}|valid18"])
        if w in (0.55, 1.00):
            expected_conditions.append(f"w{w:.2f}|copied_mean")
        if w in (0.25, 0.55, 1.00):
            expected_conditions.extend([f"w{w:.2f}|copy_A", f"w{w:.2f}|copy_B"])
        if w in (0.25, 0.55):
            expected_conditions.append(f"w{w:.2f}|true0")
    expected_conditions.append("w0.25|common_white_noise_only")

    # --- 2A. All 8 exposed worlds across full width spectrum + copied mean/A/B ---
    for j in range(int(n_worlds)):
        pitch = (8.640, 9.362)[j % 2]
        rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
        ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        tb = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        e1 = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
        ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
        dv = np.array([math.sin(ang), math.cos(ang)])
        t18 = ndi.shift(ta, (18.0 / pitch) * dv, order=3, mode="reflect")
        t34 = ndi.shift(ta, (34.0 / pitch) * dv, order=3, mode="reflect")

        s_ra = cv._build_surface_grid("A", e1, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
        s_rb = cv._build_surface_grid("B", e1, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
        target = cv._make_target_mask(s_ra.uv_coords_um, "disk", 95.0)
        _, ma, mb = trace_buffered_target_evaluation_voxels(s_ra, s_rb, target, prop_zero)

        for w in (0.25, 0.55, 1.00, 1.50, 2.00, 3.00):
            mix = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / w)))[:, None, None]
            base_u = (1.0 - mix) * ta + mix * tb + e1
            cond_defs: list[Tuple[str, str, Optional[float], np.ndarray]] = [
                ("unrelated", "NO_CORRESPONDENCE", None, base_u),
                ("wrong34", "WRONG", 34.0, (1.0 - mix) * ta + mix * t34 + e1),
                ("valid18", "CORRECT", 18.0, (1.0 - mix) * ta + mix * t18 + e1),
            ]
            if w in (0.55, 1.00):
                ym = base_u.copy()
                ym[[3, 4, 7, 8]] = 0.5 * (ta + tb) + e1[[3, 4, 7, 8]]
                cond_defs.append(("copied_mean", "NO_CORRESPONDENCE", None, ym))
            if w in (0.25, 0.55, 1.00):
                ya = base_u.copy()
                ya[[3, 4, 7, 8]] = ta + e1[[3, 4, 7, 8]]
                yb = base_u.copy()
                yb[[3, 4, 7, 8]] = tb + e1[[3, 4, 7, 8]]
                cond_defs.extend([("copy_A", "NO_CORRESPONDENCE", None, ya), ("copy_B", "NO_CORRESPONDENCE", None, yb)])
            if w in (0.25, 0.55):
                cond_defs.append(("true0", "CORRECT", 0.0, np.broadcast_to(ta, (nz, n_xy, n_xy)) + e1))
            if w == 0.25:
                cond_defs.append(("common_white_noise_only", "PURE_NOISE_NULL", None, e1))

            for cname, truth_t, err_um, vol_y in cond_defs:
                sa = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                sb = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                vsamp = make_unified_dense_ray_sampler(vol_y, vol_y, pitch_um=pitch)
                sa_0, sb_0, _ = reobserve_surfaces_with_unified_ray_d0(vsamp, sa, sb)
                truth_d = {
                    "truth_type": truth_t,
                    "true_median_error_um": err_um,
                    "n_truth_observable": int(np.count_nonzero(target)) if err_um is not None else 0,
                    "eligible_landmark_ids": np.flatnonzero(target) if err_um is not None else np.empty(0, dtype=np.int64),
                    "per_pixel_error_map": np.where(target, float(err_um), np.nan) if err_um is not None else np.full(target.shape, np.nan),
                }
                cid = f"SIG108_w{j:02d}_w{w:.2f}_{cname}"
                ev = evaluate_all_round10_8_arms(
                    vsamp, sa_0, sb_0, target, prop_zero,
                    case_id=cid, surrogate_seed=int(rng["surrogate_seed_int"]),
                    src_buffered_mask=ma, dst_buffered_mask=mb,
                    truth_post_eval_only=truth_d, n_null=n_null,
                    run_legacy_106_op_null=(w in (0.55, 1.00) and cname in ("unrelated", "wrong34", "valid18", "copied_mean")),
                    run_legacy_107_m3=(w in (0.55, 1.00, 1.50, 2.00, 3.00) and cname in ("unrelated", "copied_mean", "wrong34")),
                    run_excl_both=False,
                )
                if ev["conflict_entry"] is not None:
                    conflicts.append(ev["conflict_entry"])
                for _, a_d in ev["arms"].items():
                    rows.append(_pack_dev_csv_row_10_8(
                        block="F_signal_model_challenge",
                        case_id=cid,
                        parent_source_id=f"TOY_WORLD_{j:02d}",
                        noise_mode="common_noise_volume",
                        overlap_geom=f"flat_dz0p85_w{w:.2f}",
                        pitch_um=pitch,
                        direction="A_to_B",
                        condition=f"w{w:.2f}|{cname}",
                        realized_truth_type=truth_t,
                        true_median_error_um=err_um,
                        arm_d=a_d,
                        hashes=ev["artifact_hashes"],
                        entropy_tuple=rng["entropy_tuple"],
                        derived_surrogate_seed=int(rng["surrogate_seed_int"]),
                    ))

    # --- 2B. Extended adverse stress suite (4 crossed-phase sources, root 1068000!) ---
    ext_expected = [
        "third_sheet_interception", "empty_clipped_depth", "thin_merged_sheet_true", "thin_merged_sheet_wrong_38um",
        "constant_common_structure", "psf_mismatch_1p15_unrel", "psf_mismatch_0p35_true",
        "unequal_side_blur_unrel", "unequal_side_blur_true",
        "correlated_3d_noise_only", "correlated_3d_noise_unrel",
        "asym_partial_mask_30pct_unrel", "asym_partial_mask_30pct_true",
    ]
    expected_conditions.extend(ext_expected)
    nz_e, mid_e = 18, 8.5
    phases = (0.0, 0.25, 0.50, 0.75)
    for j in range(4):
        pitch = (8.640, 9.362)[j % 2]
        phase = phases[(j + 1) % 4]
        rng = spawn_role_rngs_10_8(EXP_NS_10_8_SIGNAL_CHALLENGE, source_id=j, cell_id=0)
        ta = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        tb = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        e_w = rng["noise_1"].normal(0.0, 0.45, size=(nz_e, n_xy, n_xy))
        e_corr = _generate_correlated_3d_noise((nz_e, n_xy, n_xy), sigma_vx=2.2, std=0.55, rng=rng["noise_2"])
        zz_e = np.arange(nz_e, dtype=np.float64)[:, None, None]
        z_c = mid_e + phase
        mix_e = 1.0 / (1.0 + np.exp(-(zz_e - z_c) / 0.55))
        t38 = ndi.shift(ta, (38.0 / pitch) * np.array([0.8, 0.6]), order=3, mode="reflect")

        vol_third = (1.0 - mix_e) * ta + mix_e * tb + e_w
        gap_env = np.exp(-0.5 * ((zz_e - (z_c + 1.25)) / 0.35) ** 2)
        vol_third = vol_third * (1.0 - 0.9 * gap_env) - 2.6 * gap_env
        vol_third = np.where(zz_e >= (z_c + 1.65), ta + e_w, vol_third)

        obs_clipped = (np.abs(zz_e - z_c) <= 1.2).astype(np.float64) * np.ones((nz_e, n_xy, n_xy), dtype=np.float64)
        vol_clipped = (1.0 - mix_e) * ta + mix_e * tb + e_w

        ea_th = np.exp(-0.5 * ((zz_e - (z_c - 0.175)) / 0.45) ** 2)
        eb_th = np.exp(-0.5 * ((zz_e - (z_c + 0.175)) / 0.45) ** 2)
        vol_thin_true = (ea_th + eb_th) * ta + e_w
        vol_thin_wrong38 = ea_th * ta + eb_th * t38 + e_w

        yy_g, xx_g = np.meshgrid(np.linspace(-1, 1, n_xy), np.linspace(-1, 1, n_xy), indexing="ij")
        vol_const = np.broadcast_to((4.0 + 0.25 * xx_g - 0.15 * yy_g)[None, :, :], (nz_e, n_xy, n_xy)) + e_w

        vol_psf_unrel = ndi.gaussian_filter((1.0 - mix_e) * ta + mix_e * tb, sigma=(1.15, 0.35, 0.35)) + e_w
        vol_psf_true = ndi.gaussian_filter(np.broadcast_to(ta, (nz_e, n_xy, n_xy)), sigma=(0.35, 0.35, 0.35)) + e_w

        # Unequal side blur: A blurred at 0.35, B blurred at 1.05 laterally/axially!
        ta_b = ndi.gaussian_filter(ta, sigma=0.35)
        tb_un_b = ndi.gaussian_filter(tb, sigma=1.05)
        ta_tr_b = ndi.gaussian_filter(ta, sigma=1.05)
        vol_uneq_unrel = (1.0 - mix_e) * ta_b + mix_e * tb_un_b + e_w
        vol_uneq_true = (1.0 - mix_e) * ta_b + mix_e * ta_tr_b + e_w

        # Sub-50%-loss asymmetric partial outer-A mask (central A untouched on all 4 phases; ~26-33% target loss)
        obs_asym = np.ones((nz_e, n_xy, n_xy), dtype=np.float64)
        obs_asym[(zz_e[:, 0, 0] < z_c - 1.4), :, :64] = 0.0
        vol_asym_unrel = (1.0 - mix_e) * ta + mix_e * tb + e_w
        vol_asym_true = np.broadcast_to(ta, (nz_e, n_xy, n_xy)) + e_w

        ext_cases = [
            ("third_sheet_interception", "NO_CORRESPONDENCE", None, 0.85, vol_third, None),
            ("empty_clipped_depth", "NO_CORRESPONDENCE", None, 0.85, vol_clipped, obs_clipped),
            ("thin_merged_sheet_true", "CORRECT", 0.0, 0.35, vol_thin_true, None),
            ("thin_merged_sheet_wrong_38um", "WRONG", 38.0, 0.35, vol_thin_wrong38, None),
            ("constant_common_structure", "PURE_NOISE_NULL", None, 0.85, vol_const, None),
            ("psf_mismatch_1p15_unrel", "NO_CORRESPONDENCE", None, 0.85, vol_psf_unrel, None),
            ("psf_mismatch_0p35_true", "CORRECT", 0.0, 0.85, vol_psf_true, None),
            ("unequal_side_blur_unrel", "NO_CORRESPONDENCE", None, 0.85, vol_uneq_unrel, None),
            ("unequal_side_blur_true", "CORRECT", 0.0, 0.85, vol_uneq_true, None),
            ("correlated_3d_noise_only", "PURE_NOISE_NULL", None, 0.85, e_corr.copy(), None),
            ("correlated_3d_noise_unrel", "NO_CORRESPONDENCE", None, 0.85, (1.0 - mix_e) * ta + mix_e * tb + e_corr, None),
            ("asym_partial_mask_30pct_unrel", "NO_CORRESPONDENCE", None, 0.85, vol_asym_unrel, obs_asym),
            ("asym_partial_mask_30pct_true", "CORRECT", 0.0, 0.85, vol_asym_true, obs_asym),
        ]
        for cname, truth_t, err_um, dz_c, vol_y, obs_y in ext_cases:
            sa = cv._build_surface_grid("A", vol_y, pitch, pitch, 480.0, pitch * (z_c - 0.5 * dz_c))
            sb = cv._build_surface_grid("B", vol_y, pitch, pitch, 480.0, pitch * (z_c + 0.5 * dz_c))
            target = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, target, prop_zero)
            vsamp = make_unified_dense_ray_sampler(vol_y, vol_y, obs_vol=obs_y, pitch_um=pitch)
            sa_0, sb_0, _ = reobserve_surfaces_with_unified_ray_d0(vsamp, sa, sb)
            truth_d = {
                "truth_type": truth_t, "true_median_error_um": err_um,
                "n_truth_observable": int(np.count_nonzero(target)) if err_um is not None else 0,
                "eligible_landmark_ids": np.flatnonzero(target) if err_um is not None else np.empty(0, dtype=np.int64),
                "per_pixel_error_map": np.where(target, float(err_um), np.nan) if err_um is not None else np.full(target.shape, np.nan),
            }
            cid = f"ADV108_w{j:02d}_ph{phase:.2f}_{cname}"
            ev = evaluate_all_round10_8_arms(
                vsamp, sa_0, sb_0, target, prop_zero,
                case_id=cid, surrogate_seed=int(rng["surrogate_seed_int"]),
                src_buffered_mask=ma, dst_buffered_mask=mb,
                truth_post_eval_only=truth_d, n_null=n_null,
                run_legacy_106_op_null=False, run_legacy_107_m3=False, run_excl_both=False,
            )
            if ev["conflict_entry"] is not None:
                conflicts.append(ev["conflict_entry"])
            for _, a_d in ev["arms"].items():
                rows.append(_pack_dev_csv_row_10_8(
                    block="F_adverse_stress_suite",
                    case_id=cid,
                    parent_source_id=f"ADV108_SRC_{j:02d}",
                    noise_mode="common_noise_volume",
                    overlap_geom=f"adv_dz{dz_c:.2f}_ph{phase:.2f}",
                    pitch_um=pitch,
                    direction="A_to_B",
                    condition=cname,
                    realized_truth_type=truth_t,
                    true_median_error_um=err_um,
                    arm_d=a_d,
                    hashes=ev["artifact_hashes"],
                    entropy_tuple=rng["entropy_tuple"],
                    derived_surrogate_seed=int(rng["surrogate_seed_int"]),
                ))

    # --- 2C. Fail-closed Hard Stop-Gate (MUST verify EVERY expected condition is present!) ---
    present_conds = {r["condition"] for r in rows}
    missing_conds = sorted(set(expected_conditions) - present_conds)
    assert not missing_conds, f"MISSING EXPECTED CONDITIONS IN SIGNAL CHALLENGE: {missing_conds}"

    cond_table: dict[str, Any] = {}
    for c_k in sorted(expected_conditions):
        cond_table[c_k] = {}
        for m_k in ("exp106_a4_affine", "exp106_a4_operator_null", "exp107_m3_legacy_comparator", "exp108_a4_unified_op_null", "exp108_m2_cond_null", "exp108_m3_profile_shadow", "exp108_m3_with_m2_veto"):
            sub = [r for r in rows if r["condition"] == c_k and r["method"] == m_k and r["verdict"] != "UNAVAILABLE"]
            if not sub:
                continue
            cond_table[c_k][m_k] = {
                "n": len(sub),
                "support": sum(1 for r in sub if r["verdict"] == "SUPPORT"),
                "contradict": sum(1 for r in sub if r["verdict"] == "CONTRADICT"),
                "abstain": sum(1 for r in sub if r["verdict"] == "ABSTAIN"),
                "reasons": dict(Counter(r["reason"] for r in sub)),
            }

    m3_rows = [r for r in rows if r["method"] == "exp108_m3_profile_shadow" and r["verdict"] != "UNAVAILABLE"]
    m3_neg_false_sup = {
        c_k: sum(1 for r in m3_rows if r["condition"] == c_k and r["realized_truth_type"] != "CORRECT" and r["verdict"] == "SUPPORT")
        for c_k in expected_conditions
        if any(r["condition"] == c_k and r["realized_truth_type"] != "CORRECT" for r in m3_rows)
    }
    m3_false_contra = sum(1 for r in m3_rows if r["realized_truth_type"] != "WRONG" and r["verdict"] == "CONTRADICT")
    m3_over_half_loss_sup = sum(1 for r in m3_rows if r["verdict"] != "ABSTAIN" and float(r["lost_from_original_frac"] or 0.0) > 0.50)
    m3_true0_sup = sum(1 for r in m3_rows if r["condition"].endswith("|true0") and r["verdict"] == "SUPPORT")
    m3_valid18_sup = sum(1 for r in m3_rows if r["condition"].endswith("|valid18") and r["verdict"] == "SUPPORT")
    m3_thin_wrong_nonabs = sum(1 for r in m3_rows if r["condition"] == "thin_merged_sheet_wrong_38um" and r["verdict"] != "ABSTAIN")

    stop_gate = {
        "missing_expected_conditions": missing_conds,
        "m3_total_false_supports_all_negatives": int(sum(m3_neg_false_sup.values())),
        "m3_false_supports_by_condition": m3_neg_false_sup,
        "m3_false_contradictions": int(m3_false_contra),
        "m3_decisions_with_over_50pct_original_loss": int(m3_over_half_loss_sup),
        "m3_true0_retained": int(m3_true0_sup),
        "m3_valid18_shifted_retained": int(m3_valid18_sup),
        "m3_thin_merged_sheet_wrong38_non_abstain": int(m3_thin_wrong_nonabs),
        "hard_falsifier_stop_gate_passed": bool(
            (not missing_conds)
            and sum(m3_neg_false_sup.values()) == 0
            and m3_false_contra == 0
            and m3_over_half_loss_sup == 0
            and m3_true0_sup > 0
            and m3_valid18_sup > 0
            and m3_thin_wrong_nonabs == 0
        ),
    }

    return {
        "expected_conditions": expected_conditions,
        "condition_table": cond_table,
        "stop_gate": stop_gate,
        "native_summary": summarize_native_arms_v108(rows, ROUND10_8_ARMS_ORDER, quotas_k=(12, 24, 32)),
        "rows": rows,
        "conflicts": conflicts,
    }


def _reverse_scene_same_acquisition(scene: Any, vol_c: np.ndarray, pitch_um: float) -> dict[str, Any]:
    """Reverse direction (`B_to_A`) on the VERY SAME noisy 3D acquisition `vol_c`!"""
    cv = load_coscientist_verifier_readonly()
    # Build A and B surfaces from the exact same vol_c, then swap src/dst and fit B_to_A independently!
    surf_a = _build_surface_from_z_profile(cv, "A", vol_c, pitch_um, pitch_um, scene.grid_half_um, scene.z_profile_a_fn, scene.gap_mask_a)
    surf_b = _build_surface_from_z_profile(cv, "B", vol_c, pitch_um, scene.sample_pitch_b_um, scene.grid_half_um, scene.z_profile_b_fn, scene.gap_mask_b)
    # Match target disk on B
    tgt_b = cv._make_target_mask(surf_b.uv_coords_um, scene.target_shape, float(scene.target_radius_um))
    r_a = np.hypot(surf_a.uv_coords_um[..., 0], surf_a.uv_coords_um[..., 1])
    r_b = np.hypot(surf_b.uv_coords_um[..., 0], surf_b.uv_coords_um[..., 1])
    excl_r = min(float(scene.target_radius_um) + 250.0, 415.0)
    exact_excl = np.union1d(
        surf_b.footprint.voxels_for_mask(r_b <= excl_r),
        surf_a.footprint.voxels_for_mask(r_a <= min(excl_r + 65.0, 425.0)),
    )
    prop_ba, _, _, _ = fit_surrounding_proposal_bidirectional_v3(
        surf_a, surf_b, direction="B_to_A", target_voxels_exclude=exact_excl
    )
    _, buf_src, buf_dst = trace_buffered_target_evaluation_voxels(
        surf_b, surf_a, tgt_b, prop_ba, search_radius_um=65.0, include_dog_buffer=True
    )
    if prop_ba.v_fit_ids.size > 0:
        ts = np.any(np.isin(surf_b.footprint.voxel_ids, prop_ba.v_fit_ids) & (surf_b.footprint.voxel_ids >= 0) & (surf_b.footprint.weights > 0), axis=-1)
        td = np.any(np.isin(surf_a.footprint.voxel_ids, prop_ba.v_fit_ids) & (surf_a.footprint.voxel_ids >= 0) & (surf_a.footprint.weights > 0), axis=-1)
        buf_src &= ~ts
        buf_dst &= ~td
    truth_ba = _compute_observable_truth_for_proposal(
        cv, surf_b, surf_a, tgt_b, prop_ba, scene.dfield,
        direction="B_to_A", is_unrelated=scene.is_unrelated, is_pure_noise=scene.is_pure_noise,
        jump_mag=scene.jump_mag_um,
    )
    return {
        "surface_src": surf_b, "surface_dst": surf_a, "target_mask": tgt_b,
        "buffered_src_mask": buf_src, "buffered_dst_mask": buf_dst,
        "proposal": prop_ba, "truth": truth_ba,
    }


def run_part3_unconfounded_continuous_parents_10_8(*, n_null: int = FROZEN_N_NULL_10_8) -> dict[str, Any]:
    """Section 4 Row 6: Orthogonal 4-parent continuous panel!

    - Decouples pitch (`8.640` / `9.362`), fold sign (`+14` / `-14` across ALL classes!), and class.
    - Includes **`separated unrelated`** AND **`wrong pinch` on BOTH `+` and `-` fold signs**.
    - Reverses direction (`A_to_B` and `B_to_A`) on the **VERY SAME noisy 3D acquisition**!
    """
    # (cell_id, pitch, og, fz_amp, intend, jump, is_unrel, rot_d, shr)
    orth_cells = [
        (0, 8.640, "separated_dz2p50", 0.0, "CORRECT", 0.0, False, +8.0, +0.06),
        (1, 9.362, "separated_dz2p50", 0.0, "NO_CORRESPONDENCE", 0.0, True, 0.0, 0.0),
        (2, 8.640, "tilted_partial_overlap", 0.0, "CORRECT", 10.0, False, +8.0, -0.06),
        (3, 9.362, "tilted_partial_overlap", 0.0, "WRONG", 34.0, False, -12.0, +0.08),
        (4, 8.640, "asymmetric_pinch_fold", +14.0, "CORRECT", 0.0, False, +7.0, +0.05),
        (5, 9.362, "asymmetric_pinch_fold", -14.0, "CORRECT", 0.0, False, -7.0, -0.05),
        (6, 9.362, "asymmetric_pinch_fold", +14.0, "WRONG", 34.0, False, +12.0, +0.08),
        (7, 8.640, "asymmetric_pinch_fold", -14.0, "WRONG", 34.0, False, -12.0, -0.08),
    ]
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    dir_pitch_pairs: list[Tuple[int, float]] = []

    for p_idx in range(4):
        fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[p_idx % 2]
        parent = materialize_continuous_parent_source(
            experiment_ns=EXP_NS_10_8_CONTINUOUS_PARENTS, source_idx=p_idx, texture_family=fam
        )
        for cid, pitch, og, fz_amp, intend, jmp, is_u, rot_d, shr in orth_cells:
            sc = realize_scene_from_continuous_parent(
                parent, experiment_ns=EXP_NS_10_8_CONTINUOUS_PARENTS, source_idx=p_idx, cell_id=cid,
                scene_id=f"{parent.parent_source_id}_c{cid:02d}_{og}_fz{int(fz_amp):+d}_{intend}",
                pitch_um=pitch, direction="A_to_B", overlap_geom=og, target_shape="disk", target_radius_um=95.0,
                intended_variant=intend, jump_um=jmp, local_rot_rad=math.radians(rot_d), local_shear=shr,
                is_unrelated=is_u, fold_z_amp_um=fz_amp,
            )
            obs_ab = observe_immutable_scene(sc, "common_noise_volume")
            vol_c = sc.sig_vol + sc.noise_vol_1
            obs_ba = _reverse_scene_same_acquisition(sc, vol_c, pitch)
            vsamp = make_unified_dense_ray_sampler(vol_c, vol_c, pitch_um=pitch)

            for d_lbl, obs_d in (("A_to_B", obs_ab), ("B_to_A", obs_ba)):
                dir_pitch_pairs.append((0 if d_lbl == "A_to_B" else 1, float(pitch)))
                sa_0, sb_0, _ = reobserve_surfaces_with_unified_ray_d0(vsamp, obs_d["surface_src"], obs_d["surface_dst"])
                case_id = f"{sc.scene_id}_{d_lbl}"
                ev = evaluate_all_round10_8_arms(
                    vsamp, sa_0, sb_0, obs_d["target_mask"], obs_d["proposal"],
                    case_id=case_id, surrogate_seed=sc.surrogate_seed,
                    src_buffered_mask=obs_d["buffered_src_mask"], dst_buffered_mask=obs_d["buffered_dst_mask"],
                    truth_post_eval_only=obs_d["truth"], n_null=n_null,
                    run_legacy_106_op_null=False, run_legacy_107_m3=False, run_excl_both=True,
                )
                if ev["conflict_entry"] is not None:
                    conflicts.append(ev["conflict_entry"])
                for _, a_d in ev["arms"].items():
                    rows.append(_pack_dev_csv_row_10_8(
                        block="C_unconfounded_parents_10_8",
                        case_id=case_id,
                        parent_source_id=parent.parent_source_id,
                        noise_mode="common_noise_volume",
                        overlap_geom=og,
                        pitch_um=pitch,
                        direction=d_lbl,
                        condition=f"{og}|fz{int(fz_amp):+d}|{intend}",
                        realized_truth_type=obs_d["truth"]["truth_type"],
                        true_median_error_um=obs_d["truth"]["true_median_error_um"],
                        arm_d=a_d,
                        hashes=ev["artifact_hashes"],
                        entropy_tuple=sc.entropy_tuple,
                        derived_surrogate_seed=sc.surrogate_seed,
                    ))

    # Assert ZERO pitch-direction confounding!
    dp_arr = np.asarray(dir_pitch_pairs, dtype=np.float64)
    corr_dp = float(np.corrcoef(dp_arr[:, 0], dp_arr[:, 1])[0, 1])
    assert abs(corr_dp) < 1e-12, f"Direction/pitch confounded: corr={corr_dp}"

    m3_by_geom: dict[str, Any] = {}
    for og in ("separated_dz2p50", "tilted_partial_overlap", "asymmetric_pinch_fold"):
        sub = [r for r in rows if r["method"] == "exp108_m3_profile_shadow" and r["overlap_geom"] == og]
        c_s = [r for r in sub if r["realized_truth_type"] == "CORRECT"]
        w_s = [r for r in sub if r["realized_truth_type"] == "WRONG"]
        u_s = [r for r in sub if r["realized_truth_type"] == "NO_CORRESPONDENCE"]
        m3_by_geom[og] = {
            "correct_supported": f"{sum(1 for r in c_s if r['verdict']=='SUPPORT')}/{len(c_s)}",
            "wrong_contradicted": f"{sum(1 for r in w_s if r['verdict']=='CONTRADICT')}/{len(w_s)}",
            "wrong_supported": sum(1 for r in w_s if r["verdict"] == "SUPPORT"),
            "unrelated_supported": sum(1 for r in u_s if r["verdict"] == "SUPPORT"),
        }

    return {
        "n_physical_cells": 4 * len(orth_cells),
        "n_directed_instances": 4 * len(orth_cells) * 2,
        "corr_direction_pitch": round(corr_dp, 12),
        "same_acquisition_reversal": True,
        "native_summary": summarize_native_arms_v108(rows, ROUND10_8_ARMS_ORDER, quotas_k=(8, 12, 16)),
        "m3_by_overlap_geom": m3_by_geom,
        "rows": rows,
        "conflicts": conflicts,
    }


def run_part4_near_boundary_indep_and_diag_ladder_10_8(*, n_null: int = FROZEN_N_NULL_10_8) -> dict[str, Any]:
    """Section 5.3 / Item 3:
    1. Paired near-boundary comparison using **independently fitted surrounding-ring proposals**
       (ZERO truth override!).
    2. Diagnostic-only truth-constructed `25.0 µm` ladder (`diagnostic_only_truth_constructed_proposal = True`).
    """
    indep_records: list[dict[str, Any]] = []
    rows_csv: list[dict[str, Any]] = []
    jumps = (0.0, 18.0, 23.0, 25.0, 27.0, 34.0)
    for p_idx in range(2):
        fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[p_idx % 2]
        pitch = (8.640, 9.362)[p_idx % 2]
        parent = materialize_continuous_parent_source(
            experiment_ns=EXP_NS_10_8_NEAR_BOUNDARY, source_idx=p_idx, texture_family=fam
        )
        for j_i, jmp in enumerate(jumps):
            sc = realize_scene_from_continuous_parent(
                parent, experiment_ns=EXP_NS_10_8_NEAR_BOUNDARY, source_idx=p_idx, cell_id=j_i,
                scene_id=f"INDEP_BND_P{p_idx}_j{int(jmp)}um",
                pitch_um=pitch, direction="A_to_B", overlap_geom="separated_dz2p50",
                target_shape="disk", target_radius_um=95.0,
                intended_variant="CORRECT" if jmp <= 25.0 else "WRONG",
                jump_um=jmp, noise_std=0.40,
            )
            obs_ab = observe_immutable_scene(sc, "common_noise_volume")
            vol_c = sc.sig_vol + sc.noise_vol_1
            vsamp = make_unified_dense_ray_sampler(vol_c, vol_c, pitch_um=pitch)
            sa_0, sb_0, _ = reobserve_surfaces_with_unified_ray_d0(vsamp, obs_ab["surface_src"], obs_ab["surface_dst"])
            ev = evaluate_all_round10_8_arms(
                vsamp, sa_0, sb_0, obs_ab["target_mask"], obs_ab["proposal"],
                case_id=sc.scene_id, surrogate_seed=sc.surrogate_seed,
                src_buffered_mask=obs_ab["buffered_src_mask"], dst_buffered_mask=obs_ab["buffered_dst_mask"],
                truth_post_eval_only=obs_ab["truth"], n_null=n_null,
                run_legacy_106_op_null=False, run_legacy_107_m3=False, run_excl_both=False,
            )
            m3 = ev["arms"]["exp108_m3_profile_shadow"]
            indep_records.append({
                "case_id": sc.scene_id,
                "proposal_source": "independent_disjoint_surrounding_ring",
                "jump_um": float(jmp),
                "realized_truth_type": obs_ab["truth"]["truth_type"],
                "true_median_error_um": obs_ab["truth"]["true_median_error_um"],
                "m3_verdict": m3["verdict"], "m3_reason": m3["reason"],
                "m3_est_um": m3["error_estimate_um"],
                "m3_ci_um": None if m3["error_ci_low_um"] is None else [m3["error_ci_low_um"], m3["error_ci_high_um"]],
                "m3_point_naturally_in_ci": m3["point_naturally_inside_unclamped_ci"],
                "entropy_tuple": sc.entropy_tuple, "derived_surrogate_seed": sc.surrogate_seed,
            })
            for _, a_d in ev["arms"].items():
                rows_csv.append(_pack_dev_csv_row_10_8(
                    block="N_indep_proposal_near_boundary",
                    case_id=sc.scene_id, parent_source_id=parent.parent_source_id,
                    noise_mode="common_noise_volume", overlap_geom="separated_dz2p50",
                    pitch_um=pitch, direction="A_to_B", condition=f"indep_j{int(jmp)}um",
                    realized_truth_type=obs_ab["truth"]["truth_type"],
                    true_median_error_um=obs_ab["truth"]["true_median_error_um"],
                    arm_d=a_d, hashes=ev["artifact_hashes"],
                    entropy_tuple=sc.entropy_tuple, derived_surrogate_seed=sc.surrogate_seed,
                ))

    # Diagnostic-only truth-constructed ladder (EXPLICITLY marked diagnostic_only!)
    diag_ladder: list[dict[str, Any]] = []
    targets_um = (18.0, 23.0, 24.5, 25.0, 25.5, 27.0, 34.0)
    parent_l = materialize_continuous_parent_source(
        experiment_ns=EXP_NS_10_8_TRUTH_LADDER, source_idx=0, texture_family="F3_voronoi_cellular"
    )
    base_sc = realize_scene_from_continuous_parent(
        parent_l, experiment_ns=EXP_NS_10_8_TRUTH_LADDER, source_idx=0, cell_id=0,
        scene_id="DIAG_LADDER_BASE", pitch_um=8.640, direction="A_to_B", overlap_geom="separated_dz2p50",
        target_shape="disk", target_radius_um=95.0, intended_variant="CORRECT", jump_um=0.0, noise_std=0.40,
    )
    obs_b = observe_immutable_scene(base_sc, "common_noise_volume")
    vol_l = base_sc.sig_vol + base_sc.noise_vol_1
    vs_l = make_unified_dense_ray_sampler(vol_l, vol_l, pitch_um=8.640)
    sa_l, sb_l, _ = reobserve_surfaces_with_unified_ray_d0(vs_l, obs_b["surface_src"], obs_b["surface_dst"])
    ey_b, ex_b = np.where(base_sc.target_mask & base_sc.ref_surf_src.valid_mask)
    suv_b = base_sc.ref_surf_src.uv_coords_um[ey_b, ex_b]
    td_b, _, _, ok_b = base_sc.dfield.invert_forward(suv_b)
    X_ls = np.column_stack([suv_b[ok_b], np.ones(int(np.count_nonzero(ok_b)))])
    coef_ls, _, _, _ = np.linalg.lstsq(X_ls, td_b[ok_b], rcond=None)
    base_A, base_t = coef_ls[:2, :].T.copy(), coef_ls[2, :].copy()
    u_dir = np.array([math.cos(0.35), math.sin(0.35)], dtype=np.float64)

    for ti, te in enumerate(targets_um):
        lo_s, hi_s = 0.0, float(te) + 15.0
        best_sc, best_e = None, 1e9
        for _ in range(28):
            ms = 0.5 * (lo_s + hi_s)
            sc_t = recompute_truth_and_retrace_after_override(base_sc, base_A, base_t + ms * u_dir)
            ec = sc_t.truth["true_median_error_um"]
            if ec is None:
                hi_s = ms
                continue
            if abs(float(ec) - te) < abs(best_e - te):
                best_e, best_sc = float(ec), sc_t
            if float(ec) < te:
                lo_s = ms
            else:
                hi_s = ms
        if abs(te - SYNTH_TRUTH_TOL_UM) < 1e-9 and best_e > SYNTH_TRUTH_TOL_UM:
            best_sc = recompute_truth_and_retrace_after_override(base_sc, base_A, base_t + lo_s * u_dir)
            best_e = float(best_sc.truth["true_median_error_um"])
        assert best_sc is not None and abs(best_e - te) < 0.08
        m3_l = evaluate_m3_profile_shadow_v108(
            vs_l, sa_l, sb_l, best_sc.target_mask, best_sc.frozen_proposal,
            surrogate_seed=best_sc.surrogate_seed + ti * 13,
            src_buffered_mask=best_sc.buffered_src_mask, dst_buffered_mask=best_sc.buffered_dst_mask, n_null=n_null,
        )
        diag_ladder.append({
            "case_id": f"DIAG_LADDER_e{te:.1f}um",
            "diagnostic_only_truth_constructed_proposal": True,
            "target_error_um": float(te),
            "achieved_median_error_um": round(best_e, 5),
            "realized_truth_type": best_sc.truth["truth_type"],
            "m3_verdict": m3_l["verdict"], "m3_reason": m3_l["reason"],
            "m3_ci_um": None if m3_l["error_ci_low_um"] is None else [m3_l["error_ci_low_um"], m3_l["error_ci_high_um"]],
            "entropy_tuple": best_sc.entropy_tuple, "derived_surrogate_seed": best_sc.surrogate_seed + ti * 13,
        })

    return {
        "independent_proposal_near_boundary": indep_records,
        "diagnostic_only_truth_constructed_proposal": True,
        "diagnostic_truth_ladder_records": diag_ladder,
        "rows_csv": rows_csv,
    }


def measure_fixed_thread_timing_and_memory_v108(
    *,
    radii_um: Sequence[float] = (55.0, 95.0, 130.0),
    methods: Sequence[str] = (
        "exp108_a4_unified_op_null",
        "exp108_m2_cond_null",
        "exp108_m3_profile_shadow",
    ),
    n_null: int = FROZEN_N_NULL_10_8,
) -> dict[str, Any]:
    """Single-thread separated wall-clock timing (`tracemalloc` OFF) vs memory (`tracemalloc` ON + OS RSS)."""
    worker_code = r"""
import json, os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from vesuvius_lab import round10_6_registration as r6
from vesuvius_lab import round10_8_registration as r8

rad, mname, mode, n_null = float(sys.argv[2]), str(sys.argv[3]), str(sys.argv[4]), int(sys.argv[5])
cv = r6.load_coscientist_verifier_readonly()
sc = r6.materialize_immutable_3d_scene(
    scene_id=f"PROF108_{int(rad)}_{mname}", experiment_ns=r8.EXP_NS_10_8_TIMING_PROFILE,
    source_id=int(rad), cell_id=0, overlap_geom="separated_dz2p50", pitch_um=8.640,
    direction="A_to_B", target_radius_um=rad, jump_um=5.0, force_zero_proposal=True,
)
vol = sc.sig_vol + sc.noise_vol_1
vs = r8.make_unified_dense_ray_sampler(vol, vol, pitch_um=sc.pitch_um)
if mode == "MEMORY_ONLY":
    import tracemalloc
    tracemalloc.start()
t0 = time.perf_counter()
sa = r6._build_surface_from_z_profile(cv, "A", vol, sc.pitch_um, sc.pitch_um, sc.grid_half_um, sc.z_profile_a_fn, sc.gap_mask_a)
sb = r6._build_surface_from_z_profile(cv, "B", vol, sc.pitch_um, sc.sample_pitch_b_um, sc.grid_half_um, sc.z_profile_b_fn, sc.gap_mask_b)
sa0, sb0, _ = r8.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
if mname == "exp108_a4_unified_op_null":
    ev = r8.evaluate_repaired_central_arms_v108(sa0, sb0, sc.target_mask, sc.frozen_proposal, surrogate_seed=sc.surrogate_seed, src_buffered_mask=sc.buffered_src_mask, dst_buffered_mask=sc.buffered_dst_mask, n_null=n_null, run_legacy_106_op_null=False, run_excl_both=False)
    verdict = ev["arms"][mname]["verdict"]
elif mname == "exp108_m2_cond_null":
    ev = r8.evaluate_m2_cond_null_v108(vs, sa0, sb0, sc.target_mask, sc.frozen_proposal, surrogate_seed=sc.surrogate_seed, src_buffered_mask=sc.buffered_src_mask, dst_buffered_mask=sc.buffered_dst_mask, n_null=n_null)
    verdict = ev["verdict"]
else:
    ev = r8.evaluate_m3_profile_shadow_v108(vs, sa0, sb0, sc.target_mask, sc.frozen_proposal, surrogate_seed=sc.surrogate_seed, src_buffered_mask=sc.buffered_src_mask, dst_buffered_mask=sc.buffered_dst_mask, n_null=n_null)
    verdict = ev["verdict"]
dt_ms = (time.perf_counter() - t0) * 1000.0
out = {"target_radius_um": rad, "n_target_pixels": int(np.count_nonzero(sc.target_mask)), "method": mname, "mode": mode, "verdict": verdict}
if mode == "TIMING_ONLY":
    out["wall_ms_no_tracemalloc"] = round(dt_ms, 2)
else:
    _, pk_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out["tracemalloc_peak_mb"] = round(pk_b / (1024.0 * 1024.0), 3)
    out["fresh_subprocess_peak_rss_mb"] = round(r6._peak_rss_mb(), 2)
print(json.dumps(out))
"""
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    rows: list[dict[str, Any]] = []
    for rad in radii_um:
        for mname in methods:
            rt = json.loads(subprocess.check_output([sys.executable, "-B", "-c", worker_code, str(REPO_ROOT), str(rad), mname, "TIMING_ONLY", str(n_null)], text=True, env=env, timeout=180).strip().splitlines()[-1])
            rm = json.loads(subprocess.check_output([sys.executable, "-B", "-c", worker_code, str(REPO_ROOT), str(rad), mname, "MEMORY_ONLY", str(n_null)], text=True, env=env, timeout=180).strip().splitlines()[-1])
            assert rt["verdict"] == rm["verdict"]
            rows.append({
                "target_radius_um": float(rad), "n_target_pixels": rt["n_target_pixels"], "method": mname,
                "threads_env": "OPENBLAS=1,MKL=1,OMP=1,NUMEXPR=1",
                "wall_ms_no_tracemalloc": rt["wall_ms_no_tracemalloc"],
                "tracemalloc_peak_mb": rm["tracemalloc_peak_mb"],
                "fresh_subprocess_peak_rss_mb": rm["fresh_subprocess_peak_rss_mb"],
                "verdict": rt["verdict"],
            })
    return {
        "measurement_mode": "SEPARATED_TIMING_AND_MEMORY_FRESH_SUBPROCESS_SINGLE_THREAD",
        "n_null_draws": int(n_null),
        "timing_separated_from_tracemalloc": True,
        "rows": rows,
    }


def build_paper_only_validation_design_v108() -> dict[str, Any]:
    """Section 5.3: Complete paper-only `384`-observation screen specification (`1070000` unspent!)."""
    return {
        "schema_version": "round10_8_proposed_validation_design_v3_paper_only",
        "status": "PAPER_ONLY_HELD_AWAITING_COSCIENTIST_RETURN_AND_FREEZE_APPROVAL",
        "reserved_seed_sequence_root": RESERVED_UNSPENT_VALIDATION_ROOT,
        "reserved_root_spent_in_10_8": False,
        "disjoint_from_dev_roots": [1060000, 1067000, EXPERIMENT_NAMESPACE_ROOT_10_8],
        "independent_unit": "parent_source_id (N = 24 independent continuous parents; never cells, pitches, or directions!)",
        "primary_allocation_384": {
            "n_parents": 24,
            "physical_cells_per_parent": 8,
            "directions_per_physical_cell_same_acquisition": ["A_to_B", "B_to_A"],
            "total_directed_primary_observations": 24 * 8 * 2,
            "eight_physical_cell_table": [
                {"cell": 0, "geometry": "separated_dz2p50", "class": "CORRECT", "jump_um": 0.0, "fold_sign": 0, "pitch_um": "balanced_12_each_8.640_9.362"},
                {"cell": 1, "geometry": "separated_dz2p50", "class": "NO_CORRESPONDENCE", "jump_um": None, "fold_sign": 0, "pitch_um": "balanced_12_each_8.640_9.362"},
                {"cell": 2, "geometry": "tilted_partial_overlap", "class": "CORRECT", "jump_um": 18.0, "fold_sign": 0, "pitch_um": "balanced_12_each_8.640_9.362"},
                {"cell": 3, "geometry": "tilted_partial_overlap", "class": "WRONG", "jump_um": 34.0, "fold_sign": 0, "pitch_um": "balanced_12_each_8.640_9.362"},
                {"cell": 4, "geometry": "asymmetric_pinch_fold", "class": "CORRECT", "jump_um": 0.0, "fold_sign": "+14um_12_parents_-14um_12_parents", "pitch_um": "balanced_crossed_with_fold_sign"},
                {"cell": 5, "geometry": "asymmetric_pinch_fold", "class": "WRONG", "jump_um": 34.0, "fold_sign": "+14um_12_parents_-14um_12_parents", "pitch_um": "balanced_crossed_with_fold_sign"},
                {"cell": 6, "geometry": "separated_dz2p50_indep_ring_boundary", "class": "CORRECT_NEAR_BOUNDARY", "jump_um": 23.0, "fold_sign": 0, "pitch_um": "paired_independent_proposal_both_dirs"},
                {"cell": 7, "geometry": "separated_dz2p50_indep_ring_boundary", "class": "WRONG_NEAR_BOUNDARY", "jump_um": 27.0, "fold_sign": 0, "pitch_um": "paired_independent_proposal_both_dirs"},
            ],
            "primary_class_weights": {
                "CORRECT": 0.50,
                "WRONG": 0.375,
                "NO_CORRESPONDENCE": 0.125,
                "weighting_note": "Cell-level weights declared identically before scoring; pure-noise x signal_only excluded as structurally unavailable.",
            },
        },
        "prespecified_exclusions_and_stress_only": {
            "excluded_from_primary_precision": [
                "pure_noise_x_signal_only (structurally zero field)",
                "zero_unique_thin_merged_sheets (applicability explicitly narrowed to ABSTAIN/UNKNOWN)",
                "truth_constructed_proposal_ladder (diagnostic only)",
            ],
            "stress_only_strata_reported_separately": [
                "copied_mean_w0.55_w1.00",
                "copy_A_and_copy_B_w0.25_w0.55_w1.00",
                "smooth_logistic_w0.25_to_3.00_unrelated_and_wrong34",
                "third_sheet_interception",
                "asymmetric_clipping_clipA_clipB_both_dirs",
                "unequal_side_blur_and_correlated_3d_noise",
            ],
        },
        "inference_and_uncertainty_contract": {
            "acceptance_denominator": "Native SUPPORT verdicts only (never turn ABSTAIN into SUPPORT for matched coverage; UNAVAILABLE excluded from n_attempts).",
            "primary_error_metric": "errors_per_acceptance = sum_parents(bad_accepts) / sum_parents(total_accepts) via whole-parent cluster bootstrap 95% CI.",
            "zero_accept_behavior": "If total_accepts == 0, errors_per_acceptance is reported explicitly as null/undefined (NOT 0.0), and retention is 0/denominator.",
            "power_framing": "N=24 zero-failure event yields 11.73% one-sided 95% parent-level upper bound (NOT 3%, which requires 99 iid units).",
            "decision_rule_freeze_gate": "NO scoring on root 1070000 until Co-Scientist depth-profile return is reviewed and all counterexamples / applicability limits are closed.",
        },
        "cloud_compute_policy": "0.00 CU (defer Colab until a measured bottleneck has a parity-checked accelerator implementation).",
    }
