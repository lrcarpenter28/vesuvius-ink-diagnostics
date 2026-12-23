"""Round 10.9 — Local Identifiability, Repaired Geometry & Real-CT 12-Plane Availability (`0.00 CU`).

Leaves `round10_8_registration.py` untouched as the frozen comparator and implements:
- Universal exit contract on all `10.9` shadow arms (including early exits):
  `common_texture_only_flag`, `pure_even_no_diff`, `n_stations_total`, `n_outer_stations`,
  `admissible_width_set`, `is_sensitivity_envelope_uncalibrated`, `identifiability_assumption`,
  `fit_executed`, and separate non-decisional `zero_shift_diagnostic_endpoint`.
- `exp109a_m3_common_abstain_shadow`: Ada's First Change on top of frozen `10.8` `M3` —
  returns `ABSTAIN` in both decision directions whenever depth shows only common texture
  (`pure_even_no_diff`) OR when two-axis gradient/Fisher information or competing displacement
  modes leave the shift unidentifiable.
- `exp109b_m3_repaired_geom_shadow`: `exp109a` + Section 4 `W` Row 2–3 repairs:
  * Common-normal dual-endpoint half-separation using exact bilinearly mapped `B` endpoints
    (ZERO `0.85` fallback, rejects undefined/tangled geometry cleanly);
  * Exact trilinear-stencil-averaged fractional-depth logistic response;
  * Full `n_st x n_st` joint multi-station noise covariance (`Sigma_E`, `Sigma_O`) alongside
    the `10.8` diagonal approximation;
  * Strict integer majority `2 * K > N_orig` at every stage;
  * Static common-layer odd-mode consistency guard (blocking `common80`/`common95` in both
    amplitude and variance conventions even when `pure_even_no_diff` is `False`);
  * Nonrigid missing-landmark worst-case original-median bounds `[m_orig_min, m_orig_max]`
    keeping model-extrapolated estimates strictly separate.
- Repaired 12-plane slab shadow estimators (`cosci_m1_repaired_shadow`,
  `cosci_m2_challenger_shadow`) fixing all Section 4 `V`/`E` items WITHOUT touching `Return/`:
  finite-support 4x4 Keys/Catmull-Rom bicubic interpolation, exact `truncate=3.0` masked
  Gaussian blur, guard-banded zero-overlap 4-fold lateral CV, strict ID subset inclusion on
  nonzero proposals, closed identity branch, multi-start optimizer diagnostics, no dropped
  failed width fits, two-axis/competing-mode abstention, and Calibration Parent 14 saddle audit.
- Real-CT 12-plane monotonic ray-stop availability waterfall & separate physical CT assumptions
  (isolated-edge ESF, air-cavity 3D covariance, scanner-fixed depth-common variance fraction).
- Counterbalanced paper-only `24 x 8 x 2 = 384` screen design (`1070000` strictly unspent!).

Strict guardrails:
- ZERO edits to any historical file (`round10_1_*`..`round10_8_*`, `Return/`, `external/villa/`).
- ZERO cloud CU (`0.00 CU` local CPU only).
"""

from __future__ import annotations

from collections import Counter
import dataclasses
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, ndimage as ndi, optimize, stats
from scipy.spatial import cKDTree

from vesuvius_lab.round10_1_b1_b2 import (
    DOG_SIGMA_COARSE_UM,
    DOG_SIGMA_FINE_UM,
    DOG_TRUNCATE,
    SYNTH_TRUTH_TOL_UM,
    compute_mask_normalized_dog_2d,
)
from vesuvius_lab.round10_5_registration import (
    _fast_bilinear_sample_single,
    _fast_constrained_affine_fit,
    _peak_rss_mb,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_6_registration import (
    EXP_NS_TOY_COUNTEREXAMPLE,
    _build_surface_from_z_profile,
    _compute_observable_truth_for_proposal,
    _resample_continuous_parent_to_pitch,
    fit_surrounding_proposal_bidirectional_v3,
    materialize_continuous_parent_source,
    materialize_immutable_3d_scene,
    observe_immutable_scene,
    realize_scene_from_continuous_parent,
    spawn_role_rngs as spawn_role_rngs_10_6,
)
from vesuvius_lab.round10_7_registration import (
    _generate_correlated_3d_noise,
    _local_window_corr_2d,
    _local_window_stats_2d,
    _precompute_vectorized_shifts,
    compute_case_artifact_hashes,
    compute_mc_tail_and_uncertainty,
    hash_array_sha256,
    hash_bytes_sha256,
    sanitize_json_strict,
)
from vesuvius_lab.round10_8_registration import (
    FROZEN_N_NULL_10_8,
    FROZEN_ROUND10_8_CONFIG,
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
    compute_unified_surface_chart_3d_operator_null_v108,
    evaluate_m2_cond_null_v108,
    evaluate_m3_profile_shadow_v108,
    freeze_original_observable_landmarks,
    make_unavailable_arm_record,
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

COSCI_10_8_RETURN_DIR = REPO_ROOT / "scratch/coscientist_round10_8_depth_profile_return/Return"
COSCI_10_8_VERIFIER_PY = COSCI_10_8_RETURN_DIR / "depth_profile_verifier.py"
COSCI_10_8_RUNNER_PY = COSCI_10_8_RETURN_DIR / "run_experiment.py"
COSCI_10_8_FROZEN_CFG_JSON = COSCI_10_8_RETURN_DIR / "data/frozen_configs.json"
COSCI_10_8_VERIFIER_SHA256 = "87ca78f6d39fafbbb2bc1e46124f22d4287664888a4ac48e8dd5a26e9813340f"
COSCI_10_8_CFG_SHA256 = "25a97fabbec66841f2b0ca43b55f9d5e40ce7224fdbfe9cfa13442f43812381d"

ADA_10_8_AUDIT_MANIFEST_JSON = REPO_ROOT / "reports/round10_8_ada_review/audit_manifest.json"
ADA_10_7_AUDIT_MANIFEST_JSON = REPO_ROOT / "reports/round10_7_ada_review/audit_manifest.json"

# Strictly disjoint Round 10.9 development SeedSequence namespace (1070000 MUST STAY UNUSED!)
EXPERIMENT_NAMESPACE_ROOT_10_9 = 1069000
EXP_NS_10_9_DEV_FALSIFIERS = 10691
EXP_NS_10_9_ASYM_GEOM = 10692
EXP_NS_10_9_CONTINUOUS_PARENTS = 10693
EXP_NS_10_9_REALCT_AUDIT = 10694
EXP_NS_10_9_STUDY_REPAIRS = 10695
EXP_NS_10_9_UNIT_TESTS = 10699

FROZEN_N_NULL_10_9 = FROZEN_N_NULL_10_8
NONRIGID_UPPER_SENTINEL_ADD_UM = 1.0e6

FROZEN_ROUND10_9_CONFIG: dict[str, Any] = {
    **FROZEN_ROUND10_8_CONFIG,
    "min_weak_axis_grad_snr": 1.25,
    "min_grad_anisotropy_ratio": 0.06,
    "competing_mode_delta_ll": 3.0,
    "common_normal_min_abs_dot": 0.25,
    "static_common_min_odd_corr": 0.35,
    "static_common_max_unexpl_frac": 0.55,
    "static_common_odd_sig_z_thr": 2.4,
    "slab_m1_w_min": 0.20,
    "slab_m1_w_max": 6.00,
    "slab_m1_max_shift_um": 44.0,
    "slab_m1_sig_eig_factor": 1.35,
    "slab_m1_gof_z_max": 4.0,
    "slab_m1_prof_lr_thresh": 5.99,
    "slab_m1_rho_min": 0.55,
    "slab_m1_max_unexpl_frac": 0.28,
    "slab_m2_min_r2_excess": 0.12,
    "slab_m2_max_delta_r2_nonmono": 0.04,
    "slab_m2_min_oos_gain": 0.06,
    "slab_m2_min_oos_r": 0.25,
    "slab_gaussian_truncate": 3.0,
    "slab_m1_se_scale": 1.065,
    "slab_m2_se_scale": 2.318,
    "realct_12plane_half_offsets_vx": (-5.5, -4.5, -3.5, -2.5, -1.5, -0.425, 0.425, 1.5, 2.5, 3.5, 4.5, 5.5),
}

ROUND10_9_SHADOW_ARMS_ORDER: Tuple[str, ...] = (
    "c0_always_abstain",
    "exp108_m3_profile_shadow",
    "exp108_m2_cond_null",
    "exp109a_m3_common_abstain_shadow",
    "exp109b_m3_repaired_geom_shadow",
    "exp109b_with_m2_veto",
)


# =============================================================================
# 1. SEED PROVENANCE, EXIT CONTRACT & NONRIGID ORIGINAL-MEDIAN BOUNDS
# =============================================================================


def spawn_role_rngs_10_9(
    experiment_ns: int,
    source_id: int,
    cell_id: int = 0,
    *,
    root_ns: int = EXPERIMENT_NAMESPACE_ROOT_10_9,
) -> dict[str, Any]:
    """Isolated role-specific RNGs strictly blocking reserved validation root `1070000`."""
    if int(root_ns) == RESERVED_UNSPENT_VALIDATION_ROOT or int(experiment_ns) == RESERVED_UNSPENT_VALIDATION_ROOT:
        raise ValueError("Reserved validation root 1070000 MUST remain untouched and unspent!")
    entropy_tuple = (int(root_ns), int(experiment_ns), int(source_id), int(cell_id))
    ss = np.random.SeedSequence(list(entropy_tuple))
    kids = ss.spawn(8)
    roles = ("texture", "geometry", "noise_1", "noise_2", "common", "surrogate", "bootstrap", "misc")
    out: dict[str, Any] = {
        r: np.random.default_rng(kids[i]) for i, r in enumerate(roles)
    }
    out["entropy_tuple"] = list(entropy_tuple)
    out["surrogate_seed_int"] = int(kids[5].generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
    return out


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_coscientist_10_8_modules_readonly() -> Tuple[Any, Any, dict[str, Any]]:
    """Load untouched `Return/` depth-profile modules read-only (`-B` expected) with SHA-256 checks."""
    ver_sha = _sha256_file(COSCI_10_8_VERIFIER_PY)
    assert ver_sha == COSCI_10_8_VERIFIER_SHA256, f"depth_profile_verifier.py SHA mismatch: {ver_sha}"
    cfg_raw = json.loads(COSCI_10_8_FROZEN_CFG_JSON.read_text(encoding="utf-8"))["frozen_configs"]
    cfg_sha = hashlib.sha256(json.dumps(cfg_raw, sort_keys=True).encode("utf-8")).hexdigest()
    assert cfg_sha == COSCI_10_8_CFG_SHA256, f"frozen_configs SHA mismatch: {cfg_sha}"

    sp_v = importlib.util.spec_from_file_location("cosci_10_8_ver_ro", COSCI_10_8_VERIFIER_PY)
    assert sp_v is not None and sp_v.loader is not None
    ver_mod = importlib.util.module_from_spec(sp_v)
    sp_v.loader.exec_module(ver_mod)

    sp_r = importlib.util.spec_from_file_location("cosci_10_8_run_ro", COSCI_10_8_RUNNER_PY)
    assert sp_r is not None and sp_r.loader is not None
    run_mod = importlib.util.module_from_spec(sp_r)
    sp_r.loader.exec_module(run_mod)
    return ver_mod, run_mod, cfg_raw


def strict_majority_ok(n_kept: int, n_orig: int) -> bool:
    """Strict integer majority `2 * n_kept > n_orig` (exact half returns `False`!)."""
    return int(n_orig) > 0 and (2 * int(n_kept)) > int(n_orig)


def compute_nonrigid_original_median_bounds(
    errors_surv_um: np.ndarray,
    n_original_eligible: int,
    *,
    upper_sentinel_override: Optional[float] = None,
) -> dict[str, Any]:
    """Worst-case nonrigid original-median bounds over missing nonnegative landmark errors.

    Uses the exact same NumPy even-sample median convention for both bounds:
    - Lower bound: assign all `n_missing = n_orig - n_surv` missing landmarks error `0.0`.
    - Upper bound: assign all `n_missing` missing landmarks error `sentinel` (`max(e)+1e6`),
      which cannot affect the median whenever strict majority `2 * n_surv > n_orig` holds!
    """
    e = np.asarray(errors_surv_um, dtype=np.float64).ravel()
    e = e[np.isfinite(e)]
    n_orig = int(n_original_eligible)
    n_surv = int(e.size)
    if not strict_majority_ok(n_surv, n_orig):
        return {
            "strict_majority_holds": False,
            "n_original_eligible": n_orig,
            "n_surviving": n_surv,
            "n_missing": max(0, n_orig - n_surv),
            "m_orig_min_um": None,
            "m_orig_max_um": None,
            "upper_bound_is_infinite": True,
        }
    e_nn = np.maximum(e, 0.0)
    n_miss = n_orig - n_surv
    if n_miss == 0:
        med = float(np.median(e_nn))
        return {
            "strict_majority_holds": True,
            "n_original_eligible": n_orig,
            "n_surviving": n_surv,
            "n_missing": 0,
            "m_orig_min_um": round(med, 6),
            "m_orig_max_um": round(med, 6),
            "upper_bound_is_infinite": False,
        }
    sentinel = (
        float(upper_sentinel_override)
        if upper_sentinel_override is not None
        else max(float(np.max(e_nn)) + NONRIGID_UPPER_SENTINEL_ADD_UM, NONRIGID_UPPER_SENTINEL_ADD_UM)
    )
    lo_arr = np.concatenate([np.zeros(n_miss, dtype=np.float64), e_nn])
    hi_arr = np.concatenate([e_nn, np.full(n_miss, sentinel, dtype=np.float64)])
    m_lo = float(np.median(lo_arr))
    m_hi = float(np.median(hi_arr))
    return {
        "strict_majority_holds": True,
        "n_original_eligible": n_orig,
        "n_surviving": n_surv,
        "n_missing": n_miss,
        "m_orig_min_um": round(m_lo, 6),
        "m_orig_max_um": round(m_hi, 6),
        "upper_bound_is_infinite": bool(m_hi >= 0.5 * sentinel),
    }


def _attach_universal_exit_contract(
    rec: Mapping[str, Any],
    *,
    method_name: str,
    common_texture_only_flag: Optional[bool],
    pure_even_no_diff: Optional[bool],
    n_stations_total: int,
    n_outer_stations: int,
    admissible_width_set: Sequence[float],
    identifiability_assumption: str,
    fit_executed: bool,
    zero_shift_diagnostic_endpoint: Optional[Mapping[str, Any]] = None,
    is_sensitivity_envelope_uncalibrated: bool = True,
) -> dict[str, Any]:
    """Attach mandatory Section 4 Row 1 exit fields to EVERY exit (including early exits)."""
    out = dict(rec)
    out["method"] = method_name
    out["common_texture_only_flag"] = None if common_texture_only_flag is None else bool(common_texture_only_flag)
    out["pure_even_no_diff"] = None if pure_even_no_diff is None else bool(pure_even_no_diff)
    out["n_stations_total"] = int(n_stations_total)
    out["n_outer_stations"] = int(n_outer_stations)
    out["admissible_width_set"] = [round(float(w), 4) for w in admissible_width_set]
    out["is_sensitivity_envelope_uncalibrated"] = bool(is_sensitivity_envelope_uncalibrated)
    out["identifiability_assumption"] = str(identifiability_assumption)
    out["fit_executed"] = bool(fit_executed)
    if not fit_executed:
        out["n_final_fitted"] = 0
        n_orig = int(out.get("n_original_eligible") or 0)
        out["lost_from_original_frac"] = 1.0 if n_orig > 0 else 1.0
    out["zero_shift_diagnostic_endpoint"] = (
        dict(zero_shift_diagnostic_endpoint)
        if zero_shift_diagnostic_endpoint is not None
        else {"available": False, "reason": "NO_ZERO_SHIFT_DIAGNOSTIC_RUN"}
    )
    return out


def make_c0_always_abstain_record(n_original_eligible: int = 0) -> dict[str, Any]:
    """Explicit `C0_AlwaysAbstain` comparator with full universal exit contract."""
    return _attach_universal_exit_contract(
        {
            "arm_available": True,
            "verdict": "ABSTAIN",
            "reason": "ABSTAIN_ALWAYS_ABSTAIN_CONTROL",
            "failure_flags": ["ALWAYS_ABSTAIN_CONTROL"],
            "calibrated_score": 0.0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
            "n_original_eligible": int(n_original_eligible),
            "n_direct_sign_kept": 0,
            "n_outer_sampled_kept": 0,
            "n_ray_continuity_kept": 0,
            "n_channel_eval_kept": 0,
            "n_final_fitted": 0,
            "lost_from_original_frac": 1.0,
        },
        method_name="c0_always_abstain",
        common_texture_only_flag=None,
        pure_even_no_diff=None,
        n_stations_total=0,
        n_outer_stations=0,
        admissible_width_set=[],
        identifiability_assumption="none_always_abstain_control",
        fit_executed=False,
    )


# =============================================================================
# 2. TWO-AXIS INFORMATION, COMPETING MODES & COMMON-NORMAL DUAL-ENDPOINT GEOM
# =============================================================================


def _exact_dog_grad_noise_factor(sample_pitch_um: float) -> float:
    """Exact white-noise variance multiplier for first differences of the DoG filter."""
    imp = np.zeros((31, 31), dtype=np.float64)
    imp[15, 15] = 1.0
    sf = DOG_SIGMA_FINE_UM / max(float(sample_pitch_um), 1e-6)
    sc = DOG_SIGMA_COARSE_UM / max(float(sample_pitch_um), 1e-6)
    dk = ndi.gaussian_filter(imp, sf, truncate=DOG_TRUNCATE) - ndi.gaussian_filter(imp, sc, truncate=DOG_TRUNCATE)
    return float(np.sum(np.diff(dk, axis=0) ** 2))


def check_two_axis_info_and_competing_modes(
    src_field: np.ndarray,
    dst_field: np.ndarray,
    mask_src: np.ndarray,
    mask_dst: np.ndarray,
    dst_uv_to_rc_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    src_uv_um: np.ndarray,
    proposal: Any,
    *,
    sample_pitch_um: float,
    est_err_um: float,
    est_ci_lo_um: float,
    est_ci_hi_um: float,
    bg_grad_var_per_axis: float = 0.0,
    search_radius_um: float = 65.0,
    min_weak_axis_snr: float = float(FROZEN_ROUND10_9_CONFIG["min_weak_axis_grad_snr"]),
    min_anisotropy: float = float(FROZEN_ROUND10_9_CONFIG["min_grad_anisotropy_ratio"]),
    delta_ll_thr: float = float(FROZEN_ROUND10_9_CONFIG["competing_mode_delta_ll"]),
) -> dict[str, Any]:
    """Check rank-2 spatial gradient/Fisher information AND global competing displacement modes.

    Catches:
    - 1D stripe/aperture ambiguity (`lambda_min ≈ 0` even when total gradient energy is huge!);
    - 2D periodic aliases (multiple local ZNCC peaks within `delta_ll <= 3.0` spanning `<= 25` and `> 25 µm`).
    """
    ms = np.asarray(mask_src, dtype=bool) & np.isfinite(src_field)
    md = np.asarray(mask_dst, dtype=bool) & np.isfinite(dst_field)
    if int(np.count_nonzero(ms)) < 25 or int(np.count_nonzero(md)) < 25:
        return {
            "identifiable": False,
            "reason": "TOO_FEW_PIXELS_FOR_AXIS_CHECK",
            "lambda_min_snr": 0.0,
            "anisotropy_ratio": 0.0,
            "n_competing_modes": 0,
            "feas_r_min_um": None,
            "feas_r_max_um": None,
        }

    # Noise-corrected 2x2 structure tensor on interior-valid gradient pairs of `src_field`
    vp_inner = ms[:-1, :-1] & ms[1:, :-1] & ms[:-1, 1:]
    if int(np.count_nonzero(vp_inner)) < 16:
        gy = np.zeros_like(src_field)
        gx = np.zeros_like(src_field)
        gy[:-1, :] = np.where(ms[:-1, :] & ms[1:, :], src_field[1:, :] - src_field[:-1, :], 0.0)
        gx[:, :-1] = np.where(ms[:, :-1] & ms[:, 1:], src_field[:, 1:] - src_field[:, :-1], 0.0)
        valid_pair = ms & ((gy != 0.0) | (gx != 0.0))
    else:
        gy = np.zeros_like(src_field)
        gx = np.zeros_like(src_field)
        gy[:-1, :-1] = src_field[1:, :-1] - src_field[:-1, :-1]
        gx[:-1, :-1] = src_field[:-1, 1:] - src_field[:-1, :-1]
        valid_pair = np.zeros_like(ms, dtype=bool)
        valid_pair[:-1, :-1] = vp_inner

    gy_v = gy[valid_pair]
    gx_v = gx[valid_pair]
    G = np.array(
        [
            [float(np.mean(gy_v * gy_v)), float(np.mean(gy_v * gx_v))],
            [float(np.mean(gx_v * gy_v)), float(np.mean(gx_v * gx_v))],
        ],
        dtype=np.float64,
    )
    gn = max(float(bg_grad_var_per_axis), 1e-8)
    G_sig = G - gn * np.eye(2, dtype=np.float64)
    eigs = np.linalg.eigvalsh(0.5 * (G_sig + G_sig.T))
    lam_min = max(0.0, float(eigs[0]))
    lam_max = max(float(eigs[1]), 1e-12)
    aniso = lam_min / lam_max
    lam_min_snr = lam_min / gn
    weak_axis_ambiguous = bool((lam_min_snr < min_weak_axis_snr) or (aniso < min_anisotropy))

    # Global competing-mode scan over `[-search_radius_um, +search_radius_um]`
    step_um = max(float(sample_pitch_um), 4.0)
    n_half = max(3, int(round(float(search_radius_um) / step_um)))
    offsets = np.arange(-n_half, n_half + 1, dtype=np.float64) * step_um
    sy, sx = np.where(ms)
    uv_s = src_uv_um[sy, sx]
    a_v = src_field[sy, sx].astype(np.float64)
    q0 = proposal.predict_partner_uv(uv_s)
    r_grid = np.full((offsets.size, offsets.size), -1.0, dtype=np.float64)
    n_grid = np.zeros((offsets.size, offsets.size), dtype=np.int32)
    hd, wd = md.shape
    f_d = np.where(md, dst_field, 0.0)
    m_d = md.astype(np.float64)
    min_ov = max(32, int(0.45 * sy.size))

    for iy, oy in enumerate(offsets):
        for ix, ox in enumerate(offsets):
            if math.hypot(oy, ox) > float(search_radius_um) + 0.5 * step_um:
                continue
            q_uv = q0 + np.array([oy, ox], dtype=np.float64)
            rr, cc = dst_uv_to_rc_fn(q_uv)
            inb = np.isfinite(rr) & np.isfinite(cc) & (rr >= 0.0) & (rr <= hd - 1.0 - 1e-12) & (cc >= 0.0) & (cc <= wd - 1.0 - 1e-12)
            if int(np.count_nonzero(inb)) < min_ov:
                continue
            ri = np.where(inb, rr, 0.0)
            ci = np.where(inb, cc, 0.0)
            r0 = np.floor(np.clip(ri, 0.0, max(hd - 2.0, 0.0))).astype(np.int64)
            c0 = np.floor(np.clip(ci, 0.0, max(wd - 2.0, 0.0))).astype(np.int64)
            fr = np.clip(ri - r0, 0.0, 1.0)
            fc = np.clip(ci - c0, 0.0, 1.0)
            w00, w01, w10, w11 = (1.0 - fr) * (1.0 - fc), (1.0 - fr) * fc, fr * (1.0 - fc), fr * fc
            r1, c1 = np.minimum(r0 + 1, hd - 1), np.minimum(c0 + 1, wd - 1)
            ok = inb & (md[r0, c0] | (w00 <= 1e-12)) & (md[r0, c1] | (w01 <= 1e-12)) & (md[r1, c0] | (w10 <= 1e-12)) & (md[r1, c1] | (w11 <= 1e-12))
            nok = int(np.count_nonzero(ok))
            if nok < min_ov:
                continue
            bv = w00[ok] * f_d[r0[ok], c0[ok]] + w01[ok] * f_d[r0[ok], c1[ok]] + w10[ok] * f_d[r1[ok], c0[ok]] + w11[ok] * f_d[r1[ok], c1[ok]]
            av = a_v[ok]
            ac, bc = av - float(np.mean(av)), bv - float(np.mean(bv))
            den = math.sqrt(max(float(np.sum(ac * ac)) * float(np.sum(bc * bc)), 1e-24))
            if den <= 1e-12:
                continue
            r_grid[iy, ix] = float(np.sum(ac * bc)) / den
            n_grid[iy, ix] = nok

    valid_g = n_grid >= min_ov
    if not np.any(valid_g):
        return {
            "identifiable": False,
            "reason": "NO_VALID_COMPETING_MODE_GRID",
            "lambda_min_snr": round(lam_min_snr, 4),
            "anisotropy_ratio": round(aniso, 4),
            "n_competing_modes": 0,
            "feas_r_min_um": None,
            "feas_r_max_um": None,
        }

    # Gaussian-equivalent pseudo-log-likelihood proxy using spatial n_eff proxy (`P / 4.0`)
    n_med = float(np.median(n_grid[valid_g]))
    n_eff_proxy = max(n_med / 4.0, 12.0)
    r_c = np.clip(np.where(valid_g, r_grid, -0.99), -0.99, 0.999)
    ell_g = -0.5 * n_eff_proxy * np.log(np.maximum(1.0 - r_c * r_c, 1e-6))
    ell_max = float(np.max(ell_g[valid_g]))
    near_peak = valid_g & (ell_g >= ell_max - float(delta_ll_thr))
    lbl, n_comp = ndi.label(near_peak, structure=np.ones((3, 3), dtype=int))
    mode_radii: list[float] = [float(est_err_um)]
    for cid in range(1, n_comp + 1):
        my, mx = np.where(lbl == cid)
        rs = np.hypot(offsets[my], offsets[mx])
        mode_radii.extend([float(rs.min()), float(rs.max())])
    feas_r_min = min(float(est_ci_lo_um), min(mode_radii))
    feas_r_max = max(float(est_ci_hi_um), max(mode_radii))
    competing_straddles = bool(n_comp >= 2 and feas_r_min <= SYNTH_TRUTH_TOL_UM and feas_r_max > SYNTH_TRUTH_TOL_UM)
    ridge_spread = bool((max(mode_radii) - min(mode_radii)) > 20.0 and feas_r_min <= SYNTH_TRUTH_TOL_UM and feas_r_max > SYNTH_TRUTH_TOL_UM)
    identifiable = (not weak_axis_ambiguous) and (not competing_straddles) and (not ridge_spread)
    rsn = (
        "WEAK_AXIS_APERTURE_AMBIGUITY" if weak_axis_ambiguous
        else "COMPETING_DISPLACEMENT_MODES_STRADDLE_25UM" if competing_straddles
        else "RIDGE_SPREAD_STRADDLES_25UM" if ridge_spread
        else "OK"
    )
    return {
        "identifiable": bool(identifiable),
        "reason": rsn,
        "lambda_min_snr": round(lam_min_snr, 4),
        "anisotropy_ratio": round(aniso, 4),
        "n_competing_modes": int(n_comp),
        "feas_r_min_um": round(feas_r_min, 4),
        "feas_r_max_um": round(feas_r_max, 4),
        "weak_axis_ambiguous": weak_axis_ambiguous,
        "competing_straddles_25um": competing_straddles,
        "ridge_spread_straddles_25um": ridge_spread,
    }


def compute_physical_normal_dst_rc(
    surface_src_d0: Any,
    surface_dst_d0: Any,
    n_out_src_xyz: np.ndarray,
    eval_mask_a: np.ndarray,
    *,
    dst_valid_mask: Optional[np.ndarray] = None,
    max_plane_step_px: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find physically opposing `(r_B, c_B)` coordinates on `surface_dst_d0` along inward `-n_out_src`.

    For each valid `u_A`, solves the 3x3 tangent-plane intersection around the `cKDTree`-nearest
    valid vertex `(r0, c0)` on `B`:
        `[e_r, e_c, n_out_src] [dr, dc, t]^T = P_A - P_B(r0, c0)`
    requiring `t > 0`, `|dr| <= max_plane_step_px`, `|dc| <= max_plane_step_px`, non-degenerate
    determinant, and all 4 bilinear corners inside `B` bounds & valid mask.
    """
    h_a, w_a = eval_mask_a.shape
    pos_b = np.asarray(surface_dst_d0.positions_um, dtype=np.float64)
    h_b, w_b = pos_b.shape[:2]
    rr_out = np.full((h_a, w_a), np.nan, dtype=np.float64)
    cc_out = np.full((h_a, w_a), np.nan, dtype=np.float64)
    ok_out = np.zeros((h_a, w_a), dtype=bool)

    m_b = np.asarray(surface_dst_d0.valid_mask if dst_valid_mask is None else dst_valid_mask, dtype=bool) & np.all(np.isfinite(pos_b), axis=-1)
    pos_a = np.asarray(surface_src_d0.positions_um, dtype=np.float64)
    n_a = np.asarray(n_out_src_xyz, dtype=np.float64)
    m_a = np.asarray(eval_mask_a, dtype=bool) & np.all(np.isfinite(pos_a), axis=-1) & np.all(np.isfinite(n_a), axis=-1)
    if (not np.any(m_a)) or (not np.any(m_b)) or h_b < 2 or w_b < 2:
        return rr_out, cc_out, ok_out

    br, bc = np.where(m_b)
    pts_b = pos_b[br, bc]
    tree = cKDTree(pts_b)
    ay, ax = np.where(m_a)
    pa_q = pos_a[ay, ax]
    na_q = n_a[ay, ax]
    _, nn_idx = tree.query(pa_q, k=1)
    r0_arr = br[nn_idx]
    c0_arr = bc[nn_idx]

    # Compute valid local tangent basis (e_r, e_c) at each nearest vertex (r0, c0) on B
    e_r = np.zeros((ay.size, 3), dtype=np.float64)
    e_c = np.zeros((ay.size, 3), dtype=np.float64)
    ok_basis = np.ones(ay.size, dtype=bool)
    for idx in range(ay.size):
        r0 = int(r0_arr[idx])
        c0 = int(c0_arr[idx])
        rm, rp = max(0, r0 - 1), min(h_b - 1, r0 + 1)
        cm, cp = max(0, c0 - 1), min(w_b - 1, c0 + 1)
        if rm < rp and m_b[rm, c0] and m_b[rp, c0]:
            e_r[idx] = (pos_b[rp, c0] - pos_b[rm, c0]) / float(rp - rm)
        elif rp > r0 and m_b[rp, c0]:
            e_r[idx] = pos_b[rp, c0] - pos_b[r0, c0]
        elif r0 > rm and m_b[rm, c0]:
            e_r[idx] = pos_b[r0, c0] - pos_b[rm, c0]
        else:
            ok_basis[idx] = False
            continue
        if cm < cp and m_b[r0, cm] and m_b[r0, cp]:
            e_c[idx] = (pos_b[r0, cp] - pos_b[r0, cm]) / float(cp - cm)
        elif cp > c0 and m_b[r0, cp]:
            e_c[idx] = pos_b[r0, cp] - pos_b[r0, c0]
        elif c0 > cm and m_b[r0, cm]:
            e_c[idx] = pos_b[r0, c0] - pos_b[r0, cm]
        else:
            ok_basis[idx] = False

    if not np.any(ok_basis):
        return rr_out, cc_out, ok_out

    mats = np.stack([e_r, e_c, na_q], axis=-1)  # (N, 3, 3)
    dets = np.linalg.det(mats)
    er_n = np.linalg.norm(e_r, axis=-1)
    ec_n = np.linalg.norm(e_c, axis=-1)
    na_n = np.linalg.norm(na_q, axis=-1)
    scale = np.maximum(er_n * ec_n * na_n, 1e-12)
    sol_ok = ok_basis & np.isfinite(dets) & (np.abs(dets) > 1e-6 * scale)
    if not np.any(sol_ok):
        return rr_out, cc_out, ok_out

    rhs = pa_q[sol_ok] - pos_b[r0_arr[sol_ok], c0_arr[sol_ok]]
    sol = np.linalg.solve(mats[sol_ok], rhs[..., None])[..., 0]
    dr, dc, t_val = sol[:, 0], sol[:, 1], sol[:, 2]
    rr_s = r0_arr[sol_ok].astype(np.float64) + dr
    cc_s = c0_arr[sol_ok].astype(np.float64) + dc
    lim = float(max_plane_step_px)
    good = (
        np.isfinite(dr) & np.isfinite(dc) & np.isfinite(t_val)
        & (t_val > 0.0) & (np.abs(dr) <= lim) & (np.abs(dc) <= lim)
        & (rr_s >= 0.0) & (rr_s <= h_b - 1.0 - 1e-12)
        & (cc_s >= 0.0) & (cc_s <= w_b - 1.0 - 1e-12)
    )
    if not np.any(good):
        return rr_out, cc_out, ok_out

    rr_g = rr_s[good]
    cc_g = cc_s[good]
    ri0 = np.floor(np.clip(rr_g, 0.0, max(h_b - 2.0, 0.0))).astype(np.int64)
    ci0 = np.floor(np.clip(cc_g, 0.0, max(w_b - 2.0, 0.0))).astype(np.int64)
    ri1 = np.minimum(ri0 + 1, h_b - 1)
    ci1 = np.minimum(ci0 + 1, w_b - 1)
    corners_ok = m_b[ri0, ci0] & m_b[ri0, ci1] & m_b[ri1, ci0] & m_b[ri1, ci1]
    if not np.any(corners_ok):
        return rr_out, cc_out, ok_out

    ay_s = ay[sol_ok][good][corners_ok]
    ax_s = ax[sol_ok][good][corners_ok]
    rr_out[ay_s, ax_s] = rr_g[corners_ok]
    cc_out[ay_s, ax_s] = cc_g[corners_ok]
    ok_out[ay_s, ax_s] = True
    return rr_out, cc_out, ok_out


def _bilinear_map_array_at_rc_b(
    arr_b: np.ndarray,
    ok_b: np.ndarray,
    rr_b: np.ndarray,
    cc_b: np.ndarray,
    ok_rc: np.ndarray,
    eval_mask_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map scalar/vector field on `B`'s grid onto `A`'s chart at explicit `(rr_b, cc_b)` coordinates."""
    h_a, w_a = eval_mask_a.shape
    h_b, w_b = ok_b.shape
    tail_shape = arr_b.shape[2:]
    out = np.full((h_a, w_a) + tail_shape, np.nan, dtype=np.float64)
    out_ok = np.zeros((h_a, w_a), dtype=bool)
    m_use = np.asarray(eval_mask_a, dtype=bool) & np.asarray(ok_rc, dtype=bool)
    ay, ax = np.where(m_use)
    if ay.size == 0:
        return out, out_ok
    rr = rr_b[ay, ax]
    cc = cc_b[ay, ax]
    in_b = np.isfinite(rr) & np.isfinite(cc) & (rr >= 0.0) & (rr <= h_b - 1.0 - 1e-12) & (cc >= 0.0) & (cc <= w_b - 1.0 - 1e-12)
    if not np.any(in_b):
        return out, out_ok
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
        return out, out_ok
    acc = np.zeros((int(np.count_nonzero(ok_all)),) + tail_shape, dtype=np.float64)
    for bwk, crk, cck in zip(bw, cr, cc_l):
        ww = bwk[ok_all]
        if tail_shape:
            vv = np.where((ww > 1e-12)[:, None], arr_b[crk[ok_all], cck[ok_all]], 0.0)
            acc += ww[:, None] * vv
        else:
            vv = np.where(ww > 1e-12, arr_b[crk[ok_all], cck[ok_all]], 0.0)
            acc += ww * vv
    ya_ok, xa_ok = ay[ok_all], ax[ok_all]
    out[ya_ok, xa_ok] = acc
    out_ok[ya_ok, xa_ok] = np.all(np.isfinite(acc), axis=-1) if tail_shape else np.isfinite(acc)
    return out, out_ok


def _bilinear_sample_station_at_rc_b(
    vals_b: np.ndarray,
    ok_b: np.ndarray,
    ids_b: np.ndarray,
    wts_b: np.ndarray,
    rr_b: np.ndarray,
    cc_b: np.ndarray,
    ok_rc: np.ndarray,
    eval_mask_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample destination station `B_k` at explicit `(rr_b, cc_b)` coordinates on `A`'s grid (exact stencil)."""
    h_a, w_a = eval_mask_a.shape
    h_b, w_b = ok_b.shape
    k_c = ids_b.shape[-1]
    out_v = np.full((h_a, w_a), np.nan, dtype=np.float64)
    out_ok = np.zeros((h_a, w_a), dtype=bool)
    out_ids = np.full((h_a, w_a, 4 * k_c), -1, dtype=np.int64)
    out_wts = np.zeros((h_a, w_a, 4 * k_c), dtype=np.float64)
    m_use = np.asarray(eval_mask_a, dtype=bool) & np.asarray(ok_rc, dtype=bool)
    ay, ax = np.where(m_use)
    if ay.size == 0:
        return out_v, out_ok, out_ids, out_wts
    rr = rr_b[ay, ax]
    cc = cc_b[ay, ax]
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


def _bilinear_map_array_to_a(
    arr_b: np.ndarray,
    ok_b: np.ndarray,
    src_uv_um: np.ndarray,
    dst_surf: Any,
    proposal: Any,
    eval_mask_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map scalar/vector field on `B`'s grid onto `A`'s chart using EXACT bilinear weights."""
    h_a, w_a = eval_mask_a.shape
    h_b, w_b = ok_b.shape
    tail_shape = arr_b.shape[2:]
    out = np.full((h_a, w_a) + tail_shape, np.nan, dtype=np.float64)
    out_ok = np.zeros((h_a, w_a), dtype=bool)
    ay, ax = np.where(eval_mask_a)
    if ay.size == 0:
        return out, out_ok
    q_uv = proposal.predict_partner_uv(src_uv_um[ay, ax])
    rr, cc = dst_surf.uv_to_rc(q_uv)
    in_b = np.isfinite(rr) & np.isfinite(cc) & (rr >= 0.0) & (rr <= h_b - 1.0 - 1e-12) & (cc >= 0.0) & (cc <= w_b - 1.0 - 1e-12)
    if not np.any(in_b):
        return out, out_ok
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
        return out, out_ok
    acc = np.zeros((int(np.count_nonzero(ok_all)),) + tail_shape, dtype=np.float64)
    for bwk, crk, cck in zip(bw, cr, cc_l):
        ww = bwk[ok_all]
        if tail_shape:
            vv = np.where((ww > 1e-12)[:, None], arr_b[crk[ok_all], cck[ok_all]], 0.0)
            acc += ww[:, None] * vv
        else:
            vv = np.where(ww > 1e-12, arr_b[crk[ok_all], cck[ok_all]], 0.0)
            acc += ww * vv
    ya_ok, xa_ok = ay[ok_all], ax[ok_all]
    out[ya_ok, xa_ok] = acc
    out_ok[ya_ok, xa_ok] = np.all(np.isfinite(acc), axis=-1) if tail_shape else np.isfinite(acc)
    return out, out_ok


def compute_common_normal_dual_endpoint_nu(
    pos_a_k_um: np.ndarray,
    pos_b_k_um: np.ndarray,
    n_out_a_xyz: np.ndarray,
    n_out_b_xyz: np.ndarray,
    ok_a: np.ndarray,
    ok_b: np.ndarray,
    src_uv_um: np.ndarray,
    dst_surf: Any,
    proposal: Any,
    eval_mask_a: np.ndarray,
    pitch_um: float,
    *,
    min_abs_dot: float = float(FROZEN_ROUND10_9_CONFIG["common_normal_min_abs_dot"]),
    dst_rc_override: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Repair W-Row2: dual-endpoint half-separation projected onto a consistent common unit normal!

    Returns `(nu_k_vx, valid_geom_mask, n_common_xyz, midplane_0_um)`.
    ZERO `0.85` fallback: undefined/inverted/tangled geometry is cleanly marked `False` and `NaN`!
    """
    m_a = np.asarray(eval_mask_a, dtype=bool) & np.asarray(ok_a, dtype=bool) & np.all(np.isfinite(pos_a_k_um), axis=-1) & np.all(np.isfinite(n_out_a_xyz), axis=-1)
    if dst_rc_override is not None:
        rr_ov, cc_ov, ok_ov = dst_rc_override
        pb_map, ok_pb = _bilinear_map_array_at_rc_b(pos_b_k_um, ok_b & np.all(np.isfinite(pos_b_k_um), axis=-1), rr_ov, cc_ov, ok_ov, m_a)
        nb_map, ok_nb = _bilinear_map_array_at_rc_b(n_out_b_xyz, ok_b & np.all(np.isfinite(n_out_b_xyz), axis=-1), rr_ov, cc_ov, ok_ov, m_a)
    else:
        pb_map, ok_pb = _bilinear_map_array_to_a(pos_b_k_um, ok_b & np.all(np.isfinite(pos_b_k_um), axis=-1), src_uv_um, dst_surf, proposal, m_a)
        nb_map, ok_nb = _bilinear_map_array_to_a(n_out_b_xyz, ok_b & np.all(np.isfinite(n_out_b_xyz), axis=-1), src_uv_um, dst_surf, proposal, m_a)
    ok_g = m_a & ok_pb & ok_nb
    h_a, w_a = eval_mask_a.shape
    nu_vx = np.full((h_a, w_a), np.nan, dtype=np.float64)
    n_com = np.full((h_a, w_a, 3), np.nan, dtype=np.float64)
    mid_um = np.full((h_a, w_a, 3), np.nan, dtype=np.float64)
    if not np.any(ok_g):
        return nu_vx, np.zeros((h_a, w_a), dtype=bool), n_com, mid_um

    # Note: n_out_a points A -> outward (away from B), n_out_b points B -> outward (away from A),
    # so common normal from A toward B is normalize(n_out_b_mapped - n_out_a)!
    na = n_out_a_xyz[ok_g]
    nb = nb_map[ok_g]
    n_diff = nb - na
    nrm = np.linalg.norm(n_diff, axis=-1)
    good_n = nrm > 1e-6
    n_unit = np.zeros_like(n_diff)
    n_unit[good_n] = n_diff[good_n] / nrm[good_n, None]
    dot_a = np.sum(na * n_unit, axis=-1)
    dot_b = np.sum(nb * n_unit, axis=-1)
    good_orient = good_n & (dot_a <= -float(min_abs_dot)) & (dot_b >= float(min_abs_dot))

    disp = pb_map[ok_g] - pos_a_k_um[ok_g]
    sep_um = np.sum(disp * n_unit, axis=-1)
    nu_ok = 0.5 * sep_um / max(float(pitch_um), 1e-6)
    good_sep = good_orient & np.isfinite(nu_ok) & (nu_ok > 0.0)

    ys, xs = np.where(ok_g)
    gy, gx = ys[good_sep], xs[good_sep]
    nu_vx[gy, gx] = nu_ok[good_sep]
    n_com[gy, gx] = n_unit[good_sep]
    mid_um[gy, gx] = 0.5 * (pos_a_k_um[gy, gx] + pb_map[gy, gx])
    valid_geom = np.zeros((h_a, w_a), dtype=bool)
    valid_geom[gy, gx] = True
    return nu_vx, valid_geom, n_com, mid_um


def _stencil_avg_logistic_p(
    ids_mat: np.ndarray,
    wts_mat: np.ndarray,
    mid_um: np.ndarray,
    n_common_xyz: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    pitch_um: float,
    mask_2d: np.ndarray,
    w_vx: float,
    origin_local_zyx: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Repair W-Row3: exact stencil-weighted logistic response `sum_c w_c * sigmoid(z_c / w)`!"""
    ys, xs = np.where(mask_2d)
    if ys.size == 0:
        return np.empty(0, dtype=np.float64)
    _, ny, nx = (int(v) for v in vol_shape_zyx)
    oz, oy, ox = (float(v) for v in origin_local_zyx)
    ids = ids_mat[ys, xs]
    wts = wts_mat[ys, xs].astype(np.float64)
    pos = (ids >= 0) & (np.abs(wts) > 1e-12)
    ids_s = np.where(pos, ids, 0)
    vz = (ids_s // (ny * nx)).astype(np.float64) + oz
    rem = ids_s % (ny * nx)
    vy = (rem // nx).astype(np.float64) + oy
    vx = (rem % nx).astype(np.float64) + ox
    # Convert voxel centers (z, y, x) -> (x, y, z) um to match positions_um & n_common_xyz!
    c_xyz_um = np.stack([vx, vy, vz], axis=-1) * float(pitch_um)
    m_xyz = mid_um[ys, xs][:, None, :]
    n_xyz = n_common_xyz[ys, xs][:, None, :]
    z_signed_vx = np.sum((c_xyz_um - m_xyz) * n_xyz, axis=-1) / max(float(pitch_um), 1e-6)
    p_c = 1.0 / (1.0 + np.exp(-np.clip(z_signed_vx / max(float(w_vx), 1e-3), -40.0, 40.0)))
    w_eff = np.where(pos, wts, 0.0)
    w_sum = np.maximum(np.sum(w_eff, axis=-1), 1e-12)
    return np.sum(w_eff * p_c, axis=-1) / w_sum


def _joint_multistation_pair_cov(
    ids_a_list: Sequence[np.ndarray],
    wts_a_list: Sequence[np.ndarray],
    ids_b_list: Sequence[np.ndarray],
    wts_b_list: Sequence[np.ndarray],
    mask_2d: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    bg_var: float,
    smooth_sigma_px: float,
    lambda_par_vx: float = 0.0,
    lambda_perp_vx: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Repair W-Row3: full `n_st x n_st` joint noise covariance matrices `(Sigma_E, Sigma_O)`!

    Uses exact cross-station voxel overlap + separable 3D exponential correlation envelope
    when `lambda_par_vx` / `lambda_perp_vx` > 0.25, plus mask-normalized Gaussian boundary energy.
    """
    n_st = len(ids_a_list)
    ys, xs = np.where(mask_2d)
    if ys.size == 0:
        return np.eye(n_st) * float(bg_var), np.eye(n_st) * float(bg_var)

    # Exact mask-normalized 2D Gaussian smoothing kernel energy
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

    _, ny, nx = (int(v) for v in vol_shape_zyx)
    # Sample up to 128 evenly spaced landmarks for cross-station spatial distance cov
    step = max(1, ys.size // 128)
    ys_s, xs_s = ys[::step], xs[::step]
    use_corr = (lambda_perp_vx > 0.15) or (lambda_par_vx > 0.15)
    lp = max(float(lambda_perp_vx), 0.15)
    ll = max(float(lambda_par_vx), 0.15)

    def _pair_cov(i1: np.ndarray, w1: np.ndarray, i2: np.ndarray, w2: np.ndarray) -> float:
        a_i, a_w = i1[ys_s, xs_s], w1[ys_s, xs_s].astype(np.float64)
        b_i, b_w = i2[ys_s, xs_s], w2[ys_s, xs_s].astype(np.float64)
        if not use_corr:
            eq = (a_i[:, :, None] == b_i[:, None, :]) & (a_i[:, :, None] >= 0)
            return float(np.mean(np.sum(np.where(eq, a_w[:, :, None] * b_w[:, None, :], 0.0), axis=(1, 2))))
        # Fast voxel-center exponential covariance across stencil taps
        pa = (a_i >= 0) & (np.abs(a_w) > 1e-12)
        pb = (b_i >= 0) & (np.abs(b_w) > 1e-12)
        a_s = np.where(pa, a_i, 0)
        b_s = np.where(pb, b_i, 0)
        za = (a_s // (ny * nx)).astype(np.float64)
        ra = a_s % (ny * nx)
        ya, xa = (ra // nx).astype(np.float64), (ra % nx).astype(np.float64)
        zb = (b_s // (ny * nx)).astype(np.float64)
        rb = b_s % (ny * nx)
        yb, xb = (rb // nx).astype(np.float64), (rb % nx).astype(np.float64)
        dz = np.abs(za[:, :, None] - zb[:, None, :])
        dxy = np.hypot(ya[:, :, None] - yb[:, None, :], xa[:, :, None] - xb[:, None, :])
        k_mat = np.exp(-dz / lp - dxy / ll)
        ww = np.where(pa[:, :, None] & pb[:, None, :], a_w[:, :, None] * b_w[:, None, :], 0.0)
        return float(np.mean(np.sum(ww * k_mat, axis=(1, 2))))

    sig_e = np.zeros((n_st, n_st), dtype=np.float64)
    sig_o = np.zeros((n_st, n_st), dtype=np.float64)
    for j in range(n_st):
        for k in range(j, n_st):
            caa = _pair_cov(ids_a_list[j], wts_a_list[j], ids_a_list[k], wts_a_list[k])
            cbb = _pair_cov(ids_b_list[j], wts_b_list[j], ids_b_list[k], wts_b_list[k])
            cab = _pair_cov(ids_a_list[j], wts_a_list[j], ids_b_list[k], wts_b_list[k])
            cba = _pair_cov(ids_b_list[j], wts_b_list[j], ids_a_list[k], wts_a_list[k])
            ve = 0.25 * (caa + cbb + cab + cba) * float(bg_var) * kern_e
            vo = 0.25 * (caa + cbb - cab - cba) * float(bg_var) * kern_e
            sig_e[j, k] = sig_e[k, j] = ve
            sig_o[j, k] = sig_o[k, j] = vo
    # Ensure strictly PSD even under finite-sample approximation
    def _spd(mat: np.ndarray) -> np.ndarray:
        ev, ec = np.linalg.eigh(0.5 * (mat + mat.T))
        ev = np.maximum(ev, max(float(np.max(ev)) * 1e-6, 1e-12))
        return (ec * ev[None, :]) @ ec.T

    return _spd(sig_e), _spd(sig_o)


def _check_static_common_layer_odd_consistency(
    la_demix: np.ndarray,
    lb_demix: np.ndarray,
    ma_use: np.ndarray,
    mb_use: np.ndarray,
    src_surf: Any,
    dst_surf: Any,
    proposal: Any,
    eval_mask_a: np.ndarray,
    theta_phys: np.ndarray,
    uv_origin_phys: np.ndarray,
    uv_scale_phys: float,
    bg_var_demix: float,
    smooth_sigma_px: float = 1.15,
) -> dict[str, Any]:
    """Catch static common-layer contamination (`common80`/`common95`) in BOTH conventions!

    Under a genuine shifted two-layer correspondence (`L_B(W(u)) = L_A(u)`), the observed
    outer half-difference `O_obs(u) = 0.5*(L_B(prop(u)) - L_A(u))` MUST match the warp-predicted
    half-difference `O_pred(u) = 0.5*(L_A_shifted_by_residual(u) - L_A(u))`.
    Under `0.8*C + 0.2*A` vs `0.8*C + 0.2*B`, the fit locks onto `C` with `hat_delta ≈ 0`, so
    `O_pred ≈ 0` leaves significant unexplained `O_obs` odd energy!
    """
    cfg = FROZEN_ROUND10_9_CONFIG
    lb_on_a, ok_b = _bilinear_map_array_to_a(lb_demix, mb_use, src_surf.uv_coords_um, dst_surf, proposal, eval_mask_a)
    m_ok = np.asarray(eval_mask_a, dtype=bool) & np.asarray(ma_use, dtype=bool) & ok_b & np.isfinite(la_demix) & np.isfinite(lb_on_a)
    if int(np.count_nonzero(m_ok)) < 32:
        return {"checked": False, "consistent": True, "reason": "TOO_FEW_PIXELS"}

    # Predict `L_A` evaluated at the inverse residual displacement `u - delta_hat(u)` on `A`'s chart!
    ay, ax = np.where(m_ok)
    uv_s = src_surf.uv_coords_um[ay, ax]
    un = (uv_s - uv_origin_phys) / max(float(uv_scale_phys), 1e-6)
    du = theta_phys[0] + theta_phys[2] * un[:, 0] + theta_phys[3] * un[:, 1]
    dv = theta_phys[1] + theta_phys[4] * un[:, 0] + theta_phys[5] * un[:, 1]
    q_inv = uv_s - np.column_stack([du, dv])
    rr_a, cc_a = src_surf.uv_to_rc(q_inv)
    la_sh_v, ok_sh = _fast_bilinear_sample_single(
        np.where(ma_use, la_demix, 0.0), ma_use, rr_a, cc_a
    )
    m_both = np.zeros_like(m_ok)
    m_both[ay[ok_sh], ax[ok_sh]] = True
    if int(np.count_nonzero(m_both)) < 32:
        return {"checked": False, "consistent": True, "reason": "TOO_FEW_SHIFTED_PIXELS"}

    la_sh_2d = np.zeros_like(la_demix)
    la_sh_2d[ay[ok_sh], ax[ok_sh]] = la_sh_v[ok_sh]
    den = np.maximum(ndi.gaussian_filter(m_both.astype(np.float64), sigma=smooth_sigma_px, mode="constant", cval=0.0), 1e-12)
    o_obs_raw = np.where(m_both, 0.5 * (lb_on_a - la_demix), 0.0)
    o_prd_raw = np.where(m_both, 0.5 * (la_sh_2d - la_demix), 0.0)
    o_obs = ndi.gaussian_filter(o_obs_raw, sigma=smooth_sigma_px, mode="constant", cval=0.0) / den
    o_prd = ndi.gaussian_filter(o_prd_raw, sigma=smooth_sigma_px, mode="constant", cval=0.0) / den

    imp = np.zeros((15, 15), dtype=np.float64)
    imp[7, 7] = 1.0
    g_imp = ndi.gaussian_filter(imp, sigma=smooth_sigma_px)
    num_g2 = ndi.correlate(m_both.astype(np.float64), g_imp * g_imp, mode="constant", cval=0.0)
    kern_e = float(np.mean(num_g2[m_both] / (den[m_both] ** 2)))
    v_n_obs = max(0.5 * float(bg_var_demix) * kern_e, 1e-12)

    ov = o_obs[m_both]
    pv = o_prd[m_both]
    var_obs = float(np.var(ov))
    z_obs = var_obs / v_n_obs
    if z_obs <= float(cfg["static_common_odd_sig_z_thr"]):
        return {"checked": True, "consistent": True, "z_obs_odd": round(z_obs, 4), "odd_corr": None, "unexpl_frac": 0.0}

    var_res = float(np.var(ov - pv))
    var_sig = max(var_obs - v_n_obs, 1e-12)
    unexpl = max(0.0, var_res - v_n_obs) / var_sig
    oc, pc = ov - float(np.mean(ov)), pv - float(np.mean(pv))
    p_std = float(np.std(pc))
    if p_std < math.sqrt(0.15 * v_n_obs):
        odd_corr = 0.0
    else:
        odd_corr = float(np.mean(oc * pc)) / max(float(np.std(oc)) * p_std, 1e-12)
    consistent = not (odd_corr < float(cfg["static_common_min_odd_corr"]) or unexpl > float(cfg["static_common_max_unexpl_frac"]))
    return {
        "checked": True,
        "consistent": bool(consistent),
        "z_obs_odd": round(z_obs, 4),
        "odd_corr": round(odd_corr, 4),
        "unexpl_frac": round(unexpl, 4),
    }


# =============================================================================
# 3. WEAVER ROUND 10.9 SHADOW ARMS (`exp109a` & `exp109b`)
# =============================================================================


def _check_pure_even_along_3d_normal(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    src_buffered_mask: Optional[np.ndarray],
    dst_buffered_mask: Optional[np.ndarray],
) -> Optional[dict[str, Any]]:
    """Lightweight 3D-normal odd-energy check across `[0, 1.75, 2.75, 3.75]` vx for nonzero proposals."""
    cfg = FROZEN_ROUND10_9_CONFIG
    pitch = float(vol_sampler["pitch_um"])
    sample_fn = vol_sampler["sample_fn"]
    sig_sm = float(cfg["m3_profile_smooth_sigma_px"])
    min_j = int(cfg["m3_min_joint_pixels"])
    fmask_s = surface_src_d0.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src_d0.valid_mask)
    fmask_d = surface_dst_d0.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst_d0.valid_mask)
    frozen_lm = freeze_original_observable_landmarks(surface_src_d0, surface_dst_d0, target_mask, proposal)
    orig_elig = frozen_lm["orig_eligible_mask_2d"]
    signs = compute_direct_and_halo_outward_signs(surface_src_d0, surface_dst_d0, fmask_s, fmask_d, proposal, pitch_um=pitch)
    direct_src, ctx_src, ctx_dst = signs["direct_sign_src"], signs["sign_ctx_src"], signs["sign_ctx_dst"]
    n_out_s, n_out_d = signs["n_out_src_xyz"], signs["n_out_dst_xyz"]
    eval_a = orig_elig & direct_src
    if int(np.count_nonzero(eval_a)) < min_j:
        return None
    rr_perp, cc_perp, ok_perp = compute_physical_normal_dst_rc(
        surface_src_d0, surface_dst_d0, n_out_s, eval_a, dst_valid_mask=ctx_dst
    )
    eval_p = eval_a & ok_perp
    if int(np.count_nonzero(eval_p)) < min_j:
        return None
    nuis = _estimate_defensible_3d_nuisances_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, ctx_src, ctx_dst,
        n_hat_out_src_xyz=n_out_s, n_hat_out_dst_xyz=n_out_d,
    )
    if not nuis.get("valid", False):
        return None
    bg_var = float(nuis["bg_var"])
    lam_par = float(nuis["lambda_parallel_vx"])
    lam_perp = float(nuis.get("lambda_perp_vx") or 0.0)
    vol_shape = tuple(int(x) for x in vol_sampler["vol_shape_zyx"])
    z_odds: list[float] = []
    for d_vx in (0.0, 1.75, 2.75, 3.75):
        ps = surface_src_d0.positions_um + (d_vx * pitch) * n_out_s
        pd = surface_dst_d0.positions_um + (d_vx * pitch) * n_out_d
        ys, oks, idss, wtss = sample_fn("A", ps, eval_p)
        yd, okd, idsd, wtsd = sample_fn("B", pd, ctx_dst)
        yb_a, ok_ba, ids_ba, wts_ba = _bilinear_sample_station_at_rc_b(
            yd, okd & ctx_dst, idsd, wtsd, rr_perp, cc_perp, ok_perp, eval_p & oks
        )
        m_k = eval_p & oks & ok_ba & np.isfinite(ys) & np.isfinite(yb_a)
        if int(np.count_nonzero(m_k)) < min_j:
            continue
        _, sig_o = _joint_multistation_pair_cov(
            [idss], [wtss], [ids_ba], [wts_ba], m_k, vol_shape, bg_var, sig_sm,
            lambda_par_vx=lam_par, lambda_perp_vx=lam_perp,
        )
        den_k = np.maximum(ndi.gaussian_filter(m_k.astype(np.float64), sigma=sig_sm, mode="constant", cval=0.0), 1e-12)
        os_k = ndi.gaussian_filter(np.where(m_k, 0.5 * (yb_a - ys), 0.0), sigma=sig_sm, mode="constant", cval=0.0) / den_k
        z_odds.append(float(np.var(os_k[m_k])) / max(float(sig_o[0, 0]), 1e-12))
    if not z_odds:
        return None
    z_max = float(max(z_odds))
    return {
        "z_odd_3d_normal": [round(float(z), 4) for z in z_odds],
        "z_odd_3d_normal_max": round(z_max, 4),
        "pure_even_3d_normal": bool(z_max <= float(cfg["m3_profile_odd_sig_z_thr"])),
    }


def evaluate_exp109a_common_abstain_shadow(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_9,
) -> dict[str, Any]:
    """Ada's First Change: wrap untouched `10.8` `M3`, returning `ABSTAIN` whenever ONLY common
    texture survives depth OR two-axis/competing-mode shift information is ambiguous!
    """
    m3_108 = evaluate_m3_profile_shadow_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, target_mask, proposal,
        surrogate_seed=int(surrogate_seed),
        src_buffered_mask=src_buffered_mask,
        dst_buffered_mask=dst_buffered_mask,
        n_null=int(n_null),
    )
    prof = m3_108.get("profile_summary") or {}
    pure_even = prof.get("pure_even_no_diff")
    n_out = int(prof.get("n_outer_stations") or 0)
    n_tot = int(prof.get("n_stations_total") or (n_out + 1 if n_out > 0 else 0))
    w_set = []
    if prof.get("w_lo") is not None and prof.get("w_hi") is not None:
        w_set = sorted({float(prof["w_lo"]), float(prof.get("w_hat", prof["w_lo"])), float(prof["w_hi"])})
    ident_assump = str(prof.get("identifiability_assumption") or "pre_profile_early_exit")
    fit_exec = bool(m3_108.get("error_estimate_um") is not None)
    zdiag = {
        "available": bool(pure_even is True),
        "legacy_108_verdict": m3_108["verdict"],
        "legacy_108_reason": m3_108["reason"],
        "legacy_108_est_um": m3_108.get("error_estimate_um"),
        "legacy_108_ci_um": None if m3_108.get("error_ci_low_um") is None else [m3_108["error_ci_low_um"], m3_108["error_ci_high_um"]],
    }

    # 1. Common-texture-only gate BEFORE any SUPPORT or CONTRADICT!
    normal_even_audit = None
    if pure_even is not True and m3_108["verdict"] in ("SUPPORT", "CONTRADICT"):
        tm_bool = np.asarray(target_mask, dtype=bool) & np.asarray(surface_src_d0.valid_mask, dtype=bool)
        if np.any(tm_bool):
            uv_t = surface_src_d0.uv_coords_um[tm_bool]
            d_prop = np.linalg.norm(proposal.predict_partner_uv(uv_t) - uv_t, axis=-1)
            if float(np.median(d_prop)) > 0.5 * float(vol_sampler["pitch_um"]):
                normal_even_audit = _check_pure_even_along_3d_normal(
                    vol_sampler, surface_src_d0, surface_dst_d0, target_mask, proposal,
                    src_buffered_mask, dst_buffered_mask,
                )
                if normal_even_audit is not None and bool(normal_even_audit["pure_even_3d_normal"]):
                    pure_even = True

    if pure_even is True:
        rec = {
            **{k: v for k, v in m3_108.items() if k not in ("_mask_only_bundle",)},
            "verdict": "ABSTAIN",
            "reason": "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE",
            "failure_flags": sorted(set([*m3_108.get("failure_flags", []), "COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE"])),
            "calibrated_score": 0.0,
            "normal_even_audit": normal_even_audit,
        }
        return _attach_universal_exit_contract(
            rec,
            method_name="exp109a_m3_common_abstain_shadow",
            common_texture_only_flag=True,
            pure_even_no_diff=True,
            n_stations_total=n_tot,
            n_outer_stations=n_out,
            admissible_width_set=w_set,
            identifiability_assumption=ident_assump,
            fit_executed=fit_exec,
            zero_shift_diagnostic_endpoint=zdiag,
        )

    # 2. Two-axis gradient & global competing-mode check before allowing SUPPORT/CONTRADICT
    axis_audit = None
    rec = {k: v for k, v in m3_108.items() if k != "_mask_only_bundle"}
    if m3_108["verdict"] in ("SUPPORT", "CONTRADICT"):
        fmask_s = surface_src_d0.valid_mask if src_buffered_mask is None else (np.asarray(src_buffered_mask, dtype=bool) & surface_src_d0.valid_mask)
        fmask_d = surface_dst_d0.valid_mask if dst_buffered_mask is None else (np.asarray(dst_buffered_mask, dtype=bool) & surface_dst_d0.valid_mask)
        use_dog = str(m3_108.get("winning_channel") or "dog") == "dog"
        if use_dog:
            fs, ms = compute_mask_normalized_dog_2d(surface_src_d0.intensities, fmask_s, float(surface_src_d0.sample_pitch_um))
            fd, md = compute_mask_normalized_dog_2d(surface_dst_d0.intensities, fmask_d, float(surface_dst_d0.sample_pitch_um))
        else:
            fs, ms = surface_src_d0.intensities, fmask_s
            fd, md = surface_dst_d0.intensities, fmask_d
        nuis = m3_108.get("nuisance_audit") or {}
        bg_v = float(nuis.get("bg_var") or 0.0)
        bg_g = bg_v * (_exact_dog_grad_noise_factor(float(surface_src_d0.sample_pitch_um)) if use_dog else 2.0)
        axis_audit = check_two_axis_info_and_competing_modes(
            fs, fd, ms & np.asarray(target_mask, dtype=bool), md,
            surface_dst_d0.uv_to_rc, surface_src_d0.uv_coords_um, proposal,
            sample_pitch_um=float(surface_src_d0.sample_pitch_um),
            est_err_um=float(m3_108["error_estimate_um"]),
            est_ci_lo_um=float(m3_108["error_ci_low_um"]),
            est_ci_hi_um=float(m3_108["error_ci_high_um"]),
            bg_grad_var_per_axis=bg_g,
        )
        if not axis_audit["identifiable"]:
            rec = {
                **rec,
                "verdict": "ABSTAIN",
                "reason": "ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE",
                "failure_flags": sorted(set([*rec.get("failure_flags", []), axis_audit["reason"]])),
                "calibrated_score": 0.0,
            }
    rec["axis_and_mode_audit"] = axis_audit
    return _attach_universal_exit_contract(
        rec,
        method_name="exp109a_m3_common_abstain_shadow",
        common_texture_only_flag=False if pure_even is False else None,
        pure_even_no_diff=pure_even,
        n_stations_total=n_tot,
        n_outer_stations=n_out,
        admissible_width_set=w_set,
        identifiability_assumption=ident_assump,
        fit_executed=fit_exec,
        zero_shift_diagnostic_endpoint=zdiag,
    )


def evaluate_exp109b_repaired_geom_shadow(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    n_null: int = FROZEN_N_NULL_10_9,
) -> dict[str, Any]:
    """Repaired shadow `M3` (`exp109b`) implementing ALL Section 4 `W` Rows 1–3 + static common
    odd-mode guard + two-axis/competing-mode abstention + nonrigid original-median bounds!
    """
    cv = load_coscientist_verifier_readonly()
    cfg = FROZEN_ROUND10_9_CONFIG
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
            "n_outer_sampled_kept": int(sc.get("n_outer_sampled_kept", 0)),
            "n_ray_continuity_kept": int(sc.get("n_ray_continuity_kept", 0)),
            "n_channel_eval_kept": int(sc.get("n_channel_eval_kept", 0)),
            "n_final_fitted": n_fit,
            "lost_from_original_frac": lost_f,
            "n_many_to_one_sign_conflicts_dst": int(sc.get("n_many_to_one_conflicts_dst", 0)),
            "n_halo_only_src": int(sc.get("n_halo_only_src", 0)),
            "surrogate_seed": int(surrogate_seed),
            "profile_summary": None,
            "diag_vs_joint_cov_audit": None,
            "static_common_audit": None,
            "axis_and_mode_audit": None,
            "nonrigid_bounds_audit": None,
        }
        base.update(extra)
        return _attach_universal_exit_contract(
            base,
            method_name="exp109b_m3_repaired_geom_shadow",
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

    # 1. Direct conflict-free outward sign evidence (ZERO nearest-fill voters!)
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

    # 2. Repair W-Row2: TRUE common-normal dual-endpoint separation at d=0 paired along 3D physical normal!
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

    # 4. Station 1 using per-side dual-endpoint separation (`sep_s_vx` / `sep_d_vx` from signs, NO 0.85 fallback!)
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
    sc_b["n_outer_sampled_kept"] = int(np.count_nonzero(ma_1 & direct_src & orig_elig & geom0_ok))

    # Strict raw-voxel disjointness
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

    def _ray_filt(y0: np.ndarray, ym: np.ndarray, y1: np.ndarray, m_in: np.ndarray, need_sh: np.ndarray) -> np.ndarray:
        m_c = m_in.copy()
        sh_m = m_c & need_sh
        if not np.any(sh_m):
            return m_c
        _, b0, _ = _local_window_stats_2d(y0, m_c, win_size=3)
        _, bm, _ = _local_window_stats_2d(ym, m_c, win_size=3)
        _, b1, _ = _local_window_stats_2d(y1, m_c, win_size=3)
        trough = sh_m & (bm < np.minimum(b0, b1) - float(cfg["m3_ray_trough_sigma_mult"]) * bg_std)
        if tissue_tau is not None:
            trough |= sh_m & ((bm < float(tissue_tau)) | (b1 < float(tissue_tau)))
        m_c &= ~trough
        sh_m = m_c & need_sh
        _, _, v0l = _local_window_stats_2d(y0, m_c, win_size=7)
        cnt1, _, v1l = _local_window_stats_2d(y1, m_c, win_size=7)
        sdr = np.sqrt(v1l / np.maximum(v0l, 1e-12))
        m_c &= ~(sh_m & ((cnt1 < 12.0) | (v1l < float(cfg["m3_local_var_snr_floor"]) * bg_var) | (sdr < float(cfg["m3_local_sd_ratio_floor"]))))
        sh_m = m_c & need_sh
        r0m, _ = _local_window_corr_2d(y0, ym, m_c, win_size=9)
        rm1, _ = _local_window_corr_2d(ym, y1, m_c, win_size=9)
        m_c &= ~(sh_m & ((~np.isfinite(r0m)) | (~np.isfinite(rm1)) | (r0m < float(cfg["m3_local_step_corr_floor"])) | (rm1 < float(cfg["m3_local_step_corr_floor"]))))
        return m_c

    ma_1 = _ray_filt(ys_0, ys_m1, ys_1, ma_1, need_sh_s)
    mb_1 = _ray_filt(yd_0, yd_m1, yd_1, mb_1, need_sh_d)
    # Enforce strict majority `2 * K > N_orig` on BOTH src & joint station 1!
    _, ok_b1_chk, _, _ = _bilinear_sample_station_on_a(
        yd_1, ok_d1 & mb_1, ids_d1, wts_d1, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_elig & ma_1 & direct_src & geom0_ok
    )
    n_s1_joint = int(np.count_nonzero(ok_b1_chk))
    sc_b["n_ray_continuity_kept"] = n_s1_joint
    if n_s1_joint < min_j or (not strict_majority_ok(n_s1_joint, n_orig)) or int(np.count_nonzero(mb_1)) < min_j:
        return _emit_abstain("ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS", ["EXCESSIVE_ORIGINAL_LANDMARK_LOSS"], sc_b, nuisance_audit=nuis)

    # 5. Cumulative deeper stations `m = 2, 3, 4` (strictly keeping `2 * K > N_orig`!)
    y_a_list = [ys_0, ys_1]
    pos_a_list = [surface_src_d0.positions_um, pos_s_1]
    ids_a_list = [ids_s0, ids_s1]
    wts_a_list = [wts_s0, wts_s1]
    ma_list = [ma_1, ma_1]
    y_b_list = [yd_0, yd_1]
    pos_b_list = [surface_dst_d0.positions_um, pos_d_1]
    ok_b_list = [ok_d0, ok_d1]
    ids_b_list = [ids_d0, ids_d1]
    wts_b_list = [wts_d0, wts_d1]
    mb_list = [mb_1, mb_1]

    step_ext = float(cfg["m3_outer_station_step_vx"])
    prev_ds = np.where(feas_s1, delta_s1, 0.0)
    prev_dd = np.where(feas_d1, delta_d1, 0.0)
    prev_ma, prev_mb = ma_1, mb_1
    prev_ya, prev_yb = ys_1, yd_1
    for _ in range(int(cfg["m3_max_extra_outer_stations"])):
        cur_ds, cur_dd = prev_ds + step_ext, prev_dd + step_ext
        pm_a = surface_src_d0.positions_um + ((prev_ds + 0.5 * step_ext) * pitch)[..., None] * n_out_s
        p1_a = surface_src_d0.positions_um + (cur_ds * pitch)[..., None] * n_out_s
        pm_b = surface_dst_d0.positions_um + ((prev_dd + 0.5 * step_ext) * pitch)[..., None] * n_out_d
        p1_b = surface_dst_d0.positions_um + (cur_dd * pitch)[..., None] * n_out_d
        ym_a, om_a, _, _ = sample_fn("A", pm_a, prev_ma)
        y1_a, o1_a, i1_a, w1_a = sample_fn("A", p1_a, prev_ma)
        ym_b, om_b, _, _ = sample_fn("B", pm_b, prev_mb)
        y1_b, o1_b, i1_b, w1_b = sample_fn("B", p1_b, prev_mb)
        ma_c = _ray_filt(prev_ya, ym_a, y1_a, prev_ma & om_a & o1_a, prev_ma & om_a & o1_a)
        mb_c = _ray_filt(prev_yb, ym_b, y1_b, prev_mb & om_b & o1_b, prev_mb & om_b & o1_b)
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
        _, ok_bk, _, _ = _bilinear_sample_station_on_a(
            y1_b, o1_b & mb_c, i1_b, w1_b, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_elig & ma_c & direct_src & geom0_ok
        )
        if not strict_majority_ok(int(np.count_nonzero(ok_bk)), n_orig):
            break
        y_a_list.append(y1_a); pos_a_list.append(p1_a); ids_a_list.append(i1_a); wts_a_list.append(w1_a); ma_list.append(ma_c)
        y_b_list.append(y1_b); pos_b_list.append(p1_b); ok_b_list.append(o1_b); ids_b_list.append(i1_b); wts_b_list.append(w1_b); mb_list.append(mb_c)
        prev_ds, prev_dd, prev_ma, prev_mb, prev_ya, prev_yb = cur_ds, cur_dd, ma_c, mb_c, y1_a, y1_b

    n_st = len(y_a_list)
    n_out_st = n_st - 1

    # 6. Dual-endpoint common-normal profile diagnostics paired along physical 3D normal + stencil-averaged logistic GLS + joint covariance!
    common_m = orig_elig & direct_src & geom0_ok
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
        yb_ids_list.append(ids_ba)
        yb_wts_list.append(wts_ba)
        nu_ok_list.append(nu_k)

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

    Es_mat = np.stack(Es_vecs, axis=0)
    Os_mat = np.stack(Os_vecs, axis=0)
    se_inv = np.linalg.inv(sig_e_joint)
    so_inv = np.linalg.inv(sig_o_joint)
    ones_s = np.ones(n_st, dtype=np.float64)
    e_mean = (ones_s @ se_inv @ Es_mat) / max(float(ones_s @ se_inv @ ones_s), 1e-12)
    e_res = Es_mat - e_mean[None, :]
    dof_fac = max(float(n_st - 1), 1.0)
    gof_even_joint = float(np.mean(np.sum(e_res * (se_inv @ e_res), axis=0))) / dof_fac
    gof_even_diag = float(np.mean(np.sum((e_res ** 2) / np.maximum(np.diag(sig_e_joint)[:, None], 1e-12), axis=0))) / dof_fac

    # Stencil-averaged logistic profile GLS over `w_grid` using FULL `so_inv`!
    w_grid = np.asarray(PROFILE_W_GRID_10_8, dtype=np.float64)
    chi2_w = np.empty(w_grid.size, dtype=np.float64)
    pbar_a_by_w: dict[float, np.ndarray] = {}
    pbar_b_by_w: dict[float, np.ndarray] = {}
    for wi, w_val in enumerate(w_grid):
        wf = float(w_val)
        pa_rows = [
            _stencil_avg_logistic_p(ids_a_list[k], wts_a_list[k], mid0_um, n_common_0, vol_shape, pitch, common_m, wf, origin_local)
            for k in range(n_st)
        ]
        pb_rows = [
            _stencil_avg_logistic_p(yb_ids_list[k], yb_wts_list[k], mid0_um, n_common_0, vol_shape, pitch, common_m, wf, origin_local)
            for k in range(n_st)
        ]
        pA_mat = np.stack(pa_rows, axis=0)
        pB_mat = np.stack(pb_rows, axis=0)
        G_w = pB_mat - pA_mat  # exact stencil-averaged odd coefficient in [-1, +1]
        SG = so_inv @ G_w
        num_d = np.sum(SG * Os_mat, axis=0)
        den_d = np.maximum(np.sum(G_w * SG, axis=0), 1e-12)
        D_hat = num_d / den_d
        res_o = Os_mat - G_w * D_hat[None, :]
        chi2_w[wi] = float(np.mean(np.sum(res_o * (so_inv @ res_o), axis=0))) / dof_fac
        pbar_a_by_w[wf] = np.mean(pA_mat[1:], axis=1)
        pbar_b_by_w[wf] = np.mean(pB_mat[1:], axis=1)

    best_i = int(np.argmin(chi2_w))
    w_hat = float(w_grid[best_i])
    gof_odd_joint = float(chi2_w[best_i])
    n_eff_prof = max(float(n_common) / (2.0 * math.pi * sig_sm * sig_sm), 4.0)
    tol_chi2 = float(cfg["m3_profile_adm_rss_z_mult"]) * math.sqrt(2.0 / max(n_eff_prof * max(n_st - 1, 1), 4.0))
    adm_idx = np.where(chi2_w <= chi2_w[best_i] + tol_chi2)[0]
    w_lo, w_hi = float(w_grid[int(adm_idx.min())]), float(w_grid[int(adm_idx.max())])
    w_adm_set = sorted({w_lo, w_hat, w_hi})

    nonmono_collapse = bool((z_odd[0] > float(cfg["m3_profile_odd_sig_z_thr"])) and (z_odd[1] < float(cfg["m3_profile_odd_collapse_ratio"]) * z_odd[0]) and (z_even[1] > float(cfg["m3_profile_even_persist_z_thr"])))
    even_nonconst = bool(gof_even_joint > float(cfg["m3_profile_gof_ratio_max"]))
    odd_mismatch = bool((n_st >= 3) and (gof_odd_joint > float(cfg["m3_profile_gof_ratio_max"])))
    pure_even = bool(float(np.max(z_odd)) <= float(cfg["m3_profile_odd_sig_z_thr"]))

    cov_audit = {
        "gof_even_diag": round(gof_even_diag, 4),
        "gof_even_joint": round(gof_even_joint, 4),
        "gof_odd_joint": round(gof_odd_joint, 4),
        "offdiag_corr_E_01": round(float(sig_e_joint[0, 1] / math.sqrt(max(sig_e_joint[0, 0] * sig_e_joint[1, 1], 1e-24))), 4) if n_st >= 2 else 0.0,
        "offdiag_corr_O_01": round(float(sig_o_joint[0, 1] / math.sqrt(max(sig_o_joint[0, 0] * sig_o_joint[1, 1], 1e-24))), 4) if n_st >= 2 else 0.0,
        "lambda_perp_vx": round(lam_perp, 4),
        "lambda_par_vx": round(lam_par, 4),
    }
    prof_summary = {
        "valid": True,
        "n_stations_total": n_st,
        "n_outer_stations": n_out_st,
        "n_common_landmarks": n_common,
        "z_even": [round(float(x), 4) for x in z_even],
        "z_odd": [round(float(x), 4) for x in z_odd],
        "gof_even_joint": round(gof_even_joint, 4),
        "gof_odd_joint": round(gof_odd_joint, 4),
        "w_lo": w_lo, "w_hat": w_hat, "w_hi": w_hi,
        "nonmonotone_odd_collapse": nonmono_collapse,
        "even_nonconstant": even_nonconst,
        "odd_model_mismatch": odd_mismatch,
        "pure_even_no_diff": pure_even,
        "nu_outer_means_vx": [round(float(np.mean(nu_ok_list[k][common_m])), 4) for k in range(1, n_st)],
    }

    flags: list[str] = []
    if nonmono_collapse: flags.append("PROFILE_NONMONOTONE_ODD_COLLAPSE")
    if even_nonconst: flags.append("PROFILE_EVEN_NONCONSTANT")
    if odd_mismatch: flags.append("PROFILE_ODD_MODEL_MISMATCH")

    # Early exits BEFORE de-mixing fit!
    if pure_even:
        return _emit_abstain(
            "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE",
            [*flags, "COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE"],
            sc_b,
            common_only=True, pure_even=True, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_set,
            ident_assump="external_w_max_required_for_zero_shift_identity_NOT_ENABLED",
            fit_exec=False,
            zdiag={"available": True, "z_even_max": round(float(np.max(z_even)), 4), "z_odd_max": round(float(np.max(z_odd)), 4), "note": "Zero-shift identity route held closed pending external PSF/mixing calibration."},
            profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )
    if flags:
        rsn = (
            "ABSTAIN_PROFILE_COMMON_SIGNAL_ODD_COLLAPSE" if nonmono_collapse
            else "ABSTAIN_PROFILE_ASYMMETRIC_OR_BORROWED_LAYER" if even_nonconst
            else "ABSTAIN_PROFILE_NONLOGISTIC_INTERFERENCE"
        )
        return _emit_abstain(
            rsn, flags, sc_b,
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_set,
            ident_assump="monotone_stencil_averaged_two_layer_transition",
            fit_exec=False, profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )
    if n_out_st == 1:
        return _emit_abstain(
            "ABSTAIN_SINGLE_OUTER_STATION_CANNOT_EXCLUDE_SHARED_MIXING",
            ["SINGLE_OUTER_STATION_UNIDENTIFIABLE"], sc_b,
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_set,
            ident_assump="requires_ge_2_outer_stations_for_bleed_cancellation",
            fit_exec=False, profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )

    def _stencil_demix_weights(w_val: float) -> Tuple[Optional[np.ndarray], float]:
        pw_a = pbar_a_by_w[float(w_val)]  # bleed fraction from B into outer A (`~1/(1+exp(nu/w))`)
        X = np.column_stack([np.ones(n_out_st, dtype=np.float64), pw_a])
        XtX = X.T @ X
        if abs(float(np.linalg.det(XtX))) < 1e-10:
            return None, 1e9
        c = X @ np.linalg.solve(XtX, np.array([1.0, 0.0], dtype=np.float64))
        return c, float(np.sum(c * c))

    c_hat, vif_hat = _stencil_demix_weights(w_hat)
    c_hi, vif_hi = _stencil_demix_weights(w_hi)
    if c_hat is None or vif_hat > float(cfg["m3_demix_max_vif_for_identifiable"]) or c_hi is None or vif_hi > float(cfg["m3_demix_max_vif_for_identifiable"]):
        return _emit_abstain(
            "ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED",
            ["ADMISSIBLE_HIGH_W_MIXING_NOT_EXCLUDED"], sc_b,
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_set,
            ident_assump="monotone_stencil_averaged_two_layer_transition",
            fit_exec=False, profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )

    # Common masks across retained outer stations `1..M`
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
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_set,
            ident_assump="monotone_stencil_averaged_two_layer_transition",
            fit_exec=False, profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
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
            common_only=False, pure_even=False, n_st_tot=n_st, n_out_st=n_out_st, w_set=w_adm_set,
            ident_assump="monotone_stencil_averaged_two_layer_transition",
            fit_exec=False, profile_summary=prof_summary, diag_vs_joint_cov_audit=cov_audit, nuisance_audit=nuis,
        )
    sc_b["n_ov0"] = int(fit["n_ov0"])
    sc_b["n_channel_eval_kept"] = int(fit["n_channel_eval_kept"])
    sc_b["n_final_fitted"] = int(fit["n_final_fitted"])
    n_fit = int(fit["n_final_fitted"])
    op_out, mc_out = inner["op_out"], inner["mc_out"]

    # Nonrigid worst-case original-median bounds over surviving fitted IDs!
    fm_2d = fit["fitted_orig_mask_2d"]
    uv_fit = surface_src_d0.uv_coords_um[fm_2d]
    un_fit = (uv_fit - frozen_lm["uv_origin_phys"]) / max(float(frozen_lm["uv_scale_phys"]), 1e-6)
    th = fit["theta_phys"]
    e_surv_um = np.hypot(th[0] + th[2] * un_fit[:, 0] + th[3] * un_fit[:, 1], th[1] + th[4] * un_fit[:, 0] + th[5] * un_fit[:, 1])
    nr_bounds = compute_nonrigid_original_median_bounds(e_surv_um, n_orig)
    est_um = float(fit["error_estimate_um"])
    ci_lo, ci_hi = float(fit["ci_lo_um"]), float(fit["ci_hi_um"])
    surv_shift_lo = min(0.0, ci_lo - est_um)
    surv_shift_hi = max(0.0, ci_hi - est_um)
    # Propagate width sensitivity envelope `{w_lo, w_hat, w_hi}`!
    for w_c in w_adm_set:
        if abs(w_c - w_hat) < 1e-9:
            continue
        cw_c, vif_c = _stencil_demix_weights(w_c)
        if cw_c is None or vif_c > float(cfg["m3_demix_max_vif_for_identifiable"]):
            flags.append("ADMISSIBLE_WIDTH_ENVELOPE_UNIDENTIFIABLE")
            continue
        sc_c, sd_c, lac, lbc = _build_dmx(cw_c)
        if min(float(np.var(lac[ma_use])), float(np.var(lbc[mb_use]))) / max(vif_c * bg_var, 1e-12) < float(cfg["m3_demix_min_snr"]):
            flags.append("ADMISSIBLE_WIDTH_ENVELOPE_LOW_SNR")
            continue
        fc = _compute_common_coord_dual_channel_fit_and_ci_v108(
            cv, sc_c, sd_c, target_mask, proposal, ma_use, mb_use, frozen_lm,
            ci_seed=int(surrogate_seed) + int(round(w_c * 100)), direct_sign_src=direct_src, n_boot=16,
        )
        if fc.get("valid", False):
            ci_lo = min(ci_lo, float(fc["ci_lo_um"]))
            ci_hi = max(ci_hi, float(fc["ci_hi_um"]))
            surv_shift_lo = min(surv_shift_lo, float(fc["ci_lo_um"]) - est_um)
            surv_shift_hi = max(surv_shift_hi, float(fc["ci_hi_um"]) - est_um)

    nr_ci_lo = max(0.0, float(nr_bounds["m_orig_min_um"]) + surv_shift_lo) if nr_bounds["strict_majority_holds"] else None
    nr_ci_hi = (float(nr_bounds["m_orig_max_um"]) + surv_shift_hi) if (nr_bounds["strict_majority_holds"] and not nr_bounds["upper_bound_is_infinite"]) else None

    # Static common-layer odd-mode consistency check (blocks common80/common95 in BOTH conventions!)
    static_audit = _check_static_common_layer_odd_consistency(
        la_hat, lb_hat, ma_use, mb_use, s_src_dmx, s_dst_dmx, proposal, orig_elig & direct_src,
        th, frozen_lm["uv_origin_phys"], float(frozen_lm["uv_scale_phys"]), vif_hat * bg_var,
    )
    # Two-axis gradient & competing-mode check on the de-mixed winning channel
    win_ch = fit["win"]
    bg_g_dmx = (vif_hat * bg_var) * (
        _exact_dog_grad_noise_factor(float(s_src_dmx.sample_pitch_um))
        if fit["winning_channel"] == "dog"
        else 2.0
    )
    axis_audit = check_two_axis_info_and_competing_modes(
        win_ch["surf"]["field_src"], win_ch["surf"]["field_dst"],
        win_ch["surf"]["eval_mask_src"] & orig_elig, win_ch["surf"]["valid_dst"],
        s_dst_dmx.uv_to_rc, s_src_dmx.uv_coords_um, proposal,
        sample_pitch_um=float(s_src_dmx.sample_pitch_um),
        est_err_um=est_um, est_ci_lo_um=ci_lo, est_ci_hi_um=ci_hi, bg_grad_var_per_axis=bg_g_dmx,
    )
    # 99-draw phase-marginal gate
    sv_win = _precompute_vectorized_shifts(win_ch["surf"], s_dst_dmx)
    ph_gate = _compute_phase_marginal_gate_99(
        cv, win_ch["surf"]["field_src"], win_ch["surf"]["field_dst"], win_ch["surf"]["eval_mask_src"],
        sv_win, len(win_ch["surf"]["offsets_1d"]), surrogate_seed=int(surrogate_seed), r_obs=float(win_ch["r_quad"]), n_draws=FROZEN_N_NULL_10_9,
    )

    # Independent failure flags
    if not strict_majority_ok(n_fit, n_orig): flags.append("NOT_STRICT_MAJORITY_ORIGINAL_LANDMARKS")
    if float(fit["n_eff"]) < float(cfg["m3_min_n_eff"]): flags.append("LOW_EFFECTIVE_DOF")
    if bool(fit["peak_censored"]): flags.append("CENSORED_BOUNDARY_PEAK")
    if not bool((ci_lo - 1e-6) <= est_um <= (ci_hi + 1e-6)): flags.append("CI_POINT_NOT_NATURALLY_INCLUDED")
    if mc_out["mc_straddles_alpha"]: flags.append("NULL_MC_UNCERTAINTY_STRADDLES_ALPHA")
    if (not mc_out["rejects_with_mc_margin"]) or (mc_out["q95"] is None) or (float(fit["t_joint_obs"]) < float(mc_out["q95"]) + float(cfg["m3_op_null_excess_margin"])): flags.append("OP_NULL_NOT_REJECTED")
    if float(ph_gate["p_hat"]) > float(cfg["alpha_exist"]): flags.append("PHASE_MARGINAL_GATE_NOT_REJECTED")
    if float(fit["sidelobe_delta_ll"]) < float(cfg["m3_min_sidelobe_ll"]) or float(fit["crlb_max_um"]) > float(cfg["exp_a4_max_crlb_um"]): flags.append("PERIODIC_OR_APERTURE_AMBIGUITY")
    if not static_audit.get("consistent", True): flags.append("STATIC_COMMON_LAYER_ODD_INCONSISTENT")
    if not axis_audit["identifiable"]: flags.append(axis_audit["reason"])

    if "NOT_STRICT_MAJORITY_ORIGINAL_LANDMARKS" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_EXCESSIVE_LANDMARK_LOSS"
    elif "LOW_EFFECTIVE_DOF" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_LOW_EFFECTIVE_DOF"
    elif "ADMISSIBLE_WIDTH_ENVELOPE_UNIDENTIFIABLE" in flags or "ADMISSIBLE_WIDTH_ENVELOPE_LOW_SNR" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_ADMISSIBLE_SHARED_MIXING_NOT_EXCLUDED"
    elif "STATIC_COMMON_LAYER_ODD_INCONSISTENT" in flags:
        verdict, reason = "ABSTAIN", "ABSTAIN_COMMON_LAYER_ODD_RESIDUAL_UNEXPLAINED"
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
            verdict, reason = "CONTRADICT", "CONTRADICT_OUTWARD_DISPLACED_CORRESPONDENCE"
        else:
            flags.append("WEAK_DISPLACED_PEAK")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_WEAK_UNIDENTIFIABLE_DISPLACED_PEAK"
    elif nr_ci_hi is not None and nr_ci_hi <= SYNTH_TRUTH_TOL_UM:
        if not (math.isfinite(float(fit["r0_win"])) and float(fit["r0_win"]) >= float(cfg["m3_min_r0_support"])):
            flags.append("LOW_PROPOSAL_CORR")
            verdict, reason = "ABSTAIN", "ABSTAIN_OUTWARD_LOW_PROPOSAL_CORR"
        else:
            verdict, reason = "SUPPORT", "SUPPORTED_OUTWARD_REPAIRED_GEOM_STENCIL_JOINT"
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
        "model_extrapolated_full_orig_estimate_um": round(float(fit["error_estimate_extrapolated_full_orig_um"]), 4),
        "model_extrapolated_ci_um": [round(ci_lo, 4), round(ci_hi, 4)],
        "nonrigid_orig_median_min_um": nr_bounds["m_orig_min_um"],
        "nonrigid_orig_median_max_um": nr_bounds["m_orig_max_um"],
        "nonrigid_orig_ci_low_um": None if nr_ci_lo is None else round(nr_ci_lo, 4),
        "nonrigid_orig_ci_high_um": None if nr_ci_hi is None else round(nr_ci_hi, 4),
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
        "n_outer_sampled_kept": int(sc_b["n_outer_sampled_kept"]),
        "n_ray_continuity_kept": int(sc_b["n_ray_continuity_kept"]),
        "n_channel_eval_kept": int(sc_b["n_channel_eval_kept"]),
        "n_final_fitted": n_fit,
        "lost_from_original_frac": round(float(max(0, n_orig - n_fit) / max(n_orig, 1)), 6),
        "n_many_to_one_sign_conflicts_dst": int(sc_b["n_many_to_one_conflicts_dst"]),
        "n_halo_only_src": int(sc_b["n_halo_only_src"]),
        "halo_dog_weight_fraction_on_voters": compute_halo_dog_weight_fraction(direct_src, signs["halo_only_src"], fit["dog_surf"]["eval_mask_src"], float(s_src_dmx.sample_pitch_um)),
        "n_eff": round(float(fit["n_eff"]), 4),
        "p_out_op_null": mc_out["p_hat"],
        "p_out_op_null_mc_upper95": mc_out["p_mc_upper95"],
        "op_null_n_draws": mc_out["n_null"],
        "phase_gate_n_draws": ph_gate["n_draws"],
        "profile_summary": prof_summary,
        "diag_vs_joint_cov_audit": cov_audit,
        "static_common_audit": static_audit,
        "axis_and_mode_audit": axis_audit,
        "nonrigid_bounds_audit": nr_bounds,
        "nuisance_audit": nuis,
        "surrogate_seed": int(surrogate_seed),
    }
    return _attach_universal_exit_contract(
        rec,
        method_name="exp109b_m3_repaired_geom_shadow",
        common_texture_only_flag=False,
        pure_even_no_diff=False,
        n_stations_total=n_st,
        n_outer_stations=n_out_st,
        admissible_width_set=w_adm_set,
        identifiability_assumption="monotone_stencil_averaged_two_layer_transition",
        fit_executed=True,
    )


# =============================================================================
# 4. REPAIRED 12-PLANE SLAB SHADOW ESTIMATORS (`V`/`E` Rows 4–7, `Return/` untouched!)
# =============================================================================


def _keys_cubic_kernel(t: np.ndarray) -> np.ndarray:
    """Finite-support Keys/Catmull-Rom cubic kernel (`a = -0.5`), identically `0.0` for `|t| >= 2`."""
    x = np.abs(t)
    w = np.zeros_like(x, dtype=np.float64)
    m1 = x < 1.0
    m2 = (x >= 1.0) & (x < 2.0)
    w[m1] = (1.5 * x[m1] - 2.5) * x[m1] * x[m1] + 1.0
    w[m2] = ((-0.5 * x[m2] + 2.5) * x[m2] - 4.0) * x[m2] + 2.0
    return w


def keys_bicubic_sample_2d(
    img: np.ndarray,
    valid_mask: np.ndarray,
    cy: np.ndarray,
    cx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Repair V-Row5: strictly finite-support 4x4 Keys bicubic sampler!

    Response to any impulse outside `[floor(c)-1 .. floor(c)+2]` is **identically `0.0`**.
    """
    h, w = img.shape
    cy_a = np.asarray(cy, dtype=np.float64)
    cx_a = np.asarray(cx, dtype=np.float64)
    y0 = np.floor(cy_a).astype(np.int64)
    x0 = np.floor(cx_a).astype(np.int64)
    fy = cy_a - y0
    fx = cx_a - x0
    wy = [_keys_cubic_kernel(fy - float(d)) for d in (-1, 0, 1, 2)]
    wx = [_keys_cubic_kernel(fx - float(d)) for d in (-1, 0, 1, 2)]

    acc = np.zeros(cy_a.shape, dtype=np.float64)
    ok = np.isfinite(cy_a) & np.isfinite(cx_a)
    for dy_i, dy in enumerate((-1, 0, 1, 2)):
        rr = y0 + dy
        ry_in = (rr >= 0) & (rr < h)
        rr_c = np.clip(rr, 0, h - 1)
        for dx_i, dx in enumerate((-1, 0, 1, 2)):
            cc = x0 + dx
            wt = wy[dy_i] * wx[dx_i]
            active = np.abs(wt) > 1e-12
            in_b = ry_in & (cc >= 0) & (cc < w)
            cc_c = np.clip(cc, 0, w - 1)
            ok &= (~active) | (in_b & valid_mask[rr_c, cc_c])
            acc += np.where(active & in_b & valid_mask[rr_c, cc_c], wt * img[rr_c, cc_c], 0.0)
    return np.where(ok, acc, np.nan), ok


def gaussian_blur_strict_2d(
    img: np.ndarray,
    valid_mask: np.ndarray,
    sigma: float,
    *,
    truncate: float = float(FROZEN_ROUND10_9_CONFIG["slab_gaussian_truncate"]),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Repair V-Row5: exact radius-matched Gaussian blur (`0.0` leakage from missing outer pixels!)."""
    s = abs(float(sigma))
    if s < 1e-4:
        return img.copy(), np.asarray(valid_mask, dtype=bool).copy(), 1.0
    rad = int(math.ceil(float(truncate) * s))
    k_win = 2 * rad + 1
    m_out = ndi.binary_erosion(np.asarray(valid_mask, dtype=bool), structure=np.ones((k_win, k_win), dtype=bool), border_value=0)
    clean = np.where(valid_mask, img, 0.0)
    out = ndi.gaussian_filter(clean, sigma=s, mode="constant", cval=0.0, truncate=float(truncate))
    kx = np.exp(-0.5 * (np.arange(-rad, rad + 1) / s) ** 2)
    kx /= np.sum(kx)
    v_scale = float(np.sum(kx * kx) ** 2)
    return np.where(m_out, out, np.nan), m_out, v_scale


def extract_slab_cube_repaired(obs: Mapping[str, Any], max_shift_um: float = 44.0) -> dict[str, Any]:
    """Repair V-Row4: strict paired ID subset inclusion (`fitted <= retained <= eligible <= original`)!"""
    ver_mod, _, _ = load_coscientist_10_8_modules_readonly()
    ver_mod.validate_blind_obs(obs)
    ay, ax = ver_mod.get_axes_um(obs)
    disk = np.asarray(obs["disk"], dtype=bool)
    p = float(obs["pitch_um"])
    py, px = obs.get("proposal_um", (0.0, 0.0))
    iy, ix = np.nonzero(disk)
    n_orig = int(len(iy))
    n_y, n_x = obs["volume"].shape[1], obs["volume"].shape[2]

    # Paired central eligibility on the frozen original disk IDs under nonzero proposal_um!
    _, _, full_cm, _ = ver_mod.sample_plane_coords(obs, -0.425, (0.0, 0.0))
    _, _, full_cp, _ = ver_mod.sample_plane_coords(obs, +0.425, (py, px))
    elig_on_disk = full_cm & full_cp
    elig_mask_2d = np.zeros_like(disk, dtype=bool)
    elig_mask_2d[iy[elig_on_disk], ix[elig_on_disk]] = True
    n_elig = int(np.count_nonzero(elig_mask_2d))

    dy_step = float(ay[1] - ay[0]) if len(ay) > 1 else p
    dx_step = float(ax[1] - ax[0]) if len(ax) > 1 else p
    pad_y = int(math.ceil((max_shift_um + abs(py)) / dy_step)) + 6
    pad_x = int(math.ceil((max_shift_um + abs(px)) / dx_step)) + 6
    y0, y1 = max(0, int(iy.min()) - pad_y), min(len(ay), int(iy.max()) + pad_y + 1)
    x0, x1 = max(0, int(ix.min()) - pad_x), min(len(ax), int(ix.max()) + pad_x + 1)
    sub_ay, sub_ax = ay[y0:y1], ax[x0:x1]
    sub_disk = disk[y0:y1, x0:x1].copy()
    sub_elig = elig_mask_2d[y0:y1, x0:x1].copy()
    h, w = sub_disk.shape

    lat_y = ((n_y - 1) * p / 2.0 + sub_ay) / p
    lat_x = ((n_x - 1) * p / 2.0 + sub_ax) / p
    yy, xx = np.meshgrid(lat_y, lat_x, indexing="ij")
    vol_clean = np.where(obs["valid"], obs["volume"], 0.0)
    valid_f = obs["valid"].astype(np.float64)
    cube = np.empty((12, h, w), dtype=np.float64)
    full_12 = np.ones((h, w), dtype=bool)
    for k in range(12):
        coords_k = [np.full(h * w, float(k)), yy.ravel(), xx.ravel()]
        wk = ndi.map_coordinates(valid_f, coords_k, order=1, mode="constant", cval=0.0).reshape(h, w)
        vk = ndi.map_coordinates(vol_clean, coords_k, order=1, mode="constant", cval=0.0).reshape(h, w)
        fk = wk >= (1.0 - 1e-10)
        full_12 &= fk
        cube[k] = np.where(fk, vk, np.nan)

    # Strict intersection: `retained <= eligible <= original`!
    retained_mask = sub_elig & full_12
    n_ret = int(np.count_nonzero(retained_mask))
    assert n_ret <= n_elig <= n_orig
    return {
        "cube": cube,
        "full_12": full_12,
        "sub_disk": sub_disk,
        "sub_elig": sub_elig,
        "retained_mask": retained_mask,
        "sub_ay": sub_ay,
        "sub_ax": sub_ax,
        "dy_um": dy_step,
        "dx_um": dx_step,
        "pitch_um": p,
        "proposal_um": (float(py), float(px)),
        "counts": {
            "original": n_orig,
            "eligible": n_elig,
            "retained": n_ret,
            "final_fitted": 0,  # `0` until fit actually executes!
        },
    }


def _slab_structure_and_modes_check(
    img_a: np.ndarray,
    img_b: np.ndarray,
    full_mask: np.ndarray,
    eval_mask: np.ndarray,
    dy_um: float,
    dx_um: float,
    py_um: float,
    px_um: float,
    max_shift_um: float,
    est_r_um: float,
    ci_lo_um: float,
    ci_hi_um: float,
    bg_var_a: float,
    bg_var_b: float,
) -> dict[str, Any]:
    """Two-axis gradient/Fisher rank check + global competing-mode check for 12-plane slab models."""
    cfg = FROZEN_ROUND10_9_CONFIG
    ev = eval_mask & full_mask & np.isfinite(img_a) & np.isfinite(img_b)
    vp = ev[:-1, :-1] & ev[1:, :-1] & ev[:-1, 1:]
    if int(np.count_nonzero(vp)) < 16:
        return {"identifiable": False, "reason": "TOO_FEW_GRAD_PIXELS", "n_competing_modes": 0}
    gy = img_a[1:, :-1] - img_a[:-1, :-1]
    gx = img_a[:-1, 1:] - img_a[:-1, :-1]
    G = np.array([[float(np.mean(gy[vp] ** 2)), float(np.mean(gy[vp] * gx[vp]))], [float(np.mean(gx[vp] * gy[vp])), float(np.mean(gx[vp] ** 2))]], dtype=np.float64)
    gn = max(2.0 * float(bg_var_a), 1e-8)
    Gs = G - gn * np.eye(2)
    eigs = np.linalg.eigvalsh(0.5 * (Gs + Gs.T))
    lam_min = max(0.0, float(eigs[0]))
    lam_max = max(float(eigs[1]), 1e-12)
    weak = bool((lam_min / gn) < float(cfg["min_weak_axis_grad_snr"]) or (lam_min / lam_max) < float(cfg["min_grad_anisotropy_ratio"]))

    h, w = full_mask.shape
    ry, rx = np.nonzero(ev)
    ymin, ymax = int(ry.min()), int(ry.max()) + 1
    xmin, xmax = int(rx.min()), int(rx.max()) + 1
    m_sub = ev[ymin:ymax, xmin:xmax]
    a0 = np.where(full_mask, img_a, 0.0)
    b_sub = np.where(full_mask, img_b, 0.0)[ymin:ymax, xmin:xmax][m_sub]
    mly, mlx = int(math.ceil(max_shift_um / dy_um)), int(math.ceil(max_shift_um / dx_um))
    r_grid = np.full((2 * mly + 1, 2 * mlx + 1), -1.0, dtype=np.float64)
    v_grid = np.zeros_like(r_grid, dtype=bool)
    p_cnt = float(ry.size)
    for ly in range(-mly, mly + 1):
        if ymin - ly < 0 or ymax - ly > h:
            continue
        for lx in range(-mlx, mlx + 1):
            if math.hypot(ly * dy_um, lx * dx_um) > max_shift_um + 4.0 or xmin - lx < 0 or xmax - lx > w:
                continue
            ma = full_mask[ymin - ly : ymax - ly, xmin - lx : xmax - lx][m_sub]
            if int(np.count_nonzero(ma)) < int(0.65 * p_cnt):
                continue
            av = a0[ymin - ly : ymax - ly, xmin - lx : xmax - lx][m_sub][ma]
            bv = b_sub[ma]
            ac, bc = av - float(np.mean(av)), bv - float(np.mean(bv))
            den = math.sqrt(max(float(np.sum(ac * ac)) * float(np.sum(bc * bc)), 1e-24))
            if den <= 1e-12:
                continue
            r_grid[ly + mly, lx + mlx] = float(np.sum(ac * bc)) / den
            v_grid[ly + mly, lx + mlx] = True
    if not np.any(v_grid):
        return {"identifiable": False, "reason": "NO_VALID_MODE_GRID", "n_competing_modes": 0}
    n_eff_p = max(p_cnt / 4.0, 12.0)
    ell = -0.5 * n_eff_p * np.log(np.maximum(1.0 - np.clip(r_grid, -0.99, 0.999) ** 2, 1e-6))
    near = v_grid & (ell >= float(np.max(ell[v_grid])) - float(cfg["competing_mode_delta_ll"]))
    lbl, n_c = ndi.label(near, structure=np.ones((3, 3), dtype=int))
    radii = [float(est_r_um)]
    for cid in range(1, n_c + 1):
        my, mx = np.where(lbl == cid)
        ey = (my - mly) * dy_um - py_um
        ex = (mx - mlx) * dx_um - px_um
        rs = np.hypot(ey, ex)
        radii.extend([float(rs.min()), float(rs.max())])
    fmin, fmax = min(float(ci_lo_um), min(radii)), max(float(ci_hi_um), max(radii))
    comp_strad = bool((n_c >= 2 or (max(radii) - min(radii)) > 20.0) and fmin <= SYNTH_TRUTH_TOL_UM and fmax > SYNTH_TRUTH_TOL_UM)
    return {
        "identifiable": bool((not weak) and (not comp_strad)),
        "reason": "WEAK_AXIS_APERTURE_AMBIGUITY" if weak else ("COMPETING_MODES_STRADDLE_25UM" if comp_strad else "OK"),
        "lambda_min_snr": round(lam_min / gn, 4),
        "anisotropy_ratio": round(lam_min / lam_max, 4),
        "n_competing_modes": int(n_c),
        "feas_r_min_um": round(fmin, 4),
        "feas_r_max_um": round(fmax, 4),
    }


def run_cosci_m1_repaired_shadow(obs: Mapping[str, Any], cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Repaired 12-plane slab `cosci_m1_repaired_shadow` (ZERO modifications to `Return/`!).

    Fixes all Section 4 `V` Rows 4–7 issues: strict ID subset inclusion, finite-support 4x4 Keys
    bicubic shifts, `truncate=3.0` Gaussian blur, closed common-texture-only identity branch,
    multi-start `L-BFGS-B` retaining optimizer status/branch margin, no silently dropped failed
    width fits, two-axis/competing-mode abstention, and nonrigid original-median bounds.
    """
    ver_mod, _, frozen_cfg_raw = load_coscientist_10_8_modules_readonly()
    c = dict(frozen_cfg_raw["M1_ProfileForward"]) if cfg is None else dict(cfg)
    ext = extract_slab_cube_repaired(obs, max_shift_um=float(c["max_shift_um"]))
    cnt = dict(ext["counts"])
    n_orig, n_elig, n_ret = cnt["original"], cnt["eligible"], cnt["retained"]

    def _ab(rsn: str, *, common_only: Optional[bool] = None, fit_exec: bool = False, extra: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        rec = {
            "arm_available": True,
            "verdict": "ABSTAIN",
            "reason": rsn,
            "counts": {**cnt, "final_fitted": cnt["final_fitted"] if fit_exec else 0},
            "n_original_eligible": n_elig,
            "n_final_fitted": cnt["final_fitted"] if fit_exec else 0,
            "error_estimate_um": None,
            "error_ci_low_um": None,
            "error_ci_high_um": None,
        }
        if extra:
            rec.update(extra)
        return _attach_universal_exit_contract(
            rec, method_name="cosci_m1_repaired_shadow",
            common_texture_only_flag=common_only, pure_even_no_diff=common_only,
            n_stations_total=12, n_outer_stations=10,
            admissible_width_set=rec.get("admissible_width_set", []),
            identifiability_assumption="12_plane_monotone_tilted_logistic_slab_with_external_wmax",
            fit_executed=fit_exec,
        )

    if not strict_majority_ok(n_ret, n_orig) or n_ret < 40:
        return _ab("ABSTAIN_INSUFFICIENT_STRICT_MAJORITY_LANDMARKS", fit_exec=False)

    cube, full_12, ret_mask = ext["cube"], ext["full_12"], ext["retained_mask"]
    sub_ay, sub_ax = ext["sub_ay"], ext["sub_ax"]
    dy_um, dx_um = ext["dy_um"], ext["dx_um"]
    py_um, px_um = ext["proposal_um"]
    nm = ver_mod.estimate_noise_model(cube[:, ret_mask], ret_mask)
    Sz_inv, P, P_eff = nm["Sz_inv"], nm["P"], nm["P_eff"]
    dof_scale = P_eff / P
    mp_edge = (1.0 + math.sqrt(12.0 / max(P_eff, 5.0))) ** 2
    if nm["w_eigs"][0] < max(float(c["sig_eig_factor"]) * mp_edge, 2.2):
        return _ab("ABSTAIN_NO_COHERENT_SIGNAL_NOISE_ONLY", fit_exec=False)

    _, D_c0, rss_c0, _, (_, vDD_c0, _) = ver_mod.gls_unmix_tilted(cube, ret_mask, sub_ay, sub_ax, Sz_inv, 1.0, 0.0, 0.0, 0.0)
    odd_z_c0 = (float(np.var(D_c0[ret_mask])) / max(vDD_c0, 1e-12) - 1.0) / math.sqrt(2.0 / max(P_eff, 5.0))

    # Multi-start L-BFGS-B retaining ALL competing minima & optimizer status!
    starts = [(0.35, 0.0), (1.0, 0.0), (2.5, 0.0), (1.0, -1.2), (1.0, 1.2)]
    bounds = [(math.log(float(c["w_min"])), math.log(float(c["w_max"]))), (-2.8, 2.8), (-2.5, 2.5), (-2.5, 2.5)]
    def _obj(u: np.ndarray) -> float:
        return float(ver_mod.gls_unmix_tilted(cube, ret_mask, sub_ay, sub_ax, Sz_inv, math.exp(float(u[0])), float(u[1]), float(u[2]), float(u[3]), return_maps=False))

    sols = []
    for w0, z0 in starts:
        rs = optimize.minimize(_obj, x0=[math.log(w0), z0, 0.0, 0.0], method="L-BFGS-B", bounds=bounds, options={"maxiter": 40, "ftol": 1e-6})
        sols.append({"fun": float(rs.fun), "w": math.exp(float(rs.x[0])), "z0": float(rs.x[1]), "ty": float(rs.x[2]), "tx": float(rs.x[3]), "status": int(rs.status), "nit": int(rs.nit)})
    sols.sort(key=lambda d: d["fun"])
    best = sols[0]
    w_hat, z0_hat, ty_hat, tx_hat, rss_best = best["w"], best["z0"], best["ty"], best["tx"], best["fun"]
    gof_z = (rss_best / (10.0 * P) - 1.0) / math.sqrt(2.0 / max(10.0 * P_eff, 10.0))
    if gof_z > float(c["gof_z_max"]):
        return _ab("ABSTAIN_TWO_LAYER_MODEL_VIOLATION", common_only=False, fit_exec=False, extra={"optimizer_top2": sols[:2], "gof_z": round(gof_z, 4)})

    # CLOSED zero-odd identity route (Ada's First Change)!
    lr_c0_gain = dof_scale * (rss_c0 - rss_best)
    if odd_z_c0 < 2.2:
        return _ab(
            "ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE",
            common_only=True, fit_exec=False,
            extra={"odd_z_c0": round(odd_z_c0, 4), "lr_c0_gain": round(lr_c0_gain, 4), "optimizer_top2": sols[:2]},
        )
    if abs(z0_hat) > 2.6:
        return _ab("ABSTAIN_INTERFACE_NEAR_SLAB_BOUNDARY", common_only=False, fit_exec=False, extra={"z0_hat": round(z0_hat, 4), "optimizer_top2": sols[:2]})

    # Profile width set — NEVER silently drop failed admissible `w`!
    w_grid = np.geomspace(float(c["w_min"]), float(c["w_max"]), 9)
    ws_in = [float(wc) for wc in w_grid if dof_scale * (_obj(np.array([math.log(float(wc)), z0_hat, ty_hat, tx_hat])) - rss_best) <= float(c["prof_lr_thresh"])]
    if not ws_in:
        ws_in = [w_hat]
    ws_eval = sorted(set([ws_in[0], w_hat, ws_in[-1]]))
    ry_ret, rx_ret = np.nonzero(ret_mask)
    h, w_sz = full_12.shape
    y_min, y_max = int(ry_ret.min()), int(ry_ret.max()) + 1
    x_min, x_max = int(rx_ret.min()), int(rx_ret.max()) + 1
    m_sub = ret_mask[y_min:y_max, x_min:x_max]
    mly, mlx = int(math.ceil(float(c["max_shift_um"]) / dy_um)), int(math.ceil(float(c["max_shift_um"]) / dx_um))
    r1_lat = float(nm["r_lat_1"])

    evals = []
    for wc in ws_eval:
        M_f, D_f, _, Om, _ = ver_mod.gls_unmix_tilted(cube, full_12, sub_ay, sub_ax, Sz_inv, wc, z0_hat, ty_hat, tx_hat)
        A_f, B_f = M_f - D_f, M_f + D_f
        wAA, wAB, wBB = Om[0, 0], Om[0, 1], Om[1, 1]
        A0, B0 = np.where(full_12, A_f, 0.0), np.where(full_12, B_f, 0.0)
        B_sub = B0[y_min:y_max, x_min:x_max][m_sub]
        best_rho, best_lag = -1e9, (0, 0)
        for ly in range(-mly, mly + 1):
            if y_min - ly < 0 or y_max - ly > h:
                continue
            for lx in range(-mlx, mlx + 1):
                if (ly * dy_um) ** 2 + (lx * dx_um) ** 2 > (float(c["max_shift_um"]) + 4.0) ** 2 or x_min - lx < 0 or x_max - lx > w_sz:
                    continue
                ma = full_12[y_min - ly : y_max - ly, x_min - lx : x_max - lx][m_sub]
                if int(np.count_nonzero(ma)) < int(0.75 * P):
                    continue
                av = A0[y_min - ly : y_max - ly, x_min - lx : x_max - lx][m_sub][ma]
                bv = B_sub[ma]
                ac, bc = av - float(np.mean(av)), bv - float(np.mean(bv))
                rn = (r1_lat ** math.hypot(ly, lx)) if (ly or lx) else 1.0
                rho = (float(np.mean(ac * bc)) - wAB * rn) / math.sqrt(max(float(np.mean(ac ** 2)) - wAA, 1e-4) * max(float(np.mean(bc ** 2)) - wBB, 1e-4))
                if rho > best_rho:
                    best_rho, best_lag = rho, (ly, lx)

        # Evaluate blur candidates with strict truncate=3.0 & Keys 4x4 bicubic!
        def _eval_pair(sb: float, dyp: float, dxp: float) -> Tuple[float, float, float, int, float, Optional[np.ndarray], np.ndarray, np.ndarray, float, float]:
            if sb > 1e-4:
                Au, mAu, vAs = gaussian_blur_strict_2d(A_f, full_12, sb)
                Bu, mBu, vBs = B_f, full_12, 1.0
            elif sb < -1e-4:
                Au, mAu, vAs = A_f, full_12, 1.0
                Bu, mBu, vBs = gaussian_blur_strict_2d(B_f, full_12, -sb)
            else:
                Au, mAu, vAs = A_f, full_12, 1.0
                Bu, mBu, vBs = B_f, full_12, 1.0
            av_a, ok_a = keys_bicubic_sample_2d(np.where(mAu, Au, 0.0), mAu, ry_ret.astype(np.float64) - dyp, rx_ret.astype(np.float64) - dxp)
            keep = ok_a & mBu[ry_ret, rx_ret]
            cnt_k = int(np.count_nonzero(keep))
            if (not strict_majority_ok(cnt_k, n_orig)) or cnt_k < 30:
                return 1e6, -1.0, 1.0, cnt_k, 1.0, None, Au, Bu, vAs, vBs
            av, bv = av_a[keep], Bu[ry_ret[keep], rx_ret[keep]]
            ac, bc = av - float(np.mean(av)), bv - float(np.mean(bv))
            vnA, vnB = wAA * vAs, wBB * vBs
            dvox = math.hypot(dyp, dxp)
            rc = (r1_lat ** dvox) if dvox > 1e-6 else 1.0
            cn = wAB * rc
            vAs_s, vBs_s = max(float(np.mean(ac ** 2)) - vnA, 1e-4), max(float(np.mean(bc ** 2)) - vnB, 1e-4)
            rho = (float(np.mean(ac * bc)) - cn) / math.sqrt(vAs_s * vBs_s)
            kap = float(np.clip(math.sqrt(vBs_s / vAs_s), 0.5, 2.0))
            res = bc - kap * ac
            vn = max(vnB + kap * kap * vnA - 2.0 * kap * cn, 1e-8)
            Q = float(np.mean(res ** 2)) / vn
            unex = max(0.0, float(np.mean(res ** 2)) - vn) / max(vBs_s + kap * kap * vAs_s, 1e-4)
            return Q, rho, kap, cnt_k, unex, keep, Au, Bu, vAs, vBs

        best_sb, best_sc = 0.0, 1e12
        for sb in (0.0, 0.7, -0.7, 1.1, -1.1):
            Qv = _eval_pair(sb, float(best_lag[0]), float(best_lag[1]))[0] + (0.08 if abs(sb) > 0 else 0.0)
            if Qv < best_sc:
                best_sc, best_sb = Qv, sb
        if best_sb > 1e-4:
            Au, mAu, vAs_b = gaussian_blur_strict_2d(A_f, full_12, best_sb)
            Bu, mBu, vBs_b = B_f, full_12, 1.0
        elif best_sb < -1e-4:
            Au, mAu, vAs_b = A_f, full_12, 1.0
            Bu, mBu, vBs_b = gaussian_blur_strict_2d(B_f, full_12, -best_sb)
        else:
            Au, mAu, vAs_b = A_f, full_12, 1.0
            Bu, mBu, vBs_b = B_f, full_12, 1.0
        res_d = optimize.minimize(
            lambda v: _eval_pair(best_sb, float(v[0]), float(v[1]))[0],
            x0=[float(best_lag[0]), float(best_lag[1])], method="Nelder-Mead",
            options={"xatol": 0.015, "fatol": 1e-4, "maxiter": 60},
        )
        dyp, dxp = float(res_d.x[0]), float(res_d.x[1])
        Q_o, rho_o, kap_o, n_fit_w, unex_o, keep_o, _, _, _, _ = _eval_pair(best_sb, dyp, dxp)
        if keep_o is None:
            return _ab("ABSTAIN_FAILED_WIDTH_PROFILE_EVALUATION", common_only=False, fit_exec=False, extra={"admissible_width_set": ws_eval, "failed_w": wc})

        eps_fd = 0.20
        a0, m0 = keys_bicubic_sample_2d(np.where(mAu, Au, 0.0), mAu, ry_ret - dyp, rx_ret - dxp)
        apy, mpy = keys_bicubic_sample_2d(np.where(mAu, Au, 0.0), mAu, ry_ret - (dyp + eps_fd), rx_ret - dxp)
        amy, mmy = keys_bicubic_sample_2d(np.where(mAu, Au, 0.0), mAu, ry_ret - (dyp - eps_fd), rx_ret - dxp)
        apx, mpx = keys_bicubic_sample_2d(np.where(mAu, Au, 0.0), mAu, ry_ret - dyp, rx_ret - (dxp + eps_fd))
        amx, mmx = keys_bicubic_sample_2d(np.where(mAu, Au, 0.0), mAu, ry_ret - dyp, rx_ret - (dxp - eps_fd))
        kf = m0 & mpy & mmy & mpx & mmx & mBu[ry_ret, rx_ret]
        if int(np.count_nonzero(kf)) < 30:
            return _ab("ABSTAIN_FAILED_FD_FOOTPRINT", common_only=False, fit_exec=False, extra={"admissible_width_set": ws_eval, "failed_w": wc})
        r0 = (Bu[ry_ret[kf], rx_ret[kf]] - float(np.mean(Bu[ry_ret[kf], rx_ret[kf]]))) - kap_o * (a0[kf] - float(np.mean(a0[kf])))
        J = np.column_stack([-kap_o * (apy[kf] - amy[kf]) / (2.0 * eps_fd), -kap_o * (apx[kf] - amx[kf]) / (2.0 * eps_fd)])
        mf2 = np.zeros_like(ret_mask); mf2[ry_ret[kf], rx_ret[kf]] = True
        bids, G_n = ver_mod.make_spatial_blocks(mf2)
        H_m = (J.T @ J) / int(np.count_nonzero(kf))
        meat = np.zeros((2, 2))
        for b in range(G_n):
            mb = bids == b
            gb = (J[mb].T @ r0[mb]) / int(np.count_nonzero(kf))
            meat += np.outer(gb, gb)
        H_inv = linalg.inv(H_m + 1e-6 * np.eye(2))
        cov_pix = (G_n / max(G_n - 1, 1)) * (H_inv @ meat @ H_inv)
        ey, ex = dyp * dy_um - py_um, dxp * dx_um - px_um
        sc_m = np.diag([dy_um, dx_um])
        cov_um = (float(c["se_scale"]) ** 2) * (sc_m @ cov_pix @ sc_m)
        r_hat = math.hypot(ey, ex)
        tc = float(stats.t.ppf(0.975, df=max(G_n - 1, 2)))
        u_v = np.array([ey / max(r_hat, 1e-9), ex / max(r_hat, 1e-9)]) if r_hat > 1e-6 else np.array([1.0, 0.0])
        se_r = math.sqrt(max(float(u_v @ cov_um @ u_v), 1e-6))
        ci_l, ci_h = max(0.0, r_hat - tc * se_r), r_hat + tc * se_r
        vDD_w = float(max(0.25 * (Om[0, 0] + Om[1, 1] - 2.0 * Om[0, 1]), 1e-12))
        evals.append({"w": wc, "r_hat": r_hat, "ci_lo": ci_l, "ci_hi": ci_h, "rho": rho_o, "unex": unex_o, "n_fit": n_fit_w, "Au": Au, "Bu": Bu, "mAu": mAu, "mBu": mBu, "wAA": wAA * vAs_b, "wBB": wBB * vBs_b, "A_f": A_f, "D_f": D_f, "dyp": dyp, "dxp": dxp, "vDD": vDD_w})

    ev_b = min(evals, key=lambda e: abs(e["w"] - w_hat))
    cnt["final_fitted"] = int(ev_b["n_fit"])
    assert cnt["final_fitted"] <= n_ret <= n_elig <= n_orig
    ci_lo = min(e["ci_lo"] for e in evals)
    ci_hi = max(e["ci_hi"] for e in evals)
    min_rho = min(e["rho"] for e in evals)
    nr = compute_nonrigid_original_median_bounds(np.full(cnt["final_fitted"], ev_b["r_hat"], dtype=np.float64), n_orig)
    s_lo, s_hi = ci_lo - ev_b["r_hat"], ci_hi - ev_b["r_hat"]
    nr_lo = max(0.0, float(nr["m_orig_min_um"]) + s_lo) if nr["strict_majority_holds"] else None
    nr_hi = (float(nr["m_orig_max_um"]) + s_hi) if (nr["strict_majority_holds"] and not nr["upper_bound_is_infinite"]) else None

    # Static common-layer odd-mode warp consistency check (zero width cutoff!)
    cfg9 = FROZEN_ROUND10_9_CONFIG
    a_sh_o, ok_sh_o = keys_bicubic_sample_2d(
        np.where(full_12, ev_b["A_f"], 0.0), full_12,
        ry_ret.astype(np.float64) - ev_b["dyp"], rx_ret.astype(np.float64) - ev_b["dxp"],
    )
    static_m1 = {"checked": False, "consistent": True, "odd_corr": None, "unexpl_frac": 0.0}
    if int(np.count_nonzero(ok_sh_o)) >= 32:
        d_obs = ev_b["D_f"][ry_ret[ok_sh_o], rx_ret[ok_sh_o]]
        d_prd = 0.5 * (a_sh_o[ok_sh_o] - ev_b["A_f"][ry_ret[ok_sh_o], rx_ret[ok_sh_o]])
        v_obs = float(np.var(d_obs))
        v_n_d = float(ev_b["vDD"])
        odd_z_est = (v_obs / v_n_d - 1.0) / math.sqrt(2.0 / max(float(P_eff), 5.0))
        if odd_z_est >= 2.2:
            oc, pc = d_obs - float(np.mean(d_obs)), d_prd - float(np.mean(d_prd))
            p_std = float(np.std(pc))
            odd_corr = 0.0 if p_std < math.sqrt(0.15 * v_n_d) else float(np.mean(oc * pc)) / max(float(np.std(oc)) * p_std, 1e-12)
            unex_odd = max(0.0, float(np.var(d_obs - d_prd)) - v_n_d) / max(v_obs - v_n_d, 1e-12)
            static_m1 = {
                "checked": True,
                "consistent": bool(not (odd_corr < float(cfg9["static_common_min_odd_corr"]) or unex_odd > float(cfg9["static_common_max_unexpl_frac"]))),
                "odd_z_est": round(odd_z_est, 4),
                "odd_corr": round(odd_corr, 4),
                "unexpl_frac": round(unex_odd, 4),
            }

    ax_aud = _slab_structure_and_modes_check(
        ev_b["Au"], ev_b["Bu"], ev_b["mAu"] & ev_b["mBu"], ret_mask, dy_um, dx_um, py_um, px_um,
        float(c["max_shift_um"]), ev_b["r_hat"], ci_lo, ci_hi, ev_b["wAA"], ev_b["wBB"],
    )
    if not static_m1["consistent"]:
        verdict, rsn = "ABSTAIN", "ABSTAIN_COMMON_LAYER_ODD_RESIDUAL_UNEXPLAINED"
    elif min_rho < float(c["rho_min"]) or ev_b["unex"] > float(c["max_unexpl_frac"]):
        verdict, rsn = "ABSTAIN", "ABSTAIN_NO_CORRESPONDENCE_OR_SHARED_SIGNAL_ONLY"
    elif not ax_aud["identifiable"]:
        verdict, rsn = "ABSTAIN", "ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE"
    elif nr_lo is not None and nr_lo > SYNTH_TRUTH_TOL_UM:
        verdict, rsn = "CONTRADICT", "CONTRADICT_DISPLACED_CORRESPONDENCE_GT_25UM"
    elif nr_hi is not None and nr_hi <= SYNTH_TRUTH_TOL_UM:
        verdict, rsn = "SUPPORT", "SUPPORTED_CORRESPONDENCE_WITHIN_25UM"
    else:
        verdict, rsn = "ABSTAIN", "ABSTAIN_INTERVAL_OR_NONRIGID_STRADDLES_25UM"
    return _attach_universal_exit_contract(
        {
            "arm_available": True, "verdict": verdict, "reason": rsn, "counts": cnt,
            "n_original_eligible": n_elig, "n_final_fitted": cnt["final_fitted"],
            "error_estimate_um": round(ev_b["r_hat"], 4),
            "error_ci_low_um": round(ci_lo, 4), "error_ci_high_um": round(ci_hi, 4),
            "nonrigid_orig_ci_low_um": None if nr_lo is None else round(nr_lo, 4),
            "nonrigid_orig_ci_high_um": None if nr_hi is None else round(nr_hi, 4),
            "static_common_audit": static_m1,
            "axis_and_mode_audit": ax_aud, "optimizer_top2": sols[:2], "lr_c0_gain": round(lr_c0_gain, 4),
        },
        method_name="cosci_m1_repaired_shadow",
        common_texture_only_flag=False, pure_even_no_diff=False,
        n_stations_total=12, n_outer_stations=10, admissible_width_set=ws_eval,
        identifiability_assumption="12_plane_monotone_tilted_logistic_slab_with_external_wmax",
        fit_executed=True,
    )


def run_cosci_m2_challenger_shadow(obs: Mapping[str, Any], cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Repaired model-free 12-plane challenger (`cosci_m2_challenger_shadow`, disjoint from Weaver `exp108_m2_cond_null`!).

    Fixes all Section 4 `V` Rows 4–6 issues: strict ID subset inclusion, finite-support 4x4 Keys
    bicubic interpolation, guard-banded zero-overlap 4-fold lateral CV, closed identity branch,
    two-axis/competing-mode abstention, and nonrigid original-median bounds.
    """
    ver_mod, _, frozen_cfg_raw = load_coscientist_10_8_modules_readonly()
    c = dict(frozen_cfg_raw["M2_WithheldCrossPred"]) if cfg is None else dict(cfg)
    ext = extract_slab_cube_repaired(obs, max_shift_um=float(c["max_shift_um"]))
    cnt = dict(ext["counts"])
    n_orig, n_elig, n_ret = cnt["original"], cnt["eligible"], cnt["retained"]

    def _ab(rsn: str, *, common_only: Optional[bool] = None, fit_exec: bool = False, extra: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        rec = {
            "arm_available": True, "verdict": "ABSTAIN", "reason": rsn,
            "counts": {**cnt, "final_fitted": cnt["final_fitted"] if fit_exec else 0},
            "n_original_eligible": n_elig, "n_final_fitted": cnt["final_fitted"] if fit_exec else 0,
            "error_estimate_um": None, "error_ci_low_um": None, "error_ci_high_um": None,
        }
        if extra:
            rec.update(extra)
        return _attach_universal_exit_contract(
            rec, method_name="cosci_m2_challenger_shadow",
            common_texture_only_flag=common_only, pure_even_no_diff=common_only,
            n_stations_total=12, n_outer_stations=10, admissible_width_set=[],
            identifiability_assumption="withheld_depth_disjoint_P1_P2_guard_banded_cv_slab",
            fit_executed=fit_exec,
        )

    if not strict_majority_ok(n_ret, n_orig) or n_ret < 40:
        return _ab("ABSTAIN_INSUFFICIENT_STRICT_MAJORITY_LANDMARKS", fit_exec=False)

    cube, full_12, ret_mask = ext["cube"], ext["full_12"], ext["retained_mask"]
    dy_um, dx_um = ext["dy_um"], ext["dx_um"]
    py_um, px_um = ext["proposal_um"]
    ry_ret, rx_ret = np.nonzero(ret_mask)
    yc, xc = float(ry_ret.mean()), float(rx_ret.mean())
    P1_IDX, P2_IDX, Z_AX = ver_mod.P1_IDX, ver_mod.P2_IDX, ver_mod.Z_AX
    nm = ver_mod.estimate_noise_model(cube[:, ret_mask], ret_mask)
    Sz, P_eff, r1_lat = nm["Sz"], nm["P_eff"], float(nm["r_lat_1"])
    mp_edge = (1.0 + math.sqrt(12.0 / max(P_eff, 5.0))) ** 2
    if nm["w_eigs"][0] < max(float(c["sig_eig_factor"]) * mp_edge, 2.2):
        return _ab("ABSTAIN_NO_COHERENT_SIGNAL_NOISE_ONLY", fit_exec=False)

    w_m1 = np.zeros(12); w_m1[P1_IDX] = 1.0 / 6.0
    w_m2 = np.zeros(12); w_m2[P2_IDX] = 1.0 / 6.0
    var_m1_n, var_m2_n = float(w_m1 @ Sz @ w_m1), float(w_m2 @ Sz @ w_m2)
    u_odd1 = Z_AX[P1_IDX] / np.linalg.norm(Z_AX[P1_IDX])
    u_odd2 = Z_AX[P2_IDX] / np.linalg.norm(Z_AX[P2_IDX])
    w_d1 = np.zeros(12); w_d1[P1_IDX] = u_odd1
    w_d2 = np.zeros(12); w_d2[P2_IDX] = u_odd2
    var_d1_n, var_d2_n, cov_d1d2_n = float(w_d1 @ Sz @ w_d1), float(w_d2 @ Sz @ w_d2), float(w_d1 @ Sz @ w_d2)
    r2_noise_const = float(np.mean(((Sz[P2_IDX, :] @ w_m1) ** 2) / (np.diag(Sz)[P2_IDX] * var_m1_n)))

    # 4-fold lateral CV checking monotone rank-2 structure
    quad = (ry_ret >= yc).astype(int) * 2 + (rx_ret >= xc).astype(int)
    Y_disk = cube[:, ret_mask]
    sse_n = sse_c = sse_m = sse_f = 0.0
    for q in range(4):
        te = quad == q
        tr = ~te
        if int(np.count_nonzero(te)) < 5 or int(np.count_nonzero(tr)) < 15:
            continue
        for si, di, uo in [(P1_IDX, P2_IDX, u_odd1), (P2_IDX, P1_IDX, u_odd2)]:
            Xtr, Ytr = Y_disk[si][:, tr], Y_disk[di][:, tr]
            Xte, Yte = Y_disk[si][:, te], Y_disk[di][:, te]
            Xtr_c = Xtr - Xtr.mean(axis=1, keepdims=True); Ytr_c = Ytr - Ytr.mean(axis=1, keepdims=True)
            Xte_c = Xte - Xtr.mean(axis=1, keepdims=True); Yte_c = Yte - Ytr.mean(axis=1, keepdims=True)
            sse_n += float(np.sum(Yte_c ** 2))
            mtr, mte = Xtr_c.mean(axis=0), Xte_c.mean(axis=0)
            bc = (Ytr_c @ mtr) / max(float(mtr @ mtr), 1e-12)
            sse_c += float(np.sum((Yte_c - bc[:, None] * mte[None, :]) ** 2))
            dtr, dte = uo @ Xtr_c, uo @ Xte_c
            B2 = linalg.lstsq(np.vstack([mtr, dtr]).T, Ytr_c.T)[0]
            bi, bd = ver_mod.pava_inc(B2[1, :]), -ver_mod.pava_inc(-B2[1, :])
            bm = bi if np.sum((Ytr_c - (B2[0, :, None] * mtr + bi[:, None] * dtr)) ** 2) <= np.sum((Ytr_c - (B2[0, :, None] * mtr + bd[:, None] * dtr)) ** 2) else bd
            sse_m += float(np.sum((Yte_c - (B2[0, :, None] * mte + bm[:, None] * dte)) ** 2))
            Bf = linalg.lstsq(Xtr_c.T, Ytr_c.T)[0]
            sse_f += float(np.sum((Yte_c - Bf.T @ Xte_c) ** 2))
    r2_c, r2_m, r2_f = 1.0 - sse_c / max(sse_n, 1e-12), 1.0 - sse_m / max(sse_n, 1e-12), 1.0 - sse_f / max(sse_n, 1e-12)
    if (r2_m - r2_noise_const) < float(c["min_r2_excess"]):
        return _ab("ABSTAIN_NO_COHERENT_SIGNAL_NOISE_ONLY", fit_exec=False)
    if (r2_f - r2_m) > float(c["max_delta_r2_nonmono"]):
        return _ab("ABSTAIN_NONMONOTONE_OR_THIRD_LAYER_VIOLATION", common_only=False, fit_exec=False)

    D1 = np.tensordot(u_odd1, cube[P1_IDX], axes=(0, 0))
    D2 = np.tensordot(u_odd2, cube[P2_IDX], axes=(0, 0))
    M1 = np.mean(cube[P1_IDX], axis=0)
    M2 = np.mean(cube[P2_IDX], axis=0)
    d1v, d2v = D1[ret_mask] - float(np.mean(D1[ret_mask])), D2[ret_mask] - float(np.mean(D2[ret_mask]))
    cov_sig = float(np.mean(d1v * d2v)) - cov_d1d2_n
    z_odd = cov_sig / max(math.sqrt((var_d1_n * var_d2_n + cov_d1d2_n ** 2) / max(P_eff, 5.0)), 1e-12)
    if z_odd <= float(c["z_odd_id_max"]) and (r2_f - r2_c) <= float(c["max_id_r2_gain"]):
        # CLOSED identity branch (Ada's First Change)!
        return _ab("ABSTAIN_COMMON_TEXTURE_ONLY_SHIFT_UNIDENTIFIABLE", common_only=True, fit_exec=False, extra={"z_odd_cross": round(z_odd, 4)})

    # Antisymmetric phase cross-prediction using STRICT 4x4 Keys bicubic!
    M1c, M2c = np.where(full_12, M1, 0.0), np.where(full_12, M2, 0.0)
    D1c, D2c = np.where(full_12, D1, 0.0), np.where(full_12, D2, 0.0)

    def _eiv(iye: np.ndarray, ixe: np.ndarray, dyp: float, dxp: float, ret_arr: bool = False):
        hy, hx = 0.5 * dyp, 0.5 * dxp
        m1m, k1 = keys_bicubic_sample_2d(M1c, full_12, iye - hy, ixe - hx)
        m1p, k2 = keys_bicubic_sample_2d(M1c, full_12, iye + hy, ixe + hx)
        kp = k1 & k2
        if int(np.count_nonzero(kp)) < 30:
            return (-1.0, int(np.count_nonzero(kp)), None) if ret_arr else (-1.0, int(np.count_nonzero(kp)))
        yk, xk = iye[kp], ixe[kp]
        d2m, _ = keys_bicubic_sample_2d(D2c, full_12, yk - hy, xk - hx)
        d2p, _ = keys_bicubic_sample_2d(D2c, full_12, yk + hy, xk + hx)
        m2m, _ = keys_bicubic_sample_2d(M2c, full_12, yk - hy, xk - hx)
        m2p, _ = keys_bicubic_sample_2d(M2c, full_12, yk + hy, xk + hx)
        d1m, _ = keys_bicubic_sample_2d(D1c, full_12, yk - hy, xk - hx)
        d1p, _ = keys_bicubic_sample_2d(D1c, full_12, yk + hy, xk + hx)
        dM1, S2 = 0.5 * (m1m[kp] - m1p[kp]), 0.5 * (d2m + d2p)
        dM2, S1 = 0.5 * (m2m - m2p), 0.5 * (d1m + d1p)
        dM1 -= dM1.mean(); S2 -= S2.mean(); dM2 -= dM2.mean(); S1 -= S1.mean()
        rn = (r1_lat ** math.hypot(dyp, dxp)) if math.hypot(dyp, dxp) > 1e-6 else 1.0
        vn1, vs2 = 0.5 * var_m1_n * max(1.0 - rn, 0.0), 0.5 * var_d2_n * (1.0 + rn)
        vn2, vs1 = 0.5 * var_m2_n * max(1.0 - rn, 0.0), 0.5 * var_d1_n * (1.0 + rn)
        r12 = float(np.mean(dM1 * S2)) / math.sqrt(max(float(np.mean(dM1 ** 2)) - vn1, 1e-5) * max(float(np.mean(S2 ** 2)) - vs2, 1e-5))
        r21 = float(np.mean(dM2 * S1)) / math.sqrt(max(float(np.mean(dM2 ** 2)) - vn2, 1e-5) * max(float(np.mean(S1 ** 2)) - vs1, 1e-5))
        rv = 0.5 * (r12 + r21)
        return (rv, int(np.count_nonzero(kp)), (dM1, S2, dM2, S1, kp, vn1, vs2, vn2, vs1)) if ret_arr else (rv, int(np.count_nonzero(kp)))

    h, w_sz = full_12.shape
    ymin, ymax = int(ry_ret.min()), int(ry_ret.max()) + 1
    xmin, xmax = int(rx_ret.min()), int(rx_ret.max()) + 1
    m_sub = ret_mask[ymin:ymax, xmin:xmax]
    mhy, mhx = int(math.ceil(0.5 * float(c["max_shift_um"]) / dy_um)), int(math.ceil(0.5 * float(c["max_shift_um"]) / dx_um))
    br, bl = -1.0, (2.0, 0.0)
    mode_lags = []
    for hy in range(-mhy, mhy + 1):
        if ymin - abs(hy) < 0 or ymax + abs(hy) > h:
            continue
        for hx in range(-mhx, mhx + 1):
            if (hy == 0 and hx == 0) or (2 * hy * dy_um) ** 2 + (2 * hx * dx_um) ** 2 > (float(c["max_shift_um"]) + 6.0) ** 2 or xmin - abs(hx) < 0 or xmax + abs(hx) > w_sz:
                continue
            mm = full_12[ymin - hy : ymax - hy, xmin - hx : xmax - hx] & full_12[ymin + hy : ymax + hy, xmin + hx : xmax + hx] & m_sub
            if int(np.count_nonzero(mm)) < 30:
                continue
            dM1 = 0.5 * (M1c[ymin - hy : ymax - hy, xmin - hx : xmax - hx][mm] - M1c[ymin + hy : ymax + hy, xmin + hx : xmax + hx][mm])
            S2 = 0.5 * (D2c[ymin - hy : ymax - hy, xmin - hx : xmax - hx][mm] + D2c[ymin + hy : ymax + hy, xmin + hx : xmax + hx][mm])
            dM1 -= dM1.mean(); S2 -= S2.mean()
            rv = float(np.mean(dM1 * S2)) / max(float(np.std(dM1)) * float(np.std(S2)), 1e-9)
            mode_lags.append((rv, float(2 * hy), float(2 * hx)))
            if rv > br:
                br, bl = rv, (float(2 * hy), float(2 * hx))

    rm = optimize.minimize(lambda v: -_eiv(ry_ret, rx_ret, float(v[0]), float(v[1]))[0], x0=[bl[0], bl[1]], method="Nelder-Mead", options={"xatol": 0.02, "fatol": 1e-4, "maxiter": 60})
    dyp, dxp = float(rm.x[0]), float(rm.x[1])
    _, n_fit, arrs = _eiv(ry_ret, rx_ret, dyp, dxp, ret_arr=True)
    if arrs is None or (not strict_majority_ok(n_fit, n_orig)):
        return _ab("ABSTAIN_INSUFFICIENT_FINAL_STRICT_MAJORITY", common_only=False, fit_exec=False)
    cnt["final_fitted"] = int(n_fit)
    assert cnt["final_fitted"] <= n_ret <= n_elig <= n_orig
    dM1_a, S2_a, dM2_a, S1_a, kp_o, vn1, vs2, vn2, vs1 = arrs

    # Guard-banded ZERO-OVERLAP 4-fold lateral CV (`guard_px` prevents ANY shared raw tap!)
    guard_px = max(2, int(math.ceil(0.5 * math.hypot(dyp, dxp))) + 3)
    ry_b, rx_b = ry_ret[kp_o], rx_ret[kp_o]
    qb = (ry_b >= yc).astype(int) * 2 + (rx_b >= xc).astype(int)
    oos_sh = oos_s = 0.0
    oos_rs = []
    for q in range(4):
        te_2d = np.zeros_like(ret_mask)
        te_2d[ry_b[qb == q], rx_b[qb == q]] = True
        excl_zone = ndi.binary_dilation(te_2d, structure=np.ones((2 * guard_px + 1, 2 * guard_px + 1), dtype=bool))
        tr_m = ~excl_zone[ry_b, rx_b]
        te_m = qb == q
        if int(np.count_nonzero(te_m)) < 12 or int(np.count_nonzero(tr_m)) < 24:
            continue
        _, _, ta = _eiv(ry_b[tr_m], rx_b[tr_m], dyp, dxp, ret_arr=True)
        rt, _, ea = _eiv(ry_b[te_m], rx_b[te_m], dyp, dxp, ret_arr=True)
        if ta is None or ea is None:
            continue
        oos_rs.append(rt)
        yt, xt = ry_b[tr_m][ta[4]], rx_b[tr_m][ta[4]]
        ye, xe = ry_b[te_m][ea[4]], rx_b[te_m][ea[4]]
        for m0t, dmt, st, m0e, dme, ste in [
            (M1[yt, xt] - M1[yt, xt].mean(), ta[0], ta[1], M1[ye, xe] - M1[ye, xe].mean(), ea[0], ea[1]),
            (M2[yt, xt] - M2[yt, xt].mean(), ta[2], ta[3], M2[ye, xe] - M2[ye, xe].mean(), ea[2], ea[3]),
        ]:
            b0 = float(m0t @ st) / max(float(m0t @ m0t), 1e-12)
            oos_sh += float(np.sum((ste - b0 * m0e) ** 2))
            cf = linalg.lstsq(np.column_stack([m0t, dmt]), st)[0]
            if cf[1] < 0:
                cf = np.array([b0, 0.0])
            oos_s += float(np.sum((ste - np.column_stack([m0e, dme]) @ cf) ** 2))
    oos_gain = 0.0 if oos_sh <= 1e-12 else (1.0 - oos_s / max(oos_sh, 1e-12))
    mean_oos_r = float(np.mean(oos_rs)) if oos_rs else -1.0

    ey, ex = dyp * dy_um - py_um, dxp * dx_um - px_um
    r_hat = math.hypot(ey, ex)
    se_r = float(c["se_scale"]) * max(0.85, 0.04 * max(r_hat, 1.0))
    ci_lo, ci_hi = max(0.0, r_hat - 1.96 * se_r), r_hat + 1.96 * se_r
    # Two-axis rank check on M1 & competing mode check!
    ax_aud = _slab_structure_and_modes_check(
        M1, M2, full_12, ret_mask, dy_um, dx_um, py_um, px_um,
        float(c["max_shift_um"]), r_hat, ci_lo, ci_hi, var_m1_n, var_m2_n,
    )
    nr = compute_nonrigid_original_median_bounds(np.full(cnt["final_fitted"], r_hat, dtype=np.float64), n_orig)
    nr_lo = max(0.0, float(nr["m_orig_min_um"]) + (ci_lo - r_hat)) if nr["strict_majority_holds"] else None
    nr_hi = (float(nr["m_orig_max_um"]) + (ci_hi - r_hat)) if (nr["strict_majority_holds"] and not nr["upper_bound_is_infinite"]) else None

    if oos_gain < float(c["min_oos_gain"]) or mean_oos_r < float(c["min_oos_r"]):
        verdict, rsn = "ABSTAIN", "ABSTAIN_FAILED_OOS_VS_SHARED_SIGNAL"
    elif not ax_aud["identifiable"]:
        verdict, rsn = "ABSTAIN", "ABSTAIN_WEAK_AXIS_OR_COMPETING_MODES_UNIDENTIFIABLE"
    elif nr_lo is not None and nr_lo > SYNTH_TRUTH_TOL_UM:
        verdict, rsn = "CONTRADICT", "CONTRADICT_OOS_DISPLACED_GT_25UM"
    elif nr_hi is not None and nr_hi <= SYNTH_TRUTH_TOL_UM:
        verdict, rsn = "SUPPORT", "SUPPORTED_OOS_DISPLACED_WITHIN_25UM"
    else:
        verdict, rsn = "ABSTAIN", "ABSTAIN_INTERVAL_OR_NONRIGID_STRADDLES_25UM"
    return _attach_universal_exit_contract(
        {
            "arm_available": True, "verdict": verdict, "reason": rsn, "counts": cnt,
            "n_original_eligible": n_elig, "n_final_fitted": cnt["final_fitted"],
            "error_estimate_um": round(r_hat, 4), "error_ci_low_um": round(ci_lo, 4), "error_ci_high_um": round(ci_hi, 4),
            "oos_gain": round(oos_gain, 4), "mean_oos_r": round(mean_oos_r, 4),
            "guard_band_px": int(guard_px), "n_oos_folds_valid": len(oos_rs),
            "axis_and_mode_audit": ax_aud,
        },
        method_name="cosci_m2_challenger_shadow",
        common_texture_only_flag=False, pure_even_no_diff=False,
        n_stations_total=12, n_outer_stations=10, admissible_width_set=[],
        identifiability_assumption="withheld_depth_disjoint_P1_P2_guard_banded_cv_slab",
        fit_executed=True,
    )


def audit_calibration_parent14_saddle() -> dict[str, Any]:
    """Reproduce & diagnose Calibration Parent 14 (`[20260101, 1, 14]`, `shift0`) `fwd`/`rev` saddle!"""
    ver_mod, run_mod, cfg_raw = load_coscientist_10_8_modules_readonly()
    cfg = cfg_raw["M1_ProfileForward"]
    _, suite = run_mod.build_parent_suite(20260101, 1, 14)
    orig = next(x[-1] for x in suite if x[0] == "shift0")
    out: dict[str, Any] = {}
    for lbl, ob in (("fwd", orig), ("rev", ver_mod.reverse_obs(orig))):
        ext = ver_mod.extract_disk_cube(ob, max_shift_um=float(cfg["max_shift_um"]))
        cube, ret_mask, sub_ay, sub_ax = ext["cube"], ext["retained_mask"], ext["sub_ay"], ext["sub_ax"]
        nm = ver_mod.estimate_noise_model(cube[:, ret_mask], ret_mask)
        Sz_inv, P, P_eff = nm["Sz_inv"], nm["P"], nm["P_eff"]
        _, D_c0, rss_c0, _, (_, vDD_c0, _) = ver_mod.gls_unmix_tilted(cube, ret_mask, sub_ay, sub_ax, Sz_inv, 1.0, 0.0, 0.0, 0.0)
        odd_z_c0 = (float(np.var(D_c0[ret_mask])) / max(vDD_c0, 1e-12) - 1.0) / math.sqrt(2.0 / max(P_eff, 5.0))
        grid = [(wc, zc, float(ver_mod.gls_unmix_tilted(cube, ret_mask, sub_ay, sub_ax, Sz_inv, wc, zc, 0.0, 0.0, return_maps=False))) for wc in (0.25, 0.5, 0.9, 1.5, 2.5, 4.5) for zc in (-1.5, 0.0, 1.5)]
        grid.sort(key=lambda x: x[2])
        bounds = [(math.log(float(cfg["w_min"])), math.log(float(cfg["w_max"]))), (-2.8, 2.8), (-2.5, 2.5), (-2.5, 2.5)]
        rs = optimize.minimize(
            lambda u: float(ver_mod.gls_unmix_tilted(cube, ret_mask, sub_ay, sub_ax, Sz_inv, math.exp(float(u[0])), float(u[1]), float(u[2]), float(u[3]), return_maps=False)),
            x0=[math.log(grid[0][0]), grid[0][1], 0.0, 0.0], method="L-BFGS-B", bounds=bounds, options={"maxiter": 35, "ftol": 1e-5},
        )
        raw_res = ver_mod.run_method1_profile_forward(ob, cfg)
        out[lbl] = {
            "raw_decision": raw_res["decision"],
            "raw_reason": raw_res["reason"],
            "raw_reported_final_fitted_bug": int(raw_res["counts"]["final_fitted"]),
            "odd_z_c0": round(odd_z_c0, 6),
            "top2_grid_inits": [[g[0], g[1], round(g[2], 6)] for g in grid[:2]],
            "lbfgsb_status": int(rs.status),
            "lbfgsb_nit": int(rs.nit),
            "lbfgsb_x_w_z0_ty_tx": [round(math.exp(float(rs.x[0])), 6), round(float(rs.x[1]), 6), round(float(rs.x[2]), 6), round(float(rs.x[3]), 6)],
            "lr_margin_vs_6p0": round((P_eff / P) * (rss_c0 - float(rs.fun)), 6),
        }
    return {
        "parent": "[20260101, 1, 14]",
        "regime": "shift0",
        "diagnosis": (
            "Both fwd and rev hit the exact symmetric boundary optimum (w=0.2, z0=+/-2.8, ty=+/-2.5) "
            "with lr_margin_vs_6.0 = 19.07 despite odd_z_c0 = 0.247 (pure zero-odd identity!). "
            "Whole-volume additive constants cancel in Yc = Y - mean(Y) inside estimate_noise_model, "
            "explaining why +/-1e-6 offsets never restore the NumPy 2.3.5 return (which had flipped across "
            "the flat boundary saddle). Also exposes V-line-196 reporting final_fitted=384 on an unrun early exit."
        ),
        "directions": out,
    }


# =============================================================================
# 5. REAL-CT 12-PLANE AVAILABILITY WATERFALL & PHYSICAL ASSUMPTIONS AUDIT
# =============================================================================


def measure_realct_12plane_availability_pass(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Section 5.1: Measure REAL survival across the proposed 12 physical planes (monotonic stop!)."""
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
    nu0, geom0_ok, _, _ = compute_common_normal_dual_endpoint_nu(
        surface_src_d0.positions_um, surface_dst_d0.positions_um,
        n_out_s, n_out_d, ctx_src, ctx_dst,
        surface_src_d0.uv_coords_um, surface_dst_d0, proposal, orig_elig & direct_src, pitch,
    )
    n_geom = int(np.count_nonzero(geom0_ok))
    # 6 outward depth levels per side -> 12 planes total (`d_out = 0.0, 1.075, 2.075, 3.075, 4.075, 5.075 vx`
    # corresponding to central +/-0.425 out to +/-5.50 vx!)
    step_offsets = (0.0, 1.075, 2.075, 3.075, 4.075, 5.075)
    vc_b0 = surface_dst_d0.footprint.voxels_for_mask(fmask_d)
    vc_a0 = surface_src_d0.footprint.voxels_for_mask(fmask_s)
    alive_s = orig_elig & direct_src & geom0_ok
    alive_d = ctx_dst.copy()
    prev_ys = None
    prev_yd = None

    nuis = _estimate_defensible_3d_nuisances_v108(
        vol_sampler, surface_src_d0, surface_dst_d0, ctx_src, ctx_dst,
        n_hat_out_src_xyz=n_out_s, n_hat_out_dst_xyz=n_out_d,
    )
    bg_std = float(nuis["bg_std"]) if nuis.get("valid", False) else 0.0

    planes_out: list[dict[str, Any]] = []
    for k, d_vx in enumerate(step_offsets):
        ps = surface_src_d0.positions_um + (d_vx * pitch) * n_out_s
        pd = surface_dst_d0.positions_um + (d_vx * pitch) * n_out_d
        ys, oks, idss, wtss = sample_fn("A", ps, alive_s)
        yd, okd, idsd, wtsd = sample_fn("B", pd, alive_d)

        drop_miss_s = int(np.count_nonzero(alive_s & (~oks)))
        cur_s = alive_s & oks
        cur_d = alive_d & okd

        # Cross-sheet voxel collision (never bridge!)
        drop_coll_s = 0
        if d_vx > 0.0:
            fp_s = cv.TrilinearFootprint(voxel_ids=idss, weights=wtss, volume_shape=vol_shape)
            fp_d = cv.TrilinearFootprint(voxel_ids=idsd, weights=wtsd, volume_shape=vol_shape)
            sh = np.intersect1d(fp_s.voxels_for_mask(cur_s), fp_d.voxels_for_mask(cur_d), assume_unique=True)
            coll_s = np.any(np.isin(idss, sh) & (idss >= 0) & (wtss > 1e-12), axis=-1) if sh.size > 0 else np.zeros_like(cur_s)
            coll_s |= np.any(np.isin(idss, vc_b0) & (idss >= 0) & (wtss > 1e-12), axis=-1) if vc_b0.size > 0 else False
            drop_coll_s = int(np.count_nonzero(cur_s & coll_s))
            cur_s &= ~coll_s
            if sh.size > 0:
                cur_d &= ~np.any(np.isin(idsd, sh) & (idsd >= 0) & (wtsd > 1e-12), axis=-1)
            if vc_a0.size > 0:
                cur_d &= ~np.any(np.isin(idsd, vc_a0) & (idsd >= 0) & (wtsd > 1e-12), axis=-1)

        # Ray discontinuity (air trough / tissue_tau / step drop — monotonic stop!)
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

        # Joint proposal projection & DoG erosion survival
        _, ok_b_on_a, _, _ = _bilinear_sample_station_on_a(yd, cur_d, idsd, wtsd, surface_src_d0.uv_coords_um, surface_dst_d0, proposal, cur_s)
        drop_clip_b = int(np.count_nonzero(cur_s & (~ok_b_on_a)))
        joint_k = cur_s & ok_b_on_a
        _, dog_ok_a = compute_mask_normalized_dog_2d(np.where(joint_k, ys, 0.0), joint_k, pitch)
        n_dog = int(np.count_nonzero(joint_k & dog_ok_a))
        alive_s = joint_k
        alive_d = cur_d
        prev_ys, prev_yd = ys, yd
        planes_out.append({
            "station_idx": k,
            "outward_step_vx": d_vx,
            "n_src_alive": int(np.count_nonzero(cur_s)),
            "n_dst_alive": int(np.count_nonzero(cur_d)),
            "n_joint_alive": int(np.count_nonzero(joint_k)),
            "n_joint_after_dog": n_dog,
            "strict_majority_alive": strict_majority_ok(int(np.count_nonzero(joint_k)), n_orig),
            "attrition_missing_cache_or_stencil": drop_miss_s,
            "attrition_cross_sheet_collision": drop_coll_s,
            "attrition_ray_discontinuity": drop_disc_s,
            "attrition_dst_oob_or_clip": drop_clip_b,
            "attrition_dog_erosion": int(np.count_nonzero(joint_k)) - n_dog,
        })

    max_k_maj = max((p["station_idx"] for p in planes_out if p["strict_majority_alive"]), default=-1)
    return {
        "n_target_raw": int(frozen_lm["n_target_raw"]),
        "n_original_eligible": n_orig,
        "n_direct_sign_kept": n_dir,
        "n_common_normal_geom_ok": n_geom,
        "n_many_to_one_sign_conflicts_dst": int(signs["n_many_to_one_conflicts_dst"]),
        "n_attrition_sign_missing": n_orig - n_dir,
        "n_attrition_bad_geom": n_dir - n_geom,
        "max_station_idx_strict_majority": int(max_k_maj),
        "n_planes_per_side_strict_majority": int(max_k_maj + 1) if max_k_maj >= 0 else 0,
        "full_12plane_strict_majority_feasible": bool(max_k_maj == 5),
        "planes": planes_out,
    }


def _boot_median_ci(vals: Sequence[float], seed: int = 10694) -> Optional[list[float]]:
    if len(vals) < 3:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([EXPERIMENT_NAMESPACE_ROOT_10_9, EXP_NS_10_9_REALCT_AUDIT, seed]))
    draws = rng.choice(arr, size=(500, arr.size), replace=True)
    meds = np.median(draws, axis=1)
    return [round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)]


def measure_realct_physical_assumptions_band(
    ct_or_exact_dir: Any,
    obs_vol: Any,
    voxel_um: float,
    tissue_tau: float,
    band_id: str,
) -> dict[str, Any]:
    """Section 5.2: Measure isolated-edge ESF width (`z, y, x, oblique_zx`), 3D air-cavity noise
    covariance, and scanner-fixed depth-common variance fraction with bootstrap 95% CIs!

    Accepts either `exact_dir: Path` (reads up to 12 evenly spaced `v_{idx:03d}_geom.npz["raw_u8"]`
    subvolumes with low RAM) OR a dense `np.ndarray` (+ `obs_vol`) for synthetic unit tests.
    """
    subvols: list[Tuple[np.ndarray, np.ndarray]] = []
    if isinstance(ct_or_exact_dir, (Path, str)):
        ed = Path(ct_or_exact_dir)
        p1 = json.loads((ed / "_pass1_complete.json").read_text(encoding="utf-8"))
        n_sh = len(p1["valid_origins"])
        pick = sorted({int(round(i)) for i in np.linspace(0, max(n_sh - 1, 0), min(12, n_sh))})
        for idx_v in pick:
            with np.load(ed / f"v_{idx_v:03d}_geom.npz", allow_pickle=False) as gz:
                raw_u8 = np.asarray(gz["raw_u8"], dtype=np.uint8)
                subvols.append((raw_u8, raw_u8 > 0))
        source_mode = f"shard_npz_direct_subsampled_{len(pick)}_of_{n_sh}"
    else:
        ct_arr = np.asarray(ct_or_exact_dir, dtype=np.float32)
        ob_arr = np.asarray(obs_vol, dtype=np.uint8) > 0 if obs_vol is not None else np.ones(ct_arr.shape, dtype=bool)
        subvols.append((ct_arr, ob_arr))
        source_mode = "dense_array"

    vars_b: list[float] = []
    rz: dict[int, list[float]] = {lag: [] for lag in range(1, 6)}
    rxy: dict[int, list[float]] = {lag: [] for lag in range(1, 6)}
    dc_fracs: list[float] = []
    esf_widths: dict[str, list[float]] = {"z": [], "y": [], "x": [], "oblique_zx": []}
    zs = np.linspace(-6.0, 6.0, 13)

    for ct_sv, ob_sv in subvols:
        nz, ny, nx = ct_sv.shape
        # 1. Interior air-cavity 16^3 background blocks (`98th pct < tissue_tau`)
        found_blk = 0
        for z0 in range(0, nz - 16 + 1, 16):
            for y0 in range(0, ny - 16 + 1, 16):
                for x0 in range(0, nx - 16 + 1, 16):
                    if not np.all(ob_sv[z0 : z0 + 16, y0 : y0 + 16, x0 : x0 + 16]):
                        continue
                    blk = ct_sv[z0 : z0 + 16, y0 : y0 + 16, x0 : x0 + 16].astype(np.float64)
                    if float(np.percentile(blk, 98)) < float(tissue_tau):
                        bc = blk - float(np.mean(blk))
                        v0 = float(np.mean(bc * bc))
                        if v0 <= 1e-12:
                            continue
                        vars_b.append(v0)
                        for lag in range(1, 6):
                            rz[lag].append(float(np.mean(bc[:-lag] * bc[lag:])) / v0)
                            rx_l = float(np.mean(bc[:, :, :-lag] * bc[:, :, lag:])) / v0
                            ry_l = float(np.mean(bc[:, :-lag, :] * bc[:, lag:, :])) / v0
                            rxy[lag].append(0.5 * (rx_l + ry_l))
                        dc_fracs.append(float(np.var(np.mean(bc, axis=0))) / v0)
                        found_blk += 1
                    if found_blk >= 4 or len(vars_b) >= 48:
                        break
                if found_blk >= 4 or len(vars_b) >= 48:
                    break
            if found_blk >= 4 or len(vars_b) >= 48:
                break

        # 2. Isolated papyrus-air ESF logistic width across z, y, x, and oblique 45-deg (z+x)!
        cur_std = math.sqrt(max(float(np.median(vars_b)), 1.0)) if vars_b else 1.0
        zc = nz // 2
        if zc >= 7 and zc + 7 <= nz:
            for axis_name in ("z", "y", "x", "oblique_zx"):
                if len(esf_widths[axis_name]) >= 40:
                    continue
                for _y in range(ny // 6, (5 * ny) // 6, max(12, ny // 10)):
                    for _x in range(nx // 6, (5 * nx) // 6, max(12, nx // 10)):
                        if _y < 7 or _y + 7 > ny or _x < 7 or _x + 7 > nx:
                            continue
                        if axis_name == "z":
                            prof = ct_sv[zc - 6 : zc + 7, _y, _x].astype(np.float64)
                            m_p = ob_sv[zc - 6 : zc + 7, _y, _x]
                        elif axis_name == "y":
                            prof = ct_sv[zc, _y - 6 : _y + 7, _x].astype(np.float64)
                            m_p = ob_sv[zc, _y - 6 : _y + 7, _x]
                        elif axis_name == "x":
                            prof = ct_sv[zc, _y, _x - 6 : _x + 7].astype(np.float64)
                            m_p = ob_sv[zc, _y, _x - 6 : _x + 7]
                        else:
                            offs = np.arange(-6, 7)
                            prof = ct_sv[zc + offs, _y, _x + offs].astype(np.float64)
                            m_p = ob_sv[zc + offs, _y, _x + offs]
                        if not np.all(m_p) or not np.all(np.isfinite(prof)):
                            continue
                        lo_v, hi_v = float(np.min(prof[:3])), float(np.max(prof[-3:]))
                        if not (lo_v < float(tissue_tau) < hi_v and (hi_v - lo_v) > 2.0 * cur_std):
                            continue
                        def _fit_esf(u: np.ndarray) -> float:
                            w_v, z0_v = math.exp(float(u[0])), float(u[1])
                            pred = lo_v + (hi_v - lo_v) / (1.0 + np.exp(-np.clip((zs - z0_v) / w_v, -30.0, 30.0)))
                            return float(np.mean((prof - pred) ** 2))
                        res = optimize.minimize(_fit_esf, x0=[math.log(0.75), 0.0], method="Nelder-Mead", options={"maxiter": 60})
                        r2 = 1.0 - float(res.fun) / max(float(np.var(prof)), 1e-12)
                        if r2 >= 0.90:
                            scale_step = math.sqrt(2.0) if axis_name == "oblique_zx" else 1.0
                            esf_widths[axis_name].append(float(math.exp(float(res.x[0])) * scale_step))
                        if len(esf_widths[axis_name]) >= 40:
                            break
                    if len(esf_widths[axis_name]) >= 40:
                        break

    bg_stats: dict[str, Any] = {"n_air_blocks_16": len(vars_b), "source_mode": source_mode}
    if vars_b:
        bg_stats.update({
            "bg_var_median": round(float(np.median(vars_b)), 4),
            "bg_var_boot_ci95": _boot_median_ci(vars_b, 1),
            "bg_std_median": round(math.sqrt(max(float(np.median(vars_b)), 0.0)), 4),
            "rho_z_lags_1_5": [round(float(np.median(rz[l])), 4) for l in range(1, 6)],
            "rho_z_lag1_boot_ci95": _boot_median_ci(rz[1], 2),
            "rho_xy_lags_1_5": [round(float(np.median(rxy[l])), 4) for l in range(1, 6)],
            "rho_xy_lag1_boot_ci95": _boot_median_ci(rxy[1], 3),
            "depth_common_var_frac_median": round(float(np.median(dc_fracs)), 4),
            "depth_common_boot_ci95": _boot_median_ci(dc_fracs, 4),
            "depth_common_white_expected": round(1.0 / 16.0, 4),
        })

    esf_summary = {
        ax_n: {
            "n_edges": len(vals),
            "w_logistic_median_vx": round(float(np.median(vals)), 4) if vals else None,
            "w_logistic_boot_ci95": _boot_median_ci(vals, 10 + i),
            "w_logistic_p90_vx": round(float(np.percentile(vals, 90)), 4) if vals else None,
            "sigma_gauss_equiv_median_vx": round(float(np.median(vals) * 1.70), 4) if vals else None,
        }
        for i, (ax_n, vals) in enumerate(esf_widths.items())
    }
    return {
        "band_id": band_id,
        "voxel_um": float(voxel_um),
        "tissue_tau": float(tissue_tau),
        "air_cavity_noise_and_common_mode": bg_stats,
        "isolated_edge_esf": esf_summary,
        "governance_caveat": (
            "An isolated papyrus-air ESF edge spread CANNOT bound multi-sheet tissue mixing, "
            "exclude a static common layer, or certify a logistic width w_max=6 in compressed wraps. "
            "Zero-shift identity route remains CLOSED."
        ),
    }


# =============================================================================
# 6. DEVELOPMENT COMPARISON BATTERY & COUNTERBALANCED PAPER-ONLY 384 DESIGN
# =============================================================================


def run_round10_9_development_comparison(*, n_null: int = FROZEN_N_NULL_10_9) -> dict[str, Any]:
    """Section 5.3: Full local development battery comparing `C0`, frozen `10.8`, `exp109a`,
    `exp109b`, `exp109b_with_m2_veto`, and raw/repaired slab `M1`/`M2` across all counterexamples!
    """
    cv = load_coscientist_verifier_readonly()
    ver_mod, _, frozen_cfg_raw = load_coscientist_10_8_modules_readonly()
    prop_zero = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    nz, n_xy, mid, dz = 12, 136, 5.5, 0.85
    rows_csv: list[dict[str, Any]] = []
    repaired_10_9_failures: list[dict[str, Any]] = []
    exp109a_residual_failures: list[dict[str, Any]] = []

    def _log_row(block: str, cid: str, parent: str, pitch: float, direction: str, cond: str, truth_t: str, err_um: Optional[float], arm: Mapping[str, Any], ent: Sequence[int], seed: int) -> None:
        r_out = {
            "block": block,
            "case_id": cid,
            "parent_source_id": parent,
            "pitch_um": pitch,
            "direction": direction,
            "condition": cond,
            "realized_truth_type": truth_t,
            "true_median_error_um": err_um,
            "method": arm["method"],
            "arm_available": bool(arm.get("arm_available", True)),
            "verdict": arm["verdict"],
            "reason": arm["reason"],
            "common_texture_only_flag": arm.get("common_texture_only_flag"),
            "pure_even_no_diff": arm.get("pure_even_no_diff"),
            "n_stations_total": arm.get("n_stations_total", 0),
            "n_outer_stations": arm.get("n_outer_stations", 0),
            "fit_executed": bool(arm.get("fit_executed", False)),
            "n_original_eligible": arm.get("n_original_eligible", 0),
            "n_final_fitted": arm.get("n_final_fitted", 0),
            "error_estimate_um": arm.get("error_estimate_um"),
            "error_ci_low_um": arm.get("error_ci_low_um"),
            "error_ci_high_um": arm.get("error_ci_high_um"),
            "nonrigid_orig_ci_low_um": arm.get("nonrigid_orig_ci_low_um"),
            "nonrigid_orig_ci_high_um": arm.get("nonrigid_orig_ci_high_um"),
            "identifiability_assumption": arm.get("identifiability_assumption", ""),
            "entropy_tuple": json.dumps([int(x) for x in ent]),
            "derived_surrogate_seed": int(seed),
        }
        rows_csv.append(r_out)
        # Split repaired-arm failures (must be 0) from exp109a's documented residual variance-convention ledger!
        bad_dec = (arm["verdict"] == "SUPPORT" and truth_t != "CORRECT") or (arm["verdict"] == "CONTRADICT" and truth_t != "WRONG")
        if bad_dec:
            rec_f = {"case_id": cid, "condition": cond, "method": arm["method"], "truth": truth_t, "verdict": arm["verdict"], "reason": arm["reason"]}
            if arm["method"] in (
                "exp109b_m3_repaired_geom_shadow",
                "exp109b_with_m2_veto",
                "cosci_m1_repaired_shadow",
                "cosci_m2_challenger_shadow",
                "cosci_m1_with_m2_challenger_veto",
            ):
                repaired_10_9_failures.append(rec_f)
            elif arm["method"] == "exp109a_m3_common_abstain_shadow":
                exp109a_residual_failures.append(rec_f)

    # --- Part A: 8 exposed worlds across ALL Ada 10.8 counterexamples + controls ---
    for j in range(8):
        pitch = (8.640, 9.362)[j % 2]
        print(f"[r10.9]   Dev world {j + 1}/8 (pitch={pitch:.3f} um) ...", flush=True)
        rng = spawn_role_rngs_10_6(EXP_NS_TOY_COUNTEREXAMPLE, source_id=j, cell_id=0)
        a = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        b = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        c_tex = cv._generate_2d_texture_field(rng["texture"], "F3_voronoi_cellular", n_xy, n_xy, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)))
        e = rng["noise_1"].normal(0.0, 0.45, size=(nz, n_xy, n_xy))
        ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
        dv = np.array([math.sin(ang), math.cos(ang)])
        t18 = ndi.shift(a, (18.0 / pitch) * dv, order=3, mode="reflect")
        t34 = ndi.shift(a, (34.0 / pitch) * dv, order=3, mode="reflect")
        def _mix(w: float, other: np.ndarray) -> np.ndarray:
            p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / w)))[:, None, None]
            return (1.0 - p_z) * a + p_z * other
        mean_ab = 0.5 * (a + b)
        copied_mid = _mix(0.55, b) + e
        copied_mid[[3, 4, 7, 8]] = mean_ab + e[[3, 4, 7, 8]]
        # 1D stripe aperture counterexample (identical at 0 & 34 um!)
        bands = np.broadcast_to(a[:, n_xy // 2, None], a.shape).copy()
        bands = (bands - float(np.mean(bands))) / max(float(np.std(bands)), 1e-6)
        # 2D periodic alias (period = 28 um -> ambiguous between 0 and 28 um!)
        yy_p, xx_p = np.meshgrid(np.arange(n_xy) * pitch, np.arange(n_xy) * pitch, indexing="ij")
        per28 = np.sin(2.0 * math.pi * xx_p / 28.0) + np.sin(2.0 * math.pi * yy_p / 28.0)
        per28 = per28 / max(float(np.std(per28)), 1e-6)
        # Correlated 3D noise (no signal!)
        e_corr = _generate_correlated_3d_noise((nz, n_xy, n_xy), sigma_vx=1.6, std=0.55, rng=rng["noise_2"])

        # Third-sheet interception, exact-half clip (strict majority check!), & mild 30% clip
        zz_12 = np.arange(nz, dtype=np.float64)[:, None, None]
        gap_e = np.exp(-0.5 * ((zz_12 - (mid + 1.5)) / 0.35) ** 2)
        vol_third = (_mix(0.55, b) + e) * (1.0 - 0.9 * gap_e) - 2.6 * gap_e
        vol_third = np.where(zz_12 >= (mid + 2.0), a + e, vol_third)
        vol_c_unrel = _mix(0.55, b) + e_corr
        vol_c_v18 = _mix(0.55, t18) + e_corr
        vol_v18 = _mix(0.55, t18) + e
        # Exact-half mask (clips x < 68 on 8.640 -> 192/384; x < 68 on 9.362 -> 166/332!)
        ob_half = np.ones((nz, n_xy, n_xy), dtype=np.float64)
        ob_half[[3, 4], :, :68] = 0.0
        ob_mild30 = np.ones((nz, n_xy, n_xy), dtype=np.float64)
        ob_mild30[[3, 4], :, :64] = 0.0

        conds = [
            ("true0_diag_only", "CORRECT", 0.0, np.broadcast_to(a, (nz, n_xy, n_xy)) + e, None, (0.0, 0.0), True),
            ("copied_mean_mid4", "NO_CORRESPONDENCE", None, copied_mid, None, (0.0, 0.0), False),
            ("full_depth_mean", "NO_CORRESPONDENCE", None, np.broadcast_to(mean_ab, (nz, n_xy, n_xy)) + e, None, (0.0, 0.0), True),
            ("unrelated_w6", "NO_CORRESPONDENCE", None, _mix(6.0, b) + e, None, (0.0, 0.0), False),
            ("unrelated_w40", "NO_CORRESPONDENCE", None, _mix(40.0, b) + e, None, (0.0, 0.0), False),
            ("wrong34_w40", "WRONG", 34.0, _mix(40.0, t34) + e, None, (0.0, 0.0), False),
            ("common80_amp_unrel_w0.55", "NO_CORRESPONDENCE", None, 0.8 * c_tex + 0.2 * _mix(0.55, b) + e, None, (0.0, 0.0), False),
            ("common80_amp_wrong34_w0.55", "NO_CORRESPONDENCE", None, 0.8 * c_tex + 0.2 * _mix(0.55, t34) + e, None, (0.0, 0.0), False),
            ("common80_var_unrel_w0.55", "NO_CORRESPONDENCE", None, math.sqrt(0.8) * c_tex + math.sqrt(0.2) * _mix(0.55, b) + e, None, (0.0, 0.0), False),
            ("common95_var_unrel_w1.0", "NO_CORRESPONDENCE", None, math.sqrt(0.95) * c_tex + math.sqrt(0.05) * _mix(1.0, b) + e, None, (0.0, 0.0), False),
            ("aperture_stripe_0_or_34", "AMBIGUOUS_UNIDENTIFIABLE", None, np.broadcast_to(bands, (nz, n_xy, n_xy)) + e, None, (0.0, 0.0), True),
            ("periodic_2d_lambda28", "AMBIGUOUS_UNIDENTIFIABLE", None, np.broadcast_to(per28, (nz, n_xy, n_xy)) + e, None, (0.0, 0.0), False),
            ("correlated_3d_noise_only", "PURE_NOISE_NULL", None, e_corr, None, (0.0, 0.0), False),
            ("correlated_3d_noise_unrel", "NO_CORRESPONDENCE", None, vol_c_unrel, None, (0.0, 0.0), False),
            ("correlated_3d_noise_valid18", "CORRECT", 18.0, vol_c_v18, None, (0.0, 0.0), False),
            ("third_sheet_interception", "NO_CORRESPONDENCE", None, vol_third, None, (0.0, 0.0), False),
            ("exact_half_clip_50pct", "CORRECT", 0.0, np.broadcast_to(a, (nz, n_xy, n_xy)) + e, ob_half, (0.0, 0.0), False),
            ("mild_clip_30pct_valid18", "CORRECT", 18.0, vol_v18, ob_mild30, (0.0, 0.0), False),
            ("nonzero_prop_p18_valid18", "CORRECT", 0.0, vol_v18, None, (18.0 * float(dv[1]), 18.0 * float(dv[0])), True),
            ("nonzero_prop_wrong34_valid18", "WRONG", 34.0, vol_v18, None, (-16.0 * float(dv[1]), -16.0 * float(dv[0])), True),
            ("full_depth_mean_nonzero_prop34", "NO_CORRESPONDENCE", None, np.broadcast_to(mean_ab, (nz, n_xy, n_xy)) + e, None, (34.0 * float(dv[1]), 34.0 * float(dv[0])), False),
            ("w0.25_valid18", "CORRECT", 18.0, _mix(0.25, t18) + e, None, (0.0, 0.0), False),
            ("w0.55_valid18", "CORRECT", 18.0, vol_v18, None, (0.0, 0.0), True),
            ("w0.55_wrong34", "WRONG", 34.0, _mix(0.55, t34) + e, None, (0.0, 0.0), False),
        ]
        ax_um = np.linspace(-480.0, 480.0, round(960.0 / pitch) + 1)
        disk_s = ax_um[:, None] ** 2 + ax_um[None, :] ** 2 <= 95.0 ** 2
        for cname, tt, err_u, vol_y, obs_y, prop_uv, do_rev in conds:
            pu_x, pv_y = float(prop_uv[0]), float(prop_uv[1])
            prop_ab = cv.ProposalFit("A_to_B", np.eye(2), np.array([pu_x, pv_y], dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            prop_ba = cv.ProposalFit("B_to_A", np.eye(2), np.array([-pu_x, -pv_y], dtype=np.float64), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            dirs = [("A_to_B", prop_ab, vol_y, obs_y, (pv_y, pu_x))]
            if do_rev:
                dirs.append(("B_to_A", prop_ba, vol_y[::-1].copy(), None if obs_y is None else obs_y[::-1].copy(), (-pv_y, -pu_x)))
            for dir_lbl, prop_d, vy_d, oy_d, prop_yx_slab in dirs:
                sa = cv._build_surface_grid("A", vy_d, pitch, pitch, 480.0, pitch * (mid - 0.5 * dz))
                sb = cv._build_surface_grid("B", vy_d, pitch, pitch, 480.0, pitch * (mid + 0.5 * dz))
                tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
                _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop_d)
                vs = make_unified_dense_ray_sampler(vy_d, vy_d, obs_vol=oy_d, pitch_um=pitch)
                sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
                sd = int(rng["surrogate_seed_int"])
                cid = f"R109_w{j:02d}_{cname}_{dir_lbl}"
                r_c0 = make_c0_always_abstain_record(int(np.count_nonzero(tgt)))
                r_108 = evaluate_m3_profile_shadow_v108(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                r_m2 = evaluate_m2_cond_null_v108(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                r_109a = evaluate_exp109a_common_abstain_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                r_109b = evaluate_exp109b_repaired_geom_shadow(vs, sa0, sb0, tgt, prop_d, surrogate_seed=sd, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=n_null)
                r_veto, _ = combine_m3_with_m2_veto_v108(r_109b, r_m2, case_id=cid)
                r_veto["method"] = "exp109b_with_m2_veto"
                for arm_r in (r_c0, r_108, r_m2, r_109a, r_109b, r_veto):
                    _log_row("F109_identifiability_battery", cid, f"TOY_WORLD_{j:02d}", pitch, dir_lbl, cname, tt, err_u, arm_r, rng["entropy_tuple"], sd)

                if dir_lbl == "A_to_B" and cname in ("full_depth_mean", "full_depth_mean_nonzero_prop34", "nonzero_prop_p18_valid18", "nonzero_prop_wrong34_valid18", "unrelated_w40", "wrong34_w40", "common95_var_unrel_w1.0", "aperture_stripe_0_or_34", "periodic_2d_lambda28", "w0.55_valid18", "w0.55_wrong34"):
                    obs_sl = {"volume": vy_d, "valid": np.ones(vy_d.shape, dtype=bool) if oy_d is None else (oy_d > 0.5), "pitch_um": pitch, "axis_um": ax_um.copy(), "disk": disk_s.copy(), "proposal_um": (float(prop_yx_slab[0]), float(prop_yx_slab[1]))}
                    raw_m1 = ver_mod.decide(obs_sl, "M1_ProfileForward", frozen_cfg_raw["M1_ProfileForward"])
                    raw_m2 = ver_mod.decide(obs_sl, "M2_WithheldCrossPred", frozen_cfg_raw["M2_WithheldCrossPred"])
                    rep_m1 = run_cosci_m1_repaired_shadow(obs_sl)
                    rep_m2 = run_cosci_m2_challenger_shadow(obs_sl)
                    m12_veto, _ = combine_m3_with_m2_veto_v108(rep_m1, rep_m2, case_id=cid)
                    m12_veto["method"] = "cosci_m1_with_m2_challenger_veto"
                    for lbl_r, rr in (("cosci_m1_raw_return_comparator", raw_m1), ("cosci_m2_raw_return_comparator", raw_m2)):
                        _log_row("F109_slab_comparators", cid, f"TOY_WORLD_{j:02d}", pitch, dir_lbl, cname, tt, err_u, {
                            "method": lbl_r, "verdict": rr["decision"], "reason": rr["reason"],
                            "n_original_eligible": rr["counts"]["eligible"], "n_final_fitted": rr["counts"]["final_fitted"],
                        }, rng["entropy_tuple"], sd)
                    for rep_r in (rep_m1, rep_m2, m12_veto):
                        _log_row("F109_slab_comparators", cid, f"TOY_WORLD_{j:02d}", pitch, dir_lbl, cname, tt, err_u, rep_r, rng["entropy_tuple"], sd)

    # --- Part B: Block C — 4 counterbalanced curved continuous parents (both dirs, unmatched grids!) ---
    curved_cells = [
        (0, 8.640, "separated_dz2p50", 0.0, "CORRECT", 18.0, False, 1.00),
        (1, 9.362, "separated_dz2p50", 0.0, "NO_CORRESPONDENCE", 0.0, True, 1.00),
        (2, 8.640, "tilted_partial_overlap", 0.0, "CORRECT", 18.0, False, 1.08),
        (3, 9.362, "asymmetric_pinch_fold", +14.0, "WRONG", 34.0, False, 1.00),
    ]
    for p_idx in range(4):
        fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[p_idx % 2]
        parent = materialize_continuous_parent_source(experiment_ns=EXP_NS_10_9_CONTINUOUS_PARENTS, source_idx=p_idx, texture_family=fam)
        for cid_i, pitch, og, fz_amp, intend, jmp, is_u, spb_fac in curved_cells:
            print(f"[r10.9]   Block C parent {p_idx + 1}/4 cell {cid_i + 1}/4 ({og}, {intend}, pitch={pitch:.3f}, spb={spb_fac:.2f}) ...", flush=True)
            ta_g, tu_g = _resample_continuous_parent_to_pitch(parent, pitch)
            sc = materialize_immutable_3d_scene(
                scene_id=f"{parent.parent_source_id}_c{cid_i:02d}_{og}_{intend}",
                experiment_ns=EXP_NS_10_9_CONTINUOUS_PARENTS,
                source_id=p_idx,
                cell_id=cid_i,
                parent_source_id=parent.parent_source_id,
                regime=f"cparent_{og}",
                intended_variant=intend,
                texture_family=parent.texture_family,
                overlap_geom=og,
                pitch_um=pitch,
                direction="A_to_B",
                target_shape="disk",
                target_radius_um=95.0,
                jump_um=jmp,
                is_unrelated=is_u,
                is_pure_noise=False,
                noise_std=0.40,
                bg_rot_rad=parent.bg_rot_rad,
                bg_warp_amp_um=parent.bg_warp_amp_um,
                local_rot_rad=math.radians(7.0 if p_idx % 2 == 0 else -7.0),
                local_shear=(0.05 if p_idx % 2 == 0 else -0.05),
                sample_pitch_b_factor=spb_fac,
                fold_z_amp_um=(fz_amp if p_idx % 2 == 0 else -fz_amp),
                fold_lat_amp_um=0.0,
                gap_frac=0.0,
                pre_sampled_textures=(ta_g, tu_g),
                fixed_bg_params={
                    "bg_trans": parent.bg_trans,
                    "jump_dir": parent.jump_dir,
                    "shape_ang": parent.shape_ang,
                },
            )
            obs_ab = observe_immutable_scene(sc, "common_noise_volume")
            vol_c = sc.sig_vol + sc.noise_vol_1
            obs_ba = _reverse_scene_same_acquisition(sc, vol_c, pitch)
            vs_c = make_unified_dense_ray_sampler(vol_c, vol_c, pitch_um=pitch)
            for d_lbl, obs_d in (("A_to_B", obs_ab), ("B_to_A", obs_ba)):
                sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs_c, obs_d["surface_src"], obs_d["surface_dst"])
                case_id = f"{sc.scene_id}_{d_lbl}"
                r_109b = evaluate_exp109b_repaired_geom_shadow(vs_c, sa0, sb0, obs_d["target_mask"], obs_d["proposal"], surrogate_seed=sc.surrogate_seed, src_buffered_mask=obs_d["buffered_src_mask"], dst_buffered_mask=obs_d["buffered_dst_mask"], n_null=n_null)
                r_109a = evaluate_exp109a_common_abstain_shadow(vs_c, sa0, sb0, obs_d["target_mask"], obs_d["proposal"], surrogate_seed=sc.surrogate_seed, src_buffered_mask=obs_d["buffered_src_mask"], dst_buffered_mask=obs_d["buffered_dst_mask"], n_null=n_null)
                r_slab_na = make_unavailable_arm_record("cosci_m1_repaired_shadow", "UNAVAILABLE_12PLANE_SLAB_ONLY_ON_CURVED_MESH")
                for ar in (r_109a, r_109b, r_slab_na):
                    _log_row("C109_curved_continuous_parents", case_id, parent.parent_source_id, pitch, d_lbl, f"{og}|{intend}", obs_d["truth"]["truth_type"], obs_d["truth"]["true_median_error_um"], ar, sc.entropy_tuple, sc.surrogate_seed)

    # --- Part C: Summarize condition table, unique parents, coverage & zero-shift diagnostic ---
    cond_tbl: dict[str, Any] = {}
    for c_k in sorted({r["condition"] for r in rows_csv}):
        cond_tbl[c_k] = {}
        for m_k in sorted({r["method"] for r in rows_csv if r["condition"] == c_k}):
            sub = [r for r in rows_csv if r["condition"] == c_k and r["method"] == m_k]
            cond_tbl[c_k][m_k] = dict(Counter(r["verdict"] for r in sub))

    unique_parents_sup = {
        m_k: len({r["parent_source_id"] for r in rows_csv if r["method"] == m_k and r["verdict"] == "SUPPORT"})
        for m_k in sorted({r["method"] for r in rows_csv})
    }
    ci_cov = {}
    for m_k in sorted({r["method"] for r in rows_csv}):
        elig_ci = [r for r in rows_csv if r["method"] == m_k and r["error_ci_low_um"] is not None and r["error_ci_high_um"] is not None and r["true_median_error_um"] is not None]
        dec_ci = [r for r in elig_ci if r["verdict"] in ("SUPPORT", "CONTRADICT")]
        ci_cov[m_k] = {
            "eligible": f"{sum(1 for r in elig_ci if float(r['error_ci_low_um']) <= float(r['true_median_error_um']) <= float(r['error_ci_high_um']))}/{len(elig_ci)}",
            "decided": f"{sum(1 for r in dec_ci if float(r['error_ci_low_um']) <= float(r['true_median_error_um']) <= float(r['error_ci_high_um']))}/{len(dec_ci)}",
        }
    n_unavail_abs = sum(1 for r in rows_csv if (not r["arm_available"]) and r["verdict"] == "ABSTAIN")
    assert n_unavail_abs == 0

    stop_ok = (len(repaired_10_9_failures) == 0)
    return {
        "n_rows": len(rows_csv),
        "n_unique_toy_worlds": 8,
        "n_unique_curved_parents": 4,
        "n_unavailable_exported_as_abstain": n_unavail_abs,
        "unique_parents_supported_by_method": unique_parents_sup,
        "ci_coverage_by_method": ci_cov,
        "repeated_input_groups_note": "true0_diag_only, full_depth_mean, aperture_stripe_0_or_34, nonzero_prop_p18_valid18, nonzero_prop_wrong34_valid18, and w0.55_valid18 are evaluated in BOTH directions on the exact same 8 worlds (not 16 independent sources).",
        "condition_table": cond_tbl,
        "repaired_10_9_failures_ledger": repaired_10_9_failures,
        "exp109a_residual_failures_ledger": exp109a_residual_failures,
        "zero_false_decisions_on_repaired_10_9_arms": bool(stop_ok),
        "rows_csv": rows_csv,
    }


def build_paper_only_validation_design_v109() -> dict[str, Any]:
    """Section 5.4 & 5.5: Counterbalanced `24`-parent / `192`-cell / `384`-directed screen (PAPER ONLY, `1070000` unspent!)."""
    # Exact balanced 24-parent allocation: within EVERY geometry x intended class,
    # pitch (8.640 vs 9.362), fold_sign (+14 vs -14), and deform_sign (+rot/+shear vs -rot/-shear)
    # are strictly crossed (`corr = 0.0`)!
    schedule = []
    for p_idx in range(24):
        pitch_even = 8.640 if (p_idx % 2 == 0) else 9.362
        pitch_odd = 9.362 if (p_idx % 2 == 0) else 8.640
        fold_pos = +14.0 if ((p_idx // 2) % 2 == 0) else -14.0
        def_sgn = +1.0 if ((p_idx // 4) % 2 == 0) else -1.0
        schedule.append({
            "parent_idx": p_idx,
            "cells": [
                {"cell": 0, "geometry": "separated_dz2p50", "intended_class": "CORRECT", "jump_um": 0.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_even},
                {"cell": 1, "geometry": "separated_dz2p50", "intended_class": "NO_CORRESPONDENCE", "jump_um": None, "fold_z_um": 0.0, "deform_sign": 0.0, "pitch_um": pitch_odd},
                {"cell": 2, "geometry": "tilted_partial_overlap", "intended_class": "CORRECT", "jump_um": 18.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_even},
                {"cell": 3, "geometry": "tilted_partial_overlap", "intended_class": "WRONG", "jump_um": 34.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_odd},
                {"cell": 4, "geometry": "asymmetric_pinch_fold", "intended_class": "CORRECT", "jump_um": 0.0, "fold_z_um": fold_pos, "deform_sign": def_sgn, "pitch_um": pitch_even},
                {"cell": 5, "geometry": "asymmetric_pinch_fold", "intended_class": "WRONG", "jump_um": 34.0, "fold_z_um": -fold_pos, "deform_sign": def_sgn, "pitch_um": pitch_odd},
                {"cell": 6, "geometry": "separated_dz2p50_indep_ring_boundary", "intended_class": "NEAR_BOUNDARY_23", "jump_um": 23.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_even},
                {"cell": 7, "geometry": "separated_dz2p50_indep_ring_boundary", "intended_class": "NEAR_BOUNDARY_27", "jump_um": 27.0, "fold_z_um": 0.0, "deform_sign": def_sgn, "pitch_um": pitch_odd},
            ],
        })
    return {
        "schema_version": "round10_9_proposed_validation_design_v4_paper_only",
        "status": "PAPER_ONLY_HELD_AWAITING_JOINT_FREEZE_SIGNOFF",
        "reserved_seed_sequence_root": RESERVED_UNSPENT_VALIDATION_ROOT,
        "reserved_root_spent_in_10_9": False,
        "disjoint_from_dev_roots": [1060000, 1067000, 1068000, EXPERIMENT_NAMESPACE_ROOT_10_9],
        "independent_unit": "parent_source_id (N = 24)",
        "counts": {"n_parents": 24, "n_physical_cells": 192, "n_directed_observations": 384},
        "counterbalance_contract": {
            "within_geometry_and_intended_class": "pitch (8.640 vs 9.362), fold_z_um (+14 vs -14), and deform_sign (+1 vs -1) balanced with corr = 0.0 across the 24 parents.",
            "directed_truths_policy": "Store BOTH independently refit directed realized truths (A->B and B->A) plus a separate exact-inverse-proposal diagnostic test; NEVER resample to fill realized classes.",
            "truth_ladder_policy": "Truth-constructed proposal ladder remains strictly diagnostic-only.",
        },
        "operating_thresholds_to_freeze_before_scoring": {
            "primary_error_metric": "wrong_supports / native_supports (undefined/null if 0 supports, NEVER 0.0)",
            "min_useful_core_retention": 0.25,
            "max_parent_false_support_rate_screen_budget": 0.05,
            "zero_parent_failure_one_sided_95_upper_bound": round(1.0 - 0.05 ** (1.0 / 24.0), 6),
        },
        "parent_cell_schedule_24x8": schedule,
    }


def assert_round10_9_dir_coordinate_free(directory: Path) -> None:
    """Block any raw S3 URI or absolute scroll coordinate leak inside exported packages."""
    forbidden = ("s3://", "vesuvius-challenge-open-data", "vol_origin_zyx", "global_zyx")
    for p in directory.iterdir():
        if not p.is_file() or p.suffix.lower() not in (".md", ".json", ".csv", ".txt"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for tok in forbidden:
            assert tok not in txt, f"Forbidden token {tok!r} leaked in {p.name}"
