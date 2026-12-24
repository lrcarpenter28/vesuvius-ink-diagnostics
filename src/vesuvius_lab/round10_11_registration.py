"""Round 10.11 — Committed Whitening-Free PSD Covariance Envelope Fallback & Named Abstention (`0.00 CU`).

Provides the committed `src/` resolution of Open Decision 20 (Fellowship Note `009` Question 7 / Note `010` §2.7)
without modifying any historical `round10_5`..`round10_10` source file pinned in
`reports/round10_10_registration/manifest.json` (`source_sha256` stays 100% intact):

  1. `whitening_free_psd_upper_bound(A, B, *, eps=1e-12, n_random_probes=32)`
     Computes `M_env = B_reg + (A_reg - B_reg)_+` via a single symmetric eigendecomposition of
     `A_reg - B_reg` (no inverse square root of ill-conditioned clipped Bartlett matrices),
     verified against both eigenvalue dominance and the deterministic `1061978` unit-probe check.
  2. `loewner_psd_upper_envelope_v1011(A, B, *, eps=1e-12, n_random_probes=32)`
     Calls the committed simultaneous-congruence `round10_6_registration.loewner_psd_upper_envelope`
     first so 100% of non-raising rows (all `11,040` committed Round 10.10 rows) remain bit-for-bit
     identical; falls back to `whitening_free_psd_upper_bound` ONLY when the whitened congruence
     raises `AssertionError`; and raises `CovarianceEnvelopeNonPSDError` if PSD dominance still fails.
  3. `enable_whitening_free_psd_fallback()` & `evaluate_exp1010_with_psd_fallback_v1011(...)`
     Reversible context manager and committed `src/` evaluator entrypoint that converts any
     `CovarianceEnvelopeNonPSDError` (at the primary width or any admissible width alternative)
     into a clean universal-exit-contract abstention (`reason="ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD"`,
     `failure_flags=["COVARIANCE_ENVELOPE_NON_PSD"]`), preventing crashes on `F5_periodic_ribbed`,
     `F6_low_snr_faint`, and weak-texture (`0.28 / 1.00`) strata.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator, Mapping, Optional, Tuple

import numpy as np

from vesuvius_lab import round10_6_registration as r10_6
from vesuvius_lab import round10_8_registration as r10_8
from vesuvius_lab import round10_10_registration as r10_10

REASON_COVARIANCE_ENVELOPE_NON_PSD = "ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD"
FLAG_COVARIANCE_ENVELOPE_NON_PSD = "COVARIANCE_ENVELOPE_NON_PSD"

_STRICT_WHITENED_LOEWNER = r10_6.loewner_psd_upper_envelope


class CovarianceEnvelopeNonPSDError(RuntimeError):
    """Raised when even the whitening-free covariance upper bound fails PSD dominance."""


def whitening_free_psd_upper_bound(
    A: np.ndarray,
    B: np.ndarray,
    *,
    eps: float = 1e-12,
    n_random_probes: int = 32,
) -> Tuple[np.ndarray, dict[str, float], bool]:
    """Compute whitening-free PSD upper bound `M_env = B_reg + (A_reg - B_reg)_+`.

    Requires zero matrix whitening (`A_reg^{-1/2}`), eliminating round-off amplification when
    clipped Bartlett covariance matrices have exact-zero or near-zero eigenvalues (`cond >= 1e9`).
    """
    A_sym = 0.5 * (np.asarray(A, dtype=np.float64) + np.asarray(A, dtype=np.float64).T)
    B_sym = 0.5 * (np.asarray(B, dtype=np.float64) + np.asarray(B, dtype=np.float64).T)
    if not (np.all(np.isfinite(A_sym)) and np.all(np.isfinite(B_sym))):
        nan_m = np.full_like(A_sym, np.nan, dtype=np.float64)
        return nan_m, {"whitening_free_fallback": 1.0, "non_finite_input": 1.0}, False

    d = int(A_sym.shape[0])
    try:
        ev_a, vec_a = np.linalg.eigh(A_sym)
        ev_b, vec_b = np.linalg.eigh(B_sym)
        da = np.maximum(ev_a, float(eps))
        db = np.maximum(ev_b, float(eps))
        A_reg = (vec_a * da) @ vec_a.T
        B_reg = (vec_b * db) @ vec_b.T
        A_reg = 0.5 * (A_reg + A_reg.T)
        B_reg = 0.5 * (B_reg + B_reg.T)

        D = 0.5 * ((A_reg - B_reg) + (A_reg - B_reg.T))
        ev_d, vec_d = np.linalg.eigh(D)
        M_env = B_reg + (vec_d * np.maximum(ev_d, 0.0)) @ vec_d.T
        M_env = 0.5 * (M_env + M_env.T)

        diff_a = 0.5 * ((M_env - A_reg) + (M_env - A_reg).T)
        diff_b = 0.5 * ((M_env - B_reg) + (M_env - B_reg).T)
        min_eig_a = float(np.min(np.linalg.eigvalsh(diff_a)))
        min_eig_b = float(np.min(np.linalg.eigvalsh(diff_b)))
    except np.linalg.LinAlgError:
        nan_m = np.full_like(A_sym, np.nan, dtype=np.float64)
        return nan_m, {"whitening_free_fallback": 1.0, "linalg_error": 1.0}, False

    scale = max(float(np.max(da)), float(np.max(db)), 1.0)
    tol = -1e-7 * scale

    rng_p = np.random.default_rng(1061978)
    probes = np.vstack([np.eye(d), vec_a.T, vec_b.T, rng_p.standard_normal((int(n_random_probes), d))])
    probes /= np.maximum(np.linalg.norm(probes, axis=1, keepdims=True), 1e-12)
    q_a = np.einsum("ni,ij,nj->n", probes, diff_a, probes)
    q_b = np.einsum("ni,ij,nj->n", probes, diff_b, probes)
    min_qa = float(np.min(q_a))
    min_qb = float(np.min(q_b))

    ok = bool(
        np.all(np.isfinite(M_env))
        and min_eig_a >= tol
        and min_eig_b >= tol
        and min_qa >= tol
        and min_qb >= tol
    )
    audit = {
        "min_eig_minus_A": round(min_eig_a, 12),
        "min_eig_minus_B": round(min_eig_b, 12),
        "min_quad_minus_A": round(min_qa, 12),
        "min_quad_minus_B": round(min_qb, 12),
        "trace_A": round(float(np.trace(A_reg)), 6),
        "trace_B": round(float(np.trace(B_reg)), 6),
        "trace_env": round(float(np.trace(M_env)), 6),
        "whitening_free_fallback": 1.0,
    }
    return M_env, audit, ok


def loewner_psd_upper_envelope_v1011(
    A: np.ndarray,
    B: np.ndarray,
    *,
    eps: float = 1e-12,
    n_random_probes: int = 32,
    stats_out: Optional[dict[str, Any]] = None,
) -> Tuple[np.ndarray, dict[str, float]]:
    """Bit-identical committed Loewner envelope when well-conditioned; whitening-free fallback on `AssertionError`."""
    try:
        return _STRICT_WHITENED_LOEWNER(A, B, eps=eps, n_random_probes=n_random_probes)
    except (AssertionError, np.linalg.LinAlgError) as exc:
        if stats_out is not None:
            stats_out["committed_raised"] = int(stats_out.get("committed_raised", 0)) + 1
            stats_out["last_message"] = str(exc)[:200]
        M_env, audit, ok = whitening_free_psd_upper_bound(A, B, eps=eps, n_random_probes=n_random_probes)
        if not ok:
            if stats_out is not None:
                stats_out["fallback_failed"] = int(stats_out.get("fallback_failed", 0)) + 1
            raise CovarianceEnvelopeNonPSDError(f"Whitening-free covariance bound failed PSD dominance: {audit}") from exc
        if stats_out is not None:
            stats_out["fallback_used"] = int(stats_out.get("fallback_used", 0)) + 1
        return M_env, audit


@contextlib.contextmanager
def enable_whitening_free_psd_fallback(
    stats_out: Optional[dict[str, Any]] = None,
) -> Iterator[dict[str, Any]]:
    """Temporarily install `loewner_psd_upper_envelope_v1011` on `round10_6_registration`."""
    st = stats_out if stats_out is not None else {"committed_raised": 0, "fallback_used": 0, "fallback_failed": 0, "last_message": None}
    prev = r10_6.loewner_psd_upper_envelope

    def _wrapped(
        A: np.ndarray,
        B: np.ndarray,
        *,
        eps: float = 1e-12,
        n_random_probes: int = 32,
    ) -> Tuple[np.ndarray, dict[str, float]]:
        return loewner_psd_upper_envelope_v1011(A, B, eps=eps, n_random_probes=n_random_probes, stats_out=st)

    r10_6.loewner_psd_upper_envelope = _wrapped
    try:
        yield st
    finally:
        r10_6.loewner_psd_upper_envelope = prev


def evaluate_exp1010_with_psd_fallback_v1011(
    vol_sampler: Mapping[str, Any],
    surface_src_d0: Any,
    surface_dst_d0: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    surrogate_seed: int,
    src_buffered_mask: Optional[np.ndarray] = None,
    dst_buffered_mask: Optional[np.ndarray] = None,
    n_null: int = r10_10.FROZEN_N_NULL_10_10,
) -> dict[str, Any]:
    """Committed `src/` wrapper around `evaluate_exp1010_physical_anchor_shadow` with PSD fallback & named abstention.

    - Preserves 100% bit-for-bit output parity with `evaluate_exp1010_physical_anchor_shadow` on all rows where
      the whitened Loewner congruence check succeeds (including all `11,040` committed Round 10.10 rows).
    - On ill-conditioned clipped Bartlett matrices (`F5_periodic_ribbed`, `F6_low_snr_faint`, weak texture),
      falls back cleanly to `B_reg + (A_reg - B_reg)_+`.
    - If `CovarianceEnvelopeNonPSDError` ever triggers, converts it into a clean universal-exit-contract
      `ABSTAIN` with `reason="ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD"` rather than crashing.
    """
    psd_stats: dict[str, Any] = {"committed_raised": 0, "fallback_used": 0, "fallback_failed": 0, "last_message": None}
    with enable_whitening_free_psd_fallback(psd_stats):
        try:
            res = r10_10.evaluate_exp1010_physical_anchor_shadow(
                vol_sampler,
                surface_src_d0,
                surface_dst_d0,
                target_mask,
                proposal,
                surrogate_seed=int(surrogate_seed),
                src_buffered_mask=src_buffered_mask,
                dst_buffered_mask=dst_buffered_mask,
                n_null=int(n_null),
            )
            res["psd_envelope_fallback_telemetry"] = psd_stats
            return res
        except CovarianceEnvelopeNonPSDError:
            frozen_lm = r10_8.freeze_original_observable_landmarks(surface_src_d0, surface_dst_d0, target_mask, proposal)
            n_orig = int(frozen_lm["n_original_eligible"])
            n_target_raw = int(frozen_lm["n_target_raw"])
            base = {
                "arm_available": True,
                "verdict": "ABSTAIN",
                "reason": REASON_COVARIANCE_ENVELOPE_NON_PSD,
                "failure_flags": [FLAG_COVARIANCE_ENVELOPE_NON_PSD],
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
                "voter_count_at_proposal": 0,
                "n_eff": None,
                "peak_censored": False,
                "outward_mode": None,
                "n_target_raw": n_target_raw,
                "n_original_eligible": n_orig,
                "n_direct_sign_kept": 0,
                "n_geom0_kept": 0,
                "n_outer_sampled_kept": 0,
                "n_s1_disjoint_proposal": 0,
                "n_s1_disjoint_normal": 0,
                "n_ray_continuity_kept": 0,
                "n_ray_continuity_normal_kept": 0,
                "n_channel_eval_kept": 0,
                "n_final_fitted": 0,
                "lost_from_original_frac": 1.0,
                "n_many_to_one_sign_conflicts_dst": 0,
                "n_halo_only_src": 0,
                "surrogate_seed": int(surrogate_seed),
                "profile_summary": None,
                "diag_vs_joint_cov_audit": None,
                "static_common_audit": None,
                "physical_anchor_audit": None,
                "axis_and_mode_audit": None,
                "nonrigid_bounds_audit": None,
                "ray_filter_telemetry": None,
                "psd_envelope_fallback_telemetry": psd_stats,
            }
            return r10_8._attach_universal_exit_contract(
                base,
                method_name="exp1010_m3_physical_anchor_shadow",
                common_texture_only_flag=False,
                pure_even_no_diff=False,
                n_stations_total=0,
                n_outer_stations=0,
                admissible_width_set=(),
                identifiability_assumption="monotone_stencil_averaged_two_layer_transition",
                fit_executed=False,
                zero_shift_diagnostic_endpoint=None,
            )
