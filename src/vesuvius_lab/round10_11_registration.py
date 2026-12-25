"""Round 10.11 — Input-Conditioned Whitening-Free PSD Covariance Envelope & Named Abstention (`0.00 CU`).

Provides the committed `src/` resolution of Open Decisions 20 and 28 (Fellowship Notes `009`–`012`)
without modifying any historical `round10_5`..`round10_10` source file pinned in
`reports/round10_10_registration/manifest.json` (`source_sha256` stays 100% intact):

  1. `whitening_free_psd_upper_bound(A, B, *, eps=1e-12, n_random_probes=32)`
     Computes `M_env = B_reg + (A_reg - B_reg)_+` via a single symmetric eigendecomposition of
     `A_reg - B_reg` (no inverse square root of ill-conditioned clipped Bartlett matrices),
     verified against both eigenvalue dominance and the deterministic `1061978` unit-probe check.
  2. `is_first_matrix_ill_conditioned_v1011(A, *, eps=1e-12, rel_eig_thr=1e-6)` and
     `loewner_psd_upper_envelope_v1011(A, B, *, eps=1e-12, n_random_probes=32, rel_eig_thr=1e-6)`
     Decides the bound deterministically from the input conditioning of the first matrix `A`
     BEFORE calling the whitened congruence: whenever `A` is non-finite, `max_eig(A_sym) <= eps`,
     or `min_eig(A_sym) < 1e-6 * max_eig(A_sym)`, routes directly to `whitening_free_psd_upper_bound`
     (`input_singular_routed`), eliminating backend/permutation rounding sensitivity on singular
     clipped Bartlett matrices (`23/660` Python == `23/660` Rust on Part R; `0/1,840` committed
     Round 10.10 rows triggered, `min_eig(A)/max_eig(A) >= 5.05e-3`). Retains the `try/except`
     handler strictly as a separately counted backstop (`backstop_exception_routed`).
  3. `sanitize_nuisance_audit_rounding(rec, *, decimals=12)`
     Rounds `nuisance_audit.bg_var` and `nuisance_audit.bg_std` to `12` decimals so cross-backend
     last-ULP arithmetic noise never perturbs serialized records.
  4. `enable_whitening_free_psd_fallback()` & `evaluate_exp1010_with_psd_fallback_v1011(...)`
     Reversible context manager and committed `src/` evaluator entrypoint converting any
     `CovarianceEnvelopeNonPSDError` into a clean universal-exit-contract abstention
     (`reason="ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD"`, `failure_flags=["COVARIANCE_ENVELOPE_NON_PSD"]`).
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Iterator, Mapping, MutableMapping, Optional, Tuple

import numpy as np

from vesuvius_lab import round10_6_registration as r10_6
from vesuvius_lab import round10_8_registration as r10_8
from vesuvius_lab import round10_10_registration as r10_10

REASON_COVARIANCE_ENVELOPE_NON_PSD = "ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD"
FLAG_COVARIANCE_ENVELOPE_NON_PSD = "COVARIANCE_ENVELOPE_NON_PSD"
SINGULAR_REL_EIG_THR_V1011: float = 1e-6

_STRICT_WHITENED_LOEWNER = r10_6.loewner_psd_upper_envelope


class CovarianceEnvelopeNonPSDError(RuntimeError):
    """Raised when even the whitening-free covariance upper bound fails PSD dominance."""


def _make_psd_stats_dict() -> dict[str, Any]:
    return {
        "input_singular_routed": 0,
        "backstop_exception_routed": 0,
        "committed_raised": 0,
        "fallback_used": 0,
        "fallback_failed": 0,
        "last_message": None,
    }


def is_first_matrix_ill_conditioned_v1011(
    A: np.ndarray,
    *,
    eps: float = 1e-12,
    rel_eig_thr: float = SINGULAR_REL_EIG_THR_V1011,
) -> bool:
    """Return True iff `A_sym` is non-finite, `max_eig <= eps`, or `min_eig < rel_eig_thr * max_eig`."""
    A_arr = np.asarray(A, dtype=np.float64)
    A_sym = 0.5 * (A_arr + A_arr.T)
    if not np.all(np.isfinite(A_sym)):
        return True
    try:
        ev_a = np.linalg.eigvalsh(A_sym)
    except np.linalg.LinAlgError:
        return True
    min_ev = float(ev_a[0])
    max_ev = float(ev_a[-1])
    return bool((max_ev <= float(eps)) or (min_ev < float(rel_eig_thr) * max_ev))


def sanitize_nuisance_audit_rounding(rec: MutableMapping[str, Any], *, decimals: int = 12) -> None:
    """Round `nuisance_audit.bg_var` and `bg_std` to `decimals` digits in place (Open Decision 28)."""
    na = rec.get("nuisance_audit")
    if not isinstance(na, MutableMapping):
        return
    for key in ("bg_var", "bg_std"):
        val = na.get(key)
        if isinstance(val, (int, float, np.floating)) and not isinstance(val, bool) and math.isfinite(float(val)):
            na[key] = round(float(val), int(decimals))


def whitening_free_psd_upper_bound(
    A: np.ndarray,
    B: np.ndarray,
    *,
    eps: float = 1e-12,
    n_random_probes: int = 32,
) -> Tuple[np.ndarray, dict[str, float], bool]:
    """Compute whitening-free PSD upper bound `M_env = B_reg + (A_reg - B_reg)_+`.

    Requires zero matrix whitening (`A_reg^{-1/2}`), eliminating round-off amplification when
    clipped Bartlett covariance matrices have exact-zero or near-zero eigenvalues (`cond >= 1e6`).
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

        D = 0.5 * ((A_reg - B_reg) + (A_reg - B_reg).T)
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
    rel_eig_thr: float = SINGULAR_REL_EIG_THR_V1011,
    stats_out: Optional[dict[str, Any]] = None,
) -> Tuple[np.ndarray, dict[str, float]]:
    """Input-conditioned PSD upper envelope: routes singular/ill-conditioned `A` deterministically
    to `whitening_free_psd_upper_bound` BEFORE calling whitened congruence; preserves 100% bit-identity
    with committed `loewner_psd_upper_envelope` on all `16,014` calls across the `1,840` Round 10.10 rows.
    """
    if is_first_matrix_ill_conditioned_v1011(A, eps=eps, rel_eig_thr=rel_eig_thr):
        if stats_out is not None:
            stats_out["input_singular_routed"] = int(stats_out.get("input_singular_routed", 0)) + 1
        M_env, audit, ok = whitening_free_psd_upper_bound(A, B, eps=eps, n_random_probes=n_random_probes)
        if not ok:
            if stats_out is not None:
                stats_out["fallback_failed"] = int(stats_out.get("fallback_failed", 0)) + 1
            raise CovarianceEnvelopeNonPSDError(f"Whitening-free covariance bound failed PSD dominance: {audit}")
        if stats_out is not None:
            stats_out["fallback_used"] = int(stats_out.get("fallback_used", 0)) + 1
        return M_env, audit

    try:
        return _STRICT_WHITENED_LOEWNER(A, B, eps=eps, n_random_probes=n_random_probes)
    except (AssertionError, np.linalg.LinAlgError) as exc:
        if stats_out is not None:
            stats_out["backstop_exception_routed"] = int(stats_out.get("backstop_exception_routed", 0)) + 1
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
    *,
    rel_eig_thr: float = SINGULAR_REL_EIG_THR_V1011,
) -> Iterator[dict[str, Any]]:
    """Temporarily install `loewner_psd_upper_envelope_v1011` on `round10_6_registration`."""
    st = stats_out if stats_out is not None else _make_psd_stats_dict()
    for k, v in _make_psd_stats_dict().items():
        st.setdefault(k, v)
    prev = r10_6.loewner_psd_upper_envelope

    def _wrapped(
        A: np.ndarray,
        B: np.ndarray,
        *,
        eps: float = 1e-12,
        n_random_probes: int = 32,
    ) -> Tuple[np.ndarray, dict[str, float]]:
        return loewner_psd_upper_envelope_v1011(
            A, B, eps=eps, n_random_probes=n_random_probes, rel_eig_thr=rel_eig_thr, stats_out=st
        )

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
    """Committed `src/` wrapper around `evaluate_exp1010_physical_anchor_shadow` with input-conditioned
    PSD routing, 12-decimal `nuisance_audit` rounding, and named abstention.

    - Preserves 100% bit-for-bit output parity on all `1,840` committed Round 10.10 `exp1010` rows
      (`0/16,014` envelope calls trigger `1e-6`, `min_eig(A)/max_eig(A) >= 5.05e-3`).
    - Routes singular/ill-conditioned clipped Bartlett score matrices identically across Python and
      Rust backends (`23/660` Python == `23/660` Rust on Part R, `0` backstop exceptions).
    - Converts any `CovarianceEnvelopeNonPSDError` into a clean universal-exit-contract `ABSTAIN`
      with `reason="ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD"`.
    """
    psd_stats = _make_psd_stats_dict()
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
            sanitize_nuisance_audit_rounding(res)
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
