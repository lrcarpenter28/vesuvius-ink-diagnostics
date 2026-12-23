"""Dev 09 - property test of the committed `loewner_psd_upper_envelope` (`0.00 CU`, seconds, no scene is built).

WHY
During the anchor replays one fold fit aborted with
    AssertionError: Loewner envelope failed M_env >= B: min_eig=-2.3187034417653988e-07, scale=1.0
raised inside the committed interval code (`round10_6_registration.loewner_psd_upper_envelope`, called from
the fit's covariance step with `eps = 1e-12`).  The crash log of that run was overwritten, so the scene is not
known; the frozen evaluator itself never raised in any battery of this review.  This script asks the question
that does not need the scene: for which INPUT MATRICES does the function raise?

WHAT IT DOES
Draws pairs of symmetric positive semi-definite 6 x 6 matrices (six fitted parameters) and calls the committed
function exactly as the first call site does (`eps = 1e-12`).  `A` plays the clipped Bartlett matrix: its
spectrum spans a chosen condition number and, optionally, has exact zeros (what clipping negative eigenvalues
produces); `B` is a well-conditioned matrix of the same scale.  Counts `AssertionError`s per configuration and
records the worst violation of `M_env >= B` measured independently of the function's own check.

It also evaluates, on the same matrices, a bound that needs no whitening and therefore no inverse square root
of an ill-conditioned matrix:  M_alt = (A + B) / 2 + |A - B| / 2 = B + (A - B)_+ ,  with |X| the matrix absolute
value.  M_alt dominates both A and B (because |X| >= X and |X| >= -X); it is the upper bound of smallest
trace and equals the committed envelope when A and B commute.  Neither bound dominates the other in general,
so quadratic forms (and therefore interval widths) can differ in either direction.  The script records how far
M_alt is from dominating (round-off only) and the ratio of its trace to the committed envelope's where the
latter did not raise.  It is offered as a fail-closed fallback for the rows where the committed function
raises, not as a replacement on rows where it succeeds (that would change frozen numbers).

The function is called untouched.  Random numbers come from the self-test namespace of the audit root (source id
900 + configuration index); the reserved root is never instantiated.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import gaal11_common as C

G = C.G
RT = G.assert_governed_runtime()

from vesuvius_lab import round10_6_registration as R6  # noqa: E402

D = 6
N_DRAWS = 2000
CONFIGS = [  # (label, log10 condition number of the nonzero spectrum of A, number of exact-zero eigenvalues of A, overall scale)
    ("well_conditioned", 2, 0, 1.0),
    ("cond_1e6", 6, 0, 1.0),
    ("cond_1e9", 9, 0, 1.0),
    ("cond_1e12", 12, 0, 1.0),
    ("one_zero_eigenvalue", 2, 1, 1.0),
    ("two_zero_eigenvalues", 2, 2, 1.0),
    ("one_zero_eigenvalue_scale_1e-2", 2, 1, 1e-2),
    ("one_zero_eigenvalue_scale_1e+3", 2, 1, 1e3),
]


def _rand_orth(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((D, D)))
    return q * np.sign(np.diag(r))


def _alt_bound(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(A + B) / 2 + |A - B| / 2: one symmetric eigendecomposition, no whitening."""
    ev, vec = np.linalg.eigh(0.5 * ((A - B) + (A - B).T))
    return 0.5 * (A + B) + 0.5 * (vec * np.abs(ev)) @ vec.T


def run_config(idx: int, label: str, log_cond: int, n_zero: int, scale: float) -> dict[str, Any]:
    rng = C.spawn_dev_rngs(C.NS11_SELFTEST, 900 + idx)["misc"]
    raised = 0
    msgs: dict[str, int] = {}
    worst_rel = 0.0
    worst_ok_rel = 0.0
    alt_worst_rel = 0.0
    trace_ratio: list[float] = []
    for _ in range(N_DRAWS):
        ua, ub = _rand_orth(rng), _rand_orth(rng)
        da = 10.0 ** (-rng.uniform(0.0, float(log_cond), size=D))
        da[0] = 1.0
        if n_zero:
            da[-n_zero:] = 0.0
        db = rng.uniform(0.05, 1.0, size=D)
        A = scale * (ua * da) @ ua.T
        B = scale * (ub * db) @ ub.T
        M_alt = _alt_bound(A, B)
        for X in (A, B):
            dX = 0.5 * ((M_alt - X) + (M_alt - X).T)
            alt_worst_rel = max(alt_worst_rel, max(0.0, -float(np.min(np.linalg.eigvalsh(dX)))) / max(scale, 1e-300))
        try:
            M, _audit = R6.loewner_psd_upper_envelope(A, B, eps=1e-12)
        except AssertionError as exc:
            raised += 1
            key = str(exc).split(":")[0][:60]
            msgs[key] = msgs.get(key, 0) + 1
            txt = str(exc)
            if "min_eig=" in txt:
                v = abs(float(txt.split("min_eig=")[1].split(",")[0]))
                worst_rel = max(worst_rel, v / max(scale, 1e-300))
            continue
        me = float(np.min(np.linalg.eigvalsh(0.5 * ((M - B) + (M - B).T))))
        worst_ok_rel = max(worst_ok_rel, max(0.0, -me) / max(scale, 1e-300))
        trace_ratio.append(float(np.trace(M_alt) / max(float(np.trace(M)), 1e-300)))
    return {
        "config": label, "log10_condition_of_nonzero_spectrum_of_A": log_cond, "exact_zero_eigenvalues_of_A": n_zero, "scale": scale, "draws": N_DRAWS,
        "assertion_errors": raised, "fraction_raising": round(raised / N_DRAWS, 4), "messages": msgs,
        "worst_violation_over_scale_when_raising": float(f"{worst_rel:.3e}"),
        "worst_violation_over_scale_when_not_raising": float(f"{worst_ok_rel:.3e}"),
        "alt_bound_worst_violation_over_scale": float(f"{alt_worst_rel:.3e}"),
        "alt_bound_trace_over_committed_trace_where_committed_did_not_raise": None if not trace_ratio else {
            "n": len(trace_ratio), "median": round(float(np.median(trace_ratio)), 4), "q95": round(float(np.quantile(trace_ratio, 0.95)), 4), "max": round(float(np.max(trace_ratio)), 4)},
        "entropy_tuple": [C.AUDIT_ROOT, C.NS11_SELFTEST, 900 + idx, 0],
    }


if __name__ == "__main__":
    rows = [run_config(i, *cfg) for i, cfg in enumerate(CONFIGS)]
    for r in rows:
        print(f"{r['config']:34s} raises {r['assertion_errors']:5d} / {r['draws']}  worst violation / scale: raising {r['worst_violation_over_scale_when_raising']:.2e}  not raising {r['worst_violation_over_scale_when_not_raising']:.2e}"
              f"  | alt bound: worst {r['alt_bound_worst_violation_over_scale']:.1e}, trace ratio {r['alt_bound_trace_over_committed_trace_where_committed_did_not_raise']}")
    body = {
        "script": "dev09_envelope_assert_reproducer", "runtime": RT,
        "function_under_test": "vesuvius_lab.round10_6_registration.loewner_psd_upper_envelope (called untouched, eps = 1e-12 as at its first call site)",
        "tolerance_in_the_function": "assert min_eig >= -1e-7 * max(largest eigenvalue of A, largest eigenvalue of B, 1.0)",
        "call_sites": "the fit's covariance step: first call outside any try block; second call inside `try ... except np.linalg.LinAlgError`, which does not catch AssertionError",
        "observed_in_a_battery": "once, in a fold fit of an abandoned half-disk split during a replay (min_eig = -2.3187e-07, scale = 1.0); never raised by the frozen evaluator in any battery of this review",
        "alternative_bound_checked": "M_alt = (A + B) / 2 + |A - B| / 2 = B + (A - B)_+ (no whitening): dominates A and B up to round-off and has the smallest trace of any upper bound; the recorded ratio is its trace over the committed envelope's",
        "seed_policy": C.seed_policy(C.NS11_SELFTEST, note="source id 900 + configuration index; role stream `misc` used as a plain generator"),
        "configs": rows,
    }
    path = C.DEV_DIR / "dev09_envelope_assert_reproducer.json"
    print(path.name, "sha256", G.write_json(path, body))
