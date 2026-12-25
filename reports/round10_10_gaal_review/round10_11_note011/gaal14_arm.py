"""The candidate arm as Note 011 runs it: every layer of Note 009, the lag test in chart coordinates, and the COMMITTED
covariance fallback of Round 10.11 in place of my shadow copy.  Nothing in `src/` or in the frozen modules is edited.

LAYERS OF ONE ROW (each can only turn a decision of the one before it into an abstention)

    exp1010   the committed evaluator
    x11       + covariance fallback with its named abstention, held-out anchor, linear-bound abstention
    x11g      + the 1.00-voxel gate                      (with noise mode `NX`: the candidate arm, Note 010 Decision 16)
    x12       x11g + the fit test of the first span guard         (failed its bar in Run C; kept as a column)
    x13       x12  + the lag test by array index                  (column of Note 009)
    x13b      x11g + the lag test by array index                  (second design; equal grids only)
    x13c      x11g + the lag test in chart coordinates            (third design; this note)

THE COVARIANCE FALLBACK
The frozen arm (`gaal12_arm`) installs its own fallback inside every call and restores the committed envelope on the
way out, so Weaver's context manager `enable_whitening_free_psd_fallback()` wrapped around a battery worker would be
overwritten inside each call.  `use_committed_psd_fallback()` instead rebinds the one name the frozen arm looks up
(`gaal12_arm._envelope_with_fallback`) to a thin adapter around the committed
`round10_11_registration.loewner_psd_upper_envelope_v1011`.  The committed function then decides everything (when to
fall back, the bound, its positive-semidefinite check with probes); the adapter only keeps the frozen arm's counters
and turns the committed exception into the one the frozen arm converts into `ABSTAIN_COVARIANCE_ENVELOPE_NON_PSD`.
On a row where the committed envelope does not raise, both fallbacks return the committed result unchanged.

THE ACCELERATOR
`accelerated(backend)` is Weaver's `enable_round10_fast_hotpaths`; `backend = "python"` runs the committed code.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np

HERE = Path(__file__).resolve().parent
N9 = HERE.parent / "round10_11_note009"
for _p in (N9, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gaal12_arm as A  # noqa: E402  (frozen)
import gaal13_lag as V2  # noqa: E402  (frozen: x13, x13b)
import gaal14_lag_uv as LU  # noqa: E402  (x13c)
import vesuvius_lab.round10_6_registration as R6  # noqa: E402
import vesuvius_lab.round10_11_registration as R11  # noqa: E402  (committed: the PSD fallback of Note 010, Decision 20)

C, G = A.C, A.G
ARM_COLS = A.ARM_COLS + V2.LAG_COLS + LU.LAGC_COLS
LAYERS = (*V2.LAYERS13, ("x13c", "x13c_verdict"))
PSD_CHOICES = ("committed_v1011", "shadow_note009")
_SHADOW_ENVELOPE = A._envelope_with_fallback
_STATE = {"psd": "shadow_note009"}


def _envelope_committed_v1011(Am: np.ndarray, Bm: np.ndarray, *, eps: float = 1e-12, n_random_probes: int = 32):
    st: dict[str, Any] = {}
    try:
        out = R11.loewner_psd_upper_envelope_v1011(Am, Bm, eps=eps, n_random_probes=n_random_probes, stats_out=st)
    except R11.CovarianceEnvelopeNonPSDError as exc:
        A.PSD_STATE["committed_raised"] += int(st.get("committed_raised", 0))
        A.PSD_STATE["fallback_failed"] += 1
        A.PSD_STATE["last_message"] = st.get("last_message")
        raise A.EnvelopeNonPSD(str(exc)[:300]) from exc
    if st.get("committed_raised"):
        A.PSD_STATE["committed_raised"] += int(st["committed_raised"])
        A.PSD_STATE["fallback_used"] += int(st.get("fallback_used", 0))
        A.PSD_STATE["last_message"] = st.get("last_message")
    return out


def use_committed_psd_fallback() -> None:
    """From here on the frozen arm's fallback is the committed `loewner_psd_upper_envelope_v1011`."""
    assert R6.loewner_psd_upper_envelope is A._FROZEN_ENVELOPE, "call this outside an evaluation: the committed envelope must be in place"
    assert R11._STRICT_WHITENED_LOEWNER is A._FROZEN_ENVELOPE, "the committed fallback and the frozen arm must wrap the same committed envelope"
    A._envelope_with_fallback = _envelope_committed_v1011
    _STATE["psd"] = "committed_v1011"


def use_shadow_psd_fallback() -> None:
    A._envelope_with_fallback = _SHADOW_ENVELOPE
    _STATE["psd"] = "shadow_note009"


def install(psd: str = "committed_v1011", *, with_index_lag_layers: bool = True) -> dict[str, Any]:
    """Install the layers in this process.  Idempotent.  The chart-lag layer goes in first, the frozen lag layer on top of it."""
    assert psd in PSD_CHOICES
    (use_committed_psd_fallback if psd == "committed_v1011" else use_shadow_psd_fallback)()
    LU.install()
    if with_index_lag_layers:
        V2.install()
    return {"psd_fallback": _STATE["psd"], "x13c": True, "x13_and_x13b": bool(with_index_lag_layers)}


@contextlib.contextmanager
def accelerated(backend: str) -> Iterator[str]:
    """Weaver's opt-in fast kernels for the duration of the block; yields the backend that was resolved."""
    if backend == "python":
        yield "python"
        return
    from vesuvius_lab.round10_registration_accel import enable_round10_fast_hotpaths

    with enable_round10_fast_hotpaths(backend=backend) as resolved:
        yield str(resolved)


def psd_in_force() -> str:
    return str(_STATE["psd"])
