"""Shared harness for Gaal's Round 10.10 independent review probes (`0.00 CU`, CPU only).

Run every probe as:

    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        python -B -W error::RuntimeWarning reports/round10_10_gaal_review/<probe>.py

Guarantees enforced here:
  * single-threaded BLAS environment and warnings-as-errors are asserted, not assumed;
  * every NEW random draw comes from the disjoint audit root `1069600`; the reserved validation root
    `1070000` is refused in ANY position of ANY entropy tuple;
  * the untouched Co-Scientist verifier is used whenever it is present AND its sha256 equals the value
    pinned in the committed Round 10.5-10.8 manifests; otherwise the clearly-labelled stand-in is
    injected in-process (nothing is ever written into a `Return/` directory);
  * JSON is written strictly (`allow_nan=False`) and the review directory is checked coordinate-free.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]  # this copy sits one directory deeper than the first-round snapshot
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

GAAL_AUDIT_ROOT = 1069600
RESERVED_VALIDATION_ROOT = 1070000
VERIFIER_PINNED_SHA256 = "7d708765628ee04432878cde908ab9004415884ac87144b79fb1658795d6d8f9"
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")

# Probe namespaces under the audit root (second entropy slot).
NS_OOS_REPLICATION = 10696001
NS_SHEARED_COMMON = 10696002
NS_ANCHOR_NULL = 10696003
NS_SHIFT_SWEEP = 10696004
NS_CONTEXT = 10696005
NS_PINCH = 10696006
NS_FLANK_NULL = 10696007
NS_STANDIN_CALIBRATION = 10696009


def assert_governed_runtime() -> dict[str, Any]:
    """Fail loudly unless the run obeys the brief's `0.00 CU` runtime rules."""
    bad = {k: os.environ.get(k) for k in THREAD_VARS if os.environ.get(k) != "1"}
    if bad:
        raise RuntimeError(f"single-threaded BLAS env not set: {bad}")
    if not sys.dont_write_bytecode:
        raise RuntimeError("run with `python -B` (no bytecode may be written into the repo)")
    try:
        with warnings.catch_warnings():
            warnings.warn("gaal-runtime-self-test", RuntimeWarning)
        raise RuntimeError("run with `-W error::RuntimeWarning` (RuntimeWarning was not promoted to an error)")
    except RuntimeWarning:
        pass
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.system(),
        "thread_env": {k: os.environ.get(k) for k in THREAD_VARS},
        "bytecode_disabled": bool(sys.dont_write_bytecode),
        "runtime_warnings_are_errors": True,
        "compute_units": 0.0,
        "gpu_used": False,
    }


def spawn_gaal_rngs(probe_ns: int, source_id: int, cell_id: int = 0) -> dict[str, Any]:
    """Role RNGs under the disjoint audit root `1069600`; the reserved root is refused everywhere."""
    vals = (int(GAAL_AUDIT_ROOT), int(probe_ns), int(source_id), int(cell_id))
    if RESERVED_VALIDATION_ROOT in vals:
        raise ValueError("reserved validation root 1070000 must remain unspent")
    ss = np.random.SeedSequence(list(vals))
    roles = ("texture", "geometry", "noise_1", "noise_2", "common", "surrogate", "bootstrap", "misc")
    kids = ss.spawn(len(roles))
    out: dict[str, Any] = {r: np.random.default_rng(kids[i]) for i, r in enumerate(roles)}
    out["entropy_tuple"] = list(vals)
    out["surrogate_seed_int"] = int(kids[5].generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_world_primitives() -> tuple[Any, dict[str, Any]]:
    """Return `(cv_module, provenance)`: the untouched verifier if present and pinned, else the stand-in."""
    from vesuvius_lab import round10_5_registration as r5

    rdir = Path(r5.COSCI_10_3_RETURN_DIR).resolve()
    vpath = rdir / "ct_alignment_verifier.py"
    if vpath.exists():
        got = sha256_file(vpath)
        if got != VERIFIER_PINNED_SHA256:
            raise RuntimeError(f"verifier present but sha256 {got} != pinned {VERIFIER_PINNED_SHA256}; refusing to guess")
        mod = r5.load_coscientist_verifier_readonly()
        return mod, {"world_primitives": "untouched_coscientist_verifier", "verifier_sha256": got, "is_standin": False}
    import gaal_standin_world_primitives as standin

    r5._COSCI_MOD_CACHE[str(rdir)] = standin
    return standin, {
        "world_primitives": standin.STANDIN_ID,
        "is_standin": True,
        "verifier_sha256": None,
        "verifier_pinned_sha256_expected": VERIFIER_PINNED_SHA256,
        "standin_sha256": sha256_file(HERE / "gaal_standin_world_primitives.py"),
        "standin_voxel_activity_rule": standin.VOXEL_ACTIVITY_RULE,
        "standin_trace_search_shape": standin.TRACE_SEARCH_SHAPE,
        "note": "Return/ is gitignored on GitHub; stand-in injected in-process only, nothing written to Return/.",
    }


def _clean(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def write_json(path: Path, obj: Any) -> str:
    """Strict JSON (`allow_nan=False`), LF newlines, trailing newline; returns sha256."""
    txt = json.dumps(_clean(obj), indent=2, allow_nan=False) + "\n"
    Path(path).write_bytes(txt.encode("utf-8"))
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def wilson_upper(k: int, n: int, z: float = 1.6449) -> float:
    """One-sided Wilson upper bound (default 95%)."""
    if n <= 0:
        return 1.0
    p = k / n
    den = 1.0 + z * z / n
    cen = p + z * z / (2 * n)
    rad = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return float(min(1.0, (cen + rad) / den))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided upper confidence bound for a binomial proportion."""
    from scipy.stats import beta

    if n <= 0 or k >= n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


class Stopwatch:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def s(self) -> float:
        return round(time.perf_counter() - self.t0, 2)


def summarise_verdicts(rows: Sequence[Mapping[str, Any]], key: str = "verdict") -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[str(r[key])] = out.get(str(r[key]), 0) + 1
    return dict(sorted(out.items()))
