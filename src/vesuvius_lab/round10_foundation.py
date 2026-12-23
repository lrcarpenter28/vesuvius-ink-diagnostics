"""Round-10 Local Integration, Control-Repair, Triangulation, Measurement & Rust-Parity Foundation.

Implements the local engineering checklist from `00_ADA_ROUND10_SIGNOFF.md` (§0, §2, §3)
and the selective-Rust (`PyO3 + maturin`) canonical-reference / `0-CU` profiling contract
from `03_ADA_RUST_ACCELERATION_NOTE.md` without modifying any locked Wave-10 module:

  1. Typed `round10.v1` handoff schema & validator (`Round10PointGridV1`, `Round10ComponentV1`,
     `Round10BundleV1`, `validate_round10_v1_bundle`, `make_synthetic_round10_v1_bundle`).
  2. Interchangeable Python/Rust backend registry, `0-CU` CPU/memory profiler
     (`profile_round10_operator`), and strict numerical + scientific decision/abstention
     parity gate (`verify_rust_vs_python_parity`).
  3. Exact integral-image integer-sum embargoed control window selector
     (`select_verified_control_windows`) — zero reflected filtering, zero clamping,
     never treating unknown pixels as negative, explicit `NO_ELIGIBLE_CONTROL` on empty pool,
     and SHA-256 verification of exported role/counts/masks.
  4. Single-pass 3D triangulated surface area & true interval arc-length integrator
     (`compute_triangulated_sheet_area_and_arc`) — pitch-invariant, zero `ds` double-counting.
  5. Conservative slice input-validity & weak-probe triage (`assess_slice_input_validity`) —
     replaces empty-to-all-ones fallback while keeping weak valid probes in shadow warning.
  6. Two-tangent all-integer-lag CT registration with true reverse surface map
     (`register_ct_all_integer_lags_with_reverse_map`) and strictly positive-weight trilinear
     contributor overlap (`compute_positive_weight_trilinear_overlap`).
  7. Stage-A v2 blinded panel renderer (`render_stage_a_v2_panel`) — hides scan-pitch clues,
     marks `(s, nu)` / `(z, nu)` cut lines on `nu = 0`, labels exact irregular `nu` offsets and
     declared aspect, and keeps ground truth completely separated from prediction titles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Literal, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vesuvius_lab.rust_accel import get_vesuvius_fast_module

BackendChoice = Literal["python", "rust", "auto"]


def _resolve_backend(backend: BackendChoice) -> Literal["python", "rust"]:
    if backend == "python":
        return "python"
    if backend == "rust":
        get_vesuvius_fast_module(required=True)
        return "rust"
    if backend == "auto":
        return "rust" if get_vesuvius_fast_module(required=False) is not None else "python"
    raise ValueError(f"Unsupported backend={backend!r}; expected 'python', 'rust', or 'auto'")

ROUND10_SCHEMA_VERSION = "round10.v1"
RATTLE_DEPENDENCY_POLICY = "MONITOR_ONLY_NO_DEPENDENCY"

RUST_PRIORITY_CANDIDATES: tuple[dict[str, str], ...] = (
    {"operator": "T10-B_trilinear_source_voxel_sharing", "priority": "Highest"},
    {"operator": "T10-B_bidirectional_3d_registration", "priority": "High"},
    {"operator": "T10-A_corridor_optimization", "priority": "High"},
    {"operator": "T10-D_component_and_event_grouping", "priority": "Medium"},
    {"operator": "T10-C_skeleton_and_morphology", "priority": "Medium"},
)

STAGE_A_V2_NU_OFFSETS: tuple[int, ...] = (-8, -6, -4, -2, -1, 0, 1, 2, 4, 6, 8)


# =============================================================================
# 1. SHARED `round10.v1` HANDOFF SCHEMA & VALIDATOR
# =============================================================================


@dataclass
class Round10PointGridV1:
    """Per-point surface representation for the shared `round10.v1` interface."""

    block_id: str
    track_id: str
    sample_id: str
    voxel_um: float
    pts_zyx: np.ndarray               # (Hz, Ws, 3) float32 native voxels ZYX
    tangent_z_zyx: np.ndarray         # (Hz, Ws, 3) float32 unit dS/dz
    tangent_s_zyx: np.ndarray         # (Hz, Ws, 3) float32 unit dS/ds
    normal_zyx: np.ndarray            # (Hz, Ws, 3) float32 oriented unit normal
    normal_sign_convention: str       # e.g. "inward_toward_scroll_center"
    transform_version: str
    delta_mid_vx: np.ndarray          # (Hz, Ws) float32
    depth_offsets_vx: np.ndarray      # (D,) float32 signed offsets
    ct_stack: np.ndarray              # (D, Hz, Ws) float32 (NaN where unsupported!)
    pred_stack: np.ndarray            # (D, Hz, Ws) float32 (NaN where unsupported!)
    acquired_mask: np.ndarray         # (Hz, Ws) bool
    valid_sheet_mask: np.ndarray      # (Hz, Ws) bool
    valid_interp_mask: np.ndarray     # (D, Hz, Ws) bool
    tissue_mask: np.ndarray           # (Hz, Ws) bool
    area_mm2: np.ndarray              # (Hz, Ws) float32 non-negative per-sample area
    source_sample_ids: np.ndarray     # (D, Hz, Ws, K) int64 packed voxel IDs (-1 where unused)
    interp_weights: np.ndarray        # (D, Hz, Ws, K) float32 strictly >0 where source_sample_ids >= 0


@dataclass
class Round10ComponentV1:
    """Per-component review & ownership record for `round10.v1`."""

    component_id: str
    track_id: str
    footprint_mask: np.ndarray        # (Hz, Ws) bool
    area_mm2: float
    neighbor_track_ids: dict[str, str | None]        # {"inner": ..., "outer": ...}
    neighbor_unknown_reasons: dict[str, str | None]  # non-empty reason whenever neighbor is None
    evidence_by_side: dict[str, dict[str, Any]]
    uncertainty_by_side: dict[str, dict[str, Any]]
    geometry_flags: list[str]
    morphology_features: dict[str, Any] | None       # Optional C features; B/D must accept None!
    exclusion_reason: str | None
    event_id: str | None
    review_disposition: str
    review_cost_sec: float
    acquisition_cost_units: float | None = None
    acquisition_cost_reason: str | None = None


@dataclass
class Round10BundleV1:
    """Versioned `round10.v1` handoff bundle shared across Commissions 10A and 10B."""

    schema_version: str
    point_grids: list[Round10PointGridV1]
    components: list[Round10ComponentV1]
    acquisition_decisions: dict[str, Any]
    review_decisions: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)


def validate_round10_v1_bundle(bundle: Round10BundleV1) -> list[str]:
    """Validate all invariants of `round10.v1`; returns list of violation messages (empty = PASS)."""
    errs: list[str] = []
    if bundle.schema_version != ROUND10_SCHEMA_VERSION:
        errs.append(f"Expected schema_version={ROUND10_SCHEMA_VERSION!r}, got {bundle.schema_version!r}")

    track_ids: set[str] = set()
    for pg in bundle.point_grids:
        track_ids.add(pg.track_id)
        if pg.voxel_um <= 0.0 or not math.isfinite(pg.voxel_um):
            errs.append(f"{pg.track_id}: invalid voxel_um={pg.voxel_um}")
        if pg.pts_zyx.ndim != 3 or pg.pts_zyx.shape[2] != 3:
            errs.append(f"{pg.track_id}: pts_zyx must have shape (Hz, Ws, 3)")
            continue
        hz, ws = pg.pts_zyx.shape[:2]
        d_len = int(pg.depth_offsets_vx.shape[0])
        if pg.ct_stack.shape != (d_len, hz, ws) or pg.pred_stack.shape != (d_len, hz, ws):
            errs.append(f"{pg.track_id}: stack shape mismatch")
        if pg.valid_interp_mask.shape != (d_len, hz, ws):
            errs.append(f"{pg.track_id}: valid_interp_mask shape mismatch")
        if pg.area_mm2.shape != (hz, ws) or np.any(pg.area_mm2[pg.valid_sheet_mask] < 0.0):
            errs.append(f"{pg.track_id}: invalid area_mm2")

        # Unit-normal check on valid sheet points
        if np.any(pg.valid_sheet_mask):
            n_norm = np.linalg.norm(pg.normal_zyx[pg.valid_sheet_mask], axis=-1)
            if not np.allclose(n_norm, 1.0, atol=1e-3):
                errs.append(f"{pg.track_id}: non-unit normals on valid_sheet_mask")

        # Strict missing-data guard: never encode unsupported voxels as measured zeros!
        uninterp = ~pg.valid_interp_mask
        if np.any(uninterp):
            if np.any(np.isfinite(pg.ct_stack[uninterp])):
                errs.append(f"{pg.track_id}: ct_stack contains finite value on unsupported pixels (must be NaN)")
            if np.any(np.isfinite(pg.pred_stack[uninterp])):
                errs.append(f"{pg.track_id}: pred_stack contains finite value on unsupported pixels (must be NaN)")

        # Strictly positive interpolation weights for active source IDs
        used_src = pg.source_sample_ids >= 0
        if np.any(used_src) and np.any(pg.interp_weights[used_src] <= 0.0):
            errs.append(f"{pg.track_id}: non-positive interp_weight on active source_sample_id")

    for comp in bundle.components:
        if comp.track_id not in track_ids:
            errs.append(f"{comp.component_id}: references unknown track_id={comp.track_id!r}")
        if comp.area_mm2 < 0.0 or not math.isfinite(comp.area_mm2):
            errs.append(f"{comp.component_id}: invalid area_mm2={comp.area_mm2}")
        for side in ("inner", "outer"):
            if side not in comp.neighbor_track_ids:
                errs.append(f"{comp.component_id}: missing side {side!r} in neighbor_track_ids")
            elif comp.neighbor_track_ids[side] is None:
                reason = comp.neighbor_unknown_reasons.get(side)
                if not reason or not str(reason).strip():
                    errs.append(f"{comp.component_id}: null neighbor on {side!r} missing non-empty reason")
        if comp.acquisition_cost_units is None and (not comp.acquisition_cost_reason or not comp.acquisition_cost_reason.strip()):
            errs.append(f"{comp.component_id}: null acquisition_cost_units requires explicit reason")

    if not isinstance(bundle.acquisition_decisions, Mapping) or not isinstance(bundle.review_decisions, Mapping):
        errs.append("acquisition_decisions and review_decisions must be separate mappings")
    return errs


def make_synthetic_round10_v1_bundle(seed: int = 42) -> Round10BundleV1:
    """Create a minimal deterministic validated `round10.v1` synthetic bundle for 10A/10B integration tests."""
    rng = np.random.default_rng(int(seed))
    hz, ws = 16, 20
    depths = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    d_len = depths.size
    zz, ss = np.meshgrid(np.arange(hz, dtype=np.float32), np.arange(ws, dtype=np.float32), indexing="ij")

    grids: list[Round10PointGridV1] = []
    for ti, y_off in enumerate((20.0, 26.0)):
        pts = np.stack([zz, np.full_like(zz, y_off), ss], axis=-1).astype(np.float32)
        tz = np.zeros_like(pts)
        tz[..., 0] = 1.0
        ts = np.zeros_like(pts)
        ts[..., 2] = 1.0
        nrm = np.zeros_like(pts)
        nrm[..., 1] = 1.0

        acq = np.ones((hz, ws), dtype=bool)
        acq[-2:, -3:] = False
        valid_sheet = acq.copy()
        tissue = acq.copy()
        valid_interp = np.broadcast_to(acq[None, :, :], (d_len, hz, ws)).copy()

        ct_st = rng.uniform(60.0, 140.0, size=(d_len, hz, ws)).astype(np.float32)
        pr_st = rng.uniform(0.01, 0.40, size=(d_len, hz, ws)).astype(np.float32)
        ct_st[~valid_interp] = np.nan
        pr_st[~valid_interp] = np.nan

        src_ids = np.full((d_len, hz, ws, 2), -1, dtype=np.int64)
        src_wts = np.zeros((d_len, hz, ws, 2), dtype=np.float32)
        src_ids[valid_interp, 0] = np.arange(int(valid_interp.sum()), dtype=np.int64) + ti * 100000
        src_wts[valid_interp, 0] = 1.0

        area_mm2 = np.full((hz, ws), (8.64 / 1000.0) ** 2, dtype=np.float32)
        area_mm2[~valid_sheet] = 0.0

        grids.append(
            Round10PointGridV1(
                block_id="SYN_BLK_01",
                track_id=f"TRK_{ti:02d}",
                sample_id=f"SMP_{ti:02d}",
                voxel_um=8.64,
                pts_zyx=pts,
                tangent_z_zyx=tz,
                tangent_s_zyx=ts,
                normal_zyx=nrm,
                normal_sign_convention="positive_y_toward_inner_wrap",
                transform_version="synthetic_flat_v1",
                delta_mid_vx=np.zeros((hz, ws), dtype=np.float32),
                depth_offsets_vx=depths,
                ct_stack=ct_st,
                pred_stack=pr_st,
                acquired_mask=acq,
                valid_sheet_mask=valid_sheet,
                valid_interp_mask=valid_interp,
                tissue_mask=tissue,
                area_mm2=area_mm2,
                source_sample_ids=src_ids,
                interp_weights=src_wts,
            )
        )

    fp = np.zeros((hz, ws), dtype=bool)
    fp[4:10, 5:12] = True
    comps = [
        Round10ComponentV1(
            component_id="CMP_00",
            track_id="TRK_00",
            footprint_mask=fp,
            area_mm2=float(np.sum(fp) * (8.64 / 1000.0) ** 2),
            neighbor_track_ids={"inner": "TRK_01", "outer": None},
            neighbor_unknown_reasons={"inner": None, "outer": "TERMINAL_TRACK_UNINDEXED_OUTER"},
            evidence_by_side={"inner": {"euclidean_sep_um": 51.84}, "outer": {"status": "UNKNOWN"}},
            uncertainty_by_side={"inner": {"ct_reg_identifiable": True}, "outer": {"reason": "NO_INDEXED_TRACK"}},
            geometry_flags=["TERMINAL_TRACK"],
            morphology_features=None,  # explicit test: B/D must accept optional C=None!
            exclusion_reason=None,
            event_id="EVT_00",
            review_disposition="UNRESOLVED_OUTER_INTERFACE",
            review_cost_sec=20.0,
            acquisition_cost_units=None,
            acquisition_cost_reason="LOCAL_ZERO_CLOUD_CU_SYNTHETIC",
        )
    ]
    return Round10BundleV1(
        schema_version=ROUND10_SCHEMA_VERSION,
        point_grids=grids,
        components=comps,
        acquisition_decisions={"planner": "synthetic_v1", "active_skips_enabled": False},
        review_decisions={"budget_sec": 120.0, "hard_veto_enabled": False},
        provenance={"seed": int(seed), "rattle_policy": RATTLE_DEPENDENCY_POLICY},
    )


# =============================================================================
# 2. SELECTIVE RUST (`PyO3 + maturin`) PROFILING & PARITY HARNESS (`0 CU`)
# =============================================================================


@dataclass(frozen=True)
class OperatorProfileMetrics:
    """Reproducible local 0-CU CPU/memory benchmark record for Python vs. Rust evaluation."""

    operator_name: str
    backend: Literal["python", "rust"]
    wall_ms: float
    cpu_ms: float
    peak_tracemalloc_bytes: int
    n_items: int
    items_per_sec: float


def profile_round10_operator(
    operator_name: str,
    fn: Callable[..., Any],
    *args: Any,
    backend: Literal["python", "rust"] = "python",
    n_items: int = 1,
    **kwargs: Any,
) -> tuple[Any, OperatorProfileMetrics]:
    """Profile one Round-10 operator locally at 0 CU (wall-clock, CPU time, peak traced RAM).

    Forwards `backend` into `fn` automatically when `fn` accepts a `backend` keyword parameter
    (or `**kwargs`), ensuring Python-vs-Rust benchmarks always execute the declared backend.
    """
    call_kwargs = dict(kwargs)
    try:
        sig = inspect.signature(fn)
        accepts_backend = "backend" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_backend = False
    if accepts_backend:
        call_kwargs["backend"] = backend

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    result = fn(*args, **call_kwargs)
    dt_wall_s = max(time.perf_counter() - t_wall0, 1e-9)
    dt_cpu_s = max(time.process_time() - t_cpu0, 0.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    metrics = OperatorProfileMetrics(
        operator_name=str(operator_name),
        backend=backend,
        wall_ms=round(dt_wall_s * 1000.0, 4),
        cpu_ms=round(dt_cpu_s * 1000.0, 4),
        peak_tracemalloc_bytes=int(peak_bytes),
        n_items=int(max(1, n_items)),
        items_per_sec=round(float(max(1, n_items)) / dt_wall_s, 2),
    )
    return result, metrics


def verify_rust_vs_python_parity(
    py_out: Mapping[str, Any],
    rs_out: Mapping[str, Any],
    *,
    decision_keys: Sequence[str] = ("status", "review_disposition", "event_id", "identifiable"),
    abstention_keys: Sequence[str] = ("abstention_reason", "exclusion_reason", "reason", "warning_flags"),
    rtol: float = 1e-5,
    atol: float = 1e-6,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Enforce Ada's acceptance gate: numerical parity AND exact identical scientific decisions/abstentions."""
    mismatches: list[str] = []
    max_abs_diff = 0.0

    py_keys = set(py_out.keys())
    rs_keys = set(rs_out.keys())
    if py_keys != rs_keys:
        mismatches.append(f"Key mismatch: py_only={sorted(py_keys - rs_keys)} rs_only={sorted(rs_keys - py_keys)}")

    strict_discrete = set(decision_keys) | set(abstention_keys)
    for k in sorted(py_keys & rs_keys):
        v_py, v_rs = py_out[k], rs_out[k]
        if k in strict_discrete or isinstance(v_py, (str, bool, type(None))) or isinstance(v_rs, (str, bool, type(None))):
            if v_py != v_rs:
                mismatches.append(f"Discrete/decision divergence on {k!r}: python={v_py!r} != rust={v_rs!r}")
        elif isinstance(v_py, np.ndarray) or isinstance(v_rs, np.ndarray):
            a_py = np.asarray(v_py)
            a_rs = np.asarray(v_rs)
            if a_py.shape != a_rs.shape:
                mismatches.append(f"Array shape mismatch on {k!r}: {a_py.shape} vs {a_rs.shape}")
            elif np.issubdtype(a_py.dtype, np.floating) or np.issubdtype(a_rs.dtype, np.floating):
                if not np.allclose(a_py, a_rs, rtol=rtol, atol=atol, equal_nan=True):
                    fin = np.isfinite(a_py) & np.isfinite(a_rs)
                    md = float(np.max(np.abs(a_py[fin] - a_rs[fin]))) if np.any(fin) else float("inf")
                    mismatches.append(f"Float array divergence on {k!r}: max_abs_diff={md:.3e}")
                else:
                    fin = np.isfinite(a_py) & np.isfinite(a_rs)
                    if np.any(fin):
                        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(a_py[fin] - a_rs[fin]))))
            elif not np.array_equal(a_py, a_rs):
                mismatches.append(f"Discrete array mismatch on {k!r}")
        elif isinstance(v_py, Mapping) and isinstance(v_rs, Mapping):
            sub = verify_rust_vs_python_parity(
                v_py,
                v_rs,
                decision_keys=decision_keys,
                abstention_keys=abstention_keys,
                rtol=rtol,
                atol=atol,
                raise_on_fail=False,
            )
            max_abs_diff = max(max_abs_diff, float(sub["max_abs_diff"]))
            for msg in sub["mismatches"]:
                mismatches.append(f"{k}.{msg}")
        elif isinstance(v_py, (int, float)) and isinstance(v_rs, (int, float)):
            if math.isnan(float(v_py)) and math.isnan(float(v_rs)):
                continue
            diff = abs(float(v_py) - float(v_rs))
            max_abs_diff = max(max_abs_diff, diff)
            if not math.isclose(float(v_py), float(v_rs), rel_tol=rtol, abs_tol=atol):
                mismatches.append(f"Scalar divergence on {k!r}: python={v_py} vs rust={v_rs} (diff={diff:.3e})")
        elif v_py != v_rs:
            mismatches.append(f"Value divergence on {k!r}: python={v_py!r} != rust={v_rs!r}")

    report = {
        "passed": len(mismatches) == 0,
        "max_abs_diff": max_abs_diff,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
    }
    if raise_on_fail and mismatches:
        raise AssertionError(f"Rust-vs-Python parity failed ({len(mismatches)} issues): {mismatches}")
    return report


# =============================================================================
# 3. EXACT INTEGER-SUM EMBARGOED CONTROL SELECTOR (`Ada §3.1 L50`)
# =============================================================================


@dataclass(frozen=True)
class ControlWindowCandidate:
    role: Literal["positive", "negative"]
    r0: int
    c0: int
    side_px: int
    central_side_px: int
    eval_count: int
    ink_count: int
    central_eval_count: int
    central_ink_count: int
    eval_frac: float
    ink_frac_of_eval: float
    artifact_verified: bool | None
    verification_sha256: str


@dataclass(frozen=True)
class ControlWindowSelectionResult:
    status: Literal["OK", "NO_ELIGIBLE_CONTROL"]
    role: Literal["positive", "negative"]
    n_inbounds_windows: int
    n_eligible: int
    selected: ControlWindowCandidate | None
    reason: str


def _integral_sum_2d(binary_u8: np.ndarray, win: int) -> np.ndarray:
    """Exact integer-sum 2D sliding window over strictly in-bounds top-left indices `(r0, c0)`."""
    arr = np.asarray(binary_u8, dtype=np.int64)
    h, w = arr.shape
    if win <= 0 or win > h or win > w:
        return np.zeros((0, 0), dtype=np.int64)
    ii = np.zeros((h + 1, w + 1), dtype=np.int64)
    ii[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return ii[win:, win:] - ii[:-win, win:] - ii[win:, :-win] + ii[:-win, :-win]


def _boxes_violate_xy_embargo(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    embargo_px: int,
) -> bool:
    """Return True if full footprint boxes `(r0, c0, r1, c1)` have XY gap strictly `< embargo_px`."""
    ar0, ac0, ar1, ac1 = box_a
    br0, bc0, br1, bc1 = box_b
    gap_r = max(br0 - ar1, ar0 - br1)
    gap_c = max(bc0 - ac1, ac0 - bc1)
    return max(gap_r, gap_c) < int(embargo_px)


def select_verified_control_windows(
    eval_mask: np.ndarray,
    ink_mask: np.ndarray,
    *,
    role: Literal["positive", "negative"],
    side_px: int,
    central_side_px: int | None = None,
    min_eval_frac: float = 0.95,
    min_central_ink_frac: float = 0.05,
    min_positive_ink_px: int = 1,
    excluded_boxes_r0c0r1c1: Sequence[tuple[int, int, int, int]] = (),
    embargo_px: int = 256,
    largest_patch_xy: int = 256,
    artifact_verified: bool | None = None,
) -> ControlWindowSelectionResult:
    """Exact integral-image control selector enforcing zero-ink negative checks, full central coverage, and XY embargo.

    Fixes `local_replay_wave10_targets.py:2292`:
      - Strictly in-bounds enumeration (zero reflected filtering, zero post-hoc clamping).
      - Unknown pixels (`~eval_mask`) are NEVER counted as negative.
      - Negative role requires exact `ink_count == 0` on the entire crop AND `100%` central-box `eval_mask`.
      - Empty eligible pool returns explicit `status = "NO_ELIGIBLE_CONTROL"` (never index-0 fallback).
      - Re-verifies exported crop masks directly and hashes `(role, shape, eval_count, ink_count, mask_bytes)`.
    """
    ev = np.asarray(eval_mask, dtype=bool)
    ink = np.asarray(ink_mask, dtype=bool)
    if ev.ndim != 2 or ev.shape != ink.shape:
        raise ValueError(f"eval_mask {ev.shape} and ink_mask {ink.shape} must be matching 2D arrays")

    h, w = ev.shape
    s = int(side_px)
    c_side = int(central_side_px) if central_side_px is not None else max(1, s // 2)
    if c_side > s or c_side <= 0:
        raise ValueError(f"central_side_px={c_side} must be in [1, {s}]")
    if s > h or s > w:
        return ControlWindowSelectionResult("NO_ELIGIBLE_CONTROL", role, 0, 0, None, "CROP_LARGER_THAN_SURFACE")

    # Treat any labeled ink pixel as positive regardless of eval_mask; never count ~ev as negative!
    ev_sum = _integral_sum_2d(ev, s)
    ink_sum = _integral_sum_2d(ink, s)
    nr, nc = ev_sum.shape
    n_inbounds = int(nr * nc)

    # Central box offset inside each s x s window
    c_off = (s - c_side) // 2
    ev_cen_all = _integral_sum_2d(ev, c_side)
    ink_cen_all = _integral_sum_2d(ink, c_side)
    ev_cen = ev_cen_all[c_off : c_off + nr, c_off : c_off + nc]
    ink_cen = ink_cen_all[c_off : c_off + nr, c_off : c_off + nc]

    crop_area = s * s
    cen_area = c_side * c_side
    min_eval_px = int(math.ceil(float(min_eval_frac) * float(crop_area) - 1e-12))

    eligible = (ev_sum >= min_eval_px) & (ev_cen == cen_area)
    if role == "negative":
        eligible &= (ink_sum == 0)
    elif role == "positive":
        min_cen_ink = int(math.ceil(float(min_central_ink_frac) * float(cen_area) - 1e-12))
        eligible &= (ink_sum >= int(min_positive_ink_px)) & (ink_cen >= min_cen_ink)
    else:
        raise ValueError(f"Unsupported role={role!r}")

    eff_embargo = max(int(embargo_px), int(largest_patch_xy))
    if excluded_boxes_r0c0r1c1 and np.any(eligible):
        cand_rc = np.argwhere(eligible)
        for r0_i, c0_i in cand_rc:
            box = (int(r0_i), int(c0_i), int(r0_i) + s, int(c0_i) + s)
            if any(_boxes_violate_xy_embargo(box, ex, eff_embargo) for ex in excluded_boxes_r0c0r1c1):
                eligible[int(r0_i), int(c0_i)] = False

    n_elig = int(np.sum(eligible))
    if n_elig == 0:
        return ControlWindowSelectionResult(
            status="NO_ELIGIBLE_CONTROL",
            role=role,
            n_inbounds_windows=n_inbounds,
            n_eligible=0,
            selected=None,
            reason=f"EMPTY_ELIGIBLE_POOL_FOR_{role.upper()}_ROLE",
        )

    # Deterministic tie-breaking: highest primary score, then smallest (r0, c0)
    cand_rc = np.argwhere(eligible)
    if role == "negative":
        scores = ev_sum[cand_rc[:, 0], cand_rc[:, 1]]
    else:
        scores = ink_cen[cand_rc[:, 0], cand_rc[:, 1]]
    order = np.lexsort((cand_rc[:, 1], cand_rc[:, 0], -scores))
    best_r0, best_c0 = int(cand_rc[order[0], 0]), int(cand_rc[order[0], 1])

    # Independent re-verification on the exact exported crop slices!
    ev_crop = np.ascontiguousarray(ev[best_r0 : best_r0 + s, best_c0 : best_c0 + s])
    ink_crop = np.ascontiguousarray(ink[best_r0 : best_r0 + s, best_c0 : best_c0 + s])
    ev_cen_crop = ev_crop[c_off : c_off + c_side, c_off : c_off + c_side]
    ink_cen_crop = ink_crop[c_off : c_off + c_side, c_off : c_off + c_side]

    act_eval = int(np.sum(ev_crop))
    act_ink = int(np.sum(ink_crop))
    act_cen_eval = int(np.sum(ev_cen_crop))
    act_cen_ink = int(np.sum(ink_cen_crop))
    assert act_eval >= min_eval_px and act_cen_eval == cen_area
    if role == "negative":
        assert act_ink == 0 and act_cen_ink == 0

    h_obj = hashlib.sha256()
    h_obj.update(f"role={role}|r0={best_r0}|c0={best_c0}|s={s}|ev={act_eval}|ink={act_ink}|art={artifact_verified}".encode())
    h_obj.update(ev_crop.tobytes())
    h_obj.update(ink_crop.tobytes())

    cand = ControlWindowCandidate(
        role=role,
        r0=best_r0,
        c0=best_c0,
        side_px=s,
        central_side_px=c_side,
        eval_count=act_eval,
        ink_count=act_ink,
        central_eval_count=act_cen_eval,
        central_ink_count=act_cen_ink,
        eval_frac=round(act_eval / float(crop_area), 6),
        ink_frac_of_eval=round(act_ink / float(max(act_eval, 1)), 6),
        artifact_verified=artifact_verified,
        verification_sha256=h_obj.hexdigest(),
    )
    return ControlWindowSelectionResult(
        status="OK",
        role=role,
        n_inbounds_windows=n_inbounds,
        n_eligible=n_elig,
        selected=cand,
        reason="SELECTED_AND_HASH_VERIFIED",
    )


# =============================================================================
# 4. PITCH-INVARIANT TRIANGULATED 3D SURFACE AREA & INTERVAL ARC (`Ada §2 L43`)
# =============================================================================


def compute_triangulated_sheet_area_and_arc(
    pts_zyx: np.ndarray,
    *,
    voxel_um: float,
    valid_mask: np.ndarray | None = None,
    backend: BackendChoice = "python",
) -> dict[str, Any]:
    """Integrate actual adjacent segment intervals (`N - 1`) and two-triangle-per-quad 3D area (single `ds` pass).

    Fixes `L 327 + L 1406` (`actual_ds_vx` double-counting) and `L 455` (counting samples instead of intervals).
    """
    pts = np.asarray(pts_zyx, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[2] != 3:
        raise ValueError(f"pts_zyx must be (Hz, Ws, 3), got {pts.shape}")
    hz, ws, _ = pts.shape
    dx_mm = float(voxel_um) / 1000.0
    vm = np.ones((hz, ws), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if vm.shape != (hz, ws):
        raise ValueError(f"valid_mask shape {vm.shape} != {(hz, ws)}")

    if _resolve_backend(backend) == "rust":
        mod = get_vesuvius_fast_module(required=True)
        assert mod is not None
        return dict(
            mod.compute_triangulated_sheet_area_and_arc_f64(
                np.ascontiguousarray(pts, dtype=np.float64),
                np.ascontiguousarray(vm, dtype=bool),
                float(voxel_um),
            )
        )

    # Actual adjacent Euclidean arc-length intervals (N - 1 intervals!)
    if ws >= 2:
        seg_s = np.linalg.norm(pts[:, 1:, :] - pts[:, :-1, :], axis=-1) * dx_mm
        seg_s_valid = vm[:, 1:] & vm[:, :-1]
        row_arc_mm = np.sum(np.where(seg_s_valid, seg_s, 0.0), axis=1)
        valid_rows = np.any(seg_s_valid, axis=1)
        median_arc_mm = float(np.median(row_arc_mm[valid_rows])) if np.any(valid_rows) else 0.0
        mean_arc_mm = float(np.mean(row_arc_mm[valid_rows])) if np.any(valid_rows) else 0.0
    else:
        median_arc_mm = 0.0
        mean_arc_mm = 0.0

    # Two-triangle triangulation per valid 4-corner quad cell
    if hz >= 2 and ws >= 2:
        p00 = pts[:-1, :-1, :]
        p01 = pts[:-1, 1:, :]
        p10 = pts[1:, :-1, :]
        p11 = pts[1:, 1:, :]
        cell_valid = vm[:-1, :-1] & vm[:-1, 1:] & vm[1:, :-1] & vm[1:, 1:]
        a1 = 0.5 * np.linalg.norm(np.cross(p01 - p00, p11 - p00), axis=-1)
        a2 = 0.5 * np.linalg.norm(np.cross(p11 - p00, p10 - p00), axis=-1)
        cell_area_mm2 = np.where(cell_valid, (a1 + a2) * (dx_mm * dx_mm), 0.0)
        tri_area_mm2 = float(np.sum(cell_area_mm2))
        tri_area_cm2 = tri_area_mm2 / 100.0
        n_valid_cells = int(np.sum(cell_valid))
    else:
        tri_area_mm2 = 0.0
        tri_area_cm2 = 0.0
        n_valid_cells = 0

    return {
        "n_z_intervals": max(0, hz - 1),
        "n_s_intervals": max(0, ws - 1),
        "n_valid_quad_cells": n_valid_cells,
        "median_arc_length_mm": round(median_arc_mm, 6),
        "mean_arc_length_mm": round(mean_arc_mm, 6),
        "triangulated_track_area_mm2": round(tri_area_mm2, 6),
        "triangulated_track_area_cm2": round(tri_area_cm2, 6),
    }


# =============================================================================
# 5. CONSERVATIVE SLICE INPUT-VALIDITY & PROBE TRIAGE (`Ada §3.4 L53`)
# =============================================================================


def assess_slice_input_validity(
    slice_2d: np.ndarray,
    *,
    probe_micro_scores: Sequence[float] | None = None,
    weak_probe_thr: float = 0.01,
    fg_min_val: float = 1.0,
) -> dict[str, Any]:
    """Conservative input triage replacing `G 313`'s empty-to-all-ones fallback.

    Never converts an all-zero slice into foreground=1 or intactness=1.0, and never
    authorizes active scientific skipping from a weak valid probe alone.
    """
    arr = np.asarray(slice_2d, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {
            "status": "INVALID_NONFINITE",
            "valid_for_planning": False,
            "authorize_active_skip": False,
            "foreground_frac": 0.0,
            "intactness_score": None,
            "reason": "EMPTY_OR_NONFINITE_INPUT_SLICE",
        }
    max_val = float(np.max(arr))
    fg = arr > float(fg_min_val)
    fg_frac = float(np.mean(fg))
    if max_val <= 0.0 or not np.any(fg):
        return {
            "status": "EMPTY_ZERO_INPUT",
            "valid_for_planning": False,
            "authorize_active_skip": False,
            "foreground_frac": 0.0,
            "intactness_score": None,
            "reason": "ALL_ZERO_SLICE_NO_FOREGROUND",
        }

    if probe_micro_scores is not None:
        scores = [float(x) for x in probe_micro_scores]
        max_p = max(scores) if scores else 0.0
        if max_p <= 0.0:
            return {
                "status": "WEAK_PROBE_SHADOW_WARNING",
                "valid_for_planning": True,
                "authorize_active_skip": False,
                "foreground_frac": round(fg_frac, 6),
                "max_probe_micro": 0.0,
                "reason": "ALL_PROBES_ZERO_ON_NONEMPTY_SLICE_SHADOW_ONLY",
            }
        if max_p <= float(weak_probe_thr):
            return {
                "status": "WEAK_PROBE_SHADOW_WARNING",
                "valid_for_planning": True,
                "authorize_active_skip": False,
                "foreground_frac": round(fg_frac, 6),
                "max_probe_micro": round(max_p, 6),
                "reason": "WEAK_VALID_PROBE_SHADOW_WARNING_NO_ACTIVE_SKIP",
            }

    return {
        "status": "VALID_TISSUE",
        "valid_for_planning": True,
        "authorize_active_skip": False,
        "foreground_frac": round(fg_frac, 6),
        "reason": "NONEMPTY_VALID_INPUT",
    }


# =============================================================================
# 6. ALL-INTEGER-LAG CT REGISTRATION (TRUE REVERSE MAP) & POSITIVE-WEIGHT OVERLAP
# =============================================================================


def _best_integer_lag_ncc(
    src: np.ndarray,
    m_src: np.ndarray,
    ref: np.ndarray,
    m_ref: np.ndarray,
    *,
    max_lag_px: int,
    min_joint_px: int = 64,
    second_peak_min_dist_px: float = 3.0,
    backend: BackendChoice = "python",
) -> dict[str, Any]:
    """Exhaustive integer-lag masked NCC including `(0, 0)` and all even/odd lags + ambiguity margin."""
    a = np.asarray(src, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    ma = np.asarray(m_src, dtype=bool)
    mb = np.asarray(m_ref, dtype=bool)
    if _resolve_backend(backend) == "rust":
        mod = get_vesuvius_fast_module(required=True)
        assert mod is not None
        return dict(
            mod.best_integer_lag_ncc_f64(
                np.ascontiguousarray(a, dtype=np.float64),
                np.ascontiguousarray(ma, dtype=bool),
                np.ascontiguousarray(b, dtype=np.float64),
                np.ascontiguousarray(mb, dtype=bool),
                int(max_lag_px),
                int(min_joint_px),
                float(second_peak_min_dist_px),
            )
        )
    h, w = a.shape
    rad = int(max_lag_px)
    ncc_grid = np.full((2 * rad + 1, 2 * rad + 1), np.nan, dtype=np.float64)

    for dy in range(-rad, rad + 1):
        y0_s, y1_s = max(0, -dy), min(h, h - dy)
        y0_r, y1_r = max(0, dy), min(h, h + dy)
        if y1_s - y0_s < max(4, h // 2):
            continue
        for dx in range(-rad, rad + 1):
            x0_s, x1_s = max(0, -dx), min(w, w - dx)
            x0_r, x1_r = max(0, dx), min(w, w + dx)
            if x1_s - x0_s < max(4, w // 2):
                continue
            jm = ma[y0_s:y1_s, x0_s:x1_s] & mb[y0_r:y1_r, x0_r:x1_r]
            if int(np.sum(jm)) < int(min_joint_px):
                continue
            va = a[y0_s:y1_s, x0_s:x1_s][jm]
            vb = b[y0_r:y1_r, x0_r:x1_r][jm]
            sa, sb = float(np.std(va)), float(np.std(vb))
            if sa < 1e-5 or sb < 1e-5:
                continue
            r = float(np.mean((va - np.mean(va)) * (vb - np.mean(vb))) / (sa * sb))
            ncc_grid[dy + rad, dx + rad] = r

    if not np.any(np.isfinite(ncc_grid)):
        return {"best_lag": None, "best_ncc": None, "zero_lag_ncc": None, "second_peak_ncc": None, "peak_margin": None}

    ncc_grid = np.round(ncc_grid, 12)
    flat_best = int(np.nanargmax(ncc_grid))
    by, bx = divmod(flat_best, 2 * rad + 1)
    best_dy, best_dx = by - rad, bx - rad
    best_r = float(ncc_grid[by, bx])
    zero_r = float(ncc_grid[rad, rad]) if np.isfinite(ncc_grid[rad, rad]) else None

    # Find strongest competing peak at distance >= second_peak_min_dist_px (catches periodic fibers!)
    gy, gx = np.meshgrid(np.arange(-rad, rad + 1), np.arange(-rad, rad + 1), indexing="ij")
    far = np.hypot(gy - best_dy, gx - best_dx) >= float(second_peak_min_dist_px)
    far_vals = ncc_grid[far & np.isfinite(ncc_grid)]
    second_r = float(np.max(far_vals)) if far_vals.size > 0 else None
    margin = (best_r - second_r) if second_r is not None else None
    return {
        "best_lag": [int(best_dy), int(best_dx)],
        "best_ncc": round(best_r, 6),
        "zero_lag_ncc": round(zero_r, 6) if zero_r is not None else None,
        "second_peak_ncc": round(second_r, 6) if second_r is not None else None,
        "peak_margin": round(margin, 6) if margin is not None else None,
    }


def register_ct_all_integer_lags_with_reverse_map(
    ct_a: np.ndarray,
    mask_a: np.ndarray,
    ct_b_on_a: np.ndarray | None,
    mask_b_on_a: np.ndarray | None,
    *,
    ct_b_native: np.ndarray | None = None,
    mask_b_native: np.ndarray | None = None,
    ct_a_on_b: np.ndarray | None = None,
    mask_a_on_b: np.ndarray | None = None,
    max_lag_px: int = 8,
    min_identifiable_ncc: float = 0.15,
    min_peak_margin: float = 0.05,
    max_cycle_err_px: float = 2.0,
    backend: BackendChoice = "python",
) -> dict[str, Any]:
    """All-integer-lag CT-only registration using an independent reverse surface map (never swapped-array tautology)."""
    resolved = _resolve_backend(backend)
    if ct_b_on_a is None or mask_b_on_a is None or int(np.sum(mask_b_on_a)) == 0:
        return {
            "status": "UNRESOLVED_MISSING_SIDE",
            "identifiable": False,
            "abstention_reason": "MISSING_NEIGHBOR_SURFACE",
            "lag_ab_px": None,
            "lag_ba_px": None,
            "ct_ncc_ab": None,
            "ct_ncc_ba": None,
            "cycle_err_px": None,
        }

    fwd = _best_integer_lag_ncc(ct_a, mask_a, ct_b_on_a, mask_b_on_a, max_lag_px=max_lag_px, backend=resolved)
    if fwd["best_lag"] is None:
        return {
            "status": "UNRESOLVED_INSUFFICIENT_SUPPORT",
            "identifiable": False,
            "abstention_reason": "INSUFFICIENT_JOINT_CT_SUPPORT",
            "lag_ab_px": None,
            "lag_ba_px": None,
            "ct_ncc_ab": None,
            "ct_ncc_ba": None,
            "cycle_err_px": None,
        }

    # True reverse map constructed independently on surface B's native grid (if supplied)
    if ct_b_native is not None and mask_b_native is not None and ct_a_on_b is not None and mask_a_on_b is not None:
        rev = _best_integer_lag_ncc(
            ct_b_native, mask_b_native, ct_a_on_b, mask_a_on_b, max_lag_px=max_lag_px, backend=resolved
        )
        reverse_mode = "INDEPENDENT_SURFACE_B_REVERSE_MAP"
    else:
        rev = {"best_lag": None, "best_ncc": None, "peak_margin": None}
        reverse_mode = "REVERSE_SURFACE_NOT_PROVIDED"

    cycle_err: float | None = None
    if rev["best_lag"] is not None:
        cycle_err = round(float(math.hypot(fwd["best_lag"][0] + rev["best_lag"][0], fwd["best_lag"][1] + rev["best_lag"][1])), 4)

    reasons: list[str] = []
    if float(fwd["best_ncc"]) < float(min_identifiable_ncc):
        reasons.append("WEAK_CT_CORRELATION")
    if fwd["peak_margin"] is not None and float(fwd["peak_margin"]) < float(min_peak_margin):
        reasons.append("PERIODIC_OR_AMBIGUOUS_CT_PEAK")
    if cycle_err is not None and cycle_err > float(max_cycle_err_px):
        reasons.append("REVERSE_CYCLE_INCONSISTENT")
    if reverse_mode == "REVERSE_SURFACE_NOT_PROVIDED":
        reasons.append("REVERSE_MAP_UNVERIFIED")

    identifiable = len(reasons) == 0
    return {
        "status": "IDENTIFIED" if identifiable else "ABSTAIN_UNIDENTIFIABLE_CT_REG",
        "identifiable": identifiable,
        "abstention_reason": ";".join(reasons) if reasons else None,
        "reverse_mode": reverse_mode,
        "lag_ab_px": fwd["best_lag"],
        "lag_ba_px": rev["best_lag"],
        "ct_ncc_ab": fwd["best_ncc"],
        "ct_ncc_zero_lag": fwd["zero_lag_ncc"],
        "ct_ncc_ba": rev["best_ncc"],
        "peak_margin_ab": fwd["peak_margin"],
        "cycle_err_px": cycle_err,
    }


def _pack_trilinear_corners(
    pts_n3: np.ndarray,
    *,
    positive_weight_only: bool,
    weight_eps: float = 1e-9,
    backend: BackendChoice = "python",
) -> np.ndarray:
    """Return unique packed 64-bit integer voxel IDs for either positive-weight (`w > eps`) or all 8 trilinear corners."""
    pts = np.asarray(pts_n3, dtype=np.float64).reshape(-1, 3)
    if _resolve_backend(backend) == "rust":
        mod = get_vesuvius_fast_module(required=True)
        assert mod is not None
        return np.asarray(
            mod.pack_trilinear_corners_f64(
                np.ascontiguousarray(pts, dtype=np.float64),
                bool(positive_weight_only),
                float(weight_eps),
            ),
            dtype=np.int64,
        )
    ok = np.all(np.isfinite(pts), axis=1)
    if not np.any(ok):
        return np.zeros((0,), dtype=np.int64)
    p = pts[ok]
    fl = np.floor(p).astype(np.int64)
    fr = p - fl.astype(np.float64)
    wz = (1.0 - fr[:, 0], fr[:, 0])
    wy = (1.0 - fr[:, 1], fr[:, 1])
    wx = (1.0 - fr[:, 2], fr[:, 2])

    chunks: list[np.ndarray] = []
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = wz[dz] * wy[dy] * wx[dx]
                sel = (w > float(weight_eps)) if positive_weight_only else np.ones(p.shape[0], dtype=bool)
                if not np.any(sel):
                    continue
                cz = fl[sel, 0] + dz
                cy = fl[sel, 1] + dy
                cx = fl[sel, 2] + dx
                packed = ((cz & 0xFFFFF) << 40) | ((cy & 0xFFFFF) << 20) | (cx & 0xFFFFF)
                chunks.append(packed)
    if not chunks:
        return np.zeros((0,), dtype=np.int64)
    return np.unique(np.concatenate(chunks, axis=0))


def compute_positive_weight_trilinear_overlap(
    pts_a_zyx: np.ndarray,
    nrm_a_zyx: np.ndarray,
    delta_a: np.ndarray,
    pts_b_zyx: np.ndarray,
    nrm_b_zyx: np.ndarray,
    delta_b: np.ndarray,
    *,
    nu_offsets: Sequence[float] = (-2.0, -1.0, 0.0, 1.0, 2.0),
    joint_mask: np.ndarray | None = None,
    voxel_um: float = 8.64,
    backend: BackendChoice = "python",
) -> dict[str, Any]:
    """Separate Euclidean 3D distance, signed normal projection, positive-weight (`w>0`) overlap, and 8-corner stencil overlap."""
    resolved = _resolve_backend(backend)
    if resolved == "rust":
        mod = get_vesuvius_fast_module(required=True)
        assert mod is not None
        pa_in = np.ascontiguousarray(pts_a_zyx, dtype=np.float64)
        na_in = np.ascontiguousarray(nrm_a_zyx, dtype=np.float64)
        da_in = np.ascontiguousarray(delta_a, dtype=np.float64)
        pb_in = np.ascontiguousarray(pts_b_zyx, dtype=np.float64)
        nb_in = np.ascontiguousarray(nrm_b_zyx, dtype=np.float64)
        db_in = np.ascontiguousarray(delta_b, dtype=np.float64)
        nu_in = np.ascontiguousarray(nu_offsets, dtype=np.float64)
        jm_in = (
            np.ones(pa_in.shape[:2], dtype=bool)
            if joint_mask is None
            else np.ascontiguousarray(joint_mask, dtype=bool)
        )
        return dict(
            mod.compute_positive_weight_trilinear_overlap_f64(
                pa_in, na_in, da_in, pb_in, nb_in, db_in, nu_in, jm_in, float(voxel_um), 1e-9
            )
        )
    pa = np.asarray(pts_a_zyx, dtype=np.float64) + np.asarray(delta_a, dtype=np.float64)[..., None] * np.asarray(nrm_a_zyx, dtype=np.float64)
    pb = np.asarray(pts_b_zyx, dtype=np.float64) + np.asarray(delta_b, dtype=np.float64)[..., None] * np.asarray(nrm_b_zyx, dtype=np.float64)
    na = np.asarray(nrm_a_zyx, dtype=np.float64)
    nb = np.asarray(nrm_b_zyx, dtype=np.float64)
    jm = np.ones(pa.shape[:2], dtype=bool) if joint_mask is None else np.asarray(joint_mask, dtype=bool)
    if not np.any(jm):
        return {
            "status": "INSUFFICIENT_JOINT_SUPPORT",
            "euclidean_sep_um_p50": None,
            "signed_normal_sep_um_p50": None,
            "positive_weight_dir_a_frac": None,
            "positive_weight_dir_b_frac": None,
            "positive_weight_symmetric_jaccard": None,
            "potential_8corner_dir_a_frac": None,
        }

    diff = pb[jm] - pa[jm]
    euc_um = np.linalg.norm(diff, axis=-1) * float(voxel_um)
    signed_um = np.sum(diff * na[jm], axis=-1) * float(voxel_um)

    all_a = np.concatenate([pa[jm] + float(nu) * na[jm] for nu in nu_offsets], axis=0)
    all_b = np.concatenate([pb[jm] + float(nu) * nb[jm] for nu in nu_offsets], axis=0)

    pos_a = _pack_trilinear_corners(all_a, positive_weight_only=True)
    pos_b = _pack_trilinear_corners(all_b, positive_weight_only=True)
    pos_inter = np.intersect1d(pos_a, pos_b, assume_unique=True)
    pos_union = np.union1d(pos_a, pos_b)

    pot_a = _pack_trilinear_corners(all_a, positive_weight_only=False)
    pot_b = _pack_trilinear_corners(all_b, positive_weight_only=False)
    pot_inter = np.intersect1d(pot_a, pot_b, assume_unique=True)

    return {
        "status": "OK",
        "n_joint_points": int(np.sum(jm)),
        "euclidean_sep_um_p50": round(float(np.median(euc_um)), 4),
        "signed_normal_sep_um_p50": round(float(np.median(signed_um)), 4),
        "positive_weight_dir_a_frac": round(float(pos_inter.size) / max(float(pos_a.size), 1.0), 6),
        "positive_weight_dir_b_frac": round(float(pos_inter.size) / max(float(pos_b.size), 1.0), 6),
        "positive_weight_symmetric_jaccard": round(float(pos_inter.size) / max(float(pos_union.size), 1.0), 6),
        "potential_8corner_dir_a_frac": round(float(pot_inter.size) / max(float(pot_a.size), 1.0), 6),
        "n_positive_voxels_a": int(pos_a.size),
        "n_potential_8corner_voxels_a": int(pot_a.size),
    }


# =============================================================================
# 7. STAGE-A V2 BLINDED VIEWER (`Ada §3.2 L51` + Gaal's 6 Display Fixes)
# =============================================================================


def render_stage_a_v2_panel(
    *,
    site_id: str,
    voxel_um: float,
    ct_lo: float,
    ct_hi: float,
    ortho_yx: np.ndarray,
    ortho_zx: np.ndarray,
    ortho_zy: np.ndarray,
    sec_s_nu: np.ndarray,
    sec_z_nu: np.ndarray,
    tan_stack: Mapping[int, np.ndarray],
    out_png: Path,
    nu_section_half_vx: int = 32,
) -> dict[str, Any]:
    """Render blinded Stage-A v2 CT-only sheet with zero scan-pitch title leaks, cut lines, and native+smooth sections."""
    dx_mm = float(voxel_um) / 1000.0
    cmap = plt.cm.gray.with_extremes(bad="#182232")  # explicit missing/invalid slate color (zero interpolation across missing!)

    def _norm(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        return np.where(np.isfinite(a), np.clip((a - ct_lo) / max(ct_hi - ct_lo, 1.0), 0.0, 1.0), np.nan)

    fig = plt.figure(figsize=(22.0, 15.0), dpi=160, facecolor="#101318")
    gs = fig.add_gridspec(4, 4, hspace=0.32, wspace=0.16, top=0.93, bottom=0.04, left=0.03, right=0.98)

    h0, w0 = tan_stack[0].shape
    width_mm, height_mm = w0 * dx_mm, h0 * dx_mm
    ext_mm = [0.0, width_mm, height_mm, 0.0]
    sec_depth_mm = 2.0 * float(nu_section_half_vx) * dx_mm
    v_exag = round((height_mm / max(sec_depth_mm, 1e-6)) * 0.65, 1)

    titles: list[str] = []

    def _set_title(ax: Any, title: str, color: str = "#f8f8f2") -> None:
        titles.append(title)
        ax.set_title(title, color=color, fontsize=8.3, fontweight="bold")

    ax_yx = fig.add_subplot(gs[0, 0])
    eyx = [0.0, ortho_yx.shape[1] * dx_mm, ortho_yx.shape[0] * dx_mm, 0.0]
    ax_yx.imshow(_norm(ortho_yx), cmap=cmap, vmin=0.0, vmax=1.0, extent=eyx, aspect="equal", interpolation="nearest")
    ax_yx.plot(0.5 * eyx[1], 0.5 * eyx[2], "+", color="#00e5ff", ms=8, mew=1.2)
    ax_yx.plot([0.22, 1.22], [eyx[2] - 0.22, eyx[2] - 0.22], color="#00e5ff", lw=2.2)
    ax_yx.text(0.22, max(0.15, eyx[2] - 0.45), "1.0 mm", color="#00e5ff", fontsize=7.2, fontweight="bold")
    _set_title(ax_yx, "Native Orthogonal (Y, X) Center")

    ax_zx = fig.add_subplot(gs[0, 1])
    ezx = [0.0, ortho_zx.shape[1] * dx_mm, ortho_zx.shape[0] * dx_mm, 0.0]
    ax_zx.imshow(_norm(ortho_zx), cmap=cmap, vmin=0.0, vmax=1.0, extent=ezx, aspect="equal", interpolation="nearest")
    ax_zx.plot(0.5 * ezx[1], 0.5 * ezx[2], "+", color="#00e5ff", ms=8, mew=1.2)
    _set_title(ax_zx, "Native Orthogonal (Z, X) Center")

    # Smooth trilinear cross-sections with explicitly declared vertical stretch (eliminates nearest-step chevrons)
    ax_snu = fig.add_subplot(gs[0, 2])
    esnu = [0.0, sec_s_nu.shape[1] * dx_mm, float(nu_section_half_vx) * dx_mm, -float(nu_section_half_vx) * dx_mm]
    ax_snu.imshow(_norm(sec_s_nu), cmap=cmap, vmin=0.0, vmax=1.0, extent=esnu, aspect="auto", interpolation="bilinear")
    ax_snu.axhline(0.0, color="#ff79c6", lw=1.0, ls="--", alpha=0.85)
    ax_snu.set_ylabel("Normal nu (mm, smooth)", color="#c9d1d9", fontsize=7.5)
    _set_title(ax_snu, f"Cut A (s, nu) +-32 vx | Smooth (~{v_exag}x V-stretch)", color="#ff79c6")

    ax_znu = fig.add_subplot(gs[0, 3])
    eznu = [0.0, sec_z_nu.shape[1] * dx_mm, float(nu_section_half_vx) * dx_mm, -float(nu_section_half_vx) * dx_mm]
    ax_znu.imshow(_norm(sec_z_nu), cmap=cmap, vmin=0.0, vmax=1.0, extent=eznu, aspect="auto", interpolation="bilinear")
    ax_znu.axhline(0.0, color="#f1fa8c", lw=1.0, ls="--", alpha=0.85)
    ax_znu.set_ylabel("Normal nu (mm, smooth)", color="#c9d1d9", fontsize=7.5)
    _set_title(ax_znu, f"Cut B (z, nu) +-32 vx | Smooth (~{v_exag}x V-stretch)", color="#f1fa8c")

    ax_zy = fig.add_subplot(gs[1, 0])
    ezy = [0.0, ortho_zy.shape[1] * dx_mm, ortho_zy.shape[0] * dx_mm, 0.0]
    ax_zy.imshow(_norm(ortho_zy), cmap=cmap, vmin=0.0, vmax=1.0, extent=ezy, aspect="equal", interpolation="nearest")
    ax_zy.plot(0.5 * ezy[1], 0.5 * ezy[2], "+", color="#00e5ff", ms=8, mew=1.2)
    _set_title(ax_zy, "Native Orthogonal (Z, Y) Center")

    # 11 irregular tangent planes WITHOUT per-scan um/vx multipliers in titles!
    slots = [(1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)]
    for (rr, cc), nu in zip(slots, STAGE_A_V2_NU_OFFSETS):
        ax = fig.add_subplot(gs[rr, cc])
        ax.imshow(_norm(tan_stack[nu]), cmap=cmap, vmin=0.0, vmax=1.0, extent=ext_mm, aspect="equal", interpolation="nearest")
        col_t = "#50fa7b" if nu == 0 else "#f8f8f2"
        _set_title(ax, f"Tangent Plane nu = {nu:+d} vx (Native)", color=col_t)
        if nu == 0:
            # Explicit cut lines matching Cut A (magenta horizontal) and Cut B (yellow vertical) + 2x2 mm box + 1 mm bar
            ax.axhline(0.5 * height_mm, color="#ff79c6", lw=0.8, ls=":", alpha=0.8)
            ax.axvline(0.5 * width_mm, color="#f1fa8c", lw=0.8, ls=":", alpha=0.8)
            cx, cy = 0.5 * width_mm, 0.5 * height_mm
            ax.plot([cx - 1.0, cx + 1.0, cx + 1.0, cx - 1.0, cx - 1.0], [cy - 1.0, cy - 1.0, cy + 1.0, cy + 1.0, cy - 1.0], color="#00e5ff", lw=0.9, ls="--", alpha=0.75)
            ax.plot([0.22, 1.22], [height_mm - 0.22, height_mm - 0.22], color="#00e5ff", lw=2.2)
            ax.text(0.22, max(0.15, height_mm - 0.45), "1.0 mm", color="#00e5ff", fontsize=7.2, fontweight="bold")

    for ax in fig.axes:
        ax.set_facecolor("#182232")
        ax.tick_params(colors="#c9d1d9", labelsize=6.8)

    suptitle = (
        f"STAGE A v2 — BLINDED CT-ONLY STACK | {site_id} | Fixed Per-Scan Contrast | "
        f"Planes: -8,-6,-4,-2,-1,0,+1,+2,+4,+6,+8 vx | Slate = Invalid/Missing"
    )
    titles.append(suptitle)
    fig.suptitle(suptitle, color="#f8f8f2", fontsize=11.4, fontweight="bold", y=0.975)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {
        "out_png": str(out_png),
        "rendered_titles": titles,
        "nu_offsets_vx": list(STAGE_A_V2_NU_OFFSETS),
        "declared_section_v_stretch": v_exag,
    }


__all__ = [
    "RATTLE_DEPENDENCY_POLICY",
    "ROUND10_SCHEMA_VERSION",
    "RUST_PRIORITY_CANDIDATES",
    "STAGE_A_V2_NU_OFFSETS",
    "ControlWindowCandidate",
    "ControlWindowSelectionResult",
    "OperatorProfileMetrics",
    "Round10BundleV1",
    "Round10ComponentV1",
    "Round10PointGridV1",
    "assess_slice_input_validity",
    "compute_positive_weight_trilinear_overlap",
    "compute_triangulated_sheet_area_and_arc",
    "make_synthetic_round10_v1_bundle",
    "profile_round10_operator",
    "register_ct_all_integer_lags_with_reverse_map",
    "render_stage_a_v2_panel",
    "select_verified_control_windows",
    "validate_round10_v1_bundle",
    "verify_rust_vs_python_parity",
]
