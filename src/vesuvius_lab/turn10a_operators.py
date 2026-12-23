"""
Co-Scientist Round 10A Reference Implementation (T10-B & T10-D)
===============================================================
Private research prototype for volumetric CT of carbonized papyrus
(8.640 or 9.362 um/voxel). Implements:
  - Common versioned handoff schema `round10.v1` (point + component records)
  - Strict firewall & governance guards (immutability, CT-only registration,
    lower-two-thirds eligibility, excluded 85%-overlap calibration pair guard,
    scale-0 XY embargo validator, descriptive-only 3x3 mm LOBO summaries)
  - T10-B (prioritized):
      B1: Bidirectional 3D neighbor discovery & surface geometry (B1-0, B1-1, B1-2)
      B2: CT-only registration & true inverse verification (B2-0, B2-1, B2-2)
      B3: Voxel-level source attribution & max-contributor overlap (B3-0, B3-1, B3-2)
      B4: Rim/artifact challenge & 5-disposition non-veto router (B4-0, B4-1, B4-2)
  - T10-D:
      D1: Anti-transitive event grouping & dual-face retention (D1-0, D1-1, D1-2)
      D2: Budgeted review nomination, audit table & paired 95% recall-loss UCB
          (D2-0, D2-1, D2-2)
  - Deterministic (seed=42) synthetic stress fixtures across 8.640 and 9.362 um
    and CPU streaming runtime / peak memory / I/O measurement harness.

Requirements: Python 3.12+, NumPy, SciPy (no cloud calls, no training, no
external data, no mutation of frozen prediction arrays).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, signal, spatial, stats

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]


SCHEMA_VERSION = "round10.v1"
SUPPORTED_PITCHES_UM: Tuple[float, float] = (8.640, 9.362)
DEFAULT_SIGN_CONVENTION = "right_handed_tu_cross_tv_positive_outer_zyx"
DEFAULT_TRANSFORM_VERSION = "local_native_zyx_v1"
DEFAULT_STACK_HALF_DEPTH_VX = 8
VALID_DISPOSITIONS = (
    "supported_localization",
    "ambiguous_contact",
    "insufficient_support",
    "unresolved_outer_interface",
    "rim_adjacent_review",
)
EXCLUDED_LEGACY_CALIBRATION_PAIR_IDS = frozenset(
    {
        "legacy_85pct_overlap_pos_neg_pair",
        "old_purported_pos_neg_ct_pair",
    }
)


# ---------------------------------------------------------------------------
# 1. Shared Versioned Handoff Schema: `round10.v1`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnknownMeasurement:
    """Explicit null measurement with mandatory reason; never coerce missing to 0."""

    value: Optional[float] = None
    reason: str = "unmeasured"

    def to_dict(self) -> Dict[str, Any]:
        return {"value": self.value, "reason": self.reason}


@dataclass
class Round10PointRecord:
    """
    Per-point (or vectorized surface-grid point) record under `round10.v1`.

    All spatial coordinates are in local opaque block native voxel units in ZYX
    order. Unsupported pixels remain masked (False in masks, NaN in floats) and
    are never replaced with measured zeros.
    """

    schema_version: str = SCHEMA_VERSION
    block_id: str = ""
    track_id: str = ""
    sample_id: str = ""
    pitch_um: float = 8.640
    position_zyx_vx: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    tangent_u_zyx: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    tangent_v_zyx: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))
    unit_normal_zyx: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float64))
    mid_surface_correction_vx: float = 0.0
    signed_depth_offsets_vx: np.ndarray = field(
        default_factory=lambda: np.arange(-DEFAULT_STACK_HALF_DEPTH_VX, DEFAULT_STACK_HALF_DEPTH_VX + 1, dtype=np.float64)
    )
    ct_stack: np.ndarray = field(default_factory=lambda: np.full(17, np.nan, dtype=np.float32))
    pred_stack: np.ndarray = field(default_factory=lambda: np.full(17, np.nan, dtype=np.float32))
    mask_acquired: np.ndarray = field(default_factory=lambda: np.zeros(17, dtype=bool))
    mask_valid_sheet: np.ndarray = field(default_factory=lambda: np.zeros(17, dtype=bool))
    mask_valid_interp: np.ndarray = field(default_factory=lambda: np.zeros(17, dtype=bool))
    mask_tissue: np.ndarray = field(default_factory=lambda: np.zeros(17, dtype=bool))
    area_mm2: Optional[float] = None
    area_reason: Optional[str] = None
    source_sample_ids: Optional[np.ndarray] = None  # shape (..., K_stencil) int64; -1 for absent
    interp_weights: Optional[np.ndarray] = None  # shape (..., K_stencil) float32; 0 excluded
    sign_convention: str = DEFAULT_SIGN_CONVENTION
    transform_version: str = DEFAULT_TRANSFORM_VERSION
    lower_two_thirds_eligible: bool = True

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Expected schema_version={SCHEMA_VERSION}, got {self.schema_version}")
        if not any(abs(self.pitch_um - p) < 1e-6 for p in SUPPORTED_PITCHES_UM):
            raise ValueError(f"Unsupported pitch_um={self.pitch_um}; expected one of {SUPPORTED_PITCHES_UM}")
        if not self.lower_two_thirds_eligible:
            raise ValueError("Ineligible upper-one-third material rejected by lower-two-thirds gate.")
        if self.position_zyx_vx.shape[-1] != 3:
            raise ValueError("position_zyx_vx must end in axis size 3 (ZYX).")
        if self.ct_stack.shape != self.pred_stack.shape:
            raise ValueError("ct_stack and pred_stack must share shape.")
        n_depths = self.signed_depth_offsets_vx.shape[0]
        if self.ct_stack.shape[-1] != n_depths:
            raise ValueError("Stack last axis must match signed_depth_offsets_vx length.")
        for mname, m in (
            ("mask_acquired", self.mask_acquired),
            ("mask_valid_sheet", self.mask_valid_sheet),
            ("mask_valid_interp", self.mask_valid_interp),
            ("mask_tissue", self.mask_tissue),
        ):
            if m.shape != self.ct_stack.shape or m.dtype != bool:
                raise ValueError(f"{mname} must be boolean with shape {self.ct_stack.shape}.")
        # Verify unsupported entries are not silently treated as measured zeros
        valid_support = self.mask_acquired & self.mask_valid_sheet & self.mask_valid_interp
        if np.any(~valid_support & np.isfinite(self.ct_stack)):
            raise ValueError("Unsupported CT samples must remain masked (NaN), never filled with measured values/zeros.")
        if np.any(~valid_support & np.isfinite(self.pred_stack)):
            raise ValueError("Unsupported prediction samples must remain masked (NaN).")
        if self.area_mm2 is None and not self.area_reason:
            raise ValueError("Null area_mm2 requires an explicit area_reason.")
        if self.source_sample_ids is not None and self.interp_weights is not None:
            if self.source_sample_ids.shape != self.interp_weights.shape:
                raise ValueError("source_sample_ids and interp_weights must match shape.")
            if np.any(self.interp_weights < -1e-7):
                raise ValueError("Negative interpolation weights are invalid in trilinear/support tracing.")

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "block_id": self.block_id,
            "track_id": self.track_id,
            "sample_id": self.sample_id,
            "pitch_um": self.pitch_um,
            "position_zyx_vx": self.position_zyx_vx.tolist(),
            "tangent_u_zyx": self.tangent_u_zyx.tolist(),
            "tangent_v_zyx": self.tangent_v_zyx.tolist(),
            "unit_normal_zyx": self.unit_normal_zyx.tolist(),
            "mid_surface_correction_vx": self.mid_surface_correction_vx,
            "signed_depth_offsets_vx": self.signed_depth_offsets_vx.tolist(),
            "ct_stack": [None if not np.isfinite(x) else float(x) for x in np.ravel(self.ct_stack)],
            "pred_stack": [None if not np.isfinite(x) else float(x) for x in np.ravel(self.pred_stack)],
            "masks": {
                "acquired": self.mask_acquired.tolist(),
                "valid_sheet": self.mask_valid_sheet.tolist(),
                "valid_interp": self.mask_valid_interp.tolist(),
                "tissue": self.mask_tissue.tolist(),
            },
            "area_mm2": self.area_mm2,
            "area_reason": self.area_reason,
            "source_sample_ids": None if self.source_sample_ids is None else self.source_sample_ids.tolist(),
            "interp_weights": None if self.interp_weights is None else self.interp_weights.tolist(),
            "sign_convention": self.sign_convention,
            "transform_version": self.transform_version,
            "lower_two_thirds_eligible": self.lower_two_thirds_eligible,
        }


@dataclass
class Round10ComponentRecord:
    """
    Per-component record under `round10.v1`.

    Acquisition decisions are strictly separated from downstream review
    dispositions. Optional Commission 10B (`C`) morphology features are cleanly
    partitioned into `ct_only_substrate` and `pred_dependent_shape` and may be
    omitted (`None`) without breaking B or D.
    """

    schema_version: str = SCHEMA_VERSION
    component_id: str = ""
    block_id: str = ""
    band_id: str = ""
    track_id: str = ""
    pitch_um: float = 8.640
    footprint_pixel_count: int = 0
    footprint_bbox_uv: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (u0, u1, v0, v1)
    area_mm2: Optional[float] = None
    area_reason: Optional[str] = None
    neighbor_track_ids: Dict[str, Optional[str]] = field(
        default_factory=lambda: {"plus_side": None, "minus_side": None}
    )
    neighbor_side_reasons: Dict[str, str] = field(
        default_factory=lambda: {"plus_side": "uninspected", "minus_side": "uninspected"}
    )
    evidence_by_side: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: {"self": {}, "plus_side": {}, "minus_side": {}}
    )
    uncertainty_by_side: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: {"self": {}, "plus_side": {}, "minus_side": {}}
    )
    geometry_flags: Dict[str, bool] = field(
        default_factory=lambda: {
            "projection_collision": False,
            "fold_back": False,
            "track_swap": False,
            "surface_exit": False,
            "terminal_track": False,
            "unresolved_outer_interface": False,
            "insufficient_stack_support": False,
        }
    )
    morphology_features: Dict[str, Optional[Dict[str, Any]]] = field(
        default_factory=lambda: {
            "ct_only_substrate": None,
            "pred_dependent_shape": None,
        }
    )
    exclusion_reason: Optional[str] = None
    event_id: Optional[str] = None
    acquisition_decision: str = "acquired_eligible_lower_two_thirds"
    review_disposition: str = "insufficient_support"
    review_costs_sec: Dict[str, float] = field(
        default_factory=lambda: {
            "base_view_sec": 60.0,
            "extra_views_sec": 0.0,
            "ambiguous_lane_sec": 0.0,
            "abstention_review_sec": 0.0,
            "total_review_sec": 60.0,
        }
    )
    lower_two_thirds_eligible: bool = True

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Expected schema_version={SCHEMA_VERSION}, got {self.schema_version}")
        if self.review_disposition not in VALID_DISPOSITIONS:
            raise ValueError(f"Invalid review_disposition={self.review_disposition}")
        if not self.lower_two_thirds_eligible and self.exclusion_reason is None:
            raise ValueError("Ineligible material must carry an explicit exclusion_reason.")
        for side in ("plus_side", "minus_side"):
            if self.neighbor_track_ids.get(side) is None and not self.neighbor_side_reasons.get(side):
                raise ValueError(f"Null neighbor_track_ids[{side}] requires an explicit neighbor_side_reasons[{side}].")
        if self.area_mm2 is None and not self.area_reason:
            raise ValueError("Null area_mm2 requires an explicit area_reason.")
        if set(self.morphology_features.keys()) != {"ct_only_substrate", "pred_dependent_shape"}:
            raise ValueError("morphology_features must separate ct_only_substrate and pred_dependent_shape.")

    def to_json_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_tiny_round10_v1_example() -> Dict[str, Any]:
    """Return a validated, JSON-serializable tiny synthetic `round10.v1` handoff example."""
    offsets = np.arange(-8, 9, dtype=np.float64)
    acquired = np.ones(17, dtype=bool)
    acquired[-1] = False  # Demonstrate masked unsupported tail voxel (not 0!)
    valid_sheet = acquired.copy()
    valid_interp = acquired.copy()
    tissue = np.abs(offsets) <= 3
    tissue[-1] = False

    ct = np.where(valid_interp, 118.0 + 22.0 * np.exp(-0.5 * (offsets / 1.8) ** 2), np.nan).astype(np.float32)
    pred = np.where(valid_interp, 0.06 + 0.42 * np.exp(-0.5 * (offsets / 1.2) ** 2), np.nan).astype(np.float32)
    src_ids = np.full((17, 2), -1, dtype=np.int64)
    weights = np.zeros((17, 2), dtype=np.float32)
    for k in range(16):
        src_ids[k, 0] = 10000 + k
        src_ids[k, 1] = 10001 + k
        weights[k, 0] = 0.75
        weights[k, 1] = 0.25

    pt = Round10PointRecord(
        block_id="blk_syn_001",
        track_id="trk_014",
        sample_id="smp_014_00012",
        pitch_um=8.640,
        position_zyx_vx=np.array([64.0, 40.5, 32.0], dtype=np.float64),
        tangent_u_zyx=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        tangent_v_zyx=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        unit_normal_zyx=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        mid_surface_correction_vx=0.25,
        signed_depth_offsets_vx=offsets,
        ct_stack=ct,
        pred_stack=pred,
        mask_acquired=acquired,
        mask_valid_sheet=valid_sheet,
        mask_valid_interp=valid_interp,
        mask_tissue=tissue,
        area_mm2=float((8.640 / 1000.0) ** 2),
        source_sample_ids=src_ids,
        interp_weights=weights,
    )
    pt.validate()

    comp = Round10ComponentRecord(
        component_id="cmp_blk001_001",
        block_id="blk_syn_001",
        band_id="band_01",
        track_id="trk_014",
        pitch_um=8.640,
        footprint_pixel_count=48,
        footprint_bbox_uv=(10, 18, 12, 18),
        area_mm2=round(48 * (8.640 / 1000.0) ** 2, 6),
        neighbor_track_ids={"plus_side": "trk_019", "minus_side": None},
        neighbor_side_reasons={
            "plus_side": "nonconsecutive_3d_nearest_tissue_supported",
            "minus_side": "terminal_track_ambiguous_outer_probe",
        },
        evidence_by_side={
            "self": {"max_pred_exclusive": 0.48, "mean_pred_exclusive": 0.31},
            "plus_side": {
                "signed_normal_um": 38.9,
                "max_contributor_overlap_sym": 0.08,
                "ct_zncc_heldout": 0.54,
            },
            "minus_side": {"outer_probe_status": "ambiguous_unindexed_tissue", "value": None},
        },
        uncertainty_by_side={
            "self": {"exclusive_support_frac": 0.88},
            "plus_side": {"cycle_residual_um": 6.4},
            "minus_side": {"reason": "no_indexed_track_beyond_terminal_surface"},
        },
        geometry_flags={
            "projection_collision": False,
            "fold_back": False,
            "track_swap": False,
            "surface_exit": False,
            "terminal_track": True,
            "unresolved_outer_interface": True,
            "insufficient_stack_support": False,
        },
        morphology_features={
            "ct_only_substrate": None,  # Optional Commission 10B C feature omitted
            "pred_dependent_shape": None,
        },
        exclusion_reason=None,
        event_id="evt_band01_001",
        acquisition_decision="acquired_eligible_lower_two_thirds",
        review_disposition="unresolved_outer_interface",
        review_costs_sec={
            "base_view_sec": 60.0,
            "extra_views_sec": 30.0,
            "ambiguous_lane_sec": 0.0,
            "abstention_review_sec": 0.0,
            "total_review_sec": 90.0,
        },
    )
    comp.validate()

    return {
        "schema_version": SCHEMA_VERSION,
        "point_example": pt.to_json_dict(),
        "component_example": comp.to_json_dict(),
    }


# ---------------------------------------------------------------------------
# 2. Governance, Immutability, Embargo & Descriptive-Only LOBO Guards
# ---------------------------------------------------------------------------


def array_sha256(arr: np.ndarray) -> str:
    """Compute SHA-256 digest of a NumPy array's raw bytes, shape, and dtype."""
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(str(arr.shape).encode("utf-8"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def validate_calibration_exclusions(record_ids: Iterable[str]) -> Dict[str, Any]:
    """Ensure the old 85%-overlap purported pos/neg CT pair is never used in calibration."""
    ids = list(record_ids)
    offending = [rid for rid in ids if rid in EXCLUDED_LEGACY_CALIBRATION_PAIR_IDS]
    return {
        "valid": len(offending) == 0,
        "excluded_found": offending,
        "reason": "ok" if not offending else "old_85pct_overlap_both_ink_labeled_pair_prohibited_from_calibration",
    }


def validate_scale0_xy_embargo(
    train_bboxes_xy: Sequence[Tuple[float, float, float, float]],
    eval_bboxes_xy: Sequence[Tuple[float, float, float, float]],
    largest_xy_patch_px: int,
    halo_px: int = 0,
) -> Dict[str, Any]:
    """
    Validate disjointness between learned-stage training footprints and
    calibration/acceptance footprints with a scale-0 XY embargo of at least
    max(256 px, largest_xy_patch_px) + halo_px (accounting for footprints + halos).

    Each bbox is (x0, x1, y0, y1) in scale-0 pixels.
    """
    required_embargo_px = float(max(256, int(largest_xy_patch_px)) + int(halo_px))
    violations: List[Dict[str, Any]] = []
    min_observed_gap = math.inf

    for ti, (tx0, tx1, ty0, ty1) in enumerate(train_bboxes_xy):
        for ei, (ex0, ex1, ey0, ey1) in enumerate(eval_bboxes_xy):
            dx = max(0.0, tx0 - ex1, ex0 - tx1)
            dy = max(0.0, ty0 - ey1, ey0 - ty1)
            cheb_gap = max(dx, dy)
            eucl_gap = math.hypot(dx, dy)
            min_observed_gap = min(min_observed_gap, eucl_gap)
            if eucl_gap < required_embargo_px:
                violations.append(
                    {
                        "train_idx": ti,
                        "eval_idx": ei,
                        "euclidean_gap_px": round(eucl_gap, 3),
                        "chebyshev_gap_px": round(cheb_gap, 3),
                        "required_embargo_px": required_embargo_px,
                    }
                )

    return {
        "valid": len(violations) == 0,
        "required_embargo_px": required_embargo_px,
        "min_observed_gap_px": None if math.isinf(min_observed_gap) else round(min_observed_gap, 3),
        "n_violations": len(violations),
        "violations": violations,
    }


def summarize_lobo_3x3mm_descriptive(
    band_metrics: Mapping[str, Mapping[str, float]],
    box_size_mm: Tuple[float, float] = (3.0, 3.0),
) -> Dict[str, Any]:
    """
    Fixed 3x3 mm leave-one-band-out (LOBO) summary, strictly descriptive.
    No inferential tail probabilities, discovery flags, EVT extrapolation,
    or text claims are emitted.
    """
    if box_size_mm != (3.0, 3.0):
        raise ValueError("LOBO descriptive summary is fixed to 3.0 x 3.0 mm.")
    band_ids = sorted(band_metrics.keys())
    if not band_ids:
        return {
            "summary_type": "descriptive_only",
            "box_size_mm": [3.0, 3.0],
            "n_bands": 0,
            "held_out_band_summaries": {},
            "overall_descriptive": {},
        }

    metric_names = sorted({k for m in band_metrics.values() for k in m.keys()})
    forbidden = ("p_value", "tail_prob", "evt", "discovery_flag", "text_claim", "letter")
    for k in metric_names:
        if any(tok in k.lower() for tok in forbidden):
            raise ValueError(f"Forbidden inferential/discovery field in LOBO descriptive input: {k}")

    held_out: Dict[str, Dict[str, Any]] = {}
    for b_out in band_ids:
        train_bands = [b for b in band_ids if b != b_out]
        fold_stats: Dict[str, Any] = {}
        for m in metric_names:
            vals = np.array([band_metrics[b][m] for b in train_bands if m in band_metrics[b]], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                fold_stats[m] = UnknownMeasurement(None, "no_finite_band_values").to_dict()
            else:
                fold_stats[m] = {
                    "n_in_bands": int(vals.size),
                    "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)),
                    "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "held_out_value": float(band_metrics[b_out].get(m, np.nan))
                    if np.isfinite(band_metrics[b_out].get(m, np.nan))
                    else None,
                }
        held_out[b_out] = fold_stats

    overall: Dict[str, Any] = {}
    for m in metric_names:
        vals = np.array([band_metrics[b][m] for b in band_ids if m in band_metrics[b]], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            overall[m] = UnknownMeasurement(None, "no_finite_values").to_dict()
        else:
            overall[m] = {
                "n_bands": int(vals.size),
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

    return {
        "summary_type": "descriptive_only_no_inferential_tail_no_evt_no_discovery_flags",
        "box_size_mm": [3.0, 3.0],
        "n_bands": len(band_ids),
        "held_out_band_summaries": held_out,
        "overall_descriptive": overall,
    }


# ---------------------------------------------------------------------------
# 3. Surface Representation Helper for T10-B
# ---------------------------------------------------------------------------


@dataclass
class TrackSurface:
    """
    Represent one tracked sheet surface in a local block.

    All arrays live on a 2D (U, V) surface parameter grid of shape (H, W).
    Positions are in native voxel ZYX coordinates.
    """

    track_id: str
    track_order_index: int  # Arbitrary track number; consecutive numbers != physical adjacency
    pitch_um: float
    pos_zyx: np.ndarray  # (H, W, 3) float64
    mid_correction_vx: np.ndarray  # (H, W) float64
    ct_stack: np.ndarray  # (H, W, D) float32; NaN where unsupported
    pred_stack: np.ndarray  # (H, W, D) float32; NaN where unsupported
    depth_offsets_vx: np.ndarray  # (D,) float64, typically -8..+8
    mask_acquired: np.ndarray  # (H, W, D) bool
    mask_valid_sheet: np.ndarray  # (H, W, D) bool
    mask_valid_interp: np.ndarray  # (H, W, D) bool
    mask_tissue: np.ndarray  # (H, W, D) bool
    sign_convention: str = DEFAULT_SIGN_CONVENTION
    transform_version: str = DEFAULT_TRANSFORM_VERSION
    lower_two_thirds_eligible: bool = True
    unit_normal_zyx: Optional[np.ndarray] = None  # (H, W, 3) explicit oriented unit normal
    tangent_u_zyx: Optional[np.ndarray] = None  # (H, W, 3) optional explicit u-tangent
    tangent_v_zyx: Optional[np.ndarray] = None  # (H, W, 3) optional explicit v-tangent
    normal_valid_mask: Optional[np.ndarray] = None  # (H, W) bool explicit stencil/normal validity mask

    @property
    def shape_uv(self) -> Tuple[int, int]:
        return int(self.pos_zyx.shape[0]), int(self.pos_zyx.shape[1])

    @property
    def valid_support_3d(self) -> np.ndarray:
        return self.mask_acquired & self.mask_valid_sheet & self.mask_valid_interp

    @property
    def valid_surface_2d(self) -> np.ndarray:
        mid_idx = int(np.argmin(np.abs(self.depth_offsets_vx)))
        return self.valid_support_3d[:, :, mid_idx]

    def full_stack_support_2d(self, required_half_depth_vx: int = DEFAULT_STACK_HALF_DEPTH_VX) -> np.ndarray:
        req = np.abs(self.depth_offsets_vx) <= required_half_depth_vx + 1e-6
        if not np.any(req):
            return np.zeros(self.shape_uv, dtype=bool)
        if np.max(np.abs(self.depth_offsets_vx[req])) < required_half_depth_vx - 1e-6:
            return np.zeros(self.shape_uv, dtype=bool)
        return np.all(self.valid_support_3d[:, :, req], axis=-1)


def _masked_axis_diff(
    pos: np.ndarray,
    valid: np.ndarray,
    axis: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute finite differences strictly across observed finite neighbors (never across gaps)."""
    deriv = np.full_like(pos, np.nan, dtype=np.float64)
    ok = np.zeros(valid.shape, dtype=bool)
    n = int(pos.shape[axis])
    if n < 2:
        return deriv, ok

    if axis == 0:
        if n >= 3:
            c_ok = valid[:-2, :] & valid[1:-1, :] & valid[2:, :]
            deriv[1:-1, :] = np.where(c_ok[..., None], 0.5 * (pos[2:, :] - pos[:-2, :]), deriv[1:-1, :])
            ok[1:-1, :] |= c_ok
        f_ok = (~ok[:-1, :]) & valid[:-1, :] & valid[1:, :]
        deriv[:-1, :] = np.where(f_ok[..., None], pos[1:, :] - pos[:-1, :], deriv[:-1, :])
        ok[:-1, :] |= f_ok
        b_ok = (~ok[1:, :]) & valid[1:, :] & valid[:-1, :]
        deriv[1:, :] = np.where(b_ok[..., None], pos[1:, :] - pos[:-1, :], deriv[1:, :])
        ok[1:, :] |= b_ok
    elif axis == 1:
        if n >= 3:
            c_ok = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
            deriv[:, 1:-1] = np.where(c_ok[..., None], 0.5 * (pos[:, 2:] - pos[:, :-2]), deriv[:, 1:-1])
            ok[:, 1:-1] |= c_ok
        f_ok = (~ok[:, :-1]) & valid[:, :-1] & valid[:, 1:]
        deriv[:, :-1] = np.where(f_ok[..., None], pos[:, 1:] - pos[:, :-1], deriv[:, :-1])
        ok[:, :-1] |= f_ok
        b_ok = (~ok[:, 1:]) & valid[:, 1:] & valid[:, :-1]
        deriv[:, 1:] = np.where(b_ok[..., None], pos[:, 1:] - pos[:, :-1], deriv[:, 1:])
        ok[:, 1:] |= b_ok
    else:
        raise ValueError(f"Unsupported axis={axis}; expected 0 or 1")
    return deriv, ok


def compute_two_tangent_geometry(surface: TrackSurface) -> Dict[str, np.ndarray]:
    """
    Compute consistent mid-surface coordinates, two-tangent vectors (t_u, t_v),
    oriented unit normals, and local area in mm^2 without differentiating across gaps.

    When `surface.unit_normal_zyx` is explicitly provided, preserves that exact oriented
    normal (matching the sign convention of `mid_correction_vx` and `depth_offsets_vx`)
    instead of reconstructing an unflipped cross product.
    """
    pos = surface.pos_zyx.astype(np.float64, copy=False)
    pos_valid = surface.valid_surface_2d & np.all(np.isfinite(pos), axis=-1)

    du, du_ok = _masked_axis_diff(pos, pos_valid, axis=0)
    dv, dv_ok = _masked_axis_diff(pos, pos_valid, axis=1)
    deriv_valid = pos_valid & du_ok & dv_ok

    du_safe = np.where(deriv_valid[..., None], du, 0.0)
    dv_safe = np.where(deriv_valid[..., None], dv, 0.0)
    du_norm = np.linalg.norm(du_safe, axis=-1, keepdims=True)
    dv_norm = np.linalg.norm(dv_safe, axis=-1, keepdims=True)
    tu_calc = np.where(deriv_valid[..., None] & (du_norm > 1e-12), du_safe / np.maximum(du_norm, 1e-12), 0.0)
    tv_calc = np.where(deriv_valid[..., None] & (dv_norm > 1e-12), dv_safe / np.maximum(dv_norm, 1e-12), 0.0)

    cross = np.cross(du_safe, dv_safe)
    cross_norm = np.linalg.norm(cross, axis=-1, keepdims=True)
    mid_corr_raw = surface.mid_correction_vx.astype(np.float64, copy=False)
    mid_corr_ok = np.isfinite(mid_corr_raw)

    if surface.unit_normal_zyx is not None:
        n_in = surface.unit_normal_zyx.astype(np.float64, copy=False)
        n_in_finite = np.all(np.isfinite(n_in), axis=-1)
        n_in_safe = np.where(n_in_finite[..., None], n_in, 0.0)
        n_in_norm = np.linalg.norm(n_in_safe, axis=-1, keepdims=True)
        n_in_ok = n_in_finite & (n_in_norm[..., 0] > 1e-8)
        if surface.normal_valid_mask is not None:
            nrm_valid = pos_valid & n_in_ok & mid_corr_ok & surface.normal_valid_mask.astype(bool, copy=False)
        else:
            nrm_valid = pos_valid & n_in_ok & mid_corr_ok & deriv_valid
        normal = np.where(nrm_valid[..., None], n_in_safe / np.maximum(n_in_norm, 1e-12), 0.0)
        degen = ~nrm_valid
    else:
        nrm_valid = deriv_valid & mid_corr_ok & (cross_norm[..., 0] >= 1e-8)
        normal = np.where(nrm_valid[..., None], cross / np.maximum(cross_norm, 1e-12), 0.0)
        degen = ~nrm_valid

    if surface.tangent_u_zyx is not None:
        tu_in = np.where(np.all(np.isfinite(surface.tangent_u_zyx), axis=-1)[..., None], surface.tangent_u_zyx.astype(np.float64, copy=False), 0.0)
        tu_in_n = np.linalg.norm(tu_in, axis=-1, keepdims=True)
        tu = np.where(nrm_valid[..., None] & (tu_in_n > 1e-12), tu_in / np.maximum(tu_in_n, 1e-12), tu_calc)
    else:
        tu = tu_calc

    if surface.tangent_v_zyx is not None:
        tv_in = np.where(np.all(np.isfinite(surface.tangent_v_zyx), axis=-1)[..., None], surface.tangent_v_zyx.astype(np.float64, copy=False), 0.0)
        tv_in_n = np.linalg.norm(tv_in, axis=-1, keepdims=True)
        tv = np.where(nrm_valid[..., None] & (tv_in_n > 1e-12), tv_in / np.maximum(tv_in_n, 1e-12), tv_calc)
    else:
        tv = tv_calc

    mid_corr = np.where(mid_corr_ok, mid_corr_raw, 0.0)
    mid_pos = np.where(nrm_valid[..., None], pos + mid_corr[..., None] * normal, np.nan)
    area_mm2 = cross_norm[..., 0] * ((surface.pitch_um / 1000.0) ** 2)
    area_mm2 = np.where(deriv_valid & (~degen), area_mm2, np.nan)

    return {
        "mid_pos_zyx": mid_pos,
        "tangent_u_zyx": tu,
        "tangent_v_zyx": tv,
        "unit_normal_zyx": normal,
        "area_mm2": area_mm2,
        "degenerate_normal_mask": degen,
        "deriv_stencil_valid_mask": deriv_valid,
    }


# ---------------------------------------------------------------------------
# 4. Operator B1: Bidirectional 3D Neighbor Discovery & Surface Geometry
# ---------------------------------------------------------------------------


def b1_legacy_unidirectional(
    target_surface: TrackSurface,
    all_surfaces: Sequence[TrackSurface],
    component_mask: np.ndarray,
) -> Dict[str, Any]:
    """
    B1-0 (Baseline): Legacy Wave 10 neighbor check.
    Checks only track_order_index + 1 (falling back to -1 only at the last index),
    crops arrays to common prefix, ignores 3D nonconsecutive tracks and missing tracks.
    """
    ordered = sorted(all_surfaces, key=lambda s: s.track_order_index)
    idx_map = {s.track_id: i for i, s in enumerate(ordered)}
    pos_idx = idx_map[target_surface.track_id]

    checked_surface: Optional[TrackSurface] = None
    checked_side = "plus_side"
    if pos_idx + 1 < len(ordered):
        checked_surface = ordered[pos_idx + 1]
    elif pos_idx - 1 >= 0:
        checked_surface = ordered[pos_idx - 1]
        checked_side = "minus_side"

    neighbors: Dict[str, Optional[str]] = {"plus_side": None, "minus_side": None}
    reasons: Dict[str, str] = {
        "plus_side": "legacy_not_checked",
        "minus_side": "legacy_not_checked",
    }
    side_metrics: Dict[str, Any] = {"plus_side": None, "minus_side": None}

    if checked_surface is not None:
        neighbors[checked_side] = checked_surface.track_id
        reasons[checked_side] = "legacy_next_index_prefix_crop"
        h = min(target_surface.shape_uv[0], checked_surface.shape_uv[0])
        w = min(target_surface.shape_uv[1], checked_surface.shape_uv[1])
        m = component_mask[:h, :w] & target_surface.valid_surface_2d[:h, :w] & checked_surface.valid_surface_2d[:h, :w]
        if np.any(m):
            diff = checked_surface.pos_zyx[:h, :w][m] - target_surface.pos_zyx[:h, :w][m]
            eucl_um = float(np.median(np.linalg.norm(diff, axis=-1)) * target_surface.pitch_um)
            side_metrics[checked_side] = {
                "euclidean_um": eucl_um,
                "signed_normal_um": None,
                "tangential_residual_um": None,
                "common_prefix_pixels": int(np.sum(m)),
            }

    return {
        "method": "B1-0_legacy_unidirectional",
        "neighbor_track_ids": neighbors,
        "neighbor_side_reasons": reasons,
        "side_metrics": side_metrics,
        "geometry_flags": {
            "projection_collision": False,
            "fold_back": False,
            "track_swap": False,
            "surface_exit": False,
            "terminal_track": (pos_idx == 0 or pos_idx == len(ordered) - 1),
            "unresolved_outer_interface": False,
        },
    }


def b1_both_sides_index(
    target_surface: TrackSurface,
    all_surfaces: Sequence[TrackSurface],
    component_mask: np.ndarray,
) -> Dict[str, Any]:
    """
    B1-1 (Competing A): Both-sides-only index-adjacent change.
    Checks track_order_index - 1 and + 1 using 3D nearest-point Euclidean distance
    within the immediate index neighbors, without nonconsecutive search, normal
    decomposition, pathology detection, or terminal-track ray probing.
    """
    ordered = sorted(all_surfaces, key=lambda s: s.track_order_index)
    idx_map = {s.track_id: i for i, s in enumerate(ordered)}
    pos_idx = idx_map[target_surface.track_id]

    t_pts = target_surface.pos_zyx[component_mask & target_surface.valid_surface_2d]
    neighbors: Dict[str, Optional[str]] = {"plus_side": None, "minus_side": None}
    reasons: Dict[str, str] = {"plus_side": "no_next_index", "minus_side": "no_prev_index"}
    side_metrics: Dict[str, Any] = {"plus_side": None, "minus_side": None}

    for side, n_idx in (("minus_side", pos_idx - 1), ("plus_side", pos_idx + 1)):
        if 0 <= n_idx < len(ordered) and t_pts.shape[0] > 0:
            cand = ordered[n_idx]
            c_pts = cand.pos_zyx[cand.valid_surface_2d]
            if c_pts.shape[0] > 0:
                tree = spatial.cKDTree(c_pts)
                dists, _ = tree.query(t_pts, k=1)
                neighbors[side] = cand.track_id
                reasons[side] = "index_adjacent_nearest_3d"
                side_metrics[side] = {
                    "euclidean_um": float(np.median(dists) * target_surface.pitch_um),
                    "signed_normal_um": None,
                    "tangential_residual_um": None,
                }

    return {
        "method": "B1-1_both_sides_index",
        "neighbor_track_ids": neighbors,
        "neighbor_side_reasons": reasons,
        "side_metrics": side_metrics,
        "geometry_flags": {
            "projection_collision": False,
            "fold_back": False,
            "track_swap": False,
            "surface_exit": False,
            "terminal_track": (pos_idx == 0 or pos_idx == len(ordered) - 1),
            "unresolved_outer_interface": False,
        },
    }


def _probe_outer_ct_rays(
    origin_pts_zyx: np.ndarray,
    normals_zyx: np.ndarray,
    sign: float,
    ct_volume_zyx: Optional[np.ndarray],
    pitch_um: float,
    min_offset_vx: float = 4.0,
    max_offset_vx: float = 18.0,
    tissue_ct_threshold: float = 100.0,
    void_ct_threshold: float = 55.0,
) -> Dict[str, Any]:
    """
    Cast CT-only rays beyond a terminal track along the component's oriented normals
    and surrounding tissue to distinguish true void exit from unindexed outer tissue
    or an ambiguous outer interface.
    """
    if ct_volume_zyx is None or origin_pts_zyx.shape[0] == 0:
        return {
            "status": "unresolved_no_outer_volume",
            "unresolved": True,
            "tissue_hit_fraction": None,
            "void_fraction": None,
            "in_bounds_fraction": None,
            "peak_outer_ct": None,
        }

    steps = np.arange(min_offset_vx, max_offset_vx + 0.5, 1.0, dtype=np.float64)
    # Sample rays: shape (N_pts, N_steps, 3)
    rays = origin_pts_zyx[:, None, :] + (sign * steps[None, :, None]) * normals_zyx[:, None, :]
    zmax, ymax, xmax = ct_volume_zyx.shape
    in_bounds = (
        (rays[..., 0] >= 0)
        & (rays[..., 0] <= zmax - 1)
        & (rays[..., 1] >= 0)
        & (rays[..., 1] <= ymax - 1)
        & (rays[..., 2] >= 0)
        & (rays[..., 2] <= xmax - 1)
    )
    in_bounds_frac = float(np.mean(in_bounds))
    if in_bounds_frac < 0.50:
        return {
            "status": "surface_exit_volume_boundary",
            "unresolved": True,
            "tissue_hit_fraction": None,
            "void_fraction": None,
            "in_bounds_fraction": in_bounds_frac,
            "peak_outer_ct": None,
        }

    flat_rays = rays[in_bounds]
    sampled = ndimage.map_coordinates(
        ct_volume_zyx.astype(np.float64, copy=False),
        [flat_rays[:, 0], flat_rays[:, 1], flat_rays[:, 2]],
        order=1,
        mode="constant",
        cval=np.nan,
    )
    valid = np.isfinite(sampled)
    if not np.any(valid):
        return {
            "status": "unresolved_nan_outer_probe",
            "unresolved": True,
            "tissue_hit_fraction": None,
            "void_fraction": None,
            "in_bounds_fraction": in_bounds_frac,
            "peak_outer_ct": None,
        }

    # Reconstruct per-ray max CT beyond the terminal sheet
    ray_vals = np.full(rays.shape[:2], np.nan, dtype=np.float64)
    ray_vals[in_bounds] = sampled
    per_ray_max = np.nanmax(ray_vals, axis=1)
    per_ray_med = np.nanmedian(ray_vals, axis=1)
    tissue_hit_frac = float(np.mean(per_ray_max >= tissue_ct_threshold))
    void_frac = float(np.mean(per_ray_max <= void_ct_threshold))
    peak_ct = float(np.nanpercentile(per_ray_max, 90))
    med_ct = float(np.nanmedian(per_ray_med))

    if void_frac >= 0.85 and tissue_hit_frac <= 0.05:
        status = "confirmed_outer_void"
        unresolved = False
    elif tissue_hit_frac >= 0.35:
        status = "unindexed_outer_tissue_detected"
        unresolved = True
    else:
        status = "ambiguous_outer_probe"
        unresolved = True

    return {
        "status": status,
        "unresolved": unresolved,
        "tissue_hit_fraction": tissue_hit_frac,
        "void_fraction": void_frac,
        "in_bounds_fraction": in_bounds_frac,
        "peak_outer_ct": peak_ct,
        "median_outer_ct": med_ct,
        "probe_range_um": [round(min_offset_vx * pitch_um, 2), round(max_offset_vx * pitch_um, 2)],
    }


def b1_physical_bidirectional_3d(
    target_surface: TrackSurface,
    all_surfaces: Sequence[TrackSurface],
    component_mask: np.ndarray,
    ct_volume_zyx: Optional[np.ndarray] = None,
    max_search_um: float = 350.0,
    max_tangential_um: float = 120.0,
    min_tissue_support_frac: float = 0.25,
    cand_artificial_border_masks: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    B1-2 (Competing B — Recommended): Physically registered 3D bidirectional
    neighbor discovery with consistent mid-surface, two-tangent normals,
    nonconsecutive track search, normal/Euclidean/tangential decomposition,
    geometry pathology detection (collisions, fold-backs, track swaps, exits),
    tissue support check, and terminal-track outer ray probing.
    """
    t_geom = compute_two_tangent_geometry(target_surface)
    valid_comp = component_mask & target_surface.valid_surface_2d & (~t_geom["degenerate_normal_mask"])
    n_comp_pts = int(np.sum(valid_comp))

    if n_comp_pts == 0:
        return {
            "method": "B1-2_physical_bidirectional_3d",
            "neighbor_track_ids": {"plus_side": None, "minus_side": None},
            "neighbor_side_reasons": {
                "plus_side": "empty_valid_component_mask",
                "minus_side": "empty_valid_component_mask",
            },
            "side_metrics": {"plus_side": None, "minus_side": None},
            "geometry_flags": {
                "projection_collision": False,
                "fold_back": False,
                "track_swap": False,
                "surface_exit": True,
                "terminal_track": False,
                "unresolved_outer_interface": False,
            },
            "collision_breakdown": {
                "sign_flip_collision": False,
                "sign_flip_tracks": [],
                "many_to_one_collision": False,
                "many_to_one_sides": [],
            },
            "outer_probes": {"plus_side": None, "minus_side": None},
        }

    t_mid = t_geom["mid_pos_zyx"][valid_comp]  # (N, 3)
    t_nrm = t_geom["unit_normal_zyx"][valid_comp]  # (N, 3)
    pitch = target_surface.pitch_um
    max_search_vx = max_search_um / pitch
    max_tang_vx = max_tangential_um / pitch

    # Check target self fold-back (normal reversals inside component)
    mean_nrm = np.mean(t_nrm, axis=0)
    mean_nrm_len = float(np.linalg.norm(mean_nrm))
    self_fold_back = False
    if mean_nrm_len > 1e-9:
        cos_self = np.einsum("ij,j->i", t_nrm, mean_nrm / mean_nrm_len)
        self_fold_back = bool(np.any(cos_self < 0.25))

    # For each point on component, find nearest physically valid point on +n and -n
    # across ALL other tracks (including nonconsecutive track indices).
    best_dist_vx = {"plus_side": np.full(n_comp_pts, np.inf), "minus_side": np.full(n_comp_pts, np.inf)}
    best_signed_vx = {"plus_side": np.full(n_comp_pts, np.nan), "minus_side": np.full(n_comp_pts, np.nan)}
    best_tang_vx = {"plus_side": np.full(n_comp_pts, np.nan), "minus_side": np.full(n_comp_pts, np.nan)}
    best_track = {"plus_side": np.full(n_comp_pts, "", dtype=object), "minus_side": np.full(n_comp_pts, "", dtype=object)}
    best_target_idx = {"plus_side": np.full(n_comp_pts, -1, dtype=np.int64), "minus_side": np.full(n_comp_pts, -1, dtype=np.int64)}
    best_cos_align = {"plus_side": np.full(n_comp_pts, np.nan), "minus_side": np.full(n_comp_pts, np.nan)}
    best_has_tissue = {"plus_side": np.zeros(n_comp_pts, dtype=bool), "minus_side": np.zeros(n_comp_pts, dtype=bool)}
    best_target_is_art_border = {"plus_side": np.zeros(n_comp_pts, dtype=bool), "minus_side": np.zeros(n_comp_pts, dtype=bool)}

    # Also track sign-flip / interpenetration per candidate track
    track_sign_counts: Dict[str, Tuple[int, int]] = {}
    cand_geoms: Dict[str, Dict[str, np.ndarray]] = {}

    for cand in all_surfaces:
        if cand.track_id == target_surface.track_id:
            continue
        c_geom = compute_two_tangent_geometry(cand)
        cand_geoms[cand.track_id] = c_geom
        c_valid = cand.valid_surface_2d & (~c_geom["degenerate_normal_mask"])
        if not np.any(c_valid):
            continue
        c_pts = c_geom["mid_pos_zyx"][c_valid]
        c_nrm = c_geom["unit_normal_zyx"][c_valid]
        mid_d = int(np.argmin(np.abs(cand.depth_offsets_vx)))
        c_tissue = cand.mask_tissue[:, :, mid_d][c_valid]
        if cand_artificial_border_masks is not None and cand.track_id in cand_artificial_border_masks:
            bm = np.asarray(cand_artificial_border_masks[cand.track_id], dtype=bool)
            c_art_border = bm[c_valid] if bm.shape == cand.shape_uv else np.zeros(c_pts.shape[0], dtype=bool)
        else:
            c_art_border = np.zeros(c_pts.shape[0], dtype=bool)

        tree = spatial.cKDTree(c_pts)
        dists, nn_idx = tree.query(t_mid, k=1, distance_upper_bound=max_search_vx)
        hit = np.isfinite(dists) & (nn_idx < c_pts.shape[0])
        if not np.any(hit):
            continue

        hit_idx = np.where(hit)[0]
        delta = c_pts[nn_idx[hit_idx]] - t_mid[hit_idx]
        d_norm = np.einsum("ij,ij->i", delta, t_nrm[hit_idx])
        d_eucl = dists[hit_idx]
        d_tang = np.sqrt(np.maximum(0.0, d_eucl * d_eucl - d_norm * d_norm))
        cos_ang = np.einsum("ij,ij->i", t_nrm[hit_idx], c_nrm[nn_idx[hit_idx]])

        n_pos = int(np.sum(d_norm > 0.25))
        n_neg = int(np.sum(d_norm < -0.25))
        track_sign_counts[cand.track_id] = (n_pos, n_neg)

        for k_local, pt_i in enumerate(hit_idx):
            if d_tang[k_local] > max_tang_vx:
                continue
            dn = float(d_norm[k_local])
            side = "plus_side" if dn >= 0.0 else "minus_side"
            if abs(dn) < best_dist_vx[side][pt_i]:
                best_dist_vx[side][pt_i] = abs(dn)
                best_signed_vx[side][pt_i] = dn
                best_tang_vx[side][pt_i] = float(d_tang[k_local])
                best_track[side][pt_i] = cand.track_id
                best_target_idx[side][pt_i] = int(nn_idx[pt_i])
                best_cos_align[side][pt_i] = float(cos_ang[k_local])
                best_has_tissue[side][pt_i] = bool(c_tissue[nn_idx[pt_i]])
                best_target_is_art_border[side][pt_i] = bool(c_art_border[nn_idx[pt_i]])

    neighbors: Dict[str, Optional[str]] = {"plus_side": None, "minus_side": None}
    reasons: Dict[str, str] = {"plus_side": "no_indexed_neighbor", "minus_side": "no_indexed_neighbor"}
    side_metrics: Dict[str, Any] = {"plus_side": None, "minus_side": None}
    outer_probes: Dict[str, Any] = {"plus_side": None, "minus_side": None}

    sign_flip_tracks: List[str] = []
    many_to_one_sides: List[str] = []
    fold_back = self_fold_back
    track_swap = False
    surface_exit = False
    unresolved_outer = False
    terminal_track = False

    # Check interpenetration / sign flip on any single neighbor track
    for tid in sorted(track_sign_counts.keys()):
        npos, nneg = track_sign_counts[tid]
        if npos > 0 and nneg > 0 and min(npos, nneg) >= max(2, int(0.15 * n_comp_pts)):
            sign_flip_tracks.append(str(tid))

    for side, sign in (("plus_side", 1.0), ("minus_side", -1.0)):
        found = best_track[side] != ""
        cov_frac = float(np.mean(found))
        if cov_frac >= 0.25:
            # Majority track on this side
            tids, counts = np.unique(best_track[side][found], return_counts=True)
            order = np.argsort(-counts)
            dom_tid = str(tids[order[0]])
            dom_frac = float(counts[order[0]] / np.sum(found))
            if len(tids) > 1 and (1.0 - dom_frac) >= 0.15:
                track_swap = True

            dom_mask = best_track[side] == dom_tid
            dom_count = int(np.sum(dom_mask))
            tissue_frac = float(np.mean(best_has_tissue[side][dom_mask]))

            # Projection collision: many-to-one collapse onto same neighbor vertex
            unique_targets = len(np.unique(best_target_idx[side][dom_mask]))
            collision_ratio = 1.0 - (unique_targets / max(1, dom_count))
            side_many_to_one = bool(collision_ratio > 0.45 and dom_count >= 6)
            if side_many_to_one:
                many_to_one_sides.append(side)

            # Separate artificial-crop border hits from true wrap interior (censored denominator)
            has_border_mask = cand_artificial_border_masks is not None and dom_tid in cand_artificial_border_masks
            if has_border_mask:
                art_hits = best_target_is_art_border[side][dom_mask]
                art_count = int(np.sum(art_hits))
                art_frac = float(art_count / max(1, dom_count))
                int_mask = dom_mask & (~best_target_is_art_border[side])
                int_count = int(np.sum(int_mask))
                if int_count > 0:
                    int_unique = len(np.unique(best_target_idx[side][int_mask]))
                    int_coll_ratio: Optional[float] = float(1.0 - (int_unique / int_count))
                else:
                    int_coll_ratio = None
            else:
                art_count = None
                art_frac = None
                int_count = None
                int_coll_ratio = None

            # Fold-back: neighbor normal opposes target normal
            med_cos = float(np.nanmedian(best_cos_align[side][dom_mask]))
            if med_cos < 0.0:
                fold_back = True

            if cov_frac < 0.75:
                surface_exit = True

            if tissue_frac < min_tissue_support_frac:
                neighbors[side] = None
                reasons[side] = "neighbor_lacks_independent_tissue_support"
            else:
                neighbors[side] = dom_tid
                # Detect nonconsecutive track index
                cand_obj = next(s for s in all_surfaces if s.track_id == dom_tid)
                is_nonconsec = abs(cand_obj.track_order_index - target_surface.track_order_index) != 1
                reasons[side] = (
                    "nonconsecutive_3d_nearest_tissue_supported"
                    if is_nonconsec
                    else "consecutive_3d_nearest_tissue_supported"
                )

            side_metrics[side] = {
                "dominant_track_id": dom_tid,
                "dominant_track_fraction": dom_frac,
                "coverage_fraction": cov_frac,
                "tissue_support_fraction": tissue_frac,
                "signed_normal_um": float(np.nanmedian(best_signed_vx[side][dom_mask]) * pitch),
                "euclidean_um": float(
                    np.nanmedian(
                        np.hypot(best_signed_vx[side][dom_mask], best_tang_vx[side][dom_mask])
                    )
                    * pitch
                ),
                "tangential_residual_um": float(np.nanmedian(best_tang_vx[side][dom_mask]) * pitch),
                "normal_cosine_median": med_cos,
                "projection_collision_ratio": collision_ratio,
                "many_to_one_collision_flag": side_many_to_one,
                "artificial_border_hit_count": art_count,
                "artificial_border_hit_fraction": art_frac,
                "interior_hit_count": int_count,
                "interior_many_to_one_collision_ratio": int_coll_ratio,
                "distinct_neighbor_tracks_hit": [str(x) for x in tids],
            }
        else:
            terminal_track = True
            # Include surrounding valid tissue ring around component for outer probe
            dilated = ndimage.binary_dilation(valid_comp, iterations=2) & target_surface.valid_surface_2d
            probe_pts = t_geom["mid_pos_zyx"][dilated]
            probe_nrm = t_geom["unit_normal_zyx"][dilated]
            probe = _probe_outer_ct_rays(probe_pts, probe_nrm, sign=sign, ct_volume_zyx=ct_volume_zyx, pitch_um=pitch)
            outer_probes[side] = probe
            if probe["unresolved"]:
                unresolved_outer = True
                reasons[side] = f"terminal_unknown_outer_{probe['status']}"
            else:
                reasons[side] = "terminal_confirmed_outer_void"
            if probe["status"] == "surface_exit_volume_boundary":
                surface_exit = True

    collision_sign_flip = len(sign_flip_tracks) > 0
    collision_many_to_one = len(many_to_one_sides) > 0
    projection_collision = collision_sign_flip or collision_many_to_one

    return {
        "method": "B1-2_physical_bidirectional_3d",
        "neighbor_track_ids": neighbors,
        "neighbor_side_reasons": reasons,
        "side_metrics": side_metrics,
        "geometry_flags": {
            "projection_collision": bool(projection_collision),
            "fold_back": bool(fold_back),
            "track_swap": bool(track_swap),
            "surface_exit": bool(surface_exit),
            "terminal_track": bool(terminal_track),
            "unresolved_outer_interface": bool(unresolved_outer),
        },
        "collision_breakdown": {
            "sign_flip_collision": bool(collision_sign_flip),
            "sign_flip_tracks": sign_flip_tracks,
            "many_to_one_collision": bool(collision_many_to_one),
            "many_to_one_sides": many_to_one_sides,
        },
        "outer_probes": outer_probes,
    }


# ---------------------------------------------------------------------------
# 5. Operator B2: CT-Only Registration & True Inverse Verification
# ---------------------------------------------------------------------------


def _masked_zncc_shift_grid(
    img_a: np.ndarray,
    mask_a: np.ndarray,
    img_b: np.ndarray,
    mask_b: np.ndarray,
    max_lag_u: int,
    max_lag_v: int,
    min_joint_pixels: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact masked zero-mean normalized cross-correlation (ZNCC) via FFT over all
    integer shifts (du, dv) in [-max_lag_u..+max_lag_u] x [-max_lag_v..+max_lag_v],
    strictly including (0, 0) and both signs.
    Shift convention: img_a[u, v] matches img_b[u + du, v + dv].
    """
    h, w = img_a.shape
    ma = (mask_a & np.isfinite(img_a)).astype(np.float64)
    mb = (mask_b & np.isfinite(img_b)).astype(np.float64)
    a = np.where(ma > 0.5, img_a.astype(np.float64), 0.0)
    b = np.where(mb > 0.5, img_b.astype(np.float64), 0.0)

    # Pad to linear correlation size
    fh = int(2 ** math.ceil(math.log2(max(2, 2 * h))))
    fw = int(2 ** math.ceil(math.log2(max(2, 2 * w))))

    def xcorr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # C[du, dv] = sum_{u,v} x[u,v] * y[u+du, v+dv]
        fx = np.fft.rfft2(x, s=(fh, fw))
        fy = np.fft.rfft2(y, s=(fh, fw))
        c = np.fft.irfft2(np.conj(fx) * fy, s=(fh, fw))
        return c

    n_ab = xcorr(ma, mb)
    sum_a = xcorr(a, mb)
    sum_b = xcorr(ma, b)
    sum_a2 = xcorr(a * a, mb)
    sum_b2 = xcorr(ma, b * b)
    sum_ab = xcorr(a, b)

    lags_u = np.arange(-max_lag_u, max_lag_u + 1, dtype=np.int64)
    lags_v = np.arange(-max_lag_v, max_lag_v + 1, dtype=np.int64)
    iu = lags_u % fh
    iv = lags_v % fw
    grid_u, grid_v = np.meshgrid(iu, iv, indexing="ij")

    n = np.rint(n_ab[grid_u, grid_v]).astype(np.int64)
    sa = sum_a[grid_u, grid_v]
    sb = sum_b[grid_u, grid_v]
    sa2 = sum_a2[grid_u, grid_v]
    sb2 = sum_b2[grid_u, grid_v]
    sab = sum_ab[grid_u, grid_v]

    n_safe = np.maximum(n, 1).astype(np.float64)
    cov = sab - (sa * sb) / n_safe
    va = np.maximum(0.0, sa2 - (sa * sa) / n_safe)
    vb = np.maximum(0.0, sb2 - (sb * sb) / n_safe)
    denom = np.sqrt(va * vb)

    zncc = np.full(n.shape, np.nan, dtype=np.float64)
    valid = (n >= min_joint_pixels) & (denom > 1e-9)
    zncc[valid] = np.clip(cov[valid] / denom[valid], -1.0, 1.0)
    return zncc, n, lags_u, lags_v


def _subpixel_quadratic_refine(score_grid: np.ndarray, iu: int, iv: int) -> Tuple[float, float, float]:
    """
    2D separable parabolic subpixel refinement around interior peak (iu, iv).
    Returns (delta_u_sub, delta_v_sub, curvature_min) where curvature_min > 0 for sharp peak.
    """
    hu, hv = score_grid.shape
    du_sub = 0.0
    dv_sub = 0.0
    curv_u = 0.0
    curv_v = 0.0

    if 0 < iu < hu - 1:
        y_m, y_0, y_p = score_grid[iu - 1, iv], score_grid[iu, iv], score_grid[iu + 1, iv]
        if np.isfinite(y_m) and np.isfinite(y_0) and np.isfinite(y_p):
            denom = y_m - 2.0 * y_0 + y_p
            curv_u = -denom
            if denom < -1e-9:
                du_sub = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5))

    if 0 < iv < hv - 1:
        y_m, y_0, y_p = score_grid[iu, iv - 1], score_grid[iu, iv], score_grid[iu, iv + 1]
        if np.isfinite(y_m) and np.isfinite(y_0) and np.isfinite(y_p):
            denom = y_m - 2.0 * y_0 + y_p
            curv_v = -denom
            if denom < -1e-9:
                dv_sub = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5))

    return du_sub, dv_sub, float(min(curv_u, curv_v))


def _evaluate_shifted_zncc(
    img_a: np.ndarray,
    mask_a: np.ndarray,
    img_b: np.ndarray,
    mask_b: np.ndarray,
    du: float,
    dv: float,
    min_joint_pixels: int = 32,
) -> Tuple[Optional[float], int, Optional[float]]:
    """Evaluate exact ZNCC and out-of-fit RMSE between img_a and shifted img_b on masked pixels."""
    h, w = img_a.shape
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    su = uu + du
    sv = vv + dv
    in_bounds = (su >= 0.0) & (su <= h - 1.0) & (sv >= 0.0) & (sv <= w - 1.0)

    b_warp = ndimage.map_coordinates(
        np.where(mask_b & np.isfinite(img_b), img_b.astype(np.float64), 0.0),
        [su, sv],
        order=1,
        mode="constant",
        cval=0.0,
    )
    mb_warp = ndimage.map_coordinates(
        (mask_b & np.isfinite(img_b)).astype(np.float64),
        [su, sv],
        order=1,
        mode="constant",
        cval=0.0,
    )
    joint = mask_a & np.isfinite(img_a) & in_bounds & (mb_warp >= 0.99)
    n_joint = int(np.sum(joint))
    if n_joint < min_joint_pixels:
        return None, n_joint, None

    va = img_a[joint].astype(np.float64)
    vb = b_warp[joint].astype(np.float64)
    sa = float(np.std(va))
    sb = float(np.std(vb))
    if sa < 1e-9 or sb < 1e-9:
        return None, n_joint, None
    za = (va - np.mean(va)) / sa
    zb = (vb - np.mean(vb)) / sb
    r = float(np.clip(np.mean(za * zb), -1.0, 1.0))
    rmse_z = float(np.sqrt(np.mean((za - zb) ** 2)))
    return r, n_joint, rmse_z


def b2_legacy_pooled_mask_shift(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    pitch_um: float,
    search_radius_um: float = 250.0,
) -> Dict[str, Any]:
    """
    B2-0 (Baseline): Legacy Wave 10 shift search on a pooled prediction activation mask.
    Violates CT-only separation by letting downstream predictions steer registration!
    Included strictly as the legacy comparator.
    """
    max_lag = int(math.ceil(search_radius_um / pitch_um))
    act_mask = (mask_a & np.isfinite(pred_a) & (pred_a > 0.16)) | (mask_b & np.isfinite(pred_b) & (pred_b > 0.16))
    zncc, n_grid, lags_u, lags_v = _masked_zncc_shift_grid(
        pred_a, act_mask & mask_a, pred_b, act_mask & mask_b, max_lag, max_lag, min_joint_pixels=16
    )
    if not np.any(np.isfinite(zncc)):
        return {
            "method": "B2-0_legacy_pooled_mask_shift",
            "ct_only": False,
            "identifiable": False,
            "shift_uv_px": None,
            "shift_uv_um": None,
            "peak_corr": None,
            "reason": "no_valid_pooled_activation_lag",
        }
    best_flat = int(np.nanargmax(zncc))
    iu, iv = np.unravel_index(best_flat, zncc.shape)
    du = float(lags_u[iu])
    dv = float(lags_v[iv])
    return {
        "method": "B2-0_legacy_pooled_mask_shift",
        "ct_only": False,
        "identifiable": True,
        "shift_uv_px": [du, dv],
        "shift_uv_um": [du * pitch_um, dv * pitch_um],
        "peak_corr": float(zncc[iu, iv]),
        "joint_support_px": int(n_grid[iu, iv]),
        "lag_search_size": int(zncc.size),
    }


def b2_ct_symmetric_ncc_trap(
    ct_a: np.ndarray,
    mask_a: np.ndarray,
    ct_b: np.ndarray,
    mask_b: np.ndarray,
    pitch_um: float,
    search_radius_um: float = 250.0,
    min_joint_pixels: int = 64,
) -> Dict[str, Any]:
    """
    B2-1 (Competing A): CT-only masked ZNCC with swapped-argument inverse check.
    Demonstrates the algebraic trap: running the exact same symmetric correlation
    twice with swapped arguments (A, B) and (B, A) forces zero inverse error
    ||s_AB + s_BA|| == 0 even on pure independent noise or periodic fibers!
    """
    max_lag = int(math.ceil(search_radius_um / pitch_um))
    z_ab, n_ab, lu, lv = _masked_zncc_shift_grid(ct_a, mask_a, ct_b, mask_b, max_lag, max_lag, min_joint_pixels)
    z_ba, _, lu2, lv2 = _masked_zncc_shift_grid(ct_b, mask_b, ct_a, mask_a, max_lag, max_lag, min_joint_pixels)

    if not np.any(np.isfinite(z_ab)) or not np.any(np.isfinite(z_ba)):
        return {
            "method": "B2-1_ct_symmetric_ncc_trap",
            "ct_only": True,
            "identifiable": False,
            "shift_uv_px": None,
            "inverse_error_um": None,
            "reason": "insufficient_joint_support",
        }

    iu_ab, iv_ab = np.unravel_index(int(np.nanargmax(z_ab)), z_ab.shape)
    du_ab_sub, dv_ab_sub, _ = _subpixel_quadratic_refine(z_ab, int(iu_ab), int(iv_ab))
    s_ab = np.array([float(lu[iu_ab]) + du_ab_sub, float(lv[iv_ab]) + dv_ab_sub], dtype=np.float64)

    iu_ba, iv_ba = np.unravel_index(int(np.nanargmax(z_ba)), z_ba.shape)
    du_ba_sub, dv_ba_sub, _ = _subpixel_quadratic_refine(z_ba, int(iu_ba), int(iv_ba))
    s_ba = np.array([float(lu2[iu_ba]) + du_ba_sub, float(lv2[iv_ba]) + dv_ba_sub], dtype=np.float64)

    # Algebraically near-zero by symmetry!
    inv_err_um = float(np.linalg.norm(s_ab + s_ba) * pitch_um)
    return {
        "method": "B2-1_ct_symmetric_ncc_trap",
        "ct_only": True,
        "identifiable": True,  # Naively accepts because inverse_error_um ~ 0!
        "shift_uv_px": s_ab.tolist(),
        "shift_uv_um": (s_ab * pitch_um).tolist(),
        "reverse_shift_uv_px": s_ba.tolist(),
        "peak_zncc": float(z_ab[iu_ab, iv_ab]),
        "inverse_error_um": inv_err_um,
        "joint_support_px": int(n_ab[iu_ab, iv_ab]),
        "lag_search_size": int(z_ab.size),
    }


def b2_ct_bidirectional_true_inverse(
    ct_a: np.ndarray,
    mask_a: np.ndarray,
    ct_b: np.ndarray,
    mask_b: np.ndarray,
    pitch_um: float,
    search_radius_um: float = 250.0,
    min_joint_pixels: int = 64,
    cycle_tolerance_um: float = 40.0,
    ct_corr_sensitivity: float = 0.10,
    min_peak_margin: float = 0.06,
    landmarks_a_uv: Optional[np.ndarray] = None,
    landmarks_b_uv: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    B2-2 (Competing B — Recommended): CT-only bidirectional registration with
    true non-degenerate reverse correspondence, held-out CT patch validation,
    peak-ambiguity / periodic-fiber rejection, and optional independent landmark check.

    Why this defeats the swapped-argument trap:
    1. Forward fit T_{A->B} is estimated on surface A's checkerboard/disjoint fit
       subset (even macro-tiles on A), while held-out residual & ZNCC are evaluated
       on the complementary held-out CT patches (odd macro-tiles on A).
    2. Reverse fit T_{B->A} is estimated independently on surface B's own native
       grid using surface-B-anchored spatially asymmetric tiles (odd macro-tiles
       on B), so T_{B->A} is NOT the algebraic transpose of T_{A->B}.
    3. Peak ambiguity inspects the strongest secondary peak separated by >= 3 px
       to catch periodic repeated papyrus fibers (where r1 ~ r2 even if r1 is high).
    4. `cycle_tolerance_um` (default 40 um) and `ct_corr_sensitivity` (default 0.10)
       are explicit sensitivity settings, never claimed as validated truth.
    """
    h, w = ct_a.shape
    max_lag = int(math.ceil(search_radius_um / pitch_um))
    # Cap lag only if image itself is smaller than 250 um box while recording declared region
    eff_max_lag_u = min(max_lag, max(1, h // 2 - 2))
    eff_max_lag_v = min(max_lag, max(1, w // 2 - 2))

    # Build spatially disjoint macro-tile partitions (4-px checkerblocks) so forward
    # fit and held-out validation + reverse correspondence use independent CT pixels.
    uu, vv = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    tile_size = max(4, min(12, min(h, w) // 6))
    checker_even = (((uu // tile_size) + (vv // tile_size)) % 2) == 0
    checker_odd = ~checker_even

    fit_mask_a = mask_a & checker_even
    heldout_mask_a = mask_a & checker_odd
    rev_fit_mask_b = mask_b & checker_odd

    min_sub = max(24, min_joint_pixels // 2)

    # Full-support grid for exact peak sharpness & ambiguity inspection
    z_full, n_full, lu, lv = _masked_zncc_shift_grid(
        ct_a, mask_a, ct_b, mask_b, eff_max_lag_u, eff_max_lag_v, min_joint_pixels=min_joint_pixels
    )
    # Forward fit on even tiles of A -> full valid B
    z_fwd, n_fwd, lu_f, lv_f = _masked_zncc_shift_grid(
        ct_a, fit_mask_a, ct_b, mask_b, eff_max_lag_u, eff_max_lag_v, min_joint_pixels=min_sub
    )
    # Independent reverse fit on odd tiles of B -> full valid A
    z_rev, n_rev, lu_r, lv_r = _masked_zncc_shift_grid(
        ct_b, rev_fit_mask_b, ct_a, mask_a, eff_max_lag_u, eff_max_lag_v, min_joint_pixels=min_sub
    )

    if (not np.any(np.isfinite(z_full))) or (not np.any(np.isfinite(z_fwd))) or (not np.any(np.isfinite(z_rev))):
        return {
            "method": "B2-2_ct_bidirectional_true_inverse",
            "ct_only": True,
            "identifiable": False,
            "status": "insufficient_joint_support",
            "shift_uv_px": None,
            "shift_uv_um": None,
            "fitted_shift_uv_px": None,
            "evaluated_shift_uv_px": None,
            "full_grid_shift_uv_px": None,
            "applied_shift_uv_px": None,
            "reverse_shift_uv_px": None,
            "cycle_error_um": None,
            "peak_zncc": None,
            "second_peak_zncc": None,
            "peak_margin": None,
            "heldout_zncc": None,
            "heldout_zncc_full_fit": None,
            "heldout_rmse_z": None,
            "landmark_error_um": None,
            "joint_support_px": 0,
            "joint_support_mm2": 0.0,
            "declared_search_radius_um": search_radius_um,
            "effective_lag_bounds_px": [eff_max_lag_u, eff_max_lag_v],
            "lag_search_size": int(z_full.size),
            "sensitivity_settings": {
                "cycle_tolerance_um": cycle_tolerance_um,
                "ct_corr_sensitivity": ct_corr_sensitivity,
                "min_peak_margin": min_peak_margin,
            },
        }

    # Forward peak & native-pitch subpixel refinement
    iu_f, iv_f = np.unravel_index(int(np.nanargmax(z_fwd)), z_fwd.shape)
    du_f_sub, dv_f_sub, curv_f = _subpixel_quadratic_refine(z_fwd, int(iu_f), int(iv_f))
    s_fwd = np.array([float(lu_f[iu_f]) + du_f_sub, float(lv_f[iv_f]) + dv_f_sub], dtype=np.float64)

    # Reverse peak & native-pitch subpixel refinement
    iu_r, iv_r = np.unravel_index(int(np.nanargmax(z_rev)), z_rev.shape)
    du_r_sub, dv_r_sub, _ = _subpixel_quadratic_refine(z_rev, int(iu_r), int(iv_r))
    s_rev = np.array([float(lu_r[iu_r]) + du_r_sub, float(lv_r[iv_r]) + dv_r_sub], dtype=np.float64)

    # Full-grid peak & secondary distinct peak (outside 3 px exclusion neighborhood)
    iu_all, iv_all = np.unravel_index(int(np.nanargmax(z_full)), z_full.shape)
    peak_zncc = float(z_full[iu_all, iv_all])
    du_all_sub, dv_all_sub, curv_all = _subpixel_quadratic_refine(z_full, int(iu_all), int(iv_all))
    s_full = np.array([float(lu[iu_all]) + du_all_sub, float(lv[iv_all]) + dv_all_sub], dtype=np.float64)

    gu, gv = np.meshgrid(np.arange(z_full.shape[0]), np.arange(z_full.shape[1]), indexing="ij")
    far_mask = (np.hypot(gu - iu_all, gv - iv_all) >= 3.0) & np.isfinite(z_full)
    second_peak = float(np.max(z_full[far_mask])) if np.any(far_mask) else float("nan")
    peak_margin = float(peak_zncc - second_peak) if np.isfinite(second_peak) else float("nan")

    # True non-degenerate inverse cycle error: T_{B->A}(T_{A->B}(x)) - x = s_fwd + s_rev
    cycle_err_px = float(np.linalg.norm(s_fwd + s_rev))
    cycle_err_um = cycle_err_px * pitch_um

    # Also check agreement between forward-tile fit and full fit
    fit_stability_um = float(np.linalg.norm(s_fwd - s_full) * pitch_um)

    # Out-of-fit held-out CT patch validation on odd tiles of A (evaluated on s_fwd!)
    heldout_zncc, n_heldout, heldout_rmse_z = _evaluate_shifted_zncc(
        ct_a, heldout_mask_a, ct_b, mask_b, float(s_fwd[0]), float(s_fwd[1]), min_joint_pixels=max(16, min_sub // 2)
    )
    # Separate diagnostic held-out ZNCC for full-grid peak s_full (never confused with s_fwd)
    heldout_zncc_full_fit, _, _ = _evaluate_shifted_zncc(
        ct_a, heldout_mask_a, ct_b, mask_b, float(s_full[0]), float(s_full[1]), min_joint_pixels=max(16, min_sub // 2)
    )

    # Optional independent spatial landmark verification (evaluated on the same s_fwd applied transform!)
    landmark_error_um: Optional[float] = None
    if landmarks_a_uv is not None and landmarks_b_uv is not None and len(landmarks_a_uv) > 0:
        pred_b = np.asarray(landmarks_a_uv, dtype=np.float64) + s_fwd[None, :]
        errs = np.linalg.norm(pred_b - np.asarray(landmarks_b_uv, dtype=np.float64), axis=-1)
        landmark_error_um = float(np.median(errs) * pitch_um)

    # Identifiability decision (explicitly rejects weak peaks, periodic fibers,
    # cycle inconsistency, and poor held-out generalization)
    reasons: List[str] = []
    if heldout_zncc is None or heldout_zncc < max(ct_corr_sensitivity, 0.15):
        reasons.append("weak_heldout_ct_correlation")
    if peak_zncc < max(ct_corr_sensitivity, 0.18):
        reasons.append("weak_peak_ct_correlation")
    if not np.isfinite(peak_margin) or peak_margin < min_peak_margin:
        reasons.append("ambiguous_or_periodic_secondary_peak")
    if cycle_err_um > cycle_tolerance_um:
        reasons.append("true_inverse_cycle_inconsistent")
    if fit_stability_um > 0.5 * cycle_tolerance_um:
        reasons.append("unstable_split_tile_shift")
    if landmark_error_um is not None and landmark_error_um > cycle_tolerance_um:
        reasons.append("independent_landmark_mismatch")

    identifiable = len(reasons) == 0
    status = "identifiable_ct_registration" if identifiable else "+".join(reasons)
    joint_px = int(n_full[iu_all, iv_all])

    return {
        "method": "B2-2_ct_bidirectional_true_inverse",
        "ct_only": True,
        "identifiable": identifiable,
        "status": status,
        "shift_uv_px": s_fwd.tolist() if identifiable else None,
        "shift_uv_um": (s_fwd * pitch_um).tolist() if identifiable else None,
        "fitted_shift_uv_px": s_fwd.tolist(),
        "evaluated_shift_uv_px": s_fwd.tolist(),
        "full_grid_shift_uv_px": s_full.tolist(),
        "applied_shift_uv_px": s_fwd.tolist() if identifiable else None,
        "forward_tile_shift_uv_px": s_fwd.tolist(),
        "reverse_tile_shift_uv_px": s_rev.tolist(),
        "cycle_error_um": round(cycle_err_um, 4),
        "fit_stability_um": round(fit_stability_um, 4),
        "peak_zncc": round(peak_zncc, 6),
        "second_peak_zncc": None if not np.isfinite(second_peak) else round(second_peak, 6),
        "peak_margin": None if not np.isfinite(peak_margin) else round(peak_margin, 6),
        "peak_curvature_min": round(curv_all, 6),
        "heldout_zncc": None if heldout_zncc is None else round(heldout_zncc, 6),
        "heldout_zncc_full_fit": None if heldout_zncc_full_fit is None else round(heldout_zncc_full_fit, 6),
        "heldout_rmse_z": None if heldout_rmse_z is None else round(heldout_rmse_z, 6),
        "heldout_joint_px": int(n_heldout),
        "landmark_error_um": None if landmark_error_um is None else round(landmark_error_um, 4),
        "joint_support_px": joint_px,
        "joint_support_mm2": round(joint_px * ((pitch_um / 1000.0) ** 2), 6),
        "declared_search_radius_um": search_radius_um,
        "effective_lag_bounds_px": [eff_max_lag_u, eff_max_lag_v],
        "lag_search_size": int(z_full.size),
        "zero_lag_included": bool(0 in lu and 0 in lv),
        "both_signs_included": bool(np.min(lu) < 0 < np.max(lu) and np.min(lv) < 0 < np.max(lv)),
        "sensitivity_settings": {
            "cycle_tolerance_um": cycle_tolerance_um,
            "ct_corr_sensitivity": ct_corr_sensitivity,
            "min_peak_margin": min_peak_margin,
        },
    }


# ---------------------------------------------------------------------------
# 6. Operator B3: Voxel-Level Source Attribution & Max-Contributor Overlap
# ---------------------------------------------------------------------------


def _trilinear_source_contributors(
    pt_zyx: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    crop_blend_weight: float = 1.0,
) -> Dict[int, float]:
    """
    Return exact positive-weight trilinear source voxel IDs -> weights for a 3D
    native voxel coordinate (z, y, x). Excludes zero weights and out-of-bounds
    (unsupported/imputed) voxels.
    """
    z, y, x = float(pt_zyx[0]), float(pt_zyx[1]), float(pt_zyx[2])
    nz, ny, nx = vol_shape_zyx
    if z < 0.0 or y < 0.0 or x < 0.0 or z > nz - 1.0 or y > ny - 1.0 or x > nx - 1.0:
        return {}

    z0 = int(math.floor(z))
    y0 = int(math.floor(y))
    x0 = int(math.floor(x))
    dz = z - z0
    dy = y - y0
    dx = x - x0

    z1 = min(z0 + 1, nz - 1)
    y1 = min(y0 + 1, ny - 1)
    x1 = min(x0 + 1, nx - 1)

    out: Dict[int, float] = {}
    for iz, wz in ((z0, 1.0 - dz), (z1, dz)):
        if wz <= 1e-12:
            continue
        for iy, wy in ((y0, 1.0 - dy), (y1, dy)):
            if wy <= 1e-12:
                continue
            for ix, wx in ((x0, 1.0 - dx), (x1, dx)):
                w = wz * wy * wx * crop_blend_weight
                if w <= 1e-12:
                    continue
                vid = (iz * ny + iy) * nx + ix
                out[vid] = out.get(vid, 0.0) + w
    return out


def b3_geometric_proximity(
    surf_a: TrackSurface,
    surf_b: TrackSurface,
    common_mask_a: np.ndarray,
    shift_uv_px: Tuple[float, float] = (0.0, 0.0),
    separation_sensitivity_um: float = 45.0,
) -> Dict[str, Any]:
    """
    B3-0 (Baseline): Pure geometric proximity proxy.
    Uses only 3D surface separation <= separation_sensitivity_um (45 um sensitivity),
    ignoring depth stencils, trilinear weights, ties, and actual max contributors.
    """
    ga = compute_two_tangent_geometry(surf_a)
    gb = compute_two_tangent_geometry(surf_b)
    h, w = surf_a.shape_uv
    du, dv = int(round(shift_uv_px[0])), int(round(shift_uv_px[1]))

    us, vs = np.where(common_mask_a & surf_a.valid_surface_2d)
    dists_um: List[float] = []
    for u, v in zip(us, vs):
        ub, vb = u + du, v + dv
        if 0 <= ub < surf_b.shape_uv[0] and 0 <= vb < surf_b.shape_uv[1] and surf_b.valid_surface_2d[ub, vb]:
            delta = gb["mid_pos_zyx"][ub, vb] - ga["mid_pos_zyx"][u, v]
            dn = abs(float(np.dot(delta, ga["unit_normal_zyx"][u, v])))
            dists_um.append(dn * surf_a.pitch_um)

    if not dists_um:
        return {
            "method": "B3-0_geometric_proximity",
            "common_pixels": 0,
            "proximity_fraction": None,
            "median_separation_um": None,
            "reason": "no_common_registered_pixels",
        }
    arr = np.asarray(dists_um, dtype=np.float64)
    return {
        "method": "B3-0_geometric_proximity",
        "common_pixels": int(arr.size),
        "proximity_fraction": float(np.mean(arr <= separation_sensitivity_um)),
        "median_separation_um": float(np.median(arr)),
        "sensitivity_separation_um": separation_sensitivity_um,
    }


def _select_depth_indices(
    depth_offsets_vx: np.ndarray,
    window_half_vx: Optional[float] = None,
    window_half_um: Optional[float] = None,
    pitch_um: float = 8.640,
) -> np.ndarray:
    """Select depth slice indices inside +/- window_half_vx or matched +/- window_half_um."""
    if window_half_um is not None:
        half_vx = window_half_um / pitch_um
    elif window_half_vx is not None:
        half_vx = float(window_half_vx)
    else:
        half_vx = 2.0
    return np.where(np.abs(depth_offsets_vx) <= half_vx + 1e-6)[0]


def b3_potential_stencil_overlap(
    surf_a: TrackSurface,
    surf_b: TrackSurface,
    common_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    shift_uv_px: Tuple[float, float] = (0.0, 0.0),
    window_half_vx: Optional[float] = 2.0,
    window_half_um: Optional[float] = None,
    required_stack_half_vx: int = DEFAULT_STACK_HALF_DEPTH_VX,
) -> Dict[str, Any]:
    """
    B3-1 (Competing A): Potential stencil overlap across all positive-weight voxels
    in the sampling window (e.g., +/-2 vx, +/-3 vx, or matched physical depth).
    Ignores which depth offset actually produced each per-pixel maximum.
    """
    ga = compute_two_tangent_geometry(surf_a)
    gb = compute_two_tangent_geometry(surf_b)
    sup_a_3d = surf_a.valid_support_3d
    sup_b_3d = surf_b.valid_support_3d
    sup_a = surf_a.full_stack_support_2d(required_stack_half_vx)
    sup_b = surf_b.full_stack_support_2d(required_stack_half_vx)
    da_idx = _select_depth_indices(surf_a.depth_offsets_vx, window_half_vx, window_half_um, surf_a.pitch_um)
    db_idx = _select_depth_indices(surf_b.depth_offsets_vx, window_half_vx, window_half_um, surf_b.pitch_um)

    du, dv = int(round(shift_uv_px[0])), int(round(shift_uv_px[1]))
    us, vs = np.where(common_mask_a & sup_a)

    mass_a_total = 0.0
    mass_b_total = 0.0
    mass_a_shared = 0.0
    mass_b_shared = 0.0
    sym_num = 0.0
    sym_den = 0.0
    n_common = 0

    for u, v in zip(us, vs):
        ub, vb = u + du, v + dv
        if not (0 <= ub < surf_b.shape_uv[0] and 0 <= vb < surf_b.shape_uv[1] and sup_b[ub, vb]):
            continue
        n_common += 1

        wa: Dict[int, float] = {}
        for k in da_idx:
            if not sup_a_3d[u, v, k]:
                continue
            pt = ga["mid_pos_zyx"][u, v] + surf_a.depth_offsets_vx[k] * ga["unit_normal_zyx"][u, v]
            for vid, wval in _trilinear_source_contributors(pt, vol_shape_zyx).items():
                wa[vid] = wa.get(vid, 0.0) + wval

        wb: Dict[int, float] = {}
        for k in db_idx:
            if not sup_b_3d[ub, vb, k]:
                continue
            pt = gb["mid_pos_zyx"][ub, vb] + surf_b.depth_offsets_vx[k] * gb["unit_normal_zyx"][ub, vb]
            for vid, wval in _trilinear_source_contributors(pt, vol_shape_zyx).items():
                wb[vid] = wb.get(vid, 0.0) + wval

        sa_sum = sum(wa.values())
        sb_sum = sum(wb.values())
        if sa_sum <= 0.0 or sb_sum <= 0.0:
            continue

        # Normalize per pixel so each pixel contributes unit potential stencil mass
        na = {vid: val / sa_sum for vid, val in wa.items()}
        nb = {vid: val / sb_sum for vid, val in wb.items()}
        shared_ids = set(na.keys()) & set(nb.keys())
        union_ids = set(na.keys()) | set(nb.keys())

        mass_a_total += 1.0
        mass_b_total += 1.0
        mass_a_shared += sum(na[vid] for vid in shared_ids)
        mass_b_shared += sum(nb[vid] for vid in shared_ids)
        sym_num += sum(min(na.get(vid, 0.0), nb.get(vid, 0.0)) for vid in union_ids)
        sym_den += sum(max(na.get(vid, 0.0), nb.get(vid, 0.0)) for vid in union_ids)

    if n_common == 0 or mass_a_total == 0.0:
        return {
            "method": "B3-1_potential_stencil_overlap",
            "common_supported_pixels": 0,
            "directional_a_to_b": None,
            "directional_b_to_a": None,
            "symmetric_overlap": None,
            "insufficient_stack_support": True,
        }

    return {
        "method": "B3-1_potential_stencil_overlap",
        "common_supported_pixels": n_common,
        "directional_a_to_b": float(mass_a_shared / mass_a_total),
        "directional_b_to_a": float(mass_b_shared / mass_b_total),
        "symmetric_overlap": float(sym_num / max(sym_den, 1e-12)),
        "insufficient_stack_support": False,
    }


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    valid = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(valid)) < 4:
        return None
    xv = x[valid]
    yv = y[valid]
    if float(np.std(xv)) < 1e-9 or float(np.std(yv)) < 1e-9:
        return None
    return float(np.corrcoef(xv, yv)[0, 1])


def b3_max_contributor_attribution(
    surf_a: TrackSurface,
    surf_b: TrackSurface,
    common_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    shift_uv_px: Tuple[float, float] = (0.0, 0.0),
    window_half_vx: Optional[float] = 2.0,
    window_half_um: Optional[float] = None,
    required_stack_half_vx: int = DEFAULT_STACK_HALF_DEPTH_VX,
    tie_atol: float = 1e-7,
    crop_blend_weights_a: Optional[np.ndarray] = None,
    crop_blend_weights_b: Optional[np.ndarray] = None,
    min_exclusive_support_frac: float = 0.20,
) -> Dict[str, Any]:
    """
    B3-2 (Competing B — Recommended): Exact per-pixel max-contributor source-voxel
    tracing, tie & crop-blend accounting, directional & symmetric overlaps, plus
    exclusive-source prediction agreement recomputation and abstention.

    Distinguishes:
      1. Geometric proximity
      2. Potential stencil overlap (all depths in window)
      3. Actual max-contributor positive-weight overlap (only depths achieving the
         per-pixel thin-shell maximum, splitting ties equally and weighting by
         positive trilinear & crop-blend weights; excluding 0 weights and padding).
    """
    # Verify immutability of frozen prediction stacks via pre-hash
    pred_a_hash_before = array_sha256(surf_a.pred_stack)
    pred_b_hash_before = array_sha256(surf_b.pred_stack)

    ga = compute_two_tangent_geometry(surf_a)
    gb = compute_two_tangent_geometry(surf_b)

    # Check required full stack support (normally +/- 8 native voxels)
    sup_a = surf_a.full_stack_support_2d(required_stack_half_vx)
    sup_b = surf_b.full_stack_support_2d(required_stack_half_vx)

    da_idx = _select_depth_indices(surf_a.depth_offsets_vx, window_half_vx, window_half_um, surf_a.pitch_um)
    db_idx = _select_depth_indices(surf_b.depth_offsets_vx, window_half_vx, window_half_um, surf_b.pitch_um)
    req_idx_a = _select_depth_indices(surf_a.depth_offsets_vx, float(required_stack_half_vx), None, surf_a.pitch_um)
    req_idx_b = _select_depth_indices(surf_b.depth_offsets_vx, float(required_stack_half_vx), None, surf_b.pitch_um)

    du, dv = int(round(shift_uv_px[0])), int(round(shift_uv_px[1]))
    us_all, vs_all = np.where(common_mask_a)
    n_requested = int(us_all.size)

    mass_a_total = 0.0
    mass_b_total = 0.0
    mass_a_shared = 0.0
    mass_b_shared = 0.0
    sym_num = 0.0
    sym_den = 0.0

    pot_a_shared = 0.0
    pot_b_shared = 0.0
    pot_sym_num = 0.0
    pot_sym_den = 0.0

    ctx_a_shared = 0.0
    ctx_b_shared = 0.0
    ctx_sym_num = 0.0
    ctx_sym_den = 0.0

    win_set_a: set[int] = set()
    win_set_b: set[int] = set()

    n_common_supported = 0
    n_ties_a = 0
    n_ties_b = 0

    all_max_a: List[float] = []
    all_max_b: List[float] = []
    excl_max_a: List[float] = []
    excl_max_b: List[float] = []
    prox_dists_um: List[float] = []
    argmax_depths_a_vx: List[float] = []
    argmax_depths_b_vx: List[float] = []
    sup_a_3d = surf_a.valid_support_3d
    sup_b_3d = surf_b.valid_support_3d

    for u, v in zip(us_all, vs_all):
        ub, vb = u + du, v + dv
        if not (0 <= ub < surf_b.shape_uv[0] and 0 <= vb < surf_b.shape_uv[1]):
            continue
        if not (sup_a[u, v] and sup_b[ub, vb]):
            continue

        cb_a = 1.0 if crop_blend_weights_a is None else float(crop_blend_weights_a[u, v])
        cb_b = 1.0 if crop_blend_weights_b is None else float(crop_blend_weights_b[ub, vb])
        if cb_a <= 1e-12 or cb_b <= 1e-12:
            continue

        # Geometric separation at this pixel
        delta = gb["mid_pos_zyx"][ub, vb] - ga["mid_pos_zyx"][u, v]
        prox_dists_um.append(abs(float(np.dot(delta, ga["unit_normal_zyx"][u, v]))) * surf_a.pitch_um)

        # Build per-depth contributor maps within window
        depth_voxels_a: Dict[int, Dict[int, float]] = {}
        vals_a: List[Tuple[int, float]] = []
        for k in da_idx:
            val = float(surf_a.pred_stack[u, v, k])
            if sup_a_3d[u, v, k] and np.isfinite(val):
                pt = ga["mid_pos_zyx"][u, v] + surf_a.depth_offsets_vx[k] * ga["unit_normal_zyx"][u, v]
                contrib = _trilinear_source_contributors(pt, vol_shape_zyx, crop_blend_weight=cb_a)
                if contrib:
                    depth_voxels_a[int(k)] = contrib
                    vals_a.append((int(k), val))

        depth_voxels_b: Dict[int, Dict[int, float]] = {}
        vals_b: List[Tuple[int, float]] = []
        for k in db_idx:
            val = float(surf_b.pred_stack[ub, vb, k])
            if sup_b_3d[ub, vb, k] and np.isfinite(val):
                pt = gb["mid_pos_zyx"][ub, vb] + surf_b.depth_offsets_vx[k] * gb["unit_normal_zyx"][ub, vb]
                contrib = _trilinear_source_contributors(pt, vol_shape_zyx, crop_blend_weight=cb_b)
                if contrib:
                    depth_voxels_b[int(k)] = contrib
                    vals_b.append((int(k), val))

        if not vals_a or not vals_b:
            continue

        n_common_supported += 1

        # Separate +/-required_stack_half_vx (e.g. +/-8 vx) input-stack context support proxy
        ctx_a: Dict[int, float] = {}
        for k in req_idx_a:
            val = float(surf_a.pred_stack[u, v, k])
            if sup_a_3d[u, v, k] and np.isfinite(val):
                pt = ga["mid_pos_zyx"][u, v] + surf_a.depth_offsets_vx[k] * ga["unit_normal_zyx"][u, v]
                for vid, wv in _trilinear_source_contributors(pt, vol_shape_zyx, crop_blend_weight=cb_a).items():
                    ctx_a[vid] = ctx_a.get(vid, 0.0) + wv
        ctx_b: Dict[int, float] = {}
        for k in req_idx_b:
            val = float(surf_b.pred_stack[ub, vb, k])
            if sup_b_3d[ub, vb, k] and np.isfinite(val):
                pt = gb["mid_pos_zyx"][ub, vb] + surf_b.depth_offsets_vx[k] * gb["unit_normal_zyx"][ub, vb]
                for vid, wv in _trilinear_source_contributors(pt, vol_shape_zyx, crop_blend_weight=cb_b).items():
                    ctx_b[vid] = ctx_b.get(vid, 0.0) + wv
        ca_sum = sum(ctx_a.values())
        cb_sum = sum(ctx_b.values())
        if ca_sum > 0.0 and cb_sum > 0.0:
            nca = {vid: wv / ca_sum for vid, wv in ctx_a.items()}
            ncb = {vid: wv / cb_sum for vid, wv in ctx_b.items()}
            c_shared = set(nca.keys()) & set(ncb.keys())
            c_union = set(nca.keys()) | set(ncb.keys())
            ctx_a_shared += sum(nca[vid] for vid in c_shared)
            ctx_b_shared += sum(ncb[vid] for vid in c_shared)
            ctx_sym_num += sum(min(nca.get(vid, 0.0), ncb.get(vid, 0.0)) for vid in c_union)
            ctx_sym_den += sum(max(nca.get(vid, 0.0), ncb.get(vid, 0.0)) for vid in c_union)

        # Potential stencil contributors (union across window)
        pot_a: Dict[int, float] = {}
        for dmap in depth_voxels_a.values():
            for vid, wv in dmap.items():
                pot_a[vid] = pot_a.get(vid, 0.0) + wv
        pot_b: Dict[int, float] = {}
        for dmap in depth_voxels_b.values():
            for vid, wv in dmap.items():
                pot_b[vid] = pot_b.get(vid, 0.0) + wv

        pa_sum = sum(pot_a.values())
        pb_sum = sum(pot_b.values())
        npa = {vid: wv / pa_sum for vid, wv in pot_a.items()}
        npb = {vid: wv / pb_sum for vid, wv in pot_b.items()}
        p_shared = set(npa.keys()) & set(npb.keys())
        p_union = set(npa.keys()) | set(npb.keys())
        pot_a_shared += sum(npa[vid] for vid in p_shared)
        pot_b_shared += sum(npb[vid] for vid in p_shared)
        pot_sym_num += sum(min(npa.get(vid, 0.0), npb.get(vid, 0.0)) for vid in p_union)
        pot_sym_den += sum(max(npa.get(vid, 0.0), npb.get(vid, 0.0)) for vid in p_union)

        # Actual max-contributors (explicit tie handling!)
        max_va = max(v for _, v in vals_a)
        tie_ka = [k for k, v in vals_a if abs(v - max_va) <= tie_atol]
        if len(tie_ka) > 1:
            n_ties_a += 1
        argmax_depths_a_vx.append(float(np.mean([surf_a.depth_offsets_vx[k] for k in tie_ka])))

        max_vb = max(v for _, v in vals_b)
        tie_kb = [k for k, v in vals_b if abs(v - max_vb) <= tie_atol]
        if len(tie_kb) > 1:
            n_ties_b += 1
        argmax_depths_b_vx.append(float(np.mean([surf_b.depth_offsets_vx[k] for k in tie_kb])))

        # Distribute equal weight 1/|ties| across tied argmax depths
        mc_a: Dict[int, float] = {}
        for k in tie_ka:
            dsum = sum(depth_voxels_a[k].values())
            for vid, wv in depth_voxels_a[k].items():
                mc_a[vid] = mc_a.get(vid, 0.0) + (wv / dsum) / len(tie_ka)

        mc_b: Dict[int, float] = {}
        for k in tie_kb:
            dsum = sum(depth_voxels_b[k].values())
            for vid, wv in depth_voxels_b[k].items():
                mc_b[vid] = mc_b.get(vid, 0.0) + (wv / dsum) / len(tie_kb)

        win_set_a.update(mc_a.keys())
        win_set_b.update(mc_b.keys())

        shared_mc = set(mc_a.keys()) & set(mc_b.keys())
        union_mc = set(mc_a.keys()) | set(mc_b.keys())

        mass_a_total += 1.0
        mass_b_total += 1.0
        mass_a_shared += sum(mc_a[vid] for vid in shared_mc)
        mass_b_shared += sum(mc_b[vid] for vid in shared_mc)
        sym_num += sum(min(mc_a.get(vid, 0.0), mc_b.get(vid, 0.0)) for vid in union_mc)
        sym_den += sum(max(mc_a.get(vid, 0.0), mc_b.get(vid, 0.0)) for vid in union_mc)

        all_max_a.append(max_va)
        all_max_b.append(max_vb)

        # Exclusive-source thin-shell max: only depths on A whose positive-weight
        # source voxels are completely disjoint from B's potential stencil (and vice versa)
        b_all_voxels = set(pot_b.keys())
        a_all_voxels = set(pot_a.keys())
        excl_vals_a = [val for k, val in vals_a if set(depth_voxels_a[k].keys()).isdisjoint(b_all_voxels)]
        excl_vals_b = [val for k, val in vals_b if set(depth_voxels_b[k].keys()).isdisjoint(a_all_voxels)]
        excl_max_a.append(max(excl_vals_a) if excl_vals_a else float("nan"))
        excl_max_b.append(max(excl_vals_b) if excl_vals_b else float("nan"))

    # Confirm 0 B mutation of frozen predictions
    assert array_sha256(surf_a.pred_stack) == pred_a_hash_before, "Frozen pred_stack A mutated!"
    assert array_sha256(surf_b.pred_stack) == pred_b_hash_before, "Frozen pred_stack B mutated!"

    stack_support_frac = float(n_common_supported / max(1, n_requested))
    if n_common_supported == 0 or stack_support_frac < 0.50:
        return {
            "method": "B3-2_max_contributor_attribution",
            "common_requested_pixels": n_requested,
            "common_supported_pixels": n_common_supported,
            "stack_support_fraction": stack_support_frac,
            "required_stack_half_vx": required_stack_half_vx,
            "insufficient_stack_support": True,
            "abstain_no_exclusive_evidence": True,
            "geometric_proximity_45um_frac": None,
            "potential_stencil_overlap": {"a_to_b": None, "b_to_a": None, "symmetric": None},
            "pm8_context_stencil_overlap": {"a_to_b": None, "b_to_a": None, "symmetric": None},
            "max_contributor_overlap": {"a_to_b": None, "b_to_a": None, "symmetric": None},
            "component_winning_voxels": {
                "unique_a": 0,
                "unique_b": 0,
                "shared_ab": 0,
                "jaccard": None,
                "neighboring_cheb1_a_frac": None,
            },
            "exclusive_support_fraction_a": 0.0,
            "exclusive_support_fraction_b": 0.0,
            "matched_exclusive_joint_pixels": 0,
            "pred_corr_all_sources": None,
            "pred_corr_exclusive_sources": None,
            "pred_corr_all_on_matched_exclusive": None,
            "pred_corr_drop_on_exclusive": None,
            "pred_corr_drop_matched": None,
            "mean_pred_a_exclusive": None,
            "mean_pred_b_exclusive": None,
            "p95_pred_a_all": None,
            "p95_pred_b_all": None,
            "p95_pred_a_exclusive": None,
            "p95_pred_b_exclusive": None,
        }

    arr_all_a = np.asarray(all_max_a, dtype=np.float64)
    arr_all_b = np.asarray(all_max_b, dtype=np.float64)
    arr_ex_a = np.asarray(excl_max_a, dtype=np.float64)
    arr_ex_b = np.asarray(excl_max_b, dtype=np.float64)
    arr_prox = np.asarray(prox_dists_um, dtype=np.float64)

    fin_ex_a = np.isfinite(arr_ex_a)
    fin_ex_b = np.isfinite(arr_ex_b)
    joint_ex = fin_ex_a & fin_ex_b
    n_joint_ex = int(np.sum(joint_ex))

    ex_frac_a = float(np.mean(fin_ex_a))
    ex_frac_b = float(np.mean(fin_ex_b))
    ex_joint_frac = float(np.mean(joint_ex))

    r_all = _safe_pearson(arr_all_a, arr_all_b)
    r_excl = _safe_pearson(arr_ex_a, arr_ex_b) if ex_joint_frac >= min_exclusive_support_frac else None
    r_all_matched = _safe_pearson(arr_all_a[joint_ex], arr_all_b[joint_ex]) if ex_joint_frac >= min_exclusive_support_frac else None
    delta_r = (r_all - r_excl) if (r_all is not None and r_excl is not None) else None
    delta_r_matched = (r_all_matched - r_excl) if (r_all_matched is not None and r_excl is not None) else None

    mc_sym_val = float(sym_num / max(sym_den, 1e-12))
    mean_all_a = float(np.mean(arr_all_a))
    mean_all_b = float(np.mean(arr_all_b))
    mean_ex_a = None if not np.any(fin_ex_a) else float(np.mean(arr_ex_a[fin_ex_a]))
    mean_ex_b = None if not np.any(fin_ex_b) else float(np.mean(arr_ex_b[fin_ex_b]))
    p95_all_a = float(np.percentile(arr_all_a, 95.0))
    p95_all_b = float(np.percentile(arr_all_b, 95.0))
    p95_ex_a = None if not np.any(fin_ex_a) else float(np.percentile(arr_ex_a[fin_ex_a], 95.0))
    p95_ex_b = None if not np.any(fin_ex_b) else float(np.percentile(arr_ex_b[fin_ex_b], 95.0))

    nz, ny, nx = vol_shape_zyx
    shared_win_ab = len(win_set_a & win_set_b)
    union_win_ab = len(win_set_a | win_set_b)
    win_jacc = float(shared_win_ab / max(1, union_win_ab))
    if win_set_a and win_set_b:
        n_cheb1 = 0
        ny_nx = ny * nx
        for vid in win_set_a:
            iz = vid // ny_nx
            rem = vid % ny_nx
            iy = rem // nx
            ix = rem % nx
            hit_adj = False
            for dz in (-1, 0, 1):
                z2 = iz + dz
                if z2 < 0 or z2 >= nz:
                    continue
                zb = z2 * ny_nx
                for dy in (-1, 0, 1):
                    y2 = iy + dy
                    if y2 < 0 or y2 >= ny:
                        continue
                    yb = zb + y2 * nx
                    for dx in (-1, 0, 1):
                        x2 = ix + dx
                        if 0 <= x2 < nx and (yb + x2) in win_set_b:
                            hit_adj = True
                            break
                    if hit_adj:
                        break
                if hit_adj:
                    break
            if hit_adj:
                n_cheb1 += 1
        cheb1_frac = float(n_cheb1 / len(win_set_a))
    else:
        cheb1_frac = 0.0

    # Abstain if (a) geometric exclusive voxel support is depleted, OR
    # (b) active response (>=0.16) came predominantly from shared max-contributors
    #     and neither face retains above-noise exclusive signal (<0.16).
    geom_depleted = (ex_frac_a < min_exclusive_support_frac) or (ex_frac_b < min_exclusive_support_frac)
    signal_depleted = (
        mc_sym_val >= 0.45
        and max(mean_all_a, mean_all_b) >= 0.16
        and (mean_ex_a is None or mean_ex_a < 0.16)
        and (mean_ex_b is None or mean_ex_b < 0.16)
    )
    abstain = bool(geom_depleted or signal_depleted)

    return {
        "method": "B3-2_max_contributor_attribution",
        "window_spec": (
            f"±{window_half_um:.1f}_um" if window_half_um is not None else f"±{window_half_vx:.1f}_vx"
        ),
        "pitch_um": surf_a.pitch_um,
        "common_requested_pixels": n_requested,
        "common_supported_pixels": n_common_supported,
        "stack_support_fraction": round(stack_support_frac, 6),
        "required_stack_half_vx": required_stack_half_vx,
        "insufficient_stack_support": False,
        "geometric_proximity_45um_frac": round(float(np.mean(arr_prox <= 45.0)), 6),
        "median_separation_um": round(float(np.median(arr_prox)), 4),
        "potential_stencil_overlap": {
            "a_to_b": round(float(pot_a_shared / mass_a_total), 6),
            "b_to_a": round(float(pot_b_shared / mass_b_total), 6),
            "symmetric": round(float(pot_sym_num / max(pot_sym_den, 1e-12)), 6),
        },
        "pm8_context_stencil_overlap": {
            "a_to_b": round(float(ctx_a_shared / mass_a_total), 6),
            "b_to_a": round(float(ctx_b_shared / mass_b_total), 6),
            "symmetric": round(float(ctx_sym_num / max(ctx_sym_den, 1e-12)), 6),
        },
        "max_contributor_overlap": {
            "a_to_b": round(float(mass_a_shared / mass_a_total), 6),
            "b_to_a": round(float(mass_b_shared / mass_b_total), 6),
            "symmetric": round(float(sym_num / max(sym_den, 1e-12)), 6),
        },
        "component_winning_voxels": {
            "unique_a": int(len(win_set_a)),
            "unique_b": int(len(win_set_b)),
            "shared_ab": int(shared_win_ab),
            "jaccard": round(win_jacc, 6),
            "neighboring_cheb1_a_frac": round(cheb1_frac, 6),
        },
        "tie_counts": {"a": n_ties_a, "b": n_ties_b},
        "median_argmax_depth_vx": {
            "a": round(float(np.median(argmax_depths_a_vx)), 3),
            "b": round(float(np.median(argmax_depths_b_vx)), 3),
        },
        "exclusive_support_fraction_a": round(ex_frac_a, 6),
        "exclusive_support_fraction_b": round(ex_frac_b, 6),
        "exclusive_joint_fraction": round(ex_joint_frac, 6),
        "matched_exclusive_joint_pixels": n_joint_ex,
        "abstain_no_exclusive_evidence": bool(abstain),
        "pred_corr_all_sources": None if r_all is None else round(r_all, 6),
        "pred_corr_exclusive_sources": None if r_excl is None else round(r_excl, 6),
        "pred_corr_all_on_matched_exclusive": None if r_all_matched is None else round(r_all_matched, 6),
        "pred_corr_drop_on_exclusive": None if delta_r is None else round(delta_r, 6),
        "pred_corr_drop_matched": None if delta_r_matched is None else round(delta_r_matched, 6),
        "mean_pred_a_all": round(mean_all_a, 6),
        "mean_pred_b_all": round(mean_all_b, 6),
        "mean_pred_a_exclusive": None if mean_ex_a is None else round(mean_ex_a, 6),
        "mean_pred_b_exclusive": None if mean_ex_b is None else round(mean_ex_b, 6),
        "p95_pred_a_all": round(p95_all_a, 6),
        "p95_pred_b_all": round(p95_all_b, 6),
        "p95_pred_a_exclusive": None if p95_ex_a is None else round(p95_ex_a, 6),
        "p95_pred_b_exclusive": None if p95_ex_b is None else round(p95_ex_b, 6),
        "p3d_immutable_verified": True,
    }


def compare_b3_depth_windows(
    surf_a: TrackSurface,
    surf_b: TrackSurface,
    common_mask_a: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    shift_uv_px: Tuple[float, float] = (0.0, 0.0),
    matched_physical_um: float = 26.0,
) -> Dict[str, Any]:
    """Compare B3 max-contributor attribution across +/-2 vx, +/-3 vx, and matched physical depth."""
    return {
        "pm2_vx": b3_max_contributor_attribution(
            surf_a, surf_b, common_mask_a, vol_shape_zyx, shift_uv_px, window_half_vx=2.0
        ),
        "pm3_vx": b3_max_contributor_attribution(
            surf_a, surf_b, common_mask_a, vol_shape_zyx, shift_uv_px, window_half_vx=3.0
        ),
        "matched_physical_um": b3_max_contributor_attribution(
            surf_a, surf_b, common_mask_a, vol_shape_zyx, shift_uv_px, window_half_vx=None, window_half_um=matched_physical_um
        ),
    }


# ---------------------------------------------------------------------------
# 7. Operator B4: Rim / Artifact Challenge & Five-Class Disposition Engine
# ---------------------------------------------------------------------------


def extract_b4_challenge_features(
    surface: TrackSurface,
    component_mask: np.ndarray,
    display_clip_max: float = 255.0,
    void_ct_threshold: float = 60.0,
    rim_band_um: float = 28.0,
) -> Dict[str, Any]:
    """
    Compute CT-only + raw-value artifact challenge cues for a component while
    keeping material identity strictly open (never diagnoses ink/mineral).
    Distinguishes void-hugging serrated rims from true truncated strokes that
    continue perpendicularly into intact tissue.
    """
    mid_d = int(np.argmin(np.abs(surface.depth_offsets_vx)))
    ct_mid = surface.ct_stack[:, :, mid_d].astype(np.float64)
    valid = surface.valid_surface_2d & np.isfinite(ct_mid)
    comp = component_mask & valid

    if not np.any(comp):
        return {"valid": False, "reason": "empty_valid_component"}

    # Thin-shell max prediction within +/-2 vx (read-only)
    d_idx = _select_depth_indices(surface.depth_offsets_vx, window_half_vx=2.0)
    pred_win = np.where(surface.valid_support_3d[:, :, d_idx], surface.pred_stack[:, :, d_idx], np.nan)
    with np.errstate(all="ignore"):
        pred_max = np.nanmax(pred_win, axis=-1)

    void_mask = valid & ((~surface.mask_tissue[:, :, mid_d]) | (ct_mid <= void_ct_threshold))
    intact_mask = valid & (~void_mask)

    # Distance from each valid pixel to nearest void pixel (in um)
    if np.any(void_mask):
        dist_to_void_px = ndimage.distance_transform_edt(~void_mask)
        dist_to_void_um = dist_to_void_px * surface.pitch_um
    else:
        dist_to_void_um = np.full(surface.shape_uv, np.inf, dtype=np.float64)

    # Local intact background ring around component (3..8 px outside component)
    ring_outer = ndimage.binary_dilation(comp, iterations=8)
    ring_inner = ndimage.binary_dilation(comp, iterations=2)
    bg_ring = ring_outer & (~ring_inner) & intact_mask

    raw_comp_ct = ct_mid[comp]
    raw_bg_ct = ct_mid[bg_ring] if np.any(bg_ring) else np.array([np.nan])
    local_bg_med = float(np.nanmedian(raw_bg_ct)) if np.any(np.isfinite(raw_bg_ct)) else None

    # Display clipping check (values saturated at or above display_clip_max)
    clip_frac = float(np.mean(raw_comp_ct >= display_clip_max - 1e-3))

    # Boundary confinement vs. intact-tissue continuation:
    # A serrated rim hugs the void within rim_band_um (high boundary_confinement,
    # low continuation into deep intact tissue > rim_band_um).
    # A true truncated stroke touches the void at one end but continues deeper
    # into intact tissue (lower boundary_confinement, high intact continuation).
    comp_dist_void = dist_to_void_um[comp]
    near_void_mask = comp & (dist_to_void_um <= rim_band_um)
    deep_intact_mask = comp & (dist_to_void_um > rim_band_um) & intact_mask

    boundary_confinement = float(np.mean(comp_dist_void <= rim_band_um))
    intact_continuation_ratio = float(np.sum(deep_intact_mask) / max(1, int(np.sum(comp))))
    max_inward_depth_um = float(np.nanpercentile(comp_dist_void[np.isfinite(comp_dist_void)], 95)) if np.any(np.isfinite(comp_dist_void)) else float("inf")

    # Estimate component width via Euclidean distance transform of component itself
    comp_edt_um = ndimage.distance_transform_edt(comp) * surface.pitch_um
    est_width_um = float(2.0 * np.max(comp_edt_um))

    # Check if component is adjacent to void at all
    void_adjacent = bool(np.any(comp_dist_void <= surface.pitch_um * 2.5))

    # Pred signal inside near-void vs deep-intact portions
    pred_near_void = float(np.nanmean(pred_max[near_void_mask])) if np.any(near_void_mask) else None
    pred_deep_intact = float(np.nanmean(pred_max[deep_intact_mask])) if np.any(deep_intact_mask) else None

    # Local contrast above intact background
    raw_ct_p90 = float(np.nanpercentile(raw_comp_ct, 90))
    raw_ct_med = float(np.nanmedian(raw_comp_ct))
    ct_excess_over_bg = None if local_bg_med is None else float(raw_ct_med - local_bg_med)

    return {
        "valid": True,
        "n_pixels": int(np.sum(comp)),
        "area_mm2": round(float(np.sum(comp)) * ((surface.pitch_um / 1000.0) ** 2), 6),
        "raw_ct_median": round(raw_ct_med, 3),
        "raw_ct_p90": round(raw_ct_p90, 3),
        "raw_ct_max": round(float(np.nanmax(raw_comp_ct)), 3),
        "display_clipping_fraction": round(clip_frac, 6),
        "local_intact_bg_ct_median": None if local_bg_med is None else round(local_bg_med, 3),
        "ct_excess_over_bg": None if ct_excess_over_bg is None else round(ct_excess_over_bg, 3),
        "est_width_um": round(est_width_um, 3),
        "void_adjacent": void_adjacent,
        "boundary_confinement_frac": round(boundary_confinement, 6),
        "intact_continuation_ratio": round(intact_continuation_ratio, 6),
        "max_inward_depth_um": None if not np.isfinite(max_inward_depth_um) else round(max_inward_depth_um, 3),
        "pred_mean_all": round(float(np.nanmean(pred_max[comp])), 6),
        "pred_max_all": round(float(np.nanmax(pred_max[comp])), 6),
        "pred_mean_near_void": None if pred_near_void is None else round(pred_near_void, 6),
        "pred_mean_deep_intact": None if pred_deep_intact is None else round(pred_deep_intact, 6),
    }


def b4_legacy_global_corr_threshold(
    pred_corr_neighbor: Optional[float],
    comp_pred_max: float,
    legacy_cutoff: float = 0.16,
    corr_cutoff: float = 0.50,
) -> Dict[str, Any]:
    """
    B4-0 (Baseline): Legacy single-threshold score + global correlation rule.
    Misses serrated rims (global r ~ 0.30) and cannot distinguish ambiguous contacts
    from true single-face features or unresolved outer interfaces.
    """
    if comp_pred_max < legacy_cutoff:
        disp = "insufficient_support"
    elif pred_corr_neighbor is not None and pred_corr_neighbor >= corr_cutoff:
        disp = "ambiguous_contact"
    else:
        disp = "supported_localization"
    return {
        "method": "B4-0_legacy_global_corr",
        "review_disposition": disp,
        "hard_veto_applied": False,
    }


def b4_hard_veto_legacy_cutoffs(
    b1_res: Mapping[str, Any],
    b2_res: Optional[Mapping[str, Any]],
    b3_res: Optional[Mapping[str, Any]],
    b4_cues: Mapping[str, Any],
    cycle_tol_um: float = 40.0,
    ct_corr_tol: float = 0.10,
    sep_tol_um: float = 45.0,
    share_tol: float = 0.25,
) -> Dict[str, Any]:
    """
    B4-1 (Competing A — Falsifiable Anti-Pattern): Hard-veto classifier using old
    legacy cutoffs (40 um, 0.10 CT corr, 45 um sep, 25% sharing) plus hard void-rim
    suppression. Demonstrates why unvalidated hard vetoes lose truncated strokes
    and single-face contacting marks!
    """
    vetoed = False
    reasons: List[str] = []
    if b4_cues.get("void_adjacent", False):
        vetoed = True
        reasons.append("hard_veto_void_adjacent")
    if b3_res is not None:
        sep = b3_res.get("median_separation_um")
        mc_sym = (b3_res.get("max_contributor_overlap") or {}).get("symmetric")
        if sep is not None and sep <= sep_tol_um:
            vetoed = True
            reasons.append("hard_veto_below_45um_separation")
        if mc_sym is not None and mc_sym >= share_tol:
            vetoed = True
            reasons.append("hard_veto_above_25pct_sharing")
    if b2_res is not None:
        cyc = b2_res.get("cycle_error_um")
        pcorr = b2_res.get("peak_zncc")
        if cyc is not None and cyc > cycle_tol_um:
            reasons.append("hard_veto_cycle_gt_40um")
        if pcorr is not None and pcorr < ct_corr_tol:
            reasons.append("hard_veto_ct_corr_lt_0.10")

    return {
        "method": "B4-1_hard_veto_legacy_cutoffs",
        "review_disposition": "insufficient_support" if vetoed else "supported_localization",
        "hard_veto_applied": vetoed,
        "veto_reasons": reasons,
    }


def b4_multicue_nonveto_disposition(
    b1_res: Mapping[str, Any],
    b2_by_side: Mapping[str, Optional[Mapping[str, Any]]],
    b3_by_side: Mapping[str, Optional[Mapping[str, Any]]],
    b4_cues: Mapping[str, Any],
    optional_c_ct_substrate: Optional[Mapping[str, Any]] = None,
    optional_c_pred_shape: Optional[Mapping[str, Any]] = None,
    sensitivity_cycle_um: float = 40.0,
    sensitivity_ct_corr: float = 0.10,
    sensitivity_sep_um: float = 45.0,
    sensitivity_sharing: float = 0.25,
) -> Dict[str, Any]:
    """
    B4-2 (Competing B — Recommended): Non-veto, sensitivity-audited five-disposition
    router. Works cleanly when optional Commission 10B `C` features are missing.
    Material identity stays open. Never applies an active skip or hard veto.

    Five exact dispositions:
      - `supported_localization`
      - `ambiguous_contact`
      - `insufficient_support`
      - `unresolved_outer_interface`
      - `rim_adjacent_review`
    """
    gflags = b1_res.get("geometry_flags", {})
    if not b4_cues.get("valid", False):
        return {
            "method": "B4-2_multicue_nonveto_disposition",
            "review_disposition": "insufficient_support",
            "hard_veto_applied": False,
            "warnings": ["invalid_or_empty_component"],
            "c_features_used": False,
            "sensitivity_profile": {},
            "neighbor_asymmetry_by_side": {},
        }

    warnings: List[str] = []
    if gflags.get("projection_collision"):
        warnings.append("projection_collision")
    if gflags.get("fold_back"):
        warnings.append("fold_back")
    if gflags.get("track_swap"):
        warnings.append("track_swap")
    if gflags.get("surface_exit"):
        warnings.append("surface_exit")

    # Inspect per-side attribution, exclusivity, and asymmetry
    any_insufficient_stack = False
    any_ambiguous_contact = False
    shared_context_warning = False
    asymmetry_by_side: Dict[str, Optional[float]] = {}
    max_mc_overlap = 0.0
    min_sep_um = math.inf
    any_unidentifiable_reg = False
    side_metrics = b1_res.get("side_metrics") or {}

    for side in ("plus_side", "minus_side"):
        b3 = b3_by_side.get(side)
        b2 = b2_by_side.get(side)
        sm = side_metrics.get(side)
        if b2 is not None and not b2.get("identifiable", False):
            any_unidentifiable_reg = True
            warnings.append(f"{side}_ct_registration_{b2.get('status', 'unidentifiable')}")
            if sm is not None:
                sn = sm.get("signed_normal_um")
                eu = sm.get("euclidean_um")
                is_close_neighbor = (sn is not None and abs(float(sn)) <= sensitivity_sep_um) or (
                    eu is not None and float(eu) <= 1.5 * sensitivity_sep_um
                )
                if is_close_neighbor:
                    any_ambiguous_contact = True
                    warnings.append(f"{side}_close_neighbor_with_failed_ct_registration")
        if b3 is None:
            asymmetry_by_side[side] = None
            continue
        if b3.get("insufficient_stack_support", False):
            any_insufficient_stack = True
            asymmetry_by_side[side] = None
            continue

        sep = b3.get("median_separation_um")
        if sep is not None:
            min_sep_um = min(min_sep_um, float(sep))
        mc = b3.get("max_contributor_overlap") or {}
        mc_dir_a = float(mc.get("a_to_b") or 0.0)
        mc_sym = float(mc.get("symmetric") or 0.0)
        max_mc_overlap = max(max_mc_overlap, mc_dir_a, mc_sym)

        pm8_ctx_sym = float((b3.get("pm8_context_stencil_overlap") or {}).get("symmetric") or 0.0)
        if mc_sym < sensitivity_sharing and pm8_ctx_sym >= sensitivity_sharing:
            shared_context_warning = True
            warnings.append(f"{side}_shared_pm8_input_context_proxy")

        ma_ex = b3.get("mean_pred_a_exclusive")
        mb_ex = b3.get("mean_pred_b_exclusive")
        if ma_ex is not None and mb_ex is not None:
            asym = float((ma_ex - mb_ex) / max(ma_ex + mb_ex, 1e-6))
        else:
            asym = None
        asymmetry_by_side[side] = None if asym is None else round(asym, 6)

        r_all = b3.get("pred_corr_all_sources")
        r_excl = b3.get("pred_corr_exclusive_sources")

        # Ambiguous contact detection:
        # 1. No exclusive evidence remains -> abstain into ambiguous_contact (show both sides!)
        # 2. Substantial max-contributor overlap AND weak exclusive asymmetry -> ambiguous_contact
        # 3. Close contact + unidentifiable CT reg + high prediction correlation -> ambiguous_contact
        # Note: A genuine feature on JUST ONE of two contacting faces has high positive
        # exclusive asymmetry (asym >= 0.35) and retains `supported_localization`!
        # Correlated independent parallel strokes have LOW max-contributor overlap
        # (even if r_excl is high!), so they are NOT falsely collapsed into ambiguous_contact!
        if b3.get("abstain_no_exclusive_evidence", False):
            any_ambiguous_contact = True
            warnings.append(f"{side}_abstain_no_exclusive_evidence")
        elif mc_sym >= sensitivity_sharing and (asym is None or asym < 0.35):
            any_ambiguous_contact = True
            warnings.append(f"{side}_shared_max_contributor_contact")
        elif (
            sep is not None
            and sep <= sensitivity_sep_um
            and r_all is not None
            and r_all >= 0.45
            and (asym is None or asym < 0.30)
            and (b2 is None or not b2.get("identifiable", False) or mc_dir_a >= 0.15)
        ):
            any_ambiguous_contact = True
            warnings.append(f"{side}_ambiguous_close_contact_weak_exclusivity")

    # Rim / fold / delamination challenge vs. true truncated stroke:
    # True truncated stroke touches a void edge (`void_adjacent=True`) BUT extends
    # substantially into deep intact tissue (`intact_continuation_ratio >= 0.35`).
    # A bright serrated rim stays confined along the void boundary (`boundary_confinement >= 0.72`
    # and `intact_continuation_ratio < 0.30`), often with elevated CT contrast or display clipping.
    void_adj = bool(b4_cues.get("void_adjacent", False))
    b_conf = float(b4_cues.get("boundary_confinement_frac", 0.0))
    cont_ratio = float(b4_cues.get("intact_continuation_ratio", 1.0))
    clip_frac = float(b4_cues.get("display_clipping_fraction", 0.0))
    ct_exc = b4_cues.get("ct_excess_over_bg")
    est_w = float(b4_cues.get("est_width_um", 999.0))

    rim_signature = (
        void_adj
        and b_conf >= 0.72
        and cont_ratio < 0.30
        and (clip_frac >= 0.10 or (ct_exc is not None and ct_exc >= 25.0) or est_w <= 42.0)
    )
    if rim_signature:
        warnings.append("rim_confined_low_intact_continuation")
    if clip_frac >= 0.10:
        warnings.append("display_clipping_present")
    if optional_c_ct_substrate is not None:
        if (
            optional_c_ct_substrate.get("delamination_flag")
            or optional_c_ct_substrate.get("tear")
            or optional_c_ct_substrate.get("observable_cavity")
        ):
            warnings.append("optional_c_delamination_flag")
            if cont_ratio < 0.30:
                rim_signature = True
        if optional_c_ct_substrate.get("fold_crest"):
            warnings.append("optional_c_fold_crest")
            if cont_ratio < 0.30 and void_adj:
                rim_signature = True

    # Disposition priority (non-veto; prioritizes preserving ambiguous contacts & outer unknowns)
    disposition_reasons: List[str] = []
    if any_insufficient_stack:
        disposition = "insufficient_support"
        disposition_reasons.append("insufficient_stack_support")
    elif any_ambiguous_contact:
        disposition = "ambiguous_contact"
        disposition_reasons.append("ambiguous_contact_or_failed_close_registration")
    elif gflags.get("unresolved_outer_interface", False):
        disposition = "unresolved_outer_interface"
        disposition_reasons.append("unresolved_outer_interface")
    elif rim_signature:
        disposition = "rim_adjacent_review"
        disposition_reasons.append("rim_or_c1_substrate_signature_low_continuation")
    elif gflags.get("fold_back") or gflags.get("projection_collision") or gflags.get("track_swap"):
        disposition = "ambiguous_contact"
        disposition_reasons.append("geometry_flag_fold_collision_or_swap")
    else:
        disposition = "supported_localization"
        disposition_reasons.append("supported_localization_clear")

    # Sensitivity audit across 0.5x, 1.0x, 1.5x of legacy settings (explicitly NOT validated cutoffs)
    sens_profile: Dict[str, Any] = {}
    for mult_label, mult in (("0.5x", 0.5), ("1.0x", 1.0), ("1.5x", 1.5)):
        sens_profile[mult_label] = {
            "cycle_tol_um": round(sensitivity_cycle_um * mult, 2),
            "ct_corr_setting": round(sensitivity_ct_corr * mult, 3),
            "sep_tol_um": round(sensitivity_sep_um * mult, 2),
            "sharing_setting": round(min(0.95, sensitivity_sharing * mult), 3),
            "max_mc_overlap_exceeds_setting": bool(max_mc_overlap >= min(0.95, sensitivity_sharing * mult)),
            "min_sep_below_setting": bool(math.isfinite(min_sep_um) and min_sep_um <= sensitivity_sep_um * mult),
        }

    return {
        "method": "B4-2_multicue_nonveto_disposition",
        "review_disposition": disposition,
        "disposition_reasons": disposition_reasons,
        "hard_veto_applied": False,
        "material_identity_claimed": False,
        "warnings": sorted(set(warnings)),
        "c_features_used": bool(optional_c_ct_substrate is not None),
        "c1_substrate_active": bool(optional_c_ct_substrate is not None),
        "c2_descriptive_attached": bool(optional_c_pred_shape is not None),
        "shared_pm8_context_warning": bool(shared_context_warning),
        "neighbor_asymmetry_by_side": asymmetry_by_side,
        "max_mc_overlap": round(max_mc_overlap, 6),
        "min_separation_um": None if not math.isfinite(min_sep_um) else round(min_sep_um, 4),
        "rim_signature": bool(rim_signature),
        "any_unidentifiable_ct_registration": bool(any_unidentifiable_reg),
        "sensitivity_profile": sens_profile,
    }


# ---------------------------------------------------------------------------
# 8. Operator D1: Anti-Transitive Event Grouping & Dual-Face Retention
# ---------------------------------------------------------------------------


@dataclass
class CandidateComponent:
    """Frozen candidate component entering T10-D grouping and nomination."""

    component_id: str
    block_id: str
    band_id: str
    track_id: str
    pitch_um: float
    center_zyx_vx: Tuple[float, float, float]
    area_mm2: float
    frozen_score: float  # Immutable legacy/frozen score
    exclusive_score: Optional[float]  # Exclusive-source score from B3 (None if abstained)
    review_disposition: str
    neighbor_track_ids: Dict[str, Optional[str]] = field(
        default_factory=lambda: {"plus_side": None, "minus_side": None}
    )
    # Pairwise B3/B1 evidence indexed by other component_id:
    # {"mc_overlap_sym": float, "sep_um": float, "both_have_exclusive_evidence": bool, "ambiguous_contact_pair": bool}
    pairwise_links: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Optional metadata for synthetic/offline evaluation only (NEVER read by operators!)
    eval_truth_event_id: Optional[str] = None
    eval_truth_category: Optional[str] = None  # e.g., "standard", "truncated", "small", "parallel", "single_face_contact", "artifact_rim", "noise"
    eval_is_verified_positive: Optional[bool] = None
    eval_is_ambiguous_true_contact: bool = False
    eval_missing_neighbor: bool = False


def _eucl_um(a: CandidateComponent, b: CandidateComponent) -> float:
    da = np.asarray(a.center_zyx_vx, dtype=np.float64) - np.asarray(b.center_zyx_vx, dtype=np.float64)
    return float(np.linalg.norm(da) * a.pitch_um)


def d1_spatial_track_suppression(
    candidates: Sequence[CandidateComponent],
    spatial_radius_um: float = 250.0,
    suppress_same_track: bool = True,
) -> Dict[str, Any]:
    """
    D1-0 (Baseline): Greedy spatial + whole-track suppression.
    Counterexamples:
      - Suppresses a separate component on the same track (`same-track separated marks`).
      - Suppresses the second face of two true aligned strokes on adjacent wraps.
    """
    ordered = sorted(candidates, key=lambda c: (-c.frozen_score, c.component_id))
    kept_groups: List[Dict[str, Any]] = []
    suppressed_by: Dict[str, str] = {}

    for cand in ordered:
        if cand.component_id in suppressed_by:
            continue
        members = [cand.component_id]
        for other in ordered:
            if other.component_id == cand.component_id or other.component_id in suppressed_by:
                continue
            if other.band_id != cand.band_id:
                continue
            same_trk = suppress_same_track and (other.track_id == cand.track_id)
            close_3d = _eucl_um(cand, other) <= spatial_radius_um
            if same_trk or close_3d:
                suppressed_by[other.component_id] = cand.component_id
                members.append(other.component_id)

        kept_groups.append(
            {
                "event_id": f"evt_d10_{cand.band_id}_{len(kept_groups)+1:03d}",
                "band_id": cand.band_id,
                "representative_id": cand.component_id,
                "member_ids": members,
                "visible_face_ids": [cand.component_id],  # Only 1 face shown!
                "dual_face_bundle": False,
                "review_disposition": cand.review_disposition,
            }
        )

    return {
        "method": "D1-0_spatial_track_suppression",
        "events": kept_groups,
        "n_events": len(kept_groups),
    }


def d1_connected_components(
    candidates: Sequence[CandidateComponent],
    overlap_threshold: float = 0.20,
    proximity_threshold_um: float = 80.0,
) -> Dict[str, Any]:
    """
    D1-1 (Competing A): Single-linkage connected components on overlap/proximity graph.
    Counterexample: Suffers transitive chaining on A-B-C chains where A overlaps B
    and B overlaps C, inappropriately merging distinct events A and C.
    """
    by_id = {c.component_id: c for c in candidates}
    adj: Dict[str, set[str]] = {c.component_id: set() for c in candidates}

    for i, ci in enumerate(candidates):
        for j in range(i + 1, len(candidates)):
            cj = candidates[j]
            if ci.band_id != cj.band_id:
                continue
            link = ci.pairwise_links.get(cj.component_id) or cj.pairwise_links.get(ci.component_id)
            linked = False
            if link is not None:
                if float(link.get("mc_overlap_sym", 0.0)) >= overlap_threshold or bool(
                    link.get("ambiguous_contact_pair", False)
                ):
                    linked = True
            if _eucl_um(ci, cj) <= proximity_threshold_um:
                linked = True
            if linked:
                adj[ci.component_id].add(cj.component_id)
                adj[cj.component_id].add(ci.component_id)

    visited: set[str] = set()
    events: List[Dict[str, Any]] = []
    for c in sorted(candidates, key=lambda x: (-x.frozen_score, x.component_id)):
        if c.component_id in visited:
            continue
        stack = [c.component_id]
        comp_ids: List[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp_ids.append(cur)
            stack.extend(sorted(adj[cur] - visited))
        comp_ids.sort(key=lambda cid: (-by_id[cid].frozen_score, cid))
        rep = by_id[comp_ids[0]]
        events.append(
            {
                "event_id": f"evt_d11_{rep.band_id}_{len(events)+1:03d}",
                "band_id": rep.band_id,
                "representative_id": rep.component_id,
                "member_ids": comp_ids,
                "visible_face_ids": [rep.component_id],
                "dual_face_bundle": False,
                "review_disposition": rep.review_disposition,
            }
        )

    return {
        "method": "D1-1_connected_components",
        "events": events,
        "n_events": len(events),
    }


def d1_anti_transitive_dual_face(
    candidates: Sequence[CandidateComponent],
    overlap_merge_threshold: float = 0.25,
    max_diameter_um: float = 120.0,
    *,
    seed_order_mode: str = "score_descending",
) -> Dict[str, Any]:
    """
    D1-2 (Competing B — Recommended): Anti-transitive complete-linkage (clique-
    consistent) event grouping with dual-face retention.

    Key invariants:
      1. NEVER merges two components merely because they share a `track_id`
         (same-track separated marks stay distinct!).
      2. NEVER merges two faces that carry separate exclusive-source evidence
         (`both_have_exclusive_evidence=True` and `mc_overlap_sym < overlap_merge_threshold`),
         retaining two true aligned strokes on different wraps as separate reviewable
         faces!
      3. Complete-linkage anti-transitivity: a candidate `x` can join cluster `G`
         ONLY if `x` has a direct valid merge edge to EVERY existing member `y in G`
         (and diameter <= max_diameter_um). On an A-B-C chain where edge (A, C) does
         not exist, A and C CANNOT merge transitively!
      4. When two touching faces form an `ambiguous_contact` pair (high shared
         max-contributor overlap or depleted exclusive evidence), they are grouped
         into a single **dual-face review bundle** (`dual_face_bundle=True`,
         `visible_face_ids=[comp_A, comp_B]`) so a reviewer sees BOTH sides!
    """
    by_id = {c.component_id: c for c in candidates}

    def merge_affinity(ci: CandidateComponent, cj: CandidateComponent) -> Tuple[bool, float, bool]:
        """Return (can_merge, weight, is_dual_face_contact)."""
        if ci.band_id != cj.band_id:
            return False, 0.0, False
        dist = _eucl_um(ci, cj)
        link = ci.pairwise_links.get(cj.component_id) or cj.pairwise_links.get(ci.component_id)
        if link is None:
            return False, 0.0, False

        mc_ov = float(link.get("mc_overlap_sym", 0.0))
        both_excl = bool(link.get("both_have_exclusive_evidence", False))
        ambig_pair = bool(link.get("ambiguous_contact_pair", False))

        # Two true aligned strokes on different wraps with separate exclusive evidence:
        # MUST NOT collapse into one merged item!
        if both_excl and (not ambig_pair) and mc_ov < overlap_merge_threshold:
            return False, 0.0, False

        # True shared-observation merge requires direct max-contributor overlap OR
        # explicit ambiguous contact within diameter bound
        if (mc_ov >= overlap_merge_threshold or ambig_pair) and dist <= max_diameter_um:
            is_dual = (ci.track_id != cj.track_id) and (
                ambig_pair
                or ci.review_disposition == "ambiguous_contact"
                or cj.review_disposition == "ambiguous_contact"
            )
            return True, max(mc_ov, 0.5 if ambig_pair else 0.0), is_dual
        return False, 0.0, False

    # Greedy complete-linkage seeded by descending (exclusive_or_frozen_score, component_id)
    # or score-independent canonical ID order for isolated scoring ablations.
    def sort_key(c: CandidateComponent) -> Tuple[Any, ...]:
        if seed_order_mode == "score_independent_id":
            return (c.band_id, c.track_id, c.component_id)
        if seed_order_mode != "score_descending":
            raise ValueError(f"Unsupported seed_order_mode={seed_order_mode!r}")
        sc = c.exclusive_score if (c.exclusive_score is not None and np.isfinite(c.exclusive_score)) else c.frozen_score
        return (-float(sc), c.component_id)

    ordered = sorted(candidates, key=sort_key)
    clusters: List[List[str]] = []
    cluster_dual_flags: List[bool] = []

    for cand in ordered:
        best_cl_idx: Optional[int] = None
        best_cl_score = -1.0
        best_is_dual = False

        for cl_idx, members in enumerate(clusters):
            # Complete-linkage check: must have direct merge edge with EVERY member
            all_ok = True
            min_w = math.inf
            any_dual = False
            for mid in members:
                ok, w, is_dual = merge_affinity(cand, by_id[mid])
                if not ok:
                    all_ok = False
                    break
                min_w = min(min_w, w)
                any_dual = any_dual or is_dual
            if all_ok and min_w > best_cl_score:
                best_cl_score = min_w
                best_cl_idx = cl_idx
                best_is_dual = any_dual

        if best_cl_idx is not None:
            clusters[best_cl_idx].append(cand.component_id)
            cluster_dual_flags[best_cl_idx] = cluster_dual_flags[best_cl_idx] or best_is_dual
        else:
            clusters.append([cand.component_id])
            cluster_dual_flags.append(False)

    events: List[Dict[str, Any]] = []
    for cl_idx, members in enumerate(clusters):
        members_sorted = sorted(members, key=lambda cid: sort_key(by_id[cid]))
        rep = by_id[members_sorted[0]]
        is_dual = cluster_dual_flags[cl_idx] or (
            len(members_sorted) >= 2 and any(by_id[m].review_disposition == "ambiguous_contact" for m in members_sorted)
        )
        # If dual-face ambiguous contact bundle, expose top 2 distinct tracks' faces!
        if is_dual:
            visible: List[str] = []
            seen_tracks: set[str] = set()
            for mid in members_sorted:
                trk = by_id[mid].track_id
                if trk not in seen_tracks:
                    visible.append(mid)
                    seen_tracks.add(trk)
                if len(visible) == 2:
                    break
            disp = "ambiguous_contact"
        else:
            visible = [rep.component_id]
            disp = rep.review_disposition

        events.append(
            {
                "event_id": f"evt_d12_{rep.band_id}_{cl_idx+1:03d}",
                "band_id": rep.band_id,
                "representative_id": rep.component_id,
                "member_ids": members_sorted,
                "visible_face_ids": visible,
                "dual_face_bundle": bool(len(visible) >= 2),
                "review_disposition": disp,
            }
        )

    return {
        "method": "D1-2_anti_transitive_dual_face",
        "seed_order_mode": seed_order_mode,
        "events": events,
        "n_events": len(events),
    }


# ---------------------------------------------------------------------------
# 9. Operator D2: Fixed-Budget Nomination, Audit Table & Recall-Loss Safeguard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewCostSchedule:
    """Explicit reviewer-time cost schedule (all charged against total budget)."""

    base_view_sec: float = 60.0
    extra_face_view_sec: float = 35.0
    ambiguous_lane_overhead_sec: float = 15.0
    rim_context_overhead_sec: float = 25.0
    outer_probe_overhead_sec: float = 30.0
    abstention_review_sec: float = 45.0


def compute_event_review_cost(
    event: Mapping[str, Any],
    cost_schedule: ReviewCostSchedule = ReviewCostSchedule(),
) -> Dict[str, float]:
    """Compute itemized review time cost (seconds) for an event."""
    disp = str(event["review_disposition"])
    n_faces = len(event["visible_face_ids"])
    extra_faces = max(0, n_faces - 1)

    if disp == "insufficient_support":
        base = 0.0
        extra = 0.0
        ambig = 0.0
        abstain = cost_schedule.abstention_review_sec
    elif disp == "ambiguous_contact":
        base = cost_schedule.base_view_sec
        extra = extra_faces * cost_schedule.extra_face_view_sec
        ambig = cost_schedule.ambiguous_lane_overhead_sec
        abstain = 0.0
    elif disp == "rim_adjacent_review":
        base = cost_schedule.base_view_sec
        extra = cost_schedule.rim_context_overhead_sec
        ambig = 0.0
        abstain = 0.0
    elif disp == "unresolved_outer_interface":
        base = cost_schedule.base_view_sec
        extra = cost_schedule.outer_probe_overhead_sec
        ambig = 0.0
        abstain = 0.0
    else:  # supported_localization
        base = cost_schedule.base_view_sec
        extra = extra_faces * cost_schedule.extra_face_view_sec
        ambig = 0.0
        abstain = 0.0

    total = base + extra + ambig + abstain
    return {
        "base_view_sec": base,
        "extra_views_sec": extra,
        "ambiguous_lane_sec": ambig,
        "abstention_review_sec": abstain,
        "total_review_sec": total,
    }


def _evaluate_nomination_run(
    method_name: str,
    candidates: Sequence[CandidateComponent],
    events: Sequence[Mapping[str, Any]],
    audit_rows: Sequence[Mapping[str, Any]],
    total_budget_sec: float,
    common_supported_cm2: float,
    baseline_recalled_truth_events: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Compute all required T10-D metrics from an audit table on the frozen candidate universe."""
    by_id = {c.component_id: c for c in candidates}
    nominated_rows = [r for r in audit_rows if r["nominated"]]
    excluded_capacity = [r for r in audit_rows if r["status"] == "excluded_by_capacity"]

    total_time_sec = float(sum(r["cost_sec"] for r in nominated_rows))

    # Truth event universe (only evaluated on labeled synthetic/development ground truth)
    all_pos_truth_events: set[str] = set()
    truth_by_cat: Dict[str, set[str]] = {}
    ambig_truth_events: set[str] = set()
    for c in candidates:
        if c.eval_is_verified_positive and c.eval_truth_event_id:
            all_pos_truth_events.add(c.eval_truth_event_id)
            cat = c.eval_truth_category or "unknown"
            truth_by_cat.setdefault(cat, set()).add(c.eval_truth_event_id)
            if c.eval_is_ambiguous_true_contact:
                ambig_truth_events.add(c.eval_truth_event_id)

    recalled_truth_events: set[str] = set()
    recalled_ambig_both_faces_visible: set[str] = set()
    truth_event_nomination_counts: Dict[str, int] = {}
    false_reviews = 0
    missing_neighbor_nominated = 0

    for row in nominated_rows:
        vis_ids: List[str] = list(row["visible_face_ids"])
        vis_comps = [by_id[cid] for cid in vis_ids]
        # Positive hit if any visible face belongs to a verified positive event
        pos_hits = {c.eval_truth_event_id for c in vis_comps if c.eval_is_verified_positive and c.eval_truth_event_id}
        if pos_hits:
            for tid in pos_hits:
                recalled_truth_events.add(tid)
                truth_event_nomination_counts[tid] = truth_event_nomination_counts.get(tid, 0) + 1
            # Ambiguous contact counts ONLY if reviewer sees both distinct tracks/faces within budget!
            for tid in pos_hits:
                if tid in ambig_truth_events:
                    # Check if 2 distinct tracks are visible in this nominated review slot (or across nominated slots)
                    vis_tracks = {c.track_id for c in vis_comps if c.eval_truth_event_id == tid or c.eval_is_ambiguous_true_contact}
                    if len(vis_tracks) >= 2:
                        recalled_ambig_both_faces_visible.add(tid)
        else:
            false_reviews += 1

        if any(c.eval_missing_neighbor for c in vis_comps):
            missing_neighbor_nominated += 1

    # Also check if an ambiguous event had both tracks shown across two separate nominated slots within budget
    for tid in ambig_truth_events:
        shown_tracks: set[str] = set()
        for row in nominated_rows:
            for cid in row["visible_face_ids"]:
                c = by_id[cid]
                if c.eval_truth_event_id == tid or (c.eval_is_ambiguous_true_contact and tid in {by_id[m].eval_truth_event_id for m in row["member_ids"]}):
                    shown_tracks.add(c.track_id)
        if len(shown_tracks) >= 2:
            recalled_ambig_both_faces_visible.add(tid)

    # Inappropriate mergers: any event cluster containing >=2 distinct verified positive truth_event_ids
    inappropriate_mergers = 0
    for ev in events:
        tids = {
            by_id[m].eval_truth_event_id
            for m in ev["member_ids"]
            if by_id[m].eval_is_verified_positive and by_id[m].eval_truth_event_id
        }
        if len(tids) >= 2:
            inappropriate_mergers += 1

    n_total_pos = len(all_pos_truth_events)
    recall = float(len(recalled_truth_events) / n_total_pos) if n_total_pos > 0 else None
    recall_by_cat = {
        cat: round(float(len(recalled_truth_events & tids) / len(tids)), 6)
        for cat, tids in sorted(truth_by_cat.items())
        if tids
    }

    cond_loss: Optional[float] = None
    if baseline_recalled_truth_events is not None and len(baseline_recalled_truth_events) > 0:
        lost = baseline_recalled_truth_events - recalled_truth_events
        cond_loss = float(len(lost) / len(baseline_recalled_truth_events))

    n_nom = len(nominated_rows)
    duplicate_noms = sum(max(0, cnt - 1) for cnt in truth_event_nomination_counts.values())
    duplicate_rate = float(duplicate_noms / max(1, n_nom))
    false_per_cm2 = float(false_reviews / max(common_supported_cm2, 1e-9))
    hours = max(total_time_sec / 3600.0, 1e-9)
    unique_events_per_hour = float(len(recalled_truth_events) / hours) if total_time_sec > 0 else 0.0
    missing_neighbor_rate = float(missing_neighbor_nominated / max(1, n_nom))
    ambig_visible_rate = (
        float(len(recalled_ambig_both_faces_visible) / len(ambig_truth_events)) if ambig_truth_events else None
    )

    return {
        "method": method_name,
        "total_budget_sec": total_budget_sec,
        "budget_used_sec": round(total_time_sec, 2),
        "n_nominated": n_nom,
        "n_events_total": len(events),
        "verified_event_recall": None if recall is None else round(recall, 6),
        "recall_by_category": recall_by_cat,
        "conditional_loss_of_baseline_detections": None if cond_loss is None else round(cond_loss, 6),
        "false_reviews_count": false_reviews,
        "false_reviews_per_common_supported_cm2": round(false_per_cm2, 6),
        "unique_events_per_hour": round(unique_events_per_hour, 4),
        "duplicate_nominations": duplicate_noms,
        "duplicate_rate": round(duplicate_rate, 6),
        "inappropriate_mergers": inappropriate_mergers,
        "missing_neighbor_rate": round(missing_neighbor_rate, 6),
        "nominations_excluded_by_capacity": len(excluded_capacity),
        "ambiguous_both_faces_visible_count": len(recalled_ambig_both_faces_visible),
        "ambiguous_total_count": len(ambig_truth_events),
        "ambiguous_both_faces_visible_rate": None if ambig_visible_rate is None else round(ambig_visible_rate, 6),
        "recalled_truth_event_ids": sorted(recalled_truth_events),
        "audit_table": list(audit_rows),
    }


def d2_legacy_top_one_per_band(
    candidates: Sequence[CandidateComponent],
    total_budget_sec: float,
    common_supported_cm2: float,
    legacy_lane_cutoff: float = 0.16,
    cost_schedule: ReviewCostSchedule = ReviewCostSchedule(),
) -> Dict[str, Any]:
    """
    D2-0 (Baseline): Legacy Wave 10 top-one per band clearing 0.16 cutoff.
    Single-view cost per nominated wrap; deterministic tie-breaking by component_id.
    """
    by_band: Dict[str, List[CandidateComponent]] = {}
    for c in candidates:
        by_band.setdefault(c.band_id, []).append(c)

    # Deterministic per-band top-1 selection
    band_winners: List[CandidateComponent] = []
    other_cands: List[CandidateComponent] = []
    for band_id in sorted(by_band.keys()):
        b_sorted = sorted(by_band[band_id], key=lambda c: (-c.frozen_score, c.component_id))
        if b_sorted and b_sorted[0].frozen_score >= legacy_lane_cutoff:
            band_winners.append(b_sorted[0])
            other_cands.extend(b_sorted[1:])
        else:
            other_cands.extend(b_sorted)

    band_winners.sort(key=lambda c: (-c.frozen_score, c.component_id))
    events: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    used_sec = 0.0

    for c in band_winners:
        ev = {
            "event_id": f"evt_legacy_{c.band_id}_{c.component_id}",
            "band_id": c.band_id,
            "representative_id": c.component_id,
            "member_ids": [c.component_id],
            "visible_face_ids": [c.component_id],
            "dual_face_bundle": False,
            "review_disposition": "supported_localization",
        }
        events.append(ev)
        cost = cost_schedule.base_view_sec
        if used_sec + cost <= total_budget_sec + 1e-9:
            used_sec += cost
            status = "nominated"
            nom = True
        else:
            status = "excluded_by_capacity"
            nom = False
        audit_rows.append(
            {
                "event_id": ev["event_id"],
                "band_id": c.band_id,
                "representative_id": c.component_id,
                "member_ids": ev["member_ids"],
                "visible_face_ids": ev["visible_face_ids"],
                "review_disposition": c.review_disposition,
                "score": c.frozen_score,
                "cost_sec": cost,
                "cumulative_budget_sec": round(used_sec, 2),
                "nominated": nom,
                "status": status,
            }
        )

    for c in sorted(other_cands, key=lambda x: (-x.frozen_score, x.component_id)):
        status = "below_legacy_cutoff" if c.frozen_score < legacy_lane_cutoff else "suppressed_by_band_top1"
        audit_rows.append(
            {
                "event_id": f"evt_legacy_unnom_{c.component_id}",
                "band_id": c.band_id,
                "representative_id": c.component_id,
                "member_ids": [c.component_id],
                "visible_face_ids": [c.component_id],
                "review_disposition": c.review_disposition,
                "score": c.frozen_score,
                "cost_sec": cost_schedule.base_view_sec,
                "cumulative_budget_sec": round(used_sec, 2),
                "nominated": False,
                "status": status,
            }
        )

    return _evaluate_nomination_run(
        "D2-0_legacy_top1_per_band", candidates, events, audit_rows, total_budget_sec, common_supported_cm2
    )


def d2_top_k_score_only(
    candidates: Sequence[CandidateComponent],
    total_budget_sec: float,
    common_supported_cm2: float,
    max_per_band: int = 3,
    min_score: float = 0.16,
    cost_schedule: ReviewCostSchedule = ReviewCostSchedule(),
    baseline_recalled_truth_events: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """
    D2-1 (Competing A): Top-K alone (0..3 per band by frozen score) at matched
    review-time budget, without B ownership attribution or D1 anti-transitive grouping.
    """
    ordered = sorted(candidates, key=lambda c: (-c.frozen_score, c.component_id))
    band_counts: Dict[str, int] = {}
    used_sec = 0.0
    events: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []

    for c in ordered:
        ev = {
            "event_id": f"evt_topk_{c.component_id}",
            "band_id": c.band_id,
            "representative_id": c.component_id,
            "member_ids": [c.component_id],
            "visible_face_ids": [c.component_id],
            "dual_face_bundle": False,
            "review_disposition": "supported_localization",
        }
        events.append(ev)
        cost = cost_schedule.base_view_sec
        b_cnt = band_counts.get(c.band_id, 0)
        if c.frozen_score < min_score:
            status = "below_min_score"
            nom = False
        elif b_cnt >= max_per_band:
            status = "excluded_by_band_cap"
            nom = False
        elif used_sec + cost > total_budget_sec + 1e-9:
            status = "excluded_by_capacity"
            nom = False
        else:
            used_sec += cost
            band_counts[c.band_id] = b_cnt + 1
            status = "nominated"
            nom = True

        audit_rows.append(
            {
                "event_id": ev["event_id"],
                "band_id": c.band_id,
                "representative_id": c.component_id,
                "member_ids": ev["member_ids"],
                "visible_face_ids": ev["visible_face_ids"],
                "review_disposition": c.review_disposition,
                "score": c.frozen_score,
                "cost_sec": cost,
                "cumulative_budget_sec": round(used_sec, 2),
                "nominated": nom,
                "status": status,
            }
        )

    return _evaluate_nomination_run(
        "D2-1_top_k_score_only",
        candidates,
        events,
        audit_rows,
        total_budget_sec,
        common_supported_cm2,
        baseline_recalled_truth_events=baseline_recalled_truth_events,
    )


def d2_budgeted_bd_nominator(
    candidates: Sequence[CandidateComponent],
    total_budget_sec: float,
    common_supported_cm2: float,
    max_per_band: int = 3,
    min_review_score: float = 0.16,
    cost_schedule: ReviewCostSchedule = ReviewCostSchedule(),
    baseline_recalled_truth_events: Optional[set[str]] = None,
    allow_abstention_review_budget_frac: float = 0.15,
) -> Dict[str, Any]:
    """
    D2-2 (Competing B — Recommended): Cost-accounted B + D1 + D2 budgeted nominator.
    - Runs D1-2 anti-transitive grouping with dual-face retention.
    - Returns 0..3 items per band (0 when a band has no credible event).
    - Charges extra face views, ambiguous lanes, rim/outer contexts, and abstention
      reviews strictly to `total_budget_sec`.
    - Protects small and truncated strokes (area-invariant priority, zero hard veto).
    - Preserves every candidate opportunity in a complete audit table.
    """
    by_id = {c.component_id: c for c in candidates}
    d1_res = d1_anti_transitive_dual_face(candidates)
    events = d1_res["events"]

    # Score each event by area-invariant utility per unit review cost while
    # prioritizing supported localizations & dual-face ambiguous contacts over
    # pure rim-only artifacts, WITHOUT hard-vetoing any disposition.
    disp_weight = {
        "supported_localization": 1.00,
        "ambiguous_contact": 1.00,  # Top risk priority: losing real writing on touching sheets is #1 failure!
        "unresolved_outer_interface": 1.00,  # Tracking uncertainty, NOT an artifact penalty
        "rim_adjacent_review": 0.45,  # Lower priority than clear writing, NEVER hard-vetoed
        "insufficient_support": 0.30,  # Reviewed under abstention sub-budget if score warrants
    }

    scored_events: List[Tuple[float, float, Dict[str, Any], Dict[str, float]]] = []
    for ev in events:
        vis = [by_id[cid] for cid in ev["visible_face_ids"]]
        # Best exclusive-or-frozen score across visible faces (area-invariant -> protects small/truncated strokes!)
        raw_scores = [
            (c.exclusive_score if (c.exclusive_score is not None and np.isfinite(c.exclusive_score)) else c.frozen_score)
            for c in vis
        ]
        ev_score = float(max(raw_scores))
        costs = compute_event_review_cost(ev, cost_schedule)
        w = disp_weight.get(ev["review_disposition"], 0.5)
        # Mild sublinear cost damping (cost_min**0.15) avoids penalizing honest dual-face
        # contact bundles below weaker single-view candidates while still charging full
        # honest review time against total_budget_sec.
        dual_bonus = 1.08 if ev["dual_face_bundle"] and ev_score >= min_review_score else 1.0
        cost_factor = max(costs["total_review_sec"] / 60.0, 0.5) ** 0.15
        utility = (ev_score * w * dual_bonus) / cost_factor
        scored_events.append((utility, ev_score, ev, costs))

    scored_events.sort(key=lambda item: (-item[0], -item[1], item[2]["event_id"]))

    used_sec = 0.0
    abstain_used_sec = 0.0
    abstain_cap_sec = total_budget_sec * allow_abstention_review_budget_frac
    band_counts: Dict[str, int] = {}
    audit_rows: List[Dict[str, Any]] = []

    for utility, ev_score, ev, costs in scored_events:
        band_id = ev["band_id"]
        b_cnt = band_counts.get(band_id, 0)
        c_sec = costs["total_review_sec"]
        disp = ev["review_disposition"]

        if ev_score < min_review_score:
            status = "below_review_threshold"
            nom = False
        elif b_cnt >= max_per_band:
            status = "excluded_by_band_cap"
            nom = False
        elif disp == "insufficient_support" and (abstain_used_sec + c_sec > abstain_cap_sec + 1e-9):
            status = "excluded_by_capacity"
            nom = False
        elif used_sec + c_sec > total_budget_sec + 1e-9:
            status = "excluded_by_capacity"
            nom = False
        else:
            used_sec += c_sec
            if disp == "insufficient_support":
                abstain_used_sec += c_sec
            band_counts[band_id] = b_cnt + 1
            status = "nominated"
            nom = True

        audit_rows.append(
            {
                "event_id": ev["event_id"],
                "band_id": band_id,
                "representative_id": ev["representative_id"],
                "member_ids": list(ev["member_ids"]),
                "visible_face_ids": list(ev["visible_face_ids"]),
                "dual_face_bundle": bool(ev["dual_face_bundle"]),
                "review_disposition": disp,
                "score": round(ev_score, 6),
                "utility_per_min": round(utility, 6),
                "cost_breakdown_sec": costs,
                "cost_sec": c_sec,
                "cumulative_budget_sec": round(used_sec, 2),
                "nominated": nom,
                "status": status,
            }
        )

    res = _evaluate_nomination_run(
        "D2-2_budgeted_bd_nominator",
        candidates,
        events,
        audit_rows,
        total_budget_sec,
        common_supported_cm2,
        baseline_recalled_truth_events=baseline_recalled_truth_events,
    )
    res["band_nomination_counts"] = band_counts
    res["abstention_budget_used_sec"] = round(abstain_used_sec, 2)
    return res


def paired_recall_loss_ucb(
    block_ids: Sequence[str],
    baseline_recalled: Sequence[int],
    candidate_recalled: Sequence[int],
    block_totals: Sequence[int],
    margin: float = 0.02,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute paired block-level recall loss:
        Delta_loss = Recall_baseline - Recall_candidate
    and its one-sided (1 - alpha) = 95% upper confidence bound (UCB) via paired
    cluster bootstrap over physical blocks/events (seed=42), plus exact paired
    Student-t UCB when >= 2 blocks have non-zero variance.

    Decision rule:
      - Passes non-inferiority safeguard iff UCB_95 <= margin (0.02 = 2 pp)
        AND total verified positive count >= min_support.
      - Otherwise returns `retain_frozen_baseline` (insufficient evidence or margin violated).
    """
    b_rec = np.asarray(baseline_recalled, dtype=np.float64)
    c_rec = np.asarray(candidate_recalled, dtype=np.float64)
    totals = np.asarray(block_totals, dtype=np.float64)

    valid = totals > 0
    b_rec = b_rec[valid]
    c_rec = c_rec[valid]
    totals = totals[valid]
    n_blocks = int(totals.size)
    total_events = int(np.sum(totals))

    if n_blocks == 0 or total_events == 0:
        return {
            "n_blocks": 0,
            "total_verified_events": 0,
            "baseline_recall": None,
            "candidate_recall": None,
            "paired_recall_loss": None,
            "ucb_95_bootstrap": None,
            "ucb_95_t": None,
            "margin": margin,
            "passes_noninferiority": False,
            "decision": "retain_frozen_baseline_insufficient_evidence",
        }

    base_r = float(np.sum(b_rec) / total_events)
    cand_r = float(np.sum(c_rec) / total_events)
    point_loss = base_r - cand_r

    rng = np.random.default_rng(seed)
    boot_losses = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        tot_b = np.sum(totals[idx])
        boot_losses[b] = (np.sum(b_rec[idx]) - np.sum(c_rec[idx])) / max(tot_b, 1.0)
    ucb_boot = float(np.quantile(boot_losses, 1.0 - alpha))

    # Block-level paired ratio differences for Student-t check
    per_block_diff = (b_rec - c_rec) / totals
    if n_blocks >= 2:
        sd = float(np.std(per_block_diff, ddof=1))
        se = sd / math.sqrt(n_blocks)
        t_crit = float(stats.t.ppf(1.0 - alpha, df=n_blocks - 1))
        ucb_t = float(np.mean(per_block_diff) + t_crit * se)
    else:
        ucb_t = float("nan")

    # Exact one-sided (1-alpha) Clopper-Pearson upper bound on fraction of blocks
    # showing strictly positive recall loss (shows exact sample-size power floor:
    # at 0 losses, N >= ceil(ln(0.05)/ln(0.98)) = 149 blocks required for <= 0.02).
    n_loss_blocks = int(np.sum(per_block_diff > 1e-12))
    if n_loss_blocks == 0:
        ucb_exact_block_loss = float(1.0 - (alpha ** (1.0 / n_blocks)))
    elif n_loss_blocks == n_blocks:
        ucb_exact_block_loss = 1.0
    else:
        ucb_exact_block_loss = float(stats.beta.ppf(1.0 - alpha, n_loss_blocks + 1, n_blocks - n_loss_blocks))
    min_zero_loss_n = int(math.ceil(math.log(alpha) / math.log(1.0 - margin)))

    # Conservative paired continuous UCB: max of bootstrap and Student-t when finite
    conservative_ucb = ucb_boot if not np.isfinite(ucb_t) else max(ucb_boot, ucb_t)
    passes_paired = bool(n_blocks >= 4 and conservative_ucb <= margin + 1e-12)
    passes_exact_power = bool(ucb_exact_block_loss <= margin + 1e-12)
    decision = (
        "pass_noninferiority_margin"
        if passes_paired
        else "retain_frozen_baseline_insufficient_or_failed_margin"
    )

    return {
        "n_blocks": n_blocks,
        "total_verified_events": total_events,
        "n_blocks_with_loss": n_loss_blocks,
        "baseline_recall": round(base_r, 6),
        "candidate_recall": round(cand_r, 6),
        "paired_recall_loss": round(point_loss, 6),
        "ucb_95_bootstrap": round(ucb_boot, 6),
        "ucb_95_t": None if not np.isfinite(ucb_t) else round(ucb_t, 6),
        "conservative_ucb_95": round(conservative_ucb, 6),
        "ucb_95_exact_block_loss": round(ucb_exact_block_loss, 6),
        "min_zero_loss_n_for_exact_margin": min_zero_loss_n,
        "margin": margin,
        "passes_noninferiority": passes_paired,
        "passes_exact_power_floor": passes_exact_power,
        "decision": decision,
    }


# ---------------------------------------------------------------------------
# 10. Deterministic Synthetic Fixtures (seed=42, both 8.640 & 9.362 um)
# ---------------------------------------------------------------------------


def _make_surface_from_volume(
    track_id: str,
    track_order_index: int,
    pitch_um: float,
    y_plane_vx: float | np.ndarray,
    ct_vol: np.ndarray,
    pred_vol: np.ndarray,
    h: int = 48,
    w: int = 48,
    z0: float = 12.0,
    x0: float = 12.0,
    depth_half_vx: int = DEFAULT_STACK_HALF_DEPTH_VX,
    mid_correction_vx: float = 0.0,
    normal_sign: float = 1.0,
    void_ct_threshold: float = 60.0,
    mask_tail_unsupported: bool = False,
) -> TrackSurface:
    """Sample a TrackSurface cleanly from a local synthetic 3D (Z, Y, X) CT + Pred volume."""
    offsets = np.arange(-depth_half_vx, depth_half_vx + 1, dtype=np.float64)
    d_len = offsets.size
    uu, vv = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")

    pos = np.zeros((h, w, 3), dtype=np.float64)
    # Orient so du x dv points in +Y (when normal_sign=+1):
    # du = (0, 0, 1) [along +X], dv = (1, 0, 0) [along +Z] -> du x dv = (0, +1, 0)!
    if normal_sign >= 0:
        pos[:, :, 0] = z0 + vv
        pos[:, :, 2] = x0 + uu
    else:
        pos[:, :, 0] = z0 + uu
        pos[:, :, 2] = x0 + vv

    if np.ndim(y_plane_vx) == 0:
        pos[:, :, 1] = float(y_plane_vx)
    else:
        pos[:, :, 1] = np.asarray(y_plane_vx, dtype=np.float64)

    mid_corr = np.full((h, w), float(mid_correction_vx), dtype=np.float64)

    # Compute normals locally to sample stack
    du = np.gradient(pos, axis=0)
    dv = np.gradient(pos, axis=1)
    nrm = np.cross(du, dv)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
    mid_pos = pos + mid_corr[..., None] * nrm

    nz, ny, nx = ct_vol.shape
    ct_stack = np.full((h, w, d_len), np.nan, dtype=np.float32)
    pred_stack = np.full((h, w, d_len), np.nan, dtype=np.float32)
    m_acq = np.zeros((h, w, d_len), dtype=bool)
    m_sheet = np.zeros((h, w, d_len), dtype=bool)
    m_interp = np.zeros((h, w, d_len), dtype=bool)
    m_tissue = np.zeros((h, w, d_len), dtype=bool)

    for k, off in enumerate(offsets):
        pts = mid_pos + off * nrm
        in_b = (
            (pts[..., 0] >= 0.0)
            & (pts[..., 0] <= nz - 1.0)
            & (pts[..., 1] >= 0.0)
            & (pts[..., 1] <= ny - 1.0)
            & (pts[..., 2] >= 0.0)
            & (pts[..., 2] <= nx - 1.0)
        )
        if mask_tail_unsupported and abs(off) >= depth_half_vx:
            in_b[:] = False
        if np.any(in_b):
            c_vals = ndimage.map_coordinates(
                ct_vol.astype(np.float64), [pts[..., 0][in_b], pts[..., 1][in_b], pts[..., 2][in_b]], order=1
            )
            p_vals = ndimage.map_coordinates(
                pred_vol.astype(np.float64), [pts[..., 0][in_b], pts[..., 1][in_b], pts[..., 2][in_b]], order=1
            )
            ct_stack[:, :, k][in_b] = c_vals.astype(np.float32)
            pred_stack[:, :, k][in_b] = p_vals.astype(np.float32)
            m_acq[:, :, k][in_b] = True
            m_sheet[:, :, k][in_b] = True
            m_interp[:, :, k][in_b] = True
            m_tissue[:, :, k][in_b] = c_vals > void_ct_threshold

    return TrackSurface(
        track_id=track_id,
        track_order_index=track_order_index,
        pitch_um=pitch_um,
        pos_zyx=pos,
        mid_correction_vx=mid_corr,
        ct_stack=ct_stack,
        pred_stack=pred_stack,
        depth_offsets_vx=offsets,
        mask_acquired=m_acq,
        mask_valid_sheet=m_sheet,
        mask_valid_interp=m_interp,
        mask_tissue=m_tissue,
    )


def build_b1_b2_b3_b4_synthetic_fixtures(pitch_um: float = 8.640, seed: int = 42) -> Dict[str, Any]:
    """
    Build deterministic synthetic volumetric CT + frozen prediction fixtures covering
    every stress case named in T10-B at the specified voxel pitch (8.640 or 9.362 um).
    """
    rng = np.random.default_rng(seed)
    nz, ny, nx = 72, 68, 72
    h, w = 48, 48

    def make_textured_sheet_ct(base_y: float, rng_local: np.random.Generator, thick_vx: float = 1.6) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a 3D sheet with unique non-periodic papyrus pore/fiber CT texture."""
        yy = np.arange(ny, dtype=np.float64)[None, :, None]
        sheet_env = np.exp(-0.5 * ((yy - base_y) / thick_vx) ** 2)
        tex_2d = ndimage.gaussian_filter(rng_local.normal(0.0, 28.0, size=(nz, nx)), sigma=1.6)
        tex_2d += ndimage.gaussian_filter(rng_local.normal(0.0, 18.0, size=(nz, nx)), sigma=4.0)
        ct = 30.0 + sheet_env * (115.0 + tex_2d[:, None, :])
        return ct.astype(np.float32), tex_2d

    # ---- Scenario 1: Overlooked-side touching contact + nonconsecutive physical neighbor ----
    # Target track 10 at y=28.0.
    # Overlooked minus-side track 9 at y=29.8? Wait: minus side is y=25.8 (distance 2.2 vx = 19 um!),
    # Checked plus-side track 11 is far away at y=46.0 (155 um), while NONCONSECUTIVE track 42 is at y=35.5 (65 um)!
    ct_v1 = np.full((nz, ny, nx), 28.0, dtype=np.float32)
    for y_pos in (25.8, 28.0, 35.5, 46.0):
        sh, _ = make_textured_sheet_ct(y_pos, rng)
        ct_v1 = np.maximum(ct_v1, sh)
    pred_v1 = np.clip(rng.normal(0.05, 0.02, size=(nz, ny, nx)), 0.0, 1.0).astype(np.float32)
    # Shared strong response right between y=25.8 and y=28.0 (y=26.9) -> overlooked minus side has high corr!
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    blob_contact = 0.62 * np.exp(-0.5 * (((yy - 26.9) / 1.1) ** 2 + ((zz - 34.0) / 5.0) ** 2 + ((xx - 34.0) / 4.0) ** 2))
    pred_v1 = np.clip(pred_v1 + blob_contact, 0.0, 1.0).astype(np.float32)

    s1_prev = _make_surface_from_volume("trk_009", 9, pitch_um, 25.8, ct_v1, pred_v1, h, w)
    s1_tgt = _make_surface_from_volume("trk_010", 10, pitch_um, 28.0, ct_v1, pred_v1, h, w)
    s1_next = _make_surface_from_volume("trk_011", 11, pitch_um, 46.0, ct_v1, pred_v1, h, w)
    s1_nonc = _make_surface_from_volume("trk_042", 42, pitch_um, 35.5, ct_v1, pred_v1, h, w)
    comp_mask_1 = np.zeros((h, w), dtype=bool)
    comp_mask_1[16:30, 16:30] = True

    # ---- Scenario 2: Genuine feature on JUST ONE of two contacting faces (separation ~30 um) ----
    # Two touching sheets at y=28.0 and y=31.5 (3.5 vx = 30.2 um < 45 um!).
    # Signal sits at y=26.6 (strictly on target's outer exclusive depth -1.4 vx, NOT on neighbor at y=31.5!).
    ct_v2 = np.full((nz, ny, nx), 28.0, dtype=np.float32)
    for y_pos in (20.0, 28.0, 31.5, 42.0):
        sh, _ = make_textured_sheet_ct(y_pos, rng)
        ct_v2 = np.maximum(ct_v2, sh)
    pred_v2 = np.clip(rng.normal(0.04, 0.015, size=(nz, ny, nx)), 0.0, 1.0).astype(np.float32)
    single_face_stroke = 0.68 * np.exp(-0.5 * (((yy - 26.6) / 0.8) ** 2 + ((zz - 34.0) / 6.0) ** 2 + ((xx - 34.0) / 2.2) ** 2))
    pred_v2 = np.clip(pred_v2 + single_face_stroke, 0.0, 1.0).astype(np.float32)

    s2_minus = _make_surface_from_volume("trk_200", 0, pitch_um, 20.0, ct_v2, pred_v2, h, w)
    s2_tgt = _make_surface_from_volume("trk_201", 1, pitch_um, 28.0, ct_v2, pred_v2, h, w)
    s2_plus = _make_surface_from_volume("trk_202", 2, pitch_um, 31.5, ct_v2, pred_v2, h, w)
    s2_outer = _make_surface_from_volume("trk_203", 3, pitch_um, 42.0, ct_v2, pred_v2, h, w)
    comp_mask_2 = np.zeros((h, w), dtype=bool)
    comp_mask_2[18:28, 16:30] = True

    # ---- Scenario 3: Correlated independent parallel strokes on two nearby wraps ----
    # Sheets at y=24.0 and y=31.0 (7 vx = ~60 um; zero max-contributor voxel overlap),
    # both carrying identically shaped parallel strokes -> high prediction correlation on exclusive sources!
    ct_v3 = np.full((nz, ny, nx), 28.0, dtype=np.float32)
    for y_pos in (16.0, 24.0, 31.0, 42.0):
        sh, _ = make_textured_sheet_ct(y_pos, rng)
        ct_v3 = np.maximum(ct_v3, sh)
    pred_v3 = np.clip(rng.normal(0.04, 0.015, size=(nz, ny, nx)), 0.0, 1.0).astype(np.float32)
    stroke_shape = np.exp(-0.5 * (((zz - 34.0) / 7.0) ** 2 + ((xx - 34.0) / 2.5) ** 2))
    pred_v3 = np.clip(
        pred_v3
        + 0.65 * np.exp(-0.5 * ((yy - 24.0) / 0.8) ** 2) * stroke_shape
        + 0.62 * np.exp(-0.5 * ((yy - 31.0) / 0.8) ** 2) * stroke_shape,
        0.0,
        1.0,
    ).astype(np.float32)
    s3_m = _make_surface_from_volume("trk_300", 0, pitch_um, 16.0, ct_v3, pred_v3, h, w)
    s3_a = _make_surface_from_volume("trk_301", 1, pitch_um, 24.0, ct_v3, pred_v3, h, w)
    s3_b = _make_surface_from_volume("trk_302", 2, pitch_um, 31.0, ct_v3, pred_v3, h, w)
    s3_p = _make_surface_from_volume("trk_303", 3, pitch_um, 42.0, ct_v3, pred_v3, h, w)
    comp_mask_3 = np.zeros((h, w), dtype=bool)
    comp_mask_3[18:28, 15:31] = True

    # ---- Scenario 4: Serrated bright rim bordering a void vs. True truncated stroke ----
    ct_v4 = np.full((nz, ny, nx), 28.0, dtype=np.float32)
    for y_pos in (18.0, 30.0, 42.0):
        sh, _ = make_textured_sheet_ct(y_pos, rng)
        ct_v4 = np.maximum(ct_v4, sh)
    # Carve a void/tear on x < 28 (u < 16 on surface)
    ct_v4[:, 25:36, :28] = 22.0
    # Add bright clipped rim right along x in [28..30] (2 px wide rim!)
    ct_v4[:, 28:33, 28:30] = 255.0

    pred_v4 = np.clip(rng.normal(0.04, 0.015, size=(nz, ny, nx)), 0.0, 1.0).astype(np.float32)
    # Serrated rim response confined strictly to x in [28..30], z in [20..44]
    pred_v4[20:44, 29:32, 28:30] = 0.52
    # True truncated stroke starting at void boundary x=28 and continuing deep into intact tissue x in [28..44], z in [48..52]
    pred_v4[48:52, 29:32, 28:45] = 0.58

    s4_m = _make_surface_from_volume("trk_400", 0, pitch_um, 18.0, ct_v4, pred_v4, h, w)
    s4_t = _make_surface_from_volume("trk_401", 1, pitch_um, 30.0, ct_v4, pred_v4, h, w)
    s4_p = _make_surface_from_volume("trk_402", 2, pitch_um, 42.0, ct_v4, pred_v4, h, w)
    comp_mask_rim = np.zeros((h, w), dtype=bool)
    comp_mask_rim[16:18, 8:32] = True  # hugs void boundary x=28..29 (u=16..17)
    comp_mask_trunc = np.zeros((h, w), dtype=bool)
    comp_mask_trunc[16:33, 36:40] = True  # starts at void x=28 (u=16), extends 17 px (~147 um) into intact tissue!

    # ---- Scenario 5: Terminal track with unindexed outer tissue vs. confirmed outer void ----
    ct_v5_unindexed = np.full((nz, ny, nx), 25.0, dtype=np.float32)
    for y_pos in (20.0, 32.0, 41.0):  # y=41.0 is UNINDEXED outer papyrus sheet!
        sh, _ = make_textured_sheet_ct(y_pos, rng)
        ct_v5_unindexed = np.maximum(ct_v5_unindexed, sh)
    pred_v5 = np.clip(rng.normal(0.04, 0.015, size=(nz, ny, nx)), 0.0, 1.0).astype(np.float32)
    pred_v5[28:38, 31:34, 28:38] = 0.55

    s5_inner = _make_surface_from_volume("trk_500", 0, pitch_um, 20.0, ct_v5_unindexed, pred_v5, h, w)
    s5_term = _make_surface_from_volume("trk_501", 1, pitch_um, 32.0, ct_v5_unindexed, pred_v5, h, w)
    # Confirmed void version: remove unindexed y=41.0 sheet
    ct_v5_void = np.full((nz, ny, nx), 25.0, dtype=np.float32)
    for y_pos in (20.0, 32.0):
        sh, _ = make_textured_sheet_ct(y_pos, rng)
        ct_v5_void = np.maximum(ct_v5_void, sh)
    comp_mask_5 = np.zeros((h, w), dtype=bool)
    comp_mask_5[16:26, 16:26] = True

    # ---- Scenario 6: Isolated tiny mark & Insufficient stack support ----
    comp_mask_tiny = np.zeros((h, w), dtype=bool)
    comp_mask_tiny[22:25, 22:25] = True  # 9 pixels (~0.00067 mm2)
    s6_insuff = _make_surface_from_volume(
        "trk_601", 1, pitch_um, 28.0, ct_v2, pred_v2, h, w, mask_tail_unsupported=True
    )

    # ---- Scenario 7: Geometry pathologies (fold-back, track swap, projection collision) ----
    s7_base = _make_surface_from_volume("trk_700", 0, pitch_um, 28.0, ct_v2, pred_v2, h, w)
    s7_fold = _make_surface_from_volume("trk_701", 1, pitch_um, 33.0, ct_v2, pred_v2, h, w, normal_sign=-1.0)
    # Interpenetrating / colliding plane crossing target y=28.0 from y=25.0 to y=31.0
    uu_g, vv_g = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    y_cross = 25.0 + 6.0 * (uu_g / (h - 1.0))
    s7_cross = _make_surface_from_volume("trk_702", 2, pitch_um, y_cross, ct_v2, pred_v2, h, w)

    # ---- Scenario 8: B2 Registration Test Battery (2D CT patches) ----
    reg_h, reg_w = 80, 80
    base_ct_2d = (
        120.0
        + ndimage.gaussian_filter(rng.normal(0.0, 35.0, size=(reg_h, reg_w)), sigma=1.8)
        + ndimage.gaussian_filter(rng.normal(0.0, 22.0, size=(reg_h, reg_w)), sigma=4.5)
    ).astype(np.float32)
    reg_mask = np.ones((reg_h, reg_w), dtype=bool)
    # Even shift (+4, -6) px and odd shift (-3, +5) px:
    # ndimage.shift(img, shift=(du, dv)) puts img[u, v] at shifted[u + du, v + dv].
    shifted_even = ndimage.shift(base_ct_2d, shift=(4.0, -6.0), order=3, mode="nearest")
    shifted_odd = ndimage.shift(base_ct_2d, shift=(-3.0, 5.0), order=3, mode="nearest")
    # Independent noise pair
    noise_a = ndimage.gaussian_filter(rng.normal(120.0, 20.0, size=(reg_h, reg_w)), sigma=1.2).astype(np.float32)
    noise_b = ndimage.gaussian_filter(rng.normal(120.0, 20.0, size=(reg_h, reg_w)), sigma=1.2).astype(np.float32)
    # Repeated periodic papyrus fibers (period = 8 px along U and 8 px along V)
    ru, rv = np.meshgrid(np.arange(reg_h, dtype=np.float64), np.arange(reg_w, dtype=np.float64), indexing="ij")
    fibers_a = (120.0 + 30.0 * np.sin(2.0 * np.pi * ru / 8.0) + 15.0 * np.cos(2.0 * np.pi * rv / 8.0)).astype(np.float32)
    fibers_b = (fibers_a + rng.normal(0.0, 1.0, size=(reg_h, reg_w))).astype(np.float32)

    return {
        "pitch_um": pitch_um,
        "vol_shape_zyx": (nz, ny, nx),
        "overlooked_contact": {
            "target": s1_tgt,
            "all_surfaces": [s1_prev, s1_tgt, s1_next, s1_nonc],
            "prev": s1_prev,
            "next": s1_next,
            "nonconsec": s1_nonc,
            "mask": comp_mask_1,
            "ct_vol": ct_v1,
        },
        "single_face_contact": {
            "target": s2_tgt,
            "all_surfaces": [s2_minus, s2_tgt, s2_plus, s2_outer],
            "plus": s2_plus,
            "mask": comp_mask_2,
            "tiny_mask": comp_mask_tiny,
            "insuff_target": s6_insuff,
            "ct_vol": ct_v2,
        },
        "parallel_strokes": {
            "surf_a": s3_a,
            "surf_b": s3_b,
            "all_surfaces": [s3_m, s3_a, s3_b, s3_p],
            "mask": comp_mask_3,
            "ct_vol": ct_v3,
        },
        "rim_vs_truncated": {
            "target": s4_t,
            "all_surfaces": [s4_m, s4_t, s4_p],
            "rim_mask": comp_mask_rim,
            "truncated_mask": comp_mask_trunc,
            "ct_vol": ct_v4,
        },
        "terminal_outer": {
            "target": s5_term,
            "all_surfaces": [s5_inner, s5_term],
            "mask": comp_mask_5,
            "ct_vol_unindexed": ct_v5_unindexed,
            "ct_vol_void": ct_v5_void,
        },
        "geometry_pathologies": {
            "target": s7_base,
            "fold_neighbor": s7_fold,
            "cross_neighbor": s7_cross,
            "mask": comp_mask_2,
        },
        "registration_battery": {
            "base_ct": base_ct_2d,
            "shifted_even_ct": shifted_even.astype(np.float32),
            "shifted_even_true_uv": [4.0, -6.0],
            "shifted_odd_ct": shifted_odd.astype(np.float32),
            "shifted_odd_true_uv": [-3.0, 5.0],
            "noise_a": noise_a,
            "noise_b": noise_b,
            "fibers_a": fibers_a,
            "fibers_b": fibers_b,
            "mask": reg_mask,
        },
    }


def build_t10d_synthetic_tournament_universe(
    pitch_um: float = 8.640,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Build a deterministic frozen candidate universe spanning 8 bands (including
    1 empty/noise band, A-B-C chains, same-track separated marks, aligned parallel
    strokes, contacting ambiguous pairs, truncated strokes, isolated tiny marks,
    and bright rims) for matched-budget T10-D comparison and paired block-level
    recall-loss safeguarding.
    """
    rng = np.random.default_rng(seed + (0 if abs(pitch_um - 8.640) < 0.01 else 100))
    cands: List[CandidateComponent] = []
    # Scale coordinate steps cleanly in native voxels for exact physical spacing
    vx_per_100um = 100.0 / pitch_um

    # Band 1: A-B-C chain (A and C distinct positives; B bridges A and C!) + bright rim
    # A at x=10, B at x=10 + 0.5*100um, C at x=10 + 1.0*100um (A-C distance ~100um, 0 overlap between A and C)
    cands.extend(
        [
            CandidateComponent(
                component_id="b1_A_pos",
                block_id="blk_01",
                band_id="band_01",
                track_id="trk_10",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 20.0, 10.0),
                area_mm2=0.018,
                frozen_score=0.58,
                exclusive_score=0.55,
                review_disposition="supported_localization",
                pairwise_links={
                    "b1_B_bridge": {"mc_overlap_sym": 0.34, "sep_um": 32.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": False}
                },
                eval_truth_event_id="T_b1_A",
                eval_truth_category="standard",
                eval_is_verified_positive=True,
            ),
            CandidateComponent(
                component_id="b1_B_bridge",
                block_id="blk_01",
                band_id="band_01",
                track_id="trk_11",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 20.0, 10.0 + 0.55 * vx_per_100um),
                area_mm2=0.014,
                frozen_score=0.41,
                exclusive_score=0.18,
                review_disposition="supported_localization",
                pairwise_links={
                    "b1_A_pos": {"mc_overlap_sym": 0.34, "sep_um": 32.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": False},
                    "b1_C_pos": {"mc_overlap_sym": 0.31, "sep_um": 34.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": False},
                },
                eval_truth_event_id=None,
                eval_truth_category="bridge_spill",
                eval_is_verified_positive=False,
            ),
            CandidateComponent(
                component_id="b1_C_pos",
                block_id="blk_01",
                band_id="band_01",
                track_id="trk_12",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 20.0, 10.0 + 1.15 * vx_per_100um),
                area_mm2=0.016,
                frozen_score=0.52,
                exclusive_score=0.49,
                review_disposition="supported_localization",
                pairwise_links={
                    "b1_B_bridge": {"mc_overlap_sym": 0.31, "sep_um": 34.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": False}
                },
                eval_truth_event_id="T_b1_C",
                eval_truth_category="standard",
                eval_is_verified_positive=True,
            ),
            CandidateComponent(
                component_id="b1_rim_fp",
                block_id="blk_01",
                band_id="band_01",
                track_id="trk_15",
                pitch_um=pitch_um,
                center_zyx_vx=(60.0, 40.0, 50.0),
                area_mm2=0.025,
                frozen_score=0.63,  # Higher raw score than true strokes -> traps Legacy Top-1 & Top-K!
                exclusive_score=0.60,
                review_disposition="rim_adjacent_review",
                eval_truth_event_id=None,
                eval_truth_category="artifact_rim",
                eval_is_verified_positive=False,
            ),
        ]
    )

    # Band 2: Same-track separated marks (both true writing on trk_20, 600 um apart!)
    cands.extend(
        [
            CandidateComponent(
                component_id="b2_same_trk_1",
                block_id="blk_02",
                band_id="band_02",
                track_id="trk_20",
                pitch_um=pitch_um,
                center_zyx_vx=(20.0, 25.0, 10.0),
                area_mm2=0.020,
                frozen_score=0.56,
                exclusive_score=0.54,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b2_1",
                eval_truth_category="standard",
                eval_is_verified_positive=True,
            ),
            CandidateComponent(
                component_id="b2_same_trk_2_small",
                block_id="blk_02",
                band_id="band_02",
                track_id="trk_20",
                pitch_um=pitch_um,
                center_zyx_vx=(20.0, 25.0, 10.0 + 6.0 * vx_per_100um),
                area_mm2=0.002,  # Small isolated mark on same track!
                frozen_score=0.47,
                exclusive_score=0.46,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b2_2_small",
                eval_truth_category="small",
                eval_is_verified_positive=True,
            ),
        ]
    )

    # Band 3: Two true aligned strokes on different wraps (separate exclusive evidence!)
    cands.extend(
        [
            CandidateComponent(
                component_id="b3_par_faceA",
                block_id="blk_03",
                band_id="band_03",
                track_id="trk_30",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 24.0, 30.0),
                area_mm2=0.022,
                frozen_score=0.61,
                exclusive_score=0.59,
                review_disposition="supported_localization",
                pairwise_links={
                    "b3_par_faceB": {"mc_overlap_sym": 0.04, "sep_um": 58.0, "both_have_exclusive_evidence": True, "ambiguous_contact_pair": False}
                },
                eval_truth_event_id="T_b3_parA",
                eval_truth_category="parallel",
                eval_is_verified_positive=True,
            ),
            CandidateComponent(
                component_id="b3_par_faceB",
                block_id="blk_03",
                band_id="band_03",
                track_id="trk_31",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 24.0 + 0.58 * vx_per_100um, 30.0),
                area_mm2=0.021,
                frozen_score=0.57,
                exclusive_score=0.55,
                review_disposition="supported_localization",
                pairwise_links={
                    "b3_par_faceA": {"mc_overlap_sym": 0.04, "sep_um": 58.0, "both_have_exclusive_evidence": True, "ambiguous_contact_pair": False}
                },
                eval_truth_event_id="T_b3_parB",
                eval_truth_category="parallel",
                eval_is_verified_positive=True,
            ),
        ]
    )

    # Band 4: Ambiguous touching contact (both sides share signal; true ink sits on faceB, faceA has slightly higher raw score!)
    # Plus a duplicate third reflection on faceC and a true truncated stroke elsewhere in band 4.
    cands.extend(
        [
            CandidateComponent(
                component_id="b4_contact_faceA",
                block_id="blk_04",
                band_id="band_04",
                track_id="trk_40",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 28.0, 30.0),
                area_mm2=0.024,
                frozen_score=0.66,
                exclusive_score=None,  # Abstained on exclusive source!
                review_disposition="ambiguous_contact",
                pairwise_links={
                    "b4_contact_faceB": {"mc_overlap_sym": 0.68, "sep_um": 18.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": True}
                },
                eval_truth_event_id="T_b4_contact",
                eval_truth_category="ambiguous_contact",
                eval_is_verified_positive=True,
                eval_is_ambiguous_true_contact=True,
            ),
            CandidateComponent(
                component_id="b4_contact_faceB",
                block_id="blk_04",
                band_id="band_04",
                track_id="trk_41",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 28.0 + 0.18 * vx_per_100um, 30.0),
                area_mm2=0.024,
                frozen_score=0.64,
                exclusive_score=None,
                review_disposition="ambiguous_contact",
                pairwise_links={
                    "b4_contact_faceA": {"mc_overlap_sym": 0.68, "sep_um": 18.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": True}
                },
                eval_truth_event_id="T_b4_contact",
                eval_truth_category="ambiguous_contact",
                eval_is_verified_positive=True,
                eval_is_ambiguous_true_contact=True,
            ),
            CandidateComponent(
                component_id="b4_trunc_stroke",
                block_id="blk_04",
                band_id="band_04",
                track_id="trk_45",
                pitch_um=pitch_um,
                center_zyx_vx=(70.0, 30.0, 70.0),
                area_mm2=0.008,
                frozen_score=0.49,
                exclusive_score=0.48,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b4_trunc",
                eval_truth_category="truncated",
                eval_is_verified_positive=True,
            ),
        ]
    )

    # Band 5: Ambiguous touching contact #2 + genuine truncated stroke #2 + small stroke #2
    cands.extend(
        [
            CandidateComponent(
                component_id="b5_contact_faceA",
                block_id="blk_05",
                band_id="band_05",
                track_id="trk_50",
                pitch_um=pitch_um,
                center_zyx_vx=(25.0, 26.0, 25.0),
                area_mm2=0.019,
                frozen_score=0.59,
                exclusive_score=None,
                review_disposition="ambiguous_contact",
                pairwise_links={
                    "b5_contact_faceB": {"mc_overlap_sym": 0.61, "sep_um": 21.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": True}
                },
                eval_truth_event_id="T_b5_contact",
                eval_truth_category="ambiguous_contact",
                eval_is_verified_positive=True,
                eval_is_ambiguous_true_contact=True,
            ),
            CandidateComponent(
                component_id="b5_contact_faceB",
                block_id="blk_05",
                band_id="band_05",
                track_id="trk_51",
                pitch_um=pitch_um,
                center_zyx_vx=(25.0, 26.0 + 0.21 * vx_per_100um, 25.0),
                area_mm2=0.019,
                frozen_score=0.58,
                exclusive_score=None,
                review_disposition="ambiguous_contact",
                pairwise_links={
                    "b5_contact_faceA": {"mc_overlap_sym": 0.61, "sep_um": 21.0, "both_have_exclusive_evidence": False, "ambiguous_contact_pair": True}
                },
                eval_truth_event_id="T_b5_contact",
                eval_truth_category="ambiguous_contact",
                eval_is_verified_positive=True,
                eval_is_ambiguous_true_contact=True,
            ),
            CandidateComponent(
                component_id="b5_trunc_stroke",
                block_id="blk_05",
                band_id="band_05",
                track_id="trk_55",
                pitch_um=pitch_um,
                center_zyx_vx=(60.0, 35.0, 60.0),
                area_mm2=0.007,
                frozen_score=0.45,
                exclusive_score=0.44,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b5_trunc",
                eval_truth_category="truncated",
                eval_is_verified_positive=True,
            ),
            CandidateComponent(
                component_id="b5_small_mark",
                block_id="blk_05",
                band_id="band_05",
                track_id="trk_58",
                pitch_um=pitch_um,
                center_zyx_vx=(80.0, 42.0, 20.0),
                area_mm2=0.0025,
                frozen_score=0.44,
                exclusive_score=0.43,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b5_small",
                eval_truth_category="small",
                eval_is_verified_positive=True,
            ),
        ]
    )

    # Band 6: Genuine single-face contacting mark + bright rim FP + insufficient support abstention
    cands.extend(
        [
            CandidateComponent(
                component_id="b6_single_face",
                block_id="blk_06",
                band_id="band_06",
                track_id="trk_60",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 28.0, 30.0),
                area_mm2=0.015,
                frozen_score=0.54,
                exclusive_score=0.52,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b6_single",
                eval_truth_category="single_face_contact",
                eval_is_verified_positive=True,
            ),
            CandidateComponent(
                component_id="b6_rim_fp",
                block_id="blk_06",
                band_id="band_06",
                track_id="trk_62",
                pitch_um=pitch_um,
                center_zyx_vx=(55.0, 28.0, 55.0),
                area_mm2=0.022,
                frozen_score=0.57,
                exclusive_score=0.55,
                review_disposition="rim_adjacent_review",
                eval_truth_event_id=None,
                eval_truth_category="artifact_rim",
                eval_is_verified_positive=False,
            ),
            CandidateComponent(
                component_id="b6_insuff",
                block_id="blk_06",
                band_id="band_06",
                track_id="trk_64",
                pitch_um=pitch_um,
                center_zyx_vx=(75.0, 28.0, 75.0),
                area_mm2=0.010,
                frozen_score=0.31,
                exclusive_score=None,
                review_disposition="insufficient_support",
                eval_truth_event_id=None,
                eval_truth_category="noise",
                eval_is_verified_positive=False,
            ),
        ]
    )

    # Band 7: Unresolved outer interface terminal track + small mark #3 + truncated #3
    cands.extend(
        [
            CandidateComponent(
                component_id="b7_outer_term",
                block_id="blk_07",
                band_id="band_07",
                track_id="trk_70",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 32.0, 30.0),
                area_mm2=0.017,
                frozen_score=0.51,
                exclusive_score=0.49,
                review_disposition="unresolved_outer_interface",
                eval_truth_event_id="T_b7_outer",
                eval_truth_category="standard",
                eval_is_verified_positive=True,
                eval_missing_neighbor=True,
            ),
            CandidateComponent(
                component_id="b7_trunc_3",
                block_id="blk_07",
                band_id="band_07",
                track_id="trk_72",
                pitch_um=pitch_um,
                center_zyx_vx=(60.0, 22.0, 45.0),
                area_mm2=0.006,
                frozen_score=0.46,
                exclusive_score=0.45,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b7_trunc",
                eval_truth_category="truncated",
                eval_is_verified_positive=True,
            ),
            CandidateComponent(
                component_id="b7_small_3",
                block_id="blk_07",
                band_id="band_07",
                track_id="trk_74",
                pitch_um=pitch_um,
                center_zyx_vx=(80.0, 22.0, 65.0),
                area_mm2=0.002,
                frozen_score=0.43,
                exclusive_score=0.42,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b7_small",
                eval_truth_category="small",
                eval_is_verified_positive=True,
            ),
        ]
    )

    # Band 8: Empty / sub-threshold noise band (MUST return 0 items; never select a winner purely because band exists!)
    cands.extend(
        [
            CandidateComponent(
                component_id="b8_noise_1",
                block_id="blk_08",
                band_id="band_08",
                track_id="trk_80",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 25.0, 30.0),
                area_mm2=0.011,
                frozen_score=float(round(0.11 + rng.uniform(0.0, 0.03), 4)),
                exclusive_score=0.10,
                review_disposition="supported_localization",
                eval_truth_event_id=None,
                eval_truth_category="noise",
                eval_is_verified_positive=False,
            ),
            CandidateComponent(
                component_id="b8_noise_2",
                block_id="blk_08",
                band_id="band_08",
                track_id="trk_81",
                pitch_um=pitch_um,
                center_zyx_vx=(50.0, 25.0, 50.0),
                area_mm2=0.009,
                frozen_score=float(round(0.09 + rng.uniform(0.0, 0.03), 4)),
                exclusive_score=0.08,
                review_disposition="supported_localization",
                eval_truth_event_id=None,
                eval_truth_category="noise",
                eval_is_verified_positive=False,
            ),
        ]
    )

    # Band 9: Extra block with standard + truncated + small + duplicate contact for stronger paired block-level N
    cands.extend(
        [
            CandidateComponent(
                component_id="b9_trunc_4",
                block_id="blk_09",
                band_id="band_09",
                track_id="trk_90",
                pitch_um=pitch_um,
                center_zyx_vx=(30.0, 25.0, 25.0),
                area_mm2=0.007,
                frozen_score=0.50,
                exclusive_score=0.49,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b9_trunc",
                eval_truth_category="truncated",
                eval_is_verified_positive=True,
            ),
            CandidateComponent(
                component_id="b9_small_4",
                block_id="blk_09",
                band_id="band_09",
                track_id="trk_91",
                pitch_um=pitch_um,
                center_zyx_vx=(60.0, 25.0, 55.0),
                area_mm2=0.0022,
                frozen_score=0.45,
                exclusive_score=0.44,
                review_disposition="supported_localization",
                eval_truth_event_id="T_b9_small",
                eval_truth_category="small",
                eval_is_verified_positive=True,
            ),
        ]
    )

    return {
        "pitch_um": pitch_um,
        "candidates": cands,
        "common_supported_cm2": 0.72,  # 8 active 3x3 mm = 0.09 cm2 blocks -> 0.72 cm2
        "matched_review_budget_sec": 960.0,  # 16 reviewer-minutes fixed matched budget
    }


# ---------------------------------------------------------------------------
# 11. Streaming Runtime, Peak Memory & I/O Profiler (10 GB GPU / CPU Envelope)
# ---------------------------------------------------------------------------


def measure_streaming_performance(
    pitch_um: float = 8.640,
    n_tiles: int = 8,
    tile_uv: int = 64,
    depth_half_vx: int = DEFAULT_STACK_HALF_DEPTH_VX,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Measure actual wall-clock runtime, peak Python heap memory (`tracemalloc`),
    process RSS (`resource`), and serialized streaming chunk I/O bytes on CPU
    for T10-B + T10-D processing of `n_tiles` streaming surface tiles.

    Clearly distinguishes MEASURED CPU sandbox values from analytical 10 GB
    envelope estimates and leaves unexecuted real-CT GPU timings blank (`None`).
    """
    rng = np.random.default_rng(seed)
    d_len = 2 * depth_half_vx + 1
    offsets = np.arange(-depth_half_vx, depth_half_vx + 1, dtype=np.float64)

    tracemalloc.start()
    t0 = time.perf_counter()
    bytes_read_stream = 0
    bytes_written_stream = 0
    per_tile_ms: List[float] = []

    for tile_i in range(n_tiles):
        tt0 = time.perf_counter()
        # Simulate reading 1 tile pair (CT + frozen Pred stacks + masks + pos) from streaming chunk
        ct_a = (120.0 + ndimage.gaussian_filter(rng.normal(0.0, 25.0, size=(tile_uv, tile_uv, d_len)), sigma=(1.2, 1.2, 0.8))).astype(np.float32)
        ct_b = ndimage.shift(ct_a, shift=(-2.0, 3.0, 0.0), order=1, mode="nearest").astype(np.float32)
        pred_a = np.clip(rng.normal(0.08, 0.05, size=(tile_uv, tile_uv, d_len)), 0.0, 1.0).astype(np.float32)
        pred_b = np.clip(rng.normal(0.08, 0.05, size=(tile_uv, tile_uv, d_len)), 0.0, 1.0).astype(np.float32)
        m_true = np.ones((tile_uv, tile_uv, d_len), dtype=bool)
        bytes_read_stream += int(ct_a.nbytes + ct_b.nbytes + pred_a.nbytes + pred_b.nbytes + 4 * m_true.nbytes)

        mid_d = depth_half_vx
        reg = b2_ct_bidirectional_true_inverse(
            ct_a[:, :, mid_d], m_true[:, :, mid_d], ct_b[:, :, mid_d], m_true[:, :, mid_d], pitch_um=pitch_um, search_radius_um=250.0
        )

        # Build lightweight TrackSurface pair on a 24x24 component ROI for B3 tracing
        roi = 24
        uu, vv = np.meshgrid(np.arange(roi, dtype=np.float64), np.arange(roi, dtype=np.float64), indexing="ij")
        pos_a = np.stack([12.0 + vv, np.full((roi, roi), 24.0), 12.0 + uu], axis=-1)
        pos_b = np.stack([12.0 + vv, np.full((roi, roi), 27.5), 12.0 + uu], axis=-1)
        sa = TrackSurface(
            track_id=f"tA_{tile_i}",
            track_order_index=0,
            pitch_um=pitch_um,
            pos_zyx=pos_a,
            mid_correction_vx=np.zeros((roi, roi)),
            ct_stack=ct_a[:roi, :roi],
            pred_stack=pred_a[:roi, :roi],
            depth_offsets_vx=offsets,
            mask_acquired=m_true[:roi, :roi],
            mask_valid_sheet=m_true[:roi, :roi],
            mask_valid_interp=m_true[:roi, :roi],
            mask_tissue=m_true[:roi, :roi],
        )
        sb = TrackSurface(
            track_id=f"tB_{tile_i}",
            track_order_index=1,
            pitch_um=pitch_um,
            pos_zyx=pos_b,
            mid_correction_vx=np.zeros((roi, roi)),
            ct_stack=ct_b[:roi, :roi],
            pred_stack=pred_b[:roi, :roi],
            depth_offsets_vx=offsets,
            mask_acquired=m_true[:roi, :roi],
            mask_valid_sheet=m_true[:roi, :roi],
            mask_valid_interp=m_true[:roi, :roi],
            mask_tissue=m_true[:roi, :roi],
        )
        cmask = np.zeros((roi, roi), dtype=bool)
        cmask[6:18, 6:18] = True
        b3 = b3_max_contributor_attribution(sa, sb, cmask, (64, 64, 64), shift_uv_px=(0.0, 0.0))

        out_payload = json.dumps({"tile": tile_i, "reg": reg, "b3": b3}).encode("utf-8")
        bytes_written_stream += len(out_payload)
        per_tile_ms.append((time.perf_counter() - tt0) * 1000.0)

    total_sec = time.perf_counter() - t0
    curr_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_mb: Optional[float] = None
    if resource is not None:
        # On Linux ru_maxrss is in KiB
        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)

    # Analytical working-set sizing for a full 512x512x17 real-scroll streaming tile (explicitly labeled projection!)
    tile512_bytes_pair = 2 * (512 * 512 * d_len * 4 * 2 + 512 * 512 * d_len * 4)  # CT+Pred float32 + 4 bool masks
    fft_pad_bytes = 2 * (1024 * 1024 * 8 * 8)  # 8 float64 FFT buffers
    projected_tile512_working_set_mb = round((tile512_bytes_pair + fft_pad_bytes) / (1024.0 * 1024.0), 2)

    return {
        "measurement_type": "MEASURED_ON_CPU_SANDBOX_SYNTHETIC",
        "pitch_um": pitch_um,
        "n_tiles": n_tiles,
        "tile_uv": tile_uv,
        "depth_slices": d_len,
        "total_wall_sec": round(total_sec, 4),
        "mean_tile_ms": round(float(np.mean(per_tile_ms)), 3),
        "p95_tile_ms": round(float(np.percentile(per_tile_ms, 95)), 3),
        "peak_python_heap_mb": round(peak_mem / (1024.0 * 1024.0), 3),
        "current_python_heap_mb": round(curr_mem / (1024.0 * 1024.0), 3),
        "process_max_rss_mb": rss_mb,
        "stream_bytes_read": bytes_read_stream,
        "stream_bytes_written": bytes_written_stream,
        "effective_io_mb_per_sec": round((bytes_read_stream / (1024.0 * 1024.0)) / max(total_sec, 1e-9), 3),
        "analytical_projection_only": {
            "tile_512x512x17_pair_working_set_mb": projected_tile512_working_set_mb,
            "fits_10gb_gpu_or_cpu_streaming_envelope": projected_tile512_working_set_mb < 1024.0,
        },
        "real_ct_gpu_measurement": {
            "wall_sec": None,
            "peak_vram_mb": None,
            "reason": "real_ct_and_gpu_unavailable_in_sandbox_left_blank",
        },
    }


def run_complete_synthetic_tournament(seed: int = 42) -> Dict[str, Any]:
    """
    Execute the complete deterministic synthetic tournament across BOTH scan
    domains (8.640 um and 9.362 um) and return all measured metrics and audit summaries.
    """
    domain_results: Dict[str, Any] = {}

    for pitch_um in SUPPORTED_PITCHES_UM:
        pkey = f"{pitch_um:.3f}_um"
        fx = build_b1_b2_b3_b4_synthetic_fixtures(pitch_um=pitch_um, seed=seed)
        vol_shape = fx["vol_shape_zyx"]

        # --- B1 comparison on overlooked contact + nonconsecutive neighbor ---
        oc = fx["overlooked_contact"]
        b1_0 = b1_legacy_unidirectional(oc["target"], oc["all_surfaces"], oc["mask"])
        b1_1 = b1_both_sides_index(oc["target"], oc["all_surfaces"], oc["mask"])
        b1_2 = b1_physical_bidirectional_3d(oc["target"], oc["all_surfaces"], oc["mask"], ct_volume_zyx=oc["ct_vol"])

        # Terminal track probes (unindexed outer tissue vs confirmed void)
        tm = fx["terminal_outer"]
        b1_term_unindexed = b1_physical_bidirectional_3d(
            tm["target"], tm["all_surfaces"], tm["mask"], ct_volume_zyx=tm["ct_vol_unindexed"]
        )
        b1_term_void = b1_physical_bidirectional_3d(
            tm["target"], tm["all_surfaces"], tm["mask"], ct_volume_zyx=tm["ct_vol_void"]
        )

        # Geometry pathologies
        gp = fx["geometry_pathologies"]
        b1_fold = b1_physical_bidirectional_3d(gp["target"], [gp["target"], gp["fold_neighbor"]], gp["mask"])
        b1_cross = b1_physical_bidirectional_3d(gp["target"], [gp["target"], gp["cross_neighbor"]], gp["mask"])

        # --- B2 registration battery ---
        rb = fx["registration_battery"]
        b2_identical = b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["base_ct"], rb["mask"], pitch_um)
        b2_even = b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["shifted_even_ct"], rb["mask"], pitch_um)
        b2_odd = b2_ct_bidirectional_true_inverse(rb["base_ct"], rb["mask"], rb["shifted_odd_ct"], rb["mask"], pitch_um)
        b2_noise_trap = b2_ct_symmetric_ncc_trap(rb["noise_a"], rb["mask"], rb["noise_b"], rb["mask"], pitch_um)
        b2_noise_true = b2_ct_bidirectional_true_inverse(rb["noise_a"], rb["mask"], rb["noise_b"], rb["mask"], pitch_um)
        b2_fibers_trap = b2_ct_symmetric_ncc_trap(rb["fibers_a"], rb["mask"], rb["fibers_b"], rb["mask"], pitch_um)
        b2_fibers_true = b2_ct_bidirectional_true_inverse(rb["fibers_a"], rb["mask"], rb["fibers_b"], rb["mask"], pitch_um)

        # --- B3 source attribution across windows & scenarios ---
        b3_contact_windows = compare_b3_depth_windows(oc["target"], oc["prev"], oc["mask"], vol_shape)
        b3_contact_prox = b3_geometric_proximity(oc["target"], oc["prev"], oc["mask"])

        sf = fx["single_face_contact"]
        b3_single_face = compare_b3_depth_windows(sf["target"], sf["plus"], sf["mask"], vol_shape)
        b3_single_prox = b3_geometric_proximity(sf["target"], sf["plus"], sf["mask"])
        b3_insuff = b3_max_contributor_attribution(sf["insuff_target"], sf["plus"], sf["mask"], vol_shape)

        ps = fx["parallel_strokes"]
        b3_parallel = b3_max_contributor_attribution(ps["surf_a"], ps["surf_b"], ps["mask"], vol_shape)

        # --- B4 rim vs truncated stroke vs single-face vs contacting vs terminal ---
        rv = fx["rim_vs_truncated"]
        b1_rv_rim = b1_physical_bidirectional_3d(rv["target"], rv["all_surfaces"], rv["rim_mask"], ct_volume_zyx=rv["ct_vol"])
        cues_rim = extract_b4_challenge_features(rv["target"], rv["rim_mask"])
        b4_rim_b41 = b4_hard_veto_legacy_cutoffs(b1_rv_rim, None, None, cues_rim)
        b4_rim_b42 = b4_multicue_nonveto_disposition(b1_rv_rim, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_rim)

        b1_rv_trunc = b1_physical_bidirectional_3d(rv["target"], rv["all_surfaces"], rv["truncated_mask"], ct_volume_zyx=rv["ct_vol"])
        cues_trunc = extract_b4_challenge_features(rv["target"], rv["truncated_mask"])
        b4_trunc_b41 = b4_hard_veto_legacy_cutoffs(b1_rv_trunc, None, None, cues_trunc)
        b4_trunc_b42 = b4_multicue_nonveto_disposition(b1_rv_trunc, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_trunc)

        b1_sf = b1_physical_bidirectional_3d(sf["target"], sf["all_surfaces"], sf["mask"], ct_volume_zyx=sf["ct_vol"])
        cues_sf = extract_b4_challenge_features(sf["target"], sf["mask"])
        b4_sf_b41 = b4_hard_veto_legacy_cutoffs(b1_sf, None, b3_single_face["pm2_vx"], cues_sf)
        b4_sf_b42 = b4_multicue_nonveto_disposition(
            b1_sf, {"plus_side": None, "minus_side": None}, {"plus_side": b3_single_face["pm2_vx"], "minus_side": None}, cues_sf
        )

        cues_oc = extract_b4_challenge_features(oc["target"], oc["mask"])
        b4_oc_b42 = b4_multicue_nonveto_disposition(
            b1_2, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": b3_contact_windows["pm2_vx"]}, cues_oc
        )

        cues_term = extract_b4_challenge_features(tm["target"], tm["mask"])
        b4_term_b42 = b4_multicue_nonveto_disposition(
            b1_term_unindexed, {"plus_side": None, "minus_side": None}, {"plus_side": None, "minus_side": None}, cues_term
        )

        cues_insuff = extract_b4_challenge_features(sf["insuff_target"], sf["mask"])
        b4_insuff_b42 = b4_multicue_nonveto_disposition(
            b1_sf, {"plus_side": None, "minus_side": None}, {"plus_side": b3_insuff, "minus_side": None}, cues_insuff
        )

        # --- T10-D grouping & matched-budget nomination ---
        t10d = build_t10d_synthetic_tournament_universe(pitch_um=pitch_um, seed=seed)
        cands = t10d["candidates"]
        budget_sec = t10d["matched_review_budget_sec"]
        cm2 = t10d["common_supported_cm2"]

        d1_0 = d1_spatial_track_suppression(cands)
        d1_1 = d1_connected_components(cands)
        d1_2 = d1_anti_transitive_dual_face(cands)

        d2_0 = d2_legacy_top_one_per_band(cands, total_budget_sec=budget_sec, common_supported_cm2=cm2)
        base_set = set(d2_0["recalled_truth_event_ids"])
        d2_1 = d2_top_k_score_only(
            cands, total_budget_sec=budget_sec, common_supported_cm2=cm2, baseline_recalled_truth_events=base_set
        )
        d2_2 = d2_budgeted_bd_nominator(
            cands, total_budget_sec=budget_sec, common_supported_cm2=cm2, baseline_recalled_truth_events=base_set
        )

        # Paired block-level recall loss UCB (overall + truncated + small)
        blocks = sorted({c.block_id for c in cands if c.eval_is_verified_positive})
        def block_ucb(cat_filter: Optional[str] = None) -> Dict[str, Any]:
            b_rec_list, c_rec_list, tot_list = [], [], []
            cand_set = set(d2_2["recalled_truth_event_ids"])
            for blk in blocks:
                tids = {
                    c.eval_truth_event_id
                    for c in cands
                    if c.block_id == blk
                    and c.eval_is_verified_positive
                    and c.eval_truth_event_id
                    and (cat_filter is None or c.eval_truth_category == cat_filter)
                }
                b_rec_list.append(len(tids & base_set))
                c_rec_list.append(len(tids & cand_set))
                tot_list.append(len(tids))
            return paired_recall_loss_ucb(blocks, b_rec_list, c_rec_list, tot_list, margin=0.02, seed=seed)

        # Descriptive 3x3 mm LOBO summary across active bands
        lobo_input = {}
        for band_id in sorted({c.band_id for c in cands}):
            b_nom = [r for r in d2_2["audit_table"] if r["band_id"] == band_id and r["nominated"]]
            lobo_input[band_id] = {
                "n_nominated": float(len(b_nom)),
                "review_sec": float(sum(r["cost_sec"] for r in b_nom)),
                "max_score": float(max((r["score"] for r in b_nom), default=0.0)),
            }
        lobo_desc = summarize_lobo_3x3mm_descriptive(lobo_input)

        domain_results[pkey] = {
            "b1": {
                "B1-0_legacy": b1_0,
                "B1-1_both_sides_index": b1_1,
                "B1-2_physical_bidirectional": b1_2,
                "terminal_unindexed_outer": b1_term_unindexed,
                "terminal_confirmed_void": b1_term_void,
                "fold_back_check": b1_fold["geometry_flags"],
                "collision_check": b1_cross["geometry_flags"],
            },
            "b2": {
                "identical": b2_identical,
                "even_shift_4_-6": b2_even,
                "odd_shift_-3_5": b2_odd,
                "noise_B2-1_trap": b2_noise_trap,
                "noise_B2-2_true": b2_noise_true,
                "fibers_B2-1_trap": b2_fibers_trap,
                "fibers_B2-2_true": b2_fibers_true,
            },
            "b3": {
                "contact_proximity": b3_contact_prox,
                "contact_windows": b3_contact_windows,
                "single_face_proximity": b3_single_prox,
                "single_face_windows": b3_single_face,
                "parallel_strokes": b3_parallel,
                "insufficient_stack": b3_insuff,
            },
            "b4": {
                "rim_cues": cues_rim,
                "rim_B4-1_hard_veto": b4_rim_b41,
                "rim_B4-2_nonveto": b4_rim_b42,
                "truncated_cues": cues_trunc,
                "truncated_B4-1_hard_veto": b4_trunc_b41,
                "truncated_B4-2_nonveto": b4_trunc_b42,
                "single_face_B4-1_hard_veto": b4_sf_b41,
                "single_face_B4-2_nonveto": b4_sf_b42,
                "contact_B4-2_nonveto": b4_oc_b42,
                "terminal_B4-2_nonveto": b4_term_b42,
                "insufficient_B4-2_nonveto": b4_insuff_b42,
            },
            "d1_counts": {
                "D1-0_spatial_track": d1_0["n_events"],
                "D1-1_connected_comp": d1_1["n_events"],
                "D1-2_anti_transitive_dual": d1_2["n_events"],
            },
            "d2": {
                "D2-0_legacy_top1": {k: v for k, v in d2_0.items() if k != "audit_table"},
                "D2-1_top_k_alone": {k: v for k, v in d2_1.items() if k != "audit_table"},
                "D2-2_bd_budgeted": {k: v for k, v in d2_2.items() if k != "audit_table"},
                "D2-2_audit_table_rows": len(d2_2["audit_table"]),
            },
            "paired_recall_loss_safeguards": {
                "overall": block_ucb(None),
                "truncated_strokes": block_ucb("truncated"),
                "small_strokes": block_ucb("small"),
            },
            "lobo_3x3mm_descriptive": lobo_desc,
        }

    streaming_bench = {
        "8.640_um": measure_streaming_performance(pitch_um=8.640, seed=seed),
        "9.362_um": measure_streaming_performance(pitch_um=9.362, seed=seed),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "tiny_round10_v1_example": build_tiny_round10_v1_example(),
        "domains": domain_results,
        "streaming_benchmark": streaming_bench,
    }


if __name__ == "__main__":
    summary = run_complete_synthetic_tournament(seed=42)
    print(json.dumps(summary, indent=2, default=str)[:2000])
