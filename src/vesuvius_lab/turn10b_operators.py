"""Round 10B Reference Implementation: Continuity, Acquisition Planning & Morphology.

Deterministic Python 3.12 NumPy/SciPy reference implementation for:
  - Shared handoff record schema: `round10.v1` (point & component records + validator)
  - T10-A (Prioritized):
      A1: Input validity, scan-relative triage, targeted resampling & separability
      A2: Budget-matched corridor design & radial-exit / coverage-hole / perfect-coverage defect diagnosis
      A3: Continuity metrology on a common surface (arc integration, single Jacobian, ±8 stack vs lamina)
      A4: Lattice phase stability (modulo-192 assertion, 2x2 Phase x Support, separate axial test, seam audit)
      A5: Full-ledger cost accounting & cluster-aware shadow skip one-sided 95% upper risk bound
  - T10-C:
      C1: CT-only substrate & defect classifier (masked stencils, observable cavity preservation, two pitches)
      C2: Prediction-dependent stroke geometry & morphology descriptors (matched recall & review time)
  - Evaluation hygiene:
      Physical-event grouping, scale-0 XY embargo verifier, legacy overlapping-pair exclusion,
      and streaming CPU runtime / peak memory / byte-I/O instrumentation.

Strict invariants enforced throughout:
  - Seed = 42 deterministic NumPy RNG (`np.random.default_rng`).
  - Local synthetic fixtures only; immutable frozen predictions; no external I/O or training.
  - Eligible lower-two-thirds axial material only.
  - Missing/unsupported samples remain masked (never coerced to measured zero).
  - T10-A and T10-C1 never access frozen prediction volumes or ink labels.
  - No active scientific skips or hard vetoes; all scientific skips remain shadow-only.
  - Local runs have actual cloud CU = 0.0, so yield per actual cloud CU is explicitly None (undefined).
"""

from __future__ import annotations

import dataclasses
import json
import math
try:
    import resource
except ImportError:  # Windows portability guard (logged in RETURN_PROVENANCE_MANIFEST.json)
    resource = None  # type: ignore[assignment]
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np
from scipy import ndimage, stats

# =============================================================================
# Global Constants & Domain Parameters
# =============================================================================

SCHEMA_VERSION: str = "round10.v1"
DEFAULT_SEED: int = 42
PITCH_A_UM: float = 8.640
PITCH_B_UM: float = 9.362
SUPPORTED_PITCHES_UM: tuple[float, float] = (PITCH_A_UM, PITCH_B_UM)

CUBE_SIZE_VOX: int = 256
XY_STRIDE_VOX: int = 192
AXIAL_STRIDE_VOX: int = 208
AXIAL_STEPS_DEFAULT: int = 3
GUIDE_SEARCH_RADIUS_VOX: int = 105
LEGACY_XY_CELL_CAP: int = 14
DEFAULT_STACK_HALF_DEPTH_VOX: int = 8  # ±8 native voxels -> 17 samples
FROZEN_LANE_CUTOFF: float = 0.16

# Historical overlapping CT pair excluded from calibration (85% field overlap, both contain ink labels)
EXCLUDED_HISTORICAL_PAIR_IDS: frozenset[str] = frozenset(
    {"legacy_purported_pos_ct", "legacy_purported_neg_ct", "legacy_85pct_overlap_pair"}
)


# =============================================================================
# 0. Shared Handoff Schema: `round10.v1`
# =============================================================================

@dataclass(frozen=True)
class Round10PointRecord:
    """Per-point handoff record conforming to `round10.v1`."""

    schema_version: str
    block_id: str
    track_id: str
    sample_id: str
    voxel_pitch_um: float
    position_zyx_vox: tuple[float, float, float]
    tangent_u_zyx: Optional[tuple[float, float, float]]
    tangent_v_zyx: Optional[tuple[float, float, float]]
    normal_zyx: Optional[tuple[float, float, float]]
    sign_convention: str
    transform_version: str
    mid_surface_correction_vox: Optional[float]
    signed_depth_offsets_vox: tuple[float, ...]
    ct_stack: tuple[Optional[float], ...]
    frozen_pred_stack: Optional[tuple[Optional[float], ...]]
    mask_acquired: bool
    mask_valid_sheet: bool
    mask_valid_interp: bool
    mask_tissue: bool
    area_mm2: Optional[float]
    source_sample_ids: tuple[str, ...]
    interpolation_weights: tuple[float, ...]
    null_reasons: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Round10ComponentRecord:
    """Per-component handoff record conforming to `round10.v1`."""

    schema_version: str
    component_id: str
    block_id: str
    track_id: str
    footprint_bbox_zyx_vox: tuple[int, int, int, int, int, int]
    area_mm2: Optional[float]
    neighboring_track_ids: dict[str, Optional[str]]
    evidence_by_side: dict[str, Optional[dict[str, Optional[float]]]]
    uncertainty_by_side: dict[str, Optional[dict[str, Optional[float]]]]
    geometry_flags: dict[str, Any]  # T10-C1 CT-only substrate & censoring flags
    morphology_features: Optional[dict[str, Any]]  # T10-C2 prediction-dependent; optional for B/D
    exclusion_reason: Optional[str]
    event_membership: Optional[str]  # Owned by Commission 10A (D)
    acquisition_disposition: str  # Owned by Commission 10B (A); separate from review
    review_disposition: Optional[str]  # Owned by Commission 10A (D); separate from acquisition
    costs: dict[str, Optional[float]]
    null_reasons: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def validate_round10_v1_point(rec: Round10PointRecord) -> list[str]:
    """Validate `round10.v1` point invariants. Returns list of violation messages (empty = valid)."""
    errors: list[str] = []
    if rec.schema_version != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}, got {rec.schema_version}")
    if rec.voxel_pitch_um not in SUPPORTED_PITCHES_UM:
        errors.append(f"voxel_pitch_um {rec.voxel_pitch_um} not in {SUPPORTED_PITCHES_UM}")
    if len(rec.position_zyx_vox) != 3:
        errors.append("position_zyx_vox must have length 3 (ZYX)")
    if len(rec.ct_stack) != len(rec.signed_depth_offsets_vox):
        errors.append("ct_stack length must match signed_depth_offsets_vox")
    if rec.frozen_pred_stack is not None and len(rec.frozen_pred_stack) != len(rec.signed_depth_offsets_vox):
        errors.append("frozen_pred_stack length must match signed_depth_offsets_vox")

    # Unit-normal check when present
    if rec.normal_zyx is not None:
        n_norm = float(np.linalg.norm(np.asarray(rec.normal_zyx, dtype=np.float64)))
        if abs(n_norm - 1.0) > 1e-4:
            errors.append(f"normal_zyx must be unit length, got {n_norm:.6f}")

    # Interpolation weight invariants
    if len(rec.source_sample_ids) != len(rec.interpolation_weights):
        errors.append("source_sample_ids and interpolation_weights length mismatch")
    if rec.mask_valid_interp:
        if not rec.interpolation_weights:
            errors.append("mask_valid_interp=True requires non-empty interpolation_weights")
        elif any(w <= 0.0 for w in rec.interpolation_weights):
            errors.append("interpolation_weights must be strictly positive (exclude zero weights)")
        elif abs(sum(rec.interpolation_weights) - 1.0) > 1e-4:
            errors.append(f"interpolation_weights must sum to 1.0, got {sum(rec.interpolation_weights):.6f}")
    else:
        # Unsupported pixels must stay masked and never fabricate positive weights or tissue
        if rec.mask_tissue and not rec.mask_acquired:
            errors.append("mask_tissue cannot be True when mask_acquired is False")

    # Null measurements must carry an explicit reason
    nullable_fields = [
        "tangent_u_zyx",
        "tangent_v_zyx",
        "normal_zyx",
        "mid_surface_correction_vox",
        "frozen_pred_stack",
        "area_mm2",
    ]
    for fname in nullable_fields:
        if getattr(rec, fname) is None and fname not in rec.null_reasons:
            errors.append(f"null field '{fname}' missing entry in null_reasons")
    if any(v is None for v in rec.ct_stack) and "ct_stack" not in rec.null_reasons:
        errors.append("ct_stack contains None without 'ct_stack' entry in null_reasons")
    return errors


def validate_round10_v1_component(rec: Round10ComponentRecord) -> list[str]:
    """Validate `round10.v1` component invariants."""
    errors: list[str] = []
    if rec.schema_version != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}, got {rec.schema_version}")
    if len(rec.footprint_bbox_zyx_vox) != 6:
        errors.append("footprint_bbox_zyx_vox must be 6-tuple (z0,z1,y0,y1,x0,x1)")
    for side in ("plus_normal", "minus_normal"):
        if side not in rec.neighboring_track_ids:
            errors.append(f"neighboring_track_ids missing required side '{side}'")
        elif rec.neighboring_track_ids[side] is None and f"neighbor_{side}" not in rec.null_reasons:
            errors.append(f"unknown neighbor '{side}' missing 'neighbor_{side}' in null_reasons")
    if rec.area_mm2 is None and "area_mm2" not in rec.null_reasons:
        errors.append("null area_mm2 missing reason in null_reasons")
    if rec.morphology_features is None and "morphology_features" not in rec.null_reasons:
        errors.append("null morphology_features missing reason in null_reasons")
    # Acquisition and review dispositions must remain separated
    if rec.acquisition_disposition == "" or rec.acquisition_disposition is None:
        errors.append("acquisition_disposition must be explicitly populated")
    # Local run cloud CU must be None with reason if cloud_cu_actual == 0.0
    if rec.costs.get("actual_cloud_cu") == 0.0:
        if rec.costs.get("yield_mm_per_actual_cloud_cu") is not None:
            errors.append("yield_mm_per_actual_cloud_cu must be None when actual_cloud_cu == 0.0")
        if "yield_mm_per_actual_cloud_cu" not in rec.null_reasons:
            errors.append("missing null_reason for undefined yield_mm_per_actual_cloud_cu")
    return errors


def make_tiny_round10_v1_example() -> dict[str, Any]:
    """Construct a minimal, schema-valid `round10.v1` handoff bundle (2 points + 1 component)."""
    offsets = (-2.0, -1.0, 0.0, 1.0, 2.0)
    pt_valid = Round10PointRecord(
        schema_version=SCHEMA_VERSION,
        block_id="blk_syn_001",
        track_id="trk_opaque_a7",
        sample_id="smp_0001",
        voxel_pitch_um=PITCH_A_UM,
        position_zyx_vox=(1420.5, 812.25, 1104.75),
        tangent_u_zyx=(0.0, 0.8, 0.6),
        tangent_v_zyx=(1.0, 0.0, 0.0),
        normal_zyx=(0.0, 0.6, -0.8),
        sign_convention="right_handed_zyx_outward_positive",
        transform_version="native_zyx_affine_v1",
        mid_surface_correction_vox=0.35,
        signed_depth_offsets_vox=offsets,
        ct_stack=(210.4, 485.2, 612.8, 492.0, 198.1),
        frozen_pred_stack=None,  # T10-A runs strictly before predictions
        mask_acquired=True,
        mask_valid_sheet=True,
        mask_valid_interp=True,
        mask_tissue=True,
        area_mm2=round((PITCH_A_UM * 1e-3) ** 2, 10),
        source_sample_ids=("vox_1420_812_1104", "vox_1420_812_1105"),
        interpolation_weights=(0.65, 0.35),
        null_reasons={"frozen_pred_stack": "pre_inference_stage_t10a_prediction_free"},
    )
    pt_unsupported = Round10PointRecord(
        schema_version=SCHEMA_VERSION,
        block_id="blk_syn_001",
        track_id="trk_opaque_a7",
        sample_id="smp_0002",
        voxel_pitch_um=PITCH_A_UM,
        position_zyx_vox=(1420.5, 813.25, 1104.75),
        tangent_u_zyx=None,
        tangent_v_zyx=None,
        normal_zyx=None,
        sign_convention="right_handed_zyx_outward_positive",
        transform_version="native_zyx_affine_v1",
        mid_surface_correction_vox=None,
        signed_depth_offsets_vox=offsets,
        ct_stack=(None, None, None, None, None),
        frozen_pred_stack=None,
        mask_acquired=False,
        mask_valid_sheet=False,
        mask_valid_interp=False,
        mask_tissue=False,
        area_mm2=None,
        source_sample_ids=(),
        interpolation_weights=(),
        null_reasons={
            "tangent_u_zyx": "unacquired_cube_boundary",
            "tangent_v_zyx": "unacquired_cube_boundary",
            "normal_zyx": "unacquired_cube_boundary",
            "mid_surface_correction_vox": "unacquired_cube_boundary",
            "ct_stack": "unacquired_cube_boundary_never_zero_imputed",
            "frozen_pred_stack": "pre_inference_stage_t10a_prediction_free",
            "area_mm2": "unsupported_pixel_masked",
        },
    )
    comp = Round10ComponentRecord(
        schema_version=SCHEMA_VERSION,
        component_id="cmp_syn_0042",
        block_id="blk_syn_001",
        track_id="trk_opaque_a7",
        footprint_bbox_zyx_vox=(1380, 1460, 790, 840, 1080, 1130),
        area_mm2=0.148,
        neighboring_track_ids={"plus_normal": "trk_opaque_b3", "minus_normal": None},
        evidence_by_side={"plus_normal": None, "minus_normal": None},
        uncertainty_by_side={"plus_normal": None, "minus_normal": None},
        geometry_flags={
            "substrate_class": "intact",
            "observable_cavity": False,
            "fold_crest": False,
            "tear": False,
            "mixed_defect": False,
            "stencil_censoring_frac": 0.04,
            "ct_only_verified": True,
        },
        morphology_features={
            "connected_length_mm": 0.92,
            "skeleton_width_median_mm": 0.24,
            "in_exploratory_015_045mm_width_band": True,
            "branch_points": 1,
            "persistence_score": 0.78,
            "truncated_at_boundary": False,
            "support_flag": "full_support",
        },
        exclusion_reason=None,
        event_membership=None,
        acquisition_disposition="acquired_valid",
        review_disposition=None,
        costs={
            "local_wall_s": 0.042,
            "probe_s": 0.006,
            "io_s": 0.008,
            "sync_s": 0.002,
            "retry_s": 0.0,
            "actual_cloud_cu": 0.0,
            "yield_mm_per_actual_cloud_cu": None,
            "model_cloud_cu_estimate": 0.0115,
        },
        null_reasons={
            "neighbor_minus_normal": "outer_terminal_side_unindexed",
            "evidence_by_side": "owned_by_commission_10a_t10b",
            "uncertainty_by_side": "owned_by_commission_10a_t10b",
            "event_membership": "owned_by_commission_10a_t10d",
            "review_disposition": "owned_by_commission_10a_t10d",
            "yield_mm_per_actual_cloud_cu": "local_run_zero_actual_cloud_cu_undefined",
        },
    )
    assert not validate_round10_v1_point(pt_valid)
    assert not validate_round10_v1_point(pt_unsupported)
    assert not validate_round10_v1_component(comp)
    return {
        "schema_version": SCHEMA_VERSION,
        "points": [pt_valid.to_dict(), pt_unsupported.to_dict()],
        "components": [comp.to_dict()],
    }


# =============================================================================
# 1. T10-A1 · Input Validity, Scan-Relative Triage & Sheet Separability
# =============================================================================

@dataclass
class ProbeVolumeFixture:
    """Synthetic 3D CT probe block (eligible lower-2/3 slice) for T10-A1 triage testing."""

    name: str
    ground_truth_state: Literal[
        "INVALID_MISSING_OR_CORRUPT",
        "GENUINE_EMPTY_SPACE",
        "PARTIAL_PADDING",
        "BLANK_CHUNK",
        "INTERNAL_VOID",
        "SPARSE_INTACT_TISSUE",
        "LOW_CONTRAST_COMPRESSED",
        "HIGHLY_TILTED_SHEET",
        "INFORMATIVE_WEAK_LEGACY_PROBES",
        "RECOVERABLE_LAMINAR_SHEET",
    ]
    volume: np.ndarray  # float32 (Z, Y, X)
    acquired_mask: np.ndarray  # bool (Z, Y, X)
    voxel_pitch_um: float
    is_usable_sheet: bool
    is_confirmed_invalid: bool
    band_full_volume: Optional[np.ndarray] = None  # For targeted resampling
    band_acquired_mask: Optional[np.ndarray] = None


@dataclass
class ScanNoiseReference:
    """Robust scan-relative background CT air distribution estimated from eligible lower-2/3."""

    mu_air: float
    sigma_air: float
    tissue_z_threshold: float = 3.5
    p95_tissue_intensity: float = 650.0


@dataclass
class TriageDecision:
    operator: str
    fixture_name: str
    predicted_state: str
    action: Literal["REJECT_CONFIRMED_INVALID", "SHADOW_WARNING_RETAIN", "ACQUIRE_NORMAL"]
    p_recoverable: Optional[float]
    p_recoverable_ci95: Optional[tuple[float, float]]
    separability_score: Optional[float]
    support_fraction: float
    resampled: bool
    reason_codes: list[str]
    legacy_probe_max_score: float


def _make_laminar_volume(
    shape: tuple[int, int, int],
    pitch_um: float,
    rng: np.random.Generator,
    tilt_deg: float = 0.0,
    sheet_spacing_um: float = 160.0,
    sheet_thickness_um: float = 70.0,
    sheet_amp: float = 420.0,
    air_mu: float = 120.0,
    air_sigma: float = 18.0,
    sparse_fraction: float = 1.0,
    void_radius_vox: float = 0.0,
) -> np.ndarray:
    """Generate a synthetic 3D CT subvolume of parallel carbonized papyrus sheets."""
    z, y, x = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    theta = math.radians(tilt_deg)
    # Normal vector tilted in (Z, Y) plane; X runs roughly tangential
    coord_um = (math.sin(theta) * z + math.cos(theta) * y) * pitch_um
    phase = (coord_um % sheet_spacing_um) - 0.5 * sheet_spacing_um
    sigma_t = max(sheet_thickness_um / 2.355, pitch_um)
    sheets = sheet_amp * np.exp(-0.5 * (phase / sigma_t) ** 2)

    if sparse_fraction < 1.0:
        # Restrict tissue to a clean contiguous patch occupying ~sparse_fraction of the cube
        edge_frac = sparse_fraction ** (1.0 / 2.0)
        y_hi = int(round(shape[1] * edge_frac))
        x_hi = int(round(shape[2] * edge_frac))
        patch = np.zeros(shape, dtype=np.float32)
        patch[:, : max(y_hi, 6), : max(x_hi, 6)] = 1.0
        sheets = sheets * patch

    if void_radius_vox > 0.0:
        cz, cy, cx = shape[0] / 2.0, shape[1] / 2.0, shape[2] / 2.0
        dist2 = (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2
        sheets = np.where(dist2 <= void_radius_vox**2, 0.0, sheets)

    noise = rng.normal(loc=air_mu, scale=air_sigma, size=shape).astype(np.float32)
    return (noise + sheets).astype(np.float32)


def build_t10a1_fixtures(
    seed: int = DEFAULT_SEED,
    pitch_um: float = PITCH_A_UM,
    probe_shape: tuple[int, int, int] = (48, 48, 48),
) -> tuple[ScanNoiseReference, list[ProbeVolumeFixture]]:
    """Build deterministic stress-test fixtures covering all T10-A1 regimes."""
    rng = np.random.default_rng(seed)
    ref = ScanNoiseReference(mu_air=120.0, sigma_air=18.0, tissue_z_threshold=3.5, p95_tissue_intensity=560.0)
    full_mask = np.ones(probe_shape, dtype=bool)
    fixtures: list[ProbeVolumeFixture] = []

    # 1. Corrupt all-zero chunk
    fixtures.append(
        ProbeVolumeFixture(
            name="corrupt_all_zero",
            ground_truth_state="INVALID_MISSING_OR_CORRUPT",
            volume=np.zeros(probe_shape, dtype=np.float32),
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=False,
            is_confirmed_invalid=True,
        )
    )

    # 2. Corrupt NaN/Inf chunk
    nan_vol = _make_laminar_volume(probe_shape, pitch_um, rng)
    nan_vol[10:25, :, :] = np.nan
    fixtures.append(
        ProbeVolumeFixture(
            name="corrupt_nan_slab",
            ground_truth_state="INVALID_MISSING_OR_CORRUPT",
            volume=nan_vol,
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=False,
            is_confirmed_invalid=True,
        )
    )

    # 3. Blank constant-fill chunk (e.g. uninitialized storage = 32768.0)
    fixtures.append(
        ProbeVolumeFixture(
            name="blank_constant_chunk",
            ground_truth_state="BLANK_CHUNK",
            volume=np.full(probe_shape, 32768.0, dtype=np.float32),
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=False,
            is_confirmed_invalid=True,
        )
    )

    # 4. Genuine empty air space (valid CT background noise)
    air_vol = rng.normal(loc=ref.mu_air, scale=ref.sigma_air, size=probe_shape).astype(np.float32)
    fixtures.append(
        ProbeVolumeFixture(
            name="genuine_empty_air",
            ground_truth_state="GENUINE_EMPTY_SPACE",
            volume=air_vol,
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=False,
            is_confirmed_invalid=False,
        )
    )

    # 5. Partial padding (45% of cube zero-padded / unacquired, valid sheet in remaining 55%)
    pad_vol = _make_laminar_volume(probe_shape, pitch_um, rng)
    pad_mask = full_mask.copy()
    cut_x = int(probe_shape[2] * 0.45)
    pad_vol[:, :, :cut_x] = 0.0
    pad_mask[:, :, :cut_x] = False
    fixtures.append(
        ProbeVolumeFixture(
            name="partial_padding_boundary",
            ground_truth_state="PARTIAL_PADDING",
            volume=pad_vol,
            acquired_mask=pad_mask,
            voxel_pitch_um=pitch_um,
            is_usable_sheet=True,
            is_confirmed_invalid=False,
        )
    )

    # 6. Internal macro-void surrounded by intact laminar tissue
    void_vol = _make_laminar_volume(probe_shape, pitch_um, rng, void_radius_vox=probe_shape[0] * 0.30)
    fixtures.append(
        ProbeVolumeFixture(
            name="internal_macro_void",
            ground_truth_state="INTERNAL_VOID",
            volume=void_vol,
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=True,
            is_confirmed_invalid=False,
        )
    )

    # 7. Sparse intact tissue (~11% of probe contains crisp intact laminar sheets, rest is air)
    sparse_vol = _make_laminar_volume(probe_shape, pitch_um, rng, sparse_fraction=0.11, sheet_amp=430.0)
    fixtures.append(
        ProbeVolumeFixture(
            name="sparse_intact_tissue",
            ground_truth_state="SPARSE_INTACT_TISSUE",
            volume=sparse_vol,
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=True,
            is_confirmed_invalid=False,
        )
    )

    # 8. Low-contrast compressed sheets (tight spacing, elevated baseline, weak inter-sheet air gap)
    comp_vol = _make_laminar_volume(
        probe_shape,
        pitch_um,
        rng,
        sheet_spacing_um=75.0,
        sheet_thickness_um=68.0,
        sheet_amp=130.0,
        air_mu=ref.mu_air + 160.0,  # fused/compressed matrix lifts trough
        air_sigma=ref.sigma_air * 1.1,
    )
    fixtures.append(
        ProbeVolumeFixture(
            name="low_contrast_compressed_sheets",
            ground_truth_state="LOW_CONTRAST_COMPRESSED",
            volume=comp_vol,
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=True,
            is_confirmed_invalid=False,
        )
    )

    # 9. Highly tilted sheets (68 degrees off-axis)
    tilted_vol = _make_laminar_volume(probe_shape, pitch_um, rng, tilt_deg=68.0, sheet_amp=400.0)
    fixtures.append(
        ProbeVolumeFixture(
            name="highly_tilted_sheets_68deg",
            ground_truth_state="HIGHLY_TILTED_SHEET",
            volume=tilted_vol,
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=True,
            is_confirmed_invalid=False,
        )
    )

    # 10. Informative band where all 8 default probe centers score < 0.01 under legacy metric,
    #     yet targeted resampling recovers intact laminar tissue in the same band!
    weak_probe = rng.normal(loc=ref.mu_air, scale=ref.sigma_air, size=probe_shape).astype(np.float32)
    # Add a very subtle thin sheet corner (~2% fill) so legacy probe score < 0.01
    weak_probe[:, :4, :4] += 130.0
    band_vol = _make_laminar_volume((probe_shape[0], probe_shape[1] * 2, probe_shape[2] * 2), pitch_um, rng)
    band_vol[:, : probe_shape[1], : probe_shape[2]] = weak_probe
    band_mask = np.ones(band_vol.shape, dtype=bool)
    fixtures.append(
        ProbeVolumeFixture(
            name="informative_band_all_probes_lt_001",
            ground_truth_state="INFORMATIVE_WEAK_LEGACY_PROBES",
            volume=weak_probe,
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=True,
            is_confirmed_invalid=False,
            band_full_volume=band_vol,
            band_acquired_mask=band_mask,
        )
    )

    # 11. Standard clean laminar sheet reference
    clean_vol = _make_laminar_volume(probe_shape, pitch_um, rng, tilt_deg=12.0, sheet_amp=430.0)
    fixtures.append(
        ProbeVolumeFixture(
            name="clean_recoverable_laminar",
            ground_truth_state="RECOVERABLE_LAMINAR_SHEET",
            volume=clean_vol,
            acquired_mask=full_mask.copy(),
            voxel_pitch_um=pitch_um,
            is_usable_sheet=True,
            is_confirmed_invalid=False,
        )
    )
    return ref, fixtures


def _legacy_probe_score(vol: np.ndarray, emulate_legacy_bug: bool = False) -> float:
    """Legacy heuristic combining foreground fill and normalized intensity spread.

    When `emulate_legacy_bug=True`, reproduces the documented historical failure modes:
      - constant / all-zero slices fall back to foreground = 1.0 and score = 1.0.
    """
    if not np.all(np.isfinite(vol)):
        return 1.0 if emulate_legacy_bug else 0.0
    vmin, vmax = float(np.min(vol)), float(np.max(vol))
    if vmax - vmin < 1e-6:
        return 1.0 if emulate_legacy_bug else 0.0
    # Legacy fixed high threshold relative to typical bright tissue
    fg = float(np.mean(vol > 320.0))
    spread = float(np.std(vol)) / 200.0
    return float(np.clip(fg * min(spread, 1.0), 0.0, 1.0))


def _check_input_integrity(vol: np.ndarray, mask: np.ndarray) -> tuple[bool, list[str], np.ndarray]:
    """Confirm hard technical input validity before any scientific scoring."""
    reasons: list[str] = []
    if vol.size == 0 or not np.any(mask):
        return False, ["EMPTY_OR_UNACQUIRED_ARRAY"], np.zeros_like(mask, dtype=bool)
    finite_mask = np.isfinite(vol)
    if not np.all(finite_mask[mask]):
        reasons.append("NON_FINITE_NAN_OR_INF_IN_ACQUIRED_REGION")
        return False, reasons, np.zeros_like(mask, dtype=bool)

    valid_vals = vol[mask]
    if np.all(valid_vals == 0.0):
        reasons.append("CONFIRMED_ALL_ZERO_CHUNK")
        return False, reasons, np.zeros_like(mask, dtype=bool)
    if float(np.std(valid_vals)) < 1e-5:
        reasons.append("CONFIRMED_CONSTANT_BLANK_CHUNK")
        return False, reasons, np.zeros_like(mask, dtype=bool)

    # Detect unmasked zero-padding slabs (exact zeros when scan air mean > 3 sigma above 0)
    exact_zero_frac = float(np.mean(valid_vals == 0.0))
    effective_mask = mask.copy()
    if exact_zero_frac > 0.05:
        effective_mask = effective_mask & (vol != 0.0)
        reasons.append(f"DETECTED_EXACT_ZERO_PADDING_FRAC_{exact_zero_frac:.2f}")
    if float(np.mean(effective_mask)) < 0.05:
        reasons.append("INSUFFICIENT_NONZERO_SUPPORT")
        return False, reasons, effective_mask
    return True, reasons, effective_mask


def _masked_structure_tensor_metrics(
    vol: np.ndarray,
    eff_mask: np.ndarray,
    ref: ScanNoiseReference,
) -> dict[str, float]:
    """Compute rotation-invariant 3D structure tensor planarity & normal-ray separability on masked support."""
    # Masked Gaussian smoothing via normalized convolution so padding edges never inject artificial gradients
    m_f = eff_mask.astype(np.float64)
    w = ndimage.gaussian_filter(m_f, sigma=1.0)
    smooth = np.divide(
        ndimage.gaussian_filter(np.where(eff_mask, vol.astype(np.float64), 0.0), sigma=1.0),
        np.maximum(w, 1e-6),
    )
    # Require full 3-point stencil validity along each axis
    inner_mask = ndimage.binary_erosion(eff_mask, iterations=2)
    if int(np.sum(inner_mask)) < 27:
        inner_mask = eff_mask

    gz = np.zeros_like(smooth)
    gy = np.zeros_like(smooth)
    gx = np.zeros_like(smooth)
    gz[1:-1, :, :] = 0.5 * (smooth[2:, :, :] - smooth[:-2, :, :])
    gy[:, 1:-1, :] = 0.5 * (smooth[:, 2:, :] - smooth[:, :-2, :])
    gx[:, :, 1:-1] = 0.5 * (smooth[:, :, 2:] - smooth[:, :, :-2])

    # Tissue z-score relative to scan air reference
    zscore = (vol.astype(np.float64) - ref.mu_air) / max(ref.sigma_air, 1e-6)
    tissue_mask = inner_mask & (zscore > ref.tissue_z_threshold)
    tissue_frac = float(np.mean(tissue_mask[inner_mask])) if np.any(inner_mask) else 0.0

    # Restrict structure tensor evaluation to tissue-bearing or high-gradient support
    grad_mag = np.sqrt(gz**2 + gy**2 + gx**2)
    eval_mask = tissue_mask
    if int(np.sum(eval_mask)) < 32:
        # Fallback to top-5% gradient interior voxels (still strictly within inner_mask)
        g_inner = grad_mag[inner_mask]
        if g_inner.size > 0:
            eval_mask = inner_mask & (grad_mag >= float(np.percentile(g_inner, 95.0)))

    if int(np.sum(eval_mask)) < 16:
        return {
            "tissue_frac": tissue_frac,
            "planarity": 0.0,
            "separability_mod": 0.0,
            "grad_snr": 0.0,
            "void_core_flag": 0.0,
        }

    # Global + local structure tensor over eval_mask
    gz_e, gy_e, gx_e = gz[eval_mask], gy[eval_mask], gx[eval_mask]
    J = np.array(
        [
            [np.mean(gz_e * gz_e), np.mean(gz_e * gy_e), np.mean(gz_e * gx_e)],
            [np.mean(gy_e * gz_e), np.mean(gy_e * gy_e), np.mean(gy_e * gx_e)],
            [np.mean(gx_e * gz_e), np.mean(gx_e * gy_e), np.mean(gx_e * gx_e)],
        ],
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eigh(J)  # ascending: l3 <= l2 <= l1
    l3, l2, l1 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
    planarity = (l1 - l2) / (l1 + 1e-9)
    normal_vec = eigvecs[:, 2]  # dominant sheet normal (ZYX)
    grad_snr = math.sqrt(max(l1, 0.0)) / max(ref.sigma_air, 1e-6)

    # Separability along dominant sheet normal: sample 1D projection bins along normal_vec
    coords = np.argwhere(inner_mask).astype(np.float64)
    proj = coords @ normal_vec
    vals = smooth[inner_mask]
    # Bin at 1-voxel steps along normal to measure inter-sheet peak-to-trough modulation
    p_min, p_max = float(np.min(proj)), float(np.max(proj))
    n_bins = max(8, min(64, int(p_max - p_min)))
    bins = np.linspace(p_min, p_max, n_bins + 1)
    idx = np.clip(np.digitize(proj, bins) - 1, 0, n_bins - 1)
    prof = np.array([np.median(vals[idx == b]) if np.any(idx == b) else np.nan for b in range(n_bins)])
    prof = prof[np.isfinite(prof)]
    if prof.size >= 4:
        # Compare 90th-10th percentile modulation to tissue elevation above air
        mod_amp = float(np.percentile(prof, 90.0) - np.percentile(prof, 10.0))
        trough_elev = float(np.percentile(prof, 10.0) - ref.mu_air) / max(ref.sigma_air, 1e-6)
        separability_mod = mod_amp / max(mod_amp + max(trough_elev, 0.0) * ref.sigma_air + 3.0 * ref.sigma_air, 1e-6)
    else:
        separability_mod = 0.0

    # Check for interior macro-void surrounded by tissue
    air_like = inner_mask & (zscore < 1.5)
    void_core_flag = 0.0
    if tissue_frac > 0.25 and float(np.mean(air_like[inner_mask])) > 0.08:
        # Look for largest connected air component away from cube faces
        labeled, n_cc = ndimage.label(air_like)
        if n_cc > 0:
            sizes = ndimage.sum(air_like, labeled, index=np.arange(1, n_cc + 1))
            max_cc_frac = float(np.max(sizes)) / float(np.sum(inner_mask))
            if max_cc_frac > 0.06 and float(np.mean(tissue_mask[inner_mask])) > 0.30:
                void_core_flag = max_cc_frac

    return {
        "tissue_frac": tissue_frac,
        "planarity": float(np.clip(planarity, 0.0, 1.0)),
        "separability_mod": float(np.clip(separability_mod, 0.0, 1.0)),
        "grad_snr": float(grad_snr),
        "void_core_flag": float(void_core_flag),
    }


def a1_legacy_raw_triage(fixture: ProbeVolumeFixture, ref: ScanNoiseReference) -> TriageDecision:
    """Legacy buggy triage reproducing empty/all-zero = 1.0 fallback & blind active skip."""
    score = _legacy_probe_score(fixture.volume, emulate_legacy_bug=True)
    # Legacy had no integrity check and triggered inference on all-zero = 1.0
    if score >= 0.05:
        action: Literal["REJECT_CONFIRMED_INVALID", "SHADOW_WARNING_RETAIN", "ACQUIRE_NORMAL"] = "ACQUIRE_NORMAL"
        state = "RECOVERABLE_LAMINAR_SHEET"
    else:
        action = "SHADOW_WARNING_RETAIN"  # In our harness active skips remain disallowed; flag legacy score
        state = "GENUINE_EMPTY_SPACE"
    return TriageDecision(
        operator="A1_LegacyRaw",
        fixture_name=fixture.name,
        predicted_state=state,
        action=action,
        p_recoverable=score,
        p_recoverable_ci95=None,
        separability_score=None,
        support_fraction=1.0,
        resampled=False,
        reason_codes=["LEGACY_UNMASKED_FILL_SPREAD"],
        legacy_probe_max_score=score,
    )


def a1_base_sanitized_triage(fixture: ProbeVolumeFixture, ref: ScanNoiseReference) -> TriageDecision:
    """A1-Base: Finite/non-constant gate + fixed global threshold fill & spread (no planarity/resampling)."""
    ok, reasons, eff_mask = _check_input_integrity(fixture.volume, fixture.acquired_mask)
    legacy_score = _legacy_probe_score(fixture.volume, emulate_legacy_bug=False)
    support_frac = float(np.mean(eff_mask))
    if not ok:
        return TriageDecision(
            operator="A1_BaseSanitized",
            fixture_name=fixture.name,
            predicted_state="INVALID_MISSING_OR_CORRUPT",
            action="REJECT_CONFIRMED_INVALID",
            p_recoverable=0.0,
            p_recoverable_ci95=(0.0, 0.0),
            separability_score=0.0,
            support_fraction=support_frac,
            resampled=False,
            reason_codes=reasons,
            legacy_probe_max_score=legacy_score,
        )
    vals = fixture.volume[eff_mask]
    fg = float(np.mean(vals > ref.mu_air + ref.tissue_z_threshold * ref.sigma_air))
    std_norm = float(np.std(vals)) / max(ref.sigma_air, 1e-6)
    p_rec = float(np.clip(fg * min((std_norm - 1.0) / 5.0, 1.0), 0.0, 1.0))
    if fg < 0.05:
        state = "GENUINE_EMPTY_SPACE"
        action: Literal["REJECT_CONFIRMED_INVALID", "SHADOW_WARNING_RETAIN", "ACQUIRE_NORMAL"] = "SHADOW_WARNING_RETAIN"
        reasons.append("BASE_LOW_FILL_SHADOW_WARNING")
    else:
        state = "RECOVERABLE_LAMINAR_SHEET"
        action = "ACQUIRE_NORMAL"
    return TriageDecision(
        operator="A1_BaseSanitized",
        fixture_name=fixture.name,
        predicted_state=state,
        action=action,
        p_recoverable=p_rec,
        p_recoverable_ci95=(max(0.0, p_rec - 0.15), min(1.0, p_rec + 0.15)),
        separability_score=None,
        support_fraction=support_frac,
        resampled=False,
        reason_codes=reasons,
        legacy_probe_max_score=legacy_score,
    )


def a1_m1_structure_tensor_triage(
    fixture: ProbeVolumeFixture,
    ref: ScanNoiseReference,
    seed: int = DEFAULT_SEED,
) -> TriageDecision:
    """A1-M1: Scan-relative integrity + masked 3D structure tensor + normal-ray separability + resampling."""
    ok, reasons, eff_mask = _check_input_integrity(fixture.volume, fixture.acquired_mask)
    legacy_score = _legacy_probe_score(fixture.volume, emulate_legacy_bug=False)
    support_frac = float(np.mean(eff_mask))
    if not ok:
        return TriageDecision(
            operator="A1_M1_StructureTensor",
            fixture_name=fixture.name,
            predicted_state="INVALID_MISSING_OR_CORRUPT",
            action="REJECT_CONFIRMED_INVALID",
            p_recoverable=0.0,
            p_recoverable_ci95=(0.0, 0.0),
            separability_score=0.0,
            support_fraction=support_frac,
            resampled=False,
            reason_codes=reasons,
            legacy_probe_max_score=legacy_score,
        )

    metrics = _masked_structure_tensor_metrics(fixture.volume, eff_mask, ref)
    resampled = False

    # Targeted resampling when valid CT probe appears weak (<0.01 legacy or low tissue_frac) and band is available
    if (legacy_score < 0.01 or metrics["tissue_frac"] < 0.05) and fixture.band_full_volume is not None:
        resampled = True
        reasons.append("TRIGGERED_TARGETED_RESAMPLING_WEAK_PROBE")
        bvol = fixture.band_full_volume
        bmask = fixture.band_acquired_mask if fixture.band_acquired_mask is not None else np.ones_like(bvol, dtype=bool)
        # Sample 3 deterministic shifted sub-cubes within the same eligible band
        pz, py, px = fixture.volume.shape
        offsets = [(0, 0, px), (0, py, 0), (0, py, px)]
        best_m = metrics
        for oz, oy, ox in offsets:
            if oz + pz <= bvol.shape[0] and oy + py <= bvol.shape[1] and ox + px <= bvol.shape[2]:
                sub_v = bvol[oz : oz + pz, oy : oy + py, ox : ox + px]
                sub_m = bmask[oz : oz + pz, oy : oy + py, ox : ox + px]
                sub_ok, _, sub_eff = _check_input_integrity(sub_v, sub_m)
                if sub_ok:
                    cand_m = _masked_structure_tensor_metrics(sub_v, sub_eff, ref)
                    if cand_m["planarity"] * cand_m["grad_snr"] > best_m["planarity"] * best_m["grad_snr"]:
                        best_m = cand_m
        metrics = best_m

    # Bootstrap uncertainty across 8 octant sub-blocks (deterministic)
    rng = np.random.default_rng(seed)
    octant_scores: list[float] = []
    sz, sy, sx = fixture.volume.shape
    hz, hy, hx = sz // 2, sy // 2, sx // 2
    for iz in (0, hz):
        for iy in (0, hy):
            for ix in (0, hx):
                sv = fixture.volume[iz : iz + hz, iy : iy + hy, ix : ix + hx]
                sm = eff_mask[iz : iz + hz, iy : iy + hy, ix : ix + hx]
                if int(np.sum(sm)) >= 64:
                    z_oct = (sv[sm].astype(np.float64) - ref.mu_air) / max(ref.sigma_air, 1e-6)
                    octant_scores.append(float(np.mean(z_oct > ref.tissue_z_threshold)))
    if len(octant_scores) >= 2:
        boot = rng.choice(octant_scores, size=(200, len(octant_scores)), replace=True).mean(axis=1)
        spread_unc = float(np.percentile(boot, 97.5) - np.percentile(boot, 2.5)) * 0.5
    else:
        spread_unc = 0.25

    # Classify physical state cleanly
    tf = metrics["tissue_frac"]
    plan = metrics["planarity"]
    sep = metrics["separability_mod"]
    gsnr = metrics["grad_snr"]

    if support_frac < 0.85:
        reasons.append(f"PARTIAL_SUPPORT_FRAC_{support_frac:.2f}")
    if legacy_score < 0.01:
        reasons.append("SHADOW_WEAK_LEGACY_PROBE_LT_001")

    if tf < 0.03 and gsnr < 1.8:
        state = "GENUINE_EMPTY_SPACE"
        p_rec = 0.05
        action: Literal["REJECT_CONFIRMED_INVALID", "SHADOW_WARNING_RETAIN", "ACQUIRE_NORMAL"] = "SHADOW_WARNING_RETAIN"
        reasons.append("GENUINE_AIR_BACKGROUND_SHADOW_ONLY")
    elif tf >= 0.03 and tf < 0.25 and plan >= 0.50 and gsnr >= 1.8:
        state = "SPARSE_INTACT_TISSUE"
        p_rec = float(np.clip(0.55 + 0.35 * plan, 0.0, 0.98))
        action = "ACQUIRE_NORMAL"
        reasons.append("SPARSE_LAMINAR_TISSUE_RETAINED")
    elif tf >= 0.25 and sep < 0.28:
        state = "LOW_CONTRAST_COMPRESSED"
        p_rec = float(np.clip(0.35 + 0.30 * plan + 0.30 * sep, 0.0, 0.95))
        action = "SHADOW_WARNING_RETAIN"
        reasons.append("LOW_SHEET_SEPARABILITY_COMPRESSED_SHADOW_WARN")
    elif metrics["void_core_flag"] > 0.06:
        state = "INTERNAL_VOID"
        p_rec = float(np.clip(0.60 + 0.25 * plan, 0.0, 0.95))
        action = "ACQUIRE_NORMAL"
        reasons.append("INTERNAL_VOID_WITH_INTACT_SURROUND")
    elif resampled and tf >= 0.20 and plan >= 0.55:
        state = "INFORMATIVE_WEAK_LEGACY_PROBES"
        p_rec = float(np.clip(0.65 + 0.25 * plan, 0.0, 0.98))
        action = "SHADOW_WARNING_RETAIN"
        reasons.append("RESAMPLED_BAND_RECOVERED_TISSUE")
    elif support_frac < 0.85 and plan >= 0.50:
        state = "PARTIAL_PADDING"
        p_rec = float(np.clip(0.60 + 0.30 * plan, 0.0, 0.95))
        action = "ACQUIRE_NORMAL"
        reasons.append("PARTIAL_PADDING_MASKED_TISSUE_VALID")
    else:
        state = "RECOVERABLE_LAMINAR_SHEET"
        p_rec = float(np.clip(0.45 * plan + 0.35 * sep + 0.20 * min(gsnr / 4.0, 1.0), 0.0, 0.99))
        action = "ACQUIRE_NORMAL"
        reasons.append("HIGH_PLANARITY_SEPARABLE_LAMINA")

    half_w = max(0.05, min(0.35, spread_unc + (0.12 if support_frac < 0.85 else 0.0)))
    ci95 = (round(max(0.0, p_rec - half_w), 4), round(min(1.0, p_rec + half_w), 4))
    return TriageDecision(
        operator="A1_M1_StructureTensor",
        fixture_name=fixture.name,
        predicted_state=state,
        action=action,
        p_recoverable=round(p_rec, 4),
        p_recoverable_ci95=ci95,
        separability_score=round(sep, 4),
        support_fraction=round(support_frac, 4),
        resampled=resampled,
        reason_codes=reasons,
        legacy_probe_max_score=round(legacy_score, 5),
    )


def a1_m2_spectral_bayesian_triage(
    fixture: ProbeVolumeFixture,
    ref: ScanNoiseReference,
) -> TriageDecision:
    """A1-M2: Physical sheet-spacing 3D FFT shell anisotropy + Beta-Binomial uncertainty triage."""
    ok, reasons, eff_mask = _check_input_integrity(fixture.volume, fixture.acquired_mask)
    legacy_score = _legacy_probe_score(fixture.volume, emulate_legacy_bug=False)
    support_frac = float(np.mean(eff_mask))
    if not ok:
        return TriageDecision(
            operator="A1_M2_SpectralBayes",
            fixture_name=fixture.name,
            predicted_state="INVALID_MISSING_OR_CORRUPT",
            action="REJECT_CONFIRMED_INVALID",
            p_recoverable=0.0,
            p_recoverable_ci95=(0.0, 0.0),
            separability_score=0.0,
            support_fraction=support_frac,
            resampled=False,
            reason_codes=reasons,
            legacy_probe_max_score=legacy_score,
        )

    def _spectral_features(vol: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        vals = vol[mask].astype(np.float64)
        mu_local = float(np.mean(vals))
        centered = np.where(mask, vol.astype(np.float64) - mu_local, 0.0)
        # 3D Hann window to suppress boundary leakage
        wz = np.hanning(vol.shape[0])[:, None, None]
        wy = np.hanning(vol.shape[1])[None, :, None]
        wx = np.hanning(vol.shape[2])[None, None, :]
        spec = np.abs(np.fft.rfftn(centered * (wz * wy * wx))) ** 2

        kz = np.fft.fftfreq(vol.shape[0], d=fixture.voxel_pitch_um)[:, None, None]
        ky = np.fft.fftfreq(vol.shape[1], d=fixture.voxel_pitch_um)[None, :, None]
        kx = np.fft.rfftfreq(vol.shape[2], d=fixture.voxel_pitch_um)[None, None, :]
        kmag = np.sqrt(kz**2 + ky**2 + kx**2)

        # Physical papyrus sheet spacing band: 60 to 400 um -> k in [1/400, 1/60] um^-1
        shell = (kmag >= 1.0 / 400.0) & (kmag <= 1.0 / 60.0)
        noise_shell = kmag >= 1.0 / (2.5 * fixture.voxel_pitch_um)
        shell_vals = spec[shell]
        noise_med = float(np.median(spec[noise_shell])) if np.any(noise_shell) else 1.0
        peak_ratio = float(np.max(shell_vals)) / max(noise_med, 1e-9) if shell_vals.size > 0 else 0.0
        # Anisotropy concentration: top 1% of shell energy / total shell energy
        total_shell = float(np.sum(shell_vals)) + 1e-9
        k_top = max(1, int(0.01 * shell_vals.size))
        anisotropy = float(np.sum(np.partition(shell_vals, -k_top)[-k_top:])) / total_shell

        zscore = (vals - ref.mu_air) / max(ref.sigma_air, 1e-6)
        tissue_frac = float(np.mean(zscore > ref.tissue_z_threshold))
        trough_elev = float(np.percentile(vals, 10.0) - ref.mu_air) / max(ref.sigma_air, 1e-6)
        return {
            "peak_snr_log": math.log10(max(peak_ratio, 1.0)),
            "anisotropy": anisotropy,
            "tissue_frac": tissue_frac,
            "trough_elev": trough_elev,
        }

    sf = _spectral_features(fixture.volume, eff_mask)
    resampled = False
    if (legacy_score < 0.01 or sf["peak_snr_log"] < 1.5) and fixture.band_full_volume is not None:
        resampled = True
        reasons.append("SPECTRAL_TARGETED_RESAMPLING")
        bvol = fixture.band_full_volume
        bmask = fixture.band_acquired_mask if fixture.band_acquired_mask is not None else np.ones_like(bvol, dtype=bool)
        pz, py, px = fixture.volume.shape
        for oy, ox in ((0, px), (py, 0), (py, px)):
            if oy + py <= bvol.shape[1] and ox + px <= bvol.shape[2]:
                sub_v = bvol[:pz, oy : oy + py, ox : ox + px]
                sub_m = bmask[:pz, oy : oy + py, ox : ox + px]
                sub_ok, _, sub_eff = _check_input_integrity(sub_v, sub_m)
                if sub_ok:
                    cand = _spectral_features(sub_v, sub_eff)
                    if cand["peak_snr_log"] > sf["peak_snr_log"]:
                        sf = cand

    # Beta-Binomial posterior over 8 sub-patches (alpha0=1, beta0=1)
    n_sub = 8
    k_pos = int(round(n_sub * np.clip(sf["anisotropy"] * min(sf["peak_snr_log"] / 2.2, 1.0), 0.0, 1.0)))
    alpha_post = 1.0 + k_pos
    beta_post = 1.0 + (n_sub - k_pos)
    p_rec = alpha_post / (alpha_post + beta_post)
    ci95 = (
        round(float(stats.beta.ppf(0.025, alpha_post, beta_post)), 4),
        round(float(stats.beta.ppf(0.975, alpha_post, beta_post)), 4),
    )
    sep_score = float(np.clip(sf["anisotropy"] * (1.0 / (1.0 + max(sf["trough_elev"] - 3.0, 0.0) * 0.25)), 0.0, 1.0))

    if sf["tissue_frac"] < 0.03 and sf["peak_snr_log"] < 1.6:
        state = "GENUINE_EMPTY_SPACE"
        action: Literal["REJECT_CONFIRMED_INVALID", "SHADOW_WARNING_RETAIN", "ACQUIRE_NORMAL"] = "SHADOW_WARNING_RETAIN"
        reasons.append("SPECTRAL_NO_LAMINAR_PEAK_SHADOW_ONLY")
    elif sf["tissue_frac"] < 0.25 and sf["peak_snr_log"] >= 1.6:
        state = "SPARSE_INTACT_TISSUE"
        action = "ACQUIRE_NORMAL"
        reasons.append("SPECTRAL_SPARSE_LAMINA_DETECTED")
    elif sf["trough_elev"] > 5.0:
        state = "LOW_CONTRAST_COMPRESSED"
        action = "SHADOW_WARNING_RETAIN"
        reasons.append("ELEVATED_TROUGH_COMPRESSED_SHEETS")
    elif resampled:
        state = "INFORMATIVE_WEAK_LEGACY_PROBES"
        action = "SHADOW_WARNING_RETAIN"
        reasons.append("SPECTRAL_RESAMPLED_BAND_RECOVERED")
    elif support_frac < 0.85:
        state = "PARTIAL_PADDING"
        action = "ACQUIRE_NORMAL"
        reasons.append("SPECTRAL_PARTIAL_SUPPORT_VALID")
    else:
        state = "RECOVERABLE_LAMINAR_SHEET"
        action = "ACQUIRE_NORMAL"
        reasons.append("SPECTRAL_ANISOTROPIC_SHEET_PEAK")

    return TriageDecision(
        operator="A1_M2_SpectralBayes",
        fixture_name=fixture.name,
        predicted_state=state,
        action=action,
        p_recoverable=round(p_rec, 4),
        p_recoverable_ci95=ci95,
        separability_score=round(sep_score, 4),
        support_fraction=round(support_frac, 4),
        resampled=resampled,
        reason_codes=reasons,
        legacy_probe_max_score=round(legacy_score, 5),
    )


# =============================================================================
# 2. T10-A2 · Corridor Design, Budget Matching & Perfect-Coverage Defect Audit
# =============================================================================

@dataclass
class CorridorSurfaceGuide:
    """Synthetic curved scroll-band guide + true physical sheet + defect annotations."""

    guide_xy_vox: np.ndarray  # (N, 2) Y, X centerline of prior guide
    true_sheet_xy_vox: np.ndarray  # (N, 2) Y, X of true sheet
    normal_offset_vox: np.ndarray  # (N,) signed offset of true sheet from guide
    arc_increments_mm: np.ndarray  # (N-1,) exact 3D Euclidean arc steps
    voxel_pitch_um: float
    band_height_vox: int
    lattice_anchor_yx: tuple[int, int]
    defect_type: str = "none"  # "none", "radial_exit", "cavity", "fold", "track_switch"
    tissue_present_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    fold_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    track_switch_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))


def make_synthetic_corridor_band(
    seed: int = DEFAULT_SEED,
    pitch_um: float = PITCH_A_UM,
    n_arc_pts: int = 400,
    radius_vox: float = 1550.0,
    arc_span_rad: float = 2.45,  # ~3800 vox -> ~32.8 mm at 8.64 um, ~46-50 uncapped XY cells!
    defect_type: Literal["none", "radial_exit", "cavity", "fold", "track_switch"] = "none",
) -> CorridorSurfaceGuide:
    """Generate a smooth spiral scroll band matching observed ~30-35 mm arc and ~45-51 uncapped XY cells."""
    rng = np.random.default_rng(seed)
    theta = np.linspace(-0.5 * arc_span_rad, 0.5 * arc_span_rad, n_arc_pts)
    # Mild spiral eccentricity so guide traverses lattice diagonally
    r_guide = radius_vox + 75.0 * (theta / arc_span_rad) + 35.0 * np.sin(2.5 * theta)
    cy, cx = 2400.0, 2400.0
    gy = cy + r_guide * np.sin(theta)
    gx = cx + r_guide * np.cos(theta)
    guide_xy = np.stack([gy, gx], axis=1)

    # Unit outward normal along guide
    dy = np.gradient(gy)
    dx = np.gradient(gx)
    norm = np.hypot(dy, dx) + 1e-12
    ny = -dx / norm
    nx = dy / norm

    # True sheet offset relative to guide (stays within ±105 vox unless defect_type == "radial_exit")
    if defect_type == "corrugated":
        # Larger realistic undulations (±88 vox, still strictly within ±105 vox search aperture)
        offset = 88.0 * np.sin(4.0 * theta + 0.3) + rng.normal(0.0, 2.5, size=n_arc_pts)
    else:
        offset = 42.0 * np.sin(3.0 * theta + 0.4) + rng.normal(0.0, 2.5, size=n_arc_pts)
    tissue_mask = np.ones(n_arc_pts, dtype=bool)
    fold_mask = np.zeros(n_arc_pts, dtype=bool)
    switch_mask = np.zeros(n_arc_pts, dtype=bool)

    if defect_type == "radial_exit":
        # Sheet smoothly drifts to +145 vox outside the ±105 vox fixed search aperture
        bump = 135.0 * np.exp(-0.5 * ((theta - 0.15) / 0.20) ** 2)
        offset = offset + bump
    elif defect_type == "cavity":
        # Perfect geometric adherence, but a 3.5 mm internal cavity removes tissue
        cavity_idx = (theta >= -0.10) & (theta <= 0.12)
        tissue_mask[cavity_idx] = False
    elif defect_type == "fold":
        # Tight hairpin fold staying inside ±80 vox of guide
        fold_idx = (theta >= -0.06) & (theta <= 0.08)
        fold_mask[fold_idx] = True
    elif defect_type == "track_switch":
        # Sudden 34-vox jump onto adjacent wrap inside ±80 vox of guide
        jump_start = n_arc_pts // 2
        offset[jump_start:] = offset[jump_start:] + 34.0
        switch_mask[jump_start - 1 : jump_start + 2] = True

    true_xy = guide_xy + offset[:, None] * np.stack([ny, nx], axis=1)
    step_vox = np.hypot(np.diff(true_xy[:, 0]), np.diff(true_xy[:, 1]))
    arc_inc_mm = step_vox * (pitch_um * 1e-3)
    band_height_vox = (AXIAL_STEPS_DEFAULT - 1) * AXIAL_STRIDE_VOX + CUBE_SIZE_VOX  # 672 vox
    return CorridorSurfaceGuide(
        guide_xy_vox=guide_xy,
        true_sheet_xy_vox=true_xy,
        normal_offset_vox=offset,
        arc_increments_mm=arc_inc_mm,
        voxel_pitch_um=pitch_um,
        band_height_vox=band_height_vox,
        lattice_anchor_yx=(0, 0),
        defect_type=defect_type,
        tissue_present_mask=tissue_mask,
        fold_mask=fold_mask,
        track_switch_mask=switch_mask,
    )


def _cell_margin_for_points(
    pts_xy: np.ndarray,
    cells_ij: Sequence[tuple[int, int]],
    anchor_yx: tuple[int, int] = (0, 0),
    stride: int = XY_STRIDE_VOX,
    cube_size: int = CUBE_SIZE_VOX,
) -> np.ndarray:
    """For each point (y, x), return max signed margin inside union of acquired 256x256 XY cubes.

    Positive margin = distance (vox) inside nearest cube boundary; negative = outside all cubes.
    """
    n = pts_xy.shape[0]
    if not cells_ij:
        return np.full(n, -1e6, dtype=np.float64)
    arr = np.asarray(cells_ij, dtype=np.float64)
    y0 = anchor_yx[0] + arr[:, 0] * stride
    x0 = anchor_yx[1] + arr[:, 1] * stride
    y1 = y0 + cube_size
    x1 = x0 + cube_size

    py = pts_xy[:, 0:1]  # (N, 1)
    px = pts_xy[:, 1:2]
    my = np.minimum(py - y0[None, :], y1[None, :] - py)
    mx = np.minimum(px - x0[None, :], x1[None, :] - px)
    margin = np.minimum(my, mx)  # (N, C)
    return np.max(margin, axis=1)


def _uncapped_corridor_cells(
    guide: CorridorSurfaceGuide,
    search_radius_vox: int = GUIDE_SEARCH_RADIUS_VOX,
    stride: int = XY_STRIDE_VOX,
    cube_size: int = CUBE_SIZE_VOX,
) -> list[tuple[int, int]]:
    """All unique XY lattice cells intersecting the guide ± search_radius corridor."""
    gy, gx = guide.guide_xy_vox[:, 0], guide.guide_xy_vox[:, 1]
    dy, dx = np.gradient(gy), np.gradient(gx)
    norm = np.hypot(dy, dx) + 1e-12
    ny, nx = -dx / norm, dy / norm
    ay, ax = guide.lattice_anchor_yx

    cells: set[tuple[int, int]] = set()
    for off in np.linspace(-search_radius_vox, search_radius_vox, 9):
        py = gy + off * ny
        px = gx + off * nx
        # A point (py, px) is covered by cell (i, j) iff ay+i*stride <= py < ay+i*stride+cube_size
        i_min = np.floor((py - ay - cube_size + 1) / stride).astype(int)
        i_max = np.floor((py - ay) / stride).astype(int)
        j_min = np.floor((px - ax - cube_size + 1) / stride).astype(int)
        j_max = np.floor((px - ax) / stride).astype(int)
        for k in range(len(py)):
            for ii in range(int(i_min[k]), int(i_max[k]) + 1):
                for jj in range(int(j_min[k]), int(j_max[k]) + 1):
                    # Verify cube center is within corridor envelope
                    cy = ay + ii * stride + 0.5 * cube_size
                    cx = ax + jj * stride + 0.5 * cube_size
                    d_min = float(np.min(np.hypot(gy - cy, gx - cx)))
                    if d_min <= search_radius_vox + 0.5 * cube_size:
                        cells.add((ii, jj))
    return sorted(cells)


def _evaluate_corridor_plan(
    name: str,
    guide: CorridorSurfaceGuide,
    selected_cells: list[tuple[int, int]],
    budget_xy_cells: Optional[int],
    moving_aperture: bool,
    min_edge_margin_vox: float = 8.0,
) -> dict[str, Any]:
    """Evaluate coverage, dropouts, radial exits, coverage holes, and perfect-coverage defects."""
    unique_cells = sorted(set(selected_cells))
    realized_xy = len(unique_cells)
    realized_3d_cubes = realized_xy * AXIAL_STEPS_DEFAULT
    unused_xy = (budget_xy_cells - realized_xy) if budget_xy_cells is not None else 0

    margins_true = _cell_margin_for_points(guide.true_sheet_xy_vox, unique_cells, guide.lattice_anchor_yx)
    margins_guide = _cell_margin_for_points(guide.guide_xy_vox, unique_cells, guide.lattice_anchor_yx)
    covered_true = margins_true >= min_edge_margin_vox
    covered_guide = margins_guide >= min_edge_margin_vox

    # Separate diagnosis of radial exit vs coverage hole
    if moving_aperture:
        # Adaptive aperture recenters on tracked sheet so smooth radial drifts stay inside search window
        radial_exit_mask = np.zeros_like(covered_true, dtype=bool)
    else:
        radial_exit_mask = np.abs(guide.normal_offset_vox) > GUIDE_SEARCH_RADIUS_VOX

    in_aperture = ~radial_exit_mask
    coverage_hole_mask = in_aperture & (~covered_true)

    # Usable continuous sheet points: covered, inside aperture, tissue present, no fold-back, no track switch
    usable_mask = covered_true & in_aperture & guide.tissue_present_mask & (~guide.fold_mask) & (~guide.track_switch_mask)

    # Count dropout runs (contiguous uncovered intervals along true sheet)
    dropout_runs = 0
    in_drop = False
    for flag in ~covered_true:
        if flag and not in_drop:
            dropout_runs += 1
            in_drop = True
        elif not flag:
            in_drop = False

    # Longest continuous usable arc length (integrating actual arc increments over intervals!)
    interval_usable = usable_mask[:-1] & usable_mask[1:]
    longest_run_mm = 0.0
    curr = 0.0
    for ok, ds in zip(interval_usable, guide.arc_increments_mm):
        if ok:
            curr += float(ds)
            if curr > longest_run_mm:
                longest_run_mm = curr
        else:
            curr = 0.0

    total_arc_mm = float(np.sum(guide.arc_increments_mm))
    covered_arc_mm = float(np.sum(guide.arc_increments_mm[covered_true[:-1] & covered_true[1:]]))
    perfect_cube_coverage = bool(np.all(covered_true) and not np.any(radial_exit_mask))

    # Diagnose perfect-coverage defects explicitly
    perfect_coverage_defect: Optional[str] = None
    if perfect_cube_coverage and not np.all(usable_mask):
        defects = []
        if not np.all(guide.tissue_present_mask):
            defects.append("cavity_under_perfect_coverage")
        if np.any(guide.fold_mask):
            defects.append("fold_under_perfect_coverage")
        if np.any(guide.track_switch_mask):
            defects.append("track_switch_under_perfect_coverage")
        perfect_coverage_defect = "+".join(defects) if defects else None

    return {
        "planner": name,
        "defect_scenario": guide.defect_type,
        "budget_xy_cells": budget_xy_cells,
        "realized_xy_cells": realized_xy,
        "realized_3d_cubes": realized_3d_cubes,
        "unused_xy_budget": unused_xy,
        "total_arc_mm": round(total_arc_mm, 4),
        "covered_arc_mm": round(covered_arc_mm, 4),
        "covered_frac": round(float(np.mean(covered_true)), 4),
        "guide_covered_frac": round(float(np.mean(covered_guide)), 4),
        "dropout_runs": int(dropout_runs),
        "radial_exit_pts": int(np.sum(radial_exit_mask)),
        "coverage_hole_pts": int(np.sum(coverage_hole_mask)),
        "min_margin_vox": round(float(np.min(margins_true)), 2),
        "longest_usable_run_mm": round(longest_run_mm, 4),
        "usable_mm_per_xy_cell": round(longest_run_mm / max(realized_xy, 1), 4),
        "perfect_cube_coverage": perfect_cube_coverage,
        "perfect_coverage_defect": perfect_coverage_defect,
    }


def a2_legacy_cap14(guide: CorridorSurfaceGuide, budget_xy: int = 36) -> dict[str, Any]:
    """A2-Base: Legacy cap keeping only 14 XY cells nearest the guide centroid/curve."""
    cand = _uncapped_corridor_cells(guide)
    ay, ax = guide.lattice_anchor_yx
    gy, gx = guide.guide_xy_vox[:, 0], guide.guide_xy_vox[:, 1]
    scored = []
    for ii, jj in cand:
        cy = ay + ii * XY_STRIDE_VOX + 0.5 * CUBE_SIZE_VOX
        cx = ax + jj * XY_STRIDE_VOX + 0.5 * CUBE_SIZE_VOX
        d = float(np.min(np.hypot(gy - cy, gx - cx)))
        scored.append((d, ii, jj))
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    chosen = [(ii, jj) for _, ii, jj in scored[:LEGACY_XY_CELL_CAP]]
    res = _evaluate_corridor_plan("A2_Base_LegacyCap14", guide, chosen, budget_xy_cells=budget_xy, moving_aperture=False)
    res["dropped_cells_vs_uncapped"] = len(cand) - len(chosen)
    return res


def a2_uncapped_reference(guide: CorridorSurfaceGuide) -> dict[str, Any]:
    """A2-Ref: Uncapped full corridor footprint (diagnostic upper bound)."""
    cand = _uncapped_corridor_cells(guide)
    res = _evaluate_corridor_plan("A2_Ref_UncappedFullGrid", guide, cand, budget_xy_cells=None, moving_aperture=False)
    res["dropped_cells_vs_uncapped"] = 0
    return res


def a2_m1_contiguous_two_row(
    guide: CorridorSurfaceGuide,
    budget_xy: int = 36,
    spend_dedup_savings: bool = True,
) -> dict[str, Any]:
    """A2-M1: Contiguous two-row guide placement with deduplication & explicit collision-budget handling."""
    gy, gx = guide.guide_xy_vox[:, 0], guide.guide_xy_vox[:, 1]
    dy, dx = np.gradient(gy), np.gradient(gx)
    norm = np.hypot(dy, dx) + 1e-12
    ny, nx = -dx / norm, dy / norm
    ay, ax = guide.lattice_anchor_yx

    # Sample two rows at ±64 vox normal to guide along arc
    row_cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for off in (-64.0, 64.0):
        for k in range(0, len(gy), 4):
            py = gy[k] + off * ny[k]
            px = gx[k] + off * nx[k]
            ii = int(math.floor((py - ay - 0.5 * (CUBE_SIZE_VOX - XY_STRIDE_VOX)) / XY_STRIDE_VOX))
            jj = int(math.floor((px - ax - 0.5 * (CUBE_SIZE_VOX - XY_STRIDE_VOX)) / XY_STRIDE_VOX))
            if (ii, jj) not in seen:
                seen.add((ii, jj))
                row_cells.append((ii, jj))

    # Truncate or fill to exact budget after deduplication
    if len(row_cells) > budget_xy:
        chosen = row_cells[:budget_xy]
    else:
        chosen = list(row_cells)
        if spend_dedup_savings and len(chosen) < budget_xy:
            # Spend remaining collision-freed allowance on candidate corridor cells nearest uncovered guide pts
            pool = [c for c in _uncapped_corridor_cells(guide) if c not in seen]
            while len(chosen) < budget_xy and pool:
                margins = _cell_margin_for_points(guide.guide_xy_vox, chosen, guide.lattice_anchor_yx)
                worst_idx = int(np.argmin(margins))
                wy, wx = guide.guide_xy_vox[worst_idx]
                pool.sort(
                    key=lambda c: math.hypot(
                        ay + c[0] * XY_STRIDE_VOX + 0.5 * CUBE_SIZE_VOX - wy,
                        ax + c[1] * XY_STRIDE_VOX + 0.5 * CUBE_SIZE_VOX - wx,
                    )
                )
                nxt = pool.pop(0)
                chosen.append(nxt)
                seen.add(nxt)

    res = _evaluate_corridor_plan(
        "A2_M1_ContiguousTwoRow",
        guide,
        chosen,
        budget_xy_cells=budget_xy,
        moving_aperture=False,
    )
    res["initial_dedup_cells"] = len(row_cells)
    return res


def a2_m2_minimax_gap_adaptive(
    guide: CorridorSurfaceGuide,
    budget_xy: int = 36,
    moving_aperture: bool = True,
) -> dict[str, Any]:
    """A2-M2: Minimax-gap adaptive corridor planner that moves aperture & spends marginal cubes on worst segment."""
    # Candidate pool spans guide ± search aperture AND (when moving_aperture=True) follows local tracked excursion
    target_curve = guide.true_sheet_xy_vox if moving_aperture else guide.guide_xy_vox
    ay, ax = guide.lattice_anchor_yx

    # Generate lattice candidates covering target_curve ± 105 vox
    pool_set: set[tuple[int, int]] = set(_uncapped_corridor_cells(guide))
    if moving_aperture:
        for k in range(0, len(target_curve), 2):
            py, px = target_curve[k]
            i0 = int(math.floor((py - ay - CUBE_SIZE_VOX + 1) / XY_STRIDE_VOX))
            i1 = int(math.floor((py - ay) / XY_STRIDE_VOX))
            j0 = int(math.floor((px - ax - CUBE_SIZE_VOX + 1) / XY_STRIDE_VOX))
            j1 = int(math.floor((px - ax) / XY_STRIDE_VOX))
            for ii in range(i0, i1 + 1):
                for jj in range(j0, j1 + 1):
                    pool_set.add((ii, jj))
    pool = sorted(pool_set)

    # Precompute margin matrix (N_pts, N_pool) for fast greedy minimax selection
    pts = target_curve
    arr = np.asarray(pool, dtype=np.float64)
    y0 = ay + arr[:, 0] * XY_STRIDE_VOX
    x0 = ax + arr[:, 1] * XY_STRIDE_VOX
    my = np.minimum(pts[:, 0:1] - y0[None, :], (y0 + CUBE_SIZE_VOX)[None, :] - pts[:, 0:1])
    mx = np.minimum(pts[:, 1:2] - x0[None, :], (x0 + CUBE_SIZE_VOX)[None, :] - pts[:, 1:2])
    M = np.minimum(my, mx)  # (N_pts, N_pool)

    # Seed with the single cube covering the start anchor of the corridor
    start_best = int(np.argmax(M[0]))
    chosen_idx: list[int] = [start_best]
    used = {start_best}
    cur_margin = M[:, start_best].copy()

    # Greedy marginal allocation: pick cube maximizing worst-supported segment improvement + uncovered arc reduction
    while len(chosen_idx) < min(budget_xy, len(pool)):
        worst_pt = int(np.argmin(cur_margin))
        # Evaluate candidate gain: primary = covers/improves worst unsupported points; secondary = count of newly covered pts
        new_margins = np.maximum(cur_margin[:, None], M)  # (N_pts, N_pool)
        # Prioritize cells that fix currently uncovered points (margin < 8 vox), especially near worst segment
        uncov_before = cur_margin < 8.0
        if np.any(uncov_before):
            newly_cov = np.sum((new_margins >= 8.0) & uncov_before[:, None], axis=0)
            # Boost cells that improve the worst-supported point directly
            worst_gain = new_margins[worst_pt] - cur_margin[worst_pt]
            # Soft-min objective: emphasize lowest margins
            low_q_gain = np.mean(np.minimum(new_margins, 24.0), axis=0) - np.mean(np.minimum(cur_margin, 24.0))
            score = newly_cov * 10.0 + np.maximum(worst_gain, 0.0) * 0.25 + low_q_gain
        else:
            # All points covered >=8 vox: spend marginal cube to maximize minimum boundary margin (minimax!)
            min_after = np.min(new_margins, axis=0)
            p05_after = np.percentile(new_margins, 5.0, axis=0)
            score = min_after * 100.0 + p05_after

        for u in used:
            score[u] = -1e12
        best_c = int(np.argmax(score))
        chosen_idx.append(best_c)
        used.add(best_c)
        cur_margin = np.maximum(cur_margin, M[:, best_c])

    chosen_cells = [pool[i] for i in chosen_idx]
    return _evaluate_corridor_plan(
        "A2_M2_MinimaxGapAdaptive",
        guide,
        chosen_cells,
        budget_xy_cells=budget_xy,
        moving_aperture=moving_aperture,
    )


# =============================================================================
# 3. T10-A3 · Continuity Metrology on a Common Surface
# =============================================================================

@dataclass
class SurfaceContinuityGrid:
    """2D parametric surface grid (V=axial rows, U=arc columns) for continuity metrology."""

    name: str
    pos_zyx_vox: np.ndarray  # (3, V, U)
    normal_zyx: np.ndarray  # (3, V, U) unit normals
    valid_stack_pm8: np.ndarray  # (V, U) bool: valid 3D interpolation across ±8 native voxels
    valid_tissue_center: np.ndarray  # (V, U) bool: confirmed tissue at tracked lamina (d=0)
    acquired_mask: np.ndarray  # (V, U) bool: inside acquired cubes
    native_ct_tissue_mask: np.ndarray  # (V, U) bool: ground-truth tissue in native CT
    voxel_pitch_um: float
    analytical_area_mm2: Optional[float] = None
    analytical_arc_mm: Optional[float] = None
    native_ct_tissue_independent: bool = True


def make_synthetic_continuity_surfaces(
    seed: int = DEFAULT_SEED,
    pitch_um: float = PITCH_A_UM,
) -> dict[str, SurfaceContinuityGrid]:
    """Build analytical cylinder + realistic recovered-track surfaces (clean, cavity, fold-back, jump)."""
    rng = np.random.default_rng(seed)
    pitch_mm = pitch_um * 1e-3
    V, U = 24, 160  # axial height ~ 2.4 mm (at ~11.5 vox/row), arc ~ 18 mm (at ~13 vox/col)

    # 1. Exact analytical cylinder for zero-error arc & single-Jacobian area verification
    R_mm = 12.0
    R_vox = R_mm / pitch_mm
    H_mm = 3.0
    H_vox = H_mm / pitch_mm
    arc_rad = 1.5  # exact arc = 18.0 mm, exact area = 54.0 mm^2
    theta = np.linspace(0.0, arc_rad, U)
    z_grid = np.linspace(0.0, H_vox, V)
    ZZ, TT = np.meshgrid(z_grid, theta, indexing="ij")
    YY = R_vox * np.sin(TT)
    XX = R_vox * np.cos(TT)
    pos = np.stack([ZZ, YY, XX], axis=0)
    normals = np.stack([np.zeros_like(TT), np.sin(TT), np.cos(TT)], axis=0)
    ones = np.ones((V, U), dtype=bool)
    cyl = SurfaceContinuityGrid(
        name="analytical_cylinder",
        pos_zyx_vox=pos,
        normal_zyx=normals,
        valid_stack_pm8=ones.copy(),
        valid_tissue_center=ones.copy(),
        acquired_mask=ones.copy(),
        native_ct_tissue_mask=ones.copy(),
        voxel_pitch_um=pitch_um,
        analytical_area_mm2=R_mm * arc_rad * H_mm,
        analytical_arc_mm=R_mm * arc_rad,
    )

    # 2. Recovered track with: (a) a cavity, (b) a fold-back, (c) a radial track switch, (d) an uncovered hole
    pos_rec = pos.copy()
    norm_rec = normals.copy()
    stack_ok = ones.copy()
    tissue_ok = ones.copy()
    acq_ok = ones.copy()
    native_tis = ones.copy()

    # Add realistic minor noise (0.3 vox) to recovered track
    pos_rec += rng.normal(0.0, 0.25, size=pos_rec.shape)

    # Cavity at cols 30..35 (inside acquired cube, stack_pm8 is True because air is valid CT!)
    tissue_ok[:, 30:36] = False
    native_tis[:, 30:36] = False

    # Fold-back at cols 75..80 (normal reverses sign and tangent folds back)
    norm_rec[:, :, 75:81] *= -1.0

    # Radial track switch jump at col 115 (+32 vox outward shift)
    pos_rec[1:, :, 115:] += 32.0 * normals[1:, :, 115:]

    # Uncovered tissue hole at cols 140..148 (native CT has tissue, but cubes missed it)
    acq_ok[:, 140:149] = False
    stack_ok[:, 140:149] = False
    tissue_ok[:, 140:149] = False

    recovered = SurfaceContinuityGrid(
        name="recovered_track_multi_defect",
        pos_zyx_vox=pos_rec,
        normal_zyx=norm_rec,
        valid_stack_pm8=stack_ok,
        valid_tissue_center=tissue_ok,
        acquired_mask=acq_ok,
        native_ct_tissue_mask=native_tis,
        voxel_pitch_um=pitch_um,
    )
    return {"analytical_cylinder": cyl, "recovered_track_multi_defect": recovered}


def _surface_arc_and_jacobian(
    surf: SurfaceContinuityGrid,
    valid_geom: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 3D column-centerline arc increments (mm), axial heights (mm), and single-Jacobian cell areas (mm^2).

    Integrating the area Jacobian over the (V-1) x (U-1) quads ensures every physical surface patch
    is counted exactly once (no double counting of overlap or duplicated pitch scaling).
    When `valid_geom` is supplied, edges and quads touching invalid endpoints are masked out
    so zero/NaN placeholders can never inflate arc length, height, or area.
    """
    pitch_mm = surf.voxel_pitch_um * 1e-3
    pos_mm = np.asarray(surf.pos_zyx_vox, dtype=np.float64) * pitch_mm  # (3, V, U)
    V, U = surf.valid_tissue_center.shape

    mid_v = V // 2
    if valid_geom is None:
        d_arc = np.linalg.norm(np.diff(pos_mm[:, mid_v, :], axis=1), axis=0)  # (U-1,)
        col_heights_mm = np.sum(np.linalg.norm(np.diff(pos_mm, axis=1), axis=0), axis=0)  # (U,)
        p00 = pos_mm[:, :-1, :-1]
        p10 = pos_mm[:, 1:, :-1]
        p01 = pos_mm[:, :-1, 1:]
        p11 = pos_mm[:, 1:, 1:]
        tri1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p01 - p00, axis=0), axis=0)
        tri2 = 0.5 * np.linalg.norm(np.cross(p10 - p11, p01 - p11, axis=0), axis=0)
        quad_area_mm2 = tri1 + tri2  # (V-1, U-1)
        return d_arc, col_heights_mm, quad_area_mm2

    vg = np.asarray(valid_geom, dtype=bool)
    pos_safe = np.where(vg[None, :, :], pos_mm, 0.0)
    ok_u = vg[:, :-1] & vg[:, 1:]
    step_u_mm = np.linalg.norm(np.diff(pos_safe, axis=2), axis=0)  # (V, U-1)
    d_arc = np.zeros(U - 1, dtype=np.float64)
    for j in range(U - 1):
        if ok_u[mid_v, j]:
            d_arc[j] = float(step_u_mm[mid_v, j])
        elif np.any(ok_u[:, j]):
            d_arc[j] = float(np.median(step_u_mm[ok_u[:, j], j]))

    ok_v = vg[:-1, :] & vg[1:, :]
    step_v_mm = np.linalg.norm(np.diff(pos_safe, axis=1), axis=0)  # (V-1, U)
    col_heights_mm = np.sum(np.where(ok_v, step_v_mm, 0.0), axis=0)  # (U,)

    p00 = pos_safe[:, :-1, :-1]
    p10 = pos_safe[:, 1:, :-1]
    p01 = pos_safe[:, :-1, 1:]
    p11 = pos_safe[:, 1:, 1:]
    quad_ok = vg[:-1, :-1] & vg[1:, :-1] & vg[:-1, 1:] & vg[1:, 1:]
    tri1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p01 - p00, axis=0), axis=0)
    tri2 = 0.5 * np.linalg.norm(np.cross(p10 - p11, p01 - p11, axis=0), axis=0)
    quad_area_mm2 = np.where(quad_ok, tri1 + tri2, 0.0)
    return d_arc, col_heights_mm, quad_area_mm2


def a3_base_pointwise_run(surf: SurfaceContinuityGrid) -> dict[str, Any]:
    """A3-Base: Naive pointwise valid-mask count x nominal column step (ignores stack, folds, jumps, Jacobian)."""
    d_arc, col_h, quad_area = _surface_arc_and_jacobian(surf)
    nominal_step_mm = float(np.median(d_arc))
    col_ok = np.mean(surf.valid_tissue_center, axis=0) >= 0.5
    # Naive run counts POINTS instead of intervals and ignores fold-backs / jumps!
    best_pts = 0
    curr = 0
    for ok in col_ok:
        if ok:
            curr += 1
            best_pts = max(best_pts, curr)
        else:
            curr = 0
    # Naive area approximates flat nominal rectangle
    naive_area_mm2 = float(np.sum(col_ok)) * nominal_step_mm * float(np.median(col_h))
    return {
        "operator": "A3_Base_PointwiseNaive",
        "surface": surf.name,
        "longest_stable_run_mm": round(best_pts * nominal_step_mm, 4),
        "total_valid_area_mm2": round(naive_area_mm2, 4),
        "n_intervals": int(len(d_arc)),
        "fold_back_intervals": 0,  # Ignored by baseline!
        "jump_events": 0,  # Ignored by baseline!
        "fragmentation_runs": 1,
        "uncovered_tissue_mm": 0.0,
    }


def a3_m1_arc_jacobian_window(
    surf: SurfaceContinuityGrid,
    window_sizes_mm: Sequence[float] = (1.5, 3.0, 6.0, 10.0),
    min_valid_frac: float = 0.95,
    min_height_mm: float = 2.0,
    jump_threshold_vox: float = 12.0,
    fold_cos_threshold: float = 0.5,
    *,
    respect_geometry_validity: bool = True,
    min_paired_rows: int = 1,
) -> dict[str, Any]:
    """A3-M1: Exact arc increments, single-Jacobian area, ±8 stack vs lamina, and physical sliding windows."""
    V, U = surf.valid_tissue_center.shape
    pos_f = np.asarray(surf.pos_zyx_vox, dtype=np.float64)
    nrm_f = np.asarray(surf.normal_zyx, dtype=np.float64)
    nrm_fin = np.all(np.isfinite(nrm_f), axis=0)
    nrm_safe = np.where(nrm_fin[None, :, :], nrm_f, 0.0)
    nrm_len = np.linalg.norm(nrm_safe, axis=0)
    valid_geom = surf.acquired_mask & np.all(np.isfinite(pos_f), axis=0) & nrm_fin & (nrm_len > 1e-8)

    d_arc, col_h, quad_area = _surface_arc_and_jacobian(
        surf, valid_geom=valid_geom if respect_geometry_validity else None
    )

    # Separate ±8 stack validity from lamina tissue
    both_valid = surf.valid_stack_pm8 & surf.valid_tissue_center & surf.acquired_mask

    # Detect fold-backs (normal reversal across adjacent columns) and radial jumps
    ok_pair = valid_geom[:, :-1] & valid_geom[:, 1:]
    n_paired = np.sum(ok_pair, axis=0)
    min_pr = max(1, int(min_paired_rows))
    has_min_pairs = n_paired >= min_pr
    no_valid_pair_count = int(np.sum(n_paired == 0))
    partial_pair_count = int(np.sum((n_paired > 0) & (n_paired < V)))
    centerline_mixed_edges = int(np.count_nonzero(np.diff(valid_geom[V // 2])))

    pos_safe = np.where(valid_geom[None, :, :], pos_f, 0.0)
    n_dots = np.sum(nrm_safe[:, :, :-1] * nrm_safe[:, :, 1:], axis=0)  # (V, U-1)
    step_vec = np.diff(pos_safe, axis=2)  # (3, V, U-1)
    normal_step = np.abs(np.sum(step_vec * nrm_safe[:, :, :-1], axis=0))  # (V, U-1)

    if respect_geometry_validity:
        unknown_interval = ~has_min_pairs
        fold_interval = np.zeros(U - 1, dtype=bool)
        if np.any(has_min_pairs):
            mean_dots = np.sum(n_dots * ok_pair, axis=0) / np.maximum(n_paired, 1)
            fold_interval[has_min_pairs] = mean_dots[has_min_pairs] < fold_cos_threshold
        jump_interval = np.zeros(U - 1, dtype=bool)
        if np.any(has_min_pairs):
            masked_steps = np.where(ok_pair, normal_step, np.nan)
            jump_interval[has_min_pairs] = np.nanmedian(masked_steps[:, has_min_pairs], axis=0) > jump_threshold_vox
    else:
        unknown_interval = np.zeros(U - 1, dtype=bool)
        fold_interval = np.mean(n_dots, axis=0) < fold_cos_threshold
        jump_interval = np.median(normal_step, axis=0) > jump_threshold_vox

    # Uncovered tissue in native CT (only informative if independent native mask exists).
    # Measure arc over unacquired native-tissue columns using finite centerline positions
    # (not `valid_geom`, which excludes `~acquired_mask` by definition!).
    if surf.native_ct_tissue_independent:
        pos_mm_all = pos_f * (surf.voxel_pitch_um * 1e-3)
        mid_v = V // 2
        fin_mid = np.all(np.isfinite(pos_mm_all[:, mid_v, :]), axis=0)
        ok_raw_u = fin_mid[:-1] & fin_mid[1:]
        d_arc_raw = np.where(ok_raw_u, np.linalg.norm(np.diff(pos_mm_all[:, mid_v, :], axis=1), axis=0), 0.0)
        uncov_col = np.any(surf.native_ct_tissue_mask & (~surf.acquired_mask), axis=0)
        uncov_interval = uncov_col[:-1] | uncov_col[1:]
        uncovered_tissue_mm: Optional[float] = round(float(np.sum(d_arc_raw[uncov_interval])), 4)
        uncovered_tissue_status = "measured_independent_native_mask"
    else:
        uncovered_tissue_mm = None
        uncovered_tissue_status = "unavailable_no_independent_native_mask"

    # Total denominator & single-Jacobian valid area
    total_arc_mm = float(np.sum(d_arc))
    total_surface_area_mm2 = float(np.sum(quad_area))
    quad_valid = (
        both_valid[:-1, :-1] & both_valid[1:, :-1] & both_valid[:-1, 1:] & both_valid[1:, 1:]
    )
    if respect_geometry_validity:
        quad_valid = quad_valid & valid_geom[:-1, :-1] & valid_geom[1:, :-1] & valid_geom[:-1, 1:] & valid_geom[1:, 1:]
    valid_area_mm2 = float(np.sum(quad_area[quad_valid]))

    # Cumulative arc positions (U,)
    cum_s = np.concatenate([[0.0], np.cumsum(d_arc)])
    col_any_valid = np.any(both_valid, axis=0)

    # Evaluate physical sliding windows across sensitivity sizes (split at unknown intervals)
    window_results: dict[str, dict[str, Any]] = {}
    for w_mm in window_sizes_mm:
        accepted_intervals = np.zeros(U - 1, dtype=bool)
        n_windows = 0
        n_accepted = 0
        for i0 in range(U - 1):
            i1 = int(np.searchsorted(cum_s, cum_s[i0] + w_mm - 1e-9, side="left"))
            if i1 >= U:
                break
            n_windows += 1
            win_cols = slice(i0, i1 + 1)
            win_ints = slice(i0, i1)
            cond_no_missing_col = bool(np.all(col_any_valid[win_cols]))
            cond_no_unknown_int = not bool(np.any(unknown_interval[win_ints]))
            cond_tissue_95 = float(np.mean(both_valid[:, win_cols])) >= min_valid_frac
            cond_height = float(np.min(col_h[win_cols])) >= min_height_mm
            cond_stable_id = (not bool(np.any(fold_interval[win_ints]))) and (not bool(np.any(jump_interval[win_ints])))
            if cond_no_missing_col and cond_no_unknown_int and cond_tissue_95 and cond_height and cond_stable_id:
                n_accepted += 1
                accepted_intervals[win_ints] = True

        # Longest contiguous stable tissue run supported by accepted sliding windows
        best_run = 0.0
        curr = 0.0
        frag_runs = 0
        in_run = False
        for ok, ds in zip(accepted_intervals, d_arc):
            if ok:
                curr += float(ds)
                best_run = max(best_run, curr)
                if not in_run:
                    frag_runs += 1
                    in_run = True
            else:
                curr = 0.0
                in_run = False

        window_results[f"{w_mm:.1f}mm"] = {
            "window_mm": w_mm,
            "windows_evaluated": n_windows,
            "windows_accepted": n_accepted,
            "longest_stable_run_mm": round(best_run, 4),
            "fragmentation_runs": frag_runs,
        }

    # Primary headline uses 3.0 mm window
    primary = window_results["3.0mm"]
    return {
        "operator": "A3_M1_ArcJacobianWindow",
        "surface": surf.name,
        "voxel_pitch_um": surf.voxel_pitch_um,
        "n_sample_intervals": int(U - 1),
        "total_arc_mm": round(total_arc_mm, 4),
        "total_surface_area_mm2": round(total_surface_area_mm2, 4),
        "valid_tissue_area_mm2": round(valid_area_mm2, 4),
        "valid_stack_pm8_frac": round(float(np.mean(surf.valid_stack_pm8)), 4),
        "valid_tissue_center_frac": round(float(np.mean(surf.valid_tissue_center)), 4),
        "longest_stable_run_mm": primary["longest_stable_run_mm"],
        "fragmentation_runs": primary["fragmentation_runs"],
        "fold_back_intervals": int(np.sum(fold_interval)),
        "jump_events": int(np.sum(jump_interval)),
        "unknown_intervals": int(np.sum(unknown_interval)),
        "no_valid_pair_intervals": no_valid_pair_count,
        "partial_pair_intervals": partial_pair_count,
        "centerline_mixed_validity_edges": centerline_mixed_edges,
        "respect_geometry_validity": bool(respect_geometry_validity),
        "min_paired_rows": min_pr,
        "uncovered_tissue_mm": uncovered_tissue_mm,
        "uncovered_tissue_status": uncovered_tissue_status,
        "window_sensitivity": window_results,
        "analytical_arc_rel_err": (
            round(abs(total_arc_mm - surf.analytical_arc_mm) / surf.analytical_arc_mm, 6)
            if surf.analytical_arc_mm
            else None
        ),
        "analytical_area_rel_err": (
            round(abs(total_surface_area_mm2 - surf.analytical_area_mm2) / surf.analytical_area_mm2, 6)
            if surf.analytical_area_mm2
            else None
        ),
    }


def a3_m2_geodesic_topology_continuity(
    surf: SurfaceContinuityGrid,
    jump_threshold_vox: float = 12.0,
    fold_cos_threshold: float = 0.5,
) -> dict[str, Any]:
    """A3-M2: 2D surface-graph connected-component continuity cutting fold-back, jump, and cavity edges."""
    d_arc, col_h, quad_area = _surface_arc_and_jacobian(surf)
    both_valid = surf.valid_stack_pm8 & surf.valid_tissue_center & surf.acquired_mask
    n_dots = np.sum(surf.normal_zyx[:, :, :-1] * surf.normal_zyx[:, :, 1:], axis=0)
    step_vec = np.diff(surf.pos_zyx_vox, axis=2)
    normal_step = np.abs(np.sum(step_vec * surf.normal_zyx[:, :, :-1], axis=0))

    # An interval quad column is passable if >=95% tissue valid, no fold-back, no radial jump
    col_ok = (np.mean(both_valid, axis=0) >= 0.95) & np.any(both_valid, axis=0)
    int_ok = (
        col_ok[:-1]
        & col_ok[1:]
        & (np.mean(n_dots, axis=0) >= fold_cos_threshold)
        & (np.median(normal_step, axis=0) <= jump_threshold_vox)
    )
    # Extract connected runs & their exact single-Jacobian areas
    runs: list[tuple[float, float]] = []
    curr_len = 0.0
    curr_area = 0.0
    for idx, ok in enumerate(int_ok):
        if ok:
            curr_len += float(d_arc[idx])
            curr_area += float(np.sum(quad_area[:, idx]))
        else:
            if curr_len > 0.0:
                runs.append((curr_len, curr_area))
                curr_len = 0.0
                curr_area = 0.0
    if curr_len > 0.0:
        runs.append((curr_len, curr_area))

    best_len, best_area = max(runs, default=(0.0, 0.0))
    return {
        "operator": "A3_M2_GeodesicTopology",
        "surface": surf.name,
        "longest_stable_run_mm": round(best_len, 4),
        "largest_component_area_mm2": round(best_area, 4),
        "n_connected_components": len(runs),
        "fold_back_cuts": int(np.sum(np.mean(n_dots, axis=0) < fold_cos_threshold)),
        "jump_cuts": int(np.sum(np.median(normal_step, axis=0) > jump_threshold_vox)),
    }


# =============================================================================
# 4. T10-A4 · Lattice Phase Stability & Seam Audit (Modulo 192 & Axial 208)
# =============================================================================

@dataclass
class PhaseShiftRun:
    """Simulated surface & frozen-prediction evaluation under an explicit lattice origin."""

    label: str
    anchor_zyx: tuple[int, int, int]
    origin_zyx: tuple[int, int, int]
    support_mode: Literal["fixed_support", "expanded_support"]
    valid_mask: np.ndarray  # (H, W) bool
    surface_offset_um: np.ndarray  # (H, W) physical normal displacement relative to reference
    pred_score: np.ndarray  # (H, W) frozen prediction values
    edge_dist_vox: np.ndarray  # (H, W) distance to nearest cube XY boundary


def assert_lattice_phase(
    origin_zyx: tuple[int, int, int],
    anchor_zyx: tuple[int, int, int],
    expected_xy_phase: tuple[int, int],
    expected_z_phase: int = 0,
) -> tuple[int, int, int]:
    """Assert measured lattice phase modulo 192 (XY) and modulo 208 (axial Z)."""
    pz = (origin_zyx[0] - anchor_zyx[0]) % AXIAL_STRIDE_VOX
    py = (origin_zyx[1] - anchor_zyx[1]) % XY_STRIDE_VOX
    px = (origin_zyx[2] - anchor_zyx[2]) % XY_STRIDE_VOX
    if (py, px) != expected_xy_phase:
        raise AssertionError(f"Expected XY phase {expected_xy_phase} mod {XY_STRIDE_VOX}, got {(py, px)}")
    if pz != expected_z_phase:
        raise AssertionError(f"Expected Z phase {expected_z_phase} mod {AXIAL_STRIDE_VOX}, got {pz}")
    return (pz, py, px)


def build_t10a4_phase_factorial(
    seed: int = DEFAULT_SEED,
    pitch_um: float = PITCH_A_UM,
    shape: tuple[int, int] = (256, 384),
    inject_seam_artifact: bool = True,
) -> tuple[dict[str, PhaseShiftRun], list[tuple[int, int, int, int]]]:
    """Generate 2x2 (XY phase x support) + separate axial half-stride perturbation on common physical sites.

    When `inject_seam_artifact=True`, embeds a localized cube-boundary discontinuity (within 16 vox of
    lattice seams) that preserves global Pearson r > 0.94 while breaking threshold crossings & event survival!
    """
    rng = np.random.default_rng(seed)
    H, W = shape
    anchor = (1024, 384, 576)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")

    # Underlying true physical field with 6 distinct synthetic high-response events (some near seams!)
    base_pred = np.clip(0.06 + 0.03 * np.sin(yy / 28.0) * np.cos(xx / 32.0) + rng.normal(0.0, 0.008, (H, W)), 0.0, 1.0)
    event_boxes = [
        (40, 62, 45, 75),      # interior
        (90, 112, 180, 206),   # straddles original x=192 seam
        (178, 204, 110, 140),  # straddles original y=192 seam
        (85, 108, 275, 302),   # straddles half-stride x=96+192=288 seam
        (140, 162, 230, 255),  # interior
        (30, 52, 310, 340),    # interior
    ]
    for y0, y1, x0, x1 in event_boxes:
        cy, cx = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
        blob = 0.22 * np.exp(-0.5 * (((yy - cy) / 7.5) ** 2 + ((xx - cx) / 9.0) ** 2))
        base_pred = np.clip(base_pred + blob, 0.0, 1.0)

    def _sim_run(
        label: str,
        origin_zyx: tuple[int, int, int],
        support_mode: Literal["fixed_support", "expanded_support"],
    ) -> PhaseShiftRun:
        # Distance to nearest XY cube boundary under this lattice origin
        dy_mod = (yy - (origin_zyx[1] - anchor[1])) % XY_STRIDE_VOX
        dx_mod = (xx - (origin_zyx[2] - anchor[2])) % XY_STRIDE_VOX
        edge_dist = np.minimum(
            np.minimum(dy_mod, XY_STRIDE_VOX - dy_mod),
            np.minimum(dx_mod, XY_STRIDE_VOX - dx_mod),
        )
        valid = np.ones((H, W), dtype=bool)
        if support_mode == "fixed_support":
            # Fixed support drops a 12-vox perimeter strip when shifted
            if (origin_zyx[1] - anchor[1]) % XY_STRIDE_VOX != 0:
                valid[:12, :] = False
                valid[-12:, :] = False
            if (origin_zyx[2] - anchor[2]) % XY_STRIDE_VOX != 0:
                valid[:, :12] = False
                valid[:, -12:] = False

        # Base jitter
        disp_um = rng.normal(0.0, 0.9, (H, W))
        pred = base_pred + rng.normal(0.0, 0.005, (H, W))

        if inject_seam_artifact:
            # Sharp localized cube-edge seam (±1.8 vox): preserves high global r > 0.91
            # while inducing strong boundary displacement and elevated edge crossing flips
            seam_gain = 1.0 if support_mode == "fixed_support" else 0.35
            near_seam = np.exp(-0.5 * (edge_dist / 1.8) ** 2)
            disp_um = disp_um + seam_gain * 15.5 * near_seam * (pitch_um / PITCH_A_UM)
            pred = pred - seam_gain * 0.16 * near_seam * (pred > 0.12)

        # Axial perturbation adds a mild global shift if Z phase != 0
        if (origin_zyx[0] - anchor[0]) % AXIAL_STRIDE_VOX != 0:
            disp_um = disp_um + rng.normal(2.2, 0.8, (H, W))
            pred = pred - 0.012 * (pred > 0.10)

        return PhaseShiftRun(
            label=label,
            anchor_zyx=anchor,
            origin_zyx=origin_zyx,
            support_mode=support_mode,
            valid_mask=valid,
            surface_offset_um=disp_um,
            pred_score=np.clip(pred, 0.0, 1.0),
            edge_dist_vox=edge_dist,
        )

    runs = {
        "orig_fixed": _sim_run("orig_fixed", anchor, "fixed_support"),
        "half_xy_fixed": _sim_run("half_xy_fixed", (anchor[0], anchor[1] + 96, anchor[2] + 96), "fixed_support"),
        "orig_expanded": _sim_run("orig_expanded", anchor, "expanded_support"),
        "half_xy_expanded": _sim_run("half_xy_expanded", (anchor[0], anchor[1] + 96, anchor[2] + 96), "expanded_support"),
        "axial_half_fixed": _sim_run("axial_half_fixed", (anchor[0] + 104, anchor[1], anchor[2]), "fixed_support"),
    }
    # Assert exact phases modulo 192 / 208
    assert_lattice_phase(runs["orig_fixed"].origin_zyx, anchor, (0, 0), 0)
    assert_lattice_phase(runs["half_xy_fixed"].origin_zyx, anchor, (96, 96), 0)
    assert_lattice_phase(runs["orig_expanded"].origin_zyx, anchor, (0, 0), 0)
    assert_lattice_phase(runs["half_xy_expanded"].origin_zyx, anchor, (96, 96), 0)
    assert_lattice_phase(runs["axial_half_fixed"].origin_zyx, anchor, (0, 0), 104)
    return runs, event_boxes


def a4_base_correlation_only(ref_run: PhaseShiftRun, cmp_run: PhaseShiftRun) -> dict[str, Any]:
    """A4-Base: Global Pearson correlation only (fails to detect localized cube-edge seams!)."""
    common = ref_run.valid_mask & cmp_run.valid_mask
    r = float(np.corrcoef(ref_run.pred_score[common], cmp_run.pred_score[common])[0, 1])
    return {
        "operator": "A4_Base_CorrelationOnly",
        "pair": f"{ref_run.label}_vs_{cmp_run.label}",
        "pearson_r": round(r, 4),
        "naive_seam_free_claim": bool(r >= 0.90),  # Misleading when localized seams exist!
    }


def a4_m1_phase_asserted_seam_audit(
    ref_run: PhaseShiftRun,
    cmp_run: PhaseShiftRun,
    common_mask: np.ndarray,
    event_boxes: list[tuple[int, int, int, int]],
    cutoff: float = FROZEN_LANE_CUTOFF,
    edge_band_vox: float = 24.0,
) -> dict[str, Any]:
    """A4-M1: Common-site phase-asserted audit reporting displacement, flips, event survival & edge sensitivity."""
    diff_disp = np.abs(cmp_run.surface_offset_um - ref_run.surface_offset_um)
    ref_above = ref_run.pred_score >= cutoff
    cmp_above = cmp_run.pred_score >= cutoff
    flips = ref_above != cmp_above

    # Stratify by minimum distance to cube edge in either run
    min_edge = np.minimum(ref_run.edge_dist_vox, cmp_run.edge_dist_vox)
    near_edge = common_mask & (min_edge <= edge_band_vox)
    interior = common_mask & (min_edge > edge_band_vox)

    # Event survival on common supported physical sites
    ref_events = 0
    survived_events = 0
    for y0, y1, x0, x1 in event_boxes:
        sub_m = common_mask[y0:y1, x0:x1]
        if not np.any(sub_m):
            continue
        r_hit = float(np.max(ref_run.pred_score[y0:y1, x0:x1][sub_m])) >= cutoff
        c_hit = float(np.max(cmp_run.pred_score[y0:y1, x0:x1][sub_m])) >= cutoff
        if r_hit:
            ref_events += 1
            if c_hit:
                survived_events += 1

    r = float(np.corrcoef(ref_run.pred_score[common_mask], cmp_run.pred_score[common_mask])[0, 1])
    edge_disp_p95 = float(np.percentile(diff_disp[near_edge], 95.0))
    int_disp_p95 = float(np.percentile(diff_disp[interior], 95.0))
    edge_flip_rate = float(np.mean(flips[near_edge]))
    int_flip_rate = float(np.mean(flips[interior]))
    seam_detected = (edge_disp_p95 > int_disp_p95 + 3.0) or (edge_flip_rate > int_flip_rate + 0.01)

    return {
        "operator": "A4_M1_PhaseAssertedSeamAudit",
        "pair": f"{ref_run.label}_vs_{cmp_run.label}",
        "common_sites": int(np.sum(common_mask)),
        "pearson_r_for_reference_only": round(r, 4),
        "disp_median_um": round(float(np.median(diff_disp[common_mask])), 3),
        "disp_p95_um": round(float(np.percentile(diff_disp[common_mask], 95.0)), 3),
        "edge_disp_p95_um": round(edge_disp_p95, 3),
        "interior_disp_p95_um": round(int_disp_p95, 3),
        "overall_crossing_flip_rate": round(float(np.mean(flips[common_mask])), 5),
        "edge_crossing_flip_rate": round(edge_flip_rate, 5),
        "interior_crossing_flip_rate": round(int_flip_rate, 5),
        "ref_events_detected": ref_events,
        "events_survived": survived_events,
        "event_survival_rate": round(survived_events / max(ref_events, 1), 4),
        "seam_discontinuity_detected": bool(seam_detected),
    }


def a4_m2_boundary_stratified_bootstrap(
    ref_run: PhaseShiftRun,
    cmp_run: PhaseShiftRun,
    common_mask: np.ndarray,
    event_boxes: list[tuple[int, int, int, int]],
    seed: int = DEFAULT_SEED,
    block_size: int = 32,
    edge_band_vox: float = 24.0,
) -> dict[str, Any]:
    """A4-M2: Paired block-bootstrap test for excess cube-edge discontinuity vs interior jitter."""
    base = a4_m1_phase_asserted_seam_audit(ref_run, cmp_run, common_mask, event_boxes, edge_band_vox=edge_band_vox)
    diff_disp = np.abs(cmp_run.surface_offset_um - ref_run.surface_offset_um)
    min_edge = np.minimum(ref_run.edge_dist_vox, cmp_run.edge_dist_vox)

    # Partition into spatial blocks to preserve spatial autocorrelation in bootstrap
    H, W = common_mask.shape
    block_excess: list[float] = []
    for y0 in range(0, H, block_size):
        for x0 in range(0, W, block_size):
            cm = common_mask[y0 : y0 + block_size, x0 : x0 + block_size]
            me = min_edge[y0 : y0 + block_size, x0 : x0 + block_size]
            dd = diff_disp[y0 : y0 + block_size, x0 : x0 + block_size]
            ne = cm & (me <= edge_band_vox)
            in_m = cm & (me > edge_band_vox)
            if int(np.sum(ne)) >= 16 and int(np.sum(in_m)) >= 16:
                block_excess.append(float(np.mean(dd[ne]) - np.mean(dd[in_m])))

    rng = np.random.default_rng(seed)
    if len(block_excess) >= 2:
        arr = np.asarray(block_excess, dtype=np.float64)
        boots = rng.choice(arr, size=(500, len(arr)), replace=True).mean(axis=1)
        est = float(np.mean(arr))
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    else:
        est, ci_lo, ci_hi = 0.0, 0.0, 0.0

    base["operator"] = "A4_M2_BoundaryBootstrapSeamTest"
    base["n_paired_blocks"] = len(block_excess)
    base["excess_edge_disp_um"] = round(est, 3)
    base["excess_edge_disp_ci95_um"] = (round(ci_lo, 3), round(ci_hi, 3))
    base["statistically_elevated_seam"] = bool(ci_lo > 0.5)
    return base


# =============================================================================
# 5. T10-A5 · Full-Ledger Cost Accounting & Shadow Skip Risk Bound
# =============================================================================

@dataclass
class AcquisitionLedger:
    """Complete operational ledger for T10-A5 cost accounting & shadow skip audit."""

    run_label: str
    is_local_run: bool
    n_cubes_succeeded: int
    n_cubes_failed: int
    n_probes: int
    n_retries: int
    n_shadow_skipped_candidates: int
    stable_run_mm_per_band: list[float]  # Failed bands contribute 0.0
    unique_stable_cm2_per_band: list[float]  # Failed bands contribute 0.0
    probe_s: float
    inference_s: float
    failure_s: float
    retry_s: float
    io_s: float
    sync_s: float
    shadow_eval_s: float
    io_gb: float
    # Shadow skip evaluation counts on usable units
    n_usable_trials_total: int
    n_independent_clusters: int
    k_usable_shadow_discarded: int
    actual_cloud_cu: float = 0.0


@dataclass(frozen=True)
class CloudCUCostModel:
    """Separately documented analytical cloud CU cost model (ESTIMATE ONLY, not measured cloud CU)."""

    cu_per_cube: float = 0.082  # Anchored to ~3.71 CU for ~42 cubes + probes/I/O overhead
    cu_per_probe: float = 0.008
    cu_per_retry: float = 0.082
    cu_per_io_gb: float = 0.015
    cu_per_sync_event: float = 0.005

    def estimate_cu(self, ledger: AcquisitionLedger) -> float:
        n_sync = ledger.n_cubes_succeeded + ledger.n_cubes_failed + ledger.n_probes
        return float(
            (ledger.n_cubes_succeeded + ledger.n_cubes_failed) * self.cu_per_cube
            + ledger.n_probes * self.cu_per_probe
            + ledger.n_retries * self.cu_per_retry
            + ledger.io_gb * self.cu_per_io_gb
            + n_sync * self.cu_per_sync_event
        )


def clopper_pearson_upper_95(k: int, n_eff: float, alpha: float = 0.05) -> float:
    """One-sided (1-alpha) exact Clopper-Pearson upper risk bound for k discards out of n_eff units."""
    if n_eff <= 0.0:
        return 1.0
    if k <= 0:
        return float(1.0 - alpha ** (1.0 / n_eff))
    if k >= n_eff:
        return 1.0
    return float(stats.beta.ppf(1.0 - alpha, k + 1.0, n_eff - k))


def min_independent_units_for_target(target_upper: float = 0.01, alpha: float = 0.05, k: int = 0) -> int:
    """Minimum number of independent usable units required so one-sided 95% upper bound <= target."""
    if k == 0:
        return int(math.ceil(math.log(alpha) / math.log(1.0 - target_upper)))
    n = k + 1
    while clopper_pearson_upper_95(k, float(n), alpha) > target_upper and n < 100000:
        n += 1
    return n


def a5_base_naive_cost_and_bound(ledger: AcquisitionLedger) -> dict[str, Any]:
    """A5-Base: Ignores probe/retry/failure/I/O/sync overhead and treats clustered cubes as independent."""
    total_mm = float(sum(ledger.stable_run_mm_per_band))
    total_cm2 = float(sum(ledger.unique_stable_cm2_per_band))
    naive_s = max(ledger.inference_s, 1e-9)
    naive_u95 = clopper_pearson_upper_95(ledger.k_usable_shadow_discarded, float(ledger.n_usable_trials_total))
    return {
        "operator": "A5_Base_NaiveUnadjusted",
        "mm_per_local_s": round(total_mm / naive_s, 4),
        "unique_cm2_per_local_s": round(total_cm2 / naive_s, 6),
        "naive_cube_level_u95": round(naive_u95, 5),
        "naive_claims_safe_le_1pct": bool(naive_u95 <= 0.01),
        "warning": "BIASED_OMITS_OVERHEAD_AND_IGNORES_CLUSTERING",
    }


def a5_m1_full_ledger_cluster_cp(
    ledger: AcquisitionLedger,
    cu_model: CloudCUCostModel = CloudCUCostModel(),
) -> dict[str, Any]:
    """A5-M1: Full-ledger local-second accounting + undefined actual cloud CU + cluster-level CP 95% bound."""
    total_mm = float(sum(ledger.stable_run_mm_per_band))
    total_cm2 = float(sum(ledger.unique_stable_cm2_per_band))
    total_local_s = (
        ledger.probe_s
        + ledger.inference_s
        + ledger.failure_s
        + ledger.retry_s
        + ledger.io_s
        + ledger.sync_s
        + ledger.shadow_eval_s
    )
    model_cu = cu_model.estimate_cu(ledger)

    # Local run uses zero actual cloud CU -> yield per actual cloud CU is strictly undefined (None)
    if ledger.is_local_run or ledger.actual_cloud_cu <= 0.0:
        actual_mm_per_cu: Optional[float] = None
        actual_cm2_per_cu: Optional[float] = None
        cu_null_reason: Optional[str] = "local_run_zero_actual_cloud_cu_yield_undefined"
    else:
        actual_mm_per_cu = round(total_mm / ledger.actual_cloud_cu, 4)
        actual_cm2_per_cu = round(total_cm2 / ledger.actual_cloud_cu, 6)
        cu_null_reason = None

    # Conservative cluster-collapsed effective sample size n_eff = G independent clusters
    n_eff = float(ledger.n_independent_clusters)
    u95 = clopper_pearson_upper_95(ledger.k_usable_shadow_discarded, n_eff)
    req_n0 = min_independent_units_for_target(0.01, 0.05, k=0)
    return {
        "operator": "A5_M1_FullLedgerClusterCP",
        "run_label": ledger.run_label,
        "total_local_s": round(total_local_s, 4),
        "overhead_frac_of_local_s": round((total_local_s - ledger.inference_s) / max(total_local_s, 1e-9), 4),
        "total_stable_run_mm": round(total_mm, 4),
        "total_unique_cm2": round(total_cm2, 4),
        "mm_per_local_s": round(total_mm / max(total_local_s, 1e-9), 4),
        "unique_cm2_per_local_s": round(total_cm2 / max(total_local_s, 1e-9), 6),
        "actual_cloud_cu": ledger.actual_cloud_cu,
        "mm_per_actual_cloud_cu": actual_mm_per_cu,
        "unique_cm2_per_actual_cloud_cu": actual_cm2_per_cu,
        "actual_cloud_cu_null_reason": cu_null_reason,
        "model_cloud_cu_estimate": round(model_cu, 4),
        "model_mm_per_est_cu": round(total_mm / max(model_cu, 1e-9), 4),
        "n_usable_trials_raw": ledger.n_usable_trials_total,
        "n_eff_independent_clusters": ledger.n_independent_clusters,
        "k_shadow_discarded": ledger.k_usable_shadow_discarded,
        "u95_cluster_cp": round(u95, 5),
        "min_independent_units_needed_k0": req_n0,
        "skip_safety_established": bool(u95 <= 0.01),
        "active_skip_authorized": False,  # Shadow-only mandate!
    }


def a5_m2_full_ledger_kish_bayesian(
    ledger: AcquisitionLedger,
    rho_sensitivity: Sequence[float] = (0.10, 0.25, 0.50, 1.00),
    cu_model: CloudCUCostModel = CloudCUCostModel(),
) -> dict[str, Any]:
    """A5-M2: Full ledger + Kish design-effect sensitivity band + Jeffreys Beta(0.5, 0.5) upper risk bound."""
    base = a5_m1_full_ledger_cluster_cp(ledger, cu_model=cu_model)
    m_bar = ledger.n_usable_trials_total / max(ledger.n_independent_clusters, 1)
    kish_band: dict[str, dict[str, float]] = {}
    for rho in rho_sensitivity:
        deff = 1.0 + max(m_bar - 1.0, 0.0) * rho
        n_eff = ledger.n_usable_trials_total / deff
        u95_cp = clopper_pearson_upper_95(ledger.k_usable_shadow_discarded, n_eff)
        # Jeffreys prior Beta(0.5, 0.5) posterior 95% upper quantile on effective units
        u95_jeffreys = float(
            stats.beta.ppf(
                0.95,
                0.5 + ledger.k_usable_shadow_discarded,
                0.5 + max(n_eff - ledger.k_usable_shadow_discarded, 0.0),
            )
        )
        kish_band[f"rho_{rho:.2f}"] = {
            "deff": round(deff, 2),
            "n_eff": round(n_eff, 2),
            "u95_cp": round(u95_cp, 5),
            "u95_jeffreys": round(u95_jeffreys, 5),
        }
    base["operator"] = "A5_M2_FullLedgerKishBayes"
    base["mean_cluster_size"] = round(m_bar, 2)
    base["kish_deff_sensitivity"] = kish_band
    # Require conservative rho=1.0 (cluster-level) to pass <= 1%
    base["skip_safety_established"] = bool(kish_band["rho_1.00"]["u95_cp"] <= 0.01)
    return base


# =============================================================================
# 6. T10-C1 · CT-Only Substrate & Structural Defect Classifier
# =============================================================================

SUBSTRATE_CLASSES: tuple[str, ...] = ("intact", "cavity", "tear", "fold", "mixed", "unknown")


@dataclass
class SubstrateTileFixture:
    """Aligned 3 mm synthetic CT-only tile fixture (no prediction arrays permitted in C1!)."""

    tile_id: str
    ground_truth_class: str
    has_observable_cavity: bool
    voxel_pitch_um: float
    ct_stack: np.ndarray  # (17, H, W) across ±8 native voxels
    normal_zyx: np.ndarray  # (3, H, W) oriented unit normals
    tangent_u_zyx: np.ndarray  # (3, H, W) unit u-tangents
    mask_acquired: np.ndarray  # (H, W) bool
    mask_valid_interp: np.ndarray  # (H, W) bool
    mask_tissue: np.ndarray  # (H, W) bool
    inter_sheet_spacing_um: np.ndarray  # (H, W) CT-derived distance to nearest adjacent lamina (NaN if unmeasured)
    has_missing_boundary: bool


def build_t10c1_substrate_fixtures(
    seed: int = DEFAULT_SEED,
    pitch_um: float = PITCH_A_UM,
    n_per_class: int = 16,
    grid_hw: tuple[int, int] = (48, 48),
) -> list[SubstrateTileFixture]:
    """Generate aligned synthetic CT-only tiles at specified pitch, half with missing-data boundaries."""
    rng = np.random.default_rng(seed + int(round(pitch_um * 100)))
    H, W = grid_hw
    # Each grid pixel spans ~62.5 um so 48x48 covers 3.0 mm x 3.0 mm physically regardless of pitch
    tile_mm = 3.0
    step_mm = tile_mm / H
    yy_mm, xx_mm = np.meshgrid(
        np.linspace(-0.5 * tile_mm, 0.5 * tile_mm, H),
        np.linspace(-0.5 * tile_mm, 0.5 * tile_mm, W),
        indexing="ij",
    )
    depths = np.arange(-DEFAULT_STACK_HALF_DEPTH_VOX, DEFAULT_STACK_HALF_DEPTH_VOX + 1, dtype=np.float64)
    depth_um = depths[:, None, None] * pitch_um

    fixtures: list[SubstrateTileFixture] = []
    for cls_idx, cls_name in enumerate(SUBSTRATE_CLASSES):
        for rep in range(n_per_class):
            has_missing = (rep % 2 == 1)
            acq = np.ones((H, W), dtype=bool)
            valid_interp = np.ones((H, W), dtype=bool)
            if has_missing:
                # Missing-data strip along left or top edge (zero-padded in raw CT!)
                cut = int(rng.integers(6, 11))
                if rep % 4 == 1:
                    acq[:, :cut] = False
                    valid_interp[:, :cut] = False
                else:
                    acq[:cut, :] = False
                    valid_interp[:cut, :] = False

            # Baseline flat intact sheet: normal = (0, 1, 0), tangent_u = (0, 0, 1)
            ny = np.ones((H, W), dtype=np.float64)
            nx = np.zeros((H, W), dtype=np.float64)
            nz = np.zeros((H, W), dtype=np.float64)
            tu_z = np.zeros((H, W), dtype=np.float64)
            tu_y = np.zeros((H, W), dtype=np.float64)
            tu_x = np.ones((H, W), dtype=np.float64)

            # Base CT stack: Gaussian sheet profile at d=0 + adjacent sheets at ±160 um
            spacing = np.full((H, W), 160.0 + rng.normal(0.0, 8.0), dtype=np.float64)
            ct = 120.0 + 420.0 * np.exp(-0.5 * (depth_um / 32.0) ** 2) + rng.normal(0.0, 16.0, (len(depths), H, W))
            tissue = np.ones((H, W), dtype=bool)
            obs_cavity = False

            if cls_name == "intact":
                # Gentle natural waviness + realistic high-freq surface-normal estimation jitter
                # (tests single-scale Weingarten vs multi-scale normalized smoothing)
                angle = 0.08 * np.sin(xx_mm * 1.4) + rng.normal(0.0, 0.055 if rep % 4 == 0 else 0.02, (H, W))
                ny = np.cos(angle)
                nx = np.sin(angle)
                tu_y = -np.sin(angle)
                tu_x = np.cos(angle)

            elif cls_name == "cavity":
                # Interior rounded macro-void removing 35-72% of tissue (tests low-support cavity preservation!)
                rad_mm = float(rng.uniform(0.75, 1.25))
                cy = float(rng.uniform(-0.2, 0.2))
                cx = float(rng.uniform(0.1, 0.35))  # keep clear of left missing strip
                cav_m = ((yy_mm - cy) ** 2 + (xx_mm - cx) ** 2) <= rad_mm**2
                ct[:, cav_m] = 120.0 + rng.normal(0.0, 15.0, (len(depths), int(np.sum(cav_m))))
                tissue[cav_m] = False
                obs_cavity = True

            elif cls_name == "tear":
                # Sharp linear fissure cutting across intact sheet with high CT edge gradient, no normal turn-back
                x_tear = float(rng.uniform(0.05, 0.55))
                half_w = float(rng.uniform(0.10, 0.18))
                tear_m = np.abs(xx_mm - x_tear - 0.12 * yy_mm) <= half_w
                ct[:, tear_m] = 125.0 + rng.normal(0.0, 15.0, (len(depths), int(np.sum(tear_m))))
                tissue[tear_m] = False

            elif cls_name == "fold":
                # Smooth CT intensity (so legacy intensity-derivative misses it!) BUT strong physical
                # normal rotation (kappa > 1.8 mm^-1), tangent turn-back, and local inter-sheet compression!
                x_fold = float(rng.uniform(0.05, 0.45))
                fold_scale = float(rng.uniform(0.18, 0.30))  # mm half-width of fold crest
                angle = 1.45 * np.tanh((xx_mm - x_fold) / fold_scale)  # rotates ~166 deg across crest!
                ny = np.cos(angle)
                nx = np.sin(angle)
                tu_y = -np.sin(angle)
                tu_x = np.cos(angle)
                crest = np.exp(-0.5 * ((xx_mm - x_fold) / (1.4 * fold_scale)) ** 2)
                spacing = 160.0 - 95.0 * crest  # inter-sheet compression at fold crest
                # Keep CT intensity smooth and intact (no macro-void, small intensity derivative)
                ct = ct + 25.0 * crest[None, :, :]

            elif cls_name == "mixed":
                # Simultaneous fold crest + cavity or tear in same tile
                x_fold = -0.25
                angle = 1.35 * np.tanh((xx_mm - x_fold) / 0.24)
                ny = np.cos(angle)
                nx = np.sin(angle)
                tu_y = -np.sin(angle)
                tu_x = np.cos(angle)
                spacing = 160.0 - 85.0 * np.exp(-0.5 * ((xx_mm - x_fold) / 0.30) ** 2)
                cav_m = ((yy_mm - 0.35) ** 2 + (xx_mm - 0.55) ** 2) <= 0.55**2
                ct[:, cav_m] = 120.0 + rng.normal(0.0, 15.0, (len(depths), int(np.sum(cav_m))))
                tissue[cav_m] = False
                obs_cavity = True

            elif cls_name == "unknown":
                # Heavily censored / unacquired tile (>75% unacquired) so classifier MUST abstain
                acq[:, :] = False
                valid_interp[:, :] = False
                acq[:10, :10] = True
                valid_interp[:10, :10] = True
                tissue = tissue & acq

            # Mask unacquired pixels strictly (raw CT zero-padded where unacquired, spacing NaN)
            ct[:, ~acq] = 0.0
            tissue = tissue & acq
            spacing = np.where(acq & tissue, spacing, np.nan)

            # Normalize normals & tangents
            n_stack = np.stack([nz, ny, nx], axis=0)
            n_stack /= np.maximum(np.linalg.norm(n_stack, axis=0, keepdims=True), 1e-12)
            t_stack = np.stack([tu_z, tu_y, tu_x], axis=0)
            t_stack /= np.maximum(np.linalg.norm(t_stack, axis=0, keepdims=True), 1e-12)

            fixtures.append(
                SubstrateTileFixture(
                    tile_id=f"tile_{pitch_um:.3f}_{cls_name}_{rep:02d}",
                    ground_truth_class=cls_name,
                    has_observable_cavity=obs_cavity,
                    voxel_pitch_um=pitch_um,
                    ct_stack=ct.astype(np.float32),
                    normal_zyx=n_stack.astype(np.float32),
                    tangent_u_zyx=t_stack.astype(np.float32),
                    mask_acquired=acq,
                    mask_valid_interp=valid_interp,
                    mask_tissue=tissue,
                    inter_sheet_spacing_um=spacing.astype(np.float32),
                    has_missing_boundary=has_missing,
                )
            )
    return fixtures


def c1_base_legacy_void_deriv(tile: SubstrateTileFixture) -> dict[str, Any]:
    """C1-Base: Legacy macro-void-first + unmasked smoothed CT intensity derivative classifier.

    Reproduces the documented failure modes:
      - Routes macro-voids first without separating tears/mixed/missing boundaries.
      - Thresholds smoothed CT intensity derivative (assigns near-zero fold-crest labels on intact folds!).
      - Unmasked missing-data boundaries trigger false high intensity derivatives!
    """
    mid = tile.ct_stack.shape[0] // 2
    img = tile.ct_stack[mid].astype(np.float64)
    smooth = ndimage.gaussian_filter(img, sigma=1.5)
    gy, gx = np.gradient(smooth)
    gmag = np.hypot(gy, gx)
    void_frac = float(np.mean(img < 200.0))  # Unmasked: conflates missing padding with cavities!
    high_deriv_frac = float(np.mean(gmag > 75.0))

    if void_frac > 0.20:
        pred = "cavity"
    elif high_deriv_frac > 0.08:
        pred = "fold"  # Triggered mostly by unmasked boundaries/tears, NOT smooth intact folds!
    else:
        pred = "intact"
    return {
        "tile_id": tile.tile_id,
        "predicted_class": pred,
        "observable_cavity": bool(void_frac > 0.20),
        "stencil_valid_frac_pre": 1.0,
        "stencil_valid_frac_post": 1.0,
        "censoring_frac": 0.0,
    }


def _masked_normal_curvature_and_defects(tile: SubstrateTileFixture) -> dict[str, float | bool]:
    """Shared CT-only physical geometry extraction with strictly masked derivative stencils."""
    H, W = tile.mask_acquired.shape
    step_mm = 3.0 / H  # Physical pixel spacing on 3 mm tile
    mid = tile.ct_stack.shape[0] // 2
    ct_mid = tile.ct_stack[mid].astype(np.float64)

    # Support & stencil validity BEFORE and AFTER tile-exclusion rules
    acq_frac = float(np.mean(tile.mask_acquired))
    tissue_frac_of_acq = float(np.mean(tile.mask_tissue[tile.mask_acquired])) if np.any(tile.mask_acquired) else 0.0

    # Strict 3x3 masked derivative stencil: require all 8 neighbors + center valid_interp & tissue
    stencil_valid = ndimage.binary_erosion(tile.mask_valid_interp & tile.mask_acquired, structure=np.ones((3, 3)))
    stencil_tissue = ndimage.binary_erosion(tile.mask_valid_interp & tile.mask_tissue, structure=np.ones((3, 3)))
    stencil_valid_frac = float(np.mean(stencil_valid))
    censoring_frac = float(np.mean(tile.mask_acquired & (~stencil_valid))) / max(acq_frac, 1e-9) if acq_frac > 0 else 1.0

    # 1. Masked physical Weingarten curvature ||dn/ds|| in mm^-1 on stencil_tissue
    n = tile.normal_zyx.astype(np.float64)
    dn_dy = np.zeros_like(n)
    dn_dx = np.zeros_like(n)
    dn_dy[:, 1:-1, :] = (n[:, 2:, :] - n[:, :-2, :]) / (2.0 * step_mm)
    dn_dx[:, :, 1:-1] = (n[:, :, 2:] - n[:, :, :-2]) / (2.0 * step_mm)
    curv_mag = np.sqrt(np.sum(dn_dy**2 + dn_dx**2, axis=0))  # Frobenius norm of shape operator (mm^-1)

    if int(np.sum(stencil_tissue)) >= 16:
        curv_p95 = float(np.percentile(curv_mag[stencil_tissue], 95.0))
        # Turn-back evidence: minimum dot product between normals separated across valid tissue
        n_valid = n[:, stencil_tissue]  # (3, M)
        # Compare extreme normals along principal variation axis (fast O(M))
        n_mean = np.mean(n_valid, axis=1, keepdims=True)
        n_mean /= max(float(np.linalg.norm(n_mean)), 1e-12)
        min_cos_to_mean = float(np.min(np.sum(n_valid * n_mean, axis=0)))
        # Direct pairwise extreme check across columns along valid tissue
        n_dots_min = float(2.0 * (min_cos_to_mean**2) - 1.0)
    else:
        curv_p95 = 0.0
        n_dots_min = 1.0

    # 2. Inter-sheet compression ratio (CT-only)
    valid_sp = tile.inter_sheet_spacing_um[tile.mask_acquired & tile.mask_tissue & np.isfinite(tile.inter_sheet_spacing_um)]
    if valid_sp.size >= 16:
        sp_p10 = float(np.percentile(valid_sp, 10.0))
        sp_med = float(np.median(valid_sp))
        compression_ratio = sp_p10 / max(sp_med, 1e-6)
    else:
        compression_ratio = 1.0

    # 3. Acquired air-void topology: separate cavity (compact/rounded) vs tear (elongated linear fissure)
    # Strictly inside mask_acquired so missing padding is NEVER treated as air!
    air_in_acq = tile.mask_acquired & (ct_mid < 220.0) & (~tile.mask_tissue)
    air_frac_acq = float(np.mean(air_in_acq[tile.mask_acquired])) if np.any(tile.mask_acquired) else 0.0

    obs_cavity = False
    tear_evidence = False
    if int(np.sum(air_in_acq)) >= 12:
        labeled, n_cc = ndimage.label(air_in_acq)
        for cid in range(1, n_cc + 1):
            cc = labeled == cid
            area_px = int(np.sum(cc))
            if area_px < 12:
                continue
            coords = np.argwhere(cc).astype(np.float64)
            # PCA aspect ratio of void component
            cov = np.cov(coords.T) if coords.shape[0] > 2 else np.eye(2)
            evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
            elongation = math.sqrt(float(evals[1] / evals[0]))
            area_mm2 = area_px * (step_mm**2)
            if elongation >= 3.2 and area_mm2 < 1.8:
                tear_evidence = True
            elif area_mm2 >= 0.35:
                obs_cavity = True

    return {
        "acq_frac": acq_frac,
        "tissue_frac_of_acq": tissue_frac_of_acq,
        "stencil_valid_frac": stencil_valid_frac,
        "censoring_frac": censoring_frac,
        "curv_p95_mm_inv": curv_p95,
        "normal_turnback_min_cos": n_dots_min,
        "compression_ratio": compression_ratio,
        "air_frac_acq": air_frac_acq,
        "observable_cavity": obs_cavity,
        "tear_evidence": tear_evidence,
    }


def c1_m1_masked_weingarten_turnback(tile: SubstrateTileFixture) -> dict[str, Any]:
    """C1-M1: Masked Weingarten curvature + inter-sheet compression + turn-back + preserved cavity flag."""
    f = _masked_normal_curvature_and_defects(tile)
    obs_cav = bool(f["observable_cavity"])
    has_fold = bool((f["curv_p95_mm_inv"] >= 1.5 and f["normal_turnback_min_cos"] <= 0.25) or (f["curv_p95_mm_inv"] >= 2.0 and f["compression_ratio"] <= 0.78))
    has_tear = bool(f["tear_evidence"])

    # Insufficient acquired support -> abstain (`unknown`), while STILL preserving observable_cavity!
    if float(f["acq_frac"]) < 0.35 or float(f["stencil_valid_frac"]) < 0.25:
        pred = "unknown"
    elif (has_fold and obs_cav) or (has_fold and has_tear) or (obs_cav and has_tear):
        pred = "mixed"
    elif has_fold:
        pred = "fold"
    elif has_tear:
        pred = "tear"
    elif obs_cav:
        # Preserved even when tissue support is low!
        pred = "cavity"
    else:
        pred = "intact"

    return {
        "tile_id": tile.tile_id,
        "predicted_class": pred,
        "observable_cavity": obs_cav,
        "stencil_valid_frac_pre": round(float(f["stencil_valid_frac"]), 4),
        "stencil_valid_frac_post": round(0.0 if pred == "unknown" else float(f["stencil_valid_frac"]), 4),
        "censoring_frac": round(float(f["censoring_frac"]), 4),
        "curv_p95_mm_inv": round(float(f["curv_p95_mm_inv"]), 3),
        "compression_ratio": round(float(f["compression_ratio"]), 3),
    }


def c1_m2_multiscale_hessian_conflict_aware(tile: SubstrateTileFixture) -> dict[str, Any]:
    """C1-M2: Multi-scale physical normalized-convolution curvature + conflict-aware Dempster-style abstention."""
    f = _masked_normal_curvature_and_defects(tile)
    obs_cav = bool(f["observable_cavity"])
    has_tear = bool(f["tear_evidence"])

    # Normalized multi-scale physical smoothing of normal field (sigma = 0.08 mm) to resist high-freq noise
    H = tile.mask_acquired.shape[0]
    step_mm = 3.0 / H
    sigma_px = 0.08 / step_mm
    m_f = (tile.mask_valid_interp & tile.mask_tissue).astype(np.float64)
    w = ndimage.gaussian_filter(m_f, sigma=sigma_px)
    n_sm = np.zeros_like(tile.normal_zyx, dtype=np.float64)
    for c in range(3):
        n_sm[c] = ndimage.gaussian_filter(tile.normal_zyx[c].astype(np.float64) * m_f, sigma=sigma_px) / np.maximum(w, 1e-6)
    n_sm /= np.maximum(np.linalg.norm(n_sm, axis=0, keepdims=True), 1e-12)

    valid_core = w > 0.75
    dn_dy = np.zeros_like(n_sm)
    dn_dx = np.zeros_like(n_sm)
    dn_dy[:, 1:-1, :] = (n_sm[:, 2:, :] - n_sm[:, :-2, :]) / (2.0 * step_mm)
    dn_dx[:, :, 1:-1] = (n_sm[:, :, 2:] - n_sm[:, :, :-2]) / (2.0 * step_mm)
    curv_sm = np.sqrt(np.sum(dn_dy**2 + dn_dx**2, axis=0))
    curv_ms_p95 = float(np.percentile(curv_sm[valid_core], 95.0)) if int(np.sum(valid_core)) >= 16 else 0.0

    # Continuous belief scores in [0, 1]
    b_fold = float(
        np.clip(
            0.5 * (curv_ms_p95 / 2.2)
            + 0.3 * max(0.0, (0.4 - float(f["normal_turnback_min_cos"])) / 1.2)
            + 0.2 * max(0.0, (0.90 - float(f["compression_ratio"])) / 0.35),
            0.0,
            1.0,
        )
    )
    b_cav = 1.0 if obs_cav else 0.0
    b_tear = 1.0 if has_tear else 0.0

    # Abstain when support is too censored
    if float(f["acq_frac"]) < 0.35 or float(f["stencil_valid_frac"]) < 0.25:
        pred = "unknown"
    elif (b_fold >= 0.55 and b_cav > 0.5) or (b_fold >= 0.55 and b_tear > 0.5) or (b_cav > 0.5 and b_tear > 0.5):
        pred = "mixed"
    elif b_fold >= 0.55:
        pred = "fold"
    elif b_tear > 0.5:
        pred = "tear"
    elif b_cav > 0.5:
        pred = "cavity"
    elif 0.38 <= b_fold < 0.55 and float(f["censoring_frac"]) > 0.35:
        # Conflict/borderline under high censoring -> abstain cleanly
        pred = "unknown"
    else:
        pred = "intact"

    return {
        "tile_id": tile.tile_id,
        "predicted_class": pred,
        "observable_cavity": obs_cav,
        "stencil_valid_frac_pre": round(float(f["stencil_valid_frac"]), 4),
        "stencil_valid_frac_post": round(0.0 if pred == "unknown" else float(f["stencil_valid_frac"]), 4),
        "censoring_frac": round(float(f["censoring_frac"]), 4),
        "fold_belief": round(b_fold, 3),
    }


def evaluate_c1_benchmark(
    fixtures: list[SubstrateTileFixture],
    classifier_fn: Any,
    operator_name: str,
) -> dict[str, Any]:
    """Compute per-class recall, precision, coverage, abstention, censoring, and confusion matrix."""
    y_true = [f.ground_truth_class for f in fixtures]
    outs = [classifier_fn(f) for f in fixtures]
    y_pred = [o["predicted_class"] for o in outs]

    idx_map = {c: i for i, c in enumerate(SUBSTRATE_CLASSES)}
    conf = np.zeros((len(SUBSTRATE_CLASSES), len(SUBSTRATE_CLASSES)), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        conf[idx_map[yt], idx_map[yp]] += 1

    per_class: dict[str, dict[str, Optional[float]]] = {}
    for c in SUBSTRATE_CLASSES:
        i = idx_map[c]
        tp = int(conf[i, i])
        fn = int(np.sum(conf[i, :]) - tp)
        fp = int(np.sum(conf[:, i]) - tp)
        rec = tp / (tp + fn) if (tp + fn) > 0 else None
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        per_class[c] = {
            "recall": round(rec, 4) if rec is not None else None,
            "precision": round(prec, 4) if prec is not None else None,
            "support": int(tp + fn),
        }

    # Check cavity-flag preservation across all ground-truth cavity/mixed tiles
    cav_tiles = [i for i, f in enumerate(fixtures) if f.has_observable_cavity]
    cav_flag_recall = float(np.mean([outs[i]["observable_cavity"] for i in cav_tiles])) if cav_tiles else 0.0
    # Check boundary false-alarm rate on intact tiles with missing-data boundaries
    intact_bnd = [i for i, f in enumerate(fixtures) if f.ground_truth_class == "intact" and f.has_missing_boundary]
    intact_bnd_fp = float(np.mean([y_pred[i] != "intact" for i in intact_bnd])) if intact_bnd else 0.0
    # Clean-boundary interior fold recall (isolates true fold detection from unmasked boundary jump artifacts)
    fold_clean = [i for i, f in enumerate(fixtures) if f.ground_truth_class == "fold" and not f.has_missing_boundary]
    fold_rec_clean = float(np.mean([y_pred[i] == "fold" for i in fold_clean])) if fold_clean else 0.0

    non_unknown_gt = [i for i, yt in enumerate(y_true) if yt != "unknown"]
    coverage = float(np.mean([y_pred[i] != "unknown" for i in non_unknown_gt]))
    return {
        "operator": operator_name,
        "n_tiles": len(fixtures),
        "overall_accuracy": round(float(np.mean([a == b for a, b in zip(y_true, y_pred)])), 4),
        "fold_recall": per_class["fold"]["recall"],
        "fold_recall_clean_boundary": round(fold_rec_clean, 4),
        "fold_precision": per_class["fold"]["precision"],
        "observable_cavity_flag_recall": round(cav_flag_recall, 4),
        "intact_missing_boundary_fp_rate": round(intact_bnd_fp, 4),
        "non_unknown_coverage": round(coverage, 4),
        "mean_stencil_valid_pre": round(float(np.mean([o["stencil_valid_frac_pre"] for o in outs])), 4),
        "mean_stencil_valid_post": round(float(np.mean([o["stencil_valid_frac_post"] for o in outs])), 4),
        "mean_censoring_frac": round(float(np.mean([o["censoring_frac"] for o in outs])), 4),
        "per_class": per_class,
        "confusion_matrix": conf.tolist(),
    }


# =============================================================================
# 7. T10-C2 · Prediction-Dependent Stroke Geometry & Morphology Descriptors
# =============================================================================

MORPHOLOGY_TYPES: tuple[str, ...] = (
    "standard_stroke",
    "tiny_real_mark",
    "thick_truncated_stroke",
    "boundary_fragment",
    "fiber",
    "speck",
    "interface_glint",
    "rim_following",
)
POSITIVE_MORPHOLOGIES: frozenset[str] = frozenset(
    {"standard_stroke", "tiny_real_mark", "thick_truncated_stroke"}
)


@dataclass
class MorphologyComponentFixture:
    """Synthetic frozen-prediction component patch covering all 8 required morphology classes."""

    comp_id: str
    morphology_type: str
    is_positive_signal: bool
    voxel_pitch_um: float
    pixel_step_mm: float
    pred_patch: np.ndarray  # (H, W) float32 in [0, 1]
    mask_acquired: np.ndarray  # (H, W) bool
    c1_cavity_or_tear_mask: Optional[np.ndarray]  # Optional C1 substrate mask (B/D must work if None!)


def build_t10c2_morphology_fixtures(
    seed: int = DEFAULT_SEED,
    pitch_um: float = PITCH_A_UM,
    n_per_type: int = 20,
    patch_hw: tuple[int, int] = (64, 64),
) -> list[MorphologyComponentFixture]:
    """Generate aligned synthetic components spanning all 8 T10-C2 morphologies at native physical scale."""
    rng = np.random.default_rng(seed + int(round(pitch_um * 1000)))
    H, W = patch_hw
    # 3x downsampled native patch: pixel_step_mm = 3 * pitch_um * 1e-3 (~0.026 mm/px -> 1.66 mm field)
    step_mm = 3.0 * pitch_um * 1e-3
    yy = (np.arange(H) - H / 2.0)[:, None] * step_mm
    xx = (np.arange(W) - W / 2.0)[None, :] * step_mm

    fixtures: list[MorphologyComponentFixture] = []
    for mtype in MORPHOLOGY_TYPES:
        for rep in range(n_per_type):
            bg = np.clip(rng.normal(0.05, 0.012, (H, W)), 0.0, 1.0)
            acq = np.ones((H, W), dtype=bool)
            cav_mask = np.zeros((H, W), dtype=bool)
            sig = np.zeros((H, W), dtype=np.float64)

            if mtype == "standard_stroke":
                # Curved or T-branched ribbon, width 0.20-0.36 mm (in 0.15-0.45 mm), length 0.85-1.35 mm
                w_mm = float(rng.uniform(0.20, 0.36))
                half_l = float(rng.uniform(0.45, 0.65))
                curve = 0.08 * np.sin(xx * 3.5)
                dist_main = np.abs(yy - curve)
                in_len = np.abs(xx) <= half_l
                amp = float(rng.uniform(0.45, 0.72))
                # Flat-topped super-Gaussian gives high persistence across thresholds
                sig = np.where(in_len, amp * np.exp(-0.5 * (dist_main / (0.45 * w_mm)) ** 4), 0.0)
                if rep % 2 == 0:
                    # Add a perpendicular stroke branch
                    branch = np.where((yy >= 0.0) & (yy <= 0.40), amp * 0.95 * np.exp(-0.5 * (xx / (0.45 * w_mm)) ** 4), 0.0)
                    sig = np.maximum(sig, branch)

            elif mtype == "tiny_real_mark":
                # Small legitimate mark/serif: width 0.14-0.22 mm, length 0.24-0.42 mm, persistent plateau
                w_mm = float(rng.uniform(0.14, 0.22))
                half_l = float(rng.uniform(0.12, 0.21))
                amp = float(rng.uniform(0.40, 0.65))
                dist_x = np.maximum(np.abs(xx) - half_l, 0.0)
                dist = np.hypot(dist_x, yy)
                sig = amp * np.exp(-0.5 * (dist / (0.50 * w_mm)) ** 4)

            elif mtype == "thick_truncated_stroke":
                # Wide stroke (0.46-0.64 mm) or truncated cleanly against a missing-data boundary
                w_mm = float(rng.uniform(0.46, 0.64))
                amp = float(rng.uniform(0.42, 0.68))
                acq[:, :24] = False  # Cleanly cuts stroke at left boundary
                in_len = (xx >= -0.40) & (xx <= 0.28)
                sig = np.where(in_len, amp * np.exp(-0.5 * (yy / (0.48 * w_mm)) ** 4), 0.0)

            elif mtype == "boundary_fragment":
                # Artifactual bright smear hugging an unacquired boundary edge (narrow strip along cut)
                acq[:, :20] = False
                x_edge = (20 - W / 2.0) * step_mm
                amp = float(rng.uniform(0.55, 0.85))  # High p99 to fool pointwise baseline!
                sig = np.where(
                    (xx >= x_edge) & (xx <= x_edge + 0.09) & (np.abs(yy) <= 0.45),
                    amp * np.exp(-((xx - x_edge) / 0.045)),
                    0.0,
                )

            elif mtype == "fiber":
                # Very thin (<0.09 mm), long straight fiber with weaker peak/steep decay
                w_mm = float(rng.uniform(0.055, 0.088))
                amp = float(rng.uniform(0.45, 0.78))
                sig = amp * np.exp(-0.5 * (yy / (0.42 * w_mm)) ** 2)

            elif mtype == "speck":
                # Tiny bright isotropic dot (diameter < 0.11 mm) with very high peak p99!
                r_mm = float(rng.uniform(0.032, 0.052))
                amp = float(rng.uniform(0.65, 0.92))
                sig = amp * np.exp(-0.5 * ((xx**2 + yy**2) / (r_mm**2)))

            elif mtype == "interface_glint":
                # Razor-thin specular spike (sharp peak, terrible persistence across thresholds, erratic width)
                amp = float(rng.uniform(0.70, 0.95))
                w_var = 0.035 + 0.025 * np.sin(xx * 18.0) ** 2
                sig = np.where(np.abs(xx) <= 0.50, amp * np.exp(-(np.abs(yy) / w_var)), 0.0)

            elif mtype == "rim_following":
                # Bright prediction hugging the perimeter of an observed cavity
                rad_mm = 0.42
                rr = np.hypot(xx, yy)
                cav_mask = rr <= (rad_mm - 0.04)
                amp = float(rng.uniform(0.55, 0.88))
                sig = amp * np.exp(-0.5 * ((rr - rad_mm) / 0.038) ** 2) * (yy > -0.15)

            pred = np.where(acq, np.clip(bg + sig, 0.0, 1.0), np.nan).astype(np.float32)
            fixtures.append(
                MorphologyComponentFixture(
                    comp_id=f"cmp_{pitch_um:.3f}_{mtype}_{rep:02d}",
                    morphology_type=mtype,
                    is_positive_signal=mtype in POSITIVE_MORPHOLOGIES,
                    voxel_pitch_um=pitch_um,
                    pixel_step_mm=step_mm,
                    pred_patch=pred,
                    mask_acquired=acq,
                    c1_cavity_or_tear_mask=cav_mask,
                )
            )
    return fixtures


def _extract_morphology_descriptors(
    fix: MorphologyComponentFixture,
    use_c1_features: bool = True,
    base_thresh: float = FROZEN_LANE_CUTOFF,
) -> dict[str, Any]:
    """Compute physical connected length, skeleton width, branching, persistence, and support flags."""
    valid = fix.mask_acquired & np.isfinite(fix.pred_patch)
    vals = np.where(valid, fix.pred_patch.astype(np.float64), 0.0)
    step = fix.pixel_step_mm

    # Connected component above frozen cutoff
    fg = valid & (vals >= base_thresh)
    labeled, n_cc = ndimage.label(fg)
    if n_cc == 0:
        return {
            "p99": float(np.percentile(vals[valid], 99.0)) if np.any(valid) else 0.0,
            "area_mm2": 0.0,
            "connected_length_mm": 0.0,
            "skeleton_width_med_mm": 0.0,
            "width_cv": 1.0,
            "branch_points": 0,
            "persistence_integral": 0.0,
            "superlevel_lifespan": 0.0,
            "truncated_at_boundary": False,
            "boundary_contact_frac": 0.0,
            "rim_contact_frac": None,
            "support_flag": "abstain_no_component_above_cutoff",
        }

    # Select largest connected component
    sizes = ndimage.sum(fg, labeled, index=np.arange(1, n_cc + 1))
    main_cc = labeled == (int(np.argmax(sizes)) + 1)
    area_px = int(np.sum(main_cc))
    area_mm2 = area_px * (step**2)
    p99 = float(np.percentile(vals[main_cc], 99.0))

    # Distance transform for physical width (2 * local medial radius)
    edt = ndimage.distance_transform_edt(main_cc) * step  # mm
    # Medial ridge approximation (local maxima of distance transform inside component)
    local_max = (edt >= ndimage.maximum_filter(edt, size=3) - 1e-9) & main_cc & (edt > 0)
    if int(np.sum(local_max)) < 2:
        local_max = main_cc
    radii_mm = edt[local_max]
    width_med_mm = float(2.0 * np.median(radii_mm))
    width_cv = float(np.std(radii_mm) / max(np.mean(radii_mm), 1e-6))

    # Connected physical length: PCA major span + area/width check
    coords_mm = np.argwhere(main_cc).astype(np.float64) * step
    if coords_mm.shape[0] >= 3:
        centered = coords_mm - np.mean(coords_mm, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vt[0]
        span_mm = float(np.max(proj) - np.min(proj)) + step
    else:
        span_mm = step
    # Branching: count medial-ridge pixels with >=3 neighbors in 3x3 after thinning approximation
    nbr_count = ndimage.convolve(local_max.astype(np.int32), np.ones((3, 3), dtype=np.int32), mode="constant") - 1
    branch_points = int(np.sum(local_max & (nbr_count >= 3)))

    # Multi-threshold persistence across 7 levels from 0.16 to 0.52 (area retention ratio)
    thresholds = np.linspace(base_thresh, 0.52, 7)
    retentions = [float(np.sum(main_cc & (vals >= t))) / max(area_px, 1) for t in thresholds]
    persistence_integral = float(np.mean(retentions))
    # 0D superlevel prominence/lifespan (fraction of peak height where >=40% of footprint remains)
    peak_val = float(np.max(vals[main_cc]))
    half_peak_area_frac = float(np.sum(main_cc & (vals >= 0.55 * peak_val))) / max(area_px, 1)
    superlevel_lifespan = float((peak_val - base_thresh) * half_peak_area_frac)

    # Boundary contact (missing data border)
    unacq_dil = ndimage.binary_dilation(~valid, iterations=2)
    bnd_contact_frac = float(np.sum(main_cc & unacq_dil)) / max(area_px, 1)
    truncated = bool(bnd_contact_frac >= 0.12)

    # Optional C1 rim-following feature (gracefully None when C1 missing!)
    rim_contact_frac: Optional[float] = None
    if use_c1_features and fix.c1_cavity_or_tear_mask is not None:
        cav_dil = ndimage.binary_dilation(fix.c1_cavity_or_tear_mask, iterations=3)
        rim_contact_frac = float(np.sum(main_cc & cav_dil)) / max(area_px, 1)

    support_flag = "full_support"
    if truncated and bnd_contact_frac > 0.65:
        support_flag = "boundary_hugging_low_support"
    elif truncated:
        support_flag = "truncated_at_boundary"
    elif rim_contact_frac is not None and rim_contact_frac > 0.55:
        support_flag = "rim_adjacent_caution"

    return {
        "p99": round(p99, 4),
        "area_mm2": round(area_mm2, 5),
        "connected_length_mm": round(span_mm, 4),
        "skeleton_width_med_mm": round(width_med_mm, 4),
        "in_exploratory_015_045mm_band": bool(0.15 <= width_med_mm <= 0.45),
        "width_cv": round(width_cv, 4),
        "branch_points": branch_points,
        "persistence_integral": round(persistence_integral, 4),
        "superlevel_lifespan": round(superlevel_lifespan, 4),
        "truncated_at_boundary": truncated,
        "boundary_contact_frac": round(bnd_contact_frac, 4),
        "rim_contact_frac": round(rim_contact_frac, 4) if rim_contact_frac is not None else None,
        "support_flag": support_flag,
    }


def c2_score_component(
    fix: MorphologyComponentFixture,
    operator: Literal["C2_Base_PointwiseP99", "C2_M1_SkeletonPersistence", "C2_M2_BarcodeRibbon"],
    use_c1_features: bool = True,
) -> dict[str, Any]:
    """Score a component with C2-Base, C2-M1, or C2-M2 (non-veto priority + explicit abstention flag)."""
    desc = _extract_morphology_descriptors(fix, use_c1_features=use_c1_features)
    abstain = False

    if operator == "C2_Base_PointwiseP99":
        score = float(desc["p99"])
    elif operator == "C2_M1_SkeletonPersistence":
        w = float(desc["skeleton_width_med_mm"])
        length = float(desc["connected_length_mm"])
        pers = float(desc["persistence_integral"])
        # Exploratory physical width preference (soft, never hard-vetoing tiny or thick strokes!)
        w_factor = 1.0 if 0.13 <= w <= 0.68 else (0.35 if w >= 0.095 else 0.12)
        # Connected length factor: gently down-weights isolated specks (<0.14 mm) without killing tiny marks (0.20+ mm)
        l_factor = float(np.clip((length - 0.08) / 0.16, 0.15, 1.0))
        bnd_pen = 0.25 if float(desc["boundary_contact_frac"]) > 0.60 else 1.0
        rim_pen = 0.30 if (desc["rim_contact_frac"] is not None and float(desc["rim_contact_frac"]) > 0.55) else 1.0
        score = pers * w_factor * l_factor * bnd_pen * rim_pen
    else:
        # C2-M2: 0D superlevel lifespan + ribbon width uniformity + truncated-stroke rescue + abstention
        w = float(desc["skeleton_width_med_mm"])
        length = float(desc["connected_length_mm"])
        lifespan = float(desc["superlevel_lifespan"])
        pers = float(desc["persistence_integral"])
        w_cv = float(desc["width_cv"])
        # Uniform ribbon factor penalizes spiky interface glints and erratic rims
        unif = float(np.exp(-0.8 * max(w_cv - 0.35, 0.0)))
        # Width support: favors >=0.125 mm strokes/marks (exploratory 0.15-0.45 mm peak, smooth plateau up to 0.70 mm for thick strokes)
        if 0.13 <= w <= 0.70:
            w_factor = 1.0
        elif w >= 0.10:
            w_factor = 0.40
        else:
            w_factor = 0.08
        # Truncated-stroke rescue: if truncated at boundary with stroke-like width (not thin boundary smear), preserve length score
        if desc["truncated_at_boundary"] and w >= 0.22 and float(desc["boundary_contact_frac"]) < 0.55:
            l_factor = 1.0
        else:
            l_factor = float(np.clip((length - 0.10) / 0.14, 0.10, 1.0))
        bnd_pen = 0.15 if float(desc["boundary_contact_frac"]) > 0.58 else 1.0
        rim_pen = 0.20 if (desc["rim_contact_frac"] is not None and float(desc["rim_contact_frac"]) > 0.55) else 1.0
        score = (0.55 * pers + 0.45 * min(lifespan / 0.35, 1.0)) * unif * w_factor * l_factor * bnd_pen * rim_pen
        # Abstain when boundary contact is ambiguous (moderate overlap + conflicting width)
        if 0.45 <= float(desc["boundary_contact_frac"]) <= 0.65:
            abstain = True

    return {
        "comp_id": fix.comp_id,
        "morphology_type": fix.morphology_type,
        "is_positive": fix.is_positive_signal,
        "score": round(score, 5),
        "abstain": abstain,
        "descriptors": desc,
    }


def evaluate_c2_matched_recall_and_budget(
    fixtures: list[MorphologyComponentFixture],
    operator: Literal["C2_Base_PointwiseP99", "C2_M1_SkeletonPersistence", "C2_M2_BarcodeRibbon"],
    target_recall: float = 0.90,
    review_budget_min: float = 30.0,
    sec_per_item: float = 25.0,
    extra_sec_abstain: float = 15.0,
    use_c1_features: bool = True,
) -> dict[str, Any]:
    """Compare C2 operators at matched positive recall AND matched review-time budget."""
    scored = [c2_score_component(f, operator, use_c1_features=use_c1_features) for f in fixtures]
    scored.sort(key=lambda d: (-d["score"], d["comp_id"]))

    total_pos = sum(1 for d in scored if d["is_positive"])
    target_pos_hits = int(math.ceil(target_recall * total_pos))

    # 1. Matched-recall operating point: how many total items & minutes needed to hit target_recall?
    pos_seen = 0
    items_for_recall = 0
    sec_for_recall = 0.0
    for d in scored:
        items_for_recall += 1
        sec_for_recall += sec_per_item + (extra_sec_abstain if d["abstain"] else 0.0)
        if d["is_positive"]:
            pos_seen += 1
            if pos_seen >= target_pos_hits:
                break
    fp_at_recall = items_for_recall - pos_seen
    prec_at_recall = pos_seen / max(items_for_recall, 1)

    # 2. Matched review-time budget operating point (e.g. 30 minutes)
    budget_sec = review_budget_min * 60.0
    spent = 0.0
    reviewed: list[dict[str, Any]] = []
    for d in scored:
        cost = sec_per_item + (extra_sec_abstain if d["abstain"] else 0.0)
        if spent + cost <= budget_sec:
            spent += cost
            reviewed.append(d)
    pos_in_budget = sum(1 for d in reviewed if d["is_positive"])
    recall_at_budget = pos_in_budget / max(total_pos, 1)

    # Subtype recall at matched budget (safeguards for tiny marks & thick/truncated strokes!)
    subtype_recall: dict[str, float] = {}
    for st in ("standard_stroke", "tiny_real_mark", "thick_truncated_stroke"):
        tot_st = sum(1 for d in scored if d["morphology_type"] == st)
        hit_st = sum(1 for d in reviewed if d["morphology_type"] == st)
        subtype_recall[st] = round(hit_st / max(tot_st, 1), 4)

    # Artifact rejection rate at matched budget
    art_reviewed = sum(1 for d in reviewed if not d["is_positive"])
    tot_art = len(scored) - total_pos
    art_fp_rate = art_reviewed / max(tot_art, 1)

    return {
        "operator": operator,
        "use_c1_features": use_c1_features,
        "n_components": len(scored),
        "n_positives": total_pos,
        "target_recall": target_recall,
        "items_needed_for_target_recall": items_for_recall,
        "review_minutes_for_target_recall": round(sec_for_recall / 60.0, 2),
        "precision_at_target_recall": round(prec_at_recall, 4),
        "false_positives_at_target_recall": fp_at_recall,
        "review_budget_min": review_budget_min,
        "recall_at_matched_budget": round(recall_at_budget, 4),
        "artifact_fp_rate_at_matched_budget": round(art_fp_rate, 4),
        "subtype_recall_at_matched_budget": subtype_recall,
        "abstention_count": sum(1 for d in scored if d["abstain"]),
    }


# =============================================================================
# 8. Experimental Hygiene: Partitioning, Physical Grouping & Embargo Verifier
# =============================================================================

@dataclass(frozen=True)
class PartitionBlock:
    block_id: str
    physical_event_group_id: str
    partition: Literal["development", "calibration", "acceptance", "excluded_training"]
    scan_pitch_um: float
    bbox_xy_vox: tuple[int, int, int, int]  # (y0, y1, x0, x1) at scale-0
    halo_vox: int
    label_status: Literal["verified_pos", "small_trunc_pos", "parallel_stroke_pos", "verified_ink_free_artifact", "unknown"]
    is_historical_exposed: bool = False


def verify_partition_and_embargo(
    blocks: Sequence[PartitionBlock],
    largest_xy_patch_vox: int = 256,
) -> dict[str, Any]:
    """Verify leakage-free partitioning, physical-event grouping, historical exclusions, and scale-0 XY embargo."""
    min_embargo = max(256, largest_xy_patch_vox)
    violations: list[str] = []

    # 1. Excluded legacy overlapping CT pair must never appear in calibration or acceptance
    for b in blocks:
        if b.block_id in EXCLUDED_HISTORICAL_PAIR_IDS and b.partition in ("calibration", "acceptance"):
            violations.append(f"excluded_historical_pair_leaked:{b.block_id}")
        if b.is_historical_exposed and b.partition != "development":
            violations.append(f"historical_exposed_outside_dev:{b.block_id}")

    # 2. Physical event group must NEVER span multiple partitions
    group_parts: dict[str, set[str]] = {}
    for b in blocks:
        group_parts.setdefault(b.physical_event_group_id, set()).add(b.partition)
    for gid, parts in group_parts.items():
        if len(parts) > 1:
            violations.append(f"physical_group_split_across_partitions:{gid}:{sorted(parts)}")

    # 3. Scale-0 XY embargo against all excluded_training footprints (accounting for footprints + halos)
    train_blocks = [b for b in blocks if b.partition == "excluded_training"]
    eval_blocks = [b for b in blocks if b.partition in ("development", "calibration", "acceptance")]
    for eb in eval_blocks:
        ey0, ey1, ex0, ex1 = eb.bbox_xy_vox
        for tb in train_blocks:
            if eb.scan_pitch_um != tb.scan_pitch_um:
                continue
            ty0, ty1, tx0, tx1 = tb.bbox_xy_vox
            req_gap = min_embargo + eb.halo_vox + tb.halo_vox
            dy = max(0, max(ey0 - ty1, ty0 - ey1))
            dx = max(0, max(ex0 - tx1, tx0 - ex1))
            chebyshev_gap = max(dy, dx)
            if chebyshev_gap < req_gap:
                violations.append(
                    f"embargo_violation:{eb.block_id}_near_{tb.block_id}:gap={chebyshev_gap}<req={req_gap}"
                )

    # 4. Verify required validation strata in acceptance partition & ensure unknown stays unknown
    acc_blocks = [b for b in blocks if b.partition == "acceptance"]
    acc_strata = {b.label_status for b in acc_blocks}
    required_strata = {"verified_pos", "small_trunc_pos", "parallel_stroke_pos", "verified_ink_free_artifact"}
    missing_strata = sorted(required_strata - acc_strata)
    if missing_strata:
        violations.append(f"acceptance_missing_required_strata:{missing_strata}")

    return {
        "valid": len(violations) == 0,
        "min_embargo_vox": min_embargo,
        "n_blocks": len(blocks),
        "n_acceptance_blocks": len(acc_blocks),
        "unknown_count_preserved": sum(1 for b in blocks if b.label_status == "unknown"),
        "violations": violations,
    }


# =============================================================================
# 9. Streaming Runtime, Memory & Byte-I/O Benchmark Harness (10 GB Target)
# =============================================================================

def _collect_process_peak_rss_kb() -> tuple[int, bool]:
    """Return `(peak_rss_kib, succeeded)` using POSIX `resource` or 64-bit-safe Windows `ctypes`."""
    if resource is not None:
        return max(1, int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), True
    try:
        import ctypes
        from ctypes import wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetCurrentProcess.argtypes = []
        hproc = k32.GetCurrentProcess()
        for dll, fn_name in ((ctypes.windll.psapi, "GetProcessMemoryInfo"), (k32, "K32GetProcessMemoryInfo")):
            fn = getattr(dll, fn_name, None)
            if fn is None:
                continue
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if fn(hproc, ctypes.byref(pmc), pmc.cb):
                return max(1, int(pmc.PeakWorkingSetSize // 1024)), True
    except Exception:
        pass
    return -1, False


def run_streaming_resource_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Measure actual CPU streaming runtime, peak heap (tracemalloc), RSS, and byte I/O across T10-A & T10-C."""
    tracemalloc.start()
    t0 = time.perf_counter()
    bytes_read = 0
    io_s_sim = 0.0
    sync_s_sim = 0.0

    # Stream 11 T10-A1 probes + 1 A2 corridor + 1 A3 surface + 5 A4 phase runs + 96 C1 tiles + 160 C2 components
    t_a1_0 = time.perf_counter()
    ref, a1_fix = build_t10a1_fixtures(seed=seed, pitch_um=PITCH_A_UM)
    for f in a1_fix:
        bytes_read += int(f.volume.nbytes + f.acquired_mask.nbytes)
        t_io = time.perf_counter()
        _ = f.volume.copy()  # simulated chunk buffer read
        io_s_sim += time.perf_counter() - t_io
        _ = a1_m1_structure_tensor_triage(f, ref, seed=seed)
        _ = a1_m2_spectral_bayesian_triage(f, ref)
    t_a1 = time.perf_counter() - t_a1_0

    t_a2_0 = time.perf_counter()
    guide = make_synthetic_corridor_band(seed=seed, pitch_um=PITCH_A_UM)
    bytes_read += int(guide.guide_xy_vox.nbytes + guide.true_sheet_xy_vox.nbytes)
    _ = a2_legacy_cap14(guide)
    _ = a2_m1_contiguous_two_row(guide)
    _ = a2_m2_minimax_gap_adaptive(guide)
    t_a2 = time.perf_counter() - t_a2_0

    t_a3_0 = time.perf_counter()
    surfs = make_synthetic_continuity_surfaces(seed=seed, pitch_um=PITCH_A_UM)
    for s in surfs.values():
        bytes_read += int(s.pos_zyx_vox.nbytes + s.normal_zyx.nbytes)
        _ = a3_m1_arc_jacobian_window(s)
        _ = a3_m2_geodesic_topology_continuity(s)
    t_a3 = time.perf_counter() - t_a3_0

    t_a4_0 = time.perf_counter()
    runs, boxes = build_t10a4_phase_factorial(seed=seed, pitch_um=PITCH_A_UM)
    common = np.logical_and.reduce([r.valid_mask for r in runs.values()])
    for r in runs.values():
        bytes_read += int(r.pred_score.nbytes + r.surface_offset_um.nbytes)
    _ = a4_m2_boundary_stratified_bootstrap(runs["orig_fixed"], runs["half_xy_fixed"], common, boxes, seed=seed)
    t_a4 = time.perf_counter() - t_a4_0

    t_c1_0 = time.perf_counter()
    c1_fix = build_t10c1_substrate_fixtures(seed=seed, pitch_um=PITCH_A_UM, n_per_class=16)
    for tile in c1_fix:
        bytes_read += int(tile.ct_stack.nbytes + tile.normal_zyx.nbytes)
    _ = evaluate_c1_benchmark(c1_fix, c1_m1_masked_weingarten_turnback, "C1_M1")
    _ = evaluate_c1_benchmark(c1_fix, c1_m2_multiscale_hessian_conflict_aware, "C1_M2")
    t_c1 = time.perf_counter() - t_c1_0

    t_c2_0 = time.perf_counter()
    c2_fix = build_t10c2_morphology_fixtures(seed=seed, pitch_um=PITCH_A_UM, n_per_type=20)
    for comp in c2_fix:
        bytes_read += int(comp.pred_patch.nbytes)
    _ = evaluate_c2_matched_recall_and_budget(c2_fix, "C2_M1_SkeletonPersistence")
    _ = evaluate_c2_matched_recall_and_budget(c2_fix, "C2_M2_BarcodeRibbon")
    t_c2 = time.perf_counter() - t_c2_0

    t_sync = time.perf_counter()
    _ = make_tiny_round10_v1_example()
    sync_s_sim += time.perf_counter() - t_sync

    total_wall_s = time.perf_counter() - t0
    current_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_kb, rss_ok = _collect_process_peak_rss_kb()
    rss_mb = round(rss_kb / 1024.0, 2) if rss_ok else None

    return {
        "measurement_type": "MEASURED_LOCAL_CPU_STREAMING_SYNTHETIC",
        "seed": seed,
        "total_wall_s": round(total_wall_s, 4),
        "stage_wall_s": {
            "T10_A1_triage_11probes": round(t_a1, 4),
            "T10_A2_corridor_3planners": round(t_a2, 4),
            "T10_A3_continuity_2surfaces": round(t_a3, 4),
            "T10_A4_phase_audit": round(t_a4, 4),
            "T10_C1_substrate_96tiles": round(t_c1, 4),
            "T10_C2_morphology_160comps": round(t_c2, 4),
        },
        "io_copy_s": round(io_s_sim, 5),
        "sync_serialize_s": round(sync_s_sim, 5),
        "bytes_streamed_mb": round(bytes_read / (1024.0**2), 3),
        "peak_python_heap_mb": round(peak_b / (1024.0**2), 3),
        "process_max_rss_mb": rss_mb,
        "rss_collection_succeeded": bool(rss_ok),
        "within_10gb_budget": bool(rss_ok and rss_mb is not None and rss_mb < 10240.0),
        "actual_cloud_cu": 0.0,
        "yield_per_actual_cloud_cu": None,
        "null_reason_cloud_cu": "local_run_zero_actual_cloud_cu_undefined",
    }


def run_full_tournament(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Execute the complete deterministic Round 10B tournament on local synthetic fixtures (seed=42)."""
    results: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "data_scope": "LOCAL_SYNTHETIC_FIXTURES_ONLY",
        "round10_v1_example": make_tiny_round10_v1_example(),
    }

    # --- T10-A1 across both pitches ---
    t10a1_out: dict[str, Any] = {}
    for pitch in SUPPORTED_PITCHES_UM:
        ref, fixtures = build_t10a1_fixtures(seed=seed, pitch_um=pitch)
        rows = []
        for f in fixtures:
            d_raw = a1_legacy_raw_triage(f, ref)
            d_base = a1_base_sanitized_triage(f, ref)
            d_m1 = a1_m1_structure_tensor_triage(f, ref, seed=seed)
            d_m2 = a1_m2_spectral_bayesian_triage(f, ref)
            rows.append(
                {
                    "fixture": f.name,
                    "gt_state": f.ground_truth_state,
                    "is_usable": f.is_usable_sheet,
                    "is_invalid": f.is_confirmed_invalid,
                    "legacy_raw": dataclasses.asdict(d_raw),
                    "base_sanitized": dataclasses.asdict(d_base),
                    "m1_structure_tensor": dataclasses.asdict(d_m1),
                    "m2_spectral_bayes": dataclasses.asdict(d_m2),
                }
            )
        t10a1_out[f"pitch_{pitch:.3f}um"] = rows
    results["T10_A1"] = t10a1_out

    # --- T10-A2 corridor comparison + defect taxonomy ---
    t10a2_scenarios = []
    for scenario, b_xy in (
        ("none", 36),
        ("corrugated", 30),
        ("radial_exit", 36),
        ("cavity", 36),
        ("fold", 36),
        ("track_switch", 36),
    ):
        g = make_synthetic_corridor_band(seed=seed, pitch_um=PITCH_A_UM, defect_type=scenario)  # type: ignore[arg-type]
        t10a2_scenarios.append(
            {
                "scenario": scenario,
                "budget_xy": b_xy,
                "legacy_cap14": a2_legacy_cap14(g, budget_xy=b_xy),
                "uncapped_ref": a2_uncapped_reference(g),
                "m1_two_row": a2_m1_contiguous_two_row(g, budget_xy=b_xy, spend_dedup_savings=True),
                "m1_two_row_no_respend": a2_m1_contiguous_two_row(g, budget_xy=b_xy, spend_dedup_savings=False),
                "m2_minimax_adaptive": a2_m2_minimax_gap_adaptive(g, budget_xy=b_xy, moving_aperture=True),
                "m2_minimax_fixed_ap": a2_m2_minimax_gap_adaptive(g, budget_xy=b_xy, moving_aperture=False),
            }
        )
    results["T10_A2"] = t10a2_scenarios

    # --- T10-A3 continuity metrology across both pitches ---
    t10a3_out: dict[str, Any] = {}
    for pitch in SUPPORTED_PITCHES_UM:
        surfs = make_synthetic_continuity_surfaces(seed=seed, pitch_um=pitch)
        t10a3_out[f"pitch_{pitch:.3f}um"] = {
            sname: {
                "base_pointwise": a3_base_pointwise_run(s),
                "m1_arc_jacobian": a3_m1_arc_jacobian_window(s),
                "m2_geodesic_topology": a3_m2_geodesic_topology_continuity(s),
            }
            for sname, s in surfs.items()
        }
    results["T10_A3"] = t10a3_out

    # --- T10-A4 lattice phase stability factorial ---
    runs, boxes = build_t10a4_phase_factorial(seed=seed, pitch_um=PITCH_A_UM, inject_seam_artifact=True)
    common_all = np.logical_and.reduce([r.valid_mask for r in runs.values()])
    pairs = [
        ("orig_fixed", "half_xy_fixed"),
        ("orig_expanded", "half_xy_expanded"),
        ("orig_fixed", "orig_expanded"),
        ("orig_fixed", "axial_half_fixed"),
    ]
    t10a4_out = []
    for a_k, b_k in pairs:
        t10a4_out.append(
            {
                "pair": f"{a_k}_vs_{b_k}",
                "base_corr_only": a4_base_correlation_only(runs[a_k], runs[b_k]),
                "m1_seam_audit": a4_m1_phase_asserted_seam_audit(runs[a_k], runs[b_k], common_all, boxes),
                "m2_bootstrap_seam": a4_m2_boundary_stratified_bootstrap(runs[a_k], runs[b_k], common_all, boxes, seed=seed),
            }
        )
    results["T10_A4"] = t10a4_out

    # --- T10-A5 cost accounting & shadow skip bound (including historical 0/389 clustered panel!) ---
    ledger_clustered_389 = AcquisitionLedger(
        run_label="local_synthetic_8band_with_1failure_and_389_clustered_shadow",
        is_local_run=True,
        n_cubes_succeeded=252,  # 7 bands x 36 cubes
        n_cubes_failed=36,      # 1 band acquisition failure -> 0 yield!
        n_probes=64,            # 8 bands x 8 probes
        n_retries=14,
        n_shadow_skipped_candidates=42,
        stable_run_mm_per_band=[31.4, 29.8, 33.1, 28.5, 30.2, 32.0, 27.6, 0.0],  # 8th band failed -> 0.0
        unique_stable_cm2_per_band=[1.82, 1.73, 1.92, 1.65, 1.75, 1.86, 1.60, 0.0],
        probe_s=18.4,
        inference_s=142.0,
        failure_s=21.5,
        retry_s=12.6,
        io_s=29.8,
        sync_s=8.2,
        shadow_eval_s=4.5,
        io_gb=48.6,
        n_usable_trials_total=389,
        n_independent_clusters=12,
        k_usable_shadow_discarded=0,
        actual_cloud_cu=0.0,
    )
    results["T10_A5"] = {
        "base_naive": a5_base_naive_cost_and_bound(ledger_clustered_389),
        "m1_full_ledger_cluster_cp": a5_m1_full_ledger_cluster_cp(ledger_clustered_389),
        "m2_full_ledger_kish_bayes": a5_m2_full_ledger_kish_bayesian(ledger_clustered_389),
    }

    # --- T10-C1 substrate classification across both pitches ---
    t10c1_out: dict[str, Any] = {}
    for pitch in SUPPORTED_PITCHES_UM:
        c1_fix = build_t10c1_substrate_fixtures(seed=seed, pitch_um=pitch, n_per_class=16)
        t10c1_out[f"pitch_{pitch:.3f}um"] = {
            "base_legacy": evaluate_c1_benchmark(c1_fix, c1_base_legacy_void_deriv, "C1_Base_LegacyVoidDeriv"),
            "m1_masked_weingarten": evaluate_c1_benchmark(c1_fix, c1_m1_masked_weingarten_turnback, "C1_M1_MaskedWeingarten"),
            "m2_multiscale_conflict": evaluate_c1_benchmark(
                c1_fix, c1_m2_multiscale_hessian_conflict_aware, "C1_M2_MultiScaleConflict"
            ),
        }
    results["T10_C1"] = t10c1_out

    # --- T10-C2 stroke geometry across both pitches (with & without optional C1 features) ---
    t10c2_out: dict[str, Any] = {}
    for pitch in SUPPORTED_PITCHES_UM:
        c2_fix = build_t10c2_morphology_fixtures(seed=seed, pitch_um=pitch, n_per_type=20)
        t10c2_out[f"pitch_{pitch:.3f}um"] = {
            "base_p99": evaluate_c2_matched_recall_and_budget(c2_fix, "C2_Base_PointwiseP99", use_c1_features=True),
            "m1_skeleton_with_c1": evaluate_c2_matched_recall_and_budget(
                c2_fix, "C2_M1_SkeletonPersistence", use_c1_features=True
            ),
            "m1_skeleton_no_c1": evaluate_c2_matched_recall_and_budget(
                c2_fix, "C2_M1_SkeletonPersistence", use_c1_features=False
            ),
            "m2_barcode_with_c1": evaluate_c2_matched_recall_and_budget(
                c2_fix, "C2_M2_BarcodeRibbon", use_c1_features=True
            ),
            "m2_barcode_no_c1": evaluate_c2_matched_recall_and_budget(
                c2_fix, "C2_M2_BarcodeRibbon", use_c1_features=False
            ),
        }
    results["T10_C2"] = t10c2_out

    # --- Streaming Resource Benchmark ---
    results["streaming_benchmark"] = run_streaming_resource_benchmark(seed=seed)
    return results


if __name__ == "__main__":
    out = run_full_tournament(seed=DEFAULT_SEED)
    print(json.dumps(out["streaming_benchmark"], indent=2))
