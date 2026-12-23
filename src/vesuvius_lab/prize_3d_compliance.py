"""3D Ink Detection Prize compliance: 13-scroll top-1/3 Z holdout, 2.5 mm crop limit, and provenance auditing.

All 13 Grand Prize 8-9 um scroll dimensions below were cross-verified directly against live
anonymous S3 OME-Zarr headers (`s3://vesuvius-challenge-open-data/`) and match both
ElaiWK/villa (`reserved_regions_catalog.json`) and Grudgeboy/incrop-3d-ink (`reserved_bounds.json`)
to the exact voxel (`reserved_z_start = (2 * z_total) // 3`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Literal, Mapping, Sequence

MAX_CROP_SIDE_UM: float = 2500.0

Severity = Literal["PASS", "WARN", "FAIL"]


@dataclass(frozen=True)
class ReservedScrollSpec:
    """Authoritative shape and upper-Z holdout bound for one Grand Prize 8-9 um scroll."""

    scroll: str
    volume_id: str
    zarr_name: str
    shape_zyx: tuple[int, int, int]
    voxel_um: float
    alt_volumes: Mapping[str, tuple[int, float, int]] = field(default_factory=dict)

    @property
    def z_total(self) -> int:
        return int(self.shape_zyx[0])

    @property
    def reserved_z_start(self) -> int:
        return (2 * self.z_total) // 3

    def reserved_start_for_volume(self, volume_id: str | None = None) -> tuple[int, int, float]:
        """Return `(reserved_z_start, z_total, voxel_um)` for `volume_id`, or conservative scroll floor."""
        if volume_id:
            vid = str(volume_id).strip()
            if vid == self.volume_id or vid in self.zarr_name:
                return self.reserved_z_start, self.z_total, self.voxel_um
            for alt_id, (alt_z, alt_um, alt_start) in self.alt_volumes.items():
                if vid == alt_id or alt_id in vid:
                    return int(alt_start), int(alt_z), float(alt_um)
        # Conservative fail-safe across primary + same-resolution alternate reconstructions.
        same_res_starts = [self.reserved_z_start]
        for _, (alt_z, alt_um, alt_start) in self.alt_volumes.items():
            if abs(alt_um - self.voxel_um) <= 1.0:
                same_res_starts.append(int(alt_start))
        return min(same_res_starts), self.z_total, self.voxel_um


@dataclass(frozen=True)
class ComplianceFinding:
    """Single deterministic compliance finding."""

    compliant: bool
    severity: Severity
    code: str
    label: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RESERVED_3D_INK_SCROLLS: tuple[ReservedScrollSpec, ...] = (
    ReservedScrollSpec(
        scroll="PHerc0125",
        volume_id="20250821151825",
        zarr_name="20250821151825-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(20840, 8387, 8387),
        voxel_um=9.362,
        alt_volumes={"20261202110721": (20976, 9.362, (2 * 20976) // 3)},
    ),
    ReservedScrollSpec(
        scroll="PHerc0191",
        volume_id="20250821151635",
        zarr_name="20250821151635-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(18977, 8387, 8387),
        voxel_um=9.362,
    ),
    ReservedScrollSpec(
        scroll="PHerc0211",
        volume_id="20250821151803",
        zarr_name="20250821151803-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(19416, 7948, 7948),
        voxel_um=9.362,
    ),
    ReservedScrollSpec(
        scroll="PHerc0257",
        volume_id="20250821151750",
        zarr_name="20250821151750-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(18872, 8388, 8388),
        voxel_um=9.362,
    ),
    ReservedScrollSpec(
        scroll="PHerc0268",
        volume_id="20251110183117",
        zarr_name="20251110183117-8.640um-1.2m-116keV-masked.zarr",
        shape_zyx=(14833, 12145, 12145),
        voxel_um=8.640,
    ),
    ReservedScrollSpec(
        scroll="PHerc0358",
        volume_id="20250821151737",
        zarr_name="20250821151737-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(14744, 7783, 7783),
        voxel_um=9.362,
    ),
    ReservedScrollSpec(
        scroll="PHerc0800",
        volume_id="20250521135224",
        zarr_name="20250521135224-8.640um-1.2m-116keV-masked.zarr",
        shape_zyx=(24298, 9867, 9867),
        voxel_um=8.640,
    ),
    ReservedScrollSpec(
        scroll="PHerc0813",
        volume_id="20250821151723",
        zarr_name="20250821151723-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(16993, 7947, 7947),
        voxel_um=9.362,
    ),
    ReservedScrollSpec(
        scroll="PHerc0826",
        volume_id="20250821151701",
        zarr_name="20250821151701-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(16920, 8169, 8169),
        voxel_um=9.362,
    ),
    ReservedScrollSpec(
        scroll="PHerc1203",
        volume_id="20250820131727",
        zarr_name="20250820131727-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(18977, 6844, 6844),
        voxel_um=9.362,
        alt_volumes={"20260319130212": (15137, 2.403, (2 * 15137) // 3)},
    ),
    ReservedScrollSpec(
        scroll="PHerc1218",
        volume_id="20250521120456",
        zarr_name="20250521120456-8.640um-1.2m-116keV-masked.zarr",
        shape_zyx=(23247, 7593, 7593),
        voxel_um=8.640,
    ),
    ReservedScrollSpec(
        scroll="PHerc1447",
        volume_id="20250521151220",
        zarr_name="20250521151220-8.640um-1.2m-116keV-masked.zarr",
        shape_zyx=(24297, 8343, 8343),
        voxel_um=8.640,
    ),
    ReservedScrollSpec(
        scroll="PHerc1545",
        volume_id="20250821151648",
        zarr_name="20250821151648-9.362um-1.2m-113keV-masked.zarr",
        shape_zyx=(20961, 7506, 7506),
        voxel_um=9.362,
    ),
)


def normalize_scroll_id(name: str) -> str:
    """Canonicalize scroll identifiers (`'PHerc. 1447'`, `'0125'`, `'PHerc0125'`) to `'phercXXXX'`."""
    cleaned = re.sub(r"[^a-z0-9]", "", str(name).lower())
    m = re.fullmatch(r"(?:pherc)?(\d+)([a-z]?)", cleaned)
    if m:
        return f"pherc{int(m.group(1)):04d}{m.group(2)}"
    return cleaned


RESERVED_SCROLL_INDEX: dict[str, ReservedScrollSpec] = {
    normalize_scroll_id(spec.scroll): spec for spec in RESERVED_3D_INK_SCROLLS
}

# Community-documented contaminated or leaked checkpoints (Dec 2026 Discord + ScrollPrize/villa #2946).
CONTAMINATED_CHECKPOINT_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        "jeff-sub8",
        "Stored training config includes PHerc0841 (w00, ag405) and PHerc1447; disallowed for held-out 0841/1447 claims.",
    ),
    (
        "jeff_sub8",
        "Stored training config includes PHerc0841 (w00, ag405) and PHerc1447; disallowed for held-out 0841/1447 claims.",
    ),
    (
        "dinovol_v3",
        "DINOVOL v3 9.6 um checkpoint saw 27/28 open ink labels in pretraining (villa #2946); disallowed for zero-shot claims.",
    ),
    (
        "dinovol-v3",
        "DINOVOL v3 9.6 um checkpoint saw 27/28 open ink labels in pretraining (villa #2946); disallowed for zero-shot claims.",
    ),
    (
        "whole_gp_pseudo",
        "Pseudo-labels derived from models trained on whole Grand Prize scrolls are disallowed by 3D Ink Prize rules.",
    ),
    (
        "qualzz20/atlas-mini-h",
        "Base Qualzz20/atlas-mini-h trained on full ATLAS-15k including reserved top-1/3 Z; strictly use AlexSychovUN/atlas-mini-h-allowed.",
    ),
)


def audit_training_region(
    scroll: str,
    z_min: float,
    z_max: float,
    *,
    label: str = "training_region",
    volume_id: str | None = None,
    volume_level: int = 0,
    crop_depth_voxels: int = 0,
    z_is_center: bool = False,
) -> ComplianceFinding:
    """Verify a training/pseudo-labeling region stays strictly below `floor(2*Z/3)` on all 13 GP scrolls."""
    if volume_level < 0:
        raise ValueError(f"volume_level must be >= 0, got {volume_level}")
    if crop_depth_voxels < 0:
        raise ValueError(f"crop_depth_voxels must be >= 0, got {crop_depth_voxels}")
    if not (math.isfinite(z_min) and math.isfinite(z_max)) or z_min > z_max:
        raise ValueError(f"Invalid Z bounds: [{z_min}, {z_max}]")

    key = normalize_scroll_id(scroll)
    spec = RESERVED_SCROLL_INDEX.get(key)
    if spec is None:
        return ComplianceFinding(
            compliant=True,
            severity="PASS",
            code="NON_RESERVED_SCROLL",
            label=label,
            message=f"Scroll '{scroll}' is outside the 13 reserved 8-9 um Grand Prize scrolls.",
            details={"scroll_key": key, "z_min": z_min, "z_max": z_max},
        )

    reserved_start, z_total, voxel_um = spec.reserved_start_for_volume(volume_id)
    scale = 1 << int(volume_level)
    half_pad = (float(crop_depth_voxels) / 2.0) if z_is_center else 0.0
    z_lo_level = float(z_min) - half_pad
    z_hi_level = float(z_max) + half_pad

    # Conservative upper bound in scale-0 coordinates for an inclusive voxel index at `volume_level`.
    z_min_s0 = int(math.floor(z_lo_level * scale))
    z_max_s0 = int(math.floor((z_hi_level + 1.0) * scale)) - 1 if scale > 1 else int(math.ceil(z_hi_level))
    if not z_is_center and crop_depth_voxels > 0:
        # When training samples crops centered up to z_max, add half-depth margin at scale `volume_level`.
        z_max_s0 += int(math.ceil((crop_depth_voxels / 2.0) * scale))

    details = {
        "scroll": spec.scroll,
        "volume_id": volume_id or spec.volume_id,
        "volume_level": int(volume_level),
        "z_min_scale0": z_min_s0,
        "z_max_scale0": z_max_s0,
        "reserved_z_start": int(reserved_start),
        "z_total": int(z_total),
        "voxel_um": float(voxel_um),
    }

    if z_max_s0 >= reserved_start:
        return ComplianceFinding(
            compliant=False,
            severity="FAIL",
            code="UPPER_Z_HOLDOUT_VIOLATION",
            label=label,
            message=(
                f"{spec.scroll} training Z upper bound {z_max_s0} (scale 0) enters reserved top-1/3 Z "
                f"region [{reserved_start}, {z_total - 1}]."
            ),
            details=details,
        )

    return ComplianceFinding(
        compliant=True,
        severity="PASS",
        code="UPPER_Z_COMPLIANT",
        label=label,
        message=(
            f"{spec.scroll} Z range [{z_min_s0}, {z_max_s0}] (scale 0) is strictly below "
            f"reserved_z_start={reserved_start}."
        ),
        details=details,
    )


def audit_3d_crop_size(
    crop_shape_zyx: tuple[int, int, int],
    voxel_size_um: float,
    *,
    label: str = "3d_crop",
    max_side_um: float = MAX_CROP_SIDE_UM,
) -> ComplianceFinding:
    """Verify every axis of a 3D ink inference crop is `<= 2.5 mm` (`2500.0 um`)."""
    if len(crop_shape_zyx) != 3 or any(int(d) <= 0 for d in crop_shape_zyx):
        raise ValueError(f"crop_shape_zyx must contain 3 positive ints, got {crop_shape_zyx!r}")
    if not math.isfinite(voxel_size_um) or voxel_size_um <= 0.0:
        raise ValueError(f"voxel_size_um must be positive finite, got {voxel_size_um!r}")

    extents_um = tuple(round(int(d) * float(voxel_size_um), 3) for d in crop_shape_zyx)
    max_extent = max(extents_um)
    details = {
        "crop_shape_zyx": tuple(int(d) for d in crop_shape_zyx),
        "voxel_size_um": float(voxel_size_um),
        "extents_um_zyx": extents_um,
        "max_extent_um": max_extent,
        "limit_um": float(max_side_um),
    }
    if max_extent > max_side_um + 1e-9:
        return ComplianceFinding(
            compliant=False,
            severity="FAIL",
            code="CROP_EXCEEDS_2P5MM",
            label=label,
            message=f"3D crop extent {extents_um} um exceeds {max_side_um:.1f} um (2.5 mm) prize limit.",
            details=details,
        )
    return ComplianceFinding(
        compliant=True,
        severity="PASS",
        code="CROP_SIZE_COMPLIANT",
        label=label,
        message=f"3D crop extent {extents_um} um is within {max_side_um:.1f} um (2.5 mm) limit.",
        details=details,
    )


def audit_checkpoint_and_manifest_provenance(
    checkpoint_names: Sequence[str],
    datasets: Sequence[Mapping[str, Any]],
    *,
    claim_zero_shot_scrolls: Sequence[str] = (),
) -> list[ComplianceFinding]:
    """Audit pretrained checkpoints, zero-shot scroll isolation, and cross-scroll segment-ID collisions."""
    findings: list[ComplianceFinding] = []

    for ckpt in checkpoint_names:
        low = str(ckpt).lower()
        matched = False
        for token, reason in CONTAMINATED_CHECKPOINT_PATTERNS:
            if token in low:
                findings.append(
                    ComplianceFinding(
                        compliant=False,
                        severity="FAIL",
                        code="CONTAMINATED_CHECKPOINT",
                        label=str(ckpt),
                        message=f"Disallowed/contaminated checkpoint '{ckpt}': {reason}",
                        details={"matched_pattern": token},
                    )
                )
                matched = True
                break
        if not matched:
            findings.append(
                ComplianceFinding(
                    compliant=True,
                    severity="PASS",
                    code="CHECKPOINT_CLEAN",
                    label=str(ckpt),
                    message=f"Checkpoint '{ckpt}' matched no known contamination rules.",
                )
            )

    zero_shot_keys = {normalize_scroll_id(s) for s in claim_zero_shot_scrolls}
    seen_physical_ids: dict[str, set[str]] = {}

    for idx, ds in enumerate(datasets):
        split = str(ds.get("split", "train")).strip().lower()
        raw_scroll = str(ds.get("sampling_scroll", ds.get("scroll", f"dataset_{idx}")))
        scroll_key = normalize_scroll_id(raw_scroll)

        if split == "train" and scroll_key in zero_shot_keys:
            findings.append(
                ComplianceFinding(
                    compliant=False,
                    severity="FAIL",
                    code="ZERO_SHOT_SCROLL_IN_TRAIN",
                    label=f"datasets[{idx}]",
                    message=f"Zero-shot held-out scroll '{raw_scroll}' appears in training split.",
                    details={"scroll_key": scroll_key, "dataset_idx": idx},
                )
            )

        # Check for cross-scroll duplicate segment IDs (e.g., 74 PHerc1667 labels sharing Paris4 IDs).
        phys_map = ds.get("sampling_physical_segment_keys") or {}
        segments = ds.get("segments") or ()
        for seg in segments:
            phys_id = str(phys_map.get(seg, seg))
            seen_physical_ids.setdefault(phys_id, set()).add(scroll_key)

    for phys_id, scroll_set in sorted(seen_physical_ids.items()):
        if len(scroll_set) > 1:
            findings.append(
                ComplianceFinding(
                    compliant=False,
                    severity="FAIL",
                    code="CROSS_SCROLL_SEGMENT_ID_COLLISION",
                    label=phys_id,
                    message=(
                        f"Segment ID '{phys_id}' is assigned to multiple scrolls {sorted(scroll_set)} "
                        "(possible shared-ID provenance collision such as PHerc1667/Paris4)."
                    ),
                    details={"segment_id": phys_id, "scrolls": sorted(scroll_set)},
                )
            )

    return findings
