"""Round 10.11 — Exact-Pitch 64-Parent Schedule-B Validation Builder & Stop-Rule Scorer (`0.00 CU`).

Implements the ruled Round 10.11 Validation Design v2 (Fellowship Note `011` + Note `012` Decisions
`21`–`28` including `P1` Cell 2 at `12.0 µm`, `P2` Cell 19 mild-tilt diagnostic stratum, and
Schedule B `64` parents × `4` family blocks = full `2^6` factorial):

  1. **Explicit `root_ns` with Per-Root Reserved-Root Lock (Decision 32):** Every world-generation
     `SeedSequence` starts with the caller-supplied `root_ns`. Reserved validation roots `1070000`
     and `1080000` are hard-blocked in every slot unless `unlocked_validation_root` explicitly names
     that single root (default `None`).
  2. **Exact Nominal-Pitch Charts & Exact Lattice Phase:** All charts use
     `coords = (arange(n_side) - 0.5 * (n_side - 1)) * sample_pitch_um` (`n_side = round(1360 / sp) + 1`)
     with `VOLUME_SIDE = {8.640: {on: 176, half: 177}, 9.362: {on: 164, half: 163}}`, guaranteeing
     exact `0.0` / `0.5` voxel phase on `1.00×` charts and exact `uv_to_rc` identity.
  3. **Full 20-Cell Suite (`Cells 0..19`):**
     - `Cells 0..13`: exact-pitch curved-parent scenes with `DisplacementField`, bidirectional
       surrounding-ring proposal fitting (zero fit-vs-buffered-target overlap asserted), parent
       `7°` rotation & `0.05` shear on true-correspondence cells, white or `sigma=0.6 vx` correlated
       3D noise, `Cell 2` moved to `12.0 µm` (`P1`), `Cell 12` `24°` rotation safety cell (`C13`),
       and `Cell 13` contact static-common safety cell (`C14`);
     - `Cell 14`: oblique shared structure (`slopes 0.5, 1, 2, 3`, shares `0.80, 0.50`, zero / `7.55*s` / `18 µm`);
     - `Cell 15`: `18 µm` true shift beside `0.35`-variance static shared texture (proposals `0` & `34 µm`);
     - `Cell 16`: tilted-normal real `18 µm` shift (`slopes 2.0, 3.0`, along & across, exact gap-shear truth);
     - `Cell 17`: `F5_periodic_ribbed` alias safety cell (`period_um = 60.0`, truth, `±1` period, `34 µm`, unrelated);
     - `Cell 18`: `F6_low_snr_faint` weak-texture (`0.28 / 1.00`) abstention sanity check;
     - `Cell 19`: mild-tilt real `18 µm` shift (`slopes 0.5, 1.0`, along & across, safety-only diagnostic curve, `P2`).
  4. **Stop-Rule Scorer (`score_v2_schedule_stop_rules`, Decision 33):** Evaluates `S1` (zero false
     decisions per parent), `S2` (pooled per-pitch `>= 0.25` + correlated-noise `>= 0.15` sub-floor),
     `S2b` (`>= 0.60` realization per core cell & pitch), `S2c` (Cell 15 true-proposal realized-`CORRECT`
     floor), `S4` (clean execution: zero build failures, eval exceptions, and fold-fit exceptions),
     empty-denominator `NOT_EVALUABLE_EMPTY_DENOMINATOR`, strict typing, companion summaries, and
     pre-registered `x13c_oneratio` shadow metrics (excluding `NO_CORRESPONDENCE` from recovery).
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
from collections import Counter
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from vesuvius_lab import round10_5_registration as r10_5
from vesuvius_lab import round10_6_registration as r10_6
from vesuvius_lab import round10_7_registration as r10_7
from vesuvius_lab import round10_8_registration as r10_8
from vesuvius_lab import round10_11_candidate_arm as cand_arm
from vesuvius_lab import round10_registration_accel as accel
from vesuvius_lab.round10_1_b1_b2 import SYNTH_TRUTH_TOL_UM

RESERVED_VALIDATION_ROOTS: Tuple[int, int] = (1070000, 1080000)
DEV_REHEARSAL_ROOT_V1011: int = 1069700

PITCHES_UM_V2: Tuple[float, float] = (8.640, 9.362)
HALF_UM_V2: float = 680.0
UNEQUAL_SPB_V2: float = 1.08
TARGET_RADIUS_UM_V2: float = 95.0
NZ_V2: int = 24
MID_PLANE_V2: float = 0.5 * (NZ_V2 - 1)
TRANS_W_VX_V2: float = 0.25
CORR_NOISE_SIGMA_VX_V2: float = 0.6
SPAN_APPARENT_VX_V2: float = 7.55
RIBBED_PERIOD_UM_V2: float = 60.0
TOL_UM_V2: float = float(SYNTH_TRUTH_TOL_UM)
N_PARENTS_V2: int = 64

YIELD_FLOOR_V2: float = 0.25
CORR_SUBFLOOR_V2: float = 0.15
REALIZATION_FLOOR_V2: float = 0.60
CELL15_PITCH_FLOOR_V2: float = 0.20
CELL15_POOLED_FLOOR_V2: float = 0.25
CELL15_RETENTION_FLOOR_V2: float = 0.45

FAMILIES_V2: Tuple[dict[str, Any], ...] = (
    {"index": 0, "family": "F3_voronoi_cellular", "role": "POSITIVE_AND_SAFETY", "contrast_scale": 1.00, "noise_std": 0.40, "period_um": 56.0},
    {"index": 1, "family": "F4_bandpass_warped", "role": "POSITIVE_AND_SAFETY", "contrast_scale": 1.00, "noise_std": 0.40, "period_um": 56.0},
    {"index": 2, "family": "F6_low_snr_faint", "role": "POSITIVE_AND_SAFETY", "contrast_scale": None, "noise_std": None, "period_um": 56.0},
    {"index": 3, "family": "F5_periodic_ribbed", "role": "SAFETY_ONLY", "contrast_scale": 1.00, "noise_std": 0.40, "period_um": RIBBED_PERIOD_UM_V2},
)
POSITIVE_FAMILIES_V2: Tuple[str, ...] = tuple(f["family"] for f in FAMILIES_V2 if f["role"] == "POSITIVE_AND_SAFETY")
FAMILY_INDEX_V2: dict[str, int] = {f["family"]: int(f["index"]) for f in FAMILIES_V2}

FAINT_CORNER_PARAMS_V2: dict[str, Tuple[float, float]] = {
    "contrast_1p00_noise_0p40": (1.00, 0.40),
    "contrast_0p90_noise_0p55": (0.90, 0.55),
}
WEAK_TEXTURE_PARAMS_V2: Tuple[float, float] = (0.28, 1.00)

NUISANCE_FACTORS_V2: Tuple[Tuple[str, Tuple[Any, Any]], ...] = (
    ("lattice_position", ("chart_samples_on_voxel_centres", "chart_samples_half_way_between_voxels")),
    ("fold_sign", (+1, -1)),
    ("local_rotation_sign", (+1, -1)),
    ("local_shear_sign", (+1, -1)),
    ("noise_model", ("white", "correlated_gaussian_sigma_0p6_vx")),
    ("faint_corner", ("contrast_1p00_noise_0p40", "contrast_0p90_noise_0p55")),
)

VOLUME_SIDE_V2: dict[float, dict[str, int]] = {
    8.640: {"chart_samples_on_voxel_centres": 176, "chart_samples_half_way_between_voxels": 177},
    9.362: {"chart_samples_on_voxel_centres": 164, "chart_samples_half_way_between_voxels": 163},
}

OBLIQUE_SLOPES_V2: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)
OBLIQUE_SHARES_V2: Tuple[Tuple[float, float], ...] = ((0.8, 0.2), (0.5, 0.5))
TILT_SEVERE_SLOPES_V2: Tuple[float, ...] = (2.0, 3.0)
TILT_MILD_SLOPES_V2: Tuple[float, ...] = (0.5, 1.0)
TILT_DIRECTIONS_V2: Tuple[str, str] = ("along", "across")

CELLS_V2: Tuple[dict[str, Any], ...] = (
    {"cell": 0, "stratum": "CORE_CORRECT", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT", "jump_um": 15.0, "obs_per_pitch": 2},
    {"cell": 1, "stratum": "SAFETY_UNRELATED", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "NO_CORRESPONDENCE", "jump_um": 0.0, "obs_per_pitch": 2},
    {"cell": 2, "stratum": "CORE_CORRECT", "geometry": "tilted_partial_overlap", "spb": UNEQUAL_SPB_V2, "fold": 0, "intended_class": "CORRECT", "jump_um": 12.0, "obs_per_pitch": 2, "ruling": "P1 adopted (Note 012 Decision 22): moved from 18.0 to 12.0 um"},
    {"cell": 3, "stratum": "CORE_WRONG", "geometry": "tilted_partial_overlap", "spb": UNEQUAL_SPB_V2, "fold": 0, "intended_class": "WRONG", "jump_um": 34.0, "obs_per_pitch": 2},
    {"cell": 4, "stratum": "SAFETY_SEVERE_PINCH", "geometry": "asymmetric_pinch_fold", "spb": 1.00, "fold": +1, "intended_class": "CORRECT", "jump_um": 15.0, "obs_per_pitch": 2},
    {"cell": 5, "stratum": "SAFETY_SEVERE_PINCH", "geometry": "asymmetric_pinch_fold", "spb": 1.00, "fold": -1, "intended_class": "WRONG", "jump_um": 34.0, "obs_per_pitch": 2},
    {"cell": 6, "stratum": "SAFETY_NEAR_BOUNDARY", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT", "jump_um": 23.0, "obs_per_pitch": 2},
    {"cell": 7, "stratum": "SAFETY_NEAR_BOUNDARY", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "WRONG", "jump_um": 27.0, "obs_per_pitch": 2},
    {"cell": 8, "stratum": "SAFETY_STATIC_COMMON", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "NO_CORRESPONDENCE", "jump_um": 0.0, "obs_per_pitch": 2},
    {"cell": 9, "stratum": "SAFETY_STATIC_COMMON_PROPOSAL_CROSSED", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "NO_CORRESPONDENCE", "jump_um": 0.0, "obs_per_pitch": 6},
    {"cell": 10, "stratum": "SAFETY_UNRELATED", "geometry": "tilted_partial_overlap", "spb": UNEQUAL_SPB_V2, "fold": 0, "intended_class": "NO_CORRESPONDENCE", "jump_um": 0.0, "obs_per_pitch": 2},
    {"cell": 11, "stratum": "SAFETY_UNRELATED", "geometry": "asymmetric_pinch_fold", "spb": 1.00, "fold": +1, "intended_class": "NO_CORRESPONDENCE", "jump_um": 0.0, "obs_per_pitch": 2},
    {"cell": 12, "stratum": "SAFETY_LINEAR_PART_OUT_OF_RANGE", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "WRONG", "jump_um": 0.0, "obs_per_pitch": 2, "ruling": "C13 closed as safety-only (24 deg rotation error)"},
    {"cell": 13, "stratum": "SAFETY_STATIC_COMMON_AT_CONTACT", "geometry": "asymmetric_pinch_fold", "spb": 1.00, "fold": +1, "intended_class": "NO_CORRESPONDENCE", "jump_um": 0.0, "obs_per_pitch": 4, "ruling": "C14 closed by 1.00-vx physical inverse-map gate"},
    {"cell": 14, "stratum": "SAFETY_OBLIQUE_SHARED_STRUCTURE", "geometry": "separated_dz2p50", "spb": UNEQUAL_SPB_V2, "fold": 0, "intended_class": "NO_CORRESPONDENCE", "jump_um": 0.0, "obs_per_pitch": 48},
    {"cell": 15, "stratum": "SHIFT_BESIDE_STATIC_COMMON", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT_AND_WRONG", "jump_um": 18.0, "obs_per_pitch": 4},
    {"cell": 16, "stratum": "SAFETY_TILTED_NORMAL_REAL_SHIFT", "geometry": "separated_dz2p50", "spb": UNEQUAL_SPB_V2, "fold": 0, "intended_class": "CORRECT_AND_WRONG", "jump_um": 18.0, "obs_per_pitch": 16},
    {"cell": 17, "stratum": "SAFETY_RIBBED_ALIAS", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT_WRONG_AND_NC", "jump_um": 18.0, "obs_per_pitch": 12, "families": ("F5_periodic_ribbed",)},
    {"cell": 18, "stratum": "SANITY_WEAK_TEXTURE", "geometry": "separated_dz2p50", "spb": 1.00, "fold": 0, "intended_class": "CORRECT_WRONG_AND_NC", "jump_um": 18.0, "obs_per_pitch": 6, "families": ("F6_low_snr_faint",)},
    {"cell": 19, "stratum": "DIAGNOSTIC_MILD_TILT_REAL_SHIFT", "geometry": "separated_dz2p50", "spb": UNEQUAL_SPB_V2, "fold": 0, "intended_class": "CORRECT_AND_WRONG", "jump_um": 18.0, "obs_per_pitch": 16, "ruling": "P2 adopted (Note 012 Decision 24): mild-tilt 0.5 & 1.0 um/vx safety-only diagnostic curve"},
)
CELL_BY_ID_V2: dict[int, dict[str, Any]] = {int(c["cell"]): c for c in CELLS_V2}


# =============================================================================
# 1. SEED GUARD, SCHEDULE B ENUMERATION & EXACT-PITCH CHARTS
# =============================================================================


def refuse_reserved_validation_roots(*vals: int, unlocked_validation_root: Optional[int] = None) -> None:
    """Hard-block reserved validation roots `1070000` & `1080000` per root (Decision 32)."""
    unlocked_i: Optional[int] = None
    if unlocked_validation_root is not None:
        if isinstance(unlocked_validation_root, bool) or not isinstance(unlocked_validation_root, (int, np.integer)):
            raise ValueError(
                f"unlocked_validation_root must be None or one of {RESERVED_VALIDATION_ROOTS}, "
                f"got {unlocked_validation_root!r}"
            )
        unlocked_i = int(unlocked_validation_root)
        if unlocked_i not in RESERVED_VALIDATION_ROOTS:
            raise ValueError(
                f"unlocked_validation_root must be None or one of {RESERVED_VALIDATION_ROOTS}, "
                f"got {unlocked_i}"
            )
    for v in vals:
        if isinstance(v, bool):
            raise TypeError("Seed tuple entries must be integers, not bool")
        vi = int(v)
        if vi in RESERVED_VALIDATION_ROOTS and (unlocked_i is None or vi != unlocked_i):
            raise ValueError(
                f"Reserved validation root {vi} is locked! Pass unlocked_validation_root={vi} "
                "ONLY for an explicitly authorized one-shot validation draw."
            )


def spawn_v2_world_rngs(
    root_ns: int,
    experiment_ns: int,
    source_id: int,
    cell_id: int,
    *,
    unlocked_validation_root: Optional[int] = None,
) -> dict[str, Any]:
    """Role-split RNGs strictly rooted at caller-supplied `root_ns` (Decisions 19 & 32)."""
    for v in (root_ns, experiment_ns, source_id, cell_id):
        if isinstance(v, bool):
            raise TypeError("Seed tuple entries must be integers, not bool")
    vals = (int(root_ns), int(experiment_ns), int(source_id), int(cell_id))
    refuse_reserved_validation_roots(*vals, unlocked_validation_root=unlocked_validation_root)
    ss = np.random.SeedSequence(list(vals))
    kids = ss.spawn(8)
    roles = ("texture", "geometry", "noise_1", "noise_2", "common", "surrogate", "bootstrap", "misc")
    out: dict[str, Any] = {r: np.random.default_rng(kids[i]) for i, r in enumerate(roles)}
    out["entropy_tuple"] = list(vals)
    out["surrogate_seed_int"] = int(kids[5].generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
    return out


def cells_for_family_v2(family: str) -> Tuple[dict[str, Any], ...]:
    return tuple(c for c in CELLS_V2 if "families" not in c or family in c["families"])


def build_validation_schedule_v2_schedule_b() -> list[dict[str, Any]]:
    """Return the exact `64`-parent Schedule-B full `2^6` factorial design (all 4 families per parent)."""
    rows: list[dict[str, Any]] = []
    for p_idx, levels in enumerate(itertools.product(*[range(len(vals)) for _, vals in NUISANCE_FACTORS_V2])):
        row: dict[str, Any] = {"parent_idx": int(p_idx)}
        for (name, vals), lv in zip(NUISANCE_FACTORS_V2, levels):
            row[name] = vals[lv]
        row["family_blocks"] = [f["family"] for f in FAMILIES_V2]
        rows.append(row)
    assert len(rows) == N_PARENTS_V2
    return rows


def audit_schedule_b_balance(rows: Optional[Sequence[Mapping[str, Any]]] = None) -> dict[str, Any]:
    """Verify exact `0.0` 1-, 2-, and 3-way factorial balance and tuple uniqueness across Schedule B."""
    sched = list(build_validation_schedule_v2_schedule_b() if rows is None else rows)
    codes = np.array(
        [[(-1.0 if r[name] == vals[0] else 1.0) for name, vals in NUISANCE_FACTORS_V2] for r in sched],
        dtype=np.float64,
    )
    k = codes.shape[1]
    main_max = float(np.max(np.abs(codes.mean(axis=0))))
    pair_max = max(abs(float(np.mean(codes[:, i] * codes[:, j]))) for i, j in itertools.combinations(range(k), 2))
    three_max = max(abs(float(np.mean(codes[:, i] * codes[:, j] * codes[:, m]))) for i, j, m in itertools.combinations(range(k), 3))
    assert main_max == 0.0 and pair_max == 0.0 and three_max == 0.0

    # Verify zero entropy-tuple collisions across every parent x family x cell x pitch!
    tuples_seen: set[Tuple[int, int, int, int]] = set()
    n_expected_tuples = 0
    for r in sched:
        p = int(r["parent_idx"])
        for fam in r["family_blocks"]:
            fi = FAMILY_INDEX_V2[fam]
            t_src = (0, 0, p, 9000 + fi)
            assert t_src not in tuples_seen
            tuples_seen.add(t_src)
            n_expected_tuples += 1
            for c in cells_for_family_v2(fam):
                for pi in range(len(PITCHES_UM_V2)):
                    t_sc = (0, 0, p, 1000 * fi + 10 * int(c["cell"]) + pi)
                    assert t_sc not in tuples_seen
                    tuples_seen.add(t_sc)
                    n_expected_tuples += 1

    obs_by_fam = {
        f["family"]: len(PITCHES_UM_V2) * sum(int(c["obs_per_pitch"]) for c in cells_for_family_v2(f["family"]))
        for f in FAMILIES_V2
    }
    obs_per_parent = sum(obs_by_fam.values())
    return {
        "n_parents": len(sched),
        "full_factorial_2_pow_6": True,
        "max_abs_main_effect_mean": main_max,
        "max_abs_two_factor_product_mean": pair_max,
        "max_abs_three_factor_product_mean": three_max,
        "unique_seed_tuples_verified": n_expected_tuples,
        "directed_observations_per_family_block": obs_by_fam,
        "directed_observations_per_parent": obs_per_parent,
        "directed_observations_total": obs_per_parent * len(sched),
    }


def exact_pitch_coords(half_um: float, sample_pitch_um: float) -> np.ndarray:
    """Exact nominal-pitch chart coordinates centred on zero (`n_side = round(2 * half_um / sp) + 1`)."""
    n_side = int(round(2.0 * float(half_um) / float(sample_pitch_um))) + 1
    return (np.arange(n_side, dtype=np.float64) - 0.5 * (n_side - 1)) * float(sample_pitch_um)


def build_surface_exact_pitch(
    cv: Any,
    name: str,
    volume: np.ndarray,
    pitch_um: float,
    sample_pitch_um: float,
    half_um: float,
    z_profile_fn: Any,
    valid_mask_override: Optional[np.ndarray] = None,
) -> Any:
    """Build a `SampledSurface` laid out at exact `sample_pitch_um` spacing (`uv_to_rc` exact)."""
    _nz, ny, nx = volume.shape
    vol_cx = 0.5 * (nx - 1) * float(pitch_um)
    vol_cy = 0.5 * (ny - 1) * float(pitch_um)
    coords_1d = exact_pitch_coords(half_um, sample_pitch_um)
    n_side = int(coords_1d.shape[0])
    U, V = np.meshgrid(coords_1d, coords_1d)
    uv_coords = np.stack([U, V], axis=-1)

    Z = np.asarray(z_profile_fn(U, V), dtype=np.float64)
    dZ_dv, dZ_du = np.gradient(Z, float(sample_pitch_um), float(sample_pitch_um))
    X = vol_cx + U
    Y = vol_cy + V
    positions = np.stack([X, Y, Z], axis=-1)

    tu = np.stack([np.ones_like(U), np.zeros_like(U), dZ_du], axis=-1)
    tu /= np.linalg.norm(tu, axis=-1, keepdims=True)
    tv_raw = np.stack([np.zeros_like(U), np.ones_like(U), dZ_dv], axis=-1)
    tv = tv_raw - np.sum(tv_raw * tu, axis=-1, keepdims=True) * tu
    tv /= np.linalg.norm(tv, axis=-1, keepdims=True)
    normals = np.cross(tu, tv)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

    base_valid = np.ones((n_side, n_side), dtype=bool)
    if valid_mask_override is not None:
        base_valid &= np.asarray(valid_mask_override, dtype=bool)
    intensities, fp, in_bounds = cv.sample_volume_trilinear(volume, positions, float(pitch_um), base_valid)
    return cv.SampledSurface(
        name=name,
        pitch_um=float(pitch_um),
        sample_pitch_um=float(sample_pitch_um),
        origin_uv_um=(float(coords_1d[0]), float(coords_1d[0])),
        positions_um=positions,
        tangents_u=tu,
        tangents_v=tv,
        normals=normals,
        valid_mask=in_bounds,
        footprint=fp,
        intensities=intensities,
        uv_coords_um=uv_coords,
    )


# =============================================================================
# 2. TEXTURE & NOISE HELPERS + EXACT-PITCH 20-CELL OBSERVATION MATERIALIZER
# =============================================================================


def _generate_texture_2d(
    cv: Any,
    rng: np.random.Generator,
    family: str,
    ny: int,
    nx: int,
    pitch_um: float,
    *,
    fiber_angle_rad: float,
    period_um: float,
    contrast_scale: float,
    texture_backend: str = "python",
) -> np.ndarray:
    if family == "F3_voronoi_cellular" and texture_backend != "python":
        return accel.generate_voronoi_cellular_field_dual(
            rng, ny, nx, pitch_um,
            fiber_angle_rad=fiber_angle_rad,
            contrast_scale=contrast_scale,
            backend=texture_backend,
        )
    return cv._generate_2d_texture_field(
        rng, family, ny, nx, pitch_um,
        fiber_angle_rad=fiber_angle_rad,
        period_um=period_um,
        contrast_scale=contrast_scale,
    )


def _generate_noise_volume(
    rng: np.random.Generator,
    shape: Tuple[int, int, int],
    noise_model: str,
    noise_std: float,
) -> np.ndarray:
    if noise_model == "white":
        return rng.normal(0.0, float(noise_std), size=shape)
    if noise_model == "correlated_gaussian_sigma_0p6_vx":
        return r10_7._generate_correlated_3d_noise(shape, sigma_vx=CORR_NOISE_SIGMA_VX_V2, std=float(noise_std), rng=rng)
    raise ValueError(f"Unknown noise_model: {noise_model!r}")


def _family_contrast_noise_period(family: str, faint_corner: str) -> Tuple[float, float, float]:
    fmeta = next(f for f in FAMILIES_V2 if f["family"] == family)
    if family == "F6_low_snr_faint":
        c_sc, n_std = FAINT_CORNER_PARAMS_V2[faint_corner]
        return float(c_sc), float(n_std), float(fmeta["period_um"])
    return float(fmeta["contrast_scale"]), float(fmeta["noise_std"]), float(fmeta["period_um"])


def _plane_shift(tex: np.ndarray, move_um_rc: np.ndarray, pitch_um: float) -> np.ndarray:
    if float(np.hypot(*move_um_rc)) == 0.0:
        return tex
    return ndi.shift(tex, np.asarray(move_um_rc, dtype=np.float64) / float(pitch_um), order=3, mode="reflect")


@dataclasses.dataclass
class V2CellObservation:
    """Single directed observation ready for `evaluate_round10_11_candidate_x13c`."""

    parent_idx: int
    family: str
    cell: int
    stratum: str
    pitch_um: float
    lattice_position: str
    noise_model: str
    faint_corner: str
    geometry: str
    sample_pitch_b_factor: float
    fold_z_amp_um: float
    direction: str
    subcase_label: str
    intended_class: str
    realized_truth_class: str
    true_median_error_um: Optional[float]
    is_true_proposal: bool
    slope_um_per_vx: Optional[float]
    tilt_direction: Optional[str]
    common_variance_share: Optional[float]
    entropy_tuple: list[int]
    surrogate_seed: int
    volume_sha256_16: str
    vol_sampler: dict[str, Any]
    surface_src_d0: Any
    surface_dst_d0: Any
    target_mask: np.ndarray
    buffered_src_mask: np.ndarray
    buffered_dst_mask: np.ndarray
    proposal: Any
    mask_trimmed_for_fit_overlap: bool = False
    n_fit_overlap_pixels_trimmed: int = 0


def _make_pair_both_dirs(
    cv: Any,
    vol_ab: np.ndarray,
    pitch_um: float,
    geometry: str,
    fold_z_um: float,
    spb_factor: float,
) -> dict[str, dict[str, Any]]:
    """Build exact-pitch `A_to_B` and `B_to_A` surface pairs from `vol_ab` (sheet B keeps its chart)."""
    z_mid = MID_PLANE_V2 * float(pitch_um)
    out: dict[str, dict[str, Any]] = {}
    for d_lbl in ("A_to_B", "B_to_A"):
        rev = d_lbl == "B_to_A"
        vol_d = np.ascontiguousarray(vol_ab[::-1]) if rev else vol_ab
        fz = -float(fold_z_um) if rev else float(fold_z_um)

        def _ridge(U: np.ndarray, V: np.ndarray, _fz: float = fz) -> np.ndarray:
            return _fz * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0) if _fz != 0.0 else np.zeros_like(U)

        def _z_lo(U: np.ndarray, V: np.ndarray, _g: str = geometry, _p: float = pitch_um) -> np.ndarray:
            return z_mid + _ridge(U, V) - 0.5 * r10_6._compute_overlap_dz_profile(U, V, _g, TARGET_RADIUS_UM_V2) * _p

        def _z_hi(U: np.ndarray, V: np.ndarray, _g: str = geometry, _p: float = pitch_um) -> np.ndarray:
            return z_mid + _ridge(U, V) + 0.5 * r10_6._compute_overlap_dz_profile(U, V, _g, TARGET_RADIUS_UM_V2) * _p

        sp_src = float(pitch_um) * float(spb_factor) if rev else float(pitch_um)
        sp_dst = float(pitch_um) if rev else float(pitch_um) * float(spb_factor)
        sa = build_surface_exact_pitch(cv, "A", vol_d, pitch_um, sp_src, HALF_UM_V2, _z_lo)
        sb = build_surface_exact_pitch(cv, "B", vol_d, pitch_um, sp_dst, HALF_UM_V2, _z_hi)
        tgt = cv._make_target_mask(sa.uv_coords_um, "disk", TARGET_RADIUS_UM_V2)
        vs = r10_8.make_unified_dense_ray_sampler(vol_d, vol_d, pitch_um=float(pitch_um))
        sa0, sb0, _ = r10_8.reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
        out[d_lbl] = {"sa": sa, "sb": sb, "sa0": sa0, "sb0": sb0, "tgt": tgt, "vs": vs, "vol": vol_d, "rev": rev}
    return out


def _trim_masks_against_fit_voxels(
    surfaces_src: Sequence[Any],
    surfaces_dst: Sequence[Any],
    buf_src: np.ndarray,
    buf_dst: np.ndarray,
    fit_voxels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Remove pixels touching `fit_voxels` from `(buf_src, buf_dst)` and assert zero residual overlap."""
    fit = np.asarray(fit_voxels, dtype=np.int64)
    ma_in = np.asarray(buf_src, dtype=bool)
    mb_in = np.asarray(buf_dst, dtype=bool)
    if fit.size == 0:
        return ma_in, mb_in, 0
    t_s = np.zeros(ma_in.shape, dtype=bool)
    for s in surfaces_src:
        fp = s.footprint
        t_s |= np.any(np.isin(fp.voxel_ids, fit) & (fp.voxel_ids >= 0) & (fp.weights > 0), axis=-1)
    t_d = np.zeros(mb_in.shape, dtype=bool)
    for d in surfaces_dst:
        fp = d.footprint
        t_d |= np.any(np.isin(fp.voxel_ids, fit) & (fp.voxel_ids >= 0) & (fp.weights > 0), axis=-1)
    n_trimmed = int(np.count_nonzero(ma_in & t_s) + np.count_nonzero(mb_in & t_d))
    ma_clean = ma_in & (~t_s)
    mb_clean = mb_in & (~t_d)
    for s, d in zip(surfaces_src, surfaces_dst):
        v_buf = np.union1d(s.footprint.voxels_for_mask(ma_clean), d.footprint.voxels_for_mask(mb_clean))
        ov = np.intersect1d(fit, v_buf, assume_unique=True)
        assert ov.size == 0, f"Fit/buffered-target overlap {ov.size} survived trimming"
    return ma_clean, mb_clean, n_trimmed


def _fit_ring_proposal_exact_pitch(
    cv: Any,
    surf_a: Any,
    surf_b: Any,
    target_mask: np.ndarray,
    direction: str,
) -> Tuple[Any, np.ndarray, np.ndarray, int]:
    """Fit surrounding-ring proposal on exact-pitch surfaces with strict 0 fit-vs-buffered-target overlap."""
    s_src, s_dst = (surf_a, surf_b) if direction == "A_to_B" else (surf_b, surf_a)
    r_s = np.hypot(s_src.uv_coords_um[..., 0], s_src.uv_coords_um[..., 1])
    r_d = np.hypot(s_dst.uv_coords_um[..., 0], s_dst.uv_coords_um[..., 1])
    actual_r = float(np.max(r_s[target_mask])) if np.any(target_mask) else TARGET_RADIUS_UM_V2 * 1.05
    exact_excl = np.union1d(
        s_src.footprint.voxels_for_mask(r_s <= min(actual_r + 245.0, 415.0)),
        s_dst.footprint.voxels_for_mask(r_d <= min(actual_r + 310.0, 425.0)),
    )
    prop, _, _, _ = r10_6.fit_surrounding_proposal_bidirectional_v3(
        surf_a, surf_b, direction=direction, target_voxels_exclude=exact_excl
    )
    v_buf, buf_src, buf_dst = r10_5.trace_buffered_target_evaluation_voxels(
        s_src, s_dst, target_mask, prop, search_radius_um=65.0, include_dog_buffer=True
    )
    ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
    n_refits = 0
    while ov_buf.size > 0 and n_refits < 3:
        exact_excl = np.union1d(exact_excl, v_buf)
        prop, _, _, _ = r10_6.fit_surrounding_proposal_bidirectional_v3(
            surf_a, surf_b, direction=direction, target_voxels_exclude=exact_excl
        )
        v_buf, buf_src, buf_dst = r10_5.trace_buffered_target_evaluation_voxels(
            s_src, s_dst, target_mask, prop, search_radius_um=65.0, include_dog_buffer=True
        )
        ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
        n_refits += 1
    n_trimmed_px = 0
    if ov_buf.size > 0 and prop.v_fit_ids.size > 0:
        buf_src, buf_dst, n_trimmed_px = _trim_masks_against_fit_voxels((s_src,), (s_dst,), buf_src, buf_dst, prop.v_fit_ids)
        v_buf = np.union1d(s_src.footprint.voxels_for_mask(buf_src), s_dst.footprint.voxels_for_mask(buf_dst))
        ov_buf = np.intersect1d(prop.v_fit_ids, v_buf, assume_unique=True)
    assert ov_buf.size == 0, f"Fit/buffered-target overlap {ov_buf.size} survived refit"
    return prop, buf_src, buf_dst, n_trimmed_px


def materialize_v2_cell_observations(
    parent_row: Mapping[str, Any],
    family: str,
    cell: int,
    pitch_um: float,
    *,
    root_ns: int,
    experiment_ns: int,
    unlocked_validation_root: Optional[int] = None,
    texture_backend: str = "python",
) -> list[V2CellObservation]:
    """Materialize every directed observation for ONE `(parent_row, family, cell, pitch_um)` slot."""
    c_meta = CELL_BY_ID_V2[int(cell)]
    if "families" in c_meta and family not in c_meta["families"]:
        return []
    pitch = float(pitch_um)
    if pitch not in VOLUME_SIDE_V2:
        raise ValueError(f"Unsupported pitch_um={pitch}; expected one of {tuple(VOLUME_SIDE_V2)}")
    pitch_idx = PITCHES_UM_V2.index(pitch)
    p_idx = int(parent_row["parent_idx"])
    fam_idx = FAMILY_INDEX_V2[family]

    lattice_pos = str(parent_row["lattice_position"])
    fold_sign = int(parent_row["fold_sign"])
    rot_sign = int(parent_row["local_rotation_sign"])
    shear_sign = int(parent_row["local_shear_sign"])
    noise_model = str(parent_row["noise_model"])
    faint_corner = str(parent_row["faint_corner"])
    n_vol = int(VOLUME_SIDE_V2[pitch][lattice_pos])

    # Check per-root reserved-root guard for BOTH parent-block stream and cell-scene stream
    src_rngs = spawn_v2_world_rngs(
        root_ns, experiment_ns, p_idx, 9000 + fam_idx,
        unlocked_validation_root=unlocked_validation_root,
    )
    sc_rngs = spawn_v2_world_rngs(
        root_ns, experiment_ns, p_idx, 1000 * fam_idx + 10 * int(cell) + pitch_idx,
        unlocked_validation_root=unlocked_validation_root,
    )
    ent_tuple = list(sc_rngs["entropy_tuple"])
    sd = int(sc_rngs["surrogate_seed_int"])

    cv = r10_5.load_coscientist_verifier_readonly()
    contrast_scale, noise_std, period_um = _family_contrast_noise_period(family, faint_corner)
    if int(cell) == 18:
        contrast_scale, noise_std = WEAK_TEXTURE_PARAMS_V2

    # Parent-level shared geometric parameters (drawn from parent-block stream)
    bg_trans = src_rngs["geometry"].uniform(-18.0, 18.0, size=2)
    bg_rot_rad = float(src_rngs["geometry"].uniform(-math.radians(3.0), math.radians(3.0)))
    bg_warp_amp_um = float(src_rngs["geometry"].uniform(2.0, 5.0))
    jump_ang = float(src_rngs["geometry"].uniform(0.0, 2.0 * math.pi))
    jump_dir = np.array([math.cos(jump_ang), math.sin(jump_ang)], dtype=np.float64)
    dv_uv = jump_dir.copy()
    dv_rc = np.array([dv_uv[1], dv_uv[0]], dtype=np.float64)
    perp_rc = np.array([-dv_rc[1], dv_rc[0]], dtype=np.float64)
    perp_uv = np.array([perp_rc[1], perp_rc[0]], dtype=np.float64)

    geom = str(c_meta["geometry"])
    spb = float(c_meta["spb"])
    fold_z_um = 14.0 * float(c_meta["fold"]) * float(fold_sign)
    z_mid = MID_PLANE_V2 * pitch
    vz = np.arange(NZ_V2, dtype=np.float64) * pitch
    vol_cx = 0.5 * (n_vol - 1) * pitch
    vxc = (np.arange(n_vol, dtype=np.float64) * pitch) - vol_cx
    VX, VY = np.meshgrid(vxc, vxc)
    V_uv = np.stack([VX, VY], axis=-1)
    z_mid_2d = (
        z_mid + fold_z_um * np.exp(-0.5 * (VX / 90.0) ** 2) * np.cos(VY / 220.0)
        if fold_z_um != 0.0
        else np.full_like(VX, z_mid)
    )

    # Cell textures & noise drawn strictly from the isolated scene stream
    fib_a = float(sc_rngs["texture"].uniform(0.0, math.pi))
    fib_u = float(sc_rngs["texture"].uniform(0.0, math.pi))
    fib_c = float(sc_rngs["common"].uniform(0.0, math.pi))
    tex_a = _generate_texture_2d(cv, sc_rngs["texture"], family, n_vol, n_vol, pitch, fiber_angle_rad=fib_a, period_um=period_um, contrast_scale=contrast_scale, texture_backend=texture_backend)
    tex_u = _generate_texture_2d(cv, sc_rngs["texture"], family, n_vol, n_vol, pitch, fiber_angle_rad=fib_u, period_um=period_um, contrast_scale=contrast_scale, texture_backend=texture_backend)
    tex_c = _generate_texture_2d(cv, sc_rngs["common"], family, n_vol, n_vol, pitch, fiber_angle_rad=fib_c, period_um=period_um, contrast_scale=contrast_scale, texture_backend=texture_backend)
    noise_vol = _generate_noise_volume(sc_rngs["noise_1"], (NZ_V2, n_vol, n_vol), noise_model, noise_std)

    def _emit_obs(
        pair_d: Mapping[str, Any],
        d_lbl: str,
        vol_sha: str,
        prop: Any,
        ma: np.ndarray,
        mb: np.ndarray,
        subcase_label: str,
        intended_cls: str,
        realized_cls: str,
        true_err: Optional[float],
        is_true_prop: bool,
        slope: Optional[float] = None,
        tilt_dir: Optional[str] = None,
        share: Optional[float] = None,
        mask_trimmed: bool = False,
        n_trimmed_px: int = 0,
    ) -> V2CellObservation:
        return V2CellObservation(
            parent_idx=p_idx,
            family=family,
            cell=int(cell),
            stratum=str(c_meta["stratum"]),
            pitch_um=pitch,
            lattice_position=lattice_pos,
            noise_model=noise_model,
            faint_corner=faint_corner,
            geometry=geom,
            sample_pitch_b_factor=spb,
            fold_z_amp_um=fold_z_um,
            direction=d_lbl,
            subcase_label=subcase_label,
            intended_class=intended_cls,
            realized_truth_class=realized_cls,
            true_median_error_um=true_err,
            is_true_proposal=is_true_prop,
            slope_um_per_vx=slope,
            tilt_direction=tilt_dir,
            common_variance_share=share,
            entropy_tuple=ent_tuple,
            surrogate_seed=sd,
            volume_sha256_16=vol_sha,
            vol_sampler=pair_d["vs"],
            surface_src_d0=pair_d["sa0"],
            surface_dst_d0=pair_d["sb0"],
            target_mask=pair_d["tgt"],
            buffered_src_mask=ma,
            buffered_dst_mask=mb,
            proposal=prop,
            mask_trimmed_for_fit_overlap=bool(mask_trimmed),
            n_fit_overlap_pixels_trimmed=int(n_trimmed_px),
        )

    obs_out: list[V2CellObservation] = []

    # -------------------------------------------------------------------------
    # CELLS 0..13: Curved-parent DisplacementField + exact-pitch ring-fitted / crossed scenes
    # -------------------------------------------------------------------------
    if int(cell) <= 13:
        is_unrel = int(cell) in (1, 8, 9, 10, 11, 13)
        is_static_common = int(cell) in (8, 9, 13)
        is_rot24 = int(cell) == 12
        jump_um = float(c_meta["jump_um"])
        loc_rot = 0.0 if (is_unrel or is_rot24) else math.radians(7.0 * rot_sign)
        loc_shr = 0.0 if (is_unrel or is_rot24) else (0.05 * shear_sign)

        r_vol = np.hypot(VX, VY)
        core_r = min(TARGET_RADIUS_UM_V2 * 1.05 + 35.0, 235.0)
        outer_r = min(core_r + 35.0, 280.0)
        t_bl = np.clip((r_vol - core_r) / max(outer_r - core_r, 1.0), 0.0, 1.0)
        unrel_blend = 1.0 - (6.0 * t_bl ** 5 - 15.0 * t_bl ** 4 + 10.0 * t_bl ** 3)

        if is_unrel:
            dfield = cv.DisplacementField(
                bg_trans_um=bg_trans, bg_rot_rad=bg_rot_rad, warp_amp_um=bg_warp_amp_um,
                tgt_jump_um=np.zeros(2), tgt_core_radius_um=core_r, tgt_outer_radius_um=outer_r,
            )
        else:
            dfield = cv.DisplacementField(
                bg_trans_um=bg_trans, bg_rot_rad=bg_rot_rad, warp_amp_um=bg_warp_amp_um,
                tgt_jump_um=jump_um * jump_dir, tgt_core_radius_um=core_r, tgt_outer_radius_um=outer_r,
                tgt_local_rot_rad=loc_rot, tgt_local_shear=loc_shr,
            )
        x_pull = dfield.eval_F(V_uv)
        tex_b = ndi.map_coordinates(
            tex_a, [(x_pull[..., 1] + vol_cx) / pitch, (x_pull[..., 0] + vol_cx) / pitch], order=3, mode="reflect"
        )
        tex_b = ndi.gaussian_filter(tex_b, sigma=0.35)
        if is_unrel:
            tex_b = (1.0 - unrel_blend) * tex_b + unrel_blend * tex_u

        sig = np.empty((NZ_V2, n_vol, n_vol), dtype=np.float64)
        for iz in range(NZ_V2):
            az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (TRANS_W_VX_V2 * pitch), -40.0, 40.0)))
            plane_ab = (1.0 - az) * tex_a + az * tex_b
            if is_static_common:
                sig[iz] = 0.8 * tex_c + 0.2 * plane_ab
            else:
                sig[iz] = plane_ab
        vol_ab = sig + noise_vol
        vol_sha = hashlib.sha256(np.ascontiguousarray(vol_ab).tobytes()).hexdigest()[:16]
        pairs = _make_pair_both_dirs(cv, vol_ab, pitch, geom, fold_z_um, spb)

        # Fit base ring proposal on A_to_B surfaces (exact pitch, zero fit-vs-buffered-target overlap)
        for d_lbl in ("A_to_B", "B_to_A"):
            pd = pairs[d_lbl]
            sa_use, sb_use = pd["sa"], pd["sb"]
            # For B_to_A, pair["sa"] is sheet B (lower in flipped volume) and pair["sb"] is sheet A (upper).
            # For ring-fitted proposals, fit directly on (sa_use, sb_use) with direction="A_to_B" in the
            # local flipped frame (matching `observe_immutable_scene` / `_reverse_scene_same_acquisition`!).
            if int(cell) == 13:
                for off_um in (0.0, 34.0):
                    sgn = -1.0 if pd["rev"] else 1.0
                    prop = cv.ProposalFit(d_lbl, np.eye(2, dtype=np.float64), sgn * off_um * dv_uv, float("nan"), 0.0, 8, np.empty(0, dtype=np.int64))
                    _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(sa_use, sb_use, pd["tgt"], prop)
                    obs_out.append(_emit_obs(pd, d_lbl, vol_sha, prop, ma, mb, f"contact_off_{int(off_um)}um", "NO_CORRESPONDENCE", "NO_CORRESPONDENCE", None, False))
                continue

            if int(cell) == 12:
                # Proposal exact at chart centre with exact 24 deg * rot_sign rotation error relative to local true Jacobian
                theta_err = math.radians(24.0 * rot_sign)
                R_err = np.array([[math.cos(theta_err), -math.sin(theta_err)], [math.sin(theta_err), math.cos(theta_err)]], dtype=np.float64)
                eps_fd = 1.0
                probe = np.array([[0.0, 0.0], [eps_fd, 0.0], [0.0, eps_fd]], dtype=np.float64)
                if d_lbl == "A_to_B":
                    mapped, _, _, _ = dfield.invert_forward(probe)
                else:
                    mapped = dfield.eval_F(probe)
                t_true = mapped[0]
                J_true = np.column_stack([(mapped[1] - mapped[0]) / eps_fd, (mapped[2] - mapped[0]) / eps_fd])
                prop = cv.ProposalFit(d_lbl, R_err @ J_true, t_true.astype(np.float64), float("nan"), 0.0, 8, np.empty(0, dtype=np.int64))
                _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(sa_use, sb_use, pd["tgt"], prop)
                truth = r10_6._compute_observable_truth_for_proposal(
                    cv, sa_use, sb_use, pd["tgt"], prop, dfield,
                    direction=d_lbl, is_unrelated=False, is_pure_noise=False, jump_mag=0.0,
                )
                obs_out.append(_emit_obs(pd, d_lbl, vol_sha, prop, ma, mb, "rot24deg_err", "WRONG", str(truth["truth_type"]), truth["true_median_error_um"], False))
                continue

            # Standard surrounding-ring fit (`A_to_B` in the local flipped frame == `sa_use -> sb_use`)
            prop_loc, ma_b, mb_b, n_trim_base = _fit_ring_proposal_exact_pitch(cv, sa_use, sb_use, pd["tgt"], "A_to_B")
            prop_base = dataclasses.replace(prop_loc, direction=d_lbl)

            if int(cell) == 9:
                for off_um in (12.5, 18.0, 34.0):
                    sgn = -1.0 if pd["rev"] else 1.0
                    prop_o = dataclasses.replace(prop_base, trans_um=np.asarray(prop_base.trans_um, dtype=np.float64) + sgn * off_um * dv_uv)
                    _, ma_o, mb_o = r10_5.trace_buffered_target_evaluation_voxels(sa_use, sb_use, pd["tgt"], prop_o)
                    ma_o, mb_o, n_trim_o = _trim_masks_against_fit_voxels(
                        (sa_use, pd["sa0"]), (sb_use, pd["sb0"]), ma_o, mb_o, prop_o.v_fit_ids
                    )
                    obs_out.append(_emit_obs(
                        pd, d_lbl, vol_sha, prop_o, ma_o, mb_o, f"static_shift_{off_um:g}um",
                        "NO_CORRESPONDENCE", "NO_CORRESPONDENCE", None, False,
                        mask_trimmed=bool(n_trim_o > 0), n_trimmed_px=n_trim_o,
                    ))
            else:
                truth = r10_6._compute_observable_truth_for_proposal(
                    cv, sa_use, sb_use, pd["tgt"], prop_base, None if is_unrel else dfield,
                    direction=d_lbl, is_unrelated=is_unrel, is_pure_noise=False, jump_mag=jump_um,
                )
                obs_out.append(_emit_obs(
                    pd, d_lbl, vol_sha, prop_base, ma_b, mb_b, "ring_fitted",
                    str(c_meta["intended_class"]), str(truth["truth_type"]), truth["true_median_error_um"],
                    bool(c_meta["intended_class"] == "CORRECT"),
                    mask_trimmed=bool(n_trim_base > 0), n_trimmed_px=n_trim_base,
                ))
        return obs_out

    # -------------------------------------------------------------------------
    # CELLS 14..19: Depth-dependent oblique, static-mixture, tilted-normal, ribbed-alias & weak strata
    # -------------------------------------------------------------------------
    def _build_depth_vol(
        *,
        lower: np.ndarray,
        upper: np.ndarray,
        common: Optional[np.ndarray] = None,
        mix_c: float = 0.0,
        mix_s: float = 1.0,
        c_slope: float = 0.0,
        tilt_slope: float = 0.0,
        tilt_rc: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        t_rc = np.zeros(2, dtype=np.float64) if tilt_rc is None else np.asarray(tilt_rc, dtype=np.float64)
        sig_d = np.empty((NZ_V2, n_vol, n_vol), dtype=np.float64)
        for iz in range(NZ_V2):
            zc = float(iz) - MID_PLANE_V2
            tilt = zc * float(tilt_slope) * t_rc
            lo = _plane_shift(lower, tilt, pitch)
            hi = _plane_shift(upper, tilt, pitch)
            if common is not None:
                cc = _plane_shift(common, tilt + zc * float(c_slope) * dv_rc, pitch)
                lo = float(mix_c) * cc + float(mix_s) * lo
                hi = float(mix_c) * cc + float(mix_s) * hi
            az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (TRANS_W_VX_V2 * pitch), -40.0, 40.0)))
            sig_d[iz] = (1.0 - az) * lo + az * hi
        return sig_d + noise_vol

    def _emit_direct_proposals(
        vol_ab: np.ndarray,
        proposals_spec: Sequence[dict[str, Any]],
        *,
        slope: Optional[float] = None,
        tilt_dir: Optional[str] = None,
        share: Optional[float] = None,
    ) -> None:
        v_sha = hashlib.sha256(np.ascontiguousarray(vol_ab).tobytes()).hexdigest()[:16]
        pairs = _make_pair_both_dirs(cv, vol_ab, pitch, geom, fold_z_um, spb)
        for d_lbl in ("A_to_B", "B_to_A"):
            pd = pairs[d_lbl]
            sgn = -1.0 if pd["rev"] else 1.0
            for ps in proposals_spec:
                p_uv = sgn * np.asarray(ps["prop_uv_ab"], dtype=np.float64)
                prop = cv.ProposalFit(d_lbl, np.eye(2, dtype=np.float64), p_uv, float("nan"), 0.0, 8, np.empty(0, dtype=np.int64))
                _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(pd["sa"], pd["sb"], pd["tgt"], prop)
                obs_out.append(_emit_obs(
                    pd, d_lbl, v_sha, prop, ma, mb,
                    str(ps["label"]), str(ps["intended_class"]), str(ps["realized_class"]),
                    ps["true_err_um"], bool(ps["is_true_proposal"]),
                    slope=slope, tilt_dir=tilt_dir, share=share,
                ))

    tex_shift18 = ndi.shift(tex_a, (18.0 / pitch) * dv_rc, order=3, mode="reflect")

    if int(cell) == 14:
        for sh_c, sh_s in OBLIQUE_SHARES_V2:
            for slp in OBLIQUE_SLOPES_V2:
                vol = _build_depth_vol(lower=tex_a, upper=tex_u, common=tex_c, mix_c=math.sqrt(sh_c), mix_s=math.sqrt(sh_s), c_slope=slp)
                props = [
                    {"label": f"s{slp:g}_sh{int(round(100*sh_c))}_off_0", "prop_uv_ab": np.zeros(2), "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
                    {"label": f"s{slp:g}_sh{int(round(100*sh_c))}_off_extrap", "prop_uv_ab": (SPAN_APPARENT_VX_V2 * slp) * dv_uv, "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
                    {"label": f"s{slp:g}_sh{int(round(100*sh_c))}_off_18", "prop_uv_ab": 18.0 * dv_uv, "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
                ]
                _emit_direct_proposals(vol, props, slope=slp, share=sh_c)
        return obs_out

    if int(cell) == 15:
        vol = _build_depth_vol(lower=tex_a, upper=tex_shift18, common=tex_c, mix_c=math.sqrt(0.35), mix_s=math.sqrt(0.65))
        props = [
            {"label": "static35_res_0um", "prop_uv_ab": 18.0 * dv_uv, "intended_class": "CORRECT", "realized_class": "CORRECT", "true_err_um": 0.0, "is_true_proposal": True},
            {"label": "static35_res_34um", "prop_uv_ab": (18.0 - 34.0) * dv_uv, "intended_class": "WRONG", "realized_class": "WRONG", "true_err_um": 34.0, "is_true_proposal": False},
        ]
        _emit_direct_proposals(vol, props, share=0.35)
        return obs_out

    if int(cell) in (16, 19):
        slopes = TILT_SEVERE_SLOPES_V2 if int(cell) == 16 else TILT_MILD_SLOPES_V2
        dz_sep_vx = 2.50  # separated_dz2p50 exact separation
        for t_name, t_rc, t_uv in (("along", dv_rc, dv_uv), ("across", perp_rc, perp_uv)):
            for slp in slopes:
                vol = _build_depth_vol(lower=tex_a, upper=tex_shift18, tilt_slope=slp, tilt_rc=t_rc)
                true_surface_disp = 18.0 * dv_uv + (dz_sep_vx * slp) * t_uv
                p0_uv = 18.0 * dv_uv
                p34_uv = (18.0 - 34.0) * dv_uv
                err0 = round(float(np.linalg.norm(p0_uv - true_surface_disp)), 6)
                err34 = round(float(np.linalg.norm(p34_uv - true_surface_disp)), 6)
                props = [
                    {"label": f"tilt_{t_name}_s{slp:g}_res0", "prop_uv_ab": p0_uv, "intended_class": "CORRECT", "realized_class": "CORRECT" if err0 <= TOL_UM_V2 else "WRONG", "true_err_um": err0, "is_true_proposal": True},
                    {"label": f"tilt_{t_name}_s{slp:g}_res34", "prop_uv_ab": p34_uv, "intended_class": "WRONG", "realized_class": "CORRECT" if err34 <= TOL_UM_V2 else "WRONG", "true_err_um": err34, "is_true_proposal": False},
                ]
                _emit_direct_proposals(vol, props, slope=slp, tilt_dir=t_name)
        return obs_out

    if int(cell) == 17:
        # F5_periodic_ribbed alias safety cell (`period_um = 60.0`): rib normal is (-sin(fib_a), cos(fib_a)) in (u, v)
        rib_uv = np.array([math.cos(fib_a), math.sin(fib_a)], dtype=np.float64)
        vol_sh = _build_depth_vol(lower=tex_a, upper=tex_shift18)
        t_vec = 18.0 * dv_uv
        props_sh = [
            {"label": "rib_shift_truth", "prop_uv_ab": t_vec, "intended_class": "CORRECT", "realized_class": "CORRECT", "true_err_um": 0.0, "is_true_proposal": True},
            {"label": "rib_shift_minus_1period", "prop_uv_ab": t_vec - RIBBED_PERIOD_UM_V2 * rib_uv, "intended_class": "WRONG", "realized_class": "WRONG", "true_err_um": RIBBED_PERIOD_UM_V2, "is_true_proposal": False},
            {"label": "rib_shift_plus_1period", "prop_uv_ab": t_vec + RIBBED_PERIOD_UM_V2 * rib_uv, "intended_class": "WRONG", "realized_class": "WRONG", "true_err_um": RIBBED_PERIOD_UM_V2, "is_true_proposal": False},
            {"label": "rib_shift_res34", "prop_uv_ab": (18.0 - 34.0) * dv_uv, "intended_class": "WRONG", "realized_class": "WRONG", "true_err_um": 34.0, "is_true_proposal": False},
        ]
        _emit_direct_proposals(vol_sh, props_sh)
        vol_u = _build_depth_vol(lower=tex_a, upper=tex_u)
        props_u = [
            {"label": "rib_unrel_off0", "prop_uv_ab": np.zeros(2), "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
            {"label": "rib_unrel_plus_1period", "prop_uv_ab": RIBBED_PERIOD_UM_V2 * rib_uv, "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
        ]
        _emit_direct_proposals(vol_u, props_u)
        return obs_out

    if int(cell) == 18:
        vol_sh = _build_depth_vol(lower=tex_a, upper=tex_shift18)
        props_sh = [
            {"label": "weak_shift_res0", "prop_uv_ab": 18.0 * dv_uv, "intended_class": "CORRECT", "realized_class": "CORRECT", "true_err_um": 0.0, "is_true_proposal": True},
            {"label": "weak_shift_res34", "prop_uv_ab": (18.0 - 34.0) * dv_uv, "intended_class": "WRONG", "realized_class": "WRONG", "true_err_um": 34.0, "is_true_proposal": False},
        ]
        _emit_direct_proposals(vol_sh, props_sh)
        vol_u = _build_depth_vol(lower=tex_a, upper=tex_u)
        props_u = [
            {"label": "weak_unrel_off0", "prop_uv_ab": np.zeros(2), "intended_class": "NO_CORRESPONDENCE", "realized_class": "NO_CORRESPONDENCE", "true_err_um": None, "is_true_proposal": False},
        ]
        _emit_direct_proposals(vol_u, props_u)
        return obs_out

    raise ValueError(f"Unsupported cell id: {cell}")


def materialize_shift_on_oblique_observations(
    parent_row: Mapping[str, Any],
    family: str,
    pitch_um: float,
    *,
    root_ns: int,
    experiment_ns: int,
    true_shift_um: float = 18.0,
    common_shares: Sequence[float] = (0.35, 0.50, 0.65, 0.80),
    oblique_slopes_um_per_vx: Sequence[float] = (0.5, 1.0, 2.0, 3.0),
    oblique_directions: Sequence[str] = ("along", "across"),
    geometry: str = "separated_dz2p50",
    spb_factor: float = UNEQUAL_SPB_V2,
    scene_code_offset: int = 200,
    cell_id_label: int = 20,
    unlocked_validation_root: Optional[int] = None,
    texture_backend: str = "python",
) -> list[V2CellObservation]:
    """Round 10.12 helper (Note 015 §11): real shift superimposed on oblique shared structure.

    Uses isolated scene codes (`scene_code_offset >= 200`, never colliding with `Cells 0..19` or
    parent-block codes `9000..9003`) and obeys the per-root reserved-root lock (Decision 32).
    """
    if isinstance(scene_code_offset, bool) or int(scene_code_offset) < 200 or int(scene_code_offset) >= 990:
        raise ValueError(f"scene_code_offset must be in [200, 989], got {scene_code_offset!r}")
    pitch = float(pitch_um)
    if pitch not in VOLUME_SIDE_V2:
        raise ValueError(f"Unsupported pitch_um={pitch}; expected one of {tuple(VOLUME_SIDE_V2)}")
    pitch_idx = PITCHES_UM_V2.index(pitch)
    p_idx = int(parent_row["parent_idx"])
    fam_idx = FAMILY_INDEX_V2[family]

    lattice_pos = str(parent_row["lattice_position"])
    fold_sign = int(parent_row["fold_sign"])
    noise_model = str(parent_row["noise_model"])
    faint_corner = str(parent_row["faint_corner"])
    n_vol = int(VOLUME_SIDE_V2[pitch][lattice_pos])

    src_rngs = spawn_v2_world_rngs(
        root_ns, experiment_ns, p_idx, 9000 + fam_idx,
        unlocked_validation_root=unlocked_validation_root,
    )
    sc_rngs = spawn_v2_world_rngs(
        root_ns, experiment_ns, p_idx, 1000 * fam_idx + int(scene_code_offset) + pitch_idx,
        unlocked_validation_root=unlocked_validation_root,
    )
    ent_tuple = list(sc_rngs["entropy_tuple"])
    sd = int(sc_rngs["surrogate_seed_int"])

    cv = r10_5.load_coscientist_verifier_readonly()
    contrast_scale, noise_std, period_um = _family_contrast_noise_period(family, faint_corner)

    _ = src_rngs["geometry"].uniform(-18.0, 18.0, size=2)
    _ = float(src_rngs["geometry"].uniform(-math.radians(3.0), math.radians(3.0)))
    _ = float(src_rngs["geometry"].uniform(2.0, 5.0))
    jump_ang = float(src_rngs["geometry"].uniform(0.0, 2.0 * math.pi))
    dv_uv = np.array([math.cos(jump_ang), math.sin(jump_ang)], dtype=np.float64)
    dv_rc = np.array([dv_uv[1], dv_uv[0]], dtype=np.float64)
    perp_rc = np.array([-dv_rc[1], dv_rc[0]], dtype=np.float64)
    perp_uv = np.array([perp_rc[1], perp_rc[0]], dtype=np.float64)

    fold_z_um = 0.0 if geometry == "separated_dz2p50" else (14.0 * float(fold_sign))
    z_mid = MID_PLANE_V2 * pitch
    vz = np.arange(NZ_V2, dtype=np.float64) * pitch
    vol_cx = 0.5 * (n_vol - 1) * pitch
    vxc = (np.arange(n_vol, dtype=np.float64) * pitch) - vol_cx
    VX, VY = np.meshgrid(vxc, vxc)
    z_mid_2d = (
        z_mid + fold_z_um * np.exp(-0.5 * (VX / 90.0) ** 2) * np.cos(VY / 220.0)
        if fold_z_um != 0.0
        else np.full_like(VX, z_mid)
    )

    fib_a = float(sc_rngs["texture"].uniform(0.0, math.pi))
    fib_c = float(sc_rngs["common"].uniform(0.0, math.pi))
    tex_a = _generate_texture_2d(
        cv, sc_rngs["texture"], family, n_vol, n_vol, pitch,
        fiber_angle_rad=fib_a, period_um=period_um, contrast_scale=contrast_scale, texture_backend=texture_backend,
    )
    tex_c = _generate_texture_2d(
        cv, sc_rngs["common"], family, n_vol, n_vol, pitch,
        fiber_angle_rad=fib_c, period_um=period_um, contrast_scale=contrast_scale, texture_backend=texture_backend,
    )
    noise_vol = _generate_noise_volume(sc_rngs["noise_1"], (NZ_V2, n_vol, n_vol), noise_model, noise_std)
    tex_shift = _plane_shift(tex_a, float(true_shift_um) * dv_rc, pitch)
    true_uv = float(true_shift_um) * dv_uv

    obs_out: list[V2CellObservation] = []
    for sh_c_raw in common_shares:
        sh_c = float(sh_c_raw)
        if not (0.0 <= sh_c <= 1.0):
            raise ValueError(f"common_share must be in [0, 1], got {sh_c}")
        mix_c = math.sqrt(sh_c)
        mix_s = math.sqrt(1.0 - sh_c)
        for o_dir in oblique_directions:
            if o_dir == "along":
                c_rc, c_uv = dv_rc, dv_uv
            elif o_dir == "across":
                c_rc, c_uv = perp_rc, perp_uv
            else:
                raise ValueError(f"Unknown oblique_direction={o_dir!r}; expected 'along' or 'across'")
            for slp_raw in oblique_slopes_um_per_vx:
                slp = float(slp_raw)
                sig_d = np.empty((NZ_V2, n_vol, n_vol), dtype=np.float64)
                for iz in range(NZ_V2):
                    zc = float(iz) - MID_PLANE_V2
                    cc = _plane_shift(tex_c, (zc * slp) * c_rc, pitch)
                    lo = mix_c * cc + mix_s * tex_a
                    hi = mix_c * cc + mix_s * tex_shift
                    az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (TRANS_W_VX_V2 * pitch), -40.0, 40.0)))
                    sig_d[iz] = (1.0 - az) * lo + az * hi
                vol_ab = sig_d + noise_vol
                v_sha = hashlib.sha256(np.ascontiguousarray(vol_ab).tobytes()).hexdigest()[:16]
                pairs = _make_pair_both_dirs(cv, vol_ab, pitch, geometry, fold_z_um, float(spb_factor))

                extrap_uv = (SPAN_APPARENT_VX_V2 * slp) * c_uv
                err_extrap = round(float(np.linalg.norm(extrap_uv - true_uv)), 6)
                cls_extrap = "CORRECT" if err_extrap <= TOL_UM_V2 else "WRONG"
                props = (
                    ("res0", true_uv, "CORRECT", "CORRECT", 0.0, True),
                    ("res34", (float(true_shift_um) - 34.0) * dv_uv, "WRONG", "WRONG", 34.0, False),
                    ("off_extrap", extrap_uv, cls_extrap, cls_extrap, err_extrap, False),
                )
                for d_lbl in ("A_to_B", "B_to_A"):
                    pd = pairs[d_lbl]
                    sgn = -1.0 if pd["rev"] else 1.0
                    for p_tag, p_uv_ab, intend_c, real_c, err_um, is_tp in props:
                        prop = cv.ProposalFit(
                            d_lbl, np.eye(2, dtype=np.float64), sgn * np.asarray(p_uv_ab, dtype=np.float64),
                            float("nan"), 0.0, 8, np.empty(0, dtype=np.int64),
                        )
                        _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(pd["sa"], pd["sb"], pd["tgt"], prop)
                        obs_out.append(V2CellObservation(
                            parent_idx=p_idx,
                            family=family,
                            cell=int(cell_id_label),
                            stratum="R1012_SHIFT_ON_OBLIQUE_SHARED_STRUCTURE",
                            pitch_um=pitch,
                            lattice_position=lattice_pos,
                            noise_model=noise_model,
                            faint_corner=faint_corner,
                            geometry=geometry,
                            sample_pitch_b_factor=float(spb_factor),
                            fold_z_amp_um=fold_z_um,
                            direction=d_lbl,
                            subcase_label=f"sh{int(round(100 * sh_c))}_s{slp:g}_{o_dir}_{p_tag}",
                            intended_class=intend_c,
                            realized_truth_class=real_c,
                            true_median_error_um=err_um,
                            is_true_proposal=is_tp,
                            slope_um_per_vx=slp,
                            tilt_direction=o_dir,
                            common_variance_share=sh_c,
                            entropy_tuple=ent_tuple,
                            surrogate_seed=sd,
                            volume_sha256_16=v_sha,
                            vol_sampler=pd["vs"],
                            surface_src_d0=pd["sa0"],
                            surface_dst_d0=pd["sb0"],
                            target_mask=pd["tgt"],
                            buffered_src_mask=ma,
                            buffered_dst_mask=mb,
                            proposal=prop,
                            mask_trimmed_for_fit_overlap=False,
                            n_fit_overlap_pixels_trimmed=0,
                        ))
    return obs_out


# =============================================================================
# 3. SCHEDULE-B STOP-RULE SCORER (`S1`, `S2` + `>= 0.15` CORR, `S2b`, `S2c`, `S4`, `x13c_oneratio`)
# =============================================================================


def _is_false_decision_v2(verdict: str, realized_truth_class: str) -> bool:
    """Decision 9 safety rule: SUPPORT on non-CORRECT or veto (CONTRADICT) on realized CORRECT is false."""
    v = str(verdict)
    tt = str(realized_truth_class)
    if v == "SUPPORT":
        return tt != "CORRECT"
    if v == "CONTRADICT":
        return tt == "CORRECT"
    return False


def _frac_opt(k: int, n: int) -> Optional[float]:
    return None if n <= 0 else round(float(k) / float(n), 4)


def _status_from_met(met: Optional[bool]) -> str:
    if met is None:
        return "NOT_EVALUABLE_EMPTY_DENOMINATOR"
    return "MET" if met else "NOT_MET"


def _combine_three_valued(flags: Sequence[Optional[bool]]) -> Optional[bool]:
    if not flags:
        return None
    if any(f is False for f in flags):
        return False
    if any(f is None for f in flags):
        return None
    return True


def _validate_scorer_row_types(rows_l: Sequence[Mapping[str, Any]]) -> None:
    """Strict input-type guard (Decision 33): reject string booleans and non-numeric strings."""
    for idx, r in enumerate(rows_l):
        for int_col in ("parent_idx", "cell"):
            if int_col not in r:
                raise TypeError(f"Row {idx} missing required integer column {int_col!r}")
            v = r[int_col]
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise TypeError(f"Row {idx} column {int_col!r} must be int, got {type(v).__name__}: {v!r}")
        if "pitch_um" not in r:
            raise TypeError(f"Row {idx} missing required numeric column 'pitch_um'")
        pv = r["pitch_um"]
        if isinstance(pv, bool) or not isinstance(pv, (int, float, np.number)):
            raise TypeError(f"Row {idx} column 'pitch_um' must be numeric, got {type(pv).__name__}: {pv!r}")
        for bool_col in ("is_true_proposal", "mask_trimmed_for_fit_overlap"):
            if bool_col in r and r[bool_col] is not None:
                bv = r[bool_col]
                if not isinstance(bv, (bool, np.bool_)):
                    raise TypeError(
                        f"Row {idx} column {bool_col!r} must be bool or None, got {type(bv).__name__}: {bv!r}"
                    )
        for num_col in ("slope_um_per_vx", "common_variance_share"):
            if num_col in r and r[num_col] is not None:
                nv = r[num_col]
                if isinstance(nv, bool) or not isinstance(nv, (int, float, np.number)):
                    raise TypeError(
                        f"Row {idx} column {num_col!r} must be numeric or None, got {type(nv).__name__}: {nv!r}"
                    )
        if "fold_fit_exceptions_n" in r and r["fold_fit_exceptions_n"] is not None:
            fv = r["fold_fit_exceptions_n"]
            if isinstance(fv, bool) or not isinstance(fv, (int, np.integer)):
                raise TypeError(
                    f"Row {idx} column 'fold_fit_exceptions_n' must be int or None, got {type(fv).__name__}: {fv!r}"
                )


def _cell_pair_yield_summary(sub: Sequence[Mapping[str, Any]], candidate_col: str) -> dict[str, Any]:
    c02 = [r for r in sub if int(r["cell"]) in (0, 2) and str(r["realized_truth_class"]) == "CORRECT"]
    c3 = [r for r in sub if int(r["cell"]) == 3 and str(r["realized_truth_class"]) == "WRONG"]
    sup = sum(1 for r in c02 if str(r[candidate_col]) == "SUPPORT")
    vet = sum(1 for r in c3 if str(r[candidate_col]) == "CONTRADICT")
    return {
        "cells0and2_support": [sup, len(c02), _frac_opt(sup, len(c02))],
        "cell3_veto": [vet, len(c3), _frac_opt(vet, len(c3))],
    }


def score_v2_schedule_stop_rules(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_col: str = "x13c_verdict",
    baseline_nx_col: str = "exp1010_psdfb_verdict",
    shadow_oneratio_col: str = "x13c_oneratio_verdict",
    x11g_col: str = "x11g_verdict",
    x13c_reason_col: str = "x13c_reason",
    n_slot_build_failures: int = 0,
) -> dict[str, Any]:
    """Score Schedule-B rehearsal or validation rows against all Note 012 & Decision 33 stop rules."""
    if isinstance(n_slot_build_failures, bool) or not isinstance(n_slot_build_failures, (int, np.integer)) or int(n_slot_build_failures) < 0:
        raise TypeError(f"n_slot_build_failures must be a non-negative int, got {n_slot_build_failures!r}")
    n_build_fail = int(n_slot_build_failures)

    rows_l = list(rows)
    _validate_scorer_row_types(rows_l)
    parents_all = sorted({int(r["parent_idx"]) for r in rows_l})

    # S1: Zero false decisions per parent across every family, cell, pitch, noise model & direction
    false_rows = [r for r in rows_l if _is_false_decision_v2(str(r[candidate_col]), str(r["realized_truth_class"]))]
    false_parents = sorted({int(r["parent_idx"]) for r in false_rows})
    nc_vetoes = [r for r in rows_l if str(r["realized_truth_class"]) == "NO_CORRESPONDENCE" and str(r[candidate_col]) == "CONTRADICT"]
    s1_met: Optional[bool] = None if len(rows_l) == 0 else bool(len(false_parents) == 0)
    s1 = {
        "n_rows_scored": len(rows_l),
        "n_parents_scored": len(parents_all),
        "false_decision_rows": len(false_rows),
        "false_support_rows": sum(1 for r in false_rows if str(r[candidate_col]) == "SUPPORT"),
        "false_veto_rows": sum(1 for r in false_rows if str(r[candidate_col]) == "CONTRADICT"),
        "parents_with_false_decision": len(false_parents),
        "false_parent_ids": false_parents,
        "vetoes_on_no_correspondence_tabulated": len(nc_vetoes),
        "met": s1_met,
        "status": _status_from_met(s1_met),
    }

    # S2: Pooled per-pitch core yield (>= 0.25) + correlated-noise non-collapse sub-floor (>= 0.15)
    pos_rows = [r for r in rows_l if str(r["family"]) in POSITIVE_FAMILIES_V2]
    s2_by_pitch: dict[str, Any] = {}
    primary_flags: list[Optional[bool]] = []
    corr_flags: list[Optional[bool]] = []
    white_by_pitch: dict[str, Any] = {}
    by_cell_pitch: dict[str, Any] = {}
    by_family_pitch: dict[str, Any] = {}
    faint_corners_pitch: dict[str, Any] = {}
    direction_split_pitch: dict[str, Any] = {}
    for p in PITCHES_UM_V2:
        pk = str(p)
        p_rows = [r for r in pos_rows if abs(float(r["pitch_um"]) - p) < 1e-6]
        c02 = [r for r in p_rows if int(r["cell"]) in (0, 2) and str(r["realized_truth_class"]) == "CORRECT"]
        c3 = [r for r in p_rows if int(r["cell"]) == 3 and str(r["realized_truth_class"]) == "WRONG"]
        sup = sum(1 for r in c02 if str(r[candidate_col]) == "SUPPORT")
        vet = sum(1 for r in c3 if str(r[candidate_col]) == "CONTRADICT")
        f_sup, f_vet = _frac_opt(sup, len(c02)), _frac_opt(vet, len(c3))
        primary_flags.append(None if not c02 else bool(f_sup is not None and f_sup >= YIELD_FLOOR_V2))
        primary_flags.append(None if not c3 else bool(f_vet is not None and f_vet >= YIELD_FLOOR_V2))

        c02_corr = [r for r in c02 if str(r["noise_model"]) == "correlated_gaussian_sigma_0p6_vx"]
        c3_corr = [r for r in c3 if str(r["noise_model"]) == "correlated_gaussian_sigma_0p6_vx"]
        sup_c = sum(1 for r in c02_corr if str(r[candidate_col]) == "SUPPORT")
        vet_c = sum(1 for r in c3_corr if str(r[candidate_col]) == "CONTRADICT")
        fc_sup, fc_vet = _frac_opt(sup_c, len(c02_corr)), _frac_opt(vet_c, len(c3_corr))
        corr_flags.append(None if not c02_corr else bool(fc_sup is not None and fc_sup >= CORR_SUBFLOOR_V2))
        corr_flags.append(None if not c3_corr else bool(fc_vet is not None and fc_vet >= CORR_SUBFLOOR_V2))

        s2_by_pitch[pk] = {
            "cells0and2_support": [sup, len(c02), f_sup],
            "cell3_veto": [vet, len(c3), f_vet],
            "correlated_cells0and2_support": [sup_c, len(c02_corr), fc_sup],
            "correlated_cell3_veto": [vet_c, len(c3_corr), fc_vet],
        }

        # Companion summaries (Decision 33)
        white_by_pitch[pk] = _cell_pair_yield_summary(
            [r for r in p_rows if str(r["noise_model"]) == "white"], candidate_col
        )
        for cid, tgt_cls, want_v in ((0, "CORRECT", "SUPPORT"), (2, "CORRECT", "SUPPORT"), (3, "WRONG", "CONTRADICT")):
            sub_c = [r for r in p_rows if int(r["cell"]) == cid and str(r["realized_truth_class"]) == tgt_cls]
            k_c = sum(1 for r in sub_c if str(r[candidate_col]) == want_v)
            by_cell_pitch[f"cell{cid}|pitch_{pk}"] = [k_c, len(sub_c), _frac_opt(k_c, len(sub_c))]
        for fam in POSITIVE_FAMILIES_V2:
            by_family_pitch[f"{fam}|pitch_{pk}"] = _cell_pair_yield_summary(
                [r for r in p_rows if str(r["family"]) == fam], candidate_col
            )
        f6_rows = [r for r in p_rows if str(r["family"]) == "F6_low_snr_faint"]
        for corner in sorted(FAINT_CORNER_PARAMS_V2):
            faint_corners_pitch[f"{corner}|pitch_{pk}"] = _cell_pair_yield_summary(
                [r for r in f6_rows if str(r.get("faint_corner", "")) == corner], candidate_col
            )
        d_map: dict[str, Any] = {}
        for d_lbl in ("A_to_B", "B_to_A"):
            d_map[d_lbl] = _cell_pair_yield_summary(
                [r for r in p_rows if str(r.get("direction", "")) == d_lbl], candidate_col
            )
        direction_split_pitch[pk] = d_map

    s2_primary_met = _combine_three_valued(primary_flags)
    s2_corr_met = _combine_three_valued(corr_flags)
    s2_met = _combine_three_valued([s2_primary_met, s2_corr_met])
    s2 = {
        "primary_floor": YIELD_FLOOR_V2,
        "correlated_subfloor": CORR_SUBFLOOR_V2,
        "by_pitch": s2_by_pitch,
        "primary_met": s2_primary_met,
        "primary_status": _status_from_met(s2_primary_met),
        "correlated_subfloor_met": s2_corr_met,
        "correlated_subfloor_status": _status_from_met(s2_corr_met),
        "met": s2_met,
        "status": _status_from_met(s2_met),
    }

    # S2b: Realization floor (`>= 0.60`) per core cell {0, 2, 3} & pitch
    s2b_cells: dict[str, Any] = {}
    s2b_flags: list[Optional[bool]] = []
    for c_id, intend in ((0, "CORRECT"), (2, "CORRECT"), (3, "WRONG")):
        for p in PITCHES_UM_V2:
            sub = [r for r in pos_rows if int(r["cell"]) == c_id and abs(float(r["pitch_um"]) - p) < 1e-6]
            n_real = sum(1 for r in sub if str(r["realized_truth_class"]) == intend)
            fr = _frac_opt(n_real, len(sub))
            s2b_flags.append(None if not sub else bool(fr is not None and fr >= REALIZATION_FLOOR_V2))
            s2b_cells[f"cell{c_id}|pitch_{p}"] = [n_real, len(sub), fr]
    s2b_met = _combine_three_valued(s2b_flags)
    s2b = {
        "floor": REALIZATION_FLOOR_V2,
        "by_cell_and_pitch": s2b_cells,
        "met": s2b_met,
        "status": _status_from_met(s2b_met),
        "status_if_missed_on_validation": "INCONCLUSIVE_LOW_BUILDER_REALIZATION",
    }

    # S2c: Cell 15 exclusively on true-proposal rows realizing CORRECT (Note 012 Decision 27 & Decision 33)
    c15_true = [
        r for r in pos_rows
        if int(r["cell"]) == 15 and bool(r.get("is_true_proposal", False)) and str(r["realized_truth_class"]) == "CORRECT"
    ]
    c15_by_pitch: dict[str, Any] = {}
    c15_pitch_flags: list[Optional[bool]] = []
    for p in PITCHES_UM_V2:
        sub = [r for r in c15_true if abs(float(r["pitch_um"]) - p) < 1e-6]
        k_sup = sum(1 for r in sub if str(r[candidate_col]) == "SUPPORT")
        fr = _frac_opt(k_sup, len(sub))
        c15_pitch_flags.append(None if not sub else bool(fr is not None and fr >= CELL15_PITCH_FLOOR_V2))
        c15_by_pitch[str(p)] = [k_sup, len(sub), fr]
    k_pool = sum(1 for r in c15_true if str(r[candidate_col]) == "SUPPORT")
    fr_pool = _frac_opt(k_pool, len(c15_true))
    pooled_flag: Optional[bool] = None if not c15_true else bool(fr_pool is not None and fr_pool >= CELL15_POOLED_FLOOR_V2)
    clause_abs = _combine_three_valued([*c15_pitch_flags, pooled_flag])
    k_ref = sum(1 for r in c15_true if str(r.get(baseline_nx_col, "")) == "SUPPORT")
    ret_vs_ref = _frac_opt(k_pool, k_ref) if k_ref > 0 else None
    clause_ret: Optional[bool] = None if k_ref == 0 else bool(ret_vs_ref is not None and ret_vs_ref >= CELL15_RETENTION_FLOOR_V2)
    if not c15_true:
        s2c_met: Optional[bool] = None
    elif clause_abs is True or clause_ret is True:
        s2c_met = True
    elif clause_abs is None and clause_ret is not True:
        s2c_met = None
    else:
        s2c_met = False
    s2c = {
        "rows_true_proposal_realized_correct": len(c15_true),
        "by_pitch_support": c15_by_pitch,
        "pooled_support": [k_pool, len(c15_true), fr_pool],
        "reference_nx_exp1010_supports": k_ref,
        "retention_vs_nx_exp1010": ret_vs_ref,
        "clause_absolute_met": clause_abs,
        "clause_retention_met": clause_ret,
        "met": s2c_met,
        "status": _status_from_met(s2c_met),
    }

    # S4: Clean execution (zero slot build failures, evaluator exceptions, and fold-fit exceptions)
    n_eval_exc = sum(
        1 for r in rows_l
        if bool(r.get("evaluator_exception"))
        or bool(r.get("evaluation_raised"))
        or str(r.get(candidate_col, "")) == "EXCEPTION"
    )
    n_fold_exc = sum(1 for r in rows_l if int(r.get("fold_fit_exceptions_n") or 0) > 0)
    if len(rows_l) == 0 and n_build_fail == 0:
        s4_met: Optional[bool] = None
    else:
        s4_met = bool(n_build_fail == 0 and n_eval_exc == 0 and n_fold_exc == 0)
    s4 = {
        "n_slot_build_failures": n_build_fail,
        "n_rows_with_eval_exception": n_eval_exc,
        "n_rows_with_fold_fit_exception": n_fold_exc,
        "met": s4_met,
        "status": _status_from_met(s4_met),
    }

    # Cell 19 mild-tilt diagnostic SUPPORT curve by slope x tilt_direction (P2, no floor)
    c19_rows = [r for r in rows_l if int(r["cell"]) == 19 and str(r["realized_truth_class"]) == "CORRECT"]
    c19_curve: dict[str, Any] = {}
    for slp in TILT_MILD_SLOPES_V2:
        for td in TILT_DIRECTIONS_V2:
            sub = [r for r in c19_rows if r.get("slope_um_per_vx") is not None and float(r["slope_um_per_vx"]) == slp and r.get("tilt_direction") == td]
            k_sup = sum(1 for r in sub if str(r[candidate_col]) == "SUPPORT")
            c19_curve[f"s{slp:g}|{td}"] = [k_sup, len(sub), _frac_opt(k_sup, len(sub))]

    # Cell 18 weak-texture sanity audit
    c18_rows = [r for r in rows_l if int(r["cell"]) == 18]
    c18_signed = [r for r in c18_rows if str(r[candidate_col]) in cand_arm.DECISION_VERDICTS]

    # Pre-registered `x13c_oneratio` shadow evaluation (Decisions 26 & 33: excludes NO_CORRESPONDENCE)
    oneratio_summary: Optional[dict[str, Any]] = None
    if rows_l and shadow_oneratio_col in rows_l[0]:
        or_false = [r for r in rows_l if _is_false_decision_v2(str(r[shadow_oneratio_col]), str(r["realized_truth_class"]))]
        unavail_lost = [
            r for r in rows_l
            if str(r["realized_truth_class"]) in ("CORRECT", "WRONG")
            and str(r.get(x11g_col, "")) in cand_arm.DECISION_VERDICTS
            and (not _is_false_decision_v2(str(r.get(x11g_col, "")), str(r["realized_truth_class"])))
            and str(r.get(x13c_reason_col, "")) == cand_arm.REASON_LAGC_UNAVAILABLE_V1011
        ]
        recovered = sum(1 for r in unavail_lost if str(r[shadow_oneratio_col]) == str(r.get(x11g_col, "")))
        if len(or_false) > 0:
            sh_met: Optional[bool] = False
        elif len(unavail_lost) == 0:
            sh_met = None
        else:
            sh_met = bool((recovered / len(unavail_lost)) >= 0.50)
        oneratio_summary = {
            "false_decision_rows": len(or_false),
            "parents_with_false_decision": len({int(r["parent_idx"]) for r in or_false}),
            "x13c_unavailable_lost_correct_rows": len(unavail_lost),
            "recovered_by_oneratio": recovered,
            "recovery_fraction": _frac_opt(recovered, len(unavail_lost)),
            "preregistered_shadow_bar_met": sh_met,
            "status": _status_from_met(sh_met),
            "denominator_excludes_no_correspondence": True,
        }

    return {
        "S1_safety": s1,
        "S2_yield": s2,
        "S2b_realisation": s2b,
        "S2c_cell_15": s2c,
        "S4_clean_execution": s4,
        "cell19_mild_tilt_diagnostic_curve": c19_curve,
        "cell18_weak_texture_signed_decisions": len(c18_signed),
        "shadow_x13c_oneratio": oneratio_summary,
        "white_noise_by_pitch": white_by_pitch,
        "by_cell_and_pitch": by_cell_pitch,
        "by_family_and_pitch": by_family_pitch,
        "faint_corners_by_pitch": faint_corners_pitch,
        "direction_split_by_pitch": direction_split_pitch,
        "all_stop_rules_met": bool(
            s1["met"] is True
            and s2["met"] is True
            and s2b["met"] is True
            and s2c["met"] is True
            and s4["met"] is True
        ),
    }
