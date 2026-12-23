"""
CT-Only Target Alignment Verification Framework (Synthetic Vesuvius Papyrus Benchmark).

Tests whether a frozen displacement proposal fitted exclusively on surrounding tissue
holds inside a small target mask using only 3D CT intensities and sampled surface
geometry (positions, tangents, normals, validity masks, trilinear footprints).

Key guarantees enforced in code:
1. Strict fit-to-target disjointness: every positive bilinear, trilinear, filter-support,
   and searched-shift voxel contribution is traced in the common 3D integer voxel frame,
   asserting V_fit ∩ V_target == ∅.
2. Separate shared-voxel contamination tracking: measures V_target^A ∩ V_target^B(δ)
   and weighted noise-sharing overlap ρ_vox between the two target views.
3. Exact forward-truth verification: solves F(y) = y - d(y) = x via damped Newton-Raphson
   with Jacobian singularity / lost-support tracking and reports inverse residuals.
4. Separate scoring for no-correspondence cases (true_median_error_um = NaN; never
   assigned a fictitious displacement).
5. Strict separation between the verdict on the frozen original proposal and any
   separately reported refined displacement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import ndimage, optimize, stats


# =============================================================================
# Constants & Canonical Taxonomy
# =============================================================================

TOLERANCE_UM: float = 25.0
DOG_SIGMA_SMALL_UM: float = 12.0
DOG_SIGMA_LARGE_UM: float = 75.0
CONTROL_MIN_CORR: float = 0.15
PITCHES_UM: Tuple[float, float] = (8.640, 9.362)

# Tri-state verdicts on the frozen original proposal
VERDICT_SUPPORT = "SUPPORT"
VERDICT_CONTRADICT = "CONTRADICT"
VERDICT_ABSTAIN = "ABSTAIN"

# Explicit decision & abstention reason codes
REASON_SUPPORTED = "SUPPORTED_IN_TOLERANCE"
REASON_CONTRADICT_DISPLACED = "CONTRADICT_DISPLACED_CORRESPONDENCE"
REASON_CONTRADICT_LOW_CORR = "CONTRADICT_LOW_CORRELATION"
REASON_CONTRADICT_ABSENT = "CONTRADICT_ABSENT_CORRESPONDENCE"
REASON_CONTRADICT_PATCH_FAIL = "CONTRADICT_SURROUNDING_PATCH_FAIL"
REASON_ABSTAIN_MISSING_CORR = "ABSTAIN_MISSING_CORRELATION"
REASON_ABSTAIN_LOW_DOF = "ABSTAIN_LOW_EFFECTIVE_DOF"
REASON_ABSTAIN_WEAK_SNR = "ABSTAIN_WEAK_SIGNAL_SNR"
REASON_ABSTAIN_PERIODIC_AMBIG = "ABSTAIN_PERIODIC_OR_APERTURE_AMBIGUITY"
REASON_ABSTAIN_SHARED_VOXEL = "ABSTAIN_SHARED_VOXEL_CONTAMINATION"
REASON_ABSTAIN_POOR_PRECISION = "ABSTAIN_POOR_LOCALIZATION_PRECISION"
REASON_ABSTAIN_INSUFFICIENT_SUPPORT = "ABSTAIN_INSUFFICIENT_SUPPORT"


# =============================================================================
# Core Data Structures
# =============================================================================

@dataclass
class TrilinearFootprint:
    """Exact positive trilinear interpolation weights for a 2D surface grid in a 3D volume."""
    voxel_ids: np.ndarray        # (H, W, 8) int64 packed voxel IDs (-1 if invalid or weight == 0)
    weights: np.ndarray          # (H, W, 8) float32 strictly >= 0, sum == 1 for valid pixels
    volume_shape: Tuple[int, int, int]

    def voxels_for_mask(self, mask: np.ndarray) -> np.ndarray:
        """Return sorted unique 1D array of packed 3D voxel IDs with strictly positive weight."""
        if not np.any(mask):
            return np.empty(0, dtype=np.int64)
        ids = self.voxel_ids[mask]
        wts = self.weights[mask]
        pos = (ids >= 0) & (wts > 0.0)
        if not np.any(pos):
            return np.empty(0, dtype=np.int64)
        return np.unique(ids[pos])

    def weighted_voxel_vector(self, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (unique_voxel_ids, summed_positive_weights) over mask."""
        if not np.any(mask):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        ids = self.voxel_ids[mask].ravel()
        wts = self.weights[mask].ravel().astype(np.float64)
        pos = (ids >= 0) & (wts > 0.0)
        if not np.any(pos):
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        ids_p = ids[pos]
        wts_p = wts[pos]
        uniq, inv = np.unique(ids_p, return_inverse=True)
        acc = np.zeros(len(uniq), dtype=np.float64)
        np.add.at(acc, inv, wts_p)
        return uniq, acc


@dataclass
class SampledSurface:
    """One sampled 2D papyrus surface embedded in a common 3D CT volume."""
    name: str
    pitch_um: float                # 3D CT isotropic voxel pitch (h)
    sample_pitch_um: float         # 2D grid spacing on this surface (Delta_S)
    origin_uv_um: Tuple[float, float]  # (u0, v0) tangent coordinate of pixel (0, 0) in um
    positions_um: np.ndarray       # (H, W, 3) float64 3D coordinates (x, y, z) in um
    tangents_u: np.ndarray         # (H, W, 3) float64 unit tangent along col (x/u)
    tangents_v: np.ndarray         # (H, W, 3) float64 unit tangent along row (y/v)
    normals: np.ndarray            # (H, W, 3) float64 unit surface normal
    valid_mask: np.ndarray         # (H, W) bool validity mask
    footprint: TrilinearFootprint  # exact positive trilinear weights into common 3D volume
    intensities: np.ndarray        # (H, W) float64 sampled raw CT intensities
    uv_coords_um: np.ndarray       # (H, W, 2) float64 (u, v) tangent coordinates in um

    @property
    def shape(self) -> Tuple[int, int]:
        return self.intensities.shape

    def uv_to_rc(self, uv_um: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert physical (u, v) in um to continuous (row, col) grid coordinates."""
        u0, v0 = self.origin_uv_um
        col = (uv_um[..., 0] - u0) / self.sample_pitch_um
        row = (uv_um[..., 1] - v0) / self.sample_pitch_um
        return row, col


@dataclass
class ProposalFit:
    """Frozen displacement proposal fitted strictly on surrounding tissue."""
    direction: str                   # "A_to_B" or "B_to_A"
    affine_A: np.ndarray             # (2, 2) linear term d(x) = t + (A - I) x
    trans_um: np.ndarray             # (2,) translation term in um
    surrounding_zncc: float          # surrounding-only ZNCC at fitted warp
    fb_cycle_error_um: float         # surrounding forward-reverse cycle consistency median (um)
    n_surr_octants_valid: int
    v_fit_ids: np.ndarray            # sorted unique 3D voxel IDs touched by fitting (both directions)

    def predict_displacement(self, uv_um: np.ndarray) -> np.ndarray:
        """Evaluate frozen displacement d0(uv) in um for array (..., 2)."""
        lin = self.affine_A - np.eye(2)
        return np.einsum("ij,...j->...i", lin, uv_um) + self.trans_um

    def predict_partner_uv(self, uv_um: np.ndarray) -> np.ndarray:
        """Map source uv -> proposed partner uv: uv + d0(uv)."""
        return uv_um + self.predict_displacement(uv_um)


@dataclass
class TruthSummary:
    """Verified ground-truth summary for a synthetic target case."""
    case_type: str                     # "CORRECT", "WRONG", or "NO_CORRESPONDENCE"
    true_median_error_um: float        # NaN for NO_CORRESPONDENCE
    true_p95_error_um: float           # NaN for NO_CORRESPONDENCE
    n_target_pixels: int
    n_observable_landmarks: int
    lost_support_count: int
    lost_support_frac: float
    inv_residual_median_um: float
    inv_residual_p95_um: float
    inv_residual_max_um: float
    true_target_jump_um: float         # programmed perturbation magnitude (NaN for NO_CORRESPONDENCE)
    min_jacobian_det: float


@dataclass
class MethodDecision:
    """Standardized output for every control and alternative verification method."""
    method: str
    verdict: str                       # SUPPORT / CONTRADICT / ABSTAIN
    reason: str
    calibrated_score: float            # higher = stronger support for frozen proposal in [0, 1]
    error_estimate_um: float           # estimated physical error of frozen proposal (NaN if N/A)
    error_ci_low_um: float             # lower 95% bound (NaN if N/A)
    error_ci_high_um: float            # upper 95% bound (NaN if N/A)
    # Strictly separated refined displacement (NEVER conflated with verdict on frozen proposal)
    refined_shift_u_um: float = np.nan
    refined_shift_v_um: float = np.nan
    # Key diagnostics
    corr_at_proposal: float = np.nan
    corr_peak: float = np.nan
    peak_shift_um: float = np.nan
    n_valid_overlap: int = 0
    n_eff: float = np.nan
    snr_min: float = np.nan
    r_ceiling: float = np.nan
    p_null_exist: float = np.nan
    posterior_p_in: float = np.nan
    sidelobe_delta_ll: float = np.nan
    crlb_max_um: float = np.nan
    shared_voxel_overlap_rho: float = np.nan
    shared_voxel_count: int = 0


@dataclass
class SyntheticCase:
    """Complete synthetic test instance with surfaces, target mask, truth, and metadata."""
    case_id: str
    source_group: str
    pair_id: str
    split: str                         # "dev" or "test"
    texture_family: str
    scenario: str
    direction: str                     # "A_to_B" or "B_to_A"
    pitch_um: float
    delta_z_voxels: float
    target_shape: str
    target_radius_um: float
    surface_src: SampledSurface        # source surface carrying the target mask
    surface_dst: SampledSurface        # partner surface being tested
    target_mask: np.ndarray            # (H_src, W_src) bool fixed target mask on surface_src
    proposal: ProposalFit              # frozen proposal fitted strictly on surrounding tissue
    truth: TruthSummary
    v_target_ids: np.ndarray           # sorted unique 3D voxel IDs touched by target eval
    v_fit_target_intersection: int     # MUST be 0 (asserted)
    shared_voxel_count_at_proposal: int
    shared_voxel_rho_at_proposal: float
    reserved_ring_zncc: float          # negative-control diagnostic on non-target holdout ring
    reserved_ring_shift_um: float


# =============================================================================
# 1. Exact Trilinear / Bilinear Interpolation & Common-Frame Voxel Tracing
# =============================================================================

def pack_voxel_id(iz: np.ndarray, iy: np.ndarray, ix: np.ndarray,
                  shape: Tuple[int, int, int]) -> np.ndarray:
    """Pack integer (iz, iy, ix) coordinates into unique int64 voxel IDs."""
    _, Ny, Nx = shape
    return (iz.astype(np.int64) * Ny + iy.astype(np.int64)) * Nx + ix.astype(np.int64)


def sample_volume_trilinear(
    volume: np.ndarray,
    positions_um: np.ndarray,
    pitch_um: float,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, TrilinearFootprint, np.ndarray]:
    """
    Sample 3D CT volume at continuous 3D coordinates positions_um (H, W, 3) [x, y, z]
    using exact trilinear interpolation and record every strictly positive voxel contribution.
    """
    Nz, Ny, Nx = volume.shape
    H, W, _ = positions_um.shape

    ux = positions_um[..., 0] / pitch_um
    uy = positions_um[..., 1] / pitch_um
    uz = positions_um[..., 2] / pitch_um

    # Require interior bounds for full trilinear support
    in_bounds = (
        valid_mask
        & (ux >= 0.0) & (ux <= Nx - 1.0 - 1e-9)
        & (uy >= 0.0) & (uy <= Ny - 1.0 - 1e-9)
        & (uz >= 0.0) & (uz <= Nz - 1.0 - 1e-9)
    )

    ix0 = np.floor(np.clip(ux, 0.0, Nx - 2.0)).astype(np.int64)
    iy0 = np.floor(np.clip(uy, 0.0, Ny - 2.0)).astype(np.int64)
    iz0 = np.floor(np.clip(uz, 0.0, Nz - 2.0)).astype(np.int64)

    fx = np.clip(ux - ix0, 0.0, 1.0)
    fy = np.clip(uy - iy0, 0.0, 1.0)
    fz = np.clip(uz - iz0, 0.0, 1.0)

    intensities = np.zeros((H, W), dtype=np.float64)
    voxel_ids = np.full((H, W, 8), -1, dtype=np.int64)
    weights = np.zeros((H, W, 8), dtype=np.float32)

    corner_idx = 0
    for dz, wz in ((0, 1.0 - fz), (1, fz)):
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                w = (wx * wy * wz) * in_bounds
                pos = w > 1e-12
                iz = iz0 + dz
                iy = iy0 + dy
                ix = ix0 + dx
                vals = volume[iz, iy, ix]
                intensities += np.where(pos, w * vals, 0.0)
                vid = pack_voxel_id(iz, iy, ix, volume.shape)
                voxel_ids[..., corner_idx] = np.where(pos, vid, -1)
                weights[..., corner_idx] = np.where(pos, w.astype(np.float32), 0.0)
                corner_idx += 1

    fp = TrilinearFootprint(voxel_ids=voxel_ids, weights=weights, volume_shape=volume.shape)
    return intensities, fp, in_bounds


def bilinear_sample_and_support(
    field_2d: np.ndarray,
    valid_2d: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bilinearly sample 2D field at continuous (rows, cols).
    Returns:
      values: sampled float64 array of same shape as rows
      valid: bool array True iff ALL strictly positive bilinear corners are in-bounds & valid_2d
      touched_mask: (H, W) bool mask on field_2d of every pixel with strictly positive bilinear weight
    """
    H, W = field_2d.shape
    in_b = (rows >= 0.0) & (rows <= H - 1.0 - 1e-9) & (cols >= 0.0) & (cols <= W - 1.0 - 1e-9)
    r0 = np.floor(np.clip(rows, 0.0, H - 2.0)).astype(np.int64)
    c0 = np.floor(np.clip(cols, 0.0, W - 2.0)).astype(np.int64)
    fr = np.clip(rows - r0, 0.0, 1.0)
    fc = np.clip(cols - c0, 0.0, 1.0)

    values = np.zeros_like(rows, dtype=np.float64)
    all_pos_valid = in_b.copy()
    touched = np.zeros((H, W), dtype=bool)

    for dr, wr in ((0, 1.0 - fr), (1, fr)):
        for dc, wc in ((0, 1.0 - fc), (1, fc)):
            w = wr * wc
            pos = in_b & (w > 1e-12)
            rr = r0 + dr
            cc = c0 + dc
            c_valid = valid_2d[rr, cc]
            all_pos_valid &= (~pos) | c_valid
            values += np.where(pos & c_valid, w * field_2d[rr, cc], 0.0)
            if np.any(pos):
                touched[rr[pos], cc[pos]] = True

    values = np.where(all_pos_valid, values, 0.0)
    return values, all_pos_valid, touched


def gaussian_kernel_1d(sigma_px: float, truncate: float = 3.0) -> np.ndarray:
    """Explicit positive truncated 1D Gaussian kernel."""
    if sigma_px <= 1e-6:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(math.ceil(truncate * sigma_px)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_px) ** 2)
    k /= k.sum()
    return k


def mask_normalized_dog(
    image: np.ndarray,
    mask: np.ndarray,
    sample_pitch_um: float,
    sigma_small_um: float = DOG_SIGMA_SMALL_UM,
    sigma_large_um: float = DOG_SIGMA_LARGE_UM,
    truncate: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute mask-normalized Difference of Gaussians strictly using pixels inside `mask`.
    Pixels with mask == False receive EXACT weight 0 (zero leakage across mask boundary).

    Returns:
      dog: (H, W) float64 filtered image (0 outside valid mask)
      support_mask: (H, W) bool of input pixels that had strictly positive filter weight
                    in computing any output pixel in `mask` (equals `mask` itself!)
      dog_noise_gain_sq: theoretical L2^2 gain of white noise through the interior DoG kernel
    """
    m = mask.astype(np.float64)
    if not np.any(mask):
        return np.zeros_like(image, dtype=np.float64), np.zeros_like(mask, dtype=bool), 1.0

    s1 = sigma_small_um / sample_pitch_um
    s2 = sigma_large_um / sample_pitch_um
    k1 = gaussian_kernel_1d(s1, truncate=truncate)
    k2 = gaussian_kernel_1d(s2, truncate=truncate)

    def conv_sep(arr: np.ndarray, k: np.ndarray) -> np.ndarray:
        tmp = ndimage.convolve1d(arr, k, axis=0, mode="constant", cval=0.0)
        return ndimage.convolve1d(tmp, k, axis=1, mode="constant", cval=0.0)

    mi = m * image
    den1 = conv_sep(m, k1)
    num1 = conv_sep(mi, k1)
    den2 = conv_sep(m, k2)
    num2 = conv_sep(mi, k2)

    valid_out = mask & (den1 > 1e-8) & (den2 > 1e-8)
    g1 = np.zeros_like(image, dtype=np.float64)
    g2 = np.zeros_like(image, dtype=np.float64)
    g1[valid_out] = num1[valid_out] / den1[valid_out]
    g2[valid_out] = num2[valid_out] / den2[valid_out]
    dog = np.where(valid_out, g1 - g2, 0.0)

    # Exact white-noise variance gain ||K1 - K2||_2^2 in 2D
    r2 = len(k2) // 2
    k1_pad = np.zeros_like(k2)
    r1 = len(k1) // 2
    k1_pad[r2 - r1: r2 + r1 + 1] = k1
    K1 = np.outer(k1_pad, k1_pad)
    K2 = np.outer(k2, k2)
    dog_noise_gain_sq = float(np.sum((K1 - K2) ** 2))

    # Trace exact pixels that contributed positive weight to any valid_out pixel
    # Since K2 > 0 on stencil and we multiplied by `m`, any pixel with m=1 within stencil
    # of valid_out has positive weight -> subset of `mask`.
    support_mask = mask.copy()
    return dog, support_mask, dog_noise_gain_sq


def trace_filter_support_unmasked_leak_check(
    eval_mask: np.ndarray,
    full_valid_mask: np.ndarray,
    sample_pitch_um: float,
    sigma_large_um: float = DOG_SIGMA_LARGE_UM,
    truncate: float = 3.0,
) -> np.ndarray:
    """
    Trace which pixels of `full_valid_mask` would have strictly positive filter weight
    in `eval_mask` if DoG were naively applied on `full_valid_mask` instead of `eval_mask`.
    Used in unit tests to verify our voxel tracer catches filter-support leakage!
    """
    s2 = sigma_large_um / sample_pitch_um
    r2 = max(1, int(math.ceil(truncate * s2)))
    struct = np.ones((2 * r2 + 1, 2 * r2 + 1), dtype=bool)
    dilated = ndimage.binary_dilation(eval_mask, structure=struct)
    return dilated & full_valid_mask


def compute_shared_voxel_overlap(
    fp_src: TrilinearFootprint,
    mask_src: np.ndarray,
    fp_dst: TrilinearFootprint,
    mask_dst: np.ndarray,
) -> Tuple[int, float]:
    """
    Compute exact shared 3D voxel count and weighted cosine overlap rho_vox in [0, 1]
    between two target views in the common 3D voxel frame.
    rho_vox = sum_v W_A(v) W_B(v) / sqrt(sum_v W_A(v)^2 * sum_v W_B(v)^2)
    captures exact expected noise correlation induced by shared CT voxels.
    """
    id_a, w_a = fp_src.weighted_voxel_vector(mask_src)
    id_b, w_b = fp_dst.weighted_voxel_vector(mask_dst)
    if len(id_a) == 0 or len(id_b) == 0:
        return 0, 0.0
    common, idx_a, idx_b = np.intersect1d(id_a, id_b, assume_unique=True, return_indices=True)
    n_shared = int(len(common))
    if n_shared == 0:
        return 0, 0.0
    num = float(np.dot(w_a[idx_a], w_b[idx_b]))
    den = float(np.linalg.norm(w_a) * np.linalg.norm(w_b))
    rho = num / den if den > 0.0 else 0.0
    return n_shared, float(np.clip(rho, 0.0, 1.0))


def trace_target_evaluation_voxels(
    src: SampledSurface,
    dst: SampledSurface,
    target_mask: np.ndarray,
    proposal: ProposalFit,
    search_radius_um: float,
    search_step_um: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Trace EVERY strictly positive bilinear + trilinear + target-mask DoG voxel contribution
    across BOTH sheets and ALL searched shifts in the common 3D integer voxel frame.

    Returns:
      v_target_all: sorted unique 3D voxel IDs for target evaluation (A union B across all shifts)
      eval_mask_src: (H_src, W_src) bool mask of src pixels evaluated
      eval_mask_dst: (H_dst, W_dst) bool mask of dst pixels touched by any searched shift
    """
    eval_mask_src = target_mask & src.valid_mask
    if not np.any(eval_mask_src):
        return np.empty(0, dtype=np.int64), eval_mask_src, np.zeros(dst.shape, dtype=bool)

    src_uv = src.uv_coords_um[eval_mask_src]
    base_dst_uv = proposal.predict_partner_uv(src_uv)

    # Enumerate searched shifts (covering dense grid + extra 1-pixel margin for quadratic/affine)
    max_shift = search_radius_um + 1.5 * dst.sample_pitch_um
    n_steps = int(math.ceil(max_shift / search_step_um))
    offsets = np.linspace(-n_steps * search_step_um, n_steps * search_step_um, 2 * n_steps + 1)

    eval_mask_dst = np.zeros(dst.shape, dtype=bool)
    # Vectorized bounding sweep over shift grid corners + full grid to capture exact bilinear footprint
    for du in offsets:
        for dv in offsets:
            if du * du + dv * dv > (max_shift + search_step_um) ** 2:
                continue
            shifted_uv = base_dst_uv + np.array([du, dv])
            rr, cc = dst.uv_to_rc(shifted_uv)
            _, _, touched = bilinear_sample_and_support(dst.intensities, dst.valid_mask, rr, cc)
            eval_mask_dst |= touched

    # Because mask_normalized_dog is restricted strictly to eval_mask_src and eval_mask_dst,
    # their filtered voxel supports equal their trilinear voxel supports.
    v_src = src.footprint.voxels_for_mask(eval_mask_src)
    v_dst = dst.footprint.voxels_for_mask(eval_mask_dst)
    v_target_all = np.union1d(v_src, v_dst)
    return v_target_all, eval_mask_src, eval_mask_dst


# =============================================================================
# 2. Forward Truth Verification: Solve y - d(y) = x via Damped Newton-Raphson
# =============================================================================

class DisplacementField:
    """
    Analytic backward displacement field d(y) defined on B's tangent coordinates y = (u, v) in um,
    such that B(y) physically samples A(y - d(y)).
    Supports exact evaluation and Jacobian J_d(y) for Newton-Raphson inversion of F(y) = y - d(y) = x.
    """

    def __init__(
        self,
        bg_trans_um: np.ndarray,
        bg_rot_rad: float = 0.0,
        bg_scale: Tuple[float, float] = (1.0, 1.0),
        bg_shear: float = 0.0,
        warp_amp_um: float = 0.0,
        warp_freq_rad_per_um: float = 0.008,
        tgt_jump_um: Optional[np.ndarray] = None,
        tgt_core_radius_um: float = 110.0,
        tgt_outer_radius_um: float = 200.0,
        tgt_local_rot_rad: float = 0.0,
        tgt_local_shear: float = 0.0,
        fold_amp_um: float = 0.0,
        fold_width_um: float = 40.0,
    ):
        self.bg_trans_um = np.asarray(bg_trans_um, dtype=np.float64)
        c, s = math.cos(bg_rot_rad), math.sin(bg_rot_rad)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        S = np.array([[bg_scale[0], bg_shear], [0.0, bg_scale[1]]], dtype=np.float64)
        self.bg_lin = R @ S - np.eye(2)
        self.warp_amp_um = float(warp_amp_um)
        self.warp_freq = float(warp_freq_rad_per_um)
        self.tgt_jump_um = (
            np.zeros(2, dtype=np.float64) if tgt_jump_um is None else np.asarray(tgt_jump_um, dtype=np.float64)
        )
        self.tgt_core_r = float(tgt_core_radius_um)
        self.tgt_outer_r = float(tgt_outer_radius_um)
        cl, sl = math.cos(tgt_local_rot_rad), math.sin(tgt_local_rot_rad)
        Rl = np.array([[cl, -sl], [sl, cl]], dtype=np.float64)
        Sl = np.array([[1.0, tgt_local_shear], [0.0, 1.0]], dtype=np.float64)
        self.tgt_local_lin = Rl @ Sl - np.eye(2)
        self.fold_amp_um = float(fold_amp_um)
        self.fold_width_um = float(fold_width_um)

    def _bump(self, y: np.ndarray) -> np.ndarray:
        """Smooth C^2 flat-top bump: 1 for r <= tgt_core_r, 0 for r >= tgt_outer_r."""
        r = np.hypot(y[..., 0], y[..., 1])
        t = np.clip((r - self.tgt_core_r) / max(self.tgt_outer_r - self.tgt_core_r, 1e-6), 0.0, 1.0)
        # Quintic smoothstep: 1 - (6t^5 - 15t^4 + 10t^3)
        return 1.0 - (6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3)

    def eval_d(self, y: np.ndarray) -> np.ndarray:
        """Evaluate backward displacement d(y) for shape (..., 2)."""
        y = np.asarray(y, dtype=np.float64)
        d_bg = np.einsum("ij,...j->...i", self.bg_lin, y) + self.bg_trans_um

        if self.warp_amp_um != 0.0:
            w = self.warp_freq
            dw0 = self.warp_amp_um * np.sin(w * y[..., 1]) * np.cos(0.5 * w * y[..., 0])
            dw1 = self.warp_amp_um * np.sin(w * y[..., 0]) * np.cos(0.5 * w * y[..., 1])
            d_bg = d_bg + np.stack([dw0, dw1], axis=-1)

        bump = self._bump(y)[..., None]
        d_tgt = bump * (self.tgt_jump_um + np.einsum("ij,...j->...i", self.tgt_local_lin, y))

        if self.fold_amp_um != 0.0:
            # Localized fold-induced lateral compression/buckling inside target
            u = y[..., 0]
            sig = self.fold_width_um
            fold_u = self.fold_amp_um * np.tanh(u / sig) * np.exp(-0.5 * (y[..., 1] / (2.5 * sig)) ** 2)
            d_fold = np.stack([fold_u, np.zeros_like(fold_u)], axis=-1) * bump
            d_tgt = d_tgt + d_fold

        return d_bg + d_tgt

    def eval_F(self, y: np.ndarray) -> np.ndarray:
        """Evaluate F(y) = y - d(y) mapping B coordinates -> A coordinates."""
        return y - self.eval_d(y)

    def eval_jacobian_F(self, y: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        """Central finite-difference Jacobian J_F(y) of shape (..., 2, 2)."""
        y = np.asarray(y, dtype=np.float64)
        e0 = np.array([eps, 0.0])
        e1 = np.array([0.0, eps])
        dF_dy0 = (self.eval_F(y + e0) - self.eval_F(y - e0)) / (2.0 * eps)
        dF_dy1 = (self.eval_F(y + e1) - self.eval_F(y - e1)) / (2.0 * eps)
        return np.stack([dF_dy0, dF_dy1], axis=-1)

    def invert_forward(
        self,
        x_pts: np.ndarray,
        max_iter: int = 35,
        tol_um: float = 1e-7,
        min_det: float = 0.05,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve y - d(y) = x for each point x in x_pts (N, 2) using damped Newton-Raphson
        with multi-start recovery when initial Jacobian is near-singular.

        Returns:
          y_sol: (N, 2) solved coordinates on B
          residuals_um: (N,) ||(y_sol - d(y_sol)) - x||_2 in um
          det_J: (N,) det(J_F(y_sol))
          invertible: (N,) bool True iff converged with residual < 1e-3 um and det(J_F) > min_det
        """
        x_pts = np.asarray(x_pts, dtype=np.float64)
        N = x_pts.shape[0]
        # Smart initial guess: fixed-point approximation y0 = x + d(x)
        y = x_pts + self.eval_d(x_pts)

        for _ in range(max_iter):
            res = self.eval_F(y) - x_pts  # (N, 2)
            err = np.hypot(res[:, 0], res[:, 1])
            if np.all(err < tol_um):
                break
            active = err >= tol_um
            ya = y[active]
            ra = res[active]
            J = self.eval_jacobian_F(ya)  # (M, 2, 2)
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            # Regularize near-singular Jacobians for damped step
            safe_det = np.where(np.abs(det) < 1e-6, np.sign(det + 1e-12) * 1e-6, det)
            # 2x2 analytical inverse
            step_0 = (J[:, 1, 1] * ra[:, 0] - J[:, 0, 1] * ra[:, 1]) / safe_det
            step_1 = (-J[:, 1, 0] * ra[:, 0] + J[:, 0, 0] * ra[:, 1]) / safe_det
            step = np.stack([step_0, step_1], axis=-1)
            # Clip overly large step and backtrack
            step_norm = np.hypot(step[:, 0], step[:, 1])
            scale = np.minimum(1.0, 40.0 / np.maximum(step_norm, 1e-9))
            step = step * scale[:, None]

            y_cand = ya - step
            err_old = err[active]
            err_new = np.linalg.norm(self.eval_F(y_cand) - x_pts[active], axis=-1)
            # Simple half-step damping where needed
            worse = err_new > err_old
            if np.any(worse):
                y_half = ya[worse] - 0.5 * step[worse]
                err_half = np.linalg.norm(self.eval_F(y_half) - x_pts[active][worse], axis=-1)
                use_half = err_half < err_new[worse]
                y_cand_w = y_cand[worse]
                y_cand_w[use_half] = y_half[use_half]
                y_cand[worse] = y_cand_w
            y[active] = y_cand

        # Check residuals and Jacobian determinant
        final_res = np.linalg.norm(self.eval_F(y) - x_pts, axis=-1)
        J_final = self.eval_jacobian_F(y)
        det_J = J_final[:, 0, 0] * J_final[:, 1, 1] - J_final[:, 0, 1] * J_final[:, 1, 0]

        # Multi-start fallback for any non-converged points
        bad = np.where((final_res > 1e-3) | (det_J <= min_det))[0]
        if len(bad) > 0:
            for idx in bad:
                xi = x_pts[idx]
                best_y = y[idx]
                best_r = final_res[idx]
                best_d = det_J[idx]
                # Try 5x5 coarse offsets around x + bg_trans
                for du in (-60.0, -30.0, 0.0, 30.0, 60.0):
                    for dv in (-60.0, -30.0, 0.0, 30.0, 60.0):
                        y_try = xi + self.bg_trans_um + np.array([du, dv])
                        for _ in range(20):
                            r_try = self.eval_F(y_try) - xi
                            if np.hypot(r_try[0], r_try[1]) < 1e-8:
                                break
                            Jt = self.eval_jacobian_F(y_try)
                            dt = Jt[0, 0] * Jt[1, 1] - Jt[0, 1] * Jt[1, 0]
                            if abs(dt) < 1e-6:
                                break
                            st = np.array([
                                (Jt[1, 1] * r_try[0] - Jt[0, 1] * r_try[1]) / dt,
                                (-Jt[1, 0] * r_try[0] + Jt[0, 0] * r_try[1]) / dt,
                            ])
                            y_try = y_try - np.clip(st, -25.0, 25.0)
                        rn = float(np.linalg.norm(self.eval_F(y_try) - xi))
                        Jt = self.eval_jacobian_F(y_try)
                        dt = float(Jt[0, 0] * Jt[1, 1] - Jt[0, 1] * Jt[1, 0])
                        if dt > min_det and rn < best_r:
                            best_y, best_r, best_d = y_try, rn, dt
                y[idx] = best_y
                final_res[idx] = best_r
                det_J[idx] = best_d

        invertible = (final_res < 1e-3) & (det_J > min_det)
        return y, final_res, det_J, invertible


# =============================================================================
# 3. Seeded Multi-Family Synthetic Papyrus Texture & 3D CT Volume Generator
# =============================================================================

TEXTURE_FAMILIES_DEV = ("F1_aniso_fbm", "F2_gabor_lattice")
TEXTURE_FAMILIES_TEST = (
    "F3_voronoi_cellular",
    "F4_bandpass_warped",
    "F5_periodic_ribbed",
    "F6_low_snr_faint",
)


def _generate_2d_texture_field(
    rng: np.random.Generator,
    family: str,
    ny: int,
    nx: int,
    pitch_um: float,
    fiber_angle_rad: float = 0.0,
    period_um: float = 60.0,
    contrast_scale: float = 1.0,
) -> np.ndarray:
    """
    Generate realistic synthetic papyrus CT 2D material texture (mean ~ 0, unit baseline std
    scaled by `contrast_scale`) for distinct generative texture families.
    """
    fy = np.fft.fftfreq(ny, d=pitch_um)
    fx = np.fft.fftfreq(nx, d=pitch_um)
    FX, FY = np.meshgrid(fx, fy)
    ca, sa = math.cos(fiber_angle_rad), math.sin(fiber_angle_rad)
    U = ca * FX + sa * FY
    V = -sa * FX + ca * FY
    R = np.hypot(FX, FY) + 1e-9

    if family == "F1_aniso_fbm":
        # Anisotropic 1/f^beta papyrus fiber sheet + transverse cross-fibers
        white = rng.standard_normal((ny, nx))
        W = np.fft.fft2(white)
        aniso_r = np.hypot(2.2 * U, 0.7 * V) + 1e-4
        psd = (aniso_r ** -1.6) * np.exp(-(R * 12.0) ** 2) * (1.0 - np.exp(-(R * 250.0) ** 2))
        cross_r = np.hypot(0.8 * U, 1.8 * V) + 1e-4
        psd += 0.35 * (cross_r ** -1.5) * np.exp(-(R * 15.0) ** 2)
        field = np.fft.ifft2(W * np.sqrt(psd)).real

    elif family == "F2_gabor_lattice":
        # Superposition of localized oriented Gabor fiber segments + vascular pores
        field = np.zeros((ny, nx), dtype=np.float64)
        yy, xx = np.mgrid[0:ny, 0:nx] * pitch_um
        n_fibers = 75
        for _ in range(n_fibers):
            cx = rng.uniform(0, nx * pitch_um)
            cy = rng.uniform(0, ny * pitch_um)
            ang = fiber_angle_rad + rng.normal(0.0, 0.14) + (math.pi / 2.0 if rng.random() < 0.3 else 0.0)
            sig_par = rng.uniform(40.0, 130.0)
            sig_perp = rng.uniform(8.0, 22.0)
            freq = 1.0 / rng.uniform(28.0, 70.0)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            amp = rng.normal(0.0, 1.0)
            dx = xx - cx
            dy = yy - cy
            xp = math.cos(ang) * dx + math.sin(ang) * dy
            yp = -math.sin(ang) * dx + math.cos(ang) * dy
            env = np.exp(-0.5 * ((xp / sig_par) ** 2 + (yp / sig_perp) ** 2))
            field += amp * env * np.cos(2.0 * math.pi * freq * yp + phase)
        # Add fine pores
        pores = ndimage.gaussian_filter(rng.standard_normal((ny, nx)), sigma=14.0 / pitch_um)
        field = field + 0.45 * pores

    elif family == "F3_voronoi_cellular":
        # Fresh test family: cellular parenchyma walls (Worley/Voronoi ridge network) + speckles
        yy, xx = np.mgrid[0:ny, 0:nx] * pitch_um
        Lx, Ly = nx * pitch_um, ny * pitch_um
        n_cells = int((Lx * Ly) / (45.0 ** 2))
        pts_x = rng.uniform(0.0, Lx, size=n_cells)
        pts_y = rng.uniform(0.0, Ly, size=n_cells)
        # Compute distance to 1st and 2nd nearest cell center (edge ridges = d2 - d1)
        d1 = np.full((ny, nx), 1e9, dtype=np.float64)
        d2 = np.full((ny, nx), 1e9, dtype=np.float64)
        # Stretch slightly along fiber angle for realistic elongated parenchyma cells
        for px, py in zip(pts_x, pts_y):
            dx = xx - px
            dy = yy - py
            xp = ca * dx + sa * dy
            yp = -sa * dx + ca * dy
            dist = np.hypot(0.65 * xp, 1.45 * yp)
            m1 = dist < d1
            m2 = (~m1) & (dist < d2)
            d2 = np.where(m1, d1, np.where(m2, dist, d2))
            d1 = np.where(m1, dist, d1)
        walls = np.exp(-((d2 - d1) / 14.0) ** 2)
        # Add multi-scale vascular striations
        white = rng.standard_normal((ny, nx))
        striations = ndimage.gaussian_filter(white, sigma=(10.0 / pitch_um, 28.0 / pitch_um))
        field = walls + 0.55 * striations

    elif family == "F4_bandpass_warped":
        # Fresh test family: domain-warped multi-scale bandpass ridges + calcified inclusions
        base1 = np.fft.ifft2(
            np.fft.fft2(rng.standard_normal((ny, nx)))
            * np.exp(-0.5 * ((R - 1.0 / 48.0) / 0.012) ** 2)
        ).real
        wx = ndimage.gaussian_filter(rng.standard_normal((ny, nx)), sigma=90.0 / pitch_um)
        wy = ndimage.gaussian_filter(rng.standard_normal((ny, nx)), sigma=90.0 / pitch_um)
        wx = wx / (np.std(wx) + 1e-9) * (35.0 / pitch_um)
        wy = wy / (np.std(wy) + 1e-9) * (35.0 / pitch_um)
        yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
        warped = ndimage.map_coordinates(base1, [yy + wy, xx + wx], order=1, mode="reflect")
        # Sparse bright inclusions
        speckles = (rng.random((ny, nx)) < 0.008).astype(np.float64) * rng.uniform(1.5, 3.5, size=(ny, nx))
        speckles = ndimage.gaussian_filter(speckles, sigma=11.0 / pitch_um)
        field = warped / (np.std(warped) + 1e-9) + 0.6 * speckles / (np.std(speckles) + 1e-9)

    elif family == "F5_periodic_ribbed":
        # Fresh test family: strongly periodic parallel papyrus ribs (stress-tests ambiguity!)
        yy, xx = np.mgrid[0:ny, 0:nx] * pitch_um
        xp = ca * xx + sa * yy
        yp = -sa * xx + ca * yy
        phase = rng.uniform(0.0, 2.0 * math.pi)
        # Periodic ribs across yp with weak modulation along xp
        ribs = (
            np.cos(2.0 * math.pi * yp / period_um + phase)
            + 0.35 * np.cos(4.0 * math.pi * yp / period_um + 2.0 * phase + 0.4)
        )
        # Very weak non-periodic cross modulation (keeps realistic aperture/periodicity challenge)
        weak_2d = ndimage.gaussian_filter(rng.standard_normal((ny, nx)), sigma=22.0 / pitch_um)
        weak_2d /= (np.std(weak_2d) + 1e-9)
        field = ribs + 0.14 * weak_2d

    elif family == "F6_low_snr_faint":
        # Fresh test family: faint multi-scale fiber sheet with weak contrast
        white = rng.standard_normal((ny, nx))
        W = np.fft.fft2(white)
        psd = np.exp(-0.5 * ((R - 1.0 / 55.0) / 0.014) ** 2) * (1.0 + 1.5 * np.exp(-(U / 0.015) ** 2))
        field = np.fft.ifft2(W * np.sqrt(psd)).real

    else:
        raise ValueError(f"Unknown texture family: {family}")

    field = field - np.mean(field)
    std = float(np.std(field))
    if std > 1e-9:
        field = field / std
    return field * contrast_scale


def _make_target_mask(
    uv_um: np.ndarray,
    shape_name: str,
    radius_um: float,
    angle_rad: float = 0.0,
) -> np.ndarray:
    """Create fixed target mask on source surface in tangent coordinates (centered at 0)."""
    u = uv_um[..., 0]
    v = uv_um[..., 1]
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    up = ca * u + sa * v
    vp = -sa * u + ca * v

    if shape_name == "disk":
        return (u * u + v * v) <= radius_um ** 2
    elif shape_name == "strip":
        # Elongated strip (aspect ratio ~ 2.4:1, same approximate area as disk)
        rx = radius_um * 1.55
        ry = radius_um / 1.55
        return (np.abs(up) <= rx) & (np.abs(vp) <= ry)
    elif shape_name == "l_shape":
        # L-shaped non-convex mask (e.g. partial ink stroke / damaged corner)
        box = (np.abs(up) <= radius_um) & (np.abs(vp) <= radius_um)
        cut = (up > 0.15 * radius_um) & (vp > 0.15 * radius_um)
        return box & (~cut)
    else:
        raise ValueError(f"Unknown target shape: {shape_name}")


def _build_surface_grid(
    name: str,
    volume: np.ndarray,
    pitch_um: float,
    sample_pitch_um: float,
    grid_half_extent_um: float,
    z_center_um: float,
    fold_z_amp_um: float = 0.0,
    fold_z_sigma_um: float = 90.0,
    valid_mask_override: Optional[np.ndarray] = None,
    uv_shift_grid_um: Tuple[float, float] = (0.0, 0.0),
) -> SampledSurface:
    """Build a 2D sampled surface embedded in the 3D CT volume with tangents, normals, footprints."""
    Nz, Ny, Nx = volume.shape
    vol_cx = 0.5 * (Nx - 1) * pitch_um
    vol_cy = 0.5 * (Ny - 1) * pitch_um

    n_side = int(round(2.0 * grid_half_extent_um / sample_pitch_um)) + 1
    coords_1d = np.linspace(-grid_half_extent_um, grid_half_extent_um, n_side)
    U, V = np.meshgrid(coords_1d + uv_shift_grid_um[0], coords_1d + uv_shift_grid_um[1])
    uv_coords = np.stack([U, V], axis=-1)

    # 3D embedding: curved/folded z(u, v) = z_center + fold_z_amp * exp(-(u^2)/(2*sig^2)) * cos(v/180)
    if fold_z_amp_um != 0.0:
        Z = z_center_um + fold_z_amp_um * np.exp(-0.5 * (U / fold_z_sigma_um) ** 2) * np.cos(V / 220.0)
        dZ_du = fold_z_amp_um * (-U / (fold_z_sigma_um ** 2)) * np.exp(-0.5 * (U / fold_z_sigma_um) ** 2) * np.cos(V / 220.0)
        dZ_dv = fold_z_amp_um * np.exp(-0.5 * (U / fold_z_sigma_um) ** 2) * (-np.sin(V / 220.0) / 220.0)
    else:
        Z = np.full_like(U, z_center_um)
        dZ_du = np.zeros_like(U)
        dZ_dv = np.zeros_like(U)

    X = vol_cx + U
    Y = vol_cy + V
    positions = np.stack([X, Y, Z], axis=-1)

    # Compute orthonormal tangent vectors and unit normals
    tu = np.stack([np.ones_like(U), np.zeros_like(U), dZ_du], axis=-1)
    tu /= np.linalg.norm(tu, axis=-1, keepdims=True)
    tv_raw = np.stack([np.zeros_like(U), np.ones_like(U), dZ_dv], axis=-1)
    # Gram-Schmidt orthogonalize tv against tu
    tv = tv_raw - np.sum(tv_raw * tu, axis=-1, keepdims=True) * tu
    tv /= np.linalg.norm(tv, axis=-1, keepdims=True)
    normals = np.cross(tu, tv)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

    base_valid = np.ones((n_side, n_side), dtype=bool)
    if valid_mask_override is not None:
        base_valid &= valid_mask_override

    intensities, fp, in_bounds = sample_volume_trilinear(volume, positions, pitch_um, base_valid)
    return SampledSurface(
        name=name,
        pitch_um=pitch_um,
        sample_pitch_um=sample_pitch_um,
        origin_uv_um=(float(coords_1d[0] + uv_shift_grid_um[0]), float(coords_1d[0] + uv_shift_grid_um[1])),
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
# 4. Masked ZNCC, Effective DOF, SNR Estimation & Surrounding-Only Proposal Fitter
# =============================================================================

def masked_zncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray, min_valid: int = 16) -> Tuple[float, int]:
    """Compute masked zero-mean normalized cross-correlation."""
    n = int(np.sum(mask))
    if n < min_valid:
        return np.nan, n
    va = a[mask]
    vb = b[mask]
    ma = va - np.mean(va)
    mb = vb - np.mean(vb)
    da = float(np.dot(ma, ma))
    db = float(np.dot(mb, mb))
    if da <= 1e-12 or db <= 1e-12:
        return np.nan, n
    r = float(np.dot(ma, mb) / math.sqrt(da * db))
    return float(np.clip(r, -1.0, 1.0)), n


def estimate_effective_dof(
    a_2d: np.ndarray,
    b_2d: np.ndarray,
    mask_2d: np.ndarray,
    max_lag_px: int = 10,
) -> float:
    """
    Bartlett-Quenouille effective degrees of freedom N_eff for two 2D spatially
    autocorrelated fields on an arbitrary binary mask (handles gaps & irregular shapes).
    """
    n = int(np.sum(mask_2d))
    if n < 16:
        return float(max(1, n))

    # Crop tight bounding box
    ys, xs = np.where(mask_2d)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    m = mask_2d[y0:y1, x0:x1].astype(np.float64)
    a = np.where(m > 0.5, a_2d[y0:y1, x0:x1], 0.0)
    b = np.where(m > 0.5, b_2d[y0:y1, x0:x1], 0.0)
    a_mean = a.sum() / n
    b_mean = b.sum() / n
    a = np.where(m > 0.5, a - a_mean, 0.0)
    b = np.where(m > 0.5, b - b_mean, 0.0)
    va = float(np.sum(a * a))
    vb = float(np.sum(b * b))
    if va <= 1e-12 or vb <= 1e-12:
        return 1.0

    h, w = m.shape
    L = min(max_lag_px, max(2, min(h, w) // 2))
    ph = 1 << int(math.ceil(math.log2(h + L + 1)))
    pw = 1 << int(math.ceil(math.log2(w + L + 1)))

    FA = np.fft.rfft2(a, s=(ph, pw))
    FB = np.fft.rfft2(b, s=(ph, pw))
    FM = np.fft.rfft2(m, s=(ph, pw))

    ac_a = np.fft.irfft2(FA * np.conj(FA), s=(ph, pw))
    ac_b = np.fft.irfft2(FB * np.conj(FB), s=(ph, pw))
    ac_m = np.fft.irfft2(FM * np.conj(FM), s=(ph, pw))

    # Gather lags in [-L, L] x [-L, L]
    vif = 1.0
    min_overlap = max(10.0, 0.15 * n)
    var_a = va / n
    var_b = vb / n
    for dy in range(-L, L + 1):
        iy = dy % ph
        for dx in range(-L, L + 1):
            if dy == 0 and dx == 0:
                continue
            r_lag = math.hypot(dy, dx)
            if r_lag > L:
                continue
            ix = dx % pw
            cnt = float(ac_m[iy, ix])
            if cnt < min_overlap:
                continue
            ra = float(ac_a[iy, ix]) / (cnt * var_a)
            rb = float(ac_b[iy, ix]) / (cnt * var_b)
            # Bartlett triangular taper to prevent finite-sample lag variance inflation
            taper = max(0.0, 1.0 - r_lag / (L + 1.0))
            vif += taper * (cnt / n) * np.clip(ra, -1.0, 1.0) * np.clip(rb, -1.0, 1.0)

    vif = max(1.0, vif)
    return float(max(2.0, n / vif))


def _footprint_unit_noise_variances(
    fp: TrilinearFootprint,
    eval_mask_2d: np.ndarray,
    filter_mask_2d: np.ndarray,
    sample_pitch_um: float,
    sigma_small_um: float = DOG_SIGMA_SMALL_UM,
    sigma_large_um: float = DOG_SIGMA_LARGE_UM,
    n_probes: int = 32,
) -> Tuple[float, float, bool]:
    """
    Compute expected unit-variance iid 3D voxel noise variance after:
      (1) 3x3 Immerkaer Laplacian on interior of `eval_mask_2d` (or raw variance if too small), and
      (2) mask-normalized DoG (filtered strictly over `filter_mask_2d`, evaluated over `eval_mask_2d`).
    Uses deterministic fixed-seed Rademacher (+1/-1) probes on the exact unique 3D voxel IDs
    touched by the surface footprint, removing subpixel trilinear phase bias (e.g. half-voxel
    sampling where 3x3 Laplacian variance drops by up to 36x while DoG variance drops by ~2x).
    """
    union_mask = eval_mask_2d | filter_mask_2d
    ys, xs = np.where(union_mask)
    if len(ys) < 16:
        return 36.0, 1.0, False
    r0 = max(0, int(ys.min()) - 1)
    r1 = min(eval_mask_2d.shape[0], int(ys.max()) + 2)
    c0 = max(0, int(xs.min()) - 1)
    c1 = min(eval_mask_2d.shape[1], int(xs.max()) + 2)

    sub_eval = eval_mask_2d[r0:r1, c0:c1]
    sub_filt = filter_mask_2d[r0:r1, c0:c1]
    sub_ids = fp.voxel_ids[r0:r1, c0:c1]
    sub_w = fp.weights[r0:r1, c0:c1]
    bh, bw = sub_eval.shape

    valid_vox = sub_ids >= 0
    uniq_ids, inv = np.unique(sub_ids[valid_vox], return_inverse=True)
    n_u = len(uniq_ids)
    if n_u == 0:
        return 36.0, 1.0, False

    idx_map = np.zeros_like(sub_ids, dtype=np.int64)
    idx_map[valid_vox] = inv

    prng = np.random.default_rng(123456789)
    Z = prng.choice((-1.0, 1.0), size=(n_probes, n_u))
    raw_k = np.zeros((n_probes, bh, bw), dtype=np.float64)
    for m in range(8):
        wm = np.where(valid_vox[..., m], sub_w[..., m], 0.0)
        raw_k += Z[:, idx_map[..., m]] * wm[None, :, :]

    K_lap = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    interior = ndimage.binary_erosion(sub_eval, structure=np.ones((3, 3), dtype=bool))
    use_lap = int(np.sum(interior)) >= 12
    if use_lap:
        lap_k = ndimage.convolve(raw_k, K_lap[None, :, :], mode="constant", cval=0.0)
        var_lap_unit = float(np.mean(lap_k[:, interior] ** 2))
    else:
        vals_r = raw_k[:, sub_eval]
        vals_r = vals_r - np.mean(vals_r, axis=1, keepdims=True)
        var_lap_unit = float(np.mean(vals_r ** 2))

    sig1 = sigma_small_um / sample_pitch_um
    sig2 = sigma_large_um / sample_pitch_um
    m_f = sub_filt.astype(np.float64)
    w1 = ndimage.gaussian_filter(m_f, sigma=sig1, mode="constant", cval=0.0)
    w2 = ndimage.gaussian_filter(m_f, sigma=sig2, mode="constant", cval=0.0)
    m_valid = sub_filt & (w1 > 1e-6) & (w2 > 1e-6)
    eval_valid = sub_eval & m_valid
    if int(np.sum(eval_valid)) < 8:
        return max(var_lap_unit, 1e-9), 1.0, use_lap

    raw_masked = raw_k * m_f[None, :, :]
    g1 = ndimage.gaussian_filter(raw_masked, sigma=(0.0, sig1, sig1), mode="constant", cval=0.0) / np.where(m_valid, w1, 1.0)[None, :, :]
    g2 = ndimage.gaussian_filter(raw_masked, sigma=(0.0, sig2, sig2), mode="constant", cval=0.0) / np.where(m_valid, w2, 1.0)[None, :, :]
    dog_k = g1 - g2
    vals_d = dog_k[:, eval_valid]
    vals_d = vals_d - np.mean(vals_d, axis=1, keepdims=True)
    var_dog_unit = float(np.mean(vals_d ** 2))
    return max(var_lap_unit, 1e-9), max(var_dog_unit, 1e-9), use_lap


def estimate_single_sheet_snr(
    raw_2d: np.ndarray,
    dog_2d: np.ndarray,
    mask_2d: np.ndarray,
    dog_noise_gain_sq: float,
    footprint: Optional[TrilinearFootprint] = None,
    sample_pitch_um: Optional[float] = None,
    filter_mask_2d: Optional[np.ndarray] = None,
    n_probes: int = 32,
) -> Tuple[float, float, float]:
    """
    Estimate single-sheet noise floor (from 2D Laplacian MAD on raw CT intensities)
    and resulting signal-to-noise ratio in the DoG passband.

    When `footprint` and `sample_pitch_um` are provided, propagates unit-variance 3D
    voxel noise through the exact trilinear footprint, 3x3 Laplacian, and mask-normalized
    DoG filter so the noise-floor estimate is unbiased across arbitrary subpixel phases,
    curved folds, and unequal sampling pitches.

    Returns:
      snr_dog: estimated signal-to-noise variance ratio in DoG band
      sigma_noise_vox: estimated 3D voxel-level raw noise std (or 2D sheet noise std if no footprint)
      var_dog: empirical variance of DoG inside mask
    """
    n = int(np.sum(mask_2d))
    if n < 16:
        return 0.0, np.nan, 0.0

    K_lap = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    interior = ndimage.binary_erosion(mask_2d, structure=np.ones((3, 3), dtype=bool))
    has_interior = int(np.sum(interior)) >= 12
    var_dog = float(np.var(dog_2d[mask_2d]))

    if footprint is not None and sample_pitch_um is not None:
        fmask = mask_2d if filter_mask_2d is None else filter_mask_2d
        var_lap_unit, var_dog_unit, use_lap = _footprint_unit_noise_variances(
            footprint, mask_2d, fmask, sample_pitch_um, n_probes=n_probes
        )
        if use_lap and has_interior:
            lap = ndimage.convolve(raw_2d, K_lap, mode="constant", cval=0.0)
            vals = lap[interior]
            mad = float(np.median(np.abs(vals - np.median(vals))))
            sigma_vox = (mad / 0.67448975) / math.sqrt(var_lap_unit)
        else:
            vals = raw_2d[mask_2d]
            mad = float(np.median(np.abs(vals - np.median(vals))))
            sigma_vox = (mad / 0.67448975) / math.sqrt(var_lap_unit)
        var_noise_dog = max(1e-12, var_dog_unit * (sigma_vox ** 2))
        var_sig_dog = max(0.0, var_dog - var_noise_dog)
        snr_dog = var_sig_dog / var_noise_dog
        return float(snr_dog), float(sigma_vox), float(var_dog)

    if has_interior:
        lap = ndimage.convolve(raw_2d, K_lap, mode="constant", cval=0.0)
        vals = lap[interior]
        mad = float(np.median(np.abs(vals - np.median(vals))))
        sigma_raw = (mad / 0.67448975) / 6.0
    else:
        sigma_raw = float(np.std(raw_2d[mask_2d])) * 0.5

    var_noise_dog = max(1e-12, dog_noise_gain_sq * (sigma_raw ** 2))
    var_sig_dog = max(0.0, var_dog - var_noise_dog)
    snr_dog = var_sig_dog / var_noise_dog
    return float(snr_dog), float(sigma_raw), float(var_dog)


def fit_surrounding_proposal_bidirectional(
    surf_a: SampledSurface,
    surf_b: SampledSurface,
    direction: str,
    target_voxels_exclude: np.ndarray,
    search_radius_um: float = 55.0,
) -> Tuple[ProposalFit, float, float]:
    """
    Fit and select bidirectional displacement proposals (A->B and B->A) strictly using
    surrounding tissue whose 3D trilinear voxel footprints are 100% DISJOINT from
    `target_voxels_exclude`.

    Also computes a negative-control reserved non-target ring check to demonstrate that
    a reserved region containing zero target pixels cannot validate the target.

    Returns:
      proposal: ProposalFit for requested `direction`
      reserved_ring_zncc: ZNCC on an independent non-target reserved octant
      reserved_ring_shift_um: peak shift on that non-target reserved octant
    """
    exclude_set_arr = np.asarray(target_voxels_exclude, dtype=np.int64)

    def _disjoint_mask(surf: SampledSurface) -> np.ndarray:
        """Exclude every pixel whose positive trilinear footprint touches target_voxels_exclude."""
        if len(exclude_set_arr) == 0:
            return surf.valid_mask.copy()
        ids = surf.footprint.voxel_ids  # (H, W, 8)
        wts = surf.footprint.weights
        pos = (ids >= 0) & (wts > 0.0)
        # Fast vectorized membership check
        touches = np.isin(ids, exclude_set_arr) & pos
        pixel_touches = np.any(touches, axis=-1)
        return surf.valid_mask & (~pixel_touches)

    fit_mask_a = _disjoint_mask(surf_a)
    fit_mask_b = _disjoint_mask(surf_b)

    # Also keep a clean inner radial guard so fitting stays in the surrounding annulus
    # and carve out 1 reserved non-target sector (for negative-control demo)
    ra = np.hypot(surf_a.uv_coords_um[..., 0], surf_a.uv_coords_um[..., 1])
    rb = np.hypot(surf_b.uv_coords_um[..., 0], surf_b.uv_coords_um[..., 1])
    ang_a = np.arctan2(surf_a.uv_coords_um[..., 1], surf_a.uv_coords_um[..., 0])

    # Reserved non-target region: outer ring sector [-pi/8, pi/8] with r in [260, 430] um
    reserved_mask_a = fit_mask_a & (ra >= 260.0) & (ra <= 430.0) & (np.abs(ang_a) <= math.pi / 8.0)

    # Surrounding fitting uses only pixels disjoint from target_voxels_exclude
    # Compute mask-normalized DoG strictly inside fit_mask_a and fit_mask_b (zero target leakage!)
    dog_a, _, _ = mask_normalized_dog(surf_a.intensities, fit_mask_a, surf_a.sample_pitch_um)
    dog_b, _, _ = mask_normalized_dog(surf_b.intensities, fit_mask_b, surf_b.sample_pitch_um)

    def _fit_one_direction(
        s_src: SampledSurface,
        s_dst: SampledSurface,
        d_src: np.ndarray,
        d_dst: np.ndarray,
        m_src: np.ndarray,
        m_dst: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, int]:
        """Fit 2D affine displacement from s_src to s_dst using 8 surrounding octants."""
        u_s = s_src.uv_coords_um[..., 0]
        v_s = s_src.uv_coords_um[..., 1]
        r_s = np.hypot(u_s, v_s)
        ang_s = np.arctan2(v_s, u_s)

        # Coarse-to-fine octant matching on surrounding annulus
        # Step 1: Global translation initialization on surrounding annulus
        step_coarse = max(s_dst.sample_pitch_um, 9.0)
        n_c = int(math.ceil(search_radius_um / step_coarse))
        offs_c = np.linspace(-n_c * step_coarse, n_c * step_coarse, 2 * n_c + 1)

        # Subsample surrounding annulus points for fast coarse global shift
        surr_ring = m_src & (r_s >= 220.0) & (r_s <= 450.0)
        pts_idx = np.argwhere(surr_ring)
        if len(pts_idx) > 1200:
            sel = pts_idx[::max(1, len(pts_idx) // 1200)]
        else:
            sel = pts_idx
        sub_uv = s_src.uv_coords_um[sel[:, 0], sel[:, 1]]
        sub_val = d_src[sel[:, 0], sel[:, 1]]

        best_r = -2.0
        best_t = np.zeros(2, dtype=np.float64)
        for du in offs_c:
            for dv in offs_c:
                if du * du + dv * dv > (search_radius_um + step_coarse) ** 2:
                    continue
                rr, cc = s_dst.uv_to_rc(sub_uv + np.array([du, dv]))
                b_val, b_ok, _ = bilinear_sample_and_support(d_dst, m_dst, rr, cc)
                r_val, _ = masked_zncc(sub_val, b_val, b_ok, min_valid=40)
                if not np.isnan(r_val) and r_val > best_r:
                    best_r = r_val
                    best_t = np.array([du, dv], dtype=np.float64)

        # Step 2: Refine per-octant shifts around best_t (8 octants around annulus)
        oct_centers = []
        oct_disps = []
        oct_weights = []
        step_fine = s_dst.sample_pitch_um * 0.75
        offs_f = np.linspace(-3.0 * step_fine, 3.0 * step_fine, 7)

        for k in range(8):
            a0 = -math.pi + k * (math.pi / 4.0)
            a1 = a0 + (math.pi / 4.0)
            omask = surr_ring & (ang_s >= a0) & (ang_s < a1)
            if np.sum(omask) < 40:
                continue
            ouv = s_src.uv_coords_um[omask]
            oval = d_src[omask]
            grid_r = np.full((len(offs_f), len(offs_f)), -2.0)
            for iu, du in enumerate(offs_f):
                for iv, dv in enumerate(offs_f):
                    rr, cc = s_dst.uv_to_rc(ouv + best_t + np.array([du, dv]))
                    bv, bok, _ = bilinear_sample_and_support(d_dst, m_dst, rr, cc)
                    rv, _ = masked_zncc(oval, bv, bok, min_valid=30)
                    if not np.isnan(rv):
                        grid_r[iu, iv] = rv
            imax = np.unravel_index(int(np.argmax(grid_r)), grid_r.shape)
            rmax = float(grid_r[imax])
            if rmax < 0.08:
                continue
            du_ref, dv_ref = offs_f[imax[0]], offs_f[imax[1]]
            # Quadratic subpixel refinement in 3x3
            if 0 < imax[0] < len(offs_f) - 1 and 0 < imax[1] < len(offs_f) - 1:
                patch = grid_r[imax[0] - 1: imax[0] + 2, imax[1] - 1: imax[1] + 2]
                if np.all(patch > -1.5):
                    du_q, dv_q = _quad_subpixel_offset(patch)
                    if abs(du_q) <= 1.0 and abs(dv_q) <= 1.0:
                        du_ref += du_q * step_fine
                        dv_ref += dv_q * step_fine

            oct_centers.append(np.mean(ouv, axis=0))
            oct_disps.append(best_t + np.array([du_ref, dv_ref]))
            oct_weights.append(max(rmax, 0.05))

        if len(oct_centers) >= 4:
            X_pts = np.asarray(oct_centers)   # (K, 2)
            D_pts = np.asarray(oct_disps)     # (K, 2)
            W_pts = np.asarray(oct_weights)
            # Weighted least squares for d(x) = t + L x with mild ridge on L
            Phi = np.column_stack([X_pts, np.ones(len(X_pts))])  # (K, 3)
            W_mat = np.diag(W_pts)
            reg = np.diag([1e-6, 1e-6, 0.0])
            sol = np.linalg.solve(Phi.T @ W_mat @ Phi + reg, Phi.T @ W_mat @ D_pts)  # (3, 2)
            L_mat = sol[:2, :].T  # (2, 2)
            t_vec = sol[2, :]
            A_mat = np.eye(2) + L_mat
        else:
            A_mat = np.eye(2)
            t_vec = best_t

        # Evaluate overall surrounding ZNCC at fitted affine model
        pred_uv = sub_uv + np.einsum("ij,nj->ni", A_mat - np.eye(2), sub_uv) + t_vec
        rr, cc = s_dst.uv_to_rc(pred_uv)
        bv, bok, _ = bilinear_sample_and_support(d_dst, m_dst, rr, cc)
        surr_r, _ = masked_zncc(sub_val, bv, bok, min_valid=30)
        return A_mat, t_vec, float(0.0 if np.isnan(surr_r) else surr_r), len(oct_centers)

    # Fit BOTH directions strictly on surrounding tissue
    A_ab, t_ab, r_ab, k_ab = _fit_one_direction(surf_a, surf_b, dog_a, dog_b, fit_mask_a, fit_mask_b)
    A_ba, t_ba, r_ba, k_ba = _fit_one_direction(surf_b, surf_a, dog_b, dog_a, fit_mask_b, fit_mask_a)

    # Compute forward-reverse cycle consistency error on surrounding ring
    ring_pts = surf_a.uv_coords_um[fit_mask_a & (ra >= 230.0) & (ra <= 380.0)]
    if len(ring_pts) > 500:
        ring_pts = ring_pts[::max(1, len(ring_pts) // 500)]
    y_hat = np.einsum("ij,nj->ni", A_ab, ring_pts) + t_ab
    x_back = np.einsum("ij,nj->ni", A_ba, y_hat) + t_ba
    fb_err = float(np.median(np.linalg.norm(x_back - ring_pts, axis=-1))) if len(ring_pts) > 0 else np.nan

    # Trace EVERY voxel used by surrounding fitting across BOTH sheets
    v_fit_a = surf_a.footprint.voxels_for_mask(fit_mask_a)
    v_fit_b = surf_b.footprint.voxels_for_mask(fit_mask_b)
    v_fit_all = np.union1d(v_fit_a, v_fit_b)

    # Negative-control check on reserved non-target ring sector (contains ZERO target pixels)
    res_zncc = np.nan
    res_shift = np.nan
    if np.sum(reserved_mask_a) >= 30:
        ruv = surf_a.uv_coords_um[reserved_mask_a]
        rval = dog_a[reserved_mask_a]
        base_uv = np.einsum("ij,nj->ni", A_ab, ruv) + t_ab
        offs_r = np.linspace(-30.0, 30.0, 9)
        best_rr = -2.0
        best_sh = np.nan
        for du in offs_r:
            for dv in offs_r:
                rr, cc = surf_b.uv_to_rc(base_uv + np.array([du, dv]))
                bv, bok, _ = bilinear_sample_and_support(dog_b, fit_mask_b, rr, cc)
                rv, _ = masked_zncc(rval, bv, bok, min_valid=25)
                if not np.isnan(rv) and rv > best_rr:
                    best_rr = rv
                    best_sh = math.hypot(du, dv)
        res_zncc = float(best_rr) if best_rr > -1.5 else np.nan
        res_shift = float(best_sh)

    if direction == "A_to_B":
        prop = ProposalFit(
            direction="A_to_B",
            affine_A=A_ab,
            trans_um=t_ab,
            surrounding_zncc=r_ab,
            fb_cycle_error_um=fb_err,
            n_surr_octants_valid=k_ab,
            v_fit_ids=v_fit_all,
        )
    elif direction == "B_to_A":
        prop = ProposalFit(
            direction="B_to_A",
            affine_A=A_ba,
            trans_um=t_ba,
            surrounding_zncc=r_ba,
            fb_cycle_error_um=fb_err,
            n_surr_octants_valid=k_ba,
            v_fit_ids=v_fit_all,
        )
    else:
        raise ValueError(f"Invalid direction: {direction}")

    return prop, res_zncc, res_shift


# =============================================================================
# 5. Local ZNCC Grid, Quadratic Subpixel Peak, Phase-Surrogate Null & Deformation
# =============================================================================

def _quad_subpixel_offset(patch_3x3: np.ndarray) -> Tuple[float, float]:
    """
    Exact 2D quadratic fit over 3x3 grid {-1, 0, +1}^2.
    q(u, v) = c0 + c1 u + c2 v + c3 u^2 + c4 u v + c5 v^2.
    Returns (du, dv) in grid-step units; (nan, nan) if Hessian is not negative-definite.
    """
    # Exact closed-form least-squares coefficients for 3x3 orthogonal polynomial basis
    p = patch_3x3
    # Row = u (-1, 0, +1), Col = v (-1, 0, +1)
    c1 = (p[2, :].sum() - p[0, :].sum()) / 6.0
    c2 = (p[:, 2].sum() - p[:, 0].sum()) / 6.0
    c3 = (p[0, :].sum() - 2.0 * p[1, :].sum() + p[2, :].sum()) / 6.0
    c5 = (p[:, 0].sum() - 2.0 * p[:, 1].sum() + p[:, 2].sum()) / 6.0
    c4 = (p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0]) / 4.0

    # Hessian H = [[2 c3, c4], [c4, 2 c5]] must be strictly negative definite for a maximum
    h00, h01, h11 = 2.0 * c3, c4, 2.0 * c5
    det = h00 * h11 - h01 * h01
    if h00 >= -1e-9 or det <= 1e-9:
        return np.nan, np.nan
    du = -(h11 * c1 - h01 * c2) / det
    dv = -(-h01 * c1 + h00 * c2) / det
    return float(du), float(dv)


def _quad_eval_value(patch_3x3: np.ndarray, du: float, dv: float) -> float:
    """Evaluate fitted 2D quadratic surface at (du, dv)."""
    p = patch_3x3
    c1 = (p[2, :].sum() - p[0, :].sum()) / 6.0
    c2 = (p[:, 2].sum() - p[:, 0].sum()) / 6.0
    c3 = (p[0, :].sum() - 2.0 * p[1, :].sum() + p[2, :].sum()) / 6.0
    c5 = (p[:, 0].sum() - 2.0 * p[:, 1].sum() + p[:, 2].sum()) / 6.0
    c4 = (p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0]) / 4.0
    c0 = (5.0 * p[1, 1] + 2.0 * (p[0, 1] + p[2, 1] + p[1, 0] + p[1, 2])
          - (p[0, 0] + p[0, 2] + p[2, 0] + p[2, 2])) / 9.0
    return float(c0 + c1 * du + c2 * dv + c3 * du * du + c4 * du * dv + c5 * dv * dv)


def compute_target_zncc_surface(
    src: SampledSurface,
    dst: SampledSurface,
    target_mask: np.ndarray,
    proposal: ProposalFit,
    use_dog: bool,
    search_radius_um: float = 65.0,
) -> Dict[str, Any]:
    """
    Compute the masked target ZNCC surface on a discrete shift grid centered at the
    frozen proposal (0, 0), strictly using disjoint target-only masks for DoG!
    """
    eval_mask_src = target_mask & src.valid_mask
    step_um = dst.sample_pitch_um
    n_rad = int(math.ceil(search_radius_um / step_um))
    offsets_1d = np.arange(-n_rad, n_rad + 1, dtype=np.float64) * step_um
    n_grid = len(offsets_1d)

    if not np.any(eval_mask_src):
        return {"valid": False, "reason": REASON_ABSTAIN_INSUFFICIENT_SUPPORT}

    src_uv = src.uv_coords_um[eval_mask_src]
    base_dst_uv = proposal.predict_partner_uv(src_uv)

    # First pass: collect exact target evaluation mask on dst across all searched shifts
    eval_mask_dst = np.zeros(dst.shape, dtype=bool)
    for du in offsets_1d:
        for dv in offsets_1d:
            if du * du + dv * dv > (search_radius_um + step_um) ** 2:
                continue
            rr, cc = dst.uv_to_rc(base_dst_uv + np.array([du, dv]))
            _, _, touched = bilinear_sample_and_support(dst.intensities, dst.valid_mask, rr, cc)
            eval_mask_dst |= touched

    # Apply mask-normalized DoG STRICTLY inside eval_mask_src and eval_mask_dst (zero leakage!)
    if use_dog:
        field_src, _, gain_src = mask_normalized_dog(
            src.intensities, eval_mask_src, src.sample_pitch_um
        )
        field_dst, _, gain_dst = mask_normalized_dog(
            dst.intensities, eval_mask_dst, dst.sample_pitch_um
        )
    else:
        field_src = np.where(eval_mask_src, src.intensities, 0.0)
        field_dst = np.where(eval_mask_dst, dst.intensities, 0.0)
        gain_src = 1.0
        gain_dst = 1.0

    src_vals = field_src[eval_mask_src]
    zncc_grid = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    n_ov_grid = np.zeros((n_grid, n_grid), dtype=np.int64)

    # Also store the resampled dst patch at delta = 0 on src's 2D grid for N_eff, SNR, nulls, affine
    dst_at_0_2d = np.zeros(src.shape, dtype=np.float64)
    dst_raw_at_0_2d = np.zeros(src.shape, dtype=np.float64)
    ov_at_0_2d = np.zeros(src.shape, dtype=bool)

    for iu, du in enumerate(offsets_1d):
        for iv, dv in enumerate(offsets_1d):
            if du * du + dv * dv > (search_radius_um + 0.5 * step_um) ** 2:
                continue
            rr, cc = dst.uv_to_rc(base_dst_uv + np.array([du, dv]))
            bv, bok, _ = bilinear_sample_and_support(field_dst, eval_mask_dst, rr, cc)
            rv, n_ok = masked_zncc(src_vals, bv, bok, min_valid=16)
            zncc_grid[iu, iv] = rv
            n_ov_grid[iu, iv] = n_ok
            if iu == n_rad and iv == n_rad:
                dst_at_0_2d[eval_mask_src] = bv
                ov_at_0_2d[eval_mask_src] = bok
                braw, _, _ = bilinear_sample_and_support(dst.intensities, eval_mask_dst, rr, cc)
                dst_raw_at_0_2d[eval_mask_src] = braw

    # Compute exact shared-voxel overlap at delta = 0
    rr0, cc0 = dst.uv_to_rc(base_dst_uv)
    _, _, touched_0 = bilinear_sample_and_support(dst.intensities, dst.valid_mask, rr0, cc0)
    shared_cnt, shared_rho = compute_shared_voxel_overlap(
        src.footprint, ov_at_0_2d, dst.footprint, touched_0
    )

    return {
        "valid": True,
        "offsets_1d": offsets_1d,
        "step_um": step_um,
        "center_idx": n_rad,
        "zncc_grid": zncc_grid,
        "n_ov_grid": n_ov_grid,
        "field_src": field_src,
        "field_dst": field_dst,
        "eval_mask_src": eval_mask_src,
        "eval_mask_dst": eval_mask_dst,
        "touched_0_dst": touched_0,
        "dst_at_0_2d": dst_at_0_2d,
        "dst_raw_at_0_2d": dst_raw_at_0_2d,
        "ov_at_0_2d": ov_at_0_2d,
        "gain_src": gain_src,
        "gain_dst": gain_dst,
        "shared_cnt_0": shared_cnt,
        "shared_rho_0": shared_rho,
    }


def phase_surrogate_null_distribution(
    field_src_2d: np.ndarray,
    field_dst_2d: np.ndarray,
    src: SampledSurface,
    dst: SampledSurface,
    eval_mask_src: np.ndarray,
    eval_mask_dst: np.ndarray,
    proposal: ProposalFit,
    offsets_1d: np.ndarray,
    search_radius_um: float,
    n_surrogates: int = 48,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate matched-spectrum phase-randomized + rotated-template null distributions
    over the EXACT target mask and EXACT shift search grid!

    Returns:
      null_r0: (M,) null ZNCC values at delta = (0, 0)
      null_rmax: (M,) null maximum ZNCC across the full shift search window S
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.where(eval_mask_src)
    if len(ys) < 16:
        return np.zeros(n_surrogates), np.zeros(n_surrogates)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    m_crop = eval_mask_src[y0:y1, x0:x1]
    a_crop = np.where(m_crop, field_src_2d[y0:y1, x0:x1], 0.0)
    a_mean = a_crop[m_crop].mean()
    a_zero = np.where(m_crop, a_crop - a_mean, 0.0)

    # Pre-sample dst at every valid shift once into matrix B_mat: (N_shifts, N_pix)
    src_uv = src.uv_coords_um[eval_mask_src]
    base_dst_uv = proposal.predict_partner_uv(src_uv)
    step_um = float(offsets_1d[1] - offsets_1d[0]) if len(offsets_1d) > 1 else dst.sample_pitch_um

    shift_vecs = []
    shift_masks = []
    zero_shift_idx = -1
    idx = 0
    for du in offsets_1d:
        for dv in offsets_1d:
            if du * du + dv * dv > (search_radius_um + 0.5 * step_um) ** 2:
                continue
            rr, cc = dst.uv_to_rc(base_dst_uv + np.array([du, dv]))
            bv, bok, _ = bilinear_sample_and_support(field_dst_2d, eval_mask_dst, rr, cc)
            if int(np.sum(bok)) < 16:
                continue
            # Zero-mean and unit-normalize bv on bok
            b_sub = np.where(bok, bv, 0.0)
            bm = b_sub[bok].mean()
            b_c = np.where(bok, b_sub - bm, 0.0)
            bn = float(np.linalg.norm(b_c))
            if bn <= 1e-12:
                continue
            shift_vecs.append(b_c / bn)
            shift_masks.append(bok)
            if abs(du) < 1e-9 and abs(dv) < 1e-9:
                zero_shift_idx = idx
            idx += 1

    if len(shift_vecs) == 0:
        return np.zeros(n_surrogates), np.zeros(n_surrogates)

    B_mat = np.asarray(shift_vecs, dtype=np.float64)   # (S, N_pix)
    M_mat = np.asarray(shift_masks, dtype=np.float64)  # (S, N_pix)

    # Build surrogate bank: phase-randomized (exact 2D power spectrum) + 3 rotated/flipped templates
    FA = np.fft.rfft2(a_zero)
    amp = np.abs(FA)
    surr_list = []
    h, w = a_zero.shape
    for _ in range(n_surrogates):
        rand_phase = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=FA.shape))
        # Preserve real DC / Nyquist symmetry cleanly via rfft2 of white noise
        wn = rng.standard_normal((h, w))
        FW = np.fft.rfft2(wn)
        phase_unit = FW / (np.abs(FW) + 1e-12)
        s_img = np.fft.irfft2(amp * phase_unit, s=(h, w))
        surr_list.append(s_img[m_crop])

    # Add 3 geometric negative controls (180-deg flip, horizontal flip, vertical flip)
    for flipped in (a_zero[::-1, ::-1], a_zero[:, ::-1], a_zero[::-1, :]):
        surr_list.append(flipped[m_crop])

    S_mat = np.asarray(surr_list, dtype=np.float64)  # (M_surr, N_pix)
    # Vectorized exact masked ZNCC for all surrogates across all shifts:
    # For each shift s, zero-mean surrogate on M_mat[s]
    n_s = np.sum(M_mat, axis=1, keepdims=True)  # (S, 1)
    # sum_a[m, s] = S_mat[m] . M_mat[s]
    sum_a = S_mat @ M_mat.T                     # (M_surr, S)
    mean_a = sum_a / np.maximum(n_s.T, 1.0)
    sum_a2 = (S_mat ** 2) @ M_mat.T             # (M_surr, S)
    var_a = np.maximum(sum_a2 - n_s.T * (mean_a ** 2), 1e-12)
    # Because B_mat[s] is already zero-mean on M_mat[s] and unit-norm:
    # dot(a - mean_a, b) = dot(a, b)
    dot_ab = S_mat @ B_mat.T                    # (M_surr, S)
    R_null = np.clip(dot_ab / np.sqrt(var_a), -1.0, 1.0)

    null_rmax = np.max(R_null, axis=1)
    null_r0 = R_null[:, zero_shift_idx] if zero_shift_idx >= 0 else np.zeros(len(surr_list))
    return null_r0, null_rmax


def fit_constrained_local_affine(
    src: SampledSurface,
    dst: SampledSurface,
    field_src: np.ndarray,
    field_dst: np.ndarray,
    eval_mask_src: np.ndarray,
    eval_mask_dst: np.ndarray,
    proposal: ProposalFit,
    init_shifts_um: Sequence[Tuple[float, float]],
    n_eff: float,
    max_trans_um: float = 65.0,
    max_lin_frob: float = 0.28,
    reg_lin: float = 0.08,
    max_iters: int = 18,
) -> Dict[str, Any]:
    """
    Fit a constrained regularized local affine deformation w(u, v) = t + L (u, v)
    inside the target mask via multi-start damped Gauss-Newton on intensity-standardized
    mask-normalized DoG fields.

    Returns estimated frozen-proposal physical error (median ||w(p)||_2 across target)
    with autocorrelation-adjusted sandwich 95% CI, separate refined shift, and CRLB.
    """
    if int(np.sum(eval_mask_src)) < 20:
        return {"valid": False}

    src_uv = src.uv_coords_um[eval_mask_src]  # (N, 2)
    uv_center = np.mean(src_uv, axis=0)
    uv_rel = src_uv - uv_center               # centered coordinates in um
    uv_scale = max(float(np.std(uv_rel)), 20.0)
    un = uv_rel / uv_scale                    # normalized coords O(1)

    a_raw = field_src[eval_mask_src]
    a_std = float(np.std(a_raw))
    if a_std <= 1e-9:
        return {"valid": False}
    a_norm = (a_raw - float(np.mean(a_raw))) / a_std
    base_dst_uv = proposal.predict_partner_uv(src_uv)

    # Precompute spatial gradients of field_dst in um^-1 (central differences)
    gy_px, gx_px = np.gradient(field_dst)
    gx_um = gx_px / dst.sample_pitch_um
    gy_um = gy_px / dst.sample_pitch_um

    # Parameter vector theta = [tu, tv, l00, l01, l10, l11] where
    # w(uv) = [tu, tv] + [[l00, l01], [l10, l11]] @ ((uv - uv_center) / uv_scale)
    # Regularize dimensionless L = l / uv_scale via reg_lin / uv_scale^2 (scale-invariant!)
    reg_l = reg_lin / (uv_scale ** 2)
    Lambda = np.diag([1e-6, 1e-6, reg_l, reg_l, reg_l, reg_l])

    best_obj = 1e18
    best_res: Optional[Dict[str, Any]] = None

    for (iu, iv) in init_shifts_um:
        theta = np.array([float(iu), float(iv), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for _ in range(max_iters):
            tu, tv, l00, l01, l10, l11 = theta
            wu = tu + l00 * un[:, 0] + l01 * un[:, 1]
            wv = tv + l10 * un[:, 0] + l11 * un[:, 1]
            q_uv = base_dst_uv + np.stack([wu, wv], axis=-1)
            rr, cc = dst.uv_to_rc(q_uv)
            bv, bok, _ = bilinear_sample_and_support(field_dst, eval_mask_dst, rr, cc)
            n_ok = int(np.sum(bok))
            if n_ok < 20:
                break
            b_sub = bv[bok]
            b_std = float(np.std(b_sub))
            if b_std <= 1e-9:
                break
            b_norm = (b_sub - float(np.mean(b_sub))) / b_std
            a_sub = a_norm[bok]
            resid = b_norm - a_sub  # (n_ok,)

            # Sample gradients of dst at q_uv
            gxu, ok1, _ = bilinear_sample_and_support(gx_um, eval_mask_dst, rr, cc)
            gyu, ok2, _ = bilinear_sample_and_support(gy_um, eval_mask_dst, rr, cc)
            g_ok = bok & ok1 & ok2
            if int(np.sum(g_ok)) < 20:
                break
            # Build Jacobian J = d(b_norm)/d(theta) on bok
            gx_s = np.where(ok1 & ok2, gxu, 0.0)[bok] / b_std
            gy_s = np.where(ok1 & ok2, gyu, 0.0)[bok] / b_std
            u0 = un[bok, 0]
            u1 = un[bok, 1]
            J = np.column_stack([gx_s, gy_s, gx_s * u0, gx_s * u1, gy_s * u0, gy_s * u1])

            H_gn = (J.T @ J) / n_ok
            g_gn = (J.T @ resid) / n_ok + Lambda @ theta
            H_reg = H_gn + Lambda + 1e-4 * np.eye(6)
            try:
                delta = -np.linalg.solve(H_reg, g_gn)
            except np.linalg.LinAlgError:
                break

            # Line search with constraint projection
            cur_loss = 0.5 * float(np.mean(resid ** 2)) + 0.5 * float(theta @ Lambda @ theta)
            improved = False
            for alpha in (1.0, 0.5, 0.25, 0.1):
                th_try = theta + alpha * delta
                # Enforce physical translation and linear-distortion bounds
                tn = math.hypot(th_try[0], th_try[1])
                if tn > max_trans_um:
                    th_try[0] *= max_trans_um / tn
                    th_try[1] *= max_trans_um / tn
                lin_mat = th_try[2:] / uv_scale
                lf = float(np.linalg.norm(lin_mat))
                if lf > max_lin_frob:
                    th_try[2:] *= max_lin_frob / lf

                wu_t = th_try[0] + th_try[2] * un[:, 0] + th_try[3] * un[:, 1]
                wv_t = th_try[1] + th_try[4] * un[:, 0] + th_try[5] * un[:, 1]
                rr_t, cc_t = dst.uv_to_rc(base_dst_uv + np.stack([wu_t, wv_t], axis=-1))
                bv_t, bok_t, _ = bilinear_sample_and_support(field_dst, eval_mask_dst, rr_t, cc_t)
                if int(np.sum(bok_t)) < 20:
                    continue
                bs_t = float(np.std(bv_t[bok_t]))
                if bs_t <= 1e-9:
                    continue
                bn_t = (bv_t[bok_t] - float(np.mean(bv_t[bok_t]))) / bs_t
                res_t = bn_t - a_norm[bok_t]
                loss_t = 0.5 * float(np.mean(res_t ** 2)) + 0.5 * float(th_try @ Lambda @ th_try)
                if loss_t < cur_loss - 1e-6:
                    theta = th_try
                    improved = True
                    break
            if not improved or np.linalg.norm(delta[:2]) < 0.05:
                break

        # Final evaluation of this start
        tu, tv, l00, l01, l10, l11 = theta
        wu = tu + l00 * un[:, 0] + l01 * un[:, 1]
        wv = tv + l10 * un[:, 0] + l11 * un[:, 1]
        q_uv = base_dst_uv + np.stack([wu, wv], axis=-1)
        rr, cc = dst.uv_to_rc(q_uv)
        bv, bok, _ = bilinear_sample_and_support(field_dst, eval_mask_dst, rr, cc)
        n_ok = int(np.sum(bok))
        if n_ok < 20:
            continue
        r_warp, _ = masked_zncc(a_raw, bv, bok, min_valid=20)
        if np.isnan(r_warp):
            continue
        b_sub = bv[bok]
        b_std = float(np.std(b_sub))
        b_norm = (b_sub - float(np.mean(b_sub))) / max(b_std, 1e-9)
        resid = b_norm - a_norm[bok]
        obj = 0.5 * float(np.mean(resid ** 2)) + 0.5 * float(theta @ Lambda @ theta)
        if obj < best_obj:
            best_obj = obj
            # Compute autocorrelation-adjusted sandwich covariance for theta
            gxu, ok1, _ = bilinear_sample_and_support(gx_um, eval_mask_dst, rr, cc)
            gyu, ok2, _ = bilinear_sample_and_support(gy_um, eval_mask_dst, rr, cc)
            gx_s = np.where(ok1 & ok2, gxu, 0.0)[bok] / max(b_std, 1e-9)
            gy_s = np.where(ok1 & ok2, gyu, 0.0)[bok] / max(b_std, 1e-9)
            u0 = un[bok, 0]
            u1 = un[bok, 1]
            J = np.column_stack([gx_s, gy_s, gx_s * u0, gx_s * u1, gy_s * u0, gy_s * u1])
            sigma_res2 = float(np.mean(resid ** 2))
            # Scale effective information by N_eff with small-sample DoF adjustment
            eff_n = max(8.0, min(float(n_eff), float(n_ok)))
            dof_scale = eff_n / max(eff_n - 6.0, 3.0)
            H_eff = (J.T @ J) * (eff_n / n_ok)
            H_reg = H_eff + eff_n * Lambda + 1e-4 * np.eye(6)
            try:
                H_inv = np.linalg.inv(H_reg)
                # Factor 2.0 accounts for residual spatial smoothing & bilinear discretization uncertainty
                cov_theta = (2.0 * dof_scale * sigma_res2) * (H_inv @ H_eff @ H_inv)
                # Small isotropic floor for discrete sampling/PSF uncertainty (0.20 * pitch)
                floor_var = (0.20 * dst.sample_pitch_um) ** 2
                cov_theta[0, 0] += floor_var
                cov_theta[1, 1] += floor_var
            except np.linalg.LinAlgError:
                cov_theta = np.eye(6) * (50.0 ** 2)

            # Translation-block CRLB (largest directional std in um)
            eigvals_t = np.linalg.eigvalsh(cov_theta[:2, :2])
            crlb_max_um = float(math.sqrt(max(float(eigvals_t[-1]), 1e-9)))

            # Physical error of FROZEN proposal = median ||w(p)||_2 across target pixels
            w_norms = np.hypot(wu[bok], wv[bok])
            e_med = float(np.median(w_norms))

            # Parametric bootstrap from N(theta, cov_theta) for calibrated 95% CI on median error
            rng_ci = np.random.default_rng(12345)
            # Ensure PSD
            ev, evec = np.linalg.eigh(0.5 * (cov_theta + cov_theta.T))
            cov_psd = (evec * np.maximum(ev, 1e-9)) @ evec.T
            draws = rng_ci.multivariate_normal(theta, cov_psd, size=200)
            un_ok = un[bok]
            # Evaluate median ||w||_2 across draws (subsampled pixels if large for speed)
            if len(un_ok) > 120:
                un_sub = un_ok[::max(1, len(un_ok) // 120)]
            else:
                un_sub = un_ok
            wu_d = draws[:, 0:1] + draws[:, 2:3] * un_sub[None, :, 0] + draws[:, 3:4] * un_sub[None, :, 1]
            wv_d = draws[:, 1:2] + draws[:, 4:5] * un_sub[None, :, 0] + draws[:, 5:6] * un_sub[None, :, 1]
            med_draws = np.median(np.hypot(wu_d, wv_d), axis=1)
            ci_lo = float(np.percentile(med_draws, 2.5))
            ci_hi = float(np.percentile(med_draws, 97.5))

            best_res = {
                "valid": True,
                "theta": theta,
                "r_warp": float(r_warp),
                "n_ok": n_ok,
                "e_med_um": e_med,
                "ci_lo_um": ci_lo,
                "ci_hi_um": ci_hi,
                "crlb_max_um": crlb_max_um,
                "refined_shift_u_um": float(tu),
                "refined_shift_v_um": float(tv),
                "sigma_res2": sigma_res2,
                "lin_frob": float(np.linalg.norm(theta[2:] / uv_scale)),
            }

    if best_res is None:
        return {"valid": False}
    return best_res


# =============================================================================
# 6. Frozen Calibrated Threshold Configuration (Tuned ONLY on Dev Set!)
# =============================================================================

@dataclass
class FrozenVerifierConfig:
    """
    Frozen hyperparameters for the 4 alternative methods.
    Controls strictly keep the prompt-specified fixed thresholds (r < 0.15, shift > 25 um)
    with ZERO threshold changes.
    """
    # Shared physical/statistical guards
    min_valid_pixels: int = 25
    min_n_eff: float = 10.0
    max_shared_voxel_rho: float = 0.08
    snr_indist_ncp_threshold: float = 3.2   # sqrt(N_eff) * r_ceil below this -> indistinguishable
    min_r_ceil_for_absent: float = 0.38     # need high enough texture ceiling to assert absent corresp

    # Alt 1: Simple Statistical Control (zero-shift autocorrelation-adjusted + phase surrogate)
    alt1_alpha_null: float = 0.025
    alt1_min_r0: float = 0.18
    alt1_z_beat_crit: float = 2.0

    # Alt 2: Constrained Local Deformation Model
    alt2_alpha_null: float = 0.025
    alt2_min_r_warp: float = 0.24
    alt2_max_crlb_um: float = 22.0
    alt2_max_ci_hi_support_um: float = 25.0
    alt2_min_ci_lo_contradict_um: float = 25.0

    # Alt 3: Explicit Ambiguity & Absent-Correspondence Test
    alt3_alpha_exist: float = 0.025
    alt3_min_p_in: float = 0.80
    alt3_min_sidelobe_ll: float = 2.2
    alt3_max_crlb_um: float = 22.0

    # Alt 4: Joint Calibrated Deformation + Ambiguity/Absent-Correspondence + Voxel Guard
    alt4_alpha_exist: float = 0.025
    alt4_min_p_in: float = 0.72
    alt4_min_sidelobe_ll: float = 1.8
    alt4_max_crlb_um: float = 23.0
    alt4_max_ci_hi_support_um: float = 25.0
    alt4_min_r_warp: float = 0.24


# =============================================================================
# 7. All Controls (3 Controls x Filters) & All 4 Alternatives
# =============================================================================

def _extract_peak_and_quad(surf_data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract integer peak and 2D quadratic subpixel peak from a computed ZNCC grid."""
    if not surf_data.get("valid", False):
        return {"missing": True}
    grid = surf_data["zncc_grid"]
    offs = surf_data["offsets_1d"]
    step = surf_data["step_um"]
    cidx = surf_data["center_idx"]

    r0 = float(grid[cidx, cidx])
    n_ov0 = int(surf_data["n_ov_grid"][cidx, cidx])
    valid_cells = np.isfinite(grid)
    if not np.any(valid_cells):
        return {"missing": True, "r0": np.nan, "n_ov0": n_ov0}

    # Integer peak
    masked_g = np.where(valid_cells, grid, -np.inf)
    iu, iv = np.unravel_index(int(np.argmax(masked_g)), grid.shape)
    r_int = float(grid[iu, iv])
    du_int, dv_int = float(offs[iu]), float(offs[iv])
    shift_int = math.hypot(du_int, dv_int)

    # Quadratic subpixel peak around (iu, iv)
    r_quad = r_int
    du_quad, dv_quad = du_int, dv_int
    quad_valid = False
    if 0 < iu < len(offs) - 1 and 0 < iv < len(offs) - 1:
        p3 = grid[iu - 1: iu + 2, iv - 1: iv + 2]
        if np.all(np.isfinite(p3)):
            dq_u, dq_v = _quad_subpixel_offset(p3)
            if np.isfinite(dq_u) and np.isfinite(dq_v) and abs(dq_u) <= 1.0 and abs(dq_v) <= 1.0:
                du_quad = du_int + dq_u * step
                dv_quad = dv_int + dq_v * step
                r_quad = float(np.clip(_quad_eval_value(p3, dq_u, dq_v), -1.0, 1.0))
                quad_valid = True

    shift_quad = math.hypot(du_quad, dv_quad)

    # Top distinct local maxima for multi-start & sidelobe analysis
    loc_max = (grid == ndimage.maximum_filter(np.where(valid_cells, grid, -2.0), size=3)) & valid_cells
    peaks = []
    for py, px in np.argwhere(loc_max):
        peaks.append((float(grid[py, px]), float(offs[py]), float(offs[px])))
    peaks.sort(key=lambda x: x[0], reverse=True)

    # Local curvature (Hessian) at peak for translation CRLB approximation
    hess_crlb_um = np.nan
    if 0 < iu < len(offs) - 1 and 0 < iv < len(offs) - 1:
        p3 = grid[iu - 1: iu + 2, iv - 1: iv + 2]
        if np.all(np.isfinite(p3)):
            c3 = (p3[0, :].sum() - 2.0 * p3[1, :].sum() + p3[2, :].sum()) / 6.0
            c5 = (p3[:, 0].sum() - 2.0 * p3[:, 1].sum() + p3[:, 2].sum()) / 6.0
            c4 = (p3[2, 2] - p3[2, 0] - p3[0, 2] + p3[0, 0]) / 4.0
            # Profile log-likelihood ell(delta) = -0.5 * N_eff * ln(1 - r^2)
            # Curvature of r^2/2 near peak ~ r * d^2r / d(delta)^2 / (1 - r^2)
            H_r = np.array([[2.0 * c3, c4], [c4, 2.0 * c5]]) / (step ** 2)
            hess_crlb_um = H_r  # store 2x2 matrix to scale with N_eff later

    return {
        "missing": False,
        "r0": r0,
        "n_ov0": n_ov0,
        "r_int": r_int,
        "du_int": du_int,
        "dv_int": dv_int,
        "shift_int": shift_int,
        "r_quad": r_quad,
        "du_quad": du_quad,
        "dv_quad": dv_quad,
        "shift_quad": shift_quad,
        "quad_valid": quad_valid,
        "peaks": peaks,
        "H_r": hess_crlb_um,
    }


def run_all_methods_on_case(
    case: SyntheticCase,
    cfg: FrozenVerifierConfig,
    n_surrogates: int = 64,
    surrogate_seed: int = 0,
) -> Dict[str, MethodDecision]:
    """
    Evaluate all 3 controls (across raw CT and mask-normalized DoG) plus the negative-control
    reserved ring and all 4 principled alternatives on the EXACT same frozen proposal.
    """
    # Hard anti-leakage assertion on every single evaluated case!
    assert case.v_fit_target_intersection == 0, (
        f"LEAKAGE VIOLATION in {case.case_id}: {case.v_fit_target_intersection} shared fit/target voxels!"
    )
    # Guard against under-powered empirical null where min p = 1/(n_surr + 4) >= alpha
    min_alpha = min(cfg.alt1_alpha_null, cfg.alt2_alpha_null, cfg.alt3_alpha_exist, cfg.alt4_alpha_exist)
    if (1.0 / (n_surrogates + 4.0)) >= min_alpha:
        raise ValueError(
            f"n_surrogates={n_surrogates} yields min empirical p={1.0/(n_surrogates+4):.4f} >= alpha={min_alpha}; "
            f"increase n_surrogates to at least {int(math.ceil(1.0/min_alpha)) - 3}."
        )

    results: Dict[str, MethodDecision] = {}

    # Precompute target ZNCC surfaces on raw CT and mask-normalized DoG (12 & 75 um)
    raw_data = compute_target_zncc_surface(
        case.surface_src, case.surface_dst, case.target_mask, case.proposal,
        use_dog=False, search_radius_um=65.0
    )
    dog_data = compute_target_zncc_surface(
        case.surface_src, case.surface_dst, case.target_mask, case.proposal,
        use_dog=True, search_radius_um=65.0
    )

    pk_raw = _extract_peak_and_quad(raw_data)
    pk_dog = _extract_peak_and_quad(dog_data)

    # Shared diagnostics computed on mask-normalized DoG
    if dog_data.get("valid", False):
        ov0 = dog_data["ov_at_0_2d"]
        n_ov0 = int(np.sum(ov0))
        n_eff = estimate_effective_dof(dog_data["field_src"], dog_data["dst_at_0_2d"], ov0)
        snr_a, _, _ = estimate_single_sheet_snr(
            case.surface_src.intensities,
            dog_data["field_src"],
            ov0,
            dog_data["gain_src"],
            footprint=case.surface_src.footprint,
            sample_pitch_um=case.surface_src.sample_pitch_um,
            filter_mask_2d=dog_data["eval_mask_src"],
        )
        dst_eval_mask = dog_data["touched_0_dst"] & dog_data["eval_mask_dst"]
        if int(np.sum(dst_eval_mask)) >= 16:
            snr_b, _, _ = estimate_single_sheet_snr(
                case.surface_dst.intensities,
                dog_data["field_dst"],
                dst_eval_mask,
                dog_data["gain_dst"],
                footprint=case.surface_dst.footprint,
                sample_pitch_um=case.surface_dst.sample_pitch_um,
                filter_mask_2d=dog_data["eval_mask_dst"],
            )
        else:
            snr_b, _, _ = estimate_single_sheet_snr(
                dog_data["dst_raw_at_0_2d"], dog_data["dst_at_0_2d"], ov0, dog_data["gain_dst"]
            )
        snr_min = min(snr_a, snr_b)
        r_ceil = math.sqrt((snr_a / (1.0 + snr_a)) * (snr_b / (1.0 + snr_b)))
        shared_cnt = int(dog_data["shared_cnt_0"])
        shared_rho = float(dog_data["shared_rho_0"])
    else:
        n_ov0 = 0
        n_eff = 1.0
        snr_min = 0.0
        r_ceil = 0.0
        shared_cnt = case.shared_voxel_count_at_proposal
        shared_rho = case.shared_voxel_rho_at_proposal

    # -------------------------------------------------------------------------
    # CONTROL 1: Patch decision alone (uses ONLY surrounding tissue fit!)
    # -------------------------------------------------------------------------
    surr_ok = (
        np.isfinite(case.proposal.surrounding_zncc)
        and case.proposal.surrounding_zncc >= CONTROL_MIN_CORR
        and np.isfinite(case.proposal.fb_cycle_error_um)
        and case.proposal.fb_cycle_error_um <= TOLERANCE_UM
    )
    c1_score = float(np.clip(case.proposal.surrounding_zncc, 0.0, 1.0)) * (
        1.0 if case.proposal.fb_cycle_error_um <= TOLERANCE_UM else 0.1
    )
    results["ctrl_patch_only"] = MethodDecision(
        method="ctrl_patch_only",
        verdict=VERDICT_SUPPORT if surr_ok else VERDICT_CONTRADICT,
        reason=REASON_SUPPORTED if surr_ok else REASON_CONTRADICT_PATCH_FAIL,
        calibrated_score=c1_score,
        error_estimate_um=case.proposal.fb_cycle_error_um,
        error_ci_low_um=np.nan,
        error_ci_high_um=np.nan,
        corr_at_proposal=case.proposal.surrounding_zncc,
        corr_peak=case.proposal.surrounding_zncc,
        peak_shift_um=case.proposal.fb_cycle_error_um,
        n_valid_overlap=n_ov0,
        n_eff=n_eff,
        snr_min=snr_min,
        r_ceiling=r_ceil,
        shared_voxel_overlap_rho=shared_rho,
        shared_voxel_count=shared_cnt,
    )

    # Negative-control: reserved non-target ring (contains ZERO target pixels)
    res_ok = (
        np.isfinite(case.reserved_ring_zncc)
        and case.reserved_ring_zncc >= CONTROL_MIN_CORR
        and np.isfinite(case.reserved_ring_shift_um)
        and case.reserved_ring_shift_um <= TOLERANCE_UM
    )
    results["ctrl_reserved_ring"] = MethodDecision(
        method="ctrl_reserved_ring",
        verdict=VERDICT_SUPPORT if res_ok else VERDICT_CONTRADICT,
        reason=REASON_SUPPORTED if res_ok else REASON_CONTRADICT_PATCH_FAIL,
        calibrated_score=float(np.clip(case.reserved_ring_zncc, 0.0, 1.0)) if np.isfinite(case.reserved_ring_zncc) else 0.0,
        error_estimate_um=case.reserved_ring_shift_um,
        error_ci_low_um=np.nan,
        error_ci_high_um=np.nan,
        corr_at_proposal=case.reserved_ring_zncc,
        corr_peak=case.reserved_ring_zncc,
        peak_shift_um=case.reserved_ring_shift_um,
        n_valid_overlap=n_ov0,
        n_eff=n_eff,
        snr_min=snr_min,
        r_ceiling=r_ceil,
        shared_voxel_overlap_rho=shared_rho,
        shared_voxel_count=shared_cnt,
    )

    # -------------------------------------------------------------------------
    # CONTROLS 2 & 3: Integer local peak & Quadratic subpixel peak (Raw & DoG)
    # Exact prompt thresholds: missing corr, r < 0.15, or peak > 25 um!
    # -------------------------------------------------------------------------
    for tag, pk in (("raw", pk_raw), ("dog", pk_dog)):
        # Integer local peak control
        m_int = f"ctrl_int_peak_{tag}"
        if pk.get("missing", True) or not np.isfinite(pk["r_int"]):
            results[m_int] = MethodDecision(
                method=m_int, verdict=VERDICT_ABSTAIN, reason=REASON_ABSTAIN_MISSING_CORR,
                calibrated_score=0.0, error_estimate_um=np.nan, error_ci_low_um=np.nan, error_ci_high_um=np.nan,
                n_valid_overlap=n_ov0, n_eff=n_eff, snr_min=snr_min, r_ceiling=r_ceil,
                shared_voxel_overlap_rho=shared_rho, shared_voxel_count=shared_cnt,
            )
        else:
            r_pk = pk["r_int"]
            sh_pk = pk["shift_int"]
            if r_pk < CONTROL_MIN_CORR:
                v, rsn = VERDICT_CONTRADICT, REASON_CONTRADICT_LOW_CORR
            elif sh_pk > TOLERANCE_UM:
                v, rsn = VERDICT_CONTRADICT, REASON_CONTRADICT_DISPLACED
            else:
                v, rsn = VERDICT_SUPPORT, REASON_SUPPORTED
            # Continuous score for risk-coverage curve (penalizes out-of-tolerance peak)
            sc = float(np.clip(r_pk, 0.0, 1.0) * math.exp(-max(0.0, sh_pk - 0.5 * TOLERANCE_UM) / TOLERANCE_UM))
            if sh_pk > TOLERANCE_UM:
                sc *= 0.25
            results[m_int] = MethodDecision(
                method=m_int, verdict=v, reason=rsn, calibrated_score=sc,
                error_estimate_um=sh_pk, error_ci_low_um=np.nan, error_ci_high_um=np.nan,
                refined_shift_u_um=pk["du_int"], refined_shift_v_um=pk["dv_int"],
                corr_at_proposal=pk["r0"], corr_peak=r_pk, peak_shift_um=sh_pk,
                n_valid_overlap=pk["n_ov0"], n_eff=n_eff, snr_min=snr_min, r_ceiling=r_ceil,
                shared_voxel_overlap_rho=shared_rho, shared_voxel_count=shared_cnt,
            )

        # Quadratic subpixel peak control
        m_quad = f"ctrl_quad_peak_{tag}"
        if pk.get("missing", True) or not np.isfinite(pk["r_quad"]):
            results[m_quad] = MethodDecision(
                method=m_quad, verdict=VERDICT_ABSTAIN, reason=REASON_ABSTAIN_MISSING_CORR,
                calibrated_score=0.0, error_estimate_um=np.nan, error_ci_low_um=np.nan, error_ci_high_um=np.nan,
                n_valid_overlap=n_ov0, n_eff=n_eff, snr_min=snr_min, r_ceiling=r_ceil,
                shared_voxel_overlap_rho=shared_rho, shared_voxel_count=shared_cnt,
            )
        else:
            r_pk = pk["r_quad"]
            sh_pk = pk["shift_quad"]
            if r_pk < CONTROL_MIN_CORR:
                v, rsn = VERDICT_CONTRADICT, REASON_CONTRADICT_LOW_CORR
            elif sh_pk > TOLERANCE_UM:
                v, rsn = VERDICT_CONTRADICT, REASON_CONTRADICT_DISPLACED
            else:
                v, rsn = VERDICT_SUPPORT, REASON_SUPPORTED
            sc = float(np.clip(r_pk, 0.0, 1.0) * math.exp(-max(0.0, sh_pk - 0.5 * TOLERANCE_UM) / TOLERANCE_UM))
            if sh_pk > TOLERANCE_UM:
                sc *= 0.25
            results[m_quad] = MethodDecision(
                method=m_quad, verdict=v, reason=rsn, calibrated_score=sc,
                error_estimate_um=sh_pk, error_ci_low_um=np.nan, error_ci_high_um=np.nan,
                refined_shift_u_um=pk["du_quad"], refined_shift_v_um=pk["dv_quad"],
                corr_at_proposal=pk["r0"], corr_peak=r_pk, peak_shift_um=sh_pk,
                n_valid_overlap=pk["n_ov0"], n_eff=n_eff, snr_min=snr_min, r_ceiling=r_ceil,
                shared_voxel_overlap_rho=shared_rho, shared_voxel_count=shared_cnt,
            )

    # Early-exit helper if DoG surface is missing
    if not dog_data.get("valid", False) or pk_dog.get("missing", True):
        for mname in ("alt1_stat_control", "alt2_constrained_deform", "alt3_ambiguity_absent", "alt4_joint_calibrated"):
            results[mname] = MethodDecision(
                method=mname, verdict=VERDICT_ABSTAIN, reason=REASON_ABSTAIN_INSUFFICIENT_SUPPORT,
                calibrated_score=0.0, error_estimate_um=np.nan, error_ci_low_um=np.nan, error_ci_high_um=np.nan,
                n_valid_overlap=n_ov0, n_eff=n_eff, snr_min=snr_min, r_ceiling=r_ceil,
                shared_voxel_overlap_rho=shared_rho, shared_voxel_count=shared_cnt,
            )
        return results

    # Shared phase-surrogate + geometric-flip null distribution (used by Alt 1, Alt 2, Alt 3, Alt 4)
    null_r0, null_rmax = phase_surrogate_null_distribution(
        dog_data["field_src"], dog_data["field_dst"],
        case.surface_src, case.surface_dst,
        dog_data["eval_mask_src"], dog_data["eval_mask_dst"],
        case.proposal, dog_data["offsets_1d"], search_radius_um=65.0,
        n_surrogates=n_surrogates, seed=surrogate_seed,
    )

    r0 = pk_dog["r0"]
    r_pk = pk_dog["r_quad"]
    sh_pk = pk_dog["shift_quad"]

    # Empirical + parametric p-values (conservatively taking the larger of empirical and normal-approx)
    p_r0_emp = float((1 + np.sum(null_r0 >= r0)) / (len(null_r0) + 1)) if np.isfinite(r0) else 1.0
    # Parametric Bartlett-Quenouille z-test on Fisher-z(r0)
    if np.isfinite(r0) and n_eff > 3.0:
        z_r0 = math.atanh(np.clip(r0, -0.999, 0.999)) * math.sqrt(max(n_eff - 3.0, 1.0))
        p_r0_bq = float(1.0 - stats.norm.cdf(z_r0))
    else:
        p_r0_bq = 1.0
    p_r0 = max(p_r0_emp, p_r0_bq)

    p_exist_emp = float((1 + np.sum(null_rmax >= r_pk)) / (len(null_rmax) + 1)) if np.isfinite(r_pk) else 1.0
    # Fit Gumbel/Gaussian tail to null_rmax so p_exist retains smooth resolution in tail
    mu_nm, sd_nm = float(np.mean(null_rmax)), max(float(np.std(null_rmax)), 0.03)
    z_exist = (r_pk - mu_nm) / sd_nm if np.isfinite(r_pk) else -10.0
    p_exist_param = float(1.0 - stats.norm.cdf(z_exist))
    p_exist = max(p_exist_emp, p_exist_param)

    # Non-centrality check for observational indistinguishability (SNR x sqrt(N_eff))
    ncp_ceiling = math.sqrt(max(n_eff, 1.0)) * r_ceil
    indistinguishable_weak = (ncp_ceiling < cfg.snr_indist_ncp_threshold)

    # -------------------------------------------------------------------------
    # ALTERNATIVE 1: Simple Statistical Control
    # (Zero-shift autocorrelation-adjusted ZNCC + phase-surrogate null + beat test)
    # -------------------------------------------------------------------------
    # Check whether any out-of-tolerance shift significantly beats r0 (Fisher-z difference)
    grid = dog_data["zncc_grid"]
    offs = dog_data["offsets_1d"]
    UU, VV = np.meshgrid(offs, offs, indexing="ij")
    dist_grid = np.hypot(UU, VV)
    out_mask = (dist_grid > TOLERANCE_UM) & np.isfinite(grid)
    r_out_max = float(np.max(grid[out_mask])) if np.any(out_mask) else -1.0
    if np.isfinite(r0) and r_out_max > -0.99:
        z_beat = (
            (math.atanh(np.clip(r_out_max, -0.995, 0.995)) - math.atanh(np.clip(r0, -0.995, 0.995)))
            * math.sqrt(max(n_eff - 3.0, 1.0) / 2.0)
        )
    else:
        z_beat = 0.0

    # Fisher-z 95% confidence interval for r0
    if np.isfinite(r0) and n_eff > 4.0:
        se_z = 1.0 / math.sqrt(max(n_eff - 3.0, 1.0))
        r0_ci_lo = math.tanh(math.atanh(np.clip(r0, -0.999, 0.999)) - 1.96 * se_z)
    else:
        r0_ci_lo = -1.0

    if shared_rho > cfg.max_shared_voxel_rho:
        v1, rsn1 = VERDICT_ABSTAIN, REASON_ABSTAIN_SHARED_VOXEL
    elif n_ov0 < cfg.min_valid_pixels or not np.isfinite(r0):
        v1, rsn1 = VERDICT_ABSTAIN, REASON_ABSTAIN_INSUFFICIENT_SUPPORT
    elif n_eff < cfg.min_n_eff:
        v1, rsn1 = VERDICT_ABSTAIN, REASON_ABSTAIN_LOW_DOF
    elif z_beat > cfg.alt1_z_beat_crit and r_out_max > 0.20:
        v1, rsn1 = VERDICT_CONTRADICT, REASON_CONTRADICT_DISPLACED
    elif p_r0 <= cfg.alt1_alpha_null and r0 >= cfg.alt1_min_r0 and r0_ci_lo > 0.02:
        v1, rsn1 = VERDICT_SUPPORT, REASON_SUPPORTED
    elif indistinguishable_weak:
        v1, rsn1 = VERDICT_ABSTAIN, REASON_ABSTAIN_WEAK_SNR
    elif r_ceil >= cfg.min_r_ceil_for_absent and p_exist > 0.10:
        v1, rsn1 = VERDICT_CONTRADICT, REASON_CONTRADICT_ABSENT
    else:
        v1, rsn1 = VERDICT_ABSTAIN, REASON_ABSTAIN_WEAK_SNR

    # Calibrated score for Alt 1: combines zero-shift significance, r0 lower bound, non-beaten margin
    a1_score = float(
        (0.0 if shared_rho > cfg.max_shared_voxel_rho else 1.0)
        * (1.0 - p_r0)
        * np.clip(r0 / 0.65, 0.0, 1.0)
        * math.exp(-max(0.0, z_beat) / 1.5)
        * (1.0 if n_eff >= cfg.min_n_eff else 0.2)
    ) if np.isfinite(r0) else 0.0

    results["alt1_stat_control"] = MethodDecision(
        method="alt1_stat_control",
        verdict=v1,
        reason=rsn1,
        calibrated_score=float(np.clip(a1_score, 0.0, 1.0)),
        error_estimate_um=sh_pk if np.isfinite(sh_pk) else np.nan,
        error_ci_low_um=np.nan,
        error_ci_high_um=np.nan,
        refined_shift_u_um=pk_dog["du_quad"],
        refined_shift_v_um=pk_dog["dv_quad"],
        corr_at_proposal=r0,
        corr_peak=r_pk,
        peak_shift_um=sh_pk,
        n_valid_overlap=n_ov0,
        n_eff=n_eff,
        snr_min=snr_min,
        r_ceiling=r_ceil,
        p_null_exist=p_r0,
        shared_voxel_overlap_rho=shared_rho,
        shared_voxel_count=shared_cnt,
    )

    # -------------------------------------------------------------------------
    # ALTERNATIVE 2: Constrained Local Deformation Model (Regularized Affine GN)
    # -------------------------------------------------------------------------
    init_starts = [(0.0, 0.0)]
    for _, pu, pv in pk_dog["peaks"][:3]:
        if all(math.hypot(pu - su, pv - sv) > 12.0 for su, sv in init_starts):
            init_starts.append((pu, pv))

    aff = fit_constrained_local_affine(
        case.surface_src, case.surface_dst,
        dog_data["field_src"], dog_data["field_dst"],
        dog_data["eval_mask_src"], dog_data["eval_mask_dst"],
        case.proposal, init_starts, n_eff=n_eff,
    )

    if shared_rho > cfg.max_shared_voxel_rho:
        v2, rsn2 = VERDICT_ABSTAIN, REASON_ABSTAIN_SHARED_VOXEL
        a2_score = 0.0
        e2, lo2, hi2, crlb2, rw2 = np.nan, np.nan, np.nan, np.nan, np.nan
        ref_u2, ref_v2 = np.nan, np.nan
        p_warp = 1.0
    elif not aff.get("valid", False) or n_ov0 < cfg.min_valid_pixels:
        v2, rsn2 = VERDICT_ABSTAIN, REASON_ABSTAIN_INSUFFICIENT_SUPPORT
        a2_score = 0.0
        e2, lo2, hi2, crlb2, rw2 = np.nan, np.nan, np.nan, np.nan, np.nan
        ref_u2, ref_v2 = np.nan, np.nan
        p_warp = 1.0
    else:
        e2 = aff["e_med_um"]
        lo2 = aff["ci_lo_um"]
        hi2 = aff["ci_hi_um"]
        crlb2 = aff["crlb_max_um"]
        rw2 = aff["r_warp"]
        ref_u2 = aff["refined_shift_u_um"]
        ref_v2 = aff["refined_shift_v_um"]
        # Penalize extra 4 linear DoF via effective BIC adjustment on null comparison
        r_warp_adj = math.sqrt(max(0.0, rw2 * rw2 - 4.0 / max(n_eff, 8.0)))
        p_warp_emp = float((1 + np.sum(null_rmax >= r_warp_adj)) / (len(null_rmax) + 1))
        z_w = (r_warp_adj - mu_nm) / sd_nm
        p_warp = max(p_warp_emp, float(1.0 - stats.norm.cdf(z_w)))

        if n_eff < cfg.min_n_eff:
            v2, rsn2 = VERDICT_ABSTAIN, REASON_ABSTAIN_LOW_DOF
        elif p_warp > cfg.alt2_alpha_null or rw2 < cfg.alt2_min_r_warp:
            if indistinguishable_weak:
                v2, rsn2 = VERDICT_ABSTAIN, REASON_ABSTAIN_WEAK_SNR
            elif r_ceil >= cfg.min_r_ceil_for_absent:
                v2, rsn2 = VERDICT_CONTRADICT, REASON_CONTRADICT_ABSENT
            else:
                v2, rsn2 = VERDICT_ABSTAIN, REASON_ABSTAIN_WEAK_SNR
        elif crlb2 > cfg.alt2_max_crlb_um:
            v2, rsn2 = VERDICT_ABSTAIN, REASON_ABSTAIN_POOR_PRECISION
        elif lo2 > cfg.alt2_min_ci_lo_contradict_um or e2 > TOLERANCE_UM:
            v2, rsn2 = VERDICT_CONTRADICT, REASON_CONTRADICT_DISPLACED
        elif hi2 <= cfg.alt2_max_ci_hi_support_um:
            v2, rsn2 = VERDICT_SUPPORT, REASON_SUPPORTED
        else:
            # Point estimate <= 25 um, but 95% upper bound crosses 25 um -> poor precision!
            v2, rsn2 = VERDICT_ABSTAIN, REASON_ABSTAIN_POOR_PRECISION

        # Calibrated score: probability mass below 25 um x existence significance x precision factor
        z_margin = (TOLERANCE_UM - e2) / max(0.5 * (hi2 - lo2) / 1.96, 3.0)
        p_in_aff = float(stats.norm.cdf(z_margin))
        a2_score = float(
            (1.0 - p_warp) * p_in_aff * np.clip(rw2 / 0.55, 0.0, 1.0)
            * (1.0 if crlb2 <= cfg.alt2_max_crlb_um else 0.35)
            * (1.0 if n_eff >= cfg.min_n_eff else 0.2)
        )

    results["alt2_constrained_deform"] = MethodDecision(
        method="alt2_constrained_deform",
        verdict=v2,
        reason=rsn2,
        calibrated_score=float(np.clip(a2_score, 0.0, 1.0)),
        error_estimate_um=e2,
        error_ci_low_um=lo2,
        error_ci_high_um=hi2,
        refined_shift_u_um=ref_u2,
        refined_shift_v_um=ref_v2,
        corr_at_proposal=r0,
        corr_peak=rw2,
        peak_shift_um=e2,
        n_valid_overlap=n_ov0,
        n_eff=n_eff,
        snr_min=snr_min,
        r_ceiling=r_ceil,
        p_null_exist=p_warp,
        crlb_max_um=crlb2,
        shared_voxel_overlap_rho=shared_rho,
        shared_voxel_count=shared_cnt,
    )

    # -------------------------------------------------------------------------
    # ALTERNATIVE 3: Explicit Ambiguity & Absent-Correspondence Test
    # (Profile-likelihood posterior over shifts + sidelobe separation + aperture CRLB + null)
    # -------------------------------------------------------------------------
    # Profile log-likelihood ell(delta) = -0.5 * N_eff * ln(1 - max(r, 0)^2)
    r_pos = np.where(np.isfinite(grid), np.clip(grid, 0.0, 0.995), 0.0)
    ell = np.where(np.isfinite(grid), -0.5 * n_eff * np.log(1.0 - r_pos ** 2), -1e9)
    ell_max = float(np.max(ell))
    post_unnorm = np.where(np.isfinite(grid), np.exp(np.clip(ell - ell_max, -60.0, 0.0)), 0.0)
    post_sum = float(np.sum(post_unnorm))
    post = post_unnorm / post_sum if post_sum > 0.0 else np.zeros_like(ell)

    in_tol_grid = (dist_grid <= TOLERANCE_UM) & np.isfinite(grid)
    p_in_post = float(np.sum(post[in_tol_grid]))

    # Posterior expected physical error and 95% credible radius
    post_flat = post[np.isfinite(grid)]
    dist_flat = dist_grid[np.isfinite(grid)]
    order = np.argsort(dist_flat)
    cdf_d = np.cumsum(post_flat[order])
    e_post_mean = float(np.sum(post_flat * dist_flat))
    half_bin = 0.55 * dog_data["step_um"]
    ci_lo_post = max(0.0, float(dist_flat[order][np.searchsorted(cdf_d, 0.025)]) - half_bin) if len(order) > 0 else np.nan
    ci_hi_post = (float(dist_flat[order][np.searchsorted(cdf_d, 0.975)]) + half_bin) if len(order) > 0 else np.nan

    # Distinct secondary-mode sidelobe log-likelihood gap outside 25 um basin of primary peak
    primary_u, primary_v = pk_dog["du_int"], pk_dog["dv_int"]
    outside_primary_basin = (
        np.hypot(UU - primary_u, VV - primary_v) > max(TOLERANCE_UM, 2.5 * dog_data["step_um"])
    ) & np.isfinite(grid)
    if np.any(outside_primary_basin):
        ell_second = float(np.max(ell[outside_primary_basin]))
        sidelobe_dll = ell_max - ell_second
    else:
        sidelobe_dll = 10.0

    # Directional aperture CRLB from local Hessian of profile log-likelihood at peak
    crlb_3 = np.nan
    if isinstance(pk_dog["H_r"], np.ndarray) and r_pk > 0.05:
        # H_ell ~ (N_eff * r / (1 - r^2)) * (-H_r)
        scale_ll = n_eff * max(r_pk, 0.05) / max(1.0 - r_pk * r_pk, 0.05)
        info_mat = -scale_ll * pk_dog["H_r"]
        eigs = np.linalg.eigvalsh(0.5 * (info_mat + info_mat.T))
        lam_min = float(eigs[0])
        crlb_3 = float(1.0 / math.sqrt(lam_min)) if lam_min > 1e-6 else 999.0
    else:
        crlb_3 = 999.0

    if shared_rho > cfg.max_shared_voxel_rho:
        v3, rsn3 = VERDICT_ABSTAIN, REASON_ABSTAIN_SHARED_VOXEL
    elif n_ov0 < cfg.min_valid_pixels:
        v3, rsn3 = VERDICT_ABSTAIN, REASON_ABSTAIN_INSUFFICIENT_SUPPORT
    elif n_eff < cfg.min_n_eff:
        v3, rsn3 = VERDICT_ABSTAIN, REASON_ABSTAIN_LOW_DOF
    elif p_exist > cfg.alt3_alpha_exist:
        # No statistically significant correspondence above matched-spectrum search null!
        if indistinguishable_weak:
            v3, rsn3 = VERDICT_ABSTAIN, REASON_ABSTAIN_WEAK_SNR
        elif r_ceil >= cfg.min_r_ceil_for_absent and sidelobe_dll < cfg.alt3_min_sidelobe_ll and r_pk >= 0.35:
            # High periodic correlation matching surrogates -> periodic fiber ambiguity!
            v3, rsn3 = VERDICT_ABSTAIN, REASON_ABSTAIN_PERIODIC_AMBIG
        elif r_ceil >= cfg.min_r_ceil_for_absent:
            v3, rsn3 = VERDICT_CONTRADICT, REASON_CONTRADICT_ABSENT
        else:
            v3, rsn3 = VERDICT_ABSTAIN, REASON_ABSTAIN_WEAK_SNR
    elif sidelobe_dll < cfg.alt3_min_sidelobe_ll or crlb_3 > cfg.alt3_max_crlb_um:
        v3, rsn3 = VERDICT_ABSTAIN, REASON_ABSTAIN_PERIODIC_AMBIG
    elif p_in_post < (1.0 - cfg.alt3_min_p_in) and sh_pk > TOLERANCE_UM:
        v3, rsn3 = VERDICT_CONTRADICT, REASON_CONTRADICT_DISPLACED
    elif p_in_post >= cfg.alt3_min_p_in and sh_pk <= TOLERANCE_UM:
        v3, rsn3 = VERDICT_SUPPORT, REASON_SUPPORTED
    else:
        v3, rsn3 = VERDICT_ABSTAIN, REASON_ABSTAIN_POOR_PRECISION

    a3_score = float(
        (0.0 if shared_rho > cfg.max_shared_voxel_rho else 1.0)
        * (1.0 - p_exist)
        * p_in_post
        * (1.0 - math.exp(-max(0.0, sidelobe_dll) / 2.0))
        * (1.0 if crlb_3 <= cfg.alt3_max_crlb_um else 0.35)
        * (1.0 if n_eff >= cfg.min_n_eff else 0.2)
    )

    results["alt3_ambiguity_absent"] = MethodDecision(
        method="alt3_ambiguity_absent",
        verdict=v3,
        reason=rsn3,
        calibrated_score=float(np.clip(a3_score, 0.0, 1.0)),
        error_estimate_um=e_post_mean,
        error_ci_low_um=ci_lo_post,
        error_ci_high_um=ci_hi_post,
        refined_shift_u_um=pk_dog["du_quad"],
        refined_shift_v_um=pk_dog["dv_quad"],
        corr_at_proposal=r0,
        corr_peak=r_pk,
        peak_shift_um=sh_pk,
        n_valid_overlap=n_ov0,
        n_eff=n_eff,
        snr_min=snr_min,
        r_ceiling=r_ceil,
        p_null_exist=p_exist,
        posterior_p_in=p_in_post,
        sidelobe_delta_ll=sidelobe_dll,
        crlb_max_um=crlb_3,
        shared_voxel_overlap_rho=shared_rho,
        shared_voxel_count=shared_cnt,
    )

    # -------------------------------------------------------------------------
    # ALTERNATIVE 4: Joint Calibrated Deformation + Ambiguity/Absent + Voxel Guard
    # Combines Alt 2's constrained affine deformation (handling rotations, unequal
    # sampling, smooth warps) with Alt 3's periodic/sidelobe ambiguity, absent-
    # correspondence null test, and exact shared-voxel guard!
    # -------------------------------------------------------------------------
    sidelobe_dll_4 = sidelobe_dll
    if shared_rho > cfg.max_shared_voxel_rho:
        v4, rsn4 = VERDICT_ABSTAIN, REASON_ABSTAIN_SHARED_VOXEL
        a4_score = 0.0
        e4, lo4, hi4, crlb4 = np.nan, np.nan, np.nan, np.nan
        ref_u4, ref_v4 = np.nan, np.nan
        p_ex4 = 1.0
        rw4 = np.nan
    elif not aff.get("valid", False) or n_ov0 < cfg.min_valid_pixels:
        v4, rsn4 = VERDICT_ABSTAIN, REASON_ABSTAIN_INSUFFICIENT_SUPPORT
        a4_score = 0.0
        e4, lo4, hi4, crlb4 = np.nan, np.nan, np.nan, np.nan
        ref_u4, ref_v4 = np.nan, np.nan
        p_ex4 = 1.0
        rw4 = np.nan
    else:
        e4 = aff["e_med_um"]
        lo4 = aff["ci_lo_um"]
        hi4 = aff["ci_hi_um"]
        crlb4 = aff["crlb_max_um"]
        rw4 = aff["r_warp"]
        ref_u4 = aff["refined_shift_u_um"]
        ref_v4 = aff["refined_shift_v_um"]

        # Choose better-evidenced existence p-value (rigid peak vs BIC-adjusted affine fit)
        r_warp_bic = math.sqrt(max(0.0, rw4 * rw4 - 4.0 / max(n_eff, 8.0)))
        p_warp_emp = float((1 + np.sum(null_rmax >= r_warp_bic)) / (len(null_rmax) + 1))
        p_warp_par = float(1.0 - stats.norm.cdf((r_warp_bic - mu_nm) / sd_nm))
        p_ex4 = min(p_exist, max(p_warp_emp, p_warp_par))

        # Re-evaluate sidelobe uniqueness: if affine significantly lifts primary peak over
        # rigid sidelobes, update effective sidelobe gap using BIC-adjusted affine log-likelihood
        ell_warp = -0.5 * n_eff * math.log(max(1.0 - r_warp_bic ** 2, 0.01))
        ell_best = max(ell_max, ell_warp)
        sidelobe_dll_4 = (ell_best - ell_second) if np.any(outside_primary_basin) else 10.0

        # Effective ambiguity check: catches periodic fibers AND 1D aperture ridges
        ambiguous_4 = (sidelobe_dll_4 < cfg.alt4_min_sidelobe_ll) or (crlb4 > cfg.alt4_max_crlb_um)
        # Also if rigid peak had strong competing sidelobe without affine lift:
        if aff["lin_frob"] < 0.04 and p_in_post < cfg.alt4_min_p_in and e4 <= TOLERANCE_UM:
            ambiguous_4 = True

        if n_eff < cfg.min_n_eff:
            v4, rsn4 = VERDICT_ABSTAIN, REASON_ABSTAIN_LOW_DOF
        elif p_ex4 > cfg.alt4_alpha_exist or max(rw4, r_pk) < cfg.alt4_min_r_warp:
            if indistinguishable_weak:
                v4, rsn4 = VERDICT_ABSTAIN, REASON_ABSTAIN_WEAK_SNR
            elif r_ceil >= cfg.min_r_ceil_for_absent and sidelobe_dll_4 < cfg.alt4_min_sidelobe_ll and max(rw4, r_pk) >= 0.35:
                v4, rsn4 = VERDICT_ABSTAIN, REASON_ABSTAIN_PERIODIC_AMBIG
            elif r_ceil >= cfg.min_r_ceil_for_absent:
                v4, rsn4 = VERDICT_CONTRADICT, REASON_CONTRADICT_ABSENT
            else:
                v4, rsn4 = VERDICT_ABSTAIN, REASON_ABSTAIN_WEAK_SNR
        elif ambiguous_4:
            v4, rsn4 = VERDICT_ABSTAIN, REASON_ABSTAIN_PERIODIC_AMBIG
        elif lo4 > TOLERANCE_UM or e4 > TOLERANCE_UM:
            v4, rsn4 = VERDICT_CONTRADICT, REASON_CONTRADICT_DISPLACED
        elif hi4 <= cfg.alt4_max_ci_hi_support_um:
            v4, rsn4 = VERDICT_SUPPORT, REASON_SUPPORTED
        else:
            v4, rsn4 = VERDICT_ABSTAIN, REASON_ABSTAIN_POOR_PRECISION

        # Joint calibrated support score
        z_m4 = (TOLERANCE_UM - e4) / max(0.5 * (hi4 - lo4) / 1.96, 3.0)
        p_in_joint = float(stats.norm.cdf(z_m4))
        # Blend with shift posterior when deformation is nearly rigid
        if aff["lin_frob"] < 0.04:
            p_in_joint = min(p_in_joint, 0.5 * (p_in_joint + p_in_post))
        a4_score = float(
            (1.0 - p_ex4)
            * p_in_joint
            * (1.0 - math.exp(-max(0.0, sidelobe_dll_4) / 1.8))
            * (1.0 if crlb4 <= cfg.alt4_max_crlb_um else 0.3)
            * (1.0 if n_eff >= cfg.min_n_eff else 0.2)
        )

    results["alt4_joint_calibrated"] = MethodDecision(
        method="alt4_joint_calibrated",
        verdict=v4,
        reason=rsn4,
        calibrated_score=float(np.clip(a4_score, 0.0, 1.0)),
        error_estimate_um=e4,
        error_ci_low_um=lo4,
        error_ci_high_um=hi4,
        refined_shift_u_um=ref_u4,
        refined_shift_v_um=ref_v4,
        corr_at_proposal=r0,
        corr_peak=rw4,
        peak_shift_um=e4,
        n_valid_overlap=n_ov0,
        n_eff=n_eff,
        snr_min=snr_min,
        r_ceiling=r_ceil,
        p_null_exist=p_ex4,
        posterior_p_in=p_in_post,
        sidelobe_delta_ll=sidelobe_dll_4 if aff.get("valid", False) else np.nan,
        crlb_max_um=crlb4,
        shared_voxel_overlap_rho=shared_rho,
        shared_voxel_count=shared_cnt,
    )

    return results


# =============================================================================
# 8. Seeded Decisive Benchmark Generator (Paired Surrounding Texture + Noise)
# =============================================================================

def generate_paired_cases_from_source(
    seed: int,
    source_group: str,
    pair_id: str,
    split: str,
    texture_family: str,
    scenario: str,
    direction: str,
    pitch_um: float,
    target_shape: str = "disk",
    target_radius_um: float = 95.0,
    correct_jump_um: float = 0.0,
    wrong_jump_um: float = 28.0,
    include_unrelated: bool = True,
    delta_z_voxels: float = 2.5,
    noise_std: float = 0.45,
    contrast_scale: float = 1.0,
    bg_rot_rad: float = 0.0,
    bg_warp_amp_um: float = 0.0,
    tgt_local_rot_rad: float = 0.0,
    tgt_local_shear: float = 0.0,
    sample_pitch_b_factor: float = 1.0,
    gap_frac: float = 0.0,
    fold_z_amp_um: float = 0.0,
    fold_lat_amp_um: float = 0.0,
    period_um: float = 60.0,
) -> List[SyntheticCase]:
    """
    Generate paired CORRECT, WRONG, and (optionally) NO_CORRESPONDENCE cases sharing
    100% IDENTICAL surrounding texture, 3D CT voxel noise, and surrounding-fitted
    frozen proposal!

    Physical construction:
      - One 3D CT volume V(z, y, x) with isotropic voxel pitch `pitch_um`.
      - Sheet A lives at z_A = z_mid - 0.5 * delta_z_voxels * h (+ fold z(u,v)).
      - Sheet B lives at z_B = z_mid + 0.5 * delta_z_voxels * h (+ fold z(u,v)).
      - When delta_z_voxels >= 2.2, A and B have 0 shared 3D voxels (independent CT noise).
      - When delta_z_voxels < 2.0, A and B share trilinear 3D voxels in V (testing spurious
        agreement from shared CT voxel noise).
      - Surrounding voxels (outside target influence zone) are BIT-FOR-BIT IDENTICAL across
        the paired CORRECT, WRONG, and NO_CORRESPONDENCE cases!
    """
    rng = np.random.default_rng(seed)

    # Volume dimensions: 1060 um x 1060 um x 24 voxels
    grid_half_um = 460.0
    Nx = int(math.ceil(1060.0 / pitch_um))
    Ny = Nx
    Nz = 24
    vol_cx = 0.5 * (Nx - 1) * pitch_um
    vol_cy = 0.5 * (Ny - 1) * pitch_um
    z_mid = 0.5 * (Nz - 1) * pitch_um

    # Generate underlying material texture of sheet A on a fine coordinate grid matching volume
    fiber_angle = float(rng.uniform(0.0, math.pi))
    tex_A = _generate_2d_texture_field(
        rng, texture_family, Ny, Nx, pitch_um,
        fiber_angle_rad=fiber_angle, period_um=period_um, contrast_scale=contrast_scale
    )
    # Independent unrelated papyrus texture for NO_CORRESPONDENCE target (same family & contrast!)
    tex_unrel = _generate_2d_texture_field(
        rng, texture_family, Ny, Nx, pitch_um,
        fiber_angle_rad=float(rng.uniform(0.0, math.pi)),
        period_um=period_um, contrast_scale=contrast_scale,
    )

    # Common 3D voxel CT noise realization shared across paired variants!
    base_noise_3d = rng.normal(0.0, noise_std, size=(Nz, Ny, Nx))

    # Background displacement (subpixel shifts + optional rotation/warp)
    bg_trans = rng.uniform(-18.0, 18.0, size=2)
    # Random unit direction for target jump
    jump_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    jump_dir = np.array([math.cos(jump_ang), math.sin(jump_ang)])

    # Random target shape orientation
    shape_ang = float(rng.uniform(0.0, math.pi))

    # Optional gap mask (cracks/voids) applied identically across pair
    n_side_a = int(round(2.0 * grid_half_um / pitch_um)) + 1
    gap_mask_a = np.ones((n_side_a, n_side_a), dtype=bool)
    if gap_frac > 0.0:
        # Smooth blob/crack voids
        gfield = ndimage.gaussian_filter(rng.standard_normal((n_side_a, n_side_a)), sigma=2.2)
        thresh = np.quantile(gfield, gap_frac)
        gap_mask_a = gfield > thresh

    sample_pitch_b = pitch_um * sample_pitch_b_factor
    n_side_b = int(round(2.0 * grid_half_um / sample_pitch_b)) + 1
    gap_mask_b = np.ones((n_side_b, n_side_b), dtype=bool)
    if gap_frac > 0.0:
        gfield_b = ndimage.gaussian_filter(rng.standard_normal((n_side_b, n_side_b)), sigma=2.0)
        gap_mask_b = gfield_b > np.quantile(gfield_b, gap_frac * 0.65)

    # Helper to construct one variant's 3D CT volume & surfaces
    z_A = z_mid - 0.5 * delta_z_voxels * pitch_um
    z_B = z_mid + 0.5 * delta_z_voxels * pitch_um

    # Volume grid in tangent (u, v) coordinates
    vx = (np.arange(Nx) * pitch_um) - vol_cx
    vy = (np.arange(Ny) * pitch_um) - vol_cy
    VX, VY = np.meshgrid(vx, vy)
    V_uv = np.stack([VX, VY], axis=-1)

    # Shape-aware target extent (strips extend to ~1.6*radius, L-shapes to ~1.42*radius)
    shape_ext_factor = 1.65 if target_shape == "strip" else (1.45 if target_shape == "l_shape" else 1.05)
    max_shape_r = target_radius_um * shape_ext_factor

    # Smooth spatial blend mask for unrelated target replacement on sheet B's slab
    r_vol = np.hypot(VX, VY)
    # Strictly inside target+search zone, zero outside before surrounding fitting ring!
    core_r = min(max_shape_r + 35.0, 225.0)
    outer_r = min(core_r + 35.0, 265.0)
    t_blend = np.clip((r_vol - core_r) / max(outer_r - core_r, 1.0), 0.0, 1.0)
    unrel_blend = 1.0 - (6.0 * t_blend**5 - 15.0 * t_blend**4 + 10.0 * t_blend**3)

    # Build z-weighting so upper half of volume carries B's signal and lower half carries A's signal
    # (when delta_z == 0, both sample the exact same z_mid plane -> full voxel sharing!)
    vz = np.arange(Nz) * pitch_um

    variants = [
        ("CORRECT", correct_jump_um, False),
        ("WRONG", wrong_jump_um, False),
    ]
    if include_unrelated:
        variants.append(("NO_CORRESPONDENCE", np.nan, True))

    cases: List[SyntheticCase] = []
    cached_proposal: Optional[ProposalFit] = None
    cached_res_zncc: float = np.nan
    cached_res_shift: float = np.nan

    for v_label, jump_mag, is_unrel in variants:
        if is_unrel:
            dfield = DisplacementField(
                bg_trans_um=bg_trans,
                bg_rot_rad=bg_rot_rad,
                warp_amp_um=bg_warp_amp_um,
                tgt_jump_um=np.zeros(2),
                tgt_core_radius_um=core_r,
                tgt_outer_radius_um=outer_r,
            )
        else:
            dfield = DisplacementField(
                bg_trans_um=bg_trans,
                bg_rot_rad=bg_rot_rad,
                warp_amp_um=bg_warp_amp_um,
                tgt_jump_um=jump_mag * jump_dir,
                tgt_core_radius_um=core_r,
                tgt_outer_radius_um=outer_r,
                tgt_local_rot_rad=tgt_local_rot_rad,
                tgt_local_shear=tgt_local_shear,
                fold_amp_um=fold_lat_amp_um,
            )

        # Evaluate B's material texture by pulling back A(y - d(y))!
        x_pull = dfield.eval_F(V_uv)  # (Ny, Nx, 2)
        px_col = (x_pull[..., 0] + vol_cx) / pitch_um
        px_row = (x_pull[..., 1] + vol_cy) / pitch_um
        tex_B = ndimage.map_coordinates(tex_A, [px_row, px_col], order=3, mode="reflect")
        # Slight realistic through-sheet depth evolution (mild PSF difference)
        tex_B = ndimage.gaussian_filter(tex_B, sigma=0.35)

        if is_unrel:
            # Replace ONLY target region on B with independent unrelated papyrus surface!
            tex_B = (1.0 - unrel_blend) * tex_B + unrel_blend * tex_unrel

        # Populate common 3D CT volume V(z, y, x) = signal(z, y, x) + base_noise_3d(z, y, x)
        # Note: surrounding pixels have IDENTICAL tex_A, tex_B, and base_noise_3d across variants!
        vol = base_noise_3d.copy()
        if fold_z_amp_um != 0.0:
            z_mid_2d = z_mid + fold_z_amp_um * np.exp(-0.5 * (VX / 90.0) ** 2) * np.cos(VY / 220.0)
        else:
            z_mid_2d = np.full_like(VX, z_mid)

        if delta_z_voxels < 0.25:
            # Same-plane shared-voxel regime: A and B sample the same z-slice
            if is_unrel:
                for iz in range(Nz):
                    w_b = (vz[iz] > z_mid_2d).astype(np.float64)
                    vol[iz] += (1.0 - w_b) * tex_A + w_b * tex_B
            else:
                same_tex = (jump_mag == 0.0 and bg_rot_rad == 0.0 and np.linalg.norm(bg_trans) < 1e-6)
                for iz in range(Nz):
                    if same_tex:
                        vol[iz] += tex_A
                    else:
                        w_b = (vz[iz] > z_mid_2d).astype(np.float64)
                        vol[iz] += (1.0 - w_b) * tex_A + w_b * tex_B
        else:
            # Smooth transition across curved mid-surface z_mid_2d between sheet A's slab and sheet B's slab
            for iz in range(Nz):
                alpha_z = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (0.25 * pitch_um), -40.0, 40.0)))
                vol[iz] += (1.0 - alpha_z) * tex_A + alpha_z * tex_B

        # Sample both surfaces from the SINGLE 3D CT volume!
        surf_A = _build_surface_grid(
            name="A", volume=vol, pitch_um=pitch_um, sample_pitch_um=pitch_um,
            grid_half_extent_um=grid_half_um, z_center_um=z_A,
            fold_z_amp_um=fold_z_amp_um, valid_mask_override=gap_mask_a,
        )
        surf_B = _build_surface_grid(
            name="B", volume=vol, pitch_um=pitch_um, sample_pitch_um=sample_pitch_b,
            grid_half_extent_um=grid_half_um, z_center_um=z_B,
            fold_z_amp_um=fold_z_amp_um, valid_mask_override=gap_mask_b,
        )

        # Select source and destination surfaces based on direction (crossed independently!)
        if direction == "A_to_B":
            surf_src, surf_dst = surf_A, surf_B
        else:
            surf_src, surf_dst = surf_B, surf_A

        target_mask = _make_target_mask(surf_src.uv_coords_um, target_shape, target_radius_um, angle_rad=shape_ang)

        # Shape-aware preliminary voxel exclusion envelope around target + full search shifts
        r_src = np.hypot(surf_src.uv_coords_um[..., 0], surf_src.uv_coords_um[..., 1])
        r_dst = np.hypot(surf_dst.uv_coords_um[..., 0], surf_dst.uv_coords_um[..., 1])
        actual_tgt_r = float(np.max(r_src[target_mask])) if np.any(target_mask) else max_shape_r
        prelim_excl_src = surf_src.footprint.voxels_for_mask(r_src <= (actual_tgt_r + 95.0))
        prelim_excl_dst = surf_dst.footprint.voxels_for_mask(r_dst <= (actual_tgt_r + 125.0))
        exact_excl = np.union1d(prelim_excl_src, prelim_excl_dst)

        # Fit frozen proposal strictly on surrounding tissue (cache across pair so it's provably identical!)
        if cached_proposal is None:
            proposal, res_zncc, res_shift = fit_surrounding_proposal_bidirectional(
                surf_A, surf_B, direction=direction, target_voxels_exclude=exact_excl
            )
            cached_proposal = proposal
            cached_res_zncc = res_zncc
            cached_res_shift = res_shift
        else:
            proposal = cached_proposal
            res_zncc = cached_res_zncc
            res_shift = cached_res_shift

        # Exact target evaluation voxel trace across BOTH sheets & ALL searched shifts
        v_target_all, eval_mask_src, eval_mask_dst = trace_target_evaluation_voxels(
            surf_src, surf_dst, target_mask, proposal,
            search_radius_um=65.0, search_step_um=surf_dst.sample_pitch_um,
        )

        # Verify STRICT disjointness between fitting voxels and target evaluation voxels!
        # Iterate exclusion expansion until V_fit intersect V_target == empty.
        overlap_ft = np.intersect1d(proposal.v_fit_ids, v_target_all, assume_unique=True)
        n_refits = 0
        while len(overlap_ft) > 0 and n_refits < 4:
            exact_excl = np.union1d(exact_excl, v_target_all)
            proposal, res_zncc, res_shift = fit_surrounding_proposal_bidirectional(
                surf_A, surf_B, direction=direction, target_voxels_exclude=exact_excl
            )
            if v_label == "CORRECT":
                cached_proposal = proposal
                cached_res_zncc = res_zncc
                cached_res_shift = res_shift
            v_target_all, eval_mask_src, eval_mask_dst = trace_target_evaluation_voxels(
                surf_src, surf_dst, target_mask, proposal,
                search_radius_um=65.0, search_step_um=surf_dst.sample_pitch_um,
            )
            overlap_ft = np.intersect1d(proposal.v_fit_ids, v_target_all, assume_unique=True)
            n_refits += 1

        # Compute cross-view shared target voxels at frozen proposal
        src_uv_t = surf_src.uv_coords_um[eval_mask_src]
        base_dst_uv = proposal.predict_partner_uv(src_uv_t)
        rr0, cc0 = surf_dst.uv_to_rc(base_dst_uv)
        _, bok0, touched0 = bilinear_sample_and_support(surf_dst.intensities, surf_dst.valid_mask, rr0, cc0)
        ov0_mask = np.zeros(surf_src.shape, dtype=bool)
        ov0_mask[eval_mask_src] = bok0
        sh_cnt, sh_rho = compute_shared_voxel_overlap(
            surf_src.footprint, ov0_mask, surf_dst.footprint, touched0
        )

        # Verify forward/inverse ground truth and observable landmark errors
        n_tgt = int(np.sum(target_mask))
        t_pts_uv = surf_src.uv_coords_um[eval_mask_src]
        prop_dst_uv = proposal.predict_partner_uv(t_pts_uv)

        if is_unrel:
            truth = TruthSummary(
                case_type="NO_CORRESPONDENCE",
                true_median_error_um=np.nan,
                true_p95_error_um=np.nan,
                n_target_pixels=n_tgt,
                n_observable_landmarks=0,
                lost_support_count=0,
                lost_support_frac=0.0,
                inv_residual_median_um=0.0,
                inv_residual_p95_um=0.0,
                inv_residual_max_um=0.0,
                true_target_jump_um=np.nan,
                min_jacobian_det=1.0,
            )
        else:
            if direction == "A_to_B":
                # Solve y - d(y) = x for forward truth!
                true_dst_uv, inv_res, det_J, invertible = dfield.invert_forward(t_pts_uv)
            else:
                # B -> A exact pullback is x = y - d(y); also verify round-trip inverse residual!
                true_dst_uv = dfield.eval_F(t_pts_uv)
                y_rt, inv_res, det_J, invertible = dfield.invert_forward(true_dst_uv)
                # Confirm round-trip matches t_pts_uv
                rt_err = np.linalg.norm(y_rt - t_pts_uv, axis=-1)
                inv_res = np.maximum(inv_res, rt_err)
                invertible = invertible & (rt_err < 1e-2)

            # Check whether true_dst_uv has valid bilinear support on surf_dst
            rr_t, cc_t = surf_dst.uv_to_rc(true_dst_uv)
            _, dst_valid_ok, _ = bilinear_sample_and_support(
                surf_dst.intensities, surf_dst.valid_mask, rr_t, cc_t
            )
            obs_ok = invertible & dst_valid_ok
            n_obs = int(np.sum(obs_ok))
            n_lost = int(len(t_pts_uv) - n_obs) + int(n_tgt - len(t_pts_uv))
            lost_frac = n_lost / max(n_tgt, 1)

            if n_obs > 0:
                # Physical error in um on observable target landmarks
                errs = np.linalg.norm(prop_dst_uv[obs_ok] - true_dst_uv[obs_ok], axis=-1)
                med_err = float(np.median(errs))
                p95_err = float(np.percentile(errs, 95.0))
                actual_label = "WRONG" if med_err > TOLERANCE_UM else "CORRECT"
            else:
                med_err, p95_err = np.nan, np.nan
                actual_label = "WRONG"

            truth = TruthSummary(
                case_type=actual_label,
                true_median_error_um=med_err,
                true_p95_error_um=p95_err,
                n_target_pixels=n_tgt,
                n_observable_landmarks=n_obs,
                lost_support_count=n_lost,
                lost_support_frac=float(lost_frac),
                inv_residual_median_um=float(np.median(inv_res)) if len(inv_res) > 0 else 0.0,
                inv_residual_p95_um=float(np.percentile(inv_res, 95.0)) if len(inv_res) > 0 else 0.0,
                inv_residual_max_um=float(np.max(inv_res)) if len(inv_res) > 0 else 0.0,
                true_target_jump_um=float(jump_mag),
                min_jacobian_det=float(np.min(det_J)) if len(det_J) > 0 else 1.0,
            )

        case_id = f"{pair_id}_{v_label}"
        cases.append(SyntheticCase(
            case_id=case_id,
            source_group=source_group,
            pair_id=pair_id,
            split=split,
            texture_family=texture_family,
            scenario=scenario,
            direction=direction,
            pitch_um=pitch_um,
            delta_z_voxels=delta_z_voxels,
            target_shape=target_shape,
            target_radius_um=target_radius_um,
            surface_src=surf_src,
            surface_dst=surf_dst,
            target_mask=target_mask,
            proposal=proposal,
            truth=truth,
            v_target_ids=v_target_all,
            v_fit_target_intersection=int(len(overlap_ft)),
            shared_voxel_count_at_proposal=sh_cnt,
            shared_voxel_rho_at_proposal=sh_rho,
            reserved_ring_zncc=res_zncc,
            reserved_ring_shift_um=res_shift,
        ))

    return cases


# =============================================================================
# 9. Per-Target Audit Record Serialization
# =============================================================================

def build_audit_record(case: SyntheticCase, dec: MethodDecision) -> Dict[str, Any]:
    """Build complete per-target audit dictionary with strict schema and zero fictitious fields."""
    return {
        # Case & provenance identifiers
        "case_id": case.case_id,
        "source_group": case.source_group,
        "pair_id": case.pair_id,
        "split": case.split,
        "texture_family": case.texture_family,
        "scenario": case.scenario,
        "direction": case.direction,
        "pitch_um": case.pitch_um,
        "delta_z_voxels": case.delta_z_voxels,
        "target_shape": case.target_shape,
        "target_radius_um": case.target_radius_um,
        # Leakage & geometry audit
        "v_fit_count": int(len(case.proposal.v_fit_ids)),
        "v_target_count": int(len(case.v_target_ids)),
        "v_fit_target_overlap": int(case.v_fit_target_intersection),
        "shared_target_voxel_count": int(dec.shared_voxel_count),
        "shared_target_voxel_rho": float(dec.shared_voxel_overlap_rho),
        "surrounding_zncc": float(case.proposal.surrounding_zncc),
        "surrounding_fb_error_um": float(case.proposal.fb_cycle_error_um),
        # Ground-truth audit (NO_CORRESPONDENCE strictly NaN for displacement/error)
        "truth_type": case.truth.case_type,
        "true_median_error_um": case.truth.true_median_error_um,
        "true_p95_error_um": case.truth.true_p95_error_um,
        "n_target_pixels": case.truth.n_target_pixels,
        "n_observable_landmarks": case.truth.n_observable_landmarks,
        "lost_support_count": case.truth.lost_support_count,
        "lost_support_frac": case.truth.lost_support_frac,
        "inv_residual_median_um": case.truth.inv_residual_median_um,
        "inv_residual_p95_um": case.truth.inv_residual_p95_um,
        "inv_residual_max_um": case.truth.inv_residual_max_um,
        "min_jacobian_det": case.truth.min_jacobian_det,
        # Method verdict on FROZEN original proposal
        "method": dec.method,
        "verdict": dec.verdict,
        "reason": dec.reason,
        "calibrated_score": dec.calibrated_score,
        "error_estimate_um": dec.error_estimate_um,
        "error_ci_low_um": dec.error_ci_low_um,
        "error_ci_high_um": dec.error_ci_high_um,
        # Separate refined displacement (strictly decoupled from frozen verdict)
        "refined_shift_u_um": dec.refined_shift_u_um,
        "refined_shift_v_um": dec.refined_shift_v_um,
        # Statistical & ambiguity diagnostics
        "corr_at_proposal": dec.corr_at_proposal,
        "corr_peak": dec.corr_peak,
        "peak_shift_um": dec.peak_shift_um,
        "n_valid_overlap": dec.n_valid_overlap,
        "n_eff": dec.n_eff,
        "snr_min": dec.snr_min,
        "r_ceiling": dec.r_ceiling,
        "p_null_exist": dec.p_null_exist,
        "posterior_p_in": dec.posterior_p_in,
        "sidelobe_delta_ll": dec.sidelobe_delta_ll,
        "crlb_max_um": dec.crlb_max_um,
    }
