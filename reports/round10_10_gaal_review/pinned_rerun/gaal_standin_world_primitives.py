"""Gaal stand-in world primitives for the Round 10.10 independent review (`0.00 CU`, CPU only).

WHY THIS FILE EXISTS
--------------------
Every Round 10.5-10.10 estimator calls `load_coscientist_verifier_readonly()` and uses a handful of
names from the Co-Scientist Round 10.3 return module (`ct_alignment_verifier.py`).  That return
directory carries a `.gitignore` containing `*`, so the module is NOT in the public GitHub clone and
none of the full-pipeline synthetic batteries can run from a fresh checkout.

THIS IS NOT THE CO-SCIENTIST VERIFIER.  It is an independent re-implementation of the small API
surface that the Round 10.10 flat battery actually touches, written from (a) the call sites and
keyword names visible in the committed repo code and (b) committed numeric fingerprints.  What is
pinned to committed evidence and what is a guess is stated per item below:

  PINNED TO COMMITTED EVIDENCE
  * dataclass field names (`SampledSurface`, `TrilinearFootprint`, `ProposalFit`) - copied from the
    keyword arguments used at repo call sites (`round10_6_registration.py`, `round10_8_registration.py`);
  * `_build_surface_grid(name, volume, pitch, sample_pitch, half_extent, z_um)` - delegates to the
    repo's own `_build_surface_from_z_profile` with a constant height.  The resulting
    `n_side = round(2 * half / pitch) + 1`, `linspace(-half, half, n_side)` grid reproduces the
    committed `n_original_eligible` disk counts EXACTLY (`384` at `8.640`, `332` at `9.362`);
    two other plausible conventions give `385/316` and `373/325`;
  * `estimate_effective_dof` - the repo's `fast_estimate_effective_dof_precomputed`, documented in
    `round10_8_registration.py` as a `< 1e-12` match to the verifier's function;
  * trilinear voxel-ID packing - the repo's `_surface_trilinear_ids_and_weights`.

  GUESSED (semantics inferred, not verifiable without the untouched module)
  * `SampledSurface.uv_to_rc` and `ProposalFit.predict_partner_uv` (methods the repo calls on the
    verifier's records; implemented with the same origin / nominal-pitch convention as the repo's
    own inline conversions);
  * `trace_target_evaluation_voxels` (which destination pixels a searched target can touch);
  * `TrilinearFootprint.voxels_for_mask` activity rule (`weight > 0` vs `weight != 0`);
  * `masked_zncc` default `min_valid`; `_quad_subpixel_offset` / `_quad_eval_value` conventions;
  * `_make_target_mask` is implemented for `"disk"` only.

  DELIBERATELY NOT A REPRODUCTION
  * `_generate_2d_texture_field`: the Co-Scientist texture families cannot be reconstructed.  The
    generators here are independent stand-in families with the same call signature and the same
    zero-mean / unit-variance normalisation that the battery's `sqrt(0.8) / sqrt(0.2)` mixing implies.
    Worlds built from them are therefore NEW worlds from a different generator, never replicas.

Nothing in this file is written into any `Return/` directory; `gaal_probe_common.install_world_primitives`
injects it in-process only, and prefers the untouched verifier whenever that file is present and its
sha256 matches the value pinned in the committed Round 10.5-10.8 manifests.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

STANDIN_ID = "gaal_standin_world_primitives_v1"
IS_COSCIENTIST_VERIFIER = False

# Activity rule for `voxels_for_mask`: "positive" (weight > 0) or "nonzero" (|weight| > 0).
# Demixed multi-station footprints carry NEGATIVE linear weights, so the two rules differ there.
VOXEL_ACTIVITY_RULE = "nonzero"
# Search-region shape assumed for `trace_target_evaluation_voxels`: "square" or "disk".
TRACE_SEARCH_SHAPE = "square"
MASKED_ZNCC_DEFAULT_MIN_VALID = 8


# ----------------------------------------------------------------------------------------------
# Records (field names copied from repo call sites)
# ----------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TrilinearFootprint:
    voxel_ids: np.ndarray
    weights: np.ndarray
    volume_shape: Tuple[int, int, int]

    def voxels_for_mask(self, mask: np.ndarray) -> np.ndarray:
        m = np.asarray(mask, dtype=bool)
        ids = np.asarray(self.voxel_ids)[m]
        wts = np.asarray(self.weights)[m]
        if VOXEL_ACTIVITY_RULE == "positive":
            act = (ids >= 0) & (wts > 0.0)
        else:
            act = (ids >= 0) & (np.abs(wts) > 0.0)
        return np.unique(ids[act]).astype(np.int64)


@dataclasses.dataclass(frozen=True)
class SampledSurface:
    name: str
    pitch_um: float
    sample_pitch_um: float
    origin_uv_um: Tuple[float, float]
    positions_um: np.ndarray
    tangents_u: np.ndarray
    tangents_v: np.ndarray
    normals: np.ndarray
    valid_mask: np.ndarray
    footprint: Any
    intensities: np.ndarray
    uv_coords_um: np.ndarray

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(int(x) for x in np.asarray(self.valid_mask).shape)  # type: ignore[return-value]

    def uv_to_rc(self, uv_um: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Chart (u, v) in um -> fractional (row, col).  Uses the NOMINAL `sample_pitch_um` with
        `origin_uv_um`, exactly like the repo's own inline conversions (`round10_8_registration.py`
        lines 962 and 1217).  On `_build_surface_grid` charts the realised linspace spacing differs
        from the nominal pitch, which is the grid-scale bias documented in `gaal_grid_scale_bias.json`."""
        uv = np.asarray(uv_um, dtype=np.float64)
        u0, v0 = self.origin_uv_um
        inv_sp = 1.0 / float(self.sample_pitch_um)
        return (uv[..., 1] - float(v0)) * inv_sp, (uv[..., 0] - float(u0)) * inv_sp


@dataclasses.dataclass(frozen=True)
class ProposalFit:
    direction: str
    affine_A: np.ndarray
    trans_um: np.ndarray
    surrounding_zncc: float
    fb_cycle_error_um: float
    n_surr_octants_valid: int
    v_fit_ids: np.ndarray

    def predict_partner_uv(self, uv_um: np.ndarray) -> np.ndarray:
        """`P(u) = A_P u + t_P` in chart um, (u, v) order."""
        uv = np.asarray(uv_um, dtype=np.float64)
        return uv @ np.asarray(self.affine_A, dtype=np.float64).T + np.asarray(self.trans_um, dtype=np.float64)


# ----------------------------------------------------------------------------------------------
# Sampling / surface construction
# ----------------------------------------------------------------------------------------------


def sample_volume_trilinear(
    volume: np.ndarray,
    positions_um: np.ndarray,
    pitch_um: float,
    base_valid: np.ndarray,
) -> Tuple[np.ndarray, TrilinearFootprint, np.ndarray]:
    """Trilinear sample of `volume` (z, y, x) at `positions_um` (..., [x, y, z]) -> (values, footprint, in_bounds)."""
    from vesuvius_lab.round10_5_registration import _surface_trilinear_ids_and_weights

    vol = np.asarray(volume, dtype=np.float64)
    nz, ny, nx = vol.shape
    pos_zyx = np.asarray(positions_um, dtype=np.float64)[..., ::-1] / float(pitch_um)
    m = np.asarray(base_valid, dtype=bool) & np.all(np.isfinite(pos_zyx), axis=-1)
    pz, py, px = pos_zyx[..., 0], pos_zyx[..., 1], pos_zyx[..., 2]
    in_b = (
        m
        & (pz >= 0.0) & (pz <= nz - 1.0 - 1e-9)
        & (py >= 0.0) & (py <= ny - 1.0 - 1e-9)
        & (px >= 0.0) & (px <= nx - 1.0 - 1e-9)
    )
    ids, wts = _surface_trilinear_ids_and_weights(pos_zyx, in_b, (nz, ny, nx))
    vals = np.zeros(in_b.shape, dtype=np.float64)
    if np.any(in_b):
        rr, cc = np.where(in_b)
        vals[rr, cc] = ndi.map_coordinates(vol, [pz[rr, cc], py[rr, cc], px[rr, cc]], order=1, mode="nearest")
    fp = TrilinearFootprint(voxel_ids=ids, weights=wts, volume_shape=(nz, ny, nx))
    return vals, fp, in_b


def _build_surface_grid(
    name: str,
    volume: np.ndarray,
    pitch_um: float,
    sample_pitch_um: float,
    grid_half_extent_um: float,
    z_um: float,
) -> SampledSurface:
    """Planar chart at height `z_um`, centred on the volume (delegates to the repo's own curved builder)."""
    import sys

    from vesuvius_lab.round10_6_registration import _build_surface_from_z_profile

    zc = float(z_um)
    return _build_surface_from_z_profile(
        sys.modules[__name__],
        name,
        volume,
        float(pitch_um),
        float(sample_pitch_um),
        float(grid_half_extent_um),
        lambda U, V: np.full_like(U, zc, dtype=np.float64),
    )


def _make_target_mask(uv_coords_um: np.ndarray, shape: str, radius_um: float, angle_rad: float = 0.0) -> np.ndarray:
    if shape != "disk":
        raise NotImplementedError(f"stand-in target shape {shape!r} is not implemented (only 'disk')")
    uv = np.asarray(uv_coords_um, dtype=np.float64)
    return np.hypot(uv[..., 0], uv[..., 1]) <= float(radius_um)


def trace_target_evaluation_voxels(
    src: Any,
    dst: Any,
    target_mask: np.ndarray,
    proposal: Any,
    *,
    search_radius_um: float = 65.0,
    search_step_um: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GUESSED semantics: source pixels = valid target; destination pixels = every bilinear corner the
    proposal-mapped target can touch over the searched shift set (`+-search_radius_um`)."""
    eval_src = np.asarray(target_mask, dtype=bool) & np.asarray(src.valid_mask, dtype=bool)
    hd, wd = dst.valid_mask.shape
    eval_dst = np.zeros((hd, wd), dtype=bool)
    if np.any(eval_src):
        step = float(dst.sample_pitch_um if search_step_um is None else search_step_um)
        n = int(math.ceil(float(search_radius_um) / step - 1e-9))
        uv = np.asarray(src.uv_coords_um, dtype=np.float64)[eval_src]
        inv_sp = 1.0 / float(dst.sample_pitch_um)
        rr, cc = dst.uv_to_rc(proposal.predict_partner_uv(uv))
        seed = np.zeros((hd, wd), dtype=bool)
        for dr in (0, 1):
            for dc in (0, 1):
                r_i = np.floor(rr).astype(np.int64) + dr
                c_i = np.floor(cc).astype(np.int64) + dc
                ok = (r_i >= 0) & (r_i < hd) & (c_i >= 0) & (c_i < wd)
                seed[r_i[ok], c_i[ok]] = True
        k_px = int(round(n * step * inv_sp))
        if TRACE_SEARCH_SHAPE == "disk":
            yy, xx = np.mgrid[-k_px : k_px + 1, -k_px : k_px + 1]
            st = (yy * yy + xx * xx) <= (float(search_radius_um) * inv_sp + 1e-9) ** 2
        else:
            st = np.ones((2 * k_px + 1, 2 * k_px + 1), dtype=bool)
        eval_dst = ndi.binary_dilation(seed, structure=st) & np.asarray(dst.valid_mask, dtype=bool)
    v_all = np.union1d(src.footprint.voxels_for_mask(eval_src), dst.footprint.voxels_for_mask(eval_dst))
    return v_all, eval_src, eval_dst


# ----------------------------------------------------------------------------------------------
# Small numeric helpers
# ----------------------------------------------------------------------------------------------


def masked_zncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray, min_valid: int = MASKED_ZNCC_DEFAULT_MIN_VALID) -> Tuple[float, int]:
    m = np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(b)
    n = int(np.count_nonzero(m))
    if n < int(min_valid):
        return float("nan"), n
    x = np.asarray(a, dtype=np.float64)[m]
    y = np.asarray(b, dtype=np.float64)[m]
    x = x - float(np.mean(x))
    y = y - float(np.mean(y))
    den = math.sqrt(float(np.sum(x * x)) * float(np.sum(y * y)))
    if den <= 1e-12:
        return float("nan"), n
    return float(np.clip(float(np.sum(x * y)) / den, -1.0, 1.0)), n


def estimate_effective_dof(a_2d: np.ndarray, b_2d: np.ndarray, mask_2d: np.ndarray) -> float:
    from vesuvius_lab.round10_8_registration import fast_estimate_effective_dof_precomputed, prepare_effective_dof_mask_cache

    return float(fast_estimate_effective_dof_precomputed(np.asarray(a_2d, dtype=np.float64), np.asarray(b_2d, dtype=np.float64), prepare_effective_dof_mask_cache(mask_2d)))


def _quad_coeffs(p3: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """Least-squares quadratic `c0 + c1 i + c2 j + c3 i^2 + c4 i j + c5 j^2` on a 3x3 patch (i = axis 0)."""
    p = np.asarray(p3, dtype=np.float64)
    c1 = float(p[2, :].sum() - p[0, :].sum()) / 6.0
    c2 = float(p[:, 2].sum() - p[:, 0].sum()) / 6.0
    c3 = float(p[0, :].sum() - 2.0 * p[1, :].sum() + p[2, :].sum()) / 6.0
    c5 = float(p[:, 0].sum() - 2.0 * p[:, 1].sum() + p[:, 2].sum()) / 6.0
    c4 = float(p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0]) / 4.0
    c0 = float(p.mean()) - (2.0 / 3.0) * (c3 + c5)
    return c0, c1, c2, c3, c4, c5


def _quad_subpixel_offset(p3: np.ndarray) -> Tuple[float, float]:
    _, c1, c2, c3, c4, c5 = _quad_coeffs(p3)
    det = 4.0 * c3 * c5 - c4 * c4
    if not (c3 < 0.0 and c5 < 0.0 and det > 1e-18):
        return float("nan"), float("nan")
    du = (-2.0 * c5 * c1 + c4 * c2) / det
    dv = (-2.0 * c3 * c2 + c4 * c1) / det
    return float(du), float(dv)


def _quad_eval_value(p3: np.ndarray, du: float, dv: float) -> float:
    c0, c1, c2, c3, c4, c5 = _quad_coeffs(p3)
    return float(c0 + c1 * du + c2 * dv + c3 * du * du + c4 * du * dv + c5 * dv * dv)


# ----------------------------------------------------------------------------------------------
# Stand-in texture families (NEW worlds; not replicas of the Co-Scientist families)
# ----------------------------------------------------------------------------------------------


def _standardise(x: np.ndarray, contrast_scale: float) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64)
    y = y - float(np.mean(y))
    sd = max(float(np.std(y)), 1e-12)
    return (y / sd) * float(contrast_scale)


def _generate_2d_texture_field(
    rng: np.random.Generator,
    family: str,
    ny: int,
    nx: int,
    pitch_um: float,
    *,
    fiber_angle_rad: float = 0.0,
    period_um: float = 56.0,
    contrast_scale: float = 1.0,
) -> np.ndarray:
    """Independent stand-in textures with the verifier's call signature (zero mean, unit variance x contrast)."""
    ny_i, nx_i, p = int(ny), int(nx), float(pitch_um)
    ca, sa = math.cos(float(fiber_angle_rad)), math.sin(float(fiber_angle_rad))
    yy, xx = np.meshgrid(np.arange(ny_i) * p, np.arange(nx_i) * p, indexing="ij")
    if family == "F3_voronoi_cellular":
        # Worley-style cellular field: F2 - F1 distance to jittered seeds, cells elongated 1.6x along the fibre.
        area = float(ny_i * nx_i) * p * p
        n_seed = max(8, int(round(area / (float(period_um) ** 2))))
        sy = rng.uniform(0.0, ny_i * p, size=n_seed)
        sx = rng.uniform(0.0, nx_i * p, size=n_seed)
        amp = rng.uniform(0.6, 1.4, size=n_seed)
        from scipy.spatial import cKDTree

        def _rot(y: np.ndarray, x: np.ndarray) -> np.ndarray:
            along = x * ca + y * sa
            across = -x * sa + y * ca
            return np.stack([along / 1.6, across], axis=-1)

        tree = cKDTree(_rot(sy, sx))
        d, idx = tree.query(_rot(yy.ravel(), xx.ravel()), k=2)
        f = (d[:, 1] - d[:, 0]) * amp[idx[:, 0]]
        tex = ndi.gaussian_filter(f.reshape(ny_i, nx_i), sigma=max(0.6, 5.0 / p), mode="reflect")
        return _standardise(tex, contrast_scale)
    if family in ("F4_bandpass_warped", "F1_aniso_fbm"):
        fy = np.fft.fftfreq(ny_i, d=p)[:, None]
        fx = np.fft.rfftfreq(nx_i, d=p)[None, :]
        f_al = fx * ca + fy * sa
        f_ac = -fx * sa + fy * ca
        fr = np.sqrt((f_al * 1.5) ** 2 + f_ac ** 2)
        if family == "F4_bandpass_warped":
            f0 = 1.0 / float(period_um)
            gain = np.exp(-0.5 * ((fr - f0) / (0.45 * f0)) ** 2)
        else:
            gain = 1.0 / np.maximum(fr, 1.0 / (ny_i * p)) ** 1.3
            gain = gain * np.exp(-0.5 * (fr * 22.0) ** 2)
        spec = np.fft.rfft2(rng.standard_normal((ny_i, nx_i))) * gain
        tex = np.fft.irfft2(spec, s=(ny_i, nx_i))
        if family == "F4_bandpass_warped":
            wy = ndi.gaussian_filter(rng.standard_normal((ny_i, nx_i)), sigma=90.0 / p, mode="reflect")
            wx = ndi.gaussian_filter(rng.standard_normal((ny_i, nx_i)), sigma=90.0 / p, mode="reflect")
            wy = wy / max(float(np.std(wy)), 1e-12) * (6.0 / p)
            wx = wx / max(float(np.std(wx)), 1e-12) * (6.0 / p)
            ii, jj = np.meshgrid(np.arange(ny_i, dtype=np.float64), np.arange(nx_i, dtype=np.float64), indexing="ij")
            tex = ndi.map_coordinates(tex, [ii + wy, jj + wx], order=3, mode="reflect")
        return _standardise(tex, contrast_scale)
    raise NotImplementedError(f"stand-in texture family {family!r} is not implemented")


def __getattr__(name: str) -> Any:  # pragma: no cover - explicit failure for any untouched verifier API
    raise AttributeError(
        f"{STANDIN_ID} does not implement verifier attribute {name!r}; the stand-in covers only the "
        "Round 10.10 flat-battery call surface (see module docstring)."
    )
