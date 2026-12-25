"""Scenes for Note 011: curved charts laid out at their EXACT pitch, sampled unequally, with structure that drifts with depth.

`0.00 CU`, dev roots only.  Random fields come from the frozen `gaal11_lattice_lib.unit_fields` (24 planes, voxel noise
`0.40`, white and correlated); this module draws nothing itself.  What it adds to the frozen lattice recipe:

  EXACT-PITCH CHARTS (Note 010, Decision 17.2).  A chart's samples lie at `(arange(n) - (n - 1) / 2) * sample_pitch`, so
  that a label in um and a displacement in chart coordinates are the same number, and `uv_to_rc` is exact.  The
  committed builders use `linspace`, whose spacing is not the sample pitch; `build_surface_exact_pitch` is the committed
  `_build_surface_from_z_profile` with that one line changed (the self-test compares the two field by field).

  UNEQUAL SAMPLING.  The chart of sheet B may be sampled at `factor` times the voxel pitch (the committed design uses
  `1.08` in its cells 2 and 3).  Sheet B keeps its own chart when the pair is evaluated in the other direction.

  DEPTH-DEPENDENT STRUCTURE.  The noiseless volume is
        plane(iz) = (1 - az) * lo(iz) + az * hi(iz),
        lo(iz) = mix_c * C(iz) + mix_s * L(iz),      hi(iz) = mix_c * C(iz) + mix_s * H(iz),
  with `az` the frozen logistic transition across the (possibly folded) interface.  `C` is a texture both sheets share,
  `L` and `H` the textures of the lower and upper sheet.  Plane `iz` of `C` is moved sideways by
  `(iz - 11.5) * c_slope` um along the unit's direction (an oblique shared structure, as in Runs C and E), and all
  three textures by `(iz - 11.5) * tilt_slope` um along `tilt_dir` (a match seen along a tilted normal, as in Probe T).
  With both slopes zero and the frozen mixtures this is the frozen volume, bit for bit (self-test).

  THE OTHER DIRECTION is the same volume turned upside down (`vol[::-1]`), with each sheet keeping its chart.

Geometries are the committed `_compute_overlap_dz_profile` shapes.  Note 010 names a geometry "pinch_touch_fold"; the
repository has no such name, and I read it as `asymmetric_pinch_fold` with the 14 um fold (the committed design's
severe-pinch cells): separation 2.40 voxels in the bulk, 0.28 voxel at the pinch.
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "round10_11_note009", HERE.parent / "round10_11_dev"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gaal11_lattice_lib as LL  # noqa: E402  (frozen: fields, constants)

NZ, HALF_UM, TRANS_W_VX, N_GEN = LL.NZ, LL.HALF_UM, LL.TRANS_W_VX, LL.N_GEN
MID_PLANE = 0.5 * (NZ - 1)
RADIUS_UM = 95.0
SIDES = {8.640: {"ON_LATTICE": 176, "HALF_VOXEL": 177}, 9.362: {"ON_LATTICE": 164, "HALF_VOXEL": 163}}  # the frozen library's two volume sides
PHASES = ("ON_LATTICE", "HALF_VOXEL")
GEOMETRIES = {  # name -> (committed separation profile, fold amplitude in um)
    "separated_dz2p50": ("separated_dz2p50", 0.0),
    "pinch_fold14": ("asymmetric_pinch_fold", 14.0),
    "tilted_partial_overlap": ("tilted_partial_overlap", 0.0),
}


def exact_pitch_coords(half_um: float, sample_pitch_um: float) -> np.ndarray:
    """Chart coordinates at exactly `sample_pitch_um`, centred on zero, with the committed builder's number of samples."""
    n_side = int(round(2.0 * float(half_um) / float(sample_pitch_um))) + 1
    return (np.arange(n_side, dtype=np.float64) - 0.5 * (n_side - 1)) * float(sample_pitch_um)


def build_surface_exact_pitch(cv: Any, name: str, volume: np.ndarray, pitch_um: float, sample_pitch_um: float, half_um: float, z_profile_fn: Any,
                              coords_1d: Optional[np.ndarray] = None) -> Any:
    """The committed `_build_surface_from_z_profile`, line for line, except for where the chart's samples lie.

    `coords_1d` is for the self-test only (the committed `linspace` layout, to compare the rest of the function).
    """
    Nz, Ny, Nx = volume.shape
    vol_cx = 0.5 * (Nx - 1) * float(pitch_um)
    vol_cy = 0.5 * (Ny - 1) * float(pitch_um)
    if coords_1d is None:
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
    intensities, fp, in_bounds = cv.sample_volume_trilinear(volume, positions, float(pitch_um), base_valid)
    return cv.SampledSurface(
        name=name, pitch_um=float(pitch_um), sample_pitch_um=float(sample_pitch_um), origin_uv_um=(float(coords_1d[0]), float(coords_1d[0])),
        positions_um=positions, tangents_u=tu, tangents_v=tv, normals=normals, valid_mask=in_bounds, footprint=fp, intensities=intensities, uv_coords_um=uv_coords,
    )


def shifted_copy(tex: np.ndarray, shift_um: float, dv_rc: np.ndarray, pitch: float) -> np.ndarray:
    """The frozen library's shifted copy of a texture, at any magnitude (the same deterministic transform; nothing is drawn)."""
    return ndi.shift(tex, (float(shift_um) / float(pitch)) * np.asarray(dv_rc, dtype=np.float64), order=3, mode="reflect")


def _plane(tex: np.ndarray, move_um_rc: np.ndarray, pitch: float) -> np.ndarray:
    if float(np.hypot(*move_um_rc)) == 0.0:
        return tex  # no interpolation at all where nothing moves: the frozen volume is then reproduced bit for bit
    return ndi.shift(tex, np.asarray(move_um_rc, dtype=np.float64) / float(pitch), order=3, mode="reflect")


def build_volume(f: Mapping[str, Any], phase: str, fold_um: float, noise: str, *, lower: np.ndarray, upper: np.ndarray, common: Optional[np.ndarray] = None,
                 mix_c: float = 0.0, mix_s: float = 1.0, c_slope: float = 0.0, tilt_slope: float = 0.0, tilt_rc: Optional[np.ndarray] = None) -> np.ndarray:
    """The volume in the A_to_B orientation: sheet A (texture `lower`) below the interface, sheet B (`upper`) above.

    `lower`, `upper`, `common` are fields of the unit (`N_GEN` square).  Slopes are in um per voxel of depth; `c_slope`
    moves the shared texture along the unit's direction, `tilt_slope` moves all textures along `tilt_rc` (row, col).
    """
    pitch = float(f["pitch"])
    n_vol = SIDES[pitch][phase]
    o = (N_GEN - n_vol) // 2
    dv_rc = np.array([f["dv_uv"][1], f["dv_uv"][0]], dtype=np.float64)  # (row, col), as in `unit_fields`
    t_rc = np.zeros(2) if tilt_rc is None else np.asarray(tilt_rc, dtype=np.float64)
    assert (common is None) == (float(mix_c) == 0.0), "a shared texture and its weight go together"
    z_mid_um = MID_PLANE * pitch
    vz = np.arange(NZ) * pitch
    vxc = (np.arange(n_vol) * pitch) - 0.5 * (n_vol - 1) * pitch
    VX, VY = np.meshgrid(vxc, vxc)
    z_mid_2d = z_mid_um + float(fold_um) * np.exp(-0.5 * (VX / 90.0) ** 2) * np.cos(VY / 220.0)
    sig = np.empty((NZ, n_vol, n_vol), dtype=np.float64)
    for iz in range(NZ):
        zc = float(iz) - MID_PLANE
        tilt = zc * float(tilt_slope) * t_rc
        lo = _plane(lower, tilt, pitch)[o:o + n_vol, o:o + n_vol]
        hi = _plane(upper, tilt, pitch)[o:o + n_vol, o:o + n_vol]
        if common is not None:
            c = _plane(common, tilt + zc * float(c_slope) * dv_rc, pitch)[o:o + n_vol, o:o + n_vol]
            lo, hi = float(mix_c) * c + float(mix_s) * lo, float(mix_c) * c + float(mix_s) * hi
        else:
            assert float(mix_s) == 1.0
        az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (TRANS_W_VX * pitch), -40.0, 40.0)))
        sig[iz] = (1.0 - az) * lo + az * hi
    return sig + f["noise"][noise][:, o:o + n_vol, o:o + n_vol]


def build_pair(cv: Any, vol_ab: np.ndarray, pitch: float, geometry: str, direction: str, *, factor_b: float = 1.0, radius_um: float = RADIUS_UM) -> dict[str, Any]:
    """Surfaces, target and sampler for one direction.  `vol_ab` is the volume in the A_to_B orientation."""
    from vesuvius_lab.round10_6_registration import _compute_overlap_dz_profile
    from vesuvius_lab.round10_8_registration import make_unified_dense_ray_sampler, reobserve_surfaces_with_unified_ray_d0

    geom, fold = GEOMETRIES[geometry]
    rev = direction == "B_to_A"
    assert direction in ("A_to_B", "B_to_A")
    vol = np.ascontiguousarray(vol_ab[::-1]) if rev else vol_ab
    fz = -fold if rev else fold  # turning the volume upside down mirrors the fold
    z_mid_um = MID_PLANE * float(pitch)

    def _ridge(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        return fz * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0)

    def _z_lo(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        return z_mid_um + _ridge(U, V) - 0.5 * _compute_overlap_dz_profile(U, V, geom, radius_um) * pitch

    def _z_hi(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        return z_mid_um + _ridge(U, V) + 0.5 * _compute_overlap_dz_profile(U, V, geom, radius_um) * pitch

    sp_src, sp_dst = (pitch * factor_b, pitch) if rev else (pitch, pitch * factor_b)  # sheet B keeps its own chart in both directions
    sa = build_surface_exact_pitch(cv, "A", vol, pitch, sp_src, HALF_UM, _z_lo)
    sb = build_surface_exact_pitch(cv, "B", vol, pitch, sp_dst, HALF_UM, _z_hi)
    tgt = cv._make_target_mask(sa.uv_coords_um, "disk", radius_um)
    vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
    sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
    dz_t = _compute_overlap_dz_profile(sa.uv_coords_um[..., 0], sa.uv_coords_um[..., 1], geom, radius_um)[tgt]
    return {"sa": sa, "sb": sb, "tgt": tgt, "vs": vs, "sa0": sa0, "sb0": sb0, "rev": rev, "vol": vol,
            "n_target_px": int(tgt.sum()), "chart_n_src": int(sa.uv_coords_um.shape[0]), "chart_n_dst": int(sb.uv_coords_um.shape[0]),
            "sample_pitch_src_um": float(sp_src), "sample_pitch_dst_um": float(sp_dst),
            "target_px_with_separation_below_1vx_frac": round(float(np.mean(dz_t < 1.0)), 4)}


def volume_digest(vol: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(vol).tobytes()).hexdigest()[:16]


def chart_checks(pair: Mapping[str, Any]) -> dict[str, Any]:
    """Exact-pitch property of both charts: `uv_to_rc` of every sample is its own index, and the spacing is the sample pitch."""
    out: dict[str, Any] = {}
    for key in ("sa", "sb"):
        s = pair[key]
        uv = np.asarray(s.uv_coords_um, dtype=np.float64)
        n = uv.shape[0]
        rr, cc = s.uv_to_rc(uv.reshape(-1, 2))
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        out[key] = {"n_side": int(n), "sample_pitch_um": float(s.sample_pitch_um),
                    "max_abs_uv_to_rc_minus_index": float(max(np.max(np.abs(np.asarray(rr) - ii.ravel())), np.max(np.abs(np.asarray(cc) - jj.ravel())))),
                    "max_abs_spacing_minus_sample_pitch_um": float(np.max(np.abs(np.diff(uv[0, :, 0]) - float(s.sample_pitch_um)))),
                    "centre_of_chart_um": float(0.5 * (uv[0, 0, 0] + uv[0, -1, 0]))}
    return out


def station_tilt_um_per_vx(pair: Mapping[str, Any]) -> dict[str, float]:
    """Largest sideways component of the two charts' unit normals inside the target, in um per voxel of depth."""
    p = float(pair["sa"].pitch_um)
    m = pair["tgt"]
    lat_a = np.hypot(pair["sa"].normals[..., 0], pair["sa"].normals[..., 1])[m]
    return {"src_max": round(float(lat_a.max()) * p, 3), "src_median": round(float(np.median(lat_a)) * p, 3)}


def span_voxels_from_row(nu_outer_means_vx: Any, w_hat: Any) -> Optional[float]:
    """The span over which the frozen stencil extrapolates (voxels), from a row's recorded station depths and width."""
    import gaal12_arm as A

    if nu_outer_means_vx in (None, "") or w_hat in (None, ""):
        return None
    return A.plain_logistic_span([float(x) for x in str(nu_outer_means_vx).split("|")], float(w_hat))


def unit_direction_rc(f: Mapping[str, Any]) -> np.ndarray:
    return np.array([f["dv_uv"][1], f["dv_uv"][0]], dtype=np.float64)


def perpendicular_rc(d_rc: np.ndarray) -> np.ndarray:
    return np.array([-d_rc[1], d_rc[0]], dtype=np.float64)


def degrees_of_slope(slope_um_per_vx: float, pitch: float) -> float:
    return round(math.degrees(math.atan(float(slope_um_per_vx) / float(pitch))), 2)
