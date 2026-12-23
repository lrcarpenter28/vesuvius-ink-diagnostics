"""Scenes for the Round 10.11 lattice-position cross (`0.00 CU`, dev root only).

Curved-builder parameters throughout (24 planes, transition width `0.25` vx, voxel noise `0.40`, chart
half-extent `680 um`, `r = 95 um` disk target) and the repository's own pinch / fold geometry
(`_compute_overlap_dz_profile`, `_build_surface_from_z_profile`), as in first-round probe 08.  What is new:

  * NOISE MODEL is a factor: white voxel noise, and noise with a genuine voxel-to-voxel correlation of
    about `0.5` (Gaussian-filtered, `sigma = 0.6` vx, same marginal standard deviation).  A repaired
    estimator has to stop mistaking interpolation for correlation WITHOUT becoming blind to real
    correlation;
  * a NO-CORRESPONDENCE material (static common field + unrelated sheets) sits beside the true-shift
    material, because a repair that lets decisions through at half-voxel positions must be shown not to
    let false ones through.

One texture and one noise realisation per (world, family), cropped centrally, so that the lattice positions
of a unit see the same world.  Not a replica of the committed curved scenes (pure in-plane shift, proposal
supplied directly).

THREE LATTICE POSITIONS
The committed builder lays a chart of `round(2 * 680 / pitch) + 1` samples across `1360 um`, so the chart
spacing is `1360 / 157 = 8.662 um` at the `8.640 um` pitch (`1360 / 145 = 9.379 um` at `9.362 um`): the
lattice phase DRIFTS by about `0.0026` voxel per sample, and no committed curved chart sits exactly on the
voxel lattice.

  `ON_LATTICE`     the committed chart with a volume side that puts the target disk NEAR voxel centres
                   (first-round label, kept; median distance about `0.015` voxel inside the disk)
  `HALF_VOXEL`     the committed chart with the other parity: samples half-way between voxels
  `EXACT_LATTICE`  half-extent `80 x pitch` and an odd volume side, so that chart spacing equals the pitch
                   and every chart sample is a voxel centre.  Used only to check that the minimal repair
                   changes nothing there.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi

import gaal11_common as C

G = C.G

NZ, NOISE_STD, HALF_UM, TRANS_W_VX = 24, 0.40, 680.0, 0.25
PITCHES = (8.640, 9.362)
SIDES = {8.640: {"ON_LATTICE": 176, "HALF_VOXEL": 177, "EXACT_LATTICE": 177}, 9.362: {"ON_LATTICE": 164, "HALF_VOXEL": 163, "EXACT_LATTICE": 163}}
EXACT_HALF_EXTENT_PITCHES = 80.0
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped")
GEOMETRIES = (("separated_dz2p50", 0.0), ("asymmetric_pinch_fold", 0.0), ("asymmetric_pinch_fold", 14.0))
NOISE_MODELS = ("white", "correlated_sigma0p6vx")
CORR_NOISE_SIGMA_VX = 0.6
# further models for the estimator-only sweep (no pipeline runs): two more strengths of the same shape and two
# ANISOTROPIC fields that violate the isotropy assumption of the committed formula in opposite directions
EXTRA_NOISE_MODELS = ("gauss_sigma0p45vx", "gauss_sigma0p8vx", "box2_lateral_only", "box2_normal_only")
TRUE_SHIFT_UM = 18.0
SHIFT_RESIDUALS_UM = (0.0, 15.0, 34.0)
COMMON_OFFSETS_UM = (0.0, 34.0)
N_GEN = 180
TOL = 25.0


def half_extent_um(phase: str, pitch: float) -> float:
    return EXACT_HALF_EXTENT_PITCHES * float(pitch) if phase == "EXACT_LATTICE" else HALF_UM


def chart_lattice_distance(pitch: float, n_vol: int, half_um: float = HALF_UM, radius_um: float = 95.0) -> float:
    """Median distance (voxels; 0 = on a voxel centre, 0.5 = half-way) of chart samples inside the target disk."""
    n_side = int(round(2.0 * half_um / pitch)) + 1
    u = np.linspace(-half_um, half_um, n_side)
    x_vx = 0.5 * (n_vol - 1) + u[np.abs(u) <= radius_um] / pitch
    return float(np.median(np.abs(x_vx - np.round(x_vx))))


def _extra_noise(kind: str, rng: np.random.Generator) -> np.ndarray:
    raw = rng.standard_normal((NZ, N_GEN, N_GEN))
    if kind == "gauss_sigma0p45vx":
        sm = ndi.gaussian_filter(raw, sigma=0.45, mode="wrap")
    elif kind == "gauss_sigma0p8vx":
        sm = ndi.gaussian_filter(raw, sigma=0.8, mode="wrap")
    elif kind == "box2_lateral_only":  # mean of 2 x 2 voxels in the plane, white along the normal
        sm = 0.25 * (raw + np.roll(raw, 1, axis=1) + np.roll(raw, 1, axis=2) + np.roll(np.roll(raw, 1, axis=1), 1, axis=2))
    elif kind == "box2_normal_only":  # mean of 2 voxels along the normal, white in the plane
        sm = 0.5 * (raw + np.roll(raw, 1, axis=0))
    else:
        raise ValueError(kind)
    return sm * (NOISE_STD / max(float(np.std(sm)), 1e-12))


def measured_lag1(e: np.ndarray) -> dict[str, float]:
    """Lag-1 voxel correlations of a noise volume, along the normal and (mean of both axes) in the plane."""
    def _c(a: np.ndarray, b: np.ndarray) -> float:
        a = a - a.mean()
        b = b - b.mean()
        return float(np.sum(a * b) / math.sqrt(float(np.sum(a * a) * np.sum(b * b))))

    return {"normal": round(_c(e[:-1], e[1:]), 4), "lateral": round(0.5 * (_c(e[:, :-1], e[:, 1:]) + _c(e[:, :, :-1], e[:, :, 1:])), 4)}


def unit_fields(cv: Any, ns: int, world: int, family: str, *, extra_noise: bool = False) -> dict[str, Any]:
    """All random fields of one (world, family): textures, direction, noise realisations.

    The extra noise models are drawn from the `misc` role in the fixed order of `EXTRA_NOISE_MODELS`, after
    everything else, so asking for them never changes the fields of the pipeline cross.
    """
    from vesuvius_lab.round10_7_registration import _generate_correlated_3d_noise

    pitch = PITCHES[world % 2]
    rng = C.spawn_dev_rngs(ns, source_id=world, cell_id=FAMILIES.index(family))

    def _tex() -> np.ndarray:
        return cv._generate_2d_texture_field(rng["texture"], family, N_GEN, N_GEN, pitch, fiber_angle_rad=float(rng["texture"].uniform(0, math.pi)), contrast_scale=0.90)

    a = _tex()
    ang = float(rng["geometry"].uniform(0, 2.0 * math.pi))
    dv = np.array([math.sin(ang), math.cos(ang)])
    c_tex, u_tex = _tex(), _tex()
    noise = {
        "white": rng["noise_1"].normal(0.0, NOISE_STD, size=(NZ, N_GEN, N_GEN)),
        "correlated_sigma0p6vx": _generate_correlated_3d_noise((NZ, N_GEN, N_GEN), sigma_vx=CORR_NOISE_SIGMA_VX, std=NOISE_STD, rng=rng["noise_2"]),
    }
    if extra_noise:
        for kind in EXTRA_NOISE_MODELS:
            noise[kind] = _extra_noise(kind, rng["misc"])
    return {
        "world": int(world), "family": family, "pitch": float(pitch), "entropy_tuple": rng["entropy_tuple"], "surrogate_seed": int(rng["surrogate_seed_int"]),
        "a": a, "b_shift": ndi.shift(a, (TRUE_SHIFT_UM / pitch) * dv, order=3, mode="reflect"), "c": c_tex, "u": u_tex,
        "dv_uv": np.array([dv[1], dv[0]]),
        "noise": noise,
        "noise_lag1": {k: measured_lag1(v) for k, v in noise.items()},
    }


def build_scene(cv: Any, f: dict[str, Any], phase: str, geom: str, fold: float, noise: str, material: str, direction: str) -> dict[str, Any]:
    """Volume, the two surfaces, target and sampler for one cell of the cross."""
    from vesuvius_lab.round10_6_registration import _build_surface_from_z_profile, _compute_overlap_dz_profile
    from vesuvius_lab.round10_8_registration import make_unified_dense_ray_sampler, reobserve_surfaces_with_unified_ray_d0

    pitch = f["pitch"]
    n_vol = SIDES[pitch][phase]
    o = (N_GEN - n_vol) // 2
    crop = lambda t: t[o:o + n_vol, o:o + n_vol]  # noqa: E731
    rev = direction == "B_to_A"
    if material == "known_shift18":
        lo, hi = crop(f["a"]), crop(f["b_shift"])
    elif material == "common80_amp_unrelated":
        lo, hi = 0.8 * crop(f["c"]) + 0.2 * crop(f["a"]), 0.8 * crop(f["c"]) + 0.2 * crop(f["u"])
    else:
        raise ValueError(material)
    if rev:
        lo, hi = hi, lo
    e = f["noise"][noise][:, o:o + n_vol, o:o + n_vol]
    fz = -fold if rev else fold  # a z-flip mirrors the fold
    z_mid_um = 0.5 * (NZ - 1) * pitch
    vz = np.arange(NZ) * pitch
    vxc = (np.arange(n_vol) * pitch) - 0.5 * (n_vol - 1) * pitch
    VX, VY = np.meshgrid(vxc, vxc)

    def _ridge(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        return fz * np.exp(-0.5 * (U / 90.0) ** 2) * np.cos(V / 220.0)

    z_mid_2d = z_mid_um + _ridge(VX, VY)
    sig = np.empty((NZ, n_vol, n_vol), dtype=np.float64)
    for iz in range(NZ):
        az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (TRANS_W_VX * pitch), -40.0, 40.0)))
        sig[iz] = (1.0 - az) * lo + az * hi
    vol = sig + (e[::-1] if rev else e)

    def _z_lo(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        return z_mid_um + _ridge(U, V) - 0.5 * _compute_overlap_dz_profile(U, V, geom, 95.0) * pitch

    def _z_hi(U: np.ndarray, V: np.ndarray) -> np.ndarray:
        return z_mid_um + _ridge(U, V) + 0.5 * _compute_overlap_dz_profile(U, V, geom, 95.0) * pitch

    half = half_extent_um(phase, pitch)
    sa = _build_surface_from_z_profile(cv, "A", vol, pitch, pitch, half, _z_lo, None)
    sb = _build_surface_from_z_profile(cv, "B", vol, pitch, pitch, half, _z_hi, None)
    tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
    vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
    sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
    dz_t = _compute_overlap_dz_profile(sa.uv_coords_um[..., 0], sa.uv_coords_um[..., 1], geom, 95.0)[tgt]
    return {"n_vol": n_vol, "sa": sa, "sb": sb, "tgt": tgt, "vs": vs, "sa0": sa0, "sb0": sb0, "rev": rev,
            "chart_lattice_distance_vx": round(chart_lattice_distance(pitch, n_vol, half), 5),
            "target_px_with_separation_below_1vx_frac": round(float(np.mean(dz_t < 1.0)), 4)}
