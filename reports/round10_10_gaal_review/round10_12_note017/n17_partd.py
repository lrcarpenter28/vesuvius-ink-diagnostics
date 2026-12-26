"""Note 017, step 3: Round 10.12 Part D, the distribution study (Note 016 Decisions 42 and 45, section 3 item 3).

Statistics only.  For many independent (texture, noise) draws of each kind of scene it records, inside the outward envelope of
3.75 voxels a side: the 25 cross-sheet lags between stations and the correlations at their peaks, the lags within a side, the
lags of fields differenced within a side, the lags in halves of the target disc, a stack of the 25 correlation grids, and the
lag statistics of the committed arm.  No verdict of any arm is read: the arm is called with two surrogates, the smallest number
its base evaluator accepts here, and with the policy that forms the lag statistics whenever the anchor stage is reached; what
its layers "decide" with two surrogates means nothing and is not used.

Worlds: root 1069600, namespace 10696123, drawn for the first time by `run`.  Nothing is drawn before the freeze file exists.
The self-test and the preview rebuild SEEN worlds only: slots of 1069700|10697005 (committed rows), also rearranged, and the
one world of Weaver's unit test of the helper (1069600|10696199).  0.00 CU, local CPU.

Parts
  selftest  my composition of a scene against the builder's own volumes and observations (digests), the arm's lag statistics at
            two surrogates against the committed rows, my peak finder against the arm's, my station lags against the arm's
            pair line, planted scenes without noise, the helper's seen test world, the stream codes
  preview   the statistics on seen slots and on rearrangements of their seen textures and noise; read before the predictions
  rehearsal all 86 scenes through the code of a unit, on seen textures and noise; run before the freeze
  freeze    writes the design, the scene list, the statistics, my predictions and what I do afterwards (n17_partd_freeze.py)
  run       the 192 units (32 parents x 3 families x 2 pitches), resumable, one JSON file per finished unit
  tables    gathers the unit files of one half of the parents into row tables

Run (from this folder, single-threaded BLAS, -B -W error::RuntimeWarning):
  python -B -W error::RuntimeWarning n17_partd.py selftest
  python -B -W error::RuntimeWarning n17_partd.py preview
  python -B -W error::RuntimeWarning n17_partd.py freeze
  python -B -W error::RuntimeWarning n17_partd.py run --workers 7
  python -B -W error::RuntimeWarning n17_partd.py tables --half H1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
REPO = REVIEW.parents[1]
N13 = REVIEW / "round10_11_note013"
for p in (str(REPO / "src"), str(REVIEW), str(N13), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

STEM = "n17_partd"
ROOT, NS = 1069600, 10696123  # the audit root and the namespace Note 016 gives to Part D
SEEN_ROOT, SEEN_NS = 1069700, 10697005  # self-test and preview only: worlds whose rows are committed
WEAVER_TEST_NS = 10696199  # self-test only: the world of Weaver's unit test of the helper
RESERVED = (1070000, 1080000)
NOT_YET = ((1069700, 10697006), (1069600, 10696124))  # namespaces this script never draws
GEOMETRY, SPB = "separated_dz2p50", 1.08
OFFSETS = (0.0, 0.75, 1.75, 2.75, 3.75)  # outward offsets of the stations from the two surfaces, voxels
LINE_DELTAS = (1.0, 1.75, 2.5, 3.25)  # the four symmetric pairs of the arm's own pair line (self-test only)
HALF_PAIRS = ((0, 0), (2, 2), (4, 4))
DIAG = (0, 6, 12, 18, 24)
FAMILIES = ("F3_voronoi_cellular", "F4_bandpass_warped", "F6_low_snr_faint")
PITCHES = (8.64, 9.362)
SHARES = (0.35, 0.50, 0.65, 0.80)
SLOPES = (0.5, 1.0, 2.0, 3.0)
TRUE_SHIFT = 18.0
STACK_SLOPE_MAX, STACK_SLOPE_FINE, STACK_SLOPE_COARSE = 4.5, 0.25, 1.5  # um per voxel of separation
ARM_D = {"n_null": 2, "noise_mode": "NX", "stencil_policy": "anchor_stage", "x13c_limit": 0.25, "gate_voxels": 1.00, "include_baseline_exp1010": False, "include_pair_line_shadow": True}
BACKEND, MUST_RESOLVE_TO, TEXTURE_BACKEND = "auto", "rust", "python"
FREEZE = HERE / f"{STEM}_freeze.json"
SELECTED = HERE / f"{STEM}_selected.json"  # the cut-points chosen on the first half; must exist before the second half is gathered
UNITS_DIR = HERE / "_partd_units"
ARM_KEEP = ("exp1010_psdfb_reason", "evaluator_exception", "anchor_stage", "anchor_outcome", "anchor_consistent", "anchor_direct_corr", "anchor_odd_corr", "anchor_unexpl_frac", "anchor_z_obs_odd",
            "d_gate_vx", "gate_below_one_voxel", "cvq_pass", "cvq_odd_corr", "cvq_unexpl_frac", "cvq_median_total_shift_um", "n_outer_stations", "w_hat", "w_lo", "w_hi", "nu_outer_means_vx", "rho_hat", "n_eff",
            "bg_var_committed_over_calibrated", "corr_at_proposal", "corr_peak", "winning_channel", "error_estimate_um", "error_ci_low_um", "error_ci_high_um",
            "d_inv_med_u_um", "d_inv_med_v_um", "d_inv_med_norm_um", "stencil_stats_computed", "lagc_stats_computed",
            "lagc_u_um", "lagc_v_um", "lagc_norm_um", "lagc_corr", "lagc_on_search_boundary", "lagc_second_corr", "lagc_pixels",
            "drop1_reason", "drop1_n_outer", "drop1_w_hat", "drop1_inv_med_u_um", "drop1_inv_med_v_um", "drop1_along_rel", "drop1_span_pred", "drop1_span_ratio",
            "drop1_lagc_u_um", "drop1_lagc_v_um", "drop1_lagc_corr", "drop1_lagc_on_search_boundary", "drop1_lagc_along_rel", "drop1_lagc_ratio", "drop1_lagc_why_unavailable",
            "drop2_reason", "drop2_n_outer", "drop2_w_hat", "drop2_inv_med_u_um", "drop2_inv_med_v_um", "drop2_along_rel", "drop2_span_pred", "drop2_span_ratio",
            "drop2_lagc_u_um", "drop2_lagc_v_um", "drop2_lagc_corr", "drop2_lagc_on_search_boundary", "drop2_lagc_along_rel", "drop2_lagc_ratio", "drop2_lagc_why_unavailable",
            "pl_n_pairs_used", "pl_d_u_um", "pl_d_v_um", "pl_d_norm_um", "pl_d_norm_vx", "pl_g_u_um_per_vx", "pl_g_v_um_per_vx", "pl_g_norm_um_per_vx", "pl_largest_residual_um", "pl_trend_share", "pl_why_undefined",
            "psd_fallback_used_n", "psd_committed_raised_n", "psd_input_singular_routed_n", "psd_backstop_exception_routed_n", "fold_fit_exceptions_n")


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, default=_default) + "\n", encoding="utf-8", newline="\n")


def vec(a: Any, n: int = 3) -> str:
    return "|".join("nan" if not np.isfinite(x) else repr(round(float(x), n)) for x in np.asarray(a, dtype=np.float64).ravel())


def rnd(x: Any, n: int = 4) -> Optional[float]:
    return None if (x is None or not np.isfinite(x)) else round(float(x), n)


def refuse(root: int, ns: int) -> None:
    if int(root) in RESERVED or int(ns) in RESERVED or (int(root), int(ns)) in NOT_YET:
        raise RuntimeError(f"this script never draws under {root}|{ns}")


# ---------------------------------------------------------------------------------------------------------------------
# the scenes
# ---------------------------------------------------------------------------------------------------------------------
def scene_list() -> list[dict[str, Any]]:
    """86 scenes.  `m` numbers the ones composed here, `h` the ones the helper of `src/` builds; each has a stream of its own."""
    out: list[dict[str, Any]] = []
    m = 0

    def composed(kind: str, share: float, slope: float, odir: Optional[str], shift: float) -> None:
        nonlocal m
        out.append({"kind": kind, "builder": "composed", "m": m, "share": share, "slope": slope, "odir": odir, "shift_um": shift})
        m += 1

    composed("K0_unrelated", 0.0, 0.0, None, 0.0)
    composed("K6_static_common_alone", 0.35, 0.0, None, 0.0)
    composed("K6_static_common_alone", 0.80, 0.0, None, 0.0)
    for sh in SHARES:
        for od in ("along", "across"):
            for sl in SLOPES:
                composed("K1_oblique_alone", sh, sl, od, 0.0)
    for od, sg in (("along", 1.0), ("across", 1.0), ("along_opposing", -1.0)):
        for sl in SLOPES:
            composed("K5_tilted_shift", 0.0, sg * sl, od, TRUE_SHIFT)
    h = 0

    def helper(kind: str, share: float, slope: float, odir: str, shift: float) -> None:
        nonlocal h
        out.append({"kind": kind, "builder": "helper", "h": h, "share": share, "slope": slope, "odir": odir, "shift_um": shift})
        h += 1

    helper("K2_shift_alone", 0.0, 0.0, "along", 15.0)
    helper("K2_shift_alone", 0.0, 0.0, "along", 18.0)
    helper("K3_shift_beside_static_common", 0.35, 0.0, "along", TRUE_SHIFT)
    for sh in SHARES:
        for od in ("along", "across"):
            for sl in SLOPES:
                helper("K4_shift_on_oblique", sh, sl, od, TRUE_SHIFT)
    for sl in SLOPES:
        helper("K4_shift_on_oblique", 0.50, -sl, "along_opposing", TRUE_SHIFT)
    for i, s in enumerate(out):
        s["scene"] = i
    assert len(out) == 86 and m == 47 and h == 39
    return out


def composed_code(fam_idx: int, m: int, pitch_idx: int) -> int:
    return 20000 + 1000 * int(fam_idx) + 2 * int(m) + int(pitch_idx)


def helper_offset(h: int) -> int:
    return 200 + 2 * int(h)


def parents_of_the_study() -> list[tuple[int, str]]:
    """32 parents: every (lattice position, noise model, faint corner) four times.  The three signs are not used by these planar scenes; they only name the replicate, and the fold sign names the half."""
    from vesuvius_lab import round10_11_v2_builder as v2b

    keep = [(int(r["parent_idx"]), "H1" if int(r["fold_sign"]) > 0 else "H2") for r in v2b.build_validation_schedule_v2_schedule_b()
            if int(r["fold_sign"]) * int(r["local_rotation_sign"]) * int(r["local_shear_sign"]) == 1]
    assert len(keep) == 32 and sum(1 for _, hh in keep if hh == "H1") == 16
    return keep


# ---------------------------------------------------------------------------------------------------------------------
# composing a scene from the builder's parts (the builder has no entry point for these)
# ---------------------------------------------------------------------------------------------------------------------
def jump_direction(root: int, ns: int, parent: int, fam_idx: int) -> dict[str, np.ndarray]:
    """The jump direction of a parent block, read from its stream as the builder and the helper read it."""
    from vesuvius_lab import round10_11_v2_builder as v2b

    refuse(root, ns)
    src_rngs = v2b.spawn_v2_world_rngs(root, ns, int(parent), 9000 + int(fam_idx))
    _ = src_rngs["geometry"].uniform(-18.0, 18.0, size=2)
    _ = float(src_rngs["geometry"].uniform(-math.radians(3.0), math.radians(3.0)))
    _ = float(src_rngs["geometry"].uniform(2.0, 5.0))
    jump_ang = float(src_rngs["geometry"].uniform(0.0, 2.0 * math.pi))
    dv_uv = np.array([math.cos(jump_ang), math.sin(jump_ang)], dtype=np.float64)
    dv_rc = np.array([dv_uv[1], dv_uv[0]], dtype=np.float64)
    perp_rc = np.array([-dv_rc[1], dv_rc[0]], dtype=np.float64)
    perp_uv = np.array([perp_rc[1], perp_rc[0]], dtype=np.float64)
    return {"dv_uv": dv_uv, "dv_rc": dv_rc, "perp_rc": perp_rc, "perp_uv": perp_uv}


def compose(prow: dict[str, Any], family: str, pitch: float, stream_code: int, *, root: int, ns: int, lower_upper: str, share: float, c_slope: float, c_dir: str,
            tilt_slope: float, tilt_dir: str, noise: bool = True, share_static: Optional[float] = None) -> dict[str, Any]:
    """One volume and its two directed surface pairs, written as `_build_depth_vol` of the builder writes cells 14 to 19.

    lower_upper: "unrelated" (lower tex_a, upper tex_u) or "shift18" (lower tex_a, upper tex_a moved by 18 um along the jump direction).
    The draws are made in the order of `materialize_v2_cell_observations`, so that with the builder's own stream code the volume is the builder's.
    The sheets' own textures get the weight sqrt(1 - share), as in the helper of `src/`; cell 14 of the builder writes its pairs out (0.80 with 0.20),
    which differs from 1 - 0.80 in the last bit, so the self-test passes `share_static` to rebuild that cell exactly.
    """
    from scipy import ndimage as ndi
    from vesuvius_lab import round10_5_registration as r10_5
    from vesuvius_lab import round10_11_v2_builder as v2b

    refuse(root, ns)
    pitch = float(pitch)
    fam_idx = v2b.FAMILY_INDEX_V2[family]
    p_idx = int(prow["parent_idx"])
    lattice_pos, noise_model, faint_corner = str(prow["lattice_position"]), str(prow["noise_model"]), str(prow["faint_corner"])
    n_vol = int(v2b.VOLUME_SIDE_V2[pitch][lattice_pos])
    jd = jump_direction(root, ns, p_idx, fam_idx)
    dv_uv, dv_rc, perp_rc, perp_uv = jd["dv_uv"], jd["dv_rc"], jd["perp_rc"], jd["perp_uv"]
    sc_rngs = v2b.spawn_v2_world_rngs(root, ns, p_idx, int(stream_code))
    cv = r10_5.load_coscientist_verifier_readonly()
    contrast_scale, noise_std, period_um = v2b._family_contrast_noise_period(family, faint_corner)
    z_mid = v2b.MID_PLANE_V2 * pitch
    vz = np.arange(v2b.NZ_V2, dtype=np.float64) * pitch
    z_mid_2d = np.full((n_vol, n_vol), z_mid)
    fib_a = float(sc_rngs["texture"].uniform(0.0, math.pi))
    fib_u = float(sc_rngs["texture"].uniform(0.0, math.pi))
    fib_c = float(sc_rngs["common"].uniform(0.0, math.pi))
    kw = dict(period_um=period_um, contrast_scale=contrast_scale, texture_backend=TEXTURE_BACKEND)
    tex_a = v2b._generate_texture_2d(cv, sc_rngs["texture"], family, n_vol, n_vol, pitch, fiber_angle_rad=fib_a, **kw)
    tex_u = v2b._generate_texture_2d(cv, sc_rngs["texture"], family, n_vol, n_vol, pitch, fiber_angle_rad=fib_u, **kw)
    tex_c = v2b._generate_texture_2d(cv, sc_rngs["common"], family, n_vol, n_vol, pitch, fiber_angle_rad=fib_c, **kw)
    noise_vol = v2b._generate_noise_volume(sc_rngs["noise_1"], (v2b.NZ_V2, n_vol, n_vol), noise_model, noise_std)
    lower = tex_a
    if lower_upper == "unrelated":
        upper = tex_u
    elif lower_upper == "shift18":
        upper = ndi.shift(tex_a, (18.0 / pitch) * dv_rc, order=3, mode="reflect")
    else:
        raise ValueError(lower_upper)
    dirs = {"along": (dv_rc, dv_uv), "across": (perp_rc, perp_uv)}
    c_rc, c_uv = dirs[c_dir]
    t_rc, t_uv = dirs[tilt_dir]
    use_common = float(share) > 0.0
    mix_c, mix_s = math.sqrt(float(share)), math.sqrt(1.0 - float(share) if share_static is None else float(share_static))
    sig_d = np.empty((v2b.NZ_V2, n_vol, n_vol), dtype=np.float64)
    for iz in range(v2b.NZ_V2):
        zc = float(iz) - v2b.MID_PLANE_V2
        tilt = zc * float(tilt_slope) * (t_rc if float(tilt_slope) != 0.0 else np.zeros(2, dtype=np.float64))
        lo = v2b._plane_shift(lower, tilt, pitch)
        hi = v2b._plane_shift(upper, tilt, pitch)
        if use_common:
            cc = v2b._plane_shift(tex_c, tilt + zc * float(c_slope) * c_rc, pitch)
            lo = float(mix_c) * cc + float(mix_s) * lo
            hi = float(mix_c) * cc + float(mix_s) * hi
        az = 1.0 / (1.0 + np.exp(-np.clip((vz[iz] - z_mid_2d) / (v2b.TRANS_W_VX_V2 * pitch), -40.0, 40.0)))
        sig_d[iz] = (1.0 - az) * lo + az * hi
    vol_ab = sig_d + noise_vol if noise else sig_d
    v_sha = hashlib.sha256(np.ascontiguousarray(vol_ab).tobytes()).hexdigest()[:16]
    pairs = v2b._make_pair_both_dirs(cv, vol_ab, pitch, GEOMETRY, 0.0, SPB)
    return {"pairs": pairs, "v_sha": v_sha, "entropy_tuple": list(sc_rngs["entropy_tuple"]), "surrogate_seed": int(sc_rngs["surrogate_seed_int"]), "dv_uv": dv_uv, "c_uv": c_uv, "t_uv": t_uv, "cv": cv,
            "noise_std": float(noise_std)}


def direct_proposal(cv: Any, pd: dict[str, Any], d_lbl: str, p_uv_ab: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray]:
    """The direct proposal of cells 14 to 19 and of the helper: identity, a translation, no fitting voxels."""
    from vesuvius_lab import round10_5_registration as r10_5

    sgn = -1.0 if pd["rev"] else 1.0
    prop = cv.ProposalFit(d_lbl, np.eye(2, dtype=np.float64), sgn * np.asarray(p_uv_ab, dtype=np.float64), float("nan"), 0.0, 8, np.empty(0, dtype=np.int64))
    _, ma, mb = r10_5.trace_buffered_target_evaluation_voxels(pd["sa"], pd["sb"], pd["tgt"], prop)
    return prop, ma, mb


def obs_digest(v_sha: str, prop: Any, tgt: np.ndarray, ma: np.ndarray, mb: np.ndarray, sa0: Any, sb0: Any) -> str:
    """The observation digest of Notes 013 and 015, from the parts."""
    h = hashlib.sha256()
    h.update(str(v_sha).encode("ascii"))
    for a in (prop.affine_A, prop.trans_um, prop.v_fit_ids):
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    for a in (tgt, ma, mb):
        h.update(np.packbits(np.asarray(a, dtype=bool)).tobytes())
    for sf in (sa0, sb0):
        h.update(np.ascontiguousarray(np.asarray(sf.intensities, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------------------
# the statistics
# ---------------------------------------------------------------------------------------------------------------------
def stations(vs: dict[str, Any], sa0: Any, sb0: Any, offsets: Sequence[float], pitch: float) -> tuple[list, list]:
    """Stations as the arm's pair line takes them: side A moved by -d along its normal, side B by +d."""

    def one(side: str, surf: Any, off_vx: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = np.asarray(surf.positions_um, dtype=np.float64)
        vm = np.asarray(surf.valid_mask, dtype=bool)
        moved = pos + float(off_vx) * float(pitch) * np.asarray(surf.normals, dtype=np.float64)
        vals, ok, _, _ = vs["sample_fn"](side, moved, vm)
        return np.where(ok, vals, 0.0), np.asarray(ok, dtype=bool), moved[..., 2]

    return [one("A", sa0, -float(d)) for d in offsets], [one("B", sb0, +float(d)) for d in offsets]


def best_with_grid(pk: Any) -> Optional[dict[str, Any]]:
    """`RigidPeakUV.best` of the committed arm, step for step, keeping the grid it builds.  The self-test compares the two."""
    from scipy import optimize as opt
    from vesuvius_lab import round10_11_candidate_arm as CA

    if pk.why is not None:
        return None
    n = int(CA.X13C_SEARCH_VX)
    grid = [(pk.corr(du * pk.pitch, dv * pk.pitch)[0], du, dv) for dv in range(-n, n + 1) for du in range(-n, n + 1)]
    c0, du0, dv0 = max(grid)
    if c0 <= -1.5:
        return None
    x0 = np.array([du0 * pk.pitch, dv0 * pk.pitch], dtype=np.float64)
    res = opt.minimize(lambda p: -pk.corr(float(p[0]), float(p[1]))[0], x0, method="Nelder-Mead",
                       options={"initial_simplex": np.array([x0, x0 + [2.0, 0.0], x0 + [0.0, 2.0]]), "xatol": 0.02, "fatol": 1e-8, "maxiter": 300})
    lu, lv = float(res.x[0]), float(res.x[1])
    c, _ = pk.corr(lu, lv)
    second = max((cc for cc, du, dv in grid if max(abs(du - du0), abs(dv - dv0)) >= 3), default=float("nan"))
    return {"lag_u": lu * pk.kappa, "lag_v": lv * pk.kappa, "corr": float(c), "edge": int(max(abs(du0), abs(dv0)) >= n), "second": float(second), "kappa": float(pk.kappa), "pk": pk,
            "grid": np.array([cc for cc, _, _ in grid], dtype=np.float64).reshape(2 * n + 1, 2 * n + 1)}


def _cubic_weights(t: np.ndarray) -> np.ndarray:
    """Cubic B-spline weights of the four neighbouring coefficients for a position t in [0, 1] between the middle two."""
    t2 = t * t
    t3 = t2 * t
    return np.stack([(1.0 - t) ** 3 / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0, (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0], axis=-1)


class LagStack:
    """The correlation grids of several station pairs as one function of an intercept d0 (um) and a slope g (um per voxel of separation):
    P(d0, g) = the mean over pairs of the pair's correlation at the lag d0 + g S, read from the pair's grid by the interpolating cubic spline
    (scipy's `map_coordinates` at order 3 with mirrored ends, written out so that all pairs are read in one call).
    Grids are [v, u] in steps of `step_um`; where the lag of any pair leaves its grid, P is undefined (nan)."""

    def __init__(self, grids: Sequence[np.ndarray], seps_vx: Sequence[float], step_um: float):
        from scipy import ndimage as ndi

        g = np.asarray(grids, dtype=np.float64)
        self.K, self.n = int(g.shape[0]), (int(g.shape[1]) - 1) // 2
        coef = np.stack([ndi.spline_filter(g[k], order=3, mode="mirror") for k in range(g.shape[0])])
        self.pad = np.pad(coef, ((0, 0), (2, 2), (2, 2)), mode="reflect")
        self.S, self.step = np.asarray(seps_vx, dtype=np.float64), float(step_um)

    def value(self, d0u: Any, d0v: Any, gu: Any, gv: Any) -> np.ndarray:
        d0u, d0v, gu, gv = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (d0u, d0v, gu, gv)))
        shp = d0u.shape
        Sx = self.S.reshape((self.K,) + (1,) * len(shp))
        cu = (d0u[None] + gu[None] * Sx) / self.step + self.n
        cw = (d0v[None] + gv[None] * Sx) / self.step + self.n
        hi = 2.0 * self.n
        inside = np.all((cu >= 0.0) & (cu <= hi) & (cw >= 0.0) & (cw <= hi), axis=0)
        cu, cw = np.clip(cu, 0.0, hi), np.clip(cw, 0.0, hi)
        ix = np.minimum(np.floor(cu).astype(np.int64), 2 * self.n - 1)
        iy = np.minimum(np.floor(cw).astype(np.int64), 2 * self.n - 1)
        wx, wy = _cubic_weights(cu - ix), _cubic_weights(cw - iy)
        kk = np.arange(self.K).reshape((self.K,) + (1,) * (len(shp) + 2))
        a = np.arange(4)
        vals = self.pad[kk, iy[..., None, None] + a[:, None] + 1, ix[..., None, None] + a[None, :] + 1]
        tot = np.einsum("...ab,...a,...b->...", vals, wy, wx)
        return np.where(inside, tot.mean(axis=0), np.nan)


def stack_stats(grids: Sequence[Optional[np.ndarray]], seps_vx: Sequence[float], step_um: float, prefix: str, extra_start: Optional[np.ndarray] = None, pks: Optional[Sequence[Any]] = None,
                kappa: float = 1.0, check: bool = False) -> dict[str, Any]:
    """Three maxima of the stack: with no slope (a static lag), with no intercept (a lag proportional to the separation, as oblique shared
    structure gives) and with both free.  The search runs on the spline through the grids; each of the three solutions is then polished on,
    and reported as, the mean of the correlations computed at its lags by the arm's own `corr` (`pks`), because a spline through steps of one
    voxel is off by up to 0.03.  `extra_start` is one more starting point for the free search (the line fitted to the peak lags)."""
    from scipy import optimize as opt

    keys = ("pairs", "p00", "static_p", "static_u", "static_v", "obl_p", "obl_gu", "obl_gv", "free_p", "free_d0u", "free_d0v", "free_gu", "free_gv")
    out: dict[str, Any] = {f"{prefix}_{k}": None for k in keys}
    good = [g is not None and bool(np.all(np.isfinite(g))) and float(np.min(g)) > -1.5 for g in grids]
    out[f"{prefix}_pairs"] = int(sum(good))
    if not all(good):
        return out
    st = LagStack(grids, seps_vx, step_um)
    n = st.n

    def refine(x0: np.ndarray, free: list[int]) -> tuple[float, np.ndarray]:
        x0 = np.asarray(x0, dtype=np.float64)
        steps = np.array([2.0, 2.0, 0.3, 0.3])
        v0 = float(st.value(x0[0], x0[1], x0[2], x0[3]))
        if not np.isfinite(v0):
            return -np.inf, x0

        def f(q: np.ndarray) -> float:
            x = x0.copy()
            x[free] = q
            v = float(st.value(x[0], x[1], x[2], x[3]))
            return 1e3 if not np.isfinite(v) else -v

        q0 = x0[free]
        simplex = np.vstack([q0] + [q0 + steps[free][i] * np.eye(len(free))[i] for i in range(len(free))])
        res = opt.minimize(f, q0, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 0.02, "fatol": 1e-9, "maxiter": 800})
        x = x0.copy()
        x[free] = res.x
        v = float(st.value(x[0], x[1], x[2], x[3]))
        return (v, x) if (np.isfinite(v) and v >= v0) else (v0, x0)

    nodes = np.arange(-n, n + 1, dtype=np.float64) * step_um
    out[f"{prefix}_p00"] = rnd(float(st.value(0.0, 0.0, 0.0, 0.0)))
    # static: g = 0
    DU, DV = np.meshgrid(nodes, nodes)
    Ps = st.value(DU, DV, 0.0, 0.0)
    k = int(np.nanargmax(Ps))
    ps, xs = refine(np.array([DU.ravel()[k], DV.ravel()[k], 0.0, 0.0]), [0, 1])
    # oblique: d0 = 0
    gs = np.arange(-STACK_SLOPE_MAX, STACK_SLOPE_MAX + 1e-9, STACK_SLOPE_FINE)
    GU, GV = np.meshgrid(gs, gs)
    Po = st.value(0.0, 0.0, GU, GV)
    if not np.isfinite(Po).any():
        return out
    k = int(np.nanargmax(Po))
    po, xo = refine(np.array([0.0, 0.0, GU.ravel()[k], GV.ravel()[k]]), [2, 3])
    # free: a coarse search, then refinements from the coarse best, from the static and the oblique solution and from the fitted line
    gc = np.arange(-STACK_SLOPE_MAX, STACK_SLOPE_MAX + 1e-9, STACK_SLOPE_COARSE)
    A0, B0, A1, B1 = np.meshgrid(nodes, nodes, gc, gc, indexing="ij")
    Pf = st.value(A0, B0, A1, B1)
    best = (ps, xs) if ps >= po else (po, xo)
    starts = [xs, xo]
    if np.isfinite(Pf).any():
        k = int(np.nanargmax(Pf))
        starts.append(np.array([A0.ravel()[k], B0.ravel()[k], A1.ravel()[k], B1.ravel()[k]]))
    if extra_start is not None and bool(np.all(np.isfinite(extra_start))):
        starts.append(np.asarray(extra_start, dtype=np.float64))
    for x0 in starts:
        v, x = refine(x0, [0, 1, 2, 3])
        if v > best[0]:
            best = (v, x)
    pf, xf = best
    spline_at = {"static": ps, "oblique": po, "free": pf}
    if pks is not None:
        Sk = [float(v) for v in seps_vx]

        def computed(x: np.ndarray) -> float:
            vals = [pks[k].corr((x[0] + x[2] * Sk[k]) / kappa, (x[1] + x[3] * Sk[k]) / kappa)[0] for k in range(len(pks))]
            return float(np.mean(vals)) if min(vals) > -1.5 else -np.inf

        def polish(x0: np.ndarray, free: list[int], maxiter: int) -> tuple[float, np.ndarray]:
            x0 = np.asarray(x0, dtype=np.float64)
            v0 = computed(x0)
            steps = np.array([0.6, 0.6, 0.1, 0.1])

            def f(q: np.ndarray) -> float:
                x = x0.copy()
                x[free] = q
                v = computed(x)
                return 1e3 if not np.isfinite(v) else -v

            q0 = x0[free]
            simplex = np.vstack([q0] + [q0 + steps[free][i] * np.eye(len(free))[i] for i in range(len(free))])
            res = opt.minimize(f, q0, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 0.01, "fatol": 1e-9, "maxiter": int(maxiter)})
            x = x0.copy()
            x[free] = res.x
            v = computed(x)
            return (v, x) if (np.isfinite(v) and v >= v0) else (v0, x0)

        spline_minus_computed = max(abs(ps - computed(xs)), abs(po - computed(xo)), abs(pf - computed(xf)))
        ps, xs = polish(xs, [0, 1], 60)
        po, xo = polish(xo, [2, 3], 60)
        # the free model contains the other two: it is polished from the spline's free solution and from the better of the two polished
        # restricted solutions, so that "free minus oblique" and "free minus static" are gains of a nested model and never negative
        pf, xf = polish(xf, [0, 1, 2, 3], 150)
        p2, x2 = polish(xs if ps >= po else xo, [0, 1, 2, 3], 150)
        if p2 > pf:
            pf, xf = p2, x2
        if ps > pf:
            pf, xf = ps, xs
        if po > pf:
            pf, xf = po, xo
        if not (np.isfinite(ps) and np.isfinite(po) and np.isfinite(pf)):
            return out
        if check:
            out[f"_{prefix}_largest_spline_minus_computed"] = float(spline_minus_computed)
            out[f"_{prefix}_polish_gain_[static,oblique,free]"] = [float(ps - spline_at["static"]), float(po - spline_at["oblique"]), float(pf - spline_at["free"])]
            out[f"_{prefix}_gain_of_one_more_polish_[static,oblique,free]"] = [float(polish(xs, [0, 1], 200)[0] - ps), float(polish(xo, [2, 3], 200)[0] - po), float(polish(xf, [0, 1, 2, 3], 400)[0] - pf)]
    out.update({f"{prefix}_static_p": rnd(ps, 6), f"{prefix}_static_u": rnd(xs[0], 3), f"{prefix}_static_v": rnd(xs[1], 3), f"{prefix}_obl_p": rnd(po, 6), f"{prefix}_obl_gu": rnd(xo[2], 3), f"{prefix}_obl_gv": rnd(xo[3], 3),
                f"{prefix}_free_p": rnd(pf, 6), f"{prefix}_free_d0u": rnd(xf[0], 3), f"{prefix}_free_d0v": rnd(xf[1], 3), f"{prefix}_free_gu": rnd(xf[2], 3), f"{prefix}_free_gv": rnd(xf[3], 3)})
    if check:  # self-test: my reading of the spline against scipy's own
        from scipy import ndimage as ndi

        rng = np.random.default_rng(12345)
        q = rng.uniform(0.0, 2.0 * n, size=(200, 2))
        mine = np.array([st.value((q[i, 1] - n) * step_um, (q[i, 0] - n) * step_um, 0.0, 0.0) for i in range(200)])
        theirs = np.mean([ndi.map_coordinates(np.asarray(g, dtype=np.float64), [q[:, 0], q[:, 1]], order=3, mode="mirror") for g in grids], axis=0)
        out[f"_{prefix}_largest_mine_minus_scipy"] = float(np.max(np.abs(mine - theirs)))
    return out


def tier1(vs: dict[str, Any], sa0: Any, sb0: Any, tgt: np.ndarray, pitch: float, cv: Any, check_against_arm: bool = False) -> dict[str, Any]:
    from vesuvius_lab import round10_11_candidate_arm as CA

    uv_a, uv_b = np.asarray(sa0.uv_coords_um, dtype=np.float64), np.asarray(sb0.uv_coords_um, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=bool)
    tgt_b = cv._make_target_mask(uv_b, "disk", 95.0)
    A, B = stations(vs, sa0, sb0, OFFSETS, pitch)
    n = len(OFFSETS)
    za = [float(A[i][2][tgt & A[i][1]].mean()) for i in range(n)]
    zb = [float(B[j][2][tgt_b & B[j][1]].mean()) for j in range(n)]
    checked = [0, 0]

    def peak(la: np.ndarray, lb: np.ndarray, ma: np.ndarray, mb: np.ndarray, mask: np.ndarray, ua: np.ndarray, ub: np.ndarray) -> Optional[dict[str, Any]]:
        pk = CA.RigidPeakUV(la, lb, ma, mb, mask, ua, ub, float(pitch))
        mine = best_with_grid(pk)
        if check_against_arm:
            theirs = pk.best()
            checked[0] += 1
            if mine is None:
                checked[1] += int(not theirs.get("available"))
            else:
                checked[1] += int(bool(theirs.get("available")) and mine["lag_u"] == theirs["lag_u_um"] and mine["lag_v"] == theirs["lag_v_um"] and mine["corr"] == theirs["corr"]
                                  and bool(mine["edge"]) == bool(theirs["on_search_boundary"]) and (mine["second"] == theirs["highest_corr_three_or_more_steps_away"]
                                                                                                    or (np.isnan(mine["second"]) and np.isnan(theirs["highest_corr_three_or_more_steps_away"]))))
        return mine

    out: dict[str, Any] = {"n_target_px": int(tgt.sum()), "n_target_px_b": int(tgt_b.sum()), "sep_00_vx": round((zb[0] - za[0]) / pitch, 6)}
    # cross-sheet: A(-d_i) against B(+d_j), 25 pairs, i major
    x = [peak(A[i][0], B[j][0], A[i][1], B[j][1], tgt, uv_a, uv_b) for i in range(n) for j in range(n)]
    # within a side: A(0) against A(-d), B(0) against B(+d)
    wa = [peak(A[0][0], A[i][0], A[0][1], A[i][1], tgt, uv_a, uv_a) for i in range(1, n)]
    wb = [peak(B[0][0], B[j][0], B[0][1], B[j][1], tgt_b, uv_b, uv_b) for j in range(1, n)]
    # differenced: A(0) - A(-d_i) against B(+d_j) - B(0); what does not change with depth inside a side cancels
    dx = [peak(A[0][0] - A[i][0], B[j][0] - B[0][0], A[0][1] & A[i][1], B[j][1] & B[0][1], tgt, uv_a, uv_b) for i in range(1, n) for j in range(1, n)]
    # the target disc in halves: u < 0, u > 0, v < 0, v > 0, at three pairs
    halves = (tgt & (uv_a[..., 0] < 0.0), tgt & (uv_a[..., 0] > 0.0), tgt & (uv_a[..., 1] < 0.0), tgt & (uv_a[..., 1] > 0.0))
    hx = [peak(A[i][0], B[j][0], A[i][1], B[j][1], hm, uv_a, uv_b) for (i, j) in HALF_PAIRS for hm in halves]
    nan = float("nan")
    for name, rows, dec in (("x", x, 3), ("wa", wa, 3), ("wb", wb, 3), ("dx", dx, 2), ("hx", hx, 2)):
        out[f"{name}_lag_u"] = vec([nan if r is None else r["lag_u"] for r in rows], dec)
        out[f"{name}_lag_v"] = vec([nan if r is None else r["lag_v"] for r in rows], dec)
        out[f"{name}_corr"] = vec([nan if r is None else r["corr"] for r in rows], 4)
        out[f"{name}_edge"] = "".join("0" if r is None else str(int(r["edge"])) for r in rows)
    out["x_second"] = vec([nan if r is None else r["second"] for r in x], 3)
    out["half_px"] = "|".join(str(int(hm.sum())) for hm in halves)
    kappa = next((r["kappa"] for r in x if r is not None), nan)
    out["lag_um_per_grid_step"] = rnd(float(pitch) * kappa, 6)
    seps = [(zb[j] - za[i]) / pitch for i in range(n) for j in range(n)]
    grids = [None if r is None else r["grid"] for r in x]
    def line_start(idx: Sequence[int]) -> Optional[np.ndarray]:
        use = [k for k in idx if x[k] is not None and not x[k]["edge"]]
        if len(use) < 3:
            return None
        X = np.stack([np.ones(len(use)), np.array([seps[k] for k in use])], axis=1)
        coef, *_ = np.linalg.lstsq(X, np.array([[x[k]["lag_u"], x[k]["lag_v"]] for k in use]), rcond=None)
        return np.array([coef[0][0], coef[0][1], coef[1][0], coef[1][1]])

    if np.isfinite(kappa) and all(r is not None for r in x):
        pks = [r["pk"] for r in x]
        out.update(stack_stats(grids, seps, float(pitch) * kappa, "st", line_start(range(25)), pks, kappa, check_against_arm))
        out.update(stack_stats([grids[k] for k in DIAG], [seps[k] for k in DIAG], float(pitch) * kappa, "sd", line_start(DIAG), [pks[k] for k in DIAG], kappa, False))
    else:
        out.update(stack_stats(grids, seps, 1.0, "st"))
        out.update(stack_stats([grids[k] for k in DIAG], [seps[k] for k in DIAG], 1.0, "sd"))
    if check_against_arm:
        out["_peaks_checked"], out["_peaks_equal"] = checked
    return out


def pair_line(vs: dict[str, Any], sa0: Any, sb0: Any, tgt: np.ndarray, pitch: float, cv: Any) -> dict[str, Any]:
    """The arm's four-pair line `lag = d + g * sep`, from my own stations and my own peak finder (self-test: must equal the arm's)."""
    from vesuvius_lab import round10_11_candidate_arm as CA

    uv_a, uv_b = np.asarray(sa0.uv_coords_um, dtype=np.float64), np.asarray(sb0.uv_coords_um, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=bool)
    tgt_b = cv._make_target_mask(uv_b, "disk", 95.0)
    A, B = stations(vs, sa0, sb0, LINE_DELTAS, pitch)
    seps, lg, usable = [], [], []
    for k in range(len(LINE_DELTAS)):
        ma, mb = tgt & A[k][1], tgt_b & B[k][1]
        sep = (float(B[k][2][mb].mean()) - float(A[k][2][ma].mean())) / pitch
        pk = best_with_grid(CA.RigidPeakUV(A[k][0], B[k][0], A[k][1], B[k][1], tgt, uv_a, uv_b, float(pitch)))
        seps.append(sep)
        lg.append((float("nan"), float("nan")) if pk is None else (pk["lag_u"], pk["lag_v"]))
        usable.append(bool(pk is not None and np.isfinite(sep) and not pk["edge"]))
    if sum(usable) < 3:
        return {"d_norm_vx": None, "g_norm_um_per_vx": None}
    sep_arr = np.asarray([s for s, u in zip(seps, usable) if u], dtype=np.float64)
    Y = np.asarray([l for l, u in zip(lg, usable) if u], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(np.stack([np.ones_like(sep_arr), sep_arr], axis=1), Y, rcond=None)
    return {"d_norm_vx": round(float(np.hypot(*coef[0])) / pitch, 4), "g_norm_um_per_vx": round(float(np.hypot(*coef[1])), 4)}


def tier2(vs: dict[str, Any], sa0: Any, sb0: Any, tgt: np.ndarray, prop: Any, ma: np.ndarray, mb: np.ndarray, sd: int) -> dict[str, Any]:
    from vesuvius_lab import round10_11_candidate_arm as CA

    res = CA.evaluate_round10_11_candidate_x13c(vs, sa0, sb0, tgt, prop, surrogate_seed=int(sd), src_buffered_mask=ma, dst_buffered_mask=mb, **ARM_D)
    missing = [k for k in ARM_KEEP if k not in res]
    if missing:
        raise RuntimeError(f"the arm's result lacks {missing}")
    return {f"arm_{k}": res[k] for k in ARM_KEEP}


# ---------------------------------------------------------------------------------------------------------------------
# one unit: a parent, a family, a pitch; 86 scenes, both directions
# ---------------------------------------------------------------------------------------------------------------------
def build_scene(prow: dict[str, Any], family: str, pitch: float, sc: dict[str, Any], root: int, ns: int, *, seen_code: Optional[int] = None, seen_offset: Optional[int] = None) -> list[dict[str, Any]]:
    """The two directed observations of a scene, each with what the statistics need and one proposal for the arm.

    `seen_code` and `seen_offset` name the stream in place of the scene's own; the rehearsal uses them to send every scene through this
    code on textures and noise that were drawn before.  The run never passes them."""
    from vesuvius_lab import round10_5_registration as r10_5
    from vesuvius_lab import round10_11_v2_builder as v2b

    refuse(root, ns)
    pitch_idx = v2b.PITCHES_UM_V2.index(float(pitch))
    fam_idx = v2b.FAMILY_INDEX_V2[family]
    kind = sc["kind"]
    outs: list[dict[str, Any]] = []
    if sc["builder"] == "composed":
        code = composed_code(fam_idx, sc["m"], pitch_idx) if seen_code is None else int(seen_code)
        if kind in ("K0_unrelated", "K6_static_common_alone"):
            w = compose(prow, family, pitch, code, root=root, ns=ns, lower_upper="unrelated", share=sc["share"], c_slope=0.0, c_dir="along", tilt_slope=0.0, tilt_dir="along")
            p_uv, label, drift_uv, shift_uv = np.zeros(2), "off_0", np.zeros(2), np.zeros(2)
        elif kind == "K1_oblique_alone":
            w = compose(prow, family, pitch, code, root=root, ns=ns, lower_upper="unrelated", share=sc["share"], c_slope=sc["slope"], c_dir=sc["odir"], tilt_slope=0.0, tilt_dir="along")
            p_uv, label, drift_uv, shift_uv = (v2b.SPAN_APPARENT_VX_V2 * sc["slope"]) * w["c_uv"], "off_extrap", sc["slope"] * w["c_uv"], np.zeros(2)
        elif kind == "K5_tilted_shift":
            t_dir = "across" if sc["odir"] == "across" else "along"
            w = compose(prow, family, pitch, code, root=root, ns=ns, lower_upper="shift18", share=0.0, c_slope=0.0, c_dir="along", tilt_slope=sc["slope"], tilt_dir=t_dir)
            p_uv, label, drift_uv, shift_uv = 18.0 * w["dv_uv"], "res0", sc["slope"] * w["t_uv"], 18.0 * w["dv_uv"]
        else:
            raise ValueError(kind)
        for d_lbl in ("A_to_B", "B_to_A"):
            pd = w["pairs"][d_lbl]
            sgn = -1.0 if pd["rev"] else 1.0
            prop, ma, mb = direct_proposal(w["cv"], pd, d_lbl, p_uv)
            outs.append({"direction": d_lbl, "vs": pd["vs"], "sa0": pd["sa0"], "sb0": pd["sb0"], "tgt": pd["tgt"], "prop": prop, "ma": ma, "mb": mb, "sd": w["surrogate_seed"], "v_sha": w["v_sha"],
                         "entropy_tuple": w["entropy_tuple"], "proposal": label, "exp_shift_uv": sgn * shift_uv, "exp_drift_uv_per_vx": sgn * drift_uv, "cv": w["cv"], "dv_uv": w["dv_uv"]})
        return outs
    # the helper of `src/`: a real shift, with or without shared structure, oblique or static
    cv = r10_5.load_coscientist_verifier_readonly()
    odir = "across" if sc["odir"] == "across" else "along"
    obs = v2b.materialize_shift_on_oblique_observations(prow, family, float(pitch), root_ns=root, experiment_ns=ns, true_shift_um=float(sc["shift_um"]), common_shares=(float(sc["share"]),),
                                                        oblique_slopes_um_per_vx=(float(sc["slope"]),), oblique_directions=(odir,), geometry=GEOMETRY, spb_factor=SPB,
                                                        scene_code_offset=helper_offset(sc["h"]) if seen_offset is None else int(seen_offset), texture_backend=TEXTURE_BACKEND)
    assert len(obs) == 6
    jd = jump_direction(root, ns, int(prow["parent_idx"]), fam_idx)
    dv_uv = jd["dv_uv"]
    c_uv = jd["perp_uv"] if odir == "across" else dv_uv
    for o in obs:
        if not str(o.subcase_label).endswith("_res0"):
            continue
        assert o.realized_truth_class == "CORRECT" and int(o.entropy_tuple[0]) == int(root) and int(o.entropy_tuple[1]) == int(ns)
        sgn = -1.0 if o.direction == "B_to_A" else 1.0
        assert np.allclose(np.asarray(o.proposal.trans_um, dtype=np.float64), sgn * float(sc["shift_um"]) * dv_uv, atol=1e-12)
        outs.append({"direction": str(o.direction), "vs": o.vol_sampler, "sa0": o.surface_src_d0, "sb0": o.surface_dst_d0, "tgt": o.target_mask, "prop": o.proposal, "ma": o.buffered_src_mask, "mb": o.buffered_dst_mask,
                     "sd": int(o.surrogate_seed), "v_sha": str(o.volume_sha256_16), "entropy_tuple": [int(v) for v in o.entropy_tuple], "proposal": "res0", "exp_shift_uv": sgn * float(sc["shift_um"]) * dv_uv,
                     "exp_drift_uv_per_vx": sgn * float(sc["slope"]) * c_uv, "cv": cv, "dv_uv": dv_uv})
    assert [o["direction"] for o in outs] == ["A_to_B", "B_to_A"]
    return outs


def one_row(prow: dict[str, Any], family: str, pitch: float, sc: dict[str, Any], half: str, d: dict[str, Any], resolved: Any) -> tuple[dict[str, Any], float, float]:
    """One scene-direction: its row of the tables, and the seconds of the two tiers.  The run and the rehearsal both come through here."""
    tup = [int(v) for v in d["entropy_tuple"]]
    assert not (set(tup) & set(RESERVED))
    row: dict[str, Any] = {"root": tup[0], "namespace": tup[1], "half": half, "parent_idx": tup[2], "family": family, "pitch_um": float(pitch), "lattice_position": str(prow["lattice_position"]),
                           "noise_model": str(prow["noise_model"]), "faint_corner": str(prow["faint_corner"]), "scene": int(sc["scene"]), "kind": sc["kind"], "builder": sc["builder"], "share": float(sc["share"]),
                           "slope_um_per_vx": float(sc["slope"]), "oblique_or_tilt_direction": sc["odir"] or "none", "true_shift_um": float(sc["shift_um"]), "direction": d["direction"],
                           "proposal_given_to_the_arm": d["proposal"], "stream_code": tup[3], "volume_sha256_16": d["v_sha"],
                           "jump_direction_u": round(float(d["dv_uv"][0]), 6), "jump_direction_v": round(float(d["dv_uv"][1]), 6),
                           "expected_shift_u_um": round(float(d["exp_shift_uv"][0]), 6), "expected_shift_v_um": round(float(d["exp_shift_uv"][1]), 6),
                           "expected_drift_u_um_per_vx": round(float(d["exp_drift_uv_per_vx"][0]), 6), "expected_drift_v_um_per_vx": round(float(d["exp_drift_uv_per_vx"][1]), 6)}
    t1 = time.perf_counter()
    row.update(tier1(d["vs"], d["sa0"], d["sb0"], d["tgt"], pitch, d["cv"]))
    t2 = time.perf_counter()
    row.update(tier2(d["vs"], d["sa0"], d["sb0"], d["tgt"], d["prop"], d["ma"], d["mb"], d["sd"]))
    t3 = time.perf_counter()
    row["resolved_backend"] = str(resolved)
    return row, t2 - t1, t3 - t2


def unit(task: tuple) -> dict[str, Any]:
    parent, half, family, pitch = task
    import gaal_probe_common as G
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    if not FREEZE.exists():
        raise RuntimeError("nothing is drawn before the freeze file exists")
    refuse(ROOT, NS)
    prow = v2b.build_validation_schedule_v2_schedule_b()[int(parent)]
    rows: list[dict[str, Any]] = []
    t_unit = time.perf_counter()
    sec_build = sec_t1 = sec_t2 = 0.0
    resolved_all: set[str] = set()
    for sc in scene_list():
        t0 = time.perf_counter()
        ds = build_scene(prow, family, pitch, sc, ROOT, NS)  # outside the accelerator block, as in Stage 3
        sec_build += time.perf_counter() - t0
        with accel.enable_round10_fast_hotpaths(backend=BACKEND) as resolved:
            resolved_all.add(str(resolved))
            for d in ds:
                tup = [int(v) for v in d["entropy_tuple"]]
                assert tup[0] == ROOT and tup[1] == NS and tup[2] == int(parent) and not (set(tup) & set(RESERVED))
                row, s1, s2 = one_row(prow, family, pitch, sc, half, d, resolved)
                sec_t1 += s1
                sec_t2 += s2
                rows.append(row)
        del ds
    return {"task": [int(parent), half, family, float(pitch)], "rows": rows, "resolved_backend": sorted(resolved_all), "seconds_build": round(sec_build, 2), "seconds_station_lags": round(sec_t1, 2), "seconds_arm": round(sec_t2, 2),
            "seconds_unit": round(time.perf_counter() - t_unit, 2)}


def unit_key(task: tuple) -> str:
    parent, half, family, pitch = task
    return f"{half}_p{int(parent):02d}_{family.split('_')[0]}_{str(pitch).replace('.', 'p')}"


def _unit_star(task: tuple) -> tuple:
    if (UNITS_DIR / (unit_key(task) + ".json")).exists():  # another invocation finished it meanwhile
        return task, None
    return task, unit(task)


def all_tasks(half: Optional[str] = None) -> list[tuple]:
    ps = parents_of_the_study()
    return [(p, hh, f, pi) for want in ("H1", "H2") for (p, hh) in ps if hh == want and (half is None or hh == half) for f in FAMILIES for pi in PITCHES]


def part_run(workers: int, reverse: bool = False) -> None:
    import multiprocessing as mp

    fz = json.loads(FREEZE.read_text(encoding="utf-8"))
    if fz["script_sha256"] != file_sha(Path(__file__)) or fz["derive_sha256"] != file_sha(HERE / "n17_partd_derive.py"):
        raise RuntimeError("a script differs from the one the freeze names")
    st = json.loads((HERE / f"{STEM}_selftest.json").read_text(encoding="utf-8"))
    if not st["all_claims_hold"] or st["script_sha256"] != file_sha(Path(__file__)):
        raise RuntimeError("the self-test does not hold for this script")
    UNITS_DIR.mkdir(exist_ok=True)
    tasks = all_tasks()
    todo = [t for t in tasks if not (UNITS_DIR / (unit_key(t) + ".json")).exists()]
    if reverse:
        todo = todo[::-1]
    print(f"{utc()} units: {len(tasks)} planned, {len(tasks) - len(todo)} done, {len(todo)} to run on {workers} workers{' from the back' if reverse else ''}; freeze written {fz['written_utc']}", flush=True)
    t0 = time.perf_counter()
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=int(workers), maxtasksperchild=2) as pool:
            for n_done, (t, res) in enumerate(pool.imap_unordered(_unit_star, todo), 1):
                if res is None:
                    print(f"{utc()} skip {n_done}/{len(todo)} {unit_key(t)} (already on disk)", flush=True)
                    continue
                tmp = UNITS_DIR / (unit_key(t) + f".json.tmp{os.getpid()}")
                tmp.write_text(json.dumps(res, default=_default), encoding="utf-8", newline="\n")
                os.replace(tmp, UNITS_DIR / (unit_key(t) + ".json"))
                print(f"{utc()} done {n_done}/{len(todo)} {unit_key(t)} rows {len(res['rows'])} unit {res['seconds_unit']} s (build {res['seconds_build']}, lags {res['seconds_station_lags']}, arm {res['seconds_arm']})", flush=True)
    print(f"{utc()} all units present; wall seconds of this invocation {round(time.perf_counter() - t0, 1)}", flush=True)


def part_tables(half: str) -> None:
    import n13_stage3a as S

    if half == "H2" and not SELECTED.exists():
        raise RuntimeError("the second half is not gathered before the cut-points of the first half are written")
    tasks = all_tasks(half)
    res = [json.loads((UNITS_DIR / (unit_key(t) + ".json")).read_text(encoding="utf-8")) for t in tasks]
    rows = [r for u in res for r in u["rows"]]
    n_sc = len(scene_list())
    assert len(rows) == len(tasks) * n_sc * 2, len(rows)
    files = {}
    for lat in ("chart_samples_on_voxel_centres", "chart_samples_half_way_between_voxels"):
        tag = f"{half}_" + ("centres" if "centres" in lat else "halfway")
        sub = [r for r in rows if r["lattice_position"] == lat]
        S.write_table(sub, HERE / f"{STEM}_rows_{tag}.csv", HERE / f"{STEM}_rows_{tag}_schema.json")
        sp = HERE / f"{STEM}_rows_{tag}_schema.json"
        sp.write_bytes(sp.read_bytes().replace(b"\r\n", b"\n"))  # the writer of Note 013 leaves the platform's line ends
        files[f"{STEM}_rows_{tag}.csv"] = {"rows": len(sub), "sha256": file_sha(HERE / f"{STEM}_rows_{tag}.csv")}
    seen: dict[tuple, set] = {}
    for r in rows:  # every volume is one stream: no tuple may serve two volumes
        seen.setdefault((r["parent_idx"], r["stream_code"]), set()).add(r["volume_sha256_16"])
    led = {"what": f"Note 017, step 3: Part D run ledger, half {half}. Worlds of 1069600|10696123, statistics only. 0.00 CU.", "half": half, "units": len(tasks), "scene_directions": len(rows), "volumes": len(seen),
           "streams_with_more_than_one_volume": sum(1 for v in seen.values() if len(v) > 1), "distinct_volume_digests": len({r["volume_sha256_16"] for r in rows}),
           "resolved_backend": sorted({b for u in res for b in u["resolved_backend"]}), "rows_whose_arm_raised": sum(1 for r in rows if r.get("arm_evaluator_exception")),
           "rows_without_a_full_stack": sum(1 for r in rows if r.get("st_free_p") is None),
           "roots_and_namespaces_in_the_rows": sorted({(r["root"], r["namespace"]) for r in rows}),
           "core_seconds": {"units": round(sum(u["seconds_unit"] for u in res), 1), "build": round(sum(u["seconds_build"] for u in res), 1), "station_lags": round(sum(u["seconds_station_lags"] for u in res), 1), "arm": round(sum(u["seconds_arm"] for u in res), 1)},
           "tables": files, "freeze_sha256": file_sha(FREEZE), "selftest_sha256": file_sha(HERE / f"{STEM}_selftest.json"), "script_sha256": file_sha(Path(__file__)),
           "selected_sha256_when_gathered": file_sha(SELECTED) if SELECTED.exists() else None, "written_utc": utc()}
    led["clean"] = bool(led["streams_with_more_than_one_volume"] == 0 and led["distinct_volume_digests"] == led["volumes"] and led["resolved_backend"] == [MUST_RESOLVE_TO] and led["rows_whose_arm_raised"] == 0
                        and led["roots_and_namespaces_in_the_rows"] == [(ROOT, NS)])
    write_json(HERE / f"{STEM}_run_ledger_{half}.json", led)
    print(json.dumps(led, indent=1)[:2500])


# ---------------------------------------------------------------------------------------------------------------------
# seen worlds: scenes of a seen slot, as built and rearranged (no value is drawn that the stage did not draw)
# ---------------------------------------------------------------------------------------------------------------------
def seen_scene(prow: dict[str, Any], family: str, pitch: float, cell_of_stream: int, spec: dict[str, Any], noise: bool = True) -> dict[str, Any]:
    """A scene made of the textures and noise of one seen slot of 1069700|10697005 (the stream of `cell_of_stream`)."""
    from vesuvius_lab import round10_11_v2_builder as v2b

    code = 1000 * v2b.FAMILY_INDEX_V2[family] + 10 * int(cell_of_stream) + v2b.PITCHES_UM_V2.index(float(pitch))
    w = compose(prow, family, pitch, code, root=SEEN_ROOT, ns=SEEN_NS, lower_upper=spec["lower_upper"], share=spec["share"], c_slope=spec["c_slope"], c_dir=spec["c_dir"],
                tilt_slope=spec["tilt_slope"], tilt_dir=spec["tilt_dir"], noise=noise, share_static=spec.get("share_static"))
    shift = 18.0 * w["dv_uv"] if spec["lower_upper"] == "shift18" else np.zeros(2)
    if spec.get("proposal") == "extrap":
        p_uv = (v2b.SPAN_APPARENT_VX_V2 * spec["c_slope"]) * w["c_uv"]
    elif spec.get("proposal") == "zero":
        p_uv = np.zeros(2)
    else:
        p_uv = 18.0 * w["dv_uv"]
    w["p_uv"], w["shift_uv"] = p_uv, shift
    w["drift_uv"] = spec["c_slope"] * w["c_uv"] if spec["share"] > 0.0 and spec["c_slope"] != 0.0 else spec["tilt_slope"] * w["t_uv"]
    return w


def part_selftest() -> None:
    import gaal_probe_common as G
    import n17_d43_audit as A
    import n17_partd_derive as D
    from vesuvius_lab import round10_5_registration as r10_5
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    started = utc()
    sched = v2b.build_validation_schedule_v2_schedule_b()
    claims: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}

    def claim(name: str, ok: bool, what: Any) -> None:
        claims.append({"claim": name, "holds": bool(ok), "detail": what})
        print(("ok   " if ok else "FAIL ") + name, "|", json.dumps(what, default=_default)[:600], flush=True)

    # 1. composition against the builder, on seen slots: volumes, observations, the arm's lag statistics, the pair line, the peak finder
    slots = ((43, "F4_bandpass_warped", 9.362, 14), (0, "F3_voronoi_cellular", 8.64, 14), (43, "F4_bandpass_warped", 9.362, 16), (10, "F6_low_snr_faint", 8.64, 19), (20, "F3_voronoi_cellular", 9.362, 19))
    cols = ["parent_idx", "family", "cell", "pitch_um", "obs_index_in_slot", "direction", "subcase_label", "volume_sha256_16", "obs_digest", "anchor_stage", "lagc_stats_computed"]
    compare = ("lagc_u_um", "lagc_v_um", "lagc_norm_um", "lagc_corr", "drop1_lagc_ratio", "drop2_lagc_ratio", "drop1_lagc_along_rel", "drop2_lagc_along_rel", "drop1_span_pred", "drop2_span_pred", "w_hat", "n_outer_stations",
               "rho_hat", "corr_at_proposal", "corr_peak", "d_gate_vx", "pl_d_norm_vx", "pl_g_norm_um_per_vx", "pl_d_u_um", "pl_g_u_um_per_vx", "pl_largest_residual_um")
    old_rows = A.read_committed(cols + list(compare), sorted({s[0] for s in slots}))
    n_vol = n_vol_ok = n_obs = n_obs_ok = n_val = n_val_ok = n_line = n_line_ok = n_ratio_seen = n_pk = n_pk_ok = 0
    t_build = t_t1 = t_t2 = 0.0
    n_meas = 0
    bad: list[Any] = []
    stack_err: list[float] = []
    stack_err_scipy: list[float] = []
    stack_gain: list[list[float]] = []
    stack_more: list[list[float]] = []
    for parent, family, pitch, cell in slots:
        prow = sched[parent]
        mine = [r for r in old_rows if int(r["parent_idx"]) == parent and r["family"] == family and int(r["cell"]) == cell and abs(float(r["pitch_um"]) - pitch) < 1e-9]
        scenes: list[tuple] = []
        if cell == 14:
            for sh in (0.8, 0.5):
                for sl in (0.5, 1.0, 2.0, 3.0):
                    scenes.append((dict(lower_upper="unrelated", share=sh, share_static=round(1.0 - sh, 2), c_slope=sl, c_dir="along", tilt_slope=0.0, tilt_dir="along", proposal="extrap"), f"s{sl:g}_sh{int(round(100 * sh))}_off_extrap"))
        else:
            for t_name in ("along", "across"):
                for sl in ((2.0, 3.0) if cell == 16 else (0.5, 1.0)):
                    scenes.append((dict(lower_upper="shift18", share=0.0, c_slope=0.0, c_dir="along", tilt_slope=sl, tilt_dir=t_name, proposal="shift"), f"tilt_{t_name}_s{sl:g}_res0"))
        for i_sc, (spec, label) in enumerate(scenes):
            t0 = time.perf_counter()
            w = seen_scene(prow, family, pitch, cell, spec)
            t_build += time.perf_counter() - t0
            for d_lbl in ("A_to_B", "B_to_A"):
                cands = [r for r in mine if r["subcase_label"] == label and r["direction"] == d_lbl]
                if len(cands) != 1:
                    raise RuntimeError(f"no single committed row for {parent} {family} {pitch} {cell} {label} {d_lbl}: {sorted({r['subcase_label'] for r in mine})[:60]}")
                c = cands[0]
                pd = w["pairs"][d_lbl]
                t0 = time.perf_counter()
                prop, ma, mb = direct_proposal(w["cv"], pd, d_lbl, w["p_uv"])
                t_build += time.perf_counter() - t0
                n_vol += 1
                n_vol_ok += int(w["v_sha"] == c["volume_sha256_16"])
                n_obs += 1
                dg = obs_digest(w["v_sha"], prop, pd["tgt"], ma, mb, pd["sa0"], pd["sb0"])
                n_obs_ok += int(dg == c["obs_digest"])
                if dg != c["obs_digest"] and len(bad) < 8:
                    bad.append(["digest", parent, family, pitch, cell, label, d_lbl])
                with accel.enable_round10_fast_hotpaths(backend=BACKEND) as resolved:
                    assert str(resolved) == MUST_RESOLVE_TO
                    t0 = time.perf_counter()
                    row1 = tier1(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], pitch, w["cv"], check_against_arm=(i_sc < 2))
                    t_t1 += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    row2 = tier2(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], prop, ma, mb, w["surrogate_seed"])
                    t_t2 += time.perf_counter() - t0
                    line = pair_line(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], pitch, w["cv"])
                n_meas += 1
                n_pk += int(row1.get("_peaks_checked", 0))
                n_pk_ok += int(row1.get("_peaks_equal", 0))
                if "_st_largest_spline_minus_computed" in row1:
                    stack_err.append(row1["_st_largest_spline_minus_computed"])
                    stack_err_scipy.append(row1["_st_largest_mine_minus_scipy"])
                    stack_gain.append(row1["_st_polish_gain_[static,oblique,free]"])
                    stack_more.append(row1["_st_gain_of_one_more_polish_[static,oblique,free]"])
                D.derive({**row1, **row2, "pitch_um": pitch})  # must not raise on a real row
                for k in compare:
                    if c.get(k) is not None:
                        n_val += 1
                        same = row2.get("arm_" + k) == c[k]
                        n_val_ok += int(same)
                        if not same and len(bad) < 8:
                            bad.append([k, parent, family, pitch, cell, label, d_lbl, c[k], row2.get("arm_" + k)])
                n_ratio_seen += int(c.get("drop1_lagc_ratio") is not None)
                if c.get("pl_d_norm_vx") is not None:
                    n_line += 1
                    ok = line["d_norm_vx"] == c["pl_d_norm_vx"] and line["g_norm_um_per_vx"] == c["pl_g_norm_um_per_vx"]
                    n_line_ok += int(ok)
                    if not ok and len(bad) < 8:
                        bad.append(["line", parent, family, pitch, cell, label, d_lbl, c["pl_d_norm_vx"], c["pl_g_norm_um_per_vx"], line])
    claim("1a. my composition gives the builder's volume on every seen scene tried (digest of the committed row)", n_vol == n_vol_ok and n_vol > 0, {"scene_directions": n_vol, "equal": n_vol_ok})
    claim("1b. surfaces, masks and the direct proposal as I make them give the committed observation digest", n_obs == n_obs_ok, {"observations": n_obs, "equal": n_obs_ok})
    claim("1c. the arm with two surrogates and the anchor-stage policy returns the committed statistics wherever the committed row holds one", n_val == n_val_ok and n_ratio_seen > 0,
          {"values_compared": n_val, "equal": n_val_ok, "rows_with_a_committed_first_ratio": n_ratio_seen})
    claim("1d. the four-pair line from my own stations and peak finder equals the arm's committed line to four decimals", n_line == n_line_ok and n_line > 0, {"lines_compared": n_line, "equal": n_line_ok})
    claim("1e. my copy of the arm's peak finder returns the arm's lag, correlation, edge flag and second peak exactly", n_pk == n_pk_ok and n_pk > 0, {"peaks_compared": n_pk, "equal": n_pk_ok})
    claim("1f. the stack: my reading of the spline equals scipy's own to 1e-9; the spline is off from the computed correlations by under 0.05 at its maxima, which is why the three reported values are computed correlations",
          len(stack_err) > 0 and max(stack_err_scipy) < 1e-9 and max(stack_err) < 0.05,
          {"scene_directions": len(stack_err), "largest_mine_minus_scipy": max(stack_err_scipy) if stack_err_scipy else None, "largest_spline_minus_computed": max(stack_err) if stack_err else None,
           "median_spline_minus_computed": float(np.median(stack_err)) if stack_err else None,
           "reported_minus_spline_[static,oblique,free]_median": [float(v) for v in np.median(np.array(stack_gain), axis=0)] if stack_gain else None})
    claim("1g. the stack's three maxima are converged: a second, longer polish from each reported solution gains under 0.0002",
          len(stack_more) > 0 and float(np.max(np.array(stack_more))) < 2e-4,
          {"scene_directions": len(stack_more), "largest_gain_[static,oblique,free]": [float(v) for v in np.max(np.array(stack_more), axis=0)] if stack_more else None,
           "median_gain_[static,oblique,free]": [float(v) for v in np.median(np.array(stack_more), axis=0)] if stack_more else None})
    detail["first_mismatches"] = bad
    detail["seconds_per_scene_direction_seen_slots"] = {"build_and_proposal": round(t_build / n_meas, 3), "station_lags_and_stacks": round(t_t1 / n_meas, 3), "arm": round(t_t2 / n_meas, 3), "measured": n_meas}

    # 2. planted scenes without noise, from the textures of a seen slot: do the statistics mean what the freeze says they mean?
    prow = sched[43]
    fam, pitch = "F4_bandpass_warped", 9.362
    planted: dict[str, Any] = {}
    specs = {"oblique_structure_only_slope2_along": dict(lower_upper="unrelated", share=1.0, c_slope=2.0, c_dir="along", tilt_slope=0.0, tilt_dir="along"),
             "oblique_alone_share50_slope2_along": dict(lower_upper="unrelated", share=0.5, c_slope=2.0, c_dir="along", tilt_slope=0.0, tilt_dir="along"),
             "shift_alone_18": dict(lower_upper="shift18", share=0.0, c_slope=0.0, c_dir="along", tilt_slope=0.0, tilt_dir="along"),
             "tilted_shift_slope1_along": dict(lower_upper="shift18", share=0.0, c_slope=0.0, c_dir="along", tilt_slope=1.0, tilt_dir="along"),
             "shift_on_oblique_share50_slope2_across": dict(lower_upper="shift18", share=0.5, c_slope=2.0, c_dir="across", tilt_slope=0.0, tilt_dir="along")}
    with accel.enable_round10_fast_hotpaths(backend=BACKEND):
        for name, spec in specs.items():
            w = seen_scene(prow, fam, pitch, 14, spec, noise=False)
            for d_lbl in ("A_to_B", "B_to_A"):
                pd = w["pairs"][d_lbl]
                sgn = -1.0 if pd["rev"] else 1.0
                r = tier1(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], pitch, w["cv"])
                dd = D.derive({**r, "pitch_um": pitch})
                e_shift, drift = sgn * w["dv_uv"], sgn * w["drift_uv"]
                dn = float(np.hypot(*drift))
                e_drift = drift / dn if dn > 0 else e_shift
                Lx, Wa, Wb, Mx = D.lags(r, "x"), D.lags(r, "wa"), D.lags(r, "wb"), D.lags(r, "dx")
                planted[f"{name}_{d_lbl}"] = {
                    "plane_slope_along_drift_um_per_vx": rnd(dd["pl25_g_u"] * e_drift[0] + dd["pl25_g_v"] * e_drift[1]), "plane_intercept_um": rnd(dd["pl25_d0_um"]), "plane_intercept_along_shift_um": rnd(dd["pl25_d0_u"] * e_shift[0] + dd["pl25_d0_v"] * e_shift[1]),
                    "plane_rms_um": rnd(dd["pl25_rms_um"]), "zero_separation_share": rnd(dd["zs25"]), "largest_distance_of_a_cross_lag_from_18_along_shift_um": rnd(float(np.max(np.hypot(*(Lx - 18.0 * e_shift).T)))),
                    "within_a_lag_at_3p75_along_drift_um": rnd(float(Wa[3] @ e_drift)), "within_b_lag_at_3p75_along_drift_um": rnd(float(Wb[3] @ e_drift)), "within_coherence_3p75": rnd(dd["w_coherence_375"]), "dilution": rnd(dd["dilution"]),
                    "differenced_lag_outermost_along_drift_um": rnd(float(Mx[15] @ e_drift)), "differenced_lag_outermost_along_shift_um": rnd(float(Mx[15] @ e_shift)), "differenced_corr_outermost": rnd(dd["dx_corr_44"]),
                    "stack_static_p": r["st_static_p"], "stack_oblique_p": r["st_obl_p"], "stack_free_p": r["st_free_p"], "stack_static_lag_um": [r["st_static_u"], r["st_static_v"]],
                    "stack_static_lag_distance_from_18_along_shift_um": rnd(float(np.hypot(r["st_static_u"] - 18.0 * e_shift[0], r["st_static_v"] - 18.0 * e_shift[1]))),
                    "stack_oblique_slope_along_drift_um_per_vx": rnd(r["st_obl_gu"] * e_drift[0] + r["st_obl_gv"] * e_drift[1]),
                    "stack_free_intercept_distance_from_18_along_shift_um": rnd(float(np.hypot(r["st_free_d0u"] - 18.0 * e_shift[0], r["st_free_d0v"] - 18.0 * e_shift[1]))),
                    "stack_free_intercept_um": rnd(float(np.hypot(r["st_free_d0u"], r["st_free_d0v"]))), "stack_free_slope_along_drift_um_per_vx": rnd(r["st_free_gu"] * e_drift[0] + r["st_free_gv"] * e_drift[1]),
                    "stack5_static_p": r["sd_static_p"], "stack5_oblique_p": r["sd_obl_p"], "stack5_free_p": r["sd_free_p"], "sep_00_vx": r["sep_00_vx"], "built_drift_um_per_vx": rnd(dn)}
    detail["planted_without_noise"] = planted
    ob = [planted[f"oblique_structure_only_slope2_along_{d}"] for d in ("A_to_B", "B_to_A")]
    ob50 = [planted[f"oblique_alone_share50_slope2_along_{d}"] for d in ("A_to_B", "B_to_A")]
    sh = [planted[f"shift_alone_18_{d}"] for d in ("A_to_B", "B_to_A")]
    ti = [planted[f"tilted_shift_slope1_along_{d}"] for d in ("A_to_B", "B_to_A")]
    so = [planted[f"shift_on_oblique_share50_slope2_across_{d}"] for d in ("A_to_B", "B_to_A")]
    claim("2a. the oblique structure by itself, without sheet textures and without noise: the 25-pair plane gives the built slope within 5 % and leaves under 0.1 voxel at zero separation",
          all(0.95 <= o["plane_slope_along_drift_um_per_vx"] / 2.0 <= 1.05 and o["plane_intercept_um"] / pitch < 0.1 for o in ob), [{k: o[k] for k in ("plane_slope_along_drift_um_per_vx", "plane_intercept_um", "plane_rms_um", "zero_separation_share")} for o in ob])
    claim("2b. oblique structure at a share of 0.50 beside unrelated sheet textures, without noise: the differenced fields give the lag of the moving part at the middle separation within 5 %, although the plane of the plain lags is bent by the sheet textures",
          all(abs(o["differenced_lag_outermost_along_drift_um"] / (2.0 * (o["sep_00_vx"] + 3.75)) - 1.0) < 0.05 for o in ob50),
          [{k: o[k] for k in ("differenced_lag_outermost_along_drift_um", "differenced_corr_outermost", "plane_slope_along_drift_um_per_vx", "plane_intercept_um", "dilution")} for o in ob50])
    claim("2c. planted real shift without noise: every cross-sheet lag within 1 um of the shift, a zero-separation share of 0.9 to 1.1, and under 0.5 um of lag within a side",
          all(s["largest_distance_of_a_cross_lag_from_18_along_shift_um"] < 1.0 and 0.9 <= s["zero_separation_share"] <= 1.1 and abs(s["within_a_lag_at_3p75_along_drift_um"]) < 0.5 and abs(s["within_b_lag_at_3p75_along_drift_um"]) < 0.5 for s in sh),
          [{k: s[k] for k in ("largest_distance_of_a_cross_lag_from_18_along_shift_um", "zero_separation_share", "within_a_lag_at_3p75_along_drift_um", "within_b_lag_at_3p75_along_drift_um")} for s in sh])
    claim("2d. planted tilted shift without noise: plane slope within 15 % of the tilt, intercept along the shift within 2 um of 18, within-side lags of -3.75 and +3.75 um within 0.6 um, dilution 0.85 to 1.15",
          all(0.85 <= t["plane_slope_along_drift_um_per_vx"] <= 1.15 and abs(t["plane_intercept_along_shift_um"] - 18.0) < 2.0 and abs(t["within_a_lag_at_3p75_along_drift_um"] + 3.75) < 0.6 and abs(t["within_b_lag_at_3p75_along_drift_um"] - 3.75) < 0.6
              and 0.85 <= t["dilution"] <= 1.15 for t in ti),
          [{k: t[k] for k in ("plane_slope_along_drift_um_per_vx", "plane_intercept_along_shift_um", "within_a_lag_at_3p75_along_drift_um", "within_b_lag_at_3p75_along_drift_um", "dilution")} for t in ti])
    claim("2e. the stack on planted scenes without noise: the real shift is found by the static model within 1 um and beats the oblique model; the oblique structure by itself is found by the oblique model within 5 % of its slope and beats the static model; "
          "the tilted shift is found by the free model within 2 um and 15 %, which beats both",
          all(s["stack_static_lag_distance_from_18_along_shift_um"] < 1.0 and s["stack_static_p"] > s["stack_oblique_p"] for s in sh)
          and all(0.95 <= o["stack_oblique_slope_along_drift_um_per_vx"] / 2.0 <= 1.05 and o["stack_oblique_p"] > o["stack_static_p"] for o in ob)
          and all(t["stack_free_intercept_distance_from_18_along_shift_um"] < 2.0 and 0.85 <= t["stack_free_slope_along_drift_um_per_vx"] <= 1.15 and t["stack_free_p"] > max(t["stack_static_p"], t["stack_oblique_p"]) for t in ti),
          {"shift": [[s["stack_static_p"], s["stack_oblique_p"], s["stack_free_p"]] for s in sh], "oblique_only": [[o["stack_static_p"], o["stack_oblique_p"], o["stack_free_p"]] for o in ob],
           "oblique_share50": [[o["stack_static_p"], o["stack_oblique_p"], o["stack_free_p"]] for o in ob50],
           "tilted": [[t["stack_static_p"], t["stack_oblique_p"], t["stack_free_p"]] for t in ti], "shift_on_oblique_across": [[s["stack_static_p"], s["stack_oblique_p"], s["stack_free_p"]] for s in so]})

    # 3. the helper's seen test world (Weaver's unit test): the whole path of a helper scene
    t0 = time.perf_counter()
    obs = v2b.materialize_shift_on_oblique_observations(sched[0], "F4_bandpass_warped", 8.640, root_ns=ROOT, experiment_ns=WEAVER_TEST_NS, common_shares=(0.50,), oblique_slopes_um_per_vx=(1.0,), oblique_directions=("along", "across"))
    t_helper = time.perf_counter() - t0
    ok_tuple = all(o.entropy_tuple == [1069600, 10696199, 0, 1200] for o in obs) and len(obs) == 12
    cv = r10_5.load_coscientist_verifier_readonly()
    jd = jump_direction(ROOT, WEAVER_TEST_NS, 0, v2b.FAMILY_INDEX_V2["F4_bandpass_warped"])
    hrows = []
    ok_dir = True
    with accel.enable_round10_fast_hotpaths(backend=BACKEND):
        for o in obs:
            if o.subcase_label.endswith("_res0"):
                sgn = -1.0 if o.direction == "B_to_A" else 1.0
                ok_dir &= bool(np.allclose(np.asarray(o.proposal.trans_um, dtype=np.float64), sgn * 18.0 * jd["dv_uv"], atol=1e-12))
                t0 = time.perf_counter()
                r = tier1(o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, 8.640, cv)
                t1 = time.perf_counter()
                r.update(tier2(o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal, o.buffered_src_mask, o.buffered_dst_mask, int(o.surrogate_seed)))
                dd = D.derive({**r, "pitch_um": 8.640})
                hrows.append({"label": o.subcase_label, "direction": o.direction, "seconds_station_lags": round(t1 - t0, 3), "seconds_arm": round(time.perf_counter() - t1, 3), "arm_reason": r["arm_exp1010_psdfb_reason"],
                              "anchor_stage": r["arm_anchor_stage"], "first_ratio": r["arm_drop1_lagc_ratio"], "second_ratio": r["arm_drop2_lagc_ratio"], "plane_intercept_vx": rnd(dd["pl25_d0_vx"]), "plane_slope": rnd(dd["pl25_g_um_per_vx"]),
                              "zero_separation_share": rnd(dd["zs25"]), "stack": [r["st_static_p"], r["st_obl_p"], r["st_free_p"]]})
    detail["helper_seen_test_world"] = {"seconds_to_build_two_scenes": round(t_helper, 2), "rows": hrows}
    claim("3. the helper's seen test world builds with the tuple of Weaver's unit test, its true proposal is 18 um along the jump direction as I read it from the parent block, and it passes through both tiers",
          ok_tuple and ok_dir and len(hrows) == 4, {"observations": len(obs), "measured": len(hrows)})

    # 4. scene list and streams: no two scenes share a stream, none meets the builder's own codes, none is a reserved value
    sl = scene_list()
    codes = set()
    for fam_idx in range(3):
        for pi in range(2):
            for sc in sl:
                codes.add(composed_code(fam_idx, sc["m"], pi) if sc["builder"] == "composed" else 1000 * fam_idx + helper_offset(sc["h"]) + pi)
    builder_codes = {1000 * f + 10 * c + pi for f in range(4) for c in range(20) for pi in range(2)} | {9000 + f for f in range(4)}
    claim("4. 86 scenes x 3 families x 2 pitches have 516 distinct stream codes, none of them a code of the builder's cells or parent blocks, none reserved; helper offsets lie in 200 to 989",
          len(codes) == 516 and not (codes & builder_codes) and not (codes & set(RESERVED)) and all(200 <= helper_offset(sc["h"]) <= 989 for sc in sl if sc["builder"] == "helper"),
          {"codes": len(codes), "smallest": min(codes), "largest": max(codes), "parents": parents_of_the_study()})

    out = {"what": "Note 017, step 3: self-test of the Part D script on seen worlds (slots of 1069700|10697005 with committed rows, also without their noise and rearranged; the world of Weaver's unit test of the helper under 1069600|10696199). "
                   "No world of 1069600|10696123 is built. 0.00 CU.",
           "started_utc": started, "claims": claims, "all_claims_hold": bool(all(c["holds"] for c in claims)), "detail": detail, "script_sha256": file_sha(Path(__file__)), "derive_sha256": file_sha(HERE / "n17_partd_derive.py"), "written_utc": utc()}
    write_json(HERE / f"{STEM}_selftest.json", out)
    print("all claims hold:", out["all_claims_hold"])
    print(json.dumps(detail, indent=1, default=_default)[:6000])


REHEARSAL_COMPOSED = (10, "F4_bandpass_warped", 9.362)  # a seen slot of 1069700|10697005; its stream of cell 14 serves every composed scene
REHEARSAL_HELPER = (0, "F4_bandpass_warped", 8.64, 200)  # the world of the helper's unit test: [1069600, 10696199, 0, 1200]


def part_rehearsal() -> None:
    """All 86 scenes, both directions, through the code of a unit (`build_scene`, `one_row`), on SEEN textures and noise: the composed
    scenes on the stream of cell 14 of one seen slot of 1069700|10697005, the helper's scenes on the one world of the helper's unit
    test (1069600|10696199).  Nothing new is drawn.  It tests that every kind of scene passes through both tiers, the table writer and
    the derived statistics, and it is a look at the kinds the preview does not hold; the scenes of one stream share textures and noise."""
    import gaal_probe_common as G
    import n13_stage3a as S
    import n17_partd_derive as D
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    sched = v2b.build_validation_schedule_v2_schedule_b()
    c_parent, c_family, c_pitch = REHEARSAL_COMPOSED
    h_parent, h_family, h_pitch, h_offset = REHEARSAL_HELPER
    seen_code = 1000 * v2b.FAMILY_INDEX_V2[c_family] + 10 * 14 + v2b.PITCHES_UM_V2.index(c_pitch)
    h_code = 1000 * v2b.FAMILY_INDEX_V2[h_family] + h_offset + v2b.PITCHES_UM_V2.index(h_pitch)
    keep = ("x_usable", "pl25_d0_um", "pl25_d0_vx", "d5_d0_vx", "pl25_g_um_per_vx", "pl25_asym_um_per_vx", "pl25_rms_um", "zs25", "w_drift_um_per_vx", "dilution", "drift_excess_um_per_vx", "w_coherence_375",
            "dx_corr_44", "dx_h_um_per_vx", "dx_e_um", "hx_spread_22_um", "st_dint", "st_dslope", "st_sv", "st_free_p", "st_free_d0_vx", "sd_dint", "r1", "r2", "arm_line_d_vx", "arm_lagc_um", "arm_anchor_stage",
            "arm_all_gates_before_the_null_passed", "arm_gate_at_least_one_voxel")
    raw: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    resolved_all: set[str] = set()
    for sc in scene_list():
        if sc["builder"] == "composed":
            prow, family, pitch = sched[c_parent], c_family, c_pitch
            ds = build_scene(prow, family, pitch, sc, SEEN_ROOT, SEEN_NS, seen_code=seen_code)
            want = [SEEN_ROOT, SEEN_NS, c_parent, seen_code]
        else:
            prow, family, pitch = sched[h_parent], h_family, h_pitch
            ds = build_scene(prow, family, pitch, sc, ROOT, WEAVER_TEST_NS, seen_offset=h_offset)
            want = [ROOT, WEAVER_TEST_NS, h_parent, h_code]
        with accel.enable_round10_fast_hotpaths(backend=BACKEND) as resolved:
            resolved_all.add(str(resolved))
            for d in ds:
                assert [int(v) for v in d["entropy_tuple"]] == want, d["entropy_tuple"]
                row, _, _ = one_row(prow, family, pitch, sc, "seen", d, resolved)
                raw.append(row)
                dd = D.derive(row)
                L = D.lags(row, "x")
                es, eg = np.asarray(d["exp_shift_uv"], dtype=np.float64), np.asarray(d["exp_drift_uv_per_vx"], dtype=np.float64)
                unit_s = es / np.hypot(*es) if np.hypot(*es) > 0 else None
                unit_g = eg / np.hypot(*eg) if np.hypot(*eg) > 0 else None
                rows.append({"scene": int(sc["scene"]), "kind": sc["kind"], "share": sc["share"], "slope": sc["slope"], "odir": sc["odir"] or "none", "shift_um": sc["shift_um"], "direction": d["direction"],
                             "proposal": d["proposal"], "lag00_along_shift_um": None if unit_s is None else rnd(float(L[0] @ unit_s), 3), "lag44_along_shift_um": None if unit_s is None else rnd(float(L[24] @ unit_s), 3),
                             "lag00_along_drift_um": None if unit_g is None else rnd(float(L[0] @ unit_g), 3), "lag44_along_drift_um": None if unit_g is None else rnd(float(L[24] @ unit_g), 3),
                             "arm_reason": row.get("arm_exp1010_psdfb_reason"), **{k: (rnd(dd[k], 6) if isinstance(dd[k], float) else dd[k]) for k in keep}})
        del ds
    # the rows through the table writer and back, as `tables` does it (in a working file that is not a result)
    tmp_csv, tmp_schema = HERE / "_partd_rehearsal_rows.csv", HERE / "_partd_rehearsal_rows_schema.json"
    S.write_table(raw, tmp_csv, tmp_schema)
    back = S.read_table(tmp_csv, tmp_schema)
    same_derived = sum(1 for a, b in zip(raw, back) if json.dumps(D.derive(a), sort_keys=True) == json.dumps(D.derive(b), sort_keys=True))
    tuples = sorted({(r["root"], r["namespace"], r["parent_idx"], r["stream_code"]) for r in raw})
    ok = bool(len(raw) == 2 * len(scene_list()) and resolved_all == {MUST_RESOLVE_TO} and same_derived == len(raw) and not any(r.get("arm_evaluator_exception") for r in raw)
              and tuples == sorted([(SEEN_ROOT, SEEN_NS, c_parent, seen_code), (ROOT, WEAVER_TEST_NS, h_parent, h_code)]))
    out = {"what": "Note 017, step 3: dress rehearsal of the Part D unit code on SEEN worlds, run before the freeze. Composed scenes: the stream of cell 14 of the seen slot (10, F4, 9.362) of 1069700|10697005; "
                   "helper scenes: the world of the helper's unit test, tuple [1069600, 10696199, 0, 1200]. Every scene of a stream shares its textures and noise: these rows are a test of the code and a look, "
                   "not draws. No cut-point is taken from this file. 0.00 CU.",
           "all_86_scenes_passed_through_both_tiers_in_both_directions": ok, "scene_directions": len(raw), "kinds": sorted({r["kind"] for r in raw}), "resolved_backend": sorted(resolved_all),
           "entropy_tuples_used_[root,namespace,parent,stream code]": [list(t) for t in tuples], "rows_whose_arm_raised": sum(1 for r in raw if r.get("arm_evaluator_exception")),
           "rows_without_a_full_stack": sum(1 for r in raw if r.get("st_free_p") is None), "columns_of_a_row": len(raw[0]),
           "rows_whose_derived_statistics_survive_the_table_writer_and_reader": same_derived,
           "seconds": round(time.perf_counter() - t0, 1), "seconds_per_scene_direction": round((time.perf_counter() - t0) / max(1, len(raw)), 3), "rows": rows,
           "script_sha256": file_sha(Path(__file__)), "derive_sha256": file_sha(HERE / "n17_partd_derive.py"), "written_utc": utc()}
    write_json(HERE / f"{STEM}_rehearsal.json", out)
    print("all 86 scenes passed through both tiers in both directions:", ok, "| scene-directions", len(raw), "| derived statistics equal after the table round trip", same_derived, "| seconds", out["seconds"])


def part_preview() -> None:
    """Seen slots of 1069700|10697005 and rearrangements of their textures and noise: what the statistics look like, read before the predictions are written."""
    import gaal_probe_common as G
    import n17_partd_derive as D
    from vesuvius_lab import round10_11_v2_builder as v2b
    from vesuvius_lab import round10_registration_accel as accel

    G.assert_governed_runtime()
    sched = v2b.build_validation_schedule_v2_schedule_b()
    slots = ((0, "F3_voronoi_cellular", 8.64), (10, "F4_bandpass_warped", 9.362), (19, "F6_low_snr_faint", 8.64), (35, "F4_bandpass_warped", 8.64), (41, "F6_low_snr_faint", 9.362), (58, "F3_voronoi_cellular", 9.362),
             (43, "F4_bandpass_warped", 9.362), (4, "F4_bandpass_warped", 9.362))  # the last two hold the false SUPPORTs and near-misses of Note 015: regression slots
    specs: list[tuple[str, dict[str, Any]]] = [("K0_unrelated", dict(lower_upper="unrelated", share=0.0, c_slope=0.0, c_dir="along", tilt_slope=0.0, tilt_dir="along", proposal="zero")),
                                              ("K6_static_common_alone_sh50", dict(lower_upper="unrelated", share=0.5, c_slope=0.0, c_dir="along", tilt_slope=0.0, tilt_dir="along", proposal="zero")),
                                              ("K2_shift_alone", dict(lower_upper="shift18", share=0.0, c_slope=0.0, c_dir="along", tilt_slope=0.0, tilt_dir="along", proposal="shift")),
                                              ("K3_shift_beside_static_common", dict(lower_upper="shift18", share=0.35, c_slope=0.0, c_dir="along", tilt_slope=0.0, tilt_dir="along", proposal="shift"))]
    for sh in (0.5, 0.8):
        for sl in (1.0, 2.0, 3.0):
            specs.append((f"K1_oblique_alone_sh{int(100 * sh)}_s{sl:g}_along", dict(lower_upper="unrelated", share=sh, share_static=round(1.0 - sh, 2), c_slope=sl, c_dir="along", tilt_slope=0.0, tilt_dir="along", proposal="extrap")))
    for od in ("along", "across"):
        for sl in (1.0, 2.0, 3.0):
            specs.append((f"K4_shift_on_oblique_sh50_s{sl:g}_{od}", dict(lower_upper="shift18", share=0.5, c_slope=sl, c_dir=od, tilt_slope=0.0, tilt_dir="along", proposal="shift")))
    for od in ("along", "across"):
        for sl in (1.0, 3.0):
            specs.append((f"K5_tilted_shift_s{sl:g}_{od}", dict(lower_upper="shift18", share=0.0, c_slope=0.0, c_dir="along", tilt_slope=sl, tilt_dir=od, proposal="shift")))
    keep = ("x_usable", "x_lag00_um", "x_corr00", "pl25_d0_vx", "pl25_g_um_per_vx", "pl25_rms_um", "zs25", "d5_d0_vx", "zs5", "w_drift_um_per_vx", "w_coherence_375", "dilution", "drift_excess_um_per_vx", "dx_corr_44", "dx_h_um_per_vx", "dx_e_um",
            "hx_spread_22_um", "st_dint", "st_dslope", "st_sv", "st_free_p", "st_free_d0_vx", "st_free_g_um_per_vx", "sd_dint", "sd_sv", "r1", "r2", "r_max", "r_min", "arm_line_d_vx", "arm_lagc_um", "arm_anchor_stage", "arm_all_gates_before_the_null_passed")
    rows = []
    t0 = time.perf_counter()
    for parent, family, pitch in slots:
        prow = sched[parent]
        for name, spec in specs:
            w = seen_scene(prow, family, pitch, 14, spec)
            with accel.enable_round10_fast_hotpaths(backend=BACKEND):
                for d_lbl in ("A_to_B", "B_to_A"):
                    pd = w["pairs"][d_lbl]
                    prop, ma, mb = direct_proposal(w["cv"], pd, d_lbl, w["p_uv"])
                    r = tier1(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], pitch, w["cv"])
                    r.update(tier2(pd["vs"], pd["sa0"], pd["sb0"], pd["tgt"], prop, ma, mb, w["surrogate_seed"]))
                    dd = D.derive({**r, "pitch_um": pitch})
                    rows.append({"parent_idx": parent, "family": family, "pitch_um": pitch, "lattice_position": prow["lattice_position"], "noise_model": prow["noise_model"], "scene": name, "kind": name.split("_")[0], "direction": d_lbl,
                                 **{k: (rnd(dd[k], 6) if isinstance(dd[k], float) else dd[k]) for k in keep}})
        print(f"{utc()} slot {parent} {family} {pitch} done, {round(time.perf_counter() - t0, 1)} s so far", flush=True)
    summary: dict[str, Any] = {}
    for name, _ in specs:
        sub = [r for r in rows if r["scene"] == name]
        summary[name] = {"scene_directions": len(sub)}
        for k in keep:
            vals = [r[k] for r in sub if isinstance(r[k], (int, float)) and not isinstance(r[k], bool)]
            if k.startswith("arm_a"):
                summary[name][k] = sum(1 for r in sub if r[k])
            elif vals:
                summary[name][k] = [rnd(float(np.min(vals)), 3), rnd(float(np.median(vals)), 3), rnd(float(np.max(vals)), 3), len(vals)]
    out = {"what": "Note 017, step 3: a look at the Part D statistics on SEEN worlds, taken before the predictions of the freeze were written. Eight slots of 1069700|10697005 (the stream of cell 14; the last two are the slots of Note 015's false SUPPORTs and near-misses): the eight oblique scenes are as the stage "
                   "built them; the other scenes rearrange the same textures and the same noise volume, and draw nothing. One slot's scenes share textures and noise, so they are not independent draws. No cut-point is taken from this file. 0.00 CU.",
           "slots": [list(s) for s in slots], "per_scene_[min,median,max,n]": summary, "rows": rows, "seconds": round(time.perf_counter() - t0, 1), "script_sha256": file_sha(Path(__file__)), "derive_sha256": file_sha(HERE / "n17_partd_derive.py"),
           "written_utc": utc()}
    write_json(HERE / f"{STEM}_seen_preview.json", out)
    for name, _ in specs:
        s = summary[name]
        print(name, "|", " ".join(f"{k}={s.get(k)}" for k in ("pl25_d0_vx", "d5_d0_vx", "st_free_d0_vx", "pl25_g_um_per_vx", "zs25", "dilution", "drift_excess_um_per_vx", "w_coherence_375", "dx_corr_44", "st_dint", "st_sv", "r1", "r2", "arm_line_d_vx")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("selftest", "preview", "rehearsal", "freeze", "run", "tables"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--half", choices=("H1", "H2"), default="H1")
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    if a.workers > 7:
        raise SystemExit("at most 7 workers on this machine")
    if a.part == "selftest":
        part_selftest()
    elif a.part == "preview":
        part_preview()
    elif a.part == "rehearsal":
        part_rehearsal()
    elif a.part == "freeze":
        import n17_partd_freeze as F

        F.main()
    elif a.part == "run":
        part_run(a.workers, a.reverse)
    else:
        part_tables(a.half)


if __name__ == "__main__":
    main()
