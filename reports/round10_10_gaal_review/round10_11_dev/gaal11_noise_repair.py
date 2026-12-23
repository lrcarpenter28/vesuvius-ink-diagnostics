"""Round 10.11 dev prototype: a LATTICE-POSITION-INVARIANT noise estimate for `exp1010` (`0.00 CU`).

THE DEFECT (first-round finding, confirmed by Weaver in Note 005 section 2)
`_estimate_defensible_3d_nuisances_v108` first estimates the voxel noise variance from a second difference
along the normal and divides by the exact trilinear stencil factor.  That value is right.  It then measures
the lateral lag-1 correlation `r_lat1` of that second difference and, when `r_lat1 > 0.25`, treats it as
intrinsic noise correlation and divides the variance by `1 - (4/3) r + (1/3) r^4`.  When chart samples fall
half-way between voxel centres, neighbouring samples SHARE voxels, so perfectly white voxel noise shows
`r_lat1 ~ 0.5` and the estimate is inflated `~2.8x`.  The Station-1 filter then compares the local variance
of the SAMPLES (whose white-noise variance has fallen up to `4x` through that same interpolation) with
`1.35 x` this inflated VOXEL-level figure, and removes almost every landmark.

NOISE MODEL (the one the committed formula already implies)
Voxel noise with correlation `rho^(d^2)` at voxel distance `d`: isotropic, Gaussian-shaped, `rho = 0` is white
noise.  For a second difference taken on three voxel planes this gives exactly the committed attenuation
`1 - (4/3) rho + (1/3) rho^4`.  Everything below is that same model, carried through the trilinear stencils.

TWO CANDIDATE REPAIRS

  MINIMAL (`N1N2`): changes nothing, bit for bit, when every sample sits on a voxel column.

    N1  stencil-aware noise estimate.
        (a) The lateral correlation that the stencils themselves produce is computed exactly from the
            stencil weights as a function of `rho`; the measured `r_lat1` is inverted through that curve
            to the voxel-level `rho_hat`.  White noise half-way between voxels gives `rho_hat ~ 0`.
        (b) The COMMITTED `0.25` activation and the COMMITTED attenuation are applied to `rho_hat` instead
            of to `r_lat1`.
        (c) The stencil factor (computed by the committed code for white noise) is corrected for the
            lateral part of the correlation, `L(0) / L(rho_hat)`, where `L` is the noise variance of the
            stencil relative to the same stencil collapsed onto one voxel column.  Without (c) a
            correlated field still reads `1.3 - 2x` larger half-way between voxels.
        On a voxel column the curve in (a) is the identity and `L = 1`, so (a)-(c) change nothing.
    N2  Station-1 floor in sample units, lateral part only.  The local-variance floor of the ray filter is
        multiplied by the factor `L` of that station's own stencil (white noise half-way between voxels in
        both directions: `0.25`).  On a voxel column the factor is exactly `1`.

  CONSISTENT (`NX`): the same noise model applied exactly; it DOES change on-lattice numbers.

        estimate   `Var(d2) / S(rho_hat)` with `S` the exact variance factor of the second-difference
                   stencil under the model (no threshold, no jump, no special case for voxel planes);
        floor      the Station-1 floor is multiplied by the exact variance factor of that station's samples
                   (lateral AND normal interpolation), so that the gate reads "local variance of the
                   samples >= 1.35 x noise variance of the samples" at every position.

NOT TOUCHED BY EITHER (listed for Weaver)
  * the isotropy assumption itself (a LATERAL correlation corrects a difference taken along the NORMAL):
    noise correlated along the normal only is invisible to the estimator at any lattice position;
  * the other consumers of `bg_var` (trough test, demixed-layer SNR gate, the anchor's noise subtraction,
    the axis audit), each of which compares a differently filtered field with the same scalar;
  * in `N1N2` only: the jump of the committed correction at `0.25`, and the fact that the committed
    attenuation is exact only when the three samples of the second difference sit on voxel planes.

Nothing in the repository is modified: the estimator, the ray filter and the sampler are wrapped in-process.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np

import gaal11_common as C  # noqa: F401  (path setup)

import vesuvius_lab.round10_8_registration as R8
import vesuvius_lab.round10_10_registration as R10

SPEC_NOISE: dict[str, Any] = {
    "spec_id": "gaal_noise_repair_v3",
    "voxel_noise_correlation_model": "rho ** (squared voxel distance)  (isotropic, Gaussian-shaped; rho = 0 is white noise)",
    "rho_grid": "0 to 0.95 in steps of 0.025",
    "max_pixels_for_stencil_curves": 400,
    "max_pixels_for_station_factor": 2000,
    "identity_tolerance": 1e-9,
    "activation_threshold": "committed (0.25), applied to rho_hat",
    "attenuation_formula": "committed: max(1 - (4/3) rho + (1/3) rho^4, 0.08)",
    "modes": {
        "FROZEN": "committed pipeline, untouched",
        "N1": "stencil-aware noise estimate only",
        "N1N2": "N1 plus Station-1 floor in sample units (lateral part); identical to FROZEN on voxel columns",
        "NX": "exact estimate under the same model, no threshold, plus Station-1 floor in full sample units",
    },
}

_FROZEN_NUIS = R10._estimate_defensible_3d_nuisances_v108
_FROZEN_RAYFILT = R10._ray_filt_with_telemetry
_RHO_GRID = np.round(np.arange(0.0, 0.95 + 1e-9, 0.025), 6)
STATE: dict[str, Any] = {"mode": "FROZEN", "rho_hat": 0.0, "vol_shape": None, "stop_after_estimator": False}
DIAG: dict[str, Any] = {}
_SAMPLE_REGISTRY: dict[int, tuple] = {}


class StopAfterEstimator(Exception):
    """Raised by the wrapped estimator in estimator-only sweeps, after its diagnostics are recorded."""


def _coords(ids: np.ndarray, vol_shape: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nz, ny, nx = (int(v) for v in vol_shape)
    i = np.where(ids >= 0, ids, 0).astype(np.int64)
    return i // (ny * nx), (i // nx) % ny, i % nx


def _poly(d2: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Coefficients of `sum w * rho^(d2)` as a polynomial in `rho` (index = exponent)."""
    return np.bincount(d2.ravel(), weights=w.ravel(), minlength=int(d2.max()) + 1)


def _eval_poly(coef: np.ndarray, rho: Any) -> np.ndarray:
    m = np.arange(coef.size, dtype=np.float64)
    return np.array([float(np.sum(coef * np.power(float(r), m))) for r in np.atleast_1d(rho)])  # 0 ** 0 == 1


def _subsample(ys: np.ndarray, xs: np.ndarray, n_max: int) -> tuple[np.ndarray, np.ndarray]:
    if ys.size > n_max:
        step = max(1, ys.size // n_max)
        return ys[::step], xs[::step]
    return ys, xs


def _gather(ids_list: list, coef_list: list, ys: np.ndarray, xs: np.ndarray, vol_shape: tuple) -> tuple:
    ids = np.concatenate([i[ys, xs] for i in ids_list], axis=-1)
    c = np.concatenate([w[ys, xs] for w in coef_list], axis=-1).astype(np.float64)
    c = np.where(ids >= 0, c, 0.0)
    z, y, x = _coords(ids, vol_shape)
    return c, z, y, x


def stencil_curves(ids_list: list, coef_list: list, ok: np.ndarray, vol_shape: tuple, max_px: int = 400) -> Optional[dict[str, Any]]:
    """Exact second-order statistics of `sum_k coef_k x(voxel_k)` under the `rho^(d^2)` model, on `_RHO_GRID`:

      g_grid   lateral lag-1 correlation between column neighbours
      L_grid   noise variance relative to the same stencil collapsed onto one voxel column
      S_grid   noise variance per unit voxel variance
    """
    m_l1 = ok[:, :-1] & ok[:, 1:]
    ys, xs = np.where(m_l1)
    if ys.size < 32:
        return None
    ys, xs = _subsample(ys, xs, max_px)
    cp, zp, yp, xp = _gather(ids_list, coef_list, ys, xs, vol_shape)
    cq, zq, yq, xq = _gather(ids_list, coef_list, ys, xs + 1, vol_shape)

    def _dz2(za, zb) -> np.ndarray:
        return (za[:, :, None] - zb[:, None, :]) ** 2

    def _dl2(ya, xa, yb, xb) -> np.ndarray:
        return (ya[:, :, None] - yb[:, None, :]) ** 2 + (xa[:, :, None] - xb[:, None, :]) ** 2

    w_pq, w_pp, w_qq = cp[:, :, None] * cq[:, None, :], cp[:, :, None] * cp[:, None, :], cq[:, :, None] * cq[:, None, :]
    dz_pp, dl_pp = _dz2(zp, zp), _dl2(yp, xp, yp, xp)
    s_pq = _eval_poly(_poly(_dz2(zp, zq) + _dl2(yp, xp, yq, xq), w_pq), _RHO_GRID)
    s_pp = _eval_poly(_poly(dz_pp + dl_pp, w_pp), _RHO_GRID)
    s_qq = _eval_poly(_poly(_dz2(zq, zq) + _dl2(yq, xq, yq, xq), w_qq), _RHO_GRID)
    s_pp_col = _eval_poly(_poly(dz_pp, w_pp), _RHO_GRID)
    g = s_pq / np.sqrt(np.maximum(s_pp * s_qq, 1e-300))
    lat = s_pp / np.maximum(s_pp_col, 1e-300)
    return {"g_grid": g, "L_grid": lat, "S_grid": s_pp / float(ys.size), "n_px": int(ys.size)}


def invert_lateral_correlation(r_meas: float, g_grid: np.ndarray, tol: float = 1e-9) -> float:
    """Voxel-level correlation `rho_hat` whose stencil-implied lateral correlation equals `r_meas`."""
    if float(np.max(np.abs(g_grid - _RHO_GRID))) < tol:
        return float(r_meas)  # samples on voxel columns: the curve is the identity (committed behaviour, bit for bit)
    g_mono = np.maximum.accumulate(g_grid)
    if r_meas <= g_mono[0]:
        return 0.0
    return float(np.interp(r_meas, g_mono, _RHO_GRID))


def station_factors(ids: np.ndarray, wts: np.ndarray, mask: np.ndarray, vol_shape: tuple, rho: float, max_px: int = 2000) -> tuple[float, float]:
    """`(lateral, full)` noise variance factors of a station's samples under the model.

      lateral   relative to the same station sampled on voxel columns (same interpolation along the normal);
                exactly `1.0` when every sample sits on a voxel column
      full      relative to the voxel noise variance (lateral and normal interpolation)
    """
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 1.0, 1.0
    ys, xs = _subsample(ys, xs, max_px)
    c, z, y, x = _gather([ids], [wts], ys, xs, vol_shape)
    dz2 = (z[:, :, None] - z[:, None, :]) ** 2
    dl2 = (y[:, :, None] - y[:, None, :]) ** 2 + (x[:, :, None] - x[:, None, :]) ** 2
    ww = c[:, :, None] * c[:, None, :]
    num = float(_eval_poly(_poly(dz2 + dl2, ww), rho)[0])
    den = float(_eval_poly(_poly(dz2, ww), rho)[0])
    lat = num / den if den > 1e-300 else 1.0
    lat = 1.0 if abs(lat - 1.0) < float(SPEC_NOISE["identity_tolerance"]) else float(lat)
    return lat, float(num / float(ys.size))


def _atten(r: float) -> float:
    return max(1.0 - (4.0 / 3.0) * r + (1.0 / 3.0) * (r ** 4), 0.08)


def repaired_nuisance_estimator(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, *, n_hat_out_src_xyz=None, n_hat_out_dst_xyz=None):
    """Committed estimator with a stencil-aware lateral-correlation step (repair N1).

    The committed function is called first and its result is the starting point.  The arithmetic of its
    recalibration block is then replayed so that each intermediate is available, and the replay is checked
    against the committed `bg_var` before anything is changed.
    """
    res = _FROZEN_NUIS(vol_sampler, surface_src, surface_dst, fmask_src, fmask_dst, n_hat_out_src_xyz=n_hat_out_src_xyz, n_hat_out_dst_xyz=n_hat_out_dst_xyz)
    DIAG.clear()
    STATE["rho_hat"] = 0.0
    STATE["vol_shape"] = tuple(int(v) for v in vol_sampler["vol_shape_zyx"])
    DIAG["bg_var_committed"] = res.get("bg_var")
    DIAG["bg_source_committed"] = res.get("bg_source")
    if (not res.get("valid", False)) or res.get("bg_source") != "outward_slab_normal_d2_stencil_calibrated":
        if STATE["stop_after_estimator"]:
            raise StopAfterEstimator()
        return res
    pitch = float(vol_sampler["pitch_um"])
    sample_fn = vol_sampler["sample_fn"]
    vol_shape = STATE["vol_shape"]
    tol = float(SPEC_NOISE["identity_tolerance"])
    ms = np.asarray(fmask_src, dtype=bool) & surface_src.valid_mask & np.isfinite(surface_src.intensities)
    md = np.asarray(fmask_dst, dtype=bool) & surface_dst.valid_mask & np.isfinite(surface_dst.intensities)
    sides: list[dict[str, Any]] = []
    corrs: list[float] = []
    s6 = math.sqrt(6.0)
    for lbl, surf, mask, n_xyz in (("A", surface_src, ms, n_hat_out_src_xyz), ("B", surface_dst, md, n_hat_out_dst_xyz)):
        if n_xyz is None:
            continue
        n_u = np.asarray(n_xyz, dtype=np.float64)
        ok_n = mask & (np.linalg.norm(n_u, axis=-1) > 0.5)
        if int(np.count_nonzero(ok_n)) < 64:
            continue
        v0, o0, i0, w0 = sample_fn(lbl, surf.positions_um + (0.5 * pitch) * n_u, ok_n)
        v1, o1, i1, w1 = sample_fn(lbl, surf.positions_um + (1.5 * pitch) * n_u, ok_n)
        v2, o2, i2, w2 = sample_fn(lbl, surf.positions_um + (2.5 * pitch) * n_u, ok_n)
        ok3 = o0 & o1 & o2
        if int(np.count_nonzero(ok3)) < 64:
            continue
        d2 = (v0 - 2.0 * v1 + v2) / s6
        v_raw = float(np.var(d2[ok3]))
        fac = R8._d2_exact_stencil_var_factor(i0, w0, i1, w1, i2, w2, ok3)
        side: dict[str, Any] = {"cal": None, "r": None, "curves": None}
        if math.isfinite(v_raw) and fac > 1e-6:
            side["cal"] = v_raw / fac
        m_l1 = ok3[:, :-1] & ok3[:, 1:]
        if int(np.count_nonzero(m_l1)) >= 32 and v_raw > 1e-12:
            a0 = d2[:, :-1][m_l1] - float(np.mean(d2[:, :-1][m_l1]))
            a1 = d2[:, 1:][m_l1] - float(np.mean(d2[:, 1:][m_l1]))
            dn = math.sqrt(float(np.dot(a0, a0) * np.dot(a1, a1)))
            if dn > 1e-12:
                side["r"] = float(np.clip(np.dot(a0, a1) / dn, -0.5, 0.98))
                corrs.append(side["r"])
                side["curves"] = stencil_curves([i0, i1, i2], [w0 / s6, -2.0 * w1 / s6, w2 / s6], ok3, vol_shape, int(SPEC_NOISE["max_pixels_for_stencil_curves"]))
        sides.append(side)
    cal_vars = [s["cal"] for s in sides if s["cal"] is not None]
    if not cal_vars:
        if STATE["stop_after_estimator"]:
            raise StopAfterEstimator()
        return res
    bg_cal = float(np.median(cal_vars))

    # replay of the committed lateral step, checked against the committed output
    r_lat1 = float(np.clip(np.median(corrs), 0.0, 0.95)) if corrs else None
    replay = bg_cal / _atten(r_lat1) if (r_lat1 is not None and r_lat1 > 0.25) else bg_cal
    assert abs(replay - float(res["bg_var"])) <= 1e-12 * max(1.0, abs(float(res["bg_var"]))), "replay of the committed estimator does not match"

    # N1 (a): voxel-level correlation from the stencil-implied curve
    rhos = []
    for s in sides:
        if s["r"] is None:
            continue
        rhos.append(s["r"] if s["curves"] is None else invert_lateral_correlation(s["r"], s["curves"]["g_grid"], tol))
    rho_hat = float(np.clip(np.median(rhos), 0.0, 0.95)) if rhos else None

    def _lat_ratio(s: dict[str, Any], rho: float) -> float:
        """`L(0) / L(rho)` of one side's second-difference stencil; exactly 1 on voxel columns."""
        if s["curves"] is None:
            return 1.0
        lg = s["curves"]["L_grid"]
        if float(np.max(np.abs(lg - 1.0))) < tol:
            return 1.0
        return float(lg[0] / max(float(np.interp(rho, _RHO_GRID, lg)), 1e-12))

    def _estimate(rho: Optional[float], thresholded: bool) -> float:
        if rho is None:
            return bg_cal
        lat = float(np.median([s["cal"] * _lat_ratio(s, rho) for s in sides if s["cal"] is not None]))  # (c), exactly bg_cal on voxel columns
        return lat if (thresholded and rho <= 0.25) else lat / _atten(rho)  # (b)

    def _exact(rho: Optional[float]) -> float:
        if rho is None:
            return bg_cal
        vals = []
        for s in sides:
            if s["cal"] is None:
                continue
            if s["curves"] is None:
                vals.append(s["cal"])
            else:
                sg = s["curves"]["S_grid"]
                vals.append(s["cal"] * float(sg[0]) / max(float(np.interp(rho, _RHO_GRID, sg)), 1e-12))
        return float(np.median(vals))

    bg_new = _estimate(rho_hat, True)
    bg_exact = _exact(rho_hat)
    rho_eff = rho_hat if (rho_hat is not None and rho_hat > 0.25) else 0.0
    STATE["rho_hat"] = 0.0 if rho_hat is None else float(rho_hat)
    g0 = [float(s["curves"]["g_grid"][0]) for s in sides if s["curves"] is not None]
    l0 = [float(s["curves"]["L_grid"][0]) for s in sides if s["curves"] is not None]
    DIAG.update({
        "bg_var_stencil_calibrated": bg_cal,
        "r_lat1_measured": r_lat1,
        "r_lat1_expected_from_stencils_for_white_noise": None if not g0 else float(np.median(g0)),
        "d2_stencil_lateral_factor_white": None if not l0 else float(np.median(l0)),
        "rho_hat": rho_hat,
        "rho_eff_after_committed_threshold": float(rho_eff),
        "bg_var_repaired_N1": bg_new,
        "bg_var_no_threshold": _estimate(rho_hat, False),
        "bg_var_exact_under_model": bg_exact,
        "committed_inflation_factor": float(res["bg_var"]) / bg_cal if bg_cal > 0 else None,
        "repaired_factor": bg_new / bg_cal if bg_cal > 0 else None,
    })
    if STATE["stop_after_estimator"]:
        raise StopAfterEstimator()
    if STATE["mode"] == "FROZEN":
        return res
    if STATE["mode"] == "NX":
        return {**res, "bg_source": "outward_slab_normal_d2_GAAL_NX_EXACT_UNDER_MODEL", "bg_var": bg_exact, "bg_std": float(math.sqrt(max(bg_exact, 1e-12)))}
    return {**res, "bg_source": "outward_slab_normal_d2_stencil_calibrated_GAAL_N1_STENCIL_AWARE",
            "bg_var": bg_new, "bg_std": float(math.sqrt(max(bg_new, 1e-12)))}


def _ray_filt_sample_units(y0, ym, y1, m_in, need_sh, *, bg_var, bg_std, tissue_tau, cfg: Mapping[str, Any] = R10.FROZEN_ROUND10_10_CONFIG, track_mask=None):
    """Committed ray filter; in modes `N1N2` / `NX` its local-variance floor is expressed in sample units."""
    fac = 1.0
    if STATE["mode"] in ("N1N2", "NX"):
        ent = _SAMPLE_REGISTRY.get(id(y1))
        if ent is None or ent[0] is not y1 or STATE.get("vol_shape") is None:
            raise RuntimeError("station stencil not found: the sample-unit floor cannot be applied silently")
        lat, full = station_factors(ent[2], ent[3], np.asarray(m_in, dtype=bool), STATE["vol_shape"], float(STATE["rho_hat"]), int(SPEC_NOISE["max_pixels_for_station_factor"]))
        fac = lat if STATE["mode"] == "N1N2" else full
    DIAG.setdefault("station_floor_factors", []).append(round(float(fac), 6))
    return _FROZEN_RAYFILT(y0, ym, y1, m_in, need_sh, bg_var=float(bg_var) * fac, bg_std=bg_std, tissue_tau=tissue_tau, cfg=cfg, track_mask=track_mask)


def wrap_sampler(vol_sampler: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of the sampler whose `sample_fn` also remembers the stencil of every array it returns."""
    f = vol_sampler["sample_fn"]

    def _sample(side, pos_xyz_um, base_valid):
        out = f(side, pos_xyz_um, base_valid)
        _SAMPLE_REGISTRY[id(out[0])] = out  # holding `out` keeps the array alive, so its id cannot be reused
        return out

    vs2 = dict(vol_sampler)
    vs2["sample_fn"] = _sample
    return vs2


def evaluate_mode(mode: str, evaluator, vs, sa0, sb0, tgt, prop, *, estimator_only: bool = False, **kw) -> tuple[Any, dict[str, Any]]:
    """Run `evaluator(vs, sa0, sb0, tgt, prop, **kw)` under one noise mode; returns `(result, diagnostics)`.

    With `estimator_only=True` the evaluation is abandoned as soon as the noise estimate exists (result `None`).
    """
    assert mode in SPEC_NOISE["modes"], mode
    STATE["mode"] = mode
    STATE["stop_after_estimator"] = bool(estimator_only)
    _SAMPLE_REGISTRY.clear()
    DIAG.clear()
    R10._estimate_defensible_3d_nuisances_v108 = repaired_nuisance_estimator  # returns the committed result unchanged in mode FROZEN
    R10._ray_filt_with_telemetry = _ray_filt_sample_units  # multiplies the floor by exactly 1.0 in modes FROZEN and N1
    out = None
    try:
        try:
            out = evaluator(wrap_sampler(vs), sa0, sb0, tgt, prop, **kw)
        except StopAfterEstimator:
            out = None
        diag = dict(DIAG)
    finally:
        R10._estimate_defensible_3d_nuisances_v108 = _FROZEN_NUIS
        R10._ray_filt_with_telemetry = _FROZEN_RAYFILT
        STATE["mode"] = "FROZEN"
        STATE["stop_after_estimator"] = False
        _SAMPLE_REGISTRY.clear()
    return out, diag
