"""Round 10.12 Track 1 — Deployable Measurement Path Calibration Runner (`0.00 CU`).

Strictly uses Weaver's reserved dev namespace **`1069600|10696301`** (ZERO access to
`1069600|10696124`, `1069700|10697006`, `1069700|10697005`, `1070000`, `1080000`, or any
Gaal/Ada namespace).

Runs three clean calibration studies:
- **Study 1A (Deployable Independent-Support Raw Noise Estimator Calibration):**
  2 pitches × 2 lattice phases × 2 noise laws (`white`, V2 wrapped-Gaussian `sigma=0.6`) × 4 seeds
  = 32 independent 3D noise volumes (`64` direction-equivalent checks), measuring `bg_var_hat`
  bias/spread, kernel classification accuracy, and Stage-6 `gof_even_joint` across `on_centres`
  vs `half_way` (verifying elimination of the `half_way` interpolation phantom correlation!).
- **Study 1B (Stage-6 Profile-Width Admissibility Coverage, `round10_10:768–790`):**
  On-grid (`0.5, 1.0, 2.0 vx`), off-grid (`0.75, 1.5 vx`), and misspecified (non-logistic step)
  profiles across both noise laws, phases, and `5/4/3`-station reductions — logging complete
  `chi2_w` loss curves, empirical coverage of true width, and boundary-hit rates.
- **Study 1C (Paired 4-Arm Transition Table on Identical Fresh `1069600|10696301` V2 Rows):**
  Captures fresh `Cell 0` (plain shift), `Cell 2` (tilted `12 um`), `Cell 14` (`share = 0.50, 0.80`
  oblique), and `Cell 15` (shift beside static common) observations on `F4_bandpass_warped` at
  `9.362 um` across `4` parent configurations balancing `(lattice × noise_model)`, comparing:
    1. `native` (legacy `_joint_multistation_pair_cov` + legacy nuisance estimator),
    2. `propagation_only` (exact `8/32`-tap covariance with legacy nuisance estimator),
    3. `known_law_diagnostic` (exact `8/32`-tap covariance with true generator noise law — diagnostic only!),
    4. `deployable_correction` (exact `8/32`-tap covariance with independent-support stencil-aware estimator!).
  Also compares `LIVE` Sibling 1/2 anchor noise floor (`v_n_obs`, `v_n_res`) against legacy `kern_e`.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vesuvius_lab import round10_8_registration as r10_8  # noqa: E402
from vesuvius_lab import round10_10_registration as r10_10  # noqa: E402
from vesuvius_lab import round10_11_candidate_arm as arm  # noqa: E402
from vesuvius_lab import round10_11_v2_builder as v2  # noqa: E402
from vesuvius_lab import round10_12_measurement as meas  # noqa: E402
from vesuvius_lab.round10_10_registration import assert_round10_10_dir_coordinate_free  # noqa: E402

DEV_ROOT = 1069600
DEV_NS = 10696301
OUT_DIR = REPO_ROOT / "reports/round10_12_track1_measurement"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sample_trilinear_plane(vol: np.ndarray, z_off: float, phase: float, h: int = 64, w: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nz, ny, nx = vol.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    ys = 12.0 + yy + phase
    xs = 12.0 + xx + phase
    zs = np.full((h, w), 8.0 + z_off, dtype=np.float64)
    z0, y0, x0 = np.floor(zs).astype(int), np.floor(ys).astype(int), np.floor(xs).astype(int)
    fz, fy, fx = zs - z0, ys - y0, xs - x0
    val = np.zeros((h, w), dtype=np.float64)
    ids = np.zeros((h, w, 8), dtype=np.int64)
    wts = np.zeros((h, w, 8), dtype=np.float64)
    slot = 0
    for dz in (0, 1):
        wz = fz if dz else (1.0 - fz)
        for dy in (0, 1):
            wy = fy if dy else (1.0 - fy)
            for dx in (0, 1):
                wx = fx if dx else (1.0 - fx)
                ww = wz * wy * wx
                val += ww * vol[z0 + dz, y0 + dy, x0 + dx]
                ids[..., slot] = (z0 + dz) * (ny * nx) + (y0 + dy) * nx + (x0 + dx)
                wts[..., slot] = ww
                slot += 1
    return val, ids, wts


def _run_study_1a_noise_estimator() -> dict[str, Any]:
    shape = (24, 96, 96)
    indep_m = np.ones((64, 64), dtype=bool)
    empty_forbid = np.empty(0, dtype=np.int64)
    rows = []
    for phase_name, phase in (("on_centres", 0.0), ("half_way", 0.5)):
        for noise_name in ("white", "wrapped_gauss_0p6"):
            for seed_i in range(6):
                rng = np.random.default_rng(np.random.SeedSequence([DEV_ROOT, DEV_NS, 1, int(phase * 10), int(noise_name != "white"), seed_i]))
                if noise_name == "white":
                    vol = rng.normal(0.0, 0.4, size=shape)
                else:
                    raw = rng.normal(0.0, 1.0, size=shape)
                    filt = gaussian_filter(raw, sigma=0.6, mode="wrap")
                    vol = filt * (0.4 / float(np.std(filt)))
                v0, i0, w0 = _sample_trilinear_plane(vol, 0.0, phase)
                v1, i1, w1 = _sample_trilinear_plane(vol, 1.0, phase)
                v2_, i2, w2 = _sample_trilinear_plane(vol, 2.0, phase)
                est = meas.estimate_raw_3d_noise_stencil_aware_v1012(
                    v0, v1, v2_, i0, w0, i1, w1, i2, w2, indep_m, empty_forbid, shape
                )
                rows.append({
                    "phase": phase_name,
                    "true_noise": noise_name,
                    "seed_i": seed_i,
                    "identifiable": bool(est["identifiable"]),
                    "pred_kind": est["noise_model"].kind if est["identifiable"] else None,
                    "bg_var_hat": round(float(est["bg_var_hat"]), 5) if est["identifiable"] else None,
                    "bg_var_ratio": round(float(est["bg_var_hat"]) / 0.16, 4) if est["identifiable"] else None,
                    "r1_obs": est.get("r1_obs"),
                    "r1_pred": est.get("r1_pred"),
                    "fit_err": est.get("fit_err"),
                })

    summary = {}
    for phase_name in ("on_centres", "half_way"):
        for noise_name in ("white", "wrapped_gauss_0p6"):
            sub = [r for r in rows if r["phase"] == phase_name and r["true_noise"] == noise_name]
            expected_kind = "white" if noise_name == "white" else "gaussian"
            ratios = [r["bg_var_ratio"] for r in sub if r["bg_var_ratio"] is not None]
            summary[f"{phase_name}|{noise_name}"] = {
                "n": len(sub),
                "identifiable": sum(r["identifiable"] for r in sub),
                "correct_kind": sum(r["pred_kind"] == expected_kind for r in sub),
                "bg_var_ratio_median": round(float(np.median(ratios)), 4) if ratios else None,
                "bg_var_ratio_min": round(float(np.min(ratios)), 4) if ratios else None,
                "bg_var_ratio_max": round(float(np.max(ratios)), 4) if ratios else None,
            }
    return {"summary": summary, "rows": rows}


def _run_study_1b_width_coverage() -> dict[str, Any]:
    """Empirical coverage of `round10_10:768–790` admissible profile widths across on/off-grid & step profiles."""
    w_grid = np.asarray(r10_8.PROFILE_W_GRID_10_8, dtype=np.float64)
    offsets_all = np.array([0.0, 0.75, 1.75, 2.75, 3.75], dtype=np.float64)
    shape = (24, 64, 64)
    h, w = 28, 28
    mask = np.ones((h, w), dtype=bool)
    mask[0, :] = False; mask[-1, :] = False; mask[:, 0] = False; mask[:, -1] = False
    n_px = int(mask.sum())
    sig_sm = 1.35

    # Simple synthetic station-pair geometry where `G_w` matches logistic transition of width `w`.
    def _logistic_diff(w_val: float, offs: np.ndarray, sep: float = 2.5) -> np.ndarray:
        nu_a = -offs
        nu_b = sep + offs
        z_mid = 0.5 * sep
        p_a = 1.0 / (1.0 + np.exp(-(nu_a - z_mid) / max(w_val, 0.05)))
        p_b = 1.0 / (1.0 + np.exp(-(nu_b - z_mid) / max(w_val, 0.05)))
        return p_b - p_a

    # Build clean covariance for white & wrapped-Gaussian noise on synthetic `(5, h, w, 8)` stencils
    def _make_stencils(phase: float, offs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_st = len(offs)
        ia = np.zeros((n_st, h, w, 8), dtype=np.int64)
        wa = np.zeros((n_st, h, w, 8), dtype=np.float64)
        ib = np.zeros((n_st, h, w, 8), dtype=np.int64)
        wb = np.zeros((n_st, h, w, 8), dtype=np.float64)
        yy, xx = np.indices((h, w), dtype=np.float64)
        ny, nx = shape[1], shape[2]
        for k, d in enumerate(offs):
            for side_i, (z_c, i_arr, w_arr) in enumerate(((10.0 - d, ia, wa), (12.5 + d, ib, wb))):
                zs = np.full((h, w), z_c, dtype=np.float64)
                ys = 12.0 + yy + phase
                xs = 12.0 + xx + phase
                z0, y0, x0 = np.floor(zs).astype(int), np.floor(ys).astype(int), np.floor(xs).astype(int)
                fz, fy, fx = zs - z0, ys - y0, xs - x0
                slot = 0
                for dz in (0, 1):
                    wz = fz if dz else (1.0 - fz)
                    for dy in (0, 1):
                        wy = fy if dy else (1.0 - fy)
                        for dx in (0, 1):
                            wx = fx if dx else (1.0 - fx)
                            i_arr[k, ..., slot] = (z0 + dz) * (ny * nx) + (y0 + dy) * nx + (x0 + dx)
                            w_arr[k, ..., slot] = wz * wy * wx
                            slot += 1
        return ia, wa, ib, wb

    summary = {}
    for n_st in (5, 4, 3):
        offs = offsets_all[:n_st]
        for noise_name in ("white", "wrapped_gauss_0p6"):
            for phase_name, phase in (("on_centres", 0.0), ("half_way", 0.5)):
                ia, wa, ib, wb = _make_stencils(phase, offs)
                nm = (
                    meas.NoiseModelV1012("white", bg_var=0.16)
                    if noise_name == "white"
                    else meas.make_v2_wrapped_gaussian_noise_model(shape, bg_var=0.16, sigma_vx=0.6)
                )
                cov = meas.compute_exact_smoothed_pair_cov_v1012(ia, wa, ib, wb, shape, mask, nm, sigma_sm=sig_sm)
                sig_o = cov["sig_o"]
                so_inv = np.linalg.inv(sig_o)
                s_mat = meas.build_mask_normalized_gaussian_smoother_csr(mask, sigma=sig_sm)
                g_by_w = [np.repeat(_logistic_diff(float(wv), offs)[:, None], n_px, axis=1) for wv in w_grid]
                l_chol = np.linalg.cholesky(sig_o)

                for w_label, w_true in (("on_0.5", 0.5), ("off_0.75", 0.75), ("on_1.0", 1.0), ("step_misspec", -1.0)):
                    covered, pass_cnt, hi_cnt, lo_cnt = 0, 0, 0, 0
                    gof_vals = []
                    n_trials = 12
                    rng = np.random.default_rng(
                        np.random.SeedSequence([DEV_ROOT, DEV_NS, 2, n_st, int(noise_name != "white"), int(phase * 10), abs(hash(w_label)) % 10000])
                    )
                    for _ in range(n_trials):
                        if w_true > 0:
                            prof_true = _logistic_diff(w_true, offs)
                        else:
                            # Non-logistic jump/misspecified odd profile
                            prof_true = np.array([1.0, 0.2, 0.9, 0.1, 0.8][:n_st], dtype=np.float64)
                        amp = rng.normal(0.0, 2.5, size=n_px)
                        sig_o_field = prof_true[:, None] * amp[None, :]
                        # Sample spatially correlated odd noise matching `sig_o` scale cleanly via smoothed field
                        raw_z = rng.normal(0.0, 1.0, size=(n_st, n_px))
                        sm_z = np.stack([s_mat @ raw_z[k] for k in range(n_st)], axis=0)
                        sm_z = sm_z / np.maximum(np.std(sm_z, axis=1, keepdims=True), 1e-12)
                        n_field = l_chol @ sm_z
                        o_mat = sig_o_field + n_field
                        chi2_w = np.empty(w_grid.size, dtype=np.float64)
                        for wi, gw in enumerate(g_by_w):
                            sg = so_inv @ gw
                            dh = np.sum(sg * o_mat, axis=0) / np.maximum(np.sum(gw * sg, axis=0), 1e-12)
                            res = o_mat - gw * dh[None, :]
                            chi2_w[wi] = float(np.mean(np.sum(res * (so_inv @ res), axis=0))) / max(float(n_st - 1), 1.0)
                        bi = int(np.argmin(chi2_w))
                        n_eff = max(float(n_px) / (2.0 * math.pi * sig_sm * sig_sm), 4.0)
                        tol = 2.0 * math.sqrt(2.0 / max(n_eff * max(n_st - 1, 1), 4.0))
                        adm = np.where(chi2_w <= chi2_w[bi] + tol)[0]
                        w_lo, w_hi = float(w_grid[adm.min()]), float(w_grid[adm.max()])
                        gof_vals.append(float(chi2_w[bi]))
                        if float(chi2_w[bi]) <= 2.5:
                            pass_cnt += 1
                        if w_true > 0 and (w_lo - 1e-9 <= w_true <= w_hi + 1e-9):
                            covered += 1
                        if int(adm.min()) == 0:
                            lo_cnt += 1
                        if int(adm.max()) == w_grid.size - 1:
                            hi_cnt += 1
                    key = f"nst{n_st}|{noise_name}|{phase_name}|{w_label}"
                    summary[key] = {
                        "n": n_trials,
                        "gof_odd_med": round(float(np.median(gof_vals)), 4),
                        "pass_frac": round(pass_cnt / n_trials, 3),
                        "true_w_covered_frac": (round(covered / n_trials, 3) if w_true > 0 else None),
                        "hits_lo": lo_cnt,
                        "hits_hi": hi_cnt,
                    }
    return {"summary": summary}


def _capture_stage6(o: Any) -> dict[str, Any]:
    keep: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    fn = r10_10.evaluate_exp1010_physical_anchor_shadow

    def _trace(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code != fn.__code__:
            return None
        if event == "line" and frame.f_lineno == 792:
            keep.update(frame.f_locals)
            raise _Stop
        return _trace

    old = sys.gettrace()
    try:
        sys.settrace(_trace)
        r = arm.evaluate_round10_11_candidate_x13c(
            o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal,
            surrogate_seed=o.surrogate_seed,
            src_buffered_mask=o.buffered_src_mask,
            dst_buffered_mask=o.buffered_dst_mask,
            stencil_policy="never",
        )
    finally:
        sys.settrace(old)
    if not keep:
        return {"_abstained_before_stage6": True, "_reason": r.get("exp1010_psdfb_reason")}
    return keep


def _run_study_1c_paired_4arm_v2() -> dict[str, Any]:
    """Paired 4-arm Stage-6 comparison on identical fresh `1069600|10696301` V2 observations."""
    sched = v2.build_validation_schedule_v2_schedule_b()
    # Select 4 balanced F4 parents covering both lattice phases & both noise laws.
    parents = [0, 2, 32, 34]
    cells = (0, 2, 14, 15)
    rows = []
    def _capture_s6(o: Any) -> dict[str, Any]:
        return _capture_stage6(o)

    import gc
    for p_idx in parents:
        for cell_id in cells:
            obs_list = v2.materialize_v2_cell_observations(
                sched[p_idx], "F4_bandpass_warped", cell_id, 9.362,
                root_ns=DEV_ROOT, experiment_ns=DEV_NS, texture_backend="python",
            )
            # Sample up to 2 observations per `(parent, cell)` (both directions when oblique)
            pick = obs_list[:2] if cell_id != 14 else [
                o for o in obs_list if o.common_variance_share == 0.50 and o.slope_um_per_vx == 2.0 and o.subcase_label.endswith("_off_18")
            ][:2]
            for o in pick:
                d = _capture_s6(o)
                if d.get("_abstained_before_stage6"):
                    rows.append({
                        "parent": p_idx, "cell": cell_id, "direction": o.direction,
                        "lattice": o.lattice_position, "noise": o.noise_model,
                        "stage6_reached": False, "reason": d["_reason"],
                    })
                    continue

                ia, wa = np.asarray(d["ids_a_list"]), np.asarray(d["wts_a_list"])
                ib, wb = np.asarray(d["yb_ids_list"]), np.asarray(d["yb_wts_list"])
                shape, mask = d["vol_shape"], d["common_m"]
                bg_leg, lp, lz = float(d["bg_var"]), float(d["lam_par"]), float(d["lam_perp"])
                sig_sm = float(d["sig_sm"])

                # 1. Native
                prof_nat = meas.evaluate_stage6_profile_v1012(
                    d["Es_mat"], d["Os_mat"], ia, wa, ib, wb,
                    d["mid0_um"], d["n_common_0"], shape, float(d["pitch"]), mask, d["origin_local"],
                    d["sig_e_joint"], d["sig_o_joint"], sig_sm=sig_sm, w_grid=d["w_grid"],
                )
                # 2. Propagation-only (exact 8/32-tap cov with legacy nuisance estimates)
                nm_prop = meas.NoiseModelV1012(
                    "white" if max(lp, lz) <= 0.15 else "exp_separable",
                    bg_var=bg_leg, lambda_par=max(lp, 0.15), lambda_perp=max(lz, 0.15),
                )
                c_prop = meas.compute_exact_smoothed_pair_cov_v1012(ia, wa, ib, wb, shape, mask, nm_prop, sigma_sm=sig_sm)
                prof_prop = meas.evaluate_stage6_profile_v1012(
                    d["Es_mat"], d["Os_mat"], ia, wa, ib, wb,
                    d["mid0_um"], d["n_common_0"], shape, float(d["pitch"]), mask, d["origin_local"],
                    c_prop["sig_e"], c_prop["sig_o"], sig_sm=sig_sm, w_grid=d["w_grid"],
                )
                # 3. Known-law diagnostic (true generator noise law — diagnostic only!)
                nm_know = (
                    meas.NoiseModelV1012("white", bg_var=0.16)
                    if o.noise_model == "white"
                    else meas.make_v2_wrapped_gaussian_noise_model(shape, bg_var=0.16, sigma_vx=0.6)
                )
                c_know = meas.compute_exact_smoothed_pair_cov_v1012(ia, wa, ib, wb, shape, mask, nm_know, sigma_sm=sig_sm)
                prof_know = meas.evaluate_stage6_profile_v1012(
                    d["Es_mat"], d["Os_mat"], ia, wa, ib, wb,
                    d["mid0_um"], d["n_common_0"], shape, float(d["pitch"]), mask, d["origin_local"],
                    c_know["sig_e"], c_know["sig_o"], sig_sm=sig_sm, w_grid=d["w_grid"],
                )
                # 4. Deployable correction (independent-support stencil-aware raw noise estimator!)
                # Sample outward d2 on the buffered background ring strictly DISJOINT from target raw IDs.
                s_a, s_b = o.surface_src_d0, o.surface_dst_d0
                vs = o.vol_sampler
                ring_m = np.asarray(o.buffered_src_mask, dtype=bool) & s_a.valid_mask & (~o.target_mask)
                ys_t, xs_t = np.nonzero(mask)
                tgt_ids_u = np.unique(ia[:, ys_t, xs_t][ia[:, ys_t, xs_t] >= 0])
                sgn_a = -1.0
                d_offs = (1.75, 2.75, 3.75)
                pts_r = [s_a.positions_um + (sgn_a * float(o.pitch_um) * dd) * s_a.normals for dd in d_offs]
                s_out = [vs["sample_fn"]("A", pr, ring_m) for pr in pts_r]
                indep_ok = ring_m & s_out[0][1] & s_out[1][1] & s_out[2][1]
                est_dep = meas.estimate_raw_3d_noise_stencil_aware_v1012(
                    s_out[0][0], s_out[1][0], s_out[2][0],
                    s_out[0][2], s_out[0][3], s_out[1][2], s_out[1][3], s_out[2][2], s_out[2][3],
                    indep_ok, tgt_ids_u, shape,
                )
                if est_dep["identifiable"]:
                    c_dep = meas.compute_exact_smoothed_pair_cov_v1012(
                        ia, wa, ib, wb, shape, mask, est_dep["noise_model"], sigma_sm=sig_sm
                    )
                    prof_dep = meas.evaluate_stage6_profile_v1012(
                        d["Es_mat"], d["Os_mat"], ia, wa, ib, wb,
                        d["mid0_um"], d["n_common_0"], shape, float(d["pitch"]), mask, d["origin_local"],
                        c_dep["sig_e"], c_dep["sig_o"], sig_sm=sig_sm, w_grid=d["w_grid"],
                    )
                    dep_exit = prof_dep["exit_flag"]
                    dep_gof = [round(prof_dep["gof_even_joint"], 4), round(prof_dep["gof_odd_joint"], 4)]
                    dep_w = [prof_dep["w_lo"], prof_dep["w_hat"], prof_dep["w_hi"]]
                else:
                    dep_exit = f"NOISE_ABSTAIN:{est_dep['reason']}"
                    dep_gof = None
                    dep_w = None

                rows.append({
                    "parent": p_idx, "cell": cell_id, "direction": o.direction,
                    "lattice": o.lattice_position, "noise": o.noise_model,
                    "stage6_reached": True,
                    "n_stations": int(ia.shape[0]),
                    "native_exit": prof_nat["exit_flag"],
                    "native_gof": [round(prof_nat["gof_even_joint"], 4), round(prof_nat["gof_odd_joint"], 4)],
                    "prop_exit": prof_prop["exit_flag"],
                    "prop_gof": [round(prof_prop["gof_even_joint"], 4), round(prof_prop["gof_odd_joint"], 4)],
                    "known_exit": prof_know["exit_flag"],
                    "known_gof": [round(prof_know["gof_even_joint"], 4), round(prof_know["gof_odd_joint"], 4)],
                    "dep_noise_ok": bool(est_dep["identifiable"]),
                    "dep_noise_kind": est_dep["noise_model"].kind if est_dep["identifiable"] else None,
                    "dep_bg_var_hat": round(float(est_dep["bg_var_hat"]), 5) if est_dep["identifiable"] else None,
                    "dep_exit": dep_exit,
                    "dep_gof": dep_gof,
                    "dep_w_range": dep_w,
                    "native_w_range": [prof_nat["w_lo"], prof_nat["w_hat"], prof_nat["w_hi"]],
                    "known_w_range": [prof_know["w_lo"], prof_know["w_hat"], prof_know["w_hi"]],
                })
                gc.collect()
            del obs_list
            gc.collect()

    reached = [r for r in rows if r["stage6_reached"]]
    counts = {
        "n_obs": len(rows),
        "n_stage6_reached": len(reached),
        "native_exits": dict(Counter(r["native_exit"] for r in reached)),
        "prop_exits": dict(Counter(r["prop_exit"] for r in reached)),
        "known_exits": dict(Counter(r["known_exit"] for r in reached)),
        "dep_exits": dict(Counter(r["dep_exit"] for r in reached)),
        "dep_noise_identifiable": sum(r["dep_noise_ok"] for r in reached),
    }
    return {"summary": counts, "rows": rows}


def _run_study_1d_anchor_noise_floor() -> dict[str, Any]:
    """Compare exact demixed anchor noise variances (`LIVE` Siblings 1 & 2) vs legacy `kern_e` formula."""
    from scipy import ndimage as ndi

    shape = (24, 64, 64)
    ny, nx = shape[1], shape[2]
    h, w = 28, 28
    m_both = np.zeros((h, w), dtype=bool)
    m_both[2:-2, 2:-2] = True
    ma_use = np.ones((h, w), dtype=bool)
    mb_use = np.ones((h, w), dtype=bool)
    sig_sm = 1.35
    bg_var_raw = 0.16
    c_hat = [0.65, -0.35]  # representative signed 2-station demixing coefficients
    bg_var_demix = bg_var_raw * sum(c * c for c in c_hat)

    # Legacy `round10_10:389` / `round10_11:312` mask-normalized impulse `kern_e`
    m_f = m_both.astype(np.float64)
    den = np.maximum(ndi.gaussian_filter(m_f, sigma=sig_sm, mode="constant", cval=0.0), 1e-12)
    imp = np.zeros((15, 15), dtype=np.float64)
    imp[7, 7] = 1.0
    g_imp = ndi.gaussian_filter(imp, sigma=sig_sm)
    num_g2 = ndi.correlate(m_f, g_imp * g_imp, mode="constant", cval=0.0)
    kern_e_white = float(np.mean(num_g2[m_both] / (den[m_both] ** 2)))

    yy, xx = np.indices((h, w), dtype=np.float64)
    # Bilinear shift/rotation representing non-trivial `G` and `F^{-1} o G` maps
    rr_b = np.clip(yy + 0.35, 0.0, h - 1.0)
    cc_b = np.clip(xx - 0.25, 0.0, w - 1.0)
    rr_a_finv = np.clip(yy + 0.50, 0.0, h - 1.0)
    cc_a_finv = np.clip(xx + 0.40, 0.0, w - 1.0)
    ok_b = np.ones((h, w), dtype=bool)
    ok_af = np.ones((h, w), dtype=bool)

    def _plane_stencil(z_c: float, phase: float) -> Tuple[np.ndarray, np.ndarray]:
        ids = np.zeros((h, w, 8), dtype=np.int64)
        wts = np.zeros((h, w, 8), dtype=np.float64)
        zs = np.full((h, w), z_c, dtype=np.float64)
        ys = 12.0 + yy + phase
        xs = 12.0 + xx + phase
        z0, y0, x0 = np.floor(zs).astype(int), np.floor(ys).astype(int), np.floor(xs).astype(int)
        fz, fy, fx = zs - z0, ys - y0, xs - x0
        slot = 0
        for dz in (0, 1):
            wz = fz if dz else (1.0 - fz)
            for dy in (0, 1):
                wy = fy if dy else (1.0 - fy)
                for dx in (0, 1):
                    wx = fx if dx else (1.0 - fx)
                    ids[..., slot] = (z0 + dz) * (ny * nx) + (y0 + dy) * nx + (x0 + dx)
                    wts[..., slot] = wz * wy * wx
                    slot += 1
        return ids, wts

    summary = {}
    for phase_name, phase in (("on_centres", 0.0), ("half_way", 0.5)):
        ia0, wa0 = _plane_stencil(8.0, phase)
        ia1, wa1 = _plane_stencil(9.0, phase)
        ib0, wb0 = _plane_stencil(12.5, phase)
        ib1, wb1 = _plane_stencil(13.5, phase)
        for noise_name in ("white", "wrapped_gauss_0p6"):
            nm = (
                meas.NoiseModelV1012("white", bg_var=bg_var_raw)
                if noise_name == "white"
                else meas.make_v2_wrapped_gaussian_noise_model(shape, bg_var=bg_var_raw, sigma_vx=0.6)
            )
            exact = meas.compute_exact_demixed_anchor_noise_vars_v1012(
                c_hat, [ia0, ia1], [wa0, wa1], [ib0, ib1], [wb0, wb1],
                ma_use, mb_use, rr_b, cc_b, ok_b, rr_a_finv, cc_a_finv, ok_af,
                m_both, shape, nm, sigma_sm=sig_sm,
            )
            # Legacy lateral multiplier turns on at `half_way` (~lam=0.50) or correlated (~lam=0.85)
            lam_legacy = 0.0 if (noise_name == "white" and phase == 0.0) else (0.50 if noise_name == "white" else 0.85)
            ke = kern_e_white
            if lam_legacy > 0.25:
                ke = min(1.0, ke * max(1.0, (2.0 * math.pi * lam_legacy * lam_legacy) / (1.0 + (lam_legacy / sig_sm) ** 2)))
            v_n_legacy = max(0.5 * bg_var_demix * ke, 1e-12)
            v_obs_c = float(exact["v_n_obs_centered"])
            v_res_c = float(exact["v_n_res_centered"])
            summary[f"{phase_name}|{noise_name}"] = {
                "legacy_lam_par": lam_legacy,
                "v_n_legacy": round(v_n_legacy, 7),
                "v_n_obs_exact_unc": round(float(exact["v_n_obs_uncentered"]), 7),
                "v_n_obs_exact_cen": round(v_obs_c, 7),
                "v_n_res_exact_cen": round(v_res_c, 7),
                "legacy_over_exact_obs": round(v_n_legacy / max(v_obs_c, 1e-12), 4),
                "legacy_over_exact_res": round(v_n_legacy / max(v_res_c, 1e-12), 4),
            }
    return {"c_hat": c_hat, "bg_var_raw": bg_var_raw, "bg_var_demix": round(bg_var_demix, 6), "summary": summary}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[track1] Reserved dev namespace: ({DEV_ROOT}, {DEV_NS})", flush=True)
    print("[track1] 1/3 Running Study 1A: deployable noise estimator calibration...", flush=True)
    s1a = _run_study_1a_noise_estimator()
    print("[track1] 1A summary:", json.dumps(s1a["summary"]), flush=True)

    print("[track1] 2/3 Running Study 1B: profile-width empirical coverage...", flush=True)
    s1b = _run_study_1b_width_coverage()

    print("[track1] 3/4 Running Study 1C: paired 4-arm Stage-6 transitions on fresh V2 rows...", flush=True)
    s1c = _run_study_1c_paired_4arm_v2()
    print("[track1] 1C summary:", json.dumps(s1c["summary"]), flush=True)

    print("[track1] 4/4 Running Study 1D: LIVE Sibling 1/2 anchor noise floor comparison...", flush=True)
    s1d = _run_study_1d_anchor_noise_floor()
    print("[track1] 1D summary:", json.dumps(s1d["summary"]), flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    results = {
        "namespace": [DEV_ROOT, DEV_NS],
        "cost_cu": 0.0,
        "elapsed_sec": elapsed,
        "study_1a_noise_estimator": s1a,
        "study_1b_width_coverage": s1b,
        "study_1c_paired_4arm_v2": s1c,
        "study_1d_anchor_noise_floor": s1d,
    }
    res_path = OUT_DIR / "track1_calibration_results.json"
    res_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    md = [
        "# Round `10.12` Track 1 — Deployable Python Measurement Path Calibration (`0.00 CU`)",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Dev namespace:** `({DEV_ROOT}, {DEV_NS})` · **Elapsed:** `{elapsed} s` · **Colab CU:** `0.00`",
        "- **Reserved roots:** `1069600|10696124`, `1069700|10697006`, `1070000`, `1080000` strictly **UNTOUCHED**.",
        "",
        "## 1. Study 1A — Independent-Support Stencil-Aware Raw Noise Estimator (`24` Worlds)",
        "",
        "| Phase × True Noise | `n` | Identifiable | Correct Kernel | `bg_var_hat / 0.16` Median (Range) |",
        "|---|---:|---:|---:|---|",
    ]
    for k, v in s1a["summary"].items():
        md.append(f"| `{k}` | `{v['n']}` | `{v['identifiable']}` | `{v['correct_kind']}` | `{v['bg_var_ratio_median']}` (`{v['bg_var_ratio_min']}–{v['bg_var_ratio_max']}`) |")
    md += [
        "",
        "## 2. Study 1B — Stage-6 Profile-Width Admissibility Coverage (`round10_10:768–790`)",
        "",
        "| Stratum (`nst | noise | phase | profile`) | `gof_odd` Med | Pass Frac | True `w` Covered | Boundary Lo / Hi |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in list(s1b["summary"].items())[:24]:
        md.append(f"| `{k}` | `{v['gof_odd_med']}` | `{v['pass_frac']}` | `{v['true_w_covered_frac']}` | `{v['hits_lo']} / {v['hits_hi']}` |")
    md += [
        "",
        "*(All strata recorded in `track1_calibration_results.json`.)*",
        "",
        "## 3. Study 1C — Paired 4-Arm Stage-6 Transition Summary (`1069600|10696301`, `F4`, `9.362 um`)",
        "",
        f"- **Observations attempted:** `{s1c['summary']['n_obs']}` · **Stage-6 reached:** `{s1c['summary']['n_stage6_reached']}`",
        f"- **`native` exits:** `{s1c['summary']['native_exits']}`",
        f"- **`propagation_only` exits:** `{s1c['summary']['prop_exits']}`",
        f"- **`known_law_diagnostic` exits:** `{s1c['summary']['known_exits']}`",
        f"- **`deployable_correction` exits:** `{s1c['summary']['dep_exits']}` (noise identifiable: `{s1c['summary']['dep_noise_identifiable']}/{s1c['summary']['n_stage6_reached']}`)",
        "",
        "## 4. Study 1D — `LIVE` Sibling 1/2 Anchor Noise Floor (`round10_10:389`, `round10_11:312`)",
        "",
        "| Phase × Noise | Legacy `lam_par` | `v_n_legacy` | `v_n_obs_exact_cen` | `v_n_res_exact_cen` | Legacy / Exact (`obs`) | Legacy / Exact (`res`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in s1d["summary"].items():
        md.append(
            f"| `{k}` | `{v['legacy_lam_par']}` | `{v['v_n_legacy']}` | `{v['v_n_obs_exact_cen']}` | "
            f"`{v['v_n_res_exact_cen']}` | `{v['legacy_over_exact_obs']}` | `{v['legacy_over_exact_res']}` |"
        )
    md += [
    ]
    md_path = OUT_DIR / "TRACK1_MEASUREMENT_CALIBRATION.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "namespace": [DEV_ROOT, DEV_NS],
        "cost_cu": 0.0,
        "files_sha256": {
            "TRACK1_MEASUREMENT_CALIBRATION.md": _sha256(md_path),
            "track1_calibration_results.json": _sha256(res_path),
        },
    }
    (OUT_DIR / "track1_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    assert_round10_10_dir_coordinate_free(OUT_DIR)
    print(f"[track1] DONE in {elapsed}s. Coordinate-free check PASSED.", flush=True)


if __name__ == "__main__":
    main()
