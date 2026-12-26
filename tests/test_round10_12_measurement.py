"""Unit tests for Round 10.12 Track-1 arbitrary-tap covariance, signed-sibling propagation,
independent-support stencil-aware raw noise estimation, and Ada `matched_stage6.json` parity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

from vesuvius_lab import round10_10_registration as r10_10
from vesuvius_lab import round10_12_measurement as meas

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_exact_cov_matches_dense_voxel_impulse_lt_1e15_all_kernels() -> None:
    shape = (4, 5, 6)
    vol = int(np.prod(shape))
    yy, xx = np.indices((9, 12))
    mask = ((yy + 2 * xx) % 5 != 0) & ((xx < 4) | (xx > 6))
    sig = 1.35
    den = gaussian_filter(mask.astype(np.float64), sig, mode="constant")

    def branch(n_taps: int, start: int) -> tuple[np.ndarray, np.ndarray]:
        i, y, x, k = np.indices((5, *mask.shape, n_taps))
        ids = (13 * i + start + 11 * y + 9 * x + 3 * (k % 7) + 10 * (k // 8)) % vol
        w = ((9 * k + 4 * x + 15 * y + i) % 13).astype(np.float64)
        w /= w.sum(axis=-1, keepdims=True)
        ids[w == 0.0] = -1
        return ids, w

    ia, wa = branch(8, 3)
    ib, wb = branch(32, 6)

    def impulses(ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
        out = []
        for a, w in zip(ids, weights):
            rays = ((a[..., None] == np.arange(vol)) * w[..., None]).sum(axis=2)
            smooth = gaussian_filter(rays * mask[..., None], (sig, sig, 0), mode="constant")
            out.append(smooth[mask] / den[mask, None])
        return np.stack(out)

    Z = np.concatenate([impulses(ia, wa), impulses(ib, wb)], axis=0)
    pts = np.indices(shape).reshape(3, -1)
    dz, dy, dx = np.abs(pts[:, :, None] - pts[:, None, :])
    kernels = [
        ("white", np.eye(vol), meas.NoiseModelV1012("white", bg_var=0.16)),
        ("gaussian", np.exp(-(dz * dz + dy * dy + dx * dx) / (2.0 * 0.6 ** 2)), meas.NoiseModelV1012("gaussian", bg_var=0.16, sigma_corr=0.6)),
        ("exp_separable", np.exp(-dz / 0.4 - np.hypot(dy, dx) / 1.2), meas.NoiseModelV1012("exp_separable", bg_var=0.16, lambda_par=1.2, lambda_perp=0.4)),
    ]

    for kind, K, nm in kernels:
        out = meas.compute_exact_smoothed_pair_cov_v1012(ia, wa, ib, wb, shape, mask, nm, sigma_sm=sig)
        assert out["psd_ok"] is True

        def dense_cov(V: np.ndarray) -> np.ndarray:
            return 0.16 * np.einsum("ipq,jpq->ij", V @ K, V) / float(mask.sum())

        e_ref = dense_cov(0.5 * (Z[:5] + Z[5:]))
        o_ref = dense_cov(0.5 * (Z[5:] - Z[:5]))
        c_ref = dense_cov(Z)
        assert float(np.max(np.abs(out["cov_full"] - c_ref))) < 1e-15, kind
        assert float(np.max(np.abs(out["sig_e"] - e_ref))) < 1e-15, kind
        assert float(np.max(np.abs(out["sig_o"] - o_ref))) < 1e-15, kind


def test_exact_cov_5_4_3_stations_and_psd_ill_conditioned_abstain() -> None:
    shape = (4, 5, 6)
    vol = int(np.prod(shape))
    yy, xx = np.indices((8, 8))
    mask = (yy >= 1) & (yy <= 6) & (xx >= 1) & (xx <= 6)
    nm = meas.NoiseModelV1012("white", bg_var=0.16)

    def make_st(n_st: int) -> tuple[np.ndarray, np.ndarray]:
        ids = np.zeros((n_st, 8, 8, 4), dtype=np.int64)
        wts = np.full((n_st, 8, 8, 4), 0.25, dtype=np.float64)
        for k in range(n_st):
            ids[k, :, :, :] = ((k * 7 + yy * 3 + xx)[..., None] + np.arange(4)) % vol
        return ids, wts

    for n_st in (5, 4, 3):
        ia, wa = make_st(n_st)
        ib, wb = make_st(n_st)
        out = meas.compute_exact_smoothed_pair_cov_v1012(ia, wa, ib, wb, shape, mask, nm)
        assert out["n_stations"] == n_st
        assert out["sig_e"].shape == (n_st, n_st)
        assert out["sig_o"].shape == (n_st, n_st)
        # Identical A and B stations produce exact zero odd covariance -> PSD guard MUST trigger!
        assert out["psd_ok"] is False
        assert out["abstain_reason"] == meas.ABSTAIN_COV_ILL_CONDITIONED


def test_live_signed_sibling_operator_propagation_dense_impulse_lt_1e15() -> None:
    shape = (4, 6, 6)
    n_vox = int(np.prod(shape))
    h, w = 8, 8
    m_both = np.zeros((h, w), dtype=bool)
    m_both[2:6, 2:6] = True
    ma_use = np.ones((h, w), dtype=bool)
    mb_use = np.ones((h, w), dtype=bool)
    rng = np.random.default_rng(12345)
    c_hat = [1.4, -0.55, 0.15]  # Signed multi-station demixing coefficients!

    def rand_station() -> tuple[np.ndarray, np.ndarray]:
        ids = rng.integers(0, n_vox, size=(h, w, 4), dtype=np.int64)
        wts = rng.uniform(0.1, 1.0, size=(h, w, 4))
        wts /= wts.sum(axis=-1, keepdims=True)
        return ids, wts

    ia = [rand_station() for _ in range(3)]
    ib = [rand_station() for _ in range(3)]
    rr_b = np.clip(np.indices((h, w))[0] + 0.37, 0.0, h - 1.001)
    cc_b = np.clip(np.indices((h, w))[1] + 0.62, 0.0, w - 1.001)
    rr_f = np.clip(np.indices((h, w))[0] + 0.21, 0.0, h - 1.001)
    cc_f = np.clip(np.indices((h, w))[1] + 0.44, 0.0, w - 1.001)
    ok_all = np.ones((h, w), dtype=bool)
    sig = 1.35

    # Build dense voxel-impulse ground truth for `M_obs` and `M_res`.
    pts = np.indices(shape).reshape(3, -1)
    dz, dy, dx = np.abs(pts[:, :, None] - pts[:, None, :])
    kernels = [
        ("white", np.eye(n_vox), meas.NoiseModelV1012("white", bg_var=0.25)),
        ("gaussian", np.exp(-(dz * dz + dy * dy + dx * dx) / (2.0 * 0.6 ** 2)), meas.NoiseModelV1012("gaussian", bg_var=0.25, sigma_corr=0.6)),
    ]
    den = gaussian_filter(m_both.astype(np.float64), sig, mode="constant")

    def dense_bilin(arr: np.ndarray, rr: np.ndarray, cc: np.ndarray) -> np.ndarray:
        r0 = np.floor(rr).astype(np.int64)
        c0 = np.floor(cc).astype(np.int64)
        dr, dc = rr - r0, cc - c0
        return (
            (1 - dr) * (1 - dc) * arr[r0, c0]
            + (1 - dr) * dc * arr[r0, c0 + 1]
            + dr * (1 - dc) * arr[r0 + 1, c0]
            + dr * dc * arr[r0 + 1, c0 + 1]
        )

    n_px = int(m_both.sum())
    m_obs_d = np.zeros((n_px, n_vox), dtype=np.float64)
    m_res_d = np.zeros((n_px, n_vox), dtype=np.float64)
    for v_idx in range(n_vox):
        la_v = np.zeros((h, w), dtype=np.float64)
        lb_v = np.zeros((h, w), dtype=np.float64)
        for cm, (i_a, w_a), (i_b, w_b) in zip(c_hat, ia, ib):
            la_v += cm * np.sum(np.where(i_a == v_idx, w_a, 0.0), axis=-1)
            lb_v += cm * np.sum(np.where(i_b == v_idx, w_b, 0.0), axis=-1)
        lb_g = dense_bilin(lb_v, rr_b, cc_b)
        la_f = dense_bilin(la_v, rr_f, cc_f)
        obs_sm = gaussian_filter(np.where(m_both, 0.5 * (lb_g - la_v), 0.0), sig, mode="constant")[m_both] / den[m_both]
        res_sm = gaussian_filter(np.where(m_both, 0.5 * (lb_g - la_f), 0.0), sig, mode="constant")[m_both] / den[m_both]
        m_obs_d[:, v_idx] = obs_sm
        m_res_d[:, v_idx] = res_sm

    for kind, K, nm in kernels:
        got = meas.compute_exact_demixed_anchor_noise_vars_v1012(
            c_hat,
            [x[0] for x in ia], [x[1] for x in ia],
            [x[0] for x in ib], [x[1] for x in ib],
            ma_use, mb_use,
            rr_b, cc_b, ok_all,
            rr_f, cc_f, ok_all,
            m_both, shape, nm, sigma_sm=sig,
        )
        for lbl, md in (("obs", m_obs_d), ("res", m_res_d)):
            v_unc_ref = 0.25 * float(np.trace(md @ K @ md.T)) / n_px
            m_mean = md.mean(axis=0, keepdims=True)
            v_cen_ref = v_unc_ref - 0.25 * float((m_mean @ K @ m_mean.T).item())
            assert abs(got[f"v_n_{lbl}_uncentered"] - v_unc_ref) < 1e-15, (kind, lbl)
            assert abs(got[f"v_n_{lbl}_centered"] - v_cen_ref) < 1e-15, (kind, lbl)
        # Distinct raw-tap footprints -> v_n_obs != v_n_res!
        assert abs(got["v_n_obs_uncentered"] - got["v_n_res_uncentered"]) > 1e-6


def test_reproduces_ada_note019_matched_stage6_16_rows_lt_1e10() -> None:
    from vesuvius_lab import round10_11_candidate_arm as arm
    from vesuvius_lab import round10_11_v2_builder as v2

    ada_dir = REPO_ROOT / "reports/round10_12_ada_review"
    ms_path = ada_dir / "matched_stage6.json"
    if not ms_path.exists():
        return
    sched = v2.build_validation_schedule_v2_schedule_b()

    def _capture(o: object) -> dict:
        keep: dict = {}

        class _Stop(Exception):
            pass

        fn = r10_10.evaluate_exp1010_physical_anchor_shadow

        def _trace(frame, event, arg):
            if frame.f_code != fn.__code__:
                return None
            if event == "line" and frame.f_lineno == 792:
                keep.update(frame.f_locals)
                raise _Stop
            return _trace

        old = sys.gettrace()
        try:
            sys.settrace(_trace)
            arm.evaluate_round10_11_candidate_x13c(
                o.vol_sampler, o.surface_src_d0, o.surface_dst_d0, o.target_mask, o.proposal,
                surrogate_seed=o.surrogate_seed,
                src_buffered_mask=o.buffered_src_mask,
                dst_buffered_mask=o.buffered_dst_mask,
                stencil_policy="never",
            )
        finally:
            sys.settrace(old)
        assert keep, "Failed to capture Stage-6 locals"
        return keep

    data = json.loads(ms_path.read_text(encoding="utf-8"))
    rows = data["rows"]
    assert len(rows) == 16
    for r in rows:
        obs = v2.materialize_v2_cell_observations(
            sched[int(r["parent"])], "F4_bandpass_warped", 14, 9.362,
            root_ns=1069600, experiment_ns=10696201, texture_backend="python",
        )
        match = [o for o in obs if o.direction == r["direction"] and o.subcase_label == r["proposal"] and o.volume_sha256_16 == r["volume"]]
        assert len(match) == 1
        d = _capture(match[0])
        ia, wa, ib, wb = map(np.asarray, (d["ids_a_list"], d["wts_a_list"], d["yb_ids_list"], d["yb_wts_list"]))
        shape, mask, bg = d["vol_shape"], d["common_m"], float(d["bg_var"])
        lp, lz = float(d["lam_par"]), float(d["lam_perp"])
        nm_fn = meas.NoiseModelV1012(
            "white" if max(lp, lz) <= 0.15 else "exp_separable",
            bg_var=bg,
            lambda_par=max(lp, 0.15),
            lambda_perp=max(lz, 0.15),
        )
        nm_bn = (
            meas.NoiseModelV1012("white", bg_var=0.16)
            if r["noise"] == "white"
            else meas.make_v2_wrapped_gaussian_noise_model(shape, bg_var=0.16, sigma_vx=0.6)
        )
        for key, nm in (("fixed_nuisance", nm_fn), ("builder_nominal", nm_bn)):
            cov = meas.compute_exact_smoothed_pair_cov_v1012(ia, wa, ib, wb, shape, mask, nm, sigma_sm=float(d["sig_sm"]))
            assert cov["psd_ok"] is True
            prof = meas.evaluate_stage6_profile_v1012(
                d["Es_mat"], d["Os_mat"], ia, wa, ib, wb,
                d["mid0_um"], d["n_common_0"], shape, float(d["pitch"]), mask, d["origin_local"],
                cov["sig_e"], cov["sig_o"], sig_sm=float(d["sig_sm"]), w_grid=d["w_grid"],
            )
            assert np.allclose([prof["gof_even_joint"], prof["gof_odd_joint"]], r[key], atol=1e-10, rtol=0.0)


def test_noise_estimator_recovers_white_halfway_wrapped_gaussian_and_abstains_on_mismatch() -> None:
    from vesuvius_lab import round10_11_v2_builder as v2
    from scipy.ndimage import gaussian_filter as gf3

    shape = (24, 96, 96)
    rng = np.random.default_rng(777)

    # Helper to construct clean trilinear stencils on `on_centres` (phase=0.0) and `half_way` (phase=0.5)
    def sample_plane(vol: np.ndarray, z_off: float, phase: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = 64, 64
        yy, xx = np.indices((h, w), dtype=np.float64)
        ys = 16.0 + yy + phase
        xs = 16.0 + xx + phase
        zs = np.full((h, w), 10.0 + z_off, dtype=np.float64)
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
                    ids[..., slot] = (z0 + dz) * (shape[1] * shape[2]) + (y0 + dy) * shape[2] + (x0 + dx)
                    wts[..., slot] = ww
                    slot += 1
        return val, ids, wts

    indep_m = np.ones((64, 64), dtype=bool)
    empty_forbid = np.empty(0, dtype=np.int64)

    # 1. Pure white noise (`bg_var = 0.16`) on BOTH on_centres (0.0) and half_way (0.5)
    vol_w = rng.normal(0.0, 0.4, size=shape)
    for phase in (0.0, 0.5):
        v0, i0, w0 = sample_plane(vol_w, 0.0, phase)
        v1, i1, w1 = sample_plane(vol_w, 1.0, phase)
        v2_, i2, w2 = sample_plane(vol_w, 2.0, phase)
        res = meas.estimate_raw_3d_noise_stencil_aware_v1012(
            v0, v1, v2_, i0, w0, i1, w1, i2, w2, indep_m, empty_forbid, shape
        )
        assert res["identifiable"] is True, res
        assert res["noise_model"].kind == "white", (phase, res)
        assert abs(res["bg_var_hat"] - 0.16) / 0.16 < 0.12, (phase, res)

    # 2. V2 wrapped-Gaussian sigma=0.6 noise (`bg_var = 0.16`) -> MUST select gaussian (NOT exp!)
    raw = rng.normal(0.0, 1.0, size=shape)
    filt = gf3(raw, sigma=0.6, mode="wrap")
    filt = filt * (0.4 / float(np.std(filt)))
    v0, i0, w0 = sample_plane(filt, 0.0, 0.5)
    v1, i1, w1 = sample_plane(filt, 1.0, 0.5)
    v2_, i2, w2 = sample_plane(filt, 2.0, 0.5)
    res_g = meas.estimate_raw_3d_noise_stencil_aware_v1012(
        v0, v1, v2_, i0, w0, i1, w1, i2, w2, indep_m, empty_forbid, shape
    )
    assert res_g["identifiable"] is True, res_g
    assert res_g["noise_model"].kind == "gaussian", res_g
    # Note: discrete wrapped Gaussian filter sigma=0.6 yields effective covariance sigma_corr ~ sqrt(2)*0.6 = 0.85
    assert 0.55 <= res_g["noise_model"].sigma_corr <= 1.15, res_g
    assert abs(res_g["bg_var_hat"] - 0.16) / 0.16 < 0.30, res_g

    # 3. Severe periodic texture contamination -> MUST fail closed as unidentified noise
    yy, xx = np.indices((shape[1], shape[2]), dtype=np.float64)
    stripe = np.broadcast_to(np.sin(2.0 * math.pi * xx / 4.0)[None, :, :], shape)
    v0, i0, w0 = sample_plane(stripe, 0.0, 0.0)
    v1, i1, w1 = sample_plane(stripe, 1.0, 0.0)
    v2_, i2, w2 = sample_plane(stripe, 2.0, 0.0)
    # Use alternating sign across z so d2 does not annihilate the stripe
    v1 = -v1
    res_bad = meas.estimate_raw_3d_noise_stencil_aware_v1012(
        v0, v1, v2_, i0, w0, i1, w1, i2, w2, indep_m, empty_forbid, shape
    )
    assert res_bad["identifiable"] is False
    assert res_bad["reason"] == meas.ABSTAIN_NOISE_UNIDENTIFIED_MISMATCH
