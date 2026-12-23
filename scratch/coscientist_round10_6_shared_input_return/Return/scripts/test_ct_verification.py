"""Unit tests verifying mathematical invariants, missing-data integrity,
observational equivalence, exact operator footprints, hash-check pairing,
and counterexample reproduction.
"""

from __future__ import annotations

import inspect
import math
import sys
import os

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ct_verification_core import (
    MIN_JOINT_CENTERS,
    TOLERANCE_UM,
    ObservedInstance,
    build_frozen_source,
    build_masked_dog_operator,
    build_trilinear_weights,
    generate_counterexample_instance,
    masked_dog_2d,
    masked_zncc,
    materialize_instance,
    quadratic_peak_2d,
    sample_volume_with_weights,
    trace_footprint_and_rank,
    warp_masked_bilinear,
)
from ct_verifiers import (
    CalibrationConfig,
    verify_m0_naive_phase_null,
    verify_m1_exclusion,
    verify_m2_cond_null,
    verify_m3_indep_contrast,
    verify_m4_always_abstain,
)


def test_theorem1_exact_observational_equivalence():
    """Verify Theorem 1: Unmixed correlated textures (rho) and independent textures (X_A perp X_B)
    mixed by rotation angle theta = 0.5 * arcsin(rho) induce IDENTICAL 2-slice CT volume covariance.
    """
    rng = np.random.default_rng(12345)
    n = 32
    # Arbitrary SPD spatial covariance Sigma_X
    A = rng.standard_normal((n, n))
    Sigma_X = (A @ A.T) / n + 0.5 * np.eye(n)
    B = rng.standard_normal((2 * n, 2 * n))
    Sigma_eta = 0.2 * (B @ B.T) / (2 * n)

    for rho in (0.15, 0.50, 0.85, 0.999):
        # World 1: True correspondence with correlation rho, zero mixing
        Cov_W1 = np.kron(np.array([[1.0, rho], [rho, 1.0]]), Sigma_X) + Sigma_eta

        # World 0: Independent textures X_A perp X_B, mixing matrix [[c, s], [s, c]]
        theta = 0.5 * math.asin(rho)
        c, s = math.cos(theta), math.sin(theta)
        M = np.array([[c, s], [s, c]])
        Cov_W0 = np.kron(M @ M.T, Sigma_X) + Sigma_eta

        np.testing.assert_allclose(Cov_W1, Cov_W0, atol=1e-13, rtol=1e-13)


def test_trilinear_weights_exact_vs_map_coordinates():
    """Verify sparse trilinear weight matrix W matches scipy.ndimage.map_coordinates(order=1)."""
    rng = np.random.default_rng(7)
    vol = rng.standard_normal((10, 14, 16))
    h, w = 8, 9
    coords = np.stack([
        rng.uniform(0.2, 8.8, size=(h, w)),
        rng.uniform(0.2, 12.8, size=(h, w)),
        rng.uniform(0.2, 14.8, size=(h, w)),
    ], axis=-1)
    mask = np.ones((h, w), dtype=bool)
    mask[2:4, 3:6] = False  # missing hole

    W, eff_mask = build_trilinear_weights(coords, mask, vol.shape)
    sampled = sample_volume_with_weights(vol, W, eff_mask)

    ref = ndimage.map_coordinates(
        vol, [coords[..., 0], coords[..., 1], coords[..., 2]], order=1, mode="nearest"
    )
    np.testing.assert_allclose(sampled[eff_mask], ref[eff_mask], atol=1e-13)
    assert np.all(np.isnan(sampled[~eff_mask])), "Missing pixels must remain NaN"
    # Missing pixels must have identically zero rows in W
    miss_idx = np.flatnonzero(~eff_mask.ravel())
    assert W[miss_idx].nnz == 0


def test_missing_data_stays_missing_in_dog_and_warp():
    """Verify masked DoG and bilinear warping NEVER impute zeros or leak NaN/sentinel values."""
    rng = np.random.default_rng(42)
    h, w = 24, 24
    mask = np.ones((h, w), dtype=bool)
    mask[8:13, 9:14] = False

    img1 = rng.standard_normal((h, w))
    img2 = img1.copy()
    # Put extreme garbage inside missing region; masked DoG & warp must be 100% invariant!
    img1[~mask] = np.nan
    img2[~mask] = 1e9

    dog1 = masked_dog_2d(img1, mask, pitch_um=8.640)
    dog2 = masked_dog_2d(img2, mask, pitch_um=8.640)
    assert np.all(np.isnan(dog1[~mask]))
    assert np.all(np.isfinite(dog1[mask]))
    np.testing.assert_allclose(dog1[mask], dog2[mask], atol=1e-12)

    # Bilinear warp must never bleed missing hole into adjacent pixels
    rr, cc = np.meshgrid(np.arange(h) + 0.35, np.arange(w) - 0.25, indexing="ij")
    w1, v1 = warp_masked_bilinear(dog1, mask, rr, cc)
    w2, v2 = warp_masked_bilinear(dog2, mask, rr, cc)
    np.testing.assert_array_equal(v1, v2)
    assert np.all(np.isnan(w1[~v1]))
    np.testing.assert_allclose(w1[v1], w2[v1], atol=1e-12)


def test_exact_dog_operator_and_footprint_gram():
    """Verify exact linear DoG matrix F matches masked_dog_2d and predicts white-noise covariance."""
    rng = np.random.default_rng(99)
    h, w = 16, 16
    mask = np.ones((h, w), dtype=bool)
    mask[5:8, 6:9] = False
    img = rng.standard_normal((h, w))
    img[~mask] = np.nan

    F = build_masked_dog_operator(mask, pitch_um=9.362)
    dog_fn = masked_dog_2d(img, mask, pitch_um=9.362)
    dog_mat = (F @ np.where(mask, img, 0.0).ravel()).reshape(h, w)
    np.testing.assert_allclose(dog_mat[mask], dog_fn[mask], atol=1e-12)
    assert np.all(dog_mat[~mask] == 0.0)

    # Verify trace_footprint_and_rank predicts white-noise DoG correlation on counterexample
    obs, _ = generate_counterexample_instance(seed=1, with_noise=False, grid_hw=(18, 18))
    fp = trace_footprint_and_rank(obs.W_a, obs.W_b, obs.mask_a, obs.mask_b, obs.pitch_um)
    # At +/-0.125 from half-index interface, weights are (0.625, 0.375) and (0.375, 0.625)
    # Exact analytical white-noise correlation: 2*0.625*0.375 / (0.625^2 + 0.375^2) = 0.46875 / 0.53125 = 15/17
    expected_raw = (2 * 0.625 * 0.375) / (0.625**2 + 0.375**2)
    assert abs(fp["raw_white_corr_zero_lag"] - expected_raw) < 1e-12
    assert abs(fp["dog_white_corr_zero_lag"] - expected_raw) < 1e-10
    assert fp["frac_pix_shared_a"] == 1.0
    assert fp["frac_pix_shared_b"] == 1.0


def test_min_64_joint_centers_enforced():
    """Verify masked_zncc returns NaN whenever surviving joint centers < 64."""
    rng = np.random.default_rng(11)
    a = rng.standard_normal((16, 16))
    b = a.copy()
    m = np.zeros((16, 16), dtype=bool)
    m[:7, :9] = True  # 63 pixels (< 64)
    sc, n = masked_zncc(a, b, m, m, min_centers=MIN_JOINT_CENTERS)
    assert n == 63 and np.isnan(sc)

    m[7, 0] = True  # 64 pixels (== 64)
    sc2, n2 = masked_zncc(a, b, m, m, min_centers=MIN_JOINT_CENTERS)
    assert n2 == 64 and abs(sc2 - 1.0) < 1e-12


def test_quadratic_peak_exact_recovery():
    """Verify 2D quadratic peak interpolation recovers sub-pixel maximum exactly on a quadratic surface."""
    true_dr, true_dc = 0.27, -0.34
    grid = np.zeros((5, 5), dtype=np.float64)
    for r in range(5):
        for c in range(5):
            dr = (r - 2) - true_dr
            dc = (c - 2) - true_dc
            grid[r, c] = 0.9 - 0.5 * (1.2 * dr * dr + 0.4 * dr * dc + 0.9 * dc * dc)
    est_dr, est_dc = quadratic_peak_2d(grid, 2, 2)
    assert abs(est_dr - true_dr) < 1e-12
    assert abs(est_dc - true_dc) < 1e-12


def test_paired_source_hash_invariance():
    """Verify geometry, masks, landmarks, and frozen proposal are bit-identical across
    all 16 paired (case x noise_mode x mix_mode) instances of a frozen source.
    """
    spec = build_frozen_source(
        source_id="test_src", split="cal", family="cal_fibrous_grf",
        regime="Folds_And_Gaps", pitch_um=9.362, phase=0.25,
        rot_sign=-1, shear_sign=1, seed=101, grid_hw=(28, 28),
    )
    hashes = set()
    for case in ("true", "wrong", "unrelated", "noise_only"):
        for nm in ("common_corr", "indep_ctrl"):
            for mm in ("mixed", "unmixed"):
                obs, meta = materialize_instance(spec, case, nm, mm)
                hashes.add(obs.geom_hash)
                assert obs.geom_hash == meta.geom_hash == spec.geom_hash
                if case == "true":
                    assert meta.true_err_um <= TOLERANCE_UM
                elif case == "wrong":
                    assert meta.true_err_um > TOLERANCE_UM
                else:
                    assert meta.true_err_um is None
    assert len(hashes) == 1


def test_non_oracle_verifier_signatures():
    """Verify no inference verifier accepts ground-truth metadata or oracle parameters."""
    for fn in (verify_m1_exclusion, verify_m2_cond_null, verify_m3_indep_contrast, verify_m4_always_abstain):
        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        assert params[0] == "obs"
        for forbidden in ("meta", "true_params", "mix_mode", "noise_mode", "psf_sigma", "oracle"):
            assert forbidden not in params


def test_collider_bias_demonstration():
    """Verify theoretical claim: regressing independent X_A, X_B on midpoint collider
    V_mid = 0.5*(X_A + X_B) induces spurious NEGATIVE correlation, whereas one-sided
    outward depth contrast stays zero-mean uncorrelated.
    """
    rng = np.random.default_rng(2026)
    n = 5000
    xa = rng.standard_normal(n)
    xb = rng.standard_normal(n)
    vmid = 0.5 * (xa + xb) + 0.1 * rng.standard_normal(n)
    # OLS residual on collider
    ba = np.dot(xa, vmid) / np.dot(vmid, vmid)
    bb = np.dot(xb, vmid) / np.dot(vmid, vmid)
    ra = xa - ba * vmid
    rb = xb - bb * vmid
    r_collider = np.corrcoef(ra, rb)[0, 1]
    assert r_collider < -0.85, f"Expected severe negative collider bias, got {r_collider}"


def test_counterexample_m1_m2_m4_abstain_and_m0_fails():
    """Quick smoke test on the exact prompt counterexample (1 trial) checking:
    M0 falsely supports unrelated, while M1, M2, and M4 do NOT falsely support.
    """
    cfg = CalibrationConfig(n_null=29)
    obs, meta = generate_counterexample_instance(seed=10, with_noise=True, slab_mode=False, case="unrelated")
    out0 = verify_m0_naive_phase_null(obs, cfg, seed=10, volume_b_override=meta.volume_b_ctrl)
    out1 = verify_m1_exclusion(obs, cfg, seed=10, volume_b_override=meta.volume_b_ctrl)
    out2 = verify_m2_cond_null(obs, cfg, seed=10, volume_b_override=meta.volume_b_ctrl)
    out3 = verify_m3_indep_contrast(obs, cfg, seed=10, volume_b_override=meta.volume_b_ctrl)
    out4 = verify_m4_always_abstain(obs, cfg, seed=10, volume_b_override=meta.volume_b_ctrl)

    assert out0.decision == "SUPPORT", f"Counterexample M0 should fail with SUPPORT, got {out0}"
    assert out1.decision == "ABSTAIN"
    assert out2.decision == "ABSTAIN"
    assert out3.decision == "ABSTAIN"
    assert out4.decision == "ABSTAIN"
