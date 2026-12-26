"""
Comprehensive Unit Test Suite for Round 10.12 (Problem A + Problem B + Synthetic Generator).

Run via:
    python3 -u test_round10_12.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import problem_b_cov as pb
import synthetic_gen as sg
import problem_a_methods as pa


def test_1_trilinear_stencil_partition_of_unity():
    """Every 8-voxel trilinear stencil must sum to 1.0, be non-negative, and reproduce linear fields exactly."""
    ids_a, wts_a, ids_b, wts_b, vs, mask = pb.make_unequal_grid_stencils(
        patch_hw=32, lattice_phase="half_way", direction="A_to_B", curved=True
    )
    assert np.allclose(wts_a.sum(axis=-1), 1.0, atol=1e-6)
    assert np.allclose(wts_b.sum(axis=-1), 1.0, atol=1e-6)
    assert np.all(wts_a >= -1e-6) and np.all(wts_b >= -1e-6)
    assert np.all((ids_a >= 0) & (ids_a < np.prod(vs)))
    assert np.all((ids_b >= 0) & (ids_b < np.prod(vs)))

    # Linear function f(z, y, x) = 1.7*z - 0.5*y + 2.3*x + 4.1 must be interpolated to float32 precision
    Z, Y, X = np.meshgrid(
        np.arange(vs[0], dtype=np.float64),
        np.arange(vs[1], dtype=np.float64),
        np.arange(vs[2], dtype=np.float64),
        indexing="ij",
    )
    vol = 1.7 * Z - 0.5 * Y + 2.3 * X + 4.1
    sampled = pb.sample_volume_stencils(vol, ids_a, wts_a)
    z0, y0, x0, tz, ty, tx = pb.decode_trilinear_stencils(ids_a, wts_a, vs)
    exact = 1.7 * (z0 + tz) - 0.5 * (y0 + ty) + 2.3 * (x0 + tx) + 4.1
    max_err = float(np.max(np.abs(sampled - exact)))
    assert max_err < 1e-5, f"Linear interpolation error {max_err}"
    print(f"[PASS] test_1_trilinear_stencil_partition_of_unity (max_err={max_err:.2e})")


def test_2_problem_b_analytical_white_halfway_3p5x():
    """Verify the analytical (1 + exp(-1/(4*sigma^2)))^2 = 3.5037x single-sheet white half-way swing."""
    sigma = 1.35
    # Analytical ratio of exact smoothed variance to buggy factorized variance at half-way (0.5, 0.5)
    # For a single 2D pixel with equal 4-corner weights 1/4:
    #   buggy: (sum w^2) * kern_e = (1/4) * kern_e
    #   exact: kern_e * (1/4) * (1 + exp(-1/(4*sigma^2)))^2  (infinite interior limit)
    # Wait: the ratio (exact / buggy) for half-way in 2D is (1 + exp(-1/(4*sigma^2)))^2!
    # Wait: let's check both 2D and 3D half-way (with z on integer lattice so z factor=1):
    # At (y, x) = (i+0.5, j+0.5), w_y = (0.5, 0.5) -> w_y*w_y has lags 0 (weight 0.5) and +-1 (weight 0.25 each).
    # Convolved with H(delta) = exp(-delta^2 / (4*sigma^2)):
    #   exact_1d / buggy_1d = (0.5 + 0.5*exp(-1/(4*sigma^2))) / 0.5 = 1 + exp(-1/(4*sigma^2)) = 1.87183
    #   exact_2d / buggy_2d = (1 + exp(-1/(4*sigma^2)))^2 = 3.50374!
    theo_ratio = (1.0 + np.exp(-1.0 / (4.0 * sigma ** 2))) ** 2
    assert abs(theo_ratio - 3.50374) < 1e-4

    # Construct an explicit constant half-way 2D sheet (z=5.0, y=i+0.5, x=j+0.5) inside a 64x64 patch
    hw = 64
    vs = (14, hw + 12, hw + 12)
    yy, xx = np.meshgrid(np.arange(hw, dtype=np.float64) + 6.5, np.arange(hw, dtype=np.float64) + 6.5, indexing="ij")
    coords = np.zeros((1, hw, hw, 3), dtype=np.float64)
    coords[0, :, :, 0] = 5.0
    coords[0, :, :, 1] = yy
    coords[0, :, :, 2] = xx
    ids, wts = pb.build_trilinear_stencils(coords, vs)
    mask = np.ones((hw, hw), dtype=bool)
    nm = pb.NoiseModel("white", bg_var=1.0)
    res_ex = pb.exact_smoothed_stencil_cov(ids, wts, ids, wts, vs, mask, nm, sigma_smooth=sigma, stride=1)
    res_bg = pb.buggy_factorized_cov(ids, wts, ids, wts, vs, mask, nm, sigma_smooth=sigma)
    emp_ratio = float(res_ex.c_aa[0, 0] / res_bg.c_aa[0, 0])
    assert abs(emp_ratio - theo_ratio) / theo_ratio < 0.02, f"emp={emp_ratio:.4f} vs theo={theo_ratio:.4f}"
    print(f"[PASS] test_2_problem_b_analytical_white_halfway_3p5x (emp={emp_ratio:.4f}x vs theo={theo_ratio:.4f}x)")


def test_3_problem_b_exact_symmetry_and_psd_guard():
    """Verify exact symmetry, E+O identity (Sigma_E + Sigma_O = 0.5*(C_AA + C_BB)), and PSD guard trigger."""
    ids_a, wts_a, ids_b, wts_b, vs, mask = pb.make_unequal_grid_stencils(
        patch_hw=32, lattice_phase="half_way", direction="B_to_A", curved=True
    )
    nm = pb.NoiseModel("exp_separable", bg_var=0.7, lambda_par=0.8, lambda_perp=0.5)
    res = pb.exact_smoothed_stencil_cov(ids_a, wts_a, ids_b, wts_b, vs, mask, nm, stride=1)

    assert np.allclose(res.sigma_e, res.sigma_e.T, atol=1e-12)
    assert np.allclose(res.sigma_o, res.sigma_o.T, atol=1e-12)
    # Exact algebraic identity: Sigma_E + Sigma_O = 0.5 * (C_AA + C_BB)
    assert np.allclose(res.sigma_e + res.sigma_o, 0.5 * (res.c_aa + res.c_bb), atol=1e-11)
    # Exact algebraic identity: Sigma_E - Sigma_O = 0.5 * (C_AB + C_AB^T)
    assert np.allclose(res.sigma_e - res.sigma_o, 0.5 * (res.c_ab + res.c_ab.T), atol=1e-11)
    assert res.psd_ok_e and res.psd_ok_o and (not res.abstain_psd)

    # Identical stencils must trigger abstain_psd on Sigma_O
    res_sing = pb.exact_smoothed_stencil_cov(ids_a, wts_a, ids_a, wts_a, vs, mask, nm, stride=1)
    assert res_sing.abstain_psd and (not res_sing.psd_ok_o)
    print(f"[PASS] test_3_problem_b_exact_symmetry_and_psd_guard (condE={res.cond_ratio_e:.4f}, sing_abstain={res_sing.abstain_psd})")


def test_4_generator_determinism_and_landmarks():
    """Verify SeedSequence determinism, y - d(y) = x forward-inverse landmark check, and H0 has None true_shift."""
    for scen in ("H0_oblique", "H1_pure", "H1_static_common", "H1_shift_on_oblique", "H1_tilted"):
        spec = sg.SceneSpec(scenario=scen, pitch_um=9.362, curved=True, true_shift_um=15.0,
                            share=0.50, slope_um_per_vx=1.0, seed=424242)
        s1 = sg.generate_scene(spec)
        s2 = sg.generate_scene(spec)
        assert np.array_equal(s1.a_raw, s2.a_raw) and np.array_equal(s1.b_raw, s2.b_raw)
        assert s1.landmark_roundtrip_err_um < 1e-6, f"Landmark err {s1.landmark_roundtrip_err_um}"
        if scen == "H0_oblique":
            assert (not s1.is_h1) and (s1.true_shift_um is None) and (not s1.proposal_is_correct)
        else:
            assert s1.is_h1 and (s1.true_shift_um is not None) and s1.proposal_is_correct
            assert s1.proposal_median_err_um is not None and s1.proposal_median_err_um < 25.0
    print("[PASS] test_4_generator_determinism_and_landmarks (all 5 scenarios exact roundtrip=0.0 um)")


def test_5_bounded_envelope_compliance():
    """Hard constraint check: all outward normal sampling stations must satisfy 0 <= d_A, d_B <= 3.75 vx."""
    spec = sg.SceneSpec(scenario="H1_pure", seed=99)
    scene = sg.generate_scene(spec)
    assert np.all(scene.stations_vx >= 0.0)
    assert float(np.max(scene.stations_vx)) <= 3.75 + 1e-12
    assert len(scene.stations_vx) == 5
    print(f"[PASS] test_5_bounded_envelope_compliance (stations={scene.stations_vx.tolist()})")


def test_6_noisefree_oblique_slope_and_h1_separation():
    """On ultra-low-noise scenes, H0 oblique must be rejected by M1-M4 and H1_pure certified by M1-M4."""
    # Ultra-low-noise H0 oblique (slope=2.0 um/vx, share=0.80)
    spec_h0 = sg.SceneSpec(scenario="H0_oblique", pitch_um=9.362, noise_kind="white",
                           bg_var=0.02, share=0.80, slope_um_per_vx=2.0, seed=777)
    s_h0 = sg.generate_scene(spec_h0)
    dec_h0, _, _ = pa.evaluate_all_methods(s_h0)
    for m in ("M1-SubspaceProj", "M2-Matrix5x5GLS", "M3-SpectralPhaseIdent", "M4-StackGLRT"):
        assert dec_h0[m].decision == "ABSTAIN", f"{m} leaked on low-noise H0 oblique: {dec_h0[m]}"

    # Ultra-low-noise H1_pure (15 um shift)
    spec_h1 = sg.SceneSpec(scenario="H1_pure", pitch_um=9.362, noise_kind="white",
                           bg_var=0.02, true_shift_um=15.0, share=0.0, slope_um_per_vx=0.0, seed=778)
    s_h1 = sg.generate_scene(spec_h1)
    dec_h1, _, _ = pa.evaluate_all_methods(s_h1)
    for m in ("M1-SubspaceProj", "M2-Matrix5x5GLS", "M3-SpectralPhaseIdent", "M4-StackGLRT"):
        assert dec_h1[m].decision == "SUPPORT", f"{m} missed low-noise H1_pure: {dec_h1[m]}"
    print("[PASS] test_6_noisefree_oblique_slope_and_h1_separation (4/4 ABSTAIN on H0, 4/4 SUPPORT on H1)")


def test_7_kl_nonidentifiability_monotonicity():
    """Analytical KL divergence must be non-negative, increase monotonically with slope on H1_pure,
    and collapse toward 0 with rising Le Cam minimax error floor on H1_shift_on_oblique as share -> 1."""
    kls = [
        pa.analytical_kl_nonidentifiability(9.362, share=0.80, slope_um_per_vx=sl, h1_mode="H1_pure")["d_kl"]
        for sl in (0.1, 0.5, 1.0, 2.0, 3.0)
    ]
    assert all(k >= 0.0 for k in kls)
    assert kls[0] < kls[1] < kls[2] < kls[3] <= kls[4] + 1e-6, f"Non-monotone KL: {kls}"
    # On H1_shift_on_oblique, as share -> 0.98, H1 and H0 share the same dominant oblique mode -> D_KL -> 0
    lim_s50 = pa.analytical_kl_nonidentifiability(9.362, share=0.50, slope_um_per_vx=1.0, h1_mode="H1_shift_on_oblique")
    lim_s995 = pa.analytical_kl_nonidentifiability(9.362, share=0.995, slope_um_per_vx=1.0, h1_mode="H1_shift_on_oblique")
    assert lim_s995["d_kl"] < lim_s50["d_kl"] and lim_s995["d_kl"] < 1.0 and lim_s995["minimax_err_lb_lecam"] > 0.15, (
        f"Expected non-identifiable collapse: {lim_s995}"
    )
    print(
        f"[PASS] test_7_kl_nonidentifiability_monotonicity "
        f"(H1_pure KL={[round(k,1) for k in kls]}, shift_on_oblique s=0.50->0.995 KL={lim_s50['d_kl']:.1f}->{lim_s995['d_kl']:.3f}, "
        f"LeCam_LB={lim_s995['minimax_err_lb_lecam']:.3f})"
    )


if __name__ == "__main__":
    tests = [
        test_1_trilinear_stencil_partition_of_unity,
        test_2_problem_b_analytical_white_halfway_3p5x,
        test_3_problem_b_exact_symmetry_and_psd_guard,
        test_4_generator_determinism_and_landmarks,
        test_5_bounded_envelope_compliance,
        test_6_noisefree_oblique_slope_and_h1_separation,
        test_7_kl_nonidentifiability_monotonicity,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} UNIT TESTS PASSED.")
