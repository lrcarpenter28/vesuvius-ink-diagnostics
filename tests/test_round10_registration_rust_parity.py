"""Numerical & scientific-decision parity tests for `vesuvius_fast` Round-10 registration kernels (`0.00 CU`)."""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

from vesuvius_lab import round10_registration_accel as accel
from vesuvius_lab.round10_5_registration import (
    _evaluate_buffered_zncc_surface_harmonized,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_8_registration import (
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)
from vesuvius_lab.round10_10_registration import (
    RESERVED_UNSPENT_VALIDATION_ROOT,
    evaluate_exp1010_physical_anchor_shadow,
)

# Strictly disjoint dev test namespace (never touches 1070000 or 1080000!)
DEV_RUST_TEST_NS = 1069599
assert DEV_RUST_TEST_NS not in (RESERVED_UNSPENT_VALIDATION_ROOT, 1080000)

pytestmark = pytest.mark.skipif(
    accel.resolve_registration_backend("auto") != "rust",
    reason="vesuvius_fast registration kernels not compiled in this venv; build via maturin develop --release",
)


def test_rust_registration_backend_available() -> None:
    assert accel.resolve_registration_backend("rust") == "rust"
    assert accel.resolve_registration_backend("auto") == "rust"
    assert accel.resolve_registration_backend("python") == "python"


@pytest.mark.parametrize(
    "ny,nx,pitch_um,angle_rad,contrast",
    [
        (48, 64, 8.640, 0.37, 1.0),
        (96, 128, 9.362, 1.21, 0.90),
        (64, 256, 8.640, 2.55, 0.65),
    ],
)
def test_voronoi_cellular_field_exact_bit_and_rng_parity(
    ny: int,
    nx: int,
    pitch_um: float,
    angle_rad: float,
    contrast: float,
) -> None:
    cv = load_coscientist_verifier_readonly()
    rng_py = np.random.default_rng(np.random.SeedSequence([DEV_RUST_TEST_NS, ny, nx]))
    rng_rs = np.random.default_rng(np.random.SeedSequence([DEV_RUST_TEST_NS, ny, nx]))

    f_py = cv._generate_2d_texture_field(
        rng_py,
        "F3_voronoi_cellular",
        ny,
        nx,
        pitch_um,
        fiber_angle_rad=angle_rad,
        contrast_scale=contrast,
    )
    f_rs = accel.generate_voronoi_cellular_field_dual(
        rng_rs,
        ny,
        nx,
        pitch_um,
        fiber_angle_rad=angle_rad,
        contrast_scale=contrast,
        backend="rust",
    )

    max_diff = float(np.max(np.abs(f_py - f_rs)))
    assert max_diff <= 1e-14, f"Voronoi field drifted: max_diff={max_diff}"
    # RNG state after texture generation MUST be 100% identical!
    assert rng_py.bit_generator.state == rng_rs.bit_generator.state
    assert float(rng_py.standard_normal()) == float(rng_rs.standard_normal())


def test_d2_exact_stencil_var_factor_parity() -> None:
    rng = np.random.default_rng(DEV_RUST_TEST_NS + 11)
    for h, w, max_id in ((40, 40, 1200), (80, 90, 5000)):
        ids0 = rng.integers(-1, max_id, size=(h, w, 8), dtype=np.int64)
        ids1 = rng.integers(-1, max_id, size=(h, w, 8), dtype=np.int64)
        ids2 = rng.integers(-1, max_id, size=(h, w, 8), dtype=np.int64)
        # Force realistic stencil sharing across layers 0, 1, 2
        ids1[..., :3] = ids0[..., :3]
        ids2[..., 2:5] = ids1[..., 2:5]
        wts0 = rng.random((h, w, 8), dtype=np.float32)
        wts1 = rng.random((h, w, 8), dtype=np.float32)
        wts2 = rng.random((h, w, 8), dtype=np.float32)
        mask = rng.random((h, w)) > 0.25

        v_py = accel.d2_exact_stencil_var_factor_dual(ids0, wts0, ids1, wts1, ids2, wts2, mask, backend="python")
        v_rs = accel.d2_exact_stencil_var_factor_dual(ids0, wts0, ids1, wts1, ids2, wts2, mask, backend="rust")
        assert abs(v_py - v_rs) <= 1e-13, f"d2 stencil var mismatch: py={v_py} vs rs={v_rs}"


def test_lag_zncc_and_gauss_newton_affine_kernels_parity() -> None:
    cv = load_coscientist_verifier_readonly()
    rng = np.random.default_rng(DEV_RUST_TEST_NS + 22)
    pitch = 8.640
    nz, n_xy, mid, dz = 12, 112, 5.5, 2.20
    tex = accel.generate_voronoi_cellular_field_dual(rng, n_xy, n_xy, pitch, fiber_angle_rad=0.6, backend="rust")
    shifted = ndi.shift(tex, (15.0 / pitch, -9.0 / pitch), order=3, mode="reflect")
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.45)))[:, None, None]
    vol = (1.0 - p_z) * tex + p_z * shifted + rng.normal(0.0, 0.35, size=(nz, n_xy, n_xy))

    sa = cv._build_surface_grid("A", vol, pitch, pitch, 380.0, pitch * (mid - 0.5 * dz))
    sb = cv._build_surface_grid("B", vol, pitch, pitch, 380.0, pitch * (mid + 0.5 * dz))
    tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
    prop = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)

    dog_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, sa, sb, tgt, prop, use_dog=True, search_radius_um=65.0, min_joint_pixels=64, src_filter_mask=ma, dst_filter_mask=mb
    )
    from vesuvius_lab.round10_7_registration import _precompute_vectorized_shifts

    sv = _precompute_vectorized_shifts(dog_surf, sb)
    em = dog_surf["eval_mask_src"]
    a_vec = dog_surf["field_src"][em]
    n_grid = len(dog_surf["offsets_1d"])

    g_py = accel.vectorized_lag_zncc_grid_dual(a_vec, dog_surf["field_dst"], dict(sv), n_grid, backend="python")
    g_rs = accel.vectorized_lag_zncc_grid_dual(a_vec, dog_surf["field_dst"], dict(sv), n_grid, backend="rust")
    assert np.array_equal(np.isnan(g_py), np.isnan(g_rs))
    fin = np.isfinite(g_py)
    assert float(np.max(np.abs(g_py[fin] - g_rs[fin]))) <= 1e-13

    suv = sa.uv_coords_um[em]
    uv_orig = np.mean(suv, axis=0)
    uv_scale = max(float(np.std(suv - uv_orig)), 20.0)
    un = (suv - uv_orig) / uv_scale
    gy_px, gx_px = np.gradient(dog_surf["field_dst"])
    gx_um, gy_um = gx_px / float(dog_surf["step_um"]), gy_px / float(dog_surf["step_um"])
    starts = [(0.0, 0.0), (-9.0, 15.0)]

    # Test unconstrained interior fit AND linear-bound cap hit (`max_lin_frob=0.01`)
    for mlf in (0.28, 0.01):
        aff_py = accel.fast_constrained_affine_fit_dual(
            a_vec, un, uv_scale, dog_surf["base_dst_uv"], sb, dog_surf["field_dst"], gx_um, gy_um, dog_surf["valid_dst"],
            starts, max_lin_frob=mlf, backend="python",
        )
        aff_rs = accel.fast_constrained_affine_fit_dual(
            a_vec, un, uv_scale, dog_surf["base_dst_uv"], sb, dog_surf["field_dst"], gx_um, gy_um, dog_surf["valid_dst"],
            starts, max_lin_frob=mlf, backend="rust",
        )
        assert aff_py["valid"] == aff_rs["valid"]
        assert np.array_equal(aff_py["bok"], aff_rs["bok"])
        assert float(np.max(np.abs(aff_py["theta"] - aff_rs["theta"]))) <= 1e-11
        assert abs(aff_py["r_warp"] - aff_rs["r_warp"]) <= 1e-12
        assert abs(aff_py["lin_frob"] - aff_rs["lin_frob"]) <= 1e-12

    w_vec = rng.integers(0, 4, size=a_vec.size).astype(np.float64)
    th_py, r_py, ok_py = accel.weighted_gauss_newton_affine_refit_dual(
        a_vec, w_vec, un, uv_scale, dog_surf["base_dst_uv"], sb, dog_surf["field_dst"], gx_um, gy_um, dog_surf["valid_dst"],
        aff_py["theta"], backend="python",
    )
    th_rs, r_rs, ok_rs = accel.weighted_gauss_newton_affine_refit_dual(
        a_vec, w_vec, un, uv_scale, dog_surf["base_dst_uv"], sb, dog_surf["field_dst"], gx_um, gy_um, dog_surf["valid_dst"],
        aff_py["theta"], backend="rust",
    )
    assert ok_py == ok_rs
    assert abs(r_py - r_rs) <= 1e-12
    assert float(np.max(np.abs(th_py - th_rs))) <= 1e-11


def test_context_v9_decoy_and_search_null_kernels_parity() -> None:
    rng = np.random.default_rng(DEV_RUST_TEST_NS + 33)
    h, w = 160, 512
    db_full = rng.standard_normal((h, w))
    mb_full = np.ones((h, w), dtype=bool)
    mb_full[0:10, 0:20] = False
    ta = rng.standard_normal(32 * 32)
    ta = (ta - float(ta.mean())) / float(ta.std())
    boxes = [(y0, y0 + 32, x0, x0 + 32) for y0 in (32, 64, 96) for x0 in range(40, 440, 32)]

    m_py = accel.context_decoy_zncc_maxima_dual(ta, db_full, mb_full, boxes, max_lag=6, backend="python")
    m_rs = accel.context_decoy_zncc_maxima_dual(ta, db_full, mb_full, boxes, max_lag=6, backend="rust")
    assert m_py.shape == m_rs.shape and m_py.size > 20
    assert float(np.max(np.abs(m_py - m_rs))) <= 1e-13

    # Both full-mask and partial-mask search-aware surrogate paths
    surr_all = rng.standard_normal((127, 32, 32))
    shift_full = []
    for _ in range(25):
        b = rng.standard_normal(1024)
        b = (b - float(b.mean())) / float(b.std())
        shift_full.append((np.ones((32, 32), dtype=bool), b))
    s_py = accel.context_search_null_maxima_dual(surr_all, shift_full, backend="python")
    s_rs = accel.context_search_null_maxima_dual(surr_all, shift_full, backend="rust")
    assert float(np.max(np.abs(s_py - s_rs))) <= 1e-13

    shift_part = []
    for _ in range(15):
        ok = (rng.random((32, 32)) > 0.15)
        b = rng.standard_normal(int(np.count_nonzero(ok)))
        b = (b - float(b.mean())) / float(b.std())
        shift_part.append((ok, b))
    sp_py = accel.context_search_null_maxima_dual(surr_all, shift_part, backend="python")
    sp_rs = accel.context_search_null_maxima_dual(surr_all, shift_part, backend="rust")
    assert float(np.max(np.abs(sp_py - sp_rs))) <= 1e-13


def test_end_to_end_exp1010_and_cvq_decision_parity() -> None:
    """Verify full `exp1010` + 4-fold `CVQ` decision, reason, and CI parity across true/wrong/common cases."""
    cv = load_coscientist_verifier_readonly()
    sys.path.insert(0, str(Path("reports/round10_10_gaal_review/round10_11_dev").resolve()))
    import gaal11_shadow_repairs as SR

    rng = np.random.default_rng(DEV_RUST_TEST_NS + 44)
    pitch = 8.640
    nz, n_xy, mid, dz = 12, 135, 5.5, 0.85
    a = accel.generate_voronoi_cellular_field_dual(rng, n_xy, n_xy, pitch, fiber_angle_rad=0.4, contrast_scale=1.15, backend="rust")
    b = accel.generate_voronoi_cellular_field_dual(rng, n_xy, n_xy, pitch, fiber_angle_rad=1.5, contrast_scale=1.15, backend="rust")
    c_tex = accel.generate_voronoi_cellular_field_dual(rng, n_xy, n_xy, pitch, fiber_angle_rad=0.9, contrast_scale=1.15, backend="rust")
    e = rng.normal(0.0, 0.32, size=(nz, n_xy, n_xy))
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    t18 = ndi.shift(a, (0.0, 18.0 / pitch), order=3, mode="reflect")

    cases = [
        ("shifted_correct", (1.0 - p_z) * a + p_z * t18 + e, np.array([18.0, 0.0]), "SUPPORT"),
        ("shifted_wrong", (1.0 - p_z) * a + p_z * t18 + e, np.array([-16.0, 0.0]), "CONTRADICT"),
        ("static_common", 0.8 * c_tex + 0.2 * ((1.0 - p_z) * a + p_z * b) + e, np.array([0.0, 0.0]), "ABSTAIN"),
    ]

    SR.install_tap()
    try:
        for idx, (label, vol, prop_uv, expected_v) in enumerate(cases):
            prop = cv.ProposalFit("A_to_B", np.eye(2), prop_uv, float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
            sa = cv._build_surface_grid("A", vol, pitch, pitch, 440.0, pitch * (mid - 0.5 * dz))
            sb = cv._build_surface_grid("B", vol, pitch, pitch, 440.0, pitch * (mid + 0.5 * dz))
            tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
            _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
            vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
            sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)

            rec_py, sh_py = SR.evaluate_exp1010_with_shadow(
                vs, sa0, sb0, tgt, prop, surrogate_seed=9100 + idx, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99
            )
            with accel.enable_round10_rust_hotpaths():
                rec_rs, sh_rs = SR.evaluate_exp1010_with_shadow(
                    vs, sa0, sb0, tgt, prop, surrogate_seed=9100 + idx, src_buffered_mask=ma, dst_buffered_mask=mb, n_null=99
                )

            assert rec_py["verdict"] == expected_v, f"{label}: expected {expected_v}, got {rec_py['verdict']} ({rec_py['reason']})"
            assert rec_py["verdict"] == rec_rs["verdict"], f"{label}: exp1010 verdict mismatch"
            assert rec_py["reason"] == rec_rs["reason"], f"{label}: exp1010 reason mismatch"
            assert sh_py["verdict"] == sh_rs["verdict"], f"{label}: CVQ shadow verdict mismatch"
            assert sh_py["reason"] == sh_rs["reason"], f"{label}: CVQ shadow reason mismatch"
            if rec_py["error_estimate_um"] is not None:
                assert abs(float(rec_py["error_estimate_um"]) - float(rec_rs["error_estimate_um"])) <= 1e-4
                assert abs(float(rec_py["error_ci_low_um"]) - float(rec_rs["error_ci_low_um"])) <= 1e-4
                assert abs(float(rec_py["error_ci_high_um"]) - float(rec_rs["error_ci_high_um"])) <= 1e-4
    finally:
        SR.remove_tap()
