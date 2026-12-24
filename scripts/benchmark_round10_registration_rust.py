"""Reproducible `0.00 CU` Benchmark & Parity Report for `vesuvius_fast` Round-10 Registration Kernels."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str((REPO_ROOT / "reports/round10_10_gaal_review/round10_11_dev").resolve()))

from vesuvius_lab import round10_registration_accel as accel
from vesuvius_lab import rust_accel
from vesuvius_lab.round10_5_registration import (
    _evaluate_buffered_zncc_surface_harmonized,
    load_coscientist_verifier_readonly,
    trace_buffered_target_evaluation_voxels,
)
from vesuvius_lab.round10_7_registration import _precompute_vectorized_shifts
from vesuvius_lab.round10_8_registration import (
    make_unified_dense_ray_sampler,
    reobserve_surfaces_with_unified_ray_d0,
)
from vesuvius_lab.round10_10_registration import (
    RESERVED_UNSPENT_VALIDATION_ROOT,
    assert_round10_10_dir_coordinate_free,
)
import gaal11_shadow_repairs as SR


BENCH_DEV_NS = 1069598
assert BENCH_DEV_NS not in (RESERVED_UNSPENT_VALIDATION_ROOT, 1080000)


def run_benchmark() -> dict[str, Any]:
    proc = psutil.Process()
    cv = load_coscientist_verifier_readonly()
    status = rust_accel.vesuvius_fast_status()
    assert status["available"], "vesuvius_fast must be built and installed!"

    results: dict[str, Any] = {
        "schema_version": "round10_rust_registration_benchmark_v1",
        "cloud_cu_spent": 0.0,
        "reserved_roots_touched": False,
        "vesuvius_fast_metadata": status["metadata"],
        "kernels": {},
    }

    # 1. F3_voronoi_cellular strip (160 x 1024, context verifier size: n_cells = 6,039)
    rng_py = np.random.default_rng(np.random.SeedSequence([BENCH_DEV_NS, 1]))
    rng_rs = np.random.default_rng(np.random.SeedSequence([BENCH_DEV_NS, 1]))
    # Warmup
    _ = accel.generate_voronoi_cellular_field_dual(
        np.random.default_rng(1), 32, 32, 8.640, fiber_angle_rad=0.3, backend="rust"
    )
    t0 = time.perf_counter()
    f_py = cv._generate_2d_texture_field(rng_py, "F3_voronoi_cellular", 160, 1024, 8.640, fiber_angle_rad=0.42)
    t_py_f3 = time.perf_counter() - t0
    gc.collect()

    t0 = time.perf_counter()
    f_rs = accel.generate_voronoi_cellular_field_dual(
        rng_rs, 160, 1024, 8.640, fiber_angle_rad=0.42, backend="rust"
    )
    t_rs_f3 = time.perf_counter() - t0
    f3_max_diff = float(np.max(np.abs(f_py - f_rs)))
    assert f3_max_diff <= 1e-14 and rng_py.bit_generator.state == rng_rs.bit_generator.state
    results["kernels"]["F3_voronoi_cellular_160x1024"] = {
        "python_sec": round(t_py_f3, 4),
        "rust_sec": round(t_rs_f3, 4),
        "speedup_x": round(t_py_f3 / max(t_rs_f3, 1e-6), 2),
        "max_abs_diff": f3_max_diff,
        "rng_state_identical": True,
    }

    # 2. _d2_exact_stencil_var_factor (16 calls)
    rng_d2 = np.random.default_rng(BENCH_DEV_NS + 2)
    ids0 = rng_d2.integers(-1, 6000, size=(120, 120, 8), dtype=np.int64)
    ids1 = rng_d2.integers(-1, 6000, size=(120, 120, 8), dtype=np.int64)
    ids2 = rng_d2.integers(-1, 6000, size=(120, 120, 8), dtype=np.int64)
    ids1[..., :3] = ids0[..., :3]
    wts0 = rng_d2.random((120, 120, 8), dtype=np.float32)
    wts1 = rng_d2.random((120, 120, 8), dtype=np.float32)
    wts2 = rng_d2.random((120, 120, 8), dtype=np.float32)
    mask_d2 = rng_d2.random((120, 120)) > 0.2

    t0 = time.perf_counter()
    for _ in range(16):
        v_py = accel.d2_exact_stencil_var_factor_dual(ids0, wts0, ids1, wts1, ids2, wts2, mask_d2, backend="python")
    t_py_d2 = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(16):
        v_rs = accel.d2_exact_stencil_var_factor_dual(ids0, wts0, ids1, wts1, ids2, wts2, mask_d2, backend="rust")
    t_rs_d2 = time.perf_counter() - t0
    results["kernels"]["d2_exact_stencil_var_factor_x16"] = {
        "python_sec": round(t_py_d2, 4),
        "rust_sec": round(t_rs_d2, 4),
        "speedup_x": round(t_py_d2 / max(t_rs_d2, 1e-6), 2),
        "max_abs_diff": abs(v_py - v_rs),
    }

    # 3. Microbenchmark of Lag-ZNCC Grid (x300) + Constrained Affine Fit (x250)
    rng_m = np.random.default_rng(BENCH_DEV_NS + 3)
    pitch = 8.640
    nz, n_xy, mid, dz = 12, 135, 5.5, 0.85
    a = accel.generate_voronoi_cellular_field_dual(
        rng_m, n_xy, n_xy, pitch, fiber_angle_rad=0.5, contrast_scale=1.15, backend="rust"
    )
    t18 = ndi.shift(a, (0.0, 18.0 / pitch), order=3, mode="reflect")
    p_z = (1.0 / (1.0 + np.exp(-(np.arange(nz) - mid) / 0.55)))[:, None, None]
    vol = (1.0 - p_z) * a + p_z * t18 + rng_m.normal(0.0, 0.32, size=(nz, n_xy, n_xy))
    prop = cv.ProposalFit("A_to_B", np.eye(2), np.zeros(2), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64))
    sa = cv._build_surface_grid("A", vol, pitch, pitch, 440.0, pitch * (mid - 0.5 * dz))
    sb = cv._build_surface_grid("B", vol, pitch, pitch, 440.0, pitch * (mid + 0.5 * dz))
    tgt = cv._make_target_mask(sa.uv_coords_um, "disk", 95.0)
    _, ma, mb = trace_buffered_target_evaluation_voxels(sa, sb, tgt, prop)
    dog_surf = _evaluate_buffered_zncc_surface_harmonized(
        cv, sa, sb, tgt, prop, use_dog=True, search_radius_um=65.0, min_joint_pixels=64, src_filter_mask=ma, dst_filter_mask=mb
    )
    sv_py = _precompute_vectorized_shifts(dog_surf, sb)
    sv_rs = dict(sv_py)
    em = dog_surf["eval_mask_src"]
    a_vec = dog_surf["field_src"][em]
    n_grid = len(dog_surf["offsets_1d"])

    t0 = time.perf_counter()
    for _ in range(300):
        g_py = accel.vectorized_lag_zncc_grid_dual(a_vec, dog_surf["field_dst"], sv_py, n_grid, backend="python")
    t_py_lag = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(300):
        g_rs = accel.vectorized_lag_zncc_grid_dual(a_vec, dog_surf["field_dst"], sv_rs, n_grid, backend="rust")
    t_rs_lag = time.perf_counter() - t0
    fin = np.isfinite(g_py)
    results["kernels"]["vectorized_lag_zncc_grid_x300"] = {
        "python_sec": round(t_py_lag, 4),
        "rust_sec": round(t_rs_lag, 4),
        "speedup_x": round(t_py_lag / max(t_rs_lag, 1e-6), 2),
        "max_abs_diff": float(np.max(np.abs(g_py[fin] - g_rs[fin]))),
    }

    suv = sa.uv_coords_um[em]
    uv_orig = np.mean(suv, axis=0)
    uv_scale = max(float(np.std(suv - uv_orig)), 20.0)
    un = (suv - uv_orig) / uv_scale
    gy_px, gx_px = np.gradient(dog_surf["field_dst"])
    gx_um, gy_um = gx_px / float(dog_surf["step_um"]), gy_px / float(dog_surf["step_um"])
    starts = [(0.0, 0.0), (18.0, 0.0)]

    t0 = time.perf_counter()
    for _ in range(250):
        aff_py = accel.fast_constrained_affine_fit_dual(
            a_vec, un, uv_scale, dog_surf["base_dst_uv"], sb, dog_surf["field_dst"], gx_um, gy_um, dog_surf["valid_dst"],
            starts, backend="python",
        )
    t_py_aff = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(250):
        aff_rs = accel.fast_constrained_affine_fit_dual(
            a_vec, un, uv_scale, dog_surf["base_dst_uv"], sb, dog_surf["field_dst"], gx_um, gy_um, dog_surf["valid_dst"],
            starts, backend="rust",
        )
    t_rs_aff = time.perf_counter() - t0
    results["kernels"]["fast_constrained_affine_fit_x250"] = {
        "python_sec": round(t_py_aff, 4),
        "rust_sec": round(t_rs_aff, 4),
        "speedup_x": round(t_py_aff / max(t_rs_aff, 1e-6), 2),
        "max_theta_abs_diff": float(np.max(np.abs(aff_py["theta"] - aff_rs["theta"]))),
    }

    # 4. Context V9 Decoy Rank Null (21 tiles x ~85 decoys) & 999-Draw Search-Aware Null (x21 tiles)
    rng_c = np.random.default_rng(BENCH_DEV_NS + 4)
    db_full = rng_c.standard_normal((160, 1024))
    mb_full = np.ones((160, 1024), dtype=bool)
    ta_c = rng_c.standard_normal(1024)
    ta_c = (ta_c - float(ta_c.mean())) / float(ta_c.std())
    boxes = [(y0, y0 + 32, x0, x0 + 32) for y0 in (32, 64, 96) for x0 in range(40, 960, 32)]

    t0 = time.perf_counter()
    for _ in range(21):
        dm_py = accel.context_decoy_zncc_maxima_dual(ta_c, db_full, mb_full, boxes, 6, backend="python")
    t_py_dec = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(21):
        dm_rs = accel.context_decoy_zncc_maxima_dual(ta_c, db_full, mb_full, boxes, 6, backend="rust")
    t_rs_dec = time.perf_counter() - t0
    results["kernels"]["context_v9_decoy_maxima_x21_tiles"] = {
        "python_sec": round(t_py_dec, 4),
        "rust_sec": round(t_rs_dec, 4),
        "speedup_x": round(t_py_dec / max(t_rs_dec, 1e-6), 2),
        "max_abs_diff": float(np.max(np.abs(dm_py - dm_rs))),
    }

    surr_999 = rng_c.standard_normal((999, 32, 32))
    shift_169 = []
    for _ in range(169):
        bv = rng_c.standard_normal(1024)
        bv = (bv - float(bv.mean())) / float(bv.std())
        shift_169.append((np.ones((32, 32), dtype=bool), bv))
    t0 = time.perf_counter()
    for _ in range(10):
        sn_py = accel.context_search_null_maxima_dual(surr_999, shift_169, backend="python")
    t_py_sn = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(10):
        sn_rs = accel.context_search_null_maxima_dual(surr_999, shift_169, backend="rust")
    t_rs_sn = time.perf_counter() - t0
    results["kernels"]["context_v9_search_null_999x169_x10"] = {
        "python_sec": round(t_py_sn, 4),
        "rust_sec": round(t_rs_sn, 4),
        "speedup_x": round(t_py_sn / max(t_rs_sn, 1e-6), 2),
        "max_abs_diff": float(np.max(np.abs(sn_py - sn_rs))),
    }

    # 5. End-to-End `exp1010 + CVQ` 3D Pipeline Row Timing & Exact Decision Parity (4 rows, full 99-draw null)
    vs = make_unified_dense_ray_sampler(vol, vol, pitch_um=pitch)
    sa0, sb0, _ = reobserve_surfaces_with_unified_ray_d0(vs, sa, sb)
    props = [
        cv.ProposalFit("A_to_B", np.eye(2), np.array([18.0, 0.0]), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64)),
        cv.ProposalFit("A_to_B", np.eye(2), np.array([0.0, 0.0]), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64)),
        cv.ProposalFit("A_to_B", np.eye(2), np.array([-16.0, 0.0]), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64)),
        cv.ProposalFit("A_to_B", np.eye(2), np.array([12.5, 0.0]), float("nan"), float("nan"), 0, np.empty(0, dtype=np.int64)),
    ]
    masks = [trace_buffered_target_evaluation_voxels(sa, sb, tgt, p)[1:] for p in props]

    SR.install_tap()
    try:
        py_verdicts = []
        t0 = time.perf_counter()
        for idx, (p_k, (ma_k, mb_k)) in enumerate(zip(props, masks)):
            rec_p, sh_p = SR.evaluate_exp1010_with_shadow(
                vs, sa0, sb0, tgt, p_k, surrogate_seed=8800 + idx, src_buffered_mask=ma_k, dst_buffered_mask=mb_k
            )
            py_verdicts.append((rec_p["verdict"], rec_p["reason"], sh_p["verdict"], sh_p["reason"], rec_p["error_estimate_um"]))
        t_py_e2e = time.perf_counter() - t0
        gc.collect()

        rs_verdicts = []
        t0 = time.perf_counter()
        with accel.enable_round10_rust_hotpaths():
            for idx, (p_k, (ma_k, mb_k)) in enumerate(zip(props, masks)):
                rec_r, sh_r = SR.evaluate_exp1010_with_shadow(
                    vs, sa0, sb0, tgt, p_k, surrogate_seed=8800 + idx, src_buffered_mask=ma_k, dst_buffered_mask=mb_k
                )
                rs_verdicts.append((rec_r["verdict"], rec_r["reason"], sh_r["verdict"], sh_r["reason"], rec_r["error_estimate_um"]))
        t_rs_e2e = time.perf_counter() - t0
    finally:
        SR.remove_tap()

    assert py_verdicts == rs_verdicts, f"End-to-end verdict mismatch: {py_verdicts} vs {rs_verdicts}"
    results["end_to_end_exp1010_plus_cvq_4rows_full99"] = {
        "python_sec": round(t_py_e2e, 4),
        "rust_sec": round(t_rs_e2e, 4),
        "speedup_x": round(t_py_e2e / max(t_rs_e2e, 1e-6), 2),
        "exact_verdict_reason_estimate_match_4_of_4": True,
        "verdicts": [
            {"exp1010": v[0], "exp1010_reason": v[1], "cvq": v[2], "cvq_reason": v[3], "est_um": v[4]}
            for v in rs_verdicts
        ],
    }
    results["peak_rss_mb"] = round(proc.memory_info().rss / 1e6, 2)

    out_dir = REPO_ROOT / "reports/round10_rust_accel_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "round10_rust_registration_benchmark.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    assert_round10_10_dir_coordinate_free(out_dir)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_benchmark()
