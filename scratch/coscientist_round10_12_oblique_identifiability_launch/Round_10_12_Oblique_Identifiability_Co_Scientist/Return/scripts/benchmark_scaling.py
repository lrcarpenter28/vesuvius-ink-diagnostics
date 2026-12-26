"""
CPU Runtime & Peak Memory Scaling Benchmark (N = 10^3 to 10^5 candidate pairs)
for Problem A (M1..M4 + Baselines) and Problem B (Exact Smoothed-Stencil Covariance).

Measures single-candidate latency and peak RSS/tracemalloc footprint on 64x64 and 128x128 patches,
and projects wall-clock CPU hours across 1, 8, and 32 CPU cores for N in {10^3, 10^4, 10^5}.
"""
from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import problem_b_cov as pb
import synthetic_gen as sg
import problem_a_methods as pa

OUT_DIR = SCRIPT_DIR.parent / "data"


def bench_fn(fn, repeats: int = 5):
    # Warm-up
    fn()
    # Clean timing WITHOUT tracemalloc overhead
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    # Separate peak memory trace (1 call)
    tracemalloc.start()
    fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(np.median(ts)), float(np.mean(ts)), peak_bytes / (1024.0 * 1024.0)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    # 1. Problem B scaling across (patch_hw x geometry x noise_kind)
    for hw in (64, 128):
        for curved in (False, True):
            for nk, sc, lp, lperp in [
                ("white", 0.0, 0.0, 0.0),
                ("gaussian", 0.6, 0.0, 0.0),
                ("exp_separable", 0.0, 0.6, 0.6),
            ]:
                ids_a, wts_a, ids_b, wts_b, vs, mask = pb.make_unequal_grid_stencils(
                    patch_hw=hw, lattice_phase="half_way", direction="A_to_B", curved=curved
                )
                nm = pb.NoiseModel(nk, bg_var=1.0, sigma_corr=sc, lambda_par=lp, lambda_perp=lperp)
                med_ms, mean_ms, peak_mb = bench_fn(
                    lambda: pb.exact_smoothed_stencil_cov(ids_a, wts_a, ids_b, wts_b, vs, mask, nm),
                    repeats=5,
                )
                rows.append({
                    "component": f"ProblemB_{'curved' if curved else 'planar'}_{nk}",
                    "patch_hw": hw,
                    "median_ms": med_ms,
                    "mean_ms": mean_ms,
                    "peak_alloc_mb": peak_mb,
                    "n1e3_1core_s": med_ms * 1e3 / 1e3,
                    "n1e4_1core_s": med_ms * 1e4 / 1e3,
                    "n1e5_1core_hr": med_ms * 1e5 / 3.6e6,
                    "n1e5_16core_min": med_ms * 1e5 / (16.0 * 60e3),
                })

    # 2. Problem A methods scaling across 64x64 and 128x128
    for hw in (64, 128):
        spec = sg.SceneSpec(
            scenario="H0_oblique", pitch_um=9.362, patch_hw=hw, curved=False,
            lattice_phase="half_way", direction="A_to_B", noise_kind="gaussian",
            sigma_corr=0.6, bg_var=0.40, share=0.50, slope_um_per_vx=1.0, seed=1012,
        )
        scene = sg.generate_scene(spec)
        cov = pb.exact_smoothed_stencil_cov(
            scene.ids_a, scene.wts_a, scene.ids_b, scene.wts_b,
            scene.vol_shape, scene.mask_2d, scene.noise_model,
        )
        base = pa._base_correspondence_metrics(scene)
        for name, fn in [
            ("Baseline-LagDrop", lambda: pa.method_baseline_lag_drop(scene, base)),
            ("Baseline-LinIntercept", lambda: pa.method_baseline_lin_intercept(scene, base)),
            ("M1-SubspaceProj", lambda: pa.method_m1_subspace_proj(scene, base, cov)),
            ("M2-Matrix5x5GLS", lambda: pa.method_m2_matrix_5x5_gls(scene, base, cov)),
            ("M3-SpectralPhaseIdent", lambda: pa.method_m3_spectral_phase_ident(scene, base, cov)),
            ("M4-StackGLRT", lambda: pa.method_m4_stack_glrt(scene, base, cov)),
        ]:
            med_ms, mean_ms, peak_mb = bench_fn(fn, repeats=5)
            rows.append({
                "component": name,
                "patch_hw": hw,
                "median_ms": med_ms,
                "mean_ms": mean_ms,
                "peak_alloc_mb": peak_mb,
                "n1e3_1core_s": med_ms * 1e3 / 1e3,
                "n1e4_1core_s": med_ms * 1e4 / 1e3,
                "n1e5_1core_hr": med_ms * 1e5 / 3.6e6,
                "n1e5_16core_min": med_ms * 1e5 / (16.0 * 60e3),
            })

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "runtime_memory_scaling.csv"
    df.to_csv(out_csv, index=False)
    print("=== CPU Runtime & Peak Memory Scaling (Single-Thread & Projected N=10^3..10^5) ===")
    print(df.to_markdown(index=False, floatfmt=".2f"))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
