"""
Wave 1: Problem B — Exact 2D-Smoothed 3D-Stencil Covariance Validation (5,000 MC draws/cell).

Covers:
  - All 4 cells of ({on_centres, half_way} x {A_to_B, B_to_A}) on 1.08x unequal grids
  - Both geometries: planar and curved (64x64 MC validation + 128x128 deterministic timing/accuracy)
  - 4 noise regimes:
      1. white (bg_var=1.0)
      2. gaussian (sigma_corr=0.6, bg_var=1.0)
      3. exp_iso (exp_separable, lambda_par=0.6, lambda_perp=0.6, bg_var=1.0)
      4. exp_aniso (exp_separable, lambda_par=1.2, lambda_perp=0.4, bg_var=1.0)
  - Total: 32 cells x 5,000 independent 3D noise draws = 160,000 3D noise realizations.
  - Also evaluates singular / ill-conditioned PSD-guarding stress tests (cond_tol=1e-6).

Usage:
  Worker (under run_parallel_command):
      python3 -u run_wave1_problem_b.py --mode worker
  Reduce:
      python3 -u run_wave1_problem_b.py --mode reduce --shard-dir /home/sandbox/workspace/.shards_<id>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import ndimage

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import problem_b_cov as pb

OUT_DIR = SCRIPT_DIR.parent / "data"


def build_cell_grid() -> List[Dict]:
    cells = []
    idx = 0
    noise_specs = [
        ("white", 0.0, 0.0, 0.0),
        ("gaussian", 0.6, 0.0, 0.0),
        ("exp_iso", 0.0, 0.6, 0.6),
        ("exp_aniso", 0.0, 1.2, 0.4),
    ]
    for curved in [False, True]:
        for noise_label, sc, lp, lperp in noise_specs:
            for lattice_phase in ["on_centres", "half_way"]:
                for direction in ["A_to_B", "B_to_A"]:
                    cells.append({
                        "cell_idx": idx,
                        "curved": curved,
                        "geometry": "curved" if curved else "planar",
                        "noise_label": noise_label,
                        "noise_kind": "exp_separable" if noise_label.startswith("exp_") else noise_label,
                        "sigma_corr": sc,
                        "lambda_par": lp,
                        "lambda_perp": lperp,
                        "lattice_phase": lattice_phase,
                        "direction": direction,
                        "patch_hw": 64,
                        "n_draws": 5000,
                    })
                    idx += 1
    return cells


def run_cell(cell: Dict) -> Dict:
    t_cell0 = time.perf_counter()
    ids_a, wts_a, ids_b, wts_b, vol_shape, mask_2d = pb.make_unequal_grid_stencils(
        patch_hw=cell["patch_hw"],
        stations=(0.0, 0.75, 1.75, 2.75, 3.75),
        lattice_phase=cell["lattice_phase"],
        direction=cell["direction"],
        scale_b=1.08,
        curved=cell["curved"],
        sheet_sep_z=1.25,
    )
    nm = pb.NoiseModel(
        kind=cell["noise_kind"],
        bg_var=1.0,
        sigma_corr=cell["sigma_corr"],
        lambda_par=cell["lambda_par"],
        lambda_perp=cell["lambda_perp"],
    )

    # Median runtime of 5 calls for exact fast operator
    ts_exact = []
    cov_exact = None
    for _ in range(5):
        t0 = time.perf_counter()
        cov_exact = pb.exact_smoothed_stencil_cov(
            ids_a, wts_a, ids_b, wts_b, vol_shape, mask_2d, nm, sigma_smooth=1.35
        )
        ts_exact.append((time.perf_counter() - t0) * 1e3)
    exact_ms_64 = float(np.median(ts_exact))

    t0 = time.perf_counter()
    cov_buggy = pb.buggy_factorized_cov(
        ids_a, wts_a, ids_b, wts_b, vol_shape, mask_2d, nm, sigma_smooth=1.35
    )
    buggy_ms_64 = (time.perf_counter() - t0) * 1e3

    # Full-stride (stride=1) deterministic exact reference
    cov_full = pb.exact_smoothed_stencil_cov(
        ids_a, wts_a, ids_b, wts_b, vol_shape, mask_2d, nm, sigma_smooth=1.35, stride=1
    )

    # 128x128 timing + deterministic accuracy vs stride=1
    ids_a128, wts_a128, ids_b128, wts_b128, vs128, m128 = pb.make_unequal_grid_stencils(
        patch_hw=128,
        stations=(0.0, 0.75, 1.75, 2.75, 3.75),
        lattice_phase=cell["lattice_phase"],
        direction=cell["direction"],
        scale_b=1.08,
        curved=cell["curved"],
        sheet_sep_z=1.25,
    )
    ts_128 = []
    cov_128 = None
    for _ in range(3):
        t0 = time.perf_counter()
        cov_128 = pb.exact_smoothed_stencil_cov(
            ids_a128, wts_a128, ids_b128, wts_b128, vs128, m128, nm, sigma_smooth=1.35
        )
        ts_128.append((time.perf_counter() - t0) * 1e3)
    exact_ms_128 = float(np.median(ts_128))

    # 5,000 independent 3D noise draws for empirical MC covariance + per-draw GOF
    n_draws = cell["n_draws"]
    n_st = ids_a.shape[0]
    rng = np.random.default_rng(np.random.SeedSequence([20261012, 101, cell["cell_idx"]]))
    valid = mask_2d.astype(bool)
    k1d = pb.gaussian_1d_kernel(1.35)
    mask_f = mask_2d.astype(np.float64)
    denom = ndimage.convolve1d(mask_f, k1d, axis=0, mode="constant", cval=0.0)
    denom = ndimage.convolve1d(denom, k1d, axis=1, mode="constant", cval=0.0)
    denom = np.maximum(denom, 1e-8)
    m_cnt = float(np.sum(valid))

    inv_e_exact = np.linalg.inv(cov_exact.sigma_e)
    inv_o_exact = np.linalg.inv(cov_exact.sigma_o)
    inv_e_buggy = np.linalg.inv(cov_buggy.sigma_e)
    inv_o_buggy = np.linalg.inv(cov_buggy.sigma_o)

    sum_ee = np.zeros((n_st, n_st), dtype=np.float64)
    sum_oo = np.zeros((n_st, n_st), dtype=np.float64)
    sum_aa = np.zeros((n_st, n_st), dtype=np.float64)
    sum_bb = np.zeros((n_st, n_st), dtype=np.float64)
    sum_ab = np.zeros((n_st, n_st), dtype=np.float64)

    gof_e_exact = np.empty(n_draws, dtype=np.float64)
    gof_o_exact = np.empty(n_draws, dtype=np.float64)
    gof_e_buggy = np.empty(n_draws, dtype=np.float64)
    gof_o_buggy = np.empty(n_draws, dtype=np.float64)

    sqrt_psd = None
    for d in range(n_draws):
        vol, sqrt_psd = pb.generate_correlated_noise_3d(vol_shape, nm, rng, sqrt_psd)
        a_raw = pb.sample_volume_stencils(vol, ids_a, wts_a)
        b_raw = pb.sample_volume_stencils(vol, ids_b, wts_b)
        a_sm = pb.apply_mask_norm_gaussian(a_raw, mask_2d, sigma=1.35, denom=denom)[:, valid]
        b_sm = pb.apply_mask_norm_gaussian(b_raw, mask_2d, sigma=1.35, denom=denom)[:, valid]
        e_sm = 0.5 * (a_sm + b_sm)
        o_sm = 0.5 * (a_sm - b_sm)

        ee = (e_sm @ e_sm.T) / m_cnt
        oo = (o_sm @ o_sm.T) / m_cnt
        sum_ee += ee
        sum_oo += oo
        sum_aa += (a_sm @ a_sm.T) / m_cnt
        sum_bb += (b_sm @ b_sm.T) / m_cnt
        sum_ab += (a_sm @ b_sm.T) / m_cnt

        gof_e_exact[d] = float(np.sum(inv_e_exact * ee))
        gof_o_exact[d] = float(np.sum(inv_o_exact * oo))
        gof_e_buggy[d] = float(np.sum(inv_e_buggy * ee))
        gof_o_buggy[d] = float(np.sum(inv_o_buggy * oo))

    mc_e = sum_ee / n_draws
    mc_o = sum_oo / n_draws
    mc_aa = sum_aa / n_draws
    mc_bb = sum_bb / n_draws
    mc_ab = sum_ab / n_draws

    return {
        "cell_idx": cell["cell_idx"],
        "geometry": cell["geometry"],
        "noise_label": cell["noise_label"],
        "noise_kind": cell["noise_kind"],
        "lattice_phase": cell["lattice_phase"],
        "direction": cell["direction"],
        "n_draws": n_draws,
        "exact_ms_64": exact_ms_64,
        "exact_ms_128": exact_ms_128,
        "buggy_ms_64": buggy_ms_64,
        "stride_used_64": cov_exact.stride_used,
        "stride_used_128": cov_128.stride_used,
        "n_offsets_64": cov_exact.n_offsets,
        "frob_exact_vs_mc_E_pct": 100.0 * pb.rel_frob_err(cov_exact.sigma_e, mc_e),
        "frob_exact_vs_mc_O_pct": 100.0 * pb.rel_frob_err(cov_exact.sigma_o, mc_o),
        "frob_exact_vs_full_E_pct": 100.0 * pb.rel_frob_err(cov_exact.sigma_e, cov_full.sigma_e),
        "frob_exact_vs_full_O_pct": 100.0 * pb.rel_frob_err(cov_exact.sigma_o, cov_full.sigma_o),
        "frob_buggy_vs_mc_E_pct": 100.0 * pb.rel_frob_err(cov_buggy.sigma_e, mc_e),
        "frob_buggy_vs_mc_O_pct": 100.0 * pb.rel_frob_err(cov_buggy.sigma_o, mc_o),
        "frob_exact_vs_mc_AA_pct": 100.0 * pb.rel_frob_err(cov_exact.c_aa, mc_aa),
        "frob_exact_vs_mc_BB_pct": 100.0 * pb.rel_frob_err(cov_exact.c_bb, mc_bb),
        "frob_exact_vs_mc_AB_pct": 100.0 * pb.rel_frob_err(cov_exact.c_ab, mc_ab),
        "gof_E_exact_mean": float(np.mean(gof_e_exact)),
        "gof_E_exact_sd": float(np.std(gof_e_exact, ddof=1)),
        "gof_E_exact_p95": float(np.percentile(gof_e_exact, 95)),
        "gof_O_exact_mean": float(np.mean(gof_o_exact)),
        "gof_O_exact_sd": float(np.std(gof_o_exact, ddof=1)),
        "gof_O_exact_p95": float(np.percentile(gof_o_exact, 95)),
        "gof_E_buggy_mean": float(np.mean(gof_e_buggy)),
        "gof_E_buggy_sd": float(np.std(gof_e_buggy, ddof=1)),
        "gof_E_buggy_p95": float(np.percentile(gof_e_buggy, 95)),
        "gof_O_buggy_mean": float(np.mean(gof_o_buggy)),
        "gof_O_buggy_sd": float(np.std(gof_o_buggy, ddof=1)),
        "gof_O_buggy_p95": float(np.percentile(gof_o_buggy, 95)),
        "tr_ratio_E_exact_vs_mc": float(np.trace(cov_exact.sigma_e) / np.trace(mc_e)),
        "tr_ratio_O_exact_vs_mc": float(np.trace(cov_exact.sigma_o) / np.trace(mc_o)),
        "tr_ratio_E_buggy_vs_mc": float(np.trace(cov_buggy.sigma_e) / np.trace(mc_e)),
        "tr_ratio_O_buggy_vs_mc": float(np.trace(cov_buggy.sigma_o) / np.trace(mc_o)),
        "cond_ratio_E": cov_exact.cond_ratio_e,
        "cond_ratio_O": cov_exact.cond_ratio_o,
        "min_eig_E": cov_exact.min_eig_e,
        "min_eig_O": cov_exact.min_eig_o,
        "abstain_psd": bool(cov_exact.abstain_psd),
        "wall_s": time.perf_counter() - t_cell0,
    }


def run_psd_guard_stress_tests() -> List[Dict]:
    """Verify input-conditioned PSD guarding across singular, near-singular, and nominal regimes."""
    cases = []
    # Case 1: Nominal well-conditioned planar white
    ids_a, wts_a, ids_b, wts_b, vs, mask = pb.make_unequal_grid_stencils(
        patch_hw=64, lattice_phase="half_way", direction="A_to_B", curved=False, sheet_sep_z=1.25
    )
    res = pb.exact_smoothed_stencil_cov(ids_a, wts_a, ids_b, wts_b, vs, mask, pb.NoiseModel("white", 1.0))
    cases.append({
        "case": "nominal_planar_white",
        "expected_abstain": False,
        "abstain_psd": res.abstain_psd,
        "psd_ok_e": res.psd_ok_e,
        "psd_ok_o": res.psd_ok_o,
        "cond_ratio_e": res.cond_ratio_e,
        "cond_ratio_o": res.cond_ratio_o,
        "min_eig_e": res.min_eig_e,
        "min_eig_o": res.min_eig_o,
    })

    # Case 2: Identical stencils A == B -> O_k == 0 identically (Sigma_O singular -> MUST abstain)
    res_dup = pb.exact_smoothed_stencil_cov(ids_a, wts_a, ids_a.copy(), wts_a.copy(), vs, mask, pb.NoiseModel("white", 1.0))
    cases.append({
        "case": "identical_stencils_A_eq_B",
        "expected_abstain": True,
        "abstain_psd": res_dup.abstain_psd,
        "psd_ok_e": res_dup.psd_ok_e,
        "psd_ok_o": res_dup.psd_ok_o,
        "cond_ratio_e": res_dup.cond_ratio_e,
        "cond_ratio_o": res_dup.cond_ratio_o,
        "min_eig_e": res_dup.min_eig_e,
        "min_eig_o": res_dup.min_eig_o,
    })

    # Case 3: Duplicate stations (0.0, 0.0, 1.75, 2.75, 3.75) -> rank-4 Sigma_E & Sigma_O -> MUST abstain
    ids_a3, wts_a3, ids_b3, wts_b3, vs3, m3 = pb.make_unequal_grid_stencils(
        patch_hw=64, stations=(0.0, 0.0, 1.75, 2.75, 3.75), lattice_phase="on_centres", direction="A_to_B"
    )
    res_st = pb.exact_smoothed_stencil_cov(ids_a3, wts_a3, ids_b3, wts_b3, vs3, m3, pb.NoiseModel("gaussian", 1.0, sigma_corr=0.6))
    cases.append({
        "case": "duplicate_station_collinear",
        "expected_abstain": True,
        "abstain_psd": res_st.abstain_psd,
        "psd_ok_e": res_st.psd_ok_e,
        "psd_ok_o": res_st.psd_ok_o,
        "cond_ratio_e": res_st.cond_ratio_e,
        "cond_ratio_o": res_st.cond_ratio_o,
        "min_eig_e": res_st.min_eig_e,
        "min_eig_o": res_st.min_eig_o,
    })

    # Case 4: Near-duplicate stations (0.0, 1e-4, 1.75, 2.75, 3.75) -> min_eig/max_eig < 1e-6 -> MUST abstain
    ids_a4, wts_a4, ids_b4, wts_b4, vs4, m4 = pb.make_unequal_grid_stencils(
        patch_hw=64, stations=(0.0, 1e-4, 1.75, 2.75, 3.75), lattice_phase="on_centres", direction="A_to_B"
    )
    res_near = pb.exact_smoothed_stencil_cov(ids_a4, wts_a4, ids_b4, wts_b4, vs4, m4, pb.NoiseModel("white", 1.0))
    cases.append({
        "case": "near_collinear_station_1e-4vx",
        "expected_abstain": True,
        "abstain_psd": res_near.abstain_psd,
        "psd_ok_e": res_near.psd_ok_e,
        "psd_ok_o": res_near.psd_ok_o,
        "cond_ratio_e": res_near.cond_ratio_e,
        "cond_ratio_o": res_near.cond_ratio_o,
        "min_eig_e": res_near.min_eig_e,
        "min_eig_o": res_near.min_eig_o,
    })

    # Case 5: Extreme exponential correlation length (lambda_par=4.0, lambda_perp=4.0)
    res_corr = pb.exact_smoothed_stencil_cov(
        ids_a, wts_a, ids_b, wts_b, vs, mask, pb.NoiseModel("exp_separable", 1.0, lambda_par=4.0, lambda_perp=4.0)
    )
    cases.append({
        "case": "extreme_corr_lambda_4vx",
        "expected_abstain": False,
        "abstain_psd": res_corr.abstain_psd,
        "psd_ok_e": res_corr.psd_ok_e,
        "psd_ok_o": res_corr.psd_ok_o,
        "cond_ratio_e": res_corr.cond_ratio_e,
        "cond_ratio_o": res_corr.cond_ratio_o,
        "min_eig_e": res_corr.min_eig_e,
        "min_eig_o": res_corr.min_eig_o,
    })

    # Case 6: Strongly curved extreme correlation + dense stations (0.0, 0.25, 0.50, 0.75, 1.00) with Gaussian sigma_corr=2.5
    ids_a6, wts_a6, ids_b6, wts_b6, vs6, m6 = pb.make_unequal_grid_stencils(
        patch_hw=64, stations=(0.0, 0.25, 0.50, 0.75, 1.00), lattice_phase="half_way", direction="B_to_A", curved=True
    )
    res_dense = pb.exact_smoothed_stencil_cov(
        ids_a6, wts_a6, ids_b6, wts_b6, vs6, m6, pb.NoiseModel("gaussian", 1.0, sigma_corr=2.5)
    )
    cases.append({
        "case": "dense_stations_gauss_2.5vx",
        "expected_abstain": True,
        "abstain_psd": res_dense.abstain_psd,
        "psd_ok_e": res_dense.psd_ok_e,
        "psd_ok_o": res_dense.psd_ok_o,
        "cond_ratio_e": res_dense.cond_ratio_e,
        "cond_ratio_o": res_dense.cond_ratio_o,
        "min_eig_e": res_dense.min_eig_e,
        "min_eig_o": res_dense.min_eig_o,
    })
    return cases


def worker_main():
    rank = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    world = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    inst_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", "."))
    inst_dir.mkdir(parents=True, exist_ok=True)

    cells = build_cell_grid()
    my_cells = [c for c in cells if (c["cell_idx"] % world) == rank]
    rows = []
    for c in my_cells:
        r = run_cell(c)
        rows.append(r)
        print(
            f"[w{rank:02d}] cell={c['cell_idx']:02d} {c['geometry']:6s} {c['noise_label']:9s} "
            f"{c['lattice_phase']:10s} {c['direction']:6s} | "
            f"errE={r['frob_exact_vs_mc_E_pct']:.2f}% errO={r['frob_exact_vs_mc_O_pct']:.2f}% "
            f"(bugE={r['frob_buggy_vs_mc_E_pct']:.1f}%) | "
            f"gofE={r['gof_E_exact_mean']:.3f} (bug={r['gof_E_buggy_mean']:.3f}) | "
            f"t64={r['exact_ms_64']:.1f}ms ({r['wall_s']:.1f}s)",
            flush=True,
        )

    out_path = inst_dir / "mc_rows.json"
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)

    if rank == 0:
        psd_cases = run_psd_guard_stress_tests()
        with open(inst_dir / "psd_cases.json", "w") as f:
            json.dump(psd_cases, f, indent=2)


def reduce_main(shard_dir: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    row_files = sorted(glob.glob(os.path.join(shard_dir, "*", "mc_rows.json")))
    if not row_files:
        raise RuntimeError(f"No mc_rows.json found under {shard_dir}")

    all_rows = []
    for fp in row_files:
        with open(fp) as f:
            all_rows.extend(json.load(f))

    df = pd.DataFrame(all_rows).sort_values("cell_idx").reset_index(drop=True)
    out_csv = OUT_DIR / "problem_b_mc_validation.csv"
    df.to_csv(out_csv, index=False)

    # PSD stress tests
    psd_files = sorted(glob.glob(os.path.join(shard_dir, "*", "psd_cases.json")))
    if psd_files:
        with open(psd_files[0]) as f:
            psd_df = pd.DataFrame(json.load(f))
        psd_df.to_csv(OUT_DIR / "problem_b_psd_guard_tests.csv", index=False)
        print("\n=== PSD Guard Stress Tests ===")
        print(psd_df.to_markdown(index=False))

    # Compute 4-cell swing summary across ({on_centres, half_way} x {A_to_B, B_to_A})
    summary_rows = []
    for (geom, nl), g in df.groupby(["geometry", "noise_label"], sort=False):
        summary_rows.append({
            "geometry": geom,
            "noise_label": nl,
            "max_frob_exact_E_pct": g["frob_exact_vs_mc_E_pct"].max(),
            "max_frob_exact_O_pct": g["frob_exact_vs_mc_O_pct"].max(),
            "max_frob_buggy_E_pct": g["frob_buggy_vs_mc_E_pct"].max(),
            "max_frob_buggy_O_pct": g["frob_buggy_vs_mc_O_pct"].max(),
            "exact_gofE_min": g["gof_E_exact_mean"].min(),
            "exact_gofE_max": g["gof_E_exact_mean"].max(),
            "exact_gofE_swing_x": g["gof_E_exact_mean"].max() / g["gof_E_exact_mean"].min(),
            "buggy_gofE_min": g["gof_E_buggy_mean"].min(),
            "buggy_gofE_max": g["gof_E_buggy_mean"].max(),
            "buggy_gofE_swing_x": g["gof_E_buggy_mean"].max() / g["gof_E_buggy_mean"].min(),
            "exact_gofO_swing_x": g["gof_O_exact_mean"].max() / g["gof_O_exact_mean"].min(),
            "buggy_gofO_swing_x": g["gof_O_buggy_mean"].max() / g["gof_O_buggy_mean"].min(),
            "med_exact_ms_64": g["exact_ms_64"].median(),
            "med_exact_ms_128": g["exact_ms_128"].median(),
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT_DIR / "problem_b_4cell_swing_summary.csv", index=False)
    print("\n=== Problem B 4-Cell Invariance & Frobenius Error Summary (5,000 MC draws/cell) ===")
    print(sum_df.to_markdown(index=False, floatfmt=".3f"))
    print(f"\nSaved {len(df)} cells to {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["worker", "reduce"], required=True)
    ap.add_argument("--shard-dir", default="")
    args = ap.parse_args()
    if args.mode == "worker":
        worker_main()
    else:
        reduce_main(args.shard_dir)
