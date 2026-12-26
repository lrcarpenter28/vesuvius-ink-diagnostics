"""
Wave 2: Problem A Full Factorial (64 cells x 200 draws = 12,800 independent scenes)
        + Problem A x B Covariance Coupling
        + Negative Lag-Drop Ratio 4-Mechanism Diagnostics
        + Analytical KL / Le Cam Non-Identifiability Boundary

Usage:
  Worker (under run_parallel_command):
      python3 -u run_wave2_problem_a.py --mode worker
  Reduce (single sandbox after workers finish):
      python3 -u run_wave2_problem_a.py --mode reduce --shard-dir /home/sandbox/workspace/.shards_<id>
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import problem_b_cov as pb
import synthetic_gen as sg
import problem_a_methods as pa

OUT_DIR = SCRIPT_DIR.parent / "data"

LATTICE_DIR_GRID = [
    ("on_centres", "A_to_B"),
    ("on_centres", "B_to_A"),
    ("half_way", "A_to_B"),
    ("half_way", "B_to_A"),
]

METHODS = [
    "Baseline-LagDrop",
    "Baseline-LinIntercept",
    "M1-SubspaceProj",
    "M2-Matrix5x5GLS",
    "M3-SpectralPhaseIdent",
    "M4-StackGLRT",
]


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound on binomial rate."""
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def build_wave2_cells() -> List[Dict]:
    cells: List[Dict] = []

    def add(
        group: str,
        scenario: str,
        pitch_um: float = 9.362,
        curved: bool = False,
        noise_kind: str = "gaussian",
        sigma_corr: float = 0.6,
        true_shift_um: float = 15.0,
        share: float = 0.50,
        slope_um_per_vx: float = 1.0,
        orientation: str = "along",
        fixed_lattice_phase: Optional[str] = None,
        fixed_direction: Optional[str] = None,
        n_draws: int = 200,
        eval_ab_coupling: bool = False,
    ):
        cells.append({
            "cell_idx": len(cells),
            "group": group,
            "scenario": scenario,
            "is_h1": scenario.startswith("H1_"),
            "pitch_um": pitch_um,
            "curved": curved,
            "noise_kind": noise_kind,
            "sigma_corr": sigma_corr if noise_kind != "white" else 0.0,
            "true_shift_um": true_shift_um,
            "share": share,
            "slope_um_per_vx": slope_um_per_vx,
            "orientation": orientation,
            "fixed_lattice_phase": fixed_lattice_phase or "balanced_4cell",
            "fixed_direction": fixed_direction or "balanced_4cell",
            "n_draws": n_draws,
            "eval_ab_coupling": eval_ab_coupling,
        })

    # Group A (16 cells): Full 4x4 (share x slope) H0 oblique — Correlated, 9.362 um/vx, along
    for sh in (0.35, 0.50, 0.65, 0.80):
        for sl in (0.5, 1.0, 2.0, 3.0):
            add("H0_grid_corr", "H0_oblique", share=sh, slope_um_per_vx=sl,
                noise_kind="gaussian", orientation="along")

    # Group B (8 cells): H0 oblique — White noise, 9.362 um/vx, along
    for sh in (0.35, 0.50, 0.65, 0.80):
        for sl in (0.5, 2.0):
            add("H0_grid_white", "H0_oblique", share=sh, slope_um_per_vx=sl,
                noise_kind="white", orientation="along")

    # Group C (8 cells): H0 oblique — Correlated, 9.362 um/vx, across orientation
    for sh in (0.35, 0.50, 0.65, 0.80):
        for sl in (0.5, 2.0):
            add("H0_grid_across", "H0_oblique", share=sh, slope_um_per_vx=sl,
                noise_kind="gaussian", orientation="across")

    # Group D (4 cells): Unpooled 4-cell (lattice_phase x direction) H0 + Problem A x B coupling
    for lp, dr in LATTICE_DIR_GRID:
        add("H0_4cell_ab_coupling", "H0_oblique", share=0.50, slope_um_per_vx=1.0,
            noise_kind="gaussian", orientation="along",
            fixed_lattice_phase=lp, fixed_direction=dr, eval_ab_coupling=True)

    # Group E (4 cells): Native 8.640 um/vx + Curved geometry H0 checks
    add("H0_pitch864", "H0_oblique", pitch_um=8.640, share=0.50, slope_um_per_vx=0.5, noise_kind="gaussian")
    add("H0_pitch864", "H0_oblique", pitch_um=8.640, share=0.50, slope_um_per_vx=2.0, noise_kind="gaussian")
    add("H0_pitch864", "H0_oblique", pitch_um=8.640, share=0.80, slope_um_per_vx=1.0, noise_kind="gaussian")
    add("H0_curved", "H0_oblique", pitch_um=9.362, curved=True, share=0.50, slope_um_per_vx=1.0, noise_kind="gaussian")

    # Group F (9 cells): H1_pure across shifts {12, 15, 18 um}, correlated/white, 8.640/9.362, curved
    for shf in (12.0, 15.0, 18.0):
        add("H1_pure_corr", "H1_pure", pitch_um=9.362, noise_kind="gaussian",
            true_shift_um=shf, share=0.0, slope_um_per_vx=0.0,
            eval_ab_coupling=(shf == 15.0))
    for shf in (12.0, 15.0, 18.0):
        add("H1_pure_white", "H1_pure", pitch_um=9.362, noise_kind="white",
            true_shift_um=shf, share=0.0, slope_um_per_vx=0.0)
    for shf in (12.0, 15.0):
        add("H1_pure_pitch864", "H1_pure", pitch_um=8.640, noise_kind="gaussian",
            true_shift_um=shf, share=0.0, slope_um_per_vx=0.0)
    add("H1_pure_curved", "H1_pure", pitch_um=9.362, curved=True, noise_kind="gaussian",
        true_shift_um=15.0, share=0.0, slope_um_per_vx=0.0)

    # Group G (3 cells): H1_static_common (share=0.35 static common, 15 um shift)
    add("H1_static_common", "H1_static_common", pitch_um=9.362, noise_kind="gaussian",
        true_shift_um=15.0, share=0.35, slope_um_per_vx=0.0)
    add("H1_static_common", "H1_static_common", pitch_um=9.362, noise_kind="white",
        true_shift_um=15.0, share=0.35, slope_um_per_vx=0.0)
    add("H1_static_common", "H1_static_common", pitch_um=8.640, noise_kind="gaussian",
        true_shift_um=15.0, share=0.35, slope_um_per_vx=0.0)

    # Group H (6 cells): H1_shift_on_oblique (along + across)
    for sh, sl in [(0.35, 1.0), (0.50, 1.0), (0.50, 2.0), (0.80, 2.0)]:
        add("H1_shift_on_oblique", "H1_shift_on_oblique", pitch_um=9.362, noise_kind="gaussian",
            true_shift_um=15.0, share=sh, slope_um_per_vx=sl, orientation="along")
    for sh, sl in [(0.50, 1.0), (0.50, 2.0)]:
        add("H1_shift_on_oblique", "H1_shift_on_oblique", pitch_um=9.362, noise_kind="gaussian",
            true_shift_um=15.0, share=sh, slope_um_per_vx=sl, orientation="across")

    # Group I (6 cells): H1_tilted (along + across)
    for sl in (0.5, 1.0, 2.0, 3.0):
        add("H1_tilted", "H1_tilted", pitch_um=9.362, noise_kind="gaussian",
            true_shift_um=15.0, share=0.0, slope_um_per_vx=sl, orientation="along")
    for sl in (1.0, 2.0):
        add("H1_tilted", "H1_tilted", pitch_um=9.362, noise_kind="gaussian",
            true_shift_um=15.0, share=0.0, slope_um_per_vx=sl, orientation="across")

    assert len(cells) == 64, f"Expected 64 cells, got {len(cells)}"
    return cells


def run_cell(cell: Dict) -> Dict:
    t0 = time.perf_counter()
    n_draws = cell["n_draws"]
    cidx = cell["cell_idx"]

    # Cache exact & buggy covariances by (lattice_phase, direction)
    cov_exact_cache: Dict[Tuple[str, str], pb.CovResult] = {}
    cov_buggy_cache: Dict[Tuple[str, str], pb.CovResult] = {}

    draw_records = []
    max_landmark_err = 0.0
    n_correct_proposals = 0

    for d in range(n_draws):
        if cell["fixed_lattice_phase"] == "balanced_4cell":
            lp, dr = LATTICE_DIR_GRID[d % 4]
        else:
            lp = cell["fixed_lattice_phase"]
            dr = cell["fixed_direction"]

        # Deterministic SeedSequence per (cell_idx, draw_idx)
        ss = np.random.SeedSequence([20261012, 200, cidx, d])
        seed_int = int(ss.generate_state(1, dtype=np.uint32)[0])

        spec = sg.SceneSpec(
            scenario=cell["scenario"],
            pitch_um=cell["pitch_um"],
            patch_hw=64,
            curved=cell["curved"],
            scale_b=1.08,
            lattice_phase=lp,
            direction=dr,
            noise_kind=cell["noise_kind"],
            sigma_corr=cell["sigma_corr"],
            bg_var=0.40,
            true_shift_um=cell["true_shift_um"],
            share=cell["share"],
            slope_um_per_vx=cell["slope_um_per_vx"],
            orientation=cell["orientation"],
            sheet_sep_z_vx=1.5,
            seed=seed_int,
        )
        scene = sg.generate_scene(spec)
        max_landmark_err = max(max_landmark_err, float(scene.landmark_roundtrip_err_um))
        if scene.proposal_is_correct:
            n_correct_proposals += 1

        key = (lp, dr)
        if key not in cov_exact_cache:
            cov_exact_cache[key] = pb.exact_smoothed_stencil_cov(
                scene.ids_a, scene.wts_a, scene.ids_b, scene.wts_b,
                scene.vol_shape, scene.mask_2d, scene.noise_model, sigma_smooth=1.35,
            )
            if cell["eval_ab_coupling"]:
                cov_buggy_cache[key] = pb.buggy_factorized_cov(
                    scene.ids_a, scene.wts_a, scene.ids_b, scene.wts_b,
                    scene.vol_shape, scene.mask_2d, scene.noise_model, sigma_smooth=1.35,
                )

        cov_ex = cov_exact_cache[key]
        decisions, base, _ = pa.evaluate_all_methods(scene, cov_exact=cov_ex)

        rec = {
            "d": d,
            "lp": lp,
            "dr": dr,
            "z0": float(base["z0"]),
            "r0": float(base["r0"]),
        }
        for m in METHODS:
            md = decisions[m]
            rec[f"{m}_sup"] = 1 if md.decision == "SUPPORT" else 0
            rec[f"{m}_rsn"] = md.reason
            rec[f"{m}_scr"] = float(md.score) if np.isfinite(md.score) else -99.0

        # Negative lag-drop ratio telemetry (Clause d)
        b1_aux = decisions["Baseline-LagDrop"].aux
        rec["ld_ratio"] = float(b1_aux.get("lag_drop_ratio", float("nan")))
        rec["ld_ratio_275"] = float(b1_aux.get("lag_drop_ratio_275", float("nan")))
        rec["ld_lag075"] = float(b1_aux.get("lag_075_um", float("nan")))
        rec["ld_lag375"] = float(b1_aux.get("lag_375_um", float("nan")))
        rec["ld_rmax375"] = float(b1_aux.get("rmax_375", float("nan")))
        rec["ld_slope"] = float(b1_aux.get("measured_slope_um_vx", float("nan")))

        # M3 identifiability & slope telemetry
        m3_aux = decisions["M3-SpectralPhaseIdent"].aux
        rec["m3_i_ident"] = float(m3_aux.get("I_ident", float("nan")))
        rec["m3_g_norm"] = float(m3_aux.get("g_norm_um_vx", float("nan")))

        # Problem A x B coupling (buggy vs exact covariance)
        if cell["eval_ab_coupling"]:
            cov_bg = cov_buggy_cache[key]
            gof_ex = pa.compute_profile_gof(scene, cov_ex)
            gof_bg = pa.compute_profile_gof(scene, cov_bg)
            rec["gofE_exact"] = float(gof_ex["gof_even_joint"])
            rec["gofO_exact"] = float(gof_ex["gof_odd_joint"])
            rec["gofE_buggy"] = float(gof_bg["gof_even_joint"])
            rec["gofO_buggy"] = float(gof_bg["gof_odd_joint"])
            # Evaluate M1 and M4 using buggy vs exact covariance to measure downstream leakage shift
            m1_bg = pa.method_m1_subspace_proj(scene, base, cov_bg)
            m4_bg = pa.method_m4_stack_glrt(scene, base, cov_bg)
            rec["M1_buggy_sup"] = 1 if m1_bg.decision == "SUPPORT" else 0
            rec["M4_buggy_sup"] = 1 if m4_bg.decision == "SUPPORT" else 0
            rec["M4_buggy_scr"] = float(m4_bg.score) if np.isfinite(m4_bg.score) else -99.0

        draw_records.append(rec)

    wall_s = time.perf_counter() - t0
    return {
        "cell": cell,
        "wall_s": wall_s,
        "max_landmark_err_um": max_landmark_err,
        "n_correct_proposals": n_correct_proposals,
        "draws": draw_records,
    }


def compute_analytical_kl_grid() -> List[Dict]:
    rows = []
    for pitch in (8.640, 9.362):
        for nk in ("white", "gaussian"):
            sc = 0.6 if nk == "gaussian" else 0.0
            for sh in (0.20, 0.35, 0.50, 0.65, 0.80):
                for sl in (0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50, 3.00):
                    kl = pa.analytical_kl_nonidentifiability(
                        pitch_um=pitch, share=sh, slope_um_per_vx=sl,
                        bg_var=0.40, noise_kind=nk, sigma_corr=sc, patch_hw=64, h1_mode="H1_pure",
                    )
                    rows.append({
                        "pitch_um": pitch,
                        "noise_kind": nk,
                        "share": sh,
                        "slope_um_per_vx": sl,
                        **kl,
                    })
    return rows


def worker_main(ranks_filter: Optional[List[int]] = None):
    rank = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    world = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    inst_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", "."))
    inst_dir.mkdir(parents=True, exist_ok=True)

    cells = build_wave2_cells()
    if ranks_filter is not None:
        target_rank = ranks_filter[rank]
        my_cells = [c for c in cells if (c["cell_idx"] % 16) == target_rank]
    else:
        my_cells = [c for c in cells if (c["cell_idx"] % world) == rank]

    out_payload = []
    for c in my_cells:
        res = run_cell(c)
        out_payload.append(res)
        draws = res["draws"]
        n = len(draws)
        rates = " ".join(
            f"{m.split('-')[0]}={sum(r[f'{m}_sup'] for r in draws)}/{n}" for m in METHODS
        )
        print(
            f"[w{rank:02d}] c={c['cell_idx']:02d} {c['group']:20s} sh={c['share']:.2f} sl={c['slope_um_per_vx']:.1f} "
            f"{c['noise_kind'][:4]:4s} {c['orientation'][:2]:2s} | {rates} ({res['wall_s']:.1f}s)",
            flush=True,
        )

    with open(inst_dir / "wave2_cells.json", "w") as f:
        json.dump(out_payload, f)

    if rank == 0 and ranks_filter is None:
        kl_rows = compute_analytical_kl_grid()
        with open(inst_dir / "kl_grid.json", "w") as f:
            json.dump(kl_rows, f)


def reduce_main(shard_dirs_csv: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shard_dirs = [s.strip() for s in shard_dirs_csv.split(",") if s.strip()]
    cell_files = []
    kl_files = []
    for sd in shard_dirs:
        cell_files.extend(sorted(glob.glob(os.path.join(sd, "*", "wave2_cells.json"))))
        kl_files.extend(sorted(glob.glob(os.path.join(sd, "*", "kl_grid.json"))))
    if not cell_files:
        raise RuntimeError(f"No wave2_cells.json found under {shard_dirs}")

    all_cells = []
    seen_ids = set()
    for fp in cell_files:
        with open(fp) as f:
            for item in json.load(f):
                cid = item["cell"]["cell_idx"]
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    all_cells.append(item)
    all_cells.sort(key=lambda x: x["cell"]["cell_idx"])
    print(f"Loaded {len(all_cells)} unique cells from {len(cell_files)} shard files.")

    # 1. Per-cell summary tables (H0 hazard & H1 yield) + abstention breakdown
    h0_rows = []
    h1_rows = []
    abst_rows = []
    ab_coupling_rows = []
    neg_ratio_rows = []

    # Collect per-draw scores for ROC / risk-vs-coverage curves on core correlated 9.362 um/vx
    roc_h0_scores = {m: [] for m in METHODS}
    roc_h1_pure_scores = {m: [] for m in METHODS}
    roc_h1_core_scores = {m: [] for m in METHODS}  # pure + static_common

    max_lm_err_global = 0.0
    total_scenes = 0

    for item in all_cells:
        c = item["cell"]
        draws = item["draws"]
        n = len(draws)
        total_scenes += n
        max_lm_err_global = max(max_lm_err_global, float(item["max_landmark_err_um"]))

        base_row = {
            "cell_idx": c["cell_idx"],
            "group": c["group"],
            "scenario": c["scenario"],
            "pitch_um": c["pitch_um"],
            "curved": c["curved"],
            "noise_kind": c["noise_kind"],
            "orientation": c["orientation"],
            "lattice_phase": c["fixed_lattice_phase"],
            "direction": c["fixed_direction"],
            "true_shift_um": c["true_shift_um"],
            "share": c["share"],
            "slope_um_per_vx": c["slope_um_per_vx"],
            "n_draws": n,
        }

        for m in METHODS:
            k = sum(r[f"{m}_sup"] for r in draws)
            base_row[f"{m}_k"] = k
            base_row[f"{m}_rate"] = k / n
            base_row[f"{m}_ucb95"] = clopper_pearson_upper(k, n, alpha=0.05)

            # Abstention reasons
            reasons: Dict[str, int] = {}
            for r in draws:
                if r[f"{m}_sup"] == 0:
                    rsn = r[f"{m}_rsn"]
                    reasons[rsn] = reasons.get(rsn, 0) + 1
            for rsn, cnt in sorted(reasons.items()):
                abst_rows.append({
                    "cell_idx": c["cell_idx"],
                    "group": c["group"],
                    "scenario": c["scenario"],
                    "is_h1": c["is_h1"],
                    "method": m,
                    "reason": rsn,
                    "count": cnt,
                    "n_draws": n,
                })

        # Also compute Two-Sided Lag-Drop (|ratio| > 0.25) for Clause (d) comparison
        k_twosided = 0
        ratios = [r["ld_ratio"] for r in draws if np.isfinite(r["ld_ratio"])]
        for r in draws:
            if r["Baseline-LagDrop_sup"] == 1 and np.isfinite(r["ld_ratio"]) and abs(r["ld_ratio"]) <= 0.25:
                k_twosided += 1
        base_row["Baseline-LagDrop-TwoSided_k"] = k_twosided
        base_row["Baseline-LagDrop-TwoSided_rate"] = k_twosided / n
        base_row["Baseline-LagDrop-TwoSided_ucb95"] = clopper_pearson_upper(k_twosided, n, alpha=0.05)

        if c["is_h1"]:
            h1_rows.append(base_row)
        else:
            h0_rows.append(base_row)

        # ROC score pools (core 9.362 correlated regime)
        if c["group"] in ("H0_grid_corr", "H0_grid_across"):
            for m in METHODS:
                roc_h0_scores[m].extend(r[f"{m}_scr"] for r in draws)
        elif c["group"] == "H1_pure_corr":
            for m in METHODS:
                roc_h1_pure_scores[m].extend(r[f"{m}_scr"] for r in draws)
                roc_h1_core_scores[m].extend(r[f"{m}_scr"] for r in draws)
        elif c["group"] == "H1_static_common" and c["noise_kind"] == "gaussian" and abs(c["pitch_um"] - 9.362) < 0.01:
            for m in METHODS:
                roc_h1_core_scores[m].extend(r[f"{m}_scr"] for r in draws)

        # Negative lag-drop ratio diagnostics (Clause d)
        if len(ratios) > 0:
            arr = np.array(ratios, dtype=np.float64)
            n_neg = int(np.sum(arr < 0.0))
            n_sev_neg = int(np.sum(arr < -0.50))
            n_ext_neg = int(np.sum(arr < -1.00))
            # Mechanism classification among draws with ratio < -0.25:
            # M_peak_jump: |lag_375| > 24 um or |lag_375 - lag_075| > 20 um with weak outer rmax < 0.25
            # M_inner_sharp: lag_075 > 0.8 * true_span_inner while outer drops toward 0 (or |lag_075| > |lag_375|)
            # M_vif_amp: weak outer correlation (rmax_375 < 0.30) amplifying lag noise / small denom
            # M_demix_flip: sign(lag_375) != sign(lag_075)
            n_neg025 = 0
            n_peak_jump = 0
            n_inner_sharp = 0
            n_vif_amp = 0
            n_demix_flip = 0
            for r in draws:
                rat = r["ld_ratio"]
                if not np.isfinite(rat) or rat >= -0.25:
                    continue
                n_neg025 += 1
                l075 = r["ld_lag075"]
                l375 = r["ld_lag375"]
                rm375 = r["ld_rmax375"]
                if abs(l375) > 22.0 or (abs(l375 - l075) > 18.0 and rm375 < 0.28):
                    n_peak_jump += 1
                if (l375 * l075) < 0:
                    n_demix_flip += 1
                if abs(l075) > abs(l375) and l075 > 0:
                    n_inner_sharp += 1
                if rm375 < 0.30:
                    n_vif_amp += 1
            neg_ratio_rows.append({
                "cell_idx": c["cell_idx"],
                "group": c["group"],
                "scenario": c["scenario"],
                "noise_kind": c["noise_kind"],
                "orientation": c["orientation"],
                "share": c["share"],
                "slope_um_per_vx": c["slope_um_per_vx"],
                "n_valid_ratio": len(ratios),
                "ratio_min": float(np.min(arr)),
                "ratio_p05": float(np.percentile(arr, 5)),
                "ratio_median": float(np.median(arr)),
                "ratio_p95": float(np.percentile(arr, 95)),
                "frac_neg": n_neg / len(ratios),
                "frac_below_m025": n_neg025 / len(ratios),
                "frac_below_m050": n_sev_neg / len(ratios),
                "frac_below_m100": n_ext_neg / len(ratios),
                "n_below_m025": n_neg025,
                "mech_peak_jump_frac": (n_peak_jump / n_neg025) if n_neg025 > 0 else 0.0,
                "mech_inner_sharp_frac": (n_inner_sharp / n_neg025) if n_neg025 > 0 else 0.0,
                "mech_vif_amp_frac": (n_vif_amp / n_neg025) if n_neg025 > 0 else 0.0,
                "mech_demix_flip_frac": (n_demix_flip / n_neg025) if n_neg025 > 0 else 0.0,
            })

        # Problem A x B coupling table
        if c["eval_ab_coupling"]:
            gofE_ex = np.array([r["gofE_exact"] for r in draws])
            gofO_ex = np.array([r["gofO_exact"] for r in draws])
            gofE_bg = np.array([r["gofE_buggy"] for r in draws])
            gofO_bg = np.array([r["gofO_buggy"] for r in draws])
            # Suppose a legacy GOF gate triggers SUPPORT when gof_even_joint > thresh (e.g., 12.0, ~2.4x null)
            # AND gof_even_joint > 1.5 * gof_odd_joint (even dominance) without Problem A guard:
            gof_gate_buggy = np.mean((gofE_bg > 12.0) & (gofE_bg > 1.25 * gofO_bg))
            gof_gate_exact = np.mean((gofE_ex > 12.0) & (gofE_ex > 1.25 * gofO_ex))
            # Also GOF > 12 + Legacy LagDrop vs GOF > 12 + M4:
            b1_sup = np.array([r["Baseline-LagDrop_sup"] for r in draws], dtype=bool)
            m4_ex_sup = np.array([r["M4-StackGLRT_sup"] for r in draws], dtype=bool)
            m4_bg_sup = np.array([r["M4_buggy_sup"] for r in draws], dtype=bool)
            m1_ex_sup = np.array([r["M1-SubspaceProj_sup"] for r in draws], dtype=bool)
            m1_bg_sup = np.array([r["M1_buggy_sup"] for r in draws], dtype=bool)

            ab_coupling_rows.append({
                "cell_idx": c["cell_idx"],
                "scenario": c["scenario"],
                "lattice_phase": c["fixed_lattice_phase"],
                "direction": c["fixed_direction"],
                "n_draws": n,
                "gofE_exact_mean": float(np.mean(gofE_ex)),
                "gofO_exact_mean": float(np.mean(gofO_ex)),
                "gofE_buggy_mean": float(np.mean(gofE_bg)),
                "gofO_buggy_mean": float(np.mean(gofO_bg)),
                "gofE_inflation_x": float(np.mean(gofE_bg) / np.mean(gofE_ex)),
                "gofO_inflation_x": float(np.mean(gofO_bg) / np.mean(gofO_ex)),
                "gof_only_buggy_rate": float(gof_gate_buggy),
                "gof_only_exact_rate": float(gof_gate_exact),
                "gof_plus_lagdrop_buggy_rate": float(np.mean((gofE_bg > 12.0) & b1_sup)),
                "gof_plus_lagdrop_exact_rate": float(np.mean((gofE_ex > 12.0) & b1_sup)),
                "M1_buggy_cov_rate": float(np.mean(m1_bg_sup)),
                "M1_exact_cov_rate": float(np.mean(m1_ex_sup)),
                "M4_buggy_cov_rate": float(np.mean(m4_bg_sup)),
                "M4_exact_cov_rate": float(np.mean(m4_ex_sup)),
            })

    df_h0 = pd.DataFrame(h0_rows)
    df_h1 = pd.DataFrame(h1_rows)
    df_abst = pd.DataFrame(abst_rows)
    df_ab = pd.DataFrame(ab_coupling_rows)
    df_neg = pd.DataFrame(neg_ratio_rows)

    df_h0.to_csv(OUT_DIR / "problem_a_h0_hazard.csv", index=False)
    df_h1.to_csv(OUT_DIR / "problem_a_h1_yield.csv", index=False)
    df_abst.to_csv(OUT_DIR / "problem_a_abstention_reasons.csv", index=False)
    df_ab.to_csv(OUT_DIR / "problem_ab_coupling.csv", index=False)
    df_neg.to_csv(OUT_DIR / "negative_ratio_diagnostics.csv", index=False)

    # 2. Risk-vs-Coverage ROC curves
    roc_rows = []
    for m in METHODS:
        h0_s = np.array(roc_h0_scores[m], dtype=np.float64)
        h1p_s = np.array(roc_h1_pure_scores[m], dtype=np.float64)
        h1c_s = np.array(roc_h1_core_scores[m], dtype=np.float64)
        # Sweep 60 quantiles across combined scores
        all_s = np.concatenate([h0_s, h1c_s])
        finite_s = all_s[all_s > -90.0]
        if len(finite_s) == 0:
            continue
        thresholds = np.unique(np.concatenate([
            np.quantile(finite_s, np.linspace(0.01, 0.999, 60)),
            [0.0],  # Operating point (score > 0 corresponds to SUPPORT for M1..M4 and LagDrop)
        ]))
        for thr in thresholds:
            fpr = float(np.mean(h0_s > thr))
            tpr_pure = float(np.mean(h1p_s > thr))
            tpr_core = float(np.mean(h1c_s > thr))
            roc_rows.append({
                "method": m,
                "threshold": float(thr),
                "h0_false_support_rate": fpr,
                "h1_pure_yield": tpr_pure,
                "h1_core_yield": tpr_core,
            })
    df_roc = pd.DataFrame(roc_rows)
    df_roc.to_csv(OUT_DIR / "problem_a_roc_curves.csv", index=False)

    # 3. Analytical KL grid
    if kl_files:
        with open(kl_files[0]) as f:
            df_kl = pd.DataFrame(json.load(f))
        df_kl.to_csv(OUT_DIR / "analytical_kl_boundary.csv", index=False)

    # Print comprehensive audit tables to stdout
    print(f"\n=== Wave 2 Complete: {total_scenes} independent scenes | max_landmark_err={max_lm_err_global:.2e} um ===")

    print("\n--- Pooled H0 Oblique False-SUPPORT Hazard Summary (across all 8,000 H0 draws) ---")
    po_rows = []
    for m in METHODS + ["Baseline-LagDrop-TwoSided"]:
        k_tot = int(df_h0[f"{m}_k"].sum())
        n_tot = int(df_h0["n_draws"].sum())
        k_corr = int(df_h0[df_h0["group"] == "H0_grid_corr"][f"{m}_k"].sum())
        n_corr = int(df_h0[df_h0["group"] == "H0_grid_corr"]["n_draws"].sum())
        k_wht = int(df_h0[df_h0["group"] == "H0_grid_white"][f"{m}_k"].sum())
        n_wht = int(df_h0[df_h0["group"] == "H0_grid_white"]["n_draws"].sum())
        k_acr = int(df_h0[df_h0["group"] == "H0_grid_across"][f"{m}_k"].sum())
        n_acr = int(df_h0[df_h0["group"] == "H0_grid_across"]["n_draws"].sum())
        max_cell = float(df_h0[f"{m}_rate"].max())
        po_rows.append({
            "method": m,
            "all_H0_k/n": f"{k_tot}/{n_tot}",
            "all_H0_pct": 100.0 * k_tot / n_tot,
            "all_H0_ucb95_pct": 100.0 * clopper_pearson_upper(k_tot, n_tot),
            "corr_along_pct": 100.0 * k_corr / n_corr,
            "white_along_pct": 100.0 * k_wht / n_wht,
            "corr_across_pct": 100.0 * k_acr / n_acr,
            "worst_cell_pct": 100.0 * max_cell,
        })
    print(pd.DataFrame(po_rows).to_markdown(index=False, floatfmt=".3f"))

    print("\n--- Pooled H1 Yield & Tilt Cost Summary (across all 4,800 H1 draws) ---")
    h1_sum_rows = []
    for grp, gdf in df_h1.groupby("group", sort=False):
        row = {"group": grp, "n_total": int(gdf["n_draws"].sum())}
        for m in METHODS:
            row[m.split("-")[0]] = 100.0 * gdf[f"{m}_k"].sum() / gdf["n_draws"].sum()
        h1_sum_rows.append(row)
    print(pd.DataFrame(h1_sum_rows).to_markdown(index=False, floatfmt=".1f"))

    print("\n--- Problem A x B Covariance Coupling (4-cell H0 + H1_pure 15 um) ---")
    print(df_ab.to_markdown(index=False, floatfmt=".3f"))

    print("\n--- Negative Lag-Drop Ratio Extremes (Worst 8 Cells) ---")
    print(df_neg.sort_values("ratio_min").head(8)[
        ["group", "noise_kind", "orientation", "share", "slope_um_per_vx",
         "ratio_min", "frac_neg", "frac_below_m025", "mech_peak_jump_frac",
         "mech_inner_sharp_frac", "mech_vif_amp_frac", "mech_demix_flip_frac"]
    ].to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["worker", "reduce"], required=True)
    ap.add_argument("--shard-dir", default="")
    ap.add_argument("--ranks", default="")
    args = ap.parse_args()
    if args.mode == "worker":
        rf = [int(x) for x in args.ranks.split(",") if x.strip()] if args.ranks else None
        worker_main(rf)
    else:
        reduce_main(args.shard_dir)
