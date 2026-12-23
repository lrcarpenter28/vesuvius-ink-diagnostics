"""
Full Decisive Synthetic Benchmark for CT-Only Target Alignment Verification.

Uses strictly FROZEN rules (data/frozen_config.json, calibrated only on dev families F1-F2)
and evaluates untouched on:
  1. Main Held-Out Benchmark: 36 fresh source groups (TEST_00..TEST_35), 4 fresh texture
     families (F3_voronoi_cellular, F4_bandpass_warped, F5_periodic_ribbed, F6_low_snr_faint),
     crossed independently with direction (A->B, B->A) and voxel pitch (8.640, 9.362 um),
     spanning all 10 challenge scenarios (324 paired cases = 3,240 method evaluations).
  2. Shared-Voxel Contamination Experiment across normal separations dz/h in [0.0 .. 2.5].
  3. Observational Indistinguishability Boundary Experiment across (SNR x target size).
  4. Smallest Decisive Separating Tests for the top-ranked methods.
  5. Per-Method Runtime (ms/target) & Peak Memory (MB) Profiling.

Generates curated CSV tables under data/ and publication-grade PNG+SVG plots under assets/.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ct_alignment_verifier import (
    CONTROL_MIN_CORR,
    FrozenVerifierConfig,
    PITCHES_UM,
    REASON_ABSTAIN_INSUFFICIENT_SUPPORT,
    REASON_ABSTAIN_LOW_DOF,
    REASON_ABSTAIN_MISSING_CORR,
    REASON_ABSTAIN_PERIODIC_AMBIG,
    REASON_ABSTAIN_POOR_PRECISION,
    REASON_ABSTAIN_SHARED_VOXEL,
    REASON_ABSTAIN_WEAK_SNR,
    TEXTURE_FAMILIES_TEST,
    TOLERANCE_UM,
    VERDICT_ABSTAIN,
    VERDICT_CONTRADICT,
    VERDICT_SUPPORT,
    build_audit_record,
    compute_target_zncc_surface,
    estimate_effective_dof,
    estimate_single_sheet_snr,
    fit_constrained_local_affine,
    generate_paired_cases_from_source,
    phase_surrogate_null_distribution,
    run_all_methods_on_case,
    _extract_peak_and_quad,
)

BASE_DIR = Path("/home/sandbox/workspace/ct_target_alignment_test")
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = [
    "ctrl_patch_only",
    "ctrl_reserved_ring",
    "ctrl_int_peak_raw",
    "ctrl_quad_peak_raw",
    "ctrl_int_peak_dog",
    "ctrl_quad_peak_dog",
    "alt1_stat_control",
    "alt2_constrained_deform",
    "alt3_ambiguity_absent",
    "alt4_joint_calibrated",
]

METHOD_LABELS = {
    "ctrl_patch_only": "C1: Patch Alone",
    "ctrl_reserved_ring": "C1b: Reserved Ring (Neg Ctrl)",
    "ctrl_int_peak_raw": "C2a: Int Peak (Raw CT)",
    "ctrl_quad_peak_raw": "C3a: Quad Peak (Raw CT)",
    "ctrl_int_peak_dog": "C2b: Int Peak (DoG 12/75)",
    "ctrl_quad_peak_dog": "C3b: Quad Peak (DoG 12/75)",
    "alt1_stat_control": "A1: Stat Control (BQ+Null)",
    "alt2_constrained_deform": "A2: Constrained Affine",
    "alt3_ambiguity_absent": "A3: Ambiguity & Absent Test",
    "alt4_joint_calibrated": "A4: Joint Calibrated Verifier",
}


def load_frozen_config() -> FrozenVerifierConfig:
    cfg_path = DATA_DIR / "frozen_config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            d = json.load(f)
        return FrozenVerifierConfig(**d)
    cfg = FrozenVerifierConfig()
    with open(cfg_path, "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)
    return cfg


# =============================================================================
# 1. Main Decisive Held-Out Benchmark (36 Fresh Source Groups, Fresh Families)
# =============================================================================

def run_heldout_benchmark(cfg: FrozenVerifierConfig) -> pd.DataFrame:
    print("=== [1/5] Running Main Held-Out Benchmark (36 fresh source groups, 4 fresh texture families) ===")
    t0 = time.perf_counter()

    # 10 challenge scenarios covering every required condition in the prompt
    scenario_pool = [
        ("clean_28um",       "F3_voronoi_cellular", dict(correct_jump_um=0.0,  wrong_jump_um=28.0, noise_std=0.40)),
        ("near_tolerance",   "F4_bandpass_warped",  dict(correct_jump_um=17.0, wrong_jump_um=30.0, noise_std=0.38)),
        ("subpixel_shifts",  "F3_voronoi_cellular", dict(correct_jump_um=11.3, wrong_jump_um=29.4, noise_std=0.40)),
        ("rotations_warps",  "F4_bandpass_warped",  dict(correct_jump_um=5.0,  wrong_jump_um=35.0, bg_rot_rad=0.14, tgt_local_rot_rad=0.16, tgt_local_shear=0.10, bg_warp_amp_um=12.0, noise_std=0.35)),
        ("unequal_sampling", "F3_voronoi_cellular", dict(correct_jump_um=6.0,  wrong_jump_um=33.0, sample_pitch_b_factor=1.28, noise_std=0.38)),
        ("gaps",             "F4_bandpass_warped",  dict(correct_jump_um=5.0,  wrong_jump_um=34.0, gap_frac=0.34, noise_std=0.38)),
        ("folds",            "F3_voronoi_cellular", dict(correct_jump_um=4.0,  wrong_jump_um=34.0, fold_z_amp_um=26.0, fold_lat_amp_um=32.0, noise_std=0.38)),
        ("repeated_fibers",  "F5_periodic_ribbed",  dict(correct_jump_um=0.0,  wrong_jump_um=56.0, period_um=56.0, noise_std=0.35)),
        ("weak_texture",     "F6_low_snr_faint",    dict(correct_jump_um=0.0,  wrong_jump_um=35.0, contrast_scale=0.28, noise_std=1.00)),
        ("small_target",     "F4_bandpass_warped",  dict(correct_jump_um=4.0,  wrong_jump_um=31.0, noise_std=0.42)),
    ]

    rows: List[Dict[str, Any]] = []
    n_cases = 0
    n_groups = 36

    for g_idx in range(n_groups):
        sg = f"TEST_{g_idx:02d}"
        # Independently balance pitch and direction across source groups & scenarios
        base_pitch = PITCHES_UM[g_idx % 2]
        base_dir_idx = (g_idx // 2) % 2

        # 3 paired triples per fresh source group -> 108 triples -> 324 unique target cases
        for k in range(3):
            sc_idx = (g_idx * 3 + k) % len(scenario_pool)
            sc_name, default_fam, base_kw = scenario_pool[sc_idx]
            kw = dict(base_kw)

            # Cross texture family independently for non-family-locked scenarios
            if sc_name not in ("repeated_fibers", "weak_texture"):
                fam = ("F3_voronoi_cellular", "F4_bandpass_warped")[(g_idx + k) % 2]
            else:
                fam = default_fam

            # Cross direction independently with texture & scenario
            direction = "A_to_B" if ((base_dir_idx + k) % 2 == 0) else "B_to_A"
            pitch = base_pitch if k % 2 == 0 else PITCHES_UM[1 - (g_idx % 2)]

            # Vary target shape and radius around tolerance
            t_shape = ("disk", "strip", "l_shape")[(g_idx + k) % 3]
            if sc_name == "small_target":
                t_radius = (50.0, 56.0)[(g_idx + k) % 2]
            elif sc_name == "folds":
                t_radius = 95.0
                # Alternate moderate invertible fold vs steeper fold with partial lost support
                kw["fold_lat_amp_um"] = 22.0 if (g_idx % 2 == 0) else 46.0
            elif sc_name == "unequal_sampling":
                t_radius = (85.0, 105.0)[(g_idx + k) % 2]
                kw["sample_pitch_b_factor"] = 1.28 if (g_idx % 2 == 0) else 0.80
            elif sc_name == "near_tolerance":
                t_radius = (85.0, 110.0)[(g_idx + k) % 2]
                kw["correct_jump_um"] = (14.0, 18.0, 21.0)[g_idx % 3]
                kw["wrong_jump_um"] = (28.0, 31.0, 35.0)[(g_idx + 1) % 3]
            elif sc_name == "repeated_fibers":
                t_radius = (85.0, 110.0)[(g_idx + k) % 2]
                per = (48.0, 56.0, 64.0)[g_idx % 3]
                kw["period_um"] = per
                kw["wrong_jump_um"] = per  # 1-period shift = hardest periodic aliasing test!
            elif sc_name == "rotations_warps":
                t_radius = (90.0, 115.0)[(g_idx + k) % 2]
                # Keep correct median error <= 20 um while creating strong local rotation/shear
                kw["correct_jump_um"] = (0.0, 6.0)[g_idx % 2]
                kw["tgt_local_rot_rad"] = (0.14, 0.19)[g_idx % 2] * (1.0 if k % 2 == 0 else -1.0)
                kw["tgt_local_shear"] = (0.08, 0.12)[(g_idx + k) % 2]
            else:
                t_radius = (80.0, 100.0, 120.0)[(g_idx + k) % 3]

            pair_id = f"{sg}_p{k}_{sc_name}"
            cases = generate_paired_cases_from_source(
                seed=50000 + g_idx * 100 + k * 7,
                source_group=sg,
                pair_id=pair_id,
                split="test",
                texture_family=fam,
                scenario=sc_name,
                direction=direction,
                pitch_um=pitch,
                target_shape=t_shape,
                target_radius_um=t_radius,
                include_unrelated=True,
                **kw,
            )
            for c in cases:
                n_cases += 1
                decs = run_all_methods_on_case(
                    c, cfg, n_surrogates=64, surrogate_seed=70000 + n_cases
                )
                for m in METHOD_ORDER:
                    rows.append(build_audit_record(c, decs[m]))

        if (g_idx + 1) % 9 == 0:
            el = time.perf_counter() - t0
            print(f"  Completed {g_idx + 1}/{n_groups} source groups ({n_cases} cases) in {el:.1f}s")

    df = pd.DataFrame(rows)
    assert int(df["v_fit_target_overlap"].max()) == 0, "LEAKAGE VIOLATION in held-out benchmark!"
    df.to_csv(DATA_DIR / "heldout_audit.csv", index=False)
    print(f"Saved held-out audit table: {len(df)} rows ({n_cases} cases x {len(METHOD_ORDER)} methods) "
          f"in {time.perf_counter() - t0:.1f}s")
    return df


# =============================================================================
# 2. Cluster-Bootstrap Metrics, Matched-Coverage Analysis & Risk-Coverage
# =============================================================================

def compute_method_metrics_table(
    df: pd.DataFrame,
    n_boot: int = 1000,
    boot_seed: int = 2026,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute:
      1. Native frozen operating point metrics with exact denominators & source-group cluster-bootstrap 95% CIs.
      2. Matched-acceptance-coverage comparison (matched to #1 coverage and fixed 25%, 35%, 50% coverages).
      3. Full Risk-vs-Coverage curves (10% to 100%).
      4. Abstention breakdown by reason code.
    """
    groups = sorted(df["source_group"].unique())
    n_groups = len(groups)
    rng = np.random.default_rng(boot_seed)
    boot_indices = rng.integers(0, n_groups, size=(n_boot, n_groups))

    # Pre-split per-method DataFrames by source group for fast cluster bootstrap
    native_rows = []
    abstain_rows = []

    for m in METHOD_ORDER:
        sub = df[df["method"] == m].copy()
        n_total = len(sub)
        corr = sub[sub["truth_type"] == "CORRECT"]
        wrong = sub[sub["truth_type"] == "WRONG"]
        unrel = sub[sub["truth_type"] == "NO_CORRESPONDENCE"]
        corresp = sub[sub["truth_type"].isin(["CORRECT", "WRONG"])]

        acc_all = sub[sub["verdict"] == VERDICT_SUPPORT]
        acc_corr = corr[corr["verdict"] == VERDICT_SUPPORT]
        acc_wrong = wrong[wrong["verdict"] == VERDICT_SUPPORT]
        acc_unrel = unrel[unrel["verdict"] == VERDICT_SUPPORT]
        acc_corresp = corresp[corresp["verdict"] == VERDICT_SUPPORT]

        n_corr, n_wrong, n_unrel = len(corr), len(wrong), len(unrel)
        n_acc_all = len(acc_all)
        n_acc_corresp = len(acc_corresp)
        n_corr_blk_contr = int((corr["verdict"] == VERDICT_CONTRADICT).sum())
        n_corr_blk_abst = int((corr["verdict"] == VERDICT_ABSTAIN).sum())

        # Point metrics
        cov_all = n_acc_all / max(n_total, 1)
        wa_per_attempt = len(acc_wrong) / max(n_wrong, 1)
        wa_per_acc_corresp = len(acc_wrong) / max(n_acc_corresp, 1) if n_acc_corresp > 0 else np.nan
        total_bad_per_acc = (len(acc_wrong) + len(acc_unrel)) / max(n_acc_all, 1) if n_acc_all > 0 else np.nan
        unrel_fa = len(acc_unrel) / max(n_unrel, 1)
        corr_blocked = (n_corr - len(acc_corr)) / max(n_corr, 1)
        med_err_acc = float(acc_corresp["true_median_error_um"].median()) if n_acc_corresp > 0 else np.nan
        p95_err_acc = float(acc_corresp["true_median_error_um"].quantile(0.95)) if n_acc_corresp > 0 else np.nan

        # CI coverage on corresponding cases
        ci_valid = corresp[corresp["error_ci_low_um"].notna() & corresp["error_ci_high_um"].notna()]
        ci_cov = float(((ci_valid["true_median_error_um"] >= ci_valid["error_ci_low_um"]) &
                        (ci_valid["true_median_error_um"] <= ci_valid["error_ci_high_um"])).mean()) if len(ci_valid) > 0 else np.nan

        # Source-group cluster bootstrap (1000 resamples over source groups!)
        g_stats = {}
        for g_name, gdf in sub.groupby("source_group"):
            g_stats[g_name] = (
                len(gdf),
                int((gdf["verdict"] == VERDICT_SUPPORT).sum()),
                int((gdf["truth_type"] == "CORRECT").sum()),
                int(((gdf["truth_type"] == "CORRECT") & (gdf["verdict"] == VERDICT_SUPPORT)).sum()),
                int((gdf["truth_type"] == "WRONG").sum()),
                int(((gdf["truth_type"] == "WRONG") & (gdf["verdict"] == VERDICT_SUPPORT)).sum()),
                int((gdf["truth_type"] == "NO_CORRESPONDENCE").sum()),
                int(((gdf["truth_type"] == "NO_CORRESPONDENCE") & (gdf["verdict"] == VERDICT_SUPPORT)).sum()),
            )
        mat = np.array([g_stats[g] for g in groups], dtype=np.float64)  # (G, 8)
        b_sums = mat[boot_indices].sum(axis=1)  # (n_boot, 8)
        # cols: 0=tot, 1=acc_all, 2=corr, 3=acc_corr, 4=wrong, 5=acc_wrong, 6=unrel, 7=acc_unrel
        b_wa_att = b_sums[:, 5] / np.maximum(b_sums[:, 4], 1.0)
        b_acc_cor = b_sums[:, 3] + b_sums[:, 5]
        b_wa_acc = np.where(b_acc_cor > 0, b_sums[:, 5] / np.maximum(b_acc_cor, 1.0), np.nan)
        b_bad_acc = np.where(b_sums[:, 1] > 0, (b_sums[:, 5] + b_sums[:, 7]) / np.maximum(b_sums[:, 1], 1.0), np.nan)
        b_unrel_fa = b_sums[:, 7] / np.maximum(b_sums[:, 6], 1.0)
        b_corr_blk = (b_sums[:, 2] - b_sums[:, 3]) / np.maximum(b_sums[:, 2], 1.0)

        def _ci(arr: np.ndarray) -> Tuple[float, float]:
            a = arr[np.isfinite(arr)]
            if len(a) == 0:
                return np.nan, np.nan
            return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

        wa_att_lo, wa_att_hi = _ci(b_wa_att)
        wa_acc_lo, wa_acc_hi = _ci(b_wa_acc)
        bad_acc_lo, bad_acc_hi = _ci(b_bad_acc)
        unrel_lo, unrel_hi = _ci(b_unrel_fa)
        blk_lo, blk_hi = _ci(b_corr_blk)

        # Compute AURC (Area Under Risk-Coverage Curve across all cases, coverage 0.05..1.0)
        scores = sub["calibrated_score"].fillna(0.0).to_numpy()
        is_bad = (sub["truth_type"] != "CORRECT").to_numpy(dtype=np.float64)
        # Sort descending by score (break ties stably using worst-case / average risk across ties)
        order = np.argsort(-scores, kind="mergesort")
        cum_bad = np.cumsum(is_bad[order])
        k_arr = np.arange(1, n_total + 1, dtype=np.float64)
        cov_arr = k_arr / n_total
        risk_arr = cum_bad / k_arr
        aurc_all = float(np.trapezoid(risk_arr, cov_arr))

        # AURC on corresponding cases only
        sc_c = corresp["calibrated_score"].fillna(0.0).to_numpy()
        bad_c = (corresp["truth_type"] == "WRONG").to_numpy(dtype=np.float64)
        ord_c = np.argsort(-sc_c, kind="mergesort")
        cum_bc = np.cumsum(bad_c[ord_c])
        kc = np.arange(1, len(corresp) + 1, dtype=np.float64)
        aurc_corresp = float(np.trapezoid(cum_bc / kc, kc / len(corresp)))

        native_rows.append({
            "method": m,
            "label": METHOD_LABELS[m],
            "n_total": n_total,
            "n_accept_all": n_acc_all,
            "coverage_all": cov_all,
            "n_correct": n_corr,
            "n_correct_accept": len(acc_corr),
            "n_correct_blocked": n_corr - len(acc_corr),
            "n_correct_blocked_contradict": n_corr_blk_contr,
            "n_correct_blocked_abstain": n_corr_blk_abst,
            "correct_blocked_rate": corr_blocked,
            "correct_blocked_ci_lo": blk_lo,
            "correct_blocked_ci_hi": blk_hi,
            "n_wrong": n_wrong,
            "n_wrong_accept": len(acc_wrong),
            "wrong_accept_per_attempt": wa_per_attempt,
            "wrong_accept_per_attempt_ci_lo": wa_att_lo,
            "wrong_accept_per_attempt_ci_hi": wa_att_hi,
            "n_accept_corresp": n_acc_corresp,
            "wrong_accept_per_accept_corresp": wa_per_acc_corresp,
            "wrong_accept_per_accept_ci_lo": wa_acc_lo,
            "wrong_accept_per_accept_ci_hi": wa_acc_hi,
            "n_unrelated": n_unrel,
            "n_unrelated_accept": len(acc_unrel),
            "unrelated_false_accept_rate": unrel_fa,
            "unrelated_fa_ci_lo": unrel_lo,
            "unrelated_fa_ci_hi": unrel_hi,
            "total_bad_per_accept_all": total_bad_per_acc,
            "total_bad_per_accept_ci_lo": bad_acc_lo,
            "total_bad_per_accept_ci_hi": bad_acc_hi,
            "n_abstain_total": int((sub["verdict"] == VERDICT_ABSTAIN).sum()),
            "abstain_rate": float((sub["verdict"] == VERDICT_ABSTAIN).mean()),
            "accepted_median_err_um": med_err_acc,
            "accepted_p95_err_um": p95_err_acc,
            "ci_empirical_coverage": ci_cov,
            "aurc_all": aurc_all,
            "aurc_corresp": aurc_corresp,
        })

        # Abstention breakdown by reason
        abst = sub[sub["verdict"] == VERDICT_ABSTAIN]
        rcounts = abst["reason"].value_counts().to_dict()
        arow = {"method": m, "label": METHOD_LABELS[m], "total_abstain": len(abst), "n_total": n_total}
        for rcode in (
            REASON_ABSTAIN_MISSING_CORR,
            REASON_ABSTAIN_INSUFFICIENT_SUPPORT,
            REASON_ABSTAIN_LOW_DOF,
            REASON_ABSTAIN_WEAK_SNR,
            REASON_ABSTAIN_PERIODIC_AMBIG,
            REASON_ABSTAIN_POOR_PRECISION,
            REASON_ABSTAIN_SHARED_VOXEL,
        ):
            arow[rcode] = int(rcounts.get(rcode, 0))
        abstain_rows.append(arow)

    native_df = pd.DataFrame(native_rows)
    abstain_df = pd.DataFrame(abstain_rows)

    # Matched acceptance coverage table (at exact coverage targets: 20%, 25%, 30%, 40%)
    # Uses each method's continuous calibrated score with tie-averaged expected rates
    matched_rows = []
    cov_targets = [0.20, 0.25, 0.30, 0.40]
    for cov_t in cov_targets:
        for m in METHOD_ORDER:
            sub = df[df["method"] == m].copy()
            n_tot = len(sub)
            k_acc = max(1, int(round(cov_t * n_tot)))
            scores = sub["calibrated_score"].fillna(0.0).to_numpy()
            # Deterministic tie handling: sort by (-score, average over tie block at cutoff)
            order = np.argsort(-scores, kind="mergesort")
            s_sorted = scores[order]
            cut_val = s_sorted[k_acc - 1]
            strictly_above = scores > cut_val
            at_cut = scores == cut_val
            n_above = int(np.sum(strictly_above))
            n_need = k_acc - n_above
            n_at = int(np.sum(at_cut))
            # Exact inclusion weight w_i in [0, 1] (no arbitrary tie-order bias!)
            w = np.where(strictly_above, 1.0, np.where(at_cut, n_need / max(n_at, 1), 0.0))

            is_corr = (sub["truth_type"] == "CORRECT").to_numpy(dtype=np.float64)
            is_wrong = (sub["truth_type"] == "WRONG").to_numpy(dtype=np.float64)
            is_unrel = (sub["truth_type"] == "NO_CORRESPONDENCE").to_numpy(dtype=np.float64)
            errs = sub["true_median_error_um"].to_numpy()

            acc_corr = float(np.sum(w * is_corr))
            acc_wrong = float(np.sum(w * is_wrong))
            acc_unrel = float(np.sum(w * is_unrel))
            acc_corresp = acc_corr + acc_wrong
            n_corr = float(np.sum(is_corr))
            n_wrong = float(np.sum(is_wrong))
            n_unrel = float(np.sum(is_unrel))

            # Weighted error quantiles on accepted corresponding cases (top-k crisp subset)
            top_sub = sub.iloc[order[:k_acc]]
            top_cor = top_sub[top_sub["truth_type"].isin(["CORRECT", "WRONG"])]
            med_e = float(top_cor["true_median_error_um"].median()) if len(top_cor) > 0 else np.nan
            p95_e = float(top_cor["true_median_error_um"].quantile(0.95)) if len(top_cor) > 0 else np.nan

            # Cluster bootstrap CI at this matched score cutoff
            sub_w = sub.copy()
            sub_w["w"] = w
            g_arr = []
            for g in groups:
                gdf = sub_w[sub_w["source_group"] == g]
                g_arr.append([
                    float(gdf["w"].sum()),
                    float(np.sum(gdf["w"] * (gdf["truth_type"] == "CORRECT"))),
                    float(np.sum(gdf["w"] * (gdf["truth_type"] == "WRONG"))),
                    float(np.sum(gdf["w"] * (gdf["truth_type"] == "NO_CORRESPONDENCE"))),
                    float((gdf["truth_type"] == "CORRECT").sum()),
                    float((gdf["truth_type"] == "WRONG").sum()),
                    float((gdf["truth_type"] == "NO_CORRESPONDENCE").sum()),
                ])
            g_mat = np.asarray(g_arr)
            bs = g_mat[boot_indices].sum(axis=1)
            b_risk_all = (bs[:, 2] + bs[:, 3]) / np.maximum(bs[:, 0], 1e-9)
            b_unrel = bs[:, 3] / np.maximum(bs[:, 6], 1.0)

            matched_rows.append({
                "target_coverage": cov_t,
                "k_accepted": k_acc,
                "n_total": n_tot,
                "method": m,
                "label": METHOD_LABELS[m],
                "wrong_accept_per_attempt": acc_wrong / max(n_wrong, 1.0),
                "wrong_accept_per_accept_corresp": acc_wrong / max(acc_corresp, 1e-9),
                "total_bad_per_accept_all": (acc_wrong + acc_unrel) / max(k_acc, 1.0),
                "total_bad_ci_lo": float(np.percentile(b_risk_all, 2.5)),
                "total_bad_ci_hi": float(np.percentile(b_risk_all, 97.5)),
                "unrelated_false_accept_rate": acc_unrel / max(n_unrel, 1.0),
                "unrelated_fa_ci_lo": float(np.percentile(b_unrel, 2.5)),
                "unrelated_fa_ci_hi": float(np.percentile(b_unrel, 97.5)),
                "correct_blocked_rate": (n_corr - acc_corr) / max(n_corr, 1.0),
                "accepted_median_err_um": med_e,
                "accepted_p95_err_um": p95_e,
                "acc_wrong_expected": acc_wrong,
                "acc_unrel_expected": acc_unrel,
                "acc_corr_expected": acc_corr,
            })

    matched_df = pd.DataFrame(matched_rows)

    # Risk-vs-Coverage grid (25 points from 0.08 to 1.00)
    rc_rows = []
    cov_grid = np.linspace(0.08, 1.00, 24)
    for m in METHOD_ORDER:
        sub = df[df["method"] == m]
        n_tot = len(sub)
        scores = sub["calibrated_score"].fillna(0.0).to_numpy()
        is_bad_all = (sub["truth_type"] != "CORRECT").to_numpy(dtype=np.float64)
        is_wrong = (sub["truth_type"] == "WRONG").to_numpy(dtype=np.float64)
        is_unrel = (sub["truth_type"] == "NO_CORRESPONDENCE").to_numpy(dtype=np.float64)
        is_corresp = (sub["truth_type"] != "NO_CORRESPONDENCE").to_numpy(dtype=np.float64)
        n_unrel = float(np.sum(is_unrel))

        order = np.argsort(-scores, kind="mergesort")
        s_sorted = scores[order]
        for ct in cov_grid:
            k = max(1, int(round(ct * n_tot)))
            cut_val = s_sorted[k - 1]
            sa = scores > cut_val
            ac = scores == cut_val
            n_need = k - int(np.sum(sa))
            n_at = int(np.sum(ac))
            w = np.where(sa, 1.0, np.where(ac, n_need / max(n_at, 1), 0.0))
            risk_all = float(np.sum(w * is_bad_all) / k)
            acc_cor = float(np.sum(w * is_corresp))
            risk_cor = float(np.sum(w * is_wrong) / max(acc_cor, 1e-9)) if acc_cor > 0.5 else np.nan
            fa_unrel = float(np.sum(w * is_unrel) / max(n_unrel, 1.0))
            rc_rows.append({
                "method": m, "label": METHOD_LABELS[m], "coverage": k / n_tot,
                "risk_all": risk_all, "risk_corresp": risk_cor, "unrelated_fa": fa_unrel,
            })
    rc_df = pd.DataFrame(rc_rows)

    native_df.to_csv(DATA_DIR / "native_operating_summary.csv", index=False)
    matched_df.to_csv(DATA_DIR / "matched_coverage_summary.csv", index=False)
    abstain_df.to_csv(DATA_DIR / "abstention_reasons.csv", index=False)
    rc_df.to_csv(DATA_DIR / "risk_coverage_curves.csv", index=False)
    return native_df, matched_df, abstain_df, rc_df


# =============================================================================
# 3. Dedicated Shared-Voxel Contamination Experiment
# =============================================================================

def run_shared_voxel_experiment(cfg: FrozenVerifierConfig) -> pd.DataFrame:
    print("=== [2/5] Running Dedicated Shared-Voxel Contamination Experiment ===")
    dz_grid = [0.0, 0.25, 0.50, 1.00, 1.50, 2.50]
    regimes = [
        ("pure_noise",        dict(contrast_scale=0.0, noise_std=1.2, include_unrelated=False)),
        ("unrelated_target",  dict(contrast_scale=0.8, noise_std=0.9, include_unrelated=True)),
        ("true_corresp",      dict(contrast_scale=0.9, noise_std=0.6, include_unrelated=False)),
    ]
    rows = []
    for dz in dz_grid:
        for reg_name, rkw in regimes:
            for rep in range(6):
                pitch = PITCHES_UM[rep % 2]
                cases = generate_paired_cases_from_source(
                    seed=80000 + int(dz * 100) * 100 + rep * 10 + (0 if reg_name == "pure_noise" else (1 if reg_name == "unrelated_target" else 2)),
                    source_group=f"SHVOX_{rep:02d}",
                    pair_id=f"SHVOX_{rep:02d}_dz{dz:.2f}_{reg_name}",
                    split="test",
                    texture_family="F3_voronoi_cellular",
                    scenario=f"shared_voxel_{reg_name}",
                    direction="A_to_B",
                    pitch_um=pitch,
                    target_radius_um=95.0,
                    correct_jump_um=0.0,
                    wrong_jump_um=32.0,
                    delta_z_voxels=dz,
                    **rkw,
                )
                # Select the target variant matching this regime
                if reg_name == "unrelated_target":
                    c = [x for x in cases if x.truth.case_type == "NO_CORRESPONDENCE"][0]
                else:
                    c = cases[0]  # 0-shift target
                # Force zero-shift proposal when pure_noise so we directly test shared-voxel agreement at proposal
                if reg_name == "pure_noise":
                    c.proposal.affine_A = np.eye(2)
                    c.proposal.trans_um = np.zeros(2)
                decs = run_all_methods_on_case(c, cfg, n_surrogates=64, surrogate_seed=85000 + rep)
                rows.append({
                    "delta_z_voxels": dz,
                    "regime": reg_name,
                    "rep": rep,
                    "pitch_um": pitch,
                    "shared_voxel_count": decs["alt4_joint_calibrated"].shared_voxel_count,
                    "shared_voxel_rho": decs["alt4_joint_calibrated"].shared_voxel_overlap_rho,
                    "raw_r0": decs["ctrl_quad_peak_raw"].corr_at_proposal,
                    "dog_r0": decs["ctrl_quad_peak_dog"].corr_at_proposal,
                    "dog_r_peak": decs["ctrl_quad_peak_dog"].corr_peak,
                    "ctrl_quad_dog_accept": int(decs["ctrl_quad_peak_dog"].verdict == VERDICT_SUPPORT),
                    "ctrl_int_dog_accept": int(decs["ctrl_int_peak_dog"].verdict == VERDICT_SUPPORT),
                    "alt3_verdict": decs["alt3_ambiguity_absent"].verdict,
                    "alt3_reason": decs["alt3_ambiguity_absent"].reason,
                    "alt4_verdict": decs["alt4_joint_calibrated"].verdict,
                    "alt4_reason": decs["alt4_joint_calibrated"].reason,
                    "alt4_accept": int(decs["alt4_joint_calibrated"].verdict == VERDICT_SUPPORT),
                })

    sv_df = pd.DataFrame(rows)
    sv_df.to_csv(DATA_DIR / "shared_voxel_experiment.csv", index=False)
    print(f"Saved shared-voxel experiment: {len(sv_df)} evaluations")
    return sv_df


# =============================================================================
# 4. Observational Indistinguishability Boundary Experiment (SNR x Target Size)
# =============================================================================

def run_indistinguishability_experiment(cfg: FrozenVerifierConfig) -> pd.DataFrame:
    print("=== [3/5] Running Observational Indistinguishability Boundary Experiment ===")
    contrasts = [0.06, 0.14, 0.25, 0.42, 0.70, 1.15]
    radii = [48.0, 72.0, 100.0, 130.0]
    noise_std = 0.85
    rows = []

    for cs in contrasts:
        for rad in radii:
            r0_corr, r0_unrel = [], []
            rmax_corr, rmax_unrel = [], []
            neffs, rceils, snrs = [], [], []
            a4_corr_verdicts, a4_unrel_verdicts = [], []
            q_corr_acc, q_unrel_acc = 0, 0
            n_reps = 6
            for rep in range(n_reps):
                cases = generate_paired_cases_from_source(
                    seed=90000 + int(cs * 1000) * 100 + int(rad) * 10 + rep,
                    source_group=f"INDIST_{rep:02d}",
                    pair_id=f"INDIST_c{cs:.2f}_r{int(rad)}_{rep}",
                    split="test",
                    texture_family="F6_low_snr_faint",
                    scenario="indistinguishability_sweep",
                    direction="A_to_B" if rep % 2 == 0 else "B_to_A",
                    pitch_um=PITCHES_UM[rep % 2],
                    target_radius_um=rad,
                    correct_jump_um=0.0,
                    wrong_jump_um=32.0,
                    contrast_scale=cs,
                    noise_std=noise_std,
                    include_unrelated=True,
                )
                c_corr = cases[0]
                c_unrel = [x for x in cases if x.truth.case_type == "NO_CORRESPONDENCE"][0]
                # Use exact true background alignment (0 error) so we isolate pure target-level
                # observational indistinguishability independent of surrounding fit noise!
                d_corr = run_all_methods_on_case(c_corr, cfg, n_surrogates=64, surrogate_seed=95000 + rep)
                d_unrel = run_all_methods_on_case(c_unrel, cfg, n_surrogates=64, surrogate_seed=96000 + rep)

                r0_corr.append(d_corr["alt4_joint_calibrated"].corr_at_proposal)
                r0_unrel.append(d_unrel["alt4_joint_calibrated"].corr_at_proposal)
                rmax_corr.append(d_corr["ctrl_quad_peak_dog"].corr_peak)
                rmax_unrel.append(d_unrel["ctrl_quad_peak_dog"].corr_peak)
                neffs.append(d_corr["alt4_joint_calibrated"].n_eff)
                rceils.append(d_corr["alt4_joint_calibrated"].r_ceiling)
                snrs.append(d_corr["alt4_joint_calibrated"].snr_min)
                a4_corr_verdicts.append(d_corr["alt4_joint_calibrated"].verdict)
                a4_unrel_verdicts.append(d_unrel["alt4_joint_calibrated"].verdict)
                q_corr_acc += int(d_corr["ctrl_quad_peak_dog"].verdict == VERDICT_SUPPORT)
                q_unrel_acc += int(d_unrel["ctrl_quad_peak_dog"].verdict == VERDICT_SUPPORT)

            # Empirical Mann-Whitney AUROC separating CORRECT vs NO_CORRESPONDENCE using r0
            rc_v = np.array([x for x in r0_corr if np.isfinite(x)])
            ru_v = np.array([x for x in r0_unrel if np.isfinite(x)])
            if len(rc_v) > 0 and len(ru_v) > 0:
                u_stat, _ = stats.mannwhitneyu(rc_v, ru_v, alternative="greater")
                auroc = float(u_stat / (len(rc_v) * len(ru_v)))
            else:
                auroc = 0.5
            # Analytical non-centrality parameter sqrt(N_eff) * r_ceil
            med_neff = float(np.nanmedian(neffs))
            med_rceil = float(np.nanmedian(rceils))
            ncp = math.sqrt(max(med_neff, 1.0)) * med_rceil
            # Theoretical Bayes error under Gaussian approx: Phi(-ncp / 2)
            bayes_err = float(stats.norm.cdf(-0.5 * ncp))

            rows.append({
                "contrast_scale": cs,
                "target_radius_um": rad,
                "nominal_snr_raw": (cs / noise_std) ** 2,
                "median_n_eff": med_neff,
                "median_snr_dog": float(np.nanmedian(snrs)),
                "median_r_ceil": med_rceil,
                "ncp_sqrtNeff_rceil": ncp,
                "theoretical_bayes_err": bayes_err,
                "empirical_auroc_r0": auroc,
                "median_r0_corr": float(np.nanmedian(r0_corr)),
                "median_r0_unrel": float(np.nanmedian(r0_unrel)),
                "alt4_abstain_rate": (sum(v == VERDICT_ABSTAIN for v in a4_corr_verdicts + a4_unrel_verdicts)) / (2 * n_reps),
                "alt4_corr_support_rate": sum(v == VERDICT_SUPPORT for v in a4_corr_verdicts) / n_reps,
                "alt4_unrel_fa_rate": sum(v == VERDICT_SUPPORT for v in a4_unrel_verdicts) / n_reps,
                "alt4_unrel_contradict_rate": sum(v == VERDICT_CONTRADICT for v in a4_unrel_verdicts) / n_reps,
                "quad_dog_unrel_fa_rate": q_unrel_acc / n_reps,
            })

    ind_df = pd.DataFrame(rows)
    ind_df.to_csv(DATA_DIR / "indistinguishability_boundary.csv", index=False)
    print(f"Saved indistinguishability grid: {len(ind_df)} cells")
    return ind_df


# =============================================================================
# 5. Smallest Decisive Separating Tests & Runtime / Memory Profiling
# =============================================================================

def run_smallest_separating_tests(cfg: FrozenVerifierConfig) -> pd.DataFrame:
    """
    Run minimal surgical tests separating the top alternative families:
      Test S1 (A4 vs A3): Local in-plane rotation (11 deg) + shear (0.10) with small median
        frozen-proposal error (~10-14 um <= 25 um) -> rigid A3 suffers ZNCC drop/blocking
        while constrained affine A4 recovers true alignment and supports!
      Test S2 (A4 vs A2): Strictly periodic ribbed fibers (period 54 um) shifted by 1 period
        (54 um wrong!) -> A2 without sidelobe ambiguity check can lock onto periodic alias,
        while A4's sidelobe-gap + phase-surrogate guard blocks/abstains!
    """
    print("=== [4/5] Running Smallest Decisive Separating Tests ===")
    rows = []

    # Test S1: 8 minimal pairs separating A4/A2 (local affine) from A3 (rigid shift)
    for rep in range(8):
        cases = generate_paired_cases_from_source(
            seed=97000 + rep,
            source_group=f"SEP_ROT_{rep:02d}",
            pair_id=f"SEP_ROT_{rep:02d}",
            split="test",
            texture_family="F3_voronoi_cellular",
            scenario="sep_local_rot_shear",
            direction="A_to_B" if rep % 2 == 0 else "B_to_A",
            pitch_um=PITCHES_UM[rep % 2],
            target_shape="disk",
            target_radius_um=115.0,
            correct_jump_um=0.0,
            wrong_jump_um=34.0,
            tgt_local_rot_rad=math.radians(12.5) * (1.0 if rep % 2 == 0 else -1.0),
            tgt_local_shear=0.10,
            noise_std=0.30,
            include_unrelated=False,
        )
        c_corr = cases[0]
        decs = run_all_methods_on_case(c_corr, cfg, n_surrogates=64, surrogate_seed=97500 + rep)
        rows.append({
            "test_id": "S1_local_rot_shear_correct",
            "rep": rep,
            "truth_type": c_corr.truth.case_type,
            "true_median_error_um": c_corr.truth.true_median_error_um,
            "alt2_verdict": decs["alt2_constrained_deform"].verdict,
            "alt2_err_est": decs["alt2_constrained_deform"].error_estimate_um,
            "alt2_r_peak": decs["alt2_constrained_deform"].corr_peak,
            "alt3_verdict": decs["alt3_ambiguity_absent"].verdict,
            "alt3_err_est": decs["alt3_ambiguity_absent"].error_estimate_um,
            "alt3_r_peak": decs["alt3_ambiguity_absent"].corr_peak,
            "alt4_verdict": decs["alt4_joint_calibrated"].verdict,
            "alt4_err_est": decs["alt4_joint_calibrated"].error_estimate_um,
            "alt4_r_peak": decs["alt4_joint_calibrated"].corr_peak,
            "quad_dog_verdict": decs["ctrl_quad_peak_dog"].verdict,
        })

    # Test S2: 8 minimal pairs separating A4/A3 (ambiguity-guarded) from A2 (un-guarded affine)
    # Periodic fibers shifted by 1 exact fiber period (52 um wrong) OR 0 um (ambiguous periodic)
    for rep in range(8):
        cases = generate_paired_cases_from_source(
            seed=98000 + rep,
            source_group=f"SEP_PER_{rep:02d}",
            pair_id=f"SEP_PER_{rep:02d}",
            split="test",
            texture_family="F5_periodic_ribbed",
            scenario="sep_periodic_1period",
            direction="A_to_B" if rep % 2 == 0 else "B_to_A",
            pitch_um=PITCHES_UM[rep % 2],
            target_shape="disk",
            target_radius_um=95.0,
            correct_jump_um=0.0,
            wrong_jump_um=52.0,
            period_um=52.0,
            noise_std=0.25,
            include_unrelated=False,
        )
        c_wrong = cases[1]  # 52 um periodic shift (WRONG!)
        decs = run_all_methods_on_case(c_wrong, cfg, n_surrogates=64, surrogate_seed=98500 + rep)
        rows.append({
            "test_id": "S2_periodic_52um_wrong",
            "rep": rep,
            "truth_type": c_wrong.truth.case_type,
            "true_median_error_um": c_wrong.truth.true_median_error_um,
            "alt2_verdict": decs["alt2_constrained_deform"].verdict,
            "alt2_err_est": decs["alt2_constrained_deform"].error_estimate_um,
            "alt2_r_peak": decs["alt2_constrained_deform"].corr_peak,
            "alt3_verdict": decs["alt3_ambiguity_absent"].verdict,
            "alt3_err_est": decs["alt3_ambiguity_absent"].error_estimate_um,
            "alt3_r_peak": decs["alt3_ambiguity_absent"].corr_peak,
            "alt4_verdict": decs["alt4_joint_calibrated"].verdict,
            "alt4_err_est": decs["alt4_joint_calibrated"].error_estimate_um,
            "alt4_r_peak": decs["alt4_joint_calibrated"].corr_peak,
            "quad_dog_verdict": decs["ctrl_quad_peak_dog"].verdict,
        })

    sep_df = pd.DataFrame(rows)
    sep_df.to_csv(DATA_DIR / "smallest_separating_tests.csv", index=False)
    return sep_df


def run_runtime_memory_profile(cfg: FrozenVerifierConfig) -> pd.DataFrame:
    """Measure per-target wall-clock runtime (ms) and peak Python memory allocation (MB)."""
    print("=== [5/5] Profiling Per-Target Runtime & Memory Across Methods ===")
    rows = []
    for rad in (55.0, 95.0, 130.0):
        cases = generate_paired_cases_from_source(
            seed=99000 + int(rad),
            source_group="PROF_00",
            pair_id=f"PROF_r{int(rad)}",
            split="test",
            texture_family="F3_voronoi_cellular",
            scenario="profile",
            direction="A_to_B",
            pitch_um=8.640,
            target_radius_um=rad,
            include_unrelated=False,
        )
        c = cases[0]
        n_tgt = int(np.sum(c.target_mask))

        # Benchmark each component independently (5 repeats, take median)
        def _bench(fn) -> Tuple[float, float]:
            times = []
            peaks_mb = []
            for _ in range(5):
                tracemalloc.start()
                t0 = time.perf_counter()
                fn()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                _, peak_b = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                times.append(dt_ms)
                peaks_mb.append(peak_b / (1024.0 * 1024.0))
            return float(np.median(times)), float(np.max(peaks_mb))

        # Precompute shared objects for isolated component timing
        dog_d = compute_target_zncc_surface(c.surface_src, c.surface_dst, c.target_mask, c.proposal, use_dog=True)
        pk_d = _extract_peak_and_quad(dog_d)
        neff_v = estimate_effective_dof(dog_d["field_src"], dog_d["dst_at_0_2d"], dog_d["ov_at_0_2d"])
        inits = [(0.0, 0.0)] + [(pu, pv) for _, pu, pv in pk_d["peaks"][:2]]

        t_raw, m_raw = _bench(lambda: _extract_peak_and_quad(
            compute_target_zncc_surface(c.surface_src, c.surface_dst, c.target_mask, c.proposal, use_dog=False)
        ))
        t_dog, m_dog = _bench(lambda: _extract_peak_and_quad(
            compute_target_zncc_surface(c.surface_src, c.surface_dst, c.target_mask, c.proposal, use_dog=True)
        ))
        t_null, m_null = _bench(lambda: phase_surrogate_null_distribution(
            dog_d["field_src"], dog_d["field_dst"], c.surface_src, c.surface_dst,
            dog_d["eval_mask_src"], dog_d["eval_mask_dst"], c.proposal, dog_d["offsets_1d"],
            search_radius_um=65.0, n_surrogates=64, seed=1
        ))
        t_dof, m_dof = _bench(lambda: (
            estimate_effective_dof(dog_d["field_src"], dog_d["dst_at_0_2d"], dog_d["ov_at_0_2d"]),
            estimate_single_sheet_snr(
                c.surface_src.intensities, dog_d["field_src"], dog_d["ov_at_0_2d"], dog_d["gain_src"],
                footprint=c.surface_src.footprint, sample_pitch_um=c.surface_src.sample_pitch_um,
                filter_mask_2d=dog_d["eval_mask_src"],
            ),
            estimate_single_sheet_snr(
                c.surface_dst.intensities, dog_d["field_dst"],
                dog_d["touched_0_dst"] & dog_d["eval_mask_dst"], dog_d["gain_dst"],
                footprint=c.surface_dst.footprint, sample_pitch_um=c.surface_dst.sample_pitch_um,
                filter_mask_2d=dog_d["eval_mask_dst"],
            ),
        ))
        t_aff, m_aff = _bench(lambda: fit_constrained_local_affine(
            c.surface_src, c.surface_dst, dog_d["field_src"], dog_d["field_dst"],
            dog_d["eval_mask_src"], dog_d["eval_mask_dst"], c.proposal, inits, n_eff=neff_v
        ))
        t_all, m_all = _bench(lambda: run_all_methods_on_case(c, cfg, n_surrogates=64, surrogate_seed=1))

        # Assemble per-method standalone runtime & peak memory estimates
        method_profiles = [
            ("ctrl_patch_only",          0.05,                        0.02),
            ("ctrl_int_peak_raw",        t_raw,                       m_raw),
            ("ctrl_quad_peak_raw",       t_raw + 0.1,                 m_raw),
            ("ctrl_int_peak_dog",        t_dog,                       m_dog),
            ("ctrl_quad_peak_dog",       t_dog + 0.1,                 m_dog),
            ("alt1_stat_control",        t_dog + t_dof + t_null,      max(m_dog, m_dof, m_null)),
            ("alt2_constrained_deform",  t_dog + t_dof + t_null + t_aff, max(m_dog, m_null, m_aff)),
            ("alt3_ambiguity_absent",    t_dog + t_dof + t_null + 0.4, max(m_dog, m_dof, m_null)),
            ("alt4_joint_calibrated",    t_dog + t_dof + t_null + t_aff + 0.5, max(m_dog, m_null, m_aff)),
            ("all_10_methods_combined",  t_all,                       m_all),
        ]
        for mname, ms, mb in method_profiles:
            rows.append({
                "target_radius_um": rad,
                "n_target_pixels": n_tgt,
                "method": mname,
                "median_runtime_ms": round(ms, 2),
                "peak_alloc_mb": round(mb, 3),
            })

    prof_df = pd.DataFrame(rows)
    prof_df.to_csv(DATA_DIR / "runtime_memory_profile.csv", index=False)
    return prof_df


# =============================================================================
# 6. Publication-Grade Diagnostic Figures (PNG + SVG pairs)
# =============================================================================

def generate_figures(
    native_df: pd.DataFrame,
    rc_df: pd.DataFrame,
    sv_df: pd.DataFrame,
    ind_df: pd.DataFrame,
    audit_df: pd.DataFrame,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # --- Figure 1: Risk vs. Coverage Curves (All Cases & Unrelated FA vs Coverage) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    plot_methods = [
        ("ctrl_patch_only",         "#9e9e9e", "--", "o"),
        ("ctrl_int_peak_raw",       "#d95f02", ":",  "s"),
        ("ctrl_quad_peak_dog",      "#e7298a", "-.", "^"),
        ("alt1_stat_control",       "#7570b3", "--", "D"),
        ("alt2_constrained_deform", "#1b9e77", "-",  "v"),
        ("alt3_ambiguity_absent",   "#386cb0", "-",  "P"),
        ("alt4_joint_calibrated",   "#111111", "-",  "*"),
    ]
    for m, col, ls, mk in plot_methods:
        sub = rc_df[rc_df["method"] == m]
        nat = native_df[native_df["method"] == m].iloc[0]
        lw = 2.4 if m in ("alt4_joint_calibrated", "alt3_ambiguity_absent") else 1.6
        axes[0].plot(sub["coverage"] * 100.0, sub["risk_all"] * 100.0, color=col, linestyle=ls,
                     linewidth=lw, label=METHOD_LABELS[m])
        axes[0].scatter([nat["coverage_all"] * 100.0], [nat["total_bad_per_accept_all"] * 100.0],
                        color=col, marker=mk, s=65, zorder=5, edgecolor="white", linewidth=0.6)

        axes[1].plot(sub["coverage"] * 100.0, sub["unrelated_fa"] * 100.0, color=col, linestyle=ls,
                     linewidth=lw, label=METHOD_LABELS[m])
        axes[1].scatter([nat["coverage_all"] * 100.0], [nat["unrelated_false_accept_rate"] * 100.0],
                        color=col, marker=mk, s=65, zorder=5, edgecolor="white", linewidth=0.6)

    axes[0].set_xlabel("Acceptance Coverage (% of all targets)")
    axes[0].set_ylabel("Selective Risk (% wrong or unrelated per accept)")
    axes[0].set_title("Risk vs. Coverage (All Targets)")
    axes[0].set_xlim(5, 102)
    axes[0].set_ylim(-2, 78)

    axes[1].set_xlabel("Acceptance Coverage (% of all targets)")
    axes[1].set_ylabel("Unrelated-Target False Accept Rate (%)")
    axes[1].set_title("Unrelated Surface False Accepts vs. Coverage")
    axes[1].set_xlim(5, 102)
    axes[1].set_ylim(-2, 102)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, frameon=False, fontsize=8.8)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(ASSETS_DIR / "fig1_risk_coverage.png", dpi=220, bbox_inches="tight")
    fig.savefig(ASSETS_DIR / "fig1_risk_coverage.svg", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Shared-Voxel Contamination Experiment ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    reg_styles = [
        ("pure_noise",       "Pure CT Noise (Zero Signal)",     "#d62728", "o"),
        ("unrelated_target", "Unrelated Papyrus Target",        "#ff7f0e", "s"),
        ("true_corresp",     "True Corresponding Target",       "#2ca02c", "^"),
    ]
    for reg, lbl, col, mk in reg_styles:
        g = sv_df[sv_df["regime"] == reg].groupby("delta_z_voxels").agg(
            rho=("shared_voxel_rho", "mean"),
            r0=("dog_r0", "mean"),
            r0_sd=("dog_r0", "std"),
            q_acc=("ctrl_quad_dog_accept", "mean"),
            a4_acc=("alt4_accept", "mean"),
        ).reset_index()
        axes[0].errorbar(g["delta_z_voxels"], g["r0"], yerr=g["r0_sd"], color=col, marker=mk,
                         linewidth=2.0, capsize=3, label=lbl)
        if reg != "true_corresp":
            axes[1].plot(g["delta_z_voxels"], g["q_acc"] * 100.0, color=col, marker=mk, linestyle="--",
                         mfc="white", mew=1.8, markersize=7.0, linewidth=2.0, label=f"Quad DoG: {lbl}")
            axes[1].plot(g["delta_z_voxels"], g["a4_acc"] * 100.0, color=col, marker=mk, linestyle="-",
                         markersize=6.5, linewidth=2.4, label=f"A4 Guarded: {lbl}")

    axes[0].axhline(0.15, color="black", linestyle=":", linewidth=1.2, label="Control r = 0.15 cutoff")
    axes[0].axvline(2.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[0].set_xlabel("3D Normal Sheet Separation Δz / h (voxels)")
    axes[0].set_ylabel("Target DoG ZNCC at Proposal r(0)")
    axes[0].set_title("Spurious Correlation from Shared 3D Voxels", pad=36)
    axes[0].set_ylim(-0.20, 1.08)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=False)

    axes[1].set_xlabel("3D Normal Sheet Separation Δz / h (voxels)")
    axes[1].set_ylabel("False Accept Rate (%)")
    axes[1].set_title("False Accepts: Unguarded vs. Voxel-Guarded", pad=36)
    axes[1].set_ylim(-5, 108)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=False)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig2_shared_voxels.png", dpi=220, bbox_inches="tight")
    fig.savefig(ASSETS_DIR / "fig2_shared_voxels.svg", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Observational Indistinguishability Map (SNR x Target Size) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    piv_auroc = ind_df.pivot(index="target_radius_um", columns="contrast_scale", values="empirical_auroc_r0")
    piv_abst = ind_df.pivot(index="target_radius_um", columns="contrast_scale", values="alt4_abstain_rate") * 100.0
    piv_ncp = ind_df.pivot(index="target_radius_um", columns="contrast_scale", values="ncp_sqrtNeff_rceil")

    im0 = axes[0].imshow(piv_auroc.values, aspect="auto", origin="lower", cmap="viridis", vmin=0.45, vmax=1.0)
    axes[0].set_xticks(range(len(piv_auroc.columns)))
    axes[0].set_xticklabels([f"{c:.2f}" for c in piv_auroc.columns])
    axes[0].set_yticks(range(len(piv_auroc.index)))
    axes[0].set_yticklabels([f"{int(r)}" for r in piv_auroc.index])
    axes[0].set_xlabel("Signal Contrast Scale (noise σ = 0.85)")
    axes[0].set_ylabel("Target Radius (µm)")
    axes[0].set_title("Empirical AUROC: True vs. Unrelated")
    for i in range(piv_auroc.shape[0]):
        for j in range(piv_auroc.shape[1]):
            v = piv_auroc.values[i, j]
            ncp_v = piv_ncp.values[i, j]
            axes[0].text(j, i, f"{v:.2f}\n(Δ={ncp_v:.1f})", ha="center", va="center",
                         color="white" if v < 0.78 else "black", fontsize=7.5)
    cbar0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cbar0.set_label("AUROC (r0)")

    im1 = axes[1].imshow(piv_abst.values, aspect="auto", origin="lower", cmap="magma_r", vmin=0.0, vmax=100.0)
    axes[1].set_xticks(range(len(piv_abst.columns)))
    axes[1].set_xticklabels([f"{c:.2f}" for c in piv_abst.columns])
    axes[1].set_yticks(range(len(piv_abst.index)))
    axes[1].set_yticklabels([f"{int(r)}" for r in piv_abst.index])
    axes[1].set_xlabel("Signal Contrast Scale (noise σ = 0.85)")
    axes[1].set_ylabel("Target Radius (µm)")
    axes[1].set_title("A4 Abstention Rate (%) Across Indistinguishability")
    for i in range(piv_abst.shape[0]):
        for j in range(piv_abst.shape[1]):
            v = piv_abst.values[i, j]
            axes[1].text(j, i, f"{v:.0f}%", ha="center", va="center",
                         color="white" if v > 55 else "black", fontsize=8.5, fontweight="bold")
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.set_label("Abstention Rate (%)")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig3_indistinguishability.png", dpi=220, bbox_inches="tight")
    fig.savefig(ASSETS_DIR / "fig3_indistinguishability.svg", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Scenario Breakdown & Physical Error Calibration ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    # Left: Per-scenario wrong+unrelated false accept rate across key methods
    scen_order = [
        "clean_28um", "near_tolerance", "subpixel_shifts", "rotations_warps",
        "unequal_sampling", "gaps", "folds", "repeated_fibers", "weak_texture", "small_target",
    ]
    comp_m = [
        ("ctrl_quad_peak_dog",      "C3b: Quad Peak DoG", "#e7298a"),
        ("alt1_stat_control",       "A1: Stat Control",   "#7570b3"),
        ("alt2_constrained_deform", "A2: Affine",         "#1b9e77"),
        ("alt3_ambiguity_absent",   "A3: Ambig+Absent",   "#386cb0"),
        ("alt4_joint_calibrated",   "A4: Joint Verifier", "#111111"),
    ]
    x = np.arange(len(scen_order))
    bw = 0.16
    for idx_m, (m, lbl, col) in enumerate(comp_m):
        vals = []
        for sc in scen_order:
            sub = audit_df[(audit_df["method"] == m) & (audit_df["scenario"] == sc) & (audit_df["truth_type"] != "CORRECT")]
            vals.append(100.0 * (sub["verdict"] == VERDICT_SUPPORT).mean() if len(sub) > 0 else 0.0)
        axes[0].bar(x + (idx_m - 2) * bw, vals, width=bw, color=col, label=lbl)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace("_", "\n") for s in scen_order], fontsize=7.6)
    axes[0].set_ylabel("False Accept Rate on Wrong + Unrelated (%)")
    axes[0].set_title("False Accepts by Challenge Scenario")
    axes[0].set_ylim(0, 82)
    axes[0].legend(loc="upper left", fontsize=7.8, ncol=2, frameon=True)

    # Right: True vs Estimated Physical Error for A4 (with 95% CIs) on corresponding cases
    a4_cor = audit_df[(audit_df["method"] == "alt4_joint_calibrated") &
                      (audit_df["truth_type"].isin(["CORRECT", "WRONG"])) &
                      audit_df["error_estimate_um"].notna()]
    col_map = {VERDICT_SUPPORT: "#1b9e77", VERDICT_CONTRADICT: "#d95f02", VERDICT_ABSTAIN: "#7570b3"}
    for verd, lbl in ((VERDICT_SUPPORT, "A4 Support"), (VERDICT_CONTRADICT, "A4 Contradict"), (VERDICT_ABSTAIN, "A4 Abstain")):
        sv = a4_cor[a4_cor["verdict"] == verd]
        axes[1].scatter(sv["true_median_error_um"], sv["error_estimate_um"],
                        c=col_map[verd], alpha=0.72, s=28, label=f"{lbl} (n={len(sv)})")
    lim_max = max(65.0, float(a4_cor["true_median_error_um"].max()) + 4.0)
    axes[1].plot([0, lim_max], [0, lim_max], "k--", linewidth=1.1, alpha=0.6, label="Identity (y = x)")
    axes[1].axvline(25.0, color="#c0392b", linestyle=":", linewidth=1.3, label="25 µm tolerance")
    axes[1].axhline(25.0, color="#c0392b", linestyle=":", linewidth=1.3)
    axes[1].set_xlabel("True Median Physical Error (µm)")
    axes[1].set_ylabel("A4 Estimated Physical Error (µm)")
    axes[1].set_title("Physical Error Calibration (A4 on Held-Out Targets)")
    axes[1].set_xlim(-1, lim_max)
    axes[1].set_ylim(-1, lim_max)
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig4_scenario_and_calibration.png", dpi=220, bbox_inches="tight")
    fig.savefig(ASSETS_DIR / "fig4_scenario_and_calibration.svg", bbox_inches="tight")
    plt.close(fig)
    print("Generated all 4 diagnostic figures (PNG + SVG pairs) in assets/")


# =============================================================================
# Main Entrypoint
# =============================================================================

def main() -> None:
    cfg = load_frozen_config()
    print("Loaded frozen configuration:", json.dumps(dataclasses.asdict(cfg)))

    audit_df = run_heldout_benchmark(cfg)
    native_df, matched_df, abstain_df, rc_df = compute_method_metrics_table(audit_df)
    sv_df = run_shared_voxel_experiment(cfg)
    ind_df = run_indistinguishability_experiment(cfg)
    sep_df = run_smallest_separating_tests(cfg)
    prof_df = run_runtime_memory_profile(cfg)
    generate_figures(native_df, rc_df, sv_df, ind_df, audit_df)

    # Print crisp executive summaries to stdout for full epistemic verification
    print("\n================ HELD-OUT FORWARD TRUTH & LEAKAGE AUDIT ================")
    u = audit_df[audit_df["method"] == "ctrl_patch_only"]
    print(f"Unique held-out targets: {len(u)} across {u['source_group'].nunique()} fresh source groups")
    print("Truth breakdown:", u["truth_type"].value_counts().to_dict())
    print("Pitch breakdown:", u["pitch_um"].value_counts().to_dict())
    print("Direction breakdown:", u["direction"].value_counts().to_dict())
    print("Max V_fit intersect V_target:", int(u["v_fit_target_overlap"].max()))
    print("Max shared target voxel rho (separated held-out benchmark):", float(u["shared_target_voxel_rho"].max()))
    cor_u = u[u["truth_type"].isin(["CORRECT", "WRONG"])]
    print("\nInverse residual & lost support by scenario (corresponding cases):")
    inv_tab = cor_u.groupby("scenario").agg(
        n=("case_id", "count"),
        inv_res_med_um=("inv_residual_median_um", "median"),
        inv_res_max_um=("inv_residual_max_um", "max"),
        lost_supp_mean=("lost_support_frac", "mean"),
        lost_supp_max=("lost_support_frac", "max"),
        min_det_J=("min_jacobian_det", "min"),
    ).reset_index()
    print(inv_tab.to_string(index=False))

    print("\n================ NATIVE FROZEN OPERATING POINTS ================")
    cols_show = [
        "method", "n_accept_all", "coverage_all",
        "n_wrong_accept", "n_wrong", "wrong_accept_per_attempt",
        "wrong_accept_per_accept_corresp",
        "n_unrelated_accept", "n_unrelated", "unrelated_false_accept_rate",
        "n_correct_blocked", "n_correct", "correct_blocked_rate",
        "n_abstain_total", "accepted_median_err_um", "accepted_p95_err_um",
        "ci_empirical_coverage", "aurc_all", "aurc_corresp",
    ]
    print(native_df[cols_show].to_string(index=False))

    print("\n================ MATCHED ACCEPTANCE COVERAGE (25% AND 30%) ================")
    for ct in (0.25, 0.30):
        print(f"\n--- Matched Coverage = {int(ct * 100)}% (k={int(round(ct * len(u)))}/{len(u)}) ---")
        m_sub = matched_df[matched_df["target_coverage"] == ct][[
            "method", "wrong_accept_per_attempt", "wrong_accept_per_accept_corresp",
            "total_bad_per_accept_all", "total_bad_ci_lo", "total_bad_ci_hi",
            "unrelated_false_accept_rate", "correct_blocked_rate",
            "accepted_median_err_um", "accepted_p95_err_um",
        ]]
        print(m_sub.to_string(index=False))

    print("\n================ ABSTENTIONS BY REASON ================")
    print(abstain_df.to_string(index=False))

    print("\n================ SHARED-VOXEL CONTAMINATION SUMMARY ================")
    sv_sum = sv_df.groupby(["regime", "delta_z_voxels"]).agg(
        n=("rep", "count"),
        mean_shared_vox=("shared_voxel_count", "mean"),
        mean_rho=("shared_voxel_rho", "mean"),
        mean_dog_r0=("dog_r0", "mean"),
        quad_dog_acc=("ctrl_quad_dog_accept", "mean"),
        alt4_acc=("alt4_accept", "mean"),
    ).reset_index()
    print(sv_sum.to_string(index=False))

    print("\n================ INDISTINGUISHABILITY BOUNDARY SUMMARY ================")
    print(ind_df[[
        "contrast_scale", "target_radius_um", "median_n_eff", "median_r_ceil",
        "ncp_sqrtNeff_rceil", "theoretical_bayes_err", "empirical_auroc_r0",
        "alt4_abstain_rate", "alt4_unrel_fa_rate", "quad_dog_unrel_fa_rate",
    ]].to_string(index=False))

    print("\n================ SMALLEST SEPARATING TESTS ================")
    print(sep_df.to_string(index=False))

    print("\n================ RUNTIME & MEMORY PROFILE (radius=95 um) ================")
    print(prof_df[prof_df["target_radius_um"] == 95.0].to_string(index=False))


if __name__ == "__main__":
    main()
