"""Reduce 16 parallel worker shards from the fresh held-out evaluation, verify
integrity and SHA-256 geometry-hash pairing, compute native metrics, source-clustered
paired uncertainty, attainable matched-coverage curves (without filling quotas with
refusals), and generate publication-grade PNG/SVG figures.
"""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SHARD_DIR = "/home/sandbox/workspace/.shards_984d7143-1527-4564-b401-70498d1db9a7"
DATA_DIR = "/home/sandbox/workspace/ct_shared_input_verification/data"
ASSET_DIR = "/home/sandbox/workspace/ct_shared_input_verification/assets"
METHODS = ["M1_Exclusion", "M2_CondNull", "M3_IndepContrast", "M4_AlwaysAbstain"]
METHOD_LABELS = {
    "M1_Exclusion": "M1: One-Sided Exclusion",
    "M2_CondNull": "M2: Conditional Null",
    "M3_IndepContrast": "M3: Outward Indep. Contrast",
    "M4_AlwaysAbstain": "M4: Always Abstain",
}
REGIME_ORDER = [
    "ZeroUnique_Thin",
    "ZeroUnique_ThickSlab",
    "NearAdjacent_Coupled",
    "PartialOverlap_Curved",
    "Folds_And_Gaps",
    "WellSeparated_Usable",
]


def load_and_verify_shards() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not os.path.isdir(SHARD_DIR):
        df = pd.read_csv(os.path.join(DATA_DIR, "fresh_heldout_records.csv"))
        fp_df = pd.read_csv(os.path.join(DATA_DIR, "fresh_source_footprints.csv"))
        with open(os.path.join(DATA_DIR, "fresh_summary.json")) as f:
            meta = json.load(f)["meta"]
        assert len(df) == 24 * 4 * 2 * 2 * 4, f"Unexpected record count: {len(df)}"
        assert df["source_id"].nunique() == 24
        assert (df.groupby("source_id")["geom_hash"].nunique() == 1).all()
        return df, fp_df, meta

    shard_files = sorted(glob.glob(os.path.join(SHARD_DIR, "*", "results.json")))
    assert len(shard_files) == 16, f"Expected 16 shards, found {len(shard_files)}"
    recs = []
    fps = []
    worker_times = []
    for sf in shard_files:
        with open(sf) as f:
            d = json.load(f)
        recs.extend(d["records"])
        fps.extend(d["footprints"])
        worker_times.append((d["worker"], d["n_sources"], d["n_records"], d["elapsed_s"]))

    df = pd.DataFrame(recs)
    fp_df = pd.DataFrame(fps).drop_duplicates(subset=["source_id"]).sort_values("source_id").reset_index(drop=True)

    # Deduplicate by exact primary key and verify completeness
    key_cols = ["source_id", "case", "noise_mode", "mix_mode", "method"]
    before = len(df)
    df = df.drop_duplicates(subset=key_cols).reset_index(drop=True)
    assert len(df) == before == 24 * 4 * 2 * 2 * 4, f"Unexpected record count: {len(df)}"
    assert df["source_id"].nunique() == 24
    assert len(fp_df) == 24

    # Verify SHA-256 geometry/mask/proposal hash invariance per source across ALL 16 paired instances
    hash_counts = df.groupby("source_id")["geom_hash"].nunique()
    assert (hash_counts == 1).all(), f"Hash invariance violated: {hash_counts[hash_counts != 1]}"

    df.to_csv(os.path.join(DATA_DIR, "fresh_heldout_records.csv"), index=False)
    fp_df.to_csv(os.path.join(DATA_DIR, "fresh_source_footprints.csv"), index=False)

    # Clean up shard directory now that verified CSVs are persisted
    shutil.rmtree(SHARD_DIR)
    meta = {
        "n_shards": len(shard_files),
        "n_sources": int(df["source_id"].nunique()),
        "n_records": int(len(df)),
        "worker_max_wall_s": float(max(t[3] for t in worker_times)),
        "worker_sum_cpu_s": float(sum(t[3] for t in worker_times)),
        "worker_median_s": float(np.median([t[3] for t in worker_times])),
    }
    return df, fp_df, meta


def compute_method_metrics(sub: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        dm = sub[sub["method"] == m]
        d_true = dm[dm["case"] == "true"]
        d_true_u = d_true[d_true["has_usable_unique_support"]]
        d_wrong = dm[dm["case"] == "wrong"]
        d_unrel = dm[dm["case"] == "unrelated"]
        d_noise = dm[dm["case"] == "noise_only"]
        d_nonwrong = dm[dm["case"] != "wrong"]

        # CI coverage on true + wrong where displacement truth exists
        d_ci_all = dm[dm["case"].isin(["true", "wrong"]) & dm["ci_lo_um"].notna() & dm["ci_hi_um"].notna()]
        ci_cov_avail = (
            ((d_ci_all["true_err_um"] >= d_ci_all["ci_lo_um"]) & (d_ci_all["true_err_um"] <= d_ci_all["ci_hi_um"])).mean()
            if len(d_ci_all) > 0 else np.nan
        )
        d_ci_dec = d_ci_all[d_ci_all["decision"] != "ABSTAIN"]
        ci_cov_dec = (
            ((d_ci_dec["true_err_um"] >= d_ci_dec["ci_lo_um"]) & (d_ci_dec["true_err_um"] <= d_ci_dec["ci_hi_um"])).mean()
            if len(d_ci_dec) > 0 else np.nan
        )

        rows.append({
            "method": m,
            "n_instances": len(dm),
            "true_ret_all": float((d_true["decision"] == "SUPPORT").mean()),
            "true_ret_usable": float((d_true_u["decision"] == "SUPPORT").mean()) if len(d_true_u) else np.nan,
            "wrong_contra_all": float((d_wrong["decision"] == "CONTRADICT").mean()),
            "wrong_contra_usable": float((d_wrong[d_wrong["has_usable_unique_support"]]["decision"] == "CONTRADICT").mean()) if len(d_wrong[d_wrong["has_usable_unique_support"]]) else np.nan,
            "false_supp_wrong": float((d_wrong["decision"] == "SUPPORT").mean()),
            "false_supp_unrel": float((d_unrel["decision"] == "SUPPORT").mean()),
            "false_supp_noise": float((d_noise["decision"] == "SUPPORT").mean()),
            "false_contra": float((d_nonwrong["decision"] == "CONTRADICT").mean()),
            "abstain_rate": float((dm["decision"] == "ABSTAIN").mean()),
            "hard_abstain_rate": float(dm["hard_abstained"].mean()),
            "ci_cov_non_hard": float(ci_cov_avail) if np.isfinite(ci_cov_avail) else np.nan,
            "ci_n_non_hard": int(len(d_ci_all)),
            "ci_cov_decided": float(ci_cov_dec) if np.isfinite(ci_cov_dec) else np.nan,
            "ci_n_decided": int(len(d_ci_dec)),
            "mean_runtime_s": float(dm["runtime_s"].mean()),
            "median_runtime_s": float(dm["runtime_s"].median()),
            "p95_runtime_s": float(dm["runtime_s"].quantile(0.95)),
        })
    return pd.DataFrame(rows)


def paired_source_bootstrap(
    sub: pd.DataFrame,
    m_a: str,
    m_b: str,
    metric_fn,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    """Cluster-bootstrap paired difference (m_a - m_b) over independent frozen sources (unit = source_id)."""
    sources = sorted(sub["source_id"].unique())
    vals_a = np.array([metric_fn(sub[(sub["source_id"] == s) & (sub["method"] == m_a)]) for s in sources], dtype=np.float64)
    vals_b = np.array([metric_fn(sub[(sub["source_id"] == s) & (sub["method"] == m_b)]) for s in sources], dtype=np.float64)
    valid = np.isfinite(vals_a) & np.isfinite(vals_b)
    va, vb = vals_a[valid], vals_b[valid]
    diffs = va - vb
    n_s = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_s, size=(n_boot, n_s))
    boot_means = diffs[idx].mean(axis=1)
    # Exact two-sided paired sign test + Wilcoxon when non-zero diffs exist
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) > 0:
        n_pos = int(np.sum(nz > 0))
        sign_p = float(stats.binomtest(n_pos, len(nz), 0.5).pvalue)
        try:
            wilc_p = float(stats.wilcoxon(nz).pvalue)
        except Exception:
            wilc_p = sign_p
    else:
        n_pos = 0
        sign_p = 1.0
        wilc_p = 1.0
    return {
        "n_sources": n_s,
        "mean_a": float(va.mean()),
        "mean_b": float(vb.mean()),
        "diff": float(diffs.mean()),
        "ci_lo": float(np.percentile(boot_means, 2.5)),
        "ci_hi": float(np.percentile(boot_means, 97.5)),
        "n_discordant_sources": int(len(nz)),
        "n_a_gt_b": n_pos,
        "n_b_gt_a": int(len(nz) - n_pos),
        "sign_p": sign_p,
        "wilcoxon_p": wilc_p,
    }


def compute_attainable_risk_coverage(sub: pd.DataFrame) -> dict:
    """Compute attainable support coverage vs false support rates (wrong & unrelated separately)
    strictly over non-hard-abstained instances. NEVER fills quotas with refusals!
    """
    out = {}
    for m in METHODS:
        dm = sub[sub["method"] == m].copy()
        n_total = len(dm)
        d_true = dm[dm["case"] == "true"]
        d_wrong = dm[dm["case"] == "wrong"]
        d_unrel = dm[dm["case"] == "unrelated"]
        d_noise = dm[dm["case"] == "noise_only"]

        # Attainable pool: instances where method did NOT hard-abstain and has finite support_score
        # and is NOT flagged as CONTRADICT (contradiction is a distinct decision, not support)
        att = dm[(~dm["hard_abstained"]) & dm["support_score"].notna() & (dm["decision"] != "CONTRADICT")].copy()
        c_max_all = len(att) / n_total
        c_max_true = len(att[att["case"] == "true"]) / max(len(d_true), 1)

        if len(att) == 0:
            out[m] = {
                "c_max_support_all": 0.0,
                "c_max_true_ret": 0.0,
                "curve": [],
            }
            continue

        # Sort descending by support_score to trace exact Pareto frontier
        scores = np.sort(att["support_score"].unique())[::-1]
        curve = []
        for thr in scores:
            sel_all = att[att["support_score"] >= thr]
            cov_all = len(sel_all) / n_total
            t_ret = (sel_all["case"] == "true").sum() / len(d_true)
            fs_w = (sel_all["case"] == "wrong").sum() / len(d_wrong)
            fs_u = (sel_all["case"] == "unrelated").sum() / len(d_unrel)
            fs_n = (sel_all["case"] == "noise_only").sum() / len(d_noise)
            curve.append({
                "thr": float(thr),
                "support_coverage_all": float(cov_all),
                "true_retention": float(t_ret),
                "false_supp_wrong": float(fs_w),
                "false_supp_unrel": float(fs_u),
                "false_supp_noise": float(fs_n),
                "false_supp_any_non_true": float((sel_all["case"] != "true").sum() / (len(d_wrong) + len(d_unrel) + len(d_noise))),
            })
        out[m] = {
            "c_max_support_all": float(c_max_all),
            "c_max_true_ret": float(c_max_true),
            "curve": curve,
        }
    return out


def interpolate_at_matched_true_ret(curve: list[dict], target_ret: float) -> dict | None:
    """Return lowest-risk operating point achieving at least target_ret within attainable range."""
    if not curve:
        return None
    cands = [pt for pt in curve if pt["true_retention"] >= target_ret - 1e-12]
    if not cands:
        return None
    # First point reaching target_ret (highest threshold -> lowest false support)
    return cands[0]


def make_figures(df: pd.DataFrame, fp_df: pd.DataFrame, rc_data: dict, cex_json: dict) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    colors = {
        "M1_Exclusion": "#D95F02",
        "M2_CondNull": "#1B9E77",
        "M3_IndepContrast": "#7570B3",
        "M4_AlwaysAbstain": "#666666",
    }

    # ------------------------------------------------------------------
    # FIGURE 1: Per-Regime Native Decisions & 2x2 Physics Crossing
    # ------------------------------------------------------------------
    sub_cc = df[df["noise_mode"] == "common_corr"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=220)

    x = np.arange(len(REGIME_ORDER))
    w = 0.25
    short_reg = ["ZeroUniq\nThin", "ZeroUniq\nThickSlab", "NearAdj\nCoupled", "Partial\nOverlap", "Folds &\nGaps", "Well\nSeparated"]

    # Panel A: True Support Retention by Regime (single-scan common_corr)
    ax = axes[0, 0]
    for mi, m in enumerate(["M1_Exclusion", "M2_CondNull", "M3_IndepContrast"]):
        vals = [
            (sub_cc[(sub_cc["regime"] == r) & (sub_cc["method"] == m) & (sub_cc["case"] == "true")]["decision"] == "SUPPORT").mean()
            for r in REGIME_ORDER
        ]
        ax.bar(x + (mi - 1) * w, vals, width=w, color=colors[m], edgecolor="white", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(short_reg)
    ax.set_ylabel("True Support Retention (fraction)")
    ax.set_ylim(0, 1.18)
    ax.axvline(2.5, color="#444444", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.text(1.0, 1.09, "No raw unique support", ha="center", fontsize=8.2, color="#333333", fontweight="bold")
    ax.text(4.0, 1.09, "Usable unique support", ha="center", fontsize=8.2, color="#333333", fontweight="bold")
    ax.set_title("A. True Support Retention by Regime")

    # Panel B: False Support Breakdown (Solid: Unrelated, Hatched: Wrong)
    ax = axes[0, 1]
    max_stack = 0.0
    for mi, m in enumerate(["M1_Exclusion", "M2_CondNull", "M3_IndepContrast"]):
        fs_u = [
            (sub_cc[(sub_cc["regime"] == r) & (sub_cc["method"] == m) & (sub_cc["case"] == "unrelated")]["decision"] == "SUPPORT").mean()
            for r in REGIME_ORDER
        ]
        fs_w = [
            (sub_cc[(sub_cc["regime"] == r) & (sub_cc["method"] == m) & (sub_cc["case"] == "wrong")]["decision"] == "SUPPORT").mean()
            for r in REGIME_ORDER
        ]
        max_stack = max(max_stack, max(u + ww for u, ww in zip(fs_u, fs_w)))
        ax.bar(x + (mi - 1) * w, fs_u, width=w * 0.9, color=colors[m], alpha=0.92, edgecolor="white")
        ax.bar(x + (mi - 1) * w, fs_w, bottom=fs_u, width=w * 0.9, color=colors[m], alpha=0.40, hatch="///", edgecolor=colors[m])
    ax.set_xticks(x)
    ax.set_xticklabels(short_reg)
    ax.set_ylabel("Stacked False Support (fraction)")
    ax.set_ylim(0, max(0.85, max_stack * 1.25))
    ax.axvline(2.5, color="#444444", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axhline(0.05, color="#B22222", linestyle=":", linewidth=1.1)
    ax.set_title("B. False Support: Unrelated (solid) + Wrong (hatched)")

    # Panel C: Correct Contradiction on Wrong Proposals by Regime
    ax = axes[1, 0]
    for mi, m in enumerate(["M1_Exclusion", "M2_CondNull", "M3_IndepContrast"]):
        vals = [
            (sub_cc[(sub_cc["regime"] == r) & (sub_cc["method"] == m) & (sub_cc["case"] == "wrong")]["decision"] == "CONTRADICT").mean()
            for r in REGIME_ORDER
        ]
        ax.bar(x + (mi - 1) * w, vals, width=w, color=colors[m], edgecolor="white", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(short_reg)
    ax.set_ylabel("Wrong-Proposal Contradiction (fraction)")
    ax.set_ylim(0, 1.15)
    ax.axvline(2.5, color="#444444", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_title("C. Displaced-Correspondence Contradiction Rate")

    # Panel D: 2x2 Physics Crossing - Unrelated False Support
    ax = axes[1, 1]
    cells = [
        ("common_corr", "mixed", "Common Noise\nMixed Clean"),
        ("common_corr", "unmixed", "Common Noise\nUnmixed Clean"),
        ("indep_ctrl", "mixed", "Indep. Ctrl\nMixed Clean"),
        ("indep_ctrl", "unmixed", "Indep. Ctrl\nUnmixed Clean"),
    ]
    xc = np.arange(len(cells))
    max_d = 0.0
    for mi, m in enumerate(["M1_Exclusion", "M2_CondNull", "M3_IndepContrast"]):
        vals = [
            (df[(df["noise_mode"] == nm) & (df["mix_mode"] == mm) & (df["method"] == m) & (df["case"] == "unrelated")]["decision"] == "SUPPORT").mean()
            for nm, mm, _ in cells
        ]
        max_d = max(max_d, max(vals))
        ax.bar(xc + (mi - 1) * w, vals, width=w, color=colors[m], edgecolor="white", linewidth=0.6)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[2] for c in cells])
    ax.set_ylabel("Unrelated False Support (fraction)")
    ax.set_ylim(0, max(0.20, max_d * 1.35))
    ax.axhline(0.05, color="#B22222", linestyle=":", linewidth=1.1)
    ax.set_title("D. 2x2 Physics Crossing: Unrelated False Support")

    # Shared figure-level legend strictly outside all axes
    legend_handles = [
        Patch(facecolor=colors["M1_Exclusion"], edgecolor="white", label=METHOD_LABELS["M1_Exclusion"]),
        Patch(facecolor=colors["M2_CondNull"], edgecolor="white", label=METHOD_LABELS["M2_CondNull"]),
        Patch(facecolor=colors["M3_IndepContrast"], edgecolor="white", label=METHOD_LABELS["M3_IndepContrast"]),
        Patch(facecolor="#555555", alpha=0.90, edgecolor="white", label="Panel B solid: Unrelated"),
        Patch(facecolor="#555555", alpha=0.35, hatch="///", edgecolor="#333333", label="Panel B hatched: Wrong"),
        Line2D([0], [0], color="#B22222", linestyle=":", linewidth=1.3, label="5% reference threshold"),
    ]
    fig.suptitle("Held-Out Native Verification Outcomes", fontsize=12, fontweight="bold", y=0.99)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=False,
        columnspacing=1.4,
        handletextpad=0.6,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(ASSET_DIR, f"fig1_native_decisions_by_regime.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 2: Attainable Matched Coverage vs Native Operating Points
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), dpi=220)

    for ax, y_key, y_label, title in [
        (axes[0], "false_supp_unrel", "False Support on Unrelated (fraction)", "A. Risk-Coverage: Unrelated Targets"),
        (axes[1], "false_supp_wrong", "False Support on Wrong (fraction)", "B. Risk-Coverage: Wrong Proposals"),
    ]:
        max_y = 0.15
        for m in ["M1_Exclusion", "M2_CondNull", "M3_IndepContrast"]:
            curve = rc_data[m]["curve"]
            if curve:
                xs = [pt["true_retention"] for pt in curve]
                ys = [pt[y_key] for pt in curve]
                max_y = max(max_y, max(ys))
                ax.step(xs, ys, where="post", color=colors[m], linewidth=2.0)
                ax.scatter([xs[-1]], [ys[-1]], color=colors[m], marker="x", s=60, zorder=5)
            dm = sub_cc[sub_cc["method"] == m]
            nat_ret = (dm[dm["case"] == "true"]["decision"] == "SUPPORT").mean()
            case_k = "unrelated" if y_key == "false_supp_unrel" else "wrong"
            nat_fs = (dm[dm["case"] == case_k]["decision"] == "SUPPORT").mean()
            max_y = max(max_y, nat_fs)
            ax.scatter([nat_ret], [nat_fs], color=colors[m], edgecolor="black", s=85, zorder=6, marker="o")

        ax.scatter([0.0], [0.0], color=colors["M4_AlwaysAbstain"], marker="s", s=75, edgecolor="black", zorder=6)
        ax.axhline(0.05, color="#B22222", linestyle=":", linewidth=1.1, alpha=0.85)
        ax.set_xlabel("Attainable True Support Retention (fraction)")
        ax.set_ylabel(y_label)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.02, max(0.32, max_y * 1.18))
        ax.set_title(title)

    fig2_handles = [
        Line2D([0], [0], color=colors["M1_Exclusion"], lw=2.0, label=f"{METHOD_LABELS['M1_Exclusion']} (c_max={rc_data['M1_Exclusion']['c_max_true_ret']:.2f})"),
        Line2D([0], [0], color=colors["M2_CondNull"], lw=2.0, label=f"{METHOD_LABELS['M2_CondNull']} (c_max={rc_data['M2_CondNull']['c_max_true_ret']:.2f})"),
        Line2D([0], [0], color=colors["M3_IndepContrast"], lw=2.0, label=f"{METHOD_LABELS['M3_IndepContrast']} (c_max={rc_data['M3_IndepContrast']['c_max_true_ret']:.2f})"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=colors["M4_AlwaysAbstain"], markeredgecolor="black", markersize=7, label="M4: Always Abstain (0, 0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888", markeredgecolor="black", markersize=7.5, label="Frozen native operating point"),
        Line2D([0], [0], marker="x", color="#444444", linestyle="None", markersize=7, label="Max attainable (no refusal fill)"),
    ]
    fig.suptitle("Native Decisions vs. Attainable Matched Coverage", fontsize=12, fontweight="bold", y=0.99)
    fig.legend(
        handles=fig2_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0.10, 1, 0.94])
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(ASSET_DIR, f"fig2_attainable_matched_coverage.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 3: Identifiability Bound, Counterexample & Footprint/Rank Diagnostics
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.0), dpi=220)

    # Panel A: Analytical Identifiability Ceiling vs 3D Separation d (voxels)
    ax = axes[0]
    d_grid = np.linspace(0.0, 4.5, 300)
    rho_trilin = np.where(d_grid < 1.0, (0.5 - 0.5 * d_grid**2) / (0.5 + 0.5 * d_grid**2), 0.0)
    rho_psf = np.exp(-(d_grid**2) / (4.0 * 0.85**2))
    rho_noise = np.exp(-(d_grid**2) / (2.0 * 2.2**2))
    rho_env = np.maximum.reduce([rho_trilin, rho_psf, rho_noise])

    ax.fill_between(d_grid, 0, rho_env, color="#FDE0DD", alpha=0.65, label="Unidentifiable ceiling")
    ax.plot(d_grid, rho_trilin, color="#D95F02", linewidth=1.8, linestyle="--", label="Shared trilinear voxels")
    ax.plot(d_grid, rho_psf, color="#7570B3", linewidth=1.8, linestyle="-.", label="PSF blur (sigma=0.85 vox)")
    ax.plot(d_grid, rho_noise, color="#1B9E77", linewidth=1.8, label="Corr. noise (lambda=2.2 vox)")
    ax.axvline(0.25, color="#B22222", linestyle=":", linewidth=1.2)
    ax.text(0.35, 0.12, "Counterexample\n(d=0.25 vox,\nrho_vox=15/17)", fontsize=7.6, color="#B22222")
    ax.set_xlabel("3D Normal Separation d (voxels)")
    ax.set_ylabel("Zero-Lag Nuisance Ceiling (corr.)")
    ax.set_xlim(0, 4.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("A. Single-Scan Identifiability Ceiling")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.5)

    # Panel B: Counterexample 8/8 Reproduction
    ax = axes[1]
    cex_cats = ["Logistic\nIndepNoise", "Logistic\nNoiseless", "ThinSheet\nIndepNoise", "ThinSheet\nNoiseless"]
    m0_r = [entry["counts"]["M0_Rigid"]["SUPPORT"] / 8.0 for entry in cex_json["unrelated"]]
    m0_a = [entry["counts"]["M0_Affine"]["SUPPORT"] / 8.0 for entry in cex_json["unrelated"]]
    m1_c = [entry["counts"]["M1_Excl"]["SUPPORT"] / 8.0 for entry in cex_json["unrelated"]]
    m2_c = [entry["counts"]["M2_CondNull"]["SUPPORT"] / 8.0 for entry in cex_json["unrelated"]]
    m3_c = [entry["counts"]["M3_Indep"]["SUPPORT"] / 8.0 for entry in cex_json["unrelated"]]
    x2 = np.arange(len(cex_cats))
    w2 = 0.16
    ax.bar(x2 - 2 * w2, m0_r, width=w2, color="#B22222", label="M0 Naive Rigid")
    ax.bar(x2 - 1 * w2, m0_a, width=w2, color="#E31A1C", alpha=0.72, hatch="//", edgecolor="#7F0000", label="M0 Naive Affine")
    ax.bar(x2 + 0 * w2, m1_c, width=w2, color=colors["M1_Exclusion"], label="M1 Exclusion")
    ax.bar(x2 + 1 * w2, m2_c, width=w2, color=colors["M2_CondNull"], label="M2 Cond. Null")
    ax.bar(x2 + 2 * w2, m3_c, width=w2, color=colors["M3_IndepContrast"], label="M3 Indep. Contrast")
    ax.set_xticks(x2)
    ax.set_xticklabels(cex_cats, fontsize=8.0)
    ax.set_ylabel("Unrelated False Support (fraction)")
    ax.set_ylim(0, 1.15)
    ax.set_title("B. Flat Counterexample (0.25 vox)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.5)

    # Panel C: Effective Rank & Raw vs DoG Shared Footprint across Regimes
    ax = axes[2]
    reg_fp = fp_df.groupby("regime").agg(
        raw_sh=("n_vox_raw_shared", "mean"),
        dog_sh=("n_vox_dog_shared", "mean"),
        op_rank=("operator_eff_rank", "mean"),
    ).reindex(REGIME_ORDER)
    xr = np.arange(len(REGIME_ORDER))
    ax.bar(xr - 0.18, reg_fp["raw_sh"], width=0.34, color="#386CB0", label="Raw shared voxels")
    ax.bar(xr + 0.18, reg_fp["dog_sh"], width=0.34, color="#FDC086", edgecolor="#B15928", label="DoG (12/75 um) shared")
    ax.set_xticks(xr)
    ax.set_xticklabels(["ZU\nThin", "ZU\nSlab", "Near\nAdj", "Part\nOvlp", "Folds\nGaps", "Well\nSep"], fontsize=8.0)
    ax.set_ylabel("Mean Shared 3D Voxels (count)")
    ax.set_ylim(0, max(reg_fp["dog_sh"].max(), reg_fp["raw_sh"].max()) * 1.18)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xr, reg_fp["op_rank"], color="#111111", marker="o", linewidth=1.7, markersize=5, label="DoG operator eff. rank")
    ax2.set_ylabel("DoG Effective Rank (r_eff)")
    ax2.set_ylim(0, max(125.0, reg_fp["op_rank"].max() * 1.18))
    ax.set_title("C. Shared Footprint & Effective Rank")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7.5)

    fig.suptitle("Identifiability Ceiling, Counterexample & Footprint", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.14, 1, 0.93])
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(ASSET_DIR, f"fig3_counterexample_and_identifiability.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df, fp_df, meta = load_and_verify_shards()
    with open(os.path.join(DATA_DIR, "counterexample_results.json")) as f:
        cex_json = json.load(f)

    print(f"=== INTEGRITY & RUNTIME SUMMARY ===")
    print(f"Verified {meta['n_records']} records across {meta['n_sources']} fresh held-out sources from {meta['n_shards']} workers.")
    print(f"SHA-256 geometry/mask/proposal hash invariance: PASSED (1 unique hash per source across all 16 paired instances).")
    print(f"Parallel wave max wall-clock: {meta['worker_max_wall_s']:.1f}s | median worker: {meta['worker_median_s']:.1f}s | sum CPU: {meta['worker_sum_cpu_s']:.1f}s")

    # 1. Native metrics on Single-Scan Physics (common_corr) and each 2x2 cell
    sub_cc = df[df["noise_mode"] == "common_corr"]
    tbl_cc = compute_method_metrics(sub_cc)
    print("\n=== NATIVE DECISIONS: SINGLE-SCAN PHYSICS (common_corr, mixed + unmixed, N=192 inst/method) ===")
    print(tbl_cc.to_markdown(index=False, floatfmt=".3f"))

    print("\n=== NATIVE DECISIONS BY 2x2 PHYSICS CELL ===")
    cell_tables = {}
    for nm in ("common_corr", "indep_ctrl"):
        for mm in ("mixed", "unmixed"):
            sub_cell = df[(df["noise_mode"] == nm) & (df["mix_mode"] == mm)]
            t = compute_method_metrics(sub_cell)
            cell_tables[f"{nm}__{mm}"] = t
            print(f"\n--- Cell: {nm} x {mm} (N=96 inst/method, 24 sources) ---")
            print(t[["method", "true_ret_all", "true_ret_usable", "wrong_contra_all", "false_supp_wrong", "false_supp_unrel", "false_supp_noise", "false_contra", "abstain_rate", "ci_cov_non_hard"]].to_markdown(index=False, floatfmt=".3f"))

    # 2. Per-Regime breakdown (common_corr)
    print("\n=== PER-REGIME BREAKDOWN (common_corr, 4 sources x 2 mix modes = 8 inst/case/regime) ===")
    reg_rows = []
    for reg in REGIME_ORDER:
        for m in METHODS[:3]:
            dm = sub_cc[(sub_cc["regime"] == reg) & (sub_cc["method"] == m)]
            dt, dw, du, dn = [dm[dm["case"] == c] for c in ("true", "wrong", "unrelated", "noise_only")]
            reg_rows.append({
                "regime": reg,
                "method": m,
                "True_SUPP": f"{(dt['decision']=='SUPPORT').sum()}/{len(dt)}",
                "Wrong_CONTRA": f"{(dw['decision']=='CONTRADICT').sum()}/{len(dw)}",
                "Wrong_SUPP": f"{(dw['decision']=='SUPPORT').sum()}/{len(dw)}",
                "Unrel_SUPP": f"{(du['decision']=='SUPPORT').sum()}/{len(du)}",
                "Noise_SUPP": f"{(dn['decision']=='SUPPORT').sum()}/{len(dn)}",
                "False_CONTRA": f"{(dm[dm['case']!='wrong']['decision']=='CONTRADICT').sum()}/{len(dm[dm['case']!='wrong'])}",
                "Abstain": f"{(dm['decision']=='ABSTAIN').mean():.2f}",
            })
    reg_df = pd.DataFrame(reg_rows)
    print(reg_df.to_markdown(index=False))

    # 3. Paired Source Uncertainty (unit = 24 independent frozen fresh sources)
    print("\n=== PAIRED SOURCE UNCERTAINTY (24 Independent Fresh Sources, 10,000 Source-Cluster Bootstrap) ===")
    metric_specs = [
        ("FalseSupp(Unrelated)", lambda d: float((d[d["case"] == "unrelated"]["decision"] == "SUPPORT").mean())),
        ("FalseSupp(Wrong)", lambda d: float((d[d["case"] == "wrong"]["decision"] == "SUPPORT").mean())),
        ("FalseSupp(NoiseOnly)", lambda d: float((d[d["case"] == "noise_only"]["decision"] == "SUPPORT").mean())),
        ("TrueRetention(All)", lambda d: float((d[d["case"] == "true"]["decision"] == "SUPPORT").mean())),
        ("TrueRetention(Usable)", lambda d: float((d[(d["case"] == "true") & d["has_usable_unique_support"]]["decision"] == "SUPPORT").mean()) if len(d[(d["case"] == "true") & d["has_usable_unique_support"]]) else np.nan),
        ("WrongContradiction(All)", lambda d: float((d[d["case"] == "wrong"]["decision"] == "CONTRADICT").mean())),
        ("FalseContradiction", lambda d: float((d[d["case"] != "wrong"]["decision"] == "CONTRADICT").mean())),
    ]
    pair_rows = []
    for ma, mb in [("M2_CondNull", "M1_Exclusion"), ("M3_IndepContrast", "M1_Exclusion"), ("M3_IndepContrast", "M2_CondNull")]:
        for mlabel, mfn in metric_specs:
            res = paired_source_bootstrap(sub_cc, ma, mb, mfn)
            pair_rows.append({
                "comparison": f"{ma} - {mb}",
                "metric": mlabel,
                "n_src": res["n_sources"],
                "mean_A": res["mean_a"],
                "mean_B": res["mean_b"],
                "diff": res["diff"],
                "ci_95": f"[{res['ci_lo']:+.3f}, {res['ci_hi']:+.3f}]",
                "disc_AgtB_BgtA": f"{res['n_a_gt_b']}/{res['n_b_gt_a']}",
                "sign_p": res["sign_p"],
                "wilcox_p": res["wilcoxon_p"],
            })
    pair_df = pd.DataFrame(pair_rows)
    print(pair_df.to_markdown(index=False, floatfmt=".4f"))
    pair_df.to_csv(os.path.join(DATA_DIR, "paired_source_uncertainty.csv"), index=False)

    # 4. Attainable Matched-Coverage Comparison (separately from native decisions; NO refusal quota filling!)
    rc_data = compute_attainable_risk_coverage(sub_cc)
    print("\n=== ATTAINABLE MATCHED-COVERAGE COMPARISON (Single-Scan common_corr, NO Refusal Quota Filling) ===")
    for m in METHODS:
        print(f"  {m:17s} | Max Attainable True Retention c_max = {rc_data[m]['c_max_true_ret']:.3f} | Max Support Coverage (all cases) = {rc_data[m]['c_max_support_all']:.3f}")

    targets = [0.25, 0.375, 0.45, 0.50, 0.625]
    mc_rows = []
    for tgt in targets:
        row = {"target_true_ret": tgt}
        for m in METHODS[:3]:
            pt = interpolate_at_matched_true_ret(rc_data[m]["curve"], tgt)
            if pt is None:
                row[f"{m}_FS_unrel"] = "UNATTAINABLE"
                row[f"{m}_FS_wrong"] = "UNATTAINABLE"
            else:
                row[f"{m}_FS_unrel"] = f"{pt['false_supp_unrel']:.3f} (ret={pt['true_retention']:.3f})"
                row[f"{m}_FS_wrong"] = f"{pt['false_supp_wrong']:.3f}"
        mc_rows.append(row)
    print(pd.DataFrame(mc_rows).to_markdown(index=False))

    # 5. Stratified Factors (Pitch, Phase, RotSign, ShearSign, Fresh Family) on common_corr
    print("\n=== STRATIFIED CHECKS (common_corr): PITCH, PHASE, ROT/SHEAR SIGNS, FRESH FAMILY ===")
    for factor in ["pitch_um", "phase", "rot_sign", "shear_sign", "family"]:
        print(f"\nFactor: {factor}")
        frows = []
        for val in sorted(sub_cc[factor].unique()):
            sv = sub_cc[sub_cc[factor] == val]
            for m in ["M1_Exclusion", "M2_CondNull", "M3_IndepContrast"]:
                dm = sv[sv["method"] == m]
                frows.append({
                    factor: val,
                    "method": m,
                    "TrueRet": (dm[dm["case"] == "true"]["decision"] == "SUPPORT").mean(),
                    "WrongCon": (dm[dm["case"] == "wrong"]["decision"] == "CONTRADICT").mean(),
                    "FS_Wrong": (dm[dm["case"] == "wrong"]["decision"] == "SUPPORT").mean(),
                    "FS_Unrel": (dm[dm["case"] == "unrelated"]["decision"] == "SUPPORT").mean(),
                })
        print(pd.DataFrame(frows).to_markdown(index=False, floatfmt=".3f"))

    # 6. Per-Source Results Table (all 24 fresh sources, common_corr)
    ps_rows = []
    for sid in sorted(sub_cc["source_id"].unique()):
        ds = sub_cc[sub_cc["source_id"] == sid]
        r0 = ds.iloc[0]
        row = {
            "source_id": sid,
            "family": r0["family"].replace("fresh_", ""),
            "regime": r0["regime"],
            "pitch": r0["pitch_um"],
            "phase": r0["phase"],
            "rot_sh": f"{int(r0['rot_sign']):+d}/{int(r0['shear_sign']):+d}",
            "hash8": r0["geom_hash"][:8],
        }
        for m, tag in [("M1_Exclusion", "M1"), ("M2_CondNull", "M2"), ("M3_IndepContrast", "M3")]:
            dm = ds[ds["method"] == m]
            t_s = (dm[dm["case"] == "true"]["decision"] == "SUPPORT").sum()
            w_c = (dm[dm["case"] == "wrong"]["decision"] == "CONTRADICT").sum()
            w_s = (dm[dm["case"] == "wrong"]["decision"] == "SUPPORT").sum()
            u_s = (dm[dm["case"] == "unrelated"]["decision"] == "SUPPORT").sum()
            n_s = (dm[dm["case"] == "noise_only"]["decision"] == "SUPPORT").sum()
            fc = (dm[dm["case"] != "wrong"]["decision"] == "CONTRADICT").sum()
            row[f"{tag}_T/Wc/Ws/Us/Ns/Fc"] = f"{t_s}/{w_c}/{w_s}/{u_s}/{n_s}/{fc}"
        ps_rows.append(row)
    ps_df = pd.DataFrame(ps_rows)
    ps_df.to_csv(os.path.join(DATA_DIR, "fresh_per_source_summary.csv"), index=False)
    print("\n=== PER-SOURCE RESULTS (24 Fresh Sources, common_corr: out of 2 mix modes per case; T=TrueSup, Wc=WrongCon, Ws=WrongSup, Us=UnrelSup, Ns=NoiseSup, Fc=FalseCon) ===")
    print(ps_df.to_markdown(index=False))

    # 7. Exact false support & false contradiction case listing on fresh held-out (common_corr)
    print("\n=== ALL FALSE SUPPORT / FALSE CONTRADICTION EVENTS ON FRESH HELD-OUT (common_corr) ===")
    bad = sub_cc[((sub_cc["case"] != "true") & (sub_cc["decision"] == "SUPPORT")) | ((sub_cc["case"] != "wrong") & (sub_cc["decision"] == "CONTRADICT"))]
    print(f"Total error events across all 4 methods (768 single-scan runs): {len(bad)}")
    for _, r in bad.iterrows():
        print(f"  {r['method']:16s} {r['source_id']:18s} {r['mix_mode']:7s} {r['case']:10s} -> {r['decision']:10s} | near={r['near_score']} z={r['near_z']} err={r['best_err_um']} | {r['reason']}")

    # 8. Smallest Experiment Separating the Best Two Methods (M2_CondNull vs M3_IndepContrast)
    print("\n=== SMALLEST DECISIVE EXPERIMENT SEPARATING BEST TWO METHODS (M2_CondNull vs M3_IndepContrast) ===")
    # Check exact discordant source counts on ZeroUnique_ThickSlab (where M3 rescues true/wrong while M2 abstains!)
    z_slab = sub_cc[sub_cc["regime"] == "ZeroUnique_ThickSlab"]
    m2_slab_t = z_slab[(z_slab["method"] == "M2_CondNull") & (z_slab["case"] == "true")]
    m3_slab_t = z_slab[(z_slab["method"] == "M3_IndepContrast") & (z_slab["case"] == "true")]
    m2_slab_w = z_slab[(z_slab["method"] == "M2_CondNull") & (z_slab["case"] == "wrong")]
    m3_slab_w = z_slab[(z_slab["method"] == "M3_IndepContrast") & (z_slab["case"] == "wrong")]
    m3_slab_u = z_slab[(z_slab["method"] == "M3_IndepContrast") & (z_slab["case"] == "unrelated")]
    print(f"  On ZeroUnique_ThickSlab (4 fresh sources x 2 mix modes = 8 paired runs/case):")
    print(f"    M2 TrueSup={(m2_slab_t['decision']=='SUPPORT').sum()}/{len(m2_slab_t)}, WrongCon={(m2_slab_w['decision']=='CONTRADICT').sum()}/{len(m2_slab_w)}")
    print(f"    M3 TrueSup={(m3_slab_t['decision']=='SUPPORT').sum()}/{len(m3_slab_t)}, WrongCon={(m3_slab_w['decision']=='CONTRADICT').sum()}/{len(m3_slab_w)}, UnrelSup={(m3_slab_u['decision']=='SUPPORT').sum()}/{len(m3_slab_u)}")
    # Exact binomial/McNemar sample size for 2-sided alpha=0.05 with 100% discordant probability p_disc:
    # For p_disc = 1.0 (e.g., M3 supports while M2 abstains on every source): smallest N with 2*(0.5)^N <= 0.05 is N=6 (p=0.03125)!
    # For 80% power at alpha=0.05 (two-sided) when discordant rate is p_d:
    for p_d in (1.0, 0.875, 0.75):
        n_req = None
        for n in range(1, 50):
            # Two-sided exact sign test critical region at alpha=0.05
            # Power under Bin(n, p_d)
            pwr = 0.0
            for k in range(n + 1):
                if stats.binomtest(k, n, 0.5).pvalue <= 0.05:
                    pwr += stats.binom.pmf(k, n, p_d)
            if pwr >= 0.80:
                n_req = n
                break
        print(f"    Exact two-sided paired sign test (alpha=0.05, >=80% power) at discordant rate {p_d:.3f}: N_min = {n_req} independent sources")

    # Save JSON summary
    summary = {
        "meta": meta,
        "native_common_corr": tbl_cc.to_dict(orient="records"),
        "attainable_rc": {m: {"c_max_true_ret": rc_data[m]["c_max_true_ret"], "c_max_support_all": rc_data[m]["c_max_support_all"]} for m in METHODS},
    }
    with open(os.path.join(DATA_DIR, "fresh_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    make_figures(df, fp_df, rc_data, cex_json)
    print("\nSaved all curated CSVs, JSON summary, and 3 PNG/SVG figure pairs.")


if __name__ == "__main__":
    main()
