"""
Generate 4 publication-grade PNG+SVG figure pairs for Round 10.12 from saved Wave 1 & Wave 2 CSVs.
All plots use explicit units, clean single-line titles (<=60 chars), external legends, and rasterized
dense layers where applicable.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = Path("/home/sandbox/workspace/round10_12_oblique_identifiability")
DATA_DIR = ROOT / "data"
ASSET_DIR = ROOT / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})

COLORS = {
    "Baseline-LagDrop": "#D62728",
    "Baseline-LinIntercept": "#FF7F0E",
    "M1-SubspaceProj": "#9467BD",
    "M2-Matrix5x5GLS": "#8C564B",
    "M3-SpectralPhaseIdent": "#1F77B4",
    "M4-StackGLRT": "#2CA02C",
}


def save_pair(fig, stem: str):
    fig.savefig(ASSET_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(ASSET_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png & {stem}.svg")


def make_fig1():
    df = pd.read_csv(DATA_DIR / "problem_b_mc_validation.csv")
    df_sum = pd.read_csv(DATA_DIR / "problem_b_4cell_swing_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: 4-cell gof_even_joint across (lattice_phase x direction)
    ax = axes[0]
    cell_labels = ["on_centres\nA_to_B", "on_centres\nB_to_A", "half_way\nA_to_B", "half_way\nB_to_A"]
    cell_keys = [("on_centres", "A_to_B"), ("on_centres", "B_to_A"), ("half_way", "A_to_B"), ("half_way", "B_to_A")]
    x = np.arange(4)

    series = [
        ("planar", "white", "Planar white", "#1F77B4", "o"),
        ("planar", "exp_iso", "Planar exp (0.6 vx)", "#2CA02C", "s"),
        ("curved", "white", "Curved white", "#9467BD", "^"),
        ("curved", "exp_iso", "Curved exp (0.6 vx)", "#D62728", "D"),
    ]
    for geom, nl, lbl, col, mk in series:
        sub = df[(df["geometry"] == geom) & (df["noise_label"] == nl)]
        y_ex = [float(sub[(sub["lattice_phase"] == lp) & (sub["direction"] == dr)]["gof_E_exact_mean"].iloc[0]) for lp, dr in cell_keys]
        y_bg = [float(sub[(sub["lattice_phase"] == lp) & (sub["direction"] == dr)]["gof_E_buggy_mean"].iloc[0]) for lp, dr in cell_keys]
        ax.plot(x, y_bg, marker=mk, linestyle="--", color=col, alpha=0.85, linewidth=1.6, label=f"Factorized ({lbl})")
        ax.plot(x, y_ex, marker=mk, linestyle="-", color=col, linewidth=2.1, label=f"Exact ({lbl})")

    ax.axhline(5.0, color="#333333", linestyle=":", linewidth=1.2, label="Theoretical null (n_st = 5.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(cell_labels)
    ax.set_ylabel("Mean gof_even_joint (dimensionless, n=5,000)")
    ax.set_title("A. 4-Cell GOF Invariance on 1.08x Unequal Grids")
    ax.set_ylim(4.2, 12.6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=7.8)

    # Panel B: Max relative Frobenius error (%) vs 5,000-draw MC
    ax = axes[1]
    regimes = [f"{r['geometry']}\n{r['noise_label']}" for _, r in df_sum.iterrows()]
    xr = np.arange(len(regimes))
    w = 0.20
    ax.bar(xr - 1.5 * w, df_sum["max_frob_buggy_E_pct"], width=w, color="#E15759", alpha=0.85, label="Factorized Sigma_E")
    ax.bar(xr - 0.5 * w, df_sum["max_frob_buggy_O_pct"], width=w, color="#F28E2B", alpha=0.85, label="Factorized Sigma_O")
    ax.bar(xr + 0.5 * w, df_sum["max_frob_exact_E_pct"], width=w, color="#1F77B4", label="Exact Sigma_E")
    ax.bar(xr + 1.5 * w, df_sum["max_frob_exact_O_pct"], width=w, color="#2CA02C", label="Exact Sigma_O")
    ax.axhline(2.0, color="#111111", linestyle="--", linewidth=1.3, label="Target error bound (2.0%)")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 100.0)
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontsize=7.6)
    ax.set_ylabel("Max Relative Frobenius Error vs MC (%)")
    ax.set_title("B. Worst-Cell Covariance Error Across 8 Regimes")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.0)

    fig.suptitle("Problem B: Exact Smoothed-Stencil Covariance vs 5,000 MC", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_pair(fig, "fig1_problem_b_invariance")


def make_fig2():
    df_h0 = pd.read_csv(DATA_DIR / "problem_a_h0_hazard.csv")
    df_h1 = pd.read_csv(DATA_DIR / "problem_a_h1_yield.csv")

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.15], hspace=0.48, wspace=0.28)

    # Top row: 4x4 H0 correlated (9.362 um/vx, along) heatmaps for 4 methods
    sub_h0 = df_h0[df_h0["group"] == "H0_grid_corr"]
    shares = [0.35, 0.50, 0.65, 0.80]
    slopes = [0.5, 1.0, 2.0, 3.0]
    hm_methods = [
        ("Baseline-LagDrop", "Baseline-LagDrop"),
        ("Baseline-LinIntercept", "Baseline-LinIntercept"),
        ("M3-SpectralPhaseIdent", "M3-SpectralPhaseIdent"),
        ("M4-StackGLRT", "M4-StackGLRT"),
    ]
    im_ref = None
    for idx, (col, title) in enumerate(hm_methods):
        ax = fig.add_subplot(gs[0, idx])
        mat = np.zeros((4, 4))
        for i, sh in enumerate(shares):
            for j, sl in enumerate(slopes):
                val = sub_h0[(sub_h0["share"] == sh) & (sub_h0["slope_um_per_vx"] == sl)][f"{col}_rate"].iloc[0]
                mat[i, j] = 100.0 * float(val)
        im_ref = ax.imshow(mat, vmin=0.0, vmax=100.0, cmap="YlOrRd", aspect="auto")
        for i in range(4):
            for j in range(4):
                txt_col = "white" if mat[i, j] > 55 else "#111111"
                ax.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", fontsize=8.0,
                        color=txt_col, fontweight="bold" if mat[i, j] == 0.0 else "normal")
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{s:.1f}" for s in slopes])
        ax.set_yticks(range(4))
        ax.set_yticklabels([f"{s:.2f}" for s in shares] if idx == 0 else [])
        ax.set_xlabel("Oblique slope g (um/vx)")
        if idx == 0:
            ax.set_ylabel("Oblique variance share")
        ax.set_title(title, fontsize=9.5, fontweight="bold")

    cbar_ax = fig.add_axes([0.92, 0.56, 0.015, 0.30])
    cb = fig.colorbar(im_ref, cax=cbar_ax)
    cb.set_label("H0 False-SUPPORT (%)", fontsize=8.5)

    # Bottom row spanning all 4 cols: H1 yield across key regimes
    ax_b = fig.add_subplot(gs[1, :])
    regimes = [
        ("Pure White\n(9.362 um)", df_h1[df_h1["group"] == "H1_pure_white"]),
        ("Pure Corr\n(9.362 um)", df_h1[df_h1["group"] == "H1_pure_corr"]),
        ("Pure Corr\n(8.640 um)", df_h1[df_h1["group"] == "H1_pure_pitch864"]),
        ("Pure Curved\n(9.362 um)", df_h1[df_h1["group"] == "H1_pure_curved"]),
        ("Static Common\n(s=0.35)", df_h1[df_h1["group"] == "H1_static_common"]),
        ("Shift+Oblique\n(s=0.35, g=1)", df_h1[(df_h1["group"] == "H1_shift_on_oblique") & (df_h1["share"] == 0.35)]),
        ("Shift+Oblique\n(s>=0.50)", df_h1[(df_h1["group"] == "H1_shift_on_oblique") & (df_h1["share"] >= 0.50)]),
        ("Tilted Real\n(g=0.5 um/vx)", df_h1[(df_h1["group"] == "H1_tilted") & (df_h1["slope_um_per_vx"] == 0.5)]),
        ("Tilted Real\n(g>=1.0 um/vx)", df_h1[(df_h1["group"] == "H1_tilted") & (df_h1["slope_um_per_vx"] >= 1.0)]),
    ]
    m_list = ["M4-StackGLRT", "M3-SpectralPhaseIdent", "M1-SubspaceProj", "M2-Matrix5x5GLS"]
    x = np.arange(len(regimes))
    w = 0.19
    for mi, m in enumerate(m_list):
        vals = [100.0 * g[f"{m}_k"].sum() / g["n_draws"].sum() for _, g in regimes]
        bars = ax_b.bar(x + (mi - 1.5) * w, vals, width=w, color=COLORS[m], label=m)
        if m == "M4-StackGLRT":
            for bx, bv in zip(bars, vals):
                if bv >= 2.0:
                    ax_b.text(bx.get_x() + bx.get_width() / 2.0, bv + 1.8, f"{bv:.0f}%",
                              ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=COLORS[m])

    ax_b.axhline(25.0, color="#222222", linestyle="--", linewidth=1.2, label="Core yield target (25%)")
    ax_b.axhline(15.0, color="#666666", linestyle=":", linewidth=1.2, label="Correlated 9.362 um target (15%)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([r[0] for r in regimes], fontsize=8.0)
    ax_b.set_ylabel("H1 Certified SUPPORT Yield (%)")
    ax_b.set_ylim(0, 114)
    ax_b.set_title("B. Matched H1 Yield & Tilt Cost Across Correspondence Regimes (n=200/cell)", fontsize=10.0)
    ax_b.grid(axis="y", alpha=0.25)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8.2)

    fig.suptitle("Problem A: H0 Oblique Hazard (<=3.75 vx) and H1 Yield", fontsize=11.5, fontweight="bold", y=0.98)
    save_pair(fig, "fig2_problem_a_hazard_yield")


def make_fig3():
    df_roc = pd.read_csv(DATA_DIR / "problem_a_roc_curves.csv")
    df_ab = pd.read_csv(DATA_DIR / "problem_ab_coupling.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

    # Panel A: Risk-vs-Coverage ROC curves (log-x H0 FPR vs H1 core yield)
    ax = axes[0]
    ax.axvspan(0.015, 0.50, color="#E8F5E9", alpha=0.75, label="Safe zone (<0.5% H0 risk)")
    ax.axvline(0.50, color="#2E7D32", linestyle="--", linewidth=1.2)
    ax.axhline(25.0, color="#555555", linestyle=":", linewidth=1.1)

    for m in ["M4-StackGLRT", "M3-SpectralPhaseIdent", "M1-SubspaceProj", "M2-Matrix5x5GLS",
              "Baseline-LinIntercept", "Baseline-LagDrop"]:
        sub = df_roc[df_roc["method"] == m].sort_values("h0_false_support_rate")
        # Floor 0 FPR at 0.02% for log-x plotting (explicitly annotated as <=0.02%)
        fpr = np.maximum(100.0 * sub["h0_false_support_rate"].values, 0.02)
        tpr = 100.0 * sub["h1_core_yield"].values
        lw = 2.4 if m in ("M4-StackGLRT", "M3-SpectralPhaseIdent") else 1.5
        ls = "--" if m.startswith("Baseline") else "-"
        ax.plot(fpr, tpr, color=COLORS[m], linewidth=lw, linestyle=ls, label=m)
        # Mark operating point (threshold == 0.0)
        op = sub[np.abs(sub["threshold"]) < 1e-9]
        if len(op) > 0:
            ox = max(100.0 * float(op["h0_false_support_rate"].iloc[0]), 0.02)
            oy = 100.0 * float(op["h1_core_yield"].iloc[0])
            ax.scatter([ox], [oy], color=COLORS[m], edgecolor="black", s=55, zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(0.015, 105.0)
    ax.set_ylim(-2, 105)
    ax.set_xticks([0.02, 0.1, 0.5, 2.0, 10.0, 50.0, 100.0])
    ax.set_xticklabels(["0%", "0.1%", "0.5%", "2%", "10%", "50%", "100%"])
    ax.set_xlabel("H0 Oblique False-SUPPORT Rate (%, log scale)")
    ax.set_ylabel("H1 Core Yield: Pure + Static Common (%)")
    ax.set_title("A. Risk-vs-Coverage Frontier (Correlated 9.362 um/vx)")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=7.8)

    # Panel B: Problem A x B Coupling across 4 unpooled H0 cells
    ax = axes[1]
    h0_ab = df_ab[df_ab["scenario"] == "H0_oblique"].reset_index(drop=True)
    x = np.arange(len(h0_ab))
    lbls = [f"{r['lattice_phase']}\n{r['direction']}" for _, r in h0_ab.iterrows()]
    w = 0.24
    ax.bar(x - w, 100.0 * h0_ab["gof_only_buggy_rate"], width=w, color="#D62728", alpha=0.88,
           label="GOF-only + Factorized Cov")
    ax.bar(x, 100.0 * h0_ab["gof_plus_lagdrop_buggy_rate"], width=w, color="#FF7F0E", alpha=0.88,
           label="GOF + LagDrop + Factorized Cov")
    ax.bar(x + w, 100.0 * h0_ab["M4_exact_cov_rate"], width=w, color="#2CA02C",
           label="M4 + Exact Cov (0.0% all cells)")

    # Overlay gofE inflation ratio on twin axis
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, h0_ab["gofE_buggy_mean"], color="#111111", marker="o", linewidth=1.8, linestyle="--",
             label="Mean gof_even (Factorized)")
    ax2.plot(x, h0_ab["gofE_exact_mean"], color="#1F77B4", marker="s", linewidth=2.0, linestyle="-",
             label="Mean gof_even (Exact)")
    ax2.set_ylabel("Mean gof_even_joint (dimensionless)", color="#1F77B4")
    ax2.set_ylim(0, 18.5)

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_ylabel("H0 Oblique False-SUPPORT Rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("B. Problem A x B Coupling on H0 (share=0.50, g=1.0)")
    ax.grid(axis="y", alpha=0.25)

    # Combined legend below Panel B
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=7.6)

    fig.suptitle("Risk-vs-Coverage Curves and Problem A x B Covariance Coupling", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_pair(fig, "fig3_risk_coverage_and_ab_coupling")


def make_fig4():
    df_neg = pd.read_csv(DATA_DIR / "negative_ratio_diagnostics.csv")
    df_kl = pd.read_csv(DATA_DIR / "analytical_kl_boundary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))

    # Panel A: Negative lag-drop ratio extremes & 4-mechanism prevalence
    ax = axes[0]
    top_neg = df_neg[df_neg["n_below_m025"] >= 5].sort_values("ratio_min").head(7).reset_index(drop=True)
    y = np.arange(len(top_neg))
    labels = [
        f"{r['scenario'].replace('H0_','H0 ').replace('H1_','H1 ')}\n(s={r['share']:.2f}, g={r['slope_um_per_vx']:.1f}, {r['orientation'][:2]})"
        for _, r in top_neg.iterrows()
    ]
    h = 0.19
    ax.barh(y - 1.5 * h, 100.0 * top_neg["mech_vif_amp_frac"], height=h, color="#1F77B4", label="VIF / weak outer r (<0.30)")
    ax.barh(y - 0.5 * h, 100.0 * top_neg["mech_demix_flip_frac"], height=h, color="#FF7F0E", label="Demixing sign flip")
    ax.barh(y + 0.5 * h, 100.0 * top_neg["mech_peak_jump_frac"], height=h, color="#D62728", label="Outer peak jump")
    ax.barh(y + 1.5 * h, 100.0 * top_neg["mech_inner_sharp_frac"], height=h, color="#2CA02C", label="Inner peak sharpening")

    for yi, r in top_neg.iterrows():
        ax.text(102.0, yi, f"min={r['ratio_min']:.2f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#222222")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 128)
    ax.set_xlabel("Mechanism Prevalence Among ratio < -0.25 Draws (%)")
    ax.set_title("A. 4-Mechanism Anatomy of Negative Lag-Drop Ratios")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=7.8)

    # Panel B: Analytical KL non-identifiability boundary vs share & slope (correlated 9.362 um/vx)
    ax = axes[1]
    sub_kl = df_kl[(df_kl["noise_kind"] == "gaussian") & (df_kl["slope_um_per_vx"] == 1.0)]
    mode_styles = [
        ("H1_pure", "H1_pure vs H0_oblique (g=1.0)", "#2CA02C", "o", "-"),
        ("H1_tilted", "H1_tilted vs H0_oblique (g=1.0)", "#FF7F0E", "s", "--"),
        ("H1_shift_on_oblique", "H1_shift_on_oblique vs H0 (g=1.0)", "#D62728", "D", "-"),
    ]
    for mode, lbl, col, mk, ls in mode_styles:
        m_df = sub_kl[sub_kl["h1_mode"] == mode].sort_values("share")
        ax.plot(m_df["share"], m_df["d_kl"], marker=mk, linestyle=ls, color=col, linewidth=2.0, label=lbl)

    # Also plot H1_pure at tiny slope g=0.25 to show slope sensitivity
    m_lowg = df_kl[(df_kl["noise_kind"] == "gaussian") & (df_kl["h1_mode"] == "H1_pure") & (df_kl["slope_um_per_vx"] == 0.25)].sort_values("share")
    ax.plot(m_lowg["share"], m_lowg["d_kl"], marker="^", linestyle=":", color="#1F77B4", linewidth=1.8,
            label="H1_pure vs H0_oblique (g=0.25)")

    # Reference identifiability zone (D_KL = 10 nats -> Le Cam bound < 0.005)
    ax.axhline(10.0, color="#333333", linestyle="--", linewidth=1.1, label="Non-identifiability wall (D_KL = 10 nats)")
    ax.axhspan(0.1, 10.0, color="#FFEBEE", alpha=0.55)
    ax.set_yscale("log")
    ax.set_ylim(1.0, 4000.0)
    ax.set_xlim(0.18, 0.98)
    ax.set_xlabel("Oblique Shared Structure Variance Share (fraction)")
    ax.set_ylabel("Exact 10-Channel D_KL(H1 || H0) (nats, log scale)")
    ax.set_title("B. Bounded-Envelope Information Ceiling (<=3.75 vx)")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=7.8)

    fig.suptitle("Negative Lag-Drop Anatomy and Information-Theoretic Ceiling", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_pair(fig, "fig4_negative_ratios_and_kl_boundary")


def print_detailed_report_tables():
    df_h0 = pd.read_csv(DATA_DIR / "problem_a_h0_hazard.csv")
    df_h1 = pd.read_csv(DATA_DIR / "problem_a_h1_yield.csv")

    print("\n=== Full H0 4x4 Correlated (9.362 um/vx, along) Per-Cell Hazard (%) ===")
    sub = df_h0[df_h0["group"] == "H0_grid_corr"][
        ["share", "slope_um_per_vx", "Baseline-LagDrop_rate", "Baseline-LagDrop-TwoSided_rate",
         "Baseline-LinIntercept_rate", "M1-SubspaceProj_rate", "M2-Matrix5x5GLS_rate",
         "M3-SpectralPhaseIdent_rate", "M4-StackGLRT_rate"]
    ].copy()
    for c in sub.columns[2:]:
        sub[c] = 100.0 * sub[c]
    print(sub.to_markdown(index=False, floatfmt=".1f"))

    print("\n=== Non-Zero H0 Cells Across ALL 40 H0 Cells for M1..M4 ===")
    nz = df_h0[(df_h0["M1-SubspaceProj_k"] > 0) | (df_h0["M2-Matrix5x5GLS_k"] > 0) |
               (df_h0["M3-SpectralPhaseIdent_k"] > 0) | (df_h0["M4-StackGLRT_k"] > 0)][
        ["cell_idx", "group", "noise_kind", "orientation", "share", "slope_um_per_vx",
         "M1-SubspaceProj_k", "M2-Matrix5x5GLS_k", "M3-SpectralPhaseIdent_k", "M4-StackGLRT_k"]
    ]
    print(nz.to_markdown(index=False))

    print("\n=== Full H1 24-Cell Per-Cell Yield (%) ===")
    h1p = df_h1[
        ["cell_idx", "group", "pitch_um", "curved", "noise_kind", "orientation",
         "true_shift_um", "share", "slope_um_per_vx",
         "Baseline-LagDrop_rate", "M1-SubspaceProj_rate", "M2-Matrix5x5GLS_rate",
         "M3-SpectralPhaseIdent_rate", "M4-StackGLRT_rate"]
    ].copy()
    for c in h1p.columns[9:]:
        h1p[c] = 100.0 * h1p[c]
    print(h1p.to_markdown(index=False, floatfmt=".1f"))


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print_detailed_report_tables()
