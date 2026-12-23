"""Generate coordinate-free 4-panel Phase 4 Wave-5 diagnostics figure.

Reads strictly public-safe JSONs under reports/phase4_wave5/ (ZERO coordinates).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    rep_dir = Path(__file__).resolve().parents[1] / "reports" / "phase4_wave5"
    gate = json.loads((rep_dir / "p4_wave5_gate_summary.json").read_text(encoding="utf-8"))
    w4_rescore = json.loads(
        (rep_dir / "wave4_rescored_public_metrics.json").read_text(encoding="utf-8")
    )
    w5_agg = json.loads(
        (rep_dir / "p4_wave5_public_aggregate.json").read_text(encoding="utf-8")
    )

    plt.rcParams.update(
        {
            "figure.facecolor": "#0e1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "grid.color": "#262c36",
            "grid.linestyle": "--",
            "grid.alpha": 0.65,
            "font.size": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0), dpi=180)
    fig.suptitle(
        "Phase 4 Wave-5: Pore-Filtered H5B-2, Partial-Gated H5C-3 & Elliptical 2D r(z,θ) Unwrapping (G4 Blackwell, ~25.2 CU)",
        fontsize=13.5,
        fontweight="bold",
        color="#f0f6fc",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Stage-0 32-Cube Gate (H5C-3 Partial Modes + T5-B Lift)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    modes = ["none", "h5c3_post_norm", "h5c3_post_norm_partial75", "h5c3_post_norm_partial60"]
    mode_labels = ["Baseline\n(none)", "H5C-3\nAll Sheets", "H5C-3\nPartial <75%", "H5C-3\nPartial <60%"]
    x = np.arange(len(modes))
    w = 0.25

    auc_1447 = [gate["promotion"]["per_mode_deltas"][m]["auc_1447"] for m in modes]
    auc_0841 = [gate["promotion"]["per_mode_deltas"][m]["auc_0841"] for m in modes]
    auc_mean = [gate["promotion"]["per_mode_deltas"][m]["mean_auc"] for m in modes]

    b1 = ax.bar(x - w, auc_1447, w, label="PHerc1447 3D AUC", color="#58a6ff", edgecolor="#0e1117")
    b2 = ax.bar(x, auc_0841, w, label="PHerc0841 3D AUC", color="#3fb950", edgecolor="#0e1117")
    b3 = ax.bar(x + w, auc_mean, w, label="2-Scroll Mean AUC", color="#d29922", edgecolor="#0e1117")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.0025,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#e6edf3",
            )

    ax.set_ylim(0.75, 0.875)
    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel("3D BandMax-4 ROC-AUC (Fused SO2 + Soft50 Air88)")
    ax.set_title(
        "A. Stage-0 32-Cube Gate: Partial H5C-3 Saturation & Pore-Filtered T5-B Lift",
        fontsize=10.5,
        fontweight="bold",
        color="#79c0ff",
        pad=8,
    )
    ax.grid(axis="y")
    ax.legend(loc="lower left", frameon=True, facecolor="#0e1117", edgecolor="#30363d", fontsize=8)

    t5b_1447 = gate["t5b_real_scroll_validation"]["per_scroll"]["PHerc1447"]
    t5b_0841 = gate["t5b_real_scroll_validation"]["per_scroll"]["PHerc0841"]
    ax.text(
        0.985,
        0.96,
        (
            "Key Stage-0 Findings:\n"
            "• All 256³ cube sheets had valid_frac < 0.60\n"
            "  → partial75/60 identical to H5C-3 (+0.83pp 1447,\n"
            "  -0.25pp 0841); -0.15pp veto kept 'none'\n"
            f"• Pore-filtered T5-B PHerc1447: AUROC {t5b_1447['auroc']:.4f}\n"
            f"  (+3.05pp vs W4 0.6302, {t5b_1447['mean_ratio']:.2f}× mean ratio)\n"
            f"• T5-B PHerc0841: AUROC {t5b_0841['auroc']:.4f} (med 6.3×)"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0e1117", edgecolor="#58a6ff", alpha=0.92),
    )

    # ------------------------------------------------------------------
    # Panel B: 0-CU Local Wave-4 Pore-Filtered H5B-2 Recovery (All 8 Scrolls)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    all_8 = sorted(
        w4_rescore["scrolls"].values(),
        key=lambda s: s["after_top1_h5b2"],
        reverse=True,
    )
    s8_names = [s["scroll"] for s in all_8]
    y8 = np.arange(len(s8_names))
    top1_8 = [s["after_top1_h5b2"] for s in all_8]
    top3_8 = [s["after_top3_mean_h5b2"] for s in all_8]
    pen_8 = [s["after_tear_rim_penalty"] for s in all_8]
    tier1_set = set(w5_agg["scrolls"].keys())
    bar_colors = ["#ff7b72" if n in tier1_set else "#6e7681" for n in s8_names]

    ax.barh(y8 - 0.18, top1_8, 0.34, color=bar_colors, label="Recovered Top-1 H5B-2 (Tier-1 Red / Tier-2 Gray)")
    ax.barh(y8 + 0.18, top3_8, 0.34, color="#a5d6ff", alpha=0.85, label="Recovered Top-3 Mean H5B-2")

    for i, (v1, p_after) in enumerate(zip(top1_8, pen_8)):
        tag = "★ W5" if s8_names[i] in tier1_set else ""
        ax.text(
            v1 + 0.0025,
            i - 0.18,
            f"{v1:.4f} (rim={p_after:.3f}) {tag}",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#f0f6fc",
        )

    ax.set_yticks(y8)
    ax.set_yticklabels(s8_names)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.215)
    ax.set_xlabel("Pore-Filtered H5B-2 Score on Archived Wave-4 Circular Strips (Before Fix: All 0.0000)")
    ax.set_title(
        "B. 0-CU Wave-4 Re-Score: Macro-Void Filter Recovers All 8 Scrolls (rim: 1.000 → ≤0.072)",
        fontsize=10.5,
        fontweight="bold",
        color="#ffa657",
        pad=8,
    )
    ax.grid(axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="#0e1117", edgecolor="#30363d", fontsize=8)

    # ------------------------------------------------------------------
    # Panel C: Top-5 Scrolls — Wave-4 Circular vs Wave-5 Elliptical + 2D r(z,θ)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    w5_order = sorted(
        w5_agg["scrolls"].keys(),
        key=lambda k: w5_agg["scrolls"][k]["top1_ribbon_h5b2_score"],
        reverse=True,
    )
    xc = np.arange(len(w5_order))
    wc = 0.26

    w4_top1 = [w4_rescore["scrolls"][k]["after_top1_h5b2"] for k in w5_order]
    w5_top1 = [w5_agg["scrolls"][k]["top1_ribbon_h5b2_score"] for k in w5_order]
    w5_top3 = [w5_agg["scrolls"][k]["top3_mean_ribbon_h5b2_score"] for k in w5_order]
    w5_p995 = [w5_agg["scrolls"][k]["top1_ink_p995"] for k in w5_order]

    bc1 = ax.bar(xc - wc, w4_top1, wc, label="Wave-4 Circular Top-1 (Pore-Filtered)", color="#8b949e")
    bc2 = ax.bar(xc, w5_top1, wc, label="Wave-5 Elliptical 2D r(z,θ) Top-1", color="#3fb950")
    bc3 = ax.bar(xc + wc, w5_top3, wc, label="Wave-5 Elliptical 2D r(z,θ) Top-3 Mean", color="#58a6ff")

    for i, (v4, v5, p995) in enumerate(zip(w4_top1, w5_top1, w5_p995)):
        mult = v5 / max(v4, 1e-6)
        ax.text(
            xc[i],
            v5 + 0.008,
            f"{v5:.3f}\n({mult:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#7ee787",
        )
        ax.text(
            xc[i] - wc,
            v4 + 0.006,
            f"{v4:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#c9d1d9",
        )
        ax.text(
            xc[i],
            0.012,
            f"p995={p995:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#0e1117",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#f0f6fc", alpha=0.82, edgecolor="none"),
        )

    ax.set_ylim(0.0, 0.43)
    ax.set_xticks(xc)
    ax.set_xticklabels(w5_order, fontweight="bold")
    ax.set_ylabel("Pore-Filtered H5B-2 Ribbon Hotspot Score")
    ax.set_title(
        "C. Wave-4 Circular vs. Wave-5 Elliptical 2D r(z,θ): 5/5 Scrolls Improved (1.10×–10.32×)",
        fontsize=10.5,
        fontweight="bold",
        color="#7ee787",
        pad=8,
    )
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=True, facecolor="#0e1117", edgecolor="#30363d", fontsize=8)

    # ------------------------------------------------------------------
    # Panel D: Geometric Distortion Absorbed, Clamping %, Axial Tilt & Throughput
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    xd = np.arange(len(w5_order))
    swings = [w5_agg["scrolls"][k]["r_swing_vx"] for k in w5_order]
    eccs = [w5_agg["scrolls"][k]["eccentricity_ratio"] for k in w5_order]
    clamps = [w5_agg["scrolls"][k]["corridor_clamp_frac"] * 100.0 for k in w5_order]
    tilts = [w5_agg["scrolls"][k]["mean_axial_tilt_span_vx"] for k in w5_order]
    spc = [w5_agg["scrolls"][k]["mean_sec_per_cube"] for k in w5_order]

    bars_sw = ax.bar(
        xd - 0.16,
        swings,
        0.38,
        color="#bc8cff",
        alpha=0.9,
        label="Elliptical Radial Swing Absorbed (vx)",
    )
    ax.set_ylabel("Elliptical Radial Swing Absorbed (voxels @ scale 0)", color="#d2a8ff")
    ax.set_ylim(0, 1720)
    ax.set_xticks(xd)
    ax.set_xticklabels([f"{k}\n(ecc {e:.2f})" for k, e in zip(w5_order, eccs)], fontsize=8.7)
    ax.grid(axis="y")

    for i, (sw, tilt, sec) in enumerate(zip(swings, tilts, spc)):
        ax.text(
            xd[i] - 0.16,
            sw + 28,
            f"{sw:.0f} vx\n(zTilt {tilt:.0f}vx)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#e6edf3",
        )
        ax.text(
            xd[i] - 0.16,
            55,
            f"{sec:.1f}s/c",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#0e1117",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#e6edf3", alpha=0.85, edgecolor="none"),
        )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#ff7b72")
    ax2.plot(
        xd + 0.18,
        clamps,
        color="#ff7b72",
        marker="o",
        linewidth=2.2,
        markersize=7,
        label="Corridor Clamp Fraction (%)",
    )
    for i, cl in enumerate(clamps):
        ax2.text(
            xd[i] + 0.22,
            cl + 1.5,
            f"{cl:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#ffa198",
        )
    ax2.set_ylabel("H5A-3 Corridor Clamp Fraction (%)", color="#ffa198")
    ax2.set_ylim(0, 39)
    ax2.tick_params(axis="y", colors="#ffa198")

    ax.set_title(
        "D. Elliptical Swing Absorbed (426–1405 vx), 2D Axial Tilt, Clamp % & G4 Speed",
        fontsize=10.5,
        fontweight="bold",
        color="#d2a8ff",
        pad=8,
    )

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        frameon=True,
        facecolor="#0e1117",
        edgecolor="#30363d",
        fontsize=7.8,
    )

    fig.text(
        0.5,
        0.008,
        "Public-Safe Aggregate Diagnostics Only — ZERO Unread Scroll Coordinates | All 450 Ribbon Crops <= 2.40 mm & Strictly Below Upper-Z Reserve | 100% Non-Crossing H5A-3 (min_sep=3.80 vx, P3D_mut=0 B)",
        ha="center",
        fontsize=8.3,
        color="#8b949e",
    )

    plt.tight_layout(rect=[0.0, 0.025, 1.0, 0.96])
    out_path = rep_dir / "p4_wave5_summary_diagnostics.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"SAVED: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
