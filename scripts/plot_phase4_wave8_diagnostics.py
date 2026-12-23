"""Generate 6-panel coordinate-free Phase 4 Wave-8 summary diagnostics figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    rep_dir = repo_root / "reports" / "phase4_wave8"
    neural_doc = json.loads((rep_dir / "p4_wave8_neural_tournament_summary.json").read_text(encoding="utf-8"))
    funnel_doc = json.loads((rep_dir / "p4_wave8_discovery_funnel_public.json").read_text(encoding="utf-8"))

    scrolls = ["PHerc0268", "PHerc0800", "PHerc1203", "PHerc0191"]
    s_data = funnel_doc["scrolls"]

    plt.rcParams.update(
        {
            "figure.facecolor": "#0f1117",
            "axes.facecolor": "#161a23",
            "axes.edgecolor": "#394150",
            "axes.labelcolor": "#e5e7eb",
            "text.color": "#e5e7eb",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#262c3a",
            "font.size": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(18.2, 10.6), dpi=180)
    fig.suptitle(
        "Phase 4 Wave 8 Summary Diagnostics — 32-Cube Tournament & 4-Scroll Unscouted Discovery Funnel (Coordinate-Free)",
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
        y=0.97,
    )

    x_s = np.arange(len(scrolls))

    # Panel 1: Stage-00 [PROBE-WATCHDOG] Fire Rate & Median Habitat Physics
    ax = axes[0, 0]
    fire_pct = [100.0 * s_data[s]["probe_watchdog"]["total"]["fire_rate"] for s in scrolls]
    top_comb = [100.0 * s_data[s]["probe_watchdog"]["total"]["top_combined"] for s in scrolls]
    med_weave = [100.0 * s_data[s]["probe_watchdog"]["total"]["med_weave"] for s in scrolls]
    w = 0.27
    b1 = ax.bar(x_s - w, fire_pct, width=w, color="#22c55e", label="Probe Fire Rate (%)")
    b2 = ax.bar(x_s, top_comb, width=w, color="#38bdf8", label="Top Combined (x100)")
    b3 = ax.bar(x_s + w, med_weave, width=w, color="#f59e0b", label="Median Weave (x100)")
    for bars, fmt in ((b1, "{:.0f}%"), (b2, "{:.1f}"), (b3, "{:.1f}")):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, fmt.format(h), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x_s)
    ax.set_xticklabels(scrolls, rotation=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage / Scaled Score")
    ax.set_title("1. Stage-00 [PROBE-WATCHDOG] (100/120 Fired)", fontweight="bold")
    ax.grid(axis="y", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.8, facecolor="#161a23", edgecolor="#394150")

    # Panel 2: 5-Variant 32-Cube 3D-AUC & Unseen PHerc0841 AP
    ax = axes[0, 1]
    sc_map = neural_doc["stage0_32cube_scorecard"]
    variants = [
        ("fusion_v2_b20_3reader", "FusionV2\nb20 (T3-3)"),
        ("h7c3_t33_3reader", "H7C-3\n(T3-3)"),
        ("h8c3_t33_calibrator1d_v2", "H8C-3\nCal1Dv2"),
        ("h8b3_hybrid_3d", "H8B-3\nHybrid"),
        ("h8b3_so3_direct_3d", "H8B-3\nSO(3) 3D"),
    ]
    xv = np.arange(len(variants))
    auc_1447 = [sc_map[k]["PHerc1447"]["auc_3d_bandmax4"] for k, _ in variants]
    auc_0841 = [sc_map[k]["PHerc0841"]["auc_3d_bandmax4"] for k, _ in variants]
    ap_0841 = [sc_map[k]["PHerc0841"]["ap_3d_bandmax4"] for k, _ in variants]
    wv = 0.26
    r1 = ax.bar(xv - wv, auc_1447, width=wv, color="#60a5fa", label="PHerc1447 3D-AUC")
    r2 = ax.bar(xv, auc_0841, width=wv, color="#22c55e", label="Unseen PHerc0841 3D-AUC")
    r3 = ax.bar(xv + wv, ap_0841, width=wv, color="#a855f7", label="Unseen PHerc0841 AP")
    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.2f}", ha="center", va="bottom", fontsize=6.7)
    ax.axhline(0.5, color="#ef4444", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.set_xticks(xv)
    ax.set_xticklabels([lbl for _, lbl in variants], fontsize=8)
    ax.set_ylim(0, 1.01)
    ax.set_ylabel("Score")
    ax.set_title("2. 5-Variant 32-Cube Tournament (Zero Leakage)", fontweight="bold")
    ax.grid(axis="y", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.6, facecolor="#161a23", edgecolor="#394150")

    # Panel 3: Sheet H5B-2 AUROC vs Neg-Sheet p99 Background Noise
    ax = axes[0, 2]
    sh_map = neural_doc["sheet_h5b2_validation"]
    sh_keys = [
        ("fusion_v2_b20_3reader", "FusionV2-b20"),
        ("h7c3_t33_3reader", "H7C-3 (T3-3)"),
        ("h8c3_t33_calibrator1d_v2", "H8C-3 Cal1Dv2"),
    ]
    xs3 = np.arange(len(sh_keys))
    auroc_1447 = [sh_map[k]["per_scroll"]["PHerc1447"]["auroc"] for k, _ in sh_keys]
    auroc_0841 = [sh_map[k]["per_scroll"]["PHerc0841"]["auroc"] for k, _ in sh_keys]
    negp99_0841 = [sh_map[k]["per_scroll"]["PHerc0841"]["neg_sheet_p99_mean"] for k, _ in sh_keys]
    w3 = 0.25
    q1 = ax.bar(xs3 - w3, auroc_1447, width=w3, color="#38bdf8", label="PHerc1447 Sheet AUROC")
    q2 = ax.bar(xs3, auroc_0841, width=w3, color="#10b981", label="PHerc0841 Sheet AUROC")
    q3 = ax.bar(xs3 + w3, negp99_0841, width=w3, color="#f43f5e", label="PHerc0841 Neg-Sheet p99")
    for bars in (q1, q2, q3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.1)
    ax.set_xticks(xs3)
    ax.set_xticklabels([lbl for _, lbl in sh_keys], fontsize=8.5)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("AUROC / Mean p99 Probability")
    ax.set_title("3. Sheet H5B-2 Discrimination vs Blank-Sheet Noise", fontweight="bold")
    ax.grid(axis="y", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.4, facecolor="#161a23", edgecolor="#394150")

    # Panel 4: Tier-A Habitat-A vs Habitat-B Rank Score & Winner Tag
    ax = axes[1, 0]
    ta_a = [s_data[s]["tier_a_habitats"]["A"]["tier_a_rank_score"] for s in scrolls]
    ta_b = [s_data[s]["tier_a_habitats"]["B"]["tier_a_rank_score"] for s in scrolls]
    wt = [s_data[s]["winning_habitat_tag"] for s in scrolls]
    wt_w = 0.34
    pa = ax.bar(x_s - wt_w / 2, ta_a, width=wt_w, color="#60a5fa", label="Habitat A (42 cubes)")
    pb = ax.bar(x_s + wt_w / 2, ta_b, width=wt_w, color="#fb923c", label="Habitat B (42 cubes)")
    for i, (ba, bb) in enumerate(zip(pa, pb)):
        ax.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 0.002, f"{ba.get_height():.3f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.002, f"{bb.get_height():.3f}", ha="center", va="bottom", fontsize=7.0)
        top_y = max(ba.get_height(), bb.get_height()) + 0.013
        ax.text(x_s[i], top_y, f"Win: {wt[i]}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#fde047")
    ax.set_xticks(x_s)
    ax.set_xticklabels(scrolls, rotation=10)
    ax.set_ylim(0, 0.142)
    ax.set_ylabel("Tier-A Rank Score")
    ax.set_title("4. Tier-A Wide-Area Habitat Selection (84 cubes/scroll)", fontweight="bold")
    ax.grid(axis="y", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.8, facecolor="#161a23", edgecolor="#394150")

    # Panel 5: Tier-B Control FusionV2-3R vs H8C-3 (H8C-2 Prose & p99 Activity)
    ax = axes[1, 1]
    ctrl_p99 = [s_data[s]["top_zoom_metrics"]["ctrl_p99"] for s in scrolls]
    champ_p99 = [s_data[s]["top_zoom_metrics"]["champ_p99"] for s in scrolls]
    h8c2_p = [s_data[s]["h8c2_champ_prose_score"] for s in scrolls]
    w5 = 0.26
    u1 = ax.bar(x_s - w5, ctrl_p99, width=w5, color="#38bdf8", label="Ctrl FusionV2-3R p99")
    u2 = ax.bar(x_s, champ_p99, width=w5, color="#f97316", label="H8C-3 Cal1Dv2 p99")
    u3 = ax.bar(x_s + w5, h8c2_p, width=w5, color="#22c55e", label="H8C-2 Prose Score")
    for bars, fmt in ((u1, "{:.2f}"), (u2, "{:.2f}"), (u3, "{:.3f}")):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, fmt.format(h), ha="center", va="bottom", fontsize=6.9)
    ax.set_xticks(x_s)
    ax.set_xticklabels(scrolls, rotation=10)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Probability p99 / Prose Score")
    ax.set_title("5. Zoom Wrap Activity vs H8C-2 Prose (0/4 Letters)", fontweight="bold")
    ax.grid(axis="y", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.6, facecolor="#161a23", edgecolor="#394150")

    # Panel 6: Cross-Wrap NCC_2D & Normal Bridge Energy Fraction vs Bleed Threshold
    ax = axes[1, 2]
    ncc_vals = [s_data[s]["h8c2_champ_ncc_2d_max"] for s in scrolls]
    br_vals = [s_data[s]["h8c2_champ_bridge_frac"] for s in scrolls]
    w6 = 0.32
    v1 = ax.bar(x_s - w6 / 2, ncc_vals, width=w6, color="#fb7185", label="Cross-Wrap NCC_2D Max")
    v2 = ax.bar(x_s + w6 / 2, br_vals, width=w6, color="#a78bfa", label="Normal Bridge Frac (|nu| in [4.5,8])")
    for bars in (v1, v2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.3)
    ax.axhline(0.35, color="#f43f5e", linestyle="--", linewidth=1.2, label="Bleed Threshold (NCC=0.35)")
    ax.axhline(0.15, color="#22c55e", linestyle=":", linewidth=1.1, label="Multi-Wrap Prose Target (<0.15)")
    ax.set_xticks(x_s)
    ax.set_xticklabels(scrolls, rotation=10)
    ax.set_ylim(0, 0.56)
    ax.set_ylabel("Correlation / Energy Fraction")
    ax.set_title("6. Adjacent-Wrap Echo (NCC_2D) & Bridge Plunge Check", fontweight="bold")
    ax.grid(axis="y", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.2, facecolor="#161a23", edgecolor="#394150")

    fig.text(
        0.5,
        0.012,
        "Strict read-only Stage-II (p3d_bytes_mutated = 0 B on 4/4 scrolls) | 100% 256^3 <= 2.50 mm & reserved upper-third floor compliant | Coordinates strictly omitted.",
        ha="center",
        fontsize=8.5,
        color="#94a3b8",
    )
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.94])
    out_png = rep_dir / "p4_wave8_summary_diagnostics.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved -> {out_png} ({out_png.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
