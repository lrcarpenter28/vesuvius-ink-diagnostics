#!/usr/bin/env python3
"""Generate coordinate-free 6-panel diagnostics figure for Phase 4 Wave 9 (plus 9-scroll Wave 8+9 comparison)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W8_JSON = ROOT / "reports" / "phase4_wave8" / "p4_wave8_discovery_funnel_public.json"
W9_JSON = ROOT / "reports" / "phase4_wave9" / "p4_wave9_5scroll_sweep_public.json"
OUT_PNG = ROOT / "reports" / "phase4_wave9" / "p4_wave9_summary_diagnostics.png"


def main() -> None:
    w8 = json.loads(W8_JSON.read_text(encoding="utf-8"))
    w9 = json.loads(W9_JSON.read_text(encoding="utf-8"))

    w9_order = ["PHerc0211", "PHerc0257", "PHerc0813", "PHerc0826", "PHerc1218"]
    w9_labels = [s.replace("PHerc", "PH") for s in w9_order]
    s9 = [w9["scrolls"][k] for k in w9_order]

    w8_order = ["PHerc0268", "PHerc0800", "PHerc1203", "PHerc0191"]
    all_names = w8_order + w9_order
    all_labels = [f"{s.replace('PHerc', 'PH')}\n(W8)" for s in w8_order] + [
        f"{s.replace('PHerc', 'PH')}\n(W9)" for s in w9_order
    ]
    all_data = [w8["scrolls"][k] for k in w8_order] + s9

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#c9d1d9",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "text.color": "#e6edf3",
            "grid.color": "#30363d",
            "grid.alpha": 0.45,
            "font.size": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.6), dpi=160)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.875, bottom=0.085, wspace=0.25, hspace=0.33)
    fig.suptitle(
        "Phase 4 Wave 9 — Final 5 Unread Grand Prize Scrolls & 9-Scroll Wave 8+9 Synthesis (Coordinate-Free)",
        fontsize=14.5,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.918,
        f"GPU: {w9['gpu_name']}  |  Champ: {w9['champion_name']} vs {w9['comparator_name']}  |  "
        f"Wave-9 Wall: {w9['elapsed_min']:.1f} min  |  12/12 Unread Eligible Scrolls Swept  |  0/5 Letters Confirmed",
        ha="center",
        fontsize=9.8,
        color="#8b949e",
    )

    x9 = np.arange(len(w9_order))
    bw = 0.36

    # Panel 1: Wave-9 [PROBE-WATCHDOG] fire rate & median weave
    ax = axes[0, 0]
    fire9 = [d["probe_watchdog"]["total"]["fire_rate"] * 100.0 for d in s9]
    weave9 = [d["probe_watchdog"]["total"]["med_weave"] for d in s9]
    bars = ax.bar(x9, fire9, width=0.58, color="#3fb950", edgecolor="#56d364", alpha=0.88, label="Fire rate (%)")
    ax.axhline(75.3, color="#56d364", ls="--", lw=1.1, alpha=0.7, label="W9 mean (75.3%)")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Pass-1 Fire Rate (%)")
    ax.set_xticks(x9, w9_labels)
    ax.set_title("1. Wave-9 [PROBE-WATCHDOG] Fire Rate & Weave", fontweight="bold", pad=9)
    ax.grid(axis="y")
    for b, d, wv in zip(bars, s9, weave9):
        n_f = d["probe_watchdog"]["total"]["n_fired"]
        n_p = d["probe_watchdog"]["total"]["n_probed"]
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 1.8,
            f"{n_f}/{n_p}\nwv={wv:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#e6edf3",
        )
    ax.legend(loc="lower left", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 2: Wave-9 Top-Wrap p99 (FusionV2-b20 vs H7C-3)
    ax = axes[0, 1]
    champ_p99 = [d["top_zoom_metrics"]["champ_p99"] for d in s9]
    h7c3_p99 = [d["top_zoom_metrics"]["h7c3_p99"] for d in s9]
    b1 = ax.bar(x9 - bw / 2, champ_p99, width=bw, color="#58a6ff", label="FusionV2-b20 (Champ)")
    b2 = ax.bar(x9 + bw / 2, h7c3_p99, width=bw, color="#bc8cff", label="H7C-3 (Comparator)")
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Top-Wrap Bilateral p99")
    ax.set_xticks(x9, [f"{lbl}\nW{d['top_zoom_metrics']['wrap_id']}" for lbl, d in zip(w9_labels, s9)])
    ax.set_title("2. Wave-9 Winning Wrap p99 (1.0 vx Zoom)", fontweight="bold", pad=9)
    ax.grid(axis="y")
    for bar in b1:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#79c0ff",
        )
    for bar in b2:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#d2a8ff",
        )
    ax.legend(loc="upper right", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 3: Wave-9 H8C-2 Prose Score & H7B-4 Score
    ax = axes[0, 2]
    h8c2_9 = [d["h8c2_champ_prose_score"] for d in s9]
    h7b4_9 = [d["top_zoom_metrics"]["h7b4_champ"] for d in s9]
    b1 = ax.bar(x9 - bw / 2, h8c2_9, width=bw, color="#f0883e", label="H8C-2 Prose Score")
    b2 = ax.bar(x9 + bw / 2, h7b4_9, width=bw, color="#d29922", alpha=0.88, label="H7B-4 Wrap Score")
    ax.set_ylim(0, 0.165)
    ax.set_ylabel("Diagnostic Score")
    ax.set_xticks(x9, w9_labels)
    ax.set_title("3. Wave-9 H8C-2 Prose vs H7B-4 (PH0813 = Blob)", fontweight="bold", pad=9)
    ax.grid(axis="y")
    for i, bar in enumerate(b1):
        val = bar.get_height()
        note = "*" if w9_order[i] == "PHerc0813" else ""
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.004,
            f"{val:.3f}{note}" if val >= 0.001 else "<.001",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#ffa657",
        )
    for bar in b2:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.004,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#e3b341",
        )
    ax.text(
        0.02,
        0.72,
        "* PH0813 W2: ~1 mm edge\n  inclusion, no glyphs",
        transform=ax.transAxes,
        fontsize=7.7,
        color="#ffa657",
        bbox=dict(boxstyle="round,pad=0.3", fc="#0d1117", ec="#f0883e", alpha=0.85),
    )
    ax.legend(loc="upper right", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 4: Wave-9 Cross-Wrap NCC_2D vs Bridge Fraction
    ax = axes[1, 0]
    ncc9 = [d["h8c2_champ_ncc_2d_max"] for d in s9]
    br9 = [d["h8c2_champ_bridge_frac"] for d in s9]
    ax.axhline(0.35, color="#f85149", ls="--", lw=1.2, label="Echo veto (NCC = 0.35)")
    ax.axhline(0.15, color="#3fb950", ls=":", lw=1.3, label="Prose target (NCC = 0.15)")
    colors_p4 = ["#f85149" if n > 0.35 else ("#f0883e" if n <= 0.155 else "#d29922") for n in ncc9]
    sc = ax.scatter(br9, ncc9, s=[d["n_synchronized_wraps"] * 11 + 65 for d in s9], c=colors_p4, edgecolors="#e6edf3", lw=1.1, zorder=4)
    offsets = {
        "PHerc0211": (-0.004, 0.028, "right"),
        "PHerc0257": (0.003, 0.022, "left"),
        "PHerc0813": (0.004, 0.020, "left"),
        "PHerc0826": (0.002, 0.038, "center"),
        "PHerc1218": (0.005, 0.002, "left"),
    }
    for k, lbl, bx, ny in zip(w9_order, w9_labels, br9, ncc9):
        dx, dy, ha = offsets[k]
        ax.text(bx + dx, ny + dy, f"{lbl}\n({ny:.3f}, br={bx:.3f})", fontsize=7.6, ha=ha, color="#e6edf3")
    ax.set_xlim(0.0, 0.122)
    ax.set_ylim(0.05, 0.72)
    ax.set_xlabel("Normal Bridge Energy Fraction (lower = thinner)")
    ax.set_ylabel("Max Cross-Wrap NCC_2D")
    ax.set_title("4. Wave-9 Echo Veto & Lamina Specificity", fontweight="bold", pad=9)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.8, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 5: All 9 Wave 8+9 Scrolls — Fire Rate & Planarity
    ax = axes[1, 1]
    x_all = np.arange(len(all_names))
    fire_all = [d["probe_watchdog"]["total"]["fire_rate"] * 100.0 for d in all_data]
    plan_all = [d["probe_watchdog"]["total"]["med_planarity"] * 100.0 for d in all_data]
    bar_cols = ["#58a6ff"] * len(w8_order) + ["#3fb950"] * len(w9_order)
    ax.bar(x_all - 0.19, fire_all, width=0.38, color=bar_cols, alpha=0.9, label="Fire rate (%)")
    ax.bar(x_all + 0.19, plan_all, width=0.38, color="#8b949e", alpha=0.72, label="Med. planarity ×100")
    ax.axvline(3.5, color="#f0883e", ls="--", lw=1.0, alpha=0.8)
    ax.set_ylim(0, 108)
    ax.set_xticks(x_all, all_labels, fontsize=7.6)
    ax.set_ylabel("Percentage / Scaled Metric")
    ax.set_title("5. Wave 8+9 (9/9 Pass-1): Fire Rate & Planarity", fontweight="bold", pad=9)
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=7.8, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 6: All 9 Wave 8+9 Scrolls — H8C-2 Prose Score vs NCC_2D
    ax = axes[1, 2]
    h8c2_all = [d["h8c2_champ_prose_score"] for d in all_data]
    ncc_all = [d["h8c2_champ_ncc_2d_max"] for d in all_data]
    cols6 = ["#58a6ff"] * len(w8_order) + ["#3fb950"] * len(w9_order)
    ax.bar(x_all, h8c2_all, width=0.58, color=cols6, alpha=0.9, edgecolor="#e6edf3", lw=0.6)
    ax.axvline(3.5, color="#f0883e", ls="--", lw=1.0, alpha=0.8)
    for i, (val, nv) in enumerate(zip(h8c2_all, ncc_all)):
        ax.text(
            i,
            val + 0.004,
            f"NCC\n{nv:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#c9d1d9",
        )
    ax.set_ylim(0, 0.212)
    ax.set_xticks(x_all, all_labels, fontsize=7.6)
    ax.set_ylabel("H8C-2 Prose Score (Wave Champ)")
    ax.set_title("6. Wave 8+9 H8C-2 Scores (All 0/9 Letters)", fontweight="bold", pad=9)
    ax.grid(axis="y")
    ax.text(
        0.02,
        0.90,
        "W8 = H8C-3 (blue)  |  W9 = FusionV2-b20 (green)",
        transform=ax.transAxes,
        fontsize=7.7,
        color="#c9d1d9",
        bbox=dict(boxstyle="round,pad=0.25", fc="#0d1117", ec="#30363d", alpha=0.9),
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
