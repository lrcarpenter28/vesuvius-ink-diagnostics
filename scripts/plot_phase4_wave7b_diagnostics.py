"""Generate publication-grade, strictly coordinate-free 6-panel Phase 4 Wave 7B diagnostics figure.

Reads ONLY coordinate-free JSON artifacts from:
- reports/phase4_coscientist_turn7/turn7_rtx3080_cuda_verification.json
- reports/phase4_wave7b/p4_wave7b_stage1_zero_cu_gate.json
- reports/phase4_wave7b/p4_wave7b_neural_tournament_summary.json
- reports/phase4_wave7b/p4_wave7b_unread_scout_public.json
- data/phase4_wave7b_runs/t3_3_adapter/train_history.json
- data/phase4_wave7b_runs/h7d3_direct_voxel3d/train_history.json

Outputs:
- reports/phase4_wave7b/p4_wave7b_summary_diagnostics.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--turn7-json",
        type=Path,
        default=repo_root / "reports" / "phase4_coscientist_turn7" / "turn7_rtx3080_cuda_verification.json",
    )
    parser.add_argument(
        "--stage1-json",
        type=Path,
        default=repo_root / "reports" / "phase4_wave7b" / "p4_wave7b_stage1_zero_cu_gate.json",
    )
    parser.add_argument(
        "--neural-json",
        type=Path,
        default=repo_root / "reports" / "phase4_wave7b" / "p4_wave7b_neural_tournament_summary.json",
    )
    parser.add_argument(
        "--scout-json",
        type=Path,
        default=repo_root / "reports" / "phase4_wave7b" / "p4_wave7b_unread_scout_public.json",
    )
    parser.add_argument(
        "--t33-history",
        type=Path,
        default=repo_root / "data" / "phase4_wave7b_runs" / "t3_3_adapter" / "train_history.json",
    )
    parser.add_argument(
        "--h7d3-history",
        type=Path,
        default=repo_root / "data" / "phase4_wave7b_runs" / "h7d3_direct_voxel3d" / "train_history.json",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=repo_root / "reports" / "phase4_wave7b" / "p4_wave7b_summary_diagnostics.png",
    )
    args = parser.parse_args(argv)

    t7 = _load_json(args.turn7_json)
    s1 = _load_json(args.stage1_json)
    nt = _load_json(args.neural_json)
    sc = _load_json(args.scout_json)
    h_t33 = _load_json(args.t33_history)
    h_d3 = _load_json(args.h7d3_history)

    assert bool(s1.get("public_safe_no_coordinates", False)), "Stage-1 JSON missing public_safe_no_coordinates=True"
    assert bool(nt.get("public_safe_no_coordinates", False)), "Neural JSON missing public_safe_no_coordinates=True"
    assert bool(sc.get("public_safe_no_coordinates", False)), "Scout JSON missing public_safe_no_coordinates=True"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
        }
    )

    fig = plt.figure(figsize=(21.5, 13.0), dpi=180, facecolor="#ffffff")
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.90, bottom=0.075, wspace=0.28, hspace=0.36)

    c_blue = "#1d4ed8"
    c_teal = "#0d9488"
    c_amber = "#d97706"
    c_red = "#dc2626"
    c_purple = "#7c3aed"
    c_slate = "#475569"
    c_green = "#15803d"

    # ------------------------------------------------------------------
    # Panel A: 32-Cube Stage-0 3D Voxel AUC & AP (PHerc0841 unseen & PHerc1447)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    sc32 = nt["stage0_32cube_scorecard"]
    var_order_a = [
        ("fusion_v2_b20_3reader", "FusV2-3R\n(Stock)"),
        ("h7c3_stock_3reader", "H7C-3\n(Stock)"),
        ("fusion_v2_t33_3reader", "FusV2-3R\n(T3-3)"),
        ("h7c3_t33_3reader", "H7C-3\n(T3-3)"),
        ("h7d2_t33_calibrator1d", "H7D-2\n(1D-Cal)"),
        ("h7d3_direct_3d", "H7D-3\n(Direct)"),
        ("h7d3_hybrid_3d", "H7D-3\n(Hybrid)"),
    ]
    x_a = np.arange(len(var_order_a))
    w_a = 0.26
    auc_0841 = [sc32[k]["PHerc0841"]["auc_3d_bandmax4"] for k, _ in var_order_a]
    ap_0841 = [sc32[k]["PHerc0841"]["ap_3d_bandmax4"] for k, _ in var_order_a]
    auc_1447 = [sc32[k]["PHerc1447"]["auc_3d_bandmax4"] for k, _ in var_order_a]

    b1 = ax_a.bar(x_a - w_a, auc_0841, w_a, color=c_blue, label="Unseen PHerc0841 3D-AUC")
    b2 = ax_a.bar(x_a, ap_0841, w_a, color=c_teal, label="Unseen PHerc0841 3D-AP")
    b3 = ax_a.bar(x_a + w_a, auc_1447, w_a, color=c_amber, alpha=0.88, label="PHerc1447 3D-AUC")

    ax_a.axhline(0.8334, color=c_blue, ls="--", lw=0.85, alpha=0.45, zorder=1)
    for bar, val in zip(b1, auc_0841):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.016,
            f".{int(round(val * 1000)):03d}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#0f172a",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.06", fc="#ffffff", ec="none", alpha=0.85),
            zorder=4,
        )

    ax_a.annotate(
        "90° flat-Z vs radial-XY\nnormal mismatch",
        xy=(5 - w_a, auc_0841[5]),
        xytext=(3.65, 0.25),
        fontsize=7.3,
        color=c_red,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_red, lw=1.0),
    )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl in var_order_a], fontsize=7.6)
    ax_a.set_ylim(0.15, 0.96)
    ax_a.set_ylabel("3D Voxel Score (bandmax ±4 vx)", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax_a.set_title("A. Stage-0 32-Cube 3D Voxel Benchmark (7 Variants)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax_a.grid(axis="y", linestyle=":")
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel B: Sheet-Level H5B-2 AUROC (452 sheets) + Artifact Suppression
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    sh = nt["sheet_h5b2_validation"]
    var_order_b = [
        ("fusion_v2_b20_3reader", "FusV2-3R\n(Stock)"),
        ("h7c3_stock_3reader", "H7C-3\n(Stock)"),
        ("fusion_v2_t33_3reader", "FusV2-3R\n(T3-3)"),
        ("h7c3_t33_3reader", "H7C-3\n(T3-3)"),
        ("h7d2_t33_calibrator1d", "H7D-2\n(1D-Cal)"),
    ]
    x_b = np.arange(len(var_order_b))
    off_b = 0.27
    w_b = 0.23
    sh_all = [sh[k]["overall_auroc"] for k, _ in var_order_b]
    sh_1447 = [sh[k]["per_scroll"]["PHerc1447"]["auroc"] for k, _ in var_order_b]
    sh_0841 = [sh[k]["per_scroll"]["PHerc0841"]["auroc"] for k, _ in var_order_b]
    nbr_1447 = [sc32[k]["PHerc1447"]["elai_nbr_bleed"] for k, _ in var_order_b]
    p99_0841 = [sh[k]["per_scroll"]["PHerc0841"]["neg_sheet_p99_mean"] for k, _ in var_order_b]

    bb1 = ax_b.bar(x_b - off_b, sh_all, w_b, color=c_purple, label="Overall H5B-2 AUROC (452 sheets)")
    bb2 = ax_b.bar(x_b, sh_1447, w_b, color=c_amber, alpha=0.88, label="PHerc1447 AUROC (248 sheets)")
    bb3 = ax_b.bar(x_b + off_b, sh_0841, w_b, color=c_blue, label="Unseen PHerc0841 AUROC (204 sheets)")

    for bar, val in zip(bb1, sh_all):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.012,
            f".{int(round(val * 1000)):03d}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#3b0764",
            fontweight="bold",
        )
    for bar, val in zip(bb3, sh_0841):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.012,
            f".{int(round(val * 1000)):03d}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#1e3a8a",
        )

    # Secondary compact metrics strip below bars (cleanly inside upper space)
    for i, (nb, p9) in enumerate(zip(nbr_1447, p99_0841)):
        ax_b.text(
            x_b[i],
            0.355,
            f"nbr={nb:.3f}\np99={p9:.2f}",
            ha="center",
            va="center",
            fontsize=6.6,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.20", fc="#f8fafc", ec="#cbd5e1", lw=0.6),
        )

    ax_b.annotate(
        "Single-scroll 1447\nOOF=0.827 -> 0841 shift",
        xy=(4, sh_1447[4]),
        xytext=(2.65, 0.875),
        fontsize=7.2,
        color="#9a3412",
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff7ed", ec="#fdba74", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.0),
    )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, lbl in var_order_b], fontsize=7.8)
    ax_b.set_ylim(0.30, 0.96)
    ax_b.set_ylabel("Sheet-Level H5B-2 AUROC", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax_b.set_title("B. Sheet H5B-2 AUROC (452 Sheets), Bleed & Blank p99", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax_b.grid(axis="y", linestyle=":")
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel C: Stage-1 Real-Scroll 8-Window H7B-4 GT vs Margin Separation
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    pb = s1["part_b_8window_h7b4"]
    wins = pb["windows"]
    w_labels = [
        w["window_id"].replace("PHerc1447_", "1447\n").replace("PHerc0841_", "0841\n").replace("margin_", "mrg_")
        for w in wins
    ]
    x_c = np.arange(len(wins))
    w_c = 0.36
    v_fus3 = [max(float(w["h7b4_fus3"]), 1e-4) for w in wins]
    v_soft = [max(float(w["h7b4_soft"]), 1e-4) for w in wins]
    gt_cls = [int(w["gt_class"]) for w in wins]

    ax_c.bar(x_c - w_c / 2.0, v_fus3, w_c, color=c_blue, alpha=0.80, label=f"FusV2-3R (AUC={pb['fus3_roc_auc']:.4f}, {pb['fus3_ratio']:.2f}x)")
    ax_c.bar(x_c + w_c / 2.0, v_soft, w_c, color=c_teal, alpha=0.92, label=f"SoftFloor (AUC={pb['soft_roc_auc']:.4f}, {pb['soft_ratio']:.2f}x)")

    # Shade negative margin zone on right
    ax_c.axvspan(5.5, 7.6, color="#fee2e2", alpha=0.35, zorder=0)
    ax_c.axvline(5.5, color=c_red, ls=":", lw=1.0, alpha=0.75)

    # Clean margin band for SoftFloor (pos_min=0.01172 > neg_max=0.00639)
    ax_c.axhspan(pb["soft_neg_max"], pb["soft_pos_min"], color="#bbf7d0", alpha=0.45, zorder=0)
    ax_c.axhline(pb["soft_pos_min"], color=c_green, ls="--", lw=0.9)
    ax_c.axhline(pb["soft_neg_max"], color=c_red, ls="--", lw=0.9)
    ax_c.text(
        0.12,
        0.0086,
        f"SoftFloor clean margin\npos_min={pb['soft_pos_min']:.4f} > neg_max={pb['soft_neg_max']:.4f}",
        fontsize=6.9,
        color="#14532d",
        fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#f0fdf4", ec="#86efac", lw=0.7),
    )

    ax_c.set_yscale("log")
    ax_c.set_ylim(5e-4, 0.55)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(w_labels, fontsize=7.5)
    ax_c.set_ylabel("H7B-4 Multi-Lamina Score (log scale)", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax_c.set_title("C. Real-Scroll H7B-4 GT Ink vs Blank Margin (8 Windows)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax_c.text(2.5, 0.36, "GT Ink Positive (n=6)", ha="center", fontsize=7.5, color="#1e3a8a", fontweight="bold")
    ax_c.text(6.5, 0.36, "Blank\nMargin", ha="center", fontsize=7.5, color="#991b1b", fontweight="bold")
    ax_c.grid(axis="y", linestyle=":", which="both")
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel D: Wave-7B Neural Training Dynamics (0.00 CU Local RTX 3080)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    st_t33 = [r["step"] for r in h_t33["history"]]
    ls_t33 = [r["loss"] for r in h_t33["history"]]
    lm_t33 = [r["loss_main"] for r in h_t33["history"]]
    st_d3 = [r["step"] for r in h_d3["history"]]
    ls_d3 = [r["loss"] for r in h_d3["history"]]

    ax_d.plot(st_t33, ls_t33, "-o", ms=4.2, lw=2.0, color=c_blue, label="H7D-1 T3-3 Total Loss (278K params)")
    ax_d.plot(st_t33, lm_t33, "--s", ms=3.5, lw=1.4, color=c_purple, alpha=0.85, label="H7D-1 T3-3 Main Hard-Neg Loss")
    ax_d.plot(st_d3, ls_d3, "-^", ms=4.2, lw=2.0, color=c_teal, label="H7D-3 DirectVoxel3D Loss (187K params)")

    ax_d.text(
        st_t33[-1] - 250,
        ls_t33[-1] + 0.036,
        f"{ls_t33[-1]:.4f}",
        ha="center",
        fontsize=7.5,
        color=c_blue,
        fontweight="bold",
    )
    ax_d.text(
        st_d3[-1] - 250,
        ls_d3[-1] + 0.032,
        f"{ls_d3[-1]:.4f}",
        ha="center",
        fontsize=7.5,
        color=c_teal,
        fontweight="bold",
    )

    audit = nt["anti_leakage_audit"]
    info_box = (
        f"Zero-Leakage Audit ({nt['elapsed_sec']/60.0:.1f} min, 0.00 CU):\n"
        f"• Train corpus: {audit['h7d1_h7d3_train_segments']} segments (0 quarantined / 0 upper-Z vx)\n"
        f"• H7D-2 1D-Cal: 690 params, {audit['h7d2_pherc1447_embargo_px']} px embargo\n"
        f"• H7D-2 max |lateral grad| = {audit['h7d2_max_abs_neighbor_grad_overall']:.1f} (0 PHerc0841 px)"
    )
    ax_d.text(
        0.97,
        0.96,
        info_box,
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", lw=0.8),
    )

    ax_d.set_xlim(300, 6250)
    ax_d.set_ylim(-0.02, 0.66)
    ax_d.set_xlabel("Training Step (Cosine Decay + SWA/EMA)", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax_d.set_ylabel("Training Loss", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax_d.set_title("D. Zero-Leakage Neural Training Dynamics (RTX 3080)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax_d.grid(True, linestyle=":")
    ax_d.set_axisbelow(True)
    ax_d.legend(loc="center right", bbox_to_anchor=(0.98, 0.56), fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel E: Turn-7 Operator CUDA Gate Latency vs Budget (33/33 PASSED)
    # ------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    ops = [
        ("T7-A H7C-3\n(Epistemic)", float(t7["t7a"]["H7C-3"]["cube_latency_ms"]), 50.0, "ms", "45.4x rogue | ρ=1.000"),
        ("T7-B H7B-1\n(Multi-Lam)", float(t7["t7b"]["H7B-1"]["mean_runtime_sec_17x540x1280"]), 1.0, "s", "87.3x faint margin"),
        ("T7-C H7A-3\n(Thin-Shell)", float(t7["t7c"]["H7A-3"]["prose_sec_per_wrap_640x4000"]), 1.5, "s", "0 B mut | 14.4kx prose"),
        ("T7-D H7D-1\n(T3-3 Adp)", float(t7["t7d"]["H7D-1_AdapterT33"]["cube_latency_sec"]), 0.6, "s", "215K / 3.5M params"),
        ("T7-D H7D-2\n(1D-Ray)", float(t7["t7d"]["H7D-2_NormalRay1D"]["cube_latency_ms"]), 15.0, "ms", "690 params | 0.0 grad"),
        ("T7-D H7D-3\n(Direct3D)", float(t7["t7d"]["H7D-3_DirectVoxel3D"]["cube_latency_sec"]), 1.4, "s", "182K / 6.0M params"),
    ]
    y_e = np.arange(len(ops))
    pct_used = [100.0 * val / bud for _, val, bud, _, _ in ops]
    bar_cols = [c_teal if p <= 75.0 else c_amber for p in pct_used]

    ax_e.barh(y_e, pct_used, height=0.58, color=bar_cols, alpha=0.88, edgecolor="#0f172a", linewidth=0.5, zorder=2)
    ax_e.axvline(100.0, color=c_red, ls="--", lw=1.1, label="Hard Gate Budget (100%)", zorder=1)

    for i, (_, val, bud, unit, note) in enumerate(ops):
        p = pct_used[i]
        lbl_str = f"{val:.2f}/{bud:g} {unit} ({p:.0f}%) — {note}"
        ax_e.text(
            p + 2.5,
            y_e[i],
            lbl_str,
            va="center",
            ha="left",
            fontsize=6.9,
            color="#0f172a",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.90),
            zorder=4,
        )

    ax_e.set_yticks(y_e)
    ax_e.set_yticklabels([o[0] for o in ops], fontsize=7.8, fontweight="bold")
    ax_e.invert_yaxis()
    ax_e.set_xlim(0.0, 185.0)
    ax_e.set_xlabel("Measured RTX 3080 CUDA Latency (% of Hard-Gate Budget)", fontsize=8.5, fontweight="bold", color="#1e293b")
    g_pass = int(t7["summary"]["gates_passed"])
    g_tot = int(t7["summary"]["gates_total"])
    ax_e.set_title(f"E. Turn-7 Operator CUDA Verification ({g_pass}/{g_tot} Hard Gates)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax_e.grid(axis="x", linestyle=":")
    ax_e.set_axisbelow(True)
    ax_e.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel F: Unread Grand Prize T7-C (H7A-3) Wide-Area Sweeps (Zero Coords)
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    scroll_keys = list(sc["scrolls"].keys())
    x_f = np.arange(len(scroll_keys))
    w_f = 0.20

    ctrl_p99 = [float(sc["scrolls"][k]["top_zoom_metrics"]["ctrl_p99"]) for k in scroll_keys]
    champ_p99 = [float(sc["scrolls"][k]["top_zoom_metrics"]["champ_p99"]) for k in scroll_keys]
    ctrl_b4 = [float(sc["scrolls"][k]["top_zoom_metrics"]["h7b4_ctrl"]) for k in scroll_keys]
    champ_b4 = [float(sc["scrolls"][k]["top_zoom_metrics"]["h7b4_champ"]) for k in scroll_keys]
    fold_pen = [float(sc["scrolls"][k]["top_zoom_metrics"]["h7b4_champ_fold"]) for k in scroll_keys]

    ax_f.bar(x_f - 1.5 * w_f, ctrl_p99, w_f, color=c_blue, alpha=0.82, label="Ctrl FusV2-3R p99")
    ax_f.bar(x_f - 0.5 * w_f, champ_p99, w_f, color=c_teal, alpha=0.92, label="Champ H7C-3(T3-3) p99")
    ax_f.bar(x_f + 0.5 * w_f, ctrl_b4, w_f, color=c_amber, alpha=0.88, label="Ctrl H7B-4 (×10 scale)" if False else "Ctrl H7B-4 score")
    ax_f.bar(x_f + 1.5 * w_f, champ_b4, w_f, color=c_purple, alpha=0.90, label="Champ H7B-4 score")

    for i, k in enumerate(scroll_keys):
        rec = sc["scrolls"][k]
        ax_f.text(x_f[i] - 1.5 * w_f, ctrl_p99[i] + 0.015, f"{ctrl_p99[i]:.2f}", ha="center", va="bottom", fontsize=6.7, color="#1e3a8a", fontweight="bold")
        ax_f.text(x_f[i] - 0.5 * w_f, champ_p99[i] + 0.015, f"{champ_p99[i]:.2f}", ha="center", va="bottom", fontsize=6.7, color="#115e59", fontweight="bold")
        ax_f.text(x_f[i] + 0.5 * w_f, ctrl_b4[i] + 0.015, f"{ctrl_b4[i]:.3f}", ha="center", va="bottom", fontsize=6.4, color="#92400e")
        ax_f.text(x_f[i] + 1.5 * w_f, champ_b4[i] + 0.015, f"{champ_b4[i]:.3f}", ha="center", va="bottom", fontsize=6.4, color="#581c87")

        # Per-scroll compliance & wrap metadata tag cleanly above bar labels
        top_y = max(ctrl_p99[i], champ_p99[i], ctrl_b4[i], champ_b4[i]) + 0.068
        ax_f.text(
            x_f[i],
            top_y,
            f"{rec['n_ribbon_crops']} crops | {rec['n_synchronized_wraps']} wraps\nfold={fold_pen[i]:.2f} | mut=0B",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec="#cbd5e1", lw=0.6),
        )

    ax_f.axhline(0.583, color=c_red, ls=":", lw=0.9, alpha=0.7, label="GT Ref p99 (0.583)")
    ax_f.set_xticks(x_f)
    ax_f.set_xticklabels(scroll_keys, fontsize=8.4, fontweight="bold")
    ax_f.set_ylim(0.0, 1.22)
    ax_f.set_ylabel("Bilateral p99 / H7B-4 Score", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax_f.set_title("F. Unread Grand Prize T7-C Sweeps (Coordinate-Free)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax_f.grid(axis="y", linestyle=":")
    ax_f.set_axisbelow(True)
    ax_f.legend(loc="upper right", fontsize=6.7, ncol=2, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)

    fig.suptitle(
        "Vesuvius Challenge — Phase 4 Wave 7B End-to-End Diagnostics (Local RTX 3080 | 0.00 CU Spent | 2,107.59 CU Preserved | Zero Coordinates)",
        fontsize=13.2,
        fontweight="bold",
        color="#0f172a",
        y=0.962,
    )
    fig.text(
        0.5,
        0.018,
        "All unread crops verified <= 2.50 mm in reserved evaluation zone with p3d_bytes_mutated = 0 B (SHA-256) and 0 quarantined/upper-Z training voxels. "
        "Strict visual QA governs all candidate verdicts.",
        ha="center",
        fontsize=8.2,
        color="#475569",
        style="italic",
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)
    print(f"[plot-w7b] Wrote coordinate-free 6-panel diagnostics -> {args.out_png}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
