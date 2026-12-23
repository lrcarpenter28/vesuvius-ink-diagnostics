"""Step-4 Cross-Scoring & 4-Panel Diagnostics Figure Generator for Phase 4 Wave 7A.

Combines strictly coordinate-free Part-A (32-cube gate) + Part-B (8 real GT/margin windows on
`PHerc1447` & `PHerc0841`) with the 6 visually verified Wave-6 unread controls archived in
`data/phase3_3d_scout/wave6_zooms/*_arrays.npz` (14 real windows total) to produce:
  1. `reports/phase4_wave7/p4_wave7_cross_window_18_audit.json` (strictly coordinate-free)
  2. `reports/phase4_wave7/p4_wave7_calibration_diagnostics.png` (4-panel summary figure)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vesuvius_lab.phase2_metrics import average_precision, roc_auc
from vesuvius_lab.turn5_operators import score_greek_column_hotspot
from vesuvius_lab.wave7_calibration import WAVE7_RV3LEAD_WEIGHTS, fuse_soft_epistemic_3reader


def _best_threshold_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or not (np.any(y == 1) and np.any(y == 0)):
        return {
            "roc_auc": None,
            "pr_auc": None,
            "youden_threshold": None,
            "youden_j": None,
            "youden_tpr": None,
            "youden_fpr": None,
            "pos_mean": float(np.mean(s[y == 1])) if np.any(y == 1) else None,
            "pos_min": float(np.min(s[y == 1])) if np.any(y == 1) else None,
            "neg_mean": float(np.mean(s[y == 0])) if np.any(y == 0) else None,
            "neg_max": float(np.max(s[y == 0])) if np.any(y == 0) else None,
            "mean_ratio": None,
        }

    auc_v = float(roc_auc(y, s))
    ap_v = float(average_precision(y, s))
    uniq = np.unique(s)
    cands = np.concatenate([[uniq[0] - 1e-6], 0.5 * (uniq[:-1] + uniq[1:]), [uniq[-1] + 1e-6]])
    best_j = -2.0
    best_thr = float(cands[0])
    best_tpr = 0.0
    best_fpr = 1.0
    n_pos = float(np.sum(y == 1))
    n_neg = float(np.sum(y == 0))
    for thr in cands:
        pred = s >= thr
        tpr = float(np.sum(pred & (y == 1))) / n_pos
        fpr = float(np.sum(pred & (y == 0))) / n_neg
        j = tpr - fpr
        if j > best_j + 1e-12:
            best_j = j
            best_thr = float(thr)
            best_tpr = tpr
            best_fpr = fpr

    pos_v = s[y == 1]
    neg_v = s[y == 0]
    return {
        "roc_auc": round(auc_v, 4),
        "pr_auc": round(ap_v, 4),
        "youden_threshold": round(best_thr, 5),
        "youden_j": round(best_j, 4),
        "youden_tpr": round(best_tpr, 4),
        "youden_fpr": round(best_fpr, 4),
        "pos_mean": round(float(np.mean(pos_v)), 5),
        "pos_min": round(float(np.min(pos_v)), 5),
        "pos_max": round(float(np.max(pos_v)), 5),
        "neg_mean": round(float(np.mean(neg_v)), 5),
        "neg_max": round(float(np.max(neg_v)), 5),
        "mean_ratio": round(float(np.mean(pos_v)) / max(float(np.mean(neg_v)), 1e-6), 2),
        "min_pos_to_max_neg_ratio": round(float(np.min(pos_v)) / max(float(np.max(neg_v)), 1e-6), 2),
    }


def _map_summary_stats(prob_2d: np.ndarray, valid_2d: np.ndarray) -> dict[str, float]:
    vals = np.asarray(prob_2d, dtype=np.float32)[np.asarray(valid_2d, dtype=bool)]
    if vals.size == 0:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "p995": 0.0, "frac_ge_05": 0.0, "frac_ge_025": 0.0}
    return {
        "mean": round(float(np.mean(vals)), 5),
        "p95": round(float(np.percentile(vals, 95.0)), 4),
        "p99": round(float(np.percentile(vals, 99.0)), 4),
        "p995": round(float(np.percentile(vals, 99.5)), 4),
        "frac_ge_05": round(float(np.mean(vals >= 0.5)), 6),
        "frac_ge_025": round(float(np.mean(vals >= 0.25)), 6),
    }


def _evaluate_wave6_controls(
    wave6_pub_json: Path,
    wave6_zooms_dir: Path,
) -> list[dict[str, Any]]:
    pub = json.loads(wave6_pub_json.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for tid, wmeta in pub["windows"].items():
        npz_path = wave6_zooms_dir / f"private_wave6_zoom_{tid}_arrays.npz"
        z = np.load(npz_path)
        ct_mid = z["ct_mid_2d"].astype(np.float32)
        rv3_thin = z["rv3_thin"].astype(np.float32)
        adp_thin = z["adapters_thin"].astype(np.float32)
        fus3_thin = z["fusion3_thin"].astype(np.float32)
        hard_thin = z["h6c3_thin"].astype(np.float32)
        vox_um = float(z["voxel_um"][0]) if np.ndim(z["voxel_um"]) > 0 else float(z["voxel_um"])
        valid_2d = ct_mid > 2.0
        if int(valid_2d.sum()) < 256:
            valid_2d = np.ones_like(ct_mid, dtype=bool)

        # Conservative Wave-7A soft-floor consensus on pre-calibrated Wave-6 thin-shell maps.
        # Note: adapters_thin = 0.5*(T3-2 + T3-2b), so intra-adapter dispersion is 0 (conservative upper bound).
        soft_res = fuse_soft_epistemic_3reader(
            {"reader_v3": rv3_thin, "t3_2_so2": adp_thin, "t3_2b_fast": adp_thin},
            family_weights=WAVE7_RV3LEAD_WEIGHTS,
            valid_mask=valid_2d,
            voxel_um=vox_um,
        )
        soft_thin = np.asarray(soft_res.consensus_prob, dtype=np.float32)
        h5b2_soft = float(
            score_greek_column_hotspot(
                soft_thin, ct_mid, valid_2d, voxel_um=vox_um, mode="probe", method="H5B-2"
            ).hotspot_score
        )
        h5b2_fus3 = float(wmeta["h5b2_fusion3_thin"])
        h5b2_hard = float(wmeta["h5b2_h6c3_thin"])

        fus3_st = _map_summary_stats(fus3_thin, valid_2d)
        hard_st = _map_summary_stats(hard_thin, valid_2d)
        soft_st = _map_summary_stats(soft_thin, valid_2d)

        out.append(
            {
                "window_id": tid,
                "scroll": str(wmeta["scroll"]),
                "source": "wave6_unread_control",
                "gt_label": str(wmeta["role"]),
                "gt_class": 0,
                "voxel_um": round(vox_um, 3),
                "patch_height_mm": float(wmeta["patch_height_mm"]),
                "patch_width_mm": float(wmeta["patch_width_iso_mm"]),
                "h5b2_fusion3_thin": round(h5b2_fus3, 5),
                "h5b2_h6c3_hard_thin": round(h5b2_hard, 5),
                "h5b2_h6c3_soft_thin": round(h5b2_soft, 5),
                "h5b3_stock_fusion3": float(wmeta["h5b3_fusion3"]["h5b3_score"]),
                "h5b3_stock_hard": float(wmeta["h5b3_h6c3"]["h5b3_score"]),
                "h5b3_cal_fusion3": None,
                "h5b3_cal_soft": None,
                "fusion3_thin_stats": fus3_st,
                "hard_thin_stats": hard_st,
                "soft_thin_stats": soft_st,
                "t6a_mean_lamina_thickness_vx": float(wmeta["t6a_mean_lamina_thickness_vx"]),
                "sheet_curvature_p95_inv_mm": float(wmeta["sheet_curvature_p95_inv_mm"]),
                "p3d_bytes_mutated": int(wmeta["p3d_bytes_mutated"]),
            }
        )
    return out


def _collect_partb_records(
    wave7_doc: dict[str, Any],
    wave7_dir: Path,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for w in wave7_doc["part_b_12window_gt_calibration"]["windows"]:
        wid = str(w["window_id"])
        npz_path = wave7_dir / f"wave7_gt_{wid}_arrays.npz"
        z = np.load(npz_path)
        ct_mid = z["ct_mid_2d"].astype(np.float32)
        valid_2d = ct_mid > 2.0
        if int(valid_2d.sum()) < 256:
            valid_2d = np.ones_like(ct_mid, dtype=bool)
        fus3_st = _map_summary_stats(z["fus3_thin_mid"].astype(np.float32), valid_2d)
        hard_st = _map_summary_stats(z["hard_thin_mid"].astype(np.float32), valid_2d)
        soft_st = _map_summary_stats(z["soft_thin_mid"].astype(np.float32), valid_2d)
        out.append(
            {
                "window_id": wid,
                "scroll": str(w["scroll"]),
                "source": "wave7_partb_gt",
                "gt_label": str(w["gt_label"]),
                "gt_class": int(w["gt_class"]),
                "gt_ink_px": int(w["gt_ink_px"]),
                "gt_ink_frac": float(w["gt_ink_frac"]),
                "voxel_um": float(w["voxel_um"]),
                "patch_height_mm": float(w["patch_height_mm"]),
                "patch_width_mm": float(w["patch_width_mm"]),
                "h5b2_fusion3_bandmax": float(w["h5b2_fusion3_bandmax"]),
                "h5b2_fusion3_thin": float(w["h5b2_fusion3_thin"]),
                "h5b2_fusion3_thin_bilat_max": float(w.get("h5b2_fusion3_thin_bilat_max", w["h5b2_fusion3_thin"])),
                "h5b2_h6c3_hard_thin": float(w["h5b2_h6c3_hard_thin"]),
                "h5b2_h6c3_soft_thin": float(w["h5b2_h6c3_soft_thin"]),
                "h5b2_h6c3_soft_thin_bilat_max": float(w.get("h5b2_h6c3_soft_thin_bilat_max", w["h5b2_h6c3_soft_thin"])),
                "h5b3_stock_fusion3": float(w["h5b3_stock_fusion3"]["h5b3_score"]),
                "h5b3_stock_hard": float(w["h5b3_stock_hard"]["h5b3_score"]),
                "h5b3_stock_soft": float(w["h5b3_stock_soft"]["h5b3_score"]),
                "h5b3_cal_fusion3": float(w["h5b3_cal_fusion3"]["h5b3_score"]),
                "h5b3_cal_hard": float(w["h5b3_cal_hard"]["h5b3_score"]),
                "h5b3_cal_soft": float(w["h5b3_cal_soft"]["h5b3_score"]),
                "blister_pen_stock_soft": float(w["h5b3_stock_soft"]["blister_dome_penalty"]),
                "blister_pen_cal_soft": float(w["h5b3_cal_soft"]["blister_dome_penalty"]),
                "fold_pen_stock_soft": float(w["h5b3_stock_soft"]["fold_halo_penalty"]),
                "fold_pen_cal_soft": float(w["h5b3_cal_soft"]["fold_halo_penalty"]),
                "fusion3_thin_stats": fus3_st,
                "hard_thin_stats": hard_st,
                "soft_thin_stats": soft_st,
                "t6a_mean_lamina_thickness_vx": float(w["t6a_mean_lamina_thickness_vx"]),
                "sheet_curvature_p95_inv_mm": float(w["sheet_curvature_p95_inv_mm"]),
                "p3d_bytes_mutated": int(w["p3d_bytes_mutated"]),
            }
        )
    return out


def _score_subset(records: list[dict[str, Any]]) -> dict[str, Any]:
    y = np.array([int(r["gt_class"]) for r in records], dtype=np.int32)
    metrics = {
        "h5b2_fusion3_thin": _best_threshold_metrics(y, np.array([r["h5b2_fusion3_thin"] for r in records])),
        "h5b2_h6c3_hard_thin": _best_threshold_metrics(y, np.array([r["h5b2_h6c3_hard_thin"] for r in records])),
        "h5b2_h6c3_soft_thin": _best_threshold_metrics(y, np.array([r["h5b2_h6c3_soft_thin"] for r in records])),
        "fusion3_thin_p99": _best_threshold_metrics(y, np.array([r["fusion3_thin_stats"]["p99"] for r in records])),
        "fusion3_thin_frac_ge_05": _best_threshold_metrics(y, np.array([r["fusion3_thin_stats"]["frac_ge_05"] for r in records])),
        "hard_thin_p99": _best_threshold_metrics(y, np.array([r["hard_thin_stats"]["p99"] for r in records])),
        "soft_thin_p99": _best_threshold_metrics(y, np.array([r["soft_thin_stats"]["p99"] for r in records])),
        "soft_thin_frac_ge_025": _best_threshold_metrics(y, np.array([r["soft_thin_stats"]["frac_ge_025"] for r in records])),
    }
    if all(r.get("h5b2_fusion3_thin_bilat_max") is not None for r in records):
        metrics["h5b2_fusion3_thin_bilat_max"] = _best_threshold_metrics(
            y, np.array([r["h5b2_fusion3_thin_bilat_max"] for r in records])
        )
        metrics["h5b2_h6c3_soft_thin_bilat_max"] = _best_threshold_metrics(
            y, np.array([r["h5b2_h6c3_soft_thin_bilat_max"] for r in records])
        )
    if all(r.get("h5b3_cal_soft") is not None for r in records):
        metrics["h5b3_stock_fusion3"] = _best_threshold_metrics(y, np.array([r["h5b3_stock_fusion3"] for r in records]))
        metrics["h5b3_stock_soft"] = _best_threshold_metrics(y, np.array([r["h5b3_stock_soft"] for r in records]))
        metrics["h5b3_cal_fusion3"] = _best_threshold_metrics(y, np.array([r["h5b3_cal_fusion3"] for r in records]))
        metrics["h5b3_cal_soft"] = _best_threshold_metrics(y, np.array([r["h5b3_cal_soft"] for r in records]))
    return {
        "n_windows": len(records),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "metrics": metrics,
    }


def _render_4panel_diagnostics(
    wave7_doc: dict[str, Any],
    partb_records: list[dict[str, Any]],
    wave6_records: list[dict[str, Any]],
    cross_audit: dict[str, Any],
    wave7_dir: Path,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    text_c = "#f8fafc"
    grid_c = "#334155"

    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors=text_c, labelsize=9)
        ax.xaxis.label.set_color(text_c)
        ax.yaxis.label.set_color(text_c)
        ax.title.set_color(text_c)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.grid(True, linestyle="--", alpha=0.35, color=grid_c)

    # ---- Panel A: Part-A 32-Cube Gate ----
    ax = axes[0, 0]
    pa = wave7_doc["part_a_32cube_gate"]
    variants = [
        ("fusion_v2_b20_2reader", "FusV2-2R"),
        ("fusion_v2_b20_3reader", "FusV2-3R"),
        ("h6c3_hard_rv3lead", "H6C-3 Hard"),
        ("h6c3_softfloor_rv3lead", "H6C-3 Soft"),
    ]
    x = np.arange(len(variants))
    w = 0.25
    v_1447 = [pa["variants_t4_soft50_air88"][k]["PHerc1447"]["auc_3d_bandmax4"] for k, _ in variants]
    v_0841 = [pa["variants_t4_soft50_air88"][k]["PHerc0841"]["auc_3d_bandmax4"] for k, _ in variants]
    v_h5b2_0841 = [pa["h5b2_real_scroll_validation"][k]["per_scroll"]["PHerc0841"]["auroc"] for k, _ in variants]
    v_p99_0841 = [pa["h5b2_real_scroll_validation"][k]["per_scroll"]["PHerc0841"]["neg_sheet_p99_mean"] for k, _ in variants]

    b1 = ax.bar(x - w, v_1447, w, label="1447 3D-AUC", color="#38bdf8")
    b2 = ax.bar(x, v_0841, w, label="0841 3D-AUC (unseen)", color="#818cf8")
    b3 = ax.bar(x + w, v_h5b2_0841, w, label="0841 Sheet H5B-2 AUROC", color="#34d399")
    ax.plot(x, v_p99_0841, color="#fb7185", marker="o", linewidth=2.2, markersize=7, label="0841 Blank p99 (lower better)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom", color=text_c, fontsize=7.5)
    for xi, pv in zip(x, v_p99_0841):
        ax.text(xi, pv - 0.045, f"p99={pv:.2f}", ha="center", va="top", color="#fda4af", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in variants], fontsize=9, fontweight="bold")
    ax.set_ylim(0.20, 0.96)
    ax.set_ylabel("AUC / Blank-Sheet p99")
    ax.set_title("A. Part-A 32-Cube Gate (16 PHerc1447 + 16 Unseen PHerc0841)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.5, facecolor="#0f172a", edgecolor="#475569", labelcolor=text_c, ncol=2)

    # ---- Panel B: Part-B Real-Ink Normal PSF & Sampling-Plane Pixelwise ROC/PR-AUC ----
    ax = axes[0, 1]
    pb = wave7_doc["part_b_12window_gt_calibration"]
    pix = pb["pooled_positive_pixelwise_plane_ablation"]
    planes = [
        ("fusion3_bandmax2_gt", "Fus3\n±2vx BM"),
        ("fusion3_thin_gt", "Fus3\nThin GT"),
        ("fusion3_thin_mid", "Fus3\nThin Mid"),
        ("fusion3_thin_bilat_max", "Fus3\nBilatMax"),
        ("h6c3_hard_thin_mid", "Hard\nThin Mid"),
        ("h6c3_soft_thin_mid", "Soft\nThin Mid"),
        ("h6c3_soft_thin_bilat_max", "Soft\nBilatMax"),
    ]
    xp = np.arange(len(planes))
    rocs = [pix[k]["pooled_roc_auc"] for k, _ in planes]
    prs = [pix[k]["pooled_pr_auc"] for k, _ in planes]
    r1 = ax.bar(xp - 0.19, rocs, 0.36, label="Pooled Pixel ROC-AUC", color="#60a5fa")
    r2 = ax.bar(xp + 0.19, prs, 0.36, label="Pooled Pixel PR-AUC", color="#f59e0b")
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom", color=text_c, fontsize=7.2)

    psf = pb["pooled_empirical_real_ink_normal_psf"]
    psf_s = psf.get("soft_rel_gt", {})
    psf_f = psf.get("fus3_rel_gt", {})
    psf_txt = (
        f"Real-Ink Normal PSF (6 GT Pos Windows):\n"
        f"FusV2-3R: peak={psf_f.get('peak_nu_vx', 0):+.2f} vx ({psf_f.get('peak_nu_um', 0):+.1f} µm), "
        f"FWHM={psf_f.get('fwhm_vx', 0):.2f} vx ({psf_f.get('fwhm_um', 0):.1f} µm)\n"
        f"H6C-3 Soft: peak={psf_s.get('peak_nu_vx', 0):+.2f} vx ({psf_s.get('peak_nu_um', 0):+.1f} µm), "
        f"FWHM={psf_s.get('fwhm_vx', 0):.2f} vx ({psf_s.get('fwhm_um', 0):.1f} µm)"
    )
    ax.text(
        0.02, 0.96, psf_txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=7.6, color="#e2e8f0",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#475569", alpha=0.92),
    )
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in planes], fontsize=7.8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Pooled Pixelwise AUC (6 Real GT Windows)")
    ax.set_title("B. Sampling-Plane Ablation & Empirical Real-Ink Normal PSF", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, facecolor="#0f172a", edgecolor="#475569", labelcolor=text_c)

    # ---- Panel C: Multi-Wrap H5B-3 Stock vs H5B-3cal Recovery ----
    ax = axes[1, 0]
    wids = [r["window_id"].replace("PHerc", "P") for r in partb_records]
    xc = np.arange(len(wids))
    blis_st = [r["blister_pen_stock_soft"] for r in partb_records]
    blis_cl = [r["blister_pen_cal_soft"] for r in partb_records]
    fold_st = [r["fold_pen_stock_soft"] for r in partb_records]
    fold_cl = [r["fold_pen_cal_soft"] for r in partb_records]
    h3_st = [r["h5b3_stock_fusion3"] for r in partb_records]
    h3_cl = [r["h5b3_cal_fusion3"] for r in partb_records]

    ax.bar(xc - 0.30, blis_st, 0.18, label="Stock Blister Pen", color="#ef4444", alpha=0.75)
    ax.bar(xc - 0.11, blis_cl, 0.18, label="Cal Blister Pen", color="#fca5a5")
    ax.bar(xc + 0.11, fold_st, 0.18, label="Stock Fold Pen", color="#f97316", alpha=0.75)
    ax.bar(xc + 0.30, fold_cl, 0.18, label="Cal Fold Pen", color="#fdba74")

    ax2 = ax.twinx()
    ax2.plot(xc, h3_st, color="#94a3b8", marker="s", linestyle="--", linewidth=1.6, markersize=5, label="H5B-3 Stock (Fus3)")
    ax2.plot(xc, h3_cl, color="#22c55e", marker="D", linewidth=2.4, markersize=6.5, label="H5B-3cal (Fus3)")
    ax2.tick_params(colors="#86efac", labelsize=8.5)
    ax2.set_ylabel("H5B-3 Score (FusV2-3R)", color="#86efac")
    ax2.spines["right"].set_color("#22c55e")
    ax2.set_ylim(-0.005, max(0.08, float(max(h3_cl + h3_st)) * 1.35))

    ax.set_xticks(xc)
    ax.set_xticklabels(wids, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0.0, 0.85)
    ax.set_ylabel("False-Artifact Penalty (lower = better)")
    ax.set_title("C. Multi-Wrap H5B-3 Stock vs. H5B-3cal Penalty Collapse & Recovery", fontsize=10.5, fontweight="bold")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.1, facecolor="#0f172a", edgecolor="#475569", labelcolor=text_c, ncol=2)

    # ---- Panel D: 14-Window Cross-Scroll Separation ----
    ax = axes[1, 1]
    all_14 = partb_records + wave6_records
    # Sort: GT pos first, then PHerc0841 margins, then Wave-6 controls
    order_key = lambda r: (0 if r["gt_class"] == 1 else (1 if r["source"] == "wave7_partb_gt" else 2), -r["h5b2_fusion3_thin"])
    all_14_sorted = sorted(all_14, key=order_key)
    yd = np.arange(len(all_14_sorted))
    lbls = [
        f"{r['window_id'].replace('PHerc', 'P')} ({'GT-INK' if r['gt_class']==1 else ('MARGIN' if r['source']=='wave7_partb_gt' else 'W6-CTRL')})"
        for r in all_14_sorted
    ]
    vals_fus3 = [r["h5b2_fusion3_thin"] for r in all_14_sorted]
    vals_soft = [r["h5b2_h6c3_soft_thin"] for r in all_14_sorted]
    colors_f3 = [
        "#22c55e" if r["gt_class"] == 1 else ("#f59e0b" if r["source"] == "wave7_partb_gt" else "#f43f5e")
        for r in all_14_sorted
    ]
    ax.barh(yd - 0.18, vals_fus3, 0.34, color=colors_f3, alpha=0.92, label="H5B-2 FusV2-3R Thin (green=GT ink, amber=margin, red=W6 ctrl)")
    ax.barh(yd + 0.18, vals_soft, 0.34, color="#38bdf8", alpha=0.80, label="H5B-2 H6C-3 Soft Thin")

    auc14_f3 = cross_audit["subsets"]["all_14_windows"]["metrics"]["h5b2_fusion3_thin"]["roc_auc"]
    thr14_f3 = cross_audit["subsets"]["all_14_windows"]["metrics"]["h5b2_fusion3_thin"]["youden_threshold"]
    auc12_f3 = cross_audit["subsets"]["gt_pos_vs_wave6_unread_12"]["metrics"]["h5b2_fusion3_thin"]["roc_auc"]
    auc14_sf = cross_audit["subsets"]["all_14_windows"]["metrics"]["h5b2_h6c3_soft_thin"]["roc_auc"]
    if thr14_f3 is not None:
        ax.axvline(thr14_f3, color="#fde047", linestyle="--", linewidth=1.8, label=f"Calibrated Thr={thr14_f3:.4f}")

    ax.set_yticks(yd)
    ax.set_yticklabels(lbls, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Thin-Shell H5B-2 Hotspot Score")
    ax.set_title(
        f"D. 14-Window Separation (Fus3 AUC={auc14_f3:.3f} | Pos vs W6={auc12_f3:.3f} | Soft AUC={auc14_sf:.3f})",
        fontsize=10.0,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=7.0, facecolor="#0f172a", edgecolor="#475569", labelcolor=text_c)

    fig.suptitle(
        "Phase 4 Wave 7A — Real-Scroll GT Calibration Diagnostics (PHerc1447, Unseen PHerc0841 & 6 Archived Wave-6 Controls | 0.00 CU Local RTX 3080)",
        fontsize=12.5,
        fontweight="bold",
        color=text_c,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave7-summary", type=Path, default=Path("reports/phase4_wave7/p4_wave7_calibration_summary.json"))
    parser.add_argument("--wave7-dir", type=Path, default=Path("data/phase3_3d_scout/wave7_calibration"))
    parser.add_argument("--wave6-pub-json", type=Path, default=Path("reports/phase4_wave6/p4_wave6_public_aggregate.json"))
    parser.add_argument("--wave6-zooms-dir", type=Path, default=Path("data/phase3_3d_scout/wave6_zooms"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/phase4_wave7/p4_wave7_cross_window_18_audit.json"))
    parser.add_argument("--out-png", type=Path, default=Path("reports/phase4_wave7/p4_wave7_calibration_diagnostics.png"))
    args = parser.parse_args()

    wave7_doc = json.loads(args.wave7_summary.read_text(encoding="utf-8"))
    partb_records = _collect_partb_records(wave7_doc, args.wave7_dir)
    wave6_records = _evaluate_wave6_controls(args.wave6_pub_json, args.wave6_zooms_dir)

    pos_only = [r for r in partb_records if r["gt_class"] == 1]
    all_14 = partb_records + wave6_records
    pos_vs_w6_12 = pos_only + wave6_records

    cross_audit: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "public_safe_no_coordinates": True,
        "methodology_note": (
            "Combines 6 real positive-ink GT windows (3 PHerc1447 + 3 unseen PHerc0841) and 2 flanking "
            "PHerc0841 zero-ink margin controls with 6 visually verified Wave-6 unread controls "
            "(3 flat-weave + 3 tear/fold/blister hard negatives) = 14 real windows. On archived Wave-6 "
            "controls, adapters_thin is the pre-splat mean 0.5*(T3-2 + T3-2b), making h6c3_soft_thin "
            "scores on Wave-6 controls a conservative upper bound (zero intra-adapter dispersion)."
        ),
        "all_p3d_bytes_mutated_zero": all(int(r["p3d_bytes_mutated"]) == 0 for r in all_14),
        "subsets": {
            "all_14_windows": _score_subset(all_14),
            "gt_pos_vs_wave6_unread_12": _score_subset(pos_vs_w6_12),
            "gt_partb_only_8": _score_subset(partb_records),
        },
        "windows": all_14,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(cross_audit, indent=2) + "\n", encoding="utf-8")
    _render_4panel_diagnostics(wave7_doc, partb_records, wave6_records, cross_audit, args.wave7_dir, args.out_png)
    print(f"[w7a-cross] Wrote {args.out_json} & {args.out_png}", flush=True)
    print(json.dumps(cross_audit["subsets"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
