"""Multi-regime Phase 1C evaluator for isotropic (~7.91-9.60 um) multi-scroll ink ablations.

Upgrades over Phase 1B (`colab_eval_p1b.py`) and Wave 1:
  1. Sets `MPLBACKEND=Agg` before importing `matplotlib` (prevents Colab Jupyter backend clash).
  2. Reads each segment at its physically scale-matched pyramid level (`0` for PHercParis4/w00
     at 7.91 um isotropic; `2` for PHerc0139 at 9.60 um and unseen PHerc0814 at 8.00 um).
  3. Supports both 1-channel (`robust_mad`, `scroll_anchored`, `vm_eb_nc`, ...) and multi-channel
     (`eb_dual` C=2, `eb_phys3` C=3) normalized patches `(C, D, H, W)` seamlessly.
  4. Uses a 3D Z-mean macroscopic air/crack detector (`z_mean <= 0.65 * tau_otsu`,
     `local 128x128 air_frac >= 0.25`) anchored on real per-scroll `tau_otsu`.
  5. Reports full 0.10..0.90 threshold sweep, ECE (15-bin), FPR@0.5, FPR@0.25, mean pos/neg probs,
     and renders a publication-ready multi-column visual comparison PNG with 2 mm scale bars
     (applying `(p - 0.25) / 0.5` rescaling strictly to 0.5-smoothed checkpoints and raw calibrated
     probabilities to AMbLS-HN checkpoints).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

DATA_ROOT = Path(os.environ.get("P1C_DATA_ROOT", "/content/ink-dataset-iso8um"))
EVAL_MASKS_DIR = Path(os.environ.get("P1C_EVAL_MASKS_DIR", "/content/eval_masks_iso8um"))
RUNS_ROOT = Path(os.environ.get("P1C_RUNS_ROOT", "/content/runs_p1c"))

ANCHORED_PREPROCESSINGS = frozenset(
    {
        "scroll_anchored",
        "papyrus_masked_local",
        "eb_dual",
        "eb_phys3",
        "vm_eb_nc",
        "vm_eb_plane",
        "eb_pmln",
    }
)

EVAL_SEGMENTS = [
    ("814", "814_46527_2um_try2", "unseen_scroll"),
    ("0139", "w016_2025010815", "embargoed_intrascroll"),
    ("0139", "w029_202601261946", "embargoed_intrascroll"),
    ("phercparis4", "w00_20231016151002", "embargoed_intrascroll"),
]


def compute_macroscopic_void_mask(
    vol_3d_crop: np.ndarray,
    air_threshold_otsu: float,
    *,
    patch_xy: int = 128,
    air_threshold_scale: float = 0.65,
    min_void_frac: float = 0.25,
) -> np.ndarray:
    """Identify pixels whose surrounding `patch_xy x patch_xy` neighborhood sits over a
    macroscopic crack, tear, or sheet edge rather than normal microscopic fiber interstices.
    """
    arr = np.asarray(vol_3d_crop, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (Z, Y, X) crop, got shape {arr.shape}")
    z_mean = np.mean(arr, axis=0)
    air_cutoff = float(air_threshold_otsu) * float(air_threshold_scale)
    is_macro_void = (z_mean <= air_cutoff).astype(np.float32)
    void_frac = ndimage.uniform_filter(is_macro_void, size=int(patch_xy), mode="nearest")
    return void_frac >= float(min_void_frac)


def compute_ece(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error."""
    p = np.asarray(probs, dtype=np.float32).ravel()
    y = (np.asarray(labels) > 0).astype(np.float32).ravel()
    if p.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    n = float(p.size)
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def _average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_sorted))
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y_sorted, dtype=np.float64)
    ranks = np.arange(1, y_sorted.size + 1, dtype=np.float64)
    return float(np.sum((tp / ranks)[y_sorted == 1]) / n_pos)


def _roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, y_score.size + 1, dtype=np.float64)
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_binary_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    max_subsample: int = 500_000,
    seed: int = 42,
) -> dict[str, Any]:
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ModuleNotFoundError:
        average_precision_score = _average_precision_np
        roc_auc_score = _roc_auc_np

    p = np.asarray(probs, dtype=np.float32).ravel()
    y = (np.asarray(labels) > 0).astype(np.uint8).ravel()
    n = int(y.size)
    pos = int(y.sum())
    if n == 0 or pos == 0 or pos == n:
        return {"n_pixels": n, "pos_pixels": pos, "status": "degenerate"}

    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    bce = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    neg_mask = y == 0
    pos_mask = y == 1
    mean_neg = float(np.mean(p[neg_mask]))
    mean_pos = float(np.mean(p[pos_mask]))
    fpr_05 = float(np.mean(p[neg_mask] >= 0.5))
    fpr_025 = float(np.mean(p[neg_mask] >= 0.25))

    thresholds = np.linspace(0.10, 0.90, 81)
    best_f1 = -1.0
    best_thr = 0.5
    best_prec = 0.0
    best_rec = 0.0
    bacc_05 = 0.0
    for thr in thresholds:
        pred = p >= thr
        tp = int(np.sum(pred & pos_mask))
        fp = int(np.sum(pred & neg_mask))
        fn = int(np.sum((~pred) & pos_mask))
        tn = int(np.sum((~pred) & neg_mask))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
            best_prec = tp / max(tp + fp, 1)
            best_rec = tp / max(tp + fn, 1)
        if abs(thr - 0.5) < 0.005:
            bacc_05 = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))

    if n > max_subsample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_subsample, replace=False)
        p_s, y_s = p[idx], y[idx]
    else:
        p_s, y_s = p, y

    return {
        "n_pixels": n,
        "pos_pixels": pos,
        "pos_rate": round(pos / n, 5),
        "auprc": round(float(average_precision_score(y_s, p_s)), 5),
        "auroc": round(float(roc_auc_score(y_s, p_s)), 5),
        "bce_unsmoothed": round(bce, 5),
        "ece_15bin": round(compute_ece(p_s, y_s, n_bins=15), 5),
        "best_f1": round(best_f1, 5),
        "best_threshold": round(best_thr, 4),
        "best_precision": round(best_prec, 5),
        "best_recall": round(best_rec, 5),
        "balanced_accuracy_at_0p5": round(bacc_05, 5),
        "fpr_at_0p5": round(fpr_05, 6),
        "fpr_at_0p25": round(fpr_025, 6),
        "mean_neg_prob": round(mean_neg, 5),
        "mean_pos_prob": round(mean_pos, 5),
    }


def stack_normalized_patches(patches: list[np.ndarray]) -> np.ndarray:
    """Stack 3D (D, H, W) or 4D (C, D, H, W) normalized patches into (B, C, D, H, W)."""
    standardized = [p if p.ndim == 4 else p[None, ...] for p in patches]
    return np.stack(standardized, axis=0)


def _select_checkpoint(run_dir: Path, kind: str) -> Path | None:
    if run_dir.is_file():
        return run_dir if kind == "final" else None
    if kind == "best":
        for name in (
            "best_ema_val_loss.pth",
            "best_val_bce_unsmoothed.pth",
            "best_val_loss.pth",
            "best_val_balanced_accuracy.pth",
        ):
            p = run_dir / name
            if p.exists():
                return p
        return None
    for swa_name in ("swa_peak.pth", "swa_recal.pth"):
        swa = run_dir / swa_name
        if swa.is_file():
            return swa
    ckpts = sorted(run_dir.glob("ckpt_*.pth"))
    return ckpts[-1] if ckpts else None


def _detect_bce_label_smoothing(ckpt_path: Path) -> float:
    """Inspect checkpoint config to determine whether 0.5 display rescaling applies."""
    import torch

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = payload.get("config") or {}
    loss_cfg = cfg.get("loss") or {}
    terms = loss_cfg.get("terms") or []
    for term in terms:
        if isinstance(term, dict) and term.get("name") in {"AMbLSHardNegAndDiceLoss", "AMbLSClDiceLoss"}:
            return 0.0
    if isinstance(loss_cfg, dict) and loss_cfg.get("name") in {"AMbLSHardNegAndDiceLoss", "AMbLSClDiceLoss"}:
        return 0.0
    return float(loss_cfg.get("bce_label_smoothing", cfg.get("bce_label_smoothing", 0.0)))


def rescale_prob_for_display(prob_2d: np.ndarray, bce_label_smoothing: float) -> np.ndarray:
    """Apply `(p - 0.25) / 0.5` rescaling strictly to 0.5-smoothed predictions; raw p otherwise."""
    p = np.asarray(prob_2d, dtype=np.float32)
    if float(bce_label_smoothing) >= 0.45:
        return np.clip((p - 0.25) / 0.5, 0.0, 1.0)
    return np.clip(p, 0.0, 1.0)


def infer_roi_hann_at_scale(
    configured,
    zarr_path: Path,
    roi_mask_local: np.ndarray,
    *,
    volume_scale: int,
    roi_yxyx: tuple[int, int, int, int],
    device,
    batch_size: int = 32,
    stride: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Hann-blended inference strictly on tiles touching `roi_mask_local > 0` inside `roi_yxyx`."""
    import torch
    from vesuvius.ink_detection.data.normalization import volume_anchors_from_source
    from vesuvius.ink_detection.inference.infer import (
        compute_importance_map_2d,
        normalize_flat_patch,
    )
    from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding

    vol = open_volume(zarr_path, int(volume_scale))
    z_dim, full_h, full_w = (int(v) for v in vol.shape)
    ry0, rx0, ry1, rx1 = (int(v) for v in roi_yxyx)
    loc_h, loc_w = ry1 - ry0, rx1 - rx0
    patch_xy = int(configured.patch_size)
    depth = int(configured.input_depth)
    z_mid = z_dim // 2
    z0 = z_mid - depth // 2
    z1 = z0 + depth

    anchors = None
    if configured.preprocessing in ANCHORED_PREPROCESSINGS:
        anchors = volume_anchors_from_source(str(zarr_path))

    roi_bool = np.asarray(roi_mask_local) > 0
    ys, xs = np.nonzero(roi_bool)
    if ys.size == 0:
        return (
            np.zeros((loc_h, loc_w), dtype=np.float32),
            np.zeros((loc_h, loc_w), dtype=np.uint8),
            np.zeros((loc_h, loc_w), dtype=bool),
        )

    y_min = max(0, int(ys.min()) - patch_xy)
    y_max = min(loc_h, int(ys.max()) + patch_xy)
    x_min = max(0, int(xs.min()) - patch_xy)
    x_max = min(loc_w, int(xs.max()) + patch_xy)

    eff_stride = max(int(stride), patch_xy // 2)
    eff_bs = 16 if patch_xy >= 192 else int(batch_size)
    coords: list[tuple[int, int]] = []
    for ly0 in range(y_min, y_max, eff_stride):
        ly1 = min(loc_h, ly0 + patch_xy)
        cy0 = max(0, ly1 - patch_xy)
        for lx0 in range(x_min, x_max, eff_stride):
            lx1 = min(loc_w, lx0 + patch_xy)
            cx0 = max(0, lx1 - patch_xy)
            if np.any(roi_bool[cy0 : cy0 + patch_xy, cx0 : cx0 + patch_xy]):
                coords.append((cy0, cx0))
    coords = sorted(set(coords))

    hann = compute_importance_map_2d(patch_size=(patch_xy, patch_xy), mode="hann").numpy()
    prob_sum = np.zeros((loc_h, loc_w), dtype=np.float32)
    weight_sum = np.zeros((loc_h, loc_w), dtype=np.float32)

    raw_mid = np.zeros((loc_h, loc_w), dtype=np.uint8)
    macro_void = np.zeros((loc_h, loc_w), dtype=bool)
    sub_3d, _ = read_bbox_with_padding(
        vol, (z0, ry0 + y_min, rx0 + x_min, z1, ry0 + y_max, rx0 + x_max), fill_value=0
    )
    sub_3d_u8 = np.asarray(sub_3d, dtype=np.uint8)
    raw_mid[y_min:y_max, x_min:x_max] = sub_3d_u8[depth // 2]
    vol_anchors = anchors if anchors is not None else volume_anchors_from_source(str(zarr_path))
    tau_air = float(getattr(vol_anchors, "tau_otsu", getattr(vol_anchors, "air_threshold_otsu", 50.0)))
    macro_void[y_min:y_max, x_min:x_max] = compute_macroscopic_void_mask(
        sub_3d_u8, tau_air, patch_xy=128, air_threshold_scale=0.65, min_void_frac=0.25
    )

    model = configured.model.to(device).eval()
    amp_dtype = configured.amp_dtype
    with torch.no_grad():
        for start in range(0, len(coords), eff_bs):
            batch_coords = coords[start : start + eff_bs]
            patches_list: list[np.ndarray] = []
            for cy0, cx0 in batch_coords:
                gy0, gx0 = ry0 + cy0, rx0 + cx0
                crop, _ = read_bbox_with_padding(
                    vol,
                    (z0, gy0, gx0, z1, gy0 + patch_xy, gx0 + patch_xy),
                    fill_value=0,
                )
                norm = normalize_flat_patch(
                    np.asarray(crop, dtype=np.float32),
                    configured.preprocessing,
                    anchors=anchors,
                )
                patches_list.append(norm)

            stacked = stack_normalized_patches(patches_list)
            inp = torch.from_numpy(stacked).to(device, non_blocking=True)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(inp)
            else:
                logits = model(inp)
            probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()

            for (cy0, cx0), p_map in zip(batch_coords, probs):
                cy1 = min(loc_h, cy0 + patch_xy)
                cx1 = min(loc_w, cx0 + patch_xy)
                ph, pw = cy1 - cy0, cx1 - cx0
                w_tile = hann[:ph, :pw]
                prob_sum[cy0:cy1, cx0:cx1] += p_map[:ph, :pw] * w_tile
                weight_sum[cy0:cy1, cx0:cx1] += w_tile

    out_prob = np.divide(
        prob_sum,
        np.maximum(weight_sum, 1e-6),
        out=np.zeros_like(prob_sum),
        where=weight_sum > 0,
    )
    return out_prob, raw_mid, macro_void


def _pick_visual_crop(val_bool: np.ndarray, ink_bool: np.ndarray, crop_side: int = 512) -> tuple[int, int, int, int]:
    h, w = val_bool.shape
    ch = min(crop_side, h)
    cw = min(crop_side, w)
    target = val_bool & ink_bool
    if not np.any(target):
        target = val_bool
    ys, xs = np.nonzero(target)
    if ys.size == 0:
        return (0, 0, ch, cw)
    cy = int(np.median(ys))
    cx = int(np.median(xs))
    y0 = max(0, min(h - ch, cy - ch // 2))
    x0 = max(0, min(w - cw, cx - cw // 2))
    return (y0, x0, y0 + ch, x0 + cw)


def render_visual_comparison(
    out_png: Path,
    model_order: list[str],
    masks_by_seg: dict[str, dict[str, Any]],
    raw_mid_by_seg: dict[str, np.ndarray],
    probs_by_model_seg: dict[str, dict[str, np.ndarray]],
    smoothing_by_model: dict[str, float],
    metrics_by_model_seg: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Save multi-row x (2 + N_models) publication visual comparison figure with 2 mm scale bars."""
    n_rows = len(EVAL_SEGMENTS)
    n_cols = 2 + len(model_order)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.4 * n_rows), dpi=160)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (scroll, seg, role) in enumerate(EVAL_SEGMENTS):
        key = f"{scroll}/{seg}"
        m = masks_by_seg[key]
        val_bool = m["val"] > 0
        ink_bool = m["ink"] > 0
        eff_um = float(m["effective_um"])
        y0, x0, y1, x1 = _pick_visual_crop(val_bool, ink_bool, crop_side=512)
        crop_h, crop_w = y1 - y0, x1 - x0

        raw_crop = raw_mid_by_seg[key][y0:y1, x0:x1]
        gt_vis = np.zeros((crop_h, crop_w), dtype=np.float32)
        gt_vis[val_bool[y0:y1, x0:x1]] = 0.25
        gt_vis[(val_bool & ink_bool)[y0:y1, x0:x1]] = 1.0

        ax0 = axes[r, 0]
        ax0.imshow(raw_crop, cmap="gray", vmin=0, vmax=255)
        bar_px = min(int(round(2000.0 / max(eff_um, 1.0))), int(0.45 * crop_w))
        bar_label = "2 mm" if bar_px == int(round(2000.0 / max(eff_um, 1.0))) else f"{bar_px * eff_um / 1000:.1f} mm"
        ax0.plot([16, 16 + bar_px], [crop_h - 18, crop_h - 18], color="#00ffff", linewidth=3)
        ax0.text(16, crop_h - 26, bar_label, color="#00ffff", fontsize=8, fontweight="bold")
        ax0.set_ylabel(f"{scroll}\n{seg[:12]}\n({eff_um:.2f} um)", fontsize=8, fontweight="bold")
        if r == 0:
            ax0.set_title("Raw CT Mid-Slice", fontsize=9, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        ax1 = axes[r, 1]
        ax1.imshow(gt_vis, cmap="magma", vmin=0.0, vmax=1.0)
        if r == 0:
            ax1.set_title("GT Ink (Val Mask)", fontsize=9, fontweight="bold")
        ax1.set_xticks([])
        ax1.set_yticks([])

        for c_idx, model_key in enumerate(model_order):
            ax = axes[r, 2 + c_idx]
            prob_full = probs_by_model_seg.get(model_key, {}).get(key)
            if prob_full is None:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center")
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            sm = smoothing_by_model.get(model_key, 0.0)
            disp = rescale_prob_for_display(prob_full[y0:y1, x0:x1], sm)
            disp_masked = np.where(val_bool[y0:y1, x0:x1], disp, 0.0)
            ax.imshow(disp_masked, cmap="inferno", vmin=0.0, vmax=1.0)
            seg_m = metrics_by_model_seg.get(model_key, {}).get(key, {})
            auprc = seg_m.get("auprc", float("nan"))
            f1 = seg_m.get("best_f1", float("nan"))
            if r == 0:
                tag = " (rescaled)" if sm >= 0.45 else " (calibrated)"
                ax.set_title(f"{model_key}{tag}\nAP={auprc:.3f} F1={f1:.3f}", fontsize=8, fontweight="bold")
            else:
                ax.set_title(f"AP={auprc:.3f} F1={f1:.3f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Phase 1C Wave 2 Isotropic (~7.91-9.60 um) Multi-Scroll Ink Ablation (Final Checkpoints)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def parse_models_arg(specs: list[str]) -> dict[str, Path]:
    models: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Expected --model name=run_dir, got {spec!r}")
        name, path_str = spec.split("=", 1)
        models[name.strip()] = Path(path_str.strip())
    return models


def main(argv: list[str] | None = None) -> int:
    import torch
    from vesuvius.ink_detection.inference.infer import configure_single_model

    parser = argparse.ArgumentParser(description="Evaluate Phase 1C isotropic multi-scroll models across 4 regimes.")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec as label=/path/to/run_dir (repeatable).",
    )
    parser.add_argument(
        "--out-json",
        default=str(RUNS_ROOT / "p1c_eval_comparison.json"),
        help="Destination JSON path.",
    )
    parser.add_argument(
        "--out-png",
        default=str(RUNS_ROOT / "p1c_visual_comparison.png"),
        help="Destination visual comparison PNG path.",
    )
    args = parser.parse_args(argv)
    models = parse_models_arg(args.model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    masks_by_seg: dict[str, dict[str, Any]] = {}
    for scroll, seg, _ in EVAL_SEGMENTS:
        key = f"{scroll}/{seg}"
        npz = np.load(EVAL_MASKS_DIR / f"{scroll}__{seg}.npz")
        masks_by_seg[key] = {k: npz[k] for k in npz.files}

    results: dict[str, Any] = {"device": str(device), "checkpoints": {}, "regimes": {}}
    void_mask_by_seg: dict[str, np.ndarray] = {}
    raw_mid_by_seg: dict[str, np.ndarray] = {}
    final_probs_by_model_seg: dict[str, dict[str, np.ndarray]] = {}
    final_smoothing_by_model: dict[str, float] = {}
    final_metrics_by_model_seg: dict[str, dict[str, dict[str, Any]]] = {}

    for ckpt_kind in ("best", "final"):
        results["regimes"][ckpt_kind] = {}
        for model_key, run_dir in models.items():
            ckpt_path = _select_checkpoint(run_dir, ckpt_kind)
            if ckpt_path is None:
                continue
            results["checkpoints"].setdefault(model_key, {})[ckpt_kind] = str(ckpt_path)
            configured = configure_single_model(ckpt_path, amp_dtype="auto")
            smoothing = _detect_bce_label_smoothing(ckpt_path)

            per_seg_metrics: dict[str, Any] = {}
            intra_p, intra_y = [], []
            hv_p, hv_y = [], []
            hn_p = []
            total_val_px = 0
            total_hv_px = 0

            for scroll, seg, role in EVAL_SEGMENTS:
                key = f"{scroll}/{seg}"
                m = masks_by_seg[key]
                scale = int(m["target_scale"])
                roi_yxyx = tuple(int(v) for v in m["roi_yxyx"])
                zarr_path = DATA_ROOT / scroll / seg / f"{seg}.zarr"
                roi = (m["val"] > 0) | (m["hardneg"] > 0)
                probs, raw_mid, macro_void = infer_roi_hann_at_scale(
                    configured,
                    zarr_path,
                    roi,
                    volume_scale=scale,
                    roi_yxyx=roi_yxyx,
                    device=device,
                )
                if key not in void_mask_by_seg:
                    void_mask_by_seg[key] = macro_void
                if key not in raw_mid_by_seg:
                    raw_mid_by_seg[key] = raw_mid

                if ckpt_kind == "final" or model_key not in final_probs_by_model_seg:
                    final_probs_by_model_seg.setdefault(model_key, {})[key] = probs
                    final_smoothing_by_model[model_key] = smoothing

                val_bool = m["val"] > 0
                ink_bool = m["ink"] > 0
                hv_bool = val_bool & void_mask_by_seg[key]
                total_val_px += int(np.sum(val_bool))
                total_hv_px += int(np.sum(hv_bool))

                per_seg_metrics[key] = {
                    "role": role,
                    "volume_scale": scale,
                    "effective_um": round(float(m["effective_um"]), 2),
                    "high_void_val_fraction": round(int(np.sum(hv_bool)) / max(int(np.sum(val_bool)), 1), 4),
                    **compute_binary_metrics(probs[val_bool], ink_bool[val_bool]),
                }
                if role == "embargoed_intrascroll":
                    intra_p.append(probs[val_bool])
                    intra_y.append(ink_bool[val_bool])
                if np.any(hv_bool):
                    hv_p.append(probs[hv_bool])
                    hv_y.append(ink_bool[hv_bool])
                hn_bool = m["hardneg"] > 0
                if np.any(hn_bool):
                    hn_p.append(probs[hn_bool])

            if ckpt_kind == "final" or model_key not in final_metrics_by_model_seg:
                final_metrics_by_model_seg[model_key] = per_seg_metrics

            unseen_m = per_seg_metrics["814/814_46527_2um_try2"]
            hn_concat = np.concatenate(hn_p) if hn_p else np.empty(0, dtype=np.float32)
            opt_thr = float(unseen_m.get("best_threshold", 0.5))
            results["regimes"][ckpt_kind][model_key] = {
                "bce_label_smoothing": smoothing,
                "unseen_scroll_pherc0814": unseen_m,
                "embargoed_intrascroll_combined": compute_binary_metrics(
                    np.concatenate(intra_p), np.concatenate(intra_y)
                ),
                "high_void_macroscopic_3d": {
                    "high_void_fraction_of_val": round(total_hv_px / max(total_val_px, 1), 4),
                    **(
                        compute_binary_metrics(np.concatenate(hv_p), np.concatenate(hv_y))
                        if hv_p
                        else {"status": "empty"}
                    ),
                },
                "hard_negative_blank_papyrus": {
                    "n_pixels": int(hn_concat.size),
                    "fpr_at_0p5": round(float(np.mean(hn_concat >= 0.5)), 6) if hn_concat.size else None,
                    "fpr_at_0p25": round(float(np.mean(hn_concat >= 0.25)), 6) if hn_concat.size else None,
                    "fpr_at_unseen_opt_thr": round(float(np.mean(hn_concat >= opt_thr)), 6) if hn_concat.size else None,
                    "mean_prob": round(float(np.mean(hn_concat)), 5) if hn_concat.size else None,
                    "p99_prob": round(float(np.percentile(hn_concat, 99)), 5) if hn_concat.size else None,
                },
                "per_segment": per_seg_metrics,
            }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if final_probs_by_model_seg and raw_mid_by_seg:
        render_visual_comparison(
            Path(args.out_png),
            list(models.keys()),
            masks_by_seg,
            raw_mid_by_seg,
            final_probs_by_model_seg,
            final_smoothing_by_model,
            final_metrics_by_model_seg,
        )
        print(f"[eval-p1c] Saved visual comparison figure to {args.out_png}", flush=True)

    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
